"""张量并行（tensor-parallel 的解法）：Megatron 的列切 + 行切的 MLP、按 head 切的 attention、序列并行和词表并行的交叉熵，NumPy 和 CPU 上的 `torch`。

t 张卡用一个长度为 t 的列表模拟，第 i 个元素是第 i 张卡上的数组；集合通信（all-reduce、all-gather、reduce-scatter）在列表上做，
Comm 记下每一次调用和每张卡上的元素数，ring_volume 按 ring 算每张卡发出的元素数。不起进程组、不开 socket。
算子的名字照 1909.08053 v4：f 的前向是恒等、反向 all-reduce，g 的前向 all-reduce、反向是恒等。序列并行照 2205.05198 v1 的 g 和 ḡ
（g 的前向 all-gather、反向 reduce-scatter，ḡ 反过来），本文件记作 g_sp 和 g_sp_bar，免得和上面的 g 混。
tp_mlp、tp_mlp_backward、sp_mlp、vocab_parallel_ce 只用 NumPy；tp_layer 用 `torch` 的自动求导（float64），f、g、g_sp、g_sp_bar 写成
torch.autograd.Function，前向、反向各记一次通信。GeLU 用 tanh 近似，和 torch.nn.functional.gelu(x, approximate='tanh') 一样。
"""
import decimal
import math
import numbers

import numpy as np
import torch
import torch.nn.functional as F

GELU_C = math.sqrt(2 / math.pi)


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算（np.True_ 不是 numbers.Real，也不算）"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0），和本站别的解法的错误信息一样"""
    if not _num(x):
        return repr(x)
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Infinity' if x > 0 else '-Infinity'
    # repr 给出最短的能还原的数字，和 JavaScript 的一样；小数点和指数照 ECMAScript 的 Number::toString 放
    t = decimal.Decimal(repr(abs(x))).normalize().as_tuple()
    d = ''.join(map(str, t.digits))
    k, n = len(d), len(d) + t.exponent
    if k <= n <= 21:
        out = d + '0' * (n - k)
    elif 0 < n <= 21:
        out = f'{d[:n]}.{d[n:]}'
    elif -6 < n <= 0:
        out = '0.' + '0' * -n + d
    else:
        out = d[0] + (f'.{d[1:]}' if k > 1 else '') + f'e{"+" if n > 0 else "-"}{abs(n - 1)}'
    return ('-' if x < 0 else '') + out


def _check_int(name, v, low=1):
    if not (_num(v) and math.isfinite(v) and v == int(v) and v >= low):
        raise ValueError(f'{name} must be an integer of at least {low}, got {_js(v)}')


def _check_ranks(xs):
    if not (isinstance(xs, (list, tuple)) and len(xs) >= 1 and all(isinstance(x, np.ndarray) for x in xs)):
        raise ValueError('needs a non-empty list of arrays, one per GPU')
    if any(x.shape != xs[0].shape for x in xs) or not all(np.all(np.isfinite(x)) for x in xs):
        raise ValueError('every GPU must hold a finite array of the same shape')


def _check_axis0(n, t):
    if n % t:
        raise ValueError(f'the first axis ({n}) must be divisible by t = {t}')


def _check_mlp(x, a, b, t):
    _check_int('t', t)
    if not (isinstance(x, np.ndarray) and x.ndim == 2 and np.all(np.isfinite(x))):
        raise ValueError('x must be a 2-D array of finite numbers (tokens × h)')
    h = x.shape[1]
    if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.ndim == 2 and a.shape[0] == h and b.shape == (a.shape[1], h)):
        raise ValueError(f'a must be h × f and b f × h with h = {h}, got a {getattr(a, "shape", None)} and b {getattr(b, "shape", None)}')
    if a.shape[1] % t:
        raise ValueError(f'the MLP width {a.shape[1]} must be divisible by t = {int(t)}')
    return int(t)


def _check_dz(dz, x):
    if not (isinstance(dz, np.ndarray) and dz.shape == x.shape and np.all(np.isfinite(dz))):
        raise ValueError(f'dz must be a finite array shaped like x {x.shape}')


def gelu(x):
    """GeLU 的 tanh 近似（逐元素）"""
    return 0.5 * x * (1 + np.tanh(GELU_C * (x + 0.044715 * x ** 3)))


def gelu_grad(x):
    """gelu 的导数"""
    u = GELU_C * (x + 0.044715 * x ** 3)
    th = np.tanh(u)
    return 0.5 * (1 + th) + 0.5 * x * (1 - th ** 2) * GELU_C * (1 + 3 * 0.044715 * x ** 2)


class Comm:
    """记下每一次集合通信：(种类, 每张卡上输入的元素数, 归约的方式)"""

    def __init__(self):
        self.calls = []

    def log(self, kind, numel, op=None):
        self.calls.append((kind, int(numel), op))

    def kinds(self):
        return [c[0] for c in self.calls]


def all_reduce(xs, comm, op='sum'):
    """每张卡拿到所有卡的和（或逐元素的最大值），各自一份拷贝"""
    _check_ranks(xs)
    if op not in ('sum', 'max'):
        raise ValueError(f"op is 'sum' or 'max', got {op!r}")
    total = np.max(np.stack(xs), axis=0) if op == 'max' else np.sum(np.stack(xs), axis=0)
    comm.log('all_reduce', xs[0].size, op)
    return [total.copy() for _ in xs]


def all_gather(xs, comm):
    """沿第 0 维拼起来，每张卡一份"""
    _check_ranks(xs)
    out = np.concatenate(xs, axis=0)
    comm.log('all_gather', xs[0].size)
    return [out.copy() for _ in xs]


def reduce_scatter(xs, comm):
    """先求和，再沿第 0 维切成 t 段，第 i 张卡拿第 i 段"""
    _check_ranks(xs)
    _check_axis0(xs[0].shape[0], len(xs))
    parts = np.split(np.sum(np.stack(xs), axis=0), len(xs), axis=0)
    comm.log('reduce_scatter', xs[0].size)
    return [p.copy() for p in parts]


def ring_volume(calls, t):
    """按 ring 算每张卡发出的元素数：all-reduce 2(t − 1)/t·n，all-gather (t − 1)·n（n 是每张卡的输入），reduce-scatter (t − 1)/t·n"""
    _check_int('t', t)
    per = {'all_reduce': 2 * (t - 1) / t, 'all_gather': t - 1, 'reduce_scatter': (t - 1) / t}
    return sum(per[kind] * n for kind, n, _ in calls)


# @region:main
def tp_mlp(x, a, b, t, comm):
    """Z = GeLU(XA)B 切到 t 张卡上：A（h × 4h）按列切，B（4h × h）按行切；
    返回每张卡上的 Z（都一样）"""
    t = _check_mlp(x, a, b, t)
    # @step:1 前向，A 按列切，每张卡各自做 GeLU，B 按行切，最后一次 all-reduce
    a_cols = np.split(a, t, axis=1)
    b_rows = np.split(b, t, axis=0)
    xs = [x] * t  # f 的前向是恒等，每张卡都有完整的 X
    # ⚠️ GeLU 不是线性的，A 按行切时要先把 X_i A_i 加起来才能做 GeLU，多一次同步
    ys = [gelu(x_i @ a_i) for x_i, a_i in zip(xs, a_cols)]  # @hl:col
    zs = [y_i @ b_i for y_i, b_i in zip(ys, b_rows)]  # 每张卡只有 Z 的一个部分和
    return all_reduce(zs, comm)  # @hl:comm


def tp_mlp_backward(x, a, b, t, dz, comm):
    """反向：dz 是 Z 上的梯度，每张卡都一样（g 的反向是恒等）；
    返回 dX 和每张卡上的 dA_i、dB_i"""
    t = _check_mlp(x, a, b, t)
    _check_dz(dz, x)
    # @step:2 反向，权重的梯度各卡自己算，X 的梯度要 all-reduce
    dxs, das, dbs = [], [], []
    for a_i, b_i in zip(np.split(a, t, axis=1), np.split(b, t, axis=0)):
        u_i = x @ a_i  # GeLU 的输入
        dbs.append(gelu(u_i).T @ dz)
        du_i = (dz @ b_i.T) * gelu_grad(u_i)
        das.append(x.T @ du_i)
        dxs.append(du_i @ a_i.T)  # 只是 dX 的一个部分和
    # 💡 每张卡的 X 都用到了，dX 是 t 张卡上的部分和加起来，这就是 f 的反向
    return all_reduce(dxs, comm)[0], das, dbs  # @hl:comm


def vocab_parallel_ce(logits, targets, comm):
    """logits[i] 是第 i 张卡上那一段词表的 logits（n × V/t），targets 是 n 个词的 id；
    返回每张卡上每个位置的交叉熵（都一样）"""
    _check_ce(logits, targets)
    # @step:3 词表并行的交叉熵，只通信三个 n 维的向量，不收集 n × V 的 logits
    n, v = logits[0].shape
    rows = np.arange(n)
    # ⚠️ 每张卡减的必须是同一个数：减自己那段的最大值，各卡的指数和就加不到一起
    m = all_reduce([l.max(axis=1) for l in logits], comm, op='max')
    pred, sums = [], []
    for i, (l, m_i) in enumerate(zip(logits, m)):
        z = l - m_i[:, None]  # 减去全局的最大值，指数不会溢出
        k = targets - i * v  # 目标在这一段词表里的下标
        mine = (k >= 0) & (k < v)
        pred.append(np.where(mine, z[rows, np.where(mine, k, 0)], 0.0))
        sums.append(np.exp(z).sum(axis=1))
    pred = all_reduce(pred, comm)  # 只有目标所在的那张卡不是 0
    sums = all_reduce(sums, comm)
    return [np.log(s) - p for s, p in zip(sums, pred)]
# @endregion


def _check_ids(ids, vocab, n=None):
    if not (isinstance(ids, np.ndarray) and ids.ndim == 1 and (n is None or len(ids) == n)
            and np.issubdtype(ids.dtype, np.integer) and np.all((ids >= 0) & (ids < vocab))):
        raise ValueError(f'targets must be {n} integers in [0, {vocab})' if n is not None else f'ids must be a 1-D array of integers in [0, {vocab})')


def _check_ce(logits, targets):
    _check_ranks(logits)
    if logits[0].ndim != 2:
        raise ValueError('each GPU holds an n × V/t array of logits')
    n, v = logits[0].shape
    _check_ids(targets, v * len(logits), n)


def vocab_parallel_embedding(ids, tables, comm):
    """输入嵌入按词表切：tables[i] 是第 i 张卡上 V/t × h 的一段嵌入表，ids 是 n 个词的 id；
    每张卡只查自己那一段，不在这一段的位置填 0，再 all-reduce（Megatron-LM 的 VocabParallelEmbedding，commit 4be0120f）"""
    _check_ranks(tables)
    if tables[0].ndim != 2:
        raise ValueError('each GPU holds a V/t × h slice of the embedding table')
    v = tables[0].shape[0]
    _check_ids(ids, v * len(tables))
    outs = []
    for i, e in enumerate(tables):
        k = ids - i * v
        mine = (k >= 0) & (k < v)
        outs.append(np.where(mine[:, None], e[np.where(mine, k, 0)], 0.0))
    return all_reduce(outs, comm)


def sp_mlp(x_seq, a, b, comm):
    """序列并行的 MLP：x_seq[i] 是第 i 张卡上按序列切的一段（n/t × h，LayerNorm 和 dropout 就在这一段上做）；
    g_sp 的前向 all-gather 出完整的 X，列切 + 行切照旧，ḡ 的前向用 reduce-scatter 代替 all-reduce；返回每张卡上的那一段 Z"""
    x = all_gather(x_seq, comm)  # all_gather 先查 x_seq
    t = _check_mlp(x[0], a, b, len(x))
    ys = [gelu(x_i @ a_i) for x_i, a_i in zip(x, np.split(a, t, axis=1))]
    zs = [y_i @ b_i for y_i, b_i in zip(ys, np.split(b, t, axis=0))]
    return reduce_scatter(zs, comm)


def pad_vocab(v, t, per_gpu=128):
    """把词表补到 per_gpu·t 的倍数，让每张卡上的那一段是 per_gpu 的倍数（1909.08053 v4 §5.1：128 × 8 = 1024，50,257 补到 51,200）"""
    _check_int('v', v)
    _check_int('t', t)
    _check_int('per_gpu', per_gpu)
    m = int(per_gpu) * int(t)
    return -(-int(v) // m) * m


def tp_comm_bytes(b, s, h, t, layers, nbytes=2, recompute=False):
    """每个 micro-batch、每张卡上 TP 发出的字节数（ring）：一次 all-reduce 的消息是 bsh 个元素，每张卡发 2(t − 1)/t 倍；
    每层前向、反向各 2 次（2104.04473 v5 §3.2 的 8bsh(t − 1)/t 个元素），整层重算时重算的前向再多 2 次（本页推的）"""
    for name, val in (('b', b), ('s', s), ('h', h), ('t', t), ('layers', layers), ('nbytes', nbytes)):
        _check_int(name, val)
    msg = b * s * h * nbytes
    per_ar = 2 * (t - 1) * msg / t
    per_layer = (6 if recompute else 4) * per_ar
    return {'message': msg, 'per_all_reduce': per_ar, 'per_layer': per_layer, 'total': per_layer * layers}


def layer_activation_bytes(s, b, h, a, t=1, sp=False):
    """每层每个 micro-batch 存的激活（字节；16 位的激活、1 字节的 dropout mask）：2205.05198 v1 式 (1)、(2)、(4)。
    只加 TP 时是 sbh(10 + 24/t + 5as/(ht))，TP 加序列并行时是 sbh(34 + 5as/h)/t；t = 1 时两个都是式 (1) 的 sbh(34 + 5as/h)"""
    for name, val in (('s', s), ('b', b), ('h', h), ('a', a), ('t', t)):
        _check_int(name, val)
    if sp:
        return s * b * h * (34 + 5 * a * s / h) / t
    return s * b * h * (10 + 24 / t + 5 * a * s / (h * t))


# ---- `torch` 的自动求导：f、g（TP）和 g_sp、g_sp_bar（序列并行），t 张卡上的张量放在一个 tuple 里 ----


class _F(torch.autograd.Function):
    """f：前向是恒等（每张卡一份完整的 X），反向 all-reduce（t 张卡上的部分梯度加起来）"""

    @staticmethod
    def forward(ctx, x, t, comm):
        ctx.comm = comm
        return tuple(x.clone() for _ in range(t))

    @staticmethod
    def backward(ctx, *gs):
        ctx.comm.log('all_reduce', gs[0].numel(), 'sum')
        return sum(gs), None, None


class _G(torch.autograd.Function):
    """g：前向 all-reduce（部分和加起来），反向是恒等（每张卡拿到同样的梯度）"""

    @staticmethod
    def forward(ctx, comm, *zs):
        ctx.t = len(zs)
        comm.log('all_reduce', zs[0].numel(), 'sum')
        return sum(zs)

    @staticmethod
    def backward(ctx, g):
        return (None,) + tuple(g.clone() for _ in range(ctx.t))


class _Gsp(torch.autograd.Function):
    """g_sp：前向沿序列 all-gather，反向 reduce-scatter"""

    @staticmethod
    def forward(ctx, comm, *xs):
        ctx.comm, ctx.t = comm, len(xs)
        comm.log('all_gather', xs[0].numel())
        full = torch.cat(xs, dim=0)
        return tuple(full.clone() for _ in xs)

    @staticmethod
    def backward(ctx, *gs):
        ctx.comm.log('reduce_scatter', gs[0].numel())
        return (None,) + tuple(c.clone() for c in torch.chunk(sum(gs), ctx.t, dim=0))


class _GspBar(torch.autograd.Function):
    """g_sp_bar：前向 reduce-scatter（部分和加起来、沿序列切开），反向 all-gather"""

    @staticmethod
    def forward(ctx, comm, *zs):
        ctx.comm, ctx.t = comm, len(zs)
        comm.log('reduce_scatter', zs[0].numel())
        return tuple(c.clone() for c in torch.chunk(sum(zs), len(zs), dim=0))

    @staticmethod
    def backward(ctx, *gs):
        ctx.comm.log('all_gather', gs[0].numel())
        full = torch.cat(gs, dim=0)
        return (None,) + tuple(full.clone() for _ in range(ctx.t))


WEIGHTS = ('wq', 'wk', 'wv', 'wo', 'a', 'b')
COLUMN = ('wq', 'wk', 'wv', 'a')  # 按列切（attention 按 head 切 Q、K、V 的投影）
ROW = ('wo', 'b')  # 按行切


def make_weights(h, heads, seed=0):
    """一层的权重（float64，需要梯度）：Q、K、V、输出投影各 h × h，MLP 的 A 是 h × 4h、B 是 4h × h"""
    _check_int('h', h)
    _check_int('heads', heads)
    if h % heads:
        raise ValueError(f'h = {int(h)} must be divisible by the {int(heads)} heads')
    g = torch.Generator().manual_seed(int(seed))
    shapes = {'wq': (h, h), 'wk': (h, h), 'wv': (h, h), 'wo': (h, h), 'a': (h, 4 * h), 'b': (4 * h, h)}
    return {k: (torch.randn(*shapes[k], generator=g, dtype=torch.float64) / math.sqrt(shapes[k][0])).requires_grad_() for k in WEIGHTS}


def shard_weights(w, t, heads):
    """切给 t 张卡：Q、K、V 和 A 按列切（每张卡 heads/t 个 head），输出投影和 B 按行切；每一片是新的叶子张量"""
    _check_int('t', t)
    if heads % t:
        raise ValueError(f'the {int(heads)} heads must be divisible by t = {int(t)}')
    return [{k: torch.chunk(w[k].detach(), t, dim=1 if k in COLUMN else 0)[i].clone().requires_grad_() for k in WEIGHTS} for i in range(t)]


def _attention(x, wq, wk, wv, heads):
    """因果的多头 attention（不带输出投影）；x 是 s × h，wq、wk、wv 是 h × (heads·d)"""
    s = x.shape[0]
    d = wq.shape[1] // heads
    q, k, v = (torch.reshape(x @ w, (s, heads, d)).transpose(0, 1) for w in (wq, wk, wv))
    scores = q @ k.transpose(1, 2) / math.sqrt(d)
    mask = torch.ones(s, s, dtype=torch.bool).triu(1)
    p = torch.softmax(scores.masked_fill(mask, float('-inf')), dim=-1)
    return (p @ v).transpose(0, 1).reshape(s, heads * d)


def dense_layer(x, w, heads):
    """不切的一层（pre-LN，LayerNorm 不带参数，没有 dropout）：x 是 s × h（b = 1）"""
    h = x.shape[1]
    x = x + _attention(F.layer_norm(x, (h,)), w['wq'], w['wk'], w['wv'], heads) @ w['wo']
    return x + F.gelu(F.layer_norm(x, (h,)) @ w['a'], approximate='tanh') @ w['b']


def tp_layer(x, shards, heads, comm, sp=False):
    """切到 t 张卡上的一层：sp=False 时 x 是完整的 s × h，LayerNorm 和残差在每张卡上重复做，块前是 f、块后是 g；
    sp=True 时 x 是 t 段按序列切的 s/t × h，LayerNorm 和残差只做自己那一段，块前是 g_sp、块后是 g_sp_bar。返回和 x 一样摆法的输出"""
    t = len(shards)
    seq = list(x) if sp else None
    h = (seq[0] if sp else x).shape[1]

    def block(inp, fn):
        if sp:
            ins = _Gsp.apply(comm, *[F.layer_norm(x_i, (h,)) for x_i in inp])
            outs = _GspBar.apply(comm, *[fn(x_i, p) for x_i, p in zip(ins, shards)])
            return [x_i + o for x_i, o in zip(inp, outs)]
        ins = _F.apply(F.layer_norm(inp, (h,)), t, comm)
        return inp + _G.apply(comm, *[fn(x_i, p) for x_i, p in zip(ins, shards)])

    def attn(x_i, p):
        return _attention(x_i, p['wq'], p['wk'], p['wv'], heads // t) @ p['wo']

    def mlp(x_i, p):
        return F.gelu(x_i @ p['a'], approximate='tanh') @ p['b']

    return block(block(seq if sp else x, attn), mlp)
