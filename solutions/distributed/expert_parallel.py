"""专家并行（expert-parallel 的解法）：一层 MoE 分在 G 张卡上，每张卡放 E/G 个 expert、有 T/G 个 token，NumPy，CPU 上模拟。

前向是路由（route_topk）、按目的卡排好（permute）、dispatch 的 all-to-all、每张卡算自己的 expert、combine 的 all-to-all、
放回原位按门权重加起来；反向（ep_moe_backward）是方向反过来的两次 all-to-all，最后把门的梯度传回 router 的打分。
G 张卡用长度为 G 的列表模拟；all_to_all 把「卡 × 卡」的块转置一次（GPU i 的第 j 块送到 GPU j），不起进程组、不开 socket。
expert 是 GShard（2006.16668 v1）式 (2) 的两层 ReLU FFN，wo · ReLU(wi · x)；expert e 在 GPU ⌊e/(E/G)⌋，token t 在 GPU ⌊t/(T/G)⌋。
路由每行做 softmax，取最大的 k 个（一样大时取编号小的），在这 k 个上归一化。给容量因子时按「MoE 基础」那一页的规则排队，
先排所有 token 的第一选择、再排第二选择，同一轮按 token 顺序，每个 expert 留前 C = ⌈cf · k · T/E⌉ 个，整个 batch 一起排。
moe_forward_dense 是不切分的同一层，用来对照；字节数的函数给计算题用。
FIG_LOGITS 和 figure_* 是图的孪生，和 src/lib/ep-a2a.ts 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers
from fractions import Fraction

import numpy as np


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算（np.True_ 不是 numbers.Real，也不算）"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true、字符串原样），错误信息和 src/lib/ep-a2a.ts 的一样"""
    if isinstance(x, bool):
        return 'true' if x else 'false'
    if isinstance(x, str):
        return x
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


def _int(x):
    return _num(x) and math.isfinite(x) and x == int(x)


def _check_pos_int(name, x):
    if not (_int(x) and x > 0):
        raise ValueError(f'{name} must be a positive integer, got {_js(x)}')


def _softmax_rows(logits):
    """eaSoftmax 的孪生，按行做；每行先减去最大值"""
    rows = [list(r) for r in logits]
    for r in rows:
        if not (len(r) > 0 and all(_num(v) and math.isfinite(v) for v in r)):
            raise ValueError(f'a row of finite logits, got {", ".join(_js(v) for v in r)}')
    z = np.array(rows, dtype=float)
    ex = np.exp(z - z.max(axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)


def _check_route(logits, k):
    """eaRoute 的守卫，顺序和信息都一样"""
    if len(logits) == 0:
        raise ValueError('at least one token, got 0')
    e = len(logits[0])
    if not all(len(r) == e for r in logits):
        raise ValueError('every token has the same number of logits')
    if not (_int(k) and 1 <= k <= e):
        raise ValueError(f'k must be an integer in [1, {e}], got {_js(k)}')


def _check_layout(n_tokens, n_experts, gpus):
    _check_pos_int('the number of GPUs', gpus)
    if n_experts % gpus:
        raise ValueError(f'the experts must split evenly over the GPUs, got E = {n_experts}, G = {gpus}')
    if n_tokens % gpus:
        raise ValueError(f'the tokens must split evenly over the GPUs, got T = {n_tokens}, G = {gpus}')


def expert_gpu(e, n_experts, gpus):
    """expert e 在哪张卡上：GPU ⌊e/(E/G)⌋（eaGpuOf 的孪生）"""
    if not (_int(e) and 0 <= e < n_experts):
        raise ValueError(f'an expert in [0, {n_experts - 1}], got {_js(e)}')
    return int(e) // (n_experts // gpus)


def token_gpu(t, n_tokens, gpus):
    """token t 在哪张卡上：GPU ⌊t/(T/G)⌋（eaHomeOf 的孪生）"""
    if not (_int(t) and 0 <= t < n_tokens):
        raise ValueError(f'a token in [0, {n_tokens - 1}], got {_js(t)}')
    return int(t) // (n_tokens // gpus)


def capacity(n_tokens, n_experts, k, cf):
    """容量 C = ⌈cf · k · T/E⌉，和「MoE 基础」那一页的定义一样（eaCapacity 的孪生）"""
    if not all(_int(v) and v > 0 for v in (n_tokens, n_experts, k)):
        raise ValueError(f'tokens, experts and k must be positive integers, got {_js(n_tokens)}, {_js(n_experts)}, {_js(k)}')
    if not (_num(cf) and math.isfinite(cf) and cf > 0):
        raise ValueError(f'the capacity factor must be a positive finite number, got {_js(cf)}')
    return math.ceil(cf * k * n_tokens / n_experts)


def ffn(w, x):
    """GShard 式 (2) 的 expert：wo · ReLU(wi · x)，x 的每一行是一个 token"""
    return np.maximum(x @ w['wi'], 0) @ w['wo']


def _split(rows, experts, sizes):
    """按 send 的一行把排好的份切成 G 块，每块连同每份要去的 expert 一起发"""
    cut = np.cumsum(sizes)[:-1]
    return list(zip(np.split(rows, cut), np.split(experts, cut)))


def _check_forward(x, logits, experts, k, gpus, capacity_factor):
    if not (isinstance(x, np.ndarray) and x.ndim == 2 and np.all(np.isfinite(x))):
        raise ValueError('x must be a 2-D array of finite numbers, one row per token')
    _check_route(logits, k)
    t, e = len(logits), len(logits[0])
    if len(x) != t:
        raise ValueError(f'one row of logits per token, got {t} rows for {len(x)} tokens')
    if len(experts) != e:
        raise ValueError(f'one expert per logit, got {len(experts)} experts for {e} logits')
    _check_layout(t, e, gpus)
    if capacity_factor is not None:
        capacity(t, e, k, capacity_factor)


def _check_dy(dy, o):
    if not (isinstance(dy, np.ndarray) and dy.shape == (o.shape[0], o.shape[2]) and np.all(np.isfinite(dy))):
        raise ValueError(f'dy must be a finite array of the output shape {o.shape[0]} × {o.shape[2]}')


# @region:main
def route_topk(logits, k):
    # @step:1 每行做 softmax，取最大的 k 个（一样大时取编号小的，和不切分的层一样），在这 k 个上归一化
    _check_route(logits, k)
    p = _softmax_rows(logits)
    idx = np.argsort(-p, axis=1, kind='stable')[:, :k]  # @hl:route
    top = np.take_along_axis(p, idx, axis=1)
    return idx, top / top.sum(axis=1, keepdims=True)


def capacity_keep(idx, n_experts, cap):
    # @step:2 给容量时先排所有 token 的第一选择，再排第二选择，同一轮按 token 顺序，每个 expert 留前 cap 个
    keep = np.zeros(idx.shape, dtype=bool)
    seen = np.zeros(n_experts, dtype=int)
    for j in range(idx.shape[1]):
        for t in range(idx.shape[0]):
            # ⚠️ 这里整个 batch 一起排，要知道所有卡的路由；GShard 把 token 分成组，每组各自排队（2006.16668 v1 §2.2）
            keep[t, j] = seen[idx[t, j]] < cap  # @hl:expert
            seen[idx[t, j]] += 1
    return keep


def permute(idx, keep, gpus, n_experts):
    # @step:3 每张卡把自己要发的份按目的卡排好；目的卡是 ⌊e/(E/G)⌋，同一张目的卡里按 token、再按第几选择
    n = len(idx) // gpus
    order, send = [], []
    for r in range(gpus):
        t, j = np.nonzero(keep[r * n:(r + 1) * n])  # 行优先：token 在前，第几选择在后
        t = t + r * n
        dst = idx[t, j] // (n_experts // gpus)
        o = np.argsort(dst, kind='stable')  # @hl:permute
        order.append((t[o], j[o]))
        send.append(np.bincount(dst, minlength=gpus))
    return order, np.array(send)


def all_to_all(chunks):
    # @step:4 all-to-all 让 GPU i 的第 j 块送到 GPU j，GPU j 收到的块按发出的卡 0、1、…、G − 1 排，就是「卡 × 卡」的块转置一次
    g = len(chunks)
    return [[chunks[i][j] for i in range(g)] for j in range(g)]


def ep_moe_forward(x, logits, experts, k, gpus, capacity_factor=None):
    _check_forward(x, logits, experts, k, gpus, capacity_factor)
    idx, gate = route_topk(logits, k)
    T, E = len(x), len(experts)
    keep = np.ones(idx.shape, dtype=bool)
    if capacity_factor is not None:
        keep = capacity_keep(idx, E, capacity(T, E, k, capacity_factor))
    order, send = permute(idx, keep, gpus, E)
    # @step:5 dispatch 前，每张卡按 send 的一行把排好的份切成 G 块，连同每份去哪个 expert 一起发
    chunks = [_split(x[t], idx[t, j], send[r]) for r, (t, j) in enumerate(order)]
    recv = all_to_all(chunks)  # @hl:dispatch
    # @step:6 每张卡只有自己的 E/G 个 expert，收到的行按 expert 挑出来算，结果放回原来的行，块的大小不变
    epg = E // gpus
    outs, saved = [], []
    for g, blocks in enumerate(recv):
        xs = np.concatenate([b[0] for b in blocks])
        es = np.concatenate([b[1] for b in blocks])
        ys = np.zeros(xs.shape)
        for e in np.unique(es):
            # ⚠️ 用的是这张卡上的 expert 表，放错卡的份会算错或越界，不会悄悄算对
            ys[es == e] = ffn(experts[g * epg:(g + 1) * epg][e - g * epg], xs[es == e])  # @hl:expert
        outs.append(np.split(ys, np.cumsum([len(b[0]) for b in blocks])[:-1]))
        saved.append((xs, es))
    # @step:7 combine 把结果原路送回，份数矩阵是 dispatch 的转置
    back = all_to_all(outs)  # @hl:combine
    # @step:8 unpermute 把收回的份放回 permute 之前的（token, 第几选择），再按门权重加起来；被丢掉的那份是 0
    o = np.zeros(idx.shape + (x.shape[1],))
    for r, (t, j) in enumerate(order):
        o[t, j] = np.concatenate(back[r])  # @hl:unpermute
    y = (gate[..., None] * o).sum(axis=1)  # @hl:unpermute
    cache = dict(idx=idx, gate=gate, order=order, send=send, o=o, saved=saved,
                 experts=experts, gpus=gpus)
    return y, cache


def ep_moe_backward(dy, cache):
    # @step:9 反向先在本卡算，每份输出的梯度是门权重乘 dy，门的梯度是 dy 和这一份输出的内积
    idx, gate, order, send = cache['idx'], cache['gate'], cache['order'], cache['send']
    _check_dy(dy, cache['o'])
    dgate = (dy[:, None, :] * cache['o']).sum(axis=2)
    chunks = [_split(gate[t, j, None] * dy[t], idx[t, j], send[r])
              for r, (t, j) in enumerate(order)]
    # @step:10 combine 的反向把这些梯度按 dispatch 的方向送到 expert 所在的卡，份数矩阵还是 send
    recv = all_to_all(chunks)  # @hl:bwd
    experts, epg = cache['experts'], len(cache['experts']) // cache['gpus']
    grads = [{'wi': np.zeros(w['wi'].shape), 'wo': np.zeros(w['wo'].shape)}
             for w in experts]
    outs = []
    for g, blocks in enumerate(recv):
        (xs, es), dys = cache['saved'][g], np.concatenate([b[0] for b in blocks])
        dxs = np.zeros(xs.shape)
        for e in np.unique(es):
            m, w = es == e, experts[g * epg:(g + 1) * epg][e - g * epg]
            a = xs[m] @ w['wi']
            dh = (dys[m] @ w['wo'].T) * (a > 0)
            # 💡 expert 的权重梯度只在它自己的卡上算，专家并行不为它通信；数据并行的副本之间照常 all-reduce
            grads[e]['wo'] += np.maximum(a, 0).T @ dys[m]
            grads[e]['wi'] += xs[m].T @ dh
            dxs[m] = dh @ w['wi'].T
        outs.append(np.split(dxs, np.cumsum([len(b[0]) for b in blocks])[:-1]))
    # @step:11 dispatch 的反向把输入的梯度按 combine 的方向送回 token 所在的卡，一个 token 的几份加起来
    back = all_to_all(outs)  # @hl:bwd
    dx = np.zeros(dy.shape)
    for r, (t, j) in enumerate(order):
        np.add.at(dx, t, np.concatenate(back[r]))
    # @step:12 门是选中的 k 个打分上的 softmax，梯度按 softmax 的公式传回打分，没选中的打分梯度是 0
    dlogits = np.zeros((len(dy), len(experts)))
    dsel = gate * (dgate - (gate * dgate).sum(axis=1, keepdims=True))
    np.put_along_axis(dlogits, idx, dsel, axis=1)
    return dx, dlogits, grads
# @endregion


def moe_forward_dense(x, logits, experts, k, capacity_factor=None):
    """不切分的同一层：每个 token 逐个算它选的、没被丢掉的 expert，按门权重加起来（相加的顺序和 ep_moe_forward 一样）"""
    _check_forward(x, logits, experts, k, 1, capacity_factor)
    idx, gate = route_topk(logits, k)
    T, E = len(x), len(experts)
    keep = np.ones(idx.shape, dtype=bool)
    if capacity_factor is not None:
        keep = capacity_keep(idx, E, capacity(T, E, k, capacity_factor))
    o = np.zeros(idx.shape + (x.shape[1],))
    for t in range(T):
        for j in range(k):
            if keep[t, j]:
                o[t, j] = ffn(experts[idx[t, j]], x[t:t + 1])[0]
    return (gate[..., None] * o).sum(axis=1)


def send_counts(idx, keep, gpus, n_experts):
    """dispatch 的份数矩阵，直接按定义数：send[i][j] 是 GPU i 上的 token 发给 GPU j 上的 expert 的份数"""
    _check_layout(len(idx), n_experts, gpus)
    s = np.zeros((gpus, gpus), dtype=int)
    for t in range(len(idx)):
        for j in range(idx.shape[1]):
            if keep[t, j]:
                s[token_gpu(t, len(idx), gpus), expert_gpu(idx[t, j], n_experts, gpus)] += 1
    return s


def wire_copies(send):
    """一次 all-to-all 过网络的份数：不在对角线上的（对角线上的留在本卡）"""
    return int(np.sum(send) - np.trace(send))


def a2a_bytes_per_token(k, gpus, bytes_per_copy):
    """token 平均分在各卡上、路由和 token 在哪张卡无关时，一次 all-to-all 平均每个 token 过网络的字节：k 份里平均 (G − 1)/G 份在别的卡上，精确的分数"""
    _check_pos_int('k', k)
    _check_pos_int('the number of GPUs', gpus)
    _check_pos_int('the bytes per copy', bytes_per_copy)
    return Fraction(k * bytes_per_copy * (gpus - 1), gpus)


def training_bytes_per_token(k, gpus, hidden, fp8=False, scale_bytes=0):
    """MoE 层不重算时一层每步的四次 all-to-all（前向 dispatch、combine，反向两次）平均每个 token 过网络的字节。
    都按 BF16（每个元素 2 字节）；fp8 时前向的 dispatch 和反向第一次（送进 down-projection 的梯度）按每个元素 1 字节、
    另加 scale_bytes 字节的缩放因子，两次 combine 留在 BF16（本页对 2412.19437 v2 §3.3.3 的读法）"""
    _check_pos_int('the hidden size', hidden)
    if not isinstance(fp8, bool):
        raise ValueError(f'fp8 must be True or False, got {fp8!r}')
    if not (_int(scale_bytes) and scale_bytes >= 0):
        raise ValueError(f'the scale bytes must be a non-negative integer, got {_js(scale_bytes)}')
    bf16 = a2a_bytes_per_token(k, gpus, 2 * hidden)
    first = a2a_bytes_per_token(k, gpus, hidden + scale_bytes) if fp8 else bf16
    return 2 * first + 2 * bf16


# 图的设定：和 src/lib/ep-a2a.ts 一样
FIG_G, FIG_E, FIG_K, FIG_T = 4, 8, 2, 16
FIG_HIDDEN, FIG_NBYTES, FIG_CF, FIG_FEAT = 7168, 2, 1, 0
FIG_LOGITS = (
    (1.0, 0.2, 2.0, 0.5, -0.3, 0.1, 0.4, -0.5),
    (-0.2, -0.4, 1.6, -0.5, 1.1, -0.2, -0.5, 0.0),
    (-0.5, 1.1, -0.1, 2.0, -0.5, -0.3, 0.2, 0.5),
    (0.6, -0.5, 0.4, 1.1, -0.4, -0.5, 1.7, 0.4),
    (0.2, -0.2, 1.8, -0.5, -0.5, -0.4, 0.2, 1.1),
    (2.1, -0.2, 0.4, 1.0, -0.3, 0.1, 0.0, 0.5),
    (0.6, -0.5, 2.1, 0.3, -0.4, 1.1, -0.6, 0.2),
    (1.2, -0.2, 0.2, 0.1, 0.1, -0.1, 1.9, 0.5),
    (-0.5, 0.2, 1.6, 0.6, 0.4, -0.3, 1.1, 0.2),
    (-0.4, -0.5, 1.1, 1.7, -0.4, -0.3, -0.1, 0.4),
    (1.0, 0.5, 0.4, 0.4, 2.3, -0.1, -0.2, 0.5),
    (-0.4, -0.3, 1.1, 0.0, 0.1, -0.3, -0.6, 1.9),
    (0.5, 1.2, 2.2, 0.1, 0.2, -0.5, 0.5, 0.3),
    (-0.1, -0.1, -0.5, 0.2, -0.5, 1.8, 0.9, -0.4),
    (-0.6, -0.4, -0.5, 1.8, 1.0, 0.4, 0.1, -0.4),
    (-0.2, -0.5, 1.0, 0.6, 0.0, 0.0, -0.5, 1.8),
)


def figure_send_counts(idx):
    """eaSendCounts 的孪生：16 个 token、不丢"""
    if len(idx) != FIG_T:
        raise ValueError(f'one row per token ({FIG_T}), got {len(idx)}')
    s = np.zeros((FIG_G, FIG_G), dtype=int)
    for t, row in enumerate(idx):
        for e in row:
            s[token_gpu(t, FIG_T, FIG_G), expert_gpu(e, FIG_E, FIG_G)] += 1
    return s


def figure_kib(copies):
    """eaKiB 的孪生：每份 7,168 个 BF16 = 14,336 字节 = 14 KiB，千位用逗号分开，数和单位之间是不断行的空格；只收非负整数"""
    if not (_int(copies) and copies >= 0):
        raise ValueError(f'copies must be a non-negative integer, got {_js(copies)}')
    return f'{int(copies) * FIG_HIDDEN * FIG_NBYTES // 1024:,}\u00a0KiB'


def figure_f3(x):
    """eaF3 的孪生：[0, 1] 里的数按 toFixed(3) 打印（按精确的二进制值取三位小数，正好在中点时取大的）"""
    if not (_num(x) and 0 <= x <= 1):
        raise ValueError(f'a probability in [0, 1], got {_js(x)}')
    return f'{decimal.Decimal(float(x)).quantize(decimal.Decimal("0.001"), rounding=decimal.ROUND_HALF_UP):f}'


def figure_readouts():
    """eaReadouts 的孪生：图下面的读数，字符串和 TypeScript 的逐个一样"""
    idx, gate = route_topk(FIG_LOGITS, FIG_K)
    prob = np.take_along_axis(_softmax_rows(FIG_LOGITS), idx, axis=1)
    s = figure_send_counts(idx)
    recv = [int(s[:, j].sum() - s[j, j]) for j in range(FIG_G)]
    back = [int(s.T[i].sum() - s[i, i]) for i in range(FIG_G)]
    loads = [int(c) for c in np.bincount(idx.reshape(-1), minlength=FIG_E)]
    gpus = [int(c) for c in s.sum(axis=0)]
    copies = FIG_T * FIG_K
    cap = capacity(FIG_T, FIG_E, FIG_K, FIG_CF)
    busy = gpus.index(max(gpus))
    wire = wire_copies(s)
    slash = lambda v: ' / '.join(_js(c) for c in v)
    gpu = lambda g: f'GPU\u00a0{g}'
    return {
        'copies': _js(copies),
        'perExpert': _js(copies / FIG_E),
        'perGpu': _js(copies / FIG_G),
        'send': [slash(r) for r in s],
        'local': _js(int(np.trace(s))),
        'wire': _js(wire),
        'copyKiB': figure_kib(1),
        'wireKiB': figure_kib(wire),
        'recvGpu': gpu(recv.index(max(recv))),
        'recvN': _js(max(recv)),
        'recvKiB': figure_kib(max(recv)),
        'recvMean': _js(wire / FIG_G),
        'experts': slash(loads),
        'gpus': slash(gpus),
        'busyGpu': gpu(busy),
        'busyN': _js(gpus[busy]),
        'ratio': _js(gpus[busy] / (copies / FIG_G)),
        'cap': _js(cap),
        'over': _js(sum(max(0, c - cap) for c in loads)),
        'backGpu': gpu(back.index(max(back))),
        'backN': _js(max(back)),
        'p1': figure_f3(prob[FIG_FEAT][0]),
        'p2': figure_f3(prob[FIG_FEAT][1]),
        'w1': figure_f3(gate[FIG_FEAT][0]),
        'w2': figure_f3(gate[FIG_FEAT][1]),
        'a2a': '4',
        'wire4': _js(4 * wire),
        'wire4KiB': figure_kib(4 * wire),
        'perTok': figure_kib(4 * wire / FIG_T),
    }
