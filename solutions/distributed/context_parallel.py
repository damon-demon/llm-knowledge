"""上下文并行（context-parallel 的解法）：因果的 Ring Attention、两种切法和 Ulysses 的 all-to-all，NumPy。

N 张卡用长度为 N 的列表模拟，第 r 个元素是 GPU r 上的数组；ring 上的传递和 all-to-all 都在列表上做，Log 记下 ring 的每一块
（第几轮、哪张卡、手里的 K、V 来自哪张卡、query 块、key 块、种类）、每一次传递（第几轮、从、到、元素数）和每一次 all-to-all
每张卡发给别的卡的元素数。不起进程组、不开 socket。
序列切成 2N 块：contiguous_layout 让 GPU r 拿第 2r、2r + 1 块，head_tail_layout 让它拿第 r、2N − 1 − r 块（2407.21783 v3 §3.3.2）。
ring_attention 的第 j 轮（从 0 数）GPU r 手里是 GPU (r − j) mod N 的那几块 K、V，算完发给 GPU r + 1、收 GPU r − 1 的
（2310.01889 v4 §3），N 轮传 N − 1 次。key 块在 query 块前面的整块不用 mask，同一块的对角块按全局位置加因果 mask，
key 块在 query 块后面的整块被 mask 掉、不算；每一块算出归一化的输出和每行的 lse，按 lse 合并（和 flash-attention 页
split-KV 的合并是同一个式子）。每块 query 在第 0 轮先算到自己的对角块，所以它的第一块就是状态，用不到 (0, −inf) 这个单位元。
ulysses_all_to_all 把「每卡一段序列、全部 a 个 head」换成「每卡整条序列、a/N 个 head」，ulysses_all_to_all_inverse 换回来；
ulysses_attention 在两次之间各算各的 head（2309.14509 v2 §3.1）。GQA 时 K、V 只有 a_kv 个 head：a_kv 是 N 的倍数就照样切，
N 是 a_kv 的倍数就先把每个 K、V 的 head 复制 N/a_kv 份再换（本页推的），别的情况不收。
figure_* 是图的孪生，和 src/lib/cp-ring.ts 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers

import numpy as np


def _num(x):
    """和 TypeScript 的 number 对应：int、float 都算，bool 不算（NumPy 的 bool 也不是 numbers.Real）"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true、字符串原样），错误信息和 src/lib/cp-ring.ts 的一样"""
    if isinstance(x, (bool, np.bool_)):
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


def _check_gpus(n):
    if not (_int(n) and n > 0):
        raise ValueError(f'the GPU count must be a positive integer, got {_js(n)}')


def _check_chunks(layout):
    """每张卡的块数一样（不是 0 块），所有的块合起来正好是 0 到 2N − 1 这样的连续编号、每块只在一张卡上"""
    ok = isinstance(layout, (list, tuple)) and len(layout) > 0 and all(isinstance(cs, (list, tuple)) for cs in layout)
    if ok:
        flat = [c for cs in layout for c in cs]
        ok = len(layout[0]) > 0 and all(len(cs) == len(layout[0]) for cs in layout)
        ok = ok and all(_int(c) for c in flat) and sorted(flat) == list(range(len(flat)))
    if not ok:
        raise ValueError(f'the layout must give every GPU the same number of chunks and each chunk to exactly one GPU, got {layout!r}')
    return len(layout), len(layout) * len(layout[0])


def _check_qkv(q, k, v):
    arrays = isinstance(q, np.ndarray) and isinstance(k, np.ndarray) and isinstance(v, np.ndarray)
    if not (arrays and q.ndim >= 2 and q.shape == k.shape and v.shape[:-1] == q.shape[:-1]):
        raise ValueError('q, k and v must be arrays shaped (..., s, d), (..., s, d) and (..., s, d_v)')
    if not all(np.all(np.isfinite(x)) for x in (q, k, v)):
        raise ValueError('q, k and v must be finite')


def _check_ring(q, k, v, layout):
    n, chunks = _check_chunks(layout)
    _check_qkv(q, k, v)
    c = q.shape[-2] // chunks
    if c * chunks != q.shape[-2]:
        raise ValueError(f'the sequence length {q.shape[-2]} must be divisible by the {chunks} chunks')
    return n, c


def _check_heads(a, n):
    if a % n:
        raise ValueError(f'the head count must be divisible by the GPU count, got {a} heads on {int(n)} GPUs')


def _check_seq(s, n):
    if s % n:
        raise ValueError(f'the sequence length must be divisible by the GPU count, got {s} on {int(n)} GPUs')


class Log:
    """ring 的每一块 (j, r, src, q 块, k 块, 种类)、每一次传递 (j, 从, 到, 元素数)，每一次 all-to-all 每张卡发给别的卡的元素数"""

    def __init__(self):
        self.blocks = []
        self.sends = []
        self.a2a = []


def attention(q, k, v, causal=True):
    """不切的 softmax attention（每个 head 各算各的），返回输出和每行的 lse；causal 时第 i 个 query 只看前 i + 1 个 key"""
    _check_qkv(q, k, v)
    pos = np.arange(q.shape[-2])
    return block_attention(q, k, v, pos, pos) if causal else block_attention(q, k, v)


# @region:main
def contiguous_layout(n):
    # @step:1 序列切成 2n 块；按顺序切时 GPU r 拿第 2r、2r + 1 块，头尾配对时拿第 r 块和第 2n − 1 − r 块
    _check_gpus(n)
    return [[2 * r, 2 * r + 1] for r in range(n)]


def head_tail_layout(n):
    _check_gpus(n)
    return [[r, 2 * n - 1 - r] for r in range(n)]


def block_attention(q, k, v, q_pos=None, k_pos=None):
    # @step:2 一块 query 对一块 key，给了全局位置就加因果 mask（key 的位置不超过 query 的才看得见）
    s = q @ k.swapaxes(-1, -2) / math.sqrt(q.shape[-1])
    if q_pos is not None:
        s = np.where(k_pos[None, :] <= q_pos[:, None], s, -np.inf)
    m = s.max(axis=-1, keepdims=True)
    p = np.exp(s - m)
    l = p.sum(axis=-1, keepdims=True)
    # 返回归一化的输出和每行的 lse = m + log l
    return (p @ v) / l, (m + np.log(l))[..., 0]


def merge(o, lse, o_new, lse_new):
    # @step:3 两段按每行的 lse 合并，lse 取两段的 logsumexp，每段的权重 e^(lse_段 − lse) 按行加起来是 1
    out = np.logaddexp(lse, lse_new)
    w, w_new = np.exp(lse - out)[..., None], np.exp(lse_new - out)[..., None]
    return w * o + w_new * o_new, out


def block_kind(qc, kc, causal=True):
    # @step:4 第 qc 块 query 对第 kc 块 key，kc < qc 是整块，kc = qc 是对角块，kc > qc 整块被 mask 掉，不算
    if not causal or kc < qc:
        return 'full'
    return 'diag' if kc == qc else 'skip'


def ring_attention(q, k, v, layout, causal=True, log=None):
    n, c = _check_ring(q, k, v, layout)  # GPU 数，每块的 token 数
    log = Log() if log is None else log
    pos = [np.concatenate([np.arange(x * c, (x + 1) * c) for x in cs]) for cs in layout]
    # 每卡留着自己那几块的 Q；K、V 连同「来自哪张卡」一起在环上转
    kv = [(r, k[..., p, :], v[..., p, :]) for r, p in enumerate(pos)]
    numel = kv[0][1].size + kv[0][2].size
    state = [{} for _ in range(n)]
    for j in range(n):
        for r, (src, k_h, v_h) in enumerate(kv):
            # @step:5 第 j 轮 GPU r 手里是 GPU (r − j) mod n 的 K、V；算完的块按 lse 合并进这块 query 的状态
            for a, qc in enumerate(layout[r]):
                qp = pos[r][a * c:(a + 1) * c]
                for b, kc in enumerate(layout[src]):
                    kind = block_kind(qc, kc, causal)
                    log.blocks.append((j, r, src, qc, kc, kind))
                    if kind == 'skip':  # @hl:skip
                        continue
                    kb = slice(b * c, (b + 1) * c)
                    args = (q[..., qp, :], k_h[..., kb, :], v_h[..., kb, :])
                    if kind == 'full':
                        o_b, l_b = block_attention(*args)  # @hl:full
                    else:
                        o_b, l_b = block_attention(*args, qp, pos[src][kb])  # @hl:diag
                    st = state[r].get(qc)
                    state[r][qc] = (o_b, l_b) if st is None else merge(*st, o_b, l_b)
        if j < n - 1:
            # @step:6 算完把手里的 K、V 发给下一张卡、收上一张卡的；n 轮只传 n − 1 次
            log.sends += [(j, r, (r + 1) % n, numel) for r in range(n)]
            kv = [kv[(r - 1) % n] for r in range(n)]  # @hl:ring
    # 每卡按自己那几块的顺序把输出和 lse 拼起来
    outs = [np.concatenate([state[r][x][0] for x in layout[r]], -2) for r in range(n)]
    lses = [np.concatenate([state[r][x][1] for x in layout[r]], -1) for r in range(n)]
    return outs, lses


def ulysses_all_to_all(shards, log=None):
    # @step:7 Ulysses 把每卡一段序列、全部 a 个 head 换成每卡整条序列、a/n 个 head，GPU r 把第 i 组 head 发给 GPU i
    n, a = _check_shards(shards)
    _check_heads(a, n)
    g = a // n
    recv = all_to_all([[x[i * g:(i + 1) * g] for i in range(n)] for x in shards], log)
    # GPU i 收到的 n 段按序列的顺序拼起来
    return [np.concatenate(parts, axis=1) for parts in recv]


def ulysses_all_to_all_inverse(parts, log=None):
    # 反过来：每卡整条序列、a/n 个 head → 每卡一段序列、全部 head
    n, _ = _check_shards(parts)
    s = parts[0].shape[1]
    _check_seq(s, n)
    c = s // n
    recv = all_to_all([[x[:, r * c:(r + 1) * c] for r in range(n)] for x in parts], log)
    return [np.concatenate(p, axis=0) for p in recv]
# @endregion


def _check_shards(xs):
    ok = isinstance(xs, (list, tuple)) and len(xs) > 0 and all(isinstance(x, np.ndarray) and x.ndim == 3 for x in xs)
    if not (ok and all(x.shape == xs[0].shape for x in xs) and all(np.all(np.isfinite(x)) for x in xs)):
        raise ValueError('needs a non-empty list of finite arrays shaped (heads, sequence, d), the same on every GPU')
    return len(xs), xs[0].shape[0]


def all_to_all(send, log=None):
    """send[r][i] 是 GPU r 发给 GPU i 的数组；返回 recv，recv[i][r] 是 GPU i 从 GPU r 收到的（拷贝）。发给自己的不过网络，不记"""
    n = len(send)
    if log is not None:
        log.a2a.append([sum(send[r][i].size for i in range(n) if i != r) for r in range(n)])
    return [[send[r][i].copy() for r in range(n)] for i in range(n)]


def unshard(parts, layout, axis=-2):
    """每卡一段（按 layout 的块）拼回原来的顺序，和 torch 的 context_parallel_unshard 做的事一样"""
    _n, chunks = _check_chunks(layout)
    c = parts[0].shape[axis] // len(layout[0])
    pieces = {}
    for cs, x in zip(layout, parts):
        for a, ch in enumerate(cs):
            pieces[ch] = np.take(x, np.arange(a * c, (a + 1) * c), axis=axis)
    return np.concatenate([pieces[ch] for ch in range(chunks)], axis=axis)


def ulysses_attention(q, k, v, n, causal=True, log=None):
    """q 是 (a, s, d)，k、v 是 (a_kv, s, d)；按序列等分成 n 段放在 n 张卡上，前后各一次 all-to-all，返回每卡那段序列的输出"""
    _check_gpus(n)
    arrays = all(isinstance(x, np.ndarray) and x.ndim == 3 for x in (q, k, v))
    if not (arrays and k.shape[1:] == q.shape[1:] and v.shape[:2] == k.shape[:2]):
        raise ValueError('q must be (a, s, d), k (a_kv, s, d) and v (a_kv, s, d_v)')
    if not all(np.all(np.isfinite(x)) for x in (q, k, v)):
        raise ValueError('q, k and v must be finite')
    a, a_kv = q.shape[0], k.shape[0]
    _check_heads(a, n)
    if a % a_kv:
        raise ValueError(f'the query heads must be a multiple of the KV heads, got {a} and {a_kv}')
    if a_kv % n and n % a_kv:
        raise ValueError(f'the KV heads and the GPU count must divide one another, got {a_kv} KV heads on {int(n)} GPUs')
    if a_kv % n:
        # GQA、MQA：K、V 的 head 不够分，每个复制 n/a_kv 份，GPU r 拿到它那几个 query head 要用的那一个（本页推的）
        k, v = np.repeat(k, n // a_kv, axis=0), np.repeat(v, n // a_kv, axis=0)
    s = q.shape[1]
    _check_seq(s, n)
    c = s // n
    seq = lambda x: [x[:, r * c:(r + 1) * c] for r in range(int(n))]
    qs, ks, vs = (ulysses_all_to_all(seq(x), log) for x in (q, k, v))
    group = q.shape[0] // k.shape[0]  # 每个 K、V 的 head 配几个 query head
    outs = [attention(qi, np.repeat(ki, group, axis=0), np.repeat(vi, group, axis=0), causal)[0] for qi, ki, vi in zip(qs, ks, vs)]
    return ulysses_all_to_all_inverse(outs, log)


def causal_pairs(layout, c):
    """每卡要算的 (query, key) 对数：第 p 个 token 看前 p + 1 个；每块 c 个 token"""
    _check_chunks(layout)
    if not (_int(c) and c > 0):
        raise ValueError(f'the chunk size must be a positive integer, got {_js(c)}')
    c = int(c)
    return [sum(c * (x * c + 1) + c * (c - 1) // 2 for x in cs) for cs in layout]


def ring_kv_elements(s, h_kv, n):
    """ring 上每张卡一层的前向一共发出的 K、V 元素数：n − 1 次，每次 K、V 各 s/n 个 token × h_kv"""
    _check_gpus(n)
    return 2 * (n - 1) * s * h_kv / n


def ulysses_elements(s, h, h_kv, n):
    """Ulysses 每张卡一层的前向发出的元素数：Q、K、V、输出各一次 all-to-all，每次留下自己那 1/n，发出 (n − 1)/n"""
    _check_gpus(n)
    return (n - 1) / n * s / n * (2 * h + 2 * h_kv)


def overlap_block(flops, bandwidth):
    """2310.01889 v4 §3：一块 c 个 token 的计算 4dc²/F 不短于传 K、V 的 4cd/B，就是 c ≥ F/B（F 按 FLOP/s，B 按字节/s，bf16）"""
    if not (_num(flops) and flops > 0 and _num(bandwidth) and bandwidth > 0):
        raise ValueError(f'FLOPS and bandwidth must be positive, got {_js(flops)} and {_js(bandwidth)}')
    return flops / bandwidth


# 图的设定：和 src/lib/cp-ring.ts 一样
FIG_N = 4
FIG_LAYOUTS = ('contig', 'headtail')
FIG_KINDS = ('full', 'diag', 'skip')
FIG_STEP_COUNT = FIG_N + 1


def _fig_index(what, x, hi):
    if not (_int(x) and 0 <= x <= hi):
        raise ValueError(f'{what} is an integer in [0, {hi}], got {_js(x)}')
    return int(x)


def _fig_layout(layout):
    if layout not in FIG_LAYOUTS:
        raise ValueError(f'the layout is contig or headtail, got {_js(layout)}')


def figure_chunks(layout, r, n=FIG_N):
    """crChunks 的孪生"""
    _check_gpus(n)
    _fig_layout(layout)
    r = _fig_index('the GPU index', r, n - 1)
    return [2 * r, 2 * r + 1] if layout == 'contig' else [r, 2 * int(n) - 1 - r]


def figure_owner(layout, c, n=FIG_N):
    """crOwner 的孪生"""
    _check_gpus(n)
    _fig_layout(layout)
    c = _fig_index('the chunk index', c, 2 * n - 1)
    if layout == 'contig':
        return c // 2
    return c if c < n else 2 * int(n) - 1 - c


def figure_kind(q, k, n=FIG_N):
    """crKind 的孪生"""
    _check_gpus(n)
    q = _fig_index('the query chunk', q, 2 * n - 1)
    k = _fig_index('the key chunk', k, 2 * n - 1)
    return 'full' if k < q else 'diag' if k == q else 'skip'


def figure_src(r, j, n=FIG_N):
    """crSrc 的孪生"""
    _check_gpus(n)
    r = _fig_index('the GPU index', r, n - 1)
    j = _fig_index('the round', j, n - 1)
    return (r - j + int(n)) % int(n)


def figure_round(layout, r, j, n=FIG_N):
    """crRound 的孪生"""
    ks = figure_chunks(layout, figure_src(r, j, n), n)
    out = {'full': 0, 'diag': 0, 'skip': 0}
    for q in figure_chunks(layout, r, n):
        for k in ks:
            out[figure_kind(q, k, n)] += 1
    return out


def figure_cum(layout, r, j, n=FIG_N):
    """crCum 的孪生"""
    _check_gpus(n)
    j = _fig_index('the round', j, n - 1)
    out = {'full': 0, 'diag': 0, 'skip': 0}
    for i in range(j + 1):
        for kind, x in figure_round(layout, r, i, n).items():
            out[kind] += x
    return out


def figure_work(c):
    """crWork 的孪生：整块记 1，对角块记 1/2（本页的规则）"""
    return c['full'] + c['diag'] / 2


def figure_time(layout, j, n=FIG_N):
    """crTime 的孪生：每轮取各卡计算量的最大值，加起来"""
    _check_gpus(n)
    j = _fig_index('the round', j, n - 1)
    return sum(max(figure_work(figure_round(layout, r, i, n)) for r in range(int(n))) for i in range(j + 1))


def _fig_step(step):
    if not (_int(step) and 0 <= step < FIG_STEP_COUNT):
        raise ValueError(f'the step is an integer in [0, {FIG_STEP_COUNT - 1}], got {_js(step)}')
    return int(step)


def figure_state(layout, q, k, step):
    """crState 的孪生：第 0 步是 all；之后是本轮的 now、之前轮的 done、之后轮的 todo"""
    step = _fig_step(step)
    g, o = figure_owner(layout, q), figure_owner(layout, k)
    if step == 0:
        return 'all'
    held, j = (g - o + FIG_N) % FIG_N, step - 1
    return 'now' if held == j else 'done' if held < j else 'todo'


def figure_list(xs):
    """crList 的孪生：每卡一个数用「 / 」连起来，只收非空的非负安全整数"""
    if not (len(xs) > 0 and all(_int(x) and 0 <= x <= 2 ** 53 - 1 for x in xs)):
        raise ValueError(f'the counts are non-negative safe integers, got {", ".join(_js(x) for x in xs)}')
    return ' / '.join(_js(x) for x in xs)


def figure_readouts(step):
    """crReadouts 的孪生：第 0 步是一共要算的，之后是本轮的和到这一轮累计的；c 是按顺序切，h 是头尾配对"""
    step = _fig_step(step)
    j = FIG_N - 1 if step == 0 else step - 1
    gpus = range(FIG_N)
    cc = [figure_cum('contig', r, j) for r in gpus]
    ch = [figure_cum('headtail', r, j) for r in gpus]
    out = {
        'full-c-sum': figure_list([c['full'] for c in cc]),
        'full-h-sum': figure_list([c['full'] for c in ch]),
        'diag-c-sum': figure_list([c['diag'] for c in cc]),
        'diag-h-sum': figure_list([c['diag'] for c in ch]),
        'work-c': figure_list([figure_work(c) for c in cc]),
        'work-h': figure_list([figure_work(c) for c in ch]),
        'time-c': _js(figure_time('contig', j)),
        'time-h': _js(figure_time('headtail', j)),
    }
    if step == 0:
        out['skip-c-sum'] = figure_list([c['skip'] for c in cc])
        out['skip-h-sum'] = figure_list([c['skip'] for c in ch])
        return out
    nc = [figure_round('contig', r, j) for r in gpus]
    nh = [figure_round('headtail', r, j) for r in gpus]
    return {
        'src': figure_list([figure_src(r, j) for r in gpus]),
        'full-c': figure_list([c['full'] for c in nc]),
        'full-h': figure_list([c['full'] for c in nh]),
        'diag-c': figure_list([c['diag'] for c in nc]),
        'diag-h': figure_list([c['diag'] for c in nh]),
        'skip-c': figure_list([c['skip'] for c in nc]),
        'skip-h': figure_list([c['skip'] for c in nh]),
        **out,
    }
