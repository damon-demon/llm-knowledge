"""集合通信与数据并行（collectives-ddp 的解法）：在 NumPy 里模拟 N 张卡上的 all-reduce（ring、recursive doubling、分层），
α-β 模型下三种算法的时间，DDP 按梯度就绪的顺序装桶、桶和反向的重叠，以及梯度累积时只在最后一个 micro-batch 同步（CPU 上的 torch）。

每张卡的缓冲区是一个 NumPy 数组，「卡」就是列表里的下标；没有进程组，也不开 socket。三种 all-reduce 都返回每张卡上的结果（新数组，不改调用者的）
和每一次发送 (发送方, 接收方, 元素数)，测试按它核对每张卡发了多少、发给谁。figure_* 是图的孪生，和 src/lib/collectives.ts 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers

import numpy as np


def _num(x):
    """和 TypeScript 的 number 对应：int、float 和 NumPy 的数都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _js(x):
    """标量按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true），错误信息和 src/lib/collectives.ts 的一样"""
    if isinstance(x, (bool, np.bool_)):
        return 'true' if x else 'false'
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


def _check_bufs(bufs):
    if not (isinstance(bufs, (list, tuple)) and len(bufs) >= 1 and all(isinstance(b, np.ndarray) for b in bufs)):
        raise ValueError('needs a non-empty list of NumPy arrays, one per GPU')
    if any(b.shape != bufs[0].shape for b in bufs) or bufs[0].ndim != 1 or bufs[0].size == 0:
        raise ValueError('every GPU needs a non-empty 1-D buffer of the same length')
    if not all(np.issubdtype(b.dtype, np.floating) and np.all(np.isfinite(b)) for b in bufs):
        raise ValueError('the buffers must hold finite floating-point numbers')


def _check_alg(algo, n, m, g, coefs):
    if algo not in ('ring', 'rd', 'hier'):
        raise ValueError(f'the algorithm is one of ring, rd, hier, got {algo}')
    if not (_int(g) and g >= 1 and int(g) & (int(g) - 1) == 0 and _int(n) and n >= 2 * g and n % g == 0 and int(n // g) & int(n // g - 1) == 0):
        raise ValueError(f'needs g a power of 2 and n = g times a power of 2, at least two nodes: n = {_js(n)}, g = {_js(g)}')
    if not (_num(m) and math.isfinite(m) and m > 0):
        raise ValueError(f'a message size must be a positive finite number, got {_js(m)}')
    if not all(_num(x) and math.isfinite(x) and x >= 0 for x in coefs):
        raise ValueError('the latencies and the times per byte must be non-negative finite numbers')


def _check_sizes(sizes, caps):
    if not (len(sizes) > 0 and all(_num(x) and math.isfinite(x) and x > 0 for x in sizes)):
        raise ValueError('the gradient sizes must be a non-empty list of positive finite numbers')
    if not (len(caps) > 0 and all(_num(c) and math.isfinite(c) and c > 0 for c in caps)):
        raise ValueError('the bucket caps must be a non-empty list of positive finite numbers')


def _check_nodes(bufs, g):
    n = len(bufs)
    if not (_int(g) and 1 <= g <= bufs[0].size and n % g == 0):
        raise ValueError(f'needs a whole number of nodes and at least g elements per buffer: {n} GPUs of {bufs[0].size}, {_js(g)} per node')


def _check_spans(ready, comm):
    if not (len(ready) == len(comm) > 0 and all(_num(x) and math.isfinite(x) and x >= 0 for x in [*ready, *comm])):
        raise ValueError('needs the same non-zero number of ready times and communication times, all non-negative and finite')


# @region:main
def ring_all_reduce(bufs):
    """ring：每张卡把缓冲区切成 N 片，先 reduce-scatter、再 all-gather，
    每一步只发给右边的卡（rank + 1）"""
    _check_bufs(bufs)
    n = len(bufs)
    parts = [np.array_split(b.copy(), n) for b in bufs]
    sends = []
    # @step:1 reduce-scatter 走 N − 1 步，第 s 步 rank r 把第 (r − s) 片发给右边，右边加到自己那片上
    for s in range(n - 1):
        msgs = [(r, (r - s) % n, parts[r][(r - s) % n].copy()) for r in range(n)]
        for r, c, data in msgs:
            parts[(r + 1) % n][c] += data
            sends.append((r, (r + 1) % n, data.size))
    # @step:2 这时 rank r 的第 (r + 1) 片已经加全，all-gather 再走 N − 1 步，收到的片直接覆盖
    for s in range(n - 1):
        msgs = [(r, (r + 1 - s) % n, parts[r][(r + 1 - s) % n].copy()) for r in range(n)]
        for r, c, data in msgs:
            parts[(r + 1) % n][c] = data
            sends.append((r, (r + 1) % n, data.size))
    return [np.concatenate(p) for p in parts], sends  # @hl:ring


def recursive_doubling_all_reduce(bufs):
    """recursive doubling：第 k 步和 rank ^ 2^k 交换整个缓冲区、相加，N 是 2 的幂时 log₂N 步；
    N 不是 2 的幂时先把多出来的 extra = N − 2^⌊log₂N⌋ 张折进去
    （前 2·extra 张里偶数号发给右边的奇数号），最后再把结果发回去"""
    _check_bufs(bufs)
    n = len(bufs)
    p = 1 << (n.bit_length() - 1)
    extra = n - p
    cur = [b.copy() for b in bufs]
    sends = []
    # @step:3 N 不是 2 的幂时，前 2·extra 张卡里的偶数号先把缓冲区加到右边的奇数号上
    for r in range(0, 2 * extra, 2):
        cur[r + 1] = cur[r + 1] + cur[r]
        sends.append((r, r + 1, cur[r].size))
    # 参加的 p 张卡，下标 i 是新的序号
    ranks = [r for r in range(n) if r >= 2 * extra or r % 2 == 1]
    # @step:4 剩下 2 的幂张卡，第 k 步和 i ^ k 交换整个缓冲区、相加
    k = 1
    while k < p:
        # 💡 i 和 i ^ k 互为伙伴，两两交换，每张卡上的结果一样
        partner = [i ^ k for i in range(p)]  # @hl:rd
        new = [cur[ranks[i]] + cur[ranks[partner[i]]] for i in range(p)]
        sends += [(ranks[i], ranks[partner[i]], cur[ranks[i]].size) for i in range(p)]
        for i in range(p):
            cur[ranks[i]] = new[i]
        k *= 2
    for r in range(0, 2 * extra, 2):  # 结果发回给折进去的偶数号
        cur[r] = cur[r + 1].copy()
        sends.append((r + 1, r, cur[r].size))
    return cur, sends


def hierarchical_all_reduce(bufs, g):
    """分层：节点内 ring reduce-scatter，跨节点在每个本地序号上 ring all-reduce 自己那一片，
    节点内 ring all-gather"""
    _check_bufs(bufs)
    _check_nodes(bufs, g)
    n = len(bufs)
    g = int(g)
    nodes = n // g
    sends = []
    parts = [np.array_split(b.copy(), g) for b in bufs]
    # @step:5 节点内 ring reduce-scatter，本地序号 j 拿到第 j 片在节点内的和
    for node in range(nodes):
        ids = [node * g + j for j in range(g)]
        for s in range(g - 1):
            msgs = [(j, (j - 1 - s) % g, parts[ids[j]][(j - 1 - s) % g].copy())
                    for j in range(g)]
            for j, c, data in msgs:
                parts[ids[(j + 1) % g]][c] += data
                sends.append((ids[j], ids[(j + 1) % g], data.size))
    # @step:6 跨节点只传 1/g，各节点本地序号 j 的卡对第 j 片做 ring all-reduce
    for j in range(g):
        ids = [node * g + j for node in range(nodes)]
        out, s2 = ring_all_reduce([parts[i][j] for i in ids])  # @hl:hier
        for i, o in zip(ids, out):
            parts[i][j] = o
        sends += [(ids[a], ids[b], m) for a, b, m in s2]
    # @step:7 节点内 ring all-gather，每张卡拿回整个缓冲区
    for node in range(nodes):
        ids = [node * g + j for j in range(g)]
        for s in range(g - 1):
            msgs = [(j, (j - s) % g, parts[ids[j]][(j - s) % g].copy())
                    for j in range(g)]
            for j, c, data in msgs:
                parts[ids[(j + 1) % g]][c] = data
                sends.append((ids[j], ids[(j + 1) % g], data.size))
    return [np.concatenate(p) for p in parts], sends


def ddp_buckets(sizes, caps):
    """按给的顺序装桶：整个张量放进当前的桶，桶的字节数不小于当前的上限就关上、
    换下一个上限（最后一个一直用下去）"""
    _check_sizes(sizes, caps)
    # @step:8 按反向里梯度就绪的顺序放整个张量，桶不小于上限就关上，交给 all-reduce
    out, cur, total, k = [], [], 0, 0
    for i, s in enumerate(sizes):
        cur.append(i)
        total += s
        # ⚠️ 先放进去再比上限，桶可以超过上限；放之前就按上限关桶不是 DDP 的规则
        if total >= caps[min(k, len(caps) - 1)]:  # @hl:comm
            out.append(cur)
            cur, total, k = [], 0, k + 1
    if cur:
        out.append(cur)
    return out


# @endregion


def allreduce_time(algo, n, m, g, a_in, b_in, a_out, b_out):
    """α-β 模型下一次 all-reduce 的时间：n 张卡、每节点 g 张，每张卡 m 字节；a 是一条消息的延迟，b 是每字节的时间"""
    _check_alg(algo, n, m, g, (a_in, b_in, a_out, b_out))
    nodes = n // g
    if algo == 'ring':
        return 2 * (n - 1) * (a_out + m * b_out / n)
    if algo == 'rd':
        return math.log2(g) * (a_in + m * b_in) + math.log2(nodes) * (a_out + m * b_out)
    return 2 * (g - 1) * (a_in + m * b_in / g) + 2 * (nodes - 1) * (a_out + m * b_out / n)


def comm_timeline(ready, comm):
    """一个桶在 ready[i] 就绪、要通信 comm[i]；通信排成一队，返回每个桶的 (开始, 结束)"""
    _check_spans(ready, comm)
    spans, end = [], 0.0
    for r, c in zip(ready, comm):
        start = max(r, end)
        end = start + c
        spans.append((start, end))
    return spans


# torch 2.12.0 和 2.15.0 的 DDP 默认（字节）：第一轮反向以后按梯度就绪的顺序重新装桶，第一个桶的上限 1 MiB，其余 25 MiB
DDP_FIRST_BUCKET_BYTES = 1024 * 1024
DDP_BUCKET_BYTES = 25 * 1024 * 1024


def ddp_default_buckets(sizes):
    """按默认上限装桶，sizes 是按就绪顺序排的梯度字节数"""
    return ddp_buckets(sizes, [DDP_FIRST_BUCKET_BYTES, DDP_BUCKET_BYTES])


def accumulate_and_sync(replicas, micro_batches, loss_fn):
    """数据并行加梯度累积（CPU 上的 torch）：每张卡一个模型副本，A 个 micro-batch 只在本地累加梯度（no_sync），
    最后一个 micro-batch 以后把梯度 all-reduce 再除以卡数；返回 all-reduce 的次数。每个 micro-batch 的 loss 是平均，除以 A 再反传。"""
    import torch

    n = len(replicas)
    if n == 0 or len(micro_batches) != n or len({len(mb) for mb in micro_batches}) != 1 or len(micro_batches[0]) == 0:
        raise ValueError('needs one replica per GPU and the same non-zero number of micro-batches on every GPU')
    a = len(micro_batches[0])
    syncs = 0
    for i in range(a):
        for model, batches in zip(replicas, micro_batches):
            x, y = batches[i]
            (loss_fn(model(x), y) / a).backward()  # no_sync：只在本地累加
        if i == a - 1:  # 最后一个 micro-batch：all-reduce 一次，再除以卡数
            for ps in zip(*(list(m.parameters()) for m in replicas)):
                out, _ = ring_all_reduce([p.grad.detach().reshape(-1).numpy() for p in ps])
                for p, o in zip(ps, out):
                    p.grad = torch.from_numpy(o / n).reshape(p.shape)
            syncs += 1
    return syncs


def grad_ready_order(model, loss_fn):
    """反向里梯度就绪的顺序（CPU 上的 torch）：给每个参数挂 post-accumulate-grad 钩子，记下名字。
    torch 2.12.0 和 2.15.0 的 DDP 在 find_unused_parameters=False（或 static_graph=True）时第一轮反向以后按这个顺序重新装桶；
    钩子用完就摘掉，梯度留在 .grad 里。"""
    names = []
    hooks = [p.register_post_accumulate_grad_hook(lambda _, name=name: names.append(name)) for name, p in model.named_parameters()]
    try:
        loss_fn(model).backward()
    finally:
        for h in hooks:
            h.remove()
    return names


# 图的孪生：src/lib/collectives.ts 的常数和读数（µs、MiB）
FIG_G = 8
FIG_AI, FIG_BI, FIG_AO, FIG_BO = 2, 5, 20, 30
FIG_NS = [16, 32, 64, 128, 256, 512, 1024]
FIG_CAPS = [4, 16, 25, 64, 256]
FIG_SIZES = [16, 8] * 6
FIG_BWD = 30
FIG_DDP_N = 64
FIG_SMALL = 1 / 1024
FIG_BIG = 1024


def figure_time(algo, n, m):
    """clTime 的孪生（守卫和 TypeScript 一样先查卡数、再查消息、最后查算法）"""
    if not (_int(n) and n >= 2 * FIG_G and math.log2(n) == int(math.log2(n))):
        raise ValueError(f'the GPU count is a power of 2, at least 16 (two nodes of 8), got {_js(n)}')
    if not (_num(m) and math.isfinite(m) and m > 0):
        raise ValueError(f'a message size must be a positive finite number of MiB, got {_js(m)}')
    if algo not in ('ring', 'rd', 'hier'):
        raise ValueError(f'the algorithm is one of ring, rd, hier, got {algo}')
    return allreduce_time(algo, int(n), m, FIG_G, FIG_AI, FIG_BI, FIG_AO, FIG_BO)


def figure_cross(n):
    """clCross 的孪生：recursive doubling 和分层一样快的消息（MiB）"""
    if not (_int(n) and n >= 2 * FIG_G and math.log2(n) == int(math.log2(n))):
        raise ValueError(f'the GPU count is a power of 2, at least 16 (two nodes of 8), got {_js(n)}')
    nodes = n / FIG_G
    lat = 2 * (FIG_G - 1) * FIG_AI + 2 * (nodes - 1) * FIG_AO - (math.log2(FIG_G) * FIG_AI + math.log2(nodes) * FIG_AO)
    bw = math.log2(FIG_G) * FIG_BI + math.log2(nodes) * FIG_BO - (2 * (FIG_G - 1) * FIG_BI / FIG_G + 2 * (nodes - 1) * FIG_BO / n)
    return lat / bw


def figure_timeline(cap):
    """clTimeline 的孪生：返回 (每个桶的 (大小, 就绪, 开始, 结束), 反向, 通信合计, 结束)"""
    if not (_num(cap) and math.isfinite(cap) and cap > 0):
        raise ValueError(f'a bucket cap must be a positive finite number of MiB, got {_js(cap)}')
    groups = ddp_buckets(FIG_SIZES, [cap])
    sizes = [sum(FIG_SIZES[i] for i in b) for b in groups]
    ready = list(np.cumsum(sizes) * FIG_BWD)
    comm = [min(figure_time(a, FIG_DDP_N, s) for a in ('ring', 'rd', 'hier')) for s in sizes]
    spans = comm_timeline(ready, comm)
    return [(s, float(r), a, b) for s, r, (a, b) in zip(sizes, ready, spans)], sum(FIG_SIZES) * FIG_BWD, sum(comm), spans[-1][1]


def _prec3(x):
    """toPrecision(3)：按 x 的精确值取三位有效数字，正好在中点时取大的；进位到 10 的下一个幂时少留一位小数"""
    d = decimal.Decimal(float(x))
    e = d.adjusted()
    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)
    if q.adjusted() > e:
        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)
    return f'{q:f}'


def figure_fmt_time(us):
    """clFmtTime 的孪生；只收 [1 µs, 999.5 s)（再大 toPrecision(3) 就进位成 1.00e+3 s）"""
    if not (_num(us) and 1 <= us < 999.5e6):
        raise ValueError(f'a time in [1, 999.5e6) µs, got {_js(us)}')
    if float(_prec3(us)) < 1000:
        return f'{_prec3(us)}\u00a0µs'
    ms = us / 1000
    if float(_prec3(ms)) < 1000:
        return f'{_prec3(ms)}\u00a0ms'
    return f'{_prec3(ms / 1000)}\u00a0s'


def figure_fmt_size(mib):
    """clFmtSize 的孪生；只收 [1, 999.5) MiB（再大 toPrecision(3) 就进位成 1.00e+3）"""
    if not (_num(mib) and 1 <= mib < 999.5):
        raise ValueError(f'a size in [1, 999.5) MiB, got {_js(mib)}')
    return f'{_prec3(mib)}\u00a0MiB'


def figure_readouts(ni, ci):
    """clReadouts 的孪生"""
    if not (_int(ni) and 0 <= ni <= 6):
        raise ValueError(f'the GPU switch is an integer in [0, 6], got {_js(ni)}')
    if not (_int(ci) and 0 <= ci <= 4):
        raise ValueError(f'the bucket switch is an integer in [0, 4], got {_js(ci)}')
    n, cap = FIG_NS[int(ni)], FIG_CAPS[int(ci)]
    buckets, bwd, comm, end = figure_timeline(cap)
    t = {a: (figure_fmt_time(figure_time(a, n, FIG_SMALL)), figure_fmt_time(figure_time(a, n, FIG_BIG))) for a in ('ring', 'rd', 'hier')}
    return {
        'n': _js(n),
        'cap': _js(cap),
        'ringS': t['ring'][0],
        'ringB': t['ring'][1],
        'rdS': t['rd'][0],
        'rdB': t['rd'][1],
        'hierS': t['hier'][0],
        'hierB': t['hier'][1],
        'cross': figure_fmt_size(figure_cross(n)),
        'buckets': _js(len(buckets)),
        'sizes': '、'.join(_js(b[0]) for b in buckets),
        'bwd': figure_fmt_time(bwd),
        'comm': figure_fmt_time(comm),
        'exposed': figure_fmt_time(end - bwd),
    }
