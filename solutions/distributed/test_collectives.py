"""collectives.py 的测试：三种 all-reduce 在整数值的浮点数上（ring 1 到 9 张卡、recursive doubling 1 到 17 张卡、分层 12 组 (N, g)）逐个长度和 np.sum 正好相等，每张卡的结果一样，
每一次发送的发送方、接收方和元素数照算法核对（ring 只发给右边、recursive doubling 的伙伴是 rank ^ 2^k、分层只有 1/g 跨节点），
α-β 模型的系数就是模拟里数出来的消息数和每张卡发的元素数；DDP 的装桶和 torch 2.12.0、2.15.0 自己的分桶函数一致，默认上限读 torch 的模块常数，
梯度就绪的顺序是反着的层序，通信排队，梯度累积只同步一次、梯度和整个 batch 一起算的一样；守卫的两侧；
图的孪生和 src/lib/collectives.ts、tests/unit/collectives.test.tsx 的读数逐个对上，守卫和错误信息一样；计算题里的数。
没有进程组，也不开 socket：torch 只用 autograd、nn 和分桶的纯函数。"""
import copy
import inspect
import math
import os
import re
import sys
from decimal import Decimal

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.parallel.distributed as ddp_mod

from collectives import (
    DDP_BUCKET_BYTES,
    DDP_FIRST_BUCKET_BYTES,
    FIG_AI,
    FIG_AO,
    FIG_BI,
    FIG_BIG,
    FIG_BO,
    FIG_BWD,
    FIG_CAPS,
    FIG_DDP_N,
    FIG_G,
    FIG_NS,
    FIG_SIZES,
    FIG_SMALL,
    _js,
    accumulate_and_sync,
    allreduce_time,
    comm_timeline,
    ddp_buckets,
    ddp_default_buckets,
    figure_cross,
    figure_fmt_size,
    figure_fmt_time,
    figure_readouts,
    figure_time,
    figure_timeline,
    grad_ready_order,
    hierarchical_all_reduce,
    recursive_doubling_all_reduce,
    ring_all_reduce,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ALL = (ring_all_reduce, recursive_doubling_all_reduce, lambda b: hierarchical_all_reduce(b, 1))


def _bufs(n, length, seed=0):
    """n 张卡、每张 length 个元素的整数值 float64（−1000 到 1000，固定种子）：加法全都精确，结果可以和 np.sum 比相等"""
    rng = np.random.default_rng(seed)
    return [rng.integers(-1000, 1001, size=length).astype(np.float64) for _ in range(n)]


def _per_rank(sends, n):
    """每张卡发出的消息数和元素数"""
    msgs, elems = [0] * n, [0] * n
    for src, _, size in sends:
        msgs[src] += 1
        elems[src] += size
    return msgs, elems


@pytest.mark.parametrize('n', range(1, 10))
def test_ring_is_exact_the_same_everywhere_and_only_sends_to_the_right(n):
    for length in sorted({1, max(n - 1, 1), n, n + 1, 2 * n + 3, 17}):
        bufs = _bufs(n, length, seed=n * 100 + length)
        outs, sends = ring_all_reduce(bufs)
        total = np.sum(bufs, axis=0)
        for o in outs:
            assert o.dtype == np.float64 and np.array_equal(o, total)
        assert all(dst == (src + 1) % n for src, dst, _ in sends)
        msgs, elems = _per_rank(sends, n)
        assert msgs == [2 * (n - 1)] * n
        # 第 s 步发第 (r − s) 片和第 (r + 1 − s) 片：rank r 发了除第 r + 1 片以外的每一片、除第 r + 2 片以外的每一片
        sizes = [len(c) for c in np.array_split(np.zeros(length), n)]
        assert elems == [(2 * length - sizes[(r + 1) % n] - sizes[(r + 2) % n]) if n > 1 else 0 for r in range(n)]


@pytest.mark.parametrize('n', [2, 3, 4, 8, 16])
def test_ring_sends_two_n_minus_one_over_n_of_the_buffer_when_it_divides(n):
    length = 3 * n
    _, sends = ring_all_reduce(_bufs(n, length))
    _, elems = _per_rank(sends, n)
    assert elems == [2 * (n - 1) * length // n] * n


def test_ring_on_random_floats_is_bitwise_the_same_on_every_gpu():
    # ring 和分层的每一片只在一张卡上加一遍再原样复制，recursive doubling 两两相加的两边是同两个数（浮点加法可交换）：各卡的结果逐位相同；和 np.sum 的加法次序不同，容差 10⁻¹³，实测最多差 2.7 × 10⁻¹⁵
    rng = np.random.default_rng(7)
    for n in (3, 5, 8):
        bufs = [rng.standard_normal(1000) for _ in range(n)]
        outs, _ = ring_all_reduce(bufs)
        assert all(np.array_equal(o, outs[0]) for o in outs)
        np.testing.assert_allclose(outs[0], np.sum(bufs, axis=0), rtol=0, atol=1e-13)
        for f in (recursive_doubling_all_reduce, lambda b: hierarchical_all_reduce(b, 1), lambda b: hierarchical_all_reduce(b, 4 if len(b) % 4 == 0 else 1)):
            o2, _ = f(bufs)
            assert all(np.array_equal(o, o2[0]) for o in o2)
            np.testing.assert_allclose(o2[0], np.sum(bufs, axis=0), rtol=0, atol=1e-13)


@pytest.mark.parametrize('n', range(1, 18))
def test_recursive_doubling_is_exact_for_every_gpu_count(n):
    for length in (1, 5, 16):
        bufs = _bufs(n, length, seed=n)
        outs, sends = recursive_doubling_all_reduce(bufs)
        for o in outs:
            assert np.array_equal(o, np.sum(bufs, axis=0))
        assert all(size == length for _, _, size in sends)


@pytest.mark.parametrize('n', [1, 2, 4, 8, 16])
def test_recursive_doubling_partners_are_rank_xor_two_to_the_k(n):
    _, sends = recursive_doubling_all_reduce(_bufs(n, 4))
    want = [(r, r ^ k, 4) for k in (2**j for j in range(int(math.log2(n)))) for r in range(n)]
    assert sends == want
    msgs, elems = _per_rank(sends, n)
    assert msgs == [int(math.log2(n))] * n and elems == [4 * int(math.log2(n))] * n


def test_recursive_doubling_folds_the_extra_gpus_when_n_is_not_a_power_of_two():
    # N = 5：r = 1，0 号折进 1 号；参加的是 1、2、3、4（新序号 0 到 3），两步以后 1 号把结果发回 0 号
    _, sends = recursive_doubling_all_reduce(_bufs(5, 2))
    assert [(a, b) for a, b, _ in sends] == [(0, 1), (1, 2), (2, 1), (3, 4), (4, 3), (1, 3), (2, 4), (3, 1), (4, 2), (1, 0)]
    # N = 6：r = 2，0 → 1、2 → 3；参加的是 1、3、4、5
    _, sends = recursive_doubling_all_reduce(_bufs(6, 2))
    assert [(a, b) for a, b, _ in sends] == [(0, 1), (2, 3), (1, 3), (3, 1), (4, 5), (5, 4), (1, 4), (3, 5), (4, 1), (5, 3), (1, 0), (3, 2)]


@pytest.mark.parametrize('n,g', [(1, 1), (4, 2), (6, 2), (6, 3), (8, 1), (8, 2), (8, 4), (8, 8), (12, 4), (16, 4), (16, 8), (32, 8)])
def test_hierarchical_is_exact_and_only_one_gth_crosses_the_nodes(n, g):
    for length in sorted({g, n, 2 * n + 3, 37}):
        bufs = _bufs(n, length, seed=n + g + length)
        outs, sends = hierarchical_all_reduce(bufs, g)
        for o in outs:
            assert np.array_equal(o, np.sum(bufs, axis=0))
        nodes = n // g
        intra = [(a, b, m) for a, b, m in sends if a // g == b // g]
        inter = [(a, b, m) for a, b, m in sends if a // g != b // g]
        # 节点内只发给同一节点里右边的卡，跨节点只在本地序号相同的卡之间
        assert all(b == a // g * g + (a % g + 1) % g for a, b, _ in intra)
        assert all(a % g == b % g for a, b, _ in inter)
        assert _per_rank(intra, n)[0] == [2 * (g - 1)] * n
        assert _per_rank(inter, n)[0] == [2 * (nodes - 1)] * n
    # 长度能被 N 整除时：节点内每张卡发 2(g − 1)/g 个缓冲区，跨节点只发 2(N/g − 1)/N 个
    length = 2 * n
    _, sends = hierarchical_all_reduce(_bufs(n, length), g)
    intra = [(a, b, m) for a, b, m in sends if a // g == b // g]
    inter = [(a, b, m) for a, b, m in sends if a // g != b // g]
    assert _per_rank(intra, n)[1] == [2 * (g - 1) * length // g] * n
    assert _per_rank(inter, n)[1] == [2 * (n // g - 1) * length // n] * n


@pytest.mark.parametrize('n,g', [(16, 8), (32, 8), (64, 4), (16, 2), (8, 1)])
def test_the_alpha_beta_coefficients_are_the_counted_messages_and_elements(n, g):
    # 每张卡的消息数是 α 的系数、发的元素数是 β 的系数（a、b 取 0 或 1 把一项单独拿出来）；长度 4N 能被 N 整除，这些都是整数，比相等
    length = 4 * n
    t = lambda algo, ai, bi, ao, bo: allreduce_time(algo, n, length, g, ai, bi, ao, bo)
    _, ring = ring_all_reduce(_bufs(n, length))
    assert t('ring', 0, 0, 1, 0) == _per_rank(ring, n)[0][0] == 2 * (n - 1)
    assert t('ring', 0, 0, 0, 1) == _per_rank(ring, n)[1][0] == 2 * (n - 1) * length / n
    _, rd = recursive_doubling_all_reduce(_bufs(n, length))
    rd_in = [x for x in rd if x[0] // g == x[1] // g]
    rd_out = [x for x in rd if x[0] // g != x[1] // g]
    assert t('rd', 1, 0, 0, 0) == _per_rank(rd_in, n)[0][0] == math.log2(g)
    assert t('rd', 0, 0, 1, 0) == _per_rank(rd_out, n)[0][0] == math.log2(n // g)
    assert t('rd', 0, 1, 0, 0) == _per_rank(rd_in, n)[1][0] and t('rd', 0, 0, 0, 1) == _per_rank(rd_out, n)[1][0]
    _, hier = hierarchical_all_reduce(_bufs(n, length), g)
    h_in = [x for x in hier if x[0] // g == x[1] // g]
    h_out = [x for x in hier if x[0] // g != x[1] // g]
    assert t('hier', 1, 0, 0, 0) == _per_rank(h_in, n)[0][0] == 2 * (g - 1)
    assert t('hier', 0, 0, 1, 0) == _per_rank(h_out, n)[0][0] == 2 * (n // g - 1)
    assert t('hier', 0, 1, 0, 0) == _per_rank(h_in, n)[1][0] == 2 * (g - 1) * length / g
    assert t('hier', 0, 0, 0, 1) == _per_rank(h_out, n)[1][0] == 2 * (n // g - 1) * length / n


def test_the_calc_answer():
    # 7B 参数的 BF16 梯度是 14 GB；8 张卡（每张一个「节点」，g = 1）做 ring，每张卡发 2 × 7/8 × 14 GB = 24.5 GB
    m = 7e9 * 2
    assert allreduce_time('ring', 8, m, 1, 0, 0, 0, 1) == 24.5e9
    # α = 10 µs、β = 1/(100 GB/s)：带宽项 0.245 s，延迟项 2 × 7 × 10 µs = 140 µs
    big = allreduce_time('ring', 8, m, 1, 0, 0, 10e-6, 1 / 100e9)
    # 下面四个 approx：浮点乘加的舍入，容差约 4 个末位；实测 2.8 × 10⁻¹⁷、3.3 × 10⁻²⁴、0、3.4 × 10⁻²¹
    assert big == pytest.approx(0.245 + 140e-6, rel=0, abs=1e-15)
    # 1 KiB：ring 的带宽项只有 17.92 ns，延迟项还是 140 µs；recursive doubling 3 步，30.03 µs
    small = 1024
    assert allreduce_time('ring', 8, small, 1, 0, 0, 0, 1 / 100e9) == pytest.approx(17.92e-9, rel=0, abs=1e-22)
    assert allreduce_time('ring', 8, small, 1, 0, 0, 10e-6, 1 / 100e9) == pytest.approx(140.01792e-6, rel=0, abs=1e-18)
    assert allreduce_time('rd', 8, small, 1, 0, 0, 10e-6, 1 / 100e9) == pytest.approx(30.03072e-6, rel=0, abs=1e-18)
    # 约是 ring 的 21%、12 个桶的延迟 3.70 ms、带宽项约 log₂N/2 倍（本页算的）
    ring_s = allreduce_time('ring', 8, small, 1, 0, 0, 10e-6, 1 / 100e9)
    assert round(allreduce_time('rd', 8, small, 1, 0, 0, 10e-6, 1 / 100e9) / ring_s, 2) == 0.21
    assert figure_fmt_time(12 * allreduce_time('hier', 64, 1, 8, FIG_AI, 0, FIG_AO, 0)) == '3.70\u00a0ms'
    for n in (8, 64, 1024):
        assert allreduce_time('rd', n, 1, 1, 0, 0, 0, 1) / allreduce_time('ring', n, 1, 1, 0, 0, 0, 1) == math.log2(n) * n / (2 * (n - 1))


def test_ddp_buckets_close_at_the_cap_and_never_split_a_tensor():
    mib = 1024 * 1024
    assert ddp_buckets([16 * mib, 8 * mib, 16 * mib, 8 * mib, 16 * mib], [25 * mib]) == [[0, 1, 2], [3, 4]]
    assert ddp_buckets([16, 16, 8], [16]) == [[0], [1], [2]]  # 正好等于上限就关上
    assert ddp_buckets([15, 16, 8], [16]) == [[0, 1], [2]]
    assert ddp_buckets([3, 1, 5, 2], [8, 12]) == [[0, 1, 2], [3]]
    assert ddp_buckets([0.25 * mib, 10 * mib, 10 * mib, 10 * mib, 10 * mib], [mib, 25 * mib]) == [[0, 1], [2, 3, 4]]
    # 默认上限：就绪的第一个梯度正好 1 MiB 时自成一桶，少 4 个字节就和下一个合在一起
    assert ddp_default_buckets([mib, 24 * mib, mib, 4]) == [[0], [1, 2], [3]]
    assert ddp_default_buckets([mib - 4, 4, 25 * mib - 4, 4]) == [[0, 1], [2, 3]]
    assert ddp_default_buckets([mib - 4, 8, 25 * mib, 4]) == [[0, 1], [2], [3]]


def test_ddp_buckets_agree_with_torchs_own_bucket_assignment():
    # torch 2.12.0 和 2.15.0 的 dist._compute_bucket_assignment_by_size 是 DDP 分桶用的纯函数（不需要进程组）；
    # 给 tensor_indices 时按给的顺序装（第一轮以后重新装桶就是这样调的），float32 每个元素 4 个字节；固定种子的 300 组
    rng = np.random.default_rng(3)
    for _ in range(300):
        numels = rng.integers(1, 40, size=rng.integers(1, 12)).tolist()
        caps = (rng.integers(1, 200, size=rng.integers(1, 4)) * 4).tolist()
        tensors = [torch.empty(k, dtype=torch.float32) for k in numels]
        got, _ = dist._compute_bucket_assignment_by_size(tensors, caps, [False] * len(tensors), list(range(len(tensors))))
        assert ddp_buckets([4 * k for k in numels], caps) == got


def test_the_default_caps_are_torchs():
    # torch 2.12.0 和 2.15.0：DDP 的 bucket_cap_mb 默认是 None，换成模块常数 25 MiB，第一个桶 1 MiB
    assert inspect.signature(ddp_mod.DistributedDataParallel.__init__).parameters['bucket_cap_mb'].default is None
    assert ddp_mod._DEFAULT_BUCKET_CAP_MB == 25 and ddp_mod._MB_TO_BYTES == 1024 * 1024
    assert dist._DEFAULT_FIRST_BUCKET_BYTES == DDP_FIRST_BUCKET_BYTES == 1024 * 1024
    default = ddp_mod._BucketCapacityConfig.create(None, None, False)
    assert (default.first_bucket_bytes_cap, default.bucket_bytes_cap) == (DDP_FIRST_BUCKET_BYTES, DDP_BUCKET_BYTES)
    # 显式写 bucket_cap_mb = 25 时第一个桶也是 25 MiB（图里的「桶的上限」就是这种写法）
    explicit = ddp_mod._BucketCapacityConfig.create(25, None, False)
    assert (explicit.first_bucket_bytes_cap, explicit.bucket_bytes_cap) == (DDP_BUCKET_BYTES, DDP_BUCKET_BYTES)
    # 第一轮（find_unused_parameters=False 时）所有梯度在一个桶里；要找没用到的参数时第一轮就按 1 MiB、25 MiB 装
    assert default.compute_bucket_size_limits(static_graph=False, find_unused_parameters=False) == ([sys.maxsize], [])
    assert default.compute_bucket_size_limits(static_graph=False, find_unused_parameters=True) == ([DDP_FIRST_BUCKET_BYTES, DDP_BUCKET_BYTES], [])


def test_gradients_become_ready_in_reverse_layer_order_and_fill_the_default_buckets():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(512, 2048), nn.ReLU(), nn.Linear(2048, 2048), nn.ReLU(), nn.Linear(2048, 512))
    x = torch.randn(2, 512)
    names = grad_ready_order(model, lambda m: m(x).square().mean())
    assert sorted(names) == sorted(n for n, _ in model.named_parameters())
    layers = [int(n.split('.')[0]) for n in names]
    assert layers == sorted(layers, reverse=True)  # 最后一层的梯度最先就绪
    params = dict(model.named_parameters())
    sizes = [params[n].numel() * 4 for n in names]
    got = [[names[i] for i in b] for b in ddp_default_buckets(sizes)]
    # 第一个桶：最后一层的 bias（2 KiB）加 weight（4 MiB）就过了 1 MiB；其余 20.0 MiB 不到 25 MiB，装成一桶
    assert [sorted(b) for b in got] == [['4.bias', '4.weight'], ['0.bias', '0.weight', '2.bias', '2.weight']]
    want, _ = dist._compute_bucket_assignment_by_size([params[n] for n in names], [DDP_FIRST_BUCKET_BYTES, DDP_BUCKET_BYTES], [False] * 6, list(range(6)))
    assert ddp_default_buckets(sizes) == want
    assert all(p.grad is not None for p in model.parameters())
    # 钩子摘掉了：再反传一次不再记
    model(x).sum().backward()
    assert len(names) == 6


def test_comm_waits_for_its_bucket_and_for_the_previous_one():
    assert comm_timeline([10], [1]) == [(10, 11)]  # 桶装满以前不能开始
    assert comm_timeline([0, 1, 2], [5, 1, 1]) == [(0, 5), (5, 6), (6, 7)]  # 排队
    assert comm_timeline([0, 10, 12], [2, 1, 3]) == [(0, 2), (10, 11), (12, 15)]


def _mlp():
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2)).double()


@pytest.mark.parametrize('n,a', [(1, 1), (4, 1), (4, 3), (3, 5)])
def test_accumulation_syncs_once_and_matches_the_whole_batch(n, a):
    base = _mlp()
    replicas = [copy.deepcopy(base) for _ in range(n)]
    g = torch.Generator().manual_seed(2)
    data = [[(torch.randn(4, 3, generator=g, dtype=torch.float64), torch.randn(4, 2, generator=g, dtype=torch.float64)) for _ in range(a)] for _ in range(n)]
    loss = nn.functional.mse_loss
    assert accumulate_and_sync(replicas, data, loss) == 1
    ref = copy.deepcopy(base)
    xs = torch.cat([x for mb in data for x, _ in mb])
    ys = torch.cat([y for mb in data for _, y in mb])
    loss(ref(xs), ys).backward()
    # 每个 micro-batch 一样大，整个 batch 的平均就是 N·A 个平均的平均；加法次序不同，容差 10⁻¹⁴，实测最多差 4.2 × 10⁻¹⁷
    for ps in zip(ref.parameters(), *(m.parameters() for m in replicas)):
        for p in ps[1:]:
            assert torch.equal(p.grad, ps[1].grad)
            np.testing.assert_allclose(p.grad.numpy(), ps[0].grad.numpy(), rtol=0, atol=1e-14)


def test_the_inputs_are_not_changed():
    bufs = _bufs(8, 13)
    keep = [b.copy() for b in bufs]
    for f in (ring_all_reduce, recursive_doubling_all_reduce, lambda b: hierarchical_all_reduce(b, 4)):
        f(bufs)
        assert all(np.array_equal(b, k) for b, k in zip(bufs, keep))
    outs, _ = ring_all_reduce(bufs)
    outs[0][0] = 1e9  # 结果是各自的新数组
    assert outs[1][0] != 1e9
    # 只有一张卡时也返回新数组，不是调用者的那个
    for f in (ring_all_reduce, recursive_doubling_all_reduce, lambda b: hierarchical_all_reduce(b, 1)):
        one = [np.arange(3.0)]
        assert not np.shares_memory(f(one)[0][0], one[0])
    sizes, caps, ready, comm = [3, 1, 5], [4], [1.0, 2.0], [1.0, 1.0]
    ddp_buckets(sizes, caps)
    comm_timeline(ready, comm)
    assert (sizes, caps, ready, comm) == ([3, 1, 5], [4], [1.0, 2.0], [1.0, 1.0])
    data = [[(torch.ones(2, 3, dtype=torch.float64), torch.zeros(2, 2, dtype=torch.float64))] for _ in range(2)]
    accumulate_and_sync([_mlp(), _mlp()], data, nn.functional.mse_loss)
    assert all(torch.equal(x, torch.ones(2, 3, dtype=torch.float64)) and torch.equal(y, torch.zeros(2, 2, dtype=torch.float64)) for mb in data for x, y in mb)


def test_guards_on_both_sides():
    bad_lists = [np.zeros(3), np.zeros((2, 3)), [], (np.zeros(2), [1.0, 2.0]), [np.zeros(2), 'x']]
    bad_shapes = [[np.zeros(2), np.zeros(3)], [np.zeros((2, 2))], [np.zeros(0)]]
    bad_values = [[np.arange(3)], [np.array([1.0, np.nan])], [np.array([np.inf, 1.0])], [np.zeros(2), np.array([1, 2], dtype=np.int64)]]
    for f in ALL:
        for bad in bad_lists:
            with pytest.raises(ValueError, match=r'^needs a non-empty list of NumPy arrays, one per GPU$'):
                f(bad)
        for bad in bad_shapes:
            with pytest.raises(ValueError, match=r'^every GPU needs a non-empty 1-D buffer of the same length$'):
                f(bad)
        for bad in bad_values:
            with pytest.raises(ValueError, match=r'^the buffers must hold finite floating-point numbers$'):
                f(bad)
        f([np.zeros(1)])
    for g in (0, 3, 2.5, 5, 8, True, float('nan')):
        with pytest.raises(ValueError, match=rf'^needs a whole number of nodes and at least g elements per buffer: 8 GPUs of 4, {re.escape(_js(g))} per node$'):
            hierarchical_all_reduce(_bufs(8, 4), g)
    hierarchical_all_reduce(_bufs(8, 4), 4)
    hierarchical_all_reduce(_bufs(8, 4), 2.0)
    with pytest.raises(ValueError, match=r'^the algorithm is one of ring, rd, hier, got tree$'):
        allreduce_time('tree', 16, 1, 8, 1, 1, 1, 1)
    for n, g in ((8, 8), (24, 8), (20, 8), ('16', 8), (16, 3), (12, 3), (12, 2), (16.5, 8), (16, 0), (True, 1), (16, True)):
        with pytest.raises(ValueError, match=rf'^needs g a power of 2 and n = g times a power of 2, at least two nodes: n = {re.escape(_js(n))}, g = {re.escape(_js(g))}$'):
            allreduce_time('ring', n, 1, g, 1, 1, 1, 1)
    for m in (0, -1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=rf'^a message size must be a positive finite number, got {re.escape(_js(m))}$'):
            allreduce_time('ring', 16, m, 8, 1, 1, 1, 1)
    for i in range(4):
        for bad in (-1, float('nan'), float('inf'), True):
            coefs = [1, 1, 1, 1]
            coefs[i] = bad
            with pytest.raises(ValueError, match=r'^the latencies and the times per byte must be non-negative finite numbers$'):
                allreduce_time('ring', 16, 1, 8, *coefs)
    assert allreduce_time('ring', 2, 1, 1, 0, 0, 0, 0) == 0 and allreduce_time('ring', 16.0, 1, 8.0, 1, 1, 1, 1) > 0
    for sizes in ([], [0], [-1], [float('nan')], [float('inf')], [True], [1, np.True_]):
        with pytest.raises(ValueError, match=r'^the gradient sizes must be a non-empty list of positive finite numbers$'):
            ddp_buckets(sizes, [1])
    for caps in ([], [0], [-1], [float('nan')], [float('inf')], [True], [1, np.True_]):
        with pytest.raises(ValueError, match=r'^the bucket caps must be a non-empty list of positive finite numbers$'):
            ddp_buckets([1], caps)
    for ready, comm in (([], []), ([1], []), ([1, 2], [1]), ([-1], [1]), ([1], [-1]), ([float('nan')], [1]), ([1], [float('inf')]), ([True], [1])):
        with pytest.raises(ValueError, match=r'^needs the same non-zero number of ready times and communication times, all non-negative and finite$'):
            comm_timeline(ready, comm)
    assert comm_timeline([0], [0]) == [(0, 0)]
    one = [(torch.zeros(1, 3, dtype=torch.float64), torch.zeros(1, 2, dtype=torch.float64))]
    for replicas, mbs in (([], []), ([_mlp()], []), ([_mlp()], [one, one]), ([_mlp(), _mlp()], [one, one * 2]), ([_mlp()], [[]])):
        with pytest.raises(ValueError, match=r'^needs one replica per GPU and the same non-zero number of micro-batches on every GPU$'):
            accumulate_and_sync(replicas, mbs, nn.functional.mse_loss)


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        return f.read()


def _table(unit, name):
    return re.findall(r"'([^']*)'", re.search(rf'const {name} = \[\n(.*?)\n\];', unit, re.S).group(1))


def test_figure_constants_and_guard_messages_match_the_typescript():
    ts = _read('src/lib/collectives.ts')
    const = lambda name: re.search(rf'export const {name} = ([^;]+);', ts).group(1)
    assert [int(const(k)) for k in ('CL_G', 'CL_ALPHA_I', 'CL_BETA_I', 'CL_ALPHA_O', 'CL_BETA_O', 'CL_BWD', 'CL_DDP_N', 'CL_BIG')] == [FIG_G, FIG_AI, FIG_BI, FIG_AO, FIG_BO, FIG_BWD, FIG_DDP_N, FIG_BIG]
    assert const('CL_SMALL') == '1 / 1024' and FIG_SMALL == 1 / 1024
    nums = lambda name: [int(x) for x in re.search(rf'export const {name}: readonly number\[\] = \[([^\]]*)\]', ts).group(1).split(',')]
    assert nums('CL_NS') == FIG_NS and nums('CL_CAPS') == FIG_CAPS and nums('CL_SIZES') == FIG_SIZES
    for msg in (
        'the GPU count is a power of 2, at least 16 (two nodes of 8), got ',
        'a message size must be a positive finite number of MiB, got ',
        'the algorithm is one of ring, rd, hier, got ',
        'a bucket cap must be a positive finite number of MiB, got ',
        'the gradient sizes must be a non-empty list of positive finite numbers',
        'a time in [1, 999.5e6) µs, got ',
        'a size in [1, 999.5) MiB, got ',
        'the GPU switch is an integer in [0, 6], got ',
        'the bucket switch is an integer in [0, 4], got ',
    ):
        assert msg in ts


def test_figure_twins_match_the_typescript_readouts():
    unit = _read('tests/unit/collectives.test.tsx')
    left, right = _table(unit, 'TABLE_N'), _table(unit, 'TABLE_CAP')
    keys_l = ('ringS', 'ringB', 'rdS', 'rdB', 'hierS', 'hierB', 'cross')
    keys_r = ('buckets', 'sizes', 'bwd', 'comm', 'exposed')
    for ni in range(7):
        for ci in range(5):
            r = figure_readouts(ni, ci)
            assert '/'.join(r[k] for k in keys_l).replace('\u00a0', ' ') == left[ni]
            assert '/'.join(r[k] for k in keys_r).replace('\u00a0', ' ') == right[ci]
            assert (r['n'], r['cap']) == (str(FIG_NS[ni]), str(FIG_CAPS[ci]))
    assert figure_readouts(2.0, 2.0) == figure_readouts(2, 2)
    # 时间和大小前面是不换行的空格
    assert figure_readouts(2, 2)['comm'] == '3.44\u00a0ms' and figure_readouts(0, 2)['rdS'] == '26.0\u00a0µs' and figure_readouts(0, 0)['cross'] == '1.29\u00a0MiB'


def test_figure_timeline_and_the_crossings():
    buckets, bwd, comm, end = figure_timeline(25)
    assert buckets == [(40, 1200, 1200, 2120.5), (32, 2160, 2160, 2958), (40, 3360, 3360, 4280.5), (32, 4320, 4320, 5118)]
    assert (bwd, comm, end) == (4320, 3437, 5118)
    exposed = [figure_timeline(c)[3] - 4320 for c in FIG_CAPS]
    assert exposed.index(min(exposed)) == FIG_CAPS.index(25)
    # 4 MiB 的桶：通信比反向慢，后面的桶要排队，开始时间晚于就绪时间
    small = figure_timeline(4)[0]
    assert any(start > ready for _, ready, start, _ in small)
    # 交点：recursive doubling 和分层一样快；左边 recursive doubling 快、右边分层快，ring 在图里的范围从来不是最快的
    assert [round(figure_cross(n), 4) for n in FIG_NS] == [1.2923, 1.6825, 2.6983, 4.5463, 7.7995, 13.5408, 23.7634]
    for n in FIG_NS:
        c = figure_cross(n)
        # 两边各是十来次乘加，容差是值的 10⁻¹²，实测最多差 1.7 × 10⁻¹⁶ 倍
        assert abs(figure_time('rd', n, c) - figure_time('hier', n, c)) <= 1e-12 * figure_time('rd', n, c)
        assert figure_time('rd', n, c * 0.99) < figure_time('hier', n, c * 0.99)
        assert figure_time('rd', n, c * 1.01) > figure_time('hier', n, c * 1.01)
        for k in range(-80, 81):
            m = 2 ** (k / 8)
            assert figure_time('ring', n, m) > min(figure_time('rd', n, m), figure_time('hier', n, m))


def test_figure_readouts_are_away_from_rounding_midpoints():
    # 三位有效数字的读数离进位的中点在末位的 0.03 以外（读的是 double 的精确值）
    vals = []
    for n in FIG_NS:
        for a in ('ring', 'rd', 'hier'):
            vals += [figure_time(a, n, FIG_SMALL), figure_time(a, n, FIG_BIG)]
        vals.append(figure_cross(n))
    for c in FIG_CAPS:
        _, bwd, comm, end = figure_timeline(c)
        vals += [bwd, comm, end - bwd]
    for v in vals:
        for x in (v, v / 1000, v / 1e6):
            if 1 <= x < 1000:
                d = Decimal(x)
                f = (d / Decimal(1).scaleb(d.adjusted() - 2)) % 1
                assert abs(f - Decimal('0.5')) > Decimal('0.03') or f == 0


def test_figure_guards_on_both_sides():
    for bad in (8, 24, 16.5, -16, float('nan'), float('inf'), True, np.True_):
        msg = rf'^the GPU count is a power of 2, at least 16 \(two nodes of 8\), got {re.escape(_js(bad))}$'
        with pytest.raises(ValueError, match=msg):
            figure_time('ring', bad, 1)
        with pytest.raises(ValueError, match=msg):
            figure_cross(bad)
    for bad in (0, -1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=rf'^a message size must be a positive finite number of MiB, got {re.escape(_js(bad))}$'):
            figure_time('ring', 16, bad)
        with pytest.raises(ValueError, match=rf'^a bucket cap must be a positive finite number of MiB, got {re.escape(_js(bad))}$'):
            figure_timeline(bad)
    with pytest.raises(ValueError, match=r'^the algorithm is one of ring, rd, hier, got tree$'):
        figure_time('tree', 16, 1)
    assert figure_time('ring', 16.0, 1) == figure_time('ring', 16, 1) and figure_cross(2048) > 0
    # 数照 ECMAScript 的 Number::toString 打印：守卫的信息两边逐字一样（上下的 match 用 _js 自己拼期望，这里给字面的值）
    assert [_js(v) for v in (16.5, -16, -1, 0.999, 999.5e6, 1e9, 1e20, 1e21, 1e-6, 1e-7, -2.5e-7, 16.0, float('nan'), float('inf'), float('-inf'), True, np.True_)] == [
        '16.5', '-16', '-1', '0.999', '999500000', '1000000000', '100000000000000000000', '1e+21', '0.000001', '1e-7', '-2.5e-7', '16', 'NaN', 'Infinity', '-Infinity', 'true', 'true']
    for bad in (0.999, 999.5e6, 1e9, -1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=rf'^a time in \[1, 999\.5e6\) µs, got {re.escape(_js(bad))}$'):
            figure_fmt_time(bad)
    assert [figure_fmt_time(x) for x in (1, 999.4, 999.5, 1500, 999_499, 999_500, 5e8, 999_499_999)] == ['1.00\u00a0µs', '999\u00a0µs', '1.00\u00a0ms', '1.50\u00a0ms', '999\u00a0ms', '1.00\u00a0s', '500\u00a0s', '999\u00a0s']
    for bad in (0.999, 999.5, 1000, -1, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^a size in \[1, 999\.5\) MiB, got {re.escape(_js(bad))}$'):
            figure_fmt_size(bad)
    assert [figure_fmt_size(x) for x in (1, 23.7634, 999.4)] == ['1.00\u00a0MiB', '23.8\u00a0MiB', '999\u00a0MiB']
    for bad in (-1, 7, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the GPU switch is an integer in \[0, 6\], got {re.escape(_js(bad))}$'):
            figure_readouts(bad, 2)
    for bad in (-1, 5, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the bucket switch is an integer in \[0, 4\], got {re.escape(_js(bad))}$'):
            figure_readouts(2, bad)
    # 最后查：整个文件跑下来没有建过进程组
    assert not dist.is_initialized()
