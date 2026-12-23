"""expert_parallel.py 的测试：路由（softmax 取最大的 k 个、一样大时取编号小的、在这 k 个上归一化）和放法（expert e 在 GPU ⌊e/(E/G)⌋，token t 在 GPU ⌊t/(T/G)⌋）；
permute 的份数矩阵和按定义数的一样，排好的顺序是目的卡、token、第几选择；all_to_all 是块的转置，做两次回到原样；
专家并行的前向在 1、2、4、8 张卡（E = 4、8、16，k = 1、2、4、8）上和不切分的层逐位一样（整数值的数据，不丢和容量因子 0.5、1、1.25 都一样），
任意的浮点数据差在 1e-13 以内；容量按「MoE 基础」那一页的规则丢（图里的 6 份逐个核对，图的容量因子取 1 时 GPU 1 只算 8 份、过网络 19 份），
反向的 dx、router 打分和 expert 权重的梯度在 1、2、4、8 张卡、不丢和容量因子 1 时和 torch 2.12.0、2.15.0 的自动求导（float64）对得上（实测最大 3.6e-15），
没选中的打分梯度是 0，前向两次、反向两次 all-to-all 的份数矩阵依次是 send、它的转置、send、它的转置；字节数和计算题里的数，
和 solutions/inference/moe_inference.py 的 a2a_bytes_per_token 对得上；torch 的 all_to_all_single、all_to_all 和 grouped_mm 只用 inspect 读（不建进程组）；守卫的两侧，不改调用者的输入；图的孪生和 src/lib/ep-a2a.ts、tests/unit/ep-a2a.test.tsx 的读数逐个对上，守卫和错误信息一样。"""
import copy
import importlib.util
import inspect
import math
import os
import re
import textwrap
from fractions import Fraction

import numpy as np
import pytest
import torch

import expert_parallel as ep
from expert_parallel import (
    FIG_LOGITS,
    _js,
    a2a_bytes_per_token,
    all_to_all,
    capacity,
    capacity_keep,
    ep_moe_backward,
    ep_moe_forward,
    expert_gpu,
    figure_f3,
    figure_kib,
    figure_readouts,
    figure_send_counts,
    moe_forward_dense,
    permute,
    route_topk,
    send_counts,
    token_gpu,
    training_bytes_per_token,
    wire_copies,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BAD_INTS = (-1, 1.5, float('nan'), float('inf'), True, np.True_, '2')
# 不切分的层和 torch 对照时的容差：反向和 torch 比，测到的最大误差是 3.6e-15（torch 2.12.0 和 2.15.0 一样，输出、x、router 打分和 expert 权重的梯度都到这个数），浮点数据的前向和不切分的层比不超过 1.8e-15
ATOL = 1e-13
FIG_ROUTE = [[2, 0], [2, 4], [3, 1], [6, 3], [2, 7], [0, 3], [2, 5], [6, 0], [2, 6], [3, 2], [4, 0], [7, 2], [2, 1], [5, 6], [3, 4], [7, 2]]
FIG_SEND = [[2, 4, 1, 1], [2, 3, 1, 2], [1, 4, 1, 2], [1, 3, 2, 2]]


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        return f.read()


def make_layer(T, E, h=5, f=7, seed=0, integer=True):
    """T 个 token、E 个 expert 的一层：整数值的 x 和权重（矩阵乘是精确的），打分取一位小数"""
    rng = np.random.default_rng(seed)
    draw = (lambda *s: rng.integers(-3, 4, s).astype(float)) if integer else (lambda *s: rng.normal(size=s))
    x = draw(T, h)
    logits = rng.normal(size=(T, E)).round(1)
    experts = [{'wi': draw(h, f), 'wo': draw(f, h)} for _ in range(E)]
    return x, logits, experts


def kept(cache):
    keep = np.zeros(cache['idx'].shape, dtype=bool)
    for t, j in cache['order']:
        keep[t, j] = True
    return keep


class Log:
    """替换 all_to_all，记下每一次的份数矩阵：m[i][j] 是 GPU i 发给 GPU j 的行数"""

    def __init__(self, monkeypatch):
        self.mats = []
        real = ep.all_to_all
        def logged(chunks):
            self.mats.append(np.array([[len(c[0]) if isinstance(c, tuple) else len(c) for c in row] for row in chunks]))
            return real(chunks)
        monkeypatch.setattr(ep, 'all_to_all', logged)


def test_route_topk_takes_the_k_largest_with_ties_to_the_lower_index_and_renormalises():
    x, logits, _ = make_layer(24, 8, seed=3)
    for k in (1, 2, 3, 8):
        idx, gate = route_topk(logits, k)
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        for t in range(24):
            want = sorted(range(8), key=lambda e: (-p[t, e], e))[:k]
            assert idx[t].tolist() == want
            np.testing.assert_allclose(gate[t], p[t, want] / p[t, want].sum(), rtol=1e-15, atol=0)
            # 在这 k 个上归一化，就是只在这 k 个打分上做 softmax（反向用的就是这一点）
            z = np.exp(logits[t, want] - logits[t, want].max())
            np.testing.assert_allclose(gate[t], z / z.sum(), rtol=1e-14, atol=0)
        np.testing.assert_allclose(gate.sum(axis=1), 1, rtol=1e-15, atol=0)
    # 一样大时取编号小的：四个一样大的打分取前两个；打分整体加一个数不改路由
    idx, gate = route_topk([[1.0, 1.0, 1.0, 1.0], [0.0, 2.0, 2.0, 0.0], [3.0, 1.0, 3.0, 3.0]], 2)
    assert idx.tolist() == [[0, 1], [1, 2], [0, 2]] and gate.tolist() == [[0.5, 0.5]] * 3
    assert route_topk(logits + 7, 2)[0].tolist() == route_topk(logits, 2)[0].tolist()


def test_placement_send_counts_and_the_permuted_order():
    assert [expert_gpu(e, 8, 4) for e in range(8)] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert [expert_gpu(e, 16, 4) for e in range(16)] == [e // 4 for e in range(16)]
    assert [token_gpu(t, 16, 4) for t in range(16)] == [t // 4 for t in range(16)]
    assert [token_gpu(t, 24, 8) for t in range(24)] == [t // 3 for t in range(24)]
    for G, E, k in ((1, 8, 2), (2, 8, 2), (4, 8, 2), (8, 8, 2), (4, 16, 4), (2, 4, 1)):
        x, logits, _ = make_layer(24, E, seed=G + E)
        idx, _ = route_topk(logits, k)
        for keep in (np.ones(idx.shape, dtype=bool), capacity_keep(idx, E, capacity(24, E, k, 1.0))):
            order, send = permute(idx, keep, G, E)
            assert send.tolist() == send_counts(idx, keep, G, E).tolist()
            n = 24 // G
            for r, (t, j) in enumerate(order):
                # 每张卡只发自己的 token、没被丢掉的份，一份不多一份不少
                assert sorted(zip(t.tolist(), j.tolist())) == [(a, b) for a in range(r * n, (r + 1) * n) for b in range(k) if keep[a, b]]
                # 按目的卡排好，同一张目的卡里按 token、再按第几选择
                key = [(int(idx[a, b]) // (E // G), int(a), int(b)) for a, b in zip(t, j)]
                assert key == sorted(key)
                assert np.bincount([q[0] for q in key], minlength=G).tolist() == send[r].tolist()
    # 图的份数矩阵：行发、列收，不对称（转置以后不一样）
    idx, _ = route_topk(FIG_LOGITS, 2)
    assert idx.tolist() == FIG_ROUTE
    _, send = permute(idx, np.ones(idx.shape, dtype=bool), 4, 8)
    assert send.tolist() == FIG_SEND and send.T.tolist() != FIG_SEND
    assert figure_send_counts(idx).tolist() == FIG_SEND
    assert wire_copies(send) == 24 and int(np.trace(send)) == 8


def test_all_to_all_is_a_block_transpose_and_doing_it_twice_gives_the_blocks_back():
    for g in range(1, 6):
        chunks = [[(i, j) for j in range(g)] for i in range(g)]
        out = all_to_all(chunks)
        assert out == [[(i, j) for i in range(g)] for j in range(g)]
        assert all_to_all(out) == chunks
    # 份数不一样的块（整数，内积是精确的）：u 按 send 切、v 按 send 的转置切，<all_to_all(u), v> = <u, all_to_all(v)>，所以它的梯度是反方向的 all-to-all
    rng = np.random.default_rng(5)
    s = np.array(FIG_SEND)
    u = [[rng.integers(-9, 10, (s[i, j], 3)) for j in range(4)] for i in range(4)]
    v = [[rng.integers(-9, 10, (s[j, i], 3)) for j in range(4)] for i in range(4)]
    lhs = sum(np.sum(a * b) for ra, rb in zip(all_to_all(u), v) for a, b in zip(ra, rb))
    rhs = sum(np.sum(a * b) for ra, rb in zip(u, all_to_all(v)) for a, b in zip(ra, rb))
    assert lhs == rhs


@pytest.mark.parametrize('G,E,k', [(1, 8, 2), (2, 8, 2), (4, 8, 2), (8, 8, 2), (4, 16, 4), (2, 4, 1), (4, 8, 8)])
def test_the_ep_forward_equals_the_unsplit_layer(G, E, k):
    for cf in (None, 0.5, 1.0, 1.25):
        x, logits, experts = make_layer(24, E, seed=10 * G + E + k)
        y, cache = ep_moe_forward(x, logits, experts, k, G, cf)
        # 整数值的数据：expert 的输出是精确的，门权重乘上去、按第几选择的顺序加起来，两边逐位一样
        assert np.array_equal(y, moe_forward_dense(x, logits, experts, k, cf))
        keep = np.ones(cache['idx'].shape, dtype=bool) if cf is None else capacity_keep(cache['idx'], E, capacity(24, E, k, cf))
        assert kept(cache).tolist() == keep.tolist()
        x, logits, experts = make_layer(24, E, seed=G + k, integer=False)
        y, _ = ep_moe_forward(x, logits, experts, k, G, cf)
        np.testing.assert_allclose(y, moe_forward_dense(x, logits, experts, k, cf), rtol=0, atol=ATOL)
    # 门权重要乘上去、只乘一次：去掉门（全 1）或者乘两次，结果都和不切分的层不一样
    x, logits, experts = make_layer(24, E, seed=1)
    y, cache = ep_moe_forward(x, logits, experts, k, G)
    o, gate = cache['o'], cache['gate']
    assert np.array_equal(y, (gate[..., None] * o).sum(axis=1))
    if k > 1:
        assert not np.allclose(o.sum(axis=1), y) and not np.allclose((gate[..., None] ** 2 * o).sum(axis=1), y)


def test_capacity_drops_follow_the_moe_basics_rule():
    assert capacity(16, 8, 2, 1) == 4 and capacity(4096, 64, 2, 1.25) == 160 and capacity(16, 8, 2, 1.01) == 5
    idx, _ = route_topk(FIG_LOGITS, 2)
    keep = capacity_keep(idx, 8, 4)
    dropped = sorted((t, j) for t in range(16) for j in range(2) if not keep[t, j])
    # e2 收 9 份，第一选择 t0、t1、t4、t6 留下，t8、t12 丢掉，第二选择 t9、t11、t15 全丢
    # e3 收 5 份，第一选择 t2、t9、t14 和第二选择 t3 留下，t5 丢掉
    assert dropped == [(5, 1), (8, 0), (9, 1), (11, 1), (12, 0), (15, 1)]
    assert [int(idx[t, j]) for t, j in dropped] == [3, 2, 2, 2, 2, 2]
    loads = np.bincount(idx.reshape(-1), minlength=8)
    kept_per_expert = np.bincount(idx[keep], minlength=8)
    assert kept_per_expert.tolist() == np.minimum(loads, 4).tolist() and int((~keep).sum()) == int(np.maximum(loads - 4, 0).sum()) == 6
    # 任意的路由：每个 expert 留下 min(收到的, C) 份；丢掉的第一选择所在的 expert，第一选择就已经满了
    for seed in range(20):
        _, logits, _ = make_layer(24, 8, seed=seed)
        for k in (1, 2, 3):
            idx, _ = route_topk(logits, k)
            for cap in (1, 2, 4, 7):
                keep = capacity_keep(idx, 8, cap)
                assert np.bincount(idx[keep], minlength=8).tolist() == np.minimum(np.bincount(idx.reshape(-1), minlength=8), cap).tolist()
                for t, j in zip(*np.nonzero(~keep)):
                    e = idx[t, j]
                    ahead = int((idx[:, :j] == e).sum()) + int((idx[:t, j] == e).sum())
                    assert ahead >= cap
                for t, j in zip(*np.nonzero(keep)):
                    e = idx[t, j]
                    assert int((idx[:, :j] == e).sum()) + int((idx[:t, j] == e).sum()) < cap
    # 丢掉的那份是 0，门权重不重新归一化；两份都丢掉的 token 输出是 0（只剩残差）
    x, logits, experts = make_layer(16, 8, seed=2)
    y, cache = ep_moe_forward(x, np.array(FIG_LOGITS), experts, 2, 4, 1)
    gate = cache['gate']
    assert np.array_equal(y[5], gate[5, 0] * ep.ffn(experts[0], x[5:6])[0])
    assert np.array_equal(y[8], gate[8, 1] * ep.ffn(experts[6], x[8:9])[0])
    # 图的容量因子取 1：要发的 26 份，过网络的从 24 份降到 19 份（t5 那份本来留在本卡），GPU 1 只算 8 份
    assert cache['send'].sum() == 26 and wire_copies(cache['send']) == 19 and cache['send'][:, 1].sum() == 8
    y, cache = ep_moe_forward(x, np.array(FIG_LOGITS), experts, 2, 4, 0.25)
    assert capacity(16, 8, 2, 0.25) == 1 and not np.any(y[~kept(cache).any(axis=1)])


@pytest.mark.parametrize('G', [1, 2, 4, 8])
@pytest.mark.parametrize('cf', [None, 1.0])
def test_the_backward_matches_torch_autograd_of_the_unsplit_layer(G, cf, monkeypatch):
    x, logits, experts = make_layer(24, 8, seed=G, integer=False)
    log = Log(monkeypatch)
    y, cache = ep_moe_forward(x, logits, experts, 2, G, cf)
    dy = np.random.default_rng(G).normal(size=y.shape)
    dx, dlogits, grads = ep_moe_backward(dy, cache)
    # 前向两次、反向两次：dispatch、combine、combine 的反向（和 dispatch 同向）、dispatch 的反向（和 combine 同向）
    s = cache['send']
    assert [m.tolist() for m in log.mats] == [s.tolist(), s.T.tolist(), s.tolist(), s.T.tolist()]
    X = torch.tensor(x, requires_grad=True)
    L = torch.tensor(logits, requires_grad=True)
    Wi = [torch.tensor(w['wi'], requires_grad=True) for w in experts]
    Wo = [torch.tensor(w['wo'], requires_grad=True) for w in experts]
    idx, keep = cache['idx'], kept(cache)
    top = torch.softmax(L, dim=1).gather(1, torch.tensor(idx))
    gate = top / top.sum(dim=1, keepdim=True)
    rows = []
    for t in range(24):
        acc = torch.zeros(5, dtype=torch.float64)
        for j in range(2):
            if keep[t, j]:
                e = idx[t, j]
                acc = acc + gate[t, j] * (torch.relu(X[t] @ Wi[e]) @ Wo[e])
        rows.append(acc)
    Y = torch.stack(rows)
    (Y * torch.tensor(dy)).sum().backward()
    np.testing.assert_allclose(y, Y.detach().numpy(), rtol=0, atol=ATOL)
    np.testing.assert_allclose(dx, X.grad.numpy(), rtol=0, atol=ATOL)
    np.testing.assert_allclose(dlogits, L.grad.numpy(), rtol=0, atol=ATOL)
    for e in range(8):
        for name, w in (('wi', Wi[e]), ('wo', Wo[e])):
            want = np.zeros(w.shape) if w.grad is None else w.grad.numpy()
            np.testing.assert_allclose(grads[e][name], want, rtol=0, atol=ATOL)
    # 没选中的打分梯度是 0
    chosen = np.zeros(logits.shape, dtype=bool)
    np.put_along_axis(chosen, idx, True, axis=1)
    assert not np.any(dlogits[~chosen])


def test_torch_all_to_all_single_is_read_with_inspect_only():
    """torch 2.12.0 和 2.15.0：all_to_all_single 收两组 split sizes（份数不一样的 all-to-all），all_to_all 没有；
    torch.distributed.nn.functional 里带自动求导的那个，反向是把两组 split sizes 对调的 all-to-all。只读源码，不建进程组"""
    import torch.distributed as dist
    import torch.distributed.nn.functional as dnf
    assert not dist.is_initialized()
    p = inspect.signature(dist.all_to_all_single).parameters
    assert list(p)[:6] == ['output', 'input', 'output_split_sizes', 'input_split_sizes', 'group', 'async_op']
    assert [p[n].default for n in ('output_split_sizes', 'input_split_sizes', 'group', 'async_op')] == [None, None, None, False]
    assert list(inspect.signature(dist.all_to_all).parameters) == ['output_tensor_list', 'input_tensor_list', 'group', 'async_op']
    assert '`all_to_all_single` is experimental and subject to change' in dist.all_to_all_single.__doc__
    assert '`all_to_all` is experimental and subject to change' in dist.all_to_all.__doc__
    # grouped_mm 的文档：分组的矩阵乘，各个 expert 的权重形状一样、token 数可以不一样，目前要 SM ≥ 80 的 CUDA 卡上的 BF16
    doc = ' '.join(torch.nn.functional.grouped_mm.__doc__.split())
    assert 'Computes a grouped matrix multiply that shares weight shapes across experts but allows jagged token counts per expert, which is common in Mixture-of-Experts (MoE) layers.' in doc
    assert 'Inputs are currently expected to be ``torch.bfloat16`` values on CUDA devices with :math:`SM \\ge 80`.' in doc
    src = inspect.getsource(dnf._AlltoAllSingle)
    assert 'ctx.output_split_sizes = input_split_sizes' in src and 'ctx.input_split_sizes = output_split_sizes' in src
    back = src[src.index('def backward'):]
    assert '_AlltoAllSingle.apply' in back and 'ctx.output_split_sizes' in back and 'ctx.input_split_sizes' in back
    assert not dist.is_initialized()


def test_byte_counts_and_the_calc_answer():
    # 一次 all-to-all，BF16，DeepSeek-V3 的 k = 8、hidden 7168、64 路专家并行：8 × 14336 × 63/64
    one = a2a_bytes_per_token(8, 64, 2 * 7168)
    assert one == 112896 and one / 1024 == Fraction(441, 4)
    # MoE 层不重算时一层每步四次：451,584 字节 = 441 KiB
    assert training_bytes_per_token(8, 64, 7168) == 4 * one == 451584 == 441 * 1024
    # FP8 每份 7,168 字节加 56 个 FP32 缩放因子（224 字节），不算低延迟模式 dispatch 每份的头：一次 58,212 字节，是 BF16 的 0.516 倍
    assert 224 == 7168 // 128 * 4
    fp8 = a2a_bytes_per_token(8, 64, 7168 + 224)
    assert fp8 == 58212 and f'{float(fp8 / one):.3f}' == '0.516'
    both = training_bytes_per_token(8, 64, 7168, fp8=True, scale_bytes=224)
    assert both == 2 * fp8 + 2 * one == 342216 and f'{100 * float(both / 451584):.1f}' == '75.8'
    assert f'{float(both) / 1024:.0f}' == '334'
    # 每个 token 最多送到 4 个节点、每个节点经 InfiniBand 一份：FP8 时一次 dispatch 最多 4 × 7392 字节
    assert 4 * (7168 + 224) == 29568
    assert training_bytes_per_token(8, 64, 7168, fp8=True) == 338688 and Fraction(338688, 451584) == Fraction(3, 4)
    # 一张卡时都留在本卡；G 越大越接近 k 份
    assert a2a_bytes_per_token(8, 1, 14336) == 0 and a2a_bytes_per_token(2, 4, 14336) == Fraction(3, 2) * 14336
    # 和 moe-inference 那一页的公式（前向的 dispatch 加 combine）对得上：按文件路径读，不改 sys.path
    spec = importlib.util.spec_from_file_location('_moe_inference_for_ep_test', os.path.join(ROOT, 'solutions/inference/moe_inference.py'))
    mi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mi)
    for k, g in ((8, 64), (8, 8), (4, 8), (2, 4), (8, 1)):
        assert mi.a2a_bytes_per_token(k, g) == 2 * a2a_bytes_per_token(k, g, 2 * 7168)
    assert mi.a2a_bytes_per_token(8, 64) == 225792 and mi.a2a_bytes_per_token(8, 8) == 200704
    # 图：16 个 token 各 2 份、4 张卡，过网络 24 份，正好是路由和 token 在哪张卡无关时的平均 32 × 3/4；一次 336 KiB，四次 1,344 KiB，每个 token 84 KiB
    assert 16 * a2a_bytes_per_token(2, 4, 1) == 24
    assert 24 * 14336 == 336 * 1024 and 4 * 24 * 14336 / 16 == 84 * 1024


def test_guards_on_both_sides():
    x, logits, experts = make_layer(16, 8)
    with pytest.raises(ValueError, match=r'^at least one token, got 0$'):
        route_topk([], 2)
    with pytest.raises(ValueError, match=r'^every token has the same number of logits$'):
        route_topk([[1.0, 2.0], [1.0]], 1)
    for bad in (0, 9) + BAD_INTS:
        with pytest.raises(ValueError, match=rf'^k must be an integer in \[1, 8\], got {re.escape(_js(bad))}$'):
            route_topk(logits, bad)
    assert route_topk(logits, 1)[0].shape == (16, 1) and route_topk(logits, 8)[0].shape == (16, 8)
    for row, msg in (([1.0, float('nan')], '1, NaN'), ([float('inf'), 0], 'Infinity, 0'), ([-float('inf'), 2.5], '-Infinity, 2.5'), ([True, 1.0], 'true, 1'), (['a', 1.0], 'a, 1')):
        with pytest.raises(ValueError, match=rf'^a row of finite logits, got {re.escape(msg)}$'):
            route_topk([row], 1)
    with pytest.raises(ValueError, match=r'^k must be an integer in \[1, 0\], got 1$'):
        route_topk([[]], 1)
    for f, n in ((expert_gpu, 'an expert'), (token_gpu, 'a token')):
        for bad in (8,) + BAD_INTS:
            with pytest.raises(ValueError, match=rf'^{n} in \[0, 7\], got {re.escape(_js(bad))}$'):
                f(bad, 8, 4)
        assert f(0, 8, 4) == 0 and f(7, 8, 4) == 3 and f(np.int64(5), 8, 4) == 2
    for bad in (0,) + BAD_INTS:
        for args, shown in (((bad, 8, 2), (bad, 8, 2)), ((16, bad, 2), (16, bad, 2)), ((16, 8, bad), (16, 8, bad))):
            with pytest.raises(ValueError, match=rf'^tokens, experts and k must be positive integers, got {re.escape(", ".join(_js(v) for v in shown))}$'):
                capacity(*args, 1)
    for bad in (0, -1, float('nan'), float('inf'), True, None, '1'):
        with pytest.raises(ValueError, match=rf'^the capacity factor must be a positive finite number, got {re.escape(_js(bad))}$'):
            capacity(16, 8, 2, bad)
    assert capacity(16, 8, 2, 1e-9) == 1 and capacity(1, 1, 1, 1) == 1
    for bad in (0,) + BAD_INTS:
        with pytest.raises(ValueError, match=rf'^the number of GPUs must be a positive integer, got {re.escape(_js(bad))}$'):
            ep_moe_forward(x, logits, experts, 2, bad)
    with pytest.raises(ValueError, match=r'^the experts must split evenly over the GPUs, got E = 8, G = 3$'):
        ep_moe_forward(x[:12], logits[:12], experts, 2, 3)
    with pytest.raises(ValueError, match=r'^the tokens must split evenly over the GPUs, got T = 12, G = 8$'):
        ep_moe_forward(x[:12], logits[:12], experts, 2, 8)
    with pytest.raises(ValueError, match=r'^one row of logits per token, got 15 rows for 16 tokens$'):
        ep_moe_forward(x, logits[:15], experts, 2, 4)
    with pytest.raises(ValueError, match=r'^one expert per logit, got 7 experts for 8 logits$'):
        ep_moe_forward(x, logits, experts[:7], 2, 4)
    for bad in (x.tolist(), x[0], np.where(np.eye(16, 5) > 0, np.nan, x)):
        with pytest.raises(ValueError, match=r'^x must be a 2-D array of finite numbers, one row per token$'):
            ep_moe_forward(bad, logits, experts, 2, 4)
    with pytest.raises(ValueError, match=r'^the capacity factor must be a positive finite number, got 0$'):
        ep_moe_forward(x, logits, experts, 2, 4, 0)
    with pytest.raises(ValueError, match=r'^the capacity factor must be a positive finite number, got 0$'):
        moe_forward_dense(x, logits, experts, 2, 0)
    assert ep_moe_forward(x, logits, experts, 2, 1)[0].shape == ep_moe_forward(x, logits, experts, 2, 8)[0].shape == (16, 5)
    _, cache = ep_moe_forward(x, logits, experts, 2, 4)
    for bad in (np.zeros((16, 4)), np.zeros((15, 5)), np.full((16, 5), np.inf), np.zeros((16, 5)).tolist()):
        with pytest.raises(ValueError, match=r'^dy must be a finite array of the output shape 16 × 5$'):
            ep_moe_backward(bad, cache)
    with pytest.raises(ValueError, match=r'^one row per token \(16\), got 15$'):
        figure_send_counts(FIG_ROUTE[:15])
    with pytest.raises(ValueError, match=r'^an expert in \[0, 7\], got 8$'):
        figure_send_counts(FIG_ROUTE[:15] + [[8, 0]])
    for bad in (-1, 1.5, float('nan'), float('inf'), True, np.True_, '2'):
        with pytest.raises(ValueError, match=rf'^copies must be a non-negative integer, got {re.escape(_js(bad))}$'):
            figure_kib(bad)
    for bad in (-0.001, 1.001, float('nan'), True, '0.5'):
        with pytest.raises(ValueError, match=rf'^a probability in \[0, 1\], got {re.escape(_js(bad))}$'):
            figure_f3(bad)
    assert figure_kib(0) == '0\u00a0KiB' and figure_kib(10**6) == '14,000,000\u00a0KiB' and figure_f3(0) == '0.000' and figure_f3(1) == '1.000'
    for name, args in (('k', (0, 64, 14336)), ('the number of GPUs', (8, 0, 14336)), ('the bytes per copy', (8, 64, 0))):
        with pytest.raises(ValueError, match=rf'^{name} must be a positive integer, got 0$'):
            a2a_bytes_per_token(*args)
    with pytest.raises(ValueError, match=r'^the hidden size must be a positive integer, got 1.5$'):
        training_bytes_per_token(8, 64, 1.5)
    with pytest.raises(ValueError, match=r"^fp8 must be True or False, got 1$"):
        training_bytes_per_token(8, 64, 7168, fp8=1)
    for bad in (-1, 1.5, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the scale bytes must be a non-negative integer, got {re.escape(_js(bad))}$'):
            training_bytes_per_token(8, 64, 7168, True, bad)
    assert training_bytes_per_token(8, 64, 7168, False, 224) == 451584


def test_js_prints_like_typescript():
    vals = (2, 2.0, -1, 1.5, -0.5, 0.001, 999999, 1e15, 1e20, 1e21, 1e-7, -2.5e-7, float('nan'), float('inf'), float('-inf'), True, False, '2', None, np.int64(3), 1.75)
    assert [_js(v) for v in vals] == ['2', '2', '-1', '1.5', '-0.5', '0.001', '999999', '1000000000000000', '100000000000000000000', '1e+21', '1e-7', '-2.5e-7', 'NaN', 'Infinity', '-Infinity', 'true', 'false', '2', 'None', '3', '1.75']
    # toFixed(3)：按精确的二进制值取三位小数，正好在中点时取大的（0.0625 是精确的二进制小数，Python 的 :.3f 会给 0.062）
    assert [figure_f3(v) for v in (0.0625, 0.4375, 0.0005, 0.43665882361511, 0.16063780401411)] == ['0.063', '0.438', '0.001', '0.437', '0.161']
    assert f'{0.0625:.3f}' == '0.062'


def test_the_inputs_are_not_changed():
    x, logits, experts = make_layer(16, 8, seed=4)
    saved = copy.deepcopy((x, logits, experts))
    y, cache = ep_moe_forward(x, logits, experts, 2, 4, 1.0)
    dy = np.ones_like(y)
    dy0 = dy.copy()
    ep_moe_backward(dy, cache)
    moe_forward_dense(x, logits, experts, 2, 1.0)
    assert np.array_equal(x, saved[0]) and np.array_equal(logits, saved[1]) and np.array_equal(dy, dy0)
    assert all(np.array_equal(a[n], b[n]) for a, b in zip(experts, saved[2]) for n in ('wi', 'wo'))
    rows = [list(r) for r in FIG_LOGITS]
    route_topk(rows, 2)
    assert rows == [list(r) for r in FIG_LOGITS]
    idx, _ = route_topk(FIG_LOGITS, 2)
    idx0, keep = idx.copy(), np.ones(idx.shape, dtype=bool)
    permute(idx, keep, 4, 8)
    capacity_keep(idx, 8, 4)
    assert np.array_equal(idx, idx0) and keep.all()
    chunks = [[(i, j) for j in range(3)] for i in range(3)]
    all_to_all(chunks)
    assert chunks == [[(i, j) for j in range(3)] for i in range(3)]


def test_the_handwrite_answer_code_matches_the_unsplit_layer():
    mdx = _read('src/content/topics/distributed/expert-parallel.mdx')
    q = mdx[mdx.index('  - id: ep-handwrite'):mdx.index('\npapers:')]
    code = textwrap.dedent(re.search(r'```python\n(.*?)\n *```', q, re.S).group(1))
    ns = {}
    exec(compile(code, 'ep-handwrite', 'exec'), ns)
    for G, E, k in ((1, 8, 2), (2, 8, 2), (4, 8, 2), (8, 8, 2), (4, 16, 4)):
        x, logits, experts = make_layer(24, E, seed=G + k)
        assert np.array_equal(ns['ep_moe_forward'](x, logits, experts, k, G), moe_forward_dense(x, logits, experts, k))
    assert ns['route_topk'](np.array(FIG_LOGITS), 2)[0].tolist() == FIG_ROUTE


def test_figure_twins_match_the_typescript():
    ts = _read('src/lib/ep-a2a.ts')
    block = re.search(r'export const EA_LOGITS: readonly \(readonly number\[\]\)\[\] = \[\n(.*?)\n\];', ts, re.S).group(1)
    assert tuple(tuple(float(v) for v in row.split(',')) for row in re.findall(r'\[([^\]]*)\]', block)) == FIG_LOGITS
    consts = dict(re.findall(r'export const (EA_[A-Z]+) = (\d+);', ts))
    assert {k: int(v) for k, v in consts.items()} == {'EA_G': 4, 'EA_E': 8, 'EA_K': 2, 'EA_T': 16, 'EA_HIDDEN': 7168, 'EA_NBYTES': 2, 'EA_CF': 1, 'EA_FEAT': 0}
    assert (ep.FIG_G, ep.FIG_E, ep.FIG_K, ep.FIG_T, ep.FIG_HIDDEN, ep.FIG_NBYTES, ep.FIG_CF, ep.FIG_FEAT) == (4, 8, 2, 16, 7168, 2, 1, 0)
    unit = _read('tests/unit/ep-a2a.test.tsx')
    lit = lambda name: re.search(rf'^const {name} = (.*);$', unit, re.M).group(1)
    assert lit('ROUTE') == str(FIG_ROUTE) and lit('LOADS') == '[4, 2, 9, 5, 3, 2, 4, 3]'
    send = re.search(r'^const SEND = \[\n(.*?)\n\];', unit, re.S | re.M).group(1)
    assert [[int(v) for v in r.split(',')] for r in re.findall(r'\[([^\]]*)\]', send)] == FIG_SEND
    reads = re.search(r'^const READS: Record<string, string> = \{\n(.*?)\n\};', unit, re.S | re.M).group(1)
    want = {}
    for key, nb, val in re.findall(r"^  (\w+): (nb\()?'([^']*)'\)?,$", reads, re.M):
        want[key] = val.replace('~', '\u00a0') if nb else val
    got = figure_readouts()
    got.update({f'send{i}': r for i, r in enumerate(got.pop('send'))})
    assert got == want and len(want) == 32
    # 图的读数和解法一致：dispatch 过网络 24 份、最忙的 GPU 1 收 14 份；门权重是 σ(1) 和 σ(−1)（t0 的两个打分差 1.0）
    assert figure_readouts()['send'] == [' / '.join(map(str, r)) for r in FIG_SEND]
    assert [figure_f3(1 / (1 + math.exp(-1))), figure_f3(1 / (1 + math.exp(1)))] == [got['w1'], got['w2']]
    # 守卫的错误信息：每一条都原样出现在 TypeScript 里
    for msg in (
        'a row of finite logits, got ',
        'at least one token, got 0',
        'every token has the same number of logits',
        'k must be an integer in [1, ${e}], got ${k}',
        'an expert in [0, ${EA_E - 1}], got ${e}',
        'a token in [0, ${EA_T - 1}], got ${t}',
        'one row per token (${EA_T}), got ${idx.length}',
        'tokens, experts and k must be positive integers, got ${t}, ${e}, ${k}',
        'the capacity factor must be a positive finite number, got ${cf}',
        'copies must be a non-negative integer, got ${copies}',
        'a probability in [0, 1], got ${x}',
    ):
        assert msg in ts
