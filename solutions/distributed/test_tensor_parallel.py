"""tensor_parallel.py 的测试：列表上模拟的集合通信和按 ring 算的通信量，列切 + 行切的 MLP（前向、反向）和不切的一样，
f 的反向要 all-reduce，词表并行的交叉熵和 `torch` 2.12.0 和 2.15.0 的 cross_entropy 一样，序列并行的 reduce-scatter + all-gather 等于 all-reduce、
模拟里通信量不变（不算反向多做的 all-gather），一层的 f、g 前向、反向各 2 次（`torch` 的自动求导，float64），本页「图示」一节的表逐格对上，计算题和对比题里的数，守卫的两侧。
不起进程组：`torch` 2.12.0 和 2.15.0 的 ColwiseParallel、RowwiseParallel 怎样切 nn.Linear 的权重，用 inspect 读它们的源码。"""
import ast
import inspect
import math
import os
import re

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tensor_parallel import (
    COLUMN,
    ROW,
    WEIGHTS,
    Comm,
    _js,
    all_gather,
    all_reduce,
    dense_layer,
    gelu,
    gelu_grad,
    layer_activation_bytes,
    make_weights,
    pad_vocab,
    reduce_scatter,
    ring_volume,
    shard_weights,
    sp_mlp,
    tp_comm_bytes,
    tp_layer,
    tp_mlp,
    tp_mlp_backward,
    vocab_parallel_ce,
    vocab_parallel_embedding,
)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
MDX = os.path.join(ROOT, 'src', 'content', 'topics', 'distributed', 'tensor-parallel.mdx')
MiB, GiB = 2 ** 20, 2 ** 30


@pytest.fixture(autouse=True)
def _raise_on_float_errors():
    # 下溢不算错：交叉熵里 exp(很负的数) 本来就是 0
    with np.errstate(divide='raise', over='raise', invalid='raise'):
        yield


def _rng(seed=0):
    return np.random.default_rng(seed)


def _mlp_data(n=6, h=8, f=32, seed=0):
    r = _rng(seed)
    return r.standard_normal((n, h)), r.standard_normal((h, f)) / math.sqrt(h), r.standard_normal((f, h)) / math.sqrt(f)


def _dense(x, a, b):
    return gelu(x @ a) @ b


def test_collectives_on_lists_of_arrays():
    r = _rng(1)
    xs = [r.standard_normal((4, 3)) for _ in range(4)]
    keep = [x.copy() for x in xs]
    comm = Comm()
    s = all_reduce(xs, comm)
    m = all_reduce(xs, comm, op='max')
    for out in s:
        assert np.array_equal(out, np.sum(np.stack(keep), axis=0))
    for out in m:
        assert np.array_equal(out, np.max(np.stack(keep), axis=0))
    s[0][0, 0] = 99.0  # 每张卡一份自己的拷贝
    assert s[1][0, 0] != 99.0
    g = all_gather(xs, comm)
    rs = reduce_scatter(xs, comm)
    for out in g:
        assert np.array_equal(out, np.concatenate(keep, axis=0))
    for i, out in enumerate(rs):
        assert np.array_equal(out, np.sum(np.stack(keep), axis=0)[i:i + 1])
    # reduce-scatter 再 all-gather 就是 all-reduce（ring all-reduce 正是这两步）
    for a, b in zip(all_gather(reduce_scatter(xs, comm), comm), all_reduce(xs, comm)):
        assert np.array_equal(a, b)
    assert comm.calls[:4] == [('all_reduce', 12, 'sum'), ('all_reduce', 12, 'max'), ('all_gather', 12, None), ('reduce_scatter', 12, None)]
    assert all(np.array_equal(x, k) for x, k in zip(xs, keep))


def test_ring_volume_per_gpu():
    calls = [('all_reduce', 80, 'sum'), ('all_gather', 10, None), ('reduce_scatter', 80, None)]
    # all-reduce 2(t − 1)/t·n，all-gather 每张卡的 n 发给另外 t − 1 张，reduce-scatter (t − 1)/t·n
    assert ring_volume(calls, 8) == 2 * 7 / 8 * 80 + 7 * 10 + 7 / 8 * 80 == 280
    assert ring_volume(calls, 1) == 0
    # reduce-scatter 和 all-gather 合起来正好是一次 all-reduce
    assert ring_volume([('reduce_scatter', 64, None), ('all_gather', 8, None)], 8) == ring_volume([('all_reduce', 64, 'sum')], 8) == 112


@pytest.mark.parametrize('t', [1, 2, 4, 8])
def test_tp_mlp_matches_the_unsplit_mlp_with_one_all_reduce(t):
    x, a, b = _mlp_data()
    keep = [x.copy(), a.copy(), b.copy()]
    comm = Comm()
    out = tp_mlp(x, a, b, t, comm)
    assert len(out) == t
    for z in out:
        # 和不切的只差浮点加法的次序；容差 10⁻¹⁴，两个 Python 上实测最多 4.4 × 10⁻¹⁶
        np.testing.assert_allclose(z, _dense(x, a, b), rtol=0, atol=1e-14)
    assert comm.calls == [('all_reduce', 6 * 8, 'sum')]
    assert all(np.array_equal(u, k) for u, k in zip((x, a, b), keep))


def test_splitting_a_by_rows_would_need_a_sync_before_gelu():
    # 1909.08053 v4 式 (2)：A 按行切时每张卡得到 X_i A_i，GeLU(X1A1 + X2A2) ≠ GeLU(X1A1) + GeLU(X2A2)
    x, a, _ = _mlp_data()
    x1, x2 = np.split(x, 2, axis=1)
    a1, a2 = np.split(a, 2, axis=0)
    assert np.allclose(x1 @ a1 + x2 @ a2, x @ a, rtol=0, atol=1e-14)  # 实测最多 4.4 × 10⁻¹⁶
    assert np.max(np.abs(gelu(x1 @ a1) + gelu(x2 @ a2) - gelu(x @ a))) > 0.1  # 实测 0.80
    # 按列切就不用同步：[GeLU(XA1), GeLU(XA2)] 拼起来就是 GeLU(XA)（式 (3)）。这里用整数值的 X、A，
    # 矩阵乘法没有舍入，不管 BLAS 对切开的列怎样分块都逐位相同；GeLU 是逐元素的
    xi, ai = np.round(x), np.round(4 * a)
    c1, c2 = np.split(ai, 2, axis=1)
    assert np.array_equal(np.concatenate([gelu(xi @ c1), gelu(xi @ c2)], axis=1), gelu(xi @ ai))


def test_gelu_is_torch_tanh_gelu_and_its_derivative_is_autograd():
    x = np.linspace(-6, 6, 241)
    xt = torch.tensor(x, requires_grad=True)
    y = F.gelu(xt, approximate='tanh')
    y.sum().backward()
    # 同一个式子，只差浮点的次序；两个 Python 上实测最多 8.9 × 10⁻¹⁶（值）和 2.9 × 10⁻¹⁵（导数）。值的容差 10⁻¹⁴；
    # 导数里 tanh 的 1 个末位放大到约 5.6 × 10⁻¹⁵，NumPy 和 torch 的 tanh 在别的平台上差 3 个末位就过 10⁻¹⁴，所以用 10⁻¹³
    np.testing.assert_allclose(gelu(x), y.detach().numpy(), rtol=0, atol=1e-14)
    np.testing.assert_allclose(gelu_grad(x), xt.grad.numpy(), rtol=0, atol=1e-13)


@pytest.mark.parametrize('t', [1, 2, 4, 8])
def test_tp_mlp_backward_is_autograd_and_dx_needs_the_all_reduce(t):
    x, a, b = _mlp_data(seed=2)
    dz = _rng(3).standard_normal(x.shape)
    xt, at, bt = (torch.tensor(u, requires_grad=True) for u in (x, a, b))
    (F.gelu(xt @ at, approximate='tanh') @ bt * torch.tensor(dz)).sum().backward()
    keep = [u.copy() for u in (x, a, b, dz)]
    comm = Comm()
    dx, das, dbs = tp_mlp_backward(x, a, b, t, dz, comm)
    assert all(np.array_equal(u, k) for u, k in zip((x, a, b, dz), keep))
    # 和不切的自动求导只差浮点加法的次序；容差 10⁻¹³，两个 Python 上实测最多 1.3 × 10⁻¹⁵
    np.testing.assert_allclose(dx, xt.grad.numpy(), rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.concatenate(das, axis=1), at.grad.numpy(), rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.concatenate(dbs, axis=0), bt.grad.numpy(), rtol=0, atol=1e-13)
    assert [d.shape for d in das] == [(8, 32 // t)] * t and [d.shape for d in dbs] == [(32 // t, 8)] * t
    assert comm.calls == [('all_reduce', 6 * 8, 'sum')]
    if t > 1:
        # 只看一张卡的部分和不够：少了 f 的反向那次 all-reduce，dX 就错了
        u0 = x @ np.split(a, t, axis=1)[0]
        only0 = ((dz @ np.split(b, t, axis=0)[0].T) * gelu_grad(u0)) @ np.split(a, t, axis=1)[0].T
        assert np.max(np.abs(only0 - dx)) > 0.1  # 实测最小的是 1.3


def test_a_fused_gate_up_matrix_needs_gate_i_and_up_i_on_rank_i():
    # SwiGLU：gate 和 up 拼成一个 h × 2f 的矩阵 [G | U]。直接按列切成 t 段，前一半的卡只拿到 gate、后一半只拿到 up；
    # 第 i 张卡要拿 G 的第 i 组列和 U 的第 i 组列，才能在本卡上算 silu(XG_i) ⊙ XU_i（本页推的）
    r = _rng(7)
    x, g, u, w = r.standard_normal((6, 8)), r.standard_normal((8, 32)), r.standard_normal((8, 32)), r.standard_normal((32, 8))
    silu = lambda z: z / (1 + np.exp(-z))
    ref = (silu(x @ g) * (x @ u)) @ w
    t = 4
    fused = np.concatenate([g, u], axis=1)
    good = [np.concatenate([g_i, u_i], axis=1) for g_i, u_i in zip(np.split(g, t, axis=1), np.split(u, t, axis=1))]
    for shards, ok in ((good, True), (np.split(fused, t, axis=1), False)):
        parts = []
        for i, f_i in enumerate(shards):
            gate, up = np.split(x @ f_i, 2, axis=1)
            parts.append((silu(gate) * up) @ np.split(w, t, axis=0)[i])
        err = np.max(np.abs(sum(parts) - ref))
        # 对的切法只差浮点的次序（两个 Python 上实测 1.4 × 10⁻¹⁴），直接切开的差得很远（实测 110）
        assert (err < 1e-13) if ok else (err > 1.0)


def _ce_data(t, n=10, v_per=6, seed=4):
    r = _rng(seed)
    full = r.standard_normal((n, t * v_per)) * 3
    full[:, 0] += 1000.0  # 很大的 logit：不减最大值就会溢出
    # 目标落在每一段的第一个和最后一个词上，再加几个随机的
    edges = [i * v_per for i in range(t)] + [i * v_per + v_per - 1 for i in range(t)]
    targets = np.array((edges + list(r.integers(0, t * v_per, n)))[:n], dtype=np.int64)
    return full, targets


@pytest.mark.parametrize('t', [1, 2, 3, 4])
def test_vocab_parallel_ce_is_torch_cross_entropy_with_three_small_all_reduces(t):
    full, targets = _ce_data(t)
    # 每一段词表的最大值不一样：用自己那一段的最大值就对不上
    shards = np.split(full, t, axis=1)
    if t > 1:
        assert len({float(s.max()) for s in shards}) == t
    keep = [s.copy() for s in shards] + [targets.copy()]
    comm = Comm()
    out = vocab_parallel_ce(shards, targets, comm)
    ref = F.cross_entropy(torch.tensor(full), torch.tensor(targets), reduction='none').numpy()
    assert len(out) == t
    for loss in out:
        # 和 torch 只差浮点的次序；容差 10⁻¹³，两个 Python 上实测是 0（有一列加了 1000）
        np.testing.assert_allclose(loss, ref, rtol=0, atol=1e-13)
    # 三次 all-reduce，每次 n 个数（Megatron-LM 的 _VocabParallelCrossEntropy：最大值、目标的 logit、指数和）
    assert comm.calls == [('all_reduce', 10, 'max'), ('all_reduce', 10, 'sum'), ('all_reduce', 10, 'sum')]
    assert all(np.array_equal(s, k) for s, k in zip(shards + [targets], keep))
    # 加了 1000 时每一行的 softmax 在 float64 里是独热的（别的词的指数下溢成 0）；再在不加 1000 的 logits 上比一次，
    # 每张卡的指数和都不是 0，要各卡加起来才对（容差同上，两个 Python 上实测最多 8.9 × 10⁻¹⁶）
    plain = full.copy()
    plain[:, 0] -= 1000.0
    ref = F.cross_entropy(torch.tensor(plain), torch.tensor(targets), reduction='none').numpy()
    for loss in vocab_parallel_ce(np.split(plain, t, axis=1), targets, Comm()):
        np.testing.assert_allclose(loss, ref, rtol=0, atol=1e-13)


@pytest.mark.parametrize('t', [1, 2, 4])
def test_vocab_parallel_embedding_is_a_lookup_with_one_all_reduce(t):
    r = _rng(8)
    table = r.standard_normal((4 * t, 5))
    # 每一段词表的第一个和最后一个词，加上几个随机的
    ids = np.array([0, 4 * t - 1] + [4 * i for i in range(t)] + [4 * i + 3 for i in range(t)] + list(r.integers(0, 4 * t, 3)), dtype=np.int64)
    keep = table.copy()
    comm = Comm()
    out = vocab_parallel_embedding(ids, np.split(table, t, axis=0), comm)
    for e in out:
        assert np.array_equal(e, table[ids])  # 每个位置只有一张卡不是 0，加起来没有舍入
    assert comm.calls == [('all_reduce', ids.size * 5, 'sum')]
    assert np.array_equal(table, keep)


def test_vocab_parallel_ce_never_moves_the_logits():
    full, targets = _ce_data(8, n=4, v_per=16)
    comm = Comm()
    vocab_parallel_ce(np.split(full, 8, axis=1), targets, comm)
    # 收集 logits 要 n × V = 512 个数，这里每次只有 n = 4 个
    assert max(n for _, n, _ in comm.calls) == 4 and full.size == 512


@pytest.mark.parametrize('t', [1, 2, 4])
def test_sp_mlp_gives_the_sequence_shards_of_the_unsplit_mlp_with_the_same_volume(t):
    x, a, b = _mlp_data(n=8, seed=5)
    comm = Comm()
    x_seq = np.split(x, t, axis=0)
    keep = [u.copy() for u in x_seq + [a, b]]
    out = sp_mlp(x_seq, a, b, comm)
    assert all(np.array_equal(u, k) for u, k in zip(x_seq + [a, b], keep))
    for z, ref in zip(out, np.split(_dense(x, a, b), t, axis=0)):
        np.testing.assert_allclose(z, ref, rtol=0, atol=1e-14)  # 两个 Python 上实测最多 3.3 × 10⁻¹⁶
    assert comm.kinds() == ['all_gather', 'reduce_scatter']
    tp = Comm()
    tp_mlp(x, a, b, t, tp)
    # 序列并行把一次 all-reduce 换成 all-gather 和 reduce-scatter：按 ring 算每张卡发的一样多
    assert ring_volume(comm.calls, t) == ring_volume(tp.calls, t) == 2 * (t - 1) / t * 8 * 8


def _layer_case(t, sp, s=8, h=16, heads=4, seed=0):
    w = make_weights(h, heads, seed)
    x = torch.tensor(_rng(seed + 10).standard_normal((s, h)), requires_grad=True)
    ref = dense_layer(x, w, heads)
    gy = torch.tensor(_rng(seed + 20).standard_normal((s, h)))
    (ref * gy).sum().backward()
    shards = shard_weights(w, t, heads)
    keep = [{k: v.detach().clone() for k, v in sh.items()} for sh in shards]
    x2 = x.detach().clone().requires_grad_()
    comm = Comm()
    if sp:
        xs = [c.detach().clone().requires_grad_() for c in torch.chunk(x2.detach(), t, dim=0)]
        xs_keep = [c.detach().clone() for c in xs]
        outs = tp_layer(xs, shards, heads, comm, sp=True)
        assert all(torch.equal(c.detach(), k) for c, k in zip(xs, xs_keep))
        y = torch.cat(outs, dim=0)
        fwd = list(comm.calls)
        (y * gy).sum().backward()
        dx = torch.cat([c.grad for c in xs], dim=0)
    else:
        y = tp_layer(x2, shards, heads, comm)
        assert torch.equal(x2.detach(), x.detach())
        fwd = list(comm.calls)
        (y * gy).sum().backward()
        dx = x2.grad
    # tp_layer 不改调用者的输入和各卡的权重
    assert all(torch.equal(sh[k].detach(), kk[k]) for sh, kk in zip(shards, keep) for k in kk)
    return x, w, ref, shards, y, dx, fwd, comm.calls[len(fwd):]


@pytest.mark.parametrize('t', [1, 2, 4])
@pytest.mark.parametrize('sp', [False, True])
def test_a_layer_split_by_heads_and_columns_matches_the_unsplit_layer(t, sp):
    x, w, ref, shards, y, dx, _, _ = _layer_case(t, sp)
    # float64，和不切的只差浮点的次序；容差 10⁻¹³，两个 Python 上实测最多 5.3 × 10⁻¹⁵（输出、dX 和权重的梯度）
    torch.testing.assert_close(y, ref, rtol=0, atol=1e-13)
    torch.testing.assert_close(dx, x.grad, rtol=0, atol=1e-13)
    for k in WEIGHTS:
        # 每张卡的权重梯度拼起来就是不切的梯度：Q、K、V 和 A 按列拼，输出投影和 B 按行拼
        got = torch.cat([p[k].grad for p in shards], dim=1 if k in COLUMN else 0)
        torch.testing.assert_close(got, w[k].grad, rtol=0, atol=1e-13)
    assert set(COLUMN) | set(ROW) == set(WEIGHTS) and not set(COLUMN) & set(ROW)


@pytest.mark.parametrize('t', [2, 4])
def test_f_and_g_two_all_reduces_forward_and_two_backward_and_sp_the_same_volume(t):
    *_, fwd, bwd = _layer_case(t, sp=False)
    sh = 8 * 16
    # 1909.08053 v4 图 4：一层前向 2 次（两个 g）、反向 2 次（两个 f）all-reduce，每次 s·b·h 个数（这里 b = 1）
    assert fwd == [('all_reduce', sh, 'sum')] * 2 and bwd == [('all_reduce', sh, 'sum')] * 2
    *_, fwd_sp, bwd_sp = _layer_case(t, sp=True)
    # 2205.05198 v1：序列并行时是 4 次 all-gather 和 4 次 reduce-scatter，前向是 g_sp、g_sp_bar 各 2 次，反向倒过来
    assert [c[0] for c in fwd_sp] == ['all_gather', 'reduce_scatter'] * 2
    assert [c[0] for c in bwd_sp] == ['all_gather', 'reduce_scatter'] * 2
    # 每层每张卡的通信量（ring）：两种都是 8bsh(t − 1)/t（2104.04473 v5 §3.2；模拟里序列并行不多也不少，不算反向多做的 all-gather）
    assert ring_volume(fwd + bwd, t) == ring_volume(fwd_sp + bwd_sp, t) == 8 * sh * (t - 1) / t


def _compare_rows():
    """读本页 mdx 里 <Compare> 的三行，cells 是 JS 的单引号字符串（\\\\ 是一个反斜杠），和 Python 的字面量写法一样"""
    rows = {}
    with open(MDX, encoding='utf-8') as f:
        for m in re.finditer(r"\{ name: '([^']+)', cells: (\[.*?\]) \}", f.read()):
            rows[m.group(1)] = ast.literal_eval(m.group(2))
    return rows


ACT = {
    '$sbh(34 + \\tfrac{5as}{h})$': lambda s, b, h, a, t: s * b * h * (34 + 5 * a * s / h),
    '$sbh(10 + \\tfrac{24}{t} + \\tfrac{5as}{ht})$': lambda s, b, h, a, t: s * b * h * (10 + 24 / t + 5 * a * s / (h * t)),
    '$\\tfrac{sbh}{t}(34 + \\tfrac{5as}{h})$': lambda s, b, h, a, t: s * b * h * (34 + 5 * a * s / h) / t,
}


def test_the_compare_cells_are_the_simulation_and_the_formulas():
    rows = _compare_rows()
    assert list(rows) == ['不切', 'TP', 'TP + SP']
    assert [c[0] for c in rows.values()] == ['$s\\times b\\times h$', '$s\\times b\\times h$', '$\\tfrac{s}{t}\\times b\\times h$']
    assert [c[1] for c in rows.values()] == ['$s\\times b\\times 4h$', '$s\\times b\\times \\tfrac{4h}{t}$', '$s\\times b\\times \\tfrac{4h}{t}$']
    assert [c[2] for c in rows.values()] == ['无', '4 次 all-reduce', '4 次 all-gather、4 次 reduce-scatter']
    assert [c[3] for c in rows.values()] == list(ACT)
    # 形状：按本页的切法，每张卡上 LayerNorm 的输入和 FC1 的输出（b = 1）
    s, h, t = 8, 16, 4
    x, a, b = _mlp_data(n=s, h=h, f=4 * h, seed=6)
    assert np.split(x, t, axis=0)[0].shape == (s // t, h)
    assert (x @ np.split(a, t, axis=1)[0]).shape == (s, 4 * h // t)
    # 通信：前向、反向各 2 次，一层共 4 次；序列并行共 4 次 all-gather、4 次 reduce-scatter；
    # 图注的通信量 8bsh(t − 1)/t 两种都一样（上面的测试逐次核对过）
    *_, fwd, bwd = _layer_case(t, sp=False)
    assert len(fwd) == len(bwd) == 2
    assert [c[0] for c in fwd + bwd] == ['all_reduce'] * 4
    *_, fwd_sp, bwd_sp = _layer_case(t, sp=True)
    calls = [c[0] for c in fwd_sp + bwd_sp]
    assert (calls.count('all_gather'), calls.count('reduce_scatter'), len(calls)) == (4, 4, 8)
    # 激活：和 layer_activation_bytes 一样，t = 1 时三格一样
    for shape in ((2048, 1, 12288, 96), (4096, 2, 8192, 64), (512, 4, 1024, 16)):
        for tt in (1, 2, 8):
            got = [f(*shape, tt) for f in ACT.values()]
            want = [layer_activation_bytes(*shape), layer_activation_bytes(*shape, t=tt), layer_activation_bytes(*shape, t=tt, sp=True)]
            # 同一个式子、同样的运算次序，两边逐位相等（实测差 0）
            assert got == want, (shape, tt)
            if tt == 1:
                assert len({round(g) for g in got}) == 1


def test_activation_bytes_for_the_gpt3_shape_in_the_compare_answer():
    # 175B 的形状：s = 2048、b = 1、h = 12288、a = 96，t = 8；5as/h = 80
    shape = (2048, 1, 12288, 96)
    assert 5 * 96 * 2048 / 12288 == 80
    full, tp, sp = layer_activation_bytes(*shape), layer_activation_bytes(*shape, t=8), layer_activation_bytes(*shape, t=8, sp=True)
    assert (full, tp, sp) == (114 * 2048 * 12288, 23 * 2048 * 12288, 14.25 * 2048 * 12288)
    assert [f'{v / 1e9:.3g}' for v in (full, tp, sp)] == ['2.87', '0.579', '0.359']
    # TP 去掉的 24sbh 和 5as²b 都除以 t，剩下 10sbh 不除；加上序列并行，10sbh 也除以 t
    assert tp - sp == 10 * 2048 * 12288 * (1 - 1 / 8)


def test_the_calc_answer():
    r = tp_comm_bytes(1, 4096, 8192, 8, 80)
    # bsh = 2²⁵ 个元素，BF16 是 64 MiB；ring 每张卡每次发 2·7/8 倍，112 MiB；每层 4 次，448 MiB；80 层 35 GiB
    assert 1 * 4096 * 8192 == 2 ** 25
    assert (r['message'], r['per_all_reduce'], r['per_layer'], r['total']) == (64 * MiB, 112 * MiB, 448 * MiB, 35 * GiB)
    # 2104.04473 v5 §3.2 的 8bsh(t − 1)/t 个元素，乘 2 字节
    assert r['per_layer'] == 8 * 2 ** 25 * 7 / 8 * 2
    rr = tp_comm_bytes(1, 4096, 8192, 8, 80, recompute=True)
    assert (rr['per_layer'], rr['total']) == (672 * MiB, 52.5 * GiB)
    # b 和每个元素的字节数各加倍（FP32、两条序列），总量是 4 倍
    assert tp_comm_bytes(2, 4096, 8192, 8, 80, nbytes=4)['total'] == 140 * GiB
    # 按题目给的示意带宽：NVLink 每张卡 300 GB/s、跨节点每张卡 25 GB/s
    assert f'{35 * GiB / 300e9:.3g}' == '0.125' and f'{35 * GiB / 25e9:.3g}' == '1.5'
    assert round(35 * GiB / 25e9, 3) == 1.503
    # 计算：每层前向加反向 72bsh²(1 + s/6h) FLOPs（2205.05198 v1 式 (7)，不算词表那一项），每张卡 1/t
    flops = 72 * 4096 * 8192 ** 2 * (1 + 4096 / (6 * 8192)) / 8 * 80
    assert f'{flops:.4g}' == '2.144e+14' and f'{flops / 400e12:.3g}' == '0.536'
    # 通信和计算的时间：NVLink 上约是计算的 0.234，跨节点约 2.80 倍
    assert f'{35 * GiB / 300e9 / (flops / 400e12):.3g}' == '0.234' and f'{35 * GiB / 25e9 / (flops / 400e12):.3g}' == '2.8'
    # 通信（个元素）和计算（FLOPs）之比 8bsh(t − 1)/t ÷ (72bsh²(1 + s/6h)/t) = (t − 1)/(9h(1 + s/6h))
    for b, s, h, t in ((1, 4096, 8192, 8), (2, 2048, 12288, 4), (4, 1024, 4096, 2)):
        comm = 8 * b * s * h * (t - 1) / t
        comp = 72 * b * s * h ** 2 * (1 + s / (6 * h)) / t
        # 两边按不同的次序乘除，容差 10⁻¹⁴（约 45 个末位）；两个 Python 上实测差 0
        assert math.isclose(comm / comp, (t - 1) / (9 * h * (1 + s / (6 * h))), rel_tol=1e-14)
    # t = 1 时不通信
    assert tp_comm_bytes(1, 4096, 8192, 1, 80)['total'] == 0
    # t 从 4 到 8：每张卡每层的通信从 8bsh·3/4 涨到 8bsh·7/8，只多 1/6（本页算的）
    assert tp_comm_bytes(1, 4096, 8192, 8, 80)['total'] / tp_comm_bytes(1, 4096, 8192, 4, 80)['total'] == 7 / 6


def test_vocab_padding():
    # 1909.08053 v4 §5.1：每张卡上的词表是 128 的倍数，到 8 路就是 1024 的倍数，50,257 补到 51,200，每张卡 6,400
    assert pad_vocab(50257, 8) == 51200 and 51200 // 8 == 6400 == 50 * 128
    assert pad_vocab(51200, 8) == 51200 and pad_vocab(1, 1) == 128 and pad_vocab(129, 1, per_gpu=1) == 129
    assert pad_vocab(50257, 1) == 50304


def test_torch_shards_nn_linear_like_the_page():
    # 不起进程组，只读源码（inspect）：`torch` 2.12.0 和 2.15.0 的 ColwiseParallel 把 nn.Linear 的权重切成 Shard(0)，RowwiseParallel 切成 Shard(1)
    from torch.distributed.tensor.parallel import style

    assert '[Shard(0)]' in inspect.getsource(style.ColwiseParallel._partition_linear_fn)
    assert '[Shard(1)],' in inspect.getsource(style.RowwiseParallel._partition_linear_fn)
    # nn.Linear 的权重是 out × in，Y = XWᵀ；第 0 维切开就是按列切本页的 A = Wᵀ，第 1 维切开就是按行切 B
    _, a, b = _mlp_data()
    fc1, fc2 = torch.nn.Linear(8, 32, bias=False, dtype=torch.float64), torch.nn.Linear(32, 8, bias=False, dtype=torch.float64)
    with torch.no_grad():
        fc1.weight.copy_(torch.tensor(a.T))
        fc2.weight.copy_(torch.tensor(b.T))
    for w_i, a_i in zip(torch.chunk(fc1.weight, 4, dim=0), np.split(a, 4, axis=1)):
        assert np.array_equal(w_i.detach().numpy().T, a_i)
    for w_i, b_i in zip(torch.chunk(fc2.weight, 4, dim=1), np.split(b, 4, axis=0)):
        assert np.array_equal(w_i.detach().numpy().T, b_i)


BAD_INT = (0, -1, 2.5, float('nan'), float('inf'), True, np.True_, '2', None)


def test_js_prints_numbers_like_javascript():
    # 错误信息里的数照 JavaScript 的 String(x) 打印，和本站别的解法一样
    cases = [(0, '0'), (-1, '-1'), (2.0, '2'), (2.5, '2.5'), (123.0, '123'), (0.001, '0.001'), (1e-7, '1e-7'), (-2.5e-7, '-2.5e-7'),
             (1e21, '1e+21'), (1.5e300, '1.5e+300'), (float('nan'), 'NaN'), (float('inf'), 'Infinity'), (float('-inf'), '-Infinity'),
             (np.float64(0.1), '0.1'), (True, 'True'), ('2', "'2'"), (None, 'None')]
    assert [_js(v) for v, _ in cases] == [w for _, w in cases]


def test_guards():
    x, a, b = _mlp_data()
    for bad in BAD_INT:
        shown = re.escape(_js(bad))
        for name, call in (
            ('t', lambda v: tp_mlp(x, a, b, v, Comm())),
            ('t', lambda v: tp_mlp_backward(x, a, b, v, x, Comm())),
            ('t', lambda v: ring_volume([], v)),
            ('t', lambda v: shard_weights(make_weights(8, 2), v, 2)),
            ('v', lambda v: pad_vocab(v, 8)),
            ('t', lambda v: pad_vocab(10, v)),
            ('per_gpu', lambda v: pad_vocab(10, 8, v)),
            ('b', lambda v: tp_comm_bytes(v, 1, 1, 1, 1)),
            ('s', lambda v: tp_comm_bytes(1, v, 1, 1, 1)),
            ('h', lambda v: tp_comm_bytes(1, 1, v, 1, 1)),
            ('t', lambda v: tp_comm_bytes(1, 1, 1, v, 1)),
            ('layers', lambda v: tp_comm_bytes(1, 1, 1, 1, v)),
            ('nbytes', lambda v: tp_comm_bytes(1, 1, 1, 1, 1, v)),
            ('s', lambda v: layer_activation_bytes(v, 1, 1, 1)),
            ('b', lambda v: layer_activation_bytes(1, v, 1, 1)),
            ('h', lambda v: layer_activation_bytes(1, 1, v, 1)),
            ('a', lambda v: layer_activation_bytes(1, 1, 1, v)),
            ('t', lambda v: layer_activation_bytes(1, 1, 1, 1, v)),
            ('h', lambda v: make_weights(v, 1)),
            ('heads', lambda v: make_weights(8, v)),
        ):
            with pytest.raises(ValueError, match=rf'^{name} must be an integer of at least 1, got {shown}$'):
                call(bad)
    with pytest.raises(ValueError, match=r'^the MLP width 32 must be divisible by t = 3$'):
        tp_mlp(x, a, b, 3, Comm())
    for bad_x in (x[0], x.astype(np.float64) * np.nan, [list(r) for r in x]):
        with pytest.raises(ValueError, match=r'^x must be a 2-D array of finite numbers \(tokens × h\)$'):
            tp_mlp(bad_x, a, b, 2, Comm())
    for aa, bb in ((a.T, b), (a, b.T), (a[:4], b), (a[:, :16], b), (list(a), b), (a, list(b)), (a[None], b), (a[:, :, None], b)):
        with pytest.raises(ValueError, match=r'^a must be h × f and b f × h with h = 8, got a '):
            tp_mlp(x, aa, bb, 2, Comm())
    for dz in (x[:3], x * np.inf, list(x)):
        with pytest.raises(ValueError, match=r'^dz must be a finite array shaped like x \(6, 8\)$'):
            tp_mlp_backward(x, a, b, 2, dz, Comm())
    for bad in ([], (), None, x, [x, 'y']):
        with pytest.raises(ValueError, match=r'^needs a non-empty list of arrays, one per GPU$'):
            all_reduce(bad, Comm())
    for bad in ([x, x[:3]], [x, x * np.nan]):
        with pytest.raises(ValueError, match=r'^every GPU must hold a finite array of the same shape$'):
            all_gather(bad, Comm())
    for bad in ('mean', 'SUM', None, 0):
        with pytest.raises(ValueError, match=rf"^op is 'sum' or 'max', got {re.escape(repr(bad))}$"):
            all_reduce([x], Comm(), op=bad)
    with pytest.raises(ValueError, match=r'^the first axis \(6\) must be divisible by t = 4$'):
        reduce_scatter([x] * 4, Comm())
    with pytest.raises(ValueError, match=r'^every GPU must hold a finite array of the same shape$'):
        reduce_scatter([x, x[:3]], Comm())
    # 序列并行的 MLP：all-gather 先查每张卡上的那一段，拼起来再查 MLP 的形状和宽度
    with pytest.raises(ValueError, match=r'^every GPU must hold a finite array of the same shape$'):
        sp_mlp([x[:4], x[4:]], a, b, Comm())
    with pytest.raises(ValueError, match=r'^a must be h × f and b f × h with h = 8, got a \(32, 8\) and b \(32, 8\)$'):
        sp_mlp(np.split(x, 2, axis=0), a.T, b, Comm())
    with pytest.raises(ValueError, match=r'^the MLP width 32 must be divisible by t = 3$'):
        sp_mlp(np.split(x, 3, axis=0), a, b, Comm())
    full, targets = _ce_data(2)
    shards = np.split(full, 2, axis=1)
    with pytest.raises(ValueError, match=r'^each GPU holds an n × V/t array of logits$'):
        vocab_parallel_ce([s[0] for s in shards], targets, Comm())
    with pytest.raises(ValueError, match=r'^every GPU must hold a finite array of the same shape$'):
        vocab_parallel_ce([shards[0], shards[1][:, :5]], targets, Comm())
    for bad_t in (targets[:-1], np.append(targets, 0), targets.astype(np.float64), targets + 12, targets - 13, list(targets), targets[:, None]):
        with pytest.raises(ValueError, match=r'^targets must be 10 integers in \[0, 12\)$'):
            vocab_parallel_ce(shards, bad_t, Comm())
    table = np.zeros((12, 3))
    with pytest.raises(ValueError, match=r'^each GPU holds a V/t × h slice of the embedding table$'):
        vocab_parallel_embedding(np.array([0]), [table[:, 0], table[:, 1]], Comm())
    for bad_ids in (np.array([24]), np.array([-1]), np.array([0.0]), np.array([[0]]), [0, 1]):
        with pytest.raises(ValueError, match=r'^ids must be a 1-D array of integers in \[0, 24\)$'):
            vocab_parallel_embedding(bad_ids, [table, table], Comm())
    with pytest.raises(ValueError, match=r'^needs a non-empty list of arrays, one per GPU$'):
        vocab_parallel_embedding(np.array([0]), [], Comm())
    with pytest.raises(ValueError, match=r'^h = 10 must be divisible by the 4 heads$'):
        make_weights(10, 4)
    with pytest.raises(ValueError, match=r'^the 4 heads must be divisible by t = 3$'):
        shard_weights(make_weights(12, 4), 3, 4)
    # 接受的一侧：t = 1、NumPy 的整数和 2.0 这样的整数值、边上的目标 0 和 V − 1
    assert len(tp_mlp(x, a, b, np.int64(2), Comm())) == 2 and len(tp_mlp(x, a, b, 1.0, Comm())) == 1
    edge = np.array([0, 11] * 5, dtype=np.int64)
    np.testing.assert_allclose(vocab_parallel_ce(shards, edge, Comm())[0],
                               F.cross_entropy(torch.tensor(full), torch.tensor(edge), reduction='none').numpy(), rtol=0, atol=1e-13)
    assert pad_vocab(np.int64(50257), 8.0) == 51200 and tp_comm_bytes(1, 1, 1, 2, 1)['total'] == 8
    assert layer_activation_bytes(np.int64(2), 1, 1, 1) == 2 * (34 + 10) and ring_volume([('all_reduce', 4, 'sum')], np.int64(2)) == 4
    assert len(shard_weights(make_weights(np.int64(8), 2.0), 2, 2)) == 2
