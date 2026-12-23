"""activation_recompute.py 的测试：每层激活的五项加起来是 2205.05198 v1 表 2 的六行（任意形状，精确的分数），GPT-3 175B 的数（0.856、2.013、2.869、0.579、0.359、0.327、0.107 GB）和计算题里的数；
checkpointed 的前向只存每段的输入，每个块的前向在反向时再跑一遍（forward pre-hook 计数），float64 下训练几步以后的 loss、梯度和参数和不重算时一模一样，块里有 dropout 时也一样（默认恢复随机数状态），
不恢复时就不一样；use_reentrant 不写时警告、按 True 跑；torch 的 checkpoint_sequential 最后一段不重算；1604.06174 的 n/k + k 在 √n 四舍五入处最小；守卫的两侧，不改调用者的输入；
图的孪生和 src/lib/act-memory.ts、tests/unit/act-memory.test.tsx 的读数逐个对上，守卫和错误信息一样。
torch 的默认值只用 inspect 读：inspect.signature 读 checkpoint 的 use_reentrant、early_stop 和 save_on_cpu 的 pin_memory，preserve_rng_state 在 torch 2.15.0 的签名里，
在 torch 2.12.0 里是 **kwargs 里取的，用 inspect.getsource 读那一行。在 torch 2.12.0 和 2.15.0 上跑过。"""
import copy
import inspect
import math
import os
import re
import warnings
from fractions import Fraction

import numpy as np
import pytest
import torch
from torch.utils.checkpoint import checkpoint, checkpoint_sequential

from activation_recompute import (
    FIG_SEQS,
    FIG_SHAPE,
    FIG_TERMS,
    FIG_TPS,
    _js,
    _run,
    activation_bytes,
    best_segments,
    checkpointed,
    chen_cost,
    figure_fmt,
    figure_layer,
    figure_pct,
    figure_readouts,
    figure_terms,
    full_recompute_bytes,
    segment_sizes,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GPT3 = dict(h=12288, a=96)
BAD_INTS = (0, -1, 1.5, float('nan'), float('inf'), True, np.True_, '2')


class Block(torch.nn.Module):
    """一个 pre-LN 的 MLP 块，带残差，输出前一个 dropout；float64"""

    def __init__(self, d, p):
        super().__init__()
        self.ln = torch.nn.LayerNorm(d, dtype=torch.float64)
        self.fc1 = torch.nn.Linear(d, 4 * d, dtype=torch.float64)
        self.fc2 = torch.nn.Linear(4 * d, d, dtype=torch.float64)
        self.drop = torch.nn.Dropout(p)

    def forward(self, x):
        return x + self.drop(self.fc2(torch.nn.functional.gelu(self.fc1(self.ln(x)))))


def make_blocks(n, p=0.0, d=8, seed=0):
    torch.manual_seed(seed)
    return torch.nn.ModuleList([Block(d, p) for _ in range(n)])


def _layer(**kw):
    return sum(activation_bytes(**kw).values())


def test_the_five_terms_add_up_to_the_six_rows_of_table_2():
    # 任意形状（含 b = 2 和 MT-NLG 的 h = 20480、a = 128），和表 2 按精确的分数比：五项都是整数除以 t，t 是 2 的幂时浮点数也是精确的；
    # t = 3 时每项除以 3 各舍入一次，相对误差给 2e-16（实测最多 7.9e-17）
    worst = 0
    for s, b, h, a in ((2048, 1, 12288, 96), (2048, 2, 20480, 128), (1000, 3, 768, 12), (4096, 1, 4096, 32)):
        for t in (1, 2, 3, 4, 8, 16):
            sbh = Fraction(s * b * h)
            r = lambda sp, sel, fa=False: sum(Fraction(v) for v in activation_bytes(s, b, h, a, t, sp, sel, fa).values())
            q = Fraction(5 * a * s, h)
            for got, want in (
                (r(False, False), sbh * (34 + q) if t == 1 else sbh * (10 + Fraction(24, t) + q / t)),  # 式 1、式 2
                (r(True, False), sbh / t * (34 + q)),  # 式 4
                (r(False, True), sbh * (10 + Fraction(24, t))),  # 张量并行加选择性重算
                (r(True, True), 34 * sbh / t),  # 再加序列并行（式 6 的一层）
            ):
                if t == 3:
                    worst = max(worst, abs(got - want) / want)
                else:
                    assert got == want
            # FlashAttention 去掉的和选择性重算一样，两个都开也只去掉一次
            assert r(False, False, True) == r(False, True) and r(True, True, True) == r(True, True)
    assert 0 < worst < Fraction(2, 10**16)
    # 逐项：五段是 34sbh 和 5as²b；只开张量并行时不除以 t 的是 LayerNorm 的输入 4、两个 mask 2、QKV 和第一个线性层的输入各 2，共 10
    s = 2048
    sbh = s * GPT3['h']
    x = activation_bytes(s, 1, **GPT3)
    assert list(x) == list(FIG_TERMS)
    assert [x['attn'] / sbh, x['mlp'] / sbh, x['ln'] / sbh, x['mask'] / sbh, x['score'] / (GPT3['a'] * s * s)] == [10, 18, 4, 2, 5]
    y = activation_bytes(s, 1, **GPT3, t=8)
    assert [y['attn'] / sbh, y['mlp'] / sbh, y['ln'] / sbh, y['mask'] / sbh, y['score'] * 8 / (GPT3['a'] * s * s)] == [3, 4, 4, 2, 5]
    z = activation_bytes(s, 1, **GPT3, t=8, sp=True)
    assert [z[k] * 8 / sbh for k in ('attn', 'mlp', 'ln', 'mask')] == [10, 18, 4, 2]
    # t = 1 时序列并行开不开一样；整层重算每层 2sbh，不除以 t
    assert activation_bytes(s, 1, **GPT3, sp=True) == x
    assert full_recompute_bytes(s, 1, GPT3['h']) == 2 * sbh == 50331648
    assert full_recompute_bytes(s, 3, GPT3['h']) == 6 * sbh


def test_the_gpt3_numbers_and_the_calc_answer():
    s, L = 2048, 96
    gb = lambda v: round(v / 1e9, 3)
    assert 5 * GPT3['a'] * s / GPT3['h'] == 80
    assert gb(34 * s * GPT3['h']) == 0.856 and gb(activation_bytes(s, 1, **GPT3)['score']) == 2.013
    rows = [_layer(s=s, b=1, **GPT3), _layer(s=s, b=1, **GPT3, t=8), _layer(s=s, b=1, **GPT3, t=8, sp=True), _layer(s=s, b=1, **GPT3, t=8, selective=True), _layer(s=s, b=1, **GPT3, t=8, sp=True, selective=True), full_recompute_bytes(s, 1, GPT3['h'])]
    assert [gb(v) for v in rows] == [2.869, 0.579, 0.359, 0.327, 0.107, 0.05]
    assert [round(L * v / 1e9, 2) for v in rows] == [275.41, 55.57, 34.43, 31.41, 10.27, 4.83]
    # 不开张量并行时选择性重算省下 80/114 = 70.2%（MT-NLG 的 64/98 = 65.3%；t = 8、只开张量并行时是 10/23 = 43.5%）；序列并行加选择性重算是只开张量并行的 1/5.41（论文说「5x」）
    assert round(1 - _layer(s=s, b=1, **GPT3, selective=True) / rows[0], 3) == 0.702
    # t = 8、开了序列并行时也是 70.2%：两项都除以 t
    assert round(1 - rows[4] / rows[2], 3) == 0.702
    assert round(1 - _layer(s=s, b=1, h=20480, a=128, selective=True) / _layer(s=s, b=1, h=20480, a=128), 3) == 0.653
    assert rows[1] / rows[4] == 23 / 4.25 and round(rows[1] / rows[4], 2) == 5.41
    # 只开张量并行、t = 8 时 10sbh 不除以 t，选择性重算省下 (80/8)/(10 + 104/8) = 10/23 = 43.5%（本页算的）
    assert rows[3] / rows[1] == 13 / 23 and round(100 * (1 - rows[3] / rows[1]), 1) == 43.5
    # 计算题：表 3 的切法 t = 8、p = 8、交错 m = 3，第一级流水线存 L(1 + (p − 1)/(pm)) = 124 层的激活
    layers = Fraction(L) * (1 + Fraction(8 - 1, 8 * 3))
    assert layers == 124
    assert [figure_fmt(124 * v) for v in rows] == ['356\u00a0GB', '71.8\u00a0GB', '44.5\u00a0GB', '40.6\u00a0GB', '13.3\u00a0GB', '6.24\u00a0GB']
    # 放得下吗：175B 个参数每个 16 字节、切成 t × p = 64 份是每张卡 43.75 GB，加上第一级的激活，只有两个都开时在 80 GB 以内（约 57 GB）
    state = 175e9 * 16 / 64
    assert state == 43.75e9
    assert [round((124 * v + state) / 1e9, 2) for v in rows[1:5]] == [115.52, 88.22, 84.32, 57.01]
    # 对比题：s = 32768、t = 1 时什么都不开的一层里分数和 softmax 占 97.4%
    assert round(activation_bytes(32768, 1, **GPT3)['score'] / _layer(s=32768, b=1, **GPT3), 3) == 0.974
    # 整层重算多做一遍前向：HFU/MFU = 1 + (1/3)(1 + s/6h)/(1 + s/6h + v/12hL)，175B 是 1.332（本页推的）；论文的方法是 1 + s/6h = 1.028
    h, v = GPT3['h'], 51200
    ratio = 1 + Fraction(1, 3) * (1 + Fraction(s, 6 * h)) / (1 + Fraction(s, 6 * h) + Fraction(v, 12 * h * L))
    assert round(float(ratio), 3) == 1.332 and round(1 + s / (6 * h), 3) == 1.028
    # 附录 A 的文字：选择性重算每层多 4Bs²h 次运算，比一层的模型 FLOPs 72Bsh²(1 + s/6h + v/12hL) 只有约 0.9%（本页核对的，0.898%）
    extra = Fraction(4 * s * s * h) / (72 * s * h * h * (1 + Fraction(s, 6 * h) + Fraction(v, 12 * h * L)))
    assert round(float(100 * extra), 1) == 0.9 and round(float(100 * extra), 3) == 0.898
    # 表 5：整层重算和本文方法的迭代时间之比减 1 就是吞吐的提升；MFU × (1 + s/6h)（h 是表 3 里各自的隐藏维度）约是 HFU，差不到 0.15（实测最多 0.11，22B 的 43.81 对 43.7）
    for hh, full, ours, gain, mfu, hfu in ((6144, 1.42, 1.10, 29.0, 41.5, 43.7), (12288, 18.13, 13.75, 31.8, 51.4, 52.8), (20480, 49.05, 37.83, 29.7, 56.0, 57.0), (25600, 94.42, 71.49, 32.1, 56.3, 57.0)):
        # 两个时间各只有三四位有效数字，算出的提升和表里的差不到 0.1 个百分点（实测最多 0.09，22B 的 29.09 对 29.0）
        assert abs(100 * (full / ours - 1) - gain) < 0.1
        assert abs(mfu * (1 + s / (6 * hh)) - hfu) < 0.15
    # 1604.06174：96 层分 10 段，存 19.6 层的激活；16 层分 4 段是 8 = 2√16
    assert best_segments(96) == 10 and chen_cost(96, 10) == Fraction(98, 5)
    assert best_segments(16) == 4 and chen_cost(16, 4) == 8


def test_checkpointed_saves_only_the_segment_inputs():
    blocks = make_blocks(6)
    x = torch.randn(3, 8, dtype=torch.float64)
    seen = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: seen.append(t) or t, lambda t: t):
        y = checkpointed(blocks, x, 3)
    # 外面的 hook 只看到三段的输入（各 3 × 8）；段里要存的张量交给 checkpoint 自己的 hook，前向时一个都不存
    assert len(seen) == 3 and all(t.shape == (3, 8) for t in seen) and torch.equal(seen[0], x)
    assert torch.equal(seen[1], _run(blocks[:2], x)) and torch.equal(seen[2], _run(blocks[:4], x))
    plain, one = [], []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: plain.append(t) or t, lambda t: t):
        z = _run(blocks, x)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: one.append(t) or t, lambda t: t):
        blocks[0](x)
    # 不重算时每个块存的一样多（LayerNorm、两个线性层、GeLU 的输入和统计量，还有权重），比一段的输入多得多
    assert len(plain) == 6 * len(one) and len(one) > 5
    assert torch.equal(y, z)


def test_a_checkpointed_block_runs_its_forward_twice():
    blocks = make_blocks(6)
    pre, post = [0] * 6, [0] * 6
    hooks = []
    for i, blk in enumerate(blocks):
        hooks.append(blk.register_forward_pre_hook(lambda m, a, i=i: pre.__setitem__(i, pre[i] + 1)))
        hooks.append(blk.register_forward_hook(lambda m, a, o, i=i: post.__setitem__(i, post[i] + 1)))
    x = torch.randn(3, 8, dtype=torch.float64)
    y = checkpointed(blocks, x, 2)
    assert pre == [1] * 6 and post == [1] * 6
    y.sum().backward()
    # 反向时每一段的前向重跑一遍：每个块的 forward 都进了两次
    assert pre == [2] * 6
    # early_stop 默认是 True：重算到这一段要存的最后一个张量就停，段里最后一块的 forward 没走完，它的 forward hook 不触发
    assert inspect.signature(checkpoint).parameters['early_stop'].default is True
    assert post == [2, 2, 1, 2, 2, 1]
    pre[:], post[:] = [0] * 6, [0] * 6
    checkpoint(_run, list(blocks[:3]), x, use_reentrant=False, early_stop=False).sum().backward()
    assert pre[:3] == [2, 2, 2] and post[:3] == [2, 2, 2]
    pre[:], post[:] = [0] * 6, [0] * 6
    _run(blocks, x).sum().backward()
    assert pre == [1] * 6 and post == [1] * 6
    # torch 的 checkpoint_sequential：每段 n // segments 个块，余下的都在最后一段，最后一段不重算
    pre[:] = [0] * 6
    w = checkpoint_sequential(list(blocks), 4, x, use_reentrant=False)
    w.sum().backward()
    assert pre == [2, 2, 2, 1, 1, 1] and torch.equal(w, y)
    for hk in hooks:
        hk.remove()


@pytest.mark.parametrize('segments', [1, 2, 4, 6])
@pytest.mark.parametrize('p', [0.0, 0.3])
def test_training_for_several_steps_matches_the_plain_run_exactly(segments, p):
    plain = make_blocks(6, p=p)
    ckpt = copy.deepcopy(plain)
    opt_a = torch.optim.Adam(plain.parameters(), lr=1e-2)
    opt_b = torch.optim.Adam(ckpt.parameters(), lr=1e-2)
    data = torch.Generator().manual_seed(1)
    for step in range(5):
        x = torch.randn(4, 3, 8, dtype=torch.float64, generator=data)
        out = []
        for model, opt, run in ((plain, opt_a, lambda m: _run(m, x)), (ckpt, opt_b, lambda m: checkpointed(m, x, segments))):
            torch.manual_seed(100 + step)  # 两次前向的 dropout 从同一个随机数状态开始
            opt.zero_grad()
            loss = (run(model) ** 2).mean()
            loss.backward()
            out.append((loss.detach(), torch.get_rng_state()))
            opt.step()
        # float64 的 CPU 上重算出来的每个张量和第一次一样，所以 loss、梯度、走完一步的参数都完全相等（rtol = atol = 0，实测差 0）
        assert torch.equal(out[0][0], out[1][0])
        # 重算不动全局的随机数状态：反向以后两边的状态一样
        assert torch.equal(out[0][1], out[1][1])
        for a, b in zip(plain.parameters(), ckpt.parameters()):
            assert torch.equal(a.grad, b.grad) and torch.equal(a, b)
    if p:
        # dropout 真的在起作用：训练模式和 eval 模式的输出不一样
        z = torch.randn(3, 8, dtype=torch.float64)
        assert not torch.equal(_run(plain, z), _run(plain.eval(), z))


def test_dropout_needs_the_rng_state_and_it_is_preserved_by_default():
    p = inspect.signature(checkpoint).parameters
    if 'preserve_rng_state' in p:  # torch 2.15.0：写在签名里
        assert p['preserve_rng_state'].default is True
    else:  # torch 2.12.0：从 **kwargs 里取，默认 True
        assert 'kwargs.pop("preserve_rng_state", True)' in inspect.getsource(checkpoint)
    grads = []
    for run in (
        lambda m, x: _run(m, x),
        lambda m, x: checkpointed(m, x, 2),
        lambda m, x: checkpoint(_run, list(m), x, use_reentrant=False, preserve_rng_state=False),
    ):
        blocks = make_blocks(4, p=0.5)
        x = torch.randn(3, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
        torch.manual_seed(7)
        run(blocks, x).sum().backward()
        grads.append([q.grad for q in blocks.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(grads[0], grads[1]))
    # 不恢复随机数状态时，重算用的是反向时的状态，dropout 的 mask 换了一套，梯度就错了（不报错：默认只核对重算出的张量的形状、类型和设备）
    assert inspect.signature(checkpoint).parameters['determinism_check'].default == 'default'
    assert not all(torch.equal(a, b) for a, b in zip(grads[0], grads[2]))


def test_use_reentrant_has_to_be_written_out():
    assert inspect.signature(checkpoint).parameters['use_reentrant'].default is None
    lin = torch.nn.Linear(3, 2, dtype=torch.float64)
    x = torch.arange(6, dtype=torch.float64).reshape(2, 3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        y = checkpoint(lin, x)
    msgs = [str(w.message) for w in caught]
    assert any(m.startswith('torch.utils.checkpoint: the use_reentrant parameter should be passed explicitly.') for m in msgs)
    # 不写时按 use_reentrant=True 跑：输入都不要梯度时输出也不要（torch 警告「Gradients will be None」），lin 的参数拿不到梯度
    assert 'None of the inputs have requires_grad=True. Gradients will be None' in msgs
    assert not y.requires_grad
    y = checkpoint(lin, x, use_reentrant=False)
    assert y.requires_grad
    y.sum().backward()
    assert lin.weight.grad.tolist() == [[3.0, 5.0, 7.0], [3.0, 5.0, 7.0]]
    # checkpointed 的输入不要梯度时，块里参数的梯度照样和不重算时一样
    blocks = make_blocks(3)
    checkpointed(blocks, x[:, :2].repeat(1, 4), 3).sum().backward()
    g = [q.grad.clone() for q in blocks.parameters()]
    blocks.zero_grad()
    _run(blocks, x[:, :2].repeat(1, 4)).sum().backward()
    assert all(torch.equal(a, q.grad) for a, q in zip(g, blocks.parameters()))


def test_save_on_cpu_is_there_and_does_not_change_the_gradients():
    # 激活 offload：前向存的张量放到 CPU 内存，反向时再拷回来；pin_memory 默认 False（在 CPU 上跑，只核对结果不变）
    assert inspect.signature(torch.autograd.graph.save_on_cpu.__init__).parameters['pin_memory'].default is False
    blocks = make_blocks(3)
    x = torch.randn(3, 8, dtype=torch.float64)
    _run(blocks, x).sum().backward()
    g = [q.grad.clone() for q in blocks.parameters()]
    blocks.zero_grad()
    with torch.autograd.graph.save_on_cpu():
        y = _run(blocks, x)
    y.sum().backward()
    assert all(torch.equal(a, q.grad) for a, q in zip(g, blocks.parameters()))


def test_segment_sizes_and_the_square_root_rule():
    assert segment_sizes(10, 3) == [4, 3, 3] and segment_sizes(6, 6) == [1] * 6 and segment_sizes(7, 1) == [7] and segment_sizes(96, 10) == [10] * 6 + [9] * 4
    for n in range(1, 40):
        for k in range(1, n + 1):
            sz = segment_sizes(n, k)
            assert sum(sz) == n and len(sz) == k and max(sz) - min(sz) <= 1 and sz == sorted(sz, reverse=True)
    for n in range(1, 401):
        costs = [chen_cost(n, k) for k in range(1, n + 1)]
        best = min(costs)
        k = best_segments(n)
        # 枚举所有 k：best_segments 是 n/k + k 最小处里最小的 k，就是 √n 四舍五入（√n 从不正好是半整数）
        assert chen_cost(n, k) == best and costs.index(best) + 1 == k
        assert k == math.floor(math.sqrt(n) + 0.5)
        assert chen_cost(n, k) >= 2 * math.sqrt(n) - 1e-12
    # 取整的方向：n = 7 时 √7 ≈ 2.65，往下取整的 2 是 5.5，3 是 16/3；n = 11 时 √11 ≈ 3.32，往上取整的 4 是 6.75，3 是 20/3
    assert best_segments(7) == 3 and chen_cost(7, 2) == Fraction(11, 2) and chen_cost(7, 3) == Fraction(16, 3)
    assert best_segments(11) == 3 and chen_cost(11, 4) == Fraction(27, 4) and chen_cost(11, 3) == Fraction(20, 3)
    # k(k + 1) = n 时 k 和 k + 1 一样好，取少的那个
    assert best_segments(12) == 3 and chen_cost(12, 3) == chen_cost(12, 4) == 7
    assert best_segments(1) == 1 and best_segments(2) == 1 and best_segments(3) == 2


def test_guards_on_both_sides():
    for bad in BAD_INTS:
        for name, kw in (('the sequence length', 's'), ('the micro-batch size', 'b'), ('the hidden size', 'h'), ('the number of heads', 'a'), ('the tensor-parallel degree', 't')):
            args = dict(s=2048, b=1, h=12288, a=96, t=8)
            args[kw] = bad
            with pytest.raises(ValueError, match=rf'^{name} must be a positive integer, got {re.escape(_js(bad))}$'):
                activation_bytes(**args)
        with pytest.raises(ValueError, match=rf'^the number of blocks must be a positive integer, got {re.escape(_js(bad))}$'):
            best_segments(bad)
        with pytest.raises(ValueError, match=rf'^the number of blocks must be a positive integer, got {re.escape(_js(bad))}$'):
            segment_sizes(bad, 1)
        for name, i in (('the sequence length', 0), ('the micro-batch size', 1), ('the hidden size', 2)):
            args = [2048, 1, 12288]
            args[i] = bad
            with pytest.raises(ValueError, match=rf'^{name} must be a positive integer, got {re.escape(_js(bad))}$'):
                full_recompute_bytes(*args)
    for bad in (1, 0, None, 'yes', np.True_):
        for i in range(3):
            sw = [False, False, False]
            sw[i] = bad
            with pytest.raises(ValueError, match=rf'^the switches sp, selective, flash must be True or False, got {re.escape(", ".join(repr(v) for v in sw))}$'):
                activation_bytes(2048, 1, 12288, 96, 8, *sw)
    for bad in (0, 7, 1.5, True, float('nan')):
        with pytest.raises(ValueError, match=rf'^segments must be an integer in \[1, 6\], got {re.escape(_js(bad))}$'):
            segment_sizes(6, bad)
        with pytest.raises(ValueError, match=rf'^segments must be an integer in \[1, 6\], got {re.escape(_js(bad))}$'):
            checkpointed(make_blocks(6), torch.zeros(1, 8, dtype=torch.float64), bad)
        with pytest.raises(ValueError, match=rf'^segments must be an integer in \[1, 6\], got {re.escape(_js(bad))}$'):
            chen_cost(6, bad)
    with pytest.raises(ValueError, match=r'^the number of blocks must be a positive integer, got 0$'):
        checkpointed([], torch.zeros(1, 8), 1)
    # 正好在边上的都收
    assert segment_sizes(1, 1) == [1] and activation_bytes(1, 1, 1, 1)['score'] == 5 and full_recompute_bytes(1, 1, 1) == 2


def test_the_inputs_are_not_changed():
    blocks = make_blocks(4, p=0.3)
    before = [q.detach().clone() for q in blocks.parameters()]
    ids = [id(m) for m in blocks]
    x = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    x0 = x.detach().clone()
    torch.manual_seed(0)
    checkpointed(blocks, x, 2).sum().backward()
    assert torch.equal(x.detach(), x0) and x.grad is not None
    assert [id(m) for m in blocks] == ids and len(blocks) == 4
    assert all(torch.equal(a, q.detach()) for a, q in zip(before, blocks.parameters()))


# tests/unit/act-memory.test.tsx 的 TABLE：每档序列长度一行，「t、序列并行（s）、不存分数和 softmax（r），后面是五项/每层/比例/96 层」，不断行的空格写成普通空格
TABLE = [
  '1:503 MB/126 MB/226 MB/50.3 MB/25.2 MB/931 MB/100%/89.4 GB 1r:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/45.9%/41.1 GB 1s:503 MB/126 MB/226 MB/50.3 MB/25.2 MB/931 MB/100%/89.4 GB 1sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/45.9%/41.1 GB 2:252 MB/75.5 MB/126 MB/50.3 MB/25.2 MB/528 MB/56.8%/50.7 GB 2r:0/75.5 MB/126 MB/50.3 MB/25.2 MB/277 MB/29.7%/26.6 GB 2s:252 MB/62.9 MB/113 MB/25.2 MB/12.6 MB/466 MB/50.0%/44.7 GB 2sr:0/62.9 MB/113 MB/25.2 MB/12.6 MB/214 MB/23.0%/20.5 GB 4:126 MB/50.3 MB/75.5 MB/50.3 MB/25.2 MB/327 MB/35.1%/31.4 GB 4r:0/50.3 MB/75.5 MB/50.3 MB/25.2 MB/201 MB/21.6%/19.3 GB 4s:126 MB/31.5 MB/56.6 MB/12.6 MB/6.29 MB/233 MB/25.0%/22.3 GB 4sr:0/31.5 MB/56.6 MB/12.6 MB/6.29 MB/107 MB/11.5%/10.3 GB 8:62.9 MB/37.7 MB/50.3 MB/50.3 MB/25.2 MB/226 MB/24.3%/21.7 GB 8r:0/37.7 MB/50.3 MB/50.3 MB/25.2 MB/164 MB/17.6%/15.7 GB 8s:62.9 MB/15.7 MB/28.3 MB/6.29 MB/3.15 MB/116 MB/12.5%/11.2 GB 8sr:0/15.7 MB/28.3 MB/6.29 MB/3.15 MB/53.5 MB/5.74%/5.13 GB',
  '1:2.01 GB/252 MB/453 MB/101 MB/50.3 MB/2.87 GB/100%/275 GB 1r:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/29.8%/82.1 GB 1s:2.01 GB/252 MB/453 MB/101 MB/50.3 MB/2.87 GB/100%/275 GB 1sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/29.8%/82.1 GB 2:1.01 GB/151 MB/252 MB/101 MB/50.3 MB/1.56 GB/54.4%/150 GB 2r:0/151 MB/252 MB/101 MB/50.3 MB/554 MB/19.3%/53.2 GB 2s:1.01 GB/126 MB/226 MB/50.3 MB/25.2 MB/1.43 GB/50.0%/138 GB 2sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/14.9%/41.1 GB 4:503 MB/101 MB/151 MB/101 MB/50.3 MB/906 MB/31.6%/87.0 GB 4r:0/101 MB/151 MB/101 MB/50.3 MB/403 MB/14.0%/38.7 GB 4s:503 MB/62.9 MB/113 MB/25.2 MB/12.6 MB/717 MB/25.0%/68.9 GB 4sr:0/62.9 MB/113 MB/25.2 MB/12.6 MB/214 MB/7.46%/20.5 GB 8:252 MB/75.5 MB/101 MB/101 MB/50.3 MB/579 MB/20.2%/55.6 GB 8r:0/75.5 MB/101 MB/101 MB/50.3 MB/327 MB/11.4%/31.4 GB 8s:252 MB/31.5 MB/56.6 MB/12.6 MB/6.29 MB/359 MB/12.5%/34.4 GB 8sr:0/31.5 MB/56.6 MB/12.6 MB/6.29 MB/107 MB/3.73%/10.3 GB',
  '1:8.05 GB/503 MB/906 MB/201 MB/101 MB/9.76 GB/100%/937 GB 1r:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/17.5%/164 GB 1s:8.05 GB/503 MB/906 MB/201 MB/101 MB/9.76 GB/100%/937 GB 1sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/17.5%/164 GB 2:4.03 GB/302 MB/503 MB/201 MB/101 MB/5.13 GB/52.6%/493 GB 2r:0/302 MB/503 MB/201 MB/101 MB/1.11 GB/11.3%/106 GB 2s:4.03 GB/252 MB/453 MB/101 MB/50.3 MB/4.88 GB/50.0%/469 GB 2sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/8.76%/82.1 GB 4:2.01 GB/201 MB/302 MB/201 MB/101 MB/2.82 GB/28.9%/271 GB 4r:0/201 MB/302 MB/201 MB/101 MB/805 MB/8.25%/77.3 GB 4s:2.01 GB/126 MB/226 MB/50.3 MB/25.2 MB/2.44 GB/25.0%/234 GB 4sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/4.38%/41.1 GB 8:1.01 GB/151 MB/201 MB/201 MB/101 MB/1.66 GB/17.0%/159 GB 8r:0/151 MB/201 MB/201 MB/101 MB/654 MB/6.70%/62.8 GB 8s:1.01 GB/62.9 MB/113 MB/25.2 MB/12.6 MB/1.22 GB/12.5%/117 GB 8sr:0/62.9 MB/113 MB/25.2 MB/12.6 MB/214 MB/2.19%/20.5 GB',
  '1:32.2 GB/1.01 GB/1.81 GB/403 MB/201 MB/35.6 GB/100%/3.42 TB 1r:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/9.60%/329 GB 1s:32.2 GB/1.01 GB/1.81 GB/403 MB/201 MB/35.6 GB/100%/3.42 TB 1sr:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/9.60%/329 GB 2:16.1 GB/604 MB/1.01 GB/403 MB/201 MB/18.3 GB/51.4%/1.76 TB 2r:0/604 MB/1.01 GB/403 MB/201 MB/2.21 GB/6.21%/213 GB 2s:16.1 GB/503 MB/906 MB/201 MB/101 MB/17.8 GB/50.0%/1.71 TB 2sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/4.80%/164 GB 4:8.05 GB/403 MB/604 MB/403 MB/201 MB/9.66 GB/27.1%/928 GB 4r:0/403 MB/604 MB/403 MB/201 MB/1.61 GB/4.52%/155 GB 4s:8.05 GB/252 MB/453 MB/101 MB/50.3 MB/8.91 GB/25.0%/855 GB 4sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/2.40%/82.1 GB 8:4.03 GB/302 MB/403 MB/403 MB/201 MB/5.34 GB/15.0%/512 GB 8r:0/302 MB/403 MB/403 MB/201 MB/1.31 GB/3.67%/126 GB 8s:4.03 GB/126 MB/226 MB/50.3 MB/25.2 MB/4.45 GB/12.5%/428 GB 8sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/1.20%/41.1 GB',
  '1:129 GB/2.01 GB/3.62 GB/805 MB/403 MB/136 GB/100%/13.0 TB 1r:0/2.01 GB/3.62 GB/805 MB/403 MB/6.85 GB/5.04%/657 GB 1s:129 GB/2.01 GB/3.62 GB/805 MB/403 MB/136 GB/100%/13.0 TB 1sr:0/2.01 GB/3.62 GB/805 MB/403 MB/6.85 GB/5.04%/657 GB 2:64.4 GB/1.21 GB/2.01 GB/805 MB/403 MB/68.9 GB/50.7%/6.61 TB 2r:0/1.21 GB/2.01 GB/805 MB/403 MB/4.43 GB/3.26%/425 GB 2s:64.4 GB/1.01 GB/1.81 GB/403 MB/201 MB/67.8 GB/50.0%/6.51 TB 2sr:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/2.52%/329 GB 4:32.2 GB/805 MB/1.21 GB/805 MB/403 MB/35.4 GB/26.1%/3.40 TB 4r:0/805 MB/1.21 GB/805 MB/403 MB/3.22 GB/2.37%/309 GB 4s:32.2 GB/503 MB/906 MB/201 MB/101 MB/33.9 GB/25.0%/3.26 TB 4sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/1.26%/164 GB 8:16.1 GB/604 MB/805 MB/805 MB/403 MB/18.7 GB/13.8%/1.80 TB 8r:0/604 MB/805 MB/805 MB/403 MB/2.62 GB/1.93%/251 GB 8s:16.1 GB/252 MB/453 MB/101 MB/50.3 MB/17.0 GB/12.5%/1.63 TB 8sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/0.631%/82.1 GB',
  '1:515 GB/4.03 GB/7.25 GB/1.61 GB/805 MB/529 GB/100%/50.8 TB 1r:0/4.03 GB/7.25 GB/1.61 GB/805 MB/13.7 GB/2.59%/1.31 TB 1s:515 GB/4.03 GB/7.25 GB/1.61 GB/805 MB/529 GB/100%/50.8 TB 1sr:0/4.03 GB/7.25 GB/1.61 GB/805 MB/13.7 GB/2.59%/1.31 TB 2:258 GB/2.42 GB/4.03 GB/1.61 GB/805 MB/267 GB/50.4%/25.6 TB 2r:0/2.42 GB/4.03 GB/1.61 GB/805 MB/8.86 GB/1.67%/850 GB 2s:258 GB/2.01 GB/3.62 GB/805 MB/403 MB/265 GB/50.0%/25.4 TB 2sr:0/2.01 GB/3.62 GB/805 MB/403 MB/6.85 GB/1.29%/657 GB 4:129 GB/1.61 GB/2.42 GB/1.61 GB/805 MB/135 GB/25.6%/13.0 TB 4r:0/1.61 GB/2.42 GB/1.61 GB/805 MB/6.44 GB/1.22%/618 GB 4s:129 GB/1.01 GB/1.81 GB/403 MB/201 MB/132 GB/25.0%/12.7 TB 4sr:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/0.647%/329 GB 8:64.4 GB/1.21 GB/1.61 GB/1.61 GB/805 MB/69.7 GB/13.2%/6.69 TB 8r:0/1.21 GB/1.61 GB/1.61 GB/805 MB/5.23 GB/0.989%/503 GB 8s:64.4 GB/503 MB/906 MB/201 MB/101 MB/66.1 GB/12.5%/6.35 TB 8sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/0.323%/164 GB',
]


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        return f.read()


def test_figure_settings_and_table_match_the_typescript():
    ts = _read('src/lib/act-memory.ts')
    nums = lambda name: tuple(int(x) for x in re.search(rf'export const {name}: readonly number\[\] = \[([^\]]*)\]', ts).group(1).split(','))
    assert nums('AM_SEQS') == FIG_SEQS and nums('AM_TPS') == FIG_TPS
    m = re.search(r'export const AM_SHAPE = \{ h: (\d+), a: (\d+), L: (\d+), b: (\d+) \} as const;', ts)
    assert dict(zip('haLb', map(int, m.groups()))) == FIG_SHAPE
    assert re.search(r"export const AM_TERMS: readonly AmTerm\[\] = \[([^\]]*)\];", ts).group(1) == ', '.join(f"'{k}'" for k in FIG_TERMS)
    unit = _read('tests/unit/act-memory.test.tsx')
    block = re.search(r'const TABLE = \[\n(.*?)\n\];', unit, re.S).group(1)
    assert re.findall(r"'([^']*)'", block) == TABLE
    # 守卫的错误信息：Python 的每一条都原样出现在 TypeScript 里
    for msg in (
        'the sequence length must be a positive integer, got ',
        'the tensor-parallel degree must be a positive integer, got ',
        'the switches sp, sel, fa must be true or false, got ',
        'bytes are 0 or in [1e6, 999.5e12), got ',
        'a ratio in [1e-8, 1], got ',
        'the sequence switch is an integer in [0, 5], got ',
        'the TP switch is an integer in [0, 3], got ',
        'the switches are 0 or 1, got ',
    ):
        assert msg in ts


def test_figure_twins_match_the_typescript_readouts_with_the_same_guards():
    for si, row in enumerate(TABLE):
        items = []
        for ti, t in enumerate(FIG_TPS):
            for sp in (0, 1):
                for rm in (0, 1):
                    r = figure_readouts(si, ti, sp, rm, 0)
                    items.append(f"{t}{'s' if sp else ''}{'r' if rm else ''}:" + '/'.join(r[k] for k in ('score', 'attn', 'mlp', 'ln', 'mask', 'layer', 'ratio', 'model')).replace('\u00a0', ' '))
        assert ' '.join(items) == row
    assert figure_readouts(1, 3, 0, 0, 0) == {
        's': '2048', 't': '8', 'score': '252\u00a0MB', 'attn': '75.5\u00a0MB', 'mlp': '101\u00a0MB', 'ln': '101\u00a0MB', 'mask': '50.3\u00a0MB',
        'score0': '2.01\u00a0GB', 'attn0': '252\u00a0MB', 'mlp0': '453\u00a0MB', 'ln0': '101\u00a0MB', 'mask0': '50.3\u00a0MB',
        'layer': '579\u00a0MB', 'layer0': '2.87\u00a0GB', 'ratio': '20.2%', 'model': '55.6\u00a0GB', 'model0': '275\u00a0GB',
    }
    assert [figure_readouts(1, 3, 1, 1, 0)[k] for k in ('layer', 'ratio', 'model')] == ['107\u00a0MB', '3.73%', '10.3\u00a0GB']
    assert [figure_readouts(5, 0, 0, 0, 1)[k] for k in ('score0', 'layer', 'layer0', 'ratio', 'model', 'model0')] == ['515\u00a0GB', '13.7\u00a0GB', '529\u00a0GB', '2.59%', '1.31\u00a0TB', '50.8\u00a0TB']
    # 「什么都不开」的七个读数只随 s 变：每种设定（三个开关的八种组合）都和 t = 1、三个开关都关时的当前读数一样
    for si in range(6):
        b = figure_readouts(si, 0, 0, 0, 0)
        for ti in range(4):
            for m in range(8):
                q = figure_readouts(si, ti, m & 1, (m >> 1) & 1, m >> 2)
                assert (q['s'], q['t']) == (_js(FIG_SEQS[si]), _js(FIG_TPS[ti]))
                assert [q[f'{k}0'] for k in FIG_TERMS] + [q['layer0'], q['model0']] == [b[k] for k in FIG_TERMS] + [b['layer'], b['model']]
    # 孪生和解法一致；选择性重算、FlashAttention、两个都开时读数一样
    for s in FIG_SEQS:
        for t in FIG_TPS:
            for sp in (False, True):
                for sel in (False, True):
                    assert figure_terms(s, t, sp, sel, False) == activation_bytes(s, 1, 12288, 96, t, sp, sel)
                    assert figure_layer(s, t, sp, sel, False) == sum(activation_bytes(s, 1, 12288, 96, t, sp, sel).values())
    for si in range(6):
        for ti in range(4):
            for sp in (0, 1):
                assert figure_readouts(si, ti, sp, 0, 1) == figure_readouts(si, ti, sp, 1, 1) == figure_readouts(si, ti, sp, 1, 0)
    # 三位有效数字和 toPrecision(3) 一样：末尾的 0 留着，进位到 1000 时换下一个单位，TB 到 999.5 为止
    assert [figure_fmt(x) for x in (0, 1e6, 999.4e6, 999.6e6, 1e9, 2.868903936e9, 999.6e9, 50792283242496, 999.4e12)] == ['0', '1.00\u00a0MB', '999\u00a0MB', '1.00\u00a0GB', '1.00\u00a0GB', '2.87\u00a0GB', '1.00\u00a0TB', '50.8\u00a0TB', '999\u00a0TB']
    assert [figure_pct(x) for x in (1, 0.5, 0.2016, 0.00323, 0.0574, 1e-8)] == ['100%', '50.0%', '20.2%', '0.323%', '5.74%', '0.00000100%']
    # 正好在中点时取大的（ECMAScript 的 toPrecision；1.125 是精确的二进制小数），不是取偶数
    assert figure_fmt(1.125e6) == '1.13\u00a0MB'
    for bad in (0, -1, 1.5, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the sequence length must be a positive integer, got {re.escape(_js(bad))}$'):
            figure_terms(bad, 1, False, False, False)
        with pytest.raises(ValueError, match=rf'^the tensor-parallel degree must be a positive integer, got {re.escape(_js(bad))}$'):
            figure_terms(2048, bad, False, False, False)
        with pytest.raises(ValueError, match=rf'^the sequence length must be a positive integer, got {re.escape(_js(bad))}$'):
            figure_layer(bad, 1, False, False, False)
    assert _js(True) == 'true' and _js('yes') == 'yes' and _js(1.0) == '1' and _js(float('nan')) == 'NaN' and _js(None) == 'None'
    # 数照 ECMAScript 的 Number::toString 打印：守卫的信息两边逐字一样（上面的 match 用 _js 自己拼期望，这里给字面的值）
    assert [_js(v) for v in (-1, 1.5, -0.5, 1.0001, 999999, 999.5e12, 1e15, 1e21, 1e-7, -2.5e-7, 0.001, float('-inf'))] == ['-1', '1.5', '-0.5', '1.0001', '999999', '999500000000000', '1000000000000000', '1e+21', '1e-7', '-2.5e-7', '0.001', '-Infinity']
    for sw, msg in (((1, False, False), '1, false, false'), ((False, 0, False), 'false, 0, false'), ((False, False, 'yes'), 'false, false, yes')):
        with pytest.raises(ValueError, match=rf'^the switches sp, sel, fa must be true or false, got {re.escape(msg)}$'):
            figure_terms(2048, 8, *sw)
    for bad in (999999, 999.5e12, 1e15, -1, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^bytes are 0 or in \[1e6, 999.5e12\), got {re.escape(_js(bad))}$'):
            figure_fmt(bad)
    for bad in (0, 9e-9, 1.0001, -0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^a ratio in \[1e-8, 1\], got {re.escape(_js(bad))}$'):
            figure_pct(bad)
    for bad in (-1, 6, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the sequence switch is an integer in \[0, 5\], got {re.escape(_js(bad))}$'):
            figure_readouts(bad, 3, 0, 0, 0)
    for bad in (-1, 4, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the TP switch is an integer in \[0, 3\], got {re.escape(_js(bad))}$'):
            figure_readouts(1, bad, 0, 0, 0)
    for bad in (2, -1, 0.5, float('nan'), True, np.True_):
        for i in range(3):
            sw = [0, 0, 0]
            sw[i] = bad
            with pytest.raises(ValueError, match=rf'^the switches are 0 or 1, got {re.escape(", ".join(_js(v) for v in sw))}$'):
                figure_readouts(1, 3, *sw)
    # 三位有效数字的读数离进位的中点在末位的 0.002 以外（最近的是 s = 2048、t = 2、只开选择性重算时 96 层的 53150220288 字节，差 0.0022）
    worst = (1, None)
    for s in FIG_SEQS:
        for t in FIG_TPS:
            for sp in (False, True):
                for sel in (False, True):
                    x = figure_terms(s, t, sp, sel, False)
                    layer = figure_layer(s, t, sp, sel, False)
                    vals = [x[k] for k in FIG_TERMS] + [layer, 96 * layer, Fraction(100) * Fraction(layer) / Fraction(figure_layer(s, 1, False, False, False))]
                    for v in vals:
                        if v == 0:
                            continue
                        f = Fraction(v)
                        e = math.floor(math.log10(f))
                        r = f / Fraction(10) ** (e - 2)
                        d = abs(r - math.floor(r) - Fraction(1, 2))
                        if d < worst[0]:
                            worst = (d, (s, t, sp, sel, v))
    assert worst[0] > Fraction(2, 1000) and round(float(worst[0]), 4) == 0.0022 and worst[1] == (2048, 2, False, True, 53150220288.0)
