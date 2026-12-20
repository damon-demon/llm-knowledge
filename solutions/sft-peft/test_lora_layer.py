import itertools
import math
import re

import pytest
import torch
import torch.nn as nn

from lora_layer import (
    BYTES_FROZEN,
    BYTES_TRAIN,
    LLAMA3_8B,
    MODULES,
    ON_INIT,
    RANKS,
    LoRALinear,
    figure_readouts,
    flops_ratio,
    linear_params,
    lora_params,
    matmul_params,
    memory,
    shapes,
    total_params,
    trainable,
)
from params_flops import count_params

F64 = torch.float64
TOTAL = 8_030_261_248
D_IN, D_OUT, R, ALPHA = 12, 20, 4, 16  # 不是方阵，α/r = 4（α、r/α 都对不上）


def make(seed=0, bias=True):
    torch.manual_seed(seed)
    return LoRALinear(nn.Linear(D_IN, D_OUT, bias=bias, dtype=F64), R, ALPHA)


def inputs(seed=1, n=5):
    return torch.randn(n, D_IN, dtype=F64, generator=torch.Generator().manual_seed(seed))


def randomize_b(m, seed=2):
    """训练过的 B 不是 0：换成随机的，让 BA 不是 0"""
    with torch.no_grad():
        m.B.copy_(torch.randn(m.B.shape, dtype=F64, generator=torch.Generator().manual_seed(seed)))


def test_shapes_scaling_and_only_a_and_b_train():
    m = make()
    assert m.A.shape == (R, D_IN) and m.B.shape == (D_OUT, R)
    assert m.base.weight.shape == (D_OUT, D_IN)  # nn.Linear 把 weight 存成 out × in
    assert m.scaling == ALPHA / R == 4
    assert [n for n, p in m.named_parameters() if p.requires_grad] == ['A', 'B']
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == lora_params(D_IN, D_OUT, R) == R * (D_IN + D_OUT)
    for bad in (0, -1, 1.5, True):
        msg = re.escape(f'rank r = {bad} must be a positive integer')
        with pytest.raises(ValueError, match=msg):
            LoRALinear(nn.Linear(D_IN, D_OUT, dtype=F64), bad, ALPHA)
        with pytest.raises(ValueError, match=msg):
            lora_params(D_IN, D_OUT, bad)


def test_init_b_is_zero_and_a_is_kaiming_uniform_so_the_layer_starts_as_the_base():
    m = make()
    assert torch.count_nonzero(m.B) == 0
    # Kaiming 均匀（a = √5）在 (r, d_in) 上是 U(−1/√d_in, 1/√d_in)，和 nn.Linear 的 weight 一样
    assert torch.count_nonzero(m.A) == m.A.numel()
    assert m.A.abs().max() <= 1 / math.sqrt(D_IN)
    x = inputs()
    # BA = 0：加上的是精确的 0，输出和原来的层逐位相同
    assert torch.equal(m(x), m.base(x))


def test_first_gradients_move_b_only_and_two_zeros_never_move():
    m = make()
    (m(inputs()) ** 2).sum().backward()
    # A 的梯度是 (α/r)·Bᵀ(…)，B = 0 时是 0；B 的梯度是 (α/r)·(…)(Ax)ᵀ，不是 0；冻结的 weight 没有梯度
    assert torch.count_nonzero(m.A.grad) == 0
    assert torch.count_nonzero(m.B.grad) > 0
    assert m.base.weight.grad is None and m.base.bias.grad is None
    z = make()
    with torch.no_grad():
        z.A.zero_()
    (z(inputs()) ** 2).sum().backward()
    assert torch.count_nonzero(z.A.grad) == 0 and torch.count_nonzero(z.B.grad) == 0


def test_forward_is_w0x_plus_alpha_over_r_bax():
    m = make()
    randomize_b(m)
    x = inputs()
    w0, b = m.base.weight, m.base.bias
    expected = x @ w0.T + b + (ALPHA / R) * (x @ (m.B @ m.A).T)
    # float64：两种写法只差求和的顺序，误差在 1e-14 以内
    torch.testing.assert_close(m(x), expected, rtol=0, atol=1e-12)
    for wrong in (ALPHA, R / ALPHA):
        assert not torch.allclose(m(x), x @ w0.T + b + wrong * (x @ (m.B @ m.A).T), rtol=0, atol=1e-6)


@pytest.mark.parametrize('bias', [True, False])
def test_merge_gives_one_linear_with_the_same_output(bias):
    m = make(bias=bias)
    randomize_b(m)
    merged = m.merge()
    assert isinstance(merged, nn.Linear) and merged.weight.shape == (D_OUT, D_IN)
    assert (merged.bias is None) == (not bias)
    x = inputs()
    # float64：合并前后只差加法的顺序
    torch.testing.assert_close(merged(x), m(x), rtol=0, atol=1e-12)
    torch.testing.assert_close(merged.weight, m.base.weight + 4 * (m.B @ m.A), rtol=0, atol=1e-15)
    # 原来的层没动：减回 (α/r)BA 就是 W0，可以换上另一组 B、A
    torch.testing.assert_close(merged.weight - 4 * (m.B @ m.A), m.base.weight, rtol=0, atol=1e-12)


def test_training_changes_a_and_b_and_never_the_frozen_weight():
    m = make()
    w0, b0, a0 = m.base.weight.clone(), m.base.bias.clone(), m.A.detach().clone()
    # 优化器拿到全部参数：底座没冻结时它也会被更新，这个测试就会失败
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    target = torch.randn(5, D_OUT, dtype=F64, generator=torch.Generator().manual_seed(3))
    for _ in range(5):
        opt.zero_grad()
        ((m(inputs()) - target) ** 2).mean().backward()
        opt.step()
    assert torch.equal(m.base.weight, w0) and torch.equal(m.base.bias, b0)
    assert torch.count_nonzero(m.B) > 0 and not torch.equal(m.A.detach(), a0)


def test_llama3_8b_shapes_and_counts():
    # 总数和 params-flops 那一页的 count_params 一样，8,030,261,248
    assert total_params(LLAMA3_8B) == count_params(dict(LLAMA3_8B, gated=True, tied=False, norm='rms')) == TOTAL
    assert [(n, d_out, d_in) for n, d_in, d_out in shapes(LLAMA3_8B)] == [
        ('q_proj', 4096, 4096),
        ('k_proj', 1024, 4096),
        ('v_proj', 1024, 4096),
        ('o_proj', 4096, 4096),
        ('gate_proj', 14336, 4096),
        ('up_proj', 14336, 4096),
        ('down_proj', 4096, 14336),
    ]
    assert [lora_params(d_in, d_out, 1) for _, d_in, d_out in shapes(LLAMA3_8B)] == [8192, 5120, 5120, 8192, 18432, 18432, 18432]
    assert linear_params(LLAMA3_8B) == 6_979_321_856
    assert matmul_params(LLAMA3_8B) == 7_504_658_432
    assert trainable(LLAMA3_8B, [True] * 7, 16) == 41_943_040
    # q_proj 和 v_proj、r = 8；把 v_proj 当成 4096 × 4096（忘了 GQA）会是 4,194,304
    assert trainable(LLAMA3_8B, ON_INIT, 8) == 3_407_872
    with pytest.raises(ValueError, match='expected 7 switches, got 2'):
        trainable(LLAMA3_8B, [True, True], 8)
    with pytest.raises(ValueError, match='expected 7 switches, got 8'):
        trainable(LLAMA3_8B, [False] * 7 + [True], 8)
    with pytest.raises(ValueError, match=re.escape('shapes expects a gated (SwiGLU) FFN with gate, up and down projections')):
        shapes(dict(LLAMA3_8B, gated=False))
    assert shapes(dict(LLAMA3_8B, gated=True)) == shapes(LLAMA3_8B)
    # 小一号的层上数出来的和公式一样：k_proj 的形状（d_out 是 d_in 的 1/4）
    k = LoRALinear(nn.Linear(64, 16, bias=False, dtype=F64), 8, 8)
    assert sum(p.numel() for p in k.parameters() if p.requires_grad) == lora_params(64, 16, 8) == 640
    assert k.scaling == 1  # α = r = 8；别的测试里 α = 16、r = 4，缩放是 4


def test_memory_and_flops():
    assert (BYTES_TRAIN, BYTES_FROZEN) == (16, 2)
    full, lora = memory(TOTAL, 41_943_040)
    assert full == 128_484_179_968
    assert lora == 16_060_522_496 + 671_088_640
    assert memory(TOTAL, 0)[1] == 2 * TOTAL
    n_mm = matmul_params(LLAMA3_8B)
    assert flops_ratio(n_mm, 0) == 2 / 3
    assert flops_ratio(n_mm, 41_943_040) == (4 * n_mm + 6 * 41_943_040) / (6 * n_mm)
    assert 100 * flops_ratio(n_mm, 41_943_040) == pytest.approx(67.226, rel=0, abs=5e-4)  # 只核对三位小数


ALL, NONE = (True,) * 7, (False,) * 7
Q_ONLY = (True,) + (False,) * 6


@pytest.mark.parametrize(
    'on, r, expected',
    [
        (ON_INIT, 8, ['3,407,872', '0.042%', '6.8 MB', '128.5 GB', '16.1 GB', '66.7%']),
        (ALL, 16, ['41,943,040', '0.52%', '83.9 MB', '128.5 GB', '16.7 GB', '67.2%']),
        (ALL, 256, ['671,088,640', '8.4%', '1342.2 MB', '128.5 GB', '26.8 GB', '75.6%']),
        (ALL, 32, ['83,886,080', '1.0%', '167.8 MB', '128.5 GB', '17.4 GB', '67.8%']),
        (Q_ONLY, 1, ['262,144', '0.0033%', '0.5 MB', '128.5 GB', '16.1 GB', '66.7%']),
        (NONE, 8, ['0', '0%', '0.0 MB', '128.5 GB', '16.1 GB', '66.7%']),
    ],
)
def test_figure_readouts_are_the_typescript_strings(on, r, expected):
    assert list(figure_readouts(on, r).values()) == expected


# Llama 3.2 1B：输出矩阵和嵌入共用（tied），和 lrReadouts(…, LLAMA32_1B) 的字符串一样
LLAMA32_1B = dict(d=2048, layers=16, vocab=128256, heads=32, kv_heads=8, head_dim=64, d_ff=8192, tied=True)


def test_another_model_with_tied_embeddings():
    assert total_params(LLAMA32_1B) == count_params(dict(LLAMA32_1B, gated=True, norm='rms')) == 1_235_814_400
    assert total_params(dict(LLAMA32_1B, tied=False)) == 1_235_814_400 + 128256 * 2048
    assert list(figure_readouts(ON_INIT, 8, LLAMA32_1B).values()) == ['851,968', '0.069%', '1.7 MB', '19.8 GB', '2.5 GB', '66.7%']
    # 占比过了 10%：写成 15%，不是 '#' 格式留下的 15.%
    assert list(figure_readouts(ALL, 256, LLAMA32_1B).values()) == ['180,355,072', '15%', '360.7 MB', '19.8 GB', '5.4 GB', '81.3%']


def test_no_readout_of_the_1152_slider_positions_lies_near_a_rounding_midpoint():
    def near(x, digits):
        s = x * 10**digits
        return abs(s - math.floor(s) - 0.5) < 1e-6

    n_mm = matmul_params(LLAMA3_8B)
    assert RANKS == (1, 2, 4, 8, 16, 32, 64, 128, 256)
    for on in itertools.product((False, True), repeat=len(MODULES)):
        for r in RANKS:
            n = trainable(LLAMA3_8B, on, r)
            if n:
                pct = 100 * n / TOTAL
                assert not near(pct, 1 - math.floor(math.log10(pct))), (on, r)
            assert not near(2 * n / 1e6, 1), (on, r)
            assert not near(memory(TOTAL, n)[1] / 1e9, 1), (on, r)
            assert not near(100 * flops_ratio(n_mm, n), 1), (on, r)
