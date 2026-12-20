import math
import re

import pytest
import torch
import torch.nn as nn

from lora_layer import LLAMA3_8B, MODULES, trainable
from peft_variants import (
    ALL,
    QV,
    DoRALinear,
    adapter_params,
    compare_counts,
    dora_extra,
    ia3_params,
    lora_scale,
    prefix_params,
    prompt_params,
    share,
    vera_params,
)
from qlora_nf4 import LLAMA32_1B

F64 = torch.float64
D_IN, D_OUT, R, ALPHA = 12, 20, 4, 16  # 不是方阵：按列求范数时 m 的形状对不上；α/r = 4，α/√r = 8
# 合成的权重要先除以范数再乘回 m，float64 下逐项差在 1e-15 量级，取 1e-12
ATOL = 1e-12


def make(seed=0, bias=True, rank_stabilized=False):
    torch.manual_seed(seed)
    return DoRALinear(nn.Linear(D_IN, D_OUT, bias=bias, dtype=F64), R, ALPHA, rank_stabilized)


def inputs(seed=1, n=5):
    return torch.randn(n, D_IN, dtype=F64, generator=torch.Generator().manual_seed(seed))


def trained(seed=0, bias=True):
    """把 B 和 m 改成随机的数，像训练过一段"""
    layer = make(seed, bias)
    g = torch.Generator().manual_seed(seed + 10)
    with torch.no_grad():
        layer.B.copy_(torch.randn(D_OUT, R, dtype=F64, generator=g))
        layer.m.mul_(1 + 0.3 * torch.rand(D_OUT, dtype=F64, generator=g))
    return layer


def test_rslora_scale_against_lora_is_sqrt_r():
    # r = 4 时 rsLoRA 是 LoRA 的 2 倍，r = 64 时是 8 倍，r = 1 时一样
    assert lora_scale(ALPHA, 4) == 4.0 and lora_scale(ALPHA, 4, rank_stabilized=True) == 8.0
    assert lora_scale(ALPHA, 4, True) / lora_scale(ALPHA, 4) == 2.0
    assert lora_scale(ALPHA, 64, True) / lora_scale(ALPHA, 64) == 8.0
    assert lora_scale(ALPHA, 1, True) == lora_scale(ALPHA, 1) == 16.0
    assert make(rank_stabilized=True).scaling == 8.0 and make().scaling == 4.0


@pytest.mark.parametrize('bad', [0, -1, 1.5, True])
def test_rank_guard(bad):
    msg = re.escape(f'rank r = {bad} must be a positive integer')
    with pytest.raises(ValueError, match=msg):
        lora_scale(ALPHA, bad)
    with pytest.raises(ValueError, match=msg):
        DoRALinear(nn.Linear(D_IN, D_OUT, dtype=F64), bad, ALPHA)


def test_magnitude_is_one_norm_per_output_row():
    layer = make()
    w = layer.base.weight
    assert layer.m.shape == (D_OUT,)
    assert torch.equal(layer.m.detach(), w.norm(dim=1))
    # 按列（每个输入）求的范数有 D_IN 个，不是 m
    assert w.norm(dim=0).shape == (D_IN,)


def test_starts_as_the_base_and_only_a_b_m_train():
    layer = make()
    x = inputs()
    torch.testing.assert_close(layer(x), layer.base(x), rtol=0, atol=ATOL)
    names = sorted(n for n, p in layer.named_parameters() if p.requires_grad)
    assert names == ['A', 'B', 'm']
    assert sum(p.numel() for p in layer.parameters() if p.requires_grad) == R * (D_IN + D_OUT) + D_OUT
    assert torch.count_nonzero(layer.B) == 0 and torch.count_nonzero(layer.A) > 0


def test_each_row_has_the_norm_m_after_training():
    layer = trained()
    w = layer.weight().detach()
    torch.testing.assert_close(w.norm(dim=1), layer.m.detach(), rtol=0, atol=ATOL)
    # 方向是 W0 + scaling · BA 每行的方向
    v = layer.base.weight + layer.scaling * (layer.B @ layer.A)
    cos = (w * v).sum(dim=1) / (w.norm(dim=1) * v.norm(dim=1))
    torch.testing.assert_close(cos, torch.ones(D_OUT, dtype=F64), rtol=0, atol=ATOL)


@pytest.mark.parametrize('bias', [True, False])
def test_merge_gives_the_same_outputs(bias):
    layer = trained(bias=bias)
    x = inputs()
    w0 = layer.base.weight.detach().clone()
    merged = layer.merge()
    assert isinstance(merged, nn.Linear) and merged.weight.shape == (D_OUT, D_IN)
    assert (merged.bias is None) == (not bias)
    torch.testing.assert_close(merged(x), layer(x), rtol=0, atol=ATOL)
    # 合并出来的是新的权重，原来冻结的 W0 不变
    assert torch.equal(layer.base.weight, w0) and not torch.equal(merged.weight, w0)


def test_the_norm_carries_no_gradient_and_a_b_m_get_the_same_gradients():
    layer = trained()
    x = inputs()
    target = torch.randn(5, D_OUT, dtype=F64, generator=torch.Generator().manual_seed(7))
    loss = ((layer(x) - target) ** 2).sum()
    gm, gb, ga = torch.autograd.grad(loss, [layer.m, layer.B, layer.A])
    # 不 detach 范数时的梯度
    v = layer.base.weight + layer.scaling * (layer.B @ layer.A)
    w = layer.m[:, None] * v / v.norm(dim=1, keepdim=True)
    full = ((nn.functional.linear(x, w, layer.base.bias) - target) ** 2).sum()
    gm_full, gb_full = torch.autograd.grad(full, [layer.m, layer.B])
    torch.testing.assert_close(gm, gm_full, rtol=0, atol=1e-10)
    assert (gb - gb_full).abs().max() > 1e-3
    # 把范数当常数手算一遍：B 和 A 的梯度都要和它一样，A 也在训
    v = layer.base.weight + layer.scaling * (layer.B @ layer.A)
    w = layer.m[:, None] * v / v.detach().norm(dim=1, keepdim=True)
    const = ((nn.functional.linear(x, w, layer.base.bias) - target) ** 2).sum()
    gb_c, ga_c = torch.autograd.grad(const, [layer.B, layer.A])
    torch.testing.assert_close(gb, gb_c, rtol=0, atol=1e-10)
    torch.testing.assert_close(ga, ga_c, rtol=0, atol=1e-10)
    assert ga.abs().max() > 1e-3


def test_dora_extra_on_llama3_8b():
    # 每层的 d_out：q 4096、k 1024、v 1024、o 4096、gate 14336、up 14336、down 4096，一共 43,008
    assert dora_extra(LLAMA3_8B, ALL) == 32 * 43_008 == 1_376_256
    assert dora_extra(LLAMA3_8B, QV) == 32 * (4096 + 1024) == 163_840
    assert dora_extra(LLAMA3_8B, (False,) * len(MODULES)) == 0


def test_vera_is_about_half_of_lora_at_rank_one_on_a_square_matrix():
    cfg = dict(LLAMA3_8B, layers=1)
    on = (True,) + (False,) * 6  # q_proj 是 4096 × 4096
    assert trainable(cfg, on, 1) == 2 * 4096
    assert vera_params(cfg, on, 1) == 4096 + 1
    # 秩每加 1，VeRA 每个矩阵只多 1 个
    assert vera_params(cfg, on, 2) - vera_params(cfg, on, 1) == 1
    assert vera_params(LLAMA3_8B, QV, 256) == 32 * ((4096 + 256) + (1024 + 256)) == 180_224


def test_the_other_counts_on_llama3_8b():
    assert adapter_params(LLAMA3_8B, 64) == 32 * 2 * (2 * 64 * 4096 + 4096 + 64) == 33_820_672
    assert prefix_params(LLAMA3_8B, 10) == 10 * 32 * 2 * 1024 == 655_360
    assert prompt_params(LLAMA3_8B, 100) == 100 * 4096 == 409_600
    assert ia3_params(LLAMA3_8B) == 32 * (1024 + 1024 + 14336) == 524_288


def test_the_scale_and_the_counts_follow_their_arguments():
    assert lora_scale(8, 4) == 2.0 and lora_scale(8, 4, rank_stabilized=True) == 4.0
    assert DoRALinear(nn.Linear(D_IN, D_OUT, dtype=F64), R, 8).scaling == 2.0
    assert DoRALinear(nn.Linear(D_IN, D_OUT, dtype=F64), R, 8, rank_stabilized=True).scaling == 4.0
    assert adapter_params(LLAMA3_8B, 1) == 32 * 2 * (2 * 4096 + 4096 + 1) == 786_496
    assert adapter_params(LLAMA3_8B, 32) == 32 * 2 * (2 * 32 * 4096 + 4096 + 32) == 17_041_408
    assert prefix_params(LLAMA3_8B, 1) == 32 * 2 * 1024 == 65_536
    assert prompt_params(LLAMA3_8B, 1) == 4096


@pytest.mark.parametrize('bad', [0, 1.5, True])
def test_count_guards(bad):
    for f, name in [(lambda n: adapter_params(LLAMA3_8B, n), 'bottleneck k'), (lambda n: prefix_params(LLAMA3_8B, n), 'prefix length n'), (lambda n: prompt_params(LLAMA3_8B, n), 'prompt length n'), (lambda n: vera_params(LLAMA3_8B, QV, n), 'rank r')]:
        with pytest.raises(ValueError, match=re.escape(f'{name} = {bad} must be a positive integer')):
            f(bad)


def test_the_compare_column():
    c = compare_counts()
    assert c == {
        'LoRA': 41_943_040,
        'DoRA': 43_319_296,
        'VeRA': 180_224,
        'adapter': 33_820_672,
        'prefix': 655_360,
        'prompt': 409_600,
        'IA3': 524_288,
    }
    assert {k: share(v) for k, v in c.items()} == {
        'LoRA': '0.52%',
        'DoRA': '0.54%',
        'VeRA': '0.0022%',
        'adapter': '0.42%',
        'prefix': '0.0082%',
        'prompt': '0.0051%',
        'IA3': '0.0065%',
    }
    # 两位有效数字的进位离中点都远
    for v in c.values():
        x = 100 * v / 8_030_261_248
        digits = 2 - 1 - math.floor(math.log10(x))
        frac = x * 10**digits % 1
        assert abs(frac - 0.5) > 0.05


def test_the_counts_follow_the_model():
    # Llama 3.2 1B：16 层、d = 2048、d_ff = 8192，输出矩阵和嵌入共用一份，总数 1,235,814,400
    c = compare_counts(LLAMA32_1B)
    assert c == {
        'LoRA': 11_272_192,
        'DoRA': 11_649_024,
        'VeRA': 49_152,
        'adapter': 8_456_192,
        'prefix': 163_840,
        'prompt': 204_800,
        'IA3': 147_456,
    }
    assert [share(v, LLAMA32_1B) for v in c.values()] == ['0.91%', '0.94%', '0.0040%', '0.68%', '0.013%', '0.017%', '0.012%']
    # 占比过了 10%：写成 15%，不是 '#' 格式留下的 15.%
    assert share(trainable(LLAMA32_1B, ALL, 256), LLAMA32_1B) == '15%'
