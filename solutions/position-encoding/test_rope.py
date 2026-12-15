import math

import pytest
import torch

from rope import apply_rope, rope_cache, rotate_half_rope


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_cache_holds_the_frequency_ladder():
    cos, sin = rope_cache(T=5, D=8)
    assert cos.shape == sin.shape == (5, 4)
    angles = torch.atan2(sin[1], cos[1])  # 位置 1 的角度就是 θ_i
    torch.testing.assert_close(angles, torch.tensor([1.0, 0.1, 0.01, 0.001]))
    torch.testing.assert_close(cos[0], torch.ones(4))  # 位置 0 不转


def test_matches_complex_multiplication():
    # Meta 原版 Llama 的写法：相邻两维看成一个复数，乘以 e^{i·m·θ}
    B, H, T, D = 2, 3, 7, 16
    x = rand(B, H, T, D)
    cos, sin = rope_cache(T, D)
    z = torch.view_as_complex(x.reshape(B, H, T, D // 2, 2))
    expected = torch.view_as_real(z * torch.polar(torch.ones_like(cos), torch.atan2(sin, cos))).flatten(-2)
    torch.testing.assert_close(apply_rope(x, cos, sin), expected)


def test_rotation_keeps_every_pair_length():
    x = rand(1, 2, 6, 8)
    cos, sin = rope_cache(6, 8)
    y = apply_rope(x, cos, sin)
    pair_len = lambda t: t.reshape(*t.shape[:-1], -1, 2).norm(dim=-1)
    torch.testing.assert_close(pair_len(y), pair_len(x))


@pytest.mark.parametrize("shift", [1, 5, 17])
def test_scores_depend_only_on_relative_position(shift):
    D, T = 16, 40
    q, k = rand(D, seed=1), rand(D, seed=2)
    cos, sin = rope_cache(T, D)
    # 同一个 q、k 放到每个位置上：qs[m] 是位置 m 的 q，ks[n] 是位置 n 的 k
    qs = apply_rope(q.expand(1, 1, T, D), cos, sin)[0, 0]
    ks = apply_rope(k.expand(1, 1, T, D), cos, sin)[0, 0]
    scores = qs @ ks.T  # scores[m, n]
    m, n = 9, 3
    torch.testing.assert_close(scores[m + shift, n + shift], scores[m, n], rtol=1e-4, atol=1e-4)
    assert not torch.isclose(scores[m, n], scores[m, n + 1], atol=1e-3)


def test_rotate_half_is_the_same_rotation_after_reordering_dims():
    D = 8
    x = rand(1, 1, 4, D)
    cos, sin = rope_cache(4, D)
    # 偶数维放前一半、奇数维放后一半，就从「相邻配对」变成「隔 D/2 配对」
    perm = torch.cat((torch.arange(0, D, 2), torch.arange(1, D, 2)))
    torch.testing.assert_close(rotate_half_rope(x[..., perm], cos, sin), apply_rope(x, cos, sin)[..., perm])
    # 不重排直接混用，结果就不对
    assert not torch.allclose(rotate_half_rope(x, cos, sin), apply_rope(x, cos, sin))


def test_lowest_frequency_wavelength_for_head_dim_128():
    cos, sin = rope_cache(2, 128)
    theta = torch.atan2(sin[1], cos[1])  # 位置 1 的角度就是 θ_i
    assert round(2 * math.pi / theta[-1].item()) == 54410
    assert ((2 * math.pi / theta) > 4096).sum() == 18
