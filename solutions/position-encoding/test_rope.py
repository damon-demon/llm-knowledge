import math

import numpy as np
import pytest
import torch

import rope_interpolation as ri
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


def test_a_cached_key_rotated_by_delta_lands_on_position_n_plus_delta():
    # R_Δ (R_n k) = R_{n+Δ} k：KV cache 里转过的 k 再转 Δ 个位置的角度，就是同一个 k 放在位置 n + Δ 上
    # float64 里算；角度到上千弧度，两边的角度各舍入一次，cos、sin 的末几位在不同的 libm 上也可能不同，留 1e-10
    D = 16
    theta = 1e4 ** (-torch.arange(0, D, 2, dtype=torch.float64) / D)
    rot = lambda x, pos: apply_rope(x, torch.cos(pos * theta), torch.sin(pos * theta))
    k = torch.randn(1, 1, 1, D, generator=torch.Generator().manual_seed(3), dtype=torch.float64)  # 固定种子
    for n, delta in ((0, 5), (3, 7), (40, -40), (100, 900)):
        torch.testing.assert_close(rot(rot(k, n), delta), rot(k, n + delta), rtol=0, atol=1e-10)
    # 方向反了就不对：转 −Δ 到不了 n + Δ
    assert not torch.allclose(rot(rot(k, 3), -7), rot(k, 10), rtol=0, atol=1e-3)


def test_the_compare_answer_reads_the_four_toy_clocks():
    # rope-extension-compare 的数：图里 d = 8、b = 10⁴ 的四个钟，设训练长度 L = 48、s = 2（示意）
    # 频率用 rope_interpolation.py 算，只有乘除和幂，比较留 1e-15
    th = ri.inv_freq(8, 1e4)
    np.testing.assert_allclose(th, [1, 0.1, 0.01, 0.001], rtol=0, atol=1e-15)
    r = 48 * th / (2 * math.pi)  # 训练长度里转的圈数 r_i = L/λ_i
    assert [float(f'{x:.3g}') for x in r] == [7.64, 0.764, 0.0764, 0.00764]
    assert round(float(48 * th[3]), 3) == 0.048 and round(math.degrees(48 * th[3]), 2) == 2.75
    np.testing.assert_allclose(ri.pi_inv_freq(8, 1e4, 2) / th, [0.5] * 4, rtol=0, atol=1e-15)
    ntk = ri.ntk_inv_freq(8, 1e4, 2) / th
    np.testing.assert_allclose(ntk, [1, 2 ** (-1 / 3), 2 ** (-2 / 3), 0.5], rtol=0, atol=1e-15)
    assert [round(float(x), 2) for x in ntk] == [1, 0.79, 0.63, 0.5]
    # 从左数第三个钟：NTK-aware 下到 m = 96 转过约 0.60 弧度，训练时到 m = 48 只转了 0.48 弧度
    assert round(float(96 * th[2] * ntk[2]), 2) == 0.60 and round(float(48 * th[2]), 2) == 0.48
    yarn = ri.yarn_inv_freq(8, 1e4, 2, 48) / th
    assert round(float(yarn[0]), 3) == 0.607
    np.testing.assert_allclose(yarn[1:], [0.5] * 3, rtol=0, atol=1e-15)
    # d = 128、b = 10⁴、L = 4096 时，YaRN 不动的是转了 32 圈以上的 21 对
    big = ri.inv_freq(128, 1e4)
    assert int(((4096 * big / (2 * math.pi)) > 32).sum()) == 21
    np.testing.assert_allclose(ri.yarn_inv_freq(128, 1e4, 2, 4096)[:21], big[:21], rtol=0, atol=0)
    assert ri.yarn_inv_freq(128, 1e4, 2, 4096)[21] < big[21]
    # 温度：s = 2 时 logits 乘上 (0.1 ln 2 + 1)² ≈ 1.14
    assert round(ri.yarn_mscale(2) ** 2, 2) == 1.14
