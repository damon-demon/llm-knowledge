import math

import pytest
import torch

from partial_rope import (
    incomplete_pairs,
    inv_freq,
    kv_per_token,
    mla_decoupled,
    p_rope,
    p_rope_inv_freq,
    partial_rope,
    rope_table_bytes,
    rotate,
)
from rope import apply_rope, rotate_half_rope

# 三角函数的末几位在不同的 libm 上可能不同，float64 下比较留 1e-12
ATOL = 1e-12


def scores(q, k):
    """(…, T, D) 的 q、k 两两的点积 (…, T, T)。"""
    return q @ k.transpose(-1, -2)


def test_the_frequencies_spread_over_n_dims_and_neox_25_percent_takes_every_fourth_of_the_full_ladder():
    th = inv_freq(128)
    assert th.shape == (64,) and th[0] == 1.0
    torch.testing.assert_close(th[63], torch.tensor(1e4 ** (-126 / 128), dtype=torch.float64), rtol=0, atol=ATOL)
    # 32 维上排开的 16 对，正好是 128 维的每隔 4 对取一对（指数都是 j/16）
    assert torch.equal(inv_freq(32), th[::4])
    torch.testing.assert_close(inv_freq(24, 500.0)[11], torch.tensor(500.0 ** (-22 / 24), dtype=torch.float64), rtol=0, atol=ATOL)
    for bad in (0, 3, 4.0):
        with pytest.raises(ValueError, match=f'n must be a positive even integer, got {bad}'):
            inv_freq(bad)
    assert inv_freq(2).tolist() == [1.0]


def test_neox_style_rotates_the_first_rot_dims_and_passes_the_rest_through():
    g = torch.Generator().manual_seed(0)  # 固定种子
    x = torch.randn(2, 3, 7, 128, generator=g, dtype=torch.float64)
    pos = torch.arange(7)
    for r, b in ((32, 1e4), (16, 500.0), (64, 1e6), (128, 1e4)):
        out = partial_rope(x, pos, r, b)
        assert torch.equal(out[..., r:], x[..., r:])
        torch.testing.assert_close(out[..., :r], rotate(x[..., :r], pos, inv_freq(r, b)), rtol=0, atol=ATOL)
        # 位置 0 不转
        torch.testing.assert_close(out[..., 0, :], x[..., 0, :], rtol=0, atol=0)
    # 不是取整个 head 的前 16 对：那样第 15 对的频率是 b^(−30/128)，不是 b^(−30/32)
    wrong = torch.cat((rotate(x[..., :32], pos, inv_freq(128)[:16]), x[..., 32:]), dim=-1)
    assert not torch.allclose(partial_rope(x, pos, 32), wrong, rtol=0, atol=1e-6)
    # rot_dims = 0 就是 NoPE，什么都不改
    assert torch.equal(partial_rope(x, pos, 0), x)
    # 守卫的两侧：rot_dims 从 0 到 128 的偶数能过（上面），-2、3、130 和浮点数 2.0 报错；
    # 每个 head 只有 2 维时也能过（就是转一对），7 维和 0 维报错
    for bad in (-2, 3, 130, 2.0):
        with pytest.raises(ValueError, match=f'rot_dims must be an even integer from 0 to 128, got {bad}'):
            partial_rope(x, pos, bad)
    torch.testing.assert_close(partial_rope(x[..., :2], pos, 2), rotate(x[..., :2], pos, inv_freq(2)), rtol=0, atol=0)
    for bad in (7, 0):
        with pytest.raises(ValueError, match=f'the head dimension must be a positive even integer, got {bad}'):
            partial_rope(x[..., :bad], pos, 0)


def test_the_rotated_part_scores_depend_only_on_the_offset_and_match_rope_py_after_reordering():
    g = torch.Generator().manual_seed(1)  # 固定种子
    q = torch.randn(1, 2, 6, 64, generator=g, dtype=torch.float64)
    k = torch.randn(1, 2, 6, 64, generator=g, dtype=torch.float64)
    pos = torch.arange(6)
    # 平移到 1000 以后角度到上千弧度，cos、sin 的误差跟着变大，分数的比较留 1e-9
    for r in (16, 32, 64):
        for shift in (0, 5, 1000):
            s = scores(partial_rope(q, pos + shift, r), partial_rope(k, pos + shift, r))
            torch.testing.assert_close(s, scores(partial_rope(q, pos, r), partial_rope(k, pos, r)), rtol=0, atol=1e-9)
    # 全转时和 rope.py 的 rotate_half_rope 一样；rope.py 的 apply_rope 是相邻两维配对，偶数维放前一半、奇数维放后一半以后也一样
    ang = pos.to(torch.float64)[:, None] * inv_freq(64)[None, :]
    cos, sin = ang.cos(), ang.sin()
    torch.testing.assert_close(partial_rope(q, pos, 64), rotate_half_rope(q, cos, sin), rtol=0, atol=ATOL)
    perm = torch.cat((torch.arange(0, 64, 2), torch.arange(1, 64, 2)))
    torch.testing.assert_close(apply_rope(q, cos, sin)[..., perm], partial_rope(q[..., perm], pos, 64), rtol=0, atol=ATOL)


def test_p_rope_keeps_the_highest_frequencies_and_leaves_the_lowest_pairs_unrotated():
    th = p_rope_inv_freq(128, 0.75)
    assert torch.equal(th[:48], inv_freq(128)[:48])
    assert torch.count_nonzero(th[48:]) == 0
    assert torch.count_nonzero(p_rope_inv_freq(128, 0.25)) == 16
    assert torch.count_nonzero(p_rope_inv_freq(128, 0.1)) == 6  # ⌊0.1 · 128 // 2⌋，和论文代码的取整一样
    assert torch.count_nonzero(p_rope_inv_freq(128, 0.4)) == 25  # 0.4 · 128 / 2 = 25.6，向下取整，不是四舍五入
    # 每个 head 64 维、p = 0.5：保留 64 维上原来的第 0 到 15 对，不是 128 维的
    assert torch.equal(p_rope_inv_freq(64, 0.5), torch.cat((inv_freq(64)[:16], torch.zeros(16, dtype=torch.float64))))
    g = torch.Generator().manual_seed(2)  # 固定种子
    x = torch.randn(1, 2, 5, 128, generator=g, dtype=torch.float64)
    pos = torch.arange(5) + 3
    out = p_rope(x, pos, 0.75)
    # rotate_half 配对：第 48 到 63 对是第 48–63 维和第 112–127 维，原样不动
    for sl in (slice(48, 64), slice(112, 128)):
        assert torch.equal(out[..., sl], x[..., sl])
    out64 = p_rope(x[..., :64], pos, 0.5)
    for sl in (slice(16, 32), slice(48, 64)):
        assert torch.equal(out64[..., sl], x[..., sl])
    torch.testing.assert_close(out64[..., :16], rotate(x[..., :64], pos, inv_freq(64))[..., :16], rtol=0, atol=ATOL)
    assert not torch.allclose(out[..., :48], x[..., :48], rtol=0, atol=1e-3)
    # 去掉的是最低频：留下的最低频是第 47 对，比去掉的高
    assert th[47] == inv_freq(128)[47] and th[47] > inv_freq(128)[48]
    # p = 1 是全量的 RoPE，p = 0 是 NoPE
    torch.testing.assert_close(p_rope(x, pos, 1.0), partial_rope(x, pos, 128), rtol=0, atol=ATOL)
    torch.testing.assert_close(p_rope(x, pos, 0.0), x, rtol=0, atol=0)
    torch.testing.assert_close(p_rope(x, pos, 0.75, 500.0)[..., :48], rotate(x, pos, inv_freq(128, 500.0))[..., :48], rtol=0, atol=ATOL)
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError, match=f'p must be in \\[0, 1\\], got {bad}'):
            p_rope_inv_freq(128, bad)


def test_mla_shares_one_rope_key_across_heads_and_only_the_rope_part_sees_the_offset():
    g = torch.Generator().manual_seed(3)  # 固定种子
    H, T, d_h, d_r = 4, 6, 16, 8
    q_c, k_c = torch.randn(H, T, d_h, generator=g, dtype=torch.float64), torch.randn(H, T, d_h, generator=g, dtype=torch.float64)
    q_r, k_r = torch.randn(H, T, d_r, generator=g, dtype=torch.float64), torch.randn(T, d_r, generator=g, dtype=torch.float64)
    pos = torch.arange(T)
    q, k = mla_decoupled(q_c, k_c, q_r, k_r, pos)
    assert q.shape == k.shape == (H, T, d_h + d_r)
    assert mla_decoupled(q_c[:3], k_c[:3], q_r[:3], k_r, pos)[1].shape == (3, T, d_h + d_r)
    # 不带位置的部分原样拼在前面
    assert torch.equal(q[..., :d_h], q_c) and torch.equal(k[..., :d_h], k_c)
    # RoPE 部分的 key 每个 head 都一样
    for h in range(1, H):
        assert torch.equal(k[h, :, d_h:], k[0, :, d_h:])
    ang = pos.to(torch.float64)[:, None] * inv_freq(d_r)[None, :]
    torch.testing.assert_close(q[..., d_h:], apply_rope(q_r, ang.cos(), ang.sin()), rtol=0, atol=0)
    torch.testing.assert_close(k[0, :, d_h:], apply_rope(k_r, ang.cos(), ang.sin()), rtol=0, atol=0)
    # base 换成 500 时，RoPE 部分按 500 的频率转
    ang5 = pos.to(torch.float64)[:, None] * inv_freq(d_r, 500.0)[None, :]
    q5, k5 = mla_decoupled(q_c, k_c, q_r, k_r, pos, 500.0)
    torch.testing.assert_close(q5[..., d_h:], apply_rope(q_r, ang5.cos(), ang5.sin()), rtol=0, atol=0)
    torch.testing.assert_close(k5[0, :, d_h:], apply_rope(k_r, ang5.cos(), ang5.sin()), rtol=0, atol=0)
    # 分数 = 不带位置的点积 + RoPE 部分的点积；整体平移位置，分数不变
    # 平移到 4096 以后角度到几千弧度，分数的比较留 1e-9
    for shift in (7, 4096):
        q2, k2 = mla_decoupled(q_c, k_c, q_r, k_r, pos + shift, 500.0)
        q1, k1 = mla_decoupled(q_c, k_c, q_r, k_r, pos, 500.0)
        torch.testing.assert_close(scores(q2, k2), scores(q1, k1), rtol=0, atol=1e-9)
    torch.testing.assert_close(scores(q, k), scores(q_c, k_c) + scores(q[..., d_h:], k[..., d_h:]), rtol=0, atol=ATOL)
    # DeepSeek-V2：128 个 head，每个 128 维；每个 token、每层缓存 512 + 64 = 576 个数，MHA 是 32768
    assert kv_per_token(128, 128) == 32768
    assert kv_per_token(128, 128, d_c=512, d_r=64) == 576
    assert round(kv_per_token(128, 128, d_c=512, d_r=64) / kv_per_token(128, 128) * 100, 2) == 1.76
    # head 数和每个 head 的维数不同时：32 个 head、每个 64 维；latent 256、RoPE 部分 16 维
    assert kv_per_token(32, 64) == 4096
    assert kv_per_token(32, 64, d_c=256, d_r=16) == 272


def test_pairs_that_never_finish_a_turn_in_4096_are_4_for_neox_25_percent_2_for_p_rope_and_9_for_the_mla_part():
    L = 4096
    cases = [
        (inv_freq(32), list(range(12, 16)), 35333),  # NeoX 式 25%：每个 head 128 维里转前 32 维
        (p_rope_inv_freq(128, 0.75), [46, 47], 5441),  # p-RoPE 0.75：保留第 0 到 47 对
        (inv_freq(64), list(range(23, 32)), 47117),  # DeepSeek-V2 的 RoPE 部分 d_h^R = 64，训练长度 4096
        (inv_freq(128), list(range(46, 64)), 54410),  # 全量 RoPE
    ]
    for th, want, lam in cases:
        got = incomplete_pairs(th, L)
        assert got == want
        live = th[th > 0]
        assert round((2 * math.pi / live[-1]).item()) == lam
    # GPT-NeoX-20B：每个 head 96 维，转前 24 维（12 对），训练长度 2048
    assert incomplete_pairs(inv_freq(24), 2048) == [8, 9, 10, 11]
    assert round((2 * math.pi / inv_freq(24)[-1]).item(), -2) == 29200
    # 频率是 0 的对不带位置，不算转不满
    assert incomplete_pairs(p_rope_inv_freq(128, 0.0), L) == []
    # 波长正好等于 L 的那一对转满一圈，不算
    one = torch.tensor([1.0], dtype=torch.float64)
    assert incomplete_pairs(one, 2 * math.pi) == []
    assert incomplete_pairs(one, 6.28) == [0]
    # 守卫的两侧：L 是不到 1 的正数也能过，0 报错
    assert incomplete_pairs(one, 0.5) == [0]
    with pytest.raises(ValueError, match='the training length L must be positive, got 0'):
        incomplete_pairs(inv_freq(32), 0)


def test_the_cos_sin_table_shrinks_with_the_rotated_dims():
    full = rope_table_bytes(4096, 128)
    assert full == 2 * 1024 * 1024  # FP32：4096 × 128 × 4 字节 = 2 MiB
    assert full / rope_table_bytes(4096, 32) == 4
    # 2603.11611 的 Llama-8B：128 维里转 12 维（约 10%），表小到原来的 12/128
    # 两边都是同一个有理数 32/3 舍入一次，所以可以直接比相等
    assert full / rope_table_bytes(4096, 12) == 128 / 12
    assert rope_table_bytes(4096, 128, bytes_per=2) == full // 2
    assert rope_table_bytes(2048, 128) == full // 2
    assert rope_table_bytes(1, 0) == 0
    # 守卫的两侧：L_max = 1、rot_dims = 0 能过（上面），L_max 是 0 或浮点数、rot_dims 是负数或浮点数报错
    for bad in (0, 4096.0):
        with pytest.raises(ValueError, match=f'L_max must be a positive integer, got {bad}'):
            rope_table_bytes(bad, 128)
    for bad in (-1, 2.0):
        with pytest.raises(ValueError, match=f'rot_dims must be a non-negative integer, got {bad}'):
            rope_table_bytes(4096, bad)
