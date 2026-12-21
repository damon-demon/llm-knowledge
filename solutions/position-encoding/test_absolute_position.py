import math

import numpy as np
import pytest

from absolute_position import (
    figure_curve,
    figure_readouts,
    learned_lookup,
    offset_matrix,
    pe_cosine,
    projected_cosine,
    projections,
    sinusoidal,
)
from mulberry32 import mulberry32

# 随机投影时 m = 0 到 31 的读数，和 tests/unit/abs-position.test.tsx 的 C0、TOP、GAP 一样
C0 = '0.691,0.710,0.688,0.620,0.577,0.625,0.705,0.759,0.764,0.721,0.693,0.699,0.683,0.652,0.657,0.678,0.682,0.697,0.726,0.742,0.758,0.761,0.736,0.706,0.685,0.674,0.690,0.715,0.707,0.691,0.722,0.760'.split(',')
TOP = [0, 0, 0, 0, 1, 1, 0, 0, 12, 11, 0, 0, 6, 5, 3, 2, 1, 1, 0, 0, 0, 0, 0, 0, 6, 5, 4, 0, 2, 1, 1, 0]
GAP = '0.000,0.141,0.227,0.227,0.310,0.312,0.212,0.257,0.329,0.313,0.264,0.209,0.197,0.297,0.326,0.251,0.206,0.217,0.186,0.171,0.213,0.263,0.267,0.220,0.175,0.175,0.216,0.248,0.230,0.200,0.167,0.128'.split(',')
# atol 1e-12：不同 libm 的 sin、cos 在末几位上不同，和角公式展开以后的误差也在这个量级以下
ATOL = 1e-12


def omega(d, base):
    return np.array([base ** (-2 * i / d) for i in range(d // 2)])


def test_sinusoidal_interleaves_sin_and_cos_with_frequencies_base_to_the_minus_2i_over_d():
    pe = sinusoidal(8, 32)
    assert pe.shape == (8, 32)
    assert pe[0].tolist() == [0.0, 1.0] * 16
    w = omega(32, 1e4)
    for m in range(8):
        np.testing.assert_allclose(pe[m, 0::2], np.sin(m * w), rtol=0, atol=ATOL)
        np.testing.assert_allclose(pe[m, 1::2], np.cos(m * w), rtol=0, atol=ATOL)
    # 第 0 对的频率是 1，最后一对是 10⁴^(−30/32)：第 1 行第 0 维是 sin 1，第 31 维是 cos(10^(−3.75))
    assert abs(pe[1, 0] - math.sin(1)) < ATOL
    assert abs(pe[1, 31] - math.cos(10 ** -3.75)) < ATOL
    # d 和 base 都换一次：d = 4、b = 100 时第 1 对的频率是 0.1
    np.testing.assert_allclose(sinusoidal(4, 4, 100.0)[3], [math.sin(3), math.cos(3), math.sin(0.3), math.cos(0.3)], rtol=0, atol=ATOL)


def test_sinusoidal_every_row_has_squares_summing_to_d_over_2_so_each_dimension_has_rms_one_over_root_2():
    pe = sinusoidal(2000, 64)
    np.testing.assert_allclose((pe ** 2).sum(axis=1), 32.0, rtol=0, atol=ATOL)
    np.testing.assert_allclose(np.sqrt((pe ** 2).mean(axis=1)), 1 / math.sqrt(2), rtol=0, atol=ATOL)


def test_the_longest_wavelength_at_d_512_is_2_pi_times_10000_to_the_510_over_512():
    lam = 2 * math.pi / omega(512, 1e4)
    assert abs(lam[0] - 2 * math.pi) < ATOL
    assert f'{lam[-1]:.3e}' == '6.061e+04'
    assert lam[-1] < 2 * math.pi * 1e4
    # GPT-2 小模型的位置表：1024 个位置、每个 768 维
    assert 1024 * 768 == 786_432


def test_sinusoidal_guards_on_both_sides():
    assert sinusoidal(1, 2, 1.0001).shape == (1, 2)
    for bad in (0, -1, 1.5):
        with pytest.raises(ValueError, match=f'the number of positions T must be a positive integer, got {bad}'):
            sinusoidal(bad, 32)
    for bad in (0, 3, 2.0):
        with pytest.raises(ValueError, match=f'd must be a positive even integer, got {bad}'):
            sinusoidal(4, bad)
    with pytest.raises(ValueError, match='the base b must be greater than 1, got 1'):
        sinusoidal(4, 32, 1)


def test_offset_matrix_moves_every_position_by_delta():
    pe = sinusoidal(200, 32)
    for delta in (0, 1, 7, 50, 120):
        M = offset_matrix(delta, 32)
        for m in (0, 3, 40, 79):
            np.testing.assert_allclose(M @ pe[m], pe[m + delta], rtol=0, atol=ATOL)
    # 第 0 对：(sin 1, cos 1) 从 (sin 0, cos 0) = (0, 1) 转过来，M_1 的第一行是 (cos 1, sin 1, 0, …)
    M1 = offset_matrix(1, 32)
    assert abs(M1[0, 0] - math.cos(1)) < ATOL and abs(M1[0, 1] - math.sin(1)) < ATOL
    assert abs(M1[1, 0] + math.sin(1)) < ATOL and abs(M1[1, 1] - math.cos(1)) < ATOL
    assert np.count_nonzero(np.abs(M1) > 0) == 64  # 16 个 2×2 块，块外都是 0
    # base 换一次
    pe100 = sinusoidal(20, 8, 100.0)
    np.testing.assert_allclose(offset_matrix(5, 8, 100.0) @ pe100[3], pe100[8], rtol=0, atol=ATOL)


def test_offset_matrix_is_a_rotation_that_only_depends_on_delta():
    M = offset_matrix(9, 32)
    np.testing.assert_allclose(M.T @ M, np.eye(32), rtol=0, atol=ATOL)
    np.testing.assert_allclose(offset_matrix(0, 32), np.eye(32), rtol=0, atol=ATOL)
    np.testing.assert_allclose(offset_matrix(4, 32) @ offset_matrix(5, 32), M, rtol=0, atol=ATOL)
    # 转置是往回转：M_Δ 的转置等于 M_{−Δ}，它把位置 m + Δ 送回 m
    np.testing.assert_allclose(M.T, offset_matrix(-9, 32), rtol=0, atol=ATOL)
    pe = sinusoidal(30, 32)
    np.testing.assert_allclose(M.T @ pe[20], pe[11], rtol=0, atol=ATOL)
    with pytest.raises(ValueError, match='d must be a positive even integer, got 5'):
        offset_matrix(1, 5)
    with pytest.raises(ValueError, match='the base b must be greater than 1, got 0.5'):
        offset_matrix(1, 32, 0.5)


def test_pe_cosine_is_the_mean_of_cos_over_pairs_and_only_depends_on_m_minus_n():
    w = omega(32, 1e4)
    for m, n in ((0, 5), (10, 15), (31, 36), (7, 7), (40, 3)):
        assert abs(pe_cosine(m, n, 32) - np.mean(np.cos((m - n) * w))) < ATOL
    assert abs(pe_cosine(3, 10, 32) - pe_cosine(25, 32, 32)) < ATOL
    assert abs(pe_cosine(10, 3, 32) - pe_cosine(3, 10, 32)) < ATOL  # 对 m − n 对称，分不出前后
    assert abs(pe_cosine(6, 6, 32) - 1) < ATOL
    assert abs(pe_cosine(0, 4, 4, 100.0) - (math.cos(4) + math.cos(0.4)) / 2) < ATOL
    # 守卫的两侧：位置 0 能过（上面），-1 和 1.5 报错，和 abs-position.ts 的 apPE 报一样的话
    for bad in (-1, 1.5):
        with pytest.raises(ValueError, match=f'the position must be a non-negative integer, got {bad}'):
            pe_cosine(bad, 0, 32)
        with pytest.raises(ValueError, match=f'the position must be a non-negative integer, got {bad}'):
            pe_cosine(0, bad, 32)


def test_projected_cosine_keeps_only_delta_for_matrices_that_commute_with_the_rotations_and_not_in_general():
    eye = np.eye(32)
    for m, n in ((0, 5), (12, 30)):
        assert abs(projected_cosine(m, n, eye, eye, 32) - pe_cosine(m, n, 32)) < ATOL
    # d 和 base 也换一次：d = 4、b = 100、投影是单位阵时等于 (cos 4 + cos 0.4)/2，因为 ω = 1、0.1
    assert abs(projected_cosine(0, 4, np.eye(4), np.eye(4), 4, 100.0) - (math.cos(4) + math.cos(0.4)) / 2) < ATOL
    # 按对分块、每块是 a·I + b·J（缩放加旋转）的矩阵和每个 M_Δ 都可交换：分数仍只看 m − n
    a = np.linspace(0.5, 2.0, 16)
    b = np.linspace(-0.3, 0.4, 16)
    A = np.zeros((32, 32))
    A[0::2, 0::2], A[0::2, 1::2], A[1::2, 0::2], A[1::2, 1::2] = np.diag(a), np.diag(b), np.diag(-b), np.diag(a)
    np.testing.assert_allclose(A @ offset_matrix(7, 32), offset_matrix(7, 32) @ A, rtol=0, atol=ATOL)
    assert abs(projected_cosine(2, 9, A, eye, 32) - projected_cosine(20, 27, A, eye, 32)) < ATOL
    # 随机投影：同一个偏移，换一个 m 余弦就变
    wq, wk = projections()
    assert abs(projected_cosine(0, 12, wq, wk, 32) - projected_cosine(8, 20, wq, wk, 32)) > 0.1
    # q 乘的是 W_Q、k 乘的是 W_K：对调以后不一样
    assert abs(projected_cosine(8, 20, wq, wk, 32) - projected_cosine(8, 20, wk, wq, 32)) > 0.01
    with pytest.raises(ValueError, match='the position must be a non-negative integer, got -2'):
        projected_cosine(-2, 0, wq, wk, 32)
    with pytest.raises(ValueError, match='the position must be a non-negative integer, got -2'):
        projected_cosine(0, -2, wq, wk, 32)


def test_learned_lookup_reads_rows_and_rejects_positions_past_the_table():
    table = np.arange(12.0).reshape(4, 3)
    assert learned_lookup(table, [0, 3]).tolist() == [[0, 1, 2], [9, 10, 11]]
    assert learned_lookup(table, np.array([[1], [2]])).shape == (2, 1, 3)
    assert learned_lookup(table, []).shape == (0, 3)
    # 表的最后一行能读，再往后一行报错，而不是裁到最后一行
    with pytest.raises(IndexError, match=r'positions must be in \[0, 3\], got 0 to 4'):
        learned_lookup(table, [0, 4])
    with pytest.raises(IndexError, match=r'positions must be in \[0, 3\], got -1 to 2'):
        learned_lookup(table, [-1, 2])
    with pytest.raises(ValueError, match='positions must be integers, got dtype float64'):
        learned_lookup(table, [1.0])


def test_projections_are_identity_plus_eps_times_centred_mulberry32_draws_wq_first_by_rows():
    r = mulberry32(2)
    u = [r() for _ in range(2 * 32 * 32)]
    wq, wk = projections()
    assert wq.shape == wk.shape == (32, 32)
    assert wq[0, 0] == 1 + 0.2 * (2 * u[0] - 1)
    assert wq[0, 1] == 0.2 * (2 * u[1] - 1)
    assert wq[1, 0] == 0.2 * (2 * u[32] - 1)
    assert wk[0, 0] == 1 + 0.2 * (2 * u[1024] - 1)
    assert wk[2, 5] == 0.2 * (2 * u[1024 + 69] - 1)
    i4, k4 = projections(4, 7, 0.0)
    assert i4.tolist() == np.eye(4).tolist() and k4.tolist() == np.eye(4).tolist()
    assert projections(2, 3, 1.0)[0][0, 0] == 2 * mulberry32(3)()
    # 和 abs-position.ts 的 apProjections 报一样的话（NaN、Infinity 照 TS 的写法）
    for bad, shown in ((-0.1, '-0.1'), (math.nan, 'NaN'), (math.inf, 'Infinity')):
        with pytest.raises(ValueError, match=f'^the perturbation size must be a non-negative finite number, got {shown}$'):
            projections(32, 2, bad)
    with pytest.raises(ValueError, match='d must be a positive even integer, got 3'):
        projections(3)


def test_figure_readouts_equal_the_typescript_ones():
    off = [figure_readouts(0, m) for m in range(32)]
    on = [figure_readouts(1, m) for m in range(32)]
    assert all((r['c0'], r['top'], r['gap'], r['sq']) == ('1.000', 0, '0.000', '16.000') for r in off)
    assert [r['c0'] for r in on] == C0
    assert [r['top'] for r in on] == TOP
    assert [r['gap'] for r in on] == GAP
    assert (off[3]['name'], off[3]['key'], on[3]['name'], on[3]['key'], on[3]['m']) == ('不投影', 'dot', '随机投影', 'proj', 3)
    # 和 TS 一样，1.0 就是 1
    assert figure_readouts(1.0, 3) == on[3]
    # 不投影时每个 m 的曲线都一样：cos(Δ·ω_i) 对 16 对的平均
    w = omega(32, 1e4)
    for m in (0, 8, 31):
        np.testing.assert_allclose(figure_curve(0, m), [np.mean(np.cos(k * w)) for k in range(64)], rtol=0, atol=ATOL)
    # 没有读数挨着四舍五入的中点，最高点也没有几乎一样高的第二名
    worst, margin = 1.0, math.inf
    for m in range(32):
        c, ref = figure_curve(1, m), figure_curve(1, 0)
        gap = max(abs(x - y) for x, y in zip(c, ref))
        worst = min(worst, abs((c[0] * 1000) % 1 - 0.5), abs((gap * 1000) % 1 - 0.5))
        s = sorted(c, reverse=True)
        margin = min(margin, s[0] - s[1])
    assert worst > 0.03
    assert margin > 5e-5


def test_figure_guards_on_both_sides():
    assert len(figure_curve(1, 31)) == 64
    for bad in (2, -1, 0.5):
        with pytest.raises(ValueError, match=f'the projection switch is 0 or 1, got {bad}'):
            figure_curve(bad, 0)
    for bad in (32, -1, 2.5):
        with pytest.raises(ValueError, match=f'position {bad} out of range'):
            figure_curve(0, bad)
