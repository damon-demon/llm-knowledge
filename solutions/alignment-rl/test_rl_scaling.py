import numpy as np
import pytest

from rl_scaling import fit_given_a, fit_power_law, fit_scaling_curve, scaling_curve

# 本页「图示」里 recipe 甲的初始值和对照的 recipe 乙（示意）
A, B, C_MID, R0 = 0.65, 1.5, 10**3.5, 0.2
REF = (0.55, 2.0, 1000.0)
GRID = np.arange(0.45, 1.0, 0.005)
C_FIT = np.geomspace(1500, 50000, 16)  # 和 ScaleRL 一样，从约 1.5k GPU 小时拟合到 50k


def noisy(c, seed, sigma=0.005):
    return scaling_curve(c, A, B, C_MID, R0) + np.random.default_rng(seed).normal(0, sigma, c.size)


def test_the_page_example():
    # 起点 R0，C_mid 处拿到一半的提升，算力很大时趋于 A
    assert scaling_curve(1e-6, A, B, C_MID, R0) == pytest.approx(R0)
    assert scaling_curve(C_MID, A, B, C_MID, R0) == pytest.approx((A + R0) / 2)
    assert scaling_curve(1e12, A, B, C_MID, R0) == pytest.approx(A, abs=1e-6)
    # 本页「图示」的读数和对比题：1k、10k、100k GPU 小时时两条 recipe 的通过率
    got = [scaling_curve(c, A, B, C_MID, R0) for c in (1e3, 1e4, 1e5)]
    ref = [scaling_curve(c, *REF, R0) for c in (1e3, 1e4, 1e5)]
    np.testing.assert_allclose(got, [0.2679, 0.5821, 0.6475], atol=1e-4)
    np.testing.assert_allclose(ref, [0.375, 0.5465, 0.5500], atol=1e-4)
    # 「推导」一节：中点处对 ln C 的斜率是 B·(A − R0)/4 = 0.16875
    h = 1e-5
    up, down = scaling_curve(C_MID * np.exp(h), A, B, C_MID, R0), scaling_curve(C_MID * np.exp(-h), A, B, C_MID, R0)
    assert (up - down) / (2 * h) == pytest.approx(B * (A - R0) / 4)


def test_with_the_right_a_the_line_gives_back_b_and_c_mid():
    r = scaling_curve(C_FIT, A, B, C_MID, R0)
    b, c_mid = fit_given_a(C_FIT, r, A, R0)
    assert b == pytest.approx(B)
    assert c_mid == pytest.approx(C_MID)


def test_a_fit_up_to_50k_extrapolates_to_100k():
    a, b, c_mid = fit_scaling_curve(C_FIT, noisy(C_FIT, seed=0), R0, GRID)
    assert a == pytest.approx(A, abs=0.01)
    truth = scaling_curve(1e5, A, B, C_MID, R0)
    assert scaling_curve(1e5, a, b, c_mid, R0) == pytest.approx(truth, abs=0.01)


def test_points_before_c_mid_do_not_pin_down_the_asymptote():
    early = np.geomspace(100, 2000, 12)  # 都在 C_mid ≈ 3.2k 之前
    a_early = [fit_scaling_curve(early, noisy(early, seed), R0, GRID)[0] for seed in range(10)]
    a_full = [fit_scaling_curve(C_FIT, noisy(C_FIT, seed), R0, GRID)[0] for seed in range(10)]
    # 同样的噪声：只用前段时 A 撞到网格的两端（0.45 和 0.995），用到 50k 时都在 0.65 附近
    assert max(a_early) - min(a_early) > 0.3
    assert min(a_early) == pytest.approx(GRID[0]) and max(a_early) == pytest.approx(GRID[-1])
    assert max(a_full) - min(a_full) <= 0.02


def test_points_not_above_r0_are_skipped():
    c = np.geomspace(100, 50000, 20)
    r = scaling_curve(c, A, B, C_MID, R0)
    r[0] = R0 - 0.01  # 起步时带噪声，比 R0 还低
    a, b, c_mid = fit_scaling_curve(c, r, R0, GRID)
    assert np.isfinite([a, b, c_mid]).all()
    assert a == pytest.approx(A, abs=0.01)


def test_a_power_law_on_the_same_points_overestimates_the_ceiling():
    r = scaling_curve(C_FIT, A, B, C_MID, R0)
    a_sig = fit_scaling_curve(C_FIT, r, R0, GRID)[0]
    a_pow, b_pow, _ = fit_power_law(C_FIT, r, GRID)
    assert a_sig == pytest.approx(A, abs=1e-9)
    assert a_pow > A + 0.03
    # 幂律对 log C 处处是凹的：只能用更小的 B（约 0.61）和更高的 A（0.70）去贴近 C_mid 附近接近直线的一段
    assert a_pow == pytest.approx(0.70, abs=1e-9)
    assert b_pow == pytest.approx(0.61, abs=0.005)


def test_far_beyond_c_mid_the_sigmoid_is_a_power_law():
    # C ≫ C_mid 时 R ≈ A − D / C^B，D = (A − R0)·C_mid^B（ScaleRL 附录 A.4）
    d = (A - R0) * C_MID**B
    for c in (100 * C_MID, 1000 * C_MID):
        gap = A - scaling_curve(c, A, B, C_MID, R0)
        assert gap == pytest.approx(d / c**B, rel=2e-3)
