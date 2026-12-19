from fractions import Fraction
from itertools import product
from math import comb, factorial

import numpy as np
import pytest

from difficulty_curriculum import (
    BATCH,
    HI,
    LO,
    POOLS,
    P_LEVELS,
    BetaPassRate,
    balanced_filter,
    band_keep_prob,
    beta_moment,
    expected_group_var,
    groups_to_send,
    oversample_factor,
    pool_stats,
    zero_adv_prob,
)

PS = [Fraction(k, 10) for k in range(11)]


def enumerate_group(p, G):
    """把一组 G 个回答的 2^G 种结果全部列出来，返回（全对或全错的概率，除以 G 的样本方差的期望），用分数算。"""
    zero, var = Fraction(0), Fraction(0)
    for rs in product((0, 1), repeat=G):
        c = sum(rs)
        prob = p**c * (1 - p) ** (G - c)
        if c in (0, G):
            zero += prob
        m = Fraction(c, G)
        var += prob * sum((r - m) ** 2 for r in rs) / G
    return zero, var


def band_by_enumeration(p, G):
    """把 2^G 种结果逐个过一遍 balanced_filter，留下的概率加起来，用分数算"""
    return sum(p ** sum(rs) * (1 - p) ** (G - sum(rs)) for rs in product((0, 1), repeat=G) if balanced_filter(rs))


def exact_pool(name, G):
    """题库的读数，全部用分数算；平衡过滤按 c/G 和窗口比，两端都算"""
    c = POOLS[name]
    N = sum(c)
    z = sum(ck * (p**G + (1 - p) ** G) for ck, p in zip(c, PS)) / N
    inside = [k for k in range(G + 1) if Fraction(1, 5) <= Fraction(k, G) <= Fraction(4, 5)]
    band = sum(ck * sum(comb(G, k) * p**k * (1 - p) ** (G - k) for k in inside) for ck, p in zip(c, PS)) / N
    var = sum(ck * p * (1 - p) * Fraction(G - 1, G) for ck, p in zip(c, PS)) / N
    return z, band, var


def test_the_zero_advantage_probability_matches_enumerating_every_group():
    for G in range(1, 7):
        for p in (Fraction(0), Fraction(1, 10), Fraction(3, 10), Fraction(1, 2), Fraction(4, 5), Fraction(1)):
            zero, var = enumerate_group(p, G)
            assert zero_adv_prob(float(p), G) == pytest.approx(float(zero), abs=1e-15)
            assert expected_group_var(float(p), G) == pytest.approx(float(var), abs=1e-15)
    # p 和 1 − p 一样；只算全对或只算全错时 0.2 和 0.8 就不一样
    assert zero_adv_prob(0.2, 4) == pytest.approx(0.4112, abs=1e-15)
    assert zero_adv_prob(0.8, 4) == pytest.approx(0.4112, abs=1e-15)
    assert zero_adv_prob(0.5, 8) == pytest.approx(2 / 256, abs=1e-15)
    assert zero_adv_prob(0.3, 1) == 1
    assert expected_group_var(0.5, 2) == 0.125


@pytest.mark.parametrize("G", [0, -1, 2.5, True])
def test_the_group_size_is_a_positive_integer(G):
    with pytest.raises(ValueError):
        zero_adv_prob(0.5, G)
    with pytest.raises(ValueError):
        expected_group_var(0.5, G)


def test_the_oversampling_factor_is_the_mean_of_a_geometric_count_and_all_flat_groups_are_refused():
    assert oversample_factor(0) == 1
    assert oversample_factor(0.5) == 2
    assert oversample_factor(Fraction(3, 4)) == 4
    for z in (1, 1.2, -0.1):
        with pytest.raises(ValueError):
            oversample_factor(z)
    # 几何分布的期望：Σ n·z^(n−1)·(1 − z)，z = 1/2 时前 200 项已经和 2 差不到 1e-12
    z = Fraction(1, 2)
    assert float(sum(n * z ** (n - 1) * (1 - z) for n in range(1, 201))) == pytest.approx(2, abs=1e-12)


def test_sending_rounds_up_to_whole_groups_without_pushing_a_whole_number_up():
    assert groups_to_send(16, 0.5) == 32
    assert groups_to_send(16, Fraction(7, 10)) == 54
    assert groups_to_send(16, 0.7) == 54
    # 16/(1 − 0.9) 在浮点数里比 160 大一点
    assert 16 * oversample_factor(0.9) > 160
    assert groups_to_send(16, 0.9) == 160
    assert groups_to_send(16, 0.305) == 24
    assert groups_to_send(10, 0.5) == 20


def test_a_seeded_dynamic_sampling_run_draws_about_b_over_one_minus_z_groups():
    # 从均匀的题库里随机抽题、每题采 8 个回答，直到凑满 16 个有效组；2000 个 batch 平均采的组数接近 16/(1 − 0.305) ≈ 23.02
    rng = np.random.default_rng(0)
    w = np.asarray(POOLS["uniform"], dtype=float) / 110
    totals = []
    for _ in range(2000):
        kept = drawn = 0
        while kept < 16:
            p = P_LEVELS[rng.choice(11, p=w)]
            c = rng.binomial(8, p)
            drawn += 1
            kept += 0 < c < 8
        totals.append(drawn)
    assert 22.5 < np.mean(totals) < 23.5
    assert pool_stats("uniform", 8)["fill"] == pytest.approx(23.02, abs=0.005)


def test_balanced_filtering_keeps_a_group_whose_pass_rate_is_in_the_window_both_ends_included():
    assert (LO, HI) == (0.2, 0.8)
    # G = 10：答对 2 个和 8 个正好在两端，留下；1 个和 9 个扔掉
    assert [balanced_filter([1] * c + [0] * (10 - c)) for c in range(11)] == [False, False] + [True] * 7 + [False, False]
    # G = 8：0.25 到 0.75 留下，0.125 和 0.875 扔掉
    assert [balanced_filter([1] * c + [0] * (8 - c)) for c in range(9)] == [False, False, True, True, True, True, True, False, False]
    # 两端都算，窗口取 [0, 1] 时什么都不扔
    assert all(balanced_filter([1] * c + [0] * (4 - c), lo=0, hi=1) for c in range(5))
    # lo、hi 取在 0 和 1 里面一点，就是 DAPO 的 Dynamic Sampling：只扔全对和全错
    assert [balanced_filter([1] * c + [0] * (4 - c), lo=0.01, hi=0.99) for c in range(5)] == [False, True, True, True, False]


def test_the_band_probability_is_the_binomial_mass_inside_the_window():
    for G in (2, 4, 5, 8, 10):
        for p in (Fraction(0), Fraction(1, 10), Fraction(1, 2), Fraction(7, 10), Fraction(1)):
            assert band_keep_prob(float(p), G) == pytest.approx(float(band_by_enumeration(p, G)), abs=1e-14)
    assert band_keep_prob(0.5, 10) == pytest.approx(1 - 2 * (1 + 10) / 1024, abs=1e-15)
    # G = 2、4 时窗口留下的正好是有对有错的组
    for G in (2, 4):
        assert band_keep_prob(P_LEVELS, G) == pytest.approx(1 - zero_adv_prob(P_LEVELS, G), abs=1e-14)
    assert band_keep_prob(0.5, 16, lo=0.4, hi=0.6) == pytest.approx(sum(comb(16, k) for k in (7, 8, 9)) / 2**16, abs=1e-15)
    with pytest.raises(ValueError):
        band_keep_prob(0.5, 0)


@pytest.mark.parametrize("name", ["hard", "uniform", "easy"])
@pytest.mark.parametrize("G", [2, 4, 8, 16, 32])
def test_the_pool_readouts_are_the_exact_weighted_means(name, G):
    z, band, var = exact_pool(name, G)
    st = pool_stats(name, G)
    assert st["zero"] == pytest.approx(float(z), abs=1e-14)
    assert st["factor"] == pytest.approx(float(1 / (1 - z)), abs=1e-12)
    assert st["fill"] == pytest.approx(float(BATCH / (1 - z)), abs=1e-11)
    assert st["send"] == -(-BATCH * z.denominator // (z.denominator - z.numerator))
    assert st["band"] == pytest.approx(float(band), abs=1e-14)
    assert st["band_factor"] == pytest.approx(float(1 / band), abs=1e-11)
    assert st["var"] == pytest.approx(float(var), abs=1e-14)
    # G 再大，零优势的比例也降不到 p = 0 和 p = 1 两档的题占的比例以下
    assert st["zero"] > (POOLS[name][0] + POOLS[name][10]) / 110


def test_the_readouts_match_the_figure():
    def show(name, G):
        st = pool_stats(name, G)
        return [f"{st['zero']:.3f}", f"{st['factor']:.2f}", f"{st['fill']:.2f}", st["send"], f"{st['var']:.3f}", f"{st['band']:.3f}", f"{st['band_factor']:.2f}"]

    st = pool_stats("uniform", 8, B=10)
    assert st["fill"] == pytest.approx(10 * st["factor"], abs=1e-12)
    assert st["send"] == 15
    assert show("uniform", 8) == ["0.305", "1.44", "23.02", 24, "0.131", "0.505", "1.98"]
    assert show("hard", 2) == ["0.752", "4.04", "64.56", 65, "0.062", "0.248", "4.04"]
    assert show("hard", 32) == ["0.315", "1.46", "23.36", 24, "0.120", "0.424", "2.36"]
    assert show("easy", 8) == ["0.505", "2.02", "32.31", 33, "0.089", "0.323", "3.10"]
    assert show("easy", 32) == ["0.381", "1.61", "25.83", 26, "0.098", "0.312", "3.20"]
    assert [f"{pool_stats('uniform', G)['band']:.3f}" for G in (2, 4, 8, 16, 32)] == ["0.300", "0.539", "0.505", "0.481", "0.523"]
    assert exact_pool("uniform", 2)[0] == Fraction(7, 10)
    assert [sum(c) for c in POOLS.values()] == [110, 110, 110]


def beta_fn(a, b):
    return Fraction(factorial(a - 1) * factorial(b - 1), factorial(a + b - 1))


def test_the_beta_moment_is_a_ratio_of_beta_functions():
    for a, b, G in [(1, 1, 2), (1, 1, 8), (5, 5, 8), (9, 1, 8), (4, 6, 3)]:
        assert beta_moment(a, b, G) == pytest.approx(float(beta_fn(a + G, b) / beta_fn(a, b)), abs=1e-15)
    assert beta_moment(1, 1, 8) == pytest.approx(1 / 9, abs=1e-15)


def test_an_update_adds_the_successes_to_alpha_and_the_failures_to_beta():
    est = BetaPassRate(3)
    est.update(0, 3, 8)
    est.update(0, 0, 8)
    est.update(2, 8, 8)
    assert est.a.tolist() == [4.0, 1.0, 9.0]
    assert est.b.tolist() == [14.0, 1.0, 1.0]
    for bad in (-1, 9):
        with pytest.raises(ValueError):
            est.update(1, bad, 8)
    assert BetaPassRate(2, a0=2, b0=3).a.tolist() == [2.0, 2.0]
    assert BetaPassRate(2, a0=2, b0=3).b.tolist() == [3.0, 3.0]


def test_the_posterior_mixed_probability_and_the_selection():
    est = BetaPassRate(5)
    est.update(0, 8, 8)
    est.update(1, 4, 8)
    est.update(2, 0, 8)
    mixed = est.mixed_prob(8)
    exact = [1 - beta_fn(a + 8, b) / beta_fn(a, b) - beta_fn(b + 8, a) / beta_fn(a, b) for a, b in [(9, 1), (5, 5), (1, 9), (1, 1), (1, 1)]]
    assert mixed == pytest.approx([float(x) for x in exact], abs=1e-14)
    assert mixed[3] == pytest.approx(7 / 9, abs=1e-15)
    # Beta(1, 1) 和 Beta(5, 5) 的均值都是 1/2，见过一半对一半错的题有对有错的概率更高
    assert mixed[1] > mixed[3]
    assert est.select(2, 8) == [1, 3]
    assert est.select(5, 8) == [1, 3, 4, 0, 2]
    # 一组只有 1 个回答时永远是全对或全错
    assert est.mixed_prob(1) == pytest.approx([0] * 5, abs=1e-15)
    # G = 2 时，没见过的题是 1/3
    assert est.mixed_prob(2)[3] == pytest.approx(1 / 3, abs=1e-15)
    with pytest.raises(ValueError):
        est.mixed_prob(0)
