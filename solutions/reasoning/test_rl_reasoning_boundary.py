from math import comb

import pytest

from rl_reasoning_boundary import crossing, pass_at_k, pass_at_k_plugin, pass_curve, sharpen

# 和 src/lib/pass-at-k.ts 的 PK_BASE 一样：12 道题，最后两道底座从来解不出
BASE = [0.95, 0.8, 0.6, 0.4, 0.25, 0.15, 0.08, 0.04, 0.02, 0.01, 0.0, 0.0]


def test_k_equal_one_gives_the_fraction_correct():
    for n, c in [(10, 3), (200, 7), (5, 5), (1, 0)]:
        assert pass_at_k(n, c, 1) == pytest.approx(c / n)


def test_no_correct_sample_gives_zero_and_too_few_wrong_ones_give_one():
    assert pass_at_k(10, 0, 5) == 0.0
    assert pass_at_k(10, 3, 8) == 1.0  # 只有 7 个错的，挑 8 个一定有对的
    assert pass_at_k(10, 3, 7) < 1.0


def test_the_product_form_equals_the_binomial_formula():
    for n in range(1, 31):
        for c in range(n + 1):
            for k in range(1, n + 1):
                exact = 1 - comb(n - c, k) / comb(n, k)
                assert pass_at_k(n, c, k) == pytest.approx(exact, abs=1e-12), (n, c, k)


def test_large_n_does_not_overflow():
    # n = 200、k = 100 时 C(200, 100) 约 9e58，连乘形式不用算它
    assert pass_at_k(200, 7, 100) == pytest.approx(1 - comb(193, 100) / comb(200, 100), rel=1e-12)


def test_the_estimator_is_unbiased_and_the_plug_in_one_is_biased_low():
    n, k, p = 10, 4, 0.3
    weights = [comb(n, c) * p**c * (1 - p) ** (n - c) for c in range(n + 1)]
    unbiased = sum(w * pass_at_k(n, c, k) for c, w in enumerate(weights))
    plugin = sum(w * pass_at_k_plugin(n, c, k) for c, w in enumerate(weights))
    truth = 1 - (1 - p) ** k
    assert unbiased == pytest.approx(truth, abs=1e-12)
    assert plugin < truth - 0.05


def test_the_worked_example_of_the_page():
    assert pass_at_k(10, 3, 5) == pytest.approx(1 - 21 / 252)
    assert round(pass_at_k(10, 3, 5), 3) == 0.917
    assert round(pass_at_k_plugin(10, 3, 5), 3) == 0.832


def test_sharpening_moves_problems_by_their_evidence_and_never_lifts_p_zero():
    rl = sharpen(BASE, 1.5)
    assert all(q > p for p, q in zip(BASE[:6], rl[:6]))
    assert all(q < p for p, q in zip(BASE[6:10], rl[6:10]))  # 证据不到一半：p < 1 − 2^(−1/8) ≈ 0.083，0.08 也在内
    assert rl[10:] == [0.0, 0.0]
    lifted = sharpen(BASE, 1.5, rescue=True)
    assert all(q > p for p, q in zip(BASE[:10], lifted[:10]))
    assert lifted[10:] == [0.0, 0.0]
    assert sharpen(BASE, 0.0) == pytest.approx(BASE)


def test_the_curves_cross_where_the_page_says():
    rl = sharpen(BASE, 1.5)
    assert round(pass_curve(BASE, 1), 3) == 0.275
    assert round(pass_curve(rl, 1), 3) == 0.370
    assert round(pass_curve(BASE, 64), 3) == 0.760
    assert round(pass_curve(rl, 64), 3) == 0.689
    k = crossing(BASE, rl)
    assert round(k, 1) == 8.1
    assert pass_curve(rl, k) == pytest.approx(pass_curve(BASE, k), abs=1e-9)
    assert pass_curve(rl, 8) > pass_curve(BASE, 8) and pass_curve(rl, 9) < pass_curve(BASE, 9)
    assert round(crossing(BASE, sharpen(BASE, 3.0)), 1) == 7.6
    assert round(crossing(BASE, sharpen(BASE, 1.5, group=16))) == 17  # 阈值由组大小决定


def test_no_crossing_without_sharpening_or_when_zero_success_problems_are_lifted():
    assert crossing(BASE, sharpen(BASE, 0.0)) is None
    assert crossing(BASE, sharpen(BASE, 1.5, rescue=True)) is None
    # 两条曲线最后都趋于底座解得出的题占的比例
    assert pass_curve(sharpen(BASE, 1.5, rescue=True), 1024) == pytest.approx(10 / 12, abs=1e-3)
