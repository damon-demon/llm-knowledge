import numpy as np
import pytest

from reward_hacking import bon_kl, bon_kl_exact, bon_kl_mc, gold_bon, gold_rl, peak_bon, peak_rl


def test_the_page_example():
    # 本页计算题：n = 16、1000、60000；Gao 等的 BoN 实验做到 n = 60000，KL 约 10 nats
    np.testing.assert_allclose(bon_kl([1, 16, 1000, 60000]), [0.0, 1.8351, 5.9088, 10.0021], atol=1e-4)
    # KL = 4 至少要 n = 148：147 时 3.997，148 时 4.004（也是「图示」里较大一档 BoN 的读数）
    assert bon_kl(147) < 4 <= bon_kl(148)
    # 本页「图示」的读数和对比题：α = 1 时，BoN β = 0.3、RL β = 0.6 和 0.5 的峰值
    np.testing.assert_allclose(peak_bon(1.0, 0.3), (5 / 3, 5 / 6))
    np.testing.assert_allclose(peak_rl(1.0, 0.6), (1.9477, 1.1686), atol=1e-4)
    np.testing.assert_allclose(peak_rl(1.0, 0.5), (np.e, np.e / 2))


def test_monte_carlo_matches_the_closed_form():
    rng = np.random.default_rng(0)
    for n in (2, 4, 16):
        assert bon_kl_mc(n, 200_000, rng) == pytest.approx(bon_kl(n), abs=0.01)


def test_on_a_fine_grid_the_exact_kl_approaches_the_closed_form_and_never_exceeds_it():
    for n in (2, 16, 64):
        fine = bon_kl_exact(np.full(100_000, 1e-5), n)
        assert fine == pytest.approx(bon_kl(n), abs=1e-3)
        assert fine <= bon_kl(n) + 1e-12
        # 只有 4 个回答时严格小于闭式解；KL 也不会超过 log 4，n = 16 时闭式解已经是 1.84 > log 4 ≈ 1.39
        coarse = bon_kl_exact(np.full(4, 0.25), n)
        assert coarse < bon_kl(n)
        assert coarse <= np.log(4) + 1e-12
    # 不对称的分布：低分回答占 0.9。best-of-2 选中高分回答的概率是 1 − 0.9² = 0.19，KL ≈ 0.0366；worst-of-2 会得到 0.0713
    assert bon_kl_exact(np.array([0.9, 0.1]), 2) == pytest.approx(0.81 * np.log(0.81 / 0.9) + 0.19 * np.log(0.19 / 0.1))
    assert bon_kl_exact(np.array([0.9, 0.1]), 2) == pytest.approx(0.0366, abs=1e-4)


def test_answers_with_zero_probability_are_skipped():
    p = np.array([0.5, 0.0, 0.5])
    assert np.isfinite(bon_kl_exact(p, 4))
    assert bon_kl_exact(p, 4) == pytest.approx(bon_kl_exact(np.array([0.5, 0.5]), 4))


def test_gold_rises_then_falls_and_the_peak_is_where_it_says():
    d = np.linspace(0, 6, 60_001)
    for gold, peak, beta in ((gold_bon, peak_bon, 0.3), (gold_rl, peak_rl, 0.6)):
        r = gold(d, 1.0, beta)
        d_star, r_star = peak(1.0, beta)
        assert d[np.argmax(r)] == pytest.approx(d_star, abs=1e-3)
        assert r.max() == pytest.approx(r_star, abs=1e-6)
        assert r[0] == 0 and r[-1] < r_star


def test_rl_form_is_zero_and_finite_at_the_origin():
    r = gold_rl(np.array([0.0, 1e-9, 1.0]), 1.0, 0.5)
    assert np.all(np.isfinite(r))
    assert r[0] == 0 and r[2] == pytest.approx(1.0)


def test_a_smaller_beta_peaks_later_and_higher():
    for peak, betas in ((peak_bon, (0.5, 0.4, 0.3, 0.25, 0.2)), (peak_rl, (0.8, 0.7, 0.6, 0.55, 0.5))):
        d, r = np.array([peak(1.0, b) for b in betas]).T
        assert np.all(np.diff(d) > 0) and np.all(np.diff(r) > 0)
