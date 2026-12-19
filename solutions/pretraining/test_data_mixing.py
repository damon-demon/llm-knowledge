import numpy as np
import pytest

from data_mixing import (
    DOREMI_C,
    DOREMI_DOMAINS,
    DOREMI_ETA,
    DOREMI_EXCESS,
    doremi_average,
    doremi_figure,
    doremi_step,
    fit_mixing_law,
    regmix_select,
    simplex_grid,
)


def test_doremi_step_returns_a_distribution():
    w = doremi_step([0.5, 0.3, 0.2], [[0.9, -0.4], [0.1, 0.3, 0.2], [2.0]], eta=1.0, c=1e-3)
    assert w.shape == (3,)
    assert np.all(w >= 0)
    assert w.sum() == pytest.approx(1.0, abs=1e-12)


def test_larger_excess_loss_raises_that_domain_and_lowers_the_others():
    u = np.full(3, 1 / 3)
    w = doremi_step(u, [[0.6, 0.6], [0.0], [0.0, 0.0, 0.0]], eta=1.0, c=0.0)
    e = np.exp(0.6)
    assert w == pytest.approx([e / (e + 2), 1 / (e + 2), 1 / (e + 2)], abs=1e-12)
    assert w[0] > 1 / 3 > w[1]


def test_excess_is_clipped_per_token_before_the_domain_average():
    # (1, −1) 截断成 (1, 0)，λ = 0.5；不截断就是 0，权重不动
    w = doremi_step([0.5, 0.5], [[1.0, -1.0], [0.0, 0.0]], eta=1.0, c=0.0)
    e = np.exp(0.5)
    assert w == pytest.approx([e / (e + 1), 1 / (e + 1)], abs=1e-12)
    assert f"{w[0]:.3f}" == "0.622"  # 页面上写的数


def test_eta_scales_the_exponent():
    w = doremi_step([0.5, 0.5], [[1.0], [0.0]], eta=2.0, c=0.0)
    e = np.exp(2.0)
    assert w == pytest.approx([e / (e + 1), 1 / (e + 1)], abs=1e-12)


def test_no_positive_excess_leaves_the_weights_alone():
    w0 = [0.5, 0.3, 0.2]
    assert doremi_step(w0, [[-0.3, 0.0], [-1.0], [0.0, -0.2]], eta=1.0, c=0.0) == pytest.approx(w0, abs=1e-12)
    u = [1 / 3, 1 / 3, 1 / 3]
    assert doremi_step(u, [[-0.3], [-1.0], [0.0]], eta=1.0, c=0.25) == pytest.approx(u, abs=1e-12)


def test_smoothing_keeps_every_domain_at_least_c_over_k():
    excess = [[30.0], [0.0], [0.0]]
    raw = doremi_step(np.full(3, 1 / 3), excess, eta=1.0, c=0.0)
    assert raw[1] < 1e-12
    w = doremi_step(np.full(3, 1 / 3), excess, eta=1.0, c=0.3)
    assert w.min() >= 0.3 / 3 - 1e-12
    assert w == pytest.approx(0.7 * raw + 0.1, abs=1e-12)


def test_doremi_average_is_the_mean_over_steps_not_the_last_step():
    hist = [[0.5, 0.3, 0.2], [0.2, 0.6, 0.2], [0.2, 0.3, 0.5]]
    assert doremi_average(hist) == pytest.approx([0.3, 0.4, 0.3], abs=1e-12)


def test_figure_readouts_match_the_page():
    # 和 src/lib/doremi.ts、tests/unit/doremi.test.tsx 里的数一样
    assert DOREMI_DOMAINS == ("网页", "代码", "数学")
    assert (DOREMI_ETA, DOREMI_C) == (1.0, 0.1)
    assert len(DOREMI_EXCESS) == 3 and all(len(row) == 3 for row in DOREMI_EXCESS)
    fig = doremi_figure()
    assert fig["lam"] == ["0.350", "0.700", "0.075"]
    assert fig["upd"] == ["0.315", "0.446", "0.239"]
    # 页面「推导」里代入第一轮的中间数：exp(λ) 和它们的总和
    ex = np.exp([float(x) for x in fig["lam"]])
    assert ([f"{x:.3f}" for x in ex], f"{ex.sum():.3f}") == (["1.419", "2.014", "1.078"], "4.511")
    assert fig["rounds"] == [
        ["0.316", "0.435", "0.248"],
        ["0.327", "0.447", "0.227"],
        ["0.344", "0.437", "0.219"],
    ]
    assert fig["mean"] == ["0.329", "0.440", "0.231"]
    # 论文 v4 的 c = 1e-3 时平均权重
    assert doremi_figure(c=1e-3)["mean"] == ["0.326", "0.463", "0.211"]
    # η 用到了：η = 0.5 时（和 tests/unit/doremi.test.tsx 一样）
    half = doremi_figure(eta=0.5)
    assert (half["upd"], half["mean"]) == (["0.327", "0.389", "0.285"], ["0.335", "0.386", "0.279"])
    # 超额 loss 给几轮就跑几轮
    two = doremi_figure(excess=DOREMI_EXCESS[:2])
    assert (len(two["rounds"]), two["mean"]) == (2, ["0.322", "0.441", "0.237"])


def test_simplex_grid_lists_every_mixture_once():
    g = simplex_grid(3, 0.25)
    assert g.shape == (15, 3)
    assert np.allclose(g.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    assert len({tuple(row) for row in g}) == 15
    assert simplex_grid(3, 0.125).shape == (45, 3)
    # k 用到了：2 个领域步长 0.25 是 5 个配比，4 个领域步长 0.5 是 10 个
    assert simplex_grid(2, 0.25).tolist() == [[0.0, 1.0], [0.25, 0.75], [0.5, 0.5], [0.75, 0.25], [1.0, 0.0]]
    assert simplex_grid(4, 0.5).shape == (10, 4)
    with pytest.raises(ValueError, match="does not divide 1"):
        simplex_grid(3, 0.3)


def law(w, a, k, t):
    return a + k * np.exp(np.asarray(w) @ np.asarray(t))


def test_fit_mixing_law_recovers_the_coefficients():
    w = simplex_grid(3, 0.125)
    loss = law(w, 1.2, 0.9, [-0.8, -0.3, 0.0])
    a, k, t = fit_mixing_law(w, loss)
    # a 只在 [0, min L) 的 200 格上搜，步长 min L / 200 ≈ 0.008；k、t 跟着 a 补偿，
    # a 差 0.0033（页面上的数）、k 差 0.0031、t 差 0.0044
    assert a == pytest.approx(1.2, abs=loss.min() / 200)
    assert (f"{loss.min() / 200:.3f}", f"{a - 1.2:.4f}") == ("0.008", "0.0033")
    assert k == pytest.approx(0.9, abs=0.01)
    assert t == pytest.approx([-0.8, -0.3, 0.0], abs=0.01)
    # 在没参与拟合的配比上（步长 0.05 的 231 个），预测差不到 10⁻³，是 1.9×10⁻⁴（页面上的数）
    u = simplex_grid(3, 0.05)
    gap = np.abs(law(u, a, k, t) - law(u, 1.2, 0.9, [-0.8, -0.3, 0.0])).max()
    assert len(u) == 231 and gap < 1e-3
    assert f"{gap:.1e}" == "1.9e-04"
    # grid 用到了：只有 1 格时 a 只能是 0；10 格时步长 min L / 10，选中的是 0.7·min L ≈ 1.12 那一格
    assert fit_mixing_law(w, loss, grid=1)[0] == 0.0
    assert fit_mixing_law(w, loss, grid=10)[0] == pytest.approx(0.7 * loss.min(), abs=1e-12)


def test_fit_mixing_law_fixes_the_last_exponent_at_zero():
    # 比例和为 1，k·exp(Σ t_j w_j) = k·e^{t_K}·exp(Σ (t_j − t_K) w_j)：拟合只能定出后者
    w = simplex_grid(3, 0.125)
    loss = law(w, 1.5, 0.6, [-0.5, 0.2, 0.4])
    a, k, t = fit_mixing_law(w, loss)
    assert t[-1] == 0.0
    assert t == pytest.approx([-0.9, -0.2, 0.0], abs=0.01)
    assert k == pytest.approx(0.6 * np.exp(0.4), abs=0.01)
    assert a == pytest.approx(1.5, abs=loss.min() / 200)


def test_regmix_select_picks_the_lowest_predicted_loss():
    m = simplex_grid(3, 0.25)
    truth = lambda x: 2.0 - 0.3 * x[:, 0] + 0.1 * x[:, 1]
    cand = simplex_grid(3, 0.05)
    best, pred = regmix_select(m, truth(m), cand)
    assert pred == pytest.approx(truth(cand), abs=1e-9)
    assert best == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)
    assert pred.min() == pytest.approx(1.7, abs=1e-9)


def test_regmix_select_only_looks_at_the_candidates():
    m = simplex_grid(3, 0.25)
    truth = lambda x: 2.0 - 0.3 * x[:, 0] + 0.1 * x[:, 1]
    cand = np.array([[0.2, 0.2, 0.6], [0.6, 0.3, 0.1], [0.4, 0.0, 0.6]])
    best, pred = regmix_select(m, truth(m), cand)
    assert pred == pytest.approx([1.96, 1.85, 1.88], abs=1e-9)
    assert best == pytest.approx([0.6, 0.3, 0.1], abs=1e-12)
