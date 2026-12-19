import numpy as np
import pytest

from scaling_laws import (
    BUDGETS,
    GRID,
    chinchilla_loss,
    compute_optimal,
    figure_readouts,
    fit_power_law,
    isoflop_minimum,
    isoflop_points,
    toy_params,
)

SLIDER = [round(0.15 + 0.05 * i, 2) for i in range(8)]


def grid_optimum(c, e, a, b, alpha, beta):
    """在 C = 6ND 上对 log10 N 做细网格搜索（步长 1e-4），返回 loss 最低的 log10 N。"""
    x = np.arange(5, 13, 1e-4)
    n = 10**x
    return x[np.argmin(chinchilla_loss(n, c / (6 * n), e, a, b, alpha, beta))]


def test_toy_terms_are_half_at_the_reference_point():
    for alpha, beta in [(0.3, 0.3), (0.15, 0.5), (0.5, 0.2)]:
        e, a, b = toy_params(alpha, beta)
        assert chinchilla_loss(1e9, 1e10, e, a, b, alpha, beta) == pytest.approx(3, abs=1e-12)
    e, a, b = toy_params(0.3, 0.4)
    # 参数量大 10 倍，参数那一项乘上 10^(−0.3)；数据量大 10 倍，数据那一项乘上 10^(−0.4)
    assert chinchilla_loss(1e10, 1e10, e, a, b, 0.3, 0.4) == pytest.approx(2.5 + 0.5 * 10**-0.3, abs=1e-12)
    assert chinchilla_loss(1e9, 1e11, e, a, b, 0.3, 0.4) == pytest.approx(2.5 + 0.5 * 10**-0.4, abs=1e-12)


@pytest.mark.parametrize("alpha,beta", [(0.3, 0.3), (0.15, 0.5), (0.5, 0.15), (0.34, 0.28)])
def test_closed_form_spends_the_budget_and_matches_a_grid_search(alpha, beta):
    e, a, b = toy_params(alpha, beta)
    for c in BUDGETS:
        n, d = compute_optimal(c, a, b, alpha, beta)
        assert 6 * n * d == pytest.approx(c, rel=1e-12)
        # 一阶条件：两项对 log N 的导数大小相等
        assert alpha * a / n**alpha == pytest.approx(beta * b / d**beta, rel=1e-10)
        assert np.log10(n) == pytest.approx(grid_optimum(c, e, a, b, alpha, beta), abs=2e-4)


def test_exponents_of_the_closed_form():
    e, a, b = toy_params(0.3, 0.3)
    n, d = compute_optimal(6e20, a, b, 0.3, 0.3)
    # α = β：N = (N0/D0)^(1/2) (C/6)^(1/2) = 10^9.5，每参数 10 个 token
    assert np.log10(n) == pytest.approx(9.5, abs=1e-12)
    assert d / n == pytest.approx(10, rel=1e-10)
    # 算力乘上 100，N 和 D 各乘上 100^a 和 100^b
    for alpha, beta in [(0.15, 0.5), (0.5, 0.15), (0.34, 0.28)]:
        e, a, b = toy_params(alpha, beta)
        n1, d1 = compute_optimal(6e19, a, b, alpha, beta)
        n2, d2 = compute_optimal(6e21, a, b, alpha, beta)
        assert np.log10(n2 / n1) / 2 == pytest.approx(beta / (alpha + beta), abs=1e-12)
        assert np.log10(d2 / d1) / 2 == pytest.approx(alpha / (alpha + beta), abs=1e-12)
    # Chinchilla 附录 D.2 的拟合值（α = 0.34、β = 0.28）代入，N 的指数是 0.28/0.62
    n1, _ = compute_optimal(1e21, 406.4, 410.7, 0.34, 0.28)
    n2, _ = compute_optimal(1e23, 406.4, 410.7, 0.34, 0.28)
    assert np.log10(n2 / n1) / 2 == pytest.approx(0.4516, abs=1e-4)


def test_parabola_vertex_in_log_n():
    x = np.array([7.1, 7.4, 7.6, 8.0, 8.3])
    assert isoflop_minimum(x, 3 * (x - 7.7) ** 2 + 2) == pytest.approx(7.7, abs=1e-10)
    with pytest.raises(ValueError):
        isoflop_minimum(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 0.0]))
    # α = β 时 IsoFLOP 曲线在 log N 上左右对称，取点也对称，顶点正好是闭式解
    e, a, b = toy_params(0.3, 0.3)
    for c in BUDGETS:
        log_n, loss = isoflop_points(c, e, a, b, 0.3, 0.3)
        assert isoflop_minimum(log_n, loss) == pytest.approx(np.log10(compute_optimal(c, a, b, 0.3, 0.3)[0]), abs=1e-9)


def test_isoflop_points_sample_the_grid_around_the_lowest_model():
    assert GRID[0] == 6 and GRID[-1] == 12 and len(GRID) == 25
    e, a, b = toy_params(0.3, 0.3)
    log_n, loss = isoflop_points(6e20, e, a, b, 0.3, 0.3)
    assert list(log_n) == [8.75, 9, 9.25, 9.5, 9.75, 10, 10.25]
    # 中间那个模型：N = 10^9.5、D = C/(6N) = 10^10.5
    assert loss[3] == pytest.approx(2 + 10**-0.15, abs=1e-12)
    assert loss[3] == loss.min()
    # 顶点的 log N 是 log(C/6)/2 − 1/2：最低的格点离网格的两头正好 3 格时还能取，再近一格就报错
    assert isoflop_points(6 * 10**14.5, e, a, b, 0.3, 0.3)[0][0] == 6
    assert isoflop_points(6 * 10**23.5, e, a, b, 0.3, 0.3)[0][-1] == 12
    for c in [6e14, 6e24]:
        with pytest.raises(ValueError):
            isoflop_points(c, e, a, b, 0.3, 0.3)


def test_vertex_is_off_when_the_curve_is_lopsided_but_the_slope_is_not():
    e, a, b = toy_params(0.15, 0.5)
    r = figure_readouts(0.15, 0.5)
    closed = np.array([np.log10(compute_optimal(c, a, b, 0.15, 0.5)[0]) for c in BUDGETS])
    # 抛物线拟合不对称的曲线，四个顶点都偏小 0.054 到 0.057 个数量级，偏得差不多，斜率几乎不变
    assert np.allclose(r["log_n"] - closed, -0.0556, rtol=0, atol=0.002)
    assert r["slope"] == pytest.approx(0.7681, abs=1e-4)
    assert r["a"] == pytest.approx(0.7692, abs=1e-4)
    for alpha in SLIDER:
        for beta in SLIDER:
            assert abs(figure_readouts(alpha, beta)["slope"] - beta / (alpha + beta)) < 0.0012


def test_power_law_fit_in_log_space():
    x = np.logspace(18, 22, 9)
    k, p = fit_power_law(x, 3 * x**-0.25 + 1.7, offset=1.7)
    assert k == pytest.approx(3, rel=1e-9)
    assert p == pytest.approx(-0.25, abs=1e-12)
    # 不减掉 E，拟合出来的指数差得远
    assert abs(fit_power_law(x, 3 * x**-0.25 + 1.7)[1] + 0.25) > 0.1
    # 算力最优那条线上，loss − E 正比于 C^(−αβ/(α+β))
    c = np.logspace(19, 25, 7)
    loss = [chinchilla_loss(*compute_optimal(ci, 406.4, 410.7, 0.34, 0.28), 1.69, 406.4, 410.7, 0.34, 0.28) for ci in c]
    assert fit_power_law(c, loss, offset=1.69)[1] == pytest.approx(-0.34 * 0.28 / 0.62, abs=1e-10)


def test_the_page_readouts():
    r = figure_readouts(0.3, 0.3)
    assert r["slope"] == pytest.approx(0.5, abs=1e-12)
    assert np.allclose(r["tpp"], 10, rtol=1e-9)
    assert np.allclose(r["log_n"], [8.5, 9, 9.5, 10], rtol=0, atol=1e-10)
    r = figure_readouts(0.15, 0.5)
    assert [f"{t:.3g}" for t in r["tpp"]] == ["1.8e+03", "524", "153", "44.3"]
    assert round(r["tpp"][0]) == 1799
    assert f"{r['slope']:.3f} {r['a']:.3f}" == "0.768 0.769"
    r = figure_readouts(0.5, 0.15)
    assert [f"{t:.3g}" for t in r["tpp"]] == ["0.0556", "0.191", "0.655", "2.26"]
    assert f"{r['slope']:.3f} {r['a']:.3f}" == "0.232 0.231"
    r = figure_readouts(0.3, 0.4)
    assert [f"{t:.3g}" for t in r["tpp"]] == ["34.1", "24.4", "17.7", "12.7"]
