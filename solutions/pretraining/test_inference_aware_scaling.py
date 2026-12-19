import math

import numpy as np
import pytest

from inference_aware_scaling import (
    D_INF,
    LOSSES,
    TOY_EXP,
    chinchilla_at_loss,
    figure_readouts,
    optimal_with_inference,
    tokens_for_loss,
    total_flops,
)
from scaling_laws import chinchilla_loss, compute_optimal, toy_params

TOY = (*toy_params(TOY_EXP, TOY_EXP), TOY_EXP, TOY_EXP)  # (E, A, B, α, β)
# 2401.00448 v3 §2 用的系数（Chinchilla 的拟合，α、β 取 De Vries 的 0.336、0.283）
SARDANA = (1.69, 406.4, 410.7, 0.336, 0.283)


def n_min(l, e, a, b, alpha, beta):
    return (a / (l - e)) ** (1 / alpha)


def grid_optimum(l, d_inf, e, a, b, alpha, beta):
    """在 N 的下限和 Chinchilla 的 N 之间对 log10 N 做细网格搜索（步长 1e-5），返回总算力最低的 log10 N。"""
    lo = math.log10(n_min(l, e, a, b, alpha, beta))
    hi = math.log10(chinchilla_at_loss(l, e, a, b, alpha, beta)[0])
    x = np.arange(lo + 1e-5, hi, 1e-5)
    n = 10**x
    d = (b / (l - e - a / n**alpha)) ** (1 / beta)
    return x[np.argmin(6 * n * d + 2 * n * d_inf)]


def test_tokens_for_loss_reach_the_loss_and_small_models_cannot():
    for l in LOSSES:
        lower = n_min(l, *TOY)
        for k in [1.5, 3, 10, 100]:
            d = tokens_for_loss(k * lower, l, *TOY)
            assert chinchilla_loss(k * lower, d, *TOY) == pytest.approx(l, abs=1e-12)
        # N 越小要的 token 越多
        assert tokens_for_loss(2 * lower, l, *TOY) > tokens_for_loss(4 * lower, l, *TOY)
        with pytest.raises(ValueError):
            tokens_for_loss(0.999 * lower, l, *TOY)
    # ℓ = 2.5 时下限正好是 10⁹
    assert n_min(2.5, *TOY) == pytest.approx(1e9, rel=1e-12)


def test_training_is_6n_and_inference_2n_per_token():
    assert total_flops(2, 3, 5) == 6 * 2 * 3 + 2 * 2 * 5
    assert total_flops(1e9, 1e10, 0) == 6e19
    assert total_flops(1e9, 0, 1e12) == 2e21


@pytest.mark.parametrize("alpha,beta", [(0.3, 0.3), (0.15, 0.5), (0.5, 0.2)])
def test_without_inference_it_is_the_closed_form_optimum(alpha, beta):
    e, a, b = toy_params(alpha, beta)
    for l in [2.5, 2.8, 3.0]:
        n, d = chinchilla_at_loss(l, e, a, b, alpha, beta)
        assert chinchilla_loss(n, d, e, a, b, alpha, beta) == pytest.approx(l, abs=1e-12)
        n2, _ = compute_optimal(6 * n * d, a, b, alpha, beta)
        assert n2 == pytest.approx(n, rel=1e-10)
        # 参数那一项和数据那一项之比是 β : α
        assert (a / n**alpha) / (b / d**beta) == pytest.approx(beta / alpha, rel=1e-10)
        assert optimal_with_inference(l, 0, e, a, b, alpha, beta) == (n, d)
    n, d = chinchilla_at_loss(2.7, *TOY)
    assert d / n == pytest.approx(10, rel=1e-10)


def test_bisection_finds_the_minimum_of_the_total_cost():
    for l in LOSSES:
        n_chin = chinchilla_at_loss(l, *TOY)[0]
        for d_inf in D_INF[1:]:
            n, d = optimal_with_inference(l, d_inf, *TOY)
            assert abs(math.log10(n) - grid_optimum(l, d_inf, *TOY)) < 2e-5
            assert n_min(l, *TOY) < n < n_chin
            assert chinchilla_loss(n, d, *TOY) == pytest.approx(l, abs=1e-12)
            cost = lambda m: total_flops(m, tokens_for_loss(m, l, *TOY), d_inf)
            assert cost(n) < cost(1.01 * n) and cost(n) < cost(n / 1.01)


def test_more_inference_means_smaller_and_longer():
    for l in LOSSES:
        r = [figure_readouts(l, d) for d in D_INF]
        for x, y in zip(r, r[1:]):
            assert y["opt"]["n"] < x["opt"]["n"]
            assert y["opt"]["tpp"] > x["opt"]["tpp"]
            assert y["saving"] > x["saving"]
        assert r[0]["saving"] == 0


def sardana(n_quality, d_inf):
    """「Chinchilla 质量」的 loss：n_quality 个参数在只算训练最省的配比下的 loss；返回算上推理以后的 N、数据的倍数、省下的比例和 FLOPs。"""
    e, a, b, alpha, beta = SARDANA
    d_q = (beta * b / (alpha * a / n_quality**alpha)) ** (1 / beta)
    l = chinchilla_loss(n_quality, d_q, *SARDANA)
    n, d = optimal_with_inference(float(l), d_inf, *SARDANA)
    before, after = total_flops(n_quality, d_q, d_inf), total_flops(n, d, d_inf)
    return float(l), n, d / d_q, 1 - after / before, before - after


def test_reproduces_the_worked_examples_of_sardana_et_al():
    # v3 §2：7B 的质量、推理 10¹¹ token，训 6B，数据是 1.18 倍
    _, n, ratio, _, _ = sardana(7e9, 1e11)
    assert n == pytest.approx(6.0e9, rel=0.01)
    assert ratio == pytest.approx(1.18, abs=0.005)
    # v3 §2：30B 的质量、推理 10¹³ token，训 13.6B，数据 2.84 倍，总 FLOPs 少 28%；loss 是表 2 的 1.96
    l, n, ratio, save, _ = sardana(30e9, 1e13)
    assert n == pytest.approx(13.6e9, rel=0.005)
    assert ratio == pytest.approx(2.84, abs=0.005)
    assert save == pytest.approx(0.28, abs=0.005)
    assert l == pytest.approx(1.96, abs=0.005)
    # 页面上写的位数
    assert f"{l:.3f} {n / 1e9:.1f} {ratio:.2f} {save:.1%}" == "1.958 13.6 2.84 28.0%"
    # v3 图 1：13B、推理 2T token，改训 7B，总算力少 1.7×10²² FLOPs（17%）
    _, n, _, save, cut = sardana(13e9, 2e12)
    assert n == pytest.approx(7e9, rel=0.01)
    assert save == pytest.approx(0.17, abs=0.005)
    assert cut == pytest.approx(1.7e22, rel=0.01)
    assert f"{n / 1e9:.2f} {save:.1%} {cut:.2e}" == "6.97 17.4% 1.69e+22"


@pytest.mark.parametrize(
    "l,d_inf,want",
    [
        (2.7, 1e12, (3.28e9, 9.89e8, 220, 7.21e21, 3.27e21, 0.546)),
        (2.5, 1e13, (1.01e10, 2.36e9, 589, 2.08e23, 6.70e22, 0.677)),
        (3.0, 1e10, (1.00e9, 7.20e8, 20.0, 8.00e19, 7.66e19, 0.043)),
        (2.6, 1e13, (5.49e9, 1.15e9, 977, 1.12e23, 3.09e22, 0.723)),
    ],
)
def test_figure_readouts(l, d_inf, want):
    # 本页「图示」一节的读数（三位有效数字）
    r = figure_readouts(l, d_inf)
    n_chin, n_opt, tpp, chin_total, opt_total, save = want
    assert r["chin"]["n"] == pytest.approx(n_chin, rel=0.005)
    assert r["chin"]["tpp"] == pytest.approx(10, rel=1e-10)
    assert r["opt"]["n"] == pytest.approx(n_opt, rel=0.005)
    assert r["opt"]["tpp"] == pytest.approx(tpp, rel=0.005)
    assert r["chin"]["total"] == pytest.approx(chin_total, rel=0.005)
    assert r["opt"]["total"] == pytest.approx(opt_total, rel=0.005)
    assert r["saving"] == pytest.approx(save, abs=0.0005)


def test_iters_sets_the_bracket():
    l, d_inf = 2.7, 1e12
    lo, hi = math.log(n_min(l, *TOY)), math.log(chinchilla_at_loss(l, *TOY)[0])
    n5, _ = optimal_with_inference(l, d_inf, *TOY, iters=5)
    n100, _ = optimal_with_inference(l, d_inf, *TOY)
    assert n5 != n100 and abs(math.log(n5) - math.log(n100)) <= (hi - lo) / 2**6
