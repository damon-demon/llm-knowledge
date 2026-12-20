import math

import numpy as np
import pytest

from baseline_advantage import gradient as rl_basics_gradient
from mid_training_for_rl import (
    CORRECT,
    FIGURE_EXPOSURES,
    FIGURE_LRS,
    FIGURE_REFS,
    FIGURE_STEPS,
    K,
    expected_pg_step,
    figure_readouts,
    fmt_pct,
    initial_logits,
    rewards,
    softmax,
    steps_to_threshold,
    success,
    success_curve,
)

# 浮点的比较：rel_tol=0，绝对误差 1e-12。z + η∇J − z 和 η∇J 只差一次加法的舍入（不到 1e-15），
# softmax 的求和顺序不同也只差几个 ulp
ATOL = 1e-12


def p0(x):
    """初始成功率 e^x / (e^x + K − 1)。"""
    return math.exp(x) / (math.exp(x) + K - 1)


def test_figure_constants_are_the_page_figure():
    assert (K, CORRECT) == (8, 0)
    assert FIGURE_EXPOSURES == (-8, -7, -6, -5, -4, -3, -2, -1, 0, 1)
    assert FIGURE_LRS == (0.25, 0.5, 1, 2, 4)
    assert FIGURE_STEPS == (20, 50, 100, 200, 400, 800)
    assert FIGURE_REFS == (-6, -4, -2, 0)


def test_the_exposure_is_the_initial_logit_of_the_correct_solution():
    assert rewards().tolist() == [1, 0, 0, 0, 0, 0, 0, 0]
    assert rewards(3, 2).tolist() == [0, 0, 1]  # k、correct
    assert initial_logits(-2).tolist() == [-2, 0, 0, 0, 0, 0, 0, 0]
    assert initial_logits(1.5, 4, 3).tolist() == [0, 0, 0, 1.5]  # k、correct
    # 加在 logit 上：softmax 以后是 e^x / (e^x + K − 1)，不是 e^x / K
    for x in FIGURE_EXPOSURES:
        assert math.isclose(success(initial_logits(x), rewards()), p0(x), rel_tol=0, abs_tol=ATOL)
    assert success(initial_logits(0), rewards()) == 0.125
    assert f"{100 * success(initial_logits(-2), rewards()):.1f}" == "1.9"
    assert softmax(np.zeros(4)).tolist() == [0.25] * 4
    # 先减去最大值：logit 很大也不溢出（1000 + ln 3 在 1000 附近只精确到约 1e−13）
    assert math.isclose(softmax(np.array([1000.0, 1000.0 + math.log(3)]))[1], 0.75, rel_tol=0, abs_tol=1e-12)
    # 和 rl-exposure.ts 的 epInitialLogits 一样：接触度是有限的数
    for x in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="must be finite"):
            initial_logits(x)


def test_one_step_is_the_exact_expected_policy_gradient_and_matches_rl_basics():
    r = rewards()
    for z in (initial_logits(-2), initial_logits(1), np.array([0.3, -1, 2, 0, 0.5, -0.2, 1.1, 0])):
        pi = softmax(z)
        J = success(z, r)
        g = expected_pg_step(z, r, 1.0) - z
        np.testing.assert_allclose(g, pi * (r - J), rtol=0, atol=ATOL)
        # rl-basics 的 baseline_advantage.gradient：Σ π(a) R(a) ∇log π(a)
        np.testing.assert_allclose(g, rl_basics_gradient(pi, r), rtol=0, atol=ATOL)
        assert abs(g.sum()) < ATOL  # 各分量加起来是 0
        np.testing.assert_allclose(expected_pg_step(z, r, 2.0) - z, 2 * g, rtol=0, atol=ATOL)  # lr
    # rewards：两种解法都对时，两个的 logit 都往上推
    r2 = np.array([1.0, 1, 0, 0, 0, 0, 0, 0])
    g2 = expected_pg_step(np.zeros(8), r2, 1.0)
    assert g2[0] == g2[1] > 0 > g2[2]
    assert success(np.zeros(8), r2) == 0.25  # success 也按 rewards 算
    # 和 epStep 一样：学习率是有限的正数
    for lr in (0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match=f"lr = {lr} must be positive"):
            expected_pg_step(np.zeros(8), r, lr)


def test_a_solution_with_zero_probability_gets_no_gradient_and_is_never_learned():
    z = np.array([-np.inf, 0, 0, 0, 0, 0, 0, 0])
    assert success(z, rewards()) == 0
    w = z
    for _ in range(50):
        w = expected_pg_step(w, rewards(), 4.0)
    assert np.array_equal(w, z)
    assert success(w, rewards()) == 0  # 接触度不能是 −inf（initial_logits 报错），这里直接给 logits


def test_the_success_rate_rises_every_step_and_the_wrong_solutions_stay_tied():
    for x in (-8, -2, 1):
        c = success_curve(x, 1.0, 200)
        assert len(c) == 201
        assert math.isclose(c[0], p0(x), rel_tol=0, abs_tol=ATOL)
        assert np.all(np.diff(c) > 0)
    z = initial_logits(-3)
    for _ in range(30):
        z = expected_pg_step(z, rewards(), 1.0)
    assert np.all(z[1:] == z[1])
    assert success_curve(-2, 1.0, 0).tolist() == [success(initial_logits(-2), rewards())]
    # 和 epCurve 一样：步数是非负整数
    for steps in (-1, 2.5):
        with pytest.raises(ValueError, match=f"steps = {steps} must be a non-negative integer"):
            success_curve(-2, 1.0, steps)


def test_steps_to_half_fall_with_the_exposure_and_roughly_as_one_over_lr():
    assert [steps_to_threshold(x, 1.0) for x in FIGURE_EXPOSURES] == [18281, 6737, 2489, 924, 348, 134, 54, 23, 10, 4]
    assert [steps_to_threshold(-2, lr) for lr in FIGURE_LRS] == [210, 106, 54, 28, 15]
    # J₀ 很小时步数 ≈ (K − 1)/(K·η·J₀)：J₀ 小一个数量级，步数也大约多一个数量级
    assert math.isclose(steps_to_threshold(-8, 1.0) * p0(-8), 7 / 8, rel_tol=0, abs_tol=0.002)


def test_the_threshold_counts_when_reached_and_every_parameter_is_used():
    assert steps_to_threshold(0, 1.0, threshold=0.125) == 0  # 正好等于阈值也算到了
    assert steps_to_threshold(2, 1.0) == 0
    assert steps_to_threshold(-2, 1.0, threshold=0.9) == int(np.argmax(success_curve(-2, 1.0, 200) >= 0.9))
    assert steps_to_threshold(-2, 1.0, max_steps=54) == 54  # 正好在第 max_steps 步到达
    assert steps_to_threshold(-2, 1.0, max_steps=53) is None
    assert steps_to_threshold(0, 1.0, threshold=1.0, max_steps=100) is None


def test_the_numbers_of_the_calculation_question():
    # x = −2：J₀ = 1.9%，连续时间的近似是 52.1 步，迭代是 54 步
    j0 = p0(-2)
    approx = (K - 1) / K * (1 / j0 - 1 / (1 - j0) - 2 * math.log(j0 / (1 - j0)))
    assert (f"{100 * j0:.1f}", f"{approx:.1f}", steps_to_threshold(-2, 1.0)) == ("1.9", "52.1", 54)
    # x = −4：J₀ = 0.26%，348 步；每题采 8 条回答时一组里有对的概率只有 2.1%
    j4 = p0(-4)
    assert (f"{100 * j4:.2f}", steps_to_threshold(-4, 1.0)) == ("0.26", 348)
    assert f"{100 * (1 - (1 - j4) ** 8):.1f}" == "2.1"
    # 第二行的近似 46.1 步；J₀ 约是 x = −2 时的 1/7.3，步数约 6.4 倍
    assert (f"{(K - 1) / (K * j0):.1f}", f"{j0 / j4:.1f}", f"{steps_to_threshold(-4, 1.0) / steps_to_threshold(-2, 1.0):.1f}") == ("46.1", "7.3", "6.4")
    # x = 0：12.5%，10 步
    assert steps_to_threshold(0, 1.0) == 10


def test_percentages_and_the_readouts_of_the_figure():
    assert fmt_pct(0.000047920884) == "0.0048%"
    assert fmt_pct(0.0026096) == "0.26%"
    assert fmt_pct(0.018966913) == "1.9%"
    assert fmt_pct(0.125) == "12.5%"
    assert fmt_pct(0.9897) == "99.0%"
    assert fmt_pct(0.99973) == "99.97%"
    with pytest.raises(ValueError, match="probability 1.5"):
        fmt_pct(1.5)
    # 和 src/lib/rl-exposure.ts 的 epReadouts 一样：初值和每个滑块的两端
    assert figure_readouts(-2, 1, 100) == {"init": "1.9%", "half": "54", "end": "97.9%"}
    assert figure_readouts(-8, 1, 100) == {"init": "0.0048%", "half": "18281", "end": "0.0048%"}
    assert figure_readouts(1, 1, 100) == {"init": "28.0%", "half": "4", "end": "99.04%"}
    assert figure_readouts(-2, 0.25, 100) == {"init": "1.9%", "half": "210", "end": "3.9%"}
    assert figure_readouts(-2, 4, 100) == {"init": "1.9%", "half": "15", "end": "99.74%"}
    assert figure_readouts(-2, 1, 20) == {"init": "1.9%", "half": "54", "end": "3.2%"}
    assert figure_readouts(-2, 1, 800) == {"init": "1.9%", "half": "54", "end": "99.88%"}
    assert figure_readouts(-4, 1, 400) == {"init": "0.26%", "half": "348", "end": "98.2%"}
