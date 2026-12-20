import math

import numpy as np
import pytest

from catastrophic_forgetting import (
    CORRECT, P0, TARGET_NAMES, ewc_penalty, figure, kl, kl_minimal_solution, l2sp_penalty, mix, pct, sft_mix, success,
    target,
)
from mulberry32 import mulberry32

# 概率都是两三位小数的有限次运算，和 TypeScript 孪生只可能差在最后一位：比较时 rtol=0、atol=1e-12
close = dict(rtol=0, atol=1e-12)
LAMS = [k / 10 for k in range(11)]


def test_kl_is_the_expectation_under_the_first_argument_skips_zeros_and_is_infinite_off_the_support():
    assert kl(P0, P0) == 0
    one = target(0)
    assert kl(one, P0) == pytest.approx(-math.log(0.2), rel=0, abs=1e-12)
    assert kl(P0, one) == math.inf
    # q 为 0、p 也为 0 的回答不算：示范是答案 2，对 S 上均匀的分布是 log 3，不是无穷大
    assert kl(one, target(3)) == pytest.approx(math.log(3), rel=0, abs=1e-12)
    # 两个方向不一样
    m = mix(P0, target(3), 0.5)
    assert abs(kl(m, P0) - kl(P0, m)) > 1e-3
    assert kl([0.5, 0.5, 0.0], [0.25, 0.25, 0.5]) == pytest.approx(math.log(2), rel=0, abs=1e-12)
    # 和不为 1、有负数、不是一维的都不是概率向量
    for bad in ([0.5, 0.6], [1.5, -0.5], [[0.5, 0.5]]):
        with pytest.raises(ValueError, match='expected a probability vector'):
            kl(bad, [0.5, 0.5])
        # 第二个参数也一样
        with pytest.raises(ValueError, match='expected a probability vector'):
            kl([0.5, 0.5], bad)


def test_success_is_the_probability_on_the_correct_answers():
    assert success(P0, CORRECT) == pytest.approx(0.36, rel=0, abs=1e-12)
    assert success(target(1), CORRECT) == 1
    # 分布和正确集合都是参数：换一个底座、换一个 S
    assert success([0.5, 0.25, 0.25], [True, False, False]) == 0.5
    for bad in ([0.5, 0.6], [1.5, -0.5], [[0.5, 0.5]]):
        with pytest.raises(ValueError, match='expected a probability vector'):
            success(bad, [True, False])


def test_the_kl_minimal_solution_is_the_base_conditioned_on_s_and_its_kl_is_minus_log_pi0_of_s():
    star = kl_minimal_solution(P0, CORRECT)
    np.testing.assert_allclose(star, [0, 0.2 / 0.36, 0, 0, 0.1 / 0.36, 0, 0.06 / 0.36, 0], **close)
    assert kl(star, P0) == pytest.approx(-math.log(0.36), rel=0, abs=1e-12)
    # 底座和 S 都是参数：三个回答、S 是后两个时，KL 最小解是 (0, 0.5, 0.5)，和底座各一半是 (0.25, 0.375, 0.375)
    np.testing.assert_allclose(kl_minimal_solution([0.5, 0.25, 0.25], [False, True, True]), [0, 0.5, 0.5], **close)
    np.testing.assert_allclose(kl_minimal_solution([0.5, 0.25, 0.25], [False, True, True], 0.5), [0.25, 0.375, 0.375], **close)
    for bad in ([0.5, 0.6], [1.5, -0.5], [[0.5, 0.5]]):
        with pytest.raises(ValueError, match='expected a probability vector'):
            kl_minimal_solution(bad, [True, False])
    # 只在 S 上有概率的分布（固定种子 3 的 mulberry32 随机生成 200 个）KL 都不更小
    r = mulberry32(3)
    for _ in range(200):
        w = np.array([r() if c else 0.0 for c in CORRECT])
        q = w / w.sum()
        assert kl(q, P0) >= kl(star, P0) - 1e-12


def test_mixed_with_the_base_it_scales_s_up_and_the_rest_down_and_stays_kl_minimal():
    for lam in LAMS:
        p = kl_minimal_solution(P0, CORRECT, lam)
        s = 0.36 + 0.64 * lam
        np.testing.assert_allclose(p, np.where(CORRECT, s * P0 / 0.36, (1 - s) * P0 / 0.64), **close)
        assert success(p, CORRECT) == pytest.approx(s, rel=0, abs=1e-12)
        for i in range(5):
            q = sft_mix(P0, target(i), lam)
            assert success(q, CORRECT) == pytest.approx(s, rel=0, abs=1e-12)
            assert kl(q, P0) >= kl(p, P0) - 1e-12


def test_mix_interpolates_probabilities_from_p_at_zero_to_q_at_one():
    for i in range(5):
        np.testing.assert_allclose(mix(P0, target(i), 0.0), P0, rtol=0, atol=0)
        np.testing.assert_allclose(mix(P0, target(i), 1.0), target(i), rtol=0, atol=0)
    # 在概率上插值：λ = 0.5 是两者的平均
    np.testing.assert_allclose(mix(P0, target(0), 0.5), (P0 + target(0)) / 2, **close)
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError, match=f'lambda = {bad} must be in \\[0, 1\\]'):
            mix(P0, target(0), bad)
    # NaN 也不在 [0, 1] 里
    with pytest.raises(ValueError, match='lambda = nan must be in \\[0, 1\\]'):
        mix(P0, target(0), math.nan)
    # 两个分布参数都要是概率向量
    with pytest.raises(ValueError, match='expected a probability vector'):
        mix([0.5, 0.6], [0.5, 0.5], 0.5)
    with pytest.raises(ValueError, match='expected a probability vector'):
        mix([0.5, 0.5], [0.5, 0.6], 0.5)


def test_sft_towards_one_answer_ends_at_minus_log_of_its_base_probability():
    for i, a in enumerate([0.2, 0.1, 0.06]):
        assert kl(sft_mix(P0, target(i), 1.0), P0) == pytest.approx(-math.log(a), rel=0, abs=1e-12)
        assert -math.log(a) > -math.log(0.36)


def test_the_ewc_penalty_is_half_gamma_times_the_fisher_weighted_squared_distance():
    star = np.array([1.0, -2.0, 0.5])
    fisher = np.array([4.0, 0.0, 1.0])
    assert ewc_penalty(star, star, fisher, 10.0) == 0
    # 平方：往两边走一样
    assert ewc_penalty(star + [0.5, 0, 0], star, fisher, 2.0) == ewc_penalty(star - [0.5, 0, 0], star, fisher, 2.0) == 1.0
    # Fisher 为 0 的参数随便动
    assert ewc_penalty(star + [0, 3.0, 0], star, fisher, 2.0) == 0
    # γ/2：Fisher 全为 1、差 1 时罚 γ/2
    assert ewc_penalty([1.0], [0.0], [1.0], 3.0) == 1.5
    # 在 θ* 处梯度为 0（中心差分）
    h = 1e-6
    for j in range(3):
        e = np.eye(3)[j] * h
        g = (ewc_penalty(star + e, star, fisher, 2.0) - ewc_penalty(star - e, star, fisher, 2.0)) / (2 * h)
        # 差分只有舍入误差，罚项在这里是二次的，没有一次项
        assert abs(g) < 1e-9


def test_l2sp_is_ewc_with_unit_fisher():
    theta, theta0 = np.array([1.0, 2.0]), np.array([0.0, 0.5])
    assert l2sp_penalty(theta, theta0, 2.0) == pytest.approx(ewc_penalty(theta, theta0, np.ones(2), 2.0), rel=0, abs=1e-15)
    assert l2sp_penalty(theta, theta0, 2.0) == pytest.approx(1.0 + 2.25, rel=0, abs=1e-15)
    # 强度也是参数：α = 0.5 时是四分之一（写死 α = 2 的实现在这里失败）
    assert l2sp_penalty(theta, theta0, 0.5) == pytest.approx(0.25 * (1.0 + 2.25), rel=0, abs=1e-15)


def test_the_figure_readouts_match_the_typescript_twin():
    assert TARGET_NAMES == ['答案 2', '答案 5', '答案 7', '均匀', '按底座']
    assert [figure(i, 1.0)['klSft'] for i in range(5)] == ['1.609', '2.303', '2.813', '1.143', '1.022']
    assert {figure(i, 1.0)['klProj'] for i in range(5)} == {'1.022'}
    assert figure(0, 0.5) == {'succ': '68.0%', 'klProj': '0.211', 'klSft': '0.382', 'floor': '1.022'}
    assert figure(2, 0.3) == {'succ': '55.2%', 'klProj': '0.076', 'klSft': '0.361', 'floor': '1.022'}
    assert figure(4, 0.4) == {'succ': '61.6%', 'klProj': '0.135', 'klSft': '0.135', 'floor': '1.022'}
    assert figure(0, 0.0) == {'succ': '36.0%', 'klProj': '0.000', 'klSft': '0.000', 'floor': '1.022'}
    assert pct(0.808) == '80.8%'
    for bad in (5, -1, 1.5):
        with pytest.raises(ValueError, match=f'target {bad} out of range'):
            target(bad)


def test_no_readout_or_bar_label_lies_near_a_rounding_midpoint():
    worst = 1.0
    for i in range(5):
        for lam in LAMS:
            sft = sft_mix(P0, target(i), lam)
            proj = kl_minimal_solution(P0, CORRECT, lam)
            vals = [(100 * success(sft, CORRECT), 1), (kl(sft, P0), 3), (kl(proj, P0), 3)]
            vals += [(100 * x, 1) for x in np.concatenate([sft[CORRECT], proj[CORRECT]])]
            for x, dec in vals:
                u = x * 10 ** dec
                worst = min(worst, abs(u - math.floor(u) - 0.5))
    # 最近的一个离中点 0.004 个末位
    assert worst > 1e-3
