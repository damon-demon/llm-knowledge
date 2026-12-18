import numpy as np
import pytest
import torch

from mulberry32 import mulberry32
from policy_gradient import (
    P1,
    P2,
    SAMPLES,
    answers,
    exact_gradient,
    flat,
    init_logits,
    log_prob,
    log_softmax,
    objective,
    per_token,
    pick,
    reinforce,
    reward,
    sample,
    score,
    sft_on_correct,
    surrogate_loss,
    token_rewards,
    variance,
)

Z1, Z2 = init_logits()


def r3(v):
    return [round(float(x), 3) for x in v]


def bump(k, h):
    """第 k 个参数加 h：0–2 是 z1，3–11 是 z2 按行展开。"""
    z1, z2 = Z1.copy(), Z2.copy()
    if k < 3:
        z1[k] += h
    else:
        z2[(k - 3) // 3, (k - 3) % 3] += h
    return z1, z2


def fd(f, h=1e-6):
    """中心差分，12 个参数。"""
    return np.array([(f(*bump(k, h)) - f(*bump(k, -h))) / (2 * h) for k in range(12)])


def expect(est):
    """按 π 精确平均一个单条样本的估计 est(y) → (g1, g2)。"""
    return sum(np.exp(log_prob(Z1, Z2, y)) * flat(*est(y)) for y in answers())


def kl_return(z1, z2):
    return lambda y: sum(token_rewards(z1, z2, y))


def test_the_policy_is_the_figure_and_J_is_049():
    assert answers() == ["AA", "AB", "AC", "BA", "BB", "BC", "CA", "CB", "CC"]
    p = np.array([np.exp(log_prob(Z1, Z2, y)) for y in answers()])
    assert p.sum() == pytest.approx(1, abs=1e-12)
    assert p[0] == pytest.approx(P1[0] * P2[0, 0], abs=1e-12)
    assert objective(Z1, Z2) == pytest.approx(0.49, abs=1e-12)


def test_the_score_is_one_hot_minus_the_probabilities_and_has_mean_zero():
    g1, g2 = score(Z1, Z2, "BA")
    assert np.allclose(g1, [-0.5, 0.7, -0.2], atol=1e-12)
    assert np.allclose(g2[1], [0.5, -0.3, -0.2], atol=1e-12)
    assert not g2[0].any() and not g2[2].any()
    assert np.abs(expect(lambda y: score(Z1, Z2, y))).max() < 1e-12


def test_the_exact_gradient_is_the_derivative_of_J():
    g = flat(*exact_gradient(Z1, Z2))
    assert np.allclose(g, fd(objective), atol=1e-8)
    assert r3(exact_gradient(Z1, Z2)[0]) == [-0.145, 0.063, 0.082]
    # 第 1 个 token 是 A、B、C 以后的期望 reward 是 0.2、0.7、0.9：∂J/∂z1 = π1 (V − J)
    assert np.allclose(exact_gradient(Z1, Z2)[0], P1 * (np.array([0.2, 0.7, 0.9]) - 0.49), atol=1e-12)


@pytest.mark.parametrize("shift", [0.0, 1.0, -0.4])
def test_reinforce_is_unbiased_with_or_without_a_constant_added(shift):
    m = expect(lambda y: reinforce(Z1, Z2, [y], shift=shift))
    assert np.allclose(m, flat(*exact_gradient(Z1, Z2)), atol=1e-12)


def test_reinforce_on_the_four_samples_of_the_figure():
    assert r3(reinforce(Z1, Z2, SAMPLES)[0]) == [-0.25, 0.1, 0.15]
    assert r3(reinforce(Z1, Z2, SAMPLES, shift=1.0)[0]) == [-0.25, 0.05, 0.2]


def test_reinforce_approaches_the_exact_gradient_with_many_samples():
    # 抽样：u 落在累积概率的边界上取右边那一档，超出最后一档（概率之和因浮点误差略小于 1）时取最后一个
    assert pick(np.array([0.25, 0.25, 0.5]), 0.25) == 1
    assert pick(np.array([0.3, 0.3]), 0.7) == 1
    rng = mulberry32(2026)
    ys = [sample(Z1, Z2, rng) for _ in range(20000)]
    # 采到的频率接近 π
    assert ys.count("AA") / len(ys) == pytest.approx(0.30, abs=0.01)
    err = np.abs(flat(*reinforce(Z1, Z2, ys)) - flat(*exact_gradient(Z1, Z2))).max()
    assert err < 0.01


def test_reward_to_go_keeps_the_mean_and_lowers_the_variance_here():
    num = fd(lambda a, b: objective(a, b, kl_return(a, b)))
    full, m_full = variance(lambda y: per_token(Z1, Z2, y, to_go=False), Z1, Z2)
    rtg, m_rtg = variance(lambda y: per_token(Z1, Z2, y, to_go=True), Z1, Z2)
    assert np.allclose(m_full, num, atol=1e-7) and np.allclose(m_rtg, num, atol=1e-7)
    assert np.allclose(m_rtg, flat(*exact_gradient(Z1, Z2, kl_return(Z1, Z2))), atol=1e-12)
    assert (round(full, 3), round(rtg, 3)) == (0.755, 0.732)
    # 只有结果奖励时两种做法是同一个估计
    for y in answers():
        a, b = per_token(Z1, Z2, y, True, beta=0.0), per_token(Z1, Z2, y, False, beta=0.0)
        assert np.array_equal(flat(*a), flat(*b))


def test_reward_to_go_can_raise_the_variance():
    # 每个 token 固定扣 0.2（没有 KL）：整条回报给第 2 个 token 的系数是 R − 0.4，reward-to-go 是 R − 0.2
    full, m_full = variance(lambda y: per_token(Z1, Z2, y, False, beta=0.0, cost=0.2), Z1, Z2)
    rtg, m_rtg = variance(lambda y: per_token(Z1, Z2, y, True, beta=0.0, cost=0.2), Z1, Z2)
    assert np.allclose(m_full, m_rtg, atol=1e-12)
    assert (round(full, 3), round(rtg, 3)) == (0.278, 0.330)


@pytest.mark.parametrize("shift", [0.0, 1.0])
def test_the_surrogate_loss_differentiates_to_minus_reinforce(shift):
    num = fd(lambda a, b: surrogate_loss(a, b, SAMPLES, shift=shift))
    assert np.allclose(num, -flat(*reinforce(Z1, Z2, SAMPLES, shift=shift)), atol=1e-8)
    assert round(surrogate_loss(Z1, Z2, SAMPLES, shift=shift), 3) == {0.0: 1.004, 1.0: 2.885}[shift]


def test_torch_autograd_on_the_surrogate_loss_gives_the_same_gradient():
    z1 = torch.tensor(Z1, dtype=torch.float64, requires_grad=True)
    z2 = torch.tensor(Z2, dtype=torch.float64, requires_grad=True)
    logp = []
    for y in SAMPLES:
        i, j = "ABC".index(y[0]), "ABC".index(y[1])
        logp.append(torch.log_softmax(z1, -1)[i] + torch.log_softmax(z2[i], -1)[j])
    R = torch.tensor([reward(y) for y in SAMPLES], dtype=torch.float64)
    loss = -(R * torch.stack(logp)).mean()
    loss.backward()
    g1, g2 = reinforce(Z1, Z2, SAMPLES)
    assert np.allclose(z1.grad.numpy(), -g1, rtol=0, atol=1e-12)
    assert np.allclose(z2.grad.numpy(), -g2, rtol=0, atol=1e-12)
    assert loss.item() == pytest.approx(surrogate_loss(Z1, Z2, SAMPLES), abs=1e-12)


def test_sft_on_the_correct_samples_is_reinforce_over_the_pass_rate():
    g = flat(*sft_on_correct(Z1, Z2, SAMPLES))
    assert np.allclose(g, flat(*reinforce(Z1, Z2, SAMPLES)) / 0.5, atol=1e-12)
    assert r3(sft_on_correct(Z1, Z2, SAMPLES)[0]) == [-0.5, 0.2, 0.3]
    assert not flat(*sft_on_correct(Z1, Z2, ["AA", "AC"])).any()  # 一条都不对就不更新，不是 NaN
    # 灰色的柱子：∇log J = ∇J / J
    assert r3(exact_gradient(Z1, Z2)[0] / objective(Z1, Z2)) == [-0.296, 0.129, 0.167]


def test_the_other_readouts_of_the_figure():
    assert round(objective(Z1, Z2, kl_return(Z1, Z2)), 3) == 0.388
    assert r3(exact_gradient(Z1, Z2, kl_return(Z1, Z2))[0]) == [-0.232, 0.099, 0.133]
    assert r3(reinforce(Z1, Z2, SAMPLES, R=kl_return(Z1, Z2))[0]) == [-0.282, 0.11, 0.172]
    assert [round(float(log_prob(Z1, Z2, y)), 3) for y in SAMPLES] == [-1.204, -1.897, -2.12, -2.303]
    assert np.allclose(log_softmax(Z1), np.log(P1), atol=1e-12)
