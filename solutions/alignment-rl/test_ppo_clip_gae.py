import pytest
import torch

from ppo_clip_gae import gae, ppo_clip_loss, value_loss, whiten
from ppo_dpo_grpo import grpo_loss


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def t(*rows):
    return torch.tensor(rows, dtype=torch.float32)


# 本页「面试追问」里那道计算题：3 个 token，只有最后一个拿到 reward 1
R, V, M = t([0.0, 0.0, 1.0]), t([0.5, 0.6, 0.8]), t([1.0, 1.0, 1.0])


@pytest.mark.parametrize(
    "lam, adv",
    [
        (0.0, [0.1, 0.2, 0.2]),  # 只看一步：A_t = δ_t
        (0.5, [0.25, 0.3, 0.2]),
        (1.0, [0.5, 0.4, 0.2]),  # 蒙特卡洛回报 1 减去 V(s_t)
    ],
)
def test_gae_on_the_page_example(lam, adv):
    a, ret = gae(R, V, M, gamma=1.0, lam=lam)
    torch.testing.assert_close(a, t(adv))
    torch.testing.assert_close(ret, t(adv) + V)


def test_lambda_half_returns_on_the_page_example():
    _, ret = gae(R, V, M, gamma=1.0, lam=0.5)
    torch.testing.assert_close(ret, t([0.75, 0.9, 1.0]))


@pytest.mark.parametrize("gamma, lam", [(1.0, 0.95), (0.9, 0.7), (0.99, 0.0), (0.8, 1.0)])
def test_gae_matches_the_weighted_sum_of_td_errors(gamma, lam):
    T = 6
    r, v = rand(1, T, seed=1), rand(1, T, seed=2)
    a, _ = gae(r, v, torch.ones(1, T), gamma=gamma, lam=lam)
    v_next = torch.cat([v[0, 1:], torch.zeros(1)])
    delta = r[0] + gamma * v_next - v[0]
    expected = torch.stack([sum((gamma * lam) ** l * delta[s + l] for l in range(T - s)) for s in range(T)])
    torch.testing.assert_close(a[0], expected)


def test_lambda_one_is_the_discounted_return_minus_the_value():
    T, gamma = 5, 0.9
    r, v = rand(1, T, seed=3), rand(1, T, seed=4)
    a, _ = gae(r, v, torch.ones(1, T), gamma=gamma, lam=1.0)
    mc = torch.stack([sum(gamma ** l * r[0, s + l] for l in range(T - s)) for s in range(T)])
    torch.testing.assert_close(a[0], mc - v[0])


def test_padding_does_not_leak_into_the_advantages():
    # 两条回答，长度 3 和 5；padding 位置填上乱七八糟的 reward 和 value
    r, v = rand(2, 5, seed=5), rand(2, 5, seed=6)
    mask = t([1, 1, 1, 0, 0], [1, 1, 1, 1, 1])
    r2, v2 = r.clone(), v.clone()
    r2[0, 3:] = 100.0
    v2[0, 3:] = -50.0
    a, ret = gae(r2, v2, mask, gamma=1.0, lam=0.95)
    alone, alone_ret = gae(r[:1, :3], v[:1, :3], torch.ones(1, 3), gamma=1.0, lam=0.95)
    torch.testing.assert_close(a[0, :3], alone[0])
    torch.testing.assert_close(ret[0, :3], alone_ret[0])
    torch.testing.assert_close(a[0, 3:], torch.zeros(2))
    torch.testing.assert_close(ret[0, 3:], torch.zeros(2))


def test_whiten_uses_only_the_valid_tokens():
    x = rand(2, 4, seed=7)
    mask = t([1, 1, 1, 0], [1, 1, 0, 0])
    x2 = x.clone()
    x2[0, 3] = 1000.0
    w = whiten(x2, mask)
    valid = w[mask > 0]
    assert abs(valid.mean().item()) < 1e-6
    assert abs(valid.pow(2).mean().item() - 1.0) < 1e-4
    torch.testing.assert_close(w[mask == 0], torch.zeros(3))
    torch.testing.assert_close(w, whiten(x, mask))


def ratio_grad(rhos, advs, **kw):
    # 每个 token 一个概率比 ρ 和优势 A；返回 loss 和 loss 对 log π 的梯度
    old = torch.zeros(1, len(rhos))
    logp = torch.tensor([rhos]).log().requires_grad_()
    loss = ppo_clip_loss(logp, old, torch.tensor([advs]), torch.ones(1, len(rhos)), **kw)
    loss.backward()
    return loss.item(), logp.grad[0].tolist()


def test_clip_zeroes_the_gradient_only_in_the_favourable_direction():
    # A > 0：ρ = 1.5 越过 1 + ε，被 clip；ρ = 0.5 没被 clip
    # A < 0：ρ = 0.5 越过 1 − ε，被 clip；ρ = 1.5 没被 clip（越变越差的方向不截断）
    loss, g = ratio_grad([1.5, 0.5, 1.5, 0.5], [1.0, 1.0, -1.0, -1.0])
    assert loss == pytest.approx(-(1.2 + 0.5 - 1.5 - 0.8) / 4)
    assert g == pytest.approx([0.0, -0.5 / 4, 1.5 / 4, 0.0])


def test_dual_clip_bounds_the_objective_for_negative_advantages():
    # ρ = 5、A = −1：不加 dual-clip 时目标是 −5，梯度不为 0
    loss, g = ratio_grad([5.0], [-1.0])
    assert loss == pytest.approx(5.0) and g == pytest.approx([5.0])
    # c = 3：目标变成 −3，梯度为 0；A > 0 不受影响
    loss, g = ratio_grad([5.0], [-1.0], dual_clip=3.0)
    assert loss == pytest.approx(3.0) and g == pytest.approx([0.0])
    assert ratio_grad([5.0], [1.0], dual_clip=3.0) == ratio_grad([5.0], [1.0])
    # ρ 在 c 以内时和不加一样
    assert ratio_grad([2.0], [-1.0], dual_clip=3.0) == ratio_grad([2.0], [-1.0])


def test_clip_loss_ignores_padding():
    logp, old, adv = rand(2, 4, seed=8) * 0.3, rand(2, 4, seed=9) * 0.3, rand(2, 4, seed=10)
    mask = t([1, 1, 1, 0], [1, 1, 0, 0])
    logp2 = logp.clone()
    logp2[mask == 0] = 9.0
    torch.testing.assert_close(ppo_clip_loss(logp2, old, adv, mask), ppo_clip_loss(logp, old, adv, mask))
    kept = mask > 0
    torch.testing.assert_close(ppo_clip_loss(logp, old, adv, mask), ppo_clip_loss(logp[kept][None], old[kept][None], adv[kept][None], torch.ones(1, 5)))


def test_equal_lengths_and_no_kl_give_the_grpo_loss():
    logp, old = rand(3, 4, seed=11) * 0.3, rand(3, 4, seed=12) * 0.3
    adv = rand(3, seed=13)
    mask = torch.ones(3, 4)
    expected = grpo_loss(logp, old, logp, adv, mask, beta=0.0)
    torch.testing.assert_close(ppo_clip_loss(logp, old, adv[:, None].expand(3, 4), mask), expected)


@pytest.mark.parametrize(
    "v, loss, grad",
    [
        (0.1, 0.5 * 0.81, -0.9),  # 离旧值不到 ε：两支相等，正常回归
        (0.5, 0.5 * 0.64, 0.0),  # 朝回报走过了 ε：取到截断的一支 (0.2 − 1)²，梯度为 0
        (-0.5, 0.5 * 2.25, -1.5),  # 背离回报：不截断的一支更大，梯度把它拉回来
        (1.9, 0.5 * 0.81, 0.9),  # 越过回报太多：不截断的一支 (1.9 − 1)² 更大，梯度照常
    ],
)
def test_value_clip_keeps_the_larger_error(v, loss, grad):
    values = torch.tensor([[v]], requires_grad=True)
    out = value_loss(values, torch.zeros(1, 1), torch.ones(1, 1), torch.ones(1, 1), clip_eps=0.2)
    out.backward()
    assert out.item() == pytest.approx(loss)
    assert values.grad.item() == pytest.approx(grad)


def test_value_loss_clips_around_the_old_value_and_ignores_padding():
    values = torch.tensor([[0.6, 5.0]], requires_grad=True)
    old = torch.tensor([[0.3, 0.0]])
    returns = torch.tensor([[1.0, 0.0]])
    mask = torch.tensor([[1.0, 0.0]])
    out = value_loss(values, old, returns, mask, clip_eps=0.2)
    out.backward()
    assert out.item() == pytest.approx(0.125)  # 截断到 0.3 + 0.2 = 0.5：½(0.5 − 1)²；padding 不进平均
    torch.testing.assert_close(values.grad, torch.zeros(1, 2))
