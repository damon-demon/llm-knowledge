import math

import pytest
import torch

from kl_estimators import exact_stats, kl_as_loss, kl_estimators, kl_in_reward

# 本页「图示」的玩具分布：π_θ 有 4 个 token，π_ref(i) ∝ π_θ(i)·exp(s·d_i)
P = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64)
D = torch.tensor([-1.0, -0.5, 0.5, 1.0], dtype=torch.float64)


def ref_dist(s):
    w = P * torch.exp(s * D)
    return w / w.sum()


def reverse_kl(logits, ref_logits):
    p, q = torch.softmax(logits, -1), torch.softmax(ref_logits, -1)
    return (p * (p.log() - q.log())).sum()


def forward_kl(logits, ref_logits):
    p, q = torch.softmax(logits, -1), torch.softmax(ref_logits, -1)
    return (q * (q.log() - p.log())).sum()


def expected_grad(fn, logits, ref_logits):
    # 对 π_θ 下的每个 token 求梯度，再按 π_θ 的概率加权：采样分布本身不求导，和训练时一样
    p = torch.softmax(logits, -1).detach()
    total = torch.zeros_like(logits)
    for y in range(logits.shape[-1]):
        theta = logits.clone().requires_grad_()
        fn(theta[None], ref_logits[None], torch.tensor([y])).backward()  # 一个 batch 里只有一个 token
        total += p[y] * theta.grad
    return total


def test_the_three_estimators():
    logp = torch.log(torch.tensor([0.5, 0.2, 0.1]))
    ref = torch.log(torch.tensor([0.25, 0.4, 0.1]))
    k1, k2, k3 = kl_estimators(logp, ref)
    x = ref - logp
    torch.testing.assert_close(k1, -x)
    torch.testing.assert_close(k2, x**2 / 2)
    torch.testing.assert_close(k3, torch.exp(x) - x - 1)
    assert (k3 >= 0).all() and k1[1] < 0  # π_ref > π_θ 的 token 上 k1 是负数
    torch.testing.assert_close(k3[2], torch.tensor(0.0))  # 概率相同的 token 上为 0


def test_exact_stats_match_the_figure_at_s_equal_1():
    kl, fkl, st = exact_stats(P, ref_dist(1.0))
    assert kl.item() == pytest.approx(0.278164, abs=1e-6)
    assert fkl.item() == pytest.approx(0.285194, abs=1e-6)
    assert [round(v.item(), 6) for v in st["k1"]] == [0.278164, 0.708872]
    assert [round(v.item(), 6) for v in st["k2"]] == [0.289938, 0.17611]
    assert [round(v.item(), 6) for v in st["k3"]] == [0.278164, 0.215459]


@pytest.mark.parametrize("s", [-1.5, -0.5, 0.2, 1.0, 2.0])
def test_k1_and_k3_are_unbiased_k2_is_not(s):
    kl, _, st = exact_stats(P, ref_dist(s))
    assert st["k1"][0].item() == pytest.approx(kl.item(), abs=1e-12)
    assert st["k3"][0].item() == pytest.approx(kl.item(), abs=1e-12)
    assert abs(st["k2"][0].item() - kl.item()) > 1e-4


def test_monte_carlo_mean_of_k3_lands_on_the_true_kl():
    q = ref_dist(1.0)
    n = 200_000
    y = torch.multinomial(P, n, replacement=True, generator=torch.Generator().manual_seed(0))
    _, _, k3 = kl_estimators(P.log()[y], q.log()[y])
    kl, _, st = exact_stats(P, q)
    assert abs(k3.mean().item() - kl.item()) < 4 * st["k3"][1].item() / math.sqrt(n)


def rand_logits(seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(5, generator=g) * scale).double(), torch.randn(5, generator=g).double()


def test_k1_as_a_loss_has_zero_expected_gradient():
    logits, ref = rand_logits(1)
    g = expected_grad(lambda t, r, y: kl_as_loss(t, r, y, "k1"), logits, ref)
    torch.testing.assert_close(g, torch.zeros(5, dtype=torch.float64))


def test_k2_as_a_loss_and_k1_in_the_reward_give_the_reverse_kl_gradient():
    logits, ref = rand_logits(2)
    theta = logits.clone().requires_grad_()
    reverse_kl(theta, ref).backward()
    torch.testing.assert_close(expected_grad(lambda t, r, y: kl_as_loss(t, r, y, "k2"), logits, ref), theta.grad)
    torch.testing.assert_close(expected_grad(kl_in_reward, logits, ref), theta.grad)


def test_k3_as_a_loss_gives_the_forward_kl_gradient():
    logits, ref = rand_logits(3)
    g = expected_grad(lambda t, r, y: kl_as_loss(t, r, y, "k3"), logits, ref)
    fwd = logits.clone().requires_grad_()
    forward_kl(fwd, ref).backward()
    rev = logits.clone().requires_grad_()
    reverse_kl(rev, ref).backward()
    torch.testing.assert_close(g, fwd.grad)
    assert (g - rev.grad).norm() > 0.1 * rev.grad.norm()  # 离 reference 远时和 reverse KL 的梯度差得多


def test_near_the_reference_k3_is_only_a_first_order_approximation():
    ref = torch.randn(5, generator=torch.Generator().manual_seed(4)).double()
    u = torch.randn(5, generator=torch.Generator().manual_seed(5)).double()
    errs = []
    for eps in (0.1, 0.01):
        logits = ref + eps * u
        g = expected_grad(lambda t, r, y: kl_as_loss(t, r, y, "k3"), logits, ref)
        rev = logits.clone().requires_grad_()
        reverse_kl(rev, ref).backward()
        errs.append(((g - rev.grad).norm() / rev.grad.norm()).item())
    # 相对误差随距离线性变小：靠近 reference 时差不多，走远了就不是同一个梯度
    assert errs[1] < 0.05
    assert 5 < errs[0] / errs[1] < 20


def test_the_reference_gets_no_gradient():
    logits, ref = rand_logits(6)
    theta = logits.clone().requires_grad_()
    ref = ref.clone().requires_grad_()
    tokens = torch.arange(5)
    for which in ("k1", "k2", "k3"):
        kl_as_loss(theta.expand(5, -1), ref.expand(5, -1), tokens, which).backward()
    kl_in_reward(theta.expand(5, -1), ref.expand(5, -1), tokens).backward()
    assert ref.grad is None  # reference 冻结：KL 的梯度只流向 π_θ
