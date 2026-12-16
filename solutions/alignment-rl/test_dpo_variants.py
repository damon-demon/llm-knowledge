import math

import pytest
import torch

from dpo_variants import average_logprob, ipo_loss, kto_loss, kto_reference_point, simpo_loss
from ppo_dpo_grpo import dpo_loss, sequence_logprob


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def grad_of(fn, *xs):
    xs = [x.clone().requires_grad_() for x in xs]
    fn(*xs).backward()
    return [x.grad for x in xs]


def test_ipo_starts_at_one_over_two_tau_squared_and_has_its_minimum_at_the_target():
    lp = rand(4)
    assert ipo_loss(lp, lp + 1.0, lp, lp + 1.0, tau=0.25).item() == pytest.approx(4.0)  # (0 − 2)²
    assert ipo_loss(lp, lp + 1.0, lp, lp + 1.0, tau=0.1).item() == pytest.approx(25.0)  # (0 − 5)²
    # h 正好等于 1/(2τ) = 2 时 loss 和梯度都是 0
    zero = torch.zeros(4)
    assert ipo_loss(zero + 2.0, zero, zero, zero).item() == pytest.approx(0.0)
    g = grad_of(lambda c: ipo_loss(c, zero, zero, zero), zero + 2.0)[0]
    torch.testing.assert_close(g, torch.zeros(4))


def test_past_the_target_ipo_pulls_back_while_dpo_keeps_pushing():
    zero = torch.zeros(1)
    # h = 3：IPO 的梯度要把 chosen 的 log-prob 往下拉；DPO（β = 1，margin 3）仍然往上推
    g_ipo = grad_of(lambda c: ipo_loss(c, zero, zero, zero), zero + 3.0)[0]
    g_dpo = grad_of(lambda c: dpo_loss(c, zero, zero, zero, beta=1.0)[0], zero + 3.0)[0]
    assert g_ipo.item() == pytest.approx(2.0)  # d/dh (h − 2)² = 2，loss 下降的方向是减小 h
    assert g_dpo.item() < 0  # loss 下降的方向是继续增大 margin
    # 本页计算题：DPO（β = 0.1）在 h = 3 时是 −log σ(0.3) = 0.554
    assert dpo_loss(zero + 3.0, zero, zero, zero, beta=0.1)[0].item() == pytest.approx(math.log(1 + math.exp(-0.3)))
    # 再大的 margin，DPO 的 loss 也只是趋近 0
    assert dpo_loss(zero + 50.0, zero, zero, zero, beta=1.0)[0].item() < 1e-20


def test_kto_reference_point_is_clamped_and_detached():
    pi = torch.tensor([-3.0, -2.0, -4.0], requires_grad=True)
    ref = torch.tensor([-2.5, -2.5, -3.5])
    z0 = kto_reference_point(pi, ref)
    assert z0.item() == 0.0  # 平均 −0.167，截到 0
    assert not z0.requires_grad
    z1 = kto_reference_point(pi + 1.0, ref)
    assert z1.item() == pytest.approx(2.5 / 3)


def test_kto_is_one_half_when_policy_equals_reference_and_moves_each_answer_its_own_way():
    lp = rand(4, seed=1)
    desirable = torch.tensor([True, False, True, False])
    zero = torch.tensor(0.0)
    assert kto_loss(lp, lp, desirable, zero).item() == pytest.approx(0.5)
    g = grad_of(lambda p: kto_loss(p, lp, desirable, zero), lp)[0]
    assert (g[desirable] < 0).all()  # 好的回答：loss 下降的方向是提高 log-prob
    assert (g[~desirable] > 0).all()  # 坏的回答：降低 log-prob
    # 权重：λ_D 加倍，好的回答的梯度也加倍
    g2 = grad_of(lambda p: kto_loss(p, lp, desirable, zero, lam_d=2.0), lp)[0]
    torch.testing.assert_close(g2[desirable], 2 * g[desirable])
    torch.testing.assert_close(g2[~desirable], g[~desirable])
    # λ_U 加倍，只有坏的回答的梯度加倍
    g3 = grad_of(lambda p: kto_loss(p, lp, desirable, zero, lam_u=2.0), lp)[0]
    torch.testing.assert_close(g3[~desirable], 2 * g[~desirable])
    torch.testing.assert_close(g3[desirable], g[desirable])


def test_kto_matches_the_formula():
    pi, ref = rand(6, seed=2), rand(6, seed=3)
    desirable = torch.tensor([True, True, False, True, False, False])
    z0, beta = torch.tensor(0.3), 0.1
    r = pi - ref
    v = torch.where(desirable, torch.sigmoid(beta * (r - z0)), torch.sigmoid(beta * (z0 - r)))
    torch.testing.assert_close(kto_loss(pi, ref, desirable, z0, beta=beta), (1 - v).mean())


def test_average_logprob_is_the_sum_divided_by_the_length():
    B, T, V = 2, 6, 5
    logits = rand(B, T, V, seed=4)
    labels = torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(5))
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.float32)
    torch.testing.assert_close(average_logprob(logits, labels, mask), sequence_logprob(logits, labels, mask) / torch.tensor([3.0, 6.0]))


def test_repeating_an_answer_doubles_its_sum_but_keeps_its_average():
    logits = rand(1, 3, 5, seed=6)
    labels = torch.tensor([[1, 4, 2]])
    mask = torch.ones(1, 3)
    twice_logits, twice_labels, twice_mask = logits.repeat(1, 2, 1), labels.repeat(1, 2), torch.ones(1, 6)
    s1, s2 = sequence_logprob(logits, labels, mask), sequence_logprob(twice_logits, twice_labels, twice_mask)
    torch.testing.assert_close(s2, 2 * s1)
    torch.testing.assert_close(average_logprob(twice_logits, twice_labels, twice_mask), average_logprob(logits, labels, mask))


def test_simpo_needs_a_margin_of_gamma():
    zero = torch.zeros(3)
    assert simpo_loss(zero, zero, gamma=1.0).item() == pytest.approx(math.log(1 + math.e))  # 1.313
    assert simpo_loss(zero, zero, gamma=0.0).item() == pytest.approx(math.log(2))
    # β(平均 log-prob 之差) 正好等于 γ 时，loss 回到 log 2
    assert simpo_loss(zero + 0.5, zero, beta=2.0, gamma=1.0).item() == pytest.approx(math.log(2))
    g_c, g_r = grad_of(lambda c, r: simpo_loss(c, r), zero - 0.6, zero - 1.0)
    assert (g_c < 0).all() and (g_r > 0).all()


def test_the_page_example():
    # 本页「面试追问」的计算题：chosen 100 个 token、平均 −0.6；rejected 20 个 token、平均 −1.0
    avg_c, avg_r = torch.tensor([-0.6]), torch.tensor([-1.0])
    assert simpo_loss(avg_c, avg_r, beta=2.0, gamma=1.0).item() == pytest.approx(math.log(1 + math.exp(0.2)), abs=1e-6)  # 0.798
    # 不做长度归一化、也没有 reference 时（β = 0.1）：margin = 0.1 × (−60 + 20) = −4
    sum_c, sum_r = avg_c * 100, avg_r * 20
    assert simpo_loss(sum_c, sum_r, beta=0.1, gamma=0.0).item() == pytest.approx(math.log(1 + math.exp(4)), abs=1e-6)  # 4.018
