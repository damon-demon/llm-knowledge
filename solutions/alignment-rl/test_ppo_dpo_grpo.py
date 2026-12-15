import math

import pytest
import torch
import torch.nn.functional as F

from ppo_dpo_grpo import dpo_loss, grpo_advantages, grpo_loss, sequence_logprob


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_sequence_logprob_sums_only_the_masked_tokens():
    B, T, V = 2, 5, 7
    logits = rand(B, T, V)
    labels = torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(1))
    mask = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 0, 0]], dtype=torch.float32)
    expected = torch.zeros(B)
    for b in range(B):
        for t in range(T):
            if mask[b, t]:
                expected[b] += torch.log_softmax(logits[b, t], -1)[labels[b, t]]
    torch.testing.assert_close(sequence_logprob(logits, labels, mask), expected)
    # 改 prompt / padding 位置的 logits 不影响结果
    logits2 = logits.clone()
    logits2[0, 0] += 100.0
    logits2[1, 4] -= 100.0
    torch.testing.assert_close(sequence_logprob(logits2, labels, mask), expected)


def test_shifted_inputs_cover_exactly_the_response_tokens_including_the_first():
    V = 6
    ids = torch.tensor([[3, 1, 4, 2, 0]])  # 2 个 prompt token、2 个回答 token、1 个 padding
    response_mask = torch.tensor([[0, 0, 1, 1, 0]], dtype=torch.float32)
    full_logits = rand(1, 5, V, seed=5)
    labels, mask, logits = ids[:, 1:], response_mask[:, 1:], full_logits[:, :-1]
    expected = sum(torch.log_softmax(full_logits[0, t - 1], -1)[ids[0, t]] for t in (2, 3))
    torch.testing.assert_close(sequence_logprob(logits, labels, mask), expected.reshape(1))


def test_padding_labels_of_minus_100_do_not_crash():
    logits = rand(1, 4, 5, seed=6)
    labels = torch.tensor([[2, 3, -100, -100]])
    mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.float32)
    out = sequence_logprob(logits, labels, mask)
    expected = torch.log_softmax(logits[0, 0], -1)[2] + torch.log_softmax(logits[0, 1], -1)[3]
    torch.testing.assert_close(out, expected.reshape(1))


def test_dpo_loss_is_log2_when_policy_equals_reference():
    lp = rand(4)
    loss, chosen, rejected = dpo_loss(lp, lp + 1.0, lp, lp + 1.0)
    assert math.isclose(loss.item(), math.log(2), rel_tol=1e-6)
    torch.testing.assert_close(chosen, torch.zeros(4))
    torch.testing.assert_close(rejected, torch.zeros(4))


def test_dpo_loss_matches_the_formula():
    pc, pr, rc, rr = rand(8, seed=1), rand(8, seed=2), rand(8, seed=3), rand(8, seed=4)
    beta = 0.5
    expected = -torch.log(torch.sigmoid(beta * ((pc - rc) - (pr - rr)))).mean()
    torch.testing.assert_close(dpo_loss(pc, pr, rc, rr, beta)[0], expected)


def test_dpo_gradient_raises_chosen_lowers_rejected_and_is_weighted_by_the_mistake():
    pc = torch.tensor([0.0, 0.0], requires_grad=True)
    pr = torch.tensor([0.0, 0.0], requires_grad=True)
    rc = torch.tensor([0.0, 2.0])  # 第 2 个样本：隐式 reward 把 chosen 排得更低（排错了）
    rr = torch.tensor([0.0, -2.0])
    beta = 1.0
    loss, chosen, rejected = dpo_loss(pc, pr, rc, rr, beta)
    loss.backward()
    assert (pc.grad < 0).all() and (pr.grad > 0).all()  # 梯度下降会提高 chosen、压低 rejected
    # dL/dπ_chosen = −β·σ(r̂_rejected − r̂_chosen)/B：排错得越厉害，权重越大
    weight = torch.sigmoid(rejected - chosen)
    torch.testing.assert_close(pc.grad, -beta * weight / 2)
    assert pc.grad[1].abs() > pc.grad[0].abs()


def test_dpo_loss_stays_finite_for_huge_margins():
    loss, _, _ = dpo_loss(torch.tensor([-1000.0]), torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]), beta=1.0)
    assert torch.isfinite(loss) and math.isclose(loss.item(), 1000.0, rel_tol=1e-6)


def test_grpo_advantages_are_standardized_within_each_group():
    rewards = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.2, 0.5, 0.9, 0.4]])
    adv = grpo_advantages(rewards)
    torch.testing.assert_close(adv.mean(dim=1), torch.zeros(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(adv.std(dim=1), torch.ones(2), atol=1e-4, rtol=0)
    expected = (rewards[1] - rewards[1].mean()) / (rewards[1].std() + 1e-6)
    torch.testing.assert_close(adv[1], expected)


def test_groups_that_are_all_right_or_all_wrong_give_no_signal():
    adv = grpo_advantages(torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))
    torch.testing.assert_close(adv, torch.zeros(2, 3))


def test_grpo_loss_on_policy_is_minus_mean_advantage():
    N, T = 3, 4
    lp = rand(N, T)
    adv = torch.tensor([1.0, -0.5, 0.25])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.float32)
    loss = grpo_loss(lp, lp, lp, adv, mask)
    torch.testing.assert_close(loss, -adv.mean())


@pytest.mark.parametrize("adv,expect_grad", [(1.0, False), (-1.0, True)])
def test_clip_stops_the_gradient_only_in_the_favourable_direction(adv, expect_grad):
    old = torch.zeros(1, 1)
    logp = torch.full((1, 1), math.log(1.5), requires_grad=True)  # ratio = 1.5，超出 1 + ε
    loss = grpo_loss(logp, old, logp.detach(), torch.tensor([adv]), torch.ones(1, 1), beta=0.0)
    loss.backward()
    assert (logp.grad.abs() > 0).item() == expect_grad


@pytest.mark.parametrize("delta", [1.0, -1.0, 0.0])
def test_k3_kl_is_non_negative_on_every_token(delta):
    N, T = 2, 6
    lp = rand(N, T)
    ref = lp + delta  # log(π_ref / π) = delta
    mask = torch.ones(N, T)
    # 优势为 0 时 loss 只剩 β·KL；k3 = e^δ − δ − 1，两个方向都 ≥ 0，只有 δ = 0 时为 0
    loss = grpo_loss(lp, lp, ref, torch.zeros(N), mask, beta=1.0)
    assert math.isclose(loss.item(), math.exp(delta) - delta - 1, abs_tol=1e-6)
