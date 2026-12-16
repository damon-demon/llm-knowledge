import pytest
import torch

from grpo_variants import dapo_loss
from loss_aggregation import balanced_mean, batch_token_mean, constant_norm, prompt_mean, sample_mean
from ppo_dpo_grpo import grpo_loss


def lengths_mask(*groups, T=None):
    # 每组若干个回答的长度 → (Q, G, T) 的 mask
    T = T or max(max(g) for g in groups)
    return torch.tensor([[[1.0] * n + [0.0] * (T - n) for n in g] for g in groups])


def weights(fn, mask, *args):
    # 每个 token 的权重：汇总结果对这个 token 的 loss 的导数
    x = torch.zeros(mask.shape, requires_grad=True)
    fn(x, mask, *args).backward()
    return x.grad


def per_answer(w, mask):
    # 每条回答的总权重
    return (w * mask).sum(-1)


def test_the_page_example():
    # 本页「图示」的初始状态和「面试追问」的计算题：一道题、两个回答，长 400 和 1600
    mask = lengths_mask([400, 1600])
    w = weights(sample_mean, mask)
    assert w[0, 0, 0].item() == pytest.approx(1 / 800) and w[0, 1, 0].item() == pytest.approx(1 / 3200)
    torch.testing.assert_close(per_answer(w, mask), torch.tensor([[0.5, 0.5]]))
    w = weights(prompt_mean, mask)
    assert w[0, 0, 0].item() == pytest.approx(1 / 2000) == w[0, 1, 0].item()
    torch.testing.assert_close(per_answer(w, mask), torch.tensor([[0.2, 0.8]]))
    w = weights(constant_norm, mask, 2000)
    torch.testing.assert_close(per_answer(w, mask), torch.tensor([[0.1, 0.4]]))


def test_padding_gets_no_weight():
    mask = lengths_mask([3, 5], [2, 4])
    junk = torch.where(mask > 0, torch.zeros_like(mask), torch.full_like(mask, 1e6))
    for fn, args in [(sample_mean, ()), (prompt_mean, ()), (batch_token_mean, ()), (constant_norm, (5,)), (balanced_mean, (torch.tensor([[1.0, -1.0], [-1.0, 1.0]]),))]:
        assert fn(junk, mask, *args).item() == 0.0
        assert (weights(fn, mask, *args)[mask == 0] == 0).all()


def test_grpo_loss_uses_the_sample_mean_and_dapo_loss_the_prompt_mean():
    # ρ = 1 时，loss 对 logp 的梯度是 −A 乘上这个 token 的权重；只传一道题，所以 dapo_loss 和按题平均相同
    mask = lengths_mask([2, 6, 3])
    m2, adv, logp = mask[0], torch.tensor([1.0, -0.5, 2.0]), torch.zeros(3, 6, requires_grad=True)
    grpo_loss(logp, logp.detach(), logp.detach(), adv, m2, beta=0.0).backward()
    torch.testing.assert_close(logp.grad, -adv[:, None] * weights(sample_mean, mask)[0])
    logp.grad = None
    dapo_loss(logp, logp.detach(), adv, m2).backward()
    torch.testing.assert_close(logp.grad, -adv[:, None] * weights(prompt_mean, mask)[0])
    # 传两道题的回答（拉平成 4 行）时，dapo_loss 是整个 batch 按 token 平均
    mask = lengths_mask([2, 2], [6, 6])
    adv, logp = torch.tensor([1.0, -0.5, 2.0, -1.0]), torch.zeros(4, 6, requires_grad=True)
    dapo_loss(logp, logp.detach(), adv, mask.reshape(4, 6)).backward()
    torch.testing.assert_close(logp.grad, -adv[:, None] * weights(batch_token_mean, mask).reshape(4, 6))


def test_prompt_mean_and_batch_token_mean_differ_once_prompts_have_different_total_lengths():
    mask = lengths_mask([2, 2], [6, 6])
    wp, wb = weights(prompt_mean, mask), weights(batch_token_mean, mask)
    assert wp[0, 0, 0].item() == pytest.approx(1 / 8) and wp[1, 0, 0].item() == pytest.approx(1 / 24)
    assert wb[0, 0, 0].item() == pytest.approx(1 / 16) == wb[1, 0, 0].item()
    # 每道题的回答总长度相同时，两者一样
    same = lengths_mask([2, 6], [5, 3])
    torch.testing.assert_close(weights(prompt_mean, same), weights(batch_token_mean, same))


def test_constant_norm_gives_every_token_the_same_weight_whatever_the_length():
    mask = lengths_mask([1, 7], [4, 2], T=8)
    w = weights(constant_norm, mask, 8)
    torch.testing.assert_close(w, mask / (2 * 2 * 8))


def test_balanced_mean_gives_positives_and_negatives_their_share_of_the_group():
    # 一组 4 个回答：1 个正样本长 10，3 个负样本各长 2
    mask = lengths_mask([10, 2, 2, 2])
    adv = torch.tensor([[1.5, -0.5, -0.5, -0.5]])
    total = per_answer(weights(balanced_mean, mask, adv), mask)
    torch.testing.assert_close(total, torch.tensor([[0.25, 0.25, 0.25, 0.25]]))
    # 按 token 平均时，正样本因为长，总权重是 10/16
    torch.testing.assert_close(per_answer(weights(prompt_mean, mask), mask), torch.tensor([[10 / 16, 2 / 16, 2 / 16, 2 / 16]]))
    # 正样本变短，balanced 的总权重不变
    short = lengths_mask([1, 2, 2, 2], T=10)
    torch.testing.assert_close(per_answer(weights(balanced_mean, short, adv), short), total)


def test_balanced_mean_handles_a_group_with_only_one_sign():
    mask = lengths_mask([3, 5])
    w = weights(balanced_mean, mask, torch.tensor([[1.0, 2.0]]))
    assert torch.isfinite(w).all()
    torch.testing.assert_close(w, weights(prompt_mean, mask))


def test_balanced_mean_averages_each_side_within_its_own_group():
    # 两道题：每侧只在自己的组里平均，再对题平均；每条回答的总权重都是 1/G 再除以 Q
    mask = lengths_mask([2, 4], [1, 3])
    adv = torch.tensor([[1.0, -1.0], [1.0, -1.0]])
    total = per_answer(weights(balanced_mean, mask, adv), mask)
    torch.testing.assert_close(total, torch.full((2, 2), 0.25))
