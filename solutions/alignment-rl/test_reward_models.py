import math

import torch

from reward_models import bt_loss, last_token_reward, ranking_loss, ranking_pairs, rubric_reward


def test_bt_loss_is_log2_for_equal_scores_and_shrinks_as_the_margin_grows():
    zero = torch.zeros(3)
    torch.testing.assert_close(bt_loss(zero, zero), torch.tensor(math.log(2)))
    # r_w − r_l = 1：log(1 + e^{-1}) ≈ 0.3133；差值反过来时 log(1 + e) ≈ 1.3133
    torch.testing.assert_close(bt_loss(torch.tensor([1.0]), torch.tensor([0.0])), torch.tensor(math.log1p(math.exp(-1))))
    torch.testing.assert_close(bt_loss(torch.tensor([0.0]), torch.tensor([1.0])), torch.tensor(math.log1p(math.e)))
    # 差值很负时 sigmoid 下溢成 0，log(sigmoid(·)) 得到 −inf、loss 变成 inf；logsigmoid 不会
    torch.testing.assert_close(bt_loss(torch.tensor([-200.0]), torch.tensor([0.0])), torch.tensor(200.0))


def test_bt_loss_pushes_chosen_up_and_rejected_down_weighted_by_how_wrong_the_pair_is():
    r_w = torch.tensor([1.0, -1.0], requires_grad=True)
    r_l = torch.tensor([0.0, 0.0], requires_grad=True)
    bt_loss(r_w, r_l).backward()
    # ∂L/∂r_w = −σ(−Δ)/B：Δ = 1 时 −σ(−1)/2，排错的那对（Δ = −1）是 −σ(1)/2，梯度更大
    torch.testing.assert_close(r_w.grad, -torch.sigmoid(torch.tensor([-1.0, 1.0])) / 2)
    torch.testing.assert_close(r_l.grad, -r_w.grad)
    assert abs(r_w.grad[1]) > abs(r_w.grad[0])


def test_bt_loss_ignores_a_shift_of_all_scores():
    r_w, r_l = torch.randn(8, generator=torch.Generator().manual_seed(0)), torch.randn(8, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(bt_loss(r_w + 5.0, r_l + 5.0), bt_loss(r_w, r_l))


def test_a_ranking_of_k_answers_gives_k_choose_2_pairs_with_the_better_one_first():
    assert len(ranking_pairs(range(4))) == 6
    assert len(ranking_pairs(range(9))) == 36
    order = [2, 0, 3, 1]  # 回答 2 最好，回答 1 最差
    pairs = ranking_pairs(order)
    assert all(order.index(w) < order.index(l) for w, l in pairs)
    assert {frozenset(p) for p in pairs} == {frozenset(p) for p in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]}


def test_ranking_loss_averages_bt_loss_over_every_pair_of_the_prompt():
    rewards = torch.tensor([0.5, -1.0, 2.0, 0.0])
    order = [2, 0, 3, 1]
    expected = sum(-math.log(1 / (1 + math.exp(-(rewards[w] - rewards[l]).item()))) for w, l in [(2, 0), (2, 3), (2, 1), (0, 3), (0, 1), (3, 1)]) / 6
    torch.testing.assert_close(ranking_loss(rewards, order), torch.tensor(expected))
    # 分数完全按排序排好时，loss 比完全排反时小
    assert ranking_loss(rewards, order) < ranking_loss(rewards, order[::-1])


def test_last_token_reward_reads_the_last_real_token_under_right_padding():
    B, T, d = 2, 5, 4
    hidden = torch.randn(B, T, d, generator=torch.Generator().manual_seed(2))
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    w = torch.randn(d, generator=torch.Generator().manual_seed(3))
    expected = torch.stack([hidden[0, 2] @ w, hidden[1, 4] @ w])
    torch.testing.assert_close(last_token_reward(hidden, mask, w), expected)
    # padding 位置的隐状态改了也不影响分数
    hidden2 = hidden.clone()
    hidden2[0, 3:] += 100.0
    torch.testing.assert_close(last_token_reward(hidden2, mask, w), expected)
    torch.testing.assert_close(last_token_reward(hidden, mask, w, b=0.5), expected + 0.5)


def test_rubric_reward_is_the_weighted_pass_rate():
    weights = torch.tensor([3.0, 2.0, 1.0])
    passed = torch.tensor([[1, 0, 1], [0, 1, 1], [1, 1, 1], [0, 0, 0]])
    # 第一行是本页图里的例子：答对结论（×3）、没给依据（×2）、不超过 200 字（×1），(3 + 1) / 6
    # 第二行同样满足两条，但漏掉的是权重最大的一条：(2 + 1) / 6，不等于不加权的 2/3
    torch.testing.assert_close(rubric_reward(passed, weights), torch.tensor([4 / 6, 3 / 6, 1.0, 0.0]))
