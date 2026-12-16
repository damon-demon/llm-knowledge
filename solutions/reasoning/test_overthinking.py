import torch

from grpo_variants import overlong_penalty
from overthinking import dapo_length_reward, kimi_length_reward, l1_exact_reward

T, F = True, False


def test_kimi_gives_the_shortest_correct_answer_half_a_point_and_the_longest_minus_half():
    lengths = torch.tensor([4096, 10240, 16384])
    assert kimi_length_reward(lengths, torch.tensor([T, T, T])).tolist() == [0.5, 0.0, -0.5]


def test_kimi_never_gives_a_wrong_answer_a_bonus():
    lengths = torch.tensor([4096, 7168, 10240, 13312, 16384])
    wrong = kimi_length_reward(lengths, torch.tensor([F] * 5))
    assert wrong.tolist() == [0.0, 0.0, 0.0, -0.25, -0.5]
    right = kimi_length_reward(lengths, torch.tensor([T] * 5))
    assert (wrong <= right).all() and (wrong <= 0).all()


def test_kimi_is_zero_when_the_whole_group_has_the_same_length():
    out = kimi_length_reward(torch.tensor([12288, 12288, 12288]), torch.tensor([T, F, T]))
    assert out.dtype == torch.float32
    assert out.tolist() == [0.0, 0.0, 0.0]


def test_kimi_only_sees_lengths_relative_to_the_group():
    correct = torch.tensor([T, T, F, F])
    a = kimi_length_reward(torch.tensor([100, 200, 300, 500]), correct)
    b = kimi_length_reward(torch.tensor([100, 200, 300, 500]) * 3 + 50, correct)
    assert torch.allclose(a, b)
    # 同样 8192 个 token：在一组更长的回答里是最短的，在一组更短的回答里是最长的
    assert kimi_length_reward(torch.tensor([8192, 16384]), torch.tensor([T, T]))[0] == 0.5
    assert kimi_length_reward(torch.tensor([2048, 8192]), torch.tensor([T, T]))[1] == -0.5


def test_l1_peaks_at_the_target_and_falls_by_alpha_per_token_on_both_sides():
    lengths = torch.tensor([3096, 4096, 5096, 8192])
    right = l1_exact_reward(lengths, torch.tensor([T, T, T, T]), target=4096)
    wrong = l1_exact_reward(lengths, torch.tensor([F, F, F, F]), target=4096)
    assert torch.allclose(right, torch.tensor([0.7, 1.0, 0.7, -0.2288]))
    assert torch.allclose(right - wrong, torch.ones(4))


def test_dapo_is_flat_then_a_straight_line_down_to_minus_one():
    lengths = torch.tensor([0, 16384, 16896, 18432, 20480, 24576])
    out = dapo_length_reward(lengths)
    assert torch.allclose(out, torch.tensor([0.0, 0.0, -0.125, -0.5, -1.0, -1.0]))
    assert torch.equal(out, overlong_penalty(lengths))


def test_the_three_rewards_disagree_on_the_same_answer():
    # 一条 8192 个 token 的正确回答，组内 4096 到 16384，L1 的目标 4096
    n = torch.tensor([4096, 8192, 16384])
    ok = torch.tensor([T, T, T])
    assert abs(kimi_length_reward(n, ok)[1].item() - 1 / 6) < 1e-6
    assert abs(l1_exact_reward(n, ok, target=4096)[1].item() - (1 - 0.0003 * 4096)) < 1e-6
    assert dapo_length_reward(n)[1].item() == 0.0
