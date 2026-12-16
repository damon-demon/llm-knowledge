import math

import pytest
import torch

from grpo_variants import cispo_loss, dapo_loss, dr_grpo_advantages, gspo_loss, gspo_ratio, keep_groups, overlong_penalty, rloo_advantages
from ppo_dpo_grpo import grpo_advantages, grpo_loss


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def t(*rows):
    return torch.tensor(rows, dtype=torch.float32)


def grad_of(fn, x):
    x = x.clone().requires_grad_()
    fn(x).backward()
    return x.grad


def test_rloo_is_the_mean_only_advantage_times_g_over_g_minus_one():
    r = rand(3, 5)
    torch.testing.assert_close(rloo_advantages(r), 5 / 4 * dr_grpo_advantages(r))
    # 逐个核对：第 i 个回答减去其余 4 个的平均
    for i in range(5):
        others = torch.cat([r[:, :i], r[:, i + 1 :]], dim=1)
        torch.testing.assert_close(rloo_advantages(r)[:, i], r[:, i] - others.mean(dim=1))


def test_the_page_example():
    # 本页「面试追问」的计算题：一组 4 个回答只有第一个对；另一组对了两个
    r = t([1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0])
    h = math.sqrt(3) / 2  # 0.866
    torch.testing.assert_close(grpo_advantages(r), t([1.5, -0.5, -0.5, -0.5], [h, h, -h, -h]), atol=1e-5, rtol=0)
    torch.testing.assert_close(dr_grpo_advantages(r), t([0.75, -0.25, -0.25, -0.25], [0.5, 0.5, -0.5, -0.5]))
    torch.testing.assert_close(rloo_advantages(r), t([1.0, -1 / 3, -1 / 3, -1 / 3], [2 / 3, 2 / 3, -2 / 3, -2 / 3]))


def test_dividing_by_std_gives_every_group_the_same_total_weight():
    # 除以（无偏的）std 以后，每组优势的平方和都是 G − 1；只减均值时，平方和就是组内的离差平方和
    r = t([1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0])
    torch.testing.assert_close((grpo_advantages(r) ** 2).sum(dim=1), t(3.0, 3.0), atol=1e-4, rtol=0)
    torch.testing.assert_close((dr_grpo_advantages(r) ** 2).sum(dim=1), t(0.75, 1.0))


def test_dynamic_sampling_drops_the_groups_that_are_all_right_or_all_wrong():
    r = t([1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0], [1.0, -1.0, -1.0, -1.0])
    assert keep_groups(r).tolist() == [False, False, True]
    # 被丢掉的组优势全是 0：留在 batch 里只会让有梯度的样本变少
    assert (grpo_advantages(r)[:2] == 0).all()
    assert (dr_grpo_advantages(r)[:2] == 0).all()


@pytest.mark.parametrize("length, penalty", [(10000, 0.0), (16384, 0.0), (18432, -0.5), (20480, -1.0), (30000, -1.0)])
def test_the_overlong_penalty_ramps_down_over_the_last_4096_tokens(length, penalty):
    assert overlong_penalty(torch.tensor([float(length)])).item() == pytest.approx(penalty)


def test_clip_higher_keeps_the_gradient_of_a_token_whose_ratio_is_1_25():
    # ρ = 1.25、A > 0：对称的 ε = 0.2 已经 clip（梯度 0），ε_high = 0.28 还没有
    old, mask, adv = torch.zeros(1, 1), torch.ones(1, 1), t(1.0)
    logp = torch.full((1, 1), math.log(1.25))
    assert grad_of(lambda x: dapo_loss(x, old, adv, mask, eps_high=0.2), logp).item() == 0.0
    assert grad_of(lambda x: dapo_loss(x, old, adv, mask), logp).item() == pytest.approx(-1.25)
    # A < 0 时下界照旧是 1 − 0.2：ρ = 0.75 已经越过，梯度 0
    assert grad_of(lambda x: dapo_loss(x, old, -adv, mask), torch.full((1, 1), math.log(0.75))).item() == 0.0


def test_the_token_level_loss_gives_every_token_the_same_weight():
    # 两条回答，长 2 和 6，优势 +1 和 −1，ρ = 1
    mask = t([1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1])
    logp, adv = torch.zeros(2, 6), t(1.0, -1.0)
    g = grad_of(lambda x: dapo_loss(x, logp, adv, mask), logp)
    torch.testing.assert_close(g, -adv[:, None] * mask / 8)
    # GRPO（β = 0）先在回答内平均：短回答每个 token 的权重是长回答的 3 倍
    g_grpo = grad_of(lambda x: grpo_loss(x, logp, logp, adv, mask, beta=0.0), logp)
    torch.testing.assert_close(g_grpo, -adv[:, None] * mask / t([2.0], [6.0]) / 2)


def test_with_equal_lengths_and_a_symmetric_clip_dapo_is_grpo_without_kl():
    logp, old = rand(3, 5, seed=1), rand(3, 5, seed=2)
    adv, mask = rand(3, seed=3), torch.ones(3, 5)
    torch.testing.assert_close(dapo_loss(logp, old, adv, mask, eps_high=0.2), grpo_loss(logp, old, old, adv, mask, beta=0.0))


def test_the_gspo_ratio_is_the_geometric_mean_of_the_token_ratios_and_ignores_padding():
    old = torch.zeros(2, 3)
    logp = torch.log(t([2.0, 0.5, 8.0], [2.0, 8.0, 123.0]))
    mask = t([1, 1, 1], [1, 1, 0])
    torch.testing.assert_close(gspo_ratio(logp, old, mask), t(2.0, 4.0))  # (2 × 0.5 × 8)^(1/3)，(2 × 8)^(1/2)


def test_gspo_gives_every_token_of_an_answer_the_same_weight():
    old = torch.zeros(2, 4)
    logp = rand(2, 4, seed=4) * 1e-4  # s 离 1 很近，不触发 clip
    mask = t([1, 1, 0, 0], [1, 1, 1, 1])
    adv = t(1.0, -1.0)
    g = grad_of(lambda x: gspo_loss(x, old, adv, mask), logp)
    s = gspo_ratio(logp, old, mask)
    torch.testing.assert_close(g, -(s * adv)[:, None] * mask / mask.sum(-1, keepdim=True) / 2)


def test_gspo_clips_a_whole_answer():
    # s = 1.001 > 1 + 4e-4、A > 0：整条回答的每个 token 都没有梯度
    old, logp = torch.zeros(1, 3), torch.full((1, 3), math.log(1.001))
    g = grad_of(lambda x: gspo_loss(x, old, t(1.0), torch.ones(1, 3)), logp)
    assert (g == 0).all()


def test_cispo_keeps_the_gradient_of_the_tokens_that_ppo_clips():
    old, mask = torch.zeros(1, 1), torch.ones(1, 1)
    # ρ = 2、A > 0：DAPO 已经 clip（梯度 0）；CISPO 的权重截到 1 + ε_high = 1.28，梯度还在
    logp = torch.full((1, 1), math.log(2.0))
    assert grad_of(lambda x: dapo_loss(x, old, t(1.0), mask), logp).item() == 0.0
    assert grad_of(lambda x: cispo_loss(x, old, t(1.0), mask, eps_high=0.28), logp).item() == pytest.approx(-1.28)
    # ρ = 0.5、A < 0：DAPO 被下界 clip；CISPO 没有下界，权重就是 0.5
    logp = torch.full((1, 1), math.log(0.5))
    assert grad_of(lambda x: dapo_loss(x, old, t(-1.0), mask), logp).item() == 0.0
    assert grad_of(lambda x: cispo_loss(x, old, t(-1.0), mask, eps_high=0.28), logp).item() == pytest.approx(0.5)
    # ρ = 2、A < 0：DAPO 不 clip，梯度是 −A·ρ = 2；CISPO 照样把权重截到 1.28
    logp = torch.full((1, 1), math.log(2.0))
    assert grad_of(lambda x: dapo_loss(x, old, t(-1.0), mask), logp).item() == pytest.approx(2.0)
    assert grad_of(lambda x: cispo_loss(x, old, t(-1.0), mask, eps_high=0.28), logp).item() == pytest.approx(1.28)


def test_without_clipping_cispo_has_the_same_gradient_as_dapo():
    old = rand(2, 5, seed=5)
    logp = old + rand(2, 5, seed=6) * 0.05  # ρ 离 1 不远，两边的 clip 都不生效
    mask = t([1, 1, 1, 0, 0], [1, 1, 1, 1, 1])
    adv = t(0.7, -1.2)
    g_c = grad_of(lambda x: cispo_loss(x, old, adv, mask, eps_high=0.28), logp)
    g_d = grad_of(lambda x: dapo_loss(x, old, adv, mask), logp)
    torch.testing.assert_close(g_c, g_d)
