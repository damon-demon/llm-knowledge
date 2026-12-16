import math

import pytest
import torch

from entropy_collapse import clip_bounds, clip_cov_keep, token_cov, token_entropy


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_the_page_example():
    # 本页「面试追问」的计算题和「图示」的初始状态：DAPO 的 ε_low = 0.2、ε_high = 0.28
    p = torch.tensor([0.01, 0.9])
    lower, upper = clip_bounds(p)
    torch.testing.assert_close(upper, torch.tensor([0.0128, 1.0]))
    torch.testing.assert_close(lower, torch.tensor([0.008, 0.72]))
    # 对称的 ε = 0.2：0.01 只能升到 0.012，0.9 的上界 1.08 截到 1
    _, sym = clip_bounds(p, eps_high=0.2)
    torch.testing.assert_close(sym, torch.tensor([0.012, 1.0]))


def test_a_rare_token_gains_a_hundred_times_less_room_than_a_token_at_one_half():
    p = torch.tensor([0.005, 0.5])
    _, upper = clip_bounds(p)
    gain = upper - p
    assert (gain[1] / gain[0]).item() == pytest.approx(100.0)


def test_entropy_of_a_uniform_and_of_a_one_hot_distribution():
    assert token_entropy(torch.zeros(7)).item() == pytest.approx(math.log(7))
    # 极大的 logit：其余 token 的概率下溢成 0，也不出 nan
    h = token_entropy(torch.tensor([1000.0, 0.0, 0.0]))
    assert torch.isfinite(h) and h.item() == pytest.approx(0.0, abs=1e-6)
    # 被屏蔽成 −inf 的 token 不贡献熵
    masked = torch.tensor([0.0, 0.0, -math.inf, -math.inf])
    assert token_entropy(masked).item() == pytest.approx(math.log(2))


def test_entropy_matches_the_definition_and_accepts_bf16_logits():
    logits = rand(3, 11, seed=1) * 3
    p = torch.softmax(logits, -1)
    torch.testing.assert_close(token_entropy(logits), -(p * p.log()).sum(-1))
    torch.testing.assert_close(token_entropy(logits.bfloat16()), token_entropy(logits.bfloat16().float()))
    assert token_entropy(logits.bfloat16()).dtype == torch.float32


def test_entropy_backward_is_finite_for_a_huge_logit():
    # 用 log_softmax 时，下溢成 0 的概率不会让反传出 nan；先 softmax 再取 log 就会
    x = torch.tensor([1000.0, 0.0, 0.0], requires_grad=True)
    token_entropy(x).backward()
    assert torch.isfinite(x.grad).all()


def test_one_natural_gradient_step_changes_the_entropy_by_minus_eta_times_the_covariance():
    # 表格型 softmax 策略（每个 logit 是独立参数），logits 沿优势走一步 z ← z + ηA：熵的变化 ≈ −η Cov_{a∼π}(log π(a), A(a))，是一阶近似
    z, A = rand(6, seed=2), rand(6, seed=3)
    logp = torch.log_softmax(z, -1)
    pi = logp.exp()
    cov = (pi * (logp - (pi * logp).sum()) * (A - (pi * A).sum())).sum()
    err = []
    for eta in (1e-1, 1e-2):
        dh = token_entropy(z + eta * A) - token_entropy(z)
        err.append(abs(dh.item() / (-eta * cov.item()) - 1))
    # 相对误差：η = 1e-1 时约 3.2e-2，1e-2 时约 3.5e-3，和 η 成正比；η 再小，float32 的舍入就盖过了它
    assert err[1] < 2e-2 and err[1] < err[0] / 5


def test_token_cov_averages_to_the_covariance_over_valid_tokens():
    logp = -rand(2, 5, seed=4).abs()
    adv = torch.tensor([1.0, -0.5])
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0]])
    c = token_cov(logp, adv, mask)
    valid = mask > 0
    x, y = logp[valid], adv.unsqueeze(-1).expand_as(logp)[valid]
    torch.testing.assert_close(c[valid], (x - x.mean()) * (y - y.mean()))
    assert (c.sum() / mask.sum()).item() == pytest.approx(((x - x.mean()) * (y - y.mean())).mean().item())
    assert (c[~valid] == 0).all()
    # 概率最高、优势为正的 token，协方差项为正
    best = torch.where(valid[0], logp[0], torch.tensor(-math.inf)).argmax()
    assert c[0, best].item() > 0


def test_clip_cov_drops_exactly_k_tokens_and_only_among_the_candidates():
    cov = torch.linspace(-2, 8, 1000).view(10, 100)
    mask = torch.ones(10, 100)
    mask[:, 90:] = 0
    g = torch.Generator().manual_seed(0)
    keep = clip_cov_keep(cov, mask, ratio=0.01, generator=g)
    dropped = ~keep
    assert dropped.sum().item() == 9  # int(0.01 × 900)
    assert ((cov[dropped] >= 1) & (cov[dropped] <= 5)).all()
    assert (mask[dropped] == 1).all()
    # ratio = 1 时挑中的正好是区间里的全部候选：按 cov 本身，不是 |cov|
    torch.testing.assert_close(~clip_cov_keep(cov, mask, ratio=1.0), (cov >= 1) & (cov <= 5) & (mask > 0))
    # k 不超过候选的个数；ratio = 0 时一个都不挑
    cand = (cov >= 3.0) & (cov <= 3.1) & (mask > 0)
    assert cand.sum().item() == 10
    torch.testing.assert_close(~clip_cov_keep(cov, mask, ratio=1.0, low=3.0, high=3.1), cand)
    assert clip_cov_keep(cov, mask, ratio=0.0).all()
