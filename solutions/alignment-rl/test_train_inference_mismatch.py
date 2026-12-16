import math

import pytest
import torch

from grpo_variants import dapo_loss
from train_inference_mismatch import corrected_pg_loss, mismatch_log_ratio, seq_weights, token_mask, token_tis

# 本页「图示」第 2 步：sampler 给的概率 μ，trainer 在同一份权重上重算的概率 π
MU = [0.62, 0.15, 0.88, 0.01, 0.47, 0.71]
PI = [0.63, 0.15, 0.88, 0.06, 0.46, 0.72]


def page_example():
    lt = torch.tensor([PI], dtype=torch.float64).log()
    li = torch.tensor([MU], dtype=torch.float64).log()
    return mismatch_log_ratio(lt, li, torch.ones(1, 6, dtype=torch.float64))


def test_the_page_example():
    # 本页「面试追问」的计算题：C = 5，mask 的区间是 [0.5, 5]
    m = torch.ones(1, 6, dtype=torch.float64)
    log_rho = page_example()
    rho = log_rho.exp()
    assert rho[0, 3].item() == pytest.approx(6.0)
    tis = token_tis(log_rho, m, c=5.0)
    msk = token_mask(log_rho, m, low=0.5, high=5.0)
    others = [0, 1, 2, 4, 5]
    assert tis[0, 3].item() == pytest.approx(5.0)
    assert msk[0, 3].item() == 0
    torch.testing.assert_close(tis[0, others], rho[0, others])
    torch.testing.assert_close(msk[0, others], rho[0, others])
    # 整条回答：6 个比值之积 6.05，超过 5；序列级 TIS 截到 5，序列级 mask 丢掉整条
    seq_tis, seq_mis = seq_weights(log_rho, c=5.0)
    assert rho.prod().item() == pytest.approx(6.0511, abs=1e-4)
    assert seq_tis.item() == pytest.approx(5.0)
    assert seq_mis.item() == 0
    # C = 7 时整条回答留下，权重就是 6.05
    assert seq_weights(log_rho, c=7.0)[1].item() == pytest.approx(6.0511, abs=1e-4)


def test_both_ends_of_the_range_are_kept():
    m = torch.ones(1, 4)
    log_rho = torch.tensor([[math.log(5.0), math.log(0.5), math.log(5.01), math.log(0.49)]])
    torch.testing.assert_close(token_tis(log_rho, m, c=5.0), torch.tensor([[5.0, 0.5, 5.0, 0.49]]))
    torch.testing.assert_close(token_mask(log_rho, m, low=0.5, high=5.0), torch.tensor([[5.0, 0.5, 0.0, 0.0]]))
    # TIS 只有上限：比值很小的 token 原样保留
    assert token_tis(torch.tensor([[math.log(0.01)]]), torch.ones(1, 1), c=5.0).item() == pytest.approx(0.01)
    # 序列级 mask 只设上限：比值正好等于 C 的回答留下，比值很小的回答也留下
    assert seq_weights(torch.tensor([[math.log(5.0)]]), c=5.0)[1].item() == pytest.approx(5.0)
    assert seq_weights(torch.tensor([[math.log(0.01)]]), c=5.0)[1].item() == pytest.approx(0.01)
    # 比值上溢成 inf 时 mask 的权重是 0，不是 NaN（inf 乘 False 得 NaN）
    seq_tis, seq_mis = seq_weights(torch.full((1, 100), 0.9), c=5.0)  # 序列的 log ρ 是 90，float32 里 exp(90) 是 inf
    assert seq_tis.item() == 5.0 and seq_mis.item() == 0
    assert token_mask(torch.tensor([[100.0]]), torch.ones(1, 1), low=0.5, high=5.0).item() == 0


def test_padding_gets_no_weight_and_does_not_enter_the_sequence_ratio():
    lt = torch.tensor([PI + [-0.1, 5.0]]).log_softmax(-1)  # padding 位置上的数没有意义
    li = torch.tensor([MU + [-30.0, 2.0]]).log_softmax(-1)
    mask = torch.tensor([[1.0] * 6 + [0.0, 0.0]])
    log_rho = mismatch_log_ratio(lt, li, mask)
    assert (log_rho[0, 6:] == 0).all()
    assert (token_tis(log_rho, mask, c=5.0)[0, 6:] == 0).all()
    assert (token_mask(log_rho, mask, low=0.5, high=5.0)[0, 6:] == 0).all()
    # 序列比值只看前 6 个 token
    rho_seq = (lt[0, :6] - li[0, :6]).exp().prod()
    assert seq_weights(log_rho, c=100.0)[0].item() == pytest.approx(rho_seq.item(), rel=1e-5)
    # padding 上是 −inf 也一样：按 mask 选，不是乘 mask（−inf 减 −inf 再乘 0 得 NaN）
    lt_inf, li_inf = lt.clone(), li.clone()
    lt_inf[0, 6:], li_inf[0, 6:] = -math.inf, -math.inf
    log_rho_inf = mismatch_log_ratio(lt_inf, li_inf, mask)
    assert (log_rho_inf[0, 6:] == 0).all()
    assert seq_weights(log_rho_inf, c=100.0)[0].item() == pytest.approx(rho_seq.item(), rel=1e-5)
    # loss 里的 PPO 比值也按 mask 选：padding 上的 logprob 是 −inf 时，loss 和梯度都不是 NaN
    lp = lt_inf.clone().requires_grad_()
    loss = corrected_pg_loss(lp, lt_inf, torch.tensor([1.0]), torch.ones(1, 1), mask)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(lp.grad).all()


def test_the_weights_carry_no_gradient_and_scale_each_token_s_gradient():
    g = torch.Generator().manual_seed(0)
    lt = torch.randn(3, 5, generator=g).requires_grad_()
    li = lt.detach() + 0.3 * torch.randn(3, 5, generator=g)
    mask = torch.ones(3, 5)
    mask[0, 3:] = 0
    log_rho = mismatch_log_ratio(lt, li, mask)
    w = token_tis(log_rho, mask, c=1.2)
    assert not log_rho.requires_grad and not w.requires_grad
    logp = (lt.detach() + 0.1 * torch.randn(3, 5, generator=g)).requires_grad_()
    old, adv = lt.detach(), torch.tensor([1.0, -0.5, 2.0])
    (g_w,) = torch.autograd.grad(corrected_pg_loss(logp, old, adv, w, mask), logp)
    (g_1,) = torch.autograd.grad(corrected_pg_loss(logp, old, adv, torch.ones(3, 5), mask), logp)
    torch.testing.assert_close(g_w, w * g_1)


def test_exact_importance_weights_are_unbiased_and_truncation_loses_the_leak():
    # 一个 token 位置上的完整分布：μ 是 sampler 的，π 是 trainer 的；按 μ 取期望，精确求和，不抽样
    mu = torch.tensor([0.5, 0.3, 0.15, 0.05], dtype=torch.float64)
    pi = torch.tensor([0.4, 0.3, 0.1, 0.2], dtype=torch.float64)
    f = torch.tensor([1.0, -2.0, 3.0, 0.5], dtype=torch.float64)
    log_rho = (pi.log() - mu.log()).unsqueeze(0)
    ones = torch.ones_like(log_rho)
    exact = log_rho.exp()[0]
    assert (mu * exact * f).sum().item() == pytest.approx((pi * f).sum().item())
    # 截到 C 以后，权重的期望少了 leak：trainer 在 C·μ 之上的那部分概率
    c = 2.0
    leak = (pi - c * mu).clamp(min=0).sum()
    assert leak.item() == pytest.approx(0.1)
    assert (mu * token_tis(log_rho, ones, c)[0]).sum().item() == pytest.approx(1 - leak.item())
    # mask 丢掉出界的 token：权重的期望就是 π 在区间里的概率
    assert (mu * token_mask(log_rho, ones, 0.5, c)[0]).sum().item() == pytest.approx(0.8)


def test_the_sequence_ratio_drifts_away_from_one_as_the_response_gets_longer():
    g = torch.Generator().manual_seed(1)
    sigma = 0.05
    # 每个 token 的 log ρ 是标准差 0.05 的独立噪声：10 个 token 时几乎没有回答出 [0.5, 2]，1000 个 token 时约 2/3 出界
    for T, lo, hi in [(10, 0.0, 0.01), (1000, 0.6, 0.72)]:
        log_rho = sigma * torch.randn(4000, T, generator=g, dtype=torch.float64)
        seq_tis, _ = seq_weights(log_rho, c=1e9)
        # log ρ_seq 是 T 个独立小偏差之和，标准差约为 σ√T
        assert seq_tis.log().std().item() == pytest.approx(sigma * math.sqrt(T), rel=0.05)
        far = ((seq_tis > 2) | (seq_tis < 0.5)).double().mean().item()
        assert lo <= far <= hi, (T, far)


def test_with_unit_weights_the_loss_is_the_token_mean_ppo_objective():
    g = torch.Generator().manual_seed(2)
    logp = torch.randn(4, 6, generator=g).requires_grad_()
    old = logp.detach() + 0.2 * torch.randn(4, 6, generator=g)
    adv, mask = torch.tensor([1.0, -1.0, 0.5, 2.0]), torch.ones(4, 6)
    mask[1, 4:] = 0
    torch.testing.assert_close(corrected_pg_loss(logp, old, adv, torch.ones(4, 1), mask), dapo_loss(logp, old, adv, mask, eps_low=0.2, eps_high=0.2))
    # 序列级权重是 (N, 1)：同一条回答的所有 token 共用一个权重
    w_seq, _ = seq_weights(0.1 * torch.randn(4, 6, generator=g), c=5.0)
    assert w_seq.shape == (4, 1)
    torch.testing.assert_close(corrected_pg_loss(logp, old, adv, w_seq, mask), corrected_pg_loss(logp, old, adv, w_seq.expand(4, 6), mask))
