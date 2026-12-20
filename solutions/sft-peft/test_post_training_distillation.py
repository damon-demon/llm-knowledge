import math

import pytest
import torch
import torch.nn.functional as F

from post_training_distillation import (
    MUS, SIGS, WS, figure, fit, kl, logit_kd_loss, low_tokens, opd_loss, reverse_kl, seq_kd_loss, student, teacher,
    token_reward,
)

# float64、几次 softmax 和求和：和手算的只差舍入，比较时 rtol=0、atol=1e-12
close = dict(rtol=0, atol=1e-12)
approx = dict(rel=0, abs=1e-12)
f64 = dict(dtype=torch.float64)
# 两个位置、5 个 token 的词表；数是随手写的（不用随机数）
S = torch.tensor([[1.0, 0.5, -0.3, 0.0, 2.0], [0.2, -1.0, 0.7, 1.5, 0.0]], **f64)
T = torch.tensor([[2.0, -0.5, 0.3, 1.0, 0.0], [0.0, 0.4, -0.2, 2.5, 1.0]], **f64)


def test_sequence_level_kd_is_cross_entropy_on_the_teachers_tokens():
    tok = torch.tensor([4, 3])
    logp = F.log_softmax(S, dim=-1)
    assert seq_kd_loss(S, tok).item() == pytest.approx(-(logp[0, 4] + logp[1, 3]).item() / 2, **approx)


def test_logit_kd_is_forward_kl_over_the_whole_vocabulary_with_both_sides_tempered_and_tau_squared():
    for tau in (1.0, 2.0, 0.5):
        ps = F.softmax(S / tau, dim=-1)
        pt = F.softmax(T / tau, dim=-1)
        want = tau**2 * (pt * (pt.log() - ps.log())).sum(-1).mean()
        assert logit_kd_loss(S, T, tau).item() == pytest.approx(want.item(), **approx)
    # 前向 KL：老师在前，和反向的不一样
    assert abs(logit_kd_loss(S, T).item() - reverse_kl(S, T).item()) > 1e-2
    with pytest.raises(ValueError, match='temperature 0 must be positive'):
        logit_kd_loss(S, T, 0)
    with pytest.raises(ValueError, match='temperature -1 must be positive'):
        logit_kd_loss(S, T, -1)


def test_the_logit_kd_gradient_is_tau_times_p_s_minus_p_t_per_position():
    for tau in (1.0, 2.0):
        s = S.clone().requires_grad_()
        logit_kd_loss(s, T, tau).backward()
        want = tau * (F.softmax(S / tau, dim=-1) - F.softmax(T / tau, dim=-1)) / S.shape[0]
        torch.testing.assert_close(s.grad, want, **close)


def test_the_token_reward_is_teacher_minus_student_log_probability():
    assert token_reward(math.log(0.2), math.log(0.5)) == pytest.approx(math.log(2.5), **approx)
    assert token_reward(math.log(0.5), math.log(0.2)) < 0


def test_opd_loss_weights_log_p_s_by_the_detached_reward_one_token_at_a_time():
    tok = torch.tensor([0, 3])
    ls = F.log_softmax(S, dim=-1).gather(-1, tok.unsqueeze(-1)).squeeze(-1)
    lt = F.log_softmax(T, dim=-1).gather(-1, tok.unsqueeze(-1)).squeeze(-1)
    assert opd_loss(S, tok, T).item() == pytest.approx(-((lt - ls) * ls).mean().item(), **approx)
    # 两个位置的损失是各自的平均：每个 token 只看自己的奖励（折扣为 0）
    one = [opd_loss(S[i : i + 1], tok[i : i + 1], T[i : i + 1]).item() for i in range(2)]
    assert opd_loss(S, tok, T).item() == pytest.approx(sum(one) / 2, **approx)
    # 奖励不传梯度：对学生 logits 的梯度是 −r ∇log p_S
    s = S[:1].clone().requires_grad_()
    opd_loss(s, tok[:1], T[:1]).backward()
    r = (lt - ls)[0]
    want = -r * (F.one_hot(tok[:1], 5).to(torch.float64) - F.softmax(S[:1], dim=-1))
    torch.testing.assert_close(s.grad, want, **close)


def test_in_expectation_over_the_students_tokens_the_opd_gradient_is_the_reverse_kl_gradient():
    for i in range(2):
        s0, t0 = S[i : i + 1], T[i : i + 1]
        p = F.softmax(s0, dim=-1)[0]
        g = torch.zeros_like(s0)
        # 按学生的概率把每个 token 的梯度加起来，就是精确的期望（不用采样）
        for y in range(5):
            s = s0.clone().requires_grad_()
            opd_loss(s, torch.tensor([y]), t0).backward()
            g += p[y] * s.grad
        s = s0.clone().requires_grad_()
        reverse_kl(s, t0).backward()
        torch.testing.assert_close(g, s.grad, **close)
        # 期望的损失值不是反向 KL：权重 r 不传梯度，只有梯度对得上
        assert abs(sum(p[y].item() * opd_loss(s0, torch.tensor([y]), t0).item() for y in range(5)) - reverse_kl(s0, t0).item()) > 1e-3


def test_reverse_kl_sums_over_the_whole_vocabulary_with_the_student_first():
    ps, pt = F.softmax(S, dim=-1), F.softmax(T, dim=-1)
    want = (ps * (ps.log() - pt.log())).sum(-1).mean()
    assert reverse_kl(S, T).item() == pytest.approx(want.item(), **approx)
    assert reverse_kl(S, S).item() == pytest.approx(0, abs=1e-15)
    # 批 × 位置 × 词表：每个损失在 (B, T, V) 上等于各批的平均，换错了维度会和逐批算的对不上
    S3, T3 = torch.stack([S, S.flip(0)]), torch.stack([T, T.flip(-1)])
    tok3 = torch.tensor([[4, 3], [1, 0]])
    mean = lambda f: sum(f(b) for b in range(2)) / 2
    assert seq_kd_loss(S3, tok3).item() == pytest.approx(mean(lambda b: seq_kd_loss(S3[b], tok3[b]).item()), **approx)
    assert logit_kd_loss(S3, T3, 2.0).item() == pytest.approx(mean(lambda b: logit_kd_loss(S3[b], T3[b], 2.0).item()), **approx)
    assert opd_loss(S3, tok3, T3).item() == pytest.approx(mean(lambda b: opd_loss(S3[b], tok3[b], T3[b]).item()), **approx)
    assert reverse_kl(S3, T3).item() == pytest.approx(mean(lambda b: reverse_kl(S3[b], T3[b]).item()), **approx)


def test_the_grid_covers_both_ends_and_finds_a_student_on_its_corners():
    assert (len(MUS), MUS[0], MUS[-1], len(SIGS), SIGS[0], SIGS[-1]) == (45, 0, 11, 23, 0.5, 6)
    # 图里的 kl 跳过 p 为 0 的项，只收 12 个 token 上的分布（和 ptdKL 一样）
    t = teacher(5, 0.7)
    assert kl([1.0] + [0.0] * 11, t) == pytest.approx(-math.log(t[0]), **approx)
    with pytest.raises(ValueError, match='distributions over 1 and 12 tokens, not 12'):
        kl([1.0], t)
    for mu, sig in ((11, 0.5), (0, 6), (0, 0.5), (11, 6)):
        for d in ('fwd', 'rev'):
            v, m, s, _ = fit(student(mu, sig), d)
            assert (v, m, s) == (0, mu, sig)
    with pytest.raises(ValueError, match="direction 'up' must be fwd or rev"):
        fit(teacher(5, 0.7), 'up')
    with pytest.raises(ValueError, match='peak distance 0 out of range'):
        teacher(0, 0.7)
    with pytest.raises(ValueError, match=r'weight 1 must be in \(0, 1\)'):
        teacher(5, 1)
    with pytest.raises(ValueError, match='sigma 0 must be positive'):
        student(3, 0)
    assert len(teacher(11, 0.7)) == 12
    with pytest.raises(ValueError, match='peak distance 12 out of range'):
        teacher(12, 0.7)
    with pytest.raises(ValueError, match=r'weight 0 must be in \(0, 1\)'):
        teacher(5, 0)
    with pytest.raises(ValueError, match='sigma -1 must be positive'):
        student(3, -1)
    with pytest.raises(ValueError, match='distributions over 12 and 1 tokens, not 12'):
        kl(t, [1.0])


def test_far_apart_peaks_spread_the_forward_student_over_the_low_tokens_and_keep_the_reverse_one_narrower():
    for d in range(3, 7):
        for w in WS:
            t = teacher(d, w)
            low = low_tokens(t)
            f, r = fit(t, 'fwd'), fit(t, 'rev')
            assert sum(f[3][i] for i in low) > sum(r[3][i] for i in low)
            assert r[2] < f[2]
            # 各自的方向上各自最小
            assert kl(t, f[3]) <= kl(t, r[3]) and kl(r[3], t) <= kl(f[3], t)


def test_the_figure_readouts_match_the_typescript_twin():
    assert figure(5, 0.7) == {
        'peaks': ['4.0', '9.0'], 'nLow': 6, 'tLow': '1.9%',
        'fwdAt': '5.25', 'fwdSig': '2.75', 'fwdKL': '0.596', 'fwdLow': '41.7%',
        'revAt': '4.00', 'revSig': '0.75', 'revKL': '0.361', 'revLow': '3.1%',
    }
    assert figure(2, 0.6) == {
        'peaks': ['5.5', '7.5'], 'nLow': 6, 'tLow': '0.1%',
        'fwdAt': '6.25', 'fwdSig': '1.25', 'fwdKL': '0.052', 'fwdLow': '1.6%',
        'revAt': '6.25', 'revSig': '1.25', 'revKL': '0.073', 'revLow': '1.6%',
    }
    assert figure(6, 0.7) == {
        'peaks': ['3.5', '9.5'], 'nLow': 4, 'tLow': '0.2%',
        'fwdAt': '4.25', 'fwdSig': '4.00', 'fwdKL': '0.703', 'fwdLow': '31.8%',
        'revAt': '3.50', 'revSig': '0.75', 'revKL': '0.362', 'revLow': '0.4%',
    }
    assert figure(5, 0.9)['fwdAt'] == '4.50' and figure(5, 0.9)['revKL'] == '0.110'


def test_no_readout_lies_near_a_rounding_midpoint_and_no_teacher_probability_near_one_percent():
    worst, near = 1.0, 1.0
    for d in range(2, 7):
        for w in WS:
            t = teacher(d, w)
            low = low_tokens(t)
            f, r = fit(t, 'fwd'), fit(t, 'rev')
            for x, dec in [(f[0], 3), (r[0], 3)] + [(100 * sum(p[i] for i in low), 1) for p in (t, f[3], r[3])]:
                u = x * 10**dec
                worst = min(worst, abs(u - math.floor(u) - 0.5))
            near = min(near, min(abs(x - 0.01) for x in t))
    assert worst > 1e-3 and near > 1e-3
