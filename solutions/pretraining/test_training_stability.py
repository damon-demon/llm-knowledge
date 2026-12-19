import math

import pytest
import torch

from training_stability import (
    TOY_LOGITS,
    TOY_TARGET,
    SpikeGuard,
    bf16_spacing,
    cross_entropy,
    figure_readouts,
    log_z,
    train_with_rollback,
    z_loss,
    z_loss_grad,
)

# 三行 logit（batch 是 3）：第一行是本页图里的 16 个 logit
LOGITS = torch.stack([TOY_LOGITS, 2.5 * TOY_LOGITS - 7, 0.5 * TOY_LOGITS.flip(0) + 3])
TARGET = torch.tensor([TOY_TARGET, 5, 11])


def test_log_z_matches_logsumexp_and_survives_float32_logits_above_88():
    torch.testing.assert_close(log_z(LOGITS), torch.logsumexp(LOGITS, dim=-1), rtol=0, atol=1e-12)
    big = torch.tensor([[100.0, 99.0, 0.0]], dtype=torch.float32)
    # 不减最大值的话 exp(100) 在 float32 里是 inf
    assert torch.isinf(big.exp().sum())
    assert math.isclose(log_z(big).item(), 100 + math.log(1 + math.exp(-1) + math.exp(-100)), rel_tol=1e-6)


def test_cross_entropy_matches_torch_and_does_not_move_when_every_logit_moves_by_the_same_amount():
    ce = cross_entropy(LOGITS, TARGET)
    torch.testing.assert_close(ce, torch.nn.functional.cross_entropy(LOGITS, TARGET), rtol=0, atol=1e-12)
    for c in (-32.0, -4.0, 5.0, 8.0):
        torch.testing.assert_close(cross_entropy(LOGITS + c, TARGET), ce, rtol=0, atol=1e-12)
    # float32 的 logit 到 100 也算得出来
    big = torch.tensor([[100.0, 99.0, 0.0]], dtype=torch.float32)
    assert math.isclose(cross_entropy(big, torch.tensor([1])).item(), 1 + math.log(1 + math.exp(-1)), rel_tol=1e-5)


def test_z_loss_is_c_z_times_log_z_squared_and_adding_c_turns_log_z_into_log_z_plus_c():
    lz = torch.logsumexp(LOGITS, dim=-1)
    assert math.isclose(z_loss(LOGITS, 1e-4).item(), 1e-4 * lz.pow(2).mean().item(), rel_tol=1e-12)
    for c in (-8.0, 5.0):
        assert math.isclose(z_loss(LOGITS + c, 1e-4).item(), 1e-4 * (lz + c).pow(2).mean().item(), rel_tol=1e-12)
    # 本页图里的 16 个 logit：log Z 是正的（3.56），每个 logit 加 5，z-loss 变大
    one = TOY_LOGITS.unsqueeze(0)
    assert log_z(one).item() > 0
    assert z_loss(one + 5, 1e-4) > z_loss(one, 1e-4)
    # 减掉各自的 log Z 以后 log Z 是 0，z-loss 也是 0
    assert z_loss(LOGITS - lz.unsqueeze(-1), 1e-4).item() == pytest.approx(0, abs=1e-24)


def test_the_analytic_gradient_matches_autograd():
    for c_z in (1e-5, 1e-4, 1e-3):
        z = LOGITS.clone().requires_grad_(True)
        z_loss(z, c_z).backward()
        torch.testing.assert_close(z_loss_grad(LOGITS, c_z), z.grad, rtol=1e-12, atol=1e-18)
    # (batch, 序列, 词表) 的 logit：和 z_loss 一样按所有 token 平均
    z3 = LOGITS.reshape(1, 3, 16).clone().requires_grad_(True)
    z_loss(z3, 1e-4).backward()
    torch.testing.assert_close(z_loss_grad(LOGITS.reshape(1, 3, 16), 1e-4), z3.grad, rtol=1e-12, atol=1e-18)


def test_each_row_of_the_z_loss_gradient_sums_to_2_c_z_log_z_and_the_cross_entropy_gradient_to_0():
    g = z_loss_grad(LOGITS, 1e-4)
    torch.testing.assert_close(g.sum(dim=-1), 2e-4 * torch.logsumexp(LOGITS, dim=-1) / 3, rtol=1e-12, atol=0)
    z = LOGITS.clone().requires_grad_(True)
    cross_entropy(z, TARGET).backward()
    torch.testing.assert_close(z.grad.sum(dim=-1), torch.zeros(3, dtype=torch.float64), rtol=0, atol=1e-15)
    # z-loss 的梯度每一行都和那一行的 log Z 同号：log Z 是负的那一行，梯度下降把所有 logit 一起往上推
    lz = torch.logsumexp(LOGITS, dim=-1)
    assert (lz < 0).any() and (lz > 0).any()
    assert (torch.sign(g) == torch.sign(lz).unsqueeze(-1)).all()


def test_bf16_spacing_is_2_to_the_e_minus_7_and_matches_what_storing_in_bf16_does():
    for x, want in ((1.0, 2**-7), (1.99, 2**-7), (2.0, 2**-6), (-3.0, 2**-6), (0.75, 2**-8), (300.0, 2.0), (32.0, 0.25), (31.999, 0.125)):
        assert bf16_spacing(x).item() == want, x
    for x in (1.0, 3.0, 40.0, 300.0, -24.5, 0.375):
        sp = bf16_spacing(x).item() * math.copysign(1, x)
        assert torch.tensor(x).bfloat16().item() == x
        # 不到半个间距舍回 x，超过半个间距进到下一个数
        assert torch.tensor(x + 0.49 * sp).bfloat16().item() == x
        assert torch.tensor(x + 0.51 * sp).bfloat16().item() == x + sp


def test_the_figure_readouts():
    assert figure_readouts(0, 1.0, 1e-4) == ["3.56", "1.158", "1.27×10⁻³", "7.12×10⁻⁴", "2.50", "[2, 4)", "0.015625"]
    assert figure_readouts(-32, 1.0, 1e-4) == ["−28.44", "1.158", "8.09×10⁻²", "−5.69×10⁻³", "34.50", "[32, 64)", "0.25"]
    assert figure_readouts(8, 3.0, 1e-3) == ["15.47", "0.268", "2.39×10⁻¹", "3.09×10⁻²", "15.20", "[8, 16)", "0.0625"]
    assert figure_readouts(-16, 0.5, 1e-5) == ["−13.01", "1.787", "1.69×10⁻³", "−2.60×10⁻⁴", "17.25", "[16, 32)", "0.125"]
    assert figure_readouts(0, 3.0, 0.0) == ["7.47", "0.268", "0", "0", "7.50", "[4, 8)", "0.03125"]
    assert figure_readouts(-4, 1.0, 1e-4) == ["−0.44", "1.158", "1.96×10⁻⁵", "−8.85×10⁻⁵", "6.50", "[4, 8)", "0.03125"]


def test_spike_guard_compares_with_the_running_average_not_with_the_previous_step():
    guard = SpikeGuard(beta=0.9, ratio=2.0)
    # 第 3 步碰巧很低，第 4 步回到正常：和上一步比是 3.3 倍，和平均比不到 2 倍
    assert [guard.is_spike(x) for x in (2.0, 2.0, 0.6, 2.0)] == [False, False, False, False]
    avg = guard.avg
    assert math.isclose(avg, 0.9 * (0.9 * 2.0 + 0.1 * 0.6) + 0.1 * 2.0)
    assert guard.is_spike(5.0)
    # spike 那一步不进平均
    assert guard.avg == avg
    assert not guard.is_spike(2.1)
    # beta 不是默认值时平均跟着变（0.5 · 2.0 + 0.5 · 1.0），正好是平均的 ratio 倍不算 spike
    other = SpikeGuard(beta=0.5, ratio=2.0)
    assert [other.is_spike(x) for x in (2.0, 1.0)] == [False, False]
    assert other.avg == 1.5
    assert not other.is_spike(3.0)


# 正常的 batch 目标在 0.9 和 1.1 之间交替，第 41 到 43 个是坏数据
TARGETS = [0.9 if i % 2 == 0 else 1.1 for i in range(80)]
for i in (41, 42, 43):
    TARGETS[i] = 4.0


def test_a_spike_rolls_back_to_the_latest_checkpoint_and_skips_the_batches_after_it():
    w, used, events = train_with_rollback(TARGETS, n_updates=60, lr=0.1, guard=SpikeGuard(), ckpt_every=10, skip=5)
    # 第 41 次更新前看到坏数据：回到第 40 次更新时存的 checkpoint，跳过第 40 到 44 个 batch
    assert events == [(41, 40, [40, 41, 42, 43, 44])]
    assert used == list(range(40)) + list(range(45, 65))
    # 恢复以后和直接在去掉这 5 个 batch 的数据上训练完全一样
    clean = TARGETS[:40] + TARGETS[45:]
    w_ref, used_ref, events_ref = train_with_rollback(clean, n_updates=60, lr=0.1, guard=SpikeGuard(), ckpt_every=10, skip=5)
    assert events_ref == []
    assert torch.equal(w, w_ref)
    assert abs(w.item() - 1) < 0.01
    # 每 7 次更新存一个 checkpoint 时回到第 35 次更新时的那个，跳 9 个刚好盖到第 43 个
    _, used, events = train_with_rollback(TARGETS, n_updates=60, lr=0.1, guard=SpikeGuard(), ckpt_every=7, skip=9)
    assert events == [(41, 35, list(range(35, 44)))]
    assert used == list(range(35)) + list(range(44, 69))
    # 学习率和更新次数换了，结果跟着变：30 次更新碰不到坏数据，和手算的梯度下降一样
    w, used, events = train_with_rollback(TARGETS, n_updates=30, lr=0.5, guard=SpikeGuard(), ckpt_every=10, skip=5)
    w_ref = 1.0
    for t in TARGETS[:30]:
        w_ref -= 0.5 * (w_ref - t)
    assert events == [] and used == list(range(30))
    assert w.item() == pytest.approx(w_ref, abs=1e-12)


def test_skipping_too_few_batches_runs_into_the_bad_data_again():
    with pytest.raises(RuntimeError):
        train_with_rollback(TARGETS, n_updates=60, lr=0.1, guard=SpikeGuard(), ckpt_every=10, skip=2)
    # 跳 4 个刚好盖到第 43 个
    _, used, events = train_with_rollback(TARGETS, n_updates=60, lr=0.1, guard=SpikeGuard(), ckpt_every=10, skip=4)
    assert events == [(41, 40, [40, 41, 42, 43])]
    assert used[40] == 44
    # 要回滚 1 次时，上限 0 报错，上限 1 不报错
    with pytest.raises(RuntimeError):
        train_with_rollback(TARGETS, n_updates=60, lr=0.1, guard=SpikeGuard(), ckpt_every=10, skip=4, max_rollbacks=0)
    _, _, events = train_with_rollback(TARGETS, n_updates=60, lr=0.1, guard=SpikeGuard(), ckpt_every=10, skip=4, max_rollbacks=1)
    assert events == [(41, 40, [40, 41, 42, 43])]
