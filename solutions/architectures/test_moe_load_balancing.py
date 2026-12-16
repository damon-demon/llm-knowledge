import math

import torch

from moe_basics import topk_route
from moe_load_balancing import (
    aux_free_update,
    biased_topk,
    expert_load,
    global_batch_aux_loss,
    micro_batch_aux_loss,
    router_losses,
    router_z_loss,
    switch_aux_loss,
)

# 和本页图里（src/lib/load-balance.ts 的 LB_LOGITS）一样的 16 个 token：前 8 个是序列 A，后 8 个是序列 B
TOY_LOGITS = torch.tensor(
    [
        [1.6, 1.0, -0.2, 0.0],
        [1.4, 1.5, -0.5, 0.1],
        [1.7, 0.9, -0.5, -0.2],
        [1.6, 1.5, 0.2, -0.3],
        [1.1, 0.7, 0.3, 0.0],
        [1.1, 1.4, 0.3, 0.0],
        [1.2, 1.8, 0.1, -0.4],
        [1.8, 1.2, 0.0, -0.2],
        [1.1, -0.1, 1.0, 0.9],
        [1.7, -0.4, 0.7, 1.4],
        [1.4, 0.1, 1.2, 0.6],
        [1.2, -0.3, 0.7, 1.5],
        [1.5, 0.4, 0.5, 1.1],
        [1.1, 0.0, 1.2, 0.3],
        [1.2, 0.1, 1.5, 0.9],
        [1.1, 0.1, 1.0, 0.7],
    ],
    dtype=torch.float64,
)
TOY_PROBS = TOY_LOGITS.softmax(dim=-1)


def toy_history(gamma=0.03, steps=10):
    bias = torch.zeros(4, dtype=torch.float64)
    out = []
    for _ in range(steps):
        _, idx = biased_topk(TOY_PROBS, bias, 1)
        out.append((bias, idx))
        if (expert_load(idx, 4) == 4).all():
            break
        bias = aux_free_update(bias, idx, gamma)
    return out


def test_aux_loss_is_one_when_balanced_and_n_when_collapsed():
    even = torch.arange(16).remainder(4)[:, None]
    assert math.isclose(switch_aux_loss(TOY_PROBS, even).item(), 1.0, rel_tol=1e-12)
    onehot = torch.zeros(16, 4, dtype=torch.float64)
    onehot[:, 0] = 1
    assert math.isclose(switch_aux_loss(onehot, torch.zeros(16, 1, dtype=torch.long)).item(), 4.0, rel_tol=1e-12)
    _, idx = biased_topk(TOY_PROBS, torch.zeros(4, dtype=torch.float64), 1)
    assert expert_load(idx, 4).tolist() == [10, 3, 2, 1]
    assert math.isclose(switch_aux_loss(TOY_PROBS, idx).item(), 1.312854, abs_tol=1e-6)


def test_top2_counts_every_assignment():
    idx = torch.tensor([[0, 1], [2, 3], [0, 1], [2, 3]])
    uniform = torch.full((4, 4), 0.25, dtype=torch.float64)
    assert math.isclose(switch_aux_loss(uniform, idx).item(), 1.0, rel_tol=1e-12)


def test_the_gradient_reaches_the_router_only_through_p():
    probs = TOY_PROBS.clone().requires_grad_()
    _, idx = biased_topk(TOY_PROBS, torch.zeros(4, dtype=torch.float64), 1)
    switch_aux_loss(probs, idx).backward()
    # f 是常数：对每个 token 的 p_i 的梯度都是 N · f_i / T
    f = torch.tensor([10, 3, 2, 1], dtype=torch.float64) / 16
    assert torch.allclose(probs.grad, (4 * f / 16).expand(16, 4))


def test_z_loss_is_the_mean_squared_logsumexp_and_sees_a_shift_the_softmax_ignores():
    zeros = torch.zeros(3, 4, dtype=torch.float64)
    assert math.isclose(router_z_loss(zeros).item(), math.log(4) ** 2, rel_tol=1e-12)
    # 每个 logit 都加 5：softmax 不变，z-loss 变大
    assert torch.allclose((TOY_LOGITS + 5).softmax(dim=-1), TOY_PROBS)
    assert router_z_loss(TOY_LOGITS + 5) > router_z_loss(TOY_LOGITS)


def test_router_losses_add_the_weighted_aux_loss_and_z_loss():
    logits = TOY_LOGITS.clone().requires_grad_()
    total = router_losses(logits, k=1)
    _, idx = topk_route(TOY_LOGITS, 1)
    expected = 0.01 * switch_aux_loss(TOY_PROBS, idx) + 0.001 * router_z_loss(TOY_LOGITS)
    assert math.isclose(total.item(), expected.item(), rel_tol=1e-12)
    total.backward()
    assert logits.grad.abs().sum() > 0


def test_the_bias_changes_which_expert_but_not_the_gate():
    gates, idx = biased_topk(TOY_PROBS[9:10], torch.zeros(4, dtype=torch.float64), 1)
    assert idx.item() == 0
    bias = torch.tensor([-0.09, 0.03, 0.03, 0.09], dtype=torch.float64)
    gates, idx = biased_topk(TOY_PROBS[9:10], bias, 1)
    assert idx.item() == 3
    assert gates.item() == TOY_PROBS[9, 3].item()
    assert math.isclose(gates.item(), 0.332, abs_tol=5e-4)


def test_the_update_lowers_overloaded_raises_underloaded_and_leaves_exact_ones_alone():
    bias = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    # 负载 6 / 4 / 4 / 2：只看符号，过载 2 个和欠载 2 个都只动 γ；e1、e2 正好是平均负载 4，不动
    idx = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3])[:, None]
    new = aux_free_update(bias, idx, gamma=0.01)
    assert torch.allclose(new, torch.tensor([0.09, 0.2, 0.3, 0.41], dtype=torch.float64))


def test_the_toy_batch_balances_in_three_updates():
    h = toy_history()
    assert [expert_load(idx, 4).tolist() for _, idx in h] == [[10, 3, 2, 1], [7, 4, 4, 1], [5, 4, 4, 3], [4, 4, 4, 4]]
    assert torch.allclose(h[-1][0], torch.tensor([-0.09, 0.03, 0.03, 0.09], dtype=torch.float64))


def test_one_micro_batch_is_the_global_batch():
    torch.manual_seed(0)
    probs = torch.randn(12, 6, dtype=torch.float64).softmax(dim=-1)
    _, idx = probs.topk(2, dim=-1)
    whole = switch_aux_loss(probs, idx).item()
    assert math.isclose(micro_batch_aux_loss(probs, idx, 1).item(), whole, rel_tol=1e-12)
    assert math.isclose(global_batch_aux_loss(probs, idx, 1).item(), whole, rel_tol=1e-12)


def test_per_sequence_statistics_penalize_a_batch_balanced_only_as_a_whole():
    first, last = toy_history()[0][1], toy_history()[-1][1]
    assert math.isclose(micro_batch_aux_loss(TOY_PROBS, last, 2).item(), 1.3412043, abs_tol=1e-6)
    assert math.isclose(global_batch_aux_loss(TOY_PROBS, last, 2).item(), 1.0, rel_tol=1e-12)
    # 一样长的 micro-batch：按整个 batch 统计就是整个 batch 的辅助损失
    assert math.isclose(global_batch_aux_loss(TOY_PROBS, first, 2).item(), switch_aux_loss(TOY_PROBS, first).item(), rel_tol=1e-12)
    assert math.isclose(micro_batch_aux_loss(TOY_PROBS, first, 2).item(), 1.4762154, abs_tol=1e-6)
