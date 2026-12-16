import torch

from glu_ffn import init_swiglu, swiglu_ffn
from moe_basics import dispatch, expert_capacity, moe_forward, topk_route


def make_experts(n, d=8, hidden=16):
    return [init_swiglu(d, hidden, seed=s) for s in range(n)]


def dense(x, w):
    return torch.as_tensor(swiglu_ffn(x.numpy(), w["W_gate"], w["W_up"], w["W_down"]))


def test_topk_route_picks_the_k_largest_and_renormalizes_the_gates():
    logits = torch.tensor([[2.0, 0.0, 1.0, -1.0], [0.0, 3.0, 0.0, 2.0]])
    gates, idx = topk_route(logits, 2)
    assert idx.tolist() == [[0, 2], [1, 3]]
    assert torch.allclose(gates.sum(dim=-1), torch.ones(2))
    probs = logits.softmax(dim=-1)
    assert torch.allclose(gates[0, 0] / gates[0, 1], probs[0, 0] / probs[0, 2])


def test_one_expert_with_top1_is_the_dense_ffn():
    torch.manual_seed(0)
    x = torch.randn(5, 8, dtype=torch.float64)
    experts = make_experts(1)
    y, keep = moe_forward(x, torch.randn(8, 1, dtype=torch.float64), experts, k=1)
    assert keep.all()
    assert torch.allclose(y, dense(x, experts[0]))


def test_dropless_output_is_the_gate_weighted_sum_of_the_chosen_experts():
    torch.manual_seed(1)
    x = torch.randn(6, 8, dtype=torch.float64)
    router_w = torch.randn(8, 4, dtype=torch.float64)
    experts = make_experts(4)
    y, _ = moe_forward(x, router_w, experts, k=2)
    gates, idx = topk_route(x @ router_w, 2)
    for t in range(6):
        ref = sum(gates[t, j] * dense(x[t], experts[idx[t, j]]) for j in range(2))
        assert torch.allclose(y[t], ref)


def test_capacity_rounds_up():
    assert expert_capacity(16, 8, 2, 1.0) == 4
    assert expert_capacity(16, 16, 1, 0.5) == 1
    assert expert_capacity(10, 4, 2, 1.25) == 7


def test_dispatch_serves_every_first_choice_before_any_second_choice():
    # token 1 的第二选择是 expert 0，排在 token 2 的第一选择（也是 expert 0）后面
    idx = torch.tensor([[0, 1], [1, 0], [0, 1]])
    assert dispatch(idx, n_experts=2, capacity=2).tolist() == [[True, True], [True, False], [True, False]]


def test_no_expert_keeps_more_than_its_capacity():
    torch.manual_seed(2)
    _, idx = topk_route(torch.randn(32, 4), 2)
    cap = expert_capacity(32, 4, 2, 1.0)
    keep = dispatch(idx, 4, cap)
    for e in range(4):
        assert ((idx == e) & keep).sum() == min((idx == e).sum(), cap)
    assert dispatch(idx, 4, expert_capacity(32, 4, 2, 4.0)).all()


def test_a_token_every_expert_dropped_gets_zero_output():
    torch.manual_seed(3)
    x = torch.randn(4, 8, dtype=torch.float64)
    router_w = torch.zeros(8, 2, dtype=torch.float64)
    router_w[:, 0] = 100.0 * x.sum(dim=0).sign()  # 让 4 个 token 都首选 expert 0
    x = x.abs() * x.sum(dim=0).sign()
    y, keep = moe_forward(x, router_w, make_experts(2), k=1, capacity_factor=0.5)
    assert keep[:, 0].tolist() == [True, False, False, False]
    assert torch.equal(y[1:], torch.zeros(3, 8, dtype=torch.float64))
    assert y[0].abs().sum() > 0


def test_the_toy_scores_of_the_figure_drop_five_assignments():
    # 和 src/lib/moe-routing.ts 的 toyScore 一样：16 个 token、8 个 expert、k = 2、容量因子 1.0
    logits = torch.tensor([[((t + 4) * (5 * e + 2)) % 19 / 4 - e / 16 for e in range(8)] for t in range(16)])
    _, idx = topk_route(logits, 2)
    keep = dispatch(idx, 8, expert_capacity(16, 8, 2, 1.0))
    assert (~keep).sum() == 5
    assert keep.sum(dim=-1).tolist() == [2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 0]
