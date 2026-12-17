import pytest
import torch

from deltanet_family import chunkwise_delta, delta_step, gated_delta_step, kda_step, linear_step, recurrent
from linear_attention import recurrent_form


def f64(*x):
    return torch.tensor(x, dtype=torch.float64)


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def make(T=10, dk=3, dv=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = unit(torch.randn(T, dk, generator=g, dtype=torch.float64))
    k = unit(torch.randn(T, dk, generator=g, dtype=torch.float64))
    v = torch.randn(T, dv, generator=g, dtype=torch.float64)
    beta = torch.rand(T, generator=g, dtype=torch.float64)
    alpha = torch.rand(T, dk, generator=g, dtype=torch.float64) * 0.5 + 0.5
    return q, k, v, beta, alpha


def state(dk=3, dv=4, seed=1):
    return torch.randn(dv, dk, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


K1 = unit(f64(1.0, 2.0, 2.0))
V1 = f64(1.0, -2.0, 0.5, 3.0)
EYE = torch.eye(3, dtype=torch.float64)


def test_delta_overwrites_a_unit_key_and_leaves_orthogonal_keys_alone():
    S = state()
    new = delta_step(S, K1, V1, 1.0)
    torch.testing.assert_close(new @ K1, V1)
    ortho = f64(2.0, -1.0, 0.0)  # 和 K1 正交
    torch.testing.assert_close(new @ ortho, S @ ortho)
    # β = 0.5：读出的值从旧值往 v 走一半
    torch.testing.assert_close(delta_step(S, K1, V1, 0.5) @ K1, S @ K1 + 0.5 * (V1 - S @ K1))


def test_delta_is_one_gradient_step_on_the_regression_loss():
    S = state().requires_grad_()
    loss = 0.5 * ((S @ K1 - V1) ** 2).sum()
    (grad,) = torch.autograd.grad(loss, S)
    torch.testing.assert_close(delta_step(S.detach(), K1, V1, 0.3), S.detach() - 0.3 * grad)


def test_the_closed_forms_and_the_transposed_kda_paper_form():
    S, beta, alpha = state(), 0.7, f64(0.9, 0.5, 0.2)
    house = EYE - beta * torch.outer(K1, K1)
    write = beta * torch.outer(V1, K1)
    torch.testing.assert_close(delta_step(S, K1, V1, beta), S @ house + write)
    torch.testing.assert_close(gated_delta_step(S, K1, V1, beta, 0.6), 0.6 * S @ house + write)
    torch.testing.assert_close(kda_step(S, K1, V1, beta, alpha), S @ torch.diag(alpha) @ house + write)
    # 2510.26692 的写法：状态是 d_k × d_v，S_t = (I − β k kᵀ) Diag(α) S_{t−1} + β k vᵀ
    paper = house @ torch.diag(alpha) @ S.T + beta * torch.outer(K1, V1)
    torch.testing.assert_close(kda_step(S, K1, V1, beta, alpha), paper.T)


def test_reductions():
    S, alpha = state(), f64(1.0, 1.0, 0.25)
    # 门为 1 时 Gated DeltaNet 就是 DeltaNet；通道门都相同时 KDA 就是 Gated DeltaNet
    torch.testing.assert_close(gated_delta_step(S, K1, V1, 0.7, 1.0), delta_step(S, K1, V1, 0.7))
    torch.testing.assert_close(kda_step(S, K1, V1, 0.7, f64(0.4, 0.4, 0.4)), gated_delta_step(S, K1, V1, 0.7, 0.4))
    # β = 0 时只剩衰减
    torch.testing.assert_close(delta_step(S, K1, V1, 0.0), S)
    torch.testing.assert_close(gated_delta_step(S, K1, V1, 0.0, 0.4), 0.4 * S)
    torch.testing.assert_close(kda_step(S, K1, V1, 0.0, alpha), S * alpha)
    # 门为 0：整个状态清空，只剩这一次写入
    torch.testing.assert_close(gated_delta_step(S, K1, V1, 0.7, 0.0), 0.7 * torch.outer(V1, K1))


def test_the_gate_acts_before_the_write():
    S = state()
    torch.testing.assert_close(gated_delta_step(S, K1, V1, 1.0, 0.5) @ K1, V1)
    torch.testing.assert_close(kda_step(S, K1, V1, 1.0, f64(0.3, 0.6, 0.9)) @ K1, V1)


def test_the_figure_toy():
    # 本页图里的玩具（src/lib/delta-toy.ts 也算了一遍）：依次写 k₁→v₁、k₂→v₂、k₃→v₃，再写 k₁→v₁′，β 都是 1；只有最后一步带门
    K, V = torch.eye(3, dtype=torch.float64), torch.eye(4, dtype=torch.float64)
    ch = f64(1.0, 1.0, 0.25)
    rules = {
        'linear': lambda S, k, v, last: linear_step(S, k, v),
        'delta': lambda S, k, v, last: delta_step(S, k, v, 1.0),
        'gated': lambda S, k, v, last: gated_delta_step(S, k, v, 1.0, 0.5 if last else 1.0),
        'kda': lambda S, k, v, last: kda_step(S, k, v, 1.0, ch if last else torch.ones(3, dtype=torch.float64)),
    }
    expected = {
        'linear': [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]],
        'delta': [[0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]],
        'gated': [[0, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [1, 0, 0]],
        'kda': [[0, 0, 0], [0, 1, 0], [0, 0, 0.25], [1, 0, 0]],
    }
    for name, step in rules.items():
        S = torch.zeros(4, 3, dtype=torch.float64)
        for t, (i, j) in enumerate([(0, 0), (1, 1), (2, 2), (0, 3)]):
            S = step(S, K[i], V[j], t == 3)
        assert torch.equal(S, torch.tensor(expected[name], dtype=torch.float64)), name


def test_the_worked_example():
    # delta-rule 一题：S = diag(2, 1)，k = (0.6, 0.8)，v = (1, 1)，β = 0.5
    S, k, v, u = torch.diag(f64(2.0, 1.0)), f64(0.6, 0.8), f64(1.0, 1.0), f64(0.8, -0.6)
    new = delta_step(S, k, v, 0.5)
    torch.testing.assert_close(new, f64(1.94, -0.08, 0.06, 1.08).reshape(2, 2))
    torch.testing.assert_close(new @ k, f64(1.1, 0.9))
    torch.testing.assert_close(new @ u, S @ u)
    torch.testing.assert_close(S @ u, f64(1.6, -0.6))
    torch.testing.assert_close(delta_step(S, k, v, 1.0) @ k, v)
    torch.testing.assert_close(linear_step(S, k, v) @ k, f64(2.2, 1.8))


def test_beta_two_reflects_and_unnormalized_keys_blow_up():
    S, zero = state(), torch.zeros(4, dtype=torch.float64)
    # β = 2：转移 I − 2 k kᵀ 是一个反射，沿 k 的特征值是 −1（2411.12537 把特征值的范围从 [0, 1] 扩到 [−1, 1]）
    torch.testing.assert_close(delta_step(S, K1, zero, 2.0) @ K1, -(S @ K1))
    # 不做 L2 归一化：‖k‖² = 3、β = 1 时沿 k 的特征值是 1 − 3 = −2，同一个 key 反复写 0，读出的值每步乘上 −2
    k3, x = torch.ones(3, dtype=torch.float64), S
    for _ in range(10):
        x = delta_step(x, k3, zero, 1.0)
    torch.testing.assert_close(x @ k3, 1024.0 * (S @ k3))


def test_the_linear_recurrence_matches_linear_attention():
    q, k, v, _, _ = make()
    out, S = recurrent(linear_step, q, k, v)
    torch.testing.assert_close(out, recurrent_form(q, k, v))
    torch.testing.assert_close(S, v.T @ k)


@pytest.mark.parametrize("chunk", [1, 3, 4, 10, 16])
def test_chunkwise_matches_the_recurrence(chunk):
    q, k, v, beta, _ = make(T=10)
    o_r, S_r = recurrent(delta_step, q, k, v, beta)
    o_c, S_c = chunkwise_delta(q, k, v, beta, chunk)
    assert o_c.shape == (10, 4)
    torch.testing.assert_close(o_c, o_r)
    torch.testing.assert_close(S_c, S_r)


def test_changing_future_tokens_does_not_change_past_outputs():
    q, k, v, beta, alpha = make()
    k2, v2 = k.clone(), v.clone()
    k2[6:] = unit(k2[6:] + 1.0)
    v2[6:] += 5.0
    for run in (lambda k, v: recurrent(kda_step, q, k, v, beta, alpha)[0], lambda k, v: chunkwise_delta(q, k, v, beta, 4)[0]):
        a, b = run(k, v), run(k2, v2)
        torch.testing.assert_close(a[:6], b[:6])
        assert not torch.allclose(a[6:], b[6:])
