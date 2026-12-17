import math

import pytest
import torch

from selective_ssm import selective_scan, ssd_matrix_form, zoh_discretize


def make(T=12, D=3, N=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, D, generator=g, dtype=torch.float64)
    delta = torch.nn.functional.softplus(torch.randn(T, D, generator=g, dtype=torch.float64))
    A = -torch.rand(D, N, generator=g, dtype=torch.float64) * 2 - 0.1
    B = torch.randn(T, N, generator=g, dtype=torch.float64)
    C = torch.randn(T, N, generator=g, dtype=torch.float64)
    return x, delta, A, B, C


def test_zoh_is_the_exact_solution_over_one_step():
    # 连续系统 h' = a h + b x、x 在一步内不变时，走 Δ 时间的精确解是 [[ΔA, ΔB], [0, 0]] 的矩阵指数的第一行
    _, delta, A, B, _ = make(T=3, D=2, N=2)
    A_bar, B_bar = zoh_discretize(delta, A, B)
    for t in range(3):
        for d in range(2):
            for n in range(2):
                m = torch.tensor([[delta[t, d] * A[d, n], delta[t, d] * B[t, n]], [0.0, 0.0]], dtype=torch.float64)
                e = torch.linalg.matrix_exp(m)
                assert torch.isclose(A_bar[t, d, n], e[0, 0])
                assert torch.isclose(B_bar[t, d, n], e[0, 1])


def test_zoh_limits_skip_and_first_order():
    A = torch.tensor([[-0.5]], dtype=torch.float64)
    B = torch.tensor([[1.0]], dtype=torch.float64)
    A_bar, B_bar = zoh_discretize(torch.tensor([[0.0]], dtype=torch.float64), A, B)
    assert A_bar.item() == 1.0 and B_bar.item() == 0.0  # Δ = 0：跳过
    _, B_small = zoh_discretize(torch.tensor([[1e-4]], dtype=torch.float64), A, B)
    assert B_small.item() == pytest.approx(1e-4, rel=1e-4)  # Δ 很小时 B̄ ≈ ΔB
    _, B_big = zoh_discretize(torch.tensor([[2.0]], dtype=torch.float64), A, B)
    assert abs(B_big.item() - 2.0) > 0.5  # Δ = 2 时一阶近似差得很远


def test_the_figure_numbers():
    # 本页「图示」的初始设置：A = −0.5，第 4 个 token 的 Δ = 2，其他都是 0.5，B = C = 1
    delta = torch.full((8,), 0.5, dtype=torch.float64)
    delta[3] = 2.0
    A_bar, B_bar = zoh_discretize(delta[:, None], torch.tensor([[-0.5]], dtype=torch.float64), torch.ones(8, 1, dtype=torch.float64))
    assert round(A_bar[3, 0, 0].item(), 3) == 0.368
    assert round(B_bar[3, 0, 0].item(), 3) == 1.264
    # 只在第 1 个 token 输入 1：第 8 个输出除以第 1 个 token 的 b̄，就是 L[8, 1]
    x = torch.zeros(8, 1, dtype=torch.float64)
    x[0] = 1.0
    y = ssd_matrix_form(x, delta, -0.5, torch.ones(8, 1, dtype=torch.float64), torch.ones(8, 1, dtype=torch.float64))
    assert round((y[7, 0] / B_bar[0, 0, 0]).item(), 3) == 0.082
    assert y[7, 0] / B_bar[0, 0, 0] == pytest.approx(math.exp(-2.5))


@pytest.mark.parametrize("a", [-0.3, -1.5])
def test_scan_and_ssd_matrix_form_give_the_same_output(a):
    x, delta, _, B, C = make(T=12, D=3, N=4)
    head_delta = delta[:, 0]  # 一个 head 的所有通道共用 Δ_t
    A = torch.full((3, 4), a, dtype=torch.float64)  # A = a·I：每个通道、每个状态维度都是同一个 a
    scan = selective_scan(x, head_delta[:, None].expand(12, 3), A, B, C)
    torch.testing.assert_close(ssd_matrix_form(x, head_delta, a, B, C), scan)


def test_time_invariant_ssm_is_a_convolution():
    # Δ、B、C 不随时间变（S4 这类）时，y_t = Σ_k K_k x_{t−k}，K_k = Σ_n C_n Ā_n^k B̄_n
    T, D, N = 10, 2, 3
    x, delta, A, B, C = make(T=T, D=D, N=N)
    delta, B, C = delta[:1].expand(T, D), B[:1].expand(T, N), C[:1].expand(T, N)
    y = selective_scan(x, delta, A, B, C)
    A_bar, B_bar = zoh_discretize(delta, A, B)
    K = torch.stack([(A_bar[0] ** k * B_bar[0]) @ C[0] for k in range(T)])  # (T, D)
    conv = torch.stack([sum(K[k] * x[t - k] for k in range(t + 1)) for t in range(T)])
    torch.testing.assert_close(y, conv)


def test_a_large_step_resets_the_state():
    x, delta, A, B, C = make(T=10, D=2, N=3)
    delta = delta.clone()
    delta[5] = 1000.0  # A 最大是 −0.1：Ā = exp(1000·A) ≤ exp(−100) ≈ 0
    before = selective_scan(x, delta, A, B, C)
    x2 = x.clone()
    x2[:5] = torch.randn(5, 2, dtype=torch.float64)
    after = selective_scan(x2, delta, A, B, C)
    torch.testing.assert_close(after[5:], before[5:], atol=1e-12, rtol=0)
    assert not torch.allclose(after[:5], before[:5])


def test_a_zero_step_skips_the_token():
    x, delta, A, B, C = make(T=10, D=2, N=3)
    delta = delta.clone()
    delta[4] = 0.0  # Ā = 1、B̄ = 0
    before = selective_scan(x, delta, A, B, C)
    x2 = x.clone()
    x2[4] = 100.0
    torch.testing.assert_close(selective_scan(x2, delta, A, B, C), before)


def test_the_matrix_form_has_no_nan_on_a_long_sequence():
    T = 300
    x = torch.randn(T, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    delta = torch.full((T,), 5.0, dtype=torch.float64)
    B = torch.ones(T, 1, dtype=torch.float64)
    y = ssd_matrix_form(x, delta, -2.0, B, B)
    assert torch.isfinite(y).all()
    # 每一步衰减成 exp(−10)，输出几乎只剩当前 token：y_t ≈ b̄ x_t
    torch.testing.assert_close(y, (1 - math.exp(-10)) / 2 * x, atol=1e-3, rtol=0)


@pytest.mark.parametrize("form", ["scan", "ssd"])
def test_changing_future_tokens_does_not_change_past_outputs(form):
    x, delta, _, B, C = make(T=10, D=3, N=4)
    head_delta = delta[:, 0]
    run = {
        "scan": lambda x: selective_scan(x, head_delta[:, None].expand(10, 3), torch.full((3, 4), -0.7, dtype=torch.float64), B, C),
        "ssd": lambda x: ssd_matrix_form(x, head_delta, -0.7, B, C),
    }[form]
    before = run(x)
    x2 = x.clone()
    x2[6:] = torch.randn(4, 3, dtype=torch.float64)
    torch.testing.assert_close(run(x2)[:6], before[:6])
