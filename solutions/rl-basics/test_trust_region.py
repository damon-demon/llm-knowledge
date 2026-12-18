import numpy as np

from trust_region import (
    GAMMA,
    P0,
    advantages,
    conjugate_gradient,
    fisher_vector_product,
    mean_kl,
    natural_gradient_step,
    policy,
    softmax_fisher,
    surrogate,
    trpo_step,
    value,
    visits,
)

Z0 = np.log(P0)
D = visits(P0)
W = D / D.sum()  # 平均 KL 用的状态分布
A = advantages(P0)
G = (D[:, None] * P0 * A).ravel()  # 精确的策略梯度 ∂J/∂z = d(s)π(a|s)A(s, a)


def Fvp(v):
    return fisher_vector_product(P0, W, v)


def kl_of(z):
    return mean_kl(P0, policy(z), W)


def surr_of(z):
    return surrogate(policy(z), A, D)


def gain_of(z):
    return value(policy(z)) - value(P0)


def test_the_toy_mdp():
    assert np.isclose(value(P0), 0.325)
    assert np.allclose(A, [[0.125, -0.125], [0.1, -0.9], [1.6, -0.4]])
    assert np.allclose((P0 * A).sum(axis=1), 0)
    assert np.allclose(D, [1, 0.25, 0.25])
    # TRPO 定理 1 的系数 C = 4γ·max|A|/(1 − γ)²
    assert np.isclose(4 * GAMMA * np.abs(A).max() / (1 - GAMMA) ** 2, 12.8)


def test_the_gradient_matches_finite_differences():
    eps = 1e-6
    num = np.array([(value(policy(Z0 + eps * e.reshape(3, 2))) - value(policy(Z0 - eps * e.reshape(3, 2)))) / (2 * eps) for e in np.eye(6)])
    assert np.allclose(num, G, atol=1e-9, rtol=0)


def test_the_softmax_fisher_is_symmetric_psd_and_blind_to_a_constant_shift():
    for pi in (np.array([0.2, 0.8]), np.array([0.5, 0.3, 0.2])):
        F = softmax_fisher(pi)
        assert np.allclose(F, F.T)
        assert np.all(np.linalg.eigvalsh(F) > -1e-12)
        assert np.allclose(F @ np.ones(len(pi)), 0)
        # 就是 score 的外积按 π 的期望
        S = np.eye(len(pi)) - pi
        assert np.allclose(sum(pi[a] * np.outer(S[a], S[a]) for a in range(len(pi))), F)


def test_the_kl_is_half_delta_f_delta_for_a_small_step():
    rng = np.random.default_rng(2026)
    for _ in range(5):
        u = rng.normal(size=6)
        quad = 0.5 * u @ Fvp(u)
        for h in (1e-2, 1e-3):
            kl = kl_of(Z0 + h * u.reshape(3, 2))
            assert abs(kl / (h * h * quad) - 1) < 0.05


def test_the_one_state_example_of_the_calculation_question():
    pi, adv = np.array([0.2, 0.8]), np.array([1.6, -0.4])
    F = softmax_fisher(pi)
    assert np.allclose(F, [[0.16, -0.16], [-0.16, 0.16]])
    g = F @ adv  # 普通梯度 π ⊙ (A − E_π[A])，这里 E_π[A] = 0
    assert np.allclose(g, pi * adv) and np.allclose(g, [0.32, -0.32])
    x = conjugate_gradient(lambda v: F @ v, g)
    assert np.allclose(x, [1, -1])  # 优势减去平均
    new = policy((np.log(pi) + 0.5 * x)[None])[0]
    assert np.allclose(new, [0.4046, 0.5954], atol=1e-4, rtol=0)
    assert np.isclose(np.sum(pi * np.log(pi / new)), 0.0954, atol=1e-4, rtol=0)
    assert np.isclose(0.5 * (0.5 * x) @ F @ (0.5 * x), 0.08)
    # 两个动作时普通梯度和自然梯度同向，只差一个倍数 2π₁π₂：这里是 0.32，π = (0.9, 0.1) 的状态只有 0.18
    assert np.allclose(g, 0.32 * x)
    pi1, adv1 = np.array([0.9, 0.1]), np.array([0.1, -0.9])
    g1 = softmax_fisher(pi1) @ adv1
    x1 = conjugate_gradient(lambda v: softmax_fisher(pi1) @ v, g1)
    assert np.allclose(x1, [0.5, -0.5]) and np.allclose(g1, 0.18 * x1)


def test_conjugate_gradient_gives_the_minimum_norm_solution():
    F = np.column_stack([Fvp(e) for e in np.eye(6)])
    x = conjugate_gradient(Fvp, G, iters=6)
    assert np.allclose(x, np.linalg.pinv(F) @ G, atol=1e-10, rtol=0)
    assert np.allclose(F @ x, G, atol=1e-10, rtol=0)
    # 每个状态的两个分量加起来是 0：不往 logits 的常数方向走
    assert np.allclose(x.reshape(3, 2).sum(axis=1), 0)


def test_the_natural_gradient_is_the_advantage_up_to_a_constant_in_each_state():
    x = conjugate_gradient(Fvp, G).reshape(3, 2)
    # F⁻¹∇J = (Σd)·(A − 每个状态上 A 的平均)；无限视野时 Σd 是 1/(1 − γ)，这里两步只有 1 + γ
    assert np.allclose(x, D.sum() * (A - A.mean(axis=1, keepdims=True)), atol=1e-10, rtol=0)
    # 新策略 ∝ π·exp(η(Σd)A)，常数被 softmax 消掉
    eta = 0.3
    p = policy(natural_gradient_step(Z0, G, Fvp, eta))
    q = P0 * np.exp(eta * D.sum() * A)
    assert np.allclose(p, q / q.sum(axis=1, keepdims=True))


def test_the_figure_numbers_along_the_normalised_natural_direction():
    # 页面的图把方向归一化成 uᵀF̄u = 1，η = 0.5 时的读数
    x = conjugate_gradient(Fvp, G)
    u = (x / np.sqrt(x @ Fvp(x))).reshape(3, 2)
    z = Z0 + 0.5 * u
    assert np.isclose(gain_of(z), 0.2901, atol=1e-4, rtol=0)
    assert np.isclose(surr_of(z), 0.3378, atol=1e-4, rtol=0)
    assert np.isclose(kl_of(z), 0.1563, atol=1e-4, rtol=0)
    kls = np.sum(P0 * np.log(P0 / policy(z)), axis=1)
    assert np.isclose(kls.max(), 0.8192, atol=1e-4, rtol=0)
    # 普通梯度归一化以后同样的 η：真实提升只有 0.149
    v = (G / np.sqrt(G @ Fvp(G))).reshape(3, 2)
    assert np.isclose(gain_of(Z0 + 0.5 * v), 0.149, atol=1e-4, rtol=0)


def test_the_trpo_bound_holds_and_the_surrogate_overestimates_large_steps():
    C = 4 * GAMMA * np.abs(A).max() / (1 - GAMMA) ** 2
    x = conjugate_gradient(Fvp, G)
    u = (x / np.sqrt(x @ Fvp(x))).reshape(3, 2)
    for eta in np.linspace(0, 2, 41):
        z = Z0 + eta * u
        kl_max = np.sum(P0 * np.log(P0 / policy(z)), axis=1).max()
        assert surr_of(z) - C * kl_max <= gain_of(z) + 1e-12
        # 表格型：每个状态上新策略的期望优势都不小于 0，真实提升不会是负的
        assert gain_of(z) >= -1e-12
    assert surr_of(Z0 + 2 * u) > gain_of(Z0 + 2 * u) + 0.2


def test_one_trpo_step_keeps_the_kl_within_delta_and_improves():
    z = trpo_step(Z0, G, Fvp, kl_of, surr_of, max_kl=0.01)
    assert kl_of(z) <= 0.01
    assert surr_of(z) > 0 and gain_of(z) > 0
    # 第一次试的步长按二次近似正好是 δ，这里真实的 KL 超了一点，退了一半
    x = conjugate_gradient(Fvp, G)
    eta = np.sqrt(2 * 0.01 / (x @ Fvp(x)))
    assert kl_of(Z0 + eta * x.reshape(3, 2)) > 0.01
    assert np.allclose(z, Z0 + 0.5 * eta * x.reshape(3, 2))
    assert 0.002 < kl_of(z) < 0.003


def test_a_trpo_step_that_cannot_improve_returns_the_old_parameters():
    z = trpo_step(Z0, -G, Fvp, kl_of, surr_of, max_kl=0.01)
    assert np.array_equal(z, Z0)
