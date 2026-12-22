import math
import re

import numpy as np
import pytest
import torch

from shampoo import STATE, adafactor_step, eigenbasis, mat_power, shampoo_step, soap_factors, soap_step, state_floats


def _msg(text):
    """报错的整句：守卫打印的是 repr，正则里转义"""
    return f'^{re.escape(text)}$'


def _spd(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n + 3))
    return X @ X.T / n + 0.1 * np.eye(n)


def _orth(n, seed):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))
    return Q


def test_mat_power_raises_each_eigenvalue():
    A = _spd(5, 0)
    # 特征分解再乘回来，容差 10⁻¹²，实测 1.3 × 10⁻¹⁵
    np.testing.assert_allclose(mat_power(A, 1), A, rtol=0, atol=1e-12)
    np.testing.assert_allclose(mat_power(A, 0.5) @ mat_power(A, 0.5), A, rtol=0, atol=1e-12)
    # 四个 −1/4 次幂乘起来是逆：(A^(−1/4))⁴ A = I；容差 10⁻¹²，实测 2.6 × 10⁻¹⁵
    P = mat_power(A, -0.25)
    np.testing.assert_allclose(P @ P @ P @ P @ A, np.eye(5), rtol=0, atol=1e-12)
    for bad, msg in ((np.ones((2, 3)), 'expected a symmetric square matrix'), (np.array([[1.0, 2.0], [0.0, 1.0]]), 'expected a symmetric square matrix'), (np.diag([1.0, 0.0]), 'a negative power needs a positive definite matrix'), (np.diag([1.0, -1e-9]), 'a negative power needs a positive definite matrix')):
        with pytest.raises(ValueError, match=f'^{msg}'):
            mat_power(bad, -0.25)
    mat_power(np.diag([1.0, 1e-9]), -0.25)
    # 幂是有限的数：bool、NaN 和无穷大报错，0 能过（单位阵的特征分解再乘回来；容差 10⁻¹⁵，实测 0）
    for bad, shown in ((True, 'True'), (np.True_, 'np.True_'), (float('nan'), 'nan'), (float('inf'), 'inf')):
        with pytest.raises(ValueError, match=_msg(f'the power must be a finite number, got {shown}')):
            mat_power(A, bad)
    np.testing.assert_allclose(mat_power(np.eye(2), 0), np.eye(2), rtol=0, atol=1e-15)


def _svd_power(A, p):
    """1802.09568 §5 的做法：做奇异值分解，再对奇异值取幂（对称正定矩阵的奇异值就是特征值）"""
    U, s, Vt = np.linalg.svd(A)
    return (U * s ** p) @ Vt


def test_shampoo_matches_algorithm_1():
    # 1802.09568 v2 算法 1：L₀ = εI、R₀ = εI，Lₜ = Lₜ₋₁ + GGᵀ，Rₜ = Rₜ₋₁ + GᵀG，W ← W − η L^(−1/4) G R^(−1/4)；照抄一份，矩阵的幂按 §5 用奇异值分解算
    for shape in ((4, 6), (6, 4), (5, 5)):
        rng = np.random.default_rng(1)
        d_out, d_in = shape
        W = rng.standard_normal(shape)
        L, R = 1e-4 * np.eye(d_out), 1e-4 * np.eye(d_in)
        Wt, Lt, Rt = W.copy(), L.copy(), R.copy()
        for _ in range(20):
            G = rng.standard_normal(shape)
            W, L, R = shampoo_step(W, G, L, R, 0.1)
            Lt, Rt = Lt + G @ G.T, Rt + G.T @ G
            Wt = Wt - 0.1 * _svd_power(Lt, -0.25) @ G @ _svd_power(Rt, -0.25)
            # 特征分解和奇异值分解在末位不同，20 步累计在 10⁻¹⁵ 量级；容差 10⁻¹²，实测 7.8 × 10⁻¹⁶
            np.testing.assert_allclose(W, Wt, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(L, Lt)
            np.testing.assert_array_equal(R, Rt)


def test_shampoo_is_a_kronecker_factored_preconditioner():
    # 按行展开时 vec(L^(−1/4) G R^(−1/4)) = (L^(−1/4) ⊗ R^(−1/4)) vec(G)，而 L^(−1/4) ⊗ R^(−1/4) = (L ⊗ R)^(−1/4)：
    # d_out·d_in 阶的预条件矩阵只存两个小的因子，d_out² + d_in² 个数
    L, R = _spd(3, 2), _spd(4, 3)
    G = np.random.default_rng(4).standard_normal((3, 4))
    W, _, _ = shampoo_step(np.zeros((3, 4)), G, L - G @ G.T, R - G.T @ G, 1.0)
    big = mat_power(np.kron(L, R), -0.25)
    # 12 × 12 的特征分解和两个小的分解的乘积，舍入在 10⁻¹⁵ 量级；容差 10⁻¹²，两行实测 1.1 × 10⁻¹⁵ 和 3.1 × 10⁻¹⁵
    np.testing.assert_allclose(big, np.kron(mat_power(L, -0.25), mat_power(R, -0.25)), rtol=0, atol=1e-12)
    np.testing.assert_allclose(-W.ravel(), big @ G.ravel(), rtol=0, atol=1e-12)
    assert state_floats('Shampoo', 3, 4) == 3 * 3 + 4 * 4 and (3 * 4) ** 2 == 144


def test_shampoo_without_accumulation_is_the_muon_direction():
    # 2409.20325 v2：只用这一步的梯度（L = GGᵀ、R = GᵀG）时 (GGᵀ)^(−1/4) G (GᵀG)^(−1/4) = UVᵀ，就是 Muon 精确的方向
    rng = np.random.default_rng(5)
    G = rng.standard_normal((5, 5))
    W, _, _ = shampoo_step(np.zeros((5, 5)), G, np.zeros((5, 5)), np.zeros((5, 5)), 1.0)
    U, _, Vt = np.linalg.svd(G)
    # 两次 −1/4 次幂各带一点舍入；容差 10⁻¹²，实测 1.7 × 10⁻¹⁵
    np.testing.assert_allclose(-W, U @ Vt, rtol=0, atol=1e-12)


def test_shampoo_without_accumulation_on_a_wide_matrix():
    # 长方形的 G 总有一边的 Gram 矩阵不满秩，ε = 0 时它的 −1/4 次幂不存在。L₀ = εI、R₀ = εI 时一步是
    # U diag(σ/√(σ² + ε)) Vᵀ（约化的奇异值分解），ε → 0 时才是 UVᵀ
    G = np.random.default_rng(14).standard_normal((3, 5))
    U, s, Vt = np.linalg.svd(G, full_matrices=False)
    for eps in (1e-1, 1e-4, 1e-8):
        W, _, _ = shampoo_step(np.zeros((3, 5)), G, eps * np.eye(3), eps * np.eye(5), 1.0)
        # R 的两个特征值是 ε，ε^(−1/4) 放大零空间里的舍入；容差 10⁻¹²，三个 ε 实测 8.6 × 10⁻¹⁶、7.0 × 10⁻¹⁵、4.3 × 10⁻¹⁴
        np.testing.assert_allclose(-W, (U * (s / np.sqrt(s * s + eps))) @ Vt, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match=r'^a negative power needs a positive definite matrix$'):
        shampoo_step(np.zeros((3, 5)), G, np.zeros((3, 3)), np.zeros((5, 5)), 1.0)


def test_shampoo_does_not_change_its_inputs_and_its_guards():
    rng = np.random.default_rng(6)
    W, G = rng.standard_normal((3, 4)), rng.standard_normal((3, 4))
    L, R = np.eye(3), np.eye(4)
    keep = [x.copy() for x in (W, G, L, R)]
    shampoo_step(W, G, L, R, 0.1)
    for x, y in zip((W, G, L, R), keep):
        assert np.array_equal(x, y)
    with pytest.raises(ValueError, match=r'^L must have shape \(3, 3\), got \(4, 4\)$'):
        shampoo_step(W, G, R, R, 0.1)
    with pytest.raises(ValueError, match=r'^R must have shape \(4, 4\), got \(3, 3\)$'):
        shampoo_step(W, G, L, L, 0.1)
    with pytest.raises(ValueError, match=r'^W must have shape \(3, 4\), got \(4, 3\)$'):
        shampoo_step(W.T, G, L, R, 0.1)
    with pytest.raises(ValueError, match=r'^expected a finite 2-D matrix, got shape \(4,\)$'):
        shampoo_step(W, np.ones(4), L, R, 0.1)
    with pytest.raises(ValueError, match=r'^expected a finite 2-D matrix, got shape \(3, 4\)$'):
        shampoo_step(W, G * np.nan, L, R, 0.1)
    for bad, shown in ((0, '0'), (-0.1, '-0.1'), (float('inf'), 'inf'), (float('nan'), 'nan'), (True, 'True'), (np.True_, 'np.True_'), (np.False_, 'np.False_')):
        with pytest.raises(ValueError, match=_msg(f'the learning rate must be a positive finite number, got {shown}')):
            shampoo_step(W, G, L, R, bad)
    # 空的矩阵报错，1 × 1 的能过
    with pytest.raises(ValueError, match=r'^expected a non-empty matrix, got shape \(0, 3\)$'):
        shampoo_step(np.ones((0, 3)), np.ones((0, 3)), np.eye(0), np.eye(3), 0.1)
    W1, L1, R1 = shampoo_step(np.ones((1, 1)), np.full((1, 1), 2.0), np.zeros((1, 1)), np.zeros((1, 1)), 0.1)
    # L = R = 4，一步是 1 − 0.1 × 4^(−1/4) × 2 × 4^(−1/4) = 0.9；容差 10⁻¹⁵，实测 0
    np.testing.assert_allclose(W1, [[0.9]], rtol=0, atol=1e-15)


def test_adafactor_matches_torch_in_float64():
    # torch.optim.Adafactor（2.12.0、2.15.0 的更新一样）：β̂₂ = 1 − t^(−0.8)，行、列存 g² 的均值，V̂ = r c / mean(r)，
    # U = G / max(√V̂, ε₁)，α = max(ε₂, RMS(W)) · min(lr, 1/√t)，更新的均方根超过 d 时缩回 d。ε₁ 默认是这个 dtype 的 eps
    eps1 = float(torch.finfo(torch.float64).eps)
    for shape in ((6, 4), (4, 6), (5, 5)):
        for kw in ({}, {'lr': 3e-3}, {'lr': 0.5, 'd': 2.0}, {'eps': (None, 1e-2)}):
            rng = np.random.default_rng(7)
            W0 = 0.3 * rng.standard_normal(shape)
            p = torch.nn.Parameter(torch.tensor(W0, dtype=torch.float64))
            opt = torch.optim.Adafactor([p], **kw)
            ours = {'lr': kw.get('lr', 1e-2), 'eps1': eps1, 'eps2': kw.get('eps', (None, 1e-3))[1], 'd': kw.get('d', 1.0)}
            W, r, c = W0, np.zeros((shape[0], 1)), np.zeros((1, shape[1]))
            for t in range(1, 21):
                g = rng.standard_normal(shape)
                p.grad = torch.tensor(g, dtype=torch.float64)
                opt.step()
                W, r, c = adafactor_step(W, g, r, c, t, **ours)
                st = opt.state[p]
                # torch 的 lerp 和范数、本文件的均值在末位不同，20 步累计在 10⁻¹⁵ 量级；容差 10⁻¹²，权重实测最大 1.3 × 10⁻¹⁵、行列 4.4 × 10⁻¹⁶（两个版本一样）
                np.testing.assert_allclose(W, p.detach().numpy(), rtol=0, atol=1e-12)
                np.testing.assert_allclose(r, st['row_var'].numpy(), rtol=0, atol=1e-12)
                np.testing.assert_allclose(c, st['col_var'].numpy(), rtol=0, atol=1e-12)
            # 没有一阶矩：状态里只有步数和行、列
            assert sorted(st) == ['col_var', 'row_var', 'step']


def test_adafactor_defaults_and_what_it_stores():
    d = torch.optim.Adafactor([torch.nn.Parameter(torch.zeros(2, 3))]).defaults
    assert (d['lr'], d['beta2_decay'], d['eps'], d['d'], d['weight_decay']) == (1e-2, -0.8, (None, 1e-3), 1.0, 0.0)
    # 1804.04235 的算法 6：ε₁ = 10⁻³⁰、ε₂ = 10⁻³、d = 1、ρₜ = min(10⁻², 1/√t)，本文件的默认值照它
    W, r, c = adafactor_step(np.ones((2, 3)), np.ones((2, 3)), np.zeros((2, 1)), np.zeros((1, 3)), 4)
    W2, _, _ = adafactor_step(np.ones((2, 3)), np.ones((2, 3)), np.zeros((2, 1)), np.zeros((1, 3)), 4, 1e-2, 1e-30, 1e-3, 1.0)
    assert np.array_equal(W, W2)
    # d_out × d_in 的矩阵只存 d_out + d_in 个数
    assert r.shape == (2, 1) and c.shape == (1, 3) and state_floats('Adafactor', 2, 3) == 5
    # ε₁ = ε₂ = 1：两个下限都起作用（RMS(W) 约 0.3 < ε₂），ε₁ 放错地方或 ε₁、ε₂ 写死都对不上 torch
    for shape in ((6, 4), (4, 6), (5, 5)):
        rng = np.random.default_rng(7)
        W0 = 0.3 * rng.standard_normal(shape)
        p = torch.nn.Parameter(torch.tensor(W0, dtype=torch.float64))
        opt = torch.optim.Adafactor([p], eps=(1.0, 1.0))
        W, r, c = W0, np.zeros((shape[0], 1)), np.zeros((1, shape[1]))
        for t in range(1, 21):
            g = rng.standard_normal(shape)
            p.grad = torch.tensor(g, dtype=torch.float64)
            opt.step()
            W, r, c = adafactor_step(W, g, r, c, t, eps1=1.0, eps2=1.0)
            # 容差 10⁻¹²，实测 1.1 × 10⁻¹⁶（两个版本一样）
            np.testing.assert_allclose(W, p.detach().numpy(), rtol=0, atol=1e-12)


def test_a_rank_one_second_moment_is_recovered_exactly():
    # 1804.04235 §3：V 本身是秩 1 时行和、列和就能把它还原。第 1 步 β̂₂ = 0，r、c 就是 g² 的行、列均值；
    # G = a bᵀ 时 V̂ = G²，U = sign(G)，均方根正好是 1，不裁剪
    a, b = np.array([1.0, -2.0, 0.5]), np.array([0.3, 1.0, -4.0, 2.0])
    G = np.outer(a, b)
    W0 = np.full((3, 4), 2.0)
    W, r, c = adafactor_step(W0, G, np.zeros((3, 1)), np.zeros((1, 4)), 1)
    # 第 1 步就是均值本身；容差 10⁻¹⁵，实测 0
    np.testing.assert_allclose(r, (G * G).mean(axis=1, keepdims=True), rtol=0, atol=1e-15)
    np.testing.assert_allclose(c, (G * G).mean(axis=0, keepdims=True), rtol=0, atol=1e-15)
    # α = max(ε₂, RMS(W)) · min(lr, 1) = 2 × 10⁻²；容差 10⁻¹⁵，实测 0
    np.testing.assert_allclose(W, W0 - 2e-2 * np.sign(G), rtol=0, atol=1e-15)
    # 存均值和存和（论文的写法 R Cᵀ / 1ᵀR）是同一个估计；乘除的次序不同，容差 10⁻¹²，两行实测都是 0
    R, C = (G * G).sum(axis=1, keepdims=True), (G * G).sum(axis=0, keepdims=True)
    np.testing.assert_allclose(R @ C / R.sum(), r @ c / r.mean(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(r @ c / r.mean(), G * G, rtol=0, atol=1e-12)


def test_relative_step_size_and_update_clipping():
    G = np.array([[1.0, -1.0], [3.0, 0.5]])
    # 权重是 0 时步长是 ε₂ · min(lr, 1/√t)：第 4 步 10⁻³ × 10⁻²（零初始化的参数也能离开 0）
    W, _, _ = adafactor_step(np.zeros((2, 2)), G, np.zeros((2, 1)), np.zeros((1, 2)), 4)
    U = G / np.sqrt(_v(G, 4))
    # 这个 G 的 U 均方根大于 1，裁剪到 1（d = 1）；容差 10⁻¹⁵，实测 0
    assert math.sqrt(np.mean(U * U)) > 1
    np.testing.assert_allclose(W, -1e-5 * U / math.sqrt(np.mean(U * U)), rtol=0, atol=1e-15)
    # 1/√t 比 lr 小时用 1/√t：t = 10⁶、lr = 0.5 时是 10⁻³
    W2, _, _ = adafactor_step(np.ones((2, 2)), G, np.zeros((2, 1)), np.zeros((1, 2)), 10**6, lr=0.5)
    W3, _, _ = adafactor_step(np.ones((2, 2)), G, np.zeros((2, 1)), np.zeros((1, 2)), 10**6, lr=1e-3)
    # 同样的运算；容差 10⁻¹⁵，实测 0
    np.testing.assert_allclose(W2, W3, rtol=0, atol=1e-15)


def _v(G, t):
    """从 0 开始的第 1 步以后，行、列的均值各乘 t^(−0.8)"""
    w = t ** -0.8
    r, c = w * (G * G).mean(axis=1, keepdims=True), w * (G * G).mean(axis=0, keepdims=True)
    return r @ c / r.mean()


def test_adafactor_guards_and_inputs():
    W, G, r, c = np.ones((2, 3)), np.ones((2, 3)), np.zeros((2, 1)), np.zeros((1, 3))
    keep = [x.copy() for x in (W, G, r, c)]
    adafactor_step(W, G, r, c, 1)
    for x, y in zip((W, G, r, c), keep):
        assert np.array_equal(x, y)
    with pytest.raises(ValueError, match=r'^r must have shape \(2, 1\), got \(1, 3\)$'):
        adafactor_step(W, G, c, c, 1)
    with pytest.raises(ValueError, match=r'^c must have shape \(1, 3\), got \(2, 1\)$'):
        adafactor_step(W, G, r, r, 1)
    for bad, shown in ((0, '0'), (1.5, '1.5'), (float('inf'), 'inf'), (float('nan'), 'nan'), (True, 'True'), (np.True_, 'np.True_'), (np.False_, 'np.False_')):
        with pytest.raises(ValueError, match=_msg(f'the step count starts at 1, got {shown}')):
            adafactor_step(W, G, r, c, bad)
    for bad, shown in ((0, '0'), (-1e-30, '-1e-30'), (float('inf'), 'inf'), (float('nan'), 'nan'), (True, 'True'), (np.True_, 'np.True_'), (np.False_, 'np.False_')):
        with pytest.raises(ValueError, match=_msg(f'eps1 must be a positive finite number, got {shown}')):
            adafactor_step(W, G, r, c, 1, eps1=bad)
        with pytest.raises(ValueError, match=_msg(f'eps2 must be a positive finite number, got {shown}')):
            adafactor_step(W, G, r, c, 1, eps2=bad)
    for bad, shown in ((0.999, '0.999'), (float('inf'), 'inf'), (float('nan'), 'nan'), (True, 'True'), (np.True_, 'np.True_'), (np.False_, 'np.False_')):
        with pytest.raises(ValueError, match=_msg(f'the clipping threshold d must be a finite number >= 1, got {shown}')):
            adafactor_step(W, G, r, c, 1, d=bad)
    adafactor_step(W, G, r, c, 1, d=1)
    # 空的矩阵报错，1 × 1 的能过
    with pytest.raises(ValueError, match=r'^expected a non-empty matrix, got shape \(0, 3\)$'):
        adafactor_step(np.ones((0, 3)), np.ones((0, 3)), np.zeros((0, 1)), np.zeros((1, 3)), 1)
    adafactor_step(np.ones((1, 1)), np.ones((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)), 1)


def _adam_no_bc(W, G, M, V, lr, b1, b2, eps):
    """2409.11321 算法 3 不写偏差修正：基是单位阵时 SOAP 就是这一步"""
    M = b1 * M + (1 - b1) * G
    V = b2 * V + (1 - b2) * G * G
    return W - lr * M / (np.sqrt(V) + eps), M, V


def test_soap_with_the_identity_basis_is_adam():
    # 2409.11321 §4.1：QL、QR 都固定成单位阵就回到 Adam；算法 3 不写偏差修正，所以是没有偏差修正的 Adam
    rng = np.random.default_rng(8)
    W, M, V = rng.standard_normal((3, 5)), np.zeros((3, 5)), np.zeros((3, 5))
    Wa, Ma, Va = W.copy(), M.copy(), V.copy()
    for _ in range(20):
        G = rng.standard_normal((3, 5))
        W, M, V = soap_step(W, G, M, V, np.eye(3), np.eye(5), 0.01, 0.9, 0.99, 1e-8)
        Wa, Ma, Va = _adam_no_bc(Wa, G, Ma, Va, 0.01, 0.9, 0.99, 1e-8)
        # 乘单位阵不改变数；容差 10⁻¹⁵，实测 0
        np.testing.assert_allclose(W, Wa, rtol=0, atol=1e-15)
        np.testing.assert_allclose(V, Va, rtol=0, atol=1e-15)


def test_soap_is_adam_in_the_rotated_coordinates_on_both_sides():
    # 整个问题转到 QLᵀ · QR 的坐标里（权重、梯度、动量都转），在那里做 Adam，再转回来：和 soap_step 一样。只转一边就对不上
    rng = np.random.default_rng(9)
    QL, QR = _orth(4, 10), _orth(3, 11)
    W, M, V = rng.standard_normal((4, 3)), np.zeros((4, 3)), np.zeros((4, 3))
    Wr, Mr, Vr = QL.T @ W @ QR, np.zeros((4, 3)), np.zeros((4, 3))
    for _ in range(20):
        G = rng.standard_normal((4, 3))
        W, M, V = soap_step(W, G, M, V, QL, QR, 0.02, 0.95, 0.95, 1e-3)
        Wr, Mr, Vr = _adam_no_bc(Wr, QL.T @ G @ QR, Mr, Vr, 0.02, 0.95, 0.95, 1e-3)
        # 几次正交矩阵的乘法，20 步累计在 10⁻¹⁵ 量级；容差 10⁻¹²，权重实测 6.7 × 10⁻¹⁶、二阶矩 0、动量 1.7 × 10⁻¹⁶
        np.testing.assert_allclose(QL.T @ W @ QR, Wr, rtol=0, atol=1e-12)
        np.testing.assert_allclose(V, Vr, rtol=0, atol=1e-12)
        # 动量存在原来的坐标里
        np.testing.assert_allclose(QL.T @ M @ QR, Mr, rtol=0, atol=1e-12)


def test_shampoo_with_power_one_half_is_adafactor_in_its_eigenbasis():
    # 2409.11321 v2 的 Claim 1：L、R 取整个数据上的平均 E[GGᵀ]、E[GᵀG]（这里用 50 个梯度代替），幂取 1/2、再乘 √tr L（逐层的标量修正），
    # Shampoo 的方向和「在 L、R 的特征基里做 Adafactor」一样：转进去以后第 i 行的均值是 L 的第 i 个特征值 λᵢ，第 j 列是 R 的 μⱼ
    rng = np.random.default_rng(12)
    Gs = rng.standard_normal((50, 4, 6)) * np.linspace(0.5, 2, 6)
    L, R = np.mean([g @ g.T for g in Gs], axis=0), np.mean([g.T @ g for g in Gs], axis=0)
    G = Gs[0]
    shampoo = math.sqrt(np.trace(L)) * mat_power(L, -0.5) @ G @ mat_power(R, -0.5)
    QL, QR = eigenbasis(L), eigenbasis(R)
    rot = np.array([QL.T @ g @ QR for g in Gs])
    A = (rot * rot).sum(axis=2).mean(axis=0)[:, None]  # 行和的平均
    C = (rot * rot).sum(axis=1).mean(axis=0)[None, :]  # 列和的平均
    np.testing.assert_allclose(A[:, 0], np.linalg.eigvalsh(L), rtol=0, atol=1e-12)
    np.testing.assert_allclose(C[0], np.linalg.eigvalsh(R), rtol=0, atol=1e-12)
    adafactor = QL @ ((QL.T @ G @ QR) / np.sqrt(A @ C / A.sum())) @ QR.T
    # 特征分解和平均各带一点舍入；容差 10⁻¹²，实测 1.0 × 10⁻¹⁵（上面两行特征值 1.4 × 10⁻¹⁴、1.1 × 10⁻¹⁴）
    np.testing.assert_allclose(adafactor, shampoo, rtol=0, atol=1e-12)
    # 幂取 1/4（Shampoo 原来的写法）就不一样了
    assert np.abs(math.sqrt(np.trace(L)) * mat_power(L, -0.25) @ G @ mat_power(R, -0.25) - adafactor).max() > 0.1


def test_soap_factors_and_basis():
    rng = np.random.default_rng(13)
    G = rng.standard_normal((3, 5))
    L, R = soap_factors(np.eye(3), np.eye(5), G, 0.95)
    # 指数移动平均：0.95 · 旧的 + 0.05 · GGᵀ（1 − 0.95 和 0.05 在末位不同）；容差 10⁻¹²，实测 8.9 × 10⁻¹⁶
    np.testing.assert_allclose(L, 0.95 * np.eye(3) + 0.05 * G @ G.T, rtol=0, atol=1e-12)
    np.testing.assert_allclose(R, 0.95 * np.eye(5) + 0.05 * G.T @ G, rtol=0, atol=1e-12)
    Q = eigenbasis(L)
    # 特征向量正交，把 L 转成对角阵；容差 10⁻¹²，实测 5.6 × 10⁻¹⁶ 和 2.9 × 10⁻¹⁶
    np.testing.assert_allclose(Q.T @ Q, np.eye(3), rtol=0, atol=1e-12)
    D = Q.T @ L @ Q
    np.testing.assert_allclose(D - np.diag(np.diag(D)), 0, rtol=0, atol=1e-12)
    for bad, shown in ((1, '1'), (-0.1, '-0.1'), (float('nan'), 'nan'), (True, 'True'), (False, 'False'), (np.True_, 'np.True_'), (np.False_, 'np.False_')):
        with pytest.raises(ValueError, match=_msg(f'beta2 must be in [0, 1), got {shown}')):
            soap_factors(np.eye(3), np.eye(5), G, bad)
    soap_factors(np.eye(3), np.eye(5), G, 0)
    # 不对称的矩阵报错：eigh 只读下三角，会悄悄给出另一个矩阵的基
    with pytest.raises(ValueError, match=r'^expected a symmetric square matrix, got shape \(2, 2\)$'):
        eigenbasis(np.array([[1.0, 2.0], [0.0, 1.0]]))


def test_soap_guards_and_inputs():
    W, G, M, V = np.ones((2, 3)), np.ones((2, 3)), np.zeros((2, 3)), np.zeros((2, 3))
    QL, QR = np.eye(2), np.eye(3)
    keep = [x.copy() for x in (W, G, M, V)]
    soap_step(W, G, M, V, QL, QR, 0.1, 0.9, 0.99, 1e-8)
    for x, y in zip((W, G, M, V), keep):
        assert np.array_equal(x, y)
    with pytest.raises(ValueError, match=r'^QL must have shape \(2, 2\), got \(3, 3\)$'):
        soap_step(W, G, M, V, QR, QR, 0.1, 0.9, 0.99, 1e-8)
    with pytest.raises(ValueError, match=r'^QR must have shape \(3, 3\), got \(2, 2\)$'):
        soap_step(W, G, M, V, QL, QL, 0.1, 0.9, 0.99, 1e-8)
    for bad, shown in ((1, '1'), (-0.1, '-0.1'), (float('nan'), 'nan'), (True, 'True'), (False, 'False'), (np.True_, 'np.True_'), (np.False_, 'np.False_')):
        with pytest.raises(ValueError, match=_msg(f'beta1 must be in [0, 1), got {shown}')):
            soap_step(W, G, M, V, QL, QR, 0.1, bad, 0.99, 1e-8)
        with pytest.raises(ValueError, match=_msg(f'beta2 must be in [0, 1), got {shown}')):
            soap_step(W, G, M, V, QL, QR, 0.1, 0.9, bad, 1e-8)
    soap_step(W, G, M, V, QL, QR, 0.1, 0, 0, 1e-8)
    for bad, shown in ((0, '0'), (float('inf'), 'inf'), (float('nan'), 'nan'), (True, 'True'), (np.True_, 'np.True_'), (np.False_, 'np.False_')):
        with pytest.raises(ValueError, match=_msg(f'eps must be a positive finite number, got {shown}')):
            soap_step(W, G, M, V, QL, QR, 0.1, 0.9, 0.99, bad)


def test_the_state_numbers_of_the_calc_answer():
    d_out = d_in = 4096
    size = d_out * d_in
    assert [state_floats(s, d_out, d_in) for s in STATE] == [2 * size, d_out + d_in, 2 * size, 6 * size, size]
    assert state_floats('SOAP', d_out, d_in) / state_floats('AdamW', d_out, d_in) == 3
    # FP32 每个数 4 字节：AdamW 和 Shampoo 都是 128 MiB，Adafactor 32 KiB
    assert 4 * 2 * size / 2**20 == 128 and 4 * (d_out + d_in) / 2**10 == 32
    # 全矩阵 AdaGrad 的预条件是 d_out·d_in 阶的方阵：4096⁴ = 2⁴⁸ 个数，FP32 正好 1 PiB
    assert size * size == 2**48 and 4 * size * size == 2**50
    # 4096 × 16384：不切块的 Shampoo 是 4096² + 16384²，是 AdamW 的 2.125 倍；切成 1024 × 1024 的块，正好是 2·d_out·d_in
    d_out, d_in = 4096, 16384
    assert state_floats('Shampoo', d_out, d_in) / state_floats('AdamW', d_out, d_in) == 2.125
    for b in (512, 1024, 2048, 4096):
        assert state_floats('Shampoo', d_out, d_in, block=b) == 2 * d_out * d_in
    # 一次特征分解的计算量约是边长的三次方：不切块要算 4096³ + 16384³，切成 64 块 1024 × 1024 要 64 × 2 × 1024³，是前者的 1/32.5
    assert (4096**3 + 16384**3) / (64 * 2 * 1024**3) == 32.5
    for bad in ('Lion', 'adamw'):
        with pytest.raises(ValueError, match=_msg(f"method must be one of ('AdamW', 'Adafactor', 'Shampoo', 'SOAP', 'Muon'), got {bad!r}")):
            state_floats(bad, 2, 2)
    for bad, shown in ((0, '0'), (2.5, '2.5'), (float('inf'), 'inf'), (float('nan'), 'nan'), (True, 'True'), (np.True_, 'np.True_'), (np.False_, 'np.False_')):
        with pytest.raises(ValueError, match=_msg(f'd_out and d_in must be positive integers, got {shown}')):
            state_floats('AdamW', bad, 2)
        with pytest.raises(ValueError, match=_msg(f'd_out and d_in must be positive integers, got {shown}')):
            state_floats('AdamW', 2, bad)
    # 5 × 5 切成 2.5 的块：能整除，但块的边长不是整数
    for method, n, block, shown in (('AdamW', 4, 2, '2'), ('Shampoo', 4, 3, '3'), ('Shampoo', 4, 0, '0'), ('Shampoo', 5, 2.5, '2.5'), ('Shampoo', 4, float('inf'), 'inf'), ('Shampoo', 4, True, 'True'), ('Shampoo', 4, np.False_, 'np.False_')):
        with pytest.raises(ValueError, match=_msg(f'blocking is for Shampoo with a block size dividing d_out and d_in, got {shown}')):
            state_floats(method, n, n, block=block)
    # 接受的一侧：1 × 1 的矩阵，边长 1 的块
    assert state_floats('AdamW', 1, 1) == 2 and state_floats('Shampoo', 4, 4, block=1) == 32
