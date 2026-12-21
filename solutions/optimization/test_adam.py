import math
import re

import numpy as np
import pytest
import torch

from adam import (
    BETA,
    BETA1,
    BETA2,
    EPS,
    ETAS,
    KAPPAS,
    _js,
    adam_step,
    figure_loss_ratios,
    figure_path,
    figure_readouts,
    figure_sci,
    sgd_momentum_step,
)

# 和 tests/unit/opt-path.test.tsx 的表一样：SGD、动量、Adam（修正）、Adam（不修正）在 7 个 κ × 6 个 η 上 50 步后的 loss 比（「e」代替「 × 10」）和第一次低于 1% 的步数，按 κ 再按 η 排
SGD_R = '2.7e⁻⁵,2.0e⁻¹⁰,7.9e⁻³¹,0,7.9e⁻³¹,2.7e⁻⁵,4.0e⁻³,1.8e⁻⁵,2.1e⁻¹³,5.3e⁻³¹,2.6e⁻³¹,8.9e⁻⁶,5.9e⁻²,7.5e⁻³,1.2e⁻⁵,9.1e⁻¹¹,1.4e⁻¹⁶,1.5e⁻⁵,1.0e⁻¹,3.8e⁻²,1.7e⁻³,7.6e⁻⁶,2.5e⁻⁸,1.9e⁻⁵,1.0e⁻¹,6.1e⁻²,1.3e⁻²,9.9e⁻⁴,6.9e⁻⁵,3.0e⁻⁵,6.1e⁻²,5.0e⁻²,2.7e⁻²,9.8e⁻³,3.5e⁻³,1.6e⁻³,3.5e⁻²,3.1e⁻²,2.3e⁻²,1.4e⁻²,8.5e⁻³,5.7e⁻³'.split(',')
SGD_F = [22,11,4,1,4,22,41,20,8,4,3,17,None,47,19,9,6,20,None,None,33,16,11,21,None,None,None,28,19,23,None,None,None,50,33,29,None,None,None,None,45,37]
MOM_R = '4.4e⁻³,9.3e⁻⁴,5.0e⁻³,2.5e⁻³,5.9e⁻³,5.2e⁻³,1.5e⁻³,3.3e⁻³,3.2e⁻³,4.1e⁻³,4.2e⁻³,4.6e⁻³,4.9e⁻³,2.6e⁻³,4.7e⁻³,1.8e⁻³,5.5e⁻³,3.8e⁻³,4.2e⁻³,2.2e⁻³,3.6e⁻³,3.0e⁻³,4.6e⁻³,4.8e⁻³,3.7e⁻³,1.3e⁻³,4.3e⁻³,2.1e⁻³,5.0e⁻³,5.2e⁻³,1.5e⁻²,1.2e⁻³,4.9e⁻³,2.7e⁻³,5.5e⁻³,5.2e⁻³,2.0e⁻²,6.5e⁻³,4.8e⁻³,2.5e⁻³,5.7e⁻³,5.2e⁻³'.split(',')
MOM_F = [5,3,6,1,3,43,33,24,27,27,35,34,14,23,23,24,19,41,24,17,23,33,26,43,33,23,27,30,17,43,None,31,19,27,10,43,None,44,23,27,17,43]
ADAM_R = '2.4e⁻¹,2.7e⁻²,1.2e⁻³,6.2e⁻⁴,6.5e⁻⁴,3.2e⁻³,2.0e⁻¹,2.4e⁻²,9.6e⁻⁴,1.0e⁻³,8.4e⁻⁴,3.2e⁻³,1.5e⁻¹,1.8e⁻²,6.5e⁻⁴,1.7e⁻³,1.2e⁻³,3.2e⁻³,1.1e⁻¹,1.3e⁻²,4.3e⁻⁴,2.1e⁻³,1.4e⁻³,3.2e⁻³,7.5e⁻²,1.0e⁻²,2.6e⁻⁴,2.5e⁻³,1.5e⁻³,3.2e⁻³,5.1e⁻²,7.9e⁻³,1.3e⁻⁴,2.8e⁻³,1.7e⁻³,3.2e⁻³,4.2e⁻²,6.9e⁻³,7.8e⁻⁵,2.9e⁻³,1.7e⁻³,3.2e⁻³'.split(',')
ADAM_F = [None,None,24,28,22,19,None,None,26,29,22,19,None,None,28,29,22,19,None,None,28,29,22,19,None,None,28,29,23,20,None,48,28,18,23,20,None,29,11,17,13,11]
ADAM_NOBC_R = '1.4e⁻⁴,1.1e⁻³,8.2e⁻⁴,1.5e⁻³,1.4e⁻³,1.5e⁻³,1.8e⁻⁴,1.6e⁻³,1.0e⁻³,1.3e⁻³,1.2e⁻³,1.4e⁻³,2.5e⁻⁴,2.4e⁻³,1.3e⁻³,8.7e⁻⁴,9.0e⁻⁴,1.3e⁻³,2.9e⁻⁴,2.9e⁻³,1.5e⁻³,5.7e⁻⁴,6.6e⁻⁴,1.2e⁻³,3.3e⁻⁴,3.3e⁻³,1.7e⁻³,3.4e⁻⁴,4.8e⁻⁴,1.1e⁻³,3.6e⁻⁴,3.7e⁻³,1.8e⁻³,1.7e⁻⁴,3.4e⁻⁴,1.1e⁻³,3.7e⁻⁴,3.8e⁻³,1.9e⁻³,9.8e⁻⁵,2.8e⁻⁴,1.0e⁻³'.split(',')
ADAM_NOBC_F = [41,27,25,17,13,28,41,28,25,17,13,28,41,28,24,16,13,28,28,28,24,16,13,28,27,28,17,16,13,24,27,28,17,11,13,24,10,17,17,11,13,24]
SETTINGS = [(k, e) for k in KAPPAS for e in ETAS]
# atol 1e-12：torch 的 addcdiv_ 先除以 √(1 − β₂ᵗ) 再加 ε、乘法也可能走 FMA，和这里的 √(v̂) 差在最后几位；20 步累积以后比 1e-14 还小
ATOL = 1e-12


def _torch_steps(opt_cls, grads, theta0, **kw):
    """用 CPU 上 float64 的 torch 优化器走 len(grads) 步，每步把 p.grad 设成给定的梯度（foreach=False 是单张量的那条路）。"""
    p = torch.tensor(theta0, dtype=torch.float64, requires_grad=True)
    opt = opt_cls([p], foreach=False, **kw)
    out = []
    for g in grads:
        p.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
        out.append(p.detach().numpy().copy())
    return out


def _grads(n=20, d=5, seed=0):
    rng = np.random.default_rng(seed)
    # 各坐标的量级差三个数量级，Adam 的逐坐标缩放和 SGD 才分得开
    return [rng.standard_normal(d) * np.array([1e-3, 1e-2, 1.0, 10.0, 0.5]) for _ in range(n)]


def test_sgd_momentum_matches_torch_sgd_for_20_steps_with_and_without_nesterov():
    theta0 = np.array([0.3, -1.2, 2.0, 0.7, -0.4])
    grads = _grads()
    for lr, beta, nesterov in ((0.05, 0.9, False), (0.05, 0.9, True), (0.2, 0.5, True), (0.1, 0.0, False)):
        want = _torch_steps(torch.optim.SGD, grads, theta0, lr=lr, momentum=beta, nesterov=nesterov)
        theta, buf = theta0.copy(), None
        for g, w in zip(grads, want):
            theta, buf = sgd_momentum_step(theta, g, buf, lr, beta, nesterov=nesterov)
            np.testing.assert_allclose(theta, w, rtol=0, atol=ATOL)
    # 第一步的缓冲就是 g（拷贝，不是同一个数组），第二步是 βb + g，不是 βb + (1 − β)g
    g = np.array([1.0, -2.0])
    th1, b1 = sgd_momentum_step(np.zeros(2), g, None, 0.1, 0.9)
    assert b1.tolist() == [1.0, -2.0] and b1 is not g
    np.testing.assert_array_equal(th1, [-0.1, 0.2])
    th2, b2 = sgd_momentum_step(th1, np.array([1.0, 1.0]), b1, 0.1, 0.9)
    # 返回新的缓冲，传进来的 b1 不被原地改掉
    assert b1.tolist() == [1.0, -2.0] and b2 is not b1
    # atol 1e-15：实测误差 0（b2、θ₂ 都只做几次乘加），只留末位的余地
    np.testing.assert_allclose(b2, [1.9, -0.8], rtol=0, atol=1e-15)
    np.testing.assert_allclose(th2, [-0.1 - 0.19, 0.2 + 0.08], rtol=0, atol=1e-15)
    # Nesterov 的第一步按 g + βg 走；atol 1e-15，实测误差 0
    np.testing.assert_allclose(sgd_momentum_step(np.zeros(1), [2.0], None, 0.5, 0.5, nesterov=True)[0], [-1.5], rtol=0, atol=1e-15)


def test_momentum_with_a_constant_gradient_steps_toward_lr_over_one_minus_beta():
    theta, buf = np.zeros(1), None
    for _ in range(300):
        prev = theta
        theta, buf = sgd_momentum_step(theta, np.ones(1), buf, 0.01, 0.9)
    # 第 t 步走 η(1 − βᵗ)/(1 − β)，300 步时和 10η 只差 0.9³⁰⁰ 乘上 10η
    # 阈值 1e-14：实测差 2.1e-15，其中 1.9e-15 是 0.9³⁰⁰ 乘上 10η，其余是累加的舍入
    assert abs((prev - theta)[0] - 0.1) < 1e-14
    # 指数移动平均的写法 m = βm + (1 − β)g 是 (1 − β) 乘上 torch 的缓冲：学习率取 η/(1 − β) 时轨迹一样
    grads = _grads(seed=3)
    a, b, m = np.ones(5), np.ones(5), np.zeros(5)
    buf = None
    for g in grads:
        a, buf = sgd_momentum_step(a, g, buf, 0.01, 0.9)
        m = 0.9 * m + 0.1 * g
        b = b - (0.01 / 0.1) * m
    # atol 1e-13：实测差 0；两条路的乘加次序不同，留 20 步累积的余地
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)


def test_heavy_ball_on_a_quadratic_contracts_by_sqrt_kappa_minus_one_over_sqrt_kappa_plus_one():
    # 本页推导里的数：κ = 100、取最好的 η 和 β 时动量每步缩到 (√κ − 1)/(√κ + 1) = 9/11，梯度下降最好是 (κ − 1)/(κ + 1) = 99/101
    hmin, hmax = 0.1, 10.0
    eta = 4 / (math.sqrt(hmax) + math.sqrt(hmin)) ** 2
    beta = ((math.sqrt(100) - 1) / (math.sqrt(100) + 1)) ** 2
    rho = 0.0
    for h in (hmin, 1.0, hmax):
        # (θ, b) 的一步：b' = βb + hθ，θ' = θ − ηb'
        A = np.array([[1 - eta * h, -eta * beta], [h, beta]])
        rho = max(rho, max(abs(np.linalg.eigvals(A))))
    # 阈值 1e-7：实测差 1.1e-16；h_min、h_max 上的矩阵有重根，求解器的误差最坏到 √ε ≈ 1.5e-8，所以不取得更紧
    assert abs(rho - 9 / 11) < 1e-7
    gd = max(abs(1 - 2 / (hmax + hmin) * h) for h in (hmin, hmax))
    assert abs(gd - 99 / 101) < 1e-15
    # 缩到 1% 要的步数：梯度下降约 230 步，动量按 9/11 的速度算约 23 步
    assert f'{math.log(0.01) / math.log(99 / 101):.0f}' == '230'
    assert f'{math.log(0.01) / math.log(9 / 11):.0f}' == '23'
    # h_min、h_max 上两个特征值重合，多一个随步数线性变大的因子：从 θ = 1、b = 0 起实际走，第 33、45 步才低于 1%
    first = []
    for h in (hmin, hmax):
        th, b, t = 1.0, 0.0, 0
        while abs(th) >= 0.01:
            t += 1
            b = beta * b + h * th
            th -= eta * b
        first.append(t)
    assert first == [33, 45]
    # η = 1、h = ηh 时的同一个矩阵：β = 0.9 时 ηh < 2(1 + β) = 3.8 就不发散；特征值是复数时（ηh = 1.9）模长都是 √β
    for eta_h, ok in ((3.79, True), (3.81, False)):
        A = np.array([[1 - eta_h, -0.9], [eta_h, 0.9]])
        assert bool(max(abs(np.linalg.eigvals(A))) < 1) == ok
    A = np.array([[1 - 1.9, -0.9], [1.9, 0.9]])
    # atol 1e-12：实测差 0；复特征值的模由求解器给出，留余地
    np.testing.assert_allclose(abs(np.linalg.eigvals(A)), [math.sqrt(0.9)] * 2, rtol=0, atol=1e-12)


def test_torch_dampening_does_not_damp_the_first_step():
    # 页面说的：dampening 取 β 时以后各步是指数移动平均，可第一步的缓冲仍是整个 g（torch 的 sgd.py 里第一步直接拷贝梯度）
    out = _torch_steps(torch.optim.SGD, [np.array([2.0]), np.array([2.0])], np.zeros(1), lr=0.1, momentum=0.9, dampening=0.9)
    # atol 1e-15：实测误差 0
    np.testing.assert_allclose(out[0], [-0.2], rtol=0, atol=1e-15)
    np.testing.assert_allclose(out[1], [-0.2 - 0.1 * (0.9 * 2 + 0.1 * 2)], rtol=0, atol=1e-15)


def test_adam_matches_torch_adam_for_20_steps():
    theta0 = np.array([0.3, -1.2, 2.0, 0.7, -0.4])
    grads = _grads(seed=1)
    for lr, b1, b2, eps in ((1e-3, 0.9, 0.999, 1e-8), (0.01, 0.5, 0.9, 1e-3), (0.05, 0.0, 0.95, 0.1)):
        want = _torch_steps(torch.optim.Adam, grads, theta0, lr=lr, betas=(b1, b2), eps=eps)
        theta, m, v = theta0.copy(), np.zeros(5), np.zeros(5)
        for t, (g, w) in enumerate(zip(grads, want), start=1):
            theta, m, v = adam_step(theta, g, m, v, t, lr, b1, b2, eps)
            np.testing.assert_allclose(theta, w, rtol=0, atol=ATOL)
    # 默认参数就是 torch 的默认
    assert torch.optim.Adam([torch.zeros(1, requires_grad=True)]).defaults['betas'] == (BETA1, BETA2)
    assert torch.optim.Adam([torch.zeros(1, requires_grad=True)]).defaults['eps'] == EPS


def test_the_first_adam_step_is_lr_g_over_abs_g_plus_eps_and_3_16_times_larger_without_the_correction():
    g = np.array([2.0, -0.5, 1e-9])
    th, m, v = adam_step(np.zeros(3), g, np.zeros(3), np.zeros(3), 1, 0.1, 0.9, 0.999, 0.1)
    # ε = 0.1 时和「ε 放进根号里」「ε 加在修正以前」分得开；atol 1e-15：实测误差 0
    np.testing.assert_allclose(th, -0.1 * g / (np.abs(g) + 0.1), rtol=0, atol=1e-15)
    assert abs(th[0] + 0.1 * 2 / math.sqrt(4.1)) > 1e-3
    # atol 1e-16：实测误差 5.6e-17（m）和 3.5e-18（v），0.1 乘 g 和 (1 − β₁)g 差在末位
    np.testing.assert_allclose(m, 0.1 * g, rtol=0, atol=1e-16)
    np.testing.assert_allclose(v, 0.001 * g * g, rtol=0, atol=1e-16)
    # 传进来的 θ、m、v 不被原地改掉
    th0, m0, v0 = np.zeros(3), np.zeros(3), np.zeros(3)
    adam_step(th0, g, m0, v0, 1, 0.1, 0.9, 0.999, 0.1)
    assert not (th0.any() or m0.any() or v0.any())
    # β₁、β₂ 连修正一起写反时 m̂₁ = g、v̂₁ = g² 不变，修正后的第一步一样，第二步才分得开
    sw1, msw, vsw = adam_step(np.zeros(3), g, np.zeros(3), np.zeros(3), 1, 0.1, 0.999, 0.9, 0.1)
    # atol 1e-16：实测差 0，(1 − β)g/(1 − β) 和 g 本来可能差在末位，留出这一位
    np.testing.assert_allclose(sw1, th, rtol=0, atol=1e-16)
    g2 = np.array([-1.0, 0.3, 2.0])
    assert np.abs(adam_step(sw1, g2, msw, vsw, 2, 0.1, 0.999, 0.9, 0.1)[0] - adam_step(th, g2, m, v, 2, 0.1, 0.9, 0.999, 0.1)[0]).max() > 1e-3
    for b1, b2 in ((0.9, 0.999), (0.9, 0.95), (0.5, 0.99)):
        on = adam_step(np.zeros(2), [3.0, -0.2], np.zeros(2), np.zeros(2), 1, 0.01, b1, b2, 0.0)[0]
        off = adam_step(np.zeros(2), [3.0, -0.2], np.zeros(2), np.zeros(2), 1, 0.01, b1, b2, 0.0, bias_correction=False)[0]
        # on 的 atol 1e-17：实测误差 0（修正后的第一步是 η·sign(g)）；off / on 的 atol 1e-13：实测误差 4.4e-16，两次除法的末位
        np.testing.assert_allclose(on, [-0.01, 0.01], rtol=0, atol=1e-17)
        np.testing.assert_allclose(off / on, [(1 - b1) / math.sqrt(1 - b2)] * 2, rtol=0, atol=1e-13)
    assert f'{0.1 / math.sqrt(0.001):.2f}' == '3.16'
    # 梯度平稳时，不修正的步是修正的 (1 − β₁ᵗ)/√(1 − β₂ᵗ) 倍：第 12 步前后最大（6.57），第 1000 步还多 26%
    ratio = [(1 - 0.9**t) / math.sqrt(1 - 0.999**t) for t in range(1, 2001)]
    assert ratio.index(max(ratio)) + 1 == 12 and f'{max(ratio):.2f}' == '6.57'
    assert f'{ratio[999]:.3f}' == '1.258'


def test_adam_ignores_a_common_scale_of_the_gradients_and_a_per_coordinate_scale_of_the_curvature_but_not_a_rotation():
    grads = _grads(seed=2)
    a, b = np.ones(5), np.ones(5)
    ma = va = mb = vb = np.zeros(5)
    for t, g in enumerate(grads, start=1):
        a, ma, va = adam_step(a, g, ma, va, t, 0.01, eps=0.0)
        b, mb, vb = adam_step(b, 1000.0 * g, mb, vb, t, 0.01, eps=0.0)
    # 所有步的梯度都乘 1000（比如裁剪的系数一直不变），m 乘 1000、√v 也乘 1000，ε = 0 时更新不变；atol 1e-14：实测差 0
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-14)

    def run(Hm, n=50, lr=0.05):
        th, m, v = np.array([-1.0, 0.5]), np.zeros(2), np.zeros(2)
        for t in range(1, n + 1):
            th, m, v = adam_step(th, Hm @ th, m, v, t, lr, eps=0.0)
        return th

    # 对角的曲率：x 方向的曲率从 10 换成 0.1，Adam 的轨迹不变；atol 1e-12：实测差 6.9e-18
    np.testing.assert_allclose(run(np.diag([10.0, 10.0])), run(np.diag([0.1, 10.0])), rtol=0, atol=1e-12)
    # 转 30°：曲率的方向和坐标轴不重合，逐坐标的缩放对不上，轨迹就变了
    c, s = math.cos(math.pi / 6), math.sin(math.pi / 6)
    R = np.array([[c, -s], [s, c]])
    assert np.abs(run(R @ np.diag([10.0, 10.0]) @ R.T) - run(R @ np.diag([0.1, 10.0]) @ R.T)).max() > 0.05


def test_beta2_half_life_memory_and_the_uncorrected_first_step_at_0_95():
    half = [math.log(2) / -math.log(b) for b in (0.95, 0.99, 0.999)]
    assert [f'{h:.1f}' for h in half] == ['13.5', '69.0', '692.8']
    # k 步以前那个 g² 的权重是 (1 − β₂)β₂ᵏ：加起来是 1，平均落后 β₂/(1 − β₂) 步（19 和 999）
    for b in (0.95, 0.999):
        k = np.arange(200_000)
        w = (1 - b) * b**k
        # 实测：和 1 差 2.2e-16（0.95）和 0（0.999），加权的均值和 β₂/(1 − β₂) 差 0；阈值 1e-12、1e-8 留出 20 万项求和的累积
        assert abs(w.sum() - 1) < 1e-12 and abs((k * w).sum() - b / (1 - b)) < 1e-8
    # β₂ = 0.95 时 1 − β₁ 比 √(1 − β₂) 小，不修正的第一步反而只有修正后的 0.447
    assert f'{(1 - 0.9) / math.sqrt(1 - 0.95):.3f}' == '0.447'
    # 不修正的 v_t 偏小的那个系数 1 − 0.999ᵗ：第 10 步不到 0.01，第 693 步过半，约 3000 步（2994）到 0.95
    assert 1 - 0.999**10 < 0.01 and 1 - 0.999**692 < 0.5 < 1 - 0.999**693
    assert f'{math.log(0.05) / math.log(0.999):.0f}' == '2994'


def test_eps_decides_between_a_sign_like_step_and_sgd_with_lr_over_eps():
    # 梯度一直不变：修正后 m̂ = g、v̂ = g²，一步走 η|g|/(|g| + ε)
    for gval, frac in ((1e-6, 0.990), (1e-9, 0.091)):
        th, m, v = np.zeros(1), np.zeros(1), np.zeros(1)
        for t in range(1, 101):
            prev = th
            th, m, v = adam_step(th, [gval], m, v, t, 1e-3)
        step = (prev - th)[0] / 1e-3
        # 阈值 1e-9：实测差 7.8e-16（1e-6）和 2.4e-16（1e-9）
        assert abs(step - gval / (gval + 1e-8)) < 1e-9
        assert f'{step:.3f}' == f'{frac:.3f}'
    # |g| 比 ε 小得多时接近学习率 η/ε 的 SGD：差是 |g|/ε 的量级
    th = adam_step(np.zeros(1), [1e-12], np.zeros(1), np.zeros(1), 1, 1e-3)[0]
    assert abs(th[0] / (-(1e-3 / 1e-8) * 1e-12) - 1) < 1e-3


def test_the_guards_on_both_sides():
    z = np.zeros(1)
    # 接受的一侧：β = 0 和 0.999、t = 1、ε = 0 都能过，空的参数也能走一步（和 opt-path.ts 一样）
    assert [a.size for a in sgd_momentum_step(np.zeros(0), [], None, 0.1, 0.9)] == [0, 0]
    assert [a.size for a in adam_step(np.zeros(0), [], np.zeros(0), np.zeros(0), 1, 0.1)] == [0, 0, 0]
    sgd_momentum_step(z, [1.0], None, 1e-9, 0.0)
    sgd_momentum_step(z, [1.0], None, 1.0, 0.999, nesterov=True)
    adam_step(z, [1.0], z, z, 1, 1e-9, 0.0, 0.0, 0.0)
    adam_step(z, [1.0], z, z, 1, 1.0, 0.999, 0.999, 1.0)
    for bad, shown in ((0, '0'), (-0.1, '-0.1'), (math.inf, 'Infinity'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=re.escape(f'the learning rate must be a positive finite number, got {shown}')):
            sgd_momentum_step(z, [1.0], None, bad, 0.9)
        with pytest.raises(ValueError, match=re.escape(f'the learning rate must be a positive finite number, got {shown}')):
            adam_step(z, [1.0], z, z, 1, bad)
    for bad, shown in ((1, '1'), (1.0, '1'), (-0.1, '-0.1'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=re.escape(f'beta must be in [0, 1), got {shown}')):
            sgd_momentum_step(z, [1.0], None, 0.1, bad)
    with pytest.raises(ValueError, match='Nesterov momentum requires a momentum and zero dampening'):
        sgd_momentum_step(z, [1.0], None, 0.1, 0.0, nesterov=True)
    adam_step(z, [1.0], z, z, 2.0, 0.1)  # 和 TypeScript 一样，2.0 也算整数
    # NumPy 的整数也是数（比如 t 从 np.arange 里取），走的和 Python 的 3 一样
    assert np.array_equal(adam_step(z, [1.0], z, z, np.int64(3), 0.1)[0], adam_step(z, [1.0], z, z, 3, 0.1)[0])
    with pytest.raises(ValueError, match=re.escape('the step t must be a positive integer, got True')):
        adam_step(z, [1.0], z, z, True, 0.1)
    for bad, shown in ((0, '0'), (1.5, '1.5'), (-1, '-1'), (math.nan, 'NaN'), (math.inf, 'Infinity')):
        with pytest.raises(ValueError, match=re.escape(f'the step t must be a positive integer, got {shown}')):
            adam_step(z, [1.0], z, z, bad, 0.1)
    for b1, b2, shown in ((1.0, 0.999, '1 and 0.999'), (-0.1, 0.999, '-0.1 and 0.999'), (0.9, 1, '0.9 and 1'), (0.9, -0.5, '0.9 and -0.5')):
        with pytest.raises(ValueError, match=re.escape(f'beta1 and beta2 must be in [0, 1), got {shown}')):
            adam_step(z, [1.0], z, z, 1, 0.1, b1, b2)
    for bad, shown in ((-1e-8, '-1e-8'), (math.inf, 'Infinity'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=re.escape(f'eps must be a non-negative finite number, got {shown}')):
            adam_step(z, [1.0], z, z, 1, 0.1, eps=bad)


def test_js_prints_numbers_as_typescript_string_does():
    # 错误信息里的数要和 TypeScript 的模板字符串一字不差：String(1e-8) 是 1e-8，Python 的 repr 是 1e-08
    for x, s in ((2.0, '2'), (-0.1, '-0.1'), (1e-8, '1e-8'), (-1e-8, '-1e-8'), (1e-7, '1e-7'), (1e-6, '0.000001'), (0.0001, '0.0001'),
                 (1.5e-7, '1.5e-7'), (1e21, '1e+21'), (1.5e21, '1.5e+21'), (1e20, '100000000000000000000'), (123.45, '123.45'),
                 (0, '0'), (-0.0, '0'), (math.nan, 'NaN'), (-math.inf, '-Infinity'), (np.float64(0.25), '0.25'), (np.int64(7), '7')):
        assert _js(x) == s, x
    assert _js(True) == 'True' and _js('a') == "'a'"


def test_the_figure_readouts_match_the_typescript_twin_at_every_setting():
    short = lambda s: s.replace('\u00a0×\u00a010', 'e')
    tables = ((0, 0, SGD_R, SGD_F), (1, 0, MOM_R, MOM_F), (2, 0, ADAM_R, ADAM_F), (2, 1, ADAM_NOBC_R, ADAM_NOBC_F))
    for method, bc, R, F in tables:
        rd = [figure_readouts(method, k, e, bc) for k, e in SETTINGS]
        assert [short(r['ratio']) for r in rd] == R
        assert [r['first'] for r in rd] == F
        assert [short(r['sgd']) for r in rd] == SGD_R
        assert {(r['name'], r['key']) for r in rd} == {(('SGD', '动量', 'Adam')[method], ('momentum', 'momentum', 'adam')[method])}
    # 第 1 步：SGD 和动量是 η 乘上起点的梯度 (10/κ, 5)，Adam 修正时两个坐标都走 η（1.00 倍），不修正时 3.16 倍
    for k, e in SETTINGS:
        for method in (0, 1):
            r = figure_readouts(method, k, e, 0)
            assert (r['dx'], r['dy'], r['times']) == (f'{e * 10 / k:.3f}', f'{e * 5:.3f}', None)
        assert figure_readouts(2, k, e, 0)['times'] == '1.00'
        assert figure_readouts(2, k, e, 1)['times'] == '3.16'
    # 默认（SGD、κ = 100、η = 0.19）和对比题用到的几个设定
    d = figure_readouts(0, 100, 0.19, 0)
    assert (d['ratio'], d['first'], d['dx'], d['dy']) == ('5.7\u00a0×\u00a010⁻³', 37, '0.019', '0.950')
    # 图示一节说的：50 步后 SGD 还在 x ≈ −0.38
    assert f'{figure_path(0, 100, 0.19, 0)[50, 0]:.2f}' == '-0.38'
    assert figure_readouts(2, 100, 0.05, 0)['ratio'] == '7.8\u00a0×\u00a010⁻⁵'
    # κ = 1、η = 0.1 = 1/h 时 SGD 一步到最低点，loss 比正好是 0
    assert figure_loss_ratios(0, 1, 0.1, 0)[1] == 0.0 and figure_readouts(0, 1, 0.1, 0)['ratio'] == '0'
    # 对比题说的：Adam 默认（κ = 100、η = 0.19）时每个坐标的步长从第 6 步起不到 0.8η、从第 9 步起不到 0.4η，前一步都还没到
    steps = np.abs(np.diff(figure_path(2, 100, 0.19, 0), axis=0)).max(axis=1) / 0.19
    assert steps[4] > 0.8 > steps[5:].max() and steps[7] > 0.4 > steps[8:].max()
    # 和 TypeScript 一样，1.0 也能当方法和偏差修正的开关
    assert figure_readouts(1.0, 100, 0.19, 0) == figure_readouts(1, 100, 0.19, 0)
    assert figure_readouts(2.0, 100, 0.05, 1.0) == figure_readouts(2, 100, 0.05, 1)


def test_no_readout_sits_near_a_rounding_midpoint_and_no_loss_ratio_near_the_1_percent_line():
    # 和 tests/unit/opt-path.test.tsx 的同名检查一样：两位有效数字的 loss 比离进位的中点、每一步的 loss 比离 1%、第 1 步的三位小数离中点都有距离，
    # 所以 libm 末位的差别改不了读数，「低于 1%」写成 < 还是 <= 也一样
    worst, near, step = 1.0, math.inf, 1.0
    for m, bc in ((0, 0), (1, 0), (2, 0), (2, 1)):
        for k, e in SETTINGS:
            r = figure_loss_ratios(m, k, e, bc)
            x = r[50]
            if x > 0:
                worst = min(worst, abs((x / 10 ** math.floor(math.log10(x)) * 10) % 1 - 0.5))
            near = min(near, np.abs(np.log10(r[r > 0] / 0.01)).min())
            p = figure_path(m, k, e, bc)
            for d in (abs(p[1, 0] - p[0, 0]), abs(p[1, 1] - p[0, 1])):
                step = min(step, abs((d * 1000) % 1 - 0.5))
    assert worst > 2e-4 and near > 1e-4 and step > 0.1


def test_the_figure_path_its_shape_and_its_guards():
    # SGD 是 x_t = (1 − η h_x)ᵗ x₀、y_t = (1 − η h_y)ᵗ y₀；atol 1e-15：连乘和乘方差在末位
    p = figure_path(0, 50, 0.19, 0)
    assert p.shape == (51, 2) and p[0].tolist() == [-1.0, 0.5]
    t = np.arange(51)
    np.testing.assert_allclose(p[:, 0], -((1 - 0.19 * 10 / 50) ** t), rtol=0, atol=1e-15)
    np.testing.assert_allclose(p[:, 1], 0.5 * (1 - 1.9) ** t, rtol=0, atol=1e-15)
    # Adam 的轨迹几乎不随 κ 变（差来自 ε）；偏差修正的开关只对 Adam 起作用
    for bc, tol in ((0, 5e-7), (1, 1e-5)):
        for e in ETAS:
            assert np.abs(figure_path(2, 1, e, bc) - figure_path(2, 100, e, bc)).max() < tol
    for method in (0, 1):
        np.testing.assert_array_equal(figure_path(method, 20, 0.15, 1), figure_path(method, 20, 0.15, 0))
    # 每个设定都在画板的范围里，loss 比不超过 10
    worst = max(figure_loss_ratios(m, k, e, bc).max() for m, bc in ((0, 0), (1, 0), (2, 0), (2, 1)) for k, e in SETTINGS)
    assert abs(worst - 1.21) < 1e-12
    assert max(np.abs(figure_path(m, k, e, bc)).max(axis=0).tolist()[0] for m, bc in ((0, 0), (1, 0), (2, 0), (2, 1)) for k, e in SETTINGS) <= 1.2
    assert figure_sci(0.0143) == '1.4\u00a0×\u00a010⁻²' and figure_sci(1.21) == '1.2' and figure_sci(123.0) == '1.2\u00a0×\u00a010²'
    figure_path(2, 1, 1e-9, 1)
    # True == 1 在 Python 里成立，所以开关和方法都要另外挡掉 bool 和 NumPy 的 bool（`_num` 也挡）
    for bad, shown in ((3, '3'), (-1, '-1'), (0.5, '0.5'), (True, 'True'), (np.True_, 'np.True_')):
        with pytest.raises(ValueError, match=re.escape(f'the method is 0, 1 or 2, got {shown}')):
            figure_path(bad, 10, 0.1, 0)
    for bad, shown in ((0.9, '0.9'), (math.inf, 'Infinity'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=re.escape(f'kappa must be a finite number of at least 1, got {shown}')):
            figure_path(0, bad, 0.1, 0)
    for bad, shown in ((2, '2'), (0.5, '0.5'), (True, 'True'), (False, 'False'), (np.True_, 'np.True_'), (np.False_, 'np.False_')):
        with pytest.raises(ValueError, match=re.escape(f'the bias-correction switch is 0 or 1, got {shown}')):
            figure_path(0, 10, 0.1, bad)
    for bad, shown in ((-0.1, '-0.1'), (math.nan, 'NaN'), (math.inf, 'Infinity')):
        with pytest.raises(ValueError, match=re.escape(f'a non-negative finite number, got {shown}')):
            figure_sci(bad)
