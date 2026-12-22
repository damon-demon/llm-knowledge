"""schedules.py 的测试：三种调度逐步和 `torch` 2.12.0、2.15.0 的 `torch.optim.lr_scheduler` 拼出来的调度核对，
schedule-free SGD 和 2405.15682 v4 的式 (3)–(5) 逐行照抄的版本、它的性质和定理 1 的界核对，带噪声的二次函数的递推和随机模拟、不动点核对，
图的孪生和 src/lib/lr-schedule.ts 的读数（预热、余弦的终点、衰减段的初值从 src/lib/anneal-recipes.ts 读出来）逐个对上，计算题里的数。"""
import math
import os
import re

import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, SequentialLR

from schedules import (
    FIG_CURV,
    FIG_DECAYS,
    FIG_FLOOR,
    FIG_KINDS,
    FIG_NOISES,
    FIG_T,
    FIG_WARMUP,
    _js,
    figure_area_fmt,
    figure_fmt,
    figure_lr,
    figure_readouts,
    figure_run,
    linear_to_zero,
    nqm,
    schedule_free_sgd,
    stationary_variance,
    warmup_cosine,
    wsd,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _torch_lrs(make, total, peak):
    """在 `torch` 2.12.0、2.15.0 上跑一个调度：每一步先记下学习率，再 optimizer.step()、scheduler.step()（顺序反了 torch 会警告）"""
    p = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([p], lr=peak)
    sched = make(opt)
    out = []
    for _ in range(total + 1):
        out.append(opt.param_groups[0]['lr'])
        opt.step()
        sched.step()
    return out


def _warm(opt, warmup):
    # 第 k 步的因子 1/W + (1 − 1/W)·k/(W − 1) = (k + 1)/W，第 W − 1 步到 1
    return LinearLR(opt, start_factor=1 / warmup, end_factor=1.0, total_iters=warmup - 1)


def _seq(opt, parts, milestones):
    # 不预热时不套 SequentialLR：2.12.0 和 2.15.0 只在有一个里程碑是 0 时做法不同（2.15.0 从 bisect_right 找到的那一个调度开始）
    return parts[0] if not milestones else SequentialLR(opt, parts, milestones=milestones)


# torch 的 LinearLR、CosineAnnealingLR 按上一步的学习率乘一个比值递推，舍入一步步累积：容差取峰值的 10⁻¹³，实测两个版本最多差峰值的 5.1 × 10⁻¹⁵
ATOL = 1e-13


@pytest.mark.parametrize('total,warmup,peak,lr_min', [(100, 10, 0.3, 0.03), (1000, 20, 1e-3, 1e-4), (57, 0, 2.0, 0.0), (500, 50, 6e-4, 6e-5), (64, 4, 1.0, 1.0)])
def test_warmup_cosine_is_torch_linear_then_cosine_annealing(total, warmup, peak, lr_min):
    def make(opt):
        if warmup == 0:
            return CosineAnnealingLR(opt, T_max=total, eta_min=lr_min)
        return _seq(opt, [_warm(opt, warmup), CosineAnnealingLR(opt, T_max=total - warmup, eta_min=lr_min)], [warmup])

    got = _torch_lrs(make, total, peak)
    want = [warmup_cosine(t, total, warmup, peak, lr_min) for t in range(total + 1)]
    np.testing.assert_allclose(want, got, rtol=0, atol=ATOL * peak)


@pytest.mark.parametrize('total,warmup,decay,peak', [(100, 10, 20, 0.3), (1000, 20, 200, 1e-3), (57, 0, 7, 2.0), (500, 50, 449, 6e-4)])
def test_wsd_is_torch_warmup_constant_then_linear_or_sqrt(total, warmup, decay, peak):
    for shape, tail in (('linear', lambda opt: LinearLR(opt, start_factor=1.0, end_factor=0.0, total_iters=decay)), ('sqrt', lambda opt: LambdaLR(opt, lambda k: 1 - math.sqrt(k / decay)))):

        def make(opt):
            parts, ms = ([_warm(opt, warmup)], [warmup]) if warmup else ([], [])
            parts.append(LambdaLR(opt, lambda e: 1.0))
            parts.append(tail(opt))
            return SequentialLR(opt, parts, milestones=ms + [total - decay])

        got = _torch_lrs(make, total, peak)
        want = [wsd(t, total, warmup, decay, peak, shape) for t in range(total + 1)]
        np.testing.assert_allclose(want, got, rtol=0, atol=ATOL * peak)


@pytest.mark.parametrize('total,warmup,peak', [(100, 10, 0.3), (1000, 20, 1e-3), (57, 0, 2.0)])
def test_linear_to_zero_is_torch_linear_lr_to_zero(total, warmup, peak):
    def make(opt):
        if warmup == 0:
            return LinearLR(opt, start_factor=1.0, end_factor=0.0, total_iters=total)
        return _seq(opt, [_warm(opt, warmup), LinearLR(opt, start_factor=1.0, end_factor=0.0, total_iters=total - warmup)], [warmup])

    got = _torch_lrs(make, total, peak)
    want = [linear_to_zero(t, total, warmup, peak) for t in range(total + 1)]
    np.testing.assert_allclose(want, got, rtol=0, atol=ATOL * peak)
    assert got[-1] == 0 and want[-1] == 0


def test_torch_linear_lr_rejects_a_zero_start_so_the_warmup_starts_at_peak_over_w():
    # `torch` 2.12.0、2.15.0 的 LinearLR 不收 start_factor = 0：从 0 开始的预热要用 LambdaLR；本文件的第一步是 peak/W
    p = torch.zeros(1, requires_grad=True)
    with pytest.raises(ValueError, match='Starting multiplicative factor expected to be greater than 0 and less or equal to 1.'):
        LinearLR(torch.optim.SGD([p], lr=1.0), start_factor=0.0)
    assert warmup_cosine(0, 100, 10, 0.3, 0.0) == pytest.approx(0.03, abs=1e-17)


def test_the_shapes_step_by_step():
    T, W, D, peak = 1000, 20, 200, 3.0
    # 预热：第 0 步是 peak/W（不是 0），第 W − 1 步到峰值，三种调度一样
    for f in (lambda t: warmup_cosine(t, T, W, peak, 0.3), lambda t: wsd(t, T, W, D, peak), lambda t: linear_to_zero(t, T, W, peak)):
        assert [f(0), f(9), f(19), f(20)] == [0.15, 1.5, 3.0, 3.0]
    # 余弦从预热结束量起：第 W 步是峰值，正中间（第 510 步）是 (peak + lr_min)/2，终点是 lr_min；cos 在 π/2 处差 6 × 10⁻¹⁷，容差 10⁻¹⁵，实测最多差 2.2 × 10⁻¹⁶
    assert warmup_cosine(510, T, W, peak, 0.3) == pytest.approx(1.65, abs=1e-15)
    assert warmup_cosine(1000, T, W, peak, 0.3) == pytest.approx(0.3, abs=1e-15)
    assert warmup_cosine(999, T, W, peak, 0.3) == pytest.approx(0.3 + 2.7 * math.sin(math.pi / 1960) ** 2, abs=1e-15)
    # WSD：第 T − D 步还是峰值，下一步少 peak/D，终点是 0；(1-sqrt) 在衰减段的四分之一处已经降了一半
    assert [wsd(t, T, W, D, peak) for t in (799, 800, 801, 900, 999, 1000)] == [3.0, 3.0, 2.985, 1.5, 0.015, 0.0]
    assert [wsd(t, T, W, D, peak, 'sqrt') for t in (800, 850, 1000)] == [3.0, 1.5, 0.0]
    # 线性降到 0：终点正好是 0，最后一步是 peak/(T − W)
    assert [linear_to_zero(t, T, W, peak) for t in (510, 999, 1000)] == [1.5, 3 / 980, 0.0]
    # 不预热时第 0 步就是峰值
    assert warmup_cosine(0, T, 0, peak, 0.3) == wsd(0, T, 0, D, peak) == linear_to_zero(0, T, 0, peak) == 3.0


def test_the_areas_under_the_three_schedules():
    # 面积 Σ_{t<T} η_t / η_max：预热 (W + 1)/2，余弦再加 floor·(T − W) + (1 − floor)(T − W + 1)/2，WSD 加 T − W − D 和 (D + 1)/2，线性加 (T − W + 1)/2
    # 1000 个数相加有舍入：容差 10⁻⁹，实测差 0（src/lib/lr-schedule.ts 的余弦那一项写法不同，在 Node 上差 2.3 × 10⁻¹³）
    T, W, D = 1000, 20, 200
    area = lambda f: sum(f(t) for t in range(T))  # noqa: E731
    assert area(lambda t: warmup_cosine(t, T, W, 1.0, 0.1)) == pytest.approx(549.95, abs=1e-9)
    assert area(lambda t: wsd(t, T, W, D, 1.0)) == pytest.approx(891, abs=1e-9)
    assert area(lambda t: linear_to_zero(t, T, W, 1.0)) == pytest.approx(501, abs=1e-9)
    # (1-sqrt) 的衰减段面积约 D/3 + 1/2（实际 67.18），比线性的 (D + 1)/2 = 100.5 小：同样从 T − D 开始，它降得更早
    sq = area(lambda t: wsd(t, T, W, D, 1.0, 'sqrt')) - 10.5 - 780
    assert sq == pytest.approx(67.18, abs=0.01)
    assert area(lambda t: wsd(t, T, W, D, 1.0)) - 10.5 - 780 == pytest.approx(100.5, abs=1e-9)


def test_schedule_guards_on_both_sides():
    for bad in (0, -1, 2.5, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the total number of steps must be a positive integer, got {re.escape(_js(bad))}$'):
            linear_to_zero(0, bad, 0, 1.0)
    for bad in (-1, 100, 2.5, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the warmup must be an integer in \[0, total\), got {re.escape(_js(bad))}$'):
            warmup_cosine(0, 100, bad, 1.0, 0.0)
    for bad in (-1, 101, 0.5, float('nan'), np.False_):
        with pytest.raises(ValueError, match=rf'^the step must be an integer in \[0, total\], got {re.escape(_js(bad))}$'):
            wsd(bad, 100, 10, 20, 1.0)
    for bad in (0, -1e-3, float('inf'), float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the peak learning rate must be a positive finite number, got {re.escape(_js(bad))}$'):
            linear_to_zero(5, 100, 10, bad)
    for bad in (-1e-9, 1.0001, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the final learning rate must be in \[0, peak\], got {re.escape(_js(bad))}$'):
            warmup_cosine(5, 100, 10, 1.0, bad)
    for bad in (0, 91, 2.5, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the decay must be an integer in \[1, total − warmup\], got {re.escape(_js(bad))}$'):
            wsd(5, 100, 10, bad, 1.0)
    with pytest.raises(ValueError, match=r"^the decay shape is 'linear' or 'sqrt', got 'cosine'$"):
        wsd(5, 100, 10, 20, 1.0, 'cosine')
    # 接受的一侧：边界上的值
    assert linear_to_zero(0, 1, 0, 1.0) == 1.0 and linear_to_zero(1, 1, 0, 1.0) == 0.0
    assert warmup_cosine(100, 100, 99, 1.0, 1.0) == 1.0 and warmup_cosine(5, 100, 0, 1.0, 0.0) > 0
    assert wsd(100, 100, 10, 90, 1.0) == 0.0 and wsd(99, 100, 10, 1, 1.0) == 1.0 and wsd(100, 100.0, 10.0, 1, 1.0) == 0.0


def _sf_by_the_paper(grad, x1, gamma, beta, steps):
    """2405.15682 v4 第 2 节的式 (3)–(5) 逐行照抄：x_1 = z_1，t = 1, 2, …，c_{t+1} = 1/(t + 1)；记下每一步的 y、z、x"""
    x = {1: np.array(x1, dtype=np.float64)}
    z = {1: x[1].copy()}
    y = {}
    for t in range(1, steps + 1):
        y[t] = (1 - beta) * z[t] + beta * x[t]  # (3)
        z[t + 1] = z[t] - gamma * grad(y[t], t)  # (4)
        c = 1 / (t + 1)
        x[t + 1] = (1 - c) * x[t] + c * z[t + 1]  # (5)
    return x, y, z


def _noisy_grad(seed, a):
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((200, a.size))
    return lambda y, t: a * y + 0.3 * noise[t - 1]


def test_schedule_free_sgd_is_equations_3_to_5_line_by_line():
    a = np.array([2.0, 0.5, 0.1])
    x1 = np.array([1.0, -2.0, 3.0])
    for beta in (0.0, 0.3, 0.9, 1.0):
        for steps in (1, 2, 7, 50):
            g = _noisy_grad(0, a)
            x, _, z = _sf_by_the_paper(g, x1, 0.1, beta, steps)
            gx, gz = schedule_free_sgd(g, x1, 0.1, beta, steps)
            # 同一串运算，逐个相等
            assert np.array_equal(gx, x[steps + 1]) and np.array_equal(gz, z[steps + 1])


def test_the_gradient_is_taken_at_y_and_x_is_the_running_mean_of_z():
    a = np.array([2.0, 0.5, 0.1])
    x1 = np.array([1.0, -2.0, 3.0])
    for beta in (0.0, 0.5, 0.9, 1.0):
        seen = []
        g = _noisy_grad(1, a)
        schedule_free_sgd(lambda y, t: (seen.append(y.copy()), g(y, t))[1], x1, 0.05, beta, 30)
        x, y, z = _sf_by_the_paper(g, x1, 0.05, beta, 30)
        assert all(np.array_equal(seen[t - 1], y[t]) for t in range(1, 31))
        # 每一个 β 下 x_{t+1} 都是 z_1 到 z_{t+1} 的等权平均（β 只改变梯度在哪里算）；逐步递推的平均和一次求和差几个 ulp，容差 10⁻¹⁴，实测最多 1.3 × 10⁻¹⁵
        for t in range(1, 31):
            np.testing.assert_allclose(x[t + 1], np.mean([z[i] for i in range(1, t + 2)], axis=0), rtol=0, atol=1e-14)
    # β = 0 时 y = z，z 就是普通的 SGD，x 是它的 Polyak–Ruppert 平均；β = 1 时 y = x，梯度在平均点上算（primal averaging，式 (6)–(7)）
    g = _noisy_grad(2, a)
    sgd = [x1.copy()]
    for t in range(1, 21):
        sgd.append(sgd[-1] - 0.05 * g(sgd[-1], t))
    x0, z0 = schedule_free_sgd(g, x1, 0.05, 0.0, 20)
    assert np.array_equal(z0, sgd[-1])
    # 容差 10⁻¹⁴，实测差 5.6 × 10⁻¹⁷
    np.testing.assert_allclose(x0, np.mean(sgd, axis=0), rtol=0, atol=1e-14)
    xp, zp = x1.copy(), x1.copy()
    for t in range(1, 21):
        zp = zp - 0.05 * g(xp, t)
        xp = (1 - 1 / (t + 1)) * xp + zp / (t + 1)
    x1b, _ = schedule_free_sgd(g, x1, 0.05, 1.0, 20)
    # 同一串运算只是写法不同：容差 10⁻¹⁵，实测差 0
    np.testing.assert_allclose(x1b, xp, rtol=0, atol=1e-15)


def test_theorem_1_the_bound_dg_over_sqrt_t_for_every_beta():
    # 定理 1：凸、G-Lipschitz 的 F，γ = D/(G√T) 时，任何 β ∈ [0, 1] 都有 F(x_T) − F(x*) ≤ DG/√T。
    # 这里 F(x) = G|x − x*|（一维、没有噪声），x_T 是 x_1 走 T − 1 步以后的点
    G, xs, x1 = 2.0, 0.7, np.array([3.2])
    D = abs(x1[0] - xs)
    for T in (10, 100, 1000):
        gamma = D / (G * math.sqrt(T))
        for beta in (0.0, 0.25, 0.5, 0.9, 1.0):
            x, _ = schedule_free_sgd(lambda y, t: G * np.sign(y - xs), x1, gamma, beta, T - 1)
            assert G * abs(x[0] - xs) <= D * G / math.sqrt(T)


def test_schedule_free_sgd_does_not_change_its_inputs_and_guards():
    x1 = np.array([1.0, 2.0])
    keep = x1.copy()
    schedule_free_sgd(lambda y, t: y, x1, 0.1, 0.9, 5)
    assert np.array_equal(x1, keep)
    for bad in ([], [1.0, float('nan')], [float('inf')]):
        with pytest.raises(ValueError, match=r'^the starting point must be a non-empty array of finite numbers$'):
            schedule_free_sgd(lambda y, t: y, bad, 0.1, 0.9, 5)
    for bad in (0, -0.1, float('inf'), float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the learning rate must be a positive finite number, got {re.escape(_js(bad))}$'):
            schedule_free_sgd(lambda y, t: y, x1, bad, 0.9, 5)
    for bad in (-1e-9, 1.0001, float('nan'), np.True_):
        with pytest.raises(ValueError, match=rf'^beta must be in \[0, 1\], got {re.escape(_js(bad))}$'):
            schedule_free_sgd(lambda y, t: y, x1, 0.1, bad, 5)
    for bad in (0, -1, 2.5, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the number of steps must be a positive integer, got {re.escape(_js(bad))}$'):
            schedule_free_sgd(lambda y, t: y, x1, 0.1, 0.9, bad)
    for ok in (0.0, 1.0):
        schedule_free_sgd(lambda y, t: y, x1, 0.1, ok, 1)


def test_nqm_matches_a_seeded_simulation():
    # 固定种子：40 万条独立的轨迹，x ← x − η(h x + ξ)，ξ 的方差是 s2；loss 的样本均值和递推给的期望（偏差加噪声）的差在 6 个标准误以内，偏差另和均值的闭式 Π(1 − η_t h) x0 对上
    h = np.array([0.5, 0.125, 0.03125])
    s2 = np.array([0.08, 0.02, 0.005])
    x0 = np.array([1.0, -1.0, 2.0])
    lrs = [warmup_cosine(t, 60, 6, 1.0, 0.1) for t in range(60)]
    rng = np.random.default_rng(14)
    x = np.tile(x0, (400_000, 1))
    for e in lrs:
        x = x - e * (h * x + np.sqrt(s2) * rng.standard_normal(x.shape))
    bias, noise = nqm(lrs, h, s2, x0)
    sim = (h * x**2).sum(axis=1) / 2
    se = sim.std() / math.sqrt(sim.size)
    assert abs(sim.mean() - (bias[-1] + noise[-1])) < 6 * se
    # 偏差那一半是均值的平方：m = Π(1 − η_t h) x0
    m = x0 * np.prod([1 - e * h for e in lrs], axis=0)
    assert bias[-1] == pytest.approx(float(h @ m**2 / 2), rel=1e-13)
    assert bias[0] == float(h @ x0**2 / 2) and noise[0] == 0
    assert len(bias) == len(noise) == 61


def test_the_stationary_variance_and_the_flat_direction():
    # 学习率不变，走得足够久：方差停在 η s2/(2h − ηh²)，不是 η s2/(2h)（ηh 不小时差得多）
    for lr, h, s2 in ((1.0, 0.5, 0.02), (0.3, 2.0, 1.0), (1.5, 1.0, 0.1)):
        _, noise = nqm([lr] * 4000, np.array([h]), np.array([s2]), np.array([0.0]))
        v = 2 * noise[-1] / h
        assert v == pytest.approx(stationary_variance(lr, h, s2), rel=1e-12)
        assert v != pytest.approx(lr * s2 / (2 * h), rel=0.05)
    # 图里的噪声和曲率成正比（s2 = σ²h）：loss 的期望里这一个方向的噪声是 ησ²h/(2(2 − ηh))
    assert 0.5 * 0.5 * stationary_variance(1.0, 0.5, 0.02 * 0.5) == pytest.approx(1.0 * 0.02 * 0.5 / (2 * (2 - 0.5)), rel=1e-15)
    # 最平的方向（h = 2⁻⁹）：−ln(m_T/m_0) 夹在 h Σ η 和 h Σ η/(1 − h) 之间，进度跟着面积走
    h = 2.0**-9
    for f in (lambda t: 1.0 if t >= 20 else (t + 1) / 20, lambda t: warmup_cosine(t, 1000, 20, 1.0, 0.1), lambda t: wsd(t, 1000, 20, 200, 1.0), lambda t: linear_to_zero(t, 1000, 20, 1.0)):
        lrs = [f(t) for t in range(1000)]
        bias, _ = nqm(lrs, np.array([h]), np.array([0.0]), np.array([1.0]))
        drop = -math.log(math.sqrt(bias[-1] / bias[0]))
        assert h * sum(lrs) <= drop <= h * sum(lrs) / (1 - h)
    for bad in ((1.0, 0.5, -1), (1.0, 4.0, 0.1), (1.0, 2.0, 0.1), (0, 1.0, 0.1), (1.0, 0, 0.1), (1.0, 0.5, float('inf')), (True, 0.5, 0.02), (1.0, np.True_, 0.02), (1.0, 0.5, np.True_)):
        with pytest.raises(ValueError, match=rf'^needs lr > 0, h > 0, s2 ≥ 0 and lr·h < 2, got lr = {re.escape(_js(bad[0]))}, h = {re.escape(_js(bad[1]))}, s2 = {re.escape(_js(bad[2]))}$'):
            stationary_variance(*bad)
    # 边界的另一侧：ηh 刚好小于 2、s2 = 0 都收
    assert stationary_variance(1.0, 1.999, 0.1) > 0 and stationary_variance(1.0, 0.5, 0) == 0


def test_nqm_guards():
    h = np.array([0.5])
    with pytest.raises(ValueError, match=r'^the learning rates must be a non-empty list of non-negative finite numbers$'):
        nqm([], h, h, h)
    for bad in ([-0.1], [float('nan')], [[0.1]]):
        with pytest.raises(ValueError, match=r'^the learning rates must be a non-empty list of non-negative finite numbers$'):
            nqm(bad, h, h, h)
    with pytest.raises(ValueError, match=r'^h, s2 and x0 must be 1-D arrays of the same length$'):
        nqm([0.1], h, np.array([0.1, 0.2]), h)
    for bad_h, bad_s, bad_x in ((np.array([0.0]), h, h), (h, np.array([-0.1]), h), (np.array([float('inf')]), h, h), (h, np.array([float('inf')]), h), (h, h, np.array([float('nan')]))):
        with pytest.raises(ValueError, match=r'^h must be positive, s2 non-negative, and all of them finite$'):
            nqm([0.1], bad_h, bad_s, bad_x)
    x0 = np.array([1.0])
    nqm([0.0, 0.5], h, np.array([0.0]), x0)
    assert x0[0] == 1.0


def _ts(name):
    src = open(os.path.join(ROOT, 'src', 'lib', 'anneal-recipes.ts'), encoding='utf-8').read()
    return float(re.search(rf'export const {name} = ([0-9.]+);', src).group(1))


S = '\u00a0×\u00a010'
TABLE = {
    0: [
        f'6.10{S}⁻⁵/6.10{S}⁻⁵/0/990.5 3.44{S}⁻⁴/3.44{S}⁻⁴/0/549.95 7.40{S}⁻⁵/7.40{S}⁻⁵/0/941 4.18{S}⁻⁴/4.18{S}⁻⁴/0/501',
        f'6.10{S}⁻⁵/6.10{S}⁻⁵/0/990.5 3.44{S}⁻⁴/3.44{S}⁻⁴/0/549.95 9.00{S}⁻⁵/9.00{S}⁻⁵/0/891 4.18{S}⁻⁴/4.18{S}⁻⁴/0/501',
        f'6.10{S}⁻⁵/6.10{S}⁻⁵/0/990.5 3.44{S}⁻⁴/3.44{S}⁻⁴/0/549.95 1.09{S}⁻⁴/1.09{S}⁻⁴/0/841 4.18{S}⁻⁴/4.18{S}⁻⁴/0/501',
        f'6.10{S}⁻⁵/6.10{S}⁻⁵/0/990.5 3.44{S}⁻⁴/3.44{S}⁻⁴/0/549.95 1.62{S}⁻⁴/1.62{S}⁻⁴/0/741 4.18{S}⁻⁴/4.18{S}⁻⁴/0/501',
    ],
    1: [
        f'2.59{S}⁻³/6.10{S}⁻⁵/2.53{S}⁻³/990.5 5.63{S}⁻⁴/3.44{S}⁻⁴/2.19{S}⁻⁴/549.95 4.34{S}⁻⁴/7.40{S}⁻⁵/3.60{S}⁻⁴/941 5.34{S}⁻⁴/4.18{S}⁻⁴/1.16{S}⁻⁴/501',
        f'2.59{S}⁻³/6.10{S}⁻⁵/2.53{S}⁻³/990.5 5.63{S}⁻⁴/3.44{S}⁻⁴/2.19{S}⁻⁴/549.95 3.47{S}⁻⁴/9.00{S}⁻⁵/2.57{S}⁻⁴/891 5.34{S}⁻⁴/4.18{S}⁻⁴/1.16{S}⁻⁴/501',
        f'2.59{S}⁻³/6.10{S}⁻⁵/2.53{S}⁻³/990.5 5.63{S}⁻⁴/3.44{S}⁻⁴/2.19{S}⁻⁴/549.95 3.20{S}⁻⁴/1.09{S}⁻⁴/2.10{S}⁻⁴/841 5.34{S}⁻⁴/4.18{S}⁻⁴/1.16{S}⁻⁴/501',
        f'2.59{S}⁻³/6.10{S}⁻⁵/2.53{S}⁻³/990.5 5.63{S}⁻⁴/3.44{S}⁻⁴/2.19{S}⁻⁴/549.95 3.25{S}⁻⁴/1.62{S}⁻⁴/1.63{S}⁻⁴/741 5.34{S}⁻⁴/4.18{S}⁻⁴/1.16{S}⁻⁴/501',
    ],
    2: [
        f'1.27{S}⁻²/6.10{S}⁻⁵/1.26{S}⁻²/990.5 1.44{S}⁻³/3.44{S}⁻⁴/1.10{S}⁻³/549.95 1.87{S}⁻³/7.40{S}⁻⁵/1.80{S}⁻³/941 9.99{S}⁻⁴/4.18{S}⁻⁴/5.81{S}⁻⁴/501',
        f'1.27{S}⁻²/6.10{S}⁻⁵/1.26{S}⁻²/990.5 1.44{S}⁻³/3.44{S}⁻⁴/1.10{S}⁻³/549.95 1.37{S}⁻³/9.00{S}⁻⁵/1.28{S}⁻³/891 9.99{S}⁻⁴/4.18{S}⁻⁴/5.81{S}⁻⁴/501',
        f'1.27{S}⁻²/6.10{S}⁻⁵/1.26{S}⁻²/990.5 1.44{S}⁻³/3.44{S}⁻⁴/1.10{S}⁻³/549.95 1.16{S}⁻³/1.09{S}⁻⁴/1.05{S}⁻³/841 9.99{S}⁻⁴/4.18{S}⁻⁴/5.81{S}⁻⁴/501',
        f'1.27{S}⁻²/6.10{S}⁻⁵/1.26{S}⁻²/990.5 1.44{S}⁻³/3.44{S}⁻⁴/1.10{S}⁻³/549.95 9.78{S}⁻⁴/1.62{S}⁻⁴/8.16{S}⁻⁴/741 9.99{S}⁻⁴/4.18{S}⁻⁴/5.81{S}⁻⁴/501',
    ],
    3: [
        f'6.32{S}⁻²/6.10{S}⁻⁵/6.32{S}⁻²/990.5 5.83{S}⁻³/3.44{S}⁻⁴/5.48{S}⁻³/549.95 9.07{S}⁻³/7.40{S}⁻⁵/8.99{S}⁻³/941 3.32{S}⁻³/4.18{S}⁻⁴/2.90{S}⁻³/501',
        f'6.32{S}⁻²/6.10{S}⁻⁵/6.32{S}⁻²/990.5 5.83{S}⁻³/3.44{S}⁻⁴/5.48{S}⁻³/549.95 6.51{S}⁻³/9.00{S}⁻⁵/6.42{S}⁻³/891 3.32{S}⁻³/4.18{S}⁻⁴/2.90{S}⁻³/501',
        f'6.32{S}⁻²/6.10{S}⁻⁵/6.32{S}⁻²/990.5 5.83{S}⁻³/3.44{S}⁻⁴/5.48{S}⁻³/549.95 5.37{S}⁻³/1.09{S}⁻⁴/5.26{S}⁻³/841 3.32{S}⁻³/4.18{S}⁻⁴/2.90{S}⁻³/501',
        f'6.32{S}⁻²/6.10{S}⁻⁵/6.32{S}⁻²/990.5 5.83{S}⁻³/3.44{S}⁻⁴/5.48{S}⁻³/549.95 4.24{S}⁻³/1.62{S}⁻⁴/4.08{S}⁻³/741 3.32{S}⁻³/4.18{S}⁻⁴/2.90{S}⁻³/501',
    ],
}


def test_figure_settings_are_read_from_anneal_recipes_ts():
    # mid-training-annealing 的图：预热 2%、余弦降到 10%、WSD 最后 20%，本图乘上 1000 步
    assert (_ts('AN_WARMUP'), _ts('AN_FLOOR'), _ts('AN_DECAY')) == (0.02, 0.1, 0.2)
    assert FIG_WARMUP == round(_ts('AN_WARMUP') * FIG_T) and FIG_FLOOR == _ts('AN_FLOOR')
    assert round(_ts('AN_DECAY') * FIG_T) == FIG_DECAYS[1]
    assert FIG_CURV == (0.5, 0.125, 0.03125, 0.0078125, 0.001953125)
    assert FIG_KINDS == ('const', 'cos', 'wsd', 'lin') and FIG_NOISES == (0, 0.004, 0.02, 0.1)
    # 图的三种有衰减的调度就是本文件的三种，峰值 1、预热 20 步
    for t in range(0, 1001, 7):
        # 余弦那一项的乘除次序不同：容差 10⁻¹⁵，实测最多差 2.2 × 10⁻¹⁶
        assert figure_lr('cos', t, 200) == pytest.approx(warmup_cosine(t, 1000, 20, 1.0, 0.1), abs=1e-15)
        assert figure_lr('wsd', t, 300) == wsd(t, 1000, 20, 300, 1.0)
        assert figure_lr('lin', t, 100) == linear_to_zero(t, 1000, 20, 1.0)


def test_figure_twins_match_the_typescript_readouts_with_the_same_guards():
    line = lambda di, si: ' '.join(  # noqa: E731
        '/'.join(figure_readouts(di, si)['rows'][k][c] for c in ('loss', 'bias', 'noise', 'area')) for k in FIG_KINDS
    )
    for si, rows in TABLE.items():
        assert [line(di, si) for di in range(4)] == rows
    r = figure_readouts(1, 2)
    assert (r['decay'], r['noise']) == ('200\u00a0步（20%）', '0.02')
    assert [figure_readouts(di, 0)['decay'] for di in range(4)] == ['100\u00a0步（10%）', '200\u00a0步（20%）', '300\u00a0步（30%）', '500\u00a0步（50%）']
    assert [figure_readouts(1, si)['noise'] for si in range(4)] == ['0', '0.004', '0.02', '0.1']
    # 噪声 0.004 和 0.1 的两档：默认的衰减段
    assert line(1, 1) == f'2.59{S}⁻³/6.10{S}⁻⁵/2.53{S}⁻³/990.5 5.63{S}⁻⁴/3.44{S}⁻⁴/2.19{S}⁻⁴/549.95 3.47{S}⁻⁴/9.00{S}⁻⁵/2.57{S}⁻⁴/891 5.34{S}⁻⁴/4.18{S}⁻⁴/1.16{S}⁻⁴/501'
    assert line(1, 3) == f'6.32{S}⁻²/6.10{S}⁻⁵/6.32{S}⁻²/990.5 5.83{S}⁻³/3.44{S}⁻⁴/5.48{S}⁻³/549.95 6.51{S}⁻³/9.00{S}⁻⁵/6.42{S}⁻³/891 3.32{S}⁻³/4.18{S}⁻⁴/2.90{S}⁻³/501'
    # 每个非零的读数离进位的中点在末位的 0.02 以外（和 TypeScript 的 toExponential 只在正好的中点上可能不同）
    for d in FIG_DECAYS:
        for s2 in FIG_NOISES:
            for k in FIG_KINDS:
                b, n, _ = figure_run(k, d, s2)
                for x in (b, n, b + n):
                    if x:
                        f = (x / 10 ** math.floor(math.log10(x)) * 100) % 1
                        assert abs(f - 0.5) > 0.02, (k, d, s2, x)
    assert [figure_fmt(x) for x in (0.0126, 9.99e-4, 6.099e-5, 0.09999, 0)] == [f'1.26{S}⁻²', f'9.99{S}⁻⁴', f'6.10{S}⁻⁵', f'1.00{S}⁻¹', '0']
    assert [figure_area_fmt(x) for x in (990.5, 549.9500000000003, 740.9999999999999, 0, 1000)] == ['990.5', '549.95', '741', '0', '1000']
    # 守卫和 src/lib/lr-schedule.ts 一样，数照 TypeScript 的 String 打印
    for bad in ('', 'cosine', 'WSD'):
        with pytest.raises(ValueError, match=rf'^the schedule is one of const, cos, wsd, lin, got {re.escape(bad)}$'):
            figure_lr(bad, 0, 200)
    for bad in (-1, 1001, 2.5, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the step is an integer in \[0, 1000\], got {re.escape(_js(bad))}$'):
            figure_lr('cos', bad, 200)
    for bad in (0, 150, 1000, float('nan'), np.True_):
        with pytest.raises(ValueError, match=rf'^the decay length is one of 100, 200, 300, 500, got {re.escape(_js(bad))}$'):
            figure_lr('wsd', 500, bad)
    for bad in (0.01, -0.02, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the noise is one of 0, 0.004, 0.02, 0.1, got {re.escape(_js(bad))}$'):
            figure_run('cos', 200, bad)
    for bad in (-1, 4, 0.5, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the decay switch is an integer in \[0, 3\], got {re.escape(_js(bad))}$'):
            figure_readouts(bad, 2)
        with pytest.raises(ValueError, match=rf'^the noise switch is an integer in \[0, 3\], got {re.escape(_js(bad))}$'):
            figure_readouts(1, bad)
    for bad in (-1e-9, 0.1, 1, float('nan'), float('inf')):
        with pytest.raises(ValueError, match=rf'^a value in \[0, 0.1\), got {re.escape(_js(bad))}$'):
            figure_fmt(bad)
    for bad in (-0.01, 1000.01, float('nan')):
        with pytest.raises(ValueError, match=rf'^an area in \[0, 1000\], got {re.escape(_js(bad))}$'):
            figure_area_fmt(bad)
    assert figure_readouts(1.0, 2.0) == figure_readouts(1, 2)
    assert figure_lr('lin', 0, 100) == 0.05 and figure_lr('lin', 1000, 500) == 0


def test_the_calc_answer_numbers():
    # T = 10000、W = 200、峰值 3 × 10⁻⁴、余弦降到 10%：第 5100 步余弦是 1.65 × 10⁻⁴，WSD（最后 20%）还是峰值，线性降到 0 是 1.5 × 10⁻⁴
    T, W, peak = 10_000, 200, 3e-4
    assert warmup_cosine(5100, T, W, peak, 0.1 * peak) == pytest.approx(1.65e-4, abs=1e-18)
    assert wsd(5100, T, W, 2000, peak) == peak
    assert linear_to_zero(5100, T, W, peak) == pytest.approx(1.5e-4, abs=1e-18)
    # WSD 从第 8000 步开始衰减；第 9000 步是 1.5 × 10⁻⁴，(1-sqrt) 是 (1 − √0.5)·峰值 ≈ 8.79 × 10⁻⁵
    assert wsd(7999, T, W, 2000, peak) == wsd(8000, T, W, 2000, peak) == peak > wsd(8001, T, W, 2000, peak)
    assert wsd(9000, T, W, 2000, peak) == pytest.approx(1.5e-4, abs=1e-18)
    assert wsd(9000, T, W, 2000, peak, 'sqrt') == pytest.approx(8.79e-5, abs=1e-7)
    # 衰减段每步少 1.5 × 10⁻⁷（两个相近的数相减，容差 10⁻¹⁸，实测差 3.1 × 10⁻²⁰）；第 9000 步余弦的 u = 8800/9800 ≈ 0.898，学习率约 3.69 × 10⁻⁵，线性降到 0 约 3.06 × 10⁻⁵，比余弦低
    assert wsd(8000, T, W, 2000, peak) - wsd(8001, T, W, 2000, peak) == pytest.approx(1.5e-7, abs=1e-18)
    assert round(8800 / 9800, 3) == 0.898
    assert f'{warmup_cosine(9000, T, W, peak, 0.1 * peak):.2e}' == '3.69e-05'
    assert f'{linear_to_zero(9000, T, W, peak):.2e}' == '3.06e-05'
    assert linear_to_zero(9000, T, W, peak) < warmup_cosine(9000, T, W, peak, 0.1 * peak)
    # 面积（按峰值的步数）：余弦 5490.95，WSD 8901，线性降到 0 是 5001；1 万个数相加，容差 10⁻⁸，实测差 0
    area = lambda f: sum(f(t) for t in range(T)) / peak  # noqa: E731
    assert area(lambda t: warmup_cosine(t, T, W, peak, 0.1 * peak)) == pytest.approx(5490.95, abs=1e-8)
    assert area(lambda t: wsd(t, T, W, 2000, peak)) == pytest.approx(8901, abs=1e-8)
    assert area(lambda t: linear_to_zero(t, T, W, peak)) == pytest.approx(5001, abs=1e-8)
    # WSD 的面积是余弦的 1.62 倍、线性降到 0 的 1.78 倍（答案里的两个比值）
    assert round(8901 / 5490.95, 2) == 1.62 and round(8901 / 5001, 2) == 1.78
    # 预热题里 RAdam（1908.03265 v4 算法 2）的 ρ_t（本页算的）：β₂ = 0.999 时第 4 步 3.9975、第 5 步 4.996，第 5 步起 ρ_t > 4
    b2 = 0.999
    rho = [2 / (1 - b2) - 1 - 2 * t * b2**t / (1 - b2**t) for t in range(1, 6)]
    assert [round(r, 4) for r in rho] == [1.0, 1.9995, 2.9987, 3.9975, 4.996] and rho[3] < 4 < rho[4]
