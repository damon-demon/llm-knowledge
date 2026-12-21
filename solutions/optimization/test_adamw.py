import inspect
import math

import numpy as np
import pytest
import torch

from adamw import (
    ETAS,
    LAMS,
    MODES,
    STEPS,
    _js,
    adamw_step,
    equilibrium_rms,
    figure_decay,
    figure_fix,
    figure_norm,
    figure_readouts,
    figure_share,
    param_groups,
    timescale,
)

# 和 tests/unit/weight-decay.test.tsx 的表一样：「乘学习率」时 5 个 η × 5 个 λ 的 τ / 倍数 / 最后 1000 步 / 初始化 / 均方根的终点 / 平衡值，按 η 再按 λ 排
MUL = [
    '400000/40.00/0.2%/97.5%/0.031/0.11 133333/13.33/0.7%/92.8%/0.030/0.065 40000/4.00/2.5%/77.9%/0.027/0.035 13333/1.33/7.2%/47.2%/0.020/0.020 4000/0.40/22.1%/8.2%/0.011/0.011',
    '200000/20.00/0.5%/95.1%/0.052/0.16 66667/6.67/1.5%/86.1%/0.050/0.091 20000/2.00/4.9%/60.7%/0.042/0.050 6667/0.67/13.9%/22.3%/0.028/0.029 2000/0.20/39.4%/0.7%/0.016/0.016',
    '100000/10.00/1.0%/90.5%/0.097/0.22 33333/3.33/3.0%/74.1%/0.088/0.13 10000/1.00/9.5%/36.8%/0.066/0.071 3333/0.33/25.9%/5.0%/0.041/0.041 1000/0.10/63.2%/0.0%/0.022/0.022',
    '50000/5.00/2.0%/81.9%/0.18/0.32 16667/1.67/5.8%/54.9%/0.15/0.18 5000/0.50/18.1%/13.5%/0.099/0.10 1667/0.17/45.1%/0.2%/0.058/0.058 500/0.05/86.5%/0.0%/0.032/0.032',
    '33333/3.33/3.0%/74.1%/0.26/0.39 11111/1.11/8.6%/40.7%/0.20/0.22 3333/0.33/25.9%/5.0%/0.12/0.12 1111/0.11/59.4%/0.0%/0.071/0.071 333/0.03/95.0%/0.0%/0.039/0.039',
]
FREE_TAU = '100000/10.00/1.0%/90.5% 33333/3.33/3.0%/74.1% 10000/1.00/9.5%/36.8% 3333/0.33/25.9%/5.0% 1000/0.10/63.2%/0.0%'.split(' ')
FREE_NORM = [
    '0.030/0.056 0.026/0.032 0.018/0.018 0.010/0.010 0.0056/0.0056',
    '0.051/0.11 0.046/0.065 0.034/0.035 0.020/0.020 0.011/0.011',
    '0.097/0.22 0.088/0.13 0.066/0.071 0.041/0.041 0.022/0.022',
    '0.19/0.45 0.17/0.26 0.13/0.14 0.082/0.082 0.045/0.045',
    '0.29/0.67 0.26/0.39 0.20/0.21 0.12/0.12 0.067/0.067',
]
# atol 1e-12：torch 2.12.0、2.15.0 的 addcdiv_ 先除以 √(1 − β₂ᵗ) 再加 ε、乘法也可能走 FMA，和这里的 √(v̂) 差在最后几位；20 步累积以后比 1e-14 还小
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
    # 各坐标的量级差三个数量级，L2 被 √v̂ 除以后各坐标拉回得不一样，和解耦的分得开
    return [rng.standard_normal(d) * np.array([1e-3, 1e-2, 1.0, 10.0, 0.5]) for _ in range(n)]


SETS = ((1e-3, 0.9, 0.999, 1e-8, 0.01), (0.1, 0.9, 0.95, 1e-8, 0.5), (0.05, 0.5, 0.75, 1e-3, 0.1), (0.02, 0.9, 0.999, 1e-8, 0.0))


def _ours(grads, theta0, lr, b1, b2, eps, wd, decoupled):
    theta, m, v, out = theta0.copy(), np.zeros_like(theta0), np.zeros_like(theta0), []
    for t, g in enumerate(grads, 1):
        theta, m, v = adamw_step(theta, g, m, v, t, lr, b1, b2, eps, weight_decay=wd, decoupled=decoupled)
        out.append(theta)
    return out


def test_adamw_matches_torch_adamw_for_20_steps():
    theta0 = np.array([0.3, -1.2, 2.0, 0.7, -0.4])
    grads = _grads()
    for lr, b1, b2, eps, wd in SETS:
        want = _torch_steps(torch.optim.AdamW, grads, theta0, lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
        for got, w in zip(_ours(grads, theta0, lr, b1, b2, eps, wd, True), want):
            np.testing.assert_allclose(got, w, rtol=0, atol=ATOL)
    # 默认的 weight decay 和 torch.optim.AdamW 一样是 0.01（2.12.0、2.15.0）；Adam 的默认是 0
    assert inspect.signature(adamw_step).parameters['weight_decay'].default == 0.01
    assert inspect.signature(torch.optim.AdamW).parameters['weight_decay'].default == 0.01
    assert inspect.signature(torch.optim.Adam).parameters['weight_decay'].default == 0


def test_l2_matches_torch_adam_with_weight_decay_and_the_decoupled_flag_is_adamw():
    theta0 = np.array([0.3, -1.2, 2.0, 0.7, -0.4])
    grads = _grads(seed=1)
    for lr, b1, b2, eps, wd in SETS:
        want = _torch_steps(torch.optim.Adam, grads, theta0, lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
        for got, w in zip(_ours(grads, theta0, lr, b1, b2, eps, wd, False), want):
            np.testing.assert_allclose(got, w, rtol=0, atol=ATOL)
        # torch.optim.Adam(decoupled_weight_decay=True) 就是 AdamW（两个版本都有这个参数）
        dec = _torch_steps(torch.optim.Adam, grads, theta0, lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd, decoupled_weight_decay=True)
        for got, w in zip(_ours(grads, theta0, lr, b1, b2, eps, wd, True), dec):
            np.testing.assert_allclose(got, w, rtol=0, atol=ATOL)
    # λ = 0 时两种写法一样；λ > 0 时分得开
    np.testing.assert_array_equal(_ours(grads, theta0, 0.1, 0.9, 0.95, 1e-8, 0.0, False)[-1], _ours(grads, theta0, 0.1, 0.9, 0.95, 1e-8, 0.0, True)[-1])
    assert np.abs(_ours(grads, theta0, 0.1, 0.9, 0.95, 1e-8, 0.5, False)[-1] - _ours(grads, theta0, 0.1, 0.9, 0.95, 1e-8, 0.5, True)[-1]).max() > 1e-3


def test_one_step_shrinks_first_then_takes_the_adam_step():
    # θ' = (1 − ηλ)θ − η m̂/(√v̂ + ε)：先衰减再更新，不是 (θ − η u)(1 − ηλ)
    theta, g = np.array([2.0, -1.0]), np.array([0.5, 4.0])
    lr, wd, eps = 0.1, 0.5, 0.25
    got = adamw_step(theta, g, np.zeros(2), np.zeros(2), 1, lr, 0.9, 0.999, eps, weight_decay=wd)[0]
    u = g / (np.abs(g) + eps)
    # atol 1e-15（这一题的三处都是）：两边是同一个式子，只差运算次序，差不过末位（实测 0）
    np.testing.assert_allclose(got, (1 - lr * wd) * theta - lr * u, rtol=0, atol=1e-15)
    assert np.abs(got - (theta - lr * u) * (1 - lr * wd)).max() > 1e-3
    # 衰减乘的是学习率乘 λ：只乘 λ 的话差得很远
    assert np.abs(got - ((1 - wd) * theta - lr * u)).max() > 0.5
    # L2：λθ 进了梯度，第 1 步按 (g + λθ)/(|g + λθ| + ε) 走，θ 不先乘 1 − ηλ
    g2 = g + wd * theta
    np.testing.assert_allclose(adamw_step(theta, g, np.zeros(2), np.zeros(2), 1, lr, 0.9, 0.999, eps, weight_decay=wd, decoupled=False)[0], theta - lr * g2 / (np.abs(g2) + eps), rtol=0, atol=1e-15)
    # 返回新的状态，不改调用者的数组：两种写法都查，L2 的一档也不能在原地把 λθ 加进 g
    m, v = np.zeros(2), np.zeros(2)
    for dec in (True, False):
        adamw_step(theta, g, m, v, 1, lr, weight_decay=wd, decoupled=dec)
        assert theta.tolist() == [2.0, -1.0] and g.tolist() == [0.5, 4.0] and m.tolist() == [0.0, 0.0] and v.tolist() == [0.0, 0.0]


def test_l2_pulls_back_small_gradient_coordinates_much_harder_than_decoupled_decay():
    # 1711.05101 v3 命题 2 的机制：L2 的 λθ 被 √v̂ 除，v̂ 小（梯度小）的坐标被拉回得多；解耦的衰减两个坐标一样
    theta = np.array([1.0, 1.0])
    m, v = np.zeros(2), np.array([1e-6, 1.0])  # 梯度的量级 10⁻³ 和 1 留下的二阶矩
    t, lr, wd = 10000, 1e-3, 0.01  # t 很大，偏差修正可以忽略
    dec = theta - adamw_step(theta, np.zeros(2), m, v, t, lr, weight_decay=wd)[0]
    l2 = theta - adamw_step(theta, np.zeros(2), m, v, t, lr, weight_decay=wd, decoupled=False)[0]
    # atol 1e-15：1 − (1 − ηλ) 差在末位
    np.testing.assert_allclose(dec, [lr * wd, lr * wd], rtol=0, atol=1e-15)
    # 页面上说的「约 950 倍」：拉回的量是 9.54 × 10⁻⁴ 和 1.00 × 10⁻⁶，解耦的两个都是 10⁻⁵
    assert 950 < l2[0] / l2[1] < 960
    assert l2[0] / dec[0] > 90 and l2[1] / dec[1] < 0.2
    # SGD 上两者一样（命题 1）：torch.optim.SGD（2.12.0、2.15.0）的 weight_decay 是 L2，不带动量时等于每步先乘 1 − ηλ
    grads = _grads(seed=2)
    theta0 = np.array([0.3, -1.2, 2.0, 0.7, -0.4])
    want = _torch_steps(torch.optim.SGD, grads, theta0, lr=0.05, weight_decay=0.2)
    th = theta0.copy()
    for g, w in zip(grads, want):
        th = (1 - 0.05 * 0.2) * th - 0.05 * g
        np.testing.assert_allclose(th, w, rtol=0, atol=ATOL)


def test_with_no_data_gradient_adamw_shrinks_by_a_factor_and_l2_by_about_lr_a_step():
    # AdamW：m、v 一直是 0，权重正好是 (1 − ηλ)ᵗ θ₀；Adam 加 L2：m̂/√v̂ 约是 sign(θ)，每步缩约 η，大小权重缩得一样多，和 λ 几乎无关
    lr = 1e-3
    out = {}
    for wd in (0.1, 0.01):
        for dec in (True, False):
            th, m, v = np.array([1.0, 10.0]), np.zeros(2), np.zeros(2)
            for t in range(1, 101):
                th, m, v = adamw_step(th, np.zeros(2), m, v, t, lr, weight_decay=wd, decoupled=dec)
            out[wd, dec] = th
    # atol 1e-14：100 次连乘 1 − ηλ 和一次乘方差在末几位，10 的末位是 1.8e-15（实测 2.2e-16）
    np.testing.assert_allclose(out[0.1, True], (1 - lr * 0.1) ** 100 * np.array([1.0, 10.0]), rtol=0, atol=1e-14)
    assert [f'{x:.3f}' for x in out[0.1, True]] == ['0.990', '9.900']
    # 页面上说的 0.098 和 0.0998：100 步各缩了约 100η = 0.1；λ 换成 0.01 差不到 10⁻⁶
    shrink = np.array([1.0, 10.0]) - out[0.1, False]
    # atol 1e-4：0.0983、0.0998 是四位小数，容一个末位
    np.testing.assert_allclose(shrink, [0.0983, 0.0998], rtol=0, atol=1e-4)
    np.testing.assert_allclose(np.array([1.0, 10.0]) - out[0.01, False], shrink, rtol=0, atol=1e-6)


def test_the_weights_are_an_exponential_average_of_minus_u_over_lambda():
    # 2405.13698 v3 式 (6)：θ_t = (1 − ηλ)θ_{t−1} + ηλ q_t，q_t = −u_t/λ；展开以后系数加起来是 1
    rng = np.random.default_rng(3)
    grads = [rng.standard_normal(4) for _ in range(200)]
    theta0, lr, wd = np.array([1.0, -2.0, 0.5, 3.0]), 0.01, 0.4
    d = lr * wd
    # 解耦时 m、v 和 θ 无关：λ = 0 时每步走的 −η u_t 就是 λ > 0 时的那一步更新
    plain = _ours(grads, theta0, lr, 0.9, 0.999, 1e-8, 0.0, True)
    u = [-(b - a) / lr for a, b in zip([theta0] + plain[:-1], plain)]
    T = len(grads)
    coef = [d * (1 - d) ** (T - t) for t in range(1, T + 1)]
    want = (1 - d) ** T * theta0 + sum(c * (-ut / wd) for c, ut in zip(coef, u))
    # atol 1e-12：两种求和次序差在最后几位
    np.testing.assert_allclose(_ours(grads, theta0, lr, 0.9, 0.999, 1e-8, wd, True)[-1], want, rtol=0, atol=1e-12)
    # abs_tol 1e-14：201 项相加，每加一次差半个末位（实测 4.4e-16）
    assert math.isclose((1 - d) ** T + sum(coef), 1, rel_tol=0, abs_tol=1e-14)


def test_param_groups_decay_only_the_matrices_and_match_torch_with_two_groups():
    params = {'w': np.ones((3, 2)), 'b': np.ones(3), 'ln': np.ones(3), 'emb': np.ones((4, 2))}
    groups = param_groups(params, 0.1)
    assert groups == [{'params': ['w', 'emb'], 'weight_decay': 0.1}, {'params': ['b', 'ln'], 'weight_decay': 0.0}]
    assert param_groups({}, 0.1) == [{'params': [], 'weight_decay': 0.1}, {'params': [], 'weight_decay': 0.0}]
    # 换一个 λ；三维的（卷积核）衰减，标量不衰减
    assert param_groups({'k': np.ones((2, 2, 2)), 's': np.float64(1.0), 'g': np.ones(2)}, 0.3) == [{'params': ['k'], 'weight_decay': 0.3}, {'params': ['s', 'g'], 'weight_decay': 0.0}]
    # 两组交给 torch.optim.AdamW，梯度一直是 0：矩阵每步乘 1 − ηλ，一维的不动
    tp = {n: torch.tensor(p, dtype=torch.float64, requires_grad=True) for n, p in params.items()}
    opt = torch.optim.AdamW([{'params': [tp[n] for n in gr['params']], 'weight_decay': gr['weight_decay']} for gr in groups], lr=0.1, foreach=False)
    ours = {n: p.copy() for n, p in params.items()}
    state = {n: (np.zeros_like(p), np.zeros_like(p)) for n, p in params.items()}
    wd = {n: gr['weight_decay'] for gr in groups for n in gr['params']}
    for t in range(1, 11):
        for p in tp.values():
            p.grad = torch.zeros_like(p)
        opt.step()
        for n in ours:
            ours[n], *s = adamw_step(ours[n], np.zeros_like(ours[n]), *state[n], t, 0.1, weight_decay=wd[n])
            state[n] = tuple(s)
    for n in ours:
        np.testing.assert_allclose(ours[n], tp[n].detach().numpy(), rtol=0, atol=ATOL)
    # atol 1e-15：10 次连乘 0.99 和一次乘方差在末位（实测 1.1e-16）
    np.testing.assert_allclose(ours['w'], 0.99**10 * np.ones((3, 2)), rtol=0, atol=1e-15)
    assert ours['b'].tolist() == [1.0, 1.0, 1.0]


def test_timescale_is_one_over_lr_times_lambda_and_its_fraction_of_the_run():
    assert timescale(1e-3, 0.1, 10000) == (10000.0, 1.0)
    # rel_tol 1e-15（这一题都是）：τ 是一次乘、一次除，比例再除一次，每次差半个末位（实测最多 1.7e-16）
    tau, frac = timescale(3e-4, 0.1, 50000)
    assert math.isclose(tau, 1 / 3e-5, rel_tol=1e-15) and math.isclose(frac, 1 / 1.5, rel_tol=1e-15)
    # 2505.13738 v2 式 (2)：τ = B/(ηλD)，步数是 D/B（这里 B 是 512 个 2048 token 的序列，D 约 1050 亿 token，走 10⁵ 步）
    B = 512 * 2048
    D = B * 10**5
    assert math.isclose(timescale(2e-3, 0.1, D // B)[1], B / (2e-3 * 0.1 * D), rel_tol=1e-15)
    # 学习率和 λ 各换一个值；η 翻倍时 τ 减半
    assert timescale(2e-3, 0.1, 10000)[0] == pytest.approx(5000, rel=1e-15, abs=0)
    assert timescale(1e-3, 0.4, 10000)[0] == pytest.approx(2500, rel=1e-15, abs=0)


def test_equilibrium_rms_is_the_fixed_point_and_the_closed_form_of_2305_17212():
    for lr, d in ((1e-3, 1e-4), (3e-3, 3e-3), (0.1, 0.3)):
        q = equilibrium_rms(lr, d)
        # rel_tol 1e-14：不动点代回递推，几次乘加的舍入（实测 1.8e-16）
        assert math.isclose((1 - d) ** 2 * q * q + lr * lr, q * q, rel_tol=1e-14)
        # 式 (16)：r_t² = aᵗ r₀² + η²(1 − aᵗ)/(1 − a)，a = (1 − d)²；1 − a = 2d − d²
        a = (1 - d) ** 2
        r = figure_norm(lr, d)
        # rel_tol 1e-12：d = 10⁻⁴ 时 1 − a 只有 2 × 10⁻⁴，闭式里 1 − a 的相消和递推里按 a 衰减着累积的舍入都放大约 1/(2d) = 5000 倍，开方后各约 2.8e-13（实测 5.9e-14）
        for i in (1, 10, 100):
            assert math.isclose(r[i], math.sqrt(a ** (i * 100) * 0.0004 + lr * lr * (1 - a ** (i * 100)) / (1 - a)), rel_tol=1e-12)
    # d = ηλ 时是 √(η/(2λ − ηλ²))（式 (18)），比表 1 的 √(η/(2λ)) 大一点
    # rel_tol 1e-14 和 1e-15：同一个数的两种写法，几次舍入（实测 1.8e-16 和 0）
    for lr, wd in ((1e-3, 0.1), (3e-3, 1), (0.1, 3)):
        assert math.isclose(equilibrium_rms(lr, lr * wd), math.sqrt(lr / (2 * wd - lr * wd * wd)), rel_tol=1e-14)
        assert equilibrium_rms(lr, lr * wd) > math.sqrt(lr / (2 * wd))
    assert math.isclose(equilibrium_rms(0.1, 0.3), 0.1 / math.sqrt(0.51), rel_tol=1e-15)


def test_the_numbers_of_the_calc_and_compare_answers():
    # 计算题：一行 C = 4096 个数、η = 10⁻³、λ = 0.1，范数 4.53（√(4.096/0.19999) = 4.5256），每个坐标 0.0707
    C, lr, wd = 4096, 1e-3, 0.1
    rms = equilibrium_rms(lr, lr * wd)
    assert round(math.sqrt(C) * rms, 2) == 4.53 and round(rms, 4) == 0.0707
    # 转角 √(2d − d²) = 0.0141 弧度、0.81°；表 1 带动量的 √(2ηλ(1 − β₁)/(1 + β₁))，β₁ = 0.9 时 3.24 × 10⁻³ 弧度、0.19°
    turn = math.sqrt(2 * lr * wd - (lr * wd) ** 2)
    assert round(turn, 4) == 0.0141 and round(math.degrees(turn), 2) == 0.81
    turn1 = math.sqrt(2 * lr * wd * (1 - 0.9) / (1 + 0.9))
    assert round(turn1, 5) == 0.00324 and round(math.degrees(turn1), 2) == 0.19
    # η 翻倍范数是 6.40，λ 翻倍是 3.20，哪个翻倍转角都是 0.0200、时间尺度都是 5000 步
    assert round(math.sqrt(C) * equilibrium_rms(2 * lr, 2 * lr * wd), 2) == 6.40
    assert round(math.sqrt(C) * equilibrium_rms(lr, 2 * lr * wd), 2) == 3.20
    assert round(math.sqrt(4 * lr * wd - (2 * lr * wd) ** 2), 4) == 0.0200
    assert round(timescale(2 * lr, wd, 10000)[0]) == round(timescale(lr, 2 * wd, 10000)[0]) == 5000
    # 概念题：η = 3 × 10⁻⁴、λ = 0.1 时是 33333 步
    assert round(timescale(3e-4, 0.1, 10000)[0]) == 33333
    # 对比题：转角在默认、乘学习率且 η = 3 × 10⁻³、不乘学习率时是 0.014、0.024、0.014
    assert [round(math.sqrt(2 * d - d * d), 3) for d in (1e-4, 3e-4, 1e-4)] == [0.014, 0.024, 0.014]
    # 不乘学习率时平衡值是默认的 3 倍（d 不变，和 η 成正比），乘学习率时约 √3 倍（多出 √((2 − 10⁻⁴)/(2 − 3 × 10⁻⁴)) − 1 ≈ 5 × 10⁻⁵）
    base = equilibrium_rms(1e-3, 1e-4)
    # rel_tol 1e-14：d 一样，比值就是 3η/η，只差几次舍入（实测 0）
    assert math.isclose(equilibrium_rms(3e-3, 1e-4) / base, 3, rel_tol=1e-14)
    assert math.isclose(equilibrium_rms(3e-3, 3e-4) / base, math.sqrt(3), rel_tol=1e-4)


def test_a_random_walk_of_sign_updates_reaches_the_equilibrium_rms():
    # β₁ = β₂ = 0、ε = 0 时 Adam 的更新正好是 sign(g)；梯度的符号随机、和权重无关，每个坐标就是每步 ±η 的随机游走
    rng = np.random.default_rng(4)
    C, lr, wd = 20000, 0.01, 1.0
    theta, m, v = np.full(C, 0.02), np.zeros(C), np.zeros(C)
    rms = {}
    for t in range(1, 3001):
        g = rng.integers(0, 2, C) * 2.0 - 1.0
        theta, m, v = adamw_step(theta, g, m, v, t, lr, 0.0, 0.0, 0.0, weight_decay=wd)
        if t in (50, 3000):
            rms[t] = math.sqrt(float(np.mean(theta * theta)))
    d = lr * wd
    a = (1 - d) ** 2
    # 2 万个坐标的均方，相对的标准差约 √(2/C) = 1%，均方根约 0.5%；2% 的容差约是 4 倍
    assert math.isclose(rms[50], math.sqrt(a**50 * 0.0004 + lr * lr * (1 - a**50) / (1 - a)), rel_tol=0.02)
    assert math.isclose(rms[3000], equilibrium_rms(lr, d), rel_tol=0.02)
    # 平衡值 0.071 离起点 0.02 和不衰减时的 √(0.0004 + 3000η²) = 0.55 都很远
    # abs 5e-5：0.0709 是四位小数，半个末位
    assert equilibrium_rms(lr, d) == pytest.approx(0.0709, abs=5e-5)


def test_the_guards_on_both_sides_with_typescript_number_printing():
    ok = dict(theta=np.zeros(1), g=[1.0], m=np.zeros(1), v=np.zeros(1))
    assert adamw_step(t=np.int64(3), lr=0.1, weight_decay=0.0, **ok)[0].shape == (1,)
    assert adamw_step(np.zeros(0), [], np.zeros(0), np.zeros(0), 1, 0.1)[0].shape == (0,)
    for bad, s in ((0, '0'), (-1e-3, '-0.001'), (math.inf, 'Infinity'), (math.nan, 'NaN'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the learning rate must be a positive finite number, got {s}$'):
            adamw_step(t=1, lr=bad, **ok)
    for bad, s in ((0, '0'), (1.5, '1.5'), (math.inf, 'Infinity'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the step t must be a positive integer, got {s}$'):
            adamw_step(t=bad, lr=0.1, **ok)
    with pytest.raises(ValueError, match=r'^beta1 and beta2 must be in \[0, 1\), got 1 and 0.999$'):
        adamw_step(t=1, lr=0.1, beta1=1, **ok)
    with pytest.raises(ValueError, match=r'^beta1 and beta2 must be in \[0, 1\), got 0.9 and -0.5$'):
        adamw_step(t=1, lr=0.1, beta2=-0.5, **ok)
    with pytest.raises(ValueError, match='^eps must be a non-negative finite number, got -1e-8$'):
        adamw_step(t=1, lr=0.1, eps=-1e-8, **ok)
    # λ = 0 能过（不衰减的那一组），负的、无穷、NaN 和 True 报错
    for bad, s in ((-0.1, '-0.1'), (math.inf, 'Infinity'), (math.nan, 'NaN'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the weight decay must be a non-negative finite number, got {s}$'):
            adamw_step(t=1, lr=0.1, weight_decay=bad, **ok)
        with pytest.raises(ValueError, match=f'^the weight decay must be a non-negative finite number, got {s}$'):
            adamw_step(t=1, lr=0.1, weight_decay=bad, decoupled=False, **ok)
    # timescale：λ 要是正的，步数是正整数
    # rel 1e-15：一次乘、一次除（实测 1.25e-16）
    assert timescale(1e-3, 1e-12, 1)[0] == pytest.approx(1e15, rel=1e-15, abs=0)
    for bad, s in ((0, '0'), (-0.1, '-0.1'), (math.inf, 'Infinity')):
        with pytest.raises(ValueError, match=f'^the weight decay must be a positive finite number, got {s}$'):
            timescale(1e-3, bad, 100)
    for bad, s in ((0, '0'), (2.5, '2.5'), (math.inf, 'Infinity'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the number of steps must be a positive integer, got {s}$'):
            timescale(1e-3, 0.1, bad)
    with pytest.raises(ValueError, match='^the learning rate must be a positive finite number, got 0$'):
        timescale(0, 0.1, 100)
    # equilibrium_rms：d 在 (0, 1) 里
    assert equilibrium_rms(1e-3, 0.999999) > 0
    for bad, s in ((0, '0'), (1, '1'), (math.nan, 'NaN'), (-0.5, '-0.5')):
        with pytest.raises(ValueError, match=rf'^the decay per step must be in \(0, 1\), got {s}$'):
            equilibrium_rms(1e-3, bad)
    with pytest.raises(ValueError, match='^the learning rate must be a positive finite number, got -1$'):
        equilibrium_rms(-1, 0.1)
    # _js 和 TypeScript 的 String 一样
    assert [_js(x) for x in (1e-8, 1e-6, 1e21, 2.0, -0.0, np.float64(0.25), np.int64(7))] == ['1e-8', '0.000001', '1e+21', '2', '0', '0.25', '7']


def test_the_figure_twins_guards_match_src_lib_weight_decay_ts():
    # rel 1e-15：一次乘法（实测 0）
    assert figure_decay(0.5, 1.9, 0) == pytest.approx(0.95, rel=1e-15, abs=0)
    assert figure_decay(2e-3, 0.1, 1) == 1e-3 * 0.1
    for bad, s in ((0, '0'), (-1e-3, '-0.001'), (math.inf, 'Infinity'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=f'^the learning rate must be a positive finite number, got {s}$'):
            figure_decay(bad, 0.1, 0)
        with pytest.raises(ValueError, match=f'^the learning rate must be a positive finite number, got {s}$'):
            figure_norm(bad, 0.1)
    for bad, s in ((0, '0'), (-0.1, '-0.1'), (math.inf, 'Infinity'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=f'^the weight decay must be a positive finite number, got {s}$'):
            figure_decay(1e-3, bad, 0)
    for bad, s in ((2, '2'), (-1, '-1'), (0.5, '0.5'), (math.nan, 'NaN'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the decay switch is 0 or 1, got {s}$'):
            figure_decay(1e-3, 0.1, bad)
    for args, s in (((1, 1, 0), '1'), ((1e-3, 1000, 1), '1'), ((2, 1, 0), '2')):
        with pytest.raises(ValueError, match=rf'^the decay per step must be in \(0, 1\), got {s}$'):
            figure_decay(*args)
    for bad, s in ((0, '0'), (1, '1'), (-0.1, '-0.1'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=rf'^the decay per step must be in \(0, 1\), got {s}$'):
            figure_share(bad)
        with pytest.raises(ValueError, match=rf'^the decay per step must be in \(0, 1\), got {s}$'):
            figure_norm(1e-3, bad)
    assert len(figure_share(0.999999)) == 101
    assert [figure_fix(x) for x in (0.00559, 0.0099, 0.01, 0.0661, 0.0995, 0.1, 0.894, 0.999, 1, 9.94, 1e-6)] == ['0.0056', '0.0099', '0.010', '0.066', '0.100', '0.10', '0.89', '1.00', '1.0', '9.9', '0.0000']
    for bad, s in ((0, '0'), (-0.1, '-0.1'), (10, '10'), (math.inf, 'Infinity'), (math.nan, 'NaN')):
        with pytest.raises(ValueError, match=rf'^a norm in \(0, 10\), got {s}$'):
            figure_fix(bad)


def test_the_figure_readouts_equal_src_lib_weight_decay_ts_at_every_setting():
    line = lambda r: f"{r['tau']}/{r['ratio']}/{r['last']}/{r['init']}/{r['end']}/{r['eq']}"
    for ei, e in enumerate(ETAS):
        assert ' '.join(line(figure_readouts(e, lam, 0)) for lam in LAMS) == MUL[ei]
        assert [line(figure_readouts(e, lam, 1)) for lam in LAMS] == [f'{t}/{n}' for t, n in zip(FREE_TAU, FREE_NORM[ei].split(' '))]
        for lam in LAMS:
            assert [figure_readouts(e, lam, m)['mode'] for m in (0, 1)] == list(MODES)
            # 和 TS 一样，1.0 就是 1
            assert figure_readouts(e, lam, 1.0) == figure_readouts(e, lam, 1)
    # 份量是 1 − (1 − d)^k（toBeCloseTo 一样的理由：连乘一万次和一次乘方差在末几位），第 0 点是 0、第 1 点是 100 步
    s = figure_share(1e-3)
    assert s[0] == 0 and len(s) == 101
    assert math.isclose(s[1], 1 - 0.999**100, rel_tol=1e-12) and math.isclose(s[100], 1 - 0.999**STEPS, rel_tol=1e-12)
    assert figure_norm(1e-3, 1e-4)[0] == 0.02


def test_no_readout_sits_near_a_rounding_midpoint():
    mid = lambda x, k: abs((x * 10**k) % 1 - 0.5)
    dec = lambda x: 4 if x < 0.01 else 3 if x < 0.1 else 2 if x < 1 else 1
    tau = pct = norm = 1.0
    for e in ETAS:
        for lam in LAMS:
            for mode in (0, 1):
                d = figure_decay(e, lam, mode)
                s = figure_share(d)
                tau = min(tau, mid(1 / d, 0), mid(1 / d / STEPS, 2))
                pct = min(pct, mid(100 * s[10], 1), mid(100 * (1 - s[100]), 1))
                for x in (float(figure_norm(e, d)[100]), equilibrium_rms(e, d)):
                    norm = min(norm, mid(x, dec(x)))
    # 和 TypeScript 的同一个测试一样：最近的 τ 和倍数离中点 1/6 个末位，百分比 0.003 个末位，范数 0.0075 个末位
    assert tau > 0.1 and pct > 0.002 and norm > 0.005
