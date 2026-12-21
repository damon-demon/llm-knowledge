import itertools
import math

import numpy as np
import pytest

from lion import (
    ANGLES,
    H,
    NORMS,
    _js,
    figure_angle,
    figure_argmax,
    figure_curve,
    figure_dual,
    figure_grad,
    figure_readouts,
    lion_step,
    steepest_step,
)

# 和 tests/unit/steepest.test.tsx 的表一样：每个角度的方向 u / ‖u‖₂ / u 和 g 的夹角 / 对偶范数 / h = 1 时一步的 ℓ2 长度，按 0°、15°、…、90° 排
L2 = '(1.00, 0.00)/1.00/0°/1.00/1.00 (0.97, 0.26)/1.00/0°/1.00/1.00 (0.87, 0.50)/1.00/0°/1.00/1.00 (0.71, 0.71)/1.00/0°/1.00/1.00 (0.50, 0.87)/1.00/0°/1.00/1.00 (0.26, 0.97)/1.00/0°/1.00/1.00 (0.00, 1.00)/1.00/0°/1.00/1.00'
LINF = '(1.00, 0.00)/1.00/0°/1.00/1.00 (1.00, 1.00)/1.41/30°/1.22/1.73 (1.00, 1.00)/1.41/15°/1.37/1.93 (1.00, 1.00)/1.41/0°/1.41/2.00 (1.00, 1.00)/1.41/15°/1.37/1.93 (1.00, 1.00)/1.41/30°/1.22/1.73 (0.00, 1.00)/1.00/0°/1.00/1.00'


def _algorithm2(theta, grads, lr, b1, b2, wd):
    """2302.06675 v4 附录 A 的算法 2，逐行照抄：c_t = β₁m_{t−1} + (1 − β₁)g_t，θ_t = θ_{t−1} − η(sign(c_t) + λθ_{t−1})，m_t = β₂m_{t−1} + (1 − β₂)g_t"""
    m, out = np.zeros_like(theta), []
    for g in grads:
        c = b1 * m + (1 - b1) * g
        theta = theta - lr * (np.sign(c) + wd * theta)
        m = b2 * m + (1 - b2) * g
        out.append(theta)
    return out


def _program1(theta, grads, lr, b1, b2, wd):
    """同一篇的 Program 1：interp(a, b, β) = (1 − β)a + βb，update = sign(interp(g, m, β₁)) + λw，再乘学习率"""
    interp = lambda a, b, beta: (1 - beta) * a + beta * b  # noqa: E731
    m, out = np.zeros_like(theta), []
    for g in grads:
        update = np.sign(interp(g, m, b1))
        m = interp(g, m, b2)
        update = (update + theta * wd) * lr
        theta = theta - update
        out.append(theta)
    return out


def _grads(n=20, d=6, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(d) for _ in range(n)]


SETS = ((1e-4, 0.9, 0.99, 0.0), (1e-4, 0.9, 0.99, 10.0), (3e-5, 0.95, 0.98, 0.1), (0.01, 0.5, 0.2, 1.0), (0.01, 0.0, 0.0, 0.0))


def _ours(theta, grads, lr, b1, b2, wd):
    m, out = np.zeros_like(theta), []
    for g in grads:
        theta, m = lion_step(theta, g, m, lr, b1, b2, wd)
        out.append(theta)
    return out


def test_lion_matches_algorithm_2_and_program_1_for_20_steps():
    # 固定种子的 20 个梯度；默认的 0.9、0.99，§4.4 语言任务上调过的 0.95、0.98，两个 β 不相等的一组和 β 都是 0 的一组
    theta0 = np.array([0.3, -1.2, 2.0, 0.7, -0.4, 0.05])
    grads = _grads()
    for lr, b1, b2, wd in SETS:
        for got, a, p in zip(_ours(theta0, grads, lr, b1, b2, wd), _algorithm2(theta0, grads, lr, b1, b2, wd), _program1(theta0, grads, lr, b1, b2, wd)):
            # atol 1e-15：三份做的是同样的逐元素乘法和加法（乘法、加法可交换，换了写法的次序也不改舍入），实测差 0；1e-15 是 θ ≈ 2 的几个末位
            np.testing.assert_allclose(got, a, rtol=0, atol=1e-15)
            np.testing.assert_allclose(got, p, rtol=0, atol=1e-15)
    # 默认的 β₁ = 0.9、β₂ = 0.99（v4 Program 1 的说明），weight decay 默认 0
    th, m = lion_step(theta0, grads[0], np.zeros(6), 1e-4)
    np.testing.assert_array_equal(th, _algorithm2(theta0, grads[:1], 1e-4, 0.9, 0.99, 0.0)[0])
    np.testing.assert_array_equal(m, (1 - 0.99) * grads[0])


def test_beta1_interpolates_the_update_and_beta2_updates_the_momentum():
    # 两个 β 对调：第 1 步动量是 0，取的符号一样；之后分开（20 步里最大的差超过 0.015，固定种子）
    theta0 = np.zeros(6)
    grads = _grads(seed=1)
    lion = _ours(theta0, grads, 0.01, 0.9, 0.99, 0.0)
    swapped = _ours(theta0, grads, 0.01, 0.99, 0.9, 0.0)
    np.testing.assert_array_equal(lion[0], swapped[0])
    assert max(np.abs(a - b).max() for a, b in zip(lion, swapped)) > 0.015
    # 动量是 β₂ 的指数移动平均：20 步以后正好是 Σ (1 − β₂) β₂^(20 − s) g_s
    m = np.zeros(6)
    for g in grads:
        _, m = lion_step(np.zeros(6), g, m, 0.01, 0.9, 0.99)
    want = sum((1 - 0.99) * 0.99 ** (20 - s) * g for s, g in enumerate(grads, 1))
    # atol 1e-15：递推和展开的和次序不同，m 在 0.04 以内，实测差 9.5 × 10⁻¹⁸
    np.testing.assert_allclose(m, want, rtol=0, atol=1e-15)
    # 一步里取 c = β₁m + (1 − β₁)g 的符号。m = 1 和 g = −2 方向相反：β₁ = 0.9 时 c = 0.7，听 m 的，一步走 −1；β₁ = 0.1 时 c = −1.7，听 g 的，一步走 +1
    m0, g0 = np.array([1.0]), np.array([-2.0])
    assert lion_step(np.zeros(1), g0, m0, 1.0, 0.9, 0.99)[0].tolist() == [-1.0]
    assert lion_step(np.zeros(1), g0, m0, 1.0, 0.1, 0.99)[0].tolist() == [1.0]
    # 换成取新动量的符号（Signum 的写法）：β₂ = 0.99 时新的 m 是 0.97，一步走 −1，和 β₁ = 0.1 的 Lion 相反
    assert (-np.sign(0.99 * m0 + (1 - 0.99) * g0)).tolist() == [-1.0]


def test_every_coordinate_moves_by_exactly_the_learning_rate_and_sign_zero_leaves_only_the_decay():
    theta = np.array([0.5, -2.0, 3.0, 0.0])
    m = np.array([0.0, 0.3, -0.1, 0.0])
    g = np.array([0.0, -5.0, 1e-9, 2.0])
    lr, wd = 0.01, 0.5
    new, _ = lion_step(theta, g, m, lr, 0.9, 0.99, wd)
    # c = 0.9m + 0.1g = (0, −0.23, −0.09, 0.2)：第一个坐标 sign(0) = 0，只乘 1 − ηλ；别的都是 ±η 再加衰减
    # atol 1e-15：右边的加减次序和 lion_step 不同，3 的末位是 4.4 × 10⁻¹⁶，实测差正好一个末位
    np.testing.assert_allclose(new, [0.5 * (1 - lr * wd), -2.0 + lr - lr * wd * -2.0, 3.0 + lr - lr * wd * 3.0, -lr], rtol=0, atol=1e-15)
    # 不带衰减时每个坐标正好走 η（c ≠ 0 的坐标），ℓ∞ 长度是 η、ℓ2 长度是 η√(非零的个数)
    # atol 1e-15：步长是两个 3 左右的数相减得来的，3 的末位是 4.4 × 10⁻¹⁶
    step = lion_step(theta, g, m, lr, 0.9, 0.99)[0] - theta
    np.testing.assert_allclose(np.abs(step), [0, lr, lr, lr], rtol=0, atol=1e-15)
    # rel_tol 1e-12：每个坐标的 η 带着上面 ≤ 4.4 × 10⁻¹⁶ 的绝对误差，相对 η = 0.01 是 4.4 × 10⁻¹⁴，实测 6.8 × 10⁻¹⁵
    assert math.isclose(float(np.linalg.norm(step)), lr * math.sqrt(3), rel_tol=1e-12)
    # 梯度一直是 0、动量从 0 起：c 一直是 0，权重正好是 (1 − ηλ)ᵗθ₀，和 torch 2.12.0、2.15.0 的 AdamW 一样；2302.06675 v4 §5 的 ViT 例子 η = 10⁻⁴、λ = 10 和 AdamW 的 10⁻³、1 每步衰减一样
    th, mm = theta.copy(), np.zeros(4)
    for _ in range(100):
        th, mm = lion_step(th, np.zeros(4), mm, 1e-4, weight_decay=10.0)
    # atol 1e-14：100 步逐元素的减法各舍入一次（θ 在 3 以内，每次最多 2.2 × 10⁻¹⁶），不经过 BLAS，实测 1.3 × 10⁻¹⁵；右边的幂经过 libm，差一个末位也只有 3 × 10⁻¹⁶
    np.testing.assert_allclose(th, (1 - 1e-4 * 10.0) ** 100 * theta, rtol=0, atol=1e-14)
    # rel_tol 1e-12：两个乘积各舍入一次，实测相等
    assert math.isclose(1e-4 * 10.0, 1e-3 * 1.0, rel_tol=1e-12)
    # 返回新的状态，不改调用者的数组
    assert theta.tolist() == [0.5, -2.0, 3.0, 0.0] and m.tolist() == [0.0, 0.3, -0.1, 0.0]


def test_special_cases_signsgd_and_signum():
    grads = _grads(seed=2)
    theta0 = np.array([0.3, -1.2, 2.0, 0.7, -0.4, 0.05])
    # β₁ = 0：更新只看当前梯度，就是 1802.04434 的 signSGD（算法 1）：θ ← θ − η sign(g)
    # 这里和下面 Signum 的 atol 1e-15：两边是同样的逐元素运算（λ = 0 时 sign + 0·θ 就是 sign），实测差 0
    th = theta0.copy()
    for got, g in zip(_ours(theta0, grads, 0.01, 0.0, 0.99, 0.0), grads):
        th = th - 0.01 * np.sign(g)
        np.testing.assert_allclose(got, th, rtol=0, atol=1e-15)
    # β₁ = β₂ = β：c_t 就是新的动量 m_t，Lion 是同一篇的 Signum（算法 2）：m ← βm + (1 − β)g，θ ← θ − η sign(m)
    th, mm = theta0.copy(), np.zeros(6)
    for got, g in zip(_ours(theta0, grads, 0.01, 0.9, 0.9, 0.0), grads):
        mm = 0.9 * mm + 0.1 * g
        th = th - 0.01 * np.sign(mm)
        np.testing.assert_allclose(got, th, rtol=0, atol=1e-15)
    # β₁ ≠ β₂ 时不是 Signum
    assert max(np.abs(a - b).max() for a, b in zip(_ours(theta0, grads, 0.01, 0.9, 0.99, 0.0), _ours(theta0, grads, 0.01, 0.9, 0.9, 0.0))) > 0.015


def test_the_lion_update_is_the_linf_steepest_direction_of_c_with_the_step_fixed_at_the_learning_rate():
    # Lion 的一步是 c 的 ℓ∞ 最速下降方向；步长固定成 η，不是 ‖c‖₁/h：等于锐度 h = ‖c‖₁/η 时的最速下降
    rng = np.random.default_rng(3)
    for _ in range(5):
        theta, g, m = rng.standard_normal(7), rng.standard_normal(7), rng.standard_normal(7)
        c = 0.9 * m + 0.1 * g
        new, _ = lion_step(theta, g, m, 1e-3)
        # atol 1e-15：new − θ 带着 θ（3 以内）的半个末位 2.2 × 10⁻¹⁶，‖c‖₁ 的两种加法次序只在 10⁻³ 上差几个末位，实测 1.1 × 10⁻¹⁶
        np.testing.assert_allclose(new - theta, steepest_step(c, 'linf', float(np.abs(c).sum()) / 1e-3), rtol=0, atol=1e-15)


def test_steepest_step_in_closed_form_with_the_sharpness_varied():
    g = np.array([0.6, -0.25, 0.0, 2.0])
    # atol 1e-15：ℓ2 那一步先除以 ‖g‖₂ 再乘回来，h = 0.5 时最大的坐标是 4，实测差它的一个末位 8.9 × 10⁻¹⁶（四个数的点积换成顺序、两两、两路、倒序求和，带不带 FMA，都不超过这一个末位）；
    # ℓ∞ 那一步 ‖g‖₁ = 2.85 和右边的 2.85 一样，实测差 0
    for h in (1.0, 2.0, 0.5):
        # ℓ2：u = g/‖g‖₂、gᵀu = ‖g‖₂，一步是 −g/h
        np.testing.assert_allclose(steepest_step(g, 'l2', h), -g / h, rtol=0, atol=1e-15)
        # ℓ∞（2409.20325 v2 命题 2）：−(‖g‖₁/h) sign(g)，sign(0) = 0
        np.testing.assert_allclose(steepest_step(g, 'linf', h), -(2.85 / h) * np.array([1.0, -1.0, 0.0, 1.0]), rtol=0, atol=1e-15)
    # 丢掉对偶范数的话只剩 −sign(g)/h：差 2.85 倍（这里和下面两行的 rel 1e-15 是几个末位，实测相等）
    assert steepest_step(g, 'linf', 1.0)[0] == pytest.approx(-2.85, rel=1e-15, abs=0)
    # ℓ∞ 的方向不再除以 ℓ2 范数：每个坐标的长度都是 ‖g‖₁/h
    assert np.abs(steepest_step(g, 'linf')).tolist() == pytest.approx([2.85, 2.85, 0.0, 2.85], rel=1e-15, abs=0)
    # 零梯度时两种都是 0，不是 NaN；空的梯度
    assert steepest_step(np.zeros(3), 'l2').tolist() == [0.0, 0.0, 0.0]
    assert steepest_step(np.zeros(3), 'linf').tolist() == [0.0, 0.0, 0.0]
    assert steepest_step([], 'l2').shape == (0,)
    assert steepest_step([3.0, 4.0], 'l2', 1.0).tolist() == pytest.approx([-3.0, -4.0], rel=1e-15, abs=0)
    # 「推导」一节：k 个坐标不为 0 时，ℓ∞ 那一步的 ℓ2 长度是 ℓ2 那一步的 √k 到 k 倍（不是 1 到 k 倍）
    def ratio(v):
        return float(np.linalg.norm(steepest_step(v, 'linf')) / np.linalg.norm(steepest_step(v, 'l2')))

    rng = np.random.default_rng(3)
    for k in (1, 2, 5):
        for _ in range(200):
            v = np.concatenate([rng.standard_normal(k), np.zeros(2)])
            # 1e-12：两个范数的舍入，k 不超过 5
            assert math.sqrt(k) - 1e-12 <= ratio(v) <= k + 1e-12
        # 各坐标一样大时正好是 k 倍；一个坐标远大于其余时接近 √k（其余 k − 1 个 10⁻⁹ 让它大出约 (k − 1)·10⁻⁹·√k，所以容差 10⁻⁷）
        assert abs(ratio(np.r_[np.full(k, -0.3), 0.0]) - k) <= 1e-12
        assert abs(ratio(np.r_[1.0, np.full(k - 1, 1e-9)]) - math.sqrt(k)) <= 1e-7


def test_steepest_step_minimises_the_quadratic_model_and_the_dual_norm_is_the_largest_inner_product():
    # 2409.20325 v2 命题 1：argmin_Δ gᵀΔ + (h/2)‖Δ‖² = −(‖g‖†/h) argmax_{‖u‖=1} gᵀu；最小值是 −‖g‖†²/(2h)
    rng = np.random.default_rng(5)
    for d in (2, 3, 6):
        g = rng.standard_normal(d)
        for norm, nrm, dual in (('l2', lambda x: np.linalg.norm(x), np.linalg.norm(g)), ('linf', lambda x: np.abs(x).max(), np.abs(g).sum())):
            for h in (1.0, 3.0):
                q = lambda x: float(g @ x) + h / 2 * nrm(x) ** 2  # noqa: E731
                s = steepest_step(g, norm, h)
                # rel 1e-12：两边的范数和点积求和次序不同，六维以内差几个末位，实测 4.4 × 10⁻¹⁶
                assert q(s) == pytest.approx(-dual**2 / (2 * h), rel=1e-12, abs=0)
                # 固定种子的 3000 个随机的 Δ（各种长度），没有一个比它低（1e-12 留给 q(s) 的舍入；实测最接近的候选也高出 9 × 10⁻⁴）
                for x in rng.standard_normal((3000, d)) * rng.uniform(0, 3, (3000, 1)):
                    assert q(x) >= q(s) - 1e-12
    # 对偶范数：ℓ∞ 单位球的 2^d 个顶点里 gᵀu 最大的就是 ‖g‖₁（d 从 1 到 8），取到它的顶点就是 sign(g)
    for d in range(1, 9):
        g = rng.standard_normal(d)
        best = max(itertools.product((-1.0, 1.0), repeat=d), key=lambda t: float(g @ np.array(t)))
        assert np.array(best).tolist() == np.sign(g).tolist()
        # rel 1e-14：八个数的两种加法次序，实测 2.2 × 10⁻¹⁶
        assert float(g @ np.array(best)) == pytest.approx(float(np.abs(g).sum()), rel=1e-14, abs=0)
        # atol 1e-15：gᵀu 和 np.abs(g).sum() 的加法次序不同，末位可以差一点
        np.testing.assert_allclose(-steepest_step(g, 'linf') / np.abs(g).sum(), np.sign(g), rtol=0, atol=1e-15)


def test_with_weight_decay_lion_ends_inside_the_box_of_2310_05898():
    # 2310.05898：带解耦 weight decay λ 的 Lion 在 ‖θ‖∞ ≤ 1/λ 的约束下最小化 f（定理有条件，见页面的「推导」）。f = ½‖θ − a‖²，a 在框外：
    # |θᵢ| > 1/λ 时 sign + λθᵢ 和 θᵢ 同号，这一步把 |θᵢ| 拉小，最后停在 1/λ 附近（差一步 η(1 + λ|θ|) 以内）
    a = np.array([5.0, -4.0, 0.5])
    lr, wd = 0.01, 0.5
    theta, m = np.zeros(3), np.zeros(3)
    for _ in range(3000):
        theta, m = lion_step(theta, theta - a, m, lr, weight_decay=wd)
    assert np.abs(theta[:2]).max() <= 1 / wd + 2 * lr
    assert np.abs(theta[:2]).min() >= 1 / wd - 2 * lr
    # 框里的那个坐标走到 a 附近（在 a 两边来回，每步 η 再加衰减）
    assert abs(theta[2] - a[2]) <= 0.05
    # 不加衰减时直接走到 a
    theta, m = np.zeros(3), np.zeros(3)
    for _ in range(3000):
        theta, m = lion_step(theta, theta - a, m, lr)
    assert np.abs(theta - a).max() <= 0.05


def test_the_numbers_of_the_calc_answer_from_adamw_to_lion():
    # 计算题：AdamW 的 η = 3 × 10⁻⁴、λ = 0.1 换成 Lion 的 η = 10⁻⁴、λ = 0.3 或 η = 3 × 10⁻⁵、λ = 1，每步的衰减 ηλ 都是 3 × 10⁻⁵，时间尺度 33333 步
    # 这里和 §5 那三个例子的 rel 1e-15：一次乘法或除法的舍入，实测最多 2.2 × 10⁻¹⁶
    for lr, wd in ((3e-4, 0.1), (1e-4, 0.3), (3e-5, 1.0)):
        assert lr * wd == pytest.approx(3e-5, rel=1e-15, abs=0) and int(1 / (lr * wd)) == 33333
    for lr, wd in ((1e-4, 0.3), (3e-5, 1.0)):
        # 梯度和动量都是 0 时 sign 取 0，Lion 的一步只剩衰减，权重乘上 1 − 3 × 10⁻⁵（atol 1e-15：乘法的末位）
        theta, _ = lion_step(np.array([2.0, -0.5]), np.zeros(2), np.zeros(2), lr, weight_decay=wd)
        np.testing.assert_allclose(theta, (1 - 3e-5) * np.array([2.0, -0.5]), rtol=0, atol=1e-15)
    # §5 的三个例子：两边的 ηλ 相等，AdamW（7.5B 是 Adafactor）的学习率都是 Lion 的 10 倍
    for (l1, w1), (l2, w2) in (((1e-4, 10.0), (1e-3, 1.0)), ((3e-5, 0.1), (3e-4, 0.01)), ((1e-4, 0.01), (1e-3, 0.001))):
        assert l1 * w1 == pytest.approx(l2 * w2, rel=1e-15, abs=0) and l2 / l1 == pytest.approx(10.0, rel=1e-15, abs=0)
    # 框：梯度一直是 −1 时权重往外走，停在 1/λ，λ = 0.3 时 3.33，λ = 1 时 1；在 1/λ 上衰减 ηλ·(1/λ) 正好抵掉符号的一步 η
    for wd, box in ((0.3, 3.33), (1.0, 1.0)):
        theta, m = np.zeros(1), np.zeros(1)
        for _ in range(10000):
            theta, m = lion_step(theta, np.array([-1.0]), m, 1e-2, weight_decay=wd)
        # 1e-9：离不动点还差 (1/λ)(1 − ηλ)^10000，λ = 0.3 时约 3 × 10⁻¹³
        assert abs(theta[0] - 1 / wd) <= 1e-9 and round(1 / wd, 2) == box
        fixed, _ = lion_step(np.array([1 / wd]), np.array([-1.0]), np.array([-1.0]), 1e-4, weight_decay=wd)
        # 1e-15：λ·(1/λ) 舍入后离 1 最多一个末位，再乘 η = 10⁻⁴ 就远小于 3.33 的末位，实测不动
        assert abs(fixed[0] - 1 / wd) <= 1e-15
    # 一行 n = 4096 个数、c 没有 0 时一步的 ℓ2 范数是 η√n = 64η：η = 10⁻⁴ 时 6.4 × 10⁻³，3 × 10⁻⁵ 时 1.92 × 10⁻³
    g = np.random.default_rng(11).standard_normal(4096)
    assert np.count_nonzero(g) == 4096
    for lr, want in ((1e-4, 6.4e-3), (3e-5, 1.92e-3)):
        theta, _ = lion_step(np.zeros(4096), g, np.zeros(4096), lr)
        # 1e-14：4096 个平方相加的次序随 BLAS 变，最坏的相对误差约 4096 × 2⁻⁵³，开方后在 6.4 × 10⁻³ 上约 1.5 × 10⁻¹⁵
        assert abs(float(np.linalg.norm(theta)) - want) <= 1e-14


def test_the_guards_on_both_sides_with_typescript_number_printing():
    ok = dict(theta=np.zeros(1), g=[1.0], m=np.zeros(1))
    assert lion_step(lr=np.float64(0.1), beta1=0.0, beta2=0.0, weight_decay=0.0, **ok)[0].shape == (1,)
    assert lion_step(np.zeros(0), [], np.zeros(0), 0.1)[0].shape == (0,)
    for bad, s in ((0, '0'), (-1e-3, '-0.001'), (math.inf, 'Infinity'), (math.nan, 'NaN'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the learning rate must be a positive finite number, got {s}$'):
            lion_step(lr=bad, **ok)
    for b1, b2, s in ((1, 0.99, '1 and 0.99'), (-0.1, 0.99, '-0.1 and 0.99'), (0.9, 1.0, '0.9 and 1'), (0.9, -0.1, '0.9 and -0.1'), (0.9, math.nan, '0.9 and NaN'), (True, 0.99, 'True and 0.99'), (False, 0.99, 'False and 0.99'), (0.9, False, '0.9 and False')):
        with pytest.raises(ValueError, match=f'^beta1 and beta2 must be in \\[0, 1\\), got {s}$'):
            lion_step(lr=0.1, beta1=b1, beta2=b2, **ok)
    for bad, s in ((-1e-8, '-1e-8'), (math.inf, 'Infinity'), (math.nan, 'NaN'), (False, 'False')):
        with pytest.raises(ValueError, match=f'^the weight decay must be a non-negative finite number, got {s}$'):
            lion_step(lr=0.1, weight_decay=bad, **ok)
    assert steepest_step([1.0], 'linf', np.float64(2.0)).tolist() == [-0.5]
    for bad in ('l1', 'L2', 2, None):
        with pytest.raises(ValueError, match=f"^the norm must be 'l2' or 'linf', got {bad!r}$"):
            steepest_step([1.0], bad)
    for bad, s in ((0, '0'), (-1, '-1'), (math.inf, 'Infinity'), (math.nan, 'NaN'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the sharpness must be a positive finite number, got {s}$'):
            steepest_step([1.0], 'l2', bad)
    # 和 JavaScript 的 String 一样：10⁻⁶ 还写成小数，10⁻⁷ 起写成指数，指数不补 0
    assert _js(1e-8) == '1e-8' and _js(1e-7) == '1e-7' and _js(1e-6) == '0.000001' and _js(2.0) == '2' and _js(-0.001) == '-0.001'


def test_the_figure_twins_guards_match_src_lib_steepest_ts():
    # TS 的 stGrad、stArgmax、stStep 报同样的话；开关接受 1.0（TS 的 number），不接受 True
    # 这个测试里 rel 1e-15 的几处：cos 45° 和 ℓ∞ 曲线最高的 √2 经过 libm 的 cos、sin（各一个末位的余地），‖(3, −4)‖₂ = 5 是 hypot 和两次乘加，实测最多 1.1 × 10⁻¹⁶；
    # 夹角的 rel 1e-12 给 libm 的 acos、atan2，实测 2.2 × 10⁻¹⁶；ℓ2 曲线的 1e-15 是 g₀(g₀/n) + g₁(g₁/n) 的五次舍入（最坏约 6.7 × 10⁻¹⁶），实测 2.2 × 10⁻¹⁶
    assert figure_grad(0) == (1.0, 0.0) and figure_grad(90) == (0.0, 1.0) and figure_grad(np.int64(45))[0] == pytest.approx(math.sqrt(0.5), rel=1e-15, abs=0)
    assert math.cos(math.pi / 2) > 0  # 不归零的话 sign 会给 1
    for bad, s in ((-1, '-1'), (91, '91'), (math.nan, 'NaN'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the angle must be in \\[0, 90\\] degrees, got {s}$'):
            figure_grad(bad)
    assert figure_argmax((0.0, 2.0), 1.0) == (0.0, 1.0) and figure_argmax((-0.0, 2.0), 1)[0] == 0.0
    assert math.copysign(1, figure_argmax((-0.0, 2.0), 1)[0]) == 1.0
    assert figure_argmax((3.0, 4.0), 0) == (0.6, 0.8) and figure_argmax((0.0, 0.0), 0) == (0.0, 0.0)
    for bad, s in ((2, '2'), (-1, '-1'), (0.5, '0.5'), (math.nan, 'NaN'), (True, 'True')):
        with pytest.raises(ValueError, match=f'^the norm switch is 0 or 1, got {s}$'):
            figure_argmax((1.0, 1.0), bad)
    for bad, s in (((1.0,), '1 numbers'), ((1.0, 2.0, 3.0), '3 numbers'), ((), '0 numbers'), ((1.0, math.nan), '1, NaN'), ((math.inf, 0.0), 'Infinity, 0')):
        with pytest.raises(ValueError, match=f'^a gradient of two finite numbers, got {s}$'):
            figure_argmax(bad, 0)
    assert figure_dual((3.0, -4.0), 1) == 7.0 and figure_dual((3.0, -4.0), 0) == pytest.approx(5.0, rel=1e-15, abs=0)
    assert figure_angle((3.0, 1.0), 1) == pytest.approx(math.degrees(math.atan2(1, 1) - math.atan2(1, 3)), rel=1e-12, abs=0)
    # (0.1, 0.1) 在 ℓ2 下 cos 算出来是 1 + 2.2 × 10⁻¹⁶（只有除法和 math.hypot，不经过 libm），不截到 1 的话 math.acos 报错
    assert figure_angle((0.1, 0.1), 0) == 0.0
    c2, ci = figure_curve(0), figure_curve(1)
    assert len(c2) == len(ci) == 91 and max(ci) == pytest.approx(math.sqrt(2), rel=1e-15, abs=0) and ci[45] == max(ci)
    assert all(abs(x - 1) < 1e-15 for x in c2)


def test_the_figure_readouts_equal_src_lib_steepest_ts_at_every_angle_and_both_norms():
    assert ANGLES == (0, 15, 30, 45, 60, 75, 90) and NORMS == ('ℓ2', 'ℓ∞') and H == 1
    line = lambda r: f"{r['u']}/{r['ulen']}/{r['angle']}/{r['dual']}/{r['step']}"  # noqa: E731
    assert ' '.join(line(figure_readouts(d, 0)) for d in ANGLES) == L2
    assert ' '.join(line(figure_readouts(d, 1)) for d in ANGLES) == LINF
    assert figure_readouts(30, 1)['norm'] == 'ℓ∞' and figure_readouts(30, 0)['norm'] == 'ℓ2'
    # 开关写成 1.0 也行（TS 的 number 没有整数和小数之分）
    assert figure_readouts(30, 1.0) == figure_readouts(30, 1)


def test_no_readout_sits_near_a_rounding_midpoint():
    # Python 的格式化按四舍六入五成双，TypeScript 的 toFixed 不是：读数离 x.xx5 都远就没有差别（最近的是 ℓ∞ 在 15° 和 75° 的 ‖g‖₁ = 1.22474，离 1.225 差 2.6 × 10⁻⁴）
    for norm in (0, 1):
        for d in ANGLES:
            g = figure_grad(d)
            u = figure_argmax(g, norm)
            s = steepest_step(g, ('l2', 'linf')[norm], H)
            for x in (*u, math.hypot(*u), figure_dual(g, norm), math.hypot(*s)):
                assert abs((x * 100) % 1 - 0.5) > 0.02
            assert abs(figure_angle(g, norm) % 1 - 0.5) > 0.4
