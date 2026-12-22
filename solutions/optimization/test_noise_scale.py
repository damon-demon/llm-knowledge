"""noise_scale.py 的测试：两种 batch 的估计在精确的期望上正好解出 |G|² 和 tr Σ，在一个三个样本的总体上逐个枚举所有 batch 时期望正好无偏，
固定种子的模拟（已知 G、Σ 的高斯梯度，线性回归上 8 张卡的数据并行）里均值落在标准误差以内，平均以后的比值接近 B_simple，高斯梯度上指数移动平均的比值也收敛到 B_simple；
二次的逐样本 loss 上枚举出的期望 loss 就是式 (2.5)，最优步长是式 (2.6)，H ∝ I 时 B_noise 就是 B_simple；步数–样本数的权衡、两条规则、β₂ 的半衰期；
守卫的两侧；图的孪生和 src/lib/noise-scale.ts、tests/unit/noise-scale.test.tsx 的读数逐个对上，守卫和错误信息一样；计算题里的数。"""
import itertools
import math
import os
import re
from decimal import Decimal

import numpy as np
import pytest

from noise_scale import (
    FIG_BATCHES,
    FIG_NOISES,
    FIG_REF,
    _js,
    b_noise,
    b_simple,
    beta2_for_batch,
    ema_noise_scale,
    figure_cross,
    figure_fmt,
    figure_lin,
    figure_readouts,
    figure_samples,
    figure_sqrt,
    figure_steps,
    noise_scale_two_batches,
    scale_lr,
    sgd_progress,
    steps_examples,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 三个样本的总体（每个是一个二维的逐样本梯度），按有放回的抽样组 batch：G 是均值，Σ 是除以 3 的总体协方差
POP = np.array([[3.0, 1.0], [1.0, -2.0], [-1.0, 4.0]])
G = POP.mean(axis=0)
SIGMA = (POP - G).T @ (POP - G) / len(POP)


def _expected_norm2(b):
    """有放回地抽 b 个样本时平均梯度的范数平方的期望：|G|² + tr Σ / b（附录 A.1 的式 (A.1)）"""
    return float(G @ G) + float(np.trace(SIGMA)) / b


def test_the_population_has_the_g_and_sigma_the_tests_use():
    # G = (1, 1)，|G|² = 2；三个样本离 G 的距离平方是 4、9、13，Σ 的迹是 26/3，B_simple = 13/3
    assert G.tolist() == [1.0, 1.0]
    assert float(np.trace(SIGMA)) == pytest.approx(26 / 3, rel=0, abs=1e-15)
    assert np.trace(SIGMA) / (G @ G) == pytest.approx(13 / 3, rel=0, abs=1e-15)


@pytest.mark.parametrize('b_small,b_big', [(1, 2), (1, 8), (4, 32), (16, 512), (3, 5)])
def test_exact_expectations_give_back_g2_and_trace_exactly(b_small, b_big):
    # 把两个范数平方的期望当成「测到的」值（长度 1 的向量，平方以后差 1 ulp）：式 (A.2) 正好解出 |G|² = 2 和 tr Σ = 26/3
    g2, tr = noise_scale_two_batches([math.sqrt(_expected_norm2(b_small))], [math.sqrt(_expected_norm2(b_big))], b_small, b_big)
    # 舍入只有开方再平方和几次加减：容差 10⁻¹²，实测最多差 1.2 × 10⁻¹⁴（tr Σ 的分母 1/b_small − 1/b_big 放大了舍入）
    np.testing.assert_allclose(g2, 2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(tr, 26 / 3, rtol=0, atol=1e-12)


@pytest.mark.parametrize('b_small,k', [(1, 2), (1, 3), (2, 2)])
def test_unbiased_by_enumerating_every_batch(b_small, k):
    # 数据并行：k 张卡各抽 b_small 个，大的 batch 是全部 k·b_small 个的平均，小的是第一张卡的；枚举全部 3^(k·b_small) 种抽法，每种的概率一样
    b_big = k * b_small
    g2s, trs = [], []
    for idx in itertools.product(range(len(POP)), repeat=b_big):
        batch = POP[list(idx)]
        g2, tr = noise_scale_two_batches(batch[:b_small].mean(axis=0), batch.mean(axis=0), b_small, b_big)
        g2s.append(g2)
        trs.append(tr)
    # 期望正好是 |G|² = 2 和 tr Σ = 26/3：最多 81 个数的平均，容差 10⁻¹²，实测差 0
    np.testing.assert_allclose(np.mean(g2s), 2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.mean(trs), 26 / 3, rtol=0, atol=1e-12)
    # 单次的 |G|² 估计可以是负的（最小是 −15），单次的比值没有意义；先各自平均、再取比值才是 B_simple = 13/3
    assert min(g2s) < -8
    assert np.mean(trs) / np.mean(g2s) == pytest.approx(13 / 3, rel=0, abs=1e-12)


def test_unbiased_in_a_seeded_gaussian_simulation_and_the_ema_ratio():
    # 已知 G、Σ 的高斯逐样本梯度：d = 50，G 的每一维是 0.1（|G|² = 0.5），Σ 是对角的、迹是 50（B_simple = 100）
    rng = np.random.default_rng(0)
    d, b_small, k, n = 50, 8, 8, 20000
    g = np.full(d, 0.1)
    sd = np.sqrt(np.linspace(0.5, 1.5, d))
    assert float(g @ g) == pytest.approx(0.5, rel=0, abs=1e-15)
    assert float(np.sum(sd**2)) == pytest.approx(50, rel=0, abs=1e-12)
    g2s, trs = np.empty(n), np.empty(n)
    for i in range(n):
        x = g + sd * rng.standard_normal((k * b_small, d))
        g2s[i], trs[i] = noise_scale_two_batches(x[:b_small].mean(axis=0), x.mean(axis=0), b_small, k * b_small)
    # 无偏：两万次的平均离真值不到 4 个标准误差（标准误差按这两万次的标准差算，|G|² 是 0.0022、tr Σ 是 0.089），实测差 0.0025 和 0.12
    se_g, se_t = g2s.std() / math.sqrt(n), trs.std() / math.sqrt(n)
    assert 0.0018 < se_g < 0.0026 and 0.075 < se_t < 0.1
    np.testing.assert_allclose(g2s.mean(), 0.5, rtol=0, atol=4 * 0.0022)
    np.testing.assert_allclose(trs.mean(), 50, rtol=0, atol=4 * 0.089)
    # 单次的 |G|² 估计有约 5% 是负的：噪声尺度 100 比小的 batch（8）大得多，一对 batch 测不准
    assert 0.03 < np.mean(g2s < 0) < 0.07
    # 两个指数移动平均（β = 0.999）的比值收敛到 100：最后一步容差 10，实测是 101.4；两万次平均的比值是 99.3；单次的比值不能直接平均
    r = ema_noise_scale(g2s, trs, 0.999)
    np.testing.assert_allclose(r[-1], 100, rtol=0, atol=10)
    # 页面上印的固定种子的数：101.4 和约 5%（两个 numpy 版本上一样）
    assert round(float(r[-1]), 1) == 101.4 and round(float(np.mean(g2s < 0)), 2) == 0.05
    np.testing.assert_allclose(np.mean(trs) / np.mean(g2s), 100, rtol=0, atol=10)


def test_a_linear_regression_on_eight_devices():
    # 逐样本的 loss 是 (xᵀθ − y)²/2，梯度是 (xᵀθ − y)x；数据集是固定种子的 4096 个样本，在固定的 θ 上 G、Σ 按这个总体精确算出
    rng = np.random.default_rng(1)
    N, d = 4096, 20
    X = rng.standard_normal((N, d))
    y = X @ rng.standard_normal(d) + 0.5 * rng.standard_normal(N)
    theta = np.zeros(d)
    per = (X @ theta - y)[:, None] * X
    g = per.mean(axis=0)
    tr = float(np.sum((per - g) ** 2)) / N
    truth = tr / float(g @ g)
    # 八张卡各 16 个样本（有放回），小的 batch 是一张卡上的 16 个，大的是 128 个；三千步
    n, b_small, k = 3000, 16, 8
    g2s, trs = np.empty(n), np.empty(n)
    for i in range(n):
        idx = rng.integers(0, N, size=b_small * k)
        local = per[idx].reshape(k, b_small, d).mean(axis=1)
        g2s[i], trs[i] = noise_scale_two_batches(local[0], local.mean(axis=0), b_small, b_small * k)
    # 这个 θ 上 |G|² 约 28.1、tr Σ 约 589，B_simple 约 20.9
    assert 28 < float(g @ g) < 28.3 and 588 < tr < 589 and 20.8 < truth < 21
    # 平均离真值不到 4 个标准误差（|G|² 的标准误差是 0.16、tr Σ 是 12.0），实测差 0.12 和 19.3；
    # 比值的标准误差按两者的相对误差合起来约 0.44（两个估计算自同一对 batch，相关系数约 −0.45，算上它是 0.49），容差 1.76 约是 3.6 个标准误差，实测是 21.51、差 0.59
    np.testing.assert_allclose(g2s.mean(), float(g @ g), rtol=0, atol=4 * 0.16)
    np.testing.assert_allclose(trs.mean(), tr, rtol=0, atol=4 * 12.0)
    np.testing.assert_allclose(trs.mean() / g2s.mean(), truth, rtol=0, atol=4 * 0.44)
    # 页面上印的数：两个估计各自平均以后的比值 21.51，按整个数据集算是 20.92（两个指数移动平均的比值最后是 21.35，不是页面上的那个数）
    assert round(trs.mean() / g2s.mean(), 2) == 21.51 and round(truth, 2) == 20.92
    # 逐样本的梯度在手时 b_simple 直接算（除以 n − 1），在整个数据集上和总体的值只差 N/(N − 1)；10⁻¹²，实测差 3.6 × 10⁻¹⁵
    np.testing.assert_allclose(b_simple(per), truth * N / (N - 1), rtol=0, atol=1e-12)


def test_b_simple_against_numpy_cov_and_bessel():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((37, 6)) + np.arange(6)
    m = X.mean(axis=0)
    # 和 np.cov 的迹（ddof = 1）除以均值的范数平方一样；10⁻¹²，实测差 0
    np.testing.assert_allclose(b_simple(X), np.trace(np.cov(X.T, ddof=1)) / (m @ m), rtol=0, atol=1e-12)
    # 三个样本的样本协方差除以 n − 1 = 2：B_simple 是总体的 13/3 的 3/2 倍；几个小整数的和与积，10⁻¹⁴ 够，实测差 0
    np.testing.assert_allclose(b_simple(POP), 13 / 3 * 3 / 2, rtol=0, atol=1e-14)
    # 附录 A.1 的脚注 11：b_small = 1、b_big = n 时 tr Σ 的估计是 (|x_i|² − |x̄|²)/(1 − 1/n)，对 i 平均就是除以 n − 1 的样本方差（Bessel 修正）
    trs = [noise_scale_two_batches(POP[i], G, 1, 3)[1] for i in range(len(POP))]
    # 除以 1 − 1/3 有舍入：10⁻¹³ 够，实测最多差 3.6 × 10⁻¹⁵；平均和 np.cov 的迹差 1.8 × 10⁻¹⁵，迹本身和 13 差 0
    np.testing.assert_allclose(trs, [12, 4.5, 22.5], rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.mean(trs), np.trace(np.cov(POP.T, ddof=1)), rtol=0, atol=1e-13)
    assert np.trace(np.cov(POP.T, ddof=1)) == pytest.approx(13, rel=0, abs=1e-13)


def _quadratic_expected_loss(H, A, theta, eps, b):
    """逐样本的 loss 是 θᵀHθ/2 − a_xᵀθ（H 对每个样本都一样，a_x 是 A 的一行）：枚举全部有放回的 b 个样本，返回 E[L(θ − ε G_est)]"""
    L = lambda t: 0.5 * t @ H @ t - A.mean(axis=0) @ t
    tot = 0.0
    for idx in itertools.product(range(len(A)), repeat=b):
        g_est = H @ theta - A[list(idx)].mean(axis=0)
        tot += L(theta - eps * g_est)
    return tot / len(A) ** b, L(theta)


def test_equations_2_5_and_2_6_on_an_exact_quadratic():
    H = np.array([[2.0, 0.5], [0.5, 1.0]])
    A = np.array([[1.0, 0.0], [0.0, 2.0], [-1.0, 1.0]])
    theta = np.array([1.0, -1.0])
    g = H @ theta - A.mean(axis=0)
    Sig = (A - A.mean(axis=0)).T @ (A - A.mean(axis=0)) / len(A)
    for b in (1, 2, 3):
        # 枚举的期望 loss 就是式 (2.5)：L − ε|G|² + ε²(GᵀHG + tr(HΣ)/B)/2；最多 27 项，10⁻¹²，实测最多差 3.9 × 10⁻¹⁶（下降之比差 8.9 × 10⁻¹⁶）
        for eps in (0.05, 0.2, 0.7):
            got, L0 = _quadratic_expected_loss(H, A, theta, eps, b)
            want = L0 - eps * (g @ g) + 0.5 * eps**2 * (g @ H @ g + np.trace(H @ Sig) / b)
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
        # 最优步长是 ε_max/(1 + B_noise/B)（式 (2.6)），取它的 c 倍时下降是最优的 c(2 − c)：c = 2 时不降，c = 3 时升
        e_max = (g @ g) / (g @ H @ g)
        bn = b_noise(g, Sig, H)
        e_opt = e_max / (1 + bn / b)
        best = L0 - _quadratic_expected_loss(H, A, theta, e_opt, b)[0]
        np.testing.assert_allclose(best, 0.5 * (g @ g) ** 2 / (g @ H @ g) / (1 + bn / b), rtol=0, atol=1e-12)
        for c in (0.5, 0.8, 1.6, 2.0, 3.0):
            drop = L0 - _quadratic_expected_loss(H, A, theta, c * e_opt, b)[0]
            np.testing.assert_allclose(drop / best, sgd_progress(c), rtol=0, atol=1e-12)
        for de in (-1e-3, 1e-3):
            assert _quadratic_expected_loss(H, A, theta, e_opt + de, b)[0] > _quadratic_expected_loss(H, A, theta, e_opt, b)[0]
    assert [sgd_progress(c) for c in (0, 0.5, 1, 1.6, 2, 3)] == [0, 0.75, 1, pytest.approx(0.64, abs=1e-15), 0, -3]


def test_b_noise_reduces_to_b_simple_when_h_is_a_multiple_of_the_identity():
    rng = np.random.default_rng(3)
    g = rng.standard_normal(5)
    M = rng.standard_normal((5, 5))
    Sig = M @ M.T
    bs = np.trace(Sig) / (g @ g)
    for c in (0.1, 1.0, 7.0):
        np.testing.assert_allclose(b_noise(g, Sig, c * np.eye(5)), bs, rtol=0, atol=1e-12)
    # H 不是单位阵的倍数时两者不同：这里的 H 给的 B_noise 是 3.42，B_simple 是 2.40
    H = np.diag([10.0, 1.0, 1.0, 1.0, 0.1])
    assert round(b_noise(g, Sig, H), 2) == 3.42 and round(bs, 2) == 2.40
    for bad in (np.zeros(5), np.ones(4)):
        with pytest.raises(ValueError, match=r'^needs a non-zero G, a square Σ and H of the same size, and GᵀHG > 0$'):
            b_noise(bad, Sig, np.eye(5))
    with pytest.raises(ValueError, match=r'^needs a non-zero G, a square Σ and H of the same size, and GᵀHG > 0$'):
        b_noise(g, np.eye(4), np.eye(5))
    with pytest.raises(ValueError, match=r'^needs a non-zero G, a square Σ and H of the same size, and GᵀHG > 0$'):
        b_noise(g, Sig, -np.eye(5))


def test_steps_and_examples_from_equation_2_11():
    for bn in (256, 1024, 1e6, 3.5):
        for b in (1, 64, 1000, 1e6, 4e6, 0.5):
            s, e = steps_examples(b, bn)
            assert s == 1 + bn / b and e == 1 + b / bn
            # 1 + 10⁻⁶ 左右再减 1 丢掉六七位：容差 10⁻⁹，实测最多差 1.4 × 10⁻¹⁰
            assert (s - 1) * (e - 1) == pytest.approx(1, rel=0, abs=1e-9)
            # E = B·S，E_min = B_noise·S_min，所以 B_crit = E_min/S_min 就是噪声尺度
            assert e == pytest.approx(b / bn * s, rel=0, abs=1e-9)
        # B = 临界 batch 时两个都是 2（论文 §2.3：两倍的数据、两倍的步数）
        assert steps_examples(bn, bn) == (2, 2)
    # 计算题：噪声尺度 10⁶ token，S_min = 10⁴ 步，E_min = 10¹⁰ token
    rows = [steps_examples(b, 1e6) for b in (2.5e5, 1e6, 4e6)]
    assert rows == [(5, 1.25), (2, 2), (1.25, 5)]
    assert [s * 1e4 for s, _ in rows] == [5e4, 2e4, 1.25e4]
    assert [e * 1e10 for _, e in rows] == [1.25e10, 2e10, 5e10]


def test_the_two_rules_and_the_calc_answer():
    # 1706.02677：参考学习率 0.1·B/256，B = 8192 时是 3.2；平方根规则是 0.1·√32；一次乘除，10⁻¹⁵ 留几个 ulp，实测两个都差 0
    assert scale_lr(0.1, 256, 8192, 'linear') == pytest.approx(3.2, rel=0, abs=1e-15)
    assert scale_lr(0.1, 256, 8192, 'sqrt') == pytest.approx(0.1 * math.sqrt(32), rel=0, abs=1e-15)
    assert scale_lr(1, 1, 1024, 'sqrt') == 32
    assert scale_lr(1, 1, 1024, 'linear') == 1024
    assert scale_lr(3e-4, 512, 64, 'linear') == pytest.approx(3.75e-5, rel=0, abs=1e-18)
    # 计算题：从 B = 2.5 × 10⁵ 的最优步长出发，SGD 的最优步长占 ε_max 的 0.2、0.5、0.8
    opt = [1 / steps_examples(b, 1e6)[0] for b in (2.5e5, 1e6, 4e6)]
    assert opt == [0.2, 0.5, 0.8]
    lin = [scale_lr(opt[0], 2.5e5, b, 'linear') / o for b, o in zip((1e6, 4e6), opt[1:])]
    sq = [scale_lr(opt[0], 2.5e5, b, 'sqrt') / o for b, o in zip((1e6, 4e6), opt[1:])]
    assert lin == [pytest.approx(1.6, abs=1e-15), pytest.approx(4, abs=1e-15)]
    assert sq == [pytest.approx(0.8, abs=1e-15), pytest.approx(1, abs=1e-15)]
    assert [round(sgd_progress(c), 12) for c in lin + sq] == [0.64, -8, 0.96, 1]


def test_beta2_keeps_the_half_life_in_examples():
    # 2507.07101 v4：GPT-3 的 B = 512、β₂ = 0.95，到 B = 1 是 0.9999，到 64 是 0.99361
    assert round(beta2_for_batch(0.95, 512, 1), 5) == 0.9999
    assert round(beta2_for_batch(0.95, 512, 64), 5) == 0.99361
    assert beta2_for_batch(0.95, 512, 512) == 0.95
    # 半衰期按样本数算：B·ln(1/2)/ln β₂ 不变
    for b_new in (1, 64, 4096):
        t_old = 512 * math.log(0.5) / math.log(0.95)
        t_new = b_new * math.log(0.5) / math.log(beta2_for_batch(0.95, 512, b_new))
        # 半衰期约 6919 个样本（B = 512 时约 13.5 步），log 和除法各舍入几次：10⁻⁸（相对约 1.4 × 10⁻¹²）够，实测最多差 1.1 × 10⁻⁹（B = 1）
        assert t_new == pytest.approx(t_old, rel=0, abs=1e-8)
    # 2205.10287 的 1 − κ(1 − β₂) 和它一阶相同：κ = 1/8 时 0.99375 对 0.99361；κ ≥ 20 时 1 − κ(1 − 0.95) 不再是正的，β₂^κ 一直在 (0, 1) 里
    assert 1 - (1 - 0.95) / 8 == 0.99375
    assert 1 - 20 * (1 - 0.95) < 1e-15
    assert 0 < beta2_for_batch(0.95, 512, 512 * 20) < 1


def test_ema_noise_scale_is_the_ratio_of_two_averages():
    g2s = np.array([2.0, -1.0, 3.0, 0.5])
    trs = np.array([10.0, 30.0, 5.0, 20.0])
    r = ema_noise_scale(g2s, trs, 0.5)
    # 手算：|G|² 的平均 1、0、1.5、1，tr Σ 的平均 5、17.5、11.25、15.625；第二步 |G|² 的平均是 0，比值记成 ∞
    assert r[0] == 5 and r[1] == math.inf and r[2] == 7.5 and r[3] == 15.625
    # |G|² 的平均是负的时也记成 ∞（不是负的比值）：β = 0.5 时第一步的平均是 −0.5，第二步 1.75、tr Σ 的是 3.75
    assert ema_noise_scale([-1.0, 4.0], [5.0, 5.0], 0.5).tolist() == [math.inf, 3.75 / 1.75]
    # 偏差修正在比值里约掉：除以 1 − βᵗ 以后比值不变；β = 0 时就是每一步自己的比值
    assert ema_noise_scale([4.0], [8.0], 0.9)[0] == pytest.approx(2, rel=0, abs=1e-15)
    assert ema_noise_scale(g2s[[0, 2, 3]], trs[[0, 2, 3]], 0).tolist() == [5, 5 / 3, 40]
    assert ema_noise_scale(np.full(50, 0.25), np.full(50, 4.0), 0.99).tolist() == pytest.approx([16] * 50, rel=0, abs=1e-12)


def test_guards_on_both_sides():
    for bad in (0, -1, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the batch size must be a positive finite number, got {re.escape(_js(bad))}$'):
            steps_examples(bad, 1024)
        with pytest.raises(ValueError, match=rf'^the noise scale must be a positive finite number, got {re.escape(_js(bad))}$'):
            steps_examples(1024, bad)
        with pytest.raises(ValueError, match=rf'^the learning rate must be a positive finite number, got {re.escape(_js(bad))}$'):
            scale_lr(bad, 1, 2, 'linear')
        with pytest.raises(ValueError, match=rf'^the old batch size must be a positive finite number, got {re.escape(_js(bad))}$'):
            scale_lr(0.1, bad, 2, 'sqrt')
        with pytest.raises(ValueError, match=rf'^the new batch size must be a positive finite number, got {re.escape(_js(bad))}$'):
            beta2_for_batch(0.95, 2, bad)
        with pytest.raises(ValueError, match=rf'^the new batch size must be a positive finite number, got {re.escape(_js(bad))}$'):
            scale_lr(0.1, 1, bad, 'linear')
        with pytest.raises(ValueError, match=rf'^the old batch size must be a positive finite number, got {re.escape(_js(bad))}$'):
            beta2_for_batch(0.95, bad, 2)
    for bad in (0, 1, -0.1, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^beta2 must be in \(0, 1\), got {re.escape(_js(bad))}$'):
            beta2_for_batch(bad, 1, 2)
    with pytest.raises(ValueError, match=r"^the rule is 'linear' or 'sqrt', got 'square-root'$"):
        scale_lr(0.1, 1, 2, 'square-root')
    for bs, bb in ((2, 2), (0, 4), (4, 2), (1.5, 4), (1, float('inf')), (float('nan'), 4), (True, 4), (1, np.True_)):
        with pytest.raises(ValueError, match=rf'^needs integer batch sizes 1 ≤ b_small < b_big, got b_small = {re.escape(_js(bs))}, b_big = {re.escape(_js(bb))}$'):
            noise_scale_two_batches([1.0], [1.0], bs, bb)
    for gs, gb in (([1.0], [1.0, 2.0]), ([], []), ([np.nan], [1.0]), ([1.0], [np.inf])):
        with pytest.raises(ValueError, match=r'^the two gradients must be non-empty arrays of finite numbers with the same shape$'):
            noise_scale_two_batches(gs, gb, 1, 2)
    for X in ([[1.0, 2.0]], [1.0, 2.0], np.zeros((3, 0)), [[1.0], [np.nan]]):
        with pytest.raises(ValueError, match=r'^per_example_grads must be a 2-D array of finite numbers with at least two rows$'):
            b_simple(X)
    with pytest.raises(ValueError, match=r'^the mean gradient is zero, so B_simple is infinite$'):
        b_simple([[1.0, -2.0], [-1.0, 2.0]])
    for bad in (1, -0.01, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^beta must be in \[0, 1\), got {re.escape(_js(bad))}$'):
            ema_noise_scale([1.0], [1.0], bad)
    for a, b in (([1.0], [1.0, 2.0]), ([], []), ([[1.0]], [[1.0]]), ([np.nan], [1.0])):
        with pytest.raises(ValueError, match=r'^g2s and trs must be non-empty 1-D arrays of finite numbers with the same length$'):
            ema_noise_scale(a, b, 0.5)
    for bad in (-0.1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=rf'^c must be a non-negative finite number, got {re.escape(_js(bad))}$'):
            sgd_progress(bad)
    # 边上能过：b_small = 1，β = 0，c = 0，β₂ 很接近 0 或 1
    assert noise_scale_two_batches([1.0], [1.0], 1, 2) == (1.0, 0.0)
    assert sgd_progress(0) == 0
    assert 0 < beta2_for_batch(1e-9, 1, 2) < beta2_for_batch(0.999999, 1, 2) < 1


def test_the_inputs_are_not_changed():
    gs, gb = np.array([1.0, 2.0]), np.array([0.5, 1.0])
    X = POP.copy()
    noise_scale_two_batches(gs, gb, 1, 4)
    b_simple(X)
    assert gs.tolist() == [1.0, 2.0] and gb.tolist() == [0.5, 1.0] and np.array_equal(X, POP)


# tests/unit/noise-scale.test.tsx 的 TABLE：每一档噪声尺度一行，九档 batch 的步数/样本数/线性规则/平方根规则
TABLE = [
    '5/1.25/1.00/1.00 3/1.5/1.20/0.849 2/2/1.60/0.800 1.5/3/2.40/0.849 1.25/5/4.00/1.00 1.125/9/7.20/1.27 1.0625/17/13.6/1.70 1.03125/33/26.4/2.33 1.015625/65/52.0/3.25',
    '17/1.0625/1.00/1.00 9/1.125/1.06/0.749 5/1.25/1.18/0.588 3/1.5/1.41/0.499 2/2/1.88/0.471 1.5/3/2.82/0.499 1.25/5/4.71/0.588 1.125/9/8.47/0.749 1.0625/17/16.0/1.00',
    '65/1.015625/1.00/1.00 33/1.03125/1.02/0.718 17/1.0625/1.05/0.523 9/1.125/1.11/0.392 5/1.25/1.23/0.308 3/1.5/1.48/0.261 2/2/1.97/0.246 1.5/3/2.95/0.261 1.25/5/4.92/0.308',
]


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        return f.read()


def test_figure_settings_and_table_match_the_typescript():
    ts = _read('src/lib/noise-scale.ts')
    nums = lambda name: [int(x) for x in re.search(rf'export const {name}: readonly number\[\] = \[([^\]]*)\]', ts).group(1).split(',')]
    assert tuple(nums('BN_BATCHES')) == FIG_BATCHES
    assert tuple(nums('BN_NOISES')) == FIG_NOISES
    assert int(re.search(r'export const BN_REF = (\d+);', ts).group(1)) == FIG_REF
    unit = _read('tests/unit/noise-scale.test.tsx')
    block = re.search(r'const TABLE = \[\n(.*?)\n\];', unit, re.S).group(1)
    assert re.findall(r"'([^']*)'", block) == TABLE
    # 守卫的错误信息：Python 的每一条都原样出现在 TypeScript 里（${…} 换成 Python 的 {…}）
    for msg in (
        'a batch size must be a positive finite number, got ',
        'the noise scale must be a positive finite number, got ',
        'a ratio in [0.1, 100), got ',
        'the batch switch is an integer in [0, 8], got ',
        'the noise switch is an integer in [0, 2], got ',
    ):
        assert msg in ts


def test_figure_twins_match_the_typescript_readouts_with_the_same_guards():
    for ni, row in enumerate(TABLE):
        got = ' '.join('/'.join(figure_readouts(bi, ni)[k] for k in ('steps', 'samples', 'lin', 'sqrt')) for bi in range(9))
        assert got == row
    assert figure_readouts(4, 1) == {'b': '1024', 'noise': '1024', 'steps': '2', 'samples': '2', 'crit': '1024', 'lin': '1.88', 'cross': '1152', 'sqrt': '0.471'}
    assert [figure_readouts(8, ni)['cross'] for ni in range(3)] == ['384', '1152', '4224']
    # 孪生和解法一致：步数、样本数就是 steps_examples；线性规则在 B_noise + 128 时正好 2 倍；平方根规则在 B_noise 最低
    for bn in FIG_NOISES:
        for b in FIG_BATCHES:
            assert (figure_steps(b, bn), figure_samples(b, bn)) == steps_examples(b, bn)
            # 两边的乘除次序不同；值最大是 52，10⁻¹³ 约是它的十几个 ulp，实测线性规则差 0、平方根规则最多差 1.1 × 10⁻¹⁶
            assert figure_lin(b, bn) == pytest.approx(scale_lr(1, 64, b, 'linear') * (1 + bn / b) / (1 + bn / 64), rel=0, abs=1e-13)
            assert figure_sqrt(b, bn) == pytest.approx(scale_lr(1, 64, b, 'sqrt') * (1 + bn / b) / (1 + bn / 64), rel=0, abs=1e-13)
            assert figure_sqrt(b, bn) >= figure_sqrt(bn, bn)
        assert figure_lin(figure_cross(bn), bn) == 2
    assert figure_sqrt(1024, 1024) == 8 / 17 and figure_lin(1024, 1024) == 32 / 17
    # 对比题：默认设定下线性规则一步的下降只剩最优的 64/289（约 22%），平方根规则还有 208/289（约 72%）
    assert sgd_progress(32 / 17) == pytest.approx(64 / 289, rel=0, abs=1e-15) and round(64 / 289, 2) == 0.22
    assert sgd_progress(8 / 17) == pytest.approx(208 / 289, rel=0, abs=1e-15) and round(208 / 289, 2) == 0.72
    # 三位有效数字和 toPrecision(3) 一样：末尾的 0 留着，正好在中点时取大的，进位到 10 的幂时少一位小数
    assert [figure_fmt(x) for x in (1, 1.6, 52, 8 / 17, 0.1, 99.94, 0.12345, 1.125, 0.9996, 9.996, 99.96)] == ['1.00', '1.60', '52.0', '0.471', '0.100', '99.9', '0.123', '1.13', '1.00', '10.0', '100']
    for bad in (0, -1, float('nan'), float('inf'), True, np.True_):
        for f in (figure_steps, figure_samples, figure_lin, figure_sqrt):
            with pytest.raises(ValueError, match=rf'^a batch size must be a positive finite number, got {re.escape(_js(bad))}$'):
                f(bad, 1024)
            with pytest.raises(ValueError, match=rf'^the noise scale must be a positive finite number, got {re.escape(_js(bad))}$'):
                f(1024, bad)
        with pytest.raises(ValueError, match=rf'^the noise scale must be a positive finite number, got {re.escape(_js(bad))}$'):
            figure_cross(bad)
    for bad in (0.0999, 100, -1, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^a ratio in \[0.1, 100\), got {re.escape(_js(bad))}$'):
            figure_fmt(bad)
    for bad in (-1, 9, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the batch switch is an integer in \[0, 8\], got {re.escape(_js(bad))}$'):
            figure_readouts(bad, 1)
    for bad in (-1, 3, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the noise switch is an integer in \[0, 2\], got {re.escape(_js(bad))}$'):
            figure_readouts(4, bad)
    assert _js(1.015625) == '1.015625' and _js(65.0) == '65' and _js(4224) == '4224'
    # 三位有效数字的读数离进位的中点在末位的 0.02 以外（最近的是噪声尺度 256、B = 128 的平方根规则 0.848528…，0.0281）
    for bn in FIG_NOISES:
        for b in FIG_BATCHES:
            for v in (figure_lin(b, bn), figure_sqrt(b, bn)):
                d = Decimal(v)
                r = d / Decimal(1).scaleb(d.adjusted() - 2)
                assert r == int(r) or abs(r - int(r) - Decimal('0.5')) > Decimal('0.02')
