import math

import pytest

from mulberry32 import mulberry32
from synthetic_data import (
    MODES,
    alive,
    collapse_categorical,
    collapse_gaussian,
    figure_readouts,
    figure_run,
    histogram,
    kept_counts,
    std_normal,
    tail_mass,
    true_probs,
    zipf_weights,
)


def test_std_normal_has_mean_0_and_variance_1():
    rnd = mulberry32(1)
    xs = [std_normal(rnd) for _ in range(20000)]
    mean = sum(xs) / len(xs)
    var = sum((x - mean) ** 2 for x in xs) / len(xs)
    # 2 万个样本：均值的标准误 1/√20000 ≈ 0.007，方差的标准误 √(2/20000) = 0.01，容差取 5 倍
    assert abs(mean) < 0.035
    assert abs(var - 1) < 0.05


@pytest.mark.parametrize("n, tol", [(10, 0.03), (4, 0.04)])
def test_replace_shrinks_the_variance_by_n_minus_1_over_n_each_generation(n, tol):
    gens = 30
    ratios = []
    for seed in range(200):
        fits = collapse_gaussian(n, gens, "replace", seed)
        assert len(fits) == gens + 1
        ratios += [fits[t + 1][1] / fits[t][1] for t in range(gens)]
    # 每代的比值是独立的 χ²(n − 1)/n，期望 (n − 1)/n、标准差 √(2(n − 1))/n：n = 10 时 0.9 和 0.42，n = 4 时 0.75 和 0.61；
    # 6000 个比值的平均值的标准误约 0.0055 和 0.0079，容差 0.03 和 0.04 都约是 5 倍。除以 n − 1 的话期望是 1
    mean = sum(ratios) / len(ratios)
    assert abs(mean - (n - 1) / n) < tol


def test_the_log_variance_drifts_down_even_without_the_bias():
    # 替换时 log σ̂² 每代加上一个独立同分布的增量 log(χ²(n − 1)/n)，均值是 ψ((n − 1)/2) + log 2 − log n；
    # ψ(4.5) 由 ψ(1/2) = −γ − 2 log 2 和 ψ(x + 1) = ψ(x) + 1/x 算出
    n = 10
    psi = -0.5772156649015329 - 2 * math.log(2) + sum(1 / (0.5 + j) for j in range(4))
    drift = psi + math.log(2) - math.log(n)
    assert (f"{drift:.2f}", f"{drift + math.log(n / (n - 1)):.2f}") == ("-0.22", "-0.12")  # 页面上的数；后一个是无偏估计
    assert drift < math.log((n - 1) / n) < 0  # Jensen：E log 小于 log E
    logs = []
    for seed in range(200):
        fits = collapse_gaussian(n, 30, "replace", seed)
        logs += [math.log(fits[t + 1][1] / fits[t][1]) for t in range(30)]
    # 增量的标准差约 0.50，6000 个的平均值的标准误约 0.0065，容差 0.035 约是 5 倍
    assert abs(sum(logs) / len(logs) - drift) < 0.035
    # 期望的方差：第 0 代已经在真实数据上估计了一次，第 30 代是 0.9^31 ≈ 0.038 倍
    assert f"{((n - 1) / n) ** 31:.3f}" == "0.038"


def test_replace_collapses_to_zero_variance_but_accumulate_does_not():
    rep = [collapse_gaussian(10, 100, "replace", seed) for seed in range(20)]
    acc = [collapse_gaussian(10, 100, "accumulate", seed) for seed in range(20)]
    # 第 0 代两种做法拟合的是同一份真实数据
    assert all(r[0] == a[0] for r, a in zip(rep, acc))
    # 100 代以后：替换时都小于 10⁻⁵，累积时真实数据一直在，方差在 0.21 到 2.04 之间（页面上的数，固定种子）
    last_rep, last_acc = [r[-1][1] for r in rep], [a[-1][1] for a in acc]
    assert max(last_rep) < 1e-5 and f"{max(last_rep):.1e}" == "5.6e-06"
    assert (f"{min(last_acc):.2f}", f"{max(last_acc):.2f}") == ("0.21", "2.04")


def test_gaussian_runs_are_fixed_by_the_seed_and_check_the_mode():
    assert collapse_gaussian(5, 3, "replace", 7) == collapse_gaussian(5, 3, "replace", 7)
    assert collapse_gaussian(5, 3, "replace", 7) != collapse_gaussian(5, 3, "replace", 8)
    with pytest.raises(ValueError, match="mode 'keep'"):
        collapse_gaussian(5, 3, "keep", 7)


def test_the_true_distribution_is_a_long_tail():
    # k 用到了
    assert zipf_weights(3) == [1.0, 0.5, 1 / 3]
    assert true_probs(2) == pytest.approx([2 / 3, 1 / 3], abs=1e-15)
    p = true_probs()
    assert len(p) == 50
    assert sum(p) == pytest.approx(1, abs=1e-12)
    assert p[0] == pytest.approx(0.2222615, abs=1e-7)
    assert sum(p[-20:]) == pytest.approx(0.1120683, abs=1e-7)
    assert all(a > b for a, b in zip(p, p[1:]))
    # 最少见的第 50 类：真实概率 0.0044，每代 200 个样本时一代就漏掉它的概率约 0.41（页面上的数）
    assert (f"{p[-1]:.4f}", f"{(1 - p[-1]) ** 200:.2f}") == ("0.0044", "0.41")
    assert (f"{p[0]:.3f}", f"{sum(p[-20:]):.3f}") == ("0.222", "0.112")


def test_dead_classes_stay_dead_under_replace_and_no_class_dies_under_accumulate():
    for n in (100, 200, 500, 2000):
        rep, keep, acc = (figure_run(n, m) for m in MODES)
        kept = kept_counts(n)
        assert sum(kept) == n // 10
        assert rep[0] == keep[0] == acc[0]
        for t in range(1, 31):
            assert sum(rep[t]) == n and sum(keep[t]) == n and sum(acc[t]) == (t + 1) * n
            for k in range(50):
                if rep[t - 1][k] == 0:
                    assert rep[t][k] == 0
                assert keep[t][k] >= kept[k]
                assert acc[t][k] >= acc[t - 1][k]
            assert alive(acc[t]) == alive(acc[0])
            assert alive(keep[t]) >= alive(kept)
    assert [alive(kept_counts(n)) for n in (100, 200, 500, 2000)] == [9, 16, 26, 40]
    # 种子用到了：种子 6 时 n = 200 留下的 20 个真实样本里有 11 类（和 tests/unit/collapse.test.tsx 一样，固定种子）
    assert kept_counts(200, seed=6)[:8] == [8, 0, 2, 1, 1, 2, 0, 0]
    assert alive(kept_counts(200, seed=6)) == 11
    # k 用到了：3 类时 10 个真实样本落在 3 个格子里
    assert len(kept_counts(100, k=3)) == 3 and sum(kept_counts(100, k=3)) == 10


def test_the_surviving_classes_match_the_figure():
    assert [alive(c) for c in figure_run(100, "replace")] == [32, 23, 17, 16, 15, 12, 11, 11, 11, 10, 10, 8, 8, 8, 8, 7, 6, 6, 5, 5, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3]
    assert [alive(c) for c in figure_run(200, "keep")] == [40, 35, 31, 31, 29, 26, 25, 24, 24, 21, 21, 21, 21, 20, 19, 19, 19, 19, 18, 18, 18, 18, 18, 18, 17, 16, 16, 16, 16, 16, 16]
    at = lambda n, t: [alive(figure_run(n, m)[t]) for m in MODES]
    assert [at(n, 10) for n in (100, 200, 500, 2000)] == [[10, 11, 32], [15, 21, 40], [24, 31, 47], [45, 47, 50]]
    assert [at(n, 30) for n in (100, 200, 500, 2000)] == [[3, 9, 32], [9, 16, 40], [18, 26, 47], [36, 42, 50]]


def test_the_readouts_match_the_figure():
    assert figure_readouts(200, "replace", 10) == {"alive": "15", "tailAlive": "2", "tail": "0.055", "head": "0.215"}
    assert figure_readouts(200, "keep", 30) == {"alive": "16", "tailAlive": "2", "tail": "0.090", "head": "0.190"}
    assert figure_readouts(200, "accumulate", 30) == {"alive": "40", "tailAlive": "12", "tail": "0.075", "head": "0.234"}
    assert figure_readouts(100, "replace", 30) == {"alive": "3", "tailAlive": "0", "tail": "0.000", "head": "0.290"}
    assert figure_readouts(2000, "accumulate", 30) == {"alive": "50", "tailAlive": "20", "tail": "0.100", "head": "0.224"}


def test_tail_mass_alive_histogram_and_the_mode_check():
    c = [0] * 50
    c[0], c[30], c[49] = 6, 1, 3
    assert tail_mass(c) == 0.4
    assert (tail_mass(c, tail=1), tail_mass(c, tail=50)) == (0.3, 1.0)
    assert alive(c) == 3
    assert histogram([0, 2, 2], 3) == [1, 0, 2]
    assert histogram([0, 2, 2], 5) == [1, 0, 2, 0, 0]
    with pytest.raises(ValueError, match="mode 'mix'"):
        collapse_categorical(zipf_weights(), 100, 3, "mix", 5)
    # 种子不同，第 0 代的真实样本就不同；种子 6 时 replace 前 4 代还活着的类（和 tests/unit/collapse.test.tsx 一样）
    assert collapse_categorical(zipf_weights(), 100, 0, "replace", 6) != figure_run(100, "replace")[:1]
    assert [alive(c) for c in collapse_categorical(zipf_weights(), 200, 3, "replace", 6)] == [42, 31, 28, 25]
    # generations 用到了：只跑 3 代就是 4 行，和图里 30 代的前 4 行一样
    assert collapse_categorical(zipf_weights(), 200, 3, "keep", 5) == figure_run(200, "keep")[:4]
    # weights 用到了：权重 (1, 1, 0) 时每代只有 3 类，第 3 类的权重是 0，一次也采不到
    h = collapse_categorical([1.0, 1.0, 0.0], 100, 2, "accumulate", 5)
    assert [len(c) for c in h] == [3, 3, 3] and [c[2] for c in h] == [0, 0, 0] and min(h[0][:2]) > 0
    # 50 个权重之和是调和数 H_50，写到小数点后 9 位，舍入误差不到 5e-10，所以容差取 1e-9
    assert math.isclose(sum(zipf_weights()), 4.499205338, rel_tol=0, abs_tol=1e-9)
