import math

import numpy as np
import pytest

from model_merging import (
    DELTAS, K, LAMBDA_TA, LAMBDA_TIES, P, SEED, conflicts, dare, disjoint_merge, elect_sign, figure, fmt,
    greedy_soup, lora_mean_product, lora_product_of_means, task_arithmetic, task_vector, ties_merge, trim,
    uniform_soup,
)
from mulberry32 import mulberry32

# 图里的数是两位小数的有限次加减和一次除法，和 TypeScript 孪生只可能差在最后一位：比较时 rtol=0、atol=1e-12
close = dict(rtol=0, atol=1e-12)
THETA0 = np.array([1.0, -2.0, 3.0, 0.0, 0.5, 4.0, -1.0, 2.0])


def test_task_vector_is_the_fine_tuned_weights_minus_the_base():
    ft = THETA0 + DELTAS[1]
    np.testing.assert_allclose(task_vector(ft, THETA0), DELTAS[1], **close)
    np.testing.assert_allclose(task_vector([3.0, 1.0], [1.0, 4.0]), [2.0, -3.0], rtol=0, atol=0)


def test_task_arithmetic_with_lambda_one_third_is_the_average_of_the_three_models():
    thetas = THETA0 + DELTAS
    np.testing.assert_allclose(task_arithmetic(THETA0, DELTAS, LAMBDA_TA), thetas.mean(axis=0), **close)
    # λ 是参数：1 时是和，0 时是底座
    np.testing.assert_allclose(task_arithmetic(THETA0, DELTAS, 1.0), THETA0 + [1.2, 0.3, 0.06, 0.75, -0.15, -0.03, -0.66, 0.03], **close)
    np.testing.assert_allclose(task_arithmetic(THETA0, DELTAS, 0.0), THETA0, rtol=0, atol=0)
    with pytest.raises(ValueError, match='expected a non-empty list of task vectors of the same length'):
        task_arithmetic(THETA0, [], 1.0)
    with pytest.raises(ValueError, match='expected a non-empty list of task vectors of the same length'):
        task_arithmetic(THETA0, DELTAS[0], 1.0)


def test_trim_keeps_the_largest_magnitudes_of_each_vector_and_the_lower_index_on_a_tie():
    np.testing.assert_array_equal(np.stack([trim(d, K) for d in DELTAS]), [
        [0.5, 0.6, 0, 0, 0.3, 0, -0.4, 0],
        [0.4, -0.5, 0, 0.7, 0.25, 0, 0, 0],
        [0.3, 0.2, 0, 0, -0.7, 0, -0.36, 0],
    ])
    np.testing.assert_array_equal(trim([0.2, -0.2, 0.2, 0.1], 0.5), [0.2, -0.2, 0, 0])
    # k 是参数：8 个的 20% 留 2 个，30% 也是 2 个（⌊2.4 + 0.5⌋），100% 原样留下
    np.testing.assert_array_equal(trim(DELTAS[0], 0.2), [0.5, 0.6, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(trim(DELTAS[1], 0.3), [0, -0.5, 0, 0.7, 0, 0, 0, 0])
    np.testing.assert_array_equal(trim(DELTAS[2], 1.0), DELTAS[2])
    for k in (0, -0.5, 1.5, math.nan):
        with pytest.raises(ValueError, match=r'k = .* must be in \(0, 1\]'):
            trim([1.0, 2.0], k)
    with pytest.raises(ValueError, match='k = 0.05 keeps no value of 8'):
        trim(DELTAS[0], 0.05)
    # 守卫的接受一侧：3 个的 1/3 正好留 1 个
    np.testing.assert_array_equal(trim([1.0, 2.0, 3.0], 1 / 3), [0, 0, 3.0])
    # 并列时留下标小的：20 个相等的值留前 10 个（默认排序在 16 个以上不稳定）
    np.testing.assert_array_equal(np.flatnonzero(trim([1.0] * 20, 0.5)), range(10))


def test_trim_ranks_each_task_vector_on_its_own():
    # 两个向量的大小差很多：放在一起排时第二个向量一个值都留不下
    d = np.array([[10.0, 9.0, 8.0, 7.0], [0.4, 0.3, 0.2, 0.1]])
    np.testing.assert_allclose(ties_merge(d, 0.5, 1.0), [5.2, 4.65, 0, 0], **close)


def test_the_sign_is_elected_by_total_mass_not_by_a_vote():
    trimmed = np.stack([trim(d, K) for d in DELTAS])
    np.testing.assert_array_equal(elect_sign(trimmed), [1, 1, 0, 1, -1, 0, -1, 0])
    # 第 5 维：两个正的（0.3、0.25）、一个 −0.7，按票数是正号，按总量是负号
    np.testing.assert_array_equal(elect_sign([[0.3], [0.25], [-0.7]]), [-1])
    np.testing.assert_array_equal(elect_sign([[0.3], [-0.3]]), [0])


def test_the_disjoint_merge_averages_only_the_agreeing_non_zero_values():
    trimmed = np.stack([trim(d, K) for d in DELTAS])
    sign = elect_sign(trimmed)
    np.testing.assert_allclose(disjoint_merge(trimmed, sign, 1.0), [0.4, 0.4, 0, 0.7, -0.7, 0, -0.38, 0], **close)
    # 第 4 维只有 0.7 非零：两个 0 不算进平均（算进去是 0.7 / 3）
    np.testing.assert_allclose(disjoint_merge([[0.0], [0.7], [0.0]], np.array([1.0]), 1.0), [0.7], **close)
    np.testing.assert_allclose(disjoint_merge(trimmed, sign, 0.5), [0.2, 0.2, 0, 0.35, -0.35, 0, -0.19, 0], **close)
    np.testing.assert_array_equal(disjoint_merge([[0.3], [-0.3]], np.array([0.0]), 1.0), [0])
    # 只有一个向量、k = 100%、λ = 1 时 TIES 就是这个向量
    for d in DELTAS:
        np.testing.assert_allclose(ties_merge([d], 1.0, 1.0), d, **close)


def test_ties_on_a_hand_worked_example():
    # 三个 4 维的向量，k = 50%：修剪成 [3, 0, -2, 0]、[0, -1, 4, 0]、[-5, 0, 0, 6]；
    # 符号按和是 [−, −, +, +]；只平均一致的：[-5, -1, 4, 6]
    d = [[3.0, 0.5, -2.0, 0.1], [0.2, -1.0, 4.0, 0.3], [-5.0, 0.4, 0.1, 6.0]]
    np.testing.assert_allclose(ties_merge(d, 0.5, 1.0), [-5.0, -1.0, 4.0, 6.0], **close)
    np.testing.assert_allclose(ties_merge(d, 0.5, 0.4), [-2.0, -0.4, 1.6, 2.4], **close)


def test_dare_keeps_with_probability_one_minus_p_and_rescales_by_one_over_one_minus_p():
    np.testing.assert_array_equal(dare(DELTAS[0], 0.0, mulberry32(1)), DELTAS[0])
    r = mulberry32(SEED)
    masks = [''.join('1' if x != 0 else '0' for x in dare(d, P, r)) for d in DELTAS]
    assert masks == ['01011010', '10101001', '10001011']
    np.testing.assert_allclose(dare(DELTAS[0], P, mulberry32(SEED)), [0, 1.2, 0, 0.06, 0.6, 0, -0.8, 0], **close)
    # 只有 0.75 留下时乘上 4，不是 1/p
    r = mulberry32(3)
    got = dare([0.5] * 8, 0.75, r)
    assert set(np.round(got, 12)) <= {0.0, 2.0} and (got != 0).any()
    # 种子也是参数
    assert (dare(DELTAS[0], P, mulberry32(1)) != dare(DELTAS[0], P, mulberry32(SEED))).any()
    for p in (1.0, -0.1, 1.5, math.nan):
        with pytest.raises(ValueError, match=r'p = .* must be in \[0, 1\)'):
            dare(DELTAS[0], p, mulberry32(1))


def test_dare_keeps_the_expectation_and_its_variance_is_p_over_one_minus_p_times_the_square():
    # 固定种子 1 到 4000 的平均接近原来的增量
    mean = sum(dare(DELTAS[1], 0.9, mulberry32(s)) for s in range(1, 4001)) / 4000
    assert np.abs(mean - DELTAS[1]).max() < 0.1
    # 一个值 x：留下（概率 1-p）时是 x/(1-p)，否则是 0；期望 x，方差 p/(1-p) x²
    for x, p in ((0.5, 0.5), (0.02, 0.9), (-0.3, 0.99)):
        ev = (1 - p) * x / (1 - p)
        ev2 = (1 - p) * (x / (1 - p)) ** 2
        assert math.isclose(ev, x, rel_tol=0, abs_tol=1e-15)
        assert math.isclose(ev2 - ev ** 2, p / (1 - p) * x ** 2, rel_tol=1e-9, abs_tol=0)


def test_six_dimensions_conflict_before_trimming_and_two_after():
    trimmed = np.stack([trim(d, K) for d in DELTAS])
    assert conflicts(DELTAS) == [1, 2, 4, 5, 6, 7]
    assert conflicts(trimmed) == [1, 4]
    assert conflicts([[0.1, 0.0], [0.2, -0.1], [0.0, 0.3]]) == [1]


def test_the_figure_numbers_match_the_typescript_twin():
    f = figure()
    assert [fmt(x) for x in f['avg']] == ['0.40', '0.10', '0.02', '0.25', '−0.05', '−0.01', '−0.22', '0.01']
    assert [fmt(x) for x in f['ties']] == ['0.40', '0.40', '0', '0.70', '−0.70', '0', '−0.38', '0']
    assert [fmt(x) for x in f['dare']] == ['0.47', '0.40', '−0.02', '0.02', '−0.10', '0', '−0.51', '0']
    assert [''.join('1' if k else '0' for k in m) for m in f['masks']] == ['01011010', '10101001', '10001011']
    np.testing.assert_array_equal(f['sign'], [1, 1, 0, 1, -1, 0, -1, 0])
    assert [f'{np.linalg.norm(f[k]):.2f}' for k in ('avg', 'ties', 'dare')] == ['0.53', '1.20', '0.80']
    assert f['conflicts_raw'] == [1, 2, 4, 5, 6, 7] and f['conflicts_trim'] == [1, 4]
    assert LAMBDA_TIES == 1.0
    # 离进位的中点远（最近的也差末位的 0.001 以上），两边四舍五入得一样
    for x in [*f['avg'], *f['ties'], *f['dare'], *f['dared'].ravel(), *DELTAS.ravel(), *(np.linalg.norm(f[k]) for k in ('avg', 'ties', 'dare'))]:
        frac = abs(x) * 100 % 1
        assert abs(frac - 0.5) > 1e-3, x
    assert fmt(-0.4) == '−0.40' and fmt(0.0) == '0'


def test_the_uniform_soup_is_the_mean_with_weights_summing_to_one():
    a = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(uniform_soup([a, a, a]), a, **close)
    np.testing.assert_allclose(uniform_soup([a, a + 2]), a + 1, **close)
    np.testing.assert_allclose(uniform_soup(THETA0 + DELTAS), task_arithmetic(THETA0, DELTAS, 1 / 3), **close)


def test_the_greedy_soup_is_never_worse_than_the_best_single_model_on_validation():
    target = np.array([1.0, 1.0])

    def score(th):
        return -float(np.sum((np.asarray(th) - target) ** 2))

    thetas = [np.array([1.2, 0.8]), np.array([0.8, 1.2]), np.array([3.0, -2.0]), np.array([1.1, 0.7])]
    soup = greedy_soup(thetas, score)
    # 先放最好的 [1.2, 0.8]（−0.08）；加 [0.8, 1.2] 以后平均正好是目标（0），留下；[1.1, 0.7]、[3, −2] 都让分数变差，不加
    np.testing.assert_allclose(soup, [1.0, 1.0], **close)
    assert score(soup) >= max(score(t) for t in thetas)
    # 分数一样时也加（Recipe 1 写的是 ≥）：分数只看第一维，[1, 2] 加进来分数不变，平均的第二维从 0 变成 1
    first = greedy_soup([np.array([1.0, 0.0]), np.array([1.0, 2.0])], lambda th: -abs(float(th[0]) - 1.0))
    np.testing.assert_allclose(first, [1.0, 1.0], rtol=0, atol=0)
    # 均匀平均四个反而不如最好的单个
    assert score(uniform_soup(thetas)) < score(thetas[0])


def test_the_greedy_soup_tries_the_models_from_the_best_score_down():
    target = np.array([0.0])

    def score(th):
        return -abs(float(np.asarray(th)[0]) - target[0])

    # 单个最好的是 0.5；先放 0.5，再试 -0.5（平均 0，变好，留下），再试 2.0（平均 2/3，变差，不加）
    thetas = [np.array([2.0]), np.array([-0.5]), np.array([0.5])]
    np.testing.assert_allclose(greedy_soup(thetas, score), [0.0], **close)


def test_averaging_two_loras_factor_by_factor_adds_cross_terms():
    # 小整数的矩阵，乘出来都是精确的
    Bs = [np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]]), np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])]
    As = [np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]), np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])]
    exact = lora_mean_product(Bs, As)
    np.testing.assert_allclose(exact, (Bs[0] @ As[0] + Bs[1] @ As[1]) / 2, **close)
    mixed = lora_product_of_means(Bs, As)
    # 分别平均：(B₁ + B₂)(A₁ + A₂)/4，多出交叉项 B₁A₂ + B₂A₁，少了一半的 B₁A₁ + B₂A₂
    np.testing.assert_allclose(mixed, (Bs[0] @ As[0] + Bs[0] @ As[1] + Bs[1] @ As[0] + Bs[1] @ As[1]) / 4, **close)
    np.testing.assert_allclose(exact - mixed, (Bs[0] - Bs[1]) @ (As[0] - As[1]) / 4, **close)
    np.testing.assert_allclose(exact - mixed, [[0.5, -0.5, 0.5], [-0.5, 0.5, -0.5], [0.0, 0.0, 0.0], [0.5, -0.5, 0.5]], rtol=0, atol=0)
    # 两个 LoRA 一样时没有差别
    np.testing.assert_allclose(lora_product_of_means([Bs[0]] * 2, [As[0]] * 2), lora_mean_product([Bs[0]] * 2, [As[0]] * 2), **close)
