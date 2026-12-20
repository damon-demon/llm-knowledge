import itertools
import math

import numpy as np
import pytest

from sft_data_selection import (BOS, CALC, answer_nll, bigram_counts, coverage_radius, ifd, kcenter_greedy,
                                select_by_ifd)

# 手算的值和代码的运算顺序不同（log 的和与平均），float64 上只差在最后几位，所以 rel_tol=0、abs_tol=1e-12
EXACT = dict(rel_tol=0, abs_tol=1e-12)

CORPUS = [
    ['法国', '首都', '巴黎', '。'],
    ['法国', '首都', '巴黎', '。'],
    ['法国', '首都', '巴黎', '。'],
    ['德国', '首都', '柏林', '。'],
    ['。', '巴黎', '很', '大', '。'],
]
VOCAB = [BOS, '。', '大', '巴黎', '很', '德国', '柏林', '法国', '首都']


def test_bigram_counts_start_every_document_with_bos():
    counts, index = bigram_counts(CORPUS, VOCAB)
    assert counts.shape == (9, 9) and counts.sum() == sum(len(d) for d in CORPUS)
    assert counts[index[BOS], index['法国']] == 3
    assert counts[index[BOS], index['。']] == 1
    assert counts[index['首都'], index['巴黎']] == 3 and counts[index['首都'], index['柏林']] == 1
    assert counts[index['。']].sum() == 1  # 只有最后一篇里的「。 巴黎」


def test_answer_nll_is_the_mean_of_add_one_smoothed_bigram_terms():
    counts, index = bigram_counts(CORPUS, VOCAB)
    # 首都 后面：巴黎 3 次、柏林 1 次，共 4 次；巴黎 后面：。 3 次、很 1 次；词表 9 个
    want = (-math.log((3 + 1) / (4 + 9)) - math.log((3 + 1) / (4 + 9))) / 2
    assert math.isclose(answer_nll(counts, index, [BOS, '法国', '首都'], ['巴黎', '。']), want, **EXACT)
    # 没有指令时第一个 token 接在 <s> 后面：<s> 后面没有过 巴黎（<s> 一共 5 次）
    want0 = (-math.log((0 + 1) / (5 + 9)) - math.log((3 + 1) / (4 + 9))) / 2
    assert math.isclose(answer_nll(counts, index, [BOS], ['巴黎', '。']), want0, **EXACT)
    with pytest.raises(ValueError, match='at least one token'):
        answer_nll(counts, index, [BOS], [])
    # 一个 token 的回答就是那一项本身
    assert math.isclose(answer_nll(counts, index, [BOS, '法国', '首都'], ['巴黎']), -math.log(4 / 13), **EXACT)


def test_ifd_is_below_one_when_the_instruction_helps_and_above_one_when_it_misleads():
    counts, index = bigram_counts(CORPUS, VOCAB)
    helped = ifd(counts, index, ['法国', '首都'], ['巴黎', '。'])
    assert helped < 1
    assert math.isclose(helped, 2 * math.log(13 / 4) / (math.log(14) + math.log(13 / 4)), **EXACT)
    assert round(helped, 3) == 0.617
    # 指令的最后一个词「。」后面很少接「法国」，没有指令时「法国」常在开头，比值大于 1，指令和回答对不上
    assert math.isclose(ifd(counts, index, ['。'], ['法国', '首都']), (math.log(10) + math.log(3)) / (math.log(14 / 4) + math.log(3)), **EXACT)
    assert ifd(counts, index, ['。'], ['法国', '首都']) > 1
    with pytest.raises(ValueError, match='the instruction needs at least one token'):
        ifd(counts, index, [], ['巴黎'])


def test_the_calculation_question_keeps_b_then_a_and_drops_c():
    scores = {k: q / a for k, (q, a) in CALC.items()}
    assert [round(scores[k], 2) for k in 'ABC'] == [0.4, 0.9, 1.1]
    names = list(CALC)
    assert [names[i] for i in select_by_ifd([scores[k] for k in names], 2)] == ['B', 'A']
    assert [names[i] for i in select_by_ifd([scores[k] for k in names], 3)] == ['B', 'A']
    # 只按有指令时的损失从大到小挑，先挑到的是 C
    assert max(names, key=lambda k: CALC[k][0]) == 'C'


def test_select_by_ifd_keeps_exactly_one_drops_above_one_and_breaks_ties_by_index():
    assert select_by_ifd([0.5, 0.7, 0.7, 1.0, 1.2], 3) == [3, 1, 2]
    assert select_by_ifd([1.0, 1.0 + 1e-9], 2) == [0]
    assert select_by_ifd([0.3, 0.9], 0) == []
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match='must be a non-negative integer'):
            select_by_ifd([0.5], bad)


# 三个簇，离原点的距离各不相同，免得浮点数的最后几位决定先选谁
THREE = [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [5.0, 0.0], [5.2, 0.1], [0.0, 5.0], [0.1, 5.3]]


def test_kcenter_takes_the_farthest_point_each_time():
    chosen = kcenter_greedy(THREE, 3)
    assert chosen[0] == 0
    # 三个分得很开的簇，前三个点各来自一个簇
    cluster = [0, 0, 0, 1, 1, 2, 2]
    assert sorted(cluster[i] for i in chosen) == [0, 1, 2]
    assert chosen == [0, 6, 4]
    assert kcenter_greedy(THREE, 3, first=3)[0] == 3
    assert len(set(kcenter_greedy(THREE, 7))) == 7
    # 守卫两边：k = 1 和 k = 点数可以，first 取 0 到 6 可以
    assert kcenter_greedy(THREE, 1) == [0] and kcenter_greedy(THREE, 2, first=6) == [6, 4]
    for bad in (-1, 7, 1.0, True):
        with pytest.raises(ValueError, match='must be an index between 0 and 6'):
            kcenter_greedy(THREE, 2, first=bad)


def test_kcenter_never_picks_a_point_twice():
    # 重复的样本离已选的点距离是 0，也不能再选一次
    assert kcenter_greedy([[0.0], [0.0]], 2) == [0, 1]
    assert sorted(kcenter_greedy([[0.0], [0.0], [1.0], [1.0]], 4)) == [0, 1, 2, 3]


def test_kcenter_breaks_ties_by_index():
    # 正方形的四个角，从 0 出发先选对角的 2；之后 1 和 3 离已选的点都正好是 1，选下标小的 1
    square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    assert kcenter_greedy(square, 3) == [0, 2, 1]
    assert kcenter_greedy([[0.0], [1.0], [-1.0]], 2) == [0, 1]


def test_kcenter_is_within_twice_the_best_radius():
    pts = np.array([[0, 0], [1, 0], [2, 0], [7, 1], [8, 1], [3, 6], [4, 7], [9, 9]], dtype=float)
    for k in (2, 3, 4):
        best = min(coverage_radius(pts, list(c)) for c in itertools.combinations(range(len(pts)), k))
        for first in range(len(pts)):
            assert coverage_radius(pts, kcenter_greedy(pts, k, first)) <= 2 * best + 1e-12
    for bad in (0, 9, 2.0, True):
        with pytest.raises(ValueError, match='must be an integer between 1 and 8'):
            kcenter_greedy(pts, bad)
