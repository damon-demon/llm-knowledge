import itertools
import math

import pytest

from sft_data_synthesis import (EXTRA, FIG_CAPS, FIG_KS, FIG_P, band, capped_mean, figure_readouts, grow_pool,
                                keep_prob, power, prompt_stats, rouge_l, totals)

# 循环乘的幂、和逐个列出的结果比：都是 float64 上几十次加法和乘法，误差在 1e-15 量级，所以 rel_tol=0、abs_tol=1e-12
EXACT = dict(rel_tol=0, abs_tol=1e-12)
HARD = [i for i, p in enumerate(FIG_P) if p < 0.1]


def outcomes(p, n):
    """n 次采样的 2^n 种对错：(答对的个数, 概率)"""
    for bits in itertools.product([0, 1], repeat=n):
        pr = 1.0
        for b in bits:
            pr *= p if b else 1 - p
        yield sum(bits), pr


def capped_by_enum(p, n, cap):
    return sum(pr * (ok if cap is None else min(ok, cap)) for ok, pr in outcomes(p, n))


def test_keep_prob_is_one_minus_all_wrong():
    for p in FIG_P:
        assert math.isclose(keep_prob(p, 1), p, **EXACT)
    assert f'{keep_prob(0.1, 16):.4f}' == '0.8147'
    assert keep_prob(0.5, 2) == 0.75
    assert math.isclose(keep_prob(0.1, 2), 0.19, **EXACT)
    # 不是 p^n（两次全对是 0.01），也不是 1-p^n（0.99）
    assert keep_prob(0, 8) == 0 and keep_prob(1, 8) == 1 and keep_prob(0.3, 0) == 0
    assert power(3, 4) == 81 and power(0, 0) == 1
    for bad in (-0.1, 1.5, float('nan')):
        with pytest.raises(ValueError, match='pass rate'):
            keep_prob(bad, 2)
    for bad in (1.5, -1, True):
        with pytest.raises(ValueError, match='n = '):
            keep_prob(0.5, bad)


def test_capped_mean_matches_listing_every_outcome():
    for p in (0, 0.03, 0.3, 0.9, 1):
        for n in (1, 3, 6, 10):
            for cap in (1, 2, 4, 8, None):
                assert math.isclose(capped_mean(p, n, cap), capped_by_enum(p, n, cap), **EXACT)
    assert math.isclose(capped_mean(0.3, 8), 2.4, **EXACT)
    assert capped_mean(0.3, 8, 8) == capped_mean(0.3, 8)
    assert f'{capped_mean(0.3, 8, 2):.6f}' == '1.687054'
    # 每道题只留 1 条时，留下的条数的期望就是留下样本的概率
    for p in FIG_P:
        assert math.isclose(capped_mean(p, 16, 1), keep_prob(p, 16), **EXACT)
    # 上限越大留得越多，但不超过 np，也不超过上限
    for p in (0.05, 0.5):
        m = [capped_mean(p, 32, c) for c in (1, 2, 4, 8)]
        assert m == sorted(m) and len(set(m)) == 4
        assert all(x <= min(32 * p, c) + 1e-12 for x, c in zip(m, (1, 2, 4, 8)))
    assert capped_mean(0.4, 0, 2) == 0 and capped_mean(0.4, 1, 1) == 0.4
    for bad in (0, 1.5, True, float('nan')):
        with pytest.raises(ValueError, match='cap = '):
            capped_mean(0.4, 4, bad)
    with pytest.raises(ValueError, match='n = -1'):
        capped_mean(0.4, -1, 2)
    with pytest.raises(ValueError, match='pass rate 1.5'):
        capped_mean(1.5, 4, 2)


def test_resampling_draws_2k_more_only_when_the_first_k_keep_nothing():
    k = 2
    for p in (0.05, 0.3, 0.8):
        for cap in (1, 2, None):
            kept = samples = keep = 0.0
            for first, pr1 in outcomes(p, k):
                if first > 0:
                    kept += pr1 * (first if cap is None else min(first, cap))
                    samples += pr1 * k
                    keep += pr1
                    continue
                for second, pr2 in outcomes(p, EXTRA * k):
                    kept += pr1 * pr2 * (second if cap is None else min(second, cap))
                    samples += pr1 * pr2 * 3 * k
                    keep += pr1 * pr2 if second > 0 else 0
            r = prompt_stats(p, k, cap, resample=True)
            assert math.isclose(r['kept'], kept, **EXACT)
            assert math.isclose(r['samples'], samples, **EXACT)
            assert math.isclose(r['keep'], keep, **EXACT)
    off = prompt_stats(0.05, 8)
    assert off['keep'] == off['base'] and off['samples'] == 8
    assert math.isclose(off['kept'], 0.4, **EXACT)
    for p in FIG_P:
        on = prompt_stats(p, 8, 1, resample=True)
        assert math.isclose(on['keep'], keep_prob(p, 24), **EXACT) and on['keep'] >= on['base']
    with pytest.raises(ValueError, match='k = '):
        prompt_stats(0.5, -1)
    with pytest.raises(ValueError, match='pass rate'):
        prompt_stats(float('nan'), 8)
    # k = 0 是允许的：什么都不采，补采也是 0 个
    assert prompt_stats(0.5, 0, resample=True) == {'band': 'easy', 'base': 0, 'keep': 0, 'kept': 0, 'samples': 0}
    # 什么都没留下时占比没有定义：k = 0，或者每道题的 p 都是 0
    for ps, k in ((FIG_P, 0), ([0.0], 8), ([], 8)):
        with pytest.raises(ValueError, match='nothing is kept'):
            totals(ps, k)


def test_the_hard_share_is_over_kept_samples_not_over_prompts():
    assert [band(p) for p in FIG_P].count('hard') == 8 and HARD == list(range(12, 20))
    assert [band(0.5), band(0.4999), band(0.1), band(0.0999)] == ['easy', 'mid', 'mid', 'hard']
    hard_p = sum(FIG_P[i] for i in HARD)
    # 不补采、不设上限时，难题在保留的样本里的占比和 k 无关，就是通过率之比
    for k in FIG_KS:
        assert math.isclose(totals(FIG_P, k)['hard_share'], hard_p / sum(FIG_P), **EXACT)
    t = totals(FIG_P, 8)
    assert f"{100 * t['hard_share']:.1f}" == '6.3'
    assert f"{100 * t['hard_prompts'] / t['prompts']:.1f}" == '17.7'
    assert t['samples'] == 160
    # ps 也是参数：两道题 0.5 和 0.05、各采 2 个，难题占 0.1 / 1.1
    assert math.isclose(totals([0.5, 0.05], 2)['hard_share'], 0.1 / 1.1, **EXACT)
    # 每道题只留 1 条时两种算法一样
    for k in FIG_KS:
        t = totals(FIG_P, k, 1)
        assert math.isclose(t['hard_share'], t['hard_prompts'] / t['prompts'], **EXACT)
    by_k = [totals(FIG_P, k, 1)['hard_share'] for k in FIG_KS]
    assert by_k == sorted(by_k) and len(set(by_k)) == len(by_k)
    for k in FIG_KS:
        assert totals(FIG_P, k, 1, True)['hard_share'] > totals(FIG_P, k, 1)['hard_share']


def test_figure_readouts_match_the_typescript_twin():
    table = [
        (8, None, False, ['12.9', '2.3', '42.9', '6.3%', '160.0']),
        (8, None, True, ['16.7', '4.8', '49.8', '12.6%', '274.2']),
        (8, 1, False, ['12.9', '2.3', '12.9', '17.7%', '160.0']),
        (8, 2, False, ['12.9', '2.3', '21.8', '12.3%', '160.0']),
        (1, None, False, ['5.4', '0.3', '5.4', '6.3%', '20.0']),
        (1, 1, True, ['9.2', '1.0', '9.2', '10.5%', '49.3']),
        (4, 4, False, ['10.3', '1.3', '21.4', '6.3%', '80.0']),
        (16, 2, True, ['18.5', '6.5', '32.0', '28.3%', '468.6']),
        (32, 8, True, ['19.6', '7.6', '96.5', '16.3%', '799.5']),
        (64, 1, False, ['19.0', '7.0', '19.0', '37.0%', '1280.0']),
        (64, 1, True, ['20.0', '8.0', '20.0', '39.9%', '1402.9']),
        (64, None, True, ['20.0', '8.0', '346.3', '7.2%', '1402.9']),
    ]
    for k, cap, rs, want in table:
        r = figure_readouts(k, cap, rs)
        assert [r[key] for key in ('prompts', 'hard', 'kept', 'share', 'samples')] == want, (k, cap, rs)
    # 70 种组合里没有落在进位中点附近的数：两边保留一位小数时不会进得不一样
    for k, cap, rs in itertools.product(FIG_KS, FIG_CAPS, (False, True)):
        t = totals(FIG_P, k, cap, rs)
        for x in (t['prompts'], t['hard_prompts'], t['kept'], 100 * t['hard_share'], t['samples']):
            assert abs((x * 10) % 1 - 0.5) > 1e-3, (k, cap, rs, x)


def test_rouge_l_is_the_f_measure_of_the_longest_common_subsequence():
    a = 'write a poem about the sea'.split()
    b = 'write a short poem about the sea'.split()
    assert math.isclose(rouge_l(a, b), 12 / 13, **EXACT)
    assert rouge_l(a, b) == rouge_l(b, a)
    # 子序列不要求连续：a b c d 和 a x c y d 的最长公共子序列是 a c d
    assert math.isclose(rouge_l(list('abcd'), list('axcyd')), 2 * (3 / 4) * (3 / 5) / (3 / 4 + 3 / 5), **EXACT)
    assert rouge_l(a, a) == 1.0
    assert rouge_l(['x'], ['y']) == 0.0 and rouge_l([], a) == 0.0


def test_grow_pool_compares_each_candidate_with_the_seeds_and_the_ones_already_added():
    seeds = ['translate this sentence into french'.split()]
    first = 'write a poem about the sea'.split()
    near_first = 'write a short poem about the sea'.split()
    other = 'sort these numbers in ascending order'.split()
    pool = grow_pool(seeds, [first, near_first, other])
    # near_first 和种子不像，但和刚加进去的 first 的 ROUGE-L 是 12/13，不要
    assert pool == seeds + [first, other]
    # 正好等于阈值的也不要：两个词里共有一个，P = R = 0.5
    assert grow_pool([['a', 'b']], [['a', 'c']], threshold=0.5) == [['a', 'b']]
    assert grow_pool([['a', 'b']], [['a', 'c']], threshold=0.51) == [['a', 'b'], ['a', 'c']]
