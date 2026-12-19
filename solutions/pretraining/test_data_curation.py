import numpy as np
import pytest

from data_curation import (
    P,
    candidate_probability,
    error_rates,
    figure_readouts,
    fmt_p,
    jaccard,
    lsh_candidates,
    lsh_threshold,
    minhash_signature,
    near_duplicates,
    shingle_id,
    shingles,
    steepest_point,
)
from mulberry32 import mulberry32


def words(prefix, lo, hi):
    return " ".join(f"{prefix}{i}" for i in range(lo, hi))


def test_shingles_are_word_n_grams_kept_as_a_set():
    assert shingles("a b c a b c", n=2) == {"a b", "b c", "c a"}
    assert shingles("a b c a b c", n=3) == {"a b c", "b c a", "c a b"}
    assert shingles("a  b\nc", n=3) == {"a b c"}
    assert shingles("a b", n=3) == set()
    assert len(shingles(words("w", 0, 100))) == 96


def test_jaccard_is_intersection_over_union():
    assert jaccard({1, 2, 3}, {2, 3, 4}) == 0.5
    assert jaccard({1, 2}, {1, 2}) == 1.0
    assert jaccard({1}, {2}) == 0.0
    # 前 60 个词相同、后 40 个不同：各 96 个 shingle，共有 56 个
    a, b = shingles(words("w", 0, 100)), shingles(words("w", 0, 60) + " " + words("u", 60, 100))
    assert (len(a & b), len(a | b)) == (56, 136)
    assert jaccard(a, b) == 56 / 136


def test_shingle_id_is_stable_and_below_p():
    assert shingle_id("the quick brown fox jumps") == shingle_id("the quick brown fox jumps")
    assert 0 <= shingle_id("the quick brown fox jumps") < P
    assert P == 2**31 - 1


def test_each_slot_is_the_minimum_of_its_own_hash_over_the_set():
    one, two = minhash_signature({"x"}, 64), minhash_signature({"y"}, 64)
    assert one.shape == (64,) and one.dtype == np.int64
    assert np.array_equal(minhash_signature({"x", "y"}, 64), np.minimum(one, two))
    # 同一个种子给出同一组哈希；换种子就换一组
    assert np.array_equal(minhash_signature({"x"}, 64, seed=0), one)
    assert not np.array_equal(minhash_signature({"x"}, 64, seed=1), one)
    # 64 个哈希各不相同：一个 shingle 的 64 位几乎都不一样
    assert len(set(one.tolist())) == 64
    assert ((0 <= one) & (one < P)).all()


def test_the_fraction_of_equal_slots_estimates_the_jaccard_similarity():
    a, b = shingles(words("w", 0, 100)), shingles(words("w", 0, 60) + " " + words("u", 60, 100))
    sa, sb = minhash_signature(a, 512), minhash_signature(b, 512)
    est = float(np.mean(sa == sb))
    # 哈希若是随机排列，相等的位数服从 Binomial(512, J)，标准差 √(J(1 − J)/512) ≈ 0.022；
    # 种子固定，结果是确定的（0.4355 = 223/512），0.06 约为 2.7 个标准差
    assert abs(est - 56 / 136) < 0.06
    assert est == 223 / 512


def test_lsh_buckets_by_band_index_and_band_values():
    sigs = [np.array(v) for v in ([1, 2, 3, 4], [1, 2, 3, 5], [1, 2, 3, 4], [9, 2, 3, 4])]
    assert lsh_candidates(sigs, 1, 4) == {(0, 2)}  # b = 1：整个签名都相同才是候选
    assert lsh_candidates(sigs, 2, 2) == {(0, 1), (0, 2), (1, 2), (0, 3), (2, 3)}
    assert lsh_candidates(sigs, 4, 1) == {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}
    # 第 0 段的 (1,) 和第 1 段的 (1,) 不是同一个桶
    assert lsh_candidates([np.array([1, 2]), np.array([2, 1])], 2, 1) == set()
    with pytest.raises(ValueError, match="signature length 4 != b\\*r = 6"):
        lsh_candidates(sigs, 2, 3)
    with pytest.raises(ValueError, match="signature length 4 != b\\*r = 3"):
        lsh_candidates(sigs, 1, 3)  # 签名比 b·r 长也要报错，不能悄悄丢掉最后几位


def test_the_candidate_frequency_matches_the_formula():
    # 2000 对签名，每一位以概率 s 相等、各位独立（mulberry32，种子 7）；不同对的值取在不相交的区间里
    rng = mulberry32(7)
    b, r, s, pairs = 14, 8, 0.7, 2000
    sigs = []
    for j in range(pairs):
        x = np.array([j * 1000 + 2 * i for i in range(b * r)])
        y = np.array([x[i] if rng() < s else x[i] + 1 for i in range(b * r)])
        sigs += [x, y]
    found = lsh_candidates(sigs, b, r)
    assert all(q == p + 1 and p % 2 == 0 for p, q in found)
    freq = len(found) / pairs
    p = candidate_probability(s, b, r)
    # 二项分布的标准差 √(p(1 − p)/2000) ≈ 0.011，0.04 约为 3.6 个标准差；种子固定，结果是 1093/2000 = 0.5465
    assert abs(freq - p) < 0.04
    assert (round(p, 4), freq) == (0.5645, 0.5465)


def test_candidate_probability_threshold_and_steepest_point():
    assert candidate_probability(0.75, 14, 8) == pytest.approx(0.771634, abs=5e-7)
    assert candidate_probability(0.5, 14, 8) == pytest.approx(0.053320, abs=5e-7)
    assert candidate_probability(0.9, 2, 3) == pytest.approx(1 - (1 - 0.729) ** 2, abs=1e-12)
    assert candidate_probability(0.0, 14, 8) == 0.0 and candidate_probability(1.0, 14, 8) == 1.0
    assert f"{lsh_threshold(14, 8):.4f}" == "0.7190"
    assert f"{lsh_threshold(8, 14):.4f}" == "0.8620"
    # 近似阈值只是粗估：b = 16、r = 4 时阈值正好是 0.5，f(0.5) 却是 0.644
    assert lsh_threshold(16, 4) == 0.5
    assert f"{candidate_probability(0.5, 16, 4):.3f}" == "0.644"
    # FineWeb 附录 E.1 的 56%、77%、92%、98.8%（b = 14、r = 8）
    assert [f"{100 * candidate_probability(s, 14, 8):.0f}" for s in (0.7, 0.75, 0.8)] == ["56", "77", "92"]
    assert f"{100 * candidate_probability(0.85, 14, 8):.1f}" == "98.8"
    assert steepest_point(1, 8) is None and steepest_point(14, 1) is None
    for b, r in [(14, 8), (20, 5), (2, 2), (20, 10), (5, 3)]:
        grid = np.linspace(0, 1, 100001)
        slope = np.diff(1 - (1 - grid**r) ** b)
        assert abs(steepest_point(b, r) - grid[np.argmax(slope)]) < 1e-4
    # 滑块范围里 b、r 都不小于 2 时，近似阈值比最陡的点大 0.005 到 0.130，两头各钉一个点
    gaps = sorted((lsh_threshold(b, r) - steepest_point(b, r), b, r) for b in range(2, 21) for r in range(2, 11))
    assert gaps[0][0] > 0
    assert (f"{gaps[0][0]:.3f}", gaps[0][1:]) == ("0.005", (2, 10))
    assert (f"{gaps[-1][0]:.3f}", gaps[-1][1:]) == ("0.130", (3, 2))


def test_error_rates_at_half_and_ninety_percent():
    fp, fn = error_rates(14, 8)
    assert fp == candidate_probability(0.5, 14, 8)
    assert fn == pytest.approx(3.7780e-4, rel=1e-4)
    assert error_rates(20, 1)[1] == pytest.approx(1e-20, rel=1e-9)  # 直接算，不是 1 减去候选概率
    assert error_rates(14, 8, lo=0.6, hi=0.8) == (candidate_probability(0.6, 14, 8), (1 - 0.8**8) ** 14)


def test_near_duplicates_verifies_the_candidates():
    base = words("w", 0, 200)
    texts = [
        base,
        words("w", 0, 199) + " changed",                      # 只改最后一个词：J = 195/197
        words("v", 0, 200),                                   # 毫不相干
        words("w", 0, 100) + " " + words("u", 100, 200),      # 前一半相同：J = 96/296
    ]
    assert near_duplicates(texts, 14, 8, 0.75) == [(0, 1)]
    # b = 20、r = 1 时阈值只有 0.05，第 0、3 篇也会成为候选，验证把它去掉
    assert (0, 3) in lsh_candidates([minhash_signature(shingles(x), 20) for x in texts], 20, 1)
    assert near_duplicates(texts, 20, 1, 0.75) == [(0, 1)]
    assert near_duplicates(texts, 20, 1, 0.3) == [(0, 1), (0, 3), (1, 3)]
    # 「不低于 t」：0 和 3、1 和 3 的 Jaccard 都正好是 96/296，t 取它时留下，比它大一点就去掉
    assert near_duplicates(texts, 20, 1, 96 / 296) == [(0, 1), (0, 3), (1, 3)]
    assert near_duplicates(texts, 20, 1, 96 / 296 + 1e-9) == [(0, 1)]
    # n 用到了：按单个词算，0 和 3 的 Jaccard 是 100/300，过了 0.33；按 5 个词算是 96/296，没过
    assert near_duplicates(texts, 20, 1, 0.33, n=1) == [(0, 1), (0, 3), (1, 3)]
    assert near_duplicates(texts, 20, 1, 0.33) == [(0, 1)]
    # seed 用到了：b = 1、r = 2 时只前一半相同的一对成为候选的概率约 0.1，换种子结果就变（固定种子）
    assert near_duplicates(texts, 1, 2, 0.3) == [(0, 1), (0, 3), (1, 3)]
    assert near_duplicates(texts, 1, 2, 0.3, seed=1) == [(0, 1)]
    # 比 n 个词还短的文档没有 shingle，签名没法算：报错，不是 NumPy 的空数组错
    with pytest.raises(ValueError, match="fewer than n words"):
        near_duplicates(["a b c", "a b c d e f"], 2, 2, 0.5)


def test_fmt_p_matches_the_figure():
    assert [fmt_p(x) for x in (0, 1, 0.0533221, 0.001, 9.7656e-4, 1e-20)] == ["0", "1.00", "0.0533", "0.00100", "9.77×10⁻⁴", "1.00×10⁻²⁰"]
    with pytest.raises(ValueError):
        fmt_p(1.5)
    with pytest.raises(ValueError):
        fmt_p(-1e-9)


def test_figure_readouts_match_the_typescript_twin():
    assert figure_readouts(14, 8, 0.75) == {"k": "112", "thr": "0.719", "steep": "0.708", "cut": "0.772", "fp": "0.0533", "fn": "3.78×10⁻⁴"}
    rows = {
        (1, 1, 0.75): ["1", "1.000", None, "0.750", "0.500", "0.100"],
        (20, 1, 0.75): ["20", "0.050", None, "1.00", "1.00", "1.00×10⁻²⁰"],
        (1, 10, 0.75): ["10", "1.000", None, "0.0563", "9.77×10⁻⁴", "0.651"],
        (20, 10, 0.75): ["200", "0.741", "0.734", "0.686", "0.0194", "1.89×10⁻⁴"],
        (20, 5, 0.75): ["100", "0.549", "0.526", "0.996", "0.470", "1.76×10⁻⁸"],
        (2, 2, 0.55): ["4", "0.707", "0.577", "0.513", "0.438", "0.0361"],
    }
    for (b, r, t), want in rows.items():
        assert list(figure_readouts(b, r, t).values()) == want
    assert figure_readouts(14, 8, 0.55)["cut"] == "0.111"
    assert figure_readouts(14, 8, 0.85)["cut"] == "0.988"
    # 正好一半的三处（1/16、0.5⁵、0.75²）：照 JS 进位，不取偶数
    assert figure_readouts(16, 1, 0.75)["thr"] == "0.063"
    assert figure_readouts(1, 5, 0.75)["fp"] == "0.0313"
    assert figure_readouts(1, 2, 0.75)["cut"] == "0.563"
