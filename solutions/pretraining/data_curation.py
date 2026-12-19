"""网页数据的模糊去重（纯 Python + NumPy）：文档切成 n 个词的 shingle 集合、Jaccard 相似度、MinHash 签名、LSH 分段找候选对、
相似度为 s 的一对成为候选的概率，以及先找候选、再按 Jaccard 验证的去重。哈希的系数用 rl-basics 的 mulberry32.py 取，固定种子时结果确定。
candidate_probability、lsh_threshold、steepest_point、error_rates 和 figure_readouts 与 data-curation 页的图（src/lib/lsh-curve.ts）一样。"""

import itertools
import zlib
from decimal import ROUND_HALF_UP, Context, Decimal

import numpy as np

from mulberry32 import mulberry32

_JS3 = Context(prec=3, rounding=ROUND_HALF_UP)


def _js_round3(x):
    """按 x 的精确值留三位有效数字，正好一半时进位，和 JS 的 toPrecision(3)、toExponential(2) 一样（Python 的 % 格式正好一半时取偶数）。"""
    return float(_JS3.plus(Decimal(x)))


def _js_fixed3(x):
    """和 JS 的 toFixed(3) 一样：按精确值留三位小数，正好一半时进位。"""
    return str(Decimal(x).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


P = 2**31 - 1  # 梅森素数，通用哈希 (a·x + c) mod P 的模；a、x 都小于 2³¹，乘积放得进 int64


def shingle_id(shingle):
    """一个 shingle（字符串）对应 [0, P) 里的一个整数。用 CRC32：Python 的 hash() 每次启动换种子，不能用。"""
    return zlib.crc32(shingle.encode("utf-8")) % P


# @region:main
def shingles(text, n=5):
    # @step:1 按空格切词，连续 n 个词是一个 shingle，文档变成 shingle 的集合
    # 💡 是集合不是多重集：同一个 shingle 出现几次都只算一个
    words = text.split()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(a, b):
    # @step:2 两个集合的 Jaccard 相似度：交集的大小除以并集的大小
    return len(a & b) / len(a | b)


def minhash_signature(shingle_set, k, seed=0):
    # @step:3 k 个哈希 h_i(x) = (a_i·x + c_i) mod P，签名的第 i 位是 h_i 在集合上的最小值
    # 💡 哈希若是随机排列，两个集合第 i 位相等的概率正好是 Jaccard 相似度；线性哈希是它的近似
    if not shingle_set:
        raise ValueError("empty shingle set: the document has fewer than n words")
    rng = mulberry32(seed)
    a = np.array([1 + int(rng() * (P - 1)) for _ in range(k)], dtype=np.int64)
    c = np.array([int(rng() * P) for _ in range(k)], dtype=np.int64)
    x = np.array(sorted(shingle_id(s) for s in shingle_set), dtype=np.int64)
    return ((a[:, None] * x[None, :] + c[:, None]) % P).min(axis=1)


def lsh_candidates(signatures, b, r):
    # @step:4 签名切成 b 段、每段 r 位，按（第几段，这一段的 r 个值）分桶，同一个桶里的两篇是候选对
    buckets = {}
    for doc, sig in enumerate(signatures):
        # ⚠️ 签名长度要正好是 b·r，否则有的位没用上、有的段不完整
        if len(sig) != b * r:
            raise ValueError(f"signature length {len(sig)} != b*r = {b * r}")
        for band in range(b):
            key = (band, tuple(int(v) for v in sig[band * r : (band + 1) * r]))
            buckets.setdefault(key, []).append(doc)
    return {p for docs in buckets.values() for p in itertools.combinations(docs, 2)}


def candidate_probability(s, b, r):
    # @step:5 相似度为 s 的一对：一段 r 位全相同的概率 s^r，b 段里有一段全相同的概率
    return 1 - (1 - s**r) ** b  # @hl:prob


def lsh_threshold(b, r):
    # @step:6 近似阈值和曲线最陡的点（拐点）；b = 1 或 r = 1 时曲线不是 S 形，没有拐点
    return (1 / b) ** (1 / r)  # @hl:thr


def steepest_point(b, r):
    if b == 1 or r == 1:
        return None
    return ((r - 1) / (r * b - 1)) ** (1 / r)  # @hl:steep


def error_rates(b, r, lo=0.5, hi=0.9):
    # @step:7 s = lo 低于去重阈值 t，成为候选是假阳性；s = hi 高于 t，没成为候选是假阴性
    fp = candidate_probability(lo, b, r)  # @hl:fp
    fn = (1 - hi**r) ** b  # @hl:fn
    return fp, fn


def near_duplicates(texts, b, r, t, n=5, seed=0):
    # @step:8 先用 LSH 找候选对，再算真正的 Jaccard、只留 ≥ t 的
    # 💡 验证能去掉假阳性，LSH 漏掉的对（假阴性）却找不回来
    sets = [shingles(x, n) for x in texts]
    sigs = [minhash_signature(s, b * r, seed) for s in sets]
    pairs = lsh_candidates(sigs, b, r)
    return sorted((i, j) for i, j in pairs if jaccard(sets[i], sets[j]) >= t)  # @hl:cut
# @endregion


def fmt_p(x):
    """和 lsh-curve.ts 的 lshFmtP 一样：三位有效数字；小于 0.001 的写成 a.bc×10⁻ⁿ，0 写成 0。"""
    if not 0 <= x <= 1:
        raise ValueError(f"probability {x} out of range")
    if x == 0:
        return "0"
    y = _js_round3(x)
    if x >= 0.001:
        return "%#.3g" % y
    m, e = ("%.2e" % y).split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{m}×10{str(int(e)).translate(sup)}"


def figure_readouts(b, r, t):
    """图里的六个读数，和 lsh-curve.ts 的 lshReadouts 一样（字符串）。"""
    steep = steepest_point(b, r)
    fp, fn = error_rates(b, r)
    return {
        "k": str(b * r),
        "thr": _js_fixed3(lsh_threshold(b, r)),
        "steep": None if steep is None else _js_fixed3(steep),
        "cut": fmt_p(candidate_probability(t, b, r)),
        "fp": fmt_p(fp),
        "fn": fmt_p(fn),
    }
