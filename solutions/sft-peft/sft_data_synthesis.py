"""拒绝采样留下多少数据（sft-data-synthesis 的手撕）：每道题采 k 个回答，留下答对的，期望按二项分布精确算，没有随机数。

图的 TypeScript 孪生是 src/lib/rejection-sampling.ts，figure_readouts 和它的 rsReadouts 逐个对上。
"""
import math

EXTRA = 2  # 补采：第一轮一条都没留下的题再采 EXTRA * k 个


def _check_p(p):
    if not 0 <= p <= 1:
        raise ValueError(f'pass rate {p} must be in [0, 1]')


def _check_n(n, name):
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f'{name} = {n} must be a non-negative integer')


def power(x, n):
    """x 的 n 次方，按循环乘出来，和 TypeScript 孪生的每一步一样"""
    _check_n(n, 'n')
    r = 1.0
    for _ in range(n):
        r *= x
    return r


def band(p):
    """易：p >= 0.5；中：0.1 <= p < 0.5；难：p < 0.1"""
    _check_p(p)
    if p >= 0.5:
        return 'easy'
    if p >= 0.1:
        return 'mid'
    return 'hard'


# @region:main
def keep_prob(p, n):
    # @step:1 采 n 个回答、留下样本的概率，n 个都答错的概率是 (1-p)^n
    _check_p(p)
    # ⚠️ 留下的是答对的，要的是不全错，不是 p^n（n 个全对），也不是 1-p^n
    return 1 - power(1 - p, n)  # @hl:keep


def capped_mean(p, n, cap=None):
    # @step:2 答对的个数 X 服从二项分布，每道题最多留 cap 条时留下的条数的期望 E[min(X, cap)]
    _check_p(p)
    _check_n(n, 'n')
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError(f'cap = {cap} must be a positive integer or None')
    if cap is None or cap >= n:
        return n * p
    q, cdf, total = 1 - p, 0.0, 0.0
    # 💡 E[min(X, cap)] 是 P(X > j) 对 j = 0 到 cap-1 求和，只用到分布的前 cap 项
    for j in range(cap):
        cdf += math.comb(n, j) * power(p, j) * power(q, n - j)
        total += 1 - cdf  # @hl:cap
    return total


def prompt_stats(p, k, cap=None, resample=False):
    # @step:3 一道题先采 k 个，补采时第一轮一条都没留下的题再采 2k 个
    _check_n(k, 'k')
    extra = EXTRA * k if resample else 0
    miss = power(1 - p, k)
    # ⚠️ 只有第一轮全错的题才补采，所以补采的条数和采样数都要乘上 miss
    kept = capped_mean(p, k, cap) + miss * capped_mean(p, extra, cap)  # @hl:resample
    samples = k + miss * extra  # @hl:budget
    return {'band': band(p), 'base': keep_prob(p, k),
            'keep': keep_prob(p, k + extra), 'kept': kept, 'samples': samples}


def totals(ps, k, cap=None, resample=False):
    # @step:4 各题加起来，难题在保留的样本里的占比是两个期望之比
    rows = [prompt_stats(p, k, cap, resample) for p in ps]
    kept = sum(r['kept'] for r in rows)
    if kept == 0:
        raise ValueError('nothing is kept')
    hard_kept = sum(r['kept'] for r in rows if r['band'] == 'hard')
    return {
        'prompts': sum(r['keep'] for r in rows),
        'hard_prompts': sum(r['keep'] for r in rows if r['band'] == 'hard'),
        'kept': kept,
        'hard_share': hard_kept / kept,  # @hl:hard
        'samples': sum(r['samples'] for r in rows),
    }


def rouge_l(a, b):
    # @step:5 两串词的 ROUGE-L（F 值），按最长公共子序列算
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(a), lcs / len(b)
    return 2 * precision * recall / (precision + recall)


def grow_pool(seeds, candidates, threshold=0.7):
    # @step:6 和池子里每一条的 ROUGE-L 都小于 threshold 才加进去，加进去的也参与后面的比较
    pool = [list(s) for s in seeds]
    for c in candidates:
        if all(rouge_l(c, s) < threshold for s in pool):
            pool.append(list(c))
    return pool
# @endregion


FIG_P = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.07, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02]
FIG_KS = [1, 2, 4, 8, 16, 32, 64]
FIG_CAPS = [1, 2, 4, 8, None]


def figure_readouts(k, cap=None, resample=False):
    """图的五个读数：期望保留一位小数，占比是一位小数的百分数"""
    t = totals(FIG_P, k, cap, resample)
    return {'prompts': f"{t['prompts']:.1f}", 'hard': f"{t['hard_prompts']:.1f}", 'kept': f"{t['kept']:.1f}",
            'share': f"{100 * t['hard_share']:.1f}%", 'samples': f"{t['samples']:.1f}"}
