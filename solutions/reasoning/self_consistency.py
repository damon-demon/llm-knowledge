"""self-consistency 的投票：等价答案归并、多数投票、加权投票、F2R 的停止规则，以及按 (p, q, N) 精确计算投票准确率（纯 Python）。"""

from math import comb

from rlvr import is_equiv


# @region:main
def group_answers(answers):
    # @step:1 归并：rlvr 的 is_equiv 判为等价的答案（0.5 和 \frac{1}{2}）算同一组，组按第一次出现的顺序排
    groups = []  # 每组是 [代表答案, 出现的下标]
    for i, a in enumerate(answers):
        if a is None:  # 没取到答案的采样不投票
            continue
        for g in groups:
            if is_equiv(a, g[0]):
                g[1].append(i)
                break
        else:
            groups.append([a, [i]])
    return groups


def majority_vote(answers):
    # @step:2 多数投票：票数最多的组；平票时先出现的赢
    groups = group_answers(answers)
    if not groups:
        return None
    # 💡 max 遇到并列时返回第一个，组又是按第一次出现排的，所以「先出现的赢」不用另写
    return max(groups, key=lambda g: len(g[1]))[0]


def weighted_vote(answers, weights):
    # @step:3 加权投票：每条的权重（RM 分数、置信度）按组加起来，取合计最大的组
    groups = group_answers(answers)
    if not groups:
        return None
    return max(groups, key=lambda g: sum(weights[i] for i in g[1]))[0]


def f2r(sample, max_samples=64):
    # @step:4 F2R：一条一条采，某个答案第二次出现就停，返回它和用掉的条数
    seen = []
    for t in range(1, max_samples + 1):
        a = sample()
        if a is not None and any(b is not None and is_equiv(a, b) for b in seen):
            return a, t
        seen.append(a)
    # ⚠️ 答案很分散时可能一直不重复，要有上限；到上限时退回对已有样本做多数投票
    return majority_vote(seen), max_samples


def pass_at_n(p, n):
    # @step:5 对照：N 条里至少一条对的概率，有完美验证器时能拿到的上限
    return 1 - (1 - p) ** n  # @hl:cover


def vote_accuracy(p, q, n):
    # @step:6 精确的投票准确率：正确答案的概率 p，同一个错误答案的概率 q，其余每次都是只出现一次的答案
    r = 1 - p - q
    acc = 0.0
    for c in range(1, n + 1):
        for w in range(n - c + 1):
            s = n - c - w
            top = max(c, w, 1 if s > 0 else 0)
            if c < top:
                continue
            # 💡 k 个答案并列第一时随机挑，挑中正确答案的概率是 1/k；各次采样独立同分布时，这和「先出现的赢」准确率一样
            k = 1 + (w == top) + (s if top == 1 else 0)
            acc += comb(n, c) * comb(n - c, w) * p**c * q**w * r**s / k  # @hl:vote
    return acc
# @endregion
