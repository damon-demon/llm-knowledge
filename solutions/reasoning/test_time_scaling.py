"""按难度分配采样预算：有一个完美验证器（任一条对就算对）时，把有限的采样分给多道题，让期望答对的题数最多（纯 Python）。"""


# @region:main
def coverage(ps, ns):
    # ps[i]：第 i 道题单次采样答对的概率；ns[i]：给它几次采样
    # @step:1 期望答对的题数：每道题至少一条对的概率加起来（除以题数就是平均 pass@n）
    return sum(1 - (1 - p) ** n for p, n in zip(ps, ns))


def allocate_budget(ps, budget):
    # @step:2 贪心：每次把下一个样本给边际增益最大的题。已经给了 n 次时，再给一次多出来的是 (1 − p)^n · p
    ns = [0] * len(ps)
    for _ in range(budget):
        gains = [(1 - p) ** n * p for p, n in zip(ps, ns)]
        i = max(range(len(ps)), key=lambda j: gains[j])
        ns[i] += 1
    # 💡 为什么贪心是最优的：每道题的增益随 n 单调变小（1 − (1 − p)^n 是 n 的凹函数），各题又互不影响，所以每一步取最大的增益不会错过更好的分法
    # ⚠️ 真实场景里 p 不知道，要先估计（例如用验证器给一批采样打分；难题的 p 很小，样本少时估得很不准）；估错了，贪心就把预算给错题
    return ns
# @endregion
