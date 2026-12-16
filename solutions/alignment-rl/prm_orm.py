"""PRM 的步级标签（Math-Shepherd 式的蒙特卡洛续写）、把每一步的分聚合成整条解答的分、找第一个出错的步骤（纯 Python）。"""


# @region:main
def mc_step_labels(success, n):
    # success[i]：从第 i 步之后续写 n 次，有几次得到正确答案
    # @step:1 硬标签：只要有一次续写答对，这一步就算对
    # ⚠️ 错的一步之后也可能碰巧答对（本页图里的步骤 3 是 1/8），硬标签会把它判成对的
    hard = [1 if s > 0 else 0 for s in success]
    # @step:2 软标签：续写答对的比例
    soft = [s / n for s in success]  # @hl:mc
    return hard, soft


def prm_aggregate(scores, how="min"):
    # scores[i]：PRM 认为第 i 步正确的概率
    # @step:3 聚合成整条解答的分：min、乘积或只看最后一步
    if how == "min":
        return min(scores)  # @hl:agg
    if how == "prod":
        prod = 1.0
        for s in scores:
            prod *= s
        # 💡 乘积随步数变多而变小，对长解答不利；Let's Verify Step by Step 里乘积和 min 的效果只差一点
        return prod
    if how == "last":
        return scores[-1]
    raise ValueError(f"unknown aggregation: {how}")


def first_error(scores, threshold=0.5):
    # @step:4 定位错误：第一个低于阈值的步骤（从 0 起），都不低于阈值时返回 -1
    for i, s in enumerate(scores):
        if s < threshold:
            return i
    return -1
# @endregion
