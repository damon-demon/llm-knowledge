"""Mixture-of-Recursions（MoR）的前向，PyTorch。
前段、一个走很多遍的循环块、后段，独立的参数只有这三段。每一遍之前 router 给 token 打分，按容量只留下打分最高的 token
（expert choice），而且只在上一遍留下的 token 里挑（层级筛选）；没留下的 token 状态不再变，直接带到后段。
所有 token 每一遍都留下时，就是普通的循环 Transformer（多了 router 的打分乘在循环块的输出上）。"""
import math

import torch


# @region:main
def mor_forward(prelude, block, coda, router, x, capacities):
    # @step:1 x 是一段 (T, d) 的序列；capacities[s] 是第 s + 1 遍留下几个 token，要逐步不增
    T = x.shape[0]
    if any(k > prev for prev, k in zip([T, *capacities], capacities)):
        raise ValueError("capacities 要逐步不增，并且不超过 token 数")
    h = prelude(x)
    alive = torch.ones(T, dtype=torch.bool)  # 上一遍留下的 token
    depth = torch.zeros(T, dtype=torch.long)
    for k in capacities:
        # @step:2 router 给每个 token 打分（sigmoid），在上一遍留下的 token 里取打分最高的 k 个
        g = torch.sigmoid(router(h)).squeeze(-1)
        # ⚠️ 层级筛选：上一遍没留下的 token 打分设成 −∞，退出以后不能回来
        score = torch.where(alive, g, -math.inf)
        idx = score.topk(k).indices.sort().values  # @hl:route
        # @step:3 只把留下的 token 按原来的顺序送进循环块；router 的打分乘在输出上，router 才能从语言模型的损失得到梯度
        # 💡 循环块里的 attention 只在这 k 个 token 之间算，KV 也只为它们存（recursion-wise caching）
        out = h[idx] + g[idx, None] * block(h[idx])  # @hl:shared
        # @step:4 写回留下的 token；没留下的 token 状态不变，直接带到后段
        h = h.index_copy(0, idx, out)  # @hl:exit
        alive = torch.zeros(T, dtype=torch.bool).index_fill(0, idx, True)
        depth = depth + alive.long()
    return coda(h), depth
# @endregion
