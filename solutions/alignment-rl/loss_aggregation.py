"""loss 的几种聚合方式（PyTorch）：每个 token 的 loss 怎么汇总成一个数。每个 token 拿到的权重，就是汇总结果对它的导数。"""

import torch


# @region:main
def sample_mean(per_token, mask):
    # per_token / mask: (Q, G, T)：Q 道题、每题 G 个回答、每个回答最多 T 个 token；per_token 已经乘上了优势
    # @step:1 GRPO：先在每条回答内按长度平均，再对所有回答平均；token 的权重是 1/(Q·G·|o_i|)
    return ((per_token * mask).sum(-1) / mask.sum(-1)).mean()  # @hl:seq


def prompt_mean(per_token, mask):
    # @step:2 DAPO 的公式：同一道题的所有 token 一起平均，再对题平均；权重是 1/(Q·Σ_j |o_j|)
    return ((per_token * mask).sum((1, 2)) / mask.sum((1, 2))).mean()  # @hl:token


def batch_token_mean(per_token, mask):
    # 💡 很多实现（包括 grpo_variants 里的 dapo_loss）直接对传入的整个 batch 的 token 平均：只有一道题、或各题回答总长度相同时和 prompt_mean 一样，否则回答总长度越长的题权重越大
    return (per_token * mask).sum() / mask.sum()


def constant_norm(per_token, mask, max_len):
    # @step:3 Dr. GRPO：回答内求和，除以常数 L_max，再对所有回答平均；权重是 1/(Q·G·L_max)，和长度无关
    # ⚠️ 别的常数也行，只是梯度的范数不同；不能除以 batch 里实际的最大长度，那样又和长度有关了
    return ((per_token * mask).sum(-1) / max_len).mean()  # @hl:const


def balanced_mean(per_token, mask, adv):
    # adv: (Q, G)，每条回答的优势
    # @step:4 Balanced Aggregation：正、负样本各自在 token 上平均，再按它们在组里的个数占比 k/G、(G − k)/G 加权
    G = adv.shape[1]
    total = 0
    for side in (adv > 0, adv < 0):
        m = mask * side.unsqueeze(-1)
        # ⚠️ 一组里没有正样本（或没有负样本）时这一侧没有 token，分母要防 0；它的占比也是 0，这一项不起作用
        mean = (per_token * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)
        total = total + side.sum(1) / G * mean
    return total.mean()
# @endregion
