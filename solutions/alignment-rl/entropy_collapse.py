"""熵塌缩相关的几段代码（PyTorch）：clip 给新概率留的上下界、从 logits 算 token 熵、逐 token 的协方差项和 Clip-Cov 挑 token。"""

import torch


# @region:main
def clip_bounds(p_old, eps_low=0.2, eps_high=0.28):
    # p_old: 采样时这个 token 的概率
    # @step:1 clip 换成概率：A > 0 时 p_new 超过上界、A < 0 时低于下界，这个 token 就没有梯度
    upper = ((1 + eps_high) * p_old).clamp(max=1)  # @hl:high
    lower = (1 - eps_low) * p_old  # @hl:low
    # 💡 上界是 p_old 的倍数：0.01 的 token 最多升到 0.0128，0.9 的 token 等于不限
    return lower, upper


def token_entropy(logits):
    # logits: (..., V)
    # @step:2 token 熵 H = −Σ p log p：先转成 float32，再用 log_softmax 一步算出 log p
    logp = torch.log_softmax(logits.float(), dim=-1)
    # ⚠️ 被屏蔽成 −inf 的 logit：p = 0、log p = −inf，0 乘上 −inf 是 nan，按 0·log 0 = 0 处理；这只保证前向，要对熵反传时，屏蔽用 torch.finfo(logits.dtype).min 这样有限的负数代替 −inf（bf16 的 logits 不能用 float32 的最小值，会变回 −inf）
    return -(logp.exp() * logp).nan_to_num(0.0).sum(-1)


def token_cov(logp, adv, mask):
    # logp: (N, T) 采样到的 token 的 log-prob；adv: (N,) 每条回答的优势；mask: (N, T)
    # @step:3 逐 token 的协方差项：log π 和优势各自减去有效 token 上的均值，再相乘
    a = adv.unsqueeze(-1).expand_as(logp)
    n = mask.sum()
    lp_c = logp - (logp * mask).sum() / n
    a_c = a - (a * mask).sum() / n
    # 💡 这一项为正的 token（概率高、优势为正，或者概率低、优势为负）在拉低熵；它在有效 token 上的平均就是协方差
    return lp_c * a_c * mask


def clip_cov_keep(cov, mask, ratio=2e-4, low=1.0, high=5.0, generator=None):
    # @step:4 Clip-Cov：在协方差项落在 [low, high] 的 token 里随机挑出 ratio 乘上有效 token 总数那么多个，这一步不让它们产生梯度
    cand = (mask > 0) & (cov >= low) & (cov <= high)
    k = min(int(ratio * mask.sum().item()), int(cand.sum().item()))
    idx = cand.flatten().nonzero().squeeze(-1)
    pick = idx[torch.randperm(idx.numel(), generator=generator)[:k]]
    keep = torch.ones(cov.numel(), dtype=torch.bool, device=cov.device)
    keep[pick] = False
    # ⚠️ 挑中的 token 只是不参与这一次的梯度（loss 乘上 keep），不是从数据里删掉；k 不能超过候选的个数
    return keep.view_as(cov)
# @endregion
