"""训推不一致的修正（PyTorch）：训推比值、token 级和序列级的 TIS 与 mask 权重，以及把权重乘进 PPO 式的 loss。"""

import torch


# @region:main
def mismatch_log_ratio(logp_train, logp_infer, mask):
    # logp_train: (N, T) trainer 在采样时的权重上重算的 log-prob；logp_infer: (N, T) 推理引擎采样时返回的 log-prob
    # @step:1 训推比值 ρ_t = π_train(y_t) / π_infer(y_t)：在 log 空间相减，padding 记成 0（ρ = 1）
    # ⚠️ 这个比值只当权重用，要 detach：梯度只从 loss 里的 log π_θ 走
    return torch.where(mask.bool(), logp_train - logp_infer, 0.0).detach()  # @hl:rho


def token_tis(log_rho, mask, c):
    # @step:2 token 级 TIS：每个 token 的权重截到 C，比值再大也只乘上 C
    return log_rho.exp().clamp(max=c) * mask  # @hl:tis


def token_mask(log_rho, mask, low, high):
    # @step:3 token 级 mask：比值落在 [low, high] 之外的 token 权重置 0，这一步不产生梯度
    rho = log_rho.exp()
    keep = (rho >= low) & (rho <= high)
    # 💡 TIS 把出界的 token 截到 C 以后照样更新，mask 直接丢掉；IcePop 用的区间是 [0.5, 5]
    return torch.where(keep, rho, 0.0) * mask  # @hl:mask


def seq_weights(log_rho, c):
    # @step:4 序列级：整条回答的比值是各 token 比值之积，在 log 空间求和（padding 的 log ρ 已经是 0），留成 (N, 1)
    rho_seq = log_rho.sum(-1, keepdim=True).exp()  # @hl:seq
    # ⚠️ 几千个 token 连乘，比值很容易离 1 很远、方差很大：只截到 C（TIS），或者超过 C 就整条丢掉（mask）
    return rho_seq.clamp(max=c), torch.where(rho_seq <= c, rho_seq, 0.0)


def corrected_pg_loss(logp, logp_old, adv, weight, mask, eps=0.2):
    # logp: (N, T) 当前策略的 log-prob（要梯度）；logp_old: trainer 在采样时的权重上的 log-prob；adv: (N,)
    # weight: (N, T) 的 token 级权重，或 (N, 1) 的序列级权重
    # @step:5 policy lag 交给 PPO 的比值 r_t 和 clip，训推的权重乘在外面
    r = torch.where(mask.bool(), logp - logp_old, 0.0).exp()  # @hl:lag
    a = adv.unsqueeze(-1)
    obj = torch.min(r * a, r.clamp(1 - eps, 1 + eps) * a)
    # 💡 weight 全是 1 时就是不修正、整个 batch 按 token 平均的 PPO 目标：除以的是整个 batch 的 token 数，不是每条回答各自的长度
    return -(weight * obj * mask).sum() / mask.sum()
# @endregion
