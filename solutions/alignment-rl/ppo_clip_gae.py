"""PPO 的细节（PyTorch）：带 mask 的 GAE、优势白化、clip 目标（可选 dual-clip）和带 clip 的 value loss。"""

import torch


# @region:main
def gae(rewards, values, mask, gamma=1.0, lam=0.95):
    # rewards / values / mask: (B, T)，只含回答部分；values[:, t] = V(s_t)；mask 有效 token 为 1，右侧 padding 为 0
    # 💡 RLHF 里每个 token 的 reward 是 −β 乘上 KL 的估计，最后一个有效 token 再加上 reward model 的分数
    # @step:1 从后往前递推：δ_t = r_t + γ V(s_{t+1}) − V(s_t)，A_t = δ_t + γλ A_{t+1}
    B, T = rewards.shape
    adv = torch.zeros_like(rewards)
    next_value = rewards.new_zeros(B)
    next_adv = rewards.new_zeros(B)
    for t in reversed(range(T)):
        m = mask[:, t]
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        adv_t = (delta + gamma * lam * next_adv) * m  # @hl:lam
        adv[:, t] = adv_t
        # ⚠️ 乘上 mask：最后一个有效 token 的 V(s_{t+1}) 取 0，不能拿 padding 位置的 value 来自举
        next_value = values[:, t] * m
        next_adv = adv_t
    returns = (adv + values) * mask  # value model 的回归目标（λ-return）
    return adv, returns


def whiten(x, mask, eps=1e-8):
    # @step:2 优势白化：只用有效 token 算均值和方差，padding 位置输出 0
    n = mask.sum()
    mean = (x * mask).sum() / n
    var = (((x - mean) * mask) ** 2).sum() / n
    return (x - mean) * torch.rsqrt(var + eps) * mask


def ppo_clip_loss(logp, old_logp, adv, mask, clip_eps=0.2, dual_clip=None):
    # logp / old_logp / adv / mask: (B, T)；old_logp 是采样时的策略给的 log-prob，不带梯度
    # @step:3 clip 目标：min(ρA, clip(ρ, 1 − ε, 1 + ε)A)，ρ 越过边界且还在朝有利方向走时，梯度为 0
    ratio = torch.exp(logp - old_logp)
    obj = torch.min(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)  # @hl:clip
    if dual_clip is not None:
        # 💡 dual-clip（1912.09729）：A < 0 时 min 取到 ρA，ρ 很大时没有下界；再和 c 乘上 A 取 max，论文里 c = 3
        obj = torch.where(adv < 0, torch.max(obj, dual_clip * adv), obj)  # @hl:dual
    # ⚠️ 对有效 token 求平均：padding 不进分子，也不进分母
    return -(obj * mask).sum() / mask.sum()


def value_loss(values, old_values, returns, mask, clip_eps=0.2):
    # @step:4 value clip：新的 V 离采样时的 V 超过 ε 时，用截断后的值算误差，和不截断的取大的那个
    v_clipped = old_values + (values - old_values).clamp(-clip_eps, clip_eps)
    loss = torch.max((values - returns) ** 2, (v_clipped - returns) ** 2)
    # ⚠️ 取 max 是悲观的：V 离旧值超过 ε、而且截断后的误差更大时（朝回报走、没越过太多），取到截断的一支，梯度为 0；2006.05990 在它的 5 个连续控制环境上发现 value clip 无论阈值取多少都有害
    return 0.5 * (loss * mask).sum() / mask.sum()
# @endregion
