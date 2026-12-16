"""GRPO 的几个变体（PyTorch）：RLOO 和 Dr. GRPO 的优势，DAPO 的 dynamic sampling、超长惩罚和 loss，GSPO 和 CISPO 的 loss。"""

import torch


# @region:main
def rloo_advantages(rewards):
    # rewards: (Q, G)，每道题采样 G 个回答，G ≥ 2
    # @step:1 RLOO：baseline 是同一组里其余 G − 1 个回答的平均分，不除以 std
    G = rewards.shape[1]
    baseline = (rewards.sum(dim=1, keepdim=True) - rewards) / (G - 1)  # @hl:base
    # 💡 展开就是 G/(G − 1) 乘上 (r_i − mean)，和只减均值的优势只差一个常数倍
    return rewards - baseline


def dr_grpo_advantages(rewards):
    # @step:2 Dr. GRPO：只减组内均值，不除以 std
    # ⚠️ 除以 std 会放大 std 小的题（几乎全对或几乎全错的题），论文把它叫作题目难度上的偏差
    return rewards - rewards.mean(dim=1, keepdim=True)  # @hl:std


def keep_groups(rewards):
    # @step:3 DAPO 的 dynamic sampling：一组全对或全错时优势全是 0，这组不进 batch，继续采样直到 batch 填满；传入的是对错的奖励，在加超长惩罚之前过滤
    return rewards.max(dim=1).values > rewards.min(dim=1).values


def overlong_penalty(lengths, max_len=20480, cache=4096):
    # @step:4 超长惩罚：长度超过 max_len − cache 以后线性扣分，到 max_len 扣到 −1；加在对错的奖励上
    over = (lengths - (max_len - cache)).clamp(min=0)
    return -(over / cache).clamp(max=1)


def dapo_loss(logp, old_logp, adv, mask, eps_low=0.2, eps_high=0.28):
    # logp / old_logp / mask: (N, T)；adv: (N,)，一条回答的 token 共享优势；DAPO 不加 KL 项
    # @step:5 clip-higher：上界放宽到 1 + ε_high，下界不变
    ratio = torch.exp(logp - old_logp)
    a = adv.unsqueeze(-1)
    obj = torch.min(ratio * a, ratio.clamp(1 - eps_low, 1 + eps_high) * a)  # @hl:clip
    # @step:6 token 级平均：传入的所有回答的 token 一起平均，长回答的 token 不再被它自己的长度稀释（DAPO 的式子按一道题写；一次传入多道题时，就是整个 batch 的 token 一起平均）
    return -(obj * mask).sum() / mask.sum()  # @hl:agg


def gspo_ratio(logp, old_logp, mask):
    # @step:7 GSPO：序列级的比值 s_i = (π_θ(y_i) / π_old(y_i))^(1/|y_i|)，就是 token 比值的几何平均
    return torch.exp(((logp - old_logp) * mask).sum(-1) / mask.sum(-1))  # @hl:ratio


def gspo_loss(logp, old_logp, adv, mask, eps_low=3e-4, eps_high=4e-4):
    # ⚠️ 几何平均以后 s_i 离 1 很近，clip 范围也要跟着缩小：论文用 3e-4 和 4e-4，GRPO 默认 0.2（论文对照的 GRPO 用 0.2 和 0.27）
    s = gspo_ratio(logp, old_logp, mask)
    obj = torch.min(s * adv, s.clamp(1 - eps_low, 1 + eps_high) * adv)  # @hl:clip
    return -obj.mean()


def cispo_loss(logp, old_logp, adv, mask, eps_high):
    # @step:8 CISPO：clip 的是重要性权重本身，再 detach；每个 token 都保留 log π 的梯度
    w = torch.exp(logp - old_logp).clamp(max=1 + eps_high).detach()  # @hl:clip
    # 💡 PPO 和 DAPO 里被 clip 掉的 token 梯度是 0，这里只是权重被截到 1 + ε_high；A < 0、比值大于 1 + ε_high 时 PPO 不 clip，这里照样截；没有下界
    return -(w * adv.unsqueeze(-1) * logp * mask).sum() / mask.sum()  # @hl:agg
# @endregion
