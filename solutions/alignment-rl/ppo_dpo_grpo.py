"""DPO 的 loss、GRPO 的组内优势和 clip loss（PyTorch）。"""

import torch
import torch.nn.functional as F


# @region:main
def sequence_logprob(logits, labels, mask):
    # logits: (B, T, V)；labels: (B, T)；mask: (B, T)，回答部分为 1，prompt 和 padding 为 0
    labels = labels.masked_fill(mask == 0, 0)  # HF 风格的 -100 padding 不能直接拿去 gather
    # ⚠️ logits[:, t] 预测的是第 t + 1 个 token：调用前 labels 和 mask 要一起左移一位（labels = ids[:, 1:]，mask = response_mask[:, 1:]，logits 去掉最后一位）
    logp = torch.log_softmax(logits.float(), dim=-1)
    token_logp = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)  # (B, T)
    return (token_logp * mask).sum(-1)  # (B,)：整条回答的 log π(y|x)


def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.1):
    # 四个输入都是 (B,) 的序列 log-prob；ref_* 来自冻结的 reference model，不带梯度
    # @step:1 隐式 reward：β · log(π_θ / π_ref)
    chosen = beta * (pi_chosen - ref_chosen)  # @hl:reward
    rejected = beta * (pi_rejected - ref_rejected)  # @hl:reward
    # @step:2 Bradley-Terry：让 chosen 的隐式 reward 高于 rejected
    # 💡 用 `logsigmoid`，不要写成 `log(sigmoid(·))`：差值很负时后者会下溢成 log 0
    loss = -F.logsigmoid(chosen - rejected).mean()
    return loss, chosen.detach(), rejected.detach()


def grpo_advantages(rewards, eps=1e-6):
    # rewards: (Q, G)，每道题采样 G 个回答
    # @step:3 组内标准化：同一题的 G 个回答互为 baseline，不需要 value model
    mean = rewards.mean(dim=1, keepdim=True)  # @hl:value
    std = rewards.std(dim=1, keepdim=True)
    # ⚠️ 一组全对或全错时 std = 0、优势全是 0：这组没有来自奖励的梯度，DAPO 的 dynamic sampling 会把它过滤掉
    return (rewards - mean) / (std + eps)  # (Q, G)


def grpo_loss(logp, old_logp, ref_logp, adv, mask, clip_eps=0.2, beta=0.04):
    # logp / old_logp / ref_logp: (N, T) 每个 token 的 log-prob；adv: (N,) 每条回答一个优势；mask: (N, T)
    # @step:4 PPO 式 clip：ratio 越过 1 ± ε 且方向有利时，不再给梯度
    ratio = torch.exp(logp - old_logp)
    a = adv.unsqueeze(-1)  # 一条回答的所有 token 共享同一个优势
    surrogate = torch.min(ratio * a, ratio.clamp(1 - clip_eps, 1 + clip_eps) * a)
    # @step:5 KL 直接加进 loss，用 k3 估计：π_ref/π − log(π_ref/π) − 1，恒 ≥ 0
    log_r = ref_logp - logp
    kl = torch.exp(log_r) - log_r - 1  # @hl:reference
    per_token = -(surrogate - beta * kl)
    # 💡 原版 GRPO 先在每条回答内按长度平均、再对回答平均；DAPO 改成整组 token 一起平均，Dr. GRPO 去掉了按长度归一化
    return ((per_token * mask).sum(-1) / mask.sum(-1)).mean()
# @endregion
