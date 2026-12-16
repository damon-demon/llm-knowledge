"""KL 估计器（PyTorch）：k1、k2、k3，小词表上的精确统计，以及 KL 放进 loss 或 reward 时的梯度。"""

import torch


# @region:main
def token_logps(logits, ref_logits, tokens):
    # logits / ref_logits: (..., V)；tokens: (...)，取出采样到的 token 在 π_θ 和 π_ref 下的 log-prob
    logp = torch.log_softmax(logits, -1).gather(-1, tokens[..., None]).squeeze(-1)
    ref = torch.log_softmax(ref_logits, -1).gather(-1, tokens[..., None]).squeeze(-1)
    return logp, ref.detach()  # reference 冻结，不带梯度


def kl_estimators(logp, ref_logp):
    # logp / ref_logp: 采样到的 token 在 π_θ 和 π_ref 下的 log-prob，形状相同；token 从 π_θ 采样
    # @step:1 记 x = log(π_ref/π_θ)：k1 = −x，k2 = x²/2，k3 = eˣ − x − 1
    x = ref_logp - logp
    # 💡 k1 就是 log(π_θ/π_ref)：期望正好是 KL[π_θ‖π_ref]，但单个样本可正可负，方差大
    k1 = -x  # @hl:k1
    k2 = 0.5 * x**2  # @hl:k2
    # ⚠️ k3 = k1 + (eˣ − 1)，后一项在 π_θ 下期望为 0；π_ref 远大于 π_θ 的 token 上 eˣ 很大，一个 token 就能主导整批的 loss
    k3 = torch.expm1(x) - x  # @hl:k3
    return k1, k2, k3


def exact_stats(p, q):
    # @step:2 小词表上按 π_θ 精确求期望：p = π_θ、q = π_ref，都是 (V,) 的概率
    kl = (p * (p.log() - q.log())).sum()  # KL[π_θ‖π_ref]，RLHF 要惩罚的 reverse KL
    fkl = (q * (q.log() - p.log())).sum()  # KL[π_ref‖π_θ]，forward KL
    stats = {}
    for name, k in zip(("k1", "k2", "k3"), kl_estimators(p.log(), q.log())):
        mean = (p * k).sum()
        stats[name] = (mean, (p * (k - mean) ** 2).sum().sqrt())  # 均值、单个样本的标准差
    return kl, fkl, stats


def kl_as_loss(logits, ref_logits, tokens, which="k3"):
    # @step:3 KL 当 loss（GRPO 的做法）：在采样到的 token 上算估计量，平均后直接反传
    # ⚠️ 值无偏不等于梯度对（采样策略就是 π_θ、把 y 当成一个动作时）：k1 的期望梯度是 0，k2 给出 ∇KL[π_θ‖π_ref]，k3 给出的是 forward KL 的梯度；序列上按 token 求和会漏掉后面 token 的 KL
    k = dict(zip(("k1", "k2", "k3"), kl_estimators(*token_logps(logits, ref_logits, tokens))))[which]
    return k.mean()


def kl_in_reward(logits, ref_logits, tokens):
    # @step:4 KL 放进 reward（PPO 的做法）：k1 当成不带梯度的惩罚，乘上 log π 走策略梯度
    logp, ref = token_logps(logits, ref_logits, tokens)
    penalty = (logp - ref).detach()
    # 💡 期望梯度 E[(log π_θ − log π_ref)·∇log π_θ] 正好是 ∇KL[π_θ‖π_ref]；序列上还要把后面 token 的惩罚也算进回报
    return (penalty * logp).mean()
# @endregion
