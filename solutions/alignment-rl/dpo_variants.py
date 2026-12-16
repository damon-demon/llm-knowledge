"""DPO 的三个变体（PyTorch）：IPO、KTO、SimPO 的 loss。序列 log-prob 复用 ppo_dpo_grpo.py 的 sequence_logprob。"""

import torch
import torch.nn.functional as F

from ppo_dpo_grpo import sequence_logprob


# @region:main
def ipo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, tau=0.25):
    # 四个输入都是 (B,) 的序列 log-prob，和 DPO 一样；ref_* 来自冻结的 reference
    # @step:1 IPO：两个 log-ratio 之差 h 平方回归到 1/(2τ)，不经过 sigmoid
    h = (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)  # @hl:ref
    # ⚠️ 没有 β，τ 起正则的作用：τ 越小目标越远；偏好总是同一边赢时，DPO 会把 h 推向无穷，IPO 停在 1/(2τ)
    return ((h - 1 / (2 * tau)) ** 2).mean()  # @hl:margin


def kto_reference_point(pi_mismatch, ref_mismatch):
    # @step:2 KTO 的参考点 z0：把 batch 里的 prompt 和别的样本的回答错开配对，估计 KL[π_θ‖π_ref]
    # 💡 论文里第 i 个 prompt 配第 i + 1 个回答；估计值截到不小于 0，并且不反传梯度
    return (pi_mismatch - ref_mismatch).mean().clamp(min=0).detach()


def kto_loss(pi_logp, ref_logp, desirable, z0, beta=0.1, lam_d=1.0, lam_u=1.0):
    # pi_logp / ref_logp: (B,) 单条回答的序列 log-prob；desirable: (B,) 的 bool，这条回答是好是坏
    # @step:3 KTO：好的回答要让隐式 reward 高过 z0，坏的要低于 z0，sigmoid 当价值函数
    r = pi_logp - ref_logp  # @hl:ref
    value = torch.where(desirable, lam_d * torch.sigmoid(beta * (r - z0)), lam_u * torch.sigmoid(beta * (z0 - r)))
    lam = torch.where(desirable, torch.full_like(r, lam_d), torch.full_like(r, lam_u))
    return (lam - value).mean()


def average_logprob(logits, labels, mask):
    # @step:4 SimPO：不要 reference，隐式 reward 用 β 乘上按长度平均的 log-prob
    return sequence_logprob(logits, labels, mask) / mask.sum(-1)  # @hl:len


def simpo_loss(avg_chosen, avg_rejected, beta=2.0, gamma=1.0):
    # ⚠️ 不按长度平均，长回答的 log-prob 之和天然更低，隐式 reward 就和长度绑在一起；γ 把 DPO 的曲线右移：chosen 高出 γ 时 loss 才回到 log 2，之后照样往上推
    margin = beta * (avg_chosen - avg_rejected)
    return -F.logsigmoid(margin - gamma).mean()  # @hl:margin
# @endregion
