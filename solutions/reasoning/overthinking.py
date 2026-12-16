"""三种长度奖励：Kimi k1.5 的组内长度奖励（2501.12599）、L1 的目标长度惩罚（2503.04697）、DAPO 的软超长惩罚（2503.14476），PyTorch。"""
import torch

from grpo_variants import overlong_penalty


# @region:main
def kimi_length_reward(lengths, correct):
    # @step:1 一组回答按组内最短、最长归一化：λ = 0.5 − (len − min) / (max − min)，最短的 0.5，最长的 −0.5
    lo, hi = lengths.min(), lengths.max()
    if hi == lo:
        # ⚠️ 一组回答一样长时分母是 0，论文规定这时长度奖励全为 0
        return torch.zeros(lengths.shape)
    lam = 0.5 - (lengths - lo) / (hi - lo)
    # @step:2 答对的拿 λ；答错的拿 min(0, λ)：短的错答不加分，长的错答照样扣
    return torch.where(correct, lam, lam.clamp(max=0))  # @hl:kimi


def l1_exact_reward(lengths, correct, target, alpha=0.0003):
    # @step:3 L1-Exact：答对得 1，再按和目标长度 N 的差扣 α |N − ℓ|（ℓ 是回答长度 lengths）
    return correct.float() - alpha * (target - lengths).abs()  # @hl:l1


def dapo_length_reward(lengths, max_len=20480, cache=4096):
    # @step:4 DAPO 的软超长惩罚：直接复用 grpo_variants 的 overlong_penalty
    # 💡 它只看长度、不看对错，加在对错的奖励上；长度不超过 L_max − L_cache 时不扣分
    return overlong_penalty(lengths, max_len, cache)  # @hl:dapo
# @endregion
