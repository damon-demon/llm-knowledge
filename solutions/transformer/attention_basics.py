"""缩放点积 attention（SDPA）+ causal mask + 数值稳定的 softmax，用 NumPy 写。"""

import numpy as np


# @region:main
def stable_softmax(x, axis=-1):
    # @step:1 数值稳定的 softmax：先减去每行的最大值
    # ⚠️ 不减最大值时，logit 超过约 88.7（FP32）或 11.1（FP16）`exp` 就溢出成 inf，inf / inf 得到 NaN
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def causal_mask(T, S=None):
    # @step:2 causal mask：形状 (T, S)，True 表示可以看
    S = T if S is None else S
    # ⚠️ T 个 query 是最后 T 个位置（带 KV cache 时 S > T），对角线要右移 S − T。PyTorch 的 `is_causal=True` 按左上角对齐，T ≠ S 时结果不一样
    return np.tril(np.ones((T, S), dtype=bool), k=S - T)  # @hl:mask


def attention_weights(q, k, mask=None, qk_norm=False):
    # @step:3 打分、缩放、mask，再 softmax
    # q: (..., T, d)；k: (..., S, d)；mask: (T, S) 的 bool，可广播
    d = q.shape[-1]
    if qk_norm:
        # 💡 QK-norm（见 qk-norm 页）：每个 head 的 q、k 各做一次 RMSNorm，放在 RoPE 之前；之后 |q·k| / √d 不超过 √d
        q, k = rms_norm(q), rms_norm(k)
    # 💡 为什么除以 √d：q、k 各分量独立、零均值、单位方差时，q·k 的方差是 d
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(d)  # (..., T, S) @hl:scale
    if mask is not None:
        # ⚠️ mask 要在 softmax 之前加（填 −∞）。softmax 之后再把权重置 0，每行的和就不是 1，分母里还混进了未来位置
        scores = np.where(mask, scores, -np.inf)  # @hl:mask
    return stable_softmax(scores)


def sdpa(q, k, v, mask=None, qk_norm=False):
    # @step:4 按权重对 V 求和
    return attention_weights(q, k, mask, qk_norm) @ v  # (..., T, d_v)
# @endregion


# @region:qknorm
def rms_norm(x, weight=None, eps=1e-6):
    # 沿最后一维（head 维度）做 RMSNorm：除以 √(mean(x²) + ε)，每个向量的 RMS 变成 1，长度变成 √d
    # ⚠️ 对每个 token 的 q（或 k）沿 head 维度各自归一化。沿序列方向（token 维度）做，前面位置的 q 就依赖后面的 token，破坏 causal
    x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)  # @hl:norm
    # 💡 可学习的逐维 scale（形状 (d,)）：不带它时 |q·k| / √d ≤ √d；带上它，attention 的温度变成一个显式的、可学习的参数
    return x if weight is None else x * weight
# @endregion
