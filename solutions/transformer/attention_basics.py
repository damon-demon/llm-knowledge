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


def attention_weights(q, k, mask=None):
    # @step:3 打分、缩放、mask，再 softmax
    # q: (..., T, d)；k: (..., S, d)；mask: (T, S) 的 bool，可广播
    d = q.shape[-1]
    # 💡 为什么除以 √d：q、k 各分量独立、零均值、单位方差时，q·k 的方差是 d
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(d)  # (..., T, S) @hl:scale
    if mask is not None:
        # ⚠️ mask 要在 softmax 之前加（填 −∞）。softmax 之后再把权重置 0，每行的和就不是 1，分母里还混进了未来位置
        scores = np.where(mask, scores, -np.inf)  # @hl:mask
    return stable_softmax(scores)


def sdpa(q, k, v, mask=None):
    # @step:4 按权重对 V 求和
    return attention_weights(q, k, mask) @ v  # (..., T, d_v)
# @endregion
