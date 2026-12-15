"""Gated attention：在多头 SDPA 的输出上乘一个由当前 token 算出的 sigmoid 门，再做输出投影。"""

import numpy as np

from attention_basics import causal_mask, sdpa


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# @region:main
def gated_attention(x, Wq, Wk, Wv, Wg, Wo, n_heads, causal=True):
    # x: (T, D)，已经过 pre-norm；Wq, Wk, Wv, Wo: (D, D)
    # Wg: (D, H) 是 head-wise 门（每个 head 一个标量）；(D, D) 是 elementwise 门（每一维一个）
    T, D = x.shape
    H, dh = n_heads, D // n_heads
    # @step:1 投影，拆成 H 个 head
    split = lambda t: t.reshape(T, H, dh).transpose(1, 0, 2)  # (T, D) → (H, T, dh)
    q, k, v = split(x @ Wq), split(x @ Wk), split(x @ Wv)
    # @step:2 标准的 SDPA（attention-basics 里的实现）
    o = sdpa(q, k, v, causal_mask(T) if causal else None)  # (H, T, dh)
    # @step:3 门：由 query 所在 token 的 x_t 算出，取值 (0, 1)
    # 💡 门值大多接近 0（原论文的观察）：head 可以对某些 query 直接「不输出」，不再需要把注意力倒向首 token
    g = sigmoid(x @ Wg)  # (T, H) 或 (T, D) @hl:gate
    # ⚠️ 门乘在 SDPA 的输出上、按 query 的位置 t 取值；乘在 v 上就变成按 key 的位置取值，是另一种（效果更差的）门
    o = o * g.reshape(T, H, -1).transpose(1, 0, 2)  # (H, T, dh)：(H, T, 1) 时广播到 dh 维 @hl:gate
    # @step:4 拼回 (T, D)，再做输出投影 W_O
    return o.transpose(1, 0, 2).reshape(T, D) @ Wo
# @endregion
