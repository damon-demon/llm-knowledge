"""GQA（grouped-query attention）：H 个 query head 分成 G 组，每组共享一组 K/V。"""

import math

import torch


# @region:main
def gqa_attention(q, k, v, causal=True):
    # q: (B, H, T, D)；k, v: (B, G, T, D)，H 必须是 G 的整数倍
    B, H, T, D = q.shape  # @hl:q
    G = k.shape[1]  # @hl:kv
    # @step:1 把每组 K/V 复制给相邻的 H/G 个 query head
    # ⚠️ 用 `repeat_interleave`，不能用 `repeat`：`repeat` 得到 kv0, kv1, kv0, kv1…，query head 和组就对不上了
    k = k.repeat_interleave(H // G, dim=1)  # (B, H, T, D) @hl:expand
    v = v.repeat_interleave(H // G, dim=1)  # (B, H, T, D) @hl:expand
    # @step:2 标准的缩放点积 attention
    scores = q @ k.transpose(-2, -1) / math.sqrt(D)  # (B, H, T, T)
    if causal:
        mask = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
    # 💡 推理时 KV cache 只存 G 组；复制只发生在计算时，高效的 kernel 甚至不复制，直接按组号读
    return scores.softmax(dim=-1) @ v  # (B, H, T, D)
# @endregion
