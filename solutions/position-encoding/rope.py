"""RoPE（rotary position embedding）：按位置旋转 q、k 的每一对维度。"""

import torch


# @region:main
def rope_cache(T, D, base=10000.0):
    # 每对维度一个角频率 θ_i = base^(−2i/D)，i = 0 … D/2 − 1
    inv_freq = base ** (-torch.arange(0, D, 2, dtype=torch.float32) / D)  # (D/2,) @hl:freq
    pos = torch.arange(T, dtype=torch.float32)  # (T,)
    angles = torch.outer(pos, inv_freq)  # (T, D/2)：位置 m 的第 i 对转 m·θ_i
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, D)；cos, sin: (T, D/2)，会广播到 (B, H, T, D/2)
    # @step:1 拆成 D/2 对：(x0, x1), (x2, x3), …
    # ⚠️ 这里是相邻两维配对（RoFormer、Meta 原版 Llama）。Hugging Face 的 Llama 用 `rotate_half`：第 i 维和第 i + D/2 维配对。两种写法差一个维度重排，加载别家权重时要相应重排 `W_q`、`W_k` 的输出维
    x1 = x[..., 0::2]  # (B, H, T, D/2)
    x2 = x[..., 1::2]
    # @step:2 每一对旋转 m·θ_i：(x1, x2) → (x1·cos − x2·sin, x1·sin + x2·cos)
    out1 = x1 * cos - x2 * sin  # @hl:rot
    out2 = x1 * sin + x2 * cos  # @hl:rot
    # @step:3 交错放回原位
    # 💡 只对 q、k 做，不对 v 做：位置信息只需要进入 attention 分数 $q^\top k$
    return torch.stack((out1, out2), dim=-1).flatten(-2)  # (B, H, T, D)
# @endregion


def rotate_half_rope(x, cos, sin):
    """Hugging Face Llama 的写法：第 i 维和第 i + D/2 维配对（测试里用来对照）。"""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
