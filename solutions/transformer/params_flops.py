"""从模型配置数参数、估算训练 FLOPs 和训练时间（纯 Python）。配置的写法见同目录的 test_params_flops.py。"""


# @region:main
def count_params(cfg):
    # @step:1 参数量：每层 attention 的 4 个投影和 FFN，每个 norm 的 γ（LayerNorm 还有 β），加上嵌入；不共享时再加输出矩阵
    d, L, V = cfg["d"], cfg["layers"], cfg["vocab"]
    q, kv = cfg["heads"] * cfg["head_dim"], cfg["kv_heads"] * cfg["head_dim"]
    mats = 3 if cfg["gated"] else 2
    embed = V * d + cfg.get("positions", 0) * d  # token 嵌入（GPT-2 还有学出来的位置嵌入） @hl:embed
    attn = 2 * d * q + 2 * d * kv  # W_Q、W_O 是 d×q，W_K、W_V 是 d×kv @hl:attn
    ffn = mats * d * cfg["d_ff"]  # @hl:ffn
    if cfg.get("bias"):  # GPT-2：所有线性层都有偏置
        attn += q + 2 * kv + d
        ffn += (mats - 1) * cfg["d_ff"] + d
    elif cfg.get("qkv_bias"):  # Qwen2.5：只有 Q、K、V 投影有偏置
        attn += q + 2 * kv
    norm = (2 * L + 1) * (2 * d if cfg["norm"] == "ln" else d)  # 每层两个，最后再一个
    head = 0 if cfg["tied"] else V * d  # 不共享时的输出矩阵 @hl:embed
    # ⚠️ 共享时输出矩阵不另占参数，但前向照样要乘：数参数不加 V·d，算 FLOPs 要加
    return embed + L * (attn + ffn) + norm + head


def train_flops(cfg, tokens, seq_len):
    # @step:2 训练 FLOPs：一次乘加算 2 FLOPs，前向每个 token 2·N_mm + 4·L·T·q，反向是前向的 2 倍
    d, L = cfg["d"], cfg["layers"]
    q, kv = cfg["heads"] * cfg["head_dim"], cfg["kv_heads"] * cfg["head_dim"]
    n_mm = L * (2 * d * q + 2 * d * kv + (3 if cfg["gated"] else 2) * d * cfg["d_ff"]) + cfg["vocab"] * d
    dense = 6 * n_mm  # 所有矩阵乘；输入嵌入是查表，不算
    ctx = 12 * L * seq_len * q  # QKᵀ 和 AV，和序列长度成正比（按完整的 T×T 算） @hl:ctx
    # 💡 每层矩阵乘约 12d² 个参数时，ctx ÷ dense ≈ 12LTd ÷ (6 · 12Ld²) = T/(6d)：d = 4096、T = 4096 时只多约 17%
    return (dense + ctx) * tokens


def train_days(flops, gpus, peak, mfu):
    # @step:3 训练时间：总 FLOPs ÷（卡数 × 每张卡的峰值 × MFU），换算成天
    return flops / (gpus * peak * mfu) / 86400
# @endregion
