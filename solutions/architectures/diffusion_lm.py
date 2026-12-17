"""masked diffusion 语言模型的三个部件，PyTorch。
mask_tokens 是前向过程（每个 token 各自以概率 t 换成 mask），mdlm_loss 是训练目标（只在被遮住的位置算交叉熵、乘上 1/t，LLaDA 的式 3 和算法 1），
remask_sample 是低置信度重遮的采样器：每一轮同时预测所有被遮住的位置，留下置信度最高的几个、其余重新遮住；
block 模式把回答切成块，块和块之间从左到右，块内照样去噪。"""
import math

import torch
import torch.nn.functional as F


# @region:main
def mask_tokens(x0, t, mask_id, generator=None):
    # @step:1 前向过程：x0 是 (batch, L) 的 token id，t 是 (batch,) 的遮住比例，每个 token 各自以概率 t 换成 mask_id
    masked = torch.rand(x0.shape, generator=generator) < t[:, None]
    return torch.where(masked, mask_id, x0), masked


def mdlm_loss(logits, x0, masked, t):
    # @step:2 训练目标：logits 是 (batch, L, V)，masked 是 mask_tokens 返回的 bool
    ce = F.cross_entropy(logits.transpose(1, 2), x0, reduction="none")  # (batch, L)
    # ⚠️ 没被遮住的位置不算损失：用 torch.where 设成 0；除以 t·L（L 是序列长度），不是除以被遮住的个数
    ce = torch.where(masked, ce, 0.0)
    return (ce.sum(dim=1) / (t * x0.shape[1])).mean()


def commit_count(k, steps, length):
    # 第 k 轮（从 1 起，共 steps 轮）揭开几个：⌊length·k/steps⌋ − ⌊length·(k−1)/steps⌋，加起来正好是 length
    return length * k // steps - length * (k - 1) // steps


@torch.no_grad()
def remask_sample(model, prompt, L, steps, mask_id, block=None):
    # @step:3 从一段全是 mask_id 的回答开始；model 吃一维的 token 序列，返回 (序列长度, V) 的 logits
    P = prompt.shape[0]
    x = torch.cat([prompt, torch.full((L,), mask_id, dtype=prompt.dtype)])
    block = block or L
    if L % block or steps % (L // block):
        raise ValueError("L must be divisible by block, and steps by the number of blocks")
    per_block = steps // (L // block)
    trace = []
    for s in range(P, P + L, block):
        e = s + block
        for k in range(1, per_block + 1):
            # @step:4 每一轮：一次前向，同时预测当前块里所有被遮住的位置，置信度是预测出的 token 的概率
            # 💡 block 模式只把当前块为止的序列喂给模型：前面的块已经固定（块级因果时它们的 K、V 可以缓存），后面的块还没生成
            logits = model(x[:e])  # @hl:block
            conf, pred = logits[s:e].softmax(dim=-1).max(dim=-1)  # @hl:pred
            # ⚠️ 已经揭开的位置不再参加竞争：置信度设成 −∞，揭开的 token 以后不再改
            conf = torch.where(x[s:e] == mask_id, conf, -math.inf)
            keep = conf.topk(commit_count(k, per_block, block)).indices  # @hl:keep
            # @step:5 留下置信度最高的几个，其余位置这一轮的预测丢掉、仍是 mask_id
            x[s + keep] = pred[keep]
            trace.append((e - P, sorted((s - P + keep).tolist())))
    return x[P:], trace
# @endregion
