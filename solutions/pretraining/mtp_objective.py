"""多 token 预测作为训练目标：每个头的目标、Gloeckle 等的 n 个并行的头（共享主干和 unembedding）、一个头一个头地反传、
DeepSeek-V3 的顺序模块（拼上下一个 token 的嵌入，共享嵌入和输出头）和它的损失权重 λ/(n − 1)，CPU 上的 PyTorch。
主干和头里的「Transformer 层」用一个因果的前缀平均加残差 MLP 代替，只为了让位置之间有因果的信息流。
测试里用 model.double() 换成 float64。"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE = -100
# 本页图里的序列长度和头数（src/lib/mtp-objective.ts）
FIG_T, FIG_N, FIG_DEPTH = 6, 3, 1


class Block(nn.Module):
    """一层「Transformer」的替身：位置 t 只看 1 … t 的前缀平均，再加一个残差 MLP。"""

    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(2 * d, d)

    def forward(self, h):
        steps = torch.arange(1, h.shape[1] + 1, dtype=h.dtype).view(1, -1, 1)
        prefix = h.cumsum(1) / steps
        return h + torch.tanh(self.lin(torch.cat([h, prefix], -1)))


# @region:main
def mtp_targets(tokens, n):
    # @step:1 第 i 个头（i = 1 … n）在位置 t 上的目标是 x_{t+i}；越过序列末尾的位置不算损失
    b, t = tokens.shape
    if not (isinstance(n, int) and 1 <= n < t):
        raise ValueError(f"n = {n} needs 1 ≤ n < {t}")
    out = torch.full((n, b, t), IGNORE, dtype=torch.long)
    for i in range(1, n + 1):
        # ⚠️ 往后错 i 位；错成 i − 1 位，第 1 个头就在抄输入里已经有的 token
        out[i - 1, :, : t - i] = tokens[:, i:]  # @hl:target
    return out


class ParallelMTP(nn.Module):
    # @step:2 Gloeckle 等：共享的主干给出 z，n 个独立的头各一层，再经过同一个 unembedding
    def __init__(self, vocab, d, n, trunk_layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.trunk = nn.Sequential(*[Block(d) for _ in range(trunk_layers)])
        self.heads = nn.ModuleList([Block(d) for _ in range(n)])
        self.unembed = nn.Linear(d, vocab, bias=False)

    def head_logits(self, z, i):
        return self.unembed(self.heads[i](z))  # @hl:shared


def head_loss(model, z, targets, i):
    logits = model.head_logits(z, i)
    return F.cross_entropy(logits.flatten(0, 1), targets[i].flatten(), ignore_index=IGNORE)


def parallel_loss(model, tokens):
    # @step:3 损失是 n 个头的交叉熵直接相加，每个头在自己有目标的位置上平均
    z = model.trunk(model.emb(tokens))
    tg = mtp_targets(tokens, len(model.heads))
    return sum(head_loss(model, z, tg, i) for i in range(len(model.heads)))


def parallel_backward_one_head_at_a_time(model, tokens):
    # @step:4 先算完主干；z 断开以后一个头一个头地前向、反传，这个头的 logits 和梯度用完就释放
    z = model.trunk(model.emb(tokens))
    z_leaf = z.detach().requires_grad_(True)
    tg = mtp_targets(tokens, len(model.heads))
    total = 0.0
    for i in range(len(model.heads)):
        loss = head_loss(model, z_leaf, tg, i)
        loss.backward()  # @hl:head
        total += loss.item()
    # 💡 各个头对 z 的梯度累加在 z_leaf.grad 里，主干只反传一次
    z.backward(z_leaf.grad)  # @hl:trunk
    return total


def rms_norm(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class SequentialMTP(nn.Module):
    # @step:5 DeepSeek-V3：depth = n − 1 个顺序的模块，第 k 个有自己的投影 M_k 和一个块，嵌入和输出头和主模型共享
    def __init__(self, vocab, d, depth, trunk_layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.trunk = nn.Sequential(*[Block(d) for _ in range(trunk_layers)])
        self.out = nn.Linear(d, vocab, bias=False)
        self.proj = nn.ModuleList(
            [nn.Linear(2 * d, d, bias=False) for _ in range(depth)]
        )
        self.blocks = nn.ModuleList([Block(d) for _ in range(depth)])


def sequential_loss(model, tokens, lam):
    t, depth = tokens.shape[1], len(model.blocks)
    if not 1 <= depth < t - 1:
        raise ValueError(f"depth {depth} needs 1 ≤ depth < {t - 1}")
    if not (lam >= 0 and math.isfinite(lam)):
        raise ValueError(f"λ = {lam} must be non-negative and finite")
    h = model.trunk(model.emb(tokens))
    main = F.cross_entropy(model.out(h[:, :-1]).flatten(0, 1), tokens[:, 1:].flatten())
    mtp = 0.0
    for k in range(1, depth + 1):
        # @step:6 位置 i 上把上一深度的 h_i 和 x_{i+k} 的嵌入拼起来，过 M_k 和块，用共享的输出头预测 x_{i+k+1}
        e = model.emb(tokens[:, k : t - 1])  # @hl:embed
        hk = torch.cat([rms_norm(h[:, : t - 1 - k]), rms_norm(e)], -1)
        h = model.blocks[k - 1](model.proj[k - 1](hk))
        logits = model.out(h)
        mtp = mtp + F.cross_entropy(logits.flatten(0, 1), tokens[:, k + 1 :].flatten())
    # @step:7 主模型的交叉熵加上 λ/(n − 1) 乘各深度之和（式 25）；推理时可以把模块整个扔掉
    return main + lam / depth * mtp  # @hl:weight
# @endregion


def peak_logit_bytes(seq_len, vocab, n, d, one_at_a_time, bytes_per=2):
    """一条序列上同时放着的 logits 和它们的梯度，加上主干输出的梯度（字节）：一起反传 n 份，一个头一个头地反传 1 份。"""
    if not (isinstance(n, int) and n >= 1):
        raise ValueError(f"n = {n} must be a positive integer")
    heads = 1 if one_at_a_time else n
    return heads * 2 * seq_len * vocab * bytes_per + seq_len * d * bytes_per
