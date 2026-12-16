"""隐式推理的三种写回：软 token（Soft Thinking）、隐状态写回（Coconut）、循环深度（2502.05171），PyTorch。"""
import torch


# @region:main
def soft_token(probs, emb, top_n=None):
    # @step:1 软 token：不采样，按下一 token 的概率把词表的嵌入加权平均
    if top_n is not None:
        kth = probs.topk(top_n, dim=-1).values[..., -1:]
        # 💡 只保留概率最高的 top_n 个（并列时会多留几个），其余置 0，再归一化成和为 1
        probs = torch.where(probs >= kth, probs, torch.zeros_like(probs))
        probs = probs / probs.sum(dim=-1, keepdim=True)
    return probs @ emb  # (batch, V) @ (V, d) -> (batch, d)；one-hot 时就是查表


def continuous_thoughts(model, x, n):
    # @step:2 隐状态写回：最后一个位置的最后一层隐状态直接接到输入后面，不采样、不查嵌入
    thoughts = []
    for _ in range(n):
        h = model(x)[:, -1:]  # model 返回每个位置最后一层的隐状态 (batch, seq, d)
        # ⚠️ 每个思维都要等上一个算完才能前向：n 个思维就是 n 次串行前向，训练时也没法一次并行算完
        x = torch.cat([x, h], dim=1)  # 序列多一个位置 @hl:feed
        thoughts.append(h)
    return x, torch.cat(thoughts, dim=1) if thoughts else x[:, :0]


def looped_forward(prelude, block, coda, x, r, k, sigma=1.0):
    # @step:3 循环深度：前段算出 e，状态 s 从随机噪声开始，同一个循环块走 r 遍，序列长度不变
    e = prelude(x)
    s = sigma * torch.randn_like(e)
    for i in range(r):
        # @step:4 截断反传：只有最后 k 遍记梯度，前面 r − k 遍不存激活
        with torch.set_grad_enabled(torch.is_grad_enabled() and i >= r - k):
            s = block(torch.cat([e, s], dim=-1))  # 每一遍都重新拿到 e @hl:loop
    return coda(s)
# @endregion
