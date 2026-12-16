"""MoE 层的前向：top-k 路由、按容量丢 token，每个 expert 是 transformer/glu_ffn.py 的 SwiGLU FFN，PyTorch。"""
import math

import torch

from glu_ffn import swiglu_ffn


# @region:main
def topk_route(logits, k):
    # @step:1 router 的打分先做 softmax，每个 token 取概率最高的 k 个 expert
    probs = logits.softmax(dim=-1)
    gates, idx = probs.topk(k, dim=-1)  # @hl:topk
    # 💡 在选中的 k 个上重新归一化，门权重和为 1；Mixtral 先取 top-k 再做 softmax，结果一样
    return gates / gates.sum(dim=-1, keepdim=True), idx


def expert_capacity(n_tokens, n_experts, k, capacity_factor):
    # @step:2 每个 expert 最多收 C = ⌈cf · k · T / E⌉ 个
    return math.ceil(capacity_factor * k * n_tokens / n_experts)  # @hl:cap


def dispatch(idx, n_experts, capacity):
    # @step:3 排队：先排所有 token 的第一选择，再排第二选择，同一轮按 token 顺序先到先得
    order = idx.T.reshape(-1)  # (k·T,)：第 1 轮的 T 个在前，第 2 轮的接在后面
    seen = torch.nn.functional.one_hot(order, n_experts).cumsum(dim=0)  # 每个 expert 到这里为止收了几个
    pos = seen.gather(1, order[:, None]).squeeze(1) - 1  # 这一次分配在它的 expert 里排第几（从 0 起）
    keep = pos < capacity  # @hl:drop
    return keep.reshape(idx.shape[1], idx.shape[0]).T  # 回到 (T, k)


def moe_forward(x, router_w, experts, k, capacity_factor=None):
    # @step:4 路由；不给容量因子时一个都不丢（dropless）
    gates, idx = topk_route(x @ router_w, k)
    if capacity_factor is None:
        keep = torch.ones_like(idx, dtype=torch.bool)
    else:
        keep = dispatch(idx, len(experts), expert_capacity(x.shape[0], len(experts), k, capacity_factor))
    # @step:5 每个 expert 只算分给它、又没被丢掉的 token，按门权重加回去
    y = torch.zeros_like(x)
    for e, w in enumerate(experts):
        # ⚠️ 被丢掉的那一份不进 expert，这个 token 少经过一个 expert；全被丢掉时 MoE 的输出是 0，只剩残差
        tok, slot = torch.nonzero((idx == e) & keep, as_tuple=True)
        if len(tok) == 0:
            continue
        # 💡 swiglu_ffn 是 NumPy 写的，进 expert 前转成数组，出来再转回张量（这里只做前向）
        out = torch.as_tensor(swiglu_ffn(x[tok].numpy(), w["W_gate"], w["W_up"], w["W_down"]), dtype=x.dtype)
        y = y.index_add(0, tok, gates[tok, slot, None] * out)
    return y, keep
# @endregion
