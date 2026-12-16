"""MoE 的负载均衡：Switch Transformer 的辅助损失、router z-loss、aux-loss-free 的偏置，以及按 micro-batch 和按整个 batch 统计辅助损失，PyTorch。"""
import torch

from moe_basics import topk_route


# @region:main
def expert_load(idx, n_experts):
    # @step:1 每个 expert 分到几次（idx 是 (T, k) 的 expert 编号）
    return torch.bincount(idx.reshape(-1), minlength=n_experts)


def switch_aux_loss(probs, idx):
    # @step:2 N · Σ f_i · P_i：f 是分到每个 expert 的比例（计数，不可导），P 是 router 给它的平均概率
    n = probs.shape[-1]
    f = expert_load(idx, n).to(probs.dtype) / idx.numel()
    # 💡 top-k 时按 k·T 次分配算比例，完全均匀时仍是 1
    p = probs.mean(dim=0)
    return n * (f * p).sum()  # @hl:aux


def router_z_loss(logits):
    # @step:3 ST-MoE 的 z-loss：每个 token 的 log Σ exp 平方后取平均，压住进 router 的 logits
    return torch.logsumexp(logits, dim=-1).pow(2).mean()


def router_losses(logits, k, alpha=0.01, c_z=0.001):
    # @step:4 加进总损失的两项：α · 辅助损失 + c_z · z-loss，选 expert 用 moe_basics 的 top-k
    _, idx = topk_route(logits, k)
    return alpha * switch_aux_loss(logits.softmax(dim=-1), idx) + c_z * router_z_loss(logits)


def biased_topk(scores, bias, k):
    # @step:5 aux-loss-free：按 s + b 选 expert
    idx = (scores + bias).topk(k, dim=-1).indices
    # ⚠️ 门权重从原始的 s 里取，不加偏置；偏置只影响选谁
    gates = scores.gather(-1, idx)  # @hl:gate
    return gates, idx


def aux_free_update(bias, idx, gamma=0.001):
    # @step:6 每一步结束后：负载高于平均的 b 减 γ，低于平均的加 γ，正好等于平均的不动
    load = expert_load(idx, bias.shape[0]).to(bias.dtype)
    return bias + gamma * torch.sign(load.mean() - load)  # @hl:bias


def micro_batch_aux_loss(probs, idx, n_micro):
    # @step:7 按 micro-batch 统计：每个 micro-batch 各算一次再平均
    losses = [switch_aux_loss(p, i) for p, i in zip(probs.chunk(n_micro), idx.chunk(n_micro))]
    return torch.stack(losses).mean()


def global_batch_aux_loss(probs, idx, n_micro):
    # @step:8 按整个 batch 统计：f 在所有 micro-batch 上一起算（要同步一次计数），P 每个 micro-batch 算完再平均
    n = probs.shape[-1]
    f = expert_load(idx, n).to(probs.dtype) / idx.numel()  # @hl:scope
    p = torch.stack([c.mean(dim=0) for c in probs.chunk(n_micro)]).mean(dim=0)
    return n * (f * p).sum()
# @endregion
