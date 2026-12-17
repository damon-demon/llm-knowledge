"""可训练稀疏 attention 的两种选择方式和按 mask 做的 attention，PyTorch。
块级 top-k（MoBA 的做法：当前块必选、算在 k 里，未来的块不选）和 token 级 top-k（DSA 的做法：indexer 打分以后每个 query 选 k 个 token），
都返回 (T, T) 的 bool mask（True 表示这个 query 读这个 key）；sparse_attention 只在 mask 为 True 的位置上做 softmax attention。"""
import math

import torch


# @region:main
def causal(T):
    # @step:1 因果 mask：第 i 个 query 只看 j ≤ i 的 key
    return torch.ones(T, T, dtype=torch.bool).tril()


def block_topk_mask(block_scores, B, k):
    # @step:2 块级 top-k：block_scores[i, b] 是第 i 个 query 对第 b 块的打分（MoBA 用 q 和块内 key 均值的内积），块长 B
    T, nb = block_scores.shape
    cur = torch.arange(T) // B  # 每个 query 所在的块
    b = torch.arange(nb)
    # ⚠️ 未来的块不能参加竞争（打分设成 −∞）；当前块必选（设成 +∞），并且算在 k 里
    s = torch.where(b[None, :] < cur[:, None], block_scores, -math.inf)
    s = torch.where(b[None, :] == cur[:, None], math.inf, s)
    top = s.topk(min(k, nb), dim=1).indices  # @hl:block
    # 前面不足 k 块时，topk 也会取到 −∞ 的块，这些不算
    chosen = torch.zeros(T, nb, dtype=torch.bool).scatter(1, top, True) & (s > -math.inf)
    # 💡 选中的块里的 key 全读；当前块里仍按因果，只读到自己为止
    return chosen[:, torch.arange(T) // B] & causal(T)


def token_topk_mask(index_scores, k):
    # @step:3 token 级 top-k：index_scores[i, j] 是 indexer 给第 i 个 query、第 j 个 key 的打分，每个 query 选打分最高的 k 个（看得见的不足 k 个时全选）
    T = index_scores.shape[0]
    s = torch.where(causal(T), index_scores, -math.inf)
    top = s.topk(min(k, T), dim=1).indices  # @hl:token
    return torch.zeros(T, T, dtype=torch.bool).scatter(1, top, True) & causal(T)


def sparse_attention(q, k, v, mask):
    # @step:4 按 mask 做 softmax attention：q、k 是 (T, d)，v 是 (T, d_v)，mask 是 (T, T) 的 bool
    # 💡 打分照样对全部 key 算（K、V 全量留在 cache 里），只是 mask 为 False 的不进 softmax；真正的 kernel 只读选中的块或 token
    scores = q @ k.T / math.sqrt(q.shape[-1])  # @hl:kv
    # ⚠️ 用 torch.where 把没选中的位置设成 −∞，不要把打分乘上布尔 mask：乘 0 得到的是 0 分，softmax 以后照样有权重
    scores = torch.where(mask, scores, -math.inf)
    return scores.softmax(dim=-1) @ v
# @endregion
