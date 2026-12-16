"""原生并行思考的 fork–join：一条序列里的分支互相看不见，汇总看得见全部（Multiverse 一类的 mask 和位置编号），PyTorch。"""
import torch


# @region:main
def segments(n_prefix, branch_lens, n_join):
    # @step:1 给每个 token 标段：前缀 −1，第 b 个分支 b，汇总 = 分支的个数
    seg = [-1] * n_prefix
    for b, n in enumerate(branch_lens):
        seg += [b] * n
    seg += [len(branch_lens)] * n_join
    return torch.tensor(seg)


def fork_join_mask(n_prefix, branch_lens, n_join):
    # @step:2 mask[i, j] 为 True 表示第 i 个 token（query）看得见第 j 个（key）
    seg = segments(n_prefix, branch_lens, n_join)
    n = len(seg)
    causal = torch.ones(n, n, dtype=torch.bool).tril()
    q, k = seg[:, None], seg[None, :]
    same_or_prefix = (k == -1) | (q == k)  # 分支只看前缀和自己这一段 @hl:cut
    join = q == len(branch_lens)  # 汇总看得见前面所有分支 @hl:join
    return causal & (same_or_prefix | join)


def fork_join_positions(n_prefix, branch_lens, n_join):
    # @step:3 位置编号：每个分支都从前缀之后的同一个位置开始，汇总从最长分支走到的位置接着往下
    pos = list(range(n_prefix))
    for n in branch_lens:
        pos += range(n_prefix, n_prefix + n)
    start = n_prefix + max(branch_lens)
    # 💡 这是 Multiverse 的做法；ParaThinker 的各条路径也从同一个位置开始，另给每条路径加一个可学习的嵌入来区分
    pos += range(start, start + n_join)
    return torch.tensor(pos)


def masked_attention(q, k, v, mask):
    # @step:4 按 mask 做注意力：看不见的格子用 torch.where 换成 −inf，再 softmax
    scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
    scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
    # ⚠️ 每一行至少要看得见一个 key（自己），否则整行都是 −inf，softmax 出 NaN
    return torch.softmax(scores, dim=-1) @ v
# @endregion
