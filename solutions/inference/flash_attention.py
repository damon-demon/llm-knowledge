"""FlashAttention 的前向和 decode 的 split-KV 合并，单头，NumPy。
按 FlashAttention-2 的循环顺序：外层循环 Q 块、内层循环 K、V 块，每行记到目前为止的最大分数 m、exp(s − m) 的和 l
和还没除以 l 的输出 acc，不存 T × S 的分数矩阵；causal 时对角线以后的 K、V 块整块跳过。
merge_partials 把 K、V 切成几段各算一遍的结果按每段的 logsumexp 合并。分数表和 flash-attention 页的图一样时，logsumexp 也和图里一样。"""
import numpy as np


# @region:main
def kv_block_count(i, T, S, block_q, block_k, causal):
    # @step:1 Q 块 i 要算几个 K、V 块：causal 时只算到这个 Q 块最后一行看得见的最后一个 key 所在的块
    n_kv = -(-S // block_k)
    if not causal:
        return n_kv
    # 和 causal_mask(T, S) 一样按右下角对齐：第 r 个 query 在整段里的位置是 r + S − T
    last = (i + 1) * block_q - 1 + (S - T)
    return min(last // block_k + 1, n_kv)  # @hl:skip


def flash_attention_forward(q, k, v, block_q, block_k, causal=False):
    # @step:2 外层循环 Q 块：q 是 (T, d)，k、v 是 (S, d) 和 (S, d_v)；这个 Q 块的 m、l、acc 一直留在片上
    T, d = q.shape
    S = len(k)
    out = np.empty((T, v.shape[1]))
    lse = np.empty(T)
    for i in range(-(-T // block_q)):  # @hl:order
        rows = np.arange(i * block_q, min((i + 1) * block_q, T))
        m = np.full(len(rows), -np.inf)
        l = np.zeros(len(rows))
        acc = np.zeros((len(rows), v.shape[1]))
        for j in range(kv_block_count(i, T, S, block_q, block_k, causal)):
            # @step:3 内层循环 K、V 块：只算这一块的分数，用完就丢
            cols = np.arange(j * block_k, min((j + 1) * block_k, S))
            s = q[rows] @ k[cols].T / np.sqrt(d)  # @hl:tile
            if causal:
                s = np.where(cols[None, :] <= rows[:, None] + (S - T), s, -np.inf)
            # @step:4 m 变大时，旧的 l 和 acc 先乘上 exp(m_旧 − m_新)，再加上这一块
            # ⚠️ m 从 −∞ 开始，要和这一块的最大值取大者：第 0 块里每行都看得见 key 0（S ≥ T 时），读完它 m 就是有限的数；之后某一块整行被遮住时这一行的 s.max 是 −∞，m 不变，p 是 0
            m_new = np.maximum(m, s.max(axis=1))
            scale = np.exp(m - m_new)  # @hl:rescale
            p = np.exp(s - m_new[:, None])
            l = scale * l + p.sum(axis=1)
            acc = scale[:, None] * acc + p @ v[cols]
            m = m_new
        # @step:5 读完所有 K、V 块才除一次 l，写回输出和每行的 logsumexp = m + log l
        out[rows] = acc / l[:, None]
        lse[rows] = m + np.log(l)
    return out, lse


def merge_partials(outs, lses):
    # @step:6 split-KV：每段归一化好的输出按 exp(lse_段 − lse) 加权相加，lse 是各段 logsumexp 的 logsumexp
    lses = np.stack(lses)
    m = lses.max(axis=0)
    lse = m + np.log(np.exp(lses - m).sum(axis=0))
    # 💡 段和段之间只传输出和每行一个 logsumexp，不传分数；每段的权重按行加起来是 1
    w = np.exp(lses - lse)  # @hl:merge
    return np.einsum("st,std->td", w, np.stack(outs)), lse
# @endregion
