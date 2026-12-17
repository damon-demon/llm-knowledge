"""线性 attention 的三种等价算法：并行形式、recurrent 形式、chunkwise 形式，带可选的标量衰减 γ（RetNet 那样每个 head 一个常数），PyTorch。
q、k 的形状是 (T, d_k)，v 是 (T, d_v)，是一个 head；特征映射 φ 已经作用在 q、k 上。三种形式算的是同一个输出，只是计算的顺序不同。"""
import torch
import torch.nn.functional as F


# @region:main
def elu_feature(x):
    # @step:1 2006.16236 的特征映射 φ(x) = elu(x) + 1：每一维都是正数，φ(q)·φ(k) 可以当成不归一化的相似度
    return F.elu(x) + 1


def decay_mask(T, gamma=1.0, dtype=torch.float64):
    # @step:2 因果的衰减 mask：D[i, j] = γ^(i−j)（j ≤ i），看不见的位置是 0；γ = 1 时就是普通的因果 mask
    i = torch.arange(T)
    gap = (i[:, None] - i[None, :]).to(dtype)
    # ⚠️ 用 torch.where 选，不要把 γ^(i−j) 乘上布尔 mask：j > i 时指数是负的，γ 很小时 γ^(i−j) 会溢出成 inf，inf · 0 = NaN
    return torch.where(gap >= 0, gamma ** gap.clamp(min=0), torch.zeros((), dtype=dtype))


def parallel_form(q, k, v, gamma=1.0):
    # @step:3 并行形式：O = (Q Kᵀ ⊙ D) V，T × T 个打分一次算完，训练时并行
    # 💡 没有 softmax、也不除以 Σ φ(q)·φ(k)：2006.16236 还有这个分母，RetNet、`GLA` 都去掉了
    scores = (q @ k.T) * decay_mask(q.shape[0], gamma, q.dtype)  # @hl:pair
    return scores @ v


def recurrent_form(q, k, v, gamma=1.0):
    # @step:4 recurrent 形式：S_t = γ S_{t−1} + v_t k_tᵀ，o_t = S_t q_t；状态 S 是 d_v × d_k，和长度无关
    S = q.new_zeros(v.shape[1], k.shape[1])
    out = []
    for t in range(q.shape[0]):
        S = gamma * S + torch.outer(v[t], k[t])  # @hl:state
        out.append(S @ q[t])
    return torch.stack(out)


def chunkwise_form(q, k, v, chunk, gamma=1.0):
    # @step:5 chunkwise 形式：块内用并行形式，块间只传状态 S（最后一块可以比 chunk 短）
    S = q.new_zeros(v.shape[1], k.shape[1])
    out = []
    for s in range(0, q.shape[0], chunk):
        qc, kc, vc = q[s:s + chunk], k[s:s + chunk], v[s:s + chunk]
        n = qc.shape[0]
        pos = torch.arange(1, n + 1, dtype=q.dtype)  # 块内的第 1 … n 个 token
        # ⚠️ 块里第 i 个 query（从 1 数起）读到的前一块状态要乘上 γ^i（不是 γ^(i−1)）：S 里最晚的 token 也在这一块之前
        inter = (qc @ S.T) * (gamma ** pos)[:, None]  # @hl:chunk
        out.append(parallel_form(qc, kc, vc, gamma) + inter)
        S = gamma ** n * S + (vc * (gamma ** (n - pos))[:, None]).T @ kc
    return torch.cat(out)
# @endregion
