"""Delta rule 家族的单步更新和整段计算：线性 attention、DeltaNet、Gated DeltaNet、KDA，以及 DeltaNet 的 chunkwise 形式，PyTorch。
状态 S 的形状是 (d_v, d_k)，读出是 S q（和 linear_attention.py 一样）；q、k 是 (d_k,)，v 是 (d_v,)，一个 head。
q、k 要先做 L2 归一化（2406.06484 §3.3）；β ∈ (0, 1) 是写入强度；α 是衰减门：Gated DeltaNet 是一个数，KDA 是每个 key 通道一个数。"""
import torch


# @region:main
def linear_step(S, k, v):
    # @step:1 线性 attention：S_t = S_{t−1} + v_t k_tᵀ，只往上叠加；同一个 key 写两次，两次的 value 加在一起
    return S + torch.outer(v, k)


def delta_step(S, k, v, beta):
    # @step:2 delta rule：先读出 k 处的旧值 S k，再把误差 v − S k 乘上 β 写回去，S_t = S_{t−1}(I − β k kᵀ) + β v kᵀ
    # 💡 这就是损失 ½‖S k − v‖² 上学习率为 β 的一步梯度下降：梯度是 (S k − v) kᵀ
    return S - beta * torch.outer(S @ k - v, k)  # @hl:erase


def gated_delta_step(S, k, v, beta, alpha):
    # @step:3 Gated DeltaNet（2412.06464 式 10）：S_t = α_t S_{t−1}(I − β k kᵀ) + β v kᵀ，先把整个状态乘上一个数 α，再做 delta rule
    return delta_step(alpha * S, k, v, beta)  # @hl:decay


def kda_step(S, k, v, beta, alpha):
    # @step:4 KDA（2510.26692）：α 是 (d_k,)，每个 key 通道一个衰减率，S_t = S_{t−1} Diag(α_t)(I − β k kᵀ) + β v kᵀ
    # ⚠️ 门乘在 S 的列上（key 那一维）。论文的 S 是 d_k × d_v，写成 (I − β k kᵀ) Diag(α) S + β k vᵀ，是同一件事的转置
    return delta_step(S * alpha[None, :], k, v, beta)  # @hl:channel


def recurrent(step, q, k, v, *gates):
    # @step:5 整段按时间递推，o_t = S_t q_t；gates 是每个 token 的 β（和 α），比如 recurrent(kda_step, q, k, v, beta, alpha)
    S = q.new_zeros(v.shape[1], k.shape[1])
    out = []
    for t in range(q.shape[0]):
        S = step(S, k[t], v[t], *(g[t] for g in gates))
        out.append(S @ q[t])
    return torch.stack(out), S


def chunkwise_delta(q, k, v, beta, chunk):
    # @step:6 DeltaNet 的 chunkwise 形式（2406.06484 §3.2 的 WY 表示）：块里 r 步的连乘是 I − Σ w_i k_iᵀ，S_r = S_0 + Σ (u_i − S_0 w_i) k_iᵀ
    S = q.new_zeros(v.shape[1], k.shape[1])
    out = []
    for s in range(0, q.shape[0], chunk):
        qc, kc, vc, bc = q[s:s + chunk], k[s:s + chunk], v[s:s + chunk], beta[s:s + chunk]
        n = qc.shape[0]
        # w_r = β_r (k_r − Σ_{i<r} (k_iᵀ k_r) w_i) 叠成矩阵就是 (I + M) W = diag(β) K，M 是 diag(β) K Kᵀ 的严格下三角部分
        M = torch.tril(bc[:, None] * (kc @ kc.T), -1)
        ut = torch.linalg.solve_triangular(torch.eye(n, dtype=q.dtype) + M, torch.diag(bc), upper=False)
        W, U = ut @ kc, ut @ vc
        new = U - W @ S.T  # 每个 token 真正写进去的值 u_i − S_0 w_i
        # ⚠️ 块内的 tril 包含对角线：第 r 个 token 读的 S_r 已经写进了它自己
        out.append(qc @ S.T + torch.tril(qc @ kc.T) @ new)
        S = S + new.T @ kc
    return torch.cat(out), S
# @endregion
