"""选择性状态空间模型：ZOH 离散化、Mamba 的选择性扫描（逐步递推），以及 Mamba-2 的 SSD 矩阵形式，PyTorch。
selective_scan 里 x 的形状是 (T, D)：D 个通道各自过一个状态维度为 N 的对角 SSM，A 是 (D, N)，Δ 是 (T, D)，B、C 是 (T, N)（所有通道共用）。
ssd_matrix_form 里是一个 head：P 个通道共用每个 token 的 Δ_t 和一个标量 a（A = a·I），x 是 (T, P)。"""
import torch


# @region:main
def zoh_discretize(delta, A, B):
    # @step:1 ZOH（2312.00752 式 4）：Ā = exp(ΔA)，B̄ = (ΔA)⁻¹(exp(ΔA) − I)·ΔB；A 是对角的，逐元素就是 (exp(ΔA) − 1) / A · B
    dA = delta[:, :, None] * A[None]  # (T, D, N)
    A_bar = torch.exp(dA)
    B_bar = (A_bar - 1) / A[None] * B[:, None, :]  # @hl:zoh
    # 💡 Δ → 0 时 Ā → 1、B̄ → 0：这个 token 被跳过；ΔA 很小时 B̄ ≈ ΔB
    return A_bar, B_bar


def selective_scan(x, delta, A, B, C):
    # @step:2 选择性扫描：Δ、B、C 随 token 变，A 不变；h_t = Ā_t h_{t−1} + B̄_t x_t，y_t = C_t · h_t
    A_bar, B_bar = zoh_discretize(delta, A, B)
    h = x.new_zeros(A.shape)  # (D, N)
    ys = []
    for t in range(x.shape[0]):
        h = A_bar[t] * h + B_bar[t] * x[t][:, None]  # @hl:scan
        ys.append(h @ C[t])
    # ⚠️ 参数随时间变，不能再写成一个卷积核，只能按时间扫；Mamba 用 kernel fusion、并行扫描和重算把这一步做快
    return torch.stack(ys)


def ssd_matrix_form(x, delta, a, B, C):
    # @step:3 SSD（2405.21060）：A = a·I 时 y = (L ⊙ C Bᵀ)(b̄ ⊙ x)，L[i, j] = a_{j+1} ⋯ a_i 是 1-semiseparable 的衰减 mask
    seg = torch.cumsum(delta * a, 0)  # seg[i] = (Δ_1 + … + Δ_i)·a
    i = torch.arange(x.shape[0])
    # ⚠️ j > i 的位置先换成 −inf 再取 exp：直接取 exp 的话，那里的差是正数，序列一长就溢出成 inf，乘上 0 是 NaN
    L = torch.exp(torch.where(i[:, None] >= i[None, :], seg[:, None] - seg[None, :], -torch.inf))  # @hl:mask
    b_bar = (torch.exp(delta * a) - 1) / a  # ZOH 的 B̄ = b̄·B
    return (L * (C @ B.T)) @ (b_bar[:, None] * x)
# @endregion
