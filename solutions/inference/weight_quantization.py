"""权重量化：对称的四舍五入（RTN），每 group 个权重共用一个 scale；GPTQ 逐列量化，用 H⁻¹ 把误差补偿到还没量化的列；
AWQ 按激活的平均大小给每个输入通道一个放大倍数 s，量化 w·s、推理时激活除以 s，搜指数 α。NumPy。
w 的形状是（输出通道, 输入通道），x 是校准激活（每行一个 token）。和 weight-quantization 页的图是同一套规则。"""
import numpy as np


# @region:main
def group_scales(w, bits, group):
    # @step:1 每 group 个权重（按行展开、沿输入维度连续）共用一个 scale：组里绝对值最大的映到 qmax
    qmax = 2 ** (bits - 1) - 1
    g = np.abs(w).reshape(-1, group).max(axis=1, keepdims=True) / qmax  # @hl:scale
    g = np.where(g > 0, g, 1.0)  # 全是 0 的组：scale 取 1，量化出来都是 0
    return np.repeat(g, group, axis=1).reshape(w.shape), qmax


def quantize_rtn(w, bits, group):
    # @step:2 RTN：除以 scale 四舍五入、截断到 ±qmax；group = w.size 是整个张量一个 scale，= 一行的长度是每个输出通道一个
    scale, qmax = group_scales(w, bits, group)
    # ⚠️ 一组里只要有一个离群值，scale 就被它撑大，同组其余权重只分到很少几个整数
    q = np.clip(np.round(w / scale), -qmax, qmax)  # @hl:round
    return q, scale


def dequantize(q, scale):
    # @step:3 反量化：整数乘回 scale（kernel 里读进来以后再做，矩阵乘仍用 16 bit）
    return q * scale


def effective_bits(bits, group, scale_bits=16):
    # @step:4 每个权重平均占的比特数：b 位整数，加上 group 个权重分摊一个 16 位的 scale
    return bits + scale_bits / group  # @hl:bits


def gptq_quantize(w, H, bits, group, damp=0.01):
    # @step:5 GPTQ：H = 2 xᵀx，加平均对角线 1% 的阻尼，取 H⁻¹ 的上三角 Cholesky 因子 U；scale 按原始权重先定好
    scale, qmax = group_scales(w, bits, group)
    w = w.astype(float).copy()
    n = w.shape[1]
    H = H + damp * np.mean(np.diag(H)) * np.eye(n)
    U = np.linalg.cholesky(np.linalg.inv(H)).T
    q = np.zeros_like(w)
    for j in range(n):
        # @step:6 所有行按同一个列的顺序逐列量化；这一列的误差除以 U[j, j]，按 U 的第 j 行补到后面还没量化的列
        q[:, j] = np.clip(np.round(w[:, j] / scale[:, j]), -qmax, qmax)
        err = (w[:, j] - q[:, j] * scale[:, j]) / U[j, j]
        w[:, j + 1:] -= np.outer(err, U[j, j + 1:])  # @hl:gptq
    return q, scale


def output_error(w, w_hat, x):
    # @step:7 输出的相对误差：同一批激活乘原来的和量化后的权重，差的范数除以原输出的范数
    return np.linalg.norm(x @ (w - w_hat).T) / np.linalg.norm(x @ w.T)  # @hl:out


def awq_search_scale(w, x, bits, group, grid=20):
    # @step:8 AWQ：输入通道 j 放大 s_j = mean|x_j|^α，量化 w·s、激活除以 s，乘积不变；α 取 0, 1/grid, … 里输出误差最小的
    x_mean = np.abs(x).mean(axis=0)
    best = None
    for k in range(grid):
        alpha = k / grid
        s = x_mean ** alpha  # @hl:awq
        q, scale = quantize_rtn(w * s, bits, group)
        err = output_error(w, dequantize(q, scale) / s, x)
        # 💡 α = 0 时 s 全是 1，就是 RTN；搜的是输出误差，权重本身的误差可能反而变大
        if best is None or err < best[0]:
            best = (err, alpha, s)
    return best[1], best[2]
# @endregion
