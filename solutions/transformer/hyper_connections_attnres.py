"""残差连接的两种扩展（NumPy）：mHC 的 Sinkhorn 投影和一层 mHC；Full AttnRes 算一层的输入。"""

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


# @region:main
def sinkhorn(logits, iters=20):
    # @step:1 Sinkhorn-Knopp：先取 exp 变成正数，再交替做列归一化、行归一化，投到双随机矩阵（行和、列和都是 1）
    M = np.exp(logits - logits.max())  # 整体减一个常数不改变结果，只是防止溢出
    for _ in range(iters):
        M = M / M.sum(axis=0, keepdims=True)  # 列和为 1 @hl:ds
        M = M / M.sum(axis=1, keepdims=True)  # 行和为 1 @hl:ds
    # 💡 每轮最后一步是行归一化，所以行和精确为 1，列和只是近似为 1；mHC 取 20 轮
    return M


def mhc_coeffs(a_pre, a_post, a_res):
    # @step:2 一层 mHC：三组系数由未约束的参数得到（论文里还要加上由输入算出的动态部分），X 是 n 条残差流 (n, d)
    return sigmoid(a_pre), 2.0 * sigmoid(a_post), sinkhorn(a_res)


def mhc_layer(X, f, h_pre, h_post, H_res):
    y = f(h_pre @ X)  # 读：n 条流按 h_pre 加权合成子层的输入 (d,)
    # ⚠️ HC 的 H_res 不加约束，连乘几十层后信号会放大或消失；mHC 把它投到双随机矩阵。n = 1 时 H_res 就是 1，读写系数也取 1 时退化成普通残差
    return H_res @ X + np.outer(h_post, y)  # 流之间混合，再把子层的输出按 h_post 写回 n 条流


def attn_res(V, w, eps=1e-6):
    # @step:3 Full AttnRes：第 l 层的输入是之前各层输出 v_0..v_{l-1} 的 softmax 加权和（v_0 是 token 嵌入）
    K = V / np.sqrt((V**2).mean(axis=-1, keepdims=True) + eps)  # key = RMSNorm(v_i)：输出的大小不影响权重
    alpha = softmax(K @ w)  # (l,) w 是本层的伪 query，沿深度做 softmax @hl:depth
    # ⚠️ w 要初始化为 0：一开始所有来源的权重相同，等于取平均（AttnRes 论文的实验表明这样能避免训练波动）
    return alpha @ V, alpha
# @endregion
