"""LayerNorm、RMSNorm 和 DyT：手写前向和反向（NumPy），都沿最后一维（特征维）计算。"""

import numpy as np


# @region:main
def sum_rows(a):
    # 参数梯度：forward 里 γ、β 广播到了每个 token，backward 里要把前面的维度全部加起来
    return a.reshape(-1, a.shape[-1]).sum(axis=0)


def layer_norm(x, gamma, beta, eps=1e-5):
    # x: (..., d)；gamma, beta: (d,)
    # @step:1 LayerNorm 前向：减均值，除以标准差，再做逐维的缩放和平移
    mu = x.mean(axis=-1, keepdims=True)  # @hl:mean
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    # ⚠️ ε 加在根号里面，方差用有偏估计（除以 d，不是 d − 1）；这两点和 PyTorch 的 F.layer_norm 一致
    sigma = np.sqrt(var + eps)
    xhat = (x - mu) / sigma
    return gamma * xhat + beta, {"xhat": xhat, "sigma": sigma, "gamma": gamma}


def layer_norm_backward(dy, cache):
    xhat, sigma, gamma = cache["xhat"], cache["sigma"], cache["gamma"]
    # @step:2 LayerNorm 反向：x 同时出现在分子、均值和方差里，三条路径的梯度都要算上
    dgamma, dbeta = sum_rows(dy * xhat), sum_rows(dy)
    g = dy * gamma  # 对 x̂ 的梯度
    # ⚠️ 减掉 mean(g) 来自均值那条路径，减掉 x̂·mean(g ⊙ x̂) 来自方差那条路径；漏掉任何一项，梯度检查都会失败
    dx = (g - g.mean(axis=-1, keepdims=True) - xhat * (g * xhat).mean(axis=-1, keepdims=True)) / sigma
    # 💡 dx 的各分量加起来为 0：输入整体平移，LN 的输出不变，所以梯度和全 1 向量正交
    return dx, dgamma, dbeta


def rms_norm(x, gamma, eps=1e-6):
    # @step:3 RMSNorm：不减均值、没有 β，只除以均方根；反向少了均值那一项
    r = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)  # @hl:rms
    xhat = x / r
    return gamma * xhat, {"xhat": xhat, "r": r, "gamma": gamma}


def rms_norm_backward(dy, cache):
    xhat, r, gamma = cache["xhat"], cache["r"], cache["gamma"]
    g = dy * gamma
    dx = (g - xhat * (g * xhat).mean(axis=-1, keepdims=True)) / r
    return dx, sum_rows(dy * xhat)


def dyt(x, alpha, gamma, beta):
    # @step:4 DyT：γ ⊙ tanh(αx) + β，逐元素计算，不需要任何统计量；α 是一个可学习的标量
    t = np.tanh(alpha * x)  # @hl:tanh
    return gamma * t + beta, {"x": x, "t": t, "alpha": alpha, "gamma": gamma}


def dyt_backward(dy, cache):
    x, t, alpha, gamma = cache["x"], cache["t"], cache["alpha"], cache["gamma"]
    du = dy * gamma * (1.0 - t * t)  # 对 u = αx 的梯度：tanh′(u) = 1 − tanh²(u)
    # ⚠️ 链式法则别漏了 α：∂u/∂x = α，∂u/∂α = x；α 是标量，它的梯度要把所有元素加起来
    dx = alpha * du
    dalpha = np.sum(du * x)
    # 💡 |αx| 很大时 tanh 饱和，1 − t² ≈ 0，梯度几乎传不回去；归一化层不会饱和：输入放大 c 倍，梯度只按 1/c 缩小，方向信息还在；tanh 的 1-t^2 是指数衰减
    return dx, dalpha, sum_rows(dy * t), sum_rows(dy)
# @endregion
