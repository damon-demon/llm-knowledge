"""两层 MLP + softmax 交叉熵：手写 forward 和 backward（NumPy）。"""

import numpy as np


# @region:main
def init_params(d_in, d_hidden, n_classes, seed=0):
    rng = np.random.default_rng(seed)
    # 💡 Kaiming 初始化：方差取 2/d_in。ReLU 把下一层输入的二阶矩减半，乘 2 正好补回来，各层 pre-activation 的方差大致不变
    return {
        "W1": rng.normal(0.0, np.sqrt(2.0 / d_in), (d_in, d_hidden)),
        "b1": np.zeros(d_hidden),
        "W2": rng.normal(0.0, np.sqrt(2.0 / d_hidden), (d_hidden, n_classes)),
        "b2": np.zeros(n_classes),
    }


def forward(params, x, y):
    # x: (B, D)；y: (B,) 类别下标
    # @step:1 forward：两层线性夹一个 ReLU，算出 logits
    z1 = x @ params["W1"] + params["b1"]  # (B, H) @hl:z1
    h = np.maximum(z1, 0.0)  # @hl:h
    z2 = h @ params["W2"] + params["b2"]  # (B, C) @hl:z2
    # @step:2 softmax + 交叉熵，取 batch 平均
    # ⚠️ 先减掉每行的最大值再取指数，否则 logits 一大，`exp` 就溢出成 inf
    shifted = z2 - z2.max(axis=1, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    B = x.shape[0]
    loss = -log_p[np.arange(B), y].mean()  # @hl:loss
    cache = {"x": x, "y": y, "z1": z1, "h": h, "p": np.exp(log_p)}
    return loss, cache


def backward(params, cache):
    x, y, z1, h, p = cache["x"], cache["y"], cache["z1"], cache["h"], cache["p"]
    B = x.shape[0]
    # @step:3 loss 对 logits：softmax 和交叉熵合起来求导，等于 (p − Y) / B
    dz2 = p.copy()
    dz2[np.arange(B), y] -= 1.0
    dz2 /= B  # (B, C) @hl:dz2
    # @step:4 第二层：先算参数梯度，再把梯度传回 h
    dW2 = h.T @ dz2  # (H, C) @hl:dw2
    db2 = dz2.sum(axis=0)
    dh = dz2 @ params["W2"].T  # (B, H) @hl:dh
    # @step:5 穿过 ReLU，再算第一层的参数梯度
    # 💡 ReLU 在 0 处的导数取 0：forward 时被截成 0 的单元，梯度在这里也被截断
    dz1 = dh * (z1 > 0)  # @hl:dz1
    dW1 = x.T @ dz1  # (D, H) @hl:dw1
    db1 = dz1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def sgd_step(params, grads, lr):
    for k in params:
        params[k] -= lr * grads[k]
# @endregion
