"""Transformer 的 FFN：标准的两层 FFN 和 SwiGLU FFN（NumPy），以及 Llama 取隐藏维度的规则。"""

import numpy as np


def n_params(params):
    return sum(w.size for w in params.values())


def init_ffn(d, hidden, seed=0):
    rng = np.random.default_rng(seed)
    return {"W1": rng.standard_normal((d, hidden)) / np.sqrt(d), "W2": rng.standard_normal((hidden, d)) / np.sqrt(hidden)}


def init_swiglu(d, hidden, seed=0):
    rng = np.random.default_rng(seed)
    w = lambda m, n: rng.standard_normal((m, n)) / np.sqrt(m)
    return {"W_gate": w(d, hidden), "W_up": w(d, hidden), "W_down": w(hidden, d)}


# @region:main
def silu(x):
    # SiLU（也叫 Swish）：x · σ(x)
    return x / (1.0 + np.exp(-x))


def ffn(x, W1, W2):
    # @step:1 标准 FFN：升到 4d，过激活函数，再降回 d；每个 token 单独算
    return np.maximum(x @ W1, 0.0) @ W2  # W1: (d, 4d)，W2: (4d, d)


def swiglu_ffn(x, W_gate, W_up, W_down):
    # @step:2 SwiGLU：两路投影，一路过 SiLU 当「门」，逐元素相乘后再降维
    # ⚠️ SiLU 只作用在 gate 那一路。从零训练时两路对称，写反了只是换个名字；加载 Llama 的权重时就全错了，测试也会失败
    gate = silu(x @ W_gate)  # (..., hidden) @hl:gate
    up = x @ W_up  # (..., hidden) @hl:up
    return (gate * up) @ W_down  # W_gate, W_up: (d, hidden)，W_down: (hidden, d) @hl:down


def swiglu_hidden(d, multiple_of=256, multiplier=1.0):
    # @step:3 隐藏维度：先取 4d 的 2/3，让 3 个矩阵的参数量等于标准 FFN 的 2 个，再向上取整到 multiple_of 的倍数
    # 💡 Llama 2 7B：8 × 4096 / 3 = 10922.7，截断成 10922，再向上取整到 256 的倍数是 11008；Llama 3 8B 再乘 1.3、取整到 1024 的倍数，得到 14336
    hidden = int(2 * (4 * d) / 3)
    hidden = int(multiplier * hidden)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)
# @endregion
