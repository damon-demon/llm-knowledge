import numpy as np

GAMMA = 0.5
R = np.array([[1.0, 0.0], [2.0, 0.0]])  # 第二步的奖励：s₁ 的两个动作、s₂ 的两个动作
P0 = np.array([[0.5, 0.5], [0.9, 0.1], [0.2, 0.8]])  # 旧策略：s₀（去 s₁ / 去 s₂）、s₁、s₂


def policy(z):
    """三个状态各自的 softmax，z 的形状是 [3, 2]。"""
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def value(p):
    """J = Σ_a π(a|s₀)·γ·V(s_a)，V(sᵢ) = Σ_b π(b|sᵢ)R(sᵢ, b)。"""
    v = (p[1:] * R).sum(axis=1)
    return float(p[0] @ (GAMMA * v))


def advantages(p):
    """A(s₀, a) = γV(s_a) − J，A(sᵢ, b) = R(sᵢ, b) − V(sᵢ)。"""
    v = (p[1:] * R).sum(axis=1)
    return np.vstack([GAMMA * v - value(p), R - v[:, None]])


def visits(p):
    """折扣的状态访问频率 d(s) = Σ_t γ^t Pr(s_t = s)，不归一化：d(s₀) = 1，d(sᵢ) = γπ(去 sᵢ|s₀)。"""
    return np.array([1.0, GAMMA * p[0, 0], GAMMA * p[0, 1]])


# @region:main
def softmax_fisher(pi):
    # @step:1 一个状态上 softmax 对 logits 的 Fisher 矩阵：E[∇log π ∇log πᵀ] = diag(π) − ππᵀ
    return np.diag(pi) - np.outer(pi, pi)


def fisher_vector_product(p, w, v):
    # 平均 KL 的 Fisher（各状态按 w 加权、分块对角）乘一个向量，不用存下整个矩阵
    v = v.reshape(p.shape)
    return np.concatenate([w[s] * softmax_fisher(p[s]) @ v[s] for s in range(len(p))])


def conjugate_gradient(Fvp, g, iters=10, tol=1e-12):
    # @step:2 共轭梯度：只用 F 乘向量，解 F x = g
    # ⚠️ softmax 的 F 是奇异的（logits 加常数不改变策略），从 0 出发得到的是最小范数的解
    x = np.zeros_like(g)
    r = g.copy()
    d = r.copy()
    rr = r @ r
    for _ in range(iters):
        if rr < tol:
            break
        Fd = Fvp(d)
        a = rr / (d @ Fd)
        x += a * d
        r -= a * Fd
        rr, rr_old = r @ r, rr
        d = r + (rr / rr_old) * d
    return x


def mean_kl(p_old, p_new, w):
    # 按状态的权重 w 平均的 KL(π_old‖π_new)
    return float(w @ np.sum(p_old * np.log(p_old / p_new), axis=1))  # @hl:kl


def surrogate(p_new, A, d):
    # 代理目标 L − J(θ)：旧策略的状态分布 d，新策略的动作
    return float(np.sum(d[:, None] * p_new * A))  # @hl:surr


def natural_gradient_step(z, g, Fvp, eta):
    # @step:3 自然梯度的一步：θ + η F⁻¹g
    return z + eta * conjugate_gradient(Fvp, g).reshape(z.shape)


def trpo_step(z, g, Fvp, kl_fn, surr_fn, max_kl=0.01, backtracks=10):
    # @step:4 方向 x = F⁻¹g；最大步长让二次近似的 KL 正好是 δ：½η²xᵀFx = δ
    x = conjugate_gradient(Fvp, g)
    eta = np.sqrt(2 * max_kl / (x @ Fvp(x)))  # @hl:step
    for _ in range(backtracks):
        # @step:5 回溯线搜索：真实的 KL 超了、或代理目标没变好，就把步长减半
        # 💡 二次近似只在小步长时准，线搜索查的是真实的 KL
        z_new = z + eta * x.reshape(z.shape)
        if kl_fn(z_new) <= max_kl and surr_fn(z_new) > 0:
            return z_new
        eta *= 0.5
    return z
# @endregion
