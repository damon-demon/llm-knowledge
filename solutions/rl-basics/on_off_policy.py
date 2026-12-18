import numpy as np

GAMMA = 0.9
X = np.array([0.0, 1.0, 2.0])  # 3 个动作共用的一个特征 x_a（比如回答的长度）
R_TRUE = np.array([[0.0, 0.5, -1.0], [0.0, 0.5, -1.0]])  # 真实的 reward；a₃ 不在数据里


def features(s, a):
    """φ(s, a)：每个 (s, a) 一个独热的分量（6 维），加上所有动作共用的 x_a（第 7 维）。"""
    phi = np.zeros(7)
    phi[3 * s + a] = 1.0
    phi[6] = X[a]
    return phi


PHI = np.array([[features(s, a) for a in range(3)] for s in range(2)])  # 形状 [2, 3, 7]


def dataset(actions=(0, 1)):
    """s₀ 选一个动作到 s₁，s₁ 选一个动作结束；每个 (s, a) 一条 (s, a, r, s', done)。"""
    data = []
    for a in actions:
        data.append((0, a, R_TRUE[0, a], 1, False))
        data.append((1, a, R_TRUE[1, a], 1, True))
    return data


# @region:main
def q_values(w):
    # 线性的 Q：每个状态 3 个动作，形状 [2, 3]
    return PHI @ w


def bellman_targets(w, data, gamma=GAMMA):
    # @step:1 目标 r + γ max_a' Q(s', a')：一步的目标不需要重要性权重
    # ⚠️ max 也会挑到数据里没有的动作，它的 Q 只是外推出来的
    q = q_values(w)
    y = [r + (0.0 if done else gamma * q[s2].max()) for _, _, r, s2, done in data]  # @hl:target
    return np.array(y)


def offline_q_learning(data, iters=50, gamma=GAMMA):
    # @step:2 只用固定的数据：每轮先算目标，再用最小二乘拟合（最小范数解）
    A = np.array([PHI[s, a] for s, a, *_ in data])
    w = np.zeros(PHI.shape[-1])
    for _ in range(iters):
        y = bellman_targets(w, data, gamma)
        w = np.linalg.lstsq(A, y, rcond=None)[0]
    return w


def cql_penalty(w, data):
    # @step:3 保守惩罚 Σ_i [log Σ_a exp Q(s_i, a) − Q(s_i, a_i)]：压低所有动作，再抬回数据里的
    q = q_values(w)
    return sum(np.log(np.sum(np.exp(q[s]))) - q[s, a] for s, a, *_ in data)


def cql_penalty_grad(w, data):
    g = np.zeros_like(w)
    for s, a, *_ in data:
        q = PHI[s] @ w
        p = np.exp(q - q.max())
        p = p / p.sum()
        g += p @ PHI[s] - PHI[s, a]  # @hl:penalty
    return g


def cql_q_learning(data, alpha=0.1, iters=50, steps=200, lr=0.1, gamma=GAMMA):
    # @step:4 目标照旧，拟合时加上 α 倍的惩罚，用梯度下降解
    # 💡 数据里没有的动作只受惩罚，它的 Q 被一直往下压
    A = np.array([PHI[s, a] for s, a, *_ in data])
    w = np.zeros(PHI.shape[-1])
    for _ in range(iters):
        y = bellman_targets(w, data, gamma)
        for _ in range(steps):
            w = w - lr * (A.T @ (A @ w - y) + alpha * cql_penalty_grad(w, data))
    return w


def greedy(w):
    # @step:5 每个状态 Q 最大的动作
    return q_values(w).argmax(axis=1)
# @endregion


def true_return(policy, gamma=GAMMA):
    """按真实的 reward 算一个确定性策略从 s₀ 出发的回报。"""
    return R_TRUE[0, policy[0]] + gamma * R_TRUE[1, policy[1]]
