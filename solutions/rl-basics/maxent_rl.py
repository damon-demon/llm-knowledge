"""熵正则和 KL 正则的 RL（NumPy）：一步的 Gibbs 策略和 soft 价值，表格 MDP 上的 soft 值迭代，以及 LLM 的确定树上的 soft Bellman 回传。R、PI_REF 和树上的 reward 和 maxent-rl 页的图一样。"""

import numpy as np

R = np.array([1.0, 0.8, 0.6, 0.3, 0.0])  # 一道题的 5 个回答的 reward，是编的
PI_REF = np.array([0.02, 0.08, 0.3, 0.4, 0.2])  # 参考策略：reward 最高的回答它很少给
VOCAB = ("a", "b")
LEAF = {"aa": 0.8, "ab": 0.7, "ba": 1.0, "bb": 0.0}  # 两步的树：4 条回答的 reward，是编的


def tree(prefix=""):
    """词表 {a, b}、长度 2 的确定树：内部节点是 {token: 子树}，叶子是那条回答的 reward。"""
    if len(prefix) == 2:
        return LEAF[prefix]
    return {t: tree(prefix + t) for t in VOCAB}


# @region:main
def gibbs_policy(q, pi_ref, beta):
    # @step:1 KL 正则的最优策略：max_π E_π[q] − β·KL(π‖π_ref) 的解是 π* ∝ π_ref·e^{q/β}；最后一维是动作
    z = np.log(pi_ref) + q / beta  # @hl:gibbs
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def soft_value(q, pi_ref, beta):
    # @step:2 最大值是 soft 价值 β log Σ π_ref e^{q/β}：β → 0 时趋于 π_ref > 0 的动作里最大的 q，β → ∞ 时趋于 E_π_ref[q]
    # ⚠️ 先减去最大的 q 再取 exp：q/β 超过 709 时 e^{q/β} 在 float64 里溢出（比如 q = 1、β = 0.001）
    # ⚠️ 最大值只在 π_ref > 0 的动作里取：不然 β 小时求和下溢成 0，log 得到 −inf
    m = np.max(np.where(pi_ref > 0, q, -np.inf), axis=-1)
    e = np.exp(np.where(pi_ref > 0, q - m[..., None], -np.inf) / beta)
    return m + beta * np.log(np.sum(pi_ref * e, axis=-1))  # @hl:soft


def soft_value_iteration(P, r, pi_ref, beta, gamma, tol=1e-10, max_iter=100_000):
    # @step:3 表格 MDP 上的 soft 值迭代：Q = r + γPV，V ← β log Σ_a π_ref(a|s) e^{Q(s, a)/β}；返回 V、Q 和 Gibbs 策略
    V = np.zeros(r.shape[0])
    for _ in range(max_iter):
        Q = r + gamma * P @ V
        V_new = soft_value(Q, pi_ref, beta)
        # 💡 soft 价值对 Q 是 1-Lipschitz 的（sup 范数），所以这个备份和普通的一样是 γ-压缩
        if np.max(np.abs(V_new - V)) < tol:
            Q = r + gamma * P @ V_new
            return V_new, Q, gibbs_policy(Q, pi_ref, beta)
        V = V_new
    raise RuntimeError("soft value iteration did not converge")


def soft_backup(node, beta):
    # @step:4 LLM 的确定树上的 soft Bellman：叶子返回 reward，内部节点对子节点的价值取 soft 价值（参考策略均匀）
    if not isinstance(node, dict):
        return node
    v = np.array([soft_backup(c, beta) for c in node.values()])
    return float(soft_value(v, np.full(len(v), 1 / len(v)), beta))  # @hl:backup


def sequence_probs(node, beta, prefix="", p=1.0):
    # @step:5 每个节点按子节点的 soft 价值取 Gibbs 策略，一路乘下来是每条回答的概率
    # 💡 乘出来就是整条回答上的闭式解 π_ref(y)·e^{R(y)/β}/Z：逐 token 的 soft 最优和整条回答的 KL 正则最优是同一个策略
    if not isinstance(node, dict):
        return {prefix: p}
    v = np.array([soft_backup(c, beta) for c in node.values()])
    pi = gibbs_policy(v, np.full(len(v), 1 / len(v)), beta)
    out = {}
    for (t, c), q in zip(node.items(), pi):
        out.update(sequence_probs(c, beta, prefix + t, p * q))  # @hl:seq
    return out
# @endregion
