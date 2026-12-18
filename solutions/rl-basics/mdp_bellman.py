"""MDP 和 Bellman 方程：策略评估（解线性方程）、值迭代、策略迭代，以及 LLM 的确定树上倒推（NumPy）。网格和树都和 mdp-bellman 页的图一样。"""

import numpy as np

N = 4  # 4×4 的网格，格子按行编号 0 到 15
GOAL, TRAP = 3, 7  # 右上角的终点（走进去 +1）和它下面的陷阱（走进去 −1），都是终止状态
STEP, GAMMA, SLIP = -0.04, 0.9, 0.1  # 走进别的格子的 reward、折扣、滑向每一侧的概率
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))  # 上、下、左、右
SIDES = ((2, 3), (2, 3), (0, 1), (0, 1))  # 每个动作会滑向的两侧
VOCAB = ("a", "b")
LEAF = (0.2, 0.6, 0.1, 0.9, 0.5, 0.4, 0.7, 0.3)  # 8 条长度 3 的回答（aaa 到 bbb）的 reward，是编的


def move(s, a):
    """从格子 s 朝方向 a 走一格，出界就留在原地。"""
    row, col = divmod(s, N)
    row, col = row + MOVES[a][0], col + MOVES[a][1]
    return row * N + col if 0 <= row < N and 0 <= col < N else s


def gridworld():
    """图里的网格：P[s, a, s′] 是转移概率，r[s, a] 是这一步的期望 reward；终止状态留在原地、reward 为 0。"""
    S = N * N
    P = np.zeros((S, 4, S))
    enter = np.full(S, STEP)
    enter[GOAL], enter[TRAP] = 1.0, -1.0
    for s in range(S):
        for a in range(4):
            if s in (GOAL, TRAP):
                P[s, a, s] = 1.0
                continue
            for b, p in ((a, 1 - 2 * SLIP), (SIDES[a][0], SLIP), (SIDES[a][1], SLIP)):
                P[s, a, move(s, b)] += p
    r = P @ enter
    r[[GOAL, TRAP]] = 0.0
    return P, r


def token_tree(prefix=""):
    """词表 {a, b}、长度 3 的确定树：内部节点是 {token: 子树}，叶子是那条回答的 reward。"""
    if len(prefix) == 3:
        return LEAF[int(prefix.replace("a", "0").replace("b", "1"), 2)]
    return {t: token_tree(prefix + t) for t in VOCAB}


def uniform_value(node):
    """均匀策略（每个 token 一样可能）下的 V^π：子节点的平均。"""
    if not isinstance(node, dict):
        return node
    return sum(uniform_value(c) for c in node.values()) / len(node)


# @region:main
def policy_evaluation(P, r, pi, gamma):
    # @step:1 策略评估：V^π = r^π + γP^π V^π 是一组线性方程，直接解 (I − γP^π) V = r^π
    P_pi = np.einsum("sa,sat->st", pi, P)  # P^π[s, s′] = Σ_a π(a|s) P(s′|s, a)
    r_pi = (pi * r).sum(axis=1)
    # 💡 γ < 1 时 I − γP^π 一定可逆：P^π 每行加起来是 1，特征值的模都不超过 1
    return np.linalg.solve(np.eye(len(r_pi)) - gamma * P_pi, r_pi)


def q_values(P, r, V, gamma):
    # Q(s, a) = r(s, a) + γ Σ_s′ P(s′|s, a) V(s′)
    return r + gamma * P @ V


def value_iteration(P, r, gamma, tol=1e-10, max_iter=100_000):
    # @step:2 值迭代：从 V₀ = 0 起反复做 Bellman 最优备份 V ← max_a Q，残差小于 tol 就停；返回 V* 和每一轮的 V_k
    V = np.zeros(r.shape[0])
    history = [V]
    for _ in range(max_iter):
        # ⚠️ 右边整个用上一轮的 V（同步）；边算边写回的 in-place 版本也收敛，但中间的 V_k 不是这些数
        V_new = q_values(P, r, V, gamma).max(axis=1)  # @hl:vi
        res = np.max(np.abs(V_new - V))  # @hl:res
        V = V_new
        history.append(V)
        if res < tol:
            return V, history
    raise RuntimeError("value iteration did not converge")


def greedy(P, r, V, gamma):
    # @step:3 对 V 贪心：每个状态取 Q 最大的动作，并列时取编号小的
    return np.argmax(q_values(P, r, V, gamma), axis=1)  # @hl:greedy


def policy_iteration(P, r, gamma):
    # @step:4 策略迭代：解出当前策略的 V^π，再对它贪心；策略不再变就停，返回 V、策略和轮数
    S, A = r.shape
    policy = np.zeros(S, dtype=int)
    for it in range(1, 1000):
        V = policy_evaluation(P, r, np.eye(A)[policy], gamma)
        new = greedy(P, r, V, gamma)
        # 💡 策略改进定理：对 V^π 贪心得到的 π′ 处处 V^π′ ≥ V^π；确定策略只有有限个，所以有限轮内停下
        if np.array_equal(new, policy):
            return V, policy, it
        policy = new
    raise RuntimeError("policy iteration did not converge")


def backward_induction(node):
    # @step:5 LLM 的确定树上倒推：叶子返回 reward，内部节点取子节点里最大的，同时记下最优的回答
    if not isinstance(node, dict):
        return node, ""  # @hl:leaf
    best_v, best_seq = None, None
    for token, child in node.items():
        v, seq = backward_induction(child)
        if best_v is None or v > best_v:  # @hl:backup
            best_v, best_seq = v, token + seq
    return best_v, best_seq
# @endregion
