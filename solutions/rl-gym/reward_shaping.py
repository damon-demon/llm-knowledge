"""Reward shaping 的网格世界（NumPy）：基于势函数的 shaping 和一个可以反复领取的奖励格，用值迭代比较 shaping 前后的最优动作，
从起点出发走一遍，沿任意一条轨迹验证附加项的折扣和只剩首尾两项。值迭代和 Q 值从 rl-basics 的 `mdp_bellman` 导入（测试里的策略评估也是）。
网格和 reward-shaping 页的图一样：5 × 5，目标 (0, 2)、起点 (4, 2)、奖励格 (3, 1)，走进目标得 1，回合结束。"""

import numpy as np
from mdp_bellman import q_values, value_iteration

N = 5
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))  # 上、下、左、右（和 mdp_bellman 一样的顺序；并列时取靠前的）
GOAL, START, BONUS = 2, 22, 16  # 格子按行编号：(0, 2)、(4, 2)、(3, 1)
TOL = 1e-9


def grid():
    """确定的网格：P[s, a, s′] 是转移概率，r[s, a] 是 reward（走进目标得 1）；目标是终止状态，留在原地、reward 为 0。"""
    S = N * N
    P = np.zeros((S, 4, S))
    r = np.zeros((S, 4))
    for s in range(S):
        for a, (dr, dc) in enumerate(MOVES):
            if s == GOAL:
                P[s, a, s] = 1.0
                continue
            row, col = divmod(s, N)
            row2, col2 = row + dr, col + dc
            t = row2 * N + col2 if 0 <= row2 < N and 0 <= col2 < N else s  # 出界就留在原地
            P[s, a, t] = 1.0
            r[s, a] = 1.0 if t == GOAL else 0.0
    return P, r, np.arange(S) == GOAL


def distance():
    """到目标的曼哈顿距离。"""
    return np.array([abs(s // N - GOAL // N) + abs(s % N - GOAL % N) for s in range(N * N)], dtype=float)


# @region:main
def potential_shaping(P, r, phi, gamma, terminal):
    # @step:1 附加项 F(s, a, s′) = γΦ(s′) − Φ(s)，按转移概率取期望加到 r(s, a) 上
    shaped = r + gamma * P @ phi - phi[:, None]  # @hl:phi
    # ⚠️ 回合在终止状态结束、之后没有 reward：所有终止状态的 Φ 都要取 0，不然附加项的和多出一项 γ^T Φ(终止)
    shaped[terminal] = 0.0
    return shaped


def repeatable_bonus(P, r, cell, b):
    # @step:2 反例：每走到奖励格一次加 b，离开再回来还能再领（终止状态留在原地，领不到）
    return r + b * P[:, :, cell]  # @hl:bonus


def optimal_actions(P, r, gamma):
    # @step:3 值迭代求 V*，再算 Q*；离最大值不到 TOL 的动作都算最优
    V, _ = value_iteration(P, r, gamma, tol=1e-12)
    Q = q_values(P, r, V, gamma)
    # 💡 并列的动作要一起比，还要留一点容差：shaping 以后 Q 值整体平移，浮点误差会把本来并列的动作拆开
    return V, Q, Q >= Q.max(axis=1, keepdims=True) - TOL


def changed_states(best, best0, terminal):
    # @step:4 最优动作的集合和不加 shaping 时不一样的状态
    return [
        s
        for s in range(len(best))
        if not terminal[s] and not np.array_equal(best[s], best0[s])  # @hl:same
    ]


def rollout(P, best, start, terminal, max_steps=50):
    # @step:5 从起点按最优动作走（并列时取靠前的），走到终止状态、或者回到走过的格子（之后一直绕圈）就停
    s, path = start, [start]
    for _ in range(max_steps):
        s = int(P[s, int(best[s].argmax())].argmax())  # @hl:path
        path.append(s)
        if terminal[s] or s in path[:-1]:
            break
    return path


def discounted(rewards, gamma):
    # @step:6 一条轨迹的折扣回报 Σ_t γ^t r_t
    return sum(gamma**t * x for t, x in enumerate(rewards))
# @endregion
