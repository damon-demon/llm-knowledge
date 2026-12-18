"""TD 学习（NumPy）：随机游走上常数步长的蒙特卡洛、TD(0)、TD(λ) 的前向和后向两种看法，悬崖上的 SARSA 和 Q-learning，Q-learning 的高估和 Double Q-learning。随机游走和 td-q-learning 页的图一样，随机数是 mulberry32.py。"""

import math

import numpy as np

from mulberry32 import mulberry32

TRUE = np.arange(1, 6) / 6  # 随机游走 A 到 E 的真值 1/6 到 5/6
ROWS, COLS = 4, 12  # 悬崖：4 × 12 的格子，起点在左下角、终点在右下角，两者之间的 10 格是悬崖
START, GOAL = (3, 0), (3, 11)
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))  # 上、下、左、右


def walk_episode(rng):
    """随机游走的一个回合：状态 1 到 5 是 A 到 E，从 C（3）出发，0 和 6 是终止状态。返回经过的状态和每一步的 reward。"""
    states = [3]
    while 0 < states[-1] < 6:
        states.append(states[-1] + (-1 if rng() < 0.5 else 1))
    return states, [1.0 if s == 6 else 0.0 for s in states[1:]]


def rms(V):
    """A 到 E 上的均方根误差。"""
    return math.sqrt(np.mean((V[1:6] - TRUE) ** 2))


def cliff_step(s, a):
    """悬崖上走一步：撞墙留在原地；掉下悬崖 reward −100、回到起点；其余每步 −1。返回 (下一个状态, reward, 是否到终点)。"""
    r = min(max(s[0] + MOVES[a][0], 0), ROWS - 1)
    c = min(max(s[1] + MOVES[a][1], 0), COLS - 1)
    if r == ROWS - 1 and 0 < c < COLS - 1:
        return START, -100.0, False
    return (r, c), -1.0, (r, c) == GOAL


def normal(rng):
    """标准正态（Box–Muller，用 1 − u 避开 log 0）。"""
    u1, u2 = rng(), rng()
    return math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(2.0 * math.pi * u2)


# @region:main
def mc_episode(V, states, rewards, eta):
    # @step:1 常数步长的蒙特卡洛：等回合结束拿到每一步之后的回报 R_t（代码里是 G），每次访问都把 V(s_t) 朝 R_t 挪 η；更新量都用回合开始时的 V 算
    returns = np.cumsum(rewards[::-1])[::-1]  # γ = 1
    delta = np.zeros_like(V)
    for s, G in zip(states[:-1], returns):
        delta[s] += eta * (G - V[s])  # @hl:mc
    return V + delta


def td0_episode(V, states, rewards, eta):
    # @step:2 TD(0)：每走一步就把 V(s) 朝 r + V(s′) 挪 η，V(s′) 用的是当前的估计（自举）；终止状态的 V 一直是 0
    V = V.copy()
    for s, s2, r in zip(states[:-1], states[1:], rewards):
        V[s] += eta * (r + V[s2] - V[s])  # @hl:td
    return V


def td_lambda_episode(V, states, rewards, eta, lam):
    # @step:3 TD(λ) 的后向看法：资格迹 e 记着最近访问过哪些状态，每一步的 TD 误差按 e 分给所有状态（γ = 1，在线更新）
    V = V.copy()
    e = np.zeros_like(V)
    for s, s2, r in zip(states[:-1], states[1:], rewards):
        delta = r + V[s2] - V[s]
        e *= lam
        e[s] += 1  # @hl:trace
        V += eta * delta * e
    return V


def lambda_returns(V, states, rewards, lam):
    # @step:4 前向看法：λ-回报把 n 步回报按 (1 − λ)λⁿ⁻¹ 加权；倒着递推 R^λ_t = r_t + (1 − λ) V(s_{t+1}) + λ R^λ_{t+1}（γ = 1），回合结束以后是 0
    G = np.zeros(len(rewards))
    nxt = 0.0
    for t in reversed(range(len(rewards))):
        nxt = rewards[t] + (1 - lam) * V[states[t + 1]] + lam * nxt
        G[t] = nxt
    return G


def offline_td_lambda(V, states, rewards, eta, lam):
    # 后向看法的离线版：迹照算，TD 误差都用回合开始时的 V，更新量攒到回合结束一起加
    # 💡 这样攒出来的更新量和每次访问都朝 λ-回报挪 η 的前向更新完全相等，测试逐个回合检查
    e = np.zeros_like(V)
    total = np.zeros_like(V)
    for s, s2, r in zip(states[:-1], states[1:], rewards):
        e *= lam
        e[s] += 1
        total += eta * (r + V[s2] - V[s]) * e
    return V + total


def epsilon_greedy(q, eps, rng):
    if rng() < eps:
        return int(rng() * len(q))
    return int(np.argmax(q))  # 并列取编号小的


def td_control(method, episodes, rng, eps=0.1, eta=0.5):
    # @step:5 SARSA 和 Q-learning 只差目标里下一个状态的值：SARSA 用行为策略真正选出的 a′（on-policy），Q-learning 用 max（off-policy）
    Q = np.zeros((ROWS, COLS, 4))
    totals = []
    for _ in range(episodes):
        s, total, done = START, 0.0, False
        a = epsilon_greedy(Q[s], eps, rng)
        while not done:
            s2, r, done = cliff_step(s, a)
            a2 = epsilon_greedy(Q[s2], eps, rng)
            nxt = 0.0 if done else (Q[s2][a2] if method == "sarsa" else Q[s2].max())
            Q[s][a] += eta * (r + nxt - Q[s][a])
            s, a, total = s2, a2, total + r
        totals.append(total)
    return Q, totals


def max_bias(double, episodes, rng, n_b=10, eps=0.1, eta=0.1):
    # @step:6 高估：A 往右直接结束（reward 0），往左到 B；B 的 n_b 个动作都结束，reward ~ N(−0.1, 1)，往左的真值是 −0.1
    # Double Q-learning 每步随机挑一组来更新：用这一组挑动作，用另一组估值
    Q = [[np.zeros(2), np.zeros(n_b)] for _ in range(2)]  # Q-learning 只用第 0 组

    def act(st):  # Double Q-learning 按两组的和选动作
        return epsilon_greedy(Q[0][st] + Q[1][st] if double else Q[0][st], eps, rng)

    left = []
    for _ in range(episodes):
        s, a = 0, act(0)
        left.append(a == 1)
        while True:
            if s == 1:
                r, s2 = -0.1 + normal(rng), None  # B 里的动作都结束
            else:
                r, s2 = 0.0, (1 if a == 1 else None)  # A：往右（0）结束，往左（1）到 B
            i = int(rng() < 0.5) if double else 0
            if s2 is None:
                nxt = 0.0
            elif double:
                nxt = Q[1 - i][s2][int(np.argmax(Q[i][s2]))]
            else:
                # ⚠️ Q-learning 用同一组估计既挑 B 里最大的动作、又给它估值，max 的期望偏高
                nxt = Q[0][s2].max()
            Q[i][s][a] += eta * (r + nxt - Q[i][s][a])
            if s2 is None:
                break
            s, a = s2, act(s2)
    return left
# @endregion


def walk_run(method, eta, lam=0.0, runs=100, episodes=100):
    """图里的一条曲线：第 r 次运行（r 从 0 数）用种子 r + 1，返回第 0 到 episodes 回合后的 RMS 误差（runs 次的平均）和第 1 次运行每个回合后的 V(A) 到 V(E)。"""
    curve = np.zeros(episodes + 1)
    first = []
    for run in range(runs):
        rng = mulberry32(run + 1)
        V = np.array([0.0] + [0.5] * 5 + [0.0])
        curve[0] += rms(V)
        if run == 0:
            first.append(V[1:6].copy())
        for k in range(1, episodes + 1):
            states, rewards = walk_episode(rng)
            if method == "mc":
                V = mc_episode(V, states, rewards, eta)
            elif method == "td":
                V = td0_episode(V, states, rewards, eta)
            else:
                V = td_lambda_episode(V, states, rewards, eta, lam)
            curve[k] += rms(V)
            if run == 0:
                first.append(V[1:6].copy())
    return curve / runs, first


def greedy_path(Q):
    """从起点按 Q 贪心地走（最多 100 步），返回这条路的总 reward 和经过的格子。"""
    s, total, path = START, 0.0, [START]
    while s != GOAL and len(path) <= 100:
        s, r, _ = cliff_step(s, int(np.argmax(Q[s])))
        total += r
        path.append(s)
    return total, path
