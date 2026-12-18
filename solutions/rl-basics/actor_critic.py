"""Actor-critic（NumPy）：TD 误差、n 步优势，actor-critic 页那条 8 步的链上 n 步回报的偏差和方差（精确枚举），表格型的 TD(0) critic 和 one-step actor-critic。链和 actor-critic 页的图一样，网格是 mdp_bellman.py 的，随机数是 mulberry32.py。"""

from math import comb

import numpy as np

from mdp_bellman import GAMMA, GOAL, STEP, TRAP, gridworld

T = 8  # 图里的链：s_0 到 s_8（终点），每一步的 reward 以 1/2 的概率是 1、否则是 0，γ = 1
START = 12  # 网格的起点：左下角
TERMINAL = (GOAL, TRAP)


def chain_value(t, T=T):
    """链的真值 V(s_t) = (T − t)/2：还剩 T − t 步，每步 reward 的期望是 1/2。"""
    return 0.5 * (T - t)


def chain_critic(t, offset, sigma, eps, T=T):
    """critic 在 s_t 的估计：V(s_t) + (T − t)/T · (Δ + σε)，Δ 是系统偏差（参数名 offset），离终点越远误差越大，终点是 0。"""
    return chain_value(t, T) + (T - t) / T * (offset + sigma * eps)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def pick(p, u):
    """按概率 p 取一个下标，u 是 [0, 1) 里的随机数。"""
    return int(min(np.searchsorted(np.cumsum(p), u, side="right"), len(p) - 1))


def enter_reward():
    """走进每个格子的 reward：终点 +1、陷阱 −1、别的格子 STEP（和 mdp_bellman.gridworld 一样）。"""
    r = np.full(16, STEP)
    r[GOAL], r[TRAP] = 1.0, -1.0
    return r


# @region:main
def td_errors(rewards, values, gamma):
    # rewards: (T,)；values: (T + 1,)，values[T] 是最后一个状态之后的 V，回合结束时是 0
    # @step:1 TD 误差 δ_t = r_t + γV(s_{t+1}) − V(s_t)：V 是真值时，它对 (s_t, a_t) 的条件期望就是优势
    return rewards + gamma * values[1:] - values[:-1]  # @hl:td


def n_step_advantages(rewards, values, n, gamma):
    # @step:2 n 步优势：n 步的 reward 加上 γⁿV(s_{t+n})，再减去 V(s_t)；离结尾不到 n 步时用到结尾为止的回报
    L = len(rewards)
    adv = np.zeros(L)
    for t in range(L):
        k = min(n, L - t)
        ret = sum(gamma**i * rewards[t + i] for i in range(k)) + gamma**k * values[t + k]  # @hl:nstep
        adv[t] = ret - values[t]
    # 💡 n = 1 就是 TD 误差，n ≥ L 是蒙特卡洛回报减 V；GAE 是各个 n 按 (1 − λ)λ^{n−1} 加权的平均
    return adv


def chain_error(n, offset, sigma, T=T):
    # @step:3 链上从 s_0 出发的 n 步回报估 V(s_0)：枚举 n 步 reward 之和 j（二项分布）和 ε = ±1，精确算偏差和方差
    vals, probs = [], []
    for j in range(n + 1):
        for eps in (-1, 1):
            vals.append(j + chain_critic(n, offset, sigma, eps, T))
            probs.append(comb(n, j) / 2**n / 2)
    vals, probs = np.array(vals), np.array(probs)
    mean = probs @ vals
    bias = mean - chain_value(0, T)  # @hl:bias
    var = probs @ (vals - mean) ** 2  # @hl:var
    return bias, var


def critic_step(V, s, r, s2, done, gamma, eta):
    # @step:4 TD(0) 的 critic：朝 TD 目标 r + γV(s′) 走一步；回合结束时 V(s′) 取 0
    delta = r + (0.0 if done else gamma * V[s2]) - V[s]
    V[s] += eta * delta
    return delta


def actor_critic(episodes, rng, eta_actor=0.5, eta_critic=0.2, max_steps=1000):
    # @step:5 表格型的 one-step actor-critic：每走一步，critic 用 TD 误差更新 V，actor 沿 δ∇log π 更新这一格的 logits
    P, _ = gridworld()
    enter = enter_reward()
    theta, V = np.zeros((16, 4)), np.zeros(16)
    for _ in range(episodes):
        s = START
        for _ in range(max_steps):
            if s in TERMINAL:
                break
            p = softmax(theta[s])
            a = pick(p, rng())
            s2 = pick(P[s, a], rng())
            delta = critic_step(V, s, enter[s2], s2, s2 in TERMINAL, GAMMA, eta_critic)
            # ⚠️ 这里没乘 γ^t：严格按折扣目标求梯度时第 t 步要乘 γ^t（Sutton & Barto 13.5 节伪代码里的 I），常见的实现大多不乘
            theta[s] += eta_actor * delta * (np.eye(4)[a] - p)
            s = s2
    return theta, V


# @endregion


def td0_critic(pi, episodes, rng, eta):
    """固定策略 pi（16 × 4 的概率）下，从起点跑 episodes 个回合的 TD(0)，返回 V。"""
    P, _ = gridworld()
    enter = enter_reward()
    V = np.zeros(16)
    for _ in range(episodes):
        s = START
        while s not in TERMINAL:
            a = pick(pi[s], rng())
            s2 = pick(P[s, a], rng())
            critic_step(V, s, enter[s2], s2, s2 in TERMINAL, GAMMA, eta)
            s = s2
    return V


def chain_curves(offset, sigma, T=T):
    """n = 1 到 T 的偏差平方、方差和 MSE（图里的三条曲线）。"""
    rows = [chain_error(n, offset, sigma, T) for n in range(1, T + 1)]
    bias2 = np.array([bias**2 for bias, _ in rows])
    var = np.array([v for _, v in rows])
    return bias2, var, bias2 + var


def best_n(offset, sigma, T=T):
    """MSE 最小的 n；几个 n 的 MSE 相差不到 1e-12 时取最小的那个（和 src/lib/actor-critic.ts 的 acBest 一样）。"""
    mse = chain_curves(offset, sigma, T)[2]
    return int(np.flatnonzero(mse <= mse.min() + 1e-12)[0]) + 1
