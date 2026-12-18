"""多轮 credit assignment 的玩具：三轮的搜索任务，四种优势估计。
每一轮发一个查询：好查询（g）找到一篇有用的文档，差查询（b）什么也找不到；三轮以后找到两篇或更多才答得对，奖励 1，否则 0。
策略每轮各以 1/2 选 g 和 b，状态是（第几轮 t，已经找到几篇 h）。图里的一组是 8 种走法各一条，
估计、示意的 critic、兄弟分支用的伪随机数和精确平均都和 src/lib/multi-turn-credit.ts 一样。"""
import itertools
import math
from fractions import Fraction

import numpy as np

T = 3
ACTIONS = ("g", "b")
GROUP = ["".join(p) for p in itertools.product(ACTIONS, repeat=T)]  # ggg、ggb、…、bbb


def play(actions):
    # 每一轮开始时的状态 (t, h) 和每一轮的奖励（只有最后一轮可能是 1）
    h, states = 0, []
    for t, a in enumerate(actions):
        states.append((t, h))
        h += a == "g"
    return states, [0.0] * (len(actions) - 1) + [1.0 if h >= 2 else 0.0]


def true_value(state):
    # 均匀策略下的 V(s)：从这一轮起所有走法的平均回报（分数，精确）
    t, h = state
    rest = ["".join(p) for p in itertools.product(ACTIONS, repeat=T - t)]
    return Fraction(sum(h + r.count("g") >= 2 for r in rest), len(rest))


def true_advantage(state, a):
    # A(s, a) = Q(s, a) − V(s)；环境是确定的，Q 就是下一个状态的 V（最后一轮是奖励）
    t, h = state
    h2 = h + (a == "g")
    q = Fraction(int(h2 >= 2)) if t == T - 1 else true_value((t + 1, h2))
    return q - true_value(state)


# @region:main
def trajectory_adv(returns):
    # @step:1 轨迹级（GRPO，不除标准差）：整条轨迹一个数，每一轮都用它
    r = np.asarray(returns, dtype=float)
    return r - r.mean()  # @hl:traj


def step_returns(rewards, gamma):
    # 从第 t 轮起的折扣回报
    out, g = [0.0] * len(rewards), 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + gamma * g
        out[t] = g
    return out


def gigpo_step_adv(trajs, gamma=1.0):
    # @step:2 锚状态：所有轨迹里状态相同的步放进一组，步级回报减去组内平均
    # trajs 里每条是 (states, rewards)，状态要能当 dict 的 key
    # 不同轮的步，只要状态相同也在一组
    rets = [step_returns(rw, gamma) for _, rw in trajs]
    groups = {}
    for (states, _), ret in zip(trajs, rets):
        for s, g in zip(states, ret):
            groups.setdefault(s, []).append(g)
    mean = {s: float(np.mean(v)) for s, v in groups.items()}
    out = []
    for (states, _), ret in zip(trajs, rets):
        # ⚠️ 只出现一次的状态，组里只有自己，步级优势是 0
        out.append([g - mean[s] for s, g in zip(states, ret)])  # @hl:gigpo
    return out


def gigpo_adv(trajs, omega=1.0, gamma=1.0):
    # GiGPO 用的优势：轨迹级的加上 ω 乘上步级的
    ep = trajectory_adv([sum(rw) for _, rw in trajs])
    st = gigpo_step_adv(trajs, gamma)
    return [[e + omega * a for a in row] for e, row in zip(ep, st)]


def turn_gae(rewards, values, gamma, lam):
    # @step:3 轮级 GAE：一轮是一步，δ_t = r_t + γV(s_{t+1}) − V(s_t)，最后一轮之后的 V 取 0
    adv, next_v, next_a = [0.0] * len(rewards), 0.0, 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_v - values[t]
        next_a = delta + gamma * lam * next_a  # @hl:gae
        adv[t], next_v = next_a, values[t]
    return adv


def expand_to_tokens(turn_adv, lengths):
    # 💡 一轮里的 token 共用这一轮的优势
    return np.repeat(np.asarray(turn_adv, dtype=float), lengths)


def branch_adv(own_return, sibling_returns):
    # @step:4 分叉：从这一轮开始时的状态再跑几条兄弟分支，自己的回报减去它们的平均
    return own_return - float(np.mean(sibling_returns))  # @hl:branch
# @endregion


def critic(state, w):
    # 示意的 critic：w = 0 时是真的 V，w = 1 时对每个状态都给起点的价值 1/2
    return (1 - w) * float(true_value(state)) + w * float(true_value((0, 0)))


class Lcg:
    # 兄弟分支用的伪随机数：x ← (75x + 74) mod 65537，x < 32769 时是 g
    def __init__(self, seed=1):
        self.x = seed

    def action(self):
        self.x = (75 * self.x + 74) % 65537
        return "g" if self.x < 32769 else "b"


def siblings(m_max=4, seed=1):
    # sibs[i][t][j]：第 i 条轨迹在第 t 轮的第 j 条兄弟分支从第 t 轮起的动作（前面照抄自己的）
    rng = Lcg(seed)
    return [[["".join(rng.action() for _ in range(T - t)) for _ in range(m_max)] for t in range(T)] for _ in GROUP]


def ret(actions):
    # 一条走法的回报（整数 0 或 1）
    return int(sum(play(actions)[1]))


def group_cells(kind, lam=0.5, w=0.5, m=1, group=GROUP):
    # 一组轨迹每一轮的优势，kind 是 traj、gigpo、gae、branch（分叉只用于图里那一组）
    trajs = [play(a) for a in group]
    if kind == "traj":
        return [[float(x)] * T for x in trajectory_adv([sum(rw) for _, rw in trajs])]
    if kind == "gigpo":
        return gigpo_step_adv(trajs)
    if kind == "gae":
        return [turn_gae(rw, [critic(s, w) for s in st], 1.0, lam) for st, rw in trajs]
    sibs = siblings()
    return [[branch_adv(ret(a), [ret(a[:t] + c) for c in sibs[i][t][:m]]) for t in range(T)] for i, a in enumerate(group)]


def signs(cells, group=GROUP):
    # (真实优势不是 0 的格子里符号对的, 这样的格子数, 真实优势是 0 的格子里估计不是 0 的, 这样的格子数)
    ok = n = flat_nonzero = flat = 0
    for a, row in zip(group, cells):
        for s, act, x in zip(play(a)[0], a, row):
            A = true_advantage(s, act)
            if A == 0:
                flat += 1
                flat_nonzero += abs(x) > 1e-12
            else:
                n += 1
                ok += (A > 0 and x > 1e-12) or (A < 0 and x < -1e-12)
    return ok, n, flat_nonzero, flat


def _compositions(n, k):
    # 把 n 分成 k 个非负整数的所有方式
    if k == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in _compositions(n - i, k - 1):
            yield (i,) + rest


def exact_mse(kind, lam=Fraction(1, 2), w=Fraction(1, 2), m=1, G=8):
    # (Â − A^π)² 的精确平均（分数）：自己是 8 种走法里的任一种，每一轮权重一样；
    # 轨迹级和锚状态在组里另外 G − 1 条独立采样的所有可能上平均，分叉在 m 条兄弟分支的所有可能上平均
    total = Fraction(0)
    for own in GROUP:
        states, rw = play(own)
        target = [true_advantage(s, a) for s, a in zip(states, own)]
        if kind in ("traj", "gigpo"):
            for c in _compositions(G - 1, len(GROUP)):
                p = Fraction(math.factorial(G - 1), math.prod(math.factorial(x) for x in c)) / len(GROUP) ** (G - 1)
                grp = [own] + [GROUP[k] for k in range(len(GROUP)) for _ in range(c[k])]
                rets = [Fraction(ret(a)) for a in grp]
                if kind == "traj":
                    row = [rets[0] - sum(rets) / G] * T
                else:
                    groups = {}
                    for a, r in zip(grp, rets):
                        for s in play(a)[0]:
                            groups.setdefault(s, []).append(r)
                    row = [rets[0] - sum(groups[s]) / len(groups[s]) for s in states]
                total += p * sum((x - y) ** 2 for x, y in zip(row, target))
        elif kind == "gae":
            vals = [(1 - w) * true_value(s) + w * true_value((0, 0)) for s in states]
            adv, next_v, next_a = [Fraction(0)] * T, Fraction(0), Fraction(0)
            for t in reversed(range(T)):
                next_a = Fraction(int(rw[t])) + next_v - vals[t] + lam * next_a
                adv[t], next_v = next_a, vals[t]
            total += sum((x - y) ** 2 for x, y in zip(adv, target))
        else:
            r = Fraction(ret(own))
            for t in range(T):
                rest = ["".join(p) for p in itertools.product(ACTIONS, repeat=T - t)]
                acc = Fraction(0)
                for tup in itertools.product(rest, repeat=m):
                    acc += (r - Fraction(sum(ret(own[:t] + c) for c in tup), m) - target[t]) ** 2
                total += acc / len(rest) ** m
    return total / (len(GROUP) * T)
