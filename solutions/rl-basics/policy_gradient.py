"""策略梯度（NumPy）：词表 {A, B, C}、长度 2 的玩具策略上，枚举 9 条回答得到的精确梯度、score function、REINFORCE 的估计、reward-to-go、代理 loss 和只在对的回答上做 SFT。策略、reward 和 4 条样本都和 policy-gradient 页的图一样。"""

import numpy as np

VOCAB = "ABC"
P1 = np.array([0.5, 0.3, 0.2])  # 第 1 个 token 的分布
P2 = np.array([[0.6, 0.2, 0.2], [0.5, 0.3, 0.2], [0.3, 0.1, 0.6]])  # 第 2 个 token 的分布，第 i 行接在第 i 个 token 后面
CORRECT = ("AB", "BA", "BC", "CA", "CC")  # verifier 判对的 5 条回答，reward 1，其余 0
SAMPLES = ("AA", "BA", "CC", "AC")  # 图里固定的 4 条样本
BETA = 0.5  # 第 ④ 步每个 token 的 KL 惩罚的系数，参考策略是均匀分布


def init_logits():
    """图里的策略：logits 取概率的对数，softmax 以后正好是 P1、P2。"""
    return np.log(P1), np.log(P2)


def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def answers():
    """9 条回答，按 AA、AB、……、CC 的顺序。"""
    return [a + b for a in VOCAB for b in VOCAB]


def reward(y):
    return 1.0 if y in CORRECT else 0.0


def index(y):
    return VOCAB.index(y[0]), VOCAB.index(y[1])


def log_prob(z1, z2, y):
    """log π(y) = log π(y₁) + log π(y₂ | y₁)。"""
    i, j = index(y)
    return log_softmax(z1)[i] + log_softmax(z2[i])[j]


def objective(z1, z2, R=reward):
    """J = Σ_y π(y) R(y)，枚举 9 条回答。"""
    return sum(np.exp(log_prob(z1, z2, y)) * R(y) for y in answers())


def token_rewards(z1, z2, y, beta=BETA, cost=0.0):
    """每个 token 的 reward：KL 惩罚 −β log(π / π_ref)（π_ref 是均匀分布）减去每个 token 的固定代价 cost，结果奖励加在最后一个 token 上。惩罚当成数，不对它求导。"""
    i, j = index(y)
    r1 = -beta * (log_softmax(z1)[i] + np.log(3.0)) - cost
    r2 = -beta * (log_softmax(z2[i])[j] + np.log(3.0)) - cost + reward(y)
    return r1, r2


def pick(p, u):
    """逆 CDF：累积概率第一次超过 u 的下标。"""
    return int(min(np.searchsorted(np.cumsum(p), u, side="right"), len(p) - 1))


def sample(z1, z2, rng):
    """按策略采一条回答：先采第 1 个 token，再按它那一行采第 2 个；rng 是 mulberry32。"""
    i = pick(np.exp(log_softmax(z1)), rng())
    j = pick(np.exp(log_softmax(z2[i])), rng())
    return VOCAB[i] + VOCAB[j]


def flat(g1, g2):
    return np.concatenate([g1, g2.ravel()])


# @region:main
def score(z1, z2, y):
    # @step:1 score function：log softmax 对 logits 的梯度是 one-hot 减概率；第 2 个 token 只动 z2 的第 y₁ 行
    i, j = index(y)
    p1, p2 = np.exp(log_softmax(z1)), np.exp(log_softmax(z2))
    g1 = np.eye(3)[i] - p1  # @hl:score
    g2 = np.zeros((3, 3))
    g2[i] = np.eye(3)[j] - p2[i]
    return g1, g2  # 两个 token 的 ∇log π，加起来就是整条回答的


def exact_gradient(z1, z2, R=reward):
    # @step:2 精确的梯度：枚举全部回答，∇J = Σ_y π(y) R(y) ∇log π(y)（对数导数技巧；按状态归并就是策略梯度定理）
    g1, g2 = np.zeros(3), np.zeros((3, 3))
    for y in answers():
        w = np.exp(log_prob(z1, z2, y)) * R(y)  # @hl:exact
        s1, s2 = score(z1, z2, y)
        g1, g2 = g1 + w * s1, g2 + w * s2
    return g1, g2


def reinforce(z1, z2, samples, R=reward, shift=0.0):
    # @step:3 REINFORCE：采样代替枚举，样本上 R ∇log π 的平均是 ∇J 的无偏估计；shift 给每条的 reward 加一个常数
    g1, g2 = np.zeros(3), np.zeros((3, 3))
    for y in samples:
        s1, s2 = score(z1, z2, y)
        c = R(y) + shift  # @hl:est
        g1, g2 = g1 + c * s1, g2 + c * s2
    # 💡 加常数不改变期望（E[∇log π] = 0），但会改变每一次的估计和它的方差
    return g1 / len(samples), g2 / len(samples)


def per_token(z1, z2, y, to_go=True, beta=BETA, cost=0.0):
    # @step:4 每个 token 都有 reward（KL 惩罚）时，第 t 个 token 的 score 乘从第 t 步起的回报 R_t（reward-to-go）
    r1, r2 = token_rewards(z1, z2, y, beta, cost)
    s1, s2 = score(z1, z2, y)
    # ⚠️ 不能反过来去掉后面的 reward：第 1 个 token 会影响 r₂，去掉就有偏
    c2 = r2 if to_go else r1 + r2  # @hl:rtg
    return (r1 + r2) * s1, c2 * s2


def surrogate_loss(z1, z2, samples, R=reward, shift=0.0):
    # @step:5 代理 loss：−mean((R + shift) · log π)，把 R 当成常数求导，梯度就是 −REINFORCE 的估计；它的值不说明策略好坏
    return -np.mean([(R(y) + shift) * log_prob(z1, z2, y) for y in samples])  # @hl:loss


def sft_on_correct(z1, z2, samples, R=reward):
    # @step:6 只在 reward 为 1 的样本上做 SFT：方向是 REINFORCE 的估计除以对的比例 Ĵ，样本多时在估 ∇log J
    keep = [y for y in samples if R(y) == 1.0]
    g1, g2 = np.zeros(3), np.zeros((3, 3))
    if not keep:
        return g1, g2  # 一条都不对就不更新
    for y in keep:
        s1, s2 = score(z1, z2, y)
        g1, g2 = g1 + s1, g2 + s2  # @hl:sft
    return g1 / len(keep), g2 / len(keep)
# @endregion


def variance(estimator, z1, z2):
    """单条样本的估计在 12 个 logit 上的方差之和（协方差矩阵的迹），按 π 精确平均。estimator(y) 返回 (g1, g2)。"""
    ys = answers()
    p = np.array([np.exp(log_prob(z1, z2, y)) for y in ys])
    g = np.array([flat(*estimator(y)) for y in ys])
    mean = p @ g
    return float(p @ ((g - mean) ** 2).sum(axis=1)), mean
