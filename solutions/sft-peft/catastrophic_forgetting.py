"""灾难性遗忘（catastrophic-forgetting 的可选解法，本页没有手撕题）：KL、成功率、KL 最小解、按概率的混合、EWC 和 L2-SP 的罚项（NumPy）。

图的 TypeScript 孪生是 src/lib/forgetting.ts，figure 和它的 cfReadouts 逐个对上。
"""
import math

import numpy as np

P0 = np.array([0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.06, 0.04])
CORRECT = np.array([False, True, False, False, True, False, True, False])  # 答案 2、5、7
TARGET_NAMES = ['答案 2', '答案 5', '答案 7', '均匀', '按底座']


def _dist(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or (p < 0).any() or abs(p.sum() - 1) > 1e-9:
        raise ValueError('expected a probability vector')
    return p


# @region:main
def kl(p, q):
    # @step:1 KL(p‖q) 是在 p 下的期望，p 为 0 的项算 0
    p, q = _dist(p), _dist(q)
    on = p > 0
    if (q[on] == 0).any():
        return math.inf
    # ⚠️ 顺序不能反：KL(π‖π0) 和 KL(π0‖π) 不一样
    return float(np.sum(p[on] * np.log(p[on] / q[on])))


def success(p, correct):
    # @step:2 新任务的成功率是放在正确回答上的概率
    return float(_dist(p)[np.asarray(correct, dtype=bool)].sum())  # @hl:succ


def kl_minimal_solution(pi0, correct, lam=1.0):
    # @step:3 只在正确集合 S 上有概率的分布里，KL(π‖π0) 最小的是底座在 S 上的条件分布
    pi0, correct = _dist(pi0), np.asarray(correct, dtype=bool)
    star = np.where(correct, pi0, 0.0) / pi0[correct].sum()
    # 💡 和底座混合以后仍是同样成功率下 KL 最小的：S 里按底座的比例放大，S 外按比例变小
    return mix(pi0, star, lam)  # @hl:proj


def sft_mix(pi0, target, lam):
    # @step:4 SFT 把概率推向示范的分布
    return mix(pi0, target, lam)  # @hl:sft


def mix(p, q, lam):
    # @step:5 按概率混合，λ = 0 是 p，λ = 1 是 q
    if not 0 <= lam <= 1:
        raise ValueError(f'lambda = {lam} must be in [0, 1]')
    # ⚠️ 在概率上插值，不是在 log 概率上
    return (1 - lam) * _dist(p) + lam * _dist(q)


def ewc_penalty(theta, theta_star, fisher, gamma):
    # @step:6 EWC 的罚项，每个参数按 Fisher 信息加权、离旧任务的解的平方，前面乘上 γ/2
    d = np.asarray(theta, dtype=float) - np.asarray(theta_star, dtype=float)
    return 0.5 * gamma * float(np.sum(np.asarray(fisher, dtype=float) * d * d))


def l2sp_penalty(theta, theta_0, alpha):
    # @step:7 L2-SP 的罚项就是 Fisher 全取 1 的 EWC，锚点是预训练的权重
    d = np.asarray(theta, dtype=float) - np.asarray(theta_0, dtype=float)
    return 0.5 * alpha * float(np.sum(d * d))
# @endregion


def target(i):
    """「SFT 目标」的五档：只给一个答案（2、5、7）、S 里均匀、按底座的比例"""
    if not (isinstance(i, (int, np.integer)) and 0 <= i < len(TARGET_NAMES)):
        raise ValueError(f'target {i} out of range')
    s = np.flatnonzero(CORRECT)
    if i < 3:
        return np.eye(len(P0))[s[i]]
    if i == 3:
        return CORRECT / CORRECT.sum()
    return kl_minimal_solution(P0, CORRECT, 1.0)


def pct(x):
    """百分数，一位小数（和 cfPct 一样）"""
    return f'{100 * x:.1f}%'


def figure(i, lam):
    """图里的读数（和 cfReadouts 对上）"""
    sft = sft_mix(P0, target(i), lam)
    proj = kl_minimal_solution(P0, CORRECT, lam)
    return {
        'succ': pct(success(sft, CORRECT)),
        'klProj': f'{kl(proj, P0):.3f}',
        'klSft': f'{kl(sft, P0):.3f}',
        'floor': f'{-math.log(success(P0, CORRECT)):.3f}',
    }
