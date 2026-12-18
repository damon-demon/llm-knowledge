"""重要性采样（NumPy）：用行为策略 μ 采的样本估计目标策略 π 下的期望。普通、加权（自归一化）和截断的估计，有效样本量，χ² 散度，以及 T 步轨迹上整条权重和逐步（per-decision）的估计。PI、Q、R 和 importance-sampling 页的图一样：3 个一步生成完的回答，只有 y₃ 对。"""

import numpy as np

PI = np.array([0.1, 0.3, 0.6])  # 目标策略 π
Q = np.array([0.5, 0.3, 0.2])  # 图里偏移 s = 1 时的行为策略
R = np.array([0.0, 0.0, 1.0])  # 只有 y₃ 对（reward 1）


def behaviour(s):
    """图里的行为策略 μ = (1 − s)π + s·q。"""
    return (1 - s) * PI + s * Q


# @region:main
def chi2(pi, mu):
    # @step:1 χ²(π‖μ) = Σ π²/μ − 1，也就是 E_μ[ρ²] − 1；要求 π > 0 的地方 μ > 0
    return np.sum(pi**2 / mu) - 1  # @hl:chi2


def ordinary_is(rho, f):
    # @step:2 普通重要性采样：样本来自 μ，乘上 ρ = π/μ 再按样本数平均；μ = 0 的地方 π·f 都是 0 时对 E_π[f] 无偏
    return np.mean(rho * f)  # @hl:ord


def weighted_is(rho, f):
    # @step:3 加权（自归一化）：除以权重之和，不是样本数
    # 💡 有偏但一致：一个样本时就是 f 本身，偏差随样本数变小
    return np.sum(rho * f) / np.sum(rho)  # @hl:wis


def truncate_weights(rho, C):
    # @step:4 截断：大于 C 的权重换成 C，不超过 C 的不动
    return np.minimum(rho, C)  # @hl:trunc


def truncated_is(rho, f, C):
    # ⚠️ 期望比 E_π[f] 少了 E_μ[(ρ − C)₊ f]，用偏差换方差
    return np.mean(truncate_weights(rho, C) * f)


def ess(w):
    # @step:5 有效样本量 (Σw)²/Σw²：权重全相等时是样本数，只有一个不是 0 时是 1
    return np.sum(w) ** 2 / np.sum(w**2)  # @hl:ess


def trajectory_weights(rhos):
    # @step:6 每条轨迹到第 t 步为止的累积权重 ρ₀ρ₁⋯ρₜ（rhos 的形状是 [条数, T]）
    return np.cumprod(rhos, axis=1)  # @hl:prod


def full_trajectory_is(rhos, rewards):
    # @step:7 整条轨迹的权重乘上整条回报：每一步的奖励都乘上了它后面的比值
    return np.mean(trajectory_weights(rhos)[:, -1] * rewards.sum(axis=1))


def per_decision_is(rhos, rewards):
    # @step:8 逐步：第 t 步的奖励只乘到第 t 步为止的累积权重
    # 💡 后面的比值在 μ 下的条件期望是 1，不乘也还是对 E_π[Σ rₜ] 无偏；只有最后一步有奖励时和整条轨迹的一样
    return np.mean(np.sum(trajectory_weights(rhos) * rewards, axis=1))
# @endregion
