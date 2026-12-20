"""面向 RL 的 mid-training（NumPy）：K = 8 种解法的 softmax 策略，只有第 0 种是对的（reward 1，其余 0）。
mid-training 的接触度是正确解法的初始 logit，其余 logit 是 0。每一步按精确的期望策略梯度（不采样）做梯度上升，
记下成功率的曲线和第一次到某个成功率的步数。figure_readouts 与 mid-training-for-rl 页的图（src/lib/rl-exposure.ts）一样，是示意。"""

import math

import numpy as np

K = 8  # 解法的个数
CORRECT = 0  # 唯一对的那一种
FIGURE_EXPOSURES = tuple(range(-8, 2))  # 接触度的滑块，−8 到 1
FIGURE_LRS = (0.25, 0.5, 1, 2, 4)
FIGURE_STEPS = (20, 50, 100, 200, 400, 800)
FIGURE_REFS = (-6, -4, -2, 0)  # 灰色的参照曲线


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def rewards(k=K, correct=CORRECT):
    r = np.zeros(k)
    r[correct] = 1.0
    return r


def success(logits, rewards):
    """成功率 J = Σ_a π(a) R(a)。"""
    return softmax(logits) @ rewards


# @region:main
def initial_logits(exposure, k=K, correct=CORRECT):
    # @step:1 底座：mid-training 只抬高正确解法的 logit（接触度），其余 logit 是 0
    if not math.isfinite(exposure):
        raise ValueError(f"exposure {exposure} must be finite")
    z = np.zeros(k)
    # ⚠️ 加在 logit 上：初始成功率是 e^x / (e^x + K − 1)，不是 e^x / K
    z[correct] = exposure  # @hl:init
    return z


def expected_pg_step(logits, rewards, lr):
    # @step:2 精确的期望策略梯度：∇J = Σ_a π(a) R(a) ∇log π(a)，softmax 的 score ∇log π(a) 是 one-hot 减 π
    if not (lr > 0 and math.isfinite(lr)):
        raise ValueError(f"lr = {lr} must be positive")
    pi = softmax(logits)
    score = np.eye(len(pi)) - pi  # 第 a 行是 ∇log π(a)
    # 💡 合起来是 π ⊙ (R − J)：概率是 0 的解法，梯度也是 0，永远学不到
    grad = (pi * rewards) @ score  # @hl:grad
    return logits + lr * grad


def success_curve(exposure, lr, steps):
    # @step:3 从底座出发迭代 steps 步，第 t 个数是第 t 步的成功率（第 0 个是初始成功率）
    if not (isinstance(steps, int) and steps >= 0):
        raise ValueError(f"steps = {steps} must be a non-negative integer")
    r = rewards()
    z = initial_logits(exposure)
    curve = [success(z, r)]
    for _ in range(steps):
        z = expected_pg_step(z, r, lr)
        curve.append(success(z, r))
    return np.array(curve)  # @hl:end


def steps_to_threshold(initial_logit, lr, threshold=0.5, max_steps=10**6):
    # @step:4 成功率第一次不低于 threshold 的步数；max_steps 步以内到不了时返回 None
    r = rewards()
    z = initial_logits(initial_logit)
    for t in range(max_steps + 1):
        if success(z, r) >= threshold:  # @hl:half
            return t
        z = expected_pg_step(z, r, lr)
    return None
# @endregion


def fmt_pct(p):
    """百分数：不到 1% 时两位有效数字，1% 到 99% 一位小数，不低于 99% 两位小数。"""
    if not 0 <= p <= 1:
        raise ValueError(f"probability {p} out of range")
    v = 100 * p
    if v < 1:
        return f"{v:#.2g}%"
    if v < 99:
        return f"{v:.1f}%"
    return f"{v:.2f}%"


def figure_readouts(exposure, lr, steps):
    """图里的读数（字符串）。"""
    curve = success_curve(exposure, lr, steps)
    half = steps_to_threshold(exposure, lr)
    if half is None:
        raise ValueError(f"exposure {exposure} with lr = {lr} does not reach 50%")
    return {"init": fmt_pct(curve[0]), "half": str(half), "end": fmt_pct(curve[steps])}
