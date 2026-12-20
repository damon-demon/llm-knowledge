"""后训练蒸馏（post-training-distillation 的手撕题）：序列级 KD、logit 蒸馏、on-policy 蒸馏的逐 token 奖励和损失（CPU 上的 PyTorch）。

图的 TypeScript 孪生是 src/lib/post-distill.ts，figure 和它的 ptdReadouts 逐个对上（那部分只用 math）。
"""
import math

import torch
import torch.nn.functional as F


def _check_tau(tau):
    if not tau > 0:
        raise ValueError(f'temperature {tau} must be positive')


# @region:main
def seq_kd_loss(student_logits, teacher_tokens):
    # @step:1 序列级蒸馏，老师先生成回答，学生在这些 token 上做普通的交叉熵（就是 SFT）
    logp = F.log_softmax(student_logits, dim=-1)
    return -logp.gather(-1, teacher_tokens.unsqueeze(-1)).squeeze(-1).mean()


def logit_kd_loss(student_logits, teacher_logits, tau=1.0):
    # @step:2 logit 蒸馏，每个位置在整个词表上算前向 KL(p_T‖p_S)
    _check_tau(tau)
    # ⚠️ 两边的 logits 都除以 τ；乘 τ² 让梯度的量级大致不随 τ 变
    log_s = F.log_softmax(student_logits / tau, dim=-1)
    log_t = F.log_softmax(teacher_logits / tau, dim=-1)
    kl = (log_t.exp() * (log_t - log_s)).sum(-1)
    return tau**2 * kl.mean()  # @hl:fwd


def token_reward(student_logp, teacher_logp):
    # @step:3 on-policy 蒸馏的逐 token 奖励，是老师和学生在学生采到的 token 上的 log 概率之差
    # ⚠️ 是 log p_T − log p_S：老师比学生更看好这个 token 时为正
    return teacher_logp - student_logp


def opd_loss(student_logits, tokens, teacher_logits):
    # @step:4 on-policy 蒸馏，学生自己采 token，老师只做一次前向打分
    idx = tokens.unsqueeze(-1)
    logp_s = F.log_softmax(student_logits, dim=-1).gather(-1, idx).squeeze(-1)
    logp_t = F.log_softmax(teacher_logits, dim=-1).gather(-1, idx).squeeze(-1)
    # ⚠️ 奖励不传梯度，只当权重乘在 log p_S 上（策略梯度）
    r = token_reward(logp_s, logp_t).detach()
    # 💡 折扣是 0：每个 token 只看自己的奖励，期望梯度就是逐 token 反向 KL 的梯度
    return -(r * logp_s).mean()  # @hl:rev


def reverse_kl(student_logits, teacher_logits):
    # @step:5 对照，在整个词表上精确算的逐 token 反向 KL(p_S‖p_T)
    log_s = F.log_softmax(student_logits, dim=-1)
    log_t = F.log_softmax(teacher_logits, dim=-1)
    return (log_s.exp() * (log_s - log_t)).sum(-1).mean()
# @endregion


# 图（和 src/lib/post-distill.ts 逐个对上，只用 math，不用 torch）
N = 12
SIG_T = 0.7
MUS = [k * 0.25 for k in range(45)]
SIGS = [0.5 + k * 0.25 for k in range(23)]
WS = [0.6, 0.7, 0.8, 0.9]
LOW = 0.01


def _normalise(v):
    z = sum(v)
    return [x / z for x in v]


def teacher(d, w):
    """老师：峰在 5.5 ∓ d/2（从 0 数），左边的峰占 w"""
    if not 0 < d <= 11:
        raise ValueError(f'peak distance {d} out of range')
    if not 0 < w < 1:
        raise ValueError(f'weight {w} must be in (0, 1)')
    c1, c2 = 5.5 - d / 2, 5.5 + d / 2

    def g(i, c):
        return math.exp(-((i - c) ** 2) / (2 * SIG_T * SIG_T))

    return _normalise([w * g(i, c1) + (1 - w) * g(i, c2) for i in range(N)])


def student(mu, sig):
    """学生：一个高斯形的峰，在 12 个 token 上归一化"""
    if not sig > 0:
        raise ValueError(f'sigma {sig} must be positive')
    return _normalise([math.exp(-((i - mu) ** 2) / (2 * sig * sig)) for i in range(N)])


def kl(p, q):
    """KL(p‖q)，p 为 0 的项算 0"""
    if len(p) != N or len(q) != N:
        raise ValueError(f'distributions over {len(p)} and {len(q)} tokens, not {N}')
    return sum(a * math.log(a / b) for a, b in zip(p, q) if a > 0)


def fit(t, direction):
    """网格上 KL 最小的学生：'fwd' 是 KL(t‖s)，'rev' 是 KL(s‖t)；先 μ 后 σ，严格更小才换"""
    if direction not in ('fwd', 'rev'):
        raise ValueError(f'direction {direction!r} must be fwd or rev')
    best = None
    for mu in MUS:
        for sig in SIGS:
            s = student(mu, sig)
            v = kl(t, s) if direction == 'fwd' else kl(s, t)
            if best is None or v < best[0]:
                best = (v, mu, sig, s)
    return best


def low_tokens(t):
    return [i for i, x in enumerate(t) if x < LOW]


def pct(x):
    return f'{100 * x:.1f}%'


def figure(d, w):
    """图里的读数（和 ptdReadouts 对上，位置从 1 数）"""
    t = teacher(d, w)
    low = low_tokens(t)
    f = fit(t, 'fwd')
    r = fit(t, 'rev')

    def mass(p):
        return sum(p[i] for i in low)

    return {
        'peaks': [f'{6.5 - d / 2:.1f}', f'{6.5 + d / 2:.1f}'],
        'nLow': len(low),
        'tLow': pct(mass(t)),
        'fwdAt': f'{f[1] + 1:.2f}',
        'fwdSig': f'{f[2]:.2f}',
        'fwdKL': f'{f[0]:.3f}',
        'fwdLow': pct(mass(f[3])),
        'revAt': f'{r[1] + 1:.2f}',
        'revSig': f'{r[2]:.2f}',
        'revKL': f'{r[0]:.3f}',
        'revLow': pct(mass(r[3])),
    }
