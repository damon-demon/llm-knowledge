"""预训练蒸馏：带温度的 KL 蒸馏损失和它与交叉熵的混合、离线只存老师前 k 个概率时的两种做法（重新归一化、加一个「其余」桶）、存这些概率要多少字节，CPU 上的 PyTorch。"""
import torch
import torch.nn.functional as F

# 和本页图里（src/lib/kd-targets.ts）一样的玩具：上文「今天天气很」之后 10 个 token 上老师的分布，数据里下一个是「热」（从 0 数第 1 个）
TOY_TEACHER = torch.tensor([0.4, 0.25, 0.12, 0.08, 0.05, 0.04, 0.03, 0.015, 0.01, 0.005], dtype=torch.float64)
TOY_TARGET = 1
TOY_K = 3


# @region:main
def kd_loss(student_logits, teacher_logits, tau=1.0, lam=1.0, targets=None):
    # @step:1 两边的 logit 都除以温度 τ 再 softmax；KL(p_T ‖ p_S) 在整个词表上求和，再按位置平均
    log_ps = F.log_softmax(student_logits / tau, dim=-1)
    log_pt = F.log_softmax(teacher_logits / tau, dim=-1)
    kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1).mean()  # @hl:soft
    # 💡 乘 τ²：KL 对学生 logit 的梯度是 (p_S − p_T)/τ，乘了以后大致不随 τ 变
    soft = tau**2 * kl
    if lam == 1.0:
        return soft
    # @step:2 和数据里下一个 token 的交叉熵混合：(1 − λ)·交叉熵 + λ·τ²·KL，交叉熵用 τ = 1 的学生分布
    v = student_logits.shape[-1]
    ce = F.cross_entropy(student_logits.reshape(-1, v), targets.reshape(-1))  # @hl:hard
    return (1 - lam) * ce + lam * soft


def teacher_topk(teacher_logits, k):
    # @step:3 离线跑一遍老师：每个位置只存前 k 个 token 的下标和 log 概率（在整个词表上 softmax 以后取）
    if not (isinstance(k, int) and 1 <= k <= teacher_logits.shape[-1]):
        raise ValueError(f"k = {k} is not in [1, {teacher_logits.shape[-1]}]")
    vals, idx = F.log_softmax(teacher_logits, dim=-1).topk(k, dim=-1)
    return idx, vals


def topk_kd_loss(student_logits, topk_idx, topk_logprobs, mode):
    # @step:4 学生的分布仍在整个词表上，取出老师存下的那 k 个位置
    log_ps = F.log_softmax(student_logits, dim=-1)
    log_ps_k = log_ps.gather(-1, topk_idx)
    if mode == "renorm":
        # @step:5 重新归一化：前 k 个的概率除以它们的和，其余的 token 当作概率 0
        log_q = topk_logprobs.log_softmax(-1)  # @hl:renorm
        # ⚠️ 学生在前 k 个以外的概率也被往 0 压：学生已经等于老师时梯度还不是 0
        return (log_q.exp() * (log_q - log_ps_k)).sum(-1).mean()
    if mode != "bucket":
        raise ValueError(f"mode 只能是 renorm 或 bucket：{mode}")
    # @step:6 「其余」桶：前 k 个照抄，老师剩下的概率 r_T 合成一项，和学生在前 k 个以外的总概率 r_S 比
    q = topk_logprobs.exp()
    kl = (q * (topk_logprobs - log_ps_k)).sum(-1)
    if topk_idx.shape[-1] < student_logits.shape[-1]:
        r_t = (1 - q.sum(-1)).clamp_min(0)  # @hl:rest
        tail = torch.ones_like(log_ps, dtype=torch.bool).scatter(-1, topk_idx, False)
        log_r_s = log_ps.masked_fill(~tail, float("-inf")).logsumexp(-1)
        kl = kl + torch.xlogy(r_t, r_t) - r_t * log_r_s
    return kl.mean()


def topk_storage_bytes(tokens, k, idx_bytes=4, prob_bytes=2):
    # @step:7 每个 token 存 k 个下标和 k 个概率；存整个词表时下标就是位置，见 full_storage_bytes
    return tokens * k * (idx_bytes + prob_bytes)  # @hl:store


def full_storage_bytes(tokens, vocab, prob_bytes=2):
    return tokens * vocab * prob_bytes
# @endregion


def figure_readouts():
    """本页图里的读数：学生等于老师时，四种目标对学生 logit 的梯度各分量的绝对值之和（用 autograd 求），和留下、放进桶的概率。"""
    z_t = TOY_TEACHER.log().unsqueeze(0)
    idx, lp = teacher_topk(z_t, TOY_K)
    y = torch.tensor([TOY_TARGET])
    losses = {
        "hard": lambda z: kd_loss(z, z_t, lam=0.0, targets=y),
        "soft": lambda z: kd_loss(z, z_t),
        "renorm": lambda z: topk_kd_loss(z, idx, lp, "renorm"),
        "rest": lambda z: topk_kd_loss(z, idx, lp, "bucket"),
    }
    out = {}
    for name, f in losses.items():
        z = z_t.clone().requires_grad_(True)
        f(z).backward()
        out[name] = z.grad.abs().sum().item()
    kept = lp.exp().sum().item()
    return {"grad": out, "kept": kept, "rest": 1 - kept}
