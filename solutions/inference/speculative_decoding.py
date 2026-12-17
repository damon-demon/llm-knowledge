"""投机解码：草稿模型先写 γ 个 token，目标模型一次前向算出这 γ 个位置和后面一个位置的分布；从左到右按 min(1, p/q)
接受，第一个被拒的位置从残差分布重采，全部接受时再多采一个。NumPy。精确的拒绝采样下，写出的 token 和直接从目标
模型采样同分布（2211.17192 附录 A.1）。expected_tokens、speedup、best_gamma 和 speculative-decoding 页的图是同一套公式。"""
import numpy as np


# @region:main
def residual_distribution(p, q):
    # @step:1 被拒以后的分布：max(0, p − q) 归一化（p 是目标模型的分布，q 是草稿模型的）
    r = np.maximum(p - q, 0.0)
    return r / r.sum()


def verify(p_rows, q_rows, tokens, rng):
    # @step:2 验证：p_rows 是目标模型在 γ 个草稿位置和后面一个位置的分布（γ + 1 行），q_rows 是草稿的（γ 行）
    out = []
    for p, q, x in zip(p_rows, q_rows, tokens):
        # ⚠️ 按 min(1, p/q) 的概率接受；只看 x 是不是 p 里最大的，就成了 greedy 验证，采样时不再无损
        if rng.random() < min(1.0, p[x] / q[x]):  # @hl:accept
            out.append(int(x))
        else:
            out.append(int(rng.choice(p.size, p=residual_distribution(p, q))))
            return out
    # 💡 全部接受：目标模型在后面一个位置的分布已经算好，再采一个，这一轮写出 γ + 1 个
    out.append(int(rng.choice(p_rows[-1].size, p=p_rows[-1])))
    return out


def speculative_step(target_probs, draft_probs, prefix, gamma, rng):
    # @step:3 一轮：草稿模型自回归地写 γ 个；目标模型的 γ + 1 行在真实系统里是一次前向（这里逐个调用，结果一样）
    ctx, tokens, q_rows = list(prefix), [], []
    for _ in range(gamma):
        q = draft_probs(ctx)
        x = int(rng.choice(q.size, p=q))
        q_rows.append(q)
        tokens.append(x)
        ctx.append(x)
    p_rows = [target_probs(list(prefix) + tokens[:i]) for i in range(gamma + 1)]
    return verify(p_rows, q_rows, tokens, rng)


def generate(target_probs, draft_probs, prefix, gamma, n, rng):
    # @step:4 一轮一轮地写到 n 个 token，返回 token 和调用目标模型的轮数（每轮至少写出 1 个）
    out, rounds = [], 0
    while len(out) < n:
        out += speculative_step(target_probs, draft_probs, list(prefix) + out, gamma, rng)
        rounds += 1
    return out[:n], rounds


def acceptance_rate(p, q):
    # @step:5 一个草稿 token 被接受的概率：sum(min(p, q)) = 1 − 总变差距离，两个分布越像越接近 1
    return float(np.minimum(p, q).sum())


def expected_tokens(alpha, gamma):
    # @step:6 每轮平均写出的 token 数（接受长度 τ）：假设每个位置被接受的概率都是 alpha、相互独立
    if alpha >= 1:
        return gamma + 1
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)  # @hl:tokens


def speedup(alpha, gamma, c):
    # @step:7 相对逐个解码的加速：一轮的时间是 gamma * c + 1（以目标模型一次前向为 1）
    return expected_tokens(alpha, gamma) / (gamma * c + 1)  # @hl:speedup


def best_gamma(alpha, c, max_gamma=8):
    # @step:8 1 到 max_gamma 里加速最大的草稿长度，一样大时取小的
    best = 1
    for g in range(2, max_gamma + 1):
        if speedup(alpha, g, c) > speedup(alpha, best, c) + 1e-12:
            best = g
    return best  # @hl:best
# @endregion
