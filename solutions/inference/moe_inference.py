"""MoE 推理：一层 MoE 在 decode 的一步里，batch 个 token、每个选 k 个、E 个 routed expert、专家并行 G 张卡时，
每个 expert 分到多少 token、expert 矩阵乘的算术强度、每张卡的负载和 all-to-all 的字节数；再按负载给热门 expert 加副本。
路由按期望算、不抽样，和 moe-inference 页的图是同一套规则。hidden 维度按 DeepSeek-V3 取 7168，激活是 BF16。纯 Python。"""
HIDDEN, BYTES = 7168, 2


def skew_ranks(experts):
    """偏斜路由里每个 expert 的名次（0 最热）：0 到 E − 1 用 x ← (75x + 74) mod 65537（种子 1）做 Fisher–Yates 洗牌"""
    r = list(range(experts))
    x = 1
    for i in range(experts - 1, 0, -1):
        x = (75 * x + 74) % 65537
        j = x % (i + 1)
        r[i], r[j] = r[j], r[i]
    return r


# @region:main
def select_probs(experts, k, skew=False):
    # @step:1 每个 expert 被一个 token 选中的概率 q_e，Σ q_e = k：均匀时是 k / E，偏斜时正比于 1 / (名次 + 1)
    if not skew:
        return [k / experts] * experts
    w = [1 / (r + 1) for r in skew_ranks(experts)]
    # ⚠️ 一个 token 不会两次选同一个 expert，q_e 不能超过 1：超过的截到 1，剩下的按 w 分给其余的，直到都不超过 1
    capped = set()
    while True:
        free = sum(x for e, x in enumerate(w) if e not in capped)
        c = (k - len(capped)) / free if free > 0 else 0
        over = {e for e in range(experts) if e not in capped and c * w[e] > 1}
        if not over:
            return [1.0 if e in capped else c * w[e] for e in range(experts)]
        capped |= over


def tokens_per_expert(q, batch):
    # @step:2 每个 expert 分到的 token（期望）是 B·q_e，均匀时都是 Bk / E
    return [batch * p for p in q]  # @hl:tpe


def active_experts(q, batch):
    # @step:3 至少被一个 token 选中的 expert（期望）：Σ 1 − (1 − q_e)^B，batch 小时远少于 E，它们的权重都要读
    return sum(1 - (1 - p) ** batch for p in q)


def intensity(batch, k, active):
    # @step:4 expert 矩阵乘的算术强度：n 个 token 乘一个 BF16 的 d × f 矩阵，2ndf 次运算、读 2df 字节，正好是 n
    return batch * k / active  # @hl:ridge


def gpu_loads(tokens, gpus):
    # @step:5 专家并行：expert 按编号连续地分给 G 张卡（卡比 expert 多时只用到 E 张），这一层要等最忙的卡
    gpus = min(gpus, len(tokens))
    per = len(tokens) // gpus
    return [sum(tokens[g * per:(g + 1) * per]) for g in range(gpus)]  # @hl:gpu


def imbalance(loads, batch, k):
    # 最忙的卡和平均的比值：平均每张卡 Bk / G 个 token
    return max(loads) / (batch * k / len(loads))


def a2a_bytes_per_token(k, gpus, hidden=HIDDEN, nbytes=BYTES):
    # @step:6 all-to-all：dispatch 把 token 的激活送给它的 k 个 expert，combine 再收回 k 份，token 平均分在各卡上、路由和 token 在哪张卡无关时 (G − 1) / G 在别的卡上
    return 2 * k * hidden * nbytes * (gpus - 1) / gpus  # @hl:a2a


def replicate_hot_experts(loads, num_gpus, slots_per_gpu):
    # @step:7 冗余专家：先按编号连续地放，每张卡多出 slots_per_gpu − E / G 个槽；share[g][e] 是卡 g 替 expert e 算的 token
    per = len(loads) // num_gpus
    share = [{e: loads[e] for e in range(g * per, (g + 1) * per)} for g in range(num_gpus)]
    gpu = [sum(s.values()) for s in share]
    while True:
        # @step:8 最忙的卡上从最热的 expert 起，找一张还有空槽、还没有它、比最忙的卡闲的卡，取最闲的一张
        src = max(range(num_gpus), key=lambda g: gpu[g])
        move = None
        for e in sorted(share[src], key=lambda e: (-share[src][e], e)):
            free = [g for g in range(num_gpus)
                    if len(share[g]) < slots_per_gpu and e not in share[g]
                    and gpu[g] < gpu[src]]
            if free and share[src][e] > 0:
                move = e, min(free, key=lambda g: gpu[g])
                break
        if move is None:
            return gpu, share
        e, dst = move
        # 💡 挪过去的 token 不超过两张卡差距的一半，两张卡都不超过原来最忙的那张；平均分给副本做不到这一点
        y = min(share[src][e], (gpu[src] - gpu[dst]) / 2)
        share[src][e] -= y
        share[dst][e] = y
        gpu[src] -= y
        gpu[dst] += y
# @endregion


def run(experts, k, batch, gpus, skew=False):
    """图里的一组设置：E、k、batch、卡数、是否偏斜，返回各个读数"""
    g = min(experts, gpus)
    q = select_probs(experts, k, skew)
    tokens = tokens_per_expert(q, batch)
    active = active_experts(q, batch)
    loads = gpu_loads(tokens, g)
    a2a = a2a_bytes_per_token(k, g)
    return {'gpus': g, 'tokens': tokens, 'active': active, 'intensity': intensity(batch, k, active),
            'max_tokens': max(tokens), 'loads': loads, 'imbalance': imbalance(loads, batch, k),
            'a2a_token': a2a, 'a2a_step': a2a * batch}
