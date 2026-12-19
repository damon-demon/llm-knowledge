"""async-rollout 的手撕：异步 rollout 的离散时间模拟，和 decoupled PPO 的目标。

纯 Python 和 NumPy。模拟和 src/lib/async-rollout.ts 一一对应，本页「图示」一节的读数由它算出：
4 个生成槽、1 个训练端，时间按格算，一个槽每格写一个长度单位，一次更新占训练端 3 格；
一共 6 次更新，每次用 4 条轨迹。权重同步和重算 KV cache 的时间都不算。
"""

import numpy as np

S, B, K, TT = 4, 4, 6, 3
LENGTHS = {
    "none": [4] * 24,
    "some": [3, 4, 3, 6, 4, 3, 6, 3, 3, 6, 3, 4, 6, 3, 4, 3, 3, 4, 6, 3, 4, 3, 3, 6],
    "heavy": [2, 3, 2, 9, 3, 2, 9, 2, 2, 9, 2, 3, 9, 2, 3, 2, 2, 3, 9, 2, 3, 2, 2, 9],
}


def check_inputs(lengths, eta):
    if not isinstance(eta, int) or isinstance(eta, bool) or eta < 0:
        raise ValueError("eta must be an integer >= 0")
    if len(lengths) != K * B or any(not isinstance(x, int) or x < 1 for x in lengths):
        raise ValueError("need 24 positive integer lengths")


# @region:main
def simulate(lengths, eta, partial, max_ticks=10_000):
    # @step:1 第 k 次更新（k 从 1 数）用第 k 个 batch 的 4 个请求，用版本 k − 1 训练，得到版本 k
    check_inputs(lengths, eta)
    n = K * B
    slots = [None] * S  # 每个槽：[请求编号, 还剩的长度]
    versions = [[] for _ in range(n)]  # 每个请求每个长度单位用的版本
    done = [False] * n
    v = v_eng = 0  # 训练端最新的版本、生成端正在用的版本
    pending = False
    trainer = None  # 这次更新还剩几格
    updates, switches = [], []
    nxt = t = 0
    while True:
        if t >= max_ticks:  # 参数不对时停不下来；长尾重、η = 0 正好要 72 格
            raise RuntimeError("the simulation does not end")
        # @step:2 新版本到了：partial rollout 开时马上换，写到一半的回答接着用新权重写
        # 关时先停止放行，等槽里的回答用旧权重写完再换
        if v_eng != v:
            if partial:
                v_eng = v  # @hl:partial
                switches.append((t, v))
            else:
                pending = True
        if pending and all(s is None for s in slots):
            v_eng, pending = v, False
            switches.append((t, v))
        k = len(updates)
        if trainer is None and k < K and all(done[k * B : (k + 1) * B]):
            trainer = TT  # 训练端空着、第 k + 1 个 batch 也写完了
            updates.append((t, t + TT))
        # @step:3 放行：第 j 个请求要 ⌊j/B⌋ ≤ v_eng + η 才开始（AReaL v5 的式 3）
        # ⚠️ η = 0 就是同步：下一个 batch 要等新版本到了才开始写
        for s in range(S):
            if slots[s] is None and not pending and nxt < n and nxt // B <= v_eng + eta:  # @hl:admit
                slots[s] = [nxt, lengths[nxt]]
                nxt += 1
        # @step:4 这一格：每个忙的槽写一个长度单位，记下用的版本
        for cur in slots:
            if cur is not None:
                versions[cur[0]].append(v_eng)
        if trainer is not None:
            trainer -= 1
        t += 1
        for s, cur in enumerate(slots):
            if cur is not None:
                cur[1] -= 1
                if cur[1] == 0:
                    done[cur[0]] = True
                    slots[s] = None
        if trainer == 0:
            v, trainer = v + 1, None
            if v == K:
                break
    # @step:5 版本差数的是版本，不是格：消费它的更新用的版本 ⌊j/B⌋ 减去写它时的版本
    # 💡 按回答取最旧的一段；按 token 平均时，接着写的部分用的是新版本
    stale = [j // B - vs[0] for j, vs in enumerate(versions)]  # @hl:stale
    busy = sum(len(vs) for vs in versions)
    return {
        "T": t,
        "util": busy / (S * t),  # @hl:util
        "train_util": K * TT / t,
        "stale": stale,
        "stale_tok": sum(j // B - x for j, vs in enumerate(versions) for x in vs) / busy,
        "cross": sum(len(set(vs)) > 1 for vs in versions),
        "versions": versions,
        "updates": updates,
        "switches": switches,
    }


def decoupled_ppo_loss(logp, logp_prox, logp_behav, adv, eps=0.2):
    # @step:6 decoupled PPO：μ 是写这些 token 的旧权重（behaviour），π_prox 是这次更新开始前的权重
    # ⚠️ 只裁剪 ρ = π_θ/π_prox；π_prox/μ 是乘在外面的重要性权重，不裁剪，也和 θ 无关
    w = np.exp(np.asarray(logp_prox) - np.asarray(logp_behav))
    ratio = np.exp(np.asarray(logp) - np.asarray(logp_prox))
    surr = np.minimum(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)
    return -float(np.mean(w * surr))
# @endregion
