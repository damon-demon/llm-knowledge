"""inference-aware-scaling 的代码：loss 固定时要训练的 token 数、训练加推理的总算力、只算训练最省的点、算上推理以后最省的点。

纯 Python。N 是总参数量，D_tr 是训练 token 数，D_inf 是部署期间推理的 token 总数（输入和输出的 token 都算）。
训练每个 token 算 6N FLOPs，推理每个 token 算 2N（2401.00448 的式 3）。
玩具和 src/lib/scaling-law.ts 的后半一样，本页「图示」一节的读数由它算出：loss 是 scaling_laws.py 的玩具，α = β = 0.3。
"""

import math

from scaling_laws import toy_params

TOY_EXP = 0.3
LOSSES = [2.5, 2.6, 2.7, 2.8, 2.9, 3.0]
D_INF = [0, 1e10, 1e11, 1e12, 1e13]


# @region:main
def tokens_for_loss(n, l, e, a, b, alpha, beta):
    # @step:1 loss 固定为 ℓ：N 给定时解 ℓ = E + A/N^α + B/D^β，得到要训练的 token 数
    rest = l - e - a / n**alpha
    # ⚠️ A/N^α 不小于 ℓ − E 时，数据再多也到不了 ℓ：N 有下限
    if rest <= 0:
        raise ValueError("this N cannot reach the loss")
    return (b / rest) ** (1 / beta)  # @hl:train


def total_flops(n, d_tr, d_inf):
    # @step:2 训练每个 token 6N（前向加反向），推理每个 token 2N（只有前向）
    return 6 * n * d_tr + 2 * n * d_inf  # @hl:total


def chinchilla_at_loss(l, e, a, b, alpha, beta):
    # @step:3 只算训练时最省的点：αA/N^α = βB/D^β，两项加起来是 ℓ − E
    s = alpha + beta
    u, v = beta * (l - e) / s, alpha * (l - e) / s  # @hl:chin
    return (a / u) ** (1 / alpha), (b / v) ** (1 / beta)


def optimal_with_inference(l, d_inf, e, a, b, alpha, beta, iters=100):
    # @step:4 算上推理：总算力对 ln N 的导数在 N 的下限是负无穷，在 Chinchilla 的 N 是 2N·D_inf，中间单调，二分找它为 0 的点
    n_chin, d_chin = chinchilla_at_loss(l, e, a, b, alpha, beta)
    if d_inf == 0:
        return n_chin, d_chin
    lo, hi = math.log((a / (l - e)) ** (1 / alpha)), math.log(n_chin)
    for _ in range(iters):
        mid = (lo + hi) / 2
        n = math.exp(mid)
        u = a / n**alpha
        r = l - e - u
        d = (b / r) ** (1 / beta)
        slope = 6 * n * d * (1 - alpha * u / (beta * r)) + 2 * n * d_inf  # @hl:opt
        # 💡 导数为 0：N 再小一点，推理省下的算力正好等于为了同样的 loss 多花的训练算力
        if slope > 0:
            hi = mid
        else:
            lo = mid
    n = math.exp((lo + hi) / 2)
    return n, tokens_for_loss(n, l, e, a, b, alpha, beta)
# @endregion


def figure_readouts(l, d_inf):
    # 本页图里的读数：两个点的 N、每参数 token 数、总算力，以及总算力省下的比例
    e, a, b = toy_params(TOY_EXP, TOY_EXP)
    out = {}
    for key, (n, d) in (
        ("chin", chinchilla_at_loss(l, e, a, b, TOY_EXP, TOY_EXP)),
        ("opt", optimal_with_inference(l, d_inf, e, a, b, TOY_EXP, TOY_EXP)),
    ):
        out[key] = {"n": n, "tpp": d / n, "total": total_flops(n, d, d_inf)}
    out["saving"] = 1 - out["opt"]["total"] / out["chin"]["total"]
    return out
