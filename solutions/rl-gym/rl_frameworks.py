"""rl-frameworks 的手撕：共置和分离时一步 RL 的时间、最好的卡数划分、一次权重同步要搬多少字节。

纯 Python 的玩具模型。t_gen、t_logp、t_train 是全部的卡都用上时生成、算旧策略的 log 概率、
训练各要的时间，卡少了时间按比例变长；不算长尾、显存和通信的细节。
"""

from fractions import Fraction

DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp8": 1}


def check_times(*ts):
    if any(t < 0 for t in ts):
        raise ValueError("times must be >= 0")


# @region:main
def colocated_step_time(t_gen, t_logp, t_train, t_switch):
    # @step:1 共置：几个阶段轮流用全部的卡，一步是几段相加
    # t_switch 是切换的时间：换出显存，在训练和生成的并行方式之间重新切分权重
    check_times(t_gen, t_logp, t_train, t_switch)
    return t_gen + t_logp + t_train + t_switch  # @hl:place


def disaggregated_step_time(t_gen, t_logp, t_train, alpha, t_sync, overlap=True):
    # @step:2 分离：比例 alpha 的卡只生成，其余的卡算 log 概率和训练
    check_times(t_gen, t_logp, t_train, t_sync)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    gen = t_gen / alpha
    train = (t_logp + t_train) / (1 - alpha)
    # @step:3 落后一个版本时，生成下一批和训练这一批同时跑，一步由慢的一边决定
    # ⚠️ 重叠的代价是训练用的数据落后一个版本；不重叠时两边轮流等对方
    if overlap:
        return max(gen, train) + t_sync  # @hl:async
    return gen + train + t_sync


def best_split(t_gen, t_logp, t_train, n_gpus, t_sync, overlap=True):
    # @step:4 卡数是整数，逐个试分给生成的卡数；一样快时取生成的卡少的
    if not isinstance(n_gpus, int) or n_gpus < 2:
        raise ValueError("need an integer n_gpus >= 2")
    best = None
    for g in range(1, n_gpus):
        a = Fraction(g, n_gpus)  # 用分数，几种划分一样快时能精确比较
        t = disaggregated_step_time(t_gen, t_logp, t_train, a, t_sync, overlap)
        if best is None or t < best[1]:
            best = (g, t)
    return best


def sync_bytes(n_params, dtype, changed_frac=None, index_bytes=4, shards=1):
    # @step:5 全量同步：参数个数乘每个元素的字节数；切成 shards 份并行搬，每份是 1/shards
    if not isinstance(shards, int) or shards < 1:
        raise ValueError("shards must be an integer >= 1")
    per = DTYPE_BYTES[dtype]
    if changed_frac is None:
        total = n_params * per
    else:
        # @step:6 稀疏同步：只搬变了的元素，每个多带一个 index_bytes 字节的下标
        if not 0 <= changed_frac <= 1:
            raise ValueError("changed_frac must be in [0, 1]")
        total = n_params * changed_frac * (per + index_bytes)
    return total / shards  # @hl:wsync


def breakeven(dtype, index_bytes=4):
    per = DTYPE_BYTES[dtype]
    # 💡 变了的比例超过它时，稀疏同步反而比全量大；BF16 加 4 字节的下标是 1/3
    return Fraction(per, per + index_bytes)


def transfer_seconds(nbytes, gbps):
    # 按链路的标称带宽算的理想时间，不算协议开销、重新切分和多条链路并行
    if gbps <= 0:
        raise ValueError("gbps must be > 0")
    return nbytes * 8 / (gbps * 10**9)
# @endregion
