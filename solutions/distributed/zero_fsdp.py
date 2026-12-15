"""用 NumPy 模拟 N 张卡：ring reduce-scatter、ring all-gather，以及 ZeRO 式的分片优化器更新。"""

import numpy as np


# @region:main
def ring_reduce_scatter(chunks, log=None):
    # chunks[r]: 第 r 张卡的完整本地梯度，形状 (N, M)：切成 N 个分片，每片 M 个数
    n = len(chunks)
    buf = [c.astype(np.float64, copy=True) for c in chunks]
    # @step:1 reduce-scatter：N − 1 轮，每轮把一片发给右边的卡累加
    # 第 s 轮，第 r 张卡发送分片 (r − s − 1) mod N
    for s in range(n - 1):
        sends = [(r, (r - s - 1) % n) for r in range(n)]
        payload = [buf[r][j].copy() for r, j in sends]  # 同一轮所有卡同时发送
        for (r, j), data in zip(sends, payload):
            buf[(r + 1) % n][j] += data  # @hl:rs
            if log is not None:
                log.append((r, (r + 1) % n, j))
    # 💡 reduce-scatter 每卡发出 (N−1)/N·Ψ，加上 all-gather 共 2(N−1)/N·Ψ，基本和卡数无关，且正好等于 all-reduce 每卡必须发出的下界，所以 ring 带宽最优
    return [buf[r][r] for r in range(n)]  # 第 r 张卡拿到分片 r 在所有卡上的和


def ring_all_gather(shards, log=None):
    # shards[r]: 第 r 张卡持有的分片 r，形状 (M,)
    n = len(shards)
    out = [np.zeros((n,) + shards[0].shape) for _ in range(n)]
    for r in range(n):
        out[r][r] = shards[r]
    # @step:2 all-gather：N − 1 轮，每轮把一片转发给右边的卡
    # 第 s 轮，第 r 张卡转发分片 (r − s) mod N
    for s in range(n - 1):
        sends = [(r, (r - s) % n) for r in range(n)]
        payload = [out[r][j].copy() for r, j in sends]
        for (r, j), data in zip(sends, payload):
            out[(r + 1) % n][j] = data  # @hl:ag
            if log is not None:
                log.append((r, (r + 1) % n, j))
    return out  # 每张卡都拿到完整的 (N, M)


def zero_step(param_shards, momentum_shards, local_grads, lr=0.1, beta=0.9):
    # 第 r 张卡只存参数分片 param_shards[r] 和动量分片 momentum_shards[r]；local_grads[r] 是它的完整本地梯度 (N, M)
    n = len(local_grads)
    # @step:3 reduce-scatter 梯度，再除以 N 取平均
    # 每张卡只拿到自己那一片梯度的总和
    grads = [g / n for g in ring_reduce_scatter(local_grads)]
    # @step:4 每张卡只更新自己的分片
    # 优化器状态（这里是动量）也只存这一片；两个列表原地更新
    for r in range(n):
        momentum_shards[r] = beta * momentum_shards[r] + grads[r]
        param_shards[r] = param_shards[r] - lr * momentum_shards[r]
    # @step:5 ZeRO-1/2：all-gather 更新后的参数
    # ⚠️ ZeRO-3 / FSDP 不做这一步：参数一直分片存放，下一次 forward 用到某一层时才 all-gather
    return ring_all_gather(param_shards)
# @endregion
