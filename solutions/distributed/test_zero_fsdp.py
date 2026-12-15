import numpy as np
import pytest

from zero_fsdp import ring_all_gather, ring_reduce_scatter, zero_step


def local_grads(n, m, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(n, m)) for _ in range(n)]


@pytest.mark.parametrize("n", [1, 2, 4, 5])
def test_reduce_scatter_leaves_each_rank_with_the_sum_of_its_shard(n):
    chunks = local_grads(n, m=3)
    total = sum(chunks)
    out = ring_reduce_scatter(chunks)
    for r in range(n):
        np.testing.assert_allclose(out[r], total[r])


@pytest.mark.parametrize("n", [1, 3, 4])
def test_all_gather_gives_every_rank_every_shard(n):
    shards = [np.full(2, float(r)) for r in range(n)]
    for full in ring_all_gather(shards):
        np.testing.assert_array_equal(full, np.stack(shards))


def test_reduce_scatter_then_all_gather_is_all_reduce():
    chunks = local_grads(4, m=5, seed=1)
    gathered = ring_all_gather(ring_reduce_scatter(chunks))
    for full in gathered:
        np.testing.assert_allclose(full, sum(chunks))


def test_each_rank_sends_n_minus_1_shards_to_its_right_neighbour():
    n = 4
    log = []
    ring_reduce_scatter(local_grads(n, m=2), log=log)
    ring_all_gather([np.zeros(2) for _ in range(n)], log=log)
    for r in range(n):
        sent = [(dst, j) for src, dst, j in log if src == r]
        assert len(sent) == 2 * (n - 1)  # reduce-scatter 和 all-gather 各 N − 1 片
        assert {dst for dst, _ in sent} == {(r + 1) % n}


def test_inputs_are_not_modified():
    chunks = local_grads(3, m=2)
    before = [c.copy() for c in chunks]
    ring_reduce_scatter(chunks)
    for c, b in zip(chunks, before):
        np.testing.assert_array_equal(c, b)


def test_sharded_momentum_sgd_matches_plain_data_parallel():
    n, m, lr, beta = 4, 3, 0.1, 0.9
    rng = np.random.default_rng(2)
    full = rng.normal(size=(n, m))
    # 数据并行的参照：每张卡存完整参数和动量，梯度先 all-reduce 再取平均
    ref_param, ref_mom = full.copy(), np.zeros((n, m))
    # ZeRO：第 r 张卡只存第 r 片
    shards = [full[r].copy() for r in range(n)]
    moms = [np.zeros(m) for _ in range(n)]
    for step in range(3):
        grads = local_grads(n, m, seed=10 + step)
        ref_mom = beta * ref_mom + sum(grads) / n
        ref_param = ref_param - lr * ref_mom
        gathered = zero_step(shards, moms, grads, lr=lr, beta=beta)
        for g in gathered:
            np.testing.assert_allclose(g, ref_param)
    for r in range(n):
        np.testing.assert_allclose(moms[r], ref_mom[r])
