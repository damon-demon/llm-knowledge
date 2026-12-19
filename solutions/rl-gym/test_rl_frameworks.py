from fractions import Fraction as F

import pytest

from rl_frameworks import (
    DTYPE_BYTES,
    best_split,
    breakeven,
    colocated_step_time,
    disaggregated_step_time,
    sync_bytes,
    transfer_seconds,
)

# 本页「推导」一节的玩具：全部 8 张卡都用上时生成 6、算 log 概率 1、训练 1，切换和同步各 1
TOY = dict(t_gen=F(6), t_logp=F(1), t_train=F(1))


def test_colocated_adds_the_phases_and_the_switch():
    assert colocated_step_time(F(6), F(1), F(1), F(1)) == 9
    assert colocated_step_time(F(6), F(1), F(1), F(0)) == 8
    assert colocated_step_time(0, 0, 0, 0) == 0
    # 四个时间各自为负时都报错
    for i in range(4):
        args = [1, 1, 1, 1]
        args[i] = -1
        with pytest.raises(ValueError, match=">= 0"):
            colocated_step_time(*args)


def test_disaggregated_scales_each_side_by_its_share_of_the_gpus():
    # alpha = 3/4：生成 6/(3/4) = 8，训练一侧 2/(1/4) = 8
    assert disaggregated_step_time(**TOY, alpha=F(3, 4), t_sync=F(1)) == 9
    assert disaggregated_step_time(**TOY, alpha=F(3, 4), t_sync=F(1), overlap=False) == 17
    # alpha = 1/2：生成 12，训练 4；重叠时取慢的一边，不重叠时相加
    assert disaggregated_step_time(**TOY, alpha=F(1, 2), t_sync=F(1)) == 13
    assert disaggregated_step_time(**TOY, alpha=F(1, 2), t_sync=F(1), overlap=False) == 17
    # 训练一侧更慢时也取它：alpha = 7/8 时训练一侧是 16
    assert disaggregated_step_time(**TOY, alpha=F(7, 8), t_sync=F(0)) == 16
    # log 概率算在训练一侧，不在生成一侧
    assert disaggregated_step_time(F(6), F(2), F(0), F(3, 4), F(0)) == 8
    assert disaggregated_step_time(F(6), F(0), F(2), F(3, 4), F(0)) == 8


def test_alpha_must_be_strictly_between_0_and_1():
    for bad in (0, 1, F(-1, 2), F(3, 2)):
        with pytest.raises(ValueError, match=r"\(0, 1\)"):
            disaggregated_step_time(**TOY, alpha=bad, t_sync=0)
    assert disaggregated_step_time(**TOY, alpha=F(1, 1000), t_sync=0) == 6000
    assert disaggregated_step_time(**TOY, alpha=F(999, 1000), t_sync=0) == 2000
    # 四个时间各自为负时都报错
    for name in ("t_gen", "t_logp", "t_train", "t_sync"):
        args = dict(t_gen=1, t_logp=1, t_train=1, t_sync=1)
        args[name] = -1
        with pytest.raises(ValueError, match=">= 0"):
            disaggregated_step_time(alpha=F(1, 2), **args)


@pytest.mark.parametrize("t_gen,t_logp,t_train", [(F(6), F(1), F(1)), (F(5), F(1), F(2)), (F(1), F(0), F(3))])
def test_the_best_alpha_makes_both_sides_equal_and_gives_the_colocated_sum(t_gen, t_logp, t_train):
    a = t_gen / (t_gen + t_logp + t_train)
    assert t_gen / a == (t_logp + t_train) / (1 - a) == t_gen + t_logp + t_train
    best = disaggregated_step_time(t_gen, t_logp, t_train, a, F(1))
    assert best == colocated_step_time(t_gen, t_logp, t_train, F(1))
    # 离开最优的 alpha，两边都更慢
    for d in (F(-1, 100), F(1, 100)):
        assert disaggregated_step_time(t_gen, t_logp, t_train, a + d, F(1)) > best
    # 不重叠时在这个 alpha 上是相加的两倍
    worst = disaggregated_step_time(t_gen, t_logp, t_train, a, F(0), overlap=False)
    assert worst == (t_gen + t_logp + t_train) * 2


def test_without_overlap_the_best_alpha_still_loses_to_the_sum():
    # 不重叠时最好的 alpha 是 √a/(√a + √b)，一步是 (√a + √b)²，比 a + b 大：a = 4、b = 1 时 9 比 5
    assert disaggregated_step_time(F(4), F(0), F(1), F(2, 3), F(0), overlap=False) == 9
    for d in (F(-1, 100), F(1, 100)):
        assert disaggregated_step_time(F(4), F(0), F(1), F(2, 3) + d, F(0), overlap=False) > 9


def test_best_split_on_the_toy():
    assert best_split(**TOY, n_gpus=8, t_sync=F(1)) == (6, 9)
    # 不重叠：最好是 5 张卡生成，48/5 + 16/3 + 1 = 239/15
    assert best_split(**TOY, n_gpus=8, t_sync=F(1), overlap=False) == (5, F(239, 15))
    # 训练一侧 3：最优比例 2/3 取不到，5 张卡 9.6，6 张卡 12
    assert best_split(F(6), F(1), F(2), 8, F(1)) == (5, F(53, 5))
    assert colocated_step_time(F(6), F(1), F(2), F(1)) == 10


def test_best_split_breaks_ties_towards_fewer_generation_gpus():
    # 3 张卡、两边一样重：1 张和 2 张生成都是 3
    assert disaggregated_step_time(F(1), F(0), F(1), F(1, 3), F(0)) == 3
    assert disaggregated_step_time(F(1), F(0), F(1), F(2, 3), F(0)) == 3
    assert best_split(F(1), F(0), F(1), 3, F(0)) == (1, 3)
    # 2 张卡只能各 1 张
    assert best_split(F(1), F(0), F(1), 2, F(0)) == (1, 2)


def test_best_split_needs_an_integer_of_at_least_2_gpus_and_passes_overlap_through():
    for bad in (1, 0, 2.0, 8.5):
        with pytest.raises(ValueError, match="n_gpus"):
            best_split(**TOY, n_gpus=bad, t_sync=0)
    g, t = best_split(**TOY, n_gpus=4, t_sync=F(1), overlap=False)
    assert (g, t) == (2, 17) and t == disaggregated_step_time(**TOY, alpha=F(1, 2), t_sync=F(1), overlap=False)


def test_full_sync_bytes_for_70b():
    n = 70 * 10**9
    assert DTYPE_BYTES == {"fp32": 4, "bf16": 2, "fp8": 1}
    assert sync_bytes(n, "bf16") == 140 * 10**9
    assert sync_bytes(n, "fp32") == 280 * 10**9
    assert sync_bytes(n, "fp8") == 70 * 10**9
    # 切成 8 份并行搬，每条链路 17.5 GB
    assert sync_bytes(n, "bf16", shards=8) == F(35, 2) * 10**9
    with pytest.raises(KeyError):
        sync_bytes(n, "int4")


def test_sparse_sync_bytes_carry_an_index_per_changed_element():
    n = 70 * 10**9
    assert sync_bytes(n, "bf16", changed_frac=F(1, 100)) == F(42, 10) * 10**9
    assert sync_bytes(n, "bf16", changed_frac=F(1, 100), index_bytes=8) == F(7) * 10**9
    assert sync_bytes(n, "bf16", changed_frac=F(1, 100), shards=8) == F(42, 80) * 10**9
    assert sync_bytes(n, "bf16", changed_frac=0) == 0
    assert sync_bytes(n, "bf16", changed_frac=1) == 3 * sync_bytes(n, "bf16")
    for bad in (F(-1, 100), F(101, 100)):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            sync_bytes(n, "bf16", changed_frac=bad)
    for bad in (0, 1.5):
        with pytest.raises(ValueError, match="shards"):
            sync_bytes(n, "bf16", shards=bad)


def test_breakeven_of_sparse_against_full_sync():
    assert breakeven("bf16") == F(1, 3)
    assert breakeven("fp32") == F(1, 2)
    assert breakeven("fp8") == F(1, 5)
    assert breakeven("bf16", index_bytes=8) == F(1, 5)
    n = 70 * 10**9
    full = sync_bytes(n, "bf16")
    b = breakeven("bf16")
    assert sync_bytes(n, "bf16", changed_frac=b) == full
    assert sync_bytes(n, "bf16", changed_frac=b - F(1, 1000)) < full
    assert sync_bytes(n, "bf16", changed_frac=b + F(1, 1000)) > full
    b8 = breakeven("bf16", index_bytes=8)
    assert sync_bytes(n, "bf16", changed_frac=b8, index_bytes=8) == full


def test_transfer_seconds_at_line_rate():
    # 140 GB 走一条 400 Gbps（50 GB/s）的链路：2.8 秒
    assert transfer_seconds(F(140 * 10**9), 400) == F(14, 5)
    assert transfer_seconds(F(35, 2) * 10**9, 400) == F(7, 20)
    assert transfer_seconds(F(42, 10) * 10**9, 400) == F(21, 250)
    assert transfer_seconds(F(140 * 10**9), 200) == F(28, 5)
    for bad in (0, -400):
        with pytest.raises(ValueError, match="gbps"):
            transfer_seconds(1, bad)
