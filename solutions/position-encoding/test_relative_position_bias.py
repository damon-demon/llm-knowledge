import math

import numpy as np
import pytest

from relative_position_bias import (
    alibi_bias,
    alibi_slopes,
    causal_weights,
    figure_bias_row,
    figure_readouts,
    first_distance,
    shaw_index,
    t5_bucket,
)

# decoder 的分桶：距离 0 到 31 各自的桶、每个桶里最近的距离，和 tests/unit/rel-bias.test.tsx 的 DEC、FIRST 一样
DEC = list(range(16)) + [16, 16, 16, 17, 17, 18, 18, 18, 19, 19, 19, 20, 20, 20, 20, 21]
FIRST = list(range(16)) + [16, 19, 21, 24, 27, 31, 35, 40, 46, 52, 59, 67, 77, 87, 99, 113]
# h = 1 到 8 的读数，和单元测试的 W0、W31、HALF 一样
W0 = {
    0: ['0.393', '0.220', '0.118', '0.069', '0.048', '0.039', '0.035', '0.033'],
    1: ['0.393', '0.221', '0.120', '0.070', '0.049', '0.039', '0.035', '0.033'],
}
W31 = ['0.000', '0.000', '0.002', '0.010', '0.018', '0.024', '0.028', '0.029']
HALF = [1, 2, 5, 9, 12, 14, 15, 15]
# atol 1e-15：2 的非整数次幂按两种次序算，差在末位；权重是 32 个 exp 的和，也只差末位
ATOL = 1e-15


def test_alibi_slopes_for_a_power_of_2_are_a_geometric_sequence_starting_at_2_to_the_minus_8_over_h():
    assert alibi_slopes(8).tolist() == [2.0 ** -h for h in range(1, 9)]
    np.testing.assert_allclose(alibi_slopes(16), [2 ** (-h / 2) for h in range(1, 17)], rtol=0, atol=ATOL)
    np.testing.assert_allclose(alibi_slopes(16)[1:] / alibi_slopes(16)[:-1], 2 ** -0.5, rtol=0, atol=ATOL)
    assert alibi_slopes(1).tolist() == [2.0 ** -8]
    assert alibi_slopes(2).tolist() == [2.0 ** -4, 2.0 ** -8]
    # 最后一个头的斜率总是 2^(−8)
    for n in (1, 2, 4, 8, 16, 32, 64):
        assert abs(alibi_slopes(n)[-1] - 2 ** -8) < ATOL


def test_alibi_slopes_for_other_head_counts_take_the_largest_power_of_2_not_above_then_every_other_slope_of_twice_that():
    s12 = alibi_slopes(12)
    np.testing.assert_allclose(s12, [2 ** -h for h in range(1, 9)] + [2 ** -0.5, 2 ** -1.5, 2 ** -2.5, 2 ** -3.5], rtol=0, atol=ATOL)
    assert alibi_slopes(6).tolist() == [2.0 ** -2, 2.0 ** -4, 2.0 ** -6, 2.0 ** -8, 2.0 ** -1, 2.0 ** -3]
    assert alibi_slopes(3).tolist() == [2.0 ** -4, 2.0 ** -8, 2.0 ** -2]
    # 头数加一，只在后面补一个，前面的不动；补的斜率不在前面那组里
    np.testing.assert_allclose(alibi_slopes(13)[:12], s12, rtol=0, atol=ATOL)
    assert len(alibi_slopes(13)) == 13 and alibi_slopes(13)[12] not in s12
    # 守卫的两侧：1 个头能过（上面），0、−1 和小数报错
    for bad in (0, -1, 2.5):
        with pytest.raises(ValueError, match=f'the number of heads must be a positive integer, got {bad}'):
            alibi_slopes(bad)


def test_alibi_bias_is_minus_slope_times_distance_below_the_diagonal_and_minus_infinity_above():
    b = alibi_bias(5, [0.5, 0.25])
    assert b.shape == (2, 5, 5)
    for h, mu in enumerate((0.5, 0.25)):
        for i in range(5):
            for j in range(5):
                assert b[h, i, j] == (-mu * (i - j) if j <= i else -math.inf)
    assert b[0, 4].tolist() == [-2.0, -1.5, -1.0, -0.5, 0.0]
    assert alibi_bias(1, [1.0]).tolist() == [[[0.0]]]
    for bad in (0, 1.5):
        with pytest.raises(ValueError, match=f'the number of positions T must be a positive integer, got {bad}'):
            alibi_bias(bad, [0.5])


def test_t5_decoder_buckets_one_per_distance_below_16_then_logarithmic_up_to_128():
    assert t5_bucket(-np.arange(32), False).tolist() == DEC
    assert [first_distance(b) for b in range(32)] == FIRST
    assert t5_bucket(-np.array([112, 113, 127, 128, 1000]), False).tolist() == [30, 31, 31, 31, 31]
    # 单向时 key 在 query 后面的都落进桶 0
    assert t5_bucket(np.array([1, 5, 1000]), False).tolist() == [0, 0, 0]
    for b in range(1, 32):
        assert int(t5_bucket(-FIRST[b], False)) == b
        assert int(t5_bucket(-(FIRST[b] - 1), False)) == b - 1


def test_t5_encoder_buckets_give_half_the_buckets_to_keys_after_the_query():
    rel = np.array([0, 7, -7, 11, 12, -11, -12, 90, 91, -90, -91, 1000, -1000])
    assert t5_bucket(rel, True).tolist() == [0, 23, 7, 24, 25, 8, 9, 30, 31, 14, 15, 31, 15]
    assert t5_bucket(np.arange(1, 8), True).tolist() == list(range(17, 24))
    assert t5_bucket(-np.arange(1, 8), True).tolist() == list(range(1, 8))
    out = t5_bucket(np.arange(-40, 41).reshape(9, 9), True)
    assert out.shape == (9, 9) and np.issubdtype(out.dtype, np.integer)


def test_t5_buckets_in_float32_as_transformers_computes_them_are_the_same_up_to_2000():
    n = np.arange(2000)
    for bidirectional, nb in ((False, 32), (True, 16)):
        me = nb // 2
        r32 = np.log(np.maximum(n, me).astype(np.float32) / np.float32(me)) / np.float32(math.log(128 / me))
        large = np.minimum(me + (r32 * (nb - me)).astype(np.int64), nb - 1)
        want = np.where(n < me, n, large)
        assert t5_bucket(-n, bidirectional).tolist() == want.tolist()


def test_t5_bucket_count_and_farthest_distance_change_the_buckets_with_guards_on_both_sides():
    assert t5_bucket(-np.arange(40), False, 8, 32).tolist() == [0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 5, 5] + [6] * 8 + [7] * 20
    assert t5_bucket(-np.array([16, 20, 23, 24, 31, 32, 63, 64, 100]), False, 32, 64).tolist() == [16, 18, 20, 20, 23, 24, 31, 31, 31]
    assert t5_bucket(-np.array([2, 3]), False, 4, 3).tolist() == [2, 3]
    assert int(t5_bucket(-16, False, 32, 17)) == 16
    with pytest.raises(ValueError, match='relative positions must be integers, got dtype float64'):
        t5_bucket(np.array([0.5]), False)
    for bad in (6, 0, 2, 8.0):
        with pytest.raises(ValueError, match=f'the number of buckets must be a positive multiple of 4, got {bad}'):
            t5_bucket(-1, False, bad)
    with pytest.raises(ValueError, match='max_distance must be larger than 16, got 16'):
        t5_bucket(-1, False, 32, 16)
    with pytest.raises(ValueError, match='max_distance must be larger than 8, got 8'):
        t5_bucket(-1, True, 32, 8)
    for bad in (32, -1, 0.5):
        with pytest.raises(ValueError, match=f'bucket {bad} out of range'):
            first_distance(bad)


def test_shaw_clips_distances_past_k_into_a_table_of_2k_plus_1_rows():
    assert shaw_index(np.arange(-5, 6), 2).tolist() == [0, 0, 0, 0, 1, 2, 3, 4, 4, 4, 4]
    rows = shaw_index(np.arange(-100, 101), 16)
    assert rows.min() == 0 and rows.max() == 32 and len(set(rows.tolist())) == 33
    # i − j 和 j − i 落在不同的行：表分得出前后
    assert int(shaw_index(3, 16)) != int(shaw_index(-3, 16))
    assert int(shaw_index(0, 1)) == 1
    for bad in (0, 1.5):
        with pytest.raises(ValueError, match=f'the clipping distance k must be a positive integer, got {bad}'):
            shaw_index(0, bad)


def test_causal_weights_rows_sum_to_one_and_masked_keys_get_zero():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(2, 6, 6))
    w = causal_weights(scores, alibi_bias(6, [0.5, 0.125]))
    np.testing.assert_allclose(w.sum(axis=-1), 1.0, rtol=0, atol=ATOL)
    assert (w[:, np.triu_indices(6, 1)[0], np.triu_indices(6, 1)[1]] == 0).all()
    assert w[0, 0, 0] == 1.0
    # 内容分数都一样时，ALiBi 的一行是等比的：w_k ∝ e^(−m_h·k)
    r = math.exp(-0.5)
    row = causal_weights(np.zeros(32), alibi_bias(32, [0.5])[0, 31])
    np.testing.assert_allclose(row[::-1], [r ** k * (1 - r) / (1 - r ** 32) for k in range(32)], rtol=0, atol=ATOL)
    # 分数整体加一个常数不改变权重；atol 1e-12：加 3 以后再减最大值，差在末位上会变，权重也只差末几位
    np.testing.assert_allclose(causal_weights(scores + 3.0, alibi_bias(6, [0.5, 0.125])), w, rtol=0, atol=1e-12)


def test_figure_bias_row_is_exact_alibi_or_the_t5_sketch_with_equal_bias_inside_a_bucket():
    for h in range(1, 9):
        mu = 2.0 ** -h
        assert figure_bias_row(1, h).tolist() == [-mu * k for k in range(32)]
        t5 = figure_bias_row(0, h)
        assert t5.tolist() == [-mu * FIRST[DEC[k]] for k in range(32)]
        for k in range(1, 32):
            assert (t5[k] == t5[k - 1]) == (DEC[k] == DEC[k - 1])
    for bad in (2, -1, 0.5):
        with pytest.raises(ValueError, match=f'the method switch is 0 or 1, got {bad}'):
            figure_bias_row(bad, 1)
    for bad in (0, 9, 1.5):
        with pytest.raises(ValueError, match=f'head {bad} out of range 1 to 8'):
            figure_bias_row(1, bad)


def test_figure_readouts_equal_the_typescript_ones():
    for m in (0, 1):
        rs = [figure_readouts(m, h) for h in range(1, 9)]
        assert [r['w0'] for r in rs] == W0[m]
        assert [r['w31'] for r in rs] == W31
        assert [r['half'] for r in rs] == HALF
        assert [r['slope'] for r in rs] == [f'1/{2 ** h}' for h in range(1, 9)]
        assert [r['far'] for r in rs] == [f'−31/{2 ** h}' for h in range(1, 9)]
        assert [r['wide'] for r in rs] == [6] * 8
        assert (rs[2]['name'], rs[2]['key'], rs[2]['h']) == (('T5 分桶', 'ALiBi')[m], ('t5', 'alibi')[m], 3)
        # 和 TS 一样，1.0 就是 1
        assert figure_readouts(float(m), 3) == rs[2]
    # 没有读数挨着四舍五入的中点，累加的权重也不挨着 0.5
    worst, margin = 1.0, 1.0
    for m in (0, 1):
        for h in range(1, 9):
            w = causal_weights(np.zeros(32), figure_bias_row(m, h))
            worst = min(worst, abs((w[0] * 1000) % 1 - 0.5), abs((w[-1] * 1000) % 1 - 0.5))
            margin = min(margin, float(np.min(np.abs(np.cumsum(w) - 0.5))))
            half = figure_readouts(m, h)['half']
            assert w[: half + 1].sum() >= 0.5 > w[:half].sum()
    assert worst > 0.01
    assert margin > 5e-5
