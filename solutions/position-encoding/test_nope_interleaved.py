import math

import numpy as np
import pytest

from nope_interleaved import (
    INTERVAL,
    LAYERS,
    figure_curve,
    figure_readouts,
    llama4_scale,
    nope_layers,
    ssmax,
    swan_scale,
    target_weight,
    uniform_output,
)

# 图右边的两条曲线（T = 2^10 到 2^24），和 tests/unit/nope.test.tsx 的 PLAIN、LLAMA4 一样，都是四舍五入到 6 位的
PLAIN = [0.887904, 0.798327, 0.664292, 0.497302, 0.330926, 0.198264, 0.110039, 0.058223, 0.029984, 0.01522, 0.007668, 0.003849, 0.001928, 0.000965, 0.000483]
LLAMA4 = [0.887904, 0.798327, 0.664292, 0.648634, 0.570711, 0.512826, 0.471821, 0.441864, 0.418292, 0.39823, 0.380103, 0.363103, 0.346833, 0.331107, 0.315844]
# atol 1e-15：NumPy 和 math 的对数、exp 不保证逐位一样（看平台和 SIMD），差在末位；1/(m + 1) 那里除了 <bos> 一项都是 0，求和的次序不影响结果
ATOL = 1e-15


def test_nope_layers_are_layers_3_7_to_47_from_zero_and_twelve_of_forty_eight():
    assert (LAYERS, INTERVAL) == (48, 4)
    mask = nope_layers(LAYERS, INTERVAL)
    assert mask.shape == (48,) and mask.dtype == bool
    assert np.flatnonzero(mask).tolist() == list(range(3, 48, 4))
    assert int(mask.sum()) == 12
    # 第 0 层（最底下那层）用 RoPE，每组 4 层的最后一层不加
    assert not mask[0] and mask[3] and not mask[4]
    assert np.flatnonzero(nope_layers(24, 4)).tolist() == [3, 7, 11, 15, 19, 23]
    assert nope_layers(5, 1).all()
    assert not nope_layers(3, 4).any()
    # 守卫的两侧：1 层、间隔 1 能过（上面），0、−1 和小数报错
    for n, k in ((0, 4), (-1, 4), (2.5, 4), (48, 0), (48, -1), (48, 1.5)):
        with pytest.raises(ValueError, match=f'need two positive integers, got {n} and {k}'):
            nope_layers(n, k)
    assert nope_layers(1, 1).tolist() == [True]


def test_uniform_attention_under_the_causal_mask_writes_one_over_m_plus_one_and_the_position_can_be_read_back():
    out = uniform_output(64)
    assert out.shape == (64,)
    np.testing.assert_allclose(out, [1 / (m + 1) for m in range(64)], rtol=0, atol=ATOL)
    # 位置 0 只看自己（<bos>），输出是 1；位置 1 看 2 个 key，输出 1/2
    assert out[0] == 1.0 and out[1] == 0.5
    # 越往后越小、两两不同：前馈层从 1/(m + 1) 能读回 m
    assert np.all(np.diff(out) < 0)
    assert np.rint(1 / out - 1).astype(int).tolist() == list(range(64))
    assert uniform_output(1).tolist() == [1.0]
    for bad in (0, -1, 2.5):
        with pytest.raises(ValueError, match=f'T must be a positive integer, got {bad}'):
            uniform_output(bad)


def test_llama4_scale_is_one_below_8192_then_steps_by_a_tenth_of_ln_every_8192_positions():
    p = np.arange(0, 8191)
    assert llama4_scale(p).tolist() == [1.0] * 8191
    # p + 1 = 8192 是第一级：1 + 0.1·ln 2
    assert abs(llama4_scale(8191) - (1 + 0.1 * math.log(2))) < ATOL
    # 每一级里是常数，到 p + 1 = 16384 才跳到 1 + 0.1·ln 3
    block = llama4_scale(np.arange(8191, 16383))
    assert np.ptp(block) < ATOL
    assert abs(llama4_scale(16383) - (1 + 0.1 * math.log(3))) < ATOL
    for q in (131071, 262143, 2 ** 20 - 1, 10485759):
        assert abs(llama4_scale(q) - (1 + 0.1 * math.log(1 + (q + 1) // 8192))) < ATOL
    assert f'{float(llama4_scale(2 ** 20 - 1)):.3f}' == '1.486'
    assert f'{float(llama4_scale(10485759)):.3f}' == '1.716'
    # 页面写的另外两个数
    assert [f'{float(llama4_scale(p)):.3f}' for p in (8191, 131071)] == ['1.069', '1.283']
    # 两个常数换了，跳的地方和幅度跟着变
    assert abs(llama4_scale(1023, floor_scale=1024) - (1 + 0.1 * math.log(2))) < ATOL
    assert abs(llama4_scale(8191, attn_scale=0.2) - (1 + 0.2 * math.log(2))) < ATOL
    for bad in (-1, [0, -3], 2.5):
        with pytest.raises(ValueError, match='positions must be non-negative integers'):
            llama4_scale(bad)


def test_ssmax_multiplies_the_logits_by_s_ln_t_where_t_is_the_number_of_keys_in_the_row():
    rng = np.random.default_rng(0)
    for T in (2, 7, 100):
        z = rng.normal(size=(3, T))
        y = 0.4 * math.log(T) * z
        e = np.exp(y - y.max(axis=-1, keepdims=True))
        np.testing.assert_allclose(ssmax(z, 0.4), e / e.sum(axis=-1, keepdims=True), rtol=0, atol=ATOL)
    # s = 1/ln T 时就是普通的 softmax
    z = rng.normal(size=50)
    e = np.exp(z - z.max())
    np.testing.assert_allclose(ssmax(z, 1 / math.log(50)), e / e.sum(), rtol=0, atol=ATOL)
    # 目标比其余的高 g、s·g = 1 时，目标的权重是 1/(2 − 1/T)：T 再大也不会被摊到 0
    for T in (10, 1000, 100000):
        z = np.zeros(T)
        z[0] = 2.0
        # 1e-12：要和 1/(2 − 1/T) 比的是 T 项（最多 10 万项）求和以后的结果，舍入误差随项数累积，比 1e-15 大
        assert abs(ssmax(z, 0.5)[0] - 1 / (2 - 1 / T)) < 1e-12


def test_swan_scale_is_log_base_362_of_362_plus_p_and_never_below_one():
    assert abs(swan_scale(0) - 1.0) < ATOL
    assert abs(swan_scale(1024) - math.log(362 + 1024, 362)) < ATOL
    assert f'{float(swan_scale(1024)):.3f}' == '1.228'
    assert f'{float(swan_scale(32768)):.3f}' == '1.767'
    s = swan_scale(np.arange(0, 40000, 100))
    assert abs(s[0] - 1.0) < ATOL and np.all(np.diff(s) > 0)
    assert abs(swan_scale(100, a=10.0) - math.log10(110)) < ATOL
    for bad in (-1, 3.5):
        with pytest.raises(ValueError, match='positions must be non-negative integers'):
            swan_scale(bad)


def test_target_weight_equals_the_softmax_of_one_high_logit_among_equal_ones():
    for T, gap, scale in ((1, 9.0, 1.0), (5, 2.0, 1.0), (100, 9.0, 1.3), (4096, 9.0, 1.0)):
        z = np.zeros(T)
        z[0] = gap
        y = scale * z
        e = np.exp(y - y.max())
        # 1e-12：直接算的 softmax 要对 T 项（最多 4096 项）求和，舍入误差随项数累积，比 1e-15 大
        assert abs(target_weight(T, gap, scale) - (e / e.sum())[0]) < 1e-12
    assert target_weight(1, 9.0) == 1.0
    w = target_weight(np.array([2 ** k for k in range(10, 25)]), 9.0)
    assert np.all(np.diff(w) < 0)
    # 页面说的：SWAN-GPT 的放大乘在最后一个 query（p = T − 1）上时，T = 2^10 到 2^24 目标的权重都在 0.98 以上
    T = np.array([2 ** k for k in range(10, 25)])
    assert np.all(target_weight(T, 9.0, swan_scale(T - 1)) > 0.98)
    # logit 乘上大于 1 的数，目标分到的变多
    assert target_weight(2 ** 20, 9.0, 1.5) > target_weight(2 ** 20, 9.0)
    for bad in (0, -2, 2.5):
        with pytest.raises(ValueError, match='the number of keys must be positive integers'):
            target_weight(bad, 9.0)
    # 差和缩放的守卫（和 src/lib/nope.ts 的 npTarget 一样的话）：NaN、±Infinity 的差，Infinity、0 和负的缩放报错；缩放 1 能过
    for gap, scale, shown in ((float('nan'), 1.0, 'NaN and 1'), (float('inf'), 1.0, 'Infinity and 1'), (float('-inf'), 1.0, '-Infinity and 1'),
                              (9.0, float('inf'), '9 and Infinity'), (9.0, 0.0, '9 and 0'), (9.0, -1.0, '9 and -1'), (9.5, float('nan'), '9.5 and NaN')):
        with pytest.raises(ValueError, match=f'^the gap must be finite and the scale positive, got {shown}$'):
            target_weight(8, gap, scale)
    assert target_weight(8, 9.0, 1.0) == target_weight(8, 9.0)


def test_figure_curves_and_readouts_equal_the_typescript_ones():
    # atol 5e-7：PLAIN、LLAMA4 是四舍五入到 6 位的
    np.testing.assert_allclose(figure_curve(0), PLAIN, rtol=0, atol=5e-7)
    np.testing.assert_allclose(figure_curve(1), LLAMA4, rtol=0, atol=5e-7)
    # T ≤ 4096 时 p + 1 < 8192，两条曲线一样；T = 8192 起 Llama 4 那条高
    assert figure_curve(1)[:3].tolist() == figure_curve(0)[:3].tolist()
    assert np.all(figure_curve(1)[3:] > figure_curve(0)[3:])
    assert figure_readouts(0, 8) == {
        'name': '不调', 'key': 'plain', 'm': 8, 'frac': '1/9', 'w13': '0.497', 'w20': '0.008', 'w24': '0.000', 'scale20': '1.000',
    }
    assert figure_readouts(1, 63) == {
        'name': 'Llama 4', 'key': 'llama4', 'm': 63, 'frac': '1/64', 'w13': '0.649', 'w20': '0.380', 'w24': '0.316', 'scale20': '1.486',
    }
    assert figure_readouts(0, 0)['frac'] == '1/1'
    # 和 TS 一样，1.0 就是 1
    assert figure_readouts(1.0, 63) == figure_readouts(1, 63)
    # 没有读数挨着四舍五入的中点：最近的是 T = 2^24 时不调的 0.000483，离中点 0.017 个末位
    worst = min(abs((x * 1000) % 1 - 0.5) for t in (0, 1) for x in (*figure_curve(t)[[3, 10, 14]], float(llama4_scale(2 ** 20 - 1)) if t else 1.0))
    assert worst > 0.01
    for t in (-1, 2, 0.5):
        with pytest.raises(ValueError, match=f'the temperature switch is 0 or 1, got {t}'):
            figure_readouts(t, 8)
    for m in (-1, 64, 2.5):
        with pytest.raises(ValueError, match=f'position {m} out of range'):
            figure_readouts(0, m)
