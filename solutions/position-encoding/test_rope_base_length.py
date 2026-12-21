import math

import numpy as np
import pytest
import torch

from rope_base_length import (
    BASES,
    LENGTHS,
    bf16_round,
    critical_dim,
    extrapolation_bound,
    figure_readouts,
    incomplete_pairs,
    num,
    spacing,
    wavelengths,
)

NB = '\u00a0'
# 每个 base（行）、每个训练长度 L（列）下，在 L 内转不满一圈的对数，和 tests/unit/rope-base.test.tsx 的 COUNTS 一样
COUNTS = [
    [4, 0, 0, 0, 0],
    [23, 18, 14, 4, 0],
    [35, 32, 29, 22, 15],
    [37, 33, 30, 24, 17],
    [41, 38, 35, 30, 24],
]


def test_the_wavelength_is_2pi_over_theta_and_ten_times_longer_every_16_pairs():
    lam = wavelengths(128, 1e4)
    assert lam.shape == (64,)
    assert lam[0] == 2 * math.pi
    # base 的乘方在不同的 libm 上可能差几个末位，所以比值留 1e-12
    np.testing.assert_allclose(lam[16:] / lam[:-16], 10.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(lam[63], 2 * math.pi * 1e4 ** (126 / 128), rtol=0, atol=1e-8)
    assert 4096 / lam[0] == pytest.approx(651.9, abs=0.05)
    for bad in (3, 0, 4.0):
        with pytest.raises(ValueError, match=rf'^d must be a positive even integer, got {bad}$'):
            wavelengths(bad, 1e4)
    with pytest.raises(ValueError, match='^d must be a positive even integer, got 3$'):
        incomplete_pairs(3, 1e4, 4096)
    # 守卫的两侧：d = 2、比 1 大一点的 base 能过，base = 1 报错
    assert wavelengths(2, 1.5).tolist() == [2 * math.pi]
    with pytest.raises(ValueError, match='the base b must be greater than 1, got 1'):
        wavelengths(128, 1)


def test_pairs_46_to_63_never_finish_a_turn_in_4096_and_the_table_holds_at_every_base_and_L():
    assert incomplete_pairs(128, 1e4, 4096).tolist() == list(range(46, 64))
    for bi, b in enumerate(BASES):
        for li, L in enumerate(LENGTHS):
            inc = incomplete_pairs(128, b, L).tolist()
            assert len(inc) == COUNTS[bi][li]
            assert inc == list(range(64 - len(inc), 64))
    # Llama 3 的 b = 5 × 10⁵：4096 内 32 对、8192 内 29 对
    assert [len(incomplete_pairs(128, 5e5, L)) for L in (4096, 8192)] == [32, 29]
    assert incomplete_pairs(64, 1e4, 4096).tolist() == list(range(23, 32))


def test_a_pair_whose_wavelength_equals_L_finishes_one_turn_and_is_not_counted():
    assert incomplete_pairs(2, 10.0, 2 * math.pi).tolist() == []
    assert incomplete_pairs(2, 10.0, 6.28).tolist() == [0]
    assert incomplete_pairs(4, 100.0, 63).tolist() == []
    assert incomplete_pairs(4, 100.0, 62.8).tolist() == [1]
    with pytest.raises(ValueError, match='the training length L must be positive, got 0'):
        incomplete_pairs(128, 1e4, 0)


def test_the_critical_dimension_is_92_for_llama2_and_counts_the_pairs_that_finish_a_turn():
    # 2310.05209 §3.2：LLaMA2（训练长度 4096）的临界维度是 92，剩下 36 维
    assert critical_dim(128, 1e4, 4096) == 92
    assert 128 - critical_dim(128, 1e4, 4096) == 36
    for b in BASES:
        for L in LENGTHS:
            assert critical_dim(128, b, L) == 2 * (64 - len(incomplete_pairs(128, b, L)))
    # 夹在 0 和 d 之间
    assert critical_dim(128, 500.0, 131072) == 128
    assert critical_dim(128, 1e4, 1.0) == 0
    with pytest.raises(ValueError, match='the training length L must be positive, got -1'):
        critical_dim(128, 1e4, -1)
    # d 也换一次：d = 64 时转得满一圈的是 23 对，46 维；d 和 base 不合法时报的错和 wavelengths 一样
    assert critical_dim(64, 1e4, 4096) == 46 == 2 * (32 - len(incomplete_pairs(64, 1e4, 4096)))
    assert critical_dim(64, 500.0, 131072) == 64
    with pytest.raises(ValueError, match='^d must be a positive even integer, got 3$'):
        critical_dim(3, 1e4, 4096)
    with pytest.raises(ValueError, match='^the base b must be greater than 1, got 1$'):
        critical_dim(128, 1, 4096)


def test_the_extrapolation_bound_of_a_larger_base_uses_the_critical_dimension_of_the_old_one():
    # 2310.05209 式 5：T_extra = 2π·β^(d_extra/d)，d_extra = 92 按 base 10⁴、训练长度 4096 算
    t = extrapolation_bound(128, 1e6, 4096)
    assert t == pytest.approx(2 * math.pi * 1e6 ** (92 / 128), rel=1e-12)
    assert round(t, -2) == 129000
    assert round(extrapolation_bound(128, 5e5, 4096), -2) == 78400
    # 不是按新的 base 算 d_extra：那样是 2π·10⁶ 的 62/128 次方
    assert critical_dim(128, 1e6, 4096) == 62
    # 守卫的两侧：比原来的 base 大一点就能过（同样的式子、同样的运算顺序，所以逐位相等），相等时报错
    assert extrapolation_bound(128, 1.5e4, 4096) == 2 * math.pi * 1.5e4 ** (92 / 128)
    with pytest.raises(ValueError, match='the new base must be larger than 10000.0, got 10000.0'):
        extrapolation_bound(128, 1e4, 4096)
    # d、L 和原来的 base 各换一次（同样的式子、同样的运算顺序，所以逐位相等）：d = 64 时 d_extra = 46，L = 8192 时 100，原来的 base 是 500 时 128
    assert extrapolation_bound(64, 1e6, 4096) == 2 * math.pi * 1e6 ** (46 / 64)
    assert extrapolation_bound(128, 1e6, 8192) == 2 * math.pi * 1e6 ** (100 / 128)
    assert extrapolation_bound(128, 1e4, 4096, base_train=500.0) == 2 * math.pi * 1e4
    with pytest.raises(ValueError, match='the new base must be larger than 500.0, got 500.0'):
        extrapolation_bound(128, 500.0, 4096, base_train=500.0)


def test_bf16_keeps_8_significant_bits_fp16_11_and_fp32_24():
    assert [spacing(x, 8) for x in (255, 256, 511, 2047, 2048, 4095, 4096)] == [1, 2, 2, 8, 16, 16, 32]
    assert spacing(4095, 11) == 2
    assert spacing(4095, 24) == 2.0 ** -12
    # FP32 和 FP16 的间隔和 NumPy 的 np.spacing 一样
    for x in (1.0, 3.0, 2047.0, 4095.0, 4096.0, 8191.0, 32767.0, 131071.0, 2.0**24 - 1, 0.1):
        assert spacing(float(np.float32(x)), 24) == float(np.spacing(np.float32(x)))
    for x in (1.0, 3.0, 2047.0, 4094.0, 32766.0, 0.1):
        assert spacing(float(np.float16(x)), 11) == float(np.spacing(np.float16(x)))
    # BF16 的间隔按位模式逐个数出来：指数相同的 128 个 BF16 数，相邻两个差 2^(k−7)
    for k in range(-10, 30):
        hi = np.uint32((k + 127) << 7)
        vals = ((hi + np.arange(128, dtype=np.uint32)) << 16).astype(np.uint32).view(np.float32).astype(float)
        assert vals[0] == 2.0**k
        assert set(np.diff(vals).tolist()) == {spacing(2.0**k, 8)}
    # 守卫的两侧，和 TS 的 fpSpacing 报一样的话：1 位有效位能过（3 在 [2, 4) 里，间隔是 2），0 位、8.5 位报错；
    # 正数能过，0 和无穷大报错（无穷大 Python 写 inf，TS 写 Infinity）
    assert spacing(3.0, 1) == 2.0
    # 刚好在 2 的幂下面的数（math.log2 在这里会进位成 k）：间隔是下一档的一半
    for k in (1, 12, 24, 40):
        assert spacing(float(np.nextafter(2.0**k, 0)), 24) == 2.0 ** (k - 24)
    for bad in (0, 8.5):
        with pytest.raises(ValueError, match=f'the number of significant bits must be a positive integer, got {bad}'):
            spacing(4095, bad)
    for bad in (0, math.inf):
        with pytest.raises(ValueError, match=f'a positive finite number, got {bad}'):
            spacing(bad, 8)


def test_bf16_rounding_matches_torch_and_rounds_ties_to_even():
    ints = np.arange(0, 2**18, dtype=np.float32)
    ref = torch.from_numpy(ints).to(torch.bfloat16).to(torch.float32).numpy()
    np.testing.assert_array_equal(bf16_round(ints), ref)
    rng = np.random.default_rng(0)
    xs = (rng.standard_normal(20000) * 10.0 ** rng.integers(-6, 7, 20000)).astype(np.float32)
    np.testing.assert_array_equal(bf16_round(xs), torch.from_numpy(xs).to(torch.bfloat16).to(torch.float32).numpy())
    # 2056 在 2048 和 2064 正中间，进到偶数的 2048；2072 在 2064 和 2080 中间，进到 2080
    assert bf16_round(np.array([2056.0, 2072.0, 4095.0, 4087.0])).tolist() == [2048.0, 2080.0, 4096.0, 4080.0]
    # 256 以内的整数都精确，257 不是；2048 到 4096 之间离最近的 BF16 数最多差 8
    assert np.all(bf16_round(np.arange(257.0)) == np.arange(257.0))
    assert bf16_round(257.0) != 257.0
    m = np.arange(2048.0, 4096.0)
    assert np.max(np.abs(bf16_round(m) - m)) == 8
    # FP32 能精确表示 2²⁴ 以内的每个整数，2²⁴ + 1 不能
    assert float(np.float32(2**24 - 1)) == 2**24 - 1
    assert float(np.float32(2**24 + 1)) == 2**24
    with pytest.raises(ValueError, match='bf16_round needs finite numbers'):
        bf16_round(np.array([1.0, np.inf]))
    with pytest.raises(ValueError, match='bf16_round needs finite numbers'):
        bf16_round(np.array([1.0, np.nan]))


def test_the_figure_readouts_match_the_typescript_figure():
    rd = [[figure_readouts(b, l) for l in range(5)] for b in range(5)]
    assert {r['lo'] for row in rd for r in row} == {'6.28'}
    assert [row[0]['hi'] for row in rd] == [f'2.85{NB}×{NB}10³', f'5.44{NB}×{NB}10⁴', f'2.56{NB}×{NB}10⁶', f'5.06{NB}×{NB}10⁶', f'4.88{NB}×{NB}10⁷']
    assert [[r['incomplete'] for r in row] for row in rd] == COUNTS
    assert [[r['first'] for r in row] for row in rd] == [[64 - n if n else None for n in row] for row in COUNTS]
    assert [(r['L'], r['m'], r['bf16'], r['fp32']) for r in rd[1]] == [
        (2048, 2047, '8', '1/8192'),
        (4096, 4095, '16', '1/4096'),
        (8192, 8191, '32', '1/2048'),
        (32768, 32767, '128', '1/512'),
        (131072, 131071, '512', '1/128'),
    ]
    assert [row[0]['base'] for row in rd] == ['500', '10⁴', '5 × 10⁵', '10⁶', '10⁷']
    # 档位的守卫和 TS 的 rbReadouts 报一样的话：0 到 4 能过（上面），-1、5、1.5 报错
    for bad in (-1, 5, 1.5):
        with pytest.raises(ValueError, match=f'base index {bad} out of range'):
            figure_readouts(bad, 0)
        with pytest.raises(ValueError, match=f'length index {bad} out of range'):
            figure_readouts(0, bad)
    assert [num(6.2832), num(999.4), num(1000.0), num(54410.0)] == ['6.28', '999', f'1.00{NB}×{NB}10³', f'5.44{NB}×{NB}10⁴']
    # 读数格式的守卫和 TS 的 rbNum 报一样的话：正数能过（上面），0 和无穷大报错
    for bad in (0, math.inf):
        with pytest.raises(ValueError, match=f'a positive finite number, got {bad}'):
            num(bad)
