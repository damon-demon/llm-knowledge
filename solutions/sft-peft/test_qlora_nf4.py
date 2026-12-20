import math
import re

import numpy as np
import pytest

from lora_layer import MODULES, linear_params, trainable
from params_flops import count_params
from qlora_nf4 import (
    BLOCKS,
    LLAMA3_8B,
    LLAMA3_70B,
    LLAMA32_1B,
    MODELS,
    NF4_TABLE,
    RANKS,
    block_mse,
    const_bits,
    dequantize_blockwise,
    figure_readouts,
    int4_levels,
    memory,
    nf4_levels,
    quantize_blockwise,
    samples,
)


def test_nf4_levels_rebuild_the_bitsandbytes_table():
    v = nf4_levels()
    assert v.shape == (16,)
    assert np.all(np.diff(v) > 0)
    assert (v[0], v[7], v[15]) == (-1.0, 0.0, 1.0)
    assert (np.sum(v < 0), np.sum(v > 0)) == (7, 8)
    # bitsandbytes 的表是 float32 算出来的，NormalDist 的分位数在最后几位和 SciPy 也可能不同：只要求差在 float32 的舍入以内
    np.testing.assert_allclose(v, NF4_TABLE, rtol=0, atol=1e-6)
    # 正态分位数的格点中间密、两头稀；offset 小一点，格点就往外撑
    assert NF4_TABLE[8] - NF4_TABLE[7] < 0.08 < 0.27 < NF4_TABLE[15] - NF4_TABLE[14]
    assert nf4_levels(0.99)[8] < nf4_levels()[8]


def test_int4_is_k_over_7():
    v = int4_levels()
    assert v.shape == (15,)
    assert v.tolist() == [k / 7 for k in range(-7, 8)]


def test_blockwise_round_trip_keeps_each_absmax_and_zero():
    rng = np.random.default_rng(0)
    w = rng.standard_normal(4 * 64)
    w[5] = 0.0
    codes, absmax = quantize_blockwise(w, NF4_TABLE, 64)
    assert codes.dtype == np.uint8 and codes.shape == (4, 64) and codes.max() <= 15
    np.testing.assert_array_equal(absmax, np.abs(w.reshape(4, 64)).max(axis=1))
    w_hat = dequantize_blockwise(codes, absmax, NF4_TABLE)
    # 每块绝对值最大的数落在 ±1 上，0 落在 0 上，反量化以后逐位相等
    for b in range(4):
        i = b * 64 + np.argmax(np.abs(w[b * 64:(b + 1) * 64]))
        assert w_hat[i] == w[i]
    assert w_hat[5] == 0.0
    # 其余的误差不超过这一块里相邻格点的半个间隔
    half_gap = np.diff(NF4_TABLE).max() / 2
    assert np.all(np.abs(w - w_hat) <= half_gap * np.repeat(absmax, 64) + 1e-15)


def test_ties_go_to_the_lower_level():
    codes, _ = quantize_blockwise(np.array([1 / 14, -1 / 14, 1.0, -1.0]), int4_levels(), 4)
    assert codes.tolist() == [[7, 6, 14, 0]]


@pytest.mark.parametrize('bad', [0, -64, 1.5, True])
def test_block_size_guard(bad):
    msg = re.escape(f'block size {bad} must be a positive integer')
    with pytest.raises(ValueError, match=msg):
        const_bits(bad, True)
    with pytest.raises(ValueError, match=msg):
        quantize_blockwise(np.zeros(64), NF4_TABLE, bad)
    with pytest.raises(ValueError, match=msg):
        block_mse(np.zeros(64), NF4_TABLE, bad)


def test_const_bits_and_double_quantization():
    assert const_bits(64, False) == 0.5
    assert const_bits(64, True) == 8 / 64 + 32 / (64 * 256) == 0.126953125
    assert const_bits(64, False) - const_bits(64, True) == 0.373046875
    assert [const_bits(b, False) for b in BLOCKS] == [1, 0.5, 0.25, 0.125]
    assert [const_bits(b, True) for b in BLOCKS] == [0.25390625, 0.126953125, 0.0634765625, 0.03173828125]
    assert const_bits(1, False) == 32


def test_memory_of_the_three_ways():
    assert count_params(LLAMA3_8B) == 8_030_261_248
    assert linear_params(LLAMA3_8B) == 6_979_321_856
    assert trainable(LLAMA3_8B, (True,) * len(MODULES), 64) == 167_772_160
    assert memory(LLAMA3_8B, 64, 64, True) == (128_484_179_968, 18_744_877_056, 8_386_650_112)
    # LoRA 的一根和 lora 那一页一样：r = 16 时 16,731,611,136 字节
    assert memory(LLAMA3_8B, 16, 64, True)[1] == 16_731_611_136
    assert memory(LLAMA3_8B, 64, 64, False)[2] == 8_712_101_888
    assert count_params(LLAMA3_70B) == 70_553_706_496
    assert linear_params(LLAMA3_70B) == 68_451_041_280
    assert memory(LLAMA3_70B, 64, 64, True)[2] == 52_771_110_912
    assert figure_readouts(LLAMA3_70B, 32, 64, True)['qlora'] == '46.1 GB'
    # 1B 共享嵌入和输出矩阵，只算一次
    assert count_params(LLAMA32_1B) == 1_235_814_400
    assert count_params(LLAMA32_1B) - linear_params(LLAMA32_1B) == 128256 * 2048 + 33 * 2048
    assert memory(LLAMA32_1B, 64, 64, True)[2] == 1_748_873_216


def test_samples_are_exact_sums_of_twelve_uniforms():
    x = samples()
    assert x.shape == (4096,)
    assert x[:3].tolist() == [4664551012 / 2**32, -10265902048 / 2**32, 4230142575 / 2**32]
    assert all(float(v * 2**32).is_integer() for v in x)
    assert np.abs(x).max() < 6
    # 换一个种子和个数：和 TypeScript 的 qlSamples(4, 2) 逐位相同
    assert (samples(4, 2) * 2**32).tolist() == [550189941, -2883515340, -5160891484, 4011481162]


def test_nf4_beats_int4_at_every_block_and_both_grow_with_the_block():
    x = samples()
    nf4 = [block_mse(x, NF4_TABLE, b) for b in BLOCKS]
    int4 = [block_mse(x, int4_levels(), b) for b in BLOCKS]
    assert all(a < b for a, b in zip(nf4, int4))
    assert nf4 == sorted(nf4) and int4 == sorted(int4)
    with pytest.raises(ValueError, match='4096 samples do not split into blocks of 3'):
        block_mse(x, NF4_TABLE, 3)
    # 没有数时均方误差没有定义：报错，不返回 nan（qlBlockMse 一样）
    with pytest.raises(ValueError, match='no samples'):
        block_mse(np.array([]), NF4_TABLE, 64)


@pytest.mark.parametrize('cfg, r, block, dq, expected', [
    (LLAMA3_8B, 64, 64, True, ['128.5 GB', '18.7 GB', '8.4 GB', '4.127', '0.127', '8.60 × 10⁻³', '11.76 × 10⁻³']),
    (LLAMA32_1B, 8, 32, False, ['19.8 GB', '2.6 GB', '1.2 GB', '5.000', '1.000', '7.67 × 10⁻³', '9.40 × 10⁻³']),
    (LLAMA3_70B, 256, 256, True, ['1128.9 GB', '194.1 GB', '91.7 GB', '4.032', '0.032', '9.72 × 10⁻³', '16.09 × 10⁻³']),
    (LLAMA3_70B, 64, 256, True, ['1128.9 GB', '154.4 GB', '52.0 GB', '4.032', '0.032', '9.72 × 10⁻³', '16.09 × 10⁻³']),
])
def test_figure_readouts_are_the_typescript_strings(cfg, r, block, dq, expected):
    assert list(figure_readouts(cfg, r, block, dq).values()) == expected


def test_no_readout_lies_near_a_rounding_midpoint():
    # 均方误差的求和顺序和 TypeScript 不同，最后几位可能不一样：所有读数都要离进位的中点远
    def far(v, scale):
        f = v * scale - math.floor(v * scale)
        return abs(f - 0.5) > 1e-3

    for cfg in MODELS:
        for r in RANKS:
            for block in BLOCKS:
                for dq in (True, False):
                    assert all(far(m / 1e9, 10) for m in memory(cfg, r, block, dq))
                    assert far(const_bits(block, dq), 1000)
    x = samples()
    for block in BLOCKS:
        for levels in (NF4_TABLE, int4_levels()):
            assert far(block_mse(x, levels, block) * 1e3, 100)
