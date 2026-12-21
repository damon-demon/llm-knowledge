"""rope_interpolation.py 的测试：三种频率、斜坡、温度、dynamic 缩放，以及图的读数和 src/lib/rope-scaling.ts 对上。"""
import math

import numpy as np
import pytest

from rope_interpolation import (
    dynamic_ntk_inv_freq,
    dynamic_scale,
    figure_readouts,
    inv_freq,
    ntk_inv_freq,
    pi_inv_freq,
    yarn_inv_freq,
    yarn_inv_freq_index_ramp,
    yarn_logits,
    yarn_mscale,
    yarn_ramp,
)

SCALES = (2, 4, 8, 16, 32)


def turns(d, base, L):
    return L * inv_freq(d, base) / (2 * math.pi)


def test_inv_freq_is_base_to_the_minus_2i_over_d():
    theta = inv_freq(128, 10000.0)
    assert theta.shape == (64,)
    assert theta[0] == 1.0
    # 同一个式子换一种写法，最后一位可能不同，所以比较留 1e-15（θ 都不超过 1）
    np.testing.assert_allclose(theta, [10000.0 ** (-2 * i / 128) for i in range(64)], rtol=0, atol=1e-15)
    np.testing.assert_allclose(theta[16] / theta[0], 0.1, rtol=0, atol=1e-15)
    np.testing.assert_allclose(inv_freq(4, 100.0), [1.0, 0.1], rtol=0, atol=1e-15)
    # 守卫的两侧：最小的 d = 2 能过，奇数、0 和浮点数报错
    assert inv_freq(2, 10000.0).tolist() == [1.0]
    for bad in (7, 0, 2.0):
        with pytest.raises(ValueError, match=f'^d must be a positive even integer, got {bad}$'):
            inv_freq(bad, 10000.0)


def test_pi_dividing_positions_by_s_is_dividing_every_frequency_by_s():
    theta = inv_freq(128, 10000.0)
    m = np.arange(0, 32768, 7, dtype=float)
    for s in (*SCALES, 3):
        f = pi_inv_freq(128, 10000.0, s)
        np.testing.assert_allclose(f, theta / s, rtol=0, atol=1e-15)
        # 角度最大约 3.3 万弧度，(m/s)·θ 和 m·(θ/s) 差几个末位，所以留 1e-9
        np.testing.assert_allclose(np.outer(m / s, theta), np.outer(m, f), rtol=0, atol=1e-9)
    np.testing.assert_array_equal(pi_inv_freq(128, 10000.0, 1), theta)
    np.testing.assert_allclose(pi_inv_freq(64, 500000.0, 4), inv_freq(64, 500000.0) / 4, rtol=0, atol=1e-15)
    for bad in (0.5, float('nan')):
        with pytest.raises(ValueError, match=f'^the scale s must be at least 1, got {bad}$'):
            pi_inv_freq(128, 10000.0, bad)


def test_ntk_aware_keeps_pair_0_divides_the_last_pair_by_s_and_is_geometric_between():
    theta = inv_freq(128, 10000.0)
    for s in SCALES:
        f = ntk_inv_freq(128, 10000.0, s)
        assert f[0] == 1.0
        # 新的 base 的 −126/128 次方，和 θ/s 差几个末位
        np.testing.assert_allclose(f[-1], theta[-1] / s, rtol=0, atol=1e-18)
        # 和 src/lib/rope-scaling.ts 的闭式 s^(−2i/(d−2)) 一样
        np.testing.assert_allclose(f / theta, [s ** (-2 * i / 126) for i in range(64)], rtol=0, atol=1e-12)
        # 只把 base 乘上 s 的话，最后一对不是 θ/s
        assert abs(inv_freq(128, 10000.0 * s)[-1] * s / theta[-1] - 1) > 0.01
    assert round(10000.0 * 8 ** (128 / 126)) == 82685
    f64 = ntk_inv_freq(64, 10000.0, 8)
    np.testing.assert_allclose(f64[-1], inv_freq(64, 10000.0)[-1] / 8, rtol=0, atol=1e-18)
    np.testing.assert_allclose(ntk_inv_freq(128, 500000.0, 8) / inv_freq(128, 500000.0), [8 ** (-2 * i / 126) for i in range(64)], rtol=0, atol=1e-12)
    # 守卫的两侧：d = 4 能过（第 0 对不动，第 1 对正好除以 s），d = 2 报错
    np.testing.assert_allclose(ntk_inv_freq(4, 10000.0, 8), [1.0, 0.01 / 8], rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match='^NTK-aware needs d >= 4, got 2$'):
        ntk_inv_freq(2, 10000.0, 8)
    # d 不是正偶数时和 TS 一样先报 d 的错（3 在 4 以下，也不报 NTK-aware 的错）
    for bad in (3, 7, 0):
        with pytest.raises(ValueError, match=f'^d must be a positive even integer, got {bad}$'):
            ntk_inv_freq(bad, 10000.0, 8)
    with pytest.raises(ValueError, match='^the scale s must be at least 1, got 0.5$'):
        ntk_inv_freq(128, 10000.0, 0.5)


def test_the_yarn_ramp_is_0_below_alpha_1_above_beta_and_linear_in_r_between():
    np.testing.assert_allclose(yarn_ramp([0.999, 1, 1.031, 16.5, 31.969, 32, 32.01], 1, 32), [0, 0, 0.001, 0.5, 0.999, 1, 1], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(yarn_ramp([1.5, 6, 11], 2, 10), [0, 0.5, 1])
    # 守卫的两侧：α 比 β 小一点也能过，α = β 和 α > β 报错
    assert yarn_ramp(1.25, 1, 1.5) == 0.5
    for a, b in ((32, 1), (3, 3)):
        with pytest.raises(ValueError, match=f'^YaRN needs alpha < beta, got {a} and {b}$'):
            yarn_ramp(5, a, b)


def test_yarn_keeps_21_pairs_divides_18_by_s_and_ramps_25_between():
    theta = inv_freq(128, 10000.0)
    r = turns(128, 10000.0, 4096)
    for s in SCALES:
        f = yarn_inv_freq(128, 10000.0, s, 4096)
        np.testing.assert_array_equal(f[:21], theta[:21])
        np.testing.assert_array_equal(f[46:], theta[46:] / s)
        assert np.all((f[21:46] > theta[21:46] / s) & (f[21:46] < theta[21:46]))
        # 斜坡在 r 上线性：第 32 对 r = 6.52，γ = (r − 1)/31
        g = (r[32] - 1) / 31
        np.testing.assert_allclose(f[32] / theta[32], (1 - g) / s + g, rtol=0, atol=1e-12)
    np.testing.assert_allclose(yarn_inv_freq(128, 10000.0, 8, 4096)[32] / theta[32], 0.280778, rtol=0, atol=1e-6)

    def counts(d=128, base=10000.0, L=4096, alpha=1.0, beta=32.0):
        q = yarn_inv_freq(d, base, 8, L, alpha, beta) / inv_freq(d, base)
        return [int(np.sum(q == 1)), int(np.sum(q == 1 / 8))]

    # 和 src/lib/rope-scaling.ts 的测试换的设定一样
    assert counts() == [21, 18]
    assert counts(L=8192) == [26, 14]
    assert counts(base=500000.0) == [15, 32]
    assert counts(d=64) == [11, 9]
    assert counts(alpha=2.0, beta=16.0) == [26, 23]
    # α、β 推到两头：全部 r < α 就是 PI，全部 r > β 就是原来的频率
    np.testing.assert_array_equal(yarn_inv_freq(128, 10000.0, 8, 4096, 1e9, 2e9), theta / 8)
    np.testing.assert_array_equal(yarn_inv_freq(128, 10000.0, 8, 4096, 1e-9, 1e-8), theta)
    with pytest.raises(ValueError, match='^the training length L must be positive, got 0$'):
        yarn_inv_freq(128, 10000.0, 8, 0)
    with pytest.raises(ValueError, match='^the scale s must be at least 1, got 0.5$'):
        yarn_inv_freq(128, 10000.0, 0.5, 4096)


def test_s_equal_to_1_changes_no_frequency():
    theta = inv_freq(128, 10000.0)
    np.testing.assert_array_equal(pi_inv_freq(128, 10000.0, 1), theta)
    np.testing.assert_array_equal(ntk_inv_freq(128, 10000.0, 1), theta)
    # (1 − γ)·θ + γ·θ 和 θ 可能差几个末位，所以比较留 1e-16（θ 都不超过 1）
    np.testing.assert_allclose(yarn_inv_freq(128, 10000.0, 1, 4096), theta, rtol=0, atol=1e-16)


def test_yarn_temperature_scales_q_and_k_by_mscale_and_the_logits_by_its_square():
    assert yarn_mscale(1) == 1.0
    assert yarn_mscale(0.5) == 1.0
    assert yarn_mscale(math.e) == pytest.approx(1.1, rel=0, abs=1e-12)
    assert yarn_mscale(8) == pytest.approx(1.207944, rel=0, abs=1e-6)
    assert yarn_mscale(40) == pytest.approx(1.368888, rel=0, abs=1e-6)
    q = np.array([[1.0, 2.0, -1.0, 0.5], [0.0, 1.0, 1.0, -2.0]])
    k = np.array([[0.5, -1.0, 2.0, 1.0], [1.0, 1.0, 0.0, 0.0]])
    plain = q @ k.T / 2
    for s, want in ((1, 1.0), (8, 1.459129), (32, 1.813260)):
        np.testing.assert_allclose(yarn_logits(q, k, s), plain * want, rtol=0, atol=1e-5)
    # 只把 0.1 ln s + 1 乘在 logits 上是另一个数
    assert np.max(np.abs(yarn_logits(q, k, 8) - plain * yarn_mscale(8))) > 0.1
    for bad in (0, -1):
        with pytest.raises(ValueError, match=f'^the scale s must be positive, got {bad}$'):
            yarn_mscale(bad)


def test_dynamic_scaling_follows_the_current_length_and_does_nothing_below_the_training_length():
    assert [dynamic_scale(T, 4096) for T in (0, 100, 4096)] == [1.0, 1.0, 1.0]
    assert dynamic_scale(4097, 4096) == 4097 / 4096
    assert dynamic_scale(8192, 4096) == 2.0
    assert dynamic_scale(8192, 2048) == 4.0
    theta = inv_freq(128, 10000.0)
    np.testing.assert_allclose(dynamic_ntk_inv_freq(128, 10000.0, 4096, 4096), theta, rtol=0, atol=0)
    np.testing.assert_allclose(dynamic_ntk_inv_freq(128, 10000.0, 16384, 4096), ntk_inv_freq(128, 10000.0, 4), rtol=0, atol=0)
    # 不到训练长度时 dynamic NTK 也不改频率
    np.testing.assert_array_equal(dynamic_ntk_inv_freq(128, 10000.0, 1000, 4096), theta)
    # 长度从 4096 长到 16384 以后 base 变了：缓存里按旧 base 转过的 k 和现在的 q 对不上
    n = 3000
    old, new = n * dynamic_ntk_inv_freq(128, 10000.0, 4096, 4096), n * dynamic_ntk_inv_freq(128, 10000.0, 16384, 4096)
    assert old[0] == new[0]
    assert np.all(np.abs(old[1:] - new[1:]) > 1e-3)
    # 守卫的两侧：L 是不到 1 的正数也能过，0 报错
    assert dynamic_scale(1, 0.5) == 2.0
    with pytest.raises(ValueError, match='^the training length L must be positive, got 0$'):
        dynamic_scale(10, 0)
    with pytest.raises(ValueError, match='^the current length T must be >= 0, got -1$'):
        dynamic_scale(-1, 4096)


def test_the_index_linear_ramp_agrees_with_the_paper_only_at_the_two_ends():
    theta = inv_freq(128, 10000.0)
    paper = yarn_inv_freq(128, 10000.0, 8, 4096) / theta
    index = yarn_inv_freq_index_ramp(128, 10000.0, 8, 4096) / theta
    np.testing.assert_array_equal(index[:21], paper[:21])
    np.testing.assert_array_equal(index[46:], paper[46:])
    np.testing.assert_allclose([paper[32], index[32]], [0.280778, 0.596154], rtol=0, atol=1e-6)
    np.testing.assert_allclose(index[21:46], [1 - 7 / 8 * (i - 20) / 26 for i in range(21, 46)], rtol=0, atol=1e-12)
    # 换 base、α、β：两端取整到第 14 和 32 对（b = 5×10⁵）、第 25 和 41 对（α = 2、β = 16）
    t5 = inv_freq(128, 500000.0)
    np.testing.assert_allclose(yarn_inv_freq_index_ramp(128, 500000.0, 8, 4096) / t5, [1 - 7 / 8 * min(max((i - 14) / 18, 0), 1) for i in range(64)], rtol=0, atol=1e-12)
    np.testing.assert_allclose(yarn_inv_freq_index_ramp(128, 10000.0, 8, 4096, 2.0, 16.0) / theta, [1 - 7 / 8 * min(max((i - 25) / 16, 0), 1) for i in range(64)], rtol=0, atol=1e-12)


def test_the_figure_readouts_match_the_typescript_figure():
    # 第二个参数是「倍数 s」的档位 0 到 4，和 TS 的 rsReadouts 一样
    got = {(m, s): figure_readouts(m, i) for m in range(3) for i, s in enumerate(SCALES)}
    for s in SCALES:
        assert got[0, s] == {'hi': f'1/{s}', 'lo': f'1/{s}', 'keep': 0, 'full': 64, 'mid': 0, 'incomplete': 18, 'oob': 0, 'temp': None}
        assert {k: got[1, s][k] for k in ('hi', 'lo', 'keep', 'full', 'mid', 'oob', 'temp')} == {'hi': '1', 'lo': f'1/{s}', 'keep': 1, 'full': 1, 'mid': 62, 'oob': 17, 'temp': None}
        assert {k: got[2, s][k] for k in ('hi', 'lo', 'keep', 'full', 'mid', 'oob')} == {'hi': '1', 'lo': f'1/{s}', 'keep': 21, 'full': 18, 'mid': 25, 'oob': 0}
    assert [got[2, s]['temp'] for s in SCALES] == [('1.069', '1.143'), ('1.139', '1.296'), ('1.208', '1.459'), ('1.277', '1.631'), ('1.347', '1.813')]
    # 方法的守卫和 TS 的 rsRatio 报一样的话：0 到 2 能过（上面），-1、3、1.5 报错
    for bad in (-1, 3, 1.5):
        with pytest.raises(ValueError, match=f'^method {bad} out of range$'):
            figure_readouts(bad, 2)
    # 倍数档位的守卫和 TS 的 rsReadouts 一样：0 到 4 能过（上面），-1、5、1.5 报错；传 s 本身（8）也报错
    for bad in (-1, 5, 1.5, 8):
        with pytest.raises(ValueError, match=f'^scale index {bad} out of range$'):
            figure_readouts(0, bad)
