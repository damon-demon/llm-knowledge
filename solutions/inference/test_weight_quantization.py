import numpy as np
import pytest

from weight_quantization import (awq_search_scale, dequantize, effective_bits, gptq_quantize, group_scales, output_error,
                                 quantize_rtn)

PHI, PLASTIC, SQRT2M1 = 0.6180339887498949, 0.7548776662466927, 0.4142135623730951


def frac(x):
    return x - np.floor(x)


def toy():
    """weight-quantization 页的图：8 × 32 的权重（输入通道 21 乘 4），64 个 token 的激活（输入通道 6 乘 8，通道之间相关）"""
    i, j = np.meshgrid(np.arange(8), np.arange(32), indexing='ij')
    w = 0.5 * (2 * frac((i * 32 + j + 1) * PHI) - 1)
    w[:, 21] *= 4
    t, j = np.meshgrid(np.arange(64), np.arange(32), indexing='ij')
    x = (2 * frac((t * 32 + j + 1) * PLASTIC) - 1) + 1.5 * (2 * frac((t + 1) * PHI) - 1) * (2 * frac((j + 1) * SQRT2M1) - 1)
    x[:, 6] *= 8
    return w, x


def correlated(seed, n=256, d=24, rows=6):
    """相关的输入（一个共同的分量）和随机权重"""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)) + 1.5 * rng.normal(size=(n, 1)) * rng.normal(size=(1, d))
    return rng.normal(size=(rows, d)), x


def rtn_hat(w, bits, group):
    return dequantize(*quantize_rtn(w, bits, group))


def gptq_explicit(w, H, bits, group, damp=0.01):
    """GPTQ 式 (2)、(3) 的直接写法：显式的 H⁻¹，每量化一列做一次高斯消元，按同一个列的顺序"""
    scale, qmax = group_scales(w, bits, group)
    w = w.astype(float).copy()
    n = w.shape[1]
    Hinv = np.linalg.inv(H + damp * np.mean(np.diag(H)) * np.eye(n))
    q = np.zeros_like(w)
    for j in range(n):
        q[:, j] = np.clip(np.round(w[:, j] / scale[:, j]), -qmax, qmax)
        w -= np.outer((w[:, j] - q[:, j] * scale[:, j]) / Hinv[j, j], Hinv[:, j])
        Hinv -= np.outer(Hinv[:, j], Hinv[j, :]) / Hinv[j, j]
    return q, scale


def test_one_scale_per_group_along_the_input_dimension():
    w = np.array([[1.0, -3.0, 0.5, 2.0], [0.1, 0.2, -0.4, 0.3]])
    scale, qmax = group_scales(w, 3, 2)
    assert qmax == 3
    np.testing.assert_allclose(scale, [[1, 1, 2 / 3, 2 / 3], [0.2 / 3, 0.2 / 3, 0.4 / 3, 0.4 / 3]])
    assert group_scales(w, 4, 8)[0].shape == w.shape
    assert np.unique(group_scales(w, 4, 8)[0]).size == 1
    assert np.unique(group_scales(w, 4, 4)[0]).size == 2
    with pytest.raises(ValueError):
        group_scales(w, 4, 3)


def test_rtn_lands_on_integers_within_qmax_and_moves_no_weight_by_more_than_half_a_step():
    w, _ = toy()
    for bits, group in [(2, 256), (3, 8), (4, 32), (8, 32)]:
        q, scale = quantize_rtn(w, bits, group)
        qmax = 2 ** (bits - 1) - 1
        assert np.array_equal(q, np.round(q)) and np.abs(q).max() == qmax
        assert (np.abs(q).reshape(-1, group).max(axis=1) == qmax).all()
        assert (np.abs(w - dequantize(q, scale)) <= scale / 2 + 1e-12).all()
    assert quantize_rtn(np.array([[7.0, 2.5, -2.5, 0.5]]), 4, 4)[0].tolist() == [[7, 2, -2, 0]]  # 恰在中间取偶数
    assert quantize_rtn(np.array([[0.0, 0.0, 1.0, -0.5]]), 4, 2)[0].tolist() == [[0, 0, 7, -4]]  # 全是 0 的组：scale 取 1，不出 NaN


def test_more_bits_and_smaller_groups_lower_the_error():
    w = np.random.default_rng(0).normal(size=(16, 64))
    for group in (w.size, 64, 16):
        errs = [np.mean((w - rtn_hat(w, b, group)) ** 2) for b in range(2, 9)]
        assert all(a > b for a, b in zip(errs, errs[1:]))
    for bits in (3, 4):
        errs = [np.mean((w - rtn_hat(w, bits, g)) ** 2) for g in (w.size, 64, 16)]
        assert errs[0] > errs[1] > errs[2]


def test_effective_bits_is_b_plus_the_scale_shared_by_the_group():
    assert effective_bits(4, 128) == 4.125
    assert effective_bits(4, 256) == 4.0625
    assert effective_bits(3, 8) == 5.0
    assert effective_bits(4, 128, scale_bits=32) == 4.25


def test_gptq_with_a_diagonal_hessian_propagates_nothing_and_is_rtn():
    w, _ = toy()
    H = np.diag(np.arange(1.0, 33.0))
    for bits, group in [(3, 256), (4, 32), (4, 8)]:
        q, scale = gptq_quantize(w, H, bits, group)
        q0, scale0 = quantize_rtn(w, bits, group)
        assert np.array_equal(q, q0) and np.array_equal(scale, scale0)


def test_gptq_cholesky_form_matches_the_explicit_inverse_hessian_updates():
    for seed in range(3):
        w, x = correlated(seed)
        H = 2 * x.T @ x
        for bits, group in [(3, w.size), (4, w.shape[1]), (4, 8)]:
            q, scale = gptq_quantize(w, H, bits, group)
            q1, scale1 = gptq_explicit(w, H, bits, group)
            assert np.array_equal(q, q1)
            np.testing.assert_allclose(scale, scale1)


def test_gptq_lowers_the_output_error_on_correlated_inputs():
    for seed in range(3):
        w, x = correlated(seed)
        for bits in (3, 4):
            g = dequantize(*gptq_quantize(w, 2 * x.T @ x, bits, w.shape[1]))
            assert output_error(w, g, x) < output_error(w, rtn_hat(w, bits, w.shape[1]), x)


def test_awq_scaling_keeps_the_product_and_alpha_zero_is_rtn():
    w, x = toy()
    alpha, s = awq_search_scale(w, x, 4, 32)
    np.testing.assert_allclose((x / s) @ (w * s).T, x @ w.T)
    alpha, s0 = awq_search_scale(w, x, 4, 32, grid=1)
    assert alpha == 0 and (s0 == 1).all()


def test_awq_returns_the_alpha_with_the_smallest_output_error_on_its_grid():
    w, x = toy()
    for bits, group, grid in [(4, 32, 20), (3, 8, 20), (4, 256, 10)]:
        alpha, s = awq_search_scale(w, x, bits, group, grid)
        errs = []
        for k in range(grid):
            sk = np.abs(x).mean(axis=0) ** (k / grid)
            errs.append(output_error(w, rtn_hat(w * sk, bits, group) / sk, x))
        assert alpha == int(np.argmin(errs)) / grid
        np.testing.assert_allclose(s, np.abs(x).mean(axis=0) ** alpha)
    sign = np.where(np.arange(64 * 32).reshape(64, 32) % 3 == 0, -1.0, 1.0)
    assert awq_search_scale(w, sign, 4, 32)[0] == 0  # |x| = 1 everywhere: every α gives the same error, keep the first (0)


def test_output_error_is_relative():
    w, x = toy()
    assert output_error(w, w, x) == 0
    assert output_error(w, np.zeros_like(w), x) == pytest.approx(1.0)
    assert output_error(w, 2 * w, x) == pytest.approx(1.0)


def test_the_readouts_of_the_figure():
    w, x = toy()
    H = 2 * x.T @ x
    r = rtn_hat(w, 4, 32)
    assert np.mean((w - r) ** 2) == pytest.approx(2.2849e-3, abs=1e-7)
    assert output_error(w, r, x) == pytest.approx(0.1168, abs=1e-4)
    g = dequantize(*gptq_quantize(w, H, 4, 32))
    assert np.mean((w - g) ** 2) == pytest.approx(6.8421e-3, abs=1e-7)
    assert output_error(w, g, x) == pytest.approx(0.0396, abs=1e-4)
    alpha, s = awq_search_scale(w, x, 4, 32)
    a = rtn_hat(w * s, 4, 32) / s
    assert alpha == 0.45 and s[6] == pytest.approx(2.243, abs=1e-3)
    assert np.mean((w - a) ** 2) == pytest.approx(3.0708e-3, abs=1e-7)
    assert output_error(w, a, x) == pytest.approx(0.0658, abs=1e-4)
    assert output_error(w, rtn_hat(w, 3, 256), x) == pytest.approx(0.6888, abs=1e-4)
    assert output_error(w, dequantize(*gptq_quantize(w, H, 3, 8)), x) == pytest.approx(0.0485, abs=1e-4)
