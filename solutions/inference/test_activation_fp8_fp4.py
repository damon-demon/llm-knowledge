import math

import pytest
import torch

from activation_fp8_fp4 import (avg_bits, e2m1, fake_quant_fp8, fake_quant_mx, fake_quant_nvfp4, kivi_quant, quant_asym,
                                quant_int8, smooth_quant_scales)

PHI = (math.sqrt(5) - 1) / 2


def toy():
    """activation-fp8-fp4 页的图：一个 token 的 32 个激活值，x_j = 1.2·(2·frac((j+1)φ) − 1)，第 10 个换成 23"""
    t = (torch.arange(32, dtype=torch.float64) + 1) * PHI
    x = 1.2 * (2 * (t - torch.floor(t)) - 1)
    x[9] = 23.0
    return x


def outlier_layer(seed=0):
    """64 个 token、16 个输入通道（通道 5 的激活大 20 倍）、8 个输出通道"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(64, 16, generator=g, dtype=torch.float64)
    x[:, 5] *= 20
    w = torch.randn(16, 8, generator=g, dtype=torch.float64) * 0.1
    return x, w


def rel(a, b):
    return (torch.linalg.norm(a - b) / torch.linalg.norm(b)).item()


def test_smoothing_keeps_the_product():
    x, w = outlier_layer()
    for alpha in (0.3, 0.5, 0.8):
        s = smooth_quant_scales(x.abs().amax(dim=0), w.abs().amax(dim=1), alpha)
        assert s.shape == (16,)
        # X 的第 j 列除以 s_j、W 的第 j 行乘 s_j
        torch.testing.assert_close((x / s) @ (s[:, None] * w), x @ w, rtol=1e-12, atol=1e-12)


def test_alpha_half_gives_both_sides_the_same_channel_max():
    x, w = outlier_layer()
    xa, wa = x.abs().amax(dim=0), w.abs().amax(dim=1)
    s = smooth_quant_scales(xa, wa, 0.5)
    torch.testing.assert_close((x / s).abs().amax(dim=0), (s[:, None] * w).abs().amax(dim=1), rtol=1e-12, atol=0)
    torch.testing.assert_close((x / s).abs().amax(dim=0), torch.sqrt(xa * wa), rtol=1e-12, atol=0)
    # α = 0 时 s = 1 / max|W_j|，权重每行的最大值都变成 1
    torch.testing.assert_close((smooth_quant_scales(xa, wa, 0.0)[:, None] * w).abs().amax(dim=1), torch.ones(16, dtype=torch.float64))


def test_smoothing_lowers_the_w8a8_error_with_an_outlier_channel():
    # W8A8：激活每个 token 一个 scale，权重每个输出通道（W 的每一列）一个 scale
    x, w = outlier_layer()
    plain = quant_int8(x, dim=-1) @ quant_int8(w, dim=0)
    s = smooth_quant_scales(x.abs().amax(dim=0), w.abs().amax(dim=1), 0.5)
    smooth = quant_int8(x / s, dim=-1) @ quant_int8(s[:, None] * w, dim=0)
    assert rel(smooth, x @ w) < 0.5 * rel(plain, x @ w)


def test_int8_error_is_at_most_half_a_step():
    x, _ = outlier_layer(3)
    for dim in (-1, 0):
        step = x.abs().amax(dim=dim, keepdim=True) / 127
        assert ((quant_int8(x, dim=dim) - x).abs() <= step / 2 + 1e-12).all()
    # 每行最大的那个值正好落在 ±127 格上
    torch.testing.assert_close(quant_int8(x, dim=-1).abs().amax(dim=-1), x.abs().amax(dim=-1), rtol=1e-12, atol=0)
    assert quant_int8(torch.tensor([[127.0, 2.5, -2.5, 0.5]], dtype=torch.float64)).tolist() == [[127, 2, -2, 0]]  # 恰在中间取偶数
    assert quant_int8(torch.zeros(2, 4, dtype=torch.float64)).tolist() == [[0.0] * 4] * 2  # 全是 0 时 scale 取 1，不出 NaN


def test_e4m3_rounding_and_saturation():
    one = torch.tensor(1.0, dtype=torch.float64)
    q = lambda v: fake_quant_fp8(torch.tensor([v], dtype=torch.float64), scale=one).item()
    assert [q(v) for v in (1.3, 0.3, 17.0, 19.0, 448.0, 449.0, 464.0, 500.0, -1e6)] == [1.25, 0.3125, 16.0, 20.0, 448.0, 448.0,
                                                                                          448.0, 448.0, -448.0]
    assert [q(v) for v in (2.0 ** -9, 3 * 2.0 ** -11, 2.0 ** -10)] == [2.0 ** -9, 2.0 ** -9, 0.0]
    # 不先截断时看 PyTorch 的版本：2.12 上 500 转成 NaN，2.15 上截到 448；fake_quant_fp8 先截断，两个版本都是 448
    raw = torch.tensor([500.0]).to(torch.float8_e4m3fn).float().item()
    assert math.isnan(raw) or raw == 448.0
    # 默认的 scale 把最大的值放到 448，最大的值原样回来
    x = toy()
    assert fake_quant_fp8(x)[9].item() == pytest.approx(23.0, abs=1e-12)


def test_e2m1_ties_and_saturation():
    t = lambda vs: e2m1(torch.tensor(vs, dtype=torch.float64)).tolist()
    assert t([0, 0.5, 1, 1.5, 2, 3, 4, 6]) == [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    assert t([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5]) == [0, 1, 1, 2, 2, 4, 4]
    assert t([0.26, 0.74, 2.51, 4.9, 5.01, 5.75, 7, 100]) == [0.5, 0.5, 3, 4, 6, 6, 6, 6]
    assert t([-2.6, -0.1]) == [-3, 0]


def test_mx_scale_is_a_power_of_two_and_clamps_above_six():
    # amax 7：X = 4 / 4 = 1，7 截到 6（OCP MX v1.0 §6.3）
    assert fake_quant_mx(torch.tensor([7.0, 1.0, 0.3, -0.2], dtype=torch.float64), block=4).tolist() == [6, 1, 0.5, 0]
    # 第一块 amax 23：X = 4，23 变成 24，1 / 4 恰在 0 和 0.5 中间取 0；第二块 amax 0.9：X = 1/8，0.9 缩放后 7.2，截到 6 变成 0.75
    x = torch.tensor([23.0, 1.0, 0.9, 0.1], dtype=torch.float64)
    assert fake_quant_mx(x, block=2).tolist() == [24, 0, 0.75, 0.125]


def test_nvfp4_block_with_the_tensor_amax_comes_back_exactly():
    x = torch.tensor([12, 1, 0.5, -3, 0.6, 0.2, -0.1, 0.05], dtype=torch.float64)
    xh = fake_quant_nvfp4(x, block=4)
    assert xh[0].item() == pytest.approx(12, abs=1e-12)
    # 第二块：0.6 / 6 · 224 = 22.4 转成 E4M3 是 22，scale = 22 / 224；0.6 缩放后是 6.11，截到 6
    assert xh[4].item() == pytest.approx(6 * 22 / 224, abs=1e-12)
    assert xh[5].item() == pytest.approx(2 * 22 / 224, abs=1e-12)


def test_average_bits():
    assert avg_bits(4, 8, 32) == 4.25
    assert avg_bits(4, 8, 16) == 4.5
    assert avg_bits(8, 32, 4096) == pytest.approx(8.0078125)


def test_the_readouts_of_the_figure():
    x = toy()
    rest = torch.ones(32, dtype=torch.bool)
    rest[9] = False

    def read(xh):
        e = (x - xh).abs()
        return round(xh[9].item(), 9), e[rest].mean().item(), int((xh[rest] == 0).sum())

    int8 = read(quant_int8(x[None, :], dim=-1)[0])
    fp8 = read(fake_quant_fp8(x))
    mx = read(fake_quant_mx(x))  # 默认每 32 个值一块
    nv = read(fake_quant_nvfp4(x))  # 默认每 16 个值一块
    assert int8[0] == 23 and int8[1] == pytest.approx(0.04868, abs=5e-6) and int8[2] == 2
    assert fp8[0] == 23 and fp8[1] == pytest.approx(0.011494, abs=5e-7) and fp8[2] == 0
    assert mx[0] == 24 and mx[1] == pytest.approx(0.56233, abs=5e-6) and mx[2] == 26
    assert nv[0] == 23 and nv[1] == pytest.approx(0.2969, abs=5e-5) and nv[2] == 13
    # 块小、scale 精细的 NVFP4 比 MXFP4 误差小
    assert nv[1] < mx[1]


def channel_outlier_keys(seed=1):
    """64 个 token、16 维的 key：通道 3 整体偏移 8，通道 11 大 10 倍；value 没有离群的通道"""
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(64, 16, generator=g, dtype=torch.float64)
    k[:, 3] += 8
    k[:, 11] *= 10
    return k, torch.randn(64, 16, generator=g, dtype=torch.float64)


def test_kivi_per_channel_keys_beat_per_token_on_channel_outliers():
    k, v = channel_outlier_keys()
    normal = torch.ones(16, dtype=torch.bool)
    normal[3] = normal[11] = False
    for bits in (2, 4):
        k_hat, _ = kivi_quant(k, v, bits=bits, group=32)
        per_token = quant_asym(k, bits, dim=-1)
        assert rel(k_hat, k) < rel(per_token, k)
        # 按 token 量化时，每个 token 的范围由两个离群的通道撑大，其余 14 个通道几乎都落在同一格里
        assert rel(k_hat[:, normal], k[:, normal]) < 0.5 * rel(per_token[:, normal], k[:, normal])


def test_kivi_groups_and_error_bounds():
    k, v = channel_outlier_keys(2)
    k_hat, v_hat = kivi_quant(k, v, bits=2, group=32)
    assert k_hat.shape == k.shape and v_hat.shape == v.shape
    # K：每个通道里每 32 个 token 一组，组内的最小、最大值原样回来，误差不超过半格
    kg = k.reshape(2, 32, 16)
    step = (kg.amax(dim=1, keepdim=True) - kg.amin(dim=1, keepdim=True)) / 3
    assert ((k_hat.reshape(2, 32, 16) - kg).abs() <= step / 2 + 1e-12).all()
    torch.testing.assert_close(k_hat.reshape(2, 32, 16).amax(dim=1), kg.amax(dim=1), rtol=1e-12, atol=1e-12)
    # 2 bit 只有 4 个格点：每组最多 4 个不同的值
    for g in range(2):
        for c in range(16):
            assert len(set(k_hat.reshape(2, 32, 16)[g, :, c].round(decimals=9).tolist())) <= 4
    # V：每个 token 一组
    vstep = (v.amax(dim=-1, keepdim=True) - v.amin(dim=-1, keepdim=True)) / 3
    assert ((v_hat - v).abs() <= vstep / 2 + 1e-12).all()
    torch.testing.assert_close(v_hat.amin(dim=-1), v.amin(dim=-1), rtol=1e-12, atol=1e-12)
    # 一组里的值都一样（范围是 0）：原样回来，不出 NaN
    flat = torch.full((4, 3), 2.0, dtype=torch.float64)
    assert quant_asym(flat, 2, dim=0).tolist() == flat.tolist()
