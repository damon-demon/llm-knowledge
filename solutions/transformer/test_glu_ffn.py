import numpy as np
import pytest
import torch
import torch.nn.functional as F

from glu_ffn import ffn, init_ffn, init_swiglu, n_params, silu, swiglu_ffn, swiglu_hidden


def rand(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


def test_silu_is_x_times_sigmoid():
    x = np.linspace(-6.0, 6.0, 25)
    np.testing.assert_allclose(silu(x), F.silu(torch.from_numpy(x)).numpy(), rtol=1e-12, atol=1e-15)
    # 不是单调的：最小值约 −0.278，在 x ≈ −1.278 处
    assert silu(np.array(-1.278)) == pytest.approx(-0.2785, abs=1e-4)


def test_relu_ffn_matches_pytorch():
    p = init_ffn(16, 64, seed=5)
    x = rand(3, 16, seed=6)
    t = torch.from_numpy
    np.testing.assert_allclose(ffn(x, **p), (F.relu(t(x) @ t(p["W1"])) @ t(p["W2"])).numpy(), rtol=1e-12, atol=1e-14)


def test_swiglu_matches_a_pytorch_reference_with_named_weights():
    # 参考实现照 Hugging Face 的 LlamaMLP 写：down(silu(gate(x)) * up(x))。gate 和 up 换位置，结果就不一样
    d, h = 16, 48
    p = init_swiglu(d, h, seed=1)
    x = rand(2, 5, d, seed=2)
    t = torch.from_numpy
    ref = (F.silu(t(x) @ t(p["W_gate"])) * (t(x) @ t(p["W_up"]))) @ t(p["W_down"])
    np.testing.assert_allclose(swiglu_ffn(x, **p), ref.numpy(), rtol=1e-10, atol=1e-12)
    swapped = (F.silu(t(x) @ t(p["W_up"])) * (t(x) @ t(p["W_gate"]))) @ t(p["W_down"])
    assert not np.allclose(swapped.numpy(), ref.numpy(), atol=1e-3)


@pytest.mark.parametrize("kind", ["relu", "swiglu"])
def test_each_token_is_processed_independently(kind):
    # FFN 逐 token 计算，不在 token 之间混合信息：单独算某一行，结果一样
    p = init_swiglu(16, 48, seed=3) if kind == "swiglu" else init_ffn(16, 64, seed=3)
    f = swiglu_ffn if kind == "swiglu" else ffn
    x = rand(6, 16, seed=4)
    y = f(x, **p)
    for i in range(len(x)):
        np.testing.assert_allclose(f(x[i : i + 1], **p)[0], y[i], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    "d,multiple_of,multiplier,expected",
    [
        (768, 1, 1.0, 2048),  # 8·768/3 正好是整数：GLU Variants 论文里 T5 base 的 d_ff 从 3072 改成 2048
        (4096, 256, 1.0, 11008),  # Llama 2 7B
        (4096, 1024, 1.3, 14336),  # Llama 3 8B
        (8192, 4096, 1.3, 28672),  # Llama 2 70B
    ],
)
def test_hidden_dim_follows_the_llama_recipe(d, multiple_of, multiplier, expected):
    assert swiglu_hidden(d, multiple_of, multiplier) == expected


def test_two_thirds_hidden_matches_a_4d_ffn_in_params_and_flops():
    # 3 个 d × 8d/3 的矩阵 = 2 个 d × 4d 的矩阵 = 8d² 个参数；每个 token 的矩阵乘 FLOPs 都是 2 × 参数量，所以也相等
    d = 768
    glu, plain = init_swiglu(d, swiglu_hidden(d, multiple_of=1)), init_ffn(d, 4 * d)
    assert n_params(glu) == n_params(plain) == 8 * d * d
    # Llama 2 7B 取整到 256 的倍数：3 × 4096 × 11008 比 8 × 4096² 只多 0.78%
    assert 3 * 4096 * swiglu_hidden(4096) / (8 * 4096 * 4096) == pytest.approx(1.0078, abs=1e-4)
