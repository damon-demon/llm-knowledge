import numpy as np
import pytest
import torch
import torch.nn.functional as F

from rmsnorm_dyt import dyt, dyt_backward, layer_norm, layer_norm_backward, rms_norm, rms_norm_backward

D = 8


def rand(*shape, seed=0, scale=1.0):
    return np.random.default_rng(seed).standard_normal(shape) * scale


def setup(seed=0, scale=1.0):
    """输入 (2, 3, D)，参数都不是 1 / 0，免得 γ、β、α 的错误被恰好抵消"""
    x = rand(2, 3, D, seed=seed, scale=scale) + 0.3 * scale
    p = {"gamma": 1.0 + 0.5 * rand(D, seed=seed + 1), "beta": 0.5 * rand(D, seed=seed + 2), "alpha": np.array(0.6)}
    return x, p


def forward(name, x, p, eps=None):
    kw = {} if eps is None else {"eps": eps}
    if name == "layer_norm":
        return layer_norm(x, p["gamma"], p["beta"], **kw)
    if name == "rms_norm":
        return rms_norm(x, p["gamma"], **kw)
    return dyt(x, p["alpha"], p["gamma"], p["beta"])


def backward(name, dy, cache):
    grads = {"layer_norm": layer_norm_backward, "rms_norm": rms_norm_backward, "dyt": dyt_backward}[name](dy, cache)
    keys = {"layer_norm": ["x", "gamma", "beta"], "rms_norm": ["x", "gamma"], "dyt": ["x", "alpha", "gamma", "beta"]}[name]
    return dict(zip(keys, grads))


@pytest.mark.parametrize("scale", [1.0, 1e-3], ids=["unit", "tiny"])
@pytest.mark.parametrize("name", ["layer_norm", "rms_norm"])
def test_forward_matches_pytorch(name, scale):
    # tiny：输入的方差和 ε 同一量级，ε 放在根号外面时和 PyTorch 差得很远
    x, p = setup(scale=scale)
    t = torch.from_numpy
    if name == "layer_norm":
        ref = F.layer_norm(t(x), (D,), t(p["gamma"]), t(p["beta"]), eps=1e-5)
        y, _ = layer_norm(x, p["gamma"], p["beta"], eps=1e-5)
    else:
        ref = F.rms_norm(t(x), (D,), t(p["gamma"]), eps=1e-6)
        y, _ = rms_norm(x, p["gamma"], eps=1e-6)
    np.testing.assert_allclose(y, ref.numpy(), rtol=1e-10, atol=1e-12)


def numerical_grad(name, x, p, wrt, w, eps=1e-6):
    """中心差分：L = Σ y ⊙ w 对某个输入或参数的梯度，逐个元素扰动"""
    target = x if wrt == "x" else p[wrt]
    grad = np.zeros_like(target)
    for idx in np.ndindex(target.shape):
        old = target[idx]
        target[idx] = old + eps
        up = np.sum(forward(name, x, p)[0] * w)
        target[idx] = old - eps
        down = np.sum(forward(name, x, p)[0] * w)
        target[idx] = old
        grad[idx] = (up - down) / (2 * eps)
    return grad


CASES = [
    ("layer_norm", "x"), ("layer_norm", "gamma"), ("layer_norm", "beta"),
    ("rms_norm", "x"), ("rms_norm", "gamma"),
    ("dyt", "x"), ("dyt", "alpha"), ("dyt", "gamma"), ("dyt", "beta"),
]


@pytest.mark.parametrize("name,wrt", CASES, ids=[f"{n}-{w}" for n, w in CASES])
def test_backward_matches_finite_differences(name, wrt):
    x, p = setup(seed=3)
    w = rand(*x.shape, seed=9)  # L = Σ y ⊙ w，所以传进 backward 的 dy 就是 w
    _, cache = forward(name, x, p)
    analytic = backward(name, w, cache)[wrt]
    numeric = numerical_grad(name, x, p, wrt, w)
    assert np.shape(analytic) == np.shape(numeric)
    rel = np.abs(analytic - numeric).max() / max(np.abs(analytic).max() + np.abs(numeric).max(), 1e-12)
    assert rel < 1e-6


def test_layer_norm_input_gradient_ignores_shifts_and_scales():
    # LN(x + c·1) = LN(x)，ε = 0 时还有 LN(c·x) = LN(x)：dx 和 1、和 x̂ 都正交
    x, p = setup(seed=5)
    _, cache = layer_norm(x, p["gamma"], p["beta"], eps=0.0)
    dx = layer_norm_backward(rand(*x.shape, seed=6), cache)[0]
    np.testing.assert_allclose(dx.sum(axis=-1), 0.0, atol=1e-12)
    np.testing.assert_allclose((dx * cache["xhat"]).sum(axis=-1), 0.0, atol=1e-12)


def test_rms_norm_input_gradient_ignores_scales_only():
    # ε = 0 时 RMSNorm(c·x) = RMSNorm(x)：dx 和 x 正交；但它不减均值，所以 dx 的和一般不为 0
    x, p = setup(seed=7)
    _, cache = rms_norm(x, p["gamma"], eps=0.0)
    dx = rms_norm_backward(rand(*x.shape, seed=8), cache)[0]
    np.testing.assert_allclose((dx * x).sum(axis=-1), 0.0, atol=1e-12)
    assert np.abs(dx.sum(axis=-1)).min() > 1e-3


def test_dyt_saturates_instead_of_normalizing():
    x, p = setup(seed=11)
    x = np.sign(x) * (0.1 + np.abs(x))  # 每个元素离 0 至少 0.1
    big = 1000.0 * x
    # LN 不看整体尺度：放大 1000 倍，输出不变（ε = 0 时严格成立）
    np.testing.assert_allclose(layer_norm(big, p["gamma"], p["beta"], eps=0.0)[0], layer_norm(x, p["gamma"], p["beta"], eps=0.0)[0], atol=1e-12)
    # DyT 逐元素压进 (β − |γ|, β + |γ|)，大输入全部饱和，梯度几乎为 0
    y, cache = dyt(big, p["alpha"], p["gamma"], p["beta"])
    assert np.all(np.abs(y - p["beta"]) <= np.abs(p["gamma"]) + 1e-12)
    np.testing.assert_allclose(np.abs(y - p["beta"]), np.broadcast_to(np.abs(p["gamma"]), y.shape), rtol=1e-6)
    assert np.abs(dyt_backward(np.ones_like(big), cache)[0]).max() < 1e-12
