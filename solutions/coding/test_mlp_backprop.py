import numpy as np
import pytest

from mlp_backprop import backward, forward, init_params, sgd_step


def batch(B=5, D=4, C=3, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(B, D)), rng.integers(0, C, size=B)


def numerical_grad(params, x, y, name, eps=1e-6):
    """中心差分：(L(θ + ε) − L(θ − ε)) / 2ε，逐个元素扰动"""
    grad = np.zeros_like(params[name])
    for idx in np.ndindex(params[name].shape):
        old = params[name][idx]
        params[name][idx] = old + eps
        up, _ = forward(params, x, y)
        params[name][idx] = old - eps
        down, _ = forward(params, x, y)
        params[name][idx] = old
        grad[idx] = (up - down) / (2 * eps)
    return grad


def test_gradients_have_the_same_shapes_as_the_parameters():
    params = init_params(4, 6, 3)
    x, y = batch()
    grads = backward(params, forward(params, x, y)[1])
    assert {k: v.shape for k, v in grads.items()} == {k: v.shape for k, v in params.items()}


@pytest.mark.parametrize("name", ["W1", "b1", "W2", "b2"])
def test_backward_matches_finite_differences(name):
    params = init_params(4, 6, 3, seed=2)
    params["b1"] += 0.1  # 让 b1 也不为 0，梯度检查覆盖到偏置
    x, y = batch()
    analytic = backward(params, forward(params, x, y)[1])[name]
    numeric = numerical_grad(params, x, y, name)
    rel = np.abs(analytic - numeric).max() / max(np.abs(analytic).max() + np.abs(numeric).max(), 1e-12)
    assert rel < 1e-6


def test_logit_gradients_sum_to_zero_over_classes():
    params = init_params(4, 6, 3)
    x, y = batch()
    grads = backward(params, forward(params, x, y)[1])
    # db2 = Σ_b dz2，而 dz2 的每一行 (p − Y)/B 加起来都是 0
    assert abs(grads["b2"].sum()) < 1e-12


def test_huge_logits_stay_finite():
    params = init_params(4, 6, 3)
    params["W2"] *= 1e4
    x, y = batch()
    loss, cache = forward(params, x, y)
    grads = backward(params, cache)
    assert np.isfinite(loss)
    assert all(np.isfinite(g).all() for g in grads.values())


def test_dead_relu_blocks_the_gradient():
    params = init_params(4, 6, 3)
    params["b1"][:] = -1e3  # 所有隐藏单元在 forward 时都是 0
    x, y = batch()
    grads = backward(params, forward(params, x, y)[1])
    assert not grads["W1"].any() and not grads["b1"].any() and not grads["W2"].any()


def test_training_fits_three_separable_blobs():
    rng = np.random.default_rng(0)
    centers = np.array([[3.0, 0.0], [-3.0, 0.0], [0.0, 3.0]])
    y = rng.integers(0, 3, size=96)
    x = centers[y] + rng.normal(scale=0.5, size=(96, 2))
    params = init_params(2, 16, 3, seed=3)
    first, _ = forward(params, x, y)
    for _ in range(200):
        loss, cache = forward(params, x, y)
        sgd_step(params, backward(params, cache), lr=0.5)
    last, cache = forward(params, x, y)
    assert last < 0.1 * first
    assert (cache["p"].argmax(axis=1) == y).mean() == 1.0
