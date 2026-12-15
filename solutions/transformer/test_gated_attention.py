import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gated_attention import gated_attention


def make(T=6, D=16, H=4, elementwise=False, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, D))
    Wq, Wk, Wv, Wo = (rng.standard_normal((D, D)) / np.sqrt(D) for _ in range(4))
    Wg = rng.standard_normal((D, D if elementwise else H))
    return x, Wq, Wk, Wv, Wg, Wo, H


def reference(x, Wq, Wk, Wv, Wg, Wo, H, gate=True):
    # 用 PyTorch 独立写一遍：SDPA 的输出 (T, H, dh) 乘门 (T, H, 1) 或 (T, H, dh)，再拼回去做 W_O
    t = torch.from_numpy
    T, D = x.shape
    heads = lambda W: (t(x) @ t(W)).reshape(T, H, D // H).transpose(0, 1)  # (H, T, dh)
    o = F.scaled_dot_product_attention(heads(Wq), heads(Wk), heads(Wv), is_causal=True).transpose(0, 1)  # (T, H, dh)
    if gate:
        o = o * torch.sigmoid(t(x) @ t(Wg)).reshape(T, H, -1)
    return (o.reshape(T, D) @ t(Wo)).numpy()


@pytest.mark.parametrize("elementwise", [False, True], ids=["head-wise", "elementwise"])
def test_matches_a_pytorch_reference(elementwise):
    args = make(elementwise=elementwise)
    np.testing.assert_allclose(gated_attention(*args), reference(*args), rtol=1e-10, atol=1e-12)


def test_a_zero_gate_weight_halves_the_output():
    # Wg = 0 时每个门都是 σ(0) = 0.5；W_O 是线性的，所以输出正好是不加门时的一半
    x, Wq, Wk, Wv, Wg, Wo, H = make()
    half = gated_attention(x, Wq, Wk, Wv, np.zeros_like(Wg), Wo, H)
    np.testing.assert_allclose(half, 0.5 * reference(x, Wq, Wk, Wv, Wg, Wo, H, gate=False), rtol=1e-10, atol=1e-12)


def test_closing_one_head_removes_exactly_its_contribution():
    x, Wq, Wk, Wv, Wg, Wo, H = make()
    dh = x.shape[1] // H
    # 让 x 的第 0 维恒为 1，第 2 个 head 的门权重只在这一维上取 −60：这个 head 在每个位置的门都是 σ(−60) ≈ 0
    x[:, 0] = 1.0
    closed = Wg.copy()
    closed[:, 2] = 0.0
    closed[0, 2] = -60.0
    out = gated_attention(x, Wq, Wk, Wv, closed, Wo, H)
    # 等价于：第 2 个 head 的门照常，但 W_O 里属于它的那几行置 0
    Wo_without = Wo.copy()
    Wo_without[2 * dh : 3 * dh] = 0.0
    np.testing.assert_allclose(out, gated_attention(x, Wq, Wk, Wv, Wg, Wo_without, H), rtol=1e-10, atol=1e-12)
    assert not np.allclose(out, gated_attention(x, Wq, Wk, Wv, Wg, Wo, H))


def test_the_gate_keeps_attention_causal():
    # 门只用当前位置的 x_t：改最后一个 token，前面位置的输出不变
    x, Wq, Wk, Wv, Wg, Wo, H = make()
    x2 = x.copy()
    x2[-1] += 5.0
    a = gated_attention(x, Wq, Wk, Wv, Wg, Wo, H)
    b = gated_attention(x2, Wq, Wk, Wv, Wg, Wo, H)
    np.testing.assert_allclose(a[:-1], b[:-1], rtol=1e-10, atol=1e-12)
    assert not np.allclose(a[-1], b[-1])
