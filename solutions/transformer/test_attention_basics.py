import numpy as np
import pytest
import torch
import torch.nn.functional as F

from attention_basics import attention_weights, causal_mask, rms_norm, sdpa, stable_softmax


def rand(*shape, seed=0, scale=1.0):
    return np.random.default_rng(seed).standard_normal(shape) * scale


def torch_sdpa(q, k, v, **kw):
    t = lambda a: torch.from_numpy(a)
    return F.scaled_dot_product_attention(t(q), t(k), t(v), **kw).numpy()


@pytest.mark.parametrize("causal", [False, True])
def test_matches_pytorch_sdpa(causal):
    B, H, T, d = 2, 3, 7, 16
    q, k, v = rand(B, H, T, d, seed=1), rand(B, H, T, d, seed=2), rand(B, H, T, d, seed=3)
    mask = causal_mask(T) if causal else None
    np.testing.assert_allclose(sdpa(q, k, v, mask), torch_sdpa(q, k, v, is_causal=causal), rtol=1e-10, atol=1e-12)


def test_logits_are_divided_by_sqrt_d():
    # q、k 各分量独立标准正态：q·k 的方差约为 d，除以 √d 之后约为 1，和 d 无关
    for d in (16, 256, 1024):
        q, k = rand(4000, d, seed=d), rand(4000, d, seed=d + 1)
        raw = np.sum(q * k, axis=-1)
        assert np.var(raw) == pytest.approx(d, rel=0.1)
        assert np.var(raw / np.sqrt(d)) == pytest.approx(1.0, rel=0.1)
    # 实现里用的正是 q·k / √d：两个 key 的权重之比等于 exp((q·k₁ − q·k₂) / √d)
    d = 64
    q, k = rand(1, d, seed=9), rand(2, d, seed=10)
    w = attention_weights(q, k)[0]
    assert w[0] / w[1] == pytest.approx(np.exp((q[0] @ k[0] - q[0] @ k[1]) / np.sqrt(d)))


def test_every_row_sums_to_one_and_ignores_the_future():
    T, d = 6, 8
    q, k, v = rand(T, d, seed=4), rand(T, d, seed=5), rand(T, d, seed=6)
    w = attention_weights(q, k, causal_mask(T))
    np.testing.assert_allclose(w.sum(axis=-1), np.ones(T))
    assert np.all(w[np.triu_indices(T, k=1)] == 0)
    # 改未来 token 的 k、v，前面位置的输出不变
    k2, v2 = k.copy(), v.copy()
    k2[-1] += 50.0
    v2[-1] += 50.0
    np.testing.assert_allclose(sdpa(q, k2, v2, causal_mask(T))[:-1], sdpa(q, k, v, causal_mask(T))[:-1])


def test_softmax_is_stable_for_huge_logits():
    np.testing.assert_allclose(stable_softmax(np.array([1000.0, 1001.0, 1002.0])), stable_softmax(np.array([0.0, 1.0, 2.0])))
    # logit 远超 exp 的上限（float64 约 709.8），结果仍然有限并且和 PyTorch 一致
    q, k, v = rand(1, 5, 8, seed=11, scale=30.0), rand(1, 5, 8, seed=12, scale=30.0), rand(1, 5, 8, seed=13)
    out = sdpa(q, k, v, causal_mask(5))
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, torch_sdpa(q, k, v, is_causal=True), rtol=1e-10, atol=1e-12)


def test_decoding_with_a_kv_cache_uses_a_bottom_right_aligned_mask():
    S, T, d = 9, 3, 8  # 缓存里一共 9 个 key，最后 3 个是这一步新算的 query
    q, k, v = rand(S, d, seed=14), rand(S, d, seed=15), rand(S, d, seed=16)
    full = sdpa(q, k, v, causal_mask(S))
    chunk = sdpa(q[-T:], k, v, causal_mask(T, S))
    np.testing.assert_allclose(chunk, full[-T:])
    assert causal_mask(1, S).all()  # 逐 token 解码：新 token 能看缓存里的全部 key
    # PyTorch 的 is_causal=True 按左上角对齐：T ≠ S 时和 KV cache 的语义不一样
    top_left = torch_sdpa(q[None, -T:], k[None], v[None], is_causal=True)[0]
    assert not np.allclose(top_left, full[-T:])


def test_rms_norm_matches_pytorch():
    x, w = rand(3, 5, 16, seed=17), rand(16, seed=18)
    t = torch.from_numpy
    np.testing.assert_allclose(rms_norm(x, w), F.rms_norm(t(x), (16,), t(w), eps=1e-6).numpy(), rtol=1e-10, atol=1e-12)
    # 不带 scale 时每个向量的 RMS 是 1，于是 |q·k| / √d ≤ √d
    q, k = rms_norm(rand(50, 16, seed=19, scale=100.0)), rms_norm(rand(50, 16, seed=20, scale=100.0))
    np.testing.assert_allclose(np.sqrt(np.mean(q * q, axis=-1)), np.ones(50), rtol=1e-6)
    assert np.abs(q @ k.T / np.sqrt(16)).max() <= np.sqrt(16)


def test_qk_norm_ignores_how_long_each_q_and_k_is():
    T, d = 6, 16
    q, k, v = rand(T, d, seed=21), rand(T, d, seed=22), rand(T, d, seed=23)
    # 每个 token 的 q、k 乘上不同的倍数：QK-norm 之后 attention 不变（只差 ε 带来的微小误差），不加 QK-norm 就变了
    cq = np.array([1.0, 30.0, 0.5, 7.0, 2.0, 100.0])[:, None]
    ck = np.array([0.5, 1.0, 50.0, 3.0, 4.0, 8.0])[:, None]
    mask = causal_mask(T)
    np.testing.assert_allclose(sdpa(q * cq, k * ck, v, mask, qk_norm=True), sdpa(q, k, v, mask, qk_norm=True), rtol=1e-4, atol=1e-6)
    assert not np.allclose(sdpa(q * cq, k * ck, v, mask), sdpa(q, k, v, mask))


def test_qk_norm_is_off_by_default():
    q, k, v = rand(4, 8, seed=24, scale=5.0), rand(4, 8, seed=25, scale=5.0), rand(4, 8, seed=26)
    np.testing.assert_allclose(sdpa(q, k, v), torch_sdpa(q, k, v), rtol=1e-10, atol=1e-12)
    assert not np.allclose(sdpa(q, k, v, qk_norm=True), sdpa(q, k, v))
