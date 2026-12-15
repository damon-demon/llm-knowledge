import numpy as np
import pytest
import torch

from hyper_connections_attnres import attn_res, mhc_coeffs, mhc_layer, sinkhorn

# 和 src/lib/depth-mix.ts 里画图用的玩具 logits 相同
MHC_LOGITS = np.array([[3.0, 0.6, 0.1, 0.0], [0.3, 2.8, 0.4, 0.2], [0.0, 0.5, 3.2, 0.3], [0.4, 0.1, 0.2, 2.9]])


def rand(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


def test_sinkhorn_gives_a_doubly_stochastic_matrix():
    H = sinkhorn(rand(4, 4, seed=1))
    assert (H > 0).all()
    np.testing.assert_allclose(H.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(H.sum(axis=0), 1.0, atol=1e-6)
    # 和图里的数一致：对角线约 0.83，接近单位矩阵
    np.testing.assert_allclose(np.diag(sinkhorn(MHC_LOGITS)), [0.835, 0.808, 0.844, 0.839], atol=5e-4)


def test_products_stay_doubly_stochastic_while_unconstrained_ones_blow_up():
    mats = [sinkhorn(rand(4, 4, seed=s)) for s in range(60)]
    P = np.linalg.multi_dot(mats)
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(P.sum(axis=0), 1.0, atol=1e-4)
    assert np.linalg.norm(P, 2) <= 1 + 1e-4
    # 行和只要每层大 5%，连乘 60 层就放大约 18.7 倍
    Q = np.linalg.multi_dot([1.05 * M for M in mats])
    np.testing.assert_allclose(Q.sum(axis=1), 1.05**60, rtol=1e-9)
    assert 1.05**60 == pytest.approx(18.68, abs=0.01)


def test_mixing_keeps_the_mean_of_the_streams():
    # 列和为 1：n 条流的平均值只受子层输出影响，就像一条普通的残差流
    n, d = 4, 8
    X = rand(n, d, seed=2)
    W = rand(d, d, seed=3) / np.sqrt(d)
    f = lambda x: np.tanh(x @ W)
    h_pre, h_post, H_res = mhc_coeffs(rand(n, seed=4), rand(n, seed=5), rand(n, n, seed=6))
    out = mhc_layer(X, f, h_pre, h_post, H_res)
    np.testing.assert_allclose(out.mean(axis=0), X.mean(axis=0) + h_post.mean() * f(h_pre @ X), atol=1e-6)
    assert ((h_pre > 0) & (h_pre < 1)).all() and ((h_post > 0) & (h_post < 2)).all()


def test_one_stream_is_a_plain_residual():
    x = rand(1, 8, seed=7)
    W = rand(8, 8, seed=8)
    f = lambda v: np.maximum(v @ W, 0.0)
    H_res = sinkhorn(np.array([[0.3]]))
    assert H_res[0, 0] == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_allclose(mhc_layer(x, f, np.ones(1), np.ones(1), H_res), x + f(x[0]), atol=1e-12)
    # 零 logits 时 H_post = 2σ(0) = 1：写回系数从 1 起步（H_pre = σ(0) = 0.5）
    np.testing.assert_allclose(mhc_coeffs(np.zeros(4), np.zeros(4), np.zeros((4, 4)))[1], 1.0)


def test_attn_res_matches_a_torch_reference():
    V, w = rand(5, 16, seed=9), rand(16, seed=10)
    h, alpha = attn_res(V, w)
    tV, tw = torch.from_numpy(V), torch.from_numpy(w)
    K = tV / torch.sqrt((tV**2).mean(dim=-1, keepdim=True) + 1e-6)
    a = torch.softmax(K @ tw, dim=0)
    np.testing.assert_allclose(alpha, a.numpy(), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(h, (a @ tV).numpy(), rtol=1e-12, atol=1e-13)
    assert alpha.sum() == pytest.approx(1.0, abs=1e-12)


def test_attn_res_weights_ignore_how_large_an_output_is():
    # key 先过 RMSNorm：某一层的输出放大 10 倍，权重不变（输入里它那一项照样放大）
    V, w = rand(5, 16, seed=11), rand(16, seed=12)
    big = V.copy()
    big[2] *= 10.0
    np.testing.assert_allclose(attn_res(big, w)[1], attn_res(V, w)[1], rtol=1e-5)


def test_zero_query_averages_all_sources():
    V = rand(6, 16, seed=13)
    h, alpha = attn_res(V, np.zeros(16))
    np.testing.assert_allclose(alpha, np.full(6, 1 / 6), atol=1e-15)
    np.testing.assert_allclose(h, V.mean(axis=0), atol=1e-14)
