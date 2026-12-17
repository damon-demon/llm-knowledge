import numpy as np
import pytest

from attention_basics import causal_mask, sdpa
from flash_attention import flash_attention_forward, kv_block_count, merge_partials

# flash-attention 页图里的分数表（src/lib/flash-attention.ts 的 FA_S）：q 取这张表、k 取 √8 乘单位阵，q kᵀ / √8 就是这张表
FA_S = np.array([
    [0.5, 1.0, 0.0, 1.5, 0.5, 2.0, 1.0, 0.0],
    [1.5, 0.0, 1.0, 0.5, 0.0, 1.0, 2.5, 0.5],
    [0.0, 0.5, 2.0, 1.0, 1.5, 0.0, 0.5, 1.0],
    [1.0, 2.0, 0.5, 0.0, 1.0, 0.5, 0.0, 2.0],
    [2.0, 0.5, 1.0, 1.5, 0.0, 1.0, 0.5, 1.5],
    [0.5, 1.5, 0.0, 1.0, 2.0, 0.5, 1.0, 0.0],
    [1.0, 0.5, 0.5, 0.0, 2.5, 1.0, 1.5, 0.5],
    [0.0, 1.0, 2.0, 0.5, 1.0, 0.5, 3.0, 1.5],
])


def make(T, S, d=4, dv=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((T, d)), rng.standard_normal((S, d)), rng.standard_normal((S, dv))


def full_lse(q, k, mask=None):
    s = q @ k.T / np.sqrt(q.shape[1])
    if mask is not None:
        s = np.where(mask, s, -np.inf)
    m = s.max(axis=1)
    return m + np.log(np.exp(s - m[:, None]).sum(axis=1))


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("T, S, block_q, block_k", [(8, 8, 2, 2), (7, 7, 3, 2), (6, 6, 4, 1), (5, 9, 2, 4), (8, 8, 8, 8)])
def test_equals_sdpa_and_the_logsumexp_of_the_whole_row(T, S, block_q, block_k, causal):
    # 块长不整除长度、Q 块里有的行整块被遮住（block_k = 1）、query 比 key 少（chunked prefill，右下角对齐）、一块装下全部
    q, k, v = make(T, S)
    mask = causal_mask(T, S) if causal else None
    out, lse = flash_attention_forward(q, k, v, block_q, block_k, causal)
    assert out.shape == (T, 3)
    np.testing.assert_allclose(out, sdpa(q, k, v, mask), atol=1e-12)
    np.testing.assert_allclose(lse, full_lse(q, k, mask), atol=1e-12)


def test_causal_computes_10_of_16_block_pairs_like_the_figure():
    assert [kv_block_count(i, 8, 8, 2, 2, True) for i in range(4)] == [1, 2, 3, 4]
    assert [kv_block_count(i, 8, 8, 2, 2, False) for i in range(4)] == [4, 4, 4, 4]
    # 7 个 token、Q 块长 3、K/V 块长 2：2 + 3 + 4 = 9 对，和 src/lib/flash-attention.ts 的 pairCount 一样
    assert [kv_block_count(i, 7, 7, 3, 2, True) for i in range(3)] == [2, 3, 4]
    # 5 个 query 排在 9 个 key 的最后：第 0 个 query 已经看得见前 5 个 key
    assert [kv_block_count(i, 5, 9, 2, 4, True) for i in range(3)] == [2, 2, 3]


def test_causal_never_reads_the_skipped_blocks():
    # Q 块 0、1、2（前 6 行）用不到 K、V 块 3（第 6、7 个 key）：把它们放成 nan，这几行要是读了被跳过的块就会变成 nan
    q, k, v = make(8, 8)
    k_nan, v_nan = k.copy(), v.copy()
    k_nan[6:], v_nan[6:] = np.nan, np.nan
    out, lse = flash_attention_forward(q, k_nan, v_nan, 2, 2, causal=True)
    np.testing.assert_allclose(out[:6], sdpa(q, k, v, causal_mask(8))[:6], atol=1e-12)
    np.testing.assert_allclose(lse[:6], full_lse(q, k, causal_mask(8))[:6], atol=1e-12)


def test_the_figure_rows_and_its_split_kv():
    q, k = FA_S, np.sqrt(8) * np.eye(8)
    v = np.random.default_rng(1).standard_normal((8, 3))
    out, lse = flash_attention_forward(q, k, v, 2, 2)
    assert np.round(lse[6:], 4).tolist() == [3.3339, 3.7303]
    # decode：第 7 行当新 token，K、V 切成 4 段，每段 2 个 key
    parts = [flash_attention_forward(q[7:], k[2 * s:2 * s + 2], v[2 * s:2 * s + 2], 1, 2) for s in range(4)]
    assert np.round([lse_s[0] for _, lse_s in parts], 4).tolist() == [1.3133, 2.2014, 1.4741, 3.2014]
    merged, merged_lse = merge_partials([o for o, _ in parts], [lse_s for _, lse_s in parts])
    assert round(float(merged_lse[0]), 4) == 3.7303
    np.testing.assert_allclose(merged, out[7:], atol=1e-12)


@pytest.mark.parametrize("cuts", [[0, 3, 8, 13], [0, 13], [0, 1, 2, 13]])
def test_split_kv_merge_equals_the_whole_attention(cuts):
    # 段长不一样：合并要按每段的 logsumexp 加权，不能按段数或段长平均
    q, k, v = make(2, 13)
    parts = [flash_attention_forward(q, k[a:b], v[a:b], 2, 4) for a, b in zip(cuts, cuts[1:])]
    out, lse = merge_partials([o for o, _ in parts], [lse_s for _, lse_s in parts])
    np.testing.assert_allclose(out, sdpa(q, k, v), atol=1e-12)
    np.testing.assert_allclose(lse, full_lse(q, k), atol=1e-12)


def test_a_large_constant_offset_does_not_overflow():
    # q、k 各添一维常数 a：每个分数都加上 a² / √5 = 1000，exp(1000) 会溢出成 inf
    q, k, v = make(6, 6)
    a = np.sqrt(1000 * np.sqrt(5))
    q2, k2 = np.hstack([q, np.full((6, 1), a)]), np.hstack([k, np.full((6, 1), a)])
    out, lse = flash_attention_forward(q2, k2, v, 2, 2)
    np.testing.assert_allclose(out, sdpa(q2, k2, v), atol=1e-9)
    np.testing.assert_allclose(lse - 1000, full_lse(q2, k2) - 1000, atol=1e-9)
    parts = [flash_attention_forward(q2, k2[a_:a_ + 3], v[a_:a_ + 3], 2, 2) for a_ in (0, 3)]
    merged, merged_lse = merge_partials([o for o, _ in parts], [lse_s for _, lse_s in parts])
    np.testing.assert_allclose(merged, out, atol=1e-9)
    assert np.all(np.isfinite(merged_lse)) and np.all(merged_lse > 999)
