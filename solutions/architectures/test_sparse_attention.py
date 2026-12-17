import numpy as np
import pytest
import torch

from attention_basics import causal_mask, sdpa
from sparse_attention import block_topk_mask, causal, sparse_attention, token_topk_mask

# 和 src/lib/sparse-attention.ts 同一组玩具打分：每个 key 自己的打分，加上「越近越相关」
IMP = [0.7, 0.12, 0.08, 0.05, 0.4, 0.33, 0.45, 0.3, 0.04, 0.9, 0.06, 0.1, 0.2, 0.11, 0.25, 0.09]


def toy_scores():
    T = len(IMP)
    rec = torch.zeros(T, T, dtype=torch.float64)
    rec.diagonal().fill_(0.55)  # 自己
    rec.diagonal(-1).fill_(0.32)  # 前一个 token
    rel = torch.tensor(IMP, dtype=torch.float64)[None, :] + rec
    return rel, rel.reshape(T, T // 4, 4).mean(dim=2)  # token 的打分和每一块的打分（块内 4 个 key 的平均）


def make(T=12, d=4, dv=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(T, d, generator=g, dtype=torch.float64)
    k = torch.randn(T, d, generator=g, dtype=torch.float64)
    v = torch.randn(T, dv, generator=g, dtype=torch.float64)
    return q, k, v


def rand_scores(T, n, seed=1):
    return torch.randn(T, n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


@pytest.mark.parametrize("k", [3, 4, 9])
def test_k_at_least_the_number_of_blocks_is_full_causal_attention(k):
    q, kk, v = make(T=12)
    mask = block_topk_mask(rand_scores(12, 3), 4, k)
    assert torch.equal(mask, causal(12))
    full = sdpa(q.numpy(), kk.numpy(), v.numpy(), causal_mask(12))
    np.testing.assert_allclose(sparse_attention(q, kk, v, mask).numpy(), full, rtol=1e-12)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_block_mask_never_sees_the_future(k):
    # 未来的块打分最高也不选
    s = rand_scores(12, 3)
    s[:, 2] += 100.0
    mask = block_topk_mask(s, 4, k)
    assert not (mask & ~causal(12)).any()
    assert not mask[:8, 8:].any()
    # 未来的块也不能占掉名额：第 1 块的 query 前面只有第 0 块，k ≥ 2 时一定选上它
    assert mask[4:8, :4].all() == (k >= 2)


def test_the_current_block_is_always_chosen_and_counts_toward_k():
    s = rand_scores(16, 4)
    s[torch.arange(16), torch.arange(16) // 4] = -100.0  # 当前块的打分最低
    mask = block_topk_mask(s, 4, 2)
    for i in range(16):
        start = i // 4 * 4
        assert mask[i, start:i + 1].all()
        chosen = {j // 4 for j in range(16) if mask[i, j]}
        assert len(chosen) == min(2, i // 4 + 1)


def test_token_mask_keeps_exactly_k_per_query_or_all_of_them():
    mask = token_topk_mask(rand_scores(10, 10, seed=2), 4)
    assert mask.sum(dim=1).tolist() == [min(4, i + 1) for i in range(10)]
    assert not (mask & ~causal(10)).any()
    assert torch.equal(token_topk_mask(rand_scores(10, 10, seed=2), 10), causal(10))


def test_unread_keys_do_not_change_the_output():
    q, k, v = make(T=12)
    mask = token_topk_mask(rand_scores(12, 12, seed=3), 3)
    out = sparse_attention(q, k, v, mask)
    k2, v2 = k.clone(), v.clone()
    k2[~mask[11]] += 5.0
    v2[~mask[11]] -= 7.0
    torch.testing.assert_close(sparse_attention(q, k2, v2, mask)[11], out[11])
    assert not torch.isnan(out).any()


def test_changing_future_tokens_does_not_change_past_outputs():
    q, k, v = make(T=12)
    mask = block_topk_mask(rand_scores(12, 3), 4, 2)
    before = sparse_attention(q, k, v, mask)
    k2, v2 = k.clone(), v.clone()
    k2[7:] *= 3.0
    v2[7:] += 1.0
    after = sparse_attention(q, k2, v2, mask)
    torch.testing.assert_close(after[:7], before[:7])


def test_the_toy_of_the_figure():
    rel, blocks = toy_scores()
    moba = block_topk_mask(blocks, 4, 2)
    assert int(moba.sum()) == 88
    assert {j // 4 for j in range(16) if moba[15, j]} == {1, 3}
    assert not moba[15, 9]  # 打分最高的 key 9 所在的第 2 块被块内平均拉低，落选
    dsa = token_topk_mask(rel, 4)
    assert int(dsa.sum()) == 58
    assert torch.nonzero(dsa[15]).flatten().tolist() == [0, 9, 14, 15]
    assert torch.nonzero(dsa[12]).flatten().tolist() == [0, 6, 9, 12]
