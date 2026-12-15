import pytest
import torch
import torch.nn.functional as F

from attention_variants import gqa_attention


def make(B=2, H=8, G=2, T=5, D=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, T, D, generator=g)
    k = torch.randn(B, G, T, D, generator=g)
    v = torch.randn(B, G, T, D, generator=g)
    return q, k, v


@pytest.mark.parametrize("H,G", [(8, 8), (8, 2), (8, 1), (6, 3)])
@pytest.mark.parametrize("causal", [True, False])
def test_matches_pytorch_sdpa_with_gqa(H, G, causal):
    q, k, v = make(H=H, G=G)
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
    torch.testing.assert_close(gqa_attention(q, k, v, causal=causal), expected)


def test_each_query_head_reads_its_own_group():
    H, G = 8, 2
    q, k, v = make(H=H, G=G)
    out = gqa_attention(q, k, v)
    for h in range(H):
        g = h // (H // G)  # 相邻的 H/G 个 head 一组
        ref = F.scaled_dot_product_attention(q[:, h : h + 1], k[:, g : g + 1], v[:, g : g + 1], is_causal=True)
        torch.testing.assert_close(out[:, h : h + 1], ref)


def test_repeat_would_pair_heads_with_the_wrong_group():
    H, G = 8, 2
    q, k, v = make(H=H, G=G)
    wrong_k = k.repeat(1, H // G, 1, 1)
    wrong_v = v.repeat(1, H // G, 1, 1)
    wrong = F.scaled_dot_product_attention(q, wrong_k, wrong_v, is_causal=True)
    assert not torch.allclose(gqa_attention(q, k, v), wrong)


def test_causal_mask_blocks_future_tokens():
    q, k, v = make(T=4)
    out = gqa_attention(q, k, v)
    v2 = v.clone()
    v2[:, :, -1] += 100.0  # 只改最后一个 token 的 V
    out2 = gqa_attention(q, k, v2)
    torch.testing.assert_close(out[:, :, :-1], out2[:, :, :-1])
