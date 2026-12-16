import torch

from parallel_thinking import fork_join_mask, fork_join_positions, masked_attention, segments


def test_segments_label_the_prefix_each_branch_and_the_join():
    assert segments(2, [3, 2], 2).tolist() == [-1, -1, 0, 0, 0, 1, 1, 2, 2]


def test_one_branch_is_the_ordinary_causal_mask():
    m = fork_join_mask(2, [3], 2)
    assert torch.equal(m, torch.ones(7, 7, dtype=torch.bool).tril())


def test_branches_see_the_prefix_and_themselves_but_not_each_other():
    m = fork_join_mask(2, [3, 2], 2)
    a, b, prefix = [2, 3, 4], [5, 6], [0, 1]
    for i in b:
        assert all(not m[i, j] for j in a)
        assert all(m[i, j] for j in prefix)
        assert all(m[i, j] for j in b if j <= i)
    for i in a:
        assert all(m[i, j] for j in prefix + [j for j in a if j <= i])


def test_the_join_sees_everything_before_it_and_nothing_sees_the_future():
    m = fork_join_mask(2, [3, 2], 2)
    assert all(m[7, j] for j in range(8)) and all(m[8, j] for j in range(9))
    assert not m[7, 8]
    assert not m.triu(diagonal=1).any()
    # 比普通因果 mask 多挡掉的只有分支 B 看分支 A 的 2 × 3 = 6 格
    assert int((torch.ones(9, 9, dtype=torch.bool).tril() & ~m).sum()) == 6


def test_positions_restart_each_branch_and_continue_the_join_from_the_longest():
    assert fork_join_positions(2, [3, 2], 2).tolist() == [0, 1, 2, 3, 4, 2, 3, 5, 6]
    assert fork_join_positions(1, [2, 4], 1).tolist() == [0, 1, 2, 1, 2, 3, 4, 5]


def test_branch_a_cannot_read_branch_b_but_the_join_can():
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 9, 4).unbind(0)
    m = fork_join_mask(2, [3, 2], 2)
    out = masked_attention(q, k, v, m)
    k2, v2 = k.clone(), v.clone()
    k2[5:7] += 5.0  # 只改分支 B 的 key 和 value
    v2[5:7] -= 3.0
    out2 = masked_attention(q, k2, v2, m)
    assert torch.allclose(out[:5], out2[:5])  # 前缀和分支 A 不受影响
    assert not torch.allclose(out[7:], out2[7:])  # 汇总受影响
    # 分支 B 也读不到分支 A：只改分支 A，分支 B 的输出不变
    k3 = k.clone()
    k3[2:5] += 5.0
    assert torch.allclose(masked_attention(q, k3, v, m)[5:7], out[5:7])


def test_masked_attention_with_the_causal_mask_matches_sdpa():
    torch.manual_seed(1)
    q, k, v = torch.randn(3, 7, 4).unbind(0)
    m = fork_join_mask(2, [3], 2)
    ref = torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
    assert torch.allclose(masked_attention(q, k, v, m), ref, atol=1e-6)
