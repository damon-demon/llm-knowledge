import numpy as np
import pytest

from attention_basics import sdpa
from paged_attention import BlockAllocator, paged_attention

D = 3


def kv(n, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, D)), rng.standard_normal((n, D))


@pytest.mark.parametrize("L", range(1, 10))
def test_a_prompt_of_L_tokens_takes_ceil_L_over_B_blocks(L):
    a = BlockAllocator(8, 4, D)
    a.allocate("s", *kv(L, 0))
    assert len(a.tables["s"]) == -(-L // 4)
    assert len(a.free_blocks) == 8 - -(-L // 4)
    # 再生成到 9 个 token：块数一直是 ⌈长度 / B⌉
    for t in range(L, 9):
        a.append_token("s", *[x[0] for x in kv(1, t)])
        assert len(a.tables["s"]) == -(-(t + 1) // 4)


def test_fork_shares_every_block_and_only_bumps_the_refcounts():
    a = BlockAllocator(8, 4, D)
    a.allocate("B", *kv(6, 0))
    pool = a.k_pool.copy()
    a.fork("B", "C")
    assert a.tables["C"] == a.tables["B"] == [0, 1]
    assert a.tables["C"] is not a.tables["B"]
    assert a.ref[:2] == [2, 2] and a.lens["C"] == 6
    assert len(a.free_blocks) == 6
    np.testing.assert_array_equal(a.k_pool, pool)


def test_a_write_copies_only_the_last_partial_block_and_the_second_writer_writes_in_place():
    a = BlockAllocator(8, 4, D)
    k, v = kv(6, 0)
    a.allocate("B", k, v)
    a.fork("B", "C")
    kb, vb = kv(1, 1)
    a.append_token("B", kb[0], vb[0])
    # B 的最后一块是复制出来的块 2：前两个槽是提示的位置 4、5，第 3 个槽是新 token
    assert a.tables["B"] == [0, 2] and a.tables["C"] == [0, 1]
    assert a.ref[:3] == [2, 1, 1]
    np.testing.assert_array_equal(a.k_pool[2, :2], k[4:6])
    np.testing.assert_array_equal(a.k_pool[2, 2], kb[0])
    # C 那一份没被改：块 1 的第 3 个槽还是空的
    np.testing.assert_array_equal(a.k_pool[1, :2], k[4:6])
    np.testing.assert_array_equal(a.k_pool[1, 2], np.zeros(D))
    kc, vc = kv(1, 2)
    a.append_token("C", kc[0], vc[0])
    assert a.tables["C"] == [0, 1] and len(a.free_blocks) == 5
    np.testing.assert_array_equal(a.k_pool[1, 2], kc[0])


def test_with_three_sharers_the_second_writer_copies_too_and_only_the_last_one_writes_in_place():
    a = BlockAllocator(8, 4, D)
    a.allocate("B", *kv(6, 0))
    a.fork("B", "C")
    a.fork("B", "E")
    assert a.ref[:2] == [3, 3]
    for s in "BC":
        a.append_token(s, *[x[0] for x in kv(1, ord(s))])
    assert a.tables == {"B": [0, 2], "C": [0, 3], "E": [0, 1]}
    assert a.ref[:4] == [3, 1, 1, 1]
    a.append_token("E", *[x[0] for x in kv(1, 5)])
    assert a.tables["E"] == [0, 1] and len(a.free_blocks) == 4


def test_a_full_last_block_is_never_copied():
    a = BlockAllocator(8, 4, D)
    a.allocate("B", *kv(8, 0))
    a.fork("B", "C")
    a.append_token("B", *[x[0] for x in kv(1, 1)])
    a.append_token("C", *[x[0] for x in kv(1, 2)])
    # 两个序列各分一个新块，前两块一直共用
    assert a.tables["B"] == [0, 1, 2] and a.tables["C"] == [0, 1, 3]
    assert a.ref[:4] == [2, 2, 1, 1]


def test_freeing_returns_a_block_only_when_its_refcount_reaches_zero():
    a = BlockAllocator(8, 4, D)
    a.allocate("B", *kv(6, 0))
    a.fork("B", "C")
    a.append_token("B", *[x[0] for x in kv(1, 1)])
    a.free("C")
    assert a.ref[:3] == [1, 0, 1]
    assert sorted(a.free_blocks) == [1, 3, 4, 5, 6, 7]
    a.free("B")
    assert a.ref == [0] * 8 and sorted(a.free_blocks) == list(range(8))
    assert a.tables == {} and a.lens == {}


def test_running_out_of_blocks_raises():
    a = BlockAllocator(2, 4, D)
    a.allocate("s", *kv(8, 0))
    with pytest.raises(MemoryError):
        a.append_token("s", *[x[0] for x in kv(1, 1)])


def test_paged_attention_equals_attention_over_the_contiguous_cache():
    # 两个请求交错地 prefill、fork、decode，另一个序列 X 中途结束，空出来的块后来又分出去，块表里的块号不按顺序；
    # 每个序列另外按顺序记一份连续的 K、V
    a = BlockAllocator(10, 4, D)
    a.allocate("X", *kv(8, 9))
    seqs = {"A": kv(5, 0), "B": kv(6, 1)}
    for s, (k, v) in seqs.items():
        a.allocate(s, k, v)
    a.fork("B", "C")
    seqs["C"] = tuple(x.copy() for x in seqs["B"])
    for step in range(7):
        for s in "ABC":
            k_t, v_t = kv(1, 100 + 10 * step + ord(s))
            a.append_token(s, k_t[0], v_t[0])
            seqs[s] = (np.vstack([seqs[s][0], k_t]), np.vstack([seqs[s][1], v_t]))
        if step == 0:
            a.free("X")
    assert a.tables == {"A": [2, 3, 9], "B": [4, 6, 7, 0], "C": [4, 5, 8, 1]}
    q = np.random.default_rng(7).standard_normal((1, D))
    for s, (k, v) in seqs.items():
        out = paged_attention(q, a.k_pool, a.v_pool, a.tables[s], a.lens[s])
        np.testing.assert_allclose(out, sdpa(q, k, v), atol=1e-12)


def figure_events(share):
    # paged-attention 页的图：A 提示 4 个 token、B 提示 6 个；C 从 B fork（share）或自己 prefill 一份；A、B、C 各生成 1 个，A 再生成 2 个
    a = BlockAllocator(8, 4, D)
    a.allocate("A", *kv(4, 0))
    a.allocate("B", *kv(6, 1))
    if share:
        a.fork("B", "C")
    else:
        a.allocate("C", *kv(6, 1))
    for s in "ABCAA":
        a.append_token(s, *[x[0] for x in kv(1, 2)])
    return a


def test_the_figure_block_tables():
    a = figure_events(False)
    assert a.tables == {"A": [0, 5], "B": [1, 2], "C": [3, 4]}
    a = figure_events(True)
    assert a.tables == {"A": [0, 3], "B": [1, 4], "C": [1, 2]}
    assert a.ref == [1, 2, 1, 1, 1, 0, 0, 0]
    assert a.lens == {"A": 7, "B": 7, "C": 7}
