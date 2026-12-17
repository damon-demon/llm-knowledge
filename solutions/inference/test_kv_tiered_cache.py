import pytest

from kv_tiered_cache import TieredCache, crossover, kv_bytes_per_token, load_time, recompute_time

# kv-tiered-cache 页的图：8B 的稠密模型（32 层、hidden 4096、head 维度 128、BF16），假设的 GPU 4 TB/s、600 TFLOPs/s
P, H, L, F, HBM = 8e9, 4096, 32, 600e12, 4e12
GQA, MHA = kv_bytes_per_token(32, 8, 128), kv_bytes_per_token(32, 32, 128)
HOST, RDMA, DISK = 32e9, 12.5e9, 4e9


def re(T, m=GQA):
    return recompute_time(T, P, H, L, m, F, HBM)


def test_kv_bytes_per_token():
    assert (GQA, MHA) == (131072, 524288)
    assert kv_bytes_per_token(32, 8, 128, bytes_per_value=1) == 65536


def test_load_is_bytes_over_bandwidth():
    assert load_time(16384, GQA, DISK) == pytest.approx(0.536870912)
    assert load_time(16384, GQA, HOST) == pytest.approx(0.067108864)


def test_recompute_takes_the_larger_of_memory_and_compute_on_both_sides():
    # 16 个 token：线性层受读权重限制（4 毫秒），attention 受写 KV 限制，MHA 的 KV 多 4 倍
    assert re(16) == pytest.approx(16e9 / HBM + 16 * GQA / HBM, rel=1e-12)
    assert re(16, MHA) - re(16) == pytest.approx(16 * (MHA - GQA) / HBM, rel=1e-9)
    # 16K 个 token：两部分都受算力限制，MHA 和 GQA 一样
    assert re(16384) == pytest.approx(2 * P * 16384 / F + 4 * H * L * 16384 * 16385 / 2 / F, rel=1e-12)
    assert re(16384) == pytest.approx(0.554195, rel=1e-6)
    assert re(16384, MHA) == re(16384)
    # 权重换成 1 字节：小前缀读权重的时间减半
    assert recompute_time(16, P, H, L, GQA, F, HBM, bytes_per_value=1) == pytest.approx(8e9 / HBM + 16 * GQA / HBM, rel=1e-12)



def test_recompute_over_load_grows_with_the_prefix_length():
    # 线性层两边都和长度成正比，只有 attention 的平方项让比值变大：前缀越长越该读回
    for m in (GQA, MHA):
        for b in (HOST, RDMA, DISK):
            r = [re(T, m) / load_time(T, m, b) for T in (1024, 4096, 16384, 65536, 131072)]
            assert all(x < y for x, y in zip(r, r[1:]))


def test_crossover():
    cross = {(m, b): crossover(m, b, P, H, L, F) for m in (GQA, MHA) for b in (HOST, RDMA, DISK)}
    assert [None if x is None else round(x, 1) for x in cross.values()] == [None, None, 13963.8, None, 34963.8, 238963.8]
    for m, b in [(GQA, DISK), (MHA, RDMA)]:
        x = cross[(m, b)]
        assert load_time(x, m, b) == pytest.approx(re(x, m), rel=1e-9)
        assert load_time(0.9 * x, m, b) > re(0.9 * x, m)
        assert load_time(1.1 * x, m, b) < re(1.1 * x, m)
    # 没有交点的一格：多长都是读回快
    assert all(load_time(T, GQA, HOST) < re(T) for T in (1024, 16384, 131072))


def test_full_tiers_push_the_least_recently_used_down_and_the_last_tier_drops():
    c = TieredCache([4, 4, 4])
    for k in "abcdef":
        c.put(k, 2)
    assert [list(t) for t in c.tiers] == [["e", "f"], ["c", "d"], ["a", "b"]]
    c.put("g", 2)
    assert [list(t) for t in c.tiers] == [["f", "g"], ["d", "e"], ["b", "c"]]
    assert c.get("a") is None


def test_a_hit_returns_its_tier_and_moves_back_to_the_first():
    c = TieredCache([4, 4, 4])
    for k in "abcdef":
        c.put(k, 2)
    assert c.get("b") == 2
    # b 回到第 0 层，挤下 e；第 1 层满了，挤下 c；第 2 层只剩 a，接住 c
    assert [list(t) for t in c.tiers] == [["f", "b"], ["d", "e"], ["a", "c"]]
    assert c.get("f") == 0
    assert [list(t) for t in c.tiers] == [["b", "f"], ["d", "e"], ["a", "c"]]


def test_sizes_count_tokens_not_entries():
    c = TieredCache([4, 8])
    c.put("long", 3)
    c.put("short", 1)
    c.put("x", 2)
    assert [list(t) for t in c.tiers] == [["short", "x"], ["long"]]


def test_putting_a_key_again_makes_it_the_most_recent():
    c = TieredCache([4, 4])
    c.put("a", 2)
    c.put("b", 2)
    c.put("a", 2)
    c.put("c", 2)
    assert [list(t) for t in c.tiers] == [["a", "c"], ["b"]]
    d = TieredCache([4, 4])
    for k in "abc":
        d.put(k, 2)
    d.put("a", 2)
    assert [list(t) for t in d.tiers] == [["c", "a"], ["b"]]
