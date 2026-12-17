import pytest

from prefix_caching import RadixCache, usable_prefix

SYS = ["S1", "S2", "S3", "S4"]
A = SYS + ["a1", "a2"]
B = SYS + ["b1", "b2", "b3"]
C = SYS + ["a1", "a2", "c1", "c2"]
D = SYS + ["d1", "d2", "d3"]
E = SYS + ["a1", "a2", "e1"]


def tree(cache):
    return [(" ".join(x.tokens), x.ref, x.last) for x in cache.nodes()]


def test_split_in_the_middle_of_an_edge():
    c = RadixCache(12)
    assert c.request(list("xyzw")) == 0
    c.release(list("xyzw"))
    assert c.request(list("xyq")) == 2
    assert [(" ".join(x.tokens), x.ref) for x in c.nodes()] == [("x y", 1), ("z w", 0), ("q", 1)]
    assert c.size == 5
    assert c.match(list("xyzwu"))[0] == 4
    assert c.match(list("xq"))[0] == 1


def test_split_keeps_the_count_of_a_running_request():
    c = RadixCache(12)
    c.request(list("xyzw"))
    c.request(list("xyq"))
    assert [x.ref for x in c.nodes()] == [2, 1, 1]
    c.release(list("xyzw"))
    c.release(list("xyq"))
    assert [x.ref for x in c.nodes()] == [0, 0, 0]


def test_evicts_the_least_recently_used_unlocked_leaf():
    c = RadixCache(4)
    c.request(list("ab"))
    c.request(list("cd"))
    c.release(list("ab"))
    c.release(list("cd"))
    c.request(list("cd"))
    c.release(list("cd"))
    c.request(list("ef"))
    assert [" ".join(x.tokens) for x in c.nodes()] == ["c d", "e f"]
    with pytest.raises(MemoryError):
        c.request(list("ghi"))
    # 按最后一次使用算，不按创建先后：ab 先建但刚又用过，删的是 cd
    d = RadixCache(4)
    d.request(list("ab"))
    d.request(list("cd"))
    d.release(list("ab"))
    d.release(list("cd"))
    d.request(list("ab"))
    d.release(list("ab"))
    d.request(list("ef"))
    assert [" ".join(x.tokens) for x in d.nodes()] == ["a b", "e f"]


def test_usable_prefix_on_a_hybrid_model():
    assert [usable_prefix(h, 4) for h in [0, 3, 4, 6, 7, 8, 9]] == [0, 0, 4, 4, 4, 8, 8]
    assert [usable_prefix(6, 2), usable_prefix(7, 3)] == [6, 6]


def test_the_requests_on_the_page():
    c = RadixCache(12)
    hits, sizes = [], []
    for name, toks in [("A", A), ("B", B), ("C", C), ("D", D)]:
        hits.append(c.request(toks))
        sizes.append(c.size)
        if name == "B":
            assert tree(c) == [("S1 S2 S3 S4", 1, 2), ("a1 a2", 0, 1), ("b1 b2 b3", 1, 2)]
        if name == "C":
            assert tree(c) == [("S1 S2 S3 S4", 2, 3), ("a1 a2", 1, 3), ("b1 b2 b3", 1, 2), ("c1 c2", 1, 3)]
        if name in ("A", "C"):
            c.release(toks)
    assert hits == [0, 4, 6, 4]
    assert sizes == [6, 9, 11, 12]
    # D 删掉的是 c1 c2（t3）；b1 b2 b3 更旧（t2），但 B 还在跑
    assert tree(c) == [("S1 S2 S3 S4", 2, 4), ("a1 a2", 0, 3), ("b1 b2 b3", 1, 2), ("d1 d2 d3", 1, 4)]
    hit, path = c.match(E)
    assert hit == 6 and len(path) == 2
    assert usable_prefix(hit, 4) == 4
    assert len(E) - usable_prefix(hit, 4) == 3
