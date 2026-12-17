import random

import pytest

from moe_inference import (a2a_bytes_per_token, active_experts, gpu_loads, imbalance, intensity, replicate_hot_experts,
                           run, select_probs, skew_ranks, tokens_per_expert)


def test_uniform_routing_gives_every_expert_bk_over_e_tokens():
    assert select_probs(256, 8) == [1 / 32] * 256
    assert tokens_per_expert(select_probs(256, 8), 64) == [2.0] * 256
    assert tokens_per_expert(select_probs(64, 4), 512) == [32.0] * 64
    assert tokens_per_expert(select_probs(8, 1), 1) == [0.125] * 8


def test_skewed_routing_adds_up_to_k_caps_at_one_and_follows_the_ranks():
    assert skew_ranks(8) == [2, 1, 6, 3, 4, 7, 0, 5]
    assert skew_ranks(16) == [2, 12, 8, 7, 1, 4, 9, 0, 15, 10, 11, 13, 6, 3, 14, 5]
    for E in (8, 16, 32, 64, 128, 256):
        assert sorted(skew_ranks(E)) == list(range(E))
        for k in (1, 2, 8):
            q = select_probs(E, k, skew=True)
            assert sum(q) == pytest.approx(k, abs=1e-9)
            assert max(q) <= 1
            by_rank = [q[e] for e in sorted(range(E), key=lambda e: skew_ranks(E)[e])]
            assert all(a >= b for a, b in zip(by_rank, by_rank[1:]))
    assert select_probs(8, 8, skew=True) == [1.0] * 8
    # E = 256、k = 8：名次 0 的 8 / H_256 > 1 截到 1，剩下的 7 按 1 / (名次 + 1) 分给其余 255 个
    q, rank = select_probs(256, 8, skew=True), skew_ranks(256)
    assert q[rank.index(0)] == 1 and q.count(1.0) == 1
    assert q[rank.index(1)] == pytest.approx(0.683014, abs=1e-6)
    assert q[rank.index(2)] == pytest.approx(0.455343, abs=1e-6)


def test_active_experts_and_intensity():
    q = select_probs(256, 8)
    assert active_experts(q, 1) == pytest.approx(8)
    assert active_experts(select_probs(256, 8, skew=True), 1) == pytest.approx(8)
    assert active_experts(q, 64) == pytest.approx(256 * (1 - (31 / 32) ** 64))
    assert active_experts(select_probs(256, 8, skew=True), 4096) == pytest.approx(256, abs=1e-6)
    # 被选中的 expert 平均分到的 token：batch 1 时每个被选中的只有 1 个 token
    assert intensity(1, 8, active_experts(q, 1)) == pytest.approx(1)
    assert intensity(64, 8, active_experts(q, 64)) == pytest.approx(2.30172, abs=1e-5)
    assert intensity(4096, 8, 8) == 4096


def test_expert_parallelism_places_contiguous_runs_and_uses_at_most_e_gpus():
    assert gpu_loads([1, 2, 3, 4, 5, 6, 7, 8], 4) == [3, 7, 11, 15]
    assert gpu_loads([1, 2, 3, 4], 1) == [10]
    assert gpu_loads([1, 2, 3, 4], 8) == [1, 2, 3, 4]
    assert imbalance([3, 7, 11, 15], 9, 4) == 15 / 9
    assert imbalance([64] * 8, 64, 8) == 1


def test_all_to_all_bytes():
    assert a2a_bytes_per_token(8, 1) == 0
    assert a2a_bytes_per_token(8, 8) == 200704
    assert a2a_bytes_per_token(8, 64) == 2 * 8 * 7168 * 2 * 63 / 64
    assert a2a_bytes_per_token(4, 8) == a2a_bytes_per_token(8, 8) / 2
    assert a2a_bytes_per_token(8, 8, hidden=4096, nbytes=1) == 2 * 8 * 4096 * 7 / 8


def test_the_readouts_of_the_figure():
    r = run(256, 8, 64, 8)
    assert (r['gpus'], r['max_tokens'], r['loads'], r['imbalance']) == (8, 2, [64.0] * 8, 1)
    assert r['active'] == pytest.approx(222.4425, abs=1e-4)
    assert (r['a2a_token'] / 1024, r['a2a_step'] / 2 ** 20) == (196, 12.25)
    s = run(256, 8, 64, 8, skew=True)
    assert s['max_tokens'] == 64
    assert s['active'] == pytest.approx(145.1478, abs=1e-4)
    assert s['intensity'] == pytest.approx(3.52744, abs=1e-5)
    assert s['imbalance'] == pytest.approx(1.623622, abs=1e-6)
    wide = run(256, 8, 4096, 64, skew=True)
    assert wide['imbalance'] == pytest.approx(8.16582, abs=1e-5)
    assert wide['intensity'] == pytest.approx(128, abs=1e-6)
    few = run(8, 8, 4096, 64)
    assert (few['gpus'], few['intensity'], few['a2a_token'] / 1024) == (8, 4096, 196)
    one = run(256, 1, 1, 1)
    assert (one['max_tokens'], one['intensity'], one['a2a_token']) == (1 / 256, 1, 0)


def check_placement(loads, gpu, share, slots):
    assert sum(gpu) == pytest.approx(sum(loads))
    for g, s in enumerate(share):
        assert len(s) <= slots
        assert sum(s.values()) == pytest.approx(gpu[g])
    for e, x in enumerate(loads):
        assert sum(s.get(e, 0) for s in share) == pytest.approx(x)
    assert min(v for s in share for v in s.values()) >= 0


def test_replication_by_hand():
    loads = [8, 1, 1, 1, 1, 1, 1, 2]
    assert gpu_loads(loads, 4) == [9, 2, 2, 3]
    gpu, share = replicate_hot_experts(loads, 4, 3)
    # expert 0 先分给卡 1（3.5）、卡 2（1.75）、卡 3（1.25）；卡 1 再把 expert 2 的 0.25 分给卡 0；之后没有空槽能用
    assert gpu == [4, 4, 3.75, 4.25]
    assert [sorted(s) for s in share] == [[0, 1, 2], [0, 2, 3], [0, 4, 5], [0, 6, 7]]
    assert share[1][0] == 2.25 and share[0][2] == 0.25
    check_placement(loads, gpu, share, 3)
    # 挪的是最忙的卡上的份额，不是 expert 的总负载：第 2 步卡 0 上 expert 0 的份额 1 比 expert 2 的 0.5 大，先挪 expert 0
    gpu, share = replicate_hot_experts([1, 1, 2], 3, 3)
    assert gpu == [1.3125, 1.3125, 1.375]
    check_placement([1, 1, 2], gpu, share, 3)
    # 挪的量不超过这张卡上的份额，按总负载截时卡 2 上 expert 5 的份额会变成负的
    gpu, share = replicate_hot_experts([0, 2, 2, 8, 0, 1], 3, 4)
    assert gpu == [4.1875, 4.3125, 4.5]
    check_placement([0, 2, 2, 8, 0, 1], gpu, share, 4)


def test_the_min_max_split_never_raises_the_busiest_gpu_where_an_even_split_does():
    # 卡 0 放 expert A（10 个 token），卡 1 放 B（9.5）和一个空槽：A 的副本放到卡 1
    gpu, share = replicate_hot_experts([10, 9.5], 2, 2)
    assert gpu == [9.75, 9.75] and share[1] == {1: 9.5, 0: 0.25}
    even = [10 / 2, 9.5 + 10 / 2]  # 平均分给两个副本时卡 1 变成 14.5，比原来最忙的 10 还忙
    assert max(even) > 10 >= max(gpu)


def test_replication_conserves_tokens_respects_slots_and_never_raises_the_max():
    rng = random.Random(0)
    for _ in range(200):
        G = rng.choice([2, 4, 8])
        E = G * rng.choice([1, 2, 4])
        slots = E // G + rng.choice([0, 1, 2, 3])
        loads = [rng.choice([0, 1, 2, 3, 5, 8, 20, 64]) * rng.random() for _ in range(E)]
        gpu, share = replicate_hot_experts(loads, G, slots)
        check_placement(loads, gpu, share, slots)
        assert max(gpu) <= max(gpu_loads(loads, G)) + 1e-9
    # 没有空槽就不动
    assert replicate_hot_experts([5, 1, 1, 1], 2, 2)[0] == [6, 2]


def test_greedy_only_promises_no_worse():
    # 卡 1 上的 expert 0 在卡 0、卡 2 都有副本，副本之间不再挪 token；没有 token 的 expert 不占新的槽
    gpu, share = replicate_hot_experts([6, 0, 0, 0, 0, 0], 3, 3)
    assert gpu == [1.5, 3, 1.5]
    assert share == [{0: 1.5, 1: 0}, {2: 0, 3: 0, 0: 3}, {4: 0, 5: 0, 0: 1.5}]


def test_ties_pick_the_lowest_index():
    # 最忙的卡并列时先挪编号小的卡 0；卡 2、卡 3 一样闲时放到卡 2；四张卡一样忙以后不再挪
    gpu, share = replicate_hot_experts([4, 4, 0, 0], 4, 2)
    assert gpu == [2, 2, 2, 2] and share == [{0: 2}, {1: 2}, {2: 0, 0: 2}, {3: 0, 1: 2}]
    # 同一张卡上两个 expert 一样热时先挪编号小的；挪完的 expert 在原来的卡上留下一个 0 个 token 的位置
    gpu, share = replicate_hot_experts([3, 3, 0, 0], 2, 3)
    assert gpu == [3, 3] and share[0] == {0: 0, 1: 3} and share[1] == {2: 0, 3: 0, 0: 3}
