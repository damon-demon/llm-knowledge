from math import comb

import pytest

from env_scaling import (
    Lcg,
    apply,
    build,
    dedup,
    keep,
    learnability,
    make_task,
    pass_count,
    prompt,
    reference,
    toy_solve,
    verify,
)


def test_a_seed_and_a_difficulty_give_one_task_and_a_harder_one_adds_steps():
    r = Lcg(16)
    assert r.x == 58215
    assert [r.below(100) for _ in range(5)] == [57, 47, 23, 70, 44]
    assert make_task(16, 4) == {"seed": 16, "x": 6, "ops": [("+", 6), ("-", 1), ("*", 2), ("*", 2)], "answer": 44}
    assert make_task(16, 4) == make_task(16, 4)
    assert prompt(make_task(16, 8)) == "6 +6 −1 ×2 ×2 ×2 −2 ×2 +4 = ?"
    assert make_task(16, 8)["ops"][:4] == make_task(16, 4)["ops"]
    assert prompt(make_task(17, 4)) == "7 ×2 ×3 −1 ×2 = ?"
    for bad in (0, 1.5):
        with pytest.raises(ValueError):
            make_task(16, bad)


def test_the_reference_has_one_step_per_difficulty_and_passes_the_verifier():
    assert reference(make_task(16, 8)) == [12, 11, 22, 44, 88, 86, 172, 176]
    for seed in range(1, 51):
        for d in range(1, 11):
            t = make_task(seed, d)
            ref = reference(t)
            assert len(ref) == d and ref[-1] == t["answer"]
            assert verify(t, str(ref[-1])) == 1


def test_the_verifier_takes_the_last_integer_negative_ones_too():
    t = make_task(16, 4)
    assert verify(t, "答案是 44") == 1
    assert verify(t, "先得 12，最后是 44") == 1
    assert verify(t, "44，不对，是 45") == 0
    assert verify(t, "不知道") == 0
    assert verify({**t, "answer": -22}, "答案是 -22") == 1
    assert verify({**t, "answer": 22}, "答案是 -22") == 0
    # 题面写的减号是「−」（U+2212），不是「-」
    assert [verify({**t, "answer": a}, "答案是 \u221222") for a in (-22, 22)] == [1, 0]
    assert verify(t, "答案是 ４４") == 0  # 只认半角数字，全角的不算


def test_the_toy_solver_is_right_only_without_a_slip_so_the_count_falls_with_difficulty():
    assert toy_solve(make_task(16, 4), Lcg(10016)) == "答案是 44"
    assert [pass_count(make_task(16, d)) for d in range(1, 11)] == [8, 7, 7, 7, 4, 3, 4, 2, 2, 2]
    assert [pass_count(make_task(16, 4), n) for n in (3, 5)] == [2, 3]
    # 三种运算都是增函数：任何一步多算 1，最后的结果都比答案大，所以答对的概率正好是 0.85 的 d 次方
    for seed in range(1, 31):
        t = make_task(seed, 6)
        for i in range(6):
            v = t["x"]
            for j, (op, a) in enumerate(t["ops"]):
                v = apply(v, op, a) + (1 if j == i else 0)
            assert v > t["answer"]
    means = [sum(pass_count(make_task(s, d)) for s in range(1, 201)) / 200 for d in range(1, 11)]
    assert all(abs(m - 10 * 0.85**d) < 0.3 for d, m in zip(range(1, 11), means))
    assert all(a > b for a, b in zip(means, means[1:]))


def test_keep_takes_3_to_7_of_10_both_ends_included_and_only_if_the_reference_passes():
    t = make_task(16, 4)
    assert [keep(t, k) for k in (0, 2, 3, 5, 7, 8, 10)] == [False, False, True, True, True, False, False]
    # 生成器把答案写错了：参考解过不了 verifier，答对几次都扔掉
    assert keep({**t, "answer": t["answer"] + 1}, 5) is False
    assert [keep(t, k, lo=2, hi=2) for k in (1, 2, 3)] == [False, True, False]


def test_dedup_keeps_the_first_of_each_prompt_and_drops_the_held_out_ones():
    a, b, c = make_task(4, 3), make_task(657, 3), make_task(5, 3)
    assert prompt(a) == prompt(b) == "8 ×2 −6 −3 = ?" and a != b
    assert dedup([a, b, c]) == [a, c]
    assert dedup([b, a, c]) == [b, c]
    assert dedup([a, b, c], held_out=[make_task(5, 3)]) == [a]
    assert dedup([]) == []


def test_absolute_zero_learnability():
    assert [learnability(k, 8) for k in (0, 1, 3, 7, 8)] == [0.0, 0.875, 0.625, 0.125, 0.0]
    assert learnability(2, 4) == 0.5


def test_the_pipeline_generates_filters_and_dedups():
    kept, counts = build(range(1, 201), 4)
    assert len(counts) == 200 and len(kept) == 176
    assert all(3 <= counts[t["seed"]] <= 7 for t in kept)
    assert len({prompt(t) for t in kept}) == len(kept)
    # 难度 1 的题只有 9 × 20 种：200 个种子里 29 道过了区间，去重以后剩 27 道
    kept1, counts1 = build(range(1, 201), 1)
    assert sum(3 <= counts1[s] <= 7 for s in range(1, 201)) == 29 and len(kept1) == 27
    # 留下的比例和按 p = 0.85 的 d 次方算的二项分布概率差不多（本页「推导」一节的 0.18、0.887、0.54）
    for d in (1, 4, 8):
        p = 0.85**d
        exact = sum(comb(10, k) * p**k * (1 - p) ** (10 - k) for k in range(3, 8))
        c = build(range(1, 201), d)[1]
        assert abs(sum(3 <= c[s] <= 7 for s in c) / 200 - exact) < 0.06
    kept3, counts3 = build(range(1, 700), 3)
    assert counts3[4] == 7 and counts3[657] == 4
    seeds3 = [t["seed"] for t in kept3]
    assert 4 in seeds3 and 657 not in seeds3
    assert 4 not in [t["seed"] for t in build(range(1, 700), 3, held_out=[make_task(4, 3)])[0]]
    # n、lo、hi 传到 pass_count 和 keep：每道题答 6 次，只留对 5 次的
    kept6, counts6 = build(range(1, 201), 4, n=6, lo=5, hi=5)
    assert max(counts6.values()) == 6 and [counts6[t["seed"]] for t in kept6] == [5] * 29


def test_the_two_computed_panels_of_the_figure():
    # 和 tests/unit/env-scaling.test.tsx 锁的是同一组数：程序生成的面板是种子 16 的三个难度，自我出题的面板是 8 次里对 8、3、0 次
    rows = []
    for d in (1, 4, 8):
        t = make_task(16, d)
        k = pass_count(t)
        rows.append((prompt(t), k, keep(t, k)))
    assert rows == [("6 +6 = ?", 8, False), ("6 +6 −1 ×2 ×2 = ?", 7, True), ("6 +6 −1 ×2 ×2 ×2 −2 ×2 +4 = ?", 2, False)]
    assert [learnability(k, 8) for k in (8, 3, 0)] == [0.0, 0.625, 0.0]
