import itertools
from fractions import Fraction as F

import numpy as np
import pytest
import torch

from multi_turn_credit import (
    GROUP,
    T,
    branch_adv,
    critic,
    exact_mse,
    expand_to_tokens,
    gigpo_adv,
    gigpo_step_adv,
    group_cells,
    play,
    ret,
    siblings,
    signs,
    step_returns,
    trajectory_adv,
    true_advantage,
    true_value,
    turn_gae,
)
from ppo_clip_gae import gae


def rows(cells):
    return [[round(x, 4) for x in r] for r in cells]


def test_the_toy_task_and_its_true_advantages():
    assert GROUP == ["ggg", "ggb", "gbg", "gbb", "bgg", "bgb", "bbg", "bbb"]
    assert play("gbg") == ([(0, 0), (1, 1), (2, 1)], [0.0, 0.0, 1.0])
    assert [ret(a) for a in GROUP] == [1, 1, 1, 0, 1, 0, 0, 0]
    S = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
    assert [true_value(s) for s in S] == [F(1, 2), F(1, 4), F(3, 4), 0, F(1, 2), 1]
    assert [true_advantage(s, "g") for s in S] == [F(1, 4), F(1, 4), F(1, 4), 0, F(1, 2), 0]
    assert [true_advantage(s, "b") for s in S] == [-F(1, 4), -F(1, 4), -F(1, 4), 0, -F(1, 2), 0]


def test_identical_trajectories_get_zero_advantage_under_both_group_estimators():
    same = [play("gbg")] * 4
    assert trajectory_adv([ret("gbg")] * 4).tolist() == [0.0] * 4
    assert gigpo_step_adv(same) == [[0.0] * T] * 4
    assert gigpo_adv(same) == [[0.0] * T] * 4


def test_two_trajectories_meeting_in_one_state():
    # 本页「推导」一节的例子：好差好和差好差在 t = 2 时都处在 (2, 1)，一个选好查询拿到 1，一个选差查询拿到 0
    trajs = [play("gbg"), play("bgb")]
    assert trajectory_adv([1, 0]).tolist() == [0.5, -0.5]
    # t = 1 时的 (1, 1) 和 (1, 0) 各只出现一次：步级优势是 0；轨迹级给 t = 1 的差查询 +0.5、好查询 −0.5，符号都反了
    assert gigpo_step_adv(trajs) == [[0.5, 0.0, 0.5], [-0.5, 0.0, -0.5]]
    assert true_advantage((1, 1), "b") < 0 < true_advantage((1, 0), "g")
    # 只按轮次分组（状态里只留 t）时，t = 1 的两步也被放进一组，得到 ±0.5
    by_turn = [([(t,) for t, _ in st], rw) for st, rw in trajs]
    assert gigpo_step_adv(by_turn) == [[0.5, 0.5, 0.5], [-0.5, -0.5, -0.5]]
    # GiGPO 的优势是两者相加，ω = 1
    assert gigpo_adv(trajs) == [[1.0, 0.5, 1.0], [-1.0, -0.5, -1.0]]
    assert gigpo_adv(trajs, omega=0.0) == [[0.5] * 3, [-0.5] * 3]


def test_a_state_seen_twice_in_one_trajectory_is_one_group_and_discounting_is_per_step():
    # 一条轨迹在 t = 0 和 t = 2 回到同一个状态 "A"：γ = 0.5 时这两步的步级回报是 0.25 和 1，和另一条在 "A" 的 0 放进同一组
    trajs = [(["A", "B", "A"], [0.0, 0.0, 1.0]), (["A", "C", "D"], [0.0, 0.0, 0.0])]
    assert step_returns([0.0, 0.0, 1.0], 0.5) == [0.25, 0.5, 1.0]
    a = gigpo_step_adv(trajs, gamma=0.5)
    m = (0.25 + 1.0 + 0.0) / 3
    assert a == [[0.25 - m, 0.0, 1.0 - m], [0.0 - m, 0.0, 0.0]]
    assert gigpo_adv(trajs, gamma=0.5) == [[0.5 + x for x in a[0]], [-0.5 + x for x in a[1]]]


def test_the_figure_group_under_each_estimator():
    assert rows(group_cells("traj")) == [[0.5] * 3, [0.5] * 3, [0.5] * 3, [-0.5] * 3, [0.5] * 3, [-0.5] * 3, [-0.5] * 3, [-0.5] * 3]
    gig = [[0.5, 0.25, 0], [0.5, 0.25, 0], [0.5, 0.25, 0.5], [-0.5, -0.75, -0.5], [0.5, 0.75, 0.5], [-0.5, -0.25, -0.5], [-0.5, -0.25, 0], [-0.5, -0.25, 0]]
    assert rows(group_cells("gigpo")) == gig
    # 这一组正好是 8 种走法各一条：组内平均就是 V(s)，和 critic 准确、λ = 1 的轮级 GAE 一样
    assert rows(group_cells("gae", lam=1.0, w=0.0)) == gig
    assert rows(group_cells("gae")) == [[0.25] * 3, [0.25] * 3, [0.1875, 0.125, 0.5], [-0.0625, -0.375, -0.5], [0.0625, 0.375, 0.5], [-0.1875, -0.125, -0.5], [-0.25] * 3, [-0.25] * 3]
    assert rows(group_cells("branch")) == [[0, 0, 0], [0, 0, 0], [1, 0, 1], [0, -1, -1], [0, 1, 0], [-1, 0, 0], [0, 0, 0], [0, 0, 0]]
    assert rows(group_cells("branch", m=4))[4] == [0.5, 0.75, 0.5]


def test_gae_lambda_one_is_return_minus_v_and_lambda_zero_with_exact_critic_is_the_true_advantage():
    for a in GROUP:
        st, rw = play(a)
        v = [critic(s, 0.5) for s in st]
        assert turn_gae(rw, v, 1.0, 1.0) == pytest.approx([sum(rw[t:]) - v[t] for t in range(T)])
        assert turn_gae(rw, [critic(s, 0.0) for s in st], 1.0, 0.0) == pytest.approx([float(true_advantage(s, x)) for s, x in zip(st, a)])
    # 最后一轮之后不 bootstrap；γ 每过一轮乘一次
    assert turn_gae([0.0, 0.0, 1.0], [0.5, 0.25, 0.5], 0.9, 0.5) == pytest.approx([-0.08375, 0.425, 0.5])
    assert [critic((2, 2), w) for w in (0.0, 0.5, 1.0)] == [1.0, 0.75, 0.5]


def test_turn_gae_is_token_gae_with_one_step_per_turn():
    rng = np.random.default_rng(0)
    r, v = rng.normal(size=5), rng.normal(size=5)
    for gamma, lam in [(1.0, 1.0), (0.9, 0.5), (1.0, 0.0)]:
        ref, _ = gae(torch.tensor(r[None]), torch.tensor(v[None]), torch.ones(1, 5, dtype=torch.float64), gamma, lam)
        assert turn_gae(r.tolist(), v.tolist(), gamma, lam) == pytest.approx(ref[0].tolist())
    assert expand_to_tokens([0.5, -0.25], [2, 3]).tolist() == [0.5, 0.5, -0.25, -0.25, -0.25]


def test_siblings_come_from_one_fixed_stream_and_branching_is_unbiased():
    sibs = siblings()
    assert [r[:2] for r in sibs[0]] == [["ggb", "bbg"], ["gg", "bg"], ["b", "g"]]
    assert [r[:2] for r in sibs[4]] == [["bgg", "bgg"], ["bb", "gb"], ["g", "b"]]
    assert all(len(sibs[i][t]) == 4 and all(len(c) == T - t for c in sibs[i][t]) for i in range(8) for t in range(T))
    assert branch_adv(1.0, [0.0, 1.0]) == 0.5
    # 在 t 时的状态选了动作 a 以后：自己的续写和 m 条兄弟分支都按策略采，平均起来正好是 A(s, a)
    for m in (1, 2):
        for t in range(T):
            for prefix in itertools.product("gb", repeat=t + 1):
                p = "".join(prefix)
                ends = ["".join(e) for e in itertools.product("gb", repeat=T - t - 1)]
                rest = ["".join(e) for e in itertools.product("gb", repeat=T - t)]
                vals = [branch_adv(ret(p + e), [ret(p[:t] + c) for c in tup]) for e in ends for tup in itertools.product(rest, repeat=m)]
                st = play(p + "g" * (T - t - 1))[0][t]
                assert np.mean(vals) == pytest.approx(float(true_advantage(st, p[t])))


def test_signs_on_the_figure_group():
    assert signs(group_cells("traj")) == (16, 20, 4, 4)
    assert signs(group_cells("gigpo")) == (16, 20, 0, 4)
    assert [signs(group_cells("branch", m=m))[0] for m in (1, 2, 3, 4)] == [6, 12, 13, 13]
    assert signs(group_cells("gae", lam=0.0, w=0.0)) == (20, 20, 0, 4)
    assert signs(group_cells("gae", lam=0.0, w=1.0)) == (4, 20, 4, 4)
    assert signs(group_cells("gae")) == (16, 20, 4, 4)


def test_exact_mean_squared_errors():
    assert exact_mse("traj") == F(5, 32)
    assert exact_mse("gigpo") == F(5119, 49152)
    assert exact_mse("traj", G=2) == F(1, 8)
    assert exact_mse("gigpo", G=2) == F(19, 192)
    assert [exact_mse("branch", m=m) for m in (1, 2, 3, 4)] == [F(7, 24), F(19, 96), F(1, 6), F(29, 192)]
    # 本页「推导」一节的 5/48 + 3/(16m)：5/48 是自己后面各轮的随机性，3/16 是兄弟分支回报的方差
    assert all(exact_mse("branch", m=m) == F(5, 48) + F(3, 16 * m) for m in (1, 2, 3, 4))
    grid = {(0, 0): 0, (0, 1): F(5, 48), (F(1, 2), F(1, 2)): F(49, 1536), (1, 0): F(1, 12), (1, 1): F(1, 6), (F(1, 2), 0): F(1, 48)}
    for (w, lam), want in grid.items():
        assert exact_mse("gae", lam=F(lam), w=F(w)) == want


def test_exact_mse_matches_brute_force_over_groups_of_three():
    # 组里另外两条：枚举 8 × 8 种有序的可能，用上面的 trajectory_adv 和 gigpo_step_adv 算，和按组合加权的精确值一样
    for kind in ("traj", "gigpo"):
        tot = 0.0
        for own in GROUP:
            st = play(own)[0]
            target = [float(true_advantage(s, a)) for s, a in zip(st, own)]
            for others in itertools.product(GROUP, repeat=2):
                grp = [own, *others]
                row = [float(trajectory_adv([ret(a) for a in grp])[0])] * T if kind == "traj" else gigpo_step_adv([play(a) for a in grp])[0]
                tot += sum((x - y) ** 2 for x, y in zip(row, target))
        assert tot / (8 * 64 * T) == pytest.approx(float(exact_mse(kind, G=3)))
