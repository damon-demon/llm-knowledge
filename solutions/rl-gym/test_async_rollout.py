from fractions import Fraction

import numpy as np
import pytest

from async_rollout import B, K, LENGTHS, S, TT, check_inputs, decoupled_ppo_loss, simulate

# 每种设置的 (用时 T, 按回答的版本差之和, 最大版本差, 换了权重的回答数, 按 token 的版本差之和)，
# 和 tests/unit/async-rollout.test.tsx 的 TABLE 一样，本页「图示」一节的读数由它们算出
TABLE = {
    ("none", 0, False): (42, 0, 0, 0, 0),
    ("none", 0, True): (42, 0, 0, 0, 0),
    ("none", 1, False): (27, 20, 1, 0, 80),
    ("none", 1, True): (27, 20, 1, 20, 60),
    ("none", 2, False): (27, 20, 1, 0, 80),
    ("none", 2, True): (27, 20, 1, 20, 60),
    ("none", 3, False): (27, 20, 1, 0, 80),
    ("none", 3, True): (27, 20, 1, 20, 60),
    ("some", 0, False): (54, 0, 0, 0, 0),
    ("some", 0, True): (54, 0, 0, 0, 0),
    ("some", 1, False): (37, 20, 1, 0, 80),
    ("some", 1, True): (33, 20, 1, 6, 70),
    ("some", 2, False): (37, 22, 2, 0, 92),
    ("some", 2, True): (31, 26, 2, 9, 85),
    ("some", 3, False): (37, 22, 2, 0, 92),
    ("some", 3, True): (31, 26, 2, 9, 85),
    ("heavy", 0, False): (72, 0, 0, 0, 0),
    ("heavy", 0, True): (72, 0, 0, 0, 0),
    ("heavy", 1, False): (51, 20, 1, 0, 80),
    ("heavy", 1, True): (41, 20, 1, 3, 66),
    ("heavy", 2, False): (39, 30, 2, 0, 117),
    ("heavy", 2, True): (33, 36, 2, 6, 114),
    ("heavy", 3, False): (41, 26, 3, 0, 114),
    ("heavy", 3, True): (32, 37, 3, 6, 119),
}


@pytest.mark.parametrize("key", list(TABLE))
def test_every_setting_of_the_figure(key):
    tail, eta, partial = key
    r = simulate(LENGTHS[tail], eta, partial)
    T, stale_sum, stale_max, cross, tok_sum = TABLE[key]
    assert (r["T"], sum(r["stale"]), max(r["stale"]), r["cross"]) == (T, stale_sum, stale_max, cross)
    assert Fraction(r["stale_tok"]).limit_denominator(96) == Fraction(tok_sum, 96)
    # 24 个请求的长度加起来是 96：利用率是 96 / (4T)，训练端是 6 × 3 / T
    assert sum(len(vs) for vs in r["versions"]) == 96
    assert r["util"] == pytest.approx(24 / T, abs=1e-12)
    assert r["train_util"] == pytest.approx(18 / T, abs=1e-12)
    assert len(r["updates"]) == K and r["updates"][-1][1] == T
    assert [len(vs) for vs in r["versions"]] == LENGTHS[tail]


def test_the_initial_readouts_of_the_figure():
    r = simulate(LENGTHS["some"], 1, False)
    assert (r["T"], round(100 * r["util"], 1), round(100 * r["train_util"], 1)) == (37, 64.9, 48.6)
    assert (round(sum(r["stale"]) / 24, 2), max(r["stale"]), round(r["stale_tok"], 2), r["cross"]) == (0.83, 1, 0.83, 0)


def test_updates_and_switches_of_the_heavy_tail_at_eta_1():
    off = simulate(LENGTHS["heavy"], 1, False)
    on = simulate(LENGTHS["heavy"], 1, True)
    assert off["updates"] == [(9, 12), (12, 15), (21, 24), (30, 33), (39, 42), (48, 51)]
    assert off["switches"] == [(12, 1), (21, 2), (30, 3), (39, 4), (48, 5)]
    assert on["updates"] == [(9, 12), (12, 15), (21, 24), (24, 27), (33, 36), (38, 41)]
    # 开：新版本一到就换；关：第 2 版在 15 格就有了，等槽空到 21 格才换上
    assert on["switches"] == [(t1, k + 1) for k, (_, t1) in enumerate(on["updates"][:5])]
    assert off["updates"][1][1] == 15 and off["switches"][1][0] == 21


@pytest.mark.parametrize("tail", list(LENGTHS))
def test_eta_0_is_synchronous(tail):
    off = simulate(LENGTHS[tail], 0, False)
    on = simulate(LENGTHS[tail], 0, True)
    assert off["versions"] == on["versions"] and off["T"] == on["T"]
    assert all(s == 0 for s in off["stale"])
    assert all(len(set(vs)) == 1 for vs in off["versions"])


@pytest.mark.parametrize("key", list(TABLE))
def test_admission_and_the_staleness_bound(key):
    tail, eta, partial = key
    r = simulate(LENGTHS[tail], eta, partial)
    for j, vs in enumerate(r["versions"]):
        # 放行时 ⌊j/4⌋ ≤ v + η；版本差数的是版本，不超过 η，也不会是负的
        assert j // B <= vs[0] + eta
        assert all(0 <= j // B - x <= eta for x in vs)
        assert vs == sorted(vs)
    assert max(r["stale"]) <= eta


def test_the_bound_is_reached_and_counts_versions_not_ticks():
    assert max(simulate(LENGTHS["heavy"], 3, False)["stale"]) == 3
    assert max(simulate(LENGTHS["some"], 3, True)["stale"]) == 2
    r = simulate(LENGTHS["heavy"], 2, True)
    assert r["stale"] == [0, 0, 0, 0, 1, 1, 1, 1] + [2] * 16
    # 按回答取最旧的一段；按 token 平均时接着写的部分用的是新版本，这个设置下更小
    assert r["stale"] == [j // B - vs[0] for j, vs in enumerate(r["versions"])]
    assert r["stale_tok"] < sum(r["stale"]) / 24


@pytest.mark.parametrize("key", list(TABLE))
def test_partial_rollout_off_never_mixes_versions(key):
    tail, eta, partial = key
    r = simulate(LENGTHS[tail], eta, partial)
    mixed = sum(len(set(vs)) > 1 for vs in r["versions"])
    assert mixed == r["cross"]
    if not partial:
        assert mixed == 0
    if partial:
        # 开的时候换权重的时刻就是那次更新结束的时刻
        assert [t for t, _ in r["switches"]] == [t1 for _, t1 in r["updates"][:5]]


def test_partial_rollout_without_a_long_tail_saves_nothing():
    on = simulate(LENGTHS["none"], 1, True)
    off = simulate(LENGTHS["none"], 1, False)
    assert (on["T"], off["T"], on["cross"]) == (27, 27, 20)
    assert simulate(LENGTHS["heavy"], 2, True)["T"] < simulate(LENGTHS["heavy"], 2, False)["T"]


def test_rejects_bad_inputs():
    for eta in (-1, 1.5, True):
        with pytest.raises(ValueError):
            check_inputs(LENGTHS["some"], eta)
    with pytest.raises(ValueError):
        simulate(LENGTHS["some"][1:], 1, False)
    with pytest.raises(ValueError):
        simulate([0] + LENGTHS["some"][1:], 1, False)
    with pytest.raises(ValueError):
        simulate([2.5] + LENGTHS["some"][1:], 1, False)
    simulate(LENGTHS["some"], 0, False)
    with pytest.raises(RuntimeError):
        simulate(LENGTHS["heavy"], 0, False, max_ticks=71)
    assert simulate(LENGTHS["heavy"], 0, False, max_ticks=72)["T"] == 72
    assert (S, B, K, TT) == (4, 4, 6, 3)


def ppo_loss(logp, logp_old, adv, eps=0.2):
    ratio = np.exp(np.asarray(logp) - np.asarray(logp_old))
    return -float(np.mean(np.minimum(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)))


def test_decoupled_ppo_is_ppo_when_prox_is_behaviour():
    rng = np.random.default_rng(0)
    logp, logp_old, adv = rng.normal(-2, 0.3, 50), rng.normal(-2, 0.3, 50), rng.normal(0, 1, 50)
    assert decoupled_ppo_loss(logp, logp_old, logp_old, adv) == pytest.approx(ppo_loss(logp, logp_old, adv), abs=1e-12)


def test_the_weight_is_not_clipped_and_the_clip_is_around_prox():
    # π_prox/μ = 3，π_θ = π_prox：权重 3 原样乘上去，不裁剪
    logp = np.log([0.3, 0.3])
    assert decoupled_ppo_loss(logp, logp, np.log([0.1, 0.1]), np.array([1.0, 1.0])) == pytest.approx(-3.0)
    # π_θ/μ = 2 但 π_θ/π_prox = 1：裁剪只看后者，所以不裁；按 μ 裁剪会得到 −1.2
    logp, prox, behav = np.log([0.4]), np.log([0.4]), np.log([0.2])
    assert decoupled_ppo_loss(logp, prox, behav, np.array([1.0])) == pytest.approx(-2.0)
    assert ppo_loss(logp, behav, np.array([1.0])) == pytest.approx(-1.2)
    # π_θ/π_prox = 2：A > 0 时裁到 1.2，再乘权重 2
    assert decoupled_ppo_loss(np.log([0.8]), prox, behav, np.array([1.0])) == pytest.approx(-2.4)
    # A < 0 时 min 取没裁剪的一边：−2 × 2
    assert decoupled_ppo_loss(np.log([0.8]), prox, behav, np.array([-1.0])) == pytest.approx(4.0)


def grad(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def test_the_gradient_is_zero_outside_the_trust_region_and_scaled_by_the_weight_inside():
    prox = np.log(np.full(4, 0.5))
    behav = np.log(np.array([0.25, 0.25, 0.5, 0.5]))  # 权重 π_prox/μ：2、2、1、1
    adv = np.array([1.0, 1.0, -1.0, -1.0])
    # ρ = π_θ/π_prox：1.25 和 1.15（A > 0，两边各一个），0.75 和 0.85（A < 0，两边各一个）
    rho = np.array([1.25, 1.15, 0.75, 0.85])
    logp = prox + np.log(rho)
    g = grad(lambda x: decoupled_ppo_loss(x, prox, behav, adv), logp)
    w = np.exp(prox - behav)
    # 对 log π_θ 求导：没裁剪时是 −w ρ A / N；越过 1 + ε（A > 0）或 1 − ε（A < 0）以后是 0
    assert g[0] == pytest.approx(0.0, abs=1e-8)
    assert g[1] == pytest.approx(-w[1] * rho[1] * adv[1] / 4, rel=1e-6)
    assert g[2] == pytest.approx(0.0, abs=1e-8)
    assert g[3] == pytest.approx(-w[3] * rho[3] * adv[3] / 4, rel=1e-6)
    # 梯度和 π_prox/μ 成正比：去掉权重，第 2 个分量就小一半
    g1 = grad(lambda x: decoupled_ppo_loss(x, prox, prox, adv), logp)
    assert g[1] == pytest.approx(2 * g1[1], rel=1e-6)
