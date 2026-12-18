import numpy as np
import pytest

from maxent_rl import PI_REF, R, gibbs_policy, sequence_probs, soft_backup, soft_value, soft_value_iteration, tree
from mdp_bellman import GAMMA, backward_induction, greedy, gridworld, policy_evaluation, value_iteration

P, r = gridworld()
U4 = np.full(4, 0.25)  # 网格上均匀的参考策略


def objective(pi, q, pi_ref, beta):
    """E_π[q] − β·KL(π‖π_ref)，π = 0 的项记为 0。"""
    nz = pi > 0
    return float(pi @ q - beta * np.sum(pi[nz] * np.log(pi[nz] / pi_ref[nz])))


def test_the_gibbs_policy_is_the_closed_form_of_the_figure():
    pi = gibbs_policy(R, PI_REF, 0.2)
    w = PI_REF * np.exp(R / 0.2)
    assert np.allclose(pi, w / w.sum(), atol=1e-12, rtol=0)
    assert np.isclose(pi.sum(), 1)
    assert np.allclose(pi, [0.193, 0.284, 0.392, 0.117, 0.013], atol=5e-4, rtol=0)
    # 一批 q 一起算：最后一维是动作
    two = gibbs_policy(np.stack([R, R[::-1]]), PI_REF, 0.2)
    assert two.shape == (2, 5) and np.allclose(two[0], pi)


def test_no_other_distribution_does_better_and_the_maximum_is_the_soft_value():
    rng = np.random.default_rng(2026)
    for beta in (0.05, 0.2, 1.0, 5.0):
        pi = gibbs_policy(R, PI_REF, beta)
        best = objective(pi, R, PI_REF, beta)
        # 最大值就是 soft 价值 β log Z
        assert np.isclose(best, soft_value(R, PI_REF, beta), atol=1e-12, rtol=0)
        others = [objective(q, R, PI_REF, beta) for q in rng.dirichlet(np.ones(5), size=200)]
        others += [objective(0.9 * pi + 0.1 * q, R, PI_REF, beta) for q in rng.dirichlet(np.ones(5), size=200)]
        assert max(others) < best
    assert np.isclose(soft_value(R, PI_REF, 0.2), 0.5463, atol=1e-4, rtol=0)


def test_both_ends_of_beta_and_no_overflow():
    # β → 0：几乎全给 reward 最高的回答，soft 价值是 max r + β log π_ref(y₁)
    small = gibbs_policy(R, PI_REF, 0.01)
    assert small[0] > 0.9999
    assert np.isclose(soft_value(R, PI_REF, 0.01), 1 + 0.01 * np.log(0.02), atol=1e-6, rtol=0)
    # e^{1/0.001} 在 float64 里是 inf，减去最大值以后没事
    tiny = soft_value(R, PI_REF, 1e-3)
    assert np.isfinite(tiny) and np.isclose(tiny, 1 + 1e-3 * np.log(0.02), atol=1e-9, rtol=0)
    assert np.all(np.isfinite(gibbs_policy(R, PI_REF, 1e-3)))
    # π_ref = 0 的动作不进最大值：这里 q 最大的动作 π_ref = 0，不然求和下溢成 0、log 得到 −inf
    assert soft_value(np.array([1.0, 0.0]), np.array([0.0, 1.0]), 1e-3) == 0.0
    # β → ∞：回到 π_ref，soft 价值是 π_ref 下的期望 reward 0.384
    big = gibbs_policy(R, PI_REF, 100.0)
    assert np.allclose(big, PI_REF, atol=2e-3, rtol=0)
    assert np.isclose(soft_value(R, PI_REF, 100.0), PI_REF @ R, atol=1e-3, rtol=0)
    assert np.isclose(PI_REF @ R, 0.384)


def test_a_uniform_reference_turns_the_kl_penalty_into_an_entropy_bonus():
    u = np.full(5, 0.2)
    for beta in (0.1, 0.5, 2.0):
        pi = gibbs_policy(R, u, beta)
        h = -np.sum(pi * np.log(pi))
        # KL(π‖U) = log 5 − H(π)：E[r] − β·KL = E[r] + β·H − β log 5
        assert np.isclose(objective(pi, R, u, beta), pi @ R + beta * h - beta * np.log(5), atol=1e-12, rtol=0)
        # 熵正则的最大值 α log Σ e^{r/α}（α = β）
        assert np.isclose(pi @ R + beta * h, beta * np.log(np.sum(np.exp(R / beta))), atol=1e-12, rtol=0)


def test_soft_value_iteration_tends_to_value_iteration_as_beta_goes_to_zero():
    V_star, _ = value_iteration(P, r, GAMMA)
    for beta in (0.1, 0.01, 0.001):
        V, Q, pi = soft_value_iteration(P, r, U4, beta, GAMMA)
        gap = V_star - V
        # max_a Q + β log ¼ ≤ soft 价值 ≤ max_a Q，所以 0 ≤ V* − V ≤ β log 4/(1 − γ)
        assert gap.min() > -1e-9
        assert gap.max() < beta * np.log(4) / (1 - GAMMA)
        assert np.allclose(pi.sum(axis=1), 1)
        # 对 soft Q 贪心就是对 V* 贪心
        assert np.array_equal(np.argmax(Q, axis=1), greedy(P, r, V_star, GAMMA))
    assert np.isclose(gap.max(), 0.0075, atol=5e-5, rtol=0)  # β = 0.001 时差 0.0075，界是 0.0139


def test_large_beta_is_policy_evaluation_of_the_reference():
    with pytest.raises(RuntimeError):
        soft_value_iteration(P, r, U4, 0.1, GAMMA, max_iter=1)
    V, _, pi = soft_value_iteration(P, r, U4, 1e4, GAMMA)
    assert np.allclose(pi, U4, atol=1e-3, rtol=0)
    assert np.allclose(V, policy_evaluation(P, r, np.tile(U4, (16, 1)), GAMMA), atol=1e-4, rtol=0)


def test_the_fixed_point_satisfies_the_soft_bellman_equation_and_path_consistency():
    beta = 0.1
    V, Q, pi = soft_value_iteration(P, r, U4, beta, GAMMA)
    assert np.allclose(Q, r + GAMMA * P @ V, atol=1e-9, rtol=0)
    assert np.allclose(V, soft_value(Q, U4, beta), atol=1e-9, rtol=0)
    # 每个动作（不只是平均）都满足 V(s) = Q(s, a) − β log(π*(a|s)/π_ref(a|s))
    assert np.allclose(V[:, None], Q - beta * np.log(pi / U4), atol=1e-8, rtol=0)
    # 同一个 V 也是 E_π*[Q] − β·KL(π*‖π_ref)
    assert np.allclose(V, np.sum(pi * Q, axis=1) - beta * np.sum(pi * np.log(pi / U4), axis=1), atol=1e-8, rtol=0)


def test_the_tree_backs_up_to_the_hard_maximum_as_beta_goes_to_zero():
    assert backward_induction(tree()) == (1.0, "ba")
    # 深度 2、每步参考 ½：soft 价值在 max + β log ¼ 和 max 之间
    for beta in (0.01, 0.001):
        v = soft_backup(tree(), beta)
        assert 1 + beta * np.log(0.25) - 1e-12 <= v <= 1.0
    assert np.isclose(soft_backup(tree(), 0.001), 1 + 0.001 * np.log(0.25), atol=1e-9, rtol=0)
    assert np.isclose(sequence_probs(tree(), 0.001)["ba"], 1, atol=1e-9, rtol=0)


def test_the_tree_of_the_figure_at_beta_one():
    t = tree()
    assert np.isclose(soft_backup(t["a"], 1.0), 0.7512, atol=1e-4, rtol=0)
    assert np.isclose(soft_backup(t["b"], 1.0), 0.6201, atol=1e-4, rtol=0)
    assert np.isclose(soft_backup(t, 1.0), 0.6878, atol=1e-4, rtol=0)
    p = sequence_probs(t, 1.0)
    assert np.isclose(p["aa"] + p["ab"], 0.533, atol=5e-4, rtol=0)
    # β = 0.2 时反过来偏向 b 分支
    q = sequence_probs(t, 0.2)
    assert np.isclose(q["aa"] + q["ab"], 0.370, atol=5e-4, rtol=0)


def test_the_token_by_token_policy_is_the_closed_form_over_whole_answers():
    t = tree()
    leaves = np.array([0.8, 0.7, 1.0, 0.0])
    for beta in (0.05, 0.2, 1.0, 5.0):
        p = sequence_probs(t, beta)
        assert list(p) == ["aa", "ab", "ba", "bb"]
        assert np.allclose(list(p.values()), gibbs_policy(leaves, np.full(4, 0.25), beta), atol=1e-12, rtol=0)
        assert np.isclose(soft_backup(t, beta), soft_value(leaves, np.full(4, 0.25), beta), atol=1e-12, rtol=0)


def test_the_calculation_question():
    q, ref = np.array([2.0, 1.0, 0.0]), np.array([0.2, 0.3, 0.5])
    w = ref * np.exp(q)
    assert np.allclose(w, [1.4778, 0.8155, 0.5], atol=1e-4, rtol=0)
    assert np.isclose(w.sum(), 2.7933, atol=1e-4, rtol=0)
    pi = gibbs_policy(q, ref, 1.0)
    assert np.allclose(pi, [0.529, 0.292, 0.179], atol=5e-4, rtol=0)
    v = soft_value(q, ref, 1.0)
    assert np.isclose(v, np.log(w.sum())) and np.isclose(v, 1.0272, atol=1e-4, rtol=0)
    assert np.isclose(pi @ q, 1.350, atol=5e-4, rtol=0)
    assert np.isclose(objective(pi, q, ref, 1.0), v, atol=1e-12, rtol=0)
    assert np.isclose(pi @ q - v, 0.3228, atol=1e-4, rtol=0)  # KL(π*‖π_ref)
    assert np.isclose(ref @ q, 0.7)
    # β = 0.5 更贪 reward，β = 2 更接近 π_ref
    for beta, want_pi, want_er, want_kl, want_v in ((0.5, [0.801, 0.163, 0.037], 1.764, 0.915, 1.306), (2.0, [0.353, 0.322, 0.325], 1.028, 0.084, 0.861)):
        pi = gibbs_policy(q, ref, beta)
        v = soft_value(q, ref, beta)
        assert np.allclose(pi, want_pi, atol=5e-4, rtol=0)
        assert np.isclose(pi @ q, want_er, atol=5e-4, rtol=0)
        assert np.isclose((pi @ q - v) / beta, want_kl, atol=5e-4, rtol=0)
        assert np.isclose(v, want_v, atol=5e-4, rtol=0)
