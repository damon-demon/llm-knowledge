import numpy as np
import pytest

from on_off_policy import (
    GAMMA,
    PHI,
    R_TRUE,
    bellman_targets,
    cql_penalty,
    cql_penalty_grad,
    cql_q_learning,
    dataset,
    greedy,
    offline_q_learning,
    q_values,
    true_return,
)

# 真实的最优 Q*：s₁ 是最后一步，Q*(s₁, a) = r；s₀ 的 Q* = r + γ max r(s₁, ·)
Q_STAR = np.array([R_TRUE[0] + GAMMA * R_TRUE[1].max(), R_TRUE[1]])


def test_the_dataset_never_contains_a3():
    d = dataset()
    assert sorted({a for _, a, *_ in d}) == [0, 1]
    assert len(d) == 4
    assert [len(x) for x in d] == [5] * 4
    assert np.allclose(Q_STAR, [[0.45, 0.95, -0.55], [0.0, 0.5, -1.0]])


def test_the_target_is_r_plus_gamma_max_and_stops_at_the_end():
    w = np.zeros(7)
    w[5] = 3.0  # 只让 Q(s₁, a₃) = 3，数据里没有这个动作
    y = bellman_targets(w, dataset())
    # s₀ 的两条走到 s₁，max 挑中了外推的 a₃；s₁ 的两条结束，目标就是 r
    assert np.allclose(y, [0 + GAMMA * 3, 0, 0.5 + GAMMA * 3, 0.5])


def test_without_a_penalty_the_shared_feature_pushes_q_of_a3_up():
    w = offline_q_learning(dataset())
    q = q_values(w)
    # 收敛时共用特征的系数是 5/6：Q(s, a₃) = 2 × 5/6，真实的 Q* 是 −0.55（s₀）和 −1（s₁）
    assert np.isclose(w[6], 5 / 6)
    assert np.allclose(q[:, 2], 5 / 3)
    assert q[1, 2] > q[1, 1]
    assert list(greedy(w)) == [1, 2]
    # 高估沿着 max 传回 s₀：Q(s₀, a₂) = 0.5 + 0.9 × 5/3 = 2，真实是 0.95
    assert np.isclose(q[0, 1], 2.0)
    assert np.isclose(true_return(greedy(w)), 0.5 + GAMMA * -1.0)
    assert true_return(greedy(w)) < true_return([1, 1])


def test_without_bootstrapping_the_extrapolation_alone_already_beats_the_data():
    # γ = 0：没有自举，只剩外推，Q(s, a₃) = 2/3 仍然高于数据里最好的 0.5
    q = q_values(offline_q_learning(dataset(), gamma=0.0))
    assert np.allclose(q[:, :2], R_TRUE[:, :2])
    assert np.allclose(q[:, 2], 2 / 3)


def test_the_penalty_gradient_matches_finite_differences():
    rng = np.random.default_rng(2026)
    for d in (dataset(), dataset((0, 1, 2))):
        w = rng.normal(size=7)
        g = cql_penalty_grad(w, d)
        eps = 1e-6
        num = np.array([(cql_penalty(w + eps * e, d) - cql_penalty(w - eps * e, d)) / (2 * eps) for e in np.eye(7)])
        assert np.allclose(g, num, atol=1e-6, rtol=0)


def test_the_penalty_has_no_gradient_when_the_data_covers_every_action_evenly_and_q_is_flat():
    assert np.allclose(cql_penalty_grad(np.zeros(7), dataset((0, 1, 2))), 0)
    # 只缺 a₃ 时，惩罚把 a₃ 往下压（梯度为正，下降一步就减小）
    g = cql_penalty_grad(np.zeros(7), dataset())
    assert g[2] > 0 and g[5] > 0
    assert g[0] < 0 and g[1] < 0


def test_with_the_penalty_q_of_a3_falls_below_the_actions_in_the_data():
    w = cql_q_learning(dataset())
    q = q_values(w)
    for s in range(2):
        assert q[s, 2] < min(q[s, 0], q[s, 1]) - 1
    assert list(greedy(w)) == [1, 1]
    # 选中的动作的 Q 不高于真实值（保守），也没有低得离谱
    assert np.all(q[:, 1] <= Q_STAR[:, 1])
    assert np.all(q[:, 1] > Q_STAR[:, 1] - 0.1)


def test_alpha_zero_is_the_same_fit_as_least_squares():
    w0 = offline_q_learning(dataset())
    w1 = cql_q_learning(dataset(), alpha=0.0)
    assert np.allclose(q_values(w1), q_values(w0), atol=1e-3, rtol=0)


@pytest.mark.parametrize("alpha", [0.1, 0.5])
def test_when_the_data_covers_every_action_both_pick_the_same_actions(alpha):
    full = dataset((0, 1, 2))
    w = offline_q_learning(full)
    assert np.allclose(q_values(w), Q_STAR)
    wc = cql_q_learning(full, alpha=alpha)
    assert list(greedy(w)) == list(greedy(wc)) == [1, 1]
    # 惩罚以后选中的动作的值不高于不加惩罚的
    assert np.all(q_values(wc).max(axis=1) <= q_values(w).max(axis=1) + 1e-12)


def test_the_features():
    assert PHI.shape == (2, 3, 7)
    assert np.allclose(PHI[:, :, 6], [[0, 1, 2], [0, 1, 2]])
    assert np.allclose(PHI[:, :, :6].sum(axis=(0, 1)), 1)
