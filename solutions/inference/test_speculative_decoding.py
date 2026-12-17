from collections import Counter
from itertools import product

import numpy as np
import pytest

from speculative_decoding import (acceptance_rate, best_gamma, expected_tokens, generate, residual_distribution,
                                  speculative_step, speedup, verify)

# speculative-decoding 页 spec-dec-calc 的例子：3 个 token，目标 P、草稿 Q
P = np.array([0.5, 0.3, 0.2])
Q = np.array([0.2, 0.5, 0.3])


def toy_model(seed, vocab=3, scale=1.5):
    """玩具模型：下一个 token 的分布只取决于前缀（前缀作种子），同一个前缀每次都一样"""
    cache = {}

    def probs(ctx):
        key = tuple(ctx)
        if key not in cache:
            z = np.random.default_rng([seed, len(key), *key]).normal(size=vocab) * scale
            e = np.exp(z - z.max())
            cache[key] = e / e.sum()
        return cache[key]
    return probs


def greedy_of(model):
    """把一个模型变成 greedy：分布换成 argmax 的 one-hot"""
    return lambda ctx: np.eye(3)[int(np.argmax(model(ctx)))]


def test_the_residual_and_the_acceptance_rate_of_the_page_example():
    assert np.allclose(residual_distribution(P, Q), [1, 0, 0])
    assert acceptance_rate(P, Q) == pytest.approx(0.7)
    assert acceptance_rate(P, Q) == pytest.approx(1 - 0.5 * np.abs(P - Q).sum())
    # 证明里的那一行：接受时得到 min(p, q)，被拒的概率 1 − β 乘以残差，加起来是 p
    assert np.allclose(np.minimum(P, Q) + (1 - acceptance_rate(P, Q)) * residual_distribution(P, Q), P)
    r = residual_distribution(Q, P)
    assert np.allclose(r, [0, 2 / 3, 1 / 3]) and r.sum() == pytest.approx(1)


def test_one_position_outputs_the_target_distribution_and_accepts_with_sum_of_min():
    rng = np.random.default_rng(0)
    n = 20000
    first, accepted = Counter(), 0
    for _ in range(n):
        x = int(rng.choice(3, p=Q))
        out = verify([P, P], [Q], [x], rng)
        first[out[0]] += 1
        accepted += len(out) == 2
    assert np.allclose([first[t] / n for t in range(3)], P, atol=0.015)
    assert accepted / n == pytest.approx(0.7, abs=0.015)


def exact_sequence_probs(model, n):
    out = {}
    for seq in product(range(3), repeat=n):
        out[seq] = float(np.prod([model(list(seq[:i]))[t] for i, t in enumerate(seq)]))
    return out


def test_whole_sequences_have_the_target_distribution():
    target, draft = toy_model(1), toy_model(2)
    rng = np.random.default_rng(0)
    runs = 20000
    counts = Counter(tuple(generate(target, draft, [], 2, 3, rng)[0]) for _ in range(runs))
    exact = exact_sequence_probs(target, 3)
    tv = 0.5 * sum(abs(counts[s] / runs - p) for s, p in exact.items())
    assert tv < 0.03
    # 草稿自己的分布离目标不近：不是因为草稿和目标差不多才通过
    assert 0.5 * sum(abs(p - exact_sequence_probs(draft, 3)[s]) for s, p in exact.items()) > 0.3


def test_a_draft_equal_to_the_target_is_always_accepted():
    model = toy_model(3)
    rng = np.random.default_rng(0)
    for gamma in (1, 3, 5):
        assert len(speculative_step(model, model, [0], gamma, rng)) == gamma + 1
    tokens, rounds = generate(model, model, [], 3, 12, rng)
    assert len(tokens) == 12 and rounds == 3


def test_a_draft_that_is_always_wrong_still_writes_one_target_token_per_round():
    target = lambda ctx: np.array([1.0, 0.0, 0.0])
    draft = lambda ctx: np.array([0.0, 1.0, 0.0])
    tokens, rounds = generate(target, draft, [], 4, 7, np.random.default_rng(0))
    assert tokens == [0] * 7 and rounds == 7


def test_greedy_verification_reproduces_the_target_greedy_decoding_token_by_token():
    target, draft = greedy_of(toy_model(1)), greedy_of(toy_model(2))
    expected = []
    for _ in range(10):
        expected.append(int(np.argmax(target(expected))))
    for seed in range(3):
        tokens, rounds = generate(target, draft, [], 3, 10, np.random.default_rng(seed))
        assert tokens == expected and rounds < 10


def test_the_mean_tokens_per_round_matches_the_formula_when_acceptance_is_independent():
    # p、q 不随前缀变：每个位置的接受相互独立、概率都是 sum(min(p, q)) = 0.7，公式是精确的期望
    rng = np.random.default_rng(0)
    for gamma in (1, 4):
        lengths = [len(speculative_step(lambda c: P, lambda c: Q, [], gamma, rng)) for _ in range(10000)]
        assert np.mean(lengths) == pytest.approx(expected_tokens(0.7, gamma), abs=0.04)
        assert min(lengths) == 1 and max(lengths) == gamma + 1


def test_the_formulas_give_the_numbers_on_the_page():
    assert expected_tokens(0.8, 4) == pytest.approx(3.3616)
    assert expected_tokens(0.8, 0) == pytest.approx(1)
    assert expected_tokens(1, 5) == 6
    assert speedup(0.8, 4, 0.1) == pytest.approx(2.401143, abs=1e-6)
    assert [best_gamma(0.8, 0.1), best_gamma(0.6, 0.1), best_gamma(0.9, 0.05), best_gamma(0.5, 0.3)] == [6, 3, 8, 1]
    assert best_gamma(0.5, 0.2) == 1  # 并列时取小的 γ：γ 1 和 γ 2 都是 1.25
    assert best_gamma(0.9, 0.05, max_gamma=20) == 13 and best_gamma(0.9, 0.05, max_gamma=12) == 12  # 页上写的 13，上限不是写死的 8
    assert speedup(0.8, 6, 0.1) == pytest.approx(2.46964, abs=1e-5)
    assert speedup(0.5, 1, 0.5) == pytest.approx(1)
    # spec-dec-calc：α 0.7、γ 3 时 τ 2.53，c 0.1 时加速 1.95，最好的 γ 是 4（1.98）
    assert expected_tokens(0.7, 3) == pytest.approx(2.533, abs=1e-3)
    assert speedup(0.7, 3, 0.1) == pytest.approx(1.9485, abs=1e-4)
    assert best_gamma(0.7, 0.1) == 4 and speedup(0.7, 4, 0.1) == pytest.approx(1.9808, abs=1e-4)


def test_gamma_one_helps_exactly_when_alpha_exceeds_c_and_with_free_drafts_longer_is_better():
    alphas = [a / 100 for a in range(50, 96, 5)]
    costs = [c / 100 for c in range(0, 51, 5)]
    for a in alphas:
        for c in costs:
            assert (speedup(a, 1, c) > 1 + 1e-12) == (a > c + 1e-12), (a, c)
        assert all(speedup(a, g + 1, 0) > speedup(a, g, 0) for g in range(1, 8))
        assert best_gamma(a, 0) == 8
