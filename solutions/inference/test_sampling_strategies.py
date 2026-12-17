import numpy as np
import pytest

from sampling_strategies import (apply_temperature, min_p_filter, sample, sampling_probs,
                                 softmax, top_k_filter, top_p_filter)

# sampling-strategies 页的图：两个预设，12 个 token 按 logit 从大到小排好
SHARP = np.array([5, 3, 2.5, 0, -0.2, -0.4, -0.6, -0.8, -1, -1.2, -1.4, -1.6])
FLAT = np.array([1.2, 1.1, 1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, -1.5, -2])


def kept(z):
    return np.flatnonzero(np.isfinite(z)).tolist()


def n_kept(logits, **kw):
    return int((sampling_probs(logits, **kw) > 0).sum())


def test_temperature_divides_the_logits_and_low_temperature_tends_to_the_argmax():
    assert apply_temperature(np.array([2.0, 1.0, -1.0]), 0.5).tolist() == [4, 2, -2]
    assert sampling_probs(SHARP, temperature=0.1)[0] > 0.9999999
    h = [-(q[q > 0] * np.log(q[q > 0])).sum() for q in (sampling_probs(FLAT, temperature=t) for t in (0.5, 1, 2, 3))]
    assert all(a < b for a, b in zip(h, h[1:])) and h[-1] < np.log(12)


def test_temperature_zero_and_top_k_one_are_greedy():
    rng = np.random.default_rng(0)
    for _ in range(20):
        z = rng.normal(size=8)
        assert sample(z, rng, temperature=0) == int(np.argmax(z))
        assert sample(z, rng, top_k=1) == int(np.argmax(z))


def test_top_k_keeps_every_tie_at_the_kth_value():
    assert kept(top_k_filter(np.array([1.0, 3, 2, 0]), 2)) == [1, 2]
    assert kept(top_k_filter(np.array([3.0, 2, 2, 1]), 2)) == [0, 1, 2]
    z = np.array([3.0, 2, 1])
    assert top_k_filter(z, 3) is z and top_k_filter(z, 0) is z


def test_top_p_keeps_the_smallest_head_reaching_p_including_the_crossing_token():
    z = np.log([0.5, 0.3, 0.2])
    assert [kept(top_p_filter(z, p)) for p in (0.45, 0.6, 0.85)] == [[0], [0, 1], [0, 1, 2]]
    assert kept(top_p_filter(np.log([0.2, 0.5, 0.3]), 0.6)) == [1, 2]
    assert kept(top_p_filter(np.zeros(4), 0.3)) == [0, 1]  # 并列的按下标
    assert kept(top_p_filter(np.zeros(4), 0.5)) == [0, 1]  # 累计和正好等于 p 时就停
    assert top_p_filter(z, 1.0) is z


def test_min_p_scales_its_threshold_with_the_largest_probability():
    z = np.log([0.6, 0.3, 0.07, 0.03])
    assert kept(min_p_filter(z, 0.1)) == [0, 1, 2]
    assert kept(min_p_filter(z, 0.2)) == [0, 1]
    assert kept(min_p_filter(np.log([0.3, 0.25, 0.25, 0.2]), 0.1)) == [0, 1, 2, 3]
    assert min_p_filter(z, 0.0) is z
    # min-p 留下的正好是离最大 logit 不超过 T·ln(1/min_p) 的那些：窗口随温度线性变宽
    rng = np.random.default_rng(1)
    for _ in range(200):
        z, t, m = rng.normal(scale=2, size=10), rng.uniform(0.3, 3), rng.uniform(0.02, 0.5)
        got = np.isfinite(min_p_filter(apply_temperature(z, t), m))
        assert (got == (z >= z.max() + t * np.log(m) - 1e-9)).all()


def test_the_defaults_change_nothing():
    assert np.allclose(sampling_probs(FLAT), softmax(FLAT))
    assert np.allclose(sampling_probs(SHARP, top_k=12, top_p=1.0, min_p=0.0), softmax(SHARP))


@pytest.mark.parametrize("logits, kw, n", [
    (SHARP, dict(top_p=0.9), 2),
    (SHARP, dict(temperature=2, top_p=0.9), 8),
    (SHARP, dict(temperature=2, min_p=0.1), 3),
    (SHARP, dict(temperature=3, min_p=0.1), 12),
    (SHARP, dict(temperature=3, top_p=0.9), 10),
    (FLAT, dict(top_k=5), 5),
    (FLAT, dict(top_p=0.9), 9),
    (FLAT, dict(min_p=0.1), 10),
    (FLAT, dict(temperature=1.5, min_p=0.1), 12),
])
def test_the_figure_counts(logits, kw, n):
    assert n_kept(logits, **kw) == n


def test_top_p_after_top_k_runs_on_the_renormalised_distribution():
    # top-k 5 留下 5 个、top-p 0.9 单独留 8 个；先 top-k 再 top-p 只剩 3 个，比两者的交集还少
    assert n_kept(SHARP, temperature=2, top_k=5) == 5
    assert n_kept(SHARP, temperature=2, top_k=5, top_p=0.9) == 3
    q = sampling_probs(SHARP, temperature=2, top_k=9, top_p=0.95, min_p=0.1)
    assert np.flatnonzero(q).tolist() == [0, 1, 2]
    assert q.sum() == pytest.approx(1.0)
    # min-p 在 top-p 后面：top-p 0.5 留 2 个，再 min-p 0.7 两个都留；先 min-p 再 top-p 只剩 1 个
    assert n_kept(np.log([0.4, 0.35, 0.25]), top_p=0.5, min_p=0.7) == 2


def test_sampled_frequencies_match_the_truncated_distribution():
    rng = np.random.default_rng(0)
    kw = dict(temperature=2, top_p=0.9)
    q = sampling_probs(SHARP, **kw)
    counts = np.bincount([sample(SHARP, rng, **kw) for _ in range(20000)], minlength=12)
    assert counts[8:].sum() == 0
    assert np.abs(counts / 20000 - q).max() < 0.01
