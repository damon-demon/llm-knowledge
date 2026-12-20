import math
from collections import Counter

import pytest

from mid_training_annealing import (
    FIG_BRANCH_AT,
    FIG_BRANCH_LEN,
    FIG_DECAY,
    FIG_FLOOR,
    FIG_STABLE,
    FIG_WARMUP,
    cosine_lr,
    phase_mixture,
    staged_sample,
    tokens_per_source,
    wsd_lr,
)

MAIN = {"web": 0.8, "code": 0.2}
ANNEAL = {"web": 0.4, "code": 0.2, "math": 0.4}


def close(a, b):
    # 只差浮点的舍入（几个 ulp）：rel_tol=0，绝对误差 1e-12
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)


def test_figure_constants_are_the_page_figure():
    assert (FIG_WARMUP, FIG_STABLE, FIG_DECAY, FIG_FLOOR, FIG_BRANCH_AT, FIG_BRANCH_LEN) == (20, 780, 200, 0.1, 500, 100)
    assert FIG_WARMUP + FIG_STABLE + FIG_DECAY == 1000


def test_wsd_warms_up_holds_then_decays_linearly_to_zero():
    lr = lambda s: wsd_lr(s, FIG_WARMUP, FIG_STABLE, FIG_DECAY, 1.0)
    assert lr(0) == 0
    assert close(lr(10), 0.5)
    assert lr(20) == 1
    assert lr(799) == 1
    assert lr(800) == 1  # 衰减的第一步还是峰值
    assert lr(801) < 1
    assert close(lr(900), 0.5)
    assert close(lr(999), 1 / 200)
    assert lr(1000) == 0
    with pytest.raises(ValueError, match="step = -1"):
        lr(-1)
    with pytest.raises(ValueError, match="step = 1001"):
        lr(1001)


def test_wsd_uses_every_parameter():
    assert close(wsd_lr(5, 10, 780, 200, 1.0), 0.5)  # warmup
    assert wsd_lr(850, 20, 880, 100, 1.0) == 1  # stable：恒定段长了，850 还在恒定段
    assert close(wsd_lr(850, 20, 780, 100, 1.0), 0.5)  # decay：衰减段短了
    assert close(wsd_lr(900, 20, 780, 200, 3.0), 1.5)  # peak


def test_cosine_falls_from_the_peak_to_the_floor():
    lr = lambda s, floor=FIG_FLOOR, peak=1.0: cosine_lr(s, 1000, FIG_WARMUP, peak, floor)
    assert lr(0) == 0
    assert close(lr(10), 0.5)
    assert lr(20) == 1
    assert close(lr(510), 0.55)  # 余弦段的正中间：(1 + 0.1) / 2
    assert close(lr(500), 0.5644232099072449)
    assert close(lr(800), 0.18936387015941958)
    assert f"{lr(800):.2f}" == "0.19"  # 页面上的数：WSD 开始衰减的地方，余弦已经降到峰值的 0.19
    assert close(lr(1000), 0.1)
    assert close(lr(1000, floor=0.0), 0.0)  # floor
    assert close(lr(510, peak=2.0), 1.05)  # peak
    assert close(cosine_lr(5, 1000, 10, 1.0, 0.1), 0.5)  # warmup
    assert close(cosine_lr(505, 990, 20, 1.0, 0.1), 0.55)  # total
    vals = [lr(s) for s in range(20, 1001)]
    assert all(b < a for a, b in zip(vals, vals[1:]))  # 预热以后一路往下
    with pytest.raises(ValueError, match="step = 1001"):
        lr(1001)
    with pytest.raises(ValueError, match="step = -1"):
        lr(-1)


def test_the_mixture_switches_at_the_boundary_step_itself():
    assert phase_mixture(799, 800, MAIN, ANNEAL) is MAIN
    assert phase_mixture(800, 800, MAIN, ANNEAL) is ANNEAL
    assert phase_mixture(0, 0, MAIN, ANNEAL) is ANNEAL
    with pytest.raises(ValueError, match="sum to 1"):
        phase_mixture(0, 800, {"web": 0.9}, ANNEAL)
    with pytest.raises(ValueError, match="non-negative"):
        phase_mixture(0, 800, MAIN, {"web": 1.2, "math": -0.2})


def test_tokens_per_source_add_up_and_follow_both_phases():
    t = tokens_per_source(1000, 800, MAIN, ANNEAL, 1000)
    # 浮点的乘法只差舍入：rel_tol=0，绝对误差 1e-6 个 token
    want = {"web": 0.8 * 800e3 + 0.4 * 200e3, "code": 0.2 * 1000e3, "math": 0.4 * 200e3}
    assert set(t) == set(want)
    for k in want:
        assert math.isclose(t[k], want[k], rel_tol=0, abs_tol=1e-6), k
    assert math.isclose(sum(t.values()), 1000 * 1000, rel_tol=0, abs_tol=1e-6)
    assert math.isclose(t["math"], 80_000, rel_tol=0, abs_tol=1e-6)  # 只在退火里有：200 步 × 0.4 × 1000
    t9 = tokens_per_source(1000, 900, MAIN, ANNEAL, 1000)  # boundary
    assert math.isclose(t9["math"], 40_000, rel_tol=0, abs_tol=1e-6)
    assert math.isclose(tokens_per_source(1000, 800, MAIN, ANNEAL, 10)["math"], 800, rel_tol=0, abs_tol=1e-9)  # tokens_per_step
    assert math.isclose(tokens_per_source(500, 400, MAIN, ANNEAL, 1000)["math"], 40_000, rel_tol=0, abs_tol=1e-6)  # total_steps
    with pytest.raises(ValueError, match="boundary = 1001"):
        tokens_per_source(1000, 1001, MAIN, ANNEAL, 1000)
    with pytest.raises(ValueError, match="boundary = -1"):
        tokens_per_source(1000, -1, MAIN, ANNEAL, 1000)
    # boundary 等于总步数也可以：一直不换数据，math 没有 token
    assert math.isclose(tokens_per_source(1000, 1000, MAIN, ANNEAL, 1000)["math"], 0, rel_tol=0, abs_tol=1e-9)


def docs(n_web=100, n_code=40, n_math=30):
    return {
        "web": [f"web-{i}" for i in range(n_web)],
        "code": [f"code-{i}" for i in range(n_code)],
        "math": [f"math-{i}" for i in range(n_math)],
    }


def test_the_sampler_never_repeats_a_document_and_math_only_comes_after_the_boundary():
    out = staged_sample(docs(), 100, 80, MAIN, ANNEAL, seed=0)
    assert len(out) == 100
    assert len(set(out)) == 100  # 不放回：没有一篇文档出现两次
    assert all(doc.startswith(src) for src, doc in out)
    first_math = min(i for i, (src, _) in enumerate(out) if src == "math")
    assert first_math >= 80  # 数学只在退火的配比里
    web = [doc for src, doc in out if src == "web"]
    assert web[:3] != ["web-99", "web-98", "web-97"]  # 洗过牌：不是按原来的顺序从末尾往前取
    assert out == staged_sample(docs(), 100, 80, MAIN, ANNEAL, seed=0)  # 同一个种子，同一串
    assert out != staged_sample(docs(), 100, 80, MAIN, ANNEAL, seed=1)  # seed


def test_the_sampler_raises_when_a_source_runs_out():
    with pytest.raises(ValueError, match="'code' ran out"):
        staged_sample(docs(n_code=5), 100, 80, MAIN, ANNEAL, seed=0)


def test_the_sampler_follows_each_phase_weights():
    d = {"a": [f"a-{i}" for i in range(2000)], "b": [f"b-{i}" for i in range(2000)]}
    out = staged_sample(d, 2000, 1000, {"a": 0.9, "b": 0.1}, {"a": 0.1, "b": 0.9}, seed=0)
    head = Counter(src for src, _ in out[:1000])
    tail = Counter(src for src, _ in out[1000:])
    # 1000 次、p = 0.9 的二项分布，标准差约 9.5；区间放到 ±50，种子固定
    assert 850 <= head["a"] <= 950
    assert 850 <= tail["b"] <= 950
