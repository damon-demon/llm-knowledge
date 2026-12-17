import pytest

from continuous_batching import max_gap, simulate, ttft

REQUESTS = [
    dict(name="A", arrival=0, prompt=64, output=7),
    dict(name="B", arrival=0, prompt=32, output=3),
    dict(name="C", arrival=0, prompt=48, output=9),
    dict(name="D", arrival=8, prompt=256, output=5),
]


def run(policy, **kw):
    return simulate(REQUESTS, policy, **kw)


def test_static_batch_waits_for_the_whole_batch_and_holds_finished_requests():
    reqs, steps = run("static")
    assert len(steps) == 14
    assert steps[0] == (0, 11, 144)
    assert [ttft(r) for r in reqs] == [11, 11, 11, 38]
    assert [max_gap(r) for r in reqs] == [2.1875, 2.1875, 2.1875, 2.0625]
    # B 在 15.375 毫秒、A 在 23.875 毫秒就出完了，位置一直占到 28 毫秒
    assert [r["out"][-1] for r in reqs] == [23.875, 15.375, 28, 54.25]
    assert [r["release"] for r in reqs] == [28, 28, 28, 54.25]
    assert reqs[3]["admit"] == 28


def test_static_batch_takes_no_one_mid_batch_even_with_a_free_slot():
    reqs, _ = run("static", slots=4)
    assert reqs[3]["admit"] == 28


def test_iteration_level_scheduling_admits_d_after_b_leaves_and_its_prompt_stalls_a_and_c():
    reqs, steps = run("iteration")
    assert len(steps) == 9
    assert reqs[3]["admit"] == 15.375
    assert steps[3] == (15.375, 33.5, 258)
    assert [ttft(r) for r in reqs] == [11, 11, 11, 25.5]
    assert [max_gap(r) for r in reqs] == [18.125, 2.1875, 18.125, 2.1875]
    assert steps[-1][1] == 44.25


def test_chunked_prefill_fills_a_96_token_budget_after_the_decodes():
    reqs, steps = run("chunked")
    # D 的 256 个 token 分三步：2 个 decode 加 94、94、68
    assert [s[2] for s in steps] == [96, 50, 3, 96, 96, 70, 3, 2, 2, 2]
    assert [ttft(r) for r in reqs] == [8, 8, 13.125, 29.6875]
    assert [max_gap(r) for r in reqs] == [8, 5.125, 8, 2.1875]
    assert steps[-1][1] == 46.25


@pytest.mark.parametrize("policy", ["static", "iteration", "chunked"])
def test_every_step_costs_2_plus_tokens_over_16_and_every_token_is_processed_once(policy):
    reqs, steps = run(policy)
    for start, end, tokens in steps:
        assert end - start == 2 + tokens / 16
    # prompt 的每个 token 算一次，第一个输出 token 之后每个 token decode 一次
    assert sum(s[2] for s in steps) == sum(r["prompt"] + r["output"] - 1 for r in REQUESTS)
    assert [len(r["out"]) for r in reqs] == [r["output"] for r in REQUESTS]
    # 输入的请求没有被改
    assert all(set(r) == {"name", "arrival", "prompt", "output"} for r in REQUESTS)
    # 空闲的 GPU 等到请求到达才开始下一步；一步中间到达的请求从下一步开始才加入
    late = [dict(name="X", arrival=0, prompt=16, output=2), dict(name="Y", arrival=20, prompt=16, output=2), dict(name="Z", arrival=21, prompt=16, output=2)]
    lreqs, lsteps = simulate(late, policy)
    assert lreqs[1]["admit"] == 20
    assert any(s[0] == 20 for s in lsteps)
    assert lreqs[2]["admit"] == (lreqs[1]["release"] if policy == "static" else 23)
    # 换一组时间常数，每一步的时间跟着变
    _, other = run(policy, c0=1.0, c1=0.125)
    assert all(e - s == 1 + n / 8 for s, e, n in other)


def test_a_larger_budget_trades_shorter_ttft_for_longer_gaps():
    budgets = [32, 48, 64, 96, 128, 160, 192, 256, 288]
    runs = [run("chunked", budget=b)[0] for b in budgets]
    d_ttft = [ttft(r[3]) for r in runs]
    a_gap = [max_gap(r[0]) for r in runs]
    assert d_ttft == [48, 37.875, 35.875, 29.6875, 29.6875, 27.625, 27.625, 27.625, 25.5]
    assert a_gap == [4, 5, 6, 8, 10, 12, 14, 18, 18.125]
    assert all(x >= y for x, y in zip(d_ttft, d_ttft[1:]))
    assert all(x < y for x, y in zip(a_gap, a_gap[1:]))
    # 预算放得下 D 的整段 prompt 加上两个 decode（258），chunked 就和迭代级调度一样
    assert run("chunked", budget=258) == run("iteration")
