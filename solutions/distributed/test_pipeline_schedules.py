"""pipeline_schedules.py 的测试：四种调度的顺序（小流水线逐个写出来；p = 1 到 8、m = 1 到 40 时每个动作恰好一次、热身的个数，交错的 min(vm, ·) 在 p = 8、m = 8 时封顶）、
模拟（p 取 1、2、3、4、8，m 取 1 到 5、8、16 时每个动作都在它的这一级空出来、依赖的动作也做完的那一刻开始），每级的空闲和最多存几个 micro-batch 的激活和闭式一样
（2104.04473 v5 §2.2 的 (p − 1)/m 和 (p − 1)/(vm)，交错的 v 取 1 到 4，一步用时、每级空闲和比例都按 v 的闭式比；GPipe v5 §2.3 的 (p − 1)/(m + p − 1)；2401.10241 v1 表 2 的 (p − 1)(T_F + T_B − T_W)，
三组 T_W < T_F < T_B 的单位时间也是；DeepSeek-V3（2412.19437 v2）表 2 的两行换成 2401.10241 的字母是同一个式子），
2205.05198 表 3 的 GPT-3（p = 8、交错 3 个 chunk、96 层）第一级存 124 层的量，1F1B 的热身缺一个前向时一步变长、多一个时每级多存一个、最多 m 个（p 取 2 到 8，m 取 p 到 24），
手撕题答案里的代码和解法的结果一样，排错的顺序会卡住，计算题和对比题的数（p2p_bytes 的每个元素的字节数也换成 1 和 4）；
`torch` 2.12.0 和 2.15.0 的顺序：用只记账的假 stage 跑 Schedule1F1B 真正执行的 _step_microbatches，调 ScheduleInterleaved1F1B 和
ScheduleInterleavedZeroBubble 排每张卡计算顺序的私有方法 _calculate_single_rank_operations（不建进程组，不发消息），构造函数里的检查、动作的字母、ScheduleZBVZeroBubble 和 ScheduleDualPipeV 的文档字符串和检查用 inspect 读；
守卫的两侧，不改调用者的输入；图的孪生和 src/lib/pipeline-schedule.ts、tests/unit/pipeline-schedule.test.tsx 的读数在 36 种设定上逐个对上
（读单元测试里的那张表和 lib 的常数来比），守卫和错误信息一样（每一句也在 lib 里找）。
在 torch 2.12.0 和 2.15.0 上跑过。"""
import copy
import inspect
import pathlib
import re
import textwrap
import types
from fractions import Fraction

import pytest
import torch
from torch.distributed.pipelining import schedules as S

from pipeline_schedules import (
    DEADLOCK,
    DURATIONS,
    FIG_MS,
    FIG_NAMES,
    FIG_PS,
    FIG_V,
    KINDS,
    _js,
    bubble,
    closed_form,
    figure_dur,
    figure_frac,
    figure_num,
    figure_order,
    figure_peak,
    figure_pct,
    figure_readouts,
    figure_simulate,
    gpipe,
    interleaved,
    micro_batches,
    one_f_one_b,
    p2p_bytes,
    peak_in_flight,
    run,
    simulate,
)

BAD_INTS = (0, -1, 1.5, float('nan'), float('inf'), True, '2')
ROOT = pathlib.Path(__file__).resolve().parents[2]


def seq(lane, chunks=False):
    return ' '.join(f'{a[0]}{a[1]}' + (f'.{a[2]}' if chunks else '') for a in lane)


def valid(kind, p, m):
    return m % p == 0 if kind == 'inter' else m >= p if kind == 'zbh1' else True


def test_the_orders_written_out_for_small_pipelines():
    assert [seq(x) for x in gpipe(2, 3)] == ['F0 F1 F2 B0 B1 B2'] * 2
    # 第 r 级先做 min(m, p − r) 个前向，然后反向、前向交替
    assert [seq(x) for x in one_f_one_b(4, 8)] == [
        'F0 F1 F2 F3 B0 F4 B1 F5 B2 F6 B3 F7 B4 B5 B6 B7',
        'F0 F1 F2 B0 F3 B1 F4 B2 F5 B3 F6 B4 F7 B5 B6 B7',
        'F0 F1 B0 F2 B1 F3 B2 F4 B3 F5 B4 F6 B5 F7 B6 B7',
        'F0 B0 F1 B1 F2 B2 F3 B3 F4 B4 F5 B5 F6 B6 F7 B7',
    ]
    assert [seq(x) for x in one_f_one_b(4, 2)] == ['F0 F1 B0 B1', 'F0 F1 B0 B1', 'F0 F1 B0 B1', 'F0 B0 F1 B1']
    assert [seq(x) for x in one_f_one_b(4, 8, split=True)] == [
        'F0 F1 F2 F3 B0 W0 F4 B1 W1 F5 B2 W2 F6 B3 W3 F7 B4 W4 B5 W5 B6 W6 B7 W7',
        'F0 F1 F2 B0 F3 B1 W0 F4 B2 W1 F5 B3 W2 F6 B4 W3 F7 B5 W4 B6 W5 B7 W6 W7',
        'F0 F1 B0 F2 B1 F3 B2 W0 F4 B3 W1 F5 B4 W2 F6 B5 W3 F7 B6 W4 B7 W5 W6 W7',
        'F0 B0 F1 B1 F2 B2 F3 B3 W0 F4 B4 W1 F5 B5 W2 F6 B6 W3 F7 B7 W4 W5 W6 W7',
    ]
    # 交错（v = 2）：先做 min(vm, 2(p − r − 1) + (v − 1)p) 个前向，前向每 p 个 micro-batch 换一个 chunk，反向的 chunk 倒过来
    assert [seq(x, True) for x in interleaved(2, 4)] == [
        'F0.0 F1.0 F0.1 F1.1 F2.0 B0.1 F3.0 B1.1 F2.1 B0.0 F3.1 B1.0 B2.1 B3.1 B2.0 B3.0',
        'F0.0 F1.0 F0.1 B0.1 F1.1 B1.1 F2.0 B0.0 F3.0 B1.0 F2.1 B2.1 F3.1 B3.1 B2.0 B3.0',
    ]
    # v = 3、p = 2、m = 2：每级先做 2(p − r − 1) + 2p 个前向
    assert [seq(x, True) for x in interleaved(2, 2, 3)] == [
        'F0.0 F1.0 F0.1 F1.1 F0.2 F1.2 B0.2 B1.2 B0.1 B1.1 B0.0 B1.0',
        'F0.0 F1.0 F0.1 F1.1 F0.2 B0.2 F1.2 B1.2 B0.1 B1.1 B0.0 B1.0',
    ]


def test_every_order_holds_each_action_once_and_warms_up_by_its_rule():
    for p in range(1, 9):
        for m in range(1, 41):
            for kind in KINDS:
                if not valid(kind, p, m):
                    continue
                order = run(kind, p, m)[0]
                v = FIG_V if kind == 'inter' else 1
                ops = 'FBW' if kind == 'zbh1' else 'FB'
                want = sorted((op, j, c) for op in ops for j in range(m) for c in range(v))
                assert len(order) == p
                for r, lane in enumerate(order):
                    tag = (kind, p, m, r)
                    assert sorted(lane) == want, tag
                    first_b = next(i for i, a in enumerate(lane) if a[0] == 'B')
                    warm = sum(1 for a in lane[:first_b] if a[0] == 'F')
                    assert warm == {
                        'gpipe': m,
                        '1f1b': min(m, p - r),
                        'zbh1': min(m, p - r),
                        # 热身的 2(p − r − 1) + (v − 1)p 个，再加稳态的第一个前向，最多 vm 个
                        'inter': min(v * m, 2 * (p - r - 1) + (v - 1) * p + 1),
                    }[kind], tag
                    pos = {a: i for i, a in enumerate(lane)}
                    for op, j, c in lane:
                        if op == 'B':
                            assert pos[('F', j, c)] < pos[('B', j, c)], tag
                        if op == 'W':
                            assert pos[('B', j, c)] < pos[('W', j, c)], tag
                    if kind == 'zbh1':
                        # 去掉 W 就是 1F1B 的顺序；做一个前向时攒着的 W 不多于 r 个
                        assert [a for a in lane if a[0] != 'W'] == one_f_one_b(p, m)[r], tag
                        waiting = 0
                        for a in lane:
                            waiting += {'B': 1, 'W': -1, 'F': 0}[a[0]]
                            if a[0] == 'F':
                                assert waiting <= r, tag
    # 交错的热身取 min(vm, ·)：p = 8、m = 8 时第 0 到 2 级的 2(p − r − 1) + (v − 1)p 是 22、20、18，可一共只有 vm = 16 个 chunk 的前向
    warm = [next(i for i, a in enumerate(lane) if a[0] == 'B') for lane in interleaved(8, 8)]
    assert [2 * (8 - r - 1) + 8 for r in range(4)] == [22, 20, 18, 16] and warm[:5] == [16, 16, 16, 16, 15]


def test_each_action_starts_as_soon_as_its_stage_and_inputs_are_ready():
    for p in (1, 2, 3, 4, 8):
        for m in (1, 2, 3, 4, 5, 8, 16):
            for kind in KINDS:
                if not valid(kind, p, m):
                    continue
                order, runs = run(kind, p, m)
                v = FIG_V if kind == 'inter' else 1
                end = {(a[0], a[1], a[2] * p + r): a[4] for r, lane in enumerate(runs) for a in lane}
                for r, lane in enumerate(runs):
                    tag = (kind, p, m, r)
                    assert [a[:3] for a in lane] == order[r], tag
                    for i, (op, j, c, start, stop) in enumerate(lane):
                        assert stop - start == DURATIONS[kind][op], tag
                        k = c * p + r
                        deps = [lane[i - 1][4] if i else 0]
                        if op == 'F' and k > 0:
                            deps.append(end[('F', j, k - 1)])
                        if op == 'B':
                            deps.append(end[('F', j, k)])
                            if k < p * v - 1:
                                deps.append(end[('B', j, k + 1)])
                        if op == 'W':
                            deps.append(end[('B', j, k)])
                        assert start == max(deps), tag
                # 前一段的前向先于后一段，后一段的反向先于前一段
                for (op, j, k), t in end.items():
                    if op == 'F' and k > 0:
                        assert end[('F', j, k - 1)] <= t - DURATIONS[kind]['F']
                    if op == 'B' and k < p * v - 1:
                        assert end[('B', j, k + 1)] <= t - DURATIONS[kind]['B']


def test_the_idle_time_and_the_peaks_match_the_closed_forms():
    for p in range(1, 9):
        for m in range(1, 41):
            for kind in KINDS:
                if not valid(kind, p, m):
                    continue
                tag = (kind, p, m)
                runs = run(kind, p, m)[1]
                span, idle = bubble(runs)
                c = closed_form(kind, p, m)
                # 每一级都做 m 个前向和 m 个反向，共 3m，空闲一样多
                assert idle == [c['idle']] * p, tag
                assert span == c['span'] == 3 * m + c['idle'], tag
                v = FIG_V if kind == 'inter' else 1
                assert figure_peak(kind, runs) == peak_in_flight(runs, v, 'W' if kind == 'zbh1' else 'B') == c['peak'], tag
                # 气泡是理想时间的 (p − 1)/m、(p − 1)/(vm)、(p − 1)/(3m)
                assert c['rel'] == {'gpipe': Fraction(p - 1, m), '1f1b': Fraction(p - 1, m), 'inter': Fraction(p - 1, 2 * m), 'zbh1': Fraction(p - 1, 3 * m)}[kind], tag
                # GPipe v5 §2.3 的 (K − 1)/(M + K − 1)：气泡占一步的比例
                if kind in ('gpipe', '1f1b'):
                    assert c['share'] == Fraction(p - 1, m + p - 1), tag
                if kind == 'inter' and m >= 2 * p:
                    assert c['peak'][0] == p + Fraction(p - 1, 2), tag
    # 写错的闭式：(p − 1)/(m + p − 1) 当成理想时间的比例，或者交错丢了 v
    assert closed_form('gpipe', 8, 32)['rel'] == Fraction(7, 32) != Fraction(7, 39)
    assert closed_form('inter', 8, 32)['rel'] == Fraction(7, 64) != Fraction(7, 32)


def test_the_interleaved_bubble_for_v_from_1_to_4_and_the_first_stage_of_gpt3():
    for v in (1, 2, 3, 4):
        for p in range(1, 9):
            for m in range(p, 41, p):
                order, runs = run('inter', p, m, v)
                span, idle = bubble(runs)
                assert idle == [Fraction(3 * (p - 1), v)] * p, (v, p, m)
                c = closed_form('inter', p, m, v)
                assert peak_in_flight(runs, v) == c['peak'], (v, p, m)
                # 一步用时、每级空闲和占理想时间的比例也按 v 的闭式
                assert idle == [c['idle']] * p and span == c['span'] and c['rel'] == Fraction(p - 1, v * m), (v, p, m)
                if m >= 2 * p:
                    # 第一级最多存 vp + p − 1 个 chunk 的激活，就是 p + (p − 1)/v 个 micro-batch
                    assert peak_in_flight(runs, v)[0] == p + Fraction(p - 1, v), (v, p, m)
    # 2205.05198 表 3 的 GPT-3 175B：p = 8、交错 3 个 chunk（那一页的 m = 3）、96 层；第一级最多存 31/3 个 micro-batch 的量，每个 96/8 层，共 124 层，
    # 就是 L(1 + (p − 1)/(pv))（「激活显存与重计算」那一页算的 124 层）
    runs = run('inter', 8, 24, 3)[1]
    first = peak_in_flight(runs, 3)[0]
    assert first == Fraction(31, 3)
    assert first * Fraction(96, 8) == 124 == 96 * (1 + Fraction(7, 8 * 3))


def test_zb_h1_has_a_third_of_the_1f1b_bubble_and_table_2_holds_for_other_unit_times():
    for p in (2, 4, 8):
        for m in (8, 16, 32):
            zb = bubble(run('zbh1', p, m)[1])[1][0]
            assert bubble(run('1f1b', p, m)[1])[1][0] == 3 * zb == 3 * (p - 1)
            # 同样 F、B、W 各 1，B 和 W 不拆（一个反向 2）就是 1F1B 的气泡
            unsplit = simulate(one_f_one_b(p, m), {'F': 1, 'B': 2})
            assert bubble(unsplit)[1][0] == 3 * (p - 1)
    # 2401.10241 v1 表 2：(p − 1)(T_F + T_B − T_W)；三组 T_W < T_F < T_B 的单位时间也是
    for t in ({'F': 4, 'B': 5, 'W': 3}, {'F': 2, 'B': 3, 'W': 1}, {'F': 3, 'B': 4, 'W': 2}):
        for p in range(1, 9):
            for m in range(p, 33):
                idle = bubble(simulate(one_f_one_b(p, m, split=True), t))[1]
                assert idle == [(p - 1) * (t['F'] + t['B'] - t['W'])] * p, (t, p, m)
                full = bubble(simulate(one_f_one_b(p, m), {'F': t['F'], 'B': t['B'] + t['W']}))[1]
                assert full == [(p - 1) * (t['F'] + t['B'] + t['W'])] * p, (t, p, m)
                # DeepSeek-V3 表 2 的 B 是整个反向（T_B + T_W）：1F1B 一行 (PP − 1)(F + B)、ZB1P 一行 (PP − 1)(F + B − 2W)
                b = t['B'] + t['W']
                assert (idle[0], full[0]) == ((p - 1) * (t['F'] + b - 2 * t['W']), (p - 1) * (t['F'] + b))


def _warm_up_off_by(p, m, d):
    """1F1B，但第 r 级热身做 min(m, p − r) + d 个前向（不少于 1 个）"""
    out = []
    for r in range(p):
        f = max(1, min(m, p - r + d))
        lane = [('F', j, 0) for j in range(f)]
        for j in range(m):
            lane.append(('B', j, 0))
            if f < m:
                lane.append(('F', f, 0))
                f += 1
        out.append(lane)
    return out


def test_one_warm_up_forward_fewer_is_slower_and_one_more_stores_one_more():
    assert _warm_up_off_by(4, 8, 0) == one_f_one_b(4, 8)
    # 追问的数：p = 4、m = 8 时少做一个，一步从 33 变成 54；多做一个，一步还是 33，每级多存一个
    fewer, more = (simulate(_warm_up_off_by(4, 8, d), DURATIONS['1f1b']) for d in (-1, 1))
    assert bubble(run('1f1b', 4, 8)[1])[0] == 33
    assert bubble(fewer)[0] == 54
    assert bubble(more)[0] == 33 and peak_in_flight(more) == [5, 4, 3, 2]
    for p in range(2, 9):
        for m in range(p, 25):
            span = bubble(run('1f1b', p, m)[1])[0]
            fewer, more = (simulate(_warm_up_off_by(p, m, d), DURATIONS['1f1b']) for d in (-1, 1))
            assert bubble(fewer)[0] > span, (p, m)
            assert bubble(more)[0] == span, (p, m)
            assert peak_in_flight(more) == [min(m, p - r + 1) for r in range(p)], (p, m)


def test_the_code_in_the_handwrite_answer_gives_the_same_orders_and_times():
    # 手撕题答案里的代码（没有守卫）和解法排出的顺序、模拟的结果、空闲和最多存几个都一样
    page = pathlib.Path(__file__).resolve().parents[2] / 'src/content/topics/distributed/pipeline-parallel.mdx'
    text = page.read_text(encoding='utf-8')
    item = text[text.index('id: pipe-handwrite'):]
    code = textwrap.dedent(re.search(r'```python\n(.*?)\n *```', item, re.S).group(1))
    ns = {}
    exec(compile(code, 'pipe-handwrite', 'exec'), ns)
    assert sorted(k for k in ns if not k.startswith('__')) == ['bubble', 'one_f_one_b', 'peak_in_flight', 'simulate']
    for p in range(1, 9):
        for m in range(1, 25):
            for split in (False, True):
                if split and m < p:
                    continue
                kind = 'zbh1' if split else '1f1b'
                order = ns['one_f_one_b'](p, m, split)
                assert order == one_f_one_b(p, m, split), (p, m, split)
                runs = ns['simulate'](order, DURATIONS[kind])
                assert runs == run(kind, p, m)[1], (p, m, split)
                assert ns['bubble'](runs) == bubble(runs)
                last = 'W' if split else 'B'
                assert ns['peak_in_flight'](runs, last) == peak_in_flight(runs, 1, last), (p, m, split)
            if m % p == 0:
                order = interleaved(p, m)
                assert ns['simulate'](order, DURATIONS['inter'], 2) == run('inter', p, m)[1], (p, m)
    with pytest.raises(ValueError, match='^deadlock$'):
        ns['simulate']([[('B', 0, 0), ('F', 0, 0)]], DURATIONS['1f1b'])


def test_wrong_orders_deadlock_or_change_the_answer():
    # 最后一级先排反向：等自己的前向，永远等不到
    bad = [list(x) for x in one_f_one_b(2, 2)]
    bad[1] = [bad[1][1], bad[1][0], bad[1][2], bad[1][3]]
    assert seq(bad[1]) == 'B0 F0 F1 B1'
    with pytest.raises(ValueError, match=DEADLOCK):
        simulate(bad, DURATIONS['1f1b'])
    # W 排到它的 B 前面
    zb = [list(x) for x in one_f_one_b(2, 2, split=True)]
    assert seq(zb[0]) == 'F0 F1 B0 W0 B1 W1'
    zb[0] = [zb[0][0], zb[0][1], zb[0][3], zb[0][2], zb[0][4], zb[0][5]]
    with pytest.raises(ValueError, match=DEADLOCK):
        simulate(zb, DURATIONS['zbh1'])
    # 各级的顺序倒过来：第 0 级按最后一级的排，做完一个前向就等反向，后面的级又在等它的前向，卡住；只对调第 0、1 级也一样
    for swapped in (one_f_one_b(4, 8)[::-1], [one_f_one_b(4, 8)[i] for i in (1, 0, 2, 3)]):
        with pytest.raises(ValueError, match=DEADLOCK):
            simulate(swapped, DURATIONS['1f1b'])
    # 换一个合法的顺序（GPipe 的）当 1F1B 跑，结果和 GPipe 一样
    assert simulate(gpipe(2, 2), DURATIONS['1f1b']) == run('gpipe', 2, 2)[1]
    # 一步用时是所有级里最晚的那个结束时刻，不只看第 0 级或漏掉最后一级；每级空闲按整步算
    span, idle = bubble([[('F', 0, 0, 0, 3)], [('F', 0, 0, 1, 5)], [('F', 0, 0, 0, 4)]])
    assert (span, idle) == (5, [2, 1, 1])
    assert bubble([[('F', 0, 0, 0, 1)], [('F', 0, 0, 1, 2), ('B', 0, 0, 2, 7)]]) == (7, [6, 1])
    # 只有一级时没有气泡
    assert all(bubble(run(k, 1, 4)[1])[1] == [0] for k in KINDS)


def test_the_calc_and_compare_answers():
    # 计算题：B = 512、N_DP = 16、b = 1 → m = 32；p = 8
    m = micro_batches(512, 16, 1)
    assert m == 32 and micro_batches(128, 16, 1) == 8
    pct = lambda x: round(100 * float(x), 4)
    rows = {k: closed_form(k, 8, 32) for k in KINDS}
    assert [rows[k]['rel'] for k in KINDS] == [Fraction(7, 32), Fraction(7, 32), Fraction(7, 64), Fraction(7, 96)]
    assert [pct(rows[k]['rel']) for k in KINDS] == [21.875, 21.875, 10.9375, 7.2917]
    assert [rows[k]['share'] for k in KINDS] == [Fraction(7, 39), Fraction(7, 39), Fraction(7, 71), Fraction(7, 103)]
    assert [figure_pct(float(rows[k]['share'])) for k in KINDS] == ['17.9%', '17.9%', '9.86%', '6.80%']
    small = {k: closed_form(k, 8, 8) for k in KINDS}
    assert [small[k]['rel'] for k in KINDS] == [Fraction(7, 8), Fraction(7, 8), Fraction(7, 16), Fraction(7, 24)]
    assert [figure_pct(float(small[k]['share'])) for k in KINDS] == ['46.7%', '46.7%', '30.4%', '22.6%']
    assert (pct(Fraction(7, 16)), pct(Fraction(7, 24))) == (43.75, 29.1667)
    # 相邻两级之间一个 micro-batch 传 bsh 个 BF16：s = 4096、h = 8192 时 64 MiB；一步前向、反向各 m 次，4 GiB；t = 8 的 scatter/gather 每张卡 8 MiB；交错 v = 2 时次数翻倍
    MiB = 2**20
    assert p2p_bytes(1, 4096, 8192) == 64 * MiB == 67108864
    assert 2 * m * p2p_bytes(1, 4096, 8192) == 4 * 2**30
    assert 2 * 2 * m * p2p_bytes(1, 4096, 8192) == 8 * 2**30
    assert p2p_bytes(1, 4096, 8192, t=8) == 8 * MiB
    # 每个元素的字节数换一个值：FP8 是 1 字节，FP32 是 4 字节
    assert p2p_bytes(1, 4096, 8192, t=8, nbytes=1) == 4 * MiB and p2p_bytes(2, 3, 5, nbytes=4) == 120
    # 对比题：p = 8、m = 32 时图上的一步用时、每级空闲、第一级最多存几个
    assert [rows[k]['span'] for k in KINDS] == [117, 117, Fraction(213, 2), 103]
    assert [rows[k]['idle'] for k in KINDS] == [21, 21, Fraction(21, 2), 7]
    assert [rows[k]['peak'] for k in ('gpipe', 'zbh1')] == [[32] * 8, [8] * 8]
    assert rows['1f1b']['peak'] == list(range(8, 0, -1))
    assert rows['inter']['peak'] == [Fraction(23 - 2 * r, 2) for r in range(8)]
    assert float(rows['inter']['peak'][0]) == 11.5
    # m = 8 时交错的第一级被 m 封顶：最多存 vm/v = 8 个
    assert small['inter']['peak'][:5] == [8, 8, 8, 8, Fraction(15, 2)]
    # GPipe 存 m 个，1F1B 第一级存 p 个：32/8 = 4 倍
    assert rows['gpipe']['peak'][0] / rows['1f1b']['peak'][0] == 4


def _torch_1f1b(p, m):
    """用只记账的假 stage 跑 torch 的 Schedule1F1B._step_microbatches（真正执行的那个循环）：收发的列表都是空的，不碰进程组"""
    out = []
    for r in range(p):
        log = []

        class Stage:
            stage_index = r
            submod = None

            def forward_one_chunk(self, i, *a, **k):
                log.append(('F', i, 0))

            def backward_one_chunk(self, i, **k):
                log.append(('B', i, 0))

            def __getattr__(self, name):
                if name.startswith('get_') and name.endswith('_ops'):
                    return lambda *a, **k: []
                return lambda *a, **k: None

        me = types.SimpleNamespace(
            _stage=Stage(), _n_microbatches=m, _num_stages=p, scale_grads=True, _finalize_gradients=True,
            _check_inputs=lambda *a: ([()] * m, [{}] * m), _initialize_stage=lambda *a: None,
            _maybe_compute_loss=lambda *a: None, _maybe_get_loss=lambda *a: None, _update_losses=lambda *a: None,
        )
        S.Schedule1F1B._step_microbatches(me, [()] * m, [{}] * m)
        out.append(log)
    return out


def _torch_rank_ops(cls, p, m, v):
    """torch 的多 stage 调度在构造函数里按 _calculate_single_rank_operations 排每张卡的计算顺序；这里不构造，直接调它（去掉空位）"""
    rounds = max(1, m // p)
    me = types.SimpleNamespace(n_local_stages=v, pp_group_size=p, microbatches_per_round=m // rounds, _n_microbatches=m)
    letter = {'F': 'F', 'B': 'B', 'I': 'B', 'W': 'W'}
    return [[(letter[a.computation_type.value], a.microbatch_index, a.stage_index // p) for a in cls._calculate_single_rank_operations(me, r) if a is not None] for r in range(p)]


def test_the_orders_match_torch_pipelining():
    # 1F1B：每一级先做 min(m, p − r) 个前向，然后 1B1F（`torch` 的源码里这样叫）；m < p 时 torch 的构造函数报错
    for p in range(1, 9):
        for m in range(p, 41):
            assert _torch_1f1b(p, m) == one_f_one_b(p, m), (p, m)
    src = inspect.getsource(S.Schedule1F1B)
    assert 'self._num_stages - self._stage.stage_index' in src and '# 1B1F phase' in src
    assert 'if n_microbatches < self._num_stages:' in src and 'must be greater than \\\nor equal to the number of stages' in src
    # 交错 1F1B：m 是 p 的倍数时，v = 1 到 4 都和 torch 排的一样
    for v in (1, 2, 3, 4):
        for p in range(1, 9):
            for m in range(p, 41, p):
                assert _torch_rank_ops(S.ScheduleInterleaved1F1B, p, m, v) == interleaved(p, m, v), (v, p, m)
    # torch 只要 m 是轮数 max(1, m // p) 的倍数（论文要 m 是 p 的倍数）：p = 4、m = 6 时它能排，和本页的不一样
    init = inspect.getsource(S.ScheduleInterleaved1F1B.__init__)
    assert 'self.number_of_rounds = max(1, n_microbatches // self.pp_group_size)' in init
    assert 'if n_microbatches % self.number_of_rounds != 0:' in init
    with pytest.raises(ValueError, match='the interleaved schedule needs m to be a multiple of p, got m = 6, p = 4'):
        interleaved(4, 6)
    assert len(_torch_rank_ops(S.ScheduleInterleaved1F1B, 4, 6, 2)[0]) == 24
    # ZB-H1：torch 的 ScheduleInterleavedZeroBubble（文档字符串说是 ZB1P）按每张卡一个 stage 排，顺序和本页的一样（torch 把 B 叫 I）
    for p in range(1, 9):
        for m in range(p, 41):
            assert _torch_rank_ops(S.ScheduleInterleavedZeroBubble, p, m, 1) == one_f_one_b(p, m, split=True), (p, m)
    assert 'ZB1P' in S.ScheduleInterleavedZeroBubble.__doc__
    # 动作的字母：torch 的 B 是整个反向，I 是对输入的梯度，W 是对权重的梯度
    T = S._ComputationType
    assert (T.FORWARD.value, T.FULL_BACKWARD.value, T.BACKWARD_INPUT.value, T.BACKWARD_WEIGHT.value) == ('F', 'B', 'I', 'W')
    # ZBV：文档字符串指向 2401.10241 的第 6 节，每张卡正好两个 stage
    assert 'https://arxiv.org/pdf/2401.10241 Section 6' in S.ScheduleZBVZeroBubble.__doc__
    assert 'ZBV requires exactly 2 stages per rank' in inspect.getsource(S.ScheduleZBVZeroBubble)
    # DualPipeV：基于 DeepSeek 的 DualPipe、照它开源的代码写的；每张卡两个 stage，m 不小于 stage 的总数 2p
    doc = ' '.join(S.ScheduleDualPipeV.__doc__.split())
    assert 'based on the DualPipe schedule introduced by DeepSeek in https://arxiv.org/pdf/2412.19437' in doc
    assert 'https://github.com/deepseek-ai/DualPipe' in doc
    dual = inspect.getsource(S.ScheduleDualPipeV)
    assert 'DualPipeV requires at least as many microbatches as stages' in dual and 'ZBV requires exactly 2 stages per rank' in dual
    assert S.get_schedule_class('dualpipev') is S.ScheduleDualPipeV and S.get_schedule_class('1F1B') is S.Schedule1F1B
    assert torch.__version__.split('+')[0] in ('2.12.0', '2.15.0')
    assert not torch.distributed.is_initialized()


def test_guards_on_both_sides():
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=f'the number of stages p must be a positive integer, got {_js(bad)}$'):
            gpipe(bad, 8)
        with pytest.raises(ValueError, match=f'the number of micro-batches m must be a positive integer, got {_js(bad)}$'):
            one_f_one_b(4, bad)
        with pytest.raises(ValueError, match=f'the number of chunks v must be a positive integer, got {_js(bad)}$'):
            interleaved(4, 8, bad)
    assert len(gpipe(1, 1)) == 1 and len(interleaved(1, 1, 1)) == 1
    with pytest.raises(ValueError, match='^the interleaved schedule needs m to be a multiple of p, got m = 2, p = 4$'):
        interleaved(4, 2)
    assert len(interleaved(4, 4)) == 4
    with pytest.raises(ValueError, match='^zbh1 here needs m >= p, got m = 3, p = 4$'):
        one_f_one_b(4, 3, split=True)
    assert len(one_f_one_b(4, 4, split=True)) == 4 and len(one_f_one_b(4, 3)) == 4
    with pytest.raises(ValueError, match='^the schedule is gpipe, 1f1b, inter or zbh1, got GPipe$'):
        run('GPipe', 4, 8)
    with pytest.raises(ValueError, match='^the schedule is gpipe, 1f1b, inter or zbh1, got zb$'):
        closed_form('zb', 4, 8)
    with pytest.raises(ValueError, match='^zbh1 here needs m >= p, got m = 3, p = 4$'):
        closed_form('zbh1', 4, 3)
    with pytest.raises(ValueError, match='^the interleaved schedule needs m to be a multiple of p, got m = 6, p = 4$'):
        closed_form('inter', 4, 6)
    o = gpipe(2, 2)
    for bad_dur in ({'F': 0, 'B': 2}, {'F': 1, 'B': -1}, {'F': 1, 'X': 2}, {'F': 1, 'B': float('inf')}, [1, 2]):
        with pytest.raises(ValueError, match='^the durations map F, B or W to positive numbers'):
            simulate(o, bad_dur)
    with pytest.raises(ValueError, match=r"^an action is \(op, micro-batch, chunk\) with op in \['B', 'F'\], got \('W', 0, 0\)$"):
        simulate([[('W', 0, 0)]], {'F': 1, 'B': 2})
    for bad_act in (('F', -1, 0), ('F', 0, 1), ('F', 0.5, 0), ['F', 0, 0], ('F', 0)):
        with pytest.raises(ValueError, match='^an action is'):
            simulate([[bad_act]], {'F': 1, 'B': 2})
    assert simulate([[('F', 0, 0), ('F', 0, 1)]], {'F': 1}, v=2) == [[('F', 0, 0, 0, 1), ('F', 0, 1, 1, 2)]]
    for bad_order in ([], ()):
        with pytest.raises(ValueError, match='^the order has one list of actions per stage, at least one stage$'):
            simulate(bad_order, {'F': 1})
    with pytest.raises(ValueError, match='^the number of chunks v must be a positive integer, got 0$'):
        simulate(o, DURATIONS['gpipe'], v=0)
    for name, args in (('the global batch B', (0, 16, 1)), ('the data-parallel size N_DP', (512, 1.5, 1)), ('the micro-batch size b', (512, 16, True))):
        with pytest.raises(ValueError, match=f'^{name} must be a positive integer, got '):
            micro_batches(*args)
    with pytest.raises(ValueError, match=r'^the global batch B must be a multiple of N_DP·b, got B = 500, N_DP·b = 16$'):
        micro_batches(500, 16, 1)
    with pytest.raises(ValueError, match=r'^the global batch B must be a multiple of N_DP·b, got B = 512, N_DP·b = 48$'):
        micro_batches(512, 16, 3)
    assert (micro_batches(16, 16, 1), micro_batches(512, 16, 2)) == (1, 16)
    for i, name in enumerate(('b', 's', 'h', 't', 'nbytes')):
        args = [1, 4096, 8192, 1, 2]
        args[i] = 0
        with pytest.raises(ValueError, match=f'^{name} must be a positive integer, got 0$'):
            p2p_bytes(*args)
    with pytest.raises(ValueError, match='^bsh must be a multiple of t, got bsh = 9, t = 2$'):
        p2p_bytes(1, 3, 3, 2)
    assert p2p_bytes(1, 1, 1) == 2


def test_the_inputs_are_not_changed():
    o = one_f_one_b(4, 8, split=True)
    keep = copy.deepcopy(o)
    dur = {'F': 1, 'B': 1, 'W': 1}
    runs = simulate(o, dur)
    assert o == keep and dur == {'F': 1, 'B': 1, 'W': 1}
    keep_runs = copy.deepcopy(runs)
    bubble(runs)
    peak_in_flight(runs, 1, 'W')
    figure_peak('zbh1', runs)
    assert runs == keep_runs
    assert DURATIONS == {'gpipe': {'F': 1, 'B': 2}, '1f1b': {'F': 1, 'B': 2}, 'inter': {'F': Fraction(1, 2), 'B': 1}, 'zbh1': {'F': 1, 'B': 1, 'W': 1}}


def test_js_prints_as_typescript_does():
    assert [_js(x) for x in (float('nan'), float('inf'), float('-inf'), 1e21, 1e-7, True, False, 2.0, 0.5, Fraction(213, 2), 'x', -3)] == [
        'NaN', 'Infinity', '-Infinity', '1e+21', '1e-7', 'true', 'false', '2', '0.5', '106.5', 'x', '-3']


# 和 tests/unit/pipeline-schedule.test.tsx 的 TABLE 一样：kind p m，然后 nf/df/fwd/nb/db/bwd/nw/dw/wgrad/span/idle/share/rel/peak（「、」写成「,」）
TABLE = '''gpipe 2 8 8/1/8/8/2/16/0/0/0/27/3/11.1%/1/8/8,8
gpipe 2 16 16/1/16/16/2/32/0/0/0/51/3/5.88%/1/16/16,16
gpipe 2 32 32/1/32/32/2/64/0/0/0/99/3/3.03%/1/32/32,32
gpipe 4 8 8/1/8/8/2/16/0/0/0/33/9/27.3%/3/8/8,8,8,8
gpipe 4 16 16/1/16/16/2/32/0/0/0/57/9/15.8%/3/16/16,16,16,16
gpipe 4 32 32/1/32/32/2/64/0/0/0/105/9/8.57%/3/32/32,32,32,32
gpipe 8 8 8/1/8/8/2/16/0/0/0/45/21/46.7%/7/8/8,8,8,8,8,8,8,8
gpipe 8 16 16/1/16/16/2/32/0/0/0/69/21/30.4%/7/16/16,16,16,16,16,16,16,16
gpipe 8 32 32/1/32/32/2/64/0/0/0/117/21/17.9%/7/32/32,32,32,32,32,32,32,32
1f1b 2 8 8/1/8/8/2/16/0/0/0/27/3/11.1%/1/8/2,1
1f1b 2 16 16/1/16/16/2/32/0/0/0/51/3/5.88%/1/16/2,1
1f1b 2 32 32/1/32/32/2/64/0/0/0/99/3/3.03%/1/32/2,1
1f1b 4 8 8/1/8/8/2/16/0/0/0/33/9/27.3%/3/8/4,3,2,1
1f1b 4 16 16/1/16/16/2/32/0/0/0/57/9/15.8%/3/16/4,3,2,1
1f1b 4 32 32/1/32/32/2/64/0/0/0/105/9/8.57%/3/32/4,3,2,1
1f1b 8 8 8/1/8/8/2/16/0/0/0/45/21/46.7%/7/8/8,7,6,5,4,3,2,1
1f1b 8 16 16/1/16/16/2/32/0/0/0/69/21/30.4%/7/16/8,7,6,5,4,3,2,1
1f1b 8 32 32/1/32/32/2/64/0/0/0/117/21/17.9%/7/32/8,7,6,5,4,3,2,1
inter 2 8 16/1/2/8/16/1/16/0/0/0/25.5/1.5/5.88%/1/16/2.5,1.5
inter 2 16 32/1/2/16/32/1/32/0/0/0/49.5/1.5/3.03%/1/32/2.5,1.5
inter 2 32 64/1/2/32/64/1/64/0/0/0/97.5/1.5/1.54%/1/64/2.5,1.5
inter 4 8 16/1/2/8/16/1/16/0/0/0/28.5/4.5/15.8%/3/16/5.5,4.5,3.5,2.5
inter 4 16 32/1/2/16/32/1/32/0/0/0/52.5/4.5/8.57%/3/32/5.5,4.5,3.5,2.5
inter 4 32 64/1/2/32/64/1/64/0/0/0/100.5/4.5/4.48%/3/64/5.5,4.5,3.5,2.5
inter 8 8 16/1/2/8/16/1/16/0/0/0/34.5/10.5/30.4%/7/16/8,8,8,8,7.5,6.5,5.5,4.5
inter 8 16 32/1/2/16/32/1/32/0/0/0/58.5/10.5/17.9%/7/32/11.5,10.5,9.5,8.5,7.5,6.5,5.5,4.5
inter 8 32 64/1/2/32/64/1/64/0/0/0/106.5/10.5/9.86%/7/64/11.5,10.5,9.5,8.5,7.5,6.5,5.5,4.5
zbh1 2 8 8/1/8/8/1/8/8/1/8/25/1/4.00%/1/24/2,2
zbh1 2 16 16/1/16/16/1/16/16/1/16/49/1/2.04%/1/48/2,2
zbh1 2 32 32/1/32/32/1/32/32/1/32/97/1/1.03%/1/96/2,2
zbh1 4 8 8/1/8/8/1/8/8/1/8/27/3/11.1%/1/8/4,4,4,4
zbh1 4 16 16/1/16/16/1/16/16/1/16/51/3/5.88%/1/16/4,4,4,4
zbh1 4 32 32/1/32/32/1/32/32/1/32/99/3/3.03%/1/32/4,4,4,4
zbh1 8 8 8/1/8/8/1/8/8/1/8/31/7/22.6%/7/24/8,8,8,8,8,8,8,8
zbh1 8 16 16/1/16/16/1/16/16/1/16/55/7/12.7%/7/48/8,8,8,8,8,8,8,8
zbh1 8 32 32/1/32/32/1/32/32/1/32/103/7/6.80%/7/96/8,8,8,8,8,8,8,8'''.split('\n')
SETTINGS = [(ki, pi, mi) for ki in range(4) for pi in range(3) for mi in range(3)]
KEYS = ('nf', 'df', 'fwd', 'nb', 'db', 'bwd', 'nw', 'dw', 'wgrad', 'span', 'idle', 'share', 'rel', 'peak')


def test_figure_settings_and_table_match_the_typescript():
    assert (KINDS, FIG_PS, FIG_MS, FIG_V) == (('gpipe', '1f1b', 'inter', 'zbh1'), (2, 4, 8), (8, 16, 32), 2)
    assert FIG_NAMES == {'gpipe': 'GPipe', '1f1b': '1F1B', 'inter': '交错 1F1B（v = 2）', 'zbh1': 'ZB-H1'}
    lines = []
    for ki, pi, mi in SETTINGS:
        r = figure_readouts(ki, pi, mi)
        assert (r['kind'], r['p'], r['m']) == (FIG_NAMES[KINDS[ki]], str(FIG_PS[pi]), str(FIG_MS[mi]))
        lines.append(f"{KINDS[ki]} {r['p']} {r['m']} " + '/'.join(r[k] for k in KEYS).replace('、', ','))
    assert lines == TABLE
    # 这张表和设定就是 TypeScript 那边的：读单元测试里的 TABLE 和 lib 导出的常数
    unit = (ROOT / 'tests/unit/pipeline-schedule.test.tsx').read_text(encoding='utf-8')
    assert re.search(r"const TABLE = `([^`]*)`\.split\('\\n'\);", unit).group(1).split('\n') == TABLE
    lib = (ROOT / 'src/lib/pipeline-schedule.ts').read_text(encoding='utf-8')
    for const in ("PS_KINDS: readonly PsKind[] = ['gpipe', '1f1b', 'inter', 'zbh1'];", 'PS_PS: readonly number[] = [2, 4, 8];', 'PS_MS: readonly number[] = [8, 16, 32];', 'PS_V = 2;',
                  "PS_NAMES: Record<PsKind, string> = { gpipe: 'GPipe', '1f1b': '1F1B', inter: '交错 1F1B（v = 2）', zbh1: 'ZB-H1' };"):
        assert f'export const {const}' in lib, const
    assert figure_readouts(0, 1, 0) == {'kind': 'GPipe', 'p': '4', 'm': '8', 'nf': '8', 'df': '1', 'fwd': '8', 'nb': '8', 'db': '2', 'bwd': '16', 'nw': '0', 'dw': '0', 'wgrad': '0', 'span': '33', 'idle': '9', 'share': '27.3%', 'rel': '3/8', 'peak': '8、8、8、8'}
    # 占一步的比例取三位有效数字：精确值离进位的中点最近的是 7/39 = 17.948…%（179.487… 离 179.5 差 1/78 个末位），三个设定都是它；这里按分数精确算
    dist = {}
    for k in KINDS:
        for p in FIG_PS:
            for m in FIG_MS:
                y = 100 * closed_form(k, p, m)['share']
                z = y * Fraction(10) ** (3 - len(str(int(y))))
                dist[(k, p, m)] = abs(z - int(z) - Fraction(1, 2))
    worst = min(dist.values())
    assert worst == Fraction(1, 78)
    assert sorted(x for x, d in dist.items() if d == worst) == [('1f1b', 8, 32), ('gpipe', 8, 32), ('inter', 8, 16)]


def test_figure_twins_have_the_same_guards_and_messages():
    assert [figure_dur(k, op) for k in KINDS for op in 'FB'] == [1, 2, 1, 2, Fraction(1, 2), 1, 1, 1]
    assert figure_dur('zbh1', 'W') == 1
    for k in ('gpipe', '1f1b', 'inter'):
        with pytest.raises(ValueError, match=f'^only zbh1 splits off W, got W in {k}$'):
            figure_dur(k, 'W')
    with pytest.raises(ValueError, match='^an action is F, B or W, got X$'):
        figure_dur('gpipe', 'X')
    with pytest.raises(ValueError, match='^the schedule is gpipe, 1f1b, inter or zbh1, got zb$'):
        figure_dur('zb', 'F')
    for bad in (0, -1, 1.5, float('nan'), float('inf')):
        with pytest.raises(ValueError, match=f'^the number of stages p must be a positive integer, got {_js(bad)}$'):
            figure_order('gpipe', bad, 8)
        with pytest.raises(ValueError, match=f'^the number of micro-batches m must be a positive integer, got {_js(bad)}$'):
            figure_order('gpipe', 4, bad)
    for p, m in ((4, 6), (4, 2), (8, 12)):
        with pytest.raises(ValueError, match=f'^the interleaved schedule needs m to be a multiple of p, got m = {m}, p = {p}$'):
            figure_order('inter', p, m)
    for p, m in ((4, 3), (8, 7)):
        with pytest.raises(ValueError, match=f'^zbh1 here needs m >= p, got m = {m}, p = {p}$'):
            figure_order('zbh1', p, m)
    assert len(figure_order('inter', 4, 4)) == len(figure_order('zbh1', 4, 4)) == 4
    assert figure_order('inter', 2, 4) == interleaved(2, 4)
    bad = [list(x) for x in figure_order('1f1b', 2, 2)]
    for n in (1, 3):
        with pytest.raises(ValueError, match=f'^the order has one list per stage, got {n} lists for p = 2$'):
            figure_simulate('1f1b', 2, 2, (bad + bad)[:n])
    bad[1] = [bad[1][1], bad[1][0], bad[1][2], bad[1][3]]
    with pytest.raises(ValueError, match=f'^{DEADLOCK}$'):
        figure_simulate('1f1b', 2, 2, bad)
    with pytest.raises(ValueError, match='^only zbh1 splits off W, got W in 1f1b$'):
        figure_simulate('1f1b', 1, 1, [[('F', 0, 0), ('B', 0, 0), ('W', 0, 0)]])
    assert figure_simulate('1f1b', 2, 2, figure_order('gpipe', 2, 2)) == figure_simulate('gpipe', 2, 2)
    with pytest.raises(ValueError, match='^the schedule is gpipe, 1f1b, inter or zbh1, got zb$'):
        figure_peak('zb', figure_simulate('gpipe', 2, 2))
    assert [figure_num(x) for x in (0, 0.5, 1, 33, Fraction(213, 2))] == ['0', '0.5', '1', '33', '106.5']
    for bad in (-0.5, 0.25, 1 / 3, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=f'^a time is a non-negative multiple of 1/2, got {_js(bad)}$'):
            figure_num(bad)
    assert [figure_frac(9, 24), figure_frac(21, 96), figure_frac(0, 5), figure_frac(6, 3), figure_frac(1, 2), figure_frac(7, 7)] == ['3/8', '7/32', '0', '2', '1/2', '1']
    for bad in (-1, 0.5, float('nan')):
        with pytest.raises(ValueError, match=f'^the numerator is a non-negative integer, got {_js(bad)}$'):
            figure_frac(bad, 2)
    for bad in (0, -2, 1.5, float('nan')):
        with pytest.raises(ValueError, match=f'^the denominator is a positive integer, got {_js(bad)}$'):
            figure_frac(1, bad)
    assert [figure_pct(x) for x in (1, 0.04, 21 / 45, 7 / 39, 1e-8)] == ['100%', '4.00%', '46.7%', '17.9%', '0.00000100%']
    for bad in (0, 9e-9, 1.0001, -0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^a ratio in \[1e-8, 1\], got {_js(bad)}$'):
            figure_pct(bad)
    for bad in (-1, 4, 0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^the schedule slider is an integer in \[0, 3\], got {_js(bad)}$'):
            figure_readouts(bad, 1, 0)
    for bad in (-1, 3, 0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^the stage slider is an integer in \[0, 2\], got {_js(bad)}$'):
            figure_readouts(0, bad, 0)
        with pytest.raises(ValueError, match=rf'^the micro-batch slider is an integer in \[0, 2\], got {_js(bad)}$'):
            figure_readouts(0, 1, bad)
    assert figure_readouts(3, 2, 2)['kind'] == 'ZB-H1' and figure_readouts(2, 2, 2)['kind'] == '交错 1F1B（v = 2）'
    # 上面每一句错误信息在 src/lib/pipeline-schedule.ts 里也是这样写的（数换成 TypeScript 的插值）
    lib = (ROOT / 'src/lib/pipeline-schedule.ts').read_text(encoding='utf-8')
    for msg in ('only zbh1 splits off W, got W in ${kind}', 'an action is F, B or W, got ${op}', 'the schedule is gpipe, 1f1b, inter or zbh1, got ${kind}',
                'the number of stages p must be a positive integer, got ${p}', 'the number of micro-batches m must be a positive integer, got ${m}',
                'the interleaved schedule needs m to be a multiple of p, got m = ${m}, p = ${p}', 'zbh1 here needs m >= p, got m = ${m}, p = ${p}',
                'the order has one list per stage, got ${order.length} lists for p = ${p}', DEADLOCK, 'a time is a non-negative multiple of 1/2, got ${x}',
                'the numerator is a non-negative integer, got ${num}', 'the denominator is a positive integer, got ${den}', 'a ratio in [1e-8, 1], got ${r}',
                'the schedule slider is an integer in [0, 3], got ${ki}', 'the stage slider is an integer in [0, 2], got ${pi}', 'the micro-batch slider is an integer in [0, 2], got ${mi}'):
        assert msg in lib, msg
