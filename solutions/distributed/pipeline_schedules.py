"""流水线并行的调度（pipeline-parallel 的解法）：GPipe、1F1B、交错 1F1B 和 ZB-H1 每一级的动作顺序（gpipe、one_f_one_b、interleaved），
按依赖关系模拟出每个动作的起止时刻（simulate），一步里每级空着的时间（bubble）和每级最多同时存几个 micro-batch 的激活（peak_in_flight）。
纯 Python，时间用 fractions.Fraction，加减都是精确的；不建进程组，不用网络。

一个动作写成 (op, j, c)：op 是 'F'（前向）、'B'（反向；ZB-H1 里只是对输入的梯度）或 'W'（ZB-H1 里对权重的梯度），j 是第几个 micro-batch，
c 是这张卡上的第几个 chunk（不交错时总是 0），都从 0 数。simulate 的结果是每一级一个列表，元素是 (op, j, c, start, end)。
单位时间（示意，DURATIONS）：GPipe、1F1B 前向 1、反向 2（2104.04473 v5 图 3 假设反向是前向的两倍）；交错 1F1B（v = 2）一个 chunk 的前向 1/2、反向 1；
ZB-H1 的 F、B、W 各 1（2401.10241 v1 §2 假设 T_F = T_B = T_W）。不计级间传激活和梯度的时间。
文件后面是 run（排好顺序再模拟）、闭式（closed_form）、由全局 batch 算 micro-batch 数（micro_batches）、相邻两级之间传的字节（p2p_bytes），
和图的孪生 figure_*：和 src/lib/pipeline-schedule.ts 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers
from fractions import Fraction


def _num(x):
    """和 TypeScript 的 number 对应：int、float、Fraction 都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true、字符串原样），错误信息和 src/lib/pipeline-schedule.ts 的一样"""
    if isinstance(x, bool):
        return 'true' if x else 'false'
    if isinstance(x, str):
        return x
    if not _num(x):
        return repr(x)
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Infinity' if x > 0 else '-Infinity'
    # repr 给出最短的能还原的数字，和 JavaScript 的一样；小数点和指数照 ECMAScript 的 Number::toString 放
    t = decimal.Decimal(repr(abs(x))).normalize().as_tuple()
    d = ''.join(map(str, t.digits))
    k, n = len(d), len(d) + t.exponent
    if k <= n <= 21:
        out = d + '0' * (n - k)
    elif 0 < n <= 21:
        out = f'{d[:n]}.{d[n:]}'
    elif -6 < n <= 0:
        out = '0.' + '0' * -n + d
    else:
        out = d[0] + (f'.{d[1:]}' if k > 1 else '') + f'e{"+" if n > 0 else "-"}{abs(n - 1)}'
    return ('-' if x < 0 else '') + out


def _int(x):
    return _num(x) and math.isfinite(x) and x == int(x)


def _check_pm(p, m):
    if not (_int(p) and p > 0):
        raise ValueError(f'the number of stages p must be a positive integer, got {_js(p)}')
    if not (_int(m) and m > 0):
        raise ValueError(f'the number of micro-batches m must be a positive integer, got {_js(m)}')


def _check_inter(p, m, v):
    if not (_int(v) and v > 0):
        raise ValueError(f'the number of chunks v must be a positive integer, got {_js(v)}')
    if m % p != 0:
        raise ValueError(f'the interleaved schedule needs m to be a multiple of p, got m = {_js(m)}, p = {_js(p)}')


def _check_order(order, dur, v):
    """order 是每一级一个动作列表；dur 给每种动作一个正的时长；chunk 在 [0, v) 里"""
    if not (_int(v) and v > 0):
        raise ValueError(f'the number of chunks v must be a positive integer, got {_js(v)}')
    if not (isinstance(dur, dict) and all(op in ('F', 'B', 'W') and _num(t) and 0 < t < math.inf for op, t in dur.items())):
        raise ValueError(f'the durations map F, B or W to positive numbers, got {dur!r}')
    if not (isinstance(order, (list, tuple)) and len(order) > 0):
        raise ValueError('the order has one list of actions per stage, at least one stage')
    for lane in order:
        for a in lane:
            ok = isinstance(a, tuple) and len(a) == 3 and a[0] in dur and _int(a[1]) and a[1] >= 0
            if not (ok and _int(a[2]) and 0 <= a[2] < v):
                raise ValueError(f'an action is (op, micro-batch, chunk) with op in {sorted(dur)}, got {a!r}')


DEADLOCK = 'the schedule deadlocks: no stage can start its next action'


# @region:main
def gpipe(p, m):
    # @step:1 GPipe 每一级先做完 m 个前向，再做 m 个反向
    _check_pm(p, m)
    lane = [('F', j, 0) for j in range(m)] + [('B', j, 0) for j in range(m)]
    return [list(lane) for _ in range(p)]


def one_f_one_b(p, m, split=False):
    # @step:2 1F1B 的第 r 级先做 min(m, p − r) 个前向，然后一个反向、一个前向交替；split=True 是 ZB-H1，反向拆成 B 和 W，第 r 级攒着的 W 多于 r 个时做最早的那个
    _check_pm(p, m)
    if split and m < p:
        raise ValueError(f'zbh1 here needs m >= p, got m = {_js(m)}, p = {_js(p)}')
    out = []
    for r in range(p):
        f = min(m, p - r)
        order = [('F', j, 0) for j in range(f)]
        waiting = []
        for j in range(m):
            order.append(('B', j, 0))
            if split:
                waiting.append(j)
                if len(waiting) > r:
                    order.append(('W', waiting.pop(0), 0))
            if f < m:
                order.append(('F', f, 0))
                f += 1
        out.append(order + [('W', j, 0) for j in waiting])
    return out


def interleaved(p, m, v=2):
    # @step:3 交错 1F1B 每张卡 v 个 chunk，第 r 级先做 min(vm, 2(p − r − 1) + (v − 1)p) 个前向，然后一个前向、一个反向交替；前向每 p 个 micro-batch 换一个 chunk，反向的 chunk 倒过来
    _check_pm(p, m)
    _check_inter(p, m, v)

    def act(op, i):
        c = i % (p * v) // p
        return (op, i // (p * v) * p + i % p, c if op == 'F' else v - 1 - c)

    out = []
    for r in range(p):
        f = min(v * m, 2 * (p - r - 1) + (v - 1) * p)
        order = [act('F', i) for i in range(f)]
        for i in range(v * m):
            if f < v * m:
                order.append(act('F', f))
                f += 1
            order.append(act('B', i))
        out.append(order)
    return out


def simulate(order, dur, v=1):
    # @step:4 每一级按顺序一个接一个做；一个动作等这一级的上一个动作做完，也等它依赖的动作做完
    _check_order(order, dur, v)
    p = len(order)
    done, free, nxt = {}, [0] * p, [0] * p
    runs = [[] for _ in range(p)]
    left = sum(len(lane) for lane in order)
    while left:
        moved = False
        for r in range(p):
            if nxt[r] == len(order[r]):
                continue
            op, j, c = order[r][nxt[r]]
            k = c * p + r  # 这一段在整条流水线里是第几段
            if op == 'F':
                deps = [('F', j, k - 1)] if k > 0 else []  # @hl:fwd
            elif op == 'B':
                deps = [('F', j, k)] + ([('B', j, k + 1)] if k < p * v - 1 else [])  # @hl:bwd
            else:
                deps = [('B', j, k)]  # @hl:wgrad
            if any(d not in done for d in deps):
                continue
            start = max([free[r]] + [done[d] for d in deps])
            free[r] = done[(op, j, k)] = start + dur[op]
            runs[r].append((op, j, c, start, free[r]))
            nxt[r] += 1
            left -= 1
            moved = True
        if not moved:
            raise ValueError(DEADLOCK)
    return runs


def bubble(runs):
    # @step:5 一步用时是最后一个动作做完的时刻；每一级空着的时间是一步用时减去它忙的时间
    span = max(a[4] for lane in runs for a in lane)
    return span, [span - sum(a[4] - a[3] for a in lane) for lane in runs]  # @hl:idle


def peak_in_flight(runs, v=1, last='B'):
    # @step:6 前向开始时多存一个 micro-batch 的激活，last（ZB-H1 是 W）做完时少一个；同一时刻先减后加，交错时再除以 v
    out = []
    for lane in runs:
        ev = [(a[3], 1) for a in lane if a[0] == 'F']
        ev += [(a[4], -1) for a in lane if a[0] == last]
        n = most = 0
        for _, d in sorted(ev):
            n += d
            most = max(most, n)
        out.append(Fraction(most, v))
    return out
# @endregion


# 单位时间（示意）：GPipe、1F1B 前向 1、反向 2；交错一个 chunk 的前向 1/2、反向 1；ZB-H1 的 F、B、W 各 1
DURATIONS = {
    'gpipe': {'F': 1, 'B': 2},
    '1f1b': {'F': 1, 'B': 2},
    'inter': {'F': Fraction(1, 2), 'B': 1},
    'zbh1': {'F': 1, 'B': 1, 'W': 1},
}
KINDS = ('gpipe', '1f1b', 'inter', 'zbh1')


def _check_kind(kind):
    if kind not in KINDS:
        raise ValueError(f'the schedule is gpipe, 1f1b, inter or zbh1, got {_js(kind)}')


def run(kind, p, m, v=2):
    """排好 kind 的顺序再模拟；返回 (order, runs)。v 只用在交错的调度上"""
    _check_kind(kind)
    if kind == 'gpipe':
        order = gpipe(p, m)
    elif kind == 'inter':
        order = interleaved(p, m, v)
    else:
        order = one_f_one_b(p, m, split=kind == 'zbh1')
    dur = {'F': Fraction(1, v), 'B': Fraction(2, v)} if kind == 'inter' else DURATIONS[kind]
    return order, simulate(order, dur, v if kind == 'inter' else 1)


def closed_form(kind, p, m, v=2):
    """单位时间按 DURATIONS 时的闭式：每级空闲、一步用时、空闲是理想时间 3m 的几分之几、占一步的几分之几、每级最多存几个 micro-batch 的激活。
    GPipe、1F1B 每级空 (p − 1)(t_f + t_b) = 3(p − 1)，交错 3(p − 1)/v（2104.04473 v5 §2.2.1、§2.2.2）；ZB-H1 (p − 1)(T_F + T_B − T_W) = p − 1（2401.10241 v1 表 2）。
    最多存的个数：GPipe m；1F1B min(m, p − r)；交错 min(vm, vp + p − 1 − 2r)/v；ZB-H1 p（要 m ≥ p）。这些个数是本页按本页的规则推的，测试拿模拟的结果核对"""
    _check_kind(kind)
    _check_pm(p, m)
    if kind == 'inter':
        _check_inter(p, m, v)
    if kind == 'zbh1' and m < p:
        raise ValueError(f'zbh1 here needs m >= p, got m = {_js(m)}, p = {_js(p)}')
    idle = {'gpipe': 3 * (p - 1), '1f1b': 3 * (p - 1), 'inter': Fraction(3 * (p - 1), v), 'zbh1': p - 1}[kind]
    span = 3 * m + idle
    if kind == 'gpipe':
        peak = [Fraction(m)] * p
    elif kind == '1f1b':
        peak = [Fraction(min(m, p - r)) for r in range(p)]
    elif kind == 'inter':
        peak = [Fraction(min(v * m, v * p + p - 1 - 2 * r), v) for r in range(p)]
    else:
        peak = [Fraction(p)] * p
    return {'idle': Fraction(idle), 'span': Fraction(span), 'rel': Fraction(idle, 3 * m), 'share': Fraction(idle, span), 'peak': peak}


def micro_batches(B, n_dp, b):
    """一条流水线一步的 micro-batch 数 m = B/(N_DP·b)（2104.04473 v5 §3.1 的 m = (1/b)·(B/d)）；B 要是 N_DP·b 的倍数"""
    for name, x in (('the global batch B', B), ('the data-parallel size N_DP', n_dp), ('the micro-batch size b', b)):
        if not (_int(x) and x > 0):
            raise ValueError(f'{name} must be a positive integer, got {_js(x)}')
    if B % (n_dp * b) != 0:
        raise ValueError(f'the global batch B must be a multiple of N_DP·b, got B = {_js(B)}, N_DP·b = {_js(n_dp * b)}')
    return B // (n_dp * b)


def p2p_bytes(b, s, h, t=1, nbytes=2):
    """相邻两级之间一个 micro-batch 前向传的激活（反向传的梯度一样大）：bsh 个元素（2104.04473 v5 §3.2），每个 nbytes 字节；
    张量并行 t 时每张卡只传 bsh/t，下一级再 all-gather（§4.1 的 scatter/gather），所以除以 t"""
    for name, x in (('b', b), ('s', s), ('h', h), ('t', t), ('nbytes', nbytes)):
        if not (_int(x) and x > 0):
            raise ValueError(f'{name} must be a positive integer, got {_js(x)}')
    if (b * s * h) % t != 0:
        raise ValueError(f'bsh must be a multiple of t, got bsh = {_js(b * s * h)}, t = {_js(t)}')
    return b * s * h // t * nbytes


# 图的设定和孪生：和 src/lib/pipeline-schedule.ts 一样
FIG_NAMES = {'gpipe': 'GPipe', '1f1b': '1F1B', 'inter': '交错 1F1B（v = 2）', 'zbh1': 'ZB-H1'}
FIG_PS = (2, 4, 8)
FIG_MS = (8, 16, 32)
FIG_V = 2


def figure_dur(kind, op):
    """psDur 的孪生"""
    _check_kind(kind)
    if op == 'W' and kind != 'zbh1':
        raise ValueError(f'only zbh1 splits off W, got W in {_js(kind)}')
    if op not in ('F', 'B', 'W'):
        raise ValueError(f'an action is F, B or W, got {_js(op)}')
    if kind == 'zbh1':
        return Fraction(1)
    if kind == 'inter':
        return Fraction(1, 2) if op == 'F' else Fraction(1)
    return Fraction(1) if op == 'F' else Fraction(2)


def figure_order(kind, p, m):
    """psOrder 的孪生：守卫的顺序和错误信息一样（先查调度的名字，再查 p、m，再查交错和 ZB-H1 的条件）"""
    return run(kind, p, m, FIG_V)[0]


def figure_simulate(kind, p, m, order=None):
    """psSimulate 的孪生：order 不传时用 figure_order 的"""
    if order is None:
        order = figure_order(kind, p, m)
    if len(order) != p:
        raise ValueError(f'the order has one list per stage, got {_js(len(order))} lists for p = {_js(p)}')
    _check_kind(kind)
    ops = {a[0] for lane in order for a in lane}
    dur = {op: figure_dur(kind, op) for op in sorted(ops)}
    return simulate(order, dur, FIG_V if kind == 'inter' else 1)


def figure_peak(kind, runs):
    """psPeak 的孪生"""
    _check_kind(kind)
    return peak_in_flight(runs, FIG_V if kind == 'inter' else 1, 'W' if kind == 'zbh1' else 'B')


def figure_num(x):
    """psNum 的孪生：只收 1/2 的非负整数倍，照 String 打印"""
    if not (_num(x) and math.isfinite(x) and x >= 0 and _int(2 * x)):
        raise ValueError(f'a time is a non-negative multiple of 1/2, got {_js(x)}')
    return _js(x)


def figure_frac(num, den):
    """psFrac 的孪生：约分后的分数，分母是 1 时只写分子"""
    if not (_int(num) and num >= 0):
        raise ValueError(f'the numerator is a non-negative integer, got {_js(num)}')
    if not (_int(den) and den > 0):
        raise ValueError(f'the denominator is a positive integer, got {_js(den)}')
    g = math.gcd(int(num), int(den))
    a, b = int(num) // g, int(den) // g
    return _js(a) if b == 1 else f'{a}/{b}'


def _to_precision3(x):
    """ECMAScript 的 toPrecision(3)：按 x 的精确值取三位有效数字，正好在中点时取大的；进位到 10 的下一个幂时少留一位小数（只用在 [10⁻⁶, 100] 里，toPrecision 在这里不写成指数）"""
    d = decimal.Decimal(float(x))
    e = d.adjusted()
    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)
    if q.adjusted() > e:
        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)
    return f'{q:f}'


def figure_pct(r):
    """psPct 的孪生：三位有效数字的百分数；只收 [10⁻⁸, 1]（再小 toPrecision 就写成指数了）"""
    if not (_num(r) and 1e-8 <= r <= 1):
        raise ValueError(f'a ratio in [1e-8, 1], got {_js(r)}')
    return f'{_to_precision3(100 * r)}%'


def figure_readouts(ki, pi, mi):
    """psReadouts 的孪生：三个滑块的档（序号）给出 17 个读数，和 TypeScript 的一样都是字符串"""
    if not (_int(ki) and 0 <= ki <= 3):
        raise ValueError(f'the schedule slider is an integer in [0, 3], got {_js(ki)}')
    if not (_int(pi) and 0 <= pi <= 2):
        raise ValueError(f'the stage slider is an integer in [0, 2], got {_js(pi)}')
    if not (_int(mi) and 0 <= mi <= 2):
        raise ValueError(f'the micro-batch slider is an integer in [0, 2], got {_js(mi)}')
    kind, p, m = KINDS[int(ki)], FIG_PS[int(pi)], FIG_MS[int(mi)]
    runs = figure_simulate(kind, p, m)
    span, idles = bubble(runs)
    lane = runs[0]
    busy = sum(a[4] - a[3] for a in lane)
    idle = idles[0]

    def count(op):
        return sum(1 for a in lane if a[0] == op)

    def time(op):
        return sum((a[4] - a[3] for a in lane if a[0] == op), Fraction(0))

    def dur(op):
        return '0' if count(op) == 0 else figure_frac(2 * figure_dur(kind, op), 2)

    return {
        'kind': FIG_NAMES[kind],
        'p': _js(p),
        'm': _js(m),
        'nf': _js(count('F')), 'df': dur('F'), 'fwd': figure_num(time('F')),
        'nb': _js(count('B')), 'db': dur('B'), 'bwd': figure_num(time('B')),
        'nw': _js(count('W')), 'dw': dur('W'), 'wgrad': figure_num(time('W')),
        'span': figure_num(span),
        'idle': figure_num(idle),
        # 和 TypeScript 一样先按浮点数除：idle、span 都是 1/2 的整数倍，在浮点数里是精确的
        'share': figure_pct(float(idle) / float(span)),
        'rel': figure_frac(2 * idle, 2 * busy),
        'peak': '、'.join(figure_num(x) for x in figure_peak(kind, runs)),
    }
