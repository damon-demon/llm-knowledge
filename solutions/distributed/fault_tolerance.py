"""大规模训练的容错（fault-tolerance 的解法）：N 张卡的任务多久坏一次（job_mtbf），Young 的一阶 checkpoint 间隔和一阶估的损失
（young_interval、waste_first_order），按指数分布的故障精确算的损失和它的最低点（lost_share、best_interval），
和一份能逐位接着训的 checkpoint（save_state、load_state：模型、优化器、学习率调度、CPU 随机数发生器的状态、读到第几条数据、第几步，
存进内存里的 bytes，不写文件）。前一半是纯 Python，时间都按分钟；后一半只用 CPU 上的 torch，不建进程组，不用网络。

损失（1302.3752 v2 §3 给的指数分布下的精确式，不计等机器修好的时间时就是它引的 Daly 2006 的式 (20)）：每算 τ 存一次、训练停 stall，
出故障时丢掉上次存好以后算的、再花 restart 重启，存和重启的时候也可能再出故障；算 τ 的期望墙钟时间是 M e^{R/M}(e^{(τ+stall)/M} − 1)，
损失是 1 − τ / (M e^{R/M}(e^{(τ+stall)/M} − 1))。最低点满足 e^{(τ+stall)/M}(1 − τ/M) = 1、和 R 无关（本页推的）。
异步保存只停拷到主机内存的那一下，后台写 write，下一次保存要等它写完，所以 τ ≥ write（写的时候出故障、这一份还没写完的损失不计）。
文件后面是一个带 dropout 的小模型和训练循环（make_run、train），和图的孪生 figure_*：和 src/lib/ckpt-interval.ts 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import io
import math
import numbers

import torch


def _num(x):
    """和 TypeScript 的 number 对应：int、float 都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true、字符串原样），错误信息和 src/lib/ckpt-interval.ts 的一样"""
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


def _pos(name, x):
    if not (_num(x) and math.isfinite(x) and x > 0):
        raise ValueError(f'{name} must be a positive finite number, got {_js(x)}')


def _nonneg(name, x):
    if not (_num(x) and math.isfinite(x) and x >= 0):
        raise ValueError(f'{name} must be a non-negative finite number, got {_js(x)}')


# @region:main
def job_mtbf(m1, n):
    # @step:1 N 张卡各自独立、按指数分布出故障时，任务的故障率是一张卡的 N 倍，平均 M = M₁/N 出一次故障
    _pos('the per-GPU mean time between failures', m1)
    if not (_int(n) and 0 < n <= 2**53 - 1):
        raise ValueError(f'the GPU count N must be a positive integer, got {_js(n)}')
    return m1 / n


def young_interval(delta, mtbf):
    # @step:2 一阶近似，每算 τ 停 δ 存一次，出故障平均丢半个间隔，损失 δ/τ + τ/(2M) + R/M 在 τ* = √(2δM) 最小
    _pos('the save time δ', delta)
    _pos('the mean time between failures M', mtbf)
    return math.sqrt(2 * delta * mtbf)


def waste_first_order(tau, delta, mtbf, restart=0):
    _pos('the interval τ', tau)
    _pos('the save time δ', delta)
    _pos('the mean time between failures M', mtbf)
    _nonneg('the restart time R', restart)
    return delta / tau + tau / (2 * mtbf) + restart / mtbf


def lost_share(tau, mtbf, stall, restart=0, write=0):
    # @step:3 精确的损失，算 τ 的期望墙钟时间是 M e^{R/M}(e^{(τ+δ)/M} − 1)，没在做有用计算的比例是 1 − τ 除以它
    _pos('the interval τ', tau)
    _pos('the mean time between failures M', mtbf)
    _pos('the stall', stall)
    _nonneg('the restart time R', restart)
    _nonneg('the write time', write)
    if tau < write:  # @hl:async
        msg = 'an async save needs the interval τ to be at least the write time'
        raise ValueError(f'{msg}, got τ = {_js(tau)}, write = {_js(write)}')
    wait = math.expm1((tau + stall) / mtbf)  # @hl:sync
    down = math.exp(restart / mtbf)  # @hl:mem
    return 1 - tau / (mtbf * down * wait)


def best_interval(mtbf, stall, write=0):
    # @step:4 最低点满足 e^{(τ+δ)/M}(1 − τ/M) = 1，和 R 无关；令 u = τ/M，二分法解 u + ln(1 − u) = −δ/M，异步保存再和写一次的时间取大的
    _pos('the mean time between failures M', mtbf)
    _pos('the stall', stall)
    _nonneg('the write time', write)
    x = stall / mtbf
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            break
        if mid + math.log1p(-mid) + x > 0:
            lo = mid
        else:
            hi = mid
    return max((lo + hi) / 2 * mtbf, write)  # @hl:async


def save_state(model, optimizer, scheduler, step, data_pos):
    # @step:5 能逐位接着训的 checkpoint 存模型、优化器、学习率调度的状态，CPU 随机数发生器的状态（dropout 的 mask 从它来），第几步、数据读到第几条
    if not (_int(step) and step >= 0 and _int(data_pos) and data_pos >= 0):
        msg = 'the step and the data position are non-negative integers'
        raise ValueError(f'{msg}, got {_js(step)}, {_js(data_pos)}')
    buf = io.BytesIO()
    state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
             'scheduler': scheduler.state_dict(), 'rng': torch.get_rng_state(),
             'step': int(step), 'data_pos': int(data_pos)}
    torch.save(state, buf)
    return buf.getvalue()


def load_state(blob, model, optimizer, scheduler):
    # @step:6 读回到新建的对象里，最后才恢复随机数发生器（新建模型时初始化参数也会用它）；返回第几步和数据读到第几条
    if not isinstance(blob, (bytes, bytearray)):
        raise TypeError('a checkpoint is the bytes that save_state returned')
    state = torch.load(io.BytesIO(blob), weights_only=True)
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    torch.set_rng_state(state['rng'])
    return state['step'], state['data_pos']
# @endregion


# 一个带 dropout 的小模型和一串固定的数据（示意）：每一步读 BATCH 条，读到第几条就是数据的位置
BATCH = 4
_g = torch.Generator().manual_seed(1234)
DATA_X = torch.randn(64, 4, generator=_g)
DATA_Y = torch.randn(64, 1, generator=_g)


def make_run(seed=0):
    """按 seed 建模型、Adam 和每 3 步减半学习率的 StepLR"""
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Dropout(0.5), torch.nn.Linear(8, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    return model, optimizer, scheduler


def train(model, optimizer, scheduler, data_pos, steps):
    """从第 data_pos 条数据起训 steps 步（训练模式，dropout 开着），返回新的数据位置"""
    if not (_int(data_pos) and data_pos >= 0 and _int(steps) and steps >= 0):
        raise ValueError(f'the data position and the step count are non-negative integers, got {_js(data_pos)}, {_js(steps)}')
    if data_pos + steps * BATCH > len(DATA_X):
        raise ValueError(f'the data run out: {_js(data_pos)} + {_js(steps)} × {BATCH} > {len(DATA_X)}')
    data_pos = int(data_pos)
    model.train()
    for _ in range(int(steps)):
        x, y = DATA_X[data_pos:data_pos + BATCH], DATA_Y[data_pos:data_pos + BATCH]
        data_pos += BATCH
        loss = ((model(x) - y) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return data_pos


# ---------- 图的孪生：和 src/lib/ckpt-interval.ts 一样的设定、规则和错误信息 ----------
FIG_NS = [1000, 3000, 10000, 30000, 100000]
FIG_M1S = [30000, 50000, 100000]
FIG_DELTAS = [0.5, 1, 2, 5]
FIG_RESTARTS = [5, 10, 20]
FIG_STALL = 0.1
FIG_RESTART_MEM = 1
FIG_KEYS = ['sync', 'async', 'mem']


def figure_save(key, delta, restart):
    """一种保存方式：训练停多久、重启多久、后台写多久（ckSave）"""
    _pos('the save time δ', delta)
    _nonneg('the restart time R', restart)
    if key == 'sync':
        return {'stall': delta, 'restart': restart, 'write': 0}
    if key == 'async':
        return {'stall': FIG_STALL, 'restart': restart, 'write': delta}
    if key == 'mem':
        return {'stall': FIG_STALL, 'restart': FIG_RESTART_MEM, 'write': 0}
    raise ValueError(f'the way to save is sync, async or mem, got {_js(key)}')


def _to_precision3(x):
    """ECMAScript 的 toPrecision(3)：按 x 的精确值取三位有效数字，正好在中点时取大的；进位到 10 的下一个幂时少留一位小数（只用在 [10⁻⁶, 999.5) 里，toPrecision 在这里不写成指数）"""
    d = decimal.Decimal(float(x))
    e = d.adjusted()
    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)
    if q.adjusted() > e:
        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)
    return f'{q:f}'


def figure_min(t):
    if not (_num(t) and 0.01 <= t < 999.5):
        raise ValueError(f'a time in [0.01, 999.5) minutes, got {_js(t)}')
    return f'{_to_precision3(t)}\u00a0分钟'


def figure_pct(r):
    p = 100 * r if _num(r) else math.nan
    if not (0.001 <= p < 999.5):
        raise ValueError(f'a share whose percentage is in [0.001, 999.5), got {_js(r)}')
    return f'{_to_precision3(p)}%'


def figure_mtbf(minutes):
    if not (_num(minutes) and 1 <= minutes < 59970):
        raise ValueError(f'a mean time between failures in [1, 59970) minutes, got {_js(minutes)}')
    return f'{_to_precision3(minutes)}\u00a0分钟' if minutes < 60 else f'{_to_precision3(minutes / 60)}\u00a0小时'


def figure_int(n):
    if not (_int(n) and 0 <= n <= 2**53 - 1):
        raise ValueError(f'a non-negative safe integer, got {_js(n)}')
    return f'{int(n):,}'


def _slider(values, i, what):
    if not (_int(i) and 0 <= i < len(values)):
        raise ValueError(f'the {what} slider is an integer in [0, {len(values) - 1}], got {_js(i)}')
    return values[int(i)]


def figure_readouts(ni, mi, di, ri):
    """四个滑块的档给出整个任务的 M 和每种保存方式的 Young 的 τ*、一阶估的损失、最低点、那里的损失（ckReadouts）"""
    n = _slider(FIG_NS, ni, 'GPU')
    m1 = _slider(FIG_M1S, mi, 'failure-interval')
    delta = _slider(FIG_DELTAS, di, 'save-time')
    restart = _slider(FIG_RESTARTS, ri, 'restart')
    mtbf = job_mtbf(60 * m1, n)
    out = {'n': figure_int(n), 'm1': figure_int(m1), 'd': _js(delta), 'r': _js(restart), 'mtbf': figure_mtbf(mtbf)}
    bound = False
    for k in FIG_KEYS:
        s = figure_save(k, delta, restart)
        young = young_interval(s['stall'], mtbf)
        best = best_interval(mtbf, s['stall'], s['write'])
        if k == 'async':
            bound = best == s['write']
        out[f'{k}Young'] = figure_min(young)
        out[f'{k}First'] = figure_pct(waste_first_order(young, s['stall'], mtbf, s['restart']))
        out[f'{k}Best'] = figure_min(best)
        out[f'{k}Lost'] = figure_pct(lost_share(best, mtbf, s['stall'], s['restart'], s['write']))
    out['bound'] = _js(bound)
    return out
