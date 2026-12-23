"""激活显存与重计算（activation-recompute 的解法）：2205.05198 v1 §4.1 的每层激活账（activation_bytes），
torch.utils.checkpoint 的分段重算（checkpointed，use_reentrant=False），和 1604.06174 v2 式 (1) 的 √n 分段（best_segments），CPU 上的 PyTorch。

activation_bytes 按 16 位的激活（每个元素 2 字节）和 1 字节的 dropout mask 记账，分成五项：score（分数和 softmax，5as²b）、
attn（attention 的线性部分，10sbh）、mlp（18sbh）、ln（两个 LayerNorm 的输入，4sbh）、mask（attention 和 MLP 后面两个 dropout 的 mask，2sbh）；
论文把两个 mask 分别算在 attention（11sbh）和 MLP（19sbh）里，合计一样是 34sbh + 5as²b。
checkpointed 把 n 个块分成 segments 段（segment_sizes），每段只存段的输入，反向时把这一段的前向重算一遍再反传；
best_segments 是让 n/k + k 最小的段数 k。figure_* 是图的孪生，和 src/lib/act-memory.ts 的读数逐个对上，守卫和错误信息一样。
"""
import decimal
import math
import numbers
from fractions import Fraction

from torch.utils.checkpoint import checkpoint


def _num(x):
    """和 TypeScript 的 number 对应：int、float 都算，bool 不算（NumPy 的 bool 也不是 numbers.Real）"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true、字符串原样），错误信息和 src/lib/act-memory.ts 的一样"""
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


def _check_pos_int(name, x):
    if not (_int(x) and x > 0):
        raise ValueError(f'{name} must be a positive integer, got {_js(x)}')


def _check_shape(s, b, h, a, t):
    _check_pos_int('the sequence length', s)
    _check_pos_int('the micro-batch size', b)
    _check_pos_int('the hidden size', h)
    _check_pos_int('the number of heads', a)
    _check_pos_int('the tensor-parallel degree', t)


def _check_switches(sp, selective, flash):
    if not all(isinstance(x, bool) for x in (sp, selective, flash)):
        raise ValueError(f'the switches sp, selective, flash must be True or False, got {sp!r}, {selective!r}, {flash!r}')


def _check_segments(n, segments):
    _check_pos_int('the number of blocks', n)
    if not (_int(segments) and 1 <= segments <= n):
        raise ValueError(f'segments must be an integer in [1, {n}], got {_js(segments)}')


def _run(blocks, x):
    for block in blocks:
        x = block(x)
    return x


# @region:main
def activation_bytes(s, b, h, a, t=1, sp=False, selective=False, flash=False):
    # @step:1 一层存下的激活按 2205.05198 v1 §4.1 逐项记账，16 位的激活每个元素 2 字节，dropout 的 mask 每个元素 1 字节
    _check_shape(s, b, h, a, t)
    _check_switches(sp, selective, flash)
    sbh = s * b * h
    # @step:2 张量并行时块里的激活除以 t；块的输入、LayerNorm 的输入和两个 dropout 的 mask（共 10sbh）每张卡存一份完整的，序列并行把它们也切成 1/t
    d = t if sp else 1
    return {
        # ⚠️ 5as²b 和 s² 成正比，序列长时是最大的一项；选择性重算和 FlashAttention 都不存它，两个都开也只去掉一次
        'score': 0 if selective or flash else 5 * a * s * s * b / t,  # @hl:score
        'attn': 2 * sbh / d + 8 * sbh / t,  # @hl:attn
        'mlp': 2 * sbh / d + 16 * sbh / t,  # @hl:mlp
        'ln': 4 * sbh / d,  # @hl:ln
        'mask': 2 * sbh / d,  # @hl:mask
    }


def segment_sizes(n, segments):
    # @step:3 n 个块分成 segments 段，段的大小最多差 1，大的在前
    _check_segments(n, segments)
    q, r = divmod(n, segments)
    return [q + 1] * r + [q] * (segments - r)


def checkpointed(blocks, x, segments):
    # @step:4 每段只存它的输入；反向传到这一段时 checkpoint 先把它的前向重算一遍，再反传
    sizes = segment_sizes(len(blocks), segments)
    lo = 0
    for k in sizes:
        # ⚠️ 写明 use_reentrant=False：不写时 torch 2.12.0 和 2.15.0 都警告，并按 True 跑；True 时输入不要梯度的话，段里参数的梯度传不回来
        # 💡 torch 2.12.0 和 2.15.0 默认 preserve_rng_state=True，重算时恢复进入这一段时的随机数状态，dropout 的 mask 和第一次一样
        x = checkpoint(_run, list(blocks[lo:lo + k]), x, use_reentrant=False)
        lo += k
    return x


def best_segments(n):
    # @step:5 按 1604.06174 式 (1)，存 k 个段的输入，反向时一次只重算一段的 n/k 个块，共 n/k + k，k = √n 时最小，是 2√n
    _check_pos_int('the number of blocks', n)
    k = math.isqrt(n)
    # 💡 k 换成 k + 1 时 n/k + k 少了 n/(k(k + 1)) − 1：最好的整数 k 是满足 k(k + 1) ≥ n 的最小的，就是 √n 四舍五入，不是往下取整
    if k * (k + 1) < n:
        k += 1
    return k
# @endregion


def chen_cost(n, k):
    """1604.06174 式 (1) 的记账：k 个段的输入加上一段的 n/k 个块，按「一个块存下的激活」为单位，精确的分数"""
    _check_segments(n, k)
    return Fraction(n, k) + k


def full_recompute_bytes(s, b, h):
    """2205.05198 v1 表 2 的最后一行：每层只存输入，2sbh 字节，不除以 t（论文说每张卡只存 1/t 时是 2sbh/t，但每层要多一次 all-gather，它没有这样做）；不含反向时正在重算的那一层的整套激活"""
    _check_pos_int('the sequence length', s)
    _check_pos_int('the micro-batch size', b)
    _check_pos_int('the hidden size', h)
    return 2 * s * b * h


# 图的设定：和 src/lib/act-memory.ts 一样
FIG_SEQS = (1024, 2048, 4096, 8192, 16384, 32768)
FIG_TPS = (1, 2, 4, 8)
FIG_SHAPE = {'h': 12288, 'a': 96, 'L': 96, 'b': 1}
FIG_TERMS = ('score', 'attn', 'mlp', 'ln', 'mask')


def figure_terms(s, t, sp, sel, fa):
    """amTerms 的孪生：GPT-3 175B 的形状、micro-batch 为 1"""
    if not (_int(s) and s > 0):
        raise ValueError(f'the sequence length must be a positive integer, got {_js(s)}')
    if not (_int(t) and t > 0):
        raise ValueError(f'the tensor-parallel degree must be a positive integer, got {_js(t)}')
    if not all(isinstance(x, bool) for x in (sp, sel, fa)):
        raise ValueError(f'the switches sp, sel, fa must be true or false, got {_js(sp)}, {_js(sel)}, {_js(fa)}')
    return activation_bytes(s, FIG_SHAPE['b'], FIG_SHAPE['h'], FIG_SHAPE['a'], t, sp, sel, fa)


def figure_layer(s, t, sp, sel, fa):
    """amLayer 的孪生：按 score、attn、mlp、ln、mask 的顺序加"""
    x = figure_terms(s, t, sp, sel, fa)
    total = 0
    for k in FIG_TERMS:
        total += x[k]
    return total


def _to_precision3(x):
    """ECMAScript 的 toPrecision(3)：按 x 的精确值取三位有效数字，正好在中点时取大的；进位到 10 的下一个幂时少留一位小数（只用在 [10⁻⁶, 1000) 里，toPrecision 在这里不写成指数）"""
    d = decimal.Decimal(float(x))
    e = d.adjusted()
    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)
    if q.adjusted() > e:
        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)
    return f'{q:f}'


def figure_fmt(x):
    """amFmt 的孪生：0 写成「0」，别的按 10 进制的 MB、GB、TB 取三位有效数字，数和单位之间是不断行的空格"""
    if _num(x) and x == 0:
        return '0'
    if not (_num(x) and 1e6 <= x < 999.5e12):
        raise ValueError(f'bytes are 0 or in [1e6, 999.5e12), got {_js(x)}')
    units = ((1e6, 'MB'), (1e9, 'GB'), (1e12, 'TB'))
    i = 2 if x >= 1e12 else 1 if x >= 1e9 else 0
    if i < 2 and float(_to_precision3(x / units[i][0])) >= 1000:
        i += 1
    return f'{_to_precision3(x / units[i][0])}\u00a0{units[i][1]}'


def figure_pct(r):
    """amPct 的孪生：三位有效数字的百分数；只收 [10⁻⁸, 1]（再小 toPrecision 就写成指数了）"""
    if not (_num(r) and 1e-8 <= r <= 1):
        raise ValueError(f'a ratio in [1e-8, 1], got {_js(r)}')
    return f'{_to_precision3(100 * r)}%'


def figure_readouts(si, ti, sp, sel, fa):
    """amReadouts 的孪生：当前设置和「什么都不开」（t = 1、三个开关都关）的每一项、每层、L 层，和当前是什么都不开的几成"""
    if not (_int(si) and 0 <= si <= 5):
        raise ValueError(f'the sequence switch is an integer in [0, 5], got {_js(si)}')
    if not (_int(ti) and 0 <= ti <= 3):
        raise ValueError(f'the TP switch is an integer in [0, 3], got {_js(ti)}')
    if not all(_num(x) and x in (0, 1) for x in (sp, sel, fa)):
        raise ValueError(f'the switches are 0 or 1, got {_js(sp)}, {_js(sel)}, {_js(fa)}')
    s, t = FIG_SEQS[int(si)], FIG_TPS[int(ti)]
    o = (sp == 1, sel == 1, fa == 1)
    now = figure_terms(s, t, *o)
    base = figure_terms(s, 1, False, False, False)
    layer = figure_layer(s, t, *o)
    layer0 = figure_layer(s, 1, False, False, False)
    out = {'s': _js(s), 't': _js(t)}
    out.update({k: figure_fmt(now[k]) for k in FIG_TERMS})
    out.update({f'{k}0': figure_fmt(base[k]) for k in FIG_TERMS})
    out.update({
        'layer': figure_fmt(layer),
        'layer0': figure_fmt(layer0),
        'ratio': figure_pct(layer / layer0),
        'model': figure_fmt(FIG_SHAPE['L'] * layer),
        'model0': figure_fmt(FIG_SHAPE['L'] * layer0),
    })
    return out
