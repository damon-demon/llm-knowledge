"""并行策略怎么定（parallelism-planning 的解法）：一个配置 (t, p, N_DP) 可不可行（feasible），每张卡的模型状态（model_state_bytes，ZeRO 0 到 3）和激活
（layer_activation_bytes、first_stage_layers），bubble 占一步的比例（bubble_share），重算让 HFU 比 MFU 高多少（hfu_over_mfu），一步的时间怎样分（step_shares，示意），
每个 token 的训练 FLOPs 和由吞吐算的 MFU（train_flops_per_token、mfu），一步的通信（comm_bytes），最后把这些拼起来列出放得下的配置（fitting_configs）。
纯 Python，能精确的地方都用 fractions.Fraction；不建进程组，不用网络。
字节按 BF16 的参数、梯度（各 2 字节）和混合精度 Adam 的优化器状态（FP32 的主参数和两个矩，12 字节）算，1 GB 是 10⁹ 字节；
激活按 2205.05198 v1 §4 的账（activation-recompute 那一页的式子），t > 1 时开序列并行（t = 1 时开不开一样）。
文件后面是图的孪生 figure_*：和 src/lib/parallel-plan.ts 的读数逐个对上，守卫和错误信息一样（照 TypeScript 的浮点运算顺序算）。
"""
import decimal
import math
import numbers
from fractions import Fraction


def _num(x):
    """和 TypeScript 的 number 对应：int、float、Fraction 都算，bool 不算"""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _js(x):
    """按 TypeScript 的 String(x) 打印（NaN、Infinity、2 而不是 2.0、true、字符串原样），错误信息和 src/lib/parallel-plan.ts 的一样"""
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


def _check_zero(zero):
    if not (_num(zero) and zero in (0, 1, 2, 3)):
        raise ValueError(f'the ZeRO stage is 0, 1, 2 or 3, got {_js(zero)}')


def _check_recompute(recompute):
    if not (isinstance(recompute, str) and recompute in RECOMPUTES):
        raise ValueError(f'the recompute mode is none, sel or full, got {_js(recompute)}')


# 守卫里每个参数的名字（错误信息用）
NAMES = {
    'gpus': 'the number of GPUs', 'psi': 'the number of parameters', 's': 'the sequence length s',
    'b': 'the micro-batch size b', 'h': 'the hidden size h', 'a': 'the number of heads a',
    'L': 'the number of layers L', 'batch': 'the global batch', 't': 'the tensor-parallel degree t',
    'p': 'the number of stages p', 'n_dp': 'the data-parallel degree N_DP', 'm': 'the number of micro-batches m',
    'v': 'the number of chunks v', 'nbytes': 'the bytes per element', 'gpus_per_node': 'the GPUs per node',
}


def _check_pos_ints(**xs):
    for key, x in xs.items():
        _check_pos_int(NAMES[key], x)


def _check_pos_real(name, x):
    if not (_num(x) and 0 < x < math.inf):
        raise ValueError(f'{name} must be a positive finite number, got {_js(x)}')


def _check_pmv(p, m, v):
    _check_pos_ints(p=p, m=m, v=v)
    if v > 1 and m % p != 0:
        raise ValueError(f'the interleaved schedule needs m to be a multiple of p, got m = {_js(m)}, p = {_js(p)}')


# 每个参数的字节：BF16 的参数和梯度各 2，优化器状态 12（和 src/lib/zero.ts 的 BYTES_PER_PARAM 一样）
BYTES = {'param': 2, 'grad': 2, 'optim': 12}
# ZeRO 从第几级起切这种状态：ZeRO-1 切优化器状态，ZeRO-2 再切梯度，ZeRO-3 再切参数（和 src/lib/zero.ts 的 isSharded 一样）
SHARDED_FROM = {'optim': 1, 'grad': 2, 'param': 3}
RECOMPUTES = ('none', 'sel', 'full')


# @region:main
def feasible(gpus, t, p, n_dp, a, h, L, batch, b=1):
    # @step:1 可行的配置要 t 整除头数 a 和 MLP 的 4h，p 整除层数 L，N_DP·b 整除全局 batch，t·p·N_DP 正好是卡数
    _check_pos_ints(gpus=gpus, t=t, p=p, n_dp=n_dp, a=a, h=h, L=L, batch=batch, b=b)
    tp_ok = a % t == 0 and 4 * h % t == 0
    return tp_ok and L % p == 0 and batch % (n_dp * b) == 0 and t * p * n_dp == gpus


def model_state_bytes(psi, t, p, n_dp, zero):
    # @step:2 每张卡存 Ψ/(tp) 个参数的状态，ZeRO 切的那几种再在 N_DP 张卡之间切
    _check_pos_ints(psi=psi, t=t, p=p, n_dp=n_dp)
    _check_zero(zero)
    share = Fraction(psi, t * p)
    param = BYTES['param'] * share / (n_dp if zero >= 3 else 1)  # @hl:param
    grad = BYTES['grad'] * share / (n_dp if zero >= 2 else 1)  # @hl:grad
    optim = BYTES['optim'] * share / (n_dp if zero >= 1 else 1)  # @hl:optim
    return {'param': param, 'grad': grad, 'optim': optim}


def layer_activation_bytes(s, b, h, a, t=1, recompute='none'):
    # @step:3 一层存下的激活，t > 1 时开序列并行，34sbh 和 5as²b 都除以 t；整层重算每层只存输入 2sbh，不除以 t
    _check_pos_ints(s=s, b=b, h=h, a=a, t=t)
    _check_recompute(recompute)
    if recompute == 'full':
        return Fraction(2 * s * b * h)
    # ⚠️ 5as²b 是分数和 softmax 那一段，和 s² 成正比；选择性重算不存它，反向时再算
    score = 5 * a * s * s * b if recompute == 'none' else 0
    return Fraction(34 * s * b * h + score, t)  # @hl:act


def first_stage_layers(L, p, m, v=1):
    # @step:4 第一级存几层的激活，1F1B 是 min(m, p) 个 micro-batch、每个 L/p 层，交错时 min(vm, vp + p − 1) 个 chunk、每个 L/(pv) 层
    _check_pos_ints(L=L)
    _check_pmv(p, m, v)
    if L % (p * v) != 0:
        pv = _js(p * v)
        raise ValueError(f'p·v must divide the layers, got L = {_js(L)}, p·v = {pv}')
    if v == 1:
        return Fraction(min(m, p) * L, p)
    return Fraction(min(v * m, v * p + p - 1) * L, p * v)


def bubble_share(p, m, v=1):
    # @step:5 bubble 占一步的比例，1F1B 是 (p − 1)/(m + p − 1)，交错 v 个 chunk 时是 (p − 1)/(vm + p − 1)
    _check_pmv(p, m, v)
    return Fraction(p - 1, v * m + p - 1)  # @hl:bubble


def hfu_over_mfu(s, h, recompute):
    # @step:6 HFU/MFU，选择性重算每层每个 micro-batch 多算 QKᵀ 和乘上 V 的前向 4bs²h 次（2205.05198 v1 附录 A 的正文，去掉词表那一项；它的式 8 多算成 12bs²h），整层重算多一遍前向
    _check_pos_ints(s=s, h=h)
    _check_recompute(recompute)
    if recompute == 'sel':
        return (1 + Fraction(2 * s, 9 * h)) / (1 + Fraction(s, 6 * h))  # @hl:recomp
    return Fraction(4, 3) if recompute == 'full' else Fraction(1)


def step_shares(p, m, s, h, recompute, v=1):
    # @step:7 一步的时间（示意）只扣 bubble 和重算，剩下的是 MFU 的上限；没算通信和掉队
    bubble = bubble_share(p, m, v)
    compute = (1 - bubble) / hfu_over_mfu(s, h, recompute)  # @hl:compute
    return {'compute': compute, 'recomp': 1 - bubble - compute, 'bubble': bubble}


def train_flops_per_token(psi, L, s, h):
    # @step:8 每个 token 的训练 FLOPs，矩阵乘 6Ψ，加上 attention 的 QKᵀ 和 AV 的 12Lsh（按完整的 s × s 算）
    _check_pos_ints(psi=psi, L=L, s=s, h=h)
    return 6 * psi + 12 * L * s * h


def mfu(flops_per_token, tokens_per_second, gpus, peak):
    # @step:9 MFU 是模型 FLOPs 的吞吐除以所有卡的峰值，重算多做的 FLOPs 不算
    _check_pos_real('the FLOPs per token', flops_per_token)
    _check_pos_real('the tokens per second', tokens_per_second)
    _check_pos_ints(gpus=gpus)
    _check_pos_real('the peak FLOPs per second', peak)
    achieved = Fraction(flops_per_token) * Fraction(tokens_per_second)
    return achieved / (gpus * Fraction(peak))


def comm_bytes(psi, s, b, h, L, t, p, n_dp, m, zero, recompute='none', nbytes=2):
    # @step:10 一步里每张卡发的字节，ring 的 (N − 1)/N 都算上；流水线是相邻两级之间一个方向的
    _check_pos_ints(psi=psi, s=s, b=b, h=h, L=L, t=t, p=p, n_dp=n_dp, m=m, nbytes=nbytes)
    _check_zero(zero)
    _check_recompute(recompute)
    bsh = b * s * h
    # 张量并行每层每个 micro-batch 4 次 all-reduce（整层重算 6 次），每次发 2(t − 1)/t·bsh 个元素
    calls = 6 if recompute == 'full' else 4
    tp = m * Fraction(L, p) * calls * Fraction(2 * (t - 1), t) * bsh * nbytes  # @hl:tp
    # 数据并行在 Ψ/(tp) 个参数上：DDP、ZeRO-1 一步一次，ZeRO-2、ZeRO-3 每个 micro-batch 都通信
    times = 2 if zero <= 1 else (m + 1 if zero == 2 else 3 * m)
    dp = times * Fraction(n_dp - 1, n_dp) * Fraction(psi, t * p) * nbytes  # @hl:dp
    # 流水线每个 micro-batch 传 bsh 个元素，开张量并行时每张卡只传 1/t
    pp = m * Fraction(bsh, t) * nbytes if p > 1 else Fraction(0)  # @hl:pp
    return {'tp': tp, 'dp': dp, 'pp': pp}


def fitting_configs(gpus, psi, s, b, h, a, L, batch, hbm, zero, recompute,
                    gpus_per_node=8):
    # @step:11 列出放得下的配置，t 不超过一个节点的卡数，每张卡的显存是模型状态加 1F1B 第一级的激活
    _check_pos_ints(gpus_per_node=gpus_per_node)
    _check_pos_real('the memory per GPU', hbm)
    out = []
    for t in range(1, gpus_per_node + 1):
        for p in range(1, L + 1):
            n_dp = gpus // (t * p)
            if n_dp * t * p != gpus or not feasible(gpus, t, p, n_dp, a, h, L, batch, b):
                continue
            m = batch // (n_dp * b)
            layers = first_stage_layers(L, p, m)
            act = layers * layer_activation_bytes(s, b, h, a, t, recompute)
            total = sum(model_state_bytes(psi, t, p, n_dp, zero).values()) + act
            # 💡 这里只看放不放得下；放得下的几种还要比 bubble 和通信，见 bubble_share 和 comm_bytes
            if total <= hbm:
                out.append((t, p, n_dp, total))
    return out
# @endregion


# 图的设定和孪生：和 src/lib/parallel-plan.ts 一样
FIG_PSI = 70_000_000_000
FIG_SHAPE = {'h': 8192, 'a': 64, 'L': 80, 's': 4096, 'b': 1}
FIG_GPUS = 64
FIG_BATCH = 256
FIG_HBM = 80e9
FIG_CONFIGS = ((1, 1, 64), (8, 1, 8), (4, 2, 8), (1, 8, 8), (8, 8, 1))
FIG_ZERO_NAMES = ('DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3')
FIG_RECOMPS = ('none', 'sel', 'full')
FIG_RECOMP_NAMES = {'none': '不重算', 'sel': '选择性重算', 'full': '整层重算'}
FIG_INIT = {'c': 1, 'z': 1, 'r': 1}


def _pos_int_js(x):
    """Number.isInteger(x) && x > 0"""
    return _int(x) and x > 0


def figure_check_config(t, p, n):
    """ppCheckConfig 的孪生：按这个顺序查"""
    if not all(_pos_int_js(x) for x in (t, p, n)):
        raise ValueError(f'the parallel degrees t, p, N_DP must be positive integers, got {_js(t)}, {_js(p)}, {_js(n)}')
    a, L, b = FIG_SHAPE['a'], FIG_SHAPE['L'], FIG_SHAPE['b']
    if a % t != 0:
        raise ValueError(f't must divide the heads a = {a}, got t = {_js(t)}')
    if L % p != 0:
        raise ValueError(f'p must divide the layers L = {L}, got p = {_js(p)}')
    if FIG_BATCH % (n * b) != 0:
        raise ValueError(f'N_DP·b must divide the global batch {FIG_BATCH}, got N_DP = {_js(n)}')
    if t * p * n != FIG_GPUS:
        raise ValueError(f't·p·N_DP must be the {FIG_GPUS} GPUs, got {_js(t)}·{_js(p)}·{_js(n)} = {_js(t * p * n)}')


def figure_micro_batches(t, p, n):
    figure_check_config(t, p, n)
    return FIG_BATCH / (n * FIG_SHAPE['b'])


def _figure_check_recomp(r):
    if r not in FIG_RECOMPS:
        raise ValueError(f'the recompute mode is none, sel or full, got {_js(r)}')


def figure_layer_act_at(h, a, s, b, t, r):
    """ppLayerActAt 的孪生"""
    if not all(_pos_int_js(x) for x in (h, a, s, b)):
        raise ValueError(f'the shape h, a, s, b must be positive integers, got {_js(h)}, {_js(a)}, {_js(s)}, {_js(b)}')
    if not _pos_int_js(t):
        raise ValueError(f'the tensor-parallel degree must be a positive integer, got {_js(t)}')
    _figure_check_recomp(r)
    sbh = s * b * h
    if r == 'full':
        return 2 * sbh
    return (34 * sbh + (5 * a * s * s * b if r == 'none' else 0)) / t


def figure_layer_act(t, r):
    sh = FIG_SHAPE
    return figure_layer_act_at(sh['h'], sh['a'], sh['s'], sh['b'], t, r)


def figure_first_stage_layers(p, m):
    """ppFirstStageLayers 的孪生"""
    L = FIG_SHAPE['L']
    if not _pos_int_js(p) or L % p != 0:
        raise ValueError(f'p must divide the layers L = {L}, got p = {_js(p)}')
    if not _pos_int_js(m):
        raise ValueError(f'the number of micro-batches m must be a positive integer, got {_js(m)}')
    return (L / p) * min(m, p)


def _figure_check_zero(z):
    if not (_num(z) and z in (0, 1, 2, 3)):
        raise ValueError(f'the ZeRO stage is 0, 1, 2 or 3, got {_js(z)}')


def figure_state(z, t, p, n):
    """ppState 的孪生"""
    _figure_check_zero(z)
    figure_check_config(t, p, n)
    g = FIG_PSI / (t * p)
    return {st: (BYTES[st] * g) / (n if z >= SHARDED_FROM[st] else 1) for st in ('param', 'grad', 'optim')}


def figure_memory(t, p, n, z, r):
    st = figure_state(z, t, p, n)
    act = figure_first_stage_layers(p, figure_micro_batches(t, p, n)) * figure_layer_act(t, r)
    return {**st, 'act': act, 'total': st['param'] + st['grad'] + st['optim'] + act}


def figure_ratio(r):
    _figure_check_recomp(r)
    s, h = FIG_SHAPE['s'], FIG_SHAPE['h']
    if r == 'none':
        return 1
    if r == 'sel':
        return (1 + (2 * s) / (9 * h)) / (1 + s / (6 * h))
    return 4 / 3


def figure_bubble(p, m):
    if not _pos_int_js(p):
        raise ValueError(f'the number of stages p must be a positive integer, got {_js(p)}')
    if not _pos_int_js(m):
        raise ValueError(f'the number of micro-batches m must be a positive integer, got {_js(m)}')
    return (p - 1) / (m + p - 1)


def figure_time(t, p, n, r):
    bubble = figure_bubble(p, figure_micro_batches(t, p, n))
    compute = (1 - bubble) / figure_ratio(r)
    return {'compute': compute, 'recomp': 1 - bubble - compute, 'bubble': bubble}


def figure_comm(t, p, n, z, r):
    _figure_check_zero(z)
    _figure_check_recomp(r)
    m = figure_micro_batches(t, p, n)
    s, b, h, L = FIG_SHAPE['s'], FIG_SHAPE['b'], FIG_SHAPE['h'], FIG_SHAPE['L']
    bsh = b * s * h
    tp = m * (L / p) * (6 if r == 'full' else 4) * ((2 * (t - 1)) / t) * bsh * 2
    times = 2 if z <= 1 else (m + 1 if z == 2 else 3 * m)
    dp = times * ((n - 1) / n) * (FIG_PSI / (t * p)) * 2
    pp = ((m * bsh) / t) * 2 if p > 1 else 0
    return {'tp': tp, 'dp': dp, 'pp': pp}


def _to_precision3(x):
    """ECMAScript 的 toPrecision(3)：按 x 的精确值取三位有效数字，正好在中点时取大的；进位到 10 的下一个幂时少留一位小数（只用在 [10⁻⁶, 1000) 里，toPrecision 在这里不写成指数；进位到 1000 的由调用者换单位）"""
    d = decimal.Decimal(float(x))
    e = d.adjusted()
    q = d.quantize(decimal.Decimal(1).scaleb(e - 2), rounding=decimal.ROUND_HALF_UP)
    if q.adjusted() > e:
        q = d.quantize(decimal.Decimal(1).scaleb(e - 1), rounding=decimal.ROUND_HALF_UP)
    return f'{q:f}'


def figure_fmt(x):
    """ppFmt 的孪生：0 写成「0」，别的按 10 进制的 MB、GB、TB 取三位有效数字，数和单位之间是不断行的空格；只收 0 和 [10⁶, 999.5 × 10¹²)"""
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
    """ppPct 的孪生：0 写成「0」，别的是三位有效数字的百分数；只收 0 和 [10⁻⁸, 1]"""
    if _num(r) and r == 0:
        return '0'
    if not (_num(r) and 1e-8 <= r <= 1):
        raise ValueError(f'a share is 0 or in [1e-8, 1], got {_js(r)}')
    return f'{_to_precision3(100 * r)}%'


def figure_readouts(ci, z, ri):
    """ppReadouts 的孪生：三个滑块的档（配置、ZeRO、重算的序号）"""
    if not (_int(ci) and 0 <= ci < len(FIG_CONFIGS)):
        raise ValueError(f'the configuration switch is an integer in [0, {len(FIG_CONFIGS) - 1}], got {_js(ci)}')
    if not (_int(z) and 0 <= z < len(FIG_ZERO_NAMES)):
        raise ValueError(f'the ZeRO switch is an integer in [0, 3], got {_js(z)}')
    if not (_int(ri) and 0 <= ri < len(FIG_RECOMPS)):
        raise ValueError(f'the recompute switch is an integer in [0, 2], got {_js(ri)}')
    ci, z, ri = int(ci), int(z), int(ri)
    t, p, n = FIG_CONFIGS[ci]
    r = FIG_RECOMPS[ri]
    mem = figure_memory(t, p, n, z, r)
    time = figure_time(t, p, n, r)
    comm = figure_comm(t, p, n, z, r)
    return {
        'cfg': f'{t} × {p} × {n}',
        'm': _js(figure_micro_batches(t, p, n)),
        'zero': FIG_ZERO_NAMES[z],
        're': FIG_RECOMP_NAMES[r],
        **{k: figure_fmt(mem[k]) for k in ('param', 'grad', 'optim', 'act', 'total')},
        'fit': '放得下' if mem['total'] <= FIG_HBM else '放不下',
        **{k: figure_pct(time[k]) for k in ('bubble', 'recomp', 'compute')},
        **{k: figure_fmt(comm[k]) for k in ('tp', 'dp', 'pp')},
    }
