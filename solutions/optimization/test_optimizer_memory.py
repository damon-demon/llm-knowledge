"""optimizer_memory.py 的测试：按块量化的误差和异常值、BF16 的舍入（拿 `torch` 2.12.0、2.15.0 的转换核对）和间隔、GaLore 的状态数、
图的字节账（和 src/lib/zero.ts 的 16 字节、src/lib/opt-memory.ts 的读数逐个对上）和计算题里的数。"""
import math
import os
import re

import numpy as np
import pytest
import torch

from optimizer_memory import (
    BF16_MAX,
    BLOCK,
    BYTES,
    DIM,
    FP32,
    OPTS,
    RANKS,
    _js,
    blockwise_quantize,
    bf16_round,
    bytes_per_param,
    dequantize,
    figure_fmt,
    figure_pct,
    figure_readouts,
    galore_state,
    state,
    total,
)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')


def test_blockwise_round_trip_stays_within_half_a_step_of_each_block():
    x = np.random.default_rng(0).standard_normal(10000) * np.repeat([1e-3, 1e-1, 1.0, 10.0, 1e-6], 2000)
    q, s = blockwise_quantize(x)
    # 10000 个数分成 5 块，最后一块 1808 个
    assert q.dtype == np.int8 and q.shape == (10000,) and s.shape == (5,)
    assert s.tolist() == [np.abs(x[i * BLOCK:(i + 1) * BLOCK]).max() for i in range(5)]
    y = dequantize(q, s)
    err = np.abs(y - x)
    step = np.repeat(s, BLOCK)[:10000] / 127
    # 每个数离它最近的整数不超过半格；除法和乘法各差一个 ulp，容差是缩放的 10⁻¹⁵，实测最大是半格的 0.99976 倍
    assert np.all(err <= step / 2 + 1e-15 * np.repeat(s, BLOCK)[:10000])
    assert (err / step).max() == pytest.approx(0.5, abs=1e-3)
    # 每块的绝对值最大值正好变成 ±127，还原以后一点不差
    for i in range(5):
        j = i * BLOCK + np.abs(x[i * BLOCK:(i + 1) * BLOCK]).argmax()
        assert abs(int(q[j])) == 127 and y[j] == x[j]


def test_an_outlier_only_moves_its_own_block():
    x = np.random.default_rng(1).standard_normal(4 * BLOCK)
    x2 = x.copy()
    x2[BLOCK + 5] = 1000.0
    q, s = blockwise_quantize(x)
    q2, s2 = blockwise_quantize(x2)
    # 别的三块一模一样，只有第 2 块的缩放变成 1000，它里面别的数几乎都量化成 0
    for i in (0, 2, 3):
        b = slice(i * BLOCK, (i + 1) * BLOCK)
        assert np.array_equal(q[b], q2[b]) and s[i] == s2[i]
    assert s2[1] == 1000.0
    others = np.delete(np.arange(BLOCK, 2 * BLOCK), 5)
    assert np.mean(q2[others] == 0) > 0.99
    # 整个张量只用一个缩放（块就是整个张量）时，异常值让每一块的误差都变大：几乎所有的数都量化成 0，平均误差是没有异常值时的 100 倍以上，实测约 108 倍
    e_block = np.abs(dequantize(q2, s2) - x2).mean()
    qa, sa = blockwise_quantize(x2, block=x2.size)
    e_tensor = np.abs(dequantize(qa, sa, block=x2.size) - x2).mean()
    assert sa.tolist() == [1000.0] and e_tensor > 100 * np.abs(dequantize(q, s) - x).mean()
    # 按块时只有第 2 块变差，整个张量的平均误差是只用一个缩放时的 1/3.9
    assert e_tensor > 3 * e_block


def test_zero_blocks_fewer_bits_shapes_and_the_bytes_of_the_state():
    # 全是 0 的块不除以它的缩放 0：0/0 的 NaN 转成 int8 碰巧也是 0，所以让浮点的异常直接报错
    with np.errstate(all='raise'):
        q, s = blockwise_quantize(np.zeros((3, 5)), block=4)
    assert q.tolist() == [0] * 15 and s.tolist() == [0.0] * 4
    assert dequantize(q, s, block=4).tolist() == [0.0] * 15
    # 4 bit 是 −7 到 7；二维的输入按行摊平
    q4, s4 = blockwise_quantize(np.array([[1.0, -0.5], [0.25, 0.0]]), block=2, bits=4)
    assert q4.tolist() == [7, -4, 7, 0] and s4.tolist() == [1.0, 0.25]
    # 还原也按 4 bit：除以 7 再乘回各块的缩放（和量化是同样的运算，逐位一样）
    assert dequantize(q4, s4, block=2, bits=4).tolist() == [1.0, -4 / 7, 0.25, 0.0]
    # n 个数存成 n 个字节加每块一个缩放（缩放按 FP32 存是本页的取法，论文没写）：2048 的倍数时每个数 1 + 4/2048 字节，m、v 两份共 2.00390625，正是图里 8-bit 那根条的状态
    n = 8 * BLOCK
    qn, sn = blockwise_quantize(np.random.default_rng(2).standard_normal(n))
    per = (qn.nbytes + sn.astype(np.float32).nbytes) / n
    assert per == 1 + 4 / 2048
    assert 2 * per == state(1, 1024) == 2.00390625


def test_quantize_guards():
    for bad in (0, -1, 2.5, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the block size must be a positive integer, got {re.escape(_js(bad))}$'):
            blockwise_quantize([1.0], block=bad)
    blockwise_quantize([1.0], block=1)
    for bad in (1, 9, 4.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^bits must be an integer in \[2, 8\], got {re.escape(_js(bad))}$'):
            blockwise_quantize([1.0], bits=bad)
    for ok in (2, 8, 8.0):
        blockwise_quantize([1.0], bits=ok)
    with pytest.raises(ValueError, match='^at least one value$'):
        blockwise_quantize([])
    for bad in (float('nan'), float('inf')):
        with pytest.raises(ValueError, match='^the values must be finite$'):
            blockwise_quantize([1.0, bad])
    q, s = blockwise_quantize(np.ones(5), block=2)
    with pytest.raises(ValueError, match=r'^one scale per block: 5 values in blocks of 2 need 3 scales, got 2$'):
        dequantize(q, s[:2], block=2)
    with pytest.raises(ValueError, match=r'^one scale per block: 5 values in blocks of 2 need 3 scales, got 4$'):
        dequantize(q, np.ones(4), block=2)
    dequantize(q, s, block=2)
    # dequantize 也查块大小和位数
    for bad in (0, 2.5, True):
        with pytest.raises(ValueError, match=rf'^the block size must be a positive integer, got {re.escape(_js(bad))}$'):
            dequantize(q, s, block=bad)
    for bad in (1, 9, np.True_):
        with pytest.raises(ValueError, match=rf'^bits must be an integer in \[2, 8\], got {re.escape(_js(bad))}$'):
            dequantize(q, s, block=2, bits=bad)


def test_bf16_round_is_torch_bfloat16_bit_for_bit():
    rng = np.random.default_rng(3)
    x = (rng.standard_normal(20000) * 10.0 ** rng.uniform(-30, 30, 20000)).astype(np.float32)
    # 正好在两个 BF16 中间的数（低 16 位是 0x8000）：就近偶数，一半往上、一半往下
    ties = ((rng.integers(0x00800000, 0x7F000000, 2000, dtype=np.uint32) & 0xFFFF0000) | 0x8000).view(np.float32)
    edge = np.array([0.0, -0.0, 1.0, 1 + 2**-8, 1 + 2**-8 + 2**-20, 1 - 2**-9, 1 - 2**-9 - 2**-20, 2**-126, 2**-140, -3.0e38], dtype=np.float32)
    for v in (x, ties, -ties, edge):
        want = torch.from_numpy(v).to(torch.bfloat16).to(torch.float32).numpy()
        assert np.array_equal(bf16_round(v).view(np.uint32), want.view(np.uint32))
    # 最大的 BF16 原样不动；float32 最大的数离它超过半个间隔，舍入以后是无穷大（torch 给 inf），这里报错
    assert bf16_round(np.float32(BF16_MAX)) == BF16_MAX
    assert torch.tensor(np.finfo(np.float32).max).to(torch.bfloat16).isinf()
    with pytest.raises(ValueError, match='^a value rounds past the largest BF16 number$'):
        bf16_round(np.finfo(np.float32).max)
    with pytest.raises(ValueError, match='^a value rounds past the largest BF16 number$'):
        bf16_round(-np.finfo(np.float32).max)
    with pytest.raises(ValueError, match='^the values must be finite$'):
        bf16_round([1.0, float('inf')])
    with pytest.raises(ValueError, match='^at least one value$'):
        bf16_round([])


def test_bf16_spacing_and_lost_updates_near_one():
    # 1 往上的下一个 BF16 是 1 + 2⁻⁷，往下是 1 − 2⁻⁸：8 位有效位（7 位存下来）
    assert bf16_round(np.float32(1 + 2**-7)) == 1 + 2**-7
    assert bf16_round(np.float32(1 + 2**-7 - 2**-20)) == 1 + 2**-7
    # 往上的更新小于 2⁻⁸（约 0.0039）就舍回 1，正好 2⁻⁸ 是中点、舍到偶数的 1；大一点就进到 1 + 2⁻⁷
    assert bf16_round(np.float32(1 + 2**-8)) == 1.0
    assert bf16_round(np.float32(1 + 2**-8 + 2**-20)) == 1 + 2**-7
    # 往下的更新小于 2⁻⁹（约 0.0020）就舍回 1
    assert bf16_round(np.float32(1 - 2**-9)) == 1.0
    assert bf16_round(np.float32(1 - 2**-9 - 2**-20)) == 1 - 2**-8
    # 学习率 10⁻³ 时 AdamW 一步最多约 10⁻³：在 1 附近往哪边都丢；3 × 10⁻³ 往上丢、往下变成 2⁻⁸ ≈ 0.0039
    assert bf16_round(np.float32(1 + 1e-3)) == 1.0 and bf16_round(np.float32(1 - 1e-3)) == 1.0
    assert bf16_round(np.float32(1 + 3e-3)) == 1.0 and bf16_round(np.float32(1 - 3e-3)) == 1 - 2**-8
    # 间隔在 2^e ≤ |w| < 2^(e+1) 里是 2^(e−7)，是 |w| 的 1/256 到 1/128：w 是 2 的幂时往上丢的门槛是 w/256（FP16 有 11 位有效位，1710.03740 v3 写的是 2048 倍）
    for w in (2.0**-10, 2.0**-3, 1.0, 64.0):
        assert bf16_round(np.float32(w + w / 256 * 0.99)) == w
        assert bf16_round(np.float32(w + w / 256 * 1.01)) == w + w / 128
    # 1000 步、每步 +10⁻³：直接在 BF16 里加，一步都没动；在 FP32 的主参数里加，到 2.000，每步再舍成 BF16 给前向用
    w_bf16, w_fp32 = np.float32(1.0), np.float32(1.0)
    for _ in range(1000):
        w_bf16 = bf16_round(w_bf16 + np.float32(1e-3))
        w_fp32 = w_fp32 + np.float32(1e-3)
    assert w_bf16 == 1.0
    # float32 加 1000 次的舍入误差约 10⁻⁵；容差 10⁻⁴，实测 4.7 × 10⁻⁵
    assert w_fp32 == pytest.approx(2.0, abs=1e-4)
    assert bf16_round(w_fp32) == 2.0
    # 小的权重没事：w = 0.01 附近间隔是 2⁻¹⁴ ≈ 6.1 × 10⁻⁵，10⁻³ 的更新留得下
    assert bf16_round(np.float32(0.01 + 1e-3)) != bf16_round(np.float32(0.01))


def test_galore_state_puts_the_projector_on_the_short_side():
    # 4096 × 4096、r = 1024：P 是 4096 × 1024，m、v 是 1024 × 4096，共 3 × 2²²；AdamW 的 m、v 是 2 × 4096²，GaLore 是它的 37.5%
    assert galore_state(4096, 4096, 1024) == 3 * 2**22
    assert galore_state(4096, 4096, 1024) / (2 * 4096**2) == 0.375
    # 长方形：4096 × 11008 时 d_out ≤ d_in，存 4096 × r 的 P 和 r × 11008 的 m、v；转置以后（d_out > d_in）投影成 GQ，Q 是 4096 × r，m、v 是 11008 × r，个数一样
    assert galore_state(4096, 11008, 1024) == 4096 * 1024 + 2 * 11008 * 1024 == 26738688
    assert galore_state(11008, 4096, 1024) == galore_state(4096, 11008, 1024)
    # 是 AdamW 的 m、v（2 × 4096 × 11008）的 29.7%；方阵上 r 到边长的 2/3 时和 AdamW 一样（3dr = 2d²）
    # 容差是四位小数的舍入，实测差 1.2 × 10⁻⁵
    assert galore_state(4096, 11008, 1024) / (2 * 4096 * 11008) == pytest.approx(0.2965, abs=1e-4)
    assert galore_state(3072, 3072, 2048) == 2 * 3072**2
    # 投影放在长的一边就不对了：4096 × 11008 时那样算是 11008r + 2 · 4096r，比论文的少
    assert galore_state(4096, 11008, 1024) != 11008 * 1024 + 2 * 4096 * 1024
    # 和 r 成正比；LoRA 的状态是 2·d_out·r + 2·d_in·r（同一张表 1，论文写成 2mr + 2nr），同一个 r 时比 GaLore 多 d_out·r
    for r in (8, 128, 512):
        assert galore_state(4096, 11008, 2 * r) == 2 * galore_state(4096, 11008, r)
        assert 2 * 4096 * r + 2 * 11008 * r - galore_state(4096, 11008, r) == 4096 * r
    for bad in (0, -1, 2.5, float('nan'), True, np.True_):
        for args, name in (((bad, 8, 1), 'd_out'), ((8, bad, 1), 'd_in'), ((8, 8, bad), 'r')):
            with pytest.raises(ValueError, match=rf'^{name} must be a positive integer, got {re.escape(_js(bad))}$'):
                galore_state(*args)
    with pytest.raises(ValueError, match=r'^the rank must be at most min\(d_out, d_in\) = 4, got 5$'):
        galore_state(4, 9, 5)
    assert galore_state(4, 9, 4) == 4 * 4 + 2 * 9 * 4


def test_bytes_per_param_is_zero_ts_and_the_figure():
    # src/lib/zero.ts 的 BYTES_PER_PARAM 就是这里的 BYTES：从那个文件里读出来，AdamW 的 16 字节就是它的合计
    src = open(os.path.join(ROOT, 'src', 'lib', 'zero.ts'), encoding='utf-8').read()
    m = re.search(r'BYTES_PER_PARAM: Readonly<Record<ZeroState, number>> = \{ param: (\d+), grad: (\d+), optim: (\d+) \}', src)
    assert m and tuple(map(int, m.groups())) == (BYTES['param'], BYTES['grad'], BYTES['optim'])
    assert FP32 == 4 and DIM == 4096 and BLOCK == 2048
    assert total(0, 0, 1024) == sum(BYTES.values()) == 16
    row = lambda o, w, r: ' '.join(_js(bytes_per_param(o, w, r)[k]) for k in ('param', 'grad', 'master', 'm', 'v', 'extra'))  # noqa: E731
    assert [row(o, 0, 1024) for o in range(6)] == ['2 2 4 4 4 0', '2 2 4 1 1 0.00390625', '2 2 4 1 1 1', '2 2 4 4 0 0', '2 2 4 0 0.001953125 0', '2 2 4 0 0 0']
    assert [total(o, 0, 1024) for o in range(6)] == [16, 10.00390625, 11, 12, 8.001953125, 8]
    assert [total(o, 1, 1024) for o in range(6)] == [12, 6.00390625, 7, 8, 4.001953125, 4]
    assert [state(2, r) for r in RANKS] == [0.375, 0.75, 1.5, 3, 6]
    # GaLore 那根条的状态（每个参数）就是 galore_state 除以参数个数再乘 4 字节
    for r in RANKS:
        assert state(2, r) == 4 * galore_state(DIM, DIM, r) / DIM**2
    assert OPTS == ('AdamW', '8-bit AdamW', 'GaLore', 'Lion / Muon', 'Adafactor', 'SGD')


def test_figure_twins_match_the_typescript_readouts_with_the_same_guards():
    assert figure_readouts(0, 1024) == {'master': 'FP32，4\u00a0字节', 'adamw': '16\u00a0字节', 'fp32': '4\u00a0字节', 'int8': '1\u00a0字节', 'scale': '0.004\u00a0字节', 'r': '1024', 'each': '1\u00a0字节', 'ratio': '37.5%', 'totals': ['16', '10.004', '11', '12', '8.002', '8']}
    assert figure_readouts(1, 128) == {'master': '不存', 'adamw': '12\u00a0字节', 'fp32': '4\u00a0字节', 'int8': '1\u00a0字节', 'scale': '0.004\u00a0字节', 'r': '128', 'each': '0.125\u00a0字节', 'ratio': '4.6875%', 'totals': ['12', '6.004', '4.375', '8', '4.002', '4']}
    line = lambda w: ' '.join(f'{figure_readouts(w, r)["each"]}/{figure_readouts(w, r)["ratio"]}/{figure_readouts(w, r)["totals"][2]}' for r in RANKS)  # noqa: E731
    assert line(0) == '0.125\u00a0字节/4.6875%/8.375 0.25\u00a0字节/9.375%/8.75 0.5\u00a0字节/18.75%/9.5 1\u00a0字节/37.5%/11 2\u00a0字节/75%/14'
    assert line(1) == '0.125\u00a0字节/4.6875%/4.375 0.25\u00a0字节/9.375%/4.75 0.5\u00a0字节/18.75%/5.5 1\u00a0字节/37.5%/7 2\u00a0字节/75%/10'
    # 每个读数在每个设定上都离进位的中点远：字节乘 1000 要么是整数（精确），要么离 .5 在末位的 0.4 以外（最近的是 10.00390625 的 0.40625）；比例乘 10⁶ 是整数
    for w in (0, 1):
        for r in RANKS:
            for x in [v for o in range(6) for v in (total(o, w, r), *bytes_per_param(o, w, r).values())]:
                f = x * 1000 - math.floor(x * 1000)
                assert f == 0 or abs(f - 0.5) > 0.4, x
            assert (state(2, r) / state(0, r) * 10**6).is_integer()
    # 写法和 omFmt、omPct 一样：toFixed 在两边一样近时取大的（0.0625、2.0625 是精确的中点，取 0.063、2.063）
    assert [figure_fmt(x) for x in (16, 10.00390625, 8.001953125, 0.00390625, 0.001953125, 8.375, 0.125, 0, 0.0625, 2.0625)] == ['16', '10.004', '8.002', '0.004', '0.002', '8.375', '0.125', '0', '0.063', '2.063']
    assert [figure_pct(x) for x in (0, 0.046875, 0.09375, 0.1875, 0.375, 0.75, 1)] == ['0%', '4.6875%', '9.375%', '18.75%', '37.5%', '75%', '100%']
    # 守卫和 src/lib/opt-memory.ts 一样，数照 TypeScript 的 String 打印；开关和 r 接受 1.0、1024.0
    assert figure_readouts(1.0, 1024.0) == figure_readouts(1, 1024)
    for bad in (-1, 6, 2.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the optimizer index is an integer in \[0, 5\], got {re.escape(_js(bad))}$'):
            bytes_per_param(bad, 0, 1024)
    for ok in (0, 5):
        bytes_per_param(ok, 0, 1024)
    for bad in (-1, 2, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the master switch is 0 or 1, got {re.escape(_js(bad))}$'):
            figure_readouts(bad, 1024)
    for bad in (64, 127, 129, 4096, 1000, float('nan'), np.True_):
        with pytest.raises(ValueError, match=rf'^the rank is one of 128, 256, 512, 1024, 2048, got {re.escape(_js(bad))}$'):
            bytes_per_param(0, 0, bad)
    for ok in (128, 2048):
        bytes_per_param(2, 1, ok)
    for bad in (-1e-9, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=rf'^a non-negative finite number of bytes, got {re.escape(_js(bad))}$'):
            figure_fmt(bad)
        with pytest.raises(ValueError, match=rf'^a non-negative finite ratio, got {re.escape(_js(bad))}$'):
            figure_pct(bad)


def test_the_calc_answer_numbers():
    gb = lambda o, w: 7e9 * total(o, w, 1024) / 1e9  # noqa: E731
    # 7B、1 GB 按 10⁹ 字节：AdamW 112 GB（zero-fsdp 的计算题也是 112）、Lion / Muon 84、8-bit AdamW 70.03、Adafactor 56.01、SGD 56
    assert [round(gb(o, 0), 2) for o in (0, 3, 1, 4, 5)] == [112, 84, 70.03, 56.01, 56]
    # 不存主参数：84、56、42.03、28.01、28
    assert [round(gb(o, 1), 2) for o in (0, 3, 1, 4, 5)] == [84, 56, 42.03, 28.01, 28]
    # 光是优化器状态（不含主参数）：AdamW 56 GB，8-bit 14.03 GB，Lion / Muon 28 GB
    assert [round(7 * state(o, 1024), 2) for o in (0, 1, 3)] == [56, 14.03, 28]
    # 8-bit 的状态是 AdamW 的 25.05%，缩放只占 8-bit 状态的 0.2%；两个容差都是写出来的位数的舍入，实测差 1.2 × 10⁻⁵ 和 6.8 × 10⁻⁷
    assert state(1, 1024) / state(0, 1024) == pytest.approx(0.2505, abs=1e-4)
    assert bytes_per_param(1, 0, 1024)['extra'] / state(1, 1024) == pytest.approx(0.00195, abs=1e-5)
    # 80 GB 的卡：AdamW 加 FP32 主参数时 16 字节，80 GB 最多放 50 亿个参数的模型状态（激活值另算）
    assert 80e9 / total(0, 0, 1024) == 5e9
