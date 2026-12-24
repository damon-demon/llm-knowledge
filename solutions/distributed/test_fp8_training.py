"""fp8_training.py 的测试：e4m3 落在 E4M3 的 127 个非负有限值上（恰在中间取尾数偶的一边，超过 448 截到 448），和 torch 2.12.0、2.15.0 先截到 ±448
再转 float8_e4m3fn 的结果逐个相同（输入先转成 float32，因为两个版本把 float64 都先舍入到 float32 再转，会舍入两次）；不截断、float64 和 float8_e8m0fnu
在两个版本上的转换只读出来记下，不依赖；scale γ = amax/448，微缩放的 scale 是 amax/448 向上取的 2 的幂（2^−127 到 2^127）；
四种粒度逐块（边上的块小一些）和测试里按下标另算的一样；图的数据上从 100 倍起误差和变成 0 的个数都是逐张量 > 128×128 > 1×128 > 微缩放；
fp8_matmul 在网格上的整数数据（形状 5 × 300 乘 300 × 200、1 × 1 乘 1 × 1、3 × 128 乘 128 × 128 和 2 × 129 乘 129 × 257）上和 x @ w 一样，任意数据上和测试里逐元素写的一遍逐位相同；
delayed scaling 的历史窗口的两端，amax 突然变大时 delayed scaling 截掉、current scaling 不截；计算题、「手撕」答案里的代码；
solutions/inference/activation_fp8_fp4.py 的 fake_quant_fp8 和 solutions/rl-basics/mulberry32.py 按文件路径载入对照；守卫的两侧，不改调用者的输入；
图的孪生和 src/lib/fp8-scaling.ts、tests/unit/fp8-scaling.test.tsx 的读数逐个对上，守卫和错误信息一样。不建进程组，不开 socket，不写文件。"""
import ast
import importlib.util
import math
import operator
import os
import re
import textwrap

import numpy as np
import pytest
import torch

import fp8_training as f8
from fp8_training import (
    E4M3_MAX,
    FIG_FS,
    GRANS,
    _js,
    _prec3,
    block_shape,
    current_scales,
    delayed_scales,
    dequant,
    e4m3,
    figure_base,
    figure_frac,
    figure_int,
    figure_matrix,
    figure_p3,
    figure_pct,
    figure_readouts,
    figure_stats,
    fp8_matmul,
    mx_scale,
    quant_fp8,
    scale_of,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TORCH = torch.__version__.split('+')[0]
BAD_INTS = (0, -1, 1.5, float('nan'), float('inf'), True, np.True_, '2')
BAD_AMAX = (-1e-300, -1, float('nan'), float('inf'), float('-inf'), True, '1')


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        return f.read()


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def grid():
    """E4M3 的 127 个非负有限值，按编码排（编码 = 指数位 · 8 + 尾数位，127 是 NaN）"""
    out = []
    for code in range(127):
        e, m = divmod(code, 8)
        out.append(m * 2.0 ** -9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))
    return np.array(out)


def torch_e4m3(v):
    """torch 的转换：先转成 float32，截到 ±448，再转 float8_e4m3fn、转回来（两个版本一样）"""
    t = torch.tensor(np.asarray(v, dtype=np.float32))
    return t.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).double().numpy()


def test_e4m3_rounds_to_the_grid_ties_to_even_and_saturates():
    g = grid()
    assert g[-1] == 448 and g[8] == 2 ** -6 and g[1] == 2 ** -9 and len(set(g)) == 127 and (np.diff(g) > 0).all()
    assert np.array_equal(e4m3(g), g) and np.array_equal(e4m3(-g), -g)
    mid = (g[:-1] + g[1:]) / 2
    # 恰在中间：取编码为偶数（尾数位为偶）的一边；稍大稍小各取近的一边
    even = np.where(np.arange(126) % 2 == 0, g[:-1], g[1:])
    assert np.array_equal(e4m3(mid), even) and np.array_equal(e4m3(-mid), -even)
    assert np.array_equal(e4m3(mid * (1 - 2 ** -40)), g[:-1]) and np.array_equal(e4m3(mid * (1 + 2 ** -40)), g[1:])
    assert e4m3(2 ** -10) == 0 and e4m3(1.5 * 2 ** -9) == 2 ** -8 and e4m3(3 * 2 ** -11) == 2 ** -9 and e4m3(0.3) == 0.3125
    # 超过 448 的截到 448，464 恰在 448 和（表示不了的）480 中间也取 448；无穷也截到 ±448
    assert e4m3([449, 464, 465, 480, 1e6, math.inf, -500, -math.inf]).tolist() == [448] * 6 + [-448] * 2
    assert math.copysign(1, e4m3(-2 ** -11)) == -1 and e4m3(0) == 0
    # src/lib/low-bit.ts 的单元测试里 e4m3 的每一条
    unit = _read('tests/unit/low-bit.test.tsx')
    cases = re.findall(r'expect\(e4m3\(([^()]*)\)\)\.toBe\(([^()]*)\);', unit)
    assert len(cases) == 15

    def ev(s):
        ops = {ast.Pow: operator.pow, ast.Mult: operator.mul, ast.Sub: operator.sub, ast.Add: operator.add}

        def go(n):
            if isinstance(n, ast.Constant):
                return n.value
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                return -go(n.operand)
            return ops[type(n.op)](go(n.left), go(n.right))

        return go(ast.parse(s, mode='eval').body)

    for a, b in cases:
        assert e4m3(ev(a)) == ev(b), a


def test_e4m3_equals_the_clipped_torch_cast_on_both_versions():
    g = grid()
    mid = (g[:-1] + g[1:]) / 2
    rng = np.random.default_rng(0)
    rand = rng.standard_normal(20000) * 2.0 ** rng.integers(-14, 12, 20000)
    # 中点两边相邻的 float32（在 float64 里取 nextafter 再转 float32 会落回中点）
    m32 = mid.astype(np.float32)
    below, above = np.nextafter(m32, np.float32(0)), np.nextafter(m32, np.float32(1e9))
    assert (below < m32).all() and (above > m32).all()
    for v in (g, -g, mid, -mid, below, above, rand, [480, 1e30, -1e30, 0.0]):
        v32 = np.asarray(v, dtype=np.float32).astype(np.float64)
        got, want = e4m3(v32), torch_e4m3(v32)
        assert not np.isnan(want).any()
        assert np.array_equal(got, want)


def test_torch_unclipped_double_rounded_and_e8m0_casts_are_only_read():
    big = torch.tensor([465.0, 480.0, 1e4, math.inf, -500.0])
    raw = big.to(torch.float8_e4m3fn).float().tolist()
    if TORCH == '2.12.0':
        assert all(math.isnan(v) for v in raw)
    else:
        assert TORCH == '2.15.0' and raw == [448, 448, 448, 448, -448]
    # float64 先舍入到 float32：1.0625 + 2^−30 在 float32 里就是 1.0625，恰在 1 和 1.125 中间，取 1；精确舍入是 1.125
    v = 1.0625 + 2 ** -30
    assert torch.tensor([v], dtype=torch.float64).to(torch.float8_e4m3fn).double().item() == 1.0
    assert e4m3(v) == 1.125 and e4m3(np.float32(v)) == 1.0
    # E5M2 超过 57344 变成无穷，不截
    assert torch.tensor([61440.0]).to(torch.float8_e5m2).float().item() == math.inf
    # float8_e8m0fnu 就近取 2 的幂（1.5·2^e 起往上取）、丢掉符号、0 变成 2^−127；微缩放要的是向上取，所以自己算指数
    e8 = torch.tensor([3.0, 0.75, 1.4999, -3.0, 0.0, 300 / 448]).to(torch.float8_e8m0fnu).float().tolist()
    assert e8 == [4, 1, 1, 4, 2 ** -127, 0.5]
    assert mx_scale(300) == 1.0 and 300 / 0.5 > E4M3_MAX


def test_block_shapes_and_their_guards():
    assert [block_shape(g, 300, 290) for g in GRANS] == [(300, 290), (1, 128), (128, 128), (1, 32)]
    assert block_shape('tensor', 1, 1) == (1, 1)
    for g in ('row', 'TILE', None, 1, np.array('tile')):  # 0 维数组和 'tile' 相等，但不是字符串
        with pytest.raises(ValueError, match=re.escape(f'the granularity is tensor, tile, block or mx, got {_js(g)}')):
            block_shape(g, 2, 2)
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=re.escape(f'the shape must be positive integers, got {_js(bad)} × 1')):
            block_shape('tile', bad, 1)
        with pytest.raises(ValueError, match=re.escape(f'the shape must be positive integers, got 1 × {_js(bad)}')):
            block_shape('tile', 1, bad)


def test_scales_per_tensor_and_microscaling():
    rng = np.random.default_rng(1)
    for a in [*rng.random(200) * 10.0 ** rng.integers(-30, 30, 200), 448, 1e-300, 225 * 2.0 ** -1074, 5e-324]:
        # amax 不超过 224 × 2^−1074 时 amax/448 下溢成 0，scale 和全是 0 的块一样取 1
        want = a / 448 if a > 224 * 2.0 ** -1074 else 1.0
        assert want > 0 and scale_of(a) == want and scale_of(np.float64(a)) == want
        s = mx_scale(a)
        m, e = math.frexp(s)
        assert m == 0.5 and 2 ** -127 <= s <= 2 ** 127
        # 向上取的 2 的幂：a/s 不超过 448，但比 224 大（除非碰到 2^−127 的下限）
        assert a / s <= 448 and (a / s > 224 or s == 2 ** -127)
    assert scale_of(448) == 1 and scale_of(0) == 1 and scale_of(1) == 1 / 448
    assert scale_of(224 * 2.0 ** -1074) == 1 and scale_of(225 * 2.0 ** -1074) == 2.0 ** -1074
    # amax/448 恰好是 2 的幂时就是它自己，稍大一点就是下一个
    for k in range(-127, 128, 9):
        assert mx_scale(448 * 2.0 ** k) == 2.0 ** k
        assert mx_scale(448 * 2.0 ** k * (1 + 2 ** -52)) == 2.0 ** min(127, k + 1)
    assert mx_scale(448 * 2.0 ** 127) == 2.0 ** 127 and mx_scale(1e300) == 2.0 ** 127
    assert mx_scale(448 * 2.0 ** -127) == 2.0 ** -127 and mx_scale(448 * 2.0 ** -128) == 2.0 ** -127
    assert mx_scale(448 * 2.0 ** -126 * 0.75) == 2.0 ** -126 and mx_scale(0) == 2.0 ** -127 and mx_scale(5e-324) == 2.0 ** -127
    assert mx_scale(2000) == 8 and mx_scale(2) == 2 ** -7 and mx_scale(448) == 1 and mx_scale(449) == 2
    for fn in (scale_of, mx_scale):
        for bad in BAD_AMAX:
            with pytest.raises(ValueError, match=re.escape(f'amax must be a finite number >= 0, got {_js(bad)}')):
                fn(bad)


def _blocks(rows, cols, br, bc):
    """测试里按下标另算的块：第 (a, b) 块是 [a·br, min((a + 1)·br, rows)) × [b·bc, min((b + 1)·bc, cols))"""
    for a in range(math.ceil(rows / br)):
        for b in range(math.ceil(cols / bc)):
            yield a, b, slice(a * br, min((a + 1) * br, rows)), slice(b * bc, min((b + 1) * bc, cols))


def test_quant_fp8_block_by_block_with_smaller_blocks_at_the_edges():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((300, 290)) * rng.choice([1, 1, 1, 50], (300, 290))
    x[7, 140] = 0  # 有一个 0
    x0 = x.copy()
    shapes = {'tensor': (1, 1), 'tile': (300, 3), 'block': (3, 3), 'mx': (300, 10)}
    for g in GRANS:
        q, s = quant_fp8(x, g)
        assert s.shape == shapes[g] and q.shape == x.shape and q.dtype == np.float64
        br, bc = block_shape(g, 300, 290)
        for a, b, ri, ci in _blocks(300, 290, br, bc):
            amax = np.abs(x[ri, ci]).max()
            want = mx_scale(amax) if g == 'mx' else amax / 448
            assert s[a, b] == want
            assert np.array_equal(q[ri, ci], e4m3(x[ri, ci] / want))
            # 前三种粒度块里最大的值落到 ±448；微缩放的 amax/scale 在 (224, 448] 里，舍入后在 [224, 448] 里
            top = np.abs(q[ri, ci]).max()
            assert top == 448 if g != "mx" else 224 <= top <= 448
        full = np.empty_like(x)
        for a, b, ri, ci in _blocks(300, 290, br, bc):
            full[ri, ci] = s[a, b]
        assert np.array_equal(dequant(q, s, g), q * full)
    assert np.array_equal(x, x0)
    # 一块全是 0：scale 取 1（微缩放取 2^−127），量化完还是 0
    q, s = quant_fp8(np.zeros((2, 40)), 'mx')
    assert (s == 2 ** -127).all() and (q == 0).all()
    assert quant_fp8(np.zeros((1, 1)), 'tile')[1].tolist() == [[1.0]]
    # amax/448 下溢成 0 的块也取 1：量化完是 0，没有 NaN
    for g in ('tensor', 'tile', 'block'):
        q, s = quant_fp8(np.array([[5e-324, 0.0, -224 * 2.0 ** -1074]]), g)
        assert s.tolist() == [[1.0]] and q.tolist() == [[0.0, 0.0, 0.0]] and dequant(q, s, g).tolist() == [[0.0, 0.0, 0.0]]
    # 整数的输入也收，结果是 float64
    q, s = quant_fp8(np.array([[448, -224]]), 'tensor')
    assert q.tolist() == [[448, -224]] and s.tolist() == [[1.0]]


def test_quant_fp8_guards():
    for bad in (np.zeros(3), np.zeros((0, 3)), np.zeros((3, 0)), np.zeros((2, 2, 2)), [['a']], np.array([[True]])):
        with pytest.raises(ValueError, match=re.escape(f'x must be a 2-D array of real numbers with at least one row and one column, got shape {np.asarray(bad).shape}')):
            quant_fp8(bad, 'tile')
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match=re.escape(f'x must be finite, got {_js(bad)}')):
            quant_fp8([[1.0, bad]], 'tensor')
    with pytest.raises(ValueError, match='the granularity is tensor, tile, block or mx, got col'):
        quant_fp8([[1.0]], 'col')
    assert quant_fp8([[1.0]], 'tensor')[0].tolist() == [[448.0]]


def test_the_figure_data_orders_the_granularities():
    # 从 100 倍起：平均误差和变成 0 的个数都是逐张量 > 128×128 > 1×128 > 微缩放；倍数越大误差越大
    for i in range(2, 6):
        by = figure_stats(i)['by']
        for key in ('err', 'zero'):
            assert by['tensor'][key] > by['block'][key] > by['tile'][key] > by['mx'][key]
    for g in GRANS:
        errs = [figure_stats(i)['by'][g]['err'] for i in range(6)]
        assert errs == sorted(errs) and len(set(errs)) == 6
    # 1 倍时四种都在 2.24% 到 2.26%，就是 3 位尾数本身的舍入误差
    assert [figure_readouts(0)['by'][g]['err'] for g in GRANS] == ['2.26%', '2.24%', '2.26%', '2.25%']


def test_fp8_matmul_is_exact_on_grid_data():
    rng = np.random.default_rng(3)
    for m, k, n in ((5, 300, 200), (1, 1, 1), (3, 128, 128), (2, 129, 257)):
        # 每个 1×128 和 128×128 的块里都有一个 ±14，scale 是 14/448 = 2^−5；|x| ≤ 14 的整数乘 32 还在网格上，所以量化不丢东西
        x = rng.integers(-14, 15, (m, k)).astype(float)
        w = rng.integers(-14, 15, (k, n)).astype(float)
        x[:, ::128] = 14
        w[::128, ::128] = -14
        y = fp8_matmul(x, w)
        assert y.dtype == np.float32 and y.shape == (m, n)
        # 乘积的和不超过 14 · 14 · 300 < 2^24，float32 存得下，累加也精确
        assert np.array_equal(y, x @ w)
    assert quant_fp8(x, 'tile')[1].min() == 2 ** -5 and quant_fp8(w, 'block')[1].max() == 2 ** -5
    with pytest.raises(ValueError, match=re.escape('the inner dimensions must match, got 2 × 3 and 2 × 3')):
        fp8_matmul(np.ones((2, 3)), np.ones((2, 3)))
    with pytest.raises(ValueError, match=re.escape('w must be finite, got NaN')):
        fp8_matmul(np.ones((1, 1)), [[math.nan]])
    with pytest.raises(ValueError, match=re.escape('w must be a 2-D array of real numbers with at least one row and one column, got shape (3,)')):
        fp8_matmul(np.ones((1, 3)), np.ones(3))


def test_fp8_matmul_matches_an_elementwise_reference_bit_for_bit():
    rng = np.random.default_rng(4)
    for m, k, n in ((4, 300, 140), (3, 256, 128), (2, 77, 3)):
        x = rng.standard_normal((m, k)) * rng.choice([1, 1, 1, 300], (m, k))
        w = rng.standard_normal((k, n)) * 0.02
        x0, w0 = x.copy(), w.copy()
        y = fp8_matmul(x, w)
        assert np.array_equal(x, x0) and np.array_equal(w, w0)
        # 测试里另写一遍：X 每行每 128 列一个 scale，W 每 128 × 128 一个；段内的乘加精确（网格值），乘上两边的 scale，转 float32，按段的次序加
        ref = np.zeros((m, n), dtype=np.float32)
        for c in range(math.ceil(k / 128)):
            cols = slice(128 * c, min(128 * (c + 1), k))
            for i in range(m):
                sx = np.abs(x[i, cols]).max() / 448
                qx = e4m3(x[i, cols] / sx)
                for b in range(math.ceil(n / 128)):
                    outs = slice(128 * b, min(128 * (b + 1), n))
                    sw = np.abs(w[cols, outs]).max() / 448
                    qw = e4m3(w[cols, outs] / sw)
                    for jj, j in enumerate(range(outs.start, outs.stop)):
                        part = sum(qx[t] * qw[t, jj] for t in range(len(qx)))
                        ref[i, j] = np.float32(ref[i, j] + np.float32(part * (sx * sw)))
        assert np.array_equal(y, ref)
    # 和不量化的 X W 比：误差来自 FP8 的舍入，相对的 Frobenius 误差在 1% 到 10% 之间（这组数据上）
    rel = np.linalg.norm(y - x @ w) / np.linalg.norm(x @ w)
    assert 0.01 < rel < 0.1


def test_delayed_scaling_window_and_a_sudden_amax_jump():
    # amax 平常是 1.75（γ = 2^−8），第 2 步突然是 112（γ = 1/4）；窗口 3：第 3、4、5 步还记着 112，第 6 步就忘了
    am = [1.75, 1.75, 112.0, 1.75, 1.75, 1.75, 1.75, 1.75]
    assert delayed_scales(am, 3) == [2 ** -8, 2 ** -8, 2 ** -8, 0.25, 0.25, 0.25, 2 ** -8, 2 ** -8]
    assert delayed_scales(am, 1) == [2 ** -8, 2 ** -8, 2 ** -8, 0.25, 2 ** -8, 2 ** -8, 2 ** -8, 2 ** -8]
    assert delayed_scales(am, 1024) == [2 ** -8] * 3 + [0.25] * 5
    assert current_scales(am) == [2 ** -8, 2 ** -8, 0.25] + [2 ** -8] * 5
    # 第 2 步：delayed scaling 用 γ = 2^−8，112/γ 截到 448，112 变成 1.75；current scaling 不截
    g_d, g_c = delayed_scales(am, 3)[2], current_scales(am)[2]
    assert e4m3(112 / g_d) * g_d == 1.75 and e4m3(112 / g_c) * g_c == 112
    # 第 3 步起正常的值用的 γ 是原来的 64 倍：|x| ≤ γ · 2^−10 的变成 0
    assert e4m3(2 ** -12 / 0.25) == 0 and e4m3(2 ** -12 / 2 ** -8) != 0
    # 第 0 步没有历史，用它自己的；不改调用者的列表
    assert delayed_scales([112.0, 1.75], 4) == [0.25, 0.25] and am[2] == 112.0 and len(am) == 8
    assert delayed_scales(np.array([0.0, 448.0]), 2) == [1.0, 1.0]
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=re.escape(f'the history length must be a positive integer, got {_js(bad)}')):
            delayed_scales(am, bad)
    with pytest.raises(ValueError, match='at least one step, got 0'):
        delayed_scales([], 1)
    for bad in BAD_AMAX:
        with pytest.raises(ValueError, match=re.escape(f'amax must be a finite number >= 0, got {_js(bad)}')):
            delayed_scales([1.0, bad], 1)


def test_the_calc_answer_numbers():
    # 计算题（示意）：256 × 256，每个 1×32 组的第一个通道是 2，其余是 0.01；token 0 的第 20 个通道是离群值 2,000
    x = np.full((256, 256), 0.01)
    x[:, ::32] = 2.0
    x[0, 20] = 2000.0
    got = {}
    for g in GRANS:
        q, s = quant_fp8(x, g)
        xh = dequant(q, s, g)
        got[g] = (s.size, s.flat[0], xh[0, 20], xh[0, 1], xh[200, 201], xh[0, 0], xh[200, 192])
        br, bc = block_shape(g, 256, 256)
        # 和离群值共用一个 scale 的值：65,536、128、16,384、32 个
        assert br * bc == {'tensor': 65536, 'tile': 128, 'block': 16384, 'mx': 32}[g]
    gam = 2000 / 448
    assert got['tensor'] == (1, gam, 2000.0, 2 ** -9 * gam, 2 ** -9 * gam, 0.4375 * gam, 0.4375 * gam)
    assert got['tile'] == (512, gam, 2000.0, 2 ** -9 * gam, 2.25 * (2 / 448), 0.4375 * gam, 2.0)
    assert got['block'] == (4, gam, 2000.0, 2 ** -9 * gam, 2.25 * (2 / 448), 0.4375 * gam, 2.0)
    assert got['mx'] == (2048, 8.0, 2048.0, 2 ** -9 * 8, 1.25 * 2 ** -7, 2.0, 2.0)
    # 页面上的数（三位有效数字）
    p3 = lambda v: _prec3(v)
    assert [p3(gam), p3(2 ** -9 * gam), p3(gam / 1024), p3(0.4375 * gam), p3(2.25 * (2 / 448)), p3(2 / 448)] == ['4.46', '0.00872', '0.00436', '1.95', '0.0100', '0.00446']
    rel = lambda a, b: _prec3(abs(a - b) / b * 100)
    assert [rel(2 ** -9 * gam, 0.01), rel(0.4375 * gam, 2), rel(2.25 * (2 / 448), 0.01), rel(2048, 2000), rel(1 / 64, 0.01), rel(1.25 * 2 ** -7, 0.01)] == ['12.8', '2.34', '0.446', '2.40', '56.3', '2.34']
    assert 2000 / 8 == 250 and e4m3(250) == 256 and e4m3(0.01 / 8) == 2 ** -9
    # 绝对值不超过 γ · 2^−10 ≈ 0.00436 的值变成 0（0.0043 变成 0，0.0044 不会）
    assert e4m3(0.0043 / gam) == 0 and e4m3(0.0044 / gam) == 2 ** -9
    # 每个值摊的 scale 位数是 32/65536、32/128、32/16384、8/32；DeepSeek-V3 一个 7,168 维的 token，56 个 FP32 是 224 字节，微缩放 224 个 8 位也是 224 字节
    assert [figure_frac(b, n) for b, n in ((32, 65536), (32, 128), (32, 16384), (8, 32))] == ['1/2048', '1/4', '1/512', '1/4']
    assert (7168 // 128, 7168 // 128 * 4, 7168 // 32, 8 + 8 / 32) == (56, 224, 224, 8.25)


def test_the_handwrite_answer_code_matches_the_solution():
    mdx = _read('src/content/topics/distributed/fp8-training.mdx')
    q = mdx[mdx.index('  - id: fp8t-handwrite'):mdx.index('\npapers:')]
    code = textwrap.dedent(re.search(r'```python\n(.*?)\n *```', q, re.S).group(1))
    ns = {}
    exec(compile(code, 'fp8t-handwrite', 'exec'), ns)
    rng = np.random.default_rng(5)
    for m, k, n in ((4, 300, 140), (1, 128, 128), (3, 1, 5)):
        x = rng.standard_normal((m, k)) * rng.choice([1, 1, 1, 300], (m, k))
        w = rng.standard_normal((k, n)) * 0.02
        assert np.array_equal(ns['fp8_matmul'](x, w), fp8_matmul(x, w))
    am = [1.75, 1.75, 112.0, 1.75, 1.75, 1.75, 1.75]
    for window in (1, 3, 16):
        assert ns['delayed_scales'](am, window) == delayed_scales(am, window)
    g = grid()
    assert np.array_equal(ns['e4m3'](np.concatenate([g, (g[:-1] + g[1:]) / 2, [500.0, -1e9]])), e4m3(np.concatenate([g, (g[:-1] + g[1:]) / 2, [500.0, -1e9]])))


def test_fake_quant_fp8_and_mulberry32_loaded_by_path():
    af = _load('solutions/inference/activation_fp8_fp4.py', '_activation_fp8_fp4_for_fp8t_test')
    rng = np.random.default_rng(6)
    for top in (448.0, 448.0 * 2 ** -3, 448.0 * 2 ** 5):
        # γ 是 2 的幂时 x/γ 在 float32 和 float64 里一样，torch 的结果和这里的逐个相同
        x = (rng.standard_normal((16, 64)) * top / 8).astype(np.float32)
        x[3, 5] = top
        mine = dequant(*quant_fp8(x, 'tensor'), 'tensor')
        theirs = af.fake_quant_fp8(torch.from_numpy(x)).double().numpy()
        assert np.array_equal(mine, theirs)
    mb = _load('solutions/rl-basics/mulberry32.py', '_mulberry32_for_fp8t_test')
    r1, r2 = mb.mulberry32(1), f8._mulberry32(1)
    assert [r1() for _ in range(1000)] == [r2() for _ in range(1000)]
    b = figure_base()
    r = mb.mulberry32(1)
    assert b[0, :4].tolist() == [r() + r() + r() + r() - 2 for _ in range(4)]


def test_the_figure_twins_match_the_typescript():
    ts = _read('src/lib/fp8-scaling.ts')
    consts = dict(re.findall(r'^export const (F8_[A-Z]+) = (\d+);$', ts, re.M))
    assert {k: int(v) for k, v in consts.items()} == {'F8_T': 256, 'F8_C': 256, 'F8_SEED': 1, 'F8_OUT': 20, 'F8_INIT': 3}
    assert (f8.FIG_T, f8.FIG_C, f8.FIG_SEED, f8.FIG_OUT, f8.FIG_INIT) == (256, 256, 1, 20, 3)
    fs = re.search(r'^export const F8_FS: readonly number\[\] = \[([^\]]*)\];$', ts, re.M).group(1)
    assert tuple(int(v) for v in fs.split(',')) == FIG_FS
    bits = re.search(r'^export const F8_SCALE_BITS: Record<F8Gran, number> = \{ (.*) \};$', ts, re.M).group(1)
    assert dict((k, int(v)) for k, v in re.findall(r'(\w+): (\d+)', bits)) == f8.FIG_SCALE_BITS
    grans = re.search(r"^export const F8_GRANS: readonly F8Gran\[\] = \[(.*)\];$", ts, re.M).group(1)
    assert tuple(re.findall(r"'(\w+)'", grans)) == GRANS
    unit = _read('tests/unit/fp8-scaling.test.tsx')
    table = re.search(r'^const TABLE = `(.*?)`\.split', unit, re.S | re.M).group(1).split('\n')
    assert len(table) == 6

    def line(i):
        s, r = figure_stats(i), figure_readouts(i)
        rows = ' | '.join(f"{_js(s['by'][g]['err'])} {r['by'][g]['err']} {r['by'][g]['zero']} {r['by'][g]['share']} {r['by'][g]['scales']} {r['by'][g]['bits']}" for g in GRANS)
        return f"{r['f']} {r['n']} {_js(s['amax'])} {r['gamma']} | {rows}"

    assert [line(i) for i in range(6)] == table
    # 读数离舍入的中点都远：每个百分数和 γ 离最近的两个三位有效数字的中点不少于 0.5% 个末位
    for i in range(6):
        s = figure_stats(i)
        vals = [100 * s['by'][g][k] for g in GRANS for k in ('err',)] + [100 * s['by'][g]['zero'] / s['n'] for g in GRANS] + [s['gamma']]
        for v in vals:
            u = 10.0 ** (math.floor(math.log10(v)) - 2)
            frac = (v / u) % 1
            assert abs(frac - 0.5) > 0.005, (i, v)
    # 基础矩阵：前四个数、第 20 个通道最大的在第 99 行、整个矩阵最大的是第 55025 个，和单元测试钉的一样
    b = figure_base().ravel()
    assert b[:4].tolist() == [0.13830766920000315, 0.5830634029116482, 0.36467934236861765, -1.0553046201821417]
    assert abs(b[99 * 256 + 20]) == 1.6304401480592787 == np.abs(b[20::256]).max()
    assert int(np.abs(b).argmax()) == 55025 and abs(b[55025]) == 1.8573854572605342 and (b != 0).all()
    assert figure_matrix(5)[99, 20] == b[99 * 256 + 20] * 100000 and figure_matrix(5)[99, 21] == b[99 * 256 + 21]
    # 守卫的错误信息：每一条都原样出现在 TypeScript 里
    for msg in (
        'the granularity is tensor, tile, block or mx, got ${g}',
        'the setting is an integer from 0 to ${F8_FS.length - 1}, got ${i}',
        'amax must be a finite number >= 0, got ${amax}',
        'the shape must be positive integers, got ${rows} × ${cols}',
        'a ratio in [1e-8, 1], got ${r}',
        'a number in [1e-6, 999.5), got ${x}',
        'a non-negative safe integer, got ${n}',
        'the numerator is a non-negative integer, got ${num}',
        'the denominator is a positive integer, got ${den}',
    ):
        assert msg in ts, msg


def test_figure_guards_and_formatters_at_both_boundaries():
    for i in (0, 5):
        figure_matrix(i)
    for bad in (-1, 6, 0.5, math.nan, True, '1'):
        with pytest.raises(ValueError, match=re.escape(f'the setting is an integer from 0 to 5, got {_js(bad)}')):
            figure_matrix(bad)
        with pytest.raises(ValueError, match=re.escape(f'the setting is an integer from 0 to 5, got {_js(bad)}')):
            figure_stats(bad)
    assert figure_pct(1e-8) == '0.00000100%' and figure_pct(1) == '100%' and figure_pct(0.0225) == '2.25%'
    for bad in (0, 9.99e-9, 1.0000001, math.nan, True):
        with pytest.raises(ValueError, match=re.escape(f'a ratio in [1e-8, 1], got {_js(bad)}')):
            figure_pct(bad)
    assert figure_p3(1e-6) == '0.00000100' and figure_p3(999.4999) == '999' and figure_p3(9.996) == '10.0'
    for bad in (0, 9.99e-7, 999.5, 1000, math.nan, True):
        with pytest.raises(ValueError, match=re.escape(f'a number in [1e-6, 999.5), got {_js(bad)}')):
            figure_p3(bad)
    # JavaScript 的 toPrecision 按精确的十进制值舍入，恰在中间取大的一边（Python 的 '%.3g' 取偶）
    assert [_prec3(v) for v in (1.125, 2.675, 9.995, 0.0001125, 99.96, 0.0099996, 100, 12.5)] == ['1.13', '2.67', '9.99', '0.000112', '100', '0.0100', '100', '12.5']
    assert figure_int(0) == '0' and figure_int(65280) == '65,280' and figure_int(2 ** 53 - 1) == '9,007,199,254,740,991'
    for bad in (-1, 1.5, 2 ** 53, math.nan, True):
        with pytest.raises(ValueError, match=re.escape(f'a non-negative safe integer, got {_js(bad)}')):
            figure_int(bad)
    assert [figure_frac(0, 1), figure_frac(2, 1), figure_frac(32, 65536), figure_frac(6, 4)] == ['0', '2', '1/2048', '3/2']
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match=re.escape(f'the numerator is a non-negative integer, got {_js(bad)}')):
            figure_frac(bad, 2)
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match=re.escape(f'the denominator is a positive integer, got {_js(bad)}')):
            figure_frac(1, bad)
    assert [_js(v) for v in (math.nan, math.inf, -math.inf, 1e21, 1e-7, True, False, 2.0, 0.1, -0.0, 'x')] == ['NaN', 'Infinity', '-Infinity', '1e+21', '1e-7', 'true', 'false', '2', '0.1', '0', 'x']
