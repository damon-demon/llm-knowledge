import math

import numpy as np
import pytest
import torch
import torch.optim._muon as tmuon

from muon import (
    CUBIC,
    FRO,
    KMAX,
    NORMED,
    QUINTIC,
    SIGMAS,
    _js,
    figure_err,
    figure_fmt,
    figure_iter,
    figure_poly,
    figure_readouts,
    muon_step,
    newton_schulz,
)

S = '\u00a0×\u00a010'
# 和 tests/unit/newton-schulz.test.tsx 的表一样：k 步以后 16 个奇异值的最小值 / 最大值 / 离 1 最远的距离，按 k = 0, 1, …, 10 排
CUBIC_ROW = f'7.8{S}⁻⁴/0.78/1.00 1.2{S}⁻³/0.93/1.00 1.7{S}⁻³/0.99/1.00 2.6{S}⁻³/1.00/1.00 3.9{S}⁻³/1.00/1.00 5.9{S}⁻³/1.00/0.99 8.8{S}⁻³/1.00/0.99 0.013/1.00/0.99 0.020/1.00/0.98 0.030/1.00/0.97 0.045/1.00/0.96'
QUINTIC_ROW = f'7.8{S}⁻⁴/0.78/1.00 2.7{S}⁻³/1.18/1.00 9.2{S}⁻³/1.17/0.99 0.032/1.20/0.97 0.11/1.18/0.89 0.37/1.16/0.63 0.69/1.20/0.31 0.68/1.13/0.32 0.68/1.13/0.32 0.68/1.13/0.32 0.68/1.13/0.32'


def _mat(shape, seed):
    return np.random.default_rng(seed).standard_normal(shape)


def _svd_ns(G, coeffs, steps, eps=1e-7):
    """参照：先做奇异值分解，再对每个奇异值 σ/max(‖G‖_F, eps) 用 k 次多项式，奇异向量不动"""
    U, s, Vt = np.linalg.svd(G, full_matrices=False)
    x = s / max(np.linalg.norm(G), eps)
    a, b, c = coeffs
    for _ in range(steps):
        x = a * x + b * x**3 + c * x**5
    return (U * x) @ Vt


def _orth(n, seed):
    q, r = np.linalg.qr(_mat((n, n), seed))
    return q * np.sign(np.diag(r))


SHAPES = ((4, 8), (8, 4), (16, 16), (5, 3), (1, 6), (6, 1))


def test_newton_schulz_only_moves_the_singular_values():
    # 每一步是 X ← aX + b(XXᵀ)X + c(XXᵀ)²X，代入 X = UΣVᵀ 就是 U p(Σ) Vᵀ：和先分解、再对奇异值逐个用多项式一样
    for i, shape in enumerate(SHAPES):
        G = _mat(shape, i)
        for coeffs in (QUINTIC, CUBIC):
            for steps in (0, 1, 2, 5, 6):
                got = newton_schulz(G, coeffs, steps)
                assert got.shape == G.shape
                # float64 里每步几次矩阵乘，元素不超过 1.21，几步的舍入累计在 10⁻¹⁵ 量级；容差 10⁻¹²，实测最大 1.8 × 10⁻¹⁵（torch 2.12.0、2.15.0 的环境一样）
                np.testing.assert_allclose(got, _svd_ns(G, coeffs, steps), rtol=0, atol=1e-12)


def test_tall_matrices_go_through_the_wide_one():
    # 行比列多时先转置（XXᵀ 是小的那个 Gram 矩阵），最后转置回来：G 和 Gᵀ 走的是同一串运算，结果逐位互为转置
    for shape in ((8, 4), (6, 1), (5, 3)):
        G = _mat(shape, 7)
        assert np.array_equal(newton_schulz(G), newton_schulz(G.T).T)
    # 宽的矩阵不转置：XXᵀ 是行数 × 行数
    assert newton_schulz(_mat((2, 50), 3)).shape == (2, 50)


def test_the_cubic_converges_to_uv_t_and_the_quintic_does_not():
    # 条件数不大的满秩矩阵，经典的三次走 30 步就是精确的正交化 UVᵀ；五次停在离 1 大约 0.3 的地方
    U, V = _orth(6, 1), _orth(6, 2)
    s = np.array([1.0, 0.8, 0.5, 0.3, 0.2, 0.1])
    G = (U * s) @ V.T
    # 三次在 1 附近二次收敛，30 步以后离 UVᵀ 只剩舍入；容差 10⁻¹²，实测 5.6 × 10⁻¹⁶
    np.testing.assert_allclose(newton_schulz(G, CUBIC, 30), U @ V.T, rtol=0, atol=1e-12)
    # 「推导」里本页算的带：p 在 σ ≈ 1.05 处最低（约 0.682），p 把 [最低值, p(最低值)] ≈ [0.682, 1.134] 映回它自己
    a, b, c = QUINTIC
    trough = math.sqrt((-3 * b + math.sqrt(9 * b * b - 20 * a * c)) / (10 * c))
    lo = figure_poly(trough, 1)
    hi = figure_poly(lo, 1)
    assert (f'{trough:.2f}', f'{lo:.3f}', f'{hi:.3f}') == ('1.05', '0.682', '1.134')
    img = [figure_poly(x, 1) for x in np.linspace(lo, hi, 4001)]
    # 同一个多项式在区间里取 4001 个点，像的两端只差舍入；容差 10⁻¹²，实测下端高 2.2 × 10⁻⁸（取的点没正好落在最低点上）、上端差 0
    assert lo - 1e-12 <= min(img) and max(img) <= hi + 1e-12
    # 五次走 30 步以后停在这一段里：实测最小 0.68192、最大 1.13427，在精确的两端 0.68183、1.13436 之间；
    # 三位小数的 [0.682, 1.134] 两头各往里收了一点，这两个值都在它外面一点，所以和精确的两端比
    sv = np.linalg.svd(newton_schulz(G, QUINTIC, 30), compute_uv=False)
    assert lo <= sv.min() and sv.max() <= hi
    assert np.abs(sv - 1).max() > 0.25
    # 精确的正交化正交：(UVᵀ)ᵀ(UVᵀ) = I；容差 10⁻¹²，实测 2.2 × 10⁻¹⁶
    O = newton_schulz(G, CUBIC, 30)
    np.testing.assert_allclose(O.T @ O, np.eye(6), rtol=0, atol=1e-12)
    # 对比题里本页算的数：最小的 7.8 × 10⁻⁴ 五次走 6 步到 1.05；走 5 步时约 1.5 × 10⁻³ 以上的都到 0.68 以上（1.49 × 10⁻³ 不到），10⁻⁴ 只到 0.05 左右
    assert figure_fmt(figure_iter(NORMED[0], 1, 6)) == '1.05'
    assert min(figure_iter(x, 1, 5) for x in np.geomspace(1.51e-3, 1, 2001)) >= 0.68 > figure_iter(1.49e-3, 1, 5)
    assert figure_fmt(figure_iter(1e-4, 1, 5)) == '0.048'


def test_the_figure_matrix_after_five_steps():
    # 图里的矩阵：16 个奇异值 10^(−3 + 3i/15)，奇异向量随机取。走 k 步以后的奇异值就是图里的 16 个圆点
    U, V = _orth(16, 4), _orth(16, 5)
    G = (U * np.array(SIGMAS)) @ V.T
    for coeffs, method in ((CUBIC, 0), (QUINTIC, 1)):
        for k in (0, 1, 5, 10):
            sv = np.sort(np.linalg.svd(newton_schulz(G, coeffs, k), compute_uv=False))
            want = np.sort([figure_iter(x, method, k) for x in NORMED])
            # 奇异值分解本身带 10⁻¹⁵ 量级的误差，10 步的复合再放大一些；容差 10⁻¹²，实测 1.1 × 10⁻¹⁴
            np.testing.assert_allclose(sv, want, rtol=0, atol=1e-12)
    sv5 = np.linalg.svd(newton_schulz(G, QUINTIC, 5), compute_uv=False)
    assert figure_readouts(1, 5)['min'] == f'{sv5.min():.2f}' == '0.37'
    assert figure_readouts(1, 5)['max'] == f'{sv5.max():.2f}' == '1.16'


def test_dividing_by_the_frobenius_norm_and_where_eps_goes():
    G = _mat((3, 5), 11)
    n = np.linalg.norm(G)
    # 0 步就是归一化：除以 Frobenius 范数（不是谱范数），最大的奇异值小于 1；容差：一次除法，实测 0
    np.testing.assert_allclose(newton_schulz(G, steps=0), G / n, rtol=0, atol=1e-15)
    assert np.linalg.norm(newton_schulz(G, steps=0)) == pytest.approx(1, abs=1e-15)
    assert np.linalg.svd(newton_schulz(G, steps=0), compute_uv=False).max() < 1
    # eps 是分母的下限，不是加在分母上：‖G‖_F = 1 时结果不变，‖G‖_F 比 eps 小时除以 eps（三行都是一次除法，容差 10⁻¹⁵，实测 0；eps 加在分母上差 10⁻⁷）
    G1 = G / n
    np.testing.assert_allclose(newton_schulz(G1, steps=0), G1, rtol=0, atol=1e-15)
    tiny = G1 * 5e-8
    np.testing.assert_allclose(newton_schulz(tiny, steps=0), tiny / 1e-7, rtol=0, atol=1e-15)
    np.testing.assert_allclose(newton_schulz(tiny, steps=0, eps=1e-9), G1, rtol=0, atol=1e-15)
    # muon_step 把 eps 交给 newton_schulz：动量 0、0 步时更新就是归一化的梯度，eps = 10⁻⁹ 时是 G1，默认的 10⁻⁷ 只有它的一半；容差 10⁻¹⁵，实测 0
    W, _ = muon_step(np.zeros((3, 5)), tiny, np.zeros((3, 5)), 1.0, momentum=0.0, weight_decay=0.0, steps=0, eps=1e-9)
    np.testing.assert_allclose(W, -G1, rtol=0, atol=1e-15)
    # 零矩阵：不出 NaN
    assert np.array_equal(newton_schulz(np.zeros((3, 4))), np.zeros((3, 4)))


def test_newton_schulz_guards_and_inputs():
    G = _mat((3, 4), 0)
    before = G.copy()
    newton_schulz(G)
    assert np.array_equal(G, before)
    assert newton_schulz(G.tolist()).shape == (3, 4)
    for bad in (np.ones(4), np.ones((2, 2, 2)), 3.0):
        with pytest.raises(ValueError, match=r'^Muon only takes 2-D matrices, got shape '):
            newton_schulz(bad)
    for bad in ((1.0, 2.0), (1.0, 2.0, float('nan')), (1.0, 2.0, 3.0, 4.0)):
        with pytest.raises(ValueError, match=r'^three finite coefficients a, b, c, got '):
            newton_schulz(G, bad)
    for bad, s in ((-1, '-1'), (100, '100'), (2.5, '2.5'), (True, 'True'), (float('nan'), 'NaN')):
        with pytest.raises(ValueError, match=rf'^the number of steps must be an integer in \[0, 100\), got {s}$'):
            newton_schulz(G, steps=bad)
    newton_schulz(G, steps=99)
    newton_schulz(G, steps=0)
    for bad, s in ((0, '0'), (-1e-7, '-1e-7'), (float('inf'), 'Infinity')):
        with pytest.raises(ValueError, match=rf'^eps must be a positive finite number, got {s}$'):
            newton_schulz(G, eps=bad)


def _ns_float64(grad, ns_coefficients, ns_steps, eps):
    """torch 2.12.0、2.15.0 的 _zeropower_via_newtonschulz 逐行照抄，只把 bfloat16 换成 float64"""
    a, b, c = ns_coefficients
    ortho_grad = grad.to(dtype=torch.float64, copy=True)
    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    ortho_grad.div_(ortho_grad.norm().clamp(min=eps))
    for _ in range(ns_steps):
        gram_matrix = ortho_grad @ ortho_grad.T
        gram_update = torch.addmm(gram_matrix, gram_matrix, gram_matrix, beta=b, alpha=c)
        ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)
    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    return ortho_grad


def _torch_run(W0, grads, kw, monkeypatch=None):
    p = torch.nn.Parameter(torch.tensor(W0, dtype=torch.float64))
    opt = torch.optim.Muon([p], **kw)
    if monkeypatch is not None:
        monkeypatch.setattr(tmuon, '_zeropower_via_newtonschulz', _ns_float64)
    out = []
    for g in grads:
        p.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
        out.append((p.detach().numpy().copy(), opt.state[p]['momentum_buffer'].numpy().copy()))
    return out


SETS = (
    {'lr': 0.02},
    {'lr': 0.02, 'nesterov': False},
    {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0},
    {'lr': 0.05, 'weight_decay': 0.3, 'adjust_lr_fn': 'match_rms_adamw'},
    {'lr': 1e-3, 'momentum': 0.0, 'ns_steps': 3},
)


def _ours_kw(kw):
    o = {'lr': kw['lr']}
    for k in ('momentum', 'nesterov', 'weight_decay'):
        if k in kw:
            o[k] = kw[k]
    if 'adjust_lr_fn' in kw:
        o['adjust_lr'] = kw['adjust_lr_fn']
    if 'ns_steps' in kw:
        o['steps'] = kw['ns_steps']
    return o


@pytest.mark.parametrize('shape', [(8, 4), (4, 8), (6, 6)])
@pytest.mark.parametrize('kw', SETS)
def test_muon_step_matches_torch_with_a_float64_newton_schulz(kw, shape, monkeypatch):
    # torch.optim.Muon（2.12.0、2.15.0）的一步：缓冲 lerp_ 成指数移动平均，Nesterov 时 grad.lerp(buf, β)，Newton–Schulz，
    # 权重先乘 1 − ηλ（没调过的学习率），再减调过的学习率乘正交化的更新。只把它的 Newton–Schulz 换成 float64 的照抄，其余照原样跑 20 步
    rng = np.random.default_rng(0)
    W0 = rng.standard_normal(shape)
    grads = [rng.standard_normal(shape) for _ in range(20)]
    ref = _torch_run(W0, grads, kw, monkeypatch)
    W, buf = W0, np.zeros(shape)
    for g, (tw, tb) in zip(grads, ref):
        W, buf = muon_step(W, g, buf, **_ours_kw(kw))
        # torch 的 lerp 和本文件的 βb + (1 − β)g 末位不同，Newton–Schulz 把差变成原来的几倍，20 步累计在 10⁻¹⁵ 量级；容差 10⁻¹²，权重实测最大 6.7 × 10⁻¹⁶、缓冲 2.2 × 10⁻¹⁶（两个版本一样）
        np.testing.assert_allclose(W, tw, rtol=0, atol=1e-12)
        np.testing.assert_allclose(buf, tb, rtol=0, atol=1e-12)


def test_muon_step_against_the_unchanged_torch_muon_in_bfloat16():
    # 原样的 torch.optim.Muon 在 bfloat16 里做 Newton–Schulz：只比一步，按 bfloat16 放宽。
    # bfloat16 的单位舍入是 2⁻⁸ ≈ 0.0039，5 步大约 15 次舍入，输出的元素不超过 1.21，误差的粗上界约 0.07；容差 0.08，
    # 规划时在本机的 torch 2.12.0 和 2.15.0 上这四个矩阵实测最大 0.029（两个版本一样）
    for i, shape in enumerate(((8, 4), (4, 8), (16, 16), (3, 5))):
        rng = np.random.default_rng(10 + i)
        W0, g = rng.standard_normal(shape), rng.standard_normal(shape)
        (tw, tb), = _torch_run(W0, [g], {'lr': 0.02})
        W, buf = muon_step(W0, g, np.zeros(shape), 0.02)
        scale = 0.02 * math.sqrt(max(1, shape[0] / shape[1]))
        np.testing.assert_allclose((W - tw) / scale, 0, rtol=0, atol=0.08)
        # 缓冲不经过 Newton–Schulz，两边都是 float64；容差 10⁻¹⁵，实测 0
        np.testing.assert_allclose(buf, tb, rtol=0, atol=1e-15)
        # torch 的更新确实在 bfloat16 里：(W0(1 − ηλ) − W) / 调过的学习率，每个数都是 bfloat16 能表示的
        upd = torch.tensor((W0 * (1 - 0.02 * 0.1) - tw) / scale)
        # 减法和除法在 float64 里各带一点舍入（实测离最近的 bfloat16 数最多 8.9 × 10⁻¹⁵），不在 bfloat16 里的数一般差 10⁻⁴ 量级；容差 10⁻⁹
        assert torch.allclose(upd, upd.bfloat16().double(), rtol=0, atol=1e-9)


def test_torch_muon_defaults_and_shape_checks():
    p = torch.nn.Parameter(torch.zeros(3, 4))
    d = torch.optim.Muon([p]).defaults
    assert (d['lr'], d['weight_decay'], d['momentum'], d['nesterov'], d['ns_steps'], d['eps'], d['adjust_lr_fn']) == (1e-3, 0.1, 0.95, True, 5, 1e-7, None)
    assert tuple(d['ns_coefficients']) == QUINTIC
    # 本文件的默认值和 torch 2.12.0、2.15.0 一样（学习率没有默认值）
    W, buf = muon_step(np.ones((3, 4)), np.ones((3, 4)), np.zeros((3, 4)), 1e-3)
    W2, _ = muon_step(np.ones((3, 4)), np.ones((3, 4)), np.zeros((3, 4)), 1e-3, 0.95, True, 0.1, 'original', QUINTIC, 5, 1e-7)
    assert np.array_equal(W, W2)
    # torch 2.12.0、2.15.0 不收不是二维的参数（norm 的增益、bias 这类一维的，要交给 AdamW）
    with pytest.raises(ValueError, match='Muon only supports 2D parameters'):
        torch.optim.Muon([torch.nn.Parameter(torch.zeros(5))])
    with pytest.raises(ValueError, match=r'^Muon only takes 2-D matrices, got shape \(5,\)$'):
        muon_step(np.zeros(5), np.zeros(5), np.zeros(5), 1e-3)


def test_the_two_ways_of_scaling_the_learning_rate():
    rng = np.random.default_rng(3)
    for shape in ((8, 2), (2, 8), (64, 64)):
        W0, g = rng.standard_normal(shape), rng.standard_normal(shape)
        m = 0.95
        O = newton_schulz((1 - m) * g + m * ((1 - m) * g))  # 第 1 步：缓冲是 (1 − β)g，Nesterov 再和 g 插值一次
        for adjust, scale in (('original', math.sqrt(max(1, shape[0] / shape[1]))), ('match_rms_adamw', 0.2 * math.sqrt(max(shape)))):
            W, _ = muon_step(W0, g, np.zeros(shape), 0.01, weight_decay=0.0, adjust_lr=adjust)
            # 同样的运算，只是先后不同；容差 10⁻¹⁵，实测 0
            np.testing.assert_allclose(W, W0 - 0.01 * scale * O, rtol=0, atol=1e-15)
    # 高的矩阵的学习率乘上 √(行/列)，宽的不变：(8, 2) 是 2 倍，(2, 8) 是 1 倍
    assert math.sqrt(max(1, 8 / 2)) == 2 and math.sqrt(max(1, 2 / 8)) == 1
    with pytest.raises(ValueError, match=r"^adjust_lr must be 'original' or 'match_rms_adamw', got 'spectral_unclamped'$"):
        muon_step(W0, g, np.zeros(shape), 0.01, adjust_lr='spectral_unclamped')


def test_match_rms_adamw_gives_an_update_rms_of_0_2_lr():
    # 2502.16982 v1 的引理 1：满秩的 UVᵀ 的均方根是 1/√max(d_out, d_in)；式 (4) 乘上 0.2√max(d_out, d_in)，更新的均方根就是 0.2η
    rng = np.random.default_rng(5)
    for shape in ((16, 4), (4, 16), (32, 32)):
        U, _ = np.linalg.qr(rng.standard_normal((shape[0], min(shape))))
        V, _ = np.linalg.qr(rng.standard_normal((shape[1], min(shape))))
        g = (U * np.linspace(1, 0.5, min(shape))) @ V.T  # 条件数 2，三次 40 步就是精确的正交化
        W0 = rng.standard_normal(shape)
        W, _ = muon_step(W0, g, np.zeros(shape), 0.01, momentum=0.0, weight_decay=0.0, adjust_lr='match_rms_adamw', coeffs=CUBIC, steps=40)
        rms = math.sqrt(np.mean((W - W0) ** 2))
        # 三次收敛以后 UVᵀ 只剩舍入；容差 10⁻¹²，实测 2.2 × 10⁻¹⁸，下一行 2.8 × 10⁻¹⁷
        assert rms == pytest.approx(0.2 * 0.01, abs=1e-12)
        assert math.sqrt(np.mean((U @ V.T) ** 2)) == pytest.approx(1 / math.sqrt(max(shape)), abs=1e-12)
    # 4096 × 4096：学习率乘上 0.2 × 64 = 12.8，UVᵀ 的均方根是 1/64
    assert 0.2 * math.sqrt(4096) == pytest.approx(12.8, abs=1e-12)


def test_the_sum_form_of_the_momentum_gives_the_same_step():
    # 2502.16982 v1 的式 (1)（Nesterov 在脚注 1）和 torch 2.12.0、2.15.0 的文档写成 B ← βB + G、Nesterov 时 G + βB；torch 的代码是 B ← βB + (1 − β)G。
    # 两种写法的缓冲差一个固定的倍数 1/(1 − β)，Newton–Schulz 先除以 Frobenius 范数，一步一样；缓冲不一样
    rng = np.random.default_rng(8)
    shape = (4, 6)  # 宽的矩阵，学习率不放大
    W, buf, Ws, bs = np.zeros(shape), np.zeros(shape), np.zeros(shape), np.zeros(shape)
    for _ in range(10):
        g = rng.standard_normal(shape)
        W, buf = muon_step(W, g, buf, 0.02)
        bs = 0.95 * bs + g
        Ws = Ws * (1 - 0.02 * 0.1) - 0.02 * newton_schulz(g + 0.95 * bs)
        # 缓冲正好差 1/(1 − β) = 20 倍：舍入在 10⁻¹⁵ 量级；容差 10⁻¹²，实测 8.0 × 10⁻¹⁵
        np.testing.assert_allclose(bs, buf / 0.05, rtol=0, atol=1e-12)
    # 归一化把倍数消掉；容差 10⁻¹²，实测 6.9 × 10⁻¹⁷
    np.testing.assert_allclose(W, Ws, rtol=0, atol=1e-12)


def test_weight_decay_uses_the_plain_learning_rate_before_the_update():
    # 梯度和缓冲都是 0 时只剩衰减：W(1 − ηλ)，(8, 2) 的学习率乘上 2，衰减不乘（同样的乘法，容差 10⁻¹⁵，实测 0）
    W0 = np.arange(16.0).reshape(8, 2)
    W, buf = muon_step(W0, np.zeros((8, 2)), np.zeros((8, 2)), 0.02, weight_decay=0.1)
    np.testing.assert_allclose(W, W0 * (1 - 0.002), rtol=0, atol=1e-15)
    assert np.array_equal(buf, np.zeros((8, 2)))
    # 衰减在更新之前：W(1 − ηλ) − η'O，不是 (W − η'O)(1 − ηλ)（同样的运算，容差 10⁻¹⁵，实测 0；对调的写法差 3.6 × 10⁻³）
    rng = np.random.default_rng(9)
    W0, g = rng.standard_normal((4, 4)), rng.standard_normal((4, 4))
    W, _ = muon_step(W0, g, np.zeros((4, 4)), 0.1, weight_decay=0.5)
    m = 0.95
    O = newton_schulz((1 - m) * g + m * ((1 - m) * g))
    np.testing.assert_allclose(W, W0 * (1 - 0.05) - 0.1 * O, rtol=0, atol=1e-15)
    assert np.abs(W - (W0 - 0.1 * O) * (1 - 0.05)).max() > 1e-4


def test_muon_step_does_not_change_its_inputs_and_its_guards():
    rng = np.random.default_rng(1)
    W, g, buf = rng.standard_normal((3, 4)), rng.standard_normal((3, 4)), rng.standard_normal((3, 4))
    keep = [x.copy() for x in (W, g, buf)]
    muon_step(W, g, buf, 0.02)
    for x, y in zip((W, g, buf), keep):
        assert np.array_equal(x, y)
    for bad, s in ((0, '0'), (-0.1, '-0.1'), (float('nan'), 'NaN'), (float('inf'), 'Infinity'), (True, 'True')):
        with pytest.raises(ValueError, match=rf'^the learning rate must be a positive finite number, got {s}$'):
            muon_step(W, g, buf, bad)
    for bad, s in ((1, '1'), (-0.1, '-0.1'), (np.True_, 'np.True_')):
        with pytest.raises(ValueError, match=rf'^the momentum must be in \[0, 1\), got {s}$'):
            muon_step(W, g, buf, 0.02, momentum=bad)
    muon_step(W, g, buf, 0.02, momentum=0)
    for bad, s in ((-1e-9, '-1e-9'), (float('inf'), 'Infinity')):
        with pytest.raises(ValueError, match=rf'^the weight decay must be a non-negative finite number, got {s}$'):
            muon_step(W, g, buf, 0.02, weight_decay=bad)
    muon_step(W, g, buf, 0.02, weight_decay=0)


def test_the_overhead_numbers_of_the_calc_answer():
    # 一步 Newton–Schulz 在 d × d 上是三次矩阵乘，6d³ 次浮点运算；5 步 30d³。这个矩阵每步前向加反向约 6d²B（B 是一步的 token 数），比值 5d/B
    n = 4096
    for B, want in ((4e6, 0.00512), (5e5, 0.04096)):
        assert 30 * n**3 / (6 * n**2 * B) == pytest.approx(want, rel=1e-12)
    # 博客的上界 Tm/B（T = 5 步）：NanoGPT 的 m = 768、B = 524288 是 0.73%，405B 的 m = 16384、B = 1.6 × 10⁷ 是 0.51%
    assert 5 * 768 / 524288 == pytest.approx(0.00732, abs=5e-6)
    assert 5 * 16384 / 16e6 == pytest.approx(0.00512, abs=5e-6)


def test_figure_twins_match_the_typescript_readouts_with_the_same_guards():
    line = lambda m: ' '.join('/'.join(figure_readouts(m, k)[x] for x in ('min', 'max', 'err')) for k in range(KMAX + 1))  # noqa: E731
    assert line(0) == CUBIC_ROW
    assert line(1) == QUINTIC_ROW
    assert figure_readouts(1, 5) == {'method': '五次', 'fro': '1.29', 'smin': f'7.8{S}⁻⁴', 'smax': '0.78', 'coef': '3.4445σ − 4.7750σ³ + 2.0315σ⁵', 'slope': '3.4445', 'p1': '0.701', 'min': '0.37', 'max': '1.16', 'err': '0.63'}
    assert figure_readouts(0, 0)['slope'] == '1.5' and figure_readouts(0, 0)['p1'] == '1.000'
    assert len(SIGMAS) == 16 and SIGMAS[0] == pytest.approx(1e-3, rel=1e-15) and SIGMAS[15] == 1
    # 平方和开方和 TypeScript 的 Math.hypot 只差几个 ulp；容差 10⁻¹²，实测 0
    assert FRO == pytest.approx(1.2889626373782939, abs=1e-12)
    assert figure_poly(1, 1) == pytest.approx(0.701, abs=1e-12)
    assert figure_poly(1, 0) == 1
    assert [figure_fmt(x) for x in (0.369, 0.1, 0.0447, 0.01, 0.0099, 7.758e-4)] == ['0.37', '0.10', '0.045', '0.010', f'9.9{S}⁻³', f'7.8{S}⁻⁴']
    # 守卫和 src/lib/newton-schulz.ts 一样，数照 TypeScript 的 String 打印；开关接受 1.0
    assert figure_readouts(1.0, 5) == figure_readouts(1, 5)
    for bad in (2, -1, 0.5, float('nan'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^the method switch is 0 or 1, got {_js(bad)}$'):
            figure_readouts(bad, 5)
    for bad in (-1, 11, 2.5, float('nan'), True):
        with pytest.raises(ValueError, match=rf'^the number of steps must be an integer in \[0, 10\], got {_js(bad)}$'):
            figure_iter(0.5, 1, bad)
    figure_iter(0.5, 1, 10)
    for bad in (-1e-9, float('nan'), float('inf')):
        with pytest.raises(ValueError, match=rf'^a singular value must be a non-negative finite number, got {_js(bad)}$'):
            figure_poly(bad, 1)
    assert figure_poly(0, 1) == 0
    for bad in (0, -1, float('nan'), float('inf')):
        with pytest.raises(ValueError, match=rf'^a positive finite number, got {_js(bad)}$'):
            figure_fmt(bad)
    # 离 1 最远：图里总是最小的那个更远，另取两组让上面那一侧更远（和 nsErr 的测试一样）
    assert figure_err([0.9, 1.3]) == pytest.approx(0.3, abs=1e-15)
    assert figure_err([0.5, 1.2]) == pytest.approx(0.5, abs=1e-15)
    with pytest.raises(ValueError, match='^at least one value$'):
        figure_err([])
    assert _js(-1e-9) == '-1e-9' and _js(1e-7) == '1e-7' and _js(2.0) == '2' and _js(float('inf')) == 'Infinity'
