"""mup_lr.py 的测试：μP 和 CompleteP 的倍数（和本页「图示」一节的表逐格对上）、深度的 α、AdamW 的比例 B/(ηλD)、2505.13738 和 2401.02954 的拟合、
坐标检查（固定种子；和 `torch` 2.12.0、2.15.0 的 float64 torch.optim.Adam 一步步对上）和计算题里的数。"""
import ast
import math
import os
import re

import numpy as np
import pytest
import torch

from mup_lr import (
    ADAM,
    D_IN,
    D_OUT,
    N_SAMPLES,
    PARAMS,
    WIDTHS,
    _js,
    adam_lrs,
    coord_check,
    deepseek_flops_per_token,
    deepseek_optimum,
    depth_scaling,
    power_lines_ratio,
    rules,
    timescale_ratio,
    weight_decay_for,
)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
MDX = os.path.join(ROOT, 'src', 'content', 'topics', 'optimization', 'hyperparameter-transfer.mdx')
BAD_POS = (0, -1, -1e-300, float('nan'), float('inf'), -float('inf'), True, False, np.True_, np.False_, '2', None)


@pytest.fixture(autouse=True)
def _raise_on_float_errors():
    with np.errstate(all='raise'):
        yield


def test_rules_are_the_three_rows_of_the_table():
    # 宽是基准的 16 倍、深是 4 倍：标准参数化只有初始化方差按 1/fan-in 缩，μP 再缩隐藏层的学习率、给输出层乘 1/m_w，CompleteP 再缩残差分支
    same = {'hidden_init_var': 1 / 16, 'embedding_init_var': 1.0, 'embedding_lr': 1.0, 'output_lr': 1.0}
    assert rules('sp', 16, 4) == {**same, 'hidden_lr': 1.0, 'output_init_var': 1 / 16, 'output_mult': 1.0, 'residual': 1.0}
    assert rules('mup', 16, 4) == {**same, 'hidden_lr': 1 / 16, 'output_init_var': 1.0, 'output_mult': 1 / 16, 'residual': 1.0}
    assert rules('completep', 16, 4) == {**same, 'hidden_lr': 1 / 16, 'output_init_var': 1.0, 'output_mult': 1 / 16, 'residual': 0.25}
    # 基准模型上三种一样；深度只改 CompleteP 的残差分支，μP 和标准参数化不看深度
    assert rules('sp', 1) == rules('mup', 1) == rules('completep', 1, 1)
    assert rules('sp', 16, 4) == rules('sp', 16) and rules('mup', 16, 4) == rules('mup', 16)
    assert rules('completep', 16) == rules('mup', 16)
    # 比基准窄也可以：m_w = 1/2 时倍数反过来
    assert rules('mup', 0.5)['hidden_lr'] == 2.0 and rules('sp', 0.5)['output_init_var'] == 2.0
    # 每次返回新的 dict，改了不影响下一次
    r = rules('mup', 16)
    r['hidden_lr'] = 0
    assert rules('mup', 16)['hidden_lr'] == 1 / 16


def test_depth_scaling_is_table_1_for_any_alpha():
    # 2505.01618 v4 表 1：残差分支乘 m_L^(−α)，隐藏层的 Adam 学习率乘 m_L^(α−1)；CompleteP 是 α = 1，α = 0.5 是 1/√L
    assert depth_scaling(16, 1) == (1 / 16, 1.0)
    assert depth_scaling(16, 0.5) == (0.25, 0.25)
    assert depth_scaling(16, 0.75) == (0.125, 0.5)
    assert depth_scaling(1, 0.5) == (1.0, 1.0)
    assert depth_scaling(4, 1.0) == (rules('completep', 1, 4)['residual'], 1.0)
    for bad in (0.4999, 1.0001, 0, 2, float('nan'), float('inf'), True, np.True_, '1'):
        with pytest.raises(ValueError, match=rf'^alpha must be in \[0\.5, 1\], got {re.escape(_js(bad))}$'):
            depth_scaling(16, bad)


def _compare_rows():
    """读本页 mdx 里 <Compare> 的三行，cells 是 JS 的单引号字符串（\\\\ 是一个反斜杠），和 Python 的字面量写法一样"""
    rows = {}
    with open(MDX, encoding='utf-8') as f:
        for m in re.finditer(r"\{ name: '([^']+)', cells: (\[.*?\]) \}", f.read()):
            rows[m.group(1)] = ast.literal_eval(m.group(2))
    return rows


def test_the_compare_cells_are_the_rules():
    rows = _compare_rows()
    assert list(rows) == ['标准参数化', 'μP', 'CompleteP']
    # 每一列的写法换成倍数，m_w = 16、m_L = 4
    cols = [
        ('hidden_lr', {'$\\eta_0$': 1.0, '$\\eta_0/m_w$': 1 / 16}),
        ('output_init_var', {'$\\sigma_0^2/m_w$': 1 / 16, '$\\sigma_0^2$': 1.0}),
        ('output_mult', {'1': 1.0, '$1/m_w$': 1 / 16}),
        ('residual', {'1': 1.0, '$1/m_L$': 0.25}),
    ]
    for (name, cells), param in zip(rows.items(), PARAMS):
        r = rules(param, 16, 4)
        assert len(cells) == 5, name
        for (key, read), cell in zip(cols, cells):
            assert read[cell] == r[key], (name, key, cell)
    # weight decay 一列：比例 B/(ηλD) 不变时，学习率乘 1/m_w 就要 λ 乘 m_w（2405.13698 v3 式 (15)、2505.01618 v4 表 1，
    # 2203.03466 的 mup 库 v1.0.0 给 torch 的 AdamW 也这样做）；标准参数化的学习率不变，λ 也不变
    assert [c[4] for c in rows.values()] == ['$\\lambda_0$', '$\\lambda_0 m_w$', '$\\lambda_0 m_w$']
    B, eta0, lam0, D = 2.0 ** 18, 1e-3, 0.1, 1.22e10
    for cells, param in zip(rows.values(), PARAMS):
        lam = weight_decay_for(timescale_ratio(B, eta0, lam0, D), B, eta0 * adam_lrs(1, param, 16, 4)['hidden'], D)
        # 1/16 和 16 都是 2 的幂，乘除只差末位；容差 10⁻¹⁵，三行实测都是 0
        assert abs(lam - lam0 * {'$\\lambda_0$': 1, '$\\lambda_0 m_w$': 16}[cells[4]]) <= 1e-15, param


def test_table_3_and_table_8_give_the_same_output_layer_under_adam():
    # 表 8 的输出层权重方差 σ²、乘 c、Adam 学习率 η；表 3 不乘，权重是 cW（方差 c²σ²），学习率 cη。
    # Adam 的一步不看梯度的尺度（不算 ε），所以两种写法的输出一步步一样
    rng = np.random.default_rng(3)
    a = np.abs(rng.standard_normal((N_SAMPLES, 256)))
    y = rng.standard_normal((N_SAMPLES, D_OUT))
    c, eta = 1 / 4, 1e-2
    W8 = rng.standard_normal((D_OUT, 256)) / math.sqrt(64)
    W3 = c * W8
    b1, b2, _ = ADAM
    st = {8: [np.zeros_like(W8), np.zeros_like(W8)], 3: [np.zeros_like(W8), np.zeros_like(W8)]}
    for t in range(1, 6):
        f8, f3 = c * a @ W8.T, a @ W3.T
        # 两种写法的输出只差舍入；容差 10⁻¹²，5 步实测 0（逐位一样，两个环境一样）
        np.testing.assert_allclose(f8, f3, rtol=0, atol=1e-12)
        for k, f, mult, lr in ((8, f8, c, eta), (3, f3, 1.0, c * eta)):
            g = mult * ((f - y) / y.size).T @ a
            m, v = st[k]
            m[:] = b1 * m + (1 - b1) * g
            v[:] = b2 * v + (1 - b2) * g * g
            step = lr * (m / (1 - b1 ** t)) / np.sqrt(v / (1 - b2 ** t))
            if k == 8:
                W8 = W8 - step
            else:
                W3 = W3 - step
    # 第 5 步走完以后也一样
    np.testing.assert_array_equal(c * a @ W8.T, a @ W3.T)


def test_adam_lrs_and_the_calc_answer():
    # 代理宽 256、深 2，学习率 10⁻²；目标宽 4096、深 32：m_w = m_L = 16
    assert adam_lrs(1e-2, 'mup', 4096 / 256) == {'embedding': 1e-2, 'hidden': 6.25e-4, 'output': 1e-2}
    assert adam_lrs(1e-2, 'sp', 16) == {'embedding': 1e-2, 'hidden': 1e-2, 'output': 1e-2}
    assert adam_lrs(1e-2, 'completep', 16, 32 / 2) == {'embedding': 1e-2, 'hidden': 6.25e-4, 'output': 1e-2}
    assert rules('completep', 16, 16)['residual'] == 1 / 16
    # α = 0.5：残差分支乘 1/4，隐藏层的学习率再乘 1/4
    res, lr = depth_scaling(16, 0.5)
    assert (res, 6.25e-4 * lr) == (0.25, 1.5625e-4)
    # 表 3 的写法：输出层的 Adam 学习率也是 6.25e-4，初始化方差是基准的 1/256
    assert 1e-2 / 16 == 6.25e-4 and 1 / 16 ** 2 == 1 / 256
    with pytest.raises(ValueError, match=rf'^eta0 must be a positive finite number, got 0$'):
        adam_lrs(0, 'mup', 16)


def test_the_gpt3_example_numbers():
    # 2203.03466 v2 §7.4：目标 6.7B、代理 40M，是它的 168 倍（6.7e9 / 40e6 = 167.5）；
    # 附录 F.4 的式子 s(t₁N₁ + t₂N₂)/(ST)：4B token 试 350 次、16B token 试 117 次，预训练 300B token，算出 6.5%，论文写 7%
    assert 6.7e9 / 40e6 == 167.5 and round(6.7e9 / 40e6) == 168
    share = 40e6 * (4e9 * 350 + 16e9 * 117) / (6.7e9 * 300e9)
    assert f'{share:.1%}' == '6.5%' and round(share, 2) == 0.07


def test_the_timescale_ratio_and_weight_decay():
    # 610M、每个参数 20 个 token：D = 1.22e10；batch 128 个 2048 token 的序列和 η = 10⁻³ 是本页的取法；比例取 2505.13738 v2 图 2 的 0.21
    B, D, eta = 128 * 2048, 20 * 610e6, 1e-3
    assert (B, D) == (262144, 1.22e10)
    lam = weight_decay_for(0.21, B, eta, D)
    assert f'{lam:.2f}' == '0.10' and abs(lam - 0.10232) < 5e-6
    # 来回换算只差末位；容差 10⁻¹⁵，实测 0
    assert abs(timescale_ratio(B, eta, lam, D) - 0.21) <= 1e-15
    assert f'{weight_decay_for(0.21, 2 * B, eta, D):.2f}' == '0.20'
    # B 翻倍 λ 翻倍，D 翻倍 λ 减半，η 翻倍 λ 减半；B 和 D 换了位置就不对
    assert weight_decay_for(0.21, 2 * B, eta, D) == 2 * lam
    assert weight_decay_for(0.21, B, eta, 2 * D) == lam / 2
    assert weight_decay_for(0.21, B, 2 * eta, D) == lam / 2
    assert weight_decay_for(0.42, B, eta, D) == lam / 2
    assert weight_decay_for(0.21, D, eta, B) != lam
    # 2505.13738 v2 图 1 的拟合 1.084 (D/N)^(−0.527)：1 个 token 时 1.084，20 个 0.224，1000 个 0.028
    assert power_lines_ratio(1) == 1.084
    assert f'{power_lines_ratio(20):.3f}' == '0.224' and f'{power_lines_ratio(1000):.3f}' == '0.028'
    # N、B、η 不变，D 翻倍：比例按拟合变小，λ 乘上 2^(−1) · 2^0.527 = 2^(−0.473) ≈ 0.720
    r20, r40 = power_lines_ratio(20), power_lines_ratio(40)
    k = weight_decay_for(r40, B, eta, 2 * D) / weight_decay_for(r20, B, eta, D)
    # N、B、η 不变时 λ_opt 和 D 的 −1 + 0.527 = −0.473 次幂成正比；容差 10⁻¹⁵，实测 1.1 × 10⁻¹⁶
    assert round(-1 + 0.527, 12) == -0.473
    assert abs(k - 2 ** -0.473) < 1e-15 and f'{k:.3f}' == '0.720'


def test_deepseek_power_laws():
    # 2401.02954 v1 式 (1)，拟合用的算力从 1e17 到 2e19，在 1e20 上验证
    eta, B = deepseek_optimum(1e17)
    assert (f'{eta:.3g}', f'{B:.3g}') == ('0.00234', '1.06e+05')
    eta, B = deepseek_optimum(1e20)
    assert (f'{eta:.3g}', f'{B:.3g}') == ('0.000986', '1.02e+06')
    # 7B（30 层、宽 4096、序列 4096、2.0T token）：式 (2) 的 M 乘 D 是 C，拟合给 4.2e-4 和约 9.2e6 token，表 2 是 4.2e-4 和 2304 × 4096
    M = deepseek_flops_per_token(30, 4096, 4096)
    assert M == 72 * 30 * 4096 ** 2 + 12 * 30 * 4096 * 4096 == 42278584320
    eta, B = deepseek_optimum(M * 2.0e12)
    assert (f'{M * 2.0e12:.3g}', f'{eta:.2g}', f'{B:.2g}') == ('8.46e+22', '0.00042', '9.2e+06')
    assert 2304 * 4096 == 9437184
    # 67B（95 层、宽 8192）：3.1e-4 和约 2.1e7 token，表 2 是 3.2e-4 和 4608 × 4096
    eta, B = deepseek_optimum(deepseek_flops_per_token(95, 8192, 4096) * 2.0e12)
    assert (f'{eta:.2g}', f'{B:.2g}', 4608 * 4096) == ('0.00031', '2.1e+07', 18874368)
    # 后训练：2411.15124 v5 的 8B 用 5e-6，是 7B 预训练的 4.2e-4 的 1/84
    assert 4.2e-4 / 5e-6 == 84


# 固定种子 0、走 3 步、学习率 10⁻²，五个宽度上中间那个 d × d 矩阵的输出（ReLU 之前）变化的均方根，和走 1 步时模型输出的变化。
# 两个 Python 环境（numpy 2.4.6 和 2.5.5）实测逐位一样；容差 10⁻¹²，给别的平台的矩阵乘留出末位的差别
HIDDEN_SP = [0.41004931507485803, 0.6276336614329298, 1.104142825229995, 2.2172752507147315, 4.383095153617324]
HIDDEN_MUP = [0.41004931507485803, 0.4439516478579462, 0.42313244153618434, 0.41633648376411353, 0.427558219277622]
OUTPUT_SP = [0.42727420506047004, 1.0855464812593545, 2.7350618885755162, 6.989749394799608, 19.32504653115445]
OUTPUT_MUP = [0.42727420506047004, 0.4654129774692083, 0.4740017556194734, 0.436129686473035, 0.4399235172370165]


def test_coord_check_grows_with_width_under_sp_and_stays_flat_under_mup():
    sp, mup = coord_check('sp'), coord_check('mup')
    assert sp.shape == mup.shape == (5, 2)
    np.testing.assert_allclose(sp[:, 0], HIDDEN_SP, rtol=0, atol=1e-12)
    np.testing.assert_allclose(mup[:, 0], HIDDEN_MUP, rtol=0, atol=1e-12)
    # 标准参数化下每加宽一倍都变大，从 64 到 1024 是 10.7 倍；μP 下五个宽度都在 0.41 到 0.44 之间
    assert np.all(np.diff(sp[:, 0]) > 0) and f'{sp[-1, 0] / sp[0, 0]:.1f}' == '10.7'
    assert [f'{x:.2f}' for x in (sp[0, 0], sp[-1, 0])] == ['0.41', '4.38']
    assert {f'{x:.2f}' for x in mup[:, 0]} <= {'0.41', '0.42', '0.43', '0.44'}
    assert f'{mup[:, 0].min():.2f}' == '0.41' and f'{mup[:, 0].max():.2f}' == '0.44'
    # 走 1 步时的输出：标准参数化从 0.43 涨到 19.3，μP 在 0.43 到 0.47 之间
    sp1, mup1 = coord_check('sp', steps=1), coord_check('mup', steps=1)
    np.testing.assert_allclose(sp1[:, 1], OUTPUT_SP, rtol=0, atol=1e-12)
    np.testing.assert_allclose(mup1[:, 1], OUTPUT_MUP, rtol=0, atol=1e-12)
    assert np.all(np.diff(sp1[:, 1]) > 0)
    assert [f'{x:.2f}' for x in (sp1[0, 1], mup1[:, 1].min(), mup1[:, 1].max())] == ['0.43', '0.43', '0.47'] and f'{sp1[-1, 1]:.1f}' == '19.3'
    # 宽度等于基准（64）时三种参数化一模一样；深度为 1 倍时 CompleteP 就是 μP
    assert np.array_equal(sp[0], mup[0])
    assert np.array_equal(coord_check('completep'), mup)


@pytest.mark.parametrize('kw', [{'seed': 1}, {'seed': 2}, {'lr': 3e-3}, {'steps': 5}, {'widths': (32, 96, 512), 'base': 32}])
def test_coord_check_holds_for_other_seeds_rates_steps_and_widths(kw):
    sp, mup = coord_check('sp', **kw)[:, 0], coord_check('mup', **kw)[:, 0]
    # 标准参数化每次加宽都变大，到最宽时是最窄的 8 倍以上（宽 32 到 512 时 5 倍以上）；μP 的最大值不到最小值的 1.1 倍
    assert np.all(np.diff(sp) > 0)
    assert sp[-1] / sp[0] > (5 if 'widths' in kw else 8)
    assert mup.max() / mup.min() < 1.1
    assert np.array_equal(sp[0], mup[0])


def _torch_coord_check(param, d, steps, lr=1e-2, seed=0, base=64):
    """同一个初始化，用 float64 的 torch.optim.Adam（`torch` 2.12.0、2.15.0 默认的 β、ε）和自动求导走同样几步"""
    r = rules(param, d / base)
    rng = np.random.default_rng(seed)
    X = torch.tensor(rng.standard_normal((N_SAMPLES, D_IN)))
    Y = torch.tensor(rng.standard_normal((N_SAMPLES, D_OUT)))
    W = [rng.standard_normal((d, D_IN)) * math.sqrt(r['embedding_init_var'] / D_IN),
         rng.standard_normal((d, d)) * math.sqrt(r['hidden_init_var'] / base),
         rng.standard_normal((D_OUT, d)) * math.sqrt(r['output_init_var'] / base)]
    P = [torch.nn.Parameter(torch.tensor(w)) for w in W]
    opt = torch.optim.Adam([{'params': [P[0]], 'lr': lr * r['embedding_lr']},
                            {'params': [P[1]], 'lr': lr * r['hidden_lr']},
                            {'params': [P[2]], 'lr': lr * r['output_lr']}])

    def fwd():
        h = torch.relu(X @ P[0].T) @ P[1].T
        return h, r['output_mult'] * (torch.relu(h) @ P[2].T)

    with torch.no_grad():
        h0, f0 = fwd()
    for _ in range(steps):
        opt.zero_grad()
        _, f = fwd()
        (0.5 * ((f - Y) ** 2).mean()).backward()
        opt.step()
    with torch.no_grad():
        h, f = fwd()
    rms = lambda t: math.sqrt(float((t * t).mean()))
    return rms(h - h0), rms(f - f0)


def test_coord_check_is_torch_adam_in_float64():
    # `torch` 2.12.0、2.15.0 的 torch.optim.Adam 默认 β = (0.9, 0.999)、ε = 1e-8，和本文件的 ADAM 一样
    d = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))]).defaults
    assert (d['betas'], d['eps'], d['weight_decay'], d['amsgrad']) == ((0.9, 0.999), 1e-8, 0, False)
    assert ADAM == (0.9, 0.999, 1e-8)
    for param in PARAMS:
        for steps in (1, 3):
            for kw in ({}, {'lr': 3e-3, 'seed': 5}):
                ours = coord_check(param, widths=(64, 256), steps=steps, **kw)
                theirs = np.array([_torch_coord_check(param, d, steps, **kw) for d in (64, 256)])
                # 求导和 Adam 的运算顺序不同，末位不同；容差 10⁻¹²，实测最大 4.4 × 10⁻¹⁶（两个版本一样）
                np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-12)


def test_guards():
    for bad in ('SP', 'muP', 'CompleteP', '', None, 1, ['sp'], ('sp',)):
        with pytest.raises(ValueError, match=rf"^the parameterization is 'sp', 'mup' or 'completep', got {re.escape(repr(bad))}$"):
            rules(bad, 2)
        with pytest.raises(ValueError, match=r"^the parameterization is 'sp', 'mup' or 'completep', got "):
            coord_check(bad)
    for bad in BAD_POS:
        shown = re.escape(_js(bad))
        for name, call in (
            ('m_w', lambda v: rules('mup', v)),
            ('m_L', lambda v: rules('completep', 2, v)),
            ('m_L', lambda v: rules('sp', 2, v)),
            ('m_L', lambda v: depth_scaling(v, 1)),
            ('eta0', lambda v: adam_lrs(v, 'mup', 2)),
            ('ratio', lambda v: weight_decay_for(v, 1, 1, 1)),
            ('B', lambda v: weight_decay_for(1, v, 1, 1)),
            ('eta', lambda v: weight_decay_for(1, 1, v, 1)),
            ('D', lambda v: weight_decay_for(1, 1, 1, v)),
            ('B', lambda v: timescale_ratio(v, 1, 1, 1)),
            ('eta', lambda v: timescale_ratio(1, v, 1, 1)),
            ('lam', lambda v: timescale_ratio(1, 1, v, 1)),
            ('D', lambda v: timescale_ratio(1, 1, 1, v)),
            ('tpp', power_lines_ratio),
            ('C', deepseek_optimum),
            ('lr', lambda v: coord_check('sp', widths=(4,), lr=v, base=4)),
        ):
            with pytest.raises(ValueError, match=rf'^{name} must be a positive finite number, got {shown}$'):
                call(bad)
    # 接受的一侧：很小、很大的正数，NumPy 的数
    assert rules('mup', 2.0 ** -1000)['hidden_lr'] == 2.0 ** 1000 and rules('mup', np.float64(4))['hidden_lr'] == 0.25
    assert weight_decay_for(np.float32(0.5), 1, 1, 1) == 2 and power_lines_ratio(np.int64(1)) == 1.084
    for bad in (0, -1, 2.5, float('nan'), float('inf'), True, np.True_, '3'):
        shown = re.escape(_js(bad))
        for name, low, call in (
            ('a width', 1, lambda v: coord_check('sp', widths=(8, v), base=8)),
            ('steps', 1, lambda v: coord_check('sp', widths=(8,), steps=v, base=8)),
            ('base', 1, lambda v: coord_check('sp', widths=(8,), base=v)),
            ('n_layer', 1, lambda v: deepseek_flops_per_token(v, 1, 1)),
            ('d_model', 1, lambda v: deepseek_flops_per_token(1, v, 1)),
            ('l_seq', 1, lambda v: deepseek_flops_per_token(1, 1, v)),
        ):
            with pytest.raises(ValueError, match=rf'^{name} must be an integer of at least {low}, got {shown}$'):
                call(bad)
    for bad in (-1, 0.5, float('nan'), float('inf'), True, np.True_):
        with pytest.raises(ValueError, match=rf'^seed must be an integer of at least 0, got {re.escape(_js(bad))}$'):
            coord_check('sp', widths=(8,), seed=bad, base=8)
    with pytest.raises(ValueError, match=r'^at least one width$'):
        coord_check('sp', widths=())
    # 接受的一侧：宽 1、1 步、种子 0、基准 1，NumPy 的整数和 2.0 这样的整数值
    assert coord_check('mup', widths=(1,), steps=1, seed=0, base=1).shape == (1, 2)
    assert np.array_equal(coord_check('sp', widths=np.array([8, 16]), steps=np.int64(2), seed=np.int64(4), base=8.0),
                          coord_check('sp', widths=(8, 16), steps=2, seed=4, base=8))
    assert deepseek_flops_per_token(1, 1, 1) == 84 and deepseek_flops_per_token(np.int64(2), 1.0, 1) == 168
