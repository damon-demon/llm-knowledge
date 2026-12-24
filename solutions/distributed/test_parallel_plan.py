"""parallel_plan.py 的测试：可行的配置（t 整除头数和 4h、p 整除层数、N_DP·b 整除全局 batch、t·p·N_DP 是卡数，每一条单独不满足时都不可行），
每张卡的模型状态和 zero-fsdp 那一页的 112 / 38.5 / 26.25 / 14 GB（7B、8 张卡）、1,120 GB、≈155 GB 和 17.5 GB（70B、64 张卡）一样（也在那一页的正文里找），
t·p = 8 时是 140 / 48.125 / 32.8125 / 17.5 GB；一层的激活和 activation_recompute.py 的 activation_bytes、full_recompute_bytes 一样（按文件路径读，三种形状、
s 取 1,024 到 8,192、t 取 1、2、4、8、b 取 1 和 2），GPT-3 175B 的 2.87 GB、359 MB、107 MB、50.3 MB；第一级存的层数和 pipeline_schedules.py 的 closed_form 一样
（1F1B 的 p 取 1 到 8、m 取 1 到 24，交错的 v 取 2 到 4、m 是 p 的倍数），2205.05198 表 3 的 GPT-3 是 124 层；bubble 和 closed_form、micro_batches 一样，
7/39、7/23、7/15，卡数不变时 (N − N_DP)·b/B；HFU/MFU 的 40/39（附录 A 正文的 4bs²h，并在四种形状上核对 1 + s/(18h + 3s)，GPT-3 是 112/111；式 8 比式 7 是 14/13）、4/3，2104.04473 v5 表 1 那一行的 0.750 和 39.2%，PaLM 540B 的 1.25；
MFU 的 47.6%、44.2%、63.4%、48.8% 和 48.7%（也换一组形状和 H100 的峰值再算一次），params_flops.py 数出的 Llama 2 7B 和 184,320 个 GPU 小时给出 39.1%（也在 params-flops 那一页的正文里找）；
通信和 tensor_parallel.py 的 tp_comm_bytes、pipeline_schedules.py 的 p2p_bytes 一样，数据并行是 zero-fsdp 那一页的 2Ψ、(A + 1)Ψ、3AΨ（A 是累积的 micro-batch 数，本页的 m）乘 (N_DP − 1)/N_DP，
ZeRO-3 每个 micro-batch 420 GB，也换一组 Ψ、s、b、h、L 再核对一次；放得下的配置（p 一直试到层数，一个节点 4 张卡时没有 t = 8；也试了 b = 2、每张卡 60 GB，和 m < p 的 8 层小模型）；页面上计算题、对比题和「图示」一节的数（由图的孪生和本文件的函数算出，再在页面的源文件里找）；守卫的两侧；
图的孪生和 src/lib/parallel-plan.ts、tests/unit/parallel-plan.test.tsx 的读数在 60 种设定上逐个对上（读单元测试里的那张表和 lib 的常数来比），
每个读数离四舍五入的中点都在末位的 0.006 以外（按 Fraction 精确算），守卫和错误信息一样（每一句也在 lib 里找）。
纯 Python，不建进程组，不用网络；别的解法按文件路径读，不改 sys.path。"""
import importlib.util
import pathlib
import re
from fractions import Fraction

import pytest

from parallel_plan import (
    BYTES,
    FIG_BATCH,
    FIG_CONFIGS,
    FIG_GPUS,
    FIG_HBM,
    FIG_INIT,
    FIG_PSI,
    FIG_RECOMP_NAMES,
    FIG_RECOMPS,
    FIG_SHAPE,
    FIG_ZERO_NAMES,
    RECOMPUTES,
    SHARDED_FROM,
    _js,
    bubble_share,
    comm_bytes,
    feasible,
    figure_bubble,
    figure_check_config,
    figure_comm,
    figure_first_stage_layers,
    figure_fmt,
    figure_layer_act_at,
    figure_memory,
    figure_micro_batches,
    figure_pct,
    figure_ratio,
    figure_readouts,
    figure_state,
    figure_time,
    first_stage_layers,
    fitting_configs,
    hfu_over_mfu,
    layer_activation_bytes,
    mfu,
    model_state_bytes,
    step_shares,
    train_flops_per_token,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
GB = 10**9
PSI70 = 7 * 10**10
# 本页的 70B（Ψ 取 7 × 10¹⁰，激活按示意的 GPT 式的层算）：h = 8192、a = 64、L = 80，s = 4096、b = 1，64 张 80 GB 的卡，全局 batch 256 条序列
SHAPE = dict(s=4096, b=1, h=8192, a=64)
BAD_INTS = (0, -1, 1.5, float('nan'), float('inf'), True, '2')


def _load(rel, name):
    """按文件路径读别的解法（私有的模块名，不改 sys.path）"""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AR = _load('solutions/distributed/activation_recompute.py', '_activation_recompute_for_plan_test')
PS = _load('solutions/distributed/pipeline_schedules.py', '_pipeline_schedules_for_plan_test')
TP = _load('solutions/distributed/tensor_parallel.py', '_tensor_parallel_for_plan_test')
PF = _load('solutions/transformer/params_flops.py', '_params_flops_for_plan_test')


def page(rel):
    return (ROOT / 'src/content/topics' / rel).read_text(encoding='utf-8')


def test_feasible_checks_each_condition_on_its_own():
    # 图的五种配置都可行
    for t, p, n in FIG_CONFIGS:
        assert feasible(64, t, p, n, 64, 8192, 80, 256)
    # t 不整除头数（t = 3 也不整除 4h，t = 8、a = 12 只是不整除头数）；t 整除头数但不整除 4h（头比 4h 多的假想形状）；
    # p 不整除层数；N_DP·b 不整除全局 batch；t·p·N_DP 不是卡数
    assert not feasible(48, 3, 1, 16, 64, 8192, 80, 256) and not feasible(64, 8, 1, 8, 12, 8192, 80, 256)
    assert feasible(16, 16, 1, 1, 16, 4, 80, 256) and not feasible(16, 16, 1, 1, 16, 2, 80, 256)
    assert not feasible(48, 1, 3, 16, 64, 8192, 80, 256) and not feasible(48, 1, 5, 16, 64, 8192, 80, 256)
    assert feasible(40, 1, 5, 8, 64, 8192, 80, 256)
    assert not feasible(48, 1, 1, 48, 64, 8192, 80, 256)
    assert not feasible(64, 8, 1, 8, 64, 8192, 80, 256, b=3)
    assert feasible(64, 8, 1, 8, 64, 8192, 80, 256, b=2)
    assert not feasible(128, 8, 1, 8, 64, 8192, 80, 256) and not feasible(32, 8, 1, 8, 64, 8192, 80, 256)
    names = ('the number of GPUs', 'the tensor-parallel degree t', 'the number of stages p', 'the data-parallel degree N_DP', 'the number of heads a',
             'the hidden size h', 'the number of layers L', 'the global batch', 'the micro-batch size b')
    good = [64, 8, 1, 8, 64, 8192, 80, 256, 1]
    order = (0, 1, 2, 3, 4, 5, 6, 7, 8)
    for i, name in zip(order, names):
        for bad in BAD_INTS:
            args = list(good)
            args[i] = bad
            with pytest.raises(ValueError, match=f'^{re.escape(name)} must be a positive integer, got {re.escape(_js(bad))}$'):
                feasible(*args)


def test_model_states_match_zero_fsdp():
    zf = page('distributed/zero-fsdp.mdx')
    # 7B、8 张卡的数据并行（t = p = 1）：zero-fsdp 那一页的 112 / 38.5 / 26.25 / 14 GB
    seven = [sum(model_state_bytes(7 * 10**9, 1, 1, 8, z).values()) / GB for z in range(4)]
    assert seven == [112, Fraction(77, 2), Fraction(105, 4), 14]
    for s in (
        'DDP：$16\\Psi = 112$ GB',
        'ZeRO-1：$4\\Psi + 12\\Psi/N = 28 + 10.5 = 38.5$ GB',
        'ZeRO-2：$2\\Psi + 14\\Psi/N = 14 + 12.25 = 26.25$ GB',
        'ZeRO-3：$16\\Psi/N = 14$ GB',
    ):
        assert s in zf, s
    # 70B、64 张卡（zero-choose-70b）：1,120 GB、ZeRO-2 ≈ 155 GB、ZeRO-3 17.5 GB；ZeRO-1 是 293.125 GB（那一页没算）
    seventy = [sum(model_state_bytes(PSI70, 1, 1, 64, z).values()) / GB for z in range(4)]
    assert seventy == [1120, Fraction(2345, 8), Fraction(2485, 16), Fraction(35, 2)]
    assert round(float(seventy[2])) == 155
    for s in ('$16\\Psi = 1120$ GB', '$2\\Psi + 14\\Psi/64 = 140 + 15.3 \\approx 155$ GB', '$16\\Psi/64 = 17.5$ GB', '每卡模型状态约 $16\\Psi/64$'):
        assert s in zf, s
    # t·p = 8 的两种配置（8 × 1 × 8、4 × 2 × 8）一样：140 / 48.125 / 32.8125 / 17.5 GB；三项分开看
    for t, p in ((8, 1), (4, 2)):
        assert [sum(model_state_bytes(PSI70, t, p, 8, z).values()) / GB for z in range(4)] == [140, Fraction(385, 8), Fraction(525, 16), Fraction(35, 2)]
        st = [model_state_bytes(PSI70, t, p, 8, z) for z in range(4)]
        assert [(x['param'] / GB, x['grad'] / GB, x['optim'] / GB) for x in st] == [
            (Fraction(35, 2), Fraction(35, 2), 105),
            (Fraction(35, 2), Fraction(35, 2), Fraction(105, 8)),
            (Fraction(35, 2), Fraction(35, 16), Fraction(105, 8)),
            (Fraction(35, 16), Fraction(35, 16), Fraction(105, 8)),
        ]
    # ZeRO-3 时 t·p·N_DP = 64 张卡总是 16Ψ/64，不管怎样分
    for t, p, n in FIG_CONFIGS:
        assert sum(model_state_bytes(PSI70, t, p, n, 3).values()) == Fraction(16 * PSI70, 64)
    # 和 src/lib/zero.ts 的 BYTES_PER_PARAM、isSharded 一样
    zt = (ROOT / 'src/lib/zero.ts').read_text(encoding='utf-8')
    assert 'export const BYTES_PER_PARAM: Readonly<Record<ZeroState, number>> = { param: 2, grad: 2, optim: 12 };' in zt
    assert BYTES == {'param': 2, 'grad': 2, 'optim': 12} and SHARDED_FROM == {'optim': 1, 'grad': 2, 'param': 3}
    for bad in (-1, 4, 0.5, float('nan'), '1', None):
        with pytest.raises(ValueError, match=f'^the ZeRO stage is 0, 1, 2 or 3, got {re.escape(_js(bad))}$'):
            model_state_bytes(PSI70, 8, 1, 8, bad)
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=f'^the number of parameters must be a positive integer, got {re.escape(_js(bad))}$'):
            model_state_bytes(bad, 8, 1, 8, 1)
        with pytest.raises(ValueError, match=f'^the data-parallel degree N_DP must be a positive integer, got {re.escape(_js(bad))}$'):
            model_state_bytes(PSI70, 8, 1, bad, 1)


def test_layer_activations_match_activation_recompute():
    for h, a in ((12288, 96), (8192, 64), (64, 4)):
        for s in (1024, 2048, 4096, 8192):
            for t in (1, 2, 4, 8):
                for b in (1, 2):
                    none = AR.activation_bytes(s, b, h, a, t, sp=t > 1)
                    sel = AR.activation_bytes(s, b, h, a, t, sp=t > 1, selective=True)
                    assert layer_activation_bytes(s, b, h, a, t) == Fraction(sum(none.values()))
                    assert layer_activation_bytes(s, b, h, a, t, 'sel') == Fraction(sum(sel.values()))
                    assert layer_activation_bytes(s, b, h, a, t, 'full') == AR.full_recompute_bytes(s, b, h)
                    # t = 1 时开不开序列并行一样
                    if t == 1:
                        assert sum(AR.activation_bytes(s, b, h, a, 1, sp=True).values()) == sum(none.values())
    # GPT-3 175B（activation-recompute 那一页）：什么都不开 2.87 GB，t = 8 加序列并行 359 MB，再加选择性重算 107 MB，整层重算 50.3 MB
    sbh = 2048 * 12288
    assert layer_activation_bytes(2048, 1, 12288, 96) == 114 * sbh and round(114 * sbh / GB, 2) == 2.87
    assert layer_activation_bytes(2048, 1, 12288, 96, 8) == Fraction(57, 4) * sbh and round(57 * sbh / 4 / 10**6) == 359
    assert layer_activation_bytes(2048, 1, 12288, 96, 8, 'sel') == Fraction(17, 4) * sbh and round(17 * sbh / 4 / 10**6) == 107
    assert round(layer_activation_bytes(2048, 1, 12288, 96, 8, 'full') / 10**5) == 503
    # 本页的 70B：一层 sbh = 2²⁵，不重算 194sbh/t，选择性重算 34sbh/t，整层重算 2sbh；80 层
    sbh = 2**25
    assert layer_activation_bytes(**SHAPE, t=8) == Fraction(194 * sbh, 8) == 813_694_976
    assert [round(80 * layer_activation_bytes(**SHAPE, t=t, recompute=r) / 10**8) / 10 for t, r in ((8, 'none'), (4, 'none'), (1, 'none'), (8, 'sel'), (4, 'sel'), (1, 'sel'), (8, 'full'))] == [
        65.1, 130.2, 520.8, 11.4, 22.8, 91.3, 5.4]
    for bad in ('all', '', 'Sel', None, 1):
        with pytest.raises(ValueError, match=f'^the recompute mode is none, sel or full, got {re.escape(_js(bad))}$'):
            layer_activation_bytes(4096, 1, 8192, 64, 8, bad)
    for i, name in enumerate(('the sequence length s', 'the micro-batch size b', 'the hidden size h', 'the number of heads a', 'the tensor-parallel degree t')):
        for bad in BAD_INTS:
            args = [4096, 1, 8192, 64, 8]
            args[i] = bad
            with pytest.raises(ValueError, match=f'^{re.escape(name)} must be a positive integer, got {re.escape(_js(bad))}$'):
                layer_activation_bytes(*args)


def test_first_stage_layers_match_the_simulated_peak():
    # 1F1B：第一级最多存 min(m, p) 个 micro-batch（pipeline_schedules.py 的闭式，由模拟核对过），每个 L/p 层
    for p in range(1, 9):
        L = 840
        for m in range(1, 25):
            assert first_stage_layers(L, p, m) == PS.closed_form('1f1b', p, m)['peak'][0] * Fraction(L, p)
            assert first_stage_layers(L, p, m) == (L if m >= p else Fraction(L * m, p))
    # 交错：每个 chunk L/(pv) 层，m ≥ 2p 时是 L(1 + (p − 1)/(pv))
    for p in range(1, 9):
        for v in (2, 3, 4):
            L = 840 * v
            for m in range(p, 6 * p + 1, p):
                assert first_stage_layers(L, p, m, v) == PS.closed_form('inter', p, m, v)['peak'][0] * Fraction(L, p)
                if m >= 2 * p:
                    assert first_stage_layers(L, p, m, v) == L * (1 + Fraction(p - 1, p * v))
    # 2205.05198 v1 表 3 的 GPT-3：p = 8、3 个 chunk、96 层，第一级是 124 层的量（activation-recompute、pipeline-parallel 两页都写了）
    assert first_stage_layers(96, 8, 16, 3) == 124
    # 图的五种配置都是 m ≥ p，第一级都是 80 层的量
    for t, p, n in FIG_CONFIGS:
        assert first_stage_layers(80, p, 256 // n) == 80
    with pytest.raises(ValueError, match='^the interleaved schedule needs m to be a multiple of p, got m = 12, p = 8$'):
        first_stage_layers(96, 8, 12, 3)
    with pytest.raises(ValueError, match=r'^p·v must divide the layers, got L = 80, p·v = 24$'):
        first_stage_layers(80, 8, 16, 3)
    with pytest.raises(ValueError, match=r'^p·v must divide the layers, got L = 80, p·v = 3$'):
        first_stage_layers(80, 3, 6)
    assert first_stage_layers(96, 8, 8, 3) == 96 and first_stage_layers(80, 5, 7) == 80
    for i, name in enumerate(('the number of layers L', 'the number of stages p', 'the number of micro-batches m', 'the number of chunks v')):
        for bad in BAD_INTS:
            args = [96, 8, 16, 3]
            args[i] = bad
            with pytest.raises(ValueError, match=f'^{re.escape(name)} must be a positive integer, got {re.escape(_js(bad))}$'):
                first_stage_layers(*args)


def test_bubble_and_micro_batches():
    for p in range(1, 9):
        for m in range(1, 41):
            assert bubble_share(p, m) == PS.closed_form('1f1b', p, m)['share'] == PS.closed_form('gpipe', p, m)['share']
            assert bubble_share(p, m) == Fraction(p - 1, m + p - 1)
        for v in (1, 2, 3, 4):
            for m in range(p, 8 * p + 1, p):
                assert bubble_share(p, m, v) == PS.closed_form('inter', p, m, v)['share']
    # 全局 batch 256、b = 1、p = 8：N_DP = 8、16、32 时 m = 32、16、8，bubble 占一步的 7/39、7/23、7/15
    got = [(PS.micro_batches(256, n, 1), bubble_share(8, PS.micro_batches(256, n, 1))) for n in (8, 16, 32)]
    assert got == [(32, Fraction(7, 39)), (16, Fraction(7, 23)), (8, Fraction(7, 15))]
    assert [round(float(100 * x), 1) for _, x in got] == [17.9, 30.4, 46.7]
    # 卡数 N = 64 不变、t = 1（2104.04473 v5 §3.3.1）：p = N/N_DP，bubble 是理想时间的 (p − 1)/m = (N − N_DP)·b/B，N_DP 越大越小
    for n_dp, ideal, step in ((8, Fraction(7, 32), Fraction(7, 39)), (16, Fraction(3, 16), Fraction(3, 19)), (32, Fraction(1, 8), Fraction(1, 9))):
        p, m = 64 // n_dp, PS.micro_batches(256, n_dp, 1)
        assert Fraction(p - 1, m) == Fraction(64 - n_dp, 256) == ideal
        assert bubble_share(p, m) == step
    assert [round(float(100 * x), 1) for x in (Fraction(7, 32), Fraction(3, 16), Fraction(1, 8), Fraction(3, 19), Fraction(1, 9))] == [21.9, 18.8, 12.5, 15.8, 11.1]
    with pytest.raises(ValueError, match='^the interleaved schedule needs m to be a multiple of p, got m = 6, p = 4$'):
        bubble_share(4, 6, 2)
    for i, name in enumerate(('the number of stages p', 'the number of micro-batches m', 'the number of chunks v')):
        for bad in BAD_INTS:
            args = [4, 8, 2]
            args[i] = bad
            with pytest.raises(ValueError, match=f'^{re.escape(name)} must be a positive integer, got {re.escape(_js(bad))}$'):
                bubble_share(*args)


def test_hfu_over_mfu_and_the_published_utilisations():
    assert hfu_over_mfu(4096, 8192, 'none') == 1
    assert hfu_over_mfu(4096, 8192, 'sel') == Fraction(40, 39)
    assert hfu_over_mfu(4096, 8192, 'full') == Fraction(4, 3)
    assert hfu_over_mfu(2048, 12288, 'sel') == Fraction(112, 111)
    # 2205.05198 v1 附录 A 的正文：选择性重算每层多 QKᵀ 和乘上 V 各 2Bs²h（B 是 micro-batch，本页的 b），式 7 去掉词表那一项每层 72bsh² + 12bs²h；
    # 式 8 比式 7 每层多 12bs²h（这两个矩阵乘前向加反向的量），s/h = 1/2 时是 14/13，和正文对不上
    for s, h in ((4096, 8192), (2048, 12288), (8192, 4096), (1024, 25600)):
        assert hfu_over_mfu(s, h, 'sel') == 1 + Fraction(4 * s * s * h, 72 * s * h * h + 12 * s * s * h) == 1 + Fraction(s, 18 * h + 3 * s)
        assert (1 + Fraction(s, 3 * h)) / (1 + Fraction(s, 6 * h)) == 1 + Fraction(12 * s * s * h, 72 * s * h * h + 12 * s * s * h) > hfu_over_mfu(s, h, 'sel')
    assert (1 + Fraction(1, 3 * 2)) / (1 + Fraction(1, 6 * 2)) == Fraction(14, 13)
    # 2104.04473 v5 表 1 的 1T 那一行（h = 25600、L = 128、s = 2048、词表 51,200）：式 3（含重算的那遍前向）对 2205.05198 v1 附录 A 式 7 的模型 FLOPs
    h, L, s, V = 25600, 128, 2048, 51200
    model = 72 * (1 + Fraction(s, 6 * h) + Fraction(V, 12 * h * L))
    hardware = 96 * (1 + Fraction(s, 6 * h) + Fraction(V, 16 * h * L))
    ratio = model / hardware
    assert round(float(ratio), 6) == 0.750241 and round(float(ratio), 3) == 0.750
    assert round(float(Fraction(163, 312) * ratio * 100), 1) == 39.2 and round(163 / 312 * 100, 1) == 52.2
    # PaLM 540B（2204.02311 v5）：MFU 46.2%、HFU 57.8%，之比 1.25；反向重算 75% 的非 attention 前向 FLOPs 时是 (6 + 0.75 × 2)/6
    assert round(57.8 / 46.2, 2) == 1.25 == (6 + Fraction(3, 4) * 2) / 6
    for bad in ('all', 'Full', None):
        with pytest.raises(ValueError, match=f'^the recompute mode is none, sel or full, got {re.escape(_js(bad))}$'):
            hfu_over_mfu(4096, 8192, bad)
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=f'^the sequence length s must be a positive integer, got {re.escape(_js(bad))}$'):
            hfu_over_mfu(bad, 8192, 'sel')
        with pytest.raises(ValueError, match=f'^the hidden size h must be a positive integer, got {re.escape(_js(bad))}$'):
            hfu_over_mfu(4096, bad, 'sel')
    # 一步的时间（示意）：8 × 1 × 8 时没有 bubble，选择性重算 1/40，MFU 的上限 39/40；1 × 8 × 8 时 7/39 的 bubble
    assert step_shares(1, 32, 4096, 8192, 'sel') == {'compute': Fraction(39, 40), 'recomp': Fraction(1, 40), 'bubble': 0}
    assert step_shares(8, 32, 4096, 8192, 'sel') == {'compute': Fraction(32, 39) * Fraction(39, 40), 'recomp': Fraction(32, 39) / 40, 'bubble': Fraction(7, 39)}
    assert step_shares(8, 32, 4096, 8192, 'full')['compute'] == Fraction(32, 39) * Fraction(3, 4)
    assert step_shares(8, 32, 4096, 8192, 'none') == {'compute': Fraction(32, 39), 'recomp': 0, 'bubble': Fraction(7, 39)}
    assert step_shares(8, 32, 4096, 8192, 'none', 2)['bubble'] == Fraction(7, 71)
    # 别的 s、h：s = 1024、h = 25600 时选择性重算的比值是 1 + s/(18h + 3s)
    r = 1 + Fraction(1024, 18 * 25600 + 3 * 1024)
    assert step_shares(4, 8, 1024, 25600, 'sel') == {'compute': Fraction(8, 11) / r, 'recomp': Fraction(8, 11) - Fraction(8, 11) / r, 'bubble': Fraction(3, 11)}


def test_mfu_from_throughput():
    # 本页的计算题（示意的吞吐）：70B、s = 4096，64 张 A100 每秒 21,000 个 token
    flops = train_flops_per_token(PSI70, 80, 4096, 8192)
    assert flops == 452_212_254_720 == 6 * PSI70 + 12 * 80 * 4096 * 8192
    assert round(float(Fraction(12 * 80 * 4096 * 8192, 6 * PSI70)) * 100, 2) == 7.67
    m = mfu(flops, 21000, 64, 312e12)
    assert [round(float(x) * 100, 1) for x in (m, mfu(6 * PSI70, 21000, 64, 312e12), m * hfu_over_mfu(4096, 8192, 'full'), m * hfu_over_mfu(4096, 8192, 'sel'))] == [47.6, 44.2, 63.4, 48.8]
    assert m == Fraction(452_212_254_720 * 21000, 64 * 312 * 10**12)
    # 40/39 只算 Transformer 层（它们的参数是 12Lh²），48.8% 是上限；按 MFU 的 6Ψ + 12Lsh 加上选择性重算每个 token 多出的 4Lsh 是 48.7%
    assert round(float(m * (flops + 4 * 80 * 4096 * 8192) / flops) * 100, 1) == 48.7 and '$4Lsh$ 是 48.7%（本页推的）' in page('distributed/parallelism-planning.mdx')
    # 别的形状和峰值：7B、32 层、s = 2048、h = 4096；H100 的 989 TFLOP/s
    assert train_flops_per_token(7 * 10**9, 32, 2048, 4096) == 6 * 7 * 10**9 + 12 * 32 * 2048 * 4096
    assert mfu(6 * PSI70, 21000, 64, 989 * 10**12) == Fraction(6 * PSI70 * 21000, 64 * 989 * 10**12)
    # params-flops 那一页：Llama 2 7B 按 6ND 和 184,320 个 A100 GPU 小时是 39.1%；参数个数用 params_flops.py 数（按文件路径读）
    llama2 = {'d': 4096, 'layers': 32, 'vocab': 32000, 'heads': 32, 'kv_heads': 32, 'head_dim': 128, 'd_ff': 11008, 'gated': True, 'norm': 'rms', 'tied': False}
    n = PF.count_params(llama2)
    assert n == 6_738_415_616
    llama_mfu = mfu(6 * n, Fraction(2 * 10**12, 184320 * 3600), 1, 312 * 10**12)
    assert round(float(llama_mfu) * 100, 1) == 39.1
    pf = page('transformer/params-flops.mdx')
    for s in ('$N = 6{,}738{,}415{,}616$', '$$\\text{MFU} = \\frac{1.22\\times10^{14}}{312\\times10^{12}} = 39.1\\%$$', '184,320'):
        assert s in pf, s
    for bad in (0, -1, float('nan'), float('inf'), True, '1'):
        for i, name in ((0, 'the FLOPs per token'), (1, 'the tokens per second'), (3, 'the peak FLOPs per second')):
            args = [flops, 21000, 64, 312e12]
            args[i] = bad
            with pytest.raises(ValueError, match=f'^{name} must be a positive finite number, got {re.escape(_js(bad))}$'):
                mfu(*args)
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=f'^the number of GPUs must be a positive integer, got {re.escape(_js(bad))}$'):
            mfu(flops, 21000, bad, 312e12)
        with pytest.raises(ValueError, match=f'^the number of layers L must be a positive integer, got {re.escape(_js(bad))}$'):
            train_flops_per_token(PSI70, bad, 4096, 8192)


def test_comm_matches_tensor_parallel_pipeline_and_zero_fsdp():
    for t, p, n in FIG_CONFIGS + ((2, 4, 8), (4, 4, 4)):
        m = PS.micro_batches(256, n, 1)
        for zero in range(4):
            for r in RECOMPUTES:
                c = comm_bytes(PSI70, 4096, 1, 8192, 80, t, p, n, m, zero, r)
                # 张量并行：tensor_parallel.py 的 tp_comm_bytes 是每个 micro-batch 的，乘 m；整层重算 6 次 all-reduce
                assert c['tp'] == m * Fraction(TP.tp_comm_bytes(1, 4096, 8192, t, 80 // p, recompute=r == 'full')['total'])
                # 流水线：pipeline_schedules.py 的 p2p_bytes 是一个 micro-batch 一个方向的
                assert c['pp'] == (m * PS.p2p_bytes(1, 4096, 8192, t) if p > 1 else 0)
                # 数据并行：zero-fsdp 那一页的 2Ψ、(A + 1)Ψ、3AΨ（A 是累积的 micro-batch 数，这里是 m），在 Ψ/(tp) 上，乘 (N_DP − 1)/N_DP 和 2 字节
                times = {0: 2, 1: 2, 2: m + 1, 3: 3 * m}[zero]
                assert c['dp'] == times * Fraction(PSI70, t * p) * Fraction(n - 1, n) * 2
    zf = page('distributed/zero-fsdp.mdx')
    assert 'DDP / ZeRO-1 仍为 $2\\Psi$，ZeRO-2 约 $(A+1)\\Psi$，ZeRO-3 约 $3A\\Psi$' in zf
    # zero-choose-70b：ZeRO-3 每个 micro-batch 每卡发约 420 GB（3Ψ × 2 字节，不计 (N_DP − 1)/N_DP）
    c = comm_bytes(PSI70, 4096, 1, 8192, 80, 1, 1, 64, 4, 3)
    assert c['dp'] * Fraction(64, 63) / 4 == 420 * GB and '每个 micro-batch 每卡要发出约 420 GB' in zf
    # 8 × 1 × 8 的张量并行：每层每个 micro-batch 4 次，每次 2 × 7/8 × bsh 个元素（2104.04473 v5 §3.2 的 8bsh(t − 1)/t），32 个 micro-batch、80 层
    assert comm_bytes(PSI70, 4096, 1, 8192, 80, 8, 1, 8, 32, 1, 'sel')['tp'] == 32 * 80 * 8 * 2**25 * Fraction(7, 8) * 2
    # 页面上对比题的数
    got = {cfg: comm_bytes(PSI70, 4096, 1, 8192, 80, *cfg, 32, 1, 'sel') for cfg in ((8, 1, 8), (4, 2, 8), (1, 8, 8))}
    assert [round(float(got[c]['tp']) / 10**9) for c in got] == [1203, 515, 0]
    assert {round(float(got[c]['dp']) / 10**8) for c in got} == {306}
    assert [round(float(got[c]['pp']) / 10**6) for c in got] == [0, 537, 2147]
    assert got[(4, 2, 8)]['tp'] == got[(8, 1, 8)]['tp'] * Fraction(3, 7)
    for bad in BAD_INTS:
        with pytest.raises(ValueError, match=f'^the number of micro-batches m must be a positive integer, got {re.escape(_js(bad))}$'):
            comm_bytes(PSI70, 4096, 1, 8192, 80, 8, 1, 8, bad, 1)
        with pytest.raises(ValueError, match=f'^the bytes per element must be a positive integer, got {re.escape(_js(bad))}$'):
            comm_bytes(PSI70, 4096, 1, 8192, 80, 8, 1, 8, 32, 1, 'sel', bad)
    with pytest.raises(ValueError, match='^the ZeRO stage is 0, 1, 2 or 3, got 4$'):
        comm_bytes(PSI70, 4096, 1, 8192, 80, 8, 1, 8, 32, 4)
    with pytest.raises(ValueError, match='^the recompute mode is none, sel or full, got off$'):
        comm_bytes(PSI70, 4096, 1, 8192, 80, 8, 1, 8, 32, 1, 'off')
    assert comm_bytes(PSI70, 4096, 1, 8192, 80, 8, 1, 8, 32, 1, nbytes=4)['dp'] == 2 * comm_bytes(PSI70, 4096, 1, 8192, 80, 8, 1, 8, 32, 1)['dp']
    # 别的 Ψ、s、b、h、L：7B、s = 2048、b = 2、h = 4096、32 层，4 × 2 × 8、16 个 micro-batch、ZeRO-2、整层重算
    c = comm_bytes(7 * 10**9, 2048, 2, 4096, 32, 4, 2, 8, 16, 2, 'full')
    assert c['tp'] == 16 * Fraction(TP.tp_comm_bytes(2, 2048, 4096, 4, 16, recompute=True)['total'])
    assert c['pp'] == 16 * PS.p2p_bytes(2, 2048, 4096, 4)
    assert c['dp'] == 17 * Fraction(7, 8) * Fraction(7 * 10**9, 8) * 2


def test_fitting_configs_and_the_memory_calc_answer():
    fits = lambda z, r: [(t, p, n) for t, p, n, _ in fitting_configs(64, PSI70, 4096, 1, 8192, 64, 80, 256, 80 * GB, z, r)]
    assert fits(1, 'sel') == [(2, 8, 4), (2, 16, 2), (4, 2, 8), (4, 4, 4), (4, 8, 2), (4, 16, 1), (8, 1, 8), (8, 2, 4), (8, 4, 2), (8, 8, 1)]
    assert fits(3, 'sel') == [(2, 1, 32), (2, 2, 16), (2, 4, 8), (2, 8, 4), (2, 16, 2), (4, 1, 16), (4, 2, 8), (4, 4, 4), (4, 8, 2), (4, 16, 1), (8, 1, 8), (8, 2, 4), (8, 4, 2), (8, 8, 1)]
    assert fits(3, 'full')[:3] == [(1, 1, 64), (1, 2, 32), (1, 4, 16)]
    assert fits(0, 'none') == [] and (8, 1, 8) not in fits(3, 'none')
    # gpus_per_node 限制 t：一个节点 4 张卡时没有 t = 8
    assert all(t <= 4 for t, _, _, _ in fitting_configs(64, PSI70, 4096, 1, 8192, 64, 80, 256, 80 * GB, 1, 'sel', gpus_per_node=4))
    # p 一直试到层数：8 层、8 张卡的小模型每一级一层的 1 × 8 × 1 也在里面
    small = [(t, p, n) for t, p, n, _ in fitting_configs(8, 8 * 10**6, 128, 1, 64, 8, 8, 8, 80 * GB, 1, 'none')]
    assert small == [(1, 1, 8), (1, 2, 4), (1, 4, 2), (1, 8, 1), (2, 1, 4), (2, 2, 2), (2, 4, 1), (4, 1, 2), (4, 2, 1), (8, 1, 1)]
    total = {(t, p, n): x for t, p, n, x in fitting_configs(64, PSI70, 4096, 1, 8192, 64, 80, 256, 80 * GB, 1, 'sel')}
    assert round(float(total[(8, 1, 8)]) / 10**8) / 10 == 59.5 and round(float(total[(4, 2, 8)]) / 10**8) / 10 == 70.9
    # b = 2、每张卡 60 GB：m = 256/(2N_DP)，激活是 b = 1 时的两倍
    b2 = [(t, p, n, round(float(x) / 10**8) / 10) for t, p, n, x in fitting_configs(64, PSI70, 4096, 2, 8192, 64, 80, 256, 60 * GB, 1, 'sel')]
    assert b2 == [(8, 2, 4, 53.4), (8, 4, 2, 44.7), (8, 8, 1, 40.3)]
    # 8 层、8 张卡、全局 batch 8、b = 2：1 × 8 × 1 时 m = 4 < p = 8，第一级存 4 个 micro-batch、每个 1 层
    tiny = {(t, p, n): x for t, p, n, x in fitting_configs(8, 8 * 10**6, 128, 2, 64, 8, 8, 8, 80 * GB, 1, 'none')}
    assert tiny[(1, 8, 1)] == 16 * 10**6 + 4 * layer_activation_bytes(128, 2, 64, 8, 1, 'none') == 23_471_104
    # 计算题：两种配置在 DDP 到 ZeRO-3、三种重算下每张卡的合计（GB）
    def per_gpu(t, p, n, z, r):
        m = 256 // n
        return sum(model_state_bytes(PSI70, t, p, n, z).values()) + first_stage_layers(80, p, m) * layer_activation_bytes(**SHAPE, t=t, recompute=r)
    table = {(t, p): [[round(float(per_gpu(t, p, 8, z, r)) / 10**8) / 10 for r in RECOMPUTES] for z in range(4)] for t, p in ((8, 1), (4, 2))}
    assert table[(8, 1)] == [[205.1, 151.4, 145.4], [113.2, 59.5, 53.5], [97.9, 44.2, 38.2], [82.6, 28.9, 22.9]]
    assert table[(4, 2)] == [[270.2, 162.8, 145.4], [178.3, 70.9, 53.5], [163.0, 55.6, 38.2], [147.7, 40.3, 22.9]]
    with pytest.raises(ValueError, match='^the memory per GPU must be a positive finite number, got 0$'):
        fitting_configs(64, PSI70, 4096, 1, 8192, 64, 80, 256, 0, 1, 'sel')
    with pytest.raises(ValueError, match='^the GPUs per node must be a positive integer, got 0$'):
        fitting_configs(64, PSI70, 4096, 1, 8192, 64, 80, 256, 80 * GB, 1, 'sel', gpus_per_node=0)


# 和 tests/unit/parallel-plan.test.tsx 的 TABLE 一样：每种配置一行，每一项是「ZeRO 的级、重算的档」后面参数/梯度/优化器状态/激活/合计/放不放得下/bubble/重算/计算/张量并行/数据并行/流水线
KEYS = ('param', 'grad', 'optim', 'act', 'total', 'fit', 'bubble', 'recomp', 'compute', 'tp', 'dp', 'pp')


def _line(ci):
    items = []
    for z in range(4):
        for ri in range(3):
            r = figure_readouts(ci, z, ri)
            items.append(f'{z}{ri}:' + '/'.join(r[k] for k in KEYS).replace('\u00a0', ' '))
    return ' '.join(items)


# 孪生的比例和精确值的差：60 种设定上测得最大 1.8e-16，取它的 50 倍以上（字节数一点不差）
ATOL = 1e-14


def _mid(v):
    """v（> 0，精确的 Fraction）取三位有效数字时离进位的中点有多远，以末位为单位"""
    e = 0
    while v * Fraction(10) ** (2 - e) >= 1000:
        e += 1
    while v * Fraction(10) ** (2 - e) < 100:
        e -= 1
    x = v * Fraction(10) ** (2 - e)
    return abs(x - int(x) - Fraction(1, 2))


def _exact(ci, z, ri):
    """精确值（Fraction）：主区的函数在图的设定上"""
    t, p, n = FIG_CONFIGS[ci]
    r = FIG_RECOMPS[ri]
    m = FIG_BATCH // n
    st = model_state_bytes(FIG_PSI, t, p, n, z)
    act = first_stage_layers(80, p, m) * layer_activation_bytes(4096, 1, 8192, 64, t, r)
    mem = {**st, 'act': act, 'total': sum(st.values()) + act}
    return mem, step_shares(p, m, 4096, 8192, r), comm_bytes(FIG_PSI, 4096, 1, 8192, 80, t, p, n, m, z, r)


def test_figure_settings_and_table_match_the_typescript():
    assert (FIG_PSI, FIG_SHAPE, FIG_GPUS, FIG_BATCH, FIG_HBM) == (7 * 10**10, {'h': 8192, 'a': 64, 'L': 80, 's': 4096, 'b': 1}, 64, 256, 80e9)
    assert FIG_CONFIGS == ((1, 1, 64), (8, 1, 8), (4, 2, 8), (1, 8, 8), (8, 8, 1))
    assert FIG_ZERO_NAMES == ('DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3') and FIG_RECOMPS == RECOMPUTES == ('none', 'sel', 'full')
    assert FIG_RECOMP_NAMES == {'none': '不重算', 'sel': '选择性重算', 'full': '整层重算'} and FIG_INIT == {'c': 1, 'z': 1, 'r': 1}
    unit = (ROOT / 'tests/unit/parallel-plan.test.tsx').read_text(encoding='utf-8')
    table = re.search(r"const TABLE = `([^`]*)`\.split\('\\n'\);", unit).group(1).split('\n')
    assert [_line(ci) for ci in range(5)] == table
    lib = (ROOT / 'src/lib/parallel-plan.ts').read_text(encoding='utf-8')
    for const in ('export const PP_PSI = 70_000_000_000;', 'export const PP_SHAPE = { h: 8192, a: 64, L: 80, s: 4096, b: 1 } as const;', 'export const PP_GPUS = 64;',
                  'export const PP_BATCH = 256;', 'export const PP_HBM = 80e9;', "export const PP_ZERO_NAMES: readonly string[] = ['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3'];",
                  "export const PP_RECOMPS: readonly PpRecomp[] = ['none', 'sel', 'full'];",
                  "export const PP_RECOMP_NAMES: Readonly<Record<PpRecomp, string>> = { none: '不重算', sel: '选择性重算', full: '整层重算' };",
                  'export const PP_INIT = { c: 1, z: 1, r: 1 } as const;'):
        assert const in lib, const
    cfgs = re.search(r'export const PP_CONFIGS: readonly PpConfig\[\] = \[\n((?:  \{ t: \d+, p: \d+, n: \d+ \},\n)+)\];', lib).group(1)
    assert re.findall(r'\{ t: (\d+), p: (\d+), n: (\d+) \}', cfgs) == [tuple(str(x) for x in c) for c in FIG_CONFIGS]
    # 默认的一格
    assert figure_readouts(1, 1, 1) == {
        'cfg': '8 × 1 × 8', 'm': '32', 'zero': 'ZeRO-1', 're': '选择性重算', 'param': '17.5\u00a0GB', 'grad': '17.5\u00a0GB', 'optim': '13.1\u00a0GB',
        'act': '11.4\u00a0GB', 'total': '59.5\u00a0GB', 'fit': '放得下', 'bubble': '0', 'recomp': '2.50%', 'compute': '97.5%', 'tp': '1.20\u00a0TB',
        'dp': '30.6\u00a0GB', 'pp': '0'}
    # 孪生按 TypeScript 的浮点运算算：字节数和精确值一样，比例差不到 ATOL；
    # 三位有效数字离进位的中点都在末位的 0.006 以外（换单位是乘 10³，不改有效数字），最近的是 1 × 1 × 64、ZeRO-1、整层重算的合计 298.49370912 GB
    worst, at, err = 1, None, 0
    exact_bytes = True
    for ci in range(5):
        t, p, n = FIG_CONFIGS[ci]
        for z in range(4):
            for ri in range(3):
                r = FIG_RECOMPS[ri]
                mem, time, comm = _exact(ci, z, ri)
                fig = {**figure_memory(t, p, n, z, r), **figure_comm(t, p, n, z, r)}
                for k, y in [*mem.items(), *comm.items()]:
                    exact_bytes = exact_bytes and Fraction(fig[k]) == y
                    if y:
                        d = _mid(y)
                        worst, at = min((worst, at), (d, (ci, z, ri, k)))
                ft = figure_time(t, p, n, r)
                for k, y in time.items():
                    err = max(err, abs(Fraction(ft[k]) - y))
                    if y:
                        d = _mid(100 * y)
                        worst, at = min((worst, at), (d, (ci, z, ri, k)))
    assert exact_bytes and err < ATOL
    assert worst > Fraction(6, 1000) and at == (0, 1, 2, 'total')
    assert worst == Fraction(629088, 10**8)
    assert _exact(0, 1, 2)[0]['total'] == 298_493_709_120


def test_figure_twins_have_the_same_guards_and_messages():
    for bad in ((0, 8, 8), (8, 1.5, 8), (8, 1, float('nan')), (-1, 8, 8), (True, 8, 8)):
        with pytest.raises(ValueError, match=f'^the parallel degrees t, p, N_DP must be positive integers, got {re.escape(", ".join(_js(x) for x in bad))}$'):
            figure_check_config(*bad)
    with pytest.raises(ValueError, match='^t must divide the heads a = 64, got t = 3$'):
        figure_check_config(3, 1, 8)
    with pytest.raises(ValueError, match='^p must divide the layers L = 80, got p = 3$'):
        figure_check_config(1, 3, 8)
    with pytest.raises(ValueError, match='^N_DP·b must divide the global batch 256, got N_DP = 3$'):
        figure_check_config(1, 1, 3)
    with pytest.raises(ValueError, match='^t·p·N_DP must be the 64 GPUs, got 8·1·4 = 32$'):
        figure_check_config(8, 1, 4)
    # N_DP = 256 时 N_DP·b 正好整除全局 batch，报的是卡数
    with pytest.raises(ValueError, match='^t·p·N_DP must be the 64 GPUs, got 1·1·256 = 256$'):
        figure_check_config(1, 1, 256)
    # 按这个顺序查：t 不整除头数时先报它
    with pytest.raises(ValueError, match='^t must divide the heads a = 64, got t = 3$'):
        figure_check_config(3, 3, 3)
    for t, p, n in FIG_CONFIGS:
        figure_check_config(t, p, n)
        assert figure_micro_batches(t, p, n) == 256 / n
    assert figure_layer_act_at(1, 1, 1, 1, 1, 'none') == 39
    for bad in (0, 1.5, float('nan')):
        with pytest.raises(ValueError, match=f'^the shape h, a, s, b must be positive integers, got 8192, 64, {re.escape(_js(bad))}, 1$'):
            figure_layer_act_at(8192, 64, bad, 1, 8, 'sel')
        with pytest.raises(ValueError, match=f'^the tensor-parallel degree must be a positive integer, got {re.escape(_js(bad))}$'):
            figure_layer_act_at(8192, 64, 4096, 1, bad, 'sel')
        with pytest.raises(ValueError, match=f'^the number of micro-batches m must be a positive integer, got {re.escape(_js(bad))}$'):
            figure_first_stage_layers(8, bad)
        with pytest.raises(ValueError, match=f'^the number of stages p must be a positive integer, got {re.escape(_js(bad))}$'):
            figure_bubble(bad, 8)
        with pytest.raises(ValueError, match=f'^the number of micro-batches m must be a positive integer, got {re.escape(_js(bad))}$'):
            figure_bubble(8, bad)
    for bad in ('all', '', 'Sel'):
        with pytest.raises(ValueError, match=f'^the recompute mode is none, sel or full, got {bad}$'):
            figure_layer_act_at(8192, 64, 4096, 1, 8, bad)
        with pytest.raises(ValueError, match=f'^the recompute mode is none, sel or full, got {bad}$'):
            figure_ratio(bad)
        with pytest.raises(ValueError, match=f'^the recompute mode is none, sel or full, got {bad}$'):
            figure_comm(8, 1, 8, 1, bad)
    for p in (0, 3, 160, 1.5):
        with pytest.raises(ValueError, match=f'^p must divide the layers L = 80, got p = {re.escape(_js(p))}$'):
            figure_first_stage_layers(p, 8)
    for bad in (-1, 4, 0.5, float('nan')):
        with pytest.raises(ValueError, match=f'^the ZeRO stage is 0, 1, 2 or 3, got {re.escape(_js(bad))}$'):
            figure_state(bad, 8, 1, 8)
        with pytest.raises(ValueError, match=f'^the ZeRO stage is 0, 1, 2 or 3, got {re.escape(_js(bad))}$'):
            figure_comm(8, 1, 8, bad, 'sel')
    assert [figure_ratio(r) for r in FIG_RECOMPS] == [1, (1 + 8192 / 73728) / (1 + 4096 / 49152), 4 / 3]
    # 进位到 1000 时换下一个单位；TB 没有下一个，999.5 TB 起不收
    # 正好在中点时取大的（1.125 是精确的二进制数），和 toPrecision 一样，不是银行家舍入
    assert [figure_fmt(x) for x in (0, 1e6, 999.4e6, 999.6e6, 1e9, 1.125e9, 298493709120, 999.6e9, 1653750000000, 999.4e12)] == [
        '0', '1.00\u00a0MB', '999\u00a0MB', '1.00\u00a0GB', '1.00\u00a0GB', '1.13\u00a0GB', '298\u00a0GB', '1.00\u00a0TB', '1.65\u00a0TB', '999\u00a0TB']
    for bad in (999999, 999.5e12, 1e15, -1, float('nan'), float('inf')):
        with pytest.raises(ValueError, match=rf'^bytes are 0 or in \[1e6, 999.5e12\), got {re.escape(_js(bad))}$'):
            figure_fmt(bad)
    assert [figure_pct(x) for x in (0, 1, 7 / 39, 1 / 33, 0.25, 1e-8)] == ['0', '100%', '17.9%', '3.03%', '25.0%', '0.00000100%']
    for bad in (9e-9, 1.0001, -0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^a share is 0 or in \[1e-8, 1\], got {re.escape(_js(bad))}$'):
            figure_pct(bad)
    for bad in (-1, 5, 0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^the configuration switch is an integer in \[0, 4\], got {re.escape(_js(bad))}$'):
            figure_readouts(bad, 1, 1)
    for bad in (-1, 4, 0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^the ZeRO switch is an integer in \[0, 3\], got {re.escape(_js(bad))}$'):
            figure_readouts(1, bad, 1)
    for bad in (-1, 3, 0.5, float('nan')):
        with pytest.raises(ValueError, match=rf'^the recompute switch is an integer in \[0, 2\], got {re.escape(_js(bad))}$'):
            figure_readouts(1, 1, bad)
    # _js 打印的数按字面核对
    assert [_js(x) for x in (0.5, 1.5, 1e15, 999.5e12, 9e-9, 1e20, 1e21, 1e-7, -1, True, 'x', float('-inf'))] == [
        '0.5', '1.5', '1000000000000000', '999500000000000', '9e-9', '100000000000000000000', '1e+21', '1e-7', '-1', 'true', 'x', '-Infinity']
    # 上面每一句错误信息在 src/lib/parallel-plan.ts 里也是这样写的（数换成 TypeScript 的插值）
    lib = (ROOT / 'src/lib/parallel-plan.ts').read_text(encoding='utf-8')
    for msg in ('the parallel degrees t, p, N_DP must be positive integers, got ${t}, ${p}, ${n}', 't must divide the heads a = ${a}, got t = ${t}',
                'N_DP·b must divide the global batch ${PP_BATCH}, got N_DP = ${n}',
                't·p·N_DP must be the ${PP_GPUS} GPUs, got ${t}·${p}·${n} = ${t * p * n}', 'the recompute mode is none, sel or full, got ${r}',
                'the shape h, a, s, b must be positive integers, got ${h}, ${a}, ${s}, ${b}', 'the tensor-parallel degree must be a positive integer, got ${t}',
                'p must divide the layers L = ${PP_SHAPE.L}, got p = ${p}', 'the number of micro-batches m must be a positive integer, got ${m}',
                'the ZeRO stage is 0, 1, 2 or 3, got ${z}', 'the number of stages p must be a positive integer, got ${p}',
                'bytes are 0 or in [1e6, 999.5e12), got ${x}', 'a share is 0 or in [1e-8, 1], got ${r}',
                'the configuration switch is an integer in [0, ${PP_CONFIGS.length - 1}], got ${ci}', 'the ZeRO switch is an integer in [0, 3], got ${z}',
                'the recompute switch is an integer in [0, 2], got ${ri}'):
        assert msg in lib, msg


def test_the_page_prints_the_numbers_computed_here():
    text = page('distributed/parallelism-planning.mdx')
    rd = {k: {n: v.replace('\u00a0', ' ') for n, v in figure_readouts(*k).items()} for k in ((1, 1, 1), (2, 1, 1), (3, 1, 1), (3, 1, 2), (0, 3, 2), (4, 0, 0), (4, 3, 0))}
    a, b, c = rd[(1, 1, 1)], rd[(2, 1, 1)], rd[(3, 1, 1)]
    # 图的 70B：Ψ 取 7 × 10¹⁰，激活按 80 层、h = 8192 的 GPT 式的层算，这样的层只有 12Lh² ≈ 6.44 × 10¹⁰ 个参数（计算题和说明框各写一次）
    assert 12 * 80 * 8192**2 == 64_424_509_440 and text.count('$12Lh^2 \\approx 6.44\\times10^{10}$') == 2
    full, z3 = rd[(3, 1, 2)], rd[(0, 3, 2)]
    # 对比题的「在图上看。」和「图示」一节的段落：每一句里的数都是图的读数
    for s in (
        f"每张卡的合计是 {a['total']}、{b['total']}、{c['total']}，最后一种放不下；激活是 {a['act']}、{b['act']}、{c['act']}，模型状态三种都是 48.1 GB。",
        f"bubble 是 {a['bubble']}、{b['bubble']}、{c['bubble']}，MFU 的上限是 {a['compute']}、{b['compute']}、{c['compute']}。",
        f"张量并行每张卡每步发 {a['tp']}、{b['tp']}、{c['tp']}，数据并行三种都是 {a['dp']}，流水线相邻两级之间每个方向 {a['pp']}、{b['pp']}、{c['pp']}。",
        f"换整层重算是 {full['total']}，放得下，MFU 的上限降到 {full['compute']}。",
        f"参数 {a['param']}、梯度 {a['grad']}、优化器状态 {a['optim']}、激活 {a['act']}，合计 {a['total']}，放得下；没有 bubble，重算多做的前向占一步的 {a['recomp']}，MFU 的上限是 {a['compute']}；张量并行每张卡每步发 {a['tp']}，数据并行 {a['dp']}。",
        f"拖到 1 × 8 × 8，激活是 {c['act']}，合计 {c['total']}，放不下，bubble 是 {c['bubble']}；再换整层重算，合计 {full['total']}，MFU 的上限降到 {full['compute']}。",
        f"1 × 1 × 64 只有 ZeRO-3 加整层重算放得下（{z3['total']}），数据并行每张卡每步发 {z3['dp']}；",
    ):
        assert s in text, s
    assert a['dp'] == b['dp'] == c['dp'] and a['bubble'] == '0' and b['fit'] == a['fit'] == '放得下' != c['fit']
    assert figure_fmt(sum(figure_memory(8, 1, 8, 1, 'sel')[k] for k in ('param', 'grad', 'optim'))) == '48.1\u00a0GB'
    # 1 × 1 × 64 只有 ZeRO-3 加整层重算放得下；8 × 8 × 1 没有数据并行，DDP 和 ZeRO-3 的读数一样（除了 ZeRO 的名字）
    assert [(z, r) for z in range(4) for r in range(3) if figure_readouts(0, z, r)['fit'] == '放得下'] == [(3, 2)]
    assert {n: v for n, v in rd[(4, 0, 0)].items() if n != 'zero'} == {n: v for n, v in rd[(4, 3, 0)].items() if n != 'zero'}
    # 4 × 2 × 8 对 8 × 1 × 8：张量并行的通信是 3/7，bubble 是 1/33；1 × 8 × 8 的激活是 8 × 1 × 8 的 8 倍
    shape = dict(psi=PSI70, s=4096, b=1, h=8192, L=80, n_dp=8, m=32, zero=1, recompute='sel')
    assert comm_bytes(t=4, p=2, **shape)['tp'] / comm_bytes(t=8, p=1, **shape)['tp'] == Fraction(3, 7)
    assert bubble_share(2, 32) == Fraction(1, 33) and Fraction(2 * 3, 4) == Fraction(3, 2) and Fraction(2 * 7, 8) == Fraction(7, 4)
    assert layer_activation_bytes(**SHAPE, t=1, recompute='sel') / layer_activation_bytes(**SHAPE, t=8, recompute='sel') == 8
    # 计算题：一层的激活和每张卡的合计（三位有效数字）、离 80 GB 还剩多少
    one = {(t, r): figure_fmt(float(layer_activation_bytes(**SHAPE, t=t, recompute=r))).replace('\u00a0', ' ') for t in (8, 4) for r in RECOMPUTES}
    assert one == {(8, 'none'): '814 MB', (4, 'none'): '1.63 GB', (8, 'sel'): '143 MB', (4, 'sel'): '285 MB', (8, 'full'): '67.1 MB', (4, 'full'): '67.1 MB'}
    for s in ('每层 814 MB', '每层 1.63 GB', '143 MB 和 285 MB', '67.1 MB，不随'):
        assert s in text, s
    def total(t, p, z, r):
        mem = sum(model_state_bytes(PSI70, t, p, 8, z).values()) + first_stage_layers(80, p, 32) * layer_activation_bytes(**SHAPE, t=t, recompute=r)
        return figure_fmt(float(mem)).replace('\u00a0', ' ')
    act80 = lambda t, r: figure_fmt(float(80 * layer_activation_bytes(**SHAPE, t=t, recompute=r))).replace('\u00a0', ' ')
    for s in (
        f"时三种做法是 {act80(8, 'none')}、{act80(8, 'sel')} 和 {act80(8, 'full')}",
        f"时是 {act80(4, 'none')}、{act80(4, 'sel')} 和 {act80(4, 'full')}",
        f"用 ZeRO-1 加选择性重算是 {total(8, 1, 1, 'sel')}，放得下；ZeRO-1 不重算 {total(8, 1, 1, 'none')}、ZeRO-3 不重算 {total(8, 1, 3, 'none')}，都放不下；ZeRO-2、ZeRO-3 加选择性重算是 {total(8, 1, 2, 'sel')} 和 {total(8, 1, 3, 'sel')}。",
        f"用 ZeRO-1 加选择性重算是 {total(4, 2, 1, 'sel')}，放得下；ZeRO-3 不重算 {total(4, 2, 3, 'none')}，放不下；ZeRO-2、ZeRO-3 加选择性重算是 {total(4, 2, 2, 'sel')} 和 {total(4, 2, 3, 'sel')}。",
        f"整层重算时两种配置一样，DDP {total(8, 1, 0, 'full')} 放不下，ZeRO-1 是 {total(8, 1, 1, 'full')}。",
    ):
        assert s in text, s
    assert [total(8, 1, z, 'full') for z in range(4)] == [total(4, 2, z, 'full') for z in range(4)]
    assert all(total(t, p, 0, r) not in ('放得下',) and float(total(t, p, 0, r).split()[0]) > 80 for t, p in ((8, 1), (4, 2)) for r in RECOMPUTES)
    # 「还有 20 GB 多」「只剩 9 GB 多」
    left = [80 * 10**9 - (sum(model_state_bytes(PSI70, t, p, 8, 1).values()) + 80 * layer_activation_bytes(**SHAPE, t=t, recompute='sel')) for t, p in ((8, 1), (4, 2))]
    assert 20 * 10**9 < left[0] < 21 * 10**9 and 9 * 10**9 < left[1] < 10 * 10**9
