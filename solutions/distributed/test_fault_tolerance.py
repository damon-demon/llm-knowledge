"""fault_tolerance.py 的测试：N 张卡的任务平均 M₁/N 出一次故障，Young 的一阶间隔 √(2δM) 和一阶估的损失 δ/τ + τ/(2M) + R/M（本页的核对值，δ 降到原来的 1/10 时
τ* 和前两项都降到原来的 1/√10，卡数变成原来的 10 倍、100 倍时前两项升到原来的 √10 倍、10 倍），指数分布下精确的损失（1302.3752 v2 §3 的式子，D = 0 时就是它引的 Daly 2006 的式 (20)；
在三组设定上和按指数分布抽故障时刻、固定种子的模拟比，每组 10 万段），它的最低点满足 e^{(τ+δ)/M}(1 − τ/M) = 1、和 R 无关、比 √(2δM) 短，在 13 个 M、5 个停顿上和每十倍 2,000 个点的暴力搜索比，
异步保存要 τ ≥ 写一次的时间（图的 180 种设定里有 18 种顶住，正好是 Young 的 τ* 比写一次短的那些），一阶估在 10 万张卡上不准，
本页计算题、开放题和对比题里的数（Llama 3 v3 §3.3.4、FT-HSDP 2602.00277 v1 §6.1 推出来的数也算一遍）；
一份能逐位接着训的 checkpoint（CPU 上的 float32，模型带 dropout：一口气训 10 步和训 5 步、存、读进另一个 seed 建的对象、再训 5 步逐位一样；少存随机数状态、数据位置、
优化器或学习率调度的任何一样都对不上），不写文件；`torch` 2.12.0 和 2.15.0 的 torch.distributed.checkpoint 的 save、async_save、load、get_state_dict、
LRScheduler.state_dict 的说明、torchrun 的参数和说明、init_process_group 的超时、fork_rng 的默认设备（两个版本不一样）都只用 inspect 读，
DataLoader、RandomSampler、DistributedSampler 没有 state_dict（不建进程组，不开端口，不连网络）；守卫的两侧，不改调用者的输入；图的三个 key 挂的四行代码和六个 @step；图的孪生和 src/lib/ckpt-interval.ts、tests/unit/ckpt-interval.test.tsx 的读数在 180 种设定上逐个对上
（读单元测试里的那张表和 lib 的常数来比），守卫和错误信息一样（每一句也在 lib 里找，_js 打印的数按字面的值核对），读数离四舍五入的中点都在最后一位的 0.001 以外。
在 torch 2.12.0 和 2.15.0 上跑过。"""
import dataclasses
import decimal
import inspect
import io
import math
import pathlib
import random
import re
from fractions import Fraction

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.distributed.run as torchrun
from torch.distributed.checkpoint import default_planner, staging, state_dict_saver
from torch.distributed.checkpoint.state_dict import get_state_dict

from fault_tolerance import (
    BATCH,
    DATA_X,
    FIG_DELTAS,
    FIG_KEYS,
    FIG_M1S,
    FIG_NS,
    FIG_RESTART_MEM,
    FIG_RESTARTS,
    FIG_STALL,
    _js,
    best_interval,
    figure_int,
    figure_min,
    figure_mtbf,
    figure_pct,
    figure_readouts,
    figure_save,
    job_mtbf,
    load_state,
    lost_share,
    make_run,
    save_state,
    train,
    waste_first_order,
    young_interval,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
NB = '\u00a0'
BAD_POS = (0, -1, float('nan'), float('inf'), True, '1')
SETTINGS = [(ni, mi, di, ri) for ni in range(5) for mi in range(3) for di in range(4) for ri in range(3)]


def _norm(s):
    return ' '.join(s.split())


def _setting(ni, mi, di, ri):
    return job_mtbf(60 * FIG_M1S[mi], FIG_NS[ni]), FIG_DELTAS[di], FIG_RESTARTS[ri]


def test_js_prints_as_typescript_does():
    assert [_js(x) for x in (float('nan'), float('inf'), float('-inf'), 1e21, 1e20, 1e-7, 1e-6, True, False, 2.0, 0.5, 2**53, 'x', -3, 5e-324)] == [
        'NaN', 'Infinity', '-Infinity', '1e+21', '100000000000000000000', '1e-7', '0.000001', 'true', 'false', '2', '0.5', '9007199254740992', 'x', '-3',
        '5e-324']


def test_the_job_fails_m1_over_n_on_average():
    # N 张卡各自独立、按指数分布出故障：任务的故障率是 N 倍
    assert job_mtbf(60 * 30000, 10000) == 180
    assert job_mtbf(30000, 10000) == 3
    assert job_mtbf(5, 1) == 5
    # FT-HSDP（2602.00277 v1）分析时取 10 万张卡上每 18 分钟坏一次：每张卡 30,000 小时（本页算的）
    assert job_mtbf(60 * 30000, 100000) == 18
    assert job_mtbf(5e-324, 2**53 - 1) == 0
    for bad in (0, -1, 1.5, float('nan'), float('inf'), 2**53, True, '2'):
        with pytest.raises(ValueError, match=f'^the GPU count N must be a positive integer, got {re.escape(_js(bad))}$'):
            job_mtbf(100, bad)
    for bad in BAD_POS:
        with pytest.raises(ValueError, match=f'^the per-GPU mean time between failures must be a positive finite number, got {_js(bad)}$'):
            job_mtbf(bad, 10)


def test_young_and_the_first_order_waste():
    # δ = 1 分钟、M = 180 分钟：τ* = √360 = 18.97 分钟，一阶估的损失 10.54%，R = 5 分钟时 13.32%
    assert young_interval(1, 180) == math.sqrt(360)
    assert f'{young_interval(1, 180):.2f}' == '18.97'
    assert f'{waste_first_order(young_interval(1, 180), 1, 180):.4f}' == '0.1054'
    assert f'{waste_first_order(young_interval(1, 180), 1, 180, 5):.4f}' == '0.1332'
    # 在 τ* 上前两项相等，合起来是 √(2δ/M)（实测差 0，留一个末位）
    for d, m in ((1, 180), (5, 18), (0.1, 6000), (2, 183.10546875)):
        t = young_interval(d, m)
        assert math.isclose(d / t, t / (2 * m), rel_tol=0, abs_tol=1e-16)
        assert math.isclose(waste_first_order(t, d, m), math.sqrt(2 * d / m), rel_tol=0, abs_tol=1e-16)
        # τ* 让一阶估最小：两边各挪 1% 都更大
        assert waste_first_order(1.01 * t, d, m) > waste_first_order(t, d, m) < waste_first_order(0.99 * t, d, m)
    # 三项各有自己的系数：δ/τ、τ/(2M)、R/M
    assert waste_first_order(2, 1, 8, 4) == 0.5 + 0.125 + 0.5
    assert waste_first_order(4, 3, 16) == 0.75 + 0.125
    # δ 降到原来的 1/10：τ* 和前两项都降到原来的 1/√10（6.000 分钟、3.333%），R/M 不变
    assert young_interval(0.1, 180) == 6
    assert f'{waste_first_order(6, 0.1, 180):.5f}' == '0.03333'
    assert math.isclose(waste_first_order(young_interval(1, 180), 1, 180) / waste_first_order(6, 0.1, 180), math.sqrt(10), rel_tol=0, abs_tol=1e-14)
    assert waste_first_order(6, 0.1, 180, 10) - waste_first_order(6, 0.1, 180) == pytest.approx(10 / 180, rel=0, abs=1e-16)
    # 卡数变成原来的 100 倍（M 降到原来的 1/100）时 τ* 降到原来的 1/10、前两项升到原来的 10 倍；卡数变成原来的 10 倍时前两项升到原来的 √10 倍，R/M 升到原来的 10 倍
    for d, m in ((1, 180), (5, 18000), (0.1, 6000)):
        assert math.isclose(young_interval(d, m) / young_interval(d, m / 100), 10, rel_tol=1e-15)
        assert math.isclose(waste_first_order(young_interval(d, m / 100), d, m / 100) / waste_first_order(young_interval(d, m), d, m), 10, rel_tol=1e-15)
        assert math.isclose(waste_first_order(young_interval(d, m / 10), d, m / 10) / waste_first_order(young_interval(d, m), d, m), math.sqrt(10), rel_tol=1e-15)
        assert math.isclose(job_mtbf(m, 10) / job_mtbf(m, 100), 10, rel_tol=1e-15)
    for bad in BAD_POS:
        with pytest.raises(ValueError, match=f'^the save time δ must be a positive finite number, got {_js(bad)}$'):
            young_interval(bad, 180)
        with pytest.raises(ValueError, match=f'^the mean time between failures M must be a positive finite number, got {_js(bad)}$'):
            young_interval(1, bad)
        with pytest.raises(ValueError, match=f'^the interval τ must be a positive finite number, got {_js(bad)}$'):
            waste_first_order(bad, 1, 180)
        with pytest.raises(ValueError, match=f'^the save time δ must be a positive finite number, got {_js(bad)}$'):
            waste_first_order(10, bad, 180)
        with pytest.raises(ValueError, match=f'^the mean time between failures M must be a positive finite number, got {_js(bad)}$'):
            waste_first_order(10, 1, bad)
    for bad in (-1e-9, float('nan'), float('inf'), True, '0'):
        with pytest.raises(ValueError, match=f'^the restart time R must be a non-negative finite number, got {_js(bad)}$'):
            waste_first_order(10, 1, 180, bad)
    assert young_interval(5e-324, 2) > 0
    assert waste_first_order(1, 1, 1, 0) == 1.5


def _simulate(tau, mtbf, stall, restart, segments, seed):
    """按指数分布抽故障时刻：每一段要连着算 τ 再停 stall 存完才算数，中途坏了就丢掉这一段、重启 restart（重启时也会坏，坏了重来）"""
    rng = random.Random(seed)
    total = 0.0
    for _ in range(segments):
        while True:
            f = rng.expovariate(1 / mtbf)
            if f >= tau + stall:
                total += tau + stall
                break
            total += f
            while True:
                g = rng.expovariate(1 / mtbf)
                if g >= restart:
                    total += restart
                    break
                total += g
    return 1 - segments * tau / total


def test_the_exponential_model_and_a_simulation_of_it():
    # 1302.3752 v2 §3：Time_final = (µ + D) e^{R/µ}(e^{T/µ} − 1) Time_base/(T − C)，周期 T = τ + δ 含保存的 C = δ；不计等机器修好的 D 时就是 Daly 式 (20)
    for t, m, s, r in ((10, 180, 1, 10), (0.1, 18, 5, 20), (1000, 6000, 0.1, 1), (3, 60, 0.5, 0)):
        period = t + s
        final_over_base = m * math.exp(r / m) * (math.exp(period / m) - 1) / (period - s)
        assert math.isclose(lost_share(t, m, s, r), 1 - 1 / final_over_base, rel_tol=0, abs_tol=1e-12)
    # 重启只乘一个 e^{R/M}：损失变大，最低点不动
    assert lost_share(10, 180, 1, 20) > lost_share(10, 180, 1, 10)
    assert math.isclose(1 - lost_share(10, 180, 1, 20), (1 - lost_share(10, 180, 1, 0)) / math.exp(20 / 180), rel_tol=0, abs_tol=1e-15)
    # 写一次的时间只在守卫里：τ ≥ write 时损失和不写一样
    assert lost_share(5, 18, 0.1, 10, 5) == lost_share(5, 18, 0.1, 10)
    # 模拟：每组 10 万段，seed 0；300 个 seed 上和式子最多差 0.0022、0.0047、0.0017，这里留 10 倍以上
    # （把 e^{R/M} 去掉、把停顿去掉，或者换成一阶估，总有一组差出容差）
    for (t, m, s, r), tol in (((10, 18, 5, 10), 0.03), ((5, 30, 1, 20), 0.05), ((20, 180, 1, 0), 0.02)):
        assert abs(_simulate(t, m, s, r, 100000, 0) - lost_share(t, m, s, r)) < tol, (t, m, s, r)
    for bad in BAD_POS:
        with pytest.raises(ValueError, match=f'^the interval τ must be a positive finite number, got {_js(bad)}$'):
            lost_share(bad, 180, 1)
        with pytest.raises(ValueError, match=f'^the mean time between failures M must be a positive finite number, got {_js(bad)}$'):
            lost_share(10, bad, 1)
        with pytest.raises(ValueError, match=f'^the stall must be a positive finite number, got {_js(bad)}$'):
            lost_share(10, 180, bad)
    for bad in (-1e-9, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=f'^the restart time R must be a non-negative finite number, got {_js(bad)}$'):
            lost_share(10, 180, 1, bad)
        with pytest.raises(ValueError, match=f'^the write time must be a non-negative finite number, got {_js(bad)}$'):
            lost_share(10, 180, 1, 0, bad)
    assert lost_share(10, 180, 1, 0, 0) == lost_share(10, 180, 1)
    # expm1 在极小的 τ 上下溢：式子在 τ ≪ 一个浮点数的精度时没有意义，图里的 τ 从 0.1 分钟起
    assert lost_share(0.001, 18, 0.001) > 0
    # 很小但收下的输入：τ 等于停顿时一半是停顿，和 TypeScript 的 ckLost 一样是 0.5；到 5e-324 时 expm1 下溢成 0，这里除以 0 报 ZeroDivisionError，
    # ckLost 得到 −Infinity，图里的 τ 和停顿都不小于 0.1 分钟，碰不到
    assert lost_share(1e-300, 18, 1e-300, 0, 0) == pytest.approx(0.5, rel=0, abs=1e-12)


def test_the_optimum_solves_its_equation_beats_a_grid_and_does_not_depend_on_r():
    # δ = 1、M = 180：最低点 18.3129 分钟，损失 10.17%（等价的开销（墙钟时间比有用时间多出的比例）是 11.33%），R = 5 时 12.63%；在 Young 的 18.97 分钟上 10.18%
    b = best_interval(180, 1)
    assert f'{b:.4f}' == '18.3129'
    assert f'{lost_share(b, 180, 1):.4f}' == '0.1017'
    assert f'{1 / (1 - lost_share(b, 180, 1)) - 1:.4f}' == '0.1133'
    assert f'{lost_share(b, 180, 1, 5):.4f}' == '0.1263'
    assert f'{lost_share(young_interval(1, 180), 180, 1):.4f}' == '0.1018'
    # δ 降到原来的 1/10：最低点 5.934 分钟，损失 3.296%
    assert (f'{best_interval(180, 0.1):.3f}', f'{lost_share(best_interval(180, 0.1), 180, 0.1):.5f}') == ('5.934', '0.03296')
    mtbfs = sorted({_setting(ni, mi, 0, 0)[0] for ni, mi, _, _ in SETTINGS})
    assert len(mtbfs) == 13
    for m in mtbfs:
        for s in (FIG_STALL, *FIG_DELTAS):
            t = best_interval(m, s)
            # e^{(τ+δ)/M}(1 − τ/M) = 1（实测最多差 2.2 × 10⁻¹⁶）
            assert abs(math.exp((t + s) / m) * (1 - t / m) - 1) < 1e-14, (m, s)
            # u + ln(1 − u) = −δ/M 展开是 u²/2 + u³/3 + … = δ/M，只留第一项就是 √(2δM)；后面的项都是正的，所以最低点比 √(2δM) 短
            assert t < young_interval(s, m), (m, s)
            # 暴力搜：τ 从 0.01 分钟到 M，每十倍 2,000 个点，最低的那个离二分法的最低点不到一格，损失也不比它低
            lo = math.log10(0.01)
            grid = [10 ** (lo + i / 2000) for i in range(int((math.log10(m) - lo) * 2000))]
            for r in (0, 5, 20):
                g = min(grid, key=lambda x: lost_share(x, m, s, r))
                assert abs(math.log10(g) - math.log10(t)) <= 1 / 2000, (m, s, r)
                assert lost_share(t, m, s, r) <= lost_share(g, m, s, r) + 1e-15, (m, s, r)
                # 和 R 无关：每个 R 都是同一个最低点，两边挪 0.1% 都更大
                assert lost_share(t * 1.001, m, s, r) > lost_share(t, m, s, r) < lost_share(t * 0.999, m, s, r), (m, s, r)
    for bad in BAD_POS:
        with pytest.raises(ValueError, match=f'^the mean time between failures M must be a positive finite number, got {_js(bad)}$'):
            best_interval(bad, 1)
        with pytest.raises(ValueError, match=f'^the stall must be a positive finite number, got {_js(bad)}$'):
            best_interval(180, bad)
    for bad in (-1e-9, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match=f'^the write time must be a non-negative finite number, got {_js(bad)}$'):
            best_interval(180, 1, bad)
    assert best_interval(180, 1, 0) == best_interval(180, 1)


def test_an_async_save_needs_the_interval_to_cover_the_write():
    # 后台写 5 分钟，下一次保存要等它写完：τ ≥ 5
    assert lost_share(5, 18, 0.1, 10, 5) > 0
    for t in (5 - 1e-12, 4.9, 0.1):
        with pytest.raises(ValueError, match=f'^an async save needs the interval τ to be at least the write time, got τ = {_js(t)}, write = 5$'):
            lost_share(t, 18, 0.1, 10, 5)
    with pytest.raises(ValueError, match='^an async save needs the interval τ to be at least the write time, got τ = 2, write = 5$'):
        lost_share(2.0, 18, 0.1, 10, 5.0)
    # 不受限的最低点 1.83 分钟比写一次短：最低点顶在 τ = 5；写得够快时不受影响
    assert f'{best_interval(18, 0.1):.2f}' == '1.83'
    assert best_interval(18, 0.1, 5) == 5
    assert best_interval(18, 0.1, 1) == best_interval(18, 0.1)
    assert best_interval(180, 0.1, 5) == best_interval(180, 0.1) > 5
    # 图的 180 种设定里有 18 种顶住；顶住的正好是 Young 的 τ* 比写一次短的那些，没顶住的不受限的最低点离写一次的时间都在 5% 以外
    bound = []
    for st in SETTINGS:
        m, d, r = _setting(*st)
        free = best_interval(m, FIG_STALL)
        if free < d:
            bound.append(st)
        assert abs(free - d) > 0.05 * d, st
        assert (free < d) == (young_interval(FIG_STALL, m) < d), st
    assert len(bound) == 18


def test_the_first_order_estimate_breaks_down_at_100k_gpus():
    # 10 万张卡、每张卡 50,000 小时：M = 30 分钟，τ* = 7.75 分钟，一阶估 25.8% + 33.3% = 59.2%，精确的最低点 7.09 分钟、损失 45.3%
    m = job_mtbf(60 * 50000, 100000)
    t = young_interval(1, m)
    assert (m, f'{t:.2f}', f'{100 * waste_first_order(t, 1, m):.1f}', f'{100 * 10 / m:.1f}', f'{100 * waste_first_order(t, 1, m, 10):.1f}') == (30, '7.75', '25.8', '33.3', '59.2')
    assert (f'{best_interval(m, 1):.2f}', f'{100 * lost_share(best_interval(m, 1), m, 1, 10):.1f}') == ('7.09', '45.3')
    # 一阶估能超过 100%：10 万张卡、30,000 小时、保存 5 分钟、重启 10 分钟时是 130%，精确的是 75.5%
    m = job_mtbf(60 * 30000, 100000)
    assert waste_first_order(young_interval(5, m), 5, m, 10) > 1
    assert f'{100 * lost_share(best_interval(m, 5), m, 5, 10):.1f}' == '75.5'
    # 卡少时两者很接近：1,000 张卡、30,000 小时、保存 1 分钟、不计重启时差不到 0.1 个百分点
    m = job_mtbf(60 * 30000, 1000)
    assert abs(waste_first_order(young_interval(1, m), 1, m) - lost_share(best_interval(m, 1), m, 1)) < 0.001


def test_the_calc_and_the_open_answers():
    # 计算题：16,384 张卡，每张卡 50,000 小时（示意），保存 1 分钟，重启 10 分钟
    m = job_mtbf(60 * 50000, 16384)
    t = young_interval(1, m)
    assert (f'{m:.1f}', f'{m / 60:.2f}', f'{t:.2f}') == ('183.1', '3.05', '19.14')
    assert (f'{100 / t:.2f}', f'{100 * t / (2 * m):.2f}', f'{100 * (1 / t + t / (2 * m)):.2f}', f'{100 * 10 / m:.2f}', f'{100 * waste_first_order(t, 1, m, 10):.1f}') == (
        '5.23', '5.23', '10.45', '5.46', '15.9')
    b = best_interval(m, 1)
    assert (f'{b:.2f}', f'{100 * lost_share(b, m, 1, 10):.2f}') == ('18.48', '14.87')
    # 保存降到 0.1 分钟：τ* 和前两项降到原来的 1/√10，重启那一项不变
    t = young_interval(0.1, m)
    assert (f'{t:.2f}', f'{100 * (0.1 / t + t / (2 * m)):.2f}', f'{100 * waste_first_order(t, 0.1, m, 10):.2f}') == ('6.05', '3.30', '8.77')
    b = best_interval(m, 0.1)
    assert (f'{b:.2f}', f'{100 * lost_share(b, m, 0.1, 10):.2f}') == ('5.99', '8.41')
    # Llama 3（2407.21783 v3 §3.3.4）：预训练中的 54 天里 419 次意外中断，平均 185.6 分钟一次；按 16,384 张卡算，每张卡约 50,677 小时（本页算的）
    per = Fraction(54 * 24 * 60, 419)
    assert (54 * 24 * 60, f'{float(per):.1f}', f'{float(per * 16384 / 60):,.0f}') == (77760, '185.6', '50,677')
    # FT-HSDP（2602.00277 v1 §6.1）的分析：每 18 分钟坏一次、修 10 分钟、12 份副本
    assert Fraction(18 - 10, 18) == Fraction(4, 9) and f'{float(Fraction(4, 9)):.1%}' == '44.4%'
    ft = (8 + 7 * Fraction(11, 12)) / 18
    assert ft == Fraction(173, 216) and f'{float(ft):.1%}' == '80.1%'


def _params(model):
    return [p.detach().clone() for p in model.parameters()]


def _same(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def _opt_tensors(opt):
    return [v for s in opt.state_dict()['state'].values() for v in s.values() if torch.is_tensor(v)]


def test_a_checkpoint_resumes_bit_for_bit():
    # 一口气训 10 步
    model, opt, sched = make_run(0)
    assert train(model, opt, sched, 0, 10) == 10 * BATCH
    want, want_opt, want_rng, want_lr = _params(model), _opt_tensors(opt), torch.get_rng_state(), sched.get_last_lr()
    # 训 5 步、存；读进另一个 seed 建的对象（权重、随机数都不一样），再训 5 步
    model, opt, sched = make_run(0)
    pos = train(model, opt, sched, 0, 5)
    at5 = _params(model)
    blob = save_state(model, optimizer=opt, scheduler=sched, step=5, data_pos=pos)
    assert isinstance(blob, bytes)
    model2, opt2, sched2 = make_run(7)
    assert not _same(_params(model2), _params(make_run(0)[0]))
    assert not _same(_params(model2), _params(model))
    assert load_state(blob, model2, opt2, sched2) == (5, 20)
    assert train(model2, opt2, sched2, 20, 5) == 40
    assert _same(_params(model2), want)
    assert _same(_opt_tensors(opt2), want_opt)
    assert torch.equal(torch.get_rng_state(), want_rng)
    # StepLR 每 3 步减半：10 步以后是 0.01 × 0.5³
    assert sched2.get_last_lr() == want_lr == [0.00125]
    # 存下来的东西：三个 state_dict、CPU 随机数发生器的状态、第几步、数据读到第几条
    state = torch.load(io.BytesIO(blob), weights_only=True)
    assert sorted(state) == ['data_pos', 'model', 'optimizer', 'rng', 'scheduler', 'step']
    assert (state['step'], state['data_pos']) == (5, 20)
    assert state['rng'].dtype == torch.uint8 and state['rng'].numel() == 5056
    assert sorted(state['optimizer']) == ['param_groups', 'state']
    assert state['scheduler']['last_epoch'] == 5
    # bytearray 也能读，读进来的就是第 5 步的参数
    model3, opt3, sched3 = make_run(3)
    assert load_state(bytearray(blob), model3, opt3, sched3) == (5, 20)
    assert _same(_params(model3), at5)


def _resume_without(skip):
    """训 5 步、存，读回时少恢复一样（或者数据从头读），再训 5 步，返回参数"""
    model, opt, sched = make_run(0)
    pos = train(model, opt, sched, 0, 5)
    blob = save_state(model, opt, sched, 5, pos)
    model, opt, sched = make_run(7)
    state = torch.load(io.BytesIO(blob), weights_only=True)
    model.load_state_dict(state['model'])
    if skip != 'optimizer':
        opt.load_state_dict(state['optimizer'])
    if skip != 'scheduler':
        sched.load_state_dict(state['scheduler'])
    if skip != 'rng':
        torch.set_rng_state(state['rng'])
    train(model, opt, sched, 0 if skip == 'data_pos' else state['data_pos'], 5)
    return _params(model), sched.get_last_lr()


def test_each_missing_piece_breaks_the_resume():
    model, opt, sched = make_run(0)
    train(model, opt, sched, 0, 10)
    want = _params(model)
    assert _same(_resume_without(None)[0], want)
    # dropout 的 mask 从 CPU 随机数发生器来；数据从头读会再训一遍前 5 步的数据；不读优化器时 Adam 的两个矩从 0 开始；
    # 学习率存在优化器的 param_groups 里、StepLR 只在它上面乘，所以少读优化器或者少读调度，10 步以后的学习率都是 0.0025 而不是 0.00125
    for skip, lr_want in (('rng', 0.00125), ('data_pos', 0.00125), ('optimizer', 0.0025), ('scheduler', 0.0025)):
        got, lr = _resume_without(skip)
        assert not _same(got, want), skip
        assert lr == [lr_want], skip


def test_nothing_is_written_to_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model, opt, sched = make_run(0)
    blob = save_state(model, opt, sched, 0, 0)
    load_state(blob, *make_run(1))
    assert list(tmp_path.iterdir()) == []


def test_the_guards_of_the_checkpoint_and_the_toy_training():
    model, opt, sched = make_run(0)
    for step, pos in ((-1, 0), (0, -1), (1.5, 0), (0, 2.5), (float('nan'), 0), (0, float('inf')), (True, 0), (0, '1')):
        with pytest.raises(ValueError, match=f'^the step and the data position are non-negative integers, got {_js(step)}, {_js(pos)}$'):
            save_state(model, opt, sched, step, pos)
    assert load_state(save_state(model, opt, sched, 0, 0), model, opt, sched) == (0, 0)
    got = load_state(save_state(model, opt, sched, 2.0, 8.0), model, opt, sched)
    assert got == (2, 8) and [type(v) for v in got] == [int, int]
    for bad in ('blob', None, torch.zeros(3), memoryview(b'x')):
        with pytest.raises(TypeError, match='^a checkpoint is the bytes that save_state returned$'):
            load_state(bad, model, opt, sched)
    assert len(DATA_X) == 64
    for pos, steps in ((-1, 1), (0, -1), (1.5, 1), (0, 0.5), (float('nan'), 1), (True, 1)):
        with pytest.raises(ValueError, match=f'^the data position and the step count are non-negative integers, got {_js(pos)}, {_js(steps)}$'):
            train(model, opt, sched, pos, steps)
    for pos, steps in ((61, 1), (0, 17), (64, 1)):
        with pytest.raises(ValueError, match=rf'^the data run out: {pos} \+ {steps} × 4 > 64$'):
            train(model, opt, sched, pos, steps)
    assert train(model, opt, sched, 60, 1) == 64
    assert train(model, opt, sched, 64, 0) == 64


def test_the_inputs_are_not_changed():
    model, opt, sched = make_run(0)
    train(model, opt, sched, 0, 2)
    before, rng, lr = _params(model), torch.get_rng_state(), sched.get_last_lr()
    blob = save_state(model, opt, sched, 2, 8)
    # 存的时候不动模型、学习率和随机数发生器
    assert _same(_params(model), before) and torch.equal(torch.get_rng_state(), rng) and sched.get_last_lr() == lr
    buf = bytearray(blob)
    load_state(buf, *make_run(1))
    assert bytes(buf) == blob
    for x in (FIG_NS, FIG_M1S, FIG_DELTAS, FIG_RESTARTS, FIG_KEYS):
        keep = list(x)
        figure_readouts(2, 0, 1, 1)
        assert x == keep


def test_torch_checkpointing_read_with_inspect():
    # torch 2.12.0 和 2.15.0 的 torch.distributed.checkpoint：签名、文档和 async_save 默认怎样拷到 CPU（只读，不调用，不建进程组）
    assert list(inspect.signature(dcp.save).parameters) == ['state_dict', 'checkpoint_id', 'storage_writer', 'planner', 'process_group', 'no_dist', 'use_collectives']
    assert list(inspect.signature(dcp.async_save).parameters) == [
        'state_dict', 'checkpoint_id', 'storage_writer', 'planner', 'process_group', 'async_checkpointer_type', 'async_stager', 'no_dist', 'use_collectives']
    assert list(inspect.signature(dcp.load).parameters) == ['state_dict', 'checkpoint_id', 'storage_reader', 'planner', 'process_group', 'no_dist']
    assert inspect.signature(dcp.async_save).parameters['async_checkpointer_type'].default.value == 'thread'
    assert 'by having each rank only save their local shards' in _norm(dcp.save.__doc__)
    doc = _norm(dcp.async_save.__doc__)
    assert 'This code first de-stages the state_dict on to the staging storage (defaults to CPU memory), and then calls the `save` in a separate thread.' in doc
    assert 'This feature is experimental and subject to change.' in doc
    src = inspect.getsource(inspect.unwrap(state_dict_saver.async_save))
    # 默认的 stager 四个开关都关：不用 pinned memory、不用共享内存、拷贝不异步、不 non_blocking，所以拷到 CPU 这一段在 async_save 返回之前做完
    assert re.search(r'async_stager = DefaultStager\(\s*StagingOptions\(\s*False,\s*False,\s*False,\s*False,?\s*\)\s*\)', src)
    assert [f.name for f in dataclasses.fields(staging.StagingOptions)] == ['use_pinned_memory', 'use_shared_memory', 'use_async_staging', 'use_non_blocking_copy']
    assert all(f.default is True for f in dataclasses.fields(staging.StagingOptions))
    assert 'A CPU backend must be enabled for async save' in src
    assert 'Each rank will try to read the least amount of data necessary to fulfill the requested `state_dict`.' in _norm(dcp.load.__doc__)
    # 换并行配置加载：get_state_dict 给出的 state_dict 能按别的卡数、别的并行方式重新切，默认的读计划用多次读来重新切
    assert 'returning a model and optimizer state_dict that can be resharded with a different number of trainers and/or different parallelisms' in _norm(get_state_dict.__doc__)
    # 这段说明写在函数体第一行的后面，不是 __doc__，从源码里读
    assert 'It handles resharding by issuing multiple read requests against storage in order to match load requirements.' in _norm(inspect.getsource(default_planner.create_default_local_load_plan))
    # torchrun：--nnodes 默认 1:1，--max-restarts 默认 0；出故障或成员变化时所有活着的 worker 都被杀掉重启
    run_src = inspect.getsource(torchrun)
    assert '"--nnodes",' in run_src and run_src.count('default="1:1"') == 1
    assert re.search(r'"--max-restarts",\s*"--max_restarts",\s*action=env,\s*type=int,\s*default=0,', run_src)
    assert 'On failures or membership changes ALL surviving workers are killed immediately. Make sure to checkpoint your progress.' in _norm(run_src)
    # 节点数可变时不要写死 WORLD_SIZE；成员一变就组成新的一组，每个 worker 拿到新的 RANK 和 WORLD_SIZE 从头起
    assert 'When using elasticity (``min_size!=max_size``) DO NOT hard code assumptions about ``WORLD_SIZE`` as the world size can change as nodes are allowed to leave and join.' in _norm(run_src)
    assert _norm(run_src).count('a new ``WorkerGroup`` is formed, and all workers are started with a new ``RANK`` and ``WORLD_SIZE``.') == 2
    # NCCL 的集合通信默认 10 分钟超时（文档字符串）
    assert 'Default value is 10 minutes for NCCL and 30 minutes for other backends.' in _norm(dist.init_process_group.__doc__)
    # 随机数：fork_rng 的默认设备 2.12.0 是 'cuda'，2.15.0 是 None（取当前的加速器）
    want = {'2.12': 'cuda', '2.15': None}[torch.__version__[:4]]
    assert inspect.signature(torch.random.fork_rng).parameters['device_type'].default == want
    # GPU 上每张卡的发生器另有一组函数
    assert callable(torch.cuda.get_rng_state_all) and callable(torch.cuda.set_rng_state_all)
    # 调度器存的是它自己 __dict__ 里除了优化器的每一项；学习率在优化器的 param_groups 里
    assert 'It contains an entry for every variable in ``self.__dict__`` which is not the optimizer.' in _norm(torch.optim.lr_scheduler.LRScheduler.state_dict.__doc__)
    # 数据读到哪里要自己存：DataLoader、RandomSampler、DistributedSampler 都没有 state_dict
    for cls in (torch.utils.data.DataLoader, torch.utils.data.RandomSampler, torch.utils.data.distributed.DistributedSampler):
        assert not hasattr(cls, 'state_dict') and not hasattr(cls, 'load_state_dict'), cls
    assert not dist.is_initialized()


# 和 tests/unit/ckpt-interval.test.tsx 的 TABLE 一样：卡数 单卡的故障间隔（小时）保存时间 重启时间，然后 M 和三种保存方式各四个读数，最后是 bound（不换行的空格写成空格）
TABLE = '''1,000 30,000 0.5 5/30.0 小时/42.4 分钟/2.63%/42.1 分钟/2.61%/19.0 分钟/1.33%/18.9 分钟/1.32%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 0.5 10/30.0 小时/42.4 分钟/2.91%/42.1 分钟/2.88%/19.0 分钟/1.61%/18.9 分钟/1.60%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 0.5 20/30.0 小时/42.4 分钟/3.47%/42.1 分钟/3.42%/19.0 分钟/2.17%/18.9 分钟/2.14%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 1 5/30.0 小时/60.0 分钟/3.61%/59.3 分钟/3.56%/19.0 分钟/1.33%/18.9 分钟/1.32%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 1 10/30.0 小时/60.0 分钟/3.89%/59.3 分钟/3.83%/19.0 分钟/1.61%/18.9 分钟/1.60%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 1 20/30.0 小时/60.0 分钟/4.44%/59.3 分钟/4.36%/19.0 分钟/2.17%/18.9 分钟/2.14%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 2 5/30.0 小时/84.9 分钟/4.99%/83.5 分钟/4.90%/19.0 分钟/1.33%/18.9 分钟/1.32%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 2 10/30.0 小时/84.9 分钟/5.27%/83.5 分钟/5.17%/19.0 分钟/1.61%/18.9 分钟/1.60%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 2 20/30.0 小时/84.9 分钟/5.83%/83.5 分钟/5.69%/19.0 分钟/2.17%/18.9 分钟/2.14%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 5 5/30.0 小时/134 分钟/7.73%/131 分钟/7.53%/19.0 分钟/1.33%/18.9 分钟/1.32%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 5 10/30.0 小时/134 分钟/8.01%/131 分钟/7.78%/19.0 分钟/1.61%/18.9 分钟/1.60%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 30,000 5 20/30.0 小时/134 分钟/8.56%/131 分钟/8.29%/19.0 分钟/2.17%/18.9 分钟/2.14%/19.0 分钟/1.11%/18.9 分钟/1.11%/false
1,000 50,000 0.5 5/50.0 小时/54.8 分钟/1.99%/54.4 分钟/1.98%/24.5 分钟/0.983%/24.4 分钟/0.979%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 0.5 10/50.0 小时/54.8 分钟/2.16%/54.4 分钟/2.14%/24.5 分钟/1.15%/24.4 分钟/1.14%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 0.5 20/50.0 小时/54.8 分钟/2.49%/54.4 分钟/2.47%/24.5 分钟/1.48%/24.4 分钟/1.47%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 1 5/50.0 小时/77.5 分钟/2.75%/76.8 分钟/2.72%/24.5 分钟/0.983%/24.4 分钟/0.979%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 1 10/50.0 小时/77.5 分钟/2.92%/76.8 分钟/2.88%/24.5 分钟/1.15%/24.4 分钟/1.14%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 1 20/50.0 小时/77.5 分钟/3.25%/76.8 分钟/3.21%/24.5 分钟/1.48%/24.4 分钟/1.47%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 2 5/50.0 小时/110 分钟/3.82%/108 分钟/3.77%/24.5 分钟/0.983%/24.4 分钟/0.979%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 2 10/50.0 小时/110 分钟/3.98%/108 分钟/3.93%/24.5 分钟/1.15%/24.4 分钟/1.14%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 2 20/50.0 小时/110 分钟/4.32%/108 分钟/4.25%/24.5 分钟/1.48%/24.4 分钟/1.47%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 5 5/50.0 小时/173 分钟/5.94%/170 分钟/5.82%/24.5 分钟/0.983%/24.4 分钟/0.979%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 5 10/50.0 小时/173 分钟/6.11%/170 分钟/5.98%/24.5 分钟/1.15%/24.4 分钟/1.14%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 50,000 5 20/50.0 小时/173 分钟/6.44%/170 分钟/6.29%/24.5 分钟/1.48%/24.4 分钟/1.47%/24.5 分钟/0.850%/24.4 分钟/0.847%/false
1,000 100,000 0.5 5/100 小时/77.5 分钟/1.37%/77.1 分钟/1.37%/34.6 分钟/0.661%/34.6 分钟/0.659%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 0.5 10/100 小时/77.5 分钟/1.46%/77.1 分钟/1.45%/34.6 分钟/0.744%/34.6 分钟/0.742%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 0.5 20/100 小时/77.5 分钟/1.62%/77.1 分钟/1.61%/34.6 分钟/0.911%/34.6 分钟/0.907%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 1 5/100 小时/110 分钟/1.91%/109 分钟/1.90%/34.6 分钟/0.661%/34.6 分钟/0.659%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 1 10/100 小时/110 分钟/1.99%/109 分钟/1.98%/34.6 分钟/0.744%/34.6 分钟/0.742%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 1 20/100 小时/110 分钟/2.16%/109 分钟/2.14%/34.6 分钟/0.911%/34.6 分钟/0.907%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 2 5/100 小时/155 分钟/2.67%/154 分钟/2.64%/34.6 分钟/0.661%/34.6 分钟/0.659%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 2 10/100 小时/155 分钟/2.75%/154 分钟/2.72%/34.6 分钟/0.744%/34.6 分钟/0.742%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 2 20/100 小时/155 分钟/2.92%/154 分钟/2.88%/34.6 分钟/0.911%/34.6 分钟/0.907%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 5 5/100 小时/245 分钟/4.17%/242 分钟/4.11%/34.6 分钟/0.661%/34.6 分钟/0.659%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 5 10/100 小时/245 分钟/4.25%/242 分钟/4.19%/34.6 分钟/0.744%/34.6 分钟/0.742%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
1,000 100,000 5 20/100 小时/245 分钟/4.42%/242 分钟/4.35%/34.6 分钟/0.911%/34.6 分钟/0.907%/34.6 分钟/0.594%/34.6 分钟/0.593%/false
3,000 30,000 0.5 5/10.0 小时/24.5 分钟/4.92%/24.2 分钟/4.82%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 0.5 10/10.0 小时/24.5 分钟/5.75%/24.2 分钟/5.61%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 0.5 20/10.0 小时/24.5 分钟/7.42%/24.2 分钟/7.17%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 1 5/10.0 小时/34.6 分钟/6.61%/34.0 分钟/6.45%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 1 10/10.0 小时/34.6 分钟/7.44%/34.0 分钟/7.22%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 1 20/10.0 小时/34.6 分钟/9.11%/34.0 分钟/8.76%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 2 5/10.0 小时/49.0 分钟/9.00%/47.7 分钟/8.71%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 2 10/10.0 小时/49.0 分钟/9.83%/47.7 分钟/9.47%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 2 20/10.0 小时/49.0 分钟/11.5%/47.7 分钟/11.0%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 5 5/10.0 小时/77.5 分钟/13.7%/74.2 分钟/13.1%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 5 10/10.0 小时/77.5 分钟/14.6%/74.2 分钟/13.8%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 30,000 5 20/10.0 小时/77.5 分钟/16.2%/74.2 分钟/15.2%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
3,000 50,000 0.5 5/16.7 小时/31.6 分钟/3.66%/31.3 分钟/3.61%/14.1 分钟/1.91%/14.1 分钟/1.90%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 0.5 10/16.7 小时/31.6 分钟/4.16%/31.3 分钟/4.09%/14.1 分钟/2.41%/14.1 分钟/2.39%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 0.5 20/16.7 小时/31.6 分钟/5.16%/31.3 分钟/5.05%/14.1 分钟/3.41%/14.1 分钟/3.36%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 1 5/16.7 小时/44.7 分钟/4.97%/44.1 分钟/4.88%/14.1 分钟/1.91%/14.1 分钟/1.90%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 1 10/16.7 小时/44.7 分钟/5.47%/44.1 分钟/5.36%/14.1 分钟/2.41%/14.1 分钟/2.39%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 1 20/16.7 小时/44.7 分钟/6.47%/44.1 分钟/6.30%/14.1 分钟/3.41%/14.1 分钟/3.36%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 2 5/16.7 小时/63.2 分钟/6.82%/61.9 分钟/6.66%/14.1 分钟/1.91%/14.1 分钟/1.90%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 2 10/16.7 小时/63.2 分钟/7.32%/61.9 分钟/7.13%/14.1 分钟/2.41%/14.1 分钟/2.39%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 2 20/16.7 小时/63.2 分钟/8.32%/61.9 分钟/8.05%/14.1 分钟/3.41%/14.1 分钟/3.36%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 5 5/16.7 小时/100 分钟/10.5%/96.7 分钟/10.1%/14.1 分钟/1.91%/14.1 分钟/1.90%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 5 10/16.7 小时/100 分钟/11.0%/96.7 分钟/10.6%/14.1 分钟/2.41%/14.1 分钟/2.39%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 50,000 5 20/16.7 小时/100 分钟/12.0%/96.7 分钟/11.5%/14.1 分钟/3.41%/14.1 分钟/3.36%/14.1 分钟/1.51%/14.1 分钟/1.51%/false
3,000 100,000 0.5 5/33.3 小时/44.7 分钟/2.49%/44.4 分钟/2.46%/20.0 分钟/1.25%/19.9 分钟/1.24%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 0.5 10/33.3 小时/44.7 分钟/2.74%/44.4 分钟/2.71%/20.0 分钟/1.50%/19.9 分钟/1.49%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 0.5 20/33.3 小时/44.7 分钟/3.24%/44.4 分钟/3.19%/20.0 分钟/2.00%/19.9 分钟/1.98%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 1 5/33.3 小时/63.2 分钟/3.41%/62.6 分钟/3.37%/20.0 分钟/1.25%/19.9 分钟/1.24%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 1 10/33.3 小时/63.2 分钟/3.66%/62.6 分钟/3.61%/20.0 分钟/1.50%/19.9 分钟/1.49%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 1 20/33.3 小时/63.2 分钟/4.16%/62.6 分钟/4.09%/20.0 分钟/2.00%/19.9 分钟/1.98%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 2 5/33.3 小时/89.4 分钟/4.72%/88.1 分钟/4.64%/20.0 分钟/1.25%/19.9 分钟/1.24%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 2 10/33.3 小时/89.4 分钟/4.97%/88.1 分钟/4.88%/20.0 分钟/1.50%/19.9 分钟/1.49%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 2 20/33.3 小时/89.4 分钟/5.47%/88.1 分钟/5.36%/20.0 分钟/2.00%/19.9 分钟/1.98%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 5 5/33.3 小时/141 分钟/7.32%/138 分钟/7.14%/20.0 分钟/1.25%/19.9 分钟/1.24%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 5 10/33.3 小时/141 分钟/7.57%/138 分钟/7.37%/20.0 分钟/1.50%/19.9 分钟/1.49%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
3,000 100,000 5 20/33.3 小时/141 分钟/8.07%/138 分钟/7.83%/20.0 分钟/2.00%/19.9 分钟/1.98%/20.0 分钟/1.05%/19.9 分钟/1.05%/false
10,000 30,000 0.5 5/3.00 小时/13.4 分钟/10.2%/13.1 分钟/9.81%/6.00 分钟/6.11%/5.93 分钟/5.95%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 0.5 10/3.00 小时/13.4 分钟/13.0%/13.1 分钟/12.3%/6.00 分钟/8.89%/5.93 分钟/8.52%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 0.5 20/3.00 小时/13.4 分钟/18.6%/13.1 分钟/17.0%/6.00 分钟/14.4%/5.93 分钟/13.5%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 1 5/3.00 小时/19.0 分钟/13.3%/18.3 分钟/12.6%/6.00 分钟/6.11%/5.93 分钟/5.95%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 1 10/3.00 小时/19.0 分钟/16.1%/18.3 分钟/15.0%/6.00 分钟/8.89%/5.93 分钟/8.52%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 1 20/3.00 小时/19.0 分钟/21.7%/18.3 分钟/19.6%/6.00 分钟/14.4%/5.93 分钟/13.5%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 2 5/3.00 小时/26.8 分钟/17.7%/25.5 分钟/16.5%/6.00 分钟/6.11%/5.93 分钟/5.95%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 2 10/3.00 小时/26.8 分钟/20.5%/25.5 分钟/18.8%/6.00 分钟/8.89%/5.93 分钟/8.52%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 2 20/3.00 小时/26.8 分钟/26.0%/25.5 分钟/23.2%/6.00 分钟/14.4%/5.93 分钟/13.5%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 5 5/3.00 小时/42.4 分钟/26.3%/39.2 分钟/23.9%/6.00 分钟/6.11%/5.93 分钟/5.95%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 5 10/3.00 小时/42.4 分钟/29.1%/39.2 分钟/26.0%/6.00 分钟/8.89%/5.93 分钟/8.52%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 30,000 5 20/3.00 小时/42.4 分钟/34.7%/39.2 分钟/30.0%/6.00 分钟/14.4%/5.93 分钟/13.5%/6.00 分钟/3.89%/5.93 分钟/3.83%/false
10,000 50,000 0.5 5/5.00 小时/17.3 分钟/7.44%/17.0 分钟/7.22%/7.75 分钟/4.25%/7.68 分钟/4.17%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 0.5 10/5.00 小时/17.3 分钟/9.11%/17.0 分钟/8.76%/7.75 分钟/5.92%/7.68 分钟/5.75%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 0.5 20/5.00 小时/17.3 分钟/12.4%/17.0 分钟/11.7%/7.75 分钟/9.25%/7.68 分钟/8.84%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 1 5/5.00 小时/24.5 分钟/9.83%/23.8 分钟/9.47%/7.75 分钟/4.25%/7.68 分钟/4.17%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 1 10/5.00 小时/24.5 分钟/11.5%/23.8 分钟/11.0%/7.75 分钟/5.92%/7.68 分钟/5.75%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 1 20/5.00 小时/24.5 分钟/14.8%/23.8 分钟/13.9%/7.75 分钟/9.25%/7.68 分钟/8.84%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 2 5/5.00 小时/34.6 分钟/13.2%/33.3 分钟/12.6%/7.75 分钟/4.25%/7.68 分钟/4.17%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 2 10/5.00 小时/34.6 分钟/14.9%/33.3 分钟/14.0%/7.75 分钟/5.92%/7.68 分钟/5.75%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 2 20/5.00 小时/34.6 分钟/18.2%/33.3 分钟/16.8%/7.75 分钟/9.25%/7.68 分钟/8.84%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 5 5/5.00 小时/54.8 分钟/19.9%/51.5 分钟/18.5%/7.75 分钟/4.25%/7.68 分钟/4.17%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 5 10/5.00 小时/54.8 分钟/21.6%/51.5 分钟/19.9%/7.75 分钟/5.92%/7.68 分钟/5.75%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 50,000 5 20/5.00 小时/54.8 分钟/24.9%/51.5 分钟/22.5%/7.75 分钟/9.25%/7.68 分钟/8.84%/7.75 分钟/2.92%/7.68 分钟/2.88%/false
10,000 100,000 0.5 5/10.0 小时/24.5 分钟/4.92%/24.2 分钟/4.82%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 0.5 10/10.0 小时/24.5 分钟/5.75%/24.2 分钟/5.61%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 0.5 20/10.0 小时/24.5 分钟/7.42%/24.2 分钟/7.17%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 1 5/10.0 小时/34.6 分钟/6.61%/34.0 分钟/6.45%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 1 10/10.0 小时/34.6 分钟/7.44%/34.0 分钟/7.22%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 1 20/10.0 小时/34.6 分钟/9.11%/34.0 分钟/8.76%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 2 5/10.0 小时/49.0 分钟/9.00%/47.7 分钟/8.71%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 2 10/10.0 小时/49.0 分钟/9.83%/47.7 分钟/9.47%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 2 20/10.0 小时/49.0 分钟/11.5%/47.7 分钟/11.0%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 5 5/10.0 小时/77.5 分钟/13.7%/74.2 分钟/13.1%/11.0 分钟/2.66%/10.9 分钟/2.63%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 5 10/10.0 小时/77.5 分钟/14.6%/74.2 分钟/13.8%/11.0 分钟/3.49%/10.9 分钟/3.44%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
10,000 100,000 5 20/10.0 小时/77.5 分钟/16.2%/74.2 分钟/15.2%/11.0 分钟/5.16%/10.9 分钟/5.03%/11.0 分钟/1.99%/10.9 分钟/1.98%/false
30,000 30,000 0.5 5/1.00 小时/7.75 分钟/21.2%/7.42 分钟/19.4%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 0.5 10/1.00 小时/7.75 分钟/29.6%/7.42 分钟/25.8%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 0.5 20/1.00 小时/7.75 分钟/46.2%/7.42 分钟/37.2%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 1 5/1.00 小时/11.0 分钟/26.6%/10.3 分钟/23.8%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 1 10/1.00 小时/11.0 分钟/34.9%/10.3 分钟/29.9%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 1 20/1.00 小时/11.0 分钟/51.6%/10.3 分钟/40.6%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 2 5/1.00 小时/15.5 分钟/34.2%/14.2 分钟/29.8%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 2 10/1.00 小时/15.5 分钟/42.5%/14.2 分钟/35.4%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 2 20/1.00 小时/15.5 分钟/59.2%/14.2 分钟/45.3%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
30,000 30,000 5 5/1.00 小时/24.5 分钟/49.2%/21.3 分钟/40.6%/3.46 分钟/14.1%/5.00 分钟/13.6%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
30,000 30,000 5 10/1.00 小时/24.5 分钟/57.5%/21.3 分钟/45.4%/3.46 分钟/22.4%/5.00 分钟/20.5%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
30,000 30,000 5 20/1.00 小时/24.5 分钟/74.2%/21.3 分钟/53.8%/3.46 分钟/39.1%/5.00 分钟/32.7%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
30,000 50,000 0.5 5/1.67 小时/10.0 分钟/15.0%/9.67 分钟/14.1%/4.47 分钟/9.47%/4.41 分钟/9.07%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 0.5 10/1.67 小时/10.0 分钟/20.0%/9.67 分钟/18.3%/4.47 分钟/14.5%/4.41 分钟/13.5%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 0.5 20/1.67 小时/10.0 分钟/30.0%/9.67 分钟/26.0%/4.47 分钟/24.5%/4.41 分钟/21.7%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 1 5/1.67 小时/14.1 分钟/19.1%/13.5 分钟/17.7%/4.47 分钟/9.47%/4.41 分钟/9.07%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 1 10/1.67 小时/14.1 分钟/24.1%/13.5 分钟/21.7%/4.47 分钟/14.5%/4.41 分钟/13.5%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 1 20/1.67 小时/14.1 分钟/34.1%/13.5 分钟/29.2%/4.47 分钟/24.5%/4.41 分钟/21.7%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 2 5/1.67 小时/20.0 分钟/25.0%/18.7 分钟/22.7%/4.47 分钟/9.47%/4.41 分钟/9.07%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 2 10/1.67 小时/20.0 分钟/30.0%/18.7 分钟/26.4%/4.47 分钟/14.5%/4.41 分钟/13.5%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 2 20/1.67 小时/20.0 分钟/40.0%/18.7 分钟/33.4%/4.47 分钟/24.5%/4.41 分钟/21.7%/4.47 分钟/5.47%/4.41 分钟/5.36%/false
30,000 50,000 5 5/1.67 小时/31.6 分钟/36.6%/28.4 分钟/31.9%/4.47 分钟/9.47%/5.00 分钟/9.10%/4.47 分钟/5.47%/4.41 分钟/5.36%/true
30,000 50,000 5 10/1.67 小时/31.6 分钟/41.6%/28.4 分钟/35.2%/4.47 分钟/14.5%/5.00 分钟/13.5%/4.47 分钟/5.47%/4.41 分钟/5.36%/true
30,000 50,000 5 20/1.67 小时/31.6 分钟/51.6%/28.4 分钟/41.4%/4.47 分钟/24.5%/5.00 分钟/21.8%/4.47 分钟/5.47%/4.41 分钟/5.36%/true
30,000 100,000 0.5 5/3.33 小时/14.1 分钟/9.57%/13.8 分钟/9.20%/6.32 分钟/5.66%/6.26 分钟/5.52%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 0.5 10/3.33 小时/14.1 分钟/12.1%/13.8 分钟/11.4%/6.32 分钟/8.16%/6.26 分钟/7.85%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 0.5 20/3.33 小时/14.1 分钟/17.1%/13.8 分钟/15.8%/6.32 分钟/13.2%/6.26 分钟/12.3%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 1 5/3.33 小时/20.0 分钟/12.5%/19.3 分钟/11.9%/6.32 分钟/5.66%/6.26 分钟/5.52%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 1 10/3.33 小时/20.0 分钟/15.0%/19.3 分钟/14.1%/6.32 分钟/8.16%/6.26 分钟/7.85%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 1 20/3.33 小时/20.0 分钟/20.0%/19.3 分钟/18.3%/6.32 分钟/13.2%/6.26 分钟/12.3%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 2 5/3.33 小时/28.3 分钟/16.6%/27.0 分钟/15.6%/6.32 分钟/5.66%/6.26 分钟/5.52%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 2 10/3.33 小时/28.3 分钟/19.1%/27.0 分钟/17.7%/6.32 分钟/8.16%/6.26 分钟/7.85%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 2 20/3.33 小时/28.3 分钟/24.1%/27.0 分钟/21.7%/6.32 分钟/13.2%/6.26 分钟/12.3%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 5 5/3.33 小时/44.7 分钟/24.9%/41.5 分钟/22.7%/6.32 分钟/5.66%/6.26 分钟/5.52%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 5 10/3.33 小时/44.7 分钟/27.4%/41.5 分钟/24.6%/6.32 分钟/8.16%/6.26 分钟/7.85%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
30,000 100,000 5 20/3.33 小时/44.7 分钟/32.4%/41.5 分钟/28.3%/6.32 分钟/13.2%/6.26 分钟/12.3%/6.32 分钟/3.66%/6.26 分钟/3.61%/false
100,000 30,000 0.5 5/18.0 分钟/4.24 分钟/51.3%/3.92 分钟/40.7%/1.90 分钟/38.3%/1.83 分钟/32.0%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 0.5 10/18.0 分钟/4.24 分钟/79.1%/3.92 分钟/55.1%/1.90 分钟/66.1%/1.83 分钟/48.5%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 0.5 20/18.0 分钟/4.24 分钟/135%/3.92 分钟/74.2%/1.90 分钟/122%/1.83 分钟/70.4%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 1 5/18.0 分钟/6.00 分钟/61.1%/5.35 分钟/46.8%/1.90 分钟/38.3%/1.83 分钟/32.0%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 1 10/18.0 分钟/6.00 分钟/88.9%/5.35 分钟/59.7%/1.90 分钟/66.1%/1.83 分钟/48.5%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 1 20/18.0 分钟/6.00 分钟/144%/5.35 分钟/76.9%/1.90 分钟/122%/1.83 分钟/70.4%/1.90 分钟/16.1%/1.83 分钟/15.0%/false
100,000 30,000 2 5/18.0 分钟/8.49 分钟/74.9%/7.21 分钟/54.6%/1.90 分钟/38.3%/2.00 分钟/32.0%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 2 10/18.0 分钟/8.49 分钟/103%/7.21 分钟/65.6%/1.90 分钟/66.1%/2.00 分钟/48.5%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 2 20/18.0 分钟/8.49 分钟/158%/7.21 分钟/80.3%/1.90 分钟/122%/2.00 分钟/70.4%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 5 5/18.0 分钟/13.4 分钟/102%/10.3 分钟/67.6%/1.90 分钟/38.3%/5.00 分钟/35.8%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 5 10/18.0 分钟/13.4 分钟/130%/10.3 分钟/75.5%/1.90 分钟/66.1%/5.00 分钟/51.3%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 30,000 5 20/18.0 分钟/13.4 分钟/186%/10.3 分钟/85.9%/1.90 分钟/122%/5.00 分钟/72.1%/1.90 分钟/16.1%/1.83 分钟/15.0%/true
100,000 50,000 0.5 5/30.0 分钟/5.48 分钟/34.9%/5.15 分钟/29.9%/2.45 分钟/24.8%/2.38 分钟/22.1%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 0.5 10/30.0 分钟/5.48 分钟/51.6%/5.15 分钟/40.6%/2.45 分钟/41.5%/2.38 分钟/34.0%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 0.5 20/30.0 分钟/5.48 分钟/84.9%/5.15 分钟/57.5%/2.45 分钟/74.8%/2.38 分钟/52.7%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 1 5/30.0 分钟/7.75 分钟/42.5%/7.09 分钟/35.4%/2.45 分钟/24.8%/2.38 分钟/22.1%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 1 10/30.0 分钟/7.75 分钟/59.2%/7.09 分钟/45.3%/2.45 分钟/41.5%/2.38 分钟/34.0%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 1 20/30.0 分钟/7.75 分钟/92.5%/7.09 分钟/60.8%/2.45 分钟/74.8%/2.38 分钟/52.7%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 2 5/30.0 分钟/11.0 分钟/53.2%/9.66 分钟/42.6%/2.45 分钟/24.8%/2.38 分钟/22.1%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 2 10/30.0 分钟/11.0 分钟/69.8%/9.66 分钟/51.4%/2.45 分钟/41.5%/2.38 分钟/34.0%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 2 20/30.0 分钟/11.0 分钟/103%/9.66 分钟/65.2%/2.45 分钟/74.8%/2.38 分钟/52.7%/2.45 分钟/11.5%/2.38 分钟/11.0%/false
100,000 50,000 5 5/30.0 分钟/17.3 分钟/74.4%/14.2 分钟/55.3%/2.45 分钟/24.8%/5.00 分钟/23.9%/2.45 分钟/11.5%/2.38 分钟/11.0%/true
100,000 50,000 5 10/30.0 分钟/17.3 分钟/91.1%/14.2 分钟/62.2%/2.45 分钟/41.5%/5.00 分钟/35.6%/2.45 分钟/11.5%/2.38 分钟/11.0%/true
100,000 50,000 5 20/30.0 分钟/17.3 分钟/124%/14.2 分钟/72.9%/2.45 分钟/74.8%/5.00 分钟/53.8%/2.45 分钟/11.5%/2.38 分钟/11.0%/true
100,000 100,000 0.5 5/1.00 小时/7.75 分钟/21.2%/7.42 分钟/19.4%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 0.5 10/1.00 小时/7.75 分钟/29.6%/7.42 分钟/25.8%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 0.5 20/1.00 小时/7.75 分钟/46.2%/7.42 分钟/37.2%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 1 5/1.00 小时/11.0 分钟/26.6%/10.3 分钟/23.8%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 1 10/1.00 小时/11.0 分钟/34.9%/10.3 分钟/29.9%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 1 20/1.00 小时/11.0 分钟/51.6%/10.3 分钟/40.6%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 2 5/1.00 小时/15.5 分钟/34.2%/14.2 分钟/29.8%/3.46 分钟/14.1%/3.40 分钟/13.2%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 2 10/1.00 小时/15.5 分钟/42.5%/14.2 分钟/35.4%/3.46 分钟/22.4%/3.40 分钟/20.1%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 2 20/1.00 小时/15.5 分钟/59.2%/14.2 分钟/45.3%/3.46 分钟/39.1%/3.40 分钟/32.4%/3.46 分钟/7.44%/3.40 分钟/7.22%/false
100,000 100,000 5 5/1.00 小时/24.5 分钟/49.2%/21.3 分钟/40.6%/3.46 分钟/14.1%/5.00 分钟/13.6%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
100,000 100,000 5 10/1.00 小时/24.5 分钟/57.5%/21.3 分钟/45.4%/3.46 分钟/22.4%/5.00 分钟/20.5%/3.46 分钟/7.44%/3.40 分钟/7.22%/true
100,000 100,000 5 20/1.00 小时/24.5 分钟/74.2%/21.3 分钟/53.8%/3.46 分钟/39.1%/5.00 分钟/32.7%/3.46 分钟/7.44%/3.40 分钟/7.22%/true'''.split('\n')
FIELDS = ['mtbf'] + [f'{k}{x}' for k in ('sync', 'async', 'mem') for x in ('Young', 'First', 'Best', 'Lost')] + ['bound']


def test_figure_settings_and_table_match_the_typescript():
    assert (FIG_NS, FIG_M1S, FIG_DELTAS, FIG_RESTARTS, FIG_STALL, FIG_RESTART_MEM, FIG_KEYS) == (
        [1000, 3000, 10000, 30000, 100000], [30000, 50000, 100000], [0.5, 1, 2, 5], [5, 10, 20], 0.1, 1, ['sync', 'async', 'mem'])
    lines = []
    for st in SETTINGS:
        r = figure_readouts(*st)
        lines.append(f"{r['n']} {r['m1']} {r['d']} {r['r']}/" + '/'.join(r[k] for k in FIELDS).replace(NB, ' '))
    assert lines == TABLE
    assert len(TABLE) == 180 and sum(x.endswith('/true') for x in TABLE) == 18
    # 这张表和设定就是 TypeScript 那边的：读单元测试里的 TABLE 和 lib 导出的常数
    unit = (ROOT / 'tests/unit/ckpt-interval.test.tsx').read_text(encoding='utf-8')
    assert re.search(r"const TABLE = `([^`]*)`\.split\('\\n'\);", unit).group(1).split('\n') == TABLE
    lib = (ROOT / 'src/lib/ckpt-interval.ts').read_text(encoding='utf-8')
    for const in ('CK_NS: readonly number[] = [1000, 3000, 10000, 30000, 100000];', 'CK_M1S: readonly number[] = [30000, 50000, 100000];',
                  'CK_DELTAS: readonly number[] = [0.5, 1, 2, 5];', 'CK_RESTARTS: readonly number[] = [5, 10, 20];', 'CK_STALL = 0.1;', 'CK_RESTART_MEM = 1;',
                  "CK_KEYS: readonly CkKey[] = ['sync', 'async', 'mem'];"):
        assert f'export const {const}' in lib, const
    assert figure_readouts(2, 0, 1, 1) == {
        'n': '10,000', 'm1': '30,000', 'd': '1', 'r': '10', 'mtbf': f'3.00{NB}小时',
        'syncYoung': f'19.0{NB}分钟', 'syncFirst': '16.1%', 'syncBest': f'18.3{NB}分钟', 'syncLost': '15.0%',
        'asyncYoung': f'6.00{NB}分钟', 'asyncFirst': '8.89%', 'asyncBest': f'5.93{NB}分钟', 'asyncLost': '8.52%',
        'memYoung': f'6.00{NB}分钟', 'memFirst': '3.89%', 'memBest': f'5.93{NB}分钟', 'memLost': '3.83%', 'bound': 'false'}


def _mid_dist(x):
    """三位有效数字时 x 的精确值离四舍五入的中点有多远（以最后一位为单位）"""
    q = Fraction(x) / Fraction(10) ** (decimal.Decimal(x).adjusted() - 2)
    return abs(q - math.floor(q) - Fraction(1, 2))


def test_no_readout_sits_near_a_rounding_midpoint():
    # 每个读数（M，每种保存方式的 τ*、一阶估、最低点、损失）按 toPrecision(3) 打印；离中点最近的是 0.0063 个末位，两边的 libm 差几个末位也打印得一样
    worst = Fraction(1)
    for st in SETTINGS:
        m, d, r = _setting(*st)
        xs = [m if m < 60 else m / 60]
        for k in FIG_KEYS:
            s = figure_save(k, d, r)
            y = young_interval(s['stall'], m)
            b = best_interval(m, s['stall'], s['write'])
            xs += [y, 100 * waste_first_order(y, s['stall'], m, s['restart']), b, 100 * lost_share(b, m, s['stall'], s['restart'], s['write'])]
        worst = min(worst, *(_mid_dist(x) for x in xs))
    assert f'{float(worst):.4f}' == '0.0063'
    assert worst > Fraction(1, 1000)


def test_figure_twins_have_the_same_guards_and_messages():
    assert figure_save('sync', 2, 20) == {'stall': 2, 'restart': 20, 'write': 0}
    assert figure_save('async', 2, 20) == {'stall': 0.1, 'restart': 20, 'write': 2}
    assert figure_save('mem', 2, 20) == {'stall': 0.1, 'restart': 1, 'write': 0}
    assert figure_save('sync', 5e-324, 0) == {'stall': 5e-324, 'restart': 0, 'write': 0}
    with pytest.raises(ValueError, match='^the way to save is sync, async or mem, got fast$'):
        figure_save('fast', 1, 10)
    for bad in BAD_POS:
        with pytest.raises(ValueError, match=f'^the save time δ must be a positive finite number, got {_js(bad)}$'):
            figure_save('sync', bad, 10)
    for bad in (-1e-9, float('nan'), float('inf')):
        with pytest.raises(ValueError, match=f'^the restart time R must be a non-negative finite number, got {_js(bad)}$'):
            figure_save('mem', 1, bad)
    assert [figure_min(x) for x in (0.01, 1, 5.93, 18.3129, 999.4)] == [f'0.0100{NB}分钟', f'1.00{NB}分钟', f'5.93{NB}分钟', f'18.3{NB}分钟', f'999{NB}分钟']
    # 正好在中点时和 toPrecision 一样取大的（1.125、10.25 在二进制里是精确的），进位到下一个 10 的幂时少留一位小数：node 给出 1.13、10.3、10.0
    assert [figure_min(x) for x in (1.125, 10.25, 9.9951)] == [f'1.13{NB}分钟', f'10.3{NB}分钟', f'10.0{NB}分钟']
    for bad in (0.0099, 999.5, 1000, float('nan'), -1, float('inf'), True):
        with pytest.raises(ValueError, match=rf'^a time in \[0.01, 999.5\) minutes, got {_js(bad)}$'):
            figure_min(bad)
    assert [figure_pct(x) for x in (0.00001, 0.0593, 0.15, 1.3, 9.9949)] == ['0.00100%', '5.93%', '15.0%', '130%', '999%']
    for bad in (0.0000099, 9.996, 10, float('nan'), -0.1, float('inf'), True):
        with pytest.raises(ValueError, match=rf'^a share whose percentage is in \[0.001, 999.5\), got {_js(bad)}$'):
            figure_pct(bad)
    assert [figure_mtbf(x) for x in (1, 18, 59.9, 60, 180, 6000, 59969)] == [
        f'1.00{NB}分钟', f'18.0{NB}分钟', f'59.9{NB}分钟', f'1.00{NB}小时', f'3.00{NB}小时', f'100{NB}小时', f'999{NB}小时']
    for bad in (0.99, 59970, float('nan'), -1, float('inf'), True):
        with pytest.raises(ValueError, match=rf'^a mean time between failures in \[1, 59970\) minutes, got {_js(bad)}$'):
            figure_mtbf(bad)
    assert [figure_int(x) for x in (0, 999, 1000, 10000, 100000, 1234567, 2**53 - 1)] == ['0', '999', '1,000', '10,000', '100,000', '1,234,567', '9,007,199,254,740,991']
    for bad in (-1, 1.5, float('nan'), 2**53, True):
        with pytest.raises(ValueError, match=f'^a non-negative safe integer, got {_js(bad)}$'):
            figure_int(bad)
    for what, top, pos in (('GPU', 4, 0), ('failure-interval', 2, 1), ('save-time', 3, 2), ('restart', 2, 3)):
        for bad in (-1, top + 1, 0.5, float('nan'), True):
            args = [2, 0, 1, 1]
            args[pos] = bad
            with pytest.raises(ValueError, match=rf'^the {what} slider is an integer in \[0, {top}\], got {_js(bad)}$'):
                figure_readouts(*args)
        args = [2, 0, 1, 1]
        args[pos] = top
        assert figure_readouts(*args)['bound'] in ('true', 'false')
    assert figure_readouts(4, 0, 3, 1)['bound'] == 'true' and figure_readouts(4, 0, 3, 1)['asyncBest'] == f'5.00{NB}分钟'
    # 上面每一句错误信息在 src/lib/ckpt-interval.ts 里也是这样写的（数换成 TypeScript 的插值）
    lib = (ROOT / 'src/lib/ckpt-interval.ts').read_text(encoding='utf-8')
    for msg in ('the way to save is sync, async or mem, got ${key}', '${name} must be a positive finite number, got ${x}', '${name} must be a non-negative finite number, got ${x}',
                'the GPU count N must be a positive integer, got ${n}', "'the per-GPU mean time between failures'", "'the save time δ'", "'the mean time between failures M'",
                "'the interval τ'", "'the restart time R'", "'the stall'", "'the write time'",
                'an async save needs the interval τ to be at least the write time, got τ = ${tau}, write = ${write}',
                'a time in [0.01, 999.5) minutes, got ${t}', 'a share whose percentage is in [0.001, 999.5), got ${r}',
                'a mean time between failures in [1, 59970) minutes, got ${minutes}', 'a non-negative safe integer, got ${n}',
                'the GPU slider is an integer in [0, 4], got ${ni}', 'the failure-interval slider is an integer in [0, 2], got ${mi}',
                'the save-time slider is an integer in [0, 3], got ${di}', 'the restart slider is an integer in [0, 2], got ${ri}'):
        assert msg in lib, msg


def test_the_code_lines_linked_to_the_figure():
    # 本页「手撕」一节的代码（@region:main）里，图的三个 key 各亮哪几行：sync 是停顿进来的那一行，mem 是重启那一行，async 是 τ ≥ 写一次的两行
    src = (ROOT / 'solutions/distributed/fault_tolerance.py').read_text(encoding='utf-8')
    main = src[src.index('# @region:main'):src.index('# @endregion')]
    hl = {k: [ln.split('  # @hl:')[0].strip() for ln in main.split('\n') if ln.endswith(f'# @hl:{k}')] for k in FIG_KEYS}
    assert hl == {'sync': ['wait = math.expm1((tau + stall) / mtbf)'], 'async': ['if tau < write:', 'return max((lo + hi) / 2 * mtbf, write)'],
                  'mem': ['down = math.exp(restart / mtbf)']}
    assert re.findall(r'# @step:(\d)', main) == ['1', '2', '3', '4', '5', '6']
    assert '：' not in ''.join(ln for ln in main.split('\n') if '@step' in ln)
