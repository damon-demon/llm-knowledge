import { readFileSync } from 'node:fs';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import ParallelPlanExplorer, { ParallelPlanPlot, PP_PARAMS } from '../../src/components/viz/ParallelPlanExplorer';
import { amLayer, AM_SEQS, AM_TPS } from '../../src/lib/act-memory';
import { over, readTokens } from '../../src/lib/contrast';
import {
  PP_BATCH,
  PP_CONFIGS,
  PP_GPUS,
  PP_HBM,
  PP_INIT,
  PP_MEM_KEYS,
  PP_PSI,
  PP_RECOMP_NAMES,
  PP_RECOMPS,
  PP_SHAPE,
  PP_TIME_KEYS,
  PP_ZERO_NAMES,
  PPX,
  PPX_TOTAL_X,
  ppBubble,
  ppCheckConfig,
  ppComm,
  ppFirstStageLayers,
  ppFmt,
  ppLayerAct,
  ppLayerActAt,
  ppMemory,
  ppMicroBatches,
  ppPct,
  ppRatio,
  ppReadouts,
  ppState,
  ppTime,
  ppxChipX,
  ppxMemSegs,
  ppxMemX,
  ppxSlots,
  ppxTimeSegs,
  ppxTimeX,
  type PpRecomp,
} from '../../src/lib/parallel-plan';
import { zeroBytesPerParam, type ZeroStage } from '../../src/lib/zero';

const render = (ci: number, z: number, ri: number) => renderToStaticMarkup(<ParallelPlanPlot ci={ci} z={z} ri={ri} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const ALL = PP_CONFIGS.flatMap((_, ci) => [0, 1, 2, 3].flatMap((z) => [0, 1, 2].map((ri) => [ci, z, ri] as const)));
const GB = 1e9;
// 每种配置一行（顺序同 PP_CONFIGS）；每一项是「ZeRO 的级、重算的档（0 不重算、1 选择性、2 整层）」后面是参数/梯度/优化器状态/激活/合计/放不放得下/bubble/重算/计算/张量并行/数据并行/流水线，
// 数和单位之间的不断行空格写成普通空格；这张表另用 Python 的 Fraction 算过
const TABLE = `00:140 GB/140 GB/840 GB/521 GB/1.64 TB/放不下/0/0/100%/0/276 GB/0 01:140 GB/140 GB/840 GB/91.3 GB/1.21 TB/放不下/0/2.50%/97.5%/0/276 GB/0 02:140 GB/140 GB/840 GB/5.37 GB/1.13 TB/放不下/0/25.0%/75.0%/0/276 GB/0 10:140 GB/140 GB/13.1 GB/521 GB/814 GB/放不下/0/0/100%/0/276 GB/0 11:140 GB/140 GB/13.1 GB/91.3 GB/384 GB/放不下/0/2.50%/97.5%/0/276 GB/0 12:140 GB/140 GB/13.1 GB/5.37 GB/298 GB/放不下/0/25.0%/75.0%/0/276 GB/0 20:140 GB/2.19 GB/13.1 GB/521 GB/676 GB/放不下/0/0/100%/0/689 GB/0 21:140 GB/2.19 GB/13.1 GB/91.3 GB/247 GB/放不下/0/2.50%/97.5%/0/689 GB/0 22:140 GB/2.19 GB/13.1 GB/5.37 GB/161 GB/放不下/0/25.0%/75.0%/0/689 GB/0 30:2.19 GB/2.19 GB/13.1 GB/521 GB/538 GB/放不下/0/0/100%/0/1.65 TB/0 31:2.19 GB/2.19 GB/13.1 GB/91.3 GB/109 GB/放不下/0/2.50%/97.5%/0/1.65 TB/0 32:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/0/25.0%/75.0%/0/1.65 TB/0
00:17.5 GB/17.5 GB/105 GB/65.1 GB/205 GB/放不下/0/0/100%/1.20 TB/30.6 GB/0 01:17.5 GB/17.5 GB/105 GB/11.4 GB/151 GB/放不下/0/2.50%/97.5%/1.20 TB/30.6 GB/0 02:17.5 GB/17.5 GB/105 GB/5.37 GB/145 GB/放不下/0/25.0%/75.0%/1.80 TB/30.6 GB/0 10:17.5 GB/17.5 GB/13.1 GB/65.1 GB/113 GB/放不下/0/0/100%/1.20 TB/30.6 GB/0 11:17.5 GB/17.5 GB/13.1 GB/11.4 GB/59.5 GB/放得下/0/2.50%/97.5%/1.20 TB/30.6 GB/0 12:17.5 GB/17.5 GB/13.1 GB/5.37 GB/53.5 GB/放得下/0/25.0%/75.0%/1.80 TB/30.6 GB/0 20:17.5 GB/2.19 GB/13.1 GB/65.1 GB/97.9 GB/放不下/0/0/100%/1.20 TB/505 GB/0 21:17.5 GB/2.19 GB/13.1 GB/11.4 GB/44.2 GB/放得下/0/2.50%/97.5%/1.20 TB/505 GB/0 22:17.5 GB/2.19 GB/13.1 GB/5.37 GB/38.2 GB/放得下/0/25.0%/75.0%/1.80 TB/505 GB/0 30:2.19 GB/2.19 GB/13.1 GB/65.1 GB/82.6 GB/放不下/0/0/100%/1.20 TB/1.47 TB/0 31:2.19 GB/2.19 GB/13.1 GB/11.4 GB/28.9 GB/放得下/0/2.50%/97.5%/1.20 TB/1.47 TB/0 32:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/0/25.0%/75.0%/1.80 TB/1.47 TB/0
00:17.5 GB/17.5 GB/105 GB/130 GB/270 GB/放不下/3.03%/0/97.0%/515 GB/30.6 GB/537 MB 01:17.5 GB/17.5 GB/105 GB/22.8 GB/163 GB/放不下/3.03%/2.42%/94.5%/515 GB/30.6 GB/537 MB 02:17.5 GB/17.5 GB/105 GB/5.37 GB/145 GB/放不下/3.03%/24.2%/72.7%/773 GB/30.6 GB/537 MB 10:17.5 GB/17.5 GB/13.1 GB/130 GB/178 GB/放不下/3.03%/0/97.0%/515 GB/30.6 GB/537 MB 11:17.5 GB/17.5 GB/13.1 GB/22.8 GB/70.9 GB/放得下/3.03%/2.42%/94.5%/515 GB/30.6 GB/537 MB 12:17.5 GB/17.5 GB/13.1 GB/5.37 GB/53.5 GB/放得下/3.03%/24.2%/72.7%/773 GB/30.6 GB/537 MB 20:17.5 GB/2.19 GB/13.1 GB/130 GB/163 GB/放不下/3.03%/0/97.0%/515 GB/505 GB/537 MB 21:17.5 GB/2.19 GB/13.1 GB/22.8 GB/55.6 GB/放得下/3.03%/2.42%/94.5%/515 GB/505 GB/537 MB 22:17.5 GB/2.19 GB/13.1 GB/5.37 GB/38.2 GB/放得下/3.03%/24.2%/72.7%/773 GB/505 GB/537 MB 30:2.19 GB/2.19 GB/13.1 GB/130 GB/148 GB/放不下/3.03%/0/97.0%/515 GB/1.47 TB/537 MB 31:2.19 GB/2.19 GB/13.1 GB/22.8 GB/40.3 GB/放得下/3.03%/2.42%/94.5%/515 GB/1.47 TB/537 MB 32:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/3.03%/24.2%/72.7%/773 GB/1.47 TB/537 MB
00:17.5 GB/17.5 GB/105 GB/521 GB/661 GB/放不下/17.9%/0/82.1%/0/30.6 GB/2.15 GB 01:17.5 GB/17.5 GB/105 GB/91.3 GB/231 GB/放不下/17.9%/2.05%/80.0%/0/30.6 GB/2.15 GB 02:17.5 GB/17.5 GB/105 GB/5.37 GB/145 GB/放不下/17.9%/20.5%/61.5%/0/30.6 GB/2.15 GB 10:17.5 GB/17.5 GB/13.1 GB/521 GB/569 GB/放不下/17.9%/0/82.1%/0/30.6 GB/2.15 GB 11:17.5 GB/17.5 GB/13.1 GB/91.3 GB/139 GB/放不下/17.9%/2.05%/80.0%/0/30.6 GB/2.15 GB 12:17.5 GB/17.5 GB/13.1 GB/5.37 GB/53.5 GB/放得下/17.9%/20.5%/61.5%/0/30.6 GB/2.15 GB 20:17.5 GB/2.19 GB/13.1 GB/521 GB/554 GB/放不下/17.9%/0/82.1%/0/505 GB/2.15 GB 21:17.5 GB/2.19 GB/13.1 GB/91.3 GB/124 GB/放不下/17.9%/2.05%/80.0%/0/505 GB/2.15 GB 22:17.5 GB/2.19 GB/13.1 GB/5.37 GB/38.2 GB/放得下/17.9%/20.5%/61.5%/0/505 GB/2.15 GB 30:2.19 GB/2.19 GB/13.1 GB/521 GB/538 GB/放不下/17.9%/0/82.1%/0/1.47 TB/2.15 GB 31:2.19 GB/2.19 GB/13.1 GB/91.3 GB/109 GB/放不下/17.9%/2.05%/80.0%/0/1.47 TB/2.15 GB 32:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/17.9%/20.5%/61.5%/0/1.47 TB/2.15 GB
00:2.19 GB/2.19 GB/13.1 GB/65.1 GB/82.6 GB/放不下/2.66%/0/97.3%/1.20 TB/0/2.15 GB 01:2.19 GB/2.19 GB/13.1 GB/11.4 GB/28.9 GB/放得下/2.66%/2.43%/94.9%/1.20 TB/0/2.15 GB 02:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/2.66%/24.3%/73.0%/1.80 TB/0/2.15 GB 10:2.19 GB/2.19 GB/13.1 GB/65.1 GB/82.6 GB/放不下/2.66%/0/97.3%/1.20 TB/0/2.15 GB 11:2.19 GB/2.19 GB/13.1 GB/11.4 GB/28.9 GB/放得下/2.66%/2.43%/94.9%/1.20 TB/0/2.15 GB 12:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/2.66%/24.3%/73.0%/1.80 TB/0/2.15 GB 20:2.19 GB/2.19 GB/13.1 GB/65.1 GB/82.6 GB/放不下/2.66%/0/97.3%/1.20 TB/0/2.15 GB 21:2.19 GB/2.19 GB/13.1 GB/11.4 GB/28.9 GB/放得下/2.66%/2.43%/94.9%/1.20 TB/0/2.15 GB 22:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/2.66%/24.3%/73.0%/1.80 TB/0/2.15 GB 30:2.19 GB/2.19 GB/13.1 GB/65.1 GB/82.6 GB/放不下/2.66%/0/97.3%/1.20 TB/0/2.15 GB 31:2.19 GB/2.19 GB/13.1 GB/11.4 GB/28.9 GB/放得下/2.66%/2.43%/94.9%/1.20 TB/0/2.15 GB 32:2.19 GB/2.19 GB/13.1 GB/5.37 GB/22.9 GB/放得下/2.66%/24.3%/73.0%/1.80 TB/0/2.15 GB`.split('\n');
const line = (ci: number) =>
  [0, 1, 2, 3]
    .flatMap((z) =>
      [0, 1, 2].map((ri) => {
        const r = ppReadouts(ci, z, ri);
        return `${z}${ri}:${[r.param, r.grad, r.optim, r.act, r.total, r.fit, r.bubble, r.recomp, r.compute, r.tp, r.dp, r.pp].join('/')}`.replaceAll('\u00a0', ' ');
      }),
    )
    .join(' ');

describe('the plan of a 70B model on 64 GPUs (示意)', () => {
  it('the settings and the sliders’ start: 8 × 1 × 8, ZeRO-1, selective recompute', () => {
    expect([PP_PSI, PP_GPUS, PP_BATCH, PP_HBM]).toEqual([7e10, 64, 256, 80e9]);
    expect(PP_SHAPE).toEqual({ h: 8192, a: 64, L: 80, s: 4096, b: 1 });
    expect(PP_CONFIGS).toEqual([
      { t: 1, p: 1, n: 64 },
      { t: 8, p: 1, n: 8 },
      { t: 4, p: 2, n: 8 },
      { t: 1, p: 8, n: 8 },
      { t: 8, p: 8, n: 1 },
    ]);
    // 五种配置都是 64 张卡、都过守卫；m = 256/N_DP
    for (const c of PP_CONFIGS) expect(c.t * c.p * c.n).toBe(64);
    expect(PP_CONFIGS.map(ppMicroBatches)).toEqual([4, 32, 32, 32, 256]);
    expect(PP_ZERO_NAMES).toEqual(['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3']);
    expect(PP_RECOMPS).toEqual(['none', 'sel', 'full']);
    expect(PP_RECOMP_NAMES).toEqual({ none: '不重算', sel: '选择性重算', full: '整层重算' });
    expect(PP_INIT).toEqual({ c: 1, z: 1, r: 1 });
    expect(PP_MEM_KEYS).toEqual(['param', 'grad', 'optim', 'act']);
    expect(PP_TIME_KEYS).toEqual(['compute', 'recomp', 'bubble']);
  });

  it('the model states are zero.ts’s bytes on Ψ/(tp) parameters: 140 / 48.125 / 32.8125 / 17.5 GB at t·p = 8, 1120 / 293.125 / 155.3125 / 17.5 GB at 1 × 1 × 64', () => {
    for (const c of PP_CONFIGS)
      for (const z of [0, 1, 2, 3] as ZeroStage[]) {
        const st = ppState(z, c);
        // ZeRO 在 N_DP 张卡之间切，切的是每张卡那 1/(tp) 的参数（除数是 N_DP，不是 N_DP·t·p）
        expect(st.param + st.grad + st.optim).toBe((zeroBytesPerParam(z, c.n) * PP_PSI) / (c.t * c.p));
        expect(st.param).toBe((2 * PP_PSI) / (c.t * c.p) / (z >= 3 ? c.n : 1));
        expect(st.grad).toBe((2 * PP_PSI) / (c.t * c.p) / (z >= 2 ? c.n : 1));
        expect(st.optim).toBe((12 * PP_PSI) / (c.t * c.p) / (z >= 1 ? c.n : 1));
      }
    const states = (ci: number) => [0, 1, 2, 3].map((z) => {
      const st = ppState(z, PP_CONFIGS[ci]);
      return (st.param + st.grad + st.optim) / GB;
    });
    expect(states(1)).toEqual([140, 48.125, 32.8125, 17.5]);
    expect(states(2)).toEqual([140, 48.125, 32.8125, 17.5]);
    expect(states(3)).toEqual([140, 48.125, 32.8125, 17.5]);
    // zero-fsdp 那一页 70B 在 64 张卡上：16Ψ = 1120 GB，ZeRO-2 约 155 GB，ZeRO-3 17.5 GB
    expect(states(0)).toEqual([1120, 293.125, 155.3125, 17.5]);
    // N_DP = 1 时 ZeRO 什么都不切
    expect(states(4)).toEqual([17.5, 17.5, 17.5, 17.5]);
    // ZeRO-3 时每张卡都是 16Ψ/64
    for (const c of PP_CONFIGS) {
      const st = ppState(3, c);
      expect(st.param + st.grad + st.optim).toBe((16 * PP_PSI) / 64);
    }
  });

  it('zero.ts is read, not copied: with its bytes and sharding mocked, the states change', async () => {
    vi.resetModules();
    vi.doMock('../../src/lib/zero', () => ({ BYTES_PER_PARAM: { param: 3, grad: 5, optim: 24 }, isSharded: (stage: number, state: string) => state === 'grad' && stage >= 1 }));
    const mocked = await import('../../src/lib/parallel-plan');
    expect(mocked.ppState(1, { t: 8, p: 1, n: 8 })).toEqual({ param: 3 * 8.75e9, grad: (5 * 8.75e9) / 8, optim: 24 * 8.75e9 });
    expect(mocked.ppState(3, { t: 1, p: 1, n: 64 })).toEqual({ param: 3 * 7e10, grad: (5 * 7e10) / 64, optim: 24 * 7e10 });
    vi.doUnmock('../../src/lib/zero');
    vi.resetModules();
    const real = await import('../../src/lib/parallel-plan');
    expect(real.ppState(1, { t: 8, p: 1, n: 8 })).toEqual({ param: 17.5e9, grad: 17.5e9, optim: 13.125e9 });
  });

  it('a layer’s activations are act-memory.ts’s amLayer at GPT-3 175B’s shape, with sequence parallelism on whenever t > 1', () => {
    const gpt3 = { h: 12288, a: 96, s: 0, b: 1 };
    for (const s of AM_SEQS)
      for (const t of AM_TPS) {
        const shape = { ...gpt3, s };
        expect(ppLayerActAt(shape, t, 'none')).toBe(amLayer(s, t, { sp: t > 1, sel: false, fa: false }));
        expect(ppLayerActAt(shape, t, 'sel')).toBe(amLayer(s, t, { sp: t > 1, sel: true, fa: false }));
        // t = 1 时开不开序列并行一样
        if (t === 1) expect(ppLayerActAt(shape, t, 'none')).toBe(amLayer(s, 1, { sp: false, sel: false, fa: false }));
        // 整层重算每层只存输入 2sbh，不除以 t
        expect(ppLayerActAt(shape, t, 'full')).toBe(2 * s * 12288);
      }
    // 本图的形状：sbh = 2^25，5as/h = 160；不重算 194sbh/t，选择性 34sbh/t，整层 2sbh
    const sbh = 2 ** 25;
    expect([1, 4, 8].map((t) => ppLayerAct(t, 'none'))).toEqual([194 * sbh, (194 * sbh) / 4, (194 * sbh) / 8]);
    expect([1, 4, 8].map((t) => ppLayerAct(t, 'sel'))).toEqual([34 * sbh, (34 * sbh) / 4, (34 * sbh) / 8]);
    expect([1, 4, 8].map((t) => ppLayerAct(t, 'full'))).toEqual([2 * sbh, 2 * sbh, 2 * sbh]);
    // 1F1B 的第一级存 min(m, p) 个 micro-batch、每个 L/p 层：五种配置都是 80 层；m < p 时少
    expect(PP_CONFIGS.map((c) => ppFirstStageLayers(c.p, ppMicroBatches(c)))).toEqual([80, 80, 80, 80, 80]);
    expect([ppFirstStageLayers(8, 4), ppFirstStageLayers(8, 8), ppFirstStageLayers(8, 9), ppFirstStageLayers(2, 1), ppFirstStageLayers(80, 1)]).toEqual([40, 80, 80, 40, 1]);
    // 显存里的激活就是第一级的层数乘一层：p = 8 时没有比 p = 1 少（激活不随 p 变）
    expect(ppMemory(PP_CONFIGS[3], 1, 'sel').act).toBe(ppMemory(PP_CONFIGS[0], 1, 'sel').act);
    expect(ppMemory(PP_CONFIGS[3], 1, 'sel').act).toBe(80 * 34 * sbh);
    expect(ppMemory(PP_CONFIGS[1], 1, 'sel').act).toBe((80 * 34 * sbh) / 8);
  });

  it('the bubble is (p − 1)/(m + p − 1), 7/39 at p = 8, m = 32 as pipeline-parallel’s pipe-calc; HFU/MFU is 1, 40/39 and 4/3; the step adds up to 1', () => {
    expect(ppBubble(8, 32)).toBe(7 / 39);
    expect(ppPct(ppBubble(8, 32))).toBe('17.9%');
    expect([ppBubble(2, 32), ppBubble(8, 256), ppBubble(1, 4), ppBubble(1, 1), ppBubble(8, 8)]).toEqual([1 / 33, 7 / 263, 0, 0, 7 / 15]);
    // 选择性重算：2205.05198 v1 附录 A 的正文每层每个 micro-batch 多 4bs²h 次运算，去掉词表那一项是 (1 + 2s/9h)/(1 + s/6h)，s/h = 1/2 时是 40/39（附录 A 的式 8 比式 7 是 14/13，和正文对不上）
    expect(ppRatio('none')).toBe(1);
    expect(Math.abs(ppRatio('sel') - 40 / 39)).toBeLessThan(1e-15);
    expect(ppRatio('sel')).toBe((1 + (2 * 4096) / (9 * 8192)) / (1 + 4096 / (6 * 8192)));
    expect(ppRatio('full')).toBe(4 / 3);
    for (const c of PP_CONFIGS)
      for (const r of PP_RECOMPS) {
        const tm = ppTime(c, r);
        const beta = ppBubble(c.p, ppMicroBatches(c));
        expect(tm.bubble).toBe(beta);
        // MFU 的上限是 (1 − bubble)/(HFU/MFU)：HFU 的 4/3 不乘到 MFU 上
        expect(tm.compute).toBe((1 - beta) / ppRatio(r));
        expect(Math.abs(tm.compute + tm.recomp + tm.bubble - 1)).toBeLessThan(1e-15);
        if (r === 'none') expect(tm.recomp).toBe(0);
      }
    expect(ppTime(PP_CONFIGS[3], 'full').compute).toBe((32 / 39) * 0.75);
  });

  it('the communication: TP 8bsh(t − 1)/t a layer a micro-batch (6 all-reduces with full recompute), DP 2, m + 1 or 3m times Ψ/(tp) ring-scaled, PP m·bsh/t a boundary a direction', () => {
    const bsh = 2 ** 25;
    for (const [ci, c] of PP_CONFIGS.entries())
      for (const z of [0, 1, 2, 3])
        for (const r of PP_RECOMPS) {
          const m = ppMicroBatches(c);
          const x = ppComm(c, z, r);
          // tensor-parallel 那一页：每层每个 micro-batch 8bsh(t − 1)/t 个元素（4 次 all-reduce），整层重算 6 次；每张卡 L/p 层、m 个 micro-batch，BF16
          expect(x.tp, `${ci} ${z} ${r}`).toBe(m * (80 / c.p) * (r === 'full' ? 12 : 8) * bsh * ((c.t - 1) / c.t) * 2);
          const times = z <= 1 ? 2 : z === 2 ? m + 1 : 3 * m;
          expect(x.dp).toBe(times * ((c.n - 1) / c.n) * (7e10 / (c.t * c.p)) * 2);
          expect(x.pp).toBe(c.p > 1 ? (m * bsh * 2) / c.t : 0);
        }
    // 8 × 1 × 8：张量并行 32 × 80 × 8bsh·7/8 × 2 字节 = 1.20 TB；数据并行 2 × 7/8 × 8.75 × 10⁹ × 2 = 30.625 GB；ZeRO-3 是 3 × 32 倍
    expect(ppComm(PP_CONFIGS[1], 1, 'sel')).toEqual({ tp: 1202590842880, dp: 30.625e9, pp: 0 });
    expect(ppComm(PP_CONFIGS[1], 3, 'none').dp).toBe(96 * 7 / 8 * 8.75e9 * 2);
    expect(ppComm(PP_CONFIGS[1], 2, 'none').dp).toBe(33 * 7 / 8 * 8.75e9 * 2);
    // 选择性重算不多通信，整层重算是 1.5 倍
    expect(ppComm(PP_CONFIGS[1], 1, 'sel').tp).toBe(ppComm(PP_CONFIGS[1], 1, 'none').tp);
    expect(ppComm(PP_CONFIGS[1], 1, 'full').tp).toBe(1.5 * ppComm(PP_CONFIGS[1], 1, 'none').tp);
    // 1 × 1 × 64 的 ZeRO-3：zero-fsdp 那一页不累积、不乘 (N_DP − 1)/N_DP 时的约 420 GB（3Ψ × 2 字节），累积 m = 4 个、乘 63/64 是 1.65 TB
    expect(ppComm(PP_CONFIGS[0], 3, 'none').dp).toBe(4 * 420e9 * (63 / 64));
    // 流水线：相邻两级之间一个方向每个 micro-batch bsh/t 个元素（pipeline-parallel 那一页的 p2p_bytes），乘 m
    expect([2, 3, 4].map((ci) => ppComm(PP_CONFIGS[ci], 0, 'none').pp)).toEqual([536870912, 2147483648, 2147483648]);
    expect(ppComm(PP_CONFIGS[4], 0, 'none').dp).toBe(0);
  });

  it('the guards of the model and the formats, on both sides', () => {
    for (const bad of [0, -1, 1.5, NaN, Infinity]) {
      expect(() => ppCheckConfig({ t: bad, p: 1, n: 64 })).toThrow(`the parallel degrees t, p, N_DP must be positive integers, got ${bad}, 1, 64`);
      expect(() => ppCheckConfig({ t: 1, p: bad, n: 64 })).toThrow(`the parallel degrees t, p, N_DP must be positive integers, got 1, ${bad}, 64`);
      expect(() => ppCheckConfig({ t: 1, p: 1, n: bad })).toThrow(`the parallel degrees t, p, N_DP must be positive integers, got 1, 1, ${bad}`);
    }
    // t 要整除头数 64（4h = 512a，整除 a 就整除 4h）；p 要整除 80 层；N_DP·b 要整除 256；乘起来要是 64
    for (const t of [3, 5, 6, 128]) expect(() => ppCheckConfig({ t, p: 1, n: 1 })).toThrow(`t must divide the heads a = 64, got t = ${t}`);
    expect((4 * PP_SHAPE.h) % PP_SHAPE.a).toBe(0);
    for (const p of [3, 6, 32, 160]) expect(() => ppCheckConfig({ t: 1, p, n: 1 })).toThrow(`p must divide the layers L = 80, got p = ${p}`);
    for (const n of [3, 512]) expect(() => ppCheckConfig({ t: 1, p: 1, n })).toThrow(`N_DP·b must divide the global batch 256, got N_DP = ${n}`);
    for (const [t, p, n] of [
      [1, 1, 32],
      [8, 8, 2],
      [64, 80, 256],
    ])
      expect(() => ppCheckConfig({ t, p, n })).toThrow(`t·p·N_DP must be the 64 GPUs, got ${t}·${p}·${n} = ${t * p * n}`);
    // 收的一侧：t = 64（整除 64）、p = 1 或 80 的约数、N_DP = 256（整除 256）都过各自那一条
    for (const c of [
      { t: 64, p: 1, n: 1 },
      { t: 1, p: 16, n: 4 },
      { t: 2, p: 2, n: 16 },
      { t: 16, p: 4, n: 1 },
    ])
      expect(() => ppCheckConfig(c)).not.toThrow();
    expect(() => ppCheckConfig({ t: 1, p: 1, n: 256 })).toThrow('t·p·N_DP must be the 64 GPUs, got 1·1·256 = 256');
    expect(() => ppCheckConfig({ t: 1, p: 80, n: 1 })).toThrow('t·p·N_DP must be the 64 GPUs, got 1·80·1 = 80');
    expect(() => ppMicroBatches({ t: 2, p: 1, n: 64 })).toThrow('t·p·N_DP must be the 64 GPUs, got 2·1·64 = 128');
    for (const bad of [0, -1, 1.5, NaN]) {
      expect(() => ppLayerActAt({ h: bad, a: 1, s: 1, b: 1 }, 1, 'none')).toThrow(`the shape h, a, s, b must be positive integers, got ${bad}, 1, 1, 1`);
      expect(() => ppLayerActAt({ h: 1, a: 1, s: 1, b: bad }, 1, 'none')).toThrow(`the shape h, a, s, b must be positive integers, got 1, 1, 1, ${bad}`);
      expect(() => ppLayerAct(bad, 'none')).toThrow(`the tensor-parallel degree must be a positive integer, got ${bad}`);
      expect(() => ppFirstStageLayers(8, bad)).toThrow(`the number of micro-batches m must be a positive integer, got ${bad}`);
      expect(() => ppBubble(bad, 8)).toThrow(`the number of stages p must be a positive integer, got ${bad}`);
      expect(() => ppBubble(8, bad)).toThrow(`the number of micro-batches m must be a positive integer, got ${bad}`);
    }
    expect(ppLayerActAt({ h: 1, a: 1, s: 1, b: 1 }, 1, 'none')).toBe(39);
    for (const bad of ['all', '', 'Sel']) {
      expect(() => ppLayerAct(8, bad as PpRecomp)).toThrow(`the recompute mode is none, sel or full, got ${bad}`);
      expect(() => ppRatio(bad as PpRecomp)).toThrow(`the recompute mode is none, sel or full, got ${bad}`);
      expect(() => ppComm(PP_CONFIGS[1], 1, bad as PpRecomp)).toThrow(`the recompute mode is none, sel or full, got ${bad}`);
    }
    for (const p of [0, 3, 160, 1.5]) expect(() => ppFirstStageLayers(p, 8)).toThrow(`p must divide the layers L = 80, got p = ${p}`);
    for (const bad of [-1, 4, 0.5, NaN]) {
      expect(() => ppState(bad, PP_CONFIGS[1])).toThrow(`the ZeRO stage is 0, 1, 2 or 3, got ${bad}`);
      expect(() => ppComm(PP_CONFIGS[1], bad, 'sel')).toThrow(`the ZeRO stage is 0, 1, 2 or 3, got ${bad}`);
    }
    // 进位到 1000 时换下一个单位；TB 没有下一个，999.5 TB 起不收
    expect([0, 1e6, 999.4e6, 999.6e6, 1e9, 298493709120, 999.6e9, 1653750000000, 999.4e12].map(ppFmt)).toEqual(['0', '1.00\u00a0MB', '999\u00a0MB', '1.00\u00a0GB', '1.00\u00a0GB', '298\u00a0GB', '1.00\u00a0TB', '1.65\u00a0TB', '999\u00a0TB']);
    for (const bad of [999999, 999.5e12, 1e15, -1, NaN, Infinity]) expect(() => ppFmt(bad)).toThrow(`bytes are 0 or in [1e6, 999.5e12), got ${bad}`);
    expect([0, 1, 7 / 39, 1 / 33, 0.25, 1e-8].map(ppPct)).toEqual(['0', '100%', '17.9%', '3.03%', '25.0%', '0.00000100%']);
    for (const bad of [9e-9, 1.0001, -0.5, NaN]) expect(() => ppPct(bad)).toThrow(`a share is 0 or in [1e-8, 1], got ${bad}`);
    for (const bad of [-1, 5, 0.5, NaN]) expect(() => ppReadouts(bad, 1, 1)).toThrow(`the configuration switch is an integer in [0, 4], got ${bad}`);
    for (const bad of [-1, 4, 0.5, NaN]) expect(() => ppReadouts(1, bad, 1)).toThrow(`the ZeRO switch is an integer in [0, 3], got ${bad}`);
    for (const bad of [-1, 3, 0.5, NaN]) expect(() => ppReadouts(1, 1, bad)).toThrow(`the recompute switch is an integer in [0, 2], got ${bad}`);
  });

  it('the readouts at every setting, none near a rounding midpoint', () => {
    for (let ci = 0; ci < PP_CONFIGS.length; ci++) expect(line(ci)).toBe(TABLE[ci]);
    expect(TABLE.length).toBe(5);
    for (const [ci, z, ri] of ALL) {
      const r = ppReadouts(ci, z, ri);
      const c = PP_CONFIGS[ci];
      expect([r.cfg, r.m, r.zero, r.re]).toEqual([`${c.t} × ${c.p} × ${c.n}`, String(256 / c.n), PP_ZERO_NAMES[z], PP_RECOMP_NAMES[PP_RECOMPS[ri]]]);
      // 放不放得下按合计的字节数比 80 × 10⁹
      expect(r.fit).toBe(ppMemory(c, z, PP_RECOMPS[ri]).total <= 80e9 ? '放得下' : '放不下');
    }
    expect(ppReadouts(1, 1, 1)).toEqual({
      cfg: '8 × 1 × 8',
      m: '32',
      zero: 'ZeRO-1',
      re: '选择性重算',
      param: '17.5\u00a0GB',
      grad: '17.5\u00a0GB',
      optim: '13.1\u00a0GB',
      act: '11.4\u00a0GB',
      total: '59.5\u00a0GB',
      fit: '放得下',
      bubble: '0',
      recomp: '2.50%',
      compute: '97.5%',
      tp: '1.20\u00a0TB',
      dp: '30.6\u00a0GB',
      pp: '0',
    });
    // 三位有效数字：每个字节数（精确的整数）和百分数离进位的中点都在末位的 0.006 以外；
    // 最近的是 1 × 1 × 64、ZeRO-1、整层重算的合计 298493709120 字节，298.49370912 GB 差末位的 0.00629088
    let worst = 1;
    let at = '';
    for (const [ci, z, ri] of ALL) {
      const c = PP_CONFIGS[ci];
      const r = PP_RECOMPS[ri];
      const mem = ppMemory(c, z, r);
      const tm = ppTime(c, r);
      const cm = ppComm(c, z, r);
      for (const [k, y] of [...Object.entries(mem), ...Object.entries(cm), ...Object.entries(tm).map(([k, f]) => [k, 100 * f] as const)] as [string, number][]) {
        if (y === 0) continue;
        const f = ((y / 10 ** Math.floor(Math.log10(y))) * 100) % 1;
        if (Math.abs(f - 0.5) < worst) [worst, at] = [Math.abs(f - 0.5), `${ci} ${z} ${ri} ${k}`];
      }
    }
    expect(worst).toBeGreaterThan(0.006);
    // 准确值是 0.00629088；这里的 worst 经过一次除法和取余，差的只是浮点的舍入
    expect(Math.abs(worst - 0.00629088)).toBeLessThan(1e-9);
    expect(at).toBe('0 1 2 total');
  });
});

describe('ParallelPlanPlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect(PPX).toEqual({ W: 400, H: 150, TITLE_Y: 14, Y_MEM: 22, AXIS_Y: 42, TICK_Y: 53, TITLE2_Y: 72, Y_TIME: 80, AXIS2_Y: 100, TICK2_Y: 111, LEGEND_Y: 128, LEGEND_Y2: 144, X0: 8, BW: 280, BAR_H: 16, CAP: 160e9, GAP: 4, MINW: 8, CHIP_W: 6, CHIP_H: 10 });
    expect([0, 40e9, 80e9, 120e9, 160e9, 1e12].map(ppxMemX)).toEqual([8, 78, 148, 218, 288, 288]);
    for (const bad of [-1, NaN, Infinity]) expect(() => ppxMemX(bad)).toThrow(`bytes must be a finite number ≥ 0, got ${bad}`);
    expect([0, 0.25, 0.5, 0.75, 1].map(ppxTimeX)).toEqual([8, 78, 148, 218, 288]);
    for (const bad of [-0.01, 1.01, NaN]) expect(() => ppxTimeX(bad)).toThrow(`a fraction in [0, 1], got ${bad}`);
    expect(ppxSlots(PP_MEM_KEYS)).toEqual([
      { key: 'param', x: 292, w: 8 },
      { key: 'grad', x: 300, w: 8 },
      { key: 'optim', x: 308, w: 8 },
      { key: 'act', x: 316, w: 8 },
    ]);
    expect(ppxSlots(['compute'])).toEqual([{ key: 'compute', x: 292, w: 8 }]);
    expect(ppxSlots([])).toEqual([]);
    expect([ppxChipX({ x: 292 }), ppxChipX({ x: 316 })]).toEqual([293, 317]);
    expect(PPX_TOTAL_X).toBe(328);
    // 小格里的色块比格子窄、比条矮；标题在条上面 4 以上，刻度的字在 3 长的刻度线下面，第二个标题在刻度下面，图例两行，都在画板里
    expect([PPX.CHIP_W < PPX.MINW, PPX.CHIP_H < PPX.BAR_H]).toEqual([true, true]);
    expect(PPX.TITLE_Y + 2.7 + 4).toBeLessThanOrEqual(PPX.Y_MEM);
    expect(PPX.AXIS_Y - (PPX.Y_MEM + PPX.BAR_H)).toBe(4);
    expect(PPX.TICK_Y - 0.8 * 9).toBeGreaterThan(PPX.AXIS_Y + 3);
    expect(PPX.TITLE2_Y - 0.8 * 10).toBeGreaterThanOrEqual(PPX.TICK_Y + 2.7 + 4);
    expect(PPX.TITLE2_Y + 2.7 + 4).toBeLessThanOrEqual(PPX.Y_TIME);
    expect(PPX.Y_MEM - 3).toBeGreaterThanOrEqual(PPX.TITLE_Y + 2.7);
    expect(PPX.AXIS2_Y - (PPX.Y_TIME + PPX.BAR_H)).toBe(4);
    expect(PPX.TICK2_Y - 0.8 * 9).toBeGreaterThan(PPX.AXIS2_Y + 3);
    expect(PPX.LEGEND_Y - 8).toBeGreaterThanOrEqual(PPX.TICK2_Y + 2.7 + 4);
    expect(PPX.LEGEND_Y2 - PPX.LEGEND_Y).toBeGreaterThanOrEqual(14);
    expect(PPX.LEGEND_Y2 + 2.7 + 2).toBeLessThanOrEqual(PPX.H);
    // 显存的合计按每个字 6 宽算，最宽的「1.64 TB」写到 328 + 42 = 370，还在画板里
    expect(PPX_TOTAL_X + 6 * '1.64\u00a0TB'.length).toBeLessThanOrEqual(PPX.W - 4);
  });

  it('the bars run left to right in the order of the keys, clipped at 160 GB, zero and unseen segments dropped; every key with a value has an 8-wide slot right of the axis', () => {
    const str = (gs: readonly { key: string; x: number; w: number }[]) => gs.map((g) => `${g.key}@${g.x}+${g.w}`);
    // 默认 8 × 1 × 8、ZeRO-1、选择性重算：17.5 + 17.5 + 13.125 + 11.4 GB，一 GB 1.75 宽
    expect(str(ppxMemSegs(ppMemory(PP_CONFIGS[1], 1, 'sel')))).toEqual(['param@8+30.63', 'grad@38.63+30.62', 'optim@69.25+22.97', 'act@92.22+19.96']);
    // 1 × 1 × 64 的 DDP：参数 140 GB，梯度只画到 160 GB，优化器状态和激活画不下
    expect(str(ppxMemSegs(ppMemory(PP_CONFIGS[0], 0, 'none')))).toEqual(['param@8+245', 'grad@253+35']);
    expect(str(ppxTimeSegs(ppTime(PP_CONFIGS[1], 'sel')))).toEqual(['compute@8+273', 'recomp@281+7']);
    expect(str(ppxTimeSegs(ppTime(PP_CONFIGS[1], 'none')))).toEqual(['compute@8+280']);
    expect(str(ppxTimeSegs(ppTime(PP_CONFIGS[3], 'full')))).toEqual(['compute@8+172.31', 'recomp@180.31+57.43', 'bubble@237.74+50.26']);
    let narrowest = Infinity;
    let thin = '';
    let drift = 0;
    for (const [ci, z, ri] of ALL) {
      const c = PP_CONFIGS[ci];
      const r = PP_RECOMPS[ri];
      const mem = ppMemory(c, z, r);
      const ms = ppxMemSegs(mem);
      const ts = ppxTimeSegs(ppTime(c, r));
      for (const segs of [ms, ts])
        segs.forEach((g, i) => {
          // 一段接一段，从 X0 起，每段都有宽度
          expect(g.x).toBe(i === 0 ? PPX.X0 : Number((segs[i - 1].x + segs[i - 1].w).toFixed(2)));
          expect(g.w).toBeGreaterThan(0);
          if (g.w < narrowest) [narrowest, thin] = [g.w, `${ci} ${z} ${ri} ${g.key}`];
        });
      // 显存条：看得见的段是开头的几项，右端是合计（超出 160 GB 时是轴的右端）
      expect(ms.map((g) => g.key)).toEqual(PP_MEM_KEYS.slice(0, ms.length));
      const end = ms[ms.length - 1].x + ms[ms.length - 1].w;
      drift = Math.max(drift, Math.abs(end - ppxMemX(mem.total)));
      // 时间条：是 0 的段不画，画到 100% 处
      expect(ts.map((g) => g.key)).toEqual(PP_TIME_KEYS.filter((k) => ppTime(c, r)[k] > 0));
      expect(Number((ts[ts.length - 1].x + ts[ts.length - 1].w).toFixed(2))).toBe(288);
    }
    // 实测最多差 5.7 × 10⁻¹⁴；1e-9 远小于坐标的最小单位 0.01
    expect(drift).toBeLessThan(1e-9);
    // 最窄的一段是 8 × 1 × 8、ZeRO-2、不重算时 2.19 GB 的梯度（接在 17.5 GB 的参数后面），3.82 宽；窄的段和画不下的段靠小格接指针
    expect([narrowest, thin]).toEqual([3.82, '1 2 0 grad']);
  });

  it('each key is one group with its segment, chip, hit and slot, memory then time; no two hits overlap, each segment lies in its own hit, every key has an 8-wide target, all on the board; the data- and readouts at every setting', { timeout: 30_000 }, () => {
    for (const [ci, z, ri] of ALL) {
      const c = PP_CONFIGS[ci];
      const r = PP_RECOMPS[ri];
      const mem = ppMemory(c, z, r);
      const tm = ppTime(c, r);
      const ms = ppxMemSegs(mem);
      const ts = ppxTimeSegs(tm);
      const mslots = ppxSlots(PP_MEM_KEYS);
      const tslots = ppxSlots(ts.map((g) => g.key));
      const rect = (cls: string, g: { x: number; w: number }, y: number) => `<rect class="${cls}" x="${g.x}" y="${y}" width="${g.w}" height="16"></rect>`;
      const chip = (k: string, g: { x: number }, y: number) => `<rect class="ppx__chip ppx__seg--${k}" x="${ppxChipX(g)}" y="${y + 3}" width="6" height="10"></rect>`;
      const group = (k: string, segs: readonly { key: string; x: number; w: number }[], slots: readonly { key: string; x: number; w: number }[], y: number) => {
        const on = (gs: readonly { key: string; x: number; w: number }[]) => gs.filter((g) => g.key === k);
        return `<g class="ppx__set ppx__set--${k}" data-hl="${k}">${on(segs).map((g) => rect(`ppx__seg ppx__seg--${k}`, g, y)).join('')}${on(slots).map((g) => chip(k, g, y)).join('')}${on(segs).map((g) => rect('ppx__hit', g, y)).join('')}${on(slots).map((g) => rect('ppx__slot', g, y)).join('')}</g>`;
      };
      const groups = [...PP_MEM_KEYS.map((k) => group(k, ms, mslots, 22)), ...PP_TIME_KEYS.map((k) => group(k, ts, tslots, 80))].join('');
      const html = render(ci, z, ri);
      const rd = ppReadouts(ci, z, ri);
      const tag = `${ci} ${z} ${ri}`;
      expect(html, tag).toContain(`只扣 bubble 和重算）</text>${groups}<line class="ppx__cap" x1="148" y1="19" x2="148" y2="41"></line><text class="ppx__total" x="328" y="34">${rd.total}</text><line class="ppx__axis"`);
      // 从画出来的矩形核对：接指针的矩形两两不重叠（只在边上相接），每一段都在它自己那一项的一块里，有值的每一项都有一块不窄于 8 的，都在画板里；色块在它自己的小格里
      const drawn = [...html.matchAll(/<g class="ppx__set ppx__set--(\w+)" data-hl="\w+">(.*?)<\/g>/g)].flatMap(([, k, inner]) =>
        [...inner.matchAll(/<rect class="([^"]+)" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)">/g)].map((m) => ({ k, cls: m[1], x: +m[2], y: +m[3], w: +m[4], h: +m[5] })),
      );
      const hits = drawn.filter((q) => q.cls === 'ppx__hit' || q.cls === 'ppx__slot');
      expect(hits.length, tag).toBe(ms.length + 4 + 2 * ts.length);
      for (const [i, p] of hits.entries())
        for (const q of hits.slice(i + 1)) expect(p.x + p.w <= q.x + 1e-9 || q.x + q.w <= p.x + 1e-9 || p.y + p.h <= q.y || q.y + q.h <= p.y, `${tag} ${p.k} ${q.k}`).toBe(true);
      for (const g of drawn.filter((q) => q.cls.startsWith('ppx__seg ')))
        expect(hits.some((q) => q.k === g.k && q.cls === 'ppx__hit' && q.x === g.x && q.w === g.w && q.y === g.y && q.h === g.h), `${tag} ${g.k}`).toBe(true);
      for (const k of [...PP_MEM_KEYS, ...PP_TIME_KEYS.filter((k) => tm[k] > 0)]) expect(hits.some((q) => q.k === k && q.cls === 'ppx__slot' && q.w >= PPX.MINW), `${tag} ${k}`).toBe(true);
      for (const q of hits) expect(q.x >= 0 && q.x + q.w <= PPX.W && q.y >= 0 && q.y + q.h <= PPX.H, `${tag} ${q.k}`).toBe(true);
      for (const ch of drawn.filter((q) => q.cls.startsWith('ppx__chip ')))
        expect(hits.some((q) => q.k === ch.k && q.cls === 'ppx__slot' && q.x < ch.x && ch.x + ch.w < q.x + q.w && q.y < ch.y && ch.y + ch.h < q.y + q.h), `${tag} ${ch.k}`).toBe(true);
      // 外框的 data-、读屏说明和全部读数，每种设定都按 ppReadouts 核对
      expect(html, tag).toContain(`<div class="ppx" data-t="${c.t}" data-p="${c.p}" data-ndp="${c.n}" data-m="${256 / c.n}" data-zero="${z}" data-recomp="${r}" data-fit="${mem.total <= 80e9 ? 1 : 0}">`);
      expect(html, tag).toContain(
        `aria-label="并行配置 t × p × N_DP = ${rd.cfg}（m = ${rd.m}）、${rd.zero}、${rd.re}：每张卡显存 ${rd.total}，80\u00a0GB 的卡${rd.fit}；bubble ${rd.bubble}，重算 ${rd.recomp}，MFU 上限 ${rd.compute}（示意）；每张卡每步发张量并行 ${rd.tp}、数据并行 ${rd.dp}，流水线相邻两级之间每个方向 ${rd.pp}"`,
      );
      const KEYS = ['param', 'grad', 'optim', 'act', 'total', 'fit', 'm', 'bubble', 'recomp', 'compute', 'tp', 'dp', 'pp'] as const;
      expect(KEYS.map((k) => v(html, k)), tag).toEqual(KEYS.map((k) => rd[k]));
      // 图里的字：两个标题、合计、十个刻度、七个名字，每种设定都一样多，没有别的
      expect(count(html, /<text /g), tag).toBe(2 + 1 + 5 + 5 + 7);
      expect(count(html, /class="ppx__seg ppx__seg--/g), tag).toBe(ms.length + ts.length);
      expect(count(html, /class="ppx__chip ppx__seg--/g), tag).toBe(4 + ts.length);
      expect(html, tag).not.toContain('<!--');
    }
    // 默认（8 × 1 × 8、ZeRO-1、选择性重算）
    const h0 = render(1, 1, 1);
    expect(h0).toContain('<rect class="ppx__seg ppx__seg--act" x="92.22" y="22" width="19.96" height="16"></rect><rect class="ppx__chip ppx__seg--act" x="317" y="25" width="6" height="10"></rect><rect class="ppx__hit" x="92.22" y="22" width="19.96" height="16"></rect><rect class="ppx__slot" x="316" y="22" width="8" height="16"></rect>');
    expect(h0).toContain('<g class="ppx__set ppx__set--bubble" data-hl="bubble"></g>');
    expect(h0).toContain('<text class="ppx__total" x="328" y="34">59.5\u00a0GB</text>');
  });

  it('the titles, the 80 GB line, the axes, the ticks and the legend in two rows, the same at every setting', () => {
    const legend =
      '<g class="ppx__key"><g class="ppx__pair ppx__pair--param"><rect class="ppx__swatch ppx__seg ppx__seg--param" x="4" y="120" width="10" height="8"></rect><text class="ppx__name" x="18" y="128">参数</text></g><g class="ppx__pair ppx__pair--grad"><rect class="ppx__swatch ppx__seg ppx__seg--grad" x="48" y="120" width="10" height="8"></rect><text class="ppx__name" x="62" y="128">梯度</text></g><g class="ppx__pair ppx__pair--optim"><rect class="ppx__swatch ppx__seg ppx__seg--optim" x="92" y="120" width="10" height="8"></rect><text class="ppx__name" x="106" y="128">优化器状态</text></g><g class="ppx__pair ppx__pair--act"><rect class="ppx__swatch ppx__seg ppx__seg--act" x="170" y="120" width="10" height="8"></rect><text class="ppx__name" x="184" y="128">激活</text></g><g class="ppx__pair ppx__pair--compute"><rect class="ppx__swatch ppx__seg ppx__seg--compute" x="4" y="136" width="10" height="8"></rect><text class="ppx__name" x="18" y="144">计算（MFU 上限）</text></g><g class="ppx__pair ppx__pair--recomp"><rect class="ppx__swatch ppx__seg ppx__seg--recomp" x="114" y="136" width="10" height="8"></rect><text class="ppx__name" x="128" y="144">重算多做的前向</text></g><g class="ppx__pair ppx__pair--bubble"><rect class="ppx__swatch ppx__seg ppx__seg--bubble" x="212" y="136" width="10" height="8"></rect><text class="ppx__name" x="226" y="144">bubble</text></g></g>';
    for (const [ci, z, ri] of ALL) {
      const h = render(ci, z, ri);
      const tag = `${ci} ${z} ${ri}`;
      expect(h, tag).toContain('<text class="ppx__title" x="4" y="14">每张卡的显存（虚线是 80\u00a0GB）</text><text class="ppx__title" x="4" y="72">一步的时间（示意：只扣 bubble 和重算）</text><g class="ppx__set ppx__set--param"');
      expect(h, tag).toContain('<line class="ppx__axis" x1="8" y1="42" x2="288" y2="42"></line>');
      expect([...h.matchAll(/<line class="ppx__axis" x1="([^"]+)" y1="42" x2="[^"]+" y2="45"><\/line><text class="ppx__tick" x="[^"]+" y="53" text-anchor="middle">([^<]*)</g)].map((m) => `${m[2]}@${m[1]}`), tag).toEqual(['0@8', '40\u00a0GB@78', '80\u00a0GB@148', '120\u00a0GB@218', '160\u00a0GB@288']);
      expect(h, tag).toContain('<line class="ppx__axis" x1="8" y1="100" x2="288" y2="100"></line>');
      expect([...h.matchAll(/<line class="ppx__axis" x1="([^"]+)" y1="100" x2="[^"]+" y2="103"><\/line><text class="ppx__tick" x="[^"]+" y="111" text-anchor="middle">([^<]*)</g)].map((m) => `${m[2]}@${m[1]}`), tag).toEqual(['0@8', '25%@78', '50%@148', '75%@218', '100%@288']);
      expect(h, tag).toContain(legend);
      for (const k of [...PP_MEM_KEYS, ...PP_TIME_KEYS]) expect(count(h, new RegExp(`data-hl="${k}"`, 'g')), `${tag} ${k}`).toBe(2);
      for (const k of ['tp', 'dp', 'pp']) expect(count(h, new RegExp(`data-hl="${k}"`, 'g')), `${tag} ${k}`).toBe(1);
      expect(count(h, /data-hl=/g), tag).toBe(17);
    }
  });

  it('the readout rows carry their keys and the numbers', () => {
    const h0 = render(1, 1, 1);
    expect([...h0.matchAll(/<p class="ppx__row-read"(?: data-hl="(\w+)")?>/g)].map((m) => m[1] ?? '-')).toEqual(['param', 'grad', 'optim', 'act', '-', 'bubble', 'recomp', 'compute', 'tp', 'dp', 'pp']);
    // 十一行读数按顺序，每一行的字和数
    const read = /<div class="ppx__read">(.*?)<\/div>/.exec(h0)![1];
    expect(read.match(/<p class="ppx__row-read"[^>]*>.*?<\/p>/g)).toEqual([
      '<p class="ppx__row-read" data-hl="param">参数（BF16，每个 2\u00a0字节）：<b data-v="param">17.5\u00a0GB</b></p>',
      '<p class="ppx__row-read" data-hl="grad">梯度（BF16，每个 2\u00a0字节）：<b data-v="grad">17.5\u00a0GB</b></p>',
      '<p class="ppx__row-read" data-hl="optim">优化器状态（FP32 的主参数和 Adam 的两个矩，每个参数 12\u00a0字节）：<b data-v="optim">13.1\u00a0GB</b></p>',
      '<p class="ppx__row-read" data-hl="act">激活（1F1B 的第一级存 min(m, p) 个 micro-batch，每个 L/p 层）：<b data-v="act">11.4\u00a0GB</b></p>',
      '<p class="ppx__row-read">每张卡合计 <b data-v="total">59.5\u00a0GB</b>，80\u00a0GB 的卡<b data-v="fit">放得下</b></p>',
      '<p class="ppx__row-read" data-hl="bubble">bubble（1F1B 的 (p − 1)/(m + p − 1)，m = 256/N_DP = <b data-v="m">32</b>）：<b data-v="bubble">0</b></p>',
      '<p class="ppx__row-read" data-hl="recomp">重算多做的前向（占一步）：<b data-v="recomp">2.50%</b></p>',
      '<p class="ppx__row-read" data-hl="compute">MFU 上限（示意，只扣 bubble 和重算）：<b data-v="compute">97.5%</b></p>',
      '<p class="ppx__row-read" data-hl="tp">张量并行：每张卡每步发 <b data-v="tp">1.20\u00a0TB</b></p>',
      '<p class="ppx__row-read" data-hl="dp">数据并行：每张卡每步发 <b data-v="dp">30.6\u00a0GB</b></p>',
      '<p class="ppx__row-read" data-hl="pp">流水线：相邻两级之间每个方向每步传 <b data-v="pp">0</b></p>',
    ]);
    expect(h0).toContain('<div class="ppx" data-t="8" data-p="1" data-ndp="8" data-m="32" data-zero="1" data-recomp="sel" data-fit="1">');
    expect(h0).toContain('aria-label="并行配置 t × p × N_DP = 8 × 1 × 8（m = 32）、ZeRO-1、选择性重算：每张卡显存 59.5\u00a0GB，80\u00a0GB 的卡放得下；bubble 0，重算 2.50%，MFU 上限 97.5%（示意）；每张卡每步发张量并行 1.20\u00a0TB、数据并行 30.6\u00a0GB，流水线相邻两级之间每个方向 0"');
    // 对比题的三种配置（ZeRO-1、选择性重算）
    const pick = (ci: number) => ['total', 'fit', 'bubble', 'compute', 'tp', 'dp', 'pp'].map((k) => v(render(ci, 1, 1), k));
    expect(pick(1)).toEqual(['59.5\u00a0GB', '放得下', '0', '97.5%', '1.20\u00a0TB', '30.6\u00a0GB', '0']);
    expect(pick(2)).toEqual(['70.9\u00a0GB', '放得下', '3.03%', '94.5%', '515\u00a0GB', '30.6\u00a0GB', '537\u00a0MB']);
    expect(pick(3)).toEqual(['139\u00a0GB', '放不下', '17.9%', '80.0%', '0', '30.6\u00a0GB', '2.15\u00a0GB']);
    const big = render(0, 0, 0);
    expect(big).toContain('<div class="ppx" data-t="1" data-p="1" data-ndp="64" data-m="4" data-zero="0" data-recomp="none" data-fit="0">');
    expect(big).toContain('<text class="ppx__total" x="328" y="34">1.64\u00a0TB</text>');
  });

  it('the explorer starts at 8 × 1 × 8, ZeRO-1, selective recompute, with the three slider labels and the note', () => {
    const html = renderToStaticMarkup(<ParallelPlanExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="64 张卡上的并行配置：拖动 (t, p, N_DP)、ZeRO 和重算，看每张卡的显存、一步的时间和通信怎样变">');
    expect(html).toContain('<p class="ppx__note">示意：一个 70B 模型（Ψ 取 7 × 10¹⁰ 个参数，约和 Llama 2 70B 一样多；激活按 GPT 式的层算，隐藏维度 8,192、64 个头、80 层，不是 Llama 2 70B 的 GQA 和 SwiGLU，这样的层只有 12Lh² ≈ 6.44 × 10¹⁰ 个参数，Ψ 往上取到名字里的 70B），序列长度 4,096，micro-batch b = 1，64 张 80 GB 的卡，全局 batch 256 条序列，所以每个流水线一步 m = 256/N_DP 个 micro-batch。显存按 1 GB = 10⁹ 字节：参数、梯度 BF16 各 2 字节，优化器状态每个参数 12 字节（混合精度 Adam），每张卡存 1/(tp) 的参数，ZeRO 再在 N_DP 张卡之间切（ZeRO-1 切优化器状态，ZeRO-2 再切梯度，ZeRO-3 再切参数）；激活按 2205.05198 v1 §4 的账，t 大于 1 时都开序列并行，选择性重算不存分数和 softmax 那一段，整层重算每层只存输入 2sbh；1F1B 的第一级存 min(m, p) 个 micro-batch、每个 L/p 层，这五种配置都是 80 层的量。嵌入和输出层的激活、通信缓冲、FSDP 临时拼出的整层参数、反向时重算出来的那一层的激活和显存碎片都不画；显存超出 160 GB 的部分不画，合计写在右边。时间只扣两样：bubble 和重算多做的 FLOPs（选择性重算按 2205.05198 v1 附录 A 的正文，每层每个 micro-batch 多 4bs²h 次运算，是 40/39，附录 A 的式 8 比式 7 是 14/13，和正文对不上；整层重算是 4/3），没算通信和掉队，所以计算那一段只是 MFU 的上限。通信按 BF16，含 ring 的 (t − 1)/t 和 (N_DP − 1)/N_DP：张量并行每层每个 micro-batch 4 次 all-reduce 的量（整层重算 6 次，序列并行反向多出的 all-gather 不算）；数据并行累积 m 个 micro-batch，每张卡发 DDP 和 ZeRO-1 的 2Ψ/(tp)、ZeRO-2 的 (m + 1)Ψ/(tp)、ZeRO-3 的 3mΨ/(tp) 个元素再乘 (N_DP − 1)/N_DP；流水线是相邻两级之间一个方向的量。图里的数都按这些设定精确算出。每根条右边的小色块按条里从左往右的顺序各对应一段，窄的段、画不下的段也可以指着它的色块。</p>');
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['配置 t × p × N_DP', 'ZeRO', '重算']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['8 × 1 × 8', 'ZeRO-1', '选择性重算']);
    expect(html).toContain('<div class="ppx" data-t="8" data-p="1" data-ndp="8" data-m="32" data-zero="1" data-recomp="sel" data-fit="1">');
    expect(html).not.toContain('<!--');
  });

  it('PP_PARAMS: the three sliders, with every step’s format', () => {
    expect(PP_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(PP_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['c', '配置 t × p × N_DP', 0, 4, 1],
      ['z', 'ZeRO', 0, 3, 1],
      ['r', '重算', 0, 2, 1],
    ]);
    expect([0, 1, 2, 3, 4].map(PP_PARAMS[0].format)).toEqual(['1 × 1 × 64', '8 × 1 × 8', '4 × 2 × 8', '1 × 8 × 8', '8 × 8 × 1']);
    expect([0, 1, 2, 3].map(PP_PARAMS[1].format)).toEqual(['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3']);
    expect([0, 1, 2].map(PP_PARAMS[2].format)).toEqual(['不重算', '选择性重算', '整层重算']);
  });

  it('the colours: no fill is --warn or --link-hl, and in each bar every two fills differ by at least 20 ΔE76 in both themes, as does the lit stroke from every fill', () => {
    const css = readFileSync('src/styles/viz.css', 'utf8');
    const tokens = readFileSync('src/styles/tokens.css', 'utf8');
    const fill = (k: string) => {
      const m = new RegExp(`\\.ppx__seg--${k} \\{ fill: var\\((--[\\w-]+)\\);(?: fill-opacity: ([\\d.]+);)? \\}`).exec(css);
      if (!m) throw new Error(`no fill for ${k}`);
      return [m[1], m[2] === undefined ? 1 : Number(m[2])] as const;
    };
    expect([...PP_MEM_KEYS, ...PP_TIME_KEYS].map((k) => fill(k).join(' '))).toEqual(['--accent 1', '--ok 1', '--viz-latent 0.55', '--viz-muted 1', '--accent 1', '--viz-latent 0.55', '--viz-muted 0.4']);
    expect(css).not.toMatch(/\.ppx__seg--\w+ \{ fill: var\(--(warn|link-hl)\)/);
    // sRGB（D65）→ CIE Lab，ΔE76 是 Lab 里的欧氏距离
    const lab = ([r, g, b]: readonly number[]) => {
      const lin = (c: number) => ((c /= 255) <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
      const [R, G, B] = [lin(r), lin(g), lin(b)];
      const xyz = [(0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047, 0.2126 * R + 0.7152 * G + 0.0722 * B, (0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.08883];
      const f = (t: number) => (t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116);
      const [fx, fy, fz] = xyz.map(f);
      return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
    };
    const dE = (a: readonly number[], b: readonly number[]) => Math.hypot(...lab(a).map((x, i) => x - lab(b)[i]));
    const near: number[] = [];
    for (const sel of [':root', "html[data-theme='dark']"]) {
      const tk = readTokens(tokens, sel);
      const surf = tk['--surface'];
      const shown = (k: string) => {
        const [name, op] = fill(k);
        const [r, g, b] = over(tk[name], '#000000').map((x) => x);
        return over(`rgba(${r}, ${g}, ${b}, ${op})`, surf);
      };
      const lit = over(tk['--link-hl'], surf);
      for (const keys of [PP_MEM_KEYS, PP_TIME_KEYS] as readonly (readonly string[])[]) {
        for (const [i, a] of keys.entries()) {
          near.push(dE(shown(a), lit));
          for (const b of keys.slice(i + 1)) near.push(dE(shown(a), shown(b)));
        }
      }
    }
    // 实测最近的一对是深色主题下主色和 0.55 的紫（32.4）
    expect(Math.min(...near)).toBeGreaterThan(20);
    expect(Math.min(...near).toFixed(1)).toBe('32.4');
  });
});
