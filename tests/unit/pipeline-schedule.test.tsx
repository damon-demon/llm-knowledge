import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import PipelineExplorer, { PipelinePlot, PS_PARAMS } from '../../src/components/viz/PipelineExplorer';
import {
  PS_INIT,
  PS_KEY,
  PS_KINDS,
  PS_MS,
  PS_NAMES,
  PS_PS,
  PS_V,
  PSX,
  psBusy,
  psDur,
  psFrac,
  psNum,
  psOrder,
  psPct,
  psPeak,
  psReadouts,
  psSimulate,
  psSpan,
  psxBlocks,
  psxIdle,
  psxLabels,
  psxLane,
  psxScale,
  psxTicks,
  psxX,
  type PsAct,
  type PsBlock,
  type PsKind,
  type PsRun,
} from '../../src/lib/pipeline-schedule';

const render = (ki: number, pi: number, mi: number) => renderToStaticMarkup(<PipelinePlot ki={ki} pi={pi} mi={mi} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
/** 一级的顺序写成「F0 F1 B0 …」，交错时带上 chunk：「F0.1」是 micro-batch 0 的第二个 chunk */
const seq = (kind: PsKind, lane: readonly PsAct[]) => lane.map((a) => `${a.op}${a.mb}${kind === 'inter' ? `.${a.chunk}` : ''}`).join(' ');
const of = (lane: readonly PsRun[], op: string, mb: number, chunk = 0) => lane.find((a) => a.op === op && a.mb === mb && a.chunk === chunk) as PsRun;
/** 有效的设定：交错要 m 是 p 的倍数，ZB-H1 要 m ≥ p */
const valid = (kind: PsKind, p: number, m: number) => (kind === 'inter' ? m % p === 0 : kind === 'zbh1' ? m >= p : true);
/** 每种调度每级空闲的闭式：GPipe、1F1B 3(p − 1)（2104.04473 v5 §2.2.1 的 (p − 1)(t_f + t_b)），交错 3(p − 1)/v（§2.2.2），ZB-H1 (p − 1)(T_F + T_B − T_W) = p − 1（2401.10241 v1 表 2） */
const IDLE: Record<PsKind, (p: number) => number> = { gpipe: (p) => 3 * (p - 1), '1f1b': (p) => 3 * (p - 1), inter: (p) => (3 * (p - 1)) / PS_V, zbh1: (p) => p - 1 };
// 每个设定一行：调度 p m 后面是 nf/df/fwd/nb/db/bwd/nw/dw/wgrad/span/idle/share/rel/peak（peak 里的「、」写成「,」）
const TABLE = `gpipe 2 8 8/1/8/8/2/16/0/0/0/27/3/11.1%/1/8/8,8
gpipe 2 16 16/1/16/16/2/32/0/0/0/51/3/5.88%/1/16/16,16
gpipe 2 32 32/1/32/32/2/64/0/0/0/99/3/3.03%/1/32/32,32
gpipe 4 8 8/1/8/8/2/16/0/0/0/33/9/27.3%/3/8/8,8,8,8
gpipe 4 16 16/1/16/16/2/32/0/0/0/57/9/15.8%/3/16/16,16,16,16
gpipe 4 32 32/1/32/32/2/64/0/0/0/105/9/8.57%/3/32/32,32,32,32
gpipe 8 8 8/1/8/8/2/16/0/0/0/45/21/46.7%/7/8/8,8,8,8,8,8,8,8
gpipe 8 16 16/1/16/16/2/32/0/0/0/69/21/30.4%/7/16/16,16,16,16,16,16,16,16
gpipe 8 32 32/1/32/32/2/64/0/0/0/117/21/17.9%/7/32/32,32,32,32,32,32,32,32
1f1b 2 8 8/1/8/8/2/16/0/0/0/27/3/11.1%/1/8/2,1
1f1b 2 16 16/1/16/16/2/32/0/0/0/51/3/5.88%/1/16/2,1
1f1b 2 32 32/1/32/32/2/64/0/0/0/99/3/3.03%/1/32/2,1
1f1b 4 8 8/1/8/8/2/16/0/0/0/33/9/27.3%/3/8/4,3,2,1
1f1b 4 16 16/1/16/16/2/32/0/0/0/57/9/15.8%/3/16/4,3,2,1
1f1b 4 32 32/1/32/32/2/64/0/0/0/105/9/8.57%/3/32/4,3,2,1
1f1b 8 8 8/1/8/8/2/16/0/0/0/45/21/46.7%/7/8/8,7,6,5,4,3,2,1
1f1b 8 16 16/1/16/16/2/32/0/0/0/69/21/30.4%/7/16/8,7,6,5,4,3,2,1
1f1b 8 32 32/1/32/32/2/64/0/0/0/117/21/17.9%/7/32/8,7,6,5,4,3,2,1
inter 2 8 16/1/2/8/16/1/16/0/0/0/25.5/1.5/5.88%/1/16/2.5,1.5
inter 2 16 32/1/2/16/32/1/32/0/0/0/49.5/1.5/3.03%/1/32/2.5,1.5
inter 2 32 64/1/2/32/64/1/64/0/0/0/97.5/1.5/1.54%/1/64/2.5,1.5
inter 4 8 16/1/2/8/16/1/16/0/0/0/28.5/4.5/15.8%/3/16/5.5,4.5,3.5,2.5
inter 4 16 32/1/2/16/32/1/32/0/0/0/52.5/4.5/8.57%/3/32/5.5,4.5,3.5,2.5
inter 4 32 64/1/2/32/64/1/64/0/0/0/100.5/4.5/4.48%/3/64/5.5,4.5,3.5,2.5
inter 8 8 16/1/2/8/16/1/16/0/0/0/34.5/10.5/30.4%/7/16/8,8,8,8,7.5,6.5,5.5,4.5
inter 8 16 32/1/2/16/32/1/32/0/0/0/58.5/10.5/17.9%/7/32/11.5,10.5,9.5,8.5,7.5,6.5,5.5,4.5
inter 8 32 64/1/2/32/64/1/64/0/0/0/106.5/10.5/9.86%/7/64/11.5,10.5,9.5,8.5,7.5,6.5,5.5,4.5
zbh1 2 8 8/1/8/8/1/8/8/1/8/25/1/4.00%/1/24/2,2
zbh1 2 16 16/1/16/16/1/16/16/1/16/49/1/2.04%/1/48/2,2
zbh1 2 32 32/1/32/32/1/32/32/1/32/97/1/1.03%/1/96/2,2
zbh1 4 8 8/1/8/8/1/8/8/1/8/27/3/11.1%/1/8/4,4,4,4
zbh1 4 16 16/1/16/16/1/16/16/1/16/51/3/5.88%/1/16/4,4,4,4
zbh1 4 32 32/1/32/32/1/32/32/1/32/99/3/3.03%/1/32/4,4,4,4
zbh1 8 8 8/1/8/8/1/8/8/1/8/31/7/22.6%/7/24/8,8,8,8,8,8,8,8
zbh1 8 16 16/1/16/16/1/16/16/1/16/55/7/12.7%/7/48/8,8,8,8,8,8,8,8
zbh1 8 32 32/1/32/32/1/32/32/1/32/103/7/6.80%/7/96/8,8,8,8,8,8,8,8`.split('\n');
const SETTINGS = PS_KINDS.flatMap((_, ki) => PS_PS.flatMap((_p, pi) => PS_MS.map((_m, mi) => [ki, pi, mi] as const)));
const line = (ki: number, pi: number, mi: number) => {
  const r = psReadouts(ki, pi, mi);
  return `${PS_KINDS[ki]} ${r.p} ${r.m} ${[r.nf, r.df, r.fwd, r.nb, r.db, r.bwd, r.nw, r.dw, r.wgrad, r.span, r.idle, r.share, r.rel, r.peak].join('/').replaceAll('、', ',')}`;
};

describe('the four schedules (GPipe, 1F1B, interleaved 1F1B with v = 2, ZB-H1)', () => {
  it('the settings and the sliders’ start: GPipe, p = 4, m = 8', () => {
    expect(PS_KINDS).toEqual(['gpipe', '1f1b', 'inter', 'zbh1']);
    expect(PS_NAMES).toEqual({ gpipe: 'GPipe', '1f1b': '1F1B', inter: '交错 1F1B（v = 2）', zbh1: 'ZB-H1' });
    expect([PS_PS, PS_MS, PS_V]).toEqual([[2, 4, 8], [8, 16, 32], 2]);
    expect(PS_INIT).toEqual({ k: 0, p: 1, m: 0 });
    expect(PS_KEY).toEqual({ F: 'fwd', B: 'bwd', W: 'wgrad' });
    // 每个设定 m 都不小于 p，也是 p 的倍数：交错和 ZB-H1 的条件都满足
    for (const p of PS_PS) for (const m of PS_MS) expect([m >= p, m % p]).toEqual([true, 0]);
  });

  it('the unit times: T_F = 1 and a full backward 2, a chunk half of that, ZB-H1’s F, B and W 1 each', () => {
    expect(['F', 'B'].map((op) => psDur('gpipe', op as 'F'))).toEqual([1, 2]);
    expect(['F', 'B'].map((op) => psDur('1f1b', op as 'F'))).toEqual([1, 2]);
    expect(['F', 'B'].map((op) => psDur('inter', op as 'F'))).toEqual([0.5, 1]);
    expect(['F', 'B', 'W'].map((op) => psDur('zbh1', op as 'F'))).toEqual([1, 1, 1]);
    for (const k of ['gpipe', '1f1b', 'inter'] as const) expect(() => psDur(k, 'W')).toThrow(`only zbh1 splits off W, got W in ${k}`);
    expect(() => psDur('zbh1', 'X' as 'F')).toThrow('an action is F, B or W, got X');
    expect(() => psDur('gpipe', 'X' as 'F')).toThrow('an action is F, B or W, got X');
    expect(() => psDur('zb' as PsKind, 'F')).toThrow('the schedule is gpipe, 1f1b, inter or zbh1, got zb');
  });

  it('the orders, written out for small pipelines', () => {
    const o = (kind: PsKind, p: number, m: number) => psOrder(kind, p, m).map((lane) => seq(kind, lane));
    expect(o('gpipe', 2, 3)).toEqual(['F0 F1 F2 B0 B1 B2', 'F0 F1 F2 B0 B1 B2']);
    // 1F1B：第 r 级先做 p − r 个前向，然后反向、前向交替
    expect(o('1f1b', 4, 8)).toEqual([
      'F0 F1 F2 F3 B0 F4 B1 F5 B2 F6 B3 F7 B4 B5 B6 B7',
      'F0 F1 F2 B0 F3 B1 F4 B2 F5 B3 F6 B4 F7 B5 B6 B7',
      'F0 F1 B0 F2 B1 F3 B2 F4 B3 F5 B4 F6 B5 F7 B6 B7',
      'F0 B0 F1 B1 F2 B2 F3 B3 F4 B4 F5 B5 F6 B6 F7 B7',
    ]);
    // m 比 p 小时只做 m 个前向（`torch` 2.12.0 和 2.15.0 的 Schedule1F1B 这时会报错，本页的规则照样排）
    expect(o('1f1b', 4, 2)).toEqual(['F0 F1 B0 B1', 'F0 F1 B0 B1', 'F0 F1 B0 B1', 'F0 B0 F1 B1']);
    // ZB-H1：第 r 级攒着的 W 多于 r 个时做最早的那个
    expect(o('zbh1', 4, 8)).toEqual([
      'F0 F1 F2 F3 B0 W0 F4 B1 W1 F5 B2 W2 F6 B3 W3 F7 B4 W4 B5 W5 B6 W6 B7 W7',
      'F0 F1 F2 B0 F3 B1 W0 F4 B2 W1 F5 B3 W2 F6 B4 W3 F7 B5 W4 B6 W5 B7 W6 W7',
      'F0 F1 B0 F2 B1 F3 B2 W0 F4 B3 W1 F5 B4 W2 F6 B5 W3 F7 B6 W4 B7 W5 W6 W7',
      'F0 B0 F1 B1 F2 B2 F3 B3 W0 F4 B4 W1 F5 B5 W2 F6 B6 W3 F7 B7 W4 W5 W6 W7',
    ]);
    // 交错（v = 2）：先做 2(p − r − 1) + (v − 1)p 个前向，前向每 p 个 micro-batch 换一个 chunk，反向的 chunk 倒过来
    expect(o('inter', 2, 4)).toEqual([
      'F0.0 F1.0 F0.1 F1.1 F2.0 B0.1 F3.0 B1.1 F2.1 B0.0 F3.1 B1.0 B2.1 B3.1 B2.0 B3.0',
      'F0.0 F1.0 F0.1 B0.1 F1.1 B1.1 F2.0 B0.0 F3.0 B1.0 F2.1 B2.1 F3.1 B3.1 B2.0 B3.0',
    ]);
  });

  // 单独跑不到 1.5 秒；整套 Vitest 和别的任务一起跑时会慢好几倍，给 30 秒
  it('every order holds each action once; 1F1B, ZB-H1 and the interleaved one warm up as their rules say', { timeout: 30_000 }, () => {
    for (let p = 1; p <= 8; p++)
      for (let m = 1; m <= 40; m++)
        for (const kind of PS_KINDS) {
          if (!valid(kind, p, m)) continue;
          const order = psOrder(kind, p, m);
          expect(order.length).toBe(p);
          const vv = kind === 'inter' ? PS_V : 1;
          const ops = kind === 'zbh1' ? ['F', 'B', 'W'] : ['F', 'B'];
          const want = ops.flatMap((op) => Array.from({ length: m * vv }, (_, i) => `${op}${i % m}.${Math.floor(i / m)}`)).sort();
          order.forEach((lane, r) => {
            const tag = `${kind} ${p} ${m} ${r}`;
            expect(lane.map((a) => `${a.op}${a.mb}.${a.chunk}`).sort(), tag).toEqual(want);
            const firstB = lane.findIndex((a) => a.op === 'B');
            const warm = lane.slice(0, firstB).filter((a) => a.op === 'F').length;
            if (kind === 'gpipe') expect(warm, tag).toBe(m);
            if (kind === '1f1b' || kind === 'zbh1') expect(warm, tag).toBe(Math.min(m, p - r));
            // 交错：热身的 2(p − r − 1) + (v − 1)p 个，再加稳态的第一个前向
            if (kind === 'inter') expect(warm, tag).toBe(Math.min(vv * m, 2 * (p - r - 1) + (vv - 1) * p + 1));
            // 同一个 micro-batch、同一个 chunk 先 F 后 B，ZB-H1 的 W 在它的 B 后面
            for (const a of lane.filter((x) => x.op === 'B')) {
              const at = (op: string) => lane.findIndex((x) => x.op === op && x.mb === a.mb && x.chunk === a.chunk);
              expect(at('F') < at('B'), tag).toBe(true);
              if (kind === 'zbh1') expect(at('B') < at('W'), tag).toBe(true);
            }
            if (kind === 'zbh1') {
              // 去掉 W 就是 1F1B 的顺序；任何时候攒着的 W 不多于 r 个（做完 B 的那一刻可以多一个，马上做掉）
              expect(seq(kind, lane.filter((a) => a.op !== 'W')), tag).toBe(seq(kind, psOrder('1f1b', p, m)[r]));
              let pend = 0;
              for (const a of lane) {
                if (a.op === 'B') pend += 1;
                if (a.op === 'W') pend -= 1;
                if (a.op === 'F') expect(pend, tag).toBeLessThanOrEqual(r);
              }
            }
          });
        }
  });

  it('the guards of the orders', () => {
    for (const bad of [0, -1, 1.5, NaN, Infinity]) {
      expect(() => psOrder('gpipe', bad, 8)).toThrow(`the number of stages p must be a positive integer, got ${bad}`);
      expect(() => psOrder('gpipe', 4, bad)).toThrow(`the number of micro-batches m must be a positive integer, got ${bad}`);
    }
    expect(() => psOrder('GPipe' as PsKind, 4, 8)).toThrow('the schedule is gpipe, 1f1b, inter or zbh1, got GPipe');
    for (const [p, m] of [
      [4, 6],
      [4, 2],
      [8, 12],
    ])
      expect(() => psOrder('inter', p, m)).toThrow(`the interleaved schedule needs m to be a multiple of p, got m = ${m}, p = ${p}`);
    expect(psOrder('inter', 4, 4).length).toBe(4);
    for (const [p, m] of [
      [4, 3],
      [8, 7],
    ])
      expect(() => psOrder('zbh1', p, m)).toThrow(`zbh1 here needs m >= p, got m = ${m}, p = ${p}`);
    expect(psOrder('zbh1', 4, 4).length).toBe(4);
  });
});

describe('the simulation', () => {
  it('each action starts as soon as its stage is free and its inputs are ready, and never earlier', () => {
    for (const p of [1, 2, 3, 4, 8])
      for (const m of [1, 2, 3, 4, 5, 8, 16])
        for (const kind of PS_KINDS) {
          if (!valid(kind, p, m)) continue;
          const runs = psSimulate(kind, p, m);
          const vv = kind === 'inter' ? PS_V : 1;
          const order = psOrder(kind, p, m);
          runs.forEach((lane, r) => {
            const tag = `${kind} ${p} ${m} ${r}`;
            // 照 psOrder 的顺序做完，每个动作的时长是 psDur
            expect(seq(kind, lane), tag).toBe(seq(kind, order[r]));
            lane.forEach((a, i) => {
              expect(a.end - a.start, tag).toBe(psDur(kind, a.op));
              const deps: number[] = [i === 0 ? 0 : lane[i - 1].end];
              const k = a.chunk * p + r;
              // 第 k 段在第 k mod p 级上，是第 ⌊k/p⌋ 个 chunk
              const at = (op: string, kk: number) => of(runs[kk % p], op, a.mb, Math.floor(kk / p)).end;
              if (a.op === 'F' && k > 0) deps.push(at('F', k - 1));
              if (a.op === 'B') {
                deps.push(at('F', k));
                if (k < p * vv - 1) deps.push(at('B', k + 1));
              }
              if (a.op === 'W') deps.push(at('B', k));
              expect(a.start, tag).toBe(Math.max(...deps));
            });
          });
        }
  });

  it('the idle time of every stage matches the closed forms, and so do the peaks', () => {
    for (let p = 1; p <= 8; p++)
      for (let m = 1; m <= 40; m++)
        for (const kind of PS_KINDS) {
          if (!valid(kind, p, m)) continue;
          const tag = `${kind} ${p} ${m}`;
          const runs = psSimulate(kind, p, m);
          const span = psSpan(runs);
          // 每一级都做 m 个前向和 m 个反向，共 3m，空闲一样多
          for (const lane of runs) expect(span - psBusy(lane), tag).toBe(IDLE[kind](p));
          expect(span, tag).toBe(3 * m + IDLE[kind](p));
          // 气泡占理想时间的比例：(p − 1)/m、(p − 1)/(vm)、(p − 1)/(3m)
          const rel = { gpipe: (p - 1) / m, '1f1b': (p - 1) / m, inter: (p - 1) / (PS_V * m), zbh1: (p - 1) / (3 * m) }[kind];
          expect(IDLE[kind](p) / (3 * m), tag).toBeCloseTo(rel, 14);
          const peak = psPeak(kind, runs);
          const want = runs.map((_, r) =>
            kind === 'gpipe' ? m : kind === '1f1b' ? Math.min(m, p - r) : kind === 'zbh1' ? p : Math.min(PS_V * m, 2 * (p - r - 1) + (PS_V - 1) * p + 1) / PS_V,
          );
          expect(peak, tag).toEqual(want);
          // 交错：m ≥ 2p 时第一级存 p + (p − 1)/v 级的量，就是 2205.05198 v1 §4.2.3 的 L(1 + (p − 1)/(pv)) 层（每级 L/p 层）
          if (kind === 'inter' && m >= 2 * p) expect(peak[0], tag).toBe(p + (p - 1) / PS_V);
        }
    // ZB-H1 的气泡是 1F1B 的三分之一（2401.10241 v1 §2.1），1F1B 和 GPipe 一样长
    for (const p of [2, 4, 8]) for (const m of [8, 16, 32]) expect([psSpan(psSimulate('1f1b', p, m)) - 3 * m, psSpan(psSimulate('gpipe', p, m)) - 3 * m]).toEqual([3 * (psSpan(psSimulate('zbh1', p, m)) - 3 * m), 3 * (p - 1)]);
  });

  it('the frontier’s p = 8 numbers: 46.7% at m = 8; 17.9% and 7/32 at m = 32; interleaved 9.86% and 7/64', () => {
    expect(['share', 'rel'].map((k) => psReadouts(0, 2, 0)[k as 'share'])).toEqual(['46.7%', '7/8']);
    expect(['share', 'rel'].map((k) => psReadouts(0, 2, 2)[k as 'share'])).toEqual(['17.9%', '7/32']);
    expect(['share', 'rel'].map((k) => psReadouts(2, 2, 2)[k as 'share'])).toEqual(['9.86%', '7/64']);
    // 7/32 = 21.875%，7/64 = 10.9375%
    expect([(100 * 7) / 32, (100 * 7) / 64]).toEqual([21.875, 10.9375]);
  });

  it('a wrong order deadlocks or breaks the rules, and the simulation says so', () => {
    // 最后一级先排反向：等自己的前向，永远等不到
    const bad = psOrder('1f1b', 2, 2).map((lane) => [...lane]);
    bad[1] = [bad[1][1], bad[1][0], bad[1][2], bad[1][3]];
    expect(seq('1f1b', bad[1])).toBe('B0 F0 F1 B1');
    expect(() => psSimulate('1f1b', 2, 2, bad)).toThrow('the schedule deadlocks: no stage can start its next action');
    expect(() => psSimulate('1f1b', 2, 2, [bad[0]])).toThrow('the order has one list per stage, got 1 lists for p = 2');
    expect(() => psSimulate('1f1b', 2, 2, [...bad, bad[0]])).toThrow('the order has one list per stage, got 3 lists for p = 2');
    // ZB-H1 的 W 排到它的 B 前面：W 等自己的 B，B 又排在 W 后面，卡住
    const zb = psOrder('zbh1', 2, 2).map((lane) => [...lane]);
    expect(seq('zbh1', zb[0])).toBe('F0 F1 B0 W0 B1 W1');
    zb[0] = [zb[0][0], zb[0][1], zb[0][3], zb[0][2], zb[0][4], zb[0][5]];
    expect(() => psSimulate('zbh1', 2, 2, zb)).toThrow('the schedule deadlocks: no stage can start its next action');
    // 换一个合法的顺序（GPipe 的）也能模拟，结果和 psSimulate('gpipe', …) 一样
    expect(psSimulate('1f1b', 2, 2, psOrder('gpipe', 2, 2))).toEqual(psSimulate('gpipe', 2, 2));
    expect(() => psPeak('zb' as PsKind, psSimulate('gpipe', 2, 2))).toThrow('the schedule is gpipe, 1f1b, inter or zbh1, got zb');
  });

  it('the step’s span is the latest end on any stage', () => {
    const run = (end: number): PsRun => ({ op: 'F', mb: 0, chunk: 0, start: end - 1, end });
    expect(psSpan([[run(3)], [run(5)], [run(4)]])).toBe(5);
    expect(psSpan([[run(2), run(7)], [run(5)]])).toBe(7);
    expect(psBusy([run(2), run(7), { op: 'B', mb: 0, chunk: 0, start: 7, end: 9 }])).toBe(4);
  });

  it('the formats, with their guards', () => {
    expect([0, 0.5, 1, 33, 106.5].map(psNum)).toEqual(['0', '0.5', '1', '33', '106.5']);
    for (const bad of [-0.5, 0.25, 1 / 3, NaN, Infinity]) expect(() => psNum(bad)).toThrow(`a time is a non-negative multiple of 1/2, got ${bad}`);
    expect([psFrac(9, 24), psFrac(21, 96), psFrac(0, 5), psFrac(6, 3), psFrac(1, 2), psFrac(7, 7)]).toEqual(['3/8', '7/32', '0', '2', '1/2', '1']);
    for (const bad of [-1, 0.5, NaN]) expect(() => psFrac(bad, 2)).toThrow(`the numerator is a non-negative integer, got ${bad}`);
    for (const bad of [0, -2, 1.5, NaN]) expect(() => psFrac(1, bad)).toThrow(`the denominator is a positive integer, got ${bad}`);
    // 比例收 [10⁻⁸, 1]：再小 toPrecision(3) 就写成指数（9e-9 是 9.00e-7%）
    expect([1, 0.04, 21 / 45, 7 / 39, 1e-8].map(psPct)).toEqual(['100%', '4.00%', '46.7%', '17.9%', '0.00000100%']);
    for (const bad of [0, 9e-9, 1.0001, -0.5, NaN]) expect(() => psPct(bad)).toThrow(`a ratio in [1e-8, 1], got ${bad}`);
  });

  it('the readouts at every setting, none near a rounding midpoint', () => {
    expect(SETTINGS.map(([ki, pi, mi]) => line(ki, pi, mi))).toEqual(TABLE);
    expect(psReadouts(0, 1, 0)).toEqual({ kind: 'GPipe', p: '4', m: '8', nf: '8', df: '1', fwd: '8', nb: '8', db: '2', bwd: '16', nw: '0', dw: '0', wgrad: '0', span: '33', idle: '9', share: '27.3%', rel: '3/8', peak: '8、8、8、8' });
    expect(psReadouts(2, 2, 2).kind).toBe('交错 1F1B（v = 2）');
    for (const bad of [-1, 4, 0.5, NaN]) expect(() => psReadouts(bad, 1, 0)).toThrow(`the schedule slider is an integer in [0, 3], got ${bad}`);
    for (const bad of [-1, 3, 0.5, NaN]) expect(() => psReadouts(0, bad, 0)).toThrow(`the stage slider is an integer in [0, 2], got ${bad}`);
    for (const bad of [-1, 3, 0.5, NaN]) expect(() => psReadouts(0, 1, bad)).toThrow(`the micro-batch slider is an integer in [0, 2], got ${bad}`);
    // 占一步的比例取三位有效数字：精确值是 (p − 1)/(m + p − 1)、(p − 1)/(2m + p − 1)、(p − 1)/(3m + p − 1) 这样的分数，
    // 离进位的中点最近的是 7/39 = 17.948…%，差末位的 0.0128；空闲和理想时间的比写成分数，不取整
    let worst = 1;
    let at = '';
    for (const [ki, pi, mi] of SETTINGS) {
      const kind = PS_KINDS[ki];
      const m = PS_MS[mi];
      const span = psSpan(psSimulate(kind, PS_PS[pi], m));
      const y = (100 * (span - 3 * m)) / span;
      const f = ((y / 10 ** Math.floor(Math.log10(y))) * 100) % 1;
      if (Math.abs(f - 0.5) < worst) [worst, at] = [Math.abs(f - 0.5), `${kind} ${PS_PS[pi]} ${m}`];
    }
    expect(worst).toBeGreaterThan(0.01);
    // 准确值是 1/78：7/39 = 17.948…%，取三位有效数字时 179.487… 离中点 179.5 差 1/78 = 0.0128 个末位；这里差的只是浮点的舍入（实测 1.6 × 10⁻¹⁴）
    expect(Math.abs(worst - 1 / 78)).toBeLessThan(1e-9);
    expect(at).toBe('gpipe 8 32');
  });
});

describe('PipelinePlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect(PSX).toEqual({ W: 400, H: 208, TITLE_Y: 14, LANE_X: 36, X0: 40, TW: 352, Y0: 22, PLOT_H: 128, GAP: 2, AXIS_Y: 156, TICK_Y: 167, NAME_Y: 180, LEGEND_Y: 200, CHIP_W: 10, CHIP_H: 8, DIGIT_W: 5, MB_PAD: 2 });
    expect([psxScale(4, 8), psxScale(8, 32), psxScale(2, 8)]).toEqual([33, 117, 27]);
    for (const bad of [0, 1.5, NaN]) expect(() => psxScale(bad, 8)).toThrow(`the number of stages p must be a positive integer, got ${bad}`);
    expect(() => psxScale(4, 0)).toThrow('the number of micro-batches m must be a positive integer, got 0');
    expect([0, 16.5, 33].map((t) => psxX(t, 33))).toEqual([40, 216, 392]);
    expect(psxX(1, 117)).toBe(43.01);
    for (const bad of [-0.5, 33.5, NaN]) expect(() => psxX(bad, 33)).toThrow(`a time in [0, 33], got ${bad}`);
    for (const bad of [0, -1, Infinity, NaN]) expect(() => psxX(0, bad)).toThrow(`the scale must be a positive finite number, got ${bad}`);
    expect([0, 1].map((r) => psxLane(2, r))).toEqual([
      { y: 22, h: 62 },
      { y: 86, h: 62 },
    ]);
    expect([0, 3].map((r) => psxLane(4, r))).toEqual([
      { y: 22, h: 30 },
      { y: 118, h: 30 },
    ]);
    expect([0, 7].map((r) => psxLane(8, r))).toEqual([
      { y: 22, h: 14 },
      { y: 134, h: 14 },
    ]);
    for (const bad of [-1, 4, 1.5, NaN]) expect(() => psxLane(4, bad)).toThrow(`the stage index is an integer in [0, 3], got ${bad}`);
    expect(() => psxLane(0, 0)).toThrow('the number of stages p must be a positive integer, got 0');
    expect([psxTicks(27), psxTicks(45), psxTicks(51), psxTicks(69), psxTicks(99), psxTicks(117)]).toEqual([
      [0, 5, 10, 15, 20, 25],
      [0, 5, 10, 15, 20, 25, 30, 35, 40, 45],
      [0, 10, 20, 30, 40, 50],
      [0, 10, 20, 30, 40, 50, 60],
      [0, 20, 40, 60, 80],
      [0, 20, 40, 60, 80, 100],
    ]);
    for (const bad of [0, -1, Infinity, NaN]) expect(() => psxTicks(bad)).toThrow(`the scale must be a positive finite number, got ${bad}`);
    // 泳道的底（22 + 128 = 150）离轴 6；刻度的字（9px，基线以上约 0.8em）在 3 长的刻度线下面，轴的名字比刻度低 13；图例的字（10px）在轴的名字下面 20，下沿离画板底还有 4 以上
    expect(PSX.AXIS_Y - (PSX.Y0 + PSX.PLOT_H)).toBe(6);
    expect(PSX.TICK_Y - 0.8 * 9).toBeGreaterThan(PSX.AXIS_Y + 3);
    expect(PSX.NAME_Y - PSX.TICK_Y).toBeGreaterThanOrEqual(12);
    expect(PSX.LEGEND_Y - PSX.CHIP_H - PSX.NAME_Y).toBeGreaterThanOrEqual(8);
    expect(PSX.LEGEND_Y + 2.7 + 4).toBeLessThanOrEqual(PSX.H);
    // 标题在第一条泳道上面：字框（10px）的下沿离泳道还有 4 以上；「第 0 级」（9px，约 28 宽）右对齐在 36，左端在 8
    expect(PSX.TITLE_Y + 2.7 + 4).toBeLessThanOrEqual(PSX.Y0);
    expect(PSX.LANE_X - 28).toBeGreaterThanOrEqual(4);
    expect(PSX.X0 + PSX.TW).toBeLessThanOrEqual(PSX.W - 4);
    expect(PSX.CHIP_W).toBeGreaterThanOrEqual(8);
  });

  it('the blocks and the idle gaps tile each lane from 0 to the step’s end, every one wider than 0; labels only where every block holds one', () => {
    let narrowest = Infinity;
    let at = '';
    const labelled: string[] = [];
    for (const [ki, pi, mi] of SETTINGS) {
      const kind = PS_KINDS[ki];
      const p = PS_PS[pi];
      const m = PS_MS[mi];
      const runs = psSimulate(kind, p, m);
      const scale = psxScale(p, m);
      const span = psSpan(runs);
      expect(span).toBeLessThanOrEqual(scale);
      const blocks = psxBlocks(runs, scale);
      const idle = psxIdle(runs, scale);
      const tag = `${kind} ${p} ${m}`;
      expect(blocks.length, tag).toBe(runs.flat().length);
      for (let r = 0; r < p; r++) {
        const { y, h } = psxLane(p, r);
        const lane = [...blocks, ...idle].filter((b) => b.r === r).sort((a, b) => a.x - b.x);
        // 一块接一块，从 X0 到这一步结束的横坐标；同一条泳道上的都在这条泳道里
        lane.forEach((b, i) => {
          expect(b.x, tag).toBe(i === 0 ? PSX.X0 : Number((lane[i - 1].x + lane[i - 1].w).toFixed(2)));
          expect(b.w, tag).toBeGreaterThan(0);
          expect([b.y, b.h], tag).toEqual([y, h]);
          if (b.w < narrowest) [narrowest, at] = [b.w, `${tag} ${b.key}`];
        });
        const last = lane[lane.length - 1];
        expect(Math.abs(last.x + last.w - psxX(span, scale)), tag).toBeLessThan(1e-9);
        // 空闲的方块不相邻：两段空闲中间总有一个动作
        lane.forEach((b, i) => {
          if (i > 0 && b.key === 'idle') expect(lane[i - 1].key, tag).not.toBe('idle');
        });
      }
      // 每个动作的方块对上它的时刻
      runs.forEach((lane, r) =>
        lane.forEach((a) => {
          const b = blocks.find((x) => x.r === r && x.mb === a.mb && x.chunk === a.chunk && x.key === PS_KEY[a.op]) as PsBlock;
          expect([b.x, Number((b.x + b.w).toFixed(2))], tag).toEqual([psxX(a.start, scale), psxX(a.end, scale)]);
        }),
      );
      // 空闲的总长：每级 span − 3m；每块的宽是两个取到两位小数的坐标之差，一条泳道最多 14 块，最多差 0.14（实测最多 0.04）
      for (let r = 0; r < p; r++) {
        const t = idle.filter((b) => b.r === r).reduce((s, b) => s + b.w, 0);
        expect(Math.abs(t - ((span - 3 * m) / scale) * PSX.TW), tag).toBeLessThan(0.14);
      }
      if (psxLabels(blocks, m)) labelled.push(tag);
    }
    // 写数字的只有 m = 8 时的 GPipe、1F1B、ZB-H1：最窄的方块（一个前向）是 13.03、10.66、7.82 宽，放得下一位数（5 + 2）；交错时一个 chunk 的前向只有 6.51 宽
    expect(labelled).toEqual(['gpipe 2 8', 'gpipe 4 8', 'gpipe 8 8', '1f1b 2 8', '1f1b 4 8', '1f1b 8 8', 'zbh1 2 8', 'zbh1 4 8', 'zbh1 8 8']);
    expect(psxLabels([{ key: 'fwd', r: 0, x: 40, w: 6.99, y: 22, h: 14, mb: 0, chunk: 0 }], 8)).toBe(false);
    expect(psxLabels([{ key: 'fwd', r: 0, x: 40, w: 7, y: 22, h: 14, mb: 0, chunk: 0 }], 8)).toBe(true);
    expect(psxLabels([{ key: 'fwd', r: 0, x: 40, w: 11.99, y: 22, h: 14, mb: 0, chunk: 0 }], 16)).toBe(false);
    expect(psxLabels([{ key: 'fwd', r: 0, x: 40, w: 12, y: 22, h: 14, mb: 0, chunk: 0 }], 16)).toBe(true);
    // 按最大的编号 m − 1 的位数算：m = 10 时最大是 9，一位数，7 宽就够
    expect(psxLabels([{ key: 'fwd', r: 0, x: 40, w: 7, y: 22, h: 14, mb: 9, chunk: 0 }], 10)).toBe(true);
    // 空闲的方块不算：再窄也不影响写不写
    expect(psxLabels([{ key: 'idle', r: 0, x: 40, w: 1, y: 22, h: 14, mb: -1, chunk: 0 }], 8)).toBe(true);
    expect(() => psxLabels([], 0)).toThrow('the number of micro-batches m must be a positive integer, got 0');
    // 最窄的是 p = 8、m = 32 交错时一个 chunk 的前向，1.5 宽，靠图例的色块接指针
    expect([narrowest, at]).toEqual([1.5, 'inter 8 32 fwd']);
  });

  // 单独跑不到 1.5 秒；整套 Vitest 和别的任务一起跑时会慢好几倍，给 30 秒
  it('each key is one group with its blocks, labels and legend chip, drawn as fwd, bwd, (wgrad), idle; the aria-label, data- and readouts at every setting', { timeout: 30_000 }, () => {
    for (const [ki, pi, mi] of SETTINGS) {
      const kind = PS_KINDS[ki];
      const p = PS_PS[pi];
      const m = PS_MS[mi];
      const tag = `${kind} ${p} ${m}`;
      const runs = psSimulate(kind, p, m);
      const scale = psxScale(p, m);
      const blocks = psxBlocks(runs, scale);
      const idle = psxIdle(runs, scale);
      const labels = psxLabels(blocks, m);
      const keys = kind === 'zbh1' ? ['fwd', 'bwd', 'wgrad', 'idle'] : ['fwd', 'bwd', 'idle'];
      const chipX = kind === 'zbh1' ? [4, 60, 172, 290] : [4, 64, 190];
      const groups = keys
        .map((k, i) => {
          const mine = k === 'idle' ? idle : blocks.filter((b) => b.key === k);
          const rects = mine.map((b) => `<rect class="psx__act psx__act--${k}${b.chunk === 1 ? ' psx__act--c1' : ''}" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}"></rect>`);
          const texts = labels && k !== 'idle' ? mine.map((b) => `<text class="psx__mb" x="${Number((b.x + b.w / 2).toFixed(2))}" y="${Number((b.y + b.h / 2 + 3).toFixed(2))}" text-anchor="middle">${b.mb}</text>`) : [];
          return `<g class="psx__set psx__set--${k}" data-hl="${k}">${rects.join('')}${texts.join('')}<rect class="psx__chip psx__act--${k}" x="${chipX[i]}" y="192" width="10" height="8"></rect></g>`;
        })
        .join('');
      const html = render(ki, pi, mi);
      const rd = psReadouts(ki, pi, mi);
      expect(html, tag).toContain(`级</text>${groups}<line class="psx__axis" x1="40" y1="156" x2="392" y2="156"></line>`);
      expect(html, tag).toContain(`<div class="psx" data-kind="${kind}" data-p="${p}" data-m="${m}">`);
      // 最多同时存的个数怎么数，读屏说明和读数写一样的话：交错的一个 chunk 算半个，ZB-H1 只等 W 的也算一个
      const note = kind === 'inter' ? '（一个 chunk 的算 1/2 个）' : kind === 'zbh1' ? '（只等 W 的也算一个）' : '';
      expect(html, tag).toContain(`aria-label="${rd.kind}，p = ${p}、m = ${m}：一步用时 ${rd.span}，每级空闲 ${rd.idle}，占一步的 ${rd.share}，是理想时间 3m 的 ${rd.rel}；每级最多同时存 ${rd.peak}\u00a0个 micro-batch 的激活${note}"`);
      expect(html, tag).toContain(`<b data-v="peak">${rd.peak}</b>\u00a0个 micro-batch 的激活${note}</p></div>`);
      const KEYS = ['fwd', 'bwd', ...(kind === 'zbh1' ? ['wgrad'] : []), 'idle', 'share', 'rel', 'span', 'peak'] as const;
      expect(
        KEYS.map((k) => v(html, k)),
        tag,
      ).toEqual(KEYS.map((k) => rd[k as 'fwd']));
      expect(count(html, /data-v="wgrad"/g), tag).toBe(kind === 'zbh1' ? 1 : 0);
      // 从画出来的矩形核对：接指针的方块（动作、空闲和图例的色块）两两不重叠（只在边上相接；坐标都是两位小数，1e-9 只容浮点加法的舍入），都在画板里，每个 key 都有一块不窄于 8 的
      const drawn = [...html.matchAll(/<g class="psx__set psx__set--(\w+)" data-hl="\w+">(.*?)<\/g>/g)].flatMap(([, k, inner]) =>
        [...inner.matchAll(/<rect class="([^"]+)" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)">/g)].map((g) => ({ k, cls: g[1], x: +g[2], y: +g[3], w: +g[4], h: +g[5] })),
      );
      expect(drawn.length, tag).toBe(blocks.length + idle.length + keys.length);
      const sorted = [...drawn].sort((a, b) => a.y - b.y || a.x - b.x);
      for (const [i, a] of sorted.entries())
        for (const b of sorted.slice(i + 1)) {
          if (b.y >= a.y + a.h) break;
          expect(a.x + a.w <= b.x + 1e-9 || b.x + b.w <= a.x + 1e-9 || a.y + a.h <= b.y || b.y + b.h <= a.y, `${tag} ${a.k} ${b.k}`).toBe(true);
        }
      for (const g of drawn) expect(g.x >= 0 && g.x + g.w <= PSX.W && g.y >= 0 && g.y + g.h <= PSX.H, `${tag} ${g.k}`).toBe(true);
      for (const k of keys) expect(drawn.some((g) => g.k === k && g.w >= 8 && g.h >= 8), `${tag} ${k}`).toBe(true);
      expect(count(html, /psx__act--c1/g), tag).toBe(kind === 'inter' ? p * m * 2 : 0);
      expect(count(html, /<text class="psx__mb"/g), tag).toBe(labels ? blocks.length : 0);
      expect(count(html, /<text /g), tag).toBe(1 + p + (labels ? blocks.length : 0) + psxTicks(scale).length + 1 + keys.length);
      expect(html, tag).not.toContain('<!--');
    }
  });

  it('the default picture: GPipe, p = 4, m = 8, its title, lanes, ticks, legend and some blocks', () => {
    const h0 = render(0, 1, 0);
    expect(h0).toContain(
      '<text class="psx__title" x="4" y="14">每一级在一步里做什么（GPipe，横轴是时间）</text><text class="psx__lane" x="36" y="40" text-anchor="end">第 0 级</text><text class="psx__lane" x="36" y="72" text-anchor="end">第 1 级</text><text class="psx__lane" x="36" y="104" text-anchor="end">第 2 级</text><text class="psx__lane" x="36" y="136" text-anchor="end">第 3 级</text><g class="psx__set psx__set--fwd" data-hl="fwd"><rect class="psx__act psx__act--fwd" x="40" y="22" width="10.67" height="30"></rect>',
    );
    // 第 3 级的第一个前向从 3 开始（等前面三级）；第 0 级的最后一个反向在 33 做完，第 1 级的第一个反向在 15 开始
    expect(h0).toContain('<rect class="psx__act psx__act--fwd" x="72" y="118" width="10.67" height="30"></rect>');
    expect(h0).toContain('<rect class="psx__act psx__act--bwd" x="370.67" y="22" width="21.33" height="30"></rect><rect class="psx__act psx__act--bwd" x="200" y="54" width="21.33" height="30"></rect>');
    // 第 0 级的第一个反向等到 3 + 8 + 2 × 3 = 17 才开始（前向在 8 做完，后三级各要一个前向和一个反向），中间空着 9
    expect(h0).toContain('<rect class="psx__act psx__act--bwd" x="221.33" y="22" width="21.34" height="30"></rect>');
    expect(h0).toContain('<g class="psx__set psx__set--idle" data-hl="idle"><rect class="psx__act psx__act--idle" x="125.33" y="22" width="96" height="30"></rect>');
    expect(h0).toContain('<text class="psx__mb" x="45.34" y="40" text-anchor="middle">0</text>');
    expect([...h0.matchAll(/<line class="psx__axis" x1="([^"]+)" y1="156" x2="[^"]+" y2="159"><\/line><text class="psx__tick" x="[^"]+" y="167" text-anchor="middle">([^<]*)</g)].map((g) => `${g[2]}@${g[1]}`)).toEqual([
      '0@40',
      '5@93.33',
      '10@146.67',
      '15@200',
      '20@253.33',
      '25@306.67',
      '30@360',
    ]);
    expect(h0).toContain('<text class="psx__tick" x="216" y="180" text-anchor="middle">时间（前向 T_F = 1，示意）</text>');
    expect(h0).toContain(
      '<g class="psx__key"><text class="psx__name psx__pair--fwd" x="18" y="200">前向 F</text><text class="psx__name psx__pair--bwd" x="78" y="200">反向（B 和 W 一起）</text><text class="psx__name psx__pair--idle" x="204" y="200">空闲</text></g>',
    );
    const zb = render(3, 1, 0);
    expect(zb).toContain(
      '<g class="psx__key"><text class="psx__name psx__pair--fwd" x="18" y="200">前向 F</text><text class="psx__name psx__pair--bwd" x="74" y="200">B（对输入的梯度）</text><text class="psx__name psx__pair--wgrad" x="186" y="200">W（对权重的梯度）</text><text class="psx__name psx__pair--idle" x="304" y="200">空闲</text></g>',
    );
    expect(zb).toContain('<rect class="psx__chip psx__act--wgrad" x="172" y="192" width="10" height="8"></rect>');
    const inter = render(2, 0, 0);
    expect(inter).toContain('<text class="psx__title" x="4" y="14">每一级在一步里做什么（交错 1F1B（v = 2），横轴是时间）</text>');
    // 第 0 级第三个前向是 micro-batch 0 的第二个 chunk，画得淡一些
    expect(inter).toContain('<rect class="psx__act psx__act--fwd" x="40" y="22" width="6.52" height="62"></rect><rect class="psx__act psx__act--fwd" x="46.52" y="22" width="6.52" height="62"></rect><rect class="psx__act psx__act--fwd psx__act--c1" x="53.04" y="22" width="6.52" height="62"></rect>');
    expect(count(inter, /<text class="psx__mb"/g)).toBe(0);
  });

  it('the readout rows carry their keys, the counts and the formula of each schedule', () => {
    const h0 = render(0, 1, 0);
    // 一行一行核对，前后接着的那一行的开头也带上
    expect(h0).toContain('<div class="psx__read"><p class="psx__row-read" data-hl="fwd">前向 F：每级 8\u00a0次、每次 1，共 <b data-v="fwd">8</b></p><p class="psx__row-read" data-hl="bwd">');
    expect(h0).toContain('<p class="psx__row-read" data-hl="bwd">反向（B 和 W 一起）：每级 8\u00a0次、每次 2，共 <b data-v="bwd">16</b></p><p class="psx__row-read" data-hl="idle">');
    expect(h0).toContain(
      '<p class="psx__row-read" data-hl="idle">每级空闲（气泡）<b data-v="idle">9</b>，占一步的 <b data-v="share">27.3%</b>，是理想时间 3m 的 <b data-v="rel">3/8</b>，就是 (p − 1)/m</p><p class="psx__row-read">一步用时 <b data-v="span">33</b>；每级最多同时存 <b data-v="peak">8、8、8、8</b>\u00a0个 micro-batch 的激活</p></div>',
    );
    expect(h0).toContain('aria-label="GPipe，p = 4、m = 8：一步用时 33，每级空闲 9，占一步的 27.3%，是理想时间 3m 的 3/8；每级最多同时存 8、8、8、8\u00a0个 micro-batch 的激活"');
    expect(render(1, 2, 2)).toContain(
      '<p class="psx__row-read" data-hl="idle">每级空闲（气泡）<b data-v="idle">21</b>，占一步的 <b data-v="share">17.9%</b>，是理想时间 3m 的 <b data-v="rel">7/32</b>，就是 (p − 1)/m</p><p class="psx__row-read">一步用时 <b data-v="span">117</b>；每级最多同时存 <b data-v="peak">8、7、6、5、4、3、2、1</b>\u00a0个 micro-batch 的激活</p>',
    );
    const inter = render(2, 2, 2);
    expect(inter).toContain('<div class="psx__read"><p class="psx__row-read" data-hl="fwd">前向 F：每级 64\u00a0次、每次 1/2，共 <b data-v="fwd">32</b></p><p class="psx__row-read" data-hl="bwd">');
    expect(inter).toContain(
      '<p class="psx__row-read" data-hl="bwd">反向（B 和 W 一起）：每级 64\u00a0次、每次 1，共 <b data-v="bwd">64</b></p><p class="psx__row-read" data-hl="idle">每级空闲（气泡）<b data-v="idle">10.5</b>，占一步的 <b data-v="share">9.86%</b>，是理想时间 3m 的 <b data-v="rel">7/64</b>，就是 (p − 1)/(vm)</p><p class="psx__row-read">一步用时 <b data-v="span">106.5</b>；每级最多同时存 <b data-v="peak">11.5、10.5、9.5、8.5、7.5、6.5、5.5、4.5</b>\u00a0个 micro-batch 的激活（一个 chunk 的算 1/2 个）</p></div>',
    );
    expect(inter).toContain('<div class="psx" data-kind="inter" data-p="8" data-m="32">');
    const zb = render(3, 1, 0);
    expect(zb).toContain('<div class="psx__read"><p class="psx__row-read" data-hl="fwd">前向 F：每级 8\u00a0次、每次 1，共 <b data-v="fwd">8</b></p><p class="psx__row-read" data-hl="bwd">');
    expect(zb).toContain('<p class="psx__row-read" data-hl="bwd">B（对输入的梯度）：每级 8\u00a0次、每次 1，共 <b data-v="bwd">8</b></p><p class="psx__row-read" data-hl="wgrad">');
    expect(zb).toContain(
      '<p class="psx__row-read" data-hl="wgrad">W（对权重的梯度）：每级 8\u00a0次、每次 1，共 <b data-v="wgrad">8</b></p><p class="psx__row-read" data-hl="idle">每级空闲（气泡）<b data-v="idle">3</b>，占一步的 <b data-v="share">11.1%</b>，是理想时间 3m 的 <b data-v="rel">1/8</b>，就是 (p − 1)/(3m)</p><p class="psx__row-read">一步用时 <b data-v="span">27</b>；每级最多同时存 <b data-v="peak">4、4、4、4</b>\u00a0个 micro-batch 的激活（只等 W 的也算一个）</p></div>',
    );
    for (const [ki, pi, mi] of SETTINGS) {
      const html = render(ki, pi, mi);
      const zbh = PS_KINDS[ki] === 'zbh1';
      expect([...html.matchAll(/<p class="psx__row-read"(?: data-hl="(\w+)")?>/g)].map((g) => g[1] ?? '-')).toEqual(zbh ? ['fwd', 'bwd', 'wgrad', 'idle', '-'] : ['fwd', 'bwd', 'idle', '-']);
      expect(count(html, /data-hl=/g)).toBe(zbh ? 8 : 6);
      // 每一行的次数和「次」之间是不断行的空格
      expect(count(html, /[0-9]\u00a0次、/g)).toBe(zbh ? 3 : 2);
      expect(count(html, / 次/g)).toBe(0);
    }
  });

  it('the explorer starts at GPipe, p = 4, m = 8, with the three slider labels and the note', () => {
    const html = renderToStaticMarkup(<PipelineExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="流水线的四种调度：拖动调度、级数 p 和 micro-batch 数 m，看每一级什么时候空着、最多同时存几个 micro-batch 的激活">');
    expect(html).toContain(
      '<p class="psx__note">示意：每一行是一级（一张卡），横轴是时间。前向 T_F = 1，整个反向 2（2104.04473 v5 图 3 假设反向是前向的两倍）；ZB-H1 把反向拆成 B（对输入的梯度）和 W（对权重的梯度），各 1（2401.10241 v1 §2 假设 T_F = T_B = T_W）；交错 1F1B 每张卡两个 chunk，每个 chunk 的前向 1/2、反向 1，第二个 chunk 画得淡一些。不计级间传激活和梯度的时间。每一级按本页的规则排顺序，一个动作等它依赖的动作做完才开始，图里的数都按这些设定精确算出。横轴按同样 p、m 时 GPipe 的一步画，短的调度右边空着。每级最多同时存的个数里，交错的一个 chunk 算 1/2 个，ZB-H1 只等 W 的 micro-batch 也算一个。m = 8 时 GPipe、1F1B 和 ZB-H1 的方块里写着第几个 micro-batch（从 0 数），交错的方块太窄，不写。窄的方块也可以指着图例里它的色块。DualPipe 不在图里。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((g) => g[1])).toEqual(['调度', '流水线级数 p', 'micro-batch 数 m']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((g) => g[1])).toEqual(['GPipe', '4', '8']);
    expect(html).toContain('<div class="psx" data-kind="gpipe" data-p="4" data-m="8">');
    expect(html).not.toContain('<!--');
  });

  it('PS_PARAMS: the three sliders, with every step’s format', () => {
    expect(PS_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(PS_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['k', '调度', 0, 3, 0],
      ['p', '流水线级数 p', 0, 2, 1],
      ['m', 'micro-batch 数 m', 0, 2, 0],
    ]);
    expect([0, 1, 2, 3].map(PS_PARAMS[0].format)).toEqual(['GPipe', '1F1B', '交错 1F1B（v = 2）', 'ZB-H1']);
    expect([0, 1, 2].map(PS_PARAMS[1].format)).toEqual(['2', '4', '8']);
    expect([0, 1, 2].map(PS_PARAMS[2].format)).toEqual(['8', '16', '32']);
  });
});
