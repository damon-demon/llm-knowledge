import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import LrScheduleExplorer, { LS_PARAMS, LrSchedulePlot } from '../../src/components/viz/LrScheduleExplorer';
import { AN_DECAY, AN_FLOOR, AN_WARMUP } from '../../src/lib/anneal-recipes';
import { LS_CURV, LS_DECAYS, LS_FLOOR, LS_INIT, LS_KINDS, LS_NAMES, LS_NOISES, LS_T, LS_WARMUP, LSX, lsAreaFmt, lsCurveL, lsCurveR, lsDecayLabel, lsFmt, lsLr, lsNqm, lsReadouts, lsRun, lsxCut, lsxE, lsxL, lsxR, lsxY, type LsKind } from '../../src/lib/lr-schedule';

const render = (di: number, si: number) => renderToStaticMarkup(<LrSchedulePlot di={di} si={si} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const S = '\u00a0×\u00a010';
// 每一档噪声、四档衰减段的读数：每种调度写成 loss/偏差/噪声/面积，按常数、余弦、WSD、线性降到 0 排
const TABLE = [
  [
    `6.10${S}⁻⁵/6.10${S}⁻⁵/0/990.5 3.44${S}⁻⁴/3.44${S}⁻⁴/0/549.95 7.40${S}⁻⁵/7.40${S}⁻⁵/0/941 4.18${S}⁻⁴/4.18${S}⁻⁴/0/501`,
    `6.10${S}⁻⁵/6.10${S}⁻⁵/0/990.5 3.44${S}⁻⁴/3.44${S}⁻⁴/0/549.95 9.00${S}⁻⁵/9.00${S}⁻⁵/0/891 4.18${S}⁻⁴/4.18${S}⁻⁴/0/501`,
    `6.10${S}⁻⁵/6.10${S}⁻⁵/0/990.5 3.44${S}⁻⁴/3.44${S}⁻⁴/0/549.95 1.09${S}⁻⁴/1.09${S}⁻⁴/0/841 4.18${S}⁻⁴/4.18${S}⁻⁴/0/501`,
    `6.10${S}⁻⁵/6.10${S}⁻⁵/0/990.5 3.44${S}⁻⁴/3.44${S}⁻⁴/0/549.95 1.62${S}⁻⁴/1.62${S}⁻⁴/0/741 4.18${S}⁻⁴/4.18${S}⁻⁴/0/501`,
  ],
  [
    `2.59${S}⁻³/6.10${S}⁻⁵/2.53${S}⁻³/990.5 5.63${S}⁻⁴/3.44${S}⁻⁴/2.19${S}⁻⁴/549.95 4.34${S}⁻⁴/7.40${S}⁻⁵/3.60${S}⁻⁴/941 5.34${S}⁻⁴/4.18${S}⁻⁴/1.16${S}⁻⁴/501`,
    `2.59${S}⁻³/6.10${S}⁻⁵/2.53${S}⁻³/990.5 5.63${S}⁻⁴/3.44${S}⁻⁴/2.19${S}⁻⁴/549.95 3.47${S}⁻⁴/9.00${S}⁻⁵/2.57${S}⁻⁴/891 5.34${S}⁻⁴/4.18${S}⁻⁴/1.16${S}⁻⁴/501`,
    `2.59${S}⁻³/6.10${S}⁻⁵/2.53${S}⁻³/990.5 5.63${S}⁻⁴/3.44${S}⁻⁴/2.19${S}⁻⁴/549.95 3.20${S}⁻⁴/1.09${S}⁻⁴/2.10${S}⁻⁴/841 5.34${S}⁻⁴/4.18${S}⁻⁴/1.16${S}⁻⁴/501`,
    `2.59${S}⁻³/6.10${S}⁻⁵/2.53${S}⁻³/990.5 5.63${S}⁻⁴/3.44${S}⁻⁴/2.19${S}⁻⁴/549.95 3.25${S}⁻⁴/1.62${S}⁻⁴/1.63${S}⁻⁴/741 5.34${S}⁻⁴/4.18${S}⁻⁴/1.16${S}⁻⁴/501`,
  ],
  [
    `1.27${S}⁻²/6.10${S}⁻⁵/1.26${S}⁻²/990.5 1.44${S}⁻³/3.44${S}⁻⁴/1.10${S}⁻³/549.95 1.87${S}⁻³/7.40${S}⁻⁵/1.80${S}⁻³/941 9.99${S}⁻⁴/4.18${S}⁻⁴/5.81${S}⁻⁴/501`,
    `1.27${S}⁻²/6.10${S}⁻⁵/1.26${S}⁻²/990.5 1.44${S}⁻³/3.44${S}⁻⁴/1.10${S}⁻³/549.95 1.37${S}⁻³/9.00${S}⁻⁵/1.28${S}⁻³/891 9.99${S}⁻⁴/4.18${S}⁻⁴/5.81${S}⁻⁴/501`,
    `1.27${S}⁻²/6.10${S}⁻⁵/1.26${S}⁻²/990.5 1.44${S}⁻³/3.44${S}⁻⁴/1.10${S}⁻³/549.95 1.16${S}⁻³/1.09${S}⁻⁴/1.05${S}⁻³/841 9.99${S}⁻⁴/4.18${S}⁻⁴/5.81${S}⁻⁴/501`,
    `1.27${S}⁻²/6.10${S}⁻⁵/1.26${S}⁻²/990.5 1.44${S}⁻³/3.44${S}⁻⁴/1.10${S}⁻³/549.95 9.78${S}⁻⁴/1.62${S}⁻⁴/8.16${S}⁻⁴/741 9.99${S}⁻⁴/4.18${S}⁻⁴/5.81${S}⁻⁴/501`,
  ],
  [
    `6.32${S}⁻²/6.10${S}⁻⁵/6.32${S}⁻²/990.5 5.83${S}⁻³/3.44${S}⁻⁴/5.48${S}⁻³/549.95 9.07${S}⁻³/7.40${S}⁻⁵/8.99${S}⁻³/941 3.32${S}⁻³/4.18${S}⁻⁴/2.90${S}⁻³/501`,
    `6.32${S}⁻²/6.10${S}⁻⁵/6.32${S}⁻²/990.5 5.83${S}⁻³/3.44${S}⁻⁴/5.48${S}⁻³/549.95 6.51${S}⁻³/9.00${S}⁻⁵/6.42${S}⁻³/891 3.32${S}⁻³/4.18${S}⁻⁴/2.90${S}⁻³/501`,
    `6.32${S}⁻²/6.10${S}⁻⁵/6.32${S}⁻²/990.5 5.83${S}⁻³/3.44${S}⁻⁴/5.48${S}⁻³/549.95 5.37${S}⁻³/1.09${S}⁻⁴/5.26${S}⁻³/841 3.32${S}⁻³/4.18${S}⁻⁴/2.90${S}⁻³/501`,
    `6.32${S}⁻²/6.10${S}⁻⁵/6.32${S}⁻²/990.5 5.83${S}⁻³/3.44${S}⁻⁴/5.48${S}⁻³/549.95 4.24${S}⁻³/1.62${S}⁻⁴/4.08${S}⁻³/741 3.32${S}⁻³/4.18${S}⁻⁴/2.90${S}⁻³/501`,
  ],
];
const line = (di: number, si: number) => {
  const r = lsReadouts(di, si);
  return LS_KINDS.map((k) => `${r.rows[k].loss}/${r.rows[k].bias}/${r.rows[k].noise}/${r.rows[k].area}`).join(' ');
};
const final = (k: LsKind, d: number, s2: number) => {
  const r = lsRun(k, d, s2);
  return r.bias + r.noise;
};
const order = (d: number, s2: number) => [...LS_KINDS].sort((a, b) => final(a, d, s2) - final(b, d, s2));

describe('four learning-rate schedules on a noisy quadratic', () => {
  it('the settings, the sliders’ start, and the warmup, floor and decay read from anneal-recipes.ts', () => {
    expect(LS_KINDS).toEqual(['const', 'cos', 'wsd', 'lin']);
    expect(LS_NAMES).toEqual({ const: '常数', cos: '余弦', wsd: 'WSD', lin: '线性降到 0' });
    expect([LS_T, LS_WARMUP, LS_FLOOR]).toEqual([1000, 20, 0.1]);
    expect(LS_DECAYS).toEqual([100, 200, 300, 500]);
    expect(LS_NOISES).toEqual([0, 0.004, 0.02, 0.1]);
    expect(LS_CURV).toEqual([2 ** -1, 2 ** -3, 2 ** -5, 2 ** -7, 2 ** -9]);
    expect(LS_INIT).toEqual({ d: 1, s: 2 });
    // mid-training-annealing 的图：预热 2%、余弦降到 10%、WSD 最后 20%；本图的 20 步、0.1、200 步就是它们乘上 1000 步
    expect([AN_WARMUP, AN_FLOOR, AN_DECAY]).toEqual([0.02, 0.1, 0.2]);
    expect(LS_WARMUP).toBe(AN_WARMUP * LS_T);
    expect(LS_FLOOR).toBe(AN_FLOOR);
    expect(LS_DECAYS[LS_INIT.d]).toBe(AN_DECAY * LS_T);
  });

  it('a different anneal-recipes.ts moves the warmup, the cosine floor and the decay the slider starts at', async () => {
    vi.resetModules();
    vi.doMock('../../src/lib/anneal-recipes', () => ({ AN_WARMUP: 0.05, AN_FLOOR: 0.25, AN_DECAY: 0.3 }));
    const m = await import('../../src/lib/lr-schedule');
    expect([m.LS_WARMUP, m.LS_FLOOR, m.LS_INIT.d]).toEqual([50, 0.25, 2]);
    expect([m.lsLr('cos', 0, 300), m.lsLr('cos', 49, 300), m.lsLr('cos', 1000, 300), m.lsLr('lin', 525, 300)]).toEqual([0.02, 1, 0.25, 0.5]);
    const c = await import('../../src/components/viz/LrScheduleExplorer');
    expect(c.LS_PARAMS[0].initial).toBe(2);
    vi.doUnmock('../../src/lib/anneal-recipes');
    vi.resetModules();
  });

  it('every schedule warms up linearly over 20 steps, then each takes its own shape', () => {
    for (const k of LS_KINDS) {
      expect(lsLr(k, 0, 200)).toBe(0.05);
      expect(lsLr(k, 9, 200)).toBe(0.5);
      expect(lsLr(k, 19, 200)).toBe(1);
      expect(lsLr(k, 20, 200)).toBe(1);
    }
    expect([0, 500, 999, 1000].map((t) => lsLr('const', t, 200))).toEqual([0.05, 1, 1, 1]);
    // 余弦：正中间（第 510 步）是 (1 + 0.1)/2，终点是 0.1，最后一步是 0.1 + 0.9 sin²(π/1960)；cos 在 π/2 处差 6 × 10⁻¹⁷，14 位够，实测三个分别差 0、0、1.4 × 10⁻¹⁷
    expect(lsLr('cos', 510, 200)).toBeCloseTo(0.55, 14);
    expect(lsLr('cos', 1000, 200)).toBeCloseTo(0.1, 15);
    expect(lsLr('cos', 999, 200)).toBeCloseTo(0.1 + 0.9 * Math.sin(Math.PI / 1960) ** 2, 15);
    // WSD：第 T − D 步还是 1，以后每步少 1/D，最后一步是 1/D；只有它跟着 d 变
    for (const d of LS_DECAYS) {
      expect(lsLr('wsd', 999 - d, d)).toBe(1);
      expect(lsLr('wsd', 1000 - d, d)).toBe(1);
      expect(lsLr('wsd', 1001 - d, d)).toBe((d - 1) / d);
      expect(lsLr('wsd', 999, d)).toBe(1 / d);
      expect(lsLr('wsd', 1000, d)).toBe(0);
      expect(lsLr('cos', 700, d)).toBe(lsLr('cos', 700, 200));
      expect(lsLr('lin', 700, d)).toBe(lsLr('lin', 700, 200));
    }
    // 线性降到 0：预热结束时是 1，正中间（第 510 步）是 0.5，最后一步是 1/980
    expect([lsLr('lin', 510, 200), lsLr('lin', 999, 200), lsLr('lin', 1000, 200)]).toEqual([0.5, 1 / 980, 0]);
  });

  it('the guards of the schedule, on both sides', () => {
    for (const bad of ['', 'cosine', 'WSD']) expect(() => lsLr(bad as LsKind, 0, 200)).toThrow(`the schedule is one of const, cos, wsd, lin, got ${bad}`);
    for (const bad of [-1, 1001, 2.5, NaN]) expect(() => lsLr('cos', bad, 200)).toThrow(`the step is an integer in [0, 1000], got ${bad}`);
    for (const bad of [0, 150, 1000, NaN]) expect(() => lsLr('wsd', 500, bad)).toThrow(`the decay length is one of 100, 200, 300, 500, got ${bad}`);
    expect(lsLr('lin', 0, 100)).toBe(0.05);
    expect(lsLr('lin', 1000, 500)).toBe(0);
  });

  it('the recursion: a constant learning rate gives m = qⁿ and v = ησ²(1 − q²ⁿ)/(2 − ηh) in every direction', () => {
    const n = 300;
    const e = 0.75;
    const s2 = 0.04;
    const r = lsNqm(Array(n).fill(e), s2);
    const L0 = LS_CURV.reduce((s, h) => s + h, 0) / 2;
    const bias = LS_CURV.reduce((s, h) => s + (h * (1 - e * h) ** (2 * n)) / 2, 0) / L0;
    const noise = LS_CURV.reduce((s, h) => s + (h * ((e * s2) / (2 - e * h)) * (1 - (1 - e * h) ** (2 * n))) / 2, 0) / L0;
    // 逐步递推和闭式差几个 ulp 的累积：300 步以后相对误差在 10⁻¹³ 以内，实测偏差差 1.1 × 10⁻¹⁶、噪声差 2.2 × 10⁻¹⁶
    expect(Math.abs(r.bias / bias - 1)).toBeLessThan(1e-13);
    expect(Math.abs(r.noise / noise - 1)).toBeLessThan(1e-13);
    expect(r.loss).toHaveLength(n + 1);
    expect(r.loss[0]).toBe(1);
    expect(r.loss[n]).toBe(r.bias + r.noise);
    expect(r.area).toBe(225);
    // 一步：每个方向的均值乘上 1 − ηh，方差是 η²σ²h
    // 一步的递推和式子是同一串乘法，实测差 0
    const one = lsNqm([0.5], 0.1);
    expect(one.bias).toBeCloseTo(LS_CURV.reduce((s, h) => s + (h * (1 - 0.5 * h) ** 2) / 2, 0) / L0, 15);
    expect(one.noise).toBeCloseTo(LS_CURV.reduce((s, h) => s + (h * 0.025 * h) / 2, 0) / L0, 15);
    // 没有噪声时没有方差；学习率是 0 时什么都不动
    expect(lsNqm(Array(50).fill(1), 0).noise).toBe(0);
    expect(lsNqm(Array(50).fill(0), 0.1)).toEqual({ loss: Array(51).fill(1), bias: 1, noise: 0, area: 0 });
    expect(() => lsNqm([], 0.1)).toThrow('at least one step');
    for (const bad of [-0.01, 1.01, NaN, Infinity]) expect(() => lsNqm([0.5, bad], 0.1)).toThrow(`a learning rate in [0, 1], got ${bad}`);
    for (const bad of [-1e-9, NaN, Infinity]) expect(() => lsNqm([0.5], bad)).toThrow(`the noise must be a non-negative finite number, got ${bad}`);
    expect(lsNqm([1, 0], 0).loss).toHaveLength(3);
  });

  it('the areas: 990.5, 549.95, 1000 − D/2 + 0.5 − 10 + 0.5 for WSD, and 501', () => {
    // 预热 20 步的面积是 (1 + 2 + … + 20)/20 = 10.5；余弦再加 0.1 · 980 + 0.45 · 981（cos 在 0 到 π 上 980 个等分点的和是 1）
    // 1000 个分数相加有舍入：9 位（5 × 10⁻¹⁰）够，实测最多差 2.3 × 10⁻¹³（余弦）
    expect(lsRun('const', 200, 0).area).toBeCloseTo(990.5, 9);
    expect(lsRun('cos', 200, 0).area).toBeCloseTo(549.95, 9);
    expect(lsRun('lin', 200, 0).area).toBeCloseTo(501, 9);
    for (const d of LS_DECAYS) expect(lsRun('wsd', d, 0).area).toBeCloseTo(10.5 + 980 - d + (d + 1) / 2, 9);
    expect(['const', 'cos', 'wsd', 'lin'].map((k) => lsAreaFmt(lsRun(k as LsKind, 200, 0.02).area))).toEqual(['990.5', '549.95', '891', '501']);
  });

  it('the readouts at every setting, none near a rounding midpoint', () => {
    for (let si = 0; si < 4; si++) expect([0, 1, 2, 3].map((di) => line(di, si))).toEqual(TABLE[si]);
    expect(lsReadouts(1, 2).decay).toBe('200\u00a0步（20%）');
    expect([0, 1, 2, 3].map(lsDecayLabel)).toEqual(['100\u00a0步（10%）', '200\u00a0步（20%）', '300\u00a0步（30%）', '500\u00a0步（50%）']);
    expect([0, 1, 2, 3].map((si) => lsReadouts(1, si).noise)).toEqual(['0', '0.004', '0.02', '0.1']);
    for (const bad of [-1, 4, 0.5, NaN]) {
      expect(() => lsReadouts(bad, 2)).toThrow(`the decay switch is an integer in [0, 3], got ${bad}`);
      expect(() => lsDecayLabel(bad)).toThrow(`the decay switch is an integer in [0, 3], got ${bad}`);
      expect(() => lsReadouts(1, bad)).toThrow(`the noise switch is an integer in [0, 3], got ${bad}`);
    }
    for (const bad of [0.01, -0.02, NaN]) expect(() => lsRun('cos', 200, bad)).toThrow(`the noise is one of 0, 0.004, 0.02, 0.1, got ${bad}`);
    // 三位有效数字：每个非零的读数离进位的中点都在末位的 0.02 以外（最近的是噪声 0.004 时线性降到 0 的 5.3447 × 10⁻⁴，和衰减段无关，差末位的 0.026）
    for (const d of LS_DECAYS)
      for (const s2 of LS_NOISES)
        for (const k of LS_KINDS) {
          const r = lsRun(k, d, s2);
          for (const x of [r.bias, r.noise, r.bias + r.noise]) {
            if (x === 0) continue;
            const f = ((x / 10 ** Math.floor(Math.log10(x))) * 100) % 1;
            expect(Math.abs(f - 0.5)).toBeGreaterThan(0.02);
          }
          expect(r.bias + r.noise).toBeLessThan(0.1);
        }
  });

  it('which schedule ends lowest at each noise level (the orders the page quotes)', () => {
    // 没有噪声时面积最大的常数最好；噪声 0.004 时 WSD 最好；0.02 时线性降到 0 最好（衰减段 100 步时余弦第二，200、300 步时 WSD 第二），衰减段到 500 步时 WSD 比它还低；0.1 时线性降到 0 最好，衰减段 100、200 步时余弦第二，300、500 步时 WSD 第二
    expect(order(200, 0)).toEqual(['const', 'wsd', 'cos', 'lin']);
    expect(order(200, 0.004)).toEqual(['wsd', 'lin', 'cos', 'const']);
    expect(order(200, 0.02)).toEqual(['lin', 'wsd', 'cos', 'const']);
    expect(order(100, 0.02)).toEqual(['lin', 'cos', 'wsd', 'const']);
    expect(order(500, 0.02)).toEqual(['wsd', 'lin', 'cos', 'const']);
    expect(order(200, 0.1)).toEqual(['lin', 'cos', 'wsd', 'const']);
    expect(order(500, 0.1)).toEqual(['lin', 'wsd', 'cos', 'const']);
    // 有噪声时常数总是最差，偏差总是最小（面积最大）；线性降到 0 的偏差总是最大、噪声总是最小
    for (const d of LS_DECAYS)
      for (const s2 of LS_NOISES.slice(1)) {
        expect(order(d, s2)[3]).toBe('const');
        const b = LS_KINDS.map((k) => lsRun(k, d, s2).bias);
        const n = LS_KINDS.map((k) => lsRun(k, d, s2).noise);
        expect(Math.min(...b)).toBe(b[0]);
        expect(Math.max(...b)).toBe(b[3]);
        expect(Math.min(...n)).toBe(n[3]);
      }
    // 默认（衰减 200 步、噪声 0.02）：常数是线性降到 0 的 12.7 倍；实测 12.709，三位有效数字是 12.7
    expect(final('const', 200, 0.02) / final('lin', 200, 0.02)).toBeCloseTo(12.7, 1);
  });

  it('the readout format: three significant digits with no-break spaces, 0 as 0; areas with at most two decimals', () => {
    expect([0.0126, 9.99e-4, 6.099e-5, 0.0999, 1e-3, 0].map(lsFmt)).toEqual([`1.26${S}⁻²`, `9.99${S}⁻⁴`, `6.10${S}⁻⁵`, `9.99${S}⁻²`, `1.00${S}⁻³`, '0']);
    expect(lsFmt(0.09999)).toBe(`1.00${S}⁻¹`);
    for (const bad of [-1e-9, 0.1, 1, NaN, Infinity]) expect(() => lsFmt(bad)).toThrow(`a value in [0, 0.1), got ${bad}`);
    expect([990.5, 549.9500000000003, 740.9999999999999, 501.00000000000006, 0, 1000].map(lsAreaFmt)).toEqual(['990.5', '549.95', '741', '501', '0', '1000']);
    for (const bad of [-0.01, 1000.01, NaN]) expect(() => lsAreaFmt(bad)).toThrow(`an area in [0, 1000], got ${bad}`);
  });

  it('the two curves: 199 points of the learning rate and 201 points of the loss', () => {
    const l = lsCurveL('wsd', 200);
    expect(l).toHaveLength(199);
    expect(l.slice(0, 3)).toEqual([
      [0, 0.05],
      [19, 1],
      [20, 1],
    ]);
    expect(l.find(([t]) => t === 800)).toEqual([800, 1]);
    expect(l.find(([t]) => t === 900)).toEqual([900, 0.5]);
    expect(l[198]).toEqual([1000, 0]);
    const r = lsCurveR('lin', 200, 0.02);
    expect(r).toHaveLength(201);
    expect(r[0]).toEqual([0, 0]);
    expect(r[200]).toEqual([1000, Math.log10(final('lin', 200, 0.02))]);
    expect(r[100]).toEqual([500, Math.log10(lsRun('lin', 200, 0.02).loss[500])]);
    // 每条 loss 的曲线都在纵轴的 10⁻⁵ 到 1 里：最低的是没有噪声时的常数，6.1 × 10⁻⁵
    for (const k of LS_KINDS)
      for (const d of LS_DECAYS)
        for (const s2 of LS_NOISES) {
          const ys = lsCurveR(k, d, s2).map(([, e]) => e);
          expect(Math.max(...ys)).toBe(0);
          expect(Math.min(...ys)).toBeGreaterThan(-4.3);
        }
  });
});

describe('LrSchedulePlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect([0, 500, 800, 1000].map(lsxL)).toEqual([30, 105, 150, 180]);
    expect([0, 500, 800, 1000].map(lsxR)).toEqual([230, 308, 354.8, 386]);
    expect([0, 0.5, 1].map(lsxY)).toEqual([146, 84, 22]);
    expect([0, -2, -4, -5].map(lsxE)).toEqual([22, 71.6, 121.2, 146]);
    for (const bad of [-1, 1001, NaN]) {
      expect(() => lsxL(bad)).toThrow(`a step in [0, 1000], got ${bad}`);
      expect(() => lsxR(bad)).toThrow(`a step in [0, 1000], got ${bad}`);
    }
    for (const bad of [-0.01, 1.01, NaN]) expect(() => lsxY(bad)).toThrow(`a learning rate in [0, 1], got ${bad}`);
    for (const bad of [-5.01, 0.01, NaN]) expect(() => lsxE(bad)).toThrow(`an exponent in [-5, 0], got ${bad}`);
    // 热区的剪切多边形：两个横坐标上，常数和 WSD 重合（这两点归后画的那条），余弦、线性降到 0 在下面；每块上下到相邻那条线的正中间，最上、最下到 0 和 196，两头往外多 6
    const two = (a: number, b: number) => [[10, a], [20, b]] as const;
    const c4 = { const: two(10, 10), cos: two(20, 30), wsd: two(10, 10), lin: two(40, 34) };
    expect(lsxCut(c4, ['const', 'cos', 'lin', 'wsd'])).toEqual({
      const: '4,10 10,10 20,10 26,10 26,10 20,10 10,10 4,10',
      cos: '4,15 10,15 20,20 26,20 26,32 20,32 10,30 4,30',
      lin: '4,30 10,30 20,32 26,32 26,196 20,196 10,196 4,196',
      wsd: '4,0 10,0 20,0 26,0 26,20 20,20 10,15 4,15',
    });
    const swap = lsxCut(c4, ['wsd', 'cos', 'lin', 'const']);
    expect([swap.const, swap.wsd]).toEqual(['4,0 10,0 20,0 26,0 26,20 20,20 10,15 4,15', '4,10 10,10 20,10 26,10 26,10 20,10 10,10 4,10']);
    expect(lsxCut({ const: [[10, 10]], cos: [[10, 20]], wsd: [[10, 30]], lin: [[10, 40]] }, ['const', 'cos', 'lin', 'wsd']).wsd).toBe('4,25 10,25 16,25 16,35 10,35 4,35');
    for (const bad of [['const', 'cos', 'lin'], ['const', 'cos', 'lin', 'lin'], ['const', 'cos', 'lin', 'wsd', 'wsd']] as LsKind[][])
      expect(() => lsxCut(c4, bad)).toThrow(`the drawing order has each of const, cos, wsd, lin once, got ${bad.join(', ')}`);
    for (const bad of [{ ...c4, lin: [[10, 40], [21, 34]] as const }, { ...c4, cos: [[10, 20]] as const }, { const: [], cos: [], wsd: [], lin: [] }])
      expect(() => lsxCut(bad, ['const', 'cos', 'lin', 'wsd'])).toThrow('the four curves need the same non-empty list of x coordinates');
    // 左边横轴的「1000」（9px，实测宽 21.7）的右端离右边纵轴的「10⁻⁴」（实测宽 21.7）的左端还有 10 以上（实测 14.45）；右边的「1000」离画板的右边还有 3（实测 3.15）
    expect(LSX.LX + LSX.LW + 11 + 10 + 22 + 3).toBeLessThanOrEqual(LSX.RX);
    expect(LSX.RX + LSX.RW + 11 + 3).toBeLessThanOrEqual(LSX.W);
    // 刻度的字框（9px，约高 10.8）在框的下面；横轴的名字比刻度低 12；图例和横轴的名字隔 16 以上，图例的字框离画板的下边还要 2
    expect(LSX.TICK_Y - 9).toBeGreaterThan(LSX.PY + LSX.PH);
    expect(LSX.NAME_Y - LSX.TICK_Y).toBeGreaterThanOrEqual(12);
    expect(LSX.LEGEND_Y - LSX.NAME_Y).toBeGreaterThanOrEqual(16);
    expect(LSX.LEGEND_Y + 2.7 + 2).toBeLessThanOrEqual(LSX.H);
  });

  it('the frames, the grid, the ticks, the titles and the guide at T − D', () => {
    const h = render(1, 2);
    expect(h).toContain('<text class="lsx__title" x="30" y="16">学习率（峰值是 1）</text><text class="lsx__title" x="230" y="16">loss 的期望（对数刻度）</text>');
    expect(h).toContain('<rect class="lsx__frame" x="30" y="22" width="150" height="124"></rect><line class="lsx__grid" x1="30" y1="84" x2="180" y2="84"></line>');
    expect(h).toContain('<rect class="lsx__frame" x="230" y="22" width="156" height="124"></rect><line class="lsx__grid" x1="230" y1="71.6" x2="386" y2="71.6"></line><line class="lsx__grid" x1="230" y1="121.2" x2="386" y2="121.2"></line>');
    expect([...h.matchAll(/class="lsx__ytick" x="([^"]+)" y="([^"]+)" text-anchor="end">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual(['0@27,149', '0.5@27,87', '1@27,25', '1@227,25', '10⁻²@227,74.6', '10⁻⁴@227,124.2']);
    expect([...h.matchAll(/class="lsx__tick" x="([^"]+)" y="([^"]+)" text-anchor="middle">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual([
      '0@30,157',
      '500@105,157',
      '1000@180,157',
      '0@230,157',
      '500@308,157',
      '1000@386,157',
      '步数 t@105,169',
      '步数 t@308,169',
    ]);
    // 虚线在第 T − D 步：衰减 200 步时在第 800 步，500 步时在第 500 步，100 步时在第 900 步，300 步时在第 700 步
    expect(h).toContain('<line class="lsx__guide" x1="150" y1="22" x2="150" y2="146"></line><line class="lsx__guide" x1="354.8" y1="22" x2="354.8" y2="146"></line>');
    expect(render(3, 2)).toContain('<line class="lsx__guide" x1="105" y1="22" x2="105" y2="146"></line><line class="lsx__guide" x1="308" y1="22" x2="308" y2="146"></line>');
    expect(render(0, 0)).toContain('<line class="lsx__guide" x1="165" y1="22" x2="165" y2="146"></line><line class="lsx__guide" x1="370.4" y1="22" x2="370.4" y2="146"></line>');
    expect(render(2, 1)).toContain('<line class="lsx__guide" x1="135" y1="22" x2="135" y2="146"></line><line class="lsx__guide" x1="339.2" y1="22" x2="339.2" y2="146"></line>');
  });

  it('each schedule is one group with its two curves, drawn as const, cos, lin, wsd', () => {
    const L = (k: LsKind, d: number) => lsCurveL(k, d).map(([t, y]) => `${lsxL(t)},${lsxY(y)}`).join(' ');
    const R = (k: LsKind, d: number, s2: number) => lsCurveR(k, d, s2).map(([t, e]) => `${lsxR(t)},${lsxE(e)}`).join(' ');
    const P = (k: LsKind, d: number, s2: number) => lsCurveR(k, d, s2).map(([t, e]) => [lsxR(t), lsxE(e)] as const);
    for (const [di, si] of [[1, 2], [0, 0], [3, 3], [2, 1]]) {
      const d = LS_DECAYS[di];
      const s2 = LS_NOISES[si];
      const groups = (['const', 'cos', 'lin', 'wsd'] as const)
        .map((k) => `<g class="lsx__sched lsx__sched--${k}" data-hl="${k}"><polyline class="lsx__hitline" points="${L(k, d)}"></polyline><polyline class="lsx__curve lsx__curve--${k}" points="${L(k, d)}"></polyline><polyline class="lsx__hitline" points="${R(k, d, s2)}" clip-path="url(#lsx-cut-${k})"></polyline><polyline class="lsx__curve lsx__curve--${k}" points="${R(k, d, s2)}"></polyline></g>`)
        .join('');
      expect(render(di, si)).toContain(`></line>${groups}<g class="lsx__key">`);
      // 右边的热区剪成四块，剪切多边形按画的次序放在最前面，id 带着各自的 key
      const cut = lsxCut({ const: P('const', d, s2), cos: P('cos', d, s2), wsd: P('wsd', d, s2), lin: P('lin', d, s2) }, ['const', 'cos', 'lin', 'wsd']);
      const defs = (['const', 'cos', 'lin', 'wsd'] as const).map((k) => `<clipPath id="lsx-cut-${k}"><polygon points="${cut[k]}"></polygon></clipPath>`).join('');
      expect(render(di, si)).toContain(`"><defs>${defs}</defs><text class="lsx__title"`);
    }
    // 每一档设定、右边每个横坐标上，四块从 0 到 196 首尾相接、不重叠，每条线落在自己那一块里；和后画的线重合的点上那条线没有热区（衰减以前常数和 WSD 重合，归 WSD）
    for (const d of LS_DECAYS)
      for (const s2 of LS_NOISES) {
        const pts = { const: P('const', d, s2), cos: P('cos', d, s2), wsd: P('wsd', d, s2), lin: P('lin', d, s2) };
        const order = ['const', 'cos', 'lin', 'wsd'] as const;
        const cut = lsxCut(pts, order);
        const cell = (k: LsKind) => {
          const q = cut[k].split(' ').map((p) => p.split(',').map(Number));
          expect(q).toHaveLength(2 * 201 + 4);
          expect([q[0][0], q[1][0], q[201][0], q[202][0], q[203][0], q[405][0]]).toEqual([224, 230, 386, 392, 392, 224]);
          return { top: q.slice(1, 202).map(([, y]) => y), bot: q.slice(204, 405).map(([, y]) => y).reverse() };
        };
        const cells = { const: cell('const'), cos: cell('cos'), wsd: cell('wsd'), lin: cell('lin') };
        for (let i = 0; i < 201; i++) {
          const spans = order.map((k) => [cells[k].top[i], cells[k].bot[i]]).filter(([a, b]) => b > a).sort((a, b) => a[0] - b[0]);
          expect([spans[0][0], spans.at(-1)![1]]).toEqual([0, LSX.H]);
          for (let j = 1; j < spans.length; j++) expect(spans[j][0]).toBe(spans[j - 1][1]);
          order.forEach((k, r) => {
            const y = pts[k][i][1];
            const later = order.slice(r + 1).some((j) => pts[j][i][1] === y);
            expect(cells[k].top[i] <= y && y <= cells[k].bot[i], `${k} ${d} ${s2} ${i}`).toBe(true);
            expect(cells[k].top[i] === cells[k].bot[i], `${k} ${d} ${s2} ${i}`).toBe(later);
          });
        }
        // 常数和 WSD 的学习率到第 T − D 步都一样，loss 一直重合到那一步（常数在那里没有热区）；第 1000 步两条线分开了，各有一块
        for (let i = 0; 5 * i <= 1000 - d; i++) expect(pts.const[i][1] === pts.wsd[i][1] && cells.const.top[i] === cells.const.bot[i], `${d} ${s2} ${i}`).toBe(true);
        expect(cells.const.bot[200] - cells.const.top[200], `${d} ${s2}`).toBeGreaterThan(0.5);
      }
    // 几个点：WSD 的第 900 步是 0.5，余弦的终点是 0.1；loss 从 1 出发，线性降到 0 在默认设定下终点是 9.99 × 10⁻⁴
    expect(L('wsd', 200).split(' ')).toContain('165,84');
    expect(L('cos', 200).split(' ').at(-1)).toBe('180,133.6');
    expect(R('lin', 200, 0.02).split(' ')[0]).toBe('230,22');
    expect(R('lin', 200, 0.02).split(' ').at(-1)).toBe(`386,${lsxE(Math.log10(final('lin', 200, 0.02)))}`);
    expect(lsxE(Math.log10(final('lin', 200, 0.02)))).toBe(96.41);
  });

  it('the legend pairs, and each key on one figure group and one readout row', () => {
    const h = render(1, 2);
    expect(h).toContain(
      '<g class="lsx__key"><g class="lsx__pair lsx__pair--const"><line class="lsx__swatch lsx__curve lsx__curve--const" x1="4" y1="186" x2="16" y2="186"></line><text class="lsx__name" x="20" y="189">常数</text></g><g class="lsx__pair lsx__pair--cos"><line class="lsx__swatch lsx__curve lsx__curve--cos" x1="56" y1="186" x2="68" y2="186"></line><text class="lsx__name" x="72" y="189">余弦</text></g><g class="lsx__pair lsx__pair--wsd"><line class="lsx__swatch lsx__curve lsx__curve--wsd" x1="108" y1="186" x2="120" y2="186"></line><text class="lsx__name" x="124" y="189">WSD</text></g><g class="lsx__pair lsx__pair--lin"><line class="lsx__swatch lsx__curve lsx__curve--lin" x1="160" y1="186" x2="172" y2="186"></line><text class="lsx__name" x="176" y="189">线性降到 0</text></g><g class="lsx__pair lsx__pair--guide"><line class="lsx__swatch lsx__guide" x1="250" y1="182" x2="250" y2="190"></line><text class="lsx__name" x="256" y="189">WSD 开始衰减</text></g></g>',
    );
    for (const [di, si] of [[1, 2], [0, 0], [3, 3]]) {
      const r = render(di, si);
      for (const key of LS_KINDS) expect(count(r, new RegExp(`data-hl="${key}"`, 'g'))).toBe(2);
      expect(count(r, /data-hl=/g)).toBe(8);
      expect(count(r, /class="lsx__hitline"/g)).toBe(8);
      expect(count(r, /class="lsx__guide"/g)).toBe(2);
      expect(r).not.toContain('<!--');
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const h = render(1, 2);
    expect(['const-loss', 'cos-loss', 'wsd-loss', 'lin-loss'].map((k) => v(h, k))).toEqual([`1.27${S}⁻²`, `1.44${S}⁻³`, `1.37${S}⁻³`, `9.99${S}⁻⁴`]);
    expect(h).toContain(`<p class="lsx__row-read" data-hl="const">常数：loss <b data-v="const-loss">1.27${S}⁻²</b>（偏差 <b data-v="const-bias">6.10${S}⁻⁵</b>，噪声 <b data-v="const-noise">1.26${S}⁻²</b>），面积 <b data-v="const-area">990.5</b></p>`);
    expect(h).toContain(`<p class="lsx__row-read" data-hl="cos">余弦：loss <b data-v="cos-loss">1.44${S}⁻³</b>（偏差 <b data-v="cos-bias">3.44${S}⁻⁴</b>，噪声 <b data-v="cos-noise">1.10${S}⁻³</b>），面积 <b data-v="cos-area">549.95</b></p>`);
    expect(h).toContain(`<p class="lsx__row-read" data-hl="wsd">WSD：loss <b data-v="wsd-loss">1.37${S}⁻³</b>（偏差 <b data-v="wsd-bias">9.00${S}⁻⁵</b>，噪声 <b data-v="wsd-noise">1.28${S}⁻³</b>），面积 <b data-v="wsd-area">891</b></p>`);
    expect(h).toContain(`<p class="lsx__row-read" data-hl="lin">线性降到 0：loss <b data-v="lin-loss">9.99${S}⁻⁴</b>（偏差 <b data-v="lin-bias">4.18${S}⁻⁴</b>，噪声 <b data-v="lin-noise">5.81${S}⁻⁴</b>），面积 <b data-v="lin-area">501</b></p>`);
    expect([...h.matchAll(/<p class="lsx__row-read" data-hl="(\w+)"/g)].map((m) => m[1])).toEqual(['const', 'cos', 'wsd', 'lin']);
    expect(h).toContain(`aria-label="WSD 最后 200 步衰减、噪声 σ² = 0.02：1000 步以后 loss 的期望，常数是 1.27${S}⁻²、余弦是 1.44${S}⁻³、WSD 是 1.37${S}⁻³、线性降到 0 是 9.99${S}⁻⁴"`);
    expect(h).toContain('<div class="lsx" data-d="200" data-s="0.02">');
    const z = render(0, 0);
    expect(['wsd-loss', 'wsd-noise', 'wsd-area', 'cos-noise'].map((k) => v(z, k))).toEqual([`7.40${S}⁻⁵`, '0', '941', '0']);
    expect(z).toContain('<div class="lsx" data-d="100" data-s="0">');
    expect(render(3, 3)).toContain('<div class="lsx" data-d="500" data-s="0.1">');
    expect(v(render(3, 3), 'wsd-loss')).toBe(`4.24${S}⁻³`);
  });

  it('the explorer starts at a 200-step decay and noise 0.02, with the two slider labels and the note', () => {
    const html = renderToStaticMarkup(<LrScheduleExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="学习率调度：拖动 WSD 的衰减段和梯度噪声，看四种调度的 loss 怎样变">');
    expect(html).toContain(
      '<p class="lsx__note">示意：一个 5 维的二次函数，曲率从 1/2 到 1/512（每个方向是上一个的 1/4，峰值学习率取 1），起点每个方向都是 1；每一步的梯度带零均值的噪声，方差是 σ² 乘上这个方向的曲率。右边是 loss 的期望除以起点的 loss，由均值和方差的递推精确算出，不是随机跑出来的；偏差是均值离最低点的那一部分，噪声是方差的那一部分，面积是学习率曲线下的面积（相当于用峰值学习率走了多少步）。四种调度都先线性预热 20 步（2%），余弦降到峰值的 10%，WSD 在最后 D 步线性降到 0，「线性降到 0」从预热结束起一直线性地降，一共 1000 步。四种调度的先后只在这个设定里成立。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['WSD 的衰减段', '梯度噪声 σ²']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['200\u00a0步（20%）', '0.02']);
    expect(html).toContain('<div class="lsx" data-d="200" data-s="0.02">');
    expect(html).not.toContain('<!--');
  });

  it('LS_PARAMS: the decay and noise sliders, with every step’s format', () => {
    expect(LS_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(LS_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['d', 'WSD 的衰减段', 0, 3, 1],
      ['s', '梯度噪声 σ²', 0, 3, 2],
    ]);
    expect([0, 1, 2, 3].map((i) => LS_PARAMS[0].format(i))).toEqual(['100\u00a0步（10%）', '200\u00a0步（20%）', '300\u00a0步（30%）', '500\u00a0步（50%）']);
    expect([0, 1, 2, 3].map((i) => LS_PARAMS[1].format(i))).toEqual(['0', '0.004', '0.02', '0.1']);
  });
});
