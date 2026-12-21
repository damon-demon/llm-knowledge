import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RopeScaleExplorer, { RS_PARAMS, ScalePlot } from '../../src/components/viz/RopeScaleExplorer';
import {
  RS_ALPHA,
  RS_BASE,
  RS_BETA,
  RS_D,
  RS_KEYS,
  RS_L,
  RS_METHOD_INIT,
  RS_METHODS,
  RS_S,
  RS_S_INIT,
  RS_SETTING,
  RSX,
  rsOutOfRange,
  rsRatio,
  rsReadouts,
  rsTurns,
  rsxBound,
  rsxH,
  rsxMid,
  rsxX,
  yarnMscale,
  yarnRamp,
} from '../../src/lib/rope-scaling';

const render = (m: number, sIdx: number) => renderToStaticMarkup(<ScalePlot method={m} sIdx={sIdx} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const ratios = (m: number, s: number, set = RS_SETTING) => Array.from({ length: set.d / 2 }, (_, i) => rsRatio(m, i, s, set));
const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, k) => a + k);
const bars = (html: string) => [...html.matchAll(/<rect class="(rpi__bar[^"]*)" data-i="(\d+)" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"/g)];

describe('the setting and the turns r = L/λ', () => {
  it('652 turns on pair 0, ten times fewer every 16 pairs, below 1 from pair 46 and below 32 from pair 21', () => {
    expect([RS_D, RS_BASE, RS_L, RS_ALPHA, RS_BETA]).toEqual([128, 10000, 4096, 1, 32]);
    expect(RS_S).toEqual([2, 4, 8, 16, 32]);
    expect(RS_METHODS).toEqual(['PI', 'NTK-aware', 'YaRN']);
    expect(RS_KEYS).toEqual(['pi', 'ntk', 'yarn']);
    expect(rsTurns(0, 128, 10000, 4096)).toBeCloseTo(4096 / (2 * Math.PI), 10);
    expect(rsTurns(16, 128, 10000, 4096) / rsTurns(0, 128, 10000, 4096)).toBeCloseTo(0.1, 12);
    expect(rsTurns(45, 128, 10000, 4096)).toBeGreaterThan(1);
    expect(rsTurns(46, 128, 10000, 4096)).toBeLessThan(1);
    expect(rsTurns(20, 128, 10000, 4096)).toBeGreaterThan(32);
    expect(rsTurns(21, 128, 10000, 4096)).toBeLessThan(32);
    // d、base、L 各换一次
    expect(rsTurns(0, 64, 10000, 8192)).toBeCloseTo(8192 / (2 * Math.PI), 10);
    expect(rsTurns(1, 4, 100, 2 * Math.PI)).toBeCloseTo(0.1, 12);
    expect(rsTurns(3, 128, 5e5, 4096)).toBeCloseTo((4096 * 5e5 ** (-6 / 128)) / (2 * Math.PI), 10);
    // 守卫的两侧：L 是不到 1 的正数也能过，0 报错
    expect(rsTurns(0, 128, 10000, 0.5)).toBeCloseTo(0.5 / (2 * Math.PI), 12);
    expect(() => rsTurns(0, 128, 10000, 0)).toThrow('the training length L must be positive, got 0');
    expect(() => rsTurns(64, 128, 10000, 4096)).toThrow('ropeTheta: pair index must be in [0, 63], got 64');
    // d 的守卫和 Python 的 _check_d 报一样的错，不带「ropeTheta: 」：2 能过，奇数、0、1.5 报错
    expect(rsTurns(0, 2, 10000, 4096)).toBeCloseTo(4096 / (2 * Math.PI), 12);
    for (const bad of [7, 0, 1.5]) expect(() => rsTurns(0, bad, 10000, 4096)).toThrow(new RegExp(`^d must be a positive even integer, got ${bad}$`));
  });

  it('the YaRN ramp is 0 below α, 1 above β and linear in r between, for any α < β', () => {
    expect(yarnRamp(0.999, 1, 32)).toBe(0);
    expect(yarnRamp(1, 1, 32)).toBe(0);
    expect(yarnRamp(1.031, 1, 32)).toBeCloseTo(0.001, 12);
    expect(yarnRamp(16.5, 1, 32)).toBe(0.5);
    expect(yarnRamp(31.969, 1, 32)).toBeCloseTo(0.999, 12);
    expect(yarnRamp(32, 1, 32)).toBe(1);
    expect(yarnRamp(32.01, 1, 32)).toBe(1);
    expect([yarnRamp(1.5, 2, 10), yarnRamp(6, 2, 10), yarnRamp(11, 2, 10)]).toEqual([0, 0.5, 1]);
    // 斜坡在 r 上线性：第 32 对 r = 6.52，γ = (6.52 − 1)/31 = 0.178；在下标上线性的话是 (32 − 20.94)/(45.03 − 20.94) = 0.459
    const g = (rsTurns(32, 128, 10000, 4096) - 1) / 31;
    expect(g).toBeCloseTo(0.178, 3);
    expect(rsRatio(2, 32, 8)).toBeCloseTo((1 - g) / 8 + g, 12);
    expect(rsRatio(2, 32, 8)).not.toBeCloseTo((1 - 0.459) / 8 + 0.459, 2);
    // 守卫的两侧：α 比 β 小一点也能过，α = β 和 α > β 报错
    expect(yarnRamp(1.25, 1, 1.5)).toBe(0.5);
    expect(() => yarnRamp(5, 32, 1)).toThrow('YaRN needs alpha < beta, got 32 and 1');
    expect(() => yarnRamp(5, 3, 3)).toThrow('YaRN needs alpha < beta, got 3 and 3');
  });
});

describe('the three frequency rules', () => {
  it('PI divides every pair by s; s = 1 changes nothing; s below 1 and bad methods are refused', () => {
    for (const s of [...RS_S, 3]) expect(ratios(0, s)).toEqual(Array(64).fill(1 / s));
    expect(rsRatio(0, 0, 1)).toBe(1);
    expect(() => rsRatio(0, 0, 0.5)).toThrow('the scale s must be at least 1, got 0.5');
    expect(() => rsRatio(0, 0, NaN)).toThrow('the scale s must be at least 1, got NaN');
    // 方法的守卫和 Python 的 figure_readouts 报一样的话：0 到 2 能过，-1、3、1.5 报错
    for (const bad of [-1, 3, 1.5]) expect(() => rsRatio(bad, 0, 8)).toThrow(`method ${bad} out of range`);
    expect(() => rsRatio(0, 64, 8)).toThrow('ropeTheta: pair index must be in [0, 63], got 64');
    // d 的守卫和 Python 的 _check_d 报一样的错，三种方法都一样；d = 3 在 4 以下，NTK-aware 也先报这个
    for (const m of [0, 1, 2]) for (const bad of [7, 3, 0]) expect(() => rsRatio(m, 0, 8, { ...RS_SETTING, d: bad })).toThrow(new RegExp(`^d must be a positive even integer, got ${bad}$`));
  });

  it('NTK-aware keeps pair 0, divides the last pair by exactly s, is geometric in between and equals the base b·s^(d/(d−2))', () => {
    for (const s of RS_S) {
      const r = ratios(1, s);
      expect(r[0]).toBe(1);
      expect(r[63]).toBe(1 / s);
      for (let i = 1; i < 64; i++) expect(r[i] / r[i - 1]).toBeCloseTo(s ** (-2 / 126), 12);
      const b2 = 10000 * s ** (128 / 126);
      for (const i of [1, 30, 62]) expect(r[i]).toBeCloseTo(b2 ** ((-2 * i) / 128) / 10000 ** ((-2 * i) / 128), 12);
      // 只把 base 乘上 s 的话，最后一对是 s^(−63/64)，不是 1/s
      expect((10000 * s) ** (-126 / 128) / 10000 ** (-126 / 128)).not.toBeCloseTo(1 / s, 3);
    }
    const d64 = { ...RS_SETTING, d: 64 };
    expect(rsRatio(1, 31, 8, d64)).toBe(1 / 8);
    expect(rsRatio(1, 1, 8, d64)).toBeCloseTo(8 ** (-2 / 62), 12);
    // base 和 L 不影响 NTK-aware 的比例
    expect(rsRatio(1, 10, 8, { ...RS_SETTING, base: 5e5, L: 8192 })).toBe(rsRatio(1, 10, 8));
    // 守卫的两侧：d = 4 能过（第 0 对不动，第 1 对正好除以 s），d = 2 报错
    expect([0, 1].map((i) => rsRatio(1, i, 8, { ...RS_SETTING, d: 4 }))).toEqual([1, 1 / 8]);
    expect(() => rsRatio(1, 0, 8, { ...RS_SETTING, d: 2 })).toThrow('NTK-aware needs d >= 4, got 2');
  });

  it('YaRN keeps the 21 pairs with r > 32, divides the 18 with r < 1 by s and ramps the 25 between', () => {
    for (const s of RS_S) {
      const r = ratios(2, s);
      expect(r.slice(0, 21)).toEqual(Array(21).fill(1));
      expect(r.slice(46)).toEqual(Array(18).fill(1 / s));
      for (const x of r.slice(21, 46)) {
        expect(x).toBeGreaterThan(1 / s);
        expect(x).toBeLessThan(1);
      }
    }
    expect(rsRatio(2, 32, 8)).toBeCloseTo(0.280778, 6);
    // L、base、d、α、β 各换一次：不动的对和整个除以 s 的对跟着变
    const counts = (set: typeof RS_SETTING) => {
      const r = ratios(2, 8, set);
      return [r.filter((x) => x === 1).length, r.filter((x) => x === 1 / 8).length];
    };
    expect(counts(RS_SETTING)).toEqual([21, 18]);
    expect(counts({ ...RS_SETTING, L: 8192 })).toEqual([26, 14]);
    expect(counts({ ...RS_SETTING, base: 5e5 })).toEqual([15, 32]);
    expect(counts({ ...RS_SETTING, d: 64 })).toEqual([11, 9]);
    expect(counts({ ...RS_SETTING, alpha: 2, beta: 16 })).toEqual([26, 23]);
  });

  it('only NTK-aware sends pairs that never finish a turn past the angles they saw: pairs 46 to 62 at every s', () => {
    for (const s of RS_S) {
      expect(rsOutOfRange(0, s)).toEqual([]);
      expect(rsOutOfRange(1, s)).toEqual(range(46, 62));
      expect(rsOutOfRange(2, s)).toEqual([]);
      // 最后一对 sL·θ′ = L·θ，正好在边上，不算；第 62 对超出
      expect(s * rsRatio(1, 63, s)).toBe(1);
      expect(s * rsRatio(1, 62, s)).toBeGreaterThan(1.01);
    }
    expect(rsOutOfRange(1, 8, { ...RS_SETTING, L: 8192 })).toEqual(range(50, 62));
    expect(rsOutOfRange(1, 8, { ...RS_SETTING, base: 5e5 })).toEqual(range(32, 62));
  });

  it('YaRN’s temperature: √(1/t) = 0.1 ln s + 1 multiplies q and k, its square the logits, and is 1 for s ≤ 1', () => {
    expect(yarnMscale(1)).toBe(1);
    expect(yarnMscale(0.5)).toBe(1);
    expect(yarnMscale(Math.E)).toBeCloseTo(1.1, 12);
    expect(yarnMscale(8)).toBeCloseTo(0.1 * Math.log(8) + 1, 12);
    expect(yarnMscale(8) ** 2).toBeCloseTo(1.459129, 6);
    expect(yarnMscale(40)).toBeCloseTo(1.368888, 6);
    expect(() => yarnMscale(0)).toThrow('the scale s must be positive, got 0');
  });
});

describe('the readouts', () => {
  it('at every method and s', () => {
    const at = (m: number) => RS_S.map((_, k) => rsReadouts(m, k));
    expect(at(0).map((r) => [r.hi, r.lo])).toEqual([
      ['1/2', '1/2'],
      ['1/4', '1/4'],
      ['1/8', '1/8'],
      ['1/16', '1/16'],
      ['1/32', '1/32'],
    ]);
    expect(at(1).map((r) => [r.hi, r.lo])).toEqual(RS_S.map((s) => ['1', `1/${s}`]));
    expect(at(2).map((r) => [r.hi, r.lo])).toEqual(RS_S.map((s) => ['1', `1/${s}`]));
    expect([0, 1, 2].map((m) => at(m).map((r) => [r.keep, r.full, r.mid, r.oob, r.incomplete]))).toEqual([
      Array(5).fill([0, 64, 0, 0, 18]),
      Array(5).fill([1, 1, 62, 17, 18]),
      Array(5).fill([21, 18, 25, 0, 18]),
    ]);
    expect(at(0).map((r) => r.temp)).toEqual(Array(5).fill(null));
    expect(at(1).map((r) => r.temp)).toEqual(Array(5).fill(null));
    expect(at(2).map((r) => r.temp && [r.temp.mscale, r.temp.logit])).toEqual([
      ['1.069', '1.143'],
      ['1.139', '1.296'],
      ['1.208', '1.459'],
      ['1.277', '1.631'],
      ['1.347', '1.813'],
    ]);
    expect(() => rsReadouts(0, 5)).toThrow('scale index 5 out of range');
  });

  it('no readout or tick label sits near a rounding midpoint', () => {
    let worst = 1;
    const check = (x: number, digits: number) => {
      const f = Math.abs(((x * 10 ** digits) % 1) - 0.5);
      worst = Math.min(worst, f);
      expect(f).toBeGreaterThan(1e-3);
    };
    for (const s of RS_S) {
      check(yarnMscale(s), 3);
      check(yarnMscale(s) ** 2, 3);
    }
    for (const i of [0, 16, 32, 48, 63]) {
      const r = rsTurns(i, 128, 10000, 4096);
      check(r, 2 - Math.floor(Math.log10(r)));
    }
    // 最近的一个离中点 0.023 个末位（s = 4 时的 1/t = 1.29648）
    expect(worst).toBeGreaterThan(0.02);
  });
});

describe('ScalePlot', () => {
  it('64 bars hanging from ×1 with heights from rsxH, the warning bars only under NTK-aware, and the method’s key on them', () => {
    const pi = render(0, 2);
    expect(bars(pi).map((m) => m[1])).toEqual(Array(64).fill('rpi__bar'));
    expect(bars(pi).map((m) => Number(m[6]))).toEqual(Array(64).fill(66));
    expect(bars(pi).map((m) => [Number(m[2]), Number(m[3]), Number(m[4]), Number(m[5])])).toEqual(range(0, 63).map((i) => [i, rsxX(i), RSX.Y0, RSX.BAR]));
    expect(count(pi, /data-hl="pi"/g)).toBe(2);
    expect(count(pi, /data-hl="(ntk|yarn)"/g)).toBe(0);
    const ntk = render(1, 2);
    expect(bars(ntk).map((m) => Number(m[6]))).toEqual(range(0, 63).map((i) => rsxH(rsRatio(1, i, 8))));
    expect(bars(ntk).map((m) => Number(m[6])).slice(0, 2)).toEqual([0, 1.05]);
    expect(Number(bars(ntk)[63][6])).toBe(66);
    expect(bars(ntk).filter((m) => m[1] === 'rpi__bar rpi__bar--oob').map((m) => Number(m[2]))).toEqual(range(46, 62));
    expect(count(ntk, /data-hl="ntk"/g)).toBe(2);
    const yarn = render(2, 4);
    expect(bars(yarn).map((m) => Number(m[6])).slice(0, 21)).toEqual(Array(21).fill(0));
    expect(bars(yarn).map((m) => Number(m[6])).slice(46)).toEqual(Array(18).fill(110));
    expect(Number(bars(yarn)[32][6])).toBe(rsxH(rsRatio(2, 32, 32)));
    expect(count(yarn, /rpi__bar--oob/g)).toBe(1);
    expect(count(yarn, /data-hl="yarn"/g)).toBe(2);
    expect(count(yarn, /class="rpi__hit"/g)).toBe(1);
    expect(yarn).toContain('data-method="2" data-s="32"');
  });

  it('the ramp bounds, the scale and pair ticks, the r row and the legend', () => {
    const html = render(2, 2);
    const hi = rsxMid(rsxBound(32));
    const lo = rsxMid(rsxBound(1));
    expect([hi, lo]).toEqual([157.51, 282.74]);
    expect(count(html, /data-hl="ramp"/g)).toBe(1);
    expect(html).toContain(`<line class="rpi__hitline" x1="${hi}" y1="15" x2="${hi}" y2="134"></line><line class="rpi__bound" x1="${hi}" y1="15" x2="${hi}" y2="134"></line><text class="rpi__blabel" x="${hi}" y="12" text-anchor="middle">r = β = 32</text>`);
    expect(html).toContain(`<line class="rpi__hitline" x1="${lo}" y1="15" x2="${lo}" y2="134"></line><line class="rpi__bound" x1="${lo}" y1="15" x2="${lo}" y2="134"></line><text class="rpi__blabel" x="${lo}" y="12" text-anchor="middle">r = α = 1</text>`);
    const yt = [...html.matchAll(/class="(rpi__ytick[^"]*)" x="42" y="([\d.]+)" text-anchor="end">([^<]*)</g)];
    expect(yt.map((m) => [m[3], Number(m[2])])).toEqual([
      ['×1', 27],
      ['×1/2', 49],
      ['×1/4', 71],
      ['×1/8', 93],
      ['×1/16', 115],
      ['×1/32', 137],
    ]);
    expect(yt.filter((m) => m[1] === 'rpi__ytick rpi__ytick--s').map((m) => m[3])).toEqual(['×1/8']);
    expect(render(0, 4)).toMatch(/class="rpi__ytick rpi__ytick--s" x="42" y="137" text-anchor="end">×1\/32</);
    const ticks = [...html.matchAll(/class="rpi__tick" x="([\d.]+)" y="(\d+)" text-anchor="middle">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])]);
    expect(ticks).toEqual(
      [0, 16, 32, 48, 63].flatMap((i, k) => [
        [String(i), rsxMid(i), 151],
        [['652', '65.2', '6.52', '0.652', '0.0753'][k], rsxMid(i), 165],
      ]),
    );
    expect(html).toContain('<text class="rpi__rowname" x="36" y="151" text-anchor="end">第 i 对</text><text class="rpi__rowname" x="36" y="165" text-anchor="end">rᵢ</text>');
    // 图例：主色的色块挨着「第 i 对的 θ′ᵢ/θᵢ」，警示色的挨着「转不满一圈…」
    expect(html).toContain('<rect class="rpi__swatch rpi__bar" x="4" y="174" width="10" height="8"></rect><text class="rpi__name" x="18" y="182">第 i 对的 θ′ᵢ/θᵢ</text>');
    expect(html).toContain('<rect class="rpi__swatch rpi__bar--oob" x="130" y="174" width="10" height="8"></rect><text class="rpi__name" x="144" y="182">转不满一圈、到 sL 时超出见过的角度</text>');
  });

  it('the readout rows carry their keys and the numbers', () => {
    const yarn = render(2, 2);
    expect(['hi', 'lo', 'keep', 'full', 'mid', 'oob', 'temp', 'logit'].map((k) => v(yarn, k))).toEqual(['1', '1/8', '21\u00a0对', '18\u00a0对', '25\u00a0对', '0\u00a0对', '1.208', '1.459']);
    expect(yarn).toContain('<p class="rpi__row-read" data-hl="yarn">YaRN：最高频的第 0 对乘上 <b data-v="hi">1</b>，最低频的第 63 对乘上 <b data-v="lo">1/8</b></p>');
    expect(yarn).toContain('<p class="rpi__row-read">频率不变的 <b data-v="keep">21\u00a0对</b>，整个除以 s 的 <b data-v="full">18\u00a0对</b>，介于两者之间的 <b data-v="mid">25\u00a0对</b></p>');
    expect(yarn).toContain('<p class="rpi__row-read">在 L 内转不满一圈的 18 对里，有 <b data-v="oob">0\u00a0对</b>到长度 sL 时转过训练时没见过的角度</p>');
    expect(yarn).toContain('<p class="rpi__row-read" data-hl="temp">注意力的温度：q、k 各乘上 √(1/t) = 0.1 ln s + 1 = <b data-v="temp">1.208</b>，logits 乘上 1/t = <b data-v="logit">1.459</b></p>');
    const ntk = render(1, 0);
    expect(['hi', 'lo', 'keep', 'full', 'mid', 'oob', 'temp', 'logit'].map((k) => v(ntk, k))).toEqual(['1', '1/2', '1\u00a0对', '1\u00a0对', '62\u00a0对', '17\u00a0对', '不改', undefined]);
    expect(ntk).toContain('<p class="rpi__row-read" data-hl="ntk">NTK-aware：最高频的第 0 对');
    expect(ntk).toContain('<p class="rpi__row-read" data-hl="temp">注意力的温度：<b data-v="temp">不改</b></p>');
    const pi = render(0, 0);
    expect(['hi', 'lo', 'keep', 'full', 'mid', 'oob', 'temp'].map((k) => v(pi, k))).toEqual(['1/2', '1/2', '0\u00a0对', '64\u00a0对', '0\u00a0对', '0\u00a0对', '不改']);
    expect(pi).toContain('<p class="rpi__row-read" data-hl="pi">PI：');
  });

  it('the geometry: 64 slots from x = 46, ×1/32 at the bottom, the rows and names apart, everything inside the board', () => {
    expect([rsxX(0), rsxX(1), rsxX(63)]).toEqual([46.9, 52.1, 374.5]);
    expect(rsxX(63) + RSX.BAR).toBeLessThan(RSX.W);
    expect([rsxMid(0), rsxMid(63)]).toEqual([48.6, 376.2]);
    // 最右边的刻度「0.0753」（9px 的等宽字约 33 宽）居中在最后一格上，也不出画板
    expect(rsxMid(63) + 17).toBeLessThan(RSX.W - 1.5);
    expect([rsxH(1), rsxH(0.5), rsxH(1 / 8), rsxH(1 / 32)]).toEqual([0, 22, 66, 110]);
    expect(RSX.Y0 + RSX.OCTS * RSX.OCT).toBe(134);
    // 第 i 对那一行在 ×1/32 的字（基线 137）下面，r 那一行、图例各隔开一行字
    expect(RSX.I_Y - 10).toBeGreaterThan(RSX.Y0 + RSX.OCTS * RSX.OCT + 3 + 3);
    expect(RSX.R_Y - RSX.I_Y).toBeGreaterThanOrEqual(13);
    expect(RSX.LEGEND_Y - RSX.R_Y).toBeGreaterThanOrEqual(13);
    expect(RSX.LEGEND_Y + 3).toBeLessThan(RSX.H);
    // 行名右对齐在 NAME_X，和第 0 对的刻度（居中在 rsxMid(0)、「652」约 17 宽）隔开
    expect(RSX.NAME_X).toBeLessThan(rsxMid(0) - 9);
    expect(rsxBound(32)).toBeCloseTo(20.944, 3);
    expect(rsxBound(1)).toBeCloseTo(45.027, 3);
    expect(rsxBound(1, { ...RS_SETTING, L: 8192 })).toBeCloseTo(45.027 + (64 * Math.log(2)) / Math.log(10000), 3);
    // 守卫的两侧：第 0 到 63 对能过（上面），-1、64、1.5 报错
    for (const bad of [-1, 64, 1.5]) expect(() => rsxX(bad)).toThrow(`pair ${bad} out of range`);
    expect(() => rsxH(0)).toThrow('a ratio in (0, 1], got 0');
    expect(() => rsxH(2)).toThrow('a ratio in (0, 1], got 2');
    expect(() => rsxBound(0)).toThrow('a positive number of turns, got 0');
  });

  it('the explorer starts at PI and s = 8, with the two slider labels', () => {
    const html = renderToStaticMarkup(<RopeScaleExplorer />);
    expect([RS_METHOD_INIT, RS_S_INIT]).toEqual([0, 2]);
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['方法', '倍数 s']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['PI', '8']);
    expect(html).toContain('data-method="0" data-s="8"');
    expect(['hi', 'lo', 'keep', 'full', 'mid', 'oob', 'temp'].map((k) => v(html, k))).toEqual(['1/8', '1/8', '0\u00a0对', '64\u00a0对', '0\u00a0对', '0\u00a0对', '不改']);
    expect(html).toContain('数都按这个设定精确算出，不是测出来的效果。');
    expect(html).toContain('α、β 是 YaRN 论文给 Llama 系列的值');
    expect(html).not.toContain('<!--');
  });

  it('RS_PARAMS: the method slider runs PI, NTK-aware, YaRN and the scale slider 2 to 32, with every step’s format', () => {
    expect(RS_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(RS_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([['m', '方法', 0, 2, 0], ['s', '倍数 s', 0, 4, 2]]);
    expect([0, 1, 2].map((i) => RS_PARAMS[0].format(i))).toEqual(['PI', 'NTK-aware', 'YaRN']);
    expect([0, 1, 2, 3, 4].map((i) => RS_PARAMS[1].format(i))).toEqual(['2', '4', '8', '16', '32']);
    // 两个档位的守卫：两端能过，出了两端报错
    for (const m of [0, 2]) expect(rsReadouts(m, 0).hi).toBeTypeOf('string');
    expect(rsReadouts(0, 4).hi).toBe('1/32');
    expect(() => rsRatio(-1, 0, 8)).toThrow('method -1 out of range');
    // 档位的守卫和 Python 的 figure_readouts 一样只收 0 到 4 的整数：-1、1.5 报错（5 在上面）
    for (const bad of [-1, 1.5]) expect(() => rsReadouts(0, bad)).toThrow(`scale index ${bad} out of range`);
  });
});

// D230：评审 13a Task 1 的重要问题 2——aria-label、整段说明、类名、命中矩形和网格、第三行读数、rsxBound 和 rsOutOfRange 的参数
const NOTE =
  '设定：每个注意力头 d = 128 维、64 对，base b = 10⁴，训练长度 L = 4096，要扩到 sL。柱子是第 i 对的角频率改成了原来的几倍（θ′ᵢ/θᵢ，往下每一格再乘上 1/2）。PI 把位置 m 换成 m/s，等于每一对的频率都除以 s；NTK-aware 把 base 换成 b 乘上 s 的 d/(d − 2) 次方，最高频的一对不动、最低频的一对正好除以 s；YaRN 按 rᵢ = L/λᵢ 分段（rᵢ 是第 i 对在训练长度里转的圈数，λᵢ = 2π/θᵢ 是它的波长），两条虚线是它的斜坡的两端：rᵢ > β = 32 的对不动，rᵢ < α = 1 的对除以 s，中间按 rᵢ 线性过渡（α、β 是 YaRN 论文给 Llama 系列的值，论文说要按模型调）。警示色的柱子在 L 内转不满一圈，到长度 sL 时角度 sL·θ′ᵢ 又超过了训练时最大的 L·θᵢ。数都按这个设定精确算出，不是测出来的效果。';
const ariaOf = (html: string) => /<svg class="viz-svg"[^>]* aria-label="([^"]*)"/.exec(html)?.[1];

describe('D230: what the markup says, whole', () => {
  it('the board’s aria-label, whole, for each method (hi and lo, keep and oob each in their own place, with the A1 qualifiers)', () => {
    const tail = '在 L 内转不满一圈、到长度 sL 时转过训练时没见过的角度的';
    expect(ariaOf(render(0, 2))).toBe(`PI、s = 8：最高频的一对乘上 1/8，最低频的一对乘上 1/8；不动的 0 对，除以 s 的 64 对，${tail} 0 对`);
    expect(ariaOf(render(1, 2))).toBe(`NTK-aware、s = 8：最高频的一对乘上 1，最低频的一对乘上 1/8；不动的 1 对，除以 s 的 1 对，${tail} 17 对`);
    expect(ariaOf(render(1, 4))).toBe(`NTK-aware、s = 32：最高频的一对乘上 1，最低频的一对乘上 1/32；不动的 1 对，除以 s 的 1 对，${tail} 17 对`);
    expect(ariaOf(render(2, 2))).toBe(`YaRN、s = 8：最高频的一对乘上 1，最低频的一对乘上 1/8；不动的 21 对，除以 s 的 18 对，${tail} 0 对`);
    // 标签和下面的读数是同一组数
    const ntk = render(1, 2);
    expect(ntk).toContain('不动的 1 对，除以 s 的 1 对，');
    expect(v(ntk, 'keep')).toBe('1\u00a0对');
    expect(v(ntk, 'full')).toBe('1\u00a0对');
    expect(v(ntk, 'oob')).toBe('17\u00a0对');
  });

  it('the explorer’s own label, and the note whole (every clause, A2’s 「论文说要按模型调」 included)', () => {
    const html = renderToStaticMarkup(<RopeScaleExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="三种 RoPE 插值怎样改每一对维度的频率：拖动方法和倍数 s，看 64 对维度各自的 θ′ᵢ/θᵢ、YaRN 的斜坡的两端和读数">');
    // React 把 > 和 < 写成 &gt; 和 &lt;
    expect(/<p class="rpi__note">([^<]*)<\/p>/.exec(html)?.[1].replaceAll('&gt;', '>').replaceAll('&lt;', '<')).toBe(NOTE);
    expect(NOTE.endsWith('（α、β 是 YaRN 论文给 Llama 系列的值，论文说要按模型调）。警示色的柱子在 L 内转不满一圈，到长度 sL 时角度 sL·θ′ᵢ 又超过了训练时最大的 L·θᵢ。数都按这个设定精确算出，不是测出来的效果。')).toBe(true);
  });

  it('the classes the CSS and the E2E use occur the right number of times', () => {
    const html = renderToStaticMarkup(<RopeScaleExplorer />);
    const once = ['rpi__bars', 'rpi__ramp', 'rpi__key', 'rpi__read', 'rpi__note', 'rpi__hit'];
    for (const c of once) expect([c, count(html, new RegExp(`class="${c}"`, 'g'))]).toEqual([c, 1]);
    expect(count(html, /class="rpi"/g)).toBe(1);
    expect(count(html, /class="rpi__hitline"/g)).toBe(2);
    expect(count(html, /class="rpi__bound"/g)).toBe(2);
    expect(count(html, /class="rpi__blabel"/g)).toBe(2);
    expect(count(html, /class="rpi__grid"/g)).toBe(6);
    expect(count(html, /class="rpi__row-read"/g)).toBe(4);
    expect(count(html, /class="rpi__rowname"/g)).toBe(2);
    expect(count(html, /class="rpi__tick"/g)).toBe(10);
    expect(count(html, /class="rpi__name"/g)).toBe(2);
    expect(count(html, /class="rpi__swatch rpi__bar/g)).toBe(2);
    expect(count(html, /class="rpi__bar( rpi__bar--oob)?" data-i=/g)).toBe(64);
    // 联动 key：柱子那一组、斜坡那一组、第一行读数、温度那一行
    expect(html).toContain('<g class="rpi__bars" data-hl="pi">');
    expect(html).toContain('<g class="rpi__ramp" data-hl="ramp">');
    expect(html).toContain('<p class="rpi__row-read" data-hl="pi">');
    expect(html).toContain('<p class="rpi__row-read" data-hl="temp">');
    expect(html).toContain('<div class="rpi__read">');
  });

  it('the hit rectangle covers the 64 slots and the 5 octaves exactly, and the 6 grid lines span the same width at every octave', () => {
    const html = render(1, 2);
    const hit = /<rect class="rpi__hit" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"><\/rect>/.exec(html)!;
    expect(hit.slice(1).map(Number)).toEqual([RSX.X0, RSX.Y0, 64 * RSX.SLOT, 5 * RSX.OCT]);
    expect(hit.slice(1).map(Number)).toEqual([46, 24, 332.8, 110]);
    const grid = [...html.matchAll(/<line class="rpi__grid" x1="([\d.]+)" y1="([\d.]+)" x2="([\d.]+)" y2="([\d.]+)"><\/line>/g)].map((m) => m.slice(1).map(Number));
    expect(grid).toEqual(range(0, 5).map((k) => [46, 24 + 22 * k, 378.8, 24 + 22 * k]));
    // 命中矩形在柱子的前面（先画），盖住柱子的整个范围
    expect(html.indexOf('class="rpi__hit"')).toBeLessThan(html.indexOf('class="rpi__bar"'));
    expect(RSX.X0 + 64 * RSX.SLOT).toBeGreaterThan(rsxX(63) + RSX.BAR);
    expect(RSX.Y0 + 5 * RSX.OCT).toBeGreaterThanOrEqual(RSX.Y0 + Number(bars(render(0, 4))[0][6]));
  });

  it('readout sentence 3 says the pairs that never finish a turn (18) and the ones past the seen angles (17) apart under NTK-aware, where full is 1', () => {
    expect(render(1, 2)).toContain('<p class="rpi__row-read">在 L 内转不满一圈的 18 对里，有 <b data-v="oob">17\u00a0对</b>到长度 sL 时转过训练时没见过的角度</p>');
    expect(render(1, 0)).toContain('<p class="rpi__row-read">在 L 内转不满一圈的 18 对里，有 <b data-v="oob">17\u00a0对</b>到长度 sL 时转过训练时没见过的角度</p>');
    expect(render(0, 2)).toContain('<p class="rpi__row-read">在 L 内转不满一圈的 18 对里，有 <b data-v="oob">0\u00a0对</b>到长度 sL 时转过训练时没见过的角度</p>');
    // 第 2 行的「整个除以 s」是 full（NTK-aware 里是 1），不是第 3 行的 18
    expect(render(1, 2)).toContain('，整个除以 s 的 <b data-v="full">1\u00a0对</b>，');
  });

  it('rsxBound follows d and base: i = (d/2)·ln(L/(2πr))/ln b', () => {
    const at = (r: number, d: number, base: number, L = 4096) => (d / 2) * (Math.log(L / (2 * Math.PI * r)) / Math.log(base));
    expect(rsxBound(1, { ...RS_SETTING, base: 5e5 })).toBeCloseTo((64 * Math.log(4096 / (2 * Math.PI))) / Math.log(5e5), 12);
    expect(rsxBound(1, { ...RS_SETTING, d: 64 })).toBeCloseTo(at(1, 64, 10000), 12);
    expect(rsxBound(32, { ...RS_SETTING, d: 64, base: 5e5 })).toBeCloseTo(at(32, 64, 5e5), 12);
    expect(rsxBound(1, { ...RS_SETTING, d: 64, base: 5e5 })).toBeCloseTo((32 * Math.log(4096 / (2 * Math.PI))) / Math.log(5e5), 12);
    // 反过来：下标取在边界上，rsTurns 回到 r
    for (const set of [RS_SETTING, { ...RS_SETTING, d: 64 }, { ...RS_SETTING, base: 5e5 }, { ...RS_SETTING, d: 64, base: 5e5, L: 8192 }]) {
      const i = rsxBound(7, set);
      expect(set.L / ((2 * Math.PI) / set.base ** (-(2 * i) / set.d))).toBeCloseTo(7, 9);
    }
  });

  it('rsOutOfRange: r = 1 exactly is not “less than one turn”, d = 64 runs over 32 pairs, and a ratio just past 1 is still out of range', () => {
    // L = 2π：第 0 对正好转 1 圈（r = 1），其余都不到 1 圈
    const set = { ...RS_SETTING, L: 2 * Math.PI };
    expect(rsTurns(0, 128, 10000, 2 * Math.PI)).toBe(1);
    expect(rsTurns(1, 128, 10000, 2 * Math.PI)).toBeLessThan(1);
    expect(rsOutOfRange(1, 8, set)).toEqual(range(1, 62));
    expect(rsOutOfRange(0, 8, set)).toEqual([]);
    // d = 64：只有 32 对，循环到 31 为止（到 64 的话 ropeTheta 会报错）；L = 4096、base = 10⁴ 时 r < 1 从第 23 对起
    const d64 = { ...RS_SETTING, d: 64 };
    expect(rsTurns(22, 64, 10000, 4096)).toBeGreaterThan(1);
    expect(rsTurns(23, 64, 10000, 4096)).toBeLessThan(1);
    expect(rsOutOfRange(1, 8, d64)).toEqual(range(23, 30));
    expect(rsOutOfRange(0, 8, d64)).toEqual([]);
    expect(rsOutOfRange(2, 8, d64)).toEqual([]);
    // 余地很小的真超出也算：第 1 对 r ≈ 0.8，α 比它小 1e-6，斜坡 γ ≈ 3e-8，s·θ′/θ − 1 = γ(s − 1) ≈ 3e-8
    const tiny = { d: 4, base: 100, L: 50, alpha: rsTurns(1, 4, 100, 50) - 1e-6, beta: 32 };
    expect(rsTurns(1, 4, 100, 50)).toBeLessThan(1);
    const g = yarnRamp(rsTurns(1, 4, 100, 50), tiny.alpha, tiny.beta);
    expect(g).toBeGreaterThan(1e-8);
    expect(g).toBeLessThan(1e-7);
    expect(2 * rsRatio(2, 1, 2, tiny) - 1).toBeGreaterThan(1e-8);
    expect(rsOutOfRange(2, 2, tiny)).toEqual([1]);
    // 1e-12 的余地：s·(1/s) 在双精度里从不超过 1（对 5e7 个随机 s 和 2 到 199 的整数都试过），所以 PI 和 YaRN 里 r < α 的对永远不会因为末位误差进来，
    // 把 1e-12 改成 0 没有任何输入能分出来；下面的 s 把常见的非 2 的幂都过一遍，并核对乘积确实不超过 1
    for (const s of [3, 5, 6, 7, 10, 12, 49, 98, 1.1, 2.5, 33]) {
      expect(s * (1 / s)).toBeLessThanOrEqual(1);
      expect(rsOutOfRange(0, s)).toEqual([]);
      expect(rsOutOfRange(2, s)).toEqual([]);
    }
  });
});
