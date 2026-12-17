import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { WeightQuantPlot } from '../../src/components/viz/WeightQuantExplorer';
import {
  awqSearch,
  cholesky,
  effectiveBits,
  fmtSci,
  gptqQuantize,
  groupScales,
  hessian,
  invSpd,
  outputError,
  quantizeRtn,
  roundHalfEven,
  toyActivations,
  toyWeights,
  WQ,
  WQ_C,
  WQ_COL_W,
  WQ_COL_X,
  WQ_R,
  WQ_XMEAN,
  wqHeatH,
  wqHeatW,
  wqRun,
  wqX,
} from '../../src/lib/weight-quantization';

const v = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const upper = (l: number[][]) => l[0].map((_, i) => l.map((row) => row[i]));

describe('weight-quantization toy data and rules', () => {
  it('the toy: 8 × 32 weights with input channel 21 four times larger, 64 tokens with input channel 6 about ten times larger', () => {
    const w = toyWeights();
    expect([w.length, w[0].length]).toEqual([WQ_R, WQ_C]);
    expect(w[0][0]).toBeCloseTo(0.5 * (2 * (0.6180339887498949 % 1) - 1), 15);
    const colMax = (j: number) => Math.max(...w.map((row) => Math.abs(row[j])));
    expect(colMax(WQ_COL_W)).toBeGreaterThan(1.5);
    for (let j = 0; j < WQ_C; j++) if (j !== WQ_COL_W) expect(colMax(j)).toBeLessThan(0.5);
    expect(toyActivations()).toHaveLength(64);
    expect(WQ_XMEAN[WQ_COL_X]).toBeCloseTo(6.021, 3);
    for (let j = 0; j < WQ_C; j++) if (j !== WQ_COL_X) expect(WQ_XMEAN[j]).toBeLessThan(0.9);
  });
  it('rounds half to even like np.round', () => {
    expect([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 2.4, 2.6, -2.6].map(roundHalfEven)).toEqual([0, 2, 2, 0, -2, -2, 2, 3, -3]);
  });
  it('one scale per group: the largest magnitude of the group maps to qmax = 2^(b−1) − 1, and the group must divide the tensor', () => {
    const w = [
      [1, -3, 0.5, 2],
      [0.1, 0.2, -0.4, 0.3],
    ];
    expect(groupScales(w, 3, 2).scale).toEqual([
      [1, 1, 2 / 3, 2 / 3],
      [0.2 / 3, 0.2 / 3, 0.4 / 3, 0.4 / 3],
    ]);
    expect(groupScales(w, 4, 8).qmax).toBe(7);
    expect(groupScales(w, 4, 8).scale[1][3]).toBeCloseTo(3 / 7, 15);
    expect(() => groupScales(w, 4, 3)).toThrow(/does not divide/);
  });
  it('RTN: no weight moves by more than half its step, and the largest of each group lands exactly on ±qmax', () => {
    const w = toyWeights();
    for (const [bits, group] of [[2, 256], [4, 32], [3, 8]] as const) {
      const { scale, qmax } = groupScales(w, bits, group);
      const q = quantizeRtn(w, bits, group);
      const levels = q.flat().map((x, k) => Math.abs(x / scale.flat()[k]));
      for (let k = 0; k < levels.length; k++) {
        expect(Math.abs(w.flat()[k] - q.flat()[k])).toBeLessThanOrEqual(scale.flat()[k] / 2 + 1e-12);
        expect(Math.abs(levels[k] - Math.round(levels[k]))).toBeLessThan(1e-9);
      }
      for (let k = 0; k < levels.length; k += group) expect(Math.max(...levels.slice(k, k + group)), `${bits} ${group} ${k}`).toBeCloseTo(qmax, 9);
    }
    expect(quantizeRtn([[7, 2.5, -2.5, 0.5]], 4, 4)).toEqual([[7, 2, -2, 0]]); // 恰在中间取偶数
    expect(quantizeRtn([[0, 0, 1, -0.5]], 4, 2)[0].slice(0, 2)).toEqual([0, 0]); // 全是 0 的组：scale 取 1，不出 NaN
  });
  it('effective bits: b + 16/g', () => {
    expect(effectiveBits(4, 128)).toBe(4.125);
    expect(effectiveBits(4, 256)).toBe(4.0625);
    expect(effectiveBits(3, 8)).toBe(5);
  });
  it('Cholesky and the inverse of a symmetric positive definite matrix', () => {
    const a = [
      [4, 2, 0.4],
      [2, 3, 0.5],
      [0.4, 0.5, 2],
    ];
    const l = cholesky(a);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) expect(l[i].reduce((s, x, k) => s + x * l[j][k], 0)).toBeCloseTo(a[i][j], 12);
    const ai = invSpd(a);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) expect(ai[i].reduce((s, x, k) => s + x * a[k][j], 0)).toBeCloseTo(i === j ? 1 : 0, 12);
  });
  it('GPTQ with a diagonal H propagates nothing and gives RTN; with the toy activations it lowers the output error', () => {
    const w = toyWeights();
    const diag = Array.from({ length: WQ_C }, (_, i) => Array.from({ length: WQ_C }, (_, j) => (i === j ? 1 + i / 10 : 0)));
    expect(gptqQuantize(w, upper(cholesky(invSpd(diag))), 4, 32)).toEqual(quantizeRtn(w, 4, 32));
    const x = toyActivations();
    const u = upper(cholesky(invSpd(hessian(x))));
    expect(outputError(w, gptqQuantize(w, u, 4, 32), x)).toBeLessThan(outputError(w, quantizeRtn(w, 4, 32), x));
  });
  it('AWQ with only α = 0 in the grid is RTN', () => {
    const w = toyWeights();
    const x = toyActivations();
    const a = awqSearch(w, x, 4, 32, 1);
    expect(a.alpha).toBe(0);
    expect(a.wHat).toEqual(quantizeRtn(w, 4, 32));
    // |x| = 1 everywhere: every α gives the same error, keep the first (0)
    const sign = Array.from({ length: 64 }, (_, t) => Array.from({ length: 32 }, (_, j) => ((t * 32 + j) % 3 === 0 ? -1 : 1)));
    expect(awqSearch(w, sign, 4, 32).alpha).toBe(0);
  });
  it('the readouts are the same as solutions/inference/test_weight_quantization.py', () => {
    const rtn = wqRun(4, 1, 0);
    expect(rtn.mse).toBeCloseTo(2.2849e-3, 7);
    expect(rtn.out).toBeCloseTo(0.1168, 4);
    const gptq = wqRun(4, 1, 1);
    expect(gptq.mse).toBeCloseTo(6.8421e-3, 7);
    expect(gptq.out).toBeCloseTo(0.0396, 4);
    const awq = wqRun(4, 1, 2);
    expect([awq.alpha, Number(awq.sBig!.toFixed(3))]).toEqual([0.45, 2.243]);
    expect(awq.mse).toBeCloseTo(3.0708e-3, 7);
    expect(awq.out).toBeCloseTo(0.0658, 4);
    expect(wqRun(3, 0, 0).out).toBeCloseTo(0.6888, 4);
    expect(wqRun(3, 2, 1).out).toBeCloseTo(0.0485, 4);
  });
  it('more bits never raise the output error, for every method and grouping', () => {
    for (let m = 0; m < 3; m++) {
      for (let g = 0; g < 3; g++) {
        for (let b = 2; b < 8; b++) expect(wqRun(b + 1, g, m).out, `${b} ${g} ${m}`).toBeLessThan(wqRun(b, g, m).out);
      }
    }
  });
  it('scientific readouts', () => {
    expect(fmtSci(2.2849e-3)).toBe('2.28 × 10⁻³');
    expect(fmtSci(0.088718)).toBe('8.87 × 10⁻²');
    expect(fmtSci(9.996e-3)).toBe('1.00 × 10⁻²');
  });
  it('the geometry fits: the heatmaps inside the board, the column labels under the error heatmap', () => {
    expect(wqX(0)).toBe(WQ.X0);
    expect(WQ.X0 + wqHeatW).toBeLessThan(WQ.W - 6);
    expect(WQ.W_Y + wqHeatH).toBeLessThan(WQ.E_TITLE_Y - 8);
    expect(WQ.E_Y + wqHeatH).toBeLessThan(WQ.COL_Y - 8);
    expect(WQ.AXIS_Y).toBeLessThan(WQ.H);
  });
});

describe('WeightQuantPlot', () => {
  it('the default (4 bit, one scale per output channel, RTN): 4.50 bits, 8 scales, 2.28 × 10⁻³ and 11.7%', () => {
    const html = renderToStaticMarkup(<WeightQuantPlot bits={4} group={1} method={0} />);
    expect([v(html, 'eff'), v(html, 'nscale'), v(html, 'g'), v(html, 'mse'), v(html, 'out')]).toEqual(['4.50', '8', '32', '2.28 × 10⁻³', '11.7%']);
    expect(count(html, /class="viz-heat__cell"/g)).toBe(2 * WQ_R * WQ_C);
    expect(count(html, /class="wqx__bar( wqx__bar--big)?"/g)).toBe(WQ_C);
    expect(count(html, /class="wqx__bar wqx__bar--big"/g)).toBe(1);
    expect(count(html, /class="wqx__group"/g)).toBe(8);
    expect(html).toContain('RTN：每个权重直接四舍五入');
    expect(html).toContain('0.25 以上颜色最浓');
    expect(html).not.toContain('最深');
    expect(html).not.toContain('data-hl="gptq"');
    expect(html).not.toContain('<!-- -->');
  });
  it('one element per key in the figure, one readout row per key', () => {
    const html = renderToStaticMarkup(<WeightQuantPlot bits={4} group={1} method={2} />);
    for (const key of ['round', 'scale', 'awq']) expect(count(html, new RegExp(`data-hl="${key}"`, 'g')), key).toBe(2);
    for (const key of ['bits', 'out']) expect(count(html, new RegExp(`data-hl="${key}"`, 'g')), key).toBe(1);
    expect([v(html, 'alpha'), v(html, 's'), v(html, 'mse'), v(html, 'out')]).toEqual(['0.45', '2.24', '3.07 × 10⁻³', '6.6%']);
  });
  it('GPTQ: its own readout row; the weight error goes up and the output error down', () => {
    const html = renderToStaticMarkup(<WeightQuantPlot bits={4} group={1} method={1} />);
    expect(count(html, /data-hl="gptq"/g)).toBe(1);
    expect([v(html, 'mse'), v(html, 'out')]).toEqual(['6.84 × 10⁻³', '4.0%']);
  });
  it('the grouping draws one box for the whole tensor, eight for one per output channel, 32 for groups of 8', () => {
    for (const [group, n, eff, nscale] of [[0, 1, '4.06', '1'], [1, 8, '4.50', '8'], [2, 32, '6.00', '32']] as const) {
      const html = renderToStaticMarkup(<WeightQuantPlot bits={4} group={group} method={0} />);
      expect(count(html, /class="wqx__group"/g), String(group)).toBe(n);
      expect([v(html, 'eff'), v(html, 'nscale')]).toEqual([eff, nscale]);
    }
  });
});
