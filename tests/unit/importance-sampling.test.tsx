import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { ImportancePlot } from '../../src/components/viz/ImportanceExplorer';
import {
  IMP_C,
  IMP_PI,
  IMP_Q,
  IMP_S,
  IMPX,
  impChi2,
  impCurves,
  impCX,
  impFmt,
  impHorizonPaths,
  impLog10Second,
  impLY,
  impMse,
  impMu,
  impOrdinary,
  impProdLog10,
  impProdText,
  impRatioText,
  impRY,
  impTHalf,
  impTruncated,
  impTX,
  impWeighted,
  impCounts,
} from '../../src/lib/importance-sampling';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const Cs = Array.from({ length: Math.round((IMP_C.MAX - IMP_C.MIN) / IMP_C.STEP) + 1 }, (_, i) => +(IMP_C.MIN + i * IMP_C.STEP).toFixed(2));

describe('one step', () => {
  it('μ moves from π to q, and χ² = Σ π²/μ − 1 = Σ (π − μ)²/μ', () => {
    expect(impMu(0)).toEqual(IMP_PI);
    impMu(1).forEach((m, a) => expect(m).toBeCloseTo(IMP_Q[a], 12));
    expect(impChi2(IMP_PI, impMu(0))).toBe(0);
    expect(impChi2(IMP_PI, impMu(1))).toBeCloseTo(1.12, 12);
    expect(impChi2(IMP_PI, impMu(0.5))).toBeCloseTo(0.7 / 3, 12);
    for (const s of IMP_S) {
      const mu = impMu(s);
      expect(impChi2(IMP_PI, mu)).toBeCloseTo(IMP_PI.reduce((t, p, a) => t + (p - mu[a]) ** 2 / mu[a], 0), 12);
    }
  });

  it('ordinary importance sampling has expectation E_π[R] = 0.6 for every s, and its variance grows with the shift', () => {
    for (const s of IMP_S) expect(impOrdinary(impMu(s)).mean).toBeCloseTo(0.6, 12);
    expect(impOrdinary(impMu(0)).variance).toBeCloseTo(0.24, 12);
    expect(impOrdinary(impMu(0.5)).variance).toBeCloseTo(0.54, 12);
    expect(impOrdinary(impMu(1)).variance).toBeCloseTo(1.44, 12);
    for (let i = 1; i < IMP_S.length; i++) expect(impOrdinary(impMu(IMP_S[i])).variance).toBeGreaterThan(impOrdinary(impMu(IMP_S[i - 1])).variance);
  });

  it('truncation only cuts the weights above C: below the largest ρ it is biased downwards, above it equals the ordinary estimate', () => {
    const mu = impMu(0.5);
    const t1 = impTruncated(mu, 1);
    expect(t1.mean).toBeCloseTo(0.4, 12);
    expect(t1.bias).toBeCloseTo(-0.2, 12);
    expect(t1.variance).toBeCloseTo(0.24, 12);
    const t12 = impTruncated(mu, 1.2);
    expect(t12.mean).toBeCloseTo(0.48, 12);
    expect(t12.variance).toBeCloseTo(0.3456, 12);
    for (const C of [1.5, 3]) {
      expect(impTruncated(mu, C).bias).toBeCloseTo(0, 12);
      expect(impTruncated(mu, C).variance).toBeCloseTo(0.54, 12);
    }
    // y₁ 的 ρ = 1/3 < C，不受影响：把 reward 换成只有 y₁ 对，截到 1 也对 E_π[R] 无偏
    expect(impTruncated(mu, 1, IMP_PI, [1, 0, 0]).bias).toBeCloseTo(0, 12);
    for (const s of IMP_S)
      for (const C of Cs) {
        const t = impTruncated(impMu(s), C);
        expect(t.bias).toBeLessThanOrEqual(1e-12);
        expect(t.variance).toBeLessThanOrEqual(impOrdinary(impMu(s)).variance + 1e-12);
      }
  });

  it('the weighted (self-normalised) estimate is biased but its bias shrinks with N, and with ten samples its mean squared error is below the ordinary one', () => {
    expect(impCounts(10, 3)).toHaveLength(66);
    const mu = impMu(0.5);
    expect(impWeighted(mu, 1).mean).toBeCloseTo(0.4, 12); // 一个样本时就是 R 本身，期望是 E_μ[R]
    expect(impWeighted(mu, 2).mean).toBeCloseTo(0.500364, 6);
    const w = impWeighted(mu);
    expect(w.mean).toBeCloseTo(0.583169, 6);
    expect(w.mse).toBeCloseTo(0.02858, 5);
    const bias = [1, 2, 5, 10, 20].map((N) => Math.abs(impWeighted(mu, N).bias));
    for (let i = 1; i < bias.length; i++) expect(bias[i]).toBeLessThan(bias[i - 1]);
    expect(impWeighted(impMu(0)).bias).toBeCloseTo(0, 12);
    expect(impWeighted(impMu(0)).mse).toBeCloseTo(0.024, 12);
    for (const s of IMP_S.slice(1)) expect(impWeighted(impMu(s)).mse).toBeLessThan(impOrdinary(impMu(s)).variance / 10);
  });

  it('with N = 10 samples the mean squared error has its minimum at an inner C: bias² falls and variance rises with C', () => {
    const best = (s: number) => Cs.reduce((b, C) => (impMse(impMu(s), C).mse < impMse(impMu(s), b).mse ? C : b), Cs[0]);
    expect(best(1)).toBe(2.15);
    expect(impMse(impMu(1), 2.15).mse.toFixed(5)).toBe('0.10286');
    for (const s of IMP_S.slice(1, 8)) expect(best(s), String(s)).toBe(1);
    expect(best(0.2)).toBe(1.05);
    expect(best(0.5)).toBe(1.3);
    expect(impMse(impMu(0.5), 1.3).mse).toBeCloseTo(0.04696, 12);
    for (const s of IMP_S)
      for (let i = 1; i < Cs.length; i++) {
        expect(impMse(impMu(s), Cs[i]).bias2).toBeLessThanOrEqual(impMse(impMu(s), Cs[i - 1]).bias2 + 1e-12);
        expect(impMse(impMu(s), Cs[i]).variance).toBeGreaterThanOrEqual(impMse(impMu(s), Cs[i - 1]).variance - 1e-12);
      }
  });
});

describe('T steps', () => {
  it('the second moment of the product is (1 + χ²)^T, so the variance is (1 + χ²)^T − 1 and the effective-sample ratio its inverse', () => {
    const c = impChi2(IMP_PI, impMu(0.05));
    expect(impLog10Second(c, 1000)).toBeCloseTo(1000 * Math.log10(1 + c), 10);
    expect(impProdLog10(c, 1)).toBeCloseTo(Math.log10(c), 12);
    expect(impProdText(c, 1000)).toBe('54.4');
    expect(impRatioText(c, 1000)).toBe('1.8%');
    expect(impTHalf(c)).toBeCloseTo(Math.log(2) / Math.log(1 + c), 12);
    expect(impFmt(impTHalf(c), 1)).toBe('172.6');
    expect(impProdText(impChi2(IMP_PI, impMu(0.02)), 1000)).toBe('1.01');
    expect(impRatioText(impChi2(IMP_PI, impMu(0.02)), 1000)).toBe('49.6%');
    expect(impProdText(impChi2(IMP_PI, impMu(0.07)), 1000)).toBe('1750');
  });

  it('writes huge and tiny values from their logarithms instead of overflowing', () => {
    const c = impChi2(IMP_PI, impMu(1));
    expect((1 + c) ** 1000).toBe(Infinity);
    expect(impProdText(c, 1000)).toBe('2.2×10³²⁶');
    expect(impRatioText(c, 1000)).toBe('4.6×10⁻³²⁷');
    expect(impProdText(impChi2(IMP_PI, impMu(0.1)), 1000)).toBe('1.4×10⁶');
    // 尾数四舍五入到 10.0 时进一位
    expect(impProdText(10 ** (5.99999 / 1000) - 1, 1000)).toBe('1.0×10⁶');
    expect(impRatioText(10 ** (2.99999 / 1000) - 1, 1000)).toBe('1.0×10⁻³');
    expect(impProdText(0, 1000)).toBe('0');
    expect(impRatioText(0, 1000)).toBe('100.0%');
    expect(impTHalf(0)).toBe(Infinity);
    expect(impProdLog10(0, 1000)).toBe(-Infinity);
  });
});

describe('the figure', () => {
  it('keeps every curve of the left panel inside its axis over the whole slider range', () => {
    expect(impCX(IMP_C.MIN)).toBe(IMPX.LX0);
    expect(impCX(IMP_C.MAX)).toBe(IMPX.LX1);
    expect(impTX(1)).toBe(IMPX.RX0);
    expect(impTX(1000)).toBe(IMPX.RX1);
    expect(impLY(0)).toBe(IMPX.Y0);
    expect(impLY(IMPX.L_MAX)).toBe(IMPX.Y1);
    expect(impRY(IMPX.LOG_MIN)).toBe(IMPX.Y0);
    expect(impRY(IMPX.LOG_MAX)).toBe(IMPX.Y1);
    expect(impRY(-Infinity)).toBe(IMPX.Y0);
    expect(impRY(500)).toBe(IMPX.Y1);
    let top = 0;
    for (const s of IMP_S) for (const C of Cs) top = Math.max(top, impMse(impMu(s), C).mse, impMse(impMu(s), C).bias2, impMse(impMu(s), C).variance);
    expect(top).toBeCloseTo(0.176, 12);
    expect(top).toBeLessThan(IMPX.L_MAX);
    for (const s of IMP_S) expect(impOrdinary(impMu(s)).variance / 10).toBeLessThan(IMPX.L_MAX);
    for (const s of IMP_S) expect(impWeighted(impMu(s)).mse).toBeLessThan(IMPX.L_MAX);
    const ys = impHorizonPaths(impChi2(IMP_PI, impMu(1))).prod.match(/ [\d.]+/g)!.map(Number);
    expect(Math.min(...ys)).toBe(IMPX.Y1);
    expect(Math.max(...ys)).toBeLessThanOrEqual(IMPX.Y0);
    expect(IMPX.LX1).toBeLessThan(IMPX.RX0 - 30);
  });

  it('reads out the initial state s = 0.5, C = 1.2', () => {
    const html = renderToStaticMarkup(<ImportancePlot s={0.5} C={1.2} />);
    expect(read(html, 'chi2')).toBe('0.2333');
    expect(read(html, 'ordmean')).toBe('0.600');
    expect(read(html, 'ordvar')).toBe('0.540');
    expect(read(html, 'ordn')).toBe('0.0540');
    expect(read(html, 'wmean')).toBe('0.583');
    expect(read(html, 'wmse')).toBe('0.0286');
    expect(read(html, 'tmean')).toBe('0.480');
    expect(read(html, 'bias')).toBe('−0.120');
    expect(read(html, 'mse')).toBe('0.0490');
    expect(read(html, 'prod')).toBe('1.2×10⁹¹');
    expect(read(html, 'ess')).toBe('8.3×10⁻⁹²');
    expect(read(html, 'half')).toBe('T = 3.3 时降到一半');
    expect(html).toContain('（超出纵轴，压在顶上）');
    expect(html).toContain('（压在底边）');
    expect(html).toContain(`<circle class="isx__dot" cx="${impCX(1.2)}" cy="${impLY(impMse(impMu(0.5), 1.2).mse)}"`);
    expect(html).not.toContain('<!-- -->');
  });

  it('moves with s and C, and only marks the clamped points', () => {
    const a = renderToStaticMarkup(<ImportancePlot s={0.02} C={1} />);
    expect(read(a, 'chi2')).toBe('0.0007');
    expect(read(a, 'prod')).toBe('1.01');
    expect(read(a, 'ess')).toBe('49.6%');
    expect(read(a, 'half')).toBe('T = 989.6 时降到一半');
    expect(a).not.toContain('压在');
    const b = renderToStaticMarkup(<ImportancePlot s={0} C={3} />);
    expect(read(b, 'chi2')).toBe('0.0000');
    expect(read(b, 'bias')).toBe('0.000');
    expect(read(b, 'prod')).toBe('0');
    expect(read(b, 'ess')).toBe('100.0%');
    expect(read(b, 'half')).toBe('不会下降');
    expect(b).toContain('（压在底边）');
    expect(b).not.toContain('压在顶上');
    expect(read(renderToStaticMarkup(<ImportancePlot s={1} C={2.15} />), 'half')).toBe('第 1 步就不到一半');
    expect(renderToStaticMarkup(<ImportancePlot s={1} C={1} />)).toContain('data-s="1.00" data-c="1.00"');
  });

  it('links the bars, the curves and the readouts by key, with transparent hit paths on the thin lines', () => {
    const html = renderToStaticMarkup(<ImportancePlot s={0.5} C={1.2} />);
    for (const k of ['chi2', 'ord', 'wis', 'trunc', 'prod', 'ess']) expect(count(html, new RegExp(`data-hl="${k}"`, 'g'))).toBe(2);
    expect(count(html, /class="isx__hit"/g)).toBe(5);
    expect(count(html, /class="isx__pi"/g)).toBe(3);
    expect(count(html, /class="isx__mu"/g)).toBe(3);
    expect(html).toContain('y₃（对） ρ = 1.50');
    // 哪组柱、哪条线是哪个：空心柱是 π、实心柱是 μ；两条横线是不截断的方差 / N 和加权的均方误差；三条曲线各画自己的值；右边两条是连乘的方差和有效样本量的比例
    const mu = impMu(0.5);
    const bh = (p: number) => p * IMPX.BAR_H;
    for (const a of [0, 1, 2]) {
      const x = IMPX.GROUP_X[a];
      expect(html).toContain(`<rect class="isx__pi" x="${x - IMPX.BAR_W - 1}" y="${IMPX.BAR_Y0 - bh(IMP_PI[a])}" width="${IMPX.BAR_W}" height="${bh(IMP_PI[a])}"></rect><rect class="isx__mu" x="${x + 1}" y="${IMPX.BAR_Y0 - bh(mu[a])}" width="${IMPX.BAR_W}" height="${bh(mu[a])}"></rect>`);
    }
    const hline = (cls: string, y: number) => `<line class="isx__hit" x1="${IMPX.LX0}" y1="${y}" x2="${IMPX.LX1}" y2="${y}"></line><line class="${cls}" x1="${IMPX.LX0}" y1="${y}" x2="${IMPX.LX1}" y2="${y}"></line>`;
    expect(html).toContain(`<g class="isx__ord" data-hl="ord">${hline('isx__ref', impLY(impOrdinary(mu).variance / 10))}</g>`);
    expect(html).toContain(`<g class="isx__wis" data-hl="wis">${hline('isx__ref isx__ref--wis', impLY(impWeighted(mu).mse))}</g>`);
    const c = impCurves(0.5);
    expect(html).toContain(`<g class="isx__trunc" data-hl="trunc"><path class="isx__hit" d="${c.hit}"></path><path class="isx__curve isx__curve--bias" d="${c.bias2}"></path><path class="isx__curve isx__curve--var" d="${c.variance}"></path><path class="isx__curve isx__curve--mse" d="${c.mse}"></path>`);
    // 截断只在 C 不超过最大的权重时起作用（s = 0.5 时是 1.5，s = 1 时是 3，s = 0 时是 1）：hit 只盖这一段，再往右指针留给不截断的横线
    expect(c.hit).toBe(c.mse.split(' L').slice(0, 11).join(' L'));
    expect(impCurves(1).hit).toBe(impCurves(1).mse);
    expect(impCurves(0).hit.split(' L')).toHaveLength(2);
    const hz = impHorizonPaths(impChi2(IMP_PI, mu));
    expect(html).toContain(`<g class="isx__prod" data-hl="prod"><path class="isx__hit" d="${hz.prod}"></path><path class="isx__curve isx__curve--prod" d="${hz.prod}"></path><circle class="isx__dot" cx="${impTX(1000)}" cy="${impRY(impProdLog10(impChi2(IMP_PI, mu), 1000))}" r="3"></circle></g>`);
    expect(html).toContain(`<g class="isx__ess" data-hl="ess"><path class="isx__hit" d="${hz.ess}"></path><path class="isx__curve isx__curve--ess" d="${hz.ess}"></path><circle class="isx__ring" cx="${impTX(1000)}" cy="${impRY(-impLog10Second(impChi2(IMP_PI, mu), 1000))}" r="3"></circle></g>`);
    expect(html).toContain(`<line class="isx__now" x1="${impCX(1.2)}" y1="${IMPX.Y1}" x2="${impCX(1.2)}" y2="${IMPX.Y0}"></line>`);
    expect([...html.split('isx__legend')[1].matchAll(/isx__key--(\w+)"[^>]*><\/line><text[^>]*>([^<]*)</g)].map((m) => `${m[1]}:${m[2]}`)).toEqual(['mse:均方误差', 'var:方差', 'bias:偏差平方', 'ref:不截断', 'wis:加权（自归一化）', 'prod:连乘的方差', 'ess:有效样本量的比例']);
    expect(impFmt(-0.0004)).toBe('0.000');
  });
});
