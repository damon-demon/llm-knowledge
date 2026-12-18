import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { BaselinePlot } from '../../src/components/viz/BaselineExplorer';
import {
  BL_G,
  BL_PI,
  BL_R,
  BLX,
  blBX,
  blCounts,
  blFmt,
  blGradient,
  blGroup,
  blGroupCurves,
  blGroupPath,
  blGX,
  blLoo,
  blMean,
  blMoments,
  blOptimal,
  blScore,
  blY,
} from '../../src/lib/baseline-advantage';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const close = (u: number[], v: number[]) => u.forEach((x, k) => expect(x).toBeCloseTo(v[k], 12));
const GRAD = [-0.12, -0.09, 0.14, 0.07];

describe('one answer and a constant baseline', () => {
  it('the softmax score is e_a − π, and its squared norm is 1 − 2π_a + Σπ²', () => {
    close(blScore(2), [-0.4, -0.3, 0.8, -0.1]);
    const n2 = [0, 1, 2, 3].map((a) => blScore(a).reduce((s, x) => s + x * x, 0));
    close(n2, [0.5, 0.7, 0.9, 1.1]);
    close(blGradient(), GRAD);
  });

  it('a constant baseline keeps the expectation at ∇J for every b', () => {
    for (const b of [-0.2, 0, 0.3, 0.5, 1]) close(blMoments(b).mean, GRAD);
  });

  it('the variance is a parabola in b with its minimum at b* = E[‖∇log π‖² R] / E[‖∇log π‖²], not at E[R]', () => {
    const bs = blOptimal();
    expect(bs).toBeCloseTo(0.29 / 0.7, 12);
    expect(blMoments(0).variance).toBeCloseTo(0.243, 12);
    expect(blMoments(0.3).variance).toBeCloseTo(0.132, 12);
    expect(blMoments(bs).variance.toFixed(4)).toBe('0.1229');
    for (const b of [-0.2, 0, 0.3, 0.7, 1]) expect(blMoments(b).variance - blMoments(bs).variance).toBeCloseTo(0.7 * (b - bs) ** 2, 12);
  });

  it('with two actions b* puts each probability on the other reward, and b = E[R] can be worse than no baseline', () => {
    const pi = [0.8, 0.2];
    const R = [1, 0];
    expect(blOptimal(pi, R)).toBeCloseTo(0.2, 12);
    expect(blMoments(0.2, pi, R).variance).toBeCloseTo(0, 12);
    expect(blMoments(0, pi, R).variance).toBeCloseTo(0.0128, 12);
    expect(blMoments(0.8, pi, R).variance).toBeCloseTo(0.1152, 12);
  });

  it('a baseline that depends on the answer changes the expectation', () => {
    // b(y₃) = 0.5，其余 0：期望少了 0.5 × π(y₃) × ∇log π(y₃)
    const items = BL_PI.map((p, a) => blScore(a).map((s) => p * (BL_R[a] - (a === 2 ? 0.5 : 0)) * s));
    const m = [0, 1, 2, 3].map((k) => items.reduce((s, e) => s + e[k], 0));
    close(m, GRAD.map((g, k) => g - 0.5 * 0.2 * blScore(2)[k]));
  });
});

describe('a group of G answers', () => {
  it('leave-one-out and the group mean differ by exactly (G − 1)/G on every answer', () => {
    close(blLoo([1, 0, 0, 0]), [1, -1 / 3, -1 / 3, -1 / 3]);
    close(blMean([1, 0, 0, 0]), [0.75, -0.25, -0.25, -0.25]);
    for (const r of [[1, 0], [1, 1, 0], [0.2, 0.5, 0.8, 1.5, 0]]) {
      const f = (r.length - 1) / r.length;
      close(blMean(r), blLoo(r).map((x) => f * x));
    }
  });

  it('enumerates the counts with multinomial weights that sum to 1', () => {
    expect(blCounts(8, 4)).toHaveLength(165);
    expect(blCounts(2, 4)[0]).toEqual([2, 0, 0, 0]);
    for (const G of [2, 5, 8]) expect(blGroup(G, (r) => r).mean.length).toBe(4);
    // 不减 baseline：期望是 ∇J，方差是单条的 1/G
    for (const G of [2, 3, 8]) {
      const g = blGroup(G, (r) => r);
      close(g.mean, GRAD);
      expect(g.variance).toBeCloseTo(0.243 / G, 12);
    }
  });

  it('leave-one-out is unbiased for every G, and the group mean gives (G − 1)/G of ∇J with (G − 1)²/G² of the variance', () => {
    for (let G = BL_G.MIN; G <= BL_G.MAX; G++) {
      const loo = blGroup(G, blLoo);
      const mean = blGroup(G, blMean);
      const f = (G - 1) / G;
      close(loo.mean, GRAD);
      close(mean.mean, GRAD.map((g) => f * g));
      expect(mean.variance).toBeCloseTo(f * f * loo.variance, 12);
    }
  });

  it('leave-one-out pays for its noisy baseline: G times its variance is Var at b = E[R] plus (Var(R)·E‖∇log π‖² + ‖∇J‖²)/(G − 1)', () => {
    // Var(R) = 0.21，E‖∇log π‖² = 0.7，‖∇J‖² = 0.047，合起来 0.194
    for (let G = BL_G.MIN; G <= BL_G.MAX; G++) expect(G * blGroup(G, blLoo).variance).toBeCloseTo(0.132 + (0.21 * 0.7 + 0.047) / (G - 1), 12);
  });

  it('the curves of the figure: G times the variance, with leave-one-out above no baseline at G = 2', () => {
    const c = blGroupCurves();
    expect(c.loo.map((v) => v.toFixed(4))).toEqual(['0.3260', '0.2290', '0.1967', '0.1805', '0.1708', '0.1643', '0.1597']);
    expect(c.mean.map((v) => v.toFixed(4))).toEqual(['0.0815', '0.1018', '0.1106', '0.1155', '0.1186', '0.1207', '0.1223']);
    expect(c.loo[0]).toBeGreaterThan(0.243);
    expect(c.loo[1]).toBeLessThan(0.243);
    for (let i = 1; i < c.loo.length; i++) {
      expect(c.loo[i]).toBeLessThan(c.loo[i - 1]);
      expect(c.mean[i]).toBeGreaterThan(c.mean[i - 1]);
      expect(c.loo[i]).toBeGreaterThan(0.132);
      expect(c.mean[i]).toBeLessThan(0.132);
    }
  });
});

describe('the figure', () => {
  it('draws the curves inside their panels', () => {
    expect(blBX(-0.2)).toBe(BLX.LX0);
    expect(blBX(1)).toBe(BLX.LX1);
    expect(blGX(2)).toBe(BLX.RX0);
    expect(blGX(8)).toBe(BLX.RX1);
    expect(blY(0)).toBe(BLX.Y0);
    expect(blY(0.4)).toBe(BLX.Y1);
    for (const b of [-0.2, 1]) expect(blMoments(b).variance).toBeLessThan(BLX.Y_MAX);
    expect(Math.max(...blGroupCurves().loo)).toBeLessThan(BLX.Y_MAX);
    expect(BLX.LX1).toBeLessThan(BLX.RX0 - 30);
  });

  it('reads out the variances at b = 0 and G = 4', () => {
    const html = renderToStaticMarkup(<BaselinePlot b={0} G={4} />);
    expect(read(html, 'var')).toBe('0.2430');
    expect(read(html, 'mean')).toBe('(−0.12, −0.09, 0.14, 0.07)');
    expect(read(html, 'bstar')).toBe('0.4143');
    expect(read(html, 'vstar')).toBe('0.1229');
    expect(read(html, 'ver')).toBe('0.1320');
    expect(read(html, 'vnone')).toBe('0.2430');
    expect(read(html, 'loomean')).toBe('(−0.12, −0.09, 0.14, 0.07)');
    expect(read(html, 'loo')).toBe('0.1967');
    expect(read(html, 'f')).toBe('3/4');
    expect(read(html, 'meanv')).toBe('0.1106');
    // 两条灰线：虚线是不减 baseline，实线是减去 E[R]
    expect(html).toContain(`<line class="blx__ref blx__ref--none" x1="${BLX.RX0}" y1="${blY(blMoments(0).variance)}"`);
    expect(html).toContain(`<line class="blx__ref blx__ref--er" x1="${BLX.RX0}" y1="${blY(blMoments(0.3).variance)}"`);
  });

  it('moves the dot with b and the readouts with G', () => {
    const html = renderToStaticMarkup(<BaselinePlot b={0.3} G={2} />);
    expect(read(html, 'var')).toBe('0.1320');
    expect(read(html, 'loo')).toBe('0.3260');
    expect(read(html, 'f')).toBe('1/2');
    expect(read(html, 'meanv')).toBe('0.0815');
    expect(html).toContain(`<circle class="blx__dot" cx="${blBX(0.3)}" cy="${blY(blMoments(0.3).variance)}"`);
    const c = blGroupCurves();
    // 每一组画自己的折线和点：留一和减组均值不能对调
    for (const k of ['loo', 'mean'] as const) {
      const d = blGroupPath(c[k]);
      expect(html, k).toContain(`<g class="blx__grp blx__grp--${k}" data-hl="${k}"><path class="blx__hit" d="${d}"></path><path class="blx__curve" d="${d}"></path><circle class="blx__gdot" cx="${blGX(2)}" cy="${blY(c[k][0])}"`);
    }
    expect(renderToStaticMarkup(<BaselinePlot b={-0.2} G={8} />)).toContain('data-b="−0.20"');
  });

  it('links the curves and the readouts by key, with transparent hit paths on the thin lines', () => {
    const html = renderToStaticMarkup(<BaselinePlot b={0} G={4} />);
    expect(count(html, /data-hl="var"/g)).toBe(2);
    expect(count(html, /data-hl="bstar"/g)).toBe(2);
    expect(count(html, /data-hl="loo"/g)).toBe(2);
    expect(count(html, /data-hl="mean"/g)).toBe(2);
    expect(count(html, /class="blx__hit"/g)).toBe(3);
    expect(count(html, /class="blx__gdot"/g)).toBe(2);
    expect(blFmt(-0.0004)).toBe('0.000');
    expect(blFmt(-0.12, 2)).toBe('−0.12');
  });
});
