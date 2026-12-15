import { describe, expect, it } from 'vitest';
import { curvePath, DEPTH, depthCurve, NB, NC, NORM_KINDS, normBoxes, RULE_OF } from '../../src/lib/norm-placement';

describe('depthCurve', () => {
  it('Post-LN stays at 1, Sandwich / Peri-LN grow as √(1 + l), Pre-LN grows exponentially', () => {
    const post = depthCurve('post');
    const peri = depthCurve('peri');
    const pre = depthCurve('pre');
    for (const c of [post, peri, pre]) expect(c).toHaveLength(DEPTH.L + 1);
    expect(new Set(post)).toEqual(new Set([1]));
    peri.forEach((v, l) => expect(v).toBeCloseTo(Math.sqrt(1 + l), 12));
    // v_l = (1 + β/ρ²)(1 + ρ²)^l − β/ρ²，β = 1、ρ² = 0.1 时就是 11·1.1^l − 10
    pre.forEach((v, l) => expect(v).toBeCloseTo(Math.sqrt(11 * 1.1 ** l - 10), 10));
  });
  it('gives the end values shown under the panels', () => {
    expect(depthCurve('post')[DEPTH.L].toFixed(2)).toBe('1.00');
    expect(depthCurve('peri')[DEPTH.L].toFixed(2)).toBe('5.00');
    expect(depthCurve('pre')[DEPTH.L].toFixed(2)).toBe('9.92');
  });
  it('starts together, and Pre-LN is never below Sandwich / Peri-LN', () => {
    const peri = depthCurve('peri');
    const pre = depthCurve('pre');
    expect(pre[0]).toBe(1);
    expect(peri[0]).toBe(1);
    pre.forEach((v, l) => expect(v).toBeGreaterThanOrEqual(peri[l]));
    // 指数增长：相邻两层的方差之比越来越接近 1 + ρ²，而 √(1 + l) 的方差之比趋于 1
    const ratio = (c: number[], l: number) => (c[l + 1] / c[l]) ** 2;
    expect(ratio(pre, DEPTH.L - 1)).toBeGreaterThan(1.1);
    expect(ratio(peri, DEPTH.L - 1)).toBeLessThan(1.05);
  });
  it('rejects a negative or fractional depth', () => {
    expect(() => depthCurve('pre', -1)).toThrow(/non-negative integer/);
    expect(() => depthCurve('pre', 2.5)).toThrow(/non-negative integer/);
  });
});

describe('normBoxes', () => {
  it('puts the norms where each placement puts them', () => {
    const sig = (k: (typeof NORM_KINDS)[number]) => normBoxes(k).map((b) => `${b.label}${b.main ? '@main' : ''}`);
    expect(sig('post')).toEqual(['F', 'LN@main']);
    expect(sig('pre')).toEqual(['LN', 'F']);
    expect(sig('sandwich')).toEqual(['LN', 'F', 'LN']);
    expect(sig('peri')).toEqual(sig('sandwich'));
  });
  it('stacks the branch boxes bottom-up between the split and the add, with room for an arrowhead', () => {
    for (const k of NORM_KINDS) {
      const ys = normBoxes(k).filter((b) => !b.main).map((b) => b.y);
      const stops = [NB.SPLIT_Y, ...ys.flatMap((y) => [y + NB.BOX_H / 2, y - NB.BOX_H / 2]), NB.ADD_Y];
      for (let i = 0; i + 1 < stops.length; i += 2) expect(stops[i] - stops[i + 1], `${k} segment ${i / 2}`).toBeGreaterThanOrEqual(8);
    }
    const main = normBoxes('post').find((b) => b.main)!;
    expect(NB.ADD_Y - NB.ADD_R - (main.y + NB.BOX_H / 2)).toBeGreaterThanOrEqual(8);
    expect(main.y - NB.BOX_H / 2 - NB.OUT_Y).toBeGreaterThanOrEqual(8);
  });
  it('maps Sandwich and Peri-LN to the same depth rule', () => {
    expect(RULE_OF).toEqual({ post: 'post', pre: 'pre', sandwich: 'peri', peri: 'peri' });
  });
});

describe('curvePath', () => {
  it('maps l = 0…L across the plot and the value onto a shared scale', () => {
    const d = curvePath([0, NC.Y_MAX / 2, NC.Y_MAX]);
    expect(d).toBe(`M${NC.X0.toFixed(1)},${NC.Y0.toFixed(1)} L66.0,32.0 L${NC.X1.toFixed(1)},${NC.Y1.toFixed(1)}`);
  });
  it('rejects values outside the shared scale and too-short curves', () => {
    expect(() => curvePath([1, NC.Y_MAX + 0.1])).toThrow(/outside/);
    expect(() => curvePath([1])).toThrow(/two points/);
  });
});
