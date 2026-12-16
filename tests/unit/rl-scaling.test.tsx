import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ScalingCurveExplorer, { ScalingCurves } from '../../src/components/viz/ScalingCurveExplorer';
import { crossings, curvePath, passRate, RS, RS_INIT, RS_R0, RS_REF, rsFmtC, rsX, rsY } from '../../src/lib/rl-scaling';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('passRate', () => {
  it('starts at R0, reaches half the gain at C_mid and tends to A', () => {
    expect(passRate(1e-6, RS_INIT)).toBeCloseTo(RS_R0, 9);
    expect(passRate(RS_INIT.cMid, RS_INIT)).toBeCloseTo(RS_R0 + (RS_INIT.a - RS_R0) / 2, 12);
    expect(passRate(1e12, RS_INIT)).toBeCloseTo(RS_INIT.a, 6);
  });
  it('a larger B makes the curve steeper around C_mid without moving the half point', () => {
    const steep = { ...RS_INIT, b: 3 };
    expect(passRate(RS_INIT.cMid * 2, steep)).toBeGreaterThan(passRate(RS_INIT.cMid * 2, RS_INIT));
    expect(passRate(RS_INIT.cMid / 2, steep)).toBeLessThan(passRate(RS_INIT.cMid / 2, RS_INIT));
    expect(passRate(RS_INIT.cMid, steep)).toBeCloseTo(passRate(RS_INIT.cMid, RS_INIT), 12);
  });
});

describe('crossings', () => {
  it('the initial recipes cross once near 6.9k GPU hours: the efficient recipe leads before, the higher ceiling after', () => {
    const xs = crossings(RS_INIT, RS_REF);
    expect(xs.map(rsFmtC)).toEqual(['6.9k']);
    expect(passRate(xs[0], RS_INIT)).toBeCloseTo(passRate(xs[0], RS_REF), 9);
    expect(passRate(1000, RS_REF)).toBeGreaterThan(passRate(1000, RS_INIT));
    expect(passRate(100000, RS_INIT)).toBeGreaterThan(passRate(100000, RS_REF));
  });
  it('can be empty or have two points inside 100 to 100k', () => {
    expect(crossings({ a: 0.4, b: 3, cMid: 10 ** 4.5 }, RS_REF)).toEqual([]);
    expect(crossings({ a: 0.8, b: 0.5, cMid: 10 ** 4.5 }, RS_REF).map(rsFmtC)).toEqual(['482', '62k']);
    // 三个滑块都在最左：甲的上限比乙低，但起步快，先领先，约 724 GPU 小时被乙追上
    const fast = { a: 0.4, b: 0.5, cMid: 10 ** 2.5 };
    expect(crossings(fast, RS_REF).map(rsFmtC)).toEqual(['724']);
    expect(passRate(100, fast)).toBeGreaterThan(passRate(100, RS_REF));
  });
});

describe('geometry', () => {
  it('maps 100–100k GPU hours and pass rates 0–0.8 onto the plot', () => {
    expect([rsX(100), rsX(1e5)]).toEqual([RS.X0, RS.X1]);
    expect([rsY(0), rsY(0.8)]).toEqual([RS.Y0, RS.Y1]);
    expect(curvePath(RS_REF).startsWith(`M${RS.X0},`)).toBe(true);
    expect(curvePath(RS_REF).split(' L')).toHaveLength(61);
    expect(['100', '1k', '3.2k', '10k', '32k', '100k']).toEqual([100, 1000, 10 ** 3.5, 1e4, 10 ** 4.5, 1e5].map(rsFmtC));
  });
});

describe('ScalingCurves', () => {
  it('the initial readouts, the crossing and the half point of recipe 甲', () => {
    const html = renderToStaticMarkup(<ScalingCurves {...RS_INIT} />);
    expect([read(html, 'p-1k'), read(html, 'q-1k'), read(html, 'p-100k'), read(html, 'q-100k')]).toEqual(['0.27', '0.38', '0.65', '0.55']);
    expect(read(html, 'cross')).toBe('约 6.9k GPU 小时');
    expect(read(html, 'lead')).toBe('；之前乙领先，之后甲领先');
    expect(read(html, 'half')).toBe('0.425');
    expect(count(html, /class="rsc__cross"/g)).toBe(1);
    expect(html).toContain(`<circle class="rsc__dot" cx="${rsX(RS_INIT.cMid)}" cy="${rsY(0.425)}" r="3.5"></circle>`);
    for (const k of ['curve', 'asym', 'mid']) expect(count(html, new RegExp(`data-hl="${k}"`, 'g')), k).toBe(k === 'curve' ? 1 : 2);
  });
  it('a recipe that never catches up says so', () => {
    const html = renderToStaticMarkup(<ScalingCurves a={0.4} b={3} cMid={10 ** 4.5} />);
    expect(read(html, 'cross')).toBe('100 到 100k 之间不相交');
    expect(read(html, 'lead')).toBe('，乙一直领先');
    expect(count(html, /class="rsc__cross"/g)).toBe(0);
  });
});

describe('ScalingCurveExplorer', () => {
  it('starts at A = 0.65, B = 1.5, C_mid = 3.2k with three sliders', () => {
    const html = renderToStaticMarkup(<ScalingCurveExplorer />);
    expect(html).toContain('data-a="0.65"');
    expect(count(html, /type="range"/g)).toBe(3);
    for (const v of ['0.65', '1.5', '3.2k']) expect(html).toContain(`aria-valuetext="${v}"`);
  });
});
