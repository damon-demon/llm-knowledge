import { describe, expect, it } from 'vitest';
import { ND, ND_BASE, ND_OUT, ndBar, ndDemo, ndFmt, ndInput, ndStats } from '../../src/lib/norm-dyt-demo';

const OUTLIERS = [1, 2, 3, 4, 5, 6, 7, 8];
const mean = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length;
const others = (v: number[]) => v.filter((_, j) => j !== ND_OUT);

describe('ndStats', () => {
  it('uses the biased variance, and RMS ≥ σ because the outlier pulls the mean up', () => {
    const s = ndStats(ndInput(6));
    expect(s.mean).toBeCloseTo(0.8, 10);
    expect(s.sigma).toBeCloseTo(2.0335, 4);
    expect(s.rms).toBeCloseTo(2.1852, 4);
    expect(s.rms ** 2).toBeCloseTo(s.sigma ** 2 + s.mean ** 2, 10);
  });
});

describe('ndDemo', () => {
  it('LayerNorm outputs have mean 0 and variance 1; RMSNorm outputs have mean square 1', () => {
    for (const o of OUTLIERS) {
      const d = ndDemo(o, 1);
      expect(mean(d.ln)).toBeCloseTo(0, 10);
      expect(mean(d.ln.map((v) => v * v))).toBeCloseTo(1, 10);
      expect(mean(d.rms.map((v) => v * v))).toBeCloseTo(1, 10);
    }
  });
  it('the bigger the outlier, the smaller the factor LayerNorm and RMSNorm multiply every entry by', () => {
    const gains = OUTLIERS.map((o) => ndStats(ndInput(o)));
    for (let i = 1; i < gains.length; i++) {
      expect(gains[i].sigma).toBeGreaterThan(gains[i - 1].sigma);
      expect(gains[i].rms).toBeGreaterThan(gains[i - 1].rms);
    }
    expect(ndDemo(1, 1).rms[2]).toBeCloseTo(0.9 / 0.6325, 3);
    expect(ndDemo(8, 1).rms[2]).toBeCloseTo(0.9 / 2.8766, 3);
  });
  it('DyT works entry by entry: the other 7 outputs do not depend on the outlier', () => {
    for (const a of [0.1, 0.5, 1, 2]) {
      const ref = others(ndDemo(1, a).dyt);
      for (const o of OUTLIERS) expect(others(ndDemo(o, a).dyt)).toEqual(ref);
      expect(ref).toEqual(others(ND_BASE.map((v) => Math.tanh(a * v))));
    }
  });
  it('DyT squashes only the outlier: small entries stay close to αx, the outlier ends up near 1', () => {
    const d = ndDemo(6, 0.5);
    // |αx| ≤ 0.45 时 tanh(αx) 和 αx 差不到 7%
    for (const j of [0, 1, 2, 3, 4, 6, 7]) {
      expect(d.dyt[j] / (0.5 * d.x[j])).toBeGreaterThan(0.93);
      expect(d.dyt[j] / (0.5 * d.x[j])).toBeLessThanOrEqual(1);
    }
    expect(d.dyt[ND_OUT]).toBeCloseTo(0.995, 3);
  });
});

describe('ndBar', () => {
  it('clips values above the top of the scale and keeps everything else to scale', () => {
    expect(ndBar(6, 0)).toEqual({ y: ND.TOP, h: ND.UP * ND.U, clipped: true });
    expect(ndBar(1, 1)).toEqual({ y: ND.TOP + ND.UP * ND.U + ND.ROW - ND.U, h: ND.U, clipped: false });
    expect(ndBar(-0.5, 0)).toEqual({ y: ND.TOP + ND.UP * ND.U, h: 6, clipped: false });
  });
  it('every value the sliders can reach fits the scale', () => {
    for (const o of OUTLIERS)
      for (let a = 1; a <= 20; a++) {
        const d = ndDemo(o, a / 10);
        for (const [r, row] of [d.x, d.ln, d.rms, d.dyt].entries()) {
          for (const v of row) expect(() => ndBar(v, r)).not.toThrow();
          if (r > 0) expect(Math.max(...row)).toBeLessThanOrEqual(ND.UP);
        }
      }
    expect(() => ndBar(-2, 1)).toThrow(/below/);
  });
});

describe('ndFmt', () => {
  it('prints two decimals with a real minus sign, and no minus on zero', () => {
    expect(ndFmt(2.5572)).toBe('2.56');
    expect(ndFmt(-0.0561)).toBe('−0.06');
    expect(ndFmt(-0.001)).toBe('0.00');
  });
});
