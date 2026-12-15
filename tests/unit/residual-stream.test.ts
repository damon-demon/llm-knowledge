import { describe, expect, it } from 'vitest';
import { PATH_G, PATH_N, PH, pathGradShare, pathShare, peakOf, phY, RS, shareIn, sharePath, SUBLAYERS } from '../../src/lib/residual-stream';

describe('pathShare', () => {
  it('64 sublayers unroll into 2^64 paths whose lengths follow C(64, k) / 2^64', () => {
    const p = pathShare(PATH_N);
    expect(p).toHaveLength(65);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(p[0]).toBe(2 ** -64);
    expect(peakOf(p)).toBe(32);
    expect(p[32]).toBeCloseTo(0.09935, 5);
    expect(shareIn(p, 28, 36)).toBeCloseTo(0.7396, 4);
  });
  it('weighting each path by g^k shifts the mass to short paths: a binomial with p = g / (1 + g)', () => {
    const q = pathGradShare(PATH_N, PATH_G);
    expect(q.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(peakOf(q)).toBe(21);
    expect(q.reduce((s, v, k) => s + k * v, 0)).toBeCloseTo(64 / 3, 10);
    expect(shareIn(q, 14, 28)).toBeCloseTo(0.9532, 4);
    // g = 1 时不加权，和路径条数的比例一样
    pathGradShare(PATH_N, 1).forEach((v, k) => expect(v).toBeCloseTo(pathShare(PATH_N)[k], 15));
  });
});

describe('geometry', () => {
  it('both distributions stay inside the plot, and the y scale rejects values above it', () => {
    for (const p of [pathShare(PATH_N), pathGradShare(PATH_N, PATH_G)]) expect(Math.max(...p)).toBeLessThan(PH.Y_MAX);
    expect(() => phY(0.13)).toThrow(/outside/);
    expect(sharePath(pathGradShare(PATH_N, PATH_G)).split(' ')).toHaveLength(65);
  });
  it('the sublayers stack without overlapping, and the logit lens fits on the left of the stream', () => {
    for (let i = 1; i < SUBLAYERS.length; i++) expect(SUBLAYERS[i].readY + RS.F_H / 2).toBeLessThan(SUBLAYERS[i - 1].writeY - RS.ADD_R);
    for (const s of SUBLAYERS) expect(s.writeY).toBeLessThan(s.readY - RS.F_H / 2);
    expect(SUBLAYERS[3].writeY - RS.ADD_R).toBeGreaterThan(RS.TOP_Y);
    expect(SUBLAYERS[0].readY + RS.F_H / 2).toBeLessThan(RS.EMB_Y);
    expect(RS.LENS_X - RS.LENS_W / 2).toBeGreaterThanOrEqual(0);
    expect(RS.F_X + RS.F_W / 2).toBeLessThanOrEqual(RS.W);
  });
});
