import { describe, expect, it } from 'vitest';
import { applyRope, clockX, handTip, RC, ropeDot, ropeTheta, ropeWavelength, rotate2 } from '../../src/lib/rope';

describe('ropeTheta / ropeWavelength', () => {
  it('uses θ_i = base^(−2i/d)', () => {
    expect([0, 1, 2, 3].map((i) => ropeTheta(i, 8))).toEqual([1, 0.1, 0.01, 0.001].map((x) => expect.closeTo(x, 12)));
    expect(ropeTheta(63, 128)).toBeCloseTo(10000 ** (-126 / 128), 12);
  });
  it('gives the wavelengths quoted on the rope page', () => {
    expect(ropeWavelength(0, 128)).toBeCloseTo(2 * Math.PI, 10);
    expect(Math.round(ropeWavelength(63, 128))).toBe(54410);
    expect(ropeWavelength(45, 128)).toBeLessThan(4096);
    expect(ropeWavelength(46, 128)).toBeGreaterThan(4096);
    expect(ropeWavelength(63, 128, 500000)).toBeCloseTo(2.56e6, -4);
  });
  it('rejects odd dimensions and out-of-range pairs', () => {
    expect(() => ropeTheta(0, 7)).toThrow('d must be a positive even integer');
    expect(() => ropeTheta(4, 8)).toThrow('pair index must be in [0, 3]');
  });
});

describe('rotate2 / applyRope', () => {
  it('rotates counterclockwise and keeps the length', () => {
    const [x, y] = rotate2(1, 0, Math.PI / 2);
    expect(x).toBeCloseTo(0, 12);
    expect(y).toBeCloseTo(1, 12);
    const v = applyRope([3, 4, 1, 2], 7);
    expect(Math.hypot(v[0], v[1])).toBeCloseTo(5, 12);
    expect(Math.hypot(v[2], v[3])).toBeCloseTo(Math.hypot(1, 2), 12);
  });
  it('is the identity at position 0', () => {
    expect(applyRope([0.3, -1, 2, 5], 0)).toEqual([0.3, -1, 2, 5]);
  });
});

describe('ropeDot', () => {
  const q = [0.2, -1.3, 0.7, 0.4, 1.1, -0.5, 0.9, 0.3];
  const k = [1.0, 0.6, -0.8, 0.2, 0.3, 1.4, -0.2, 0.7];
  it('depends only on m − n', () => {
    expect(ropeDot(q, k, 9, 4)).toBeCloseTo(ropeDot(q, k, 25, 20), 10);
    expect(ropeDot(q, k, 9, 4)).not.toBeCloseTo(ropeDot(q, k, 9, 5), 3);
  });
  it('equals Σ cos((m − n)θ_i) when every pair of q and k is (1, 0)', () => {
    const e = [1, 0, 1, 0, 1, 0, 1, 0];
    const expected = [0, 1, 2, 3].reduce((s, i) => s + Math.cos(3 * ropeTheta(i, 8)), 0);
    expect(ropeDot(e, e, 5, 2)).toBeCloseTo(expected, 12);
  });
});

describe('clock geometry', () => {
  it('spreads clocks across the width and points hands counterclockwise', () => {
    expect([0, 1, 2, 3].map((j) => clockX(j, 4))).toEqual([40, 120, 200, 280]);
    expect(handTip(40, 0)).toEqual({ x: 70, y: RC.CY });
    expect(handTip(40, Math.PI / 2)).toEqual({ x: 40, y: RC.CY - RC.R });
  });
});
