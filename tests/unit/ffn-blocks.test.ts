import { describe, expect, it } from 'vitest';
import { AC, activation, actPath, FB, ffnMatrices, ffnParams, ffnWidth } from '../../src/lib/ffn-blocks';

describe('ffnMatrices', () => {
  it('ReLU FFN: two matrices with a 4d hidden size; SwiGLU FFN: three with 8d/3', () => {
    expect(ffnMatrices('relu').map((m) => [m.name, m.shape, m.hl])).toEqual([
      ['W₁', 'd×4d', 'up'],
      ['W₂', '4d×d', 'down'],
    ]);
    expect(ffnMatrices('swiglu').map((m) => [m.name, m.shape, m.hl])).toEqual([
      ['W_gate', 'd×8d/3', 'gate'],
      ['W_up', 'd×8d/3', 'up'],
      ['W_down', '8d/3×d', 'down'],
    ]);
  });
  it('both have 8d² parameters, so the blocks cover the same area', () => {
    expect(ffnParams('relu')).toBe(8);
    expect(ffnParams('swiglu')).toBeCloseTo(8, 12);
    const area = (k: 'relu' | 'swiglu') => ffnMatrices(k).reduce((s, m) => s + ffnWidth(m) * FB.D, 0);
    expect(ffnMatrices('relu').map(ffnWidth)).toEqual([96, 96]);
    expect(ffnMatrices('swiglu').map(ffnWidth)).toEqual([64, 64, 64]);
    expect(area('relu')).toBe(area('swiglu'));
  });
  it('the gate and up blocks of SwiGLU sit side by side inside the board without touching', () => {
    const w = ffnWidth(ffnMatrices('swiglu')[0]);
    expect(FB.GX - w / 2).toBeGreaterThan(0);
    expect(FB.GX + w / 2).toBeLessThan(FB.UX - w / 2);
    expect(FB.UX + w / 2).toBeLessThan(FB.W);
  });
});

describe('activation', () => {
  it('ReLU is flat at 0 for negative inputs; SiLU dips to about −0.278; GELU sits in between', () => {
    expect(activation('relu', -1)).toBe(0);
    expect(activation('relu', 1.2)).toBe(1.2);
    expect(activation('silu', -1.278)).toBeCloseTo(-0.2785, 4);
    expect(activation('gelu', 1)).toBeCloseTo(0.8412, 4);
    expect(activation('gelu', -0.75)).toBeCloseTo(-0.17, 2);
  });
  it('every curve stays inside the plot', () => {
    for (const a of ['relu', 'gelu', 'silu'] as const) {
      const pts = actPath(a).split(' ');
      expect(pts).toHaveLength(AC.N + 1);
      expect(pts[0]).toMatch(/^M44\.0,/);
      for (const p of pts) {
        const [x, y] = p.slice(1).split(',').map(Number);
        expect(x).toBeGreaterThanOrEqual(AC.X0);
        expect(x).toBeLessThanOrEqual(AC.X1);
        expect(y).toBeGreaterThanOrEqual(AC.Y1);
        expect(y).toBeLessThanOrEqual(AC.Y0);
      }
    }
  });
});
