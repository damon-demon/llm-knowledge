import { describe, expect, it } from 'vitest';
import { visible } from '../../src/lib/attention';
import { SDPA_Z, sdpaDemo, SX, SX_SIZE } from '../../src/lib/sdpa-demo';

describe('SDPA_Z', () => {
  it('is a 6-token lower-triangular toy whose 21 logits have variance close to 1', () => {
    expect(SDPA_Z.map((r) => r.length)).toEqual([1, 2, 3, 4, 5, 6]);
    const flat = SDPA_Z.flat();
    const mean = flat.reduce((a, b) => a + b, 0) / flat.length;
    const variance = flat.reduce((s, x) => s + (x - mean) ** 2, 0) / flat.length;
    expect(variance).toBeGreaterThan(0.9);
    expect(variance).toBeLessThan(1.1);
  });
});

describe('sdpaDemo', () => {
  it('is the same with and without scaling when d_k = 1', () => {
    const d = sdpaDemo(1);
    expect(d.raw.rows).toEqual(d.scaled.rows);
  });
  it('keeps the scaled panel fixed while the raw panel saturates as d_k grows', () => {
    const dks = [1, 4, 16, 64, 256, 1024];
    const raw = dks.map((dk) => sdpaDemo(dk).raw);
    for (let i = 1; i < raw.length; i++) {
      expect(raw[i].meanMax).toBeGreaterThan(raw[i - 1].meanMax);
      expect(raw[i].meanEntropy).toBeLessThan(raw[i - 1].meanEntropy);
    }
    for (const dk of dks) expect(sdpaDemo(dk).scaled).toEqual(sdpaDemo(1).scaled);
  });
  it('gives the numbers quoted on the attention-basics page', () => {
    const d = sdpaDemo(64);
    expect(d.raw.meanMax.toFixed(3)).toBe('0.964');
    expect(d.raw.meanEntropy.toFixed(3)).toBe('0.114');
    expect(d.scaled.meanMax.toFixed(3)).toBe('0.661');
    expect(d.scaled.meanEntropy.toFixed(3)).toBe('0.833');
    expect(sdpaDemo(128).raw.meanMax.toFixed(3)).toBe('0.982');
    expect(sdpaDemo(1024).raw.meanMax.toFixed(3)).toBe('1.000');
  });
  it('masks the future and normalizes every row in both panels', () => {
    const { raw, scaled } = sdpaDemo(64);
    for (const rows of [raw.rows, scaled.rows]) {
      expect(rows.flat().filter((x) => x === null)).toHaveLength(15);
      for (const r of rows) expect(visible(r).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    }
  });
  it('rejects d_k below 1', () => {
    expect(() => sdpaDemo(0)).toThrow('dk must be at least 1');
  });
});

describe('geometry', () => {
  it('fits both 6 × 6 heatmaps inside the board', () => {
    expect(SX_SIZE).toBe(118);
    expect(SX.LEFT + SX_SIZE).toBeLessThan(SX.RIGHT);
    expect(SX.RIGHT + SX_SIZE).toBeLessThanOrEqual(SX.W);
    expect(SX.TOP + SX_SIZE).toBeLessThanOrEqual(SX.H);
  });
});
