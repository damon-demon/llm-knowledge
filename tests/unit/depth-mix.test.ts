import { describe, expect, it } from 'vitest';
import { attnResMatrix, colSums, MHC_LOGITS, matPow, mhcMatrix, mhcProduct, residualMatrix, rowSum, sigma2, sinkhorn } from '../../src/lib/depth-mix';

describe('depth matrices', () => {
  it('standard residual: every earlier output enters with weight 1, so row l sums to l', () => {
    const m = residualMatrix();
    expect(m.map(rowSum)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(m[2]).toEqual([1, 1, 1, null, null, null]);
  });
  it('AttnRes: a softmax over the earlier outputs, so every row sums to 1', () => {
    const m = attnResMatrix();
    for (const row of m) expect(rowSum(row)).toBeCloseTo(1, 12);
    expect(m[0]).toEqual([1, null, null, null, null, null]);
    expect(m[5].map((v) => Number(v!.toFixed(3)))).toEqual([0.226, 0.068, 0.068, 0.068, 0.068, 0.502]);
  });
});

describe('sinkhorn', () => {
  it('20 rounds (columns, then rows) give a positive matrix whose rows sum to 1 and columns to 1 within 1e-5', () => {
    const h = mhcMatrix();
    for (const row of h) {
      expect(rowSum(row)).toBeCloseTo(1, 12);
      for (const v of row) expect(v).toBeGreaterThan(0);
    }
    for (const c of colSums(h)) expect(Math.abs(c - 1)).toBeLessThan(1e-5);
    expect(h.map((row, i) => Number(row[i].toFixed(3)))).toEqual([0.835, 0.808, 0.844, 0.839]);
    // logits 整体加一个常数，结果不变
    const shifted = sinkhorn(MHC_LOGITS.map((row) => row.map((v) => v + 5)));
    shifted.forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo(h[i][j], 12)));
  });
  it('a product of doubly stochastic matrices stays doubly stochastic, and its σ₂ shrinks', () => {
    const p = mhcProduct();
    for (const row of p) expect(rowSum(row)).toBeCloseTo(1, 4);
    for (const c of colSums(p)) expect(c).toBeCloseTo(1, 4);
    expect(sigma2(mhcMatrix())).toBeCloseTo(0.801, 3);
    expect(sigma2(p)).toBeCloseTo(0.264, 3);
  });
  it('σ₂ is 1 for a permutation (no mixing) and 0 for the uniform matrix (full mixing)', () => {
    const perm = [
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [1, 0, 0, 0],
      [0, 0, 0, 1],
    ];
    expect(sigma2(perm)).toBeCloseTo(1, 9);
    expect(sigma2(perm.map((row) => row.map(() => 0.25)))).toBeCloseTo(0, 9);
    expect(matPow(perm, 3)).toEqual([
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ]);
  });
});
