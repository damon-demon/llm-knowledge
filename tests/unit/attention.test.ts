import { describe, expect, it } from 'vitest';
import { causalSoftmax, columnMean, entropy, rowStats, softmax, visible } from '../../src/lib/attention';

describe('softmax', () => {
  it('sums to 1 and ignores a constant shift', () => {
    const p = softmax([1, 2, 3]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    softmax([101, 102, 103]).forEach((x, i) => expect(x).toBeCloseTo(p[i], 12));
  });
  it('stays finite for huge logits because it subtracts the max first', () => {
    const p = softmax([1000, 1001, 1002]);
    expect(p.every(Number.isFinite)).toBe(true);
    p.forEach((x, i) => expect(x).toBeCloseTo(softmax([0, 1, 2])[i], 12));
  });
  it('gives masked (-Infinity) positions exactly 0 and rejects a fully masked row', () => {
    expect(softmax([0, -Infinity, 0])).toEqual([0.5, 0, 0.5]);
    expect(() => softmax([-Infinity, -Infinity])).toThrow('every logit is -Infinity');
  });
});

describe('entropy', () => {
  it('is ln n for a uniform distribution and 0 for a one-hot one', () => {
    expect(entropy([0.25, 0.25, 0.25, 0.25])).toBeCloseTo(Math.log(4), 12);
    expect(entropy([0, 1, 0])).toBe(0);
  });
});

describe('causalSoftmax', () => {
  const logits = [
    [0.4],
    [1.1, -0.6],
    [-0.9, 1.4, 0.3],
  ];
  it('masks the future (null above the diagonal) and normalizes each row', () => {
    const rows = causalSoftmax(logits);
    expect(rows.map((r) => r.map((x) => x === null))).toEqual([
      [false, true, true],
      [false, false, true],
      [false, false, false],
    ]);
    expect(rows[0][0]).toBe(1);
    for (const r of rows) expect(visible(r).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });
  it('multiplies the logits by scale before the softmax', () => {
    const p = causalSoftmax(logits, 4)[1];
    expect(p[0]).toBeCloseTo(1 / (1 + Math.exp(4 * (-0.6 - 1.1))), 12);
  });
  it('ignores logits beyond position i', () => {
    expect(causalSoftmax([[0, 99], [0, 0]])).toEqual([[1, null], [0.5, 0.5]]);
  });
  it('rejects a row that is too short', () => {
    expect(() => causalSoftmax([[0], [1]])).toThrow('row 1 needs at least 2 logits');
  });
});

describe('rowStats / columnMean', () => {
  const rows = causalSoftmax([[0], [0, 0], [0, 0, 0]]);
  it('averages the max weight and the entropy over the rows', () => {
    const s = rowStats(rows);
    expect(s.meanMax).toBeCloseTo((1 + 1 / 2 + 1 / 3) / 3, 12);
    expect(s.meanEntropy).toBeCloseTo((0 + Math.log(2) + Math.log(3)) / 3, 12);
    expect(rowStats(rows, 1).meanMax).toBeCloseTo((1 / 2 + 1 / 3) / 2, 12);
  });
  it('averages one column over the rows where it is visible', () => {
    expect(columnMean(rows, 0)).toBeCloseTo((1 + 1 / 2 + 1 / 3) / 3, 12);
    expect(columnMean(rows, 0, 1)).toBeCloseTo((1 / 2 + 1 / 3) / 2, 12);
    expect(columnMean(rows, 2)).toBeCloseTo(1 / 3, 12);
  });
});
