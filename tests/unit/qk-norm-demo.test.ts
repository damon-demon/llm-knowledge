import { describe, expect, it } from 'vitest';
import { plainLogits, QK_COS, QK_D, qkDemo, qkNormLogits, QX } from '../../src/lib/qk-norm-demo';

describe('qkDemo', () => {
  it('matches QK-norm exactly when ‖q‖·‖k‖ = d (what standard init gives)', () => {
    plainLogits(QK_D).forEach((x, j) => expect(x).toBeCloseTo(qkNormLogits()[j], 12));
    expect(qkDemo(QK_D).plain.entropy).toBeCloseTo(qkDemo(QK_D).normed.entropy, 12);
  });
  it('collapses the plain softmax as the norms grow, while QK-norm does not move', () => {
    const ns = [8, 16, 32, 64, 128, 256, 512, 1024];
    for (let i = 1; i < ns.length; i++) {
      expect(qkDemo(ns[i]).plain.entropy).toBeLessThan(qkDemo(ns[i - 1]).plain.entropy);
      expect(qkDemo(ns[i]).normed).toEqual(qkDemo(ns[0]).normed);
    }
    expect(qkDemo(8).plain.entropy).toBeLessThan(Math.log(QK_COS.length));
  });
  it('bounds the QK-norm logits by √d', () => {
    for (const x of qkNormLogits()) expect(Math.abs(x)).toBeLessThanOrEqual(Math.sqrt(QK_D));
  });
  it('gives the numbers quoted on the qk-norm page', () => {
    const at64 = qkDemo(64);
    expect([at64.normed.entropy.toFixed(3), at64.normed.max.toFixed(3), at64.normed.maxLogit.toFixed(2)]).toEqual(['1.406', '0.533', '2.40']);
    const at128 = qkDemo(128).plain;
    expect([at128.entropy.toFixed(3), at128.max.toFixed(3), at128.maxLogit.toFixed(2)]).toEqual(['0.629', '0.825', '4.80']);
    const at1024 = qkDemo(1024).plain;
    expect([at1024.entropy.toFixed(3), at1024.max.toFixed(3), at1024.maxLogit.toFixed(2)]).toEqual(['0.000', '1.000', '38.40']);
    const at8 = qkDemo(8).plain;
    expect([at8.entropy.toFixed(3), at8.max.toFixed(3), at8.maxLogit.toFixed(2)]).toEqual(['2.066', '0.163', '0.30']);
  });
  it('rejects a non-positive norm product', () => {
    expect(() => qkDemo(0)).toThrow('normProduct must be positive');
  });
  it('fits 8 bars per row inside the board', () => {
    expect(QX.X0 + (QK_COS.length - 1) * QX.STEP + QX.BAR).toBeLessThanOrEqual(QX.W);
    expect(QX.BASE1 - QX.MAXH).toBeGreaterThan(0);
    expect(QX.BASE1).toBeLessThan(QX.BASE2 - QX.MAXH);
    expect(QX.BASE2).toBeLessThan(QX.H - 12);
  });
});
