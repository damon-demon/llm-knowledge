import { describe, expect, it } from 'vitest';
import { arrowHead, clampStep, groupOf, headShareLayout, HS, spread } from '../../src/lib/viz-layout';

describe('spread', () => {
  it('puts n points at the centers of n equal cells', () => {
    expect(spread(4, 0, 8)).toEqual([1, 3, 5, 7]);
    expect(spread(1, 10, 20)).toEqual([15]);
    expect(spread(0, 0, 8)).toEqual([]);
  });
});

describe('groupOf', () => {
  it('groups neighbouring heads together', () => {
    expect([0, 1, 2, 3, 4, 5, 6, 7].map((h) => groupOf(h, 8, 2))).toEqual([0, 0, 0, 0, 1, 1, 1, 1]);
    expect([0, 1, 2, 3, 4, 5].map((h) => groupOf(h, 6, 3))).toEqual([0, 0, 1, 1, 2, 2]);
  });
});

describe('arrowHead', () => {
  it('points at the end and stops the line at the base', () => {
    const a = arrowHead(0, 0, 10, 0, 4);
    expect(a.points).toBe('10,0 6,2 6,-2');
    expect(a.base).toEqual({ x: 6, y: 0 });
  });
  it('works for vertical arrows', () => {
    expect(arrowHead(0, 0, 0, 10, 4).base).toEqual({ x: 0, y: 6 });
  });
});

describe('headShareLayout', () => {
  it('links each query head to the center of its group', () => {
    const s = headShareLayout(8, 2);
    expect(s.qs).toEqual(spread(8, HS.PAD, HS.W - HS.PAD));
    expect(s.kvs).toHaveLength(2);
    expect(s.kvs[0]).toBeCloseTo((s.qs[0] + s.qs[3]) / 2, 6);
    expect(s.kvs[1]).toBeCloseTo((s.qs[4] + s.qs[7]) / 2, 6);
    expect(s.links.map((l) => l.to)).toEqual([0, 0, 0, 0, 1, 1, 1, 1].map((g) => s.kvs[g]));
    expect(s.latent).toBeNull();
  });
  it('gives MHA one K/V per head and MQA a single shared one', () => {
    expect(headShareLayout(8, 8).kvs).toEqual(headShareLayout(8, 8).qs);
    expect(headShareLayout(8, 1).kvs).toEqual([HS.W / 2]);
  });
  it('draws MLA as a latent bar plus one shared RoPE key', () => {
    const s = headShareLayout(8, 'latent');
    expect(s.latent).not.toBeNull();
    expect(s.kvs).toHaveLength(1);
    expect(s.links).toHaveLength(8);
    for (const l of s.links) {
      expect(l.to).toBeGreaterThanOrEqual(s.latent!.x);
      expect(l.to).toBeLessThanOrEqual(s.latent!.x + s.latent!.w);
    }
  });
  it('rejects K/V counts that do not divide the heads', () => {
    expect(() => headShareLayout(8, 3)).toThrow('kv must be a positive integer that divides heads (heads=8, kv=3)');
    expect(() => headShareLayout(8, 0)).toThrow('divides heads');
    expect(() => headShareLayout(0, 1)).toThrow('heads must be a positive integer');
  });
});

describe('clampStep', () => {
  it('keeps the step inside [0, total - 1]', () => {
    expect(clampStep(-1, 3)).toBe(0);
    expect(clampStep(1, 3)).toBe(1);
    expect(clampStep(5, 3)).toBe(2);
    expect(clampStep(0, 0)).toBe(0);
  });
});
