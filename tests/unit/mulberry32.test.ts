import { describe, expect, it } from 'vitest';
import { mulberry32 } from '../../src/lib/mulberry32';

const take = (seed: number, n: number) => {
  const rng = mulberry32(seed);
  return Array.from({ length: n }, rng);
};

describe('mulberry32', () => {
  it('gives the same first numbers as solutions/rl-basics/mulberry32.py for seeds 1 and 2026', () => {
    expect(take(1, 5)).toEqual([0.6270739405881613, 0.002735721180215478, 0.5274470399599522, 0.9810509674716741, 0.9683778982143849]);
    expect(take(2026, 3)).toEqual([0.45540769933722913, 0.30849614599719644, 0.6611574492417276]);
  });
  it('the same seed repeats, another seed does not, and every number is in [0, 1)', () => {
    expect(take(7, 20)).toEqual(take(7, 20));
    expect(take(8, 20)).not.toEqual(take(7, 20));
    const xs = take(3, 10000);
    expect(Math.min(...xs)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...xs)).toBeLessThan(1);
    const mean = xs.reduce((s, x) => s + x, 0) / xs.length;
    expect(mean).toBeGreaterThan(0.49);
    expect(mean).toBeLessThan(0.51);
  });
});
