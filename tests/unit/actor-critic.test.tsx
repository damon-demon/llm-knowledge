import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { ActorCriticPlot } from '../../src/components/viz/ActorCriticExplorer';
import {
  AC_T,
  ACX,
  acBest,
  acCritic,
  acCurves,
  acCX,
  acError,
  acFmt,
  acPath,
  acReturnText,
  acValue,
  acX,
  acY,
  acYMax,
} from '../../src/lib/actor-critic';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('the n-step return on the chain', () => {
  it('the true values are (8 − t)/2, and the critic error grows with the steps left', () => {
    expect([0, 1, 4, 8].map((t) => acValue(t))).toEqual([4, 3.5, 2, 0]);
    expect(acCritic(0, 1, 0.5, 1)).toBeCloseTo(5.5, 12);
    expect(acCritic(4, 1, 0.5, -1)).toBeCloseTo(2.25, 12);
    expect(acCritic(AC_T, 2, 2, 1)).toBe(0);
  });

  it('the bias is (8 − n)/8 · Δ and the variance n/4 + ((8 − n)/8)²σ², for every n', () => {
    for (const [d, s] of [
      [0, 0],
      [1, 1],
      [0.3, 1.7],
      [2, 0.4],
    ]) {
      for (let n = 1; n <= AC_T; n++) {
        const e = acError(n, d, s);
        const w = (AC_T - n) / AC_T;
        expect(e.bias).toBeCloseTo(w * d, 12);
        expect(e.variance).toBeCloseTo(n / 4 + w * w * s * s, 12);
        expect(e.mse).toBeCloseTo(e.bias ** 2 + e.variance, 12);
      }
    }
  });

  it('an exact critic gives the same expectation for every n, and n = 8 is the Monte Carlo return whatever the critic', () => {
    for (let n = 1; n <= AC_T; n++) expect(acError(n, 0, 0).mean).toBeCloseTo(4, 12);
    for (const [d, s] of [
      [0, 0],
      [2, 2],
      [0.7, 1.1],
    ]) {
      const mc = acError(AC_T, d, s);
      expect(mc.bias).toBeCloseTo(0, 12);
      expect(mc.variance).toBeCloseTo(2, 12);
    }
  });

  it('the best n is 1 for an exact critic and moves towards 8 as the critic gets worse', () => {
    expect(acCurves(1, 1).mse.map((m) => m.toFixed(5))).toEqual(['1.78125', '1.62500', '1.53125', '1.50000', '1.53125', '1.62500', '1.78125', '2.00000']);
    expect(acCurves(0, 0).mse.map((m) => m.toFixed(2))).toEqual(['0.25', '0.50', '0.75', '1.00', '1.25', '1.50', '1.75', '2.00']);
    expect(acBest(0, 0)).toBe(1);
    expect(acBest(0, 1)).toBe(1);
    expect(acBest(1, 1)).toBe(4);
    expect(acBest(2, 2)).toBe(7);
    // critic 差时 TD 目标比蒙特卡洛回报还差：Δ = σ = 2 时 6.375 对 2
    expect(acError(1, 2, 2).mse).toBeCloseTo(6.375, 12);
    // Δ² + σ² = c 时 MSE 最小在 n = 8(1 − 1/c) 附近（c ≤ 16/13 时最好的是 n = 1）；c = 3.2 时 n = 5 和 6 一样（1.7），取小的
    expect(acError(5, 0.8, 1.6).mse).toBeCloseTo(1.7, 12);
    expect(acError(6, 0.8, 1.6).mse).toBeCloseTo(1.7, 12);
    expect(acBest(0.8, 1.6)).toBe(5);
    expect(acBest(1.6, 0.8)).toBe(5);
  });
});

describe('the figure', () => {
  it('keeps the chain and the curves inside the board', () => {
    expect(acCX(0) - ACX.R).toBeGreaterThan(0);
    expect(acCX(AC_T) + ACX.R).toBeLessThan(ACX.W);
    expect(acX(1)).toBe(ACX.X0);
    expect(acX(AC_T)).toBe(ACX.X1);
    expect(acY(0, 2)).toBe(ACX.Y0);
    expect(acY(2, 2)).toBe(ACX.Y1);
    expect(acYMax(0, 0)).toBe(2);
    expect(acYMax(1, 1)).toBe(2);
    expect(acYMax(2, 0)).toBe(4);
    expect(acYMax(2, 2)).toBe(8);
    expect(Math.max(...acCurves(2, 2).mse)).toBeLessThanOrEqual(8);
  });

  it('reads out the n-step return at Δ = 1, σ = 1, n = 4', () => {
    const html = renderToStaticMarkup(<ActorCriticPlot offset={1} sigma={1} n={4} />);
    expect(read(html, 'mean')).toBe('4.500');
    expect(read(html, 'mse')).toBe('1.500');
    expect(read(html, 'bias')).toBe('0.500');
    expect(read(html, 'bias2')).toBe('0.250');
    expect(read(html, 'var')).toBe('1.250');
    expect(read(html, 'mse1')).toBe('1.781');
    expect(read(html, 'mse8')).toBe('2.000');
    expect(read(html, 'best')).toBe('4');
    expect(read(html, 'bestmse')).toBe('1.500');
    expect(html).toContain('r₀ + … + r₃ + V̂(s₄) 的期望');
    expect(html).toContain('data-ymax="2"');
  });

  it('moves the critic box with n, and the best n with the critic', () => {
    const bad = renderToStaticMarkup(<ActorCriticPlot offset={2} sigma={2} n={8} />);
    expect(read(bad, 'mean')).toBe('4.000');
    expect(read(bad, 'mse')).toBe('2.000');
    expect(read(bad, 'mse1')).toBe('6.375');
    expect(read(bad, 'best')).toBe('7');
    expect(read(bad, 'bestmse')).toBe('1.875');
    expect(bad).toContain('data-ymax="8"');
    expect(bad).toContain('>终点<');
    const good = renderToStaticMarkup(<ActorCriticPlot offset={0} sigma={0} n={1} />);
    expect(read(good, 'mse')).toBe('0.250');
    expect(read(good, 'best')).toBe('1');
    expect(good).toContain('>V̂(s₁)<');
    expect(acReturnText(1)).toBe('r₀ + V̂(s₁)');
    expect(acReturnText(2)).toBe('r₀ + r₁ + V̂(s₂)');
    expect(acReturnText(8)).toBe('r₀ + … + r₇');
    // 主色的边正好 n 条
    expect(count(good, /acx__edge acx__edge--on/g)).toBe(1);
    expect(count(bad, /acx__edge acx__edge--on/g)).toBe(8);
    expect(bad).toContain(`<circle class="acx__best" cx="${acX(7)}" cy="${acY(1.875, 8)}"`);
  });

  it('links the curves, the chain and the readouts by key, with transparent hit paths on the thin lines', () => {
    const html = renderToStaticMarkup(<ActorCriticPlot offset={1} sigma={1} n={4} />);
    for (const key of ['td', 'nstep', 'bias', 'var']) expect(count(html, new RegExp(`data-hl="${key}"`, 'g')), key).toBe(2);
    expect(count(html, /class="acx__hit"/g)).toBe(2);
    expect(count(html, /class="acx__hitbox"/g)).toBe(1);
    // 哪条曲线是哪条：偏差平方、方差、均方误差各画自己的值（Δ = σ = 1 时纵轴上限是 2）
    const c = acCurves(1, 1);
    const d = (v: number[]) => `<path class="acx__hit" d="${acPath(v, 2)}"></path><path class="acx__curve" d="${acPath(v, 2)}"></path>`;
    expect(html).toContain(`<g class="acx__bias" data-hl="bias">${d(c.bias2)}`);
    expect(html).toContain(`<g class="acx__var" data-hl="var">${d(c.variance)}`);
    expect(html).toContain(`<path class="acx__curve acx__mse" d="${acPath(c.mse, 2)}"`);
    expect(acFmt(-0.0004)).toBe('0.000');
    expect(acFmt(1.5, 1)).toBe('1.5');
  });
});
