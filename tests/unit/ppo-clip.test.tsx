import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import PpoClipExplorer, { PpoClipPlots } from '../../src/components/viz/PpoClipExplorer';
import { clipObjective, clipSlope, DUAL_C, flatZones, gaeWeights, objectivePath, PC, pcY } from '../../src/lib/ppo-clip';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('clipObjective', () => {
  it('A > 0: follows ρA up to 1 + ε, then stays flat at (1 + ε)A; below 1 − ε it is not clipped', () => {
    expect(clipObjective(0.5, 1, 0.2)).toBeCloseTo(0.5, 12);
    expect(clipObjective(1.1, 1, 0.2)).toBeCloseTo(1.1, 12);
    expect(clipObjective(1.5, 1, 0.2)).toBeCloseTo(1.2, 12);
    expect(clipObjective(3, 2, 0.2)).toBeCloseTo(2.4, 12);
  });
  it('A < 0: flat at (1 − ε)A below 1 − ε, follows ρA above 1 + ε without a bound, and dual-clip stops it at c·A', () => {
    expect(clipObjective(0.5, -1, 0.2)).toBeCloseTo(-0.8, 12);
    expect(clipObjective(1.5, -1, 0.2)).toBeCloseTo(-1.5, 12);
    expect(clipObjective(3.5, -1, 0.2)).toBeCloseTo(-3.5, 12);
    expect(clipObjective(3.5, -1, 0.2, DUAL_C)).toBeCloseTo(-3, 12);
    expect(clipObjective(1.5, -1, 0.2, DUAL_C)).toBeCloseTo(-1.5, 12);
    // dual-clip 只在 A < 0 时起作用
    expect(clipObjective(3.5, 1, 0.2, DUAL_C)).toBeCloseTo(1.2, 12);
  });
  it('the slope is A where the objective moves and 0 where it is flat, matching a central difference', () => {
    const h = 1e-6;
    for (const adv of [1, -1])
      for (const eps of [0.1, 0.2, 0.3, 0.4])
        for (const dual of [undefined, DUAL_C])
          for (let i = 0; i < 35; i++) {
            const r = 0.05 + i / 10; // 0.05, 0.15, …：不落在拐点上
            const fd = (clipObjective(r + h, adv, eps, dual) - clipObjective(r - h, adv, eps, dual)) / (2 * h);
            expect(clipSlope(r, adv, eps, dual)).toBeCloseTo(fd, 6);
          }
  });
});

describe('flatZones and gaeWeights', () => {
  it('the zero-gradient zones sit right of 1 + ε when A > 0, left of 1 − ε (and right of c) when A < 0', () => {
    expect(flatZones(1, 0.2)).toEqual([{ from: 1.2, to: PC.X_MAX, kind: 'clip' }]);
    expect(flatZones(-1, 0.2, DUAL_C)).toEqual([
      { from: PC.X_MIN, to: 0.8, kind: 'clip' },
      { from: 3, to: PC.X_MAX, kind: 'dual' },
    ]);
  });
  it('λ = 0 keeps only δ_t, λ = 1 weights every step equally, and the weights sum to 1/(1 − λ)', () => {
    expect(gaeWeights(0, 4)).toEqual([1, 0, 0, 0]);
    expect(gaeWeights(1, 4)).toEqual([1, 1, 1, 1]);
    expect(gaeWeights(0.95, 16)[10]).toBeCloseTo(0.5987, 4);
    expect(gaeWeights(0.95, 2000).reduce((s, w) => s + w, 0)).toBeCloseTo(20, 6);
    expect(gaeWeights(0.5, 3, 0.9)).toEqual([1, 0.45, 0.45 ** 2]);
  });
});

describe('geometry', () => {
  it('puts 0 at the bottom when A > 0 and at the top when A < 0, and refuses values off the plot', () => {
    expect(pcY(0, 1)).toBe(PC.TOP + PC.PLOT_H);
    expect(pcY(0, -1)).toBe(PC.TOP);
    expect(pcY(PC.Y_SPAN, 1)).toBe(PC.TOP);
    expect(() => pcY(-0.5, 1)).toThrow(/outside/);
    expect(() => pcY(0.5, -1)).toThrow(/outside/);
    expect(objectivePath(1, 0.2)).toBe('M30,128 L93.09,102.4 L124.63,89.6 L306,89.6');
    expect(objectivePath(-1, 0.2, DUAL_C)).toBe('M30,41.6 L93.09,41.6 L124.63,54.4 L266.57,112 L306,112');
  });
});

describe('PpoClipPlots', () => {
  it('A > 0, ρ = 1.5: one shaded clip zone right of 1 + ε, the objective is capped at 1.2 and has no gradient', () => {
    const out = renderToStaticMarkup(<PpoClipPlots sign={1} eps={0.2} rho={1.5} lam={0.95} />);
    expect(out).toContain('<div class="pcx" data-sign="1" data-eps="0.2" data-rho="1.5" data-lam="0.95">');
    expect(out).toContain('<rect class="pcx__zone pcx__zone--clip" data-hl="clip" x="124.63" y="16" width="181.37" height="112">');
    expect(out).not.toContain('pcx__zone--dual');
    expect(out).not.toContain('data-hl="dual"');
    expect(out).toContain('目标 = <b data-v="obj">1.20</b> · 对 ρ 的梯度 <b data-v="slope">0.00</b>（<span data-v="state">被 clip，梯度为 0</span>）');
    expect(count(out, /<rect class="pcx__w" data-hl="lam"/g)).toBe(16);
    expect(out).toContain('data-l="10" data-w="0.599"');
    expect(out).toContain('第 10 步的权重 <b data-v="w10">0.60</b> · 权重之和 1/(1 − λ) = <b data-v="sum">20.0</b>');
  });
  it('A < 0, ρ = 1.5: min picks the lower ρA, so the update is not clipped (the pessimistic bound)', () => {
    const out = renderToStaticMarkup(<PpoClipPlots sign={-1} eps={0.2} rho={1.5} lam={0.95} />);
    expect(out).toContain('<rect class="pcx__zone pcx__zone--clip" data-hl="clip" x="30" y="16" width="63.09" height="112">');
    expect(out).toContain('<g class="pcx__dual" data-hl="dual">');
    expect(out).toContain('>c·A，c = 3</text>');
    expect(out).toContain('目标 = <b data-v="obj">−1.50</b> · 对 ρ 的梯度 <b data-v="slope">−1.00</b>（<span data-v="state">没被 clip</span>）');
  });
  it('A < 0, ρ = 3.5: dual-clip holds the objective at c·A = −3; λ = 0 leaves only the first bar', () => {
    const out = renderToStaticMarkup(<PpoClipPlots sign={-1} eps={0.2} rho={3.5} lam={0} />);
    expect(out).toContain('<rect class="pcx__zone pcx__zone--dual" data-hl="dual" x="266.57" y="16" width="39.43" height="112">');
    expect(out).toContain('目标 = <b data-v="obj">−3.00</b> · 对 ρ 的梯度 <b data-v="slope">0.00</b>（<span data-v="state">被 dual-clip，梯度为 0</span>）');
    expect(count(out, /height="52"/g)).toBe(1);
    expect(out).toContain('第 10 步的权重 <b data-v="w10">0.00</b> · 权重之和 1/(1 − λ) = <b data-v="sum">1.0</b>');
  });
});

describe('PpoClipExplorer', () => {
  it('starts with A > 0, ε = 0.2, ρ = 1.5 and λ = 0.95', () => {
    const out = renderToStaticMarkup(<PpoClipExplorer />);
    expect(out).toContain('<div class="pcx" data-sign="1" data-eps="0.2" data-rho="1.5" data-lam="0.95">');
    for (const v of ['A &gt; 0', '0.2', '1.5', '0.95']) expect(out).toContain(`aria-valuetext="${v}"`);
  });
});
