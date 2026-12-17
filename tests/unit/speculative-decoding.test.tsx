import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { SpecDecodePlot } from '../../src/components/viz/SpecDecodeExplorer';
import { SD, SD_A, SD_C, SD_G, sdBest, sdCycle, sdLengths, sdSpeedup, sdTokens, sdX, sdY } from '../../src/lib/speculative-decoding';

const v = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const ALPHAS = Array.from({ length: (SD_A.max - SD_A.min) / SD_A.step + 1 }, (_, i) => (SD_A.min + i * SD_A.step) / 100);
const COSTS = Array.from({ length: (SD_C.max - SD_C.min) / SD_C.step + 1 }, (_, i) => (SD_C.min + i * SD_C.step) / 100);

describe('speculative-decoding expectations', () => {
  it('tokens per round: (1 − α^(γ+1)) / (1 − α); one token with no draft, γ + 1 when everything is accepted', () => {
    expect(sdTokens(0.8, 4)).toBeCloseTo(3.3616, 12);
    expect(sdTokens(0.6, 1)).toBeCloseTo(1.6, 12);
    expect(sdTokens(0.8, 0)).toBe(1);
    expect(sdTokens(1, 5)).toBe(6);
  });
  it('the number of tokens per round has a truncated geometric distribution whose mean is the formula', () => {
    for (const a of [0.5, 0.8, 0.95]) {
      for (let g = 1; g <= SD_G.max; g++) {
        const d = sdLengths(a, g);
        expect(d).toHaveLength(g + 1);
        expect(d.reduce((x, y) => x + y, 0)).toBeCloseTo(1, 12);
        expect(d.reduce((x, p, i) => x + (i + 1) * p, 0)).toBeCloseTo(sdTokens(a, g), 12);
      }
    }
  });
  it('the speedup τ / (γc + 1) and the best draft length on the default and a few other settings', () => {
    expect(sdCycle(4, 0.1)).toBeCloseTo(1.4, 12);
    expect(sdSpeedup(0.8, 4, 0.1)).toBeCloseTo(2.401143, 6);
    expect(sdBest(0.8, 0.1)).toBe(6);
    expect(sdSpeedup(0.8, 6, 0.1)).toBeCloseTo(2.46964, 5);
    expect(sdBest(0.6, 0.1)).toBe(3);
    expect(sdBest(0.9, 0.05)).toBe(8);
    expect(sdBest(0.5, 0.3)).toBe(1);
    // 并列时取小的 γ：α 0.5、c 0.2 时 γ 1 和 γ 2 都是 1.25
    expect(sdBest(0.5, 0.2)).toBe(1);
    expect(sdBest(0.9, 0.05, 20)).toBe(13);
    expect(sdBest(0.9, 0.05, 12)).toBe(12);
    expect(sdSpeedup(0.5, 1, 0.5)).toBeCloseTo(1, 12);
  });
  it('with no draft cost the speedup grows with γ; with γ = 1 there is a speedup exactly when α > c (2211.17192 corollary 3.9)', () => {
    for (const a of ALPHAS) for (let g = 1; g < SD_G.max; g++) expect(sdSpeedup(a, g + 1, 0)).toBeGreaterThan(sdSpeedup(a, g, 0));
    for (const a of ALPHAS) for (const c of COSTS) expect(sdSpeedup(a, 1, c) > 1 + 1e-12, `${a} ${c}`).toBe(a > c + 1e-12);
  });
  it('the geometry fits: every bar and point inside the plot for every slider value', () => {
    const top = Math.max(...ALPHAS.map((a) => sdTokens(a, SD_G.max)));
    expect(top).toBeLessThan(SD.YMAX);
    expect(sdY(top)).toBeGreaterThan(SD.Y1);
    expect(sdX(1) - SD.BAR / 2).toBeGreaterThan(SD.X0);
    expect(sdX(SD_G.max) + SD.BAR / 2).toBeLessThan(SD.X1);
    expect(sdY(0)).toBe(SD.Y0);
  });
});

describe('SpecDecodePlot', () => {
  it('the default: τ 3.36 at γ 4, speedup 2.40, best γ 6 at 2.47', () => {
    const html = renderToStaticMarkup(<SpecDecodePlot alpha={0.8} gamma={4} c={0.1} />);
    expect([v(html, 'alpha'), v(html, 'gamma'), v(html, 'tau'), v(html, 'cost'), v(html, 'speedup'), v(html, 'best'), v(html, 'best-s')]).toEqual(['0.80', '4', '3.36', '1.40', '2.40', '6', '2.47']);
    expect(count(html, /class="sdx__bar[^"]*"/g)).toBe(8);
    expect(html).toMatch(/class="sdx__bar sdx__bar--on" data-g="4"/);
    expect(count(html, /class="sdx__dot[^"]*"/g)).toBe(8);
    expect(html).toContain(`class="sdx__best" data-hl="best" cx="${sdX(6)}"`);
    expect(html).not.toContain('不比逐个解码快');
    expect(html).not.toContain('<!-- -->');
  });
  it('one element per key in the plot, one readout row per key', () => {
    const html = renderToStaticMarkup(<SpecDecodePlot alpha={0.8} gamma={4} c={0.1} />);
    for (const key of ['tokens', 'speedup', 'best']) expect(count(html, new RegExp(`data-hl="${key}"`, 'g')), key).toBe(2);
    expect(count(html, /data-hl="accept"/g)).toBe(1);
    expect(count(html, /class="sdx__hit"/g)).toBe(1);
  });
  it('α = c = 0.5: the best is γ = 1 and it only breaks even, and no γ beats decoding one token at a time', () => {
    const html = renderToStaticMarkup(<SpecDecodePlot alpha={0.5} gamma={4} c={0.5} />);
    expect([v(html, 'tau'), v(html, 'speedup'), v(html, 'best'), v(html, 'best-s')]).toEqual(['1.94', '0.65', '1', '1.00']);
    expect(html).toContain('α 不大于 c，γ 取多少都不比逐个解码快');
  });
  it('α 0.95 with no draft cost: τ grows to 7.40 at γ 8 and the best is the longest draft', () => {
    const html = renderToStaticMarkup(<SpecDecodePlot alpha={0.95} gamma={8} c={0} />);
    expect([v(html, 'tau'), v(html, 'cost'), v(html, 'speedup'), v(html, 'best')]).toEqual(['7.40', '1.00', '7.40', '8']);
  });
});
