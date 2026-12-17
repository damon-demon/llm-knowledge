import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { HybridMemoryPlot } from '../../src/components/viz/HybridMemoryExplorer';
import { kvCacheBytes } from '../../src/lib/kv-cache';
import { decodeMemory, fmtBytes, fmtMode, fmtRatio, fmtT, HX, HY_LAYERS, HY_R, HY_T, kvSaving, layerBytes, layerKinds, layerX, RATIOS, stateBytes, STRIP_W, tokensOf, WINDOW } from '../../src/lib/hybrid-memory';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const GiB = 2 ** 30;
const MiB = 2 ** 20;
const LENGTHS = [12, 14, 17, 20].map(tokensOf);

describe('hybrid-memory data', () => {
  it('the six ratios give 24, 12, 6, 4, 3 and 0 full attention layers, the last layer of each group', () => {
    expect(RATIOS.map((r) => layerKinds(r, 'linear').filter((k) => k === 'full').length)).toEqual([24, 12, 6, 4, 3, 0]);
    expect(layerKinds(3, 'linear').flatMap((k, l) => (k === 'full' ? [l + 1] : []))).toEqual([4, 8, 12, 16, 20, 24]);
    expect(new Set(layerKinds(3, 'swa'))).toEqual(new Set(['full', 'swa']));
    expect(new Set(layerKinds(null, 'linear'))).toEqual(new Set(['linear']));
  });
  it('one full layer keeps 4 KiB per token; a linear layer keeps 1 MiB whatever the length; a SWA layer keeps at most the window', () => {
    expect(layerBytes('full', 1)).toBe(4096);
    expect(stateBytes()).toBe(MiB);
    for (const T of LENGTHS) expect(layerBytes('linear', T)).toBe(MiB);
    expect(layerBytes('swa', tokensOf(17))).toBe(layerBytes('full', WINDOW));
    expect(decodeMemory(0, 'linear', tokensOf(17)).baseline).toBe(kvCacheBytes({ layers: 24, kvHeads: 8, headDim: 128, tokens: 2 ** 17, batch: 1, bytesPerValue: 2 }));
    expect(decodeMemory(0, 'linear', tokensOf(17)).baseline).toBe(12 * GiB);
    expect(decodeMemory(0, 'linear', tokensOf(20)).baseline).toBe(96 * GiB);
  });
  it('with linear layers the KV cache shrinks by exactly r / (r + 1): 3 : 1 is 75% at every length', () => {
    for (const T of LENGTHS) {
      expect(RATIOS.map((r) => kvSaving(decodeMemory(r, 'linear', T)))).toEqual([0, 1 / 2, 3 / 4, 5 / 6, 7 / 8, 1]);
    }
    const m = decodeMemory(3, 'linear', tokensOf(17));
    expect(m).toMatchObject({ nFull: 6, nOther: 18, full: 3 * GiB, swa: 0, linear: 18 * MiB, kv: 3 * GiB });
  });
  it('with no full attention layer the memory does not depend on the length', () => {
    for (const T of LENGTHS) expect(decodeMemory(null, 'linear', T)).toMatchObject({ kv: 0, linear: 24 * MiB });
    for (const T of LENGTHS) expect(decodeMemory(null, 'swa', T).kv).toBe(24 * 16 * MiB);
  });
  it('SWA saves nothing while the window covers the context, and less than linear layers once it does not', () => {
    for (const r of RATIOS) expect(kvSaving(decodeMemory(r, 'swa', WINDOW))).toBe(0);
    const m = decodeMemory(3, 'swa', tokensOf(17));
    expect(m).toMatchObject({ full: 3 * GiB, swa: 18 * 16 * MiB, linear: 0 });
    expect(kvSaving(m)).toBe(1 - (6 + 18 / 32) / 24);
    expect(kvSaving(m)).toBeLessThan(kvSaving(decodeMemory(3, 'linear', tokensOf(17))));
  });
  it('formats the slider values and the sizes', () => {
    expect([12, 13, 17, 19, 20].map(fmtT)).toEqual(['4K', '8K', '128K', '512K', '1M']);
    expect(RATIOS.map((_, i) => fmtRatio(i))).toEqual(['0 : 1', '1 : 1', '3 : 1', '5 : 1', '7 : 1', '没有 full']);
    expect([0, 1].map(fmtMode)).toEqual(['线性层', 'SWA 层']);
    expect([3 * GiB, 288 * MiB, MiB, 1.5 * MiB].map(fmtBytes)).toEqual(['3.00 GiB', '288 MiB', '1 MiB', '1.5 MiB']);
    expect(HY_R.initial).toBe(2);
    expect(fmtT(HY_T.initial)).toBe('128K');
  });
  it('the layer strip and the bars fit in the board', () => {
    expect(STRIP_W).toBe(310);
    expect(layerX(HY_LAYERS - 1) + HX.CELL).toBe(HX.X0 + STRIP_W);
    expect(HX.X0 + HX.BAR_W).toBe(HX.X0 + STRIP_W);
    expect(HX.X0 + STRIP_W).toBeLessThanOrEqual(HX.W - 4);
    expect(HX.Y0 + HX.LAYER_H).toBeLessThan(HX.BAR1_Y - 14);
    expect(HX.BAR1_Y + HX.BAR_H).toBeLessThan(HX.BAR2_Y - 14);
    expect(HX.BAR2_Y + HX.BAR_H).toBeLessThanOrEqual(HX.H - 4);
  });
});

describe('HybridMemoryPlot', () => {
  it('3 : 1 with linear layers at 128K: 6 full layers, 18 linear layers, a quarter of the KV cache', () => {
    const out = renderToStaticMarkup(<HybridMemoryPlot r={3} mode="linear" T={2 ** 17} />);
    expect(out).toContain('<div class="hyx" data-r="3" data-mode="linear" data-t="131072">');
    expect(count(out, /class="hyx__layer hyx__layer--full"/g)).toBe(6);
    expect(count(out, /class="hyx__layer hyx__layer--linear"/g)).toBe(18);
    expect(out).toContain('<g class="hyx__layers hyx__layers--full" data-hl="full">');
    expect(out).toContain('<g class="hyx__layers hyx__layers--linear" data-hl="state">');
    expect(out).toContain(`<rect class="hyx__seg hyx__seg--full" data-hl="full" data-w="0.25" x="${HX.X0}" y="${HX.BAR2_Y}" width="77.5"`);
    expect(out).not.toContain('hyx__seg--swa');
    expect(out).toContain('全 full attention 的 KV cache：12.00 GiB');
    expect(out).toContain('<p class="hyx__row" data-hl="full">full attention：<b data-v="nfull">6</b> 层，KV cache <b data-v="full">3.00 GiB</b></p>');
    expect(out).toContain('<p class="hyx__row" data-hl="state">线性层：<b data-v="nother">18</b> 层，状态 <b data-v="other">18 MiB</b>，和长度无关</p>');
    expect(out).toContain('<b data-v="saving">75.0%</b>');
    expect(out).not.toContain('<!-- -->');
  });
  it('3 : 1 with SWA layers at 128K: the SWA part of the bar is the window, not the context', () => {
    const out = renderToStaticMarkup(<HybridMemoryPlot r={3} mode="swa" T={2 ** 17} />);
    expect(count(out, /class="hyx__layer hyx__layer--swa"/g)).toBe(18);
    expect(out).toContain('<g class="hyx__layers hyx__layers--swa" data-hl="window">');
    expect(out).toContain('<rect class="hyx__seg hyx__seg--swa" data-hl="window" data-w="0.023" x="82.5"');
    expect(out).toContain('<p class="hyx__row" data-hl="window">SWA 层：<b data-v="nother">18</b> 层，KV cache <b data-v="other">288 MiB</b>，每层最多存 4K 个 token</p>');
    expect(out).toContain('<b data-v="saving">72.7%</b>');
    expect(out).not.toContain('<!-- -->');
  });
  it('all full attention and no full attention are the two ends', () => {
    const full = renderToStaticMarkup(<HybridMemoryPlot r={0} mode="linear" T={2 ** 12} />);
    expect(count(full, /class="hyx__layer hyx__layer--full"/g)).toBe(24);
    expect(full).not.toContain('hyx__layers--linear');
    expect(full).toContain('<b data-v="saving">0.0%</b>');
    const none = renderToStaticMarkup(<HybridMemoryPlot r={null} mode="linear" T={2 ** 20} />);
    expect(none).toContain('data-r="none"');
    expect(none).not.toContain('hyx__seg');
    expect(none).not.toContain('hyx__layers--full');
    expect(none).toContain('<b data-v="other">24 MiB</b>');
    expect(none).toContain('<b data-v="saving">100.0%</b>');
  });
});
