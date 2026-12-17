import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { KvTierPlot } from '../../src/components/viz/KvTierExplorer';
import { prefillOne } from '../../src/lib/prefill-decode';
import { crossover, fmtDur, fmtTokens, KT, KT_LINKS, KT_MODELS, KT_X_TICKS, KT_Y_TICKS, ktX, ktY, kvPerToken, loadTime, recomputeTime } from '../../src/lib/kv-tiered-cache';

const [HOST, RDMA, DISK] = KT_LINKS;
const [GQA, MHA] = KT_MODELS;
const v = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('kv-tiered-cache data', () => {
  it('KV per token: 128 KiB with 8 KV heads, 512 KiB with 32', () => {
    expect(KT_MODELS.map(kvPerToken)).toEqual([131072, 524288]);
  });
  it('loading is bytes over bandwidth: 16K tokens of the GQA model from the disk take 0.537 s, from host memory 67.1 ms', () => {
    expect(loadTime(16384, DISK, GQA)).toBeCloseTo(0.536870912, 9);
    expect(loadTime(16384, HOST, GQA)).toBeCloseTo(0.067108864, 9);
    expect(loadTime(16384, RDMA, MHA)).toBeCloseTo(0.687194767, 8);
  });
  it('recomputing the GQA model is the TTFT of prefill-decode; the MHA model only writes more KV and stays compute bound', () => {
    for (const T of [1024, 16384, 131072]) {
      expect(recomputeTime(T, GQA)).toBe(prefillOne(T).ttft);
      expect(recomputeTime(T, MHA)).toBe(recomputeTime(T, GQA));
    }
    expect(recomputeTime(16384, GQA)).toBeCloseTo(0.55421, 4);
  });
  it('a short prefix recomputes at the weight read and the KV write, so there the MHA model takes longer', () => {
    expect(recomputeTime(16, GQA)).toBeCloseTo(16e9 / 4e12 + (16 * 131072) / 4e12, 12);
    expect(recomputeTime(16, MHA) - recomputeTime(16, GQA)).toBeCloseTo((16 * (524288 - 131072)) / 4e12, 12);
  });
  it('recompute over load grows with the prefix length for every model and link', () => {
    for (const m of KT_MODELS)
      for (const l of KT_LINKS) {
        const r = KT_X_TICKS.map((T) => recomputeTime(T, m) / loadTime(T, l, m));
        for (let i = 1; i < r.length; i++) expect(r[i]).toBeGreaterThan(r[i - 1]);
      }
  });
  it('crossover: only the disk for GQA (about 13,964 tokens) and RDMA and the disk for MHA; host memory always loads faster', () => {
    expect(KT_MODELS.map((m) => KT_LINKS.map((l) => crossover(l, m)?.toFixed(1) ?? null))).toEqual([
      [null, null, '13963.8'],
      [null, '34963.8', '238963.8'],
    ]);
    // 交点上两边一样快，往两边各走一点，快慢就换过来
    for (const [l, m] of [[DISK, GQA], [RDMA, MHA]] as const) {
      const x = crossover(l, m)!;
      expect(loadTime(x, l, m)).toBeCloseTo(recomputeTime(x, m), 9);
      expect(loadTime(x * 0.9, l, m)).toBeGreaterThan(recomputeTime(x * 0.9, m));
      expect(loadTime(x * 1.1, l, m)).toBeLessThan(recomputeTime(x * 1.1, m));
    }
  });
  it('formats: tokens in K, durations in 毫秒 below a second', () => {
    expect([1024, 16384, 13963.8, 131072].map(fmtTokens)).toEqual(['1K', '16K', '13.6K', '128K']);
    expect([0.0042, 0.5369, 2.5].map(fmtDur)).toEqual(['4.2 毫秒', '536.9 毫秒', '2.50 秒']);
  });
  it('the geometry fits: every curve inside the plot for every model and link, the ticks on the axes', () => {
    for (const m of KT_MODELS)
      for (const T of KT_X_TICKS) {
        for (const s of [recomputeTime(T, m), ...KT_LINKS.map((l) => loadTime(T, l, m))]) {
          expect(ktY(s)).toBeGreaterThanOrEqual(KT.Y1);
          expect(ktY(s)).toBeLessThanOrEqual(KT.Y0);
        }
      }
    expect(ktX(KT_X_TICKS[0])).toBe(KT.X0);
    expect(ktX(KT_X_TICKS[7])).toBe(KT.X1);
    expect(ktY(KT_Y_TICKS[0])).toBeCloseTo(KT.Y0, 9);
    expect(ktY(KT_Y_TICKS[5])).toBeCloseTo(KT.Y1, 9);
    expect(ktX(16384)).toBeCloseTo(KT.X0 + ((KT.X1 - KT.X0) * 4) / 7, 9);
    expect(ktY(0.1)).toBeCloseTo(KT.Y0 - ((KT.Y0 - KT.Y1) * 2) / 5, 9);
  });
});

describe('KvTierPlot', () => {
  it('the default: 16K tokens of the GQA model from the disk load faster than they recompute, past the crossover', () => {
    const html = renderToStaticMarkup(<KvTierPlot T={16384} link={DISK} model={GQA} />);
    expect([v(html, 'load'), v(html, 're'), v(html, 'faster'), v(html, 'cross')]).toEqual(['536.9 毫秒', '554.2 毫秒', '读回更快', '13.6K']);
    expect(count(html, /class="kvt__cross"/g)).toBe(1);
    expect(count(html, /class="kvt__other"/g)).toBe(2);
    expect(count(html, /data-hl="cross"/g)).toBe(2);
    expect(html).toContain('读回：16K × 128 KiB ÷ 4 GB/s = ');
    expect(html).not.toContain('<!-- -->');
  });
  it('a short prefix from the disk recomputes faster', () => {
    const html = renderToStaticMarkup(<KvTierPlot T={4096} link={DISK} model={GQA} />);
    expect([v(html, 'load'), v(html, 're'), v(html, 'faster')]).toEqual(['134.2 毫秒', '116.6 毫秒', '重算更快']);
  });
  it('host memory has no crossover: no marker, no cross key, and the readout says loading always wins', () => {
    const html = renderToStaticMarkup(<KvTierPlot T={131072} link={HOST} model={MHA} />);
    expect(count(html, /class="kvt__cross"/g)).toBe(0);
    expect(count(html, /data-hl="cross"/g)).toBe(0);
    expect(v(html, 'cross')).toBe('多长都是读回快');
    expect(v(html, 'faster')).toBe('读回更快');
  });
  it('a crossover beyond 128K is named in the readout but not drawn', () => {
    const html = renderToStaticMarkup(<KvTierPlot T={131072} link={DISK} model={MHA} />);
    expect(v(html, 'cross')).toBe('233.4K');
    expect(count(html, /class="kvt__cross"/g)).toBe(0);
    expect(v(html, 'faster')).toBe('重算更快');
    expect(html).not.toContain('<!-- -->');
  });
  it('links: the recompute curve and its readout under recompute, the load curve and its readout under load', () => {
    const html = renderToStaticMarkup(<KvTierPlot T={16384} link={RDMA} model={MHA} />);
    expect(count(html, /data-hl="recompute"/g)).toBe(3);
    expect(count(html, /data-hl="load"/g)).toBe(3);
    expect(html).toContain(`viewBox="0 0 ${KT.W} ${KT.H}"`);
  });
});
