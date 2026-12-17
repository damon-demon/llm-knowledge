import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { MoeInferencePlot } from '../../src/components/viz/MoeInferenceExplorer';
import {
  a2aBytesPerToken,
  activeExperts,
  epGpus,
  fmtNum,
  gpuLoads,
  MI,
  MI_E,
  MI_RIDGE,
  MI_SEP_MAX,
  MI_TICKS,
  miBarW,
  miGpuH,
  miRun,
  miX,
  miY,
  selectProbs,
  skewRanks,
  tokensPerExpert,
} from '../../src/lib/moe-inference';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (h: string, key: string) => h.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const sum = (xs: readonly number[]) => xs.reduce((s, x) => s + x, 0);
const plot = (e: number, k: number, b: number, g: number, skew: number) => renderToStaticMarkup(<MoeInferencePlot e={e} k={k} b={b} g={g} skew={skew} />);

describe('moe-inference routing', () => {
  it('uniform routing: every expert is picked with probability k / E, so it gets Bk / E tokens', () => {
    expect(selectProbs(256, 8, false)).toEqual(new Array(256).fill(1 / 32));
    expect(tokensPerExpert(selectProbs(256, 8, false), 64)).toEqual(new Array(256).fill(2));
    expect(tokensPerExpert(selectProbs(8, 1, false), 1)).toEqual(new Array(8).fill(0.125));
  });

  it('the ranks of the skewed routing are a fixed shuffle of 0 to E − 1', () => {
    for (const E of MI_E) expect([...skewRanks(E)].sort((a, b) => a - b)).toEqual(Array.from({ length: E }, (_, e) => e));
    expect(skewRanks(8)).toEqual([2, 1, 6, 3, 4, 7, 0, 5]);
    expect(skewRanks(16)).toEqual([2, 12, 8, 7, 1, 4, 9, 0, 15, 10, 11, 13, 6, 3, 14, 5]);
  });

  it('skewed routing: the probabilities add up to k, none above 1, hotter ranks get more, and k = E picks everything', () => {
    for (const E of MI_E) {
      for (const k of [1, 2, 8]) {
        const q = selectProbs(E, k, true);
        expect(sum(q)).toBeCloseTo(k, 9);
        expect(Math.max(...q)).toBeLessThanOrEqual(1);
        const rank = skewRanks(E);
        const byRank = [...q.keys()].sort((a, b) => rank[a] - rank[b]).map((e) => q[e]);
        for (let r = 1; r < E; r++) expect(byRank[r]).toBeLessThanOrEqual(byRank[r - 1]);
      }
    }
    expect(selectProbs(8, 8, true)).toEqual(new Array(8).fill(1));
    // E = 256、k = 8：名次 0 的 8 / H_256 · 1 > 1 截到 1，剩下的 7 按 1 / (名次 + 1) 分
    const q = selectProbs(256, 8, true);
    const rank = skewRanks(256);
    expect(q[rank.indexOf(0)]).toBe(1);
    expect(q.filter((p) => p === 1)).toHaveLength(1);
    expect(q[rank.indexOf(1)]).toBeCloseTo(0.683014, 6);
    expect(q[rank.indexOf(2)]).toBeCloseTo(0.455343, 6);
  });

  it('active experts: k at batch 1, all of them at a large batch, E(1 − (1 − k/E)^B) when uniform', () => {
    expect(activeExperts(selectProbs(256, 8, false), 1)).toBeCloseTo(8, 9);
    expect(activeExperts(selectProbs(256, 8, true), 1)).toBeCloseTo(8, 9);
    expect(activeExperts(selectProbs(256, 8, false), 64)).toBeCloseTo(256 * (1 - (31 / 32) ** 64), 9);
    expect(activeExperts(selectProbs(256, 8, false), 64)).toBeCloseTo(222.4425, 4);
    expect(activeExperts(selectProbs(256, 8, true), 4096)).toBeCloseTo(256, 6);
  });

  it('expert parallelism: experts go to the GPUs in contiguous runs of E / G, at most one GPU per expert', () => {
    expect(epGpus(8, 64)).toBe(8);
    expect(epGpus(256, 8)).toBe(8);
    expect(gpuLoads([1, 2, 3, 4, 5, 6, 7, 8], 4)).toEqual([3, 7, 11, 15]);
    expect(gpuLoads([1, 2, 3, 4], 1)).toEqual([10]);
  });

  it('all-to-all: dispatch and combine send k hidden vectors in BF16, (G − 1) / G of them to other GPUs', () => {
    expect(a2aBytesPerToken(8, 1)).toBe(0);
    expect(a2aBytesPerToken(8, 8)).toBe(200704);
    expect(a2aBytesPerToken(8, 64)).toBe(2 * 8 * 7168 * 2 * (63 / 64));
    expect(a2aBytesPerToken(4, 8)).toBe(a2aBytesPerToken(8, 8) / 2);
  });

  it('the default (E = 256, k = 8, batch 64, 8 GPUs, uniform): 2 tokens per expert, about 222 active, intensity 2.3, 196 KiB per token', () => {
    const r = miRun(5, 8, 6, 3, 0);
    expect(r.meanTokens).toBe(2);
    expect(r.active).toBeCloseTo(222.4425, 4);
    expect(r.intensity).toBeCloseTo(2.30172, 5);
    expect(r.maxTokens).toBe(2);
    expect(r.loads).toEqual(new Array(8).fill(64));
    expect(r.imbalance).toBe(1);
    expect(r.a2aToken / 1024).toBe(196);
    expect(r.a2aStep / 2 ** 20).toBe(12.25);
  });

  it('skewed: the hottest expert gets the whole batch, fewer experts are active, the busiest GPU is 1.62 times the mean', () => {
    const r = miRun(5, 8, 6, 3, 1);
    expect(r.meanTokens).toBe(2);
    expect(r.maxTokens).toBe(64);
    expect(r.active).toBeCloseTo(145.1478, 4);
    expect(r.intensity).toBeCloseTo(3.52744, 5);
    expect(sum(r.loads)).toBeCloseTo(512, 9);
    expect(r.imbalance).toBeCloseTo(1.623622, 6);
    // 64 张卡、batch 4096：每张卡 4 个 expert，最热的 expert 分到全部 4096 个 token，它所在的卡最忙
    const wide = miRun(5, 8, 12, 6, 1);
    expect(wide.imbalance).toBeCloseTo(8.16582, 5);
    expect(wide.intensity).toBeCloseTo(128, 6);
  });

  it('more GPUs than experts: one expert per GPU, only E GPUs used; batch 4096 on 8 experts is past the ridge', () => {
    const r = miRun(0, 8, 12, 6, 0);
    expect(r.gpus).toBe(8);
    expect(r.intensity).toBe(4096);
    expect(r.intensity).toBeGreaterThan(MI_RIDGE);
    expect(r.a2aToken / 1024).toBe(196);
    expect(miRun(5, 8, 12, 6, 0).intensity).toBeCloseTo(128, 6);
  });

  it('readouts: whole numbers from 100 up, three significant digits below', () => {
    expect(fmtNum(222.4425)).toBe('222');
    expect(fmtNum(4096)).toBe('4096');
    expect(fmtNum(128.0000000017)).toBe('128');
    expect(fmtNum(2.301718)).toBe('2.3');
    expect(fmtNum(0.00390625)).toBe('0.00391');
    expect(fmtNum(12.25)).toBe('12.3');
    expect(fmtNum(99.96)).toBe('100');
  });

  it('the geometry: 16 octaves from 1/16 to 4096 between the top and the base, bars that tile the width, GPU bars scaled to the busiest', () => {
    expect(miY(4096)).toBeCloseTo(MI.TOP, 9);
    expect(miY(1 / 16)).toBeCloseTo(MI.BASE, 9);
    expect(miY(1 / 1024)).toBe(MI.BASE);
    expect(MI_TICKS.map(miY)).toEqual([74, 54, 34, 14]);
    for (const E of MI_E) expect(miX(E, E)).toBeCloseTo(MI.X1, 9);
    expect(miBarW(256)).toBe(1);
    expect(miGpuH(5, 10)).toBe((MI.G_BASE - MI.G_TOP) / 2);
    expect(MI_RIDGE).toBe(150);
  });
});

describe('MoeInferencePlot', () => {
  it('the default: one bar per expert, a separator between GPUs, one bar per GPU, and the four readouts', () => {
    const h = plot(5, 8, 6, 3, 0);
    expect(count(h, /class="mie__bar( mie__bar--hot)?"/g)).toBe(256);
    expect(count(h, /mie__bar--hot/g)).toBe(0);
    expect(count(h, /class="mie__sep"/g)).toBe(7);
    expect(count(h, /class="mie__gpu"/g)).toBe(8);
    expect(count(h, /class="mie__hit"/g)).toBe(2);
    expect([v(h, 'mean'), v(h, 'active'), v(h, 'per')]).toEqual(['2', '222', '2.3']);
    expect([v(h, 'ai'), v(h, 'max'), v(h, 'bound')]).toEqual(['2.3', '2', '受显存带宽限制']);
    expect([v(h, 'epg'), v(h, 'imb')]).toEqual(['32', '1']);
    expect([v(h, 'a2a'), v(h, 'step')]).toEqual(['196', '12.3']);
    expect(h).toContain('虚线是拐点 150');
    expect(h).toContain('data-routing="均匀"');
  });

  it('one group per key in the figure and one readout row per key', () => {
    const h = plot(5, 8, 6, 3, 1);
    for (const key of ['tpe', 'ridge', 'gpu']) expect(count(h, new RegExp(`<g class="mie__[a-z]+" data-hl="${key}"`, 'g')), key).toBe(1);
    for (const key of ['tpe', 'ridge', 'gpu', 'a2a']) expect(count(h, new RegExp(`<p class="mie__row" data-hl="${key}"`, 'g')), key).toBe(1);
    expect([v(h, 'max'), v(h, 'imb')]).toEqual(['64', '1.62']);
  });

  it('past the ridge the bars take the accent and the readout says compute-bound; extra GPUs are noted', () => {
    const h = plot(0, 8, 12, 6, 0);
    expect(count(h, /mie__bar--hot/g)).toBe(8);
    expect([v(h, 'ai'), v(h, 'max'), v(h, 'bound')]).toEqual(['4096', '4096', '受算力限制']);
    expect(v(h, 'epg')).toBe('1');
    expect(h).toContain('（卡比 expert 多，只用到 8 张）');
    expect(count(h, /class="mie__gpu"/g)).toBe(8);
    expect(plot(5, 8, 6, 3, 0)).not.toContain('只用到');
    expect(plot(0, 8, 6, 3, 0)).not.toContain('只用到');
  });

  it('more than 16 GPUs: no separators, one bar per GPU', () => {
    const h = plot(5, 8, 12, 6, 1);
    expect(MI_SEP_MAX).toBe(16);
    expect(count(h, /class="mie__sep"/g)).toBe(0);
    expect(count(h, /class="mie__gpu"/g)).toBe(64);
    expect(count(plot(5, 8, 12, 4, 1), /class="mie__sep"/g)).toBe(15);
    const e128 = plot(4, 8, 6, 6, 0).match(/<rect class="mie__bar"[^>]*>/)![0]; // E = 128：柱宽正好 2，不留缝
    expect(e128).toContain('x="36"');
    expect(e128).toContain('width="2"');
    expect([v(h, 'imb'), v(h, 'a2a'), v(h, 'step')]).toEqual(['8.17', '221', '882']);
    // 热门的 expert 过了拐点，整层的强度（被选中的 expert 平均 128 个 token）还没过
    expect(count(h, /mie__bar--hot/g)).toBe(37);
    expect([v(h, 'ai'), v(h, 'max'), v(h, 'bound')]).toEqual(['128', '4096', '受显存带宽限制']);
  });

  it('one GPU: no separator and no all-to-all', () => {
    const h = plot(5, 1, 0, 0, 0);
    expect(count(h, /class="mie__sep"/g)).toBe(0);
    expect(count(h, /class="mie__gpu"/g)).toBe(1);
    expect([v(h, 'mean'), v(h, 'active'), v(h, 'ai')]).toEqual(['0.00391', '1', '1']);
    expect([v(h, 'a2a'), v(h, 'step')]).toEqual(['0', '0']);
  });
});
