import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { SamplingPlot } from '../../src/components/viz/SamplingExplorer';
import { entropy, softmax } from '../../src/lib/attention';
import { applyTemperature, minPFilter, SP, SP_PRESETS, spCut, spCx, spRun, spSettings, spY, topKFilter, topPFilter } from '../../src/lib/sampling-strategies';

const [SHARP, FLAT] = SP_PRESETS;
const run = (preset: (typeof SP_PRESETS)[number], T: number, k: number, p: number, minP: number) => spRun(preset.logits, { T, k, p, minP });
const kept = (z: number[]) => z.map((v, i) => (v > -Infinity ? i : -1)).filter((i) => i >= 0);
const v = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('sampling-strategies filters', () => {
  it('the presets: 12 tokens each, logits strictly decreasing (no ties on the figure)', () => {
    for (const s of SP_PRESETS) {
      expect(s.tokens).toHaveLength(12);
      expect(s.logits).toHaveLength(12);
      for (let i = 1; i < 12; i++) expect(s.logits[i]).toBeLessThan(s.logits[i - 1]);
    }
  });
  it('temperature divides the logits: low T tends to the argmax, higher T raises the entropy', () => {
    expect(applyTemperature([2, 1, -1], 0.5)).toEqual([4, 2, -2]);
    expect(Math.max(...softmax(applyTemperature([...SHARP.logits], 0.1)))).toBeGreaterThan(0.9999999);
    for (const s of SP_PRESETS) {
      const h = [0.5, 1, 1.5, 2, 2.5, 3].map((T) => entropy(run(s, T, 12, 1, 0).tempered));
      for (let i = 1; i < h.length; i++) expect(h[i]).toBeGreaterThan(h[i - 1]);
      expect(h[5]).toBeLessThan(Math.log(12));
    }
  });
  it('top-k keeps the k largest and every tie at the k-th value; k off or k >= the vocabulary changes nothing', () => {
    expect(kept(topKFilter([1, 3, 2, 0], 2))).toEqual([1, 2]);
    expect(kept(topKFilter([3, 2, 2, 1], 2))).toEqual([0, 1, 2]);
    expect(topKFilter([3, 2, 1], 3)).toEqual([3, 2, 1]);
    expect(topKFilter([3, 2, 1], 0)).toEqual([3, 2, 1]);
    // 温度不改变 logit 的大小顺序，top-k 留下的集合和温度无关
    expect(run(SHARP, 0.5, 4, 1, 0).cutBy).toEqual(run(SHARP, 3, 4, 1, 0).cutBy);
  });
  it('top-p keeps the smallest head reaching p, including the token that crosses p; ties go by index; p = 1 changes nothing', () => {
    const z = [0.5, 0.3, 0.2].map(Math.log);
    expect(kept(topPFilter(z, 0.45))).toEqual([0]);
    expect(kept(topPFilter(z, 0.6))).toEqual([0, 1]);
    expect(kept(topPFilter(z, 0.85))).toEqual([0, 1, 2]);
    expect(kept(topPFilter([0.2, 0.5, 0.3].map(Math.log), 0.6))).toEqual([1, 2]);
    expect(kept(topPFilter([1, 1, 1, 1], 0.3))).toEqual([0, 1]);
    expect(kept(topPFilter([1, 1, 1, 1], 0.5))).toEqual([0, 1]); // 累计和正好等于 p 时就停
    expect(topPFilter(z, 1)).toEqual(z);
    // p = 1 不截：尾巴小到加不进浮点累计和时，累计和已经等于 1，也不能截掉尾巴
    expect(kept(topPFilter([0, -50], 1))).toEqual([0, 1]);
  });
  it('min-p keeps the tokens with at least min-p times the largest probability; min-p = 0 changes nothing', () => {
    const z = [0.6, 0.3, 0.07, 0.03].map(Math.log);
    expect(kept(minPFilter(z, 0.1))).toEqual([0, 1, 2]);
    expect(kept(minPFilter(z, 0.2))).toEqual([0, 1]);
    expect(kept(minPFilter([0.3, 0.25, 0.25, 0.2].map(Math.log), 0.1))).toEqual([0, 1, 2, 3]);
    expect(minPFilter(z, 0)).toEqual(z);
    // 只看和最大概率的比：先截掉一部分、重新归一化，min-p 截掉的还是那几个
    expect(kept(minPFilter(topKFilter(z, 3), 0.2))).toEqual([0, 1]);
  });
});

describe('sampling-strategies on the figure', () => {
  it('the default (sharp, T 1, top-p 0.9) keeps 光 and 下', () => {
    const r = run(SHARP, 1, 12, 0.9, 0);
    expect(r.after).toEqual({ topk: 12, topp: 2, minp: 2 });
    expect(r.final[0]).toBeCloseTo(0.880797, 6);
    expect(r.final.slice(2)).toEqual(Array(10).fill(0));
    expect(r.cutBy).toEqual([null, null, ...Array(10).fill('topp')]);
  });
  it('the sharp preset at T 2: top-p needs 8 tokens to reach 0.9, min-p 0.1 keeps 3; at T 3 min-p keeps all 12, top-p 10', () => {
    expect(run(SHARP, 2, 12, 0.9, 0).after.minp).toBe(8);
    expect(run(SHARP, 2, 12, 1, 0.1).after.minp).toBe(3);
    expect(run(SHARP, 3, 12, 1, 0.1).after.minp).toBe(12);
    expect(run(SHARP, 3, 12, 0.9, 0).after.minp).toBe(10);
    expect(run(SHARP, 2, 12, 1, 0.1).minPThreshold).toBeCloseTo(0.0461624, 6);
  });
  it('the flat preset at T 1: top-k 5 drops five plausible tokens, top-p 0.9 keeps 9, min-p 0.1 keeps 10', () => {
    expect(run(FLAT, 1, 5, 1, 0).after.minp).toBe(5);
    expect(run(FLAT, 1, 12, 0.9, 0).after.minp).toBe(9);
    expect(run(FLAT, 1, 12, 1, 0.1).after.minp).toBe(10);
    expect(run(FLAT, 1.5, 12, 1, 0.1).after.minp).toBe(12);
  });
  it('top-p runs on the renormalised top-k distribution, so top-k then top-p can keep fewer than both alone', () => {
    const r = run(SHARP, 2, 5, 0.9, 0);
    expect(r.after).toEqual({ topk: 5, topp: 3, minp: 3 });
    expect(r.cutBy).toEqual([null, null, null, 'topp', 'topp', ...Array(7).fill('topk')]);
    expect(run(SHARP, 2, 12, 0.9, 0).after.topp).toBe(8);
    // min-p 在 top-p 后面：top-p 0.5 留 2 个，再 min-p 0.7 两个都留；先 min-p 再 top-p 只剩 1 个
    expect(spRun([0.4, 0.35, 0.25].map(Math.log), { T: 1, k: 3, p: 0.5, minP: 0.7 }).after.minp).toBe(2);
  });
  it('a cut token is marked by the first stage that drops it; the final distribution sums to 1', () => {
    const r = run(SHARP, 2, 9, 0.95, 0.1);
    expect(r.cutBy.slice(3)).toEqual(['minp', 'minp', 'minp', 'minp', 'minp', 'topp', 'topk', 'topk', 'topk']);
    expect(r.final.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(spSettings(7, 40, 95, 5)).toEqual({ T: 0.7, k: 40, p: 0.95, minP: 0.05 });
  });
  it('the geometry fits: bars inside the plot, cut lines on the token boundaries', () => {
    expect(spY(1)).toBe(SP.Y1);
    expect(spY(0)).toBe(SP.Y0);
    expect(spCx(0) - SP.BAR - 1).toBeGreaterThanOrEqual(SP.X0);
    expect(spCx(11) + 1 + SP.BAR).toBeLessThanOrEqual(SP.X1);
    expect(spCut(12)).toBe(SP.X1);
    expect(spCut(2)).toBe((spCx(1) + spCx(2)) / 2);
  });
});

describe('SamplingPlot', () => {
  it('the default readouts, the top-p line and ten tokens marked p', () => {
    const html = renderToStaticMarkup(<SamplingPlot preset={SHARP} settings={spSettings(10, 12, 90, 0)} />);
    expect([v(html, 'q0'), v(html, 'h0'), v(html, 'topk'), v(html, 'topp'), v(html, 'minp'), v(html, 'kept'), v(html, 'top'), v(html, 'h1')]).toEqual(['0.80', '0.74', '不截', '2 个', '不截', '2', '0.88', '0.37']);
    expect(count(html, /class="smp__p"/g)).toBe(1);
    expect(count(html, /class="smp__k"/g)).toBe(0);
    expect(count(html, /class="smp__m"/g)).toBe(0);
    expect(count(html, /class="smp__mark" data-hl="topp"/g)).toBe(10);
    expect(count(html, /data-hl="topp"/g)).toBe(12);
    expect(count(html, /data-hl="topk"/g)).toBe(0);
    expect(count(html, /class="smp__tok smp__tok--cut"/g)).toBe(10);
    expect(html.match(/<g class="smp__final"[^>]*>(.*?)<\/g>/)?.[1].match(/<rect/g)).toHaveLength(2);
    expect(html).toContain(`viewBox="0 0 ${SP.W} ${SP.H}"`);
    expect(html).not.toContain('<!-- -->');
  });
  it('all three stages on: both cut lines, the min-p threshold and the marks by stage', () => {
    const html = renderToStaticMarkup(<SamplingPlot preset={SHARP} settings={spSettings(20, 9, 95, 10)} />);
    expect([v(html, 'topk'), v(html, 'topp'), v(html, 'minp'), v(html, 'kept')]).toEqual(['9 个', '8 个', '3 个', '3']);
    expect(count(html, /class="smp__hit"/g)).toBe(3);
    expect(count(html, /class="smp__mark" data-hl="minp"[^>]*>m</g)).toBe(5);
    expect(count(html, /class="smp__mark" data-hl="topk"[^>]*>k</g)).toBe(3);
    expect(count(html, /data-hl="minp"/g)).toBe(1 + 1 + 5);
    expect(html).toContain(`x1="${spCut(9)}"`);
    expect(html).toContain(`y1="${spY(0.1 * Math.max(...run(SHARP, 2, 9, 0.95, 0.1).tempered))}"`);
  });
  it('min-p alone at T 3 on the sharp preset cuts nothing: the threshold is drawn, no token is marked', () => {
    const html = renderToStaticMarkup(<SamplingPlot preset={SHARP} settings={spSettings(30, 12, 100, 10)} />);
    expect([v(html, 'minp'), v(html, 'kept'), v(html, 'h0'), v(html, 'h1')]).toEqual(['12 个', '12', '2.17', '2.17']);
    expect(count(html, /class="smp__m"/g)).toBe(1);
    expect(count(html, /class="smp__mark"/g)).toBe(0);
    expect(count(html, /smp__tok--cut/g)).toBe(0);
  });
  it('the flat preset with top-k 5: the k line after the fifth token, the stage cells without a key when off', () => {
    const html = renderToStaticMarkup(<SamplingPlot preset={FLAT} settings={spSettings(10, 5, 100, 0)} />);
    expect([v(html, 'topk'), v(html, 'topp'), v(html, 'kept'), v(html, 'top'), v(html, 'h1')]).toEqual(['5 个', '不截', '5', '0.24', '1.60']);
    expect(html).toContain(`x1="${spCut(5)}"`);
    expect(count(html, /<span class="smp__cell">/g)).toBe(2);
    expect(html).toContain('data-preset="flat"');
  });
});
