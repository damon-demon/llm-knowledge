import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import VoteExplorer, { VoteCurves } from '../../src/components/viz/VoteExplorer';
import { choose, nPath, passAtN, voteAccuracy, voteLimit, VT, VT_INIT, vtX, vtY } from '../../src/lib/vote-accuracy';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('voteAccuracy', () => {
  it('one sample, or two with a random tie-break, is right with probability p', () => {
    expect(voteAccuracy(0.3, 0.2, 1)).toBeCloseTo(0.3, 12);
    expect(voteAccuracy(0.3, 0.2, 2)).toBeCloseTo(0.3, 12);
    // N = 3：三票里正确的至少 2 票，或者三个答案各一票时三选一
    const r = 0.5;
    expect(voteAccuracy(0.3, 0.2, 3)).toBeCloseTo(3 * 0.09 * 0.7 + 0.027 + (6 * 0.3 * 0.2 * r + 3 * 0.3 * r * r) / 3, 12);
    expect(voteAccuracy(0.3, 0.2, 3)).toBeCloseTo(0.351, 12);
  });
  it('rises towards 1 when p > q, falls towards 0 when p < q, and sits near 1/2 when p = q', () => {
    expect([5, 10, 20, 40].map((n) => voteAccuracy(0.3, 0.2, n).toFixed(4))).toEqual(['0.4863', '0.6576', '0.7367', '0.8155']);
    expect([5, 10, 20, 40].map((n) => voteAccuracy(0.3, 0.4, n).toFixed(4))).toEqual(['0.3648', '0.3525', '0.2962', '0.2242']);
    expect(voteAccuracy(0.3, 0.3, 40)).toBeCloseTo(0.5, 9);
    expect([voteLimit(0.3, 0.2), voteLimit(0.3, 0.4), voteLimit(0.3, 0.3)]).toEqual([1, 0, 0.5]);
  });
  it('the probabilities of all outcomes add up to one', () => {
    // 所有 (c, w, s) 的多项分布概率加起来是 1
    for (const n of [3, 7, 12]) {
      let total = 0;
      for (let c = 0; c <= n; c++) for (let w = 0; w <= n - c; w++) total += choose(n, c) * choose(n - c, w) * 0.3 ** c * 0.2 ** w * 0.5 ** (n - c - w);
      expect(total).toBeCloseTo(1, 12);
    }
    expect(choose(40, 20)).toBe(137846528820);
  });
});

describe('passAtN', () => {
  it('is 1 − (1 − p)^N and bounds the vote from above', () => {
    expect(passAtN(0.3, 1)).toBeCloseTo(0.3, 12);
    expect(passAtN(0.3, 10)).toBeCloseTo(1 - 0.7 ** 10, 12);
    expect(passAtN(0.3, 10).toFixed(3)).toBe('0.972');
    for (const n of [3, 10, 40]) expect(voteAccuracy(0.3, 0.2, n)).toBeLessThanOrEqual(passAtN(0.3, n));
  });
});

describe('geometry', () => {
  it('maps N = 1–40 and accuracy 0–1 onto the plot, with the legend below the axis labels', () => {
    expect([vtX(1), vtX(40)]).toEqual([VT.X0, VT.X1]);
    expect([vtY(0), vtY(1)]).toEqual([VT.Y0, VT.Y1]);
    expect(nPath((n) => passAtN(0.3, n)).split(' L')).toHaveLength(40);
    expect(VT.LEGEND_Y).toBeGreaterThan(VT.Y0 + 24);
    expect(VT.LEGEND_Y).toBeLessThan(VT.H);
  });
});

describe('VoteCurves', () => {
  it('the initial readouts at p = 0.3, q = 0.2, N = 10', () => {
    const html = renderToStaticMarkup(<VoteCurves {...VT_INIT} />);
    expect([read(html, 'vote'), read(html, 'pass1'), read(html, 'cover'), read(html, 'limit')]).toEqual(['0.658', '0.300', '0.972', '1']);
    expect(html).toContain('<p data-vtx="limit">N → ∞ 时投票：<b data-v="limit">1</b>（p &gt; q，正确答案是众数）</p>');
    for (const k of ['vote', 'cover']) expect(count(html, new RegExp(`data-hl="${k}"`, 'g')), k).toBe(2);
    expect(count(html, /data-hl=/g)).toBe(4);
    expect(html).toContain(`<circle class="vtx__dot" cx="${vtX(10)}" cy="${vtY(voteAccuracy(0.3, 0.2, 10))}" r="3.5"></circle>`);
    expect(html).not.toContain('<!-- -->');
  });
  it('when the wrong answer is more likely, the limit is 0', () => {
    const html = renderToStaticMarkup(<VoteCurves p={0.3} q={0.4} n={40} />);
    expect(read(html, 'vote')).toBe('0.224');
    expect(read(html, 'limit')).toBe('0');
    expect(html).toContain('（p &lt; q，错误答案是众数）');
  });
});

describe('VoteExplorer', () => {
  it('starts at p = 0.30, q = 0.20, N = 10 with three sliders', () => {
    const html = renderToStaticMarkup(<VoteExplorer />);
    expect(html).toContain('data-p="0.30" data-q="0.20"');
    expect(count(html, /type="range"/g)).toBe(3);
    for (const v of ['0.30', '0.20', '10']) expect(html).toContain(`aria-valuetext="${v}"`);
  });
});
