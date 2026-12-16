import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { LengthRewardPlots } from '../../src/components/viz/LengthRewardExplorer';
import { clipBelow, dapoPenalty, dapoPoints, kimiPoints, kimiReward, l1Points, l1Reward, LR, LR_X_MAX, lrX, lrY } from '../../src/lib/length-rewards';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const INIT = { lo: 4096, hi: 16384, target: 4096, alpha: 0.0003, lmax: 20480, lcache: 4096 };

describe('length-rewards data', () => {
  it('Kimi: the shortest correct answer of the group gets 0.5, the longest −0.5; a wrong answer never gets a bonus', () => {
    expect([4096, 10240, 16384].map((l) => kimiReward(l, 4096, 16384, true))).toEqual([0.5, 0, -0.5]);
    expect([4096, 10240, 16384].map((l) => kimiReward(l, 4096, 16384, false))).toEqual([0, 0, -0.5]);
    expect(kimiReward(7168, 4096, 16384, true)).toBeCloseTo(0.25, 12);
    expect(kimiReward(7168, 4096, 16384, false)).toBe(0);
    expect(kimiReward(13312, 4096, 16384, false)).toBeCloseTo(-0.25, 12);
    for (let l = 4096; l <= 16384; l += 512) expect(kimiReward(l, 4096, 16384, false)).toBeLessThanOrEqual(0);
    // 一组一样长时全为 0
    expect(kimiReward(12288, 12288, 12288, true)).toBe(0);
    expect(kimiReward(12288, 12288, 12288, false)).toBe(0);
  });
  it('Kimi only sees lengths relative to the group: the same length is rewarded in one group and punished in another', () => {
    expect(kimiReward(8192, 8192, 16384, true)).toBe(0.5);
    expect(kimiReward(8192, 2048, 8192, true)).toBe(-0.5);
    // 整组平移、放大，奖励不变
    expect(kimiReward(3 * 7168 + 100, 3 * 4096 + 100, 3 * 16384 + 100, true)).toBeCloseTo(kimiReward(7168, 4096, 16384, true), 12);
  });
  it('L1: the peak is at the target, every 1000 tokens off costs 0.3 at α = 0.0003, and the two lines are 1 apart', () => {
    expect(l1Reward(4096, 4096, 0.0003, true)).toBe(1);
    expect(l1Reward(4096, 4096, 0.0003, false)).toBe(0);
    expect(l1Reward(5096, 4096, 0.0003, true)).toBeCloseTo(0.7, 12);
    expect(l1Reward(3096, 4096, 0.0003, true)).toBeCloseTo(0.7, 12);
    expect(l1Reward(5096, 4096, 0.0003, false)).toBeCloseTo(-0.3, 12);
    expect(l1Reward(8192, 4096, 0.0003, true)).toBeCloseTo(-0.2288, 12);
  });
  it('DAPO: no penalty up to L_max − L_cache, then a straight line down to −1 at L_max, and −1 beyond', () => {
    expect([0, 16384, 18432, 20480, 24576].map((l) => dapoPenalty(l, 20480, 4096))).toEqual([0, 0, -0.5, -1, -1]);
    expect(dapoPenalty(16896, 20480, 4096)).toBeCloseTo(-0.125, 12);
  });
  it('the polylines break exactly where the formulas do, and L1 is clipped at −1', () => {
    expect(kimiPoints(4096, 16384, true)).toEqual([[4096, 0.5], [16384, -0.5]]);
    expect(kimiPoints(4096, 16384, false)).toEqual([[4096, 0], [10240, 0], [16384, -0.5]]);
    expect(kimiPoints(12288, 12288, true)).toEqual([[12288, 0]]);
    expect(dapoPoints(20480, 4096)).toEqual([[0, 0], [16384, 0], [20480, -1], [24576, -1]]);
    expect(dapoPoints(24576, 4096)).toEqual([[0, 0], [20480, 0], [24576, -1]]);
    const ok = clipBelow(l1Points(4096, 0.0003, true));
    expect(ok).toHaveLength(1);
    expect(ok[0].map(([x]) => x)).toEqual([0, 4096, expect.closeTo(4096 + 2 / 0.0003, 6)]);
    expect(ok[0][2][1]).toBe(-1);
    const bad = clipBelow(l1Points(4096, 0.0003, false));
    expect(bad[0].map(([x]) => x)).toEqual([expect.closeTo(4096 - 1 / 0.0003, 6), 4096, expect.closeTo(4096 + 1 / 0.0003, 6)]);
    expect(bad[0].map(([, v]) => v)).toEqual([-1, 0, -1]);
    // 一条线先在 −1 以下、再上来、又下去时分成两段
    expect(clipBelow([[0, -2], [1, 0], [2, -2], [3, 0], [4, -2]])).toHaveLength(2);
  });
  it('every panel and the axis labels fit in the board', () => {
    expect(lrX(0)).toBe(LR.X0);
    expect(lrX(LR_X_MAX)).toBe(LR.X1);
    for (const p of [0, 1, 2]) {
      expect(lrY(p, 1)).toBeGreaterThan(p * LR.PANEL_H + 10);
      expect(lrY(p, -1)).toBeLessThan((p + 1) * LR.PANEL_H + 4);
    }
    expect(lrY(2, -1)).toBeLessThan(LR.TICK_Y - 8);
    expect(LR.LEGEND_Y + 4).toBeLessThanOrEqual(LR.H);
  });
});

describe('LengthRewardPlots', () => {
  it('draws the three rewards as three highlightable groups, each line with a transparent hit path, and the readouts', () => {
    const out = renderToStaticMarkup(<LengthRewardPlots {...INIT} />);
    expect(out).toContain('<g class="lrx__kimi" data-hl="kimi">');
    expect(out).toContain('<g class="lrx__l1" data-hl="l1">');
    expect(out).toContain('<g class="lrx__dapo" data-hl="dapo">');
    expect(count(out, /class="lrx__curve lrx__curve--ok"/g)).toBe(3);
    expect(count(out, /class="lrx__curve lrx__curve--bad"/g)).toBe(2);
    expect(count(out, /class="lrx__hit"/g)).toBe(5);
    expect(count(out, /class="lrx__mark"/g)).toBe(5);
    expect(out).toContain(`d="M${lrX(4096)} ${lrY(0, 0.5)} L${lrX(16384)} ${lrY(0, -0.5)}"`);
    expect(out).toContain(`d="M${lrX(0)} ${lrY(2, 0)} L${lrX(16384)} ${lrY(2, 0)} L${lrX(20480)} ${lrY(2, -1)} L${lrX(24576)} ${lrY(2, -1)}"`);
    expect(out).toContain('<p class="lrx__row" data-hl="kimi">Kimi：组内 <b data-v="lo">4096</b> 到 <b data-v="hi">16384</b> 个 token，答对从 0.5 降到 −0.5，答错过了 <b data-v="mid">10240</b> 才扣</p>');
    expect(out).toContain('<p class="lrx__row" data-hl="l1">L1：目标 <b data-v="target">4096</b>，每偏 1000 个 token 扣 <b data-v="per1k">0.30</b>，偏 <b data-v="zero">3333</b> 个时答对的也只剩 0</p>');
    expect(out).toContain('<p class="lrx__row" data-hl="dapo">DAPO：<b data-v="start">16384</b> 个 token 开始扣，<b data-v="end">20480</b> 扣到 −1</p>');
    expect(out).toContain('>8k</text>');
    expect(out).not.toContain('<!-- -->');
  });
  it('a group of equal lengths gets a single point and a readout saying every length reward is 0', () => {
    const out = renderToStaticMarkup(<LengthRewardPlots {...INIT} lo={12288} hi={12288} />);
    expect(count(out, /<circle class="lrx__dot"/g)).toBe(1);
    expect(count(out, /class="lrx__hit"/g)).toBe(3);
    expect(count(out, /class="lrx__curve lrx__curve--ok"/g)).toBe(2);
    expect(out).toContain('<p class="lrx__row" data-hl="kimi">Kimi：组内长度都是 <b data-v="lo">12288</b>，长度奖励全为 0</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('a larger α makes L1 steeper and a later cap moves the DAPO ramp', () => {
    const out = renderToStaticMarkup(<LengthRewardPlots {...INIT} alpha={0.001} lmax={24576} lcache={2048} />);
    expect(out).toContain('<b data-v="per1k">1.00</b>');
    expect(out).toContain('<b data-v="zero">1000</b>');
    expect(out).toContain('<b data-v="start">22528</b> 个 token 开始扣，<b data-v="end">24576</b> 扣到 −1');
  });
});
