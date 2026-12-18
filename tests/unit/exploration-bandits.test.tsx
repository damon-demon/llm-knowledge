import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { BanditPlot, bdSetting } from '../../src/components/viz/BanditExplorer';
import { mulberry32 } from '../../src/lib/mulberry32';
import {
  BD,
  BD_HORIZONS,
  BD_INIT_PARAMS,
  BD_MEANS,
  bdArgmax,
  bdAuerBound,
  bdBarY,
  bdBeta,
  bdChoose,
  bdGamma,
  bdLaiRobbins,
  bdNiceMax,
  bdPath,
  bdRun,
  bdSim,
  bdX,
  bdY,
} from '../../src/lib/exploration-bandits';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const at = (s: { regret: number[] }) => BD_HORIZONS.map((h) => s.regret[h].toFixed(1));
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

describe('the bandit', () => {
  it('argmax breaks ties at the lowest index, and UCB pulls each arm once before using the bonus', () => {
    expect(bdArgmax([0, 0, 0, 0, 0])).toBe(0);
    expect(bdArgmax([0.1, 0.3, 0.3, 0.2, 0])).toBe(1);
    const N = [0, 0, 0, 0, 0];
    const S = [0, 0, 0, 0, 0];
    const rng = mulberry32(1);
    for (let t = 1; t <= 5; t++) {
      expect(bdChoose('ucb', 1, t, N, S, rng)).toBe(t - 1);
      N[t - 1] = 1;
    }
    // 第 6 步：每只都拉过一次，S 是 [1, 0, 0, 0, 0] 时拉第 0 只（bonus 都一样）
    S[0] = 1;
    expect(bdChoose('ucb', 1, 6, N, S, rng)).toBe(0);
  });

  it('greedy from estimates of 0 never leaves the first arm, so ε = 0 loses 0.8 every step in every run', () => {
    const s = bdSim('eps', 0);
    expect(s.regret[5000]).toBeCloseTo(4000, 6);
    expect(s.pulls[5000]).toEqual([5000, 0, 0, 0, 0]);
  });

  it('the Gamma and Beta samples have the right mean and variance', () => {
    const rng = mulberry32(2026);
    const g = Array.from({ length: 20000 }, () => bdGamma(rng, 3));
    expect(mean(g)).toBeCloseTo(3, 1);
    const b = Array.from({ length: 20000 }, () => bdBeta(rng, 2, 5));
    const m = mean(b);
    expect(Math.abs(m - 2 / 7)).toBeLessThan(0.005);
    expect(Math.abs(mean(b.map((x) => (x - m) ** 2)) - 10 / (49 * 8))).toBeLessThan(0.0015);
    const u = Array.from({ length: 20000 }, () => bdBeta(rng, 1, 1));
    expect(Math.abs(mean(u) - 0.5)).toBeLessThan(0.01);
  });

  it('the curves of the figure, averaged over 50 fixed-seed runs, and the first run', () => {
    expect(at(bdSim('eps', 0.1))).toEqual(['24.1', '30.3', '43.7', '63.2', '104.1', '222.7']);
    expect(at(bdSim('ucb', 1))).toEqual(['20.5', '32.6', '52.6', '71.5', '92.9', '122.9']);
    expect(at(bdSim('ts'))).toEqual(['9.0', '10.7', '12.9', '14.5', '16.1', '18.3']);
    expect(bdSim('eps', 0.1).first.toFixed(1)).toBe('283.4');
    expect(bdSim('ucb', 1).first.toFixed(1)).toBe('146.6');
    expect(bdSim('ts').first.toFixed(1)).toBe('17.6');
    expect(bdSim('ts').pulls[5000][4] / 5000).toBeCloseTo(0.9889, 4);
    expect(bdSim('ucb', 1).pulls[5000][4] / 5000).toBeCloseTo(0.9229, 4);
    expect(bdSim('eps', 0.1).pulls[5000][4] / 5000).toBeCloseTo(0.9083, 4);
  });

  it('regret only grows, by 0.9 − μ of the arm pulled', () => {
    const run = bdRun('ts', 0, 3, 500);
    const gaps = BD_MEANS.map((m) => +(0.9 - m).toFixed(10));
    expect(run.regret[0]).toBe(0);
    for (let t = 1; t <= 500; t++) expect(gaps).toContain(+(run.regret[t] - run.regret[t - 1]).toFixed(10));
  });

  it('a smaller ε is slower at first and loses less later; c trades the same way, and c = 0 can lock onto a bad arm', () => {
    const e05 = bdSim('eps', 0.05).regret;
    const e10 = bdSim('eps', 0.1).regret;
    expect(e05[100]).toBeGreaterThan(e10[100]);
    expect(e05[5000]).toBeLessThan(e10[5000]);
    expect(e10[5000]).toBeLessThan(bdSim('eps', 0.2).regret[5000]);
    expect(bdSim('eps', 0.2).regret[5000]).toBeLessThan(bdSim('eps', 0.3).regret[5000]);
    expect(bdSim('ucb', 0.5).regret[5000].toFixed(1)).toBe('35.8');
    expect(bdSim('ucb', 2).regret[5000].toFixed(1)).toBe('356.6');
    // c = 0：每只拉一次后只看样本均值。第 1 次运行的第一轮只有 μ = 0.3 那只得了 1，之后一直拉它
    const g = bdRun('ucb', 0, 1);
    expect(g.pulls[5000]).toEqual([1, 4996, 1, 1, 1]);
    expect(g.regret[5000].toFixed(1)).toBe('2999.0');
    expect(bdSim('ucb', 0).regret[5000].toFixed(1)).toBe('123.3');
  });

  it('UCB1 stays far under the bound of Auer et al., and Thompson sampling under the Lai–Robbins rate at this T', () => {
    expect(bdAuerBound(100).toFixed(1)).toBe('392.3');
    expect(bdAuerBound(5000).toFixed(1)).toBe('718.3');
    expect(bdLaiRobbins().toFixed(3)).toBe('3.121');
    expect(bdSim('ucb', 1).regret[5000]).toBeLessThan(bdAuerBound(5000) / 5);
    // 下界是 T → ∞ 时的，有限的 T 上 Thompson sampling 可以低于 3.121 ln T
    expect(bdSim('ts').regret[5000]).toBeLessThan(bdLaiRobbins() * Math.log(5000));
  });
});

describe('BanditPlot', () => {
  const init = { strategy: 'ucb' as const, eps: 0.1, c: 1, horizon: 5000 };

  it('starts at UCB with c = 1 over 5000 steps, with the three references and the bound', () => {
    expect(BD_INIT_PARAMS).toEqual({ strategy: 1, eps: 2, c: 10, horizon: 5 });
    const html = renderToStaticMarkup(<BanditPlot {...init} />);
    expect(html).toContain('当前（UCB，c = 1）前 5000 步的累计 regret：');
    expect(html).toContain('<b data-v="regret">122.9</b>');
    expect(html).toContain('ε-greedy 参照（ε = 0.1）：<b data-v="eps">222.7</b>');
    expect(html).toContain('UCB 参照（c = 1）：<b data-v="ucb">122.9</b>');
    expect(html).toContain('Thompson sampling 参照：<b data-v="ts">18.3</b>');
    expect(html).toContain('<b data-v="best">92.3%</b>');
    expect(html).toContain('<b data-v="auer">718.3</b>');
    expect(count(html, /class="bdx__bar( bdx__bar--best)?"/g)).toBe(5);
    expect(count(html, /bdx__bar--best/g)).toBe(1);
    expect(count(html, /class="bdx__ref bdx__ref--/g)).toBe(3);
    expect(html).toContain('>当前设置</text>');
    expect(html).toContain('>ε-greedy，ε = 0.1</text>');
    expect(html).toContain('>UCB，c = 1</text>');
    expect(html).toContain('>Thompson sampling</text>');
    // 纵轴取到 500：四条曲线里最高的是 ε-greedy 的 222.7
    expect(html).toContain(`d="${bdPath(bdSim('ts').regret, 5000, 500)}"`);
    expect(html).toContain('>250</text>');
    expect(html).not.toContain('<!-- -->');
  });

  it('the linked keys follow the strategy: the current curve, the bars and the first row', () => {
    for (const strategy of ['eps', 'ucb', 'ts'] as const) {
      const html = renderToStaticMarkup(<BanditPlot {...init} strategy={strategy} />);
      expect(count(html, new RegExp(`data-hl="${strategy}"`, 'g')), strategy).toBe(5);
      expect(count(html, /data-hl="(eps|ucb|ts)"/g), strategy).toBe(9);
    }
  });

  it('the setting names its parameter; the readouts and the axis follow the horizon', () => {
    expect(bdSetting('eps', 0.05, 1)).toBe('ε-greedy，ε = 0.05');
    expect(bdSetting('ucb', 0.1, 0.5)).toBe('UCB，c = 0.5');
    expect(bdSetting('ts', 0.1, 1)).toBe('Thompson sampling');
    const html = renderToStaticMarkup(<BanditPlot strategy="ts" eps={0.1} c={1} horizon={100} />);
    expect(html).toContain('当前（Thompson sampling）前 100 步的累计 regret：<b data-v="regret">9.0</b>');
    expect(html).toContain('<b data-v="eps">24.1</b>');
    expect(html).toContain('<b data-v="best">75.4%</b>');
    expect(html).toContain('<b data-v="auer">392.3</b>');
    expect(html).toContain('>50</text>');
    expect(html).toContain('>100</text>');
    const eps = renderToStaticMarkup(<BanditPlot strategy="eps" eps={0.05} c={1} horizon={5000} />);
    expect(eps).toContain('当前（ε-greedy，ε = 0.05）前 5000 步的累计 regret：<b data-v="regret">165.1</b>');
    expect(eps).toContain('<b data-v="best">92.5%</b>');
    // 当前设置的曲线最高时纵轴跟着它：ε = 0 的 4000 取到 5000（只看三条参照是 500）
    const greedy = renderToStaticMarkup(<BanditPlot strategy="eps" eps={0} c={1} horizon={5000} />);
    expect(greedy).toContain('<b data-v="regret">4000.0</b>');
    expect(greedy).toContain(`d="${bdPath(bdSim('eps', 0).regret, 5000, 5000)}"`);
  });

  it('the axes fit the board: y rounds up to 1, 2 or 5 times a power of ten, the bars and their labels stay inside', () => {
    expect([222.7, 122.9, 18.3, 4000, 1, 0].map(bdNiceMax)).toEqual([500, 200, 20, 5000, 1, 1]);
    expect(bdX(0, 500)).toBe(BD.X0);
    expect(bdX(500, 500)).toBe(BD.X1);
    expect(bdY(0, 200)).toBe(BD.Y0);
    expect(bdY(200, 200)).toBe(BD.Y1);
    const d = bdPath(bdSim('ucb', 1).regret, 500, 100);
    expect(d.startsWith(`M${BD.X0} ${BD.Y0}`)).toBe(true);
    expect(d.split(' L').pop()!.startsWith(`${BD.X1} `)).toBe(true);
    expect(d.split(' L').length).toBeLessThanOrEqual(202);
    expect(bdBarY(4)).toBeGreaterThanOrEqual(BD.Y1);
    expect(bdBarY(0) + BD.BAR_H).toBeLessThanOrEqual(BD.Y0);
    expect(BD.BX + BD.BW + 3 + 32).toBeLessThanOrEqual(BD.W - 1); // 「100.0%」约 32 宽
    expect(BD.LEGEND_Y2 + 6).toBeLessThanOrEqual(BD.H);
  });
});
