import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { RandomWalkPlot, rwSetting } from '../../src/components/viz/RandomWalkExplorer';
import { mulberry32 } from '../../src/lib/mulberry32';
import { RW, RW_ETAS, RW_INIT_PARAMS, RW_TRUE, rwCurvePath, rwEpisode, rwEpisodeX, rwFmt, rwFmt2, rwMc, rwRms, rwRmsY, rwRun, rwTd0, rwTdLambda, rwValueY } from '../../src/lib/td-q-learning';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const V0 = [0, 0.5, 0.5, 0.5, 0.5, 0.5, 0];
/** 种子 1 的第一个回合：0.627 往右、0.003 往左、0.527 往右、0.981、0.968 往右 */
const EP = [3, 4, 3, 4, 5, 6];

describe('the random walk', () => {
  it('an episode starts at C, moves one state at a time and ends at either end', () => {
    expect(rwEpisode(mulberry32(1))).toEqual(EP);
    const rng = mulberry32(2026);
    for (let i = 0; i < 200; i++) {
      const ep = rwEpisode(rng);
      expect(ep[0]).toBe(3);
      expect([0, 6]).toContain(ep[ep.length - 1]);
      for (let j = 1; j < ep.length; j++) expect(Math.abs(ep[j] - ep[j - 1])).toBe(1);
      expect(ep.slice(0, -1).every((s) => s > 0 && s < 6)).toBe(true);
    }
  });

  it('constant-step Monte Carlo moves every visit towards the return, using V from the start of the episode', () => {
    // G = 1：C 和 D 各访问两次、E 一次，每次都按 0.5 的误差挪 η = 0.1
    expect(rwMc(V0, EP, 0.1).map((v) => +v.toFixed(10))).toEqual([0, 0.5, 0.5, 0.6, 0.6, 0.55, 0]);
    expect(rwMc(V0, [3, 2, 1, 0], 0.1).map((v) => +v.toFixed(10))).toEqual([0, 0.45, 0.45, 0.45, 0.5, 0.5, 0]);
  });

  it('TD(0) moves each step towards r + V(next), and the terminal states stay 0', () => {
    // 前四步的 TD 误差都是 0；最后一步 1 + 0 − 0.5
    expect(rwTd0(V0, EP, 0.1).map((v) => +v.toFixed(10))).toEqual([0, 0.5, 0.5, 0.5, 0.5, 0.55, 0]);
    expect(rwTd0(V0, [3, 2, 1, 0], 0.1).map((v) => +v.toFixed(10))).toEqual([0, 0.45, 0.5, 0.5, 0.5, 0.5, 0]);
  });

  it('TD(λ) with accumulating traces: decay by λ, then add 1 for the current state', () => {
    // 最后一步的迹：C 1.0496、D 1.312、E 1，TD 误差 0.5
    const W = rwTdLambda(V0, EP, 0.1, 0.8);
    expect(W[3]).toBeCloseTo(0.55248, 12);
    expect(W[4]).toBeCloseTo(0.5656, 12);
    expect(W[5]).toBeCloseTo(0.55, 12);
    expect(W[0]).toBe(0);
    expect(W[6]).toBe(0);
  });

  it('TD(λ) at λ = 0 is TD(0) exactly, on every run', () => {
    for (const eta of RW_ETAS) expect(rwRun('trace', eta, 0).curve).toEqual(rwRun('td', eta).curve);
  });

  it('the RMS error starts at √(1/18) and the curves of the figure end where the readouts say', () => {
    expect(rwRms(V0)).toBeCloseTo(Math.sqrt(1 / 18), 12);
    expect(rwFmt(rwRun('td', 0.1).curve[0])).toBe('0.236');
    expect(rwFmt(rwRun('td', 0.1).curve[100])).toBe('0.054');
    expect(rwFmt(rwRun('mc', 0.02).curve[100])).toBe('0.081');
    expect(rwFmt(rwRun('trace', 0.1, 0.8).curve[100])).toBe('0.094');
    expect(rwFmt(rwRun('td', 0.1).curve[10])).toBe('0.128');
    expect(rwFmt(rwRun('mc', 0.02).curve[10])).toBe('0.196');
    expect(rwFmt(rwRun('mc', 0.1).curve[100])).toBe('0.197');
    expect(rwFmt(rwRun('trace', 0.1, 1).curve[100])).toBe('0.180');
  });

  it('the first run after 1, 10 and 100 episodes of TD(0) with η = 0.1', () => {
    const first = rwRun('td', 0.1).first;
    expect(first).toHaveLength(101);
    expect(first[0]).toEqual([0.5, 0.5, 0.5, 0.5, 0.5]);
    expect(first[1].map(rwFmt)).toEqual(['0.500', '0.500', '0.500', '0.500', '0.550']);
    expect(first[10].map(rwFmt)).toEqual(['0.315', '0.461', '0.495', '0.547', '0.684']);
    expect(first[100].map(rwFmt2)).toEqual(['0.19', '0.39', '0.54', '0.68', '0.85']);
  });

  it('a smaller step size is slower but less noisy for Monte Carlo; TD(0) beats Monte Carlo at their best step sizes', () => {
    const at = (m: 'mc' | 'td', eta: number, k: number) => rwRun(m, eta).curve[k];
    expect(at('mc', 0.02, 100)).toBeLessThan(at('mc', 0.05, 100));
    expect(at('mc', 0.02, 10)).toBeGreaterThan(at('mc', 0.05, 10));
    const bestMc = Math.min(...RW_ETAS.map((e) => at('mc', e, 100)));
    const bestTd = Math.min(...RW_ETAS.map((e) => at('td', e, 100)));
    expect(bestTd).toBeLessThan(bestMc);
  });
});

describe('RandomWalkPlot', () => {
  const init = { method: 'td' as const, eta: RW_ETAS[RW_INIT_PARAMS.eta], lam: RW_INIT_PARAMS.lam / 10, n: RW_INIT_PARAMS.n };

  it('the initial setting: TD(0) with η = 0.1 after 100 episodes, the two reference curves and the first run', () => {
    const html = renderToStaticMarkup(<RandomWalkPlot {...init} />);
    expect(html).toContain('data-method="td"');
    expect(html).toContain('<b data-v="rms">0.054</b>');
    expect(html).toContain('<b data-v="mc">0.081</b>');
    expect(html).toContain('<b data-v="td">0.054</b>');
    expect(html).toContain('<b data-v="est">0.19 0.39 0.54 0.68 0.85</b>（真值 0.17 0.33 0.50 0.67 0.83）');
    expect(html).toContain('当前（TD(0)，η = 0.1）第 100 回合后的 RMS 误差：');
    expect(count(html, /class="rwx__curve"/g)).toBe(3);
    expect(count(html, /class="rwx__dot"/g)).toBe(6);
    expect(html).toContain(`d="${rwCurvePath(rwRun('mc', 0.02).curve)}"`);
    expect(html).not.toContain('<!-- -->');
  });

  it('the linked keys follow the method: the current curve, the estimates and the first row', () => {
    for (const method of ['mc', 'td', 'trace'] as const) {
      const html = renderToStaticMarkup(<RandomWalkPlot {...init} method={method} />);
      expect(count(html, new RegExp(`data-hl="${method}"`, 'g')), method).toBe(method === 'trace' ? 3 : 5);
      expect(count(html, /data-hl="(mc|td|trace)"/g), method).toBe(7);
    }
  });

  it('TD(λ) shows λ in the setting; the readouts follow n', () => {
    expect(rwSetting('trace', 0.1, 0.8)).toBe('TD(λ)，η = 0.1，λ = 0.8');
    expect(rwSetting('mc', 0.02, 0.8)).toBe('蒙特卡洛，η = 0.02');
    const html = renderToStaticMarkup(<RandomWalkPlot method="trace" eta={0.1} lam={0.8} n={10} />);
    expect(html).toContain('当前（TD(λ)，η = 0.1，λ = 0.8）第 10 回合后的 RMS 误差：');
    expect(html).toContain(`<b data-v="rms">${rwFmt(rwRun('trace', 0.1, 0.8).curve[10])}</b>`);
    expect(html).toContain('<b data-v="mc">0.196</b>');
    expect(html).toContain('<b data-v="td">0.128</b>');
    expect(html).toContain(`x1="${rwEpisodeX(10)}"`);
  });

  it('the axes fit the board, the curves are clamped at 0.25 and the values at 0 and 1', () => {
    expect(rwEpisodeX(0)).toBe(RW.RX0);
    expect(rwEpisodeX(100)).toBe(RW.RX1);
    expect(rwRmsY(0.3)).toBe(RW.Y1);
    expect(rwRmsY(0)).toBe(RW.Y0);
    expect(rwValueY(1.2)).toBe(RW.Y1);
    expect(rwValueY(-0.1)).toBe(RW.Y0);
    expect(RW.RX1).toBeLessThanOrEqual(RW.W - 6);
    expect(RW.LEGEND_Y + 6).toBeLessThanOrEqual(RW.H);
    expect(RW_TRUE.map(rwFmt2)).toEqual(['0.17', '0.33', '0.50', '0.67', '0.83']);
  });
});
