import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import WeightDecayExplorer, { DecayPlot, WD_PARAMS } from '../../src/components/viz/WeightDecayExplorer';
import {
  WD_E,
  WD_EREF,
  WD_ETA_NAMES,
  WD_ETAS,
  WD_EVERY,
  WD_INIT,
  WD_LAMS,
  WD_MODES,
  WD_R0,
  WD_STEPS,
  WD_WINDOW,
  WDX,
  wdDecay,
  wdEquilibrium,
  wdFix,
  wdNorm,
  wdReadouts,
  wdShare,
  wdxK,
  wdxNorm,
  wdxShare,
  wdxT,
} from '../../src/lib/weight-decay';

const render = (ei: number, li: number, mode: number) => renderToStaticMarkup(<DecayPlot ei={ei} li={li} mode={mode} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const sharePoints = (s: number[]) => s.map((y, i) => `${wdxK(i * 100)},${wdxShare(y)}`).join(' ');
const normPoints = (r: number[]) => r.map((y, i) => `${wdxT(i * 100)},${wdxNorm(y)}`).join(' ');
const NB = '\u00a0';
const SETTINGS = [0, 1].flatMap((m) => WD_ETAS.flatMap((_, ei) => WD_LAMS.map((_, li) => [ei, li, m] as const)));
// 「乘学习率」时 5 个 η × 5 个 λ 的读数：τ（步）/ 训练步数的几倍 / 最后 1000 步占多少 / 初始化还剩多少 / 均方根的终点 / 平衡值，按 η 再按 λ 排
const MUL = [
  '400000/40.00/0.2%/97.5%/0.031/0.11 133333/13.33/0.7%/92.8%/0.030/0.065 40000/4.00/2.5%/77.9%/0.027/0.035 13333/1.33/7.2%/47.2%/0.020/0.020 4000/0.40/22.1%/8.2%/0.011/0.011',
  '200000/20.00/0.5%/95.1%/0.052/0.16 66667/6.67/1.5%/86.1%/0.050/0.091 20000/2.00/4.9%/60.7%/0.042/0.050 6667/0.67/13.9%/22.3%/0.028/0.029 2000/0.20/39.4%/0.7%/0.016/0.016',
  '100000/10.00/1.0%/90.5%/0.097/0.22 33333/3.33/3.0%/74.1%/0.088/0.13 10000/1.00/9.5%/36.8%/0.066/0.071 3333/0.33/25.9%/5.0%/0.041/0.041 1000/0.10/63.2%/0.0%/0.022/0.022',
  '50000/5.00/2.0%/81.9%/0.18/0.32 16667/1.67/5.8%/54.9%/0.15/0.18 5000/0.50/18.1%/13.5%/0.099/0.10 1667/0.17/45.1%/0.2%/0.058/0.058 500/0.05/86.5%/0.0%/0.032/0.032',
  '33333/3.33/3.0%/74.1%/0.26/0.39 11111/1.11/8.6%/40.7%/0.20/0.22 3333/0.33/25.9%/5.0%/0.12/0.12 1111/0.11/59.4%/0.0%/0.071/0.071 333/0.03/95.0%/0.0%/0.039/0.039',
];
// 「不乘学习率」时前四个读数只看 λ（d = 10⁻³λ），后两个按 η 再按 λ 排
const FREE_TAU = '100000/10.00/1.0%/90.5% 33333/3.33/3.0%/74.1% 10000/1.00/9.5%/36.8% 3333/0.33/25.9%/5.0% 1000/0.10/63.2%/0.0%'.split(' ');
const FREE_NORM = [
  '0.030/0.056 0.026/0.032 0.018/0.018 0.010/0.010 0.0056/0.0056',
  '0.051/0.11 0.046/0.065 0.034/0.035 0.020/0.020 0.011/0.011',
  '0.097/0.22 0.088/0.13 0.066/0.071 0.041/0.041 0.022/0.022',
  '0.19/0.45 0.17/0.26 0.13/0.14 0.082/0.082 0.045/0.045',
  '0.29/0.67 0.26/0.39 0.20/0.21 0.12/0.12 0.067/0.067',
];
const line = (r: ReturnType<typeof wdReadouts>) => `${r.tau}/${r.ratio}/${r.last}/${r.init}/${r.end}/${r.eq}`;

describe('the setting and the two decay rules', () => {
  it('10000 steps, a point every 100, the norm from 0.02, η_ref = 10⁻³, the last 1000 steps, the slider values', () => {
    expect([WD_STEPS, WD_EVERY, WD_R0, WD_EREF, WD_WINDOW]).toEqual([10000, 100, 0.02, 1e-3, 1000]);
    expect(WD_ETAS).toEqual([2.5e-4, 5e-4, 1e-3, 2e-3, 3e-3]);
    expect(WD_ETA_NAMES).toEqual([`2.5${NB}×${NB}10⁻⁴`, `5${NB}×${NB}10⁻⁴`, '10⁻³', `2${NB}×${NB}10⁻³`, `3${NB}×${NB}10⁻³`]);
    expect(WD_LAMS).toEqual([0.01, 0.03, 0.1, 0.3, 1]);
    expect(WD_MODES).toEqual(['乘学习率', '不乘学习率']);
    expect(WD_INIT).toEqual({ eta: 2, lam: 2, mode: 0 });
    // toBeCloseTo(…, 10)：字面量是 1 − 1/e 取 10 位小数，差 2.9 × 10⁻¹¹
    expect(WD_E).toBeCloseTo(0.6321205588, 10);
  });

  it('the decay per step: ηλ the torch 2.12.0 and 2.15.0 way, 10⁻³λ without the learning rate; the same at η = 10⁻³', () => {
    expect(wdDecay(2e-3, 0.1, 0)).toBe(2e-3 * 0.1);
    expect(wdDecay(2e-3, 0.1, 1)).toBe(1e-3 * 0.1);
    expect(wdDecay(5e-4, 0.3, 1)).toBe(1e-3 * 0.3);
    for (const l of WD_LAMS) expect(wdDecay(1e-3, l, 0)).toBe(wdDecay(1e-3, l, 1));
    // 换一个 η 时两种写法分得开
    expect(wdDecay(3e-3, 1, 0)).not.toBe(wdDecay(3e-3, 1, 1));
  });

  it('wdDecay’s guards on both sides', () => {
    // 0.5 × 1.9 在浮点里就是 0.95（差 0），1e-12 × 1e-6 和 1e-18 差 2 × 10⁻³⁴：两处都只差舍入
    expect(wdDecay(0.5, 1.9, 0)).toBeCloseTo(0.95, 15);
    expect(wdDecay(1e-12, 1e-6, 0)).toBeCloseTo(1e-18, 30);
    for (const bad of [0, -1e-3, Infinity, NaN]) expect(() => wdDecay(bad, 0.1, 0)).toThrow(`the learning rate must be a positive finite number, got ${bad}`);
    for (const bad of [0, -0.1, Infinity, NaN]) expect(() => wdDecay(1e-3, bad, 0)).toThrow(`the weight decay must be a positive finite number, got ${bad}`);
    for (const bad of [2, -1, 0.5, NaN]) expect(() => wdDecay(1e-3, 0.1, bad)).toThrow(`the decay switch is 0 or 1, got ${bad}`);
    // d 要在 (0, 1) 里：ηλ = 1 和 1000 × 10⁻³ 报错
    expect(() => wdDecay(1, 1, 0)).toThrow('the decay per step must be in (0, 1), got 1');
    expect(() => wdDecay(1e-3, 1000, 1)).toThrow('the decay per step must be in (0, 1), got 1');
    expect(() => wdDecay(2, 1, 0)).toThrow('the decay per step must be in (0, 1), got 2');
  });

  it('the share of the last k updates is 1 − (1 − d)^k, multiplied out step by step', () => {
    for (const d of [1e-4, 3e-3, 0.25]) {
      const s = wdShare(d);
      expect(s.length).toBe(101);
      expect(s[0]).toBe(0);
      // toBeCloseTo(…, 12)：连乘一万次和一次乘方差在末几位
      for (const i of [1, 10, 37, 100]) expect(s[i]).toBeCloseTo(1 - (1 - d) ** (i * 100), 12);
      for (let i = 1; i < 101; i++) expect(s[i]).toBeGreaterThanOrEqual(s[i - 1]);
    }
    // d = 10⁻⁴：回看 τ = 10000 步正好是 1 − (1 − 10⁻⁴)^10000 ≈ 1 − 1/e
    expect(wdShare(1e-4)[100]).toBeCloseTo(WD_E, 4);
    expect(Math.abs(wdShare(1e-4)[100] - WD_E)).toBeGreaterThan(1e-5);
    // 每 100 步取一个点：第 1 个点是 100 步，不是 1 步
    // toBeCloseTo(…, 12)：连乘 100 次和一次乘方差 6.7 × 10⁻¹⁶
    expect(wdShare(1e-3)[1]).toBeCloseTo(1 - 0.999 ** 100, 12);
    expect(wdShare(0.5)[1]).toBe(1);
    for (const bad of [0, 1, -0.1, NaN]) expect(() => wdShare(bad)).toThrow(`the decay per step must be in (0, 1), got ${bad}`);
    expect(wdShare(0.999999).length).toBe(101);
  });

  it('the per-coordinate RMS follows r² ← (1 − d)² r² + η² from 0.02, the closed form of 2305.17212’s eq. (16), towards η/√(2d − d²)', () => {
    for (const [eta, d] of [[1e-3, 1e-4], [3e-3, 3e-3], [2.5e-4, 1e-5], [0.1, 0.3]]) {
      const r = wdNorm(eta, d);
      expect(r.length).toBe(101);
      expect(r[0]).toBe(0.02);
      const a = (1 - d) ** 2;
      // r_t² = aᵗ r₀² + η²(1 − aᵗ)/(1 − a)；toBeCloseTo(…, 12)：递推和闭式差在末几位
      for (const i of [1, 10, 100]) expect(r[i]).toBeCloseTo(Math.sqrt(a ** (i * 100) * 0.0004 + (eta * eta * (1 - a ** (i * 100))) / (1 - a)), 12);
      // 不动点：(1 − d)² q² + η² = q²；toBeCloseTo(…, 15)：q² 在 0.0015 到 0.02 之间，两边只差几次舍入（实测不到 4 × 10⁻¹⁸）
      const q = wdEquilibrium(eta, d);
      expect((1 - d) ** 2 * q * q + eta * eta).toBeCloseTo(q * q, 15);
    }
    // d = ηλ 时平衡值是 √(η/(2λ − ηλ²))，比 √(η/(2λ)) 大一点；toBeCloseTo(…, 15)：同一个数的两种写法，只差几次舍入（实测不到 7 × 10⁻¹⁸，下面 0.51 那一行差 0）
    for (const [eta, lam] of [[1e-3, 0.1], [3e-3, 1], [0.1, 3]]) {
      expect(wdEquilibrium(eta, eta * lam)).toBeCloseTo(Math.sqrt(eta / (2 * lam - eta * lam * lam)), 15);
      expect(wdEquilibrium(eta, eta * lam)).toBeGreaterThan(Math.sqrt(eta / (2 * lam)));
    }
    expect(wdEquilibrium(0.1, 0.3)).toBeCloseTo(0.1 / Math.sqrt(0.51), 15);
    // 衰减快时第 10000 步已经在平衡值上；η 进了递推（换成 1 的话不一样）；toBeCloseTo(…, 12)：递推早就停在不动点上（实测差 0），12 位留出舍入的余地
    expect(wdNorm(1e-3, 0.1)[100]).toBeCloseTo(wdEquilibrium(1e-3, 0.1), 12);
    // (1 − 10⁻⁴)² = 0.99980001；toBeCloseTo(…, 12)：递推和闭式差 1.6 × 10⁻¹⁶
    expect(wdNorm(1e-3, 1e-4)[1]).toBeCloseTo(Math.sqrt(0.99980001 ** 100 * 0.0004 + (1e-6 * (1 - 0.99980001 ** 100)) / (1 - 0.99980001)), 12);
    for (const bad of [0, -1, Infinity, NaN]) {
      expect(() => wdNorm(bad, 0.1)).toThrow(`the learning rate must be a positive finite number, got ${bad}`);
      expect(() => wdEquilibrium(bad, 0.1)).toThrow(`the learning rate must be a positive finite number, got ${bad}`);
    }
    for (const bad of [0, 1, NaN]) {
      expect(() => wdNorm(1e-3, bad)).toThrow(`the decay per step must be in (0, 1), got ${bad}`);
      expect(() => wdEquilibrium(1e-3, bad)).toThrow(`the decay per step must be in (0, 1), got ${bad}`);
    }
  });

  it('wdFix: two significant digits, and its guard on both sides', () => {
    expect([0.00559, 0.0099, 0.01, 0.0661, 0.0995, 0.1, 0.894, 0.999, 1, 9.94].map(wdFix)).toEqual(['0.0056', '0.0099', '0.010', '0.066', '0.100', '0.10', '0.89', '1.00', '1.0', '9.9']);
    expect(wdFix(1e-6)).toBe('0.0000');
    for (const bad of [0, -0.1, 10, Infinity, NaN]) expect(() => wdFix(bad)).toThrow(`a norm in (0, 10), got ${bad}`);
  });
});

describe('the readouts', () => {
  it('every setting’s τ, its ratio to the run, the shares and the two norms', () => {
    WD_ETAS.forEach((e, ei) => {
      expect(WD_LAMS.map((l) => line(wdReadouts(e, l, 0))).join(' ')).toBe(MUL[ei]);
      expect(WD_LAMS.map((l) => line(wdReadouts(e, l, 1)))).toEqual(FREE_TAU.map((t, li) => `${t}/${FREE_NORM[ei].split(' ')[li]}`));
    });
    for (const [ei, li, m] of SETTINGS) expect(wdReadouts(WD_ETAS[ei], WD_LAMS[li], m).mode).toBe(WD_MODES[m]);
    // η = 10⁻³ 时两种写法给一样的读数
    for (const l of WD_LAMS) expect(wdReadouts(1e-3, l, 1)).toEqual({ ...wdReadouts(1e-3, l, 0), mode: '不乘学习率' });
  });

  it('the shares are the curve’s points at 1000 and 10000 steps; τ and the ratio are 1/d', () => {
    const r = wdReadouts(2e-3, 0.3, 0);
    const s = wdShare(6e-4);
    expect(r.last).toBe(`${(100 * s[10]).toFixed(1)}%`);
    expect(r.init).toBe(`${(100 * (1 - s[100])).toFixed(1)}%`);
    expect([r.tau, r.ratio]).toEqual(['1667', '0.17']);
    expect(r.end).toBe(wdFix(wdNorm(2e-3, 6e-4)[100]));
    expect(r.eq).toBe(wdFix(wdEquilibrium(2e-3, 6e-4)));
  });

  it('no readout sits near a rounding midpoint', () => {
    const mid = (x: number, dec: number) => Math.abs(((x * 10 ** dec) % 1) - 0.5);
    const dec = (x: number) => (x < 0.01 ? 4 : x < 0.1 ? 3 : x < 1 ? 2 : 1);
    let tau = 1;
    let pct = 1;
    let norm = 1;
    for (const [ei, li, m] of SETTINGS) {
      const e = WD_ETAS[ei];
      const d = wdDecay(e, WD_LAMS[li], m);
      const s = wdShare(d);
      tau = Math.min(tau, mid(1 / d, 0), mid(1 / d / WD_STEPS, 2));
      pct = Math.min(pct, mid(100 * s[10], 1), mid(100 * (1 - s[100]), 1));
      for (const x of [wdNorm(e, d)[100], wdEquilibrium(e, d)]) norm = Math.min(norm, mid(x, dec(x)));
    }
    // 最近的一个：τ 和倍数离中点 1/6 个末位，百分比 0.003 个末位（3 × 10⁻⁴ 个百分点），范数 0.0075 个末位：都比连乘一万次的舍入误差大得多
    expect(tau).toBeGreaterThan(0.1);
    expect(pct).toBeGreaterThan(0.002);
    expect(norm).toBeGreaterThan(0.005);
  });
});

describe('DecayPlot', () => {
  it('the titles, the frames, the ticks and the grid lines', () => {
    const html = render(2, 2, 0);
    expect([...html.matchAll(/class="wdx__title" x="(\d+)" y="(\d+)">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['回看 k 步的更新占多少', 36, 16],
      ['每个坐标的均方根（对数轴）', 230, 16],
    ]);
    expect(html).toContain('<rect class="wdx__frame" x="36" y="22" width="150" height="108"></rect>');
    expect(html).toContain('<rect class="wdx__frame" x="230" y="22" width="150" height="108"></rect>');
    expect([...html.matchAll(/class="wdx__tick" x="([\d.]+)" y="(\d+)" text-anchor="middle">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['0', 36, 145],
      ['5000', 111, 145],
      ['10000', 186, 145],
      ['回看的步数 k', 111, 156],
      ['0', 230, 145],
      ['5000', 305, 145],
      ['10000', 380, 145],
      ['步数', 305, 156],
    ]);
    expect([...html.matchAll(/class="wdx__ytick" x="(\d+)" y="([\d.]+)" text-anchor="end">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['0', 33, 133],
      ['0.5', 33, 79],
      ['1', 33, 25],
      ['1', 227, 25],
      ['0.1', 227, 68.2],
      ['0.01', 227, 111.4],
    ]);
    expect([...html.matchAll(/<line class="wdx__grid" x1="(\d+)" y1="([\d.]+)" x2="(\d+)" y2="([\d.]+)"/g)].map((m) => m.slice(1).map(Number))).toEqual([
      [36, 130, 186, 130],
      [36, 76, 186, 76],
      [36, 22, 186, 22],
      [230, 22, 380, 22],
      [230, 65.2, 380, 65.2],
      [230, 108.4, 380, 108.4],
    ]);
  });

  it('the share curve keyed decay, the 1 − 1/e line keyed tau with the dot at k = τ when τ is within the run, the norm curve and its equilibrium keyed norm', () => {
    for (const [ei, li, m] of [[2, 2, 0], [0, 0, 0], [4, 4, 0], [3, 1, 1], [0, 4, 1], [4, 0, 1]]) {
      const html = render(ei, li, m);
      const e = WD_ETAS[ei];
      const d = wdDecay(e, WD_LAMS[li], m);
      expect(html).toContain(`<g class="wdx__share" data-hl="decay"><polyline class="wdx__hitline" points="${sharePoints(wdShare(d))}"></polyline><polyline class="wdx__line" points="${sharePoints(wdShare(d))}"></polyline></g>`);
      const dot = 1 / d <= 10000 ? `<circle class="wdx__dot" cx="${wdxK(1 / d)}" cy="61.73" r="2.5"></circle>` : '';
      expect(html).toContain(`<g class="wdx__tau" data-hl="tau"><line class="wdx__hitline" x1="36" y1="61.73" x2="186" y2="61.73"></line><line class="wdx__ref" x1="36" y1="61.73" x2="186" y2="61.73"></line>${dot}</g>`);
      const y = wdxNorm(wdEquilibrium(e, d));
      const pts = normPoints(wdNorm(e, d));
      expect(html).toContain(
        `<g class="wdx__norm" data-hl="norm"><line class="wdx__hitline" x1="230" y1="${y}" x2="380" y2="${y}"></line><polyline class="wdx__hitline" points="${pts}"></polyline><line class="wdx__ref" x1="230" y1="${y}" x2="380" y2="${y}"></line><polyline class="wdx__line" points="${pts}"></polyline></g>`,
      );
      expect(html).toContain(`<div class="wdx" data-eta="${e}" data-lam="${WD_LAMS[li]}" data-mode="${m}">`);
    }
    // 起点 τ = 10000 步：圆点在右边框上；λ = 0.01 时 τ 比训练长，没有圆点；λ = 1 时在 1000 步
    expect(render(2, 2, 0)).toContain('<circle class="wdx__dot" cx="186" cy="61.73" r="2.5"></circle>');
    expect(count(render(2, 0, 0), /wdx__dot/g)).toBe(1);
    expect(render(2, 4, 1)).toContain('<circle class="wdx__dot" cx="51" cy="61.73" r="2.5"></circle>');
    expect(render(4, 2, 0)).toContain('<circle class="wdx__dot" cx="86" cy="61.73" r="2.5"></circle>');
    // 「不乘学习率」时左边只看 λ，右边仍跟着 η
    expect(render(0, 3, 1).match(/wdx__share[^]*?<\/g>/)?.[0]).toBe(render(4, 3, 1).match(/wdx__share[^]*?<\/g>/)?.[0]);
    expect(render(0, 3, 1).match(/wdx__norm[^]*?<\/g>/)?.[0]).not.toBe(render(4, 3, 1).match(/wdx__norm[^]*?<\/g>/)?.[0]);
  });

  it('the legend pairs, and each key on one figure group and one readout row', () => {
    const html = render(2, 2, 0);
    expect(html).toContain('<g class="wdx__pair wdx__pair--line"><line class="wdx__swatch wdx__line" x1="4" y1="168" x2="16" y2="168"></line><text class="wdx__name" x="20" y="171">当前设定</text></g>');
    expect(html).toContain('<g class="wdx__pair wdx__pair--ref"><line class="wdx__swatch wdx__ref" x1="74" y1="168" x2="86" y2="168"></line><text class="wdx__name" x="90" y="171">1 − 1/e 和平衡值</text></g>');
    expect(html).toContain('<g class="wdx__pair wdx__pair--dot"><circle class="wdx__swatch wdx__dot" cx="182" cy="168" r="2.5"></circle><text class="wdx__name" x="188" y="171">k = τ</text></g>');
    for (const [ei, li, m] of [[2, 2, 0], [0, 0, 1]]) {
      const h = render(ei, li, m);
      for (const k of ['tau', 'decay', 'norm']) expect(count(h, new RegExp(`data-hl="${k}"`, 'g'))).toBe(2);
      expect(count(h, /data-hl=/g)).toBe(6);
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const html = render(2, 2, 0);
    expect(['tau', 'ratio', 'last', 'init', 'end', 'eq'].map((k) => v(html, k))).toEqual([`10000${NB}步`, '1.00', '9.5%', '36.8%', '0.066', '0.071']);
    expect(html).toContain(`<p class="wdx__row-read" data-hl="tau">时间尺度 τ = 1/(ηλ) = <b data-v="tau">10000${NB}步</b>，是训练步数的 <b data-v="ratio">1.00</b>${NB}倍</p>`);
    expect(html).toContain(`<p class="wdx__row-read" data-hl="decay">最后 1000${NB}步的更新在指数移动平均里占 <b data-v="last">9.5%</b>，初始化还剩 <b data-v="init">36.8%</b></p>`);
    expect(html).toContain('<p class="wdx__row-read" data-hl="norm">每个坐标的均方根从 0.020 走到 <b data-v="end">0.066</b>，平衡值是 <b data-v="eq">0.071</b></p>');
    expect(html).toContain('aria-label="衰减乘学习率、η = 10⁻³、λ = 0.1：τ = 10000 步，最后 1000 步的更新占 9.5%，初始化还剩 36.8%；每个坐标的均方根从 0.020 走到 0.066，平衡值 0.071"');
    // 三行的次序：τ、份量、范数（README 和注释按第一、二、三行读数称呼它们；E2E 按 key 找行，查不出两行对调）
    const rows = (h: string) => [...h.matchAll(/<p class="wdx__row-read" data-hl="(\w+)">([^<]*)</g)].map((m) => [m[1], m[2]]);
    expect(rows(html)).toEqual([['tau', '时间尺度 τ = 1/(ηλ) = '], ['decay', `最后 1000${NB}步的更新在指数移动平均里占 `], ['norm', '每个坐标的均方根从 0.020 走到 ']]);
    const free = render(4, 4, 1);
    expect(rows(free).map((r) => r[0])).toEqual(['tau', 'decay', 'norm']);
    expect(free).toContain(`<p class="wdx__row-read" data-hl="tau">时间尺度 τ = 1/(10⁻³λ) = <b data-v="tau">1000${NB}步</b>，是训练步数的 <b data-v="ratio">0.10</b>${NB}倍</p>`);
    expect(free).toContain(`aria-label="衰减不乘学习率、η = 3${NB}×${NB}10⁻³、λ = 1：τ = 1000 步，最后 1000 步的更新占 63.2%，初始化还剩 0.0%；每个坐标的均方根从 0.020 走到 0.067，平衡值 0.067"`);
    expect(v(render(0, 0, 0), 'tau')).toBe(`400000${NB}步`);
    expect(v(render(0, 4, 1), 'end')).toBe('0.0056');
  });

  it('every setting renders inside the panels (the norms stay in [10^−2.5, 1]), with no comment nodes', () => {
    let lo = Infinity;
    let hi = 0;
    for (const [ei, li, m] of SETTINGS) {
      const html = render(ei, li, m);
      expect(html).not.toContain('<!--');
      const e = WD_ETAS[ei];
      const d = wdDecay(e, WD_LAMS[li], m);
      for (const x of [...wdNorm(e, d), wdEquilibrium(e, d)]) {
        lo = Math.min(lo, x);
        hi = Math.max(hi, x);
      }
    }
    // 最小的是 η = 2.5 × 10⁻⁴、λ = 1、不乘学习率时的平衡值 0.0056，最大的是 η = 3 × 10⁻³、λ = 0.01、不乘学习率时的 0.67
    // toBeCloseTo(…, 15)：和 wdEquilibrium 是同一个式子，只是把 d 和 d² 写成了字面量（实测差 0）
    expect(lo).toBeCloseTo(2.5e-4 / Math.sqrt(2e-3 - 1e-6), 15);
    expect(hi).toBeCloseTo(3e-3 / Math.sqrt(2e-5 - 1e-10), 15);
  });

  it('the geometry helpers, with their guards', () => {
    expect([wdxK(0), wdxK(5000), wdxK(10000), wdxT(0), wdxT(10000)]).toEqual([36, 111, 186, 230, 380]);
    expect([wdxShare(0), wdxShare(0.5), wdxShare(1), wdxShare(WD_E)]).toEqual([130, 76, 22, 61.73]);
    expect([wdxNorm(1), wdxNorm(0.1), wdxNorm(0.01), wdxNorm(10 ** -2.5)]).toEqual([22, 65.2, 108.4, 130]);
    expect(wdxNorm(0.066)).toBe(Number((22 - (Math.log10(0.066) * 108) / 2.5).toFixed(2)));
    // 两块面板之间留出纵轴刻度的位置；最右的「10000」9px 下宽约 27.1，一半 13.6，离画板的右边还要 1.5（Task 4 的 E2E 用这个边距查出框；规划时 RX 取过 236，出了框）；「步数」不压住刻度；
    // 横轴的名字（9px）的字框到基线下 2.7，图例的字（10px）到基线上 9.7，手机上图例取 168 时两者叠了 0.2（Task 4 的 E2E 查出），隔 15 留出 2.6；图例的字框到基线下 2.7，离画板的下边还要 0.5
    expect(WDX.LX + WDX.PW + 30).toBeLessThanOrEqual(WDX.RX);
    expect(WDX.RX + WDX.PW + 13.6 + 1.5).toBeLessThanOrEqual(WDX.W);
    expect(WDX.TICK_Y - 9).toBeGreaterThan(WDX.PY + WDX.PH);
    expect(WDX.LEGEND_Y - (WDX.TICK_Y + 11)).toBeGreaterThanOrEqual(15);
    expect(WDX.LEGEND_Y + 2.7 + 0.5).toBeLessThanOrEqual(WDX.H);
    for (const bad of [-1, 10001, NaN]) {
      expect(() => wdxK(bad)).toThrow(`step ${bad} out of range`);
      expect(() => wdxT(bad)).toThrow(`step ${bad} out of range`);
    }
    for (const bad of [-0.01, 1.01, NaN]) expect(() => wdxShare(bad)).toThrow(`a share in [0, 1], got ${bad}`);
    for (const bad of [0.003, 1.01, 0, NaN]) expect(() => wdxNorm(bad)).toThrow(`a norm in [10^-2.5, 1], got ${bad}`);
  });

  it('the explorer starts at η = 10⁻³, λ = 0.1 with the decay multiplied by the learning rate, with the three slider labels and the note', () => {
    const html = renderToStaticMarkup(<WeightDecayExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="AdamW 的 weight decay：拖动学习率 η 和 λ、切换衰减乘不乘学习率，看过去的更新在指数移动平均里占多少、范数怎样走到平衡值">');
    expect(html).toContain(
      '<p class="wdx__note">示意：学习率不变、没有 warmup，训练 10000 步。衰减照 torch 2.12.0、2.15.0 的 AdamW 写成每步先把权重乘上 1 − d：「乘学习率」时 d = ηλ；「不乘学习率」时 d = 10⁻³λ，像 1711.05101 的算法 2 那样衰减不乘学习率（那里只乘日程的系数，这里学习率不变），系数取成 η = 10⁻³ 时两种写法一样。照 2405.13698，权重可以看成初始化和过去每一步更新的指数加权平均，回看 k 步，这 k 步一共占 1 − (1 − d)ᵏ（左边的曲线），剩下的是初始化和更早的更新；横的虚线是 1 − 1/e ≈ 63.2%，曲线在 k = τ = 1/d 碰到它（圆点，τ 比训练步数长时不画）。右边照 2305.17212 的随机游走：每步的更新互不相关、和权重垂直（该文假设权重尺度不变），每个坐标的大小是 η（忽略 ε、偏差修正和动量），每个坐标的均方根从 0.02 起按 r² ← (1 − d)² r² + η² 走，横的虚线是平衡值 η/√(2d − d²)，d = ηλ 时就是 √(η/(2λ − ηλ²))。图里的数都由这个设定精确算出，不是在真实模型上测的。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['学习率 η', 'λ', '衰减']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['10⁻³', '0.1', '乘学习率']);
    expect(html).toContain('data-eta="0.001" data-lam="0.1" data-mode="0"');
    expect(v(html, 'init')).toBe('36.8%');
    expect(html).not.toContain('<!--');
  });

  it('WD_PARAMS: the η, λ and decay sliders, with every step’s format', () => {
    expect(WD_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(WD_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['e', '学习率 η', 0, 4, 2],
      ['l', 'λ', 0, 4, 2],
      ['m', '衰减', 0, 1, 0],
    ]);
    expect([0, 1, 2, 3, 4].map((i) => WD_PARAMS[0].format(i))).toEqual([`2.5${NB}×${NB}10⁻⁴`, `5${NB}×${NB}10⁻⁴`, '10⁻³', `2${NB}×${NB}10⁻³`, `3${NB}×${NB}10⁻³`]);
    expect([0, 1, 2, 3, 4].map((i) => WD_PARAMS[1].format(i))).toEqual(['0.01', '0.03', '0.1', '0.3', '1']);
    expect([0, 1].map((i) => WD_PARAMS[2].format(i))).toEqual(['乘学习率', '不乘学习率']);
  });
});
