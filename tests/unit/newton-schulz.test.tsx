import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import NewtonSchulzExplorer, { NS_PARAMS, NewtonSchulzPlot } from '../../src/components/viz/NewtonSchulzExplorer';
import { NS_COEFFS, NS_FORMULAS, NS_FRO, NS_INIT, NS_KMAX, NS_METHODS, NS_NORMED, NS_SIGMAS, NSX, nsCurveL, nsCurveR, nsErr, nsFmt, nsIter, nsPoly, nsReadouts, nsxE, nsxL, nsxR, nsxY } from '../../src/lib/newton-schulz';

const render = (method: number, k: number) => renderToStaticMarkup(<NewtonSchulzPlot method={method} k={k} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const S = '\u00a0×\u00a010';
// 每个步数的读数：k 步以后 16 个奇异值的最小值 / 最大值 / 离 1 最远的距离，按 k = 0, 1, …, 10 排
const CUBIC = `7.8${S}⁻⁴/0.78/1.00 1.2${S}⁻³/0.93/1.00 1.7${S}⁻³/0.99/1.00 2.6${S}⁻³/1.00/1.00 3.9${S}⁻³/1.00/1.00 5.9${S}⁻³/1.00/0.99 8.8${S}⁻³/1.00/0.99 0.013/1.00/0.99 0.020/1.00/0.98 0.030/1.00/0.97 0.045/1.00/0.96`;
const QUINTIC = `7.8${S}⁻⁴/0.78/1.00 2.7${S}⁻³/1.18/1.00 9.2${S}⁻³/1.17/0.99 0.032/1.20/0.97 0.11/1.18/0.89 0.37/1.16/0.63 0.69/1.20/0.31 0.68/1.13/0.32 0.68/1.13/0.32 0.68/1.13/0.32 0.68/1.13/0.32`;
const line = (m: number) => Array.from({ length: 11 }, (_, k) => nsReadouts(m, k)).map((r) => `${r.min}/${r.max}/${r.err}`).join(' ');

describe('the singular values, the two polynomials and k steps', () => {
  it('the methods, the coefficients, the formulas and the sliders’ start', () => {
    expect(NS_METHODS).toEqual(['三次', '五次']);
    expect(NS_COEFFS).toEqual([
      [1.5, -0.5, 0],
      [3.4445, -4.775, 2.0315],
    ]);
    expect(NS_FORMULAS).toEqual(['1.5σ − 0.5σ³', '3.4445σ − 4.7750σ³ + 2.0315σ⁵']);
    expect(NS_KMAX).toBe(10);
    expect(NS_INIT).toEqual({ method: 1, k: 5 });
  });

  it('16 singular values from 10⁻³ to 1, divided by the Frobenius norm 1.29', () => {
    expect(NS_SIGMAS).toHaveLength(16);
    expect(NS_SIGMAS[0]).toBe(1e-3);
    expect(NS_SIGMAS[15]).toBe(1);
    // 相邻两个差 10^0.2 倍：指数 −3 + 3i/15 本身有舍入，10 的幂再舍入一次，比值最多差几个 ulp；13 位（5 × 10⁻¹⁴）够，实测最大 1.3 × 10⁻¹⁵（i = 12）
    for (let i = 1; i < 16; i++) expect(NS_SIGMAS[i] / NS_SIGMAS[i - 1]).toBeCloseTo(10 ** 0.2, 13);
    // 平方和开方：Math.hypot 和逐项相加最多差几个 ulp，12 位（5 × 10⁻¹³）够；实测两者逐位相同（差 0）
    expect(NS_FRO).toBeCloseTo(Math.sqrt(NS_SIGMAS.reduce((s, x) => s + x * x, 0)), 12);
    expect(NS_FRO).toBeCloseTo(1.2889626, 6);
    expect(NS_NORMED[0]).toBeCloseTo(7.758177e-4, 9);
    expect(NS_NORMED[15]).toBeCloseTo(0.7758177, 6);
    // 除以 Frobenius 范数以后平方和是 1，最大的奇异值一定不超过 1
    expect(NS_NORMED.reduce((s, x) => s + x * x, 0)).toBeCloseTo(1, 14);
    expect(Math.max(...NS_NORMED)).toBeLessThan(1);
  });

  it('one step p(σ) = aσ + bσ³ + cσ⁵: the slope a at 0, p(1) = a + b + c, the quintic’s bump, and the guards on both sides', () => {
    // 同一个多项式的两种写法：σ(a + σ²(b + cσ²)) 和逐项相加差几个 ulp，σ ≤ 1.25 时 13 位（5 × 10⁻¹⁴）够；实测最大 1.1 × 10⁻¹⁵（五次，σ = 1.2）
    for (const m of [0, 1]) {
      const [a, b, c] = NS_COEFFS[m];
      for (const x of [0, 0.001, 0.3, 0.7, 1, 1.2]) expect(nsPoly(x, m)).toBeCloseTo(a * x + b * x ** 3 + c * x ** 5, 13);
    }
    expect(nsPoly(0, 0)).toBe(0);
    expect(nsPoly(1, 0)).toBe(1);
    // 0.7009999999999996：三个系数相加在浮点里差一点，3 位就看得出是 0.701
    expect(nsPoly(1, 1)).toBeCloseTo(0.701, 12);
    // 小的 σ 每步乘上约 a：三次是 1.5 倍，五次是 3.4445 倍（10⁻⁶ 时三次方项是 10⁻¹⁸，相对差 10⁻¹²）
    expect(nsPoly(1e-6, 0) / 1e-6).toBeCloseTo(1.5, 10);
    expect(nsPoly(1e-6, 1) / 1e-6).toBeCloseTo(3.4445, 10);
    // 五次的峰在 σ ≈ 0.5545，高约 1.2024；1.0501 附近是谷，约 0.6818
    expect(nsPoly(0.5545, 1)).toBeCloseTo(1.2024, 4);
    expect(nsPoly(1.0501, 1)).toBeCloseTo(0.6818, 4);
    expect(nsPoly(0.5545, 1)).toBeGreaterThan(nsPoly(0.54, 1));
    expect(nsPoly(0.5545, 1)).toBeGreaterThan(nsPoly(0.57, 1));
    for (const bad of [-1e-9, -1, NaN, Infinity]) expect(() => nsPoly(bad, 1)).toThrow(`a singular value must be a non-negative finite number, got ${bad}`);
    for (const bad of [2, -1, 0.5, NaN]) expect(() => nsPoly(0.5, bad)).toThrow(`the method switch is 0 or 1, got ${bad}`);
  });

  it('k steps compose p k times; the cubic reaches 1 from the middle, the quintic stalls between 0.68 and 1.14', () => {
    expect(nsIter(0.3, 1, 0)).toBe(0.3);
    expect(nsIter(0.3, 1, 2)).toBe(nsPoly(nsPoly(0.3, 1), 1));
    expect(nsIter(0.3, 0, 3)).toBe(nsPoly(nsPoly(nsPoly(0.3, 0), 0), 0));
    // 三次的迭代在 1 附近是二次收敛：0.5 走 10 步离 1 不到 10⁻¹²
    expect(Math.abs(nsIter(0.5, 0, 10) - 1)).toBeLessThan(1e-12);
    // 五次的不收敛到 1：走 8 步以后 16 个值都在 [0.68, 1.14] 里，最小的约 0.682
    for (const x of NS_NORMED) {
      const y = nsIter(x, 1, 8);
      expect(y).toBeGreaterThan(0.68);
      expect(y).toBeLessThan(1.14);
    }
    expect(nsIter(NS_NORMED[0], 1, 5)).toBeCloseTo(0.3694, 4);
    expect(nsIter(NS_NORMED[0], 0, 5)).toBeCloseTo(0.005891, 6);
    for (const bad of [-1, 11, 2.5, NaN]) expect(() => nsIter(0.5, 1, bad)).toThrow(`the number of steps must be an integer in [0, 10], got ${bad}`);
    expect(nsIter(0.5, 1, 10)).toBeGreaterThan(0);
  });

  it('the readout format: two decimals from 0.1, three from 0.01, two significant digits below, with no-break spaces', () => {
    expect([0.369, 1.1644, 0.1, 0.0447, 0.01, 0.0099, 7.758e-4].map(nsFmt)).toEqual(['0.37', '1.16', '0.10', '0.045', '0.010', `9.9${S}⁻³`, `7.8${S}⁻⁴`]);
    for (const bad of [0, -1, NaN, Infinity]) expect(() => nsFmt(bad)).toThrow(`a positive finite number, got ${bad}`);
  });

  it('the distance from 1 is the larger of the two sides: max |x − 1|, the spectral-norm distance to UVᵀ', () => {
    // 图里的 16 个值总是最小的那个离 1 最远，这里另取几组让上面那一侧更远
    expect(nsErr([0.9, 1.3])).toBeCloseTo(0.3, 15);
    expect(nsErr([0.5, 1.2])).toBeCloseTo(0.5, 15);
    expect(nsErr([1])).toBe(0);
    expect(() => nsErr([])).toThrow('at least one value');
  });

  it('the readouts at every step for both methods, none near a rounding midpoint', () => {
    expect(line(0)).toBe(CUBIC);
    expect(line(1)).toBe(QUINTIC);
    expect(nsReadouts(1, 5)).toEqual({ method: '五次', fro: '1.29', smin: `7.8${S}⁻⁴`, smax: '0.78', coef: '3.4445σ − 4.7750σ³ + 2.0315σ⁵', slope: '3.4445', p1: '0.701', min: '0.37', max: '1.16', err: '0.63' });
    expect(nsReadouts(0, 0)).toEqual({ method: '三次', fro: '1.29', smin: `7.8${S}⁻⁴`, smax: '0.78', coef: '1.5σ − 0.5σ³', slope: '1.5', p1: '1.000', min: `7.8${S}⁻⁴`, max: '0.78', err: '1.00' });
    for (const bad of [2, -1, NaN]) expect(() => nsReadouts(bad, 5)).toThrow(`the method switch is 0 or 1, got ${bad}`);
    expect(() => nsReadouts(1, 11)).toThrow('the number of steps must be an integer in [0, 10], got 11');
    // 每个读数离四舍五入的中点都在末位的 0.02 以外（最近的是三次走 10 步的离 1 最远 0.95529，离 0.955 差末位的 0.029）
    const digit = (x: number) => (x >= 0.1 ? 100 : x >= 0.01 ? 1000 : 10 / 10 ** Math.floor(Math.log10(x)));
    for (const m of [0, 1])
      for (let k = 0; k <= 10; k++) {
        const vals = NS_NORMED.map((x) => nsIter(x, m, k));
        for (const x of [Math.min(...vals), Math.max(...vals), Math.max(...vals.map((y) => Math.abs(y - 1))), NS_FRO, NS_NORMED[0], NS_NORMED[15]]) {
          const r = (x * digit(x)) % 1;
          expect(Math.abs(r - 0.5)).toBeGreaterThan(0.02);
        }
      }
  });

  it('the two curves: 126 points of p on [0, 1.25] and 201 points of k steps on 10⁻⁴ to 1', () => {
    const l = nsCurveL(1);
    expect(l).toHaveLength(126);
    expect(l[0]).toEqual([0, 0]);
    expect(l[100]).toEqual([1, nsPoly(1, 1)]);
    expect(l[125][0]).toBe(1.25);
    const r = nsCurveR(0, 3);
    expect(r).toHaveLength(201);
    expect(r[0]).toEqual([-4, nsIter(1e-4, 0, 3)]);
    expect(r[200]).toEqual([0, nsIter(1, 0, 3)]);
    expect(r[100][0]).toBe(-2);
    // 两边的值都在纵轴的 0 到 1.3 里：三次把 [0, 1] 映到 [0, 1]，五次在 [0, 1.25] 上最高约 1.2024
    for (const m of [0, 1]) {
      expect(Math.max(...nsCurveL(m).map(([, y]) => y))).toBeLessThan(1.21);
      for (let k = 0; k <= 10; k++) expect(Math.max(...nsCurveR(m, k).map(([, y]) => y))).toBeLessThan(1.21);
    }
  });
});

describe('NewtonSchulzPlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect([nsxL(0), nsxL(0.5), nsxL(1), nsxL(1.25)]).toEqual([30, 84.4, 138.8, 166]);
    expect([nsxE(-4), nsxE(-3), nsxE(-2), nsxE(0)]).toEqual([222, 263, 304, 386]);
    expect([nsxR(1e-4), nsxR(0.01), nsxR(1)]).toEqual([222, 304, 386]);
    expect([nsxY(1.3), nsxY(1), nsxY(0.5), nsxY(0)]).toEqual([22, 51.54, 100.77, 150]);
    for (const bad of [-0.01, 1.26, NaN]) expect(() => nsxL(bad)).toThrow(`a singular value in [0, 1.25], got ${bad}`);
    for (const bad of [-4.01, 0.01, NaN]) expect(() => nsxE(bad)).toThrow(`an exponent in [-4, 0], got ${bad}`);
    for (const bad of [9.9e-5, 1.01, NaN]) expect(() => nsxR(bad)).toThrow(`a singular value in [1e-4, 1], got ${bad}`);
    for (const bad of [-0.01, 1.31, NaN]) expect(() => nsxY(bad)).toThrow(`a value in [0, 1.3], got ${bad}`);
    // 右边纵轴的「0.5」（9px，约宽 13）离左边的框还有 20 以上；最右的「1」约宽 5，离画板的右边还要 10；
    // 刻度的字框（9px，约高 10.8）在框的下面；横轴的名字比刻度低 12（低 11 时 412px 宽的屏上量到过压住刻度 0.3）；图例和横轴的名字隔 16，图例的字框离画板的下边还要 2
    expect(NSX.LX + NSX.LW + 20 + 13 + 3).toBeLessThanOrEqual(NSX.RX);
    expect(NSX.RX + NSX.RW + 2.5 + 10).toBeLessThanOrEqual(NSX.W);
    expect(NSX.TICK_Y - 9).toBeGreaterThan(NSX.PY + NSX.PH);
    expect(NSX.NAME_Y - NSX.TICK_Y).toBeGreaterThanOrEqual(12);
    expect(NSX.LEGEND_Y - NSX.NAME_Y).toBeGreaterThanOrEqual(16);
    expect(NSX.LEGEND_Y + 2.7 + 2).toBeLessThanOrEqual(NSX.H);
  });

  it('the frames, the grid, the exact line at 1, the ticks and the titles', () => {
    const h = render(1, 5);
    expect(h).toContain('<text class="nsx__title" x="30" y="16">一步：σ 换成 p(σ)</text><text class="nsx__title" x="222" y="16">走 5 步以后的 16 个奇异值</text>');
    expect(render(0, 10)).toContain('<text class="nsx__title" x="222" y="16">走 10 步以后的 16 个奇异值</text>');
    expect(h).toContain('<rect class="nsx__frame" x="30" y="22" width="136" height="128"></rect><line class="nsx__grid" x1="30" y1="100.77" x2="166" y2="100.77"></line>');
    expect(h).toContain('<rect class="nsx__frame" x="222" y="22" width="164" height="128"></rect><line class="nsx__grid" x1="222" y1="100.77" x2="386" y2="100.77"></line>');
    expect(h).toContain('<line class="nsx__exact" x1="30" y1="51.54" x2="166" y2="51.54"></line>');
    expect(h).toContain('<line class="nsx__exact" x1="222" y1="51.54" x2="386" y2="51.54"></line>');
    expect([...h.matchAll(/class="nsx__ytick" x="([^"]+)" y="([^"]+)" text-anchor="end">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual(['0.5@27,103.77', '1@27,54.54', '0.5@219,103.77', '1@219,54.54']);
    expect([...h.matchAll(/class="nsx__tick" x="([^"]+)" y="([^"]+)" text-anchor="middle">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual([
      '0@30,161',
      '0.5@84.4,161',
      '1@138.8,161',
      '10⁻⁴@222,161',
      '10⁻³@263,161',
      '10⁻²@304,161',
      '10⁻¹@345,161',
      '1@386,161',
      'σ@98,173',
      '归一化以后的 σ（对数刻度）@304,173',
    ]);
  });

  it('the curves: the current method in its groups, the other one dashed outside them, on both sides', () => {
    const L = (m: number) => nsCurveL(m).map(([x, y]) => `${nsxL(x)},${nsxY(y)}`).join(' ');
    const R = (m: number, k: number) => nsCurveR(m, k).map(([e, y]) => `${nsxE(e)},${nsxY(y)}`).join(' ');
    for (const [m, k] of [[1, 5], [0, 5], [1, 0], [0, 10]]) {
      const h = render(m, k);
      expect(h).toContain(`<polyline class="nsx__curve nsx__curve--other" points="${L(1 - m)}"></polyline><g class="nsx__poly" data-hl="poly"><polyline class="nsx__hitline" points="${L(m)}"></polyline><polyline class="nsx__curve" points="${L(m)}"></polyline></g><polyline class="nsx__curve nsx__curve--other" points="${R(1 - m, k)}"></polyline><g class="nsx__norm" data-hl="norm">`);
      expect(h).toContain(`<g class="nsx__iter" data-hl="iter"><polyline class="nsx__hitline" points="${R(m, k)}"></polyline><polyline class="nsx__curve" points="${R(m, k)}"></polyline><circle class="nsx__dot"`);
    }
    // 几个点：五次在 σ = 1 处是 0.701，三次是 1；右边 k = 0 时曲线就是 y = σ
    expect(L(1).split(' ')[100]).toBe(`138.8,${nsxY(0.701)}`);
    expect(L(0).split(' ')[100]).toBe('138.8,51.54');
    expect(R(1, 0).split(' ')[200]).toBe('386,51.54');
    expect(R(1, 0).split(' ')[150]).toBe(`345,${nsxY(0.1)}`);
  });

  it('the rug of the 16 normalised singular values in the norm group, and the 16 dots after k steps in the iter group', () => {
    const h = render(1, 5);
    const xs = NS_NORMED.map(nsxR);
    expect(xs[0]).toBe(258.48);
    expect(xs[15]).toBe(381.48);
    const rug = xs.map((x) => `<line class="nsx__rug" x1="${x}" y1="144" x2="${x}" y2="150"></line>`).join('');
    expect(h).toContain(`<g class="nsx__norm" data-hl="norm"><line class="nsx__hitline" x1="258.48" y1="147" x2="381.48" y2="147"></line>${rug}</g>`);
    for (const [m, k] of [[1, 5], [0, 0], [0, 10], [1, 8]]) {
      const dots = NS_NORMED.map((s) => `<circle class="nsx__dot" cx="${nsxR(s)}" cy="${nsxY(nsIter(s, m, k))}" r="2.5"></circle>`).join('');
      expect(render(m, k)).toContain(`${dots}</g><g class="nsx__key">`);
    }
    // 五次走 5 步以后最小的那个值 0.369 落在 0.5 的网格线下面，三次走 0 步时最大的 0.776 在 1 的点线下面
    expect(h).toContain('<circle class="nsx__dot" cx="258.48" cy="113.62" r="2.5"></circle>');
    expect(render(0, 0)).toContain('<circle class="nsx__dot" cx="381.48" cy="73.61" r="2.5"></circle>');
  });

  it('the legend pairs, and each key on one figure group and one readout row', () => {
    const h = render(1, 5);
    expect(h).toContain('<g class="nsx__pair nsx__pair--cur"><line class="nsx__swatch nsx__curve" x1="4" y1="186" x2="16" y2="186"></line><text class="nsx__name" x="20" y="189">当前方法</text></g>');
    expect(h).toContain('<g class="nsx__pair nsx__pair--other"><line class="nsx__swatch nsx__curve nsx__curve--other" x1="72" y1="186" x2="84" y2="186"></line><text class="nsx__name" x="88" y="189">另一个方法</text></g>');
    expect(h).toContain('<g class="nsx__pair nsx__pair--exact"><line class="nsx__swatch nsx__exact" x1="150" y1="186" x2="162" y2="186"></line><text class="nsx__name" x="166" y="189">精确：都是 1</text></g>');
    expect(h).toContain('<g class="nsx__pair nsx__pair--dot"><circle class="nsx__swatch nsx__dot" cx="246" cy="186" r="2.5"></circle><text class="nsx__name" x="252" y="189">奇异值（走 k 步以后）</text></g>');
    for (const [m, k] of [[1, 5], [0, 0], [0, 10]]) {
      const r = render(m, k);
      for (const key of ['norm', 'poly', 'iter']) expect(count(r, new RegExp(`data-hl="${key}"`, 'g'))).toBe(2);
      expect(count(r, /data-hl=/g)).toBe(6);
      expect(count(r, /class="nsx__rug"/g)).toBe(16);
      expect(count(r, /class="nsx__dot"/g)).toBe(16);
      expect(r).not.toContain('<!--');
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const h = render(1, 5);
    expect(['fro', 'smin', 'smax', 'coef', 'slope', 'p1', 'min', 'max', 'err'].map((k) => v(h, k))).toEqual(['1.29', `7.8${S}⁻⁴`, '0.78', '3.4445σ − 4.7750σ³ + 2.0315σ⁵', '3.4445', '0.701', '0.37', '1.16', '0.63']);
    expect(h).toContain(`<p class="nsx__row-read" data-hl="norm">除以 Frobenius 范数 <b data-v="fro">1.29</b> 以后，奇异值从 <b data-v="smin">7.8${S}⁻⁴</b> 到 <b data-v="smax">0.78</b></p>`);
    expect(h).toContain('<p class="nsx__row-read" data-hl="poly">一步 p(σ) = <b data-v="coef">3.4445σ − 4.7750σ³ + 2.0315σ⁵</b>，p′(0) = <b data-v="slope">3.4445</b>，p(1) = <b data-v="p1">0.701</b></p>');
    expect(h).toContain('<p class="nsx__row-read" data-hl="iter">走 5\u00a0步以后：最小 <b data-v="min">0.37</b>，最大 <b data-v="max">1.16</b>，离 1 最远 <b data-v="err">0.63</b></p>');
    expect(h).toContain('aria-label="五次 Newton–Schulz、5 步：一步的 p′(0) = 3.4445，p(1) = 0.701；5 步以后最小的奇异值 0.37，最大 1.16，离 1 最远 0.63"');
    expect(h).toContain('<div class="nsx" data-method="1" data-k="5">');
    // 三行的次序：归一化、一步、k 步
    expect([...h.matchAll(/<p class="nsx__row-read" data-hl="(\w+)"/g)].map((m) => m[1])).toEqual(['norm', 'poly', 'iter']);
    const c = render(0, 10);
    expect(['coef', 'slope', 'p1', 'min', 'max', 'err'].map((k) => v(c, k))).toEqual(['1.5σ − 0.5σ³', '1.5', '1.000', '0.045', '1.00', '0.96']);
    expect(c).toContain('<p class="nsx__row-read" data-hl="iter">走 10\u00a0步以后：最小 <b data-v="min">0.045</b>');
    expect(c).toContain('aria-label="三次 Newton–Schulz、10 步：一步的 p′(0) = 1.5，p(1) = 1.000；10 步以后最小的奇异值 0.045，最大 1.00，离 1 最远 0.96"');
    expect(c).toContain('<div class="nsx" data-method="0" data-k="10">');
  });

  it('the explorer starts at the quintic with 5 steps, with the two slider labels and the note', () => {
    const html = renderToStaticMarkup(<NewtonSchulzExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="Newton–Schulz 迭代：切换三次和五次的多项式、拖动步数，看奇异值怎样被推向 1">');
    expect(html).toContain(
      '<p class="nsx__note">示意：一个矩阵的 16 个奇异值从 10⁻³ 到 1 按对数均匀取，先除以 Frobenius 范数（右边底下的短线），再走 k 步 Newton–Schulz 迭代。每一步把每个奇异值 σ 换成 p(σ) = aσ + bσ³ + cσ⁵（左边），奇异向量不变，所以只看奇异值就够了；精确的正交化把它们都换成 1（点线）。三次的系数 (1.5, −0.5, 0) 是经典的迭代，五次的 (3.4445, −4.7750, 2.0315) 是 Keller Jordan 的博客和 torch 2.12.0、2.15.0 的 torch.optim.Muon 的默认值。图里的数都在 float64 里精确算出，torch 实际在 bfloat16 里算。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['方法', '步数 k']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['五次', '5']);
    expect(html).toContain('<div class="nsx" data-method="1" data-k="5">');
    expect(html).not.toContain('<!--');
  });

  it('NS_PARAMS: the method and step sliders, with every step’s format', () => {
    expect(NS_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(NS_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['m', '方法', 0, 1, 1],
      ['k', '步数 k', 0, 10, 5],
    ]);
    expect([0, 1].map((i) => NS_PARAMS[0].format(i))).toEqual(['三次', '五次']);
    expect(Array.from({ length: 11 }, (_, i) => NS_PARAMS[1].format(i))).toEqual(['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10']);
  });
});
