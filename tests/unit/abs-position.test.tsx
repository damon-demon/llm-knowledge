import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import AbsPosExplorer, { AP_PARAMS, PosPlot } from '../../src/components/viz/AbsPosExplorer';
import {
  AP_BASE,
  AP_D,
  AP_DELTAS,
  AP_EPS,
  AP_KEYS,
  AP_M_INIT,
  AP_PROJ_INIT,
  AP_PROJ_NAMES,
  AP_ROWS,
  AP_SEED,
  APX,
  apCosine,
  apCurve,
  apOmega,
  apPE,
  apProjections,
  apReadouts,
  apxCol,
  apxFill,
  apxRow,
  apxX,
  apxY,
} from '../../src/lib/abs-position';
import { mulberry32 } from '../../src/lib/mulberry32';

const render = (p: number, m: number) => renderToStaticMarkup(<PosPlot proj={p} m={m} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, k) => a + k);
const cells = (html: string) => [...html.matchAll(/<rect class="apx__cell" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)" fill-opacity="([\d.]+)"/g)];
const lines = (html: string) => [...html.matchAll(/<polyline class="(apx__[^"]*)" points="([^"]*)"/g)].map((m) => [m[1], m[2]]);
const points = (c: number[]) => c.map((x, k) => `${apxX(k)},${apxY(x)}`).join(' ');
const NB = '\u00a0';
// 随机投影时，m = 0 到 31 各自的读数：Δ = 0 处的余弦、实线最高点的 Δ、和 m = 0 的曲线最多差多少
const C0 = '0.691,0.710,0.688,0.620,0.577,0.625,0.705,0.759,0.764,0.721,0.693,0.699,0.683,0.652,0.657,0.678,0.682,0.697,0.726,0.742,0.758,0.761,0.736,0.706,0.685,0.674,0.690,0.715,0.707,0.691,0.722,0.760'.split(',');
const TOP = [0, 0, 0, 0, 1, 1, 0, 0, 12, 11, 0, 0, 6, 5, 3, 2, 1, 1, 0, 0, 0, 0, 0, 0, 6, 5, 4, 0, 2, 1, 1, 0];
const GAP = '0.000,0.141,0.227,0.227,0.310,0.312,0.212,0.257,0.329,0.313,0.264,0.209,0.197,0.297,0.326,0.251,0.206,0.217,0.186,0.171,0.213,0.263,0.267,0.220,0.175,0.175,0.216,0.248,0.230,0.200,0.167,0.128'.split(',');

describe('the sinusoidal encoding', () => {
  it('the setting: d = 32, b = 10⁴, 32 rows, 64 offsets, seed 2, ε = 0.2, the switch’s two states and keys', () => {
    expect([AP_D, AP_BASE, AP_ROWS, AP_DELTAS, AP_SEED, AP_EPS]).toEqual([32, 10000, 32, 64, 2, 0.2]);
    expect(AP_PROJ_NAMES).toEqual(['不投影', '随机投影']);
    expect(AP_KEYS).toEqual(['dot', 'proj']);
    expect([AP_PROJ_INIT, AP_M_INIT]).toEqual([0, 8]);
  });

  it('ωᵢ = b^(−2i/d): 1 on pair 0, falling by b^(−2/d) a pair, so the last pair of d = 32 is 10⁴^(−30/32)', () => {
    expect(apOmega(0, 32, 1e4)).toBe(1);
    // toBeCloseTo(…, 15)：|差| < 5 × 10⁻¹⁶（第二个比值用 14，|差| < 5 × 10⁻¹⁵）；b^(−2i/d) 和 10 的幂是两种 pow 的算法，末位可能不同
    expect(apOmega(15, 32, 1e4)).toBeCloseTo(10 ** -3.75, 15);
    for (let i = 1; i < 16; i++) expect(apOmega(i, 32, 1e4) / apOmega(i - 1, 32, 1e4)).toBeCloseTo(10 ** -0.25, 14);
    // b 和 d 换一次：d = 4、b = 100 时第 1 对是 100^(−1/2) = 0.1
    expect(apOmega(1, 4, 100)).toBeCloseTo(0.1, 15);
    // 守卫的两侧：第 15 对、d = 2、b 比 1 大一点能过；第 16 对、-1、1.5、奇数的 d、b = 1 报错
    expect(apOmega(0, 2, 1.0001)).toBe(1);
    for (const bad of [16, -1, 1.5]) expect(() => apOmega(bad, 32, 1e4)).toThrow(`pair index must be in [0, 15], got ${bad}`);
    expect(() => apOmega(0, 3, 1e4)).toThrow('d must be a positive even integer, got 3');
    expect(() => apOmega(0, 0, 1e4)).toThrow('d must be a positive even integer, got 0');
    expect(() => apOmega(0, 32, 1)).toThrow('the base b must be greater than 1, got 1');
  });

  it('dimension 2i is sin(m ωᵢ) and dimension 2i + 1 is cos(m ωᵢ)', () => {
    expect(apPE(0, 32, 1e4)).toEqual(Array.from({ length: 32 }, (_, j) => (j % 2 ? 1 : 0)));
    const p = apPE(3, 4, 100);
    // atol 1e-15：同一个 libm 算的 sin、cos，留末位的余地
    [Math.sin(3), Math.cos(3), Math.sin(0.3), Math.cos(0.3)].forEach((x, j) => expect(Math.abs(p[j] - x)).toBeLessThan(1e-15));
    const q = apPE(7, 32, 1e4);
    for (let i = 0; i < 16; i++) {
      expect(q[2 * i]).toBe(Math.sin(7 * apOmega(i, 32, 1e4)));
      expect(q[2 * i + 1]).toBe(Math.cos(7 * apOmega(i, 32, 1e4)));
    }
    // 守卫的两侧：位置 0 能过（上面），-1 和 1.5 报错
    expect(() => apPE(-1, 32, 1e4)).toThrow('the position must be a non-negative integer, got -1');
    expect(() => apPE(1.5, 32, 1e4)).toThrow('the position must be a non-negative integer, got 1.5');
    expect(() => apPE(0, 5, 1e4)).toThrow('d must be a positive even integer, got 5');
    expect(() => apPE(0, 32, 0.5)).toThrow('the base b must be greater than 1, got 0.5');
  });

  it('PE_m · PE_n = Σ cos((m − n) ωᵢ), so it depends only on m − n; every row’s squares sum to d/2', () => {
    for (const [m, n] of [[0, 5], [10, 15], [31, 36], [7, 7], [40, 3]]) {
      const dot = apPE(m, 32, 1e4).reduce((s, x, j) => s + x * apPE(n, 32, 1e4)[j], 0);
      const sum = range(0, 15).reduce((s, i) => s + Math.cos((m - n) * apOmega(i, 32, 1e4)), 0);
      // atol 1e-12：cos(a)cos(b) + sin(a)sin(b) 和 cos(a − b) 在末几位上不同
      expect(Math.abs(dot - sum)).toBeLessThan(1e-12);
    }
    for (const m of [0, 1, 31, 1000]) expect(Math.abs(apPE(m, 32, 1e4).reduce((s, x) => s + x * x, 0) - 16)).toBeLessThan(1e-12);
  });

  it('the cosine, with its guards', () => {
    expect(apCosine([1, 0], [0, 2])).toBe(0);
    expect(apCosine([3, 4], [6, 8])).toBe(1);
    expect(apCosine([1, 1], [-1, -1])).toBe(-1);
    expect(apCosine([1, 2, 2], [2, 1, 2])).toBeCloseTo(8 / 9, 15);
    expect(() => apCosine([1, 2], [1, 2, 3])).toThrow('two vectors of the same positive length, got 2 and 3');
    expect(() => apCosine([], [])).toThrow('two vectors of the same positive length, got 0 and 0');
    expect(() => apCosine([0, 0], [1, 2])).toThrow('the cosine of a zero vector is undefined');
    expect(() => apCosine([1, 2], [0, 0])).toThrow('the cosine of a zero vector is undefined');
  });
});

describe('the random projection and the curve', () => {
  it('W = I + ε(2u − 1), u drawn from mulberry32(seed): W_Q first, then W_K, both by rows', () => {
    const r = mulberry32(2);
    const u = Array.from({ length: 2 * 32 * 32 }, () => r());
    const { wq, wk } = apProjections(32, 2, 0.2);
    expect([wq.length, wq[0].length, wk.length, wk[31].length]).toEqual([32, 32, 32, 32]);
    expect(wq[0][0]).toBe(1 + 0.2 * (2 * u[0] - 1));
    expect(wq[0][1]).toBe(0.2 * (2 * u[1] - 1));
    expect(wq[1][0]).toBe(0.2 * (2 * u[32] - 1));
    expect(wq[31][31]).toBe(1 + 0.2 * (2 * u[1023] - 1));
    expect(wk[0][0]).toBe(1 + 0.2 * (2 * u[1024] - 1));
    expect(wk[2][5]).toBe(0.2 * (2 * u[1024 + 69] - 1));
    // ε = 0 是单位阵；种子和 d 换一次
    const id = apProjections(4, 7, 0);
    expect(id.wq).toEqual([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]);
    expect(id.wk).toEqual(id.wq);
    expect(apProjections(2, 3, 1).wq[0][0]).toBe(2 * mulberry32(3)());
    expect(() => apProjections(32, 2, -0.1)).toThrow('the perturbation size must be a non-negative finite number, got -0.1');
    expect(() => apProjections(32, 2, NaN)).toThrow('the perturbation size must be a non-negative finite number, got NaN');
    expect(() => apProjections(32, 2, Infinity)).toThrow('the perturbation size must be a non-negative finite number, got Infinity');
    expect(() => apProjections(3, 2, 0.2)).toThrow('d must be a positive even integer, got 3');
  });

  it('without the projection the curve is the average of cos(Δ ωᵢ) over the 16 pairs, the same at every m', () => {
    const want = range(0, 63).map((dl) => range(0, 15).reduce((s, i) => s + Math.cos(dl * apOmega(i, 32, 1e4)), 0) / 16);
    for (const m of range(0, 31)) {
      const c = apCurve(0, m);
      expect(c.length).toBe(64);
      // atol 1e-12：和上面一样，两种算法在末几位上不同
      c.forEach((x, dl) => expect(Math.abs(x - want[dl])).toBeLessThan(1e-12));
    }
    expect(want[0]).toBe(1);
    expect(Math.min(...want)).toBeGreaterThan(0.33);
  });

  it('with it, q = W_Q PE_m and k = W_K PE_{m+Δ}, and the curve moves with m', () => {
    const { wq, wk } = apProjections(32, 2, 0.2);
    const mv = (w: number[][], x: number[]) => w.map((row) => row.reduce((s, a, j) => s + a * x[j], 0));
    for (const [m, dl] of [[0, 0], [8, 12], [31, 63], [5, 1]]) {
      const want = apCosine(mv(wq, apPE(m, 32, 1e4)), mv(wk, apPE(m + dl, 32, 1e4)));
      expect(apCurve(1, m)[dl]).toBe(want);
    }
    // W_Q 和 W_K 对调的话，m = 8、Δ = 12 处的余弦不一样
    expect(Math.abs(apCosine(mv(wk, apPE(8, 32, 1e4)), mv(wq, apPE(20, 32, 1e4))) - apCurve(1, 8)[12])).toBeGreaterThan(0.01);
    // 守卫的两侧：开关 0、1 和位置 0、31 能过，别的报错
    expect(apCurve(1, 31).length).toBe(64);
    for (const bad of [2, -1, 0.5]) expect(() => apCurve(bad, 0)).toThrow(`the projection switch is 0 or 1, got ${bad}`);
    for (const bad of [32, -1, 2.5]) expect(() => apCurve(0, bad)).toThrow(`position ${bad} out of range`);
  });
});

describe('the readouts', () => {
  it('at every m with either switch state', () => {
    const off = range(0, 31).map((m) => apReadouts(0, m));
    const on = range(0, 31).map((m) => apReadouts(1, m));
    expect(off.map((r) => [r.c0, r.top, r.gap, r.sq])).toEqual(Array(32).fill(['1.000', 0, '0.000', '16.000']));
    expect(on.map((r) => r.c0)).toEqual(C0);
    expect(on.map((r) => r.top)).toEqual(TOP);
    expect(on.map((r) => r.gap)).toEqual(GAP);
    expect(on.map((r) => r.sq)).toEqual(Array(32).fill('16.000'));
    expect([off[3].name, off[3].key, on[3].name, on[3].key, on[3].m]).toEqual(['不投影', 'dot', '随机投影', 'proj', 3]);
  });

  it('no readout near a rounding midpoint and no near-tie for the top', () => {
    let worst = 1;
    let margin = Infinity;
    for (const p of [0, 1])
      for (const m of range(0, 31)) {
        const c = apCurve(p, m);
        const ref = apCurve(p, 0);
        const gap = Math.max(...c.map((x, k) => Math.abs(x - ref[k])));
        for (const x of p ? [c[0], gap] : []) worst = Math.min(worst, Math.abs(((x * 1000) % 1) - 0.5));
        const sorted = [...c].sort((a, b) => b - a);
        margin = Math.min(margin, sorted[0] - sorted[1]);
      }
    // 最近的一个离中点 0.03 个末位（第三位小数）；最高点比第二高的高出 9 × 10⁻⁵ 以上，比各种 libm 的末位差别大得多
    expect(worst).toBeGreaterThan(0.03);
    expect(margin).toBeGreaterThan(5e-5);
  });
});

describe('PosPlot', () => {
  it('1024 cells, row m at y = 22 + 3m and dimension j at x = 50 + 10j, each filled (value + 1)/2', () => {
    const cs = cells(render(0, 8));
    expect(cs.length).toBe(1024);
    cs.forEach((c, k) => {
      const r = Math.floor(k / 32);
      const j = k % 32;
      expect([Number(c[1]), Number(c[2]), Number(c[3]), Number(c[4]), Number(c[5])]).toEqual([apxCol(j), apxRow(r), 10, 3, apxFill(apPE(r, 32, 1e4)[j])]);
    });
    // 第 0 行：sin 0 = 0 填一半，cos 0 = 1 填满；第 1 行第 0 维是 sin 1
    expect(cs.slice(0, 4).map((c) => Number(c[5]))).toEqual([0.5, 1, 0.5, 1]);
    expect(Number(cs[32][5])).toBe(Number(((Math.sin(1) + 1) / 2).toFixed(3)));
    // 热图不随滑块变
    expect(cells(render(1, 31)).map((c) => c[0])).toEqual(cs.map((c) => c[0]));
  });

  it('the note’s two sentences on the columns: the left ones change fast, the right eight hardly change over the 32 rows', () => {
    const col = (j: number) => range(0, 31).map((r) => apxFill(apPE(r, 32, 1e4)[j]));
    const spread = (xs: number[]) => Math.max(...xs) - Math.min(...xs);
    expect(spread(col(0))).toBeGreaterThan(0.99);
    expect(spread(col(1))).toBeGreaterThan(0.99);
    for (const j of range(24, 31)) expect(spread(col(j))).toBeLessThan(0.02);
  });

  it('the frame around row m, its label and the heatmap’s ticks', () => {
    const html = render(0, 8);
    expect(html).toContain('<rect class="apx__row" x="49" y="45.5" width="322" height="4"></rect><text class="apx__mlabel" x="374" y="50.5">m</text>');
    expect(render(0, 31)).toContain('<rect class="apx__row" x="49" y="114.5" width="322" height="4"></rect><text class="apx__mlabel" x="374" y="119.5">m</text>');
    expect(render(1, 0)).toContain('<rect class="apx__row" x="49" y="21.5" width="322" height="4"></rect>');
    expect(html).toContain('<rect class="apx__hit" x="50" y="22" width="320" height="96"></rect>');
    expect(html).toContain('<rect class="apx__frame" x="50" y="22" width="320" height="96"></rect></g>');
    const yt = [...html.matchAll(/class="apx__ytick" x="46" y="([\d.]+)" text-anchor="end">([^<]*)</g)].map((m) => [m[2], Number(m[1])]);
    expect(yt).toEqual([
      ['0', 26.5],
      ['8', 50.5],
      ['16', 74.5],
      ['24', 98.5],
      ['31', 119.5],
      ['1', 149],
      ['0.5', 184],
      ['0', 219],
    ]);
    const ticks = [...html.matchAll(/class="apx__tick" x="([\d.]+)" y="(\d+)" text-anchor="middle">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])]);
    expect(ticks).toEqual([
      ...[0, 8, 16, 24, 31].map((j) => [String(j), apxCol(j) + 5, 18]),
      ...[0, 16, 32, 48, 63].map((k) => [String(k), apxX(k), 230]),
    ]);
    expect([...html.matchAll(/class="apx__rowname" x="(\d+)" y="(\d+)">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['位置', 4, 72],
      ['维度', 4, 18],
      ['余弦', 4, 184],
      ['Δ', 373, 230],
    ]);
    expect(count(html, /class="apx__grid"/g)).toBe(3);
    expect(html).toContain('<line class="apx__grid" x1="50" y1="146" x2="365" y2="146"></line>');
    expect(html).toContain('<line class="apx__grid" x1="50" y1="216" x2="365" y2="216"></line>');
  });

  it('the solid line is the current m and the dashed one m = 0, each with a hit line under it; the dot sits on the solid line’s top', () => {
    for (const [p, m] of [[0, 8], [1, 8], [1, 0], [1, 31], [0, 31]]) {
      const html = render(p, m);
      const cur = apCurve(p, m);
      const ref = apCurve(p, 0);
      expect(lines(html)).toEqual([
        ['apx__hitline', points(ref)],
        ['apx__hitline', points(cur)],
        ['apx__line apx__line--ref', points(ref)],
        ['apx__line', points(cur)],
      ]);
      const top = apReadouts(p, m).top;
      expect(html).toContain(`<circle class="apx__top" cx="${apxX(top)}" cy="${apxY(cur[top])}" r="2.5"></circle></g>`);
      expect(html).toContain(`<g class="apx__curves" data-hl="${AP_KEYS[p]}">`);
      expect(html).toContain(`data-proj="${p}" data-m="${m}"`);
    }
    // 不投影时两条线重合；随机投影时 m = 8 的实线从 Δ = 0 起就和虚线分开，最高点在 Δ = 12
    expect(points(apCurve(0, 8))).toBe(points(apCurve(0, 0)));
    expect(points(apCurve(0, 8)).startsWith('50,146 ')).toBe(true);
    const on = render(1, 8);
    expect(on).toContain('<polyline class="apx__line" points="50,162.51 55,166.72 ');
    expect(on).toContain('<polyline class="apx__line apx__line--ref" points="50,167.61 55,172.66 ');
    expect(on).toContain('<circle class="apx__top" cx="110" cy="161.82" r="2.5"></circle>');
  });

  it('the note’s sentences on the switch hold at every m: off, the lines coincide; on, they part for m ≠ 0 and the cosine at Δ = 0 is below 1', () => {
    for (const m of range(0, 31)) {
      expect(points(apCurve(0, m))).toBe(points(apCurve(0, 0)));
      if (m > 0) {
        expect(points(apCurve(1, m))).not.toBe(points(apCurve(1, 0)));
        expect(Number(apReadouts(1, m).gap)).toBeGreaterThan(0.1);
      }
      expect(apCurve(1, m)[0]).toBeLessThan(0.77);
    }
  });

  it('the keys: pe on the heatmap and its readout, dot or proj on the curves and the first readout, none on the second; the legend pairs', () => {
    for (const p of [0, 1]) {
      const html = render(p, 8);
      expect(count(html, /data-hl="pe"/g)).toBe(2);
      expect(count(html, new RegExp(`data-hl="${AP_KEYS[p]}"`, 'g'))).toBe(2);
      expect(count(html, new RegExp(`data-hl="${AP_KEYS[1 - p]}"`, 'g'))).toBe(0);
      expect(count(html, /class="apx__hit"/g)).toBe(1);
    }
    const html = render(0, 8);
    expect(html).toContain('<line class="apx__swatch apx__line" x1="4" y1="245" x2="16" y2="245"></line><text class="apx__name" x="20" y="248">位置 m 的曲线</text>');
    expect(html).toContain('<line class="apx__swatch apx__line apx__line--ref" x1="110" y1="245" x2="122" y2="245"></line><text class="apx__name" x="126" y="248">m = 0 的曲线</text>');
    expect(html).toContain('<circle class="apx__swatch apx__top" cx="214" cy="245" r="2.5"></circle><text class="apx__name" x="220" y="248">实线的最高点</text>');
  });

  it('the readout rows carry their keys and the numbers', () => {
    const off = render(0, 8);
    expect(['c0', 'top', 'gap', 'sq'].map((k) => v(off, k))).toEqual(['1.000', `Δ${NB}=${NB}0`, '0.000', '16.000']);
    expect(off).toContain(`<p class="apx__row-read" data-hl="dot">不投影：Δ = 0（同一个位置）的余弦 <b data-v="c0">1.000</b>，实线最高点在 <b data-v="top">Δ${NB}=${NB}0</b></p>`);
    expect(off).toContain('<p class="apx__row-read">和 m = 0 的曲线（虚线）最多相差 <b data-v="gap">0.000</b></p>');
    expect(off).toContain('<p class="apx__row-read" data-hl="pe">框出的第 8 行：32 个数的平方和 <b data-v="sq">16.000</b>（每一对 sin² + cos² = 1）</p>');
    const on = render(1, 8);
    expect(['c0', 'top', 'gap', 'sq'].map((k) => v(on, k))).toEqual(['0.764', `Δ${NB}=${NB}12`, '0.329', '16.000']);
    expect(on).toContain('<p class="apx__row-read" data-hl="proj">随机投影：Δ = 0（同一个位置）的余弦 ');
    expect(['c0', 'top', 'gap'].map((k) => v(render(1, 31), k))).toEqual(['0.760', `Δ${NB}=${NB}0`, '0.128']);
    expect(render(1, 3)).toContain('框出的第 3 行：');
    expect(on).toContain('aria-label="随机投影、m = 8：Δ = 0 处的余弦 0.764，曲线最高点在 Δ = 12，和 m = 0 的曲线最多相差 0.329"');
  });

  it('the geometry: the heatmap from (50, 22), the curve from 1 at y = 146 to 0 at y = 216, everything inside the board', () => {
    expect([apxCol(0), apxCol(31), apxRow(0), apxRow(31)]).toEqual([50, 360, 22, 115]);
    expect([apxX(0), apxX(63), apxY(1), apxY(0.5), apxY(0)]).toEqual([50, 365, 146, 181, 216]);
    expect(apxY(1 + 1e-12)).toBe(146);
    expect([apxFill(-1), apxFill(0), apxFill(1), apxFill(0.2345)]).toEqual([0, 0.5, 1, 0.617]);
    // 热图的底边在曲线的顶上，隔开一行字；刻度、图例都在画板里
    expect(apxRow(31) + APX.RH + 14).toBeLessThan(APX.CY);
    expect(APX.TICK_Y - 9).toBeGreaterThan(apxY(0) + 3);
    expect(APX.LEGEND_Y - APX.TICK_Y).toBeGreaterThanOrEqual(13);
    expect(APX.LEGEND_Y + 3).toBeLessThan(APX.H);
    expect(apxCol(31) + APX.CW + 4 + 20).toBeLessThan(APX.W);
    // 守卫的两侧
    for (const bad of [-1, 32, 0.5]) expect(() => apxCol(bad)).toThrow(`dimension ${bad} out of range`);
    for (const bad of [-1, 32]) expect(() => apxRow(bad)).toThrow(`position ${bad} out of range`);
    for (const bad of [-1, 64, 1.5]) expect(() => apxX(bad)).toThrow(`offset ${bad} out of range`);
    expect(() => apxY(-0.01)).toThrow('a cosine in [0, 1], got -0.01');
    expect(() => apxY(1.01)).toThrow('a cosine in [0, 1], got 1.01');
    expect(() => apxFill(1.5)).toThrow('a value in [-1, 1], got 1.5');
    expect(() => apxFill(-1.5)).toThrow('a value in [-1, 1], got -1.5');
  });

  it('the explorer starts at m = 8 without the projection, with the two slider labels', () => {
    const html = renderToStaticMarkup(<AbsPosExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="sinusoidal 位置编码和两个位置的余弦：拖动位置 m、打开或关上随机投影，看热图里框出的那一行、余弦随偏移 Δ 的曲线和读数">');
    expect(html).toContain('<p class="apx__note">设定：嵌入 d = 32 维（16 对），base b = 10⁴。上面的热图是位置 0 到 31 的 sinusoidal 编码，一行一个位置、一列一维：第 2i 维是 sin(m·ωᵢ)，第 2i + 1 维是 cos(m·ωᵢ)，ωᵢ = b^(−2i/d)。每格的填色比例是 (值 + 1)/2，−1 不填、+1 填满；左边几列随位置变得快，右边几列在这 32 个位置里几乎不变。下面是 q 和 k 的余弦随偏移 Δ（0 到 63）的曲线，q 取自位置 m、k 取自位置 m + Δ，实线是当前的 m，虚线是 m = 0。「不投影」时 q、k 就是两个位置的编码，余弦等于 cos(Δ·ωᵢ) 对 16 对的平均，只看 Δ，拖动 m 时实线一直和虚线重合。「随机投影」时 q、k 各乘上 W_Q、W_K，这两个矩阵是单位阵加上 0.2 乘上 [−1, 1) 里的随机数（固定种子，示意，不是训练出来的矩阵）：m 不是 0 时实线离开虚线，Δ = 0 处的余弦也不到 1。热图和不投影的曲线按这个设定精确算出，随机投影的曲线只是示意。</p>');
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['位置 m', '投影']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['8', '不投影']);
    expect(html).toContain('data-proj="0" data-m="8"');
    expect(v(html, 'gap')).toBe('0.000');
    expect(html).toContain('「不投影」时 q、k 就是两个位置的编码，余弦等于 cos(Δ·ωᵢ) 对 16 对的平均，只看 Δ，拖动 m 时实线一直和虚线重合。');
    expect(html).toContain('（固定种子，示意，不是训练出来的矩阵）');
    expect(html).toContain('热图和不投影的曲线按这个设定精确算出，随机投影的曲线只是示意。');
    expect(html).not.toContain('<!--');
  });

  it('AP_PARAMS: the position slider runs 0 to 31 and the switch has two states, with every step’s format', () => {
    expect(AP_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(AP_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([['m', '位置 m', 0, 31, 8], ['p', '投影', 0, 1, 0]]);
    expect(range(0, 31).map((i) => AP_PARAMS[0].format(i))).toEqual(range(0, 31).map(String));
    expect([0, 1].map((i) => AP_PARAMS[1].format(i))).toEqual(['不投影', '随机投影']);
  });
});
