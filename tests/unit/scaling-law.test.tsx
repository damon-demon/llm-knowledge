import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ScalingLawExplorer, { ScalingLawPlot } from '../../src/components/viz/ScalingLawExplorer';
import {
  SL_BUDGET_LABEL,
  SL_BUDGETS,
  SL_E,
  SL_EXPS,
  SL_GRID,
  SLX,
  SLX_RANGE,
  slFitSlope,
  slFmt,
  slIsoflopPoints,
  slLoss,
  slOptimal,
  slParabolaVertex,
  slParams,
  slSig,
  slStats,
  slxCurve,
  slxCX,
  slxCY,
  slxX,
  slxY,
} from '../../src/lib/scaling-law';

const render = (alpha: number, beta: number) => renderToStaticMarkup(<ScalingLawPlot alpha={alpha} beta={beta} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['slope', 'a', 'tpp-0', 'tpp-1', 'tpp-2', 'tpp-3'].map((k) => v(html, k));
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);
const ALL = SL_EXPS.flatMap((a) => SL_EXPS.map((b) => [a, b] as const));

/** 在 C = 6ND 上对 log₁₀ N 做细网格搜索，和闭式解对照 */
function bruteOptimal(alpha: number, beta: number, C: number): number {
  const p = slParams(alpha, beta);
  let best = { x: 0, y: Infinity };
  for (let x = 5; x <= 13; x += 1e-4) {
    const N = 10 ** x;
    const y = slLoss(p, N, C / (6 * N));
    if (y < best.y) best = { x, y };
  }
  return best.x;
}

describe('the toy loss and the closed-form optimum', () => {
  it('A and B make each term 0.5 at N = 10⁹ and D = 10¹⁰, above E = 2', () => {
    for (const [a, b] of [[0.3, 0.3], [0.15, 0.5], [0.5, 0.2]] as const) {
      const p = slParams(a, b);
      expect(slLoss(p, 1e9, 1e10)).toBeCloseTo(3, 12);
      expect(p.A).toBeCloseTo(0.5 * 1e9 ** a, 6);
      expect(p.B).toBeCloseTo(0.5 * 1e10 ** b, 6);
    }
    const p = slParams(0.3, 0.4);
    // 参数量大 10 倍，参数那一项乘上 10^(−0.3)；数据量大 10 倍，数据那一项乘上 10^(−0.4)
    expect(slLoss(p, 1e10, 1e10)).toBeCloseTo(2.5 + 0.5 * 10 ** -0.3, 12);
    expect(slLoss(p, 1e9, 1e11)).toBeCloseTo(2.5 + 0.5 * 10 ** -0.4, 12);
    expect(SL_E).toBe(2);
    // 指数、N、D、C 都要是正数，每个守卫各查一次
    expect(() => slParams(0, 0.3)).toThrow();
    expect(() => slParams(0.3, 0)).toThrow();
    expect(() => slLoss(p, 0, 1e10)).toThrow();
    expect(() => slLoss(p, 1e9, 0)).toThrow();
    expect(() => slOptimal(p, 0)).toThrow();
  });

  it('the closed form spends C = 6ND, meets the first-order condition αA/N^α = βB/D^β and matches a grid search', () => {
    for (const [a, b] of [[0.3, 0.3], [0.15, 0.5], [0.5, 0.15], [0.34, 0.28]] as const) {
      const p = slParams(a, b);
      for (const C of SL_BUDGETS) {
        const o = slOptimal(p, C);
        expect(6 * o.N * o.D).toBeCloseTo(C, -Math.log10(C) + 9);
        expect((a * p.A) / o.N ** a / ((b * p.B) / o.D ** b)).toBeCloseTo(1, 10);
        expect(Math.log10(o.N)).toBeCloseTo(bruteOptimal(a, b, C), 3);
        expect(o.a + o.b).toBeCloseTo(1, 14);
        expect(o.a).toBeCloseTo(b / (a + b), 14);
      }
    }
  });

  it('α = β gives a = b = 1/2 and ten tokens per parameter at every budget; the larger exponent wins', () => {
    const o = slOptimal(slParams(0.3, 0.3), 6e20);
    expect([o.a, o.b]).toEqual([0.5, 0.5]);
    // G = (A/B)^(1/(2α)) = (N₀/D₀)^(1/2)，N = (0.1 · 10²⁰)^(1/2)
    expect(o.G).toBeCloseTo(Math.sqrt(0.1), 12);
    expect(Math.log10(o.N)).toBeCloseTo(9.5, 12);
    expect(o.D / o.N).toBeCloseTo(10, 10);
    // β 大（数据那一项降得快）时多花在参数上：a = β/(α + β) > 1/2
    expect(slOptimal(slParams(0.15, 0.5), 6e20).a).toBeCloseTo(0.5 / 0.65, 14);
    expect(slOptimal(slParams(0.5, 0.15), 6e20).a).toBeCloseTo(0.15 / 0.65, 14);
    // G 里的 α、β 写反了，α ≠ β 时 N 就不对
    expect(Math.log10(slOptimal(slParams(0.15, 0.5), 6e20).N)).toBeCloseTo(bruteOptimal(0.15, 0.5, 6e20), 3);
    expect(Math.log10(slOptimal(slParams(0.15, 0.5), 6e20).N)).toBeCloseTo(8.9648, 3);
  });
});

describe('IsoFLOP and the fits', () => {
  it('each budget samples log N every quarter decade with D = C/(6N), and keeps the lowest point and three on each side', () => {
    expect([SL_GRID.K0 * SL_GRID.STEP, SL_GRID.K1 * SL_GRID.STEP, SL_GRID.HALF]).toEqual([6, 12, 3]);
    const p = slParams(0.3, 0.3);
    const pt = slIsoflopPoints(p, 6e20);
    expect(pt.logN).toEqual([8.75, 9, 9.25, 9.5, 9.75, 10, 10.25]);
    // 中间那个点：N = 10^9.5、D = 10^10.5，两项各是 0.5 · 10^(−0.15)
    expect(pt.loss[3]).toBeCloseTo(2 + 10 ** -0.15, 12);
    expect(pt.loss[0]).toBeCloseTo(2 + 0.5 * 10 ** (-0.3 * -0.25) + 0.5 * 10 ** (-0.3 * 1.25), 12);
    expect(Math.min(...pt.loss)).toBe(pt.loss[3]);
    for (const [a, b] of ALL)
      for (const C of SL_BUDGETS) {
        const q = slIsoflopPoints(slParams(a, b), C);
        expect(q.logN.length).toBe(7);
        expect(Math.min(...q.loss)).toBe(q.loss[3]);
      }
    // α = β 时顶点的 log N 是 log(C/6)/2 − 1/2：最低的格点离网格的两头正好 3 格时还能取，再近一格就抛错
    expect(slIsoflopPoints(p, 6 * 10 ** 14.5).logN[0]).toBe(6);
    expect(() => slIsoflopPoints(p, 6e14)).toThrow();
    expect(slIsoflopPoints(p, 6 * 10 ** 23.5).logN[6]).toBe(12);
    expect(() => slIsoflopPoints(p, 6e24)).toThrow();
  });

  it('the parabola vertex is exact on a parabola, in log N, wherever the points sit', () => {
    const xs = [7.1, 7.4, 7.6, 8.0, 8.3];
    expect(slParabolaVertex(xs, xs.map((x) => 3 * (x - 7.7) ** 2 + 2))).toBeCloseTo(7.7, 12);
    expect(slParabolaVertex([0, 1, 2], [4, 1, 0])).toBeCloseTo(2, 12);
    expect(() => slParabolaVertex([0, 1, 2], [0, 1, 0])).toThrow();
    expect(() => slParabolaVertex([0, 1], [1, 0])).toThrow();
    // 曲线不是抛物线、α ≠ β 时顶点不落在网格点上
    const st = slStats(0.15, 0.5);
    expect(st.vertices.map((x) => x.logN.toFixed(4))).toEqual(['7.3724', '8.1402', '8.9083', '9.6767']);
  });

  it('the slope is a least-squares fit of the four vertices, close to β/(α + β) for every slider setting', () => {
    expect(slFitSlope([1, 2, 3, 4], [3, 5, 7, 9])).toBeCloseTo(2, 14);
    // 不是两端连线的斜率（那是 4/3）
    expect(slFitSlope([0, 1, 2, 3], [0, 2, 1, 4])).toBeCloseTo(1.1, 14);
    expect(() => slFitSlope([1], [1])).toThrow();
    for (const [a, b] of ALL) {
      const st = slStats(a, b);
      expect(Math.abs(st.slope - b / (a + b)), `${a} ${b}`).toBeLessThan(0.0012);
      st.vertices.forEach((x, i) => expect(6 * x.N * x.D).toBeCloseTo(SL_BUDGETS[i], -Math.log10(SL_BUDGETS[i]) + 9));
    }
  });

  it('the readouts at the start, at both corners and in between', () => {
    expect(readouts(render(0.3, 0.3))).toEqual(['0.500', '0.500', '10.0', '10.0', '10.0', '10.0']);
    expect(readouts(render(0.15, 0.5))).toEqual(['0.768', '0.769', '1799', '524', '153', '44.3']);
    expect(readouts(render(0.5, 0.15))).toEqual(['0.232', '0.231', '0.0556', '0.191', '0.655', '2.26']);
    expect(readouts(render(0.3, 0.4))).toEqual(['0.571', '0.571', '34.1', '24.4', '17.7', '12.7']);
    expect(readouts(render(0.4, 0.3))).toEqual(['0.429', '0.429', '2.93', '4.10', '5.66', '7.85']);
    expect(readouts(render(0.15, 0.15))).toEqual(['0.500', '0.500', '10.0', '10.0', '10.0', '10.0']);
    expect([slSig(1799.4), slSig(44.29), slSig(0.05556), slSig(10)]).toEqual(['1799', '44.3', '0.0556', '10.0']);
  });
});

describe('the plot', () => {
  it('four IsoFLOP curves over the sampled range, shaded by budget, with seven models and a vertex each', () => {
    for (const [a, b] of ALL) expect(render(a, b)).not.toContain('<!--');
    const html = render(0.15, 0.5);
    const p = slParams(0.15, 0.5);
    const st = slStats(0.15, 0.5);
    const curves = [...html.matchAll(/<g class="slx__curve slx__c slx__c--(\d)" data-hl="loss" data-c="(\d)"><path class="slx__line" d="([^"]+)"><\/path><path class="slx__hit" d="([^"]+)"><\/path><\/g>/g)];
    expect(curves.map((m) => [m[1], m[2]])).toEqual([['0', '0'], ['1', '1'], ['2', '2'], ['3', '3']]);
    curves.forEach((m, i) => {
      expect(m[3]).toBe(m[4]);
      expect(m[3]).toBe(slxCurve(p, SL_BUDGETS[i], st.points[i].logN[0], st.points[i].logN[6]));
      expect(m[3].split(' ')[0]).toBe(`M${slxX(st.points[i].logN[0])},${slxY(st.points[i].loss[0])}`);
    });
    const dots = [...html.matchAll(/<g class="slx__pts" data-c="(\d)">((?:<circle class="slx__pt"[^>]*><\/circle>)+)<\/g>/g)];
    expect(dots.length).toBe(4);
    dots.forEach((m, i) => {
      const cs = [...m[2].matchAll(/cx="([\d.]+)" cy="([\d.]+)" r="1.6"/g)].map((c) => [Number(c[1]), Number(c[2])]);
      expect(cs).toEqual(st.points[i].logN.map((x, j) => [slxX(x), slxY(st.points[i].loss[j])]));
    });
    const top = [...html.matchAll(/<circle class="slx__vtx" cx="([\d.]+)" cy="([\d.]+)" r="3.5" data-hl="iso" data-c="(\d)"><\/circle>/g)].map((m) => m.slice(1).map(Number));
    expect(top.length).toBe(8);
    st.vertices.forEach((x, i) => {
      expect(top[i]).toEqual([slxX(x.logN), slxY(slLoss(p, x.N, x.D)), i]);
      expect(top[4 + i]).toEqual([slxCX(Math.log10(SL_BUDGETS[i])), slxCY(x.logN), i]);
    });
    // 小的预算在左上，大的在右下
    expect(top[0][0]).toBeLessThan(top[3][0]);
    expect(top[0][1]).toBeLessThan(top[3][1]);
  });

  it('the fitted line runs from the smallest budget to the largest with the fitted slope through the mean point', () => {
    const st = slStats(0.15, 0.5);
    const html = render(0.15, 0.5);
    const m = /<g class="slx__fit" data-hl="fit"><path class="slx__line" d="M([\d.]+),([\d.]+) L([\d.]+),([\d.]+)"><\/path><path class="slx__hit" d="([^"]+)"><\/path><\/g>/.exec(html)!;
    const [x0, y0, x1, y1] = m.slice(1, 5).map(Number);
    expect(x0).toBe(slxCX(Math.log10(6e18)));
    expect(x1).toBe(slxCX(Math.log10(6e21)));
    // 像素的斜率换回 log N 对 log C：横轴 3.5 个数量级 280px，纵轴 4 个数量级 80px
    const slope = ((y0 - y1) / 80) * 4 / (((x1 - x0) / 280) * 3.5);
    expect(slope).toBeCloseTo(st.slope, 2);
    expect(m[5]).toBe(`M${x0},${y0} L${x1},${y1}`);
    // α = β 时直线正好过四个顶点
    const h = render(0.3, 0.3);
    const f = /<g class="slx__fit" data-hl="fit"><path class="slx__line" d="M([\d.]+),([\d.]+) L([\d.]+),([\d.]+)"/.exec(h)!.slice(1).map(Number);
    expect([f[1], f[3]]).toEqual([slxCY(8.5), slxCY(10)]);
  });

  it('the legends, the ticks and the label say what is drawn', () => {
    const html = render(0.3, 0.3);
    expect([...html.matchAll(/<text class="slx__name"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['算力 C：', ...SL_BUDGET_LABEL, 'IsoFLOP 的最低点', '最小二乘拟合的直线']);
    expect(SL_BUDGET_LABEL).toEqual(['6×10¹⁸', '6×10¹⁹', '6×10²⁰', '6×10²¹']);
    expect([...SL_BUDGETS]).toEqual([6e18, 6e19, 6e20, 6e21]);
    // 图例的每一段短线和曲线是同一个 class，颜色浓淡一样
    expect([...html.matchAll(/<g class="slx__c slx__c--(\d)"><line class="slx__line"/g)].map((m) => m[1])).toEqual(['0', '1', '2', '3']);
    expect(html).toMatch(/<g class="slx__key" data-hl="loss"><text class="slx__name"[^>]*>算力 C：<\/text><g class="slx__c slx__c--0">/);
    expect(html).toMatch(/<g class="slx__key" data-hl="iso"><circle class="slx__vtx"[^>]*><\/circle><text class="slx__name"[^>]*>IsoFLOP 的最低点</);
    expect(html).toMatch(/<g class="slx__key slx__key--fit" data-hl="fit"><line class="slx__line"[^>]*><\/line><text class="slx__name"[^>]*>最小二乘拟合的直线</);
    expect([...html.matchAll(/<text class="slx__tick"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual([
      '2', '3', '4', 'loss', '10⁷', '10⁸', '10⁹', '10¹⁰', '10¹¹', '参数量 N',
      '10⁸', '10⁹', '10¹⁰', '10¹¹', '最低点的 N', '10¹⁹', '10²⁰', '10²¹', '10²²', '算力 C（FLOPs）',
    ]);
    expect(html).toContain('aria-label="α = 0.30、β = 0.30：IsoFLOP 最低点拟合的斜率 0.500，闭式解 β/(α + β) = 0.500"');
    expect(render(0.15, 0.5)).toContain('aria-label="α = 0.15、β = 0.50：IsoFLOP 最低点拟合的斜率 0.768，闭式解 β/(α + β) = 0.769"');
    expect(render(0.15, 0.5)).toContain('data-alpha="0.15" data-beta="0.50"');
  });

  it('the readouts light with their marks: loss, iso, fit and opt', () => {
    const html = render(0.3, 0.3);
    expect(count(html, /data-hl="loss"/g)).toBe(4 + 1);
    expect(count(html, /data-hl="iso"/g)).toBe(8 + 1 + 1);
    expect(count(html, /data-hl="fit"/g)).toBe(1 + 1 + 1);
    expect(count(html, /data-hl="opt"/g)).toBe(1);
    expect(count(html, /data-hl="/g)).toBe(19);
    expect([...html.matchAll(/<p class="slx__row" data-hl="(\w+)">/g)].map((m) => m[1])).toEqual(['fit', 'opt', 'iso']);
    expect(html).toContain('最低点的 log N 对 log C 拟合的斜率：<b data-v="slope">');
    expect(html).toContain('闭式解的指数 a = β/(α + β)：<b data-v="a">');
    expect(html).toContain('最低点的每参数 token 数（算力从小到大）：<span><b data-v="tpp-0">10.0</b></span><span>、<b data-v="tpp-1">');
  });

  it('every mark stays inside its plot for every slider setting, and the legends do not run into each other', () => {
    for (const [a, b] of ALL) {
      const st = slStats(a, b);
      for (const pt of st.points) {
        expect(pt.logN[0]).toBeGreaterThanOrEqual(SLX_RANGE.N[0]);
        expect(pt.logN[6]).toBeLessThanOrEqual(SLX_RANGE.N[1]);
        expect(Math.max(...pt.loss)).toBeLessThanOrEqual(SLX_RANGE.L[1]);
      }
      // 下图左上角写着「最低点的 N」，顶点和直线都在它下面
      for (const x of st.vertices) expect(slxCY(x.logN)).toBeGreaterThan(SLX.TOP2 + 12);
    }
    const key1 = 4 + 46 + 70 * 3 + 18 + textW('6×10²¹');
    expect(4 + textW('算力 C：')).toBeLessThanOrEqual(4 + 46);
    expect(18 + textW('6×10¹⁸')).toBeLessThan(70);
    expect(key1).toBeLessThanOrEqual(SLX.W);
    expect(SLX.X0 + 14 + textW('IsoFLOP 的最低点')).toBeLessThan(SLX.X0 + 134);
    expect(SLX.X0 + 152 + textW('最小二乘拟合的直线')).toBeLessThanOrEqual(SLX.W);
    expect(SLX.TOP + SLX.PH + 25).toBeLessThan(183 - 4);
    expect(SLX.TOP2 + SLX.PH2 + 25).toBeLessThanOrEqual(SLX.H - 4);
    expect(() => slxX(6.4)).toThrow();
    expect(() => slxY(4.6)).toThrow();
    expect(() => slxCX(22.1)).toThrow();
    expect(() => slxCY(6.9)).toThrow();
  });

  it('the explorable starts at α = β = 0.30', () => {
    const html = renderToStaticMarkup(<ScalingLawExplorer />);
    expect(html).not.toContain('<!--');
    expect(html).toContain('data-alpha="0.30" data-beta="0.30"');
    expect(SL_EXPS.map((x) => slFmt(x, 2))).toEqual(['0.15', '0.20', '0.25', '0.30', '0.35', '0.40', '0.45', '0.50']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['0.30', '0.30']);
    expect([...html.matchAll(/<span>([^<]*)<\/span><input type="range" min="(\d)" max="(\d)"/g)].map((m) => m.slice(1).join(' '))).toEqual(['α（参数量那一项的指数） 0 7', 'β（数据量那一项的指数） 0 7']);
    expect(html).toContain('A、B 取成 N = 10⁹、D = 10¹⁰ 时两项各是 0.5');
    expect(html).toContain('玩具 loss 的两个指数：拖动 α 和 β');
  });
});
