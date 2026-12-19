import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import InferenceCostExplorer, { InferenceCostPlot } from '../../src/components/viz/InferenceCostExplorer';
import {
  IA_BISECT,
  IA_DINF,
  IA_DINF_LABEL,
  IA_EXP,
  IA_LOSSES,
  ICX,
  ICX_RANGE,
  iaChinchilla,
  iaMinN,
  iaOptimal,
  iaPct,
  iaPow10,
  iaSci,
  iaStats,
  iaTokensForLoss,
  iaTotalFlops,
  icxCurveFn,
  icxPath,
  icxX,
  icxY,
  slLoss,
  slOptimal,
  slParams,
} from '../../src/lib/scaling-law';

const render = (l: number, dinf: number) => renderToStaticMarkup(<InferenceCostPlot l={l} dinf={dinf} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['chin-n', 'chin-tpp', 'opt-n', 'opt-tpp', 'chin-total', 'opt-total', 'saving'].map((k) => v(html, k));
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);
const ALL = IA_LOSSES.flatMap((l) => IA_DINF.map((d) => [l, d] as const));
const P = slParams(IA_EXP, IA_EXP);
/** 像素换回 log₁₀ N 和 log₁₀ FLOPs */
const backX = (px: number) => ICX_RANGE.N[0] + ((px - ICX.X0) / (ICX.X1 - ICX.X0)) * (ICX_RANGE.N[1] - ICX_RANGE.N[0]);
const backY = (py: number) => ICX_RANGE.F[0] + ((ICX.TOP + ICX.PH - py) / ICX.PH) * (ICX_RANGE.F[1] - ICX_RANGE.F[0]);
const pathPts = (d: string) => [...d.matchAll(/[ML]([\d.]+),([\d.]+)/g)].map((m) => [Number(m[1]), Number(m[2])]);

/** 在 N 的下限和 Chinchilla 的 N 之间对 log₁₀ N 做细网格搜索，和二分的结果对照 */
function bruteOptimal(l: number, dinf: number): number {
  const lo = Math.log10(iaMinN(P, l));
  const hi = Math.log10(iaChinchilla(P, l).N);
  let best = { x: hi, y: Infinity };
  for (let x = lo + 1e-5; x <= hi; x += 1e-5) {
    const N = 10 ** x;
    const y = iaTotalFlops(N, iaTokensForLoss(P, l, N), dinf);
    if (y < best.y) best = { x, y };
  }
  return best.x;
}

describe('training to a fixed loss and the total cost with inference', () => {
  it('the tokens needed for loss ℓ give back ℓ, and the smallest N cannot reach it', () => {
    for (const l of IA_LOSSES) {
      const nMin = iaMinN(P, l);
      // N 到下限时参数那一项正好是 ℓ − E
      expect(P.A / nMin ** P.alpha).toBeCloseTo(l - 2, 12);
      for (const k of [1.5, 3, 10, 100]) {
        const N = k * nMin;
        expect(slLoss(P, N, iaTokensForLoss(P, l, N))).toBeCloseTo(l, 12);
      }
      // N 越小要的 token 越多
      expect(iaTokensForLoss(P, l, 2 * nMin)).toBeGreaterThan(iaTokensForLoss(P, l, 4 * nMin));
      expect(() => iaTokensForLoss(P, l, nMin * 0.999)).toThrow();
    }
    // ℓ = 2.5 时下限正好是 10⁹：参数那一项在 N = 10⁹ 时是 0.5
    expect(iaMinN(P, 2.5)).toBeCloseTo(1e9, 0);
    expect(() => iaMinN(P, 2)).toThrow();
    expect(() => iaChinchilla(P, 2)).toThrow();
  });

  it('training costs 6N per token and inference 2N per token', () => {
    expect(iaTotalFlops(2, 3, 5)).toBe(6 * 2 * 3 + 2 * 2 * 5);
    expect(iaTotalFlops(1e9, 1e10, 0)).toBe(6e19);
    expect(iaTotalFlops(1e9, 0, 1e12)).toBe(2e21);
  });

  it('without inference the cheapest N is the closed-form optimum of the budget that reaches ℓ, 10 tokens per parameter at α = β', () => {
    for (const l of IA_LOSSES) {
      const c = iaChinchilla(P, l);
      expect(slLoss(P, c.N, c.D)).toBeCloseTo(l, 12);
      const o = slOptimal(P, 6 * c.N * c.D);
      expect(o.N / c.N).toBeCloseTo(1, 12);
      expect(c.D / c.N).toBeCloseTo(10, 10);
      expect(iaOptimal(P, l, 0)).toEqual(c);
    }
    expect(iaChinchilla(P, 3).N).toBeCloseTo(1e9, 0);
    // α ≠ β 时也是同一个点：参数那一项和数据那一项之比是 β : α
    for (const [a, b] of [[0.15, 0.5], [0.5, 0.2]] as const) {
      const q = slParams(a, b);
      const c = iaChinchilla(q, 2.8);
      expect(slLoss(q, c.N, c.D)).toBeCloseTo(2.8, 12);
      expect(slOptimal(q, 6 * c.N * c.D).N / c.N).toBeCloseTo(1, 10);
      expect((q.A / c.N ** a) / (q.B / c.D ** b)).toBeCloseTo(b / a, 10);
    }
  });

  it('with inference the bisection lands on the minimum of the total cost, below the Chinchilla N', () => {
    for (const [l, d] of ALL) {
      if (d === 0) continue;
      const o = iaOptimal(P, l, d);
      expect(Math.abs(Math.log10(o.N) - bruteOptimal(l, d))).toBeLessThan(2e-5);
      expect(o.N).toBeLessThan(iaChinchilla(P, l).N);
      expect(o.N).toBeGreaterThan(iaMinN(P, l));
      expect(slLoss(P, o.N, o.D)).toBeCloseTo(l, 12);
      const tot = (N: number) => iaTotalFlops(N, iaTokensForLoss(P, l, N), d);
      expect(tot(o.N)).toBeLessThan(tot(o.N * 1.01));
      expect(tot(o.N)).toBeLessThan(tot(o.N / 1.01));
    }
    expect(IA_BISECT).toBe(100);
    expect(() => iaOptimal(P, 2.7, -1)).toThrow();
  });

  it('more inference means a smaller N trained on more tokens per parameter, and a larger saving', () => {
    for (const l of IA_LOSSES) {
      const st = IA_DINF.map((d) => iaStats(l, d));
      for (let i = 1; i < st.length; i++) {
        expect(st[i].opt.N).toBeLessThan(st[i - 1].opt.N);
        expect(st[i].opt.tpp).toBeGreaterThan(st[i - 1].opt.tpp);
        expect(st[i].saving).toBeGreaterThan(st[i - 1].saving);
      }
      expect(st[0].saving).toBe(0);
    }
  });

  it("reproduces the worked examples of Sardana et al. with Chinchilla's coefficients", () => {
    // 2401.00448 v3 §2 用 E = 1.69、A = 406.4、B = 410.7、α = 0.336、β = 0.283
    const q = { E: 1.69, A: 406.4, B: 410.7, alpha: 0.336, beta: 0.283 };
    const run = (Nq: number, dinf: number) => {
      // 「Chinchilla 质量」：Nq 个参数在只算训练最省的配比下的 loss
      const D = ((q.beta * q.B) / ((q.alpha * q.A) / Nq ** q.alpha)) ** (1 / q.beta);
      const l = q.E + q.A / Nq ** q.alpha + q.B / D ** q.beta;
      const o = iaOptimal(q, l, dinf);
      const save = 1 - iaTotalFlops(o.N, o.D, dinf) / iaTotalFlops(Nq, D, dinf);
      return { l, N: o.N, ratio: o.D / D, save, cut: iaTotalFlops(Nq, D, dinf) - iaTotalFlops(o.N, o.D, dinf) };
    };
    // 7B 的质量、推理 10¹¹ token：训 6B，数据是 1.18 倍
    const a = run(7e9, 1e11);
    expect(a.N / 1e9).toBeCloseTo(6.0, 1);
    expect(a.ratio).toBeCloseTo(1.18, 2);
    // 30B 的质量、推理 10¹³ token：训 13.6B，数据 2.84 倍，总算力省 28%；loss 是表 2 的 1.96
    const b = run(30e9, 1e13);
    expect(b.N / 1e9).toBeCloseTo(13.6, 1);
    expect(b.ratio).toBeCloseTo(2.84, 2);
    expect(b.save).toBeCloseTo(0.28, 2);
    expect(b.l).toBeCloseTo(1.96, 2);
    // 页面上写的位数
    expect([b.l.toFixed(3), (b.N / 1e9).toFixed(1), b.ratio.toFixed(2), (b.save * 100).toFixed(1)]).toEqual(['1.958', '13.6', '2.84', '28.0']);
    // 13B、推理 2T token（v3 图 1）：训 7B，省 1.7×10²² FLOPs（17%）
    const c = run(13e9, 2e12);
    expect(c.N / 1e9).toBeCloseTo(7.0, 1);
    expect(c.save).toBeCloseTo(0.17, 2);
    expect(c.cut / 1e22).toBeCloseTo(1.7, 1);
    expect([(c.N / 1e9).toFixed(2), (c.save * 100).toFixed(1), (c.cut / 1e22).toFixed(2)]).toEqual(['6.97', '17.4', '1.69']);
  });

  it('formats numbers with three significant figures and superscript powers', () => {
    expect(iaSci(3283521517)).toBe('3.28×10⁹');
    expect(iaSci(9.996e9)).toBe('1.00×10¹⁰');
    expect(iaSci(1e9 * (1 + 2e-16))).toBe('1.00×10⁹');
    expect(iaPow10(24)).toBe('10²⁴');
    expect(iaPct(0.546)).toBe('54.6%');
    expect(iaPct(0)).toBe('0.0%');
    expect(() => iaSci(0)).toThrow();
  });
});

describe('InferenceCostPlot', () => {
  it('pins the readouts of several settings', () => {
    expect(readouts(render(2.7, 1e12))).toEqual(['3.28×10⁹', '10.0', '9.89×10⁸', '220', '7.21×10²¹', '3.27×10²¹', '54.6%']);
    expect(readouts(render(2.7, 0))).toEqual(['3.28×10⁹', '10.0', '3.28×10⁹', '10.0', '6.47×10²⁰', '6.47×10²⁰', '0.0%']);
    expect(readouts(render(2.5, 1e13))).toEqual(['1.01×10¹⁰', '10.0', '2.36×10⁹', '589', '2.08×10²³', '6.70×10²²', '67.7%']);
    expect(readouts(render(3.0, 1e10))).toEqual(['1.00×10⁹', '10.0', '7.20×10⁸', '20.0', '8.00×10¹⁹', '7.66×10¹⁹', '4.3%']);
    expect(readouts(render(2.9, 1e11))).toEqual(['1.42×10⁹', '10.0', '6.22×10⁸', '68.5', '4.05×10²⁰', '2.84×10²⁰', '30.0%']);
    expect(readouts(render(2.6, 1e13))).toEqual(['5.49×10⁹', '10.0', '1.15×10⁹', '977', '1.12×10²³', '3.09×10²²', '72.3%']);
    expect(readouts(render(3.0, 1e13))).toEqual(['1.00×10⁹', '10.0', '1.65×10⁸', '4003', '2.01×10²²', '3.96×10²¹', '80.2%']);
  });

  it('draws the three curves inside the plot, with the inference line only when there is inference', () => {
    for (const [l, d] of ALL) {
      const html = render(l, d);
      const curves = [...html.matchAll(/<g class="icx__curve icx__(\w+)" data-hl="(\w+)"><path class="icx__line" d="([^"]+)"><\/path><path class="icx__hit" d="([^"]+)"><\/path><\/g>/g)];
      expect(curves.map((m) => `${m[1]} ${m[2]}`)).toEqual(d > 0 ? ['train train', 'infer total', 'total total'] : ['train train', 'total total']);
      for (const m of curves) {
        expect(m[4]).toBe(m[3]);
        const pts = pathPts(m[3]);
        expect(pts.length).toBeGreaterThan(20);
        for (const [x, y] of pts) {
          expect(x).toBeGreaterThanOrEqual(ICX.X0);
          expect(x).toBeLessThanOrEqual(ICX.X1);
          expect(y).toBeGreaterThanOrEqual(ICX.TOP);
          expect(y).toBeLessThanOrEqual(ICX.TOP + ICX.PH);
        }
        // 横坐标从左到右
        for (let i = 1; i < pts.length; i++) expect(pts[i][0]).toBeGreaterThan(pts[i - 1][0]);
        // 陡的地方补了点：相邻两点的高差不超过 0.15 个数量级（纵轴 5.5 个数量级 150px），除非两点横向不到 0.002 个数量级（横轴 4 个数量级 280px）
        for (let i = 1; i < pts.length; i++) {
          const dy = Math.abs(pts[i][1] - pts[i - 1][1]);
          const dx = pts[i][0] - pts[i - 1][0];
          expect(dy <= (0.15 * 150) / 5.5 + 0.02 || dx < (0.002 * 280) / 4 + 0.02, `${m[1]} ${l} ${d} at ${pts[i]}`).toBe(true);
        }
        // 进出图的点落在边框上，就是曲线和边框的交点（靠近 N 的下限时曲线很陡，容差放到 0.05 个数量级）
        const f = icxCurveFn(m[1] as 'train' | 'infer' | 'total', l, d);
        for (const [x, y] of [pts[0], pts[pts.length - 1]]) {
          if (y === ICX.TOP) expect(f(backX(x))).toBeCloseTo(ICX_RANGE.F[1], 1);
          if (y === ICX.TOP + ICX.PH) expect(f(backX(x))).toBeCloseTo(ICX_RANGE.F[0], 1);
        }
      }
      // 训练那条曲线在 N 的下限附近从上边框进图
      const train = pathPts(curves[0][3]);
      expect(train[0][1]).toBe(ICX.TOP);
      expect(backX(train[0][0])).toBeGreaterThan(Math.log10(iaMinN(P, l)));
      expect(backX(train[0][0]) - Math.log10(iaMinN(P, l))).toBeLessThan(0.1);
    }
  });

  it('each curve is the cost it names: training 6N·D(N), inference 2N·D_inf and their sum', () => {
    const [l, d] = [2.7, 1e12];
    const html = render(l, d);
    const get = (w: string) => pathPts(new RegExp(`<g class="icx__curve icx__${w}" data-hl="\\w+"><path class="icx__line" d="([^"]+)"`).exec(html)![1]);
    for (const [x, y] of get('train').slice(1, -1)) {
      const N = 10 ** backX(x);
      expect(backY(y)).toBeCloseTo(Math.log10(6 * N * iaTokensForLoss(P, l, N)), 1);
    }
    for (const [x, y] of get('infer').slice(1, -1)) expect(backY(y)).toBeCloseTo(Math.log10(2 * 10 ** backX(x) * d), 1);
    for (const [x, y] of get('total').slice(1, -1)) {
      const N = 10 ** backX(x);
      expect(backY(y)).toBeCloseTo(Math.log10(iaTotalFlops(N, iaTokensForLoss(P, l, N), d)), 1);
    }
    // 推理是斜率为 1 的直线：横轴 4 个数量级 280px，纵轴 5.5 个数量级 150px
    const inf = get('infer');
    const [a, b] = [inf[1], inf[inf.length - 2]];
    expect(((a[1] - b[1]) / 150) * 5.5 / (((b[0] - a[0]) / 280) * 4)).toBeCloseTo(1, 1);
    expect(icxCurveFn('train', 2.5, 0)(9)).toBe(Infinity);
    expect(icxPath(() => 30)).toBe('');
    expect(() => icxPath((x) => (x < 9 || x > 10 ? 22 : 30))).toThrow('comes back');
    // 两个取样点都在图里、补点时中间那一点出了图：也抛错
    expect(() => icxPath((x) => (x < 9.02 ? 20 : x > 9.03 ? 21 : 30))).toThrow('leaves the plot');
  });

  it('puts the two dots on the total curve at the two values of N, and they meet without inference', () => {
    for (const [l, d] of ALL) {
      const html = render(l, d);
      const st = iaStats(l, d);
      const dots = [...html.matchAll(/<circle class="icx__(chin|opt)" cx="([\d.]+)" cy="([\d.]+)" r="3.5" data-hl="(\w+)"><\/circle>/g)].map((m) => [m[1], Number(m[2]), Number(m[3]), m[4]]);
      expect(dots).toEqual([
        ['chin', icxX(Math.log10(st.chin.N)), icxY(Math.log10(st.chin.total)), 'chin'],
        ['opt', icxX(Math.log10(st.opt.N)), icxY(Math.log10(st.opt.total)), 'opt'],
      ]);
      if (d === 0) expect(dots[0].slice(1, 3)).toEqual(dots[1].slice(1, 3));
      else {
        // 算上推理的点在左边、更低
        expect(dots[1][1]).toBeLessThan(dots[0][1] as number);
        expect(dots[1][2]).toBeGreaterThan(dots[0][2] as number);
      }
      expect(st.chin.total).toBe(iaTotalFlops(st.chin.N, st.chin.D, d));
      expect(st.opt.total).toBe(iaTotalFlops(st.opt.N, st.opt.D, d));
    }
  });

  it('the legends, the ticks and the label say what is drawn', () => {
    const html = render(2.7, 1e12);
    expect([...html.matchAll(/<text class="icx__name"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['训练', '推理', '合计（训练加推理）', '只算训练最省（Chinchilla）', '算上推理最省']);
    expect([...html.matchAll(/<g class="icx__key ?([\w_]*)" data-hl="(\w+)">/g)].map((m) => `${m[1]} ${m[2]}`)).toEqual(['icx__train train', 'icx__infer total', 'icx__total total', ' chin', ' opt']);
    expect(html).toMatch(/<g class="icx__key" data-hl="chin"><circle class="icx__chin"[^>]*><\/circle><text class="icx__name"[^>]*>只算训练最省/);
    expect(html).toMatch(/<g class="icx__key" data-hl="opt"><circle class="icx__opt"[^>]*><\/circle><text class="icx__name"[^>]*>算上推理最省/);
    expect([...html.matchAll(/<text class="icx__tick"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['10¹⁹', '10²⁰', '10²¹', '10²²', '10²³', '10²⁴', 'FLOPs', '10⁸', '10⁹', '10¹⁰', '10¹¹', '参数量 N']);
    expect(html).toContain('aria-label="ℓ = 2.7、D_inf = 10¹²：只算训练最省 N = 3.28×10⁹，算上推理最省 N = 9.89×10⁸，总算力省下 54.6%"');
    expect(render(3, 0)).toContain('aria-label="ℓ = 3.0、D_inf = 0：只算训练最省 N = 1.00×10⁹，算上推理最省 N = 1.00×10⁹，总算力省下 0.0%"');
    expect(html).toContain('data-l="2.7" data-dinf="1000000000000"');
  });

  it('the readouts light with their marks: train, total, chin and opt', () => {
    const html = render(2.7, 1e12);
    expect(count(html, /data-hl="train"/g)).toBe(1 + 1);
    expect(count(html, /data-hl="total"/g)).toBe(2 + 2 + 1);
    expect(count(html, /data-hl="chin"/g)).toBe(1 + 1 + 1);
    expect(count(html, /data-hl="opt"/g)).toBe(1 + 1 + 1);
    expect(count(html, /data-hl="/g)).toBe(13);
    expect(count(render(2.7, 0), /data-hl="total"/g)).toBe(4);
    expect([...html.matchAll(/<p class="icx__row" data-hl="(\w+)">/g)].map((m) => m[1])).toEqual(['chin', 'opt', 'total']);
    expect(html).toContain('只算训练最省（Chinchilla 的配比）：N = <b data-v="chin-n">3.28×10⁹</b>，每参数 <b data-v="chin-tpp">10.0</b> 个 token');
    expect(html).toContain('算上推理最省：N = <b data-v="opt-n">9.89×10⁸</b>，每参数 <b data-v="opt-tpp">220</b> 个 token');
    expect(html).toContain('总算力（训练加推理）：<b data-v="chin-total">7.21×10²¹</b> 对 <b data-v="opt-total">3.27×10²¹</b> FLOPs，省下 <b data-v="saving">54.6%</b>');
  });

  it('the dots stay inside the plot for every setting, and the legends do not run into each other', () => {
    for (const [l, d] of ALL) {
      const st = iaStats(l, d);
      for (const pt of [st.chin, st.opt]) {
        expect(Math.log10(pt.N)).toBeGreaterThan(ICX_RANGE.N[0] + 0.3);
        expect(Math.log10(pt.N)).toBeLessThan(ICX_RANGE.N[1] - 0.3);
        expect(Math.log10(pt.total)).toBeGreaterThan(ICX_RANGE.F[0] + 0.3);
        // 左上角写着 FLOPs，圆点都在它下面
        expect(Math.log10(pt.total)).toBeLessThan(ICX_RANGE.F[1] - 0.5);
      }
    }
    expect(4 + 18 + textW('训练')).toBeLessThan(58);
    expect(58 + 18 + textW('推理')).toBeLessThan(112);
    expect(112 + 18 + textW('合计（训练加推理）')).toBeLessThanOrEqual(ICX.W);
    expect(18 + textW('只算训练最省（Chinchilla）')).toBeLessThan(170 - 3.5);
    expect(179 + textW('算上推理最省')).toBeLessThanOrEqual(ICX.W);
    expect(29 + 4).toBeLessThan(ICX.TOP);
    expect(ICX.TOP + ICX.PH + 25).toBeLessThanOrEqual(ICX.H - 4);
    expect(() => icxX(7.4)).toThrow();
    expect(() => icxY(24.6)).toThrow();
  });

  it('the explorable starts at ℓ = 2.7 and D_inf = 10¹²', () => {
    const html = renderToStaticMarkup(<InferenceCostExplorer />);
    expect(html).not.toContain('<!--');
    expect(html).toContain('data-l="2.7" data-dinf="1000000000000"');
    expect([...IA_LOSSES]).toEqual([2.5, 2.6, 2.7, 2.8, 2.9, 3.0]);
    expect([...IA_DINF]).toEqual([0, 1e10, 1e11, 1e12, 1e13]);
    expect([...IA_DINF_LABEL]).toEqual(['0', '10¹⁰', '10¹¹', '10¹²', '10¹³']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['2.7', '10¹²']);
    expect([...html.matchAll(/<span>([^<]*)<\/span><input type="range" min="(\d)" max="(\d)"/g)].map((m) => m.slice(1).join(' '))).toEqual(['ℓ（目标 loss） 0 5', 'D_inf（部署期间推理的 token 总数） 0 4']);
    expect(html).toContain('训练每个 token 算 6N FLOPs，推理每个 token 算 2N');
    expect(html).toContain('目标 loss 和推理需求：拖动 ℓ 和 D_inf');
  });
});
