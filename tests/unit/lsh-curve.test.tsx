import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import LshCurveExplorer, { LshCurvePlot } from '../../src/components/viz/LshCurveExplorer';
import {
  LSH_B_INIT,
  LSH_B_MAX,
  LSH_FN_S,
  LSH_FP_S,
  LSH_R_INIT,
  LSH_R_MAX,
  LSH_TS,
  LSHX,
  lshFmtP,
  lshMiss,
  lshProb,
  lshReadouts,
  lshSteepest,
  lshThreshold,
  lshxCurve,
  lshxX,
  lshxY,
} from '../../src/lib/lsh-curve';

const render = (b: number, r: number, t = 0.75) => renderToStaticMarkup(<LshCurvePlot b={b} r={r} t={t} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['k', 'thr', 'steep', 'cut', 'fp', 'fn'].map((k) => v(html, k));
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);
const BS = Array.from({ length: LSH_B_MAX }, (_, i) => i + 1);
const RS = Array.from({ length: LSH_R_MAX }, (_, i) => i + 1);
const ALL = BS.flatMap((b) => RS.map((r) => [b, r] as const));

describe('the banding probability', () => {
  it('one band of r equal values has probability s^r; the pair is a candidate unless all b bands differ', () => {
    expect(lshProb(0.5, 1, 3)).toBeCloseTo(0.125, 15);
    expect(lshProb(0.5, 3, 1)).toBeCloseTo(1 - 0.125, 15);
    expect(lshMiss(0.5, 2, 2)).toBeCloseTo(0.75 ** 2, 15);
    expect(lshProb(0.8, 14, 8)).toBeCloseTo(1 - (1 - 0.8 ** 8) ** 14, 15);
    for (const [b, r] of ALL) {
      expect(lshProb(0, b, r)).toBe(0);
      expect(lshProb(1, b, r)).toBe(1);
      expect(lshProb(0.6, b, r) + lshMiss(0.6, b, r)).toBeCloseTo(1, 14);
    }
    // 更多的段让候选更容易，每段更多的值让候选更难（0 < s < 1）
    expect(lshProb(0.7, 15, 8)).toBeGreaterThan(lshProb(0.7, 14, 8));
    expect(lshProb(0.7, 14, 9)).toBeLessThan(lshProb(0.7, 14, 8));
    // b、r 是正整数，s 在 [0, 1] 里，每个守卫各查一次
    expect(() => lshProb(0.5, 0, 8)).toThrow('b = 0');
    expect(() => lshProb(0.5, 1.5, 8)).toThrow('b = 1.5');
    expect(() => lshProb(0.5, 14, 0)).toThrow('r = 0');
    expect(() => lshProb(0.5, 14, 2.5)).toThrow('r = 2.5');
    expect(() => lshProb(-0.01, 14, 8)).toThrow('s = -0.01');
    expect(() => lshProb(1.01, 14, 8)).toThrow('s = 1.01');
    expect(() => lshThreshold(0, 8)).toThrow('b = 0');
    expect(() => lshSteepest(14, 0)).toThrow('r = 0');
  });

  it('the curve rises with s for every b and r on the sliders', () => {
    for (const [b, r] of ALL) {
      let prev = 2;
      for (let i = 0; i <= 100; i++) {
        const miss = lshMiss(i / 100, b, r);
        // s 小、r 大时 s^r 太小，1 − s^r 在浮点数里就是 1；s ≥ 0.2 时 s^r ≥ 10⁻⁷，没成为候选的概率严格下降
        if (i >= 20) expect(miss, `${b} ${r} ${i}`).toBeLessThan(prev);
        else expect(miss).toBeLessThanOrEqual(prev);
        prev = miss;
      }
    }
  });

  it('the approximate threshold is (1/b)^(1/r), with b and r in their places', () => {
    expect(lshThreshold(14, 8)).toBeCloseTo(14 ** (-1 / 8), 15);
    expect(lshThreshold(14, 8).toFixed(4)).toBe('0.7190');
    expect(lshThreshold(8, 14).toFixed(4)).toBe('0.8620');
    expect(lshThreshold(1, 7)).toBe(1);
    expect(lshThreshold(20, 1)).toBeCloseTo(0.05, 15);
    // 近似阈值只是粗估：b = 16、r = 4 时阈值正好是 0.5，f(0.5) 却是 0.644（页面「推导」一题的数）
    expect(lshThreshold(16, 4)).toBe(0.5);
    expect(lshProb(0.5, 16, 4).toFixed(3)).toBe('0.644');
    // FineWeb 附录 E.1 的 56%、77%、92%、98.8%（b = 14、r = 8）
    expect([0.7, 0.75, 0.8].map((s) => (100 * lshProb(s, 14, 8)).toFixed(0))).toEqual(['56', '77', '92']);
    expect((100 * lshProb(0.85, 14, 8)).toFixed(1)).toBe('98.8');
  });

  it('the steepest point solves s^r = (r − 1)/(rb − 1) and matches the largest slope on a fine grid; b = 1 or r = 1 has none', () => {
    const gaps: [number, number, number][] = [];
    for (const [b, r] of ALL) {
      const s = lshSteepest(b, r);
      if (b === 1 || r === 1) {
        expect(s, `${b} ${r}`).toBeNull();
        continue;
      }
      expect(s! ** r).toBeCloseTo((r - 1) / (r * b - 1), 14);
      let best = { s: 0, d: -1 };
      for (let i = 1; i < 20000; i++) {
        const x = i / 20000;
        const d = lshProb(x + 1e-7, b, r) - lshProb(x - 1e-7, b, r);
        if (d > best.d) best = { s: x, d };
      }
      expect(Math.abs(best.s - s!), `${b} ${r}`).toBeLessThan(1e-4);
      gaps.push([lshThreshold(b, r) - s!, b, r]);
    }
    // 近似阈值总在最陡的点右边一点：页面写的「大 0.005 到 0.130」，两头各钉一个点
    gaps.sort((x, y) => x[0] - y[0]);
    expect(gaps[0][0]).toBeGreaterThan(0);
    expect([gaps[0][0].toFixed(3), gaps[0][1], gaps[0][2]]).toEqual(['0.005', 2, 10]);
    expect([gaps.at(-1)![0].toFixed(3), gaps.at(-1)![1], gaps.at(-1)![2]]).toEqual(['0.130', 3, 2]);
    expect(lshSteepest(14, 8)!.toFixed(4)).toBe('0.7079');
    expect(lshSteepest(2, 2)!.toFixed(4)).toBe('0.5774');
  });
});

describe('the readouts', () => {
  it('three significant digits, small ones as a power of ten, zero as 0', () => {
    expect(lshFmtP(0)).toBe('0');
    expect(lshFmtP(0.0533)).toBe('0.0533');
    expect(lshFmtP(0.001)).toBe('0.00100');
    expect(lshFmtP(0.000999)).toBe('9.99×10⁻⁴');
    expect(lshFmtP(3.78e-4)).toBe('3.78×10⁻⁴');
    expect(lshFmtP(1e-20)).toBe('1.00×10⁻²⁰');
    expect(lshFmtP(1)).toBe('1.00');
    expect(() => lshFmtP(-0.001)).toThrow('probability -0.001');
    expect(() => lshFmtP(1.001)).toThrow('probability 1.001');
  });

  it('the readouts at the start, at the corners and in between', () => {
    expect(readouts(render(14, 8))).toEqual(['112', '0.719', '0.708', '0.772', '0.0533', '3.78×10⁻⁴']);
    expect(readouts(render(1, 1))).toEqual(['1', '1.000', '没有', '0.750', '0.500', '0.100']);
    expect(readouts(render(20, 1))).toEqual(['20', '0.050', '没有', '1.00', '1.00', '1.00×10⁻²⁰']);
    expect(readouts(render(1, 10))).toEqual(['10', '1.000', '没有', '0.0563', '9.77×10⁻⁴', '0.651']);
    expect(readouts(render(20, 10))).toEqual(['200', '0.741', '0.734', '0.686', '0.0194', '1.89×10⁻⁴']);
    expect(readouts(render(20, 5))).toEqual(['100', '0.549', '0.526', '0.996', '0.470', '1.76×10⁻⁸']);
    expect(readouts(render(2, 2, 0.55))).toEqual(['4', '0.707', '0.577', '0.513', '0.438', '0.0361']);
    expect(readouts(render(14, 8, 0.55))[3]).toBe('0.111');
    expect(readouts(render(14, 8, 0.85))[3]).toBe('0.988');
    // 正好一半时 toFixed / toPrecision 进位（data_curation.py 照这个）
    expect(lshReadouts(16, 1, 0.75).thr).toBe('0.063');
    expect(lshReadouts(1, 5, 0.75).fp).toBe('0.0313');
    expect(lshReadouts(1, 2, 0.75).cut).toBe('0.563');
  });

  it('the false negative is (1 − s^r)^b itself, not 1 minus the candidate probability', () => {
    // b = 20、r = 1：s = 0.9 时没成为候选的概率是 0.1²⁰，1 减去 1 − 10⁻²⁰ 会得到 0
    expect(lshReadouts(20, 1, 0.75).fn).toBe('1.00×10⁻²⁰');
    expect(lshFmtP(1 - lshProb(0.9, 20, 1))).toBe('0');
    expect(lshReadouts(14, 8, 0.75)).toEqual({ k: '112', thr: '0.719', steep: '0.708', cut: '0.772', fp: '0.0533', fn: '3.78×10⁻⁴' });
    expect([LSH_FP_S, LSH_FN_S]).toEqual([0.5, 0.9]);
    // 两个相似度对滑块上所有的阈值都成立：0.5 比每个 t 低，0.9 比每个 t 高
    expect(Math.min(...LSH_TS)).toBeGreaterThan(LSH_FP_S);
    expect(Math.max(...LSH_TS)).toBeLessThan(LSH_FN_S);
  });
});

describe('the plot', () => {
  it('the curve is drawn every 0.005 in s with a hit path on top of it, and nothing renders a comment node', () => {
    for (const [b, r] of ALL) expect(render(b, r)).not.toContain('<!--');
    for (const t of LSH_TS) expect(render(14, 8, t)).not.toContain('<!--');
    const html = render(14, 8);
    const m = /<g class="lshx__curve" data-hl="prob"><path class="lshx__curve-line" d="([^"]+)"><\/path><path class="lshx__hit" d="([^"]+)"><\/path><\/g>/.exec(html)!;
    expect(m[1]).toBe(m[2]);
    expect(m[1]).toBe(lshxCurve(14, 8));
    const pts = m[1].split(' ');
    expect(pts.length).toBe(201);
    expect(pts[0]).toBe(`M${lshxX(0)},${lshxY(0)}`);
    expect(pts[100]).toBe(`L${lshxX(0.5)},${lshxY(lshProb(0.5, 14, 8))}`);
    expect(pts[200]).toBe(`L${lshxX(1)},${lshxY(1)}`);
  });

  it('the dashed line sits at (1/b)^(1/r), the grey line at t, the hollow dot at the steepest point and the two dots at s = 0.5 and 0.9', () => {
    const html = render(14, 8, 0.6);
    const x = (s: number) => lshxX(s);
    const base = LSHX.TOP + LSHX.PH;
    expect(html).toContain(`<g class="lshx__thrline" data-hl="thr"><line class="lshx__thr" x1="${x(lshThreshold(14, 8))}" y1="${LSHX.TOP}" x2="${x(lshThreshold(14, 8))}" y2="${base}"></line><rect class="lshx__hitbox" x="${x(lshThreshold(14, 8)) - 4}"`);
    expect(html).toContain(`<g class="lshx__cutline" data-hl="cut"><line class="lshx__cut" x1="${x(0.6)}" y1="${LSHX.TOP}" x2="${x(0.6)}" y2="${base}"></line><rect class="lshx__hitbox" x="${x(0.6) - 4}"`);
    const s = lshSteepest(14, 8)!;
    expect(html).toContain(`<circle class="lshx__steep" cx="${x(s)}" cy="${lshxY(lshProb(s, 14, 8))}" r="3.5" data-hl="steep"></circle>`);
    const probes = [...html.matchAll(/<circle class="lshx__probe" cx="([\d.]+)" cy="([\d.]+)" r="3" data-hl="(\w+)"><\/circle>/g)].map((q) => [Number(q[1]), Number(q[2]), q[3]]);
    expect(probes).toEqual([
      [x(0.5), lshxY(lshProb(0.5, 14, 8)), 'fp'],
      [x(0.9), lshxY(lshProb(0.9, 14, 8)), 'fn'],
    ]);
    // 假阳性的点在下面，假阴性的点在上面
    expect(probes[0][1]).toBeGreaterThan(probes[1][1] as number);
    // 竖线、曲线、空心圆、两个圆点依次画，圆点在曲线透明的粗线上面
    const order = ['lshx__cutline', 'lshx__thrline', 'lshx__curve"', 'r="3.5" data-hl="steep"', 'data-hl="fp"', 'data-hl="fn"'].map((k) => html.indexOf(k));
    expect(order.every((p) => p > 0)).toBe(true);
    expect([...order].sort((a, b) => a - b)).toEqual(order);
    // b = 1 时没有拐点，不画空心圆（图例里的还在），读数说没有
    const h1 = render(1, 8);
    expect(count(h1, /<circle class="lshx__steep"/g)).toBe(1);
    expect(h1).toContain('曲线最陡的点：<b data-v="steep">没有</b>（b = 1 或 r = 1 时曲线不是 S 形）');
    expect(render(14, 8)).toContain('曲线最陡的点：<b data-v="steep">0.708</b></p>');
  });

  it('the legends, the ticks and the label say what is drawn', () => {
    const html = render(14, 8);
    expect([...html.matchAll(/<text class="lshx__name"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['成为候选的概率', '近似阈值', '去重阈值 t', '最陡的点', 's = 0.5 和 0.9 处']);
    expect(html).toMatch(/<g class="lshx__key" data-hl="prob"><line class="lshx__curve-line"[^>]*><\/line><text class="lshx__name"[^>]*>成为候选的概率</);
    expect(html).toMatch(/<g class="lshx__key" data-hl="thr"><line class="lshx__thr"[^>]*><\/line><text class="lshx__name"[^>]*>近似阈值</);
    expect(html).toMatch(/<g class="lshx__key" data-hl="cut"><line class="lshx__cut"[^>]*><\/line><text class="lshx__name"[^>]*>去重阈值 t</);
    expect(html).toMatch(/<g class="lshx__key" data-hl="steep"><circle class="lshx__steep"[^>]*><\/circle><text class="lshx__name"[^>]*>最陡的点</);
    expect(html).toMatch(/<g class="lshx__key lshx__key--probe"><circle class="lshx__probe"[^>]*><\/circle><text class="lshx__name"[^>]*>s = 0.5 和 0.9 处</);
    expect([...html.matchAll(/<text class="lshx__tick"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['0', '0.5', '1', '0', '0.5', '0.9', '1', '两篇文档的 Jaccard 相似度 s']);
    // 纵轴的 0 在下、1 在上；横轴的 0 在左、1 在右
    expect(lshxY(0)).toBe(LSHX.TOP + LSHX.PH);
    expect(lshxY(1)).toBe(LSHX.TOP);
    expect([lshxX(0), lshxX(1)]).toEqual([LSHX.X0, LSHX.X1]);
    expect(html).toContain('aria-label="b = 14、r = 8：签名长 112，近似阈值 0.719，s = 0.5 时成为候选的概率 0.0533，s = 0.9 时没成为候选的概率 3.78×10⁻⁴"');
    expect(render(20, 5, 0.6)).toContain('data-b="20" data-r="5" data-t="0.60"');
    expect(() => lshxX(1.01)).toThrow();
    expect(() => lshxY(-0.01)).toThrow();
  });

  it('the readouts light with their marks: prob, thr, steep, cut, fp and fn', () => {
    const html = render(14, 8);
    expect(count(html, /data-hl="prob"/g)).toBe(2);
    expect(count(html, /data-hl="thr"/g)).toBe(3);
    expect(count(html, /data-hl="steep"/g)).toBe(3);
    expect(count(html, /data-hl="cut"/g)).toBe(3);
    expect(count(html, /data-hl="fp"/g)).toBe(2);
    expect(count(html, /data-hl="fn"/g)).toBe(2);
    expect(count(html, /data-hl="/g)).toBe(15);
    expect(count(render(1, 8), /data-hl="steep"/g)).toBe(2);
    expect([...html.matchAll(/<p class="lshx__row"(?: data-hl="(\w+)")?>/g)].map((m) => m[1] ?? '-')).toEqual(['-', 'thr', 'steep', 'cut', 'fp', 'fn']);
    expect(html).toContain('签名长度 k = b·r：<b data-v="k">112</b>');
    expect(html).toContain('近似阈值 (1/b)<sup>1/r</sup>：<b data-v="thr">0.719</b>');
    expect(html).toContain('相似度正好是 t = 0.75 的一对成为候选的概率：<b data-v="cut">0.772</b>');
    expect(html).toContain('s = 0.5 的一对成为候选的概率（低于 t，假阳性）：<b data-v="fp">0.0533</b>');
    expect(html).toContain('s = 0.9 的一对没成为候选的概率（高于 t，假阴性）：<b data-v="fn">3.78×10⁻⁴</b>');
  });

  it('every mark stays inside the plot, and the legends and the axis title fit', () => {
    for (const [b, r] of ALL) {
      const thr = lshThreshold(b, r);
      expect(lshxX(thr)).toBeGreaterThanOrEqual(LSHX.X0);
      expect(lshxX(thr)).toBeLessThanOrEqual(LSHX.X1);
    }
    // 第一行三个图例、第二行两个图例不相互压住，都在画板里
    expect(22 + textW('成为候选的概率')).toBeLessThan(108);
    expect(126 + textW('近似阈值')).toBeLessThan(180);
    expect(198 + textW('去重阈值 t')).toBeLessThanOrEqual(LSHX.W - 2);
    expect(17 + textW('最陡的点')).toBeLessThan(80 - 4);
    expect(87 + textW('s = 0.5 和 0.9 处')).toBeLessThanOrEqual(LSHX.W - 2);
    expect(LSHX.X1 - textW('两篇文档的 Jaccard 相似度 s') * 0.9).toBeGreaterThan(LSHX.X0);
    expect(LSHX.TOP + LSHX.PH + 25).toBeLessThanOrEqual(LSHX.H - 4);
    expect(27 + 4).toBeLessThan(LSHX.TOP);
  });

  it('the explorable starts at FineWeb\'s b = 14, r = 8 and t = 0.75', () => {
    const html = renderToStaticMarkup(<LshCurveExplorer />);
    expect(html).not.toContain('<!--');
    expect([LSH_B_INIT, LSH_R_INIT]).toEqual([14, 8]);
    expect(html).toContain('data-b="14" data-r="8" data-t="0.75"');
    expect(LSH_TS.map((t) => t.toFixed(2))).toEqual(['0.55', '0.60', '0.65', '0.70', '0.75', '0.80', '0.85']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['14', '8', '0.75']);
    expect([...html.matchAll(/<span>([^<]*)<\/span><input type="range" min="(\d+)" max="(\d+)"/g)].map((m) => m.slice(1).join(' '))).toEqual(['b（签名切成几段） 1 20', 'r（每段几个哈希值） 1 10', 't（去重阈值） 0 6']);
    expect(html).toContain('初值 b = 14、r = 8 是 FineWeb 的设置');
    expect(html).toContain('示意：曲线按公式算，不是在真实语料上量的。');
  });
});
