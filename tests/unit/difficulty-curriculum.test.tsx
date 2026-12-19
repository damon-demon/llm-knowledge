import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import CurriculumExplorer, { CurriculumPlot } from '../../src/components/viz/CurriculumExplorer';
import {
  DC_BATCH,
  DC_COUNTS,
  DC_GS,
  DC_P,
  DC_BAND,
  DC_POOLS,
  DCX,
  dcBandKeep,
  dcBars,
  dcCurve,
  dcFactor,
  dcFill,
  dcFmt,
  dcH,
  dcStats,
  dcVar,
  dcX,
  dcY,
  dcZeroAdv,
  type DcPool,
} from '../../src/lib/difficulty-curriculum';

const render = (pool: DcPool, G: number) => renderToStaticMarkup(<CurriculumPlot pool={pool} G={G} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['zero', 'factor', 'fill', 'send', 'var', 'band', 'band-factor'].map((k) => v(html, k));
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);

describe('the zero-advantage probability', () => {
  it('is p^G + (1 − p)^G: 1 at p = 0 and p = 1, smallest at p = 1/2, the same for p and 1 − p', () => {
    expect(dcZeroAdv(0, 8)).toBe(1);
    expect(dcZeroAdv(1, 8)).toBe(1);
    expect(dcZeroAdv(0.5, 2)).toBe(0.5);
    expect(dcZeroAdv(0.5, 8)).toBe(2 / 256);
    expect(dcZeroAdv(0.1, 8)).toBeCloseTo(0.9 ** 8 + 0.1 ** 8, 15);
    expect(dcZeroAdv(0.9, 8)).toBeCloseTo(dcZeroAdv(0.1, 8), 15);
    // 只算全错或只算全对都会让 p = 0.2 和 p = 0.8 不一样
    expect(dcZeroAdv(0.2, 4)).toBeCloseTo(0.8 ** 4 + 0.2 ** 4, 15);
    expect(dcZeroAdv(0.8, 4)).toBeCloseTo(0.4112, 15);
    // G 越大越小（0 < p < 1）
    expect(DC_GS.map((G) => dcFmt(dcZeroAdv(0.3, G)))).toEqual(['0.580', '0.248', '0.058', '0.003', '0.000']);
  });

  it('G is a positive integer', () => {
    expect(() => dcZeroAdv(0.5, 0)).toThrow();
    expect(() => dcZeroAdv(0.5, 2.5)).toThrow();
    expect(() => dcVar(0.5, 0)).toThrow();
    expect(dcZeroAdv(0.3, 1)).toBe(1);
  });

  it('the expected within-group variance divides by G: p(1 − p)(G − 1)/G, 0 when G = 1', () => {
    expect(dcVar(0.5, 2)).toBe(0.125);
    expect(dcVar(0.5, 8)).toBe(0.21875);
    expect(dcVar(0.3, 1)).toBe(0);
    expect(dcVar(0, 8)).toBe(0);
  });
});

describe('the pools and the readouts', () => {
  it('three pools of 110 tasks over 11 pass-rate levels 0, 0.1, …, 1, the hard one heavy at 0 and the easy one heavy at 1', () => {
    expect(DC_P.map((p) => dcFmt(p, 1))).toEqual(['0.0', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '1.0']);
    expect(DC_POOLS).toEqual(['hard', 'uniform', 'easy']);
    for (const pool of DC_POOLS) expect(DC_COUNTS[pool].reduce((a, b) => a + b, 0), pool).toBe(110);
    expect([DC_COUNTS.hard[0], DC_COUNTS.hard[10], DC_COUNTS.easy[0], DC_COUNTS.easy[10]]).toEqual([33, 1, 1, 40]);
    expect([DC_BATCH, DC_BAND.LO, DC_BAND.HI]).toEqual([16, 0.2, 0.8]);
  });

  it('the uniform pool with G = 2 by hand: the mean of p(1 − p) is 0.15, so 7/10 of the groups have zero advantage', () => {
    const st = dcStats('uniform', 2);
    expect(st.zero).toBeCloseTo(0.7, 14);
    expect(st.factor).toBeCloseTo(10 / 3, 13);
    expect(st.fill.mean).toBeCloseTo(160 / 3, 12);
    expect(st.fill.send).toBe(54);
    expect(st.variance).toBeCloseTo(0.075, 14);
    expect(dcStats('hard', 2).zero).toBeCloseTo(4137 / 5500, 14);
    expect(dcStats('easy', 2).zero).toBeCloseTo(2193 / 2750, 14);
  });

  it('the oversampling factor is 1/(1 − z), the expected number of groups drawn per group with signal, and every group being flat is refused', () => {
    expect(dcFactor(0)).toBe(1);
    expect(dcFactor(0.5)).toBe(2);
    expect(dcFactor(0.75)).toBe(4);
    expect(() => dcFactor(1)).toThrow();
    expect(() => dcFactor(-0.1)).toThrow();
  });

  it('the groups sent in one round round the mean up to whole groups, and a mean that is a whole number is not pushed up by rounding error', () => {
    expect(dcFill(16, 0.5)).toEqual({ mean: 32, send: 32 });
    expect(dcFill(16, 0.7).send).toBe(54);
    // 1 − 0.9 在浮点数里比 0.1 小一点，16/(1 − 0.9) 算出来比 160 大一点
    expect(dcFill(16, 0.9).mean).toBeGreaterThan(160);
    expect(dcFill(16, 0.9).send).toBe(160);
    expect(dcFill(16, 0.305).send).toBe(24);
    expect(dcFill(10, 0.5)).toEqual({ mean: 20, send: 20 });
  });

  it('balanced filtering keeps a group when c/G is in [0.2, 0.8], both ends included', () => {
    // G = 10：答对 2 个和 8 个正好在两端，留下；0、1、9、10 个扔掉。G = 5：答对 1 到 4 个（0.2 到 0.8）都留下
    expect(dcBandKeep(0.5, 10)).toBeCloseTo(1 - (2 * (1 + 10)) / 1024, 14);
    expect(dcBandKeep(0.5, 5)).toBeCloseTo(1 - 2 / 32, 14);
    // G = 8：c = 2 到 6 留下（0.25 到 0.75），c = 1 和 7（0.125、0.875）扔掉
    expect(dcBandKeep(0.5, 8)).toBeCloseTo(1 - (2 * (1 + 8)) / 256, 14);
    // G = 2、4 时 c/G 只能是 0、0.25 或 0.5 这样的值，窗口留下的正好是有对有错的组
    for (const G of [2, 4]) for (const p of DC_P) expect(dcBandKeep(p, G)).toBeCloseTo(1 - dcZeroAdv(p, G), 14);
    expect(dcBandKeep(0, 8)).toBe(0);
    expect(dcBandKeep(1, 8)).toBe(0);
    // 两端都算，窗口取 [0, 1] 时什么都不扔；lo、hi 取在 0 和 1 里面一点，只扔全对和全错的组
    expect(dcBandKeep(0.5, 4, 0, 1)).toBeCloseTo(1, 14);
    expect(dcBandKeep(0.3, 4, 0.01, 0.99)).toBeCloseTo(1 - dcZeroAdv(0.3, 4), 14);
    expect(DC_POOLS.map((p) => dcFmt(dcStats(p, 8).band))).toEqual(['0.414', '0.505', '0.323']);
    // 窗口留下的比例不随 G 单调变化：c/G 能取的值随 G 变
    expect(DC_GS.map((G) => dcFmt(dcStats('uniform', G).band))).toEqual(['0.300', '0.539', '0.505', '0.481', '0.523']);
    expect(dcStats('uniform', 2).band).toBeCloseTo(0.3, 14);
    expect(dcStats('uniform', 8).bandFactor).toBeCloseTo(1 / dcStats('uniform', 8).band, 12);
  });

  it('the readouts at the start, at both ends of G and for each pool', () => {
    expect(readouts(render('uniform', 8))).toEqual(['0.305', '1.44', '23.02 组', '24 组', '0.131', '0.505', '1.98']);
    expect(readouts(render('hard', 2))).toEqual(['0.752', '4.04', '64.56 组', '65 组', '0.062', '0.248', '4.04']);
    expect(readouts(render('hard', 32))).toEqual(['0.315', '1.46', '23.36 组', '24 组', '0.120', '0.424', '2.36']);
    expect(readouts(render('easy', 8))).toEqual(['0.505', '2.02', '32.31 组', '33 组', '0.089', '0.323', '3.10']);
    expect(readouts(render('easy', 32))).toEqual(['0.381', '1.61', '25.83 组', '26 组', '0.098', '0.312', '3.20']);
    // G 再大，零优势的比例也只降到 p = 0 和 p = 1 两档的题占的比例
    expect(dcStats('hard', 32).zero).toBeGreaterThan(34 / 110);
    expect(dcStats('easy', 32).zero).toBeGreaterThan(41 / 110);
  });
});

describe('the plot', () => {
  it('each bar sits at its pass rate, its height is the task count, the flat part is on top and lights with zero', () => {
    for (const pool of DC_POOLS) for (const G of DC_GS) expect(render(pool, G)).not.toContain('<!--');
    const html = render('hard', 8);
    const bars = [...html.matchAll(/<g class="dcx__bar" data-k="(\d+)" data-n="(\d+)" data-zero="([\d.]+)"><rect class="dcx__mix" x="([\d.]+)" y="([\d.]+)" width="18" height="([\d.]+)"><\/rect><rect class="dcx__zero" x="([\d.]+)" y="([\d.]+)" width="18" height="([\d.]+)" data-hl="zero"><\/rect><\/g>/g)].map((m) => m.slice(1).map(Number));
    expect(bars.length).toBe(11);
    const base = DCX.HT + DCX.HH;
    bars.forEach(([k, n, zero, mx, my, mh, zx, zy, zh], i) => {
      expect(k).toBe(i);
      expect(n).toBe(DC_COUNTS.hard[i]);
      expect(zero).toBeCloseTo(DC_COUNTS.hard[i] * dcZeroAdv(DC_P[i], 8), 2);
      expect(mx).toBe(zx);
      expect(mx).toBeCloseTo(dcX(DC_P[i]) - 9, 2);
      expect(mh + zh).toBeCloseTo(dcH(n), 1);
      expect(my + mh).toBeCloseTo(base, 1);
      expect(zy + zh).toBeCloseTo(my, 1);
    });
    expect(bars.map((b) => b[2].toFixed(2))).toEqual(['33.00', '7.32', '2.18', '0.63', '0.16', '0.06', '0.12', '0.29', '0.67', '0.86', '1.00']);
    // p = 0 的 33 道题整根都是零优势
    expect(bars[0][5]).toBe(0);
    expect(bars[0][8]).toBeCloseTo(dcH(33), 2);
  });

  it('the P₀ curve follows G and the p(1 − p) curve does not; the legend names them', () => {
    const at = (path: string, i: number) => path.split(' ')[i];
    const z8 = /<g class="dcx__curve dcx__curve--zero" data-hl="zero"><path class="dcx__line" d="([^"]+)"/.exec(render('uniform', 8))![1];
    const z2 = /<g class="dcx__curve dcx__curve--zero" data-hl="zero"><path class="dcx__line" d="([^"]+)"/.exec(render('uniform', 2))![1];
    const s8 = /<g class="dcx__curve dcx__curve--signal" data-hl="signal"><path class="dcx__line" d="([^"]+)"/.exec(render('uniform', 8))![1];
    const s2 = /<g class="dcx__curve dcx__curve--signal" data-hl="signal"><path class="dcx__line" d="([^"]+)"/.exec(render('uniform', 2))![1];
    expect(at(z8, 0)).toBe(`M${DCX.X0},${DCX.TOP}`);
    expect(at(z8, 25)).toBe(`L${dcX(0.5)},${dcY(2 / 256)}`);
    expect(at(z2, 25)).toBe(`L${dcX(0.5)},${dcY(0.5)}`);
    expect(at(z8, 50)).toBe(`L${DCX.X1},${DCX.TOP}`);
    expect(at(s8, 25)).toBe(`L${dcX(0.5)},${dcY(0.25)}`);
    expect(s8).toBe(s2);
    expect(z8).toBe(dcCurve((p) => dcZeroAdv(p, 8)));
    const html = render('uniform', 8);
    expect([...html.matchAll(/<text class="dcx__name"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['P₀：一组 8 个全对或全错的概率', 'p(1 − p)', '组里有对有错', '全对或全错（期望的题数）']);
    expect(render('uniform', 32)).toContain('P₀：一组 32 个全对或全错的概率');
    // 图例、色块和点击用的路径各是谁的：交换两组的 class、色块或 d 都要失败
    expect(html).toMatch(/<g class="dcx__key dcx__key--zero" data-hl="zero"><line class="dcx__line"[^>]*><\/line><text class="dcx__name"[^>]*>P₀：/);
    expect(html).toMatch(/<g class="dcx__key dcx__key--signal" data-hl="signal"><line class="dcx__line"[^>]*><\/line><text class="dcx__name"[^>]*>p\(1 − p\)</);
    expect(html).toMatch(/<g class="dcx__key"><rect class="dcx__mix"[^>]*><\/rect><text class="dcx__name"[^>]*>组里有对有错</);
    expect(html).toMatch(/<g class="dcx__key" data-hl="zero"><rect class="dcx__zero"[^>]*><\/rect><text class="dcx__name"[^>]*>全对或全错/);
    for (const k of ['zero', 'signal']) {
      const g = new RegExp(`<g class="dcx__curve dcx__curve--${k}" data-hl="${k}"><path class="dcx__line" d="([^"]+)"></path><path class="dcx__hit" d="([^"]+)"></path>`).exec(html)!;
      expect(g[2]).toBe(g[1]);
    }
    // 刻度的字和整张图的 aria-label
    expect([...html.matchAll(/<text class="dcx__tick"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['0', '0.5', '1', '0', '20', '40', '0', '0.2', '0.4', '0.6', '0.8', '1', '通过率 p']);
    expect(html).toContain('aria-label="均匀的题库、每题 8 个回答：零优势组的比例 0.305，过采样倍数 1.44"');
    expect(render('hard', 2)).toContain('aria-label="偏难的题库、每题 2 个回答：零优势组的比例 0.752，过采样倍数 4.04"');
  });

  it('the readouts light with their curve or bars: zero, signal, over and filter', () => {
    const html = render('uniform', 8);
    expect(count(html, /data-hl="zero"/g)).toBe(2 + 11 + 1 + 1);
    expect(count(html, /data-hl="signal"/g)).toBe(3);
    expect(count(html, /data-hl="over"/g)).toBe(2);
    expect(count(html, /data-hl="filter"/g)).toBe(1);
    expect(count(html, /data-hl="/g)).toBe(21);
    expect([...html.matchAll(/<p class="dcx__row" data-hl="(\w+)">/g)].map((m) => m[1])).toEqual(['zero', 'over', 'over', 'signal', 'filter']);
    expect(html).toContain('平衡过滤（组内通过率在 [0.2, 0.8] 的组留下）：留下 ');
    expect(html).toContain('凑满 16 个有效组平均要采 ');
  });

  it('every mark stays inside the board, and the legends do not run into each other', () => {
    // 题数的刻度靠右对齐在 X0 − 13，离第一根柱子的左边 4px
    expect(dcX(0) - DCX.BW / 2 - 4).toBeGreaterThanOrEqual(DCX.X0 - 13);
    expect(dcX(1) + DCX.BW / 2).toBeLessThanOrEqual(DCX.W - 4);
    expect(DCX.HT - dcH(0)).toBeGreaterThanOrEqual(138);
    expect(DCX.HT + DCX.HH + 25).toBeLessThanOrEqual(DCX.H - 4);
    expect(DCX.X0 + 18 + textW('P₀：一组 32 个全对或全错的概率')).toBeLessThan(DCX.X0 + 196);
    expect(DCX.X0 + 214 + textW('p(1 − p)')).toBeLessThanOrEqual(DCX.W);
    expect(DCX.X0 + 14 + textW('组里有对有错')).toBeLessThan(DCX.X0 + 94);
    expect(DCX.X0 + 108 + textW('全对或全错（期望的题数）')).toBeLessThanOrEqual(DCX.W);
    // 最高的柱子（偏易的 p = 1，40 道）正好顶到柱状图的上沿
    expect(Math.max(...DC_POOLS.flatMap((p) => DC_COUNTS[p]))).toBe(DCX.NMAX);
    expect(() => dcX(1.1)).toThrow();
    expect(() => dcY(-0.1)).toThrow();
    expect(() => dcH(41)).toThrow();
  });

  it('the explorable starts at the uniform pool with G = 8', () => {
    const html = renderToStaticMarkup(<CurriculumExplorer />);
    expect(html).not.toContain('<!--');
    expect(html).toContain('data-pool="uniform" data-g="8"');
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['均匀', '8']);
    expect([...html.matchAll(/<span>([^<]*)<\/span><input type="range" min="(\d)" max="(\d)"/g)].map((m) => m.slice(1).join(' '))).toEqual(['题库 0 2', '每题的回答数 G 0 4']);
    expect(html).toContain('一组全对或全错的概率是 P₀ = p^G + (1 − p)^G');
    expect(html).toContain('三个题库的通过率分布：切换题库、拖动每题的回答数 G');
    expect(dcBars('uniform', 8).map((b) => b.n)).toEqual(DC_COUNTS.uniform);
  });
});
