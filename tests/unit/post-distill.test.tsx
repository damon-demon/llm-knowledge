import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import DistillExplorer, { DistillPlot, PTD_PARAMS } from '../../src/components/viz/DistillExplorer';
import {
  PTD_D_INIT,
  PTD_D_MAX,
  PTD_D_MIN,
  PTD_MUS,
  PTD_LOW,
  PTD_N,
  PTD_SIG_T,
  PTD_SIGS,
  PTD_W_INIT,
  PTD_WS,
  PTDX,
  ptdFit,
  ptdKL,
  ptdLowTokens,
  ptdMass,
  ptdReadouts,
  ptdStudent,
  ptdTeacher,
  ptdxX,
  ptdxY,
} from '../../src/lib/post-distill';

const render = (d: number, w: number) => renderToStaticMarkup(<DistillPlot d={d} w={w} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const sum = (p: readonly number[]) => p.reduce((s, x) => s + x, 0);
const DS = Array.from({ length: PTD_D_MAX - PTD_D_MIN + 1 }, (_, k) => PTD_D_MIN + k);
const SETTINGS = DS.flatMap((d) => PTD_WS.map((w) => [d, w] as const));
// D221：默认、峰距 2、峰距 6、主峰占比 90%，再加几个警示列号会变的设定
const FIG = [[5, 0.7], [2, 0.7], [6, 0.7], [5, 0.9], [3, 0.6], [4, 0.8], [2, 0.6], [6, 0.9]] as const;
const f1 = (x: number) => x.toFixed(1);
const fitGroup = (kind: 'fwd' | 'rev', p: readonly number[]) => {
  const d = p.map((x, i) => `${i ? 'L' : 'M'}${f1(ptdxX(i))} ${f1(ptdxY(x))}`).join(' ');
  const dots = p.map((x, i) => `<circle class="ptd__dot" cx="${f1(ptdxX(i))}" cy="${f1(ptdxY(x))}" r="2.5"></circle>`).join('');
  return `<g class="ptd__fit ptd__fit--${kind}" data-hl="${kind}"><path class="ptd__hit" d="${d}"></path><path class="ptd__line" d="${d}"></path>${dots}</g>`;
};

describe('the toy teacher and students', () => {
  it('the teacher has two peaks at 5.5 ∓ d/2, the left one with weight w, and sums to 1', () => {
    for (const [d, w] of SETTINGS) {
      const t = ptdTeacher(d, w);
      expect(t).toHaveLength(PTD_N);
      expect(sum(t)).toBeCloseTo(1, 12);
    }
    // d = 5：峰在第 3 和第 8 个（从 0 数），左边的高
    const t = ptdTeacher(5, 0.7);
    expect(t.indexOf(Math.max(...t))).toBe(3);
    expect(t[3]).toBeGreaterThan(t[8]);
    expect(t[8]).toBeGreaterThan(t[7]);
    expect(t[8]).toBeGreaterThan(t[9]);
    expect(t[3] / t[8]).toBeCloseTo(0.7 / 0.3, 3);
    expect(() => ptdTeacher(0, 0.7)).toThrow('peak distance 0 out of range');
    expect(() => ptdTeacher(5, 1)).toThrow('weight 1 must be in (0, 1)');
    expect(() => ptdTeacher(12, 0.7)).toThrow('peak distance 12 out of range');
    expect(() => ptdTeacher(5, 0)).toThrow('weight 0 must be in (0, 1)');
    // 接受的一侧
    expect(ptdTeacher(11, 0.7)).toHaveLength(PTD_N);
  });

  it('a student is one normalised Gaussian bump, and KL(p‖q) skips p = 0 and depends on the order', () => {
    const s = ptdStudent(3, 1);
    expect(sum(s)).toBeCloseTo(1, 12);
    expect(s.indexOf(Math.max(...s))).toBe(3);
    expect(s[2]).toBeCloseTo(s[4], 12);
    expect(() => ptdStudent(3, 0)).toThrow('sigma 0 must be positive');
    expect(() => ptdStudent(3, -1)).toThrow('sigma -1 must be positive');
    expect(ptdKL(s, s)).toBe(0);
    const t = ptdTeacher(5, 0.7);
    expect(Math.abs(ptdKL(t, s) - ptdKL(s, t))).toBeGreaterThan(0.1);
    const one = Array.from({ length: PTD_N }, (_, i) => (i === 0 ? 1 : 0));
    expect(ptdKL(one, t)).toBeCloseTo(-Math.log(t[0]), 12);
    expect(() => ptdKL([1], t)).toThrow('distributions over 1 and 12 tokens, not 12');
    expect(() => ptdKL(t, [1])).toThrow('distributions over 12 and 1 tokens, not 12');
  });

  it('the grid runs over mu = 0, 0.25, …, 11 and sigma = 0.5, 0.75, …, 6, both ends included', () => {
    expect(PTD_MUS).toHaveLength(45);
    expect([PTD_MUS[0], PTD_MUS[1], PTD_MUS[44]]).toEqual([0, 0.25, 11]);
    expect(PTD_SIGS).toHaveLength(23);
    expect([PTD_SIGS[0], PTD_SIGS[1], PTD_SIGS[22]]).toEqual([0.5, 0.75, 6]);
    // D221：整张网格和其余常量
    expect(PTD_MUS).toEqual(Array.from({ length: 45 }, (_, k) => k / 4));
    expect(PTD_SIGS).toEqual(Array.from({ length: 23 }, (_, k) => 0.5 + k / 4));
    expect([PTD_N, PTD_SIG_T, PTD_LOW, PTD_D_MIN, PTD_D_MAX, PTD_D_INIT, PTD_W_INIT]).toEqual([12, 0.7, 0.01, 2, 6, 5, 1]);
    expect(PTD_WS).toEqual([0.6, 0.7, 0.8, 0.9]);
    // 老师本身就在网格的角上时，两个方向都找回它（KL 为 0）
    for (const [mu, sig] of [[11, 0.5], [0, 6], [0, 0.5], [11, 6]] as const)
      for (const dir of ['fwd', 'rev'] as const) {
        const f = ptdFit(ptdStudent(mu, sig), dir);
        expect([f.mu, f.sig, f.kl], `${mu} ${sig} ${dir}`).toEqual([mu, sig, 0]);
      }
  });

  it('each fit is the grid point of least KL in its own direction, ahead of the runner-up by more than 1e-5', () => {
    for (const [d, w] of SETTINGS) {
      const t = ptdTeacher(d, w);
      for (const dir of ['fwd', 'rev'] as const) {
        const all = PTD_MUS.flatMap((mu) => PTD_SIGS.map((sig) => {
          const p = ptdStudent(mu, sig);
          return dir === 'fwd' ? ptdKL(t, p) : ptdKL(p, t);
        })).sort((a, b) => a - b);
        const f = ptdFit(t, dir);
        expect(f.kl, `${d} ${w} ${dir}`).toBe(all[0]);
        expect(all[1] - all[0], `${d} ${w} ${dir}`).toBeGreaterThan(1e-5);
        expect(f.kl).toBe(dir === 'fwd' ? ptdKL(t, f.p) : ptdKL(f.p, t));
      }
    }
  });

  it('with peaks three or more apart the forward student spreads over the tokens the teacher gives under 1%, the reverse one does not', () => {
    for (const [d, w] of SETTINGS) {
      const t = ptdTeacher(d, w);
      const low = ptdLowTokens(t);
      const f = ptdFit(t, 'fwd');
      const r = ptdFit(t, 'rev');
      // 各自的方向上各自最小
      expect(ptdKL(t, f.p)).toBeLessThanOrEqual(ptdKL(t, r.p));
      expect(ptdKL(r.p, t)).toBeLessThanOrEqual(ptdKL(f.p, t));
      if (d >= 3) {
        expect(ptdMass(f.p, low), `${d} ${w}`).toBeGreaterThan(ptdMass(r.p, low));
        expect(r.sig, `${d} ${w}`).toBeLessThan(f.sig);
      }
    }
    // 峰挨得近时两个方向挑出同一个学生
    const [f2, r2] = (['fwd', 'rev'] as const).map((dir) => ptdFit(ptdTeacher(2, 0.6), dir));
    expect([f2.mu, f2.sig]).toEqual([r2.mu, r2.sig]);
  });

  it('the readouts at the start, with the peaks close and far, and with a strong main peak', () => {
    expect(ptdReadouts(5, 0.7)).toEqual({
      peaks: ['4.0', '9.0'], nLow: 6, tLow: '1.9%',
      fwdAt: '5.25', fwdSig: '2.75', fwdKL: '0.596', fwdLow: '41.7%',
      revAt: '4.00', revSig: '0.75', revKL: '0.361', revLow: '3.1%',
    });
    expect(ptdReadouts(2, 0.6)).toEqual({
      peaks: ['5.5', '7.5'], nLow: 6, tLow: '0.1%',
      fwdAt: '6.25', fwdSig: '1.25', fwdKL: '0.052', fwdLow: '1.6%',
      revAt: '6.25', revSig: '1.25', revKL: '0.073', revLow: '1.6%',
    });
    expect(ptdReadouts(6, 0.7)).toEqual({
      peaks: ['3.5', '9.5'], nLow: 4, tLow: '0.2%',
      fwdAt: '4.25', fwdSig: '4.00', fwdKL: '0.703', fwdLow: '31.8%',
      revAt: '3.50', revSig: '0.75', revKL: '0.362', revLow: '0.4%',
    });
    expect(ptdReadouts(5, 0.9)).toEqual({
      peaks: ['4.0', '9.0'], nLow: 6, tLow: '1.9%',
      fwdAt: '4.50', fwdSig: '1.75', fwdKL: '0.529', fwdLow: '35.7%',
      revAt: '4.00', revSig: '0.75', revKL: '0.110', revLow: '3.1%',
    });
  });

  it('no readout of the 20 slider positions lies near a rounding midpoint, no teacher probability near 1%, and every curve fits under the axis', () => {
    let worst = 1;
    let near = 1;
    const check = (x: number, dec: number) => {
      const u = x * 10 ** dec;
      worst = Math.min(worst, Math.abs(u - Math.floor(u) - 0.5));
    };
    for (const [d, w] of SETTINGS) {
      const t = ptdTeacher(d, w);
      const low = ptdLowTokens(t);
      const f = ptdFit(t, 'fwd');
      const r = ptdFit(t, 'rev');
      check(f.kl, 3);
      check(r.kl, 3);
      for (const p of [t, f.p, r.p]) check(100 * ptdMass(p, low), 1);
      near = Math.min(near, ...t.map((x) => Math.abs(x - 0.01)));
      expect(Math.max(...t, ...f.p, ...r.p), `${d} ${w}`).toBeLessThanOrEqual(PTDX.PMAX);
    }
    // 最近的一个离中点 0.019 个末位；老师的概率离 1% 最近的是 0.0013
    expect(worst).toBeGreaterThan(1e-3);
    expect(near).toBeGreaterThan(1e-3);
  });
});

describe('the figure', () => {
  it('twelve teacher bars, two students of twelve points each with their hit lines, the low tokens marked, and the keys', () => {
    const html = render(5, 0.7);
    expect(count(html, /class="ptd__bar"/g)).toBe(12);
    expect(count(html, /class="ptd__dot"/g)).toBe(24);
    expect(count(html, /class="ptd__hit"/g)).toBe(2);
    expect(count(html, /class="ptd__line"/g)).toBe(2);
    expect([...html.matchAll(/class="ptd__col( ptd__col--low)?"[^>]*>([^<]*)</g)].map((m) => `${m[2]}${m[1] ? '*' : ''}`)).toEqual(['1*', '2*', '3', '4', '5', '6*', '7*', '8', '9', '10', '11*', '12*']);
    expect([...html.matchAll(/class="ptd__tick"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['0', '0.2', '0.4', '0.6']);
    // 两个学生各一组（含透明的宽线），读数各一行；老师没有 key
    expect(count(html, /data-hl="fwd"/g)).toBe(2);
    expect(count(html, /data-hl="rev"/g)).toBe(2);
    expect(html).toContain('<g class="ptd__fit ptd__fit--fwd" data-hl="fwd">');
    expect(html).toContain('<g class="ptd__fit ptd__fit--rev" data-hl="rev">');
    // 图例：灰的色块挨着「老师」，主色的线挨着前向，紫色的线挨着反向
    expect(html).toContain('<rect class="ptd__swatch" x="40" y="180" width="10" height="8"></rect><text class="ptd__name" x="54" y="188">老师</text>');
    expect(html).toContain('<line class="ptd__swatch-line ptd__swatch-line--fwd" x1="100" y1="184" x2="114" y2="184"></line><text class="ptd__name" x="118" y="188">前向 KL 最小的学生</text>');
    expect(html).toContain('<line class="ptd__swatch-line ptd__swatch-line--rev" x1="244" y1="184" x2="258" y2="184"></line><text class="ptd__name" x="262" y="188">反向 KL 最小的学生</text>');
    // D221：每个设定下，每根柱子、每个列号、刻度、轴线、图例和 aria-label 都在自己的位置，老师没有 key
    expect(html).toContain('<div class="ptd" data-d="5" data-w="0.7">');
    expect(html).toContain(`<svg class="viz-svg" viewBox="0 0 ${PTDX.W} ${PTDX.H}" role="img"`);
    expect([...html.matchAll(/class="ptd__tick" x="(\d+)" y="([\d.]+)" text-anchor="end">([^<]*)</g)].map((m) => [m[3], Number(m[1]), m[2]])).toEqual([['0', 36, '153.0'], ['0.2', 36, '109.7'], ['0.4', 36, '66.3'], ['0.6', 36, '23.0']]);
    expect(html).toContain(`<line class="ptd__axis" x1="${PTDX.X0}" y1="${PTDX.BASE}" x2="${PTDX.X0 + PTD_N * PTDX.SLOT}" y2="${PTDX.BASE}"></line>`);
    expect(html).toContain(`<g class="ptd__key"><rect class="ptd__swatch" x="40" y="${PTDX.LEGEND_Y - 8}" width="10" height="8"></rect><text class="ptd__name" x="54" y="${PTDX.LEGEND_Y}">老师</text><line class="ptd__swatch-line ptd__swatch-line--fwd" x1="100" y1="${PTDX.LEGEND_Y - 4}" x2="114" y2="${PTDX.LEGEND_Y - 4}"></line><text class="ptd__name" x="118" y="${PTDX.LEGEND_Y}">前向 KL 最小的学生</text><line class="ptd__swatch-line ptd__swatch-line--rev" x1="244" y1="${PTDX.LEGEND_Y - 4}" x2="258" y2="${PTDX.LEGEND_Y - 4}"></line><text class="ptd__name" x="262" y="${PTDX.LEGEND_Y}">反向 KL 最小的学生</text></g>`);
    const lows: Record<string, number[]> = {};
    for (const [d, w] of FIG) {
      const h = render(d, w);
      const t = ptdTeacher(d, w);
      const rd = ptdReadouts(d, w);
      const low = t.flatMap((x, i) => (x < 0.01 ? [i] : []));
      lows[`${d} ${w}`] = low;
      expect(low, `${d} ${w}`).toHaveLength(rd.nLow);
      expect(h).toContain(`<div class="ptd" data-d="${d}" data-w="${w}">`);
      expect(h).toContain(`aria-label="老师的两个峰在 ${rd.peaks[0]} 和 ${rd.peaks[1]}、主峰占 ${Math.round(100 * w)}%：前向 KL 最小的学生峰在 ${rd.fwdAt}、σ = ${rd.fwdSig}，反向 KL 最小的学生峰在 ${rd.revAt}、σ = ${rd.revSig}"`);
      t.forEach((x, i) => {
        expect(h, `bar ${i} at ${d} ${w}`).toContain(`<rect class="ptd__bar" data-i="${i}" x="${f1(ptdxX(i) - PTDX.BAR / 2)}" y="${f1(ptdxY(x))}" width="${PTDX.BAR}" height="${f1(PTDX.BASE - ptdxY(x))}"></rect>`);
        expect(h, `col ${i} at ${d} ${w}`).toContain(`<text class="${low.includes(i) ? 'ptd__col ptd__col--low' : 'ptd__col'}" x="${f1(ptdxX(i))}" y="${PTDX.COL_Y}" text-anchor="middle">${i + 1}</text>`);
      });
      expect(count(h, /ptd__col--low/g), `${d} ${w}`).toBe(rd.nLow);
      expect(count(h, /data-hl=/g), `${d} ${w}`).toBe(4);
    }
    // 警示列号在这些设定上的位置（从 0 数）
    expect(lows['5 0.7']).toEqual([0, 1, 5, 6, 10, 11]);
    expect(lows['6 0.7']).toHaveLength(4);
    expect(lows['2 0.7']).toHaveLength(6);
    expect(lows['6 0.7']).not.toEqual(lows['5 0.7']);
    expect(html).toContain(`<text class="ptd__col ptd__col--low" x="${f1(ptdxX(0))}"`);
    expect(html).not.toContain(`<text class="ptd__col ptd__col--low" x="${f1(ptdxX(2))}"`);
  });

  it('each student is drawn through its own probabilities: the forward one wide, the reverse one on the main peak', () => {
    const html = render(5, 0.7);
    const t = ptdTeacher(5, 0.7);
    for (const [kind, f] of [['fwd', ptdFit(t, 'fwd')], ['rev', ptdFit(t, 'rev')]] as const) {
      const d = f.p.map((x, i) => `${i ? 'L' : 'M'}${ptdxX(i).toFixed(1)} ${ptdxY(x).toFixed(1)}`).join(' ');
      const g = html.slice(html.indexOf(`ptd__fit--${kind}`));
      expect(g.startsWith(`ptd__fit--${kind}" data-hl="${kind}"><path class="ptd__hit" d="${d}"></path><path class="ptd__line" d="${d}"></path>`), kind).toBe(true);
    }
    // 老师的柱子：第 4 个（从 1 数）最高
    const bars = [...html.matchAll(/class="ptd__bar" data-i="(\d+)" x="[\d.]+" y="([\d.]+)" width="17" height="([\d.]+)"/g)];
    expect(bars.map((m) => Number(m[1]))).toEqual([...Array(12).keys()]);
    // y 和高度各自保留一位小数，加起来是横轴的位置
    for (const m of bars) expect(Math.abs(PTDX.BASE - Number(m[2]) - Number(m[3]))).toBeLessThan(0.11);
    expect(bars.map((m) => Number(m[3])).indexOf(Math.max(...bars.map((m) => Number(m[3]))))).toBe(3);
    // D221：每个设定下，两个学生各画自己的 12 个点和折线，前向在先、反向在后，每个 key 只挂在自己那组上
    for (const [dd, ww] of FIG) {
      const h = render(dd, ww);
      const tt = ptdTeacher(dd, ww);
      const fw = fitGroup('fwd', ptdFit(tt, 'fwd').p);
      const rv = fitGroup('rev', ptdFit(tt, 'rev').p);
      expect(h, `${dd} ${ww}`).toContain(fw);
      expect(h, `${dd} ${ww}`).toContain(rv);
      expect(h.indexOf(fw), `${dd} ${ww}`).toBeLessThan(h.indexOf(rv));
      expect(h.indexOf(rv), `${dd} ${ww}`).toBeLessThan(h.indexOf('<g class="ptd__key">'));
      expect(h.indexOf('class="ptd__bar"'), `${dd} ${ww}`).toBeLessThan(h.indexOf(fw));
      expect(count(h, /ptd__fit--fwd/g)).toBe(1);
      expect(count(h, /ptd__fit--rev/g)).toBe(1);
      expect(count(h, /<circle/g)).toBe(2 * PTD_N);
    }
    // 两个学生真的不一样（峰距 5 时前向的更宽），所以对调两组的数据会被上面的比较抓住
    expect(fitGroup('fwd', ptdFit(t, 'fwd').p)).not.toBe(fitGroup('fwd', ptdFit(t, 'rev').p));
  });

  it('the readout rows carry their keys and the numbers', () => {
    const html = render(5, 0.7);
    expect(['tlow', 'fwdat', 'fwdsig', 'fwdkl', 'fwdlow', 'revat', 'revsig', 'revkl', 'revlow'].map((k) => v(html, k))).toEqual(['1.9%', '5.25', '2.75', '0.596', '41.7%', '4.00', '0.75', '0.361', '3.1%']);
    expect(html).toContain('<p class="ptd__row-read ptd__row-read--t">老师：峰在 4.0 和 9.0，主峰占 70%；给的概率不到 1% 的 6\u00a0个 token 一共 <b data-v="tlow">1.9%</b></p>');
    expect(html).toContain('<p class="ptd__row-read" data-hl="fwd">前向 KL（老师在前）最小的学生：峰在 <b data-v="fwdat">5.25</b>、σ = <b data-v="fwdsig">2.75</b>，前向 KL <b data-v="fwdkl">0.596</b>；在这 6\u00a0个 token 上放了 <b data-v="fwdlow">41.7%</b></p>');
    expect(html).toContain('<p class="ptd__row-read" data-hl="rev">反向 KL（学生在前）最小的学生：峰在 <b data-v="revat">4.00</b>、σ = <b data-v="revsig">0.75</b>，反向 KL <b data-v="revkl">0.361</b>；在这 6\u00a0个 token 上放了 <b data-v="revlow">3.1%</b></p>');
    // D221：每个设定下三行读数各带自己的 key 和数字，数字和单位之间是不换行空格
    for (const [dd, ww] of FIG) {
      const h = render(dd, ww);
      const rd = ptdReadouts(dd, ww);
      expect(h, `${dd} ${ww}`).toContain(`<p class="ptd__row-read ptd__row-read--t">老师：峰在 ${rd.peaks[0]} 和 ${rd.peaks[1]}，主峰占 ${Math.round(100 * ww)}%；给的概率不到 1% 的 ${rd.nLow}\u00a0个 token 一共 <b data-v="tlow">${rd.tLow}</b></p>`);
      expect(h, `${dd} ${ww}`).toContain(`<p class="ptd__row-read" data-hl="fwd">前向 KL（老师在前）最小的学生：峰在 <b data-v="fwdat">${rd.fwdAt}</b>、σ = <b data-v="fwdsig">${rd.fwdSig}</b>，前向 KL <b data-v="fwdkl">${rd.fwdKL}</b>；在这 ${rd.nLow}\u00a0个 token 上放了 <b data-v="fwdlow">${rd.fwdLow}</b></p>`);
      expect(h, `${dd} ${ww}`).toContain(`<p class="ptd__row-read" data-hl="rev">反向 KL（学生在前）最小的学生：峰在 <b data-v="revat">${rd.revAt}</b>、σ = <b data-v="revsig">${rd.revSig}</b>，反向 KL <b data-v="revkl">${rd.revKL}</b>；在这 ${rd.nLow}\u00a0个 token 上放了 <b data-v="revlow">${rd.revLow}</b></p>`);
      expect(h, `${dd} ${ww}`).not.toMatch(/\d 个 token/);
      expect(count(h, /data-v="/g), `${dd} ${ww}`).toBe(9);
      expect(v(h, 'fwdkl'), `${dd} ${ww}`).toBe(rd.fwdKL);
      expect(v(h, 'revkl'), `${dd} ${ww}`).toBe(rd.revKL);
    }
    // 图注说「峰距 4 以上时反向的学生贴着主峰」：峰距 4 到 6 的每个设定上它在主峰上，峰距 3、占比 60% 和 70% 时不在（6.25 和 5.75，主峰在 5.0）
    for (const dd of [4, 5, 6]) for (const ww of PTD_WS) expect(ptdReadouts(dd, ww).revAt, `${dd} ${ww}`).toBe(ptdReadouts(dd, ww).peaks[0] + '0');
    expect([0.6, 0.7].map((ww) => ptdReadouts(3, ww).revAt)).toEqual(['6.25', '5.75']);
    expect(ptdReadouts(3, 0.6).peaks[0]).toBe('5.0');
  });

  it('the geometry: twelve slots from x = 40, the axis from 0 to 0.6, the legend inside the board', () => {
    expect([ptdxX(0), ptdxX(11)]).toEqual([54.5, 373.5]);
    expect(ptdxX(11) + PTDX.BAR / 2).toBeLessThan(PTDX.W);
    expect([ptdxY(0), ptdxY(0.6)]).toEqual([150, 20]);
    expect(PTDX.COL_Y).toBeGreaterThan(PTDX.BASE);
    expect(PTDX.LEGEND_Y).toBeLessThan(PTDX.H);
    expect(() => ptdxX(12)).toThrow('token 12 out of range');
    expect(() => ptdxY(0.7)).toThrow('probability 0.7 outside the axis');
    expect(() => ptdxY(0.61)).toThrow('probability 0.61 outside the axis');
    expect(() => ptdxY(0.6)).not.toThrow();
    // D221：整个常量表、每个槽的中心和几个概率的 y
    expect(PTDX).toEqual({ W: 400, H: 196, X0: 40, SLOT: 29, BAR: 17, BASE: 150, PH: 130, PMAX: 0.6, COL_Y: 164, LEGEND_Y: 188 });
    expect(Array.from({ length: PTD_N }, (_, i) => ptdxX(i))).toEqual(Array.from({ length: PTD_N }, (_, i) => 54.5 + 29 * i));
    expect([ptdxY(0.2), ptdxY(0.3), ptdxY(0.6)]).toEqual([150 - 130 / 3, 85, 20]);
    expect(() => ptdxX(-1)).toThrow('token -1 out of range');
    expect(() => ptdxX(0.5)).toThrow('token 0.5 out of range');
    expect(() => ptdxY(-0.01)).toThrow('probability -0.01 outside the axis');
  });

  it('the explorer starts at a peak distance of 5 and a main peak of 70%, with the two slider labels', () => {
    const html = renderToStaticMarkup(<DistillExplorer />);
    expect([PTD_D_INIT, PTD_W_INIT, PTD_WS[PTD_W_INIT]]).toEqual([5, 1, 0.7]);
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['峰距', '主峰占比']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['5', '70%']);
    expect(html).toContain('data-d="5" data-w="0.7"');
    expect(v(html, 'fwdkl')).toBe('0.596');
    expect(html).toContain('示意');
    expect(html).toContain('这里的差别来自学生太简单');
    // D221：两个滑块的名字、范围、初值和每个位置的格式；图注和 aria-label 的整句
    expect(PTD_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([['d', '峰距', 2, 6, 5], ['w', '主峰占比', 0, 3, 1]]);
    expect(DS.map((x) => PTD_PARAMS[0].format(x))).toEqual(['2', '3', '4', '5', '6']);
    expect(PTD_WS.map((_, k) => PTD_PARAMS[1].format(k))).toEqual(['60%', '70%', '80%', '90%']);
    expect(html).toContain('<input type="range" min="2" max="6" step="1" aria-valuetext="5" value="5"/>');
    expect(html).toContain('<input type="range" min="0" max="3" step="1" aria-valuetext="70%" value="1"/>');
    expect(html).toContain('<figure class="viz-explorable" aria-label="同一个老师、两个方向的 KL：拖动老师两个峰的距离和主峰占比，看前向 KL 和反向 KL 各自挑出的单峰学生">');
    expect(html).toContain('<p class="ptd__note">示意：12 个 token 上编的老师分布，两个高斯形的峰（σ = 0.7）；学生只能是一个高斯形的峰，峰的位置每 0.25 一格、σ 从 0.5 到 6 每 0.25 一格，在网格上逐个试。前向 KL 要学生在老师有概率的每个地方都给概率，峰离得远时它变宽、跨过两个峰，在老师几乎不给的 token 上放了不少概率；反向 KL 只在学生自己给概率的地方算，峰距 4 以上时它贴着主峰。列号是警示色的是老师给的概率不到 1% 的 token。学生表达力够时，两个方向的最优解都是老师本身，这里的差别来自学生太简单。</p>');
    expect(html).not.toContain('这时它贴着主峰');
  });
});
