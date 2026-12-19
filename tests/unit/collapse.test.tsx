import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import CollapseExplorer, { CollapsePlot } from '../../src/components/viz/CollapseExplorer';
import {
  MCX,
  MCX_GEN_INIT,
  MCX_GENS,
  MCX_MODE_INIT,
  MCX_MODE_NAMES,
  MCX_MODES,
  MCX_N_INIT,
  MCX_NS,
  MCX_TRUE_TAIL,
  type McxMode,
  mcxAlive,
  mcxAliveLine,
  mcxAliveY,
  mcxGenX,
  mcxKept,
  mcxReadouts,
  mcxRun,
  mcxTailLine,
  mcxTailMass,
  mcxTailY,
  mcxTrueProbs,
  mcxZipfCum,
} from '../../src/lib/collapse';

const render = (n: number, mode: McxMode, t: number) => renderToStaticMarkup(<CollapsePlot n={n} mode={mode} t={t} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['alive', 'tailAlive', 'tail', 'head'].map((k) => v(html, k));
const sum = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0);
const aliveSeq = (n: number, mode: McxMode) => mcxRun(n, mode).map(mcxAlive);
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);
const GENS = Array.from({ length: MCX_GENS + 1 }, (_, t) => t);

describe('the true distribution', () => {
  it('p_k ∝ 1/k over 50 classes: the head is 0.222, the 20 rarest classes hold 0.112, the rarest 0.00445', () => {
    const cum = mcxZipfCum();
    expect(cum).toHaveLength(50);
    expect(cum[0]).toBe(1);
    expect(cum[49]).toBeCloseTo(4.499205338, 9);
    const p = mcxTrueProbs();
    expect(sum(p)).toBeCloseTo(1, 12);
    for (let k = 1; k < 50; k++) expect(p[k]).toBeLessThan(p[k - 1]);
    expect(p[0]).toBeCloseTo(0.2222615, 7);
    expect(sum(p.slice(-20))).toBeCloseTo(0.1120683, 7);
    expect(p[49]).toBeCloseTo(0.0044452, 7);
    expect(MCX_TRUE_TAIL).toBeCloseTo(0.1120683, 7);
  });
});

describe('recursive training with seed 5', () => {
  it('31 generations of 50 counts; generation 0 is the same real sample in every mode', () => {
    for (const n of MCX_NS) {
      const runs = MCX_MODES.map((m) => mcxRun(n, m));
      for (const r of runs) {
        expect(r).toHaveLength(31);
        for (const c of r) expect(c).toHaveLength(50);
        expect(sum(r[0])).toBe(n);
      }
      expect(runs[1][0]).toEqual(runs[0][0]);
      expect(runs[2][0]).toEqual(runs[0][0]);
      // 同一个种子再跑一遍，频数一样
      expect(mcxRun(n, 'replace', 5)).toEqual(runs[0]);
      expect(mcxRun(n, 'replace', 6)[0]).not.toEqual(runs[0][0]);
    }
    // gens 用到了：只跑 3 代就是 4 行，和默认 30 代的前 4 行一样
    expect(mcxRun(200, 'replace', 5, 3)).toEqual(mcxRun(200, 'replace').slice(0, 4));
    // 种子用到了：种子 6 时 replace 前 4 代还活着的类，和 n = 200 留下的 20 个真实样本（和 synthetic_data.py 一样，固定种子）
    expect(mcxRun(200, 'replace', 6).slice(0, 4).map(mcxAlive)).toEqual([42, 31, 28, 25]);
    expect(mcxKept(200, 6).slice(0, 8)).toEqual([8, 0, 2, 1, 1, 2, 0, 0]);
    expect(mcxAlive(mcxKept(200, 6))).toBe(11);
    expect(() => mcxRun(200, 'mix' as McxMode)).toThrow('mode mix');
    expect(() => mcxRun(5, 'replace')).toThrow('n = 5');
  });

  it('replace and keep train on n samples a generation, accumulate on (t + 1)·n', () => {
    for (const n of MCX_NS) {
      for (const t of GENS) {
        expect(sum(mcxRun(n, 'replace')[t])).toBe(n);
        expect(sum(mcxRun(n, 'keep')[t])).toBe(n);
        expect(sum(mcxRun(n, 'accumulate')[t])).toBe((t + 1) * n);
      }
    }
  });

  it('a class that dies under replace never comes back; under accumulate no class dies; under keep the kept real classes never die', () => {
    for (const n of MCX_NS) {
      const rep = mcxRun(n, 'replace');
      const acc = mcxRun(n, 'accumulate');
      const keep = mcxRun(n, 'keep');
      const kept = mcxKept(n);
      expect(sum(kept)).toBe(n / 10);
      for (let k = 0; k < 50; k++) expect(kept[k]).toBeLessThanOrEqual(rep[0][k]);
      for (let t = 1; t <= MCX_GENS; t++) {
        for (let k = 0; k < 50; k++) {
          if (rep[t - 1][k] === 0) expect(rep[t][k]).toBe(0);
          if (keep[t - 1][k] === 0) expect(keep[t][k]).toBe(0);
          expect(keep[t][k]).toBeGreaterThanOrEqual(kept[k]);
          expect(acc[t][k]).toBeGreaterThanOrEqual(acc[t - 1][k]);
        }
        expect(mcxAlive(rep[t])).toBeLessThanOrEqual(mcxAlive(rep[t - 1]));
        expect(mcxAlive(acc[t])).toBe(mcxAlive(acc[0]));
        expect(mcxAlive(keep[t])).toBeGreaterThanOrEqual(mcxAlive(kept));
      }
    }
    // 留下的 10 个、20 个、50 个、200 个真实样本里各有几类
    expect(MCX_NS.map((n) => mcxAlive(mcxKept(n)))).toEqual([9, 16, 26, 40]);
  });

  it('the surviving classes at n = 100 and 200, generation by generation', () => {
    expect(aliveSeq(100, 'replace')).toEqual([32, 23, 17, 16, 15, 12, 11, 11, 11, 10, 10, 8, 8, 8, 8, 7, 6, 6, 5, 5, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3]);
    expect(aliveSeq(100, 'keep')).toEqual([32, 22, 20, 17, 16, 14, 14, 14, 14, 13, 11, 10, 10, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9]);
    expect(aliveSeq(200, 'replace')).toEqual([40, 34, 27, 25, 23, 22, 22, 20, 18, 18, 15, 14, 12, 11, 11, 11, 11, 11, 10, 10, 10, 10, 10, 10, 10, 10, 10, 9, 9, 9, 9]);
    expect(aliveSeq(200, 'keep')).toEqual([40, 35, 31, 31, 29, 26, 25, 24, 24, 21, 21, 21, 21, 20, 19, 19, 19, 19, 18, 18, 18, 18, 18, 18, 17, 16, 16, 16, 16, 16, 16]);
    expect(new Set(aliveSeq(100, 'accumulate'))).toEqual(new Set([32]));
    expect(new Set(aliveSeq(200, 'accumulate'))).toEqual(new Set([40]));
  });

  it('at generations 10 and 30 replace keeps the fewest classes and accumulate the most, for every n (the seed was chosen for this)', () => {
    const at = (n: number, t: number) => MCX_MODES.map((m) => mcxAlive(mcxRun(n, m)[t]));
    expect([100, 200, 500, 2000].map((n) => at(n, 10))).toEqual([
      [10, 11, 32],
      [15, 21, 40],
      [24, 31, 47],
      [45, 47, 50],
    ]);
    expect([100, 200, 500, 2000].map((n) => at(n, 30))).toEqual([
      [3, 9, 32],
      [9, 16, 40],
      [18, 26, 47],
      [36, 42, 50],
    ]);
    // 第 1 代时不一定：n = 100 时保留比替换少一类
    expect(at(100, 1)).toEqual([23, 22, 32]);
  });

  it('the tail mass is the share of the 20 rarest classes', () => {
    const c = new Array<number>(50).fill(0);
    c[0] = 6;
    c[30] = 1;
    c[49] = 3;
    expect(mcxTailMass(c)).toBe(0.4);
    expect(mcxAlive(c)).toBe(3);
  });
});

describe('the readouts', () => {
  it('at the start, at generation 0 and at the corners', () => {
    expect(readouts(render(200, 'replace', 10))).toEqual(['15', '2', '0.055', '0.215']);
    expect(mcxReadouts(200, 'replace', 10)).toEqual({ alive: '15', tailAlive: '2', tail: '0.055', head: '0.215' });
    for (const m of MCX_MODES) expect(mcxReadouts(200, m, 0)).toEqual({ alive: '40', tailAlive: '12', tail: '0.090', head: '0.215' });
    expect(readouts(render(200, 'keep', 30))).toEqual(['16', '2', '0.090', '0.190']);
    expect(readouts(render(200, 'accumulate', 30))).toEqual(['40', '12', '0.075', '0.234']);
    expect(readouts(render(100, 'replace', 30))).toEqual(['3', '0', '0.000', '0.290']);
    expect(readouts(render(2000, 'replace', 30))).toEqual(['36', '8', '0.088', '0.208']);
    expect(readouts(render(2000, 'accumulate', 30))).toEqual(['50', '20', '0.100', '0.224']);
    expect(() => mcxReadouts(200, 'replace', 31)).toThrow('generation 31');
  });
});

describe('the plot', () => {
  it('generations 0 to 30 across; 0 to 50 classes up in the top panel, a tail mass of 0 to 0.15 in the bottom one', () => {
    expect(mcxGenX(0)).toBe(MCX.X0);
    expect(mcxGenX(30)).toBe(MCX.X1);
    expect(mcxAliveY(0)).toBe(MCX.TOPA + MCX.PHA);
    expect(mcxAliveY(50)).toBe(MCX.TOPA);
    expect(mcxTailY(0)).toBe(MCX.TOPB + MCX.PHB);
    expect(mcxTailY(0.15)).toBe(MCX.TOPB);
    expect(mcxTailY(0.05)).toBe(MCX.TOPB + (2 / 3) * MCX.PHB);
    expect(() => mcxGenX(31)).toThrow('generation 31');
    expect(() => mcxAliveY(51)).toThrow('51 classes');
    expect(() => mcxTailY(0.16)).toThrow('tail mass 0.16');
    // 四个 n、三种做法、31 代里尾部的频率之和最大是 0.12，在轴上
    let most = 0;
    for (const n of MCX_NS) for (const m of MCX_MODES) for (const c of mcxRun(n, m)) most = Math.max(most, mcxTailMass(c));
    expect(most).toBeCloseTo(0.12, 12);
  });

  it('three lines of 31 points in each panel, each with a hit path on top; the chosen mode is drawn thick; the dots sit on it at generation t', () => {
    for (const n of MCX_NS) {
      for (const m of MCX_MODES) {
        const run = mcxRun(n, m);
        const a = mcxAliveLine(n, m).split(' ');
        const b = mcxTailLine(n, m).split(' ');
        expect(a).toHaveLength(31);
        expect(b).toHaveLength(31);
        expect(a[0]).toBe(`M${mcxGenX(0)},${mcxAliveY(mcxAlive(run[0]))}`);
        expect(a[30]).toBe(`L${mcxGenX(30)},${mcxAliveY(mcxAlive(run[30]))}`);
        expect(b[0]).toBe(`M${mcxGenX(0)},${mcxTailY(mcxTailMass(run[0]))}`);
        expect(b[30]).toBe(`L${mcxGenX(30)},${mcxTailY(mcxTailMass(run[30]))}`);
      }
    }
    const html = render(200, 'keep', 10);
    for (const line of [mcxAliveLine, mcxTailLine]) {
      expect(html).toContain(`<g class="mcx__run" data-hl="replace"><path class="mcx__line mcx__line--replace" d="${line(200, 'replace')}"></path><path class="mcx__hit" d="${line(200, 'replace')}"></path></g>`);
      expect(html).toContain(`<g class="mcx__run mcx__run--on" data-hl="keep"><path class="mcx__line mcx__line--keep" d="${line(200, 'keep')}"></path><path class="mcx__hit" d="${line(200, 'keep')}"></path></g>`);
      expect(html).toContain(`<g class="mcx__run" data-hl="acc"><path class="mcx__line mcx__line--accumulate" d="${line(200, 'accumulate')}"></path><path class="mcx__hit" d="${line(200, 'accumulate')}"></path></g>`);
    }
    expect(count(html, /mcx__run--on/g)).toBe(2);
    expect(html).toContain(`<circle class="mcx__dot mcx__dot--keep" cx="${mcxGenX(10)}" cy="${mcxAliveY(21)}" r="3.5" data-hl="alive"></circle>`);
    expect(html).toContain(`<circle class="mcx__dot mcx__dot--keep" cx="${mcxGenX(10)}" cy="${mcxTailY(mcxTailMass(mcxRun(200, 'keep')[10]))}" r="3.5" data-hl="tail"></circle>`);
    expect(mcxTailY(mcxTailMass(mcxRun(200, 'keep')[10]))).toBe(mcxTailY(0.07));
    for (const [top, base] of [
      [MCX.TOPA, MCX.TOPA + MCX.PHA],
      [MCX.TOPB, MCX.TOPB + MCX.PHB],
    ])
      expect(html).toContain(`<line class="mcx__guide" x1="${mcxGenX(10)}" y1="${top}" x2="${mcxGenX(10)}" y2="${base}"></line>`);
    // 两个点在六条透明的粗线之后画
    expect(count(html, /class="mcx__hit"/g)).toBe(6);
    expect(html.lastIndexOf('mcx__hit"')).toBeLessThan(html.indexOf('mcx__dot'));
    expect(html).not.toContain('<!--');
  });

  it('the legends, the ticks, the dashed true tail mass and the label say what is drawn', () => {
    const html = render(200, 'replace', 10);
    for (const t of ['替换', '保留 10% 真实数据', '累积', '纵轴是还活着的类（共 50 类）', '横轴是第几代，纵轴是尾部 20 类的频率之和', '真实分布 0.112']) expect(html).toContain(t);
    for (const t of ['0.05', '0.10', '0.15', '25', '50']) expect(count(html, new RegExp(`class="mcx__tick"[^>]*>${t}</text>`, 'g'))).toBe(1);
    for (const t of [0, 10, 20, 30]) expect(count(html, new RegExp(`class="mcx__tick"[^>]*>${t}</text>`, 'g'))).toBe(t === 0 ? 4 : 2);
    expect(html).toContain(`<line class="mcx__true" x1="${MCX.X0}" y1="${mcxTailY(MCX_TRUE_TAIL)}" x2="${MCX.X1}" y2="${mcxTailY(MCX_TRUE_TAIL)}"></line>`);
    expect(html).toContain('aria-label="每代 200 个样本、替换、第 10 代：还活着 15 类，尾部 20 类里还活着 2 类，尾部 20 类的频率之和 0.055，第 1 类的频率 0.215"');
  });

  it('the readouts light with their marks: replace, keep, acc, alive and tail', () => {
    const html = render(200, 'replace', 10);
    expect(count(html, /data-hl="replace"/g)).toBe(3);
    expect(count(html, /data-hl="keep"/g)).toBe(3);
    expect(count(html, /data-hl="acc"/g)).toBe(3);
    expect(count(html, /data-hl="alive"/g)).toBe(3);
    expect(count(html, /data-hl="tail"/g)).toBe(2);
    expect(count(html, /data-hl="/g)).toBe(14);
    expect(html).toContain('<p class="mcx__row" data-hl="alive">还活着的类：<b data-v="alive">15</b> / 50</p>');
    expect(html).toContain('<p class="mcx__row" data-hl="alive">尾部 20 类里还活着：<b data-v="tailAlive">2</b> / 20</p>');
    expect(html).toContain('<p class="mcx__row" data-hl="tail">尾部 20 类的频率之和：<b data-v="tail">0.055</b>（真实分布是 0.112）</p>');
    expect(html).toContain('<p class="mcx__row">第 1 类的频率：<b data-v="head">0.215</b>（真实分布是 0.222）</p>');
  });

  it('the legends, the axis titles and the label of the true tail mass fit, and no line crosses that label', () => {
    expect(56 - 4).toBeGreaterThan(22 + textW('替换'));
    expect(178 - 4).toBeGreaterThan(74 + textW('保留 10% 真实数据'));
    expect(196 + textW('累积')).toBeLessThan(MCX.W - 4);
    expect(MCX.X1 - textW('纵轴是还活着的类（共 50 类）') * 0.9).toBeGreaterThan(MCX.X0);
    expect(MCX.X1 - textW('横轴是第几代，纵轴是尾部 20 类的频率之和') * 0.9).toBeGreaterThan(MCX.X0);
    expect(MCX.TOPA + MCX.PHA + 24).toBeLessThan(MCX.TOPB - 8);
    expect(MCX.TOPB + MCX.PHB + 24).toBeLessThan(MCX.H);
    // 「真实分布 0.112」写在点线上方、左边第 0 到 8 代的位置；那几代每条线都在点线下面
    const right = MCX.X0 + 4 + textW('真实分布 0.112') * 0.9;
    expect(right).toBeLessThan(mcxGenX(8));
    for (const n of MCX_NS) for (const m of MCX_MODES) for (const c of mcxRun(n, m).slice(0, 9)) expect(mcxTailMass(c)).toBeLessThan(MCX_TRUE_TAIL);
  });

  it('the explorable starts at n = 200, replace and generation 10, with three sliders and a note that says 示意，固定种子', () => {
    expect(MCX_NS[MCX_N_INIT]).toBe(200);
    expect(MCX_MODES[MCX_MODE_INIT]).toBe('replace');
    expect(MCX_GEN_INIT).toBe(10);
    expect(MCX_NS).toEqual([100, 200, 500, 2000]);
    expect(MCX_MODE_NAMES).toEqual({ replace: '替换', keep: '保留 10% 真实数据', accumulate: '累积' });
    const html = renderToStaticMarkup(<CollapseExplorer />);
    expect(html).toContain('data-n="200" data-mode="replace" data-t="10"');
    // 滑块的名字在 span 里核对：「下一代的数据」也出现在 Explorable 的 aria-label 里
    for (const l of ['每代的样本数 n', '下一代的数据', '第几代 t']) expect(html).toContain(`<span>${l}</span>`);
    // 三个滑块右边显示的值：n、做法的中文名、代数
    for (const d of ['200', '替换', '10']) expect(html).toContain(`aria-valuetext="${d}"`);
    expect(html).toContain('示意，固定种子（mulberry32，种子 5）。这个种子是挑过的');
  });
});
