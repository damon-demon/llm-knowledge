import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import MergeStepper, { MG_STEPS, MergeFigure } from '../../src/components/viz/MergeStepper';
import {
  MG_DELTAS,
  MG_K,
  MG_LAMBDA_TA,
  MG_LAMBDA_TIES,
  MG_P,
  MG_SEED,
  MGX,
  mgConflicts,
  mgDare,
  mgDareMasks,
  mgDisjoint,
  mgElect,
  mgFigure,
  mgFmt,
  mgNorm,
  mgSign,
  mgTaskArithmetic,
  mgTies,
  mgTrim,
  mgxX,
  mgxY,
} from '../../src/lib/model-merging';

const render = (step: number) => renderToStaticMarkup(<MergeFigure step={step} />);
const count = (html: string, s: string) => html.split(s).length - 1;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
/** 第 t 行（0 到 2）各格的样子和数，按列排；同时读格子的位置、大小和字的位置、样式 */
function row(html: string, t: number) {
  return [...html.matchAll(new RegExp(`class="mgx__c mgx__c--(full|cut|against)" data-t="${t}" data-j="(\\d)"><rect class="([^"]*)" x="(\\d+)" y="(\\d+)" width="(\\d+)" height="(\\d+)"></rect><text class="([^"]*)" x="(\\d+)" y="(\\d+)"[^>]*>([^<]*)<`, 'g'))]
    .map((m) => ({ j: Number(m[2]), look: m[1], cls: m[3], x: Number(m[4]), y: Number(m[5]), w: Number(m[6]), h: Number(m[7]), tcls: m[8], tx: Number(m[9]), ty: Number(m[10]), text: m[11] }))
    .sort((a, b) => a.j - b.j);
}
const looks = (html: string, t: number) => row(html, t).map((c) => c.look[0]).join('');
const texts = (html: string, t: number) => row(html, t).map((c) => c.text);
/** 下面「合并」一行的 8 个数 */
const merged = (html: string) => {
  const g = html.split('class="mgx__merged"')[1];
  return g ? [...g.split('</g></g>')[0].matchAll(/class="mgx__v"[^>]*>([^<]*)</g)].map((m) => m[1]) : [];
};
/** 符号一行（cls = mgx__signs）或合并一行（mgx__merged）的 8 格：矩形的位置、大小、样式，字的位置和内容 */
function strip(html: string, cls: 'mgx__signs' | 'mgx__merged') {
  const g = html.split(`class="${cls}"`)[1];
  if (!g) return [];
  return [...g.split('</g></g>')[0].matchAll(/<rect class="([^"]*)" x="(\d+)" y="(\d+)" width="(\d+)" height="(\d+)"><\/rect><text class="([^"]*)" x="(\d+)" y="(\d+)"[^>]*>([^<]*)</g)].map((m) => ({
    cls: m[1], x: Number(m[2]), y: Number(m[3]), w: Number(m[4]), h: Number(m[5]), tcls: m[6], tx: Number(m[7]), ty: Number(m[8]), text: m[9],
  }));
}
/** 左边的名字：Δ₁ Δ₂ Δ₃、符号、合并 */
const names = (html: string) => [...html.matchAll(/class="mgx__name" x="(\d+)" y="(\d+)" text-anchor="end">([^<]*)</g)].map((m) => ({ x: Number(m[1]), y: Number(m[2]), text: m[3] }));
/** 顶上的列号 */
const heads = (html: string) => [...html.matchAll(/class="mgx__col[^"]*" x="(\d+)" y="(\d+)" text-anchor="middle">(\d)</g)].map((m) => ({ x: Number(m[1]), y: Number(m[2]), text: m[3] }));
/** 数的正负对应的颜色类，和图里的写法一致 */
const toneOf = (x: number) => (x > 0 ? 'mgx__cell--pos' : x < 0 ? 'mgx__cell--neg' : 'mgx__cell--zero');
/** 合并一行在各步里的数：第 2 步平均，第 5 步 TIES，第 6 步 DARE（下标 1、4、5） */
const mergedAt = (f: ReturnType<typeof mgFigure>) => ({ 1: f.avg, 4: f.ties, 5: f.dare }) as Record<number, number[]>;
const near = (a: readonly number[], b: readonly number[]) => a.forEach((x, i) => expect(x, `#${i}`).toBeCloseTo(b[i], 12));

describe('task arithmetic, TIES and DARE on the three vectors', () => {
  it('task arithmetic is lambda times the sum; lambda = 1/3 is the plain average of the three models', () => {
    const avg = mgTaskArithmetic(MG_DELTAS, MG_LAMBDA_TA);
    near(avg, [0.4, 0.1, 0.02, 0.25, -0.05, -0.01, -0.22, 0.01]);
    near(mgTaskArithmetic(MG_DELTAS, 1), [1.2, 0.3, 0.06, 0.75, -0.15, -0.03, -0.66, 0.03]);
    near(mgTaskArithmetic(MG_DELTAS.slice(0, 1), 0.5), MG_DELTAS[0].map((x) => x / 2));
    // 底座加上平均的任务向量，就是三个模型权重的平均
    const base = [1, -2, 3, 0, 0.5, 4, -1, 2];
    const thetas = MG_DELTAS.map((d) => d.map((x, j) => base[j] + x));
    near(base.map((b, j) => b + avg[j]), base.map((_, j) => (thetas[0][j] + thetas[1][j] + thetas[2][j]) / 3));
    expect(() => mgTaskArithmetic([], 1)).toThrow('no task vectors');
    expect(() => mgTaskArithmetic([[1, 2], [1]], 1)).toThrow('task vectors of length 2 and 1');
  });

  it('trimming keeps the k = 50% largest magnitudes of each vector (4 of 8), and the lower index on a tie', () => {
    const tr = MG_DELTAS.map((d) => mgTrim(d, MG_K));
    expect(tr).toEqual([
      [0.5, 0.6, 0, 0, 0.3, 0, -0.4, 0],
      [0.4, -0.5, 0, 0.7, 0.25, 0, 0, 0],
      [0.3, 0.2, 0, 0, -0.7, 0, -0.36, 0],
    ]);
    expect(mgTrim([0.1, -0.3, 0.3, 0.2], 0.5)).toEqual([0, -0.3, 0.3, 0]);
    expect(mgTrim([0.2, -0.2, 0.2, 0.1], 0.5)).toEqual([0.2, -0.2, 0, 0]);
    // k 也是参数：20% 的 8 个是 ⌊1.6 + 0.5⌋ = 2 个，100% 原样留下
    expect(mgTrim(MG_DELTAS[0], 0.2)).toEqual([0.5, 0.6, 0, 0, 0, 0, 0, 0]);
    expect(mgTrim(MG_DELTAS[1], 0.3)).toEqual([0, -0.5, 0, 0.7, 0, 0, 0, 0]);
    expect(mgTrim(MG_DELTAS[2], 1)).toEqual([...MG_DELTAS[2]]);
    expect(mgTrim([1, 2, 3], 1 / 3)).toEqual([0, 0, 3]);
    // 每个向量各自排：两个向量的大小差很多时，放在一起排第二个一个值都留不下
    expect(mgTies([[10, 9, 8, 7], [0.4, 0.3, 0.2, 0.1]], 0.5, 1).merged.map((x) => x.toFixed(3))).toEqual(['5.200', '4.650', '0.000', '0.000']);
    for (const k of [0, -0.5, 1.5, Number.NaN]) expect(() => mgTrim([1, 2], k)).toThrow(`k = ${k} must be in (0, 1]`);
    expect(() => mgTrim([1, 2, 3, 4, 5, 6, 7, 8], 0.05)).toThrow('k = 0.05 keeps no value of 8');
  });

  it('the sign of each dimension is the sign of the sum of the trimmed values, not a vote', () => {
    const { sign } = mgTies(MG_DELTAS, MG_K, MG_LAMBDA_TIES);
    expect(sign).toEqual([1, 1, 0, 1, -1, 0, -1, 0]);
    // 第 5 维：0.3、0.25 两个正的，−0.7 一个负的，按票数是正号，按总量是负号
    expect(mgElect([[0.3], [0.25], [-0.7]])).toEqual([-1]);
    expect(mgElect([[0.3], [-0.3]])).toEqual([0]);
    expect(mgElect([[0.2, -0.1, 0]])).toEqual([1, -1, 0]);
    expect(mgSign(-0)).toBe(0);
  });

  it('the disjoint merge averages only the non-zero values that agree with the sign, then multiplies by lambda', () => {
    const tr = MG_DELTAS.map((d) => mgTrim(d, MG_K));
    const sign = mgElect(tr);
    near(mgDisjoint(tr, sign, 1), [0.4, 0.4, 0, 0.7, -0.7, 0, -0.38, 0]);
    // 第 4 维只有 Δ₂ 的 0.7 非零：不把两个 0 算进平均（算进去就是 0.7 / 3）
    expect(mgDisjoint([[0], [0.7], [0]], [1], 1)).toEqual([0.7]);
    near(mgDisjoint(tr, sign, 0.5), [0.2, 0.2, 0, 0.35, -0.35, 0, -0.19, 0]);
    expect(mgDisjoint([[0.3], [-0.3]], [0], 1)).toEqual([0]);
    expect(() => mgDisjoint(tr, [1, 1], 1)).toThrow('2 signs for vectors of length 8');
    // 只有一个向量、k = 100%、λ = 1 时，TIES 就是这个向量
    for (const d of MG_DELTAS) expect(mgTies([d], 1, 1).merged).toEqual([...d]);
  });

  it('DARE draws its masks from one mulberry32, keeps a value when the draw is not below p, and multiplies the rest by 1/(1 - p)', () => {
    const masks = mgDareMasks(3, 8, MG_P, MG_SEED);
    expect(masks.map((m) => m.map((k) => (k ? '1' : '0')).join(''))).toEqual(['01011010', '10101001', '10001011']);
    expect(mgDare(MG_DELTAS[0], masks[0], MG_P)).toEqual([0, 1.2, 0, 0.06, 0.6, 0, -0.8, 0]);
    expect(mgDareMasks(2, 8, 0, 1).flat().every(Boolean)).toBe(true);
    expect(mgDare([0.5, -0.25], [true, true], 0)).toEqual([0.5, -0.25]);
    expect(mgDare([0.5, -0.25], [true, false], 0.75)).toEqual([2, 0]);
    // 种子也是参数：种子 1 的掩码不一样
    expect(mgDareMasks(1, 8, MG_P, 1)[0].map((k) => (k ? '1' : '0')).join('')).not.toBe('01011010');
    // 很多个种子上的平均接近原来的增量（期望不变）
    const sum = MG_DELTAS[1].map(() => 0);
    for (let s = 1; s <= 4000; s++) mgDare(MG_DELTAS[1], mgDareMasks(1, 8, 0.9, s)[0], 0.9).forEach((x, j) => (sum[j] += x / 4000));
    sum.forEach((x, j) => expect(Math.abs(x - MG_DELTAS[1][j]), `#${j}`).toBeLessThan(0.1));
    for (const p of [1, -0.1, 1.5, Number.NaN]) {
      expect(() => mgDareMasks(1, 2, p, 1)).toThrow(`p = ${p} must be in [0, 1)`);
      expect(() => mgDare([1, 2], [true, true], p)).toThrow(`p = ${p} must be in [0, 1)`);
    }
    expect(() => mgDare([1, 2], [true], 0.5)).toThrow('a mask of 1 for a vector of length 2');
  });

  it('6 dimensions have both signs before trimming and 2 after; the figure numbers and norms', () => {
    const f = mgFigure();
    expect(f.conflictsRaw).toEqual([1, 2, 4, 5, 6, 7]);
    expect(f.conflictsTrim).toEqual([1, 4]);
    expect(mgConflicts([[0.1, 0], [0.2, -0.1], [0, 0.3]])).toEqual([1]);
    near(f.dare, [0.7 / 1.5, 0.4, -0.02, 0.02, -0.1, 0, -0.76 / 1.5, 0]);
    expect(f.avg.map(mgFmt)).toEqual(['0.40', '0.10', '0.02', '0.25', '−0.05', '−0.01', '−0.22', '0.01']);
    expect(f.ties.map(mgFmt)).toEqual(['0.40', '0.40', '0', '0.70', '−0.70', '0', '−0.38', '0']);
    expect(f.dare.map(mgFmt)).toEqual(['0.47', '0.40', '−0.02', '0.02', '−0.10', '0', '−0.51', '0']);
    expect([f.avg, f.ties, f.dare].map((x) => mgNorm(x).toFixed(2))).toEqual(['0.53', '1.20', '0.80']);
    // 读数离进位的中点远，格子里也没有写成 0.00 的数
    for (const x of [...f.avg, ...f.ties, ...f.dare, ...f.dared.flat(), ...MG_DELTAS.flat(), mgNorm(f.avg), mgNorm(f.ties), mgNorm(f.dare)]) {
      const frac = (Math.abs(x) * 100) % 1;
      expect(Math.abs(frac - 0.5), String(x)).toBeGreaterThan(1e-3);
      if (x !== 0) expect(mgFmt(x)).not.toMatch(/^−?0\.00$/);
    }
    expect(mgFmt(-0.4)).toBe('−0.40');
    expect(mgFmt(0)).toBe('0');
  });
});

describe('the stepper', () => {
  it('has six steps and renders one figure per step; a step out of range throws; no comment nodes', () => {
    expect(MG_STEPS.map((s) => s.title)).toEqual(['任务向量', '任务算术', 'TIES 修剪', 'TIES 选符号', 'TIES 合并', 'DARE']);
    const html = renderToStaticMarkup(<MergeStepper />);
    expect(html).toContain('class="mgx" data-step="0"');
    for (const s of [-1, 6, 1.5]) expect(() => render(s)).toThrow(`step ${s} out of range`);
    for (let s = 0; s < 6; s++) expect(render(s), `step ${s}`).not.toContain('<!--');
  });

  it('the cells sit in eight columns 42 apart and three rows 26 apart; signs and the merged row below', () => {
    expect([mgxX(0), mgxX(7), mgxY(0), mgxY(2)]).toEqual([50, 344, 20, 72]);
    expect(() => mgxX(8)).toThrow('column 8 out of range');
    expect(() => mgxY(3)).toThrow('row 3 out of range');
    const h = render(0);
    // Δ₂ 的第 4 维（0.70）在 x = 176、y = 46；行倒过来或列错开时这两条失败
    expect(row(h, 1)[3]).toMatchObject({ x: 176, y: 46, text: '0.70' });
    expect(row(h, 2)[4]).toMatchObject({ x: 218, y: 72, text: '−0.70' });
    // 24 个格子每个都在自己的列和行，大小一样，字在格子正中、基线在格子里 15 处
    for (let t = 0; t < 3; t++) {
      const r = row(h, t);
      expect(r.map((c) => c.j), `row ${t}`).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
      r.forEach((c, j) => {
        expect(c, `Δ${t + 1} column ${j + 1}`).toMatchObject({ x: mgxX(j), y: mgxY(t), w: MGX.CELL_W, h: MGX.CELL_H, tx: mgxX(j) + MGX.CELL_W / 2, ty: mgxY(t) + 15 });
      });
    }
    // 名字、列号、「符号」和「合并」各在自己的位置，且只在该出现的步里出现
    const f = mgFigure();
    for (let s = 0; s < 6; s++) {
      const hs = render(s);
      const nm = names(hs);
      const rows = nm.filter((n) => /^Δ/.test(n.text));
      expect(rows, `step ${s + 1} names`).toEqual([0, 1, 2].map((t) => ({ x: MGX.NAME_X, y: mgxY(t) + 15, text: `Δ${'₁₂₃'[t]}` })));
      expect(nm.filter((n) => n.text === '符号'), `step ${s + 1} 符号`).toEqual(s === 3 || s === 4 ? [{ x: MGX.NAME_X, y: MGX.SIGN_Y + 13, text: '符号' }] : []);
      expect(nm.filter((n) => n.text === '合并'), `step ${s + 1} 合并`).toEqual(s === 1 || s === 4 || s === 5 ? [{ x: MGX.NAME_X, y: MGX.MERGE_Y + 15, text: '合并' }] : []);
      expect(nm.length, `step ${s + 1} name count`).toBe(3 + (s === 3 || s === 4 ? 1 : 0) + (s === 1 || s === 4 || s === 5 ? 1 : 0));
      expect(heads(hs), `step ${s + 1} heads`).toEqual(Array.from({ length: 8 }, (_, j) => ({ x: mgxX(j) + MGX.CELL_W / 2, y: MGX.HEAD_Y, text: String(j + 1) })));
      // 变暗的字正好是被修剪（第 3 到 5 步）、和选出的符号相反（第 4、5 步）或被丢掉（第 6 步）的格子，别的步没有
      const dim = [0, 1, 2].map((t) => row(hs, t).map((c) => (c.tcls === 'mgx__v mgx__v--dim' ? 'd' : c.tcls === 'mgx__v' ? 'n' : '?')).join(''));
      const cutOf = (t: number) => (s >= 2 && s <= 4 ? f.trimmed[t].map((x, j) => x === 0 || (s >= 3 && Math.sign(x) !== f.sign[j])) : s === 5 ? f.masks[t].map((k) => !k) : Array(8).fill(false));
      expect(dim, `step ${s + 1} dim`).toEqual([0, 1, 2].map((t) => cutOf(t).map((c: boolean) => (c ? 'd' : 'n')).join('')));
      // 合并一行和符号一行只在该有的步里有
      expect(strip(hs, 'mgx__merged').length, `step ${s + 1} merged cells`).toBe(s in mergedAt(f) ? 8 : 0);
      expect(strip(hs, 'mgx__signs').length, `step ${s + 1} sign cells`).toBe(s === 3 || s === 4 ? 8 : 0);
    }
    expect(MGX.SIGN_Y).toBeGreaterThan(mgxY(2) + MGX.CELL_H);
    expect(MGX.MERGE_Y).toBeGreaterThan(MGX.SIGN_Y + MGX.SIGN_H);
    expect(MGX.MERGE_Y + MGX.CELL_H).toBeLessThanOrEqual(MGX.H);
    expect(mgxX(7) + MGX.CELL_W).toBeLessThanOrEqual(MGX.W);
    // 合并一行和符号一行在各自的列和行，颜色跟数的正负一致
    for (const [idx, vals] of Object.entries(mergedAt(f))) {
      const c = strip(render(Number(idx)), 'mgx__merged');
      expect(c.map((x) => x.text), `step ${Number(idx) + 1} numbers`).toEqual(vals.map(mgFmt));
      c.forEach((cell, j) => {
        expect(cell, `step ${Number(idx) + 1} column ${j + 1}`).toEqual({
          cls: `mgx__cell ${toneOf(vals[j])}`, x: mgxX(j), y: MGX.MERGE_Y, w: MGX.CELL_W, h: MGX.CELL_H,
          tcls: 'mgx__v', tx: mgxX(j) + MGX.CELL_W / 2, ty: MGX.MERGE_Y + 15, text: mgFmt(vals[j]),
        });
      });
    }
    // 三种合并的颜色各是什么（读法：p 正，n 负，z 零）
    const tones = (vals: number[]) => vals.map((x) => (x > 0 ? 'p' : x < 0 ? 'n' : 'z')).join('');
    expect([f.avg, f.ties, f.dare].map(tones)).toEqual(['ppppnnnp', 'ppzpnznz', 'ppnpnznz']);
    for (const idx of [3, 4]) {
      const c = strip(render(idx), 'mgx__signs');
      c.forEach((cell, j) => {
        expect(cell, `step ${idx + 1} sign ${j + 1}`).toEqual({
          cls: `mgx__sign mgx__sign--${f.sign[j] > 0 ? 'pos' : f.sign[j] < 0 ? 'neg' : 'zero'}`, x: mgxX(j), y: MGX.SIGN_Y, w: MGX.CELL_W, h: MGX.SIGN_H,
          tcls: 'mgx__v', tx: mgxX(j) + MGX.CELL_W / 2, ty: MGX.SIGN_Y + 13, text: f.sign[j] > 0 ? '+' : f.sign[j] < 0 ? '−' : '0',
        });
      });
    }
    // 第 1 步的任务向量格子的颜色跟数的正负一致；第 6 步留下的格子是放大后的数的颜色
    for (let t = 0; t < 3; t++) {
      expect(row(render(0), t).map((c) => c.cls), `row ${t}`).toEqual(MG_DELTAS[t].map((x) => `mgx__cell ${toneOf(x)}`));
      expect(row(render(5), t).map((c) => c.cls), `dare row ${t}`).toEqual(f.masks[t].map((k, j) => (k ? `mgx__cell ${toneOf(f.dared[t][j])}` : 'mgx__cell mgx__cell--cut')));
    }
  });

  it('step 1 shows the three task vectors, positive in the accent and negative in purple, with the 6 conflicting columns marked', () => {
    const h = render(0);
    for (let t = 0; t < 3; t++) expect(texts(h, t), `row ${t}`).toEqual(MG_DELTAS[t].map(mgFmt));
    expect(looks(h, 0) + looks(h, 1) + looks(h, 2)).toBe('f'.repeat(24));
    expect(row(h, 0).map((c) => c.cls.split(' ')[1])).toEqual(['mgx__cell--pos', 'mgx__cell--pos', 'mgx__cell--pos', 'mgx__cell--pos', 'mgx__cell--pos', 'mgx__cell--neg', 'mgx__cell--neg', 'mgx__cell--pos']);
    expect([...h.matchAll(/class="mgx__col mgx__col--x"[^>]*>(\d)</g)].map((m) => m[1])).toEqual(['2', '3', '5', '6', '7', '8']);
    expect(count(h, 'data-hl="tv"')).toBe(1 + 1);
    expect(count(h, 'data-hl=')).toBe(2);
    expect(merged(h)).toEqual([]);
    expect(v(h, 'conflict')).toBe('6\u00a0维（第 2、3、5、6、7、8\u00a0维）');
  });

  it('step 2 adds the average (task arithmetic with lambda = 1/3) as the merged row', () => {
    const h = render(1);
    expect(merged(h)).toEqual(['0.40', '0.10', '0.02', '0.25', '−0.05', '−0.01', '−0.22', '0.01']);
    expect(count(h, 'class="mgx__merged" data-hl="ta"')).toBe(1);
    expect(count(h, 'data-hl="ta"')).toBe(1 + 1);
    expect(count(h, 'mgx__col--x')).toBe(0);
    expect(h).toContain(`y="${MGX.MERGE_Y}"`);
    expect(v(h, 'norm')).toBe('0.53');
  });

  it('step 3 trims: 4 of each vector stay, the rest are dashed, 2 conflicting columns remain', () => {
    const h = render(2);
    expect([0, 1, 2].map((t) => looks(h, t))).toEqual(['ffccfcfc', 'ffcffccc', 'ffccfcfc']);
    // 修剪掉的格子还写原来的数，字是灰的
    expect(texts(h, 1)[6]).toBe('0.10');
    expect(row(h, 1)[6].cls).toBe('mgx__cell mgx__cell--cut');
    expect(count(h, 'class="mgx__kept" data-hl="trim"')).toBe(3);
    expect(count(h, 'data-hl="trim"')).toBe(3 + 1);
    // 留下的 12 个格子都在挂了 trim 的组里
    const kept = h.split('class="mgx__kept" data-hl="trim"').slice(1).map((s) => count(s.split('</g></g>')[0] + '</g>', 'mgx__c--full'));
    expect(kept.reduce((a, b) => a + b, 0)).toBe(12);
    expect([...h.matchAll(/class="mgx__col mgx__col--x"[^>]*>(\d)</g)].map((m) => m[1])).toEqual(['2', '5']);
    expect(merged(h)).toEqual([]);
    expect(v(h, 'kept')).toBe('4 / 8\u00a0个');
    expect(h).toContain('，修剪以后符号不一致的 2\u00a0维（第 2、5\u00a0维）');
  });

  it('step 4 elects the signs and marks the three values against them (Δ₂ in column 2, Δ₁ and Δ₂ in column 5)', () => {
    const h = render(3);
    expect([0, 1, 2].map((t) => looks(h, t))).toEqual(['ffccacfc', 'facfaccc', 'ffccfcfc']);
    expect(row(h, 1)[1].cls).toBe('mgx__cell mgx__cell--against');
    const signs = h.split('class="mgx__signs" data-hl="elect"')[1].split('</g></g>')[0];
    expect([...signs.matchAll(/class="mgx__v"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['+', '+', '0', '+', '−', '0', '−', '0']);
    expect([...signs.matchAll(/mgx__sign--(pos|neg|zero)/g)].map((m) => m[1][0]).join('')).toBe('ppzpnznz');
    expect(count(h, 'data-hl="elect"')).toBe(1 + 1);
    expect(merged(h)).toEqual([]);
    expect(count(h, 'mgx__col--x')).toBe(0);
    expect(v(h, 'sign')).toBe('+ + 0 + − 0 − 0');
  });

  it('step 5 merges: the disjoint mean of the agreeing values, lambda = 1', () => {
    const h = render(4);
    expect([0, 1, 2].map((t) => looks(h, t))).toEqual(['ffccacfc', 'facfaccc', 'ffccfcfc']);
    expect(merged(h)).toEqual(['0.40', '0.40', '0', '0.70', '−0.70', '0', '−0.38', '0']);
    expect(count(h, 'class="mgx__merged" data-hl="disjoint"')).toBe(1);
    expect(count(h, 'data-hl="disjoint"')).toBe(1 + 1);
    expect(count(h, 'data-hl="elect"')).toBe(1);
    expect(v(h, 'norm')).toBe('1.20');
    expect(h).toContain('，平均是 0.53');
    // 结果是 0 的格子不上色
    expect(count(h.split('class="mgx__merged"')[1], 'mgx__cell--zero')).toBe(3);
  });

  it('step 6 drops with the seed-8 masks, doubles what is left and averages', () => {
    const h = render(5);
    expect([0, 1, 2].map((t) => looks(h, t))).toEqual(['cfcffcfc', 'fcfcfccf', 'fcccfcff']);
    expect(texts(h, 0)).toEqual(['0.50', '1.20', '0.06', '0.06', '0.60', '−0.03', '−0.80', '0.03']);
    expect(texts(h, 1)[3]).toBe('0.70');
    expect(row(h, 1)[3].look).toBe('cut');
    expect(merged(h)).toEqual(['0.47', '0.40', '−0.02', '0.02', '−0.10', '0', '−0.51', '0']);
    expect(count(h, 'class="mgx__merged" data-hl="dare"')).toBe(1);
    expect(count(h, 'data-hl="dare"')).toBe(1 + 1);
    expect(count(h, 'mgx__signs')).toBe(0);
    expect(v(h, 'norm')).toBe('0.80');
    expect(h).toContain('，平均是 0.53；留下 4、4、4\u00a0个');
  });

  it('the captions are built from the same numbers as the figure', () => {
    const caps = MG_STEPS.map((s) => s.caption);
    expect(caps[0]).toContain('有 6 维三个向量的符号不全一样');
    expect(caps[1]).toContain('这里 λ = 1/3，就是三个模型权重的平均。');
    expect(caps[1]).toContain('只剩 0.10；第 4 维只有 Δ₂ 动得多（0.70），平均以后只剩 0.25；第 5 维只剩 −0.05。');
    expect(caps[2]).toContain('k = 50%（这里 4 个，论文不用验证集时取 20%）');
    expect(caps[2]).toContain('丢掉的值绝对值都不超过 0.10；修剪以后，符号不一致的只剩第 2、第 5 维。');
    expect(caps[3]).toContain('第 5 维两个是正的（0.30、0.25），一个是 −0.70，和是 −0.15，选负号');
    expect(caps[4]).toContain('结果是 0.70；第 5 维是 −0.70；第 2 维是 0.60 和 0.20 的平均 0.40。');
    expect(caps[5]).toContain('以概率 p = 0.5 丢掉（固定种子 8 的掩码，这次每个向量都留下 4 个），留下的乘上 1/(1 − p) = 2');
    expect(caps[5]).toContain('结果只剩 0.02。');
    expect(MG_LAMBDA_TIES).toBe(1);
  });
});
