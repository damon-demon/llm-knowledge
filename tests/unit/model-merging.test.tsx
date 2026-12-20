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
/** 第 t 行（0 到 2）各格的样子和数，按列排 */
function row(html: string, t: number) {
  return [...html.matchAll(new RegExp(`class="mgx__c mgx__c--(full|cut|against)" data-t="${t}" data-j="(\\d)"><rect class="([^"]*)" x="(\\d+)" y="(\\d+)"[^>]*></rect><text[^>]*>([^<]*)<`, 'g'))]
    .map((m) => ({ j: Number(m[2]), look: m[1], cls: m[3], x: Number(m[4]), y: Number(m[5]), text: m[6] }))
    .sort((a, b) => a.j - b.j);
}
const looks = (html: string, t: number) => row(html, t).map((c) => c.look[0]).join('');
const texts = (html: string, t: number) => row(html, t).map((c) => c.text);
/** 下面「合并」一行的 8 个数 */
const merged = (html: string) => {
  const g = html.split('class="mgx__merged"')[1];
  return g ? [...g.split('</g></g>')[0].matchAll(/class="mgx__v"[^>]*>([^<]*)</g)].map((m) => m[1]) : [];
};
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
    expect(MGX.SIGN_Y).toBeGreaterThan(mgxY(2) + MGX.CELL_H);
    expect(MGX.MERGE_Y).toBeGreaterThan(MGX.SIGN_Y + MGX.SIGN_H);
    expect(MGX.MERGE_Y + MGX.CELL_H).toBeLessThanOrEqual(MGX.H);
    expect(mgxX(7) + MGX.CELL_W).toBeLessThanOrEqual(MGX.W);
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
    expect(v(h, 'conflict')).toBe('6 维（第 2、3、5、6、7、8 维）');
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
    expect(v(h, 'kept')).toBe('4 / 8 个');
    expect(h).toContain('，修剪以后符号不一致的 2\u00a0维（第 2、5 维）');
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
    expect(caps[2]).toContain('k = 50%（这里 4 个，论文默认 20%）');
    expect(caps[2]).toContain('丢掉的值绝对值都不超过 0.10；修剪以后，符号不一致的只剩第 2、第 5 维。');
    expect(caps[3]).toContain('第 5 维两个是正的（0.30、0.25），一个是 −0.70，和是 −0.15，选负号');
    expect(caps[4]).toContain('结果是 0.70；第 5 维是 −0.70；第 2 维是 0.60 和 0.20 的平均 0.40。');
    expect(caps[5]).toContain('以概率 p = 0.5 丢掉（固定种子 8 的掩码，这次每个向量都留下 4 个），留下的乘上 1/(1 − p) = 2');
    expect(caps[5]).toContain('结果只剩 0.02。');
    expect(MG_LAMBDA_TIES).toBe(1);
  });
});
