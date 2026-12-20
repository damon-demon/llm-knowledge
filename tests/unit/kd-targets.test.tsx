import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import KdTargetPanel from '../../src/components/viz/KdTargetPanel';
import {
  KD_K,
  KD_KINDS,
  KD_NAMES,
  KD_TABLE_K,
  KD_TEACHER,
  KD_TOKENS,
  KD_VOCAB,
  KD_Y,
  KDP,
  kdFmt,
  kdFmtBytes,
  kdFullBytes,
  kdGrad,
  kdGradAtTeacher,
  kdKept,
  kdLoss,
  kdpBar,
  kdPanel,
  kdpX,
  kdRestMass,
  kdSoftmax,
  kdStorageBytes,
  kdStorageCell,
  kdTarget,
  kdTopK,
  type KdKind,
} from '../../src/lib/kd-targets';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const text = (html: string) => html.replace(/<[^>]+>/g, '');
const sum = (v: number[]) => v.reduce((a, b) => a + b, 0);
const close = (a: number[], b: number[], tol: number) => a.every((x, i) => Math.abs(x - b[i]) <= tol);
/** 一个 <g class="…"> 里的 rect 个数 */
const rects = (html: string, cls: string) => {
  const m = html.match(new RegExp(`<g class="${cls}"[^>]*>(.*?)</g>`));
  return m ? count(m[1], /<rect /g) : 0;
};

describe('the toy teacher and the four targets', () => {
  it('the teacher puts 0.25 on the data token 热 and 0.77 on its top three', () => {
    expect(KD_TOKENS).toHaveLength(10);
    expect(Math.abs(sum(KD_TEACHER) - 1)).toBeLessThan(1e-12);
    expect([...KD_TEACHER].sort((a, b) => b - a)).toEqual(KD_TEACHER);
    expect(KD_TOKENS[KD_Y]).toBe('热');
    expect(KD_TEACHER[KD_Y]).toBe(0.25);
    expect(KD_K).toBe(3);
    expect(kdTopK(KD_TEACHER, 3)).toEqual([0, 1, 2]);
    expect(kdKept(KD_TEACHER, 3)).toBeCloseTo(0.77, 12);
    expect(() => kdTopK(KD_TEACHER, 0)).toThrow();
    expect(() => kdTopK(KD_TEACHER, 11)).toThrow();
    expect(() => kdTopK(KD_TEACHER, 2.5)).toThrow();
    // 概率相同时下标小的在前
    expect(kdTopK([0.3, 0.4, 0.3], 2)).toEqual([1, 0]);
    expect(kdTopK([0.3, 0.4, 0.3], 3)).toEqual([1, 0, 2]);
  });

  it('one-hot is the data token, the full target is the teacher, renormalising divides the top three by 0.77, the bucket keeps them and adds 0.23', () => {
    expect(kdTarget('hard')).toEqual([0, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
    expect(kdTarget('soft')).toEqual(KD_TEACHER);
    const r = kdTarget('renorm');
    expect(r.slice(0, 3).map((x) => x.toFixed(4))).toEqual(['0.5195', '0.3247', '0.1558']);
    expect(r.slice(3)).toEqual([0, 0, 0, 0, 0, 0, 0]);
    expect(Math.abs(sum(r) - 1)).toBeLessThan(1e-12);
    expect(kdTarget('rest')).toEqual([0.4, 0.25, 0.12, 0, 0, 0, 0, 0, 0, 0]);
    expect(kdRestMass('rest')).toBeCloseTo(0.23, 12);
    for (const kind of ['hard', 'soft', 'renorm'] as const) expect(kdRestMass(kind)).toBe(0);
    // K 等于词表大小时两种 top-K 都等于完整的老师分布
    expect(close(kdTarget('renorm', KD_TEACHER, 10), KD_TEACHER, 1e-15)).toBe(true);
    expect(kdTarget('rest', KD_TEACHER, 10)).toEqual(KD_TEACHER);
    expect(kdRestMass('rest', KD_TEACHER, 10)).toBeCloseTo(0, 12);
  });

  it('each loss is zero where its target is reached, and its gradient matches central differences', () => {
    const z = [0.3, -0.2, 0.8, 0.1, -1, 0.5, 0, 0.2, -0.4, 0.9];
    const h = 1e-5;
    for (const kind of KD_KINDS) {
      const fd = z.map((_, i) => {
        const a = [...z];
        const b = [...z];
        a[i] += h;
        b[i] -= h;
        return (kdLoss(kind, a) - kdLoss(kind, b)) / (2 * h);
      });
      // 中心差分的截断误差约 h²，舍入误差约 1e-16 / h：1e-8 比两者都大
      expect(close(kdGrad(kind, z), fd, 1e-8), kind).toBe(true);
    }
    const atTeacher = KD_TEACHER.map(Math.log);
    expect(kdLoss('soft', atTeacher)).toBeCloseTo(0, 12);
    expect(kdLoss('rest', atTeacher)).toBeCloseTo(0, 12);
    // 归一化以后的目标不是老师：学生等于老师时还有 −log 0.77 的损失
    expect(kdLoss('renorm', atTeacher)).toBeCloseTo(-Math.log(0.77), 12);
    expect(kdLoss('hard', atTeacher)).toBeCloseTo(-Math.log(0.25), 12);
  });

  it('when the student equals the teacher, one-hot and renormalising still push, the full target and the bucket do not', () => {
    const atTeacher = KD_TEACHER.map(Math.log);
    // one-hot：p_S − e_y；归一化：前 3 个往上推、尾部往 0 压
    expect(close(kdGrad('hard', atTeacher), KD_TEACHER.map((p, i) => p - (i === KD_Y ? 1 : 0)), 1e-15)).toBe(true);
    const g = kdGrad('renorm', atTeacher);
    expect(g.slice(0, 3).every((x) => x < 0)).toBe(true);
    expect(close(g.slice(3), KD_TEACHER.slice(3), 1e-15)).toBe(true);
    expect(close(kdGrad('rest', atTeacher), Array(10).fill(0), 1e-15)).toBe(true);
    expect(kdGradAtTeacher('hard')).toBeCloseTo(1.5, 12);
    expect(kdGradAtTeacher('soft')).toBeCloseTo(0, 12);
    expect(kdGradAtTeacher('renorm')).toBeCloseTo(2 * (1 - 0.77), 12);
    expect(kdGradAtTeacher('rest')).toBeCloseTo(0, 12);
    // 桶里的梯度按 p_S 的比例分：学生的尾部质量是老师的两倍（0.46）时，每个尾部 token 的梯度是它自己概率的一半
    const zS = KD_TEACHER.map((p, i) => Math.log(i < 3 ? (p * 0.54) / 0.77 : 2 * p));
    const pS = kdSoftmax(zS);
    const gr = kdGrad('rest', zS);
    for (let i = 3; i < 10; i++) expect(gr[i] / pS[i]).toBeCloseTo(0.5, 12);
  });

  it('the storage: 64 indices of 4 bytes and 64 probabilities of 2 bytes against a 250k vocabulary of 2-byte probabilities', () => {
    expect([KD_VOCAB, KD_TABLE_K]).toEqual([250_000, 64]);
    expect(kdStorageBytes(1, 64)).toBe(384);
    expect(kdStorageBytes(1, 100)).toBe(600); // k 真的被用到（不是写死的 64）
    expect(kdStorageBytes(1e12, 64, 4, 2)).toBe(3.84e14);
    expect(kdStorageBytes(1, 64, 0, 2)).toBe(128);
    expect(kdFullBytes(1)).toBe(500_000);
    expect(kdFullBytes(1, 250_000, 4)).toBe(1_000_000);
    expect(kdFullBytes(1, 1000)).toBe(2000); // vocab 真的被用到
    expect([kdFmtBytes(384), kdFmtBytes(500_000), kdFmtBytes(1_000_000)]).toEqual(['384 B', '500 KB', '1 MB']);
    expect(KD_KINDS.map(kdStorageCell)).toEqual(['0（就是数据）', '500 KB', '384 B', '384 B']);
    expect([kdFmt(1.5), kdFmt(0.46000000000000003), kdFmt(1e-17)]).toEqual(['1.5', '0.46', '0']);
  });

  it('the bars fit the board', () => {
    expect(kdpX(0)).toBeGreaterThan(KDP.X0);
    expect(kdpX(10) + KDP.BAR).toBeLessThanOrEqual(KDP.W - 4);
    expect(kdpBar(1)).toEqual({ y: KDP.TOP, h: KDP.PH });
    expect(kdpBar(0)).toEqual({ y: KDP.TOP + KDP.PH, h: 0 });
    expect(kdpBar(0.25)).toEqual({ y: 71, h: 21 });
    // token 的字（9px）的底边在基线下 3 以内，图底的说明（8px）的顶边在它的基线上 8 以内
    expect(KDP.LABEL_Y + 3).toBeLessThan(KDP.H - 3 - 8);
    expect(() => kdpBar(-0.1)).toThrow();
    expect(() => kdpBar(1.1)).toThrow();
    expect(() => kdpX(11)).toThrow();
    expect(() => kdpX(-1)).toThrow();
    expect(() => kdpX(1.5)).toThrow();
  });
});

describe('KdTargetPanel', () => {
  const render = (kind: KdKind) => renderToStaticMarkup(<KdTargetPanel kind={kind} />);

  it('draws the teacher dashed in every panel and the target of its own kind in the accent colour', () => {
    const want = { hard: 1, soft: 10, renorm: 3, rest: 4 } as const;
    for (const kind of KD_KINDS) {
      const html = render(kind);
      expect(html, kind).toContain(`data-kdp="${kind}"`);
      expect(rects(html, 'kdp__teacher'), kind).toBe(10);
      expect(rects(html, `kdp__target" data-hl="${kind}`), kind).toBe(want[kind]);
      expect(count(html, /class="kdp__tok"/g), kind).toBe(kind === 'rest' ? 11 : 10);
      expect(html, kind).not.toContain('<!-- -->');
    }
    // 每一根条画在自己的槽里、按自己的概率
    const bar = (i: number, p: number) => `<rect x="${kdpX(i)}" y="${kdpBar(p).y}" width="${KDP.BAR}" height="${kdpBar(p).h}"></rect>`;
    expect(render('hard')).toContain(`<g class="kdp__target" data-hl="hard">${bar(1, 1)}</g>`);
    expect(render('soft')).toContain(`<g class="kdp__target" data-hl="soft">${KD_TEACHER.map((p, i) => bar(i, p)).join('')}</g>`);
    const r = kdTarget('renorm');
    expect(render('renorm')).toContain(`<g class="kdp__target" data-hl="renorm">${[0, 1, 2].map((i) => bar(i, r[i])).join('')}</g>`);
    const rest = kdPanel('rest').rest;
    expect(render('rest')).toContain(
      `<g class="kdp__target" data-hl="rest">${[0, 1, 2].map((i) => bar(i, KD_TEACHER[i])).join('')}<rect class="kdp__rest" x="${kdpX(10)}" y="${kdpBar(rest).y}" width="${KDP.BAR}" height="${kdpBar(rest).h}"></rect></g>`,
    );
    for (const kind of KD_KINDS) expect(render(kind), kind).toContain(`<g class="kdp__teacher">${KD_TEACHER.map((p, i) => bar(i, p)).join('')}</g>`);
    // token 的字在各自的槽的正中，「其余」只在 rest 的第 11 个槽
    const toks = (html: string) => [...html.matchAll(/<text class="kdp__tok" x="([^"]+)"[^>]*>([^<]*)<\/text>/g)].map((m) => [Number(m[1]), m[2]]);
    expect(toks(render('hard'))).toEqual(KD_TOKENS.map((t, i) => [kdpX(i) + KDP.BAR / 2, t]));
    expect(toks(render('rest')).at(-1)).toEqual([kdpX(10) + KDP.BAR / 2, '其余']);
    for (const kind of KD_KINDS) expect(text(render(kind)), kind).toContain('上文「今天天气很」，数据里下一个是「热」，K = 3');
  });

  it('the readouts: probabilities to store and the gradient when the student equals the teacher', () => {
    const want = {
      hard: ['要存的概率：0 个（只要数据里的 token）', '学生等于老师时的梯度：1.5'],
      soft: ['要存的概率：10 个（整个词表）', '学生等于老师时的梯度：0'],
      renorm: ['要存的概率：3 个（前 3 个）', '学生等于老师时的梯度：0.46'],
      rest: ['要存的概率：3 个（前 3 个，其余由 1 减出）', '学生等于老师时的梯度：0'],
    } as const;
    for (const kind of KD_KINDS) {
      const html = render(kind);
      const rows = [...html.matchAll(/<p class="kdp__row"[^>]*>(.*?)<\/p>/g)].map((m) => text(m[1]));
      expect(rows, kind).toEqual(want[kind]);
      expect(count(html, /<p class="kdp__row" data-hl="store">/g), kind).toBe(1);
      expect(count(html, /<p class="kdp__row" data-hl="grad">/g), kind).toBe(1);
      expect(count(html, /data-hl=/g), kind).toBe(3);
    }
    expect(render('renorm')).toContain('<b data-v="grad">0.46</b>');
    expect(render('soft')).toContain('<b data-v="stored">10</b>');
  });

  it('the label for screen readers is built from the same numbers', () => {
    const label = (kind: KdKind) => render(kind).match(/aria-label="([^"]*)"/)![1];
    expect(label('hard')).toBe(`${KD_NAMES.hard}：热 1；要存 0 个概率，学生等于老师时的梯度 1.5`);
    expect(label('renorm')).toBe(`${KD_NAMES.renorm}：好 0.519、热 0.325、冷 0.156；要存 3 个概率，学生等于老师时的梯度 0.46`);
    expect(label('rest')).toBe(`${KD_NAMES.rest}：好 0.4、热 0.25、冷 0.12，其余 0.23；要存 3 个概率，学生等于老师时的梯度 0`);
    expect(label('soft')).toMatch(/^完整分布：好 0\.4、热 0\.25、.*美 0\.005；要存 10 个概率，学生等于老师时的梯度 0$/);
  });
});
