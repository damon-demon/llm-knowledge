import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import EpA2aStepper, { EA_ARIA, EA_STEPS, EpA2aFigure } from '../../src/components/viz/EpA2aStepper';
import {
  EA_CF,
  EA_E,
  EA_EPG,
  EA_FEAT,
  EA_G,
  EA_HIDDEN,
  EA_K,
  EA_LOGITS,
  EA_NBYTES,
  EA_ROUTE,
  EA_STEP_COUNT,
  EA_T,
  EA_TPG,
  EAX,
  eaCapacity,
  eaColSums,
  eaExpertLoads,
  eaF3,
  eaGpuOf,
  eaHomeOf,
  eaKiB,
  eaLocal,
  eaMatrix,
  eaReadouts,
  eaRoute,
  eaRowSums,
  eaSendCounts,
  eaShown,
  eaSoftmax,
  eaTranspose,
  eaWire,
  eaxBarX,
  eaxBarY,
  eaxMatX,
  eaxMatY,
  eaxSegs,
  eaxTokX,
} from '../../src/lib/ep-a2a';

/** 「~」写不断行的空格 */
const nb = (s: string) => s.replaceAll('~', '\u00a0');
const render = (step: number) => renderToStaticMarkup(<EpA2aFigure step={step} />);
const STEPS = [0, 1, 2, 3, 4, 5, 6] as const;
interface R {
  cls: string;
  x: number;
  y: number;
  w: number;
  h: number;
}
const rects = (html: string): R[] =>
  [...html.matchAll(/<rect class="([^"]+)" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)"/g)].map((m) => ({ cls: m[1], x: Number(m[2]), y: Number(m[3]), w: Number(m[4]), h: Number(m[5]) }));
/** 一组联动的图元（组里没有嵌套的 g） */
const group = (html: string, cls: string) => {
  const m = new RegExp(`<g class="${cls}" data-hl="([^"]+)">([\\s\\S]*?)</g>`).exec(html);
  return m ? { key: m[1], body: m[2] } : null;
};
const texts = (html: string, cls: string) => [...html.matchAll(new RegExp(`<text class="${cls}"[^>]*>([^<]*)</text>`, 'g'))].map((m) => m[1]);
/** 一种字的 [x, y, 内容]，按文档的顺序 */
const textsAt = (html: string, cls: string) =>
  [...html.matchAll(new RegExp(`<text class="${cls}" x="([^"]+)" y="([^"]+)"[^>]*>([^<]*)</text>`, 'g'))].map((m) => [Number(m[1]), Number(m[2]), m[3]] as const);
/** 每个格子和紧跟着它的字：[格子, 字的 x, 字的 y] */
const cellTexts = (html: string) =>
  [...html.matchAll(/<rect class="([^"]+)" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)" rx="2"><\/rect><text class="eax__ctext" x="([^"]+)" y="([^"]+)"/g)].map((m) => ({
    r: { cls: m[1], x: Number(m[2]), y: Number(m[3]), w: Number(m[4]), h: Number(m[5]) },
    tx: Number(m[6]),
    ty: Number(m[7]),
  }));
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const strip = (s: string) => s.replace(/<[^>]+>/g, '');
const geo = (r: R) => [r.x, r.y, r.w, r.h];

// 图里的路由、份数矩阵、每个 expert 的份数，按 EA_LOGITS 手算一遍写死（e 在 GPU ⌊e/2⌋，t 在 GPU ⌊t/4⌋）
const ROUTE = [[2, 0], [2, 4], [3, 1], [6, 3], [2, 7], [0, 3], [2, 5], [6, 0], [2, 6], [3, 2], [4, 0], [7, 2], [2, 1], [5, 6], [3, 4], [7, 2]];
const SEND = [
  [2, 4, 1, 1],
  [2, 3, 1, 2],
  [1, 4, 1, 2],
  [1, 3, 2, 2],
];
const LOADS = [4, 2, 9, 5, 3, 2, 4, 3];
const gpuOf = (e: number) => Math.floor(e / 2);
const homeOf = (t: number) => Math.floor(t / 4);
const MATS = ['none', 'none', 'dispatch', 'dispatch', 'combine', 'combine', 'bwd'] as const;
const ROWS = [['route'], ['route', 'permute'], ['route', 'permute', 'dispatch'], ['route', 'permute', 'dispatch', 'expert'], ['route', 'permute', 'dispatch', 'expert', 'combine'], ['route', 'permute', 'dispatch', 'expert', 'combine', 'unpermute'], ['route', 'permute', 'dispatch', 'expert', 'combine', 'unpermute', 'bwd']];
const READS: Record<string, string> = {
  copies: '32',
  perExpert: '4',
  perGpu: '8',
  send0: '2 / 4 / 1 / 1',
  send1: '2 / 3 / 1 / 2',
  send2: '1 / 4 / 1 / 2',
  send3: '1 / 3 / 2 / 2',
  local: '8',
  wire: '24',
  copyKiB: nb('14~KiB'),
  wireKiB: nb('336~KiB'),
  recvGpu: nb('GPU~1'),
  recvN: '11',
  recvKiB: nb('154~KiB'),
  recvMean: '6',
  experts: '4 / 2 / 9 / 5 / 3 / 2 / 4 / 3',
  gpus: '6 / 14 / 5 / 7',
  busyGpu: nb('GPU~1'),
  busyN: '14',
  ratio: '1.75',
  cap: '4',
  over: '6',
  backGpu: nb('GPU~1'),
  backN: '11',
  p1: '0.437',
  p2: '0.161',
  w1: '0.731',
  w2: '0.269',
  a2a: '4',
  wire4: '96',
  wire4KiB: nb('1,344~KiB'),
  perTok: nb('84~KiB'),
};
/** 每一行读数显示从第几步起 */
const ROW_TEXT: Record<string, string> = {
  route: nb('16~个 token 各选 2~个 expert，一共 32~份；8~个 expert 平均各 4~份，4~张卡平均各 8~份'),
  permute: nb('每张卡发给 GPU~0 / 1 / 2 / 3 的份数：GPU~0~2 / 4 / 1 / 1，GPU~1~2 / 3 / 1 / 2，GPU~2~1 / 4 / 1 / 2，GPU~3~1 / 3 / 2 / 2'),
  dispatch: nb('dispatch：对角线上的 8~份留在本卡，24~份过网络，每份 14~KiB（7,168~个 BF16），共 336~KiB；从别的卡收得最多的是 GPU~1，11~份（154~KiB），平均每张卡 6~份'),
  expert: nb('每个 expert 收到 4 / 2 / 9 / 5 / 3 / 2 / 4 / 3~份，每张卡 6 / 14 / 5 / 7~份；GPU~1 要算 14~份，是平均的 1.75~倍；容量因子取 1 时 C = 4，超出的有 6~份'),
  combine: nb('combine：份数矩阵是 dispatch 的转置，往别的卡发得最多的是 GPU~1，11~份；过网络的份数、字节数和 dispatch 一样'),
  unpermute: nb('t0 的门：softmax 以后 e2 0.437、e0 0.161，只留这两个、再除以它们的和，得 0.731、0.269；y0 就是 e2、e0 的输出按这两个权重相加（e2 那份从 GPU~1 回来，e0 那份没离开 GPU~0）'),
  bwd: nb('MoE 层不重算时，训练时每层每一步 4~次 all-to-all，过网络 96~份、1,344~KiB，平均每个 token 84~KiB'),
};
const TITLES = [
  '① 路由：每个 token 选 2 个 expert',
  '② permute：按目的卡排好',
  '③ dispatch：一次 all-to-all',
  '④ expert 计算：最忙的卡决定这一层多久',
  '⑤ combine：反方向再一次 all-to-all',
  '⑥ unpermute：放回原位，按门权重加起来',
  '⑦ 反向：再两次 all-to-all',
];
const ARIA = [
  nb('16~个 token 各选 2~个 expert，一共 32~份'),
  nb('发给四张卡的份数 GPU~0 2 / 4 / 1 / 1，GPU~1 2 / 3 / 1 / 2，GPU~2 1 / 4 / 1 / 2，GPU~3 1 / 3 / 2 / 2'),
  nb('8~份留在本卡，24~份过网络，共 336~KiB；GPU~1 从别的卡收 11~份'),
  nb('每张卡算 6 / 14 / 5 / 7~份，GPU~1 最忙，是平均的 1.75~倍；容量 4 时超出 6~份'),
  nb('份数矩阵是 dispatch 的转置，GPU~1 往别的卡发 11~份'),
  't0 的门权重 0.731、0.269',
  nb('MoE 层不重算时每层每一步 4~次 all-to-all，过网络 96~份、1,344~KiB'),
];

describe('ep-a2a data: 4 GPUs, 8 experts, 16 tokens, top-2', () => {
  it('the setting, the logits and the routing they give', () => {
    expect([EA_G, EA_E, EA_K, EA_T, EA_EPG, EA_TPG, EA_HIDDEN, EA_NBYTES, EA_CF, EA_FEAT]).toEqual([4, 8, 2, 16, 2, 4, 7168, 2, 1, 0]);
    expect(EA_LOGITS).toHaveLength(16);
    for (const r of EA_LOGITS) expect(r).toHaveLength(8);
    expect(EA_ROUTE.idx).toEqual(ROUTE);
    // 每行第一选择比第二选择高 0.3 以上，第二选择比别的高 0.3 以上，没有并列
    for (const [t, r] of EA_LOGITS.entries()) {
      const [a, b] = ROUTE[t];
      const rest = r.filter((_, e) => e !== a && e !== b);
      expect(r[a] - r[b]).toBeGreaterThanOrEqual(0.3 - 1e-12);
      expect(r[b] - Math.max(...rest)).toBeGreaterThanOrEqual(0.3 - 1e-12);
    }
  });
  it('the gate: softmax over all 8 experts, the top 2, renormalised over those 2', () => {
    const p = eaSoftmax(EA_LOGITS[0]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 14);
    expect(EA_ROUTE.prob[0][0]).toBeCloseTo(0.43665882361511, 12);
    expect(EA_ROUTE.prob[0][1]).toBeCloseTo(0.16063780401411, 12);
    expect(EA_ROUTE.prob[0]).toEqual([p[2], p[0]]);
    // 在选中的两个上归一化：e2 和 e0 的 logits 差 1，门权重是 σ(1) 和 σ(−1)
    expect(EA_ROUTE.gate[0][0]).toBeCloseTo(1 / (1 + Math.exp(-1)), 14);
    expect(EA_ROUTE.gate[0][1]).toBeCloseTo(1 / (1 + Math.exp(1)), 14);
    for (const [t, g] of EA_ROUTE.gate.entries()) {
      expect(g[0] + g[1]).toBeCloseTo(1, 14);
      expect(g[0] / g[1]).toBeCloseTo(EA_ROUTE.prob[t][0] / EA_ROUTE.prob[t][1], 12);
      expect(g[0]).toBeGreaterThan(g[1]);
    }
    // 一样大时取编号小的；k = 1 时门恒为 1
    expect(eaRoute([[0, 1, 1, 0]], 2).idx).toEqual([[1, 2]]);
    expect(eaRoute([[1, 1, 1, 1]], 3).idx).toEqual([[0, 1, 2]]);
    expect(eaRoute([[0.5, 2, 1]], 1)).toEqual({ idx: [[1]], prob: [[eaSoftmax([0.5, 2, 1])[1]]], gate: [[1]] });
    // k 可以等于 expert 数：全选，按分数从高到低
    expect(eaRoute([[0.5, 2, 1]], 3).idx).toEqual([[1, 2, 0]]);
  });
  it('the placement: expert e on GPU ⌊e/2⌋, token t on GPU ⌊t/4⌋', () => {
    expect(Array.from({ length: 8 }, (_, e) => eaGpuOf(e))).toEqual([0, 0, 1, 1, 2, 2, 3, 3]);
    expect(Array.from({ length: 16 }, (_, t) => eaHomeOf(t))).toEqual([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]);
  });
  it('the send matrix, its transpose, the loads, the local and wire copies and the capacity', () => {
    const s = eaSendCounts(ROUTE);
    expect(s).toEqual(SEND);
    expect(eaTranspose(s)).toEqual([
      [2, 2, 1, 1],
      [4, 3, 4, 3],
      [1, 1, 1, 2],
      [1, 2, 2, 2],
    ]);
    expect(eaRowSums(s)).toEqual([8, 8, 8, 8]);
    expect(eaColSums(s)).toEqual([6, 14, 5, 7]);
    expect(eaExpertLoads(ROUTE)).toEqual(LOADS);
    expect([eaLocal(s), eaWire(s)]).toEqual([8, 24]);
    // 一个不对称的小例子：看出行和列有没有弄反
    expect(eaWire([[1, 2], [3, 4]])).toBe(5);
    expect(eaColSums([[1, 2], [3, 4]])).toEqual([4, 6]);
    expect(eaCapacity(16, 8, 2, 1)).toBe(4);
    expect(eaCapacity(10, 8, 2, 1.25)).toBe(4); // ⌈3.125⌉
    expect(eaCapacity(16, 8, 1, 1)).toBe(2);
    expect(eaCapacity(16, 3, 2, 1)).toBe(11); // ⌈10.67⌉
    // 容量因子在 (0, 1) 里也收：0.5 时是 2，最小的正数时向上取整成 1
    expect(eaCapacity(16, 8, 2, 0.5)).toBe(2);
    expect(eaCapacity(16, 8, 2, Number.MIN_VALUE)).toBe(1);
  });
  it('the formats: KiB from copies, three decimals in [0, 1]', () => {
    expect([0, 1, 24, 96, 10 ** 6].map(eaKiB)).toEqual(['0~KiB', '14~KiB', '336~KiB', '1,344~KiB', '14,000,000~KiB'].map(nb));
    expect(eaKiB(1)).toBe(`${(EA_HIDDEN * EA_NBYTES) / 1024}\u00a0KiB`);
    expect([0, 1, 0.4366, 0.0005001].map(eaF3)).toEqual(['0.000', '1.000', '0.437', '0.001']);
  });
  it('the guards, with their messages', () => {
    expect(() => eaSoftmax([])).toThrow('a row of finite logits, got ');
    // 一个、两个 logit 的行也收
    expect(eaSoftmax([3])).toEqual([1]);
    const two = eaSoftmax([0, Math.log(3)]);
    expect(two).toHaveLength(2);
    expect(two[0]).toBeCloseTo(0.25, 15);
    expect(two[1]).toBeCloseTo(0.75, 15);
    expect(() => eaSoftmax([1, Number.NaN])).toThrow('a row of finite logits, got 1, NaN');
    expect(() => eaRoute([], 2)).toThrow('at least one token, got 0');
    expect(() => eaRoute([[1, 2], [1]], 1)).toThrow('every token has the same number of logits');
    for (const k of [0, 9, 1.5]) expect(() => eaRoute(EA_LOGITS, k)).toThrow(`k must be an integer in [1, 8], got ${k}`);
    expect(() => eaRoute([[1, Infinity]], 1)).toThrow('a row of finite logits, got 1, Infinity');
    for (const e of [-1, 8, 1.5]) expect(() => eaGpuOf(e)).toThrow(`an expert in [0, 7], got ${e}`);
    for (const t of [-1, 16, 0.5]) expect(() => eaHomeOf(t)).toThrow(`a token in [0, 15], got ${t}`);
    expect(() => eaSendCounts(ROUTE.slice(1))).toThrow('one row per token (16), got 15');
    expect(() => eaSendCounts([...ROUTE, [0, 1]])).toThrow('one row per token (16), got 17');
    expect(() => eaSendCounts([[8, 0], ...ROUTE.slice(1)])).toThrow('an expert in [0, 7], got 8');
    expect(() => eaExpertLoads([[2, -1]])).toThrow('an expert in [0, 7], got -1');
    expect(() => eaCapacity(0, 8, 2, 1)).toThrow('tokens, experts and k must be positive integers, got 0, 8, 2');
    expect(() => eaCapacity(16, 8.5, 2, 1)).toThrow('tokens, experts and k must be positive integers, got 16, 8.5, 2');
    expect(() => eaCapacity(16, 8, 0, 1)).toThrow('tokens, experts and k must be positive integers, got 16, 8, 0');
    for (const cf of [0, -1, Infinity, Number.NaN]) expect(() => eaCapacity(16, 8, 2, cf)).toThrow(`the capacity factor must be a positive finite number, got ${cf}`);
    for (const c of [-1, 1.5]) expect(() => eaKiB(c)).toThrow(`copies must be a non-negative integer, got ${c}`);
    for (const x of [-0.001, 1.001, Number.NaN]) expect(() => eaF3(x)).toThrow(`a probability in [0, 1], got ${x}`);
    for (const s of [-1, 7, 1.5]) expect(() => eaShown(s)).toThrow(`step must be an integer in [0, 6], got ${s}`);
    expect(() => eaMatrix('none')).toThrow('no matrix at mat = none');
    for (const g of [-1, 4, 1.5]) {
      expect(() => eaxSegs(g, SEND)).toThrow(`a GPU in [0, 3], got ${g}`);
      expect(() => eaxMatX(g)).toThrow(`a GPU in [0, 3], got ${g}`);
      expect(() => eaxMatY(g)).toThrow(`a GPU in [0, 3], got ${g}`);
    }
    for (const n of [-1, 0.5]) expect(() => eaxBarY(n)).toThrow(`copies must be a non-negative integer, got ${n}`);
    expect(() => render(7)).toThrow('step must be an integer in [0, 6], got 7');
  });
  it('the readouts, every one', () => {
    const { send, ...rest } = eaReadouts();
    expect({ ...rest, send0: send[0], send1: send[1], send2: send[2], send3: send[3] }).toEqual(READS);
    // 门权重和概率离三位小数的四舍五入中点都远：最近的是 0.43666 离 0.4365 差 0.00016
    for (const x of [...EA_ROUTE.prob[0], ...EA_ROUTE.gate[0]]) expect(Math.abs(((x * 1000) % 1) - 0.5)).toBeGreaterThan(0.1);
  });
  it('what each step shows and which matrix', () => {
    expect(EA_STEP_COUNT).toBe(7);
    expect(STEPS.map((s) => eaShown(s))).toEqual(
      MATS.map((mat, s) => ({ perm: s >= 1, mat, expert: s >= 3, out: s >= 5 })),
    );
    expect(eaMatrix('dispatch')).toEqual(SEND);
    expect(eaMatrix('bwd')).toEqual(SEND);
    expect(eaMatrix('combine')).toEqual(eaTranspose(SEND));
  });
  it('the geometry helpers', () => {
    expect(EAX).toMatchObject({ W: 400, H: 252, PX: 4, PSTEP: 100, PW: 92, TW: 20, TSTEP: 24, CELL_H: 12, PERM_Y: 67, PERM_H: 14, UNIT: 11.5, SGAP: 1.5, OUT_Y: 97, OUT_H: 12, MX: 40, MSTEP: 30, MW: 28, MY: 140, MYSTEP: 18, MH: 16, EX: 186, ESTEP: 54, EPAIR: 20, BW: 16, EUNIT: 7, BASE: 210 });
    expect(EAX.CELL_Y).toEqual([26, 40]);
    expect(Array.from({ length: 16 }, (_, t) => eaxTokX(t))).toEqual([4, 28, 52, 76, 104, 128, 152, 176, 204, 228, 252, 276, 304, 328, 352, 376]);
    expect(eaxSegs(0, SEND)).toEqual([
      { dst: 0, n: 2, x: 4, w: 21.5 },
      { dst: 1, n: 4, x: 27, w: 44.5 },
      { dst: 2, n: 1, x: 73, w: 10 },
      { dst: 3, n: 1, x: 84.5, w: 10 },
    ]);
    expect(eaxSegs(3, SEND).map((s) => [s.dst, s.n, s.x, s.w])).toEqual([[0, 1, 304, 10], [1, 3, 315.5, 33], [2, 2, 350, 21.5], [3, 2, 373, 21.5]]);
    // 份数是 0 的段不画
    expect(eaxSegs(1, [[8, 0, 0, 0], [0, 0, 5, 3]]).map((s) => s.dst)).toEqual([2, 3]);
    expect([0, 1, 2, 3].map(eaxMatX)).toEqual([40, 70, 100, 130]);
    expect([0, 1, 2, 3].map(eaxMatY)).toEqual([140, 158, 176, 194]);
    expect(Array.from({ length: 8 }, (_, e) => eaxBarX(e))).toEqual([186, 206, 240, 260, 294, 314, 348, 368]);
    expect([0, 4, 9].map(eaxBarY)).toEqual([210, 182, 147]);
  });
});

describe('EpA2aFigure', () => {
  it('the root’s data-step and data-mat, the aria-label and the matrix title at every step', () => {
    for (const s of STEPS) {
      const html = render(s);
      expect(html.startsWith(`<div class="eax" data-step="${s}" data-mat="${MATS[s]}">`)).toBe(true);
      expect(html).toContain(`aria-label="专家并行第 ${s + 1} 步，${TITLES[s]}；${ARIA[s]}"`);
      // 四个标题和它们的位置：段在 (4, 63)，输出在 (4, 93)，矩阵在 (4, 124)，柱在 (186, 124)
      const matTitle = { none: null, dispatch: 'dispatch 的份数（行发，列收）', combine: 'combine 的份数（行发，列收）', bwd: '反向第一次的份数（和 dispatch 同向）' }[MATS[s]];
      const want = [s >= 1 ? [4, 63, '按目的卡排好、要发出去的份（格里是份数）'] : null, s >= 5 ? [4, 93, '收回来、放回原位、按门权重加起来的输出'] : null, matTitle === null ? null : [4, 124, matTitle], s >= 3 ? [186, 124, '每个 expert 收到的份数（虚线是容量 4）'] : null].filter((x) => x !== null);
      expect(textsAt(html, 'eax__title'), `step ${s}`).toEqual(want);
      expect(html).not.toContain('<!-- -->');
    }
    expect(EA_ARIA).toEqual(ARIA);
  });

  it('the panel headers, the token names and the 32 token cells with their colours, local outlines and labels, at every step and in place', () => {
    for (const s of STEPS) {
      const html = render(s);
      // 面板标题在色块右边 3，基线 10；token 的名字在它那一列的正中，基线 22
      expect(textsAt(html, 'eax__gpu'), `${s}`).toEqual([0, 1, 2, 3].map((g) => [15 + 100 * g, 10, `GPU ${g} · e${2 * g} e${2 * g + 1}`]));
      expect(rects(html).filter((r) => r.cls.startsWith('eax__sw')).map((r) => [r.cls, r.x, r.y, r.w, r.h]), `${s}`).toEqual([0, 1, 2, 3].map((g) => [`eax__sw eax__c${g}`, 4 + 100 * g, 3, 8, 8]));
      expect(textsAt(html, 'eax__tok'), `${s}`).toEqual(Array.from({ length: 16 }, (_, t) => [14 + 100 * homeOf(t) + 24 * (t % 4), 22, `t${t}`]));
      const g = group(html, 'eax__route')!;
      expect(g.key).toBe('route');
      const cells = rects(g.body).filter((r) => r.cls.startsWith('eax__cell'));
      const want = ROUTE.flatMap((pair, t) => pair.map((e, slot) => ({ cls: `eax__cell eax__c${gpuOf(e)}${gpuOf(e) === homeOf(t) ? ' eax__cell--local' : ''}`, x: 4 + 100 * homeOf(t) + 24 * (t % 4), y: [26, 40][slot], w: 20, h: 12 })));
      expect(cells, `${s}`).toEqual(want);
      expect(cells.filter((c) => c.cls.includes('--local'))).toHaveLength(8);
      expect(texts(g.body, 'eax__ctext'), `${s}`).toEqual(ROUTE.flat().map((e) => `e${e}`));
    }
  });

  it('the permuted segments from step 2 on: one per destination, coloured by it, the GPU’s own one outlined', () => {
    expect(group(render(0), 'eax__perm')).toBeNull();
    for (const s of STEPS.slice(1)) {
      const g = group(render(s), 'eax__perm')!;
      expect(g.key).toBe('permute');
      const segs = rects(g.body).filter((r) => r.cls.startsWith('eax__seg'));
      const want = SEND.flatMap((row, src) => {
        let cum = 0;
        return row.map((n, dst) => {
          const r = { cls: `eax__seg eax__c${dst}${dst === src ? ' eax__seg--local' : ''}`, x: 4 + 100 * src + cum * 11.5, y: 67, w: n * 11.5 - 1.5, h: 14 };
          cum += n;
          return r;
        });
      });
      expect(segs).toEqual(want);
      expect(texts(g.body, 'eax__ctext')).toEqual(SEND.flat().map(String));
    }
  });

  it('the matrix: dispatch at steps 3–4, its transpose at 5–6, the dispatch direction again at 7; cells coloured by the expert’s GPU, the diagonal outlined, both sums', () => {
    for (const s of [0, 1]) expect(group(render(s), 'eax__mat')).toBeNull();
    for (const s of [2, 3, 4, 5, 6]) {
      const html = render(s);
      const g = group(html, 'eax__mat')!;
      expect(g.key).toBe(MATS[s]);
      const m = MATS[s] === 'combine' ? SEND[0].map((_, j) => SEND.map((r) => r[j])) : SEND;
      const cells = rects(g.body).filter((r) => r.cls.startsWith('eax__mcell'));
      const want = m.flatMap((row, i) => row.map((_, j) => ({ cls: `eax__mcell eax__c${MATS[s] === 'combine' ? i : j}${i === j ? ' eax__mcell--local' : ''}`, x: 40 + 30 * j, y: 140 + 18 * i, w: 28, h: 16 })));
      expect(cells, `step ${s}`).toEqual(want);
      expect(texts(g.body, 'eax__ctext')).toEqual(m.flat().map(String));
      const sums = texts(html, 'eax__sum');
      const rows = m.map((r) => r.reduce((a, b) => a + b, 0));
      const cols = m[0].map((_, j) => m.reduce((a, r) => a + r[j], 0));
      expect(sums).toEqual([...rows, ...cols].map(String));
      expect(rows).toEqual(MATS[s] === 'combine' ? [6, 14, 5, 7] : [8, 8, 8, 8]);
      expect(texts(html, 'eax__label')).toEqual(['GPU 0', 'GPU 1', 'GPU 2', 'GPU 3', 'GPU 0', 'GPU 1', 'GPU 2', 'GPU 3', '发', '收']);
      // 每个名字和合计的位置：列名在格子正上方 y = 136，行名在格子左边 4，「发」在合计那一列上面，「收」在合计那一行左边
      const at = (j: number) => 54 + 30 * j;
      const mid = (i: number) => 148 + 18 * i;
      expect(textsAt(html, 'eax__label'), `step ${s}`).toEqual([...[0, 1, 2, 3].map((j) => [at(j), 136, `GPU ${j}`]), ...[0, 1, 2, 3].map((i) => [36, mid(i), `GPU ${i}`]), [170, 136, '发'], [36, 222, '收']]);
      expect(textsAt(html, 'eax__sum'), `step ${s}`).toEqual([...rows.map((n, i) => [170, mid(i), String(n)]), ...cols.map((n, j) => [at(j), 222, String(n)])]);
      // 行的名字在格子左边 4、竖直居中；列的名字在格子上面，合计在 x = 170 那一列和 y = 222 那一行
      expect(html).toContain('<text class="eax__label" x="36" y="148" text-anchor="end" dominant-baseline="central">GPU 0</text>');
      expect(html).toContain('<text class="eax__label" x="54" y="136" text-anchor="middle">GPU 0</text>');
      expect(html).toContain(`<text class="eax__sum" x="170" y="202" text-anchor="middle" dominant-baseline="central">${rows[3]}</text>`);
      expect(html).toContain(`<text class="eax__sum" x="144" y="222" text-anchor="middle">${cols[3]}</text>`);
    }
  });

  it('the expert bars from step 4 on, with the counts, the capacity line at 4, the expert and GPU labels, the busiest bold', () => {
    for (const s of [0, 1, 2]) {
      const html = render(s);
      expect(group(html, 'eax__exp')).toBeNull();
      expect(html).not.toContain('eax__cap');
      expect(html).not.toContain('eax__glabel');
    }
    for (const s of [3, 4, 5, 6]) {
      const html = render(s);
      const g = group(html, 'eax__exp')!;
      expect(g.key).toBe('expert');
      const bars = rects(g.body).filter((r) => r.cls.startsWith('eax__bar'));
      expect(bars).toEqual(LOADS.map((n, e) => ({ cls: `eax__bar eax__c${gpuOf(e)}`, x: 186 + 54 * gpuOf(e) + 20 * (e % 2), y: 210 - 7 * n, w: 16, h: 7 * n })));
      expect([...g.body.matchAll(/<text class="eax__count" x="([^"]+)" y="([^"]+)"[^>]*>([^<]*)</g)].map((m) => [Number(m[1]), Number(m[2]), m[3]])).toEqual(LOADS.map((n, e) => [186 + 54 * gpuOf(e) + 20 * (e % 2) + 8, 210 - 7 * n - 3, String(n)]));
      expect(html).toContain('<line class="eax__cap" x1="180" y1="182" x2="390" y2="182"></line>');
      expect(texts(html, 'eax__elabel')).toEqual(['e0', 'e1', 'e2', 'e3', 'e4', 'e5', 'e6', 'e7']);
      // expert 的名字在它那根柱的正下方，基线 220
      expect(textsAt(html, 'eax__elabel'), `step ${s}`).toEqual(LOADS.map((_, e) => [194 + 54 * gpuOf(e) + 20 * (e % 2), 220, `e${e}`]));
      expect([...html.matchAll(/<text class="(eax__glabel[^"]*)" x="([^"]+)"[^>]*>([^<]*)</g)].map((m) => [m[1], Number(m[2]), m[3]])).toEqual([
        ['eax__glabel', 204, nb('GPU 0 6~份')],
        ['eax__glabel eax__glabel--max', 258, nb('GPU 1 14~份')],
        ['eax__glabel', 312, nb('GPU 2 5~份')],
        ['eax__glabel', 366, nb('GPU 3 7~份')],
      ]);
    }
  });

  it('the outputs from step 6 on: one per token, back in its place', () => {
    for (const s of [0, 1, 2, 3, 4]) expect(group(render(s), 'eax__out')).toBeNull();
    for (const s of [5, 6]) {
      const g = group(render(s), 'eax__out')!;
      expect(g.key).toBe('unpermute');
      expect(rects(g.body).filter((r) => r.cls === 'eax__ocell')).toEqual(Array.from({ length: 16 }, (_, t) => ({ cls: 'eax__ocell', x: 4 + 100 * homeOf(t) + 24 * (t % 4), y: 97, w: 20, h: 12 })));
      expect(texts(g.body, 'eax__ctext')).toEqual(Array.from({ length: 16 }, (_, t) => `y${t}`));
    }
  });

  it('every hit rect is exactly its own visible rect, drawn after them; no two hits overlap; all on the board', () => {
    const groups = ['eax__route', 'eax__perm', 'eax__out', 'eax__mat', 'eax__exp'];
    for (const s of STEPS) {
      const html = render(s);
      const all: { key: string; r: R }[] = [];
      for (const cls of groups) {
        const g = group(html, cls);
        if (!g) continue;
        const rs = rects(g.body);
        const vis = rs.filter((r) => r.cls !== 'eax__hit');
        const hits = rs.filter((r) => r.cls === 'eax__hit');
        expect(hits.map(geo), `${s} ${cls}`).toEqual(vis.map(geo));
        // 透明矩形都画在看得见的后面（盖在上面）
        expect(rs.findIndex((r) => r.cls === 'eax__hit')).toBe(vis.length);
        // 格里的字在它自己那一格的正中（柱上没有格里的字，份数写在柱顶上面）
        const pairs = cellTexts(g.body);
        expect(pairs.map((p) => p.r), `${s} ${cls}`).toEqual(cls === 'eax__exp' ? [] : vis);
        for (const p of pairs) expect([p.tx, p.ty], `${s} ${cls} ${geo(p.r)}`).toEqual([p.r.x + p.r.w / 2, p.r.y + p.r.h / 2]);
        expect(texts(g.body, 'eax__ctext')).toHaveLength(pairs.length);
        for (const r of hits) all.push({ key: g.key, r });
      }
      expect(all.length).toBe([32, s >= 1 ? 16 : 0, s >= 5 ? 16 : 0, s >= 2 ? 16 : 0, s >= 3 ? 8 : 0].reduce((a, b) => a + b, 0));
      for (const { r } of all) {
        expect(r.x).toBeGreaterThanOrEqual(0);
        expect(r.y).toBeGreaterThanOrEqual(0);
        expect(r.x + r.w).toBeLessThanOrEqual(EAX.W);
        expect(r.y + r.h).toBeLessThanOrEqual(EAX.H);
        expect(Math.min(r.w, r.h)).toBeGreaterThanOrEqual(8);
      }
      for (let i = 0; i < all.length; i++)
        for (let j = i + 1; j < all.length; j++) {
          const [a, b] = [all[i].r, all[j].r];
          const overlap = a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
          expect(overlap, `${s}: ${geo(a)} ${geo(b)}`).toBe(false);
        }
    }
  });

  it('the readout rows: which ones at each step, their keys and every number', () => {
    for (const s of STEPS) {
      const html = render(s);
      const rows = [...html.matchAll(/<p class="eax__row" data-hl="([^"]+)">([\s\S]*?)<\/p>/g)];
      expect(rows.map((m) => m[1]), `step ${s}`).toEqual(ROWS[s]);
      for (const m of rows) expect(strip(m[2]), `${s} ${m[1]}`).toBe(ROW_TEXT[m[1]]);
    }
    const last = render(6);
    for (const [k, want] of Object.entries(READS)) expect(v(last, k), k).toBe(want);
    expect(render(6).match(/data-v="/g)).toHaveLength(Object.keys(READS).length);
  });

  it('the legend and the note, at every step', () => {
    for (const s of STEPS) {
      const html = render(s);
      expect(html, `${s}`).toContain('<rect class="eax__chip" x="4" y="238" width="12" height="9" rx="2"></rect>');
      // 图例的字在色块右边 4，基线 246
      expect(textsAt(html, 'eax__name'), `${s}`).toEqual([[20, 246, '颜色是 expert 所在的卡；虚线框是 expert 就在本卡上，这一份不过网络']]);
      expect(html.match(/<p class="eax__note">/g), `${s}`).toHaveLength(1);
      expect(html, `${s}`).toContain('<p class="eax__note">示意：16 个 token 的 router 打分是假设的（偏向 e2），份数和字节数按这张表精确算出。每份是一个 token 的隐状态，按 DeepSeek-V3 的隐藏维度 7,168、BF16 算是 14,336 字节，就是 14 KiB（1 KiB 是 1,024 字节）；第 ⑦ 步的 4 次都按 BF16 算。一个 token 选了同一张卡上的两个 expert 时算两份（t9），是上界。容量线只是对照，图里的几步都不丢 token。</p>');
    }
  });

  it('seven steps with their titles; the captions cite only papers from before June 2026, with versions', () => {
    expect(EA_STEPS.map((s) => s.title)).toEqual(TITLES);
    const caps = EA_STEPS.map((s) => s.caption ?? '').join(' ');
    expect(caps).not.toMatch(/26(0[6-9]|1[0-2])\.\d{4,5}/);
    for (const id of caps.match(/\d{4}\.\d{5}/g) ?? []) expect(caps).toMatch(new RegExp(`${id.replace('.', '\\.')} v\\d`));
    expect(caps.match(/\d{4}\.\d{5} v\d/g)).toEqual(['2504.14960 v3', '2412.19437 v2', '2006.16668 v1', '2412.19437 v2']);
    // 说明里的数和图、读数一样
    expect(EA_STEPS[3].caption).toContain('C = ⌈1 × 2 × 16 / 8⌉ = 4');
    expect(EA_STEPS[3].caption).toContain('GPU 1 要算 14 份，平均是 8 份');
    expect(EA_STEPS[3].caption).toContain('丢掉超出的 6 份');
    expect(EA_STEPS[1].caption).toContain('t9 选的 e3、e2 都在 GPU 1');
    expect(EA_STEPS[6].caption).toContain('所以 MoE 层不重算时，训练时每层每一步有 4 次；');
    expect(ROUTE[9].map(gpuOf)).toEqual([1, 1]);
  });

  it('the stepper: its label, step 1 of 7 and the first figure', () => {
    const html = renderToStaticMarkup(<EpA2aStepper />);
    expect(html).toContain('aria-label="专家并行的一层 MoE：4 张卡、8 个 expert、16 个 token，每个 token 选 2 个；依次看路由、按目的卡排好、dispatch、expert 计算、combine、放回原位加权，最后是反向的两次 all-to-all"');
    expect(html).toContain('1 / 7');
    expect(html).toContain(`<strong class="viz-stepper__title">${TITLES[0]}</strong>`);
    expect(html).toContain('<div class="eax" data-step="0" data-mat="none">');
  });
});
