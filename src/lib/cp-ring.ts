/**
 * context-parallel 的图（示意）：4 张卡、序列切成 8 块的因果 Ring Attention。
 * 8 × 8 的块网格：行是 query 块 q，列是 key 块 k（都从 0 数）。因果 attention 里第 q 块只看 k ≤ q：
 *   full 是 k < q 的整块，整块都算；diag 是 k = q 的对角块，块里按 mask 只算下三角（c 个 token 时 c(c + 1)/2 个分数，c 大时约一半）；skip 是 k > q 的块，不用算。
 * 两种切法：contig 按顺序切（GPU r 拿第 2r、2r + 1 块），headtail 头尾配对（GPU r 拿第 r、2N − 1 − r 块，2407.21783 v3 §3.3.2 的切法）。
 * ring：第 j 轮（从 0 数）GPU r 手里是 GPU (r − j) mod N 的那两块 K、V，每轮算完发给 GPU r + 1、收 GPU r − 1 的；N 轮传 N − 1 次。
 * 每卡每轮算的是自己两块 query 对手里两块 key 的四个块。块数都是精确数出来的；计算量里对角块记 1/2、每轮的时间按最忙的卡算，是本页的规则。
 */
export const CR_N = 4;
export type CrLayout = 'contig' | 'headtail';
/** 左边按顺序切，右边头尾配对 */
export const CR_LAYOUTS: readonly CrLayout[] = ['contig', 'headtail'];
export type CrKind = 'full' | 'diag' | 'skip';
export const CR_KINDS: readonly CrKind[] = ['full', 'diag', 'skip'];
/** 第 0 步是两种切法一共要算的，第 1 到 N 步是 ring 的第 0 到 N − 1 轮 */
export const CR_STEP_COUNT = CR_N + 1;

function checkN(n: number) {
  if (!(Number.isInteger(n) && n > 0)) throw new Error(`the GPU count must be a positive integer, got ${n}`);
}
function checkLayout(layout: string) {
  if (layout !== 'contig' && layout !== 'headtail') throw new Error(`the layout is contig or headtail, got ${layout}`);
}
function checkIndex(what: string, x: number, hi: number) {
  if (!(Number.isInteger(x) && x >= 0 && x <= hi)) throw new Error(`${what} is an integer in [0, ${hi}], got ${x}`);
}

/** GPU r 的两块 query（也是它开始时手里的两块 K、V），从小到大 */
export function crChunks(layout: CrLayout, r: number, n: number = CR_N): [number, number] {
  checkN(n);
  checkLayout(layout);
  checkIndex('the GPU index', r, n - 1);
  return layout === 'contig' ? [2 * r, 2 * r + 1] : [r, 2 * n - 1 - r];
}

/** 第 c 块在哪张卡上 */
export function crOwner(layout: CrLayout, c: number, n: number = CR_N): number {
  checkN(n);
  checkLayout(layout);
  checkIndex('the chunk index', c, 2 * n - 1);
  if (layout === 'contig') return Math.floor(c / 2);
  return c < n ? c : 2 * n - 1 - c;
}

/** 第 q 块 query 对第 k 块 key */
export function crKind(q: number, k: number, n: number = CR_N): CrKind {
  checkN(n);
  checkIndex('the query chunk', q, 2 * n - 1);
  checkIndex('the key chunk', k, 2 * n - 1);
  return k < q ? 'full' : k === q ? 'diag' : 'skip';
}

/** 第 j 轮 GPU r 手里的 K、V 是哪张卡的：每轮发给下一张卡（r + 1），所以是 (r − j) mod n */
export function crSrc(r: number, j: number, n: number = CR_N): number {
  checkN(n);
  checkIndex('the GPU index', r, n - 1);
  checkIndex('the round', j, n - 1);
  return (r - j + n) % n;
}

export type CrCount = Record<CrKind, number>;

/** 第 j 轮 GPU r 的四个块：自己的两块 query 对手里的两块 key */
export function crRound(layout: CrLayout, r: number, j: number, n: number = CR_N): CrCount {
  const ks = crChunks(layout, crSrc(r, j, n), n);
  const out: CrCount = { full: 0, diag: 0, skip: 0 };
  for (const q of crChunks(layout, r, n)) for (const k of ks) out[crKind(q, k, n)] += 1;
  return out;
}

/** 第 0 到 j 轮累计 */
export function crCum(layout: CrLayout, r: number, j: number, n: number = CR_N): CrCount {
  checkN(n);
  checkIndex('the round', j, n - 1);
  const out: CrCount = { full: 0, diag: 0, skip: 0 };
  for (let i = 0; i <= j; i++) {
    const c = crRound(layout, r, i, n);
    for (const k of CR_KINDS) out[k] += c[k];
  }
  return out;
}

/** 计算量：整块记 1，对角块记 1/2（本页的规则） */
export function crWork(c: CrCount): number {
  return c.full + c.diag / 2;
}

/** 每轮等最忙的卡，第 0 到 j 轮每轮取各卡计算量的最大值，加起来；2311.09431 v1 §1 说每一轮的时间由最慢的卡决定 */
export function crTime(layout: CrLayout, j: number, n: number = CR_N): number {
  checkN(n);
  checkIndex('the round', j, n - 1);
  let t = 0;
  for (let i = 0; i <= j; i++) t += Math.max(...Array.from({ length: n }, (_, r) => crWork(crRound(layout, r, i, n))));
  return t;
}

export type CrState = 'all' | 'now' | 'done' | 'todo';
function checkStep(step: number) {
  if (!(Number.isInteger(step) && step >= 0 && step < CR_STEP_COUNT)) throw new Error(`the step is an integer in [0, ${CR_STEP_COUNT - 1}], got ${step}`);
}

/** 第 step 步网格里 (q, k) 那一格：第 0 步全画出来（all）；之后是本轮的（now）、之前轮的（done）、之后轮的（todo）。GPU g 在第 (g − o) mod N 轮拿到 GPU o 的 K、V */
export function crState(layout: CrLayout, q: number, k: number, step: number): CrState {
  checkStep(step);
  const g = crOwner(layout, q);
  const o = crOwner(layout, k);
  if (step === 0) return 'all';
  const held = (g - o + CR_N) % CR_N;
  const j = step - 1;
  return held === j ? 'now' : held < j ? 'done' : 'todo';
}

/** 每卡一个数，GPU 0 到 GPU N − 1 用「 / 」连起来；只收非负的安全整数 */
export function crList(xs: readonly number[]): string {
  if (!(xs.length > 0 && xs.every((x) => Number.isSafeInteger(x) && x >= 0))) throw new Error(`the counts are non-negative safe integers, got ${xs.join(', ')}`);
  return xs.join(' / ');
}

/** 读数：第 0 步是一共要算的（全是累计的键），之后是本轮的和到这一轮累计的；c 是按顺序切，h 是头尾配对 */
export type CrReadouts = Record<string, string>;
const GPUS = Array.from({ length: CR_N }, (_, r) => r);

export function crReadouts(step: number): CrReadouts {
  checkStep(step);
  const j = step === 0 ? CR_N - 1 : step - 1;
  const cum = (l: CrLayout) => GPUS.map((r) => crCum(l, r, j));
  const [cc, ch] = [cum('contig'), cum('headtail')];
  const out: CrReadouts = {
    'full-c-sum': crList(cc.map((c) => c.full)),
    'full-h-sum': crList(ch.map((c) => c.full)),
    'diag-c-sum': crList(cc.map((c) => c.diag)),
    'diag-h-sum': crList(ch.map((c) => c.diag)),
    'work-c': crList(cc.map(crWork)),
    'work-h': crList(ch.map(crWork)),
    'time-c': String(crTime('contig', j)),
    'time-h': String(crTime('headtail', j)),
  };
  if (step === 0) {
    out['skip-c-sum'] = crList(cc.map((c) => c.skip));
    out['skip-h-sum'] = crList(ch.map((c) => c.skip));
    return out;
  }
  const now = (l: CrLayout) => GPUS.map((r) => crRound(l, r, j));
  const [nc, nh] = [now('contig'), now('headtail')];
  return {
    src: crList(GPUS.map((r) => crSrc(r, j))),
    'full-c': crList(nc.map((c) => c.full)),
    'full-h': crList(nh.map((c) => c.full)),
    'diag-c': crList(nc.map((c) => c.diag)),
    'diag-h': crList(nh.map((c) => c.diag)),
    'skip-c': crList(nc.map((c) => c.skip)),
    'skip-h': crList(nh.map((c) => c.skip)),
    ...out,
  };
}

export const CRX = {
  W: 400,
  H: 262,
  TITLE_Y: 12,
  /** 两张网格的左上角 x：按顺序切在左，头尾配对在右 */
  GX: [40, 232],
  COL_Y: 26,
  GY: 30,
  /** 一格 C 宽；整块和对角块往里缩 INSET，格和格之间空 1 */
  C: 16,
  INSET: 0.5,
  /** 行号左边是这一行的 query 在哪张卡上的色块 */
  CHIP: 6,
  BAR_TITLE_Y: 172,
  BAR_Y: 178,
  BAR_H: 9,
  BAR_STEP: 12,
  /** 条里一个整块 U 宽，对角块 U/2 */
  U: 8,
  LEGEND_Y: 240,
  LEGEND_Y2: 254,
} as const;

const fix = (x: number) => Number(x.toFixed(2));
const gx = (layout: CrLayout) => {
  checkLayout(layout);
  return CRX.GX[CR_LAYOUTS.indexOf(layout)];
};

export interface CrxBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** (q, k) 那一格往里缩 INSET 的方框：整块画它，不用算的块画它往里再缩 INSET 的 1 宽描边（外沿正好是它），接指针的矩形也是它 */
export function crxCell(layout: CrLayout, q: number, k: number): CrxBox {
  checkIndex('the query chunk', q, 2 * CR_N - 1);
  checkIndex('the key chunk', k, 2 * CR_N - 1);
  return { x: fix(gx(layout) + k * CRX.C + CRX.INSET), y: fix(CRX.GY + q * CRX.C + CRX.INSET), w: CRX.C - 2 * CRX.INSET, h: CRX.C - 2 * CRX.INSET };
}

/** 对角块的下三角（左上、左下、右下）：块里第 i 个 query 只看前 i 个 key */
export function crxTri(layout: CrLayout, q: number): string {
  const b = crxCell(layout, q, q);
  return `${b.x},${b.y} ${b.x},${fix(b.y + b.h)} ${fix(b.x + b.w)},${fix(b.y + b.h)}`;
}

export interface CrxBar {
  y: number;
  full: CrxBox;
  diag: CrxBox;
  /** 条的右端 */
  end: number;
}

/** GPU r 那根条：整块一段（每块 U 宽）接对角块一段（每块 U/2 宽），从网格的左边起 */
export function crxBar(layout: CrLayout, r: number, c: CrCount): CrxBar {
  checkIndex('the GPU index', r, CR_N - 1);
  if (!CR_KINDS.every((k) => Number.isSafeInteger(c[k]) && c[k] >= 0)) throw new Error(`the counts are non-negative safe integers, got ${c.full}, ${c.diag}, ${c.skip}`);
  const x0 = gx(layout);
  const y = CRX.BAR_Y + r * CRX.BAR_STEP;
  const fw = c.full * CRX.U;
  const dw = (c.diag * CRX.U) / 2;
  return { y, full: { x: x0, y, w: fw, h: CRX.BAR_H }, diag: { x: x0 + fw, y, w: dw, h: CRX.BAR_H }, end: x0 + fw + dw };
}
