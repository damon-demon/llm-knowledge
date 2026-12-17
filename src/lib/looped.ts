/**
 * looped-transformers「图示」：6 个 token 走过同样的等效深度 8 层，三种结构各用几组独立的权重、每个 token 过几层、KV 存几份。
 * 标准 8 层：8 个不同的层。循环：前段 1 层、2 层的循环块走 3 遍、后段 1 层（1 + 3 × 2 + 1 = 8），只有 4 个独立的层。
 * MoR：同样 4 个独立的层，循环块的每一遍前有一个 router 给 token 打分，按容量 6、4、2 只留下打分最高的 token（expert choice），
 * 而且只在上一遍留下的 token 里挑（层级筛选），没被留下的 token 跳过剩下的遍数，直接去后段。
 * 一个 token 每过一层就存一份 K、V：循环模型每一遍各存一份（Ouro 的默认做法），MoR 只为走到这一遍的 token 存（recursion-wise caching）。
 * 和 solutions/architectures/looped_transformers.py 的 mor_forward 用同一张打分表，挑出的深度一样（3、1、2、3、2、1）。
 * 示意：打分是随手取的，层数、遍数和容量都取得很小。
 */

export type LpKind = 'dense' | 'loop' | 'mor';
export const LP_KINDS: readonly LpKind[] = ['dense', 'loop', 'mor'];

/** token 数、循环块的层数、走几遍、等效深度（前段 1 层 + 3 遍 × 2 层 + 后段 1 层） */
export const LP_T = 6;
export const LP_BLOCK = 2;
export const LP_R = 3;
export const LP_ROWS = 1 + LP_R * LP_BLOCK + 1;
/** MoR 每一遍留下几个 token（MoR 论文 N_r = 3 时是全部、2/3、1/3） */
export const LP_CAPS: readonly number[] = [6, 4, 2];

/** router 打分（sigmoid 以后，示意）：第 s 行是第 s + 1 遍；第 3 遍 token 5 打分最高，可它第 2 遍已经退出 */
export const LP_SCORES: readonly (readonly number[])[] = [
  [0.8, 0.3, 0.6, 0.9, 0.7, 0.4],
  [0.85, 0.2, 0.55, 0.8, 0.6, 0.35],
  [0.9, 0.3, 0.4, 0.75, 0.5, 0.95],
];

/** 每个 token 走几遍循环块：每一遍只在上一遍留下的 token 里按打分取前 LP_CAPS[s] 个 */
export function lpDepths(scores: readonly (readonly number[])[] = LP_SCORES, caps: readonly number[] = LP_CAPS): number[] {
  const depth = new Array<number>(LP_T).fill(0);
  let alive = Array.from({ length: LP_T }, (_, t) => t);
  caps.forEach((k, s) => {
    alive = [...alive].sort((a, b) => scores[s][b] - scores[s][a]).slice(0, k);
    for (const t of alive) depth[t] += 1;
  });
  return depth;
}

/** 第 r 行属于循环块的第几遍（前段、后段和标准模型记 0） */
export function passOf(r: number): number {
  if (r === 0 || r === LP_ROWS - 1) return 0;
  return Math.floor((r - 1) / LP_BLOCK) + 1;
}

/** 行左边的名字：标准模型是 L1 到 L8；循环和 MoR 是前段、块 1、块 2（每一遍都是同一组）、后段 */
export function rowLabel(kind: LpKind, r: number): string {
  if (kind === 'dense') return `L${r + 1}`;
  if (r === 0) return '前段';
  if (r === LP_ROWS - 1) return '后段';
  return `块 ${((r - 1) % LP_BLOCK) + 1}`;
}

/** 一个格子：layer 标准模型的层、pre 前段、post 后段、shared 循环块、exit MoR 里 token 退出以后跳过的遍 */
export type LpCell = 'layer' | 'pre' | 'post' | 'shared' | 'exit';

export function cellOf(kind: LpKind, r: number, t: number): LpCell {
  if (kind === 'dense') return 'layer';
  if (r === 0) return 'pre';
  if (r === LP_ROWS - 1) return 'post';
  if (kind === 'mor' && passOf(r) > lpDepths()[t]) return 'exit';
  return 'shared';
}

/** 独立的层（几组权重） */
export function uniqueLayers(kind: LpKind): number {
  return kind === 'dense' ? LP_ROWS : 2 + LP_BLOCK;
}

/** 每个 token 过几层 */
export function tokenLayers(kind: LpKind): number[] {
  const d = lpDepths();
  return Array.from({ length: LP_T }, (_, t) => (kind === 'mor' ? 2 + LP_BLOCK * d[t] : LP_ROWS));
}

/** 层计算的总次数（每个 token 过一层算一次） */
export function layerCount(kind: LpKind): number {
  return tokenLayers(kind).reduce((a, b) => a + b, 0);
}

/** KV 存几份：一个 token 每过一层存一份；跳过的遍不存 */
export function kvEntries(kind: LpKind): number {
  let n = 0;
  for (let r = 0; r < LP_ROWS; r++) for (let t = 0; t < LP_T; t++) if (cellOf(kind, r, t) !== 'exit') n += 1;
  return n;
}

/** 几何（SVG 坐标）：最上面一行是每个 token 过几层，下面 8 行是层，右边是「第几遍」的括号 */
export const LP = {
  W: 176,
  X0: 30,
  CW: 14,
  G: 3,
  HEAD_Y: 9,
  Y0: 14,
  CH: 11,
  RG: 3,
  BR_GAP: 4,
  BR_X: 133,
  H: 128,
} as const;
export const lpX = (t: number): number => LP.X0 + t * (LP.CW + LP.G);
export const lpY = (r: number): number => LP.Y0 + r * (LP.CH + LP.RG);
