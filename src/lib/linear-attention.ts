/**
 * linear-attention「图示」：8 个 token 的因果 attention，四种算法画在同一个 8 × 8 的格子里（行是 query，列是 key，从 0 起；j > i 看不见）。
 * softmax attention：36 对 (i, j) 都显式算出打分，按行做 softmax；解码时要存前面全部的 k、v。
 * 并行形式：同样 36 对显式算出 q_i · k_j，乘上因果 mask，不做 softmax；训练时用。
 * recurrent 形式：一对都不显式算，每个 token 把 v_t k_tᵀ 写进同一个状态 S，36 对都经过 S；解码时只存 S。
 * chunkwise 形式（块长 4）：块内 2 × 10 对显式算，块间 16 对经过前一块留下的 S。
 * 和 solutions/architectures/linear_attention.py 的三个函数一一对应（softmax attention 见 attention-basics）。
 * 示意：格子只表示每一对怎么算，不表示打分的大小。
 */

export type LinKind = 'softmax' | 'parallel' | 'recurrent' | 'chunk';
export const LIN_KINDS: readonly LinKind[] = ['softmax', 'parallel', 'recurrent', 'chunk'];

/** token 数和 chunkwise 的块长 */
export const LIN_T = 8;
export const LIN_C = 4;

/** 第 i 个 query 和第 j 个 key 这一对怎么算：'pair' 显式算出打分，'state' 经过状态 S，null 看不见（j > i） */
export type Via = 'pair' | 'state' | null;

export function via(kind: LinKind, i: number, j: number): Via {
  if (j > i) return null;
  if (kind === 'softmax' || kind === 'parallel') return 'pair';
  if (kind === 'recurrent') return 'state';
  return Math.floor(i / LIN_C) === Math.floor(j / LIN_C) ? 'pair' : 'state';
}

/** 8 × 8 里按某种方式算的对数 */
export function countVia(kind: LinKind, how: Via): number {
  let n = 0;
  for (let i = 0; i < LIN_T; i++) for (let j = 0; j < LIN_T; j++) if (via(kind, i, j) === how) n += 1;
  return n;
}

/** 解码时要存的东西：softmax 存前面全部 token 的 k、v；recurrent 和 chunkwise 只存一个 S；并行形式不用来解码 */
export function decodeMemory(kind: LinKind): string {
  if (kind === 'softmax') return `${LIN_T} 组 k、v`;
  if (kind === 'parallel') return '改用 recurrent';
  return '1 个 S';
}

/** 几何（SVG 坐标）：上面 8 × 8 的格子，下面一行是解码时存的东西（MEM_Y 是这一行的中线） */
export const LN = {
  W: 150,
  X0: 34,
  Y0: 4,
  CELL: 10,
  GAP: 1,
  MEM_Y: 106,
  CHIP: 8,
  CHIP_GAP: 3,
  S_W: 26,
  S_H: 14,
  H: 118,
} as const;
const STEP = LN.CELL + LN.GAP;
export const cellX = (j: number): number => LN.X0 + j * STEP;
export const cellY = (i: number): number => LN.Y0 + i * STEP;
/** 格子的边长（8 格加 7 个空隙） */
export const GRID = LIN_T * STEP - LN.GAP;
/** 解码时存的第 t 组 k、v 的小方块 */
export const chipX = (t: number): number => LN.X0 + t * (LN.CHIP + LN.CHIP_GAP);
/** 状态 S 的方块：在格子下面居中 */
export const S_X = LN.X0 + (GRID - LN.S_W) / 2;
