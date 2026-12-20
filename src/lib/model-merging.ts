// model-merging 的 Stepper：三个 8 维的示意任务向量 Δ₁、Δ₂、Δ₃（固定的数，有符号不一致的维，也有很小的值），
// 任务算术（λ = 1/3，就是三个模型权重的平均）、TIES 的三步（每个向量留绝对值最大的 k = 50%、按总量选符号、
// 只平均和选出的符号一致的非零值，λ = 1）和 DARE（每一维以概率 p = 0.5 丢掉、留下的乘上 1/(1 − p)，掩码来自固定种子的
// mulberry32，再按任务算术平均）。和 solutions/sft-peft/model_merging.py 的 task_arithmetic、trim、elect_sign、
// disjoint_merge、ties_merge、dare、conflicts、figure 一一对应。
import { mulberry32 } from './mulberry32';

export type MgSign = -1 | 0 | 1;

export const MG_DELTAS: readonly (readonly number[])[] = [
  [0.5, 0.6, 0.06, 0.03, 0.3, -0.03, -0.4, 0.03],
  [0.4, -0.5, -0.03, 0.7, 0.25, 0.06, 0.1, -0.06],
  [0.3, 0.2, 0.03, 0.02, -0.7, -0.06, -0.36, 0.06],
];
/** 任务算术和 DARE 之后相加时乘的 λ：1/3 时就是三个模型权重的平均 */
export const MG_LAMBDA_TA = 1 / 3;
/** TIES 在不相交的平均上乘的 λ（论文不用验证集时的默认） */
export const MG_LAMBDA_TIES = 1;
/** TIES 每个向量保留的比例（论文不用验证集时取 20%；8 维时留 4 个才看得出修剪） */
export const MG_K = 0.5;
/** DARE 的丢弃概率 */
export const MG_P = 0.5;
export const MG_SEED = 8;

export function mgSign(x: number): MgSign {
  return x > 0 ? 1 : x < 0 ? -1 : 0;
}

function checkSame(vs: readonly (readonly number[])[]): number {
  if (vs.length === 0) throw new Error('no task vectors');
  const n = vs[0].length;
  for (const v of vs) if (v.length !== n) throw new Error(`task vectors of length ${n} and ${v.length}`);
  return n;
}

/** 任务算术：λ 乘上各任务向量之和（加回底座的权重就是合并后的模型） */
export function mgTaskArithmetic(deltas: readonly (readonly number[])[], lam: number): number[] {
  const n = checkSame(deltas);
  return Array.from({ length: n }, (_, j) => lam * deltas.reduce((s, d) => s + d[j], 0));
}

/** TIES 的修剪：只留绝对值最大的 ⌊k·n + 1/2⌋ 个，其余置 0；绝对值相等时留下标小的 */
export function mgTrim(delta: readonly number[], k: number): number[] {
  if (!(k > 0 && k <= 1)) throw new Error(`k = ${k} must be in (0, 1]`);
  const m = Math.floor(k * delta.length + 0.5);
  if (m < 1) throw new Error(`k = ${k} keeps no value of ${delta.length}`);
  const order = delta.map((_, j) => j).sort((a, b) => Math.abs(delta[b]) - Math.abs(delta[a]) || a - b);
  const keep = new Set(order.slice(0, m));
  return delta.map((x, j) => (keep.has(j) ? x : 0));
}

/** TIES 选符号：每一维按修剪后的值之和定符号（看总量，不是票数）；和是 0 时符号是 0 */
export function mgElect(trimmed: readonly (readonly number[])[]): MgSign[] {
  const n = checkSame(trimmed);
  return Array.from({ length: n }, (_, j) => mgSign(trimmed.reduce((s, d) => s + d[j], 0)));
}

/** TIES 不相交的合并：每一维只平均符号和选出的一致的非零值，再乘 λ；没有这样的值时是 0 */
export function mgDisjoint(trimmed: readonly (readonly number[])[], sign: readonly MgSign[], lam: number): number[] {
  const n = checkSame(trimmed);
  if (sign.length !== n) throw new Error(`${sign.length} signs for vectors of length ${n}`);
  return Array.from({ length: n }, (_, j) => {
    const agree = trimmed.map((d) => d[j]).filter((x) => x !== 0 && mgSign(x) === sign[j]);
    return agree.length === 0 ? 0 : (lam * agree.reduce((s, x) => s + x, 0)) / agree.length;
  });
}

export function mgTies(deltas: readonly (readonly number[])[], k: number, lam: number) {
  const trimmed = deltas.map((d) => mgTrim(d, k));
  const sign = mgElect(trimmed);
  return { trimmed, sign, merged: mgDisjoint(trimmed, sign, lam) };
}

function checkP(p: number) {
  if (!(p >= 0 && p < 1)) throw new Error(`p = ${p} must be in [0, 1)`);
}

/** DARE 的掩码：一个 mulberry32 依次给每个向量的每一维一个数，不小于 p 的留下（true） */
export function mgDareMasks(nVec: number, n: number, p: number, seed: number): boolean[][] {
  checkP(p);
  const r = mulberry32(seed);
  return Array.from({ length: nVec }, () => Array.from({ length: n }, () => r() >= p));
}

/** DARE：丢掉的置 0，留下的乘上 1/(1 − p)，期望不变 */
export function mgDare(delta: readonly number[], keep: readonly boolean[], p: number): number[] {
  checkP(p);
  if (keep.length !== delta.length) throw new Error(`a mask of ${keep.length} for a vector of length ${delta.length}`);
  return delta.map((x, j) => (keep[j] ? x / (1 - p) : 0));
}

/** 符号不一致的维（从 0 数）：这一维的非零值里既有正的、也有负的 */
export function mgConflicts(vectors: readonly (readonly number[])[]): number[] {
  const n = checkSame(vectors);
  return Array.from({ length: n }, (_, j) => j).filter((j) => {
    const s = new Set(vectors.map((v) => mgSign(v[j])).filter((x) => x !== 0));
    return s.size > 1;
  });
}

export function mgNorm(v: readonly number[]): number {
  return Math.sqrt(v.reduce((s, x) => s + x * x, 0));
}

/** 格子里的数：0 写 0，其余两位小数，负号用 − */
export function mgFmt(x: number): string {
  if (x === 0) return '0';
  return `${x < 0 ? '−' : ''}${Math.abs(x).toFixed(2)}`;
}

export function mgSignText(s: MgSign): string {
  return s > 0 ? '+' : s < 0 ? '−' : '0';
}

/** 图里用到的全部数 */
export function mgFigure() {
  const n = checkSame(MG_DELTAS);
  const avg = mgTaskArithmetic(MG_DELTAS, MG_LAMBDA_TA);
  const ties = mgTies(MG_DELTAS, MG_K, MG_LAMBDA_TIES);
  const masks = mgDareMasks(MG_DELTAS.length, n, MG_P, MG_SEED);
  const dared = MG_DELTAS.map((d, t) => mgDare(d, masks[t], MG_P));
  const dare = mgTaskArithmetic(dared, MG_LAMBDA_TA);
  return {
    avg,
    trimmed: ties.trimmed,
    sign: ties.sign,
    ties: ties.merged,
    masks,
    dared,
    dare,
    conflictsRaw: mgConflicts(MG_DELTAS),
    conflictsTrim: mgConflicts(ties.trimmed),
  };
}

/** 画板：上面三行是 Δ₁、Δ₂、Δ₃，下面是选出的符号和合并的结果；每一维一列 */
export const MGX = {
  W: 400,
  H: 162,
  NAME_X: 42,
  X0: 50,
  COL: 42,
  CELL_W: 38,
  CELL_H: 22,
  HEAD_Y: 12,
  ROW0: 20,
  ROW: 26,
  SIGN_Y: 104,
  SIGN_H: 18,
  MERGE_Y: 132,
} as const;

export function mgxX(c: number): number {
  if (!(Number.isInteger(c) && c >= 0 && c < MG_DELTAS[0].length)) throw new Error(`column ${c} out of range`);
  return MGX.X0 + c * MGX.COL;
}
export function mgxY(t: number): number {
  if (!(Number.isInteger(t) && t >= 0 && t < MG_DELTAS.length)) throw new Error(`row ${t} out of range`);
  return MGX.ROW0 + t * MGX.ROW;
}
