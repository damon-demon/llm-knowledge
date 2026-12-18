import { entropy, softmax } from './attention';

/**
 * maxent-rl 页的两个例子（都是编的）。
 * 一步：一道题、5 个回答 y₁ 到 y₅，reward r 和参考策略 π_ref 固定；对 π 最大化 E_π[r] − β·KL(π‖π_ref)，
 * 闭式解是 π* ∝ π_ref·e^{r/β}，最大值是 soft 价值 V = β log Σ π_ref e^{r/β} = E_{π*}[r] − β·KL(π*‖π_ref)。
 * 两步：词表 {a, b}、长度 2 的确定树，4 条回答 aa、ab、ba、bb 只在最后拿 reward，每个节点的参考策略是均匀的；
 * 从叶子往上做 soft 回传 V(s) = β log Σ ½ e^{V(子节点)/β}，每个节点的策略是对子节点 soft 价值的 Gibbs 策略。
 */
export const ME_NAMES = ['y₁', 'y₂', 'y₃', 'y₄', 'y₅'] as const;
export const ME_R = [1, 0.8, 0.6, 0.3, 0];
export const ME_REF = [0.02, 0.08, 0.3, 0.4, 0.2];
/** β 滑块的 13 档：0.01 到 100，每个数量级取 1、2、5 */
export const ME_BETAS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100];
/** 初始 β = 0.2 */
export const ME_INIT = 4;
export type MeSeq = 'aa' | 'ab' | 'ba' | 'bb';
export const ME_SEQS: MeSeq[] = ['aa', 'ab', 'ba', 'bb'];
export const ME_LEAF: Record<MeSeq, number> = { aa: 0.8, ab: 0.7, ba: 1, bb: 0 };

/** Gibbs 策略 π ∝ π_ref·e^{r/β}（在 log 空间里加，再 softmax） */
export function meGibbs(r: number[], ref: number[], beta: number): number[] {
  return softmax(r.map((x, a) => Math.log(ref[a]) + x / beta));
}

/** soft 价值 β log Σ π_ref e^{r/β}：先减去 π_ref > 0 的动作里最大的 r，β 小时 e^{r/β} 不会溢出，求和也不会下溢成 0 */
export function meSoftValue(r: number[], ref: number[], beta: number): number {
  const m = Math.max(...r.filter((_, a) => ref[a] > 0));
  return m + beta * Math.log(r.reduce((s, x, a) => (ref[a] > 0 ? s + ref[a] * Math.exp((x - m) / beta) : s), 0));
}

/** KL(p‖q)，p = 0 的项记为 0 */
export function meKl(p: number[], q: number[]): number {
  return p.reduce((s, x, a) => (x > 0 ? s + x * Math.log(x / q[a]) : s), 0);
}

export interface MeOne {
  pi: number[];
  er: number;
  kl: number;
  h: number;
  v: number;
}

/** 一步的例子在 β 下的最优策略、期望 reward、KL、熵和 soft 价值 */
export function meOne(beta: number): MeOne {
  const pi = meGibbs(ME_R, ME_REF, beta);
  return { pi, er: pi.reduce((s, p, a) => s + p * ME_R[a], 0), kl: meKl(pi, ME_REF), h: entropy(pi), v: meSoftValue(ME_R, ME_REF, beta) };
}

export interface MeTree {
  /** 内部节点的 soft 价值：s₀、s_a、s_b */
  v: { s0: number; a: number; b: number };
  /** 每个节点上选 a、选 b 的概率 */
  pi: { s0: number[]; a: number[]; b: number[] };
  /** 4 条回答的概率（一路乘下来） */
  seq: Record<MeSeq, number>;
  /** 期望 reward */
  er: number;
}

const HALF = [0.5, 0.5];

/** 两步的树在 β 下的 soft 回传 */
export function meTree(beta: number): MeTree {
  const qa = [ME_LEAF.aa, ME_LEAF.ab];
  const qb = [ME_LEAF.ba, ME_LEAF.bb];
  const v = { a: meSoftValue(qa, HALF, beta), b: meSoftValue(qb, HALF, beta), s0: 0 };
  v.s0 = meSoftValue([v.a, v.b], HALF, beta);
  const pi = { s0: meGibbs([v.a, v.b], HALF, beta), a: meGibbs(qa, HALF, beta), b: meGibbs(qb, HALF, beta) };
  const seq = { aa: pi.s0[0] * pi.a[0], ab: pi.s0[0] * pi.a[1], ba: pi.s0[1] * pi.b[0], bb: pi.s0[1] * pi.b[1] };
  return { v, pi, seq, er: ME_SEQS.reduce((s, y) => s + seq[y] * ME_LEAF[y], 0) };
}

/** 读数：最多 digits 位小数，负号用 −；很小的数写成 0.000…，不写 −0.000 */
export function meFmt(v: number, digits = 3): string {
  if (Math.abs(v) < 0.5 * 10 ** -digits) return (0).toFixed(digits);
  return v.toFixed(digits).replace('-', '−');
}

/** 图的几何：一步是 5 组柱，两步是一棵树；两种画法用同一块画板 */
export const MEX = {
  W: 320,
  H: 184,
  GROUP_X: [52, 108, 164, 220, 276],
  BAR_W: 14,
  BAR_Y0: 150,
  BAR_H: 110,
  ROOT: [160, 34] as const,
  MID: [
    [84, 100],
    [236, 100],
  ] as const,
  LEAF_X: [44, 124, 196, 276],
  LEAF_Y: 152,
  NODE_R: 16,
} as const;
