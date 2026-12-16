/**
 * loss-aggregation「图示」的数据和几何：一道题采样 G = 2 个回答，一个答对（A = +1）、一个答错（A = −1），
 * 三种聚合方式下每个 token 在 loss 里的权重（不含优势）和每条回答的总权重。
 * GRPO 先在回答内平均再对回答平均，DAPO 把所有 token 一起平均，Dr. GRPO 除以常数 G·L_max。
 */

export type AggMode = 'seq' | 'token' | 'const';
export const AGG_MODES: readonly AggMode[] = ['seq', 'token', 'const'];
export const AGG_NAME: Record<AggMode, string> = { seq: 'GRPO', token: 'DAPO', const: 'Dr. GRPO' };

/** 一组的回答数和 Dr. GRPO 的最大生成长度 */
export const AGG_G = 2;
export const AGG_LMAX = 2000;

/** 长度为 len 的回答里，一个 token 的权重；lens 是同一组所有回答的长度 */
export function tokenWeight(mode: AggMode, len: number, lens: readonly number[]): number {
  if (mode === 'seq') return 1 / (lens.length * len);
  if (mode === 'token') return 1 / lens.reduce((a, b) => a + b, 0);
  return 1 / (lens.length * AGG_LMAX);
}

/** 每条回答的每 token 权重和总权重（总权重 = 每 token 权重乘上长度） */
export function aggWeights(mode: AggMode, lens: readonly number[]): { token: number[]; total: number[] } {
  const token = lens.map((l) => tokenWeight(mode, l, lens));
  return { token, total: token.map((w, i) => w * lens[i]) };
}

/** 读数：每 token 的权重按 ×10⁻³ 显示，总权重直接显示，都保留 2 位小数 */
export const agTok = (w: number): string => (w * 1000).toFixed(2);
export const agSum = (w: number): string => w.toFixed(2);

/** 几何：每种方式一行，左边是名字，右边两个矩形（宽 ∝ 长度，高 ∝ 每 token 的权重，面积 ∝ 总权重） */
export const AG = {
  W: 320,
  NAME_X: 4,
  X_POS: 74,
  X_NEG: 198,
  MAX_W: 112,
  TOP: 22,
  ROW_H: 44,
  ROW_GAP: 12,
  MAX_LEN: 2000,
  /** 每 token 权重的最大值：G = 2、长度 200 时 GRPO 和 DAPO 都是 1/400 */
  MAX_TOKEN_W: 1 / 400,
} as const;
export const AG_H = AG.TOP + AGG_MODES.length * AG.ROW_H + (AGG_MODES.length - 1) * AG.ROW_GAP + 4;

const r2 = (v: number) => Math.round(v * 100) / 100;
export const agW = (len: number): number => r2((len / AG.MAX_LEN) * AG.MAX_W);
export function agH(w: number): number {
  if (w > AG.MAX_TOKEN_W + 1e-12) throw new Error(`token weight ${w} outside the plot`);
  return r2((w / AG.MAX_TOKEN_W) * AG.ROW_H);
}
/** 第 i 行的底边 */
export const agBase = (i: number): number => AG.TOP + i * (AG.ROW_H + AG.ROW_GAP) + AG.ROW_H;
