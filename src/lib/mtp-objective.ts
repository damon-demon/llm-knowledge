// mtp-objective 的 Stepper：一条 6 个 token 的序列 x₁ … x₆ 上，下一个 token 预测、Gloeckle 等（2404.19737）的 n 个并行的头、
// DeepSeek-V3（2412.19437 §2.2）深度 1 的顺序模块各有哪些目标，损失怎样加权，以及一个头一个头地反传时显存里同时放着几份 logits。
// 本页的 n 是每个位置一共预测几个 token（含下一个）；DeepSeek-V3 的深度是额外预测几个，等于 n − 1。
// 和 solutions/pretraining/mtp_objective.py 的 mtp_targets、sequential_loss 用的目标一样（那边从 0 数位置，这里从 1 数）。

export const MTP_T = 6;
export const MTP_N = 3;
export const MTP_DEPTH = 1;
/** DeepSeek-V3 §4.2：MTP 损失的权重 λ，前 10T token 是 0.3，后 4.8T token 是 0.1 */
export const MTP_LAMBDAS = [
  { lam: 0.3, tokens: '前 10T token' },
  { lam: 0.1, tokens: '后 4.8T token' },
] as const;

const SUB = '₀₁₂₃₄₅₆₇₈₉';
/** x 的下标：mtpTok(3) = 'x₃' */
export function mtpTok(i: number): string {
  if (!(Number.isInteger(i) && i >= 1 && i <= 9)) throw new Error(`token index ${i} out of range`);
  return `x${SUB[i]}`;
}

/** 第 i 个头（i = 1 … n）在位置 t（1 … T）上的目标是 x_{t+i}；越过序列末尾的是 null */
export function mtpTargets(n: number, t = MTP_T): (number | null)[][] {
  if (!(Number.isInteger(n) && n >= 1 && n < t)) throw new Error(`n = ${n} needs 1 ≤ n < ${t}`);
  return Array.from({ length: n }, (_, h) => Array.from({ length: t }, (_, p) => (p + 1 + h + 1 <= t ? p + 1 + h + 1 : null)));
}

/** 有目标的格子数 */
export const mtpCount = (rows: readonly (readonly (number | null)[])[]) => rows.flat().filter((x) => x !== null).length;

export interface MtpSeqCell {
  /** 拼进第 k 个模块的嵌入是 x_{t+k} */
  embed: number;
  /** 第 k 个模块在位置 t 上预测 x_{t+k+1} */
  target: number;
}

/** DeepSeek-V3 的顺序模块：第 k 个模块（k = 1 … n − 1）在位置 t 上用 h_t^{k−1} 和 x_{t+k} 的嵌入，预测 x_{t+k+1} */
export function mtpSeq(depth: number, t = MTP_T): (MtpSeqCell | null)[][] {
  if (!(Number.isInteger(depth) && depth >= 1 && depth + 1 < t)) throw new Error(`depth ${depth} needs 1 ≤ depth < ${t - 1}`);
  return Array.from({ length: depth }, (_, j) => {
    const k = j + 1;
    return Array.from({ length: t }, (_, p) => (p + 1 + k + 1 <= t ? { embed: p + 1 + k, target: p + 1 + k + 1 } : null));
  });
}

/** Gloeckle 等的损失：n 个头的交叉熵直接相加，权重都是 1 */
export function mtpParallelWeights(n: number): number[] {
  if (!(Number.isInteger(n) && n >= 1)) throw new Error(`n = ${n}`);
  return Array.from({ length: n }, () => 1);
}

/** DeepSeek-V3 的损失（式 25）：主模型的交叉熵权重 1，n − 1 个深度各 λ/(n − 1) */
export function mtpSeqWeights(depth: number, lam: number): number[] {
  if (!(Number.isInteger(depth) && depth >= 1)) throw new Error(`depth ${depth}`);
  if (!(lam >= 0 && Number.isFinite(lam))) throw new Error(`λ = ${lam} must be non-negative and finite`);
  return [1, ...Array.from({ length: depth }, () => lam / depth)];
}

/** 一个位置上峰值显存里的 logits 和它们的梯度（以 V 为单位）加上主干那份 d 维的梯度：一起反传 nV + d，一个头一个头地反传 V + d */
export function mtpPeak(n: number, oneAtATime: boolean): { logits: number; trunk: 1 } {
  if (!(Number.isInteger(n) && n >= 1)) throw new Error(`n = ${n}`);
  return { logits: oneAtATime ? 1 : n, trunk: 1 };
}

export const mtpFmt = (x: number) => String(Number(x.toFixed(2)));

/** 画板：左边是行名，6 列格子；第 0 行是输入的 token */
export const MTX = { W: 480, H: 200, NAME_X: 84, X0: 92, COL: 62, CELL_W: 52, CELL_H: 22, IN_Y: 26, ROW0: 62, ROW: 30, HEAD_Y: 14 } as const;

export function mtxX(p: number): number {
  if (!(Number.isInteger(p) && p >= 1 && p <= MTP_T)) throw new Error(`position ${p} out of range`);
  return MTX.X0 + (p - 1) * MTX.COL;
}

export function mtxY(row: number): number {
  if (!(Number.isInteger(row) && row >= 0 && row <= 3)) throw new Error(`row ${row} out of range`);
  return MTX.ROW0 + row * MTX.ROW;
}

/** 第 4 步的条：权重 1 画 240 宽 */
export const MTX_BAR = 240;
export const mtxBar = (w: number) => Number((w * MTX_BAR).toFixed(2));
