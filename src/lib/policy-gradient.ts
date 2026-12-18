/**
 * policy-gradient 页的玩具策略：词表 {A, B, C}、长度 2，第 1 个 token 一组 logits z₁，第 2 个 token 按第 1 个 token 各一行 logits z₂。
 * 9 条回答可以全部枚举，所以精确的梯度、score function、REINFORCE 的估计、reward-to-go 的方差、代理 loss 和只在对的回答上做 SFT
 * 都按公式精确算出；和 solutions/rl-basics/policy_gradient.py 是同一套算法。
 */

export const PG_VOCAB = ['A', 'B', 'C'] as const;
/** 第 1 个 token 的分布 */
export const PG_P1 = [0.5, 0.3, 0.2];
/** 第 2 个 token 的分布，第 i 行接在第 i 个 token 后面 */
export const PG_P2 = [
  [0.6, 0.2, 0.2],
  [0.5, 0.3, 0.2],
  [0.3, 0.1, 0.6],
];
/** verifier 判对的 5 条回答（reward 1，其余 0） */
export const PG_CORRECT = ['AB', 'BA', 'BC', 'CA', 'CC'];
/** 图里固定的 4 条样本 */
export const PG_SAMPLES = ['AA', 'BA', 'CC', 'AC'];
/** 第 ④ 步每个 token 的 KL 惩罚的系数，参考策略是均匀分布 */
export const PG_BETA = 0.5;

/** 9 条回答，按 AA、AB、……、CC 的顺序 */
export const PG_ANSWERS = PG_VOCAB.flatMap((a) => PG_VOCAB.map((b) => a + b));

/** 一个点上的梯度：z₁ 的 3 个分量和 z₂ 的 3 × 3 */
export interface PgGrad {
  z1: number[];
  z2: number[][];
}

/** 图里的策略：logits 取概率的对数，softmax 以后正好是 PG_P1、PG_P2 */
export function pgInitLogits(): PgGrad {
  return { z1: PG_P1.map(Math.log), z2: PG_P2.map((row) => row.map(Math.log)) };
}

export function pgLogSoftmax(z: number[]): number[] {
  const m = Math.max(...z);
  const s = z.map((v) => v - m);
  const lse = Math.log(s.reduce((t, v) => t + Math.exp(v), 0));
  return s.map((v) => v - lse);
}

export function pgIndex(y: string): [number, number] {
  return [PG_VOCAB.indexOf(y[0] as 'A'), PG_VOCAB.indexOf(y[1] as 'A')];
}

export function pgReward(y: string): number {
  return PG_CORRECT.includes(y) ? 1 : 0;
}

const zeros = (): PgGrad => ({ z1: [0, 0, 0], z2: [0, 1, 2].map(() => [0, 0, 0]) });
const axpy = (g: PgGrad, c: number, s: PgGrad): PgGrad => ({
  z1: g.z1.map((v, k) => v + c * s.z1[k]),
  z2: g.z2.map((row, i) => row.map((v, k) => v + c * s.z2[i][k])),
});
const scale = (g: PgGrad, c: number): PgGrad => axpy(zeros(), c, g);

/** log π(y) = log π(y₁) + log π(y₂ | y₁) */
export function pgLogProb(th: PgGrad, y: string): number {
  const [i, j] = pgIndex(y);
  return pgLogSoftmax(th.z1)[i] + pgLogSoftmax(th.z2[i])[j];
}

export function pgProb(th: PgGrad, y: string): number {
  return Math.exp(pgLogProb(th, y));
}

/** J = Σ_y π(y) R(y)，枚举 9 条回答 */
export function pgObjective(th: PgGrad, R: (y: string) => number = pgReward): number {
  return PG_ANSWERS.reduce((t, y) => t + pgProb(th, y) * R(y), 0);
}

/** score function：log softmax 对 logits 的梯度是 one-hot 减概率；第 2 个 token 只动 z₂ 的第 y₁ 行 */
export function pgScore(th: PgGrad, y: string): PgGrad {
  const [i, j] = pgIndex(y);
  const p1 = pgLogSoftmax(th.z1).map(Math.exp);
  const p2 = pgLogSoftmax(th.z2[i]).map(Math.exp);
  const g = zeros();
  g.z1 = p1.map((p, k) => (k === i ? 1 : 0) - p);
  g.z2[i] = p2.map((p, k) => (k === j ? 1 : 0) - p);
  return g;
}

/** 精确的梯度：∇J = Σ_y π(y) R(y) ∇log π(y) */
export function pgExact(th: PgGrad, R: (y: string) => number = pgReward): PgGrad {
  return PG_ANSWERS.reduce((g, y) => axpy(g, pgProb(th, y) * R(y), pgScore(th, y)), zeros());
}

/** REINFORCE：样本上 (R + shift) ∇log π 的平均 */
export function pgReinforce(th: PgGrad, samples: string[], shift = 0, R: (y: string) => number = pgReward): PgGrad {
  return scale(
    samples.reduce((g, y) => axpy(g, R(y) + shift, pgScore(th, y)), zeros()),
    1 / samples.length,
  );
}

/** 每个 token 的 reward：KL 惩罚 −β log(π / π_ref)（π_ref 均匀），结果奖励加在第 2 个 token 上；惩罚当成数，不对它求导 */
export function pgTokenRewards(th: PgGrad, y: string, beta = PG_BETA): [number, number] {
  const [i, j] = pgIndex(y);
  const r1 = -beta * (pgLogSoftmax(th.z1)[i] + Math.log(3));
  const r2 = -beta * (pgLogSoftmax(th.z2[i])[j] + Math.log(3)) + pgReward(y);
  return [r1, r2];
}

/** 带 KL 惩罚的目标 J_β = Σ_y π(y)(r₁ + r₂) */
export function pgObjectiveKl(th: PgGrad, beta = PG_BETA): number {
  return PG_ANSWERS.reduce((t, y) => {
    const [r1, r2] = pgTokenRewards(th, y, beta);
    return t + pgProb(th, y) * (r1 + r2);
  }, 0);
}

/** 单条样本的估计：第 1 个 token 的 score 乘 r₁ + r₂；第 2 个 token 的乘 r₂（reward-to-go）或 r₁ + r₂（整条的回报） */
export function pgPerToken(th: PgGrad, y: string, toGo: boolean, beta = PG_BETA): PgGrad {
  const [r1, r2] = pgTokenRewards(th, y, beta);
  const s = pgScore(th, y);
  const c2 = toGo ? r2 : r1 + r2;
  return { z1: s.z1.map((v) => (r1 + r2) * v), z2: s.z2.map((row) => row.map((v) => c2 * v)) };
}

const flat = (g: PgGrad) => [...g.z1, ...g.z2.flat()];

/** 单条样本的估计在 12 个 logit 上的方差之和（协方差矩阵的迹），按 π 精确平均；同时返回期望 */
export function pgVariance(th: PgGrad, est: (y: string) => PgGrad): { variance: number; mean: number[] } {
  const p = PG_ANSWERS.map((y) => pgProb(th, y));
  const g = PG_ANSWERS.map((y) => flat(est(y)));
  const mean = g[0].map((_, k) => g.reduce((t, row, n) => t + p[n] * row[k], 0));
  const variance = g.reduce((t, row, n) => t + p[n] * row.reduce((u, v, k) => u + (v - mean[k]) ** 2, 0), 0);
  return { variance, mean };
}

/** 代理 loss：−mean((R + shift) · log π)，把 R 当成常数求导，梯度是 −REINFORCE 的估计 */
export function pgSurrogate(th: PgGrad, samples: string[], shift = 0): number {
  return -samples.reduce((t, y) => t + (pgReward(y) + shift) * pgLogProb(th, y), 0) / samples.length;
}

/** 只在 reward 为 1 的样本上做 SFT：score 的平均 */
export function pgSft(th: PgGrad, samples: string[]): PgGrad {
  const keep = samples.filter((y) => pgReward(y) === 1);
  if (keep.length === 0) return zeros(); // 一条都不对就不更新
  return scale(
    keep.reduce((g, y) => axpy(g, 1, pgScore(th, y)), zeros()),
    1 / keep.length,
  );
}

/** 图的六步各自的数：灰色柱子（精确）和主色柱子（这一步的估计）都只画 z₁ 的 3 个分量 */
export interface PgPanel {
  exact: number[];
  est: number[] | null;
}

export function pgPanel(step: number): PgPanel {
  const th = pgInitLogits();
  const exact = pgExact(th).z1;
  if (step <= 1) return { exact, est: null };
  if (step === 2) return { exact, est: pgReinforce(th, PG_SAMPLES).z1 };
  if (step === 3) {
    // 带 KL 惩罚的目标：每条回答的 reward 换成 r₁ + r₂（惩罚当成数）
    const kl = (y: string) => pgTokenRewards(th, y).reduce((t, r) => t + r, 0);
    return { exact: pgExact(th, kl).z1, est: pgReinforce(th, PG_SAMPLES, 0, kl).z1 };
  }
  if (step === 4) return { exact, est: pgReinforce(th, PG_SAMPLES, 1).z1 };
  const J = pgObjective(th);
  return { exact: exact.map((v) => v / J), est: pgSft(th, PG_SAMPLES).z1 };
}

/** 几何（viewBox 宽 320）：左边是 9 条回答的表，右边是 z₁ 的 3 个分量的柱子 */
export const PG = {
  W: 320,
  H: 196,
  /** 表的列：回答、π(y)、R、这一步的一列 */
  COL_Y: 12,
  COL_P: 42,
  COL_R: 76,
  COL_C: 96,
  ROW0: 26,
  ROW_H: 15,
  ROW_X: 6,
  ROW_W: 196,
  /** 柱子：三组的中心、每根的宽、零线和每 0.1 的高度 */
  BAR_CX: [232, 264, 296],
  BAR_W: 11,
  ZERO_Y: 88,
  PER: 120,
  LEGEND_Y: 178,
};

export const pgRowY = (n: number) => PG.ROW0 + n * PG.ROW_H;

/** 柱子的上沿和高度（负的往下画） */
export function pgBar(v: number): { y: number; h: number } {
  const h = Math.abs(v) * PG.PER;
  return { y: v >= 0 ? PG.ZERO_Y - h : PG.ZERO_Y, h };
}

/** 真正的负号；绝对值小于 0.0005 写 0 */
export function pgFmt(v: number, digits = 3): string {
  if (Math.abs(v) < 0.5 * 10 ** -digits) return '0';
  const s = Math.abs(v).toFixed(digits);
  return v < 0 ? `−${s}` : s;
}

export const pgVec = (v: number[], digits = 3) => `(${v.map((x) => pgFmt(x, digits)).join(', ')})`;
