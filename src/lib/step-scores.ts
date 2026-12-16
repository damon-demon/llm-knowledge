/**
 * prm-orm「图示」：同一条 5 步的数学解答，第 3 步算错了，后面两步沿着错的结果往下算。
 * ORM 给整条解答一个分；PRM 给每一步一个分，再聚合成整条的分。PRM 的训练标签可以用 Math-Shepherd 的做法：从每一步往后续写 8 次，看几次能得到正确答案。
 * 这些函数和 solutions/alignment-rl/prm_orm.py 一一对应，数字由那里的测试核对。
 */

export const STEP_COUNT = 5;
/** 算错的那一步（从 0 起） */
export const WRONG_STEP = 2;
/** PRM 给每一步的分（这一步正确的概率） */
export const PRM_SCORES = [0.95, 0.9, 0.2, 0.3, 0.25];
/** ORM 给整条解答的分 */
export const ORM_SCORE = 0.1;
/** 从每一步往后续写 MC_N 次，得到正确答案的次数 */
export const MC_N = 8;
export const MC_SUCCESS = [7, 6, 1, 0, 0];

/** 硬标签：只要有一次续写得到正确答案，这一步就算对（Math-Shepherd 的 hard estimation） */
export const hardLabels = (success: number[]): number[] => success.map((s) => (s > 0 ? 1 : 0));

/** 软标签：续写得到正确答案的比例（soft estimation） */
export const softLabels = (success: number[], n: number): number[] => success.map((s) => s / n);

export type Aggregate = 'min' | 'prod' | 'last';

/** 把每一步的分聚合成整条解答的分 */
export function aggregate(scores: number[], how: Aggregate): number {
  if (how === 'min') return Math.min(...scores);
  if (how === 'prod') return scores.reduce((p, s) => p * s, 1);
  return scores[scores.length - 1];
}

/** 第一个低于阈值的步骤（从 0 起）；都不低于阈值时返回 -1 */
export const firstError = (scores: number[], threshold = 0.5): number => scores.findIndex((s) => s < threshold);

/** 面板的几何（SVG 坐标，y 向下） */
export const STS = {
  W: 320,
  TOP: 18,
  ROW_H: 22,
  GAP: 6,
  STEP_W: 84,
  BAR_X: 96,
  BAR_W: 80,
  SCORE_X: 182,
  MC_X: 240,
  HARD_X: 292,
  AGG_GAP: 12,
  NOTE_H: 18,
} as const;

/** 第 i 步那一行的顶边 y */
export const stepY = (i: number): number => STS.TOP + i * (STS.ROW_H + STS.GAP);

/** 聚合那一行的顶边 y */
export const AGG_Y = stepY(STEP_COUNT - 1) + STS.ROW_H + STS.AGG_GAP;

/** 整个面板的高 */
export const STS_H = AGG_Y + STS.ROW_H + STS.NOTE_H + 4;
