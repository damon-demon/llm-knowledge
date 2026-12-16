/**
 * reward-models「图示」：同一个回答交给三种 reward model 打分。五行由上往下对齐：输入、中间过程、出分方式（三个面板都上主色）、读数、怎么训练。
 * 例子是同一个回答：结论对了，但没给依据。rubric 的分数由 solutions/alignment-rl/reward_models.py 的 rubric_reward 算出（测试里核对 4/6）。
 */

export type RmKind = 'bt' | 'gen' | 'rubric';

export const RM_NAME: Record<RmKind, string> = { bt: 'Bradley-Terry', gen: '生成式', rubric: 'Rubric' };

/** rubric 的一条细则：权重、这个回答有没有满足 */
export interface RubricItem {
  text: string;
  weight: number;
  pass: boolean;
}

export const RUBRIC: RubricItem[] = [
  { text: '答对结论', weight: 3, pass: true },
  { text: '给出依据', weight: 2, pass: false },
  { text: '不超过 200 字', weight: 1, pass: true },
];

/** 加权通过率：满足的细则的权重之和 / 全部权重之和 */
export function rubricScore(items: RubricItem[]): number {
  const total = items.reduce((s, it) => s + it.weight, 0);
  return items.reduce((s, it) => s + (it.pass ? it.weight : 0), 0) / total;
}

export interface RmSpec {
  input: string;
  /** 中间过程：bt、gen 是两行说明，rubric 是三条细则 */
  middle: string[];
  out: string;
  value: string;
  train: string;
  /** 联动 key：中间那一格（bt 的取最后一个 token、rubric 的细则）和训练那一行（bt 的 loss） */
  middleHl?: 'last' | 'rubric';
  trainHl?: 'bt';
}

const passed = RUBRIC.filter((it) => it.pass).map((it) => it.weight);

export const RM_SPECS: Record<RmKind, RmSpec> = {
  bt: {
    input: 'prompt + 回答',
    middle: ['Transformer 读完整段', '取最后一个 token 的 h'],
    out: '线性层：w·h → 标量',
    value: 'r = 1.3（只看差值）',
    train: '偏好对：−log σ(r_w − r_l)',
    middleHl: 'last',
    trainHl: 'bt',
  },
  gen: {
    input: 'prompt + 回答',
    middle: ['先写评语：', '「结论对，但没给依据」'],
    out: '读「Yes」的概率',
    value: 'p(Yes) = 0.80',
    train: 'Yes/No 当下一个 token',
  },
  rubric: {
    input: 'prompt + 回答 + 细则',
    middle: RUBRIC.map((it) => `${it.text} ×${it.weight} ${it.pass ? '✓' : '✗'}`),
    out: '加权通过率',
    value: `(${passed.join(' + ')}) / ${RUBRIC.reduce((s, it) => s + it.weight, 0)} = ${rubricScore(RUBRIC).toFixed(2)}`,
    train: '常不训练：LLM 逐条判',
    middleHl: 'rubric',
  },
};

/** 面板的几何（SVG 坐标，y 向下）：方块的 x、宽，普通行高、中间那一格的高、行距、上边距，中间那一格里每行文字的行距 */
export const RMP = { W: 200, BOX_X: 2, BOX_W: 196, ROW_H: 22, MID_H: 52, GAP: 10, TOP: 4, LINE: 15 } as const;

/** 五行（输入、中间、出分、读数、训练）的顶边 y 和高 */
export const RMP_ROWS = (() => {
  const hs = [RMP.ROW_H, RMP.MID_H, RMP.ROW_H, RMP.ROW_H, RMP.ROW_H];
  let y = RMP.TOP;
  return hs.map((h) => {
    const r = { y, h };
    y += h + RMP.GAP;
    return r;
  });
})();

export const RMP_H = RMP_ROWS[4].y + RMP_ROWS[4].h + RMP.TOP;

/** 中间那一格里第 i 行（共 n 行）文字的基线 y：n 行在格子里竖直居中 */
export const midLineY = (i: number, n: number): number => {
  const mid = RMP_ROWS[1];
  return mid.y + mid.h / 2 + (i - (n - 1) / 2) * RMP.LINE;
};
