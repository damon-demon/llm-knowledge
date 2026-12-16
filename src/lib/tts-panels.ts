/**
 * test-time-scaling「图示」：同样花 12 步推理，三种花法。纵向是时间，一行是一步。
 * 顺序：一条轨迹走 12 步（中途回头检查、修改）；并行：3 条轨迹各 4 步，最后投票或挑一条；
 * 搜索：每一层生成 3 个候选步骤，验证器打分，只保留最高的一个往下走，共 4 层。
 * 示意：步数、分数都是假设的，只用来比较关键路径的长短和验证器的用量。
 */

export type TtsKind = 'seq' | 'par' | 'search';

/** 三种花法共用的预算：12 步 */
export const BUDGET = 12;
/** 并行的轨迹数，也是搜索每一层的候选数 */
export const WIDTH = 3;
/** 并行和搜索的深度：12 / 3 = 4 */
export const DEPTH = BUDGET / WIDTH;

/** 搜索时验证器给每一层 3 个候选的分（示意），每层保留最高的一个 */
export const SEARCH_SCORES = [
  [0.6, 0.8, 0.3],
  [0.7, 0.4, 0.9],
  [0.5, 0.85, 0.2],
  [0.9, 0.6, 0.4],
];
/** 顺序扩展回头检查、修改的那一步（从 0 起） */
export const REVISE_ROW = 6;

export interface TtsNode {
  row: number;
  col: number;
  /** 搜索时被剪掉的候选 */
  pruned: boolean;
  /** 搜索时验证器的分 */
  score?: number;
}

/** 每一层保留的候选（分最高的） */
export const keptCol = (row: number): number => SEARCH_SCORES[row].indexOf(Math.max(...SEARCH_SCORES[row]));

/** 三种花法各自的 12 个步骤 */
export function ttNodes(kind: TtsKind): TtsNode[] {
  if (kind === 'seq') return Array.from({ length: BUDGET }, (_, row) => ({ row, col: 1, pruned: false }));
  const nodes: TtsNode[] = [];
  for (let row = 0; row < DEPTH; row++)
    for (let col = 0; col < WIDTH; col++)
      nodes.push(kind === 'par' ? { row, col, pruned: false } : { row, col, pruned: col !== keptCol(row), score: SEARCH_SCORES[row][col] });
  return nodes;
}

/** 关键路径：从题目到答案要串行走几步（决定延迟） */
export const criticalPath = (kind: TtsKind): number => (kind === 'seq' ? BUDGET : DEPTH);

/** 验证器打分的次数：顺序不用；并行用 Best-of-N 挑时给每条轨迹打一次分（投票时为 0）；搜索给每个候选打一次分 */
export const verifierCalls = (kind: TtsKind): number => (kind === 'seq' ? 0 : kind === 'par' ? WIDTH : BUDGET);

/** 几何（SVG 坐标，y 向下）：最上面是题目，下面一行一步，再下面是答案（并行是投票框），最后是「出答案」的虚线 */
export const TT = {
  W: 150,
  X0: 16,
  NODE_W: 30,
  NODE_H: 10,
  COL_GAP: 14,
  ROW_GAP: 5,
  Q_H: 14,
  TOP: 22,
} as const;
export const ttX = (col: number): number => TT.X0 + col * (TT.NODE_W + TT.COL_GAP);
export const ttY = (row: number): number => TT.TOP + row * (TT.NODE_H + TT.ROW_GAP);
/** 答案框（并行是投票框）所在的行：所有步骤之后的下一行 */
export const answerRow = (kind: TtsKind): number => criticalPath(kind);
/** 出答案的时刻：答案框下面 6 个单位 */
export const finishY = (kind: TtsKind): number => ttY(answerRow(kind)) + TT.NODE_H + 2 + 6;
/** 每个面板的高：到「出答案」的虚线和它下面的文字为止。宽和比例尺相同，所以三个面板里一行的高度一样 */
export const ttH = (kind: TtsKind): number => finishY(kind) + 16;
/** 三列方块的总宽 */
export const TT_SPAN = WIDTH * TT.NODE_W + (WIDTH - 1) * TT.COL_GAP;
