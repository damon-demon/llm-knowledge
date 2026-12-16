/**
 * parallel-thinking「图示」：几条推理同时走的三种做法。
 * 独立采样：3 条推理互不相见，各自写到答案，最后对答案投票。
 * 原生 fork–join：一条序列里先写共享的前缀，再分成两个分支（互相看不见），最后写汇总，汇总读得到前面所有的 token。
 * 多轮汇总：每一轮 3 个候选各走 3 步，再由一次汇总读全部候选写出新的起点，共 2 轮。
 * 示意：长度、答案都是假设的，只用来比较关键路径、总步数和聚合方式。
 */

export type ParKind = 'vote' | 'forkjoin' | 'rounds';
export const PAR_KINDS: readonly ParKind[] = ['vote', 'forkjoin', 'rounds'];

/** 独立采样：3 条推理的长度和各自的答案 */
export const VOTE_LENS: readonly number[] = [4, 6, 5];
export const VOTE_ANSWERS: readonly string[] = ['A', 'B', 'A'];

/** 原生 fork–join：前缀 2 个 token，两个分支 3 个、2 个，汇总 2 个 */
export const FJ: { prefix: number; branches: readonly number[]; join: number } = { prefix: 2, branches: [3, 2], join: 2 };

/** 多轮汇总：2 轮，每轮 3 个候选，每个候选 3 步，每轮最后汇总一次（算 1 步） */
export const ROUNDS = 2;
export const CANDS = 3;
export const STEPS = 3;

/** 投票：得票最多的答案和票数（并列时先出现的赢） */
export function voteWinner(answers: readonly string[] = VOTE_ANSWERS): { answer: string; votes: number } {
  const counts = new Map<string, number>();
  for (const a of answers) counts.set(a, (counts.get(a) ?? 0) + 1);
  let best = { answer: '', votes: 0 };
  for (const [answer, votes] of counts) if (votes > best.votes) best = { answer, votes };
  return best;
}

/** 每个 token 属于哪一段：前缀 −1，第 b 个分支 b，汇总 = 分支的个数（和 parallel_thinking.py 的 segments 一样） */
export function fjSegments(prefix: number = FJ.prefix, branches: readonly number[] = FJ.branches, join: number = FJ.join): number[] {
  return [...Array(prefix).fill(-1), ...branches.flatMap((n, b) => Array(n).fill(b)), ...Array(join).fill(branches.length)];
}

/** fork–join 的注意力 mask：mask[i][j] 为 true 表示第 i 个 token 看得见第 j 个（和 fork_join_mask 一样） */
export function fjMask(prefix: number = FJ.prefix, branches: readonly number[] = FJ.branches, join: number = FJ.join): boolean[][] {
  const seg = fjSegments(prefix, branches, join);
  const J = branches.length;
  return seg.map((si, i) => seg.map((sj, j) => j <= i && (sj === -1 || si === sj || si === J)));
}

/** fork–join 的位置编号：每个分支都从前缀之后的同一个位置开始，汇总从最长分支走到的位置接着往下（和 fork_join_positions 一样） */
export function fjPositions(prefix: number = FJ.prefix, branches: readonly number[] = FJ.branches, join: number = FJ.join): number[] {
  const start = prefix + Math.max(...branches);
  return [
    ...Array.from({ length: prefix }, (_, i) => i),
    ...branches.flatMap((n) => Array.from({ length: n }, (_, i) => prefix + i)),
    ...Array.from({ length: join }, (_, i) => start + i),
  ];
}

/** 关键路径：从题目到答案要串行生成几步（决定延迟） */
export function criticalPath(kind: ParKind): number {
  if (kind === 'vote') return Math.max(...VOTE_LENS);
  if (kind === 'forkjoin') return FJ.prefix + Math.max(...FJ.branches) + FJ.join;
  return ROUNDS * (STEPS + 1);
}

/** 一共生成几步（决定总算力） */
export function totalSteps(kind: ParKind): number {
  if (kind === 'vote') return VOTE_LENS.reduce((a, b) => a + b, 0);
  if (kind === 'forkjoin') return FJ.prefix + FJ.branches.reduce((a, b) => a + b, 0) + FJ.join;
  return ROUNDS * (CANDS * STEPS + 1);
}

/** 几何（SVG 坐标，y 向下）。投票和多轮汇总：最上面是题目，下面一行一步；fork–join：一个 9 × 9 的 mask，下面一行位置编号 */
export const PAR = {
  W: 150,
  X0: 16,
  NODE_W: 30,
  NODE_H: 10,
  COL_GAP: 14,
  ROW_GAP: 5,
  Q_H: 14,
  TOP: 22,
  /** mask 的格子边长、空隙、左上角 */
  CELL: 10,
  GAP: 1,
  MX: 26,
  MY: 12,
} as const;
export const parX = (col: number): number => PAR.X0 + col * (PAR.NODE_W + PAR.COL_GAP);
export const parY = (row: number): number => PAR.TOP + row * (PAR.NODE_H + PAR.ROW_GAP);
/** 三列方块的总宽 */
export const PAR_SPAN = 3 * PAR.NODE_W + 2 * PAR.COL_GAP;
/** 投票框所在的行：最长那条推理的答案之后 */
export const VOTE_ROW = Math.max(...VOTE_LENS) + 1;
/** 多轮汇总里第 r 轮的第一行、汇总那一行 */
export const roundRow = (r: number): number => r * (STEPS + 1);
export const synthRow = (r: number): number => roundRow(r) + STEPS;
/** mask 里第 i 行（列）的左上角 */
export const cellXY = (i: number): number => i * (PAR.CELL + PAR.GAP);
/** mask 的边长、位置编号那一行的 y */
export const MASK_SIZE = fjSegments().length * (PAR.CELL + PAR.GAP) - PAR.GAP;
export const POS_Y = PAR.MY + MASK_SIZE + 9;
/** 每个面板的高：投票和多轮汇总到最后一个框的下边，fork–join 到位置编号那一行 */
export function parH(kind: ParKind): number {
  if (kind === 'forkjoin') return POS_Y + 8;
  const last = kind === 'vote' ? VOTE_ROW : synthRow(ROUNDS - 1);
  return parY(last) + PAR.NODE_H + 2 + 4;
}
