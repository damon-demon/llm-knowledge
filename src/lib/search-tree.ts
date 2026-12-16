/**
 * bon-beam-mcts「图示」：同一棵三层、每步两个候选的玩具解答树，每一步有一个 PRM 分（这一步正确的概率，示意）。
 * 节点名的每个前缀是它的一个祖先：'b1x' 是第一步 b、第二步 b1、第三步 b1x。前缀的分取到这一步为止的步级分的 min。
 * Best-of-N 在 4 条完整解答里挑；beam search 每层只留前缀分最高的 width 个；MCTS 按 UCT 选、展开一个新节点、用前缀分估值、沿路回传。
 * 这些函数和 solutions/reasoning/bon_beam_mcts.py 一一对应。
 */

export const CHILDREN: Record<string, string[]> = {
  '': ['a', 'b'],
  a: ['a1', 'a2'],
  b: ['b1', 'b2'],
  a1: ['a1x', 'a1y'],
  a2: ['a2x', 'a2y'],
  b1: ['b1x', 'b1y'],
  b2: ['b2x', 'b2y'],
};
/** PRM 给每一步的分（示意） */
export const STEP: Record<string, number> = {
  a: 0.9, b: 0.7,
  a1: 0.8, a2: 0.5, b1: 0.85, b2: 0.3,
  a1x: 0.3, a1y: 0.4, a2x: 0.6, a2y: 0.2, b1x: 0.9, b1y: 0.5, b2x: 0.7, b2y: 0.1,
};
/** 最终答案正确的两条解答 */
export const CORRECT = new Set(['b1x', 'b2x']);
export const LEAVES = ['a1x', 'a1y', 'a2x', 'a2y', 'b1x', 'b1y', 'b2x', 'b2y'];
/** Best-of-N 采到的 4 条完整解答 */
export const BON_SAMPLES = ['a1x', 'a2y', 'b1x', 'b2y'];
export const BEAM_WIDTH = 2;
/** UCT 的探索系数 */
export const UCT_C = 1;
/** 图里画的是 MCTS 的第几次迭代（之前已经做了 MCTS_ITER − 1 次） */
export const MCTS_ITER = 6;

/** 从第一步到 node 每一步的分 */
export const pathScores = (node: string): number[] => Array.from({ length: node.length }, (_, i) => STEP[node.slice(0, i + 1)]);
/** 前缀的分：到这一步为止的步级分取 min（prm_orm.py 的 prm_aggregate(…, "min")） */
export const prefixScore = (node: string): number => Math.min(...pathScores(node));

/** Best-of-N：完整解答里前缀分最高的一条（并列时取先出现的） */
export function bestOfN(cands: string[]): string {
  return cands.reduce((best, c) => (prefixScore(c) > prefixScore(best) ? c : best));
}

export interface BeamTrace {
  /** 每一层展开出的候选 */
  expanded: string[][];
  /** 每一层保留下来的前缀 */
  kept: string[][];
  best: string;
}

/** beam search：每一层展开所有保留前缀的子节点，按前缀分从高到低排（稳定排序），只留前 width 个 */
export function beamSearch(width: number): BeamTrace {
  let beam = [''];
  const expanded: string[][] = [];
  const kept: string[][] = [];
  while (CHILDREN[beam[0]]) {
    const cands = beam.flatMap((node) => CHILDREN[node]);
    expanded.push(cands);
    beam = [...cands].sort((x, y) => prefixScore(y) - prefixScore(x)).slice(0, width);
    kept.push(beam);
  }
  return { expanded, kept, best: beam[0] };
}

/** UCT：平均价值加探索项；没访问过的子节点是无穷大 */
export function uctScore(q: number, n: number, parentN: number, c = UCT_C): number {
  if (n === 0) return Infinity;
  return q + c * Math.sqrt(Math.log(parentN) / n);
}

export interface MctsState {
  n: Record<string, number>;
  w: Record<string, number>;
}

export interface MctsStep {
  /** 这次迭代从根往下选到的节点（最后一个是新展开的） */
  path: string[];
  /** 每个被选的节点在它的兄弟里的 UCT 分（选它的那一刻） */
  uct: Record<string, number>[];
  /** 新节点的估值（它的前缀分） */
  value: number;
}

const q = (s: MctsState, node: string) => (s.n[node] ? s.w[node] / s.n[node] : 0);

/** 做一次 MCTS 迭代：选择、扩展、估值、回传；返回这次选了什么，并就地更新 state */
export function mctsIterate(s: MctsState, c = UCT_C): MctsStep {
  let node = '';
  const path: string[] = [];
  const uct: Record<string, number>[] = [];
  while (CHILDREN[node]) {
    const parentN = s.n[node] ?? 0;
    const scores = Object.fromEntries(CHILDREN[node].map((ch) => [ch, uctScore(q(s, ch), s.n[ch] ?? 0, parentN, c)]));
    uct.push(scores);
    node = CHILDREN[node].reduce((best, ch) => (scores[ch] > scores[best] ? ch : best));
    path.push(node);
    if (!s.n[node]) break;
  }
  const value = prefixScore(node);
  s.n[''] = (s.n[''] ?? 0) + 1;
  for (const v of path) {
    s.n[v] = (s.n[v] ?? 0) + 1;
    s.w[v] = (s.w[v] ?? 0) + value;
  }
  return { path, uct, value };
}

/** 从空树开始做 iters 次迭代后的状态 */
export function mctsAfter(iters: number, c = UCT_C): MctsState {
  const s: MctsState = { n: {}, w: {} };
  for (let i = 0; i < iters; i++) mctsIterate(s, c);
  return s;
}

/** 分数的读数：去掉前导 0，最多两位小数（.7、.85） */
export const sFmt = (v: number): string => (Math.round(v * 100) / 100).toFixed(2).replace(/^0/, '').replace(/0$/, '');

/** 几何：根在最上面，往下三层；叶子等距排开，上层节点在它的两个子节点中间 */
export const ST = { W: 176, ROW: [10, 46, 82, 118], NODE_H: 14, LEAF_W: 18, NODE_W: 30, LEAF_GAP: 22, MARK_Y: 142 } as const;
export const ST_H = 162;
export const depthOf = (node: string): number => node.length;
export function stX(node: string): number {
  if (node.length === 3) return ST.LEAF_GAP / 2 + LEAVES.indexOf(node) * ST.LEAF_GAP;
  const kids = CHILDREN[node];
  return (stX(kids[0]) + stX(kids[1])) / 2;
}
export const nodeW = (node: string): number => (node.length === 3 ? ST.LEAF_W : ST.NODE_W);
