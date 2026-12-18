/**
 * mdp-bellman「图示」：4×4 的网格世界上做值迭代，再在 LLM 的确定树上倒推。
 * 网格：右上角是终点（走进去 +1），它下面是陷阱（走进去 −1），两格都是终止状态、价值为 0；走进别的格子 −0.04（撞墙留在原地也算一步）。
 * 每个动作 0.8 的概率走向想去的方向，0.1、0.1 滑向两侧；γ = 0.9。V₀ = 0，每轮同步地更新所有格子（用上一轮的 V，不是边算边用）。
 * 树：词表只有 a、b 两个 token，回答长 3 个 token，转移确定（把 token 接在后面），reward 只在写完时给，γ = 1。
 * 和 solutions/rl-basics/mdp_bellman.py 一一对应。
 */

export const MB_N = 4;
export const MB_CELLS = MB_N * MB_N;
/** 终点和陷阱的格子编号（行优先，从 0 起） */
export const MB_GOAL = 3;
export const MB_TRAP = 7;
export const MB_STEP = -0.04;
export const MB_GAMMA = 0.9;
export const MB_SLIP = 0.1;
/** 动作：上、下、左、右 */
export const MB_ARROWS = ['↑', '↓', '←', '→'] as const;
const MOVES: [number, number][] = [
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
];
/** 每个动作滑向的两侧 */
const SIDES: [number, number][] = [
  [2, 3],
  [2, 3],
  [0, 1],
  [0, 1],
];

export const mbTerminal = (s: number): boolean => s === MB_GOAL || s === MB_TRAP;

/** 走进格子 s 得到的 reward */
export const mbReward = (s: number): number => (s === MB_GOAL ? 1 : s === MB_TRAP ? -1 : MB_STEP);

/** 从 s 朝方向 a 走一格，出界就留在原地 */
export function mbMove(s: number, a: number): number {
  const r = Math.floor(s / MB_N) + MOVES[a][0];
  const c = (s % MB_N) + MOVES[a][1];
  return r >= 0 && r < MB_N && c >= 0 && c < MB_N ? r * MB_N + c : s;
}

/** 在 s 选动作 a 以后，下一格和它的概率（终止状态不再动） */
export function mbTransitions(s: number, a: number): [number, number][] {
  if (mbTerminal(s)) return [[s, 1]];
  return [
    [mbMove(s, a), 1 - 2 * MB_SLIP],
    [mbMove(s, SIDES[a][0]), MB_SLIP],
    [mbMove(s, SIDES[a][1]), MB_SLIP],
  ];
}

/** Q(s, a) = Σ_s′ P(s′|s, a) (走进 s′ 的 reward + γ V(s′))；终止状态的 Q 是 0 */
export function mbQ(V: number[], s: number, a: number): number {
  if (mbTerminal(s)) return 0;
  return mbTransitions(s, a).reduce((q, [t, p]) => q + p * (mbReward(t) + MB_GAMMA * V[t]), 0);
}

/** 一轮同步的 Bellman 最优备份：V_{k+1}(s) = max_a Q_k(s, a)，右边全用上一轮的 V_k */
export function mbBackup(V: number[]): number[] {
  return V.map((_, s) => Math.max(...MB_ARROWS.map((_, a) => mbQ(V, s, a))));
}

/** 上确界范数 ‖x − y‖∞ */
export const supDist = (x: number[], y: number[]): number => x.reduce((m, v, i) => Math.max(m, Math.abs(v - y[i])), 0);

/** V₀ 到 V_k，V₀ = 0 */
export function mbHistory(k: number): number[][] {
  const out = [new Array<number>(MB_CELLS).fill(0)];
  for (let i = 0; i < k; i++) out.push(mbBackup(out[i]));
  return out;
}

/** 值迭代到残差 ‖V_k − V_{k−1}‖∞ 小于 tol：返回 V 和用了几轮 */
export function mbSolve(tol: number): { V: number[]; iters: number } {
  let V = new Array<number>(MB_CELLS).fill(0);
  for (let k = 1; k <= 10000; k++) {
    const next = mbBackup(V);
    const res = supDist(next, V);
    V = next;
    if (res < tol) return { V, iters: k };
  }
  throw new Error('value iteration did not converge');
}

/** V*：迭代到残差小于 1e-13 */
export const MB_VSTAR: number[] = mbSolve(1e-13).V;

/** 对 V 贪心的策略：每格取 Q 最大的动作，并列取编号小的；终止状态是 −1 */
export function mbGreedy(V: number[]): number[] {
  return V.map((_, s) => {
    if (mbTerminal(s)) return -1;
    let best = 0;
    for (let a = 1; a < MB_ARROWS.length; a++) if (mbQ(V, s, a) > mbQ(V, s, best)) best = a;
    return best;
  });
}

/** 网格的 5 步：V₀、V₁、V₂、V₅、V*（第 5 步加贪心的箭头） */
export const MB_GRID_K = [0, 1, 2, 5] as const;

export interface GridReadout {
  k: number;
  /** Bellman 残差 ‖V_k − V_{k−1}‖∞（k = 0 时没有） */
  residual: number | null;
  /** 离 V* 的误差 ‖V_k − V*‖∞ */
  error: number;
  /** γ^k ‖V₀ − V*‖∞ */
  bound: number;
}

export function mbReadout(k: number): GridReadout {
  const h = mbHistory(k);
  const err0 = supDist(h[0], MB_VSTAR);
  return { k, residual: k === 0 ? null : supDist(h[k], h[k - 1]), error: supDist(h[k], MB_VSTAR), bound: MB_GAMMA ** k * err0 };
}

/* ---------- LLM 的确定树 ---------- */

export const MB_VOCAB = ['a', 'b'] as const;
export const MB_DEPTH = 3;
/** 8 条长度 3 的回答的 reward，按 aaa、aab、…、bbb 的顺序 */
export const MB_LEAF = [0.2, 0.6, 0.1, 0.9, 0.5, 0.4, 0.7, 0.3] as const;

/** 前缀（如 'ab'）在它那一层里的编号：a = 0、b = 1，按二进制读 */
export const mbIndex = (prefix: string): number => [...prefix].reduce((i, t) => 2 * i + (t === 'b' ? 1 : 0), 0);

/** 树上倒推：写完的前缀返回 reward，否则 V*(前缀) = max(V*(前缀 a), V*(前缀 b)) */
export function mbStar(prefix: string): number {
  if (prefix.length === MB_DEPTH) return MB_LEAF[mbIndex(prefix)];
  return Math.max(...MB_VOCAB.map((t) => mbStar(prefix + t)));
}

/** 均匀策略（a、b 各 1/2）下的 V^π：子节点的平均 */
export function mbUniform(prefix: string): number {
  if (prefix.length === MB_DEPTH) return MB_LEAF[mbIndex(prefix)];
  return MB_VOCAB.reduce((s, t) => s + mbUniform(prefix + t), 0) / MB_VOCAB.length;
}

/** 从根起每步取 V* 大的 token（并列取 a）得到的回答 */
export function mbBestPath(): string {
  let p = '';
  while (p.length < MB_DEPTH) p += mbStar(p + 'b') > mbStar(p + 'a') ? 'b' : 'a';
  return p;
}

/** 每一层的前缀，从根（空串）到叶子 */
export const mbLevel = (d: number): string[] =>
  Array.from({ length: 2 ** d }, (_, i) =>
    Array.from({ length: d }, (_, j) => MB_VOCAB[(i >> (d - 1 - j)) & 1]).join(''),
  );

/* ---------- 几何 ---------- */

/** 画板 320 × 206；网格每格 44，左上角在 (12, 14)；右边是转移的示意；树的四层在 y = 22、70、118、166 */
export const MB = { W: 320, H: 206, GX: 12, GY: 14, CELL: 44, LEG_X: 218, TREE_Y: [22, 70, 118, 166], LEAF_DX: 38, LEAF_X0: 27, NODE_W: 30, NODE_H: 15 } as const;

export const mbCellX = (s: number): number => MB.GX + (s % MB_N) * MB.CELL;
export const mbCellY = (s: number): number => MB.GY + Math.floor(s / MB_N) * MB.CELL;

/** 节点的横坐标：叶子等距，往上一层取两个子节点的中点 */
export function mbNodeX(prefix: string): number {
  const span = 2 ** (MB_DEPTH - prefix.length);
  const first = mbIndex(prefix) * span;
  return MB.LEAF_X0 + MB.LEAF_DX * (first + (span - 1) / 2);
}

/** 下标、上标的数字：V₅、γ⁵ */
export const mbSub = (k: number): string => [...String(k)].map((d) => '₀₁₂₃₄₅₆₇₈₉'[Number(d)]).join('');
export const mbSup = (k: number): string => [...String(k)].map((d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)]).join('');

/** 读数：三位小数；格子里两位 */
export const mbFmt = (v: number): string => v.toFixed(3);
export const mbCell = (v: number): string => (Math.abs(v) < 0.005 ? '0' : v.toFixed(2)).replace('-', '−');
