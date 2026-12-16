/**
 * moe-basics「图示」：16 个 token、最多 16 个 expert 的玩具路由，规则和 solutions/architectures/moe_basics.py 一样。
 * token 选 expert：每个 token 取打分最高的 k 个 expert；每个 expert 最多收 C = ⌈cf · k · T / E⌉ 个。
 * 先排所有 token 的第一选择，再排第二选择（GShard 2006.16668 的算法 1），同一轮按 token 顺序先到先得；超出容量的分配被丢掉，这个 token 少经过一个 expert。
 * expert 选 token（2202.09368）：先对每个 token 在 E 个 expert 上做 softmax，每个 expert 取概率最高的 C 个 token；不丢分配，但每个 token 分到几个 expert 不固定。
 * 示意：打分按下面的公式生成，不是真实模型的 router。
 */

export const MR_T = 16;
export const MR_E = [4, 8, 16] as const;
export const MR_K = [1, 2, 4] as const;

/** 第 t 个 token 对第 e 个 expert 的打分：一个固定的整数模式，再让编号小的 expert 略占便宜（示意的不均衡） */
export const toyScore = (t: number, e: number): number => (((t + 4) * (5 * e + 2)) % 19) / 4 - e / 16;

/** 容量 C = ⌈cf · k · T / E⌉ */
export const capacity = (tokens: number, experts: number, k: number, cf: number): number => Math.ceil((cf * k * tokens) / experts);

export interface Slot {
  token: number;
  kept: boolean;
}

export interface Routing {
  /** 每个 expert 的容量 */
  cap: number;
  /** 第 e 列：送到 expert e 的 token，按到达顺序（expert 选 token 时按 token 编号） */
  columns: Slot[][];
  /** 每个 token 实际经过的 expert 数 */
  perToken: number[];
  /** 被丢掉的分配数 */
  dropped: number;
  /** 一个 expert 都没分到的 token 数 */
  idle: number;
}

/** 每个 token 打分最高的 k 个 expert，按分数从高到低 */
export function topkExperts(t: number, experts: number, k: number): number[] {
  const ids = Array.from({ length: experts }, (_, e) => e);
  return ids.sort((a, b) => toyScore(t, b) - toyScore(t, a) || a - b).slice(0, k);
}

function summarize(cap: number, columns: Slot[][], dropped: number): Routing {
  const perToken = Array.from({ length: MR_T }, () => 0);
  for (const col of columns) for (const s of col) if (s.kept) perToken[s.token] += 1;
  return { cap, columns, perToken, dropped, idle: perToken.filter((n) => n === 0).length };
}

/** token 选 expert：先排第一选择、再排第二选择，同一轮按 token 顺序，超出容量的丢掉 */
export function tokenChoice(experts: number, k: number, cf: number): Routing {
  const cap = capacity(MR_T, experts, k, cf);
  const prefs = Array.from({ length: MR_T }, (_, t) => topkExperts(t, experts, k));
  const columns: Slot[][] = Array.from({ length: experts }, () => []);
  let dropped = 0;
  for (let r = 0; r < k; r++) {
    for (let t = 0; t < MR_T; t++) {
      const col = columns[prefs[t][r]];
      const kept = col.length < cap;
      if (!kept) dropped += 1;
      col.push({ token: t, kept });
    }
  }
  return summarize(cap, columns, dropped);
}

/** 每个 token 在前 E 个 expert 上的 softmax 概率 */
export function routerProbs(t: number, experts: number): number[] {
  const s = Array.from({ length: experts }, (_, e) => toyScore(t, e));
  const m = Math.max(...s);
  const ex = s.map((v) => Math.exp(v - m));
  const z = ex.reduce((a, b) => a + b, 0);
  return ex.map((v) => v / z);
}

/** expert 选 token：每个 expert 取概率最高的 C 个 token（C 超过 T 时取全部），列里按 token 编号排 */
export function expertChoice(experts: number, k: number, cf: number): Routing {
  const cap = capacity(MR_T, experts, k, cf);
  const probs = Array.from({ length: MR_T }, (_, t) => routerProbs(t, experts));
  const columns = Array.from({ length: experts }, (_, e) => {
    const ids = Array.from({ length: MR_T }, (_, t) => t);
    const picked = ids.sort((a, b) => probs[b][e] - probs[a][e] || a - b).slice(0, Math.min(cap, MR_T));
    return picked.sort((a, b) => a - b).map((token): Slot => ({ token, kept: true }));
  });
  return summarize(cap, columns, 0);
}

/** 几何（SVG 坐标）：上面每个 expert 一列格子（从下往上按到达顺序），下面一行是每个 token 经过的 expert 数 */
export const MR = {
  W: 360,
  X0: 30,
  X1: 354,
  TOP: 18,
  CELL_H: 10,
  ROWS: MR_T,
  BASE: 178,
  EXPERT_Y: 189,
  TOKEN_TITLE_Y: 205,
  CHIP_Y: 210,
  CHIP_H: 14,
  INDEX_Y: 233,
  H: 238,
} as const;
const r2 = (v: number): number => Math.round(v * 100) / 100;
export const colW = (experts: number): number => r2((MR.X1 - MR.X0) / experts);
export const colX = (experts: number, e: number): number => r2(MR.X0 + e * ((MR.X1 - MR.X0) / experts));
/** 一列里第 i 个格子（从 0 起，从下往上）的上边 */
export const cellY = (i: number): number => MR.BASE - (i + 1) * MR.CELL_H;
/** 容量线的高度：超出 16 格时画在顶上 */
export const capY = (cap: number): number => MR.BASE - Math.min(cap, MR.ROWS) * MR.CELL_H;
export const chipW = r2((MR.X1 - MR.X0) / MR_T);
export const chipX = (t: number): number => r2(MR.X0 + t * ((MR.X1 - MR.X0) / MR_T));

/** 初始值（滑块的位置）：token 选 expert，E = MR_E[1] = 8，k = MR_K[1] = 2，cf = 4 / 4 = 1.0 */
export const MR_INIT = { mode: 0, e: 1, k: 1, cf: 4 } as const;
