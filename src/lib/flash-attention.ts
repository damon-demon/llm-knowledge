/**
 * flash-attention「图示」：8 个 token、块长 2、head 维度 d = 2 的玩具 attention，分 6 步看 FlashAttention 怎样少读写 HBM。
 * 分数表 FA_S 是随手取的（示意）：FA_S[r][c] 就是第 r 个 query 对第 c 个 key 的 qᵀk / √d。
 * HBM 读写按「数」计、不乘每个数的字节数。标准实现照 2205.14135 的 Algorithm 0（S、P 各写一遍、读一遍）；
 * 分块实现照 2307.08691 的 Algorithm 1（外层循环 Q 块，每个 Q 块把要算的 K、V 块各读一遍，O 和每行的 logsumexp 各写一次）。
 * 和 solutions/inference/flash_attention.py 配同一张分数表时，第 6、7 行的 logsumexp、split-KV 每段的 logsumexp
 * 和 causal 时算的块数都一样（test_flash_attention.py）。
 */
export const FA_N = 8;
export const FA_BLOCK = 2;
export const FA_D = 2;
export const FA_S: readonly (readonly number[])[] = [
  [0.5, 1.0, 0.0, 1.5, 0.5, 2.0, 1.0, 0.0],
  [1.5, 0.0, 1.0, 0.5, 0.0, 1.0, 2.5, 0.5],
  [0.0, 0.5, 2.0, 1.0, 1.5, 0.0, 0.5, 1.0],
  [1.0, 2.0, 0.5, 0.0, 1.0, 0.5, 0.0, 2.0],
  [2.0, 0.5, 1.0, 1.5, 0.0, 1.0, 0.5, 1.5],
  [0.5, 1.5, 0.0, 1.0, 2.0, 0.5, 1.0, 0.0],
  [1.0, 0.5, 0.5, 0.0, 2.5, 1.0, 1.5, 0.5],
  [0.0, 1.0, 2.0, 0.5, 1.0, 0.5, 3.0, 1.5],
];
/** 第 ②③ 步画的 Q 块（第 6、7 行）；第 ⑥ 步拿第 7 行当 decode 的新 token */
export const FA_Q_BLOCK = 3;
export const FA_DECODE_ROW = 7;

/** n 个位置按块长 b 切成几块（最后一块可以不满） */
export const nBlocks = (n: number, b: number): number => Math.ceil(n / b);
/** 第 j 块有几个位置 */
export const blockLen = (j: number, n: number, b: number): number => Math.min((j + 1) * b, n) - j * b;

export interface StandardTraffic {
  /** 读 Q、K、V 和写 O：4Nd */
  qkvo: number;
  /** S、P 各写一遍、读一遍：4N² */
  sp: number;
  total: number;
}
/** 标准实现的 HBM 读写：读 Q、K 算 S、写 S；读 S 算 P、写 P；读 P、V 算 O、写 O */
export function standardTraffic(n: number, d: number): StandardTraffic {
  const qkvo = 4 * n * d;
  const sp = 4 * n * n;
  return { qkvo, sp, total: qkvo + sp };
}

/** Q 块 i 要算几个 K、V 块：causal 时算到这个 Q 块最后一行能看到的最后一个 key 所在的块为止，后面的整块跳过 */
export function kvBlocks(i: number, n: number, bq: number, bk: number, causal: boolean): number {
  const all = nBlocks(n, bk);
  if (!causal) return all;
  // 这个 Q 块最后一行的位置（最后一个 Q 块不满时会超过 n − 1，外面的 min 截到全部 K、V 块）
  const last = (i + 1) * bq - 1;
  return Math.min(Math.floor(last / bk) + 1, all);
}

/** 一共算几对（Q 块，K/V 块） */
export function pairCount(n: number, bq: number, bk: number, causal: boolean): number {
  let pairs = 0;
  for (let i = 0; i < nBlocks(n, bq); i++) pairs += kvBlocks(i, n, bq, bk, causal);
  return pairs;
}

export interface TiledTraffic {
  q: number;
  /** 每算一对块读一遍这个 K、V 块 */
  kv: number;
  o: number;
  /** 每行一个 logsumexp */
  lse: number;
  total: number;
}
/** FlashAttention-2 循环顺序下的 HBM 读写：Q 读一遍，K、V 每算一对块读一遍，O 写一遍，每行写一个 logsumexp */
export function tiledTraffic(n: number, d: number, bq: number, bk: number, causal: boolean): TiledTraffic {
  let kv = 0;
  for (let i = 0; i < nBlocks(n, bq); i++) for (let j = 0; j < kvBlocks(i, n, bq, bk, causal); j++) kv += 2 * blockLen(j, n, bk) * d;
  const q = n * d;
  const o = n * d;
  return { q, kv, o, lse: n, total: q + kv + o + n };
}

export const logsumexp = (xs: readonly number[]): number => {
  const m = Math.max(...xs);
  return m + Math.log(xs.reduce((a, x) => a + Math.exp(x - m), 0));
};

export interface OnlineStep {
  /** 读的是第几个 K、V 块 */
  j: number;
  /** 这一块里最大的分数和它的位置 */
  blockMax: number;
  argmax: number;
  /** 读完这一块以后的 m、ℓ */
  m: number;
  l: number;
  /** 读这一块时旧的 ℓ 和 O 乘上的 exp(m_旧 − m_新)；第一块之前 m = −∞，系数是 0 */
  scale: number;
}
/** 一行分数一块一块读进来的在线 softmax：每块之后的 m、ℓ，最后每行存下的 logsumexp = m + log ℓ */
export function onlineRow(scores: readonly number[], bk: number): { steps: OnlineStep[]; lse: number } {
  let m = -Infinity;
  let l = 0;
  const steps: OnlineStep[] = [];
  for (let j = 0; j < nBlocks(scores.length, bk); j++) {
    const blk = scores.slice(j * bk, (j + 1) * bk);
    const blockMax = Math.max(...blk);
    const mNew = Math.max(m, blockMax);
    const scale = Math.exp(m - mNew);
    l = scale * l + blk.reduce((a, s) => a + Math.exp(s - mNew), 0);
    m = mNew;
    steps.push({ j, blockMax, argmax: j * bk + blk.indexOf(blockMax), m, l, scale });
  }
  return { steps, lse: m + Math.log(l) };
}
/** 真正发生的 rescale：第一块以后 m 变大的那几步 */
export const rescales = (steps: readonly OnlineStep[]): OnlineStep[] => steps.filter((s) => s.j > 0 && s.scale < 1);

export interface SplitKv {
  /** 每段自己的 logsumexp */
  parts: number[];
  /** 合并后的 logsumexp：各段 logsumexp 再取一次 logsumexp */
  lse: number;
  /** 每段输出的权重 exp(lse_段 − lse)，加起来是 1 */
  weights: number[];
}
/** decode 的 split-KV：一个 query 的分数切成长 bk 的段，每段各算 logsumexp，再按 logsumexp 合并 */
export function splitKv(scores: readonly number[], bk: number): SplitKv {
  const parts = Array.from({ length: nBlocks(scores.length, bk) }, (_, j) => logsumexp(scores.slice(j * bk, (j + 1) * bk)));
  const lse = logsumexp(parts);
  return { parts, lse, weights: parts.map((p) => Math.exp(p - lse)) };
}

export type LoopOrder = 'fa1' | 'fa2';
/** 两种循环顺序：fa1 外层 K、V 块、内层 Q 块（2205.14135 Algorithm 1），fa2 外层 Q 块、内层 K、V 块（2307.08691 Algorithm 1） */
export function loopTrace(order: LoopOrder, t: number): { visit: number[][]; oWrites: number } {
  const visit = Array.from({ length: t }, () => Array<number>(t).fill(0));
  let k = 0;
  let oWrites = 0;
  for (let a = 0; a < t; a++) {
    for (let b = 0; b < t; b++) {
      const [i, j] = order === 'fa1' ? [b, a] : [a, b];
      visit[i][j] = ++k;
      // FlashAttention：每算一对块，这个 Q 块的 O（还有 ℓ、m）都写回 HBM
      if (order === 'fa1') oWrites++;
    }
    // FlashAttention-2：一个 Q 块读完所有 K、V 块才写一次 O
    if (order === 'fa2') oWrites++;
  }
  return { visit, oWrites };
}

/**
 * 一个格子怎么画：hbm 整个写进 HBM、idle 这一步不看、todo 还没读到、tile 正在 SRAM 里算、
 * done 算过了、max 让 m 变大的那个分数（触发 rescale）、mask causal 遮掉的格子、skip 整块跳过的块里的格子
 */
export type FaCell = 'hbm' | 'idle' | 'todo' | 'tile' | 'done' | 'max' | 'mask' | 'skip';
export type FaLayout = 'grid' | 'order' | 'decode';

export interface FaFrame {
  layout: FaLayout;
  /** grid 布局时 8 × 8 个格子，cells[r][c]：第 r 个 query、第 c 个 key */
  cells: FaCell[][];
  /** 格子里写出分数的行 */
  numbered: number[];
}

export const FA_STEP_COUNT = 6;

const fill = (kind: FaCell): FaCell[][] => Array.from({ length: FA_N }, () => Array<FaCell>(FA_N).fill(kind));
const qRows = (i: number): number[] => Array.from({ length: blockLen(i, FA_N, FA_BLOCK) }, (_, k) => i * FA_BLOCK + k);

/** 第 step 步（从 0 起）怎么画 */
export function frameAt(step: number): FaFrame {
  if (!(Number.isInteger(step) && step >= 0 && step < FA_STEP_COUNT)) throw new Error(`step ${step} out of range`);
  const rows = qRows(FA_Q_BLOCK);
  if (step === 0) return { layout: 'grid', cells: fill('hbm'), numbered: [] };
  if (step === 1) {
    const cells = fill('idle');
    for (const r of rows) for (let c = 0; c < FA_N; c++) cells[r][c] = c < FA_BLOCK ? 'tile' : 'todo';
    return { layout: 'grid', cells, numbered: rows };
  }
  if (step === 2) {
    const cells = fill('idle');
    for (const r of rows) {
      for (let c = 0; c < FA_N; c++) cells[r][c] = 'done';
      for (const s of rescales(onlineRow(FA_S[r], FA_BLOCK).steps)) cells[r][s.argmax] = 'max';
    }
    return { layout: 'grid', cells, numbered: rows };
  }
  if (step === 3) {
    const cells = fill('done');
    for (let r = 0; r < FA_N; r++) {
      const i = Math.floor(r / FA_BLOCK);
      for (let c = 0; c < FA_N; c++) {
        if (Math.floor(c / FA_BLOCK) >= kvBlocks(i, FA_N, FA_BLOCK, FA_BLOCK, true)) cells[r][c] = 'skip';
        else if (c > r) cells[r][c] = 'mask';
      }
    }
    return { layout: 'grid', cells, numbered: [] };
  }
  return { layout: step === 4 ? 'order' : 'decode', cells: fill('idle'), numbered: step === 5 ? [FA_DECODE_ROW] : [] };
}

/**
 * 几何（SVG 坐标）。grid：左边一列是 Q 块的标签，上面是「K、V 块」和每块的编号，8 × 8 个格子，块和块之间空得宽一些。
 * order：左右两个 4 × 4 的小格子图，上面两行标题。decode：只画第 7 行，下面是每段的括号、logsumexp 和合并。
 */
export const FX = {
  W: 300,
  H: 236,
  X0: 56,
  Y0: 28,
  HEAD_T: 10,
  HEAD_Y: 22,
  CELL: 22,
  GAP: 2,
  BGAP: 6,
  M_CELL: 20,
  M_GAP: 3,
  M_X: [46, 196],
  M_Y: 78,
  M_T1: 44,
  M_T2: 58,
  D_HEAD_Y: 52,
  D_Y: 62,
  D_LSE_Y: 106,
  D_BOX_Y: 154,
  D_BOX_W: 132,
  D_BOX_H: 22,
} as const;
export const faX = (c: number): number => FX.X0 + c * (FX.CELL + FX.GAP) + Math.floor(c / FA_BLOCK) * (FX.BGAP - FX.GAP);
export const faY = (r: number): number => FX.Y0 + r * (FX.CELL + FX.GAP) + Math.floor(r / FA_BLOCK) * (FX.BGAP - FX.GAP);
/** 一个块的宽（2 个格子加中间的缝） */
export const FA_BW = FA_BLOCK * FX.CELL + (FA_BLOCK - 1) * FX.GAP;
/** 8 个格子的总宽 */
export const FA_GRID = faX(FA_N - 1) + FX.CELL - FX.X0;
/** 小格子图第 k 格的左上角（左图 g = 0，右图 g = 1） */
export const mX = (g: number, j: number): number => FX.M_X[g] + j * (FX.M_CELL + FX.M_GAP);
export const mY = (i: number): number => FX.M_Y + i * (FX.M_CELL + FX.M_GAP);
export const FA_MINI = nBlocks(FA_N, FA_BLOCK) * FX.M_CELL + (nBlocks(FA_N, FA_BLOCK) - 1) * FX.M_GAP;

/** 读数：分数一位小数，m、ℓ、logsumexp、系数和权重三位 */
export const f1 = (x: number): string => x.toFixed(1);
export const f3 = (x: number): string => x.toFixed(3);
