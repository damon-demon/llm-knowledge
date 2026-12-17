/**
 * diffusion-lm「图示」：masked diffusion LM 用低置信度重遮（low-confidence remasking）生成一段 8 个 token 的回答。
 * 每一轮模型对所有被遮住的位置同时给出预测和置信度（预测 token 的概率），按计划揭开 ⌊L·k/N⌋ − ⌊L·(k−1)/N⌋ 个置信度最高的，
 * 其余重新遮住；揭开的 token 以后不再改。block 模式把回答切成长 4 的块，块和块之间从左到右，块内同样去噪。
 * 置信度是一张固定的表（示意）：模型按「回答里已经揭开了几个 token」查表，DLM_CONF[r][p] 是揭开 2r 个时位置 p 的置信度，
 * 已经揭开的位置的值不会被用到（填 0.99，揭开的位置要是没排除掉就会被重新选中）。第 0 轮位置 2 猜成「今」，置信度很低，不会被揭开。
 * 和 solutions/architectures/diffusion_lm.py 的 remask_sample 配同一个玩具模型时，每一轮揭开的位置一样（test_diffusion_lm.py）。
 */

export const DLM_PROMPT = '周末做什么？';
export const DLM_ANSWER: readonly string[] = ['我', '们', '明', '天', '去', '公', '园', '。'];
/** 回答长度、去噪的轮数、block 模式的块长 */
export const DLM_L = 8;
export const DLM_STEPS = 4;
export const DLM_BLOCK = 4;
/** 揭开 2r 个 token 时每个位置的置信度（r = 0, 1, 2, 3） */
export const DLM_CONF: readonly (readonly number[])[] = [
  [0.62, 0.41, 0.35, 0.3, 0.38, 0.33, 0.45, 0.9],
  [0.99, 0.85, 0.4, 0.55, 0.48, 0.52, 0.7, 0.99],
  [0.99, 0.99, 0.58, 0.8, 0.62, 0.88, 0.75, 0.95],
  [0.99, 0.99, 0.75, 0.99, 0.93, 0.99, 0.9, 0.99],
];
/** 唯一的错误预测：什么都还没揭开时，位置 2 猜成「今」 */
export const DLM_WRONG = { r: 0, p: 2, token: '今' } as const;

export function predOf(r: number, p: number): string {
  return r === DLM_WRONG.r && p === DLM_WRONG.p ? DLM_WRONG.token : DLM_ANSWER[p];
}

/** 第 k 轮（从 1 起，共 steps 轮）揭开几个：⌊len·k/steps⌋ − ⌊len·(k−1)/steps⌋ */
export function commitCount(k: number, steps: number, len: number): number {
  return Math.floor((len * k) / steps) - Math.floor((len * (k - 1)) / steps);
}

export type DlmMode = 'full' | 'block';

export interface Round {
  /** 这一轮模型看得见的回答位置数（block 模式只看到当前块为止） */
  visible: number;
  /** 这一轮预测的位置（当前块里还遮着的），和预测、置信度 */
  pred: { p: number; token: string; conf: number }[];
  /** 这一轮揭开的位置，从小到大 */
  keep: number[];
  /** 这一轮以后回答的样子：null 是 [MASK]，undefined 是 block 模式里还没生成的块 */
  after: (string | null | undefined)[];
}

/** 跑一遍采样器：full 是整段一起去噪 DLM_STEPS 轮，block 是每块 DLM_STEPS / 块数 轮 */
export function runSampler(mode: DlmMode): Round[] {
  const block = mode === 'full' ? DLM_L : DLM_BLOCK;
  const nBlocks = DLM_L / block;
  const perBlock = DLM_STEPS / nBlocks;
  const x: (string | null)[] = Array(DLM_L).fill(null);
  const rounds: Round[] = [];
  for (let b = 0; b < nBlocks; b++) {
    const s = b * block;
    const e = s + block;
    for (let k = 1; k <= perBlock; k++) {
      const r = Math.floor(x.filter((t) => t !== null).length / 2);
      const masked = Array.from({ length: e - s }, (_, i) => s + i).filter((p) => x[p] === null);
      const pred = masked.map((p) => ({ p, token: predOf(r, p), conf: DLM_CONF[r][p] }));
      const n = commitCount(k, perBlock, block);
      const keep = [...pred].sort((a, c) => c.conf - a.conf).slice(0, n).map((q) => q.p).sort((a, c) => a - c);
      for (const p of keep) x[p] = predOf(r, p);
      rounds.push({ visible: e, pred, keep, after: x.map((t, p) => (p < e ? t : undefined)) });
    }
  }
  return rounds;
}

/** 一个格子怎么画：mask 遮着、pred 预测（top 是这一轮会留下的、wrong 是猜错的）、new 这一轮揭开、done 以前揭开、none 还没生成 */
export type DlmCell = 'mask' | 'pred' | 'top' | 'wrong' | 'new' | 'done' | 'none';

export interface Row {
  label: string;
  cells: { p: number; kind: DlmCell; text: string; conf?: number }[];
}

export interface Frame {
  rows: Row[];
  /** 已揭开几个、模型前向几次、每次算几个回答位置；block 是否画块 */
  done: number;
  calls: number;
  width: number;
  block: boolean;
}

export const DLM_STEP_COUNT = 5;

const maskRow = (label: string): Row => ({ label, cells: DLM_ANSWER.map((_, p) => ({ p, kind: 'mask', text: '[M]' })) });

function afterRow(label: string, rd: Round): Row {
  return {
    label,
    cells: rd.after.map((t, p) => {
      if (t === undefined) return { p, kind: 'none', text: '' };
      if (t === null) return { p, kind: 'mask', text: '[M]' };
      return { p, kind: rd.keep.includes(p) ? 'new' : 'done', text: t };
    }),
  };
}

/** 第 step 步（从 0 起）画哪几行、读数是多少 */
export function frameAt(step: number): Frame {
  if (!(Number.isInteger(step) && step >= 0 && step < DLM_STEP_COUNT)) throw new Error(`step ${step} out of range`);
  const full = runSampler('full');
  const first = full[0];
  const predRow: Row = {
    label: '第 1 轮预测',
    cells: first.pred.map((q) => ({
      p: q.p,
      kind: first.keep.includes(q.p) ? 'top' : q.token !== DLM_ANSWER[q.p] ? 'wrong' : 'pred',
      text: q.token,
      conf: q.conf,
    })),
  };
  const count = (rd: Round) => rd.after.filter((t) => t !== null && t !== undefined).length;
  if (step === 0) return { rows: [maskRow('开始')], done: 0, calls: 0, width: DLM_L, block: false };
  if (step === 1) return { rows: [maskRow('开始'), predRow], done: 0, calls: 1, width: DLM_L, block: false };
  if (step === 2) return { rows: [maskRow('开始'), predRow, afterRow('第 1 轮后', first)], done: count(first), calls: 1, width: DLM_L, block: false };
  if (step === 3) return { rows: full.map((rd, i) => afterRow(`第 ${i + 1} 轮后`, rd)), done: count(full[full.length - 1]), calls: full.length, width: DLM_L, block: false };
  const blk = runSampler('block');
  return { rows: blk.map((rd, i) => afterRow(`第 ${i + 1} 轮后`, rd)), done: count(blk[blk.length - 1]), calls: blk.length, width: DLM_BLOCK, block: true };
}

/** 几何（SVG 坐标）：最上面一行是提示，下面一行是位置编号（block 模式换成两个块的括号），再往下最多 4 行状态 */
export const DL = {
  W: 350,
  X0: 60,
  CW: 32,
  G: 4,
  PROMPT_Y: 11,
  IDX_Y: 27,
  Y0: 34,
  CH: 24,
  RG: 14,
  H: 182,
} as const;
export const dlX = (p: number): number => DL.X0 + p * (DL.CW + DL.G);
export const dlY = (row: number): number => DL.Y0 + row * (DL.CH + DL.RG);
/** 8 个格子的总宽 */
export const DL_GRID = dlX(DLM_L - 1) + DL.CW - DL.X0;
