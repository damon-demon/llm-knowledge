/**
 * moe-fine-grained-shared「图示」：同样 8 份 FFN 参数、每个 token 激活 2 份，三种切法。
 * 常规：8 个 expert，每个 token 选 2 个。
 * 细粒度（DeepSeekMoE，2401.06066）：每个 expert 切成 4 份，32 个 expert、选 8 个，激活参数不变，组合多得多。
 * 细粒度 + 共享：从 32 个里隔离 1 个共享 expert，每个 token 都经过它；剩下 31 个路由 expert 选 7 个。
 * 示意：被选中的 expert 是挑出来的，只说明个数；组合数和参数份数按规则精确算出。
 */

export type FineKind = 'coarse' | 'fine' | 'shared';
export const FINE_KINDS: readonly FineKind[] = ['coarse', 'fine', 'shared'];

export interface FineSpec {
  /** 每个 expert 切成几份（细粒度切分的 m） */
  split: number;
  /** 路由 expert 的个数和每个 token 选几个 */
  routed: number;
  k: number;
  /** 共享 expert 的个数（每个 token 都经过） */
  shared: number;
  /** 这一个 token 选中的路由 expert（小方块的编号，共享 expert 是 0 号） */
  picked: readonly number[];
}

export const FINE: Record<FineKind, FineSpec> = {
  coarse: { split: 1, routed: 8, k: 2, shared: 0, picked: [1, 6] },
  fine: { split: 4, routed: 32, k: 8, shared: 0, picked: [2, 5, 11, 12, 18, 23, 25, 30] },
  shared: { split: 4, routed: 31, k: 7, shared: 1, picked: [5, 11, 12, 18, 23, 25, 30] },
};

/** 组合数 C(n, k)：每一步乘完都是整数，到 C(64, 8) 都精确 */
export function choose(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
}

/** 一个 token 能走的路由组合数：共享 expert 每个 token 都经过，不算在组合里 */
export const combos = (s: FineSpec): number => choose(s.routed, s.k);

/** 以「原来一个 expert」为 1 份：总参数、每个 token 激活的参数 */
export const totalUnits = (s: FineSpec): number => (s.routed + s.shared) / s.split;
export const activeUnits = (s: FineSpec): number => (s.k + s.shared) / s.split;

/** 千位分隔的整数 */
export const thousands = (n: number): string => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');

/** 几何（SVG 坐标）：2 行 × 4 列的大方块是常规的 8 个 expert；细粒度时每个大方块切成 2 × 2 的小方块 */
export const FG = {
  W: 150,
  X0: 8,
  BIG_W: 30,
  BIG_H: 28,
  BIG_GAP: 4,
  SMALL_GAP: 2,
  TOP: 4,
} as const;
export const FG_SMALL_W = (FG.BIG_W - FG.SMALL_GAP) / 2;
export const FG_SMALL_H = (FG.BIG_H - FG.SMALL_GAP) / 2;
export const FG_H = FG.TOP + 2 * FG.BIG_H + FG.BIG_GAP + 4;
export const bigX = (b: number): number => FG.X0 + (b % 4) * (FG.BIG_W + FG.BIG_GAP);
export const bigY = (b: number): number => FG.TOP + Math.floor(b / 4) * (FG.BIG_H + FG.BIG_GAP);
/** 第 s 个小方块：属于第 ⌊s / 4⌋ 个大方块，在里面按左上、右上、左下、右下排 */
export const smallX = (s: number): number => bigX(Math.floor(s / 4)) + (s % 2) * (FG_SMALL_W + FG.SMALL_GAP);
export const smallY = (s: number): number => bigY(Math.floor(s / 4)) + Math.floor((s % 4) / 2) * (FG_SMALL_H + FG.SMALL_GAP);
