/**
 * rmsnorm-dyt「图示」：一个 token 的 8 维特征，第 6 个数（下标 5）是离群值，分别过 LayerNorm、RMSNorm 和 DyT。
 * 都取 γ = 1、β = 0，不带 ε（ε 只防止除以 0，不改变这里要看的东西）。
 */

/** 下标 ND_OUT 的位置放离群值，其余 7 个数固定 */
export const ND_BASE: readonly number[] = [0.6, -0.4, 0.9, -0.7, 0.3, 1, -0.5, 0.2];
export const ND_OUT = 5;
/** 读数里拿来对比的那个「小的数」：下标 2，值 0.9 */
export const ND_PROBE = 2;

export function ndInput(outlier: number): number[] {
  return ND_BASE.map((v, i) => (i === ND_OUT ? outlier : v));
}

export interface NdStats {
  mean: number;
  /** 标准差（有偏，除以 d） */
  sigma: number;
  /** 均方根 √mean(x²) */
  rms: number;
}

export function ndStats(x: number[]): NdStats {
  const d = x.length;
  const mean = x.reduce((s, v) => s + v, 0) / d;
  const ms = x.reduce((s, v) => s + v * v, 0) / d;
  return { mean, sigma: Math.sqrt(ms - mean * mean), rms: Math.sqrt(ms) };
}

export function layerNorm(x: number[]): number[] {
  const { mean, sigma } = ndStats(x);
  return x.map((v) => (v - mean) / sigma);
}

export function rmsNorm(x: number[]): number[] {
  const { rms } = ndStats(x);
  return x.map((v) => v / rms);
}

export const dyt = (x: number[], alpha: number): number[] => x.map((v) => Math.tanh(alpha * v));

export interface NdDemo {
  x: number[];
  stats: NdStats;
  ln: number[];
  rms: number[];
  dyt: number[];
}

export function ndDemo(outlier: number, alpha: number): NdDemo {
  const x = ndInput(outlier);
  return { x, stats: ndStats(x), ln: layerNorm(x), rms: rmsNorm(x), dyt: dyt(x, alpha) };
}

/** 两位小数，负号用 −；四舍五入成 0 的不带负号 */
export function ndFmt(v: number): string {
  const s = v.toFixed(2);
  return Number(s) === 0 ? '0.00' : s.replace('-', '−');
}

/**
 * 图的几何（SVG 坐标）：四排柱子（输入、LayerNorm、RMSNorm、DyT）共用一个纵轴比例尺，1.0 = U 像素，
 * 每排的范围是 [−DOWN, UP]；右边留出 μ、RMS 标签的位置。
 */
export const ND = { W: 262, X0: 66, STEP: 22, BAR: 14, U: 12, UP: 3, DOWN: 1.6, ROW: 64, TOP: 14 } as const;
export const ND_ROWS = 4;
export const ND_H = Math.ceil(ND.TOP + ND.UP * ND.U + (ND_ROWS - 1) * ND.ROW + ND.DOWN * ND.U + 6);
/** 每排零线的左右端点，和右边标签的 x */
export const ND_AXIS = { x1: ND.X0 - 4, x2: ND.X0 + 7 * ND.STEP + ND.BAR + 4, label: ND.X0 + 7 * ND.STEP + ND.BAR + 7 } as const;

/** 第 r 排（0 是输入）的零线 y */
export const ndBase = (r: number): number => ND.TOP + ND.UP * ND.U + r * ND.ROW;

/** 值 v 在第 r 排的 y */
export const ndY = (v: number, r: number): number => Number((ndBase(r) - v * ND.U).toFixed(2));

/** 一根柱子：高于 UP 的截断到 UP（clipped）；低于 −DOWN 说明图的范围设错了，直接报错 */
export function ndBar(v: number, r: number): { y: number; h: number; clipped: boolean } {
  if (v < -ND.DOWN) throw new Error(`ndBar: value ${v} is below −${ND.DOWN}`);
  const clipped = v > ND.UP;
  const h = Number((Math.abs(Math.min(v, ND.UP)) * ND.U).toFixed(2));
  return { y: Number((v >= 0 ? ndBase(r) - h : ndBase(r)).toFixed(2)), h, clipped };
}
