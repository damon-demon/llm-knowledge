/**
 * training-stability 页 Explorable 的数据：16 个 token 的玩具词表和一组固定的 logit z，整体乘 s、加 c 以后是 z′ = s·z + c；正确的 token 是 z 最大的那个（第 2 个，从 0 数）。
 * 读数都按公式算：log Z = log Σ exp z′_j（先减最大值）、交叉熵 log Z − z′_y、z-loss c_z·(log Z)²、两者对每个 logit 的梯度 softmax(z′) − y 和 2c_z·log Z·softmax(z′)，
 * 以及最大的 |z′| 处 BF16 相邻两个数的间距：|x| 在 [2^e, 2^(e+1)) 里时是 2^(e−7)（BF16 的尾数有 7 位）。
 * 和 solutions/pretraining/training_stability.py 一一对应：同样的 logit、同样的公式；Python 用 float64 的 torch 张量算。
 */
import { softmax } from './load-balance';

export const ZL_LOGITS = [1.35, -0.6, 2.4, 0.15, -1.8, 0.9, -0.25, 1.1, -2.5, 0.4, -1.15, 1.9, -0.9, 0.65, -0.05, -1.45] as const;
export const ZL_TARGET = 2;

/** 平移 c：−32 到 8，每格 4，初值 0 */
export const ZL_SHIFTS: number[] = Array.from({ length: 11 }, (_, i) => -32 + 4 * i);
export const ZL_SHIFT_INIT = 8;
/** 缩放 s：0.5 到 3，每格 0.5，初值 1 */
export const ZL_SCALES: number[] = Array.from({ length: 6 }, (_, i) => 0.5 * (i + 1));
export const ZL_SCALE_INIT = 1;
/** z-loss 的系数 c_z，初值 10⁻⁴（PaLM 用的值） */
export const ZL_CZ = [0, 1e-5, 1e-4, 1e-3] as const;
export const ZL_CZ_LABEL = ['0', '10⁻⁵', '10⁻⁴', '10⁻³'] as const;
export const ZL_CZ_INIT = 2;

/** z′ = s·z + c */
export const zlLogits = (s: number, c: number): number[] => ZL_LOGITS.map((z) => s * z + c);

/** log Σ exp v_j，先减掉最大值再取 exp，logit 很大时也不溢出 */
export function zlLogZ(v: readonly number[]): number {
  const m = Math.max(...v);
  return m + Math.log(v.reduce((a, x) => a + Math.exp(x - m), 0));
}

/** |x| 在 [2^e, 2^(e+1)) 里的 e；log2 的结果在 2 的幂附近可能差一点，按 2 的幂再校正一次 */
export function bf16Exponent(x: number): number {
  const a = Math.abs(x);
  if (!(a > 0 && Number.isFinite(a))) throw new Error(`x = ${x} must be finite and non-zero`);
  let e = Math.floor(Math.log2(a));
  if (2 ** e > a) e -= 1;
  else if (2 ** (e + 1) <= a) e += 1;
  return e;
}

/** BF16 在 x 处相邻两个数的间距：2^(e−7) */
export const bf16Spacing = (x: number): number => 2 ** (bf16Exponent(x) - 7);

export interface ZlStats {
  z: number[];
  logZ: number;
  ce: number;
  zloss: number;
  p: number[];
  ceGrad: number[];
  zGrad: number[];
  zGradSum: number;
  maxAbs: number;
  e: number;
  spacing: number;
}

export function zlStats(s: number, c: number, cz: number): ZlStats {
  const z = zlLogits(s, c);
  const logZ = zlLogZ(z);
  const p = softmax(z);
  const maxAbs = Math.max(...z.map(Math.abs));
  const e = bf16Exponent(maxAbs);
  return {
    z,
    logZ,
    ce: logZ - z[ZL_TARGET],
    zloss: cz * logZ ** 2,
    p,
    ceGrad: p.map((q, j) => q - (j === ZL_TARGET ? 1 : 0)),
    zGrad: p.map((q) => 2 * cz * logZ * q),
    zGradSum: 2 * cz * logZ,
    maxAbs,
    e,
    spacing: 2 ** (e - 7),
  };
}

const MINUS = '−';
/** d 位小数，负数用减号 */
export function zlFix(v: number, d: number): string {
  const t = Math.abs(v).toFixed(d);
  return v < 0 && Number(t) !== 0 ? `${MINUS}${t}` : t;
}

const SUP: Record<string, string> = { '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹', '-': '⁻' };
const pow10 = (k: number) => `10${[...String(k)].map((d) => SUP[d]).join('')}`;

/** 三位有效数字的科学记数法，如 −2.49×10⁻³；0 写成 0 */
export function zlSci(v: number): string {
  if (v === 0) return '0';
  const a = Math.abs(v);
  let e = Math.floor(Math.log10(a));
  let m = (e < 0 ? a * 10 ** -e : a / 10 ** e).toFixed(2);
  if (m === '10.00') {
    e += 1;
    m = '1.00';
  }
  return `${v < 0 ? MINUS : ''}${m}×${pow10(e)}`;
}

/** 平移的读法：−32、0、+8 */
export const zlShift = (c: number): string => (c > 0 ? `+${c}` : zlFix(c, 0));

/** [2^e, 2^(e+1)) 写成 [16, 32) */
export const zlRange = (e: number): string => `[${2 ** e}, ${2 ** (e + 1)})`;

/**
 * 几何：上面是数轴（−40 到 16），16 个 z′ 画成短竖线，log Z 画成一条警示色的竖线；下面两行条形是交叉熵和 z-loss 对每个 logit 的梯度。
 * 交叉熵那一行的刻度固定（梯度是 1 时 24 个单位），z-loss 那一行按本行最大的条形缩放。
 */
export const ZLX = { W: 340, X0: 22, X1: 318, AXIS: 46, ROW1: 118, ROW2: 194, BAR: 24, H: 222 } as const;
export const ZLX_RANGE = [-40, 16] as const;
export const ZLX_TICKS = [-40, -32, -24, -16, -8, 0, 8, 16] as const;

const r2 = (v: number) => Number(v.toFixed(2));

export function zlxX(v: number): number {
  const [lo, hi] = ZLX_RANGE;
  if (!(v >= lo && v <= hi)) throw new Error(`z = ${v} outside [${lo}, ${hi}]`);
  return r2(ZLX.X0 + ((v - lo) / (hi - lo)) * (ZLX.X1 - ZLX.X0));
}

/** 第 j 个条形的中心 */
export const zlxSlot = (j: number): number => r2(ZLX.X0 + ((j + 0.5) * (ZLX.X1 - ZLX.X0)) / ZL_LOGITS.length);

/** 一个条形：值 v 按 v/scale·BAR 画，正的朝上；scale 是 0 时高度是 0 */
export function zlxBar(v: number, scale: number, base: number): { y: number; h: number } {
  const h = scale > 0 ? r2((Math.abs(v) / scale) * ZLX.BAR) : 0;
  return { y: v > 0 ? r2(base - h) : base, h };
}
