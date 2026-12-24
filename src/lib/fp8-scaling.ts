/**
 * fp8-training 的图（示意）：同一个激活矩阵 X 用四种粒度的 scale 转成 FP8（4 位指数、3 位尾数，最大 448）再转回来，离群通道越大，正常的值丢得越多。
 * X 是 256 × 256（token × 通道），每个值是 mulberry32（种子 1）的四个均匀数之和减 2（只用加减，Python 版逐位相同），第 20 个通道（列）乘上滑块的倍数。
 * 四种粒度：逐张量（整个 X 一个 scale）、1×128（每个 token 每 128 个通道一个，DeepSeek-V3 2412.19437 v2 §3.3.2 给激活用的）、
 * 128×128（每 128 个 token × 128 个通道一个，DeepSeek-V3 给权重用的，这里放在同一个 X 上只为比较）、微缩放 1×32（每个 token 每 32 个通道一个）。
 * 前三种的 scale γ = amax/448（位数按 FP32 记，这里用 64 位浮点算）；微缩放的 scale 照 2506.08027 v2 附录 A.1：amax/448 向上取到 2 的幂，存成 8 位的指数，范围 2^−127 到 2^127。
 * 一个值量化成 scale·e4m3(x/scale)；e4m3 读 src/lib/low-bit.ts（就近舍入、恰在中间取偶数、超过 448 截到 448）。
 * 读数只看离群通道以外的 256 × 255 = 65,280 个值（X 里没有恰好是 0 的值）：每个值的相对误差 |x̂ − x|/|x| 的平均（变成 0 的算 100%），以及变成 0 的个数。
 * 平均按行（token）、行内按列的次序一个一个加，solutions/distributed/fp8_training.py 的 figure_* 按同样的次序加，读数逐个相同。
 */
import { E4M3_MAX, e4m3 } from './low-bit';
import { mulberry32 } from './mulberry32';

export type F8Gran = 'tensor' | 'tile' | 'block' | 'mx';
export const F8_GRANS: readonly F8Gran[] = ['tensor', 'tile', 'block', 'mx'];
export const F8_NAMES: Record<F8Gran, string> = { tensor: '逐张量', tile: '1×128', block: '128×128', mx: '微缩放 1×32' };
/** X 的行数（token）、列数（通道）、种子、离群通道（从 0 数） */
export const F8_T = 256;
export const F8_C = 256;
export const F8_SEED = 1;
export const F8_OUT = 20;
/** 滑块的六档：离群通道乘上的倍数 */
export const F8_FS: readonly number[] = [1, 10, 100, 1000, 10000, 100000];
/** 滑块的初值（档的序号）：1,000 倍 */
export const F8_INIT = 3;
/** 每种粒度一块的形状（行 × 列）；逐张量的一块是整个矩阵 */
export const F8_SHAPE: Record<Exclude<F8Gran, 'tensor'>, readonly [number, number]> = { tile: [1, 128], block: [128, 128], mx: [1, 32] };
/** 一个 scale 的位数：FP32 32 位，微缩放的 8 位指数 */
export const F8_SCALE_BITS: Record<F8Gran, number> = { tensor: 32, tile: 32, block: 32, mx: 8 };

const checkGran = (g: F8Gran) => {
  if (!F8_GRANS.includes(g)) throw new Error(`the granularity is tensor, tile, block or mx, got ${g}`);
};
/** 滑块的档：0 到 5 的整数 */
const checkI = (i: number) => {
  if (!(Number.isInteger(i) && i >= 0 && i < F8_FS.length)) throw new Error(`the setting is an integer from 0 to ${F8_FS.length - 1}, got ${i}`);
};

const checkAmax = (amax: number) => {
  if (!(Number.isFinite(amax) && amax >= 0)) throw new Error(`amax must be a finite number >= 0, got ${amax}`);
};

/** 前三种粒度的 scale：γ = amax/448；一块全是 0、或 amax 不超过 224 × 2^−1074 而 amax/448 下溢成 0 时取 1（量化以后是 0，不会除以 0） */
export function f8Scale(amax: number): number {
  checkAmax(amax);
  const s = amax / E4M3_MAX;
  return s > 0 ? s : 1;
}

/** 微缩放的 scale：amax/448 向上取到 2 的幂（2506.08027 v2 附录 A.1），最小 2^−127、最大 2^127（8 位指数的范围）；全是 0 时取 2^−127 */
export function f8MxScale(amax: number): number {
  checkAmax(amax);
  const d = amax / E4M3_MAX;
  if (d === 0) return 2 ** -127;
  // 先用 log2 估，再按 2 的幂（精确）改正：要的是满足 2^e ≥ d 的最小整数 e
  let e = Math.ceil(Math.log2(d));
  if (2 ** (e - 1) >= d) e -= 1;
  if (2 ** e < d) e += 1;
  return 2 ** Math.min(127, Math.max(-127, e));
}

/** 一种粒度下每块的形状：逐张量是整个矩阵；矩阵的边上不够一块的地方，块就小一些 */
export function f8Block(g: F8Gran, rows: number, cols: number): readonly [number, number] {
  checkGran(g);
  if (!(Number.isInteger(rows) && rows > 0 && Number.isInteger(cols) && cols > 0)) throw new Error(`the shape must be positive integers, got ${rows} × ${cols}`);
  return g === 'tensor' ? [rows, cols] : F8_SHAPE[g];
}

/** 按行展开的 rows × cols 矩阵逐块量化再反量化：每块一个 scale，x̂ = scale·e4m3(x/scale)；返回 x̂ 和每块的 scale（块按行、行内按列排） */
export function f8Quant(x: readonly number[], rows: number, cols: number, g: F8Gran): { xh: number[]; scales: number[] } {
  const [br, bc] = f8Block(g, rows, cols);
  if (x.length !== rows * cols) throw new Error(`x must have rows × cols = ${rows * cols} values, got ${x.length}`);
  const xh = new Array<number>(x.length);
  const scales: number[] = [];
  for (let i0 = 0; i0 < rows; i0 += br)
    for (let j0 = 0; j0 < cols; j0 += bc) {
      const i1 = Math.min(rows, i0 + br);
      const j1 = Math.min(cols, j0 + bc);
      let amax = 0;
      for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) amax = Math.max(amax, Math.abs(x[i * cols + j]));
      const s = g === 'mx' ? f8MxScale(amax) : f8Scale(amax);
      scales.push(s);
      for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) xh[i * cols + j] = e4m3(x[i * cols + j] / s) * s;
    }
  return { xh, scales };
}

let base: number[] | null = null;
/** 没乘倍数的 X（按行展开）：每个值是四个均匀数之和减 2，在 [−2, 2) 里 */
export function f8Base(): readonly number[] {
  if (!base) {
    const r = mulberry32(F8_SEED);
    base = Array.from({ length: F8_T * F8_C }, () => r() + r() + r() + r() - 2);
  }
  return base;
}

/** 第 fi 档的 X：离群通道乘上 F8_FS[fi] */
export function f8Matrix(fi: number): number[] {
  checkI(fi);
  const f = F8_FS[fi];
  return f8Base().map((v, k) => (k % F8_C === F8_OUT ? v * f : v));
}

export interface F8Stat {
  /** 离群通道以外的值的平均相对误差 */
  err: number;
  /** 其中变成 0 的个数 */
  zero: number;
  /** scale 的个数 */
  scales: number;
}
export interface F8Stats {
  /** 参与平均的值的个数（离群通道以外的；X 里没有恰好是 0 的值，单元测试核对） */
  n: number;
  /** 整个 X 的 amax 和逐张量的 γ */
  amax: number;
  gamma: number;
  by: Record<F8Gran, F8Stat>;
}

const cache = new Map<number, F8Stats>();
/** 第 fi 档四种粒度的读数（算一次存起来） */
export function f8Stats(fi: number): F8Stats {
  const hit = cache.get(fi);
  if (hit) return hit;
  const x = f8Matrix(fi);
  let amax = 0;
  for (const v of x) amax = Math.max(amax, Math.abs(v));
  const by = {} as Record<F8Gran, F8Stat>;
  let n = 0;
  for (const g of F8_GRANS) {
    const { xh, scales } = f8Quant(x, F8_T, F8_C, g);
    let sum = 0;
    let zero = 0;
    n = 0;
    for (let k = 0; k < x.length; k++) {
      if (k % F8_C === F8_OUT) continue;
      n += 1;
      sum += Math.abs(xh[k] - x[k]) / Math.abs(x[k]);
      if (xh[k] === 0) zero += 1;
    }
    by[g] = { err: sum / n, zero, scales: scales.length };
  }
  const out = { n, amax, gamma: f8Scale(amax), by };
  cache.set(fi, out);
  return out;
}

/** 比例的读数：三位有效数字的百分数；只收 [10⁻⁸, 1]（再小 toPrecision 就写成指数了） */
export function f8Pct(r: number): string {
  if (!(r >= 1e-8 && r <= 1)) throw new Error(`a ratio in [1e-8, 1], got ${r}`);
  return `${(100 * r).toPrecision(3)}%`;
}

/** 三位有效数字；只收 [10⁻⁶, 999.5)（再小 toPrecision 就写成指数了，999.5 起舍入成 1.00e+3） */
export function f8P3(x: number): string {
  if (!(x >= 1e-6 && x < 999.5)) throw new Error(`a number in [1e-6, 999.5), got ${x}`);
  return x.toPrecision(3);
}

/** 非负整数，每三位一个逗号 */
export function f8Int(n: number): string {
  if (!(Number.isSafeInteger(n) && n >= 0)) throw new Error(`a non-negative safe integer, got ${n}`);
  return String(n).replace(/\B(?=(\d{3})+$)/g, ',');
}

function gcd(a: number, b: number): number {
  return b === 0 ? a : gcd(b, a % b);
}
/** 约分后的分数 a/b（分母是 1 时只写分子）；只收非负整数的分子和正整数的分母 */
export function f8Frac(num: number, den: number): string {
  if (!(Number.isInteger(num) && num >= 0)) throw new Error(`the numerator is a non-negative integer, got ${num}`);
  if (!(Number.isInteger(den) && den > 0)) throw new Error(`the denominator is a positive integer, got ${den}`);
  const g = gcd(num, den);
  return den / g === 1 ? String(num / g) : `${num / g}/${den / g}`;
}

export interface F8Row {
  err: string;
  zero: string;
  share: string;
  scales: string;
  bits: string;
}
export interface F8Readouts {
  f: string;
  n: string;
  gamma: string;
  by: Record<F8Gran, F8Row>;
}
/** 第 fi 档的读数：倍数、参与平均的个数、逐张量的 γ，和每种粒度的误差、变成 0 的个数和比例、scale 的个数、每个值摊的 scale 位数 */
export function f8Readouts(fi: number): F8Readouts {
  const st = f8Stats(fi);
  const by = {} as Record<F8Gran, F8Row>;
  for (const g of F8_GRANS) {
    const s = st.by[g];
    by[g] = { err: f8Pct(s.err), zero: f8Int(s.zero), share: f8Pct(s.zero / st.n), scales: f8Int(s.scales), bits: f8Frac(s.scales * F8_SCALE_BITS[g], F8_T * F8_C) };
  }
  return { f: f8Int(F8_FS[fi]), n: f8Int(st.n), gamma: f8P3(st.gamma), by };
}

/** 画板的几何：横轴是六档倍数，每档四根条；纵轴是平均相对误差，取对数，1% 到 100% */
export const F8X = {
  W: 400,
  H: 200,
  TITLE_Y: 14,
  /** 纵轴：100% 在 Y0，1% 在 Y1 */
  Y0: 26,
  Y1: 146,
  /** 横轴：第 i 档占 [X0 + i·GW, X0 + (i + 1)·GW] */
  X0: 40,
  GW: 59,
  BAR_W: 10,
  BAR_GAP: 2,
  TICK_Y: 158,
  NAME_Y: 172,
  LEGEND_Y: 192,
  CHIP_W: 10,
  CHIP_H: 8,
} as const;

/** 第 i 档、第 j 种粒度的条的左端：一档里四根条居中 */
export function f8xBarX(i: number, j: number): number {
  checkI(i);
  if (!(Number.isInteger(j) && j >= 0 && j < F8_GRANS.length)) throw new Error(`the granularity index is an integer from 0 to ${F8_GRANS.length - 1}, got ${j}`);
  const inner = F8_GRANS.length * F8X.BAR_W + (F8_GRANS.length - 1) * F8X.BAR_GAP;
  return F8X.X0 + i * F8X.GW + (F8X.GW - inner) / 2 + j * (F8X.BAR_W + F8X.BAR_GAP);
}

/** 第 i 档的左端和中线（横轴的刻度放在中线上） */
export function f8xLeft(i: number): number {
  checkI(i);
  return F8X.X0 + i * F8X.GW;
}
export const f8xMid = (i: number): number => f8xLeft(i) + F8X.GW / 2;

/** 误差 r 在纵轴上的纵坐标（两位小数）：log10(100r) 从 0 到 2 对应 Y1 到 Y0；只收 [0.01, 1] */
export function f8xY(r: number): number {
  if (!(r >= 0.01 && r <= 1)) throw new Error(`an error in [0.01, 1], got ${r}`);
  return Number((F8X.Y1 - (Math.log10(100 * r) / 2) * (F8X.Y1 - F8X.Y0)).toFixed(2));
}
