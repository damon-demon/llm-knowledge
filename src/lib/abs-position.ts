import { mulberry32 } from './mulberry32';

/** absolute-position 的图的设定：嵌入 d = 32 维（16 对），base b = 10⁴；热图画位置 0 到 31，曲线画偏移 Δ = 0 到 63 */
export const AP_D = 32;
export const AP_BASE = 10000;
export const AP_ROWS = 32;
export const AP_DELTAS = 64;
/** 「随机投影」的 W_Q、W_K：单位阵加上 ε 乘上 [−1, 1) 里的随机数，随机数来自固定种子的 mulberry32（先 W_Q 后 W_K，都按行） */
export const AP_SEED = 2;
export const AP_EPS = 0.2;
/** 「投影」开关的两档、它们的联动 key，和「位置 m」滑块的初值 */
export const AP_PROJ_NAMES: readonly string[] = ['不投影', '随机投影'];
export const AP_KEYS: readonly string[] = ['dot', 'proj'];
export const AP_PROJ_INIT = 0;
export const AP_M_INIT = 8;

function checkD(d: number) {
  if (!(Number.isInteger(d) && d >= 2 && d % 2 === 0)) throw new Error(`d must be a positive even integer, got ${d}`);
}
function checkBase(base: number) {
  if (!(base > 1)) throw new Error(`the base b must be greater than 1, got ${base}`);
}

/** 第 i 对的角频率 ωᵢ = b^(−2i/d)：第 0 对是 1，第 d/2 − 1 对是 b^(−(d−2)/d) */
export function apOmega(i: number, d: number, base: number): number {
  checkD(d);
  checkBase(base);
  if (!(Number.isInteger(i) && i >= 0 && i < d / 2)) throw new Error(`pair index must be in [0, ${d / 2 - 1}], got ${i}`);
  return base ** ((-2 * i) / d);
}

/** 位置 m 的 sinusoidal 编码（d 维）：第 2i 维是 sin(m ωᵢ)，第 2i + 1 维是 cos(m ωᵢ) */
export function apPE(m: number, d: number, base: number): number[] {
  if (!(Number.isInteger(m) && m >= 0)) throw new Error(`the position must be a non-negative integer, got ${m}`);
  checkD(d);
  checkBase(base);
  const out: number[] = [];
  for (let i = 0; i < d / 2; i++) {
    const a = m * apOmega(i, d, base);
    out.push(Math.sin(a), Math.cos(a));
  }
  return out;
}

/** 两个向量的余弦 a·b/(|a||b|) */
export function apCosine(a: number[], b: number[]): number {
  if (a.length !== b.length || a.length === 0) throw new Error(`two vectors of the same positive length, got ${a.length} and ${b.length}`);
  let ab = 0;
  let aa = 0;
  let bb = 0;
  for (let j = 0; j < a.length; j++) {
    ab += a[j] * b[j];
    aa += a[j] * a[j];
    bb += b[j] * b[j];
  }
  if (!(aa > 0 && bb > 0)) throw new Error('the cosine of a zero vector is undefined');
  return ab / Math.sqrt(aa * bb);
}

/** 「随机投影」的两个 d × d 矩阵：W = I + ε(2u − 1)，u 依次取自 mulberry32(seed)，先填 W_Q 再填 W_K，都按行 */
export function apProjections(d: number, seed: number, eps: number): { wq: number[][]; wk: number[][] } {
  checkD(d);
  if (!(eps >= 0 && Number.isFinite(eps))) throw new Error(`the perturbation size must be a non-negative finite number, got ${eps}`);
  const rand = mulberry32(seed);
  const mat = () => Array.from({ length: d }, (_, r) => Array.from({ length: d }, (_, c) => (r === c ? 1 : 0) + eps * (2 * rand() - 1)));
  const wq = mat();
  const wk = mat();
  return { wq, wk };
}

const matVec = (w: number[][], x: number[]) => w.map((row) => row.reduce((s, v, j) => s + v * x[j], 0));
const PROJ = apProjections(AP_D, AP_SEED, AP_EPS);

function checkProj(proj: number) {
  if (!(proj === 0 || proj === 1)) throw new Error(`the projection switch is 0 or 1, got ${proj}`);
}
function checkRow(m: number) {
  if (!(Number.isInteger(m) && m >= 0 && m < AP_ROWS)) throw new Error(`position ${m} out of range`);
}

/** 曲线：Δ = 0 到 AP_DELTAS − 1 上 q_m 和 k_{m+Δ} 的余弦；不投影时 q、k 就是两个位置的编码，随机投影时各乘上 W_Q、W_K */
export function apCurve(proj: number, m: number): number[] {
  checkProj(proj);
  checkRow(m);
  const q = apPE(m, AP_D, AP_BASE);
  const qq = proj ? matVec(PROJ.wq, q) : q;
  return Array.from({ length: AP_DELTAS }, (_, delta) => {
    const k = apPE(m + delta, AP_D, AP_BASE);
    return apCosine(qq, proj ? matVec(PROJ.wk, k) : k);
  });
}

/** 图下面的读数：Δ = 0 处的余弦、曲线最高点的 Δ、和 m = 0 的曲线最多差多少（三位小数），框出的那一行的平方和 */
export function apReadouts(proj: number, m: number) {
  const c = apCurve(proj, m);
  const ref = apCurve(proj, 0);
  let top = 0;
  for (let k = 1; k < c.length; k++) if (c[k] > c[top]) top = k;
  const gap = Math.max(...c.map((x, k) => Math.abs(x - ref[k])));
  const sq = apPE(m, AP_D, AP_BASE).reduce((s, x) => s + x * x, 0);
  return { name: AP_PROJ_NAMES[proj], key: AP_KEYS[proj], m, c0: c[0].toFixed(3), top, gap: gap.toFixed(3), sq: sq.toFixed(3) };
}

/** 图的几何：上面是 32 行 × 32 列的热图，下面是余弦曲线（纵轴 0 到 1），横轴每个 Δ 占 DX */
export const APX = {
  W: 400,
  H: 254,
  X0: 50,
  CW: 10,
  RH: 3,
  HY: 22,
  CY: 146,
  CH: 70,
  DX: 5,
  NAME_X: 4,
  TICK_Y: 230,
  LEGEND_Y: 248,
} as const;

/** 热图第 j 列的左边 */
export function apxCol(j: number): number {
  if (!(Number.isInteger(j) && j >= 0 && j < AP_D)) throw new Error(`dimension ${j} out of range`);
  return APX.X0 + j * APX.CW;
}
/** 热图第 m 行的上边 */
export function apxRow(m: number): number {
  checkRow(m);
  return APX.HY + m * APX.RH;
}
/** 曲线上偏移 Δ 的 x */
export function apxX(delta: number): number {
  if (!(Number.isInteger(delta) && delta >= 0 && delta < AP_DELTAS)) throw new Error(`offset ${delta} out of range`);
  return APX.X0 + delta * APX.DX;
}
/** 余弦 v 的 y：1 在 CY，0 在 CY + CH（算出来的 1 可能多出末位，留 10⁻⁹） */
export function apxY(v: number): number {
  if (!(v >= 0 && v <= 1 + 1e-9)) throw new Error(`a cosine in [0, 1], got ${v}`);
  return Number((APX.CY + (1 - Math.min(v, 1)) * APX.CH).toFixed(2));
}
/** 热图一格的填色比例 (值 + 1)/2，三位小数 */
export function apxFill(x: number): number {
  if (!(x >= -1 - 1e-12 && x <= 1 + 1e-12)) throw new Error(`a value in [-1, 1], got ${x}`);
  return Number(((x + 1) / 2).toFixed(3));
}
