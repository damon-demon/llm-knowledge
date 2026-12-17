/**
 * weight-quantization「图示」：8 个输出通道 × 32 个输入通道的玩具权重，输入通道 21 的那一列放大 4 倍（离群的一列）；
 * 64 个 token 的玩具激活，输入通道 6 放大 8 倍（激活大的通道），通道之间有一个共同的分量（相关）。
 * 对称量化：每 group 个权重（按行展开、沿输入维度连续）共用一个 scale = 组里绝对值的最大值 / qmax，qmax = 2^(b−1) − 1，
 * 就近舍入（正好一半时取偶数，和 NumPy 的 np.round 一样）再截断到 [−qmax, qmax]。
 * GPTQ（2210.17323 算法 1，不做 lazy batch）：H = 2XᵀX 加平均对角线 1% 的阻尼，取 H⁻¹ 的上三角 Cholesky 因子 U，
 * 按列的顺序逐列量化，这一列的误差除以 U[j][j]、按 U 的第 j 行补偿到后面的列；scale 按原始权重先定好。
 * AWQ（2306.00978）：输入通道 j 放大 s_j = mean|x_j|^α，量化 w·s 再除以 s，α 取 0, 0.05, …, 0.95 里输出误差最小的（论文还搜截断，这里不做）。
 * 和 solutions/inference/weight_quantization.py 是同一套规则。示意：数据按公式生成，不是真实模型的权重和激活。
 */

export const WQ_R = 8;
export const WQ_C = 32;
export const WQ_T = 64;
/** 权重放大 4 倍的输入通道、激活放大 8 倍的输入通道 */
export const WQ_COL_W = 21;
export const WQ_COL_X = 6;

const PHI = 0.6180339887498949;
const PLASTIC = 0.7548776662466927;
const SQRT2M1 = 0.4142135623730951;
const frac = (x: number): number => x - Math.floor(x);

/** 玩具权重：(−0.5, 0.5) 里按黄金分割取的数，输入通道 21 乘 4 */
export function toyWeights(): number[][] {
  return Array.from({ length: WQ_R }, (_, i) =>
    Array.from({ length: WQ_C }, (_, j) => 0.5 * (2 * frac((i * WQ_C + j + 1) * PHI) - 1) * (j === WQ_COL_W ? 4 : 1)),
  );
}

/** 玩具激活（每行一个 token）：各自的分量 u 加上所有通道共有的 1.5·v·m，输入通道 6 乘 8 */
export function toyActivations(): number[][] {
  return Array.from({ length: WQ_T }, (_, t) =>
    Array.from({ length: WQ_C }, (_, j) => {
      const u = 2 * frac((t * WQ_C + j + 1) * PLASTIC) - 1;
      const v = 2 * frac((t + 1) * PHI) - 1;
      const m = 2 * frac((j + 1) * SQRT2M1) - 1;
      return (u + 1.5 * v * m) * (j === WQ_COL_X ? 8 : 1);
    }),
  );
}

/** 就近舍入，正好一半时取偶数（np.round 的规则） */
export function roundHalfEven(x: number): number {
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

/** 每个权重所在组的 scale（和 w 同形状）：按行展开、每 group 个连续的权重一组；group 必须整除 w 的元素个数 */
export function groupScales(w: number[][], bits: number, group: number): { scale: number[][]; qmax: number } {
  const qmax = 2 ** (bits - 1) - 1;
  const flat = w.flat();
  if (flat.length % group !== 0) throw new Error(`groupScales: group ${group} does not divide ${flat.length}`);
  const g = Array.from({ length: flat.length / group }, (_, k) => Math.max(...flat.slice(k * group, (k + 1) * group).map(Math.abs)) / qmax || 1);
  const cols = w[0].length;
  return { scale: w.map((row, i) => row.map((_, j) => g[Math.floor((i * cols + j) / group)])), qmax };
}

const quant1 = (v: number, s: number, qmax: number): number => Math.min(qmax, Math.max(-qmax, roundHalfEven(v / s))) * s;

/** RTN：每个权重除以组的 scale 四舍五入、截断，再乘回 scale（返回反量化以后的权重） */
export function quantizeRtn(w: number[][], bits: number, group: number): number[][] {
  const { scale, qmax } = groupScales(w, bits, group);
  return w.map((row, i) => row.map((v, j) => quant1(v, scale[i][j], qmax)));
}

/** 每个权重平均占的比特数：b 位整数加上 group 个权重分摊一个 16 位的 scale */
export const effectiveBits = (bits: number, group: number): number => bits + 16 / group;

/** 下三角 Cholesky 因子 L，L Lᵀ = A（A 对称正定） */
export function cholesky(a: number[][]): number[][] {
  const n = a.length;
  const l = Array.from({ length: n }, () => Array.from({ length: n }, () => 0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = a[i][j];
      for (let k = 0; k < j; k++) s -= l[i][k] * l[j][k];
      l[i][j] = i === j ? Math.sqrt(s) : s / l[j][j];
    }
  }
  return l;
}

/** 对称正定矩阵的逆：A⁻¹ = L⁻ᵀ L⁻¹ */
export function invSpd(a: number[][]): number[][] {
  const n = a.length;
  const l = cholesky(a);
  const li = Array.from({ length: n }, () => Array.from({ length: n }, () => 0));
  for (let c = 0; c < n; c++) {
    for (let i = c; i < n; i++) {
      let s = i === c ? 1 : 0;
      for (let k = c; k < i; k++) s -= l[i][k] * li[k][c];
      li[i][c] = s / l[i][i];
    }
  }
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => {
      let s = 0;
      for (let k = Math.max(i, j); k < n; k++) s += li[k][i] * li[k][j];
      return s;
    }),
  );
}

/** H = 2XᵀX（X 每行一个 token），加平均对角线 damp 倍的阻尼 */
export function hessian(x: number[][], damp = 0.01): number[][] {
  const n = x[0].length;
  const h = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => 2 * x.reduce((s, row) => s + row[i] * row[j], 0)));
  const d = (damp * h.reduce((s, row, i) => s + row[i], 0)) / n;
  return h.map((row, i) => row.map((v, j) => (i === j ? v + d : v)));
}

/** GPTQ：U 是 (H + 阻尼)⁻¹ 的上三角 Cholesky 因子；按列的顺序逐列量化，误差按 U 的第 j 行补偿到后面的列 */
export function gptqQuantize(w: number[][], u: number[][], bits: number, group: number): number[][] {
  const { scale, qmax } = groupScales(w, bits, group);
  const cur = w.map((row) => row.slice());
  const out = w.map((row) => row.map(() => 0));
  const n = w[0].length;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < w.length; i++) {
      out[i][j] = quant1(cur[i][j], scale[i][j], qmax);
      const err = (cur[i][j] - out[i][j]) / u[j][j];
      for (let k = j + 1; k < n; k++) cur[i][k] -= err * u[j][k];
    }
  }
  return out;
}

/** 输出的相对误差 ‖X(W − Ŵ)ᵀ‖ / ‖XWᵀ‖（Frobenius 范数，同一批激活） */
export function outputError(w: number[][], wHat: number[][], x: number[][]): number {
  let num = 0;
  let den = 0;
  for (const row of x) {
    for (let i = 0; i < w.length; i++) {
      let y = 0;
      let dy = 0;
      for (let j = 0; j < row.length; j++) {
        y += row[j] * w[i][j];
        dy += row[j] * (w[i][j] - wHat[i][j]);
      }
      num += dy * dy;
      den += y * y;
    }
  }
  return Math.sqrt(num / den);
}

/** AWQ 的搜索：α = 0, 1/grid, …，s_j = mean|x_j|^α，量化 w·s 再除以 s，取输出误差最小的 α（一样小时取先搜到的） */
export function awqSearch(w: number[][], x: number[][], bits: number, group: number, grid = 20): { alpha: number; s: number[]; wHat: number[][] } {
  const mean = w[0].map((_, j) => x.reduce((acc, row) => acc + Math.abs(row[j]), 0) / x.length);
  let best: { err: number; alpha: number; s: number[]; wHat: number[][] } | null = null;
  for (let k = 0; k < grid; k++) {
    const alpha = k / grid;
    const s = mean.map((m) => m ** alpha);
    const q = quantizeRtn(
      w.map((row) => row.map((v, j) => v * s[j])),
      bits,
      group,
    );
    const wHat = q.map((row) => row.map((v, j) => v / s[j]));
    const err = outputError(w, wHat, x);
    if (best === null || err < best.err) best = { err, alpha, s, wHat };
  }
  return { alpha: best!.alpha, s: best!.s, wHat: best!.wHat };
}

export const WQ_METHODS = ['RTN', 'GPTQ', 'AWQ'] as const;
export type WqMethod = (typeof WQ_METHODS)[number];
/** 分组：整个张量一个 scale、每个输出通道（一行 32 个）一个、每 8 个一组 */
export const WQ_GROUPS = [
  { size: WQ_R * WQ_C, name: '整个张量' },
  { size: WQ_C, name: '每个输出通道' },
  { size: 8, name: '每 8 个' },
] as const;
export const WQ_BITS = { min: 2, max: 8, initial: 4 } as const;
/** 初始值（滑块的位置）：4 bit、每个输出通道一个 scale、RTN */
export const WQ_INIT = { bits: 4, group: 1, method: 0 } as const;

const W0 = toyWeights();
const X0 = toyActivations();
const U0 = (() => {
  const l = cholesky(invSpd(hessian(X0)));
  return l[0].map((_, i) => l.map((row) => row[i]));
})();
/** 每个输入通道的激活平均大小 mean|x_j| */
export const WQ_XMEAN = W0[0].map((_, j) => X0.reduce((acc, row) => acc + Math.abs(row[j]), 0) / X0.length);
export const WQ_WABS_MAX = Math.max(...W0.flat().map(Math.abs));

export interface WqResult {
  w: number[][];
  wHat: number[][];
  /** |W − Ŵ| */
  err: number[][];
  mse: number;
  out: number;
  bits: number;
  group: number;
  effBits: number;
  /** scale 的个数 */
  nScales: number;
  method: WqMethod;
  /** AWQ 搜到的 α 和激活大的那个通道的放大倍数（别的方法是 null） */
  alpha: number | null;
  sBig: number | null;
}

/** 按滑块的设置算一次：bits 2–8，group 是 WQ_GROUPS 的下标，method 是 WQ_METHODS 的下标 */
export function wqRun(bits: number, groupIdx: number, methodIdx: number): WqResult {
  const group = WQ_GROUPS[groupIdx].size;
  const method = WQ_METHODS[methodIdx];
  let wHat: number[][];
  let alpha: number | null = null;
  let sBig: number | null = null;
  if (method === 'RTN') wHat = quantizeRtn(W0, bits, group);
  else if (method === 'GPTQ') wHat = gptqQuantize(W0, U0, bits, group);
  else {
    const a = awqSearch(W0, X0, bits, group);
    wHat = a.wHat;
    alpha = a.alpha;
    sBig = a.s[WQ_COL_X];
  }
  const err = W0.map((row, i) => row.map((v, j) => Math.abs(v - wHat[i][j])));
  const mse = err.flat().reduce((s, e) => s + e * e, 0) / (WQ_R * WQ_C);
  return { w: W0, wHat, err, mse, out: outputError(W0, wHat, X0), bits, group, effBits: effectiveBits(bits, group), nScales: (WQ_R * WQ_C) / group, method, alpha, sBig };
}

/** 误差画成颜色时的上限：|W − Ŵ| 到 WQ_ERR_REF 就是颜色最浓 */
export const WQ_ERR_REF = 0.25;

/** 几何（viewBox 360 × 272）：上面一排是每个输入通道的激活大小，中间是 |W|，下面是 |W − Ŵ|，每格 9、间隔 1 */
export const WQ = {
  W: 360,
  H: 272,
  X0: 30,
  CELL: 9,
  GAP: 1,
  BAR_TITLE_Y: 10,
  BAR_TOP: 16,
  BAR_BASE: 50,
  W_TITLE_Y: 64,
  W_Y: 69,
  E_TITLE_Y: 160,
  E_Y: 165,
  COL_Y: 253,
  AXIS_Y: 266,
} as const;
export const wqX = (j: number): number => WQ.X0 + j * (WQ.CELL + WQ.GAP);
export const wqHeatH = WQ_R * (WQ.CELL + WQ.GAP) - WQ.GAP;
export const wqHeatW = WQ_C * (WQ.CELL + WQ.GAP) - WQ.GAP;
/** 第 j 根激活柱的高度（按最大的那根归一） */
export const wqBarH = (j: number): number => ((WQ.BAR_BASE - WQ.BAR_TOP) * WQ_XMEAN[j]) / Math.max(...WQ_XMEAN);

/** 科学计数法的读数：2.28 × 10⁻³ */
export function fmtSci(x: number): string {
  if (x === 0) return '0';
  let e = Math.floor(Math.log10(x));
  if (Number((x / 10 ** e).toFixed(2)) >= 10) e += 1;
  const m = x / 10 ** e;
  const sup = String(e).replace('-', '⁻').replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)]);
  return `${m.toFixed(2)} × 10${sup}`;
}
export const fmtPct = (x: number): string => `${(x * 100).toFixed(1)}%`;
export const fmt2 = (x: number): string => x.toFixed(2);
