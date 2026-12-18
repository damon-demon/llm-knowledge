/**
 * importance-sampling 页「图示」：目标策略 π 是 3 个回答上的固定分布，行为策略 μ = (1 − s)π + s·q 由「偏移」s 控制。
 * 左图是截到 C 以后 N 个样本平均的偏差平方、方差和均方误差随 C 的变化，和不截断、加权（自归一化）两种估计的均方误差比；右图是 T 步的权重连乘以后的方差
 * (1 + χ²)^T − 1 和有效样本量的比例 (1 + χ²)^−T（每一步都是同样的 π、μ，互相独立）。
 * 3 个回答可以全部枚举，所以期望和方差都按公式精确算出；和 solutions/rl-basics/importance_sampling.py 是同一套算法。
 */

/** 目标策略 π、s = 1 时的行为策略 q、每个回答的 reward（只有 y₃ 对） */
export const IMP_PI = [0.1, 0.3, 0.6];
export const IMP_Q = [0.5, 0.3, 0.2];
export const IMP_R = [0, 0, 1];
export const IMP_NAMES = ['y₁', 'y₂', 'y₃'];
/** 「偏移」滑块的取值：0 附近取得密，好看清每步的 χ² 很小时连乘的效果 */
export const IMP_S = [0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1];
export const IMP_S_INIT = 11;
/** 截断阈值 C 的范围（步长 0.05） */
export const IMP_C = { MIN: 1, MAX: 3, STEP: 0.05, INIT: 1.2 };
/** 左图里取平均的样本数 */
export const IMP_N = 10;
/** 右图的视野 T：1 到 1000，对数轴 */
export const IMP_T_MAX = 1000;

/** μ = (1 − s)π + s·q */
export function impMu(s: number): number[] {
  return IMP_PI.map((p, a) => (1 - s) * p + s * IMP_Q[a]);
}

/** χ²(π‖μ) = Σ π²/μ − 1 = E_μ[ρ²] − 1 */
export function impChi2(pi: number[], mu: number[]): number {
  return pi.reduce((s, p, a) => s + (p * p) / mu[a], 0) - 1;
}

/** 普通重要性采样的一个样本 ρ(y)R(y)，y ~ μ：期望和方差 */
export function impOrdinary(mu: number[], pi: number[] = IMP_PI, R: number[] = IMP_R) {
  const mean = mu.reduce((s, m, a) => s + m * (pi[a] / m) * R[a], 0);
  const second = mu.reduce((s, m, a) => s + m * ((pi[a] / m) * R[a]) ** 2, 0);
  return { mean, variance: second - mean * mean };
}

/** 截到 C 的一个样本 min(ρ, C)·R：期望、偏差（相对 E_π[R]）和方差 */
export function impTruncated(mu: number[], C: number, pi: number[] = IMP_PI, R: number[] = IMP_R) {
  const w = mu.map((m, a) => Math.min(pi[a] / m, C));
  const mean = mu.reduce((s, m, a) => s + m * w[a] * R[a], 0);
  const second = mu.reduce((s, m, a) => s + m * (w[a] * R[a]) ** 2, 0);
  const target = pi.reduce((s, p, a) => s + p * R[a], 0);
  return { mean, bias: mean - target, variance: second - mean * mean };
}

/** N 个样本平均：偏差不变，方差除以 N */
export function impMse(mu: number[], C: number, N: number = IMP_N) {
  const t = impTruncated(mu, C);
  return { bias2: t.bias * t.bias, variance: t.variance / N, mse: t.bias * t.bias + t.variance / N };
}

/** 把 N 个样本分给 K 个回答的所有次数组合，按字典序 */
export function impCounts(N: number, K: number): number[][] {
  if (K === 1) return [[N]];
  const out: number[][] = [];
  for (let c = N; c >= 0; c--) for (const rest of impCounts(N - c, K - 1)) out.push([c, ...rest]);
  return out;
}

const fact = (n: number): number => (n <= 1 ? 1 : n * fact(n - 1));

/** 加权（自归一化）的估计 Σρ·R / Σρ，N 个样本：估计只和每个回答被采到的次数有关，按次数枚举，概率是多项分布 */
export function impWeighted(mu: number[], N: number = IMP_N, pi: number[] = IMP_PI, R: number[] = IMP_R) {
  const rho = mu.map((m, a) => pi[a] / m);
  let mean = 0;
  let second = 0;
  for (const c of impCounts(N, mu.length)) {
    const w = c.reduce((t, n, a) => (t * mu[a] ** n) / fact(n), fact(N));
    const v = c.reduce((t, n, a) => t + n * rho[a] * R[a], 0) / c.reduce((t, n, a) => t + n * rho[a], 0);
    mean += w * v;
    second += w * v * v;
  }
  const target = pi.reduce((t, p, a) => t + p * R[a], 0);
  const variance = second - mean * mean;
  return { mean, bias: mean - target, mse: (mean - target) ** 2 + variance };
}

/** T 步的权重连乘：E_μ[(Πρ)²] = (1 + χ²)^T，返回 log10 的 (1 + χ²)^T（连乘的方差是它减 1，有效样本量的比例是它的倒数） */
export function impLog10Second(chi2: number, T: number): number {
  return T * Math.log10(1 + chi2);
}

/** log10 的 (1 + χ²)^T − 1，也就是 T 步连乘的方差；χ² = 0 时方差是 0，返回 −∞（画图时压在底边） */
export function impProdLog10(chi2: number, T: number): number {
  const L = T * Math.log1p(chi2);
  if (L === 0) return -Infinity;
  return L < 30 ? Math.log10(Math.expm1(L)) : L / Math.LN10;
}

/** 有效样本量的比例降到一半的 T：ln 2 / ln(1 + χ²)；χ² = 0 时是 ln 2 / 0 = ∞，不会下降 */
export function impTHalf(chi2: number): number {
  return Math.log(2) / Math.log1p(chi2);
}

/** 图的几何：上面一条是 3 个回答的 π 和 μ，下面左图横轴是 C，右图横轴是 log T、纵轴是对数轴 */
export const IMPX = {
  W: 320,
  H: 278,
  /** 上面的柱：概率 1 对应 BAR_H，底边在 BAR_Y0 */
  BAR_Y0: 66,
  BAR_H: 44,
  BAR_W: 14,
  GROUP_X: [70, 160, 250],
  /** 下面两张图共用的纵向范围 */
  Y0: 196,
  Y1: 104,
  /** 左图：C 从 IMP_C.MIN 到 IMP_C.MAX，纵轴 0 到 L_MAX */
  LX0: 34,
  LX1: 146,
  L_MAX: 0.2,
  /** 右图：T 从 1 到 1000，纵轴 10^LOG_MIN 到 10^LOG_MAX */
  RX0: 194,
  RX1: 306,
  LOG_MIN: -3,
  LOG_MAX: 3,
  LEGEND_Y1: 230,
  LEGEND_Y2: 246,
  LEGEND_Y3: 262,
  LEGEND_X1: 34,
  LEGEND_X2: 194,
};

export function impCX(C: number): number {
  return IMPX.LX0 + ((C - IMP_C.MIN) / (IMP_C.MAX - IMP_C.MIN)) * (IMPX.LX1 - IMPX.LX0);
}

/** 左图的纵坐标；超出纵轴的部分压在顶上（整个滑块范围内不会超出，测试里检查） */
export function impLY(v: number): number {
  return IMPX.Y0 - (Math.min(Math.max(v, 0), IMPX.L_MAX) / IMPX.L_MAX) * (IMPX.Y0 - IMPX.Y1);
}

export function impTX(T: number): number {
  return IMPX.RX0 + (Math.log10(T) / Math.log10(IMP_T_MAX)) * (IMPX.RX1 - IMPX.RX0);
}

/** 右图的纵坐标（参数是 log10 的值）；超出纵轴的部分压在顶上或底边 */
export function impRY(log10v: number): number {
  const c = Math.min(Math.max(log10v, IMPX.LOG_MIN), IMPX.LOG_MAX);
  return IMPX.Y0 - ((c - IMPX.LOG_MIN) / (IMPX.LOG_MAX - IMPX.LOG_MIN)) * (IMPX.Y0 - IMPX.Y1);
}

/** 左图的三条曲线，C 每 0.05 取一个点。hit 是均方误差曲线上截断起作用的一段（C 不超过最大的权重，至少两个点）：
 * 再往右截断不改变任何权重，曲线就是不截断的那条横线，指针留给横线 */
export function impCurves(s: number): { bias2: string; variance: string; mse: string; hit: string } {
  const mu = impMu(s);
  const n = Math.round((IMP_C.MAX - IMP_C.MIN) / IMP_C.STEP);
  const pts = Array.from({ length: n + 1 }, (_, i) => {
    const C = +(IMP_C.MIN + i * IMP_C.STEP).toFixed(2);
    return { C, x: impCX(C).toFixed(1), ...impMse(mu, C) };
  });
  const path = (k: 'bias2' | 'variance' | 'mse', ps = pts) => ps.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x} ${impLY(p[k]).toFixed(1)}`).join(' ');
  const wMax = Math.max(...IMP_PI.map((p, i) => p / mu[i]));
  const last = pts.findIndex((p) => p.C >= wMax - 1e-9);
  const hit = path('mse', pts.slice(0, last < 0 ? pts.length : Math.max(2, last + 1)));
  return { bias2: path('bias2'), variance: path('variance'), mse: path('mse'), hit };
}

/** 右图的两条曲线：T 取 1 到 1000 的 61 个对数等距点 */
export function impHorizonPaths(chi2: number): { prod: string; ess: string } {
  const Ts = Array.from({ length: 61 }, (_, i) => 10 ** ((i / 60) * Math.log10(IMP_T_MAX)));
  const prod = Ts.map((T, i) => `${i === 0 ? 'M' : 'L'}${impTX(T).toFixed(1)} ${impRY(impProdLog10(chi2, T)).toFixed(1)}`).join(' ');
  const ess = Ts.map((T, i) => `${i === 0 ? 'M' : 'L'}${impTX(T).toFixed(1)} ${impRY(-impLog10Second(chi2, T)).toFixed(1)}`).join(' ');
  return { prod, ess };
}

/** 数字的写法：真正的负号；绝对值不到末位的一半时写 0 */
export function impFmt(v: number, digits = 3): string {
  if (Math.abs(v) < 0.5 * 10 ** -digits) return (0).toFixed(digits);
  return v.toFixed(digits).replace('-', '−');
}

const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };

/** 用 log10 的值写成 m×10ⁿ（m 保留 1 位小数） */
function sci(log10v: number): string {
  let e = Math.floor(log10v);
  let m = 10 ** (log10v - e);
  if (+m.toFixed(1) >= 10) {
    m /= 10;
    e += 1;
  }
  return `${m.toFixed(1)}×10${String(e).split('').map((ch) => SUP[ch]).join('')}`;
}

/** 3 位有效数字，1000 以上写整数 */
function sig3(v: number): string {
  if (v === 0) return '0';
  return v >= 1000 ? v.toFixed(0) : v.toPrecision(3);
}

/** T 步连乘的方差 (1 + χ²)^T − 1：10⁴ 以下写 3 位有效数字（1000 以上写整数，比如 1750），以上写成 m×10ⁿ（这时减 1 可以忽略） */
export function impProdText(chi2: number, T: number): string {
  const L = T * Math.log1p(chi2);
  return L < Math.log(1e4) ? sig3(Math.expm1(L)) : sci(L / Math.LN10);
}

/** 有效样本量的比例 (1 + χ²)^−T：不小于 1% 时写百分数（1 位小数），更小时写成 m×10⁻ⁿ */
export function impRatioText(chi2: number, T: number): string {
  const lg = -impLog10Second(chi2, T);
  return lg >= -2 ? `${(100 * 10 ** lg).toFixed(1)}%` : sci(lg);
}
