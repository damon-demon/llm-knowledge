/**
 * actor-critic 页的玩具问题：一条 8 步的链 s₀ → s₁ → … → s₈（终点），每一步的 reward 以 1/2 的概率是 1、否则是 0，γ = 1，
 * 所以 V(sₜ) = (8 − t)/2。critic 在 sₜ 的估计是 V̂(sₜ) = V(sₜ) + (8 − t)/8 · (Δ + σε)：Δ 是系统偏差，ε 以 1/2 的概率取 +1 或 −1，
 * 离终点越远误差越大，终点的 V̂ 是 0。从 s₀ 出发的 n 步回报 r₀ + … + r_{n−1} + V̂(s_n) 估 V(s₀) = 4，
 * 它的偏差和方差按前 n 步 reward 之和（二项分布）和 ε 枚举，精确算出；和 solutions/rl-basics/actor_critic.py 是同一套算法。
 */

/** 链的长度 */
export const AC_T = 8;
/** 滑块：critic 的系统偏差 Δ、噪声 σ（都是 0 到 2，每档 0.1），n 步回报的 n（1 到 8） */
export const AC_OFFSET = { MIN: 0, MAX: 2, STEP: 0.1, INIT: 1 };
export const AC_SIGMA = { MIN: 0, MAX: 2, STEP: 0.1, INIT: 1 };
export const AC_N = { MIN: 1, MAX: AC_T, INIT: 4 };

/** 真值 V(sₜ) = (T − t)/2：还剩 T − t 步，每步的 reward 期望是 1/2 */
export function acValue(t: number, T = AC_T): number {
  return 0.5 * (T - t);
}

/** critic 的估计：V(sₜ) 加上 (T − t)/T · (Δ + σε) */
export function acCritic(t: number, offset: number, sigma: number, eps: number, T = AC_T): number {
  return acValue(t, T) + ((T - t) / T) * (offset + sigma * eps);
}

const binom = (n: number, k: number): number => (k === 0 ? 1 : (binom(n, k - 1) * (n - k + 1)) / k);

/**
 * 从 s₀ 出发的 n 步回报 Σ_{k<n} r_k + V̂(s_n) 作为 V(s₀) 的估计：期望、偏差、方差和均方误差。
 * 枚举前 n 步 reward 之和 j（概率 C(n, j)/2ⁿ）和 ε = ±1（各 1/2），先算期望，再算方差。
 */
export function acError(n: number, offset: number, sigma: number, T = AC_T) {
  const items: { w: number; v: number }[] = [];
  for (let j = 0; j <= n; j++) for (const eps of [-1, 1]) items.push({ w: binom(n, j) / 2 ** n / 2, v: j + acCritic(n, offset, sigma, eps, T) });
  const mean = items.reduce((s, it) => s + it.w * it.v, 0);
  const variance = items.reduce((s, it) => s + it.w * (it.v - mean) ** 2, 0);
  const bias = mean - acValue(0, T);
  return { mean, bias, variance, mse: bias * bias + variance };
}

/** n = 1 到 T 的偏差平方、方差和均方误差 */
export function acCurves(offset: number, sigma: number, T = AC_T): { bias2: number[]; variance: number[]; mse: number[] } {
  const rows = Array.from({ length: T }, (_, i) => acError(i + 1, offset, sigma, T));
  return { bias2: rows.map((r) => r.bias * r.bias), variance: rows.map((r) => r.variance), mse: rows.map((r) => r.mse) };
}

/** 均方误差最小的 n；几个 n 的均方误差相差不到 1e-12 时取最小的那个 */
export function acBest(offset: number, sigma: number, T = AC_T): number {
  const { mse } = acCurves(offset, sigma, T);
  const lo = Math.min(...mse);
  return mse.findIndex((m) => m <= lo + 1e-12) + 1;
}

/** 纵轴的上限：2、4、8 里第一个放得下三条曲线的 */
export function acYMax(offset: number, sigma: number, T = AC_T): number {
  const c = acCurves(offset, sigma, T);
  const top = Math.max(...c.bias2, ...c.variance, ...c.mse);
  return [2, 4, 8].find((y) => top <= y + 1e-12) ?? 8;
}

/** 图的几何：上面是链，下面是偏差平方、方差和均方误差随 n 的曲线 */
export const ACX = {
  W: 320,
  H: 236,
  /** 链：s₀ 到 s₈ 的圆心在 CX0 + CSTEP · t，纵坐标 CY，半径 R */
  CX0: 24,
  CSTEP: 34,
  CY: 26,
  R: 9,
  /** 曲线：n = 1 在 X0，n = T 在 X1；0 在 Y0，纵轴上限在 Y1 */
  X0: 44,
  X1: 296,
  Y0: 190,
  Y1: 70,
  LEGEND_Y: 224,
  LEGEND_X: [44, 112, 156],
};

export function acCX(t: number): number {
  return ACX.CX0 + ACX.CSTEP * t;
}

export function acX(n: number, T = AC_T): number {
  return ACX.X0 + ((n - 1) / (T - 1)) * (ACX.X1 - ACX.X0);
}

export function acY(v: number, yMax: number): number {
  return ACX.Y0 - (Math.min(v, yMax) / yMax) * (ACX.Y0 - ACX.Y1);
}

/** 一条曲线：n = 1 到 T 每个 n 一个点 */
export function acPath(values: number[], yMax: number): string {
  return values.map((v, i) => `${i === 0 ? 'M' : 'L'}${acX(i + 1).toFixed(1)} ${acY(v, yMax).toFixed(1)}`).join(' ');
}

const SUB = '₀₁₂₃₄₅₆₇₈₉';
/** 下标：3 → ₃ */
export function acSub(k: number): string {
  return String(k)
    .split('')
    .map((d) => SUB[Number(d)])
    .join('');
}

/** n 步回报的写法：n = 1 是 r₀ + V̂(s₁)，n = T 是 r₀ + … + r₇ */
export function acReturnText(n: number, T = AC_T): string {
  const rs = n === 1 ? 'r₀' : n === 2 ? 'r₀ + r₁' : `r₀ + … + r${acSub(n - 1)}`;
  return n === T ? rs : `${rs} + V̂(s${acSub(n)})`;
}

/** 数字的写法：真正的负号；绝对值不到末位的一半时写 0 */
export function acFmt(v: number, digits = 3): string {
  if (Math.abs(v) < 0.5 * 10 ** -digits) return (0).toFixed(digits);
  return v.toFixed(digits).replace('-', '−');
}
