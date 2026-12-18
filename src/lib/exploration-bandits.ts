/**
 * exploration-bandits「图示」：5 只伯努利手臂，拉一次以概率 μ_a 得 1、否则得 0，μ = 0.1、0.3、0.5、0.7、0.9，最好的是最后一只。
 * 三种策略：
 * - ε-greedy：以概率 ε 均匀乱拉一只，否则拉样本均值最大的（没拉过的算 0，并列取编号小的）；
 * - UCB：前 5 步每只拉一次，之后拉 μ̂_a + c √(2 ln n / N_a) 最大的，n 是已经拉过的总次数（c = 1 就是 Auer 等的 UCB1）；
 * - Thompson sampling：每只手臂的成功率先验是 Beta(1, 1)，每步从各自的后验 Beta(1 + 成功, 1 + 失败) 里抽一个数，拉最大的。
 * regret 是伪 regret：每一步加上 0.9 − μ_a。第 r 次运行（r 从 0 数）用种子 r + 1，共 50 次，每次 5000 步。
 * 和 solutions/rl-basics/exploration_bandits.py 一一对应：同样的随机数（mulberry32）按同样的顺序取。
 */
import { mulberry32 } from './mulberry32';

export const BD_MEANS = [0.1, 0.3, 0.5, 0.7, 0.9] as const;
export const BD_K = BD_MEANS.length;
export const BD_BEST = 0.9;
export const BD_RUNS = 50;
export const BD_T = 5000;
/** 横轴能缩放到的步数 */
export const BD_HORIZONS = [100, 200, 500, 1000, 2000, 5000] as const;
export const BD_STRATEGIES = ['eps', 'ucb', 'ts'] as const;
export type BdStrategy = (typeof BD_STRATEGIES)[number];
export const BD_LABEL: Record<BdStrategy, string> = { eps: 'ε-greedy', ucb: 'UCB', ts: 'Thompson sampling' };
/** 三条参照：ε-greedy 的 ε = 0.1、UCB1（c = 1）、Thompson sampling */
export const BD_REF = { eps: 0.1, ucb: 1 } as const;
/** 滑块的初始档位：策略 UCB、ε 第 2 档（0.1）、c 第 10 档（1）、横轴 5000 步 */
export const BD_INIT_PARAMS = { strategy: 1, eps: 2, c: 10, horizon: 5 } as const;

/** 标准正态（Box–Muller，用 1 − u 避开 log 0） */
export function bdNormal(rng: () => number): number {
  const u1 = rng();
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2);
}

/** Gamma(a, 1)，a ≥ 1（Marsaglia–Tsang：正态的立方变换加一次接受–拒绝） */
export function bdGamma(rng: () => number, a: number): number {
  const d = a - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    const x = bdNormal(rng);
    let v = 1 + c * x;
    if (v <= 0) continue;
    v = v * v * v;
    const u = rng();
    if (u < 1 - 0.0331 * x ** 4) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

/** Beta(a, b) = X / (X + Y)，X ~ Gamma(a)、Y ~ Gamma(b) */
export function bdBeta(rng: () => number, a: number, b: number): number {
  const x = bdGamma(rng, a);
  const y = bdGamma(rng, b);
  return x / (x + y);
}

/** 最大的下标，并列取编号小的 */
export function bdArgmax(xs: number[]): number {
  let b = 0;
  for (let i = 1; i < xs.length; i++) if (xs[i] > xs[b]) b = i;
  return b;
}

/** 第 t 步（从 1 数）选哪只手臂；N 是各手臂拉过的次数，S 是得 1 的次数 */
export function bdChoose(strategy: BdStrategy, param: number, t: number, N: number[], S: number[], rng: () => number): number {
  if (strategy === 'eps') {
    if (rng() < param) return Math.floor(rng() * BD_K);
    return bdArgmax(N.map((n, i) => (n > 0 ? S[i] / n : 0)));
  }
  if (strategy === 'ucb') {
    if (t <= BD_K) return t - 1;
    return bdArgmax(N.map((n, i) => S[i] / n + param * Math.sqrt((2 * Math.log(t - 1)) / n)));
  }
  return bdArgmax(N.map((n, i) => bdBeta(rng, 1 + S[i], 1 + n - S[i])));
}

export interface BdRun {
  /** 第 0 到 5000 步的累计伪 regret */
  regret: Float64Array;
  /** 横轴各档步数时每只手臂拉过的次数 */
  pulls: Record<number, number[]>;
}

/** 一次运行：先选手臂，再用下一个随机数决定得 1 还是 0 */
export function bdRun(strategy: BdStrategy, param: number, seed: number, T: number = BD_T): BdRun {
  const rng = mulberry32(seed);
  const N = new Array<number>(BD_K).fill(0);
  const S = new Array<number>(BD_K).fill(0);
  const regret = new Float64Array(T + 1);
  const pulls: Record<number, number[]> = {};
  let total = 0;
  for (let t = 1; t <= T; t++) {
    const a = bdChoose(strategy, param, t, N, S, rng);
    const x = rng() < BD_MEANS[a] ? 1 : 0;
    N[a] += 1;
    S[a] += x;
    total += BD_BEST - BD_MEANS[a];
    regret[t] = total;
    if ((BD_HORIZONS as readonly number[]).includes(t)) pulls[t] = [...N];
  }
  return { regret, pulls };
}

export interface BdSim {
  /** 50 次运行平均的累计 regret，第 0 到 5000 步 */
  regret: number[];
  /** 横轴各档步数时每只手臂平均拉过的次数 */
  pulls: Record<number, number[]>;
  /** 第 1 次运行（种子 1）第 5000 步的累计 regret */
  first: number;
}

const cache = new Map<string, BdSim>();

/** 一种策略、一个参数（ε 或 c；Thompson sampling 没有参数）下的 50 次运行 */
export function bdSim(strategy: BdStrategy, param = 0): BdSim {
  const key = `${strategy} ${strategy === 'ts' ? '' : param}`;
  const hit = cache.get(key);
  if (hit) return hit;
  const regret = new Array<number>(BD_T + 1).fill(0);
  const pulls: Record<number, number[]> = Object.fromEntries(BD_HORIZONS.map((h) => [h, new Array<number>(BD_K).fill(0)]));
  let first = 0;
  for (let r = 0; r < BD_RUNS; r++) {
    const run = bdRun(strategy, param, r + 1);
    for (let t = 0; t <= BD_T; t++) regret[t] += run.regret[t];
    for (const h of BD_HORIZONS) run.pulls[h].forEach((n, i) => (pulls[h][i] += n));
    if (r === 0) first = run.regret[BD_T];
  }
  const out = {
    regret: regret.map((x) => x / BD_RUNS),
    pulls: Object.fromEntries(BD_HORIZONS.map((h) => [h, pulls[h].map((n) => n / BD_RUNS)])),
    first,
  };
  cache.set(key, out);
  return out;
}

/** Auer 等 2002 定理 1 给 UCB1 的上界（reward 在 [0, 1] 里）：8 Σ ln T / Δ_i + (1 + π²/3) Σ Δ_i，求和跑遍不是最好的手臂 */
export function bdAuerBound(T: number): number {
  const gaps = BD_MEANS.filter((m) => m < BD_BEST).map((m) => BD_BEST - m);
  return 8 * gaps.reduce((s, d) => s + Math.log(T) / d, 0) + (1 + Math.PI ** 2 / 3) * gaps.reduce((s, d) => s + d, 0);
}

/** 伯努利分布之间的 KL：KL(p ‖ q) */
export const bdKl = (p: number, q: number): number => p * Math.log(p / q) + (1 - p) * Math.log((1 - p) / (1 - q));

/** Lai–Robbins 下界里 ln T 前面的常数：Σ Δ_i / KL(μ_i ‖ μ*) */
export function bdLaiRobbins(): number {
  return BD_MEANS.filter((m) => m < BD_BEST).reduce((s, m) => s + (BD_BEST - m) / bdKl(m, BD_BEST), 0);
}

/** 几何（viewBox 320 × 206）：左边是累计 regret 的曲线，右边是每只手臂被拉的比例，最下面两行是图例 */
export const BD = {
  W: 320,
  H: 206,
  Y0: 150,
  Y1: 24,
  /** 左面板：横轴从第 0 步到所选的步数 */
  X0: 40,
  X1: 186,
  /** 右面板：5 根横条从 BX 开始，比例 1 对应 BW；最上面是 μ = 0.9 */
  BX: 236,
  BW: 46,
  BAR_H: 14,
  BAR_GAP: 10,
  /** 图例两行，每行两项，第二项从 LEGEND_X2 开始 */
  LEGEND_Y1: 184,
  LEGEND_Y2: 198,
  LEGEND_X1: 16,
  LEGEND_X2: 112,
} as const;

/** 纵轴的上限：向上取到 1、2、5 乘 10 的幂 */
export function bdNiceMax(x: number): number {
  if (x <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(x));
  for (const m of [1, 2, 5, 10]) if (m * p >= x) return m * p;
  return 10 * p;
}

export const bdX = (t: number, horizon: number): number => BD.X0 + ((BD.X1 - BD.X0) * t) / horizon;
export const bdY = (r: number, yMax: number): number => BD.Y0 - ((BD.Y0 - BD.Y1) * Math.min(r, yMax)) / yMax;
export const bdBarY = (i: number): number => BD.Y1 + 8 + (BD_K - 1 - i) * (BD.BAR_H + BD.BAR_GAP);

const r2 = (x: number) => Math.round(x * 100) / 100;

/** 曲线的 path：第 0 到 horizon 步，最多取 200 个点 */
export function bdPath(regret: number[], horizon: number, yMax: number): string {
  const step = Math.max(1, Math.round(horizon / 200));
  const pts: string[] = [];
  for (let t = 0; t <= horizon; t += step) pts.push(`${pts.length === 0 ? 'M' : 'L'}${r2(bdX(t, horizon))} ${r2(bdY(regret[t], yMax))}`);
  if ((horizon / step) % 1 !== 0) pts.push(`L${r2(bdX(horizon, horizon))} ${r2(bdY(regret[horizon], yMax))}`);
  return pts.join(' ');
}

export const bdFmt = (x: number): string => x.toFixed(1);
/** 比例写成百分数，一位小数 */
export const bdPct = (x: number): string => `${(x * 100).toFixed(1)}%`;
