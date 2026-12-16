/**
 * rl-reasoning-boundary「图示」：一个 12 道题的玩具集合，每道题有底座的成功率 p_i（最后两道底座从来解不出）。
 * 题目集合上的 pass@k 是 1 − (1 − p_i)^k 的平均。玩具的 RL 只挪每道题的 logit：
 * - 「只锐化已解的题」：组里 G 条至少一条对的概率 e_i = 1 − (1 − p_i)^G 当作证据，logit 挪 λ(2e_i − 1)，证据不到一半的题往下挪；
 * - 「也提升零成功的题」：每道底座解得出的题都往上挪 λ，包括组里常常一条都采不到对的题。
 * p_i = 0 的题挪不出来：锐化不扩展底座的支撑集。示意，不是 2610.39295 的指数倾斜模型，也不是哪篇论文的实测曲线。
 * 和 solutions/reasoning/rl_reasoning_boundary.py 一一对应。
 */

/** 底座在 12 道题上的成功率 */
export const PK_BASE = [0.95, 0.8, 0.6, 0.4, 0.25, 0.15, 0.08, 0.04, 0.02, 0.01, 0, 0];
/** 玩具 RL 的组大小 G：每道题采 G 条回答 */
export const PK_GROUP = 8;
export const PK_K_MAX = 1024;

/** 无偏估计（2107.03374）：n 次采样里 c 次对时 1 − C(n−c, k)/C(n, k)，写成连乘 ∏(1 − k/i)，i 从 n−c+1 到 n */
export function passAtK(n: number, c: number, k: number): number {
  if (n - c < k) return 1;
  let prod = 1;
  for (let i = n - c + 1; i <= n; i++) prod *= 1 - k / i;
  return 1 - prod;
}

/** 先估 p̂ = c/n 再算 1 − (1 − p̂)^k：k > 1 时期望偏低 */
export const passAtKPlugin = (n: number, c: number, k: number): number => 1 - (1 - c / n) ** k;

/** 成功率已知时题目集合上的 pass@k（k 可以是实数） */
export const passCurve = (ps: number[], k: number): number => ps.reduce((s, p) => s + 1 - (1 - p) ** k, 0) / ps.length;

const logit = (p: number) => Math.log(p / (1 - p));
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/** 组里 G 条至少一条对的概率：证据阈值 e = 1/2 对应 p* = 1 − 2^(−1/G)（G = 8 时约 0.083） */
export const evidence = (p: number, group = PK_GROUP): number => 1 - (1 - p) ** group;

/** 玩具的 RL：按证据挪 logit（rescue = false），或者每道能解的题都往上挪 λ（rescue = true）；p = 0 的题不动 */
export function sharpen(ps: number[], lam: number, rescue = false, group = PK_GROUP): number[] {
  return ps.map((p) => (p === 0 ? 0 : sigmoid(logit(p) + (rescue ? lam : lam * (2 * evidence(p, group) - 1)))));
}

/**
 * RL 的 pass@k 第一次低于底座的 k（实数）：从 k = 1 起在对数轴上每次乘 2^(1/8) 往右找，找到后二分 50 次。
 * k = 1 时 RL 就不比底座好，或者到 kMax 都没低于底座，返回 null。
 */
export function crossing(base: number[], rl: number[], kMax = PK_K_MAX): number | null {
  const gap = (k: number) => passCurve(rl, k) - passCurve(base, k);
  if (gap(1) <= 0) return null;
  let lo = 1;
  while (lo < kMax) {
    const hi = Math.min(lo * 2 ** 0.125, kMax);
    if (gap(hi) < 0) {
      let a = lo;
      let b = hi;
      for (let i = 0; i < 50; i++) {
        const m = (a + b) / 2;
        if (gap(m) > 0) a = m;
        else b = m;
      }
      return (a + b) / 2;
    }
    lo = hi;
  }
  return null;
}

/** k → ∞ 时两条曲线的极限：底座解得出的题占的比例（锐化不改变哪些题能解） */
export const coverageLimit = (ps: number[]): number => ps.filter((p) => p > 0).length / ps.length;

export const PK_INIT = { lam: 1.5, log2k: 6, rescue: false } as const;

/** 几何：横轴 log₂k ∈ [0, 10]，纵轴 pass@k ∈ [0, 1]，最下面一行是图例 */
export const PK = { W: 340, H: 236, X0: 34, X1: 326, Y0: 176, Y1: 12, LEGEND_Y: 226, LOG2_MAX: 10 } as const;
const r2 = (v: number) => Math.round(v * 100) / 100;
export const pkX = (k: number): number => r2(PK.X0 + (Math.log2(k) / PK.LOG2_MAX) * (PK.X1 - PK.X0));
export const pkY = (v: number): number => r2(PK.Y0 - v * (PK.Y0 - PK.Y1));

/** 一条 pass@k 曲线：log₂k 从 0 到 10，每 1/8 一个点 */
export function pkPath(ps: number[]): string {
  const pts = Array.from({ length: PK.LOG2_MAX * 8 + 1 }, (_, i) => {
    const k = 2 ** (i / 8);
    return `${pkX(k)},${pkY(passCurve(ps, k))}`;
  });
  return `M${pts.join(' L')}`;
}

/** 读数：三位小数 */
export const pkFmt = (v: number): string => v.toFixed(3);
