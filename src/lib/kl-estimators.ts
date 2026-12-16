/**
 * kl-estimators 页「图示」的数据和几何：三个 KL 估计量 k1、k2、k3 的曲线，
 * 以及一个 4 个 token 的玩具分布上，它们按 π_θ 精确求出的均值、偏差和标准差。
 * 记 x = log(π_ref / π_θ)，token 从 π_θ 采样。
 */

export type KlKey = 'k1' | 'k2' | 'k3';
export const KL_KEYS: readonly KlKey[] = ['k1', 'k2', 'k3'];

export const KL_FN: Record<KlKey, (x: number) => number> = {
  k1: (x) => -x,
  k2: (x) => (x * x) / 2,
  k3: (x) => Math.exp(x) - x - 1,
};

/** 玩具分布：π_θ 的 4 个 token，以及 π_ref 偏离的方向 d */
export const KL_P: readonly number[] = [0.4, 0.3, 0.2, 0.1];
export const KL_D: readonly number[] = [-1, -0.5, 0.5, 1];

/** π_ref(i) ∝ π_θ(i)·exp(s·d_i)；s = 0 时两个分布相同 */
export function refDist(s: number): number[] {
  const w = KL_P.map((p, i) => p * Math.exp(s * KL_D[i]));
  const z = w.reduce((a, b) => a + b, 0);
  return w.map((v) => v / z);
}

/** 每个 token 的 x_i = log(π_ref(i) / π_θ(i)) */
export function logRatios(s: number): number[] {
  const q = refDist(s);
  return q.map((v, i) => Math.log(v / KL_P[i]));
}

export interface KlStats {
  /** 真实的 KL[π_θ‖π_ref]（reverse KL，RLHF 要惩罚的那个） */
  kl: number;
  /** 反方向的 KL[π_ref‖π_θ]（forward KL） */
  fkl: number;
  /** 每个估计量在 π_θ 下的均值、偏差（均值 − kl）和标准差 */
  est: Record<KlKey, { mean: number; bias: number; std: number }>;
}

/** 按 π_θ 精确求期望（不抽样） */
export function klStats(s: number): KlStats {
  const xs = logRatios(s);
  const q = refDist(s);
  const ev = (f: (x: number) => number) => xs.reduce((a, x, i) => a + KL_P[i] * f(x), 0);
  const kl = -ev((x) => x);
  const fkl = xs.reduce((a, x, i) => a + q[i] * x, 0);
  const est = {} as KlStats['est'];
  for (const k of KL_KEYS) {
    const f = KL_FN[k];
    const mean = ev(f);
    const std = Math.sqrt(ev((x) => (f(x) - mean) ** 2));
    est[k] = { mean, bias: mean - kl, std };
  }
  return { kl, fkl, est };
}

/** 读数：默认 3 位小数，负号用 −，不出现 −0.000；sign 为 true 时正数带 + */
export function klFmt(v: number, digits = 3, sign = false): string {
  const t = Math.abs(v).toFixed(digits);
  if (Number(t) === 0) return t;
  return (v < 0 ? '−' : sign ? '+' : '') + t;
}

/** 几何：x ∈ [−2.5, 2]，y ∈ [−2, 4.5]；图例在 TOP 上面一行 */
export const KC = {
  W: 320,
  X0: 34,
  X1: 306,
  TOP: 26,
  PLOT_H: 150,
  X_MIN: -2.5,
  X_MAX: 2,
  Y_MIN: -2,
  Y_MAX: 4.5,
  STEP: 0.05,
} as const;
export const KC_H = KC.TOP + KC.PLOT_H + 26;

const r2 = (v: number) => Number(v.toFixed(2));

export function kcX(x: number): number {
  if (x < KC.X_MIN - 1e-9 || x > KC.X_MAX + 1e-9) throw new Error(`x = ${x} is outside the plot`);
  return r2(KC.X0 + ((x - KC.X_MIN) / (KC.X_MAX - KC.X_MIN)) * (KC.X1 - KC.X0));
}

export function kcY(y: number): number {
  if (y < KC.Y_MIN - 1e-9 || y > KC.Y_MAX + 1e-9) throw new Error(`y = ${y} is outside the plot`);
  return r2(KC.TOP + ((KC.Y_MAX - y) / (KC.Y_MAX - KC.Y_MIN)) * KC.PLOT_H);
}

/** 估计量的曲线，每 0.05 取一个点 */
export function curvePath(key: KlKey): string {
  const n = Math.round((KC.X_MAX - KC.X_MIN) / KC.STEP);
  const pts: string[] = [];
  for (let i = 0; i <= n; i++) {
    const x = KC.X_MIN + i * KC.STEP;
    pts.push(`${i === 0 ? 'M' : 'L'}${kcX(x)},${kcY(KL_FN[key](x))}`);
  }
  return pts.join(' ');
}

/** token 的点：半径随 π_θ 的概率变大 */
export function dotRadius(p: number): number {
  return r2(3 + 6 * p);
}
