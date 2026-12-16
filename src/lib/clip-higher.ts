/**
 * entropy-collapse「图示」的数据和几何：PPO 式 clip 给一个 token 的新概率留了多少空间。
 * clip 的是概率比 ρ = p_new / p_old：A > 0 时 ρ 超过 1 + ε_high、A < 0 时 ρ 低于 1 − ε_low，这个 token 就不再有梯度。
 * 换成概率：上界 (1 + ε_high)·p_old（超过 1 等于不限），下界 (1 − ε_low)·p_old。
 */

/** 对照用的对称 clip（PPO 和 GRPO 的默认值） */
export const CH_SYM = 0.2;

export interface ClipBounds {
  /** A > 0 时 p_new 的上界 (1 + ε_high)·p_old，没有截到 1 */
  up: number;
  /** 上界不小于 1：这个 token 实际上不受 clip 限制 */
  free: boolean;
  /** A < 0 时 p_new 的下界 (1 − ε_low)·p_old */
  down: number;
  /** 对称 ε = 0.2 时的上界 */
  sym: number;
}

export function clipBounds(p: number, epsLow: number, epsHigh: number): ClipBounds {
  const up = (1 + epsHigh) * p;
  return { up, free: up >= 1, down: (1 - epsLow) * p, sym: (1 + CH_SYM) * p };
}

/** 读数：4 位小数 */
export const chFmt = (v: number): string => v.toFixed(4);

/** 几何：横轴 p_old、纵轴 p_new，都是 0 到 1 */
export const CH = { W: 300, H: 290, X0: 38, X1: 288, Y0: 262, Y1: 22 } as const;
const r2 = (v: number) => Math.round(v * 100) / 100;
export const chX = (p: number): number => r2(CH.X0 + p * (CH.X1 - CH.X0));
export const chY = (p: number): number => r2(CH.Y0 - p * (CH.Y0 - CH.Y1));
const pt = (x: number, y: number) => `${chX(x)},${chY(y)}`;

/** A > 0 的上界：从原点沿 (1 + ε)·p 升到 1，再沿 p_new = 1 走到右边 */
export const upperPath = (eps: number): string => `M${pt(0, 0)} L${pt(1 / (1 + eps), 1)} L${pt(1, 1)}`;
/** A < 0 的下界：(1 − ε)·p */
export const lowerPath = (eps: number): string => `M${pt(0, 0)} L${pt(1, 1 - eps)}`;
/** 两条边界之间：A > 0 和 A < 0 时 p_new 都还有梯度的范围 */
export const wedgePoints = (epsLow: number, epsHigh: number): string => [pt(0, 0), pt(1 / (1 + epsHigh), 1), pt(1, 1), pt(1, 1 - epsLow)].join(' ');
