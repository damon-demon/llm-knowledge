/**
 * ppo-clip-gae「图示」：上图是 PPO 的 clip 目标随概率比 ρ 的变化（优势 A = ±1），
 * 下图是 GAE 里往后第 l 步的 TD 误差 δ_{t+l} 的权重 (γλ)^l（LLM 里常取 γ = 1）。
 */

/** dual-clip 的下界系数 c（A < 0 时目标不低于 c·A）；Ye et al. 2020 用 c = 3 */
export const DUAL_C = 3;

/** clip(ρ, 1 − ε, 1 + ε) */
export const clipRatio = (rho: number, eps: number): number => Math.min(Math.max(rho, 1 - eps), 1 + eps);

/** PPO 的 clip 目标 min(ρA, clip(ρ)·A)；dual 给出时，A < 0 再和 dual·A 取 max（dual-clip） */
export function clipObjective(rho: number, adv: number, eps: number, dual?: number): number {
  const obj = Math.min(rho * adv, clipRatio(rho, eps) * adv);
  return dual !== undefined && adv < 0 ? Math.max(obj, dual * adv) : obj;
}

/** 目标对 ρ 的导数：没被截断时是 A；被截断（这一段是常数）时是 0。正好落在 1 ± ε 上时按没截断算 */
export function clipSlope(rho: number, adv: number, eps: number, dual?: number): number {
  if (adv > 0) return rho > 1 + eps ? 0 : adv;
  if (adv < 0) {
    if (rho < 1 - eps) return 0;
    if (dual !== undefined && rho > dual) return 0;
    return adv;
  }
  return 0;
}

/** 梯度为 0 的 ρ 区间：A > 0 时在 1 + ε 右边；A < 0 时在 1 − ε 左边，dual-clip 再加上 c 右边 */
export function flatZones(adv: number, eps: number, dual?: number): { from: number; to: number; kind: 'clip' | 'dual' }[] {
  if (adv > 0) return [{ from: 1 + eps, to: PC.X_MAX, kind: 'clip' }];
  const zones: { from: number; to: number; kind: 'clip' | 'dual' }[] = [{ from: PC.X_MIN, to: 1 - eps, kind: 'clip' }];
  if (dual !== undefined) zones.push({ from: dual, to: PC.X_MAX, kind: 'dual' });
  return zones;
}

/** GAE 的权重：往后第 l 步的 δ 乘上 (γλ)^l，l = 0 … n − 1 */
export function gaeWeights(lam: number, n: number, gamma = 1): number[] {
  return Array.from({ length: n }, (_, l) => (gamma * lam) ** l);
}

/** 两位小数，负号用 −；四舍五入成 0 的不带负号 */
export function pcFmt(v: number): string {
  const s = v.toFixed(2);
  return Number(s) === 0 ? '0.00' : s.replace('-', '−');
}

/**
 * 图的几何（SVG 坐标，y 向下）。上图横轴 ρ ∈ [X_MIN, X_MAX]，纵轴 A > 0 时是 [0, Y_SPAN]、A < 0 时是 [−Y_SPAN, 0]；
 * 下图是 BARS 根权重柱，高度 1 = BAR_H 像素。
 */
export const PC = {
  W: 320,
  X0: 30,
  X1: 306,
  X_MIN: 0,
  X_MAX: 3.5,
  Y_SPAN: 3.5,
  TOP: 16,
  PLOT_H: 112,
  GAE_TOP: 166,
  BAR_H: 52,
  BARS: 16,
  BAR_STEP: 17,
  BAR_W: 11,
} as const;
export const PC_H = PC.GAE_TOP + PC.BAR_H + 18;

export const pcX = (rho: number): number => Number((PC.X0 + ((rho - PC.X_MIN) / (PC.X_MAX - PC.X_MIN)) * (PC.X1 - PC.X0)).toFixed(2));

/** 上图的纵坐标：A > 0 时 0 在底边，A < 0 时 0 在顶边 */
export function pcY(v: number, adv: number): number {
  const lo = adv > 0 ? 0 : -PC.Y_SPAN;
  if (v < lo - 1e-9 || v > lo + PC.Y_SPAN + 1e-9) throw new Error(`pcY: ${v} is outside [${lo}, ${lo + PC.Y_SPAN}]`);
  return Number((PC.TOP + PC.PLOT_H - ((v - lo) / PC.Y_SPAN) * PC.PLOT_H).toFixed(2));
}

/** clip 目标是分段线性的：在端点和拐点（1 ± ε，dual-clip 的 c）上取值连起来就是精确的折线 */
export function objectivePath(adv: number, eps: number, dual?: number): string {
  const xs = [PC.X_MIN, 1 - eps, 1 + eps, ...(dual !== undefined && adv < 0 ? [dual] : []), PC.X_MAX];
  return xs.map((x, i) => `${i === 0 ? 'M' : 'L'}${pcX(x)},${pcY(clipObjective(x, adv, eps, dual), adv)}`).join(' ');
}

/** 不 clip 的 ρA（虚线），画到纵轴的边为止 */
export function rawPath(adv: number): string {
  return `M${pcX(PC.X_MIN)},${pcY(0, adv)} L${pcX(PC.X_MAX)},${pcY(PC.X_MAX * adv, adv)}`;
}
