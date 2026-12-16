/**
 * overthinking「图示」：三种长度奖励随回答长度怎么变，和 solutions/reasoning/overthinking.py 是同样的公式。
 * Kimi k1.5（2501.12599 §2.3.3）：一组回答里用组内最短、最长把长度归一化，λ = 0.5 − (len − min) / (max − min)；答对拿 λ，答错拿 min(0, λ)；一组一样长时都是 0。
 * L1-Exact（2503.04697）：答对得 1，再扣 α |N − n|，N 是提示里写的目标长度。
 * DAPO 的软超长惩罚（2503.14476）：L_max − L_cache 以下不扣，之后线性扣到 L_max 时的 −1，再长也是 −1；只看长度，不看对错。
 * 示意：组内长度、目标长度和系数都是假设的，曲线按公式精确算出（折线的拐点就是公式的分段点）。
 */

/** 滑块的单位和横轴的范围（token） */
export const LR_UNIT = 512;
export const LR_X_MAX = 24576;

export function kimiReward(len: number, lo: number, hi: number, correct: boolean): number {
  if (hi === lo) return 0;
  const lam = 0.5 - (len - lo) / (hi - lo);
  return correct ? lam : Math.min(0, lam);
}

export const l1Reward = (len: number, target: number, alpha: number, correct: boolean): number => (correct ? 1 : 0) - alpha * Math.abs(target - len);

export function dapoPenalty(len: number, lmax: number, lcache: number): number {
  if (len <= lmax - lcache) return 0;
  return -Math.min((len - (lmax - lcache)) / lcache, 1);
}

export type Pt = [number, number];

/** 三种奖励的折线（长度, 奖励）：Kimi 只在组内最短到最长之间有定义；L1 和 DAPO 画满整个横轴 */
export function kimiPoints(lo: number, hi: number, correct: boolean): Pt[] {
  if (hi === lo) return [[lo, 0]];
  const mid = (lo + hi) / 2;
  return correct ? [[lo, 0.5], [hi, -0.5]] : [[lo, 0], [mid, 0], [hi, -0.5]];
}
export function l1Points(target: number, alpha: number, correct: boolean): Pt[] {
  return [0, target, LR_X_MAX].map((x): Pt => [x, l1Reward(x, target, alpha, correct)]);
}
export function dapoPoints(lmax: number, lcache: number): Pt[] {
  const start = lmax - lcache;
  const pts: Pt[] = [[0, 0], [start, 0], [lmax, -1]];
  return lmax < LR_X_MAX ? [...pts, [LR_X_MAX, -1]] : pts;
}

/** 把折线在 floor 以下的部分剪掉（L1 偏得远时远低于 −1），返回留下的几段；交点按线性插值精确算出 */
export function clipBelow(pts: readonly Pt[], floor = -1): Pt[][] {
  const runs: Pt[][] = [];
  let cur: Pt[] = [];
  pts.forEach(([x, v], i) => {
    if (i > 0) {
      const [px, pv] = pts[i - 1];
      if ((pv < floor) !== (v < floor)) {
        const t = (floor - pv) / (v - pv);
        const c: Pt = [px + t * (x - px), floor];
        if (pv < floor) cur = [c];
        else {
          cur.push(c);
          runs.push(cur);
          cur = [];
        }
      }
    }
    if (v >= floor) cur.push([x, v]);
  });
  if (cur.length > 0) runs.push(cur);
  return runs.filter((r) => r.length > 1);
}

/** 几何（SVG 坐标）：三块从上到下，每块的纵轴都是 −1 到 1；横轴 0 到 LR_X_MAX，画在最下面 */
export const LR = {
  W: 360,
  X0: 34,
  X1: 350,
  PANEL_H: 74,
  PLOT_TOP: 16,
  PLOT_H: 50,
  TICK_Y: 226,
  CAPTION_Y: 238,
  LEGEND_Y: 252,
  H: 260,
} as const;
const r2 = (v: number): number => Math.round(v * 100) / 100;
export const lrX = (len: number): number => r2(LR.X0 + (len / LR_X_MAX) * (LR.X1 - LR.X0));
export const lrY = (panel: number, v: number): number => r2(panel * LR.PANEL_H + LR.PLOT_TOP + ((1 - v) / 2) * LR.PLOT_H);

/** 一段或几段折线的 SVG path */
export function lrPath(panel: number, runs: readonly Pt[][]): string {
  return runs.map((run) => run.map(([x, v], i) => `${i === 0 ? 'M' : 'L'}${lrX(x)} ${lrY(panel, v)}`).join(' ')).join(' ');
}

/** 初始值（滑块的格数，一格 LR_UNIT 个 token；α 以 10⁻⁴ 为单位） */
export const LR_INIT = { lo: 8, hi: 32, target: 8, alpha: 3, lmax: 40, lcache: 8 } as const;
