/**
 * reward-hacking「图示」的数据和几何：Gao 等（2210.10760）的过度优化函数形式。
 * 横轴 d = √KL(π ‖ π_init)，纵轴是相对初始 policy 的 RM 分数（R(0) = 0）。
 * 金标准分数：BoN 是 d(α − βd)，RL 是 d(α − β log d)；proxy 分数画成一条斜率比 α 大的直线。
 * 系数都是示意：α 固定为 1，β 随 proxy RM 变大而变小（Gao 的拟合里 α_RL 几乎不随 RM 大小变，BoN 的 α 会变）；log 是自然对数。
 * 两种方法共用一条横轴只为方便切换：RL 的曲线处处高于 BoN 是示意系数造成的，原文按 KL 算，RL 的优化和过度优化都比 BoN 慢。
 */

export type Method = 'bon' | 'rl';

export const RH_ALPHA = 1;
/** proxy 分数的斜率（示意）：比 α 大，差的那部分是 regressional Goodhart */
export const RH_PROXY = 1.2;
/** 五档 proxy RM 大小对应的 β（示意）：RM 越大，β 越小 */
export const RH_BETA: Record<Method, readonly number[]> = {
  bon: [0.5, 0.4, 0.3, 0.25, 0.2],
  rl: [0.8, 0.7, 0.6, 0.55, 0.5],
};
export const RH_SIZES = ['最小', '较小', '中等', '较大', '最大'] as const;
export const RH_NAME: Record<Method, string> = { bon: 'BoN', rl: 'RL' };

/** 金标准分数：BoN 是 d(α − βd)，RL 是 d(α − β log d)；d = 0 时都是 0 */
export function gold(m: Method, d: number, beta: number, alpha = RH_ALPHA): number {
  if (m === 'bon') return d * (alpha - beta * d);
  return d > 0 ? d * (alpha - beta * Math.log(d)) : 0;
}

/** 金标准分数的峰值：BoN 在 d = α/(2β)，值 α²/(4β)；RL 在 d = e^(α/β − 1)，值 β·d */
export function peak(m: Method, beta: number, alpha = RH_ALPHA): { d: number; gold: number } {
  if (m === 'bon') return { d: alpha / (2 * beta), gold: (alpha * alpha) / (4 * beta) };
  const d = Math.exp(alpha / beta - 1);
  return { d, gold: beta * d };
}

/** 金标准分数回到优化前（0）的 d：BoN 是 α/β，RL 是 e^(α/β) */
export const zero = (m: Method, beta: number, alpha = RH_ALPHA): number => (m === 'bon' ? alpha / beta : Math.exp(alpha / beta));

/** best-of-n 的 KL 闭式解：log n − (n − 1)/n */
export const bonKl = (n: number): number => Math.log(n) - (n - 1) / n;

/** 反过来：BoN 要到给定的 KL，n 要取多大（在 log n 上二分） */
export function bonN(kl: number): number {
  let lo = 0;
  let hi = 40;
  for (let k = 0; k < 80; k++) {
    const m = (lo + hi) / 2;
    if (bonKl(Math.exp(m)) < kl) lo = m;
    else hi = m;
  }
  return Math.exp((lo + hi) / 2);
}

export const rhFmt = (v: number): string => v.toFixed(2);

/** 几何：横轴 d ∈ [0, 5]，纵轴分数 ∈ [−0.5, 4] */
export const RH = { W: 340, H: 226, X0: 34, X1: 312, Y0: 192, Y1: 14, DMAX: 5, YMIN: -0.5, YMAX: 4 } as const;
const r2 = (v: number) => Math.round(v * 100) / 100;
export const rhX = (d: number): number => r2(RH.X0 + (d / RH.DMAX) * (RH.X1 - RH.X0));
export const rhY = (r: number): number => r2(RH.Y0 - ((r - RH.YMIN) / (RH.YMAX - RH.YMIN)) * (RH.Y0 - RH.Y1));

/** 一条曲线：在 d 上均匀取 101 个点，掉出纵轴范围就在边界上截断 */
export function curvePath(f: (d: number) => number): string {
  const pts: string[] = [];
  let prev = { d: 0, r: f(0) };
  for (let i = 0; i <= 100; i++) {
    const d = (RH.DMAX * i) / 100;
    const r = f(d);
    const out = r < RH.YMIN ? RH.YMIN : r > RH.YMAX ? RH.YMAX : null;
    if (out !== null) {
      const t = (out - prev.r) / (r - prev.r);
      pts.push(`${rhX(prev.d + t * (d - prev.d))},${rhY(out)}`);
      break;
    }
    pts.push(`${rhX(d)},${rhY(r)}`);
    prev = { d, r };
  }
  return `M${pts.join(' L')}`;
}
