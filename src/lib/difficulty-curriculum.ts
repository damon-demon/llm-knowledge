/**
 * difficulty-curriculum 页 Explorable 的数据：三个题库、每题采 G 个回答时零优势组的比例、过采样倍数、组内 reward 方差的期望、平衡过滤留下的组的比例。
 * 每个题库 110 道题，按当前模型的通过率 p 分成 0、0.1、…、1 共 11 档。同一道题的 G 个回答相互独立、答对的概率都是 p。
 * 和 solutions/rl-gym/difficulty_curriculum.py 一一对应：同样的题库、同样的公式；Python 用 NumPy 的浮点数算，它的测试用分数算出精确值来核对；这里也用浮点数。
 */

/** 11 档通过率 p = k / 10 */
export const DC_P: number[] = Array.from({ length: 11 }, (_, k) => k / 10);

export const DC_POOLS = ['hard', 'uniform', 'easy'] as const;
export type DcPool = (typeof DC_POOLS)[number];
export const DC_POOL_LABEL: Record<DcPool, string> = { hard: '偏难', uniform: '均匀', easy: '偏易' };

/** 每档的题数（p = 0、0.1、…、1），每个题库合计 110 道 */
export const DC_COUNTS: Record<DcPool, number[]> = {
  hard: [33, 17, 13, 11, 9, 8, 7, 5, 4, 2, 1],
  uniform: [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10],
  easy: [1, 1, 2, 2, 3, 5, 7, 10, 15, 24, 40],
};

/** G 的滑块：2、4、8、16、32，初值 8 */
export const DC_GS = [2, 4, 8, 16, 32] as const;
export const DC_G_INIT = 2;
/** 一个 batch 要凑满的有效组数（2504.03380 每步 16 个 prompt） */
export const DC_BATCH = 16;
/** 平衡过滤的窗口：组内通过率 c/G 在 [0.2, 0.8] 里（两端都算）的组留下（2504.03380 v2 §3.4 的例子） */
export const DC_BAND = { LO: 0.2, HI: 0.8 } as const;

function checkG(G: number): void {
  if (!Number.isInteger(G) || G < 1) throw new Error(`G = ${G} must be an integer ≥ 1`);
}

/** 一组 G 个回答全对或全错的概率：p^G + (1 − p)^G */
export function dcZeroAdv(p: number, G: number): number {
  checkG(G);
  return p ** G + (1 - p) ** G;
}

/** 组内 reward 除以 G 的样本方差的期望：p(1 − p)(G − 1)/G */
export function dcVar(p: number, G: number): number {
  checkG(G);
  return (p * (1 - p) * (G - 1)) / G;
}

/** 按题数加权的平均 */
function poolMean(pool: DcPool, f: (p: number) => number): number {
  const c = DC_COUNTS[pool];
  const n = c.reduce((a, b) => a + b, 0);
  return c.reduce((s, ck, k) => s + ck * f(DC_P[k]), 0) / n;
}

/** 过采样倍数：零优势组的比例是 z 时，平均每得到一个有效组要采 1/(1 − z) 组（几何分布的期望） */
export function dcFactor(z: number): number {
  if (!(z >= 0 && z < 1)) throw new Error(`z = ${z}: every group has zero advantage`);
  return 1 / (1 - z);
}

/** 凑满 B 个有效组：平均要采 B/(1 − z) 组；一轮一次发出去的组数向上取整到整组 */
export function dcFill(B: number, z: number): { mean: number; send: number } {
  const mean = B * dcFactor(z);
  return { mean, send: Math.ceil(mean - 1e-9) };
}

/** 一组 G 个回答里答对 c 个的概率是二项分布；组内通过率 c/G 落在窗口里（两端都算）的概率 */
export function dcBandKeep(p: number, G: number, lo: number = DC_BAND.LO, hi: number = DC_BAND.HI): number {
  checkG(G);
  let s = 0;
  let binom = 1;
  for (let c = 0; c <= G; c++) {
    if (c > 0) binom = (binom * (G - c + 1)) / c;
    const r = c / G;
    if (r >= lo - 1e-12 && r <= hi + 1e-12) s += binom * p ** c * (1 - p) ** (G - c);
  }
  return s;
}

export interface DcStats {
  /** 零优势组的比例（期望） */
  zero: number;
  factor: number;
  fill: { mean: number; send: number };
  /** 组内 reward 方差的期望（除以 G） */
  variance: number;
  /** 平衡过滤留下的组的比例，和它的过采样倍数 */
  band: number;
  bandFactor: number;
}

export function dcStats(pool: DcPool, G: number): DcStats {
  const zero = poolMean(pool, (p) => dcZeroAdv(p, G));
  const band = poolMean(pool, (p) => dcBandKeep(p, G));
  return { zero, factor: dcFactor(zero), fill: dcFill(DC_BATCH, zero), variance: poolMean(pool, (p) => dcVar(p, G)), band, bandFactor: dcFactor(1 - band) };
}

/** 每档的柱子：题数 n，其中期望有 n·P₀ 道题这一组是零优势 */
export function dcBars(pool: DcPool, G: number): { p: number; n: number; zero: number }[] {
  return DC_COUNTS[pool].map((n, k) => ({ p: DC_P[k], n, zero: n * dcZeroAdv(DC_P[k], G) }));
}

export function dcFmt(x: number, digits = 3): string {
  return x.toFixed(digits);
}

/**
 * 几何：上面是 P₀ 和 p(1 − p) 两条曲线（y 从 0 到 1），下面是题库的柱状图（题数从 0 到 40），两者共用横轴 p。
 * 第一行图例在 y = 13，第二行在 y = 137。
 */
export const DCX = { W: 340, X0: 44, X1: 324, TOP: 24, PH: 100, HT: 144, HH: 80, NMAX: 40, BW: 18, H: 256 } as const;

const r2 = (v: number) => Number(v.toFixed(2));

export function dcX(p: number): number {
  if (p < -1e-9 || p > 1 + 1e-9) throw new Error(`p = ${p} is outside the plot`);
  return r2(DCX.X0 + p * (DCX.X1 - DCX.X0));
}

export function dcY(v: number): number {
  if (v < -1e-9 || v > 1 + 1e-9) throw new Error(`y = ${v} is outside the plot`);
  return r2(DCX.TOP + (1 - v) * DCX.PH);
}

/** 柱子的高度：题数 n 对应的像素 */
export function dcH(n: number): number {
  if (n < -1e-9 || n > DCX.NMAX + 1e-9) throw new Error(`n = ${n} is outside the plot`);
  return r2((n / DCX.NMAX) * DCX.HH);
}

/** 曲线：p 每 0.02 取一个点 */
export function dcCurve(f: (p: number) => number): string {
  const pts: string[] = [];
  for (let i = 0; i <= 50; i++) pts.push(`${i === 0 ? 'M' : 'L'}${dcX(i / 50)},${dcY(f(i / 50))}`);
  return pts.join(' ');
}
