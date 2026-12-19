/**
 * data-curation 页 Explorable 的数据：MinHash 签名切成 b 段、每段 r 个哈希值，相似度为 s 的一对文档成为候选的概率 1 − (1 − s^r)^b，
 * 近似阈值 (1/b)^(1/r)，曲线最陡的点 ((r − 1)/(rb − 1))^(1/r)，去重阈值 t 处、s = 0.5 和 s = 0.9 处的概率。全部按公式算，没有随机数。
 * 和 solutions/pretraining/data_curation.py 一一对应（candidate_probability、lsh_threshold、steepest_point、error_rates、figure_readouts）。
 */

/** b 的滑块：1 到 20 段，初值 14（FineWeb 的 14 段） */
export const LSH_B_MIN = 1;
export const LSH_B_MAX = 20;
export const LSH_B_INIT = 14;
/** r 的滑块：每段 1 到 10 个哈希值，初值 8（FineWeb 的每段 8 个，共 112 个） */
export const LSH_R_MIN = 1;
export const LSH_R_MAX = 10;
export const LSH_R_INIT = 8;
/** 去重阈值 t 的滑块：0.55、0.60、…、0.85，初值 0.75（FineWeb 想抓的相似度） */
export const LSH_TS: number[] = Array.from({ length: 7 }, (_, i) => Number((0.55 + 0.05 * i).toFixed(2)));
export const LSH_T_INIT = 4;
/** 读数里的两个相似度：比滑块上所有的阈值都低的 0.5（假阳性），都高的 0.9（假阴性） */
export const LSH_FP_S = 0.5;
export const LSH_FN_S = 0.9;

function checkBR(b: number, r: number): void {
  if (!(Number.isInteger(b) && b >= 1)) throw new Error(`b = ${b} must be a positive integer`);
  if (!(Number.isInteger(r) && r >= 1)) throw new Error(`r = ${r} must be a positive integer`);
}

/** 相似度为 s 的一对没成为候选的概率：一段的 r 个值全相同的概率是 s^r，b 段都不全相同的概率是 (1 − s^r)^b */
export function lshMiss(s: number, b: number, r: number): number {
  checkBR(b, r);
  if (!(s >= 0) || s > 1) throw new Error(`s = ${s} must be in [0, 1]`);
  return (1 - s ** r) ** b;
}

/** 成为候选的概率 1 − (1 − s^r)^b */
export function lshProb(s: number, b: number, r: number): number {
  return 1 - lshMiss(s, b, r);
}

/** 常用的近似阈值 (1/b)^(1/r) */
export function lshThreshold(b: number, r: number): number {
  checkBR(b, r);
  return (1 / b) ** (1 / r);
}

/** 曲线最陡的点（拐点）：s^r = (r − 1)/(rb − 1)。b = 1 时曲线是 s^r、r = 1 时是 1 − (1 − s)^b，都没有拐点，返回 null */
export function lshSteepest(b: number, r: number): number | null {
  checkBR(b, r);
  if (b === 1 || r === 1) return null;
  return ((r - 1) / (r * b - 1)) ** (1 / r);
}

/** 三位有效数字；小于 0.001 的写成 a.bc×10⁻ⁿ，0 写成 0 */
export function lshFmtP(x: number): string {
  if (!(x >= 0 && x <= 1)) throw new Error(`probability ${x} out of range`);
  if (x === 0) return '0';
  if (x >= 0.001) return x.toPrecision(3);
  const [m, e] = x.toExponential(2).split('e');
  const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
  return `${m}×10${[...e].map((c) => SUP[c]).join('')}`;
}

export interface LshReadouts {
  /** 哈希值的总数 k = b·r */
  k: string;
  thr: string;
  /** 没有拐点时是 null */
  steep: string | null;
  /** 阈值 t 处成为候选的概率 */
  cut: string;
  /** s = 0.5 的一对成为候选的概率 */
  fp: string;
  /** s = 0.9 的一对没成为候选的概率，直接算 (1 − s^r)^b，不用 1 减（b = 20、r = 1 时是 10⁻²⁰，1 减会得到 0） */
  fn: string;
}

export function lshReadouts(b: number, r: number, t: number): LshReadouts {
  const steep = lshSteepest(b, r);
  return {
    k: String(b * r),
    thr: lshThreshold(b, r).toFixed(3),
    steep: steep === null ? null : steep.toFixed(3),
    cut: lshFmtP(lshProb(t, b, r)),
    fp: lshFmtP(lshProb(LSH_FP_S, b, r)),
    fn: lshFmtP(lshMiss(LSH_FN_S, b, r)),
  };
}

/**
 * 几何：横轴 s 从 0 到 1，纵轴概率从 0 到 1。图例两行在 y = 12、27，画图区从 y = 38 到 188。
 */
export const LSHX = { W: 340, H: 218, X0: 30, X1: 330, TOP: 38, PH: 150 } as const;

const r2 = (v: number) => Number(v.toFixed(2));

export function lshxX(s: number): number {
  if (!(s >= 0 && s <= 1)) throw new Error(`s = ${s} is outside the plot`);
  return r2(LSHX.X0 + s * (LSHX.X1 - LSHX.X0));
}

export function lshxY(p: number): number {
  if (!(p >= 0 && p <= 1)) throw new Error(`p = ${p} is outside the plot`);
  return r2(LSHX.TOP + LSHX.PH - p * LSHX.PH);
}

/** 曲线：s 每 0.005 取一个点 */
export function lshxCurve(b: number, r: number): string {
  const pts: string[] = [];
  for (let i = 0; i <= 200; i++) {
    const s = i / 200;
    pts.push(`${i === 0 ? 'M' : 'L'}${lshxX(s)},${lshxY(lshProb(s, b, r))}`);
  }
  return pts.join(' ');
}
