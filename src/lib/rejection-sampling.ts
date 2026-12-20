/**
 * sft-data-synthesis 页 Explorable 的数据（示意）：20 道题的通过率 p（采一个回答、答对的概率），从 0.9 降到 0.02。
 * 每道题采 k 个回答，留下答对的，每道题最多留 cap 条（null 是不限）；打开补采时，一条都没留下的题再采 2k 个。
 * 全部按二项分布精确算（占比是两个期望之比），幂按循环乘出来，没有随机数。
 * 和 solutions/sft-peft/sft_data_synthesis.py 一一对应（keep_prob、capped_mean、prompt_stats、totals、figure_readouts）。
 */

/** 20 道题的通过率，按从高到低排 */
export const RS_P: readonly number[] = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.07, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02];
/** 「采样数 k」的滑块（每道题采几个）：7 档，初值 8 */
export const RS_KS: readonly number[] = [1, 2, 4, 8, 16, 32, 64];
export const RS_K_INIT = 3;
/** 「最多留几条」的滑块（每道题）：5 档，null 是不限，初值不限 */
export const RS_CAPS: readonly (number | null)[] = [1, 2, 4, 8, null];
export const RS_CAP_INIT = 4;
/** 「补采 2k 个」的开关：一条都没留下的题再采 RS_EXTRA × k 个 */
export const RS_EXTRA = 2;

export type RsBand = 'easy' | 'mid' | 'hard';
export const RS_BANDS: readonly RsBand[] = ['easy', 'mid', 'hard'];
export const RS_BAND_NAMES: Record<RsBand, string> = { easy: '易', mid: '中', hard: '难' };

function checkP(p: number): void {
  if (!(p >= 0 && p <= 1)) throw new Error(`pass rate ${p} must be in [0, 1]`);
}

function checkN(n: number, name: string): void {
  if (!(Number.isInteger(n) && n >= 0)) throw new Error(`${name} = ${n} must be a non-negative integer`);
}

function checkCap(cap: number | null): void {
  if (cap !== null && !(Number.isInteger(cap) && cap >= 1)) throw new Error(`cap = ${cap} must be a positive integer or null`);
}

/** x 的 n 次方，按循环乘出来（两个孪生的每一步都是同样的乘法，结果逐位一样） */
export function rsPow(x: number, n: number): number {
  checkN(n, 'n');
  let r = 1;
  for (let i = 0; i < n; i++) r *= x;
  return r;
}

/** 易：p ≥ 0.5；中：0.1 ≤ p < 0.5；难：p < 0.1 */
export function rsBand(p: number): RsBand {
  checkP(p);
  if (p >= 0.5) return 'easy';
  if (p >= 0.1) return 'mid';
  return 'hard';
}

/** 采 n 个、留下样本的概率：n 个都答错的概率是 (1 − p)^n */
export function rsKeepProb(p: number, n: number): number {
  checkP(p);
  return 1 - rsPow(1 - p, n);
}

/**
 * 采 n 个、答对的个数 X ~ Binomial(n, p)，每道题最多留 cap 条时留下的条数的期望 E[min(X, cap)]。
 * cap 是 null（不限）或不小于 n 时就是 np；否则 E[min(X, cap)] = Σ_{j=0}^{cap−1} P(X > j)，只用到分布的前 cap 项。
 */
export function rsCappedMean(p: number, n: number, cap: number | null): number {
  checkP(p);
  checkN(n, 'n');
  checkCap(cap);
  if (cap === null || cap >= n) return n * p;
  const q = 1 - p;
  let c = 1;
  let cdf = 0;
  let total = 0;
  for (let j = 0; j < cap; j++) {
    if (j > 0) c = (c * (n - j + 1)) / j;
    cdf += c * rsPow(p, j) * rsPow(q, n - j);
    total += 1 - cdf;
  }
  return total;
}

export interface RsPrompt {
  p: number;
  band: RsBand;
  /** 只采第一轮的 k 个时留下样本的概率 */
  base: number;
  /** 算上补采以后留下样本的概率（不补采时等于 base） */
  keep: number;
  /** 留下的条数的期望 */
  kept: number;
  /** 采样数的期望 */
  samples: number;
}

/** 一道题：先采 k 个；补采时，第一轮一条都没留下（概率 (1 − p)^k）再采 2k 个 */
export function rsPrompt(p: number, k: number, cap: number | null, resample: boolean): RsPrompt {
  checkN(k, 'k');
  const extra = resample ? RS_EXTRA * k : 0;
  const miss = rsPow(1 - p, k);
  return {
    p,
    band: rsBand(p),
    base: rsKeepProb(p, k),
    keep: rsKeepProb(p, k + extra),
    kept: rsCappedMean(p, k, cap) + miss * rsCappedMean(p, extra, cap),
    samples: k + miss * extra,
  };
}

export interface RsTotals {
  rows: RsPrompt[];
  /** 留下样本的题数的期望，其中难题的 */
  prompts: number;
  hardPrompts: number;
  /** 留下的条数的期望，其中难题的 */
  kept: number;
  hardKept: number;
  /** 难题在保留的样本里的占比：两个期望之比（不是在留下样本的题里的占比） */
  hardShare: number;
  /** 采样数的期望 */
  samples: number;
}

/** 20 道题加起来（从左到右依次加） */
export function rsTotals(k: number, cap: number | null, resample: boolean, ps: readonly number[] = RS_P): RsTotals {
  const rows = ps.map((p) => rsPrompt(p, k, cap, resample));
  const sum = (f: (r: RsPrompt) => number, only?: RsBand) => rows.reduce((a, r) => (only && r.band !== only ? a : a + f(r)), 0);
  const kept = sum((r) => r.kept);
  if (kept === 0) throw new Error('nothing is kept');
  const hardKept = sum((r) => r.kept, 'hard');
  return {
    rows,
    prompts: sum((r) => r.keep),
    hardPrompts: sum((r) => r.keep, 'hard'),
    kept,
    hardKept,
    hardShare: hardKept / kept,
    samples: sum((r) => r.samples),
  };
}

/** 各档的题数：易 5、中 7、难 8 */
export function rsBandCounts(ps: readonly number[] = RS_P): Record<RsBand, number> {
  const out: Record<RsBand, number> = { easy: 0, mid: 0, hard: 0 };
  for (const p of ps) out[rsBand(p)] += 1;
  return out;
}

export interface RsReadouts {
  prompts: string;
  hard: string;
  kept: string;
  share: string;
  samples: string;
}

/** 读数：期望都保留一位小数，占比是一位小数的百分数（滑块的 70 种组合里没有落在进位中点附近的数） */
export function rsReadouts(k: number, cap: number | null, resample: boolean): RsReadouts {
  const t = rsTotals(k, cap, resample);
  return {
    prompts: t.prompts.toFixed(1),
    hard: t.hardPrompts.toFixed(1),
    kept: t.kept.toFixed(1),
    share: `${(100 * t.hardShare).toFixed(1)}%`,
    samples: t.samples.toFixed(1),
  };
}

export const rsFmtCap = (cap: number | null): string => (cap === null ? '不限' : String(cap));

/**
 * 几何：左边 20 根柱从 x = 34 起（左边留给纵轴的刻度，100% 的字最左到 x ≈ 5），每根占 10px、宽 7px，柱高是留下样本的概率（0 到 1，线性）；
 * 右边两根堆叠柱，三档在 20 道题里的占比和在保留的样本（期望）里的占比，从下到上是易、中、难。图例一行在 y = 12，画图区从 y = 28 到 168。
 */
export const RSX = { W: 346, H: 202, X0: 34, TOP: 28, PH: 140, SLOT: 10, BAR: 7, SX: [252, 298] as const, SW: 32 } as const;

const r2 = (v: number) => Number(v.toFixed(2));

export function rsxY(v: number): number {
  if (!(v >= 0 && v <= 1)) throw new Error(`value ${v} is outside the plot`);
  return r2(RSX.TOP + RSX.PH - v * RSX.PH);
}

export function rsxBarX(i: number): number {
  if (!(Number.isInteger(i) && i >= 0 && i < RS_P.length)) throw new Error(`prompt ${i} out of range`);
  return r2(RSX.X0 + i * RSX.SLOT + (RSX.SLOT - RSX.BAR) / 2);
}

export interface RsSeg {
  band: RsBand;
  y: number;
  h: number;
}

/** 一根堆叠柱：shares 是易、中、难的占比（加起来是 1），从下往上堆 */
export function rsxStack(shares: Record<RsBand, number>): RsSeg[] {
  const out: RsSeg[] = [];
  let acc = 0;
  for (const band of RS_BANDS) {
    const lo = rsxY(Math.min(1, acc));
    acc += shares[band];
    const hi = rsxY(Math.min(1, acc));
    out.push({ band, y: hi, h: r2(lo - hi) });
  }
  return out;
}

/** 两根堆叠柱的占比：题目按题数，样本按留下的条数的期望 */
export function rsShares(t: RsTotals): { prompts: Record<RsBand, number>; kept: Record<RsBand, number> } {
  const n = rsBandCounts();
  const kept: Record<RsBand, number> = { easy: 0, mid: 0, hard: 0 };
  for (const r of t.rows) kept[r.band] += r.kept;
  const total = RS_P.length;
  return {
    prompts: { easy: n.easy / total, mid: n.mid / total, hard: n.hard / total },
    kept: { easy: kept.easy / t.kept, mid: kept.mid / t.kept, hard: kept.hard / t.kept },
  };
}
