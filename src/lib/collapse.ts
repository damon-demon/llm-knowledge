/**
 * synthetic-data 页 Explorable 的数据：50 类的长尾分布（第 k 类的真实概率正比于 1/k）上的递归训练。
 * 每代的模型就是上一代数据里各类的频率，下一代的数据从它采样，有三种做法：替换（只用新采的 n 个）、
 * 保留 10% 真实数据（新采的 n − n/10 个加上第 0 代的前 n/10 个真实样本）、累积（新采的 n 个加到之前所有的数据上）。
 * 随机数是 mulberry32，种子固定是 5；第 0 代按 1/k 的前缀和采，之后按频数的整数前缀和采，两边都只用加减乘除和取整，
 * 所以和 solutions/pretraining/synthetic_data.py 的 collapse_categorical、figure_readouts 逐位相同。
 */
import { mulberry32 } from './mulberry32';

export const MCX_K = 50;
/** 尾部是真实概率最小的 20 类（第 31 到 50 类），真实概率之和约 0.112 */
export const MCX_TAIL = 20;
export const MCX_SEED = 5;
export const MCX_GENS = 30;
/** 每代的样本数：100、200、500、2000，初值 200 */
export const MCX_NS: readonly number[] = [100, 200, 500, 2000];
export const MCX_N_INIT = 1;
export const MCX_MODES = ['replace', 'keep', 'accumulate'] as const;
export type McxMode = (typeof MCX_MODES)[number];
export const MCX_MODE_INIT = 0;
export const MCX_MODE_NAMES: Record<McxMode, string> = { replace: '替换', keep: '保留 10% 真实数据', accumulate: '累积' };
/** 联动 key：三种做法各一条线，对应 synthetic_data.py 里各自那一行 */
export const MCX_MODE_KEYS: Record<McxMode, string> = { replace: 'replace', keep: 'keep', accumulate: 'acc' };
export const MCX_GEN_INIT = 10;

/** 第 j 类的权重 1/j 的前缀和，j 从 1 加到 K（和 Python 一样按顺序逐个加） */
export function mcxZipfCum(): number[] {
  const cum: number[] = [];
  let acc = 0;
  for (let j = 1; j <= MCX_K; j++) {
    acc += 1 / j;
    cum.push(acc);
  }
  return cum;
}

/** 真实分布：第 k 类（k 从 1 起）的概率 (1/k)/H_50 */
export function mcxTrueProbs(): number[] {
  const cum = mcxZipfCum();
  const h = cum[MCX_K - 1];
  return cum.map((_, i) => 1 / (i + 1) / h);
}

/** 和 Python 的 bisect.bisect_right 一样：arr 里不大于 x 的元素个数 */
function bisectRight(arr: readonly number[], x: number): number {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (x < arr[mid]) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

function histogram(samples: readonly number[]): number[] {
  const counts = new Array<number>(MCX_K).fill(0);
  for (const s of samples) counts[s] += 1;
  return counts;
}

/** 按频数采 m 个类：整数 r = ⌊u·总数⌋ 落在哪一段前缀和里就是哪一类，频数是 0 的类永远采不到 */
function drawFromCounts(counts: readonly number[], m: number, rnd: () => number): number[] {
  const cum: number[] = [];
  let acc = 0;
  for (const c of counts) {
    acc += c;
    cum.push(acc);
  }
  const out: number[] = [];
  for (let i = 0; i < m; i++) out.push(bisectRight(cum, Math.floor(rnd() * acc)));
  return out;
}

/** 第 0 代的 n 个真实样本：按 1/k 的前缀和采 */
function realSample(n: number, rnd: () => number): number[] {
  const zc = mcxZipfCum();
  const h = zc[MCX_K - 1];
  const real: number[] = [];
  for (let i = 0; i < n; i++) real.push(bisectRight(zc, rnd() * h));
  return real;
}

/** 保留的做法每代都带上的真实样本：第 0 代的前 n/10 个（向下取整）的频数 */
export function mcxKept(n: number, seed = MCX_SEED): number[] {
  return histogram(realSample(n, mulberry32(seed)).slice(0, Math.floor(n / 10)));
}

const CACHE = new Map<string, number[][]>();

/** 第 0 代到第 gens 代的数据里各类的频数（gens + 1 行，每行 50 个） */
export function mcxRun(n: number, mode: McxMode, seed = MCX_SEED, gens = MCX_GENS): number[][] {
  if (!(MCX_MODES as readonly string[]).includes(mode)) throw new Error(`mode ${mode} is not one of ${MCX_MODES.join(', ')}`);
  if (!(Number.isInteger(n) && n >= 10)) throw new Error(`n = ${n} must be an integer of at least 10`);
  const key = `${n}|${mode}|${seed}|${gens}`;
  const hit = CACHE.get(key);
  if (hit) return hit;
  const rnd = mulberry32(seed);
  const real = realSample(n, rnd);
  let counts = histogram(real);
  const kept = histogram(real.slice(0, Math.floor(n / 10)));
  const history = [counts];
  for (let g = 0; g < gens; g++) {
    const m = mode === 'keep' ? n - Math.floor(n / 10) : n;
    const fresh = histogram(drawFromCounts(counts, m, rnd));
    if (mode === 'replace') counts = fresh;
    else if (mode === 'keep') counts = fresh.map((c, k) => c + kept[k]);
    else counts = counts.map((c, k) => c + fresh[k]);
    history.push(counts);
  }
  CACHE.set(key, history);
  return history;
}

/** 频数大于 0 的类数 */
export function mcxAlive(counts: readonly number[]): number {
  return counts.filter((c) => c > 0).length;
}

/** 尾部 20 类的频率之和 */
export function mcxTailMass(counts: readonly number[]): number {
  const total = counts.reduce((a, b) => a + b, 0);
  return counts.slice(-MCX_TAIL).reduce((a, b) => a + b, 0) / total;
}

export interface McxReadouts {
  /** 还活着的类 */
  alive: string;
  /** 尾部 20 类里还活着的 */
  tailAlive: string;
  /** 尾部 20 类的频率之和，三位小数 */
  tail: string;
  /** 第 1 类的频率，三位小数 */
  head: string;
}

export function mcxReadouts(n: number, mode: McxMode, t: number): McxReadouts {
  if (!(Number.isInteger(t) && t >= 0 && t <= MCX_GENS)) throw new Error(`generation ${t} is outside 0..${MCX_GENS}`);
  const counts = mcxRun(n, mode)[t];
  const total = counts.reduce((a, b) => a + b, 0);
  return {
    alive: String(mcxAlive(counts)),
    tailAlive: String(mcxAlive(counts.slice(-MCX_TAIL))),
    tail: mcxTailMass(counts).toFixed(3),
    head: (counts[0] / total).toFixed(3),
  };
}

/** 真实分布里尾部 20 类的概率之和，约 0.112 */
export const MCX_TRUE_TAIL = mcxTrueProbs()
  .slice(-MCX_TAIL)
  .reduce((a, b) => a + b, 0);

/**
 * 几何：横轴是第 0 到 30 代，两块图上下叠着。上面一块是还活着的类数（0 到 50 类），
 * 下面一块是尾部 20 类的频率之和（0 到 0.15；四个 n、三种做法、31 代里最大的是 0.12）。
 */
export const MCX = { W: 340, H: 238, X0: 34, X1: 330, TOPA: 22, PHA: 72, TOPB: 134, PHB: 72, TAILMAX: 0.15 } as const;

const r2 = (v: number) => Number(v.toFixed(2));

export function mcxGenX(t: number): number {
  if (!(t >= 0 && t <= MCX_GENS)) throw new Error(`generation ${t} is outside the plot`);
  return r2(MCX.X0 + (t / MCX_GENS) * (MCX.X1 - MCX.X0));
}

export function mcxAliveY(a: number): number {
  if (!(a >= 0 && a <= MCX_K)) throw new Error(`${a} classes is outside the plot`);
  return r2(MCX.TOPA + MCX.PHA - (a / MCX_K) * MCX.PHA);
}

export function mcxTailY(m: number): number {
  if (!(m >= 0 && m <= MCX.TAILMAX)) throw new Error(`tail mass ${m} is outside the plot`);
  return r2(MCX.TOPB + MCX.PHB - (m / MCX.TAILMAX) * MCX.PHB);
}

/** 一种做法的还活着的类数：第 0 代到第 30 代，31 个点 */
export function mcxAliveLine(n: number, mode: McxMode): string {
  return mcxRun(n, mode)
    .map((c, t) => `${t === 0 ? 'M' : 'L'}${mcxGenX(t)},${mcxAliveY(mcxAlive(c))}`)
    .join(' ');
}

/** 一种做法的尾部 20 类的频率之和：第 0 代到第 30 代，31 个点 */
export function mcxTailLine(n: number, mode: McxMode): string {
  return mcxRun(n, mode)
    .map((c, t) => `${t === 0 ? 'M' : 'L'}${mcxGenX(t)},${mcxTailY(mcxTailMass(c))}`)
    .join(' ');
}
