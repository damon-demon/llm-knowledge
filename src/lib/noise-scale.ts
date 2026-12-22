/**
 * batch-size-noise-scale 的图（示意）：1812.06162 的步数–样本数权衡，和换 batch 时两条学习率规则离 SGD 的最优步长有多远。
 * 到同一个 loss，batch 为 B 时要走的步数 S、用的样本数 E 满足 (S/S_min − 1)(E/E_min − 1) = 1（式 2.11），B_crit = E_min/S_min（式 2.12）。
 * 噪声尺度在训练中不变时 B_crit 就等于噪声尺度 B_noise（附录 D.1 每步的代价 1 + B_noise/B），这里取成相等：
 * S/S_min = 1 + B_noise/B，E/E_min = 1 + B/B_noise，B = B_noise 时两个都是 2。
 * 学习率：SGD 在二次近似下的最优步长 ε_opt(B) = ε_max/(1 + B_noise/B)（式 2.6）。两条规则都从 B_0 = 64、学习率取 ε_opt(64) 起放大 batch：
 * 线性规则乘上 B/64，平方根规则乘上 √(B/64)。读数是规则给的学习率除以 ε_opt(B)：线性的是 (B + B_noise)/(64 + B_noise)，平方根的再乘上 √(64/B)。
 * batch 按样本数（序列数）算；九档 batch、三档噪声尺度都是 2 的幂，步数、样本数的倍数都是精确的二进制小数。
 */
export const BN_BATCHES: readonly number[] = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384];
export const BN_NOISES: readonly number[] = [256, 1024, 4096];
/** 两条规则的起点：B_0 = 64 */
export const BN_REF = 64;
/** 两个滑块的初值（档的序号，0 起）：B = 1024（第 4 档），噪声尺度 1024（第 1 档），正好在临界点上 */
export const BN_INIT = { b: 4, n: 1 } as const;

function checkB(b: number) {
  if (!(Number.isFinite(b) && b > 0)) throw new Error(`a batch size must be a positive finite number, got ${b}`);
}
function checkNoise(bn: number) {
  if (!(Number.isFinite(bn) && bn > 0)) throw new Error(`the noise scale must be a positive finite number, got ${bn}`);
}

/** 步数是最少的几倍：S/S_min = 1 + B_noise/B */
export function bnSteps(b: number, bn: number): number {
  checkB(b);
  checkNoise(bn);
  return 1 + bn / b;
}
/** 样本数是最少的几倍：E/E_min = 1 + B/B_noise */
export function bnSamples(b: number, bn: number): number {
  checkB(b);
  checkNoise(bn);
  return 1 + b / bn;
}
/** SGD 的最优步长占 ε_max 的比例：ε_opt(B)/ε_max = 1/(1 + B_noise/B) */
export function bnOpt(b: number, bn: number): number {
  return 1 / bnSteps(b, bn);
}
/** 线性规则的学习率是最优步长的几倍：ε_opt(64)·(B/64) / ε_opt(B) = (B + B_noise)/(64 + B_noise) */
export function bnLin(b: number, bn: number): number {
  checkB(b);
  checkNoise(bn);
  return (b + bn) / (BN_REF + bn);
}
/** 平方根规则的学习率是最优步长的几倍：ε_opt(64)·√(B/64) / ε_opt(B) = √(64/B)·(B + B_noise)/(64 + B_noise) */
export function bnSqrt(b: number, bn: number): number {
  return Math.sqrt(BN_REF / b) * bnLin(b, bn);
}

/** 线性规则正好是最优步长 2 倍的 batch：(B + B_noise)/(64 + B_noise) = 2，即 B = B_noise + 2·64；B 再大，这一步 loss 的期望就不降反升 */
export function bnCross(bn: number): number {
  checkNoise(bn);
  return bn + 2 * BN_REF;
}

/** 倍数的读数：三位有效数字（toPrecision(3)）；图里最大的是 52，到 100 以上 toPrecision 会写成指数，所以只收 [0.1, 100) */
export function bnFmt(x: number): string {
  if (!(x >= 0.1 && x < 100)) throw new Error(`a ratio in [0.1, 100), got ${x}`);
  return x.toPrecision(3);
}

export interface BnReadouts {
  b: string;
  noise: string;
  steps: string;
  samples: string;
  crit: string;
  lin: string;
  cross: string;
  sqrt: string;
}
/** 读数：两个滑块的档写成数，步数、样本数的倍数照原样写（都是精确的二进制小数），临界 batch 取成噪声尺度，两条规则写三位有效数字，线性规则过 2 倍的 batch 是整数 */
export function bnReadouts(bi: number, ni: number): BnReadouts {
  const b = BN_BATCHES[bi];
  const bn = BN_NOISES[ni];
  if (b === undefined) throw new Error(`the batch switch is an integer in [0, 8], got ${bi}`);
  if (bn === undefined) throw new Error(`the noise switch is an integer in [0, 2], got ${ni}`);
  return { b: String(b), noise: String(bn), steps: String(bnSteps(b, bn)), samples: String(bnSamples(b, bn)), crit: String(bn), lin: bnFmt(bnLin(b, bn)), cross: String(bnCross(bn)), sqrt: bnFmt(bnSqrt(b, bn)) };
}

export type BnCurve = 'steps' | 'samples' | 'lin' | 'sqrt';
const CURVE: Record<BnCurve, (b: number, bn: number) => number> = { steps: bnSteps, samples: bnSamples, lin: bnLin, sqrt: bnSqrt };

export const BNX = {
  W: 400,
  H: 212,
  LX: 30,
  LW: 150,
  RX: 230,
  RW: 150,
  /** 横轴：log₂B 从 6 到 14（64 到 16384） */
  XMIN: 6,
  XMAX: 14,
  /** 左边纵轴的 log₂ 从 0 到 7（1 到 128），右边的从 −3 到 6（1/8 到 64） */
  LYMAX: 7,
  RYMIN: -3,
  RYMAX: 6,
  PY: 22,
  PH: 124,
  TICK_Y: 157,
  NAME_Y: 169,
  LEGEND_Y: 189,
  LEGEND_Y2: 205,
} as const;

const fix = (x: number) => Number(x.toFixed(2));
/** 左边：batch B 的横坐标（log₂） */
export function bnxL(b: number): number {
  if (!(b >= 64 && b <= 16384)) throw new Error(`a batch size in [64, 16384], got ${b}`);
  return fix(BNX.LX + ((Math.log2(b) - BNX.XMIN) * BNX.LW) / (BNX.XMAX - BNX.XMIN));
}
/** 右边：batch B 的横坐标（log₂） */
export function bnxR(b: number): number {
  if (!(b >= 64 && b <= 16384)) throw new Error(`a batch size in [64, 16384], got ${b}`);
  return fix(BNX.RX + ((Math.log2(b) - BNX.XMIN) * BNX.RW) / (BNX.XMAX - BNX.XMIN));
}
/** 左边：倍数（1 到 128，log₂）的纵坐标 */
export function bnxYL(v: number): number {
  if (!(v >= 1 && v <= 128)) throw new Error(`a ratio in [1, 128], got ${v}`);
  return fix(BNX.PY + ((BNX.LYMAX - Math.log2(v)) * BNX.PH) / BNX.LYMAX);
}
/** 右边：倍数（1/8 到 64，log₂）的纵坐标 */
export function bnxYR(v: number): number {
  if (!(v >= 0.125 && v <= 64)) throw new Error(`a ratio in [0.125, 64], got ${v}`);
  return fix(BNX.PY + ((BNX.RYMAX - Math.log2(v)) * BNX.PH) / (BNX.RYMAX - BNX.RYMIN));
}
/** 一条曲线：log₂B = 6, 6.05, …, 14（161 个点）处的值，返回 [B, 值] */
export function bnCurve(kind: BnCurve, bn: number): [number, number][] {
  const f = CURVE[kind];
  if (!f) throw new Error(`the curve is one of steps, samples, lin, sqrt, got ${kind}`);
  return Array.from({ length: 161 }, (_, i) => {
    const b = 2 ** (BNX.XMIN + i / 20);
    return [b, f(b, bn)];
  });
}
