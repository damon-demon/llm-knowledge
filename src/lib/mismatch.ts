/**
 * train-inference-mismatch「图示」的数据和几何：一条 6 个 token 的回答，推理引擎（sampler）和训练引擎（trainer）各给一个概率。
 * ρ_t = π(y_t) / μ(y_t)：同一份权重下 trainer 和 sampler 的比值，是训推不一致（引擎的数值差）；
 * r_t = π′(y_t) / π(y_t)：trainer 现在的权重和采样时的权重之比，是 policy lag，也就是 PPO 的比值。
 * 修正：TIS 把 ρ_t 截到 C；mask 把 ρ_t 落在 [下界, C] 之外的 token 置 0。序列级的比值是各 token 的 ρ 之积，序列级 mask 只设上限。
 * 概率是示意；C = 5 是 2512.01374 的 TIS 截断阈值，[0.5, 5] 是 IcePop（2510.18855）的区间。
 */

export const MM_C = 5;
export const MM_LOW = 0.5;
export const MM_STEP_COUNT = 5;

/** 采样时 sampler（权重 w_k）给的概率 μ */
const MU = [0.62, 0.15, 0.88, 0.01, 0.47, 0.71];
/** trainer 用同一份权重 w_k 重算的概率 π */
const PI = [0.63, 0.15, 0.88, 0.06, 0.46, 0.72];
/** trainer 已经更新到 w_k+2 时的概率 π′ */
const PI_NEW = [0.66, 0.13, 0.9, 0.07, 0.4, 0.75];
/** 刷新以后 sampler 也换成 w_k+2，它给的概率：引擎的数值差大致还在 */
const MU_NEW = [0.65, 0.13, 0.9, 0.01, 0.41, 0.74];

export type MmRowKey = 'mu' | 'pi' | 'rho' | 'cur' | 'r' | 'tis' | 'mask';

/** 行的顺序、左边的名字和联动 key（mu、pi、cur 三行不联动） */
export const MM_ROWS: { key: MmRowKey; label: string; hl?: string }[] = [
  { key: 'mu', label: 'μ 采样' },
  { key: 'pi', label: 'π 重算' },
  { key: 'rho', label: 'ρ = π/μ', hl: 'rho' },
  { key: 'cur', label: 'π′ 当前' },
  { key: 'r', label: 'r = π′/π', hl: 'lag' },
  { key: 'tis', label: 'TIS', hl: 'tis' },
  { key: 'mask', label: 'mask', hl: 'mask' },
];

export interface MmRow {
  key: MmRowKey;
  /** 这一步还没讲到的行画成虚线空格 */
  shown: boolean;
  /** 这一步新出现的行 */
  fresh: boolean;
  cells: number[];
  /** 整条回答的那一格（只有 rho、tis、mask 三行有） */
  seq?: number;
}

export interface MmFrame {
  sampler: string;
  trainer: string;
  rows: MmRow[];
}

export const tisWeight = (rho: number, c = MM_C): number => Math.min(rho, c);
export const maskWeight = (rho: number, low = MM_LOW, high = MM_C): number => (rho >= low && rho <= high ? rho : 0);
/** 出界：TIS 会截、mask 会丢的比值 */
export const outOfRange = (rho: number, low = MM_LOW, high = MM_C): boolean => rho < low || rho > high;

/** 每一步新出现的行（下标是步数，从 0 开始） */
const INTRO: MmRowKey[][] = [['mu'], ['pi', 'rho'], ['cur', 'r'], ['tis', 'mask'], []];

export function mmFrame(step: number): MmFrame {
  if (step < 0 || step >= MM_STEP_COUNT) throw new Error(`mmFrame: step ${step} out of range`);
  const refreshed = step === MM_STEP_COUNT - 1;
  const mu = refreshed ? MU_NEW : MU;
  const pi = refreshed ? PI_NEW : PI;
  const cur = step >= 2 ? PI_NEW : PI;
  const rho = pi.map((p, j) => p / mu[j]);
  const seq = rho.reduce((a, b) => a * b, 1);
  const values: Record<MmRowKey, { cells: number[]; seq?: number }> = {
    mu: { cells: mu },
    pi: { cells: pi },
    rho: { cells: rho, seq },
    cur: { cells: cur },
    r: { cells: cur.map((p, j) => p / pi[j]) },
    tis: { cells: rho.map((v) => tisWeight(v)), seq: tisWeight(seq) },
    mask: { cells: rho.map((v) => maskWeight(v)), seq: seq <= MM_C ? seq : 0 },
  };
  const shownUpTo = new Set(INTRO.slice(0, step + 1).flat());
  return {
    sampler: refreshed ? 'w_k+2' : 'w_k',
    trainer: step >= 2 ? 'w_k+2' : 'w_k',
    rows: MM_ROWS.map(({ key }) => ({ key, shown: shownUpTo.has(key), fresh: INTRO[step].includes(key), ...values[key] })),
  };
}

/** 格子里的数：两位小数，被 mask 掉的写 0 */
export const mmFmt = (v: number): string => (v === 0 ? '0' : v.toFixed(2));

/** 几何：左边一列行名，6 个 token 一列一格，最右是整条回答（∏）那一列 */
export const MM = { W: 360, H: 212, LX: 2, X0: 62, CW: 38, PITCH: 42, SX: 318, Y0: 38, CH: 20, RP: 24, HY: 30, VY: 12 } as const;
export const mmX = (j: number): number => MM.X0 + j * MM.PITCH;
export const mmY = (i: number): number => MM.Y0 + i * MM.RP;
