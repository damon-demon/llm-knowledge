// post-training-distillation 的 Explorable：12 个 token 上编的老师分布（两个高斯形的峰），学生只能是一个高斯形的峰，
// 峰的位置 μ 和宽度 σ 在网格上找，一个学生让前向 KL(p_T‖p_S) 最小，一个让反向 KL(p_S‖p_T) 最小。
// 和 solutions/sft-peft/post_training_distillation.py 的 teacher、student、kl、fit、figure 一一对应。

/** token 数 */
export const PTD_N = 12;
/** 老师每个峰的宽度 */
export const PTD_SIG_T = 0.7;
/** 「峰距」滑块：两个峰隔几个 token */
export const PTD_D_MIN = 2;
export const PTD_D_MAX = 6;
export const PTD_D_INIT = 5;
/** 「主峰占比」滑块的四档 */
export const PTD_WS: readonly number[] = [0.6, 0.7, 0.8, 0.9];
export const PTD_W_INIT = 1;
/** 学生的网格：μ 从 0 到 11 每 0.25 一格（45 个），σ 从 0.5 到 6 每 0.25 一格（23 个） */
export const PTD_MUS: readonly number[] = Array.from({ length: 45 }, (_, k) => k * 0.25);
export const PTD_SIGS: readonly number[] = Array.from({ length: 23 }, (_, k) => 0.5 + k * 0.25);
/** 老师给的概率低于它的 token 算「老师几乎不给的」 */
export const PTD_LOW = 0.01;

function normalise(v: number[]): number[] {
  const z = v.reduce((s, x) => s + x, 0);
  return v.map((x) => x / z);
}

/** 老师：峰在 5.5 ∓ d/2（从 0 数），主峰（左边那个）占 w */
export function ptdTeacher(d: number, w: number): number[] {
  if (!(d > 0 && d <= 11)) throw new Error(`peak distance ${d} out of range`);
  if (!(w > 0 && w < 1)) throw new Error(`weight ${w} must be in (0, 1)`);
  const c1 = 5.5 - d / 2;
  const c2 = 5.5 + d / 2;
  const g = (i: number, c: number) => Math.exp(-((i - c) ** 2) / (2 * PTD_SIG_T * PTD_SIG_T));
  return normalise(Array.from({ length: PTD_N }, (_, i) => w * g(i, c1) + (1 - w) * g(i, c2)));
}

/** 学生：一个高斯形的峰，在 12 个 token 上归一化 */
export function ptdStudent(mu: number, sig: number): number[] {
  if (!(sig > 0)) throw new Error(`sigma ${sig} must be positive`);
  return normalise(Array.from({ length: PTD_N }, (_, i) => Math.exp(-((i - mu) ** 2) / (2 * sig * sig))));
}

/** KL(p‖q) = Σ p log(p/q)，p 为 0 的项算 0 */
export function ptdKL(p: readonly number[], q: readonly number[]): number {
  if (p.length !== PTD_N || q.length !== PTD_N) throw new Error(`distributions over ${p.length} and ${q.length} tokens, not ${PTD_N}`);
  let s = 0;
  for (let i = 0; i < PTD_N; i++) if (p[i] > 0) s += p[i] * Math.log(p[i] / q[i]);
  return s;
}

export type PtdDir = 'fwd' | 'rev';
export interface PtdFit {
  mu: number;
  sig: number;
  p: number[];
  kl: number;
}

/** 网格上找 KL 最小的学生：fwd 是 KL(p_T‖p_S)，rev 是 KL(p_S‖p_T)；先 μ 后 σ 逐个试，严格更小才换 */
export function ptdFit(t: readonly number[], dir: PtdDir): PtdFit {
  let best: PtdFit | undefined;
  for (const mu of PTD_MUS)
    for (const sig of PTD_SIGS) {
      const p = ptdStudent(mu, sig);
      const kl = dir === 'fwd' ? ptdKL(t, p) : ptdKL(p, t);
      if (!best || kl < best.kl) best = { mu, sig, p, kl };
    }
  return best!;
}

/** 老师给的概率低于 1% 的 token（从 0 数） */
export function ptdLowTokens(t: readonly number[]): number[] {
  return t.flatMap((x, i) => (x < PTD_LOW ? [i] : []));
}

export const ptdMass = (p: readonly number[], idx: readonly number[]) => idx.reduce((s, i) => s + p[i], 0);
export const ptdPct = (x: number) => `${(100 * x).toFixed(1)}%`;

export interface PtdReadouts {
  peaks: [string, string];
  nLow: number;
  tLow: string;
  fwdAt: string;
  fwdSig: string;
  fwdKL: string;
  fwdLow: string;
  revAt: string;
  revSig: string;
  revKL: string;
  revLow: string;
}

/** 图里的读数：位置从 1 数 */
export function ptdReadouts(d: number, w: number): PtdReadouts {
  const t = ptdTeacher(d, w);
  const low = ptdLowTokens(t);
  const f = ptdFit(t, 'fwd');
  const r = ptdFit(t, 'rev');
  return {
    peaks: [(6.5 - d / 2).toFixed(1), (6.5 + d / 2).toFixed(1)],
    nLow: low.length,
    tLow: ptdPct(ptdMass(t, low)),
    fwdAt: (f.mu + 1).toFixed(2),
    fwdSig: f.sig.toFixed(2),
    fwdKL: f.kl.toFixed(3),
    fwdLow: ptdPct(ptdMass(f.p, low)),
    revAt: (r.mu + 1).toFixed(2),
    revSig: r.sig.toFixed(2),
    revKL: r.kl.toFixed(3),
    revLow: ptdPct(ptdMass(r.p, low)),
  };
}

/** 几何：12 个槽，纵轴 0 到 0.6 */
export const PTDX = { W: 400, H: 196, X0: 40, SLOT: 29, BAR: 17, BASE: 150, PH: 130, PMAX: 0.6, COL_Y: 164, LEGEND_Y: 188 } as const;

/** 第 i 个 token 的槽的中心 */
export function ptdxX(i: number): number {
  if (!(Number.isInteger(i) && i >= 0 && i < PTD_N)) throw new Error(`token ${i} out of range`);
  return PTDX.X0 + i * PTDX.SLOT + PTDX.SLOT / 2;
}

/** 概率 p 的高度对应的 y */
export function ptdxY(p: number): number {
  if (!(p >= 0 && p <= PTDX.PMAX)) throw new Error(`probability ${p} outside the axis`);
  return PTDX.BASE - (p / PTDX.PMAX) * PTDX.PH;
}
