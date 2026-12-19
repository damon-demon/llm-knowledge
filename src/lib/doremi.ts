// data-mixing 的 Stepper：DoReMi（2305.10429 v4 的算法 1）在三个玩具领域上的一轮更新和三轮的平均。
// 每一轮：每个 token 的超额 loss ℓ_θ − ℓ_ref 截断到 0、按领域平均得到 λ，权重乘上 exp(ηλ) 再归一化，
// 最后和均匀分布按 c 混合；输出的是各轮权重的平均。超额 loss 是编的（不是真的训一个代理模型），
// c 取 0.1 让混合看得出来（论文 v4 是 10⁻³，v1、v2 是 10⁻⁴）。和 solutions/pretraining/data_mixing.py 的 DOREMI_* 一样。

export const DRM_DOMAINS = ['网页', '代码', '数学'] as const;
export const DRM_ETA = 1;
export const DRM_C = 0.1;
/** 三轮 × 三个领域 × 每个领域 4 个 token 的超额 loss ℓ_θ − ℓ_ref */
export const DRM_EXCESS: readonly (readonly (readonly number[])[])[] = [
  [
    [0.8, -0.2, 0.4, 0.2],
    [1.2, 0.6, -0.4, 1.0],
    [0.1, -0.3, 0.2, -0.2],
  ],
  [
    [0.6, 0.2, -0.1, 0.3],
    [0.5, 0.3, -0.2, 0.4],
    [0.2, 0.0, -0.1, 0.2],
  ],
  [
    [0.4, 0.1, 0.3, -0.2],
    [0.2, -0.1, 0.3, 0.1],
    [0.1, 0.1, -0.2, 0.0],
  ],
];

function checkWeights(w: readonly number[]): void {
  if (w.length === 0 || w.some((x) => !(x >= 0))) throw new Error(`weights ${w.join(', ')} must be non-negative`);
  const s = w.reduce((a, b) => a + b, 0);
  if (Math.abs(s - 1) > 1e-9) throw new Error(`weights sum to ${s}, not 1`);
}

/** 每个 token 的超额 loss 截断到 0 */
export function drmClip(excess: readonly number[]): number[] {
  return excess.map((x) => Math.max(x, 0));
}

/** 一个领域的 λ：截断以后按这个领域的 token 数平均 */
export function drmLambda(excess: readonly number[]): number {
  if (excess.length === 0) throw new Error('a domain needs at least one token');
  return drmClip(excess).reduce((a, b) => a + b, 0) / excess.length;
}

/** 乘上 exp(ηλ) 再归一化 */
export function drmUpdate(w: readonly number[], lam: readonly number[], eta: number): number[] {
  checkWeights(w);
  if (lam.length !== w.length) throw new Error(`${lam.length} excess losses for ${w.length} domains`);
  const a = w.map((x, i) => x * Math.exp(eta * lam[i]));
  const s = a.reduce((p, q) => p + q, 0);
  return a.map((x) => x / s);
}

/** 和均匀分布混合：(1 − c)·w + c/K */
export function drmSmooth(a: readonly number[], c: number): number[] {
  if (!(c >= 0 && c <= 1)) throw new Error(`c = ${c} must be in [0, 1]`);
  checkWeights(a);
  return a.map((x) => (1 - c) * x + c / a.length);
}

export interface DrmRound {
  clipped: number[][];
  lam: number[];
  upd: number[];
  w: number[];
}

/** 从均匀的权重开始跑完所有轮，返回每一轮的中间量和各轮权重的平均 */
export function drmRun(excess: readonly (readonly (readonly number[])[])[], eta: number, c: number): { rounds: DrmRound[]; mean: number[] } {
  if (excess.length === 0) throw new Error('at least one round');
  const k = excess[0].length;
  let w = Array.from({ length: k }, () => 1 / k);
  const rounds: DrmRound[] = [];
  for (const ex of excess) {
    const lam = ex.map(drmLambda);
    const upd = drmUpdate(w, lam, eta);
    w = drmSmooth(upd, c);
    rounds.push({ clipped: ex.map(drmClip), lam, upd, w });
  }
  const mean = Array.from({ length: k }, (_, i) => rounds.reduce((s, r) => s + r.w[i], 0) / rounds.length);
  return { rounds, mean };
}

/** 权重和 λ 都写三位小数 */
export const drmFmt = (x: number): string => x.toFixed(3);
/** 超额 loss 写一位小数，负数用真正的减号 */
export const drmFmtLoss = (x: number): string => (x < 0 ? `−${(-x).toFixed(1)}` : x.toFixed(1));

/** 画板：三行（一个领域一行），每行 4 个 token 格子、λ 和权重的条 */
export const DRX = { W: 340, H: 196, TOP: 30, ROW: 52, CELL_X: 48, CELL_W: 30, CELL_GAP: 4, CELL_H: 22, LAM_X: 196, BAR_X: 252, BAR_MAX: 84 } as const;

/** 第 i 行的纵坐标（格子的上沿） */
export function drxRowY(i: number): number {
  if (!(Number.isInteger(i) && i >= 0 && i < DRM_DOMAINS.length)) throw new Error(`row ${i} out of range`);
  return DRX.TOP + i * DRX.ROW;
}

/** 第 j 个 token 格子的横坐标 */
export function drxCellX(j: number): number {
  if (!(Number.isInteger(j) && j >= 0 && j < 4)) throw new Error(`cell ${j} out of range`);
  return DRX.CELL_X + j * (DRX.CELL_W + DRX.CELL_GAP);
}

/** 权重 w 的条长：权重 0.5 是满格 */
export function drxBar(w: number): number {
  if (!(w >= 0 && w <= 0.5)) throw new Error(`weight ${w} does not fit the bar`);
  return Math.round(w * 2 * DRX.BAR_MAX * 100) / 100;
}
