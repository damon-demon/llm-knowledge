// catastrophic-forgetting 的 Explorable：一道题的 8 个示意回答，底座 π₀ 的概率是编的，新任务认为答案 2、5、7 对（S）。
// 两条从底座出发的路：KL 最小解（S 里按底座的比例放大、S 外按比例变小）和 SFT（把概率推向示范的回答），
// 都写成底座和各自终点的混合 (1 − λ)π₀ + λ·终点，同一个 λ 下新任务的成功率一样。KL 都是 KL(π‖π₀)。
// 和 solutions/sft-peft/catastrophic_forgetting.py 的 success、kl、kl_minimal_solution、sft_mix、figure 一一对应。

/** 底座对 8 个回答的概率（编的） */
export const CF_P0: readonly number[] = [0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.06, 0.04];
/** 新任务认为对的回答（从 0 数）：答案 2、5、7 */
export const CF_S: readonly number[] = [1, 4, 6];
/** 「SFT 目标」滑块的五档 */
export const CF_TARGET_NAMES = ['答案 2', '答案 5', '答案 7', '均匀', '按底座'] as const;
export const CF_TARGET_INIT = 0;
/** 「进度 λ」滑块：0 到 1，每档 0.1 */
export const CF_LAM_STEPS = 10;
export const CF_LAM_INIT = 10;

const N = CF_P0.length;
const inS = (j: number) => CF_S.includes(j);

function checkDist(p: readonly number[]): void {
  if (p.length !== N) throw new Error(`a distribution over ${p.length} answers, not ${N}`);
}

/** 新任务的成功率：π 放在 S 上的概率 */
export function cfSuccess(p: readonly number[]): number {
  checkDist(p);
  return CF_S.reduce((s, j) => s + p[j], 0);
}

/** KL(p‖q) = Σ p log(p/q)，p 为 0 的项算 0；q 为 0 而 p 不为 0 时是无穷大 */
export function cfKL(p: readonly number[], q: readonly number[]): number {
  checkDist(p);
  checkDist(q);
  let s = 0;
  for (let j = 0; j < N; j++) {
    if (p[j] === 0) continue;
    if (q[j] === 0) return Infinity;
    s += p[j] * Math.log(p[j] / q[j]);
  }
  return s;
}

/** 底座限制在 S 上、再归一化：成功率 100% 时 KL(π‖π₀) 最小的分布 */
export function cfStar(): number[] {
  const z = cfSuccess(CF_P0);
  return CF_P0.map((x, j) => (inS(j) ? x / z : 0));
}

/** 五档 SFT 目标：示范只给一个答案（2、5、7）、S 里均匀、按底座的比例（就是 cfStar） */
export function cfTarget(i: number): number[] {
  if (!(Number.isInteger(i) && i >= 0 && i < CF_TARGET_NAMES.length)) throw new Error(`target ${i} out of range`);
  if (i < 3) return CF_P0.map((_, j) => (j === CF_S[i] ? 1 : 0));
  if (i === 3) return CF_P0.map((_, j) => (inS(j) ? 1 / CF_S.length : 0));
  return cfStar();
}

/** 底座和终点按概率混合：(1 − λ)π₀ + λ·终点（不是在 log 概率上插值） */
export function cfMix(target: readonly number[], lam: number): number[] {
  checkDist(target);
  if (!(lam >= 0 && lam <= 1)) throw new Error(`lambda = ${lam} must be in [0, 1]`);
  return CF_P0.map((x, j) => (1 - lam) * x + lam * target[j]);
}

/** 同样成功率下 KL(π‖π₀) 最小的分布：S 里按底座的比例放大、S 外按比例变小；等于 cfMix(cfStar(), λ) */
export function cfProj(lam: number): number[] {
  return cfMix(cfStar(), lam);
}

/** 百分数，一位小数 */
export function cfPct(x: number): string {
  return `${(100 * x).toFixed(1)}%`;
}

/** 读数和柱子上的数 */
export function cfReadouts(target: number, lam: number) {
  const sft = cfMix(cfTarget(target), lam);
  const proj = cfProj(lam);
  return {
    succ: cfPct(cfSuccess(sft)),
    klProj: cfKL(proj, CF_P0).toFixed(3),
    klSft: cfKL(sft, CF_P0).toFixed(3),
    floor: (-Math.log(cfSuccess(CF_P0))).toFixed(3),
  };
}

/** 图的几何：三行柱状图（底座、KL 最小解、SFT），每行 8 根柱，概率 1 时柱高 PH */
export const CFX = {
  W: 400,
  H: 200,
  NAME_X: 68,
  X0: 76,
  SLOT: 39,
  BAR: 25,
  HEAD_Y: 12,
  ROW0: 20,
  ROW: 54,
  BASE: 44,
  PH: 40,
  LEGEND_Y: 194,
} as const;

export function cfxX(j: number): number {
  if (!(Number.isInteger(j) && j >= 0 && j < N)) throw new Error(`answer ${j} out of range`);
  return CFX.X0 + j * CFX.SLOT + (CFX.SLOT - CFX.BAR) / 2;
}
/** 第 r 行（0 底座、1 KL 最小解、2 SFT）柱子的底线 */
export function cfxBase(r: number): number {
  if (!(Number.isInteger(r) && r >= 0 && r < 3)) throw new Error(`row ${r} out of range`);
  return CFX.ROW0 + r * CFX.ROW + CFX.BASE;
}
export function cfxH(p: number): number {
  return Number((p * CFX.PH).toFixed(2));
}
