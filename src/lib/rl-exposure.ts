/**
 * mid-training-for-rl 页 Explorable 的数据：K = 8 种解法的 softmax 策略，只有第 0 种是对的（reward 1，其余 0）。
 * mid-training 的接触度 x 是正确解法的初始 logit，其余 7 个 logit 是 0，初始成功率 J₀ = e^x / (e^x + K − 1)。
 * 每一步按精确的期望策略梯度（不采样）做梯度上升 z ← z + η∇J，∇J = Σ_a π(a) R(a) ∇log π(a)，
 * softmax 的 score ∇log π(a) 是 one-hot 减 π，合起来是 π ⊙ (R − J)。全部按公式算，没有随机数，是示意。
 * 和 solutions/pretraining/mid_training_for_rl.py 一一对应（initial_logits、expected_pg_step、success_curve、steps_to_threshold、figure_readouts）。
 */

/** 解法的个数和唯一对的那一种 */
export const EP_K = 8;
export const EP_CORRECT = 0;
/** 接触度的滑块：正确解法的初始 logit，−8 到 1 的整数，初值 −2 */
export const EP_X_MIN = -8;
export const EP_X_MAX = 1;
export const EP_X_INIT = -2;
/** 学习率 η 的滑块：5 档，初值 1 */
export const EP_LRS: readonly number[] = [0.25, 0.5, 1, 2, 4];
export const EP_LR_INIT = 2;
/** 步数的滑块（横轴画到第几步）：6 档，初值 100；都是偶数，横轴中间的刻度是整数 */
export const EP_STEPS: readonly number[] = [20, 50, 100, 200, 400, 800];
export const EP_STEPS_INIT = 2;
/** 灰色的参照曲线：接触度 −6、−4、−2、0 */
export const EP_REFS: readonly number[] = [-6, -4, -2, 0];
/** 读数里「到 50%」的阈值 */
export const EP_HALF = 0.5;
/** 找阈值时最多迭代的步数：接触度 −8、η = 0.25 时要 73108 步，远小于它 */
export const EP_MAX_STEPS = 1_000_000;

export function epSoftmax(z: readonly number[]): number[] {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** reward：正确解法是 1，其余 0 */
export function epRewards(k = EP_K, correct = EP_CORRECT): number[] {
  return Array.from({ length: k }, (_, i) => (i === correct ? 1 : 0));
}

/** 底座：mid-training 只抬高正确解法的 logit（接触度 x），其余是 0 */
export function epInitialLogits(x: number, k = EP_K, correct = EP_CORRECT): number[] {
  if (!Number.isFinite(x)) throw new Error(`exposure ${x} must be finite`);
  const z = new Array<number>(k).fill(0);
  z[correct] = x;
  return z;
}

/** 成功率 J = Σ_a π(a) R(a) */
export function epSuccess(z: readonly number[], r: readonly number[]): number {
  const pi = epSoftmax(z);
  return pi.reduce((acc, p, a) => acc + p * r[a], 0);
}

/** 一步精确的期望策略梯度：∇J 的第 b 个分量是 Σ_a π(a) R(a) (1[a = b] − π(b))，再 z + η∇J */
export function epStep(z: readonly number[], r: readonly number[], lr: number): number[] {
  if (!(lr > 0 && Number.isFinite(lr))) throw new Error(`lr = ${lr} must be positive`);
  const pi = epSoftmax(z);
  const w = pi.map((p, a) => p * r[a]);
  const grad = pi.map((pb, b) => w.reduce((acc, wa, a) => acc + wa * ((a === b ? 1 : 0) - pb), 0));
  return z.map((v, b) => v + lr * grad[b]);
}

/** 从底座出发迭代 steps 步，第 t 个数是第 t 步的成功率（第 0 个是初始成功率） */
export function epCurve(x: number, lr: number, steps: number): number[] {
  if (!(Number.isInteger(steps) && steps >= 0)) throw new Error(`steps = ${steps} must be a non-negative integer`);
  const r = epRewards();
  let z = epInitialLogits(x);
  const out = [epSuccess(z, r)];
  for (let t = 0; t < steps; t++) {
    z = epStep(z, r, lr);
    out.push(epSuccess(z, r));
  }
  return out;
}

/** 成功率第一次不低于 threshold 的步数；maxSteps 步以内到不了时是 null */
export function epStepsTo(x: number, lr: number, threshold = EP_HALF, maxSteps = EP_MAX_STEPS): number | null {
  const r = epRewards();
  let z = epInitialLogits(x);
  for (let t = 0; t <= maxSteps; t++) {
    if (epSuccess(z, r) >= threshold) return t;
    z = epStep(z, r, lr);
  }
  return null;
}

/** 百分数：不到 1% 时两位有效数字，1% 到 99% 一位小数，不低于 99% 两位小数（这些数都不是有限小数，不会正好落在进位的中点上） */
export function epFmtPct(p: number): string {
  if (!(p >= 0 && p <= 1)) throw new Error(`probability ${p} out of range`);
  const v = 100 * p;
  if (v < 1) return `${v.toPrecision(2)}%`;
  if (v < 99) return `${v.toFixed(1)}%`;
  return `${v.toFixed(2)}%`;
}

/** 接触度的写法：负号用 U+2212 */
export const epFmtX = (x: number): string => (x < 0 ? `−${-x}` : String(x));

export interface EpReadouts {
  /** 初始成功率 */
  init: string;
  /** 成功率到 50% 的步数 */
  half: string;
  /** 横轴最后一步的成功率 */
  end: string;
}

/** 读数：两个成功率见 epFmtPct，步数是整数（滑块的范围内都到得了 50%） */
export function epReadouts(x: number, lr: number, steps: number): EpReadouts {
  const curve = epCurve(x, lr, steps);
  const half = epStepsTo(x, lr);
  if (half === null) throw new Error(`exposure ${x} with lr = ${lr} does not reach 50%`);
  return { init: epFmtPct(curve[0]), half: String(half), end: epFmtPct(curve[steps]) };
}

/**
 * 几何：横轴是步数 0 到 steps，纵轴是成功率 0 到 1，都是线性的。图例一行在 y = 12，画图区从 y = 26 到 176。
 */
export const EPG = { W: 346, H: 210, X0: 34, X1: 330, TOP: 26, PH: 150 } as const;

const r2 = (v: number) => Number(v.toFixed(2));

export function epgX(t: number, steps: number): number {
  if (!(t >= 0 && t <= steps)) throw new Error(`step ${t} is outside 0..${steps}`);
  return r2(EPG.X0 + (t / steps) * (EPG.X1 - EPG.X0));
}

export function epgY(p: number): number {
  if (!(p >= 0 && p <= 1)) throw new Error(`probability ${p} is outside the plot`);
  return r2(EPG.TOP + EPG.PH - p * EPG.PH);
}

/** 一条成功率曲线：每一步一个点 */
export function epgPath(curve: readonly number[]): string {
  const steps = curve.length - 1;
  return curve.map((p, t) => `${t === 0 ? 'M' : 'L'}${epgX(t, steps)},${epgY(p)}`).join(' ');
}
