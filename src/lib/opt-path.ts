/** sgd-momentum-adam 的图的设定：f(x, y) = ½(h_x x² + h_y y²)，陡的 y 方向曲率 h_y = 10，平的 x 方向 h_x = 10/κ；从 (−1, 0.5) 出发走 50 步，不加噪声 */
export const OP_H = 10;
export const OP_X0 = -1;
export const OP_Y0 = 0.5;
export const OP_STEPS = 50;
/** 动量的系数（torch 2.12.0、2.15.0 的写法 b = βb + g）和 Adam 的 β₁、β₂、ε（torch 2.12.0、2.15.0 的默认） */
export const OP_BETA = 0.9;
export const OP_BETA1 = 0.9;
export const OP_BETA2 = 0.999;
export const OP_EPS = 1e-8;
/** 三个滑块的取值：κ、学习率 η，以及方法和偏差修正两个开关的档 */
export const OP_KAPPAS: readonly number[] = [1, 2, 5, 10, 20, 50, 100];
export const OP_ETAS: readonly number[] = [0.01, 0.02, 0.05, 0.1, 0.15, 0.19];
export const OP_METHODS: readonly string[] = ['SGD', '动量', 'Adam'];
/** 每种方法的联动 key：SGD 是 β = 0 的动量，和动量共用一个 key */
export const OP_KEYS: readonly string[] = ['momentum', 'momentum', 'adam'];
export const OP_BC_NAMES: readonly string[] = ['开', '关'];
export const OP_INIT = { method: 0, kappa: 6, eta: 5, bc: 0 } as const;

function checkMethod(method: number) {
  if (!(method === 0 || method === 1 || method === 2)) throw new Error(`the method is 0, 1 or 2, got ${method}`);
}
function checkSwitch(bc: number) {
  if (!(bc === 0 || bc === 1)) throw new Error(`the bias-correction switch is 0 or 1, got ${bc}`);
}
function checkKappa(kappa: number) {
  if (!(kappa >= 1 && Number.isFinite(kappa))) throw new Error(`kappa must be a finite number of at least 1, got ${kappa}`);
}
function checkLr(lr: number) {
  if (!(lr > 0 && Number.isFinite(lr))) throw new Error(`the learning rate must be a positive finite number, got ${lr}`);
}

/** loss f(x, y) = ½(h_x x² + h_y y²)，h_x = OP_H/κ，h_y = OP_H */
export function opLoss(p: readonly number[], kappa: number): number {
  checkKappa(kappa);
  return 0.5 * ((OP_H / kappa) * p[0] * p[0] + OP_H * p[1] * p[1]);
}

/** 梯度 (h_x x, h_y y) */
export function opGrad(p: readonly number[], kappa: number): number[] {
  checkKappa(kappa);
  return [(OP_H / kappa) * p[0], OP_H * p[1]];
}

/** 动量一步（torch 2.12.0、2.15.0 的写法）：第一步 b = g，以后 b = βb + g，θ ← θ − η b；β = 0 就是 SGD */
export function opMomentumStep(theta: readonly number[], g: readonly number[], buf: readonly number[] | null, lr: number, beta: number) {
  checkLr(lr);
  if (!(beta >= 0 && beta < 1)) throw new Error(`beta must be in [0, 1), got ${beta}`);
  const b = buf === null ? [...g] : buf.map((x, i) => beta * x + g[i]);
  return { theta: theta.map((x, i) => x - lr * b[i]), buf: b };
}

/** Adam 一步（第 t 步，t 从 1 数）：m、v 是指数移动平均，偏差修正除以 1 − β^t（bc = 0 时修正，1 时不修正），ε 加在开方之后 */
export function opAdamStep(
  theta: readonly number[],
  g: readonly number[],
  m: readonly number[],
  v: readonly number[],
  t: number,
  lr: number,
  beta1: number,
  beta2: number,
  eps: number,
  bc: number,
) {
  checkLr(lr);
  checkSwitch(bc);
  if (!(Number.isInteger(t) && t >= 1)) throw new Error(`the step t must be a positive integer, got ${t}`);
  if (!(beta1 >= 0 && beta1 < 1 && beta2 >= 0 && beta2 < 1)) throw new Error(`beta1 and beta2 must be in [0, 1), got ${beta1} and ${beta2}`);
  if (!(eps >= 0 && Number.isFinite(eps))) throw new Error(`eps must be a non-negative finite number, got ${eps}`);
  const m2 = m.map((x, i) => beta1 * x + (1 - beta1) * g[i]);
  const v2 = v.map((x, i) => beta2 * x + (1 - beta2) * g[i] * g[i]);
  const c1 = bc === 0 ? 1 - beta1 ** t : 1;
  const c2 = bc === 0 ? 1 - beta2 ** t : 1;
  const th = theta.map((x, i) => x - (lr * (m2[i] / c1)) / (Math.sqrt(v2[i] / c2) + eps));
  return { theta: th, m: m2, v: v2 };
}

/** 从起点走 OP_STEPS 步的轨迹（含起点，共 51 个点）；method 0 是 SGD、1 是动量（β = OP_BETA）、2 是 Adam */
export function opPath(method: number, kappa: number, lr: number, bc: number): number[][] {
  checkMethod(method);
  checkKappa(kappa);
  checkLr(lr);
  checkSwitch(bc);
  let theta = [OP_X0, OP_Y0];
  let buf: number[] | null = null;
  let m = [0, 0];
  let v = [0, 0];
  const out = [theta];
  for (let t = 1; t <= OP_STEPS; t++) {
    const g = opGrad(theta, kappa);
    if (method === 2) {
      const r = opAdamStep(theta, g, m, v, t, lr, OP_BETA1, OP_BETA2, OP_EPS, bc);
      [theta, m, v] = [r.theta, r.m, r.v];
    } else {
      const r = opMomentumStep(theta, g, buf, lr, method === 1 ? OP_BETA : 0);
      [theta, buf] = [r.theta, r.buf];
    }
    out.push(theta);
  }
  return out;
}

/** 每一步的 loss 除以起点的 loss（51 个数，第一个是 1） */
export function opLossRatios(method: number, kappa: number, lr: number, bc: number): number[] {
  const path = opPath(method, kappa, lr, bc);
  const f0 = opLoss(path[0], kappa);
  return path.map((p) => opLoss(p, kappa) / f0);
}

const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
/** 两位有效数字的科学记数法：0.0143 写成「1.4 × 10⁻²」，0 写成「0」，1 到 10 之间不写 10 的幂 */
export function opSci(x: number): string {
  if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a non-negative finite number, got ${x}`);
  if (x === 0) return '0';
  const [mant, exp] = x.toExponential(1).split('e');
  const e = Number(exp);
  return e === 0 ? mant : `${mant}\u00a0×\u00a010${String(e).split('').map((c) => SUP[c]).join('')}`;
}

/** 图下面的读数：50 步后的 loss 比、第一次低于 1% 的步数（没有时是 null）、同样 κ、η 下 SGD 的 loss 比，第 1 步在 x、y 上的长度（三位小数）和 Adam 时它是 η 的几倍（两位小数） */
export function opReadouts(method: number, kappa: number, lr: number, bc: number) {
  const r = opLossRatios(method, kappa, lr, bc);
  const sgd = opLossRatios(0, kappa, lr, bc);
  const k = r.findIndex((x) => x < 0.01);
  const p = opPath(method, kappa, lr, bc);
  const dx = Math.abs(p[1][0] - p[0][0]);
  return {
    name: OP_METHODS[method],
    key: OP_KEYS[method],
    ratio: opSci(r[OP_STEPS]),
    first: k < 0 ? null : k,
    sgd: opSci(sgd[OP_STEPS]),
    dx: dx.toFixed(3),
    dy: Math.abs(p[1][1] - p[0][1]).toFixed(3),
    times: method === 2 ? (dx / lr).toFixed(2) : null,
  };
}

/** 图的几何：左边是轨迹（x 从 −1.2 到 1.2、y 从 −0.6 到 0.6，一个单位 90 个画板单位），右边是 loss 比的对数（10¹ 到 10⁻⁸，每个数量级 12）随步数（每步 2.16） */
export const OPX = {
  W: 400,
  H: 176,
  PX: 30,
  PY: 22,
  S: 90,
  XR: 1.2,
  YR: 0.6,
  LX: 278,
  LW: 108,
  DEC: 12,
  TOP: 1,
  BOT: -8,
  TICK_Y: 145,
  LEGEND_Y: 168,
} as const;

/** 轨迹上 x 的画板横坐标（超出 ±1.2 报错） */
export function opxX(x: number): number {
  if (!(Math.abs(x) <= OPX.XR)) throw new Error(`x ${x} outside [-1.2, 1.2]`);
  return Number((OPX.PX + (x + OPX.XR) * OPX.S).toFixed(2));
}
/** 轨迹上 y 的画板纵坐标（超出 ±0.6 报错） */
export function opxY(y: number): number {
  if (!(Math.abs(y) <= OPX.YR)) throw new Error(`y ${y} outside [-0.6, 0.6]`);
  return Number((OPX.PY + (OPX.YR - y) * OPX.S).toFixed(2));
}
/** 第 t 步在 loss 图上的横坐标 */
export function opxStep(t: number): number {
  if (!(Number.isInteger(t) && t >= 0 && t <= OP_STEPS)) throw new Error(`step ${t} out of range`);
  return Number((OPX.LX + (t * OPX.LW) / OP_STEPS).toFixed(2));
}
/** loss 比 r 在 loss 图上的纵坐标：log₁₀ r 从 1 到 −8，低于 10⁻⁸（包括 0）画在底边；高于 10 报错 */
export function opxLoss(r: number): number {
  if (!(r >= 0 && r <= 10)) throw new Error(`a loss ratio in [0, 10], got ${r}`);
  const l = r > 0 ? Math.max(Math.log10(r), OPX.BOT) : OPX.BOT;
  return Number((OPX.PY + (OPX.TOP - l) * OPX.DEC).toFixed(2));
}
