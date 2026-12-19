/**
 * scaling-laws 页 Explorable 的数据：玩具的参数化 loss 𝓛(N, D) = E + A/N^α + B/D^β，四个算力预算的 IsoFLOP 曲线和最低点，
 * 最低点的 log N 对 log C 拟合的斜率，闭式解的指数 a = β/(α + β)。N 是总参数量，D 是训练 token 数，算力 C = 6ND。
 * E = 2；A、B 取成 N = 10⁹、D = 10¹⁰ 时两项各是 0.5，即 A = 0.5·(10⁹)^α、B = 0.5·(10¹⁰)^β。α、β 是示意值，不是哪篇论文的拟合值。
 * 和 solutions/pretraining/scaling_laws.py 一一对应：同样的玩具、同样的取点和拟合；Python 用 NumPy 的浮点数算，这里也用浮点数。
 */

export const SL_E = 2;
/** N = N₀、D = D₀ 时 A/N^α 和 B/D^β 各是 0.5 */
export const SL_HALF = 0.5;
export const SL_N0 = 1e9;
export const SL_D0 = 1e10;

/** α、β 的滑块：0.15、0.20、…、0.50，初值都是 0.30 */
export const SL_EXPS: number[] = Array.from({ length: 8 }, (_, i) => Number((0.15 + 0.05 * i).toFixed(2)));
export const SL_EXP_INIT = 3;

/** 四个算力预算（FLOPs）：6×10¹⁸ 到 6×10²¹，即 N·D = 10¹⁸ 到 10²¹ */
export const SL_BUDGETS = [6e18, 6e19, 6e20, 6e21] as const;
export const SL_BUDGET_LABEL = ['6×10¹⁸', '6×10¹⁹', '6×10²⁰', '6×10²¹'] as const;

/** IsoFLOP 的取点：log₁₀ N 从 6 到 12，每 1/4 个数量级一个点；取 loss 最低的点和两边各 3 个点 */
export const SL_GRID = { K0: 24, K1: 48, STEP: 0.25, HALF: 3 } as const;

export interface SlParams {
  E: number;
  A: number;
  B: number;
  alpha: number;
  beta: number;
}

function checkExp(x: number, name: string): void {
  if (!(x > 0)) throw new Error(`${name} = ${x} must be positive`);
}

export function slParams(alpha: number, beta: number): SlParams {
  checkExp(alpha, 'alpha');
  checkExp(beta, 'beta');
  return { E: SL_E, A: SL_HALF * SL_N0 ** alpha, B: SL_HALF * SL_D0 ** beta, alpha, beta };
}

/** 𝓛(N, D) = E + A/N^α + B/D^β */
export function slLoss(p: SlParams, N: number, D: number): number {
  if (!(N > 0 && D > 0)) throw new Error(`N = ${N}, D = ${D} must be positive`);
  return p.E + p.A / N ** p.alpha + p.B / D ** p.beta;
}

/** 闭式解：C = 6ND 下 𝓛 最小的 N、D。N = G (C/6)^a，D = G⁻¹ (C/6)^b，a = β/(α + β)，b = α/(α + β)，G = (αA/(βB))^(1/(α + β)) */
export function slOptimal(p: SlParams, C: number): { N: number; D: number; a: number; b: number; G: number } {
  if (!(C > 0)) throw new Error(`C = ${C} must be positive`);
  const s = p.alpha + p.beta;
  const a = p.beta / s;
  const b = p.alpha / s;
  const G = ((p.alpha * p.A) / (p.beta * p.B)) ** (1 / s);
  return { N: G * (C / 6) ** a, D: (C / 6) ** b / G, a, b, G };
}

/** 一个预算的 IsoFLOP 取点：D = C/(6N)，在网格上找 loss 最低的点，取它和两边各 3 个点 */
export function slIsoflopPoints(p: SlParams, C: number): { logN: number[]; loss: number[] } {
  const all: { x: number; y: number }[] = [];
  for (let k = SL_GRID.K0; k <= SL_GRID.K1; k++) {
    const x = k * SL_GRID.STEP;
    const N = 10 ** x;
    all.push({ x, y: slLoss(p, N, C / (6 * N)) });
  }
  let best = 0;
  all.forEach((pt, i) => {
    if (pt.y < all[best].y) best = i;
  });
  if (best < SL_GRID.HALF || best > all.length - 1 - SL_GRID.HALF) throw new Error(`C = ${C}: the lowest point is at the edge of the grid`);
  const win = all.slice(best - SL_GRID.HALF, best + SL_GRID.HALF + 1);
  return { logN: win.map((q) => q.x), loss: win.map((q) => q.y) };
}

/** 最小二乘拟合 y = c₀ + c₁u + c₂u²（u 是 x 减去 x 的平均），返回抛物线顶点的 x；开口向下时抛错 */
export function slParabolaVertex(xs: number[], ys: number[]): number {
  if (xs.length !== ys.length || xs.length < 3) throw new Error('need at least 3 points');
  const m = xs.reduce((s, x) => s + x, 0) / xs.length;
  const u = xs.map((x) => x - m);
  const S = [0, 1, 2, 3, 4].map((k) => u.reduce((s, v) => s + v ** k, 0));
  const T = [0, 1, 2].map((k) => u.reduce((s, v, i) => s + v ** k * ys[i], 0));
  const det3 = (q: number[][]) =>
    q[0][0] * (q[1][1] * q[2][2] - q[1][2] * q[2][1]) - q[0][1] * (q[1][0] * q[2][2] - q[1][2] * q[2][0]) + q[0][2] * (q[1][0] * q[2][1] - q[1][1] * q[2][0]);
  const M = [
    [S[0], S[1], S[2]],
    [S[1], S[2], S[3]],
    [S[2], S[3], S[4]],
  ];
  const d = det3(M);
  const col = (j: number) => M.map((row, i) => row.map((v, k) => (k === j ? T[i] : v)));
  const c1 = det3(col(1)) / d;
  const c2 = det3(col(2)) / d;
  if (!(c2 > 0)) throw new Error('the parabola opens downward');
  return m - c1 / (2 * c2);
}

/** 最小二乘直线 y = k + s·x 的斜率 s */
export function slFitSlope(xs: number[], ys: number[]): number {
  if (xs.length !== ys.length || xs.length < 2) throw new Error('need at least 2 points');
  const mx = xs.reduce((s, x) => s + x, 0) / xs.length;
  const my = ys.reduce((s, y) => s + y, 0) / ys.length;
  const sxy = xs.reduce((s, x, i) => s + (x - mx) * (ys[i] - my), 0);
  const sxx = xs.reduce((s, x) => s + (x - mx) ** 2, 0);
  return sxy / sxx;
}

export interface SlVertex {
  /** 抛物线顶点的 log₁₀ N */
  logN: number;
  N: number;
  /** D = C/(6N) */
  D: number;
  /** 每参数的 token 数 D/N */
  tpp: number;
}

export interface SlStats {
  points: { logN: number[]; loss: number[] }[];
  vertices: SlVertex[];
  /** 四个最低点的 log₁₀ N 对 log₁₀ C 拟合的斜率 */
  slope: number;
  /** 闭式解的 a = β/(α + β) */
  a: number;
}

export function slStats(alpha: number, beta: number): SlStats {
  const p = slParams(alpha, beta);
  const points = SL_BUDGETS.map((C) => slIsoflopPoints(p, C));
  const vertices = points.map((pt, i) => {
    const logN = slParabolaVertex(pt.logN, pt.loss);
    const N = 10 ** logN;
    const D = SL_BUDGETS[i] / (6 * N);
    return { logN, N, D, tpp: D / N };
  });
  const slope = slFitSlope(
    SL_BUDGETS.map((C) => Math.log10(C)),
    vertices.map((v) => v.logN),
  );
  return { points, vertices, slope, a: slOptimal(p, SL_BUDGETS[0]).a };
}

export function slFmt(x: number, digits = 3): string {
  return x.toFixed(digits);
}

/** 三位有效数字；1000 以上取整 */
export function slSig(x: number): string {
  return x >= 1000 ? String(Math.round(x)) : x.toPrecision(3);
}

/**
 * 几何：上面是 IsoFLOP 图（横轴 log₁₀ N 从 6.5 到 11.5，纵轴 loss 从 2 到 4.5），下面是最低点的 log₁₀ N 对 log₁₀ C（横轴 18.5 到 22，纵轴 7 到 11）。
 * 第一行图例在 y = 13，第二行在 y = 187。
 */
export const SLX = { W: 340, X0: 44, X1: 324, TOP: 24, PH: 120, TOP2: 198, PH2: 80, H: 310 } as const;
export const SLX_RANGE = { N: [6.5, 11.5], L: [2, 4.5], C: [18.5, 22], NOPT: [7, 11] } as const;

const r2 = (v: number) => Number(v.toFixed(2));

function lin(v: number, [lo, hi]: readonly number[], p0: number, p1: number, what: string): number {
  if (v < lo - 1e-9 || v > hi + 1e-9) throw new Error(`${what} = ${v} is outside the plot`);
  return r2(p0 + ((v - lo) / (hi - lo)) * (p1 - p0));
}

/** 上图：log₁₀ N 和 loss 对应的像素 */
export const slxX = (logN: number) => lin(logN, SLX_RANGE.N, SLX.X0, SLX.X1, 'log N');
export const slxY = (loss: number) => lin(loss, SLX_RANGE.L, SLX.TOP + SLX.PH, SLX.TOP, 'loss');
/** 下图：log₁₀ C 和最低点的 log₁₀ N 对应的像素 */
export const slxCX = (logC: number) => lin(logC, SLX_RANGE.C, SLX.X0, SLX.X1, 'log C');
export const slxCY = (logN: number) => lin(logN, SLX_RANGE.NOPT, SLX.TOP2 + SLX.PH2, SLX.TOP2, 'log N_opt');

/** 一个预算的 IsoFLOP 曲线：在取点的范围里每 0.05 个数量级取一个点 */
export function slxCurve(p: SlParams, C: number, x0: number, x1: number): string {
  const n = Math.round((x1 - x0) / 0.05);
  const pts: string[] = [];
  for (let i = 0; i <= n; i++) {
    const x = x0 + ((x1 - x0) * i) / n;
    const N = 10 ** x;
    pts.push(`${i === 0 ? 'M' : 'L'}${slxX(x)},${slxY(slLoss(p, N, C / (6 * N)))}`);
  }
  return pts.join(' ');
}
