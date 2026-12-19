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

/* ---------- inference-aware-scaling：把推理的算力算进总成本（InferenceCostExplorer 用） ---------- */
/*
 * 固定目标 loss ℓ，N 越小要训练的 token 越多。训练每个 token 算 6N FLOPs，推理每个 token 算 2N（输入和输出的 token 都算），
 * 总算力 = 6N·D_tr + 2N·D_inf，D_inf 是部署期间推理的 token 总数。和 solutions/pretraining/inference_aware_scaling.py 一一对应。
 */

/** 玩具取 α = β = 0.3：只算训练时最省的点每参数 10 个 token */
export const IA_EXP = 0.3;
/** 目标 loss ℓ 的滑块：2.5、2.6、…、3.0，初值 2.7 */
export const IA_LOSSES = [2.5, 2.6, 2.7, 2.8, 2.9, 3.0] as const;
export const IA_LOSS_INIT = 2;
/** D_inf 的滑块：0、10¹⁰、10¹¹、10¹²、10¹³，初值 10¹² */
export const IA_DINF = [0, 1e10, 1e11, 1e12, 1e13] as const;
export const IA_DINF_LABEL = ['0', '10¹⁰', '10¹¹', '10¹²', '10¹³'] as const;
export const IA_DINF_INIT = 3;
/** 二分的次数：区间每次减半，100 次以后比浮点数的精度还窄 */
export const IA_BISECT = 100;

/** 要到 loss ℓ，N 的下限：A/N^α = ℓ − E，再多的数据也只能让 B/D^β 趋于 0 */
export function iaMinN(p: SlParams, l: number): number {
  if (!(l > p.E)) throw new Error(`l = ${l} must be above E = ${p.E}`);
  return (p.A / (l - p.E)) ** (1 / p.alpha);
}

/** N 给定、loss 要到 ℓ 时要训练的 token 数：解 ℓ = E + A/N^α + B/D^β；N 不超过下限时到不了，抛错 */
export function iaTokensForLoss(p: SlParams, l: number, N: number): number {
  const rest = l - p.E - p.A / N ** p.alpha;
  if (!(rest > 0)) throw new Error(`N = ${N} cannot reach loss ${l}`);
  return (p.B / rest) ** (1 / p.beta);
}

/** 总算力：训练每个 token 6N，推理每个 token 2N */
export function iaTotalFlops(N: number, Dtr: number, Dinf: number): number {
  return 6 * N * Dtr + 2 * N * Dinf;
}

/** 只算训练时 loss 为 ℓ 最省的 N、D：最优点上 αA/N^α = βB/D^β，两项之和是 ℓ − E */
export function iaChinchilla(p: SlParams, l: number): { N: number; D: number } {
  if (!(l > p.E)) throw new Error(`l = ${l} must be above E = ${p.E}`);
  const s = p.alpha + p.beta;
  const u = (p.beta * (l - p.E)) / s;
  const v = (p.alpha * (l - p.E)) / s;
  return { N: (p.A / u) ** (1 / p.alpha), D: (p.B / v) ** (1 / p.beta) };
}

/**
 * 算上推理以后总算力最省的 N、D。记 u = A/N^α、r = ℓ − E − u，总算力对 ln N 的导数是 6N·D·(1 − αu/(βr)) + 2N·D_inf：
 * 在下限处是负无穷，在 Chinchilla 的 N 处是 2N·D_inf > 0，中间单调，在两者之间对 ln N 二分。D_inf = 0 时就是 Chinchilla 的点。
 */
export function iaOptimal(p: SlParams, l: number, Dinf: number): { N: number; D: number } {
  const chin = iaChinchilla(p, l);
  if (Dinf === 0) return chin;
  if (!(Dinf > 0)) throw new Error(`Dinf = ${Dinf} must be non-negative`);
  let lo = Math.log(iaMinN(p, l));
  let hi = Math.log(chin.N);
  for (let k = 0; k < IA_BISECT; k++) {
    const mid = (lo + hi) / 2;
    const N = Math.exp(mid);
    const u = p.A / N ** p.alpha;
    const r = l - p.E - u;
    const D = (p.B / r) ** (1 / p.beta);
    const slope = 6 * N * D * (1 - (p.alpha * u) / (p.beta * r)) + 2 * N * Dinf;
    if (slope > 0) hi = mid;
    else lo = mid;
  }
  const N = Math.exp((lo + hi) / 2);
  return { N, D: iaTokensForLoss(p, l, N) };
}

export interface IaPoint {
  N: number;
  D: number;
  /** 每参数的 token 数 D/N */
  tpp: number;
  /** 训练加推理的总算力 */
  total: number;
}

export interface IaStats {
  /** 只算训练最省的配比（Chinchilla），总算力也把推理算上 */
  chin: IaPoint;
  /** 算上推理以后最省的点 */
  opt: IaPoint;
  /** 总算力省下的比例 1 − opt.total/chin.total */
  saving: number;
}

export function iaStats(l: number, Dinf: number): IaStats {
  const p = slParams(IA_EXP, IA_EXP);
  const point = ({ N, D }: { N: number; D: number }): IaPoint => ({ N, D, tpp: D / N, total: iaTotalFlops(N, D, Dinf) });
  const chin = point(iaChinchilla(p, l));
  const opt = point(iaOptimal(p, l, Dinf));
  return { chin, opt, saving: 1 - opt.total / chin.total };
}

const IA_SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
/** 10 的 k 次方写成 10ᵏ */
export const iaPow10 = (k: number) => `10${[...String(k)].map((d) => IA_SUP[d]).join('')}`;

/** 三位有效数字的科学记数法，如 3.28×10⁹ */
export function iaSci(x: number): string {
  if (!(x > 0)) throw new Error(`x = ${x} must be positive`);
  let e = Math.floor(Math.log10(x));
  let m = (x / 10 ** e).toFixed(2);
  if (m === '10.00') {
    e += 1;
    m = '1.00';
  }
  return `${m}×${iaPow10(e)}`;
}

/** 省下的比例写成百分数，一位小数 */
export const iaPct = (s: number) => `${(100 * s).toFixed(1)}%`;

/**
 * 几何：横轴 log₁₀ N 从 7.5 到 11.5，纵轴 log₁₀ FLOPs 从 19 到 24.5；两行图例在 y = 13 和 y = 29。
 * 曲线每 0.05 个数量级取一个点，陡的地方再补点，只画落在图里的部分，出图的地方二分出和边框的交点。
 */
export const ICX = { W: 340, X0: 44, X1: 324, TOP: 40, PH: 150, H: 222 } as const;
export const ICX_RANGE = { N: [7.5, 11.5], F: [19, 24.5] } as const;

/** log₁₀ N 和 log₁₀ FLOPs 对应的像素 */
export const icxX = (logN: number) => lin(logN, ICX_RANGE.N, ICX.X0, ICX.X1, 'log N');
export const icxY = (logF: number) => lin(logF, ICX_RANGE.F, ICX.TOP + ICX.PH, ICX.TOP, 'log FLOPs');

/** 三条曲线的 log₁₀ FLOPs：训练 6N·D(N)，推理 2N·D_inf，合计；N 不超过下限时训练要无穷多的 token */
export function icxCurveFn(which: 'train' | 'infer' | 'total', l: number, Dinf: number): (logN: number) => number {
  const p = slParams(IA_EXP, IA_EXP);
  return (x) => {
    const N = 10 ** x;
    const train = l - p.E - p.A / N ** p.alpha > 0 ? 6 * N * iaTokensForLoss(p, l, N) : Infinity;
    const infer = 2 * N * Dinf;
    return Math.log10(which === 'train' ? train : which === 'infer' ? infer : train + infer);
  };
}

/** 只画 f 落在 [lo, hi] 里的部分：进出图的地方在相邻两个取样点之间二分 40 次找交点，陡的地方补点；整条都在图外时返回空串，出了图又回来时抛错 */
export function icxPath(f: (x: number) => number): string {
  const [x0, x1] = ICX_RANGE.N;
  const [lo, hi] = ICX_RANGE.F;
  const inside = (y: number) => y >= lo && y <= hi;
  /** a 在图里、b 在图外：交点的横坐标取二分以后图里的那一端，纵坐标取 b 那一侧的边框 */
  const cross = (a: number, b: number) => {
    let [p, q] = [a, b];
    for (let k = 0; k < 40; k++) {
      const m = (p + q) / 2;
      if (inside(f(m))) p = m;
      else q = m;
    }
    return { x: p, y: f(q) > hi ? hi : lo };
  };
  const n = Math.round((x1 - x0) / 0.05);
  const pts: { x: number; y: number }[] = [];
  let state: 'before' | 'in' | 'after' = 'before';
  let prev: number = x0;
  for (let i = 0; i <= n; i++) {
    const x = x0 + ((x1 - x0) * i) / n;
    const y = f(x);
    if (inside(y)) {
      if (state === 'after') throw new Error('the curve comes back into the plot');
      if (state === 'before' && i > 0) pts.push(cross(x, prev));
      state = 'in';
      pts.push({ x, y });
    } else if (state === 'in') {
      pts.push(cross(prev, x));
      state = 'after';
    }
    prev = x;
  }
  // 陡的地方（靠近 N 的下限）在相邻两点之间对半补点，直到每段的高差不超过 0.15 个数量级或宽不到 0.002 个数量级，曲线不出折角
  const fine: { x: number; y: number }[] = [];
  const fill = (a: { x: number; y: number }, b: { x: number; y: number }) => {
    if (Math.abs(b.y - a.y) <= 0.15 || b.x - a.x < 0.002) return;
    const x = (a.x + b.x) / 2;
    const mid = { x, y: f(x) };
    if (!inside(mid.y)) throw new Error('the curve leaves the plot between two points inside it');
    fill(a, mid);
    fine.push(mid);
    fill(mid, b);
  };
  pts.forEach((q, i) => {
    if (i > 0) fill(pts[i - 1], q);
    fine.push(q);
  });
  return fine.map((q, i) => `${i === 0 ? 'M' : 'L'}${icxX(q.x)},${icxY(q.y)}`).join(' ');
}
