/**
 * muon 的图的设定（示意）：一个矩阵的 16 个奇异值从 10⁻³ 到 1 按对数均匀取，先除以 Frobenius 范数 ‖G‖_F，再走 k 步 Newton–Schulz 迭代。
 * 每一步把每个奇异值 σ 换成 p(σ) = aσ + bσ³ + cσ⁵，奇异向量不变，所以只看奇异值就够了；精确的正交化 UVᵀ 把它们都换成 1。
 * 三次的系数 (1.5, −0.5, 0) 是经典的 Newton–Schulz 迭代；五次的 (3.4445, −4.7750, 2.0315) 是 Keller Jordan 2024 年的博客和
 * torch 2.12.0、2.15.0 的 torch.optim.Muon 的默认值。
 */
export const NS_METHODS: readonly string[] = ['三次', '五次'];
export const NS_COEFFS: readonly (readonly [number, number, number])[] = [
  [1.5, -0.5, 0],
  [3.4445, -4.775, 2.0315],
];
export const NS_FORMULAS: readonly string[] = ['1.5σ − 0.5σ³', '3.4445σ − 4.7750σ³ + 2.0315σ⁵'];
/** 步数滑块的最大值 */
export const NS_KMAX = 10;
export const NS_INIT = { method: 1, k: 5 } as const;
/** 16 个奇异值 10^(−3 + 3i/15)，i = 0, 1, …, 15 */
export const NS_SIGMAS: readonly number[] = Array.from({ length: 16 }, (_, i) => 10 ** (-3 + (3 * i) / 15));
/** 这个矩阵的 Frobenius 范数：奇异值的平方和开方，约 1.29 */
export const NS_FRO = Math.hypot(...NS_SIGMAS);
/** 除以 Frobenius 范数以后的奇异值：7.8 × 10⁻⁴ 到 0.78 */
export const NS_NORMED: readonly number[] = NS_SIGMAS.map((s) => s / NS_FRO);

function checkMethod(method: number) {
  if (!(method === 0 || method === 1)) throw new Error(`the method switch is 0 or 1, got ${method}`);
}
function checkK(k: number) {
  if (!(Number.isInteger(k) && k >= 0 && k <= NS_KMAX)) throw new Error(`the number of steps must be an integer in [0, 10], got ${k}`);
}
function checkSigma(x: number) {
  if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a singular value must be a non-negative finite number, got ${x}`);
}

/** 一步的多项式 p(σ) = aσ + bσ³ + cσ⁵，写成 σ(a + σ²(b + cσ²))，Python 的孪生用同一个式子，结果逐位一样 */
export function nsPoly(x: number, method: number): number {
  checkSigma(x);
  checkMethod(method);
  const [a, b, c] = NS_COEFFS[method];
  const y = x * x;
  return x * (a + y * (b + c * y));
}

/** 走 k 步：p 复合 k 次 */
export function nsIter(x: number, method: number, k: number): number {
  checkK(k);
  let v = x;
  for (let i = 0; i < k; i++) v = nsPoly(v, method);
  return v;
}

const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
/** 读数的写法：0.1 以上两位小数，0.01 到 0.1 三位小数，0.01 以下两位有效数字的科学记数法（「7.8 × 10⁻⁴」，中间是不换行的空格） */
export function nsFmt(x: number): string {
  if (!(x > 0 && Number.isFinite(x))) throw new Error(`a positive finite number, got ${x}`);
  if (x >= 0.1) return x.toFixed(2);
  if (x >= 0.01) return x.toFixed(3);
  const [mant, exp] = x.toExponential(1).split('e');
  return `${mant}\u00a0×\u00a010${exp.split('').map((c) => SUP[c]).join('')}`;
}

/** 离 1 最远的距离 max |x − 1|：正交化以后的矩阵和精确的 UVᵀ 在谱范数下差这么多 */
export function nsErr(values: readonly number[]): number {
  if (values.length === 0) throw new Error('at least one value');
  return Math.max(...values.map((x) => Math.abs(x - 1)));
}

/** NewtonSchulzExplorer 的读数：归一化（‖G‖_F 和归一化以后最小、最大的奇异值）、一步的多项式（p′(0) = a 照原样写，p(1) = a + b + c 三位小数）、k 步以后 16 个奇异值的最小值、最大值和离 1 最远的距离 */
export function nsReadouts(method: number, k: number) {
  checkMethod(method);
  const v = NS_NORMED.map((x) => nsIter(x, method, k));
  const [a, b, c] = NS_COEFFS[method];
  return {
    method: NS_METHODS[method],
    fro: NS_FRO.toFixed(2),
    smin: nsFmt(NS_NORMED[0]),
    smax: nsFmt(NS_NORMED[15]),
    coef: NS_FORMULAS[method],
    slope: String(a),
    p1: (a + b + c).toFixed(3),
    min: nsFmt(Math.min(...v)),
    max: nsFmt(Math.max(...v)),
    err: nsFmt(nsErr(v)),
  };
}

/** 图的几何：左边是 σ（0 到 1.25）对 p(σ)，右边是归一化以后的 σ（对数，10⁻⁴ 到 1）对 k 步以后的值；两边纵轴都是 0 到 1.3 */
export const NSX = {
  W: 400,
  H: 194,
  LX: 30,
  LW: 136,
  SMAX: 1.25,
  RX: 222,
  RW: 164,
  LOGMIN: -4,
  PY: 22,
  PH: 128,
  YMAX: 1.3,
  RUG: 6,
  TICK_Y: 161,
  NAME_Y: 173,
  LEGEND_Y: 189,
} as const;

/** 左边：σ 的横坐标 */
export function nsxL(x: number): number {
  if (!(x >= 0 && x <= NSX.SMAX)) throw new Error(`a singular value in [0, 1.25], got ${x}`);
  return Number((NSX.LX + (x * NSX.LW) / NSX.SMAX).toFixed(2));
}
/** 右边：以 10 为底的指数 e（−4 到 0）的横坐标 */
export function nsxE(e: number): number {
  if (!(e >= NSX.LOGMIN && e <= 0)) throw new Error(`an exponent in [-4, 0], got ${e}`);
  return Number((NSX.RX + ((e - NSX.LOGMIN) * NSX.RW) / -NSX.LOGMIN).toFixed(2));
}
/** 右边：σ 的横坐标（对数），σ 在 10⁻⁴ 到 1 之间 */
export function nsxR(x: number): number {
  if (!(x >= 1e-4 && x <= 1)) throw new Error(`a singular value in [1e-4, 1], got ${x}`);
  return nsxE(Math.log10(x));
}
/** 两边共用的纵坐标 */
export function nsxY(y: number): number {
  if (!(y >= 0 && y <= NSX.YMAX)) throw new Error(`a value in [0, 1.3], got ${y}`);
  return Number((NSX.PY + ((NSX.YMAX - y) * NSX.PH) / NSX.YMAX).toFixed(2));
}
/** 左边的曲线：σ = 0, 0.01, …, 1.25 时的 p(σ) */
export function nsCurveL(method: number): [number, number][] {
  return Array.from({ length: 126 }, (_, i) => [i / 100, nsPoly(i / 100, method)]);
}
/** 右边的曲线：指数 e = −4 + i/50（i = 0, 1, …, 200）处 σ = 10^e 走 k 步以后的值，返回 [e, 值] */
export function nsCurveR(method: number, k: number): [number, number][] {
  return Array.from({ length: 201 }, (_, i) => {
    const e = NSX.LOGMIN + i / 50;
    return [e, nsIter(10 ** e, method, k)];
  });
}
