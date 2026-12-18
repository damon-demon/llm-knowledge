/**
 * baseline-advantage 页的玩具问题：一道题、4 个候选回答（一步生成完），softmax 策略 π = (0.4, 0.3, 0.2, 0.1)，
 * 后两个回答对（reward 1）、前两个错（reward 0）。一条回答的估计是 (R(y) − b)∇log π(y)，梯度对 4 个 logit 求。
 * 4 个回答可以全部枚举，G 条回答按每个回答被采到的次数枚举，所以期望和方差（协方差矩阵的迹）都按公式精确算出；
 * 和 solutions/rl-basics/baseline_advantage.py 是同一套算法。
 */

/** 4 个回答的概率 */
export const BL_PI = [0.4, 0.3, 0.2, 0.1];
/** 4 个回答的 reward：后两个对 */
export const BL_R = [0, 0, 1, 1];
/** 图里 4 个回答的名字 */
export const BL_NAMES = ['y₁', 'y₂', 'y₃', 'y₄'];
/** 滑块：常数 baseline b 的范围（步长 0.02）和组的大小 G 的范围 */
export const BL_B = { MIN: -0.2, MAX: 1, STEP: 0.02, INIT: 0 };
export const BL_G = { MIN: 2, MAX: 8, INIT: 4 };

/** softmax 策略的 score：∇log π(a) = e_a − π */
export function blScore(a: number, pi: number[] = BL_PI): number[] {
  return pi.map((p, k) => (k === a ? 1 : 0) - p);
}

const dot = (u: number[], v: number[]) => u.reduce((s, x, k) => s + x * v[k], 0);

/** 估计的期望和方差：每个可能的估计 est 和它的概率 w，方差是 Σ w‖est − 期望‖²（先算期望，再算方差） */
function moments(items: { w: number; est: number[] }[]): { mean: number[]; variance: number } {
  const K = items[0].est.length;
  const mean = Array.from({ length: K }, (_, k) => items.reduce((s, it) => s + it.w * it.est[k], 0));
  const variance = items.reduce((s, it) => {
    const d = it.est.map((x, k) => x - mean[k]);
    return s + it.w * dot(d, d);
  }, 0);
  return { mean, variance };
}

/** 精确的梯度 ∇J = Σ π(a) R(a) ∇log π(a) */
export function blGradient(pi: number[] = BL_PI, R: number[] = BL_R): number[] {
  return pi.map((_, k) => pi.reduce((s, p, a) => s + p * R[a] * blScore(a, pi)[k], 0));
}

/** 采一条回答、减去常数 b：估计 (R(y) − b)∇log π(y) 的期望和方差 */
export function blMoments(b: number, pi: number[] = BL_PI, R: number[] = BL_R) {
  return moments(pi.map((p, a) => ({ w: p, est: blScore(a, pi).map((s) => (R[a] - b) * s) })));
}

/** 方差最小的常数 baseline：b* = E[‖∇log π‖² R] / E[‖∇log π‖²]（方差指协方差矩阵的迹） */
export function blOptimal(pi: number[] = BL_PI, R: number[] = BL_R): number {
  const n2 = pi.map((_, a) => dot(blScore(a, pi), blScore(a, pi)));
  return pi.reduce((s, p, a) => s + p * n2[a] * R[a], 0) / pi.reduce((s, p, a) => s + p * n2[a], 0);
}

/** 留一（RLOO）：A_i = r_i − 其余 G − 1 条的平均 */
export function blLoo(r: number[]): number[] {
  const G = r.length;
  const S = r.reduce((s, x) => s + x, 0);
  return r.map((x) => x - (S - x) / (G - 1));
}

/** 减组均值（GRPO 不除以 std、Dr. GRPO）：A_i = r_i − 组里 G 条的平均 */
export function blMean(r: number[]): number[] {
  const S = r.reduce((s, x) => s + x, 0);
  return r.map((x) => x - S / r.length);
}

/** 把 G 分给 K 个回答的所有次数组合，按字典序 */
export function blCounts(G: number, K: number): number[][] {
  if (K === 1) return [[G]];
  const out: number[][] = [];
  for (let c = G; c >= 0; c--) for (const rest of blCounts(G - c, K - 1)) out.push([c, ...rest]);
  return out;
}

const fact = (n: number): number => (n <= 1 ? 1 : n * fact(n - 1));

/**
 * 一道题采 G 条回答（独立同分布），估计 (1/G) Σ A_i ∇log π(y_i) 的精确期望和方差：
 * 按每个回答被采到的次数枚举，概率是多项分布，优势 A 由 adv 从 G 条回答的 reward 算出。
 */
export function blGroup(G: number, adv: (r: number[]) => number[], pi: number[] = BL_PI, R: number[] = BL_R) {
  const K = pi.length;
  const items = blCounts(G, K).map((c) => {
    const ys = c.flatMap((n, a) => Array.from({ length: n }, () => a));
    const A = adv(ys.map((a) => R[a]));
    const est = Array.from({ length: K }, (_, k) => ys.reduce((s, a, i) => s + A[i] * blScore(a, pi)[k], 0) / G);
    const w = c.reduce((s, n, a) => s * pi[a] ** n / fact(n), fact(G));
    return { w, est };
  });
  return moments(items);
}

/** 图的几何：左边是单条回答的方差随 b 变化，右边是 G 条回答的方差乘上 G，两边共用纵轴 0 到 Y_MAX */
export const BLX = {
  W: 320,
  H: 206,
  Y_MAX: 0.4,
  /** 纵轴：0 在 Y0，Y_MAX 在 Y1 */
  Y0: 150,
  Y1: 28,
  /** 左边的横轴：b 从 BL_B.MIN 到 BL_B.MAX */
  LX0: 34,
  LX1: 146,
  /** 右边的横轴：G 从 2 到 8 */
  RX0: 194,
  RX1: 306,
  LEGEND_Y1: 176,
  LEGEND_Y2: 192,
  LEGEND_X1: 34,
  LEGEND_X2: 194,
};

export function blY(v: number): number {
  return BLX.Y0 - (Math.min(v, BLX.Y_MAX) / BLX.Y_MAX) * (BLX.Y0 - BLX.Y1);
}

export function blBX(b: number): number {
  return BLX.LX0 + ((b - BL_B.MIN) / (BL_B.MAX - BL_B.MIN)) * (BLX.LX1 - BLX.LX0);
}

export function blGX(G: number): number {
  return BLX.RX0 + ((G - BL_G.MIN) / (BL_G.MAX - BL_G.MIN)) * (BLX.RX1 - BLX.RX0);
}

/** 单条回答的方差随 b 的曲线，b 每 0.02 取一个点，超出纵轴的部分压在顶上 */
export function blVarPath(): string {
  const n = Math.round((BL_B.MAX - BL_B.MIN) / BL_B.STEP);
  return Array.from({ length: n + 1 }, (_, i) => {
    const b = BL_B.MIN + i * BL_B.STEP;
    return `${i === 0 ? 'M' : 'L'}${blBX(b).toFixed(1)} ${blY(blMoments(b).variance).toFixed(1)}`;
  }).join(' ');
}

/** 右边一条折线：G 从 2 到 8，每个 G 一个点 */
export function blGroupPath(values: number[]): string {
  return values.map((v, i) => `${i === 0 ? 'M' : 'L'}${blGX(BL_G.MIN + i).toFixed(1)} ${blY(v).toFixed(1)}`).join(' ');
}

/** 每个 G 上留一和组均值的「方差乘上 G」 */
export function blGroupCurves(): { loo: number[]; mean: number[] } {
  const Gs = Array.from({ length: BL_G.MAX - BL_G.MIN + 1 }, (_, i) => BL_G.MIN + i);
  return {
    loo: Gs.map((G) => G * blGroup(G, blLoo).variance),
    mean: Gs.map((G) => G * blGroup(G, blMean).variance),
  };
}

/** 数字的写法：真正的负号；绝对值不到末位的一半时写 0 */
export function blFmt(v: number, digits = 3): string {
  if (Math.abs(v) < 0.5 * 10 ** -digits) return (0).toFixed(digits);
  return v.toFixed(digits).replace('-', '−');
}

export function blVec(v: number[], digits = 2): string {
  return `(${v.map((x) => blFmt(x, digits)).join(', ')})`;
}
