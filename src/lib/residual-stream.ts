/**
 * residual-stream「图示」：上面是各子层怎样读写残差流的方框图，下面是把 ∂x_L/∂x_0 = ∏(I + J_l) 展开后路径长度的分布。
 * 方框图是静态的；路径分布用二项式系数算，单元测试锁定读数。
 */

/** 方框图的几何（SVG 坐标，y 向下，输入在底部）。BX 是残差流（主路径）的 x，LN_X、F_X 是 norm 和子层方块的中心 */
export const RS = {
  W: 280,
  H: 280,
  BX: 100,
  LN_X: 150,
  LN_W: 30,
  LN_H: 14,
  F_X: 218,
  F_W: 64,
  F_H: 18,
  /** ⊕ 的半径 */
  ADD_R: 6,
  /** 嵌入方块的顶边 y、最后的 norm 方块的底边 y */
  EMB_Y: 258,
  TOP_Y: 58,
  /** 中间省略的那几层（⋮）和 logit lens 的 y */
  GAP_Y: 152,
  /** logit lens 方块的中心 x 和宽 */
  LENS_X: 32,
  LENS_W: 52,
} as const;

export interface Sublayer {
  /** 方块里的文字 */
  name: string;
  /** 读（norm 和子层方块所在）的 y；写回残差流（⊕）的 y */
  readY: number;
  writeY: number;
}

/** 画出来的 4 个子层：第 1 层和第 L 层的 attention、FFN，由下往上 */
export const SUBLAYERS: Sublayer[] = [
  { name: 'Attn 1', readY: 232, writeY: 212 },
  { name: 'FFN 1', readY: 192, writeY: 172 },
  { name: 'Attn L', readY: 130, writeY: 110 },
  { name: 'FFN L', readY: 90, writeY: 70 },
];

/** 展开的子层数：32 层（Llama 2 7B 的层数），每层 attention 和 FFN 两个子层 */
export const PATH_N = 64;
/** 示意：每经过一个子层，梯度乘上 g */
export const PATH_G = 0.5;

/** 经过 k 个子层的路径占全部 2^n 条的比例：C(n, k) / 2^n，k = 0..n（递推，不用大整数） */
export function pathShare(n: number): number[] {
  const out = [2 ** -n];
  for (let k = 0; k < n; k++) out.push((out[k] * (n - k)) / (k + 1));
  return out;
}

/** 每条长度为 k 的路径的梯度乘上 g^k 后，各长度占的比例：∝ C(n, k)·g^k，也就是参数为 g / (1 + g) 的二项分布 */
export function pathGradShare(n: number, g: number): number[] {
  const w = pathShare(n).map((p, k) => p * g ** k);
  const s = w.reduce((a, b) => a + b, 0);
  return w.map((x) => x / s);
}

/** 区间 [from, to] 里的比例之和 */
export const shareIn = (p: number[], from: number, to: number): number => p.slice(from, to + 1).reduce((a, b) => a + b, 0);

/** 比例最大的 k */
export const peakOf = (p: number[]): number => p.indexOf(Math.max(...p));

/** 路径分布小图：横轴 k = 0..n，纵轴 0..Y_MAX，画在 (X0..X1, Y1..Y0) 里 */
export const PH = { W: 280, H: 92, X0: 28, X1: 268, Y0: 72, Y1: 14, Y_MAX: 0.12 } as const;

export const phX = (k: number, n = PATH_N): number => PH.X0 + ((PH.X1 - PH.X0) * k) / n;
export const phY = (v: number): number => {
  if (!(v >= 0 && v <= PH.Y_MAX)) throw new Error(`phY: ${v} is outside [0, ${PH.Y_MAX}]`);
  return PH.Y0 - (v / PH.Y_MAX) * (PH.Y0 - PH.Y1);
};

/** 加权分布的折线：M x,y L x,y …（坐标保留 1 位小数） */
export function sharePath(p: number[]): string {
  return p.map((v, k) => `${k === 0 ? 'M' : 'L'}${phX(k, p.length - 1).toFixed(1)},${phY(v).toFixed(1)}`).join(' ');
}

/** 百分数，保留 1 位小数 */
export const pct = (v: number): string => `${(v * 100).toFixed(1)}%`;
