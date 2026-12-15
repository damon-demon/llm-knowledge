/**
 * glu-ffn「图示」：ReLU FFN 和 SwiGLU FFN 的方框图，以及激活函数的小图。
 * 矩阵画成方块：宽度正比于隐藏维度、高度正比于 d，所以面积正比于参数量，两种结构的总面积相同（8d²）。
 */

export type FfnKind = 'relu' | 'swiglu';
/** 联动 key，对应 glu_ffn.py 里 swiglu_ffn 的三行 */
export type FfnHl = 'gate' | 'up' | 'down';

export interface FfnMatrix {
  name: string;
  /** 形状，例如 d×4d */
  shape: string;
  /** 隐藏维度，以 d 为单位（4 或 8/3）；矩阵的参数量是 hidden · d² */
  hidden: number;
  hl: FfnHl;
}

export const FFN_NAME: Record<FfnKind, string> = { relu: 'ReLU FFN', swiglu: 'SwiGLU FFN' };

/** 由下往上的顺序：先升维（ReLU 的 W₁；SwiGLU 的 gate、up 两路），最后降维 */
export function ffnMatrices(kind: FfnKind): FfnMatrix[] {
  if (kind === 'relu') {
    return [
      { name: 'W₁', shape: 'd×4d', hidden: 4, hl: 'up' },
      { name: 'W₂', shape: '4d×d', hidden: 4, hl: 'down' },
    ];
  }
  return [
    { name: 'W_gate', shape: 'd×8d/3', hidden: 8 / 3, hl: 'gate' },
    { name: 'W_up', shape: 'd×8d/3', hidden: 8 / 3, hl: 'up' },
    { name: 'W_down', shape: '8d/3×d', hidden: 8 / 3, hl: 'down' },
  ];
}

/** 参数量，以 d² 为单位（不含偏置） */
export const ffnParams = (kind: FfnKind): number => ffnMatrices(kind).reduce((s, m) => s + m.hidden, 0);

/**
 * 方框图的几何（SVG 坐标，y 向下，输入在底部）：每个 d 画 D 像素，矩阵方块宽 hidden·D、高 D。
 * SwiGLU 的 gate、up 两路的中心在 GX、UX；ReLU 只有中间一路（CX）。
 */
export const FB = {
  W: 260,
  H: 184,
  CX: 130,
  GX: 80,
  UX: 180,
  D: 24,
  /** 降维矩阵（上）和升维矩阵（下）的顶边 y */
  DOWN_Y: 24,
  UP_Y: 118,
  /** 激活函数方块的中心 y、宽、高 */
  ACT_Y: 94,
  ACT_W: 40,
  ACT_H: 16,
  /** ⊙ 的中心 y 和半径 */
  MUL_Y: 68,
  MUL_R: 7,
  /** 输入分成两路的位置 */
  SPLIT_Y: 162,
} as const;

/** 矩阵方块的宽（像素） */
export const ffnWidth = (m: FfnMatrix): number => Number((m.hidden * FB.D).toFixed(2));

/** 激活函数：ReLU、GELU（tanh 近似）、SiLU */
export const ACTS = ['relu', 'gelu', 'silu'] as const;
export type Act = (typeof ACTS)[number];
export const ACT_NAME: Record<Act, string> = { relu: 'ReLU', gelu: 'GELU', silu: 'SiLU' };
export const ACT_OF: Record<FfnKind, Act> = { relu: 'relu', swiglu: 'silu' };

export function activation(a: Act, x: number): number {
  if (a === 'relu') return Math.max(0, x);
  if (a === 'silu') return x / (1 + Math.exp(-x));
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
}

/** 激活函数小图：横轴 x ∈ [X_MIN, X_MAX]，纵轴 [Y_MIN, Y_MAX]，画在 (X0..X1, Y1..Y0) 里 */
export const AC = { W: 260, H: 66, X0: 44, X1: 216, Y0: 58, Y1: 8, X_MIN: -4, X_MAX: 1.5, Y_MIN: -0.5, Y_MAX: 1.5, N: 56 } as const;

export const acX = (x: number): number => AC.X0 + ((x - AC.X_MIN) / (AC.X_MAX - AC.X_MIN)) * (AC.X1 - AC.X0);
export const acY = (y: number): number => AC.Y0 - ((y - AC.Y_MIN) / (AC.Y_MAX - AC.Y_MIN)) * (AC.Y0 - AC.Y1);

/** 一条激活函数曲线的 SVG path：M x,y L x,y …（坐标保留 1 位小数） */
export function actPath(a: Act): string {
  return Array.from({ length: AC.N + 1 }, (_, i) => {
    const x = AC.X_MIN + ((AC.X_MAX - AC.X_MIN) * i) / AC.N;
    const y = activation(a, x);
    if (!(y >= AC.Y_MIN && y <= AC.Y_MAX)) throw new Error(`actPath: ${a}(${x}) = ${y} is outside [${AC.Y_MIN}, ${AC.Y_MAX}]`);
    return `${i === 0 ? 'M' : 'L'}${acX(x).toFixed(1)},${acY(y).toFixed(1)}`;
  }).join(' ');
}
