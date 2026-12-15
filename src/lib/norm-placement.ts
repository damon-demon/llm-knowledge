/** norm-placement「图示」：四种 block 结构的方框位置，以及 ‖h‖/√d 随深度变化的示意曲线（不是真实模型的测量） */

export type NormKind = 'post' | 'pre' | 'sandwich' | 'peri';
/** 示意曲线的三种规则：Sandwich 和 Peri-LN 的块内结构相同，用同一条 */
export type DepthRule = 'post' | 'pre' | 'peri';

export const NORM_KINDS: readonly NormKind[] = ['post', 'pre', 'sandwich', 'peri'];
export const DEPTH_RULES: readonly DepthRule[] = ['post', 'pre', 'peri'];
export const RULE_OF: Record<NormKind, DepthRule> = { post: 'post', pre: 'pre', sandwich: 'peri', peri: 'peri' };
export const KIND_NAME: Record<NormKind, string> = { post: 'Post-LN', pre: 'Pre-LN', sandwich: 'Sandwich-LN', peri: 'Peri-LN' };

/**
 * 示意的设定：嵌入的 RMS 为 1，共 L 个子层，子层输出和残差流互不相关（方差直接相加）。
 * - post：每个子层加完残差再归一化，RMS 恒为 1（γ = 1）。
 * - peri：子层输出先过 norm，每次加上方差 BETA 的一项：v ← v + BETA，RMS = √(1 + l)。
 * - pre：子层输出不受约束；假设除了 BETA，还有一部分和当前残差流成正比：v ← (1 + RHO2)·v + BETA，指数增长。
 */
export const DEPTH = { L: 24, BETA: 1, RHO2: 0.1 } as const;

/** 第 0 到 L 个子层之后的 ‖h‖/√d（也就是残差流的 RMS） */
export function depthCurve(rule: DepthRule, L: number = DEPTH.L): number[] {
  if (!Number.isInteger(L) || L < 0) throw new Error(`depthCurve: L must be a non-negative integer, got ${L}`);
  const out: number[] = [];
  let v = 1;
  for (let l = 0; l <= L; l++) {
    out.push(rule === 'post' ? 1 : Math.sqrt(v));
    v = rule === 'pre' ? (1 + DEPTH.RHO2) * v + DEPTH.BETA : v + DEPTH.BETA;
  }
  return out;
}

/** 方框图的几何（SVG 坐标）：主路径（恒等路径）在 MAIN_X，子层分支在 BR_X；残差在 ADD_Y 相加 */
export const NB = { W: 120, H: 160, MAIN_X: 28, BR_X: 82, BOX_W: 44, BOX_H: 16, SPLIT_Y: 142, ADD_Y: 56, ADD_R: 6, OUT_Y: 14 } as const;

export interface NormBox {
  /** 方框中心的 y */
  y: number;
  label: 'LN' | 'F';
  /** true：放在主路径上（只有 Post-LN 的 norm）；false：放在子层分支上 */
  main: boolean;
}

/** 每种结构的方框，分支上的按从下到上（数据流动的方向）排列 */
export function normBoxes(kind: NormKind): NormBox[] {
  const ln = (y: number, main = false): NormBox => ({ y, label: 'LN', main });
  const f = (y: number): NormBox => ({ y, label: 'F', main: false });
  switch (kind) {
    case 'post':
      return [f(99), ln(32, true)];
    case 'pre':
      return [ln(120), f(90)];
    case 'sandwich':
    case 'peri':
      return [ln(124), f(98), ln(72)];
  }
}

/** 小图的几何：横轴 l = 0…L，纵轴 ‖h‖/√d = 0…Y_MAX，四张图同一比例尺 */
export const NC = { W: 120, H: 70, X0: 18, X1: 114, Y0: 56, Y1: 8, Y_MAX: 10 } as const;

/** 曲线的 SVG path：M x,y L x,y …（坐标保留 1 位小数） */
export function curvePath(values: number[]): string {
  if (values.length < 2) throw new Error('curvePath: need at least two points');
  const n = values.length - 1;
  return values
    .map((v, i) => {
      if (!(v >= 0 && v <= NC.Y_MAX)) throw new Error(`curvePath: value ${v} is outside [0, ${NC.Y_MAX}]`);
      const x = NC.X0 + ((NC.X1 - NC.X0) * i) / n;
      const y = NC.Y0 - ((NC.Y0 - NC.Y1) * v) / NC.Y_MAX;
      return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}
