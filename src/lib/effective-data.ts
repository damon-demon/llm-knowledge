/**
 * data-constrained-scaling 页 Explorable 的数据：Muennighoff 等（2305.16264）的有效数据量
 * D′ = U_D + U_D·R_D*·(1 − e^(−R_D/R_D*))（式 5），U_D 是独有的 token 数，R_D = epoch 数 − 1 是第一遍之后又重复的次数，
 * R_D* 是拟合的常数（附录 A 是 15.387756，v5 的式 17 写成 15.4）。以 U_D 为单位：原始 token 数 D/U_D = epoch 数，
 * 最后一遍里一个 token 值 e^(−R_D/R_D*) 个新 token，D′ 的上限是 (1 + R_D*)·U_D。全部按公式算，没有随机数。
 * 和 solutions/pretraining/data_constrained_scaling.py 一一对应（raw_tokens、effective_data、marginal_value、max_effective、figure_readouts）。
 */

/** epoch 数的滑块：1 到 64 遍里的 12 档，初值 4 遍 */
export const EDX_EPOCHS: readonly number[] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64];
export const EDX_EPOCH_INIT = 3;
/** R_D* 的滑块：5、10、15.4、20、30，初值 15.4（论文的拟合值，按 v5 式 17 取一位小数） */
export const EDX_RSTARS: readonly number[] = [5, 10, 15.4, 20, 30];
export const EDX_RSTAR_INIT = 2;

function checkStar(rStar: number): void {
  if (!(rStar > 0 && Number.isFinite(rStar))) throw new Error(`R_D* = ${rStar} must be positive`);
}

/** 重复的次数 R_D = epoch 数 − 1：训一遍时是 0 */
export function edRepeats(epochs: number): number {
  if (!(epochs >= 1 && Number.isFinite(epochs))) throw new Error(`epochs = ${epochs} must be at least 1`);
  return epochs - 1;
}

/** 有效数据量 D′/U_D = 1 + R_D*·(1 − e^(−R_D/R_D*)) */
export function edEffective(rD: number, rStar: number): number {
  checkStar(rStar);
  if (!(rD >= 0 && Number.isFinite(rD))) throw new Error(`R_D = ${rD} must be non-negative`);
  return 1 + rStar * -Math.expm1(-rD / rStar);
}

/** 最后一遍里一个 token 值多少个新 token：D′ 对 R_D 的导数除以 U_D，e^(−R_D/R_D*) */
export function edMarginal(rD: number, rStar: number): number {
  checkStar(rStar);
  if (!(rD >= 0 && Number.isFinite(rD))) throw new Error(`R_D = ${rD} must be non-negative`);
  return Math.exp(-rD / rStar);
}

/** 重复无穷多遍时 D′/U_D 的上限 1 + R_D* */
export function edCeiling(rStar: number): number {
  checkStar(rStar);
  return 1 + rStar;
}

export interface EdReadouts {
  /** R_D */
  rep: string;
  /** 原始 token 数 D/U_D */
  raw: string;
  /** 有效数据量 D′/U_D */
  eff: string;
  /** D′/D，百分数 */
  ratio: string;
  /** 最后一遍里一个 token 的价值 */
  marg: string;
  /** 上限 (1 + R_D*) */
  cap: string;
}

const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };

/** 边际价值：不小于 0.001 时三位小数，更小的写成 a.bc×10⁻ⁿ（64 遍、R_D* = 5 时是 3.37×10⁻⁶，不能写成 0.000） */
export function edFmtValue(x: number): string {
  if (!(x > 0 && x <= 1)) throw new Error(`value ${x} out of range`);
  if (x >= 0.001) return x.toFixed(3);
  const [m, e] = x.toExponential(2).split('e');
  return `${m}×10${[...e].map((c) => SUP[c]).join('')}`;
}

/** 读数：D′/U_D 两位小数，比例一位小数的百分数，边际价值见 edFmtValue，上限一位小数 */
export function edReadouts(epochs: number, rStar: number): EdReadouts {
  const rD = edRepeats(epochs);
  const eff = edEffective(rD, rStar);
  return {
    rep: String(rD),
    raw: String(epochs),
    eff: eff.toFixed(2),
    ratio: `${((100 * eff) / epochs).toFixed(1)}%`,
    marg: edFmtValue(edMarginal(rD, rStar)),
    cap: edCeiling(rStar).toFixed(1),
  };
}

/**
 * 几何：横轴是 epoch 数、纵轴是以 U_D 为单位的 token 数，都是以 2 为底的对数，从 1 到 64。
 * 图例两行在 y = 12、27，画图区从 y = 38 到 188。
 */
export const EDX = { W: 340, H: 222, X0: 34, X1: 330, TOP: 38, PH: 150, MAX: 64 } as const;

const r2 = (v: number) => Number(v.toFixed(2));

export function edxX(epochs: number): number {
  if (!(epochs >= 1 && epochs <= EDX.MAX)) throw new Error(`epochs = ${epochs} is outside the plot`);
  return r2(EDX.X0 + (Math.log2(epochs) / Math.log2(EDX.MAX)) * (EDX.X1 - EDX.X0));
}

export function edxY(tokens: number): number {
  if (!(tokens >= 1 && tokens <= EDX.MAX)) throw new Error(`${tokens} U_D is outside the plot`);
  return r2(EDX.TOP + EDX.PH - (Math.log2(tokens) / Math.log2(EDX.MAX)) * EDX.PH);
}

/** 有效数据的曲线：epoch 数在对数轴上取 121 个点 */
export function edxCurve(rStar: number): string {
  const pts: string[] = [];
  for (let i = 0; i <= 120; i++) {
    const e = 2 ** ((6 * i) / 120);
    pts.push(`${i === 0 ? 'M' : 'L'}${edxX(e)},${edxY(edEffective(e - 1, rStar))}`);
  }
  return pts.join(' ');
}
