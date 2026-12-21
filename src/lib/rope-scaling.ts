import { ropeTheta, ropeWavelength } from './rope';

/** rope-interpolation 的图的设定：每个头 d = 128 维（64 对）、base 10⁴、训练长度 4096；YaRN 的 α = 1、β = 32（论文给 Llama 系列的值，论文说要按模型调） */
export const RS_D = 128;
export const RS_BASE = 10000;
export const RS_L = 4096;
export const RS_ALPHA = 1;
export const RS_BETA = 32;
/** 「倍数 s」滑块的五格：扩到 sL */
export const RS_S: readonly number[] = [2, 4, 8, 16, 32];
export const RS_S_INIT = 2;
/** 「方法」滑块的三格和各自的联动 key */
export const RS_METHODS = ['PI', 'NTK-aware', 'YaRN'] as const;
export const RS_KEYS = ['pi', 'ntk', 'yarn'] as const;
export const RS_METHOD_INIT = 0;

export interface RsSetting {
  d: number;
  base: number;
  L: number;
  alpha: number;
  beta: number;
}
export const RS_SETTING: RsSetting = { d: RS_D, base: RS_BASE, L: RS_L, alpha: RS_ALPHA, beta: RS_BETA };

/** d 要是正偶数：和 Python 的 _check_d 报一样的错（rope.ts 的 ropeTheta 自己的错带着「ropeTheta: 」，所以这里先查） */
function checkD(d: number): void {
  if (!Number.isInteger(d) || d < 2 || d % 2 !== 0) throw new Error(`d must be a positive even integer, got ${d}`);
}

/** r = L/λ：第 i 对在训练长度 L 里转的圈数 */
export function rsTurns(i: number, d: number, base: number, L: number): number {
  if (!(L > 0)) throw new Error(`the training length L must be positive, got ${L}`);
  checkD(d);
  return L / ropeWavelength(i, d, base);
}

/** YaRN 的斜坡 γ(r)：r < α 时 0（整个除以 s），r > β 时 1（不动），中间按 r 线性 */
export function yarnRamp(r: number, alpha: number, beta: number): number {
  if (!(alpha < beta)) throw new Error(`YaRN needs alpha < beta, got ${alpha} and ${beta}`);
  if (r < alpha) return 0;
  if (r > beta) return 1;
  return (r - alpha) / (beta - alpha);
}

/** 第 i 对的角频率改成原来的几倍：θ′ᵢ/θᵢ。method 0 是 PI，1 是 NTK-aware，2 是 YaRN */
export function rsRatio(method: number, i: number, s: number, set: RsSetting = RS_SETTING): number {
  if (!(s >= 1)) throw new Error(`the scale s must be at least 1, got ${s}`);
  checkD(set.d);
  ropeTheta(i, set.d, set.base);
  if (method === 0) return 1 / s;
  if (method === 1) {
    if (set.d < 4) throw new Error(`NTK-aware needs d >= 4, got ${set.d}`);
    // b′ = b·s^(d/(d−2)) 时 (b′/b)^(−2i/d) = s^(−2i/(d−2))：i = 0 不动，最后一对 i = d/2 − 1 正好是 1/s
    return s ** ((-2 * i) / (set.d - 2));
  }
  if (method === 2) {
    const g = yarnRamp(rsTurns(i, set.d, set.base, set.L), set.alpha, set.beta);
    return (1 - g) / s + g;
  }
  throw new Error(`method ${method} out of range`);
}

/** 在 L 内转不满一圈（r < 1）、长度 sL 处的角度 sL·θ′ᵢ 又超过训练时最大的 L·θᵢ 的对 */
export function rsOutOfRange(method: number, s: number, set: RsSetting = RS_SETTING): number[] {
  const out: number[] = [];
  for (let i = 0; i < set.d / 2; i++) {
    // PI 和 YaRN 的 r < α 的对 s·θ′ᵢ/θᵢ 在数学上恰好是 1，留 1e-12 的余地防末位误差；
    // 实际上双精度的 s·(1/s) 从不超过 1（5×10⁷ 个随机 s 和 2 到 199 的整数都试过），所以这个余地在测试里分不出 0 和 1e-12，只防得住比它大的容差（单元测试用 γ ≈ 3×10⁻⁸ 的真超出钉住上界）
    if (rsTurns(i, set.d, set.base, set.L) < 1 && s * rsRatio(method, i, s, set) > 1 + 1e-12) out.push(i);
  }
  return out;
}

/** YaRN 的 √(1/t) = 0.1 ln s + 1：q、k 各乘上它，logits 乘上它的平方 1/t；s ≤ 1 时是 1 */
export function yarnMscale(s: number): number {
  if (!(s > 0)) throw new Error(`the scale s must be positive, got ${s}`);
  return s <= 1 ? 1 : 0.1 * Math.log(s) + 1;
}

/** 图下面的读数（只给这张图用：设定固定为 RS_D、RS_BASE、RS_L，所以没有设定参数，循环的上界 RS_D / 2 也不随参数变）：最高频和最低频那一对乘上几、不动 / 整个除以 s / 介于两者之间的对数、超出见过的角度的对、注意力的温度 */
export function rsReadouts(method: number, sIdx: number) {
  if (!(Number.isInteger(sIdx) && sIdx >= 0 && sIdx < RS_S.length)) throw new Error(`scale index ${sIdx} out of range`);
  const s = RS_S[sIdx];
  const ratios = Array.from({ length: RS_D / 2 }, (_, i) => rsRatio(method, i, s));
  const frac = (x: number) => (x === 1 ? '1' : `1/${Math.round(1 / x)}`);
  const keep = ratios.filter((x) => x === 1).length;
  const full = ratios.filter((x) => x === 1 / s).length;
  const m = yarnMscale(s);
  return {
    s,
    hi: frac(ratios[0]),
    lo: frac(ratios[RS_D / 2 - 1]),
    keep,
    full,
    mid: RS_D / 2 - keep - full,
    incomplete: ratios.filter((_, i) => rsTurns(i, RS_D, RS_BASE, RS_L) < 1).length,
    oob: rsOutOfRange(method, s).length,
    temp: method === 2 ? { mscale: m.toFixed(3), logit: (m * m).toFixed(3) } : null,
  };
}

/** 图的几何：64 根从上往下垂的柱子，纵轴按 2 的幂，一格 OCT 是再乘上 1/2 */
export const RSX = {
  W: 400,
  H: 190,
  X0: 46,
  SLOT: 5.2,
  BAR: 3.4,
  NAME_X: 36,
  TOP_Y: 12,
  Y0: 24,
  OCT: 22,
  OCTS: 5,
  I_Y: 151,
  R_Y: 165,
  LEGEND_Y: 182,
} as const;

/** 第 i 根柱子的左边 */
export function rsxX(i: number): number {
  if (!(Number.isInteger(i) && i >= 0 && i < RS_D / 2)) throw new Error(`pair ${i} out of range`);
  return Number((RSX.X0 + i * RSX.SLOT + (RSX.SLOT - RSX.BAR) / 2).toFixed(2));
}
/** 下标 t（可以是小数）那一格的中线 */
export function rsxMid(t: number): number {
  return Number((RSX.X0 + (t + 0.5) * RSX.SLOT).toFixed(2));
}
/** 缩放 θ′ᵢ/θᵢ 对应的柱高：每乘上 1/2 往下 OCT */
export function rsxH(ratio: number): number {
  if (!(ratio > 0 && ratio <= 1)) throw new Error(`a ratio in (0, 1], got ${ratio}`);
  return Number((-Math.log2(ratio) * RSX.OCT).toFixed(2));
}
/** r = L/λ 正好等于 r 的那个（小数的）下标：i = (d/2)·ln(L/(2πr))/ln b */
export function rsxBound(r: number, set: RsSetting = RS_SETTING): number {
  if (!(r > 0)) throw new Error(`a positive number of turns, got ${r}`);
  return ((set.d / 2) * Math.log(set.L / (2 * Math.PI * r))) / Math.log(set.base);
}
