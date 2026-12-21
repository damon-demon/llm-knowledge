import { ropeWavelength } from './rope';

/** rope-base-length 的图的设定：每个注意力头 d = 128 维（64 对） */
export const RB_D = 128;
/** 「base b」滑块的五格和它们的写法 */
export const RB_BASES: readonly number[] = [500, 1e4, 5e5, 1e6, 1e7];
export const RB_BASE_NAMES: readonly string[] = ['500', '10⁴', '5 × 10⁵', '10⁶', '10⁷'];
export const RB_BASE_INIT = 1;
/** 「训练长度 L」滑块的五格 */
export const RB_LS: readonly number[] = [2048, 4096, 8192, 32768, 131072];
export const RB_L_INIT = 1;
/** 有效二进制位（含隐含的那一位）：BF16 是 8 位，FP16 是 11 位，FP32 是 24 位 */
export const BF16_BITS = 8;
export const FP16_BITS = 11;
export const FP32_BITS = 24;

/** d 要是正偶数：和 Python 的 _check 报一样的错（rope.ts 的 ropeTheta 自己的错带着「ropeTheta: 」，所以这里先查） */
function checkD(d: number): void {
  if (!Number.isInteger(d) || d < 2 || d % 2 !== 0) throw new Error(`d must be a positive even integer, got ${d}`);
}

/** 在训练长度 L 内转不满一圈的对：λᵢ > L（λᵢ = L 时正好转满一圈，不算） */
export function rbIncomplete(d: number, base: number, L: number): number[] {
  checkD(d);
  if (!(base > 1)) throw new Error(`the base b must be greater than 1, got ${base}`);
  if (!(L > 0)) throw new Error(`the training length L must be positive, got ${L}`);
  ropeWavelength(0, d, base);
  const out: number[] = [];
  for (let i = 0; i < d / 2; i++) if (ropeWavelength(i, d, base) > L) out.push(i);
  return out;
}

/** x > 0 时的 ⌊log₂ x⌋，按 2 的幂核对一次，不靠 Math.log2 的末位 */
export function floorLog2(x: number): number {
  if (!(x > 0 && Number.isFinite(x))) throw new Error(`a positive finite number, got ${x}`);
  let e = Math.floor(Math.log2(x));
  if (2 ** e > x) e -= 1;
  else if (2 ** (e + 1) <= x) e += 1;
  return e;
}

/** 有 bits 位有效二进制位的浮点数在 x 附近相邻两个数的间隔：x 在 [2^e, 2^(e+1)) 里时是 2^(e − bits + 1)（不管次正规数和溢出） */
export function fpSpacing(x: number, bits: number): number {
  if (!(Number.isInteger(bits) && bits >= 1)) throw new Error(`the number of significant bits must be a positive integer, got ${bits}`);
  return 2 ** (floorLog2(x) - bits + 1);
}

/** 三位有效数字；1000 以上写成 a × 10ⁿ（数和 × 之间是不换行的空格） */
const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
export function rbNum(x: number): string {
  if (!(x > 0 && Number.isFinite(x))) throw new Error(`a positive finite number, got ${x}`);
  if (x < 1000) return x.toPrecision(3);
  const [m, e] = x.toExponential(2).split('e+');
  return `${m}\u00a0×\u00a010${[...e].map((c) => SUP[Number(c)]).join('')}`;
}

/** 2 的整数次幂写成整数或 1/整数 */
function pow2(x: number): string {
  return x >= 1 ? String(x) : `1/${1 / x}`;
}

/** 图下面的读数：最短和最长的波长、在 L 内转不满一圈的对、位置 L − 1 附近 BF16 和 FP32 的间隔 */
export function rbReadouts(bIdx: number, lIdx: number) {
  if (!(Number.isInteger(bIdx) && bIdx >= 0 && bIdx < RB_BASES.length)) throw new Error(`base index ${bIdx} out of range`);
  if (!(Number.isInteger(lIdx) && lIdx >= 0 && lIdx < RB_LS.length)) throw new Error(`length index ${lIdx} out of range`);
  const base = RB_BASES[bIdx];
  const L = RB_LS[lIdx];
  const inc = rbIncomplete(RB_D, base, L);
  const m = L - 1;
  return {
    base: RB_BASE_NAMES[bIdx],
    L,
    lo: rbNum(ropeWavelength(0, RB_D, base)),
    hi: rbNum(ropeWavelength(RB_D / 2 - 1, RB_D, base)),
    incomplete: inc.length,
    first: inc.length ? inc[0] : null,
    m,
    bf16: pow2(fpSpacing(m, BF16_BITS)),
    fp32: pow2(fpSpacing(m, FP32_BITS)),
  };
}

/** 图的几何：64 根从底下往上长的柱子，纵轴是 log₁₀ λ，一格 DEC 是乘上 10，从 1 到 10⁸ */
export const RBX = {
  W: 400,
  H: 172,
  X0: 46,
  SLOT: 5.2,
  BAR: 3.4,
  NAME_X: 36,
  TOP_Y: 12,
  DEC: 15,
  DECS: 8,
  I_Y: 147,
  LEGEND_Y: 164,
} as const;
/** 纵轴的底（λ = 1） */
export const RBX_BOTTOM = RBX.TOP_Y + RBX.DEC * RBX.DECS;

/** 第 i 根柱子的左边 */
export function rbxX(i: number): number {
  if (!(Number.isInteger(i) && i >= 0 && i < RB_D / 2)) throw new Error(`pair ${i} out of range`);
  return Number((RBX.X0 + i * RBX.SLOT + (RBX.SLOT - RBX.BAR) / 2).toFixed(2));
}
/** 第 i 格的中线 */
export function rbxMid(i: number): number {
  return Number((RBX.X0 + (i + 0.5) * RBX.SLOT).toFixed(2));
}
/** 波长 λ 在纵轴上的 y：每乘上 10 往上 DEC */
export function rbxY(lambda: number): number {
  if (!(lambda >= 1 && lambda <= 10 ** RBX.DECS)) throw new Error(`a wavelength in [1, 1e${RBX.DECS}], got ${lambda}`);
  return Number((RBX_BOTTOM - Math.log10(lambda) * RBX.DEC).toFixed(2));
}
