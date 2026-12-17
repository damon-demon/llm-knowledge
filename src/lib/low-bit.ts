/**
 * activation-fp8-fp4 页 Compare 面板的数据和几何（示意）：同一个 token 的 32 个激活值（第 10 个是离群值 23），
 * 分别量化成 INT8（这个 token 共用一个 scale）、FP8 E4M3（整个张量共用一个 scale）、MXFP4（32 个共用一个 2 的幂的 scale）
 * 和 NVFP4（16 个共用一个 E4M3 的 scale，再乘整个张量的一个 FP32 scale）。格式按 OCP MX v1.0、OCP FP8 和 2509.25149 附录 B。
 */
import { roundHalfEven } from './weight-quantization';

export const LB_N = 32;
/** 离群值的下标（第 10 个）和大小 */
export const LB_OUT = 9;
export const LB_OUT_VAL = 23;

/** 玩具激活：x_j = 1.2·(2·frac((j+1)·φ) − 1)，落在 ±1.2 以内、正负交错；第 10 个换成 23 */
export function lbToy(): number[] {
  const phi = (Math.sqrt(5) - 1) / 2;
  const x = Array.from({ length: LB_N }, (_, j) => {
    const t = (j + 1) * phi;
    return 1.2 * (2 * (t - Math.floor(t)) - 1);
  });
  x[LB_OUT] = LB_OUT_VAL;
  return x;
}

/** E4M3 的最大值、最小正规数和次正规数的间隔 */
export const E4M3_MAX = 448;
const E4M3_MIN_NORMAL = 2 ** -6;
const E4M3_SUB_STEP = 2 ** -9;

/**
 * 转成 FP8 E4M3 再转回来：就近舍入、恰在中间取尾数为偶数的一边；超过 448 的截到 448（OCP 的 SAT 模式）。
 * 正规数 [2^e, 2^(e+1)) 里间隔是 2^(e−3)（3 位尾数），比 2^-6 小的是次正规数，间隔固定 2^-9。
 */
export function e4m3(v: number): number {
  const a = Math.abs(v);
  if (a === 0) return 0;
  let step = E4M3_SUB_STEP;
  if (a >= E4M3_MIN_NORMAL) {
    let e = Math.floor(Math.log2(a));
    if (2 ** e > a) e -= 1;
    if (2 ** (e + 1) <= a) e += 1;
    step = 2 ** (e - 3);
  }
  const q = Math.min(roundHalfEven(a / step) * step, E4M3_MAX);
  return Math.sign(v) * q;
}

/** FP4 E2M1 能表示的非负值（1 位符号、2 位指数、1 位尾数）；下标就是去掉符号位的编码 */
export const E2M1_GRID = [0, 0.5, 1, 1.5, 2, 3, 4, 6];

/** 转成 FP4 E2M1 再转回来：就近舍入，恰在两个值中间取编码为偶数的那个（尾数位为 0），超过 6 的截到 6 */
export function e2m1(v: number): number {
  const a = Math.min(Math.abs(v), 6);
  let i = 0;
  while (i < E2M1_GRID.length - 1) {
    const mid = (E2M1_GRID[i] + E2M1_GRID[i + 1]) / 2;
    if (a < mid) break;
    if (a === mid) {
      if (i % 2 === 1) i += 1;
      break;
    }
    i += 1;
  }
  return Math.sign(v) * E2M1_GRID[i];
}

/** 平均每个值的比特数：元素的比特数加上 scale 的比特数摊到一个块的 block 个值上 */
export const avgBits = (elemBits: number, scaleBits: number, block: number): number => elemBits + scaleBits / block;

export type LbKind = 'int8' | 'fp8' | 'mxfp4' | 'nvfp4';
export const LB_KINDS: LbKind[] = ['int8', 'fp8', 'mxfp4', 'nvfp4'];

export interface LbQuant {
  /** 量化后再还原的值 */
  xh: number[];
  /** 每块一个实际乘上去的 scale（NVFP4 是 E4M3 的块 scale 除以整个张量的 s_enc） */
  scales: number[];
  /** 每块几个值 */
  block: number;
}

const amaxOf = (x: number[]): number => Math.max(...x.map(Math.abs));

/** INT8：这个 token 共用一个 scale = amax / 127，对称、就近舍入 */
export function quantInt8(x: number[]): LbQuant {
  const s = amaxOf(x) / 127 || 1;
  return { xh: x.map((v) => Math.max(-127, Math.min(127, roundHalfEven(v / s))) * s), scales: [s], block: x.length };
}

/** FP8 E4M3：整个张量共用一个 scale = amax / 448，把最大的值放到 448 */
export function quantFp8(x: number[]): LbQuant {
  const s = amaxOf(x) / E4M3_MAX;
  return { xh: x.map((v) => e4m3(v / s) * s), scales: [s], block: x.length };
}

/** MXFP4：每 block 个值一个 E8M0 scale 2^(⌊log2 amax⌋ − 2)（OCP MX §6.3 建议的取法，2 是 E2M1 最大值 6 的指数），元素 E2M1 */
export function quantMx(x: number[], block = 32): LbQuant {
  const xh: number[] = [];
  const scales: number[] = [];
  for (let b = 0; b < x.length; b += block) {
    const blk = x.slice(b, b + block);
    const amax = amaxOf(blk);
    const X = amax > 0 ? 2 ** (Math.floor(Math.log2(amax)) - 2) : 1;
    scales.push(X);
    for (const v of blk) xh.push(e2m1(v / X) * X);
  }
  return { xh, scales, block };
}

/**
 * NVFP4（2509.25149 附录 B）：整个张量的 s_enc = 6·448 / amax；每 block 个值的块 scale 先算 amax_b / 6，
 * 乘 s_enc 后转成 E4M3（就近舍入）；元素 q = e2m1(x·s_enc / s_b)，还原成 q·s_b / s_enc。
 */
export function quantNv(x: number[], block = 16): LbQuant {
  const sEnc = (6 * E4M3_MAX) / amaxOf(x);
  const xh: number[] = [];
  const scales: number[] = [];
  for (let b = 0; b < x.length; b += block) {
    const blk = x.slice(b, b + block);
    const sb = e4m3((amaxOf(blk) / 6) * sEnc);
    scales.push(sb / sEnc);
    for (const v of blk) xh.push((e2m1((v * sEnc) / sb) * sb) / sEnc);
  }
  return { xh, scales, block };
}

export interface LbSpec {
  /** 面板上的名字 */
  name: string;
  /** 元素舍入那一步的联动 key（和 activation_fp8_fp4.py 里对应的一行） */
  elem: 'int8' | 'e4m3' | 'e2m1';
  /** 平均每个值的比特数 */
  bits: number;
  /** 块的说明，画在括号下面 */
  share: string;
  quant: (x: number[]) => LbQuant;
}

export const LB_SPEC: Record<LbKind, LbSpec> = {
  int8: { name: 'INT8', elem: 'int8', bits: 8, share: '这个 token 共用', quant: quantInt8 },
  fp8: { name: 'FP8 E4M3', elem: 'e4m3', bits: 8, share: '整个张量共用', quant: quantFp8 },
  mxfp4: { name: 'MXFP4', elem: 'e2m1', bits: avgBits(4, 8, 32), share: '32 个共用', quant: (x) => quantMx(x, 32) },
  nvfp4: { name: 'NVFP4', elem: 'e2m1', bits: avgBits(4, 8, 16), share: '16 个共用', quant: (x) => quantNv(x, 16) },
};

export interface LbResult extends LbQuant {
  x: number[];
  /** 每个值的误差 |x − x̂| */
  err: number[];
  /** 离群值以外 31 个值的平均误差 */
  restErr: number;
  /** 离群值以外被量化成 0 的个数 */
  zeros: number;
  /** 离群值量化后的值 */
  outHat: number;
}

export function lbRun(kind: LbKind): LbResult {
  const x = lbToy();
  const q = LB_SPEC[kind].quant(x);
  const err = x.map((v, i) => Math.abs(v - q.xh[i]));
  const rest = err.filter((_, i) => i !== LB_OUT);
  return {
    ...q,
    x,
    err,
    restErr: rest.reduce((a, b) => a + b, 0) / rest.length,
    zeros: q.xh.filter((v, i) => i !== LB_OUT && v === 0).length,
    outHat: q.xh[LB_OUT],
  };
}

/** 三位有效数字，去掉末尾的 0：4 → '4'，0.18824 → '0.188' */
export const fmt3 = (v: number): string => String(Number(v.toPrecision(3)));

/** 面板几何（SVG 坐标） */
export const LB = {
  W: 300,
  H: 152,
  /** 第一个值的左边、每个值占的宽度、柱宽 */
  X0: 30,
  CELL: 8.25,
  BAR_W: 5.5,
  /** 值的零线、每 1.0 的高度、柱截断处的值 */
  ZERO_Y: 48,
  UNIT: 17,
  CLIP: 2.3,
  /** 离群值的柱在这两个 y 之间断开 */
  BREAK: [19, 23] as [number, number],
  /** 块的括号和它下面的 scale */
  BR_Y: 94,
  SCALE_Y: 105,
  /** 误差柱的底、每 1.0 误差的高度、截断处的误差 */
  ERR_BASE: 146,
  ERR_UNIT: 28,
  ERR_CLIP: 1.05,
};

/** 第 j 个值的柱的中心 x */
export const lbX = (j: number): number => LB.X0 + (j + 0.5) * LB.CELL;
/** 值 v 的 y（超过 ±CLIP 的截在 ±CLIP） */
export const lbY = (v: number): number => LB.ZERO_Y - Math.max(-LB.CLIP, Math.min(LB.CLIP, v)) * LB.UNIT;
/** 误差 e 的柱高（超过 ERR_CLIP 的截在 ERR_CLIP） */
export const lbErrH = (e: number): number => Math.min(e, LB.ERR_CLIP) * LB.ERR_UNIT;
