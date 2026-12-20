/**
 * qlora 页的图：同一个模型全量微调、LoRA 和 QLoRA 的模型状态（只算模型状态，不含激活），以及 NF4 和 INT4 分块量化的均方误差。
 * 形状、LoRA 的参数个数和每个参数 16 字节、2 字节的账来自 lora-budget.ts。样本是 mulberry32 的 12 个均匀数之和减 6（均值 0、方差 1），
 * 每个样本在浮点里是精确的；分块的 absmax、除法和找最近的格点在 Python 里逐位相同，只有求和的顺序可能不同，所以读数离进位的中点都远。
 * 和 solutions/sft-peft/qlora_nf4.py 一一对应（NF4、INT4、const_bits、memory、samples、block_mse、figure_readouts）。
 */
import { BYTES_FROZEN, BYTES_TRAIN, LR_MODULES, lrLinearParams, lrMemFull, lrMemLora, lrTrainable } from './lora-budget';
import { mulberry32 } from './mulberry32';
import { LLAMA3_8B, LLAMA32_1B, countParams, type ModelConfig } from './param-count';

/** Llama 3 70B：80 层，d = 8192，64 个 query head、8 个 KV head，FFN 隐藏维度 28672（2407.21783 v3 表 3），词表和 8B 一样按 128256 算 */
export const LLAMA3_70B: ModelConfig = { d: 8192, layers: 80, vocab: 128256, heads: 64, kvHeads: 8, headDim: 128, dFf: 28672, gated: true, tied: false, norm: 'rms', bias: false, qkvBias: false, positions: 0 };

export interface QlModel {
  name: string;
  c: ModelConfig;
  /** 横轴的最大值（GB），比 r = 256 时 LoRA 的总量大一点 */
  axis: number;
  /** 横轴的刻度间隔（GB） */
  step: number;
}

export const QL_MODELS: readonly QlModel[] = [
  { name: 'Llama 3.2 1B', c: LLAMA32_1B, axis: 6, step: 1 },
  { name: 'Llama 3 8B', c: LLAMA3_8B, axis: 30, step: 5 },
  { name: 'Llama 3 70B', c: LLAMA3_70B, axis: 200, step: 50 },
];
export const QL_M_INIT = 1;
/** 秩 r：6 档，初值 64（QLoRA 论文聊天模型的设置，7 个线性层都加） */
export const QL_RANKS: readonly number[] = [8, 16, 32, 64, 128, 256];
export const QL_R_INIT = 3;
/** 第一层量化的块大小：初值 64（论文的设置） */
export const QL_BLOCKS: readonly number[] = [32, 64, 128, 256];
export const QL_B_INIT = 1;
/** 双重量化时第二层的块大小 */
export const DQ_BLOCK = 256;
/** 显卡的显存（GB），落在横轴以内的画成竖线 */
export const QL_GPUS: readonly number[] = [24, 48, 80];

/** NF4 的 16 个值：bitsandbytes 里写死的表，也是 QLoRA 论文附录 E 的表，由 create_normal_map(offset=0.9677083) 生成 */
export const NF4: readonly number[] = [
  -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
  0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
];
/** 对称的 INT4：absmax 映到 7，格点是 −7 到 7 乘上 absmax/7，只用 15 个值（和「权重量化」那一页一样） */
export const INT4: readonly number[] = Array.from({ length: 15 }, (_, i) => (i - 7) / 7);

function checkBlock(block: number): void {
  if (!(Number.isInteger(block) && block >= 1)) throw new Error(`block size ${block} must be a positive integer`);
}

/** 每个权重平均摊到的量化常数（bit）：一块一个 FP32 的 absmax；双重量化时 absmax 每 256 个一块存成 8 bit，每块再有一个 FP32 的常数 */
export function qlConstBits(block: number, dq: boolean): number {
  checkBlock(block);
  return dq ? 8 / block + 32 / (block * DQ_BLOCK) : 32 / block;
}

export interface QlMemory {
  full: number;
  lora: number;
  qlora: number;
  /** QLoRA 的四段（字节）：4 bit 的线性层权重、量化常数、留在 BF16 的其余参数（嵌入、输出矩阵、norm）、LoRA 的参数和它们的梯度、Adam 状态 */
  w4: number;
  consts: number;
  rest: number;
  train: number;
}

const ALL = LR_MODULES.map(() => true);

/** 三种做法的模型状态（字节）。LoRA 和 QLoRA 都给 7 个线性层加秩 r 的 LoRA；QLoRA 只把线性层的权重量化成 4 bit */
export function qlMemory(c: ModelConfig, r: number, block: number, dq: boolean): QlMemory {
  const total = countParams(c).total;
  const lin = lrLinearParams(c);
  const nL = lrTrainable(c, ALL, r);
  const w4 = (4 * lin) / 8;
  const consts = (qlConstBits(block, dq) * lin) / 8;
  const rest = BYTES_FROZEN * (total - lin);
  const train = BYTES_TRAIN * nL;
  return { full: lrMemFull(c), lora: lrMemLora(c, nL), qlora: w4 + consts + rest + train, w4, consts, rest, train };
}

/** 样本个数和种子 */
export const QL_N = 4096;
export const QL_SEED = 1;

/** QL_N 个近似标准正态的数：每个是 12 个 mulberry32 均匀数之和减 6（Irwin–Hall），均匀数是 k / 2³² 的形式，和是精确的 */
export function qlSamples(n: number = QL_N, seed: number = QL_SEED): number[] {
  const rnd = mulberry32(seed);
  const xs: number[] = [];
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < 12; j++) s += rnd();
    xs.push(s - 6);
  }
  return xs;
}

/** 最近的格点的下标；距离相等时取下标小的那个（第一个最小值） */
export function qlNearest(v: number, levels: readonly number[]): number {
  let best = 0;
  for (let i = 1; i < levels.length; i++) if (Math.abs(v - levels[i]) < Math.abs(v - levels[best])) best = i;
  return best;
}

/** 从第 b 个数开始的一块里绝对值最大的数 */
function absmaxOf(xs: readonly number[], b: number, block: number): number {
  let am = 0;
  for (let i = b; i < b + block; i++) am = Math.max(am, Math.abs(xs[i]));
  return am;
}

/** 每 block 个数一块：除以块里绝对值最大的数，取最近的格点，乘回 absmax；返回均方误差（没有数时没有定义，报错，和 block_mse 一样） */
export function qlBlockMse(xs: readonly number[], levels: readonly number[], block: number): number {
  checkBlock(block);
  if (xs.length === 0) throw new Error('no samples');
  if (xs.length % block !== 0) throw new Error(`${xs.length} samples do not split into blocks of ${block}`);
  let se = 0;
  for (let b = 0; b < xs.length; b += block) {
    const am = absmaxOf(xs, b, block);
    for (let i = b; i < b + block; i++) {
      const d = levels[qlNearest(xs[i] / am, levels)] * am;
      se += (xs[i] - d) ** 2;
    }
  }
  return se / xs.length;
}

/** 分块归一化以后的数落在 [−1, 1] 的哪一格：bins 格的直方图 */
export function qlHistogram(xs: readonly number[], block: number, bins: number): number[] {
  checkBlock(block);
  if (xs.length % block !== 0) throw new Error(`${xs.length} samples do not split into blocks of ${block}`);
  const h = new Array<number>(bins).fill(0);
  for (let b = 0; b < xs.length; b += block) {
    const am = absmaxOf(xs, b, block);
    for (let i = b; i < b + block; i++) h[Math.min(bins - 1, Math.floor(((xs[i] / am + 1) / 2) * bins))] += 1;
  }
  return h;
}

export interface QlReadouts {
  full: string;
  lora: string;
  qlora: string;
  bits: string;
  consts: string;
  nf4: string;
  int4: string;
}

let cache: number[] | null = null;
const samples = () => (cache ??= qlSamples());

const gb = (bytes: number) => `${(bytes / 1e9).toFixed(1)} GB`;
const mse = (x: number) => `${(x * 1e3).toFixed(2)} × 10⁻³`;

/** 读数：显存 GB（10⁹ 字节）一位小数，比特数三位小数，均方误差乘 10³ 后两位小数；144 种组合里没有落在进位中点附近的数 */
export function qlReadouts(c: ModelConfig, r: number, block: number, dq: boolean): QlReadouts {
  const m = qlMemory(c, r, block, dq);
  const cb = qlConstBits(block, dq);
  const xs = samples();
  return {
    full: gb(m.full),
    lora: gb(m.lora),
    qlora: gb(m.qlora),
    bits: (4 + cb).toFixed(3),
    consts: cb.toFixed(3),
    nf4: mse(qlBlockMse(xs, NF4, block)),
    int4: mse(qlBlockMse(xs, INT4, block)),
  };
}

/**
 * 几何：上面三根横条是三种做法的显存，横轴从 0 到这个模型的 axis（GB），x 从 X0 到 X1；全量微调总是超出横轴，画到 X1 再加一个箭头。
 * 下面是分块归一化以后的数的直方图（32 格），和 NF4、INT4 两排格点，横轴是 −1 到 1，x 从 X0 到 HX1。
 */
export const QLX = { W: 346, H: 250, X0: 56, X1: 280, BAR: 12, ROW0: 50, ROW: 20, AXIS: 100, BINS: 32, HTOP: 140, HBASE: 190, NF4Y: 202, INT4Y: 220, TICK: 10, HX1: 330 } as const;

const r2 = (v: number) => Number(v.toFixed(2));

/** 显存（字节）在横轴上的 x；超出横轴时停在 X1 */
export function qlxX(bytes: number, axisGb: number): number {
  if (!(bytes >= 0)) throw new Error(`memory ${bytes} must be non-negative`);
  return r2(QLX.X0 + Math.min(1, bytes / 1e9 / axisGb) * (QLX.X1 - QLX.X0));
}

/** [−1, 1] 里的数在下面那条轴上的 x */
export function qlxV(v: number): number {
  if (!(v >= -1 && v <= 1)) throw new Error(`value ${v} is outside [-1, 1]`);
  return r2(QLX.X0 + ((v + 1) / 2) * (QLX.HX1 - QLX.X0));
}

/** 第 i 根横条（0 全量微调、1 LoRA、2 QLoRA）的中线 */
export function qlxRowY(i: number): number {
  if (!(Number.isInteger(i) && i >= 0 && i <= 2)) throw new Error(`row ${i} out of range`);
  return QLX.ROW0 + i * QLX.ROW;
}
