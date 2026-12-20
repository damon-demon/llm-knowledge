/**
 * lora 和 qlora 两页的图共用：一个 Llama 式模型（SwiGLU、GQA）每层 7 个线性层的形状，给其中几个加秩 r 的 LoRA 时可训练的参数、
 * 显存（只算模型状态，不含激活）和每个 token 的训练 FLOPs。全部是整数和有限次乘除，没有随机数。
 * 和 solutions/sft-peft/lora_layer.py 一一对应（lora_params、shapes、trainable、memory、flops_ratio、figure_readouts）。
 * 形状按 nn.Linear 的 weight 写成 d_out × d_in（PyTorch 把 weight 存成 out × in）；LoRA 的 B 是 d_out × r，A 是 r × d_in。
 */
import { LLAMA3_8B, countParams, type ModelConfig } from './param-count';
import { matmulParams } from './train-flops';

/** 每层 7 个线性层，名字和 Hugging Face transformers 的 LlamaForCausalLM 一样 */
export const LR_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'] as const;
export type LoraModule = (typeof LR_MODULES)[number];

export interface LinearShape {
  name: LoraModule;
  dIn: number;
  dOut: number;
}

/** 混合精度 Adam 的模型状态：BF16 的权重和梯度各 2 字节，FP32 的主参数和 Adam 的两个矩各 4 字节，一共 16 字节 */
export const BYTES_TRAIN = 16;
/** 冻结的权重只存一份 BF16，没有梯度和优化器状态 */
export const BYTES_FROZEN = 2;

/** 一层 7 个线性层的形状：Q、O 是 heads·headDim 宽，K、V 只有 kvHeads·headDim（GQA），FFN 的三个矩阵是 d 和 dFf 之间 */
export function lrShapes(c: ModelConfig): LinearShape[] {
  if (!c.gated) throw new Error('lrShapes expects a gated (SwiGLU) FFN with gate, up and down projections');
  const q = c.heads * c.headDim;
  const kv = c.kvHeads * c.headDim;
  return [
    { name: 'q_proj', dIn: c.d, dOut: q },
    { name: 'k_proj', dIn: c.d, dOut: kv },
    { name: 'v_proj', dIn: c.d, dOut: kv },
    { name: 'o_proj', dIn: q, dOut: c.d },
    { name: 'gate_proj', dIn: c.d, dOut: c.dFf },
    { name: 'up_proj', dIn: c.d, dOut: c.dFf },
    { name: 'down_proj', dIn: c.dFf, dOut: c.d },
  ];
}

function checkRank(r: number): void {
  if (!(Number.isInteger(r) && r >= 1)) throw new Error(`rank r = ${r} must be a positive integer`);
}

/** 一个 d_out × d_in 的矩阵加秩 r 的 LoRA：B 有 d_out·r 个参数，A 有 r·d_in 个 */
export function lrParams(dIn: number, dOut: number, r: number): number {
  checkRank(r);
  return r * (dIn + dOut);
}

/** 7 个开关（按 LR_MODULES 的顺序），每层打开的矩阵都加秩 r 的 LoRA，乘上层数 */
export function lrTrainable(c: ModelConfig, on: readonly boolean[], r: number): number {
  if (on.length !== LR_MODULES.length) throw new Error(`expected ${LR_MODULES.length} switches, got ${on.length}`);
  const shapes = lrShapes(c);
  let perLayer = 0;
  for (let i = 0; i < shapes.length; i++) if (on[i]) perLayer += lrParams(shapes[i].dIn, shapes[i].dOut, r);
  return c.layers * perLayer;
}

/** 所有层 7 个线性层的权重个数（不含嵌入、输出矩阵和 norm） */
export function lrLinearParams(c: ModelConfig): number {
  return c.layers * lrShapes(c).reduce((s, m) => s + m.dIn * m.dOut, 0);
}

/** 全量微调的模型状态：每个参数 16 字节 */
export function lrMemFull(c: ModelConfig): number {
  return BYTES_TRAIN * countParams(c).total;
}

/** LoRA 的模型状态：原模型全部冻结、每个参数 2 字节，A 和 B 每个参数 16 字节 */
export function lrMemLora(c: ModelConfig, trainable: number): number {
  return BYTES_FROZEN * countParams(c).total + BYTES_TRAIN * trainable;
}

/**
 * 每个 token 的训练 FLOPs，LoRA 和全量微调之比。全量微调是 6·N_mm（前向 2N、对输入求梯度 2N、对权重求梯度 2N）；
 * LoRA 冻结的权重不求权重梯度，只有 4·N_mm，A 和 B 自己是 6 倍。不算 attention 里 query 和 key 的打分、对 value 的加权求和。
 */
export function lrFlopsRatio(c: ModelConfig, trainable: number): number {
  const mm = matmulParams(c);
  return (4 * mm + 6 * trainable) / (6 * mm);
}

/** 图的秩 r：9 档，初值 8（Hugging Face PEFT 的默认值） */
export const LR_RANKS: readonly number[] = [1, 2, 4, 8, 16, 32, 64, 128, 256];
export const LR_R_INIT = 3;
/** 初值只打开 q_proj 和 v_proj：LoRA 论文多数实验的选择，也是 PEFT 给 Llama 的默认 */
export const LR_ON_INIT: readonly boolean[] = [true, false, true, false, false, false, false];

/** 整数加千位分隔符：3407872 → 3,407,872 */
export const lrFmtInt = (n: number): string => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');

export interface LrReadouts {
  params: string;
  share: string;
  file: string;
  full: string;
  lora: string;
  flops: string;
}

/** 读数：参数占比两位有效数字，文件 MB（10⁶ 字节）、显存 GB（10⁹ 字节）和 FLOPs 之比各一位小数；1152 种组合里没有落在进位中点附近的数 */
export function lrReadouts(on: readonly boolean[], r: number, c: ModelConfig = LLAMA3_8B): LrReadouts {
  const n = lrTrainable(c, on, r);
  const total = countParams(c).total;
  return {
    params: lrFmtInt(n),
    share: n === 0 ? '0%' : `${((100 * n) / total).toPrecision(2)}%`,
    file: `${((BYTES_FROZEN * n) / 1e6).toFixed(1)} MB`,
    full: `${(lrMemFull(c) / 1e9).toFixed(1)} GB`,
    lora: `${(lrMemLora(c, n) / 1e9).toFixed(1)} GB`,
    flops: `${(100 * lrFlopsRatio(c, n)).toFixed(1)}%`,
  };
}

/**
 * 几何：7 行是 7 个矩阵，第 8 行是整个模型；横轴是参数个数的常用对数，从 10³ 到 10¹⁰，x 从 X0 到 X1。
 * 每行一个空心点（整个矩阵 d_out·d_in，或整个模型）和一个实心点（打开时 LoRA 的 r(d_in + d_out)，或可训练参数的总数）。
 */
export const LOX = { W: 346, H: 214, X0: 70, X1: 334, LO: 3, HI: 10, TOP: 30, ROW: 18, GAP: 8 } as const;

const r2 = (v: number) => Number(v.toFixed(2));

export function loxX(v: number): number {
  const e = Math.log10(v);
  if (!(e >= LOX.LO && e <= LOX.HI)) throw new Error(`value ${v} is outside the axis`);
  return r2(LOX.X0 + ((e - LOX.LO) / (LOX.HI - LOX.LO)) * (LOX.X1 - LOX.X0));
}

/** 第 i 行（0 到 7）的中线；第 8 行（整个模型）和上面隔开 GAP */
export function loxRowY(i: number): number {
  if (!(Number.isInteger(i) && i >= 0 && i <= LR_MODULES.length)) throw new Error(`row ${i} out of range`);
  return LOX.TOP + i * LOX.ROW + LOX.ROW / 2 + (i === LR_MODULES.length ? LOX.GAP : 0);
}
