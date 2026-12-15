/**
 * params-flops：每个 token 的训练 FLOPs，以及可调图用的配置。
 * 口径：一次乘加算 2 FLOPs；反向是前向的 2 倍，训练 = 3 × 前向。
 * 矩阵乘的参数 N_mm = 各层 attention 投影和 FFN 的权重（不含偏置）+ 输出矩阵 V·d；输入嵌入是查表，不算。
 * attention 的 QKᵀ 和 AV 按完整的 T×T 算（不按 causal 减半），和 attention-basics 每层每条序列 4T²d 的写法一致。
 */
import { type ModelConfig } from './param-count';

/** 参与矩阵乘的参数个数（共享时输出矩阵照样要乘） */
export function matmulParams(c: ModelConfig): number {
  const q = c.heads * c.headDim;
  const kv = c.kvHeads * c.headDim;
  const perLayer = 2 * c.d * q + 2 * c.d * kv + (c.gated ? 3 : 2) * c.d * c.dFf;
  return c.layers * perLayer + c.vocab * c.d;
}

export interface TokenFlops {
  /** 6·N_mm：所有矩阵乘 */
  dense: number;
  /** 12·L·T·d_attn：attention 的 QKᵀ 和 AV（和上下文长度 T 成正比） */
  attn: number;
  total: number;
}

/** 序列长度 T 时，每个 token 的训练 FLOPs（前向 2·N_mm + 4·L·T·d_attn，再乘 3） */
export function trainFlopsPerToken(c: ModelConfig, T: number): TokenFlops {
  const dense = 6 * matmulParams(c);
  const attn = 12 * c.layers * T * c.heads * c.headDim;
  return { dense, attn, total: dense + attn };
}

/** Llama 取 SwiGLU 隐藏维度的规则：⌊8d/3⌋，乘系数后截断，再向上取整到 multipleOf 的倍数（和 glu_ffn.py 的 swiglu_hidden 相同） */
export function swigluHidden(d: number, multipleOf = 256, multiplier = 1): number {
  const hidden = Math.trunc(multiplier * Math.trunc((2 * (4 * d)) / 3));
  return multipleOf * Math.ceil(hidden / multipleOf);
}

/** 可调图的选项：滑块的值是下标 */
export const PF_D = [1024, 2048, 4096, 8192] as const;
export const PF_V = [32000, 50257, 128256, 151936, 256128] as const;
export const PF_KV = ['MQA 1 组', 'GQA 8 组', 'MHA'] as const;
export const PF_FFN = ['ReLU 4d', 'SwiGLU 8d/3', 'SwiGLU ×1.3'] as const;
/** 每个 head 128 维 */
export const PF_HEAD_DIM = 128;

export interface PfValues {
  d: number;
  layers: number;
  v: number;
  kv: number;
  ffn: number;
}

/** 滑块的值 → 模型配置（RMSNorm、不共享、没有偏置，和 Llama 一样）；默认值就是 Llama 3 8B */
export function pfConfig({ d: di, layers, v, kv, ffn }: PfValues): ModelConfig {
  const d = PF_D[di];
  const heads = d / PF_HEAD_DIM;
  const kvHeads = kv === 0 ? 1 : kv === 1 ? 8 : heads;
  const dFf = ffn === 0 ? 4 * d : ffn === 1 ? swigluHidden(d, 256) : swigluHidden(d, 1024, 1.3);
  return { d, layers, vocab: PF_V[v], heads, kvHeads, headDim: PF_HEAD_DIM, dFf, gated: ffn !== 0, tied: false, norm: 'rms', bias: false, qkvBias: false, positions: 0 };
}

const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';

/** 科学计数法，保留 2 位小数：46084915200 → 4.61×10¹⁰ */
export function fmtSci(x: number): string {
  const e = Math.floor(Math.log10(x));
  let m = x / 10 ** e;
  let exp = e;
  if (Number(m.toFixed(2)) >= 10) {
    m /= 10;
    exp += 1;
  }
  return `${m.toFixed(2)}×10${String(exp).split('').map((ch) => SUP[Number(ch)]).join('')}`;
}

/** 序列长度写成 1K、8K、128K；参数 t 是 log₂T（滑块的值），不是 T 本身：fmtK(13) 是 "8K" */
export const fmtK = (t: number): string => `${2 ** (t - 10)}K`;
