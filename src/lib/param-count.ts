/**
 * 从模型配置数参数：weight-tying 的图和 params-flops 的可调图共用。
 * 和 Hugging Face 上的 safetensors 总数逐个对得上（见单元测试）；不含 GPT-2 里那种不是参数的 attention mask 缓冲区。
 */

export interface ModelConfig {
  /** hidden 维度 d */
  d: number;
  layers: number;
  vocab: number;
  heads: number;
  kvHeads: number;
  /** 每个 head 的维度，通常是 d / heads */
  headDim: number;
  /** FFN 的隐藏维度 */
  dFf: number;
  /** SwiGLU 这类门控 FFN（3 个矩阵）；否则是 2 个矩阵 */
  gated: boolean;
  /** 输出矩阵和输入嵌入共享（weight tying） */
  tied: boolean;
  /** 'ln' 是带 β 的 LayerNorm（每个 2d 个参数），'rms' 是 RMSNorm（d 个） */
  norm: 'ln' | 'rms';
  /** 所有线性层都带偏置（GPT-2） */
  bias: boolean;
  /** 只有 Q、K、V 投影带偏置（Qwen2.5） */
  qkvBias: boolean;
  /** 学出来的绝对位置嵌入有几个位置（GPT-2 是 1024）；用 RoPE 的模型是 0 */
  positions: number;
}

export interface ParamCount {
  /** token 嵌入（加上位置嵌入） */
  embed: number;
  /** 所有层的 attention：Q、K、V、O 投影（含偏置） */
  attn: number;
  /** 所有层的 FFN（含偏置） */
  ffn: number;
  /** 所有 norm 的 γ（和 β），包括最后一个 */
  norm: number;
  /** 输出矩阵 W_U；共享时是 0 */
  head: number;
  total: number;
}

/** 一层 attention 的参数：Q 和 O 是 d × (heads·headDim)，K、V 各是 d × (kvHeads·headDim) */
export function attnParamsPerLayer(c: ModelConfig): number {
  const q = c.heads * c.headDim;
  const kv = c.kvHeads * c.headDim;
  const weights = 2 * c.d * q + 2 * c.d * kv;
  const bias = c.bias ? q + 2 * kv + c.d : c.qkvBias ? q + 2 * kv : 0;
  return weights + bias;
}

/** 一层 FFN 的参数：门控是 3 个 d × dFf 的矩阵，否则 2 个 */
export function ffnParamsPerLayer(c: ModelConfig): number {
  const mats = c.gated ? 3 : 2;
  const bias = c.bias ? (mats - 1) * c.dFf + c.d : 0;
  return mats * c.d * c.dFf + bias;
}

export function countParams(c: ModelConfig): ParamCount {
  const normOne = c.norm === 'ln' ? 2 * c.d : c.d;
  const embed = c.vocab * c.d + c.positions * c.d;
  const attn = c.layers * attnParamsPerLayer(c);
  const ffn = c.layers * ffnParamsPerLayer(c);
  const norm = (2 * c.layers + 1) * normOne;
  const head = c.tied ? 0 : c.vocab * c.d;
  return { embed, attn, ffn, norm, head, total: embed + attn + ffn + norm + head };
}

/** 嵌入矩阵（共享时一个，不共享时两个）占总参数的比例 */
export function embedShare(c: ModelConfig): number {
  const p = countParams(c);
  return (c.vocab * c.d * (c.tied ? 1 : 2)) / p.total;
}

/** 公开模型的配置（来自各自 Hugging Face 仓库的 config.json） */
export const LLAMA2_7B: ModelConfig = { d: 4096, layers: 32, vocab: 32000, heads: 32, kvHeads: 32, headDim: 128, dFf: 11008, gated: true, tied: false, norm: 'rms', bias: false, qkvBias: false, positions: 0 };
export const LLAMA3_8B: ModelConfig = { d: 4096, layers: 32, vocab: 128256, heads: 32, kvHeads: 8, headDim: 128, dFf: 14336, gated: true, tied: false, norm: 'rms', bias: false, qkvBias: false, positions: 0 };
export const LLAMA32_1B: ModelConfig = { d: 2048, layers: 16, vocab: 128256, heads: 32, kvHeads: 8, headDim: 64, dFf: 8192, gated: true, tied: true, norm: 'rms', bias: false, qkvBias: false, positions: 0 };
export const QWEN25_05B: ModelConfig = { d: 896, layers: 24, vocab: 151936, heads: 14, kvHeads: 2, headDim: 64, dFf: 4864, gated: true, tied: true, norm: 'rms', bias: false, qkvBias: true, positions: 0 };
export const GPT2: ModelConfig = { d: 768, layers: 12, vocab: 50257, heads: 12, kvHeads: 12, headDim: 64, dFf: 3072, gated: false, tied: true, norm: 'ln', bias: true, qkvBias: false, positions: 1024 };
export const GPT2_MEDIUM: ModelConfig = { ...GPT2, d: 1024, layers: 24, heads: 16, kvHeads: 16, dFf: 4096 };

/** 参数个数写成「亿」，保留 2 位小数：1,235,814,400 → 12.36 亿 */
export const fmtYi = (n: number): string => `${(n / 1e8).toFixed(2)} 亿`;

/** 比例写成百分数，保留 1 位小数 */
export const pct1 = (x: number): string => `${(x * 100).toFixed(1)}%`;
