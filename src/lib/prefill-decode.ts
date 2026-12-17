import { kvCacheBytes } from './kv-cache';

/**
 * prefill-decode「图示」：一个 8B 级的稠密 GQA 模型在一张假设的 GPU 上，decode 一步和 prefill 一个请求各花多少时间。
 * 模型的形状照「MHA / MQA / GQA / MLA」那一页的计算题（32 层、hidden 4096、32 个 query head、8 个 KV head、head 维度 128、BF16），参数按 80 亿算；
 * GPU 是假设的：显存带宽 4 TB/s、BF16 稠密算力 600 TFLOPs/s、显存 80 GiB，不对应哪一款。示意，时间按这些数精确算出。
 * 每一部分（线性层、attention）的时间取「读写」和「计算」两者中较大的那个，再把两部分加起来；不算调度、采样和 kernel 启动的开销。
 */
export const MODEL = { params: 8e9, layers: 32, hidden: 4096, kvHeads: 8, headDim: 128, bytesPerValue: 2 } as const;
export const HW = { bandwidth: 4e12, peak: 600e12, memory: 80 * 2 ** 30 } as const;
/** 拐点：算术强度高于它时受算力限制（FLOPs / 字节） */
export const RIDGE = HW.peak / HW.bandwidth;

/** batch 滑块：log₂ B，1 到 256 */
export const PD_B = { min: 0, max: 8, initial: 4 } as const;
/** 上下文滑块：log₂ T，1K 到 128K */
export const PD_T = { min: 10, max: 17, initial: 12 } as const;

/** 权重的字节数（BF16） */
export const weightBytes = (): number => MODEL.params * MODEL.bytesPerValue;
/** batch 里 B 个请求、每个 T 个 token 的 KV cache（复用 kvCacheBytes） */
export const kvBytes = (B: number, T: number): number =>
  kvCacheBytes({ layers: MODEL.layers, kvHeads: MODEL.kvHeads, headDim: MODEL.headDim, tokens: T, batch: B, bytesPerValue: MODEL.bytesPerValue });
/** 一个 query 对 t 个 key 做 attention 的 FLOPs，所有层加起来：每层 QKᵀ 和 PV 各 2·hidden·t（32 个 query head 都要算） */
export const attnFlops = (t: number): number => 4 * MODEL.hidden * MODEL.layers * t;

export interface Part {
  /** 读写的时间（秒） */
  mem: number;
  /** 计算的时间（秒） */
  compute: number;
}
/** 一部分的时间：读写和计算取大者 */
export const partTime = (p: Part): number => Math.max(p.mem, p.compute);
export const memoryBound = (p: Part): boolean => p.mem >= p.compute;

export interface Decode {
  /** 线性层：读一遍权重；每个请求一个新 token，FLOPs 是 2 乘上参数量再乘上 B */
  linear: Part;
  /** attention：每个请求读自己的 KV（T 个 token），FLOPs 是 attnFlops(T) 乘上 B */
  attn: Part;
  /** decode 一步的时间，示意里也就是 TPOT（秒） */
  step: number;
  /** 每秒输出的 token 数 */
  throughput: number;
  kv: number;
  /** 权重加 KV 的字节数 */
  total: number;
  fits: boolean;
  /** 线性层的算术强度（FLOPs / 字节），等于 B */
  linearIntensity: number;
  /** attention 的算术强度，和 B、T 无关 */
  attnIntensity: number;
}

export function decodeStep(B: number, T: number): Decode {
  const w = weightBytes();
  const kv = kvBytes(B, T);
  const linFlops = 2 * MODEL.params * B;
  const aFlops = attnFlops(T) * B;
  const linear = { mem: w / HW.bandwidth, compute: linFlops / HW.peak };
  const attn = { mem: kv / HW.bandwidth, compute: aFlops / HW.peak };
  const step = partTime(linear) + partTime(attn);
  return { linear, attn, step, throughput: B / step, kv, total: w + kv, fits: w + kv <= HW.memory, linearIntensity: linFlops / w, attnIntensity: aFlops / kv };
}

export interface Prefill {
  /** 线性层：读一遍权重，T 个 token 一起算 */
  linear: Part;
  /** attention：写一遍这 T 个 token 的 KV；因果 mask 下第 i 个 token 看 i 个 key */
  attn: Part;
  /** 一个请求单独 prefill 的时间，示意里也就是 TTFT（秒，不算排队） */
  ttft: number;
  /** 线性层每字节权重做的 FLOPs，等于 T（只数读权重；输入、输出也算上时，T 远小于 hidden 才约等于 T） */
  linearIntensity: number;
}

export function prefillOne(T: number): Prefill {
  const w = weightBytes();
  const linFlops = 2 * MODEL.params * T;
  const linear = { mem: w / HW.bandwidth, compute: linFlops / HW.peak };
  const attn = { mem: kvBytes(1, T) / HW.bandwidth, compute: (attnFlops(1) * T * (T + 1)) / 2 / HW.peak };
  return { linear, attn, ttft: partTime(linear) + partTime(attn), linearIntensity: linFlops / w };
}

export const batchOf = (v: number): number => 2 ** v;
export const tokensOf = (v: number): number => 2 ** v;
export const fmtB = (v: number): string => String(2 ** v);
export const fmtT = (v: number): string => `${2 ** (v - 10)}K`;
export function fmtTime(s: number): string {
  if (s >= 1) return `${s.toFixed(2)} s`;
  const ms = s * 1e3;
  return ms >= 10 ? `${ms.toFixed(1)} ms` : `${ms.toFixed(2)} ms`;
}
export function fmtBytes(b: number): string {
  if (b >= 2 ** 30) return `${(b / 2 ** 30).toFixed(2)} GiB`;
  return `${Math.round(b / 2 ** 20)} MiB`;
}
export const fmtRate = (x: number): string => `${Math.round(x)}`;
export const fmtIntensity = (x: number): string => (Number.isInteger(x) ? String(x) : x.toFixed(1));

/** 几何（SVG 坐标）：左边一列行名，右边是条；decode 四根条一组、prefill 两根条一组，各按组里最长的一根归一 */
export const PX = { W: 320, H: 150, LABEL_W: 84, X0: 88, BAR_W: 226, BAR_H: 9, ROW: 16, HEAD1: 12, Y1: 20, HEAD2: 98, Y2: 106 } as const;
export const decodeRowY = (i: number): number => PX.Y1 + i * PX.ROW;
export const prefillRowY = (i: number): number => PX.Y2 + i * PX.ROW;
