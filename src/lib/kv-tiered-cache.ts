/**
 * kv-tiered-cache「图示」：一段已经算过的前缀，KV 存在显存之外的一层里；再来的请求是把它读回显存，还是重新 prefill？（示意）
 * 重算的时间照 prefill-decode 的模型和假设的 GPU（4 TB/s、600 TFLOPs/s）：线性层和 attention 各取读写和计算的较大者；
 * 读回的时间 = 前缀的 token 数 × 每个 token 的 KV 字节数 ÷ 这一层到显存的带宽。三种带宽都是假设的。
 */
import { attnFlops, HW, MODEL, weightBytes } from './prefill-decode';

export interface KtLink {
  key: 'host' | 'rdma' | 'disk';
  label: string;
  /** 字节 / 秒 */
  bw: number;
}
export const KT_LINKS: readonly KtLink[] = [
  { key: 'host', label: '主机内存（PCIe）', bw: 32e9 },
  { key: 'rdma', label: '别的机器（RDMA）', bw: 12.5e9 },
  { key: 'disk', label: '本地固态硬盘', bw: 4e9 },
];

export interface KtModel {
  key: 'gqa' | 'mha';
  label: string;
  kvHeads: number;
}
export const KT_MODELS: readonly KtModel[] = [
  { key: 'gqa', label: 'GQA，8 个 KV head', kvHeads: 8 },
  { key: 'mha', label: 'MHA，32 个 KV head', kvHeads: 32 },
];

/** 每个 token 的 KV 字节数：K、V 两份 × 层数 × KV head 数 × head 维度 × 每个数的字节数 */
export const kvPerToken = (m: KtModel): number => 2 * MODEL.layers * m.kvHeads * MODEL.headDim * MODEL.bytesPerValue;

/** 把 T 个 token 的 KV 从这一层读回显存（秒） */
export const loadTime = (T: number, link: KtLink, m: KtModel): number => (T * kvPerToken(m)) / link.bw;

/** 重新 prefill 这 T 个 token（秒）：和 prefill-decode 的 prefillOne 一样，只是 KV 的字节数按这个模型算 */
export function recomputeTime(T: number, m: KtModel): number {
  const linear = Math.max(weightBytes() / HW.bandwidth, (2 * MODEL.params * T) / HW.peak);
  const attn = Math.max((T * kvPerToken(m)) / HW.bandwidth, (attnFlops(1) * T * (T + 1)) / 2 / HW.peak);
  return linear + attn;
}

/**
 * 读回和重算一样快的前缀长度（token 数，可以不是整数）；读回每个 token 都比重算的线性层快时没有交点，返回 null。
 * 前缀超过几百个 token 时两部分都受算力限制：T·m/B = 2PT/F + a·T(T+1)/(2F)，解出 T = 2F(m/B − 2P/F)/a − 1。
 */
export function crossover(link: KtLink, m: KtModel): number | null {
  const perToken = kvPerToken(m) / link.bw - (2 * MODEL.params) / HW.peak;
  if (perToken <= 0) return null;
  return (2 * HW.peak * perToken) / attnFlops(1) - 1;
}

/** 滑块：前缀长度 1K 到 128K（2 的幂）、三种带宽、两种模型 */
export const KT_T = { min: 10, max: 17, initial: 14 } as const;
export const KT_L = { min: 0, max: 2, initial: 2 } as const;
export const KT_M = { min: 0, max: 1, initial: 0 } as const;

/** 读数里的 token 数：1024 的整数倍写成 16K，否则保留一位小数 */
export const fmtTokens = (T: number): string => (T % 1024 === 0 ? `${T / 1024}K` : `${(T / 1024).toFixed(1)}K`);
/** 读数里的时间：不到 1 秒写毫秒（一位小数），否则写秒（两位小数） */
export const fmtDur = (s: number): string => (s >= 1 ? `${s.toFixed(2)} 秒` : `${(s * 1e3).toFixed(1)} 毫秒`);

/** 几何（viewBox 300 × 168）：横轴 log₂ T 从 10 到 17，纵轴 log₁₀ 秒从 −3（1 毫秒）到 2（100 秒）；Y0 是横轴所在的 y，Y1 是图的顶；X1 右边留 14，放得下居中的「128K」 */
export const KT = { W: 300, H: 168, X0: 46, X1: 286, Y0: 140, Y1: 8, LOG_T0: 10, LOG_T1: 17, LOG_S0: -3, LOG_S1: 2 } as const;
export const ktX = (T: number): number => KT.X0 + ((Math.log2(T) - KT.LOG_T0) / (KT.LOG_T1 - KT.LOG_T0)) * (KT.X1 - KT.X0);
export const ktY = (s: number): number => KT.Y0 - ((Math.log10(s) - KT.LOG_S0) / (KT.LOG_S1 - KT.LOG_S0)) * (KT.Y0 - KT.Y1);
export const KT_X_TICKS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];
export const KT_Y_TICKS = [0.001, 0.01, 0.1, 1, 10, 100];
/** 一条曲线：横轴上取 57 个点（log₂ T 每步 1/8） */
export function ktPath(f: (T: number) => number): string {
  const pts: string[] = [];
  for (let i = 0; i <= 56; i++) {
    const T = 2 ** (KT.LOG_T0 + i / 8);
    pts.push(`${i === 0 ? 'M' : 'L'}${ktX(T).toFixed(2)},${ktY(f(T)).toFixed(2)}`);
  }
  return pts.join(' ');
}
