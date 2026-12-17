import { kvCacheBytes } from './kv-cache';

/**
 * hybrid-architectures「图示」：24 层的玩具模型，另一种层（线性层或 SWA 层）和 full attention 层按 r : 1 交替，解码时要存多少。
 * full attention 层的 KV 随上下文长度 T 增长；SWA 层只存最近 W 个 token，取 min(W, T)；线性层的状态大小和 T 无关。
 * 示意：模型的形状是随手取的，不对应哪个模型；显存按这些数精确算出。
 */
export const HY_LAYERS = 24;
/** 配比滑块的 6 档：另一种层 : full attention 层；null 是没有 full attention 层 */
export const RATIOS: readonly (number | null)[] = [0, 1, 3, 5, 7, null];
export const HY_R = { min: 0, max: RATIOS.length - 1, initial: 2 } as const;
/** 上下文长度滑块：log₂ T，4K 到 1M */
export const HY_T = { min: 12, max: 20, initial: 17 } as const;
export type HybridMode = 'linear' | 'swa';
export const HY_MODES: readonly HybridMode[] = ['linear', 'swa'];
/** SWA 的窗口 */
export const WINDOW = 4096;
/** full attention 和 SWA 层的 KV：GQA 8 个 KV head，head 维度 128，BF16，batch 1（每层每个 token 4 KiB） */
export const KV = { kvHeads: 8, headDim: 128, bytesPerValue: 2, batch: 1 } as const;
/** 线性层每层的状态：16 个 head，每个 d_v × d_k = 128 × 128（四页的状态都记作 d_v × d_k），FP32（1 MiB） */
export const STATE = { heads: 16, dk: 128, dv: 128, bytes: 4 } as const;

export type LayerKind = 'full' | 'linear' | 'swa';

/** 每一层是什么：每 r + 1 层一组，full attention 放在每组的最后一层 */
export function layerKinds(r: number | null, mode: HybridMode): LayerKind[] {
  const other: LayerKind = mode === 'linear' ? 'linear' : 'swa';
  return Array.from({ length: HY_LAYERS }, (_, l) => (r !== null && (l + 1) % (r + 1) === 0 ? 'full' : other));
}

export const stateBytes = (): number => STATE.heads * STATE.dk * STATE.dv * STATE.bytes;

/** 一层解码时存的字节数 */
export function layerBytes(kind: LayerKind, T: number): number {
  if (kind === 'linear') return stateBytes();
  return kvCacheBytes({ layers: 1, ...KV, tokens: kind === 'swa' ? Math.min(WINDOW, T) : T });
}

export interface Memory {
  nFull: number;
  nOther: number;
  /** full attention 层的 KV */
  full: number;
  /** SWA 层的 KV */
  swa: number;
  /** 线性层的状态（不是 KV cache） */
  linear: number;
  /** KV cache = full + swa */
  kv: number;
  /** 24 层都是 full attention 时的 KV cache */
  baseline: number;
}

export function decodeMemory(r: number | null, mode: HybridMode, T: number): Memory {
  const kinds = layerKinds(r, mode);
  const sum = (k: LayerKind) => kinds.filter((x) => x === k).reduce((s, x) => s + layerBytes(x, T), 0);
  const full = sum('full');
  const swa = sum('swa');
  const nFull = kinds.filter((k) => k === 'full').length;
  return { nFull, nOther: HY_LAYERS - nFull, full, swa, linear: sum('linear'), kv: full + swa, baseline: kvCacheBytes({ layers: HY_LAYERS, ...KV, tokens: T }) };
}

/** KV cache 比全 full attention 少的比例；线性混合时就是 r / (r + 1) */
export const kvSaving = (m: Memory): number => 1 - m.kv / m.baseline;

export const tokensOf = (v: number): number => 2 ** v;
export const fmtT = (v: number): string => (v >= 20 ? `${2 ** (v - 20)}M` : `${2 ** (v - 10)}K`);
export const fmtRatio = (i: number): string => {
  const r = RATIOS[i];
  return r === null ? '没有 full' : `${r} : 1`;
};
export const fmtMode = (i: number): string => (HY_MODES[i] === 'linear' ? '线性层' : 'SWA 层');
export function fmtBytes(b: number): string {
  if (b >= 2 ** 30) return `${(b / 2 ** 30).toFixed(2)} GiB`;
  const m = b / 2 ** 20;
  return `${Number.isInteger(m) ? m : m.toFixed(1)} MiB`;
}
export const fmtPct = (x: number): string => `${(100 * x).toFixed(1)}%`;

/** 几何（SVG 坐标）：上面一行 24 个层块，下面两根条（全 full attention 的 KV cache 和这一组设置的 KV cache，长度按前者归一） */
export const HX = { W: 320, H: 108, X0: 5, Y0: 14, CELL: 11, GAP: 2, LAYER_H: 24, BAR_W: 310, BAR_H: 10, BAR1_Y: 61, BAR2_Y: 93 } as const;
export const layerX = (l: number): number => HX.X0 + l * (HX.CELL + HX.GAP);
export const STRIP_W = HY_LAYERS * (HX.CELL + HX.GAP) - HX.GAP;
