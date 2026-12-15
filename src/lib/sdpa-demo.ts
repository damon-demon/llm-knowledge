import { causalSoftmax, rowStats, type AttnRow } from './attention';

/**
 * attention-basics「图示」的玩具 logits：6 个 token，第 i 行只用前 i + 1 个数（其余是未来位置，被 causal mask 遮掉）。
 * 这 21 个数的方差约为 1，代表缩放之后的 q·k / √d_k；不缩放时 logit 是它们的 √d_k 倍。
 */
export const SDPA_Z: number[][] = [
  [0.4],
  [1.1, -0.6],
  [-0.9, 1.4, 0.3],
  [0.7, -1.6, 1.2, -0.2],
  [1.8, 0.1, -1.0, 0.8, -0.5],
  [-0.3, 0.9, 1.3, -1.9, 0.5, 1.1],
];

export interface SdpaPanel {
  rows: AttnRow[];
  /** 各行最大权重的平均 */
  meanMax: number;
  /** 各行熵的平均（nat） */
  meanEntropy: number;
}

function panel(scale: number): SdpaPanel {
  const rows = causalSoftmax(SDPA_Z, scale);
  return { rows, ...rowStats(rows) };
}

/** head 维度为 dk 时：不缩放（logit = √d_k · z）和缩放（logit = z）两张 causal attention 图 */
export function sdpaDemo(dk: number): { raw: SdpaPanel; scaled: SdpaPanel } {
  if (!(dk >= 1)) throw new Error(`sdpaDemo: dk must be at least 1, got ${dk}`);
  return { raw: panel(Math.sqrt(dk)), scaled: panel(1) };
}

/** 图的几何（SVG 坐标）：宽、高、格子边长和间距、两张热力图的左上角 */
export const SX = { W: 300, H: 152, CELL: 18, GAP: 2, TOP: 30, LEFT: 18, RIGHT: 164 } as const;
/** 一张 6 × 6 热力图的边长 */
export const SX_SIZE = SDPA_Z.length * (SX.CELL + SX.GAP) - SX.GAP;
