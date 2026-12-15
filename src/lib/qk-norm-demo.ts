import { entropy, softmax } from './attention';

/** qk-norm「图示」的玩具设定：head 维度 d = 64，一个 query 和 8 个 key */
export const QK_D = 64;

/** 8 个 key 和 query 的夹角余弦 cos θ_j（高维里随机方向的余弦一般在 ±1/√d ≈ ±0.125 附近） */
export const QK_COS = [0.04, 0.3, -0.15, 0.1, -0.22, 0.18, -0.02, -0.08];

/** 标准 attention：logit_j = ‖q‖‖k‖ cos θ_j / √d */
export function plainLogits(normProduct: number): number[] {
  return QK_COS.map((c) => (normProduct * c) / Math.sqrt(QK_D));
}

/** QK-norm（不带可学习 scale 的 RMSNorm）：‖q‖ = ‖k‖ = √d，logit_j = √d · cos θ_j，和 ‖q‖‖k‖ 无关 */
export function qkNormLogits(): number[] {
  return QK_COS.map((c) => Math.sqrt(QK_D) * c);
}

export interface QkRow {
  weights: number[];
  /** softmax 的熵（nat），上限 ln 8 ≈ 2.079 */
  entropy: number;
  max: number;
  maxLogit: number;
}

function row(logits: number[]): QkRow {
  const weights = softmax(logits);
  return { weights, entropy: entropy(weights), max: Math.max(...weights), maxLogit: Math.max(...logits) };
}

/** ‖q‖·‖k‖ = normProduct 时，标准 attention 和 QK-norm 的权重分布 */
export function qkDemo(normProduct: number): { plain: QkRow; normed: QkRow } {
  if (!(normProduct > 0)) throw new Error(`qkDemo: normProduct must be positive, got ${normProduct}`);
  return { plain: row(plainLogits(normProduct)), normed: row(qkNormLogits()) };
}

/** 图的几何（SVG 坐标）：宽、高、柱子的起点 x、间距、宽度、满格高度、两行柱子的底边 y */
export const QX = { W: 300, H: 148, X0: 58, STEP: 30, BAR: 18, MAXH: 46, BASE1: 58, BASE2: 128 } as const;
