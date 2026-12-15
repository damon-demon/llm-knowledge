import { causalSoftmax, columnMean, type AttnRow } from './attention';

/**
 * gated-attention「图示」的玩具设定（示意，不是真实模型的测量）：6 个 token 的内容 logits，第 i 行只用前 i + 1 个数。
 * 第 0 列（首 token）的内容分数不高：它本身和这些 query 没什么关系。
 */
export const GATE_LOGITS: number[][] = [
  [0.0],
  [0.2, 0.9],
  [-0.4, 0.6, 1.0],
  [0.1, 1.2, -0.3, 0.7],
  [-0.2, 0.4, 1.1, -0.5, 0.8],
  [0.3, -0.6, 0.9, 1.3, 0.2, 0.5],
];

/** 无门时模型学到的「sink 偏置」：给首 token 的 logit 额外加 b，让无事可做的 head 把权重倒过去 */
export const SINK_BIAS = 2;

/** 有门时每个 query 位置的门值 σ(x_t · w)：一半接近 0（这个 head 在这些位置基本不输出），一半打开 */
export const GATES = [0.85, 0.12, 0.64, 0.07, 0.91, 0.18];

export interface GatePanel {
  rows: AttnRow[];
  /** 第 2–6 行（第 1 行只能看自己，不计入）给首 token 的平均权重 */
  sink: number;
  /** 每行的门值；无门时为 null（相当于恒为 1） */
  gates: number[] | null;
}

/** 无门：内容 logits + 首 token 的 sink 偏置；有门：只有内容 logits，输出再乘每行的门值 */
export function gateDemo(gated: boolean): GatePanel {
  const logits = gated ? GATE_LOGITS : GATE_LOGITS.map((r) => r.map((x, j) => (j === 0 ? x + SINK_BIAS : x)));
  const rows = causalSoftmax(logits);
  return { rows, sink: columnMean(rows, 0, 1), gates: gated ? GATES : null };
}

/** 图的几何（SVG 坐标）：宽、高、格子边长和间距、热力图左上角、门值条的 x 和满格宽度 */
export const GH = { W: 196, H: 150, CELL: 18, GAP: 2, LEFT: 18, TOP: 30, BAR_X: 148, BAR_W: 40 } as const;
