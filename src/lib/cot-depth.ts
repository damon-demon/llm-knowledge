/**
 * chain-of-thought「图示」：同一个 L 层的 Transformer 回答「23×17=」。
 * 直接回答：答案 token 只能在最后一个位置的 L 层里算出来，答案之前最长的串行路径是 L 层。
 * CoT：先写出 230、161 两个中间 token，每个写出来的 token 又作为下一个位置的输入，答案之前最长的串行路径是 L×(T+1) 层。
 * 示意：只数前向一层一层的串行步数，不模拟模型真的怎么算；答案按一个 token 算。
 */

export type CotKind = 'direct' | 'cot';

/** 图里的层数 L */
export const LAYERS = 4;
export const PROMPT = ['23×', '17='];
/** CoT 写出的中间 token（T = 2 个） */
export const THOUGHTS = ['230', '161'];
export const ANSWER = '391';

export interface CotColumn {
  /** 这个位置的输入 token */
  input: string;
  /** 这个位置最上面一层生成的 token；null 表示这里不生成（还在读题目） */
  output: string | null;
  /** 这一列的 L 层在不在答案之前最长的串行路径上 */
  onPath: boolean;
}

/** 每个位置一列：直接回答只有题目的两列；CoT 再接上写回来的两个中间 token */
export function cotColumns(kind: CotKind): CotColumn[] {
  const inputs = kind === 'direct' ? PROMPT : [...PROMPT, ...THOUGHTS];
  const outputs = kind === 'direct' ? [ANSWER] : [...THOUGHTS, ANSWER];
  const first = inputs.length - outputs.length;
  return inputs.map((input, i) => ({ input, output: i >= first ? outputs[i - first] : null, onPath: i >= first }));
}

/** 生成的 token 数：中间 token T 个加上答案 1 个 */
export const generatedTokens = (kind: CotKind): number => (kind === 'direct' ? 1 : THOUGHTS.length + 1);

/** 答案之前最长的串行路径经过几层：生成的每个 token 都要等上一个写回、再走完 L 层 */
export const serialDepth = (layers: number, generated: number): number => layers * generated;

/** 生成 tokens 个 token 的前向 FLOPs，每个 token 约 2N（N 是参数量，不算注意力） */
export const decodeFlops = (params: number, tokens: number): number => 2 * params * tokens;

/** 面板的几何（SVG 坐标，y 向下）：每列 L 个方块，上面是这一列生成的 token，下面是输入 token */
export const COT = {
  COL_W: 44,
  GAP: 18,
  CELL_H: 13,
  CELL_GAP: 4,
  OUT_Y: 10,
  TOP: 24,
  /** 写回箭头离 token 文字中心的水平距离 */
  PAD: 13,
} as const;
export const COT_COLS = PROMPT.length + THOUGHTS.length;
export const COT_W = COT_COLS * COT.COL_W + (COT_COLS - 1) * COT.GAP;
export const COT_BOTTOM = COT.TOP + LAYERS * COT.CELL_H + (LAYERS - 1) * COT.CELL_GAP;
export const COT_IN_Y = COT_BOTTOM + 14;
export const COT_H = COT_IN_Y + 10;

/** 第 i 列的左边 x */
export const colX = (i: number): number => i * (COT.COL_W + COT.GAP);
/** 第 j 层（0 是最下面一层）方块的顶边 y */
export const cellY = (j: number): number => COT.TOP + (LAYERS - 1 - j) * (COT.CELL_H + COT.CELL_GAP);

/** 把第 i 列生成的 token 写回第 i+1 列输入的折线：从输出往右、在两列之间的空隙里往下、再往右到输入 */
export function writeBackPath(i: number): { d: string; end: { x: number; y: number }; from: { x: number; y: number } } {
  const x0 = colX(i) + COT.COL_W / 2 + COT.PAD;
  const mid = colX(i) + COT.COL_W + COT.GAP / 2;
  const x1 = colX(i + 1) + COT.COL_W / 2 - COT.PAD;
  return { d: `M ${x0} ${COT.OUT_Y} H ${mid} V ${COT_IN_Y}`, from: { x: mid, y: COT_IN_Y }, end: { x: x1, y: COT_IN_Y } };
}
