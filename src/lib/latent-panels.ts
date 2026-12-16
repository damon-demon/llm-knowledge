/**
 * latent-reasoning「图示」：中间结果写回去的三种方式。
 * CoT：每个位置的最后一层采样出一个 token，嵌入后作为下一个位置的输入，序列每步多一个位置。
 * 连续思维（`Coconut`）：不采样，最后一层的隐状态直接作为下一个位置的输入，序列同样每步多一个位置。
 * 循环深度：同一个位置上把同一个循环块重复走 r 遍，序列长度不变，多出来的是深度。
 * 示意：只画写回的路径，不模拟模型真的怎么算；两种按位置展开的面板都写回 2 次，循环面板走 3 遍。
 */

export type LatentKind = 'cot' | 'continuous' | 'loop';
export const LATENT_KINDS: readonly LatentKind[] = ['cot', 'continuous', 'loop'];

/** 按位置展开的两种面板写回几次（中间结果的个数） */
export const THOUGHTS = 2;
/** 循环面板里循环块走几遍 */
export const LOOPS = 3;

export interface LatentColumn {
  /** 这个位置的输入：题目、写回的 token，或写回的隐状态 */
  input: { kind: 'prompt' | 'token' | 'vector'; text: string };
  /** 这个位置最后一层写出的东西：中间 token、隐状态，或最后的答案 */
  output: { kind: 'token' | 'vector' | 'answer'; text: string };
}

const SUB = ['₁', '₂', '₃', '₄'];

/** 按位置展开的面板：第 0 列读题目，之后每一列读上一列写回的中间结果；最后一列写出答案 */
export function latentColumns(kind: Exclude<LatentKind, 'loop'>): LatentColumn[] {
  const mid = kind === 'cot' ? 'token' : 'vector';
  const name = (i: number) => (kind === 'cot' ? `t${SUB[i]}` : `h${SUB[i]}`);
  return Array.from({ length: THOUGHTS + 1 }, (_, i) => ({
    input: i === 0 ? { kind: 'prompt', text: '题' } : { kind: mid, text: name(i - 1) },
    output: i === THOUGHTS ? { kind: 'answer', text: '答' } : { kind: mid, text: name(i) },
  }));
}

/** 题目之后序列多出几个位置：按位置展开的写回几次就多几个，循环深度不变 */
export const extraPositions = (kind: LatentKind): number => (kind === 'loop' ? 0 : THOUGHTS);

/** 循环面板从下到上的块：前段、r 遍循环块、后段 */
export function loopBlocks(r: number): { role: 'prelude' | 'recur' | 'coda'; label: string }[] {
  if (!Number.isInteger(r) || r < 1) throw new Error(`r = ${r} 要是正整数`);
  return [
    { role: 'prelude', label: '前段' },
    ...Array.from({ length: r }, () => ({ role: 'recur' as const, label: '循环块' })),
    { role: 'coda', label: '后段' },
  ];
}

/** 循环深度的串行块数：前段、后段各一块，加上 r 遍循环块 */
export const loopDepth = (prelude: number, recur: number, coda: number, r: number): number => prelude + r * recur + coda;

/** 面板的几何（SVG 坐标，y 向下）：上面是写出的东西，中间是 L 层的方块，下面是输入 */
export const LAT = {
  W: 150,
  COL_W: 30,
  GAP: 30,
  OUT_Y: 9,
  TOP: 22,
  BLOCK_H: 58,
  /** 隐状态的小向量：4 格 */
  VEC_W: 22,
  VEC_H: 8,
  /** 写回箭头离文字或向量中心的水平距离 */
  PAD: 12,
  /** 循环面板：一列，块之间的空隙、括号离块的距离 */
  LOOP_W: 52,
  LOOP_GAP: 2,
  BRACKET: 6,
} as const;
export const LAT_BOTTOM = LAT.TOP + LAT.BLOCK_H;
export const LAT_IN_Y = LAT_BOTTOM + 13;
export const LAT_H = LAT_IN_Y + 10;

/** 第 i 列的左边 x */
export const latX = (i: number): number => i * (LAT.COL_W + LAT.GAP);

/** 把第 i 列写出的东西写回第 i+1 列输入的折线：从输出往右、在两列之间的空隙里往下、再往右到输入 */
export function feedPath(i: number): { d: string; from: { x: number; y: number }; end: { x: number; y: number } } {
  const x0 = latX(i) + LAT.COL_W / 2 + LAT.PAD;
  const mid = latX(i) + LAT.COL_W + LAT.GAP / 2;
  const x1 = latX(i + 1) + LAT.COL_W / 2 - LAT.PAD;
  return { d: `M ${x0} ${LAT.OUT_Y} H ${mid} V ${LAT_IN_Y}`, from: { x: mid, y: LAT_IN_Y }, end: { x: x1, y: LAT_IN_Y } };
}

/** 循环面板那一列的左边 x（居中） */
export const LOOP_X = (LAT.W - LAT.LOOP_W) / 2;
/** 循环面板从下往上第 j 块的顶边 y 和高度：r + 2 块等分 L 层方块的高度 */
export function loopBlockY(j: number, r: number): { y: number; h: number } {
  const n = r + 2;
  const h = (LAT.BLOCK_H - (n - 1) * LAT.LOOP_GAP) / n;
  return { y: LAT_BOTTOM - (j + 1) * h - j * LAT.LOOP_GAP, h };
}
