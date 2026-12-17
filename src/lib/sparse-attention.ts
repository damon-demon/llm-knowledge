/**
 * sparse-attention「图示」：16 个 token 的因果 attention，三种可训练稀疏 attention 各让第 i 个 query 读哪些 key（行是 query，列是 key，从 0 起；j > i 看不见）。
 * 三个面板用同一组玩具打分 relevance(i, j) = SP_IMP[j] + recency(i − j)：key 0 是开头的 token，key 9 是一个孤立的高分 token（needle），其余是背景，
 * 再加上「越近越相关」的一点点。块长 4，一共 4 块。
 * NSA：三个分支。压缩分支把每个完整的块压成一个摘要粗读（紫色）；选择分支读 n = 2 块（当前块必选，另按块的打分选 1 块）；滑动窗口读最近 4 个 token。
 * MoBA：选 k = 2 块（当前块必选、算在 k 里，另按 q 和块内 key 均值的内积选 1 块），块里的 key 全读。
 * DSA：lightning indexer 给每个看得见的 token 打分，每个 query 选 k = 4 个 token（不足 4 个时全选）。
 * 和 solutions/architectures/sparse_attention.py 的 block_topk_mask（MoBA，k = 2）、token_topk_mask（DSA，k = 4）用同一组打分，选出的格子一样。
 * 示意：打分是随手取的，块长、k、窗口都按 16 个 token 取得很小（论文里 NSA 的选择块长 64、窗口 512，DSA 选 2048 个 token）。
 */

export type SpKind = 'nsa' | 'moba' | 'dsa';
export const SP_KINDS: readonly SpKind[] = ['nsa', 'moba', 'dsa'];

/** token 数、块长、选几块（含当前块）、NSA 的窗口、DSA 选几个 token */
export const SP_T = 16;
export const SP_B = 4;
export const SP_TOPK_BLOCKS = 2;
export const SP_WINDOW = 4;
export const SP_TOPK_TOKENS = 4;
/** 完整的因果 attention 要读的对数 */
export const SP_FULL = (SP_T * (SP_T + 1)) / 2;

/** 每个 key 自己的打分（示意）：key 0 是开头的 token，key 9 是孤立的高分 token，第 1 块整体中等 */
export const SP_IMP: readonly number[] = [0.7, 0.12, 0.08, 0.05, 0.4, 0.33, 0.45, 0.3, 0.04, 0.9, 0.06, 0.1, 0.2, 0.11, 0.25, 0.09];

/** 越近越相关：自己加 0.55，前一个加 0.32，再往前不加 */
export function recency(d: number): number {
  if (d === 0) return 0.55;
  if (d === 1) return 0.32;
  return 0;
}

/** 第 i 个 query 对第 j 个 key 的打分（只对 j ≤ i 有意义） */
export function relevance(i: number, j: number): number {
  return SP_IMP[j] + recency(i - j);
}

/** 第 b 块对第 i 个 query 的打分：块里 4 个 key 打分的平均（MoBA 的 q 和块内 key 均值的内积；NSA 压缩分支的打分在玩具里排序相同） */
export function blockScore(i: number, b: number): number {
  let s = 0;
  for (let j = b * SP_B; j < (b + 1) * SP_B; j++) s += relevance(i, j);
  return s / SP_B;
}

/** 第 i 个 query 选中的块（从小到大）：当前块必选，再从当前块之前的块里按打分选 SP_TOPK_BLOCKS − 1 块；未来的块不选 */
export function selectedBlocks(i: number): number[] {
  const cur = Math.floor(i / SP_B);
  const history = Array.from({ length: cur }, (_, b) => b).sort((a, b) => blockScore(i, b) - blockScore(i, a));
  return [cur, ...history.slice(0, SP_TOPK_BLOCKS - 1)].sort((a, b) => a - b);
}

/** 第 i 个 query 选中的 token（从小到大）：看得见的 i + 1 个里打分最高的 SP_TOPK_TOKENS 个，不足时全选 */
export function selectedTokens(i: number): number[] {
  const visible = Array.from({ length: i + 1 }, (_, j) => j).sort((a, b) => relevance(i, b) - relevance(i, a));
  return visible.slice(0, SP_TOPK_TOKENS).sort((a, b) => a - b);
}

/** 一个格子怎么读：win 滑动窗口、block 选中的块、cmp 只经过压缩分支的块摘要、token 选中的 token、skip 不读、future 看不见 */
export type SpCell = 'future' | 'win' | 'block' | 'cmp' | 'token' | 'skip';

export function cellOf(kind: SpKind, i: number, j: number): SpCell {
  if (j > i) return 'future';
  if (kind === 'dsa') return selectedTokens(i).includes(j) ? 'token' : 'skip';
  const inBlock = selectedBlocks(i).includes(Math.floor(j / SP_B));
  if (kind === 'moba') return inBlock ? 'block' : 'skip';
  if (i - j < SP_WINDOW) return 'win';
  return inBlock ? 'block' : 'cmp';
}

/** 16 × 16 里某一类格子的个数 */
export function countCells(kind: SpKind, c: SpCell): number {
  let n = 0;
  for (let i = 0; i < SP_T; i++) for (let j = 0; j < SP_T; j++) if (cellOf(kind, i, j) === c) n += 1;
  return n;
}

/** 逐个读的 (query, key) 对：NSA 是窗口加选中的块，MoBA 是选中的块，DSA 是选中的 token */
export function finePairs(kind: SpKind): number {
  if (kind === 'nsa') return countCells('nsa', 'win') + countCells('nsa', 'block');
  return countCells(kind, kind === 'moba' ? 'block' : 'token');
}

/**
 * 为了选，要先打多少分：NSA 的压缩分支给每个完整的块算一个摘要的打分（第 i 个 query 有 ⌊(i + 1)/4⌋ 个）；
 * MoBA 给当前块之前的每一块打分（当前块必选，不用打分）；DSA 的 indexer 给看得见的每个 token 打分。
 */
export function scoreCount(kind: SpKind): number {
  let n = 0;
  for (let i = 0; i < SP_T; i++) {
    if (kind === 'nsa') n += Math.floor((i + 1) / SP_B);
    else if (kind === 'moba') n += Math.floor(i / SP_B);
    else n += i + 1;
  }
  return n;
}

/** 读数里「打分」那一行 */
export function scoreText(kind: SpKind): string {
  if (kind === 'nsa') return `打分 ${scoreCount('nsa')} 个块摘要`;
  if (kind === 'moba') return `打分 ${scoreCount('moba')} 个块`;
  return `indexer 打分 ${scoreCount('dsa')} 对`;
}

/** 几何（SVG 坐标）：最上面一行是每个 key 自己的打分，下面是 16 × 16 的格子；块与块之间多空 2 */
export const SP = {
  W: 150,
  X0: 8,
  IMP_Y: 2,
  CELL: 7,
  GAP: 1,
  BGAP: 3,
  Y0: 13,
  H: 150,
} as const;
const STEP = SP.CELL + SP.GAP;
export const spX = (j: number): number => SP.X0 + j * STEP + Math.floor(j / SP_B) * (SP.BGAP - SP.GAP);
export const spY = (i: number): number => SP.Y0 + i * STEP + Math.floor(i / SP_B) * (SP.BGAP - SP.GAP);
/** 格子的边长（16 格、15 个空隙，其中 3 个是块间的） */
export const SP_GRID = spX(SP_T - 1) + SP.CELL - SP.X0;
