/**
 * deltanet-family「图示」：同一个「覆盖写」玩具，四种写入规则各留下什么状态。
 * key 是 3 维的单位向量 k₁、k₂、k₃，value 是 4 维的单位向量 v₁、v₂、v₃、v₁′；依次写 k₁→v₁、k₂→v₂、k₃→v₃，再写 k₁→v₁′，β 都是 1。
 * 状态 S 是 4 × 3（d_v × d_k，和「线性 attention」那一页一样），第 j 列就是读 k_j 得到的值 S k_j。
 * 只有最后一步带门：Gated DeltaNet 的标量门 α = 0.5，KDA 的通道门 α = (1, 1, 0.25)。
 * 和 solutions/architectures/deltanet_family.py 的四个单步函数一一对应。示意：门的数是随手取的，状态按规则精确算出。
 */

export type DeltaKind = 'linear' | 'delta' | 'gated' | 'kda';
export const DN_KINDS: readonly DeltaKind[] = ['linear', 'delta', 'gated', 'kda'];
export const DK = 3;
export const DV = 4;

/** 写入的顺序：key 的下标和 value 的下标（value 的第 4 个是 v₁′） */
export const WRITES: readonly { k: number; v: number }[] = [
  { k: 0, v: 0 },
  { k: 1, v: 1 },
  { k: 2, v: 2 },
  { k: 0, v: 3 },
];
export const GATE_SCALAR = 0.5;
export const GATE_CHANNEL: readonly number[] = [1, 1, 0.25];
export const KEY_LABELS = ['k₁', 'k₂', 'k₃'];
export const VALUE_LABELS = ['v₁', 'v₂', 'v₃', 'v₁′'];

export type Mat = number[][];
const zeros = (): Mat => Array.from({ length: DV }, () => Array<number>(DK).fill(0));
const unit = (n: number, i: number): number[] => Array.from({ length: n }, (_, j) => (j === i ? 1 : 0));

/** S k */
export function read(S: Mat, k: readonly number[]): number[] {
  return S.map((row) => row.reduce((s, x, j) => s + x * k[j], 0));
}

/** delta rule：S − β (S k − v) kᵀ */
export function deltaStep(S: Mat, k: readonly number[], v: readonly number[], beta: number): Mat {
  const err = read(S, k).map((x, i) => x - v[i]);
  return S.map((row, i) => row.map((x, j) => x - beta * err[i] * k[j]));
}

/**
 * 一步更新。linear 只往上加，不用 β 和门；delta 先擦后写；gated 先把整个状态乘上一个数 gate 再做 delta；
 * kda 的 gate 是每个 key 通道一个数，乘在状态的列上（S Diag(α)）。
 */
export function step(kind: DeltaKind, S: Mat, k: readonly number[], v: readonly number[], beta = 1, gate: number | readonly number[] = 1): Mat {
  if (kind === 'linear') return S.map((row, i) => row.map((x, j) => x + v[i] * k[j]));
  const g = (j: number): number => (typeof gate === 'number' ? gate : gate[j]);
  const decayed = kind === 'delta' ? S : S.map((row) => row.map((x, j) => x * g(j)));
  return deltaStep(decayed, k, v, beta);
}

/** 四次写入以后的状态：β 都是 1，只有最后一步带门 */
export function deltaState(kind: DeltaKind): Mat {
  let S = zeros();
  WRITES.forEach((w, t) => {
    const last = t === WRITES.length - 1;
    const gate = !last ? 1 : kind === 'kda' ? GATE_CHANNEL : GATE_SCALAR;
    S = step(kind, S, unit(DK, w.k), unit(DV, w.v), 1, gate);
  });
  return S;
}

/** 把一个 value 向量写成 v₁、v₂、v₃、v₁′ 的组合，系数是 1 时省掉 */
export function combo(col: readonly number[]): string {
  const terms = col.flatMap((c, i) => (Math.abs(c) < 1e-12 ? [] : [`${Math.abs(c - 1) < 1e-12 ? '' : `${Number(c.toFixed(3))} `}${VALUE_LABELS[i]}`]));
  return terms.length ? terms.join(' + ') : '0';
}

/** 读 k₁、k₂、k₃ 各得到什么 */
export function readouts(kind: DeltaKind): string[] {
  const S = deltaState(kind);
  return KEY_LABELS.map((_, j) => combo(read(S, unit(DK, j))));
}

/** 第 j 列（和读 k_j 那一行）的联动 key：第 1 列是被覆盖的 k₁；Gated DeltaNet 衰减了 k₂、k₃，KDA 只衰减了 k₃ */
export function columnHl(kind: DeltaKind, j: number): string | undefined {
  if (j === 0) return 'erase';
  if (kind === 'gated') return 'decay';
  if (kind === 'kda' && GATE_CHANNEL[j] < 1) return 'channel';
  return undefined;
}

/** 几何（SVG 坐标）：4 行 × 3 列的格子，左边是 value 的编号，上面是 key 的编号 */
export const DN = { W: 100, H: 90, X0: 34, Y0: 16, CELL: 16, GAP: 2 } as const;
const STEP = DN.CELL + DN.GAP;
export const cellX = (j: number): number => DN.X0 + j * STEP;
export const cellY = (i: number): number => DN.Y0 + i * STEP;
export const GRID_W = DK * STEP - DN.GAP;
export const GRID_H = DV * STEP - DN.GAP;
