/**
 * mamba-ssm「图示」：一个通道、状态维度 1 的选择性 SSM 在 8 个 token 上展开（token 从 1 数起，数组下标从 0 起）。
 * 离散化用 ZOH（2312.00752 式 4 的标量情形，B = 1）：a_t = exp(Δ_t A)，b̄_t = (exp(Δ_t A) − 1) / A。
 * h_t = a_t h_{t−1} + b̄_t x_t，展开以后 h_i = Σ_{j ≤ i} L_ij b̄_j x_j，L_ij = a_{j+1} ⋯ a_i（j = i 时是 1，j > i 时没有）：
 * L 是 1-semiseparable 的下三角矩阵，也就是 SSD（2405.21060）里的衰减 mask。和 solutions/architectures/selective_ssm.py 对应。
 * 示意：除第 4 个 token 以外 Δ 都取 0.5；A 和第 4 个 token 的 Δ 由滑块给出；数按公式精确算出。
 */

export const SS_T = 8;
/** 其他 token 的步长 Δ */
export const SS_DELTA = 0.5;
/** 可调的是第 4 个 token（下标 3） */
export const SS_PICK = 3;

/** 滑块是整数：A = −v / 10（−0.1 到 −2.0），Δ₄ = v / 4（0 到 4） */
export const SS_A = { min: 1, max: 20, initial: 5 } as const;
export const SS_D = { min: 0, max: 16, initial: 8 } as const;
export const aOf = (v: number): number => -v / 10;
export const dOf = (v: number): number => v / 4;

export function deltas(d4: number): number[] {
  return Array.from({ length: SS_T }, (_, t) => (t === SS_PICK ? d4 : SS_DELTA));
}

/** ZOH：a = exp(ΔA)，b̄ = (exp(ΔA) − 1) / A（B = 1）；Δ = 0 时 a = 1、b̄ = 0 */
export function zoh(delta: number, A: number): { a: number; b: number } {
  const a = Math.exp(delta * A);
  return { a, b: (a - 1) / A };
}

/** 衰减 mask：L[i][j] = exp(A · (Δ_{j+1} + … + Δ_i))，j > i 是 null */
export function ssMask(A: number, d4: number): (number | null)[][] {
  const ds = deltas(d4);
  return Array.from({ length: SS_T }, (_, i) =>
    Array.from({ length: SS_T }, (_, j) => {
      if (j > i) return null;
      let s = 0;
      for (let k = j + 1; k <= i; k++) s += ds[k];
      return Math.exp(A * s);
    }),
  );
}

/** 穿过第 4 个 token 的格子（第 4 到 8 行、第 1 到 3 列）：这些格子都乘上了 a₄ */
export const crosses = (i: number, j: number): boolean => j < SS_PICK && i >= SS_PICK;

export function ssMode(d4: number, a4: number): string {
  if (d4 === 0) return 'Δ₄ = 0：a₄ = 1、b̄₄ = 0，第 4 个 token 被跳过，状态原样传下去';
  if (a4 < 0.05) return 'Δ₄·|A| 很大：a₄ ≈ 0，前 3 个 token 几乎被清掉，状态从第 4 个 token 重新开始';
  return 'Δ₄ 越大，前 3 个 token 忘得越多，第 4 个 token 的输入权重 b̄₄ 越大';
}

/** 几何（SVG 坐标）：8 × 8 的格子，左边和上面是 1 到 8 的编号 */
export const SS = { W: 238, H: 186, X0: 40, Y0: 22, CELL: 18, GAP: 2 } as const;
const STEP = SS.CELL + SS.GAP;
export const GRID = SS_T * STEP - SS.GAP;
export const cellX = (j: number): number => SS.X0 + j * STEP;
export const cellY = (i: number): number => SS.Y0 + i * STEP;
/** 穿过第 4 个 token 的那一块的外框，每边留 2 */
export function crossBox(): { x: number; y: number; w: number; h: number } {
  return { x: cellX(0) - 2, y: cellY(SS_PICK) - 2, w: SS_PICK * STEP - SS.GAP + 4, h: (SS_T - SS_PICK) * STEP - SS.GAP + 4 };
}
