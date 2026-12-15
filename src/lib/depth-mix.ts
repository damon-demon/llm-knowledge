/**
 * hyper-connections-attnres「图示」：三种残差连接的混合权重。
 * 标准残差和 AttnRes 画「第 l 层的输入里，第 i 个来源（0 是 token 嵌入，i ≥ 1 是第 i 层的输出）占多少」的深度矩阵；
 * mHC 画 n = 4 条残差流之间的混合矩阵 H_res（一层的，以及同一个矩阵连乘 6 次）。数字都是玩具设定，单元测试锁定。
 */
import { causalSoftmax, type AttnRow } from './attention';

export type MixKind = 'residual' | 'mhc' | 'attnres';

export const MIX_NAME: Record<MixKind, string> = { residual: '标准残差', mhc: 'mHC', attnres: 'AttnRes' };

/** 深度矩阵画 6 层：第 l 层（l = 1..6）能读的来源是 i = 0..l−1 */
export const DEPTH_L = 6;

/** 标准残差：每个来源的权重都是 1（第 r 行是第 r + 1 层，前 r + 1 格是 1，其余是还不存在的层） */
export function residualMatrix(n = DEPTH_L): AttnRow[] {
  return Array.from({ length: n }, (_, r) => Array.from({ length: n }, (_, j) => (j <= r ? 1 : null)));
}

/** AttnRes 的玩具 logits：嵌入（i = 0）加 1.2，最近一层（i = l − 1）加 2，其余为 0 */
export function attnResLogits(n = DEPTH_L): number[][] {
  return Array.from({ length: n }, (_, r) => Array.from({ length: n }, (_, j) => (j === r ? 2 : 0) + (j === 0 ? 1.2 : 0)));
}

/** AttnRes：每层的伪 query 对之前各层做 softmax（causalSoftmax 的第 r 行只用前 r + 1 个数） */
export const attnResMatrix = (n = DEPTH_L): AttnRow[] => causalSoftmax(attnResLogits(n));

/** 一行里非 null 的数之和 */
export const rowSum = (row: AttnRow): number => row.reduce<number>((s, v) => s + (v ?? 0), 0);

/** mHC 的玩具 logits（4 条流）：对角线约为 3，混合矩阵接近单位矩阵 */
export const MHC_LOGITS: number[][] = [
  [3.0, 0.6, 0.1, 0.0],
  [0.3, 2.8, 0.4, 0.2],
  [0.0, 0.5, 3.2, 0.3],
  [0.4, 0.1, 0.2, 2.9],
];

/** Sinkhorn-Knopp：先取 exp 变成正数，再交替做列归一化、行归一化（mHC 的写法，每轮先列后行，最后一步是行） */
export function sinkhorn(logits: number[][], iters = 20): number[][] {
  let m = logits.map((row) => row.map(Math.exp));
  for (let t = 0; t < iters; t++) {
    const col = m[0].map((_, j) => m.reduce((s, row) => s + row[j], 0));
    m = m.map((row) => row.map((v, j) => v / col[j]));
    m = m.map((row) => {
      const s = row.reduce((a, b) => a + b, 0);
      return row.map((v) => v / s);
    });
  }
  return m;
}

export function matMul(a: number[][], b: number[][]): number[][] {
  return a.map((row) => b[0].map((_, j) => row.reduce((s, v, k) => s + v * b[k][j], 0)));
}

export function matPow(a: number[][], p: number): number[][] {
  let out: number[][] = a.map((row, i) => row.map((_, j) => (i === j ? 1 : 0)));
  for (let t = 0; t < p; t++) out = matMul(out, a);
  return out;
}

export const colSums = (m: number[][]): number[] => m[0].map((_, j) => m.reduce((s, row) => s + row[j], 0));

/**
 * 双随机矩阵的第二大奇异值 σ₂：全 1 向量是它奇异值为 1 的奇异向量，所以 σ₂ = ‖M − J/n‖₂（J 是全 1 矩阵）。
 * 用幂迭代算 (M − J/n)ᵀ(M − J/n) 的最大特征值。
 */
export function sigma2(m: number[][], iters = 200): number {
  const n = m.length;
  const a = m.map((row) => row.map((v) => v - 1 / n));
  const at = a[0].map((_, j) => a.map((row) => row[j]));
  const ata = matMul(at, a);
  let v = Array.from({ length: n }, (_, i) => 1 + i * 0.37 - (i % 2) * 0.9);
  let lambda = 0;
  for (let t = 0; t < iters; t++) {
    const w = ata.map((row) => row.reduce((s, x, k) => s + x * v[k], 0));
    lambda = Math.hypot(...w);
    if (lambda === 0) return 0;
    v = w.map((x) => x / lambda);
  }
  return Math.sqrt(lambda);
}

/** 图里的 mHC：一层的 H_res，以及同一个矩阵连乘 MHC_POW 次 */
export const MHC_POW = 6;
export const mhcMatrix = (): number[][] => sinkhorn(MHC_LOGITS);
export const mhcProduct = (): number[][] => matPow(mhcMatrix(), MHC_POW);

/** 面板的几何：深度矩阵 6×6、mHC 两个 4×4 */
export const DM = { W: 200, H: 168, CELL: 17, GAP: 2, X: 52, Y: 30, MX1: 22, MX2: 118, MY: 44, MCELL: 17 } as const;

/** 读数：保留 2 位小数 */
export const fmt2 = (v: number): string => v.toFixed(2);
