/** 一行 attention 权重；null 表示被 mask 掉的位置（causal mask 下是未来的 key） */
export type AttnRow = (number | null)[];

/** 数值稳定的 softmax：先减去最大值再取 exp。-Infinity 的项（被 mask 的位置）权重为 0 */
export function softmax(logits: number[]): number[] {
  const m = Math.max(...logits);
  if (m === -Infinity) throw new Error('softmax: every logit is -Infinity (the whole row is masked)');
  const e = logits.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

/** 分布的熵，单位 nat：H(p) = −Σ p ln p（p = 0 的项记为 0） */
export function entropy(p: number[]): number {
  return p.reduce((s, x) => (x > 0 ? s - x * Math.log(x) : s), 0);
}

/**
 * causal attention：第 i 行只看第 0 … i 列，logit 先乘 scale 再 softmax；第 i 行第 j > i 列是 null。
 * logits 每行至少要有 i + 1 个数，多出来的（未来位置）不参与计算。
 */
export function causalSoftmax(logits: number[][], scale = 1): AttnRow[] {
  const T = logits.length;
  return logits.map((row, i) => {
    if (row.length < i + 1) throw new Error(`causalSoftmax: row ${i} needs at least ${i + 1} logits, got ${row.length}`);
    const p = softmax(row.slice(0, i + 1).map((x) => x * scale));
    return Array.from({ length: T }, (_, j) => (j <= i ? p[j] : null));
  });
}

/** 一行里没被 mask 的权重 */
export const visible = (row: AttnRow): number[] => row.filter((x): x is number => x !== null);

/** 各行最大权重的平均、各行熵的平均（只算没被 mask 的位置）；from 之前的行不计入 */
export function rowStats(rows: AttnRow[], from = 0): { meanMax: number; meanEntropy: number } {
  const used = rows.slice(from).map(visible);
  if (used.length === 0) throw new Error('rowStats: no rows');
  return {
    meanMax: used.reduce((s, p) => s + Math.max(...p), 0) / used.length,
    meanEntropy: used.reduce((s, p) => s + entropy(p), 0) / used.length,
  };
}

/** 第 j 列的平均权重（例如 attention sink：首 token 拿到的平均权重）；from 之前的行不计入，被 mask 的格子跳过 */
export function columnMean(rows: AttnRow[], j: number, from = 0): number {
  const vals = rows.slice(from).map((r) => r[j]).filter((x): x is number => x !== null && x !== undefined);
  if (vals.length === 0) throw new Error(`columnMean: column ${j} has no visible cells`);
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}
