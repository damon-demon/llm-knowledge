/**
 * sampling-strategies「图示」：12 个 token 的玩具 logits，先除以温度，再依次做 top-k、top-p、min-p，最后重新归一化（示意）。
 * 顺序和 Hugging Face transformers 一样：温度 → top-k → top-p → min-p；top-p 和 min-p 都在上一步重新归一化之后的分布上算。
 * 被截掉的 token 的 logit 记成 -Infinity，softmax 之后概率是 0。和 solutions/inference/sampling_strategies.py 是同一套算法。
 */
import { softmax } from './attention';

export interface SpPreset {
  key: 'sharp' | 'flat';
  label: string;
  /** 12 个候选 token，按 logit 从大到小排好 */
  tokens: readonly string[];
  logits: readonly number[];
}
/** 尖锐：「床前明月」后面几乎只能是「光」，另有两个说得通的字，九个不靠谱的字的 logit 挤在 0 附近；平坦：「今天心情很」后面十个字都说得通，最后两个不靠谱 */
export const SP_PRESETS: readonly SpPreset[] = [
  { key: 'sharp', label: '尖锐（床前明月）', tokens: ['光', '下', '照', '饭', '车', '狗', '跑', '书', '钱', '鞋', '雨', '鱼'], logits: [5, 3, 2.5, 0, -0.2, -0.4, -0.6, -0.8, -1, -1.2, -1.4, -1.6] },
  { key: 'flat', label: '平坦（今天心情很）', tokens: ['好', '差', '棒', '乱', '累', '美', '平', '爽', '烦', '糟', '绿', '方'], logits: [1.2, 1.1, 1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, -1.5, -2] },
];

export interface SpSettings {
  T: number;
  /** k ≥ 词表大小时不截 */
  k: number;
  /** p ≥ 1 时不截 */
  p: number;
  /** minP ≤ 0 时不截 */
  minP: number;
}

export const applyTemperature = (z: readonly number[], T: number): number[] => z.map((v) => v / T);

/** top-k：留下 logit 不小于第 k 大的 token，和第 k 个并列的都留下（Hugging Face 的做法） */
export function topKFilter(z: readonly number[], k: number): number[] {
  if (k <= 0 || k >= z.length) return [...z];
  const kth = [...z].sort((a, b) => b - a)[k - 1];
  return z.map((v) => (v >= kth ? v : -Infinity));
}

/** top-p：按概率从大到小（并列的按下标）累加，留下累计概率第一次达到 p 时的那些 token，越过 p 的那一个也留下 */
export function topPFilter(z: readonly number[], p: number): number[] {
  if (p >= 1) return [...z];
  const probs = softmax([...z]);
  const order = probs.map((_, i) => i).sort((a, b) => probs[b] - probs[a] || a - b);
  const keep = new Set<number>();
  let cum = 0;
  for (const i of order) {
    keep.add(i);
    cum += probs[i];
    if (cum >= p) break;
  }
  return z.map((v, i) => (keep.has(i) ? v : -Infinity));
}

/** min-p：留下概率不低于 minP × 最大概率的 token；阈值跟着最大概率缩放 */
export function minPFilter(z: readonly number[], minP: number): number[] {
  if (minP <= 0) return [...z];
  const probs = softmax([...z]);
  const thr = minP * Math.max(...probs);
  return z.map((v, i) => (probs[i] >= thr ? v : -Infinity));
}

export type SpStage = 'topk' | 'topp' | 'minp';
export interface SpResult {
  /** 只除以温度、没截断的分布 */
  tempered: number[];
  /** 截断、重新归一化之后的分布 */
  final: number[];
  /** 每个 token 被哪一步截掉，留下的是 null */
  cutBy: (SpStage | null)[];
  /** 每一步之后还剩几个 token */
  after: Record<SpStage, number>;
  /** min-p 的阈值，按温度之后的分布算（min-p 只看和最大概率的比，前两步的重新归一化不改变这个比） */
  minPThreshold: number | null;
}

const alive = (z: number[]) => z.filter((v) => v > -Infinity).length;

export function spRun(logits: readonly number[], s: SpSettings): SpResult {
  const z0 = applyTemperature(logits, s.T);
  const zk = topKFilter(z0, s.k);
  const zp = topPFilter(zk, s.p);
  const zm = minPFilter(zp, s.minP);
  const tempered = softmax(z0);
  const cutBy = zm.map((v, i): SpStage | null => (zk[i] === -Infinity ? 'topk' : zp[i] === -Infinity ? 'topp' : v === -Infinity ? 'minp' : null));
  return {
    tempered,
    final: softmax(zm),
    cutBy,
    after: { topk: alive(zk), topp: alive(zp), minp: alive(zm) },
    minPThreshold: s.minP > 0 ? s.minP * Math.max(...tempered) : null,
  };
}

/** 滑块：预设、温度 0.1 到 3（滑块值除以 10）、k 1 到 12（12 是不截）、p 0.5 到 1（除以 100，1 是不截）、min-p 0 到 0.5（除以 100，0 是不截） */
export const SP_S = { min: 0, max: 1, initial: 0 } as const;
export const SP_T = { min: 1, max: 30, initial: 10 } as const;
export const SP_K = { min: 1, max: 12, initial: 12 } as const;
export const SP_P = { min: 50, max: 100, step: 5, initial: 90 } as const;
export const SP_M = { min: 0, max: 50, step: 5, initial: 0 } as const;
export const spSettings = (t: number, k: number, p: number, m: number): SpSettings => ({ T: t / 10, k, p: p / 100, minP: m / 100 });

/** 读数和滑块里的数：概率、熵保留两位小数 */
export const fmt2 = (x: number): string => x.toFixed(2);

/** 几何（viewBox 300 × 160）：12 个 token 每个占 22，左边灰色的柱是温度之后的概率，右边主色的柱是截断、重新归一化之后的；纵轴概率 0 到 1 */
export const SP = { W: 300, H: 160, X0: 30, X1: 294, PITCH: 22, BAR: 8, Y0: 124, Y1: 12, LABEL_Y: 137, MARK_Y: 150 } as const;
export const spCx = (i: number): number => SP.X0 + SP.PITCH * i + SP.PITCH / 2;
export const spY = (prob: number): number => SP.Y0 - prob * (SP.Y0 - SP.Y1);
/** 第 n 个 token 后面的分隔线（留下前 n 个时截断线画在这里） */
export const spCut = (n: number): number => SP.X0 + SP.PITCH * n;
export const SP_Y_TICKS = [0, 0.25, 0.5, 0.75, 1];
