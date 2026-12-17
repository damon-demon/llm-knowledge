/**
 * speculative-decoding「图示」：草稿模型一次写 γ 个 token，目标模型一次前向把它们和下一个位置一起验证（示意）。
 * 假设每个草稿 token 被接受的概率都是 α，各个位置相互独立（Leviathan 等，2211.17192 §3.1）；
 * 草稿模型写一个 token 的时间是目标模型一次前向的 c 倍，目标模型一次验证 γ + 1 个位置和写 1 个 token 一样快（§3.3）。
 * 和 solutions/inference/speculative_decoding.py 的 expected_tokens、speedup、best_gamma 是同一套公式。
 */

/** 滑块：接受率 α（除以 100）、草稿长度 γ、草稿的相对时间 c（除以 100） */
export const SD_A = { min: 50, max: 95, step: 5, initial: 80 } as const;
export const SD_G = { min: 1, max: 8, initial: 4 } as const;
export const SD_C = { min: 0, max: 50, step: 5, initial: 10 } as const;

/** 每次验证平均写出的 token 数（接受长度 τ）：(1 − α^(γ+1)) / (1 − α)，算上最后目标模型自己写的那一个 */
export function sdTokens(alpha: number, gamma: number): number {
  if (alpha >= 1) return gamma + 1;
  return (1 - alpha ** (gamma + 1)) / (1 - alpha);
}

/** 一轮（草稿写 γ 个、目标验证一次）的时间，以目标模型一次前向为 1 */
export const sdCycle = (gamma: number, c: number): number => gamma * c + 1;

/** 相对逐个 token 解码的加速：τ / (γc + 1)（2211.17192 定理 3.8） */
export const sdSpeedup = (alpha: number, gamma: number, c: number): number => sdTokens(alpha, gamma) / sdCycle(gamma, c);

/** 1 到 max 里加速最大的 γ（一样大时取小的） */
export function sdBest(alpha: number, c: number, max: number = SD_G.max): number {
  let best = 1;
  for (let g = 2; g <= max; g++) if (sdSpeedup(alpha, g, c) > sdSpeedup(alpha, best, c) + 1e-12) best = g;
  return best;
}

/** 一轮写出 k 个 token 的概率（k = 1 到 γ + 1）：前 k − 1 个草稿被接受、第 k 个被拒，k = γ + 1 时全部接受 */
export function sdLengths(alpha: number, gamma: number): number[] {
  return Array.from({ length: gamma + 1 }, (_, i) => (i === gamma ? alpha ** gamma : alpha ** i * (1 - alpha)));
}

export const fmt2 = (x: number): string => x.toFixed(2);

/** 几何（viewBox 300 × 170）：横轴是 γ = 1 到 8，纵轴 0 到 8；柱是接受长度 τ，折线是加速，虚线是不加速的 1 */
export const SD = { W: 300, H: 170, X0: 30, X1: 294, Y0: 140, Y1: 12, YMAX: 8, BAR: 14, LABEL_Y: 153, AXIS_Y: 166 } as const;
export const SD_Y_TICKS = [0, 2, 4, 6, 8] as const;
export const sdX = (gamma: number): number => SD.X0 + ((gamma - 0.5) * (SD.X1 - SD.X0)) / SD_G.max;
export const sdY = (v: number): number => SD.Y0 - (Math.min(v, SD.YMAX) * (SD.Y0 - SD.Y1)) / SD.YMAX;
