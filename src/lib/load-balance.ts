/**
 * moe-load-balancing「图示」：4 个 expert、16 个 token、每个 token 选 1 个 expert 的玩具路由，规则和 solutions/architectures/moe_load_balancing.py 一样。
 * 打分 s 是每个 token 在 4 个 expert 上的 softmax；按 s + b 选分数最高的 expert（b 一开始是 0）。
 * 辅助损失（Switch Transformer 2101.03961 的式 4–6，不乘系数 α）：N · Σ f_i P_i，f_i 是选了 expert i 的 token 比例，P_i 是 router 给 expert i 的平均概率。
 * aux-loss-free（2408.15664 的算法 1）：每更新一次，b_i 加上 γ · sign(平均负载 − c_i)；门权重仍用原始的 s（式 3）。
 * 统计范围（2501.11873）：token 0–7 是序列 A、8–15 是序列 B；按序列统计时两条各算一次辅助损失再平均，按整个 batch 统计时 f 在 16 个 token 上一起算。
 * 示意：打分是假设的；γ = 0.03 是为了几步就看到效果（DeepSeek-V3 用的是 0.001）。
 */

export const LB_E = 4;
export const LB_T = 16;
export const LB_GAMMA = 0.03;

/** 16 个 token 的 router logits：前 8 个（序列 A）偏向 expert 0、1，后 8 个（序列 B）偏向 expert 2、3，但 expert 0 对谁都有吸引力 */
export const LB_LOGITS: readonly (readonly number[])[] = [
  [1.6, 1.0, -0.2, 0.0],
  [1.4, 1.5, -0.5, 0.1],
  [1.7, 0.9, -0.5, -0.2],
  [1.6, 1.5, 0.2, -0.3],
  [1.1, 0.7, 0.3, 0.0],
  [1.1, 1.4, 0.3, 0.0],
  [1.2, 1.8, 0.1, -0.4],
  [1.8, 1.2, 0.0, -0.2],
  [1.1, -0.1, 1.0, 0.9],
  [1.7, -0.4, 0.7, 1.4],
  [1.4, 0.1, 1.2, 0.6],
  [1.2, -0.3, 0.7, 1.5],
  [1.5, 0.4, 0.5, 1.1],
  [1.1, 0.0, 1.2, 0.3],
  [1.2, 0.1, 1.5, 0.9],
  [1.1, 0.1, 1.0, 0.7],
];

export function softmax(v: readonly number[]): number[] {
  const m = Math.max(...v);
  const ex = v.map((x) => Math.exp(x - m));
  const z = ex.reduce((a, b) => a + b, 0);
  return ex.map((x) => x / z);
}

export const LB_PROBS: number[][] = LB_LOGITS.map(softmax);

/** 每个 token 按 s + b 选分数最高的 expert */
export function routeTop1(probs: readonly (readonly number[])[], bias: readonly number[]): number[] {
  return probs.map((s) => s.reduce((best, v, e) => (v + bias[e] > s[best] + bias[best] ? e : best), 0));
}

/** 每个 expert 被选了几次 */
export const loads = (idx: readonly number[], experts = LB_E): number[] => Array.from({ length: experts }, (_, e) => idx.filter((i) => i === e).length);

/** f_i：选了 expert i 的 token 比例 */
export const fractions = (idx: readonly number[], experts = LB_E): number[] => loads(idx, experts).map((c) => c / idx.length);

/** P_i：router 给 expert i 的平均概率 */
export function meanProbs(probs: readonly (readonly number[])[]): number[] {
  return probs[0].map((_, e) => probs.reduce((a, s) => a + s[e], 0) / probs.length);
}

/** 辅助损失 N · Σ f_i P_i：完全均匀时是 1，全部塌缩到一个 expert 时接近 N */
export function auxLoss(probs: readonly (readonly number[])[], idx: readonly number[]): number {
  const f = fractions(idx, probs[0].length);
  const p = meanProbs(probs);
  return probs[0].length * f.reduce((a, fi, e) => a + fi * p[e], 0);
}

/** aux-loss-free 的一次更新：过载的减 γ，欠载的加 γ，等于平均的不动 */
export function updateBias(bias: readonly number[], idx: readonly number[], gamma = LB_GAMMA): number[] {
  const c = loads(idx, bias.length);
  const mean = c.reduce((a, b) => a + b, 0) / c.length;
  return bias.map((b, e) => b + gamma * Math.sign(mean - c[e]));
}

export interface Snapshot {
  bias: number[];
  idx: number[];
  load: number[];
}

/** 从 b = 0 开始反复更新，直到负载完全均匀（最多 maxSteps 次）；第 0 项是更新以前 */
export function biasHistory(maxSteps = 10): Snapshot[] {
  let bias = Array.from({ length: LB_E }, () => 0);
  const out: Snapshot[] = [];
  for (let i = 0; i <= maxSteps; i++) {
    const idx = routeTop1(LB_PROBS, bias);
    const load = loads(idx);
    out.push({ bias, idx, load });
    if (load.every((c) => c === LB_T / LB_E)) break;
    bias = updateBias(bias, idx);
  }
  return out;
}

/** 按序列（micro-batch）统计：每条序列各算一次辅助损失再平均 */
export function microAux(idx: readonly number[], seqLen = LB_T / 2): number {
  const parts: number[] = [];
  for (let a = 0; a < idx.length; a += seqLen) parts.push(auxLoss(LB_PROBS.slice(a, a + seqLen), idx.slice(a, a + seqLen)));
  return parts.reduce((x, y) => x + y, 0) / parts.length;
}

/** 按整个 batch 统计：f 在所有 token 上算，P 按序列算再平均（序列一样长时等于整个 batch 的辅助损失） */
export function globalAux(idx: readonly number[], seqLen = LB_T / 2): number {
  const f = fractions(idx);
  const ps: number[][] = [];
  for (let a = 0; a < idx.length; a += seqLen) ps.push(meanProbs(LB_PROBS.slice(a, a + seqLen)));
  const p = meanProbs(ps);
  return LB_E * f.reduce((acc, fi, e) => acc + fi * p[e], 0);
}

/** Stepper 的 6 步 */
export const LB_STEP_COUNT = 6;
/** 第 step 步画的是第几次更新以后的路由：①② 更新以前，③ 更新 1 次，④⑤⑥ 均匀以后 */
export function snapshotAt(step: number): Snapshot {
  const h = biasHistory();
  return step <= 1 ? h[0] : step === 2 ? h[1] : h[h.length - 1];
}
/** 第 step 步和它前面画的那一张相比换了 expert 的 token（描边）：③ 对比更新以前，④ 对比更新 1 次 */
export function movedAt(step: number): number[] {
  const h = biasHistory();
  const pair = step === 2 ? [h[0], h[1]] : step === 3 ? [h[1], h[h.length - 1]] : null;
  if (!pair) return [];
  return pair[1].idx.flatMap((e, t) => (e === pair[0].idx[t] ? [] : [t]));
}

/** 第 ⑤ 步拿来说明门权重的 token：它被 bias 从原来的第一选择挪走了 */
export const LB_GATE_TOKEN = 9;

/** 按 s + b 选 expert，乘到输出上的门权重用原始的 s */
export function gateOf(t: number, bias: readonly number[]): { expert: number; gate: number } {
  const expert = routeTop1([LB_PROBS[t]], bias)[0];
  return { expert, gate: LB_PROBS[t][expert] };
}

/** 几何（SVG 坐标）：上面 16 个 token（格子里是选中的 expert），下面 4 根负载柱，虚线是平均负载 */
export const LB = {
  W: 360,
  X0: 8,
  X1: 352,
  CHIP_Y: 16,
  CHIP_H: 16,
  SEQ_Y: 46,
  BAR_X0: 64,
  BAR_W: 44,
  BAR_GAP: 30,
  BASE: 150,
  UNIT: 8,
  EXPERT_Y: 162,
  BIAS_Y: 175,
  H: 182,
} as const;
const r2 = (v: number): number => Math.round(v * 100) / 100;
export const lbChipW = r2((LB.X1 - LB.X0) / LB_T);
export const lbChipX = (t: number): number => r2(LB.X0 + t * ((LB.X1 - LB.X0) / LB_T));
export const lbBarX = (e: number): number => LB.BAR_X0 + e * (LB.BAR_W + LB.BAR_GAP);
export const lbBarY = (n: number): number => LB.BASE - n * LB.UNIT;

/** 数字格式：三位小数，负号用 −；bias 带正负号 */
export const f3 = (v: number): string => (v < 0 ? `−${(-v).toFixed(3)}` : v.toFixed(3));
export const f2 = (v: number): string => v.toFixed(2);
export const fb = (v: number): string => (Math.abs(v) < 1e-12 ? '0' : v < 0 ? `−${(-v).toFixed(2)}` : `+${v.toFixed(2)}`);
