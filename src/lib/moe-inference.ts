import { RIDGE } from './prefill-decode';

/**
 * moe-inference「图示」：一层 MoE 在 decode 的一步里，E 个 routed expert、每个 token 选 k 个、batch B 个 token、
 * 专家并行（EP）G 张卡时，每个 expert 分到多少 token、expert 矩阵乘的算术强度、每张卡的 expert 数和负载、all-to-all 的字节数。
 * 权重和送出去的激活都是 BF16；all-to-all 的 hidden 维度按 DeepSeek-V3 取 7168。
 * 路由是期望值，不抽样：每个 token 独立地以概率 q_e 选中 expert e，Σ q_e = k。均匀时 q_e = k / E；
 * 偏斜时 q_e 正比于 1 / (名次 + 1)（玩具的 Zipf 分布，名次用固定种子洗过牌，热门 expert 散在各处），超过 1 的截到 1、其余按比例放大。
 * 示意：按这些假设精确算出；拐点用 prefill-decode 那一页假设的 GPU（600 TFLOPs/s、4 TB/s，150 FLOPs/字节）。
 */
export const MI_HIDDEN = 7168;
export const MI_BYTES = 2;
export const MI_RIDGE = RIDGE;

/** 滑块：E = 8·2^i（8 到 256）、k（1 到 8）、batch = 2^i（1 到 4096）、EP 的卡数 = 2^i（1 到 64）、路由（均匀 / 偏斜） */
export const MI_E = [8, 16, 32, 64, 128, 256] as const;
export const MI_K = { min: 1, max: 8 } as const;
export const MI_B = { min: 0, max: 12 } as const;
export const MI_G = { min: 0, max: 6 } as const;
export const MI_ROUTING = ['均匀', '偏斜'] as const;
export const MI_INIT = { e: 5, k: 8, b: 6, g: 3, skew: 0 } as const;

/** 偏斜路由里每个 expert 的名次（0 最热）：0 到 E − 1 用线性同余数列 x ← (75x + 74) mod 65537（种子 1）做 Fisher–Yates 洗牌 */
export function skewRanks(experts: number): number[] {
  const r = Array.from({ length: experts }, (_, e) => e);
  let x = 1;
  for (let i = experts - 1; i > 0; i--) {
    x = (75 * x + 74) % 65537;
    const j = x % (i + 1);
    [r[i], r[j]] = [r[j], r[i]];
  }
  return r;
}

/**
 * 每个 expert 被一个 token 选中的概率 q_e，Σ q_e = k，每个不超过 1。
 * 偏斜时先按 w_e = 1 / (名次 + 1) 分，超过 1 的截到 1，剩下的 k 按 w 重新分给没截的，直到都不超过 1。
 */
export function selectProbs(experts: number, k: number, skew: boolean): number[] {
  if (!skew) return Array.from({ length: experts }, () => k / experts);
  const rank = skewRanks(experts);
  const w = rank.map((r) => 1 / (r + 1));
  const q = new Array<number>(experts).fill(0);
  const capped = new Set<number>();
  for (;;) {
    const free = w.reduce((s, x, e) => (capped.has(e) ? s : s + x), 0);
    const c = free > 0 ? (k - capped.size) / free : 0;
    let changed = false;
    for (let e = 0; e < experts; e++) {
      if (capped.has(e)) continue;
      if (c * w[e] > 1) {
        capped.add(e);
        changed = true;
      }
    }
    if (!changed) {
      for (let e = 0; e < experts; e++) q[e] = capped.has(e) ? 1 : c * w[e];
      return q;
    }
  }
}

/** 每个 expert 分到的 token（期望）：B · q_e */
export const tokensPerExpert = (q: readonly number[], batch: number): number[] => q.map((p) => batch * p);

/** 至少被一个 token 选中的 expert 个数（期望）：Σ 1 − (1 − q_e)^B */
export const activeExperts = (q: readonly number[], batch: number): number => q.reduce((s, p) => s + 1 - (1 - p) ** batch, 0);

/** EP 实际用到的卡数：卡比 expert 多时，每张卡放 1 个，只用到 E 张 */
export const epGpus = (experts: number, gpus: number): number => Math.min(experts, gpus);

/** 每张卡上的 token：expert 按编号连续地分给各卡，每张 E / G 个 */
export function gpuLoads(tokens: readonly number[], gpus: number): number[] {
  const per = tokens.length / gpus;
  return Array.from({ length: gpus }, (_, g) => tokens.slice(g * per, (g + 1) * per).reduce((s, x) => s + x, 0));
}

/** 每个 token 每层跨卡的 all-to-all 字节：dispatch 和 combine 各送 k 份 hidden 维的向量，token 平均分在各卡上、路由和 token 在哪张卡无关时 (G − 1) / G 落在别的卡上 */
export const a2aBytesPerToken = (k: number, gpus: number): number => (2 * k * MI_HIDDEN * MI_BYTES * (gpus - 1)) / gpus;

export interface MiResult {
  experts: number;
  k: number;
  batch: number;
  /** 实际用到的卡数 */
  gpus: number;
  q: number[];
  tokens: number[];
  /** Bk / E */
  meanTokens: number;
  active: number;
  /** 被选中的 expert 平均分到的 token = Bk / active，也是这一层 expert 矩阵乘的算术强度（BF16，只算读权重） */
  intensity: number;
  maxTokens: number;
  loads: number[];
  /** 最忙的卡 / 平均 */
  imbalance: number;
  /** 每个 token 每层跨卡的字节、这一步一共的字节 */
  a2aToken: number;
  a2aStep: number;
}

export function miRun(eIdx: number, k: number, bLog: number, gLog: number, skew: number): MiResult {
  const experts = MI_E[eIdx];
  const batch = 2 ** bLog;
  const gpus = epGpus(experts, 2 ** gLog);
  const q = selectProbs(experts, k, skew === 1);
  const tokens = tokensPerExpert(q, batch);
  const active = activeExperts(q, batch);
  const loads = gpuLoads(tokens, gpus);
  const mean = (batch * k) / gpus;
  const a2aToken = a2aBytesPerToken(k, gpus);
  return {
    experts,
    k,
    batch,
    gpus,
    q,
    tokens,
    meanTokens: (batch * k) / experts,
    active,
    intensity: (batch * k) / active,
    maxTokens: Math.max(...tokens),
    loads,
    imbalance: Math.max(...loads) / mean,
    a2aToken,
    a2aStep: a2aToken * batch,
  };
}

/** 读数：100 以上四舍五入到整数（4096 不写成 4100），其余三位有效数字、去掉末尾的 0 */
export const fmtNum = (v: number): string => (Math.abs(v) >= 100 ? String(Math.round(v)) : String(Number(v.toPrecision(3))));
/** 卡多于 16 张时不画卡与卡之间的分隔线（太密），只看下面每张卡的柱 */
export const MI_SEP_MAX = 16;

/** 几何（viewBox 300 × 166）：上面是每个 expert 的 token（对数轴，1/16 到 4096），下面是每张卡的 token（按最忙的卡归一） */
export const MI = {
  W: 300,
  H: 166,
  X0: 36,
  X1: 292,
  TITLE_Y: 8,
  TOP: 14,
  BASE: 94,
  LOG_MIN: -4,
  OCT: 5,
  G_TITLE_Y: 110,
  G_TOP: 116,
  G_BASE: 152,
  AXIS_Y: 162,
} as const;
export const MI_TICKS = [1, 16, 256, 4096] as const;
/** 对数轴上的 y：低于 1/16 的贴在底线 */
export const miY = (v: number): number => MI.BASE - Math.max(0, Math.log2(v) - MI.LOG_MIN) * MI.OCT;
export const miBarW = (experts: number): number => (MI.X1 - MI.X0) / experts;
export const miX = (e: number, experts: number): number => MI.X0 + e * miBarW(experts);
/** 每张卡那一根柱的高度：按最忙的卡归一 */
export const miGpuH = (load: number, max: number): number => (load / max) * (MI.G_BASE - MI.G_TOP);
