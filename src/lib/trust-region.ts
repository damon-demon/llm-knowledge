/**
 * trust-region 页「图示」：两步的玩具 MDP。第一步在 s₀ 选去 s₁ 还是去 s₂（奖励 0），第二步在 s₁ 或 s₂ 选两个动作之一、拿到奖励后结束，折扣 γ = 0.5。
 * 策略是三组 softmax logits（每个状态 2 个）。沿普通梯度或自然梯度的方向走一步 η，枚举全部 4 条轨迹，精确算出真实的提升 J(θ + ηu) − J(θ)、
 * 代理目标 L（用旧策略的状态分布）、TRPO 的下界 L − C·最大 KL、PPO 的 clip 代理，以及平均 KL 和最大 KL。
 * 方向都归一化成 uᵀF̄u = 1（F̄ 是平均 KL 的 Fisher 矩阵），小步长时两种方向的平均 KL 都约等于 η²/2，可以在同样的 KL 下比较。
 * 和 solutions/rl-basics/trust_region.py 是同一个例子。
 */
import { softmax } from './attention';
import { clipObjective } from './ppo-clip';

export type TrDir = 'vanilla' | 'natural';
export const TR_DIRS: TrDir[] = ['vanilla', 'natural'];
export const TR_DIR_NAMES: Record<TrDir, string> = { vanilla: '普通梯度', natural: '自然梯度' };
/** 三个状态 s₀、s₁、s₂ 上的策略，每个状态两个动作的概率 */
export type TrPolicy = number[][];

export const TR_GAMMA = 0.5;
/** 第二步的奖励：s₁ 的两个动作是 1 和 0，s₂ 的两个动作是 2 和 0 */
export const TR_R = [
  [1, 0],
  [2, 0],
];
/** 旧策略：s₀ 两边各一半；s₁ 已经很好（0.9 选奖励 1 的动作）；s₂ 还很差（只有 0.2 选奖励 2 的动作） */
export const TR_P0: TrPolicy = [
  [0.5, 0.5],
  [0.9, 0.1],
  [0.2, 0.8],
];
/** PPO 的 clip 范围 ε */
export const TR_CLIP = 0.2;
/** TRPO 的 KL 上限 δ（论文所有实验都用 0.01） */
export const TR_DELTA = 0.01;
/** 步长 η 的滑块：0 到 2，每格 0.05 */
export const TR_ETA = { MAX: 2, STEP: 0.05, INIT: 0.5 };

/** 第 i 个第二步状态（1 或 2）的价值 V(sᵢ) = Σ_b π(b|sᵢ)R(sᵢ, b) */
function value2(p: TrPolicy, i: number): number {
  return p[i].reduce((s, q, b) => s + q * TR_R[i - 1][b], 0);
}

/** 期望的折扣回报 J = Σ_a π(a|s₀)·γ·V(s_a) */
export function trReturn(p: TrPolicy): number {
  return p[0].reduce((s, q, a) => s + q * TR_GAMMA * value2(p, a + 1), 0);
}

/** 优势 A_π(s, a)：A(s₀, a) = γV(s_a) − V(s₀)，A(sᵢ, b) = R(sᵢ, b) − V(sᵢ) */
export function trAdvantages(p: TrPolicy): number[][] {
  const v0 = trReturn(p);
  return [[1, 2].map((i) => TR_GAMMA * value2(p, i) - v0), ...[1, 2].map((i) => TR_R[i - 1].map((r) => r - value2(p, i)))];
}

/** 折扣的状态访问频率 d^π(s) = Σ_t γ^t Pr(s_t = s)（不归一化，TRPO 论文记作 ρ）：d(s₀) = 1，d(sᵢ) = γπ(去 sᵢ|s₀) */
export function trVisits(p: TrPolicy): number[] {
  return [1, TR_GAMMA * p[0][0], TR_GAMMA * p[0][1]];
}

/** TRPO 定理 1 的系数 C = 4γ·max_{s,a}|A_π(s, a)| / (1 − γ)² */
export function trC(p: TrPolicy = TR_P0): number {
  const m = Math.max(...trAdvantages(p).flat().map(Math.abs));
  return (4 * TR_GAMMA * m) / (1 - TR_GAMMA) ** 2;
}

/** KL(p‖q) = Σ p ln(p/q) */
export function trKl(p: number[], q: number[]): number {
  return p.reduce((s, x, a) => s + x * Math.log(x / q[a]), 0);
}

/** 平均 KL 用的权重：d 归一化以后的状态分布 */
function weights(p: TrPolicy): number[] {
  const d = trVisits(p);
  const z = d.reduce((a, b) => a + b, 0);
  return d.map((x) => x / z);
}

/** uᵀF̄u = Σ_s w(s)·Var_{π(·|s)}(u_s)：F̄ = Σ_s w(s)(diag π_s − π_s π_sᵀ) 是平均 KL 在 u = 0 处的 Hessian */
export function trFisherNorm(u: number[][], p: TrPolicy = TR_P0): number {
  const w = weights(p);
  return p.reduce((s, ps, k) => {
    const m = ps.reduce((a, q, b) => a + q * u[k][b], 0);
    return s + w[k] * ps.reduce((a, q, b) => a + q * (u[k][b] - m) ** 2, 0);
  }, 0);
}

/**
 * 走一步的方向，归一化成 uᵀF̄u = 1。普通梯度：∂J/∂z(s, a) = d(s)π(a|s)A(s, a)。
 * 自然梯度：F̄ 的伪逆乘梯度，表格型 softmax 时是 (Σd)·(A(s, ·) − A(s, ·) 的平均)，也就是每个状态上的优势减去一个常数。
 */
export function trDirection(dir: TrDir, p: TrPolicy = TR_P0): number[][] {
  const A = trAdvantages(p);
  const d = trVisits(p);
  const total = d.reduce((a, b) => a + b, 0);
  const raw =
    dir === 'vanilla'
      ? p.map((ps, k) => ps.map((q, b) => d[k] * q * A[k][b]))
      : A.map((as) => {
          const m = as.reduce((a, b) => a + b, 0) / as.length;
          return as.map((x) => total * (x - m));
        });
  const n = Math.sqrt(trFisherNorm(raw, p));
  return raw.map((us) => us.map((x) => x / n));
}

export interface TrPoint {
  /** 走一步以后的策略 */
  p: TrPolicy;
  /** 真实的提升 J(θ + ηu) − J(θ) */
  gain: number;
  /** 代理目标 L(θ + ηu) − J(θ) = Σ_s d_old(s) Σ_a π_new(a|s) A_old(s, a) */
  surr: number;
  /** TRPO 的下界 L − C·最大 KL（同样减去 J(θ)） */
  bound: number;
  /** PPO 的 clip 代理 Σ_s d_old(s) Σ_a π_old(a|s) min(ρA, clip(ρ, 1 − ε, 1 + ε)A)，ρ = π_new/π_old */
  clip: number;
  /** 按 d 归一化的状态分布取平均的 KL(π_old‖π_new) */
  klMean: number;
  /** 三个状态里最大的 KL(π_old‖π_new) */
  klMax: number;
}

/** 从旧策略出发，沿 dir 走 η */
export function trAt(dir: TrDir, eta: number): TrPoint {
  const u = trDirection(dir);
  const p = TR_P0.map((ps, k) => softmax(ps.map((q, b) => Math.log(q) + eta * u[k][b])));
  const A = trAdvantages(TR_P0);
  const d = trVisits(TR_P0);
  const w = weights(TR_P0);
  const surr = p.reduce((s, ps, k) => s + d[k] * ps.reduce((a, q, b) => a + q * A[k][b], 0), 0);
  const clip = p.reduce((s, ps, k) => s + d[k] * ps.reduce((a, q, b) => a + TR_P0[k][b] * clipObjective(q / TR_P0[k][b], A[k][b], TR_CLIP), 0), 0);
  const kls = p.map((ps, k) => trKl(TR_P0[k], ps));
  const klMax = Math.max(...kls);
  return {
    p,
    gain: trReturn(p) - trReturn(TR_P0),
    surr,
    bound: surr - trC() * klMax,
    clip,
    klMean: kls.reduce((s, x, k) => s + w[k] * x, 0),
    klMax,
  };
}

/** 平均 KL 正好等于 delta 的步长（平均 KL 随 η 单调增，二分 60 次） */
export function trEtaForKl(dir: TrDir, delta: number = TR_DELTA): number {
  let lo = 0;
  let hi = TR_ETA.MAX;
  for (let i = 0; i < 60; i++) {
    const mid = (lo + hi) / 2;
    if (trAt(dir, mid).klMean < delta) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

/** 数字的写法：负号用 −，太小的写成 0 */
export function trFmt(v: number, digits = 3): string {
  if (Math.abs(v) < 0.5 * 10 ** -digits) return (0).toFixed(digits);
  return v.toFixed(digits).replace('-', '−');
}

/** 图的几何：上面是三个状态的策略柱，下面是四条曲线随 η 的变化 */
export const TRX = {
  W: 320,
  H: 282,
  /** 三组柱的中心、柱宽、柱底和概率 1 的高度 */
  GROUP_X: [62, 164, 266],
  BAR_W: 18,
  BAR_GAP: 10,
  BAR_Y0: 66,
  BAR_H: 40,
  /** 曲线图 */
  X0: 42,
  X1: 310,
  Y_TOP: 112,
  Y_BOT: 228,
  Y_MIN: -0.2,
  Y_MAX: 0.6,
  /** 图例两行 */
  LEGEND_Y1: 258,
  LEGEND_Y2: 272,
  LEGEND_X: [42, 172],
} as const;

export const trX = (eta: number): number => Number((TRX.X0 + (eta / TR_ETA.MAX) * (TRX.X1 - TRX.X0)).toFixed(2));
export const trY = (v: number): number => Number((TRX.Y_BOT - ((v - TRX.Y_MIN) / (TRX.Y_MAX - TRX.Y_MIN)) * (TRX.Y_BOT - TRX.Y_TOP)).toFixed(2));

/** 曲线上取的点数（η 每隔 0.01 一个） */
export const TR_SAMPLES = 201;

/**
 * 四条曲线的 path。下界很快掉到纵轴下限以下：只画到它穿过下限的那一点（线性插值），不压在底边上。
 * 别的三条都在 [−0.2, 0.6] 里。
 */
export function trPaths(dir: TrDir): Record<'gain' | 'surr' | 'bound' | 'clip', string> {
  const pts = Array.from({ length: TR_SAMPLES }, (_, i) => {
    const eta = (i * TR_ETA.MAX) / (TR_SAMPLES - 1);
    return { eta, ...trAt(dir, eta) };
  });
  const path = (key: 'gain' | 'surr' | 'clip') => pts.map((q, i) => `${i ? 'L' : 'M'}${trX(q.eta)} ${trY(q[key])}`).join(' ');
  const bound: string[] = [];
  for (let i = 0; i < pts.length; i++) {
    const q = pts[i];
    if (q.bound >= TRX.Y_MIN) {
      bound.push(`${i ? 'L' : 'M'}${trX(q.eta)} ${trY(q.bound)}`);
      continue;
    }
    const a = pts[i - 1];
    const t = (a.bound - TRX.Y_MIN) / (a.bound - q.bound);
    bound.push(`L${trX(a.eta + t * (q.eta - a.eta))} ${trY(TRX.Y_MIN)}`);
    break;
  }
  return { gain: path('gain'), surr: path('surr'), bound: bound.join(' '), clip: path('clip') };
}
