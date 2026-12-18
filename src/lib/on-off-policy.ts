/**
 * on-off-policy 页 Compare 的四个面板：8 次更新里，每次更新用了哪一版策略采的数据。
 * 第 t 次更新（t = 1…8）之前的策略是 θ_{t−1}；θ_v 采的一批数据记作 D_v，行为策略 μ 的数据集记作 v = −1。
 * 滞后 = (t − 1) − v：这批数据采样以后，策略又更新了几次。
 */
export type OoKind = 'on' | 'ppo' | 'replay' | 'offline';
export const OO_KINDS: readonly OoKind[] = ['on', 'ppo', 'replay', 'offline'];
/** 一共画 8 次更新 */
export const OO_T = 8;
/** PPO：一批数据更新 4 次（几个 epoch 加 mini-batch 合起来） */
export const OO_EPOCHS = 4;
/** 回放缓冲区装最近 6 批 */
export const OO_BUFFER = 6;
/** 行为策略 μ 那一行的 v */
export const OO_MU = -1;

export interface OoUse {
  /** 第几次更新，1…8 */
  t: number;
  /** 采这批数据的策略版本，0…7；−1 是行为策略 μ */
  v: number;
  /** 滞后几步；μ 的数据不是哪一版 θ 采的，记 null */
  lag: number | null;
}

/** 每次更新用到的数据批 */
export function ooUses(kind: OoKind): OoUse[] {
  const out: OoUse[] = [];
  for (let t = 1; t <= OO_T; t++) {
    let vs: number[];
    if (kind === 'on') vs = [t - 1];
    else if (kind === 'ppo') vs = [OO_EPOCHS * Math.floor((t - 1) / OO_EPOCHS)];
    else if (kind === 'replay') {
      vs = [];
      for (let v = Math.max(0, t - OO_BUFFER); v <= t - 1; v++) vs.push(v);
    } else vs = [OO_MU];
    for (const v of vs) out.push({ t, v, lag: v === OO_MU ? null : t - 1 - v });
  }
  return out;
}

export interface OoStats {
  /** 训练中新采了几批 */
  sampled: number;
  /** 一批数据最多被几次更新用到 */
  maxReuse: number;
  /** 最大的滞后；offline 是 null */
  maxLag: number | null;
}

export function ooStats(kind: OoKind): OoStats {
  const uses = ooUses(kind);
  const per = new Map<number, number>();
  for (const u of uses) per.set(u.v, (per.get(u.v) ?? 0) + 1);
  const lags = uses.map((u) => u.lag).filter((l): l is number => l !== null);
  return {
    sampled: [...per.keys()].filter((v) => v !== OO_MU).length,
    maxReuse: Math.max(...per.values()),
    maxLag: lags.length ? Math.max(...lags) : null,
  };
}

/** 几何：上面一行是 μ，下面 8 行是 θ₀…θ₇，横轴是第 1…8 次更新 */
export const OOX = {
  W: 300,
  H: 150,
  /** 行名的右边 */
  LABEL_X: 40,
  /** 第 1 次更新那一列 */
  X0: 62,
  DX: 30,
  /** μ 那一行 */
  Y_MU: 22,
  /** θ₀ 那一行 */
  Y0: 38,
  DY: 11,
  AXIS_Y: 128,
  R: 3.6,
} as const;

export const ooX = (t: number) => OOX.X0 + (t - 1) * OOX.DX;
export const ooY = (v: number) => (v === OO_MU ? OOX.Y_MU : OOX.Y0 + v * OOX.DY);

const SUB = '₀₁₂₃₄₅₆₇₈₉';
/** θ₀…θ₇、μ */
export const ooName = (v: number) => (v === OO_MU ? 'μ' : `θ${SUB[v]}`);
