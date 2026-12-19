/**
 * async-rollout 页 Explorable 的数据：4 个生成槽、1 个训练端的离散时间模拟。
 * 时间按格算：一个槽每格写一段回答（一个长度单位），一次更新占训练端 3 格，权重同步不占时间。
 * 一共 6 次更新、每次 4 条轨迹，24 个请求按编号 j = 0、1、…、23 依次放进空闲的槽。
 * 第 k 次更新（k 从 1 数）用第 4(k − 1) 到 4k − 1 个请求，等它们都写完才开始，用的是版本 k − 1 的权重，得到版本 k。
 * 放行：第 j 个请求要等到生成端的权重版本 v 满足 ⌊j/4⌋ ≤ v + η 才开始（AReaL v5 的式 3）；η = 0 就是同步。
 * partial rollout 关：新版本到了以后，生成端不再放新请求，等槽里的回答用旧权重写完，再换权重。
 * partial rollout 开：新版本一到就换权重，写到一半的回答接着用新权重写（重算 KV cache 的时间不算）。
 * 和 solutions/rl-gym/async_rollout.py 的 simulate 一一对应。
 */

export const AR = { S: 4, B: 4, K: 6, TT: 3, MAXT: 72 } as const;

export const AR_TAILS = ['none', 'some', 'heavy'] as const;
export type ArTail = (typeof AR_TAILS)[number];
export const AR_TAIL_LABEL: Record<ArTail, string> = { none: '无', some: '中', heavy: '重' };

/** 24 个请求的长度，每 4 个是一次更新的 batch；三种长尾的平均长度都是 4 */
export const AR_LENGTHS: Record<ArTail, number[]> = {
  none: Array.from({ length: 24 }, () => 4),
  some: [3, 4, 3, 6, 4, 3, 6, 3, 3, 6, 3, 4, 6, 3, 4, 3, 3, 4, 6, 3, 4, 3, 3, 6],
  heavy: [2, 3, 2, 9, 3, 2, 9, 2, 2, 9, 2, 3, 9, 2, 3, 2, 2, 3, 9, 2, 3, 2, 2, 9],
};

/** η 的滑块：0 到 3，初值 1 */
export const AR_ETA = { MIN: 0, MAX: 3, INIT: 1 } as const;

export interface ArSeg {
  slot: number;
  req: number;
  t0: number;
  t1: number;
  /** 这一段用的权重版本 */
  version: number;
  /** 这一段的版本差：消费它的那次更新用的版本 ⌊j/4⌋，减去这一段的版本 */
  stale: number;
  /** 这一段是不是这个请求换了权重以后接着写的部分 */
  resumed: boolean;
}

export interface ArUpdate {
  k: number;
  t0: number;
  t1: number;
}

export interface ArResult {
  /** 第 6 次更新结束的时间（格） */
  T: number;
  segs: ArSeg[];
  updates: ArUpdate[];
  /** 每个请求的版本差：消费它的那次更新用的版本，减去它第一段（最旧的一段）的版本 */
  staleness: number[];
  /** 生成端换上新权重的时刻和换上的版本 */
  switches: { t: number; v: number }[];
  /** 用了不止一个版本的权重的请求数 */
  cross: number;
  /** 槽在写回答的格数之和 */
  busy: number;
  util: number;
  trainUtil: number;
  staleMean: number;
  staleMax: number;
  /** 按 token 平均的版本差：每个长度单位按它自己用的版本算 */
  tokStaleMean: number;
}

/** maxTicks：最多跑几格，防止参数不对时停不下来；长尾重、η = 0 正好要 72 格 */
export function arSimulate(lengths: number[], eta: number, partial: boolean, maxTicks = 10000): ArResult {
  const { S, B, K, TT } = AR;
  const n = K * B;
  if (!Number.isInteger(eta) || eta < 0) throw new Error(`η = ${eta} must be an integer ≥ 0`);
  if (lengths.length !== n || lengths.some((l) => !Number.isInteger(l) || l < 1)) throw new Error('need 24 positive integer lengths');
  const slots: ({ j: number; left: number } | null)[] = Array(S).fill(null);
  const versions: number[][] = Array.from({ length: n }, () => []);
  const done: boolean[] = Array(n).fill(false);
  const segs: ArSeg[] = [];
  const updates: ArUpdate[] = [];
  const switches: { t: number; v: number }[] = [];
  /** 训练端最新的版本、生成端正在用的版本 */
  let v = 0;
  let vEng = 0;
  let pending = false;
  let trainer: { k: number; left: number } | null = null;
  let next = 0;
  let busy = 0;
  let t = 0;
  for (;;) {
    if (t >= maxTicks) throw new Error(`the simulation does not end within ${maxTicks} ticks`);
    // 1. 新版本：partial rollout 开时马上换；关时先停止放行，等槽都空了再换
    if (vEng !== v) {
      if (partial) {
        vEng = v;
        switches.push({ t, v });
      } else pending = true;
    }
    if (pending && slots.every((s) => s === null)) {
      vEng = v;
      pending = false;
      switches.push({ t, v });
    }
    // 2. 训练端空闲、下一次更新的 4 条都写完了，就开始训练
    if (trainer === null && updates.length < K && done.slice(updates.length * B, (updates.length + 1) * B).every(Boolean)) {
      trainer = { k: updates.length + 1, left: TT };
      updates.push({ k: trainer.k, t0: t, t1: t + TT });
    }
    // 3. 放行：空闲的槽从编号小的开始，请求按编号依次放
    for (let s = 0; s < S; s++) {
      if (slots[s] === null && !pending && next < n && Math.floor(next / B) <= vEng + eta) {
        slots[s] = { j: next, left: lengths[next] };
        next++;
      }
    }
    // 4. 这一格：每个槽写一段，记下用的版本
    for (let s = 0; s < S; s++) {
      const cur = slots[s];
      if (cur === null) continue;
      busy++;
      const vs = versions[cur.j];
      const resumed = vs.length > 0 && vs[vs.length - 1] !== vEng;
      vs.push(vEng);
      const last = [...segs].reverse().find((g) => g.slot === s);
      if (last && last.req === cur.j && last.t1 === t && last.version === vEng) last.t1 = t + 1;
      else segs.push({ slot: s, req: cur.j, t0: t, t1: t + 1, version: vEng, stale: Math.floor(cur.j / B) - vEng, resumed });
    }
    if (trainer) trainer.left--;
    t++;
    // 5. 这一格结束：写完的请求离开槽，训练完的更新产生新版本
    for (let s = 0; s < S; s++) {
      const cur = slots[s];
      if (cur && --cur.left === 0) {
        done[cur.j] = true;
        slots[s] = null;
      }
    }
    if (trainer && trainer.left === 0) {
      v++;
      trainer = null;
      if (v === K) break;
    }
  }
  const staleness = versions.map((vs, j) => Math.floor(j / B) - vs[0]);
  const tok = versions.reduce((a, vs, j) => a + vs.reduce((b, x) => b + Math.floor(j / B) - x, 0), 0);
  return {
    T: t,
    segs,
    updates,
    staleness,
    switches,
    cross: versions.filter((vs) => new Set(vs).size > 1).length,
    busy,
    util: busy / (S * t),
    trainUtil: (K * TT) / t,
    staleMean: staleness.reduce((a, b) => a + b, 0) / n,
    staleMax: Math.max(...staleness),
    tokStaleMean: tok / busy,
  };
}

const cache = new Map<string, ArResult>();
export function arRun(tail: ArTail, eta: number, partial: boolean): ArResult {
  const key = `${tail}:${eta}:${partial}`;
  if (!cache.has(key)) cache.set(key, arSimulate(AR_LENGTHS[tail], eta, partial));
  return cache.get(key)!;
}

export function arPct(x: number): string {
  return `${(x * 100).toFixed(1)}%`;
}

export function arFmt(x: number): string {
  return x.toFixed(2);
}

/** 几何：左边一列是行名，4 个槽和训练端各一行；横轴 0 到 72 格 */
export const ARX = { W: 340, LX: 34, X0: 40, X1: 330, Y0: 22, RH: 18, BH: 14, H: 144 } as const;

const r2 = (x: number) => Number(x.toFixed(2));

export function arX(t: number): number {
  if (t < -1e-9 || t > AR.MAXT + 1e-9) throw new Error(`t = ${t} is outside the plot`);
  return r2(ARX.X0 + (t / AR.MAXT) * (ARX.X1 - ARX.X0));
}

/** 第 r 行（0 到 3 是槽，4 是训练端）的上沿 */
export function arY(r: number): number {
  if (!Number.isInteger(r) || r < 0 || r > AR.S) throw new Error(`row ${r} does not exist`);
  return ARX.Y0 + r * ARX.RH;
}
