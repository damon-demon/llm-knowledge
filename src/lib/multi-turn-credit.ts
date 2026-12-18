/**
 * multi-turn-credit 页 Explorable 的数据：三轮的搜索任务，四种优势估计。
 * 每一轮发一个查询：好查询（g）找到一篇有用的文档，差查询（b）什么也找不到；三轮以后找到两篇或更多才答得对，奖励 1，否则 0。
 * 策略每轮各以 1/2 选 g 和 b，状态是（第几轮 t，已经找到几篇 h）。图里的一组是 8 种走法各一条。
 * 和 solutions/rl-gym/multi_turn_credit.py 一一对应：同样的估计、同样的示意 critic、同样的伪随机兄弟分支、同样的精确平均。
 */

export const MT_T = 3;
export type MtAct = 'g' | 'b';
export type MtState = readonly [number, number];

/** 8 种走法：ggg、ggb、gbg、gbb、bgg、bgb、bbg、bbb */
export const MT_GROUP: string[] = Array.from({ length: 1 << MT_T }, (_, i) =>
  Array.from({ length: MT_T }, (_, t) => ((i >> (MT_T - 1 - t)) & 1 ? 'b' : 'g')).join(''),
);

export const MT_KINDS = ['traj', 'gigpo', 'gae', 'branch'] as const;
export type MtKind = (typeof MT_KINDS)[number];
export const MT_KIND_LABEL: Record<MtKind, string> = {
  traj: '轨迹级（GRPO）',
  gigpo: '锚状态（GiGPO）',
  gae: '轮级 GAE',
  branch: '分叉比较',
};

/** λ 和 critic 的误差 w 的滑块：0 到 1，每档 0.25；兄弟分支数 m：1 到 4 */
export const MT_LAM = { MIN: 0, MAX: 1, STEP: 0.25, INIT: 0.5 } as const;
export const MT_W = { MIN: 0, MAX: 1, STEP: 0.25, INIT: 0.5 } as const;
export const MT_M = { MIN: 1, MAX: 4, INIT: 1 } as const;

export interface MtPlay {
  states: MtState[];
  rewards: number[];
}

export function mtPlay(actions: string): MtPlay {
  let h = 0;
  const states: MtState[] = [];
  for (let t = 0; t < actions.length; t++) {
    states.push([t, h]);
    if (actions[t] === 'g') h += 1;
  }
  const rewards = Array.from({ length: actions.length }, (_, t) => (t === actions.length - 1 && h >= 2 ? 1 : 0));
  return { states, rewards };
}

const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);
const mean = (xs: number[]) => sum(xs) / xs.length;

/** 从第 t 轮起所有走法 */
function rests(t: number): string[] {
  const n = MT_T - t;
  return Array.from({ length: 1 << n }, (_, i) => Array.from({ length: n }, (_, k) => ((i >> (n - 1 - k)) & 1 ? 'b' : 'g')).join(''));
}

/** 均匀策略下的 V(s)：从这一轮起所有走法的平均回报 */
export function mtTrueValue([t, h]: MtState): number {
  const r = rests(t);
  return r.filter((x) => h + [...x].filter((c) => c === 'g').length >= 2).length / r.length;
}

export function mtTrueAdv([t, h]: MtState, a: string): number {
  const h2 = h + (a === 'g' ? 1 : 0);
  const q = t === MT_T - 1 ? (h2 >= 2 ? 1 : 0) : mtTrueValue([t + 1, h2]);
  return q - mtTrueValue([t, h]);
}

/** 轨迹级（GRPO 不除 std）：回报减组内平均 */
export function mtTrajAdv(returns: number[]): number[] {
  const m = mean(returns);
  return returns.map((r) => r - m);
}

export function mtStepReturns(rewards: number[], gamma: number): number[] {
  const out = new Array<number>(rewards.length).fill(0);
  let g = 0;
  for (let t = rewards.length - 1; t >= 0; t--) {
    g = rewards[t] + gamma * g;
    out[t] = g;
  }
  return out;
}

/** GiGPO 的锚状态：状态 (t, h) 一样的步是一组（不是同一轮的步是一组） */
const anchor = (s: MtState) => s.join(',');

/** GiGPO 的步级优势：状态相同的步放进一组，步级回报减去组内平均；组里只有自己时是 0 */
export function mtGigpoStep(trajs: MtPlay[], gamma = 1): number[][] {
  const groups = new Map<string, number[]>();
  const rets = trajs.map((p) => mtStepReturns(p.rewards, gamma));
  trajs.forEach((p, i) =>
    p.states.forEach((s, t) => {
      const k = anchor(s);
      groups.set(k, [...(groups.get(k) ?? []), rets[i][t]]);
    }),
  );
  return trajs.map((p, i) => p.states.map((s, t) => rets[i][t] - mean(groups.get(anchor(s))!)));
}

/** 轮级 GAE：一轮是一步，最后一轮之后的 V 取 0 */
export function mtTurnGae(rewards: number[], values: number[], gamma: number, lam: number): number[] {
  const adv = new Array<number>(rewards.length).fill(0);
  let nextV = 0;
  let nextA = 0;
  for (let t = rewards.length - 1; t >= 0; t--) {
    const delta = rewards[t] + gamma * nextV - values[t];
    nextA = delta + gamma * lam * nextA;
    adv[t] = nextA;
    nextV = values[t];
  }
  return adv;
}

export function mtBranchAdv(own: number, siblings: number[]): number {
  return own - mean(siblings);
}

/** 示意的 critic：w = 0 时是真的 V，w = 1 时对每个状态都给起点的价值 1/2 */
export function mtCritic(s: MtState, w: number): number {
  return (1 - w) * mtTrueValue(s) + w * mtTrueValue([0, 0]);
}

/** 兄弟分支用的伪随机数：x ← (75x + 74) mod 65537，x < 32769 时是 g */
export function mtSiblings(mMax = MT_M.MAX, seed = 1): string[][][] {
  let x = seed;
  const act = () => {
    x = (75 * x + 74) % 65537;
    return x < 32769 ? 'g' : 'b';
  };
  return MT_GROUP.map(() =>
    Array.from({ length: MT_T }, (_, t) => Array.from({ length: mMax }, () => Array.from({ length: MT_T - t }, act).join(''))),
  );
}

export const MT_SIBLINGS = mtSiblings();

export interface MtOpts {
  lam: number;
  w: number;
  m: number;
}

const ret = (a: string) => sum(mtPlay(a).rewards);

/** 这一组（8 种走法各一条）每条轨迹每一轮的优势 */
export function mtCells(kind: MtKind, { lam, w, m }: MtOpts, group = MT_GROUP): number[][] {
  const trajs = group.map(mtPlay);
  if (kind === 'traj') return mtTrajAdv(trajs.map((p) => sum(p.rewards))).map((x) => new Array<number>(MT_T).fill(x));
  if (kind === 'gigpo') return mtGigpoStep(trajs);
  if (kind === 'gae') return trajs.map((p) => mtTurnGae(p.rewards, p.states.map((s) => mtCritic(s, w)), 1, lam));
  return group.map((a, i) => Array.from({ length: MT_T }, (_, t) => mtBranchAdv(ret(a), MT_SIBLINGS[i][t].slice(0, m).map((c) => ret(a.slice(0, t) + c)))));
}

function compositions(n: number, k: number): number[][] {
  if (k === 1) return [[n]];
  const out: number[][] = [];
  for (let i = 0; i <= n; i++) for (const r of compositions(n - i, k - 1)) out.push([i, ...r]);
  return out;
}

const fact = (n: number): number => (n <= 1 ? 1 : n * fact(n - 1));
const cache = new Map<string, number>();

/** 所有可能的组（或兄弟分支）上精确平均的 (Â − A^π)²：自己是 8 种走法里的任一种、每一轮权重一样，组里另外 G − 1 条独立地采 */
export function mtExactMse(kind: MtKind, { lam, w, m }: MtOpts, G = 8): number {
  const key = kind === 'gae' ? `gae:${lam}:${w}` : kind === 'branch' ? `branch:${m}` : `${kind}:${G}`;
  const hit = cache.get(key);
  if (hit !== undefined) return hit;
  let total = 0;
  const n = MT_GROUP.length;
  for (const own of MT_GROUP) {
    const p = mtPlay(own);
    const target = p.states.map((s, t) => mtTrueAdv(s, own[t]));
    if (kind === 'traj' || kind === 'gigpo') {
      for (const c of compositions(G - 1, n)) {
        const prob = fact(G - 1) / c.reduce((a, x) => a * fact(x), 1) / n ** (G - 1);
        const grp = [own, ...c.flatMap((x, k) => new Array<string>(x).fill(MT_GROUP[k]))];
        const row = kind === 'traj' ? new Array<number>(MT_T).fill(mtTrajAdv(grp.map(ret))[0]) : mtGigpoStep(grp.map(mtPlay))[0];
        total += prob * sum(row.map((x, t) => (x - target[t]) ** 2));
      }
    } else if (kind === 'gae') {
      const row = mtTurnGae(p.rewards, p.states.map((s) => mtCritic(s, w)), 1, lam);
      total += sum(row.map((x, t) => (x - target[t]) ** 2));
    } else {
      for (let t = 0; t < MT_T; t++) {
        const rs = rests(t);
        let acc = 0;
        const idx = new Array<number>(m).fill(0);
        for (let it = 0; it < rs.length ** m; it++) {
          let v = it;
          for (let j = 0; j < m; j++) {
            idx[j] = v % rs.length;
            v = Math.floor(v / rs.length);
          }
          const x = mtBranchAdv(ret(own), idx.map((j) => ret(own.slice(0, t) + rs[j])));
          acc += (x - target[t]) ** 2;
        }
        total += acc / rs.length ** m;
      }
    }
  }
  const out = total / (n * MT_T);
  cache.set(key, out);
  return out;
}

/** 轨迹级和锚状态在 G = 8 时的精确均方误差（5/32 和 5119/49152，单元测试用 mtExactMse 核对）；图里直接用，不在渲染时枚举 */
export const MT_MSE_TRAJ = 5 / 32;
export const MT_MSE_GIGPO = 5119 / 49152;

/** 读数用的均方误差：轨迹级和锚状态用上面两个常数，GAE 和分叉当场算 */
export function mtMse(kind: MtKind, opts: MtOpts): number {
  if (kind === 'traj') return MT_MSE_TRAJ;
  if (kind === 'gigpo') return MT_MSE_GIGPO;
  return mtExactMse(kind, opts);
}

const EPS = 1e-12;

export interface MtSigns {
  /** 真实优势不是 0 的格子里，符号对的 */
  ok: number;
  n: number;
  /** 真实优势是 0 的格子里，拿到非 0 优势的 */
  flatNonZero: number;
  flat: number;
}

export function mtSigns(cells: number[][], group = MT_GROUP): MtSigns {
  const r: MtSigns = { ok: 0, n: 0, flatNonZero: 0, flat: 0 };
  group.forEach((a, i) =>
    mtPlay(a).states.forEach((s, t) => {
      const A = mtTrueAdv(s, a[t]);
      const x = cells[i][t];
      if (Math.abs(A) < EPS) {
        r.flat += 1;
        if (Math.abs(x) > EPS) r.flatNonZero += 1;
      } else {
        r.n += 1;
        if ((A > 0 && x > EPS) || (A < 0 && x < -EPS)) r.ok += 1;
      }
    }),
  );
  return r;
}

export const mtLam = (v: number) => MT_LAM.MIN + v * MT_LAM.STEP;
export const mtW = (v: number) => MT_W.MIN + v * MT_W.STEP;

/** 带符号、两位小数（绝对值四舍五入，正负对称）、真正的负号；0 写成 0 */
export function mtFmt(x: number): string {
  const r = Math.round(Math.abs(x) * 100) / 100;
  if (r < EPS) return '0';
  return `${x > 0 ? '+' : '−'}${r.toFixed(2)}`;
}

export const mtFmt3 = (x: number) => (Math.round(x * 1000) / 1000).toFixed(3);

/** 读数里的代价 */
export function mtCost(kind: MtKind, m: number): string {
  if (kind === 'traj') return '不加 rollout，不要 critic';
  if (kind === 'gigpo') return '不加 rollout，按状态分组';
  if (kind === 'gae') return '要训一个 critic';
  return `每条轨迹多跑 ${6 * m} 轮，要能从中间状态分叉`;
}

/** 格子填充的不透明度：|Â| = 0 时 0.1，|Â| ≥ 1 时 0.4（最实的格子上 --text 在两套配色下都过 4.5:1，单元测试核对） */
export const MT_FILL = { MIN: 0.1, MAX: 0.4 } as const;
export const mtFill = (v: number) => Number((MT_FILL.MIN + (MT_FILL.MAX - MT_FILL.MIN) * Math.min(1, Math.abs(v))).toFixed(3));

/** 几何：左边是走法，中间三列是三轮，右边是回报 R */
export const MTX = { W: 340, H: 264, X0: 48, CW: 84, GAP: 4, Y0: 26, RH: 28, CH: 25, LX: 40, RX: 327 } as const;
export const mtCX = (t: number) => MTX.X0 + t * (MTX.CW + MTX.GAP);
export const mtRY = (i: number) => MTX.Y0 + i * MTX.RH;
