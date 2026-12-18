/**
 * td-q-learning「图示」：Sutton & Barto 第 2 版例 6.2 的随机游走。状态 1 到 5 是 A 到 E，0 和 6 是两头的终止状态；
 * 从 C（3）出发，每步各以 1/2 的概率往左或往右，从 E 往右出去 reward 1，其余 0，γ = 1，真值是 1/6 到 5/6。估计都从 0.5 开始。
 * 三种做法：常数步长的蒙特卡洛（每次访问都更新，回合结束后用这一回合开始时的 V 一起更新）、TD(0)（每步更新）、
 * TD(λ)（每步更新，累积的资格迹：先乘 λ 再给当前状态加 1）。
 * 第 r 次运行（r 从 0 数）用种子 r + 1，每次运行 100 个回合；曲线是 100 次运行的平均。
 * 和 solutions/rl-basics/td_q_learning.py 里随机游走的部分一一对应。
 */
import { mulberry32 } from './mulberry32';

export const RW_STATES = ['A', 'B', 'C', 'D', 'E'] as const;
/** 真值 V(A) 到 V(E) */
export const RW_TRUE = [1, 2, 3, 4, 5].map((i) => i / 6);
export const RW_INIT = 0.5;
export const RW_RUNS = 100;
export const RW_EPISODES = 100;
/** 滑块上的步长 η */
export const RW_ETAS = [0.01, 0.02, 0.03, 0.05, 0.1, 0.15] as const;
export const RW_METHODS = ['mc', 'td', 'trace'] as const;
export type RwMethod = (typeof RW_METHODS)[number];
export const RW_METHOD_LABEL: Record<RwMethod, string> = { mc: '蒙特卡洛', td: 'TD(0)', trace: 'TD(λ)' };
/** 两条参照曲线：蒙特卡洛的 0.02 是例 6.2 的蒙特卡洛步长（0.01 到 0.04）里本图第 100 回合误差最小的一档；TD(0) 的 0.1 是例 6.2 左图单次运行用的步长，第 100 回合不是最小（0.05 更低） */
export const RW_REF = { mc: 0.02, td: 0.1 } as const;
export const RW_INIT_PARAMS = { method: 1, eta: 4, lam: 8, n: 100 } as const;

/** 一个回合经过的状态，从 3 开始，最后一个是终止状态（0 或 6） */
export function rwEpisode(rng: () => number): number[] {
  const states = [3];
  let s = 3;
  while (s > 0 && s < 6) {
    s += rng() < 0.5 ? -1 : 1;
    states.push(s);
  }
  return states;
}

/** 走进 t 的 reward */
const reward = (t: number) => (t === 6 ? 1 : 0);

/** 常数步长的蒙特卡洛：回合的回报 G（γ = 1，就是最后有没有从右边出去），每次访问都朝 G 挪 η；更新量用回合开始时的 V 算 */
export function rwMc(V: number[], ep: number[], eta: number): number[] {
  const G = reward(ep[ep.length - 1]);
  const d = V.map(() => 0);
  for (const s of ep.slice(0, -1)) d[s] += eta * (G - V[s]);
  return V.map((v, i) => v + d[i]);
}

/** TD(0)：每走一步，V(s) 朝 r + V(s′) 挪 η */
export function rwTd0(V: number[], ep: number[], eta: number): number[] {
  const W = [...V];
  for (let i = 0; i + 1 < ep.length; i++) {
    const s = ep[i];
    const t = ep[i + 1];
    W[s] += eta * (reward(t) + W[t] - W[s]);
  }
  return W;
}

/** TD(λ)，累积的资格迹：每步先把迹乘 λ（γ = 1），当前状态加 1，再按 η δ e 更新所有状态 */
export function rwTdLambda(V: number[], ep: number[], eta: number, lam: number): number[] {
  const W = [...V];
  const e = V.map(() => 0);
  for (let i = 0; i + 1 < ep.length; i++) {
    const s = ep[i];
    const t = ep[i + 1];
    const delta = reward(t) + W[t] - W[s];
    for (let j = 0; j < e.length; j++) e[j] *= lam;
    e[s] += 1;
    for (let j = 0; j < W.length; j++) W[j] += eta * delta * e[j];
  }
  return W;
}

/** 5 个状态上的均方根误差 */
export function rwRms(V: number[]): number {
  let sq = 0;
  for (let i = 0; i < 5; i++) sq += (V[i + 1] - RW_TRUE[i]) ** 2;
  return Math.sqrt(sq / 5);
}

export interface RwRun {
  /** 第 0 到 100 回合后的 RMS 误差，100 次运行的平均 */
  curve: number[];
  /** 第 1 次运行（种子 1）第 0 到 100 回合后的 V(A) 到 V(E) */
  first: number[][];
}

const cache = new Map<string, RwRun>();

/** 一种做法、一个步长（TD(λ) 再加 λ）下的 100 次运行 */
export function rwRun(method: RwMethod, eta: number, lam = 0): RwRun {
  const key = `${method} ${eta} ${method === 'trace' ? lam : ''}`;
  const hit = cache.get(key);
  if (hit) return hit;
  const curve = new Array<number>(RW_EPISODES + 1).fill(0);
  const first: number[][] = [];
  for (let r = 0; r < RW_RUNS; r++) {
    const rng = mulberry32(r + 1);
    let V = [0, ...RW_TRUE.map(() => RW_INIT), 0];
    curve[0] += rwRms(V);
    if (r === 0) first.push(V.slice(1, 6));
    for (let k = 1; k <= RW_EPISODES; k++) {
      const ep = rwEpisode(rng);
      V = method === 'mc' ? rwMc(V, ep, eta) : method === 'td' ? rwTd0(V, ep, eta) : rwTdLambda(V, ep, eta, lam);
      curve[k] += rwRms(V);
      if (r === 0) first.push(V.slice(1, 6));
    }
  }
  const out = { curve: curve.map((c) => c / RW_RUNS), first };
  cache.set(key, out);
  return out;
}

/** 几何（viewBox 320 × 196）：左边是第 1 次运行的估计，右边是 RMS 误差的曲线，最下面一行是图例 */
export const RW = {
  W: 320,
  H: 196,
  /** 两个面板共用的纵轴：底 Y0、顶 Y1 */
  Y0: 150,
  Y1: 24,
  /** 左面板：5 个状态的横坐标从 LX0 到 LX1，纵轴 0 到 1 */
  LX0: 34,
  LX1: 130,
  /** 右面板：回合 0 到 100 从 RX0 到 RX1，纵轴 0 到 RMS_MAX */
  RX0: 182,
  RX1: 310,
  RMS_MAX: 0.25,
  LEGEND_Y: 184,
} as const;

export const rwStateX = (i: number): number => RW.LX0 + ((RW.LX1 - RW.LX0) * i) / 4;
export const rwValueY = (v: number): number => RW.Y0 - (RW.Y0 - RW.Y1) * Math.min(1, Math.max(0, v));
export const rwEpisodeX = (k: number): number => RW.RX0 + ((RW.RX1 - RW.RX0) * k) / RW_EPISODES;
export const rwRmsY = (e: number): number => RW.Y0 - ((RW.Y0 - RW.Y1) * Math.min(RW.RMS_MAX, e)) / RW.RMS_MAX;

const r2 = (x: number) => Math.round(x * 100) / 100;

/** 曲线的 path：第 0 到 n 回合（n 默认 100） */
export function rwCurvePath(curve: number[], n = RW_EPISODES): string {
  return curve
    .slice(0, n + 1)
    .map((e, k) => `${k === 0 ? 'M' : 'L'}${r2(rwEpisodeX(k))} ${r2(rwRmsY(e))}`)
    .join(' ');
}

/** 5 个点连起来的 path（左面板） */
export function rwValuesPath(vs: number[]): string {
  return vs.map((v, i) => `${i === 0 ? 'M' : 'L'}${r2(rwStateX(i))} ${r2(rwValueY(v))}`).join(' ');
}

export const rwFmt = (x: number): string => x.toFixed(3);
export const rwFmt2 = (x: number): string => x.toFixed(2);
