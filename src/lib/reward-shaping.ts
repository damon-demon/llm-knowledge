/**
 * reward-shaping 页「图示」的网格世界：5 × 5，格子按行编号 0 到 24，目标 (0, 2)、起点 (4, 2)、奖励格 (3, 1)。
 * 确定的移动（上、下、左、右，出界留在原地），走进目标得 1，目标是终止状态（之后没有 reward）。
 * 三种 shaping：不加；势函数 Φ(s) = −k·d(s)（d 是到目标的曼哈顿距离，附加项 γΦ(s′) − Φ(s)）；每走到奖励格一次给 k、可以反复领取。
 * 值迭代、最优动作的集合、从起点出发的轨迹和 solutions/rl-gym/reward_shaping.py 是同一套。
 */

export const SH_N = 5;
export const SH_S = SH_N * SH_N;
export const SH_GOAL = 2;
export const SH_START = 22;
export const SH_BONUS = 16;
/** 上、下、左、右（和 mdp_bellman.py 一样的顺序；并列时取靠前的） */
export const SH_MOVES = [
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
] as const;
export const SH_KINDS = ['none', 'potential', 'bonus'] as const;
export type ShKind = (typeof SH_KINDS)[number];
export const SH_KIND_LABEL: Record<ShKind, string> = { none: '不加', potential: '势函数', bonus: '奖励格' };
/** 系数 k 和 γ 的滑块：都按格点取值，滑块的值是格点的编号 */
export const SH_K = { MIN: 0, MAX: 0.5, STEP: 0.05, INIT: 0.2 } as const;
export const SH_GAMMA = { MIN: 0.5, MAX: 0.95, STEP: 0.05, INIT: 0.9 } as const;
/** Q 值离最大值不到 SH_TOL 的动作都算最优 */
export const SH_TOL = 1e-9;

export const shRow = (s: number) => Math.floor(s / SH_N);
export const shCol = (s: number) => s % SH_N;

/** 从 s 朝方向 a 走一格，出界就留在原地；目标是终止状态，留在原地 */
export function shNext(s: number, a: number): number {
  if (s === SH_GOAL) return s;
  const r = shRow(s) + SH_MOVES[a][0];
  const c = shCol(s) + SH_MOVES[a][1];
  return r >= 0 && r < SH_N && c >= 0 && c < SH_N ? r * SH_N + c : s;
}

/** 到目标的曼哈顿距离 */
export const shDist = (s: number) => Math.abs(shRow(s) - shRow(SH_GOAL)) + Math.abs(shCol(s) - shCol(SH_GOAL));

/** 势函数 Φ(s) = −k·d(s)，目标上是 0 */
export const shPhi = (s: number, k: number) => -k * shDist(s);

/** 这一种 shaping 下的 r′(s, a)：原来的 reward（走进目标得 1）加上附加项；终止状态之后没有 reward */
export function shReward(kind: ShKind, k: number, gamma: number): number[][] {
  return Array.from({ length: SH_S }, (_, s) =>
    SH_MOVES.map((_, a) => {
      if (s === SH_GOAL) return 0;
      const t = shNext(s, a);
      const base = t === SH_GOAL ? 1 : 0;
      if (kind === 'potential') return base + gamma * shPhi(t, k) - shPhi(s, k);
      if (kind === 'bonus') return base + (t === SH_BONUS ? k : 0);
      return base;
    }),
  );
}

export interface ShSolution {
  V: number[];
  Q: number[][];
  /** best[s][a]：a 是不是 s 的最优动作 */
  best: boolean[][];
}

/** 值迭代：V ← max_a r′(s, a) + γV(s′)，残差小于 1e-12 就停；再算 Q，离最大值不到 SH_TOL 的动作都算最优 */
export function shSolve(r: number[][], gamma: number): ShSolution {
  let V = new Array<number>(SH_S).fill(0);
  for (let it = 0; it < 100_000; it++) {
    const next = V.map((_, s) => Math.max(...SH_MOVES.map((_, a) => r[s][a] + gamma * V[shNext(s, a)])));
    const res = Math.max(...next.map((v, s) => Math.abs(v - V[s])));
    V = next;
    if (res < 1e-12) break;
  }
  const Q = V.map((_, s) => SH_MOVES.map((_, a) => r[s][a] + gamma * V[shNext(s, a)]));
  const best = Q.map((q) => q.map((x) => x >= Math.max(...q) - SH_TOL));
  return { V, Q, best };
}

/** 最优动作的集合和不加 shaping 时不一样的格子（不算目标） */
export function shChanged(best: boolean[][], best0: boolean[][]): number[] {
  return best.flatMap((b, s) => (s !== SH_GOAL && b.some((x, a) => x !== best0[s][a]) ? [s] : []));
}

/** 第一个最优动作（上、下、左、右里靠前的） */
export const shFirst = (b: boolean[]) => b.indexOf(true);

/** 从起点按最优动作走：走到目标就停，回到走过的格子也停（之后一直绕圈） */
export function shPath(best: boolean[][]): { path: number[]; reached: boolean } {
  const path = [SH_START];
  let s = SH_START;
  for (let i = 0; i < 50; i++) {
    s = shNext(s, shFirst(best[s]));
    const loop = path.includes(s);
    path.push(s);
    if (s === SH_GOAL || loop) break;
  }
  return { path, reached: s === SH_GOAL };
}

export interface ShResult extends ShSolution {
  kind: ShKind;
  k: number;
  gamma: number;
  changed: number[];
  path: number[];
  reached: boolean;
  /** 走到目标用的步数；走不到是 null */
  steps: number | null;
  /** 原始回报：按原来的 reward（只有走进目标的 1）算的折扣回报 */
  original: number;
  /** shaping 以后起点的 V′ */
  shaped: number;
}

export function shResult(kind: ShKind, k: number, gamma: number): ShResult {
  const sol = shSolve(shReward(kind, k, gamma), gamma);
  const base = shSolve(shReward('none', 0, gamma), gamma);
  const { path, reached } = shPath(sol.best);
  const steps = reached ? path.length - 1 : null;
  return {
    ...sol,
    kind,
    k,
    gamma,
    changed: shChanged(sol.best, base.best),
    path,
    reached,
    steps,
    original: steps === null ? 0 : gamma ** (steps - 1),
    shaped: sol.V[SH_START],
  };
}

/** 最多三位小数，去掉末尾的 0 */
export const shFmt = (x: number) => String(Number(x.toFixed(3)) || 0);
/** 滑块的格点编号 → 值 */
export const shK = (i: number) => +(SH_K.MIN + i * SH_K.STEP).toFixed(2);
export const shGamma = (i: number) => +(SH_GAMMA.MIN + i * SH_GAMMA.STEP).toFixed(2);

const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
const sup = (n: number) => [...String(n)].map((d) => SUP[+d]).join('');
/** γ 的 n 次方写成文字：γ⁰ 写 1，γ¹ 写 γ */
export const shPow = (n: number) => (n === 0 ? '1' : n === 1 ? 'γ' : `γ${sup(n)}`);
const DIRS = ['上面', '下面', '左边', '右边'];

export interface ShRow {
  /** 联动 key；没有就是 null */
  key: string | null;
  /** b[data-v] 的名字 */
  v: string;
  pre: string;
  val: string;
  post: string;
}

/** 读数的四行：最优策略变了几个格子、从起点出发怎样走、原始回报、shaping 以后起点的 V′ */
export function shReadout(res: ShResult): ShRow[] {
  const { kind, k, changed, steps, original, shaped, path } = res;
  const n = changed.length;
  const same: ShRow =
    n === 0
      ? { key: 'same', v: 'changed', pre: '最优策略：和不加 shaping 时一样，', val: '0', post: ' 个格子变了' }
      : { key: 'same', v: 'changed', pre: '最优策略：有 ', val: String(n), post: ' 个格子的最优动作和不加 shaping 时不同' };
  let walk: ShRow;
  let loop = '';
  if (steps !== null) walk = { key: 'path', v: 'steps', pre: '从起点出发：', val: String(steps), post: ' 步走到目标' };
  else {
    const i = path.indexOf(path[path.length - 1]);
    const dir = SH_MOVES.findIndex((_, m) => shNext(path[i], m) === path[i + 1]);
    const where = path[i] === SH_BONUS ? `步走到奖励格，之后在它和${DIRS[dir]}一格之间来回` : `步以后在两个格子之间来回`;
    walk = { key: 'path', v: 'steps', pre: '从起点出发：走不到目标，第 ', val: String(i), post: ` ${where}` };
    loop = `${shPow(i - 1)}k/(1 − γ²)`;
  }
  const orig: ShRow =
    steps !== null
      ? { key: null, v: 'orig', pre: `原始回报（只算走进目标的 1）：${shPow(steps - 1)} = `, val: shFmt(original), post: '' }
      : { key: null, v: 'orig', pre: '原始回报（只算走进目标的 1）：', val: '0', post: '，永远走不到目标' };
  const pre = 'shaping 以后起点的 V′：';
  let after: ShRow;
  if (kind === 'potential') after = { key: 'phi', v: 'shaped', pre, val: shFmt(shaped), post: ` = 原始回报 − Φ(起点) = ${shFmt(original)} + ${shFmt(-shPhi(SH_START, k))}` };
  else if (kind === 'bonus')
    after = steps === null ? { key: 'bonus', v: 'shaped', pre, val: shFmt(shaped), post: ` = ${loop}，每两步领一次奖励格` } : { key: 'bonus', v: 'shaped', pre, val: shFmt(shaped), post: '，和原始回报一样（这条路不经过奖励格）' };
  else after = { key: null, v: 'shaped', pre, val: shFmt(shaped), post: '，和原始回报一样' };
  return [same, walk, orig, after];
}

/** 图的几何：每格 CELL，网格左上角 (X0, Y0) */
/** 箭头从格子中心往上 AY 处起画，长 ARROW[0] 到 ARROW[1]（再加 4 的箭头）；轨迹走箭头的起点；V′ 写在中心往下 VY 处 */
export const SHX = { W: 300, H: 300, X0: 10, Y0: 10, CELL: 56, AY: -6, ARROW: [4, 13] as const, VY: 20 } as const;
export const shCX = (s: number) => SHX.X0 + shCol(s) * SHX.CELL + SHX.CELL / 2;
export const shCY = (s: number) => SHX.Y0 + shRow(s) * SHX.CELL + SHX.CELL / 2;
