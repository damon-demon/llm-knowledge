/**
 * fault-tolerance 的图（示意）：checkpoint 间隔和损失。N 张卡、每张卡平均 M₁ 出一次故障（彼此独立、按指数分布）时，整个任务平均 M = M₁/N 出一次故障。
 * 每算 τ 存一次 checkpoint，训练停 δ（下面的 δ 是每次保存训练停的时间）；出故障时丢掉上次保存以后算的，再花 R 重启。曲线按指数分布的故障算
 * （1302.3752 v2 §3 写的 Daly 2006 的式 (20)，保存和重启的时候也可能出故障）：算 τ 的期望墙钟时间是 M e^{R/M}(e^{(τ+δ)/M} − 1)，
 * 损失（墙钟时间里没在做有用计算的比例）是 1 − τ / (M e^{R/M}(e^{(τ+δ)/M} − 1))。
 * 最低点满足 e^{(τ+δ)/M}(1 − τ/M) = 1，和 R 无关（本页推的），用二分法解。Young 的一阶近似是 τ* = √(2δM)，这时一阶估的损失是 √(2δ/M) + R/M。
 * 三种保存方式（常数是示意）：同步保存停 δ（滑块上的保存时间）、从存储重启 R；异步保存只停拷到主机内存的 0.1 分钟，后台写存储要 w（也取滑块上的保存时间），下一次保存要等它写完，所以 τ ≥ w
 * （写的时候出故障、这一份还没写完的损失不计），也从存储重启 R；内存副本也只停 0.1 分钟，从别的节点的内存恢复，重启 1 分钟。时间都按分钟。
 */
/** 卡数的五档 */
export const CK_NS: readonly number[] = [1000, 3000, 10000, 30000, 100000];
/** 每张卡的平均无故障时间（小时）的三档 */
export const CK_M1S: readonly number[] = [30000, 50000, 100000];
/** 滑块「保存时间 δ」的四档（分钟）：同步保存时训练停这么久（δ），异步保存时后台写这么久（w） */
export const CK_DELTAS: readonly number[] = [0.5, 1, 2, 5];
/** 从存储重启的时间 R（分钟）的三档：同步保存和异步保存都从存储里读 checkpoint */
export const CK_RESTARTS: readonly number[] = [5, 10, 20];
/** 四个滑块的初值（档的序号）：10,000 张卡、每张卡 30,000 小时、保存 1 分钟、重启 10 分钟，M = 3 小时 */
export const CK_INIT = { n: 2, m1: 0, d: 1, r: 1 } as const;
/** 异步保存和内存副本只停拷到主机内存的那一下（分钟） */
export const CK_STALL = 0.1;
/** 内存副本从别的节点的内存里恢复，重启只要 1 分钟 */
export const CK_RESTART_MEM = 1;

export type CkKey = 'sync' | 'async' | 'mem';
export const CK_KEYS: readonly CkKey[] = ['sync', 'async', 'mem'];
export const CK_NAMES: Record<CkKey, string> = { sync: '同步保存', async: '异步保存', mem: '内存副本' };

/** 一种保存方式：训练停多久、重启多久、后台写多久（下一次保存要等它写完） */
export interface CkSave {
  stall: number;
  restart: number;
  write: number;
}
export function ckSave(key: CkKey, delta: number, restart: number): CkSave {
  checkPos('the save time δ', delta);
  checkNonNeg('the restart time R', restart);
  if (key === 'sync') return { stall: delta, restart, write: 0 };
  if (key === 'async') return { stall: CK_STALL, restart, write: delta };
  if (key === 'mem') return { stall: CK_STALL, restart: CK_RESTART_MEM, write: 0 };
  throw new Error(`the way to save is sync, async or mem, got ${key}`);
}

function checkPos(name: string, x: number) {
  if (!(typeof x === 'number' && Number.isFinite(x) && x > 0)) throw new Error(`${name} must be a positive finite number, got ${x}`);
}
function checkNonNeg(name: string, x: number) {
  if (!(typeof x === 'number' && Number.isFinite(x) && x >= 0)) throw new Error(`${name} must be a non-negative finite number, got ${x}`);
}

/** 整个任务的平均无故障时间：N 张卡各自独立、按指数分布出故障时是 M₁/N（单位和 M₁ 一样） */
export function ckJobMtbf(m1: number, n: number): number {
  checkPos('the per-GPU mean time between failures', m1);
  if (!(Number.isSafeInteger(n) && n > 0)) throw new Error(`the GPU count N must be a positive integer, got ${n}`);
  return m1 / n;
}

/** Young 的一阶近似：τ* = √(2δM) */
export function ckYoung(delta: number, mtbf: number): number {
  checkPos('the save time δ', delta);
  checkPos('the mean time between failures M', mtbf);
  return Math.sqrt(2 * delta * mtbf);
}

/** 一阶估的损失：δ/τ + τ/(2M) + R/M（保存的停顿、平均丢半个间隔、重启） */
export function ckFirstOrder(tau: number, delta: number, mtbf: number, restart: number): number {
  checkPos('the interval τ', tau);
  checkPos('the save time δ', delta);
  checkPos('the mean time between failures M', mtbf);
  checkNonNeg('the restart time R', restart);
  return delta / tau + tau / (2 * mtbf) + restart / mtbf;
}

/** 按指数分布的故障算的损失：1 − τ / (M e^{R/M}(e^{(τ+δ)/M} − 1))；异步保存要 τ ≥ 写一次的时间 */
export function ckLost(tau: number, mtbf: number, stall: number, restart: number, write = 0): number {
  checkPos('the interval τ', tau);
  checkPos('the mean time between failures M', mtbf);
  checkPos('the stall', stall);
  checkNonNeg('the restart time R', restart);
  checkNonNeg('the write time', write);
  if (tau < write) throw new Error(`an async save needs the interval τ to be at least the write time, got τ = ${tau}, write = ${write}`);
  const wait = Math.expm1((tau + stall) / mtbf);
  const down = Math.exp(restart / mtbf);
  return 1 - tau / (mtbf * down * wait);
}

/** 损失最低的间隔：解 u + ln(1 − u) = −stall/M（u = τ/M，二分法），再和写一次的时间取大的 */
export function ckBest(mtbf: number, stall: number, write = 0): number {
  checkPos('the mean time between failures M', mtbf);
  checkPos('the stall', stall);
  checkNonNeg('the write time', write);
  const x = stall / mtbf;
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 200; i++) {
    const mid = (lo + hi) / 2;
    if (mid === lo || mid === hi) break;
    if (mid + Math.log1p(-mid) + x > 0) lo = mid;
    else hi = mid;
  }
  return Math.max(((lo + hi) / 2) * mtbf, write);
}

/** 时间的读数：三位有效数字的分钟；只收 [0.01, 999.5)（再大 toPrecision(3) 就写成 1.00e+3） */
export function ckMin(t: number): string {
  if (!(t >= 0.01 && t < 999.5)) throw new Error(`a time in [0.01, 999.5) minutes, got ${t}`);
  return `${t.toPrecision(3)}\u00a0分钟`;
}
/** 比例的读数：三位有效数字的百分数；百分数只收 [0.001, 999.5)（一阶估的损失可以超过 100%） */
export function ckPct(r: number): string {
  const p = 100 * r;
  if (!(p >= 0.001 && p < 999.5)) throw new Error(`a share whose percentage is in [0.001, 999.5), got ${r}`);
  return `${p.toPrecision(3)}%`;
}
/** 整个任务的平均无故障时间：不到 60 分钟写分钟，再长写小时，都是三位有效数字；只收 [1, 59970) 分钟 */
export function ckMtbf(minutes: number): string {
  if (!(minutes >= 1 && minutes < 59970)) throw new Error(`a mean time between failures in [1, 59970) minutes, got ${minutes}`);
  return minutes < 60 ? `${minutes.toPrecision(3)}\u00a0分钟` : `${(minutes / 60).toPrecision(3)}\u00a0小时`;
}
/** 整数每三位加一个逗号：10000 写成 10,000 */
export function ckInt(n: number): string {
  if (!(Number.isSafeInteger(n) && n >= 0)) throw new Error(`a non-negative safe integer, got ${n}`);
  return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
}

export interface CkReadouts {
  n: string;
  m1: string;
  d: string;
  r: string;
  mtbf: string;
  syncYoung: string;
  syncFirst: string;
  syncBest: string;
  syncLost: string;
  asyncYoung: string;
  asyncFirst: string;
  asyncBest: string;
  asyncLost: string;
  memYoung: string;
  memFirst: string;
  memBest: string;
  memLost: string;
  /** 异步保存的最低点是不是被写一次的时间顶住了（Young 的 τ* 和曲线自己的最低点都比写一次还短） */
  bound: string;
}
/** 读数：四个滑块的档（序号）给出整个任务的平均无故障时间，和每种保存方式的 Young 的 τ*、一阶估的损失、曲线的最低点和那里的损失 */
export function ckReadouts(ni: number, mi: number, di: number, ri: number): CkReadouts {
  const n = CK_NS[ni];
  const m1 = CK_M1S[mi];
  const delta = CK_DELTAS[di];
  const restart = CK_RESTARTS[ri];
  if (n === undefined) throw new Error(`the GPU slider is an integer in [0, 4], got ${ni}`);
  if (m1 === undefined) throw new Error(`the failure-interval slider is an integer in [0, 2], got ${mi}`);
  if (delta === undefined) throw new Error(`the save-time slider is an integer in [0, 3], got ${di}`);
  if (restart === undefined) throw new Error(`the restart slider is an integer in [0, 2], got ${ri}`);
  const mtbf = ckJobMtbf(60 * m1, n);
  const out: Record<string, string> = { n: ckInt(n), m1: ckInt(m1), d: String(delta), r: String(restart), mtbf: ckMtbf(mtbf) };
  let bound = false;
  for (const k of CK_KEYS) {
    const s = ckSave(k, delta, restart);
    const young = ckYoung(s.stall, mtbf);
    const best = ckBest(mtbf, s.stall, s.write);
    if (k === 'async') bound = best === s.write;
    out[`${k}Young`] = ckMin(young);
    out[`${k}First`] = ckPct(ckFirstOrder(young, s.stall, mtbf, s.restart));
    out[`${k}Best`] = ckMin(best);
    out[`${k}Lost`] = ckPct(ckLost(best, mtbf, s.stall, s.restart, s.write));
  }
  out.bound = String(bound);
  return out as unknown as CkReadouts;
}

export const CKX = {
  W: 400,
  H: 230,
  /** 画图区：横轴 log₁₀(τ/分钟) 从 −1 到 3（0.1 到 1000 分钟），纵轴 log₁₀(损失) 从 −2.5 到 0（约 0.32% 到 100%；所有设置下最低的损失约 0.59%） */
  X0: 44,
  PW: 340,
  Y0: 24,
  PH: 138,
  XMIN: -1,
  XMAX: 3,
  YMIN: -2.5,
  YMAX: 0,
  /** 每十倍 40 个采样点 */
  PER_DECADE: 40,
  /** 热区：每条线上下各 6，碰到相邻的线就剪到两条线的中点，也不出画图区的上沿（最低的损失约 0.59%，线离下沿总在 6 以外） */
  HB: 6,
  /** 最低点的圆半径；Young 的三角尖朝下、尖落在曲线上，半宽和高 */
  DOT_R: 3.5,
  TRI_W: 4,
  TRI_H: 7,
  TITLE_Y: 14,
  TICK_Y: 173,
  NAME_Y: 186,
  LEGEND_Y: 204,
  LEGEND_Y2: 221,
  SWATCH_W: 12,
} as const;

const fix = (x: number) => Number(x.toFixed(2));
/** 横坐标：间隔 τ（分钟，对数） */
export function ckxX(tau: number): number {
  if (!(tau >= 10 ** CKX.XMIN && tau <= 10 ** CKX.XMAX)) throw new Error(`an interval in [0.1, 1000] minutes, got ${tau}`);
  return fix(CKX.X0 + ((Math.log10(tau) - CKX.XMIN) * CKX.PW) / (CKX.XMAX - CKX.XMIN));
}
/** 纵坐标：损失（对数） */
export function ckxY(share: number): number {
  if (!(share >= 10 ** CKX.YMIN && share <= 10 ** CKX.YMAX)) throw new Error(`a share in [10^-2.5, 1], got ${share}`);
  return fix(CKX.Y0 + ((CKX.YMAX - Math.log10(share)) * CKX.PH) / (CKX.YMAX - CKX.YMIN));
}

/** 三条线共用的采样点：τ = 10^(−1 + i/40)，i = 0 到 160，再加上滑块上的保存时间（异步保存写一次的时间 w，它的起点），从小到大 */
export function ckxTaus(delta: number): number[] {
  checkPos('the save time δ', delta);
  const n = (CKX.XMAX - CKX.XMIN) * CKX.PER_DECADE;
  const taus = Array.from({ length: n + 1 }, (_, i) => 10 ** (CKX.XMIN + i / CKX.PER_DECADE));
  if (!taus.includes(delta)) taus.push(delta);
  return taus.sort((a, b) => a - b);
}
/** 一条曲线的采样点 [τ, 损失]；异步保存只取 τ ≥ 写一次的时间 */
export function ckxCurve(key: CkKey, mtbf: number, delta: number, restart: number): [number, number][] {
  const s = ckSave(key, delta, restart);
  return ckxTaus(delta)
    .filter((t) => t >= s.write)
    .map((t) => [t, ckLost(t, mtbf, s.stall, s.restart, s.write)]);
}
export function ckxPoints(key: CkKey, mtbf: number, delta: number, restart: number): string {
  return ckxCurve(key, mtbf, delta, restart)
    .map(([t, l]) => `${ckxX(t)},${ckxY(l)}`)
    .join(' ');
}
/**
 * 三条线的热区：每条线在它的每个采样点上下各 HB，和相邻的线靠得更近时剪到两条线的中点，也不出画图区的上沿（下沿用不着剪，线离它总在 HB 以外，单元测试核对）。
 * 三条线不相交（同一个 τ 上同步保存的损失最大，内存副本的最小），又用同一组采样点，所以三块热区互不重叠；几条线挤在一起的地方热区的宽是 0。
 */
export function ckxBands(mtbf: number, delta: number, restart: number): Record<CkKey, string> {
  const r3 = (v: number) => Number(v.toFixed(3));
  const ys = {} as Record<CkKey, Map<number, number>>;
  for (const k of CK_KEYS) ys[k] = new Map(ckxCurve(k, mtbf, delta, restart).map(([t, l]) => [t, ckxY(l)]));
  const out = {} as Record<CkKey, string>;
  for (const k of CK_KEYS) {
    const top: [number, number][] = [];
    const bot: [number, number][] = [];
    for (const [t, y] of ys[k]) {
      const others = CK_KEYS.filter((o) => o !== k)
        .map((o) => ys[o].get(t))
        .filter((v): v is number => v !== undefined);
      const x = ckxX(t);
      top.push([x, r3(Math.max(y - CKX.HB, CKX.Y0, ...others.filter((v) => v <= y).map((v) => (v + y) / 2)))]);
      bot.push([x, r3(Math.min(y + CKX.HB, ...others.filter((v) => v >= y).map((v) => (v + y) / 2)))]);
    }
    out[k] = [...top, ...bot.reverse()].map(([x, y]) => `${x},${y}`).join(' ');
  }
  return out;
}

export interface CkMarks {
  /** 最低点 */
  best: { x: number; y: number };
  /** Young 的 τ* 落在曲线上的位置；异步保存的 τ* 比写一次还短时不在曲线上，不画（null） */
  young: { x: number; y: number } | null;
}
/** 每条线上的两个点：最低点和 Young 的 τ* */
export function ckxMarks(key: CkKey, mtbf: number, delta: number, restart: number): CkMarks {
  const s = ckSave(key, delta, restart);
  const best = ckBest(mtbf, s.stall, s.write);
  const young = ckYoung(s.stall, mtbf);
  const at = (t: number) => ({ x: ckxX(t), y: ckxY(ckLost(t, mtbf, s.stall, s.restart, s.write)) });
  return { best: at(best), young: young < s.write ? null : at(young) };
}
/** Young 的三角：尖朝下落在 (x, y)，底边在上面 TRI_H 处 */
export function ckxTri(x: number, y: number): string {
  return [
    [x - CKX.TRI_W, y - CKX.TRI_H],
    [x + CKX.TRI_W, y - CKX.TRI_H],
    [x, y],
  ]
    .map(([a, b]) => `${fix(a)},${fix(b)}`)
    .join(' ');
}

/**
 * 三组记号的画法次序：损失最小的内存副本先画，同步保存最后画。三角的尖落在自己的线上、身子朝上（损失大的一边），
 * 所以上面那条线的记号盖在下面那条线的三角上；反过来，下面那条线的记号盖不住上面那条线的圆（单元测试在 180 种设定上核对）。
 */
export const CKX_MARK_ORDER: readonly CkKey[] = ['mem', 'async', 'sync'];

export interface CkPt {
  x: number;
  y: number;
}
/**
 * 圆心 p 的圆被 p、q 连线的中垂线切开以后 p 这一边的形状（SVG path 的 d）：从弦的一端沿大弧走到另一端再连回来。
 * 两个圆一样大，所以两块共用同一条弦；圆心离弦半个圆心距，留在自己这一边。
 */
export function ckxDotCut(p: CkPt, q: CkPt): string {
  const d = Math.hypot(q.x - p.x, q.y - p.y);
  if (!(d > 0 && d < 2 * CKX.DOT_R)) throw new Error(`a cut dot needs the two centres apart and closer than ${2 * CKX.DOT_R}, got ${d}`);
  const [ux, uy] = [(q.x - p.x) / d, (q.y - p.y) / d];
  const [mx, my] = [(p.x + q.x) / 2, (p.y + q.y) / 2];
  const c = Math.sqrt(CKX.DOT_R ** 2 - (d / 2) ** 2);
  // 从 M − c·(u_y, −u_x) 沿大弧（large-arc 1、sweep 1）走到 M + c·(u_y, −u_x)：按 SVG 的弧线公式圆心是 M − (d/2)·u，正好是 p
  return `M ${fix(mx - c * uy)} ${fix(my + c * ux)} A ${CKX.DOT_R} ${CKX.DOT_R} 0 1 1 ${fix(mx + c * uy)} ${fix(my - c * ux)} Z`;
}
/**
 * 三个最低点的圆：和别的圆不叠时画整圆（null）；两个圆心隔得比直径近时（图的 180 种设定里有 32 种，都是异步保存和内存副本）两个都画成 ckxDotCut，
 * 各占中垂线自己的一边，圆心露在外面，指着它亮的是它自己那一组。一个圆同时叠上另外两个时切不开，报错（图里没有）。
 */
export function ckxDotCuts(best: Record<CkKey, CkPt>): Record<CkKey, string | null> {
  const out = {} as Record<CkKey, string | null>;
  for (const k of CK_KEYS) {
    const near = CK_KEYS.filter((o) => o !== k && Math.hypot(best[o].x - best[k].x, best[o].y - best[k].y) < 2 * CKX.DOT_R);
    if (near.length > 1) throw new Error(`the optimum dot of ${k} overlaps both other dots`);
    out[k] = near.length === 1 ? ckxDotCut(best[k], best[near[0]]) : null;
  }
  return out;
}
