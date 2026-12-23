/**
 * collectives-ddp 的图（示意）：两级的 α-β 模型下三种 all-reduce 的时间，和 64 卡上 DDP 的桶怎样和反向重叠。
 * 每个节点 g = 8 张卡、共 N/g 个节点，每张卡有自己的一条跨节点链路。一条消息在节点内要 α_i = 2 µs 加上每 MiB 5 µs，
 * 跨节点要 α_o = 20 µs 加上每 MiB 30 µs（β 按每 MiB 的微秒数写；常数是示意，不是哪一种硬件的实测）。M 是每张卡上要 all-reduce 的字节数（MiB）。
 * ring 是一个串起所有 N 张卡的环，每一步每张卡发 M/N，要等环上跨节点的那一跳，共 2(N − 1)(α_o + Mβ_o/N)。
 * recursive doubling 第 k 步和 rank ^ 2^k 交换整条消息、相加；前 log₂g 步的伙伴在同一个节点里，后 log₂(N/g) 步跨节点，共
 * log₂g·(α_i + Mβ_i) + log₂(N/g)·(α_o + Mβ_o)。
 * 分层是节点内 ring reduce-scatter，再在 g 个跨节点的 ring 上各 all-reduce 自己那 M/g，最后节点内 ring all-gather，共
 * 2(g − 1)(α_i + Mβ_i/g) + 2(N/g − 1)(α_o + Mβ_o/N)。
 * 右边的 DDP：梯度按反向里就绪的顺序（12 个张量，一层的 MLP 16 MiB、attention 8 MiB，共 6 层 144 MiB）装桶，一个桶装进整个张量、装到不小于上限就关上；
 * 反向每 MiB 梯度 30 µs，一个桶的梯度全部算完就开始 all-reduce，用 64 卡上三种里最快的那种，通信排成一队：开始 = max(就绪, 上一个桶结束)。
 */
export const CL_G = 8;
/** 节点内、跨节点的 α（µs）和 β（每 MiB 的 µs） */
export const CL_ALPHA_I = 2;
export const CL_BETA_I = 5;
export const CL_ALPHA_O = 20;
export const CL_BETA_O = 30;
/** 卡数的七档：2 到 128 个节点 */
export const CL_NS: readonly number[] = [16, 32, 64, 128, 256, 512, 1024];
/** 桶的上限（MiB）的五档；25 是 `torch` 2.12.0 和 2.15.0 的 DDP 的默认值 */
export const CL_CAPS: readonly number[] = [4, 16, 25, 64, 256];
/** 两个滑块的初值（档的序号，0 起）：64 卡，桶的上限 25 MiB */
export const CL_INIT = { n: 2, cap: 2 } as const;
/** 右边的玩具模型：梯度就绪的顺序（反向从最后一层往前），每层先 MLP（16 MiB）、再 attention（8 MiB） */
export const CL_SIZES: readonly number[] = [16, 8, 16, 8, 16, 8, 16, 8, 16, 8, 16, 8];
/** 反向每 MiB 梯度的时间（µs） */
export const CL_BWD = 30;
/** 右边固定的卡数 */
export const CL_DDP_N = 64;
/** 读数里的两种消息大小：1 KiB 和 1 GiB（MiB） */
export const CL_SMALL = 1 / 1024;
export const CL_BIG = 1024;

export type ClAlgo = 'ring' | 'rd' | 'hier';
export const CL_ALGOS: readonly ClAlgo[] = ['ring', 'rd', 'hier'];

function checkN(n: number) {
  if (!(Number.isInteger(n) && n >= 2 * CL_G && Number.isInteger(Math.log2(n)))) throw new Error(`the GPU count is a power of 2, at least 16 (two nodes of 8), got ${n}`);
}
function checkM(m: number) {
  if (!(Number.isFinite(m) && m > 0)) throw new Error(`a message size must be a positive finite number of MiB, got ${m}`);
}

/** 一次 all-reduce 的时间（µs）：n 张卡，每张卡 m MiB */
export function clTime(algo: ClAlgo, n: number, m: number): number {
  checkN(n);
  checkM(m);
  const nodes = n / CL_G;
  if (algo === 'ring') return 2 * (n - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / n);
  if (algo === 'rd') return Math.log2(CL_G) * (CL_ALPHA_I + m * CL_BETA_I) + Math.log2(nodes) * (CL_ALPHA_O + m * CL_BETA_O);
  if (algo === 'hier') return 2 * (CL_G - 1) * (CL_ALPHA_I + (m * CL_BETA_I) / CL_G) + 2 * (nodes - 1) * (CL_ALPHA_O + (m * CL_BETA_O) / n);
  throw new Error(`the algorithm is one of ring, rd, hier, got ${algo}`);
}

/** recursive doubling 和分层一样快的消息大小（MiB）：延迟项之差除以带宽项之差；比它小 recursive doubling 快，比它大分层快 */
export function clCross(n: number): number {
  checkN(n);
  const nodes = n / CL_G;
  const lat = 2 * (CL_G - 1) * CL_ALPHA_I + 2 * (nodes - 1) * CL_ALPHA_O - (Math.log2(CL_G) * CL_ALPHA_I + Math.log2(nodes) * CL_ALPHA_O);
  const bw = Math.log2(CL_G) * CL_BETA_I + Math.log2(nodes) * CL_BETA_O - ((2 * (CL_G - 1) * CL_BETA_I) / CL_G + (2 * (nodes - 1) * CL_BETA_O) / n);
  return lat / bw;
}

/** 最快的那种（不会相等：图里的七档卡数、桶的大小都不在交点上） */
export function clBest(n: number, m: number): ClAlgo {
  const t = CL_ALGOS.map((a) => clTime(a, n, m));
  return CL_ALGOS[t.indexOf(Math.min(...t))];
}

/** 装桶：按给的顺序把整个张量放进当前的桶，桶的大小不小于上限就关上；返回每个桶里张量的序号 */
export function clBuckets(sizes: readonly number[], cap: number): number[][] {
  if (!(Number.isFinite(cap) && cap > 0)) throw new Error(`a bucket cap must be a positive finite number of MiB, got ${cap}`);
  if (sizes.length === 0 || !sizes.every((s) => Number.isFinite(s) && s > 0)) throw new Error('the gradient sizes must be a non-empty list of positive finite numbers');
  const out: number[][] = [];
  let cur: number[] = [];
  let total = 0;
  sizes.forEach((s, i) => {
    cur.push(i);
    total += s;
    if (total >= cap) {
      out.push(cur);
      cur = [];
      total = 0;
    }
  });
  if (cur.length > 0) out.push(cur);
  return out;
}

export interface ClBucket {
  size: number;
  ready: number;
  start: number;
  end: number;
  algo: ClAlgo;
}
export interface ClTimeline {
  buckets: ClBucket[];
  bwd: number;
  comm: number;
  end: number;
  exposed: number;
}
/** 右边的时间线：每个桶的梯度在它最后一个张量算完时就绪，通信排成一队 */
export function clTimeline(cap: number): ClTimeline {
  const groups = clBuckets(CL_SIZES, cap);
  let ready = 0;
  let end = 0;
  let comm = 0;
  const buckets = groups.map((g) => {
    const size = g.reduce((s, i) => s + CL_SIZES[i], 0);
    ready += size * CL_BWD;
    const algo = clBest(CL_DDP_N, size);
    const t = clTime(algo, CL_DDP_N, size);
    const start = Math.max(ready, end);
    end = start + t;
    comm += t;
    return { size, ready, start, end, algo };
  });
  const bwd = CL_SIZES.reduce((s, x) => s + x, 0) * CL_BWD;
  return { buckets, bwd, comm, end, exposed: end - bwd };
}

/** 时间的读数：三位有效数字，小于 1000 µs 写 µs，再大写 ms，到 1000 ms 写 s；只收 [1 µs, 999.5 s)（再大 toPrecision(3) 就进位成 1.00e+3 s） */
export function clFmtTime(us: number): string {
  if (!(us >= 1 && us < 999.5e6)) throw new Error(`a time in [1, 999.5e6) µs, got ${us}`);
  if (Number(us.toPrecision(3)) < 1000) return `${us.toPrecision(3)}\u00a0µs`;
  const ms = us / 1000;
  if (Number(ms.toPrecision(3)) < 1000) return `${ms.toPrecision(3)}\u00a0ms`;
  return `${(ms / 1000).toPrecision(3)}\u00a0s`;
}
/** 消息大小的读数（交点）：三位有效数字的 MiB；图里的交点在 1.29 到 23.8 MiB，只收 [1, 999.5)（再大 toPrecision(3) 就进位成 1.00e+3） */
export function clFmtSize(mib: number): string {
  if (!(mib >= 1 && mib < 999.5)) throw new Error(`a size in [1, 999.5) MiB, got ${mib}`);
  return `${mib.toPrecision(3)}\u00a0MiB`;
}

export interface ClReadouts {
  n: string;
  cap: string;
  ringS: string;
  ringB: string;
  rdS: string;
  rdB: string;
  hierS: string;
  hierB: string;
  cross: string;
  buckets: string;
  sizes: string;
  bwd: string;
  comm: string;
  exposed: string;
}
/** 读数：左边三种算法在 1 KiB 和 1 GiB 时的时间和两者的交点（随卡数变），右边 64 卡上的桶、反向、通信合计和反向结束以后还要等的时间（随桶的上限变） */
export function clReadouts(ni: number, ci: number): ClReadouts {
  const n = CL_NS[ni];
  const cap = CL_CAPS[ci];
  if (n === undefined) throw new Error(`the GPU switch is an integer in [0, 6], got ${ni}`);
  if (cap === undefined) throw new Error(`the bucket switch is an integer in [0, 4], got ${ci}`);
  const tl = clTimeline(cap);
  return {
    n: String(n),
    cap: String(cap),
    ringS: clFmtTime(clTime('ring', n, CL_SMALL)),
    ringB: clFmtTime(clTime('ring', n, CL_BIG)),
    rdS: clFmtTime(clTime('rd', n, CL_SMALL)),
    rdB: clFmtTime(clTime('rd', n, CL_BIG)),
    hierS: clFmtTime(clTime('hier', n, CL_SMALL)),
    hierB: clFmtTime(clTime('hier', n, CL_BIG)),
    cross: clFmtSize(clCross(n)),
    buckets: String(tl.buckets.length),
    sizes: tl.buckets.map((b) => String(b.size)).join('、'),
    bwd: clFmtTime(tl.bwd),
    comm: clFmtTime(tl.comm),
    exposed: clFmtTime(tl.exposed),
  };
}

export const CLX = {
  W: 400,
  H: 212,
  LX: 34,
  LW: 150,
  RX: 236,
  RW: 150,
  /** 左边的横轴是 log₂(M/MiB)，从 −10 到 10（1 KiB 到 1 GiB）；纵轴是 log₁₀(T/µs)，从 1 到 6（10 µs 到 1 s） */
  XMIN: -10,
  XMAX: 10,
  YMIN: 1,
  YMAX: 6,
  /** 右边横轴：0 到 7 ms */
  TMAX: 7000,
  PY: 22,
  PH: 124,
  /** 右边两行（反向、通信）的上沿和高，暴露的通信画在通信那一行下面 */
  BWD_Y: 40,
  COMM_Y: 84,
  BAR_H: 14,
  EXP_Y: 110,
  /** 热区：每条线上下各 6，碰到相邻的线就剪到两条线的中点 */
  HB: 6,
  TICK_Y: 157,
  NAME_Y: 169,
  LEGEND_Y: 189,
  LEGEND_Y2: 205,
} as const;

const fix = (x: number) => Number(x.toFixed(2));
/** 左边：消息大小（MiB，log₂）的横坐标 */
export function clxX(m: number): number {
  if (!(m >= 2 ** CLX.XMIN && m <= 2 ** CLX.XMAX)) throw new Error(`a message size in [1/1024, 1024] MiB, got ${m}`);
  return fix(CLX.LX + ((Math.log2(m) - CLX.XMIN) * CLX.LW) / (CLX.XMAX - CLX.XMIN));
}
/** 左边：时间（µs，log₁₀）的纵坐标 */
export function clxY(us: number): number {
  if (!(us >= 10 ** CLX.YMIN && us <= 10 ** CLX.YMAX)) throw new Error(`a time in [10, 1e6] µs, got ${us}`);
  return fix(CLX.PY + ((CLX.YMAX - Math.log10(us)) * CLX.PH) / (CLX.YMAX - CLX.YMIN));
}
/** 右边：时间（µs）的横坐标 */
export function clxT(us: number): number {
  if (!(us >= 0 && us <= CLX.TMAX)) throw new Error(`a time in [0, 7000] µs, got ${us}`);
  return fix(CLX.RX + (us * CLX.RW) / CLX.TMAX);
}
/** 一条曲线：log₂M = −10, −9.875, …, 10（161 个点）处的时间，返回 [M, µs] */
export function clCurve(algo: ClAlgo, n: number): [number, number][] {
  if (!CL_ALGOS.includes(algo)) throw new Error(`the algorithm is one of ring, rd, hier, got ${algo}`);
  return Array.from({ length: 161 }, (_, i) => {
    const m = 2 ** (CLX.XMIN + i / 8);
    return [m, clTime(algo, n, m)];
  });
}
/** 三条线的热区：每条线上下各 HB 的带子，和相邻的线靠得更近时剪到两条线的中点（相等的地方带子宽 0），所以三块热区在 161 个采样点上互不重叠（两条线相交处，相邻两个采样点之间的直边会叠出一小条，最多约 6.2 高、0.94 宽） */
export function clxBands(n: number): Record<ClAlgo, string> {
  const ys = Object.fromEntries(CL_ALGOS.map((a) => [a, clCurve(a, n).map(([, t]) => clxY(t))])) as Record<ClAlgo, number[]>;
  const xs = clCurve('ring', n).map(([m]) => clxX(m));
  const r3 = (v: number) => Number(v.toFixed(3));
  const out = {} as Record<ClAlgo, string>;
  for (const a of CL_ALGOS) {
    const top: number[] = [];
    const bot: number[] = [];
    xs.forEach((_, i) => {
      const y = ys[a][i];
      const others = CL_ALGOS.filter((b) => b !== a).map((b) => ys[b][i]);
      top.push(r3(Math.max(y - CLX.HB, ...others.filter((v) => v <= y).map((v) => (v + y) / 2))));
      bot.push(r3(Math.min(y + CLX.HB, ...others.filter((v) => v >= y).map((v) => (v + y) / 2))));
    });
    const pts = [...xs.map((x, i) => [x, top[i]]), ...xs.map((x, i) => [x, bot[i]]).reverse()];
    out[a] = pts.map(([x, y]) => `${x},${y}`).join(' ');
  }
  return out;
}
