/**
 * pipeline-parallel 的图（示意）：p 级流水线、一步 m 个 micro-batch 时，四种调度下每一级（每张卡）在一步里什么时候做什么。
 * 单位时间（示意）：前向 T_F = 1，整个反向 2（2104.04473 v5 图 3 假设反向是前向的两倍）；ZB-H1 把反向拆成 B（对输入的梯度）和 W（对权重的梯度），
 * 各 1（2401.10241 v1 §2 的 T_F = T_B = T_W）；交错 1F1B 每张卡两个 chunk（v = 2），每个 chunk 的前向 1/2、反向 1。不计级间传激活和梯度的时间。
 * 每一级的顺序（本页的规则，r 从 0 数）：
 *   GPipe：先做完 m 个前向，再做 m 个反向；
 *   1F1B：先做 min(m, p − r) 个前向，然后一个反向、一个前向交替，前向做完后把剩下的反向做完（`torch` 2.12.0 和 2.15.0 的 Schedule1F1B 也是这样）；
 *   交错 1F1B：先做 min(vm, 2(p − r − 1) + (v − 1)p) 个 chunk 的前向，然后一个前向、一个反向交替；前向每 p 个 micro-batch 换一个 chunk（chunk 0、1、0、1……），
 *     反向的 chunk 倒过来（1、0、1、0……），要求 m 是 p 的倍数（2104.04473 v5 §2.2.2）；m 是 p 的倍数时和 `torch` 2.12.0、2.15.0 的 ScheduleInterleaved1F1B 排出来的一样；
 *   ZB-H1：按 1F1B 的顺序做 F 和 B，第 r 级把 W 往后放，攒着的 W 多于 r 个时做最早的那个，最后把剩下的做完；要求 m ≥ p。
 * 模拟：每一级按自己的顺序一个接一个做；一个动作等这一级上一个动作做完、它依赖的动作也做完才开始。F 等前一级（交错时是前一个 chunk 所在的级）同一个 micro-batch 的 F，
 * B 等自己的 F 和后一级的 B，W 等自己的 B。时间都是 1/2 的整数倍，加减都是精确的。
 */
export type PsKind = 'gpipe' | '1f1b' | 'inter' | 'zbh1';
export const PS_KINDS: readonly PsKind[] = ['gpipe', '1f1b', 'inter', 'zbh1'];
export const PS_NAMES: Record<PsKind, string> = { gpipe: 'GPipe', '1f1b': '1F1B', inter: '交错 1F1B（v = 2）', zbh1: 'ZB-H1' };
export const PS_PS: readonly number[] = [2, 4, 8];
export const PS_MS: readonly number[] = [8, 16, 32];
/** 交错时每张卡的 chunk 数 */
export const PS_V = 2;
/** 三个滑块的初值（档的序号）：GPipe、p = 4、m = 8 */
export const PS_INIT = { k: 0, p: 1, m: 0 } as const;

export type PsOp = 'F' | 'B' | 'W';
/** 联动 key：前向、反向（ZB-H1 里是 B）、W、空闲 */
export type PsKey = 'fwd' | 'bwd' | 'wgrad' | 'idle';
export const PS_KEY: Record<PsOp, PsKey> = { F: 'fwd', B: 'bwd', W: 'wgrad' };
export interface PsAct {
  op: PsOp;
  mb: number;
  chunk: number;
}
export interface PsRun extends PsAct {
  start: number;
  end: number;
}

function checkKind(kind: PsKind) {
  if (!PS_KINDS.includes(kind)) throw new Error(`the schedule is gpipe, 1f1b, inter or zbh1, got ${kind}`);
}
function checkPM(p: number, m: number) {
  if (!(Number.isInteger(p) && p > 0)) throw new Error(`the number of stages p must be a positive integer, got ${p}`);
  if (!(Number.isInteger(m) && m > 0)) throw new Error(`the number of micro-batches m must be a positive integer, got ${m}`);
}

/** 一个动作的时间：GPipe、1F1B 前向 1、反向 2；交错时一个 chunk 的前向 1/2、反向 1；ZB-H1 的 F、B、W 各 1 */
export function psDur(kind: PsKind, op: PsOp): number {
  checkKind(kind);
  if (op === 'W' && kind !== 'zbh1') throw new Error(`only zbh1 splits off W, got W in ${kind}`);
  if (op !== 'F' && op !== 'B' && op !== 'W') throw new Error(`an action is F, B or W, got ${op}`);
  if (kind === 'zbh1') return 1;
  if (kind === 'inter') return op === 'F' ? 1 / 2 : 1;
  return op === 'F' ? 1 : 2;
}

/** 每一级的动作顺序（第 r 个数组是第 r 级的） */
export function psOrder(kind: PsKind, p: number, m: number): PsAct[][] {
  checkKind(kind);
  checkPM(p, m);
  if (kind === 'inter' && m % p !== 0) throw new Error(`the interleaved schedule needs m to be a multiple of p, got m = ${m}, p = ${p}`);
  if (kind === 'zbh1' && m < p) throw new Error(`zbh1 here needs m >= p, got m = ${m}, p = ${p}`);
  const out: PsAct[][] = [];
  for (let r = 0; r < p; r++) {
    const o: PsAct[] = [];
    const add = (op: PsOp, mb: number, chunk = 0) => o.push({ op, mb, chunk });
    if (kind === 'gpipe') {
      for (let j = 0; j < m; j++) add('F', j);
      for (let j = 0; j < m; j++) add('B', j);
    } else if (kind === 'inter') {
      const v = PS_V;
      const total = v * m;
      // 第 i 个前向：每 p 个 micro-batch 换一个 chunk；第 i 个反向的 chunk 倒过来
      const fwd = (i: number) => add('F', Math.floor(i / (p * v)) * p + (i % p), Math.floor((i % (p * v)) / p));
      const bwd = (i: number) => add('B', Math.floor(i / (p * v)) * p + (i % p), v - 1 - Math.floor((i % (p * v)) / p));
      const warm = Math.min(total, 2 * (p - r - 1) + (v - 1) * p);
      let f = 0;
      for (; f < warm; f++) fwd(f);
      for (let b = 0; b < total; b++) {
        if (f < total) fwd(f++);
        bwd(b);
      }
    } else {
      const warm = Math.min(m, p - r);
      let f = 0;
      for (; f < warm; f++) add('F', f);
      const pending: number[] = [];
      for (let b = 0; b < m; b++) {
        add('B', b);
        if (kind === 'zbh1') {
          pending.push(b);
          if (pending.length > r) add('W', pending.shift() as number);
        }
        if (f < m) add('F', f++);
      }
      for (const j of pending) add('W', j);
    }
    out.push(o);
  }
  return out;
}

/** 按顺序模拟：每个动作在这一级上一个动作做完、它依赖的动作也做完时开始；order 默认是 psOrder 排的（单元测试也传别的顺序进来，看排错了会不会卡住） */
export function psSimulate(kind: PsKind, p: number, m: number, order: readonly (readonly PsAct[])[] = psOrder(kind, p, m)): PsRun[][] {
  if (order.length !== p) throw new Error(`the order has one list per stage, got ${order.length} lists for p = ${p}`);
  const v = kind === 'inter' ? PS_V : 1;
  const done = new Map<string, number>();
  const id = (op: PsOp, mb: number, k: number) => `${op} ${mb} ${k}`;
  const free = new Array<number>(p).fill(0);
  const next = new Array<number>(p).fill(0);
  const runs: PsRun[][] = order.map(() => []);
  let left = order.reduce((n, o) => n + o.length, 0);
  while (left > 0) {
    let moved = false;
    for (let r = 0; r < p; r++) {
      const a = order[r][next[r]];
      if (a === undefined) continue;
      // k 是这个动作所在的那一段在整条流水线里的位置（交错时 chunk c 在第 r 级的那一段是 cp + r）
      const k = a.chunk * p + r;
      const deps: string[] = [];
      if (a.op === 'F' && k > 0) deps.push(id('F', a.mb, k - 1));
      if (a.op === 'B') {
        deps.push(id('F', a.mb, k));
        if (k < p * v - 1) deps.push(id('B', a.mb, k + 1));
      }
      if (a.op === 'W') deps.push(id('B', a.mb, k));
      if (!deps.every((d) => done.has(d))) continue;
      const start = Math.max(free[r], ...deps.map((d) => done.get(d) as number));
      const end = start + psDur(kind, a.op);
      done.set(id(a.op, a.mb, k), end);
      runs[r].push({ ...a, start, end });
      free[r] = end;
      next[r] += 1;
      left -= 1;
      moved = true;
    }
    if (!moved) throw new Error('the schedule deadlocks: no stage can start its next action');
  }
  return runs;
}

/** 一步用时：最后一个动作做完的时刻 */
export function psSpan(runs: readonly (readonly PsRun[])[]): number {
  return Math.max(...runs.flat().map((a) => a.end));
}

/** 第 r 级忙的时间（各级都一样：m 个前向和 m 个反向，3m） */
export function psBusy(lane: readonly PsRun[]): number {
  return lane.reduce((s, a) => s + (a.end - a.start), 0);
}

/**
 * 每一级最多同时存几个 micro-batch 的激活：前向开始时加一个，反向（ZB-H1 是 W）做完时减一个，同一时刻先减后加；
 * 交错时按 chunk 数再除以 v，就是按整级的层算的个数
 */
export function psPeak(kind: PsKind, runs: readonly (readonly PsRun[])[]): number[] {
  checkKind(kind);
  const v = kind === 'inter' ? PS_V : 1;
  const free: PsOp = kind === 'zbh1' ? 'W' : 'B';
  return runs.map((lane) => {
    const ev: [number, number][] = [];
    for (const a of lane) {
      if (a.op === 'F') ev.push([a.start, 1]);
      if (a.op === free) ev.push([a.end, -1]);
    }
    ev.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
    let n = 0;
    let most = 0;
    for (const [, d] of ev) {
      n += d;
      most = Math.max(most, n);
    }
    return most / v;
  });
}

/** 时间和个数的读数：都是 1/2 的整数倍，照 String 打印（106.5、33） */
export function psNum(x: number): string {
  if (!(Number.isFinite(x) && x >= 0 && Number.isInteger(2 * x))) throw new Error(`a time is a non-negative multiple of 1/2, got ${x}`);
  return String(x);
}

function gcd(a: number, b: number): number {
  return b === 0 ? a : gcd(b, a % b);
}
/** 约分后的分数 a/b（分母是 1 时只写分子）；只收非负整数的分子和正整数的分母 */
export function psFrac(num: number, den: number): string {
  if (!(Number.isInteger(num) && num >= 0)) throw new Error(`the numerator is a non-negative integer, got ${num}`);
  if (!(Number.isInteger(den) && den > 0)) throw new Error(`the denominator is a positive integer, got ${den}`);
  const g = gcd(num, den);
  return den / g === 1 ? String(num / g) : `${num / g}/${den / g}`;
}

/** 比例的读数：三位有效数字的百分数；只收 [10⁻⁸, 1]（再小 toPrecision 就写成指数了） */
export function psPct(r: number): string {
  if (!(r >= 1e-8 && r <= 1)) throw new Error(`a ratio in [1e-8, 1], got ${r}`);
  return `${(100 * r).toPrecision(3)}%`;
}

export interface PsReadouts {
  kind: string;
  p: string;
  m: string;
  nf: string;
  df: string;
  fwd: string;
  nb: string;
  db: string;
  bwd: string;
  nw: string;
  dw: string;
  wgrad: string;
  span: string;
  idle: string;
  share: string;
  rel: string;
  peak: string;
}

function checkSliders(ki: number, pi: number, mi: number) {
  if (PS_KINDS[ki] === undefined) throw new Error(`the schedule slider is an integer in [0, 3], got ${ki}`);
  if (PS_PS[pi] === undefined) throw new Error(`the stage slider is an integer in [0, 2], got ${pi}`);
  if (PS_MS[mi] === undefined) throw new Error(`the micro-batch slider is an integer in [0, 2], got ${mi}`);
}

/** 读数：每级前向、反向、W 各做几次、每次多久、共多久，一步用时，每级空闲，空闲占一步的比例，空闲是理想时间 3m 的几分之几，每级最多存几个 micro-batch 的激活 */
export function psReadouts(ki: number, pi: number, mi: number): PsReadouts {
  checkSliders(ki, pi, mi);
  const kind = PS_KINDS[ki];
  const p = PS_PS[pi];
  const m = PS_MS[mi];
  const runs = psSimulate(kind, p, m);
  const span = psSpan(runs);
  const busy = psBusy(runs[0]);
  const idle = span - busy;
  const count = (op: PsOp) => runs[0].filter((a) => a.op === op).length;
  const time = (op: PsOp) => runs[0].filter((a) => a.op === op).reduce((s, a) => s + (a.end - a.start), 0);
  const dur = (op: PsOp) => (count(op) === 0 ? '0' : psFrac(2 * psDur(kind, op), 2));
  return {
    kind: PS_NAMES[kind],
    p: String(p),
    m: String(m),
    nf: String(count('F')),
    df: dur('F'),
    fwd: psNum(time('F')),
    nb: String(count('B')),
    db: dur('B'),
    bwd: psNum(time('B')),
    nw: String(count('W')),
    dw: dur('W'),
    wgrad: psNum(time('W')),
    span: psNum(span),
    idle: psNum(idle),
    share: psPct(idle / span),
    rel: psFrac(2 * idle, 2 * busy),
    peak: psPeak(kind, runs).map(psNum).join('、'),
  };
}

export const PSX = {
  W: 400,
  H: 208,
  TITLE_Y: 14,
  /** 每一级的名字右对齐在这里，时间轴从 X0 起，TW 宽 */
  LANE_X: 36,
  X0: 40,
  TW: 352,
  /** p 条泳道平分 PLOT_H 高，每条比它占的高度矮 GAP */
  Y0: 22,
  PLOT_H: 128,
  GAP: 2,
  AXIS_Y: 156,
  TICK_Y: 167,
  NAME_Y: 180,
  LEGEND_Y: 200,
  /** 图例的色块：CHIP_W × CHIP_H，也接指针（每个 key 都有一块不窄于 8 的地方） */
  CHIP_W: 10,
  CHIP_H: 8,
  /** 方块里写第几个 micro-batch：每个数字按 DIGIT_W 宽算，左右再留 MB_PAD；有一块放不下时整张图都不写 */
  DIGIT_W: 5,
  MB_PAD: 2,
} as const;

const fix = (x: number) => Number(x.toFixed(2));
/** 横轴的长度：同样 p、m 时 GPipe 的一步，3m + 3(p − 1)，四种调度里最长的 */
export function psxScale(p: number, m: number): number {
  checkPM(p, m);
  return 3 * m + 3 * (p - 1);
}
/** 时刻 t 的横坐标 */
export function psxX(t: number, scale: number): number {
  if (!(Number.isFinite(scale) && scale > 0)) throw new Error(`the scale must be a positive finite number, got ${scale}`);
  if (!(t >= 0 && t <= scale)) throw new Error(`a time in [0, ${scale}], got ${t}`);
  return fix(PSX.X0 + (t / scale) * PSX.TW);
}
/** 第 r 级那条泳道的上沿和高 */
export function psxLane(p: number, r: number): { y: number; h: number } {
  checkPM(p, 1);
  if (!(Number.isInteger(r) && r >= 0 && r < p)) throw new Error(`the stage index is an integer in [0, ${p - 1}], got ${r}`);
  const pitch = PSX.PLOT_H / p;
  return { y: fix(PSX.Y0 + r * pitch), h: fix(pitch - PSX.GAP) };
}

export interface PsBlock {
  key: PsKey;
  r: number;
  x: number;
  w: number;
  y: number;
  h: number;
  /** 空闲的方块是 -1 */
  mb: number;
  chunk: number;
}
/** 每个动作一个方块，按级、再按时间的顺序 */
export function psxBlocks(runs: readonly (readonly PsRun[])[], scale: number): PsBlock[] {
  const p = runs.length;
  return runs.flatMap((lane, r) => {
    const { y, h } = psxLane(p, r);
    return lane.map((a) => {
      const x = psxX(a.start, scale);
      return { key: PS_KEY[a.op], r, x, w: fix(psxX(a.end, scale) - x), y, h, mb: a.mb, chunk: a.chunk };
    });
  });
}
/** 每一级空着的时间段（一步之内）：开头等前一级、中间等别的级、最后等这一步结束，各画一块灰的 */
export function psxIdle(runs: readonly (readonly PsRun[])[], scale: number): PsBlock[] {
  const p = runs.length;
  const span = psSpan(runs);
  return runs.flatMap((lane, r) => {
    const { y, h } = psxLane(p, r);
    const out: PsBlock[] = [];
    let at = 0;
    for (const t of [...lane.map((a): [number, number] => [a.start, a.end]), [span, span] as [number, number]]) {
      if (t[0] > at) {
        const x = psxX(at, scale);
        out.push({ key: 'idle', r, x, w: fix(psxX(t[0], scale) - x), y, h, mb: -1, chunk: 0 });
      }
      at = t[1];
    }
    return out;
  });
}
/** 方块里写不写第几个 micro-batch：最窄的一块也放得下 m − 1 的位数时才写 */
export function psxLabels(blocks: readonly PsBlock[], m: number): boolean {
  checkPM(1, m);
  const need = PSX.DIGIT_W * String(m - 1).length + PSX.MB_PAD;
  return blocks.filter((b) => b.key !== 'idle').every((b) => b.w >= need);
}
/** 刻度：一步不长于 45 时每 5 一个，不长于 69 时每 10 一个，再长每 20 一个 */
export function psxTicks(scale: number): number[] {
  if (!(Number.isFinite(scale) && scale > 0)) throw new Error(`the scale must be a positive finite number, got ${scale}`);
  const step = scale <= 45 ? 5 : scale <= 69 ? 10 : 20;
  const out: number[] = [];
  for (let t = 0; t <= scale; t += step) out.push(t);
  return out;
}
