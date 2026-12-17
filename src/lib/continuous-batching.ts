/**
 * continuous-batching「图示」：一张 GPU、最多同时跑 3 个请求，4 个请求在三种调度下的时间线。
 * 每一步的时间 = 2 + 0.0625 × 这一步处理的 token 数（毫秒，假设的线性模型；0.0625 = 1/16，和 2 一样在二进制里是精确的，加起来没有舍入误差）；prefill 产出第一个 token，之后每一步 decode 一个。
 * static：请求级的静态 batch，整批结束才收下一批，先做完的请求占着位置；iteration：迭代级调度，空出位置的下一步就收新请求，
 * 新请求的整段 prompt 和正在 decode 的请求放在同一步（Orca 的做法）；chunked：chunked prefill，每一步先放 decode，
 * 再按到达顺序用 prefill 块把 96 个 token 的预算填满（Sarathi-Serve 的 stall-free 的做法）。
 * 和 solutions/inference/continuous_batching.py 的 simulate 是同一个算法，读数一样。示意：请求和时间常数都是随手取的。
 */

export type CbPolicy = 'static' | 'iteration' | 'chunked';
export const CB_POLICIES: readonly CbPolicy[] = ['static', 'iteration', 'chunked'];

export interface CbRequest {
  name: string;
  /** 到达时间（毫秒） */
  arrival: number;
  prompt: number;
  /** 输出 token 数，含 prefill 产出的第一个 */
  output: number;
}

/** 图里的 4 个请求：A、B、C 一开始就在，D 在 8 毫秒到达，prompt 最长 */
export const CB_REQUESTS: readonly CbRequest[] = [
  { name: 'A', arrival: 0, prompt: 64, output: 7 },
  { name: 'B', arrival: 0, prompt: 32, output: 3 },
  { name: 'C', arrival: 0, prompt: 48, output: 9 },
  { name: 'D', arrival: 8, prompt: 256, output: 5 },
];
export const CB_SLOTS = 3;
export const CB_BUDGET = 96;
/** 每一步的固定开销（毫秒）和每个 token 的开销（毫秒），假设 */
export const CB_C0 = 2;
export const CB_C1 = 0.0625;

export interface CbOptions {
  slots?: number;
  budget?: number;
  c0?: number;
  c1?: number;
}

/** 一步里一个请求做了什么：prefill 了几个 token，或者 decode 了 1 个 */
export interface CbWork {
  name: string;
  kind: 'prefill' | 'decode';
  tokens: number;
}
export interface CbStep {
  start: number;
  end: number;
  tokens: number;
  work: CbWork[];
}
export interface CbResult {
  name: string;
  arrival: number;
  prompt: number;
  output: number;
  /** 进入 batch 的时间 */
  admit: number;
  /** 每个输出 token 的时间 */
  out: number[];
  /** 离开 batch、空出位置的时间（static 里是整批结束的时间） */
  release: number;
}

interface State extends CbResult {
  done: number;
}

export function simulate(requests: readonly CbRequest[], policy: CbPolicy, opts: CbOptions = {}): { reqs: CbResult[]; steps: CbStep[] } {
  const { slots = CB_SLOTS, budget = CB_BUDGET, c0 = CB_C0, c1 = CB_C1 } = opts;
  const reqs: State[] = requests.map((r) => ({ ...r, done: 0, out: [], admit: NaN, release: NaN }));
  const waiting = [...reqs];
  const running: State[] = [];
  const steps: CbStep[] = [];
  let t = 0;
  while (waiting.length > 0 || running.length > 0) {
    if (policy !== 'static' || running.length === 0) {
      while (waiting.length > 0 && running.length < slots && waiting[0].arrival <= t) {
        const r = waiting.shift()!;
        r.admit = t;
        running.push(r);
      }
    }
    if (running.length === 0) {
      t = waiting[0].arrival;
      continue;
    }
    const work: { r: State; n: number }[] = running.filter((r) => r.done === r.prompt && r.out.length < r.output).map((r) => ({ r, n: 1 }));
    let used = work.length;
    for (const r of running) {
      const left = r.prompt - r.done;
      if (left === 0) continue;
      const take = policy !== 'chunked' ? left : Math.min(left, budget - used);
      if (take > 0) {
        work.push({ r, n: take });
        used += take;
      }
    }
    const end = t + c0 + c1 * used;
    const parts: CbWork[] = [];
    for (const { r, n } of work) {
      if (r.done < r.prompt) {
        parts.push({ name: r.name, kind: 'prefill', tokens: n });
        r.done += n;
        if (r.done < r.prompt) continue;
      } else {
        parts.push({ name: r.name, kind: 'decode', tokens: 1 });
      }
      r.out.push(end);
    }
    steps.push({ start: t, end, tokens: used, work: parts });
    t = end;
    let finished = running.filter((r) => r.out.length === r.output);
    if (policy === 'static') finished = finished.length === running.length ? [...running] : [];
    for (const r of finished) {
      r.release = t;
      running.splice(running.indexOf(r), 1);
    }
  }
  return { reqs: reqs.map(({ name, arrival, prompt, output, admit, out, release }) => ({ name, arrival, prompt, output, admit, out, release })), steps };
}

export const ttft = (r: CbResult): number => r.out[0] - r.arrival;
export const maxGap = (r: CbResult): number => Math.max(...r.out.slice(1).map((x, i) => x - r.out[i]));
/** 最长的那段间隔在第几个 token 之后（取第一个最长的） */
export const maxGapAt = (r: CbResult): number => {
  const g = maxGap(r);
  return r.out.slice(1).findIndex((x, i) => x - r.out[i] === g);
};

const RUNS = new Map<CbPolicy, { reqs: CbResult[]; steps: CbStep[] }>();
/** 图里那一组请求在某种策略下的结果（缓存） */
export function cbRun(policy: CbPolicy): { reqs: CbResult[]; steps: CbStep[] } {
  if (!RUNS.has(policy)) RUNS.set(policy, simulate(CB_REQUESTS, policy));
  return RUNS.get(policy)!;
}

/** 一个请求的 prefill 落在哪几步：[开始, 结束, token 数] */
export function prefillSpans(policy: CbPolicy, name: string): [number, number, number][] {
  return cbRun(policy)
    .steps.flatMap((s) => s.work.filter((w) => w.name === name && w.kind === 'prefill').map((w): [number, number, number] => [s.start, s.end, w.tokens]));
}

/** 读数：一位小数 */
export const fmtMs = (x: number): string => x.toFixed(1);

/** 几何（viewBox 240 × 126）：左边一列是请求名，时间轴 0 到 56 毫秒；4 行，每行 24；单位「毫秒」写在刻度那一行的最右边 */
export const CB = {
  W: 240,
  H: 126,
  X0: 18,
  X1: 234,
  TMAX: 56,
  Y0: 8,
  ROW: 24,
  BAR: 10,
  AXIS_Y: 106,
} as const;
export const cbX = (t: number): number => CB.X0 + ((CB.X1 - CB.X0) * t) / CB.TMAX;
export const cbY = (i: number): number => CB.Y0 + i * CB.ROW;
/** 时间轴的刻度 */
export const CB_TICKS = [0, 10, 20, 30, 40, 50] as const;
