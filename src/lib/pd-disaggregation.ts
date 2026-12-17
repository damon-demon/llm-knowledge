/**
 * pd-disaggregation「图示」：同样 4 个请求、同样两张 GPU，prefill 和 decode 放在一起和分开的时间线。
 * 一步的时间和 continuous-batching 的图一样是 2 + 0.0625 × 这一步处理的 token 数（毫秒，假设），调度直接用 continuous-batching 的 simulate：
 * 放在一起：请求按到达顺序轮流分到两张卡（A、C 在第 1 张，B、D 在第 2 张），每张卡最多同时跑 4 个请求，用 chunked prefill，每一步最多 64 个 token；
 * 分开：prefill 卡用迭代级调度，整段 prompt 放进一步，每个请求只出第一个 token；KV 按每个 token 1/32 毫秒（假设）传给 decode 卡，
 * 传完才进 decode 卡的队列；decode 卡也用迭代级调度，只做 decode（prompt 记为 0、输出少一个）。
 * 示意：请求、预算和传输速度都是随手取的，1/32 和 1/16 一样在二进制里是精确的，读数没有舍入误差。
 */
import { simulate, type CbRequest, type CbResult, type CbStep } from './continuous-batching';

export type PdKind = 'colocated' | 'disagg';
export const PD_KINDS: readonly PdKind[] = ['colocated', 'disagg'];

/** 图里的 4 个请求：A、B 的 prompt 短、输出长，一开始就在；C、D 的 prompt 长、输出短，6 毫秒和 10 毫秒到达 */
export const PD_REQUESTS: readonly CbRequest[] = [
  { name: 'A', arrival: 0, prompt: 32, output: 12 },
  { name: 'B', arrival: 0, prompt: 32, output: 12 },
  { name: 'C', arrival: 6, prompt: 192, output: 4 },
  { name: 'D', arrival: 10, prompt: 192, output: 4 },
];
export const PD_SLOTS = 4;
export const PD_BUDGET = 64;
/** KV 传输：每个 token 的时间（毫秒，假设） */
export const PD_TX = 1 / 32;

export interface PdOptions {
  slots?: number;
  budget?: number;
  /** 每个 token 的 KV 传输时间（毫秒） */
  tx?: number;
}

/** 一个请求在图里的一行；release 是离开最后那张卡的时间，所以 continuous-batching 的 ttft、maxGap 也能用 */
export interface PdRow extends CbResult {
  /** 放在一起时在第几张卡上（0、1）；分开时 prefill 都在 prefill 卡上，记为 null */
  gpu: number | null;
  /** prefill 落在哪几步：[开始, 结束, token 数] */
  prefill: [number, number, number][];
  /** KV 传输：[开始, 结束]；放在一起时没有 */
  tx: [number, number] | null;
}
export interface PdRun {
  rows: PdRow[];
  /** 最后一个 token 的时间 */
  end: number;
  /** 两张卡各自在跑的时间（毫秒）：放在一起时是第 1、2 张卡，分开时是 prefill 卡、decode 卡 */
  busy: [number, number];
}

const spans = (steps: CbStep[], name: string): [number, number, number][] =>
  steps.flatMap((s) => s.work.filter((w) => w.name === name && w.kind === 'prefill').map((w): [number, number, number] => [s.start, s.end, w.tokens]));
const busyOf = (steps: CbStep[]): number => steps.reduce((a, s) => a + (s.end - s.start), 0);

export function pdSimulate(requests: readonly CbRequest[], kind: PdKind, opts: PdOptions = {}): PdRun {
  const { slots = PD_SLOTS, budget = PD_BUDGET, tx = PD_TX } = opts;
  if (kind === 'colocated') {
    const byName = new Map<string, PdRow>();
    const busy: [number, number] = [0, 0];
    for (const gpu of [0, 1]) {
      const { reqs, steps } = simulate(
        requests.filter((_, i) => i % 2 === gpu),
        'chunked',
        { slots, budget },
      );
      busy[gpu] = busyOf(steps);
      for (const r of reqs) byName.set(r.name, { ...r, gpu, prefill: spans(steps, r.name), tx: null });
    }
    const rows = requests.map((r) => byName.get(r.name)!);
    return { rows, end: Math.max(...rows.map((r) => r.out[r.out.length - 1])), busy };
  }
  const pre = simulate(
    requests.map((r) => ({ ...r, output: 1 })),
    'iteration',
    { slots },
  );
  const ready = requests.map((r, i) => ({ name: r.name, arrival: pre.reqs[i].out[0] + r.prompt * tx, prompt: 0, output: r.output - 1 }));
  // decode 卡按 KV 传完的先后排队，不按请求原来的到达顺序
  const dec = simulate(
    [...ready].sort((a, b) => a.arrival - b.arrival),
    'iteration',
    { slots },
  );
  const rows = requests.map((r, i): PdRow => {
    const p = pre.reqs[i];
    const d = dec.reqs.find((x) => x.name === r.name)!;
    return { ...r, admit: p.admit, out: [p.out[0], ...d.out], release: d.release, gpu: null, prefill: spans(pre.steps, r.name), tx: [p.out[0], ready[i].arrival] };
  });
  return { rows, end: Math.max(...rows.map((r) => r.release)), busy: [busyOf(pre.steps), busyOf(dec.steps)] };
}

const RUNS = new Map<PdKind, PdRun>();
/** 图里那一组请求的结果（缓存） */
export function pdRun(kind: PdKind): PdRun {
  if (!RUNS.has(kind)) RUNS.set(kind, pdSimulate(PD_REQUESTS, kind));
  return RUNS.get(kind)!;
}

/** 几何（viewBox 260 × 126）：左边一列是请求名（放在一起时后面跟着第几张卡），时间轴 0 到 48 毫秒；4 行，每行 24；单位「毫秒」写在刻度那一行的最右边 */
export const PD = {
  W: 260,
  H: 126,
  X0: 34,
  X1: 254,
  TMAX: 48,
  Y0: 8,
  ROW: 24,
  BAR: 10,
  AXIS_Y: 106,
} as const;
export const pdX = (t: number): number => PD.X0 + ((PD.X1 - PD.X0) * t) / PD.TMAX;
export const pdY = (i: number): number => PD.Y0 + i * PD.ROW;
/** 时间轴的刻度 */
export const PD_TICKS = [0, 10, 20, 30, 40] as const;
