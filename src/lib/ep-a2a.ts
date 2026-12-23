/**
 * expert-parallel「图示」：4 张卡、8 个 expert、16 个 token、每个 token 选 2 个 expert 的一层 MoE，分 7 步看专家并行的两次 all-to-all（示意）。
 * 放法：GPU g 放 e(2g)、e(2g + 1) 两个 expert（expert e 在 GPU ⌊e/2⌋），t(4r) 到 t(4r + 3) 四个 token 在 GPU r 上。
 * 门：router 的打分 EA_LOGITS 是假设的（偏向 e2）；每行做 softmax，取最大的 2 个（一样大时取编号小的），再在这 2 个上归一化（除以它们的和）。
 * 份数按（token, expert）算：一个 token 选了同一张卡上的两个 expert 时算两份（上界，实现可以只送一份）；expert 就在 token 所在的卡上的那一份不过网络。
 * 每份是一个 token 的隐状态，按 DeepSeek-V3 的隐藏维度 7,168、BF16 算是 14,336 字节 = 14 KiB（KiB 是 1,024 字节）。
 * 和 solutions/distributed/expert_parallel.py 的 FIG_LOGITS、figure_readouts 是同一张表、同样的规则（test_expert_parallel.py 逐个核对）。
 */
export const EA_G = 4;
export const EA_E = 8;
export const EA_K = 2;
export const EA_T = 16;
/** 每张卡的 expert 数和 token 数 */
export const EA_EPG = EA_E / EA_G;
export const EA_TPG = EA_T / EA_G;
export const EA_HIDDEN = 7168;
export const EA_NBYTES = 2;
/** 容量因子（第 ④ 步的虚线） */
export const EA_CF = 1;
/** 第 ⑥ 步拿来说明门权重的 token */
export const EA_FEAT = 0;

/** 16 个 token 对 8 个 expert 的 router logits（示意）：第一选择 1.6 到 2.3，第二选择 0.9 到 1.2，别的不超过 0.6 */
export const EA_LOGITS: readonly (readonly number[])[] = [
  [1.0, 0.2, 2.0, 0.5, -0.3, 0.1, 0.4, -0.5],
  [-0.2, -0.4, 1.6, -0.5, 1.1, -0.2, -0.5, 0.0],
  [-0.5, 1.1, -0.1, 2.0, -0.5, -0.3, 0.2, 0.5],
  [0.6, -0.5, 0.4, 1.1, -0.4, -0.5, 1.7, 0.4],
  [0.2, -0.2, 1.8, -0.5, -0.5, -0.4, 0.2, 1.1],
  [2.1, -0.2, 0.4, 1.0, -0.3, 0.1, 0.0, 0.5],
  [0.6, -0.5, 2.1, 0.3, -0.4, 1.1, -0.6, 0.2],
  [1.2, -0.2, 0.2, 0.1, 0.1, -0.1, 1.9, 0.5],
  [-0.5, 0.2, 1.6, 0.6, 0.4, -0.3, 1.1, 0.2],
  [-0.4, -0.5, 1.1, 1.7, -0.4, -0.3, -0.1, 0.4],
  [1.0, 0.5, 0.4, 0.4, 2.3, -0.1, -0.2, 0.5],
  [-0.4, -0.3, 1.1, 0.0, 0.1, -0.3, -0.6, 1.9],
  [0.5, 1.2, 2.2, 0.1, 0.2, -0.5, 0.5, 0.3],
  [-0.1, -0.1, -0.5, 0.2, -0.5, 1.8, 0.9, -0.4],
  [-0.6, -0.4, -0.5, 1.8, 1.0, 0.4, 0.1, -0.4],
  [-0.2, -0.5, 1.0, 0.6, 0.0, 0.0, -0.5, 1.8],
];

export function eaSoftmax(row: readonly number[]): number[] {
  if (!(row.length > 0 && row.every(Number.isFinite))) throw new Error(`a row of finite logits, got ${row.join(', ')}`);
  const m = Math.max(...row);
  const ex = row.map((x) => Math.exp(x - m));
  const z = ex.reduce((a, b) => a + b, 0);
  return ex.map((x) => x / z);
}

export interface EaRoute {
  /** idx[t]：token t 选的 k 个 expert，分数从高到低 */
  idx: number[][];
  /** prob[t]：这 k 个 expert 的 softmax 概率（8 个 expert 一起做的 softmax） */
  prob: number[][];
  /** gate[t]：在这 k 个上归一化以后的门权重，和是 1 */
  gate: number[][];
}

/** 每行 softmax，取最大的 k 个（一样大时取编号小的），再在这 k 个上归一化 */
export function eaRoute(logits: readonly (readonly number[])[], k: number): EaRoute {
  if (logits.length === 0) throw new Error('at least one token, got 0');
  const e = logits[0].length;
  if (!logits.every((r) => r.length === e)) throw new Error('every token has the same number of logits');
  if (!(Number.isInteger(k) && k >= 1 && k <= e)) throw new Error(`k must be an integer in [1, ${e}], got ${k}`);
  const idx: number[][] = [];
  const prob: number[][] = [];
  const gate: number[][] = [];
  for (const row of logits) {
    const p = eaSoftmax(row);
    const order = p.map((_, i) => i).sort((a, b) => p[b] - p[a] || a - b);
    const top = order.slice(0, k);
    const g = top.map((i) => p[i]);
    const z = g.reduce((a, b) => a + b, 0);
    idx.push(top);
    prob.push(g);
    gate.push(g.map((x) => x / z));
  }
  return { idx, prob, gate };
}

export const EA_ROUTE: EaRoute = eaRoute(EA_LOGITS, EA_K);

/** expert e 在哪张卡上 */
export function eaGpuOf(e: number): number {
  if (!(Number.isInteger(e) && e >= 0 && e < EA_E)) throw new Error(`an expert in [0, ${EA_E - 1}], got ${e}`);
  return Math.floor(e / EA_EPG);
}
/** token t 在哪张卡上 */
export function eaHomeOf(t: number): number {
  if (!(Number.isInteger(t) && t >= 0 && t < EA_T)) throw new Error(`a token in [0, ${EA_T - 1}], got ${t}`);
  return Math.floor(t / EA_TPG);
}

/** dispatch 的份数矩阵：send[i][j] 是 GPU i 上的 token 发给 GPU j 上的 expert 的份数 */
export function eaSendCounts(idx: readonly (readonly number[])[]): number[][] {
  if (idx.length !== EA_T) throw new Error(`one row per token (${EA_T}), got ${idx.length}`);
  const s = Array.from({ length: EA_G }, () => Array<number>(EA_G).fill(0));
  idx.forEach((row, t) => row.forEach((e) => (s[eaHomeOf(t)][eaGpuOf(e)] += 1)));
  return s;
}

/** 矩阵的转置：combine 把 dispatch 送来的份原路送回 */
export const eaTranspose = (m: readonly (readonly number[])[]): number[][] => m[0].map((_, j) => m.map((row) => row[j]));
/** 每个 expert 收到的份数 */
export function eaExpertLoads(idx: readonly (readonly number[])[]): number[] {
  const c = Array<number>(EA_E).fill(0);
  for (const row of idx)
    for (const e of row) {
      eaGpuOf(e); // 顺便检查 expert 的编号
      c[e] += 1;
    }
  return c;
}
export const eaRowSums = (m: readonly (readonly number[])[]): number[] => m.map((r) => r.reduce((a, b) => a + b, 0));
export const eaColSums = (m: readonly (readonly number[])[]): number[] => eaRowSums(eaTranspose(m));
/** 对角线上的（留在本卡）和不在对角线上的（过网络）份数 */
export const eaLocal = (m: readonly (readonly number[])[]): number => m.reduce((a, r, i) => a + r[i], 0);
export const eaWire = (m: readonly (readonly number[])[]): number => eaRowSums(m).reduce((a, b) => a + b, 0) - eaLocal(m);

/** 容量 C = ⌈cf · k · T / E⌉（和「MoE 基础」那一页的定义一样） */
export function eaCapacity(t: number, e: number, k: number, cf: number): number {
  if (![t, e, k].every((x) => Number.isInteger(x) && x > 0)) throw new Error(`tokens, experts and k must be positive integers, got ${t}, ${e}, ${k}`);
  if (!(Number.isFinite(cf) && cf > 0)) throw new Error(`the capacity factor must be a positive finite number, got ${cf}`);
  return Math.ceil((cf * k * t) / e);
}

/** 份数换成 KiB：每份 7,168 个 BF16 = 14,336 字节 = 14 KiB，千位用逗号分开，数和单位之间是不断行的空格；只收非负整数 */
export function eaKiB(copies: number): string {
  if (!(Number.isInteger(copies) && copies >= 0)) throw new Error(`copies must be a non-negative integer, got ${copies}`);
  return `${String((copies * EA_HIDDEN * EA_NBYTES) / 1024).replace(/\B(?=(\d{3})+(?!\d))/g, ',')}\u00a0KiB`;
}
/** [0, 1] 里的概率和门权重，三位小数 */
export function eaF3(x: number): string {
  if (!(x >= 0 && x <= 1)) throw new Error(`a probability in [0, 1], got ${x}`);
  return x.toFixed(3);
}
const slash = (v: readonly number[]) => v.join(' / ');
const gpuName = (g: number) => `GPU\u00a0${g}`;
/** 最大的那一项的下标（一样大时取前面的） */
const argmax = (v: readonly number[]) => v.reduce((best, x, i) => (x > v[best] ? i : best), 0);

export interface EaReadouts {
  copies: string;
  perExpert: string;
  perGpu: string;
  send: string[];
  local: string;
  wire: string;
  copyKiB: string;
  wireKiB: string;
  recvGpu: string;
  recvN: string;
  recvKiB: string;
  recvMean: string;
  experts: string;
  gpus: string;
  busyGpu: string;
  busyN: string;
  ratio: string;
  cap: string;
  over: string;
  backGpu: string;
  backN: string;
  p1: string;
  p2: string;
  w1: string;
  w2: string;
  a2a: string;
  wire4: string;
  wire4KiB: string;
  perTok: string;
}

/** 图下面的读数（路由是固定的，每一步都一样；第几步才显示哪一行由组件决定） */
export function eaReadouts(): EaReadouts {
  const s = eaSendCounts(EA_ROUTE.idx);
  const recv = eaColSums(s).map((c, j) => c - s[j][j]);
  const back = eaRowSums(eaTranspose(s)).map((c, i) => c - s[i][i]);
  const loads = eaExpertLoads(EA_ROUTE.idx);
  const gpus = eaColSums(s);
  const copies = EA_T * EA_K;
  const cap = eaCapacity(EA_T, EA_E, EA_K, EA_CF);
  const busy = argmax(gpus);
  const wire = eaWire(s);
  const { prob, gate } = EA_ROUTE;
  return {
    copies: String(copies),
    perExpert: String(copies / EA_E),
    perGpu: String(copies / EA_G),
    send: s.map(slash),
    local: String(eaLocal(s)),
    wire: String(wire),
    copyKiB: eaKiB(1),
    wireKiB: eaKiB(wire),
    recvGpu: gpuName(argmax(recv)),
    recvN: String(Math.max(...recv)),
    recvKiB: eaKiB(Math.max(...recv)),
    recvMean: String(wire / EA_G),
    experts: slash(loads),
    gpus: slash(gpus),
    busyGpu: gpuName(busy),
    busyN: String(gpus[busy]),
    ratio: String(gpus[busy] / (copies / EA_G)),
    cap: String(cap),
    over: String(loads.reduce((a, c) => a + Math.max(0, c - cap), 0)),
    backGpu: gpuName(argmax(back)),
    backN: String(Math.max(...back)),
    p1: eaF3(prob[EA_FEAT][0]),
    p2: eaF3(prob[EA_FEAT][1]),
    w1: eaF3(gate[EA_FEAT][0]),
    w2: eaF3(gate[EA_FEAT][1]),
    a2a: '4',
    wire4: String(4 * wire),
    wire4KiB: eaKiB(4 * wire),
    perTok: eaKiB((4 * wire) / EA_T),
  };
}

/** Stepper 的 7 步（从 0 起）：① 路由、② permute、③ dispatch、④ expert 计算、⑤ combine、⑥ unpermute、⑦ 反向 */
export const EA_STEP_COUNT = 7;
export type EaMat = 'none' | 'dispatch' | 'combine' | 'bwd';
export interface EaShown {
  /** 按目的卡排好的段（第 ② 步起） */
  perm: boolean;
  /** 份数矩阵画哪一个：③④ dispatch，⑤⑥ combine（转置），⑦ 反向的第一次（和 dispatch 同向） */
  mat: EaMat;
  /** 每个 expert 的份数和容量线（第 ④ 步起） */
  expert: boolean;
  /** 放回原位的输出（第 ⑥ 步起） */
  out: boolean;
}
export function eaShown(step: number): EaShown {
  if (!(Number.isInteger(step) && step >= 0 && step < EA_STEP_COUNT)) throw new Error(`step must be an integer in [0, ${EA_STEP_COUNT - 1}], got ${step}`);
  const mat: EaMat = step < 2 ? 'none' : step < 4 ? 'dispatch' : step < 6 ? 'combine' : 'bwd';
  return { perm: step >= 1, mat, expert: step >= 3, out: step >= 5 };
}
/** 每一步画的份数矩阵（行发、列收） */
export function eaMatrix(mat: EaMat): number[][] {
  const s = eaSendCounts(EA_ROUTE.idx);
  if (mat === 'dispatch' || mat === 'bwd') return s;
  if (mat === 'combine') return eaTranspose(s);
  throw new Error(`no matrix at mat = ${mat}`);
}

/** 几何（SVG 坐标） */
export const EAX = {
  W: 400,
  H: 252,
  /** 四张卡的面板：GPU g 从 PX + g · PSTEP 起，PW 宽；标题前有一个 SW 见方的色块 */
  PX: 4,
  PSTEP: 100,
  PW: 92,
  HEAD_Y: 10,
  SW: 8,
  /** token 一列 TW 宽、间距 TSTEP；名字的基线 TOK_Y，第一、第二选择两格的上边 CELL_Y */
  TW: 20,
  TSTEP: 24,
  TOK_Y: 22,
  CELL_Y: [26, 40] as const,
  CELL_H: 12,
  /** 按目的卡排好的 8 份：每份 UNIT 宽，段和段之间空 SGAP */
  PERM_TITLE_Y: 63,
  PERM_Y: 67,
  PERM_H: 14,
  UNIT: 11.5,
  SGAP: 1.5,
  /** 放回原位的输出 */
  OUT_TITLE_Y: 93,
  OUT_Y: 97,
  OUT_H: 12,
  /** 份数矩阵：第 j 列从 MX + j · MSTEP 起，格子 MW × MH，第 i 行的上边 MY + i · MYSTEP */
  MAT_TITLE_Y: 124,
  MX: 40,
  MSTEP: 30,
  MW: 28,
  MCOL_Y: 136,
  MY: 140,
  MYSTEP: 18,
  MH: 16,
  MSUM_X: 170,
  MSUM_Y: 222,
  /** 每个 expert 一根柱：第 g 组从 EX + g · ESTEP 起，组里两根柱相距 EPAIR，柱宽 BW，每份 EUNIT 高，底在 BASE */
  EX: 186,
  ESTEP: 54,
  EPAIR: 20,
  BW: 16,
  EUNIT: 7,
  BASE: 210,
  ELABEL_Y: 220,
  GLABEL_Y: 231,
  CAP_X0: 180,
  CAP_X1: 390,
  LEGEND_Y: 246,
} as const;

/** token t 那一列的左边 */
export function eaxTokX(t: number): number {
  const g = eaHomeOf(t);
  return EAX.PX + g * EAX.PSTEP + (t % EA_TPG) * EAX.TSTEP;
}
export interface EaxSeg {
  /** 目的卡 */
  dst: number;
  n: number;
  x: number;
  w: number;
}
/** GPU 的编号：0 到 3 的整数，不是就抛错（段、矩阵的行和列共用） */
function eaxGpu(g: number): number {
  if (!(Number.isInteger(g) && g >= 0 && g < EA_G)) throw new Error(`a GPU in [0, ${EA_G - 1}], got ${g}`);
  return g;
}
/** GPU g 按目的卡排好的段：份数是 0 的不画，每段 n · UNIT − SGAP 宽 */
export function eaxSegs(g: number, send: readonly (readonly number[])[]): EaxSeg[] {
  eaxGpu(g);
  const out: EaxSeg[] = [];
  let cum = 0;
  send[g].forEach((n, dst) => {
    if (n === 0) return;
    out.push({ dst, n, x: EAX.PX + g * EAX.PSTEP + cum * EAX.UNIT, w: n * EAX.UNIT - EAX.SGAP });
    cum += n;
  });
  return out;
}
/** 份数矩阵第 j 列的左边、第 i 行的上边 */
export const eaxMatX = (j: number): number => EAX.MX + eaxGpu(j) * EAX.MSTEP;
export const eaxMatY = (i: number): number => EAX.MY + eaxGpu(i) * EAX.MYSTEP;
/** expert e 那根柱的左边 */
export function eaxBarX(e: number): number {
  return EAX.EX + eaGpuOf(e) * EAX.ESTEP + (e % EA_EPG) * EAX.EPAIR;
}
/** n 份的柱的上边 */
export function eaxBarY(n: number): number {
  if (!(Number.isInteger(n) && n >= 0)) throw new Error(`copies must be a non-negative integer, got ${n}`);
  return EAX.BASE - n * EAX.EUNIT;
}
