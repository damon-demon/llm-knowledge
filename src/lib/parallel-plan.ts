import { BYTES_PER_PARAM, isSharded, type ZeroStage, type ZeroState } from './zero';

/**
 * parallelism-planning 的图（示意）：一个 70B 模型在 64 张 80 GB 的卡上，三种并行度 (t, p, N_DP)、ZeRO 和重算怎样改每张卡的显存、一步的时间和通信。
 * 形状是示意的：Ψ 取 7 × 10¹⁰ 个参数（约和 Llama 2 70B 一样多），激活按隐藏维度 h = 8192、a = 64 个头、L = 80 层的 GPT 层算（2205.05198 那样的层，不是 Llama 2 70B 的 GQA 和 SwiGLU；这样的层只有 12Lh² ≈ 6.44 × 10¹⁰ 个参数，Ψ 往上取到名字里的 70B），
 * 序列长度 s = 4096、micro-batch b = 1，全局 batch 256 条序列，所以每个流水线一步 m = 256/(N_DP·b) 个 micro-batch。
 * 显存（字节，都是精确的整数）：
 *   模型状态按 src/lib/zero.ts 的 BYTES_PER_PARAM（参数 2、梯度 2、优化器状态 12）和 isSharded：每张卡存 Ψ/(tp) 个参数的状态，ZeRO 再在 N_DP 张卡之间切；
 *   激活按 2205.05198 v1 §4 的账（activation-recompute 那一页的式子），t > 1 时都开序列并行：不重算 sbh(34 + 5as/h)/t，选择性重算 34sbh/t，整层重算每层只存输入 2sbh；
 *   1F1B 的第一级存 min(m, p) 个 micro-batch、每个 L/p 层（这五种配置都是 m ≥ p，所以都是 L 层的量）。
 * 时间（示意）：只扣 1F1B 的 bubble (p − 1)/(m + p − 1) 和重算多做的 FLOPs（HFU/MFU 不重算时是 1，选择性重算 (1 + 2s/9h)/(1 + s/6h)，即 2205.05198 v1 附录 A 正文的每层每个 micro-batch 多 4bs²h 次运算、去掉词表那一项；附录 A 的式 8 比式 7 是 (1 + s/3h)/(1 + s/6h)，和正文对不上；整层重算 4/3），
 *   没算通信和掉队，所以计算那一段是 MFU 的上限。
 * 通信（字节，BF16 每个元素 2 字节，含 ring 的 (t − 1)/t 和 (N_DP − 1)/N_DP）：张量并行每层每个 micro-batch 4 次 all-reduce 的量 2(t − 1)/t·bsh（整层重算 6 次，序列并行反向多出的 all-gather 不算），
 *   数据并行累积 m 个 micro-batch：DDP 和 ZeRO-1 2Ψ'，ZeRO-2 (m + 1)Ψ'，ZeRO-3 3mΨ' 个元素再乘 (N_DP − 1)/N_DP（Ψ' = Ψ/(tp)），
 *   流水线是相邻两级之间一个方向每个 micro-batch bsh/t 个元素。
 */
export const PP_PSI = 70_000_000_000;
export const PP_SHAPE = { h: 8192, a: 64, L: 80, s: 4096, b: 1 } as const;
export const PP_GPUS = 64;
/** 全局 batch，按序列条数 */
export const PP_BATCH = 256;
/** 每张卡的显存（1 GB = 10⁹ 字节） */
export const PP_HBM = 80e9;

export interface PpConfig {
  t: number;
  p: number;
  n: number;
}
/** 「并行配置」滑块的五档：(t, p, N_DP)，乘起来都是 64 */
export const PP_CONFIGS: readonly PpConfig[] = [
  { t: 1, p: 1, n: 64 },
  { t: 8, p: 1, n: 8 },
  { t: 4, p: 2, n: 8 },
  { t: 1, p: 8, n: 8 },
  { t: 8, p: 8, n: 1 },
];
export const PP_ZERO_NAMES: readonly string[] = ['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3'];
export type PpRecomp = 'none' | 'sel' | 'full';
export const PP_RECOMPS: readonly PpRecomp[] = ['none', 'sel', 'full'];
export const PP_RECOMP_NAMES: Readonly<Record<PpRecomp, string>> = { none: '不重算', sel: '选择性重算', full: '整层重算' };
/** 三个滑块的初值（档的序号）：8 × 1 × 8、ZeRO-1、选择性重算 */
export const PP_INIT = { c: 1, z: 1, r: 1 } as const;

export type PpMemKey = 'param' | 'grad' | 'optim' | 'act';
/** 显存条里从左往右的顺序 */
export const PP_MEM_KEYS: readonly PpMemKey[] = ['param', 'grad', 'optim', 'act'];
export type PpTimeKey = 'compute' | 'recomp' | 'bubble';
/** 时间条里从左往右的顺序 */
export const PP_TIME_KEYS: readonly PpTimeKey[] = ['compute', 'recomp', 'bubble'];

const posInt = (x: number) => Number.isInteger(x) && x > 0;

/** p 是正整数、整除层数：配置的守卫和第一级的层数共用 */
function checkStages(p: number) {
  if (!posInt(p) || PP_SHAPE.L % p !== 0) throw new Error(`p must divide the layers L = ${PP_SHAPE.L}, got p = ${p}`);
}

/** 配置的守卫，按这个顺序查：t、p、N_DP 是正整数，t 整除头数，p 整除层数，N_DP·b 整除全局 batch，t·p·N_DP 是 64 张卡 */
export function ppCheckConfig(c: PpConfig): void {
  const { t, p, n } = c;
  if (![t, p, n].every(posInt)) throw new Error(`the parallel degrees t, p, N_DP must be positive integers, got ${t}, ${p}, ${n}`);
  const { a, b } = PP_SHAPE;
  // tensor-parallel 那一页要 a 和 4h 都被 t 整除；这里 4h = 512a，整除 a 就整除 4h，所以只查 a
  if (a % t !== 0) throw new Error(`t must divide the heads a = ${a}, got t = ${t}`);
  checkStages(p);
  if (PP_BATCH % (n * b) !== 0) throw new Error(`N_DP·b must divide the global batch ${PP_BATCH}, got N_DP = ${n}`);
  if (t * p * n !== PP_GPUS) throw new Error(`t·p·N_DP must be the ${PP_GPUS} GPUs, got ${t}·${p}·${n} = ${t * p * n}`);
}

/** 每个流水线一步的 micro-batch 数 m = 全局 batch/(N_DP·b) */
export function ppMicroBatches(c: PpConfig): number {
  ppCheckConfig(c);
  return PP_BATCH / (c.n * PP_SHAPE.b);
}

function checkRecomp(r: PpRecomp) {
  if (!PP_RECOMPS.includes(r)) throw new Error(`the recompute mode is none, sel or full, got ${r}`);
}

export interface PpShape {
  h: number;
  a: number;
  s: number;
  b: number;
}
/**
 * 一层存下的激活（字节），t > 1 时开序列并行（t = 1 时开不开一样）：不重算 (34sbh + 5as²b)/t，选择性重算 34sbh/t，整层重算 2sbh（每层只存输入，不除以 t）。
 * 形状作参数传进来，单元测试拿 GPT-3 175B 的形状和 src/lib/act-memory.ts 的 amLayer 对上。
 */
export function ppLayerActAt(shape: PpShape, t: number, r: PpRecomp): number {
  const { h, a, s, b } = shape;
  if (![h, a, s, b].every(posInt)) throw new Error(`the shape h, a, s, b must be positive integers, got ${h}, ${a}, ${s}, ${b}`);
  if (!posInt(t)) throw new Error(`the tensor-parallel degree must be a positive integer, got ${t}`);
  checkRecomp(r);
  const sbh = s * b * h;
  if (r === 'full') return 2 * sbh;
  return (34 * sbh + (r === 'none' ? 5 * a * s * s * b : 0)) / t;
}

/** 本图的形状下一层的激活 */
export function ppLayerAct(t: number, r: PpRecomp): number {
  return ppLayerActAt(PP_SHAPE, t, r);
}

/** 1F1B 时第一级存的层数：min(m, p) 个 micro-batch，每个 L/p 层 */
export function ppFirstStageLayers(p: number, m: number): number {
  checkStages(p);
  if (!posInt(m)) throw new Error(`the number of micro-batches m must be a positive integer, got ${m}`);
  return (PP_SHAPE.L / p) * Math.min(m, p);
}

function checkZero(z: number): asserts z is ZeroStage {
  if (!(z === 0 || z === 1 || z === 2 || z === 3)) throw new Error(`the ZeRO stage is 0, 1, 2 or 3, got ${z}`);
}

/** 模型状态（字节）：每张卡 Ψ/(tp) 个参数的参数、梯度、优化器状态，ZeRO 切的那几种再除以 N_DP */
export function ppState(z: number, c: PpConfig): Record<ZeroState, number> {
  checkZero(z);
  ppCheckConfig(c);
  const g = PP_PSI / (c.t * c.p);
  const per = (st: ZeroState) => (BYTES_PER_PARAM[st] * g) / (isSharded(z, st) ? c.n : 1);
  return { param: per('param'), grad: per('grad'), optim: per('optim') };
}

export interface PpMemory extends Record<PpMemKey, number> {
  total: number;
}
/** 每张卡的显存：模型状态加第一级的激活 */
export function ppMemory(c: PpConfig, z: number, r: PpRecomp): PpMemory {
  const st = ppState(z, c);
  const act = ppFirstStageLayers(c.p, ppMicroBatches(c)) * ppLayerAct(c.t, r);
  return { ...st, act, total: st.param + st.grad + st.optim + act };
}

/** HFU/MFU：重算多做的 FLOPs 和模型 FLOPs 之比加 1 */
export function ppRatio(r: PpRecomp): number {
  checkRecomp(r);
  const { s, h } = PP_SHAPE;
  if (r === 'none') return 1;
  if (r === 'sel') return (1 + (2 * s) / (9 * h)) / (1 + s / (6 * h));
  return 4 / 3;
}

/** 1F1B 的 bubble 占一步的比例 (p − 1)/(m + p − 1) */
export function ppBubble(p: number, m: number): number {
  if (!posInt(p)) throw new Error(`the number of stages p must be a positive integer, got ${p}`);
  if (!posInt(m)) throw new Error(`the number of micro-batches m must be a positive integer, got ${m}`);
  return (p - 1) / (m + p - 1);
}

/** 一步的时间（示意）怎样分：bubble、重算多做的前向和剩下的计算（MFU 的上限），加起来是 1 */
export function ppTime(c: PpConfig, r: PpRecomp): Record<PpTimeKey, number> {
  const bubble = ppBubble(c.p, ppMicroBatches(c));
  const compute = (1 - bubble) / ppRatio(r);
  return { compute, recomp: 1 - bubble - compute, bubble };
}

export type PpCommKey = 'tp' | 'dp' | 'pp';
/** 一步的通信（字节，BF16）：张量并行和数据并行是每张卡发的，流水线是相邻两级之间一个方向的 */
export function ppComm(c: PpConfig, z: number, r: PpRecomp): Record<PpCommKey, number> {
  checkZero(z);
  checkRecomp(r);
  const m = ppMicroBatches(c);
  const { t, p, n } = c;
  const { s, b, h, L } = PP_SHAPE;
  const bsh = b * s * h;
  const tp = m * (L / p) * (r === 'full' ? 6 : 4) * ((2 * (t - 1)) / t) * bsh * 2;
  const times = z <= 1 ? 2 : z === 2 ? m + 1 : 3 * m;
  const dp = times * ((n - 1) / n) * (PP_PSI / (t * p)) * 2;
  const pp = p > 1 ? ((m * bsh) / t) * 2 : 0;
  return { tp, dp, pp };
}

/** 字节数的读数：0 写成「0」，别的按 10 进制的 MB、GB、TB 取三位有效数字（toPrecision(3)），数和单位之间是不断行的空格；只收 0 和 [10⁶, 999.5 × 10¹²) */
export function ppFmt(x: number): string {
  if (x === 0) return '0';
  if (!(x >= 1e6 && x < 999.5e12)) throw new Error(`bytes are 0 or in [1e6, 999.5e12), got ${x}`);
  const units: readonly (readonly [number, string])[] = [
    [1e6, 'MB'],
    [1e9, 'GB'],
    [1e12, 'TB'],
  ];
  let i = x >= 1e12 ? 2 : x >= 1e9 ? 1 : 0;
  // 进位到 1000 时换下一个单位（999.6 MB 写成 1.00 GB）
  if (i < 2 && Number((x / units[i][0]).toPrecision(3)) >= 1000) i += 1;
  return `${(x / units[i][0]).toPrecision(3)}\u00a0${units[i][1]}`;
}

/** 比例的读数：0 写成「0」，别的是三位有效数字的百分数；只收 0 和 [10⁻⁸, 1] */
export function ppPct(r: number): string {
  if (r === 0) return '0';
  if (!(r >= 1e-8 && r <= 1)) throw new Error(`a share is 0 or in [1e-8, 1], got ${r}`);
  return `${(100 * r).toPrecision(3)}%`;
}

export interface PpReadouts {
  cfg: string;
  m: string;
  zero: string;
  re: string;
  param: string;
  grad: string;
  optim: string;
  act: string;
  total: string;
  fit: string;
  bubble: string;
  recomp: string;
  compute: string;
  tp: string;
  dp: string;
  pp: string;
}

function checkSwitches(ci: number, z: number, ri: number) {
  if (PP_CONFIGS[ci] === undefined) throw new Error(`the configuration switch is an integer in [0, ${PP_CONFIGS.length - 1}], got ${ci}`);
  if (PP_ZERO_NAMES[z] === undefined) throw new Error(`the ZeRO switch is an integer in [0, 3], got ${z}`);
  if (PP_RECOMPS[ri] === undefined) throw new Error(`the recompute switch is an integer in [0, 2], got ${ri}`);
}

/** 读数：三个滑块的档（配置、ZeRO、重算的序号） */
export function ppReadouts(ci: number, z: number, ri: number): PpReadouts {
  checkSwitches(ci, z, ri);
  const c = PP_CONFIGS[ci];
  const r = PP_RECOMPS[ri];
  const mem = ppMemory(c, z, r);
  const time = ppTime(c, r);
  const comm = ppComm(c, z, r);
  return {
    cfg: `${c.t} × ${c.p} × ${c.n}`,
    m: String(ppMicroBatches(c)),
    zero: PP_ZERO_NAMES[z],
    re: PP_RECOMP_NAMES[r],
    param: ppFmt(mem.param),
    grad: ppFmt(mem.grad),
    optim: ppFmt(mem.optim),
    act: ppFmt(mem.act),
    total: ppFmt(mem.total),
    fit: mem.total <= PP_HBM ? '放得下' : '放不下',
    bubble: ppPct(time.bubble),
    recomp: ppPct(time.recomp),
    compute: ppPct(time.compute),
    tp: ppFmt(comm.tp),
    dp: ppFmt(comm.dp),
    pp: ppFmt(comm.pp),
  };
}

export const PPX = {
  W: 400,
  H: 150,
  TITLE_Y: 14,
  /** 显存条：0 到 CAP（160 GB）画 BW 宽，超出的不画 */
  Y_MEM: 22,
  AXIS_Y: 42,
  TICK_Y: 53,
  TITLE2_Y: 72,
  /** 时间条：0 到 100% 画 BW 宽 */
  Y_TIME: 80,
  AXIS2_Y: 100,
  TICK2_Y: 111,
  LEGEND_Y: 128,
  LEGEND_Y2: 144,
  X0: 8,
  BW: 280,
  BAR_H: 16,
  CAP: 160e9,
  /** 条右边的小格：从轴的右端空 GAP 起，每格 MINW 宽，格里画一个 CHIP_W × CHIP_H 的色块；显存的合计写在最后一格右边 4 */
  GAP: 4,
  MINW: 8,
  CHIP_W: 6,
  CHIP_H: 10,
} as const;

const fix = (x: number) => Number(x.toFixed(2));

/** 显存条上 bytes 字节处的横坐标，超出 CAP 的画在轴的右端 */
export function ppxMemX(bytes: number): number {
  if (!(Number.isFinite(bytes) && bytes >= 0)) throw new Error(`bytes must be a finite number ≥ 0, got ${bytes}`);
  return fix(PPX.X0 + (Math.min(bytes, PPX.CAP) / PPX.CAP) * PPX.BW);
}

/** 时间条上 frac（0 到 1）处的横坐标 */
export function ppxTimeX(frac: number): number {
  if (!(frac >= 0 && frac <= 1)) throw new Error(`a fraction in [0, 1], got ${frac}`);
  return fix(PPX.X0 + frac * PPX.BW);
}

export interface PpSeg<K extends string> {
  key: K;
  x: number;
  w: number;
}
/** 显存条的各段：按 PP_MEM_KEYS 的顺序从 X0 往右接着画，超出 CAP 的部分不画，看不见（宽为 0）的段不画 */
export function ppxMemSegs(mem: Record<PpMemKey, number>): PpSeg<PpMemKey>[] {
  const out: PpSeg<PpMemKey>[] = [];
  let cum = 0;
  for (const k of PP_MEM_KEYS) {
    const x = ppxMemX(cum);
    cum += mem[k];
    const w = fix(ppxMemX(cum) - x);
    if (w > 0) out.push({ key: k, x, w });
  }
  return out;
}

/** 时间条的各段：按 PP_TIME_KEYS 的顺序，是 0 的段不画；最后一段画到 100% 处 */
export function ppxTimeSegs(time: Record<PpTimeKey, number>): PpSeg<PpTimeKey>[] {
  const out: PpSeg<PpTimeKey>[] = [];
  let cum = 0;
  for (const k of PP_TIME_KEYS) {
    if (time[k] === 0) continue;
    const x = ppxTimeX(Math.min(cum, 1));
    cum += time[k];
    out.push({ key: k, x, w: fix(ppxTimeX(Math.min(cum, 1)) - x) });
  }
  return out;
}

/** 条右边的小格：给出的每个 key 一格，按顺序从 X0 + BW + GAP 起一格接一格，每格 MINW 宽 */
export function ppxSlots<K extends string>(keys: readonly K[]): PpSeg<K>[] {
  const start = PPX.X0 + PPX.BW + PPX.GAP;
  return keys.map((key, i) => ({ key, x: fix(start + i * PPX.MINW), w: PPX.MINW }));
}

/** 小格里的色块：在格子正中，左右各空 (MINW − CHIP_W)/2 */
export function ppxChipX(slot: { x: number }): number {
  return fix(slot.x + (PPX.MINW - PPX.CHIP_W) / 2);
}

/** 显存的合计写在四个小格右边 4 */
export const PPX_TOTAL_X = fix(PPX.X0 + PPX.BW + PPX.GAP + PP_MEM_KEYS.length * PPX.MINW + 4);
