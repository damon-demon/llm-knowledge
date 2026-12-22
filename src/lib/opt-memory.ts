import { BYTES_PER_PARAM } from './zero';

/**
 * optimizer-memory 的图的设定：混合精度训练里每个参数占几个字节。BF16 的参数和梯度各 2 字节，主参数和优化器状态按 FP32、每个数 4 字节。
 * AdamW 合计 2 + 2 + 4 + 4 + 4 = 16，和 src/lib/zero.ts 的 BYTES_PER_PARAM（参数 2、梯度 2、优化器状态 12）一致，这里直接读它、不另写一份。
 * 8-bit AdamW（2110.02861）的 m、v 各 1 字节，每 2048 个数一个缩放；论文没写缩放存成什么，这里按 FP32 算（本页的取法）。
 * GaLore（2403.03507）和 Adafactor 的状态和矩阵的形状有关，这里按一个 4096 × 4096 的矩阵算：GaLore 存投影以后 r × 4096 的 m、v 和 4096 × r 的投影矩阵（都按 FP32），
 * Adafactor 的二阶矩只存每行、每列一个数（论文存和，torch 2.12.0、2.15.0 的 torch.optim.Adafactor 存均值），不带动量。Lion 和 Muon 只存一个动量；SGD 不带动量，什么状态都不存。
 */
export type OmPart = 'param' | 'grad' | 'master' | 'm' | 'v' | 'extra';
export const OM_PARTS: readonly OmPart[] = ['param', 'grad', 'master', 'm', 'v', 'extra'];
export const OM_OPTS: readonly string[] = ['AdamW', '8-bit AdamW', 'GaLore', 'Lion / Muon', 'Adafactor', 'SGD'];
/** GaLore 的秩 r 的五档 */
export const OM_RANKS: readonly number[] = [128, 256, 512, 1024, 2048];
/** 主参数开关的两档：0 是存一份 FP32 的主参数，1 是不存、更新直接写进 BF16 的参数 */
export const OM_MASTER: readonly string[] = ['FP32', '不存'];
/** 两个滑块的初值：存 FP32 的主参数，r = 1024（OM_RANKS 的第 3 档，0 起） */
export const OM_INIT = { master: 0, r: 3 } as const;
/** 矩阵是 OM_DIM × OM_DIM */
export const OM_DIM = 4096;
/** 8-bit 量化每块的个数 */
export const OM_BLOCK = 2048;
/** FP32 一个数的字节：zero.ts 的优化器状态 12 字节是主参数、m、v 各一个 FP32 */
export const OM_FP32 = BYTES_PER_PARAM.optim / 3;

function checkOpt(opt: number) {
  if (!(Number.isInteger(opt) && opt >= 0 && opt <= 5)) throw new Error(`the optimizer index is an integer in [0, 5], got ${opt}`);
}
function checkMaster(master: number) {
  if (!(master === 0 || master === 1)) throw new Error(`the master switch is 0 or 1, got ${master}`);
}
function checkRank(r: number) {
  if (!OM_RANKS.includes(r)) throw new Error(`the rank is one of 128, 256, 512, 1024, 2048, got ${r}`);
}

/** 第 opt 种优化器每个参数各部分的字节：参数、梯度、主参数、m、v、其他（8-bit 的缩放、GaLore 的投影矩阵） */
export function omBytes(opt: number, master: number, r: number): Record<OmPart, number> {
  checkOpt(opt);
  checkMaster(master);
  checkRank(r);
  const b: Record<OmPart, number> = { param: BYTES_PER_PARAM.param, grad: BYTES_PER_PARAM.grad, master: master === 0 ? OM_FP32 : 0, m: 0, v: 0, extra: 0 };
  if (opt === 0) {
    b.m = OM_FP32;
    b.v = OM_FP32;
  } else if (opt === 1) {
    b.m = 1;
    b.v = 1;
    b.extra = (2 * OM_FP32) / OM_BLOCK;
  } else if (opt === 2) {
    const each = (OM_FP32 * r) / OM_DIM;
    b.m = each;
    b.v = each;
    b.extra = each;
  } else if (opt === 3) {
    b.m = OM_FP32;
  } else if (opt === 4) {
    b.v = (OM_FP32 * 2 * OM_DIM) / (OM_DIM * OM_DIM);
  }
  return b;
}

/** 每个参数合计的字节 */
export function omTotal(opt: number, master: number, r: number): number {
  const b = omBytes(opt, master, r);
  return OM_PARTS.reduce((s, p) => s + b[p], 0);
}

/** 优化器状态的字节：m、v 和其他，不含主参数 */
export function omState(opt: number, r: number): number {
  const b = omBytes(opt, 0, r);
  return b.m + b.v + b.extra;
}

/** 字节的写法：最多三位小数，末尾的 0 去掉（10.00390625 写成「10.004」，11 写成「11」） */
export function omFmt(x: number): string {
  if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a non-negative finite number of bytes, got ${x}`);
  return String(Number(x.toFixed(3)));
}

/** 比例的写法：百分数，最多四位小数（图里的比例都是 2 的幂的分数，写出来是精确的，「4.6875」「37.5」） */
export function omPct(x: number): string {
  if (!(x >= 0 && Number.isFinite(x))) throw new Error(`a non-negative finite ratio, got ${x}`);
  return `${Number((x * 100).toFixed(4))}%`;
}

/** OptMemoryExplorer 的读数：主参数、AdamW 的合计、两个矩的字节、8-bit 的缩放、GaLore 的 r、它的 m、v 和投影矩阵各几字节、它的状态是 AdamW 的几成，以及六根条的合计；数和「字节」之间是不换行的空格 */
export function omReadouts(master: number, r: number) {
  checkMaster(master);
  checkRank(r);
  return {
    master: master === 0 ? 'FP32，4\u00a0字节' : '不存',
    adamw: `${omFmt(omTotal(0, master, r))}\u00a0字节`,
    fp32: `${omFmt(OM_FP32)}\u00a0字节`,
    int8: `${omFmt(omBytes(1, master, r).m)}\u00a0字节`,
    scale: `${omFmt(omBytes(1, master, r).extra)}\u00a0字节`,
    r: String(r),
    each: `${omFmt(omBytes(2, master, r).m)}\u00a0字节`,
    ratio: omPct(omState(2, r) / omState(0, r)),
    totals: OM_OPTS.map((_, i) => omFmt(omTotal(i, master, r))),
  };
}

/** 图的几何：每种优化器一根横条，横轴是每个参数的字节，0 到 16，每字节 17 */
export const OMX = {
  W: 400,
  H: 194,
  LABEL_X: 78,
  X0: 84,
  BAR_W: 272,
  BMAX: 16,
  TITLE_Y: 12,
  Y0: 20,
  ROW: 22,
  BAR_H: 14,
  AXIS_Y: 147,
  TICK_Y: 161,
  NAME_Y: 173,
  LEGEND_Y: 189,
} as const;

/** 字节 b 的横坐标 */
export function omxX(b: number): number {
  if (!(b >= 0 && b <= OMX.BMAX)) throw new Error(`bytes in [0, 16], got ${b}`);
  return Number((OMX.X0 + (b * OMX.BAR_W) / OMX.BMAX).toFixed(2));
}
/** 第 i 根条的上边 */
export function omxY(i: number): number {
  checkOpt(i);
  return OMX.Y0 + i * OMX.ROW;
}

export interface OmSeg {
  part: OmPart;
  bytes: number;
  x: number;
  w: number;
}
/** 第 opt 根条的各段：按参数、梯度、主参数、m、v、其他的次序从左往右排，0 字节的段不画 */
export function omSegments(opt: number, master: number, r: number): OmSeg[] {
  const b = omBytes(opt, master, r);
  const out: OmSeg[] = [];
  let at = 0;
  for (const part of OM_PARTS) {
    if (b[part] === 0) continue;
    const x = omxX(at);
    at += b[part];
    out.push({ part, bytes: b[part], x, w: Number((omxX(at) - x).toFixed(2)) });
  }
  return out;
}
