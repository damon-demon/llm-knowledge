/**
 * activation-recompute 的图（示意）：2205.05198 v1 §4.1 的每层激活账，按 GPT-3 175B 的形状（h = 12288、a = 96 个头、L = 96 层）、micro-batch b = 1 算。
 * 激活按 16 位存、每个元素 2 字节，dropout 的 mask 每个元素 1 字节；只算 Transformer 层里的激活（嵌入、输出层、流水线在途的 micro-batch 都不算），字节数都是精确的整数。
 * 一层的五项（论文 §4.1 的逐项，本页把它们分成五段）：
 *   score：分数和 softmax 这一段，5as²b（softmax 的输出 2as²b、它的 dropout mask as²b、dropout 的输出 2as²b）；
 *   attn：attention 的线性部分，10sbh（QKV 共用的输入 2、Q 和 K 4、V 2、输出投影的输入 2）；
 *   mlp：MLP，18sbh（第一个线性层的输入 2、GeLU 的输入 8、第二个线性层的输入 8）；
 *   ln：两个 LayerNorm 的输入，4sbh；
 *   mask：attention 和 MLP 后面两个 dropout 的 mask，2sbh。
 * 合计 sbh(34 + 5as/h)（式 1）。张量并行 t（式 2）：块里的激活除以 t（Q、K、V、输出投影的输入、GeLU 和第二个线性层的输入，共 24sbh，和 5as²b），
 * 块的输入（QKV 和第一个线性层的输入）、LayerNorm 和两个 dropout 的 mask（共 10sbh）每张卡存一份完整的；序列并行（式 4）把这 10sbh 也按序列切成 1/t，t = 1 时开不开一样。
 * 选择性重算（§5）不存 score 这一段，反向时重算；FlashAttention 也不存它（S、P 反向时重算，dropout 的 mask 由随机数状态重新生成，是本页推的，不算它存的每行的统计量）；两个都开时也只去掉一次。
 */
export const AM_SEQS: readonly number[] = [1024, 2048, 4096, 8192, 16384, 32768];
export const AM_TPS: readonly number[] = [1, 2, 4, 8];
/** GPT-3 175B 的形状（2205.05198 v1 表 3）和 micro-batch */
export const AM_SHAPE = { h: 12288, a: 96, L: 96, b: 1 } as const;
/** 五个滑块的初值（档的序号，开关 0 是关）：s = 2048、t = 8，三个开关都关，就是论文表 2 只开张量并行的那一行 */
export const AM_INIT = { s: 1, t: 3, sp: 0, sel: 0, fa: 0 } as const;

export type AmTerm = 'score' | 'attn' | 'mlp' | 'ln' | 'mask';
/** 条里从左往右的顺序：分数和 softmax 在最左（画出来时它最宽），窄的段在右边；每段接指针的矩形就是它自己看得见的那一段，条的右边另有每段一个 MINW 宽的小格（amSlots），窄的段在小格里也指得到 */
export const AM_TERMS: readonly AmTerm[] = ['score', 'attn', 'mlp', 'ln', 'mask'];
export interface AmOpts {
  sp: boolean;
  sel: boolean;
  fa: boolean;
}

function checkS(s: number) {
  if (!(Number.isInteger(s) && s > 0)) throw new Error(`the sequence length must be a positive integer, got ${s}`);
}
function checkT(t: number) {
  if (!(Number.isInteger(t) && t > 0)) throw new Error(`the tensor-parallel degree must be a positive integer, got ${t}`);
}

/** 一层每一项的字节数 */
export function amTerms(s: number, t: number, o: AmOpts): Record<AmTerm, number> {
  checkS(s);
  checkT(t);
  if (![o.sp, o.sel, o.fa].every((x) => typeof x === 'boolean')) throw new Error(`the switches sp, sel, fa must be true or false, got ${o.sp}, ${o.sel}, ${o.fa}`);
  const { h, a, b } = AM_SHAPE;
  const sbh = s * b * h;
  // 序列并行时，张量并行区以外的 10sbh 也除以 t
  const d = o.sp ? t : 1;
  return {
    score: o.sel || o.fa ? 0 : (5 * a * s * s * b) / t,
    attn: (2 * sbh) / d + (8 * sbh) / t,
    mlp: (2 * sbh) / d + (16 * sbh) / t,
    ln: (4 * sbh) / d,
    mask: (2 * sbh) / d,
  };
}

/** 一层合计（按 AM_TERMS 的顺序加，都是整数，加起来是精确的） */
export function amLayer(s: number, t: number, o: AmOpts): number {
  const x = amTerms(s, t, o);
  return AM_TERMS.reduce((sum, k) => sum + x[k], 0);
}

/** 字节数的读数：0 写成「0」，别的按 10 进制的 MB、GB、TB 取三位有效数字（toPrecision(3)），数和单位之间是不断行的空格；只收 0 和 [10⁶, 999.5 × 10¹²)（再大就舍入成 1000 TB 了） */
export function amFmt(x: number): string {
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

/** 比例的读数：三位有效数字的百分数；只收 [10⁻⁸, 1]（再小 toPrecision 就写成指数了） */
export function amPct(r: number): string {
  if (!(r >= 1e-8 && r <= 1)) throw new Error(`a ratio in [1e-8, 1], got ${r}`);
  return `${(100 * r).toPrecision(3)}%`;
}

export interface AmReadouts {
  s: string;
  t: string;
  score: string;
  attn: string;
  mlp: string;
  ln: string;
  mask: string;
  score0: string;
  attn0: string;
  mlp0: string;
  ln0: string;
  mask0: string;
  layer: string;
  layer0: string;
  ratio: string;
  model: string;
  model0: string;
}

const NONE: AmOpts = { sp: false, sel: false, fa: false };
function checkSwitches(si: number, ti: number, sw: readonly number[]) {
  if (AM_SEQS[si] === undefined) throw new Error(`the sequence switch is an integer in [0, 5], got ${si}`);
  if (AM_TPS[ti] === undefined) throw new Error(`the TP switch is an integer in [0, 3], got ${ti}`);
  if (!sw.every((x) => x === 0 || x === 1)) throw new Error(`the switches are 0 or 1, got ${sw.join(', ')}`);
}

/** 读数：当前设置和「什么都不开」（t = 1、三个开关都关）的每一项、每层合计、整个模型（L 层），和当前是什么都不开的几成 */
export function amReadouts(si: number, ti: number, sp: number, sel: number, fa: number): AmReadouts {
  checkSwitches(si, ti, [sp, sel, fa]);
  const s = AM_SEQS[si];
  const t = AM_TPS[ti];
  const now = amTerms(s, t, { sp: sp === 1, sel: sel === 1, fa: fa === 1 });
  const base = amTerms(s, 1, NONE);
  const layer = amLayer(s, t, { sp: sp === 1, sel: sel === 1, fa: fa === 1 });
  const layer0 = amLayer(s, 1, NONE);
  return {
    s: String(s),
    t: String(t),
    score: amFmt(now.score),
    attn: amFmt(now.attn),
    mlp: amFmt(now.mlp),
    ln: amFmt(now.ln),
    mask: amFmt(now.mask),
    score0: amFmt(base.score),
    attn0: amFmt(base.attn),
    mlp0: amFmt(base.mlp),
    ln0: amFmt(base.ln),
    mask0: amFmt(base.mask),
    layer: amFmt(layer),
    layer0: amFmt(layer0),
    ratio: amPct(layer / layer0),
    model: amFmt(AM_SHAPE.L * layer),
    model0: amFmt(AM_SHAPE.L * layer0),
  };
}

export const AMX = {
  W: 400,
  H: 140,
  TITLE_Y: 14,
  /** 两根条的名字右对齐在这里，条从 X0 起，「什么都不开」那根正好 BW 宽 */
  LABEL_X: 60,
  X0: 66,
  BW: 240,
  BAR_H: 16,
  Y_BASE: 22,
  Y_NOW: 46,
  AXIS_Y: 70,
  TICK_Y: 81,
  NAME_Y: 94,
  LEGEND_Y: 114,
  LEGEND_Y2: 130,
  /** 条右边的小格：第一格离条的右端 GAP，每格 MINW 宽（每一项接指针的地方不窄于它），格里画一个 CHIP_W × CHIP_H 的色块 */
  GAP: 4,
  MINW: 8,
  CHIP_W: 6,
  CHIP_H: 10,
} as const;

const fix = (x: number) => Number(x.toFixed(2));
/** 占「什么都不开」那根条的比例（0 到 1）的横坐标 */
export function amxX(frac: number): number {
  if (!(frac >= 0 && frac <= 1)) throw new Error(`a fraction in [0, 1], got ${frac}`);
  return fix(AMX.X0 + frac * AMX.BW);
}

export interface AmSeg {
  key: AmTerm;
  x: number;
  w: number;
}
/** 一根条的各段：按 AM_TERMS 的顺序从 X0 往右接着画，是 0 的项不画；scale 是「什么都不开」那一层的字节数（整根条的宽） */
export function amSegments(terms: Record<AmTerm, number>, scale: number): AmSeg[] {
  if (!(Number.isFinite(scale) && scale > 0)) throw new Error(`the scale must be a positive finite number, got ${scale}`);
  const out: AmSeg[] = [];
  let cum = 0;
  for (const k of AM_TERMS) {
    const v = terms[k];
    if (v === 0) continue;
    const x = amxX(cum / scale);
    cum += v;
    out.push({ key: k, x, w: fix(amxX(cum / scale) - x) });
  }
  return out;
}

/**
 * 条右边的小格：看得见的每一段一格，按段的顺序（AM_TERMS）从条的右端空 GAP 起一格接一格，每格 MINW 宽、和条一样高。
 * 每段自己那一段也接指针（就是它看得见的那一段，不借别的段的位置），所以指着哪种颜色就点亮哪一项；段再窄，它在小格里也有 MINW 宽的地方接指针。
 */
export function amSlots(segs: readonly AmSeg[]): AmSeg[] {
  if (segs.length === 0) return [];
  const last = segs[segs.length - 1];
  const start = last.x + last.w + AMX.GAP;
  return segs.map((g, i) => ({ key: g.key, x: fix(start + i * AMX.MINW), w: AMX.MINW }));
}

/** 小格里的色块：在格子正中，左右各空 (MINW − CHIP_W)/2 */
export function amChipX(slot: AmSeg): number {
  return fix(slot.x + (AMX.MINW - AMX.CHIP_W) / 2);
}

/** 合计写在一根条的最后一个小格右边 4，不压在小格上 */
export function amTotalX(slots: readonly AmSeg[]): number {
  if (slots.length === 0) throw new Error('a bar has at least one segment, got 0');
  const last = slots[slots.length - 1];
  return fix(last.x + last.w + 4);
}
