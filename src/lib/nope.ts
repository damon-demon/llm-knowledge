/** nope-interleaved 的图的设定：Llama 4 Scout 的 48 层（照 `transformers` v5.27.1 的配置，每 4 层的第 4 层不加位置编码）、因果 mask 下 64 个位置的均匀注意力、目标 key 的 logit 比其余的高 9 */
export const NP_LAYERS = 48;
export const NP_INTERVAL = 4;
export const NP_M = 64;
export const NP_GAP = 9;
/** Llama 4 的温度（照 `transformers` v5.27.1）：q 乘上 1 + 0.1·ln(1 + ⌊(p + 1)/8192⌋)，只在不加位置编码的层 */
export const NP_FLOOR = 8192;
export const NP_ATTN_SCALE = 0.1;
/** 右边的横轴：上下文长度 T = 2^k，k = 10 到 24 */
export const NP_KS: readonly number[] = Array.from({ length: 15 }, (_, i) => 10 + i);
/** 「温度」开关的两档、它们的联动 key，和两个滑块的初值 */
export const NP_TEMPS: readonly string[] = ['不调', 'Llama 4'];
export const NP_KEYS: readonly string[] = ['plain', 'llama4'];
export const NP_TEMP_INIT = 0;
export const NP_M_INIT = 8;

function checkLayer(layer: number) {
  if (!(Number.isInteger(layer) && layer >= 0 && layer < NP_LAYERS)) throw new Error(`layer ${layer} out of range 0 to ${NP_LAYERS - 1}`);
}

/** 第 layer 层（从 0 数）是不是不加位置编码的层：(layer + 1) 是 4 的倍数 */
export function npIsNope(layer: number): boolean {
  checkLayer(layer);
  return (layer + 1) % NP_INTERVAL === 0;
}

/** 内容分数都一样、只有 <bos> 的 value 是 1 时，位置 m（从 0 数，<bos> 在位置 0）这一层的输出：均匀地分给 m + 1 个 key，得到 1/(m + 1) */
export function npUniform(m: number): number {
  if (!(Number.isInteger(m) && m >= 0)) throw new Error(`the position must be a non-negative integer, got ${m}`);
  return 1 / (m + 1);
}

/** Llama 4（照 `transformers` v5.27.1）给位置 p（从 0 数）的 query 乘的数：1 + 0.1·ln(1 + ⌊(p + 1)/8192⌋)，p + 1 < 8192 时是 1 */
export function npLlama4Scale(p: number): number {
  if (!(Number.isInteger(p) && p >= 0)) throw new Error('positions must be non-negative integers');
  return 1 + NP_ATTN_SCALE * Math.log(1 + Math.floor((p + 1) / NP_FLOOR));
}

/** T 个 key 里一个目标的 logit 比其余 T − 1 个高 gap，logit 整体乘上 scale 以后目标分到的权重 */
export function npTarget(T: number, gap: number, scale: number): number {
  if (!(Number.isInteger(T) && T >= 1)) throw new Error('the number of keys must be positive integers');
  if (!(Number.isFinite(gap) && Number.isFinite(scale) && scale > 0)) throw new Error(`the gap must be finite and the scale positive, got ${gap} and ${scale}`);
  return 1 / (1 + (T - 1) * Math.exp(-scale * gap));
}

function checkPos(m: number) {
  if (!(Number.isInteger(m) && m >= 0 && m < NP_M)) throw new Error(`position ${m} out of range`);
}

function checkTemp(temp: number) {
  if (!(temp === 0 || temp === 1)) throw new Error(`the temperature switch is 0 or 1, got ${temp}`);
}

/** 右边的曲线：T = 2^10 到 2^24 时目标的权重；Llama 4 那一档在不加位置编码的层里按最后一个 query 的位置 p = T − 1 乘上温度 */
export function npCurve(temp: number): number[] {
  checkTemp(temp);
  return NP_KS.map((k) => {
    const T = 2 ** k;
    return npTarget(T, NP_GAP, temp ? npLlama4Scale(T - 1) : 1);
  });
}

/** 图下面的读数 */
export function npReadouts(temp: number, m: number) {
  checkTemp(temp);
  checkPos(m);
  const c = npCurve(temp);
  const at = (k: number) => c[NP_KS.indexOf(k)];
  return {
    name: NP_TEMPS[temp],
    key: NP_KEYS[temp],
    m,
    frac: `1/${m + 1}`,
    w13: at(13).toFixed(3),
    w20: at(20).toFixed(3),
    w24: at(24).toFixed(3),
    scale20: (temp ? npLlama4Scale(2 ** 20 - 1) : 1).toFixed(3),
  };
}

/** 图的几何：顶上一行 48 层，左边是 64 个位置的输出，右边是目标的权重随 log₂ T 的曲线 */
export const NPX = {
  W: 400,
  H: 214,
  SX0: 70,
  SW: 6.5,
  SY: 12,
  SH: 9,
  X0: 44,
  BW: 2.2,
  BAR: 1.6,
  Y0: 52,
  YH: 110,
  RX0: 226,
  RDX: 11,
  TICK_Y: 176,
  NAME_Y: 192,
  LEGEND_Y: 208,
} as const;

/** 第 layer 层那一格的左边 */
export function npxLayer(layer: number): number {
  checkLayer(layer);
  return Number((NPX.SX0 + layer * NPX.SW).toFixed(2));
}
/** 位置 m 那根柱子的左边 */
export function npxBar(m: number): number {
  checkPos(m);
  return Number((NPX.X0 + m * NPX.BW + (NPX.BW - NPX.BAR) / 2).toFixed(2));
}
/** 权重或输出 v ∈ [0, 1] 的纵坐标 */
export function npxY(v: number): number {
  if (!(v >= 0 && v <= 1)) throw new Error(`a value in [0, 1], got ${v}`);
  return Number((NPX.Y0 + NPX.YH * (1 - v)).toFixed(2));
}
/** T = 2^k 的横坐标 */
export function npxK(k: number): number {
  if (!(Number.isInteger(k) && k >= NP_KS[0] && k <= NP_KS[NP_KS.length - 1])) throw new Error(`k ${k} out of range 10 to 24`);
  return NPX.RX0 + (k - NP_KS[0]) * NPX.RDX;
}
