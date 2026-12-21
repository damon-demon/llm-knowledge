/** relative-position-bias 的图的设定：32 个位置的因果偏置矩阵，8 个头；T5 照 transformers v5.27.1 里 decoder 的分桶（单向，32 个桶，最远 128） */
export const PB_T = 32;
export const PB_H = 8;
export const PB_BUCKETS = 32;
export const PB_MAX_DIST = 128;
/** 「方法」开关的两档、它们的联动 key，和两个滑块的初值 */
export const PB_METHODS: readonly string[] = ['T5 分桶', 'ALiBi'];
export const PB_KEYS: readonly string[] = ['t5', 'alibi'];
export const PB_METHOD_INIT = 1;
export const PB_HEAD_INIT = 4;

/** H 是 2 的幂时第 h 个头（h = 1 到 H）的 ALiBi 斜率 2^(−8h/H) */
export function pbSlope(h: number, H: number): number {
  if (!(Number.isInteger(H) && H >= 1 && (H & (H - 1)) === 0)) throw new Error(`the number of heads must be a power of 2 here, got ${H}`);
  if (!(Number.isInteger(h) && h >= 1 && h <= H)) throw new Error(`head ${h} out of range 1 to ${H}`);
  return 2 ** ((-8 * h) / H);
}

/**
 * T5 的分桶（和 transformers v5.27.1 的 T5Attention._relative_position_bucket 一样）：rel = key 的位置 − query 的位置。
 * 双向时一半的桶给 rel > 0；单向（decoder）时只看 rel ≤ 0 的距离 n = −rel。n 小于 max_exact（这一侧桶数的一半：单向 16，双向 8）时一个距离一个桶，
 * 往后按 log(n/max_exact)/log(max_distance/max_exact) 分到剩下的桶，超过的都落进最后一个桶。
 */
export function t5Bucket(rel: number, bidirectional: boolean, numBuckets = PB_BUCKETS, maxDistance = PB_MAX_DIST): number {
  if (!Number.isInteger(rel)) throw new Error(`the relative position must be an integer, got ${rel}`);
  if (!(Number.isInteger(numBuckets) && numBuckets >= 4 && numBuckets % 4 === 0)) throw new Error(`the number of buckets must be a positive multiple of 4, got ${numBuckets}`);
  let nb = numBuckets;
  let out = 0;
  let n: number;
  if (bidirectional) {
    nb = nb / 2;
    if (rel > 0) out += nb;
    n = Math.abs(rel);
  } else {
    n = Math.max(-rel, 0);
  }
  const maxExact = nb / 2;
  if (!(maxDistance > maxExact)) throw new Error(`max_distance must be larger than ${maxExact}, got ${maxDistance}`);
  if (n < maxExact) return out + n;
  const large = maxExact + Math.floor((Math.log(n / maxExact) / Math.log(maxDistance / maxExact)) * (nb - maxExact));
  return out + Math.min(large, nb - 1);
}

/** decoder 的第 b 个桶里最近的距离（图的 T5 示意偏置用它） */
export function t5FirstDistance(b: number): number {
  if (!(Number.isInteger(b) && b >= 0 && b < PB_BUCKETS)) throw new Error(`bucket ${b} out of range`);
  let n = 0;
  while (n < PB_MAX_DIST && t5Bucket(-n, false) < b) n++;
  return n;
}

function checkMethod(method: number) {
  if (!(method === 0 || method === 1)) throw new Error(`the method switch is 0 or 1, got ${method}`);
}
function checkHead(h: number) {
  if (!(Number.isInteger(h) && h >= 1 && h <= PB_H)) throw new Error(`head ${h} out of range 1 to ${PB_H}`);
}

/**
 * 第 h 个头给 query 位置 i、key 位置 j（j ≤ i）的偏置。ALiBi 是精确的 −mₕ·(i − j)；
 * T5 的偏置是学出来的，图里取 −mₕ 乘上这个距离所在的桶里最近的距离（示意，只为看出分桶）。
 */
export function pbBias(method: number, h: number, i: number, j: number): number {
  checkMethod(method);
  checkHead(h);
  if (!(Number.isInteger(i) && Number.isInteger(j) && j >= 0 && j <= i && i < PB_T)) throw new Error(`need 0 ≤ j ≤ i < ${PB_T}, got i = ${i}, j = ${j}`);
  const mu = pbSlope(h, PB_H);
  const dist = method === 1 ? i - j : t5FirstDistance(t5Bucket(j - i, false));
  return -mu * dist;
}

/** 最后一行（i = 31）内容分数都一样时的注意力权重，按距离 k = i − j = 0 到 31 排 */
export function pbWeights(method: number, h: number): number[] {
  const i = PB_T - 1;
  const e = Array.from({ length: PB_T }, (_, k) => Math.exp(pbBias(method, h, i, i - k)));
  const z = e.reduce((s, x) => s + x, 0);
  return e.map((x) => x / z);
}

/** 2 的整数次幂写成 1/整数 */
function frac(x: number): string {
  return `1/${Math.round(1 / x)}`;
}

/** 图下面的读数 */
export function pbReadouts(method: number, h: number) {
  const w = pbWeights(method, h);
  let acc = 0;
  let half = 0;
  while (acc + w[half] < 0.5) acc += w[half++];
  const mu = pbSlope(h, PB_H);
  return {
    name: PB_METHODS[method],
    key: PB_KEYS[method],
    h,
    slope: frac(mu),
    far: `−${PB_T - 1}/${Math.round(1 / mu)}`,
    w0: w[0].toFixed(3),
    w31: w[PB_T - 1].toFixed(3),
    half,
    wide: new Set(Array.from({ length: 16 }, (_, k) => t5Bucket(-(16 + k), false))).size,
  };
}

/** 图的几何：左边是 32 × 32 的偏置矩阵（只画 j ≤ i），右边是最后一行的权重随距离的柱子 */
export const PBX = {
  W: 400,
  H: 200,
  X0: 44,
  Y0: 28,
  C: 4.4,
  BX0: 216,
  BW: 5.3,
  BAR: 3.9,
  BY: 168.8,
  SCALE: 340,
  TICK_Y: 183,
  NAME_Y: 196,
} as const;

/** 矩阵第 j 列的左边、第 i 行的上边 */
export function pbxCol(j: number): number {
  if (!(Number.isInteger(j) && j >= 0 && j < PB_T)) throw new Error(`column ${j} out of range`);
  return Number((PBX.X0 + j * PBX.C).toFixed(2));
}
export function pbxRow(i: number): number {
  if (!(Number.isInteger(i) && i >= 0 && i < PB_T)) throw new Error(`row ${i} out of range`);
  return Number((PBX.Y0 + i * PBX.C).toFixed(2));
}
/** 距离 k 那根柱子的左边和中线 */
export function pbxBar(k: number): number {
  if (!(Number.isInteger(k) && k >= 0 && k < PB_T)) throw new Error(`distance ${k} out of range`);
  return Number((PBX.BX0 + k * PBX.BW + (PBX.BW - PBX.BAR) / 2).toFixed(2));
}
export function pbxMid(k: number): number {
  return Number((pbxBar(k) + PBX.BAR / 2).toFixed(2));
}
/** 权重 w 的柱高 */
export function pbxH(w: number): number {
  if (!(w >= 0 && w <= 0.4)) throw new Error(`a weight in [0, 0.4], got ${w}`);
  return Number((w * PBX.SCALE).toFixed(2));
}
/** 格子的填色比例 e^(偏置)，三位小数 */
export function pbxFill(bias: number): number {
  if (!(bias <= 0)) throw new Error(`a bias of at most 0, got ${bias}`);
  return Number(Math.exp(bias).toFixed(3));
}
