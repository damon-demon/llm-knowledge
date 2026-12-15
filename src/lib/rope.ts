/** RoPE 第 i 对维度（i = 0 … d/2 − 1）的角频率 θ_i = base^(−2i/d) */
export function ropeTheta(i: number, d: number, base = 10000): number {
  if (!Number.isInteger(d) || d < 2 || d % 2 !== 0) throw new Error(`ropeTheta: d must be a positive even integer, got ${d}`);
  if (!Number.isInteger(i) || i < 0 || i >= d / 2) throw new Error(`ropeTheta: pair index must be in [0, ${d / 2 - 1}], got ${i}`);
  return base ** ((-2 * i) / d);
}

/** 第 i 对维度转一整圈需要的 token 数：λ_i = 2π / θ_i */
export function ropeWavelength(i: number, d: number, base = 10000): number {
  return (2 * Math.PI) / ropeTheta(i, d, base);
}

/** 把平面向量 (x, y) 逆时针旋转 a 弧度 */
export function rotate2(x: number, y: number, a: number): [number, number] {
  const c = Math.cos(a);
  const s = Math.sin(a);
  return [x * c - y * s, x * s + y * c];
}

/** d 维向量 v 放在位置 pos 上做 RoPE：第 i 对 (v[2i], v[2i+1]) 旋转 pos·θ_i */
export function applyRope(v: number[], pos: number, base = 10000): number[] {
  const d = v.length;
  const out = [...v];
  for (let i = 0; i < d / 2; i++) {
    const [a, b] = rotate2(v[2 * i], v[2 * i + 1], pos * ropeTheta(i, d, base));
    out[2 * i] = a;
    out[2 * i + 1] = b;
  }
  return out;
}

/** q 在位置 m、k 在位置 n 时 RoPE 之后的点积 */
export function ropeDot(q: number[], k: number[], m: number, n: number, base = 10000): number {
  if (q.length !== k.length) throw new Error('ropeDot: q and k must have the same length');
  const a = applyRope(q, m, base);
  const b = applyRope(k, n, base);
  return a.reduce((s, x, j) => s + x * b[j], 0);
}

/** RoPE 示意图的几何（SVG 坐标）：宽、高、钟面半径、钟面圆心 y、两行标签的 y */
export const RC = { W: 320, H: 128, R: 30, CY: 44, LY1: 96, LY2: 112 } as const;

/** 第 j 个钟面的圆心 x：n 个钟面均匀铺满宽度 */
export function clockX(j: number, n: number): number {
  return (RC.W * (j + 0.5)) / n;
}

/** 钟面上角度 a 的指针终点（SVG 的 y 轴朝下，所以逆时针要减 sin） */
export function handTip(cx: number, a: number, r: number = RC.R): { x: number; y: number } {
  return { x: Number((cx + r * Math.cos(a)).toFixed(2)), y: Number((RC.CY - r * Math.sin(a)).toFixed(2)) };
}
