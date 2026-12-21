/**
 * lion-sign-descent 的图的设定（示意）：二维的梯度 g = (cos φ, sin φ)（ℓ2 长度是 1），φ 从 0° 到 90°。
 * 照 2409.20325 v2 的命题 1：在某个范数的单位球上找和 g 内积最大的方向 u，gᵀu 就是 g 的对偶范数，
 * 锐度为 h 时最速下降的一步是 Δθ = −(gᵀu/h) u。ℓ2 的 u 是 g/‖g‖₂、对偶范数是 ‖g‖₂；ℓ∞ 的 u 是 sign(g)、对偶范数是 ‖g‖₁（命题 2）。
 */
export const ST_ANGLES: readonly number[] = [0, 15, 30, 45, 60, 75, 90];
export const ST_NORMS: readonly string[] = ['ℓ2', 'ℓ∞'];
export const ST_INIT = { angle: 2, norm: 0 } as const;
/** 图里的锐度：h = 1 */
export const ST_H = 1;

function checkAngle(deg: number) {
  if (!(deg >= 0 && deg <= 90)) throw new Error(`the angle must be in [0, 90] degrees, got ${deg}`);
}
function checkNorm(norm: number) {
  if (!(norm === 0 || norm === 1)) throw new Error(`the norm switch is 0 or 1, got ${norm}`);
}
function checkVec(g: readonly number[]) {
  if (!(g.length === 2 && g.every((x) => Number.isFinite(x)))) throw new Error(`a gradient of two finite numbers, got ${g.length === 2 ? g.join(', ') : g.length + ' numbers'}`);
}

/** φ 度的梯度 (cos φ, sin φ)；cos 90° 在浮点里是 6 × 10⁻¹⁷，不归零的话 sign 会把它当成正数，所以小于 10⁻¹² 的坐标写成 0 */
export function stGrad(deg: number): [number, number] {
  checkAngle(deg);
  const r = (deg * Math.PI) / 180;
  const snap = (x: number) => (Math.abs(x) < 1e-12 ? 0 : x);
  return [snap(Math.cos(r)), snap(Math.sin(r))];
}

/** 单位球上和 g 内积最大的方向：ℓ2 是 g/‖g‖₂，ℓ∞ 是 sign(g)（某个坐标是 0 时 sign 取 0，是一整条边里的中点） */
export function stArgmax(g: readonly number[], norm: number): [number, number] {
  checkVec(g);
  checkNorm(norm);
  if (norm === 0) {
    const n = Math.hypot(g[0], g[1]);
    return n > 0 ? [g[0] / n, g[1] / n] : [0, 0];
  }
  return [Math.sign(g[0]) + 0, Math.sign(g[1]) + 0];
}

/** 对偶范数：gᵀu，u 是上面的方向 */
export function stDual(g: readonly number[], norm: number): number {
  const u = stArgmax(g, norm);
  return g[0] * u[0] + g[1] * u[1];
}

/** 锐度为 h 时最速下降的一步：−(gᵀu/h) u */
export function stStep(g: readonly number[], norm: number, h: number): [number, number] {
  if (!(h > 0 && Number.isFinite(h))) throw new Error(`the sharpness must be a positive finite number, got ${h}`);
  const u = stArgmax(g, norm);
  const s = stDual(g, norm) / h;
  return [-s * u[0] + 0, -s * u[1] + 0];
}

/** u 和 g 的夹角（度）：cos 截到 [−1, 1] 里，ℓ2 时 gᵀu/(‖g‖‖u‖) 在浮点里会比 1 大一点（15° 时是 1 + 4 × 10⁻¹⁶，不截的话 acos 给 NaN） */
export function stAngle(g: readonly number[], norm: number): number {
  const u = stArgmax(g, norm);
  const c = (g[0] * u[0] + g[1] * u[1]) / (Math.hypot(g[0], g[1]) * Math.hypot(u[0], u[1]));
  return (Math.acos(Math.min(1, Math.max(-1, c))) * 180) / Math.PI;
}

const f2 = (x: number) => (x + 0).toFixed(2);

/** SteepestExplorer 的读数：方向 u、‖u‖₂、u 和 g 的夹角、对偶范数 gᵀu、h = 1 时一步的 ℓ2 长度 */
export function stReadouts(deg: number, norm: number) {
  const g = stGrad(deg);
  const u = stArgmax(g, norm);
  const step = stStep(g, norm, ST_H);
  return {
    norm: ST_NORMS[norm],
    u: `(${f2(u[0])}, ${f2(u[1])})`,
    ulen: f2(Math.hypot(u[0], u[1])),
    angle: `${stAngle(g, norm).toFixed(0)}°`,
    dual: f2(stDual(g, norm)),
    step: f2(Math.hypot(step[0], step[1])),
  };
}

/** 图的几何：左边是以原点为中心的两个单位球（半径 R），右边是 φ（0° 到 90°）对对偶范数（0.9 到 1.5） */
export const STX = {
  W: 400,
  H: 192,
  CX: 96,
  CY: 86,
  R: 40,
  BOX: 64,
  RX: 230,
  PW: 150,
  PY: 22,
  PH: 128,
  YMIN: 0.9,
  YMAX: 1.5,
  TICK_Y: 161,
  LEGEND_Y: 187,
} as const;

/** 左边：平面上的点 (x, y) 换成画板坐标（y 朝上） */
export function stxPt(x: number, y: number): [number, number] {
  if (!(Math.abs(x) * STX.R <= STX.BOX && Math.abs(y) * STX.R <= STX.BOX)) throw new Error(`a point inside the box, got ${x}, ${y}`);
  return [Number((STX.CX + x * STX.R).toFixed(2)), Number((STX.CY - y * STX.R).toFixed(2))];
}
/** 右边：φ 度的横坐标 */
export function stxA(deg: number): number {
  checkAngle(deg);
  return Number((STX.RX + (deg * STX.PW) / 90).toFixed(2));
}
/** 右边：对偶范数 v 的纵坐标 */
export function stxV(v: number): number {
  if (!(v >= STX.YMIN && v <= STX.YMAX)) throw new Error(`a dual norm in [0.9, 1.5], got ${v}`);
  return Number((STX.PY + ((STX.YMAX - v) * STX.PH) / (STX.YMAX - STX.YMIN)).toFixed(2));
}
/** 右边的两条曲线：φ = 0°, 1°, …, 90° 时两种范数的对偶范数 */
export function stCurve(norm: number): number[] {
  return Array.from({ length: 91 }, (_, d) => stDual(stGrad(d), norm));
}
