/**
 * rl-scaling「图示」的数据和几何：ScaleRL（2510.13786）式 1 的 sigmoid 算力曲线
 * R(C) = R0 + (A − R0) / (1 + (C_mid / C)^B)，横轴是 log C（GPU 小时）。
 * A 是渐近通过率，B 是指数（效率），C_mid 是拿到一半提升（A − R0 的一半）时的算力。
 * 两条 recipe 都是示意：甲由滑块控制，乙固定（效率高、上限低）。
 */

export interface Recipe {
  a: number;
  b: number;
  cMid: number;
}

/** 起点的通过率（示意） */
export const RS_R0 = 0.2;
/** 对照的 recipe 乙：上限低，但很快到顶 */
export const RS_REF: Recipe = { a: 0.55, b: 2, cMid: 1000 };
/** 可调的 recipe 甲的初始值：上限高，起步慢 */
export const RS_INIT: Recipe = { a: 0.65, b: 1.5, cMid: 10 ** 3.5 };
/** 读数取的三个算力 */
export const RS_PROBES = [1000, 10000, 100000] as const;

export const passRate = (c: number, r: Recipe, r0 = RS_R0): number => r0 + (r.a - r0) / (1 + (r.cMid / c) ** r.b);

/** 横轴范围：10^2 到 10^5 GPU 小时 */
export const RS_LOG = [2, 5] as const;

/** 两条曲线在横轴范围里的交点（GPU 小时），从小到大；先在 log C 上取 300 段找变号，再二分 */
export function crossings(p: Recipe, q: Recipe): number[] {
  const f = (l: number) => passRate(10 ** l, p) - passRate(10 ** l, q);
  const [lo, hi] = RS_LOG;
  const n = 300;
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    let a = lo + ((hi - lo) * i) / n;
    let b = lo + ((hi - lo) * (i + 1)) / n;
    if (f(a) === 0) out.push(10 ** a);
    if (f(a) * f(b) >= 0) continue;
    for (let k = 0; k < 50; k++) {
      const m = (a + b) / 2;
      if (f(a) * f(m) <= 0) b = m;
      else a = m;
    }
    out.push(10 ** ((a + b) / 2));
  }
  return out;
}

/** 算力的读数：1000 以下写整数，以上写成 k */
export const rsFmtC = (c: number): string => (c < 1000 ? `${Math.round(c)}` : `${(c / 1000).toFixed(c < 9950 ? 1 : 0).replace(/\.0$/, '')}k`);
/** 一半提升处的通过率：三位小数 */
export const rsFmt3 = (r: number): string => r.toFixed(3);
/** 通过率的读数：两位小数 */
export const rsFmt = (r: number): string => r.toFixed(2);

/** 几何：横轴 log C ∈ [2, 5]，纵轴通过率 ∈ [0, 0.8] */
export const RS = { W: 340, H: 226, X0: 34, X1: 312, Y0: 192, Y1: 14, RMAX: 0.8 } as const;
const r2 = (v: number) => Math.round(v * 100) / 100;
export const rsX = (c: number): number => r2(RS.X0 + ((Math.log10(c) - RS_LOG[0]) / (RS_LOG[1] - RS_LOG[0])) * (RS.X1 - RS.X0));
export const rsY = (r: number): number => r2(RS.Y0 - (r / RS.RMAX) * (RS.Y0 - RS.Y1));

/** 一条 recipe 的曲线：在 log C 上均匀取 61 个点 */
export function curvePath(r: Recipe): string {
  const pts = Array.from({ length: 61 }, (_, i) => {
    const c = 10 ** (RS_LOG[0] + ((RS_LOG[1] - RS_LOG[0]) * i) / 60);
    return `${rsX(c)},${rsY(passRate(c, r))}`;
  });
  return `M${pts.join(' L')}`;
}
