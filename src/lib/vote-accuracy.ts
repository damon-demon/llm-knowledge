/**
 * self-consistency「图示」：每次采样独立地以概率 p 得到正确答案、以概率 q 得到同一个错误答案，
 * 其余 1 − p − q 的概率各给一个互不相同的答案（只出现一次，永远凑不成票）。
 * 对 N 次采样的答案做多数投票，平票时随机挑一个（和「先出现的赢」在这里等价）。下面的函数精确计算准确率，不做蒙特卡洛。
 * 示意：真实模型的错误答案不止一个，p、q 也随题目变化。和 solutions/reasoning/self_consistency.py 一一对应。
 */

/** 组合数 C(n, k) */
export function choose(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return r;
}

/**
 * N 次采样多数投票选中正确答案的概率：对正确票数 c、错误票数 w 求和，其余 s = N − c − w 票各是一个只出现一次的答案。
 * 正确答案是最多票（并列时有 k 个答案并列，随机挑中它的概率是 1/k）才算对。
 */
export function voteAccuracy(p: number, q: number, n: number): number {
  const r = 1 - p - q;
  let acc = 0;
  for (let c = 1; c <= n; c++) {
    for (let w = 0; w <= n - c; w++) {
      const s = n - c - w;
      const top = Math.max(c, w, s > 0 ? 1 : 0);
      if (c < top) continue;
      const k = 1 + (w === top ? 1 : 0) + (top === 1 ? s : 0);
      acc += (choose(n, c) * choose(n - c, w) * p ** c * q ** w * r ** s) / k;
    }
  }
  return acc;
}

/** N 条里至少有一条对的概率（有一个完美验证器时能拿到的上限） */
export const passAtN = (p: number, n: number): number => 1 - (1 - p) ** n;

/** N → ∞ 时投票的准确率：正确答案是众数时趋于 1，错误答案是众数时趋于 0，一样多时趋于 1/2 */
export function voteLimit(p: number, q: number): number {
  if (Math.abs(p - q) < 1e-12) return 0.5;
  return p > q ? 1 : 0;
}

/** 横轴 N 的范围 */
export const VT_N = 40;
export const VT_INIT = { p: 0.3, q: 0.2, n: 10 } as const;

/** 几何：横轴 N ∈ [1, 40]，纵轴准确率 ∈ [0, 1]，最下面一行是图例 */
export const VT = { W: 340, H: 232, X0: 34, X1: 326, Y0: 176, Y1: 12, LEGEND_Y: 222 } as const;
const r2 = (v: number) => Math.round(v * 100) / 100;
export const vtX = (n: number): number => r2(VT.X0 + ((n - 1) / (VT_N - 1)) * (VT.X1 - VT.X0));
export const vtY = (acc: number): number => r2(VT.Y0 - acc * (VT.Y0 - VT.Y1));

/** 一条随 N 变化的曲线（N = 1 到 40 各一个点） */
export function nPath(f: (n: number) => number): string {
  const pts = Array.from({ length: VT_N }, (_, i) => `${vtX(i + 1)},${vtY(f(i + 1))}`);
  return `M${pts.join(' L')}`;
}

/** 准确率的读数：三位小数 */
export const vtFmt = (v: number): string => v.toFixed(3);
