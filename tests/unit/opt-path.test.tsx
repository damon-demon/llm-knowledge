import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import OptPathExplorer, { OP_PARAMS, PathPlot } from '../../src/components/viz/OptPathExplorer';
import {
  OP_BC_NAMES,
  OP_BETA,
  OP_BETA1,
  OP_BETA2,
  OP_EPS,
  OP_ETAS,
  OP_H,
  OP_INIT,
  OP_KAPPAS,
  OP_KEYS,
  OP_METHODS,
  OP_STEPS,
  OP_X0,
  OP_Y0,
  OPX,
  opAdamStep,
  opGrad,
  opLoss,
  opLossRatios,
  opMomentumStep,
  opPath,
  opReadouts,
  opSci,
  opxLoss,
  opxStep,
  opxX,
  opxY,
} from '../../src/lib/opt-path';

const render = (method: number, ki: number, ei: number, bc: number) => renderToStaticMarkup(<PathPlot method={method} ki={ki} ei={ei} bc={bc} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, k) => a + k);
const pathPoints = (p: number[][]) => p.map((q) => `${opxX(q[0])},${opxY(q[1])}`).join(' ');
const lossPoints = (r: number[]) => r.map((x, t) => `${opxStep(t)},${opxLoss(x)}`).join(' ');
const short = (s: string) => s.replace('\u00a0×\u00a010', 'e');
const NB = '\u00a0';
const SETTINGS = OP_KAPPAS.flatMap((k) => OP_ETAS.map((e) => [k, e] as const));
const VARIANTS: readonly (readonly [number, number])[] = [[0, 0], [1, 0], [2, 0], [2, 1]];
// 四种（SGD、动量、Adam 修正、Adam 不修正）在 7 个 κ × 6 个 η 上的读数：50 步后的 loss 比（「e」代替「 × 10」）和第一次低于 1% 的步数，按 κ 再按 η 排
const SGD_R = '2.7e⁻⁵,2.0e⁻¹⁰,7.9e⁻³¹,0,7.9e⁻³¹,2.7e⁻⁵,4.0e⁻³,1.8e⁻⁵,2.1e⁻¹³,5.3e⁻³¹,2.6e⁻³¹,8.9e⁻⁶,5.9e⁻²,7.5e⁻³,1.2e⁻⁵,9.1e⁻¹¹,1.4e⁻¹⁶,1.5e⁻⁵,1.0e⁻¹,3.8e⁻²,1.7e⁻³,7.6e⁻⁶,2.5e⁻⁸,1.9e⁻⁵,1.0e⁻¹,6.1e⁻²,1.3e⁻²,9.9e⁻⁴,6.9e⁻⁵,3.0e⁻⁵,6.1e⁻²,5.0e⁻²,2.7e⁻²,9.8e⁻³,3.5e⁻³,1.6e⁻³,3.5e⁻²,3.1e⁻²,2.3e⁻²,1.4e⁻²,8.5e⁻³,5.7e⁻³'.split(',');
const SGD_F = [22,11,4,1,4,22,41,20,8,4,3,17,null,47,19,9,6,20,null,null,33,16,11,21,null,null,null,28,19,23,null,null,null,50,33,29,null,null,null,null,45,37];
const MOM_R = '4.4e⁻³,9.3e⁻⁴,5.0e⁻³,2.5e⁻³,5.9e⁻³,5.2e⁻³,1.5e⁻³,3.3e⁻³,3.2e⁻³,4.1e⁻³,4.2e⁻³,4.6e⁻³,4.9e⁻³,2.6e⁻³,4.7e⁻³,1.8e⁻³,5.5e⁻³,3.8e⁻³,4.2e⁻³,2.2e⁻³,3.6e⁻³,3.0e⁻³,4.6e⁻³,4.8e⁻³,3.7e⁻³,1.3e⁻³,4.3e⁻³,2.1e⁻³,5.0e⁻³,5.2e⁻³,1.5e⁻²,1.2e⁻³,4.9e⁻³,2.7e⁻³,5.5e⁻³,5.2e⁻³,2.0e⁻²,6.5e⁻³,4.8e⁻³,2.5e⁻³,5.7e⁻³,5.2e⁻³'.split(',');
const MOM_F = [5,3,6,1,3,43,33,24,27,27,35,34,14,23,23,24,19,41,24,17,23,33,26,43,33,23,27,30,17,43,null,31,19,27,10,43,null,44,23,27,17,43];
const ADAM_R = '2.4e⁻¹,2.7e⁻²,1.2e⁻³,6.2e⁻⁴,6.5e⁻⁴,3.2e⁻³,2.0e⁻¹,2.4e⁻²,9.6e⁻⁴,1.0e⁻³,8.4e⁻⁴,3.2e⁻³,1.5e⁻¹,1.8e⁻²,6.5e⁻⁴,1.7e⁻³,1.2e⁻³,3.2e⁻³,1.1e⁻¹,1.3e⁻²,4.3e⁻⁴,2.1e⁻³,1.4e⁻³,3.2e⁻³,7.5e⁻²,1.0e⁻²,2.6e⁻⁴,2.5e⁻³,1.5e⁻³,3.2e⁻³,5.1e⁻²,7.9e⁻³,1.3e⁻⁴,2.8e⁻³,1.7e⁻³,3.2e⁻³,4.2e⁻²,6.9e⁻³,7.8e⁻⁵,2.9e⁻³,1.7e⁻³,3.2e⁻³'.split(',');
const ADAM_F = [null,null,24,28,22,19,null,null,26,29,22,19,null,null,28,29,22,19,null,null,28,29,22,19,null,null,28,29,23,20,null,48,28,18,23,20,null,29,11,17,13,11];
const ADAM_NOBC_R = '1.4e⁻⁴,1.1e⁻³,8.2e⁻⁴,1.5e⁻³,1.4e⁻³,1.5e⁻³,1.8e⁻⁴,1.6e⁻³,1.0e⁻³,1.3e⁻³,1.2e⁻³,1.4e⁻³,2.5e⁻⁴,2.4e⁻³,1.3e⁻³,8.7e⁻⁴,9.0e⁻⁴,1.3e⁻³,2.9e⁻⁴,2.9e⁻³,1.5e⁻³,5.7e⁻⁴,6.6e⁻⁴,1.2e⁻³,3.3e⁻⁴,3.3e⁻³,1.7e⁻³,3.4e⁻⁴,4.8e⁻⁴,1.1e⁻³,3.6e⁻⁴,3.7e⁻³,1.8e⁻³,1.7e⁻⁴,3.4e⁻⁴,1.1e⁻³,3.7e⁻⁴,3.8e⁻³,1.9e⁻³,9.8e⁻⁵,2.8e⁻⁴,1.0e⁻³'.split(',');
const ADAM_NOBC_F = [41,27,25,17,13,28,41,28,25,17,13,28,41,28,24,16,13,28,28,28,24,16,13,28,27,28,17,16,13,24,27,28,17,11,13,24,10,17,17,11,13,24];

describe('the quadratic and the two update rules', () => {
  it('the setting: h_y = 10, start (−1, 0.5), 50 steps, β = 0.9, Adam’s torch defaults, the slider values and the switches', () => {
    expect([OP_H, OP_X0, OP_Y0, OP_STEPS, OP_BETA, OP_BETA1, OP_BETA2, OP_EPS]).toEqual([10, -1, 0.5, 50, 0.9, 0.9, 0.999, 1e-8]);
    expect(OP_KAPPAS).toEqual([1, 2, 5, 10, 20, 50, 100]);
    expect(OP_ETAS).toEqual([0.01, 0.02, 0.05, 0.1, 0.15, 0.19]);
    expect(OP_METHODS).toEqual(['SGD', '动量', 'Adam']);
    expect(OP_KEYS).toEqual(['momentum', 'momentum', 'adam']);
    expect(OP_BC_NAMES).toEqual(['开', '关']);
    expect(OP_INIT).toEqual({ method: 0, kappa: 6, eta: 5, bc: 0 });
  });

  it('f = ½(h_x x² + h_y y²) with h_x = 10/κ, h_y = 10, and its gradient; κ is guarded', () => {
    expect(opLoss([-1, 0.5], 1)).toBe(6.25);
    expect(opLoss([-1, 0.5], 10)).toBe(1.75);
    expect(opLoss([2, 0], 4)).toBe(5);
    expect(opGrad([-1, 0.5], 10)).toEqual([-1, 5]);
    expect(opGrad([3, -2], 2)).toEqual([15, -20]);
    // 守卫的两侧：κ = 1 能过，比 1 小、无穷、NaN 报错
    expect(opLoss([0, 0], 1)).toBe(0);
    for (const bad of [0.5, 0, Infinity, NaN]) {
      expect(() => opLoss([0, 0], bad)).toThrow(`kappa must be a finite number of at least 1, got ${bad}`);
      expect(() => opGrad([0, 0], bad)).toThrow(`kappa must be a finite number of at least 1, got ${bad}`);
    }
  });

  it('momentum the torch way: the first buffer is g itself, then b = βb + g, and θ moves by η b (η outside the buffer); β = 0 is SGD', () => {
    const s1 = opMomentumStep([1, 2], [0.5, -1], null, 0.1, 0.9);
    expect(s1.buf).toEqual([0.5, -1]);
    expect(s1.theta).toEqual([1 - 0.1 * 0.5, 2 + 0.1]);
    const g = [0.5, -1];
    const first = opMomentumStep([0, 0], g, null, 1, 0.9);
    first.buf[0] = 99;
    expect(g).toEqual([0.5, -1]); // 缓冲是梯度的拷贝，不是同一个数组
    const s2 = opMomentumStep(s1.theta, [1, 1], s1.buf, 0.1, 0.9);
    expect(s2.buf).toEqual([0.9 * 0.5 + 1, 0.9 * -1 + 1]);
    expect(s2.theta).toEqual([s1.theta[0] - 0.1 * (0.9 * 0.5 + 1), s1.theta[1] - 0.1 * (0.9 * -1 + 1)]);
    // (1 − β) 加权的写法给的是 0.9·0.5 + 0.1·1 = 0.55，不是 1.45
    expect(s2.buf[0]).not.toBeCloseTo(0.55, 5);
    // β 换一个值；β = 0 时缓冲就是这一步的梯度
    expect(opMomentumStep([0, 0], [2, 4], [1, 1], 0.5, 0.5).buf).toEqual([2.5, 4.5]);
    expect(opMomentumStep([0, 0], [2, 4], [1, 1], 0.5, 0.5).theta).toEqual([-1.25, -2.25]);
    expect(opMomentumStep([1, 1], [2, 4], [7, 7], 0.25, 0).theta).toEqual([0.5, 0]);
    // 守卫的两侧：β = 0 和 0.999 能过，1 和 −0.1 报错；学习率要是正的有限数
    expect(opMomentumStep([0], [1], [1], 1, 0.999).buf).toEqual([1.999]);
    for (const bad of [1, -0.1, NaN]) expect(() => opMomentumStep([0], [1], null, 1, bad)).toThrow(`beta must be in [0, 1), got ${bad}`);
    for (const bad of [0, -0.1, Infinity, NaN]) expect(() => opMomentumStep([0], [1], null, bad, 0.9)).toThrow(`the learning rate must be a positive finite number, got ${bad}`);
    expect(opMomentumStep([], [], null, 0.1, 0.9)).toEqual({ theta: [], buf: [] });
  });

  it('Adam: m and v are moving averages of g and g², bias-corrected by 1 − β^t, and ε is added after the square root', () => {
    // 第 1 步、修正：更新是 η g/(|g| + ε)；ε = 0.1 时和「ε 在开方里面」（2/√4.1）、「ε 加在修正以前」分得开
    const a = opAdamStep([0, 0], [2, -0.5], [0, 0], [0, 0], 1, 0.1, 0.9, 0.999, 0.1, 0);
    // toBeCloseTo(…, 14)：|差| < 5 × 10⁻¹⁵；(1 − β₁)g 再除以 1 − β₁ 和 g 可能差在末位
    expect(a.theta[0]).toBeCloseTo(-0.1 * (2 / 2.1), 14);
    expect(a.theta[1]).toBeCloseTo(0.1 * (0.5 / 0.6), 14);
    expect(Math.abs(a.theta[0] + 0.1 * (2 / Math.sqrt(4.1)))).toBeGreaterThan(1e-3);
    expect(Math.abs(a.theta[0] + 0.1 * (Math.sqrt(0.001) / 0.1) * (0.2 / (Math.sqrt(0.004) + 0.1)))).toBeGreaterThan(1e-3);
    expect(a.m).toEqual([0.1 * 2, 0.1 * -0.5].map((x) => x * ((1 - 0.9) / 0.1)));
    expect(a.v[0]).toBeCloseTo(0.004, 15);
    // 不修正（bc = 1）、ε = 0：第 1 步是 η(1 − β₁)/√(1 − β₂) = 3.16η 乘上 sign(g)
    const b = opAdamStep([0, 0], [2, -0.5], [0, 0], [0, 0], 1, 0.1, 0.9, 0.999, 0, 1);
    // toBeCloseTo(…, 12)：|差| < 5 × 10⁻¹³；实测差 1.8 × 10⁻¹⁵（约 4 个末位）：1 − 0.999 在双精度里不正好是 0.001，开方、乘 η 再除以 η 又各进一次位
    expect(b.theta[0] / -0.1).toBeCloseTo(0.1 / Math.sqrt(0.001), 12);
    expect(b.theta[1] / 0.1).toBeCloseTo(0.1 / Math.sqrt(0.001), 12);
    // 第 2 步：v 来自 g²（用 |g| 的话第二维不一样），β₁、β₂ 对调的话也不一样
    const c = opAdamStep(a.theta, [-1, 3], a.m, a.v, 2, 0.1, 0.9, 0.999, 0, 0);
    const m2 = [0.9 * a.m[0] + 0.1 * -1, 0.9 * a.m[1] + 0.1 * 3];
    const v2 = [0.999 * a.v[0] + 0.001 * 1, 0.999 * a.v[1] + 0.001 * 9];
    const want = [0, 1].map((i) => a.theta[i] - (0.1 * (m2[i] / (1 - 0.81))) / Math.sqrt(v2[i] / (1 - 0.998001)));
    // 1 − 0.9² 和 1 − 0.999² 在这里按常数写，和 Math.pow 差在末几位：toBeCloseTo(…, 12) 即 |差| < 5 × 10⁻¹³
    want.forEach((x, i) => expect(c.theta[i]).toBeCloseTo(x, 12));
    const swapped = opAdamStep(a.theta, [-1, 3], a.m, a.v, 2, 0.1, 0.999, 0.9, 0, 0);
    expect(Math.abs(swapped.theta[1] - c.theta[1])).toBeGreaterThan(1e-3);
    // t 从 1 数：t = 2 当成第 1 步（少修正一次）会给出不同的数
    expect(Math.abs(opAdamStep(a.theta, [-1, 3], a.m, a.v, 1, 0.1, 0.9, 0.999, 0, 0).theta[1] - c.theta[1])).toBeGreaterThan(1e-3);
    // β₁、β₂、ε 和学习率各换一个值
    const d = opAdamStep([1], [4], [0], [0], 1, 0.5, 0.5, 0.75, 1, 0);
    // toBeCloseTo(…, 14)：|差| < 5 × 10⁻¹⁵；这组数（0.5、0.75、4）在双精度里都是精确的，实测差是 0，14 位是给 (1 − β)g 再除以 1 − β 留的末位余量
    expect(d.theta[0]).toBeCloseTo(1 - 0.5 * (4 / 5), 14);
    expect(d.m).toEqual([2]);
    expect(d.v).toEqual([4]);
    const e = opAdamStep([1], [4], [0], [0], 1, 0.5, 0.5, 0.75, 1, 1);
    // toBeCloseTo(…, 14)：|差| < 5 × 10⁻¹⁵；不修正时 m = 2、√v = 2 都是精确的，唯一的舍入是 2/3 的一次除法，实测差是 0
    expect(e.theta[0]).toBeCloseTo(1 - 0.5 * (2 / (2 + 1)), 14);
  });

  it('Adam’s guards on both sides', () => {
    const ok = (t: number, b1: number, b2: number, eps: number, bc: number, lr = 0.1) => opAdamStep([0], [1], [0], [0], t, lr, b1, b2, eps, bc);
    expect(ok(1, 0, 0, 0, 0).theta[0]).toBe(-0.1);
    expect(ok(3, 0.999, 0.999, 0, 1).theta.length).toBe(1);
    for (const bad of [0, 1.5, -1, NaN, Infinity]) expect(() => ok(bad, 0.9, 0.999, 1e-8, 0)).toThrow(`the step t must be a positive integer, got ${bad}`);
    // 空的参数也能走一步（和 adam.py 一样）
    expect(opAdamStep([], [], [], [], 1, 0.1, 0.9, 0.999, 1e-8, 0)).toEqual({ theta: [], m: [], v: [] });
    expect(() => ok(1, 1, 0.999, 1e-8, 0)).toThrow('beta1 and beta2 must be in [0, 1), got 1 and 0.999');
    expect(() => ok(1, -0.1, 0.999, 1e-8, 0)).toThrow('beta1 and beta2 must be in [0, 1), got -0.1 and 0.999');
    expect(() => ok(1, 0.9, 1, 1e-8, 0)).toThrow('beta1 and beta2 must be in [0, 1), got 0.9 and 1');
    expect(() => ok(1, 0.9, -0.5, 1e-8, 0)).toThrow('beta1 and beta2 must be in [0, 1), got 0.9 and -0.5');
    for (const bad of [-1e-8, Infinity, NaN]) expect(() => ok(1, 0.9, 0.999, bad, 0)).toThrow(`eps must be a non-negative finite number, got ${bad}`);
    for (const bad of [2, -1, 0.5]) expect(() => ok(1, 0.9, 0.999, 1e-8, bad)).toThrow(`the bias-correction switch is 0 or 1, got ${bad}`);
    for (const bad of [0, Infinity]) expect(() => ok(1, 0.9, 0.999, 1e-8, 0, bad)).toThrow(`the learning rate must be a positive finite number, got ${bad}`);
  });
});

describe('the paths', () => {
  it('51 points from (−1, 0.5); SGD is x_t = (1 − η h_x)^t x₀, y_t = (1 − η h_y)^t y₀', () => {
    for (const [k, e] of [[50, 0.19], [10, 0.05], [1, 0.15]]) {
      const p = opPath(0, k, e, 0);
      expect(p.length).toBe(51);
      expect(p[0]).toEqual([-1, 0.5]);
      // toBeCloseTo(…, 12)：连乘 50 次和一次乘方差在末几位
      for (const t of [1, 7, 50]) {
        expect(p[t][0]).toBeCloseTo((1 - (e * 10) / k) ** t * -1, 12);
        expect(p[t][1]).toBeCloseTo((1 - e * 10) ** t * 0.5, 12);
      }
    }
    // κ = 1、η = 0.1 = 1/h：一步到最低点，正好是 0（图注的「包括正好是 0」）
    expect(opPath(0, 1, 0.1, 0)[1]).toEqual([0, 0]);
    expect(opLossRatios(0, 1, 0.1, 0)[50]).toBe(0);
  });

  it('momentum runs the torch rule with β = 0.9; the bias-correction switch only changes Adam', () => {
    let th = [-1, 0.5];
    let buf: number[] | null = null;
    const want = [th];
    for (let t = 1; t <= 50; t++) {
      const g = [(10 / 50) * th[0], 10 * th[1]];
      buf = buf === null ? g : buf.map((b, i) => 0.9 * b + g[i]);
      th = th.map((x, i) => x - 0.1 * buf![i]);
      want.push(th);
    }
    expect(opPath(1, 50, 0.1, 0)).toEqual(want);
    for (const m of [0, 1]) expect(opPath(m, 20, 0.15, 1)).toEqual(opPath(m, 20, 0.15, 0));
    expect(opPath(2, 20, 0.15, 1)).not.toEqual(opPath(2, 20, 0.15, 0));
    // SGD 和动量在这里分得开（换掉 method 的映射会被抓到）
    expect(opPath(1, 50, 0.1, 0)[5]).not.toEqual(opPath(0, 50, 0.1, 0)[5]);
  });

  it('Adam’s path hardly depends on κ (each coordinate’s scale cancels in m/√v); SGD’s does', () => {
    for (const bc of [0, 1])
      for (const e of OP_ETAS) {
        const a = opPath(2, 1, e, bc);
        const b = opPath(2, 100, e, bc);
        const gap = Math.max(...a.map((p, t) => Math.max(Math.abs(p[0] - b[t][0]), Math.abs(p[1] - b[t][1]))));
        // 差来自 ε = 10⁻⁸：修正时最大 1.5 × 10⁻⁷，不修正时 √v 小 √(1 − β₂ᵗ) 倍、ε 显得大，最大 4.7 × 10⁻⁶，画出来不到 0.001 像素
        expect(gap).toBeLessThan(bc === 0 ? 5e-7 : 1e-5);
      }
    expect(Math.abs(opPath(0, 1, 0.05, 0)[10][0] - opPath(0, 100, 0.05, 0)[10][0])).toBeGreaterThan(0.3);
  });

  it('the guards of opPath on both sides', () => {
    expect(opPath(2, 1, 0.01, 1).length).toBe(51);
    for (const bad of [3, -1, 0.5]) expect(() => opPath(bad, 10, 0.1, 0)).toThrow(`the method is 0, 1 or 2, got ${bad}`);
    for (const bad of [0.9, Infinity]) expect(() => opPath(0, bad, 0.1, 0)).toThrow(`kappa must be a finite number of at least 1, got ${bad}`);
    for (const bad of [0, -0.1, Infinity]) expect(() => opPath(0, 10, bad, 0)).toThrow(`the learning rate must be a positive finite number, got ${bad}`);
    for (const bad of [2, 0.5]) expect(() => opPath(0, 10, 0.1, bad)).toThrow(`the bias-correction switch is 0 or 1, got ${bad}`);
  });

  it('every path at every setting stays inside x ∈ [−1.2, 1.2], y ∈ [−0.6, 0.6], and no loss ratio passes 10 (the note)', () => {
    let maxRatio = 0;
    for (const [m, bc] of VARIANTS)
      for (const [k, e] of SETTINGS) {
        for (const p of opPath(m, k, e, bc)) {
          expect(Math.abs(p[0])).toBeLessThanOrEqual(1.2);
          expect(Math.abs(p[1])).toBeLessThanOrEqual(0.6);
        }
        maxRatio = Math.max(maxRatio, ...opLossRatios(m, k, e, bc));
      }
    // 最大的是动量在 κ = 1、η = 0.15 时冲过头的 1.21：第 2 步两个坐标都是起点的 −1.1 倍（ηh = 1.5：θ₁ = −0.5 θ₀，b₂ = 0.9·10θ₀ + 10θ₁ = 4θ₀，θ₂ = θ₁ − 0.15 b₂ = −1.1 θ₀），loss 就是 1.1² = 1.21
    // toBeCloseTo(…, 12)：|差| < 5 × 10⁻¹³；实际是 1.2100000000000002，差 2.2 × 10⁻¹⁶（一个末位），因为 0.15 和 0.9 在双精度里都不精确
    expect(maxRatio).toBeCloseTo(1.21, 12);
  });
});

describe('the readouts', () => {
  it('the loss ratio after 50 steps and the first step below 1%, at every setting of all four', () => {
    const tables = [
      [SGD_R, SGD_F],
      [MOM_R, MOM_F],
      [ADAM_R, ADAM_F],
      [ADAM_NOBC_R, ADAM_NOBC_F],
    ] as const;
    VARIANTS.forEach(([m, bc], i) => {
      const rd = SETTINGS.map(([k, e]) => opReadouts(m, k, e, bc));
      expect(rd.map((r) => short(r.ratio))).toEqual(tables[i][0]);
      expect(rd.map((r) => r.first)).toEqual(tables[i][1]);
      expect(rd.map((r) => short(r.sgd))).toEqual(SGD_R);
      expect(new Set(rd.map((r) => `${r.name}/${r.key}`))).toEqual(new Set([`${OP_METHODS[m]}/${OP_KEYS[m]}`]));
    });
  });

  it('the first step: η times the starting gradient for SGD and momentum; η (corrected) or 3.16η (not) for Adam', () => {
    for (const [k, e] of SETTINGS) {
      for (const m of [0, 1]) {
        const r = opReadouts(m, k, e, 0);
        expect([r.dx, r.dy, r.times]).toEqual([((e * 10) / k).toFixed(3), (e * 5).toFixed(3), null]);
      }
      const on = opReadouts(2, k, e, 0);
      const off = opReadouts(2, k, e, 1);
      expect([on.dx, on.dy, on.times]).toEqual([e.toFixed(3), e.toFixed(3), '1.00']);
      expect([off.dx, off.dy, off.times]).toEqual([((e * 0.1) / Math.sqrt(0.001)).toFixed(3), ((e * 0.1) / Math.sqrt(0.001)).toFixed(3), '3.16']);
    }
    // 对比题说的：Adam 默认（κ = 100、η = 0.19）时每个坐标的步长从第 6 步起不到 0.8η、从第 9 步起不到 0.4η，前一步都还没到
    const p = opPath(2, 100, 0.19, 0);
    const st = p.slice(1).map((q, i) => Math.max(Math.abs(q[0] - p[i][0]), Math.abs(q[1] - p[i][1])) / 0.19);
    expect([st[4] > 0.8, Math.max(...st.slice(5)) < 0.8, st[7] > 0.4, Math.max(...st.slice(8)) < 0.4]).toEqual([true, true, true, true]);
  });

  it('no readout sits near a rounding midpoint, and no loss ratio near the 1% line', () => {
    let worst = 1;
    let near = Infinity;
    let step = 1;
    for (const [m, bc] of VARIANTS)
      for (const [k, e] of SETTINGS) {
        const r = opLossRatios(m, k, e, bc);
        const x = r[50];
        if (x > 0) worst = Math.min(worst, Math.abs((((x / 10 ** Math.floor(Math.log10(x))) * 10) % 1) - 0.5));
        for (const y of r) if (y > 0) near = Math.min(near, Math.abs(Math.log10(y / 0.01)));
        const p = opPath(m, k, e, bc);
        for (const d of [Math.abs(p[1][0] - p[0][0]), Math.abs(p[1][1] - p[0][1])]) step = Math.min(step, Math.abs(((d * 1000) % 1) - 0.5));
      }
    // 最近的一个离中点 3 × 10⁻⁴ 个末位，离 1% 那条线 log₁₀ 差 1.8 × 10⁻⁴（相对 4 × 10⁻⁴）：都比 libm 末位的差别大得多
    expect(worst).toBeGreaterThan(2e-4);
    expect(near).toBeGreaterThan(1e-4);
    expect(step).toBeGreaterThan(0.1);
  });

  it('opSci: two significant digits, superscript exponents, no power between 1 and 10, 0 as 0', () => {
    expect(opSci(0.0143)).toBe(`1.4${NB}×${NB}10⁻²`);
    expect(opSci(2.629536350736706e-31)).toBe(`2.6${NB}×${NB}10⁻³¹`);
    expect(opSci(0.1)).toBe(`1.0${NB}×${NB}10⁻¹`);
    expect(opSci(1.21)).toBe('1.2');
    expect(opSci(0)).toBe('0');
    expect(opSci(123)).toBe(`1.2${NB}×${NB}10²`);
    for (const bad of [-0.1, NaN, Infinity]) expect(() => opSci(bad)).toThrow(`a non-negative finite number, got ${bad}`);
  });
});

describe('PathPlot', () => {
  it('three contour ellipses round the minimum, x half-axes 0.2, 0.4, 0.6 and y half-axes those over √κ', () => {
    for (const [ki, k] of [[0, 1], [5, 50], [6, 100]]) {
      const html = render(0, ki, 5, 0);
      const es = [...html.matchAll(/<ellipse class="opx__contour" cx="([\d.]+)" cy="([\d.]+)" rx="([\d.]+)" ry="([\d.]+)"/g)].map((m) => m.slice(1).map(Number));
      expect(es).toEqual([0.2, 0.4, 0.6].map((a) => [138, 76, Number((a * 90).toFixed(2)), Number(((a / Math.sqrt(k)) * 90).toFixed(2))]));
    }
    const html = render(0, 5, 5, 0);
    expect(html).toContain('<line class="opx__min" x1="134" y1="76" x2="142" y2="76"></line><line class="opx__min" x1="138" y1="72" x2="138" y2="80"></line>');
    expect(html).toContain('<circle class="opx__start" cx="48" cy="31" r="2.5"></circle>');
    expect(html).toContain('<rect class="opx__frame" x="30" y="22" width="216" height="108"></rect>');
    expect(html).toContain('<rect class="opx__frame" x="278" y="22" width="108" height="108"></rect>');
  });

  it('the titles, ticks and grid lines', () => {
    const html = render(0, 5, 5, 0);
    expect([...html.matchAll(/class="opx__title" x="(\d+)" y="(\d+)">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['轨迹（x 平、y 陡）', 30, 16],
      ['loss ÷ 起点的 loss', 278, 16],
    ]);
    expect([...html.matchAll(/class="opx__tick" x="([\d.]+)" y="(\d+)" text-anchor="middle">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['−1', opxX(-1), 145],
      ['0', opxX(0), 145],
      ['1', opxX(1), 145],
      ['0', opxStep(0), 145],
      ['25', opxStep(25), 145],
      ['50', opxStep(50), 145],
      ['步数', 332, 156],
    ]);
    expect([...html.matchAll(/class="opx__ytick" x="(\d+)" y="([\d.]+)" text-anchor="end">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['0.5', 27, opxY(0.5) + 3],
      ['0', 27, opxY(0) + 3],
      ['−0.5', 27, opxY(-0.5) + 3],
      ['1', 275, opxLoss(1) + 3],
      ['1%', 275, opxLoss(0.01) + 3],
      ['10⁻⁴', 275, opxLoss(1e-4) + 3],
      ['10⁻⁸', 275, opxLoss(1e-8) + 3],
    ]);
    expect([...html.matchAll(/<line class="(opx__grid[^"]*)" x1="278" y1="([\d.]+)" x2="386" y2="([\d.]+)"/g)].map((m) => [m[1], Number(m[2]), Number(m[3])])).toEqual([
      ['opx__grid', 34, 34],
      ['opx__grid opx__grid--1pc', 58, 58],
      ['opx__grid', 82, 82],
      ['opx__grid', 130, 130],
    ]);
  });

  it('the path: a hit line, the visible line and the end dot, keyed by the method; Adam alone has the first-step segment keyed bias', () => {
    for (const [m, ki, ei, bc] of [[0, 5, 5, 0], [1, 6, 2, 0], [2, 6, 2, 0], [2, 0, 5, 1], [1, 0, 4, 1]]) {
      const html = render(m, ki, ei, bc);
      const p = opPath(m, OP_KAPPAS[ki], OP_ETAS[ei], bc);
      expect(html).toContain(
        `<g class="opx__walk" data-hl="${OP_KEYS[m]}"><polyline class="opx__hitline" points="${pathPoints(p)}"></polyline><polyline class="opx__path" points="${pathPoints(p)}"></polyline><circle class="opx__end" cx="${opxX(p[50][0])}" cy="${opxY(p[50][1])}" r="2.5"></circle></g>`,
      );
      const seg = `x1="${opxX(p[0][0])}" y1="${opxY(p[0][1])}" x2="${opxX(p[1][0])}" y2="${opxY(p[1][1])}"`;
      if (m === 2) expect(html).toContain(`<g class="opx__first" data-hl="bias"><line class="opx__hitline" ${seg}></line><line class="opx__step1" ${seg}></line></g>`);
      else expect(count(html, /opx__first|data-hl="bias"/g)).toBe(0);
      expect(html).toContain(`data-method="${m}" data-kappa="${OP_KAPPAS[ki]}" data-eta="${OP_ETAS[ei]}" data-bc="${bc}"`);
    }
    // 不修正时第 1 步落在 (−1 + 3.16 × 0.19, 0.5 − 3.16 × 0.19)
    expect(render(2, 5, 5, 1)).toContain('<line class="opx__step1" x1="48" y1="31" x2="102.07" y2="85.07"></line>');
    expect(render(2, 5, 5, 0)).toContain('<line class="opx__step1" x1="48" y1="31" x2="65.1" y2="48.1"></line>');
  });

  it('the loss panel: the dashed SGD reference without a key, then the current method’s curve with its hit line and key', () => {
    for (const [m, ki, ei, bc] of [[0, 5, 5, 0], [1, 6, 5, 0], [2, 6, 2, 0], [2, 3, 1, 1]]) {
      const html = render(m, ki, ei, bc);
      const ref = opLossRatios(0, OP_KAPPAS[ki], OP_ETAS[ei], bc);
      const cur = opLossRatios(m, OP_KAPPAS[ki], OP_ETAS[ei], bc);
      expect(html).toContain(
        `<polyline class="opx__loss opx__loss--ref" points="${lossPoints(ref)}"></polyline><g class="opx__curve" data-hl="${OP_KEYS[m]}"><polyline class="opx__hitline" points="${lossPoints(cur)}"></polyline><polyline class="opx__loss" points="${lossPoints(cur)}"></polyline></g>`,
      );
    }
    // 动量和 SGD 的两条在 κ = 100、η = 0.19 时分得开；SGD 时两条重合
    expect(lossPoints(opLossRatios(1, 100, 0.19, 0))).not.toBe(lossPoints(opLossRatios(0, 100, 0.19, 0)));
    expect(render(0, 5, 5, 0)).toContain(`<polyline class="opx__loss opx__loss--ref" points="${lossPoints(opLossRatios(0, 50, 0.19, 0))}"`);
  });

  it('the legend pairs, and the keys: one method key on the path, the curve and the first readout; bias only for Adam', () => {
    const html = render(1, 5, 5, 0);
    expect(html).toContain('<line class="opx__swatch opx__path" x1="4" y1="165" x2="16" y2="165"></line><text class="opx__name" x="20" y="168">当前方法</text>');
    expect(html).toContain('<line class="opx__swatch opx__loss opx__loss--ref" x1="74" y1="165" x2="86" y2="165"></line><text class="opx__name" x="90" y="168">SGD（同样的 κ、η）</text>');
    expect(html).toContain('<circle class="opx__swatch opx__start" cx="198" cy="165" r="2.5"></circle><text class="opx__name" x="204" y="168">起点</text>');
    expect(html).toContain('<line class="opx__swatch opx__min" x1="236" y1="165" x2="244" y2="165"></line><line class="opx__swatch opx__min" x1="240" y1="161" x2="240" y2="169"></line><text class="opx__name" x="248" y="168">最低点</text>');
    for (const [m, n, b] of [[0, 3, 0], [1, 3, 0], [2, 3, 2]]) {
      const h = render(m, 5, 5, 0);
      expect(count(h, new RegExp(`data-hl="${OP_KEYS[m]}"`, 'g'))).toBe(n);
      expect(count(h, /data-hl="bias"/g)).toBe(b);
      expect(count(h, /data-hl=/g)).toBe(n + b);
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const sgd = render(0, 5, 5, 0);
    expect(['ratio', 'first', 'sgd', 'dx', 'dy'].map((k) => v(sgd, k))).toEqual([`1.6${NB}×${NB}10⁻³`, `第${NB}29${NB}步`, `1.6${NB}×${NB}10⁻³`, '0.038', '0.950']);
    expect(sgd).toContain(`<p class="opx__row-read" data-hl="momentum">SGD：50 步后 loss 是起点的 <b data-v="ratio">1.6${NB}×${NB}10⁻³</b>，第一次低于 1% 在 <b data-v="first">第${NB}29${NB}步</b></p>`);
    expect(sgd).toContain(`<p class="opx__row-read">SGD（同样的 κ、η，虚线）：50 步后是起点的 <b data-v="sgd">1.6${NB}×${NB}10⁻³</b></p>`);
    expect(sgd).toContain('<p class="opx__row-read">第 1 步：x 走了 <b data-v="dx">0.038</b>，y 走了 <b data-v="dy">0.950</b>（η 乘上起点的梯度）</p>');
    expect(sgd).toContain(`aria-label="SGD、κ = 50、η = 0.19：50 步后 loss 是起点的 1.6${NB}×${NB}10⁻³，第一次低于 1% 在第 29 步"`);
    // 三行的次序：第一行带方法的 key，第二行没有 key，第三行只在 Adam 时带 bias
    const rows = (html: string) => [...html.matchAll(/<p class="opx__row-read"(?: data-hl="(\w+)")?>([^<]*)</g)].map((m) => [m[1] ?? null, m[2]]);
    expect(rows(sgd)).toEqual([['momentum', 'SGD：50 步后 loss 是起点的 '], [null, 'SGD（同样的 κ、η，虚线）：50 步后是起点的 '], [null, '第 1 步：x 走了 ']]);
    expect(rows(render(2, 6, 2, 1))).toEqual([['adam', 'Adam：50 步后 loss 是起点的 '], [null, 'SGD（同样的 κ、η，虚线）：50 步后是起点的 '], ['bias', '第 1 步：x 走了 ']]);
    const none = render(0, 6, 0, 0);
    expect(none).toContain(`<p class="opx__row-read" data-hl="momentum">SGD：50 步后 loss 是起点的 <b data-v="ratio">3.5${NB}×${NB}10⁻²</b>，<b data-v="first">50${NB}步内都没有</b>低于 1%</p>`);
    expect(none).toContain('aria-label="SGD、κ = 100、η = 0.01：50 步后 loss 是起点的 3.5\u00a0×\u00a010⁻²，50 步内都没有低于 1%"');
    const adam = render(2, 6, 2, 1);
    expect(adam).toContain(`<p class="opx__row-read" data-hl="adam">Adam：50 步后 loss 是起点的 <b data-v="ratio">1.9${NB}×${NB}10⁻³</b>，第一次低于 1% 在 <b data-v="first">第${NB}17${NB}步</b></p>`);
    expect(adam).toContain('<p class="opx__row-read" data-hl="bias">第 1 步：x 走了 <b data-v="dx">0.158</b>，y 走了 <b data-v="dy">0.158</b>（都是 η 的 3.16\u00a0倍）</p>');
    expect(adam).toContain(`aria-label="Adam、κ = 100、η = 0.05、偏差修正关：50 步后 loss 是起点的 1.9${NB}×${NB}10⁻³，第一次低于 1% 在第 17 步"`);
    expect(render(2, 6, 2, 0)).toContain('（都是 η 的 1.00\u00a0倍）');
    expect(render(1, 0, 3, 0)).toContain(`<b data-v="ratio">2.5${NB}×${NB}10⁻³</b>`);
    expect(render(0, 0, 3, 0)).toContain('<b data-v="ratio">0</b>');
  });

  it('the geometry helpers, with their guards', () => {
    expect([opxX(-1.2), opxX(0), opxX(1.2), opxY(0.6), opxY(0), opxY(-0.6)]).toEqual([30, 138, 246, 22, 76, 130]);
    expect([opxStep(0), opxStep(25), opxStep(50)]).toEqual([278, 332, 386]);
    expect([opxLoss(10), opxLoss(1), opxLoss(0.01), opxLoss(1e-8), opxLoss(1e-12), opxLoss(0)]).toEqual([22, 34, 58, 130, 130, 130]);
    expect(opxLoss(1.21)).toBe(Number((22 + (1 - Math.log10(1.21)) * 12).toFixed(2)));
    // 两块面板之间留出刻度的位置，刻度和图例都在画板里
    expect(OPX.PX + 2 * OPX.XR * OPX.S + 30).toBeLessThanOrEqual(OPX.LX);
    expect(OPX.LX + OPX.LW).toBeLessThan(OPX.W);
    expect(OPX.TICK_Y - 9).toBeGreaterThan(OPX.PY + 2 * OPX.YR * OPX.S);
    // 9px 的字框高约 10.8：「步数」的基线比刻度低 11 才不压住「25」，图例在它下面 12（横向错开）
    expect(OPX.LEGEND_Y - (OPX.TICK_Y + 11)).toBeGreaterThanOrEqual(12);
    expect(OPX.LEGEND_Y + 3).toBeLessThan(OPX.H);
    for (const bad of [1.21, -1.3, NaN]) expect(() => opxX(bad)).toThrow(`x ${bad} outside [-1.2, 1.2]`);
    for (const bad of [0.61, -0.7]) expect(() => opxY(bad)).toThrow(`y ${bad} outside [-0.6, 0.6]`);
    for (const bad of [-1, 51, 2.5]) expect(() => opxStep(bad)).toThrow(`step ${bad} out of range`);
    for (const bad of [10.5, -1e-9, NaN]) expect(() => opxLoss(bad)).toThrow(`a loss ratio in [0, 10], got ${bad}`);
  });

  it('the explorer starts with SGD at κ = 100 and η = 0.19, bias correction on, with the four slider labels and the note', () => {
    const html = renderToStaticMarkup(<OptPathExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="病态二次上的 SGD、动量和 Adam：换方法、拖动 κ 和学习率 η、开关 Adam 的偏差修正，看轨迹、loss 曲线和读数">');
    expect(html).toContain(
      '<p class="opx__note">设定：f(x, y) = ½(h_x x² + h_y y²)，陡的 y 方向曲率 h_y = 10，平的 x 方向 h_x = 10/κ，条件数就是 κ；从 (−1, 0.5) 出发，用精确的梯度（不加噪声）走 50 步。SGD 是 θ ← θ − η g，要 η &lt; 2/h_y = 0.2 才不发散；动量照 torch 2.12.0、2.15.0 里 SGD 的写法 b ← 0.9 b + g、θ ← θ − η b，梯度不变时步长趋向 η/(1 − 0.9) = 10η；Adam 用同样两个版本的默认 β₁ = 0.9、β₂ = 0.999、ε = 10⁻⁸，「偏差修正」只对 Adam 起作用。左边的三个椭圆是等高线，x 方向的半轴是 y 方向的 √κ 倍。右边的纵轴是对数的，低于 10⁻⁸（包括正好是 0）的画在底边；这些设定下 loss 比没有超过 10 的。这是一个玩具二次，图里的数都由这个设定精确算出，不是在真实模型上测的。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['方法', 'κ', '学习率 η', '偏差修正']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['SGD', '100', '0.19', '开']);
    expect(html).toContain('data-method="0" data-kappa="100" data-eta="0.19" data-bc="0"');
    expect(v(html, 'first')).toBe(`第${NB}37${NB}步`);
    expect(v(html, 'ratio')).toBe(`5.7${NB}×${NB}10⁻³`);
    expect(html).not.toContain('<!--');
    for (const [m, ki, ei, bc] of [[2, 6, 0, 1], [0, 6, 0, 0], [1, 0, 3, 0]]) expect(render(m, ki, ei, bc)).not.toContain('<!--');
  });

  it('OP_PARAMS: the method, κ, η and bias-correction sliders, with every step’s format', () => {
    expect(OP_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(OP_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['method', '方法', 0, 2, 0],
      ['k', 'κ', 0, 6, 6],
      ['e', '学习率 η', 0, 5, 5],
      ['bc', '偏差修正', 0, 1, 0],
    ]);
    expect(range(0, 2).map((i) => OP_PARAMS[0].format(i))).toEqual(['SGD', '动量', 'Adam']);
    expect(range(0, 6).map((i) => OP_PARAMS[1].format(i))).toEqual(['1', '2', '5', '10', '20', '50', '100']);
    expect(range(0, 5).map((i) => OP_PARAMS[2].format(i))).toEqual(['0.01', '0.02', '0.05', '0.1', '0.15', '0.19']);
    expect([0, 1].map((i) => OP_PARAMS[3].format(i))).toEqual(['开', '关']);
  });
});
