import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import SteepestExplorer, { ST_PARAMS, SteepestPlot } from '../../src/components/viz/SteepestExplorer';
import { ST_ANGLES, ST_H, ST_INIT, ST_NORMS, STX, stAngle, stArgmax, stCurve, stDual, stGrad, stReadouts, stStep, stxA, stxPt, stxV } from '../../src/lib/steepest';

const render = (ai: number, norm: number) => renderToStaticMarkup(<SteepestPlot ai={ai} norm={norm} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const line = (r: ReturnType<typeof stReadouts>) => `${r.u}/${r.ulen}/${r.angle}/${r.dual}/${r.step}`;
// 每个角度的读数：方向 u / ‖u‖₂ / u 和 g 的夹角 / 对偶范数 gᵀu / h = 1 时一步的 ℓ2 长度，按 0°、15°、…、90° 排
const L2 = '(1.00, 0.00)/1.00/0°/1.00/1.00 (0.97, 0.26)/1.00/0°/1.00/1.00 (0.87, 0.50)/1.00/0°/1.00/1.00 (0.71, 0.71)/1.00/0°/1.00/1.00 (0.50, 0.87)/1.00/0°/1.00/1.00 (0.26, 0.97)/1.00/0°/1.00/1.00 (0.00, 1.00)/1.00/0°/1.00/1.00';
const LINF = '(1.00, 0.00)/1.00/0°/1.00/1.00 (1.00, 1.00)/1.41/30°/1.22/1.73 (1.00, 1.00)/1.41/15°/1.37/1.93 (1.00, 1.00)/1.41/0°/1.41/2.00 (1.00, 1.00)/1.41/15°/1.37/1.93 (1.00, 1.00)/1.41/30°/1.22/1.73 (0.00, 1.00)/1.00/0°/1.00/1.00';

describe('the gradient, the two unit balls and the steepest-descent step', () => {
  it('the slider values, the switch and the sharpness', () => {
    expect(ST_ANGLES).toEqual([0, 15, 30, 45, 60, 75, 90]);
    expect(ST_NORMS).toEqual(['ℓ2', 'ℓ∞']);
    expect(ST_INIT).toEqual({ angle: 2, norm: 0 });
    expect(ST_H).toBe(1);
  });

  it('the gradient (cos φ, sin φ) with the 6 × 10⁻¹⁷ of cos 90° set to 0, and its guard on both sides', () => {
    expect(stGrad(0)).toEqual([1, 0]);
    expect(stGrad(90)).toEqual([0, 1]);
    expect(Math.cos(Math.PI / 2)).toBeGreaterThan(0); // 不归零的话 sign 会给 1
    const g = stGrad(30);
    // cos、sin、Math.hypot 和 √3/2 末位各差不到 1 个 ulp（1 附近是 1.1 × 10⁻¹⁶），三条最坏约 2.7 × 10⁻¹⁶，15 位（5 × 10⁻¹⁶）够；实测 1.1 × 10⁻¹⁶、5.6 × 10⁻¹⁷、1.1 × 10⁻¹⁶
    expect(g[0]).toBeCloseTo(Math.sqrt(3) / 2, 15);
    expect(g[1]).toBeCloseTo(0.5, 15);
    expect(Math.hypot(...stGrad(75))).toBeCloseTo(1, 15);
    for (const bad of [-1, 91, NaN]) expect(() => stGrad(bad)).toThrow(`the angle must be in [0, 90] degrees, got ${bad}`);
  });

  it('the direction of largest inner product: g/‖g‖₂ on the ℓ2 ball, sign(g) on the ℓ∞ ball, with sign(0) = 0', () => {
    expect(stArgmax([3, 4], 0)).toEqual([0.6, 0.8]);
    expect(stArgmax([3, -4], 1)).toEqual([1, -1]);
    expect(stArgmax([-0.2, 5], 1)).toEqual([-1, 1]);
    // 一个坐标是 0：ℓ∞ 上和 g 内积最大的是一整条边，sign 取中点；−0 也写成 0
    expect(stArgmax([0, 2], 1)).toEqual([0, 1]);
    expect(Object.is(stArgmax([-0, 2], 1)[0], 0)).toBe(true);
    expect(stArgmax([0, 0], 0)).toEqual([0, 0]);
    expect(stArgmax([0, 0], 1)).toEqual([0, 0]);
    // ℓ∞ 的方向不再除以 ℓ2 范数：长度是 √2，不是 1（hypot(1, 1) 和 Math.SQRT2 都是 √2 的舍入，实测差 0）
    expect(Math.hypot(...stArgmax([1, 2], 1))).toBeCloseTo(Math.SQRT2, 15);
    for (const bad of [2, -1, 0.5, NaN]) expect(() => stArgmax([1, 1], bad)).toThrow(`the norm switch is 0 or 1, got ${bad}`);
    expect(() => stArgmax([1], 0)).toThrow('a gradient of two finite numbers, got 1 numbers');
    expect(() => stArgmax([1, 2, 3], 0)).toThrow('a gradient of two finite numbers, got 3 numbers');
    expect(() => stArgmax([], 1)).toThrow('a gradient of two finite numbers, got 0 numbers');
    expect(() => stArgmax([1, NaN], 1)).toThrow('a gradient of two finite numbers, got 1, NaN');
    expect(() => stArgmax([Infinity, 0], 0)).toThrow('a gradient of two finite numbers, got Infinity, 0');
  });

  it('the dual norm gᵀu: ‖g‖₂ for ℓ2 and ‖g‖₁ for ℓ∞, the largest inner product over each unit ball', () => {
    for (const g of [[3, 4], [-1, 2], [0.3, -0.7], [0, -5]]) {
      // 几次乘除和一次加法的舍入，|g| ≤ 5 时最坏几个 10⁻¹⁵ 以内，14 位（5 × 10⁻¹⁵）够；实测 0
      expect(stDual(g, 0)).toBeCloseTo(Math.hypot(g[0], g[1]), 14);
      expect(stDual(g, 1)).toBeCloseTo(Math.abs(g[0]) + Math.abs(g[1]), 14);
      // 球面上 720 个方向（ℓ2）和正方形边上 800 个点（ℓ∞）里，内积最大的就是它
      let b2 = -Infinity;
      let bi = -Infinity;
      for (let k = 0; k < 720; k++) b2 = Math.max(b2, g[0] * Math.cos((k * Math.PI) / 360) + g[1] * Math.sin((k * Math.PI) / 360));
      for (let k = 0; k <= 200; k++) {
        const s = -1 + k / 100;
        for (const [x, y] of [[1, s], [-1, s], [s, 1], [s, -1]]) bi = Math.max(bi, g[0] * x + g[1] * y);
      }
      expect(b2).toBeLessThanOrEqual(stDual(g, 0) + 1e-12);
      expect(stDual(g, 0) - b2).toBeLessThan(1e-4 * Math.hypot(g[0], g[1]));
      // 网格含正方形的四个角，最大值就在角上，只差一次加法的舍入（实测 0）
      expect(bi).toBeCloseTo(stDual(g, 1), 12);
    }
  });

  it('the step −(gᵀu/h) u minimises gᵀΔ + (h/2)‖Δ‖² for both norms (2409.20325 v2 propositions 1 and 2), with h varied', () => {
    const g = [0.6, -0.25];
    for (const h of [1, 2, 0.5]) {
      for (const norm of [0, 1]) {
        const s = stStep(g, norm, h);
        // 和 lib 一样的乘除，只是先后不同，差不到 1 个 ulp（实测 0）
        const want = stArgmax(g, norm).map((x) => -(stDual(g, norm) / h) * x);
        expect(s[0]).toBeCloseTo(want[0], 15);
        expect(s[1]).toBeCloseTo(want[1], 15);
        // 网格上找二次模型的最小值：网格的间距 0.005，最小点离步长的结果不到一格
        const nrm = (x: number, y: number) => (norm === 0 ? Math.hypot(x, y) : Math.max(Math.abs(x), Math.abs(y)));
        let best = Infinity;
        let at = [0, 0];
        for (let i = -400; i <= 400; i++)
          for (let j = -400; j <= 400; j++) {
            const x = i * 0.005;
            const y = j * 0.005;
            const f = g[0] * x + g[1] * y + (h / 2) * nrm(x, y) ** 2;
            if (f < best) {
              best = f;
              at = [x, y];
            }
          }
        expect(Math.abs(at[0] - s[0])).toBeLessThanOrEqual(0.005);
        expect(Math.abs(at[1] - s[1])).toBeLessThanOrEqual(0.005);
      }
    }
    // ℓ∞ 一步的大小由 ‖g‖₁ 定：只走 −u/h 的话差得很远
    expect(stStep([0.6, -0.25], 1, 1)).toEqual([-0.85, 0.85]);
    expect(stStep([3, 4], 0, 2)).toEqual([-1.5, -2]);
    expect(stStep([0, 0], 1, 1)).toEqual([0, 0]);
    for (const bad of [0, -1, Infinity, NaN]) expect(() => stStep([1, 1], 0, bad)).toThrow(`the sharpness must be a positive finite number, got ${bad}`);
    // 10⁹ 附近的 ulp 是 1.2 × 10⁻⁷，3 位（5 × 10⁻⁴）宽得多；实测 2.4 × 10⁻⁷
    expect(stStep([1, 1], 0, 1e-9)[0]).toBeCloseTo(-1e9, 3);
  });

  it('the angle between u and g: 0 on the ℓ2 ball, |45° − φ| on the ℓ∞ ball (cos clipped to 1, which it passes at 15° on the ℓ2 ball)', () => {
    for (const d of ST_ANGLES) {
      expect(stAngle(stGrad(d), 0)).toBeCloseTo(0, 5);
      expect(stAngle(stGrad(d), 1)).toBeCloseTo(d === 0 || d === 90 ? 0 : Math.abs(45 - d), 5);
    }
    // 上面的循环里 15°、ℓ2 的 cos 在 V8 里是 1 + 4 × 10⁻¹⁶，不截的话读数是 NaN°；acos 在 1 附近只准到约 10⁻⁶ 度
    expect(stAngle([1, 1], 1)).toBeCloseTo(0, 5);
    expect(stAngle([1, -1], 1)).toBeCloseTo(0, 5);
    // 这里 cos = 0.894，离 1 远，acos 只差末位，12 位（5 × 10⁻¹³ 度）够；实测 0
    expect(stAngle([3, 1], 1)).toBeCloseTo((Math.atan2(1, 1) - Math.atan2(1, 3)) * (180 / Math.PI), 12);
  });

  it('the readouts at every angle and both norms, none near a rounding midpoint', () => {
    expect(ST_ANGLES.map((d) => line(stReadouts(d, 0))).join(' ')).toBe(L2);
    expect(ST_ANGLES.map((d) => line(stReadouts(d, 1))).join(' ')).toBe(LINF);
    expect(stReadouts(30, 1).norm).toBe('ℓ∞');
    expect(stReadouts(30, 0).norm).toBe('ℓ2');
    // 两位小数的读数离 x.xx5 都在 2 × 10⁻⁴（末位的 0.02）以外（最近的是 ℓ∞ 在 15° 和 75° 的 ‖g‖₁ = 1.22474，离 1.225 差 2.6 × 10⁻⁴），角度离 x.5° 都远
    for (const norm of [0, 1])
      for (const d of ST_ANGLES) {
        const g = stGrad(d);
        const u = stArgmax(g, norm);
        const s = stStep(g, norm, 1);
        for (const x of [u[0], u[1], Math.hypot(u[0], u[1]), stDual(g, norm), Math.hypot(s[0], s[1])]) {
          const r = (x * 100) % 1;
          expect(Math.abs(r - 0.5)).toBeGreaterThan(0.02);
        }
        expect(Math.abs((stAngle(g, norm) % 1) - 0.5)).toBeGreaterThan(0.4);
      }
  });

  it('the two curves: 91 dual norms from 0° to 90°, flat at 1 for ℓ2 and cos φ + sin φ for ℓ∞', () => {
    const c2 = stCurve(0);
    const ci = stCurve(1);
    expect(c2).toHaveLength(91);
    expect(ci).toHaveLength(91);
    // ℓ2 的 gᵀ(g/‖g‖₂)：g 的两个坐标、hypot 和几次乘除各带一点舍入，最坏约 6 × 10⁻¹⁶，比 15 位的 5 × 10⁻¹⁶ 大（实测 3.3 × 10⁻¹⁶），所以用 14 位；
    // 错的曲线差在 10⁻³ 以上。ℓ∞ 的 gᵀsign(g) 和 |cos φ| + |sin φ| 是同一个式子（实测 0）
    for (let d = 0; d <= 90; d++) {
      expect(c2[d]).toBeCloseTo(1, 14);
      expect(ci[d]).toBeCloseTo(Math.abs(stGrad(d)[0]) + Math.abs(stGrad(d)[1]), 15);
    }
    // cos 45° 和 sin 45° 各差不到 1 个 ulp，加起来最坏 3.3 × 10⁻¹⁶，15 位够；实测 2.2 × 10⁻¹⁶
    expect(Math.max(...ci)).toBeCloseTo(Math.SQRT2, 15);
    expect(ci[45]).toBe(Math.max(...ci));
    // 开关由 stArgmax 查
    for (const bad of [2, -1, NaN]) expect(() => stCurve(bad)).toThrow(`the norm switch is 0 or 1, got ${bad}`);
  });
});

describe('SteepestPlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect(stxPt(0, 0)).toEqual([96, 86]);
    expect(stxPt(1, 1)).toEqual([136, 46]);
    expect(stxPt(-1, 0.5)).toEqual([56, 66]);
    expect(stxPt(-1.6, -1.6)).toEqual([32, 150]);
    for (const [x, y] of [[1.61, 0], [0, -1.61], [NaN, 0]]) expect(() => stxPt(x, y)).toThrow(`a point inside the box, got ${x}, ${y}`);
    expect([stxA(0), stxA(45), stxA(90)]).toEqual([230, 305, 380]);
    expect([stxV(1.5), stxV(1.2), stxV(1), stxV(0.9)]).toEqual([22, 86, 128.67, 150]);
    for (const bad of [-1, 91, NaN]) expect(() => stxA(bad)).toThrow(`the angle must be in [0, 90] degrees, got ${bad}`);
    for (const bad of [0.89, 1.51, NaN]) expect(() => stxV(bad)).toThrow(`a dual norm in [0.9, 1.5], got ${bad}`);
    // 左边的框和右边的面板一样高；ℓ∞ 在 45° 的一步 √2 × (1, 1) 还在框里；右边纵轴的「1.4」（9px，约宽 13）不压住左边的框；
    // 最右的「90°」约宽 15，一半 7.5，离画板的右边还要 1.5；横轴的名字和图例隔 15（和 Task 3 一样），图例的字框离画板的下边还要 0.5
    expect(STX.CY - STX.BOX).toBe(STX.PY);
    expect(STX.CY + STX.BOX).toBe(STX.PY + STX.PH);
    expect(Math.SQRT2 * STX.R).toBeLessThan(STX.BOX);
    expect(STX.CX + STX.BOX + 13 + 3 + 20).toBeLessThanOrEqual(STX.RX);
    expect(STX.RX + STX.PW + 7.5 + 1.5).toBeLessThanOrEqual(STX.W);
    expect(STX.TICK_Y - 9).toBeGreaterThan(STX.PY + STX.PH);
    expect(STX.LEGEND_Y - (STX.TICK_Y + 11)).toBeGreaterThanOrEqual(15);
    expect(STX.LEGEND_Y + 2.7 + 0.5).toBeLessThanOrEqual(STX.H);
  });

  it('the two balls with the current one marked, the axes, the ticks and the titles', () => {
    const l2 = render(2, 0);
    expect(l2).toContain('<circle class="stx__ball stx__ball--on" cx="96" cy="86" r="40"></circle><rect class="stx__ball" x="56" y="46" width="80" height="80"></rect>');
    expect(render(2, 1)).toContain('<circle class="stx__ball" cx="96" cy="86" r="40"></circle><rect class="stx__ball stx__ball--on" x="56" y="46" width="80" height="80"></rect>');
    expect(l2).toContain('<rect class="stx__frame" x="32" y="22" width="128" height="128"></rect><line class="stx__axis" x1="32" y1="86" x2="160" y2="86"></line><line class="stx__axis" x1="96" y1="22" x2="96" y2="150"></line>');
    expect([...l2.matchAll(/class="stx__tick" x="([^"]+)" y="([^"]+)" text-anchor="middle">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual([
      '−1@56,161',
      '0@96,161',
      '1@136,161',
      '0°@230,161',
      '45°@305,161',
      '90°@380,161',
      '梯度方向 φ@305,172',
    ]);
    expect([...l2.matchAll(/class="stx__ytick" x="227" y="([^"]+)" text-anchor="end">([^<]*)</g)].map((m) => `${m[2]}@${m[1]}`)).toEqual(['1@131.67', '1.2@89', '1.4@46.33']);
    expect([...l2.matchAll(/<line class="stx__grid" x1="230" y1="([^"]+)" x2="380" y2="([^"]+)"/g)].map((m) => `${m[1]}=${m[2]}`)).toEqual(['128.67=128.67', '86=86', '43.33=43.33']);
    expect(l2).toContain('<text class="stx__title" x="32" y="16">单位球（半径 1）</text><text class="stx__title" x="230" y="16">对偶范数 gᵀu</text>');
    expect(l2).toContain('<rect class="stx__frame" x="230" y="22" width="150" height="128"></rect>');
  });

  it('g, the two directions u, the step and the dot sit where the lib puts them', () => {
    // 30°、ℓ2：u 就是 g，另一个范数（ℓ∞）的 u 是 (1, 1)，一步是 −g
    const l2 = render(2, 0);
    const g = stGrad(30).map((x) => x);
    const [gx, gy] = stxPt(g[0], g[1]);
    // g 的末端在 u 的组后面画（ℓ2 下 u 盖住 g 的线，末端的小圆点还看得见）
    expect(l2).toContain(`<line class="stx__u stx__u--other" x1="96" y1="86" x2="136" y2="46"></line><line class="stx__g" x1="96" y1="86" x2="${gx}" y2="${gy}"></line><g class="stx__dir" data-hl="dir"><line class="stx__hitline" x1="96" y1="86" x2="${gx}" y2="${gy}"></line><line class="stx__u" x1="96" y1="86" x2="${gx}" y2="${gy}"></line><circle class="stx__utip" cx="${gx}" cy="${gy}" r="2.5"></circle></g><circle class="stx__gtip" cx="${gx}" cy="${gy}" r="2"></circle>`);
    const [sx, sy] = stxPt(-g[0], -g[1]);
    expect(l2).toContain(`<g class="stx__step" data-hl="step"><line class="stx__hitline" x1="96" y1="86" x2="${sx}" y2="${sy}"></line><line class="stx__stepline" x1="96" y1="86" x2="${sx}" y2="${sy}"></line><circle class="stx__stepdot" cx="${sx}" cy="${sy}" r="3"></circle></g>`);
    expect([gx, gy, sx, sy]).toEqual([130.64, 66, 61.36, 106]);
    expect(l2).toContain(`<circle class="stx__dot" cx="${stxA(30)}" cy="${stxV(1)}" r="3"></circle>`);
    // 30°、ℓ∞：u 是 (1, 1)，另一个范数（ℓ2）的 u 是 g，一步是 −1.366 × (1, 1)，圆点在 cos 30° + sin 30° 上
    const li = render(2, 1);
    expect(li).toContain(`<line class="stx__u stx__u--other" x1="96" y1="86" x2="${gx}" y2="${gy}"></line><line class="stx__g" x1="96" y1="86" x2="${gx}" y2="${gy}"></line><g class="stx__dir" data-hl="dir">`);
    expect(li).toContain(`</g><circle class="stx__gtip" cx="${gx}" cy="${gy}" r="2"></circle><g class="stx__step" data-hl="step">`);
    // ℓ2 下 u 就是 g、一步就是 −g，粗线和点线指到 g、−g 上也查不出；ℓ∞ 下它们分开，整组钉住
    expect(li).toContain('<g class="stx__dir" data-hl="dir"><line class="stx__hitline" x1="96" y1="86" x2="136" y2="46"></line><line class="stx__u" x1="96" y1="86" x2="136" y2="46"></line><circle class="stx__utip" cx="136" cy="46" r="2.5"></circle></g>');
    expect(li).toContain('<g class="stx__step" data-hl="step"><line class="stx__hitline" x1="96" y1="86" x2="41.36" y2="140.64"></line><line class="stx__stepline" x1="96" y1="86" x2="41.36" y2="140.64"></line><circle class="stx__stepdot" cx="41.36" cy="140.64" r="3"></circle></g>');
    expect(li).toContain(`<circle class="stx__dot" cx="280" cy="${stxV((Math.sqrt(3) + 1) / 2)}" r="3"></circle>`);
    expect(stxV((Math.sqrt(3) + 1) / 2)).toBe(50.58);
    // 0°、ℓ∞：sign(0) = 0，u 是 (1, 0)，不是 (1, 1)
    expect(render(0, 1)).toContain('<line class="stx__u" x1="96" y1="86" x2="136" y2="86"></line>');
    // 90°、ℓ∞：cos 90° 归零以后 u 是 (0, 1)
    expect(render(6, 1)).toContain('<line class="stx__u" x1="96" y1="86" x2="96" y2="46"></line>');
    // 45°、ℓ∞：一步最长，√2 × (1, 1) 落在框里
    expect(render(3, 1)).toContain('<circle class="stx__stepdot" cx="39.43" cy="142.57" r="3"></circle>');
  });

  it('the curves: the current norm in the dual group, the other one dashed outside it', () => {
    const pts = (n: number) => stCurve(n).map((y, d) => `${stxA(d)},${stxV(y)}`).join(' ');
    const l2 = render(2, 0);
    expect(l2).toContain(`<polyline class="stx__curve stx__curve--other" points="${pts(1)}"></polyline><g class="stx__dual" data-hl="dual"><polyline class="stx__hitline" points="${pts(0)}"></polyline><polyline class="stx__curve" points="${pts(0)}"></polyline>`);
    const li = render(2, 1);
    expect(li).toContain(`<polyline class="stx__curve stx__curve--other" points="${pts(0)}"></polyline><g class="stx__dual" data-hl="dual"><polyline class="stx__hitline" points="${pts(1)}"></polyline><polyline class="stx__curve" points="${pts(1)}"></polyline>`);
    expect(pts(1).split(' ')[45]).toBe('305,40.3');
    expect(pts(0).split(' ')[0]).toBe('230,128.67');
  });

  it('the legend pairs, and each key on one figure group and one readout row', () => {
    const html = render(2, 0);
    expect(html).toContain('<g class="stx__pair stx__pair--g"><line class="stx__swatch stx__g" x1="4" y1="184" x2="16" y2="184"></line><text class="stx__name" x="20" y="187">梯度 g</text></g>');
    expect(html).toContain('<g class="stx__pair stx__pair--cur"><line class="stx__swatch stx__u" x1="66" y1="184" x2="78" y2="184"></line><text class="stx__name" x="82" y="187">当前范数</text></g>');
    expect(html).toContain('<g class="stx__pair stx__pair--other"><line class="stx__swatch stx__u--other" x1="136" y1="184" x2="148" y2="184"></line><text class="stx__name" x="152" y="187">另一个范数</text></g>');
    expect(html).toContain('<g class="stx__pair stx__pair--step"><circle class="stx__swatch stx__stepdot" cx="218" cy="184" r="3"></circle><text class="stx__name" x="224" y="187">一步 Δθ（h = 1）</text></g>');
    for (const [ai, n] of [[2, 0], [0, 1], [6, 1]]) {
      const h = render(ai, n);
      for (const k of ['dir', 'dual', 'step']) expect(count(h, new RegExp(`data-hl="${k}"`, 'g'))).toBe(2);
      expect(count(h, /data-hl=/g)).toBe(6);
      expect(h).not.toContain('<!--');
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const l2 = render(2, 0);
    expect(['u', 'ulen', 'angle', 'dual', 'step'].map((k) => v(l2, k))).toEqual(['(0.87, 0.50)', '1.00', '0°', '1.00', '1.00']);
    expect(l2).toContain('<p class="stx__row-read" data-hl="dir">方向 u = <b data-v="u">(0.87, 0.50)</b>，‖u‖₂ = <b data-v="ulen">1.00</b>，和 g 的夹角 <b data-v="angle">0°</b></p>');
    expect(l2).toContain('<p class="stx__row-read" data-hl="dual">对偶范数 gᵀu = ‖g‖₂ = <b data-v="dual">1.00</b></p>');
    expect(l2).toContain('<p class="stx__row-read" data-hl="step">h = 1 时一步 Δθ = −(gᵀu/h) u，长度 ‖Δθ‖₂ = <b data-v="step">1.00</b></p>');
    expect(l2).toContain('aria-label="ℓ2 范数、梯度方向 φ = 30°：方向 u = (0.87, 0.50)，和 g 的夹角 0°，对偶范数 gᵀu = 1.00，h = 1 时一步的长度 1.00"');
    expect(l2).toContain('data-angle="30" data-norm="0"');
    // 三行的次序：方向、对偶范数、一步
    expect([...l2.matchAll(/<p class="stx__row-read" data-hl="(\w+)"/g)].map((m) => m[1])).toEqual(['dir', 'dual', 'step']);
    const li = render(1, 1);
    expect(['u', 'ulen', 'angle', 'dual', 'step'].map((k) => v(li, k))).toEqual(['(1.00, 1.00)', '1.41', '30°', '1.22', '1.73']);
    expect(li).toContain('<p class="stx__row-read" data-hl="dual">对偶范数 gᵀu = ‖g‖₁ = <b data-v="dual">1.22</b></p>');
    expect(li).toContain('aria-label="ℓ∞ 范数、梯度方向 φ = 15°：方向 u = (1.00, 1.00)，和 g 的夹角 30°，对偶范数 gᵀu = 1.22，h = 1 时一步的长度 1.73"');
    expect(li).toContain('data-angle="15" data-norm="1"');
  });

  it('the explorer starts at 30° on the ℓ2 ball, with the two slider labels and the note', () => {
    const html = renderToStaticMarkup(<SteepestExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="最速下降：拖动梯度的方向、切换 ℓ2 和 ℓ∞ 范数，看单位球上的方向、对偶范数和一步的长度">');
    expect(html).toContain(
      '<p class="stx__note">示意：二维的梯度 g = (cos φ, sin φ)，ℓ2 长度是 1。照 2409.20325 的命题 1，在单位球上找和 g 内积最大的方向 u（左边，ℓ2 的单位球是圆，ℓ∞ 的是正方形），gᵀu 就是 g 的对偶范数（右边，ℓ2 的是 ‖g‖₂ = 1，ℓ∞ 的是 ‖g‖₁ = cos φ + sin φ），锐度为 h 时最速下降的一步是 Δθ = −(gᵀu/h) u，图里 h = 1。ℓ∞ 的 u 是 sign(g)（命题 2）；φ = 0° 或 90° 时 g 有一个坐标是 0，和 g 内积最大的方向是正方形的一整条边，sign 取 0，落在这条边的中点。图里的数都由这个设定精确算出。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['梯度方向 φ', '范数']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['30°', 'ℓ2']);
    expect(html).toContain('data-angle="30" data-norm="0"');
    expect(html).not.toContain('<!--');
  });

  it('ST_PARAMS: the angle and norm sliders, with every step’s format', () => {
    expect(ST_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(ST_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['a', '梯度方向 φ', 0, 6, 2],
      ['n', '范数', 0, 1, 0],
    ]);
    expect([0, 1, 2, 3, 4, 5, 6].map((i) => ST_PARAMS[0].format(i))).toEqual(['0°', '15°', '30°', '45°', '60°', '75°', '90°']);
    expect([0, 1].map((i) => ST_PARAMS[1].format(i))).toEqual(['ℓ2', 'ℓ∞']);
  });
});
