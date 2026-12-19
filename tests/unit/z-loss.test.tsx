import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ZLossExplorer, { ZLossPlot } from '../../src/components/viz/ZLossExplorer';
import {
  bf16Exponent,
  bf16Spacing,
  ZL_CZ,
  ZL_CZ_LABEL,
  ZL_LOGITS,
  ZL_SCALES,
  ZL_SHIFTS,
  ZL_TARGET,
  ZLX,
  ZLX_RANGE,
  zlFix,
  zlLogits,
  zlLogZ,
  zlRange,
  zlSci,
  zlShift,
  zlStats,
  zlxBar,
  zlxSlot,
  zlxX,
} from '../../src/lib/z-loss';

const render = (c: number, s: number, cz: number) => renderToStaticMarkup(<ZLossPlot c={c} s={s} cz={cz} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['logz', 'ce', 'zloss', 'gsum', 'maxabs', 'range', 'spacing'].map((k) => v(html, k));
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);
const ALL = ZL_SHIFTS.flatMap((c) => ZL_SCALES.map((s) => [c, s] as const));
const sum = (a: readonly number[]) => a.reduce((x, y) => x + y, 0);
/** 把一个数存成 BF16：取 float32 的高 16 位，按「就近、一样近取偶数」舍入 */
function toBf16(x: number): number {
  const f = new Float32Array([x]);
  const u = new Uint32Array(f.buffer);
  const lsb = (u[0] >>> 16) & 1;
  u[0] = ((u[0] + 0x7fff + lsb) >>> 16) << 16;
  return f[0];
}
/** 中心差分：f 对第 j 个 logit 的导数 */
const diff = (f: (z: number[]) => number, z: readonly number[], j: number, h = 1e-5) => {
  const up = [...z];
  const dn = [...z];
  up[j] += h;
  dn[j] -= h;
  return (f(up) - f(dn)) / (2 * h);
};

describe('the toy logits, log Z and the two losses', () => {
  it('log Z subtracts the largest logit first, so logits near a thousand still give a finite answer', () => {
    expect(zlLogZ([1000, 999])).toBeCloseTo(1000 + Math.log(1 + Math.exp(-1)), 12);
    expect(zlLogZ([-1000, -1001])).toBeCloseTo(-1000 + Math.log(1 + Math.exp(-1)), 12);
    expect(zlLogZ([...ZL_LOGITS])).toBeCloseTo(Math.log(sum(ZL_LOGITS.map(Math.exp))), 12);
    expect(zlLogZ([0, 0, 0, 0])).toBeCloseTo(Math.log(4), 12);
  });

  it('the target is the largest of the 16 logits', () => {
    expect(ZL_LOGITS).toHaveLength(16);
    expect(Math.max(...ZL_LOGITS)).toBe(ZL_LOGITS[ZL_TARGET]);
    expect(ZL_TARGET).toBe(2);
  });

  it('adding c moves log Z by exactly c and leaves the softmax and the cross-entropy alone', () => {
    for (const [c, s] of ALL) {
      const a = zlStats(s, c, 1e-4);
      const b = zlStats(s, 0, 1e-4);
      expect(a.logZ).toBeCloseTo(b.logZ + c, 10);
      expect(a.ce).toBeCloseTo(b.ce, 10);
      for (let j = 0; j < 16; j++) expect(a.p[j]).toBeCloseTo(b.p[j], 12);
      expect(a.ce).toBeCloseTo(a.logZ - a.z[ZL_TARGET], 12);
    }
  });

  it('scaling up makes the softmax sharper, so the cross-entropy falls with s and log Z − c grows', () => {
    const ce = ZL_SCALES.map((s) => zlStats(s, 0, 1e-4).ce);
    const lz = ZL_SCALES.map((s) => zlStats(s, 0, 1e-4).logZ);
    for (let i = 1; i < ce.length; i++) {
      expect(ce[i]).toBeLessThan(ce[i - 1]);
      expect(lz[i]).toBeGreaterThan(lz[i - 1]);
    }
  });

  it('z-loss is c_z (log Z)²: at s = 1 adding 8 takes it from c_z·3.56² to c_z·11.56², and c = −4 puts log Z near 0', () => {
    for (const [c, s] of ALL) for (const cz of ZL_CZ) expect(zlStats(s, c, cz).zloss).toBeCloseTo(cz * zlStats(s, c, cz).logZ ** 2, 15);
    const at0 = zlStats(1, 0, 1e-4);
    expect(zlStats(1, 8, 1e-4).zloss).toBeCloseTo(1e-4 * (at0.logZ + 8) ** 2, 12);
    expect(zlStats(1, 8, 1e-4).zloss).toBeGreaterThan(at0.zloss);
    expect(Math.abs(zlStats(1, -4, 1e-4).logZ)).toBeLessThan(0.5);
    expect(zlStats(1, -4, 1e-4).zloss).toBeLessThan(at0.zloss / 50);
  });

  it('the cross-entropy gradient sums to 0, the z-loss gradient sums to 2 c_z log Z, and every z-loss component has the sign of log Z', () => {
    for (const [c, s] of ALL)
      for (const cz of ZL_CZ) {
        const st = zlStats(s, c, cz);
        expect(sum(st.ceGrad)).toBeCloseTo(0, 12);
        expect(sum(st.zGrad)).toBeCloseTo(2 * cz * st.logZ, 12);
        expect(st.zGradSum).toBe(2 * cz * st.logZ);
        expect(st.ceGrad[ZL_TARGET]).toBeCloseTo(st.p[ZL_TARGET] - 1, 15);
        for (let j = 0; j < 16; j++) {
          if (j !== ZL_TARGET) expect(st.ceGrad[j]).toBeGreaterThan(0);
          if (cz > 0) expect(Math.sign(st.zGrad[j])).toBe(Math.sign(st.logZ));
        }
      }
  });

  it('both gradients match a central difference of their losses', () => {
    for (const [c, s, cz] of [[0, 1, 1e-4], [-32, 1, 1e-3], [8, 3, 1e-3], [-16, 0.5, 1e-5]] as const) {
      const st = zlStats(s, c, cz);
      const z = zlLogits(s, c);
      for (let j = 0; j < 16; j++) {
        expect(diff((w) => cz * zlLogZ(w) ** 2, z, j) / (cz * 1e-3)).toBeCloseTo(st.zGrad[j] / (cz * 1e-3), 4);
        expect(diff((w) => zlLogZ(w) - w[ZL_TARGET], z, j)).toBeCloseTo(st.ceGrad[j], 6);
      }
    }
  });
});

describe('the spacing of BF16', () => {
  it('is 2^(e − 7) for |x| in [2^e, 2^(e+1))', () => {
    expect(bf16Spacing(1)).toBe(2 ** -7);
    expect(bf16Spacing(1.99)).toBe(2 ** -7);
    expect(bf16Spacing(2)).toBe(2 ** -6);
    expect(bf16Spacing(-3)).toBe(2 ** -6);
    expect(bf16Spacing(0.75)).toBe(2 ** -8);
    expect(bf16Spacing(300)).toBe(2);
    expect(bf16Spacing(32)).toBe(0.25);
    expect(bf16Spacing(31.999)).toBe(0.125);
    for (let e = -10; e <= 40; e++) {
      expect(bf16Exponent(2 ** e)).toBe(e);
      expect(bf16Exponent(2 ** (e + 1) * (1 - 2 ** -52))).toBe(e);
    }
    expect(() => bf16Exponent(0)).toThrow();
    expect(() => bf16Exponent(Infinity)).toThrow();
  });

  it('matches what storing in BF16 does: less than half a gap rounds back, more than half rounds up a gap', () => {
    for (const x of [1, 3, 40, 300, -24.5, 0.375]) {
      const sp = bf16Spacing(x);
      expect(toBf16(x)).toBe(x);
      expect(toBf16(x + 0.49 * sp * Math.sign(x))).toBe(x);
      expect(toBf16(x + 0.51 * sp * Math.sign(x))).toBe(x + sp * Math.sign(x));
    }
  });
});

describe('formatting and geometry', () => {
  it('formats signed numbers with a minus sign and three significant figures', () => {
    expect(zlSci(0)).toBe('0');
    expect(zlSci(-0.0056883)).toBe('−5.69×10⁻³');
    expect(zlSci(0.0009999999)).toBe('1.00×10⁻³');
    expect(zlSci(0.239)).toBe('2.39×10⁻¹');
    expect(zlSci(12.5)).toBe('1.25×10¹');
    expect(zlFix(-0.001, 2)).toBe('0.00');
    expect(zlFix(-28.442, 2)).toBe('−28.44');
    expect([-32, 0, 8].map(zlShift)).toEqual(['−32', '0', '+8']);
    expect(zlRange(4)).toBe('[16, 32)');
    expect(zlRange(0)).toBe('[1, 2)');
  });

  it('every z′ and log Z over the 66 settings of c and s stays on the number line, and the bars stay in their rows', () => {
    for (const [c, s] of ALL) {
      for (const cz of ZL_CZ) {
        const st = zlStats(s, c, cz);
        for (const z of [...st.z, st.logZ]) {
          expect(z).toBeGreaterThanOrEqual(ZLX_RANGE[0]);
          expect(z).toBeLessThanOrEqual(ZLX_RANGE[1]);
        }
        const zMax = Math.max(...st.zGrad.map(Math.abs));
        for (let j = 0; j < 16; j++) {
          const a = zlxBar(st.ceGrad[j], 1, ZLX.ROW1);
          expect(a.y).toBeGreaterThanOrEqual(ZLX.ROW1 - ZLX.BAR);
          expect(a.y + a.h).toBeLessThanOrEqual(ZLX.ROW1 + ZLX.BAR);
          const b = zlxBar(st.zGrad[j], zMax, ZLX.ROW2);
          expect(b.h).toBeLessThanOrEqual(ZLX.BAR);
          expect(b.y + b.h).toBeLessThanOrEqual(ZLX.H);
        }
        if (cz > 0) expect(Math.max(...st.zGrad.map((g) => zlxBar(g, zMax, ZLX.ROW2).h))).toBe(ZLX.BAR);
      }
    }
    expect(zlxX(ZLX_RANGE[0])).toBe(ZLX.X0);
    expect(zlxX(ZLX_RANGE[1])).toBe(ZLX.X1);
    expect(zlxX(0)).toBe(233.43);
    expect(() => zlxX(-40.01)).toThrow();
    expect(() => zlxX(16.01)).toThrow();
    expect(zlxSlot(0)).toBe(31.25);
    expect(zlxSlot(15)).toBe(308.75);
    expect(zlxBar(0.5, 1, 100)).toEqual({ y: 88, h: 12 });
    expect(zlxBar(-0.5, 1, 100)).toEqual({ y: 100, h: 12 });
    expect(zlxBar(0.5, 0, 100)).toEqual({ y: 100, h: 0 });
  });

  it('the titles fit on the board and above their rows', () => {
    for (const t of ['16 个 z′ = s·z + c（主色是正确的 token）和 log Z', '交叉熵的梯度 softmax − y（各分量之和是 0）', 'z-loss 的梯度 2c_z·log Z·softmax（按本行最大的条形缩放）'])
      expect(ZLX.X0 + textW(t), t).toBeLessThanOrEqual(ZLX.W - 2);
    expect(ZLX.AXIS - 18 - 10).toBeGreaterThan(12);
    expect(ZLX.AXIS + 16).toBeLessThan(ZLX.ROW1 - ZLX.BAR - 6 - 10);
    expect(ZLX.ROW1 + ZLX.BAR).toBeLessThan(ZLX.ROW2 - ZLX.BAR - 6 - 10);
    expect(ZLX.ROW2 + ZLX.BAR).toBeLessThanOrEqual(ZLX.H - 4);
  });
});

describe('the plot', () => {
  it('pins the readouts at a few settings', () => {
    const cases = [
      [0, 1, 1e-4, ['3.56', '1.158', '1.27×10⁻³', '7.12×10⁻⁴', '2.50', '[2, 4)', '0.015625']],
      [-32, 1, 1e-4, ['−28.44', '1.158', '8.09×10⁻²', '−5.69×10⁻³', '34.50', '[32, 64)', '0.25']],
      [8, 3, 1e-3, ['15.47', '0.268', '2.39×10⁻¹', '3.09×10⁻²', '15.20', '[8, 16)', '0.0625']],
      [-16, 0.5, 1e-5, ['−13.01', '1.787', '1.69×10⁻³', '−2.60×10⁻⁴', '17.25', '[16, 32)', '0.125']],
      [0, 3, 0, ['7.47', '0.268', '0', '0', '7.50', '[4, 8)', '0.03125']],
      [-4, 1, 1e-4, ['−0.44', '1.158', '1.96×10⁻⁵', '−8.85×10⁻⁵', '6.50', '[4, 8)', '0.03125']],
    ] as const;
    for (const [c, s, cz, want] of cases) expect(readouts(render(c, s, cz)), `${c} ${s} ${cz}`).toEqual(want);
  });

  it('draws 16 ticks with the target last, 16 bars in each row, and the z-loss bars flat at c_z = 0', () => {
    const html = render(0, 1, 1e-4);
    expect(count(html, /<line class="zlx__tok"/g)).toBe(15);
    expect(count(html, /<line class="zlx__tok zlx__tok--y"/g)).toBe(1);
    expect(html.lastIndexOf('zlx__tok"')).toBeLessThan(html.indexOf('zlx__tok zlx__tok--y'));
    const rows = [...html.matchAll(/<g class="zlx__bars zlx__bars--(ce|z)" data-hl="(\w+)">(.*?)<\/g>/g)];
    expect(rows.map((m) => `${m[1]} ${m[2]}`)).toEqual(['ce ce', 'z grad']);
    for (const m of rows) {
      expect(count(m[3], /<rect /g)).toBe(16);
      expect(count(m[3], /zlx__bar--y/g)).toBe(1);
    }
    // z-loss 那一行按本行最大的条形缩放：最高的正好是 BAR
    expect(Math.max(...[...rows[1][3].matchAll(/height="([\d.]+)"/g)].map((m) => Number(m[1])))).toBe(ZLX.BAR);
    // 交叉熵那一行：正确的 token 朝下，别的都朝上
    const ce = [...rows[0][3].matchAll(/<rect class="([^"]*)" x="[\d.]+" y="([\d.]+)" width="11" height="([\d.]+)"/g)];
    for (const m of ce) expect(Number(m[2]) === ZLX.ROW1, m[1]).toBe(m[1].includes('--y'));
    const flat = [...render(0, 1, 0).matchAll(/<g class="zlx__bars zlx__bars--z" data-hl="grad">(.*?)<\/g>/g)][0][1];
    expect(count(flat, /height="0"/g)).toBe(16);
    // log Z 是负的时 z-loss 的条形都朝下
    const neg = [...render(-32, 1, 1e-4).matchAll(/<g class="zlx__bars zlx__bars--z" data-hl="grad">(.*?)<\/g>/g)][0][1];
    expect(count(neg, new RegExp(`y="${ZLX.ROW2}"`, 'g'))).toBe(16);
  });

  it('the marks and readouts light with lse, ce, zloss, grad and bf16', () => {
    const html = render(0, 1, 1e-4);
    expect(count(html, /data-hl="lse"/g)).toBe(2);
    expect(count(html, /data-hl="ce"/g)).toBe(2);
    expect(count(html, /data-hl="zloss"/g)).toBe(1);
    expect(count(html, /data-hl="grad"/g)).toBe(2);
    expect(count(html, /data-hl="bf16"/g)).toBe(1);
    expect(count(html, /data-hl="/g)).toBe(8);
    expect([...html.matchAll(/<p class="zlx__row" data-hl="(\w+)">/g)].map((m) => m[1])).toEqual(['lse', 'ce', 'zloss', 'grad', 'bf16']);
    expect(html).toContain('<g class="zlx__logz" data-hl="lse"><rect class="zlx__hit" x="247.23" y="32" width="10" height="21"></rect><rect class="zlx__lz" x="251.23" y="32" width="2" height="21"></rect>');
    expect(html).toContain('最大的 |z′| 是 <b data-v="maxabs">2.50</b>，在 <b data-v="range">[2, 4)</b> 里，BF16 相邻两个数差 <b data-v="spacing">0.015625</b>');
    expect(html).toContain('aria-label="c = 0、s = 1.0、c_z = 10⁻⁴：log Z = 3.56，交叉熵 1.158，z-loss 1.27×10⁻³，BF16 在最大的 |z′| 处的间距 0.015625"');
    expect(html).toContain('data-c="0" data-s="1.0" data-cz="0.0001"');
  });

  it('keeps the log Z label on the board at both ends', () => {
    for (const [c, s] of [[-32, 3], [8, 3], [-32, 0.5]] as const) {
      const m = /<text class="zlx__name" x="([\d.]+)" y="28" text-anchor="middle">log Z<\/text>/.exec(render(c, s, 1e-4));
      expect(m, `${c} ${s}`).not.toBeNull();
      expect(Number(m![1])).toBeGreaterThanOrEqual(ZLX.X0 + 14);
      expect(Number(m![1])).toBeLessThanOrEqual(ZLX.X1 - 14);
    }
  });

  it('the explorable starts at c = 0, s = 1.0 and c_z = 10⁻⁴', () => {
    const html = renderToStaticMarkup(<ZLossExplorer />);
    expect(html).not.toContain('<!--');
    expect(html).toContain('data-c="0" data-s="1.0" data-cz="0.0001"');
    expect(ZL_SHIFTS).toEqual([-32, -28, -24, -20, -16, -12, -8, -4, 0, 4, 8]);
    expect(ZL_SCALES).toEqual([0.5, 1, 1.5, 2, 2.5, 3]);
    expect([...ZL_CZ]).toEqual([0, 1e-5, 1e-4, 1e-3]);
    expect([...ZL_CZ_LABEL]).toEqual(['0', '10⁻⁵', '10⁻⁴', '10⁻³']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['0', '1.0', '10⁻⁴']);
    expect([...html.matchAll(/<span>([^<]*)<\/span><input type="range" min="(\d+)" max="(\d+)"/g)].map((m) => m.slice(1).join(' '))).toEqual([
      'c（每个 logit 加的数） 0 10',
      's（每个 logit 乘的数） 0 5',
      'c_z（z-loss 的系数） 0 3',
    ]);
    expect(html).toContain('每个 logit 加同一个数时 softmax 和交叉熵都不变');
    expect(html).toContain('logit 的平移、缩放和 z-loss 的系数：拖动 c、s 和 c_z');
  });
});
