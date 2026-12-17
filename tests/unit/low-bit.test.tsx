import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import LowBitPanel from '../../src/components/viz/LowBitPanel';
import {
  avgBits,
  e2m1,
  E2M1_GRID,
  e4m3,
  fmt3,
  LB,
  LB_KINDS,
  LB_OUT,
  LB_SPEC,
  lbErrH,
  lbRun,
  lbToy,
  lbY,
  quantMx,
  quantNv,
} from '../../src/lib/low-bit';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const html = (k: (typeof LB_KINDS)[number]) => renderToStaticMarkup(<LowBitPanel kind={k} />);
const v = (h: string, key: string) => h.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('low-bit formats', () => {
  it('E4M3: three mantissa bits, ties to the even mantissa, the largest value 448, subnormals spaced 2^-9, saturating', () => {
    expect(e4m3(1.3)).toBe(1.25);
    expect(e4m3(0.3)).toBe(0.3125);
    // [16, 32) 的间隔是 2：17 恰在 16 和 18 中间取 16（尾数偶），19 恰在 18 和 20 中间取 20
    expect(e4m3(17)).toBe(16);
    expect(e4m3(19)).toBe(20);
    expect(e4m3(-22.38)).toBe(-22);
    expect(e4m3(448)).toBe(448);
    expect(e4m3(449)).toBe(448);
    // 464 恰在 448 和（表示不了的）480 中间，取尾数偶的 448；再大的截到 448
    expect(e4m3(464)).toBe(448);
    expect(e4m3(500)).toBe(448);
    expect(e4m3(-1e6)).toBe(-448);
    expect(e4m3(2 ** -9)).toBe(2 ** -9);
    expect(e4m3(3 * 2 ** -11)).toBe(2 ** -9);
    expect(e4m3(2 ** -10)).toBe(0);
    expect(e4m3(2 ** -6 - 2 ** -12)).toBe(2 ** -6);
    expect(e4m3(0)).toBe(0);
  });
  it('E2M1: the eight magnitudes 0 to 6, ties to the even code, saturating at 6', () => {
    expect(E2M1_GRID).toEqual([0, 0.5, 1, 1.5, 2, 3, 4, 6]);
    for (const g of E2M1_GRID) expect(e2m1(g)).toBe(g);
    expect([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5].map(e2m1)).toEqual([0, 1, 1, 2, 2, 4, 4]);
    expect([0.26, 0.74, 2.51, 4.9, 5.01, 5.75, 7, 100].map(e2m1)).toEqual([0.5, 0.5, 3, 4, 6, 6, 6, 6]);
    expect(e2m1(-2.6)).toBe(-3);
  });
  it('average bits: MXFP4 4.25, NVFP4 4.5; INT8 and FP8 count their scale as spread over the whole token or tensor', () => {
    expect(avgBits(4, 8, 32)).toBe(4.25);
    expect(avgBits(4, 8, 16)).toBe(4.5);
    expect(LB_KINDS.map((k) => LB_SPEC[k].bits)).toEqual([8, 8, 4.25, 4.5]);
  });
  it('MX scale is the largest power of two not above amax, divided by 4; scaled values above 6 clamp (OCP MX 6.3)', () => {
    // amax 7：X = 4 / 4 = 1，7 截到 6
    const r = quantMx([7, 1, 0.3, -0.2], 4);
    // −0.2 舍成 −0，加 0 变成 +0 再比
    expect({ ...r, xh: r.xh.map((x) => x + 0) }).toEqual({ xh: [6, 1, 0.5, 0], scales: [1], block: 4 });
    expect(quantMx([23, 1], 2).scales).toEqual([4]);
    expect(quantMx([4, 0.1], 2).scales).toEqual([1]);
    expect(quantMx([0.9, 0.1], 2).scales).toEqual([0.125]);
  });
  it('NVFP4: the block whose amax is the tensor amax gets block scale 448, and its amax comes back exactly', () => {
    const r = quantNv([12, 1, 0.5, -3, 0.6, 0.2, -0.1, 0.05], 4);
    const sEnc = (6 * 448) / 12;
    expect(r.scales[0]).toBeCloseTo(448 / sEnc, 12);
    expect(r.xh[0]).toBeCloseTo(12, 12);
    // 第二块 amax 0.6：0.1·224 = 22.4 转成 E4M3 是 22，scale = 22 / 224
    expect(r.scales[1]).toBeCloseTo(22 / sEnc, 12);
    expect(r.block).toBe(4);
  });
});

describe('low-bit toy', () => {
  it('the toy is 32 values within 1.2 except the tenth, 23', () => {
    const x = lbToy();
    expect(x).toHaveLength(32);
    expect(LB_OUT).toBe(9);
    expect(x[9]).toBe(23);
    expect(Math.max(...x.filter((_, i) => i !== 9).map(Math.abs))).toBeCloseTo(1.1489, 4);
    expect(x[0]).toBeCloseTo(0.28328, 5);
    expect(x[1]).toBeCloseTo(-0.63344, 5);
  });
  it('INT8 and FP8 keep the outlier; FP8 keeps the small values better because its steps grow with the value', () => {
    const a = lbRun('int8');
    expect(a.scales[0]).toBeCloseTo(23 / 127, 12);
    expect(a.outHat).toBeCloseTo(23, 12);
    expect(a.restErr).toBeCloseTo(0.04868, 5);
    expect(a.zeros).toBe(2);
    const b = lbRun('fp8');
    expect(b.scales[0]).toBeCloseTo(23 / 448, 12);
    expect(b.outHat).toBeCloseTo(23, 12);
    expect(b.restErr).toBeCloseTo(0.011494, 6);
    expect(b.zeros).toBe(0);
    expect(LB_SPEC.int8.quant([127, 2.5, -2.5, 0.5]).xh).toEqual([127, 2, -2, 0]); // 恰在中间取偶数
    expect(LB_SPEC.int8.quant([0, 0, 0]).xh.map((x) => x + 0)).toEqual([0, 0, 0]); // 全是 0 时 scale 取 1，不出 NaN
  });
  it('MXFP4: one power-of-two scale 4 for all 32, the outlier becomes 24 and 26 of the other 31 become 0', () => {
    const r = lbRun('mxfp4');
    expect(r.scales).toEqual([4]);
    expect(r.outHat).toBe(24);
    expect(r.restErr).toBeCloseTo(0.56233, 5);
    expect(r.zeros).toBe(26);
    expect(r.xh.filter((x, i) => i !== 9 && x !== 0).map(Math.abs)).toEqual([2, 2, 2, 2, 2]);
  });
  it('NVFP4: the block with the outlier gets scale 3.83 and loses its small values, the other block keeps them with scale 0.188', () => {
    const r = lbRun('nvfp4');
    expect(r.scales[0]).toBeCloseTo(23 / 6, 12);
    expect(r.scales[1]).toBeCloseTo((22 * 23) / 2688, 12);
    expect(r.outHat).toBeCloseTo(23, 12);
    expect(r.restErr).toBeCloseTo(0.2969, 4);
    expect(r.zeros).toBe(13);
    expect(r.xh.slice(16).filter((x) => x === 0)).toHaveLength(1);
    expect(r.restErr).toBeLessThan(lbRun('mxfp4').restErr);
  });
  it('three significant digits without trailing zeros', () => {
    expect([4, 23 / 127, 23 / 448, 23 / 6, (22 * 23) / 2688, 0.56233, 24].map(fmt3)).toEqual([
      '4',
      '0.181',
      '0.0513',
      '3.83',
      '0.188',
      '0.562',
      '24',
    ]);
  });
});

describe('LowBitPanel', () => {
  it('every panel: 32 value bars (the outlier drawn in two pieces), 31 ticks, 32 error bars, the axis, the readouts', () => {
    for (const k of LB_KINDS) {
      const h = html(k);
      expect(h).toContain(`data-lbp="${k}"`);
      expect(count(h, /class="lbp__bar"/g)).toBe(31);
      expect(count(h, /class="lbp__bar lbp__bar--out"/g)).toBe(2);
      expect(count(h, /class="lbp__tick( lbp__tick--zero)?"/g)).toBe(31);
      expect(count(h, /class="lbp__hit"/g)).toBe(31 + LB_SPEC[k].quant(lbToy()).scales.length);
      expect(count(h, /class="lbp__err"/g)).toBe(32);
      expect(count(h, /class="lbp__ax"/g)).toBe(6);
      expect(count(h, /data-hl="scale"/g)).toBe(2);
      expect(count(h, /data-hl="err"/g)).toBe(2);
      expect(count(h, /data-hl="bits"/g)).toBe(1);
      expect(count(h, new RegExp(`data-hl="${LB_SPEC[k].elem}"`, 'g'))).toBe(3);
      expect(h).toContain('误差');
    }
  });
  it('the elementwise key differs by format: INT8, E4M3, and E2M1 for both FP4 formats', () => {
    expect(LB_KINDS.map((k) => LB_SPEC[k].elem)).toEqual(['int8', 'e4m3', 'e2m1', 'e2m1']);
    expect(html('int8')).not.toContain('data-hl="e2m1"');
    expect(html('mxfp4')).not.toContain('data-hl="e4m3"');
  });
  it('ticks that became 0 are drawn in the warning colour: 2, 0, 26 and 13', () => {
    expect(LB_KINDS.map((k) => count(html(k), /lbp__tick--zero/g))).toEqual([2, 0, 26, 13]);
  });
  it('brackets: one for INT8, FP8 and MXFP4, two for NVFP4, each with what shares the scale', () => {
    expect(LB_KINDS.map((k) => count(html(k), /class="lbp__br"/g))).toEqual([1, 1, 1, 2]);
    expect(html('int8')).toContain('这个 token 共用 scale 0.181');
    expect(html('fp8')).toContain('整个张量共用 scale 0.0513');
    expect(html('mxfp4')).toContain('32 个共用 scale 4<');
    expect(html('nvfp4')).toContain('16 个共用 scale 3.83');
    expect(html('nvfp4')).toContain('16 个共用 scale 0.188');
  });
  it('readouts: average bits, scale, the outlier, the mean error of the other 31 and how many became 0', () => {
    const read = (k: (typeof LB_KINDS)[number]) => {
      const h = html(k);
      return ['bits', 'scale', 'out', 'err', 'zeros'].map((key) => v(h, key));
    };
    expect(read('int8')).toEqual(['8', '0.181', '23', '0.0487', '2']);
    expect(read('fp8')).toEqual(['8', '0.0513', '23', '0.0115', '0']);
    expect(read('mxfp4')).toEqual(['4.25', '4', '24', '0.562', '26']);
    expect(read('nvfp4')).toEqual(['4.5', '3.83、0.188', '23', '0.297', '13']);
    expect(html('mxfp4')).toContain('23 → 24');
    expect(html('nvfp4')).toContain('23 → 23');
  });
  it('error bars are clipped at 1.05, the largest error 1.0 is 28 high, and value bars stay inside the board', () => {
    const h = html('mxfp4');
    const hs = [...h.matchAll(/class="lbp__err" x="[^"]+" y="[^"]+" width="[^"]+" height="([^"]+)"/g)].map((m) => Number(m[1]));
    expect(hs).toHaveLength(32);
    expect(Math.max(...hs)).toBeCloseTo(28, 6);
    const ys = [...h.matchAll(/class="lbp__bar[^"]*" x="[^"]+" y="([^"]+)"/g)].map((m) => Number(m[1]));
    expect(Math.min(...ys)).toBeGreaterThanOrEqual(8);
    // 截断：误差 2 画成 1.05 高，值 23 画在 2.3 处
    expect(lbErrH(2)).toBeCloseTo(1.05 * 28, 9);
    expect(lbY(23)).toBeCloseTo(LB.ZERO_Y - 2.3 * 17, 9);
    expect(lbY(-23)).toBeCloseTo(LB.ZERO_Y + 2.3 * 17, 9);
  });
  it('the screen-reader label names the format, the shared scale, the outlier and the error', () => {
    expect(html('nvfp4')).toContain('aria-label="NVFP4：16 个共用 scale 3.83 和 0.188；离群值 23 量化成 23，其余 31 个值的平均误差 0.297，13 个变成 0"');
  });
});
