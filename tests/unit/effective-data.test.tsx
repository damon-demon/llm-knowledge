import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import EffectiveDataExplorer, { EffectiveDataPlot } from '../../src/components/viz/EffectiveDataExplorer';
import {
  EDX,
  EDX_EPOCH_INIT,
  EDX_EPOCHS,
  EDX_RSTAR_INIT,
  EDX_RSTARS,
  edCeiling,
  edEffective,
  edFmtValue,
  edMarginal,
  edReadouts,
  edRepeats,
  edxCurve,
  edxX,
  edxY,
} from '../../src/lib/effective-data';

const render = (epochs: number, rStar: number) => renderToStaticMarkup(<EffectiveDataPlot epochs={epochs} rStar={rStar} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['rep', 'raw', 'eff', 'ratio', 'marg', 'cap'].map((k) => v(html, k));
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);
const ALL = EDX_EPOCHS.flatMap((e) => EDX_RSTARS.map((s) => [e, s] as const));
/** 附录 A 的拟合值 */
const RD_STAR = 15.387756;

describe('effective data', () => {
  it('R_D counts the repeats after the first pass: one epoch is R_D = 0', () => {
    expect(edRepeats(1)).toBe(0);
    expect(edRepeats(4)).toBe(3);
    expect(edRepeats(64)).toBe(63);
    expect(() => edRepeats(0.5)).toThrow('epochs = 0.5');
  });

  it('D′/U_D = 1 + R_D*·(1 − e^(−R_D/R_D*)): 1 at one epoch, close to 1 + R_D for few repeats, below the ceiling 1 + R_D*', () => {
    expect(edEffective(0, RD_STAR)).toBe(1);
    expect(edEffective(0.01, RD_STAR)).toBeCloseTo(1.01, 5);
    // R_D = R_D* 时重复的 token 平均值 1 − 1/e 个新 token
    expect(edEffective(RD_STAR, RD_STAR)).toBeCloseTo(1 + RD_STAR * (1 - Math.exp(-1)), 12);
    for (const s of EDX_RSTARS) {
      let prev = 0;
      for (const e of EDX_EPOCHS) {
        const d = edEffective(e - 1, s);
        expect(d).toBeGreaterThan(prev);
        expect(d).toBeLessThanOrEqual(e);
        expect(d).toBeLessThan(edCeiling(s));
        prev = d;
      }
    }
    expect(edCeiling(RD_STAR)).toBeCloseTo(16.387756, 12);
    // 用附录 A 的 R_D*：4、16、40 遍时有效数据是原始 token 的 93.1%、66.1%、37.9%
    expect(edEffective(3, RD_STAR) / 4).toBeCloseTo(0.931, 3);
    expect(edEffective(15, RD_STAR) / 16).toBeCloseTo(0.661, 3);
    expect(edEffective(39, RD_STAR) / 40).toBeCloseTo(0.379, 3);
    expect(() => edEffective(-1, RD_STAR)).toThrow('R_D = -1');
    expect(() => edEffective(1, 0)).toThrow('R_D* = 0');
  });

  it('the value of a token in the last pass is the slope e^(−R_D/R_D*); it halves at R_D*·ln 2, not at R_D*', () => {
    for (const rD of [0, 3, 15, 63]) {
      const h = 1e-6;
      const slope = (edEffective(rD + h, RD_STAR) - edEffective(rD, RD_STAR)) / h;
      expect(edMarginal(rD, RD_STAR)).toBeCloseTo(slope, 5);
    }
    expect(edMarginal(0, RD_STAR)).toBe(1);
    expect(edMarginal(RD_STAR * Math.LN2, RD_STAR)).toBeCloseTo(0.5, 12);
    expect(edMarginal(RD_STAR, RD_STAR)).toBeCloseTo(Math.exp(-1), 12);
    expect(edMarginal(39, RD_STAR)).toBeCloseTo(0.079, 3);
    expect(() => edMarginal(-0.5, RD_STAR)).toThrow('R_D = -0.5');
    expect(() => edCeiling(-2)).toThrow('R_D* = -2');
  });

  it('the worked examples on the page, to the digits it prints (the same numbers as data_constrained_scaling.py)', () => {
    expect([RD_STAR.toFixed(2), RD_STAR.toFixed(3)]).toEqual(['15.39', '15.388']);
    // 4 个 epoch：e^(−3/R_D*)、R_D*·(1 − e^(−3/R_D*))、U_D = 100B 时的 D′ 和它占原始 token 的比例
    expect(edMarginal(3, RD_STAR).toFixed(3)).toBe('0.823');
    expect((RD_STAR * (1 - edMarginal(3, RD_STAR))).toFixed(3)).toBe('2.726');
    expect([(100 * edEffective(3, RD_STAR)).toFixed(1), ((100 * edEffective(3, RD_STAR)) / 4).toFixed(1)]).toEqual(['372.6', '93.1']);
    // 16 个 epoch
    expect([edMarginal(15, RD_STAR).toFixed(3), (RD_STAR * (1 - edMarginal(15, RD_STAR))).toFixed(3)]).toEqual(['0.377', '9.582']);
    expect([(100 * edEffective(15, RD_STAR)).toFixed(0), ((100 * edEffective(15, RD_STAR)) / 16).toFixed(1)]).toEqual(['1058', '66.1']);
    // 降到一半的 R_D、R_D = R_D* 时的 1/e 和 1 − 1/e、U_D = 100B 时的上限
    expect((RD_STAR * Math.LN2).toFixed(1)).toBe('10.7');
    expect([edMarginal(RD_STAR, RD_STAR).toFixed(2), ((edEffective(RD_STAR, RD_STAR) - 1) / RD_STAR).toFixed(2)]).toEqual(['0.37', '0.63']);
    expect((100 * edCeiling(RD_STAR)).toFixed(0)).toBe('1639');
    // loss 里数据的一项 B/D′^β：4 个 epoch 时 D′ 少 6.9%，β ≈ 0.35 时这一项大 2.5%
    const short = 1 - edEffective(3, RD_STAR) / 4;
    expect([(100 * short).toFixed(1), (100 * ((1 - short) ** -0.35 - 1)).toFixed(1)]).toEqual(['6.9', '2.5']);
  });
});

describe('the readouts', () => {
  it('three decimals down to 0.001, smaller values as a power of ten', () => {
    expect(edFmtValue(1)).toBe('1.000');
    expect(edFmtValue(0.0012)).toBe('0.001');
    expect(edFmtValue(0.001)).toBe('0.001');
    expect(edFmtValue(0.00099)).toBe('9.90×10⁻⁴');
    expect(() => edFmtValue(1.5)).toThrow('value 1.5');
    expect(edFmtValue(3.37e-6)).toBe('3.37×10⁻⁶');
    expect(() => edFmtValue(0)).toThrow('value 0');
  });

  it('at the start, at the corners and at 16 epochs', () => {
    expect(readouts(render(4, 15.4))).toEqual(['3', '4', '3.73', '93.1%', '0.823', '16.4']);
    expect(readouts(render(1, 5))).toEqual(['0', '1', '1.00', '100.0%', '1.000', '6.0']);
    expect(readouts(render(64, 5))).toEqual(['63', '64', '6.00', '9.4%', '3.37×10⁻⁶', '6.0']);
    expect(readouts(render(64, 30))).toEqual(['63', '64', '27.33', '42.7%', '0.122', '31.0']);
    expect(readouts(render(16, 15.4))).toEqual(['15', '16', '10.59', '66.2%', '0.378', '16.4']);
    expect(edReadouts(16, 15.4)).toEqual({ rep: '15', raw: '16', eff: '10.59', ratio: '66.2%', marg: '0.378', cap: '16.4' });
  });
});

describe('the plot', () => {
  it('both axes are log₂ from 1 to 64', () => {
    expect(edxX(1)).toBe(EDX.X0);
    expect(edxX(64)).toBe(EDX.X1);
    expect(edxX(8)).toBe((EDX.X0 + EDX.X1) / 2);
    expect(edxY(1)).toBe(EDX.TOP + EDX.PH);
    expect(edxY(64)).toBe(EDX.TOP);
    expect(() => edxX(0.5)).toThrow('epochs = 0.5');
    expect(() => edxY(65)).toThrow('65 U_D');
  });

  it('the curve has 121 points from (1, 1) to 64 epochs and stays under the diagonal, with hit paths on top of both lines', () => {
    for (const s of EDX_RSTARS) {
      const pts = edxCurve(s)
        .split(' ')
        .map((p) => p.slice(1).split(',').map(Number));
      expect(pts).toHaveLength(121);
      expect(pts[0]).toEqual([edxX(1), edxY(1)]);
      expect(pts[120]).toEqual([edxX(64), edxY(edEffective(63, s))]);
      for (const [x, y] of pts) expect(y).toBeGreaterThanOrEqual(EDX.TOP + EDX.PH - ((x - EDX.X0) / (EDX.X1 - EDX.X0)) * EDX.PH - 0.01);
    }
    const html = render(4, 15.4);
    expect(html).toContain(`<g class="edx__curve" data-hl="eff"><path class="edx__eff-line" d="${edxCurve(15.4)}"></path><path class="edx__hit" d="${edxCurve(15.4)}"></path></g>`);
    expect(html).toContain(`<g class="edx__diag" data-hl="raw"><path class="edx__raw-line" d="M${edxX(1)},${edxY(1)} L${edxX(64)},${edxY(64)}"></path><path class="edx__hit"`);
    expect(html).not.toContain('<!--');
  });

  it('the dots sit at the chosen epochs on the diagonal and on the curve, the dashed line at 1 + R_D*, the guide at the epochs', () => {
    for (const [e, s] of ALL) {
      const html = render(e, s);
      expect(html).toContain(`<circle class="edx__dot edx__dot--raw" cx="${edxX(e)}" cy="${edxY(e)}" r="3" data-hl="raw"></circle>`);
      expect(html).toContain(`<circle class="edx__dot edx__dot--eff" cx="${edxX(e)}" cy="${edxY(edEffective(e - 1, s))}" r="3.5" data-hl="eff"></circle>`);
      expect(html).toContain(`<line class="edx__cap" x1="${EDX.X0}" y1="${edxY(1 + s)}" x2="${EDX.X1}" y2="${edxY(1 + s)}"></line>`);
      expect(html).toContain(`<line class="edx__guide" x1="${edxX(e)}" y1="${EDX.TOP}" x2="${edxX(e)}" y2="${EDX.TOP + EDX.PH}"></line>`);
      // 两个点在最后画，压在透明的粗线上面
      expect(html.lastIndexOf('edx__hit')).toBeLessThan(html.indexOf('edx__dot--raw'));
      expect(html.indexOf('edx__dot--raw')).toBeLessThan(html.indexOf('edx__dot--eff'));
    }
  });

  it('the legends, the ticks and the label say what is drawn', () => {
    const html = render(4, 15.4);
    for (const t of ['原始 token（全当新数据）', '有效数据 D′', '上限 (1 + R_D*)·U_D', '横轴 epoch 数，纵轴 token 数 ÷ U_D']) expect(html).toContain(t);
    for (const t of [1, 2, 4, 8, 16, 32, 64]) expect(count(html, new RegExp(`class="edx__tick"[^>]*>${t}</text>`, 'g'))).toBe(2);
    expect(html).toContain('aria-label="训 4 遍、R_D* = 15.4：原始 token 是 4 倍 U_D，有效数据 3.73 倍 U_D（原始的 93.1%），最后一遍的 token 值 0.823 个新 token"');
    expect(html).toContain('最后一遍里一个 token 值 e<sup>−R_D/R_D*</sup> = <b data-v="marg">0.823</b> 个新 token');
    expect(html).toContain('重复的次数 R_D = epoch 数 − 1：<b data-v="rep">3</b>');
  });

  it('the readouts light with their marks: raw, eff, cap and marg', () => {
    const html = render(4, 15.4);
    expect(count(html, /data-hl="raw"/g)).toBe(4);
    expect(count(html, /data-hl="eff"/g)).toBe(4);
    expect(count(html, /data-hl="cap"/g)).toBe(3);
    expect(count(html, /data-hl="marg"/g)).toBe(1);
    expect(count(html, /data-hl="/g)).toBe(12);
    expect(html).toMatch(/<p class="edx__row" data-hl="raw">原始 token 数 D：<b data-v="raw">4<\/b> 倍 U_D<\/p>/);
    expect(html).toMatch(/<p class="edx__row" data-hl="eff">有效数据量 D′：<b data-v="eff">3.73<\/b> 倍 U_D，是原始的 <b data-v="ratio">93.1%<\/b><\/p>/);
    expect(html).toMatch(/<p class="edx__row" data-hl="cap">重复无穷多遍的上限：<b data-v="cap">16.4<\/b> 倍 U_D<\/p>/);
  });

  it('every mark stays inside the plot, and the legends and the axis title fit', () => {
    for (const [e, s] of ALL) {
      for (const y of [edxY(e), edxY(edEffective(e - 1, s)), edxY(1 + s)]) {
        expect(y).toBeGreaterThanOrEqual(EDX.TOP);
        expect(y).toBeLessThanOrEqual(EDX.TOP + EDX.PH);
      }
    }
    expect(22 + textW('原始 token（全当新数据）')).toBeLessThan(176);
    expect(194 + textW('有效数据 D′')).toBeLessThan(EDX.W - 4);
    expect(22 + textW('上限 (1 + R_D*)·U_D')).toBeLessThan(EDX.W - 4);
    expect(EDX.X1 - textW('横轴 epoch 数，纵轴 token 数 ÷ U_D') * 0.9).toBeGreaterThan(EDX.X0);
    expect(EDX.TOP + EDX.PH + 25).toBeLessThan(EDX.H);
  });

  it('the explorable starts at 4 epochs and R_D* = 15.4, with sliders for both and a note that says 示意', () => {
    expect(EDX_EPOCHS[EDX_EPOCH_INIT]).toBe(4);
    expect(EDX_RSTARS[EDX_RSTAR_INIT]).toBe(15.4);
    expect(EDX_EPOCHS).toEqual([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]);
    expect(EDX_RSTARS).toEqual([5, 10, 15.4, 20, 30]);
    const html = renderToStaticMarkup(<EffectiveDataExplorer />);
    expect(html).toContain('data-epochs="4" data-rstar="15.4"');
    expect(html).toContain('epoch 数（同一份数据训几遍）');
    expect(html).toContain('R_D*（重复的价值衰减得多慢）');
    expect(html).toContain('初值 R_D* = 15.4 是论文的拟合值。示意：');
  });
});
