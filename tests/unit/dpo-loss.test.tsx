import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import DpoLossPanel from '../../src/components/viz/DpoLossPanel';
import { DLP_KINDS, DLP_SPEC, dlpLoss, dlpPath, dlX, dlY } from '../../src/lib/dpo-loss';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('dlpLoss', () => {
  it('at m = 0: DPO log 2, IPO 1/(2τ)² = 4, KTO 0.5 for both, SimPO log(1 + e^γ)', () => {
    expect(dlpLoss('dpo', 0)).toBeCloseTo(Math.log(2), 12);
    expect(dlpLoss('ipo', 0)).toBeCloseTo(4, 12);
    expect(dlpLoss('kto', 0)).toBeCloseTo(0.5, 12);
    expect(dlpLoss('kto', 0, true)).toBeCloseTo(0.5, 12);
    expect(dlpLoss('simpo', 0)).toBeCloseTo(Math.log(1 + Math.E), 12);
  });
  it('DPO keeps falling as the margin grows, IPO turns back up past its target, SimPO is DPO shifted by γ', () => {
    for (let m = -3; m < 4; m += 0.5) expect(dlpLoss('dpo', m + 0.5)).toBeLessThan(dlpLoss('dpo', m));
    expect(dlpLoss('ipo', 2)).toBeCloseTo(0, 12);
    expect(dlpLoss('ipo', 3)).toBeGreaterThan(dlpLoss('ipo', 2.5));
    for (const m of [-2, 0, 1.5, 3]) expect(dlpLoss('simpo', m)).toBeCloseTo(dlpLoss('dpo', m - 1), 12);
    // KTO 的两条线关于 m = 0 对称，加起来是 1：有上界，m 越大越饱和
    for (const m of [-2, 0.5, 3]) expect(dlpLoss('kto', m) + dlpLoss('kto', m, true)).toBeCloseTo(1, 12);
    expect(dlpLoss('dpo', -1000)).toBeCloseTo(1000, 6); // 不溢出：直接写 log(1 + eˣ) 会得到 Infinity
  });
  it('only SimPO drops the reference and averages over length; IPO and SimPO have a target line', () => {
    expect(DLP_KINDS.filter((k) => !DLP_SPEC[k].ref)).toEqual(['simpo']);
    expect(DLP_KINDS.filter((k) => DLP_SPEC[k].len)).toEqual(['simpo']);
    expect(DLP_SPEC.ipo.target).toEqual({ m: 2, label: '目标 2' });
    expect(DLP_SPEC.simpo.target).toEqual({ m: 1, label: 'γ = 1' });
  });
});

describe('geometry', () => {
  it('maps m ∈ [−3, 4] and loss ∈ [0, 4.5] onto the panel; IPO starts where it crosses the top', () => {
    expect([dlX(-3), dlX(0), dlX(2), dlX(4)]).toEqual([18, 67.71, 100.86, 134]);
    expect([dlY(4.5), dlY(0)]).toEqual([12, 96]);
    expect(() => dlY(4.6)).toThrow('outside');
    expect(dlpPath('dpo')).toMatch(/^M18,39\.09 L/);
    expect(dlpPath('dpo').endsWith('L134,95.66')).toBe(true);
    expect(dlpPath('ipo')).toMatch(/^M65\.7,12 L66\.06,13\.68 L67\.71,21\.33 L/); // 第二个点是 m = −0.1
    expect(dlpPath('ipo').endsWith('L134,21.33')).toBe(true);
    expect(dlpPath('simpo')).toMatch(/^M18,20\.99 L/);
  });
});

describe('DpoLossPanel', () => {
  it('DPO: one curve, no DPO baseline, no target, starts at log 2, keeps the reference and sums', () => {
    const html = renderToStaticMarkup(<DpoLossPanel kind="dpo" />);
    expect(html).toContain('data-dlp="dpo"');
    expect(count(html, /class="dlp__curve/g)).toBe(1);
    expect(count(html, /class="dlp__base"/g)).toBe(0);
    expect(count(html, /class="dlp__target"/g)).toBe(0);
    expect(html).toContain(`cx="${dlX(0)}" cy="${dlY(Math.log(2))}"`);
    expect(html).toContain('data-v="zero">0.69<');
    expect(html).toContain('<span class="dlp__tag" data-hl="ref">要 π_ref</span>');
    expect(html).toContain('<span class="dlp__tag" data-hl="len">序列求和</span>');
  });
  it('IPO: the DPO baseline, a target line at 2 and a loss of 4 at m = 0', () => {
    const html = renderToStaticMarkup(<DpoLossPanel kind="ipo" />);
    expect(count(html, /class="dlp__base"/g)).toBe(1);
    expect(html).toContain(`<line class="dlp__target" x1="${dlX(2)}"`);
    expect(html).toContain('>目标 2<');
    expect(html).toContain('data-v="zero">4.00<');
  });
  it('KTO: two curves (good and bad answers) in the margin group, 0.50 at m = 0', () => {
    const html = renderToStaticMarkup(<DpoLossPanel kind="kto" />);
    expect(count(html, /class="dlp__curve( dlp__curve--bad)?"/g)).toBe(2);
    expect(count(html, /class="dlp__curve dlp__curve--bad"/g)).toBe(1);
    expect(html).toContain('<g class="dlp__loss" data-hl="margin">');
    expect(html).toContain('data-v="zero">0.50<');
  });
  it('SimPO: no reference, length-averaged, γ line at 1 and 1.31 at m = 0; the two differences are marked', () => {
    const html = renderToStaticMarkup(<DpoLossPanel kind="simpo" />);
    expect(html).toContain('<span class="dlp__tag dlp__tag--diff" data-hl="ref">不要 π_ref</span>');
    expect(html).toContain('<span class="dlp__tag dlp__tag--diff" data-hl="len">按长度平均</span>');
    expect(html).toContain(`<line class="dlp__target" x1="${dlX(1)}"`);
    expect(html).toContain('data-v="zero">1.31<');
  });
});
