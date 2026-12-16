import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import AggWeightsExplorer, { AggBars } from '../../src/components/viz/AggWeightsExplorer';
import { AG, AG_H, agBase, agH, AGG_MODES, agSum, agTok, agW, aggWeights, tokenWeight } from '../../src/lib/loss-aggregation';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const LENS = [200, 400, 800, 1200, 1600, 2000];

describe('aggWeights', () => {
  it('at 400 and 1600 tokens: GRPO 1.25 / 0.31 per token and 0.5 each in total, DAPO 0.5 per token, Dr. GRPO 0.25', () => {
    const lens = [400, 1600];
    expect(aggWeights('seq', lens).token).toEqual([1 / 800, 1 / 3200]);
    expect(aggWeights('seq', lens).total).toEqual([0.5, 0.5]);
    expect(aggWeights('token', lens).token).toEqual([1 / 2000, 1 / 2000]);
    expect(aggWeights('token', lens).total.map(agSum)).toEqual(['0.20', '0.80']);
    expect(aggWeights('const', lens).token).toEqual([1 / 4000, 1 / 4000]);
    expect(aggWeights('const', lens).total.map(agSum)).toEqual(['0.10', '0.40']);
  });
  it('GRPO and DAPO hand out a total weight of 1; GRPO splits it evenly, DAPO by length', () => {
    for (const a of LENS)
      for (const b of LENS) {
        for (const m of ['seq', 'token'] as const) expect(aggWeights(m, [a, b]).total.reduce((x, y) => x + y)).toBeCloseTo(1, 12);
        expect(aggWeights('seq', [a, b]).total).toEqual([0.5, 0.5]);
        expect(aggWeights('token', [a, b]).total[1] / aggWeights('token', [a, b]).total[0]).toBeCloseTo(b / a, 12);
      }
  });
  it('Dr. GRPO keeps the same per-token weight whatever the lengths, and never hands out more than 1', () => {
    for (const a of LENS)
      for (const b of LENS) {
        const w = aggWeights('const', [a, b]);
        expect(w.token).toEqual([1 / 4000, 1 / 4000]);
        expect(w.total[0] + w.total[1]).toBeLessThanOrEqual(1);
      }
    // 两条回答都写满 L_max 时，三种方式完全相同
    for (const m of AGG_MODES) expect(tokenWeight(m, 2000, [2000, 2000])).toBe(1 / 4000);
  });
  it('formats per-token weights in units of 10⁻³ with two decimals', () => {
    expect(agTok(1 / 3200)).toBe('0.31');
    expect(agTok(1 / 800)).toBe('1.25');
    expect(agSum(0.5)).toBe('0.50');
  });
});

describe('geometry', () => {
  it('width follows the length, height follows the per-token weight, and the three rows fit the board', () => {
    expect([agW(200), agW(1000), agW(2000)]).toEqual([11.2, 56, 112]);
    expect([agH(1 / 400), agH(1 / 4000)]).toEqual([44, 4.4]);
    expect(() => agH(1 / 300)).toThrow('outside');
    expect([agBase(0), agBase(1), agBase(2)]).toEqual([66, 122, 178]);
    expect(AG_H).toBe(182);
    expect(AG.X_NEG + AG.MAX_W).toBeLessThanOrEqual(AG.W);
    // 最高的矩形（200 个 token 的 GRPO）不会顶到上一行
    expect(agBase(1) - agH(1 / 400)).toBeGreaterThan(agBase(0));
  });
});

describe('AggBars', () => {
  it('400 and 1600 tokens: three rows of two bars and the readouts', () => {
    const html = renderToStaticMarkup(<AggBars pos={400} neg={1600} />);
    expect(html).toContain('data-lens="400,1600"');
    expect(count(html, /class="agx__bar agx__bar--pos"/g)).toBe(3);
    expect(count(html, /class="agx__bar agx__bar--neg"/g)).toBe(3);
    expect(html).toContain('<g class="agx__mode" data-agx="seq" data-hl="seq">');
    expect(html).toContain(`<rect class="agx__bar agx__bar--pos" x="74" y="${66 - 22}" width="22.4" height="22"></rect>`);
    expect(html).toContain(`<rect class="agx__bar agx__bar--neg" x="198" y="${66 - 5.5}" width="89.6" height="5.5"></rect>`);
    expect([read(html, 'seq-tok-pos'), read(html, 'seq-tok-neg'), read(html, 'seq-sum-pos'), read(html, 'seq-sum-neg')]).toEqual(['1.25', '0.31', '0.50', '0.50']);
    expect([read(html, 'token-tok-pos'), read(html, 'token-sum-pos'), read(html, 'token-sum-neg')]).toEqual(['0.50', '0.20', '0.80']);
    expect([read(html, 'const-tok-neg'), read(html, 'const-sum-pos'), read(html, 'const-sum-neg')]).toEqual(['0.25', '0.10', '0.40']);
    expect(count(html, /class="agx__row" data-agx="(seq|token|const)" data-hl=/g)).toBe(3);
  });
  it('both answers at 2000 tokens: every bar is the same', () => {
    const html = renderToStaticMarkup(<AggBars pos={2000} neg={2000} />);
    for (const m of AGG_MODES) expect(read(html, `${m}-tok-pos`)).toBe('0.25');
    expect(count(html, /height="4.4"/g)).toBe(6);
  });
});

describe('AggWeightsExplorer', () => {
  it('starts at 400 and 1600 tokens with two sliders', () => {
    const html = renderToStaticMarkup(<AggWeightsExplorer />);
    expect(html).toContain('data-lens="400,1600"');
    expect(count(html, /type="range"/g)).toBe(2);
    expect(html).toContain('aria-valuetext="400"');
    expect(html).toContain('aria-valuetext="1600"');
  });
});
