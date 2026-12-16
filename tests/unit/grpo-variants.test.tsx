import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import GrpoVariantPanel from '../../src/components/viz/GrpoVariantPanel';
import { GRPO_TERMS, GRV_CHANGES, GRV_KINDS, GRV_TERMS, grvRows } from '../../src/lib/grpo-variants';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('grpo-variants data', () => {
  it('each variant changes exactly two of the five terms', () => {
    for (const k of GRV_KINDS) expect(Object.keys(GRV_CHANGES[k])).toHaveLength(2);
    expect(GRV_TERMS).toEqual(['base', 'std', 'agg', 'ratio', 'clip']);
  });
  it('which terms each variant changes: Dr. GRPO std and agg, DAPO and CISPO agg and clip, GSPO ratio and clip', () => {
    const changed = (k: (typeof GRV_KINDS)[number]) => grvRows(k).filter((r) => r.diff).map((r) => r.term);
    expect(changed('drgrpo')).toEqual(['std', 'agg']);
    expect(changed('dapo')).toEqual(['agg', 'clip']);
    expect(changed('gspo')).toEqual(['ratio', 'clip']);
    expect(changed('cispo')).toEqual(['agg', 'clip']);
    // 没有一种变体改基线：基线 r_i − mean(r) 四个面板都照抄
    for (const k of GRV_KINDS) expect(grvRows(k)[0]).toEqual({ term: 'base', text: GRPO_TERMS.base, diff: false });
  });
  it('DAPO raises only the upper clip bound to 1.28; DAPO and CISPO share the token-level aggregation', () => {
    expect(GRPO_TERMS.clip).toBe('[0.8, 1.2]');
    expect(GRV_CHANGES.dapo.clip).toBe('[0.8, 1.28]');
    expect(GRV_CHANGES.dapo.agg).toBe(GRV_CHANGES.cispo.agg);
  });
});

describe('GrpoVariantPanel', () => {
  it('Dr. GRPO: five rows in order, the std and aggregation rows marked, two differences', () => {
    const html = renderToStaticMarkup(<GrpoVariantPanel kind="drgrpo" />);
    expect(html).toContain('<div class="grv" data-grv="drgrpo">');
    expect(count(html, /class="grv__row/g)).toBe(5);
    expect(count(html, /class="grv__row grv__row--diff"/g)).toBe(2);
    expect(html).toContain('<li class="grv__row grv__row--diff" data-hl="std"><span class="grv__k">std</span><span class="grv__v">不除</span></li>');
    expect(html).toContain('<li class="grv__row grv__row--diff" data-hl="agg"><span class="grv__k">聚合</span><span class="grv__v">1/(G·L_max)</span></li>');
    expect(html).toContain('<li class="grv__row" data-hl="ratio"><span class="grv__k">比值</span><span class="grv__v">ρ_i,t token 级</span></li>');
    expect(html.indexOf('data-hl="base"')).toBeLessThan(html.indexOf('data-hl="clip"'));
    expect(html).toContain('和 GRPO 不同的 <b data-v="n">2</b> 项');
  });
  it('GSPO: the ratio becomes sequence-level and the clip acts on it; aggregation stays as in GRPO', () => {
    const html = renderToStaticMarkup(<GrpoVariantPanel kind="gspo" />);
    expect(html).toContain('<span class="grv__v">s_i 序列级</span>');
    expect(html).toContain('<span class="grv__v">clip(s_i)</span>');
    expect(html).toContain('<li class="grv__row" data-hl="agg"><span class="grv__k">聚合</span><span class="grv__v">1/(G·|o_i|)</span></li>');
  });
  it('CISPO: the clip moves onto a stop-gradient weight in front of log π', () => {
    const html = renderToStaticMarkup(<GrpoVariantPanel kind="cispo" />);
    expect(html).toContain('<li class="grv__row grv__row--diff" data-hl="clip"><span class="grv__k">clip</span><span class="grv__v">sg(clip ρ)</span></li>');
    expect(html).toContain('<li class="grv__row grv__row--diff" data-hl="agg"><span class="grv__k">聚合</span><span class="grv__v">1/Σ_j |o_j|</span></li>');
  });
});
