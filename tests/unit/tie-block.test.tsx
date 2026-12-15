import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import TieBlock from '../../src/components/viz/TieBlock';
import { TB, barSegments } from '../../src/lib/tie-block';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('barSegments', () => {
  it('splits the bar in proportion to the parameters and fills it exactly', () => {
    for (const kind of ['untied', 'tied'] as const) {
      const segs = barSegments(kind);
      const last = segs[segs.length - 1];
      expect(last.x + last.w).toBeCloseTo(TB.BAR_X1, 1);
      for (let i = 1; i < segs.length; i++) expect(segs[i].x).toBeCloseTo(segs[i - 1].x + segs[i - 1].w, 1);
    }
    expect(barSegments('untied').map((s) => s.key)).toEqual(['we', 'wu', 'layers']);
    expect(barSegments('tied').map((s) => s.key)).toEqual(['we', 'layers']);
    // 不共享时 W_E、W_U 一样大
    const [we, wu] = barSegments('untied');
    expect(we.w).toBe(wu.w);
  });
});

describe('TieBlock', () => {
  it('untied: two separate matrices, 14.98 亿 parameters, 35.1% of them in the two matrices', () => {
    const out = renderToStaticMarkup(<TieBlock kind="untied" />);
    expect(out).toContain('<div class="tbk" data-tbk="untied">');
    expect(out).toContain('>W_U（d×V）</text>');
    expect(out).not.toContain('tbk__tie');
    expect(count(out, /data-hl="emb"/g)).toBe(4);
    expect(out).toContain('总参数 <b data-v="total">14.98 亿</b> · W_E、W_U 共占 <b data-v="share">35.1%</b>');
  });
  it('tied: the output matrix is W_Eᵀ drawn dashed, 12.36 亿 parameters, 21.3% in the embedding', () => {
    const out = renderToStaticMarkup(<TieBlock kind="tied" />);
    expect(out).toContain('>W_Eᵀ（d×V）</text>');
    expect(count(out, /stroke-dasharray="4 3"/g)).toBe(1);
    expect(out).toContain('class="tbk__tie"');
    expect(count(out, /data-hl="emb"/g)).toBe(3);
    expect(out).toContain('总参数 <b data-v="total">12.36 亿</b> · W_E 占 <b data-v="share">21.3%</b>');
  });
});
