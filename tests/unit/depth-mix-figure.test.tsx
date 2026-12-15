import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import DepthMix from '../../src/components/viz/DepthMix';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('DepthMix', () => {
  it('standard residual: 21 cells of weight 1, 15 future layers masked, rows sum to 1…6, no link key', () => {
    const out = renderToStaticMarkup(<DepthMix kind="residual" />);
    expect(out).toContain('<div class="dm" data-dm="residual">');
    expect(count(out, /data-w="1"/g)).toBe(21);
    expect(count(out, /viz-heat__cell--masked/g)).toBe(15);
    expect(out).not.toContain('data-hl=');
    expect(out).toContain('每行之和 <b data-v="rows">1 2 3 4 5 6</b>');
  });
  it('mHC: two 4×4 mixing matrices linked to the Sinkhorn lines, doubly stochastic, σ₂ 0.80 → 0.26', () => {
    const out = renderToStaticMarkup(<DepthMix kind="mhc" />);
    expect(count(out, /class="viz-heat__cell" data-i/g)).toBe(32);
    expect(count(out, /data-hl="ds"/g)).toBe(32);
    expect(out).toContain('>一层的 H_res</text>');
    expect(out).toContain('行和、列和 <b data-v="sums">都是 1</b> · σ₂ <b data-v="s1">0.80</b> → 连乘后 <b data-v="s6">0.26</b>');
  });
  it('AttnRes: 21 softmax weights linked to the softmax line, every row sums to 1', () => {
    const out = renderToStaticMarkup(<DepthMix kind="attnres" />);
    expect(count(out, /data-hl="depth"/g)).toBe(21);
    expect(count(out, /viz-heat__cell--masked/g)).toBe(15);
    expect(out).toContain('每行之和 <b data-v="rows">都是 1</b>');
  });
});
