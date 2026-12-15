import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import QkNormExplorer, { QkNormBars } from '../../src/components/viz/QkNormExplorer';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('QkNormBars', () => {
  it('draws 8 bars for standard attention and 8 linked bars for QK-norm', () => {
    const out = renderToStaticMarkup(<QkNormBars normProduct={128} />);
    expect(out).toContain('aria-label="‖q‖·‖k‖ = 128 时，标准 attention 和 QK-norm 对 8 个 key 的权重"');
    expect(count(out, /class="qkx__bar"/g)).toBe(16);
    expect(count(out, /data-hl="norm"/g)).toBe(8);
    expect(out).toContain('<g class="qkx__row qkx__row--norm">');
    expect(out).toContain('>cos θ</text>');
  });
  it('reports entropy, max weight and max logit for both rows', () => {
    const out = renderToStaticMarkup(<QkNormBars normProduct={128} />);
    expect(out).toContain('标准：熵 <b data-v="h">0.629</b> nat · 最大权重 <b data-v="max">0.825</b> · 最大 logit <b data-v="logit">4.80</b>');
    expect(out).toContain('QK-norm：熵 <b data-v="h">1.406</b> nat · 最大权重 <b data-v="max">0.533</b> · 最大 logit <b data-v="logit">2.40</b>（上限 √d = 8）');
  });
});

describe('QkNormExplorer', () => {
  it('starts at ‖q‖·‖k‖ = 64, where both rows are the same', () => {
    const out = renderToStaticMarkup(<QkNormExplorer />);
    expect(out).toContain('<div class="qkx" data-np="64">');
    expect(out).toContain('aria-valuetext="64"');
    expect(count(out, /熵 <b data-v="h">1.406<\/b>/g)).toBe(2);
  });
});
