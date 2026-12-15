import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import HeadShare from '../../src/components/viz/HeadShare';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('HeadShare', () => {
  it('draws query heads, grouped K/V blocks, links and the cache bar for GQA', () => {
    const out = renderToStaticMarkup(<HeadShare name="GQA" heads={8} kv={2} cache={4} max={16} ratio="1/4" />);
    expect(out).toContain('aria-label="GQA：8 个 query head，2 组 K/V"');
    expect(count(out, /<circle class="viz-head viz-tone-accent"/g)).toBe(8);
    expect(count(out, /class="viz-block viz-tone-warn hs__kv" data-hl="kv"/g)).toBe(2);
    expect(count(out, /<g class="viz-arrow viz-tone-muted" data-hl="expand">/g)).toBe(8);
    expect(out).toContain('style="width:25%"');
    expect(out).toContain('<div class="hs__val mono">4·d<sub>h</sub><span class="hs__ratio">（1/4）</span></div>');
  });
  it('draws MLA as a latent bar plus one RoPE key, with dashed links outside the expand highlight', () => {
    const out = renderToStaticMarkup(<HeadShare name="MLA" heads={8} kv="latent" cache={4.5} max={16} />);
    expect(out).toContain('aria-label="MLA：8 个 query head，共享一个低秩 latent"');
    expect(count(out, /hs__latent/g)).toBe(1);
    expect(count(out, /hs__kv/g)).toBe(1);
    expect(count(out, /stroke-dasharray="3 2"/g)).toBe(8);
    expect(out).not.toContain('data-hl="expand"');
    expect(out).toContain('hs__fill hs__fill--latent');
  });
  it('rejects a cache larger than the scale', () => {
    expect(() => renderToStaticMarkup(<HeadShare name="X" heads={8} kv={8} cache={20} max={16} />)).toThrow(
      'HeadShare "X": need 0 <= cache <= max and max > 0',
    );
  });
});
