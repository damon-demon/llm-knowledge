import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ResidualStream from '../../src/components/viz/ResidualStream';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('ResidualStream', () => {
  const out = renderToStaticMarkup(<ResidualStream />);
  it('draws four sublayers that read through a norm and write back with ⊕, plus a dashed logit lens', () => {
    expect(out).toContain('<figure class="rsf"');
    expect(count(out, /<g class="rsf__sub">/g)).toBe(4);
    expect(count(out, /<g class="rsf__read">/g)).toBe(4);
    expect(count(out, /class="viz-block viz-tone-muted rsf__ln"/g)).toBe(4);
    expect(count(out, /<g class="rsf__add">/g)).toBe(4);
    expect(out).toMatch(/>Attn 1<\/text>[\s\S]*>FFN 1<\/text>[\s\S]*>Attn L<\/text>[\s\S]*>FFN L<\/text>/);
    expect(count(out, /class="rsf__rw"/g)).toBe(2);
    expect(out).toContain('<g class="rsf__lens">');
    // logit lens 的箭头和方块是虚线，图里别的都不是
    expect(count(out, /stroke-dasharray/g)).toBe(2);
    expect(out).toContain('>logit lens</text>');
  });
  it('plots 65 path-length bars and the weighted line, with the readings', () => {
    expect(count(out, /class="rsf__bar"/g)).toBe(65);
    expect(count(out, /class="rsf__grad"/g)).toBe(1);
    expect(out).toContain('最常见的长度 <b data-v="peak">32</b>（28–36 占 <b data-v="mid">74.0%</b>）');
    expect(out).toContain('按梯度加权后 <b data-v="grad">21</b>（14–28 占 <b data-v="short">95.3%</b>）');
  });
});
