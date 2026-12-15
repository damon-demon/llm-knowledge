import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RopeClocks from '../../src/components/viz/RopeClocks';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('RopeClocks', () => {
  it('draws one dial per pair with a q hand and a k hand', () => {
    const out = renderToStaticMarkup(<RopeClocks m={6} n={2} />);
    expect(out).toContain('aria-label="RoPE：query 在位置 6、key 在位置 2，4 对维度各按自己的频率旋转"');
    expect(count(out, /class="ropec__dial"/g)).toBe(4);
    expect(count(out, /<g class="viz-arrow viz-tone-accent" data-hl="rot">/g)).toBe(4);
    expect(count(out, /<g class="viz-arrow viz-tone-warn" data-hl="rot">/g)).toBe(4);
    expect(count(out, /data-hl="freq"/g)).toBe(4);
    expect(out).toContain('θ₀ = 1');
    expect(out).toContain('θ₃ = 0.001');
    expect(out).toContain('λ ≈ 6.3');
    expect(out).toContain('λ ≈ 6283');
  });
  it('turns pair i by m·θ_i for q and n·θ_i for k', () => {
    const out = renderToStaticMarkup(<RopeClocks m={6} n={2} />);
    expect(out).toContain('class="ropec__hand ropec__hand--q" data-angle="6"');
    expect(out).toContain('class="ropec__hand ropec__hand--k" data-angle="2"');
    expect(out).toContain('class="ropec__hand ropec__hand--q" data-angle="0.6"');
    expect(out).toContain('class="ropec__hand ropec__hand--q" data-angle="0.006"');
  });
  it('reports q·k = Σ cos((m − n)θ_i), which only depends on m − n', () => {
    const a = renderToStaticMarkup(<RopeClocks m={6} n={2} />);
    const b = renderToStaticMarkup(<RopeClocks m={30} n={26} />);
    const expected = [1, 0.1, 0.01, 0.001].reduce((s, t) => s + Math.cos(4 * t), 0).toFixed(3);
    expect(a).toContain(`q·k = <b>${expected}</b>`);
    expect(b).toContain(`q·k = <b>${expected}</b>`);
    expect(a).toContain('m − n = 4');
    expect(renderToStaticMarkup(<RopeClocks m={5} n={5} />)).toContain('q·k = <b>4.000</b>');
  });
});
