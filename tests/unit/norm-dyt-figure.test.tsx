import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import NormDytExplorer, { NormDytBars } from '../../src/components/viz/NormDytExplorer';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('NormDytBars', () => {
  it('draws 4 rows of 8 bars, linked to the mean, rms and tanh lines of the code', () => {
    const out = renderToStaticMarkup(<NormDytBars outlier={6} alpha={1} />);
    expect(out).toContain('aria-label="离群值为 6、α = 1.0 时，同一个 8 维向量经过 LayerNorm、RMSNorm 和 DyT 的输出"');
    expect(count(out, /class="ndx__bar( ndx__bar--out)?"/g)).toBe(32);
    expect(count(out, /class="ndx__bar ndx__bar--out"/g)).toBe(4);
    // μ 线 + LayerNorm 的 8 根柱子；RMS 线 + RMSNorm 的 8 根；DyT 的 8 根
    expect(count(out, /data-hl="mean"/g)).toBe(9);
    expect(count(out, /data-hl="rms"/g)).toBe(9);
    expect(count(out, /data-hl="tanh"/g)).toBe(8);
    expect(out).toContain('<g class="ndx__stat ndx__stat--mean" data-hl="mean">');
    expect(out).toContain('<g class="ndx__row ndx__row--x">');
  });
  it('writes the clipped outlier above its input bar only when it is off the scale', () => {
    expect(renderToStaticMarkup(<NormDytBars outlier={6} alpha={1} />)).toContain('class="ndx__clip"');
    expect(renderToStaticMarkup(<NormDytBars outlier={3} alpha={1} />)).not.toContain('class="ndx__clip"');
  });
  it('reports the statistics, what 0.9 becomes and what the outlier becomes', () => {
    const out = renderToStaticMarkup(<NormDytBars outlier={6} alpha={1} />);
    expect(out).toContain('LayerNorm：μ = <b data-v="mean">0.80</b> · σ = <b data-v="sigma">2.03</b> · 0.9 → <b data-v="probe">0.05</b> · 离群值 → <b data-v="out">2.56</b>');
    expect(out).toContain('RMSNorm：RMS = <b data-v="rms">2.19</b> · 0.9 → <b data-v="probe">0.41</b> · 离群值 → <b data-v="out">2.75</b>');
    expect(out).toContain('DyT：α = <b data-v="alpha">1.0</b> · 0.9 → <b data-v="probe">0.72</b> · 离群值 → <b data-v="out">1.00</b>');
  });
});

describe('NormDytExplorer', () => {
  it('starts with outlier 6 and α = 1.0', () => {
    const out = renderToStaticMarkup(<NormDytExplorer />);
    expect(out).toContain('<div class="ndx" data-out="6" data-alpha="1.0">');
    expect(out).toContain('aria-valuetext="6"');
    expect(out).toContain('aria-valuetext="1.0"');
  });
});
