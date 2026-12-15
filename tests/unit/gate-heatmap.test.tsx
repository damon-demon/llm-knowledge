import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import GateHeatmap from '../../src/components/viz/GateHeatmap';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('GateHeatmap', () => {
  it('without a gate: the first column takes most of the weight and every bar is full', () => {
    const out = renderToStaticMarkup(<GateHeatmap gated={false} />);
    expect(out).toContain('aria-label="标准 attention：首 token 平均拿到 57% 的权重"');
    expect(count(out, /class="viz-heat__cell"/g)).toBe(21);
    expect(count(out, /viz-heat__cell--masked/g)).toBe(15);
    expect(count(out, /class="viz-heat__focus"[^>]*data-hl="sink"/g)).toBe(1);
    expect(count(out, /class="gh__gate gh__gate--off" data-g="1"/g)).toBe(6);
    expect(out).not.toContain('data-hl="gate"');
    expect(out).toContain('第 2–6 行给首 token 的平均权重 <b data-v="sink">57%</b>');
  });
  it('with a gate: the weight spreads over the content and each row shows its gate', () => {
    const out = renderToStaticMarkup(<GateHeatmap gated />);
    expect(out).toContain('<div class="gh" data-gh="gated">');
    expect(count(out, /data-hl="gate"/g)).toBe(6);
    expect(out).toContain('<g class="gh__gate" data-g="0.07" data-hl="gate">');
    expect(out).toContain('width="2.8"');
    expect(out).toContain('<b data-v="sink">17%</b>');
  });
});
