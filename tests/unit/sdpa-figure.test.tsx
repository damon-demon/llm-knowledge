import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import SdpaScaleExplorer, { SdpaHeatmaps } from '../../src/components/viz/SdpaScaleExplorer';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('SdpaHeatmaps', () => {
  it('draws two causal heatmaps: 21 weights and 15 masked cells each', () => {
    const out = renderToStaticMarkup(<SdpaHeatmaps dk={64} />);
    expect(out).toContain('aria-label="d_k = 64 时，不缩放和除以 √d_k 的 causal attention 权重"');
    expect(count(out, /class="viz-heat__cell"/g)).toBe(42);
    expect(count(out, /class="viz-heat__cell viz-heat__cell--masked"/g)).toBe(30);
    expect(count(out, /data-hl="mask"/g)).toBe(30);
    expect(count(out, /data-hl="scale"/g)).toBe(21);
    expect(out).toContain('softmax(q·k / √d_k)');
  });
  it('reports the saturation of both panels', () => {
    const out = renderToStaticMarkup(<SdpaHeatmaps dk={64} />);
    expect(out).toContain('不缩放：平均最大权重 <b data-v="max">0.964</b> · 平均熵 <b data-v="h">0.114</b> nat');
    expect(out).toContain('缩放：平均最大权重 <b data-v="max">0.661</b> · 平均熵 <b data-v="h">0.833</b> nat');
    expect(out).toContain('不缩放时 logit 的标准差 ≈ √d_k = <b>8</b>');
    // 第 6 行：不缩放时几乎全部给了第 3 个 key
    expect(out).toContain('data-i="5" data-j="2" data-w="0.804"');
    expect(out).toContain('data-i="5" data-j="2" data-w="0.314"');
  });
});

describe('SdpaScaleExplorer', () => {
  it('starts at d_k = 64 with one slider', () => {
    const out = renderToStaticMarkup(<SdpaScaleExplorer />);
    expect(out).toContain('<div class="sdpax" data-dk="64">');
    expect(out).toContain('aria-valuetext="64"');
    expect(count(out, /type="range"/g)).toBe(1);
  });
});
