import type { ReactElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { Heatmap } from '../../src/components/viz/primitives/Heatmap';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const svg = (el: ReactElement) => renderToStaticMarkup(<svg>{el}</svg>);

describe('Heatmap', () => {
  const values = [
    [1, null, null],
    [0.25, 0.75, null],
    [0.1, 0.3333, 0.5667],
  ];
  it('draws one cell per value, masked cells as dashed outlines without a value', () => {
    const out = svg(<Heatmap values={values} x={10} y={20} cell={12} gap={2} hl="w" maskHl="mask" />);
    expect(out).toContain('<g class="viz-heat viz-tone-accent">');
    expect(count(out, /class="viz-heat__cell"/g)).toBe(6);
    expect(count(out, /class="viz-heat__cell viz-heat__cell--masked"/g)).toBe(3);
    expect(count(out, /data-hl="w"/g)).toBe(6);
    expect(count(out, /data-hl="mask"/g)).toBe(3);
    expect(out).toContain('<rect class="viz-heat__cell" data-i="2" data-j="1" data-w="0.333" x="24" y="48" width="12" height="12" fill-opacity="0.333" data-hl="w"></rect>');
    expect(out).toContain('<rect class="viz-heat__cell viz-heat__cell--masked" data-i="0" data-j="2" x="38" y="20" width="12" height="12" data-hl="mask"></rect>');
    expect(out).not.toContain('viz-heat__focus');
  });
  it('frames the focus column across every row and draws the labels', () => {
    const out = svg(<Heatmap values={values} x={10} y={20} cell={12} gap={2} tone="warn" focusCol={0} focusHl="sink" rowLabels={['1', '2', '3']} colLabels={['a', 'b', 'c']} />);
    expect(out).toContain('<g class="viz-heat viz-tone-warn">');
    expect(out).toContain('<rect class="viz-heat__focus" x="8" y="18" width="16" height="44" rx="3" data-hl="sink"></rect>');
    expect(count(out, /class="viz-heat__label"/g)).toBe(6);
    expect(out).toContain('<text class="viz-heat__label" x="6" y="26" text-anchor="end" dominant-baseline="central">1</text>');
    expect(out).toContain('<text class="viz-heat__label" x="44" y="16" text-anchor="middle">c</text>');
  });
  it('rejects values outside [0, 1] and a focus column that does not exist', () => {
    expect(() => svg(<Heatmap values={[[1.2]]} x={0} y={0} cell={10} />)).toThrow('values must be in [0, 1] or null');
    expect(() => svg(<Heatmap values={[[0.5]]} x={0} y={0} cell={10} focusCol={1} />)).toThrow('focusCol must be a column index in [0, 0]');
  });
});
