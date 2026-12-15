import type { ReactElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { Arrow } from '../../src/components/viz/primitives/Arrow';
import { Block } from '../../src/components/viz/primitives/Block';
import { Board } from '../../src/components/viz/primitives/Board';
import { HeadRow } from '../../src/components/viz/primitives/HeadRow';
import { Slider } from '../../src/components/viz/primitives/Slider';

const html = (el: ReactElement) => renderToStaticMarkup(el);

describe('Board', () => {
  it('wraps an accessible SVG in a dotted frame', () => {
    expect(html(<Board width={100} height={50} label="图"><circle /></Board>)).toBe(
      '<div class="viz-board"><svg class="viz-svg" viewBox="0 0 100 50" role="img" aria-label="图"><circle></circle></svg></div>',
    );
  });
  it('can drop the frame', () => {
    expect(html(<Board width={10} height={10} label="x" framed={false}>{null}</Board>)).toBe(
      '<svg class="viz-svg" viewBox="0 0 10 10" role="img" aria-label="x"></svg>',
    );
  });
});

describe('Block', () => {
  it('draws a toned rect with cell dividers, a label and a highlight key', () => {
    const out = html(<Block x={0} y={0} w={30} h={10} tone="accent" hl="kv" label="P" cells={3} />);
    expect(out).toContain('<g class="viz-block viz-tone-accent" data-hl="kv">');
    expect(out).toContain('<rect class="viz-block__rect" x="0" y="0" width="30" height="10" rx="2"></rect>');
    expect(out.match(/class="viz-block__cell"/g)).toHaveLength(2);
    expect(out).toContain('x1="10"');
    expect(out).toContain('x1="20"');
    expect(out).toContain('>P</text>');
  });
  it('defaults to a muted block without data-hl', () => {
    const out = html(<Block x={0} y={0} w={10} h={10} />);
    expect(out).toContain('class="viz-block viz-tone-muted"');
    expect(out).not.toContain('data-hl');
  });
});

describe('HeadRow', () => {
  it('spreads n heads across the given width', () => {
    const out = html(<svg><HeadRow n={2} x={0} width={20} y={5} hl="q" /></svg>);
    expect(out.match(/<circle /g)).toHaveLength(2);
    expect(out).toContain('cx="5" cy="5" r="6" data-hl="q"');
    expect(out).toContain('cx="15"');
  });
});

describe('Arrow', () => {
  it('draws a line that stops at the arrow head, plus an optional label', () => {
    const out = html(<svg><Arrow x1={0} y1={0} x2={10} y2={0} label="共享" /></svg>);
    expect(out).toContain('<line class="viz-arrow__line" x1="0" y1="0" x2="3" y2="0"></line>');
    expect(out).toContain('<polygon class="viz-arrow__head" points="10,0 3,3.5 3,-3.5"></polygon>');
    expect(out).toContain('>共享</text>');
  });
  it('can be a plain dashed link', () => {
    const out = html(<svg><Arrow x1={0} y1={0} x2={0} y2={10} head={false} dashed hl="expand" /></svg>);
    expect(out).not.toContain('<polygon');
    expect(out).toContain('stroke-dasharray="3 2"');
    expect(out).toContain('data-hl="expand"');
  });
});

describe('Slider', () => {
  it('labels a range input and shows the formatted value', () => {
    const out = html(<Slider label="位置" min={0} max={8} value={3} display="3 格" onChange={() => {}} />);
    expect(out).toBe(
      '<div class="viz-slider"><label class="viz-slider__label"><span>位置</span><input type="range" min="0" max="8" step="1" aria-valuetext="3 格" value="3"/></label><output class="viz-slider__value mono" aria-hidden="true">3 格</output></div>',
    );
  });
});
