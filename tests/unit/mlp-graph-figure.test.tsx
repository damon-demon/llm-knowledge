import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import MlpBackpropStepper, { MLP_STEPS, MlpGraphFigure } from '../../src/components/viz/MlpGraph';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('MlpGraphFigure', () => {
  it('starts with only z1 being computed and everything after it still to do', () => {
    const out = renderToStaticMarkup(<MlpGraphFigure step={0} />);
    expect(out).toContain('aria-label="两层 MLP 的计算图，第 1 步：z₁ = x·W₁ + b₁    (B, H)"');
    expect(out).toContain('class="viz-block viz-tone-accent mlpg__node mlpg__node--now" data-hl="z1"');
    expect(count(out, /mlpg__node--now/g)).toBe(1);
    expect(count(out, /mlpg__node--todo/g)).toBe(8);
    expect(count(out, /mlpg__node--done/g)).toBe(1); // 只有输入 x
    expect(count(out, /class="viz-arrow /g)).toBe(9);
    expect(count(out, /class="viz-arrow viz-tone-accent"/g)).toBe(1);
    expect(out).toContain('data-pass="forward"');
  });
  it('at dW2 reads h from the forward cache', () => {
    const out = renderToStaticMarkup(<MlpGraphFigure step={5} />);
    expect(out).toContain('data-pass="backward"');
    expect(out).toContain('class="viz-block viz-tone-accent mlpg__node mlpg__node--now" data-hl="dw2"');
    expect(out).toContain('class="viz-block viz-tone-muted mlpg__node mlpg__node--done mlpg__node--used" data-hl="h"');
    expect(count(out, /mlpg__node--used/g)).toBe(1);
    expect(out).toContain('>dW₂ = hᵀ·dz₂    db₂ = Σ dz₂</text>');
  });
  it('ends with every node computed', () => {
    const out = renderToStaticMarkup(<MlpGraphFigure step={8} />);
    expect(count(out, /mlpg__node--todo/g)).toBe(0);
    expect(count(out, /mlpg__node--done/g)).toBe(9);
    expect(out).toContain('class="viz-block viz-tone-muted mlpg__node mlpg__node--done mlpg__node--used"');
  });
});

describe('MlpBackpropStepper', () => {
  it('renders the first of 9 steps', () => {
    expect(MLP_STEPS).toHaveLength(9);
    const out = renderToStaticMarkup(<MlpBackpropStepper />);
    expect(out).toContain('<span class="viz-stepper__count mono">1 / 9</span>');
    expect(out).toContain('forward ①：第一层线性');
  });
});
