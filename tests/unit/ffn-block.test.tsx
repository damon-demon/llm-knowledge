import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import FfnBlock from '../../src/components/viz/FfnBlock';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('FfnBlock', () => {
  it('ReLU FFN: W₁ up to 4d, ReLU, W₂ back down to d, no gate', () => {
    const out = renderToStaticMarkup(<FfnBlock kind="relu" />);
    expect(out).toContain('<div class="ffb" data-ffb="relu">');
    expect(out).toContain('aria-label="ReLU FFN：升到 4d，过 ReLU，再降回 d，共 2 个矩阵"');
    expect(count(out, /class="viz-block viz-tone-muted ffb__mat ffb__mat--(up|down)"/g)).toBe(2);
    expect(count(out, /data-hl="up"/g)).toBe(1);
    expect(count(out, /data-hl="down"/g)).toBe(1);
    expect(count(out, /data-hl="gate"/g)).toBe(0);
    expect(out).toContain('>ReLU</text>');
    expect(out).not.toContain('ffb__mul');
    expect(count(out, /class="ffb__curve /g)).toBe(3);
    expect(out).toContain('ffb__curve--relu ffb__curve--own');
    expect(out).toContain('2 个矩阵 · 隐藏维度 <b data-v="hidden">4d</b> · 参数 2 × 4d² = <b data-v="params">8d²</b>');
  });
  it('SwiGLU FFN: gate and up side by side, SiLU on the gate only, multiplied, then W_down', () => {
    const out = renderToStaticMarkup(<FfnBlock kind="swiglu" />);
    expect(out).toContain('aria-label="SwiGLU FFN：两路升到 8d/3，gate 那一路过 SiLU，逐元素相乘后降回 d，共 3 个矩阵"');
    expect(count(out, /ffb__mat ffb__mat--/g)).toBe(3);
    // W_gate 和 SiLU 都是门（主色）
    expect(count(out, /class="viz-block viz-tone-accent ffb__(mat ffb__mat--gate|act)" data-hl="gate"/g)).toBe(2);
    expect(count(out, /data-hl="up"/g)).toBe(1);
    expect(count(out, /data-hl="down"/g)).toBe(1);
    expect(out).toContain('<g class="ffb__mul">');
    expect(out).toContain('ffb__curve--silu ffb__curve--own');
    expect(out).toContain('3 个矩阵 · 隐藏维度 <b data-v="hidden">8d/3</b> · 参数 3 × 8d²/3 = <b data-v="params">8d²</b>');
  });
});
