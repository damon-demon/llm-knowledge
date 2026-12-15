import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import NormBlock from '../../src/components/viz/NormBlock';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('NormBlock', () => {
  it('Post-LN: one norm on the main path after the add, and a flat curve', () => {
    const out = renderToStaticMarkup(<NormBlock kind="post" />);
    expect(out).toContain('<div class="nb" data-nb="post">');
    expect(out).toContain('aria-label="Post-LN：加完残差之后归一化，norm 在主路径上"');
    expect(count(out, /class="viz-block viz-tone-accent nb__ln" data-hl="ln"/g)).toBe(1);
    expect(count(out, /class="viz-block viz-tone-muted nb__f"/g)).toBe(1);
    // 主路径在 ⊕ 下面一段、⊕ 和 norm 之间一段、norm 和输出之间一段
    expect(count(out, /data-hl="skip"/g)).toBe(3);
    expect(out).toContain('class="nb__curve nb__curve--post nb__curve--own" d="M18.0,51.2');
    expect(out).toContain('第 24 个子层后 <b data-v="end">1.00</b>');
  });
  it('Pre-LN: the norm sits before F, the main path has no norm, and the own curve is the exponential one', () => {
    const out = renderToStaticMarkup(<NormBlock kind="pre" />);
    expect(count(out, /nb__ln/g)).toBe(1);
    expect(count(out, /data-hl="skip"/g)).toBe(2);
    expect(count(out, /class="nb__curve /g)).toBe(3);
    expect(count(out, /data-hl="depth"/g)).toBe(1);
    expect(out).toContain('nb__curve--pre nb__curve--own');
    expect(out).toContain('aria-label="Pre-LN：第 24 个子层之后 ‖h‖/√d 约为 9.92（示意）"');
    expect(out).toContain('<b data-v="end">9.92</b>');
  });
  it('Sandwich-LN and Peri-LN: a norm before and after F, with the same √(1 + l) curve', () => {
    for (const kind of ['sandwich', 'peri'] as const) {
      const out = renderToStaticMarkup(<NormBlock kind={kind} />);
      expect(count(out, /nb__ln/g)).toBe(2);
      expect(out).toContain('nb__curve--peri nb__curve--own');
      expect(out).toContain('<b data-v="end">5.00</b>');
    }
  });
});
