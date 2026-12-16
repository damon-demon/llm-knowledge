import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { contrast, parseColor, readTokens } from '../../src/lib/contrast';

describe('contrast helpers', () => {
  it('parses hex and rgba colors', () => {
    expect(parseColor('#fff')).toEqual([255, 255, 255, 1]);
    expect(parseColor('#3b4fd8')).toEqual([59, 79, 216, 1]);
    expect(parseColor('rgba(124, 140, 255, 0.14)')).toEqual([124, 140, 255, 0.14]);
  });
  it('computes WCAG ratios', () => {
    expect(contrast('#000000', '#ffffff')).toBeCloseTo(21, 1);
    expect(contrast('#ffffff', '#ffffff')).toBeCloseTo(1, 5);
  });
});

// 文字和它所在背景的组合，两套主题都要达到 WCAG AA（4.5:1）
// [前景, 背景, 合成用的底色（默认 --surface）]
const PAIRS: [string, string, string?][] = [
  ['--text', '--bg'],
  ['--text-2', '--bg'],
  ['--text-2', '--surface'],
  ['--text-2', '--surface-2'],
  ['--accent', '--surface'],
  ['--accent', '--surface-2'],
  ['--accent', '--accent-soft'],
  ['--on-accent', '--accent'],
  ['--warn-text', '--warn-bg'],
  ['--warn-text', '--surface'],
  ['--warn-text', '--surface-2'],
  ['--ok', '--ok-bg'],
  ['--ask', '--ask-bg'],
  ['--text', '--surface'],
  ['--text', '--surface-2'],
  ['--accent', '--bg'],
  ['--accent', '--accent-soft', '--bg'],
  ['--warn-text', '--bg'],
];

describe('theme tokens', () => {
  const css = readFileSync('src/styles/tokens.css', 'utf8');
  for (const selector of [':root', "html[data-theme='dark']"]) {
    const t = readTokens(css, selector);
    for (const [fg, bg, base = '--surface'] of PAIRS) {
      it(`${selector}: ${fg} on ${bg}${base === '--surface' ? '' : ` over ${base}`} is at least 4.5:1`, () => {
        expect(contrast(t[fg], t[bg], t[base])).toBeGreaterThanOrEqual(4.5);
      });
    }
  }
});
