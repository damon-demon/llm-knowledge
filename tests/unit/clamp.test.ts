import { describe, expect, it } from 'vitest';
import { lineHeightPx, shouldClamp } from '../../src/lib/clamp';

describe('shouldClamp', () => {
  it('clamps only when content is taller than lines + 1', () => {
    expect(shouldClamp(100, 20)).toBe(true); // 5 行
    expect(shouldClamp(80, 20)).toBe(false); // 正好 4 行：展开后只多一行，不截断
    expect(shouldClamp(60, 20)).toBe(false); // 3 行
  });
  it('tolerates sub-pixel rounding at the boundary', () => {
    expect(shouldClamp(80.6, 20)).toBe(false);
    expect(shouldClamp(81.5, 20)).toBe(true);
  });
  it('respects a custom line count', () => {
    expect(shouldClamp(70, 20, 2)).toBe(true);
    expect(shouldClamp(60, 20, 2)).toBe(false);
  });
  it('never clamps on missing or invalid measurements', () => {
    expect(shouldClamp(0, 20)).toBe(false);
    expect(shouldClamp(100, 0)).toBe(false);
    expect(shouldClamp(Number.NaN, 20)).toBe(false);
  });
});

describe('lineHeightPx', () => {
  it('uses a resolved px line-height directly', () => {
    expect(lineHeightPx('25.5px', '15px')).toBe(25.5);
  });
  it('multiplies a unitless line-height by the font size', () => {
    expect(lineHeightPx('1.5', '16px')).toBe(24);
  });
  it('falls back for "normal"', () => {
    expect(lineHeightPx('normal', '10px')).toBe(17);
    expect(lineHeightPx('normal', '10px', 2)).toBe(20);
  });
});
