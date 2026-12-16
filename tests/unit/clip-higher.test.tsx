import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ClipHigherExplorer, { ClipWedge } from '../../src/components/viz/ClipHigherExplorer';
import { CH, chFmt, chX, chY, clipBounds, lowerPath, upperPath, wedgePoints } from '../../src/lib/clip-higher';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('clipBounds', () => {
  it('DAPO’s example: with ε = 0.2 a token at 0.01 can only rise to 0.012, a token at 0.9 to 1.08 (no limit)', () => {
    expect(clipBounds(0.01, 0.2, 0.2).up).toBeCloseTo(0.012, 12);
    expect(clipBounds(0.9, 0.2, 0.2)).toMatchObject({ free: true });
    expect(clipBounds(0.9, 0.2, 0.2).up).toBeCloseTo(1.08, 12);
    expect(clipBounds(0.01, 0.2, 0.2).free).toBe(false);
  });
  it('ε_high = 0.28 lifts the cap for a token at 0.01 to 0.0128; the lower bound follows ε_low only', () => {
    const b = clipBounds(0.01, 0.2, 0.28);
    expect(chFmt(b.up)).toBe('0.0128');
    expect(chFmt(b.down)).toBe('0.0080');
    expect(chFmt(b.sym)).toBe('0.0120');
    expect(clipBounds(0.01, 0.3, 0.28).down).toBeCloseTo(0.007, 12);
    expect(clipBounds(0.01, 0.3, 0.28).up).toBe(b.up);
  });
  it('the room above p_old grows with p_old: a rare token gains 100 times less than a token at 0.5 does', () => {
    const gain = (p: number) => clipBounds(p, 0.2, 0.28).up - p;
    expect(gain(0.5) / gain(0.005)).toBeCloseTo(100, 9);
    // 上界从 p_old = 1/1.28 ≈ 0.78 起不小于 1
    expect(clipBounds(0.78, 0.2, 0.28).free).toBe(false);
    expect(clipBounds(0.79, 0.2, 0.28).free).toBe(true);
  });
});

describe('geometry', () => {
  it('maps [0, 1] × [0, 1] onto the plot; the upper bound bends where it reaches 1', () => {
    expect([chX(0), chX(0.5), chX(1)]).toEqual([38, 163, 288]);
    expect([chY(0), chY(0.5), chY(1)]).toEqual([262, 142, 22]);
    expect(upperPath(0.25)).toBe('M38,262 L238,22 L288,22');
    expect(lowerPath(0.2)).toBe('M38,262 L288,70');
    expect(wedgePoints(0.2, 0.25)).toBe('38,262 238,22 288,22 288,70');
    expect(CH.Y0 + 24).toBeLessThanOrEqual(CH.H);
  });
});

describe('ClipWedge', () => {
  it('p_old = 0.01: the two bounds, their dots on the p_old line and the readouts', () => {
    const html = renderToStaticMarkup(<ClipWedge p={0.01} epsLow={0.2} epsHigh={0.28} />);
    expect(html).toContain('data-p="0.01"');
    expect(html).toContain('<g class="chx__bound chx__bound--high" data-hl="high">');
    expect(html).toContain('<g class="chx__bound chx__bound--low" data-hl="low">');
    expect(html).toContain(`<circle class="chx__dot" cx="${chX(0.01)}" cy="${chY(0.0128)}" r="3.5"></circle>`);
    expect(html).toContain(`<circle class="chx__dot" cx="${chX(0.01)}" cy="${chY(0.008)}" r="3.5"></circle>`);
    expect([read(html, 'up'), read(html, 'down'), read(html, 'sym')]).toEqual(['0.0128', '0.0080', '0.0120']);
    expect(html).toContain('只比 p_old 高 <b>0.0028</b>');
    expect(count(html, /class="chx__row" data-chx="(high|low)" data-hl=/g)).toBe(2);
  });
  it('p_old = 0.9: the upper bound is above 1, so the dot sits on p_new = 1 and the readout says there is no limit', () => {
    const html = renderToStaticMarkup(<ClipWedge p={0.9} epsLow={0.2} epsHigh={0.28} />);
    expect(read(html, 'up')).toBe('1.1520');
    expect(html).toContain('<span data-v="up-state">，不小于 1，等于不限</span>');
    expect(html).toContain(`cy="${chY(1)}" r="3.5"`);
  });
});

describe('ClipHigherExplorer', () => {
  it('starts at p_old = 0.01, ε_low = 0.20, ε_high = 0.28 with three sliders', () => {
    const html = renderToStaticMarkup(<ClipHigherExplorer />);
    expect(html).toContain('data-p="0.01"');
    expect(count(html, /type="range"/g)).toBe(3);
    for (const v of ['0.01', '0.20', '0.28']) expect(html).toContain(`aria-valuetext="${v}"`);
  });
});
