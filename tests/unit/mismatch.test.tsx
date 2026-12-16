import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import MismatchStepper, { MismatchFigure, MM_STEPS } from '../../src/components/viz/MismatchStepper';
import { maskWeight, MM, MM_C, MM_STEP_COUNT, mmFmt, mmFrame, mmX, mmY, outOfRange, tisWeight } from '../../src/lib/mismatch';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const row = (step: number, key: string) => mmFrame(step).rows.find((r) => r.key === key)!;
const fmt = (step: number, key: string) => row(step, key).cells.map(mmFmt);

describe('mmFrame', () => {
  it('step 2: the trainer recomputes at the same weights; y4 is off by a factor of 6 and the whole response by 6.05', () => {
    expect(fmt(1, 'rho')).toEqual(['1.02', '1.00', '1.00', '6.00', '0.98', '1.01']);
    expect(mmFmt(row(1, 'rho').seq!)).toBe('6.05');
    expect(mmFrame(1)).toMatchObject({ sampler: 'w_k', trainer: 'w_k' });
  });
  it('step 3: the trainer has moved on to w_k+2; r = π′/π is the PPO ratio', () => {
    expect(fmt(2, 'r')).toEqual(['1.05', '0.87', '1.02', '1.17', '0.87', '1.04']);
    expect(mmFrame(2)).toMatchObject({ sampler: 'w_k', trainer: 'w_k+2' });
  });
  it('step 4: TIS truncates y4 to C, the mask drops it; at the sequence level TIS gives 5 and the mask drops the whole response', () => {
    expect(fmt(3, 'tis')).toEqual(['1.02', '1.00', '1.00', '5.00', '0.98', '1.01']);
    expect(fmt(3, 'mask')).toEqual(['1.02', '1.00', '1.00', '0', '0.98', '1.01']);
    expect([row(3, 'tis').seq, row(3, 'mask').seq]).toEqual([MM_C, 0]);
  });
  it('step 5: after the refresh the lag is gone but the engine gap is still there', () => {
    expect(fmt(4, 'r')).toEqual(['1.00', '1.00', '1.00', '1.00', '1.00', '1.00']);
    expect(fmt(4, 'rho')[3]).toBe('7.00');
    expect(mmFmt(row(4, 'rho').seq!)).toBe('7.03');
    expect(mmFrame(4)).toMatchObject({ sampler: 'w_k+2', trainer: 'w_k+2' });
  });
  it('rows appear one step at a time and every row is shown at the end', () => {
    expect(Array.from({ length: MM_STEP_COUNT }, (_, s) => mmFrame(s).rows.filter((r) => r.shown).length)).toEqual([1, 3, 5, 7, 7]);
    expect(() => mmFrame(MM_STEP_COUNT)).toThrow();
  });
  it('the weights: TIS keeps ρ = C, the mask keeps both ends of [0.5, C] and drops what is outside', () => {
    expect([tisWeight(5), tisWeight(6), tisWeight(0.2)]).toEqual([5, 5, 0.2]);
    expect([maskWeight(0.5), maskWeight(5), maskWeight(0.49), maskWeight(5.01)]).toEqual([0.5, 5, 0, 0]);
    expect([outOfRange(0.5), outOfRange(5), outOfRange(0.49), outOfRange(5.01)]).toEqual([false, false, true, true]);
  });
});

describe('MismatchFigure', () => {
  it('step 1: only the μ row has numbers; the rest are dashed placeholders; the linked rows are there from the start', () => {
    const html = renderToStaticMarkup(<MismatchFigure step={0} />);
    expect(count(html, /class="viz-block viz-tone-[a-z]+ mm__cell[^"]*mm__cell--empty"/g)).toBe(6 * 6 + 3);
    expect(html).toContain('<text class="mm__ver" data-v="sampler" x="2" y="12">sampler：w_k</text>');
    for (const k of ['rho', 'lag', 'tis', 'mask', 'seq']) expect(count(html, new RegExp(`data-hl="${k}"`, 'g')), k).toBe(1);
  });
  it('step 4: the out-of-range token is flagged in ρ, TIS and mask, and so is the whole response', () => {
    const html = renderToStaticMarkup(<MismatchFigure step={3} />);
    expect(count(html, /mm__cell--warn/g)).toBe(6);
    expect(html).toContain(`<rect class="viz-block__rect" x="${MM.SX}" y="${mmY(6)}" width="${MM.CW}" height="${MM.CH}" rx="2"></rect>`);
    expect(html).toContain('<text class="mm__ver" data-v="trainer"');
    expect(mmX(5) + MM.CW).toBeLessThan(MM.SX);
    expect(MM.SX + MM.CW).toBeLessThanOrEqual(MM.W);
    expect(mmY(6) + MM.CH).toBeLessThanOrEqual(MM.H);
  });
});

describe('MismatchStepper', () => {
  it('starts at step 1 of 5 with the first title', () => {
    const html = renderToStaticMarkup(<MismatchStepper />);
    expect(html).toContain('1 / 5');
    expect(html).toContain(MM_STEPS[0].title);
    expect(html).toContain('data-step="0"');
  });
});
