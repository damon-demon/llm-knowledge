import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import StepScores from '../../src/components/viz/StepScores';
import { aggregate, AGG_Y, firstError, hardLabels, MC_N, MC_SUCCESS, PRM_SCORES, softLabels, stepY, STS, STS_H, WRONG_STEP } from '../../src/lib/step-scores';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('step-scores data', () => {
  it('aggregates the step scores three ways', () => {
    expect(aggregate(PRM_SCORES, 'min')).toBe(0.2);
    expect(aggregate(PRM_SCORES, 'prod')).toBeCloseTo(0.95 * 0.9 * 0.2 * 0.3 * 0.25, 12);
    expect(aggregate(PRM_SCORES, 'prod')).toBeCloseTo(0.012825, 12);
    expect(aggregate(PRM_SCORES, 'last')).toBe(0.25);
    expect(firstError(PRM_SCORES)).toBe(WRONG_STEP);
    expect(firstError([0.9, 0.8])).toBe(-1);
  });
  it('the hard Monte Carlo label calls the wrong step correct; the soft label does not', () => {
    expect(hardLabels(MC_SUCCESS)).toEqual([1, 1, 1, 0, 0]);
    expect(hardLabels(MC_SUCCESS)[WRONG_STEP]).toBe(1);
    expect(softLabels(MC_SUCCESS, MC_N)).toEqual([0.875, 0.75, 0.125, 0, 0]);
    expect(softLabels(MC_SUCCESS, MC_N)[WRONG_STEP]).toBeLessThan(0.5);
  });
  it('rows, the aggregate box and the note fit in the board', () => {
    for (let i = 1; i < 5; i++) expect(stepY(i)).toBe(stepY(i - 1) + STS.ROW_H + STS.GAP);
    expect(AGG_Y).toBeGreaterThan(stepY(4) + STS.ROW_H);
    expect(AGG_Y + STS.ROW_H + STS.NOTE_H).toBeLessThanOrEqual(STS_H);
    expect(STS.STEP_W).toBeLessThan(STS.BAR_X);
    expect(STS.BAR_X + STS.BAR_W).toBeLessThan(STS.SCORE_X);
    expect(STS.HARD_X).toBeLessThan(STS.W);
  });
});

describe('StepScores', () => {
  it('ORM: five steps with the third marked wrong, one score for the whole solution', () => {
    const out = renderToStaticMarkup(<StepScores kind="orm" />);
    expect(out).toContain('<div class="sts" data-sts="orm">');
    expect(count(out, /class="viz-block viz-tone-muted sts__step"/g)).toBe(5);
    expect(count(out, /class="sts__row sts__row--wrong"/g)).toBe(1);
    expect(out).toContain('<g class="sts__row sts__row--wrong" data-step="3">');
    expect(out).toContain('>步骤 3 ✗</text>');
    expect(out).toContain('>整条解答一个分：0.10</text>');
    expect(out).not.toContain('sts__bar');
    expect(out).not.toContain('data-hl=');
  });
  it('PRM: a bar per step, the Monte Carlo counts, the hard labels and the min aggregate', () => {
    const out = renderToStaticMarkup(<StepScores kind="prm" />);
    expect(count(out, /class="sts__bar"/g)).toBe(5);
    expect(out).toContain(`width="${STS.BAR_W * 0.2}"`);
    expect(count(out, /class="sts__mc" data-hl="mc"/g)).toBe(5);
    expect(out).toContain('>1/8</text>');
    expect(count(out, /class="sts__hard sts__hard--bad"/g)).toBe(1);
    expect(out).toContain('class="viz-block viz-tone-accent sts__agg" data-hl="agg"');
    expect(out).toContain('>取 min：0.20，判为错</text>');
    expect(out).toContain('>第一个低于 0.5 的是步骤 3</text>');
  });
});
