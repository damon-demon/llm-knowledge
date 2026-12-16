import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RmPanel from '../../src/components/viz/RmPanel';
import { RM_SPECS, RMP, RMP_H, RMP_ROWS, midLineY, RUBRIC, rubricScore } from '../../src/lib/rm-panel';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('rm-panel data', () => {
  it('the rubric score is the weight of the satisfied items over the total weight', () => {
    expect(rubricScore(RUBRIC)).toBeCloseTo(4 / 6, 12);
    expect(RM_SPECS.rubric.value).toBe('(3 + 1) / 6 = 0.67');
    expect(rubricScore(RUBRIC.map((it) => ({ ...it, pass: true })))).toBe(1);
    // 同样满足两条、漏掉的是权重 3 的那条：(2 + 1) / 6，和不加权的 2/3 不同
    expect(rubricScore(RUBRIC.map((it, i) => ({ ...it, pass: i > 0 })))).toBeCloseTo(3 / 6, 12);
    expect(RM_SPECS.rubric.middle).toEqual(['答对结论 ×3 ✓', '给出依据 ×2 ✗', '不超过 200 字 ×1 ✓']);
  });
  it('the five rows stack without overlapping, and the middle lines stay inside the middle box', () => {
    for (let i = 1; i < 5; i++) expect(RMP_ROWS[i].y).toBe(RMP_ROWS[i - 1].y + RMP_ROWS[i - 1].h + RMP.GAP);
    expect(RMP_ROWS[4].y + RMP_ROWS[4].h).toBeLessThan(RMP_H);
    const mid = RMP_ROWS[1];
    expect(midLineY(0, 3) - RMP.LINE / 2).toBeGreaterThanOrEqual(mid.y);
    expect(midLineY(2, 3) + RMP.LINE / 2).toBeLessThanOrEqual(mid.y + mid.h);
    expect(midLineY(0, 2) + midLineY(1, 2)).toBeCloseTo(2 * (mid.y + mid.h / 2), 12);
  });
  it('only Bradley-Terry links its last-token step and its loss to the code', () => {
    expect(RM_SPECS.bt).toMatchObject({ middleHl: 'last', trainHl: 'bt' });
    expect(RM_SPECS.gen.middleHl).toBeUndefined();
    expect(RM_SPECS.gen.trainHl).toBeUndefined();
    expect(RM_SPECS.rubric).toMatchObject({ middleHl: 'rubric' });
  });
});

describe('RmPanel', () => {
  it('Bradley-Terry: four boxes, the scoring row in the accent colour, a dashed training box', () => {
    const out = renderToStaticMarkup(<RmPanel kind="bt" />);
    expect(out).toContain('<div class="rmp" data-rmp="bt">');
    expect(count(out, /class="viz-block /g)).toBe(4);
    expect(count(out, /<g class="viz-arrow /g)).toBe(3);
    expect(out).toContain('class="viz-block viz-tone-accent rmp__box rmp__box--out" data-hl="out"');
    expect(out).toContain('<g class="rmp__middle" data-hl="last"><g class="viz-block viz-tone-muted rmp__box rmp__box--middle">');
    expect(out).toContain('class="viz-block viz-tone-muted rmp__box rmp__box--train" data-hl="bt"');
    expect(out).toContain('stroke-dasharray="4 3"');
    expect(out).toContain('>r = 1.3（只看差值）</text>');
  });
  it('generative: the critique is written before the score', () => {
    const out = renderToStaticMarkup(<RmPanel kind="gen" />);
    expect(out).toContain('>「结论对，但没给依据」</text>');
    expect(out).toContain('>p(Yes) = 0.80</text>');
    expect(out).not.toContain('data-hl="bt"');
    expect(out).not.toContain('data-hl="last"');
    expect(out).toContain('<g class="rmp__middle">');
  });
  it('rubric: three items, the failed one marked, scored 0.67', () => {
    const out = renderToStaticMarkup(<RmPanel kind="rubric" />);
    expect(count(out, /class="rmp__line/g)).toBe(3);
    expect(count(out, /class="rmp__line rmp__line--fail"/g)).toBe(1);
    expect(out).toContain('rmp__line--fail" x="100"');
    expect(out).toContain('>给出依据 ×2 ✗</text>');
    expect(out).toContain('<g class="rmp__middle" data-hl="rubric">');
    expect(out).toContain('>(3 + 1) / 6 = 0.67</text>');
  });
});
