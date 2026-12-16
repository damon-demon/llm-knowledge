import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { BudgetFigure, BUDGET_STEPS } from '../../src/components/viz/BudgetStepper';
import { ANSWER_PREFIX, BF, budgetForcing, CELL_W, CAP, END, FLOOR, lanes, scriptedThinker, showReadout, THINK, tokenBoxes, visibleTokens, WAIT } from '../../src/lib/budget-forcing';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('budget-forcing data', () => {
  it('without a budget the toy model thinks 8 tokens and ends by itself', () => {
    const r = budgetForcing(scriptedThinker());
    expect(r.thinking).toEqual(Array(8).fill(THINK));
    expect(r.waits).toBe(0);
    expect(r.tail).toEqual([END]);
  });
  it('a cap of 5 cuts the thinking at 5 tokens and forces the end marker and the answer prefix', () => {
    const r = budgetForcing(scriptedThinker(), CAP);
    expect(r.thinking).toHaveLength(5);
    expect(r.tail).toEqual([END, ANSWER_PREFIX]);
    // 上限正好等于模型想写的长度时，循环先到上限，结束标记是强制接上的；多 1 个才轮到模型自己结束
    expect(budgetForcing(scriptedThinker(), 8).tail).toEqual([END, ANSWER_PREFIX]);
    expect(budgetForcing(scriptedThinker(), 9).tail).toEqual([END]);
  });
  it('a floor of 13 suppresses the end twice, appending Wait at positions 8 and 12, and stops at 15 tokens', () => {
    const r = budgetForcing(scriptedThinker(), null, FLOOR);
    expect(r.thinking).toHaveLength(15);
    expect(r.waits).toBe(2);
    expect(r.thinking.flatMap((t, i) => (t === WAIT ? [i] : []))).toEqual([8, 12]);
    expect(r.tail).toEqual([END]);
    // 正好在下限结束时不追加
    expect(budgetForcing(scriptedThinker(), null, 8).waits).toBe(0);
    expect(budgetForcing(scriptedThinker(), null, 9).waits).toBe(1);
  });
  it('a floor above the cap is rejected; with both set the cap still wins', () => {
    expect(() => budgetForcing(scriptedThinker(), 5, 6)).toThrow();
    const r = budgetForcing(scriptedThinker(), 10, 10);
    expect(r.thinking).toHaveLength(10);
    expect(r.waits).toBe(1);
    expect(r.tail).toEqual([END, ANSWER_PREFIX]);
  });
  it('the steps reveal one lane after another and the readout only at the end', () => {
    expect([0, 1, 2, 3, 4].map((s) => [visibleTokens(s, 0), visibleTokens(s, 1), visibleTokens(s, 2)])).toEqual([
      [9, 0, 0],
      [9, 7, 0],
      [9, 7, 9],
      [9, 7, 16],
      [9, 7, 16],
    ]);
    expect([0, 1, 2, 3, 4].map(showReadout)).toEqual([false, false, false, false, true]);
    expect(BUDGET_STEPS).toHaveLength(5);
  });
  it('every lane fits in the board', () => {
    for (const l of lanes()) {
      const boxes = tokenBoxes([...l.result.thinking, ...l.result.tail]);
      const last = boxes[boxes.length - 1];
      expect(last.x + last.w).toBeLessThanOrEqual(BF.W);
    }
    // 标签在 8px/600 下实测宽度（getBBox）：每侧至少留 1.5
    expect((CELL_W[END] - 38.5) / 2).toBeGreaterThanOrEqual(1.5);
    expect((CELL_W[ANSWER_PREFIX] - 62.6) / 2).toBeGreaterThanOrEqual(1.5);
    expect((CELL_W[WAIT] - 19.3) / 2).toBeGreaterThanOrEqual(1.5);
  });
});

describe('BudgetFigure', () => {
  it('step 1 draws only the free lane: 8 tokens and a natural end', () => {
    const out = renderToStaticMarkup(<BudgetFigure step={0} />);
    expect(count(out, /class="bfs__tok"/g)).toBe(8);
    expect(count(out, /class="bfs__tok bfs__tok--end"/g)).toBe(1);
    expect(out).not.toContain('bfs__tok--forced');
    expect(out).not.toContain('bfs__read');
    expect(count(out, /bfs__lane--todo/g)).toBe(2);
    expect(out).not.toContain('<!-- -->');
  });
  it('step 2 adds the capped lane: the forced end and the answer prefix carry the cap key, and the cap line is drawn', () => {
    const out = renderToStaticMarkup(<BudgetFigure step={1} />);
    expect(count(out, /<g class="bfs__tok bfs__tok--forced" data-hl="cap">/g)).toBe(2);
    expect(out).toContain('>Final Answer:</text>');
    expect(out).toContain('>上限 5</text>');
    expect(out).not.toContain('bfs__tok--wait');
  });
  it('step 3 stops at the first Wait, step 4 shows both Waits and the floor line, step 5 adds the readout', () => {
    expect(count(renderToStaticMarkup(<BudgetFigure step={2} />), /<g class="bfs__tok bfs__tok--wait" data-hl="wait">/g)).toBe(1);
    const four = renderToStaticMarkup(<BudgetFigure step={3} />);
    expect(count(four, /<g class="bfs__tok bfs__tok--wait" data-hl="wait">/g)).toBe(2);
    expect(four).toContain('>下限 13</text>');
    expect(four).not.toContain('bfs__read');
    const five = renderToStaticMarkup(<BudgetFigure step={4} />);
    expect(five).toContain('<p class="bfs__row" data-lane="free">不加预算：思考 <b data-v="len">8</b> 个 token，追加 <b data-v="waits">0</b> 次「Wait」，自己结束</p>');
    expect(five).toContain('<p class="bfs__row" data-lane="cap" data-hl="cap">上限 5：思考 <b data-v="len">5</b> 个 token，追加 <b data-v="waits">0</b> 次「Wait」，被截断</p>');
    expect(five).toContain('<p class="bfs__row" data-lane="floor" data-hl="wait">下限 13：思考 <b data-v="len">15</b> 个 token，追加 <b data-v="waits">2</b> 次「Wait」，自己结束</p>');
    expect(five).not.toContain('<!-- -->');
    expect(() => renderToStaticMarkup(<BudgetFigure step={5} />)).toThrow();
  });
});
