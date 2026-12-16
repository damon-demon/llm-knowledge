import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/thinking-budget/';
const CODE = 'figure.ac';

/** 走到最后一步：三条都画出来、读数出现 */
async function lastStep(page: Page) {
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 4; i++) await next.click();
  await expect(fig.locator('.viz-stepper__count')).toHaveText('5 / 5');
  return fig;
}

test('the stepper draws the free lane, then the cap, then the floor with two Waits, and the readout last', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  const lane = (id: string) => fig.locator(`.bfs__lane[data-lane="${id}"]`);

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 5');
  await expect(lane('free').locator('.bfs__tok')).toHaveCount(9);
  await expect(lane('free').locator('.bfs__tok--end')).toHaveText('</think>');
  await expect(fig.locator('.bfs__lane--todo')).toHaveCount(2);

  await next.click();
  await expect(lane('cap').locator('.bfs__tok')).toHaveCount(7);
  await expect(lane('cap').locator('.bfs__tok--forced')).toHaveText(['</think>', 'Final Answer:']);
  await expect(lane('cap').locator('.bfs__mark')).toHaveText('上限 5');

  await next.click();
  await expect(lane('floor').locator('.bfs__tok')).toHaveCount(9);
  await expect(lane('floor').locator('.bfs__tok--wait')).toHaveCount(1);

  await next.click();
  await expect(lane('floor').locator('.bfs__tok')).toHaveCount(16);
  await expect(lane('floor').locator('.bfs__tok--wait')).toHaveText(['Wait', 'Wait']);
  await expect(lane('floor').locator('.bfs__mark')).toHaveText('下限 13');
  await expect(fig.locator('.bfs__read')).toHaveCount(0);

  await next.click();
  await expect(fig.locator('[data-v="len"]')).toHaveText(['8', '5', '15']);
  await expect(fig.locator('[data-v="waits"]')).toHaveText(['0', '0', '2']);
  await expect(fig.locator('.bfs__row')).toContainText(['自己结束', '被截断', '自己结束']);
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('pointing at a Wait lights both Waits, the floor readout and the line that appends Wait', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await lastStep(page);
  await point(fig.locator('.bfs__tok--wait').first(), info.project.name === 'mobile');
  await expect(fig.locator('.bfs__tok--wait[data-hl-on]')).toHaveCount(2);
  await expect(fig.locator('.bfs__row[data-lane="floor"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('thinking.append(WAIT)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
});

test('pointing at the line after the cap lights the forced end, the answer prefix and the capped readout', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await lastStep(page);
  const line = page.locator(`${CODE} .ac__ln[data-hl="cap"]`);
  await expect(line).toContainText('return thinking, waits, [END, ANSWER_PREFIX]');
  await line.scrollIntoViewIfNeeded();
  await point(line.locator('span').first(), info.project.name === 'mobile');
  await expect(fig.locator('.bfs__tok--forced[data-hl-on]')).toHaveCount(2);
  await expect(fig.locator('.bfs__row[data-lane="cap"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/thinking_budget.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def budget_forcing(next_token, max_think=None, min_think=0):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「Test-time compute scaling：顺序、并行与搜索」那一页');
});

test('the Waits and the forced tokens keep the accent fill in dark mode, with the on-accent text and warning-coloured limits', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await lastStep(page);
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.bfs__tok--wait rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.bfs__tok--forced rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.bfs__tok--wait text').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
  expect(await fig.locator('.bfs__mark line').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('[data-v="len"]').first().evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figures fit, and the test-time scaling, hybrid, R1 and GRPO-variant pages point here', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
  const fig = await lastStep(page);
  const toks = fig.locator('.bfs__tok');
  const n = await toks.count();
  expect(n).toBeGreaterThan(0);
  let labelled = 0;
  for (let i = 0; i < n; i++) {
    const m = await toks.nth(i).evaluate((g) => {
      const t = g.querySelector('text') as SVGTextContentElement | null;
      if (!t) return null; // cells without a label
      return { label: t.textContent, len: t.getComputedTextLength(), w: Number(g.querySelector('rect')!.getAttribute('width')) };
    });
    if (!m) continue;
    labelled++;
    expect(m.len, `token "${m.label}" fits its cell`).toBeLessThanOrEqual(m.w - 3);
  }
  expect(labelled).toBeGreaterThan(0);
  await page.goto('reasoning/test-time-scaling/');
  await expect(page.locator('#related a[href$="reasoning/thinking-budget/"]')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「Thinking budget：预算控制与 budget forcing」那一页');
  await page.goto('reasoning/hybrid-thinking/');
  await expect(page.locator('#related a[href$="reasoning/thinking-budget/"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-qid="hybrid-switch"]')).toContainText('「Thinking budget：预算控制与 budget forcing」那一页');
  await page.goto('reasoning/r1-style-rl/');
  await expect(page.locator('#interview .qi[data-qid="r1-aha"]')).toContainText('「Thinking budget：预算控制与 budget forcing」那一页');
  await page.goto('alignment-rl/grpo-variants/');
  await expect(page.locator('#interview .qi[data-qid="grpo-dapo"]')).toContainText('「Thinking budget：预算控制与 budget forcing」那一页');
});
