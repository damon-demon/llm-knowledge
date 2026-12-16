import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/self-consistency/';
const CODE = 'figure.ac';

test('the vote explorer: voting climbs when the right answer is the mode and sinks when a wrong one is', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：p = 0.30、q = 0.20、N = 10
  await expect(fig.locator('.vtx')).toHaveAttribute('data-q', '0.20');
  await expect(v('vote')).toHaveText('0.658');
  await expect(v('pass1')).toHaveText('0.300');
  await expect(v('cover')).toHaveText('0.972');
  await expect(v('limit')).toHaveText('1');

  const q = fig.getByRole('slider', { name: 'q（错误）', exact: true });
  await q.focus();
  await q.press('End'); // q = 0.40 > p：错误答案是众数
  await expect(q).toHaveAttribute('aria-valuetext', '0.40');
  await expect(v('vote')).toHaveText('0.353');
  await expect(v('cover')).toHaveText('0.972'); // pass@N 只取决于 p
  await expect(v('limit')).toHaveText('0');
  const n = fig.getByRole('slider', { name: 'N', exact: true });
  await n.focus();
  await n.press('End'); // N = 40
  await expect(v('vote')).toHaveText('0.224');
  await expect(fig.locator('[data-vtx="limit"]')).toContainText('错误答案是众数');

  await q.focus();
  await q.press('Home'); // q = 0：没有集中的错误答案
  await expect(v('limit')).toHaveText('1');
  await expect(v('vote')).toHaveText('1.000');
  expect(errors).toEqual([]);
});

test('the two linked lines of the code light up the vote curve and the pass@N curve with their readouts', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const [k, text] of [['vote', 'acc += comb(n, c)'], ['cover', 'return 1 - (1 - p) ** n']] as const) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(1);
    await expect(line, k).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`svg [data-hl="${k}"][data-hl-on]`), k).toHaveCount(1);
    await expect(fig.locator(`.vtx__row[data-hl="${k}"][data-hl-on]`), k).toHaveCount(1);
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(3);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/self_consistency.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def group_answers(answers):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 第 1 步之前的 def 一行也是一段
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「RLVR：可验证奖励的 RL」那一页');
});

test('the vote curve keeps the accent colour and the reference lines stay secondary in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  expect(await fig.locator('.vtx__vote .vtx__curve').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--accent'));
  expect(await fig.locator('.vtx__cover .vtx__curve').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--text-2'));
  expect(await fig.locator('.vtx__pass1').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--text-2'));
  expect(await fig.locator('[data-v="vote"]').evaluate((el) => getComputedStyle(el).color)).toBe(await tokenColor(page, '--accent'));
});

test('the explorer and its legend fit on desktop and mobile', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  await expect(fig.locator('.vtx__legend text')).toHaveText(['多数投票', 'pass@N', 'pass@1']);
  await expect(fig.getByRole('slider')).toHaveCount(3);
  await expectFiguresFit(page);
});
