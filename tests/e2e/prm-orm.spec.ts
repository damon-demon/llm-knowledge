import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'alignment-rl/prm-orm/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('ORM gives the solution one score, PRM gives every step one and labels them by rollouts', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['ORM', 'PRM']);
  await expect(page.locator('.sts__row--wrong')).toHaveCount(2);
  await expect(panel(page, 'ORM').locator('.sts__whole .viz-block__label')).toHaveText('整条解答一个分：0.10');
  await expect(panel(page, 'ORM').locator('.sts__bar')).toHaveCount(0);
  const prm = panel(page, 'PRM');
  await expect(prm.locator('.sts__score')).toHaveText(['0.95', '0.90', '0.20', '0.30', '0.25']);
  await expect(prm.locator('.sts__mc')).toHaveText(['7/8', '6/8', '1/8', '0/8', '0/8']);
  await expect(prm.locator('.sts__hard')).toHaveText(['✓', '✓', '✓', '✗', '✗']);
  await expect(prm.locator('.sts__hard--bad')).toHaveCount(1);
  await expect(prm.locator('.sts__agg .viz-block__label')).toHaveText('取 min：0.20，判为错');
});

test('pointing at a rollout count links the column, the table and the soft-label line', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'PRM').locator('.sts__mc').nth(2), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="mc"][data-hl-on]')).toHaveCount(5);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('标签从哪来');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['最终答案对不对', '人工、续写或 LLM 评审']);
  const line = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(line).toHaveCount(1);
  await expect(line).toContainText('soft = [s / n for s in success]');
});

test('pointing at the min box lights up the min line of the code', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'PRM').locator('.sts__agg'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(1);
  const line = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(line).toHaveCount(1);
  await expect(line).toContainText('return min(scores)');
});

test('the wrong step and the aggregate box stay readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const wrong = panel(page, 'PRM').locator('.sts__row--wrong .viz-block__label');
  await expect(wrong).toHaveText('步骤 3 ✗');
  expect(await wrong.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--warn-text'));
  const agg = panel(page, 'PRM').locator('.sts__agg .viz-block__label');
  expect(await agg.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
});

test('the panels sit side by side on desktop and stack on mobile, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const orm = (await panel(page, 'ORM').locator('.cmp__panel').boundingBox())!;
  const prm = (await panel(page, 'PRM').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') expect(prm.y).toBeGreaterThan(orm.y + orm.height - 1);
  else expect(Math.abs(prm.y - orm.y)).toBeLessThan(1);
  await expectFiguresFit(page);
});
