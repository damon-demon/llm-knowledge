import { expect, test, type Page } from '@playwright/test';
import { topic } from './content';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/chain-of-thought/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('direct answering has one column on the serial path; CoT has three, joined by write-back arrows', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['直接回答', 'CoT']);
  const direct = panel(page, '直接回答');
  await expect(direct.locator('.cot__cell--path')).toHaveCount(4);
  await expect(direct.locator('.cot__out')).toHaveText(['391']);
  await expect(direct.locator('.cot__back')).toHaveCount(0);
  await expect(direct.locator('[data-v="depth"]')).toHaveText('4');
  await expect(direct.locator('[data-v="tokens"]')).toHaveText('1');
  const cot = panel(page, 'CoT');
  await expect(cot.locator('.cot__in')).toHaveText(['23×', '17=', '230', '161']);
  await expect(cot.locator('.cot__out')).toHaveText(['230', '161', '391']);
  await expect(cot.locator('.cot__cell--path')).toHaveCount(12);
  await expect(cot.locator('.cot__back')).toHaveCount(2);
  await expect(cot.locator('[data-v="depth"]')).toHaveText('12');
  await expect(cot.locator('.cot__row').first()).toHaveText('答案之前的串行深度：12 层（4 × 3）');
  await expect(cot.locator('[data-v="tokens"]')).toHaveText('3');
});

test('pointing at a cell on the path lights the serial path in both panels and the depth column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'CoT').locator('.cot__cell--path').first(), info.project.name === 'mobile');
  // 直接回答 4 个方块 + 1 行读数，CoT 12 个方块 + 2 个写回箭头 + 1 行读数
  await expect(page.locator('.cmp__panels [data-hl="depth"][data-hl-on]')).toHaveCount(20);
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(20);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('串行深度');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(2);
});

test('pointing at a generated token lights the generated tokens and the FLOPs column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'CoT').locator('.cot__out').last(), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="tokens"][data-hl-on]')).toHaveCount(6);
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(6);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('生成的 FLOPs');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(2);
});

test('the path, the arrows and the generated tokens keep the accent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const cot = panel(page, 'CoT');
  expect(await cot.locator('.cot__line').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await cot.locator('.cot__out').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await cot.locator('.cot__cell--path .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await cot.locator('[data-v="depth"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the panels sit side by side on desktop and stack on mobile, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, '直接回答').locator('.cmp__panel').boundingBox())!;
  const b = (await panel(page, 'CoT').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') expect(b.y).toBeGreaterThan(a.y + a.height - 1);
  else expect(Math.abs(b.y - a.y)).toBeLessThan(1);
  await expectFiguresFit(page);
});

test('the reasoning module is clickable from the home page and lists this topic', async ({ page }) => {
  await page.goto('./');
  await page.locator('a[data-module="reasoning"]').click();
  await expect(page).toHaveURL(/\/reasoning\/$/);
  await expect(page.getByRole('heading', { level: 1, name: 'Reasoning' })).toBeVisible();
  const card = page.locator('article[data-topic="chain-of-thought"]');
  await expect(card).toContainText(`${topic('chain-of-thought').questions.length} 道面试题`);
  await expect(card).not.toContainText('含手撕');
  await expect(card.getByRole('link', { name: 'Chain-of-Thought：为什么一步一步想有用' })).toHaveAttribute('href', /reasoning\/chain-of-thought\/$/);
});
