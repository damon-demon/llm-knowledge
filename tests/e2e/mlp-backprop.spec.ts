import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'coding/mlp-backprop/';

test('the stepper runs 4 forward steps, then 5 backward steps', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const count = fig.locator('.viz-stepper__count');
  const graph = fig.locator('.mlpg');
  const now = fig.locator('.mlpg__node--now');
  const next = fig.getByRole('button', { name: '下一步 →' });
  await expect(count).toHaveText('1 / 9');
  await expect(graph).toHaveAttribute('data-pass', 'forward');
  await expect(now).toHaveAttribute('data-hl', 'z1');
  await expect(fig.locator('.mlpg__node--todo')).toHaveCount(8);

  for (let i = 0; i < 4; i++) await next.click();
  await expect(count).toHaveText('5 / 9');
  await expect(graph).toHaveAttribute('data-pass', 'backward');
  await expect(now).toHaveAttribute('data-hl', 'dz2');
  await expect(fig.locator('.mlpg__eq')).toContainText('dz₂ = (softmax(z₂) − Y) / B');

  await next.click(); // dW₂ 要用 forward 存下来的 h
  await expect(now).toHaveAttribute('data-hl', 'dw2');
  await expect(fig.locator('.mlpg__node--used')).toHaveAttribute('data-hl', 'h');

  for (let i = 0; i < 3; i++) await next.click();
  await expect(count).toHaveText('9 / 9');
  await expect(fig.locator('.mlpg__node--todo')).toHaveCount(0);
  await expect(next).toHaveAttribute('aria-disabled', 'true');
});

test('arrow keys step through the graph', async ({ page }, info) => {
  test.skip(info.project.name === 'mobile', 'keyboard only');
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const count = fig.locator('.viz-stepper__count');
  await fig.getByRole('button', { name: '下一步 →' }).focus();
  await page.keyboard.press('ArrowRight');
  await expect(count).toHaveText('2 / 9');
  await page.keyboard.press('ArrowLeft');
  await expect(count).toHaveText('1 / 9');
});

test('pointing at a line of the backward pass lights up its node in the graph', async ({ page }, info) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/coding/mlp_backprop.py');
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(9);
  const line = code.locator('.ac__ln[data-hl="dz1"]');
  await line.scrollIntoViewIfNeeded();
  // 这一行末尾有 💡 按钮，窄屏下行的正中间正好是按钮；点行首的代码，别点到按钮上
  await point(line.locator('span').first(), info.project.name === 'mobile');
  await expect(page.locator('.mlpg [data-hl="dz1"]')).toHaveAttribute('data-hl-on', '');
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
});

test('the node being computed keeps a readable label in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const label = fig.locator('.mlpg__node--now .viz-block__label');
  await expect(label).toHaveText('z₁');
  expect(await label.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
