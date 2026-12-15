import { expect, test } from '@playwright/test';

test('bank mode groups questions by type', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.getByRole('tab', { name: '题库模式' })).toHaveAttribute('aria-selected', 'true');
  await expect(page.locator('[data-bank-group]')).toHaveCount(4);
  await expect(page.locator('[data-bank-count]')).toHaveText('5');
  await expect(page.locator('#bank-root .qi .qi__src').first()).toHaveAttribute('href', /transformer\/attention-variants\/$/);
});

test('search narrows the list and hides empty groups', async ({ page }) => {
  await page.goto('quiz/');
  await page.getByLabel('搜索题目').fill('repeat_interleave');
  await expect(page.locator('[data-bank-count]')).toHaveText('1');
  await expect(page.locator('#bank-root .qi:visible')).toHaveCount(1);
  await expect(page.locator('#bank-root .qi:visible')).toHaveAttribute('data-qid', 'attn-variants-gqa-expand');
  await expect(page.locator('[data-bank-group]:visible')).toHaveCount(1);
});

test('module filter keeps matching questions', async ({ page }) => {
  await page.goto('quiz/');
  await page.getByLabel('按模块筛选').selectOption('transformer');
  await expect(page.locator('[data-bank-count]')).toHaveText('5');
});

test('answers follow read/test mode in bank', async ({ page }) => {
  await page.goto('quiz/');
  const first = page.locator('#bank-root .qi__answer').first();
  await expect(first).toHaveAttribute('open', '');
  await page.getByRole('button', { name: '自测' }).click();
  await expect(first).not.toHaveAttribute('open', '');
});

test('bank group headings carry an English key label', async ({ page }) => {
  await page.goto('quiz/');
  const h = page.locator('[data-bank-group] h2').first();
  await expect(h).toHaveAttribute('data-key', 'concept');
  expect(await h.evaluate((el) => getComputedStyle(el).borderTopWidth)).toBe('1px');
});
