import { expect, test } from '@playwright/test';
import { moduleQuestionCount } from './content';

test('bank mode groups questions by type', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.getByRole('tab', { name: '题库模式' })).toHaveAttribute('aria-selected', 'true');
  // 每种出现过的题型一组，计数是全部题目数（具体数字由 samples.spec.ts 检查）
  const questions = page.locator('#bank-root .qi');
  const types = await questions.evaluateAll((els) => new Set(els.map((el) => (el as HTMLElement).dataset.type)).size);
  await expect(page.locator('[data-bank-group]')).toHaveCount(types);
  await expect(page.locator('[data-bank-count]')).toHaveText(String(await questions.count()));
  // 每道题底部都有「去知识点详解」链接，指向 /<模块>/<知识点>/
  await expect(page.locator('#bank-root .qi .qi__src').first()).toHaveAttribute('href', /\/[a-z0-9-]+\/[a-z0-9-]+\/$/);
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
  await expect(page.locator('[data-bank-count]')).toHaveText(String(moduleQuestionCount('transformer')));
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
