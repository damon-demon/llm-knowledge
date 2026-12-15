import { expect, test } from '@playwright/test';
import { topic } from './content';

test('module page lists topic cards', async ({ page }) => {
  await page.goto('transformer/');
  await expect(page.getByRole('heading', { level: 1, name: 'Transformer 架构' })).toBeVisible();
  const card = page.locator('article[data-topic="attention-variants"]');
  await expect(card).toBeVisible();
  await expect(card).toContainText(`${topic('attention-variants').questions.length} 道面试题 · 含手撕`);
  await expect(card.getByRole('link', { name: 'MHA / MQA / GQA / MLA' })).toHaveAttribute('href', /transformer\/attention-variants\/$/);
});

test('read mode shows key points; test mode hides them until clicked', async ({ page }) => {
  await page.goto('transformer/');
  const card = page.locator('article[data-topic="attention-variants"]');
  const points = card.locator('.kp ul');
  await expect(points).toBeVisible();
  await expect(card.locator('.card__summary')).toBeVisible();

  await page.getByRole('button', { name: '自测' }).click();
  await expect(points).toBeHidden();
  await expect(card.locator('.card__summary')).toBeHidden();
  await card.getByText('点击显示要点').click();
  await expect(points).toBeVisible();
});

test('coding module aggregates topics that contain 手撕 questions', async ({ page }) => {
  await page.goto('coding/');
  await expect(page.getByRole('heading', { name: '其他模块中的手撕' })).toBeVisible();
  await expect(page.locator('article[data-topic="attention-variants"]')).toBeVisible();
});
