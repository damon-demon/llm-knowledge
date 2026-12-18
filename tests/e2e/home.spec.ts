import { expect, test } from '@playwright/test';
import { tileText } from './content';

test('home shows 22 modules in 5 groups', async ({ page }) => {
  await page.goto('./');
  await expect(page.locator('section[data-group]')).toHaveCount(5);
  await expect(page.locator('[data-module]')).toHaveCount(22);
  await expect(page.locator('section[data-group="foundations"] h2')).toHaveText('基础层');
});

test('module with content is a link with stats', async ({ page }) => {
  await page.goto('./');
  const tile = page.locator('a[data-module="transformer"]');
  await expect(tile).toBeVisible();
  await expect(tile).toHaveAttribute('href', /transformer\/$/);
  await expect(tile).toContainText(tileText('transformer'));
});

test('module without content is greyed out and not a link', async ({ page }) => {
  await page.goto('./');
  const tile = page.locator('[data-module="papers"]');
  await expect(tile).toContainText('待补充');
  await expect(page.locator('a[data-module="papers"]')).toHaveCount(0);
});
