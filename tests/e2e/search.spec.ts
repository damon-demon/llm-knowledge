import { expect, test } from '@playwright/test';

test('search finds topics by English keyword', async ({ page }) => {
  await page.goto('search/?q=GQA');
  await expect(page.locator('[data-search-results] a').first()).toHaveAttribute('href', /transformer\/attention-variants\/$/);
});

test('search finds topics by Chinese keyword', async ({ page }) => {
  await page.goto('search/?q=显存');
  await expect(page.locator('[data-search-results] li')).not.toHaveCount(0);
});

test('header search box submits to the search page', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name === 'mobile', '手机端头部只显示搜索图标');
  await page.goto('./');
  await page.getByRole('searchbox', { name: '搜索' }).fill('GQA');
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(/search\/\?q=GQA/);
  await expect(page.locator('[data-search-results] li')).not.toHaveCount(0);
});

test('unknown pages return the 404 page', async ({ page }) => {
  const res = await page.goto('does-not-exist/');
  expect(res?.status()).toBe(404);
  await expect(page.getByRole('heading', { name: '页面不存在' })).toBeVisible();
});
