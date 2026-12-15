import { expect, test } from '@playwright/test';

test('search finds topics by English keyword', async ({ page }) => {
  await page.goto('search/?q=GQA');
  // 其他知识点也会提到 GQA，排序可能变；只要求 attention-variants 在结果里
  await expect(page.locator('[data-search-results] a[href$="/transformer/attention-variants/"]')).toHaveCount(1);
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
