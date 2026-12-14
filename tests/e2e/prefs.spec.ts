import { expect, test } from '@playwright/test';

test('mode toggle switches and persists across reloads', async ({ page }) => {
  await page.goto('./');
  const html = page.locator('html');
  await expect(html).toHaveAttribute('data-mode', 'read');
  await page.getByRole('button', { name: '自测' }).click();
  await expect(html).toHaveAttribute('data-mode', 'test');
  await page.reload();
  await expect(html).toHaveAttribute('data-mode', 'test');
  await expect(page.getByRole('button', { name: '自测' })).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('button', { name: '阅读' })).toHaveAttribute('aria-pressed', 'false');
});

test('theme toggle switches and persists across reloads', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light' });
  await page.goto('./');
  const html = page.locator('html');
  await expect(html).toHaveAttribute('data-theme', 'light');
  await page.getByRole('button', { name: '切换暗色主题' }).click();
  await expect(html).toHaveAttribute('data-theme', 'dark');
  await page.reload();
  await expect(html).toHaveAttribute('data-theme', 'dark');
});

test('theme follows the system preference on first visit', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto('./');
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
});
