import { expect, test } from '@playwright/test';

test('keyboard focus shows an accent outline', async ({ page }, info) => {
  test.skip(info.project.name === 'mobile', 'keyboard only');
  await page.goto('./');
  await page.keyboard.press('Tab');
  const focused = page.locator(':focus');
  await expect(focused).toHaveCount(1);
  const s = await focused.evaluate((el) => ({ style: getComputedStyle(el).outlineStyle, width: getComputedStyle(el).outlineWidth }));
  expect(s).toEqual({ style: 'solid', width: '2px' });
});

test('text on the accent color stays readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto('./');
  const pressed = page.locator('.seg button[aria-pressed="true"]');
  expect(await pressed.evaluate((el) => getComputedStyle(el).color)).toBe('rgb(15, 17, 21)');
});

test('the 未审核 badge uses the darker warning text color', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light' });
  await page.goto('transformer/attention-variants/');
  expect(await page.locator('.badge--warn').evaluate((el) => getComputedStyle(el).color)).toBe('rgb(138, 92, 0)');
});
