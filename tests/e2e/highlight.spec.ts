import { expect, test } from '@playwright/test';

const URL = 'transformer/attention-variants/';

test('pointing at the KV column highlights the cached K/V in every panel', async ({ page }, info) => {
  await page.goto(URL);
  const cell = page.locator('figure.cmp tbody tr').nth(2).locator('td[data-hl="kv"]');
  const blocks = page.locator('figure.cmp .cmp__panels [data-hl="kv"]');
  await expect(blocks).toHaveCount(13); // 8 + 1 + 2 + (1 latent + 1 RoPE key)
  if (info.project.name === 'mobile') {
    await cell.tap();
  } else {
    await cell.hover();
  }
  await expect(page.locator('html')).toHaveAttribute('data-hl-active', '');
  await expect(page.locator('figure.cmp .cmp__panels [data-hl-on]')).toHaveCount(13);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveCount(1);
  // 其余联动元素变淡（有 0.15s 过渡，用 poll 等它结束）
  const q = page.locator('[data-cmp-panel="MHA"] circle[data-hl="q"]').first();
  await expect.poll(() => q.evaluate((el) => getComputedStyle(el).opacity)).toBe('0.25');
  if (info.project.name === 'mobile') {
    await cell.tap();
  } else {
    await page.mouse.move(2, 2);
  }
  await expect(page.locator('[data-hl-on]')).toHaveCount(0);
  await expect(page.locator('html')).not.toHaveAttribute('data-hl-active', '');
});

test('on touch screens, tapping blank space clears the highlight', async ({ page }, info) => {
  test.skip(info.project.name !== 'mobile', 'touch only');
  await page.goto(URL);
  await page.locator('[data-cmp-panel="GQA"] .hs__kv').first().tap();
  await expect(page.locator('[data-hl-on]').first()).toBeVisible();
  await page.locator('h1').tap();
  await expect(page.locator('[data-hl-on]')).toHaveCount(0);
});

test('a mouse click does not pin the highlight', async ({ page }, info) => {
  test.skip(info.project.name === 'mobile', 'mouse only');
  await page.goto(URL);
  const cell = page.locator('figure.cmp tbody td[data-hl="kv"]').first();
  await cell.click();
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(4);
  await page.mouse.move(2, 2);
  await expect(page.locator('[data-hl-on]')).toHaveCount(0);
});
