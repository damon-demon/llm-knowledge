import { expect, test } from '@playwright/test';

const ANSWER = '.qi[data-qid="attn-variants-gqa-expand"]';

test('code in answers is highlighted like the article code blocks', async ({ page }) => {
  await page.goto('transformer/attention-variants/');
  const pre = page.locator(`${ANSWER} pre.astro-code`);
  await expect(pre).toHaveCount(1);
  await expect(pre).toHaveAttribute('data-language', 'python');
  await expect(pre.locator('span[style*="--shiki-dark"]').first()).toBeAttached();
});

test('the quiz bank highlights answer code too', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.locator(`${ANSWER} pre.astro-code`)).toHaveCount(1);
});

test('answer code uses the dark palette in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto('transformer/attention-variants/');
  const token = page.locator(`${ANSWER} pre.astro-code span[style*="--shiki-dark"]`).first();
  const matches = await token.evaluate((el) => {
    const probe = document.createElement('span');
    probe.style.color = getComputedStyle(el).getPropertyValue('--shiki-dark').trim();
    document.body.append(probe);
    const want = getComputedStyle(probe).color;
    probe.remove();
    return getComputedStyle(el).color === want;
  });
  expect(matches).toBe(true);
});
