import { expect, test, type Locator } from '@playwright/test';

const URL = 'transformer/attention-variants/';
// 这道题的答案含一段代码和两段文字，在桌面和手机宽度下都明显超过 4 行
const LONG = '#interview .qi[data-qid="attn-variants-gqa-expand"]';

const overflow = (answer: Locator) => answer.evaluate((el) => el.scrollHeight - el.clientHeight);

test('long answers are clamped in read mode and toggle on click', async ({ page }) => {
  await page.goto(URL);
  const qi = page.locator(LONG);
  await expect(qi).toHaveAttribute('data-clamp', 'on');
  const more = qi.locator('[data-more]');
  await expect(more).toBeVisible();
  await expect(more).toHaveText('展开全文 ↓');
  expect(await overflow(qi.locator('.answer'))).toBeGreaterThan(10);

  await more.click();
  await expect(qi).toHaveAttribute('data-expanded', 'true');
  await expect(more).toHaveText('收起 ↑');
  expect(await overflow(qi.locator('.answer'))).toBeLessThanOrEqual(1);

  await more.click();
  await expect(qi).not.toHaveAttribute('data-expanded', 'true');
  await expect(more).toHaveText('展开全文 ↓');
});

test('the expand button is visible exactly on clamped answers', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator(LONG)).toHaveAttribute('data-clamp', 'on');
  const rows = await page.locator('#interview .qi').evaluateAll((els) =>
    els.map((el) => ({
      clamped: el.getAttribute('data-clamp') === 'on',
      button: !(el.querySelector('[data-more]') as HTMLElement).hidden,
    })),
  );
  expect(rows).toHaveLength(5);
  for (const r of rows) expect(r.button).toBe(r.clamped);
});

test('test mode reveals the full answer without a button', async ({ page }) => {
  await page.goto(URL);
  await page.getByRole('button', { name: '自测' }).click();
  const qi = page.locator(LONG);
  await qi.locator('summary').click();
  await expect(qi.locator('.answer')).toBeVisible();
  await expect(qi.locator('[data-more]')).toBeHidden();
  expect(await overflow(qi.locator('.answer'))).toBeLessThanOrEqual(1);
});

test('random mode reveals the full answer without a button', async ({ page }) => {
  await page.goto('quiz/#random');
  await page.getByLabel('手撕', { exact: true }).check();
  await page.getByRole('button', { name: '开始', exact: true }).click();
  await page.locator('[data-rand-reveal]').click();
  const slot = page.locator('[data-rand-slot]');
  await expect(slot.locator('.answer')).toBeVisible();
  await expect(slot.locator('[data-more]')).toHaveCount(0);
  await expect(slot.locator('.qi')).not.toHaveAttribute('data-clamp', 'on');
  expect(await overflow(slot.locator('.answer'))).toBeLessThanOrEqual(1);
});
