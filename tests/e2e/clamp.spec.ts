import { expect, test, type Locator } from '@playwright/test';
import { topic } from './content';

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
  await expect(more).toHaveAttribute('aria-expanded', 'true');
  expect(await overflow(qi.locator('.answer'))).toBeLessThanOrEqual(1);

  await more.click();
  await expect(qi).not.toHaveAttribute('data-expanded', 'true');
  await expect(more).toHaveText('展开全文 ↓');
  await expect(more).toHaveAttribute('aria-expanded', 'false');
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
  expect(rows).toHaveLength(topic('attention-variants').questions.length);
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

test('exactly four lines are not clamped, five lines are', async ({ page }) => {
  await page.goto(URL);
  const qi = page.locator('#interview .qi[data-qid="attn-variants-decode-bound"]');
  const body = qi.locator('.answer__body');
  await body.evaluate((el) => { el.innerHTML = '<p>一<br>二<br>三<br>四</p>'; });
  await expect(qi).not.toHaveAttribute('data-clamp', 'on');
  await expect(qi.locator('[data-more]')).toBeHidden();
  await body.evaluate((el) => { el.innerHTML = '<p>一<br>二<br>三<br>四<br>五</p>'; });
  await expect(qi).toHaveAttribute('data-clamp', 'on');
  await expect(qi.locator('[data-more]')).toBeVisible();
});

test('a clamped answer shows three full lines of content', async ({ page }) => {
  await page.goto(URL);
  const qi = page.locator(LONG);
  await expect(qi).toHaveAttribute('data-clamp', 'on');
  const lines = await qi.locator('.answer').evaluate((el) => {
    const cs = getComputedStyle(el);
    const content = el.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
    return content / parseFloat(getComputedStyle(el.querySelector('.answer__body')!).lineHeight);
  });
  expect(lines).toBeGreaterThan(2.95);
  expect(lines).toBeLessThan(3.05);
});

test('random mode strips clamp state cloned from a measured bank', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.locator('#bank-root .qi[data-qid="attn-variants-gqa-expand"]')).toHaveAttribute('data-clamp', 'on');
  await page.getByRole('tab', { name: '随机模式' }).click();
  await page.getByLabel('手撕', { exact: true }).check();
  await page.getByRole('button', { name: '开始', exact: true }).click();
  await page.locator('[data-rand-reveal]').click();
  const slot = page.locator('[data-rand-slot]');
  await expect(slot.locator('.answer')).toBeVisible();
  await expect(slot.locator('[data-more]')).toHaveCount(0);
  await expect(slot.locator('.qi')).not.toHaveAttribute('data-clamp', 'on');
  expect(await slot.locator('.answer').evaluate((el) => el.scrollHeight - el.clientHeight)).toBeLessThanOrEqual(1);
});

test('no ResizeObserver loop errors on load', async ({ page }) => {
  await page.addInitScript(() => {
    (window as unknown as { __roErrors: number }).__roErrors = 0;
    window.addEventListener('error', (e) => {
      if (String(e.message).includes('ResizeObserver')) (window as unknown as { __roErrors: number }).__roErrors++;
    });
  });
  await page.goto(URL);
  await expect(page.locator(LONG)).toHaveAttribute('data-clamp', 'on');
  await page.waitForTimeout(300);
  expect(await page.evaluate(() => (window as unknown as { __roErrors: number }).__roErrors)).toBe(0);
});

test('keyboard focus inside a clamped answer shows it in full and leaves no stray scroll', async ({ page }) => {
  await page.goto(URL);
  const qi = page.locator('.qi[data-qid="attn-variants-why-gqa"]');
  const answer = qi.locator('.answer');
  const clamped = (await qi.getAttribute('data-clamp')) === 'on';
  test.skip(!clamped, 'answer is not clamped at this viewport width (only the mobile project exercises this)');
  const btn = answer.locator('.gl[data-term="TP"]');
  await btn.focus();
  expect(await btn.evaluate((el) => el.matches(':focus-visible'))).toBe(true);
  expect(await overflow(answer)).toBeLessThanOrEqual(1);
  await btn.evaluate((el) => (el as HTMLElement).blur());
  expect(await answer.evaluate((el) => el.scrollTop)).toBe(0);
  expect(await overflow(answer)).toBeGreaterThan(10);
});
