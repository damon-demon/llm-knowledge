import { expect, test } from '@playwright/test';
import { topic } from './content';

const URL = 'transformer/attention-variants/';

test('topic page shows header, badges and freshness', async ({ page }) => {
  await page.goto(URL);
  await expect(page.getByRole('heading', { level: 1, name: 'MHA / MQA / GQA / MLA' })).toBeVisible();
  await expect(page.getByText('未审核', { exact: true })).toHaveCount(topic('attention-variants').reviewed ? 0 : 1);
  await expect(page.locator('.topic-meta')).toContainText('内容更新于 2026-12');
});

test('body sections get numbered labels and math renders', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('h2[data-label="01 // intuition"]')).toHaveText('直觉');
  await expect(page.locator('h2[data-label="03 // derivation"]')).toHaveText('推导');
  expect(await page.locator('.katex').count()).toBeGreaterThan(3);
  await expect(page.locator('.callout--warn')).toBeVisible();
});

test('toc links to all sections', async ({ page }) => {
  await page.goto(URL);
  const toc = page.locator('nav.toc');
  for (const id of ['overview', 'interview', 'references']) {
    await expect(toc.locator(`a[href="#${id}"]`)).toHaveCount(1);
  }
  await expect(toc.locator('a', { hasText: '直觉' })).toHaveCount(1);
});

test('interview answers follow the read/test mode', async ({ page }) => {
  await page.goto(URL);
  const first = page.locator('#interview .qi__answer').first();
  await expect(first).toHaveAttribute('open', '');
  await page.getByRole('button', { name: '自测' }).click();
  await expect(first).not.toHaveAttribute('open', '');
  await expect(page.locator('#interview .qi')).toHaveCount(topic('attention-variants').questions.length);
});

test('references link to arXiv', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#references a[href="https://arxiv.org/abs/2305.13245"]')).toHaveCount(1);
});

test('KaTeX sub/superscripts render smaller than base text (CSS matches HTML)', async ({ page }) => {
  await page.goto(URL);
  const ratio = await page.evaluate(() => {
    const el = document.querySelector('.katex .msupsub .mord');
    const root = el?.closest('.katex');
    if (!el || !root) return null;
    return parseFloat(getComputedStyle(el).fontSize) / parseFloat(getComputedStyle(root).fontSize);
  });
  expect(ratio, '页面上应存在带上下标的公式').not.toBeNull();
  expect(ratio!).toBeLessThan(0.9);
});

test('section headings show a big number, a key label and a divider', async ({ page }) => {
  await page.goto(URL);
  const h = page.locator('h2[data-n="01"]');
  await expect(h).toHaveAttribute('data-key', 'intuition');
  const s = await h.evaluate((el) => ({
    before: getComputedStyle(el, '::before').content,
    after: getComputedStyle(el, '::after').content,
    border: getComputedStyle(el).borderTopWidth,
  }));
  expect(s.before).toBe('"01"');
  expect(s.after).toBe('"intuition"');
  expect(s.border).toBe('1px');
  await expect(page.locator('#interview h2')).toHaveAttribute('data-n', '05');
  await expect(page.locator('#references h2')).toHaveAttribute('data-n', '06');
});

test('overview is a TL;DR box', async ({ page }) => {
  await page.goto(URL);
  const box = page.locator('section#overview.tldr');
  await expect(box).toBeVisible();
  await expect(box.locator('h2.tldr__title')).toContainText('TL;DR');
  await expect(box.locator('h2.tldr__title')).toContainText('速览');
  expect(await box.evaluate((el) => getComputedStyle(el).borderTopWidth)).toBe('1px');
});
