import { expect, test } from '@playwright/test';

const URL = 'transformer/attention-variants/';

test('topic page shows header, badges and freshness', async ({ page }) => {
  await page.goto(URL);
  await expect(page.getByRole('heading', { level: 1, name: 'MHA / MQA / GQA / MLA' })).toBeVisible();
  await expect(page.getByText('未审核', { exact: true })).toBeVisible();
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
  await expect(page.locator('#interview .qi')).toHaveCount(5);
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
