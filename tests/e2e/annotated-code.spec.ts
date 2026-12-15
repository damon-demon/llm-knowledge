import { expect, test } from '@playwright/test';

const URL = 'transformer/attention-variants/';
const CODE = 'figure.ac';

test('the implementation section shows the tested solution without annotations', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('h2[data-label="04 // implementation"]')).toHaveText('手撕');
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/attention_variants.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def gqa_attention(q, k, v, causal=True):');
  await expect(code.locator('.ac__code')).not.toContainText('@hl');
  await expect(code.locator('.ac__code')).not.toContainText('@step');
  await expect(code.locator('.ac__code')).not.toContainText('import torch');
  await expect(code.locator('.ac__ln[data-hl="expand"]')).toHaveCount(2);
  // Shiki 上色：亮色主题的颜色写在 style 里
  await expect(code.locator('.ac__ln span[style*="--shiki-dark"]').first()).toBeVisible();
});

test('the copy button copies the displayed code', async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.goto(URL);
  const btn = page.locator(`${CODE} [data-ac-copy]`);
  await btn.click();
  await expect(btn).toHaveText('已复制');
  const text = await page.evaluate(() => navigator.clipboard.readText());
  expect(text.startsWith('def gqa_attention(q, k, v, causal=True):\n')).toBe(true);
  expect(text).toContain('k = k.repeat_interleave(H // G, dim=1)  # (B, H, T, D)\n');
  expect(text).not.toMatch(/@hl|@step|⚠|💡/);
  await expect(btn).toHaveText('复制代码', { timeout: 3000 });
});

test('⚠️ and 💡 markers expand their notes', async ({ page }) => {
  await page.goto(URL);
  const mark = page.locator(`${CODE} .ac__mark--warn`);
  await expect(mark).toHaveCount(1);
  const note = page.locator(`${CODE} .ac__note--warn`);
  await expect(note).toBeHidden();
  await mark.click();
  await expect(note).toBeVisible();
  await expect(note).toContainText('不能用');
  await expect(note.locator('code').first()).toHaveText('repeat_interleave');
  await expect(mark).toHaveAttribute('aria-expanded', 'true');
  await mark.click();
  await expect(note).toBeHidden();
  await page.locator(`${CODE} .ac__mark--ask`).click();
  await expect(page.locator(`${CODE} .ac__note--ask`)).toBeVisible();
});

test('test mode hides the numbered steps until revealed, and hides them again on the next switch', async ({ page }) => {
  await page.goto(URL);
  const step1 = page.locator(`${CODE} .ac__seg[data-step="1"]`);
  const reveal1 = page.locator(`${CODE} [data-ac-reveal][aria-controls$="-s1"]`);
  await expect(step1).toBeVisible();
  await expect(reveal1).toBeHidden();

  await page.getByRole('button', { name: '自测' }).click();
  await expect(page.locator(`${CODE} .ac__seg[data-step="0"]`)).toBeVisible();
  await expect(step1).toBeHidden();
  await expect(page.locator(`${CODE} .ac__seg[data-step="2"]`)).toBeHidden();
  await expect(reveal1).toHaveText('第 1 步：把每组 K/V 复制给相邻的 H/G 个 query head · 点击显示');
  await reveal1.click();
  await expect(step1).toBeVisible();
  await expect(reveal1).toBeHidden();
  await expect(page.locator(`${CODE} .ac__seg[data-step="2"]`)).toBeHidden();

  await page.getByRole('button', { name: '阅读' }).click();
  await page.getByRole('button', { name: '自测' }).click();
  await expect(step1).toBeHidden();
  await expect(reveal1).toBeVisible();
});

test('revealing a step keeps keyboard focus inside the code', async ({ page }, info) => {
  test.skip(info.project.name === 'mobile', 'keyboard only');
  await page.goto(URL);
  await page.getByRole('button', { name: '自测' }).click();
  const step1 = page.locator(`${CODE} .ac__seg[data-step="1"]`);
  const reveal1 = page.locator(`${CODE} [data-ac-reveal][aria-controls$="-s1"]`);
  await reveal1.focus();
  await page.keyboard.press('Enter');
  await expect(step1).toBeVisible();
  await expect(step1).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(step1.locator('.ac__mark--warn')).toBeFocused();
});

test('code lines and the figure highlight each other', async ({ page }, info) => {
  await page.goto(URL);
  const line = page.locator(`${CODE} .ac__ln[data-hl="expand"]`).first();
  const links = page.locator('figure.cmp .cmp__panels [data-hl="expand"]');
  await expect(links).toHaveCount(24); // MHA、MQA、GQA 各 8 条连线；MLA 的虚线不参与
  if (info.project.name === 'mobile') await line.tap();
  else await line.hover();
  await expect(page.locator('figure.cmp .cmp__panels [data-hl-on]')).toHaveCount(24);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toHaveCount(2);

  const kvCell = page.locator('figure.cmp tbody td[data-hl="kv"]').first();
  if (info.project.name === 'mobile') await kvCell.tap();
  else await kvCell.hover();
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toHaveText('G = k.shape[1]');
});

test('the code block scrolls inside itself on mobile', async ({ page }, info) => {
  test.skip(info.project.name !== 'mobile', 'mobile only');
  await page.goto(URL);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  const scroll = await page.locator(`${CODE} .ac__code`).evaluate((el) => el.scrollWidth - el.clientWidth);
  expect(scroll).toBeGreaterThan(0);
});
