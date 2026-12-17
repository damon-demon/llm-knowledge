import { expect, test } from '@playwright/test';

const URL = 'transformer/attention-variants/';
// TTFT、TPOT 来自 attn-variants-decode-bound 答案里指向 prefill-decode 的一句；最后两个来自最后一道题（attn-variants-mla-qk-norm）
const TERMS = ['MHA', 'MQA', 'GQA', 'MLA', 'KV', 'RoPE', 'BF16', 'TP', 'TTFT', 'TPOT', 'QK', 'RMS'];

test('the TL;DR box lists every abbreviation on the page in order of appearance', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#overview .abbrs__label')).toHaveText('本页缩写');
  await expect(page.locator('#overview .abbrs dt')).toHaveText(TERMS);
  await expect(page.locator('#overview .abbrs dd').first()).toHaveText('Multi-Head Attention 多头注意力');
});

test('each abbreviation is marked once, at its first occurrence outside the TL;DR box', async ({ page }) => {
  await page.goto(URL);
  for (const term of TERMS) await expect(page.locator(`.gl[data-term="${term}"]`)).toHaveCount(1);
  await expect(page.locator('.prose .gl[data-term="MHA"]')).toHaveCount(1);
  await expect(page.locator('#interview .gl[data-term="BF16"]')).toHaveCount(1);
  await expect(page.locator('#overview .gl')).toHaveCount(0);
  await expect(page.locator(':is(h1, h2, h3, a, code, pre, .katex) .gl')).toHaveCount(0);
});

test('clicking an abbreviation opens its full name; Escape and outside clicks close it', async ({ page }) => {
  await page.goto(URL);
  const term = page.locator('.prose .gl[data-term="MHA"]');
  const pop = page.locator('#gl-mha');
  await expect(pop).toBeHidden();
  await expect(pop).toHaveAttribute('data-pagefind-ignore');
  await term.click();
  await expect(pop).toBeVisible();
  await expect(pop).toContainText('Multi-Head Attention');
  await expect(pop).toContainText('多头注意力');
  await expect(pop).toContainText('每个 query head 都有自己独立的一组 K/V');
  await page.keyboard.press('Escape');
  await expect(pop).toBeHidden();
  await term.click();
  await expect(pop).toBeVisible();
  await page.mouse.click(4, 300);
  await expect(pop).toBeHidden();
});

test('an open popover sits below its term and inside the viewport', async ({ page }) => {
  await page.goto(URL);
  const vw = page.viewportSize()!.width;
  for (const term of ['MHA', 'BF16', 'RoPE']) {
    const btn = page.locator(`.gl[data-term="${term}"]`);
    await btn.scrollIntoViewIfNeeded();
    await btn.click();
    const pop = page.locator(`#gl-${term.toLowerCase()}`);
    await expect(pop).toBeVisible();
    const b = (await btn.boundingBox())!;
    const p = (await pop.boundingBox())!;
    expect(p.y).toBeGreaterThanOrEqual(b.y + b.height - 1);
    expect(p.x).toBeGreaterThanOrEqual(0);
    expect(p.x + p.width).toBeLessThanOrEqual(vw);
    await page.keyboard.press('Escape');
  }
});

test('the popover stays inside the viewport when its term sits at the right edge', async ({ page }) => {
  await page.goto(URL);
  await page.evaluate(() => {
    const btn = document.querySelector('.prose .gl[data-term="MHA"]')!;
    const p = document.createElement('p');
    p.style.textAlign = 'right';
    p.append(btn);
    document.querySelector('.prose')!.prepend(p);
  });
  await page.locator('.gl[data-term="MHA"]').click();
  const p = (await page.locator('#gl-mha').boundingBox())!;
  expect(p.x).toBeGreaterThanOrEqual(0);
  expect(p.x + p.width).toBeLessThanOrEqual(page.viewportSize()!.width);
});

test('the quiz page does not mark abbreviations', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.locator('.qi').first()).toBeVisible();
  await expect(page.locator('.gl')).toHaveCount(0);
});
