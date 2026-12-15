import { expect, test } from '@playwright/test';

const URL = 'transformer/attention-variants/';

test('the visual section sits between intuition and derivation', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导']);
  await expect(page.locator('h2[data-label="02 // visual"]')).toHaveText('图示');
  await expect(page.locator('nav.toc a', { hasText: '图示' })).toHaveCount(1);
});

test('four panels show how query heads share K/V, with the cache on one scale', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.hsc');
  await expect(fig.locator('.hsc__name')).toHaveText(['MHA', 'MQA', 'GQA', 'MLA']);
  // [query head, KV 方块, latent 条, 条宽比例]；MLA 的那个 KV 方块是共享的解耦 RoPE key
  const expected: Record<string, [number, number, number, number]> = {
    MHA: [8, 8, 0, 1],
    MQA: [8, 1, 0, 0.125],
    GQA: [8, 2, 0, 0.25],
    MLA: [8, 1, 1, 0.28125],
  };
  for (const [name, [q, kv, lat, ratio]] of Object.entries(expected)) {
    const panel = fig.locator(`[data-hsc-panel="${name}"]`);
    await expect(panel.locator('.hsc__q')).toHaveCount(q);
    await expect(panel.locator('.hsc__kv')).toHaveCount(kv);
    await expect(panel.locator('.hsc__lat')).toHaveCount(lat);
    await expect(panel.locator('.hsc__ln')).toHaveCount(8);
    const r = await panel.evaluate(
      (el) => el.querySelector('.hsc__fill')!.getBoundingClientRect().width / el.querySelector('.hsc__bar')!.clientWidth,
    );
    expect(r).toBeCloseTo(ratio, 2);
  }
  await expect(fig.locator('[data-hsc-panel="GQA"] svg')).toHaveAttribute('aria-label', 'GQA：8 个 query head，2 组 K/V');
  await expect(fig.locator('[data-hsc-panel="MLA"] svg')).toHaveAttribute('aria-label', 'MLA：8 个 query head，共享一个低秩 latent');
  await expect(fig.locator('[data-hsc-panel="MQA"] .hsc__val')).toHaveText('2·dh（1/8）');
  await expect(fig.locator('figcaption .katex').first()).toBeVisible();
});

test('panels form one row on desktop and a 2×2 grid on mobile without horizontal scroll', async ({ page }, info) => {
  await page.goto(URL);
  const tops = await page
    .locator('figure.hsc .hsc__panel')
    .evaluateAll((els) => els.map((e) => Math.round(e.getBoundingClientRect().top)));
  expect(tops).toHaveLength(4);
  if (info.project.name === 'mobile') {
    expect(tops[0]).toBe(tops[1]);
    expect(tops[2]).toBe(tops[3]);
    expect(tops[2]).toBeGreaterThan(tops[0]);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  } else {
    expect(new Set(tops).size).toBe(1);
  }
});

test('only comparison questions link back to the figure', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const link = page.locator('.qi[data-qid="attn-variants-why-gqa"] .qi__fig');
  await expect(link).toHaveText('↑ 回看图示对比');
  await expect(link).toHaveAttribute('href', '#图示');
  await link.click();
  await expect(page.locator('h2[data-key="visual"]')).toBeInViewport();
});

test('the quiz page has no figure links', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.locator('.qi').first()).toBeVisible();
  await expect(page.locator('.qi__fig')).toHaveCount(0);
});
