import { expect, test } from '@playwright/test';

const URL = 'transformer/attention-variants/';

test('the visual section sits between intuition and derivation', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('h2[data-label="02 // visual"]')).toHaveText('图示');
  await expect(page.locator('nav.toc a', { hasText: '图示' })).toHaveCount(1);
});

test('four panels show how query heads share K/V, with the cache on one scale', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('.cmp__name')).toHaveText(['MHA', 'MQA', 'GQA', 'MLA']);
  // [query head, KV 方块, latent 条, 连线, 条宽比例]；MLA 的那个 KV 方块是共享的解耦 RoPE key
  const expected: Record<string, [number, number, number, number, number]> = {
    MHA: [8, 8, 0, 8, 1],
    MQA: [8, 1, 0, 8, 0.125],
    GQA: [8, 2, 0, 8, 0.25],
    MLA: [8, 1, 1, 8, 0.28125],
  };
  for (const [name, [q, kv, lat, links, ratio]] of Object.entries(expected)) {
    const panel = fig.locator(`[data-cmp-panel="${name}"]`);
    await expect(panel.locator('circle.viz-head')).toHaveCount(q);
    await expect(panel.locator('.hs__kv')).toHaveCount(kv);
    await expect(panel.locator('.hs__latent')).toHaveCount(lat);
    await expect(panel.locator('.viz-arrow')).toHaveCount(links);
    const r = await panel.locator('.hs').evaluate(
      (el) => el.querySelector('.hs__fill')!.getBoundingClientRect().width / el.querySelector('.hs__bar')!.clientWidth,
    );
    expect(r).toBeCloseTo(ratio, 2);
  }
  await expect(fig.locator('[data-cmp-panel="GQA"] svg')).toHaveAttribute('aria-label', 'GQA：8 个 query head，2 组 K/V');
  await expect(fig.locator('[data-cmp-panel="MLA"] svg')).toHaveAttribute('aria-label', 'MLA：8 个 query head，共享一个低秩 latent');
  await expect(fig.locator('[data-cmp-panel="MQA"] .hs__val')).toHaveText('2·dh（1/8）');
  await expect(fig.locator('figcaption .katex').first()).toBeVisible();
});

test('labeled arrows connect neighbouring panels on desktop and are hidden in the mobile grid', async ({ page }, info) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('.cmp__arrow:visible')).toHaveCount(info.project.name === 'mobile' ? 0 : 3);
  await expect(fig.locator('.cmp__from')).toHaveText(['全部共享 1 组', '放宽到 G 组', '改为压缩 K/V']);
});

test('the dimension table lists every variant and highlights the key columns', async ({ page }) => {
  await page.goto(URL);
  const table = page.locator('figure.cmp table.cmp__table');
  await expect(table.locator('tbody th')).toHaveText(['MHA', 'MQA', 'GQA', 'MLA']);
  await expect(table.locator('thead th.cmp__key')).toHaveText(['KV head 数', '每 token、每层缓存']);
  await expect(table.locator('tbody td.cmp__key')).toHaveCount(8);
  await expect(table.locator('tbody tr').nth(2).locator('td').nth(2)).toHaveText('1/4');
});

test('panels form one row on desktop and a 2×2 grid on mobile without horizontal scroll', async ({ page }, info) => {
  await page.goto(URL);
  const boxes = await page
    .locator('figure.cmp .cmp__panel')
    .evaluateAll((els) => els.map((e) => { const r = e.getBoundingClientRect(); return { top: Math.round(r.top), left: Math.round(r.left) }; }));
  expect(boxes).toHaveLength(4);
  if (info.project.name === 'mobile') {
    expect(boxes[0].top).toBe(boxes[1].top);
    expect(boxes[2].top).toBe(boxes[3].top);
    expect(boxes[2].top).toBeGreaterThan(boxes[0].top);
    expect(boxes[2].left).toBe(boxes[0].left);
    expect(boxes[1].left).toBeGreaterThan(boxes[0].left);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  } else {
    expect(new Set(boxes.map((b) => b.top)).size).toBe(1);
    expect(await page.locator('.cmp__glyph').nth(1).evaluate((el) => getComputedStyle(el, '::before').content)).toBe('"→"');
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
