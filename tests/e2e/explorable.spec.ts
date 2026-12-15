import { expect, test } from '@playwright/test';

const URL = 'transformer/attention-variants/';

test('the KV cache explorer hydrates and recomputes as the sliders move', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = page.locator('figure.viz-explorable');
  await fig.scrollIntoViewIfNeeded();
  const val = (k: string) => fig.locator(`[data-kvx="${k}"] .kvx__val`);
  // 服务端渲染的初始值：G = 8、T = 4K，和"计算"题的答案一致
  await expect(val('mha')).toHaveText('2 GiB');
  await expect(val('cur')).toHaveText('512 MiB');
  await expect(val('mqa')).toHaveText('64 MiB');
  // client:visible：滚到可见后才加载脚本，astro-island 去掉 ssr 属性表示已水合
  await expect(page.locator('astro-island:has(figure.viz-explorable)')).not.toHaveAttribute('ssr', '');

  const g = fig.getByLabel('KV head 数 G');
  await g.focus();
  await expect(g).toHaveAttribute('aria-valuetext', '8');
  await g.press('ArrowLeft'); // G = 4
  await expect(g).toHaveAttribute('aria-valuetext', '4');
  await expect(fig.locator('[data-kvx="cur"] .kvx__name')).toHaveText('当前：G = 4');
  await expect(val('cur')).toHaveText('256 MiB');
  await g.press('Home'); // G = 1，与 MQA 相同
  await expect(val('cur')).toHaveText('64 MiB');

  const t = fig.getByLabel('序列长度 T');
  await t.focus();
  await t.press('End'); // T = 128K
  await expect(fig.locator('.viz-slider__value').nth(1)).toHaveText('128K');
  await expect(val('mha')).toHaveText('64 GiB');
  await expect(val('cur')).toHaveText('2 GiB');
  expect(errors).toEqual([]);
});

test('bars share one scale', async ({ page }) => {
  await page.goto(URL);
  const ratio = (k: string) =>
    page.locator(`[data-kvx="${k}"] .kvx__bar`).evaluate((el) => el.querySelector('.kvx__fill')!.getBoundingClientRect().width / el.clientWidth);
  expect(await ratio('mha')).toBeCloseTo(1, 2);
  expect(await ratio('cur')).toBeCloseTo(0.25, 2);
  expect(await ratio('mqa')).toBeCloseTo(1 / 32, 2);
});

test('sliders span the full width on mobile', async ({ page }, info) => {
  test.skip(info.project.name !== 'mobile', 'mobile layout only');
  await page.goto(URL);
  const fig = page.locator('figure.viz-explorable');
  const figWidth = await fig.evaluate((el) => el.clientWidth);
  for (const input of await fig.locator('input[type="range"]').all()) {
    const w = await input.evaluate((el) => el.getBoundingClientRect().width);
    expect(w).toBeGreaterThan(figWidth * 0.85);
  }
});
