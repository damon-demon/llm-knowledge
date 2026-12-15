import { expect, test } from '@playwright/test';
import { expectFiguresFit } from './viz-helpers';

const URL = 'transformer/residual-stream/';

test('the figure: four sublayers read the stream through a norm and add back, a logit lens, and the unrolled path lengths', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.rsf');
  await expect(fig.locator('.rsf__sub')).toHaveCount(4);
  await expect(fig.locator('.rsf__ln')).toHaveCount(4);
  await expect(fig.locator('.rsf__add')).toHaveCount(4);
  await expect(fig.locator('.rsf__f .viz-block__label')).toHaveText(['Attn 1', 'FFN 1', 'Attn L', 'FFN L']);
  await expect(fig.locator('.rsf__lens')).toContainText('logit lens');
  await expect(fig.locator('.rsf__bar')).toHaveCount(65);
  await expect(fig.locator('[data-v="peak"]')).toHaveText('32');
  await expect(fig.locator('[data-v="mid"]')).toHaveText('74.0%');
  await expect(fig.locator('[data-v="grad"]')).toHaveText('21');
  await expect(fig.locator('[data-v="short"]')).toHaveText('95.3%');
  // 这一页的图不是对比图，没有对比题
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(0);
});

test('LN points to the norm placement page', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-ln .gl-pop__link')).toHaveAttribute('href', /\/transformer\/norm-placement\/$/);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
