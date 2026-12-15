import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'transformer/qk-norm/';

test('the QK-norm explorer: standard attention collapses as the norms grow, QK-norm does not move', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const plain = (v: string) => fig.locator(`[data-qkx="plain"] [data-v="${v}"]`);
  const norm = (v: string) => fig.locator(`[data-qkx="norm"] [data-v="${v}"]`);
  // 初始 ‖q‖·‖k‖ = 64 = d：两排完全一样
  await expect(fig.locator('.qkx')).toHaveAttribute('data-np', '64');
  await expect(fig.locator('.qkx__bar')).toHaveCount(16);
  await expect(fig.locator('.qkx__row--norm .qkx__bar[data-hl="norm"]')).toHaveCount(8);
  await expect(plain('h')).toHaveText('1.406');
  await expect(norm('h')).toHaveText('1.406');

  const np = fig.getByRole('slider', { name: '‖q‖·‖k‖' });
  await np.focus();
  await np.press('ArrowRight'); // 128
  await expect(np).toHaveAttribute('aria-valuetext', '128');
  await expect(plain('h')).toHaveText('0.629');
  await expect(plain('max')).toHaveText('0.825');
  await expect(norm('h')).toHaveText('1.406');
  await np.press('End'); // 1024：几乎 one-hot
  await expect(plain('h')).toHaveText('0.000');
  await expect(plain('logit')).toHaveText('38.40');
  await expect(norm('logit')).toHaveText('2.40');
  await np.press('Home'); // 8：比 QK-norm 还平
  await expect(plain('h')).toHaveText('2.066');
  expect(errors).toEqual([]);
});

test('the RMSNorm line lights up the QK-norm bars', async ({ page }, info) => {
  await page.goto(URL);
  await hydrate(page, 'figure.viz-explorable');
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/attention_basics.py');
  const line = code.locator('.ac__ln[data-hl="norm"]');
  await expect(line).toHaveCount(1);
  await line.scrollIntoViewIfNeeded();
  await point(line.locator('span').first(), info.project.name === 'mobile');
  await expect(page.locator('.qkx__bar[data-hl-on]')).toHaveCount(8);
  await expect(page.locator('[data-hl-on]')).toHaveCount(9);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
