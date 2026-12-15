import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'transformer/attention-basics/';

test('the SDPA explorer: the unscaled softmax saturates as d_k grows, the scaled one does not move', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const stage = fig.locator('.sdpax');
  const raw = (v: string) => fig.locator(`[data-sdpax="raw"] [data-v="${v}"]`);
  const scaled = (v: string) => fig.locator(`[data-sdpax="scaled"] [data-v="${v}"]`);
  // 初始 d_k = 64：两张 6 × 6 的 causal 热力图，各 21 个权重、15 个被 mask 的格子
  await expect(stage).toHaveAttribute('data-dk', '64');
  await expect(fig.locator('.viz-heat__cell:not(.viz-heat__cell--masked)')).toHaveCount(42);
  await expect(fig.locator('.viz-heat__cell--masked')).toHaveCount(30);
  await expect(raw('max')).toHaveText('0.964');
  await expect(raw('h')).toHaveText('0.114');
  await expect(scaled('max')).toHaveText('0.661');
  await expect(scaled('h')).toHaveText('0.833');

  const dk = fig.getByRole('slider', { name: 'head 维度 d_k' });
  await dk.focus();
  await dk.press('ArrowRight'); // d_k = 128
  await expect(dk).toHaveAttribute('aria-valuetext', '128');
  await expect(raw('max')).toHaveText('0.982');
  await expect(scaled('max')).toHaveText('0.661');
  await dk.press('Home'); // d_k = 1：缩放与不缩放相同
  await expect(stage).toHaveAttribute('data-dk', '1');
  await expect(raw('max')).toHaveText('0.661');
  await expect(raw('h')).toHaveText('0.833');
  await dk.press('End'); // d_k = 1024：几乎 one-hot
  await expect(raw('max')).toHaveText('1.000');
  expect(errors).toEqual([]);
});

test('the scaling line lights up the scaled weights, the mask lines light up the masked cells', async ({ page }, info) => {
  await page.goto(URL);
  await hydrate(page, 'figure.viz-explorable');
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/attention_basics.py');
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  const scale = code.locator('.ac__ln[data-hl="scale"]');
  await scale.scrollIntoViewIfNeeded();
  // 这一行上面有 💡，按钮挂在行尾；点行首的代码，别点到按钮上
  await point(scale.locator('span').first(), info.project.name === 'mobile');
  await expect(page.locator('.sdpax [data-hl="scale"][data-hl-on]')).toHaveCount(21);
  await expect(page.locator('.sdpax .viz-heat__cell--masked[data-hl-on]')).toHaveCount(0);

  const mask = code.locator('.ac__ln[data-hl="mask"]').first();
  await mask.scrollIntoViewIfNeeded();
  await point(mask.locator('span').first(), info.project.name === 'mobile');
  await expect(page.locator('.sdpax .viz-heat__cell--masked[data-hl-on]')).toHaveCount(30);
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('.sdpax [data-hl="scale"][data-hl-on]')).toHaveCount(0);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
