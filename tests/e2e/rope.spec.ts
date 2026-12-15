import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'position-encoding/rope/';

test('the RoPE explorer rotates every pair and q·k only depends on m − n', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const delta = fig.locator('[data-ropec="delta"]');
  const dot = fig.locator('[data-ropec="dot"]');
  const fastest = fig.locator('[data-pair="0"] .ropec__hand--q');
  // 初始值 m = 6、n = 2：q·k = cos 4 + cos 0.4 + cos 0.04 + cos 0.004
  await expect(fig.locator('.ropec__dial')).toHaveCount(4);
  await expect(delta).toHaveText('m − n = 4');
  await expect(dot).toHaveText('q·k = 2.267');
  await expect(fastest).toHaveAttribute('data-angle', '6');

  const m = fig.getByLabel('query 位置 m');
  await m.focus();
  await m.press('ArrowRight'); // m = 7
  await expect(m).toHaveAttribute('aria-valuetext', '7');
  await expect(fastest).toHaveAttribute('data-angle', '7');
  await expect(fig.locator('[data-pair="3"] .ropec__hand--q')).toHaveAttribute('data-angle', '0.007');
  await expect(delta).toHaveText('m − n = 5');
  await expect(dot).toHaveText('q·k = 3.160');

  const n = fig.getByLabel('key 位置 n');
  await n.focus();
  await n.press('ArrowRight'); // n = 3：m − n 回到 4，q·k 也回到原值
  await expect(delta).toHaveText('m − n = 4');
  await expect(dot).toHaveText('q·k = 2.267');

  await n.press('Home'); // n = 0
  await m.focus();
  await m.press('Home'); // m = 0：两根指针重合
  await expect(dot).toHaveText('q·k = 4.000');
  expect(errors).toEqual([]);
});

test('the frequency line in the code lights up the four frequencies in the figure', async ({ page }, info) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/position-encoding/rope.py');
  await expect(code.locator('.ac__ln[data-hl="rot"]')).toHaveCount(2);
  const line = code.locator('.ac__ln[data-hl="freq"]');
  await expect(line).toHaveCount(1);
  await line.scrollIntoViewIfNeeded();
  await point(line, info.project.name === 'mobile');
  await expect(line).toHaveAttribute('data-hl-on', '');
  await expect(page.locator('.ropec__freq[data-hl-on]')).toHaveCount(4);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
