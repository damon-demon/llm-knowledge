import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'alignment-rl/entropy-collapse/';
const CODE = 'figure.ac';

test('the clip explorer: a rare token gains little room, a likely one has no limit', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：DAPO 的例子，p_old = 0.01、ε_low = 0.2、ε_high = 0.28
  await expect(fig.locator('.chx')).toHaveAttribute('data-p', '0.01');
  await expect(v('up')).toHaveText('0.0128');
  await expect(v('up-state')).toHaveText('，只比 p_old 高 0.0028');
  await expect(v('down')).toHaveText('0.0080');
  await expect(v('sym')).toHaveText('0.0120');

  const p = fig.getByRole('slider', { name: 'p_old' });
  await p.focus();
  await p.press('End'); // p_old = 0.99
  await expect(p).toHaveAttribute('aria-valuetext', '0.99');
  await expect(v('up')).toHaveText('1.2672');
  await expect(v('up-state')).toHaveText('，不小于 1，等于不限');
  await expect(fig.locator('.chx__bound--high .chx__dot')).toHaveAttribute('cy', '22');
  for (let i = 0; i < 9; i++) await p.press('ArrowLeft'); // p_old = 0.90
  await expect(p).toHaveAttribute('aria-valuetext', '0.90');
  await expect(v('up')).toHaveText('1.1520');
  await expect(v('down')).toHaveText('0.7200');
  await expect(v('sym')).toHaveText('1.0800');

  const hi = fig.getByRole('slider', { name: 'ε_high' });
  await hi.focus();
  await hi.press('Home'); // ε_high = 0.10：0.9 的 token 也受限了
  await expect(hi).toHaveAttribute('aria-valuetext', '0.10');
  await expect(v('up')).toHaveText('0.9900');
  await expect(v('up-state')).toHaveText('，只比 p_old 高 0.0900');
  const lo = fig.getByRole('slider', { name: 'ε_low' });
  await lo.focus();
  await lo.press('End'); // ε_low = 0.40
  await expect(v('down')).toHaveText('0.5400');
  expect(errors).toEqual([]);
});

test('the two bound lines of the code light up their line in the figure and their readout', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const k of ['high', 'low']) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`.chx__bound--${k}[data-hl-on]`), k).toHaveCount(1);
    await expect(fig.locator(`.chx__row[data-chx="${k}"][data-hl-on]`), k).toHaveCount(1);
    // 边界线和它的点（一个 <g>）+ 读数的一行 + 代码行
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(3);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/entropy_collapse.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def clip_bounds(p_old, eps_low=0.2, eps_high=0.28):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the GRPO variants page points here from its DAPO question', async ({ page }) => {
  await page.goto('alignment-rl/grpo-variants/');
  await expect(page.locator('#interview .qi[data-qid="grpo-dapo"]')).toContainText('「熵塌缩与 clip-higher」那一页');
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
