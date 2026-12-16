import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'alignment-rl/rl-scaling/';
const CODE = 'figure.ac';

test('the scaling explorer: the efficient recipe leads early, the higher ceiling wins late', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：甲 A = 0.65、B = 1.5、C_mid = 3.2k；乙 A = 0.55、B = 2、C_mid = 1k
  await expect(fig.locator('.rsc')).toHaveAttribute('data-a', '0.65');
  await expect(v('p-1k')).toHaveText('0.27');
  await expect(v('q-1k')).toHaveText('0.38');
  await expect(v('p-100k')).toHaveText('0.65');
  await expect(v('q-100k')).toHaveText('0.55');
  await expect(v('cross')).toHaveText('约 6.9k GPU 小时');
  await expect(v('lead')).toHaveText('；之前乙领先，之后甲领先');
  await expect(v('half')).toHaveText('0.425');
  await expect(fig.locator('.rsc__cross')).toHaveCount(1);

  const a = fig.getByRole('slider', { name: 'A', exact: true });
  await a.focus();
  await a.press('Home'); // A = 0.40（B、C_mid 不动）：甲的上限比乙低，再也追不上
  await expect(a).toHaveAttribute('aria-valuetext', '0.40');
  await expect(v('cross')).toHaveText('100 到 100k 之间不相交');
  await expect(v('lead')).toHaveText('，乙一直领先');
  await expect(fig.locator('.rsc__cross')).toHaveCount(0);

  await a.press('End'); // A = 0.80
  const b = fig.getByRole('slider', { name: 'B', exact: true });
  await b.focus();
  await b.press('Home'); // B = 0.5：曲线很平，起步更早、到顶更晚
  await expect(b).toHaveAttribute('aria-valuetext', '0.5');
  const m = fig.getByRole('slider', { name: 'C_mid', exact: true });
  await m.focus();
  await m.press('End'); // C_mid = 32k
  await expect(m).toHaveAttribute('aria-valuetext', '32k');
  await expect(v('cross')).toHaveText('约 482 和 62k GPU 小时');
  await expect(fig.locator('.rsc__cross')).toHaveCount(2);
  await expect(v('half')).toHaveText('0.500');
  expect(errors).toEqual([]);
});

test('the three linked lines of the code light up the curve, the asymptote and the half point', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const [k, n] of [['curve', 2], ['asym', 3], ['mid', 3]] as const) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`svg [data-hl="${k}"][data-hl-on]`), k).toHaveCount(1);
    // 曲线只有图里一条；渐近线和 C_mid 还各有读数的一行
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(n);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/rl_scaling.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def scaling_curve(c, a, b, c_mid, r0):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the loss aggregation and RLVR pages point here', async ({ page }) => {
  await page.goto('alignment-rl/loss-aggregation/');
  await expect(page.locator('.article')).toContainText('「RL scaling：ProRL 与 ScaleRL」那一页');
  await page.goto('alignment-rl/rlvr/');
  await expect(page.locator('.article')).toContainText('「RL scaling：ProRL 与 ScaleRL」那一页');
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
