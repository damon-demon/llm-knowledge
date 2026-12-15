import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'transformer/rmsnorm-dyt/';
const CODE = 'figure.ac';

test('the implementation shows LayerNorm, RMSNorm and DyT in four steps with five notes', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/rmsnorm_dyt.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def sum_rows(a):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(3);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  // 均值、均方根、tanh 三行和图示联动；对比题链回图示
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the norm explorer: a bigger outlier shrinks every entry under LayerNorm and RMSNorm, DyT only squashes the outlier', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (row: string, key: string) => fig.locator(`[data-ndx="${row}"] [data-v="${key}"]`);
  // 初始：离群值 6，α = 1.0
  await expect(fig.locator('.ndx')).toHaveAttribute('data-out', '6');
  await expect(fig.locator('.ndx__bar')).toHaveCount(32);
  await expect(fig.locator('.ndx__clip')).toHaveText('6');
  await expect(v('ln', 'mean')).toHaveText('0.80');
  await expect(v('rms', 'rms')).toHaveText('2.19');
  await expect(v('rms', 'probe')).toHaveText('0.41');
  await expect(v('dyt', 'probe')).toHaveText('0.72');
  await expect(v('dyt', 'out')).toHaveText('1.00');

  const out = fig.getByRole('slider', { name: '离群值' });
  await out.focus();
  await out.press('End'); // 8
  await expect(out).toHaveAttribute('aria-valuetext', '8');
  await expect(v('rms', 'rms')).toHaveText('2.88');
  await expect(v('rms', 'probe')).toHaveText('0.31');
  await expect(v('ln', 'probe')).toHaveText('−0.06');
  await expect(v('dyt', 'probe')).toHaveText('0.72'); // DyT 逐元素计算，不受离群值影响
  await out.press('Home'); // 1：没有离群值
  await expect(v('rms', 'probe')).toHaveText('1.42');
  await expect(v('dyt', 'probe')).toHaveText('0.72');
  await expect(fig.locator('.ndx__clip')).toHaveCount(0);

  const alpha = fig.getByRole('slider', { name: 'DyT 的 α' });
  await alpha.focus();
  await alpha.press('End'); // 2.0：小的数也开始饱和
  await expect(alpha).toHaveAttribute('aria-valuetext', '2.0');
  await expect(v('dyt', 'probe')).toHaveText('0.95');
  await expect(v('rms', 'probe')).toHaveText('1.42');
  expect(errors).toEqual([]);
});

test('the mean, RMS and tanh lines of the code light up their rows of the figure', async ({ page }, info) => {
  await page.goto(URL);
  await hydrate(page, 'figure.viz-explorable');
  const code = page.locator('figure.ac');
  const cases = [
    { key: 'mean', row: 'ln', stat: 1 },
    { key: 'rms', row: 'rms', stat: 1 },
    { key: 'tanh', row: 'dyt', stat: 0 },
  ];
  for (const c of cases) {
    const line = code.locator(`.ac__ln[data-hl="${c.key}"]`);
    await expect(line, c.key).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(page.locator(`.ndx__row--${c.row} .ndx__bar[data-hl-on]`), c.key).toHaveCount(8);
    await expect(page.locator(`.ndx__stat--${c.key}[data-hl-on]`), c.key).toHaveCount(c.stat);
    // 8 根柱子 + 统计量的虚线（tanh 没有）+ 代码行
    await expect(page.locator('[data-hl-on]'), c.key).toHaveCount(9 + c.stat);
  }
});

test('test mode hides the LayerNorm backward step until revealed', async ({ page }) => {
  await page.goto(URL);
  const step2 = page.locator(`${CODE} .ac__seg[data-step="2"]`);
  const reveal2 = page.locator(`${CODE} [data-ac-reveal][aria-controls$="-s2"]`);
  await page.getByRole('button', { name: '自测' }).click();
  await expect(step2).toBeHidden();
  await expect(reveal2).toHaveText('第 2 步：LayerNorm 反向：x 同时出现在分子、均值和方差里，三条路径的梯度都要算上 · 点击显示');
  await reveal2.click();
  await expect(step2).toBeVisible();
  await expect(step2).toContainText('g.mean(axis=-1, keepdims=True)');
});

test('the glossary links LN to the norm-placement page and RMS to this page', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-ln .gl-pop__link')).toHaveAttribute('href', /\/transformer\/norm-placement\/$/);
  await page.goto('transformer/norm-placement/');
  await expect(page.locator('#gl-rms .gl-pop__link')).toHaveAttribute('href', /\/transformer\/rmsnorm-dyt\/$/);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
