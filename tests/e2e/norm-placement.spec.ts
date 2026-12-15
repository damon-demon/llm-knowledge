import { expect, test } from '@playwright/test';
import { expectFiguresFit, point } from './viz-helpers';

const URL = 'transformer/norm-placement/';

test('four block diagrams: where the LN sits, and how the residual RMS grows with depth', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('.cmp__name')).toHaveText(['Post-LN', 'Pre-LN', 'Sandwich-LN', 'Peri-LN']);
  await expect(fig.locator('.cmp__from')).toHaveText(['norm 移进分支', '子层输出也归一化', '2025 年命名']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('恒等路径上');
  const cases = [
    { name: 'Post-LN', ln: 1, skip: 3, own: 'post', end: '1.00' },
    { name: 'Pre-LN', ln: 1, skip: 2, own: 'pre', end: '9.92' },
    { name: 'Sandwich-LN', ln: 2, skip: 2, own: 'peri', end: '5.00' },
    { name: 'Peri-LN', ln: 2, skip: 2, own: 'peri', end: '5.00' },
  ];
  for (const c of cases) {
    const panel = fig.locator(`[data-cmp-panel="${c.name}"]`);
    await expect(panel.locator('.nb__ln[data-hl="ln"]'), c.name).toHaveCount(c.ln);
    await expect(panel.locator('.nb__f'), c.name).toHaveCount(1);
    await expect(panel.locator('.viz-arrow[data-hl="skip"]'), c.name).toHaveCount(c.skip);
    await expect(panel.locator('.nb__curve'), c.name).toHaveCount(3);
    await expect(panel.locator(`.nb__curve--own.nb__curve--${c.own}[data-hl="depth"]`), c.name).toHaveCount(1);
    await expect(panel.locator('[data-v="end"]'), c.name).toHaveText(c.end);
  }
  // 两道对比题都链回这张图
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(2);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(2);
});

test('pointing at a table column lights up the matching part of all four diagrams', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  const table = page.locator('figure.cmp tbody');
  await point(table.locator('td[data-hl="ln"]').first(), mobile);
  await expect(page.locator('.nb__ln[data-hl-on]')).toHaveCount(6);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('.nb .viz-arrow[data-hl-on]')).toHaveCount(0);

  await point(table.locator('td[data-hl="skip"]').first(), mobile);
  await expect(page.locator('.nb .viz-arrow[data-hl-on]')).toHaveCount(9);
  await expect(page.locator('.nb__ln[data-hl-on]')).toHaveCount(0);

  await point(table.locator('td[data-hl="depth"]').first(), mobile);
  await expect(page.locator('.nb__curve--own[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('.nb__curve[data-hl-on]')).toHaveCount(4);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
