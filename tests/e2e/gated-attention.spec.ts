import { expect, test } from '@playwright/test';
import { expectFiguresFit, point } from './viz-helpers';

const URL = 'transformer/gated-attention/';

test('without a gate the first token takes 57% of the weight, with a gate 17%', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('.cmp__name')).toHaveText(['标准 attention', '加输出门']);
  const base = fig.locator('[data-cmp-panel="标准 attention"]');
  const gated = fig.locator('[data-cmp-panel="加输出门"]');
  await expect(base.locator('[data-v="sink"]')).toHaveText('57%');
  await expect(gated.locator('[data-v="sink"]')).toHaveText('17%');
  for (const panel of [base, gated]) {
    await expect(panel.locator('.viz-heat__cell:not(.viz-heat__cell--masked)')).toHaveCount(21);
    await expect(panel.locator('.viz-heat__focus[data-hl="sink"]')).toHaveCount(1);
  }
  // 无门：6 根门值条都是满格；有门：每个位置一个门值
  await expect(base.locator('.gh__gate--off[data-g="1"]')).toHaveCount(6);
  await expect(gated.locator('.gh__gate[data-hl="gate"]')).toHaveCount(6);
  await expect(gated.locator('.gh__gate[data-g="0.07"]')).toHaveCount(1);
  await expect(fig.locator('tbody tr').first().locator('td').first()).toHaveText('57%');
});

test('pointing at the gate column lights up the gate bars and the two gate lines in the code', async ({ page }, info) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/gated_attention.py');
  await expect(code.locator('.ac__ln[data-hl="gate"]')).toHaveCount(2);
  const cell = page.locator('figure.cmp tbody td[data-hl="gate"]').first();
  await point(cell, info.project.name === 'mobile');
  await expect(page.locator('.gh__gate[data-hl-on]')).toHaveCount(6);
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(2);

  const sink = page.locator('figure.cmp tbody td[data-hl="sink"]').first();
  await point(sink, info.project.name === 'mobile');
  await expect(page.locator('.viz-heat__focus[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('.gh__gate[data-hl-on]')).toHaveCount(0);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
