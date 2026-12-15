import { expect, test } from '@playwright/test';
import { expectFiguresFit, point } from './viz-helpers';

const URL = 'transformer/weight-tying/';

test('untied: W_E and W_U, 14.98 亿 parameters; tied: the output matrix is W_Eᵀ, 12.36 亿', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('.cmp__name')).toHaveText(['不共享', '共享']);
  await expect(fig.locator('.cmp__from')).toHaveText(['W_U = W_Eᵀ']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('嵌入相关的参数');
  const untied = fig.locator('[data-cmp-panel="不共享"]');
  const tied = fig.locator('[data-cmp-panel="共享"]');
  await expect(untied.locator('.tbk__mat .viz-block__label')).toHaveText(['W_U（d×V）', 'W_E（V×d）']);
  await expect(tied.locator('.tbk__mat .viz-block__label')).toHaveText(['W_Eᵀ（d×V）', 'W_E（V×d）']);
  await expect(untied.locator('.tbk__tie')).toHaveCount(0);
  await expect(tied.locator('.tbk__tie')).toContainText('同一个矩阵');
  await expect(untied.locator('.tbk__seg')).toHaveCount(3);
  await expect(tied.locator('.tbk__seg')).toHaveCount(2);
  await expect(untied.locator('.tbk__seg-pct')).toHaveText(['17.5%', '17.5%', '64.9%']);
  await expect(tied.locator('.tbk__seg-pct')).toHaveText(['21.3%', '78.7%']);
  await expect(untied.locator('[data-v="total"]')).toHaveText('14.98 亿');
  await expect(untied.locator('[data-v="share"]')).toHaveText('35.1%');
  await expect(tied.locator('[data-v="total"]')).toHaveText('12.36 亿');
  await expect(tied.locator('[data-v="share"]')).toHaveText('21.3%');
  // 这一页没有手撕；对比题链回图示
  await expect(page.locator('figure.ac')).toHaveCount(0);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the embedding column lights up the vocabulary-sized matrices and their segments in both panels', async ({ page }, info) => {
  await page.goto(URL);
  await point(page.locator('figure.cmp tbody td[data-hl="emb"]').first(), info.project.name === 'mobile');
  await expect(page.locator('[data-cmp-panel="不共享"] [data-hl-on]')).toHaveCount(4);
  await expect(page.locator('[data-cmp-panel="共享"] [data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('.tbk__layers[data-hl-on], .tbk__seg--layers[data-hl-on]')).toHaveCount(0);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
