import { expect, test } from '@playwright/test';
import { expectFiguresFit, point } from './viz-helpers';

const URL = 'transformer/hyper-connections-attnres/';

test('standard residual rows sum to 1..6, AttnRes rows sum to 1, the mHC matrix stays doubly stochastic', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('.cmp__name')).toHaveText(['标准残差', 'mHC', 'AttnRes']);
  await expect(fig.locator('.cmp__from')).toHaveText(['加宽成 n 条流', '沿深度做 softmax']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('权重');
  const res = fig.locator('[data-cmp-panel="标准残差"]');
  const mhc = fig.locator('[data-cmp-panel="mHC"]');
  const attn = fig.locator('[data-cmp-panel="AttnRes"]');
  for (const panel of [res, attn]) {
    await expect(panel.locator('.viz-heat__cell:not(.viz-heat__cell--masked)')).toHaveCount(21);
    await expect(panel.locator('.viz-heat__cell--masked')).toHaveCount(15);
  }
  await expect(res.locator('[data-v="rows"]')).toHaveText('1 2 3 4 5 6');
  await expect(attn.locator('[data-v="rows"]')).toHaveText('都是 1');
  await expect(mhc.locator('.viz-heat__cell')).toHaveCount(32);
  await expect(mhc.locator('[data-v="sums"]')).toHaveText('都是 1');
  await expect(mhc.locator('[data-v="s1"]')).toHaveText('0.80');
  await expect(mhc.locator('[data-v="s6"]')).toHaveText('0.26');
  // 标准残差的权重写死，不和代码联动
  await expect(res.locator('[data-hl]')).toHaveCount(0);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the implementation has three steps; the two Sinkhorn lines light up the mHC matrices, the softmax line the AttnRes matrix', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/hyper_connections_attnres.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def sinkhorn(logits, iters=20):');
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(4); // 第 0 段加 3 步
  await expect(code.locator('.ac__code')).not.toContainText('def sigmoid');
  await expect(code.locator('.ac__ln[data-hl="ds"]')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl="depth"]')).toHaveCount(1);

  const ds = code.locator('.ac__ln[data-hl="ds"]').first();
  await ds.scrollIntoViewIfNeeded();
  await point(ds.locator('span').first(), mobile);
  await expect(page.locator('[data-cmp-panel="mHC"] .viz-heat__cell[data-hl-on]')).toHaveCount(32);
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('[data-cmp-panel="AttnRes"] [data-hl-on]')).toHaveCount(0);

  const depth = code.locator('.ac__ln[data-hl="depth"]');
  await depth.scrollIntoViewIfNeeded();
  await point(depth.locator('span').first(), mobile);
  await expect(page.locator('[data-cmp-panel="AttnRes"] .viz-heat__cell[data-hl-on]')).toHaveCount(21);
  await expect(page.locator('[data-hl-on]')).toHaveCount(22);
});

test('HC and MSAR are explained on this page, KDA points to the deltanet-family page, LN points to the norm placement page', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-hc', '#gl-msar']) {
    await expect(page.locator(id)).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`)).toHaveCount(0);
  }
  await expect(page.locator('#gl-kda')).toHaveCount(1);
  await expect(page.locator('#gl-kda .gl-pop__link')).toHaveAttribute('href', /\/architectures\/deltanet-family\/$/);
  await expect(page.locator('#gl-ln .gl-pop__link')).toHaveAttribute('href', /\/transformer\/norm-placement\/$/);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
