import { expect, test } from '@playwright/test';
import { expectFiguresFit, point } from './viz-helpers';

const URL = 'transformer/glu-ffn/';
const CODE = 'figure.ac';

test('the implementation shows the ReLU FFN, the SwiGLU FFN and the hidden-size rule in three steps', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/glu_ffn.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def silu(x):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(4);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__code')).not.toContainText('init_swiglu');
  // gate、up、down 三行和图示联动；对比题链回图示
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('ReLU FFN and SwiGLU FFN: hidden size 4d versus 8d/3, both 8d² parameters', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('.cmp__name')).toHaveText(['ReLU FFN', 'SwiGLU FFN']);
  await expect(fig.locator('.cmp__from')).toHaveText(['加一路门']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('隐藏维度');
  const relu = fig.locator('[data-cmp-panel="ReLU FFN"]');
  const glu = fig.locator('[data-cmp-panel="SwiGLU FFN"]');
  await expect(relu.locator('.ffb__mat')).toHaveCount(2);
  await expect(glu.locator('.ffb__mat')).toHaveCount(3);
  await expect(relu.locator('[data-v="hidden"]')).toHaveText('4d');
  await expect(glu.locator('[data-v="hidden"]')).toHaveText('8d/3');
  for (const panel of [relu, glu]) await expect(panel.locator('[data-v="params"]')).toHaveText('8d²');
  // 只有 SwiGLU 有门：W_gate 和 SiLU
  await expect(relu.locator('[data-hl="gate"]')).toHaveCount(0);
  await expect(glu.locator('[data-hl="gate"]')).toHaveCount(2);
  await expect(relu.locator('.ffb__curve--own.ffb__curve--relu')).toHaveCount(1);
  await expect(glu.locator('.ffb__curve--own.ffb__curve--silu')).toHaveCount(1);
});

test('the gate column and the gate, up and down lines of the code light up the matching blocks', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  const code = page.locator('figure.ac');
  await point(page.locator('figure.cmp tbody td[data-hl="gate"]').first(), mobile);
  await expect(page.locator('.ffb [data-hl-on]')).toHaveCount(2);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveCount(1);
  // up、down：两边的升维矩阵、降维矩阵各一个，加上代码行
  for (const key of ['up', 'down']) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator(`.ffb__mat--${key}[data-hl-on]`), key).toHaveCount(2);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
  }
});

test('test mode hides the hidden-size rule until revealed', async ({ page }) => {
  await page.goto(URL);
  const step3 = page.locator(`${CODE} .ac__seg[data-step="3"]`);
  const reveal3 = page.locator(`${CODE} [data-ac-reveal][aria-controls$="-s3"]`);
  await page.getByRole('button', { name: '自测' }).click();
  await expect(step3).toBeHidden();
  await expect(reveal3).toHaveText('第 3 步：隐藏维度：先取 4d 的 2/3，让 3 个矩阵的参数量等于标准 FFN 的 2 个，再向上取整到 multiple_of 的倍数 · 点击显示');
  await reveal3.click();
  await expect(step3).toBeVisible();
  await expect(step3).toContainText('multiple_of * ((hidden + multiple_of - 1) // multiple_of)');
});

test('FFN and GLU point to this page from elsewhere, but not from here', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-ffn', '#gl-glu']) {
    await expect(page.locator(id)).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`)).toHaveCount(0);
  }
  await page.goto('transformer/norm-placement/');
  await expect(page.locator('#gl-ffn .gl-pop__link')).toHaveAttribute('href', /\/transformer\/glu-ffn\/$/);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
