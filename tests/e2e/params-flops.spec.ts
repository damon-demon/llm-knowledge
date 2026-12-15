import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'transformer/params-flops/';

test('the explorer starts at Llama 3 8B and four sliders turn it into Llama 2 7B', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (k: string) => fig.locator(`[data-v="${k}"]`);
  await expect(v('params')).toHaveText('80.30 亿');
  await expect(v('dff')).toHaveText('14336');
  await expect(v('flops')).toHaveText('5.79×10¹⁰');
  await expect(v('ctx')).toHaveText('22.2%');
  await expect(fig.locator('[data-pfx="ffn"] .pfx__val')).toHaveText('56.37 亿 · 70.2%');

  const slider = (name: string) => fig.getByRole('slider', { name, exact: true });
  await slider('词表 V').press('Home');
  await slider('KV head').press('End');
  await slider('FFN').press('ArrowLeft');
  await slider('序列长度 T').press('ArrowLeft');
  await expect(slider('FFN')).toHaveAttribute('aria-valuetext', 'SwiGLU 8d/3');
  await expect(v('params')).toHaveText('67.38 亿');
  await expect(v('dff')).toHaveText('11008');
  await expect(v('flops')).toHaveText('4.61×10¹⁰');
  await expect(v('ctx')).toHaveText('14.0%');
  // 只拉长上下文：参数不变，attention 那一项超过所有矩阵乘
  await slider('序列长度 T').press('End');
  await expect(v('params')).toHaveText('67.38 亿');
  await expect(v('ctx')).toHaveText('83.9%');
  expect(errors).toEqual([]);
});

test('each explorer row lights up the line in the implementation that counts it', async ({ page }, info) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/transformer/params_flops.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def count_params(cfg):');
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  for (const [key, n] of [['embed', 2], ['attn', 1], ['ffn', 1], ['ctx', 1]] as const) await expect(code.locator(`.ac__ln[data-hl="${key}"]`), key).toHaveCount(n);

  const fig = await hydrate(page, 'figure.viz-explorable');
  const mobile = info.project.name === 'mobile';
  await point(fig.locator('[data-pfx="ctx"] .pfx__name'), mobile);
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveText(/ctx = 12 \* L \* seq_len \* q/);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  // 两个词表矩阵共用一个 key，对应 embed = … 和 head = … 两行
  await point(fig.locator('[data-pfx="we"] .pfx__name'), mobile);
  await expect(fig.locator('.pfx__row[data-hl-on]')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveText([/embed = V \* d/, /head = 0 if cfg/]);
});

test('MFU is explained on this page; GQA still points to the attention variants page', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-mfu')).toHaveCount(1);
  await expect(page.locator('#gl-mfu .gl-pop__link')).toHaveCount(0);
  await expect(page.locator('#gl-gqa .gl-pop__link')).toHaveAttribute('href', /\/transformer\/attention-variants\/$/);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
