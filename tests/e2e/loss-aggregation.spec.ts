import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'alignment-rl/loss-aggregation/';
const CODE = 'figure.ac';

test('the weights explorer: GRPO splits evenly, DAPO and Dr. GRPO by length', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const all = async (m: string) => [await v(`${m}-tok-pos`).textContent(), await v(`${m}-tok-neg`).textContent(), await v(`${m}-sum-pos`).textContent(), await v(`${m}-sum-neg`).textContent()];
  // 初始：正确 400、错误 1600（本页的计算题）
  await expect(fig.locator('.agx')).toHaveAttribute('data-lens', '400,1600');
  await expect(fig.locator('.agx__bar')).toHaveCount(6);
  await expect(v('seq-tok-pos')).toHaveText('1.25');
  expect(await all('seq')).toEqual(['1.25', '0.31', '0.50', '0.50']);
  expect(await all('token')).toEqual(['0.50', '0.50', '0.20', '0.80']);
  expect(await all('const')).toEqual(['0.25', '0.25', '0.10', '0.40']);

  const neg = fig.getByRole('slider', { name: '错误回答的长度' });
  await neg.focus();
  await neg.press('End'); // 错误回答写满 2000
  await expect(neg).toHaveAttribute('aria-valuetext', '2000');
  await expect(v('token-tok-pos')).toHaveText('0.42');
  expect(await all('seq')).toEqual(['1.25', '0.25', '0.50', '0.50']);
  expect(await all('token')).toEqual(['0.42', '0.42', '0.17', '0.83']);
  expect(await all('const')).toEqual(['0.25', '0.25', '0.10', '0.50']);

  const pos = fig.getByRole('slider', { name: '正确回答的长度' });
  await pos.focus();
  await pos.press('End'); // 两条都是 2000：三行一样
  await expect(fig.locator('.agx')).toHaveAttribute('data-lens', '2000,2000');
  for (const m of ['seq', 'token', 'const']) expect(await all(m), m).toEqual(['0.25', '0.25', '0.50', '0.50']);
  await pos.press('Home'); // 正确 200：GRPO 的矩形最高
  await expect(pos).toHaveAttribute('aria-valuetext', '200');
  await expect(v('seq-tok-pos')).toHaveText('2.50');
  await expect(fig.locator('[data-agx="seq"] .agx__bar--pos')).toHaveAttribute('height', '44');
  expect(await all('token')).toEqual(['0.45', '0.45', '0.09', '0.91']);
  expect(errors).toEqual([]);
});

test('the three return lines of the code light up their row of bars and their readout', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const k of ['seq', 'token', 'const']) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`g[data-agx="${k}"][data-hl-on]`), k).toHaveCount(1);
    await expect(fig.locator(`.agx__row[data-agx="${k}"][data-hl-on]`), k).toHaveCount(1);
    // 一行矩形（一个 <g>）+ 读数的一行 + 代码行
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(3);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/loss_aggregation.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def sample_mean(per_token, mask):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the GRPO variants page points here from its comparison question', async ({ page }) => {
  await page.goto('alignment-rl/grpo-variants/');
  await expect(page.locator('#interview .qi[data-qid="grpo-compare"]')).toContainText('「token 级与序列级 loss 聚合」那一页');
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
