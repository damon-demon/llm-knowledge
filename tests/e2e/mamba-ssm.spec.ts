import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'architectures/mamba-ssm/';
const CODE = 'figure.ac';
const TITLE = '「状态空间模型与 Mamba：选择性扫描与 SSD」那一页';

test('the scan explorer: the step of token 4 skips it at 0, forgets more as it grows, and clears the state with A = −2', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const w = (i: number, j: number) => fig.locator(`.viz-heat__cell[data-i="${i}"][data-j="${j}"]`);
  const slider = (name: string) => fig.getByRole('slider', { name, exact: true });
  await expect(fig.locator('.viz-heat__cell:not(.viz-heat__cell--masked)')).toHaveCount(36);
  await expect(fig.locator('.viz-heat__cell--masked')).toHaveCount(28);
  await expect(fig.locator('.viz-heat__label')).toHaveCount(16);
  await expect(slider('状态矩阵 A')).toHaveAttribute('aria-valuetext', '−0.5');
  await expect(slider('第 4 个 token 的 Δ')).toHaveAttribute('aria-valuetext', '2.00');
  await expect(v('a4')).toHaveText('0.368');
  await expect(v('b4')).toHaveText('1.264');
  await expect(v('far')).toHaveText('0.082');
  await expect(w(3, 2)).toHaveAttribute('data-w', '0.368'); // 只乘上 a₄
  await expect(w(7, 3)).toHaveAttribute('data-w', '0.368'); // 第 4 列不含 a₄：exp(−0.5 × 4 × 0.5)
  await expect(v('mode')).toContainText('忘得越多');
  await slider('第 4 个 token 的 Δ').focus();
  await slider('第 4 个 token 的 Δ').press('Home');
  await expect(slider('第 4 个 token 的 Δ')).toHaveAttribute('aria-valuetext', '0.00');
  await expect(v('a4')).toHaveText('1.000');
  await expect(v('b4')).toHaveText('0.000');
  await expect(v('far')).toHaveText('0.223');
  await expect(w(3, 2)).toHaveAttribute('data-w', '1');
  await expect(w(7, 3)).toHaveAttribute('data-w', '0.368');
  await expect(v('mode')).toContainText('被跳过');
  await slider('第 4 个 token 的 Δ').press('End');
  await expect(slider('第 4 个 token 的 Δ')).toHaveAttribute('aria-valuetext', '4.00');
  await expect(v('a4')).toHaveText('0.135');
  await expect(v('b4')).toHaveText('1.729');
  await expect(v('far')).toHaveText('0.030');
  await slider('状态矩阵 A').focus();
  await slider('状态矩阵 A').press('End');
  await expect(slider('状态矩阵 A')).toHaveAttribute('aria-valuetext', '−2.0');
  await expect(v('a4')).toHaveText('0.000');
  await expect(v('b4')).toHaveText('0.500');
  await expect(v('far')).toHaveText('0.000');
  await expect(v('mode')).toContainText('重新开始');
  expect(errors).toEqual([]);
});

test('pointing at a cell or a readout lights the mask, the outline or the readout and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  await point(fig.locator('.viz-heat__cell[data-i="5"][data-j="1"]'), mobile);
  // 36 个格子 + 代码一行
  await expect(fig.locator('.viz-heat__cell[data-hl-on]')).toHaveCount(36);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('L = torch.exp(torch.where(i[:, None] >= i[None, :], seg[:, None] - seg[None, :], -torch.inf))');
  await expect(page.locator('[data-hl-on]')).toHaveCount(37);
  await point(fig.locator('.ssx__row[data-hl="scan"]'), mobile);
  // 读数一行 + 外框 + 代码一行
  await expect(fig.locator('.ssx__cross[data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('h = A_bar[t] * h + B_bar[t] * x[t][:, None]');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(fig.locator('.ssx__row[data-hl="zoh"]'), mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('B_bar = (A_bar - 1) / A[None] * B[:, None, :]');
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
});

test('each linked line of the code lights its part of the figure', async ({ page }, info) => {
  await page.goto(URL);
  await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['zoh', 'B_bar = (A_bar - 1) / A[None] * B[:, None, :]', 2],
    ['scan', 'h = A_bar[t] * h + B_bar[t] * x[t][:, None]', 3],
    ['mask', 'L = torch.exp(torch.where(', 37],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/selective_ssm.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def zoh_discretize(delta, A, B):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(4); // 3 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「线性 attention：从核化到 RNN 形式」那一页');
});

test('the mask keeps the accent fill, the outline the text colour, and the readouts the accent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.viz-heat__cell:not(.viz-heat__cell--masked)').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.ssx__cross').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--text'));
  expect(await fig.locator('.ssx__cross').evaluate((el) => getComputedStyle(el).pointerEvents)).toBe('none');
  expect(await fig.locator('[data-v="far"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figures fit, linear-attention points here, and the glossary sends SSM and SSD here', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
  for (const id of ['#gl-ssm', '#gl-ssd']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  await expect(page.locator('#related a[href$="architectures/linear-attention/"]')).toHaveCount(1);
  await page.goto('architectures/linear-attention/');
  await expect(page.locator('#related a[href$="architectures/mamba-ssm/"]')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText(TITLE);
});

test('the architectures module lists mamba-ssm fifth, with code', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 5)).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared', 'linear-attention', 'mamba-ssm']);
  await expect(page.locator('article[data-topic="mamba-ssm"]')).toContainText('含手撕');
});
