import { expect, test, type Locator } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'architectures/hybrid-architectures/';
const TITLE = '「混合架构：线性层与 attention 层怎么配比」那一页';
const FIG = 'figure.viz-explorable';

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

test('the explorable: 3 : 1 keeps a quarter of the KV cache with linear layers at any length, and SWA layers keep at most the window', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const slider = (name: string) => fig.getByRole('slider', { name, exact: true });
  const plot = fig.locator('.hyx');
  await expect(slider('配比')).toHaveAttribute('aria-valuetext', '3 : 1');
  await expect(slider('上下文长度')).toHaveAttribute('aria-valuetext', '128K');
  await expect(slider('另一种层')).toHaveAttribute('aria-valuetext', '线性层');
  await expect(plot).toHaveAttribute('data-t', '131072');
  await expect(fig.locator('.hyx__layer--full')).toHaveCount(6);
  await expect(fig.locator('.hyx__layer--linear')).toHaveCount(18);
  await expect(fig.locator('.hyx__layer--full').last()).toHaveAttribute('data-l', '23'); // 每 4 层里最后一层是 full attention
  await readouts(fig, { nfull: '6', full: '3.00 GiB', nother: '18', other: '18 MiB', saving: '75.0%' });
  await expect(fig.locator('.hyx__label').nth(2)).toHaveText('全 full attention 的 KV cache：12.00 GiB');
  await expect(fig.locator('.hyx__seg--full')).toHaveAttribute('data-w', '0.25');
  // 切到 SWA 层：18 层各存 4K 个 token
  await slider('另一种层').focus();
  await slider('另一种层').press('End');
  await expect(slider('另一种层')).toHaveAttribute('aria-valuetext', 'SWA 层');
  await expect(fig.locator('.hyx__layer--swa')).toHaveCount(18);
  await readouts(fig, { full: '3.00 GiB', other: '288 MiB', saving: '72.7%' });
  // 上下文 4K：窗口盖住整个上下文，SWA 层和 full attention 层存的一样多
  await slider('上下文长度').focus();
  await slider('上下文长度').press('Home');
  await expect(slider('上下文长度')).toHaveAttribute('aria-valuetext', '4K');
  await readouts(fig, { full: '96 MiB', other: '288 MiB', saving: '0.0%' });
  // 上下文 1M：SWA 混合接近线性混合
  await slider('上下文长度').press('End');
  await expect(slider('上下文长度')).toHaveAttribute('aria-valuetext', '1M');
  await readouts(fig, { full: '24.00 GiB', other: '288 MiB', saving: '74.7%' });
  await expect(fig.locator('.hyx__label').nth(2)).toHaveText('全 full attention 的 KV cache：96.00 GiB');
  await slider('另一种层').focus();
  await slider('另一种层').press('Home');
  await readouts(fig, { full: '24.00 GiB', other: '18 MiB', saving: '75.0%' });
  // 配比：5 : 1 是 4 层 full attention，两头是全 full attention 和没有 full attention
  await slider('配比').focus();
  await slider('配比').press('ArrowRight');
  await expect(slider('配比')).toHaveAttribute('aria-valuetext', '5 : 1');
  await readouts(fig, { nfull: '4', nother: '20', saving: '83.3%' });
  await slider('配比').press('End');
  await expect(slider('配比')).toHaveAttribute('aria-valuetext', '没有 full');
  await expect(plot).toHaveAttribute('data-r', 'none');
  await expect(fig.locator('.hyx__layer--full')).toHaveCount(0);
  await readouts(fig, { nfull: '0', nother: '24', other: '24 MiB', saving: '100.0%' });
  await slider('配比').press('Home');
  await expect(slider('配比')).toHaveAttribute('aria-valuetext', '0 : 1');
  await readouts(fig, { nfull: '24', full: '96.00 GiB', saving: '0.0%' });
  expect(errors).toEqual([]);
});

test('pointing at a layer, a bar segment or a readout lights the same kind of layer everywhere in the figure', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await point(fig.locator('.hyx__layer--full').first(), mobile);
  // full attention 的层块 + 条里主色的一段 + 第一行读数
  await expect(fig.locator('.hyx__layers--full[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.hyx__seg--full[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.hyx__row[data-hl-on] [data-v="full"]')).toHaveText('3.00 GiB');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(fig.locator('.hyx__row[data-hl="state"]'), mobile);
  // 线性层的层块 + 第二行读数
  await expect(fig.locator('.hyx__layers--linear[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  await fig.getByRole('slider', { name: '另一种层', exact: true }).focus();
  await fig.getByRole('slider', { name: '另一种层', exact: true }).press('End');
  await point(fig.locator('.hyx__seg--swa'), mobile);
  // SWA 的层块 + 条里绿色的一段 + 第二行读数
  await expect(fig.locator('.hyx__layers--swa[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.hyx__row[data-hl-on] [data-v="other"]')).toHaveText('288 MiB');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
});

test('full attention keeps the accent fill, linear and SWA layers their own colours, and the readouts the accent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const accent = await tokenColor(page, '--accent');
  const fill = (sel: string) => fig.locator(sel).first().evaluate((el) => getComputedStyle(el).fill);
  expect(await fill('.hyx__layer--full')).toBe(accent);
  expect(await fill('.hyx__seg--full')).toBe(accent);
  expect(await fill('.hyx__layer--linear')).toBe(await tokenColor(page, '--viz-latent'));
  expect(await fig.locator('[data-v="saving"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
  await fig.getByRole('slider', { name: '另一种层', exact: true }).focus();
  await fig.getByRole('slider', { name: '另一种层', exact: true }).press('End');
  expect(await fill('.hyx__layer--swa')).toBe(await tokenColor(page, '--ok'));
  expect(await fill('.hyx__seg--swa')).toBe(await tokenColor(page, '--ok'));
});

test('the figure fits, the labels stay inside the strip, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  const slider = fig.getByRole('slider', { name: '上下文长度', exact: true });
  await slider.focus();
  await slider.press('End'); // 1M：读数最长
  // 条和层块一样宽（310）；左对齐的标签不超过 310 − 3，上面两个标签加起来也不超过
  const widths = await fig.locator('.hyx__label').evaluateAll((els) => els.map((el) => (el as SVGTextContentElement).getComputedTextLength()));
  expect(widths).toHaveLength(4);
  for (const w of widths) expect(w).toBeLessThanOrEqual(310 - 3);
  expect(widths[0] + widths[1]).toBeLessThanOrEqual(310 - 3);
  await expect(page.locator('figure.ac')).toHaveCount(0); // 本页没有手撕
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「线性 attention：从核化到 RNN 形式」那一页');
  await expect(page.locator('.article')).toContainText('「Gated attention 与 attention sink」那一页');
});

test('the glossary sends SWA here, and the three linear pages and gated-attention point here', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-swa')).toHaveCount(1);
  await expect(page.locator('#gl-swa .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['architectures/linear-attention', 'architectures/mamba-ssm', 'architectures/deltanet-family', 'transformer/gated-attention', 'architectures/sparse-attention'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="architectures/hybrid-architectures/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(TITLE);
    await page.goto(URL);
  }
});

test('the architectures module lists hybrid-architectures seventh, without code', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 7)).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared', 'linear-attention', 'mamba-ssm', 'deltanet-family', 'hybrid-architectures']);
  const card = page.locator('article[data-topic="hybrid-architectures"]');
  await expect(card).toContainText('5 道面试题');
  await expect(card).not.toContainText('含手撕');
});
