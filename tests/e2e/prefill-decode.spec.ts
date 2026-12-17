import { expect, test, type Locator } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/prefill-decode/';
const TITLE = '「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

test('the explorable: small batches share one weight read, the KV read grows with batch and context, and the KV decides what fits', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const slider = (name: string) => fig.getByRole('slider', { name, exact: true });
  const plot = fig.locator('.pdx');
  await expect(slider('batch')).toHaveAttribute('aria-valuetext', '16');
  await expect(slider('上下文长度')).toHaveAttribute('aria-valuetext', '4K');
  await expect(fig.locator('.pdx__bar')).toHaveCount(6);
  await readouts(fig, { lin: '16', linbound: '受带宽限制', lint: '4.00 ms', kv: '8.00 GiB', attn: '4', attnt: '2.15 ms', tpot: '6.15 ms', rate: '2603', total: '22.90 GiB', fit: '装得下', ttft: '116.6 ms', plin: '4096' });
  // batch 1、上下文 1K：几乎只剩读权重
  await slider('batch').focus();
  await slider('batch').press('Home');
  await slider('上下文长度').focus();
  await slider('上下文长度').press('Home');
  await expect(plot).toHaveAttribute('data-b', '1');
  await expect(plot).toHaveAttribute('data-t', '1024');
  await readouts(fig, { lin: '1', lint: '4.00 ms', kv: '128 MiB', tpot: '4.03 ms', rate: '248', ttft: '27.8 ms', plin: '1024' });
  // batch 8：一步只多了约 6%，吞吐接近 8 倍
  await slider('batch').focus();
  for (let i = 0; i < 3; i++) await slider('batch').press('ArrowRight');
  await expect(slider('batch')).toHaveAttribute('aria-valuetext', '8');
  await readouts(fig, { tpot: '4.27 ms', rate: '1874' });
  // batch 256：线性层受算力限制，读 KV 仍受带宽限制
  await slider('batch').press('End');
  await expect(slider('batch')).toHaveAttribute('aria-valuetext', '256');
  await readouts(fig, { lin: '256', linbound: '受算力限制', lint: '6.83 ms', kv: '32.00 GiB', attn: '4', attnt: '8.59 ms', tpot: '15.4 ms', rate: '16605', total: '46.90 GiB', fit: '装得下' });
  await expect(fig.locator('.pdx__bar--slack[data-bar="读权重"]')).toHaveCount(1);
  // 上下文 4K：装不下
  await slider('上下文长度').focus();
  await slider('上下文长度').press('ArrowRight');
  await slider('上下文长度').press('ArrowRight');
  await expect(slider('上下文长度')).toHaveAttribute('aria-valuetext', '4K');
  await readouts(fig, { total: '142.90 GiB', fit: '装不下' });
  await expect(fig.locator('[data-v="fit"]')).toHaveClass(/pdx__over/);
  // batch 16、上下文 32K：读 KV 压过读权重
  await slider('batch').focus();
  for (let i = 0; i < 4; i++) await slider('batch').press('ArrowLeft');
  await slider('上下文长度').focus();
  for (let i = 0; i < 3; i++) await slider('上下文长度').press('ArrowRight');
  await expect(plot).toHaveAttribute('data-b', '16');
  await expect(plot).toHaveAttribute('data-t', '32768');
  await readouts(fig, { kv: '64.00 GiB', attnt: '17.2 ms', tpot: '21.2 ms', rate: '755', total: '78.90 GiB', fit: '装得下' });
  await expect(fig.locator('[data-bar="读 KV"]')).toHaveAttribute('data-w', '1');
  expect(errors).toEqual([]);
});

test('pointing at a bar or a readout lights the same thing in the figure and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await point(fig.locator('[data-bar="读权重"]'), mobile);
  // 读权重的条 + 线性层那一行读数 + 代码一行
  await expect(fig.locator('.pdx__row[data-hl-on] [data-v="lin"]')).toHaveText('16');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('linear = max(params * bytes_per_value / bandwidth, 2 * params * batch / peak)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(fig.locator('[data-bar="读 KV"]'), mobile);
  // 读 KV 的条 + attention、显存两行读数 + 代码一行
  await expect(fig.locator('.pdx__row[data-hl-on]')).toHaveCount(2);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('k_cache = np.concatenate([k_cache, k])');
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
  await point(fig.locator('.pdx__row[data-hl="ttft"]'), mobile);
  // prefill 的两根条 + TTFT 那一行 + 代码一行
  await expect(fig.locator('.pdx__bar[data-hl-on]')).toHaveCount(2);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('out = sdpa(q, k, v, causal_mask(len(x)))');
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
});

test('each linked line of the code lights its bars and readouts', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await hydrate(page, FIG);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['weight', 'linear = max(params * bytes_per_value / bandwidth, 2 * params * batch / peak)', 3],
    ['kv', 'k_cache = np.concatenate([k_cache, k])', 4],
    ['ttft', 'out = sdpa(q, k, v, causal_mask(len(x)))', 4],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/prefill_decode.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def prefill(x, wq, wk, wv):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['MHA / MQA / GQA / MLA', 'SDPA 与 causal mask', 'RoPE 旋转位置编码', 'Test-time compute scaling：顺序、并行与搜索', '混合架构：线性层与 attention 层怎么配比']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('read bars keep the accent fill, compute bars the latent colour, and a KV that does not fit the warning colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const accent = await tokenColor(page, '--accent');
  const fill = (bar: string) => fig.locator(`[data-bar="${bar}"]`).evaluate((el) => getComputedStyle(el).fill);
  expect(await fill('读权重')).toBe(accent);
  expect(await fill('读 KV')).toBe(accent);
  expect(await fill('线性层计算')).toBe(await tokenColor(page, '--viz-latent'));
  expect(await fill('计算')).toBe(await tokenColor(page, '--viz-latent'));
  expect(await fig.locator('[data-v="tpot"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
  await fig.getByRole('slider', { name: 'batch', exact: true }).focus();
  await fig.getByRole('slider', { name: 'batch', exact: true }).press('End');
  expect(await fig.locator('[data-v="fit"]').evaluate((el) => getComputedStyle(el).color)).toBe(await tokenColor(page, '--warn-text'));
});

test('the figure fits and its labels stay inside their columns at the longest values', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  for (const name of ['batch', '上下文长度']) {
    await fig.getByRole('slider', { name, exact: true }).focus();
    await fig.getByRole('slider', { name, exact: true }).press('End'); // batch 256、128K：组标题最长
  }
  await expectFiguresFit(page);
  // 行名右对齐在 x = 84，左边留 3；组标题从 x = 4 起，右边留 3（viewBox 宽 320）
  const labels = await fig.locator('.pdx__label').evaluateAll((els) => els.map((el) => (el as SVGTextContentElement).getComputedTextLength()));
  expect(labels).toHaveLength(6);
  for (const w of labels) expect(w).toBeLessThanOrEqual(84 - 3);
  const heads = await fig.locator('.pdx__head').evaluateAll((els) => els.map((el) => (el as SVGTextContentElement).getComputedTextLength()));
  expect(heads).toHaveLength(2);
  for (const w of heads) expect(w).toBeLessThanOrEqual(320 - 4 - 3);
});

test('the glossary sends TTFT, TPOT, SLO and KV here, and attention-variants and test-time-scaling point here', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-ttft', '#gl-tpot', '#gl-slo', '#gl-kv']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  await expect(page.locator('#related a')).toHaveCount(3);
  for (const other of ['flash-attention', 'paged-attention']) await expect(page.locator(`#related a[href$="inference/${other}/"]`), other).toHaveCount(1);
  for (const other of ['transformer/attention-variants', 'reasoning/test-time-scaling']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
    await expect(page.locator('#gl-ttft .gl-pop__link'), other).toHaveAttribute('href', /inference\/prefill-decode\/$/);
  }
});

test('the inference module lists prefill-decode first, with code, and the home page links the module', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids[0]).toBe('prefill-decode');
  const card = page.locator('article[data-topic="prefill-decode"]');
  await expect(card).toContainText('6 道面试题 · 含手撕');
  await page.goto('./');
  await expect(page.locator('a[data-module="inference"]')).toHaveAttribute('href', /inference\/$/);
});
