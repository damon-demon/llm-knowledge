import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'architectures/sparse-attention/';
const CODE = 'figure.ac';
const NAMES = ['NSA', 'MoBA', 'DSA'];
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);
const keysOf = (els: Element[]) => els.map((el) => Number(el.getAttribute('data-j')));

test('the three panels read 94, 88 and 58 of the 136 causal pairs, by blocks, a window or tokens, and all keep 16 tokens of KV', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, block, win, cmp, token, skip, fine, score] of [
    ['NSA', 36, 58, 42, 0, 0, '94', '打分 28 个块摘要'],
    ['MoBA', 88, 0, 0, 0, 48, '88', '打分 24 个块'],
    ['DSA', 0, 0, 0, 58, 78, '58', 'indexer 打分 136 对'],
  ] as const) {
    const p = panel(page, name);
    await expect(p.locator('.spx__cell--block'), name).toHaveCount(block);
    await expect(p.locator('.spx__cell--win'), name).toHaveCount(win);
    await expect(p.locator('.spx__cell--cmp'), name).toHaveCount(cmp);
    await expect(p.locator('.spx__cell--token'), name).toHaveCount(token);
    await expect(p.locator('.spx__cell--skip'), name).toHaveCount(skip);
    await expect(p.locator('.spx__cell--future'), name).toHaveCount(120);
    await expect(p.locator('.spx__key'), name).toHaveCount(16);
    await expect(p.locator('[data-v="fine"]'), name).toHaveText(fine);
    await expect(p.locator('[data-v="score"]'), name).toHaveText(score);
    await expect(p.locator('[data-v="kv"]'), name).toHaveText('16');
  }
  // 最后一行：MoBA 读当前块（12–15）和第 1 块（4–7），key 9 所在的第 2 块落选；DSA 按 token 选中了 key 9
  const row = (name: string, cls: string) => panel(page, name).locator(`.spx__cell--${cls}[data-i="15"]`).evaluateAll(keysOf);
  expect(await row('MoBA', 'block')).toEqual([4, 5, 6, 7, 12, 13, 14, 15]);
  expect(await row('DSA', 'token')).toEqual([0, 9, 14, 15]);
  expect(await row('NSA', 'win')).toEqual([12, 13, 14, 15]);
  expect(await row('NSA', 'block')).toEqual([4, 5, 6, 7]);
  expect(await row('NSA', 'cmp')).toEqual([0, 1, 2, 3, 8, 9, 10, 11]);
  await expect(page.locator('figure.cmp thead th')).toHaveText(['方法', '选择粒度', '打分器', '训练方式', 'KV cache']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

test('pointing at a chosen block, the window, a chosen token or a KV readout lights the same thing in every panel and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await point(panel(page, 'MoBA').locator('.spx__cell--block').first(), mobile);
  // NSA、MoBA 选中的块 + 代码一行
  await expect(page.locator('.spx__g--block[data-hl-on]')).toHaveCount(2);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('top = s.topk(min(k, nb), dim=1).indices');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(panel(page, 'NSA').locator('.spx__cell--win').first(), mobile);
  // 滑动窗口只在 NSA 里，没有代码
  await expect(page.locator('.spx__g--win[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(1);
  await point(panel(page, 'DSA').locator('.spx__cell--token').first(), mobile);
  await expect(page.locator('.spx__g--token[data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('top = s.topk(min(k, T), dim=1).indices');
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  await point(panel(page, 'DSA').locator('.spx__row[data-hl="kv"]'), mobile);
  // 三行读数 + 维度表的 KV cache 一列（表头和三格）+ 代码一行
  await expect(page.locator('.spx__row[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(4);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('scores = q @ k.T / math.sqrt(q.shape[-1])');
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
});

test('each linked line of the code lights its cells and readouts', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['block', 'top = s.topk(min(k, nb), dim=1).indices', 3],
    ['token', 'top = s.topk(min(k, T), dim=1).indices', 2],
    ['kv', 'scores = q @ k.T / math.sqrt(q.shape[-1])', 8],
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
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/sparse_attention.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def causal(T):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「SDPA 与 causal mask」那一页');
  await expect(page.locator('.article')).toContainText('「MHA / MQA / GQA / MLA」那一页');
  await expect(page.locator('.article')).toContainText('「混合架构：线性层与 attention 层怎么配比」那一页');
});

test('chosen blocks and tokens keep the accent fill, the window the ok colour and the compressed blocks the latent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const fill = (name: string, cls: string) => panel(page, name).locator(`.spx__cell--${cls}`).first().evaluate((el) => getComputedStyle(el).fill);
  expect(await fill('NSA', 'block')).toBe(accent);
  expect(await fill('MoBA', 'block')).toBe(accent);
  expect(await fill('DSA', 'token')).toBe(accent);
  expect(await fill('NSA', 'win')).toBe(await tokenColor(page, '--ok'));
  expect(await fill('NSA', 'cmp')).toBe(await tokenColor(page, '--viz-latent'));
  for (const name of NAMES) {
    expect(await panel(page, name).locator('[data-v="fine"]').evaluate((el) => getComputedStyle(el).color), name).toBe(accent);
  }
});

test('the panels sit side by side on desktop and stack on mobile, with no arrows, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, 'NSA').locator('.cmp__panel').boundingBox())!;
  const b = (await panel(page, 'MoBA').locator('.cmp__panel').boundingBox())!;
  const c = (await panel(page, 'DSA').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') {
    expect(b.y).toBeGreaterThan(a.y + a.height - 1);
    expect(c.y).toBeGreaterThan(b.y + b.height - 1);
  } else {
    expect(Math.abs(b.y - a.y)).toBeLessThan(1);
    expect(Math.abs(c.y - a.y)).toBeLessThan(1);
  }
  expect(Math.abs(b.width - a.width)).toBeLessThan(1);
  expect(Math.abs(c.width - a.width)).toBeLessThan(1);
  for (const arrow of await page.locator('figure.cmp .cmp__arrow').all()) await expect(arrow).toBeHidden();
  await expectFiguresFit(page);
});

test('the glossary sends NSA and DSA here, and attention-variants and hybrid-architectures point here', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-nsa', '#gl-dsa']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  const others = ['transformer/attention-variants', 'architectures/hybrid-architectures'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="architectures/sparse-attention/"]'), other).toHaveCount(1);
    await page.goto(URL);
  }
});

test('the architectures module lists sparse-attention eighth, with code', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared', 'linear-attention', 'mamba-ssm', 'deltanet-family', 'hybrid-architectures', 'sparse-attention']);
  await expect(page.locator('article[data-topic="sparse-attention"]')).toContainText('含手撕');
});
