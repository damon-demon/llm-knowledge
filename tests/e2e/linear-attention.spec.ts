import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'architectures/linear-attention/';
const CODE = 'figure.ac';
const NAMES = ['softmax', '并行形式', 'recurrent 形式', 'chunkwise 形式'];
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('the four panels compute the same 36 causal pairs four ways: 36, 36, none and 20 explicitly, the rest through S', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, pair, state, chips, s, mem] of [
    ['softmax', 36, 0, 8, 0, '8 组 k、v'],
    ['并行形式', 36, 0, 0, 0, '改用 recurrent'],
    ['recurrent 形式', 0, 36, 0, 1, '1 个 S'],
    ['chunkwise 形式', 20, 16, 0, 1, '1 个 S'],
  ] as const) {
    const p = panel(page, name);
    await expect(p.locator('.lna__cell--pair'), name).toHaveCount(pair);
    await expect(p.locator('.lna__cell--state'), name).toHaveCount(state);
    await expect(p.locator('.lna__cell--masked'), name).toHaveCount(28);
    await expect(p.locator('.lna__chip'), name).toHaveCount(chips);
    await expect(p.locator('.lna__s'), name).toHaveCount(s);
    await expect(p.locator('[data-v="pair"]'), name).toHaveText(String(pair));
    await expect(p.locator('[data-v="mem"]'), name).toHaveText(mem);
  }
  // chunkwise 块内的对都在对角线上的两个 4 × 4 块里，块间的对都在左下角
  const chunk = panel(page, 'chunkwise 形式');
  const blockOf = (els: Element[]) => els.map((el) => `${Math.floor(Number(el.getAttribute('data-i')) / 4)}${Math.floor(Number(el.getAttribute('data-j')) / 4)}`);
  expect(new Set(await chunk.locator('.lna__cell--pair').evaluateAll(blockOf))).toEqual(new Set(['00', '11']));
  expect(new Set(await chunk.locator('.lna__cell--state').evaluateAll(blockOf))).toEqual(new Set(['10']));
  await expect(page.locator('figure.cmp thead th')).toHaveText(['形式', '训练时怎么算', '每生成一个 token', '解码时的显存', '精确召回']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

test('pointing at an explicit pair, the state S or a cross-chunk pair lights the same thing in every panel and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await point(panel(page, 'softmax').locator('.lna__cell--pair').first(), mobile);
  // 三个面板显式算的格子 + 四行读数 + 代码一行
  await expect(page.locator('.lna__pairs[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('.lna__row[data-hl="pair"][data-hl-on]')).toHaveCount(4);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('scores = (q @ k.T) * decay_mask(q.shape[0], gamma, q.dtype)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
  await point(panel(page, 'chunkwise 形式').locator('.lna__s'), mobile);
  // recurrent 里经过 S 的格子 + 两个 S + 两行读数 + 代码一行
  await expect(page.locator('.lna__s[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('.lna__via[data-hl="state"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('S = gamma * S + torch.outer(v[t], k[t])');
  await expect(page.locator('[data-hl-on]')).toHaveCount(6);
  await point(panel(page, 'chunkwise 形式').locator('.lna__cell--state').first(), mobile);
  // chunkwise 块间的格子 + 代码一行
  await expect(page.locator('.lna__via[data-hl="chunk"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('inter = (qc @ S.T) * (gamma ** pos)[:, None]');
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
});

test('each linked line of the code lights its cells and readouts', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['pair', 'scores = (q @ k.T) * decay_mask(q.shape[0], gamma, q.dtype)', 8],
    ['state', 'S = gamma * S + torch.outer(v[t], k[t])', 6],
    ['chunk', 'inter = (qc @ S.T) * (gamma ** pos)[:, None]', 2],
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
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/linear_attention.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def elu_feature(x):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「SDPA 与 causal mask」那一页');
});

test('the explicit pairs keep the accent fill and the pairs through S the latent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const latent = await tokenColor(page, '--viz-latent');
  for (const name of ['softmax', '并行形式', 'chunkwise 形式']) {
    expect(await panel(page, name).locator('.lna__cell--pair').first().evaluate((el) => getComputedStyle(el).fill), name).toBe(accent);
  }
  for (const name of ['recurrent 形式', 'chunkwise 形式']) {
    expect(await panel(page, name).locator('.lna__cell--state').first().evaluate((el) => getComputedStyle(el).fill), name).toBe(latent);
    expect(await panel(page, name).locator('.lna__s .viz-block__rect').evaluate((el) => getComputedStyle(el).stroke), name).toBe(latent);
  }
  expect(await panel(page, 'softmax').locator('.lna__chip').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  for (const name of NAMES) {
    expect(await panel(page, name).locator('[data-v="pair"]').evaluate((el) => getComputedStyle(el).color), name).toBe(accent);
  }
});

test('the panels sit side by side on desktop and two by two on mobile, with no arrows, and the figures and the S label fit', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, 'softmax').locator('.cmp__panel').boundingBox())!;
  const b = (await panel(page, '并行形式').locator('.cmp__panel').boundingBox())!;
  const d = (await panel(page, 'chunkwise 形式').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') {
    expect(Math.abs(b.y - a.y)).toBeLessThan(1);
    expect(d.y).toBeGreaterThan(a.y + a.height - 1);
  } else expect(Math.abs(d.y - a.y)).toBeLessThan(1);
  expect(Math.abs(b.width - a.width)).toBeLessThan(1);
  await expect(page.locator('figure.cmp .cmp__arrow').first()).toBeHidden();
  await expectFiguresFit(page);
  const s = page.locator('.lna__s');
  await expect(s).toHaveCount(2);
  for (let i = 0; i < 2; i++) {
    const m = await s.nth(i).evaluate((g) => {
      const t = g.querySelector('text') as SVGTextContentElement;
      return { len: t.getComputedTextLength(), w: Number(g.querySelector('rect')!.getAttribute('width')) };
    });
    expect(m.len).toBeLessThanOrEqual(m.w - 3);
  }
});

test('the architectures module lists linear-attention after the three MoE pages', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 4)).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared', 'linear-attention']);
  await expect(page.locator('article[data-topic="linear-attention"]')).toContainText('含手撕');
});
