import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'architectures/moe-fine-grained-shared/';
const CODE = 'figure.ac';
const TITLE = '「MoE 细粒度专家与共享专家（DeepSeekMoE）」那一页';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('the three panels split the same eight units differently: the same active share, 28, 10,518,300 and 2,629,575 combinations', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['常规', '细粒度', '细粒度 + 共享']);
  for (const [name, blocks, picked, combo, shared] of [
    ['常规', 8, 2, '28', '没有'],
    ['细粒度', 32, 8, '10,518,300', '没有'],
    ['细粒度 + 共享', 32, 7, '2,629,575', '1 个'],
  ] as const) {
    const p = panel(page, name);
    await expect(p.locator('.viz-block'), name).toHaveCount(blocks);
    await expect(p.locator('.fgx__picked .viz-block'), name).toHaveCount(picked);
    await expect(p.locator('[data-v="active"]'), name).toHaveText('2');
    await expect(p.locator('[data-v="combo"]'), name).toHaveText(combo);
    await expect(p.locator('[data-v="shared"]'), name).toHaveText(shared);
  }
  await expect(page.locator('.fgx__shared')).toHaveCount(1);
  await expect(panel(page, '细粒度 + 共享').locator('.fgx__row[data-hl="active"]')).toHaveText('激活 2 份 = (1+7) × 1/4');
  await expect(page.locator('figure.cmp thead th')).toHaveText(['切法', 'expert 大小', '路由组合', '激活参数', '公共知识']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(['常规', '细粒度', '细粒度 + 共享']);
  await expect(page.locator('figure.cmp td[data-hl="combo"]')).toContainText(['28', '10,518,300', '2,629,575']);
});

test('pointing at the shared expert or a picked expert lights the same thing in every panel, its column and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await point(page.locator('.fgx__shared rect'), mobile);
  // 共享 expert + 三行读数 + 表头和三格 + 代码一行
  await expect(page.locator('[data-hl-on]')).toHaveCount(9);
  await expect(page.locator('.fgx__row[data-hl="shared"][data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('公共知识');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('"shared": cfg["shared"] + n,');
  await point(panel(page, '常规').locator('.fgx__picked rect').first(), mobile);
  // 三个面板选中的 expert + 三行读数 + 表头和三格 + 代码一行
  await expect(page.locator('.fgx__picked[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('激活参数');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('active = (cfg["k"] + cfg["shared"]) * per_expert');
  await expect(page.locator('[data-hl-on]')).toHaveCount(11);
});

test('each linked line of the code lights its readouts and its column', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, column, n] of [
    ['combo', 'return comb(cfg["routed"], cfg["k"])', '路由组合', 8],
    ['active', 'active = (cfg["k"] + cfg["shared"]) * per_expert', '激活参数', 11],
    ['shared', '"shared": cfg["shared"] + n,', '公共知识', 9],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator(`.fgx__row[data-hl="${key}"][data-hl-on]`), key).toHaveCount(3);
    await expect(page.locator('figure.cmp th[data-hl-on]'), key).toHaveText(column);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/moe_fine_grained_shared.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def split_experts(cfg, m):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页');
  await expect(page.locator('#interview .qi[data-qid="moe-fg-specialize"]')).toContainText('「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页');
});

test('the picked experts keep the accent fill and the shared expert its own colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  for (const name of ['常规', '细粒度', '细粒度 + 共享']) {
    expect(await panel(page, name).locator('.fgx__picked .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill), name).toBe(accent);
    expect(await panel(page, name).locator('[data-v="combo"]').evaluate((el) => getComputedStyle(el).color), name).toBe(accent);
  }
  expect(await page.locator('.fgx__shared .viz-block__rect').evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--viz-latent'));
});

test('the panels sit side by side on desktop and wrap on mobile, the figures fit, and the other MoE pages point here', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, '常规').locator('.cmp__panel').boundingBox())!;
  const c = (await panel(page, '细粒度 + 共享').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') expect(c.y).toBeGreaterThan(a.y + a.height - 1);
  else expect(Math.abs(c.y - a.y)).toBeLessThan(1);
  await expectFiguresFit(page);
  for (const [id, qid] of [
    ['architectures/moe-basics/', 'moe-basics-params'],
    ['architectures/moe-load-balancing/', 'moe-lb-scope'],
  ] as const) {
    await page.goto(id);
    await expect(page.locator('#related a[href$="architectures/moe-fine-grained-shared/"]'), id).toHaveCount(1);
    await expect(page.locator(`#interview .qi[data-qid="${qid}"]`), id).toContainText(TITLE);
  }
});

test('the architectures module lists the three MoE pages in order', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 3)).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared']);
  await expect(page.locator('article[data-topic="moe-fine-grained-shared"]')).toContainText('含手撕');
});
