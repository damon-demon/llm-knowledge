import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'architectures/looped-transformers/';
const TITLE = '循环 Transformer：参数共享的深度与 Mixture-of-Recursions';
const CODE = 'figure.ac';
const NAMES = ['标准', '循环', 'MoR'];
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

/** D43：行名、表头的数字和「第 s 遍」都在画布里（行名在格子左边，「第 s 遍」在括号右边） */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) =>
    [...root.querySelectorAll('.lpx svg')].flatMap((svg) => {
      const w = (svg as SVGSVGElement).viewBox.baseVal.width;
      return [...svg.querySelectorAll('text')].map((t) => {
        const b = (t as SVGTextElement).getBBox();
        return { label: t.textContent, left: b.x, right: b.x + b.width, w };
      });
    }),
  );
  expect(m.length).toBe(3 * 15 + 2 * 3);
  for (const x of m) {
    expect(x.left, `"${x.label}" left`).toBeGreaterThanOrEqual(0);
    expect(x.right, `"${x.label}" right`).toBeLessThanOrEqual(x.w);
  }
}

test('the three panels go 8 layers deep: 8, 4 and 4 distinct layers, 48, 48 and 36 layer passes and KV entries', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, layer, pre, shared, exit, pass, unique, depth, compute] of [
    ['标准', 48, 0, 0, 0, 0, '8', '每个 token 过 8 层', '48'],
    ['循环', 0, 6, 36, 0, 3, '4', '每个 token 过 8 层', '48'],
    ['MoR', 0, 6, 24, 12, 3, '4', '每个 token 过 4 到 8 层', '36'],
  ] as const) {
    const p = panel(page, name);
    await expect(p.locator('.lpx__cell--layer'), name).toHaveCount(layer);
    await expect(p.locator('.lpx__cell--pre'), name).toHaveCount(pre);
    await expect(p.locator('.lpx__cell--post'), name).toHaveCount(pre);
    await expect(p.locator('.lpx__cell--shared'), name).toHaveCount(shared);
    await expect(p.locator('.lpx__cell--exit'), name).toHaveCount(exit);
    await expect(p.locator('.lpx__pass'), name).toHaveCount(pass);
    await expect(p.locator('.lpx__rowlabel'), name).toHaveCount(8);
    await expect(p.locator('[data-v="unique"]'), name).toHaveText(unique);
    await expect(p.locator('[data-v="depth"]'), name).toHaveText(depth);
    await expect(p.locator('[data-v="compute"]'), name).toHaveText(compute);
    await expect(p.locator('[data-v="kv"]'), name).toHaveText(compute);
  }
  await expect(panel(page, 'MoR').locator('.lpx__head text')).toHaveText(['层数', '8', '4', '6', '8', '6', '4']);
  await expect(panel(page, '循环').locator('.lpx__rowlabel')).toHaveText(['前段', '块 1', '块 2', '块 1', '块 2', '块 1', '块 2', '后段']);
  // token 1 只走了第 1 遍，第 2、3 遍跳过；token 0 三遍都走
  const rows = (t: number) => panel(page, 'MoR').locator(`.lpx__cell--exit[data-t="${t}"]`).evaluateAll((els) => els.map((el) => Number(el.getAttribute('data-r'))));
  expect(await rows(1)).toEqual([3, 4, 5, 6]);
  expect(await rows(0)).toEqual([]);
  await expect(page.locator('figure.cmp thead th')).toHaveText(['结构', '独立参数', '等效深度', '每 token 计算', 'KV', '是否自适应']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

test('pointing at the shared block, a skipped pass, the MoR depths or a KV readout lights the same thing and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await point(panel(page, 'MoR').locator('.lpx__cell--shared').first(), mobile);
  // 循环和 MoR 的循环块 + 代码一行
  await expect(page.locator('.lpx__g--shared[data-hl-on]')).toHaveCount(2);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('out = h[idx] + g[idx, None] * block(h[idx])');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(panel(page, 'MoR').locator('.lpx__cell--exit').first(), mobile);
  await expect(page.locator('.lpx__g--exit[data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('h = h.index_copy(0, idx, out)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  await point(panel(page, 'MoR').locator('.lpx__row[data-v="depth"]'), mobile);
  // 表头那一行 + 读数 + 代码一行
  await expect(page.locator('.lpx__head[data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('idx = score.topk(k).indices.sort().values');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(panel(page, '循环').locator('.lpx__row[data-hl="kv"]'), mobile);
  // 三行读数 + 维度表的 KV 一列（表头和三格），没有代码
  await expect(page.locator('.lpx__row[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(4);
  await expect(page.locator('[data-hl-on]')).toHaveCount(7);
});

test('each linked line of the code lights its cells and readouts', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['route', 'idx = score.topk(k).indices.sort().values', 3],
    ['shared', 'out = h[idx] + g[idx, None] * block(h[idx])', 3],
    ['exit', 'h = h.index_copy(0, idx, out)', 2],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the hand-written solution of the page, there is no coding question, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/looped_transformers.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def mor_forward(prelude, block, coda, router, x, capacities):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「Latent reasoning：连续思维与循环深度」那一页');
  await expect(page.locator('.article')).toContainText('「参数量与 FLOPs（6ND）」那一页');
  await expect(page.locator('.article')).toContainText('「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页');
  await expect(page.locator('.article')).toContainText('「残差连接的扩展：HC / mHC / AttnRes」那一页');
});

test('the shared block keeps the accent fill and the distinct layers the latent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const fill = (name: string, cls: string) => panel(page, name).locator(`.lpx__cell--${cls}`).first().evaluate((el) => getComputedStyle(el).fill);
  expect(await fill('循环', 'shared')).toBe(accent);
  expect(await fill('MoR', 'shared')).toBe(accent);
  const latent = await tokenColor(page, '--viz-latent');
  expect(await fill('标准', 'layer')).toBe(latent);
  expect(await fill('MoR', 'pre')).toBe(latent);
  for (const name of NAMES) {
    expect(await panel(page, name).locator('[data-v="unique"]').evaluate((el) => getComputedStyle(el).color), name).toBe(accent);
  }
});

test('the panels sit side by side on desktop and stack on mobile, with no arrows, and the labels and figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, '标准').locator('.cmp__panel').boundingBox())!;
  const b = (await panel(page, '循环').locator('.cmp__panel').boundingBox())!;
  const c = (await panel(page, 'MoR').locator('.cmp__panel').boundingBox())!;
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
  await expectLabelsFit(page.locator('figure.cmp'));
  await expectFiguresFit(page);
});

test('latent-reasoning and diffusion-lm point here and list this page as related', async ({ page }) => {
  await page.goto(URL);
  const others = ['reasoning/latent-reasoning', 'architectures/diffusion-lm'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="architectures/looped-transformers/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
});

test('the architectures module lists looped-transformers tenth, with code, and its description names it', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared', 'linear-attention', 'mamba-ssm', 'deltanet-family', 'hybrid-architectures', 'sparse-attention', 'diffusion-lm', 'looped-transformers']);
  await expect(page.locator('article[data-topic="looped-transformers"]')).toContainText('含手撕');
  await expect(page.locator('main')).toContainText('稀疏 attention、diffusion 语言模型与循环 Transformer。');
});
