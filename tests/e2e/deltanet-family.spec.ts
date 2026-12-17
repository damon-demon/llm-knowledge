import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'architectures/deltanet-family/';
const TITLE = '「Delta rule 家族：DeltaNet、Gated DeltaNet 与 KDA」那一页';
const CODE = 'figure.ac';
const NAMES = ['线性 attention', 'DeltaNet', 'Gated DeltaNet', 'KDA'];
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('after the same four writes the four rules leave four states: k₁ reads v₁ + v₁′ or v₁′, and the gates fade k₂ and k₃', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, w, reads] of [
    ['线性 attention', ['1', '0', '0', '0', '1', '0', '0', '0', '1', '1', '0', '0'], ['v₁ + v₁′', 'v₂', 'v₃']],
    ['DeltaNet', ['0', '0', '0', '0', '1', '0', '0', '0', '1', '1', '0', '0'], ['v₁′', 'v₂', 'v₃']],
    ['Gated DeltaNet', ['0', '0', '0', '0', '0.5', '0', '0', '0', '0.5', '1', '0', '0'], ['v₁′', '0.5 v₂', '0.5 v₃']],
    ['KDA', ['0', '0', '0', '0', '1', '0', '0', '0', '0.25', '1', '0', '0'], ['v₁′', 'v₂', '0.25 v₃']],
  ] as const) {
    const p = panel(page, name);
    const cells = await p.locator('.dnx__cell').evaluateAll((els) =>
      els
        .map((el) => [Number(el.getAttribute('data-i')), Number(el.getAttribute('data-j')), el.getAttribute('data-w')] as const)
        .sort((a, b) => a[0] - b[0] || a[1] - b[1])
        .map((c) => c[2]),
    );
    expect(cells, name).toEqual(w);
    await expect(p.locator('.dnx__read b'), name).toHaveText(reads);
  }
  await expect(page.locator('figure.cmp thead th')).toHaveText(['规则', '同一个 key 再写一次', '衰减', '训练时的并行算法']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

test('pointing at the overwritten column, a scalar-gated column or the channel-gated column lights the same thing everywhere and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await point(panel(page, 'KDA').locator('.dnx__col[data-j="0"] .dnx__cell').first(), mobile);
  // 四个面板的第 1 列 + 四行读 k₁ + 表头和四个单元格 + 代码一行
  await expect(page.locator('.dnx__col[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('.dnx__row[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('figure.cmp [data-hl="erase"][data-hl-on]:is(th, td)')).toHaveCount(5);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return S - beta * torch.outer(S @ k - v, k)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(14);
  await point(panel(page, 'Gated DeltaNet').locator('.dnx__col[data-j="2"] .dnx__cell').first(), mobile);
  // Gated DeltaNet 的第 2、3 列 + 两行读数 + 表头和四个单元格 + 代码一行
  await expect(page.locator('.dnx__col[data-hl="decay"][data-hl-on]')).toHaveCount(2);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return delta_step(alpha * S, k, v, beta)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(10);
  await point(panel(page, 'KDA').locator('.dnx__col[data-j="2"] .dnx__cell').first(), mobile);
  // KDA 的第 3 列 + 读 k₃ 那一行 + 代码一行
  await expect(panel(page, 'KDA').locator('.dnx__row[data-hl-on] b')).toHaveText('0.25 v₃');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return delta_step(S * alpha[None, :], k, v, beta)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
});

test('each linked line of the code lights its columns, readouts and table column', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['erase', 'return S - beta * torch.outer(S @ k - v, k)', 14],
    ['decay', 'return delta_step(alpha * S, k, v, beta)', 10],
    ['channel', 'return delta_step(S * alpha[None, :], k, v, beta)', 3],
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
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/deltanet_family.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def linear_step(S, k, v):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「线性 attention：从核化到 RNN 形式」那一页');
});

test('the cells keep the accent fill and the readouts the accent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  for (const name of NAMES) {
    expect(await panel(page, name).locator('.dnx__cell').first().evaluate((el) => getComputedStyle(el).fill), name).toBe(accent);
    expect(await panel(page, name).locator('[data-v="k1"]').evaluate((el) => getComputedStyle(el).color), name).toBe(accent);
  }
  // 深浅就是值：CSS 没有盖掉 fill-opacity 属性
  expect(await panel(page, 'KDA').locator('.dnx__cell[data-i="2"][data-j="2"]').evaluate((el) => getComputedStyle(el).fillOpacity)).toBe('0.25');
});

test('the panels sit in a row with three arrows on desktop and two by two on mobile, and the labels stay inside the board', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, '线性 attention').locator('.cmp__panel').boundingBox())!;
  const b = (await panel(page, 'DeltaNet').locator('.cmp__panel').boundingBox())!;
  const d = (await panel(page, 'KDA').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') {
    expect(Math.abs(b.y - a.y)).toBeLessThan(1);
    expect(d.y).toBeGreaterThan(a.y + a.height - 1);
    await expect(page.locator('figure.cmp .cmp__arrow:visible')).toHaveCount(0);
  } else {
    expect(Math.abs(d.y - a.y)).toBeLessThan(1);
    await expect(page.locator('figure.cmp .cmp__arrow:visible')).toHaveCount(3);
  }
  expect(Math.abs(b.width - a.width)).toBeLessThan(1);
  await expectFiguresFit(page);
  // 左边的 v₁、v₂、v₃、v₁′ 右对齐在格子左边 4 个单位处，宽度不超过 X0 − 4 − 3
  const widths = await page.locator('.dnx__label[text-anchor="end"]').evaluateAll((els) => els.map((el) => (el as SVGTextContentElement).getComputedTextLength()));
  expect(widths).toHaveLength(16);
  for (const w of widths) expect(w).toBeLessThanOrEqual(34 - 4 - 3);
});

test('linear-attention and mamba-ssm point here, and the glossary sends TTT and KDA here', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-ttt', '#gl-kda']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  for (const other of ['linear-attention', 'mamba-ssm']) {
    await expect(page.locator(`#related a[href$="architectures/${other}/"]`), other).toHaveCount(1);
    await page.goto(`architectures/${other}/`);
    await expect(page.locator('#related a[href$="architectures/deltanet-family/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(TITLE);
    await page.goto(URL);
  }
});

test('the architectures module lists deltanet-family sixth, with code', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 6)).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared', 'linear-attention', 'mamba-ssm', 'deltanet-family']);
  await expect(page.locator('article[data-topic="deltanet-family"]')).toContainText('含手撕');
});
