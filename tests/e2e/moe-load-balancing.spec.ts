import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'architectures/moe-load-balancing/';
const CODE = 'figure.ac';
const TITLE = '「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页';

/** 格子里的标签每边至少留 1.5 个单位：按实际渲染的字宽量 */
async function expectLabelsFit(cells: Locator) {
  const n = await cells.count();
  expect(n).toBeGreaterThan(0);
  for (let i = 0; i < n; i++) {
    const m = await cells.nth(i).evaluate((g) => {
      const t = g.querySelector('text') as SVGTextContentElement;
      return { label: t.textContent, len: t.getComputedTextLength(), w: Number(g.querySelector('rect')!.getAttribute('width')) };
    });
    expect(m.len, `"${m.label}" fits its cell`).toBeLessThanOrEqual(m.w - 3);
  }
}

/** 每个 .lbx__count 都画在平均线之后（文档顺序靠后），它的描边才能把平均线在数字后面断开 */
async function expectCountsOverMean(fig: Locator) {
  const r = await fig.evaluate((root) => {
    const mean = root.querySelector('.lbx__mean')!;
    const counts = [...root.querySelectorAll('.lbx__count')];
    return { n: counts.length, after: counts.filter((c) => !!(mean.compareDocumentPosition(c) & Node.DOCUMENT_POSITION_FOLLOWING)).length };
  });
  expect(r.n).toBeGreaterThan(0);
  expect(r.after, 'every count label is painted after the mean line').toBe(r.n);
}

/** 按按钮：触屏上点按。Playwright 在触屏项目里的 click 会把鼠标移过去，页面滚动以后鼠标可能正好停在带 data-hl 的行上，触发悬停高亮 */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 6`);
  return fig;
}

test('the stepper walks from collapse to balance, then shows the gate of token 9 and the two ways of counting', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 6');
  await expect(fig.locator('.lbx__chip')).toHaveCount(16);
  await expect(v('load')).toHaveText('10 / 3 / 2 / 1');
  await expect(v('max')).toHaveText('2.50');
  await expect(fig.locator('.lbx__row')).toHaveCount(1);

  await expectCountsOverMean(fig);
  await next.click();
  await expect(v('aux')).toHaveText('1.313');

  await expectCountsOverMean(fig);
  await next.click();
  await expect(v('load')).toHaveText('7 / 4 / 4 / 1');
  await expect(fig.locator('.lbx__chip--moved')).toHaveText(['e1', 'e2', 'e2']);
  await expect(fig.locator('.lbx__b')).toHaveText(['−0.03', '+0.03', '+0.03', '+0.03']);
  await expect(v('aux')).toHaveText('1.167');

  await expectCountsOverMean(fig);
  await next.click();
  await expect(v('load')).toHaveText('4 / 4 / 4 / 4');
  await expect(fig.locator('.lbx__chip--moved')).toHaveCount(4);
  await expect(v('bias')).toHaveText('−0.09 / +0.03 / +0.03 / +0.09');
  await expect(v('aux')).toHaveText('1.000');

  await expectCountsOverMean(fig);
  await next.click();
  await expect(fig.locator('.lbx__chip--gate')).toHaveAttribute('data-t', '9');
  await expect(v('pick')).toHaveText('e3');
  await expect(v('sb')).toHaveText('0.422');
  await expect(v('gate')).toHaveText('0.332');

  await expectCountsOverMean(fig);
  await next.click();
  await expect(v('seqA')).toHaveText('1.607');
  await expect(v('seqB')).toHaveText('1.076');
  await expect(v('micro')).toHaveText('1.341');
  await expect(v('global')).toHaveText('1.000');
  await expect(fig.locator('.lbx__seg')).toHaveCount(4);
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  await expectCountsOverMean(fig);
  expect(errors).toEqual([]);
});

test('each linked line of the code lights up its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await stepTo(page, 4, mobile);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['aux', 'return n * (f * p).sum()', 2],
    ['bias', 'return bias + gamma * torch.sign(load.mean() - load)', 3],
    ['gate', 'gates = scores.gather(-1, idx)', 3],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator(`.lbx__row[data-hl="${key}"][data-hl-on]`), key).toHaveCount(1);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
  // 第 6 步才有分段的柱子
  await press(fig.getByRole('button', { name: '下一步 →' }), mobile);
  const line = code.locator('.ac__ln[data-hl="scope"]');
  await expect(line).toContainText('f = expert_load(idx, n).to(probs.dtype) / idx.numel()');
  await line.scrollIntoViewIfNeeded();
  await point(line.locator('span').first(), mobile);
  await expect(fig.locator('.lbx__scope[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.lbx__row[data-hl="scope"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
});

test('pointing at the bias labels lights the bias readout and the line that updates the bias', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await stepTo(page, 2, info.project.name === 'mobile');
  const box = fig.locator('.lbx__biasbox');
  await box.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  // 对准两个偏置之间的空白：那里只有透明的框
  const xy = await box.evaluate((el) => {
    const r = el.getBoundingClientRect();
    return { x: r.left + r.width * 0.24, y: r.top + r.height / 2 };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('lbx__biasbox');
  if (info.project.name === 'mobile') await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
  await expect(fig.locator('.lbx__bias[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.lbx__row[data-hl="bias"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return bias + gamma * torch.sign(load.mean() - load)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/moe_load_balancing.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def expert_load(idx, n_experts):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页');
});

test('the gate token keeps the accent fill in dark mode; moved tokens are outlined in the accent, the mean line uses the warning text colour', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await stepTo(page, 2);
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.lbx__chip--moved rect').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await fig.locator('.lbx__mean line').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('.lbx__bar').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('[data-v="load"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
  const next = fig.getByRole('button', { name: '下一步 →' });
  await next.click();
  await next.click();
  expect(await fig.locator('.lbx__chip--gate rect').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.lbx__chip--gate text').evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
  await next.click();
  expect(await fig.locator('.lbx__scope .lbx__seg--b').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--viz-latent'));
});

test('the figures fit, and the MoE basics page points here', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
  await expectLabelsFit((await hydrate(page, 'figure.viz-stepper')).locator('.lbx__chip'));
  await expect(page.locator('#gl-moe .gl-pop__link')).toHaveAttribute('href', /\/architectures\/moe-basics\/$/);
  await page.goto('architectures/moe-basics/');
  await expect(page.locator('#related a[href$="architectures/moe-load-balancing/"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-qid="moe-basics-tradeoffs"]')).toContainText(TITLE);
});

test('the architectures module lists the basics first and load balancing second', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 2)).toEqual(['moe-basics', 'moe-load-balancing']);
  await expect(page.locator('article[data-topic="moe-load-balancing"]')).toContainText('含手撕');
});
