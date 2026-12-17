import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'architectures/diffusion-lm/';
const CODE = 'figure.ac';

/** 按按钮：触屏上点按（照 moe-load-balancing.spec.ts：click 会把鼠标移过去，可能正好停在带 data-hl 的行上） */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 5`);
  return fig;
}

/** 按实际渲染的字宽量：格子里的字每边至少留 1.5 个单位，行名的左边离板子的左边至少 3 个单位，块的名字放得进括号 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const cells = [...root.querySelectorAll('.dlx__cell')].flatMap((g) => {
      const w = Number(g.querySelector('rect')!.getAttribute('width'));
      return [...g.querySelectorAll('text')].map((t) => ({ label: t.textContent, len: len(t), room: w - 3 }));
    });
    const rows = [...root.querySelectorAll('.dlx__label')].map((t) => ({ label: t.textContent, len: len(t), room: Number(t.getAttribute('x')) - 3 }));
    const blocks = [...root.querySelectorAll('.dlx__blk')].map((g) => {
      const d = g.querySelector('path')!.getAttribute('d')!.match(/-?\d+(?:\.\d+)?/g)!.map(Number);
      const t = g.querySelector('text')!;
      return { label: t.textContent, len: len(t), room: d[3] - d[0] - 3 };
    });
    return [...cells, ...rows, ...blocks];
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) expect(x.len, `"${x.label}" fits`).toBeLessThanOrEqual(x.room);
}

test('the stepper reveals two tokens a round by confidence, not left to right, then block by block', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 5');
  await expect(fig.locator('.dlx__cell--mask')).toHaveCount(8);
  await expect(fig.locator('.dlx__idx text')).toHaveText(['0', '1', '2', '3', '4', '5', '6', '7']);
  await expect(v('done')).toHaveText('0 / 8');
  await expect(v('calls')).toHaveText('0');

  await next.click();
  await expect(fig.locator('.dlx__state--pred')).toHaveCount(1);
  await expect(fig.locator('.dlx__conf')).toHaveText(['0.62', '0.41', '0.35', '0.30', '0.38', '0.33', '0.45', '0.90']);
  await expect(fig.locator('.dlx__cell--wrong text').first()).toHaveText('今');
  await expect(fig.locator('.dlx__cell--top text:not(.dlx__conf)')).toHaveText(['我', '。']);
  await expect(v('calls')).toHaveText('1');
  await expect(v('width')).toHaveText('8');

  await next.click();
  await expect(fig.locator('.dlx__cell--new text')).toHaveText(['我', '。']);
  await expect(v('done')).toHaveText('2 / 8');

  await next.click();
  await expect(fig.locator('.dlx__state--pred')).toHaveCount(0);
  await expect(fig.locator('.dlx__cell--new text')).toHaveText(['我', '。', '们', '园', '天', '公', '明', '去']);
  await expect(v('done')).toHaveText('8 / 8');
  await expect(v('calls')).toHaveText('4');
  await expect(v('width')).toHaveText('8');

  await next.click();
  await expect(fig.locator('.dlx__blk text')).toHaveText(['块 1（KV 缓存）', '块 2']);
  await expect(fig.locator('.dlx__idx')).toHaveCount(0);
  await expect(fig.locator('.dlx__cell--none')).toHaveCount(8);
  await expect(fig.locator('.dlx__cell--new text')).toHaveText(['我', '们', '明', '天', '公', '。', '去', '园']);
  await expect(v('calls')).toHaveText('4');
  await expect(v('width')).toHaveText('4');
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights up its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  const light = async (key: string, text: string) => {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
  };
  let fig = await stepTo(page, 1, mobile);
  await light('pred', 'conf, pred = logits[s:e].softmax(dim=-1).max(dim=-1)');
  // 预测的那一行 + 「前向 1 次」那一行读数 + 代码一行
  await expect(fig.locator('.dlx__state--pred[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.dlx__row[data-hl="pred"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);

  await page.goto(URL);
  fig = await stepTo(page, 4, mobile);
  await light('keep', 'keep = conf.topk(commit_count(k, per_block, block)).indices');
  // 4 轮各自揭开的格子 + 「已揭开」那一行 + 代码一行
  await expect(fig.locator('.dlx__new[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('[data-hl-on]')).toHaveCount(6);
  await light('block', 'logits = model(x[:e])');
  // 两个块的括号（一个 g）+ 第 3 行读数 + 代码一行
  await expect(fig.locator('.dlx__blocks[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.dlx__row[data-hl="block"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await light('pred', 'conf, pred = logits[s:e].softmax(dim=-1).max(dim=-1)');
  // 第 5 步没有预测的那一行，只有「前向 4 次」那一行读数
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
});

test('pointing at a revealed cell lights every round of revealed cells, the revealed readout and the line that keeps them', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await stepTo(page, 3, mobile);
  await point(fig.locator('.dlx__new .dlx__cell').first(), mobile);
  await expect(fig.locator('.dlx__new[data-hl-on]')).toHaveCount(4);
  await expect(fig.locator('.dlx__row[data-hl="keep"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('keep = conf.topk(commit_count(k, per_block, block)).indices');
  await expect(page.locator('[data-hl-on]')).toHaveCount(6);
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/diffusion_lm.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def mask_tokens(x0, t, mask_id, generator=None):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['SDPA 与 causal mask', 'MoE 基础：稀疏 FFN、top-k 路由与容量', 'Delta rule 家族：DeltaNet、Gated DeltaNet 与 KDA', 'Latent reasoning：连续思维与循环深度']) {
    await expect(page.locator('.article')).toContainText(`「${title}」那一页`);
  }
});

test('revealed cells keep the accent fill and the wrong guess the warning text colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await stepTo(page, 1);
  const accent = await tokenColor(page, '--accent');
  const warn = await tokenColor(page, '--warn-text');
  expect(await fig.locator('.dlx__cell--wrong rect').evaluate((el) => getComputedStyle(el).stroke)).toBe(warn);
  expect(await fig.locator('.dlx__cell--wrong text:not(.dlx__conf)').evaluate((el) => getComputedStyle(el).fill)).toBe(warn);
  expect(await fig.locator('.dlx__cell--top text:not(.dlx__conf)').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.dlx__cell--top rect').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  await fig.getByRole('button', { name: '下一步 →' }).click();
  expect(await fig.locator('.dlx__cell--new rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.dlx__cell--new text').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
  expect(await fig.locator('[data-v="done"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figures fit, and every label fits its cell, its row or its bracket at every step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await expectFiguresFit(page);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 5; i++) {
    await expect(fig.locator('.viz-stepper__count')).toHaveText(`${i + 1} / 5`);
    await expectLabelsFit(fig);
    if (i < 4) await press(next, mobile);
  }
  await expectFiguresFit(page);
});

test('the architectures module lists diffusion-lm ninth, with code', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 9)).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared', 'linear-attention', 'mamba-ssm', 'deltanet-family', 'hybrid-architectures', 'sparse-attention', 'diffusion-lm']);
  await expect(page.locator('article[data-topic="diffusion-lm"]')).toContainText('含手撕');
});
