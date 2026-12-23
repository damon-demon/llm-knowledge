import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/flash-attention/';
const TITLE = '「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';

/** 按按钮：触屏上点按（照 diffusion-lm.spec.ts：click 会把鼠标移过去，可能正好停在带 data-hl 的元素上） */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 6`);
  return fig;
}

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

/**
 * 按实际渲染的字宽量（viewBox 宽 300）：格子里的字每边至少留 1.5；Q 块的标签右对齐在 x = 50，左边留 3；
 * 块上面的编号、「段 j」、每段的 logsumexp 和「跳过」放得进一个块（宽 46）；小图的格子宽 20；
 * 小图左边的「Q 块 ↓」右对齐在 x = 42，左边留 3；小图的标题和上下两行说明居中，不超过半块板子。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    return [
      ...all('.fax__cell text', () => 22 - 3),
      ...all('.fax__label', () => 50 - 3),
      ...all('.fax__head', (t) => (!t.closest('.fax__mini') ? 46 - 3 : t.textContent === 'Q 块 ↓' ? 42 - 3 : 150 - 3)),
      ...all('.fax__skip text', () => 46 - 3),
      ...all('.fax__lse', () => 46 - 3),
      ...all('.fax__mc text', () => 20 - 3),
      ...all('.fax__title', () => 150 - 3),
      ...all('.fax__boxtext', () => 132 - 6),
    ];
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) expect(x.len, `"${x.label}" fits`).toBeLessThanOrEqual(x.room);
}

test('the stepper goes from the standard HBM traffic to split-KV with exact counts', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 6');
  await expect(fig.locator('.fax__cell--hbm')).toHaveCount(64);
  await readouts(fig, { hbm: '320', sp: '256', qkvo: '64' });

  await next.click();
  await expect(fig.locator('.fax__cell--tile')).toHaveCount(4);
  await expect(fig.locator('.fax__cell--tile text')).toHaveText(['1.0', '0.5', '0.0', '1.0']);
  await readouts(fig, { m6: '1.0', l6: '1.607', m7: '1.0', l7: '1.368', hbm: '168', kv: '128' });

  await next.click();
  await expect(fig.locator('.fax__cell--max text')).toHaveText(['2.5', '2.0', '3.0']);
  await readouts(fig, { m6: '1.0 → 1.0 → 2.5 → 2.5', m7: '1.0 → 2.0 → 2.0 → 3.0', rescales: '3', f6: '0.223', f7: '0.368、0.368', lse6: '3.334', lse7: '3.730' });

  await next.click();
  await expect(fig.locator('.fax__skip')).toHaveCount(6);
  await expect(fig.locator('.fax__cell--mask')).toHaveCount(4);
  await readouts(fig, { blocks: '10 / 16', skip: '6', masked: '4', hbm: '120' });

  await next.click();
  await expect(fig.locator('.fax__mini--fa1 .fax__mc text')).toHaveText(['1', '5', '9', '13', '2', '6', '10', '14', '3', '7', '11', '15', '4', '8', '12', '16']);
  await expect(fig.locator('.fax__mini--fa2 .fax__mc text')).toHaveText(Array.from({ length: 16 }, (_, i) => String(i + 1)));
  await readouts(fig, { o1: '16', o2: '4', par: '4' });

  await next.click();
  await expect(fig.locator('.fax__cell')).toHaveCount(8);
  await expect(fig.locator('.fax__lse')).toHaveText(['1.313', '2.201', '1.474', '3.201']);
  await readouts(fig, { parts: '1.313、2.201、1.474、3.201', weights: '0.089、0.217、0.105、0.589', lse: '3.730', full: '3.730' });
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  const light = async (key: string, text: string) => {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
  };
  for (const [step, key, text, n] of [
    // SRAM 里的 4 格 + 第一行读数 + 代码一行
    [1, 'tile', 's = q[rows] @ k[cols].T / np.sqrt(d)', 6],
    // 让 m 变大的 3 格 + rescale 那一行 + 代码一行
    [2, 'rescale', 'scale = np.exp(m - m_new)', 5],
    // 跳过的 6 块 + 第一行读数 + 代码一行
    [3, 'skip', 'return min(last // block_k + 1, n_kv)', 8],
    // FlashAttention-2 的小图 + 那一行读数 + 代码一行
    [4, 'order', 'for i in range(-(-T // block_q)):', 3],
    // 分段和合并框（一个 g）+ 权重那一行 + 代码一行
    [5, 'merge', 'w = np.exp(lses - lse)', 3],
  ] as const) {
    await page.goto(URL);
    await stepTo(page, step, mobile);
    await light(key, text);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
  // 第 1 步没有 SRAM 里的块：只亮代码那一行
  await page.goto(URL);
  await stepTo(page, 0, mobile);
  await light('tile', 's = q[rows] @ k[cols].T / np.sqrt(d)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(1);
});

test('pointing at a skipped block lights all six, their readout and the line that decides how many blocks to compute', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await stepTo(page, 3, mobile);
  await point(fig.locator('.fax__skip').first(), mobile);
  await expect(fig.locator('.fax__skip[data-hl-on]')).toHaveCount(6);
  await expect(fig.locator('.fax__row[data-hl="skip"][data-hl-on] [data-v="blocks"]')).toHaveText('10 / 16');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return min(last // block_k + 1, n_kv)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/flash_attention.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def kv_block_count(i, T, S, block_q, block_k, causal):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['SDPA 与 causal mask', 'Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the tile in SRAM keeps the accent fill, its scores the on-accent colour, and the S and P in HBM the warning stroke in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  let fig = await hydrate(page, FIG);
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.fax__cell--hbm rect').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('[data-v="hbm"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
  fig = await stepTo(page, 1);
  expect(await fig.locator('.fax__cell--tile rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.fax__cell--tile text').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
  await fig.getByRole('button', { name: '下一步 →' }).click();
  await fig.getByRole('button', { name: '下一步 →' }).click();
  // 跳过的块有填充色（不是 none），指针落得上去
  expect(await fig.locator('.fax__skip rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--surface'));
});

test('the figure fits, and every label fits its cell, its column or its block at every step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await expectFiguresFit(page);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 6; i++) {
    await expect(fig.locator('.viz-stepper__count')).toHaveText(`${i + 1} / 6`);
    await expectLabelsFit(fig);
    if (i < 5) await press(next, mobile);
  }
  await expectFiguresFit(page);
});

test('the glossary sends HBM and SRAM here; attention-basics and prefill-decode point here, and the two pages link each other', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-hbm', '#gl-sram']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  await expect(page.locator('#related a')).toHaveCount(5);
  for (const other of ['prefill-decode', 'paged-attention', 'activation-fp8-fp4']) await expect(page.locator(`#related a[href$="inference/${other}/"]`), other).toHaveCount(1);
  await expect(page.locator('#related a[href$="distributed/activation-recompute/"]')).toHaveCount(1);
  for (const other of ['transformer/attention-basics', 'inference/prefill-decode']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
  }
  await expect(page.locator('#related a[href$="inference/flash-attention/"]')).toHaveCount(1);
});

test('the inference module lists flash-attention second, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 2)).toEqual(['prefill-decode', 'flash-attention']);
  await expect(page.locator('article[data-topic="flash-attention"]')).toContainText('6 道面试题 · 含手撕');
});
