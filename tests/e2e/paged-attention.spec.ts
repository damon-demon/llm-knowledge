import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'inference/paged-attention/';
const TITLE = 'PagedAttention：分页的 KV cache、块表与写时复制';
const CODE = 'figure.ac';
const NAMES = ['连续', '分页', '分页 + 写时复制'];
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

/**
 * D43：按实际渲染的字宽量（viewBox 宽 200）。格子宽 20，格子里的数和表头的数每边至少留 1.5；
 * 行名右对齐在 x = 32，左边留 3；右边的说明从 x = 128 起，到画布右边留 3。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    return [
      ...all('.pkv__cell text', () => 20 - 3),
      ...all('.pkv__rowlabel', () => 32 - 3),
      ...all('.pkv__head text', (t) => (t.textContent === '槽' ? 32 - 3 : t.textContent === '存的是' ? 200 - 128 - 3 : 20 - 3)),
      ...all('.pkv__note', () => 200 - 128 - 3),
    ];
  });
  expect(m.length).toBe(39 + 43 + 39);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
}

test('the three panels: 21, 21 and 17 slots hold KV; 11, 3 and 3 slots wasted; the block tables and what each block holds', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, a, r2, shared, copy, waste, ext, free, kv, prompt] of [
    ['连续', 7, 14, 0, 0, 9, 2, 0, '21', '12'],
    ['分页', 7, 14, 0, 0, 3, 0, 8, '21', '12'],
    ['分页 + 写时复制', 7, 3, 4, 3, 3, 0, 12, '17', '8'],
  ] as const) {
    const p = panel(page, name);
    for (const [cls, n] of [['a', a], ['r2', r2], ['shared', shared], ['copy', copy], ['waste', waste], ['ext', ext], ['free', free]] as const) {
      await expect(p.locator(`.pkv__cell--${cls}`), `${name} ${cls}`).toHaveCount(n);
    }
    await expect(p.locator('.pkv__rowlabel'), name).toHaveCount(8);
    await expect(p.locator('[data-v="kv"]'), name).toHaveText(kv);
    await expect(p.locator('[data-v="prompt"]'), name).toHaveText(prompt);
  }
  const c = panel(page, '连续');
  await expect(c.locator('[data-v="internal"]')).toHaveText('9');
  await expect(c.locator('[data-v="external"]')).toHaveText('2');
  await expect(c.locator('.pkv__rowlabel')).toHaveText(['槽 0', '槽 4', '槽 8', '槽 12', '槽 16', '槽 20', '槽 24', '槽 28']);
  await expect(c.locator('.pkv__note')).toHaveText(['A 预留 10 槽', 'B 预留 10 槽', 'C 预留 10 槽', '剩 2 槽']);
  await expect(c.locator('[data-hl="table"]')).toHaveCount(0);
  const p = panel(page, '分页');
  await expect(p.locator('[data-v="internal"]')).toHaveText('3');
  await expect(p.locator('[data-v="free"]')).toHaveText('2');
  await expect(p.locator('[data-v="ta"], [data-v="tb"], [data-v="tc"]')).toHaveText(['0、5', '1、2', '3、4']);
  await expect(p.locator('.pkv__note')).toHaveText(['A 块 0', 'B 块 0', 'B 块 1', 'C 块 0', 'C 块 1', 'A 块 1', '空闲', '空闲']);
  const w = panel(page, '分页 + 写时复制');
  await expect(w.locator('[data-v="free"]')).toHaveText('3');
  await expect(w.locator('[data-v="copies"]')).toHaveText('1');
  await expect(w.locator('[data-v="ref"]')).toHaveText('2');
  await expect(w.locator('[data-v="ta"], [data-v="tb"], [data-v="tc"]')).toHaveText(['0、3', '1、4', '1、2']);
  await expect(w.locator('.pkv__note')).toHaveText(['A 块 0', 'B、C 块 0 ×2', 'C 块 1', 'A 块 1', 'B 块 1（复制）', '空闲', '空闲', '空闲']);
  // 共用的块 1 里是 B、C 共同的提示位置 0 到 3；复制出来的块 4 是 B 的位置 4 到 6
  await expect(w.locator('.pkv__cell--shared text')).toHaveText(['0', '1', '2', '3']);
  await expect(w.locator('.pkv__cell--copy text')).toHaveText(['4', '5', '6']);
  const blocks = (cls: string) => w.locator(`.pkv__cell--${cls}`).evaluateAll((els) => [...new Set(els.map((el) => el.getAttribute('data-bo')!.split('-')[0]))]);
  expect(await blocks('shared')).toEqual(['1']);
  expect(await blocks('copy')).toEqual(['4']);
  await expect(page.locator('figure.cmp thead th')).toHaveText(['做法', '浪费来源', '能否共享', 'kernel 是否要改', '分配粒度']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

test('pointing at a wasted slot, the shared block, the copied block or a block table lights the same thing, its column and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await point(panel(page, '连续').locator('.pkv__cell--ext').first(), mobile);
  // 三个面板的碎片格子和读数（4 + 2 + 2），维度表的「浪费来源」一列（表头和三格），没有代码
  await expect(page.locator('.pkv__g[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('.pkv__row[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(4);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toHaveCount(0);
  await expect(page.locator('[data-hl-on]')).toHaveCount(12);
  await point(panel(page, '分页 + 写时复制').locator('.pkv__cell--shared').first(), mobile);
  // 共用的块、它的说明、引用计数那一行、「能否共享」一列和 fork 里引用计数加 1 的一行
  await expect(page.locator('.pkv__note[data-hl-on]')).toHaveText(['B、C 块 0 ×2']);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('self.ref[b] += 1');
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
  await point(panel(page, '分页 + 写时复制').locator('.pkv__cell--copy').first(), mobile);
  await expect(page.locator('.pkv__note[data-hl-on]')).toHaveText(['B 块 1（复制）']);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('self.k_pool[new], self.v_pool[new] = self.k_pool[table[-1]], self.v_pool[table[-1]]');
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
  await point(panel(page, '分页').locator('.pkv__row[data-hl="table"]'), mobile);
  // 两个分页面板的块表、「kernel 是否要改」一列和按块表取 K 的一行
  await expect(page.locator('.pkv__row[data-hl-on]')).toHaveCount(2);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('k = k_pool[block_table]');
  await expect(page.locator('[data-hl-on]')).toHaveCount(7);
});

test('each linked line of the code lights its blocks, readouts and column', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['cow', 'self.k_pool[new], self.v_pool[new] = self.k_pool[table[-1]], self.v_pool[table[-1]]', 4],
    ['shared', 'self.ref[b] += 1', 8],
    ['table', 'k = k_pool[block_table].reshape(-1, k_pool.shape[-1])[:seq_len]', 7],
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
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/paged_attention.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('class BlockAllocator:');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 class 和 __init__ 两行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT', 'FlashAttention 1/2/3：分块、online softmax 与 split-KV']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the wasted slots keep the warning fill and stroke, the free blocks the surface, and the readouts the accent in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const rect = (name: string, cls: string, prop: 'fill' | 'stroke') =>
    panel(page, name).locator(`.pkv__cell--${cls} rect`).first().evaluate((el, p) => getComputedStyle(el)[p], prop);
  const warnBg = await tokenColor(page, '--warn-bg');
  const warnText = await tokenColor(page, '--warn-text');
  for (const [name, cls] of [['连续', 'waste'], ['连续', 'ext'], ['分页', 'waste']] as const) {
    expect(await rect(name, cls, 'fill'), `${name} ${cls}`).toBe(warnBg);
    expect(await rect(name, cls, 'stroke'), `${name} ${cls}`).toBe(warnText);
  }
  expect(await rect('分页', 'free', 'fill')).toBe(await tokenColor(page, '--surface'));
  const accent = await tokenColor(page, '--accent');
  for (const name of NAMES) {
    expect(await panel(page, name).locator('[data-v="kv"]').evaluate((el) => getComputedStyle(el).color), name).toBe(accent);
  }
  expect(await panel(page, '分页').locator('.pkv__cell--a text').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--text'));
});

test('the panels sit side by side on desktop and stack on mobile, with no arrows, and the labels and figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const boxes = [];
  for (const name of NAMES) boxes.push((await panel(page, name).locator('.cmp__panel').boundingBox())!);
  const [a, b, c] = boxes;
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

test('prefill-decode and flash-attention point here, and the three inference pages link each other', async ({ page }) => {
  await page.goto(URL);
  const others = ['inference/prefill-decode', 'inference/flash-attention'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/paged-attention/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
});

test('the inference module lists paged-attention third, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['prefill-decode', 'flash-attention', 'paged-attention']);
  await expect(page.locator('article[data-topic="paged-attention"]')).toContainText('5 道面试题 · 含手撕');
});
