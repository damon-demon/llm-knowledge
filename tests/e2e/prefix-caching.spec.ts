import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/prefix-caching/';
const TITLE = 'Prefix caching：radix tree、前缀命中与驱逐';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';

/** 按按钮：触屏上点按（照 flash-attention.spec.ts：click 会把鼠标移过去，可能正好停在带 data-hl 的元素上） */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 5`);
  return fig;
}

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

/**
 * D43：按实际渲染的字宽量（viewBox 宽 208）。格子里的 token 每边至少留 1.5（格子宽 20）；
 * 节点下面的小字从格子左边 1 开始，不超过最短的节点（2 个 token，宽 40）；「根」居中在 x = 7，左右各留 1；
 * 第 ⑤ 步存了状态的说明从 x = 103 开始，右边留 2。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    return [...all('.rdx__lbl', () => 20 - 3), ...all('.rdx__meta', (t) => (t.textContent === '根' ? 12 : 40 - 2)), ...all('.rdx__ckpt text', () => 208 - 2 - 103)];
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) expect(x.len, `"${x.label}" fits`).toBeLessThanOrEqual(x.room);
}

test('the stepper walks the requests through the radix tree with exact hits, cache sizes and the evicted leaf', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 5');
  await expect(fig.locator('.rdx__node')).toHaveCount(1);
  await expect(fig.locator('.rdx__node--new .rdx__lbl')).toHaveText(['S1', 'S2', 'S3', 'S4', 'a1', 'a2']);
  await readouts(fig, { hit: '0', computed: '6', size: '6' });

  await next.click();
  await expect(fig.locator('.rdx__node')).toHaveCount(3);
  await expect(fig.locator('.rdx__node--hit .rdx__lbl')).toHaveText(['S1', 'S2', 'S3', 'S4']);
  await expect(fig.locator('.rdx__node--new .rdx__lbl')).toHaveText(['b1', 'b2', 'b3']);
  await readouts(fig, { 'hit-toks': 'S1 S2 S3 S4', hit: '4', computed: '3', size: '9', split: 'a1 a2' });

  await next.click();
  await expect(fig.locator('.rdx__node')).toHaveCount(4);
  await expect(fig.locator('.rdx__node--hit')).toHaveCount(2);
  await readouts(fig, { 'hit-toks': 'S1 S2 S3 S4 a1 a2', hit: '6', computed: '2', size: '11' });

  await next.click();
  await expect(fig.locator('.rdx__node')).toHaveCount(5);
  await expect(fig.locator('.rdx__node--evicted .rdx__lbl')).toHaveText(['c1', 'c2']);
  await expect(fig.locator('.rdx__meta')).toHaveText(['根', 't4 ×2', 't3', 't3 删掉', 't2 ×1', 't4 ×1']);
  await readouts(fig, { hit: '4', computed: '3', size: '12', evicted: 'c1 c2' });
  await expect(fig.locator('.rdx__row[data-hl="evict"]')).toHaveText('11 + 3 > 12：删掉 c1 c2，更旧的 b1 b2 b3 锁着');

  await next.click();
  await expect(fig.locator('.rdx__node')).toHaveCount(4);
  await expect(fig.locator('.rdx__node--stale .rdx__lbl')).toHaveText(['a1', 'a2']);
  await expect(fig.locator('.rdx__ckpt')).toHaveCount(1);
  await readouts(fig, { hit: '6', usable: '4', computed: '3' });
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the tree and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [step, key, text, n] of [
    // 切出来的下半段 + 切开那一行 + 代码一行
    [1, 'split', 'node.tokens = node.tokens[k:]', 3],
    // 命中的两个节点 + 命中那一行 + 代码一行
    [2, 'match', 'k = common_len(child.tokens, tokens[n:])', 4],
    // 删掉的叶子 + 删掉那一行 + 代码一行
    [3, 'evict', 'leaf = min(leaves, key=lambda x: x.last)', 3],
    // 引用计数大于 0 的 3 个节点下面的小字 + 代码一行
    [3, 'lock', 'x.ref += 1', 4],
    // 状态没存的节点 + 存了状态的位置 + 那一步的读数 + 代码一行
    [4, 'ckpt', 'return hit // interval * interval', 4],
  ] as const) {
    await page.goto(URL);
    await stepTo(page, step, mobile);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('pointing at the evicted leaf or the stored state lights its row and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  let fig = await stepTo(page, 3, mobile);
  await point(fig.locator('.rdx__node--evicted .rdx__tok').first(), mobile);
  await expect(fig.locator('.rdx__row[data-hl-on] [data-v="evicted"]')).toHaveText('c1 c2');
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('leaf = min(leaves, key=lambda x: x.last)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await page.goto(URL);
  fig = await stepTo(page, 4, mobile);
  await point(fig.locator('.rdx__ckpt polygon'), mobile);
  await expect(fig.locator('.rdx__node--stale[data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return hit // interval * interval');
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
});

test('the code is the radix tree of the figure, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/prefix_caching.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('class Node:');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 Node 和 common_len
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['PagedAttention：分页的 KV cache、块表与写时复制', 'Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT', 'Continuous batching：迭代级调度与 chunked prefill']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('hits keep the accent fill and on-accent labels, and the stale node and the stored state the warning colours in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  let fig = await stepTo(page, 1);
  expect(await style(fig.locator('.rdx__node--hit .rdx__tok').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('.rdx__node--hit .rdx__lbl').first(), 'fill')).toBe(await tokenColor(page, '--on-accent'));
  expect(await style(fig.locator('.rdx__node--new .rdx__tok').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('[data-v="hit"]'), 'color')).toBe(accent);
  await page.goto(URL);
  fig = await stepTo(page, 4);
  const warn = await tokenColor(page, '--warn-text');
  expect(await style(fig.locator('.rdx__node--stale .rdx__tok').first(), 'stroke')).toBe(warn);
  expect(await style(fig.locator('.rdx__ckpt polygon'), 'fill')).toBe(warn);
  expect(await style(fig.locator('.rdx__node--old .rdx__tok').first(), 'fill')).toBe(await tokenColor(page, '--surface-2'));
});

test('the figure fits, and every label fits its cell or its node at every step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await expectFiguresFit(page);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 5; i++) {
    await expect(fig.locator('.viz-stepper__count')).toHaveText(`${i + 1} / 5`);
    await expectLabelsFit(fig);
    if (i < 4) await press(next, mobile);
  }
  await expectFiguresFit(page);
});

test('the glossary sends LRU here; paged-attention, parallel-thinking, kv-tiered-cache and hybrid-architectures point here', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-lru')).toHaveCount(1);
  await expect(page.locator('#gl-lru .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['inference/paged-attention', 'reasoning/parallel-thinking', 'inference/kv-tiered-cache'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/prefix-caching/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
  await page.goto('architectures/hybrid-architectures/');
  await expect(page.locator('.article')).toContainText(`「${TITLE}」那一页`);
});

test('the inference module lists prefix-caching fifth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 5)).toEqual(['prefill-decode', 'flash-attention', 'paged-attention', 'continuous-batching', 'prefix-caching']);
  await expect(page.locator('article[data-topic="prefix-caching"]')).toContainText('5 道面试题 · 含手撕');
});
