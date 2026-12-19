import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'inference/pd-disaggregation/';
const TITLE = 'PD 分离：prefill 与 decode 分到不同的 GPU';
const CODE = 'figure.ac';
const NAMES = ['放在一起', '分开'];
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

/**
 * D43：按实际渲染的字宽量（viewBox 宽 260）。放在一起时请求名右对齐在 x = 15、卡号右对齐在 x = 31，分开时请求名右对齐在 x = 29，左边都留 1.5；
 * 卡号的左边到请求名的右边为止；刻度的数居中在刻度上，相邻刻度隔 45.8，每个数不超过 17；单位「毫秒」右对齐在 x = 258，左边到「40」的右边（约 x = 222）为止。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    return [
      ...all('[data-pdt="colocated"] .pdt__name', () => 15 - 1.5),
      ...all('[data-pdt="disagg"] .pdt__name', () => 29 - 1.5),
      ...all('.pdt__gpu', () => 31 - 15 - 1),
      ...all('.pdt__axis text', (t) => (t.textContent === '毫秒' ? 258 - 222 : 17)),
    ];
  });
  expect(m.length).toBe(8 + 4 + 12);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
}

/** 对准细线外面的透明命中线：线的中点往下 3px，在细线外面，还在 10px 宽的命中线里 */
async function pointAtHit(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const l = el as SVGLineElement;
    const x = (l.x1.baseVal.value + l.x2.baseVal.value) / 2;
    const y = l.y1.baseVal.value;
    const m = l.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f + 3 };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('pdt__hit');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the two panels: prefill blocks, transfer bars, waits, GPU tags, and the TTFT and longest gap of every request', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, pre, tx, waits, ttft, gap, end, busy] of [
    ['放在一起', 10, 0, 2, ['4.0', '4.0', '20.3', '20.4'], ['6.0', '6.0', '2.1', '2.1'], '38.9', ['38.9', '38.9']],
    ['分开', 4, 4, 1, ['6.0', '6.0', '14.0', '24.0'], ['3.1', '3.1', '8.3', '8.1'], '46.2', ['34.0', '31.8']],
  ] as const) {
    const p = panel(page, name);
    await expect(p.locator('.pdt__pre rect'), name).toHaveCount(pre);
    await expect(p.locator('.pdt__tx'), name).toHaveCount(tx);
    await expect(p.locator('.pdt__wait'), name).toHaveCount(waits);
    await expect(p.locator('.pdt__toks circle'), name).toHaveCount(32);
    await expect(p.locator('.pdt__gap'), name).toHaveCount(4);
    await expect(p.locator('.pdt__name'), name).toHaveText(['A', 'B', 'C', 'D']);
    await expect(p.locator('[data-v^="ttft-"]'), name).toHaveText([...ttft]);
    await expect(p.locator('[data-v^="gap-"]'), name).toHaveText([...gap]);
    await expect(p.locator('[data-v="end"]'), name).toHaveText(end);
    await expect(p.locator('[data-v^="busy"]'), name).toHaveText([...busy]);
  }
  await expect(panel(page, '放在一起').locator('.pdt__gpu')).toHaveText(['卡1', '卡2', '卡1', '卡2']);
  await expect(panel(page, '分开').locator('.pdt__gpu')).toHaveCount(0);
  // 放在一起时 C 的 prompt 分四块；分开时 D 的排队从 10 毫秒到 20 毫秒
  await expect(panel(page, '放在一起').locator('.pdt__pre rect[data-req="C"]')).toHaveCount(4);
  await expect(panel(page, '分开').locator('.pdt__row')).toContainText('prefill 卡跑了 34.0，decode 卡跑了 31.8 毫秒');
  await expect(page.locator('figure.cmp thead th')).toHaveText(['做法', 'decode 的间隔', 'KV 传输', '并行方式', '利用率', '负载']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

test('pointing at a wait, a transfer bar or the longest gap lights the same thing in both panels, its readouts, its column and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await pointAtHit(page, panel(page, '分开').locator('.pdt__wait .pdt__hit'), mobile);
  // 两个面板里的 3 段排队、两个面板的 TTFT 一列（4 × 2）、维度表「负载」一列（表头和两格）、prefill_ttft 的 return
  await expect(page.locator('.pdt__wait[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('.pdt__cell[data-hl-on]')).toHaveCount(8);
  await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(3);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return service + rate * service * service / (2 * (1 - load))');
  await expect(page.locator('[data-hl-on]')).toHaveCount(15);
  await point(panel(page, '分开').locator('.pdt__tx[data-req="C"]'), mobile);
  await expect(page.locator('.pdt__tx[data-hl-on]')).toHaveCount(4);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return total');
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
  await pointAtHit(page, panel(page, '放在一起').locator('.pdt__gap[data-req="A"] .pdt__hit'), mobile);
  // 8 条最长间隔的线、两个面板的最大间隔一列（4 × 2）、维度表「decode 的间隔」一列；代码里没有这一行
  await expect(page.locator('.pdt__gap[data-hl-on]')).toHaveCount(8);
  await expect(page.locator('.pdt__cell[data-hl-on]')).toHaveCount(8);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toHaveCount(0);
  await expect(page.locator('[data-hl-on]')).toHaveCount(19);
});

test('each linked line of the code lights its marks, readouts and column', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['transfer', 'return total', 8],
    ['queue', 'return service + rate * service * service / (2 * (1 - load))', 15],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the cost model of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/pd_disaggregation.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def kv_transfer_time(tokens, kv_per_token, bandwidth, layers, prefill_time,');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 两行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT', 'Continuous batching：迭代级调度与 chunked prefill', 'KV 分层缓存与卸载：显存、主机内存与固态硬盘', 'PagedAttention：分页的 KV cache、块表与写时复制']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the transfer bars and the longest gaps keep the warning stroke, the prefill blocks the accent in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const warn = await tokenColor(page, '--warn-text');
  for (const name of NAMES) {
    const p = panel(page, name);
    expect(await style(p.locator('.pdt__gapline').first(), 'stroke'), name).toBe(warn);
    expect(await style(p.locator('.pdt__pre rect').first(), 'stroke'), name).toBe(accent);
    expect(await style(p.locator('.pdt__toks circle').first(), 'fill'), name).toBe(accent);
    expect(await style(p.locator('[data-v="ttft-D"]'), 'color'), name).toBe(accent);
    expect(await style(p.locator('.pdt__name').first(), 'fill'), name).toBe(await tokenColor(page, '--text'));
  }
  expect(await style(panel(page, '分开').locator('.pdt__tx').first(), 'stroke')).toBe(warn);
  expect(await style(panel(page, '放在一起').locator('.pdt__gpu').first(), 'fill')).toBe(await tokenColor(page, '--text-2'));
});

test('the panels sit side by side on desktop and stack on mobile, with no arrows, and the timelines and labels fit', async ({ page }, info) => {
  await page.goto(URL);
  const [a, b] = await Promise.all(NAMES.map(async (n) => (await panel(page, n).locator('.cmp__panel').boundingBox())!));
  if (info.project.name === 'mobile') expect(b.y).toBeGreaterThan(a.y + a.height - 1);
  else expect(Math.abs(b.y - a.y)).toBeLessThan(1);
  expect(Math.abs(b.width - a.width)).toBeLessThan(1);
  for (const arrow of await page.locator('figure.cmp .cmp__arrow').all()) await expect(arrow).toBeHidden();
  for (const [name, box] of [
    [NAMES[0], a],
    [NAMES[1], b],
  ] as const) {
    const svg = (await panel(page, name).locator('.viz-svg').boundingBox())!;
    expect(svg.x, name).toBeGreaterThanOrEqual(box.x - 0.5);
    expect(svg.x + svg.width, name).toBeLessThanOrEqual(box.x + box.width + 0.5);
  }
  await expectLabelsFit(page.locator('figure.cmp'));
  await expectFiguresFit(page);
});

test('the glossary sends PD here; prefill-decode, continuous-batching, kv-tiered-cache and moe-inference point here', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-pd')).toHaveCount(1);
  await expect(page.locator('#gl-pd .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['inference/prefill-decode', 'inference/continuous-batching', 'inference/kv-tiered-cache', 'inference/moe-inference'];
  await expect(page.locator('#related a')).toHaveCount(others.length + 1); // 另一条是 rl-gym/rl-frameworks（plan 10c），它的 spec 检查双向
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/pd-disaggregation/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await expect(page.locator('#gl-pd .gl-pop__link'), other).toHaveAttribute('href', /inference\/pd-disaggregation\/$/);
    await page.goto(URL);
  }
});

test('the inference module lists pd-disaggregation seventh, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 7)).toEqual(['prefill-decode', 'flash-attention', 'paged-attention', 'continuous-batching', 'prefix-caching', 'kv-tiered-cache', 'pd-disaggregation']);
  await expect(page.locator('article[data-topic="pd-disaggregation"]')).toContainText('5 道面试题 · 含手撕');
});
