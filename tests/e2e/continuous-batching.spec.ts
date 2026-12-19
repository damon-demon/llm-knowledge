import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'inference/continuous-batching/';
const TITLE = 'Continuous batching：迭代级调度与 chunked prefill';
const CODE = 'figure.ac';
const NAMES = ['静态 batch', '迭代级调度', 'chunked prefill'];
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

/**
 * D43：按实际渲染的字宽量（viewBox 宽 240）。行名右对齐在 x = 13，左边留 1.5；
 * 刻度的数居中在刻度上，相邻刻度隔 38.6，每个数不超过 17；单位「毫秒」右对齐在 x = 238，左边到「50」的右边（约 x = 218）为止。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    return [...all('.cbt__name', () => 13 - 1.5), ...all('.cbt__axis text', (t) => (t.textContent === '毫秒' ? 238 - 218 : 17))];
  });
  expect(m.length).toBe(12 + 21);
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
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('cbt__hit');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the three panels: prefill blocks, held slots, D waiting, and the TTFT and longest gap of every request', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, pre, held, steps, ttft, gap, end] of [
    ['静态 batch', 4, 2, 14, ['11.0', '11.0', '11.0', '38.0'], ['2.2', '2.2', '2.2', '2.1'], '54.3'],
    ['迭代级调度', 4, 0, 9, ['11.0', '11.0', '11.0', '25.5'], ['18.1', '2.2', '18.1', '2.2'], '44.3'],
    ['chunked prefill', 6, 0, 10, ['8.0', '8.0', '13.1', '29.7'], ['8.0', '5.1', '8.0', '2.2'], '46.3'],
  ] as const) {
    const p = panel(page, name);
    await expect(p.locator('.cbt__pre rect'), name).toHaveCount(pre);
    await expect(p.locator('.cbt__held'), name).toHaveCount(held);
    await expect(p.locator('.cbt__steps line'), name).toHaveCount(steps);
    await expect(p.locator('.cbt__toks circle'), name).toHaveCount(24);
    await expect(p.locator('.cbt__wait'), name).toHaveCount(1);
    await expect(p.locator('.cbt__gap'), name).toHaveCount(4);
    await expect(p.locator('.cbt__name'), name).toHaveText(['A', 'B', 'C', 'D']);
    await expect(p.locator('[data-v^="ttft-"]'), name).toHaveText([...ttft]);
    await expect(p.locator('[data-v^="gap-"]'), name).toHaveText([...gap]);
    await expect(p.locator('[data-v="end"]'), name).toHaveText(end);
    await expect(p.locator('.cbt__row'), name).toContainText(`共 ${steps} 步`);
  }
  // chunked prefill 里 D 的 prompt 分三块
  await expect(panel(page, 'chunked prefill').locator('.cbt__pre rect[data-req="D"]')).toHaveCount(3);
  await expect(page.locator('figure.cmp thead th')).toHaveText(['做法', '新请求何时加入', 'prefill 怎么放', 'token 间隔', '代价']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

test('pointing at the queue, a prefill block or the longest gap lights the same thing in every panel, its readouts, its column and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await pointAtHit(page, panel(page, '静态 batch').locator('.cbt__wait .cbt__hit'), mobile);
  // 三个面板里 D 的排队、三个面板的 TTFT 一列（4 × 3）、维度表「新请求何时加入」一列（表头和三格）、simulate 里收进新请求的一行
  await expect(page.locator('.cbt__wait[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('.cbt__cell[data-hl-on]')).toHaveCount(12);
  await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(4);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('r = waiting.pop(0)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(20);
  await point(panel(page, 'chunked prefill').locator('.cbt__pre rect[data-req="D"]').first(), mobile);
  await expect(page.locator('.cbt__pre[data-hl-on]')).toHaveCount(3);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('take = left if policy != "chunked" else min(left, budget - used)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
  await pointAtHit(page, panel(page, '迭代级调度').locator('.cbt__gap[data-req="A"] .cbt__hit'), mobile);
  // 12 条最长间隔的线、三个面板的最大间隔一列（4 × 3）、维度表「token 间隔」一列和 max_gap 的 return
  await expect(page.locator('.cbt__gap[data-hl-on]')).toHaveCount(12);
  await expect(page.locator('.cbt__cell[data-hl-on]')).toHaveCount(12);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('return max(b - a for a, b in zip(r["out"], r["out"][1:]))');
  await expect(page.locator('[data-hl-on]')).toHaveCount(29);
});

test('each linked line of the code lights its marks, readouts and column', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['join', 'r = waiting.pop(0)', 20],
    ['chunk', 'take = left if policy != "chunked" else min(left, budget - used)', 8],
    ['gap', 'return max(b - a for a, b in zip(r["out"], r["out"][1:]))', 29],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the scheduler of the figure, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/continuous_batching.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def simulate(requests, policy, slots=3, budget=96, c0=2.0, c1=0.0625):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT', 'PagedAttention：分页的 KV cache、块表与写时复制', 'FlashAttention 1/2/3：分块、online softmax 与 split-KV', '训推不一致与修正']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the longest gaps keep the warning stroke, the prefill blocks the accent and the held slots the surface in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  for (const name of NAMES) {
    const p = panel(page, name);
    expect(await style(p.locator('.cbt__gapline').first(), 'stroke'), name).toBe(await tokenColor(page, '--warn-text'));
    expect(await style(p.locator('.cbt__pre rect').first(), 'stroke'), name).toBe(accent);
    expect(await style(p.locator('.cbt__toks circle').first(), 'fill'), name).toBe(accent);
    expect(await style(p.locator('[data-v="ttft-D"]'), 'color'), name).toBe(accent);
  }
  expect(await style(panel(page, '静态 batch').locator('.cbt__held').first(), 'fill')).toBe(await tokenColor(page, '--surface-2'));
  expect(await style(panel(page, '静态 batch').locator('.cbt__name').first(), 'fill')).toBe(await tokenColor(page, '--text'));
});

test('the panels sit side by side on desktop and stack on mobile, with no arrows, and the timelines and labels fit', async ({ page }, info) => {
  await page.goto(URL);
  const boxes: { x: number; y: number; width: number; height: number }[] = [];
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
  // 时间线整个在自己的面板里
  for (const [name, box] of NAMES.map((n, i) => [n, boxes[i]] as const)) {
    const svg = (await panel(page, name).locator('.viz-svg').boundingBox())!;
    expect(svg.x, name).toBeGreaterThanOrEqual(box.x - 0.5);
    expect(svg.x + svg.width, name).toBeLessThanOrEqual(box.x + box.width + 0.5);
  }
  await expectLabelsFit(page.locator('figure.cmp'));
  await expectFiguresFit(page);
});

test('prefill-decode, train-inference-mismatch and pd-disaggregation point here', async ({ page }) => {
  await page.goto(URL);
  const others = ['inference/prefill-decode', 'alignment-rl/train-inference-mismatch', 'inference/pd-disaggregation'];
  // 另外还有 rl-gym/async-rollout（它的 spec 查这一条）
  await expect(page.locator('#related a')).toHaveCount(others.length + 1);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/continuous-batching/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
});

test('the inference module lists continuous-batching fourth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 4)).toEqual(['prefill-decode', 'flash-attention', 'paged-attention', 'continuous-batching']);
  await expect(page.locator('article[data-topic="continuous-batching"]')).toContainText('5 道面试题 · 含手撕');
});
