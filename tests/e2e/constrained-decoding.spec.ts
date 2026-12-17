import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/constrained-decoding/';
const TITLE = 'Constrained decoding 与结构化输出';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const LINES = {
  walk: 'state = step(state, ch)',
  index: 'legal[t] = nxt',
  eos: 'legal[t] = ACCEPT',
  mask: 'w = [math.exp(z - m) if t in legal else 0.0 for t, z in enumerate(logits)]',
  jump: 'text += outs[0]',
} as const;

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
 * D43：按实际渲染的字宽量（viewBox 宽 320）。框里的 token 每边至少留 1.5（框宽 28），索引的格子按 30 的间距；
 * 横条里的字不超过横条宽减 3；边上的字不超过两个圆之间的 23；状态的数字在直径 16 的圆里；行号在 x = 14 右对齐。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    const spanRoom = (t: Element) => (t.parentElement!.querySelector('rect') as SVGRectElement).width.baseVal.value - 3;
    return [
      ...all('.cdx__chip text', () => 28 - 3),
      ...all('.cdx__cell', () => 30 - 3),
      ...all('.cdx__span text', spanRoom),
      ...all('.cdx__elabel', () => 39 - 16),
      ...all('.cdx__state text', () => 16 - 2),
      ...all('.cdx__rowlabel', () => 14 - 1),
    ];
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) expect(x.len, `"${x.label}" fits`).toBeLessThanOrEqual(x.room);
}

test('the stepper walks the toy grammar: the legal tokens, the mask, three calls by hand, none with jump-forward, and the distortion', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 5');
  await expect(fig.locator('.cdx__state--on')).toHaveAttribute('data-s', '0');
  await expect(fig.locator('.cdx__chip--ok text')).toHaveText(['{', '{"']);
  await expect(fig.locator('.cdx__chip--no')).toHaveCount(8);
  await readouts(fig, { legal: '{、{"', masked: '8' });

  await next.click();
  await expect(fig.locator('.cdx__free rect')).toHaveCount(10);
  await expect(fig.locator('.cdx__masked rect')).toHaveCount(2);
  await readouts(fig, { free: '"', pick: '{"', 'p-pick': '0.731', 'p-other': '0.269' });

  await next.click();
  await expect(fig.locator('.cdx__span--tok text')).toHaveText(['{"', 'n', '":']);
  await expect(fig.locator('.cdx__state--on')).toHaveAttribute('data-s', '5');
  await expect(fig.locator('.cdx__cell')).toHaveCount(13);
  await readouts(fig, { decoded: '{" n ":', calls: '3', state: '5' });

  await next.click();
  await expect(fig.locator('.cdx__span--jump text')).toHaveText('{"n":');
  await expect(fig.locator('.cdx__span--tok')).toHaveCount(0);
  await readouts(fig, { forced: '{"n":', calls: '0', retok: '{" n ":' });
  await expect(fig.locator('.cdx__row[data-hl="jump"]')).toHaveText('只有一条路的一段 {"n": 直接拼上，选它调了 0 次模型（逐个解码要 3 次）');

  await next.click();
  await expect(fig.locator('.cdx__masked rect')).toHaveCount(2);
  await expect(fig.locator('.cdx__chip--ok text')).toHaveText(['1', '17']);
  await readouts(fig, { m1: '0.750', m17: '0.250', c1: '0.625', c17: '0.375' });
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [step, key, n] of [
    // 状态 0 下合法的 2 个框 + 索引里 12 个格子 + 读数那一行 + 代码一行
    [0, 'index', 16],
    // 主色的柱（一组）+ mask 以后那一行 + 代码一行
    [1, 'mask', 3],
    // 3 个横条 + 读数那一行 + 代码一行
    [2, 'walk', 5],
    // 状态 5 下合法的 2 个框 + 索引里 12 个格子 + 代码一行
    [2, 'index', 15],
    // 接受状态 + 结束符那一格 + 代码一行
    [2, 'eos', 3],
    // jump-forward 的横条 + 读数那一行 + 代码一行
    [3, 'jump', 3],
    [4, 'mask', 3],
  ] as const) {
    await page.goto(URL);
    await stepTo(page, step, mobile);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), `${step} ${key}`).toHaveCount(n);
  }
});

test('pointing at a legal token, a span, a bar or the end-token cell lights the same key and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [step, target, key, n] of [
    [0, '.cdx__chip--ok rect', 'index', 16],
    [1, '.cdx__masked rect', 'mask', 3],
    [2, '.cdx__span--tok rect', 'walk', 5],
    [2, '.cdx__cell[data-hl="eos"]', 'eos', 3],
    [3, '.cdx__span--jump rect', 'jump', 3],
  ] as const) {
    await page.goto(URL);
    const fig = await stepTo(page, step, mobile);
    await point(fig.locator(target).first(), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
  await page.goto(URL);
  const fig = await stepTo(page, 0, mobile);
  await point(fig.locator('.cdx__chip--ok rect').first(), mobile);
  await expect(fig.locator('.cdx__row[data-hl-on] [data-v="legal"]')).toHaveText('{、{"');
});

test('the code is the algorithm of the figure, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/constrained_decoding.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('DIGITS = "0123456789"');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的常量
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「采样策略：temperature、top-k、top-p 与 min-p」那一页');
});

test('the current state and the legal tokens keep the accent colour and the jump-forward span the warning colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  let fig = await stepTo(page, 1);
  expect(await style(fig.locator('.cdx__state--on circle'), 'fill')).toBe(accent);
  expect(await style(fig.locator('.cdx__state--on text'), 'fill')).toBe(await tokenColor(page, '--on-accent'));
  expect(await style(fig.locator('.cdx__chip--ok rect').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.cdx__masked rect').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('[data-v="p-pick"]'), 'color')).toBe(accent);
  expect(await style(fig.locator('.cdx__chip--no text').first(), 'fill')).toBe(await tokenColor(page, '--text-2'));
  await page.goto(URL);
  fig = await stepTo(page, 3);
  expect(await style(fig.locator('.cdx__span--jump rect'), 'stroke')).toBe(await tokenColor(page, '--warn-text'));
});

test('the figure fits, and every label fits its box, its span or its cell at every step', async ({ page }, info) => {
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

test('the glossary sends JSON here; sampling-strategies and speculative-decoding point here and back', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-json')).toHaveCount(1);
  await expect(page.locator('#gl-json .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['inference/sampling-strategies', 'inference/speculative-decoding'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/constrained-decoding/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
});

test('the inference module lists constrained-decoding ninth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 9)).toEqual(['prefill-decode', 'flash-attention', 'paged-attention', 'continuous-batching', 'prefix-caching', 'kv-tiered-cache', 'pd-disaggregation', 'sampling-strategies', 'constrained-decoding']);
  await expect(page.locator('article[data-topic="constrained-decoding"]')).toContainText('5 道面试题 · 含手撕');
});
