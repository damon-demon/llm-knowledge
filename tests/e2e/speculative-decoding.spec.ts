import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/speculative-decoding/';
const TITLE = '投机解码：draft–verify 与无损的拒绝采样';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  accept: 'if rng.random() < min(1.0, p[x] / q[x]):',
  tokens: 'return (1 - alpha ** (gamma + 1)) / (1 - alpha)',
  speedup: 'return expected_tokens(alpha, gamma) / (gamma * c + 1)',
  best: 'return best',
} as const;

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};
const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const press = async (fig: Locator, name: string, key: string, times = 1) => {
  const s = slider(fig, name);
  await s.focus();
  for (let i = 0; i < times; i++) await s.press(key);
};

/**
 * 对准细的或空心的图元：hit 是折线外面的透明命中线，取第 1、2 个点连线的中点往下 3 个单位（在 1.5 宽的折线外、10 宽的命中线里）；
 * ring 是空心的圈，取它右边的描边。先确认这一点上最上面的元素就是它，再悬停或点一下。
 */
async function pointAt(page: Page, el: Locator, kind: 'hit' | 'ring', mobile: boolean) {
  await el.evaluate((e) => e.scrollIntoView({ block: 'center' }));
  const xy = await el.evaluate((e, k) => {
    let x: number;
    let y: number;
    if (k === 'hit') {
      const pts = (e as SVGPolylineElement).points;
      [x, y] = [(pts[0].x + pts[1].x) / 2, (pts[0].y + pts[1].y) / 2 + 3];
    } else {
      const c = e as SVGCircleElement;
      [x, y] = [c.cx.baseVal.value + c.r.baseVal.value, c.cy.baseVal.value];
    }
    const m = (e as SVGGraphicsElement).getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  }, kind);
  const cls = await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy);
  expect(cls).toBe(kind === 'hit' ? 'sdx__hit' : 'sdx__best');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the explorable: the default draft, the setting of the calculation question, a break-even draft and a free draft', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  for (const [name, text] of [['接受率 α', '0.80'], ['草稿长度 γ', '4'], ['草稿的相对时间 c', '0.10']] as const) {
    await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', text);
  }
  await readouts(fig, { alpha: '0.80', gamma: '4', tau: '3.36', cost: '1.40', speedup: '2.40', best: '6', 'best-s': '2.47' });
  await expect(fig.locator('.sdx__bar')).toHaveCount(8);
  await expect(fig.locator('.sdx__bar--on')).toHaveAttribute('data-g', '4');
  await expect(fig.locator('.sdx__dot')).toHaveCount(8);
  await expect(fig.locator('.sdx__read')).not.toContainText('不比逐个解码快');
  // spec-dec-calc：α 0.7、γ 3、c 0.1
  await press(fig, '接受率 α', 'ArrowLeft', 2);
  await press(fig, '草稿长度 γ', 'ArrowLeft');
  await readouts(fig, { alpha: '0.70', gamma: '3', tau: '2.53', cost: '1.30', speedup: '1.95', best: '4', 'best-s': '1.98' });
  await expect(fig.locator('.sdx__bar--on')).toHaveAttribute('data-g', '3');
  // α = c = 0.5：最好的是 γ = 1，只是持平
  await press(fig, '接受率 α', 'Home');
  await press(fig, '草稿的相对时间 c', 'End');
  await readouts(fig, { alpha: '0.50', tau: '1.88', cost: '2.50', speedup: '0.75', best: '1', 'best-s': '1.00' });
  await expect(fig.locator('.sdx__read')).toContainText('α 不大于 c，γ 取多少都不比逐个解码快');
  // spec-dec-compare：c = 0，α 0.95 和 0.5，γ 8
  await press(fig, '草稿的相对时间 c', 'Home');
  await press(fig, '草稿长度 γ', 'End');
  await readouts(fig, { tau: '2.00', cost: '1.00', speedup: '2.00', best: '8', 'best-s': '2.00' });
  await press(fig, '接受率 α', 'End');
  await readouts(fig, { alpha: '0.95', gamma: '8', tau: '7.40', speedup: '7.40', best: '8' });
  await expect(fig.locator('.sdx__read')).not.toContainText('不比逐个解码快');
  expect(errors).toEqual([]);
});

test('pointing at the bars, the line, the ring or a readout lights the same thing and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  await point(fig.locator('.sdx__bar--on'), mobile);
  await expect(fig.locator('.sdx__row[data-hl-on] [data-v="tau"]')).toHaveText('3.36');
  await expect(lit).toContainText(LINES.tokens);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAt(page, fig.locator('.sdx__hit'), 'hit', mobile);
  await expect(fig.locator('.sdx__row[data-hl-on] [data-v="speedup"]')).toHaveText('2.40');
  await expect(lit).toContainText(LINES.speedup);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAt(page, fig.locator('.sdx__best'), 'ring', mobile);
  await expect(fig.locator('.sdx__row[data-hl-on] [data-v="best"]')).toHaveText('6');
  await expect(lit).toContainText(LINES.best);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // 接受率只有读数那一行：读数和代码一行
  await point(fig.locator('.sdx__row[data-hl="accept"]'), mobile);
  await expect(lit).toContainText(LINES.accept);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  // 读数那一行也点亮图里的柱
  await point(fig.locator('.sdx__row[data-hl="tokens"]'), mobile);
  await expect(fig.locator('.sdx__tokens[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
});

test('each linked line of the code lights its part of the figure', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await hydrate(page, FIG);
  const code = page.locator(CODE);
  for (const [key, n] of [['accept', 2], ['tokens', 3], ['speedup', 3], ['best', 3]] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the algorithm of the figure, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/speculative_decoding.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def residual_distribution(p, q):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT', '采样策略：temperature、top-k、top-p 与 min-p', 'Constrained decoding 与结构化输出']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the current bar keeps the accent colour and the best ring the warning colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.sdx__bar--on').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.sdx__best').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('.sdx__line').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--text'));
  expect(await fig.locator('[data-v="speedup"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figure fits, the labels fit their slots, and the sliders line up', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  // 横轴的数居中在 33 宽的格子里，纵轴的数右对齐在 x = 27，左边留 1.5；轴名在 300 宽的图里
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room }));
    return [...all('.sdx__g', 33 - 3), ...all('.sdx__tick', 27 - 1.5), ...all('.sdx__axis', 264)];
  });
  expect(m.length).toBe(8 + 5 + 1);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
  const rows = await fig.locator('.viz-slider').evaluateAll((els) =>
    els.map((el) => {
      const name = el.querySelector('.viz-slider__label span')!;
      const range = el.querySelector('input[type="range"]')!;
      return { name: name.getBoundingClientRect().height / parseFloat(getComputedStyle(name).fontSize), box: el.getBoundingClientRect().left, left: range.getBoundingClientRect().left };
    }),
  );
  expect(rows).toHaveLength(3);
  for (const r of rows) expect(r.name).toBeLessThan(2);
  // 排在同一栏的滑块（电脑上是第 1 和第 3 个，手机上全部），滑条的左端对齐
  const sameColumn = rows.filter((r) => Math.abs(r.box - rows[0].box) < 1);
  expect(sameColumn.length).toBeGreaterThan(1);
  for (const r of sameColumn) expect(Math.abs(r.left - rows[0].left)).toBeLessThan(1);
});

test('prefill-decode, sampling-strategies, constrained-decoding and medusa-eagle-mtp point here and back', async ({ page }) => {
  await page.goto(URL);
  const others = ['inference/prefill-decode', 'inference/sampling-strategies', 'inference/constrained-decoding', 'inference/medusa-eagle-mtp'];
  await expect(page.locator('#related a')).toHaveCount(others.length + 1); // 另一条是 rl-gym/rl-frameworks（plan 10c），它的 spec 检查双向
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/speculative-decoding/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
});

test('the inference module lists speculative-decoding tenth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(7, 10)).toEqual(['sampling-strategies', 'constrained-decoding', 'speculative-decoding']);
  await expect(page.locator('article[data-topic="speculative-decoding"]')).toContainText('6 道面试题 · 含手撕');
});
