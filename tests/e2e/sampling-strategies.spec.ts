import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/sampling-strategies/';
const TITLE = '采样策略：temperature、top-k、top-p 与 min-p';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  temp: 'return logits / temperature',
  topk: 'return np.where(logits >= kth, logits, -np.inf)',
  topp: 'n = int(np.searchsorted(cum, p)) + 1',
  minp: 'return np.where(probs >= min_p * probs.max(), logits, -np.inf)',
  renorm: 'return softmax(z)',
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

/** 对准细线外面的透明命中线：竖线往右挪 3px、横线往下挪 3px，在 1.5px 宽的线外、10px 宽的命中线里；先确认这一点上最上面的是命中线 */
async function pointAtHit(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const l = el as SVGLineElement;
    const [x1, x2, y1, y2] = [l.x1, l.x2, l.y1, l.y2].map((a) => a.baseVal.value);
    const vertical = x1 === x2;
    const x = (x1 + x2) / 2 + (vertical ? 3 : 0);
    const y = (y1 + y2) / 2 + (vertical ? 0 : 3);
    const m = l.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('smp__hit');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the explorable: top-p keeps two tokens at T 1, eight at T 2; min-p keeps three at T 2 and all twelve at T 3; top-k 5 on the flat preset', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const plot = fig.locator('.smp');
  for (const [name, text] of [['预设', '尖锐（床前明月）'], ['温度', '1.0'], ['top-k', '不截'], ['top-p', '0.90'], ['min-p', '不截']] as const) {
    await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', text);
  }
  await readouts(fig, { q0: '0.80', h0: '0.74', topk: '不截', topp: '2 个', minp: '不截', kept: '2', top: '0.88', h1: '0.37' });
  await expect(fig.locator('.smp__final rect')).toHaveCount(2);
  await expect(fig.locator('.smp__mark')).toHaveCount(10);
  await expect(fig.locator('.smp__p')).toHaveCount(1);
  await expect(fig.locator('.smp__k, .smp__m')).toHaveCount(0);
  // 温度 2：头部变薄，top-p 要 8 个才凑够 0.9
  await press(fig, '温度', 'ArrowRight', 10);
  await expect(slider(fig, '温度')).toHaveAttribute('aria-valuetext', '2.0');
  await readouts(fig, { q0: '0.46', h0: '1.78', topp: '8 个', kept: '8', top: '0.50' });
  // 换成 min-p 0.1：只留 3 个
  await press(fig, 'top-p', 'End');
  await press(fig, 'min-p', 'ArrowRight', 2);
  await expect(slider(fig, 'min-p')).toHaveAttribute('aria-valuetext', '0.10');
  await readouts(fig, { topp: '不截', minp: '3 个', kept: '3', top: '0.60', h1: '0.94' });
  await expect(fig.locator('.smp__mark[data-hl="minp"]')).toHaveCount(9);
  // 温度 3：min-p 的窗口变宽，全部留下
  await press(fig, '温度', 'End');
  await readouts(fig, { minp: '12 个', kept: '12', h0: '2.17', h1: '2.17' });
  await expect(fig.locator('.smp__mark')).toHaveCount(0);
  await expect(fig.locator('.smp__m')).toHaveCount(1);
  // 平坦的预设、温度 1：min-p 0.1 留 10 个；top-k 5 砍掉一半说得通的字
  await press(fig, '预设', 'End');
  await expect(plot).toHaveAttribute('data-preset', 'flat');
  await press(fig, '温度', 'Home');
  await press(fig, '温度', 'ArrowRight', 9);
  await readouts(fig, { minp: '10 个', kept: '10' });
  await press(fig, 'min-p', 'Home');
  await press(fig, 'top-k', 'Home');
  await press(fig, 'top-k', 'ArrowRight', 4);
  await expect(slider(fig, 'top-k')).toHaveAttribute('aria-valuetext', '5');
  await readouts(fig, { topk: '5 个', minp: '不截', kept: '5', top: '0.24', h1: '1.60' });
  await expect(fig.locator('.smp__mark[data-hl="topk"]')).toHaveCount(7);
  expect(errors).toEqual([]);
});

test('pointing at a bar, a cut line, a mark or a readout lights the same thing and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  await point(fig.locator('.smp__temp rect').first(), mobile);
  await expect(fig.locator('.smp__row[data-hl-on] [data-v="h0"]')).toHaveText('0.74');
  await expect(lit).toContainText(LINES.temp);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(fig.locator('.smp__final rect').first(), mobile);
  await expect(fig.locator('.smp__row[data-hl-on] [data-v="kept"]')).toHaveText('2');
  await expect(lit).toContainText(LINES.renorm);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // top-p 的线、10 个标记、读数那一格和代码一行
  await pointAtHit(page, fig.locator('.smp__p .smp__hit'), mobile);
  await expect(lit).toContainText(LINES.topp);
  await expect(page.locator('[data-hl-on]')).toHaveCount(13);
  // 手机上再点一次同一个 key 会取消高亮，中间先点一下别的
  await point(fig.locator('.smp__temp rect').first(), mobile);
  await point(fig.locator('.smp__mark').first(), mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(13);
  await point(fig.locator('.smp__temp rect').first(), mobile);
  await point(fig.locator('.smp__cell[data-hl="topp"]'), mobile);
  await expect(fig.locator('.smp__p[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(13);
  // 温度 2、top-k 5、min-p 0.1：两条线各自联动
  await press(fig, '温度', 'ArrowRight', 10);
  await press(fig, 'top-p', 'End');
  await press(fig, 'min-p', 'ArrowRight', 2);
  await press(fig, 'top-k', 'Home');
  await press(fig, 'top-k', 'ArrowRight', 4);
  await readouts(fig, { topk: '5 个', minp: '3 个' });
  await pointAtHit(page, fig.locator('.smp__m .smp__hit'), mobile);
  await expect(lit).toContainText(LINES.minp);
  await expect(page.locator('[data-hl-on]')).toHaveCount(1 + 1 + 2 + 1);
  await pointAtHit(page, fig.locator('.smp__k .smp__hit'), mobile);
  await expect(lit).toContainText(LINES.topk);
  await expect(page.locator('[data-hl-on]')).toHaveCount(1 + 1 + 7 + 1);
  // 没开的一步那一格不链代码
  await point(fig.locator('.smp__cell').nth(1), mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(0);
});

test('each linked line of the code lights its part of the figure', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await hydrate(page, FIG);
  const code = page.locator(CODE);
  for (const [key, n] of [['temp', 3], ['topk', 1], ['topp', 13], ['minp', 1], ['renorm', 3]] as const) {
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
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/sampling_strategies.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def softmax(logits):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 softmax
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['Best-of-N、PRM 引导的 beam search 与 MCTS', 'Self-consistency 与投票聚合', 'Continuous batching：迭代级调度与 chunked prefill']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the final bars keep the accent colour and the min-p line the warning colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await press(fig, 'min-p', 'ArrowRight', 2);
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.smp__final rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.smp__m .smp__line').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('[data-v="kept"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
  expect(await fig.locator('.smp__tok--cut').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--text-2'));
});

test('the figure fits, the labels fit their slots, and the slider values stay on one line', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  await press(fig, '预设', 'End'); // 取值最长的：「平坦（今天心情很）」
  await press(fig, 'top-k', 'Home');
  await press(fig, 'min-p', 'ArrowRight', 2);
  await expectFiguresFit(page);
  // D43：字和标记居中在 22 宽的格子里，左右各留 1.5；纵轴的数右对齐在 x = 27，左边留 1.5
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room }));
    return [...all('.smp__tok', 22 - 3), ...all('.smp__mark', 22 - 3), ...all('.smp__tick', 27 - 1.5)];
  });
  expect(m.length).toBe(12 + 11 + 5);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
  const values = await fig.locator('.viz-slider__value').evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  expect(values).toHaveLength(5);
  for (const h of values) expect(h).toBeLessThan(2);
});

test('self-consistency, constrained-decoding and speculative-decoding point here and back', async ({ page }) => {
  await page.goto(URL);
  const others = ['reasoning/self-consistency', 'inference/constrained-decoding', 'inference/speculative-decoding'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/sampling-strategies/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
});

test('the inference module lists sampling-strategies eighth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['prefill-decode', 'flash-attention', 'paged-attention', 'continuous-batching', 'prefix-caching', 'kv-tiered-cache', 'pd-disaggregation', 'sampling-strategies']);
  await expect(page.locator('article[data-topic="sampling-strategies"]')).toContainText('5 道面试题 · 含手撕');
});
