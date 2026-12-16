import { expect, test } from '@playwright/test';
import { topic } from './content';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/overthinking/';
const CODE = 'figure.ac';
const TITLE = '「过度思考、提前退出与长度压缩」那一页';

test('the length-reward explorer: Kimi, L1 and DAPO at the initial setting, a group of equal lengths, a steeper L1 and a shorter DAPO ramp', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  await expect(fig.locator('.lrx__kimi .lrx__curve')).toHaveCount(2);
  await expect(fig.locator('.lrx__l1 .lrx__curve')).toHaveCount(2);
  await expect(fig.locator('.lrx__dapo .lrx__curve')).toHaveCount(1);
  await expect(fig.locator('.lrx__hit')).toHaveCount(5);
  await expect(v('lo')).toHaveText('4096');
  await expect(v('hi')).toHaveText('16384');
  await expect(v('mid')).toHaveText('10240');
  await expect(v('per1k')).toHaveText('0.30');
  await expect(v('zero')).toHaveText('3333');
  await expect(v('start')).toHaveText('16384');
  await expect(v('end')).toHaveText('20480');

  const slider = (name: string) => fig.getByRole('slider', { name, exact: true });
  await slider('组内最短').focus();
  await slider('组内最短').press('End');
  await slider('组内最长').focus();
  await slider('组内最长').press('Home');
  await expect(slider('组内最短')).toHaveAttribute('aria-valuetext', '12288');
  await expect(fig.locator('.lrx__kimi .lrx__curve')).toHaveCount(0);
  await expect(fig.locator('.lrx__dot')).toHaveCount(1);
  await expect(fig.locator('.lrx__row[data-hl="kimi"]')).toHaveText('Kimi：组内长度都是 12288，长度奖励全为 0');

  await slider('α').focus();
  await slider('α').press('End');
  await expect(slider('α')).toHaveAttribute('aria-valuetext', '0.0010');
  await expect(v('per1k')).toHaveText('1.00');
  await expect(v('zero')).toHaveText('1000');

  await slider('缓冲区').focus();
  await slider('缓冲区').press('Home');
  await expect(v('start')).toHaveText('19968');
  await expect(v('end')).toHaveText('20480');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights up its reward and its readout', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const [key, text] of [
    ['kimi', 'return torch.where(correct, lam, lam.clamp(max=0))'],
    ['l1', 'return correct.float() - alpha * (target - lengths).abs()'],
    ['dapo', 'return overlong_penalty(lengths, max_len, cache)'],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`svg [data-hl="${key}"][data-hl-on]`), key).toHaveCount(1);
    await expect(fig.locator(`.lrx__row[data-hl="${key}"][data-hl-on]`), key).toHaveCount(1);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
  }
});

test('pointing at the Kimi curve lights the curve, its readout and the line that picks λ by correctness', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  // 对准答对那条线的透明命中路径：沿线 20% 处往上 3px，在细线外面，也离答错那条线（左半段是 0 那条横线）的命中路径够远
  const hit = fig.locator('.lrx__kimi .lrx__hit').first();
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const path = el as SVGPathElement;
    const p = path.getPointAtLength(path.getTotalLength() * 0.2);
    const m = path.getScreenCTM()!;
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f - 3 };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('lrx__hit');
  if (info.project.name === 'mobile') await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
  await expect(fig.locator('.lrx__kimi[data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('torch.where(correct, lam, lam.clamp(max=0))');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/overthinking.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def kimi_length_reward(lengths, correct):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「token 级与序列级 loss 聚合」那一页');
});

test('the correct-answer curves keep the accent colour in dark mode and the wrong-answer ones are dashed', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.lrx__kimi .lrx__curve--ok').evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await fig.locator('.lrx__dapo .lrx__curve--ok').evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await fig.locator('.lrx__l1 .lrx__curve--bad').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--text-2'));
  expect(await fig.locator('.lrx__l1 .lrx__curve--bad').evaluate((el) => getComputedStyle(el).strokeDasharray)).not.toBe('none');
  expect(await fig.locator('[data-v="mid"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figures fit; the R1, faithfulness, budget, hybrid and loss-aggregation pages point here; the module page lists it with code', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
  for (const id of ['reasoning/r1-style-rl/', 'reasoning/thinking-budget/', 'reasoning/hybrid-thinking/', 'alignment-rl/loss-aggregation/']) {
    await page.goto(id);
    await expect(page.locator('#related a[href$="reasoning/overthinking/"]'), id).toHaveCount(1);
  }
  await page.goto('reasoning/r1-style-rl/');
  await expect(page.locator('#interview .qi[data-qid="r1-aha"]')).toContainText(TITLE);
  await page.goto('reasoning/cot-faithfulness/');
  await expect(page.locator('#interview .qi[data-qid="faith-monitor"]')).toContainText(TITLE);
  await page.goto('reasoning/');
  const card = page.locator('article[data-topic="overthinking"]');
  await expect(card).toContainText(`${topic('overthinking').questions.length} 道面试题`);
  await expect(card).toContainText('含手撕');
});
