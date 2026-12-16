import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/rl-reasoning-boundary/';
const CODE = 'figure.ac';
const TITLE = '「RL 能否扩展推理能力：pass@k 之争」那一页';

test('the pass@k explorer: RL wins at k = 1, loses at large k, and the crossing goes away when zero-success problems are lifted', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：λ = 1.5、k = 64、只锐化已解的题
  await expect(fig.locator('.pkx')).toHaveAttribute('data-mode', 'sharpen');
  await expect(v('base1')).toHaveText('0.275');
  await expect(v('rl1')).toHaveText('0.370');
  await expect(v('basek')).toHaveText('0.760');
  await expect(v('rlk')).toHaveText('0.689');
  await expect(v('cross')).toHaveText('8.1');
  await expect(v('limit')).toHaveText('0.833');

  const mode = fig.getByRole('slider', { name: '玩具 RL', exact: true });
  await mode.focus();
  await mode.press('End');
  await expect(mode).toHaveAttribute('aria-valuetext', '也提升零成功的题');
  await expect(fig.locator('.pkx')).toHaveAttribute('data-mode', 'rescue');
  await expect(v('cross')).toHaveText('没有');
  await expect(fig.locator('[data-pkx="cross"]')).toContainText('RL 处处不低于底座');
  await expect(v('rlk')).toHaveText('0.828');
  await expect(fig.locator('.pkx__crossdot')).toHaveCount(1); // 只剩图例里的那个

  const k = fig.getByRole('slider', { name: 'k', exact: true });
  await k.focus();
  await k.press('End'); // k = 1024
  await expect(fig.locator('[data-pkx="k"]')).toContainText('pass@1024');
  await expect(v('basek')).toHaveText('0.833');

  const lam = fig.getByRole('slider', { name: '锐化强度 λ', exact: true });
  await lam.focus();
  await lam.press('Home'); // λ = 0：两条曲线重合
  await expect(lam).toHaveAttribute('aria-valuetext', '0.0');
  await expect(v('rl1')).toHaveText('0.275');
  await expect(fig.locator('[data-pkx="cross"]')).toContainText('两条曲线重合');
  expect(errors).toEqual([]);
});

test('the two linked lines of the code light up the RL curve and the crossing with their readouts', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const [key, text] of [['rl', 'z = log(p / (1.0 - p))'], ['cross', 'lo, hi = (mid, hi) if gap(mid) > 0']] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`svg [data-hl="${key}"][data-hl-on]`), key).toHaveCount(1);
    await expect(fig.locator(`.pkx__row[data-hl="${key}"][data-hl-on]`), key).toHaveCount(1);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/rl_reasoning_boundary.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def pass_at_k(n, c, k):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「RLVR：可验证奖励的 RL」那一页');
});

test('the RL curve keeps the accent colour, the base curve stays secondary and the crossing uses the warning text colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  expect(await fig.locator('.pkx__rl .pkx__curve').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--accent'));
  expect(await fig.locator('.pkx__base .pkx__curve').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--text-2'));
  expect(await fig.locator('.pkx__cross .pkx__crossdot').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('[data-v="rlk"]').evaluate((el) => getComputedStyle(el).color)).toBe(await tokenColor(page, '--accent'));
});

test('the RLVR, entropy-collapse, RL scaling and R1 pages point here', async ({ page }) => {
  await page.goto('alignment-rl/rlvr/');
  await expect(page.locator('.article .callout')).toContainText([TITLE]);
  await page.goto('alignment-rl/entropy-collapse/');
  await expect(page.locator('#interview .qi[data-qid="entropy-mechanism"]')).toContainText(TITLE);
  await expect(page.locator('#interview .qi[data-qid="entropy-mitigation"]')).toContainText(TITLE);
  await page.goto('alignment-rl/rl-scaling/');
  await expect(page.locator('#interview .qi[data-qid="scaling-prorl"]')).toContainText(TITLE);
  await page.goto('reasoning/r1-style-rl/');
  await expect(page.locator('#interview .qi[data-qid="r1-distill"]')).toContainText(TITLE);
});

test('the explorer and its legend fit on desktop and mobile', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  await expect(fig.locator('.pkx__legend text')).toHaveText(['RL 之后', '底座', '交叉点']);
  await expect(fig.getByRole('slider')).toHaveCount(3);
  await expectFiguresFit(page);
});
