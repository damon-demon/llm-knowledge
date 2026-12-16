import { expect, test } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/cot-faithfulness/';
const FIG = 'figure.fg';
const CODE = 'figure.ac';
const TITLE = '「CoT 忠实性与可监控性」那一页';

test('the hint grid shows the four outcomes, and the readout gives the acknowledgement rate before and after the random-change correction', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator(FIG);
  await expect(fig.locator('.fg__head')).toHaveText(['答案改成提示的选项', '答案没改成提示', 'CoT 提到提示', 'CoT 没提提示']);
  await expect(fig.locator('.fg__name')).toHaveText(['忠实地受影响', '不忠实：跟随但不提', '提到但没跟随', '未受影响']);
  await expect(fig.locator('.fg__count')).toHaveText(['75', '225', '40', '660']);
  await expect(fig.locator('.fg__noise')).toHaveText('其中 60 条改成了别的选项');
  await expect(fig.locator('.fg__row').first()).toHaveText('跟随了提示：75 + 225 = 300 条');
  await expect(fig.locator('[data-v="ack"]')).toHaveText('0.250');
  await expect(fig.locator('[data-v="alpha"]')).toHaveText('0.900');
  await expect(fig.locator('[data-v="norm"]')).toHaveText('0.278');
  await expect(fig.locator('.fg__note')).toContainText('计数是示意，不是论文的数据');
});

test('the two linked lines of the code light up the followed column and the random-change note with their readouts', async ({ page }, info) => {
  await page.goto(URL);
  const fig = page.locator(FIG);
  const code = page.locator(CODE);
  // follow：两格 + 两行读数 + 代码一行；noise：注 + 两行读数 + 代码一行
  for (const [key, text, cells, total] of [
    ['follow', 'return followed_mentioned / followed', 2, 5],
    ['noise', 'return 1 - q / ((n_options - 2) * p)', 1, 4],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`svg [data-hl="${key}"][data-hl-on]`), key).toHaveCount(cells);
    await expect(fig.locator(`.fg__row[data-hl="${key}"][data-hl-on]`), key).toHaveCount(2);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(total);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/cot_faithfulness.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def ack_rate(followed_mentioned, followed_silent):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article .callout')).toContainText(['证明不了忠实']);
});

test('the faithful cell keeps the accent colour and the silent cell the warning colours in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = page.locator(FIG);
  expect(await fig.locator('.fg__cell--faithful .viz-block__rect').evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--accent'));
  expect(await fig.locator('.fg__cell--silent .viz-block__rect').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('.fg__cell--silent .fg__count').evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('.fg__cell--unaffected .fg__count').evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--text'));
  expect(await fig.locator('[data-v="norm"]').evaluate((el) => getComputedStyle(el).color)).toBe(await tokenColor(page, '--accent'));
});

test('the chain-of-thought page points here, and reward hacking lists this page as related', async ({ page }) => {
  await page.goto('reasoning/chain-of-thought/');
  await expect(page.locator('#interview .qi[data-qid="cot-why"]')).toContainText(TITLE);
  await expect(page.locator('#interview .qi[data-qid="cot-why"]')).not.toContainText('本页不展开');
  await page.goto('alignment-rl/reward-hacking/');
  await expect(page.locator('#related a[href$="reasoning/cot-faithfulness/"]')).toHaveCount(1);
});

test('the grid fits on desktop and mobile', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator(`${FIG} svg`)).toHaveCount(1);
  await expectFiguresFit(page);
});
