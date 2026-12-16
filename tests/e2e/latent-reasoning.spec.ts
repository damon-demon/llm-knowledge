import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/latent-reasoning/';
const CODE = 'figure.ac';
const TITLE = '「Latent reasoning：连续思维与循环深度」那一页';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('CoT writes sampled tokens back, the continuous panel writes hidden states back, and the loop repeats one block without growing the sequence', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['CoT', '连续思维', '循环深度']);
  const cot = panel(page, 'CoT');
  await expect(cot.locator('.lat__layers')).toHaveCount(3);
  await expect(cot.locator('.lat__feed')).toHaveCount(2);
  await expect(cot.locator('.lat__out')).toHaveText(['t₁', 't₂', '答']);
  await expect(cot.locator('.lat__in')).toHaveText(['题', 't₁', 't₂']);
  await expect(cot.locator('[data-v="feed"]')).toHaveText('采样出的 token');
  await expect(cot.locator('[data-v="len"]')).toHaveText('2');
  const cont = panel(page, '连续思维');
  await expect(cont.locator('.lat__feed')).toHaveCount(2);
  await expect(cont.locator('.lat__vec')).toHaveCount(4);
  await expect(cont.locator('.lat__tok--mid')).toHaveCount(0);
  await expect(cont.locator('[data-v="feed"]')).toHaveText('最后一层的隐状态');
  await expect(cont.locator('[data-v="len"]')).toHaveText('2');
  const loop = panel(page, '循环深度');
  await expect(loop.locator('.lat__blk .viz-block__label')).toHaveText(['前段', '循环块', '循环块', '循环块', '后段']);
  await expect(loop.locator('.lat__times')).toHaveText('× 3');
  await expect(loop.locator('.lat__feed')).toHaveCount(0);
  await expect(loop.locator('.lat__row').first()).toHaveText('同一个循环块走 3 遍');
  await expect(loop.locator('[data-v="len"]')).toHaveText('0');
});

test('pointing at a write-back arrow lights both write-back paths, their readouts and the intermediate-result column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, '连续思维').locator('.lat__feed .lat__head').first(), info.project.name === 'mobile');
  // 两个面板各 2 个写回箭头 + 1 行读数
  await expect(page.locator('.cmp__panels [data-hl="feed"][data-hl-on]')).toHaveCount(6);
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(6);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('中间结果');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(3);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('x = torch.cat([x, h], dim=1)');
});

test('the linked code lines light the write-back arrows and the loop block; the length readout lights its column', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  const loopLine = code.locator('.ac__ln[data-hl="loop"]');
  await expect(loopLine).toHaveCount(1);
  await expect(loopLine).toContainText('s = block(torch.cat([e, s], dim=-1))');
  await loopLine.scrollIntoViewIfNeeded();
  await point(loopLine.locator('span').first(), mobile);
  // 3 遍循环块 + 括号 + 1 行读数 + 代码一行
  await expect(panel(page, '循环深度').locator('[data-hl="loop"][data-hl-on]')).toHaveCount(5);
  await expect(page.locator('[data-hl-on]')).toHaveCount(6);
  const feedLine = code.locator('.ac__ln[data-hl="feed"]');
  await expect(feedLine).toHaveCount(1);
  await point(feedLine.locator('span').first(), mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(11);
  const len = panel(page, 'CoT').locator('.lat__row[data-hl="len"]');
  await len.scrollIntoViewIfNeeded();
  await point(len, mobile);
  // 三个面板的第二行读数 + 表头 + 三行
  await expect(page.locator('[data-hl-on]')).toHaveCount(7);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('序列变长吗');
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/latent_reasoning.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def soft_token(probs, emb, top_n=None):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「Chain-of-Thought：为什么一步一步想有用」那一页');
});

test('the write-back paths, the hidden-state vectors and the loop block keep the accent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  expect(await panel(page, 'CoT').locator('.lat__line').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await panel(page, 'CoT').locator('.lat__out.lat__tok--mid').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, '连续思维').locator('.lat__vec .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, '循环深度').locator('.lat__blk--recur .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, '循环深度').locator('.lat__in').evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--text-2'));
  expect(await panel(page, '循环深度').locator('[data-v="loop"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the panels sit side by side on desktop and stack on mobile, the figures fit, and the CoT pages point here', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, 'CoT').locator('.cmp__panel').boundingBox())!;
  const c = (await panel(page, '循环深度').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') expect(c.y).toBeGreaterThan(a.y + a.height - 1);
  else expect(Math.abs(c.y - a.y)).toBeLessThan(1);
  await expectFiguresFit(page);
  await page.goto('reasoning/cot-faithfulness/');
  await expect(page.locator('#interview .qi[data-qid="faith-monitor"]')).toContainText(TITLE);
  await page.goto('reasoning/chain-of-thought/');
  await expect(page.locator('#related a[href$="reasoning/latent-reasoning/"]')).toHaveCount(1);
});
