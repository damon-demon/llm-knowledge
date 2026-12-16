import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/test-time-scaling/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('the same 12 steps: one long column, three short chains, or a pruned 4-level search', async ({ page }, info) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['顺序', '并行', '搜索']);
  for (const name of ['顺序', '并行', '搜索']) await expect(panel(page, name).locator('.tts__step')).toHaveCount(12);
  await expect(panel(page, '顺序').locator('.tts__finishlabel')).toHaveText('第 12 步出答案');
  await expect(panel(page, '并行').locator('.tts__finishlabel')).toHaveText('第 4 步出答案');
  await expect(panel(page, '并行').locator('.tts__agg .viz-block__label')).toHaveText('投票或挑一条');
  const search = panel(page, '搜索');
  await expect(search.locator('.tts__step--kept')).toHaveCount(4);
  await expect(search.locator('.tts__step--pruned')).toHaveCount(8);
  await expect(search.locator('.tts__node--kept .tts__score')).toHaveText(['.8', '.9', '.85', '.9']);
  await expect(page.locator('.cmp__panels [data-v="path"]')).toHaveText(['12', '4', '4']);
  await expect(page.locator('.cmp__panels [data-v="verify"]')).toHaveText(['0', '3', '12']);
  // 电脑上三个面板并排，手机上上下堆叠
  const boxes = await Promise.all(['顺序', '并行', '搜索'].map(async (n) => (await panel(page, n).locator('.cmp__panel').boundingBox())!));
  if (info.project.name === 'mobile') {
    expect(boxes[1].y).toBeGreaterThan(boxes[0].y + boxes[0].height - 1);
    expect(boxes[2].y).toBeGreaterThan(boxes[1].y + boxes[1].height - 1);
  } else {
    expect(Math.abs(boxes[1].y - boxes[0].y)).toBeLessThan(1);
    expect(Math.abs(boxes[2].y - boxes[0].y)).toBeLessThan(1);
  }
});

test('pointing at the critical-path readout lights the three finish lines and the critical-path column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, '顺序').locator('.tts__row[data-hl="path"]'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="path"][data-hl-on]')).toHaveCount(6);
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(6);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('关键路径');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(3);
});

test('pointing at the aggregation box lights every place a verifier is used', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, '并行').locator('.tts__agg'), info.project.name === 'mobile');
  // 搜索的 12 个分 + 并行的聚合框 + 三个面板的第二行读数
  await expect(page.locator('.cmp__panels [data-hl="verify"][data-hl-on]')).toHaveCount(16);
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(16);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('要不要验证器');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['不要', '看怎么聚合', '每一层都要']);
});

test('the code is the hand-written allocation solution, and the page points to its neighbours', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/test_time_scaling.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def coverage(ps, ns):');
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const t of ['「Self-consistency 与投票聚合」那一页', '「Chain-of-Thought：为什么一步一步想有用」那一页', '「PRM vs ORM」那一页', '「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页'])
    await expect(page.locator('.article')).toContainText(t);
});

test('kept candidates and the finish lines keep the accent colour in dark mode, and the figures fit', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const search = panel(page, '搜索');
  expect(await search.locator('.tts__step--kept .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await search.locator('.tts__node--kept .tts__score').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
  expect(await search.locator('.tts__finishline').evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  await expectFiguresFit(page);
});
