import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/parallel-thinking/';
const CODE = 'figure.ac';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('independent chains vote, the fork–join mask hides the branches from each other, and the rounds synthesise twice', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['独立采样', '原生 fork–join', '多轮汇总']);
  const vote = panel(page, '独立采样');
  await expect(vote.locator('.par__step')).toHaveCount(15);
  await expect(vote.locator('.par__ans')).toHaveText(['A', 'B', 'A']);
  await expect(vote.locator('.par__agg')).toHaveText('投票 → A');
  await expect(vote.locator('[data-v="path"]')).toHaveText('6');
  await expect(vote.locator('[data-v="total"]')).toHaveText('15');
  await expect(vote.locator('[data-v="join"]')).toHaveText('投票，A 得 2 票');
  const fj = panel(page, '原生 fork–join');
  await expect(fj.locator('rect.viz-heat__cell')).toHaveCount(81);
  await expect(fj.locator('rect.viz-heat__cell--masked')).toHaveCount(42);
  await expect(fj.locator('rect.viz-heat__cell[data-hl="join"]')).toHaveCount(17);
  await expect(fj.locator('.par__cut')).toHaveCount(1);
  await expect(fj.locator('.par__posnum')).toHaveText(['0', '1', '2', '3', '4', '2', '3', '5', '6']);
  await expect(fj.locator('[data-v="path"]')).toHaveText('7');
  await expect(fj.locator('[data-v="total"]')).toHaveText('9');
  const rounds = panel(page, '多轮汇总');
  await expect(rounds.locator('.par__step')).toHaveCount(18);
  await expect(rounds.locator('.par__agg')).toHaveText(['汇总', '汇总 → 答案']);
  await expect(rounds.locator('[data-v="path"]')).toHaveText('8');
  await expect(rounds.locator('[data-v="total"]')).toHaveText('20');
});

test('pointing at the cut outline lights the line that keeps branches apart; pointing at a vote box lights every aggregation and its column', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  await point(panel(page, '原生 fork–join').locator('.par__cut'), mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('same_or_prefix = (k == -1) | (q == k)');
  await point(panel(page, '独立采样').locator('.par__agg'), mobile);
  // 投票框 + 读数；汇总的 17 格 + 读数；两个汇总框 + 读数
  await expect(page.locator('.cmp__panels [data-hl="join"][data-hl-on]')).toHaveCount(23);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('聚合方式');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(3);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('join = q == len(branch_lens)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(28);
});

test('the critical-path readout lights the critical steps, the position row and its column', async ({ page }, info) => {
  await page.goto(URL);
  const row = panel(page, '独立采样').locator('.par__row[data-hl="path"]');
  await row.scrollIntoViewIfNeeded();
  await point(row, info.project.name === 'mobile');
  // 最长一条的 6 步 + 读数；位置编号 + 读数；关键路径上的 6 步 + 读数
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(16);
  await expect(panel(page, '原生 fork–join').locator('.par__pos[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('关键路径');
  await expect(page.locator('[data-hl-on]')).toHaveCount(20);
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/parallel_thinking.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def segments(n_prefix, branch_lens, n_join):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「Test-time compute scaling：顺序、并行与搜索」那一页');
});

test('the vote and synthesis boxes, the join rows and the cut outline keep their colours in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  expect(await panel(page, '独立采样').locator('.par__agg .viz-block__rect').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, '多轮汇总').locator('.par__agg .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, '原生 fork–join').locator('rect.viz-heat__cell[data-hl="join"]').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, '原生 fork–join').locator('.par__cut').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await panel(page, '独立采样').locator('.par__ans--win').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, '独立采样').locator('[data-v="path"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the panels sit side by side on desktop and stack on mobile, the figures fit, and the sampling pages point here', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, '独立采样').locator('.cmp__panel').boundingBox())!;
  const c = (await panel(page, '多轮汇总').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') expect(c.y).toBeGreaterThan(a.y + a.height - 1);
  else expect(Math.abs(c.y - a.y)).toBeLessThan(1);
  await expectFiguresFit(page);
  await page.goto('reasoning/self-consistency/');
  await expect(page.locator('#related a[href$="reasoning/parallel-thinking/"]')).toHaveCount(1);
  await page.goto('reasoning/test-time-scaling/');
  await expect(page.locator('#related a[href$="reasoning/parallel-thinking/"]')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「并行思考：从独立采样到原生并行推理」那一页');
});
