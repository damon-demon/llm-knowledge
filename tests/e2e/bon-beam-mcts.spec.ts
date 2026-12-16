import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/bon-beam-mcts/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('one tree, three ways: Best-of-N picks among four leaves, beam keeps two per level, MCTS runs its sixth iteration', async ({ page }, info) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['Best-of-N', 'beam search', 'MCTS']);
  const bon = panel(page, 'Best-of-N');
  await expect(bon.locator('.bbm__mark--score')).toHaveText(['.3', '.2', '.7', '.1']);
  await expect(bon.locator('.bbm__node--on')).toHaveCount(1);
  const beam = panel(page, 'beam search');
  await expect(beam.locator('.bbm__node--on .viz-block__label')).toHaveText(['.9', '.7', '.8', '.7', '.7', '.5']);
  await expect(beam.locator('.bbm__node--pruned')).toHaveCount(4);
  await expect(beam.locator('.bbm__read p').last()).toHaveText('宽度 1（贪心）：.9 → .8 → .4，答错');
  const mcts = panel(page, 'MCTS');
  await expect(mcts.locator('.bbm__root .viz-block__label')).toHaveText('N=5');
  await expect(mcts.locator('.bbm__uct')).toHaveText(['1.47', '1.60', '1.53', '∞']);
  await expect(mcts.locator('.bbm__node--new .viz-block__label')).toHaveText('估 .3');
  await expect(mcts.locator('.bbm__row[data-hl="backup"]')).toHaveText('估值 .3 沿路回传：右边的 N 从 2 变成 3，Q 从 .7 变成 .57');
  const boxes = await Promise.all(['Best-of-N', 'beam search', 'MCTS'].map(async (n) => (await panel(page, n).locator('.cmp__panel').boundingBox())!));
  if (info.project.name === 'mobile') expect(boxes[2].y).toBeGreaterThan(boxes[1].y + boxes[1].height - 1);
  else expect(Math.abs(boxes[2].y - boxes[0].y)).toBeLessThan(1);
});

test('pointing at a Best-of-N score and at a kept beam node lights their table columns and code lines', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  const code = page.locator('figure.ac');
  await point(panel(page, 'Best-of-N').locator('.bbm__row[data-hl="score"]'), mobile);
  await expect(page.locator('.cmp__panels [data-hl="score"][data-hl-on]')).toHaveCount(5);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('打分对象');
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl-on]')).toContainText('return max(candidates');
  await point(panel(page, 'beam search').locator('.bbm__row[data-hl="keep"]'), mobile);
  await expect(page.locator('.cmp__panels [data-hl="keep"][data-hl-on]')).toHaveCount(7);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('剪枝时机');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['不剪，最后挑', '每一层', '按 UCT 少访问']);
  await expect(code.locator('.ac__ln[data-hl-on]')).toContainText('cands.sort(');
});

test('the UCT scores and the backup arrow link to their lines of code', async ({ page }, info) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  for (const [k, lines, text] of [['uct', 1, 'math.sqrt(math.log(parent_n) / n)'], ['backup', 2, 'n[v] = n.get(v, 0) + 1']] as const) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(lines);
    await expect(line.first(), k).toContainText(text);
    await line.first().scrollIntoViewIfNeeded();
    await point(line.first().locator('span').first(), info.project.name === 'mobile');
    await expect(panel(page, 'MCTS').locator(`.bbm__row[data-hl="${k}"][data-hl-on]`), k).toHaveCount(1);
    if (k === 'uct') await expect(panel(page, 'MCTS').locator('.bbm__uct[data-hl-on]'), k).toHaveCount(4);
  }
  await expect(panel(page, 'MCTS').locator('svg [data-hl="backup"][data-hl-on]')).toHaveCount(1);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/bon_beam_mcts.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def best_of_n(candidates, scores):');
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the PRM page points here, and this page points to reward hacking and the PRM page', async ({ page }) => {
  await page.goto(URL);
  for (const t of ['「PRM vs ORM」那一页', '「Reward hacking 与 RM 过优化」那一页', '「Self-consistency 与投票聚合」那一页'])
    await expect(page.locator('.article')).toContainText(t);
  await page.goto('alignment-rl/prm-orm/');
  await expect(page.locator('.article')).toContainText('「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页');
  await expect(page.locator('.article')).not.toContainText('这部分不在本页展开');
});

test('the chosen path keeps the accent colour in dark mode, and the figures fit', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const beam = panel(page, 'beam search');
  expect(await beam.locator('.bbm__edge--on').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await beam.locator('.bbm__node--on .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, 'MCTS').locator('.bbm__uct').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, 'Best-of-N').locator('.bbm__mark--ok').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  await expectFiguresFit(page);
});
