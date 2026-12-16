import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'alignment-rl/reward-hacking/';
const CODE = 'figure.ac';
const POINTER = '「Reward hacking 与 RM 过优化」那一页';

test('the hacking explorer: gold peaks and falls, RL peaks higher, a larger RM peaks later', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：BoN、中等的 proxy RM（β = 0.30）
  await expect(fig.locator('.rhk')).toHaveAttribute('data-method', 'bon');
  await expect(v('form')).toHaveText('d(1 − 0.30·d)');
  await expect(v('peak-d')).toHaveText('1.67');
  await expect(v('peak-kl')).toHaveText('2.78');
  await expect(v('peak-gold')).toHaveText('0.83');
  await expect(v('gap')).toHaveText('1.17');
  await expect(v('zero')).toHaveText('3.33');
  await expect(v('n')).toHaveText('43');

  const m = fig.getByRole('slider', { name: '优化方法', exact: true });
  await m.focus();
  await m.press('End'); // RL：β = 0.60
  await expect(m).toHaveAttribute('aria-valuetext', 'RL');
  await expect(v('form')).toHaveText('d(1 − 0.60·log d)');
  await expect(v('peak-d')).toHaveText('1.95');
  await expect(v('peak-gold')).toHaveText('1.17');
  await expect(v('n')).toHaveCount(0);
  await expect(fig.locator('[data-rhk="zero"]')).toContainText('在横轴之外');

  const s = fig.getByRole('slider', { name: 'proxy RM 大小', exact: true });
  await s.focus();
  await s.press('End'); // 最大的 RM：RL 的 β = 0.50
  await expect(s).toHaveAttribute('aria-valuetext', '最大');
  await expect(v('peak-d')).toHaveText('2.72');
  await expect(v('peak-gold')).toHaveText('1.36');
  await m.focus();
  await m.press('Home'); // 回到 BoN：β = 0.20
  await expect(v('peak-d')).toHaveText('2.50');
  await expect(v('peak-gold')).toHaveText('1.25');
  await expect(v('n')).toHaveText('1408');
  expect(errors).toEqual([]);
});

test('the linked keys light up the curve, the peak and the n readout with their lines of code', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  // gold：两行代码 + 曲线 + 读数；peak：两行代码 + 标记 + 读数；kl：一行代码 + 读数；proxy 没有代码行
  for (const [k, lines, svg, all] of [['gold', 2, 1, 4], ['peak', 2, 1, 4], ['kl', 1, 0, 2]] as const) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(lines);
    await line.first().scrollIntoViewIfNeeded();
    await point(line.first().locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`svg [data-hl="${k}"][data-hl-on]`), k).toHaveCount(svg);
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(all);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/reward_hacking.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def bon_kl(n):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the RLHF, reward model, RLVR and DPO variant pages point here', async ({ page }) => {
  for (const id of ['rlhf-rlaif', 'reward-models', 'rlvr', 'dpo-variants']) {
    await page.goto(`alignment-rl/${id}/`);
    await expect(page.locator('.article'), id).toContainText(POINTER);
  }
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
