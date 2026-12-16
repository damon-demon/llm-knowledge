import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'alignment-rl/grpo-variants/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('four panels without arrows, each with the two terms it changes marked', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['Dr. GRPO', 'DAPO', 'GSPO', 'CISPO']);
  // 四个变体都直接从 GRPO 改出来，面板之间不画箭头
  for (const a of await page.locator('figure.cmp .cmp__arrow').all()) await expect(a).toBeHidden();
  await expect(page.locator('.cmp__panels .grv__row')).toHaveCount(20);
  await expect(page.locator('.cmp__panels [data-v="n"]')).toHaveText(['2', '2', '2', '2']);
  await expect(panel(page, 'Dr. GRPO').locator('.grv__row--diff .grv__v')).toHaveText(['不除', '1/(G·L_max)']);
  await expect(panel(page, 'DAPO').locator('.grv__row--diff .grv__v')).toHaveText(['1/Σ_j |o_j|', '[0.8, 1.28]']);
  await expect(panel(page, 'GSPO').locator('.grv__row--diff .grv__v')).toHaveText(['s_i 序列级', 'clip(s_i)']);
  await expect(panel(page, 'CISPO').locator('.grv__row--diff .grv__v')).toHaveText(['1/Σ_j |o_j|', 'sg(clip ρ)']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(['GRPO', 'RLOO', 'Dr. GRPO', 'DAPO', 'GSPO', 'CISPO']);
});

test('pointing at the aggregation row links the four panels, the table column and the two token-level returns', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'DAPO').locator('.grv__row[data-hl="agg"]'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels .grv__row[data-hl-on] .grv__v')).toHaveText(['1/(G·L_max)', '1/Σ_j |o_j|', '1/(G·|o_i|)', '1/Σ_j |o_j|']);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('长度聚合');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['回答内平均', '整条一个动作', '除以常数', '所有 token 一起平均', '回答内平均', '所有 token 一起平均']);
  const lines = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(lines).toHaveCount(2);
  await expect(lines.nth(0)).toContainText('return -(obj * mask).sum() / mask.sum()');
  await expect(lines.nth(1)).toContainText('return -(w * adv.unsqueeze(-1) * logp * mask).sum() / mask.sum()');
});

test('the clip row links the three clip lines, and the baseline row links the leave-one-out baseline', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  await point(panel(page, 'CISPO').locator('.grv__row[data-hl="clip"]'), mobile);
  await expect(page.locator('.cmp__panels .grv__row--diff[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(6);
  const clip = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(clip).toHaveCount(3);
  await expect(clip.nth(0)).toContainText('ratio.clamp(1 - eps_low, 1 + eps_high)');
  await expect(clip.nth(1)).toContainText('s.clamp(1 - eps_low, 1 + eps_high)');
  await expect(clip.nth(2)).toContainText('.clamp(max=1 + eps_high).detach()');
  await point(panel(page, 'GSPO').locator('.grv__row[data-hl="base"]'), mobile);
  await expect(page.locator('.cmp__panels .grv__row[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('.cmp__panels .grv__row--diff[data-hl-on]')).toHaveCount(0);
  await expect(page.locator('figure.cmp td[data-hl-on]').nth(1)).toHaveText('其余 G − 1 个的平均');
  const base = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(base).toHaveCount(1);
  await expect(base).toContainText('baseline = (rewards.sum(dim=1, keepdim=True) - rewards) / (G - 1)');
});

test('the changed terms stay readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const v = panel(page, 'DAPO').locator('.grv__row--diff .grv__v').first();
  expect(await v.evaluate((el) => getComputedStyle(el).color)).toBe(await tokenColor(page, '--warn-text'));
});

test('the code is the hand-written solution of the page', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code).toHaveCount(1);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/grpo_variants.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def rloo_advantages(rewards):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(8);
});

test('the glossary sends RLOO, DAPO, GSPO and CISPO here, and the PPO, DPO and GRPO page points to this one', async ({ page }) => {
  await page.goto('alignment-rl/ppo-dpo-grpo/');
  for (const id of ['rloo', 'dapo', 'gspo', 'cispo']) await expect(page.locator(`#gl-${id} .gl-pop__link`), id).toHaveAttribute('href', /\/alignment-rl\/grpo-variants\/$/);
  const q = page.locator('#interview .qi[data-qid="align-grpo-variants"]');
  await expect(q).toContainText('「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页');
  await expect(q.locator('.qi__fig')).toHaveCount(0);
  await page.goto(URL);
  for (const id of ['rloo', 'dapo', 'gspo', 'cispo']) await expect(page.locator(`#gl-${id} .gl-pop__link`), id).toHaveCount(0);
});

test('the panels sit in a row on desktop and in a 2 × 2 grid on mobile, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [dr, dapo, gspo, cispo] = [await box('Dr. GRPO'), await box('DAPO'), await box('GSPO'), await box('CISPO')];
  if (info.project.name === 'mobile') {
    expect(Math.abs(dapo.y - dr.y)).toBeLessThan(1);
    expect(gspo.y).toBeGreaterThan(dr.y + dr.height - 1);
    expect(Math.abs(cispo.y - gspo.y)).toBeLessThan(1);
  } else {
    for (const b of [dapo, gspo, cispo]) expect(Math.abs(b.y - dr.y)).toBeLessThan(1);
    // 没有箭头：相邻两个面板之间只隔 8px 的 gap
    expect(dapo.x - (dr.x + dr.width)).toBeCloseTo(8, 0);
  }
  await expectFiguresFit(page);
});
