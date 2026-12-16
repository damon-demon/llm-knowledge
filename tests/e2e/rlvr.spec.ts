import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'alignment-rl/rlvr/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('RLHF, RLVR with PPO and RLVR with GRPO need 4, 3 and 2 models', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['RLHF', 'RLVR（PPO）', 'RLVR（GRPO）']);
  await expect(page.locator('.cmp__panels .tl__count')).toHaveText(['4 个模型 · 2 个训练', '3 个模型 · 2 个训练', '2 个模型 · 1 个训练']);
  await expect(panel(page, 'RLHF').locator('.tl__box--rule')).toHaveCount(0);
  await expect(page.locator('.cmp__panels .tl__box--rule .viz-block__label')).toHaveText(['验证器', '验证器']);
  await expect(panel(page, 'RLVR（GRPO）').locator('.tl__box--none')).toHaveCount(1);
  await expect(panel(page, 'RLVR（PPO）').locator('.cmp__from')).toHaveText('RM 换成验证器');
  await expect(panel(page, 'RLVR（GRPO）').locator('.cmp__from')).toHaveText('去掉 value model');
});

test('pointing at the verifier links the reward row, the reward-source column and the scoring line', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'RLVR（PPO）').locator('.tl__box--rule'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="reward"][data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('奖励来源');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['reward model', '验证器', '验证器']);
  const line = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(line).toHaveCount(1);
  await expect(line).toContainText('return 1.0 if is_equiv(pred, gold) else 0.0');
});

test('the verifier stays readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const label = panel(page, 'RLVR（GRPO）').locator('.tl__box--rule .viz-block__label');
  await expect(label).toHaveText('验证器');
  expect(await label.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--warn-text'));
});

test('the verifier code is the hand-written solution of the page', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code).toHaveCount(1);
  await expect(code).toContainText('def last_boxed(text):');
  await expect(code).toContainText('def verify(response, gold, one_answer=True):');
  await expect(code.locator('.ac__ln[data-hl="reward"]')).toHaveCount(1);
});

test('the panels sit side by side on desktop and stack on mobile, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [rlhf, ppo, grpo] = [await box('RLHF'), await box('RLVR（PPO）'), await box('RLVR（GRPO）')];
  if (info.project.name === 'mobile') {
    expect(ppo.y).toBeGreaterThan(rlhf.y + rlhf.height - 1);
    expect(grpo.y).toBeGreaterThan(ppo.y + ppo.height - 1);
  } else {
    expect(Math.abs(ppo.y - rlhf.y)).toBeLessThan(1);
    expect(Math.abs(grpo.y - rlhf.y)).toBeLessThan(1);
  }
  await expectFiguresFit(page);
});
