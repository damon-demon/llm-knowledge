import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'alignment-rl/ppo-dpo-grpo/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('the panels need 4, 3 and 2 models', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['PPO', 'GRPO', 'DPO']);
  await expect(panel(page, 'PPO').locator('.tl__count')).toHaveText('4 个模型 · 2 个训练');
  await expect(panel(page, 'GRPO').locator('.tl__count')).toHaveText('3 个模型 · 1 个训练');
  await expect(panel(page, 'DPO').locator('.tl__count')).toHaveText('2 个模型 · 1 个训练');
  await expect(panel(page, 'PPO').locator('.tl__box--train')).toHaveCount(2);
  await expect(panel(page, 'GRPO').locator('.tl__box--none')).toHaveCount(1);
  await expect(panel(page, 'DPO').locator('.tl__box--none')).toHaveCount(2);
  await expect(panel(page, 'DPO').locator('.tl__loop li')).toHaveText(['离线偏好对', '算 4 个序列 log-prob', 'logistic loss']);
});

test('pointing at the value model links the panels, the table column and the GRPO baseline line', async ({ page }, info) => {
  await page.goto(URL);
  // PPO 的 value model 是实心的主色方块（GRPO、DPO 里是虚线空框，不好点中）
  await point(panel(page, 'PPO').locator('.tl__box[data-hl="value"]'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="value"][data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(3);
  const line = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(line).toHaveCount(1);
  await expect(line).toContainText('mean = rewards.mean(dim=1, keepdim=True)');
});

test('on mobile the three panels stack with downward arrows', async ({ page }, info) => {
  test.skip(info.project.name !== 'mobile', 'mobile layout only');
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [ppo, grpo, dpo] = [await box('PPO'), await box('GRPO'), await box('DPO')];
  expect(grpo.y).toBeGreaterThan(ppo.y + ppo.height - 1);
  expect(dpo.y).toBeGreaterThan(grpo.y + grpo.height - 1);
  expect(Math.abs(grpo.x - ppo.x)).toBeLessThan(1);
  await expect(panel(page, 'GRPO').locator('.cmp__arrow')).toBeVisible();
  await expect(panel(page, 'GRPO').locator('.cmp__from')).toHaveText('去掉 value model');
});

test('labels on trained models stay readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const label = panel(page, 'PPO').locator('.tl__box--train .viz-block__label').first();
  await expect(label).toHaveText('policy πθ');
  expect(await label.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
