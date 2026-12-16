import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'alignment-rl/rlhf-rlaif/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('the three flows differ only in who labels the pair and where CAI starts', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['RLHF', 'RLAIF', 'CAI']);
  for (const name of ['RLHF', 'RLAIF', 'CAI']) await expect(panel(page, name).locator('.fbf__box')).toHaveCount(5);
  await expect(page.locator('.fbf__box--label .viz-block__label')).toHaveText(['人来判断哪个更好', 'LLM 判断哪个更好', 'LLM 按原则判断']);
  await expect(page.locator('.fbf__box--start .viz-block__label')).toHaveText(['SFT 模型', 'SFT 模型', 'SL：批评、修改后 SFT']);
  await expect(page.locator('.fbf__box--rl .viz-block__label')).toHaveText(Array(3).fill('RL：RM 分 − β·KL'));
  await expect(page.locator('.fbf__side')).toHaveCount(1);
  await expect(panel(page, 'CAI').locator('.fbf__side')).toHaveCount(1);
  await expect(page.locator('.fbf__val [data-v="labeler"]')).toHaveText(['人', 'LLM', 'LLM + 原则']);
});

test('pointing at the labeler row links the three panels and the first table column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'RLHF').locator('.fbf__box--label'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="label"][data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('偏好标签从哪来');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['人比较两个回答', 'LLM 比较', 'LLM 按原则比较']);
});

test('pointing at the CAI start row links the RL-start column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'CAI').locator('.fbf__box--start'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(1);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('RL 的起点');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(3);
});

test('the labeler row stays readable in dark mode, and the CAI start row keeps its purple border', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const label = panel(page, 'RLAIF').locator('.fbf__box--label .viz-block__label');
  expect(await label.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
  const start = panel(page, 'CAI').locator('.fbf__box--start .viz-block__rect');
  expect(await start.evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--viz-latent'));
});

test('the panels sit in a row on desktop and stack on mobile, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [rlhf, rlaif, cai] = [await box('RLHF'), await box('RLAIF'), await box('CAI')];
  if (info.project.name === 'mobile') {
    expect(rlaif.y).toBeGreaterThan(rlhf.y + rlhf.height - 1);
    expect(cai.y).toBeGreaterThan(rlaif.y + rlaif.height - 1);
    expect(Math.abs(cai.x - rlhf.x)).toBeLessThan(1);
  } else {
    expect(Math.abs(rlaif.y - rlhf.y)).toBeLessThan(1);
    expect(cai.x).toBeGreaterThan(rlaif.x + rlaif.width - 1);
  }
  await expect(panel(page, 'CAI').locator('.cmp__from')).toHaveText('再加原则清单');
  await expectFiguresFit(page);
});
