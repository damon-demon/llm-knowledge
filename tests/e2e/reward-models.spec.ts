import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'alignment-rl/reward-models/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('the three panels score the same answer three ways', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['Bradley-Terry', '生成式', 'Rubric']);
  await expect(page.locator('.rmp__value')).toHaveText(['r = 1.3（只看差值）', 'p(Yes) = 0.80', '(3 + 1) / 6 = 0.67']);
  await expect(page.locator('.rmp__box--out .viz-block__label')).toHaveText(['线性层：w·h → 标量', '读「Yes」的概率', '加权通过率']);
  await expect(panel(page, 'Rubric').locator('.rmp__line')).toHaveText(['答对结论 ×3 ✓', '给出依据 ×2 ✗', '不超过 200 字 ×1 ✓']);
  await expect(panel(page, 'Rubric').locator('.rmp__line--fail')).toHaveText('给出依据 ×2 ✗');
  await expect(page.locator('.rmp__box--train rect[stroke-dasharray="4 3"]')).toHaveCount(3);
});

test('pointing at a scoring row links the three panels and the output column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, '生成式').locator('.rmp__box--out'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="out"][data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('输出');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['一个标量', '「Yes」的概率', '加权通过率']);
});

test('the last-token step, the loss box and the rubric items each light up their line of code', async ({ page }, info) => {
  await page.goto(URL);
  const cases: [string, string, string][] = [
    ['Bradley-Terry', '.rmp__middle', 'last = mask.sum(dim=1).long() - 1'],
    ['Bradley-Terry', '.rmp__box--train', 'return -F.logsigmoid(r_chosen - r_rejected).mean()'],
    ['Rubric', '.rmp__middle', 'return (passed.float() @ weights) / weights.sum()'],
  ];
  for (const [name, sel, code] of cases) {
    await point(panel(page, name).locator(sel), info.project.name === 'mobile');
    const line = page.locator('figure.ac .ac__ln[data-hl-on]');
    await expect(line).toHaveCount(1);
    await expect(line).toContainText(code);
    await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(1);
    // 手机上再点一次取消，电脑上把鼠标移开
    if (info.project.name === 'mobile') await panel(page, name).locator(sel).tap();
    else await page.mouse.move(0, 0);
    await expect(page.locator('[data-hl-on]')).toHaveCount(0);
  }
});

test('the scoring rows and the failed rubric item stay readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const label = panel(page, 'Rubric').locator('.rmp__box--out .viz-block__label');
  expect(await label.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
  const fail = panel(page, 'Rubric').locator('.rmp__line--fail');
  expect(await fail.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--warn-text'));
});

test('the panels sit in a row on desktop and stack on mobile, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [bt, gen, rubric] = [await box('Bradley-Terry'), await box('生成式'), await box('Rubric')];
  if (info.project.name === 'mobile') {
    expect(gen.y).toBeGreaterThan(bt.y + bt.height - 1);
    expect(rubric.y).toBeGreaterThan(gen.y + gen.height - 1);
  } else {
    expect(Math.abs(gen.y - bt.y)).toBeLessThan(1);
    expect(rubric.x).toBeGreaterThan(gen.x + gen.width - 1);
  }
  await expectFiguresFit(page);
});
