import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/hybrid-thinking/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('the user flag, the first token and an outside router decide; the skipping side starts with an empty block, </think> or the no-think mode', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['用户开关', '模型自己选', '外部路由']);
  await expect(page.locator('.hyb__dec')).toHaveText(['按用户的标记', '第一个 token', '路由器选模式']);
  await expect(page.locator('.hyb__skip')).toHaveText(['空思考块', '</think>', '不思考模式']);
  await expect(page.locator('.hyb__start')).toHaveText(['<think>', '开始推理', '思考模式']);
  await expect(page.locator('[data-v="who"]')).toHaveText(['用户', '模型自己', '外面的路由器']);
  await expect(page.locator('[data-v="cost"]')).toHaveText(['没有', '没有', '多一次判断']);
  for (const name of ['用户开关', '模型自己选', '外部路由']) {
    await expect(panel(page, name).locator('.hyb__step')).toHaveCount(3);
    await expect(panel(page, name).locator('.hyb__ans')).toHaveCount(2);
    await expect(panel(page, name).locator('.hyb__note')).toHaveText('少写 3 格');
  }
  await expect(panel(page, '外部路由').locator('.hyb__dec--ext')).toHaveCount(1);
  await expect(page.locator('.hyb__dec--ext')).toHaveCount(1);
});

test('pointing at a decision lights all three decisions, their readouts and the deciding column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, '模型自己选').locator('.hyb__dec'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="who"][data-hl-on]')).toHaveCount(6);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('谁来决定');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('[data-hl-on]')).toHaveCount(10);
});

test('the skipping blocks light together, and the overhead readout lights its column', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  await point(panel(page, '用户开关').locator('.hyb__skip'), mobile);
  await expect(page.locator('.hyb__skip[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  const cost = panel(page, '外部路由').locator('.hyb__row[data-hl="cost"]');
  await cost.scrollIntoViewIfNeeded();
  await point(cost, mobile);
  await expect(page.locator('.hyb__row[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('额外开销');
  await expect(page.locator('[data-hl-on]')).toHaveCount(7);
});

test('the page has no hand-written code, the comparison question links back to the figure, and the router question adds up', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.ac')).toHaveCount(0);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-qid="hybrid-route-calc"]')).toContainText('1980');
  await expect(page.locator('.article')).toContainText('「R1 式 RL：推理模型是怎么训出来的」那一页');
});

test('the decisions and the skipping blocks keep the accent colour in dark mode, and the router box is a dashed accent outline on the surface fill', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const surface = await tokenColor(page, '--surface');
  for (const name of ['用户开关', '模型自己选', '外部路由']) {
    if (name !== '外部路由') expect(await panel(page, name).locator('.hyb__dec .viz-block__rect').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
    expect(await panel(page, name).locator('.hyb__skip .viz-block__rect').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  }
  const ext = panel(page, '外部路由').locator('.hyb__dec');
  expect(await ext.locator('.viz-block__rect').evaluate((el) => getComputedStyle(el).fill)).toBe(surface);
  expect(await ext.locator('.viz-block__rect').evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await ext.locator('.viz-block__label').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  await expect(panel(page, '外部路由').locator('.hyb__dec .viz-block__rect')).toHaveAttribute('stroke-dasharray', '4 3');
  await expect(panel(page, '用户开关').locator('.hyb__dec .viz-block__rect')).not.toHaveAttribute('stroke-dasharray', /.+/);
  expect(await panel(page, '外部路由').locator('[data-v="cost"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the panels sit side by side on desktop and stack on mobile, the figures fit, and r1-style-rl points here', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, '用户开关').locator('.cmp__panel').boundingBox())!;
  const c = (await panel(page, '外部路由').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') expect(c.y).toBeGreaterThan(a.y + a.height - 1);
  else expect(Math.abs(c.y - a.y)).toBeLessThan(1);
  await expectFiguresFit(page);
  await page.goto('reasoning/r1-style-rl/');
  await expect(page.locator('#related a[href$="reasoning/hybrid-thinking/"]')).toHaveCount(1);
});
