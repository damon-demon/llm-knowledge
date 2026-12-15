import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/zero-fsdp/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('each panel shards one more kind of model state', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3 / FSDP']);
  const own: Record<string, number> = { DDP: 0, 'ZeRO-1': 4, 'ZeRO-2': 8, 'ZeRO-3 / FSDP': 12 };
  for (const [name, n] of Object.entries(own)) await expect(panel(page, name).locator('.zs__own')).toHaveCount(n);
  await expect(panel(page, 'DDP').locator('.zs__val')).toHaveText('16Ψ（基准）');
  await expect(panel(page, 'ZeRO-3 / FSDP').locator('.zs__val')).toHaveText('4Ψ（DDP 的 25%）');
  // ZeRO 论文 64 卡、7.5B 的数字
  await expect(page.locator('figure.cmp tbody tr').nth(3).locator('td').nth(3)).toHaveText('1.88 GB');
});

test('pointing at an optimizer-state shard highlights that state in all four panels', async ({ page }, info) => {
  await page.goto(URL);
  const shard = panel(page, 'ZeRO-1').locator('.zs__own[data-hl="optim"]').first();
  await point(shard, info.project.name === 'mobile');
  await expect(page.locator('html')).toHaveAttribute('data-hl-active', '');
  await expect(page.locator('figure.cmp [data-hl="optim"][data-hl-on]')).toHaveCount(28); // 4 + 8 + 8 + 8
  await expect(page.locator('figure.cmp [data-hl="param"][data-hl-on]')).toHaveCount(0);
});

test('on mobile the four panels form a 2×2 grid', async ({ page }, info) => {
  test.skip(info.project.name !== 'mobile', 'mobile layout only');
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [a, b, c, d] = [await box('DDP'), await box('ZeRO-1'), await box('ZeRO-2'), await box('ZeRO-3 / FSDP')];
  expect(Math.abs(a.y - b.y)).toBeLessThan(1);
  expect(b.x).toBeGreaterThan(a.x + a.width - 1);
  expect(c.y).toBeGreaterThan(a.y + a.height - 1);
  expect(Math.abs(c.x - a.x)).toBeLessThan(1);
  expect(Math.abs(d.y - c.y)).toBeLessThan(1);
});

test('the FSDP stepper walks one layer through all-gather and reduce-scatter', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const count = fig.locator('.viz-stepper__count');
  const held = fig.locator('.fsdp__held');
  const prev = fig.getByRole('button', { name: '← 上一步' });
  const next = fig.getByRole('button', { name: '下一步 →' });
  await expect(count).toHaveText('1 / 7');
  await expect(held).toHaveText('每卡持有：W 1/4 · ∇W 0/4');
  await expect(prev).toHaveAttribute('aria-disabled', 'true');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText('forward 前：all-gather 参数');
  await expect(held).toHaveText('每卡持有：W 4/4 · ∇W 0/4');
  await expect(fig.locator('.fsdp__band[data-hl="ag"]')).toHaveCount(1);

  for (let i = 0; i < 4; i++) await next.click();
  await expect(count).toHaveText('6 / 7');
  await expect(fig.locator('.fsdp__band[data-hl="rs"]')).toHaveCount(1);
  await expect(held).toHaveText('每卡持有：W 1/4 · ∇W 1/4');

  await next.click();
  await expect(count).toHaveText('7 / 7');
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  await next.click({ force: true }); // 已经是最后一步，不再前进（aria-disabled 的按钮 Playwright 默认会一直等它可用，所以要 force）
  await expect(count).toHaveText('7 / 7');
});

test('the reduce-scatter line in the code lights up the reduce-scatter band', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 5; i++) await next.click(); // 第 6 步：reduce-scatter 梯度
  await expect(fig.locator('.viz-stepper__count')).toHaveText('6 / 7');
  const line = page.locator('figure.ac .ac__ln[data-hl="rs"]');
  await line.scrollIntoViewIfNeeded();
  await point(line, info.project.name === 'mobile');
  await expect(fig.locator('.fsdp__band[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
});

test('stepping while a key is highlighted keeps the band in sync with its data-hl', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  const press = async () => {
    // 鼠标仍停在代码行上：用键盘前进，才不会因为指针移开而取消高亮
    await next.focus();
    await page.keyboard.press('Enter');
  };
  const band = fig.locator('.fsdp__band');
  const count = fig.locator('.viz-stepper__count');

  // (a) 先高亮再翻页：第 2 步 all-gather 的色条带 ag，翻到第 3 步（无通信）后不能还亮着
  await next.click();
  await expect(count).toHaveText('2 / 7');
  const ag = page.locator('figure.ac .ac__ln[data-hl="ag"]').first();
  await ag.scrollIntoViewIfNeeded();
  await point(ag, mobile);
  await expect(band).toHaveAttribute('data-hl-on', '');
  await press();
  await expect(count).toHaveText('3 / 7');
  await expect(band).not.toHaveAttribute('data-hl');
  await expect(fig.locator('.fsdp__band[data-hl-on]')).toHaveCount(0);

  // (b) rs 已经在高亮时翻到 reduce-scatter 步：色条要补上高亮
  const rs = page.locator('figure.ac .ac__ln[data-hl="rs"]');
  await rs.scrollIntoViewIfNeeded();
  await point(rs, mobile);
  await expect(page.locator('html')).toHaveAttribute('data-hl-active', '');
  for (let i = 0; i < 3; i++) await press();
  await expect(count).toHaveText('6 / 7');
  await expect(band).toHaveAttribute('data-hl', 'rs');
  await expect(band).toHaveAttribute('data-hl-on', '');
});

test('band labels on the accent color stay readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  await fig.getByRole('button', { name: '下一步 →' }).click(); // all-gather：色条用主色
  const label = fig.locator('.fsdp__band .viz-block__label');
  await expect(label).toHaveText('all-gather 参数');
  expect(await label.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
