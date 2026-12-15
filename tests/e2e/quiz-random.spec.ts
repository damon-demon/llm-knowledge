import { expect, test } from '@playwright/test';

test('random mode deals every question once per round', async ({ page }) => {
  await page.goto('quiz/#random');
  await expect(page.getByRole('tab', { name: '随机模式' })).toHaveAttribute('aria-selected', 'true');
  // 一轮发完题库里的全部题目（具体数字由 samples.spec.ts 检查）
  const total = await page.locator('#bank-root .qi').count();
  await page.getByRole('button', { name: '开始', exact: true }).click();
  const progress = page.locator('[data-rand-progress]');
  await expect(progress).toHaveText(`1 / ${total}`);

  const answer = page.locator('[data-rand-slot] .qi__answer');
  await expect(answer).not.toHaveAttribute('open', '');
  // 用 data 属性定位，避免和题目里的 <summary>显示答案</summary> 混淆
  await page.locator('[data-rand-reveal]').click();
  await expect(answer).toHaveAttribute('open', '');

  const seen = new Set<string>();
  for (let i = 1; i <= total; i++) {
    await expect(progress).toHaveText(`${i} / ${total}`);
    seen.add((await page.locator('[data-rand-slot] .qi').getAttribute('data-qid'))!);
    await page.locator('[data-rand-next]').click();
  }
  expect(seen.size).toBe(total);
  await expect(page.getByText('本轮完成')).toBeVisible();
});

test('answers stay hidden in random mode even in read mode', async ({ page }) => {
  await page.goto('quiz/#random');
  await expect(page.locator('html')).toHaveAttribute('data-mode', 'read');
  await page.getByRole('button', { name: '开始', exact: true }).click();
  await expect(page.locator('[data-rand-slot] .qi__answer')).not.toHaveAttribute('open', '');
});

test('type filter limits the round', async ({ page }) => {
  await page.goto('quiz/#random');
  const coding = await page.locator('#bank-root .qi[data-type="手撕"]').count();
  await page.getByLabel('手撕', { exact: true }).check();
  await page.getByRole('button', { name: '开始', exact: true }).click();
  await expect(page.locator('[data-rand-progress]')).toHaveText(`1 / ${coding}`);
  await expect(page.locator('[data-rand-slot] .qi')).toHaveAttribute('data-type', '手撕');
});
