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

  // 整轮在页面里同步点完（「下一题」的处理是同步的）：题库会长到上千题，
  // 逐题用 Playwright 点击太慢，63 题时在 CI 上就超过了 30 秒
  const dealt = await page.evaluate((n) => {
    const bar = document.querySelector('[data-rand-progress]')!;
    const next = document.querySelector<HTMLButtonElement>('[data-rand-next]')!;
    const out: { qid: string | null; progress: string }[] = [];
    for (let i = 0; i < n; i++) {
      const qi = document.querySelector('[data-rand-slot] .qi');
      out.push({ qid: qi?.getAttribute('data-qid') ?? null, progress: (bar.textContent ?? '').replace(/\s+/g, ' ').trim() });
      next.click();
    }
    return out;
  }, total);
  expect(dealt.map((d) => d.progress)).toEqual(dealt.map((_, i) => `${i + 1} / ${total}`));
  expect(dealt.every((d) => d.qid)).toBe(true);
  expect(new Set(dealt.map((d) => d.qid)).size).toBe(total);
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
