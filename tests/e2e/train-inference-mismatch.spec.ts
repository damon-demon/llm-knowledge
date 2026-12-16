import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'alignment-rl/train-inference-mismatch/';
const CODE = 'figure.ac';

test('the stepper goes from sampling to the refresh: the lag disappears, the engine gap stays', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const count = fig.locator('.viz-stepper__count');
  const prev = fig.getByRole('button', { name: '← 上一步' });
  const next = fig.getByRole('button', { name: '下一步 →' });
  const cells = (row: string) => fig.locator(`.mm__row[data-row="${row}"] .viz-block__label`);
  const seq = (row: string) => fig.locator(`.mm__seqcell--${row} .viz-block__label`);
  const ver = (who: string) => fig.locator(`.mm__ver[data-v="${who}"]`);

  await expect(count).toHaveText('1 / 5');
  await expect(prev).toHaveAttribute('aria-disabled', 'true');
  await expect(cells('mu')).toHaveText(['0.62', '0.15', '0.88', '0.01', '0.47', '0.71']);
  await expect(cells('rho')).toHaveCount(0);

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText('trainer 用同一个 w_k 重算');
  await expect(cells('rho')).toHaveText(['1.02', '1.00', '1.00', '6.00', '0.98', '1.01']);
  await expect(seq('rho')).toHaveText('6.05');

  await next.click();
  await expect(ver('trainer')).toHaveText('trainer：w_k+2');
  await expect(cells('r')).toHaveText(['1.05', '0.87', '1.02', '1.17', '0.87', '1.04']);

  await next.click();
  await expect(cells('tis')).toHaveText(['1.02', '1.00', '1.00', '5.00', '0.98', '1.01']);
  await expect(cells('mask')).toHaveText(['1.02', '1.00', '1.00', '0', '0.98', '1.01']);
  await expect(seq('tis')).toHaveText('5.00');
  await expect(seq('mask')).toHaveText('0');
  await expect(fig.locator('.mm__cell--warn')).toHaveCount(6);

  await next.click();
  await expect(count).toHaveText('5 / 5');
  await expect(ver('sampler')).toHaveText('sampler：w_k+2');
  await expect(cells('r')).toHaveText(Array(6).fill('1.00'));
  await expect(cells('rho').nth(3)).toHaveText('7.00');
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  await next.click({ force: true });
  await expect(count).toHaveText('5 / 5');

  // 焦点在图里时 ← 回到上一步
  await prev.focus();
  await page.keyboard.press('ArrowLeft');
  await expect(count).toHaveText('4 / 5');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights up its row or the sequence column', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const code = page.locator(CODE);
  for (const k of ['rho', 'lag', 'tis', 'mask', 'seq']) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`[data-hl="${k}"][data-hl-on]`), k).toHaveCount(1);
    // 图里的一行（或 ∏ 一列）+ 代码行
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(2);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/train_inference_mismatch.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def mismatch_log_ratio(logp_train, logp_infer, mask):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the KL estimators and GRPO variants pages point here', async ({ page }) => {
  await page.goto('alignment-rl/kl-estimators/');
  await expect(page.locator('#interview .qi[data-qid="kl-placement"]')).toContainText('「训推不一致与修正」那一页');
  await page.goto('alignment-rl/grpo-variants/');
  await expect(page.locator('#interview .qi[data-qid="grpo-gspo-cispo"]')).toContainText('「训推不一致与修正」那一页');
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
