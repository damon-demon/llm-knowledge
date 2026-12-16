import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'alignment-rl/kl-estimators/';
const CODE = 'figure.ac';
const TITLE = '「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页';

test('the implementation shows the three estimators, exact statistics and the two placements in four steps', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/kl_estimators.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def token_logps(logits, ref_logits, tokens):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  // k1、k2、k3 三行和图示联动；对比题链回图示
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  // Schulman 的博客用 url，其余是 arXiv
  await expect(page.locator('#references a[href="http://joschu.net/blog/kl-approx.html"]')).toHaveCount(1);
});

test('the estimator explorer: k1 and k3 stay unbiased, k2 overshoots as the two distributions move apart', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：s = 1
  await expect(fig.locator('.klx')).toHaveAttribute('data-s', '1.0');
  await expect(fig.locator('.klx__dot')).toHaveCount(12);
  await expect(v('kl')).toHaveText('0.278');
  await expect(v('fkl')).toHaveText('0.285');
  await expect(v('k1-std')).toHaveText('0.709');
  await expect(v('k2-bias')).toHaveText('+0.012');
  await expect(v('k3-bias')).toHaveText('0.000');
  await expect(v('k3-std')).toHaveText('0.215');

  const s = fig.getByRole('slider', { name: 'π_ref 偏离的程度 s' });
  await s.focus();
  await s.press('End'); // s = 2
  await expect(s).toHaveAttribute('aria-valuetext', '2.0');
  await expect(v('kl')).toHaveText('1.070');
  await expect(v('k2-mean')).toHaveText('1.577');
  await expect(v('k2-bias')).toHaveText('+0.507');
  await expect(v('k1-bias')).toHaveText('0.000');
  await expect(v('k3-std')).toHaveText('0.674');
  await s.press('Home'); // s = −1.5
  await expect(s).toHaveAttribute('aria-valuetext', '−1.5');
  await expect(v('k2-mean')).toHaveText('0.649');
  await expect(v('k3-std')).toHaveText('0.480');
  for (let i = 0; i < 15; i++) await s.press('ArrowRight'); // s = 0：两个分布相同
  await expect(s).toHaveAttribute('aria-valuetext', '0.0');
  await expect(v('kl')).toHaveText('0.000');
  await expect(v('k1-std')).toHaveText('0.000');
  expect(errors).toEqual([]);
});

test('the k1, k2 and k3 lines of the code light up their curve and their row of readouts', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const k of ['k1', 'k2', 'k3']) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`.klx__est--${k}[data-hl-on]`), k).toHaveCount(1);
    await expect(fig.locator(`.klx__row[data-klx="${k}"][data-hl-on]`), k).toHaveCount(1);
    // 曲线和它的点（一个 <g>）+ 读数的一行 + 代码行
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(3);
  }
});

test('test mode hides the KL-as-loss step until revealed', async ({ page }) => {
  await page.goto(URL);
  const step3 = page.locator(`${CODE} .ac__seg[data-step="3"]`);
  const reveal3 = page.locator(`${CODE} [data-ac-reveal][aria-controls$="-s3"]`);
  await page.getByRole('button', { name: '自测' }).click();
  await expect(step3).toBeHidden();
  await expect(reveal3).toHaveText('第 3 步：KL 当 loss（GRPO 的做法）：在采样到的 token 上算估计量，平均后直接反传 · 点击显示');
  await reveal3.click();
  await expect(step3).toBeVisible();
  await expect(step3).toContainText('return k.mean()');
});

test('the k3 question on the PPO, DPO and GRPO page is the short version and points here; the glossary sends KL here', async ({ page }) => {
  await page.goto('alignment-rl/ppo-dpo-grpo/');
  const k3 = page.locator('#interview .qi[data-qid="align-k3-kl"]');
  await expect(k3).toContainText(TITLE);
  await expect(k3).not.toContainText('梯度未必是你想要的');
  await expect(page.locator('#gl-kl .gl-pop__link')).toHaveAttribute('href', /\/alignment-rl\/kl-estimators\/$/);
  await page.goto(URL);
  await expect(page.locator('#gl-kl .gl-pop__link')).toHaveCount(0); // 当前页就是详解
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
