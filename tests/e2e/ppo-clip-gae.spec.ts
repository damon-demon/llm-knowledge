import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'alignment-rl/ppo-clip-gae/';
const CODE = 'figure.ac';

test('the implementation shows GAE, whitening, the clip loss and the value loss in four steps', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/ppo_clip_gae.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def gae(rewards, values, mask, gamma=1.0, lam=0.95):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(3);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  // GAE 递推、clip、dual-clip 三行和图示联动；对比题链回图示
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the clip explorer: the flat side follows the sign of A, dual-clip bounds A < 0, λ sets the GAE weights', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：A > 0、ε = 0.2、ρ = 1.5、λ = 0.95
  await expect(fig.locator('.pcx')).toHaveAttribute('data-sign', '1');
  await expect(fig.locator('.pcx__zone')).toHaveCount(1);
  await expect(fig.locator('.pcx__dual')).toHaveCount(0);
  await expect(fig.locator('.pcx__w')).toHaveCount(16);
  await expect(v('obj')).toHaveText('1.20');
  await expect(v('slope')).toHaveText('0.00');
  await expect(v('state')).toHaveText('被 clip，梯度为 0');
  await expect(v('w10')).toHaveText('0.60');
  await expect(v('sum')).toHaveText('20.0');

  const eps = fig.getByRole('slider', { name: 'clip 范围 ε' });
  await eps.focus();
  await eps.press('ArrowRight'); // 0.3
  await expect(eps).toHaveAttribute('aria-valuetext', '0.3');
  await expect(v('obj')).toHaveText('1.30');

  const sign = fig.getByRole('slider', { name: '优势的符号' });
  await sign.focus();
  await sign.press('Home'); // A < 0：ρ = 1.5 在变差的一侧，不截断
  await expect(sign).toHaveAttribute('aria-valuetext', 'A < 0');
  await expect(fig.locator('.pcx__zone')).toHaveCount(2);
  await expect(fig.locator('.pcx__dual')).toHaveCount(1);
  await expect(v('obj')).toHaveText('−1.50');
  await expect(v('slope')).toHaveText('−1.00');
  await expect(v('state')).toHaveText('没被 clip');

  const rho = fig.getByRole('slider', { name: '概率比 ρ' });
  await rho.focus();
  await rho.press('End'); // 3.5：被 dual-clip 的下界 c·A 截住
  await expect(v('obj')).toHaveText('−3.00');
  await expect(v('state')).toHaveText('被 dual-clip，梯度为 0');
  await rho.press('Home'); // 0.1：越过 1 − ε
  await expect(v('obj')).toHaveText('−0.70');
  await expect(v('state')).toHaveText('被 clip，梯度为 0');

  const lam = fig.getByRole('slider', { name: 'GAE 的 λ' });
  await lam.focus();
  await lam.press('Home'); // λ = 0：只剩一步的 TD 误差
  await expect(v('w10')).toHaveText('0.00');
  await expect(v('sum')).toHaveText('1.0');
  await lam.press('End'); // λ = 1：蒙特卡洛回报
  await expect(v('w10')).toHaveText('1.00');
  await expect(v('sum')).toHaveText('∞');
  expect(errors).toEqual([]);
});

test('the clip, dual-clip and GAE lines of the code light up their parts of the figure', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  // dual-clip 的下界只在 A < 0 时画出来
  const sign = fig.getByRole('slider', { name: '优势的符号' });
  await sign.focus();
  await sign.press('Home');
  const code = page.locator(CODE);
  const cases = [
    { key: 'clip', parts: '.pcx__zone--clip', n: 1 },
    { key: 'dual', parts: '.pcx__zone--dual, .pcx__dual', n: 2 },
    { key: 'lam', parts: '.pcx__w', n: 16 },
  ];
  for (const c of cases) {
    const line = code.locator(`.ac__ln[data-hl="${c.key}"]`);
    await expect(line, c.key).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`:is(${c.parts})[data-hl-on]`), c.key).toHaveCount(c.n);
    // 图里的部分 + 代码行
    await expect(page.locator('[data-hl-on]'), c.key).toHaveCount(c.n + 1);
  }
});

test('test mode hides the clip step until revealed', async ({ page }) => {
  await page.goto(URL);
  const step3 = page.locator(`${CODE} .ac__seg[data-step="3"]`);
  const reveal3 = page.locator(`${CODE} [data-ac-reveal][aria-controls$="-s3"]`);
  await page.getByRole('button', { name: '自测' }).click();
  await expect(step3).toBeHidden();
  await expect(reveal3).toHaveText('第 3 步：clip 目标：min(ρA, clip(ρ, 1 − ε, 1 + ε)A)，ρ 越过边界且还在朝有利方向走时，梯度为 0 · 点击显示');
  await reveal3.click();
  await expect(step3).toBeVisible();
  await expect(step3).toContainText('torch.where(adv < 0, torch.max(obj, dual_clip * adv), obj)');
});

test('the glossary sends GAE to this page and explains TD and AIME here', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-gae .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  await expect(page.locator('#gl-td')).toHaveCount(1);
  await expect(page.locator('#gl-aime')).toHaveCount(1);
  await page.goto('alignment-rl/ppo-dpo-grpo/');
  await expect(page.locator('#gl-gae .gl-pop__link')).toHaveAttribute('href', /\/alignment-rl\/ppo-clip-gae\/$/);
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
