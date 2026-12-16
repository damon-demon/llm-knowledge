import { expect, test } from '@playwright/test';
import { topic } from './content';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/r1-style-rl/';
const CODE = 'figure.ac';

test('the stepper walks from R1-Zero through the four stages of R1 to distillation', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const count = fig.locator('.viz-stepper__count');
  const prev = fig.getByRole('button', { name: '← 上一步' });
  const next = fig.getByRole('button', { name: '下一步 →' });
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const on = fig.locator('.r1__chip--on .viz-block__label');

  await expect(count).toHaveText('1 / 6');
  await expect(prev).toHaveAttribute('aria-disabled', 'true');
  await expect(fig.locator('.viz-stepper__title')).toHaveText('① R1-Zero：底座直接做 RL');
  await expect(v('from')).toHaveText('DeepSeek-V3-Base');
  await expect(v('out')).toHaveText('DeepSeek-R1-Zero');
  await expect(on).toHaveText(['答案对错', '格式']);
  await expect(fig.locator('.r1__stage--todo')).toHaveCount(5);

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText('② 冷启动：几千条长 CoT 做 SFT');
  await expect(on).toHaveCount(0);

  await next.click();
  await expect(on).toHaveText(['答案对错', '语言一致性']);
  await expect(v('reward')).toHaveText('答案对错 + 语言一致性，直接相加');

  await next.click();
  await expect(v('from')).toHaveText('DeepSeek-V3-Base（重新训）');
  await expect(fig.locator('[data-edge="base-rs"]')).toHaveClass(/r1__edge--now/);
  await expect(fig.locator('[data-edge="rl-rs"]')).toHaveClass(/r1__edge--data/);

  await next.click();
  await expect(v('out')).toHaveText('DeepSeek-R1');
  await expect(on).toHaveText(['答案对错', '格式', '语言一致性', '模型打分']);

  await next.click();
  await expect(count).toHaveText('6 / 6');
  await expect(v('reward')).toHaveText('无（只做 SFT，没有 RL）');
  await expect(fig.locator('[data-edge="rs-distill"]')).toHaveClass(/r1__edge--now/);
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  await next.click({ force: true });
  await expect(count).toHaveText('6 / 6');

  // 焦点在图里时 ← 回到上一步
  await prev.focus();
  await page.keyboard.press('ArrowLeft');
  await expect(count).toHaveText('5 / 6');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights up its signal chip', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const code = page.locator(CODE);
  for (const [k, text] of [['acc', 'acc = verify(parts[1], gold)'], ['format', 'return 1.0 if parts is not None'], ['lang', 'return (zh if target']] as const) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(1);
    await expect(line, k).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`.r1__chip[data-hl="${k}"][data-hl-on]`), k).toHaveCount(1);
    // 信号格 + 代码行
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(2);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/r1_style_rl.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def split_think(response):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(3);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「RLVR：可验证奖励的 RL」那一页');
});

test('the current stage and its arrows keep the accent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.r1__stage--now .viz-block__rect').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.r1__edge--now .r1__line').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await fig.locator('.r1__chip--on .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
});

test('the PPO, DPO and GRPO page, the CoT page and the search page point here; the module page lists this topic with code', async ({ page }) => {
  await page.goto('reasoning/chain-of-thought/');
  await expect(page.locator('#interview .qi[data-qid="cot-what"]')).toContainText('「R1 式 RL：推理模型是怎么训出来的」那一页');
  await page.goto('alignment-rl/ppo-dpo-grpo/');
  await expect(page.locator('#interview .qi[data-qid="align-choose-method"]')).toContainText('「R1 式 RL：推理模型是怎么训出来的」那一页');
  await page.goto('reasoning/bon-beam-mcts/');
  await expect(page.locator('#interview .qi[data-qid="search-mcts-open"]')).toContainText('「R1 式 RL：推理模型是怎么训出来的」那一页');
  await page.goto('reasoning/');
  const card = page.locator('article[data-topic="r1-style-rl"]');
  await expect(card).toContainText(`${topic('r1-style-rl').questions.length} 道面试题`);
  await expect(card).toContainText('含手撕');
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
