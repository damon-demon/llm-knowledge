import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/rl-env-interface/';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const LINES = {
  obs: 'obs_ids = tok.encode(obs)',
  mask: 'mask += [1] * len(act)',
  logp: 'logps += lp',
  done: 'truncated = not terminated and self.turn >= self.max_turns',
  retok: 'return [policy.logprob(i) if m else 0.0 for i, m in zip(ids, mask)]',
} as const;

/** 按按钮：触屏上点按（照 flash-attention.spec.ts：click 会把鼠标移过去，可能正好停在带 data-hl 的元素上） */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 8`);
  return fig;
}

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

const toks = (fig: Locator, sel: string) => fig.locator(`${sel} .rex__t`);

/**
 * D43：按实际渲染的字宽量（viewBox 宽 320）。块里的 token 和块下面的数在块里每边留 1；
 * 每行左边的标签不碰到这一行的第一个块（留 2）；结束行和第 ⑧ 步的说明不超出 viewBox（右边留 2）。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const x = (t: Element) => (t as SVGTextElement).x.baseVal[0].value;
    const width = (r: Element | null) => (r as SVGRectElement).width.baseVal.value;
    const firstX = (t: Element) => (t.parentElement!.querySelector('rect') as SVGRectElement).x.baseVal.value;
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    return [
      ...all('.rex__t', (t) => width(t.parentElement!.querySelector('rect')) - 2),
      ...all('.rex__m', (t) => width(t.parentElement!.querySelector('rect')) - 2),
      ...all('.rex__lab', (t) => firstX(t) - x(t) - 2),
      ...all('.rex__end, .rex__note', (t) => 320 - 2 - x(t)),
    ];
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) expect(x.len, `"${x.label}" fits`).toBeLessThanOrEqual(x.room);
}

test('the stepper walks reset, three turns with two calculator calls, truncation, the single-turn case and the re-tokenising trap', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  const segs = fig.locator('.rex__seg');

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 8');
  await expect(segs).toHaveCount(1);
  await expect(toks(fig, '.rex__seg[data-seg="o0"]')).toHaveText(['(', '17', '+', '25', ')', '×', '3', '=?']);
  await readouts(fig, { mask1: '0', mask0: '8', logp: '0', done: '刚 reset，还没有 reward' });

  await next.click();
  await expect(segs).toHaveCount(2);
  await expect(toks(fig, '.rex__seg[data-seg="a0"]')).toHaveText(['<calc>', '17', '+', '25', '</calc>']);
  await readouts(fig, { mask1: '5', mask0: '8', logp: '−1.2', done: 'a₀ 写完，交给环境执行' });

  await next.click();
  await expect(segs).toHaveCount(3);
  await expect(toks(fig, '.rex__seg[data-seg="o1"]')).toHaveText(['<result>', '42', '</result>']);
  await readouts(fig, { mask1: '5', mask0: '11', done: 'r₀ = 0，terminated = False，truncated = False' });

  await next.click();
  await expect(segs).toHaveCount(5);
  await expect(toks(fig, '.rex__seg[data-seg="a1"]')).toHaveText(['<calc>', '42', '×', '3', '</calc>']);
  await expect(toks(fig, '.rex__seg[data-seg="o2"]')).toHaveText(['<result>', '126', '</result>']);
  await readouts(fig, { mask1: '10', mask0: '14', logp: '−2.2', done: 'r₁ = 0，terminated = False，truncated = False' });

  await next.click();
  await expect(segs).toHaveCount(6);
  await expect(toks(fig, '.rex__seg[data-seg="a2"]')).toHaveText(['<answer>', '12', '6', '</answer>']);
  await expect(fig.locator('.rex__seg--act .rex__m')).toHaveText(Array(14).fill('1'));
  await expect(fig.locator('.rex__seg--obs .rex__m')).toHaveText(Array(14).fill('0'));
  await expect(fig.locator('.rex__end')).toHaveText('terminated = True，r₂ = 1');
  await readouts(fig, { mask1: '14', mask0: '14', logp: '−3.9', done: '终止：价值目标 r₂（不加 γV）' });

  await next.click();
  await expect(segs).toHaveCount(5);
  await expect(fig.locator('.rex__seg').last()).toHaveAttribute('data-seg', 'o2'); // 截断时最后的观测留着
  await expect(fig.locator('.rex__end--trunc')).toHaveText('truncated = True，terminated = False，r₁ = 0');
  await readouts(fig, { mask1: '10', mask0: '14', logp: '−2.2', done: '截断（上限 2 轮）：价值目标 r₁ + γV(s₂)' });

  await next.click();
  await expect(segs).toHaveCount(2);
  await expect(toks(fig, '.rex__seg[data-seg="a0"]')).toHaveText(['<answer>', '126', '</answer>']);
  await expect(fig.locator('.rex__end')).toHaveText('terminated = True，r₀ = 1');
  await readouts(fig, { mask1: '3', mask0: '8', logp: '−3.0', done: '终止：价值目标 r₀' });

  await next.click();
  await expect(toks(fig, '.rex__seg--sampled')).toHaveText(['<answer>', '12', '6', '</answer>']);
  await expect(toks(fig, '.rex__seg--retok')).toHaveText(['<answer>', '126', '</answer>']);
  await expect(fig.locator('.rex__tok--warn')).toHaveCount(3);
  await expect(fig.locator('.rex__note')).toHaveText('两行解码出来是同一段文字：<answer>126</answer>');
  await readouts(fig, { sampled: '−1.7', retok: '−3.0', ratio: '0.27' });
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  test.slow(); // 11 次打开页面
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [step, key, n] of [
    // o₀ 的 mask 那一组 + 第 1 行读数 + 代码一行
    [0, 'mask', 3],
    // 还没有结束行：第 3 行读数 + 代码一行
    [0, 'done', 2],
    // o₀、o₁ 两行的块 + 代码一行
    [2, 'obs', 3],
    // a₀ 一行的块 + 第 2 行读数 + 代码一行
    [2, 'logp', 3],
    // 6 行的 mask + 第 1 行读数 + 代码一行
    [4, 'mask', 8],
    // 结束行 + 第 3 行读数 + 代码一行
    [4, 'done', 3],
    // 截断的结束行 + 第 3 行读数 + 代码一行
    [5, 'done', 3],
    // 单轮的 a₀ + 第 2 行读数 + 代码一行
    [6, 'logp', 3],
    // 第 ⑧ 步采样的一行 + 第 1 行读数 + 代码一行
    [7, 'logp', 3],
    // 重新分词的一行 + 第 2 行读数 + 代码一行
    [7, 'retok', 3],
    // 第 ⑧ 步没有 mask：只有代码一行
    [7, 'mask', 1],
  ] as const) {
    await page.goto(URL);
    await stepTo(page, step, mobile);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), `${step} ${key}`).toHaveCount(n);
  }
});

test('pointing at an observation block, a mask digit, a readout, the end line or the re-tokenised row lights the same key and its line of code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [step, target, key, n] of [
    [2, '.rex__seg[data-seg="o1"] .rex__tok rect', 'obs', 3],
    [4, '.rex__seg[data-seg="a2"] .rex__hit', 'mask', 8],
    [4, '.rex__row[data-hl="logp"]', 'logp', 5],
    [5, '.rex__end', 'done', 3],
    [7, '.rex__seg--retok .rex__tok rect', 'retok', 3],
  ] as const) {
    await page.goto(URL);
    const fig = await stepTo(page, step, mobile);
    await point(fig.locator(target).first(), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the environment and the rollout of the figure, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/rl_env_interface.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('class CalcEnv:');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 class 和 __init__
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「MDP、回报与 Bellman 方程」那一页');
  await expect(page.locator('.article')).toContainText('「训推不一致与修正」那一页');
});

test('the policy’s blocks and the terminated line keep the accent colour, observations the muted dashed stroke, and truncation and the re-tokenised tokens the warning colours in dark mode', async ({ page }) => {
  test.slow();
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  let fig = await stepTo(page, 4);
  expect(await style(fig.locator('.rex__tok--act rect').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.rex__tok--obs rect').first(), 'stroke')).toBe(await tokenColor(page, '--viz-muted'));
  expect(await style(fig.locator('.rex__end'), 'fill')).toBe(accent);
  expect(await style(fig.locator('[data-v="mask1"]'), 'color')).toBe(accent);
  await page.goto(URL);
  fig = await stepTo(page, 5);
  expect(await style(fig.locator('.rex__end--trunc'), 'fill')).toBe(await tokenColor(page, '--warn-text'));
  await page.goto(URL);
  fig = await stepTo(page, 7);
  expect(await style(fig.locator('.rex__tok--warn rect').first(), 'fill')).toBe(await tokenColor(page, '--warn-bg'));
  expect(await style(fig.locator('.rex__tok--warn rect').first(), 'stroke')).toBe(await tokenColor(page, '--warn-text'));
});

test('the figure fits, and every token, mask digit and label fits its block or the board at every step', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await expectFiguresFit(page);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 8; i++) {
    await expect(fig.locator('.viz-stepper__count')).toHaveText(`${i + 1} / 8`);
    await expectLabelsFit(fig);
    if (i < 7) await press(next, mobile);
  }
  await expectFiguresFit(page);
});

test('the glossary sends POMDP here and MDP to mdp-bellman, and mdp-bellman lists this page as related', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-pomdp')).toHaveCount(1);
  await expect(page.locator('#gl-pomdp .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  await expect(page.locator('#gl-mdp .gl-pop__link')).toHaveAttribute('href', /\/rl-basics\/mdp-bellman\/$/);
  await expect(page.locator('#related a[href$="rl-basics/mdp-bellman/"]')).toHaveCount(1);
  await page.goto('rl-basics/mdp-bellman/');
  await expect(page.locator('#related a[href$="rl-gym/rl-env-interface/"]')).toHaveCount(1);
});

test('the rl-gym module lists rl-env-interface first, with code, and the home page links the module', async ({ page }) => {
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids[0]).toBe('rl-env-interface');
  await expect(page.locator('article[data-topic="rl-env-interface"]')).toContainText('5 道面试题 · 含手撕');
  await page.goto('./');
  await expect(page.locator('a[data-module="rl-gym"]')).toHaveAttribute('href', /rl-gym\/$/);
});
