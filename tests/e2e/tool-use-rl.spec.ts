import { expect, test, type Locator } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/tool-use-rl/';
const CODE = 'figure.ac';
const LINES = {
  call: 'if len(found) != 1 or opened != 1:',
  env: 'obs = retriever(arg) if kind == "search" else INVALID',
  mask: 'return np.array([m for text, m in segs for _ in tokenize(text)], dtype=float)',
  reward: 'return segs, exact_match(arg, gold)',
} as const;
const panel = (page: import('@playwright/test').Page, kind: string) => page.locator(`.trp[data-trp="${kind}"]`);

test('three rollouts: who wrote each segment, its tokens and mask, and each paper’s reward', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  await expect(page.locator('.cmp__panel')).toHaveCount(3);
  await expect(page.locator('.cmp__name')).toHaveText(['Search-R1', 'ReTool', 'ZeroSearch']);
  await expect(page.locator('.cmp__arrow:visible')).toHaveCount(0);

  const search = panel(page, 'search');
  await expect(search.locator('.trp__who')).toHaveText(['策略', '检索器', '策略', '检索器', '策略']);
  await expect(search.locator('.trp__mask')).toHaveText(['12 个，进 loss', '14 个，掩掉', '6 个，进 loss', '9 个，掩掉', '3 个，进 loss']);
  await expect(search.locator('.trp__reward')).toHaveText('精确匹配：1881 和 1881，奖励 1');
  await expect(search.locator('[data-v]')).toHaveText(['21', '23']);

  const retool = panel(page, 'retool');
  await expect(retool.locator('.trp__who')).toHaveText(['策略', '解释器', '策略']);
  await expect(retool.locator('.trp__row--tool .trp__text')).toHaveText('<interpreter>47</interpreter>');
  await expect(retool.locator('.trp__reward')).toHaveText('答案 47，答对，奖励 +1（答错是 −1）');
  await expect(retool.locator('[data-v]')).toHaveText(['60', '3']);

  const zero = panel(page, 'zero');
  await expect(zero.locator('.trp__who')).toHaveText(['策略', '模拟器', '策略', '模拟器', '策略']);
  await expect(zero.locator('.trp__reward')).toHaveText('F1：「1881 年」对「1881」，奖励 0.667（精确匹配给 0）');
  await expect(zero.locator('[data-v]')).toHaveText(['18', '29']);
  await expect(page.locator('.cmp__table tbody th')).toHaveText(['Search-R1', 'ReTool', 'ZeroSearch']);
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its parts of the panels and its column of the table', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [key, n] of [
    // 「工具」的表头和 3 格 + 五段带工具调用的文本（2 + 1 + 2）+ 代码一行
    ['call', 10],
    // 「环境」的表头和 3 格 + 五行工具返回的「谁写的」+ 代码一行
    ['env', 10],
    // 「掩码」的表头和 3 格 + 五行工具返回的「掩掉」+ 代码一行
    ['mask', 10],
    // 「奖励」的表头和 3 格 + 三个面板的奖励行 + 代码一行
    ['reward', 8],
  ] as const) {
    await page.goto(URL);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('pointing at a part of a panel or a cell of the table lights the same key and its line of code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key, n] of [
    ['.trp[data-trp="retool"] .trp__text[data-hl="call"]', 'call', 10],
    ['.trp[data-trp="zero"] .trp__who[data-hl="env"]', 'env', 10],
    ['.trp[data-trp="search"] .trp__mask[data-hl="mask"]', 'mask', 10],
    ['.cmp__table td[data-hl="reward"]', 'reward', 8],
  ] as const) {
    await page.goto(URL);
    const t = page.locator(target).first();
    await t.scrollIntoViewIfNeeded();
    await point(t, mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the policy’s rows and the answer rows light nothing, and the code is the parser, the rollout, the mask and the loss', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.trp__row--policy .trp__who[data-hl], .trp__row--policy .trp__mask[data-hl]')).toHaveCount(0);
  await expect(page.locator('.trp__row--tool .trp__text[data-hl]')).toHaveCount(0);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/tool_use_rl.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def normalize_answer(s):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页');
});

test('policy rows keep the accent colour and tool rows the muted dashed frame, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'color' | 'backgroundColor' | 'borderTopColor' | 'borderTopStyle') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const on = page.locator('.trp__mask--on').first();
  expect(await style(on, 'color')).toBe(await tokenColor(page, '--accent'));
  expect(await style(on, 'backgroundColor')).toBe(await tokenColor(page, '--accent-soft'));
  expect(await style(page.locator('.trp__row--policy').first(), 'borderTopColor')).toBe(await tokenColor(page, '--accent'));
  const tool = page.locator('.trp__row--tool').first();
  expect(await style(tool, 'borderTopColor')).toBe(await tokenColor(page, '--viz-muted'));
  expect(await style(tool, 'borderTopStyle')).toBe('dashed');
  expect(await style(page.locator('.trp__mask--off').first(), 'color')).toBe(await tokenColor(page, '--text-2'));
});

test('the panels fit, no text sticks out of its row, and each panel note stays on one line', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
  const over = await page.locator('.trp__row').evaluateAll((rows) =>
    rows.flatMap((r) => [...r.children].filter((c) => c.getBoundingClientRect().right > r.getBoundingClientRect().right + 0.5).map((c) => c.textContent)),
  );
  expect(over).toEqual([]);
  // 说明的行数按 Range 的矩形数不同的 top，不用元素高度（含 padding）
  const lines = await page.locator('.cmp__note').evaluateAll((ns) =>
    ns.map((n) => {
      const r = document.createRange();
      r.selectNodeContents(n);
      return new Set([...r.getClientRects()].map((x) => Math.round(x.top))).size;
    }),
  );
  expect(lines).toEqual([1, 1, 1]);
});

test('rl-env-interface points here and lists it as related, and tool-use-rl is the fifth page of rl-gym', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#related a[href$="rl-gym/rl-env-interface/"]')).toHaveCount(1);
  await page.goto('rl-gym/rl-env-interface/');
  await expect(page.locator('.article')).toContainText('工具调用 RL 的具体做法见「工具调用 RL：Search-R1、ReTool 与检索结果的掩码」那一页。');
  await expect(page.locator('#related a[href$="rl-gym/tool-use-rl/"]')).toHaveCount(1);
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 5)).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping', 'code-env-hacking', 'tool-use-rl']);
  await expect(page.locator('article[data-topic="tool-use-rl"]')).toContainText('5 道面试题 · 含手撕');
});
