import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/mdp-bellman/';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const LINES = {
  vi: 'V_new = q_values(P, r, V, gamma).max(axis=1)',
  res: 'res = np.max(np.abs(V_new - V))',
  greedy: 'return np.argmax(q_values(P, r, V, gamma), axis=1)',
  leaf: 'return node, ""',
  backup: 'if best_v is None or v > best_v:',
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
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 7`);
  return fig;
}

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

/**
 * D43：按实际渲染的字宽量（viewBox 宽 320）。格子里的数字和终点、陷阱的字在 44 宽的格子里每边留 3；
 * 树的节点框宽 30，字每边留 1.5；叶子下面的回答不超过叶子的间距 38 减 4；右边说明的字不超出 viewBox。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    return [
      ...all('.mdb__v', () => 44 - 2 - 6),
      ...all('.mdb__tag', () => 44 - 2 - 6),
      ...all('.mdb__node text:not(.mdb__seq)', () => 30 - 3),
      ...all('.mdb__seq', () => 38 - 4),
      ...all('.mdb__leg', (t) => 320 - 2 - (t as SVGTextElement).x.baseVal[0].value),
    ];
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) expect(x.len, `"${x.label}" fits`).toBeLessThanOrEqual(x.room);
}

test('the stepper walks value iteration from V0 to V*, the greedy policy, and backward induction on the token tree', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  const corner = fig.locator('.mdb__cell[data-s="0"] .mdb__v');

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 7');
  await expect(fig.locator('.mdb__cell')).toHaveCount(16);
  await expect(fig.locator('.mdb__cell--goal .mdb__tag')).toHaveText(['终点', '+1']);
  await expect(fig.locator('.mdb__cell--trap .mdb__tag')).toHaveText(['陷阱', '−1']);
  await expect(corner).toHaveText('0');
  await readouts(fig, { err0: '0.928' });

  await next.click();
  await expect(corner).toHaveText('−0.04');
  await expect(fig.locator('.mdb__cell[data-s="2"] .mdb__v')).toHaveText('0.79');
  await readouts(fig, { res: '0.792', err: '0.789', bound: '0.835' });

  await next.click();
  await expect(corner).toHaveText('−0.08');
  await readouts(fig, { res: '0.563', err: '0.673', bound: '0.752' });

  await next.click();
  await expect(corner).toHaveText('0.53');
  await readouts(fig, { res: '0.283', err: '0.461', bound: '0.548', diff: '0' });
  await expect(fig.locator('.mdb__row[data-hl="greedy"]')).toHaveText('对 V₅ 贪心：和最优策略有 0 格不同');

  await next.click();
  await expect(corner).toHaveText('0.60');
  // 按格子的编号：最上面一行往右，陷阱下面的两格往左，其余往上
  await expect(fig.locator('.mdb__arrow')).toHaveText(['→', '→', '→', '↑', '↑', '↑', '↑', '↑', '↑', '←', '↑', '↑', '↑', '←']);
  await readouts(fig, { iters: '24', up: '9', right: '3', left: '2' });

  await next.click();
  await expect(fig.locator('.mdb__cell')).toHaveCount(0);
  await expect(fig.locator('.mdb__node')).toHaveCount(15);
  await expect(fig.locator('.mdb__node--leaf text:not(.mdb__seq)')).toHaveText(['0.2', '0.6', '0.1', '0.9', '0.5', '0.4', '0.7', '0.3']);
  await expect(fig.locator('.mdb__node--best')).toHaveCount(0);
  await readouts(fig, { argmax: 'abb', max: '0.900' });

  await next.click();
  await expect(fig.locator('.mdb__node--best text:not(.mdb__seq)')).toHaveText(['0.90', '0.90', '0.90', '0.9']);
  await expect(fig.locator('.mdb__edge--best .mdb__tok')).toHaveText(['a', 'b', 'b']);
  await expect(fig.locator('.mdb__node[data-p="b"] text')).toHaveText('0.70');
  await readouts(fig, { root: '0.900', path: 'abb', pia: '0.450', pib: '0.475' });
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [step, key, n] of [
    // 第 ① 步的 V₀ 不是备份出来的：只有代码一行
    [0, 'vi', 1],
    // 格子那一组 + 代码一行
    [1, 'vi', 2],
    // 残差那一行读数 + 代码一行
    [2, 'res', 2],
    // 对 V₅ 贪心那一行读数 + 代码一行
    [3, 'greedy', 2],
    // 箭头那一组 + 策略那一行读数 + 代码一行
    [4, 'greedy', 3],
    // 8 个叶子 + 读数那一行 + 代码一行
    [5, 'leaf', 10],
    // 第 ⑥ 步还没倒推：只有代码一行
    [5, 'backup', 1],
    // 7 个内部节点 + 根的读数 + 代码一行
    [6, 'backup', 9],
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

test('pointing at a cell, an arrow, a readout, a leaf or an inner node lights the same key and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [step, target, key, n] of [
    [2, '.mdb__cell[data-s="5"] rect', 'vi', 2],
    [2, '.mdb__row[data-hl="res"]', 'res', 2],
    [4, '.mdb__arrow[data-a="3"]', 'greedy', 3],
    [5, '.mdb__node--leaf[data-p="abb"] rect', 'leaf', 10],
    [6, '.mdb__node[data-p="ab"] rect', 'backup', 9],
  ] as const) {
    await page.goto(URL);
    const fig = await stepTo(page, step, mobile);
    await point(fig.locator(target).first(), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the algorithm of the figure, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/mdp_bellman.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def policy_evaluation(P, r, pi, gamma):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「PPO 细节：clip、GAE 与 value model」那一页');
});

test('the goal keeps the success colour, the trap and negative bars the warning colours, and the policy and best path the accent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  let fig = await stepTo(page, 1);
  expect(await style(fig.locator('.mdb__cell--goal rect'), 'fill')).toBe(await tokenColor(page, '--ok-bg'));
  expect(await style(fig.locator('.mdb__cell--goal .mdb__tag').first(), 'fill')).toBe(await tokenColor(page, '--ok'));
  expect(await style(fig.locator('.mdb__cell--trap rect'), 'fill')).toBe(await tokenColor(page, '--warn-bg'));
  expect(await style(fig.locator('.mdb__cell--trap .mdb__tag').first(), 'fill')).toBe(await tokenColor(page, '--warn-text'));
  expect(await style(fig.locator('.mdb__bar--neg').first(), 'fill')).toBe(await tokenColor(page, '--warn'));
  expect(await style(fig.locator('.mdb__cell[data-s="2"] .mdb__bar'), 'fill')).toBe(accent);
  expect(await style(fig.locator('[data-v="res"]'), 'color')).toBe(accent);
  await page.goto(URL);
  fig = await stepTo(page, 4);
  expect(await style(fig.locator('.mdb__arrow').first(), 'fill')).toBe(accent);
  await page.goto(URL);
  fig = await stepTo(page, 6);
  expect(await style(fig.locator('.mdb__edge--best line').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.mdb__node--best rect').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.mdb__node:not(.mdb__node--best) rect').first(), 'stroke')).toBe(await tokenColor(page, '--viz-muted'));
});

test('the figure fits, and every label fits its cell, its node or the board at every step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await expectFiguresFit(page);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 7; i++) {
    await expect(fig.locator('.viz-stepper__count')).toHaveText(`${i + 1} / 7`);
    await expectLabelsFit(fig);
    if (i < 6) await press(next, mobile);
  }
  await expectFiguresFit(page);
});

test('the glossary sends MDP and RL here, also from the pages that already used RL', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['mdp', 'rl']) {
    await expect(page.locator(`#gl-${id}`), id).toHaveCount(1);
    await expect(page.locator(`#gl-${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  await expect(page.locator('#related a[href$="rl-basics/td-q-learning/"]')).toHaveCount(1);
  await page.goto('alignment-rl/rlvr/');
  await expect(page.locator('#gl-rl .gl-pop__link')).toHaveAttribute('href', /\/rl-basics\/mdp-bellman\/$/);
});

test('the rl-basics module lists mdp-bellman first, with code, and the home page links the module', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids[0]).toBe('mdp-bellman');
  await expect(page.locator('article[data-topic="mdp-bellman"]')).toContainText('6 道面试题 · 含手撕');
  await page.goto('./');
  await expect(page.locator('a[data-module="rl-basics"]')).toHaveAttribute('href', /rl-basics\/$/);
});
