import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/baseline-advantage/';
const TITLE = '「baseline、优势与方差缩减」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  var: 'var = sum(p * (e - mean) @ (e - mean) for p, e in zip(pi, est))',
  bstar: 'return (pi * n2) @ R / (pi @ n2)',
  loo: 'return r - (r.sum() - r) / (G - 1)',
  mean: 'return r - r.mean()',
} as const;

/** 把滑块挪到第 i 档：先 Home 到最小，再按 i 次右箭头 */
async function setSlider(fig: Locator, name: string, i: number) {
  const s = fig.getByRole('slider', { name, exact: true });
  await s.focus();
  await s.press('Home');
  for (let k = 0; k < i; k++) await s.press('ArrowRight');
  return s;
}

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

/**
 * D43：按实际渲染的字宽量（viewBox 宽 320）。标题、刻度、b* 的标签和图例不超出 viewBox；两个标题不相碰；
 * 图例每行第一项的字和第二项的短线之间至少留 4。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    return [...root.querySelectorAll('.blx__legend text, .blx__title, .blx__tick, .blx__lab')].map((t) => ({ label: t.textContent ?? '', x0: box(t).x, x1: box(t).x + box(t).width }));
  });
  expect(m.length).toBeGreaterThan(20);
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1);
    expect(x.x1, `"${x.label}" ends inside`).toBeLessThanOrEqual(319);
  }
  const titles = m.filter((x) => x.label.startsWith('单条回答') || x.label.startsWith('G 条回答'));
  expect(titles).toHaveLength(2);
  expect(titles[0].x1, 'the two titles do not touch').toBeLessThan(titles[1].x0 - 4);
  const keys = await fig.locator('.blx__legend line').evaluateAll((ls) => ls.map((l) => Number(l.getAttribute('x1'))));
  expect(keys).toHaveLength(4);
  for (const label of ['不减 baseline', '减去 E[R]（假设知道）']) {
    const x = m.find((t) => t.label === label)!;
    expect(x.x1 + 4, label).toBeLessThanOrEqual(keys[2]);
  }
}

test('the explorer: a constant baseline keeps the expectation, b* is not E[R], and the group mean is (G − 1)/G of leave-one-out', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：b = 0、G = 4
  await expect(fig.locator('.blx')).toHaveAttribute('data-b', '0.00');
  await expect(fig.locator('.blx')).toHaveAttribute('data-g', '4');
  await expect(v('var')).toHaveText('0.2430');
  await expect(v('mean')).toHaveText('(−0.12, −0.09, 0.14, 0.07)');
  await expect(v('bstar')).toHaveText('0.4143');
  await expect(v('vstar')).toHaveText('0.1229');
  await expect(v('ver')).toHaveText('0.1320');
  await expect(v('vnone')).toHaveText('0.2430');
  await expect(v('loomean')).toHaveText('(−0.12, −0.09, 0.14, 0.07)');
  await expect(v('loo')).toHaveText('0.1967');
  await expect(v('f')).toHaveText('3/4');
  await expect(v('meanv')).toHaveText('0.1106');

  const b = await setSlider(fig, '常数 baseline b', 0);
  await expect(b).toHaveAttribute('aria-valuetext', '−0.20');
  await expect(fig.locator('.blx')).toHaveAttribute('data-b', '−0.20');
  await expect(v('var')).toHaveText('0.3870');
  await expect(v('mean')).toHaveText('(−0.12, −0.09, 0.14, 0.07)');
  await setSlider(fig, '常数 baseline b', 25);
  await expect(b).toHaveAttribute('aria-valuetext', '0.30');
  await expect(v('var')).toHaveText('0.1320');
  await b.press('End');
  await expect(b).toHaveAttribute('aria-valuetext', '1.00');
  await expect(v('var')).toHaveText('0.3630');

  const G = await setSlider(fig, '组的大小 G', 0);
  await expect(G).toHaveAttribute('aria-valuetext', '2');
  await expect(v('loo')).toHaveText('0.3260');
  await expect(v('f')).toHaveText('1/2');
  await expect(v('meanv')).toHaveText('0.0815');
  await G.press('ArrowRight');
  await expect(v('loo')).toHaveText('0.2290');
  await G.press('End');
  await expect(G).toHaveAttribute('aria-valuetext', '8');
  await expect(v('loo')).toHaveText('0.1597');
  await expect(v('f')).toHaveText('7/8');
  await expect(v('meanv')).toHaveText('0.1223');
  await expect(v('loomean')).toHaveText('(−0.12, −0.09, 0.14, 0.07)');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its curve or point and its readout', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const key of ['var', 'bstar', 'loo', 'mean'] as const) {
    await open(page);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    // 图里的一组、读数一行、代码一行
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
  }
});

test('pointing at a point or a readout row lights the same key and its line of code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key] of [
    ['.blx__star circle', 'bstar'],
    ['.blx__grp--loo .blx__gdot', 'loo'],
    ['.blx__row[data-hl="mean"]', 'mean'],
    ['.blx__row[data-hl="var"]', 'var'],
  ] as const) {
    const fig = await open(page);
    await point(fig.locator(target).first(), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/baseline_advantage.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def score(pi, a):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「策略梯度定理与 REINFORCE」那一页');
});

test('leave-one-out and the group mean keep the accent colour and the references stay grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  expect(await style(fig.locator('.blx__grp--loo .blx__curve'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.blx__grp--mean .blx__curve'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.blx__var .blx__curve'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.blx__ref--er'), 'stroke')).toBe(await tokenColor(page, '--text-2'));
  expect(await style(fig.locator('.blx__ref--none'), 'stroke')).not.toBe(accent);
  expect(await style(fig.locator('[data-v="loo"]'), 'color')).toBe(accent);
});

test('the figure fits, and every label fits the board, at both ends of both sliders', async ({ page }) => {
  const fig = await open(page);
  await expectFiguresFit(page);
  await expectLabelsFit(fig);
  await setSlider(fig, '常数 baseline b', 0);
  await setSlider(fig, '组的大小 G', 0);
  await expectLabelsFit(fig);
  await fig.getByRole('slider', { name: '常数 baseline b', exact: true }).press('End');
  await fig.getByRole('slider', { name: '组的大小 G', exact: true }).press('End');
  await expectLabelsFit(fig);
  await expectFiguresFit(page);
});

test('grpo-variants, rlhf-rlaif and policy-gradient point here, and policy-gradient, actor-critic and rlhf-rlaif are related both ways', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const others = ['rl-basics/policy-gradient', 'rl-basics/actor-critic', 'alignment-rl/rlhf-rlaif'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
  for (const other of others) {
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="rl-basics/baseline-advantage/"]'), other).toHaveCount(1);
  }
  for (const other of ['alignment-rl/grpo-variants', 'alignment-rl/rlhf-rlaif', 'rl-basics/policy-gradient']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
  }
});

test('the rl-basics module lists baseline-advantage fifth, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 5)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage']);
  await expect(page.locator('article[data-topic="baseline-advantage"]')).toContainText('5 道面试题 · 含手撕');
});
