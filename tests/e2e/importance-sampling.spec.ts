import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/importance-sampling/';
const TITLE = '「重要性采样：无偏、方差与截断」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  chi2: 'return np.sum(pi**2 / mu) - 1',
  ord: 'return np.mean(rho * f)',
  wis: 'return np.sum(rho * f) / np.sum(rho)',
  trunc: 'return np.minimum(rho, C)',
  prod: 'return np.cumprod(rhos, axis=1)',
  ess: 'return np.sum(w) ** 2 / np.sum(w**2)',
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
 * D43：按实际渲染的字宽量（viewBox 宽 320）。标题、刻度、柱下的字和图例不超出 viewBox；下面两张图的标题不相碰；
 * 柱下的三段字互不相碰；图例同一行两项之间至少留 4。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    return [...root.querySelectorAll('.isx__legend text, .isx__title, .isx__tick')].map((t) => ({ label: t.textContent ?? '', x0: box(t).x, x1: box(t).x + box(t).width, y: box(t).y }));
  });
  expect(m.length).toBeGreaterThan(20);
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1.5);
    expect(x.x1, `"${x.label}" ends inside`).toBeLessThanOrEqual(318.5);
  }
  const titles = m.filter((x) => x.label.startsWith('截到 C') || x.label === 'T 步连乘');
  expect(titles).toHaveLength(2);
  expect(titles[0].x1, 'the two titles do not touch').toBeLessThan(titles[1].x0 - 4);
  const bars = m.filter((x) => x.label.includes('ρ = '));
  expect(bars).toHaveLength(3);
  for (let i = 1; i < 3; i++) expect(bars[i - 1].x1, 'the bar labels do not touch').toBeLessThan(bars[i].x0 - 4);
  const keys = await fig.locator('.isx__legend line').evaluateAll((ls) => ls.map((l) => Number(l.getAttribute('x1'))));
  expect(keys).toHaveLength(7);
  for (const label of ['均方误差', '偏差平方']) {
    const x = m.find((t) => t.label === label)!;
    expect(x.x1 + 4, label).toBeLessThanOrEqual(keys[1]);
  }
  for (const label of ['方差', '不截断', '加权（自归一化）']) {
    const x = m.find((t) => t.label === label)!;
    expect(x.x1 + 4, label).toBeLessThanOrEqual(keys[5]);
  }
}

test('the explorer: ordinary importance sampling stays unbiased, truncation trades bias for variance, and the product of T ratios blows up', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：s = 0.5、C = 1.2
  await expect(fig.locator('.isx')).toHaveAttribute('data-s', '0.50');
  await expect(fig.locator('.isx')).toHaveAttribute('data-c', '1.20');
  await expect(v('chi2')).toHaveText('0.2333');
  await expect(v('ordmean')).toHaveText('0.600');
  await expect(v('ordvar')).toHaveText('0.540');
  await expect(v('wmean')).toHaveText('0.583');
  await expect(v('wmse')).toHaveText('0.0286');
  await expect(v('tmean')).toHaveText('0.480');
  await expect(v('bias')).toHaveText('−0.120');
  await expect(v('mse')).toHaveText('0.0490');
  await expect(v('prod')).toHaveText('1.2×10⁹¹');
  await expect(fig.locator('.isx__row[data-hl="prod"]')).toContainText('（超出纵轴，压在顶上）');
  await expect(v('half')).toHaveText('T = 3.3 时降到一半');

  const C = await setSlider(fig, '截断阈值 C', 6);
  await expect(C).toHaveAttribute('aria-valuetext', '1.30');
  await expect(v('mse')).toHaveText('0.0470');
  await C.press('End');
  await expect(C).toHaveAttribute('aria-valuetext', '3.00');
  await expect(v('tmean')).toHaveText('0.600');
  await expect(v('mse')).toHaveText('0.0540');

  const s = await setSlider(fig, '行为策略的偏移 s', 4);
  await expect(s).toHaveAttribute('aria-valuetext', '0.05');
  await expect(v('chi2')).toHaveText('0.0040');
  await expect(v('prod')).toHaveText('54.4');
  await expect(v('ess')).toHaveText('1.8%');
  await expect(v('half')).toHaveText('T = 172.6 时降到一半');
  await expect(fig.locator('.isx__read')).not.toContainText('压在');
  await s.press('Home');
  await expect(v('chi2')).toHaveText('0.0000');
  await expect(v('ordvar')).toHaveText('0.240');
  await expect(v('ess')).toHaveText('100.0%');
  await expect(v('half')).toHaveText('不会下降');
  await s.press('End');
  await expect(s).toHaveAttribute('aria-valuetext', '1.00');
  await expect(v('chi2')).toHaveText('1.1200');
  await expect(v('ordmean')).toHaveText('0.600');
  await expect(v('ordvar')).toHaveText('1.440');
  await expect(v('prod')).toHaveText('2.2×10³²⁶');
  await expect(v('half')).toHaveText('第 1 步就不到一半');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const key of ['chi2', 'ord', 'wis', 'trunc', 'prod', 'ess'] as const) {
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

test('pointing at a bar, a point or a readout row lights the same key and its line of code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key] of [
    ['.isx__mu', 'chi2'],
    ['.isx__trunc .isx__dot', 'trunc'],
    ['.isx__row[data-hl="wis"]', 'wis'],
    ['.isx__row[data-hl="ess"]', 'ess'],
  ] as const) {
    const fig = await open(page);
    await point(fig.locator(target).last(), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/importance_sampling.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def chi2(pi, mu):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(6);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「训推不一致与修正」那一页');
});

test('the accent curves stay accent and the grey ones stay grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const grey = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.isx__curve--mse'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.isx__curve--prod'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.isx__ref--wis'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.isx__mu').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('.isx__curve--ess'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('.isx__curve--var'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('.isx__ord .isx__ref'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('[data-v="mse"]'), 'color')).toBe(accent);
});

test('the figure fits, and every label fits the board, at both ends of both sliders', async ({ page }) => {
  const fig = await open(page);
  await expectFiguresFit(page);
  await expectLabelsFit(fig);
  await setSlider(fig, '行为策略的偏移 s', 0);
  await setSlider(fig, '截断阈值 C', 0);
  await expectLabelsFit(fig);
  await fig.getByRole('slider', { name: '行为策略的偏移 s', exact: true }).press('End');
  await fig.getByRole('slider', { name: '截断阈值 C', exact: true }).press('End');
  await expectLabelsFit(fig);
  await expectFiguresFit(page);
});

test('eight pages point here, and td-q-learning, kl-estimators, on-off-policy and trust-region are related both ways', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const others = ['rl-basics/td-q-learning', 'alignment-rl/kl-estimators', 'rl-basics/on-off-policy', 'rl-basics/trust-region'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
  for (const other of others) {
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="rl-basics/importance-sampling/"]'), other).toHaveCount(1);
  }
  for (const other of ['alignment-rl/train-inference-mismatch', 'alignment-rl/kl-estimators', 'alignment-rl/grpo-variants', 'rl-basics/td-q-learning', 'rl-basics/policy-gradient', 'rl-basics/baseline-advantage', 'rl-basics/on-off-policy', 'rl-basics/trust-region']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
  }
});

test('the rl-basics module lists importance-sampling seventh, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 7)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage', 'actor-critic', 'importance-sampling']);
  await expect(page.locator('article[data-topic="importance-sampling"]')).toContainText('5 道面试题 · 含手撕');
});
