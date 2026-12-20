import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/exploration-bandits/';
const TITLE = '「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  eps: 'return math.floor(rng() * len(N))',
  ucb: 'return argmax([s / n + c * math.sqrt(2 * math.log(t) / n)',
  ts: 'return argmax([beta_sample(rng, 1 + s, 1 + n - s)',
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
 * D43：按实际渲染的字宽量（viewBox 宽 320）。标题、刻度、图例和比例的数字不超出 viewBox；两个标题不相碰；
 * 横条左边的 μ 标签和左面板（到 x = 186，曲线末端的点半径 3）之间至少留 6；图例每行第一项的字和第二项的短线之间至少留 4。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    return [...root.querySelectorAll('.bdx__legend text, .bdx__title, .bdx__tick, .bdx__share')].map((t) => ({ label: t.textContent ?? '', x0: box(t).x, x1: box(t).x + box(t).width }));
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1);
    expect(x.x1, `"${x.label}" ends inside`).toBeLessThanOrEqual(319);
  }
  const titles = m.filter((x) => x.label.startsWith('累计 regret') || x.label.startsWith('拉各只手臂'));
  expect(titles).toHaveLength(2);
  expect(titles[0].x1, 'the two titles do not touch').toBeLessThan(titles[1].x0 - 4);
  for (const x of m.filter((x) => x.label.startsWith('μ = '))) expect(x.x0, x.label).toBeGreaterThanOrEqual(186 + 3 + 6);
  const keys = await fig.locator('.bdx__legend line').evaluateAll((ls) => ls.map((l) => Number(l.getAttribute('x1'))));
  expect(keys).toHaveLength(4);
  const first = m.find((x) => x.label === '当前设置')!;
  const ucb = m.find((x) => x.label === 'UCB，c = 1')!;
  expect(first.x1 + 4, 'legend row 1').toBeLessThanOrEqual(keys[1]);
  expect(ucb.x1 + 4, 'legend row 2').toBeLessThanOrEqual(keys[3]);
}

test('the explorer: Thompson sampling has the least regret, ε = 0 locks onto the first arm, and c trades exploration', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：UCB、ε = 0.1、c = 1、5000 步
  await expect(fig.locator('.bdx')).toHaveAttribute('data-strategy', 'ucb');
  await expect(v('regret')).toHaveText('122.9');
  await expect(v('eps')).toHaveText('222.7');
  await expect(v('ucb')).toHaveText('122.9');
  await expect(v('ts')).toHaveText('18.3');
  await expect(v('best')).toHaveText('92.3%');
  await expect(v('auer')).toHaveText('718.3');
  await expect(fig.locator('.bdx__row').first()).toContainText('当前（UCB，c = 1）前 5000 步的累计 regret');

  const strategy = await setSlider(fig, '策略', 0);
  await expect(strategy).toHaveAttribute('aria-valuetext', 'ε-greedy');
  await expect(fig.locator('.bdx')).toHaveAttribute('data-strategy', 'eps');
  await expect(v('regret')).toHaveText('222.7');
  await expect(v('best')).toHaveText('90.8%');
  const eps = await setSlider(fig, 'ε（只对 ε-greedy）', 0);
  await expect(eps).toHaveAttribute('aria-valuetext', '0');
  await expect(v('regret')).toHaveText('4000.0');
  await expect(v('best')).toHaveText('0.0%');
  await eps.press('ArrowRight');
  await expect(eps).toHaveAttribute('aria-valuetext', '0.05');
  await expect(v('regret')).toHaveText('165.1');

  await setSlider(fig, '策略', 2);
  await expect(v('regret')).toHaveText('18.3');
  await expect(v('best')).toHaveText('98.9%');
  const horizon = await setSlider(fig, '步数', 0);
  await expect(horizon).toHaveAttribute('aria-valuetext', '100');
  await expect(v('regret')).toHaveText('9.0');
  await expect(v('eps')).toHaveText('24.1');
  await expect(v('ucb')).toHaveText('20.5');
  await expect(v('best')).toHaveText('75.4%');
  await expect(v('auer')).toHaveText('392.3');

  await setSlider(fig, '步数', 5);
  await setSlider(fig, '策略', 1);
  const c = await setSlider(fig, 'c（只对 UCB）', 5);
  await expect(c).toHaveAttribute('aria-valuetext', '0.5');
  await expect(v('regret')).toHaveText('35.8');
  await setSlider(fig, 'c（只对 UCB）', 0);
  await expect(v('regret')).toHaveText('123.3');
  await setSlider(fig, 'c（只对 UCB）', 20);
  await expect(v('regret')).toHaveText('356.6');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its curves, the bars and the readouts of that strategy', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [s, key, n] of [
    // 默认 UCB：参照的 UCB 曲线、当前的曲线、横条、第一行和 UCB 参照那一行，加代码一行
    [1, 'ucb', 6],
    // ε-greedy 的参照曲线和它那一行读数，加代码一行
    [1, 'eps', 3],
    [1, 'ts', 3],
    // 切到 Thompson sampling：参照、当前的曲线、横条、第一行和参照那一行，加代码一行
    [2, 'ts', 6],
    [2, 'ucb', 3],
  ] as const) {
    const fig = await open(page);
    await setSlider(fig, '策略', s);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), `${s} ${key}`).toHaveCount(n);
  }
});

test('pointing at a bar or a readout row lights the same key and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key, n] of [
    ['.bdx__row[data-hl="ts"]', 'ts', 3],
    ['.bdx__bars [data-arm="4"] rect', 'ucb', 6],
    ['.bdx__row[data-hl="eps"]', 'eps', 3],
  ] as const) {
    const fig = await open(page);
    await point(fig.locator(target).first(), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/exploration_bandits.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def epsilon_greedy(N, S, eps, rng):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页');
  await expect(page.locator('.article')).toContainText('「MDP、回报与 Bellman 方程」那一页');
});

test('the current curve and the best bar keep the accent colour and the references the secondary text colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const text2 = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.bdx__sel .bdx__curve'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.bdx__bar--best'), 'fill')).toBe(accent);
  for (const key of ['eps', 'ucb', 'ts']) expect(await style(fig.locator(`.bdx__ref--${key} .bdx__curve`), 'stroke'), key).toBe(text2);
  expect(await style(fig.locator('[data-v="regret"]'), 'color')).toBe(accent);
});

test('the explorer, its legend and its labels fit on desktop and mobile', async ({ page }) => {
  const fig = await open(page);
  await expect(fig.locator('.bdx__legend text')).toHaveText(['当前设置', 'ε-greedy，ε = 0.1', 'UCB，c = 1', 'Thompson sampling']);
  await expect(fig.getByRole('slider')).toHaveCount(4);
  await expectLabelsFit(fig);
  await setSlider(fig, '策略', 2);
  await setSlider(fig, '步数', 0);
  await expectLabelsFit(fig);
  await setSlider(fig, '策略', 0);
  await setSlider(fig, 'ε（只对 ε-greedy）', 0);
  await expectLabelsFit(fig);
  // 策略滑块右边的「ε-greedy」在一行里（不在连字符处折行）
  const value = fig.locator('.viz-slider__value').first();
  await expect(value).toHaveText('ε-greedy');
  const lines = await value.evaluate((e) => e.getBoundingClientRect().height / parseFloat(getComputedStyle(e).fontSize));
  expect(lines, 'one line').toBeLessThan(2);
  await expectFiguresFit(page);
});

test('the glossary sends UCB here; mdp-bellman, bon-beam-mcts, rl-reasoning-boundary, maxent-rl and mid-training-for-rl point here and are related both ways', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-ucb')).toHaveCount(1);
  await expect(page.locator('#gl-ucb .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['rl-basics/mdp-bellman', 'reasoning/bon-beam-mcts', 'reasoning/rl-reasoning-boundary', 'rl-basics/maxent-rl', 'pretraining/mid-training-for-rl'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
  for (const other of others) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
    await expect(page.locator('#related a[href$="rl-basics/exploration-bandits/"]'), other).toHaveCount(1);
  }
  await page.goto('reasoning/bon-beam-mcts/');
  await expect(page.locator('#gl-ucb .gl-pop__link')).toHaveAttribute('href', /\/rl-basics\/exploration-bandits\/$/);
});

test('the rl-basics module lists exploration-bandits third, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 3)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits']);
  await expect(page.locator('article[data-topic="exploration-bandits"]')).toContainText('5 道面试题 · 含手撕');
});
