import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/actor-critic/';
const TITLE = '「Actor-critic：critic、TD 误差与 n 步回报」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  td: 'return rewards + gamma * values[1:] - values[:-1]',
  nstep: 'ret = sum(gamma**i * rewards[t + i] for i in range(k)) + gamma**k * values[t + k]',
  bias: 'bias = mean - chain_value(0, T)',
  var: 'var = probs @ (vals - mean) ** 2',
} as const;
const OFFSET = 'critic 的系统偏差 Δ';
const SIGMA = 'critic 的噪声 σ';
const N = '步数 n';

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

/**
 * D43：按实际渲染的字宽量（viewBox 宽 320）。链上的字、critic 的框、刻度、「最小」和图例不超出 viewBox；
 * 图例每一项的字和下一项的短线之间至少留 4；横轴下的「TD 目标」和「蒙特卡洛」不相碰。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    return [...root.querySelectorAll('.acx__legend text, .acx__tick, .acx__lab, .acx__clab, .acx__slab')].map((t) => ({ label: t.textContent ?? '', x0: box(t).x, x1: box(t).x + box(t).width }));
  });
  expect(m.length).toBeGreaterThan(25);
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1.5);
    expect(x.x1, `"${x.label}" ends inside`).toBeLessThanOrEqual(318.5);
  }
  const keys = await fig.locator('.acx__legend line').evaluateAll((ls) => ls.map((l) => Number(l.getAttribute('x1'))));
  expect(keys).toHaveLength(3);
  for (const [i, label] of ['偏差平方', '方差'].entries()) {
    const x = m.find((t) => t.label === label)!;
    expect(x.x1 + 4, label).toBeLessThanOrEqual(keys[i + 1]);
  }
  const td = m.find((t) => t.label === 'TD 目标')!;
  const mc = m.find((t) => t.label === '蒙特卡洛')!;
  expect(td.x1, 'the two axis notes do not touch').toBeLessThan(mc.x0 - 4);
}

test('the explorer: the best n is 4 for a critic off by 1, moves to 7 for a bad critic and to 1 for an exact one', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const box = fig.locator('.acx');
  // 初始：Δ = 1、σ = 1、n = 4
  await expect(box).toHaveAttribute('data-offset', '1.0');
  await expect(box).toHaveAttribute('data-sigma', '1.0');
  await expect(box).toHaveAttribute('data-n', '4');
  await expect(v('mean')).toHaveText('4.500');
  await expect(v('mse')).toHaveText('1.500');
  await expect(v('bias')).toHaveText('0.500');
  await expect(v('bias2')).toHaveText('0.250');
  await expect(v('var')).toHaveText('1.250');
  await expect(v('mse1')).toHaveText('1.781');
  await expect(v('mse8')).toHaveText('2.000');
  await expect(v('best')).toHaveText('4');
  await expect(v('bestmse')).toHaveText('1.500');
  await expect(fig.locator('.acx__clab')).toHaveText('V̂(s₄)');
  await expect(fig.locator('.acx__edge--on')).toHaveCount(4);

  const n = fig.getByRole('slider', { name: N, exact: true });
  await n.focus();
  await n.press('End');
  await expect(n).toHaveAttribute('aria-valuetext', '8');
  await expect(v('mse')).toHaveText('2.000');
  await expect(v('bias')).toHaveText('0.000');
  await expect(fig.locator('.acx__clab')).toHaveText('终点');
  await expect(fig.locator('.acx__edge--on')).toHaveCount(8);
  await n.press('Home');
  await expect(v('mse')).toHaveText('1.781');
  await expect(v('mean')).toHaveText('4.875');

  for (const name of [OFFSET, SIGMA]) {
    const s = fig.getByRole('slider', { name, exact: true });
    await s.focus();
    await s.press('End');
    await expect(s).toHaveAttribute('aria-valuetext', '2.0');
  }
  await expect(box).toHaveAttribute('data-ymax', '8');
  await expect(v('best')).toHaveText('7');
  await expect(v('bestmse')).toHaveText('1.875');
  await expect(v('mse1')).toHaveText('6.375');
  await expect(v('mse8')).toHaveText('2.000');

  for (const name of [OFFSET, SIGMA]) await fig.getByRole('slider', { name, exact: true }).press('Home');
  await expect(box).toHaveAttribute('data-ymax', '2');
  await expect(v('best')).toHaveText('1');
  await expect(v('bestmse')).toHaveText('0.250');
  await expect(v('bias')).toHaveText('0.000');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const key of ['td', 'nstep', 'bias', 'var'] as const) {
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

test('pointing at the chain, a point or a readout row lights the same key and its line of code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key] of [
    ['.acx__clab', 'nstep'],
    ['.acx__td circle', 'td'],
    ['.acx__row[data-hl="bias"]', 'bias'],
    ['.acx__row[data-hl="var"]', 'var'],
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
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/actor_critic.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def td_errors(rewards, values, gamma):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 和注释
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「baseline、优势与方差缩减」那一页');
  await expect(page.locator('.article')).toContainText('「PPO 细节：clip、GAE 与 value model」那一页');
});

test('the mean squared error keeps the accent colour and the bias and variance stay grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const grey = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.acx__mse'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.acx__edge--on').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.acx__critic'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.acx__bias .acx__curve'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('.acx__var .acx__curve'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('[data-v="mse"]'), 'color')).toBe(accent);
});

test('the figure fits, and every label fits the board, at both ends of the sliders', async ({ page }) => {
  const fig = await open(page);
  await expectFiguresFit(page);
  await expectLabelsFit(fig);
  for (const key of ['Home', 'End']) {
    for (const name of [OFFSET, SIGMA, N]) {
      const s = fig.getByRole('slider', { name, exact: true });
      await s.focus();
      await s.press(key);
    }
    await expectLabelsFit(fig);
  }
  await expectFiguresFit(page);
});

test('ppo-clip-gae, mdp-bellman, td-q-learning and baseline-advantage point here, and four pages are related both ways', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const others = ['rl-basics/policy-gradient', 'rl-basics/baseline-advantage', 'rl-basics/td-q-learning', 'alignment-rl/ppo-clip-gae'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
  for (const other of others) {
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="rl-basics/actor-critic/"]'), other).toHaveCount(1);
  }
  for (const other of ['alignment-rl/ppo-clip-gae', 'rl-basics/mdp-bellman', 'rl-basics/td-q-learning', 'rl-basics/baseline-advantage']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
  }
});

test('the rl-basics module lists actor-critic sixth, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 6)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage', 'actor-critic']);
  await expect(page.locator('article[data-topic="actor-critic"]')).toContainText('5 道面试题 · 含手撕');
});
