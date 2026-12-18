import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/td-q-learning/';
const TITLE = '「TD 学习、Q-learning 与 DQN」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  mc: 'delta[s] += eta * (G - V[s])',
  td: 'V[s] += eta * (r + V[s2] - V[s])',
  trace: 'e[s] += 1',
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
 * D43：按实际渲染的字宽量（viewBox 宽 320）。图例和两个标题不超出 viewBox；
 * 左边的纵轴刻度在 x = 25 右对齐，不碰左边缘；右边的纵轴刻度在 x = 178 右对齐，不伸进左面板（A 到 E 最右的 E 在 x = 130）。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    return [...root.querySelectorAll('.rwx__legend text, .rwx__title, .rwx__tick')].map((t) => ({ label: t.textContent, x0: box(t).x, x1: box(t).x + box(t).width }));
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1);
    expect(x.x1, `"${x.label}" ends inside`).toBeLessThanOrEqual(319);
  }
  const titles = m.filter((x) => x.label?.includes('第 1 次运行') || x.label?.includes('RMS'));
  expect(titles[0].x1, 'the two titles do not touch').toBeLessThan(titles[1].x0 - 4);
  // 图例：每段字和下一段的短线之间至少留 4
  const keys = await fig.locator('.rwx__legend line').evaluateAll((ls) => ls.map((l) => Number(l.getAttribute('x1'))));
  const texts = m.filter((x) => ['当前设置', '蒙特卡洛', 'TD(0)，'].some((t) => x.label?.startsWith(t)));
  expect(keys).toHaveLength(3);
  for (let i = 0; i + 1 < keys.length; i++) expect(texts[i].x1 + 4, `legend ${i}`).toBeLessThanOrEqual(keys[i + 1]);
}

test('the explorer: TD(0) beats Monte Carlo at 100 episodes, a large Monte Carlo step stalls, and TD(λ) at λ = 0 is TD(0)', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：TD(0)、η = 0.1、λ = 0.8、第 100 回合
  await expect(fig.locator('.rwx')).toHaveAttribute('data-method', 'td');
  await expect(v('rms')).toHaveText('0.054');
  await expect(v('mc')).toHaveText('0.081');
  await expect(v('td')).toHaveText('0.054');
  await expect(v('est')).toHaveText('0.19 0.39 0.54 0.68 0.85');
  await expect(fig.locator('.rwx__row').first()).toContainText('当前（TD(0)，η = 0.1）第 100 回合后的 RMS 误差');

  const method = await setSlider(fig, '做法', 0);
  await expect(method).toHaveAttribute('aria-valuetext', '蒙特卡洛');
  await expect(fig.locator('.rwx')).toHaveAttribute('data-method', 'mc');
  await expect(v('rms')).toHaveText('0.197');
  await setSlider(fig, '步长 η', 1);
  await expect(v('rms')).toHaveText('0.081');

  await setSlider(fig, '做法', 2);
  await setSlider(fig, '步长 η', 4);
  await expect(v('rms')).toHaveText('0.094');
  await expect(fig.locator('.rwx__row').first()).toContainText('TD(λ)，η = 0.1，λ = 0.8');
  const lam = await setSlider(fig, 'λ（只对 TD(λ)）', 0);
  await expect(lam).toHaveAttribute('aria-valuetext', '0.0');
  await expect(v('rms')).toHaveText('0.054');

  const n = await setSlider(fig, '回合', 0);
  await expect(n).toHaveAttribute('aria-valuetext', '0');
  await expect(v('rms')).toHaveText('0.236');
  await expect(v('est')).toHaveText('0.50 0.50 0.50 0.50 0.50');
  await n.press('ArrowRight');
  await expect(v('est')).toHaveText('0.50 0.50 0.50 0.50 0.55');
  await setSlider(fig, '回合', 10);
  await expect(v('mc')).toHaveText('0.196');
  await expect(v('td')).toHaveText('0.128');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its curves, the estimates and the readouts of that method', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [m, key, n] of [
    // 默认 TD(0)：参照的 TD(0) 曲线、当前的曲线、左边的估计、第一行和 TD(0) 参照那一行，加代码一行
    [1, 'td', 6],
    // 蒙特卡洛的参照曲线和它那一行读数，加代码一行
    [1, 'mc', 3],
    // 当前不是 TD(λ)：只有代码一行
    [1, 'trace', 1],
    // 切到 TD(λ)：当前的曲线、左边的估计和第一行，加代码一行
    [2, 'trace', 4],
    // 切到蒙特卡洛：参照、当前的曲线、估计、第一行和参照那一行，加代码一行
    [0, 'mc', 6],
  ] as const) {
    const fig = await open(page);
    await setSlider(fig, '做法', m);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), `${m} ${key}`).toHaveCount(n);
  }
});

test('pointing at a dot or a readout row lights the same key and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key, n] of [
    ['.rwx__row[data-hl="mc"]', 'mc', 3],
    ['.rwx__est .rwx__dot[data-s="E"]', 'td', 6],
    ['.rwx__row[data-hl="td"]', 'td', 6],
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
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/td_q_learning.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def mc_episode(V, states, rewards, eta):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「PPO 细节：clip、GAE 与 value model」那一页');
});

test('the current curve and the estimates keep the accent colour and the references the secondary text colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const text2 = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.rwx__sel .rwx__curve'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.rwx__est .rwx__dot').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('.rwx__ref--mc .rwx__curve'), 'stroke')).toBe(text2);
  expect(await style(fig.locator('.rwx__ref--td .rwx__curve'), 'stroke')).toBe(text2);
  expect(await style(fig.locator('.rwx__true'), 'stroke')).toBe(text2);
  expect(await style(fig.locator('[data-v="rms"]'), 'color')).toBe(accent);
});

test('the explorer, its legend and its labels fit on desktop and mobile', async ({ page }) => {
  const fig = await open(page);
  await expect(fig.locator('.rwx__legend text')).toHaveText(['当前设置', '蒙特卡洛，η = 0.02', 'TD(0)，η = 0.1']);
  await expect(fig.getByRole('slider')).toHaveCount(4);
  await expectLabelsFit(fig);
  await setSlider(fig, '做法', 2);
  await setSlider(fig, '回合', 37);
  await expectLabelsFit(fig);
  await expectFiguresFit(page);
});

test('the glossary sends TD, DQN and SARSA here; ppo-clip-gae and mdp-bellman point here, mdp-bellman is related both ways, and actor-critic, importance-sampling and on-off-policy are related', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['td', 'dqn', 'sarsa']) {
    await expect(page.locator(`#gl-${id}`), id).toHaveCount(1);
    await expect(page.locator(`#gl-${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  await expect(page.locator('#related a')).toHaveCount(4);
  await expect(page.locator('#related a[href$="rl-basics/on-off-policy/"]')).toHaveCount(1);
  await expect(page.locator('#related a[href$="rl-basics/actor-critic/"]')).toHaveCount(1);
  await expect(page.locator('#related a[href$="rl-basics/importance-sampling/"]')).toHaveCount(1);
  await expect(page.locator('#related a[href$="rl-basics/mdp-bellman/"]')).toHaveCount(1);
  await page.goto('alignment-rl/ppo-clip-gae/');
  await expect(page.locator('.article')).toContainText(TITLE);
  await expect(page.locator('#gl-td .gl-pop__link')).toHaveAttribute('href', /\/rl-basics\/td-q-learning\/$/);
  await page.goto('rl-basics/mdp-bellman/');
  await expect(page.locator('.article')).toContainText(TITLE);
  await expect(page.locator('#related a[href$="rl-basics/td-q-learning/"]')).toHaveCount(1);
});

test('the rl-basics module lists td-q-learning second, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 2)).toEqual(['mdp-bellman', 'td-q-learning']);
  await expect(page.locator('article[data-topic="td-q-learning"]')).toContainText('6 道面试题 · 含手撕');
});
