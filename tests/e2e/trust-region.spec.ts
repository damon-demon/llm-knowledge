import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/trust-region/';
const TITLE = '「TRPO、自然梯度与 PPO 的由来」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  kl: 'return float(w @ np.sum(p_old * np.log(p_old / p_new), axis=1))',
  surr: 'return float(np.sum(d[:, None] * p_new * A))',
  step: 'eta = np.sqrt(2 * max_kl / (x @ Fvp(x)))',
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
 * D43：按实际渲染的字宽量（viewBox 宽 320）。标题、刻度、柱上柱下的字、状态名和图例不超出 viewBox；
 * 同一组里两根柱下面的字互不相碰；图例同一行的第一项和第二项的线之间至少留 4。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    return [...root.querySelectorAll('.trx__legend text, .trx__title, .trx__tick, .trx__prob, .trx__state')].map((t) => ({ label: t.textContent ?? '', x0: box(t).x, x1: box(t).x + box(t).width }));
  });
  expect(m.length).toBeGreaterThan(25);
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1.5);
    expect(x.x1, `"${x.label}" ends inside`).toBeLessThanOrEqual(318.5);
  }
  for (const [a, b] of [
    ['去 s₁', '去 s₂'],
    ['r = 2', 'r = 0'],
  ]) {
    const l = m.filter((x) => x.label === a).at(-1)!;
    const r = m.filter((x) => x.label === b).at(-1)!;
    expect(l.x1, `${a} and ${b} do not touch`).toBeLessThan(r.x0 - 2);
  }
  const ones = m.filter((x) => x.label === 'r = 1' || x.label === 'r = 0').slice(0, 2);
  expect(ones[0].x1, 'the two labels under s₁ do not touch').toBeLessThan(ones[1].x0 - 2);
  const keys = await fig.locator('.trx__legend line').evaluateAll((ls) => ls.map((l) => Number(l.getAttribute('x1'))));
  expect(keys).toHaveLength(4);
  for (const label of ['真实提升', 'TRPO 的下界']) {
    const x = m.find((t) => t.label === label)!;
    expect(x.x1 + 4, label).toBeLessThanOrEqual(keys[1]);
  }
}

test('the explorer: the surrogate overestimates large steps, the TRPO bound is far below, and the clip surrogate goes flat', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：自然梯度、η = 0.5
  await expect(fig.locator('.trx')).toHaveAttribute('data-dir', 'natural');
  await expect(fig.locator('.trx')).toHaveAttribute('data-eta', '0.50');
  await expect(v('klmean')).toHaveText('0.1563');
  await expect(v('klmax')).toHaveText('0.8192');
  await expect(v('gain')).toHaveText('0.290');
  await expect(v('surr')).toHaveText('0.338');
  await expect(v('over')).toHaveText('0.048');
  await expect(v('bound')).toHaveText('−10.148');
  await expect(fig.locator('.trx__row[data-hl="bound"]')).toContainText('（C = 12.8，低于纵轴的下限）');
  await expect(v('clip')).toHaveText('0.060');
  await expect(v('etad')).toHaveText('0.134');
  await expect(v('gaind')).toHaveText('0.082');
  await expect(v('boundd')).toHaveText('−0.557');
  await expect(fig.locator('.trx__prob')).toContainText(['0.59', '0.41', '0.97', '0.03', '0.80', '0.20']);

  const eta = await setSlider(fig, '步长 η', 1);
  await expect(eta).toHaveAttribute('aria-valuetext', '0.05');
  await expect(v('gain')).toHaveText('0.029');
  await expect(v('clip')).toHaveText('0.026');
  await expect(v('bound')).toHaveText('−0.053');
  await expect(fig.locator('.trx__row[data-hl="bound"]')).not.toContainText('低于纵轴的下限');
  await expect(v('klmean')).toHaveText('0.0013');
  await eta.press('End');
  await expect(eta).toHaveAttribute('aria-valuetext', '2.00');
  await expect(v('gain')).toHaveText('0.276');
  await expect(v('surr')).toHaveText('0.499');
  await expect(v('over')).toHaveText('0.224');
  await expect(v('clip')).toHaveText('0.064');
  await expect(v('klmax')).toHaveText('7.1956');

  const dir = fig.getByRole('slider', { name: '方向', exact: true });
  await dir.focus();
  await dir.press('Home');
  await expect(dir).toHaveAttribute('aria-valuetext', '普通梯度');
  await expect(fig.locator('.trx')).toHaveAttribute('data-dir', 'vanilla');
  await expect(v('gain')).toHaveText('0.170');
  await expect(v('surr')).toHaveText('0.533');
  await expect(v('etad')).toHaveText('0.141');
  await expect(v('gaind')).toHaveText('0.051');
  await expect(v('boundd')).toHaveText('−0.112');
  await setSlider(fig, '步长 η', 10);
  await expect(v('gain')).toHaveText('0.149');
  await expect(v('surr')).toHaveText('0.220');
  await expect(v('klmean')).toHaveText('0.1270');
  await expect(fig.locator('.trx__prob')).toContainText(['0.75', '0.25', '0.93', '0.07', '0.50', '0.50']);
  await eta.press('Home');
  await expect(v('gain')).toHaveText('0.000');
  await expect(v('bound')).toHaveText('0.000');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  // kl 只有读数一行；surr 是曲线一组加读数一行；step 是短竖线一组加读数一行；再加代码一行
  for (const [key, n] of [
    ['kl', 2],
    ['surr', 3],
    ['step', 3],
  ] as const) {
    await open(page);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('pointing at a curve, the δ mark or a readout row lights the same key, and its line of code if it has one', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key] of [
    ['.trx__surr .trx__dot', 'surr'],
    ['.trx__step text', 'step'],
    ['.trx__row[data-hl="kl"]', 'kl'],
  ] as const) {
    const fig = await open(page);
    await point(fig.locator(target), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(key === 'kl' ? 2 : 3);
  }
  {
    // 普通梯度的方向时下界曲线经过 δ 的短竖线，短竖线要画在曲线的命中描边之上（D127）
    const fig = await open(page);
    const dir = fig.getByRole('slider', { name: '方向', exact: true });
    await dir.focus();
    await dir.press('Home');
    await expect(fig.locator('.trx')).toHaveAttribute('data-dir', 'vanilla');
    // 竖线的包围盒宽 0，Playwright 认为它不可见，所以直接指向它的中点
    const box = await fig.locator('.trx__step .trx__delta').boundingBox();
    if (!box) throw new Error('no δ mark');
    const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
    if (mobile) await page.touchscreen.tap(x, y);
    else await page.mouse.move(x, y);
    await expect(lit, 'vanilla δ mark').toContainText(LINES.step);
    await expect(page.locator('[data-hl-on]'), 'vanilla δ mark').toHaveCount(3);
  }
  for (const [target, key] of [
    ['.trx__gain .trx__dot', 'gain'],
    ['.trx__clip .trx__ring', 'clip'],
  ] as const) {
    const fig = await open(page);
    await point(fig.locator(target), mobile);
    await expect(page.locator(`[data-hl="${key}"][data-hl-on]`), key).toHaveCount(2);
    await expect(lit, key).toHaveCount(0);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/trust_region.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def softmax_fisher(pi):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="计算"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「PPO 细节：clip、GAE 与 value model」那一页');
  await expect(page.locator('.article')).toContainText('「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页');
});

test('the accent curves stay accent and the grey ones stay grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const grey = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.trx__curve--gain'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.trx__curve--surr'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.trx__bar').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('.trx__curve--bound'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('.trx__curve--clip'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('[data-v="gain"]'), 'color')).toBe(accent);
});

test('the figure fits, and every label fits the board, at both ends of the step and in both directions', async ({ page }) => {
  const fig = await open(page);
  await expectFiguresFit(page);
  await expectLabelsFit(fig);
  const eta = await setSlider(fig, '步长 η', 0);
  await expectLabelsFit(fig);
  await eta.press('End');
  await expectLabelsFit(fig);
  const dir = fig.getByRole('slider', { name: '方向', exact: true });
  await dir.focus();
  await dir.press('Home');
  await expectLabelsFit(fig);
  await eta.focus();
  await eta.press('Home');
  await expectLabelsFit(fig);
  await expectFiguresFit(page);
});

test('the glossary sends TRPO here; five pages point here, and policy-gradient, importance-sampling, entropy-collapse and maxent-rl are related both ways', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  await expect(page.locator('#gl-trpo')).toHaveCount(1);
  await expect(page.locator('#gl-trpo .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['rl-basics/policy-gradient', 'rl-basics/importance-sampling', 'alignment-rl/entropy-collapse', 'rl-basics/maxent-rl'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
  for (const other of others) {
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="rl-basics/trust-region/"]'), other).toHaveCount(1);
  }
  for (const other of ['alignment-rl/entropy-collapse', 'alignment-rl/ppo-clip-gae', 'rl-basics/policy-gradient', 'rl-basics/importance-sampling', 'rl-basics/maxent-rl']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
  }
  await page.goto('alignment-rl/ppo-clip-gae/');
  await expect(page.locator('#gl-trpo .gl-pop__link')).toHaveAttribute('href', /\/rl-basics\/trust-region\/$/);
});

test('the rl-basics module lists trust-region ninth, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 9)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage', 'actor-critic', 'importance-sampling', 'on-off-policy', 'trust-region']);
  await expect(page.locator('article[data-topic="trust-region"]')).toContainText('5 道面试题 · 含手撕');
});
