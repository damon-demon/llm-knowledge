import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/maxent-rl/';
const TITLE = '「熵正则、soft Bellman 与 KL 正则的最优策略」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  gibbs: 'z = np.log(pi_ref) + q / beta',
  soft: 'return m + beta * np.log(np.sum(pi_ref * np.exp((q - m[..., None]) / beta), axis=-1))',
  backup: 'return float(soft_value(v, np.full(len(v), 1 / len(v)), beta))',
  seq: 'out.update(sequence_probs(c, beta, prefix + t, p * q))',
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
 * D43：按实际渲染的字宽量（viewBox 是 320 × 184）。每个字都在 viewBox 里，留 1.5；
 * 同一行（基线相同）相邻的两个字之间至少留 2。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) =>
    [...root.querySelectorAll('svg text')].map((t) => {
      const b = (t as SVGGraphicsElement).getBBox();
      return { label: t.textContent ?? '', x0: b.x, x1: b.x + b.width, y0: b.y, y1: b.y + b.height };
    }),
  );
  expect(m.length).toBeGreaterThan(14);
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1.5);
    expect(x.x1, `"${x.label}" ends inside`).toBeLessThanOrEqual(318.5);
    expect(x.y0, `"${x.label}" starts below the top`).toBeGreaterThanOrEqual(1.5);
    expect(x.y1, `"${x.label}" ends above the bottom`).toBeLessThanOrEqual(182.5);
  }
  const rows = new Map<number, typeof m>();
  for (const x of m) rows.set(Math.round(x.y0), [...(rows.get(Math.round(x.y0)) ?? []), x]);
  for (const row of rows.values()) {
    row.sort((a, b) => a.x0 - b.x0);
    for (let i = 1; i < row.length; i++) expect(row[i - 1].x1, `"${row[i - 1].label}" and "${row[i].label}" do not touch`).toBeLessThan(row[i].x0 - 2);
  }
}

test('the explorer: π* moves from the reference to the best answer as β shrinks, and the tree backs up soft values', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：一步、β = 0.2
  await expect(fig.locator('.mex')).toHaveAttribute('data-tree', '0');
  await expect(fig.locator('.mex')).toHaveAttribute('data-beta', '0.2');
  await expect(v('er')).toHaveText('0.691');
  await expect(v('kl')).toHaveText('0.725');
  await expect(v('h')).toHaveText('1.350');
  await expect(v('v')).toHaveText('0.546');
  await expect(v('ident')).toHaveText('0.546');
  await expect(fig.locator('.mex__prob')).toHaveText(['0.19', '0.28', '0.39', '0.12', '0.01']);

  const beta = fig.getByRole('slider', { name: 'β', exact: true });
  await beta.focus();
  await beta.press('Home');
  await expect(beta).toHaveAttribute('aria-valuetext', '0.01');
  await expect(v('er')).toHaveText('1.000');
  await expect(v('kl')).toHaveText('3.912');
  await expect(v('v')).toHaveText('0.961');
  await beta.press('End');
  await expect(beta).toHaveAttribute('aria-valuetext', '100');
  await expect(v('kl')).toHaveText('0.000');
  await expect(v('v')).toHaveText('0.384');
  await expect(fig.locator('.mex__prob')).toHaveText(['0.02', '0.08', '0.30', '0.40', '0.20']);

  // 两步
  const tree = fig.getByRole('slider', { name: '例子', exact: true });
  await tree.focus();
  await tree.press('End');
  await expect(tree).toHaveAttribute('aria-valuetext', '两步');
  await expect(fig.locator('.mex')).toHaveAttribute('data-tree', '1');
  await expect(v('pa')).toHaveText('0.501');
  await setSlider(fig, 'β', 4);
  await expect(v('va')).toHaveText('0.756');
  await expect(v('vb')).toHaveText('0.863');
  await expect(v('v0')).toHaveText('0.816');
  await expect(v('pa')).toHaveText('0.370');
  await expect(v('seq')).toHaveText('0.23、0.14、0.63、0.00');
  await expect(v('ter')).toHaveText('0.908');
  await expect(fig.locator('.mex__row[data-hl="first"]')).toContainText('（V(s_b) 更大）');
  await setSlider(fig, 'β', 5);
  await expect(v('pa')).toHaveText('0.518');
  await expect(fig.locator('.mex__row[data-hl="first"]')).toContainText('（V(s_a) 更大）');
  await setSlider(fig, 'β', 6);
  await expect(v('va')).toHaveText('0.751');
  await expect(v('vb')).toHaveText('0.620');
  await expect(v('v0')).toHaveText('0.688');
  await expect(v('pa')).toHaveText('0.533');
  await expect(fig.locator('.mex__elabel')).toHaveText(['a 0.53', 'b 0.47', 'a 0.52', 'b 0.48', 'a 0.73', 'b 0.27']);
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  // gibbs 是一步的柱一组，soft 是一步的读数一行；backup、seq 在两步里是一组加读数一行；再加代码一行
  for (const [key, n, tree] of [
    ['gibbs', 2, false],
    ['soft', 2, false],
    ['backup', 3, true],
    ['seq', 3, true],
  ] as const) {
    const fig = await open(page);
    if (tree) await setSlider(fig, '例子', 1);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('pointing at a bar, a node, a leaf or a readout row lights the same key, and its line of code if it has one', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key, tree] of [
    ['.mex__gibbs .mex__pi >> nth=2', 'gibbs', false],
    ['.mex__row[data-hl="soft"]', 'soft', false],
    ['.mex__backup .mex__v >> nth=1', 'backup', true],
    ['.mex__seq .mex__tick >> nth=2', 'seq', true],
  ] as const) {
    const fig = await open(page);
    if (tree) await setSlider(fig, '例子', 1);
    await point(fig.locator(target), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(tree ? 3 : 2);
  }
  for (const [target, key, tree] of [
    ['.mex__row[data-hl="kl"]', 'kl', false],
    ['.mex__first .mex__elabel >> nth=1', 'first', true],
  ] as const) {
    const fig = await open(page);
    if (tree) await setSlider(fig, '例子', 1);
    await point(fig.locator(target), mobile);
    await expect(page.locator(`[data-hl="${key}"][data-hl-on]`), key).toHaveCount(tree ? 2 : 1);
    await expect(lit, key).toHaveCount(0);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/maxent_rl.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def gibbs_policy(q, pi_ref, beta):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="计算"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「PPO、DPO 与 GRPO」那一页');
  await expect(page.locator('.article')).toContainText('「MDP、回报与 Bellman 方程」那一页');
});

test('π* and the nodes stay accent and π_ref stays grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const grey = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.mex__pi').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('.mex__ref').first(), 'stroke')).toBe(grey);
  expect(await style(fig.locator('[data-v="v"]'), 'color')).toBe(accent);
  await setSlider(fig, '例子', 1);
  expect(await style(fig.locator('.mex__node').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.mex__hard').first(), 'fill')).toBe(grey);
});

test('the figure fits, and every label fits the board, at both ends of β and in both examples', async ({ page }) => {
  const fig = await open(page);
  await expectFiguresFit(page);
  await expectLabelsFit(fig);
  const beta = await setSlider(fig, 'β', 0);
  await expectLabelsFit(fig);
  await beta.press('End');
  await expectLabelsFit(fig);
  await setSlider(fig, '例子', 1);
  await expectLabelsFit(fig);
  await setSlider(fig, 'β', 0);
  await expectLabelsFit(fig);
  await expectFiguresFit(page);
});

test('the glossary sends SAC here; seven pages point here, and mdp-bellman, exploration-bandits, trust-region, kl-estimators and entropy-collapse are related both ways', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  await expect(page.locator('#gl-sac')).toHaveCount(1);
  await expect(page.locator('#gl-sac .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['rl-basics/mdp-bellman', 'rl-basics/exploration-bandits', 'rl-basics/trust-region', 'alignment-rl/kl-estimators', 'alignment-rl/entropy-collapse'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
  for (const other of [...others, 'alignment-rl/ppo-dpo-grpo', 'rl-basics/on-off-policy']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
    if (others.includes(other)) await expect(page.locator('#related a[href$="rl-basics/maxent-rl/"]'), other).toHaveCount(1);
  }
  // 最后一页是 on-off-policy，它的 SAC 指到这里
  await expect(page.locator('#gl-sac .gl-pop__link')).toHaveAttribute('href', /\/rl-basics\/maxent-rl\/$/);
});

test('the rl-basics module lists maxent-rl tenth, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 10)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage', 'actor-critic', 'importance-sampling', 'on-off-policy', 'trust-region', 'maxent-rl']);
  await expect(page.locator('article[data-topic="maxent-rl"]')).toContainText('5 道面试题 · 含手撕');
});
