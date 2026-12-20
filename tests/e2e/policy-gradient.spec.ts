import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/policy-gradient/';
const TITLE = '「策略梯度定理与 REINFORCE」那一页';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const LINES = {
  score: 'g1 = np.eye(3)[i] - p1',
  exact: 'w = np.exp(log_prob(z1, z2, y)) * R(y)',
  est: 'c = R(y) + shift',
  rtg: 'c2 = r2 if to_go else r1 + r2',
  loss: 'return -np.mean([(R(y) + shift) * log_prob(z1, z2, y) for y in samples])',
  sft: 'g1, g2 = g1 + s1, g2 + s2',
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
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 6`);
  return fig;
}

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

/**
 * D43：按实际渲染的字宽量（viewBox 宽 320）。表头和每一行的字不碰到下一列，第 4 列不超出行底（6 + 196），
 * 柱子下面的刻度不超过两组的间距 32，标题和图例不超出 viewBox。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    const out: { label: string | null; end: number; room: number }[] = [];
    const add = (sel: string, room: (t: Element) => number) =>
      root.querySelectorAll(sel).forEach((t) => out.push({ label: t.textContent, end: box(t).x + box(t).width, room: room(t) }));
    add('.pgs__y', () => 42 - 2);
    add('.pgs__p', () => 76 - 2);
    add('.pgs__c', () => 6 + 196 - 1.5);
    add('.pgs__head', (t) => ((t as SVGTextElement).x.baseVal[0].value < 200 ? 214 : 320 - 1.5));
    add('.pgs__tick', (t) => (t as SVGTextElement).x.baseVal[0].value + 16);
    add('.pgs__legend text', () => 320 - 1.5);
    return out;
  });
  expect(m.length).toBeGreaterThan(20);
  for (const x of m) expect(x.end, `"${x.label}" fits`).toBeLessThanOrEqual(x.room);
}

test('the stepper walks from the exact gradient to REINFORCE, reward-to-go, the surrogate loss and SFT on the correct answers', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 6');
  await expect(fig.locator('.pgs__row')).toHaveCount(9);
  await expect(fig.locator('.pgs__row--ok .pgs__y')).toHaveText(['AB', 'BA', 'BC', 'CA', 'CC']);
  await expect(fig.locator('.pgs__row .pgs__p')).toHaveText(['0.30', '0.10', '0.10', '0.15', '0.09', '0.06', '0.06', '0.02', '0.12']);
  await expect(fig.locator('.pgs__bar--est')).toHaveCount(0);
  await readouts(fig, { J: '0.490', exact: '(−0.145, 0.063, 0.082)' });

  await next.click();
  await expect(fig.locator('.pgs__row[data-y="BA"] .pgs__c')).toHaveText('(−0.5, 0.7, −0.2)');
  await readouts(fig, { mean0: '(0, 0, 0)', exact: '(−0.145, 0.063, 0.082)' });

  await next.click();
  await expect(fig.locator('.pgs__row--sample .pgs__y')).toHaveText(['AA', 'AC', 'BA', 'CC']);
  await expect(fig.locator('.pgs__bar--est')).toHaveCount(3);
  await readouts(fig, { est: '(−0.250, 0.100, 0.150)', exact: '(−0.145, 0.063, 0.082)' });

  await next.click();
  await expect(fig.locator('.pgs__row[data-y="AA"] .pgs__c')).toHaveText('−0.20');
  await expect(fig.locator('.pgs__row[data-y="CB"] .pgs__c')).toHaveText('0.26');
  await readouts(fig, { Jb: '0.388', exact: '(−0.232, 0.099, 0.133)', full: '0.755', rtg: '0.732' });

  await next.click();
  await expect(fig.locator('.pgs__row[data-y="AC"] .pgs__c')).toHaveText('−2.303');
  await expect(fig.locator('.pgs__row[data-y="AB"] .pgs__c')).toHaveText('');
  await readouts(fig, { L: '1.004', L1: '2.885', est1: '(−0.250, 0.050, 0.200)' });

  await next.click();
  await expect(fig.locator('.pgs__row[data-hl="sft"] .pgs__y')).toHaveText(['BA', 'CC']);
  await readouts(fig, { sft: '(−0.500, 0.200, 0.300)', phat: '0.5', glog: '(−0.296, 0.129, 0.167)' });
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [step, key, n] of [
    // 灰色的柱子 + 精确值那一行读数 + 代码一行
    [0, 'exact', 3],
    // 第 ① 步没有 score 的列：只有代码一行
    [0, 'score', 1],
    // 9 行 + 读数一行 + 代码一行
    [1, 'score', 11],
    // 4 行样本 + 主色的柱子 + 读数一行 + 代码一行
    [2, 'est', 7],
    // 9 行 + 主色的柱子 + 方差那一行 + 代码一行
    [3, 'rtg', 12],
    // 4 行样本 + loss 那一行 + 代码一行
    [4, 'loss', 6],
    // 主色的柱子 + 读数一行 + 代码一行
    [4, 'est', 3],
    // 留下的 2 行 + 主色的柱子 + 读数一行 + 代码一行
    [5, 'sft', 5],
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

test('pointing at a row, a bar or a readout lights the same key and its line of code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [step, target, key, n] of [
    [1, '.pgs__row[data-y="CA"] rect', 'score', 11],
    [2, '.pgs__bar--exact[data-k="0"]', 'exact', 3],
    [2, '.pgs__row[data-y="BA"] rect', 'est', 7],
    [3, '.pgs__line[data-hl="rtg"]', 'rtg', 12],
    [5, '.pgs__bar--est[data-k="2"]', 'sft', 5],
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
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/policy_gradient.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def score(z1, z2, y):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(6);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「MDP、回报与 Bellman 方程」那一页');
});

test('the correct answers and the estimate keep the accent colour, the exact bars stay grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const fig = await stepTo(page, 2);
  expect(await style(fig.locator('.pgs__bar--est').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('.pgs__bar--exact').first(), 'fill')).not.toBe(accent);
  expect(await style(fig.locator('.pgs__row--sample rect').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.pgs__row--ok .pgs__r').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('.pgs__row:not(.pgs__row--ok) .pgs__r').first(), 'fill')).toBe(await tokenColor(page, '--text'));
  expect(await style(fig.locator('[data-v="est"]'), 'color')).toBe(accent);
});

test('the figure fits, and every label fits its column or the board at every step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await expectFiguresFit(page);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 6; i++) {
    await expect(fig.locator('.viz-stepper__count')).toHaveText(`${i + 1} / 6`);
    await expectLabelsFit(fig);
    if (i < 5) await press(next, mobile);
  }
  await expectFiguresFit(page);
});

test('the glossary sends REINFORCE here; ppo-dpo-grpo, loss-aggregation, latent-reasoning and trust-region point here, and mdp-bellman, baseline-advantage, actor-critic, loss-aggregation, trust-region and mid-training-for-rl are related both ways', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  await expect(page.locator('#gl-reinforce')).toHaveCount(1);
  await expect(page.locator('#gl-reinforce .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['rl-basics/mdp-bellman', 'rl-basics/baseline-advantage', 'rl-basics/actor-critic', 'alignment-rl/loss-aggregation', 'rl-basics/trust-region', 'pretraining/mid-training-for-rl'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
  for (const other of others) {
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="rl-basics/policy-gradient/"]'), other).toHaveCount(1);
  }
  for (const other of ['alignment-rl/ppo-dpo-grpo', 'alignment-rl/loss-aggregation', 'reasoning/latent-reasoning', 'rl-basics/trust-region']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
  }
});

test('the rl-basics module lists policy-gradient fourth, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 4)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient']);
  await expect(page.locator('article[data-topic="policy-gradient"]')).toContainText('6 道面试题 · 含手撕');
});
