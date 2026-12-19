import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/on-off-policy/';
const TITLE = '「on-policy、off-policy 与 offline RL」那一页';
const CODE = 'figure.ac';
const NAMES = ['on-policy', 'PPO 多步', '经验回放', 'offline'];
const LINES = {
  target: 'y = [r + (0.0 if done else gamma * q[s2].max()) for _, _, r, s2, done in data]',
  penalty: 'g += p @ PHI[s] - PHI[s, a]',
} as const;
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

/**
 * D43：按实际渲染的字宽量（viewBox 宽 300）。行名右对齐在 x = 40，左边留 1.5；刻度的数居中在刻度上，相邻刻度隔 30，每个数不超过 26；
 * 两个标题左边不小于 1；横轴左边的「更新」右边不超过第 1 列的点左边（x = 62 − 3.6）。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    return [...root.querySelectorAll('.oop__name, .oop__tick, .oop__title')].map((t) => ({ label: t.textContent ?? '', cls: t.getAttribute('class'), x0: box(t).x, x1: box(t).x + box(t).width }));
  });
  expect(m.length).toBe(4 * (9 + 8 + 2));
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1.5);
    if (x.cls === 'oop__name') expect(x.x1, `"${x.label}"`).toBeLessThanOrEqual(40.5);
    if (x.cls === 'oop__tick') expect(x.x1 - x.x0, `"${x.label}"`).toBeLessThanOrEqual(26);
    if (x.cls === 'oop__title' && x.label === '更新') expect(x.x1, x.label).toBeLessThanOrEqual(62 - 3.6);
    if (x.cls === 'oop__title') expect(x.x1, x.label).toBeLessThanOrEqual(298.5);
  }
}

test('the four panels: which policy collected the data of every update, and how many batches, reuses and steps of lag', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, fresh, off, sampled, reuse, lag] of [
    ['on-policy', 8, 0, '8', '1', '0'],
    ['PPO 多步', 2, 6, '2', '4', '3'],
    ['经验回放', 8, 25, '8', '6', '5'],
    ['offline', 0, 8, '0', '8', 'μ'],
  ] as const) {
    const p = panel(page, name);
    await expect(p.locator('.oop__fresh circle'), name).toHaveCount(fresh);
    await expect(p.locator('.oop__off circle'), name).toHaveCount(off);
    await expect(p.locator('.oop__name'), name).toHaveText(['μ', 'θ₀', 'θ₁', 'θ₂', 'θ₃', 'θ₄', 'θ₅', 'θ₆', 'θ₇']);
    await expect(p.locator('.oop__tick'), name).toHaveText(['1', '2', '3', '4', '5', '6', '7', '8']);
    await expect(p.locator('[data-v="sampled"]'), name).toHaveText(sampled);
    await expect(p.locator('[data-v="reuse"]'), name).toHaveText(reuse);
    await expect(p.locator('[data-v="lag"]'), name).toHaveText(lag);
  }
  // PPO：θ₀ 的数据用于第 1 到 4 次更新，第 4 次落后 3 步；offline 的点都在 μ 那一行
  await expect(panel(page, 'PPO 多步').locator('svg')).toHaveAttribute('aria-label', /θ₀ 采的一批数据用于第 1 到 4 次更新.*数据最多落后 3 步/);
  await expect(panel(page, 'offline').locator('.oop__row').last()).toHaveText('数据来自行为策略 μ，不是哪一版 θ');
  const ys = await panel(page, 'offline').locator('.oop__off circle').evaluateAll((cs) => [...new Set(cs.map((c) => c.getAttribute('cy')))]);
  expect(ys).toEqual(['22']);
  await expect(page.locator('figure.cmp thead th')).toHaveText(['设置', '数据从哪来', '重要性权重', '靠什么修正', 'LLM 里的例子', '典型的失败']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

/** 对准主色点外面的透明描边：圆心往下 1.5 个半径，在点外面，还在 3.5 宽的命中圈里 */
async function pointAtRing(page: Page, dot: Locator, mobile: boolean) {
  await dot.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await dot.evaluate((el) => {
    const c = el as SVGCircleElement;
    const x = c.cx.baseVal.value;
    const y = c.cy.baseVal.value + 1.5 * c.r.baseVal.value;
    const m = c.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.parentElement?.getAttribute('class'), xy)).toBe('oop__off');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('pointing at an old batch or the lag readout lights every panel, the lag readouts and the data column', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  for (const go of [
    () => pointAtRing(page, panel(page, 'PPO 多步').locator('.oop__off circle').last(), mobile),
    () => point(panel(page, 'offline').locator('.oop__row[data-hl="lag"]'), mobile),
  ]) {
    await page.goto(URL);
    await go();
    // 四个面板的主色点各一组、四行「数据最多落后」、维度表「数据从哪来」一列（表头和四格）；代码里没有这一行
    await expect(page.locator('.oop__off[data-hl-on]')).toHaveCount(4);
    await expect(page.locator('.oop__row[data-hl-on]')).toHaveCount(4);
    await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(5);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toHaveCount(0);
    await expect(page.locator('[data-hl-on]')).toHaveCount(13);
    // 高亮的主色点真的描了边：oop 的透明命中圈不能盖掉高亮的描边（D123）
    expect(await page.locator('.oop__off[data-hl-on] circle').first().evaluate((el) => getComputedStyle(el).stroke)).not.toBe('rgba(0, 0, 0, 0)');
  }
});

test('each linked line of the code lights its column of the table', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, column] of [
    ['target', '重要性权重'],
    ['penalty', '靠什么修正'],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    // 代码一行、维度表的表头和四格
    await expect(page.locator('figure.cmp thead th[data-hl-on]'), key).toHaveText(column);
    await expect(page.locator('figure.cmp .cmp__table [data-hl-on]'), key).toHaveCount(5);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(6);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/on_off_policy.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def q_values(w):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 q_values
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['重要性采样：无偏、方差与截断', 'PPO 细节：clip、GAE 与 value model', 'RL scaling：ProRL 与 ScaleRL', '训推不一致与修正', 'DPO 变体：IPO / KTO / SimPO']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the old batches keep the accent and the fresh ones the muted grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const muted = await tokenColor(page, '--viz-muted');
  for (const name of NAMES.slice(1)) expect(await style(panel(page, name).locator('.oop__off circle').first(), 'fill'), name).toBe(accent);
  for (const name of NAMES.slice(0, 3)) expect(await style(panel(page, name).locator('.oop__fresh circle').first(), 'fill'), name).toBe(muted);
  for (const name of NAMES) {
    expect(await style(panel(page, name).locator('[data-v="lag"]'), 'color'), name).toBe(accent);
    expect(await style(panel(page, name).locator('.oop__now'), 'stroke'), name).toBe(muted);
    expect(await style(panel(page, name).locator('.oop__name').first(), 'fill'), name).toBe(await tokenColor(page, '--text-2'));
  }
});

test('the panels sit two by two on desktop and stack on mobile, with no arrows, and the labels fit', async ({ page }, info) => {
  await page.goto(URL);
  const [a, b, c, d] = await Promise.all(NAMES.map(async (n) => (await panel(page, n).locator('.cmp__panel').boundingBox())!));
  if (info.project.name === 'mobile') {
    expect(b.y).toBeGreaterThan(a.y + a.height - 1);
    expect(c.y).toBeGreaterThan(b.y + b.height - 1);
    expect(d.y).toBeGreaterThan(c.y + c.height - 1);
  } else {
    expect(Math.abs(b.y - a.y)).toBeLessThan(1);
    expect(Math.abs(d.y - c.y)).toBeLessThan(1);
    expect(c.y).toBeGreaterThan(a.y + a.height - 1);
    expect(Math.abs(c.x - a.x)).toBeLessThan(1);
  }
  for (const box of [b, c, d]) expect(Math.abs(box.width - a.width)).toBeLessThan(1);
  for (const arrow of await page.locator('figure.cmp .cmp__arrow').all()) await expect(arrow).toBeHidden();
  for (const [name, box] of NAMES.map((n, i) => [n, [a, b, c, d][i]] as const)) {
    const svg = (await panel(page, name).locator('.viz-svg').boundingBox())!;
    expect(svg.x, name).toBeGreaterThanOrEqual(box.x - 0.5);
    expect(svg.x + svg.width, name).toBeLessThanOrEqual(box.x + box.width + 0.5);
  }
  await expectLabelsFit(page.locator('figure.cmp'));
  await expectFiguresFit(page);
});

test('td-q-learning, actor-critic, rl-scaling, dpo-variants and importance-sampling point here, and four of them are related both ways', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const others = ['rl-basics/importance-sampling', 'rl-basics/td-q-learning', 'alignment-rl/rl-scaling', 'alignment-rl/dpo-variants'];
  // 另外还有 rl-gym/async-rollout（它的 spec 查这一条）
  await expect(page.locator('#related a')).toHaveCount(others.length + 1);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="rl-basics/on-off-policy/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(TITLE);
    await page.goto(URL);
  }
  await page.goto('rl-basics/actor-critic/');
  await expect(page.locator('.article')).toContainText(TITLE);
});

test('the rl-basics module lists on-off-policy eighth, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage', 'actor-critic', 'importance-sampling', 'on-off-policy']);
  await expect(page.locator('article[data-topic="on-off-policy"]')).toContainText('5 道面试题 · 含手撕');
});
