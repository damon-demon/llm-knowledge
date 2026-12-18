import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/reward-shaping/';
const TITLE = '「Reward shaping：势函数、附加奖励项与部分分」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  phi: 'shaped = r + gamma * P @ phi - phi[:, None]',
  bonus: 'return r + b * P[:, :, cell]',
  same: 'if not terminal[s] and not np.array_equal(best[s], best0[s])',
  path: 's = int(P[s, int(best[s].argmax())].argmax())',
} as const;
const KIND = 'shaping';
const K = '系数 k';
const GAMMA = '折扣 γ';

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

/** 把「shaping」滑块拨到第 i 种（0 不加、1 势函数、2 奖励格） */
async function kind(fig: Locator, i: number) {
  const s = fig.getByRole('slider', { name: KIND, exact: true });
  await s.press('Home');
  for (let j = 0; j < i; j++) await s.press('ArrowRight');
}

test('the potential changes no arrow and adds 4k at the start, the bonus cell makes the start circle round it', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const box = fig.locator('.shx');
  // 初始：不加，k = 0.2，γ = 0.9
  await expect(box).toHaveAttribute('data-kind', 'none');
  await expect(box).toHaveAttribute('data-k', '0.2');
  await expect(box).toHaveAttribute('data-gamma', '0.9');
  await expect(fig.getByRole('slider', { name: KIND, exact: true })).toHaveAttribute('aria-valuetext', '不加');
  await expect(fig.getByRole('slider', { name: K, exact: true })).toHaveAttribute('aria-valuetext', '0.2');
  await expect(fig.getByRole('slider', { name: GAMMA, exact: true })).toHaveAttribute('aria-valuetext', '0.9');
  await expect(fig.locator('.shx__arrow')).toHaveCount(40);
  await expect(v('changed')).toHaveText('0');
  await expect(v('steps')).toHaveText('4');
  await expect(v('orig')).toHaveText('0.729');
  await expect(v('shaped')).toHaveText('0.729');

  await kind(fig, 1);
  await expect(box).toHaveAttribute('data-kind', 'potential');
  await expect(fig.getByRole('slider', { name: KIND, exact: true })).toHaveAttribute('aria-valuetext', '势函数');
  await expect(fig.locator('.shx__arrow')).toHaveCount(40);
  await expect(fig.locator('.shx__ring')).toHaveCount(0);
  await expect(v('steps')).toHaveText('4');
  await expect(v('shaped')).toHaveText('1.529');
  await expect(fig.locator('.shx__row').nth(3)).toContainText('= 原始回报 − Φ(起点) = 0.729 + 0.8');

  await kind(fig, 2);
  await expect(box).toHaveAttribute('data-kind', 'bonus');
  await expect(fig.getByRole('slider', { name: KIND, exact: true })).toHaveAttribute('aria-valuetext', '奖励格');
  await expect(v('changed')).toHaveText('14');
  await expect(fig.locator('.shx__ring')).toHaveCount(14);
  await expect(v('steps')).toHaveText('2');
  await expect(fig.locator('.shx__row').nth(1)).toContainText('在它和上面一格之间来回');
  await expect(v('orig')).toHaveText('0');
  await expect(v('shaped')).toHaveText('0.947');
  await expect(fig.locator('.shx__blab')).toHaveText('+0.2');

  // k 退一格到 0.15（门槛 γ²(1 − γ²) = 0.154 以下）：只有奖励格旁边两格变了，起点还是直接往上
  await fig.getByRole('slider', { name: K, exact: true }).press('ArrowLeft');
  await expect(v('changed')).toHaveText('2');
  await expect(v('steps')).toHaveText('4');
  await expect(v('shaped')).toHaveText('0.729');
  expect(errors).toEqual([]);
});

test('γ moves the threshold of the bonus cell: 0.2 circles at γ = 0.9 but not at 0.85, and 0.15 circles at 0.95', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  await kind(fig, 2);
  const g = fig.getByRole('slider', { name: GAMMA, exact: true });
  await g.press('ArrowLeft');
  await expect(fig.locator('.shx')).toHaveAttribute('data-gamma', '0.85');
  await expect(v('steps')).toHaveText('4');
  await g.press('End');
  await expect(fig.locator('.shx')).toHaveAttribute('data-gamma', '0.95');
  await fig.getByRole('slider', { name: K, exact: true }).press('ArrowLeft');
  await expect(fig.locator('.shx')).toHaveAttribute('data-k', '0.15');
  await expect(v('steps')).toHaveText('2');
  // 势函数那一种 γ 怎么拨都不改箭头
  await kind(fig, 1);
  await expect(v('changed')).toHaveText('0');
  await g.press('Home');
  await expect(v('changed')).toHaveText('0');
  await expect(v('steps')).toHaveText('4');
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const [key, which, n] of [
    // 奖励格那一种：14 个虚线框是一组 + 第一行读数 + 代码一行
    ['same', 2, 3],
    // 轨迹 + 第二行 + 代码一行
    ['path', 2, 3],
    // 奖励格 + 第四行 + 代码一行
    ['bonus', 2, 3],
    // 势函数那一种：第四行 + 代码一行
    ['phi', 1, 2],
  ] as const) {
    const fig = await open(page);
    await kind(fig, which);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('pointing at a changed cell, the path or the bonus cell lights the same key and its line of code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 轨迹经过奖励格的中心，所以奖励格指它的左下角（箭头和 V′ 不接指针，奖励格自己的虚线框不填充，指针落到下面的奖励格上）
  for (const [target, key, position] of [
    ['.shx__ring', 'same', undefined],
    ['.shx__path .shx__hit', 'path', undefined],
    ['.shx__bcell', 'bonus', { x: 10, y: 42 }],
  ] as const) {
    const fig = await open(page);
    await kind(fig, 2);
    const t = fig.locator(target).first();
    await t.scrollIntoViewIfNeeded();
    if (!position) await point(t, mobile);
    else if (mobile) await t.tap({ position });
    else await t.hover({ position });
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
  }
});

test('the code is the shaping, the bonus, value iteration with ties and the rollout, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/reward_shaping.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def potential_shaping(P, r, phi, gamma, terminal):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="计算"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「MDP、回报与 Bellman 方程」那一页');
  await expect(page.locator('.article')).toContainText('「Actor-critic：critic、TD 误差与 n 步回报」那一页');
});

test('the bonus cell and the changed cells keep the warning colours, the goal and the path the accent colour, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  await kind(fig, 2);
  const style = (loc: Locator, prop: 'fill' | 'stroke') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  expect(await style(fig.locator('.shx__ring').first(), 'stroke')).toBe(await tokenColor(page, '--warn'));
  expect(await style(fig.locator('.shx__bcell'), 'fill')).toBe(await tokenColor(page, '--warn-bg'));
  expect(await style(fig.locator('.shx__blab'), 'fill')).toBe(await tokenColor(page, '--warn-text'));
  expect(await style(fig.locator('.shx__cell--goal'), 'fill')).toBe(await tokenColor(page, '--accent-soft'));
  expect(await style(fig.locator('.shx__line'), 'stroke')).toBe(await tokenColor(page, '--accent'));
});

test('the figure fits, and every number and label stays inside its cell, at both ends of the sliders', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  for (const key of ['Home', 'End'] as const) {
    for (const name of [KIND, K, GAMMA]) await fig.getByRole('slider', { name, exact: true }).press(key);
    const ends = key === 'Home' ? ['不加', '0', '0.5'] : ['奖励格', '0.5', '0.95'];
    for (const [i, name] of [KIND, K, GAMMA].entries()) await expect(fig.getByRole('slider', { name, exact: true })).toHaveAttribute('aria-valuetext', ends[i]);
    await expectFiguresFit(page);
    const out = await fig.evaluate((root) => {
      const half = 28;
      const cells = [...root.querySelectorAll('.shx__cell')].map((c) => (c as SVGGraphicsElement).getBBox());
      return [...root.querySelectorAll('.shx__v, .shx__lab, .shx__blab')].flatMap((t) => {
        const b = (t as SVGGraphicsElement).getBBox();
        const cx = b.x + b.width / 2;
        const cy = b.y + b.height / 2;
        const cell = cells.find((c) => cx >= c.x && cx <= c.x + c.width && cy >= c.y && cy <= c.y + c.height);
        if (!cell) return [t.textContent];
        const inside = b.x >= cell.x + 1.5 && b.x + b.width <= cell.x + 2 * half - 1.5 && b.y >= cell.y + 1.5 && b.y + b.height <= cell.y + 2 * half - 1.5;
        return inside ? [] : [t.textContent];
      });
    });
    expect(out, key).toEqual([]);
  }
});

test('prm-orm, overthinking, r1-style-rl and verifiers point here and list this page as related, and reward-shaping is the third page of rl-gym', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['multi-turn-credit', 'overthinking', 'prm-orm', 'r1-style-rl', 'verifiers']);
  for (const p of ['alignment-rl/prm-orm/', 'reasoning/overthinking/', 'reasoning/r1-style-rl/', 'rl-gym/verifiers/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
    await expect(page.locator('#related a[href$="rl-gym/reward-shaping/"]'), p).toHaveCount(1);
  }
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 3)).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping']);
  await expect(page.locator('article[data-topic="reward-shaping"]')).toContainText('5 道面试题 · 含手撕');
});
