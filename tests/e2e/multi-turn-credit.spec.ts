import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/multi-turn-credit/';
const TITLE = '「多轮 credit assignment：轮级优势、锚状态与树形 rollout」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  traj: 'return r - r.mean()',
  gigpo: 'out.append([g - mean[s] for s, g in zip(states, ret)])',
  gae: 'next_a = delta + gamma * lam * next_a',
  branch: 'return own_return - float(np.mean(sibling_returns))',
} as const;
const KINDS = ['traj', 'gigpo', 'gae', 'branch'] as const;
const S = { kind: '做法', lam: 'λ（GAE）', w: 'critic 的误差 w（GAE）', m: '兄弟分支数 m（分叉）' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });

/** 把「做法」滑块拨到第 i 种（0 轨迹级、1 锚状态、2 轮级 GAE、3 分叉） */
async function kind(fig: Locator, i: number) {
  const s = slider(fig, 'kind');
  await s.press('Home');
  for (let j = 0; j < i; j++) await s.press('ArrowRight');
}

const cell = (fig: Locator, traj: string, t: number) => fig.locator(`.mtc__traj[data-traj="${traj}"] .mtc__cell[data-t="${t}"]`);

test('the trajectory level starts at 16 of 20 and ±0.5 on the four zero cells, and each estimator changes the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const box = fig.locator('.mtc');
  await expect(box).toHaveAttribute('data-kind', 'traj');
  await expect(box).toHaveAttribute('data-lam', '0.5');
  await expect(box).toHaveAttribute('data-w', '0.5');
  await expect(box).toHaveAttribute('data-m', '1');
  for (const [k, text] of [['kind', '轨迹级（GRPO）'], ['lam', '0.5'], ['w', '0.5'], ['m', '1']] as const) await expect(slider(fig, k), k).toHaveAttribute('aria-valuetext', text);
  await expect(fig.locator('.mtc__cell')).toHaveCount(24);
  await expect(fig.locator('.mtc__cell--flat')).toHaveCount(4);
  await expect(v('sign')).toHaveText('16 / 20');
  await expect(v('flat')).toHaveText('4 / 4');
  await expect(v('mse')).toHaveText('0.156');
  await expect(v('cost')).toHaveText('不加 rollout，不要 critic');
  // 好差好在 t = 1 选了差查询，轨迹级给它 +0.50
  await expect(cell(fig, 'gbg', 1)).toHaveAttribute('data-a', '+0.50');

  await kind(fig, 1);
  await expect(box).toHaveAttribute('data-kind', 'gigpo');
  await expect(slider(fig, 'kind')).toHaveAttribute('aria-valuetext', '锚状态（GiGPO）');
  await expect(v('sign')).toHaveText('16 / 20');
  await expect(v('flat')).toHaveText('0 / 4');
  await expect(v('mse')).toHaveText('0.104');
  // 锚状态比的是回报减去同一状态的平均：好差好在 t = 1 的 (1, 1) 拿到 1 − 3/4，差好好在 t = 2 的 (2, 1) 拿到 1 − 1/2
  await expect(cell(fig, 'gbg', 1)).toHaveAttribute('data-a', '+0.25');
  await expect(cell(fig, 'bgg', 2)).toHaveAttribute('data-a', '+0.50');
  await expect(cell(fig, 'ggg', 2)).toHaveAttribute('data-a', '0');

  await kind(fig, 2);
  await expect(slider(fig, 'kind')).toHaveAttribute('aria-valuetext', '轮级 GAE');
  await expect(v('sign')).toHaveText('16 / 20');
  await expect(v('mse')).toHaveText('0.032');
  await expect(v('cost')).toHaveText('要训一个 critic');
  await expect(cell(fig, 'gbg', 0)).toHaveAttribute('data-a', '+0.19');
  await expect(cell(fig, 'gbg', 1)).toHaveAttribute('data-a', '+0.13');

  await kind(fig, 3);
  await expect(slider(fig, 'kind')).toHaveAttribute('aria-valuetext', '分叉比较');
  await expect(v('sign')).toHaveText('6 / 20');
  await expect(v('mse')).toHaveText('0.292');
  await expect(v('cost')).toHaveText('每条轨迹多跑 6 轮，要能从中间状态分叉');
  await expect(fig.locator('.mtc__cell--zero')).toHaveCount(18);
  expect(errors).toEqual([]);
});

test('λ, w and m at both ends move the cells and the readouts', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const box = fig.locator('.mtc');
  await kind(fig, 2);
  // critic 准确、λ = 0：每一格都是真实优势
  await slider(fig, 'lam').press('Home');
  await slider(fig, 'w').press('Home');
  await expect(box).toHaveAttribute('data-lam', '0');
  await expect(box).toHaveAttribute('data-w', '0');
  await expect(slider(fig, 'lam')).toHaveAttribute('aria-valuetext', '0');
  await expect(slider(fig, 'w')).toHaveAttribute('aria-valuetext', '0');
  await expect(v('sign')).toHaveText('20 / 20');
  await expect(v('flat')).toHaveText('0 / 4');
  await expect(v('mse')).toHaveText('0.000');
  await expect(cell(fig, 'gbg', 1)).toHaveAttribute('data-a', '−0.25');
  // critic 对每个状态都给 1/2：前两轮全是 0
  await slider(fig, 'w').press('End');
  await expect(box).toHaveAttribute('data-w', '1');
  await expect(slider(fig, 'w')).toHaveAttribute('aria-valuetext', '1');
  await expect(v('sign')).toHaveText('4 / 20');
  await expect(v('mse')).toHaveText('0.083');
  await expect(cell(fig, 'gbg', 1)).toHaveAttribute('data-a', '0');
  // λ = 1：回报减去 1/2
  await slider(fig, 'lam').press('End');
  await expect(box).toHaveAttribute('data-lam', '1');
  await expect(slider(fig, 'lam')).toHaveAttribute('aria-valuetext', '1');
  await expect(v('mse')).toHaveText('0.167');
  await expect(cell(fig, 'gbg', 1)).toHaveAttribute('data-a', '+0.50');
  // 分叉：m 从 1 到 4
  await kind(fig, 3);
  await slider(fig, 'm').press('End');
  await expect(box).toHaveAttribute('data-m', '4');
  await expect(slider(fig, 'm')).toHaveAttribute('aria-valuetext', '4');
  await expect(v('sign')).toHaveText('13 / 20');
  await expect(v('mse')).toHaveText('0.151');
  await expect(v('cost')).toHaveText('每条轨迹多跑 24 轮，要能从中间状态分叉');
  await expect(cell(fig, 'bgg', 1)).toHaveAttribute('data-a', '+0.75');
  await slider(fig, 'm').press('Home');
  await expect(slider(fig, 'm')).toHaveAttribute('aria-valuetext', '1');
  await expect(v('mse')).toHaveText('0.292');
  // λ、w 只影响 GAE，m 只影响分叉
  await kind(fig, 0);
  await expect(v('mse')).toHaveText('0.156');
  await expect(slider(fig, 'kind')).toHaveAttribute('aria-valuetext', '轨迹级（GRPO）');
  await slider(fig, 'kind').press('End');
  await expect(slider(fig, 'kind')).toHaveAttribute('aria-valuetext', '分叉比较');
});

test('each linked line lights the 24 cells and three readouts of its estimator, and only itself under another one', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const [i, key] of KINDS.entries()) {
    const fig = await open(page);
    await kind(fig, i);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    // 24 格 + 读数前三行 + 代码一行
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(28);
    await expect(fig.locator('.mtc__row[data-hl-on]'), key).toHaveCount(3);
  }
  const fig = await open(page);
  const line = page.locator(`${CODE} .ac__ln[data-hl="gae"]`);
  await line.scrollIntoViewIfNeeded();
  await point(line.locator('span').first(), mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.mtc__cell rect[data-hl-on]')).toHaveCount(0);
});

test('pointing at a cell lights its estimator’s line of code, and the cost row lights nothing', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const [i, key] of KINDS.entries()) {
    const fig = await open(page);
    await kind(fig, i);
    const target = cell(fig, 'gbg', 2).locator('rect');
    await target.scrollIntoViewIfNeeded();
    await point(target, mobile);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(28);
  }
  const fig = await open(page);
  const cost = fig.locator('.mtc__row').nth(3);
  await expect(cost).not.toHaveAttribute('data-hl');
  await point(cost, mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(0);
});

test('the code is the four estimators, and the page has six questions with one 对比 and one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/multi_turn_credit.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def trajectory_adv(returns):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页');
  await expect(page.locator('.article')).toContainText('「Actor-critic：critic、TD 误差与 n 步回报」那一页');
});

test('positive cells take the accent colour, negative ones the warning colour and zero-advantage cells a dashed frame, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeDasharray') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const pos = cell(fig, 'ggg', 0).locator('rect');
  const neg = cell(fig, 'bbb', 0).locator('rect');
  await expect(cell(fig, 'ggg', 0)).toHaveClass(/mtc__cell--pos/);
  await expect(cell(fig, 'bbb', 0)).toHaveClass(/mtc__cell--neg/);
  expect(await style(pos, 'fill')).toBe(await tokenColor(page, '--accent'));
  expect(await style(neg, 'fill')).toBe(await tokenColor(page, '--warn'));
  await expect(pos).toHaveAttribute('fill-opacity', '0.25');
  const flat = cell(fig, 'ggg', 2);
  await expect(flat).toHaveClass(/mtc__cell--flat/);
  expect(await style(flat.locator('rect'), 'stroke')).toBe(await tokenColor(page, '--viz-muted'));
  expect(await style(flat.locator('rect'), 'strokeDasharray')).not.toBe('none');
  expect(await style(cell(fig, 'ggg', 1).locator('rect'), 'strokeDasharray')).toBe('none');
});

/** 图里不在自己位置上的字：出了画板，格子里的字出了格子，走法和回报压到格子上 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.mtc svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    const inside = (b: DOMRect, r: { x: number; y: number; width: number; height: number }) =>
      b.x >= r.x + 1.5 && b.y >= r.y + 0.5 && b.x + b.width <= r.x + r.width - 1.5 && b.y + b.height <= r.y + r.height - 0.5;
    for (const t of svg.querySelectorAll<SVGTextElement>('text')) if (!inside(t.getBBox(), vb)) out.push(`画板：${t.textContent}`);
    for (const c of svg.querySelectorAll('.mtc__cell')) {
      const r = c.querySelector('rect')!.getBBox();
      for (const t of c.querySelectorAll<SVGTextElement>('text')) if (!inside(t.getBBox(), r)) out.push(`格子：${t.textContent}`);
    }
    for (const g of svg.querySelectorAll('.mtc__traj')) {
      const rects = [...g.querySelectorAll('rect')].map((r) => r.getBBox());
      const left = Math.min(...rects.map((b) => b.x));
      const right = Math.max(...rects.map((b) => b.x + b.width));
      const lab = g.querySelector<SVGTextElement>('.mtc__lab')!.getBBox();
      const ret = g.querySelector<SVGTextElement>('.mtc__r')!.getBBox();
      if (lab.x + lab.width > left - 1.5) out.push(`走法：${g.getAttribute('data-traj')}`);
      if (ret.x < right + 1.5) out.push(`回报：${g.getAttribute('data-traj')}`);
    }
    return out;
  });
}

test('the figure fits, and every label stays in its cell and on the board, for each estimator and at both ends of the sliders', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.mtc');
  for (let i = 0; i < KINDS.length; i++) {
    await kind(fig, i);
    await expect(box).toHaveAttribute('data-kind', KINDS[i]);
    expect(await stray(fig), KINDS[i]).toEqual([]);
  }
  for (const key of ['Home', 'End'] as const) {
    await kind(fig, 2);
    await slider(fig, 'lam').press(key);
    await slider(fig, 'w').press(key);
    await expect(box).toHaveAttribute('data-lam', key === 'Home' ? '0' : '1');
    await expect(box).toHaveAttribute('data-w', key === 'Home' ? '0' : '1');
    expect(await stray(fig), `gae ${key}`).toEqual([]);
    await kind(fig, 3);
    await slider(fig, 'm').press(key);
    await expect(box).toHaveAttribute('data-m', key === 'Home' ? '1' : '4');
    expect(await stray(fig), `branch ${key}`).toEqual([]);
  }
  await expectFiguresFit(page);
});

test('six pages point here and list it as related, and multi-turn-credit is the sixth page of rl-gym', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['bon-beam-mcts', 'ppo-clip-gae', 'prm-orm', 'reward-shaping', 'rl-env-interface', 'tool-use-rl']);
  for (const p of ['rl-gym/rl-env-interface/', 'rl-gym/tool-use-rl/', 'rl-gym/reward-shaping/', 'alignment-rl/prm-orm/', 'reasoning/bon-beam-mcts/', 'alignment-rl/ppo-clip-gae/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
    await expect(page.locator('#related a[href$="rl-gym/multi-turn-credit/"]'), p).toHaveCount(1);
  }
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 6)).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping', 'code-env-hacking', 'tool-use-rl', 'multi-turn-credit']);
  await expect(page.locator('article[data-topic="multi-turn-credit"]')).toContainText('6 道面试题 · 含手撕');
});
