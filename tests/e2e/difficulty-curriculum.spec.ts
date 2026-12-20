import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/difficulty-curriculum/';
const TITLE = '「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  zero: ['return p**G + (1 - p) ** G'],
  signal: ['return p * (1 - p) * (G - 1) / G'],
  over: ['return 1 / (1 - z)', 'return math.ceil(B * oversample_factor(z) - 1e-9)'],
  filter: ['return (pmf * inside).sum(axis=-1)'],
} as const;
/** 每个 key 在图里挂了几个元素：zero 是曲线、图例两处、11 段柱子和一行读数；over 是两行读数 */
const IN_FIG = { zero: 15, signal: 3, over: 2, filter: 1 } as const;
const S = { pool: '题库', g: '每题的回答数 G' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['zero', 'factor', 'fill', 'send', 'var', 'band', 'band-factor'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

test('the uniform pool with G = 8 starts at 0.305 flat groups, and both sliders move the readouts and the bars', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.dcx');
  await expect(box).toHaveAttribute('data-pool', 'uniform');
  await expect(box).toHaveAttribute('data-g', '8');
  await expect(slider(fig, 'pool')).toHaveAttribute('aria-valuetext', '均匀');
  await expect(slider(fig, 'g')).toHaveAttribute('aria-valuetext', '8');
  await expect(fig.locator('.dcx__bar')).toHaveCount(11);
  await expect(fig.locator('[data-v="zero"]')).toHaveText('0.305');
  expect(await reads(fig)).toEqual(['0.305', '1.44', '23.02 组', '24 组', '0.131', '0.505', '1.98']);
  await expect(fig.locator('.dcx__name').first()).toHaveText('P₀：一组 8 个全对或全错的概率');

  await slider(fig, 'pool').press('Home');
  await expect(box).toHaveAttribute('data-pool', 'hard');
  await expect(slider(fig, 'pool')).toHaveAttribute('aria-valuetext', '偏难');
  expect(await reads(fig)).toEqual(['0.421', '1.73', '27.63 组', '28 组', '0.108', '0.414', '2.42']);
  // p = 0 的 33 道题整根柱子都是全错
  await expect(fig.locator('.dcx__bar[data-k="0"]')).toHaveAttribute('data-n', '33');
  await expect(fig.locator('.dcx__bar[data-k="0"]')).toHaveAttribute('data-zero', '33.00');
  await slider(fig, 'g').press('Home');
  await expect(box).toHaveAttribute('data-g', '2');
  await expect(slider(fig, 'g')).toHaveAttribute('aria-valuetext', '2');
  expect(await reads(fig)).toEqual(['0.752', '4.04', '64.56 组', '65 组', '0.062', '0.248', '4.04']);
  await expect(fig.locator('.dcx__name').first()).toHaveText('P₀：一组 2 个全对或全错的概率');
  await slider(fig, 'g').press('End');
  await expect(box).toHaveAttribute('data-g', '32');
  await expect(slider(fig, 'g')).toHaveAttribute('aria-valuetext', '32');
  expect(await reads(fig)).toEqual(['0.315', '1.46', '23.36 组', '24 组', '0.120', '0.424', '2.36']);
  await expect(fig.locator('.dcx__bar[data-k="5"]')).toHaveAttribute('data-zero', '0.00');

  await slider(fig, 'pool').press('End');
  await expect(box).toHaveAttribute('data-pool', 'easy');
  await expect(slider(fig, 'pool')).toHaveAttribute('aria-valuetext', '偏易');
  expect(await reads(fig)).toEqual(['0.381', '1.61', '25.83 组', '26 组', '0.098', '0.312', '3.20']);
  await expect(fig.locator('.dcx__bar[data-k="10"]')).toHaveAttribute('data-n', '40');
  await slider(fig, 'g').press('ArrowLeft');
  await slider(fig, 'g').press('ArrowLeft');
  await expect(slider(fig, 'g')).toHaveAttribute('aria-valuetext', '8');
  expect(await reads(fig)).toEqual(['0.505', '2.02', '32.31 组', '33 组', '0.089', '0.323', '3.10']);
  expect(errors).toEqual([]);
});

test('each linked line lights its curve, bars and readouts, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['zero', 'signal', 'over', 'filter'] as const) {
    const fig = await open(page);
    const lines = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(lines, key).toHaveCount(LINES[key].length);
    for (const [i, text] of LINES[key].entries()) await expect(lines.nth(i), key).toContainText(text);
    await lines.first().scrollIntoViewIfNeeded();
    await point(lines.first().locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key] + LINES[key].length);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key]);
  }
  const fig = await open(page);
  const bar = fig.locator('.dcx__bar[data-k="1"] .dcx__zero');
  await bar.scrollIntoViewIfNeeded();
  await point(bar, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.zero[0]);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.zero + 1);
  const row = fig.locator('.dcx__row[data-hl="filter"]');
  await point(row, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.filter[0]);
  // 柱子的下段不挂 key
  await expect(fig.locator('.dcx__mix[data-hl]')).toHaveCount(0);
});

test('the code is the formulas, the filter and the Beta posterior, and the page has five questions with one 对比 and one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/difficulty_curriculum.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def zero_adv_prob(p, G):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="计算"]')).toHaveCount(2);
  const article = page.locator('.article');
  await expect(article).toContainText('「baseline、优势与方差缩减」那一页');
  await expect(article).toContainText('「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」那一页');
  await expect(article).toContainText('「环境规模化：真实仓库、合成环境与自动出题」那一页');
  await expect(article).toContainText('「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页');
});

test('flat parts take the warning colour, mixed parts the accent colour, and the p(1 − p) curve is dashed, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeDasharray') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const bar = fig.locator('.dcx__bar[data-k="2"]');
  expect(await style(bar.locator('.dcx__zero'), 'fill')).toBe(await tokenColor(page, '--warn'));
  expect(await style(bar.locator('.dcx__mix'), 'fill')).toBe(await tokenColor(page, '--accent'));
  const zero = fig.locator('.dcx__curve--zero .dcx__line');
  const signal = fig.locator('.dcx__curve--signal .dcx__line');
  expect(await style(zero, 'stroke')).toBe(await tokenColor(page, '--warn-text'));
  expect(await style(signal, 'stroke')).toBe(await tokenColor(page, '--accent'));
  expect(await style(zero, 'strokeDasharray')).toBe('none');
  expect(await style(signal, 'strokeDasharray')).not.toBe('none');
  // 透明的粗线接指针
  expect(await style(fig.locator('.dcx__curve--zero .dcx__hit'), 'stroke')).toBe('rgba(0, 0, 0, 0)');
});

/** 出了画板的字，和两行图例里相互压住的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.dcx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    for (const t of svg.querySelectorAll<SVGTextElement>('text')) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const keys = [...svg.querySelectorAll<SVGGElement>('.dcx__key')].map((g) => g.getBBox());
    for (let i = 0; i < keys.length; i++)
      for (let j = i + 1; j < keys.length; j++) {
        const a = keys[i];
        const b = keys[j];
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`图例 ${i} 和 ${j}`);
      }
    return out;
  });
}

test('the figure fits, and the labels stay on the board for every pool at both ends of G', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  // 浅色主题里 --warn 和 --warn-text 不同（深色主题里一样），P₀ 曲线和图例里它的线用 --warn-text
  expect(await fig.locator('.dcx__curve--zero .dcx__line').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('.dcx__key--zero .dcx__line').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  await expectFiguresFit(page);
  const box = fig.locator('.dcx');
  for (const pk of ['Home', 'End'] as const) {
    await slider(fig, 'pool').press(pk);
    for (const gk of ['Home', 'End'] as const) {
      await slider(fig, 'g').press(gk);
      await expect(box).toHaveAttribute('data-g', gk === 'Home' ? '2' : '32');
      expect(await stray(fig), `${pk} ${gk}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('five pages point here, four list it as related, and difficulty-curriculum is the eighth page of rl-gym', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['data-mixing', 'env-scaling', 'rl-reasoning-boundary', 'rl-scaling', 'sft-data-selection']);
  for (const p of ['rl-gym/env-scaling/', 'alignment-rl/rl-scaling/', 'alignment-rl/grpo-variants/', 'reasoning/rl-reasoning-boundary/', 'pretraining/data-mixing/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
  }
  for (const p of ['rl-gym/env-scaling/', 'alignment-rl/rl-scaling/', 'reasoning/rl-reasoning-boundary/', 'pretraining/data-mixing/']) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="rl-gym/difficulty-curriculum/"]'), p).toHaveCount(1);
  }
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping', 'code-env-hacking', 'tool-use-rl', 'multi-turn-credit', 'env-scaling', 'difficulty-curriculum']);
  await expect(page.locator('article[data-topic="difficulty-curriculum"]')).toContainText('5 道面试题 · 含手撕');
});
