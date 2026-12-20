import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/data-mixing/';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const TITLE = '「数据配比：DoReMi、Data Mixing Laws 与 RegMix」那一页';
/** 每个 key 在哪一步出现、代码里那一行的字、图里挂了几个元素 */
const KEYS = {
  excess: { step: 0, line: 'clipped = [np.maximum(np.asarray(e, dtype=float), 0.0) for e in excess]', n: 3 },
  lam: { step: 1, line: 'lam = np.array([x.mean() for x in clipped])', n: 7 },
  upd: { step: 2, line: 'w = np.asarray(w, dtype=float) * np.exp(eta * lam)', n: 4 },
  smooth: { step: 3, line: 'return (1 - c) * w + c / len(w)', n: 4 },
  avg: { step: 4, line: 'return np.mean(np.asarray(history, dtype=float), axis=0)', n: 4 },
} as const;

/** 按按钮：触屏上点按，免得鼠标停在带 data-hl 的行上触发悬停高亮 */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 打开页面，从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 5`);
  return fig;
}

test('the stepper clips, averages, updates, mixes and averages again, with the numbers of the code', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await stepTo(page, 0);
  const next = fig.getByRole('button', { name: '下一步 →' });
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const text = fig.locator('.viz-stepper__text');

  await expect(fig.locator('.viz-stepper__title')).toHaveText('每个 token 的超额 loss');
  await expect(fig.locator('rect.drx__cell')).toHaveCount(12);
  await expect(fig.locator('rect.drx__cell--neg')).toHaveCount(4);
  await expect(fig.locator('rect.drx__cell--clip')).toHaveCount(0);
  await expect(fig.locator('.drx__v')).toHaveText(['0.8', '−0.2', '0.4', '0.2', '1.2', '0.6', '−0.4', '1.0', '0.1', '−0.3', '0.2', '−0.2']);
  await expect(fig.locator('.drx__row')).toHaveText(['起点的权重：网页 0.333、代码 0.333、数学 0.333']);

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText('截断到 0，按领域平均');
  await expect(fig.locator('rect.drx__cell--clip')).toHaveCount(4);
  await expect(fig.locator('.drx__v')).toHaveText(['0.8', '0.0', '0.4', '0.2', '1.2', '0.6', '0.0', '1.0', '0.1', '0.0', '0.2', '0.0']);
  await expect(fig.locator('.drx__lam')).toHaveText(['0.350', '0.700', '0.075']);
  await expect(v('lam')).toHaveText('0.350 / 0.700 / 0.075');

  await next.click();
  await expect(v('upd')).toHaveText('0.315 / 0.446 / 0.239');
  await expect(fig.locator('rect.drx__fill')).toHaveCount(3);
  await expect(fig.locator('rect.drx__prev')).toHaveCount(3);

  await next.click();
  await expect(v('w')).toHaveText('0.316 / 0.435 / 0.248');
  await expect(fig.locator('rect.drx__prev')).toHaveCount(0);
  await expect(text).toContainText('这里 c = 0.1，让混合看得出来；论文是 10⁻³。');

  await next.click();
  await expect(v('mean')).toHaveText('0.329 / 0.440 / 0.231');
  await expect(fig.locator('line.drx__tick')).toHaveCount(9);
  await expect(text).toContainText('第 1 轮 0.316 / 0.435 / 0.248，第 2 轮 0.327 / 0.447 / 0.227，第 3 轮 0.344 / 0.437 / 0.219');
  await expect(text).toContainText('示意：超额 loss 是编的。');
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure at its step', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const [key, k] of Object.entries(KEYS)) {
    const fig = await stepTo(page, k.step, mobile);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(k.line);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(k.n);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(k.n + 1);
  }
});

test('pointing at the cells, a λ and a bar lights the line that computes it; the round ticks take no pointer', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  let fig = await stepTo(page, 0, mobile);
  await point(fig.locator('rect.drx__cell').first(), mobile);
  await expect(lit).toContainText(KEYS.excess.line);
  await expect(page.locator('[data-hl-on]')).toHaveCount(KEYS.excess.n + 1);

  fig = await stepTo(page, 1, mobile);
  await point(fig.locator('.drx__lam').nth(1), mobile);
  await expect(lit).toContainText(KEYS.lam.line);
  await expect(page.locator('[data-hl-on]')).toHaveCount(KEYS.lam.n + 1);

  fig = await stepTo(page, 2, mobile);
  await point(fig.locator('rect.drx__fill').nth(1), mobile);
  await expect(lit).toContainText(KEYS.upd.line);
  await expect(page.locator('[data-hl-on]')).toHaveCount(KEYS.upd.n + 1);

  fig = await stepTo(page, 4, mobile);
  expect(await fig.locator('line.drx__tick').first().evaluate((el) => getComputedStyle(el).pointerEvents)).toBe('none');
  await point(fig.locator('.drx__row[data-hl="avg"]'), mobile);
  await expect(lit).toContainText(KEYS.avg.line);
});

test('the code is the hand-written solution of the page, and the page has five questions with one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/data_mixing.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def doremi_step(w, excess, eta=1.0, c=1e-3):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(code).toContainText('def fit_mixing_law(w, loss, grid=200):');
  await expect(code).toContainText('def regmix_select(mixtures, losses, candidates):');
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const type of ['概念', '计算', '对比', '开放', '手撕'])
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const article = page.locator('.prose');
  for (const t of [
    '「网页数据流水线：去重与质量过滤」那一页',
    '「数据受限的 scaling：重复的 token 值多少」那一页',
    '「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页',
  ])
    await expect(article).toContainText(t);
  // datamix-why 的答案里也指向这两页，和正文分开查
  for (const t of ['「数据受限的 scaling：重复的 token 值多少」那一页', '「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页'])
    await expect(page.locator('#interview .qi[data-qid="datamix-why"]'), t).toContainText(t);
  await expect(page.locator('#gl-dro')).toHaveCount(1);
  await expect(page.locator('#gl-dro .gl-pop__link')).toHaveCount(0); // 当前页就是详解
});

test('the bars take the accent, negative excess losses the warning text colour, and a lit λ turns accent and bold, in dark mode, and negative excess losses take --warn-text, not --warn, in light mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'fontWeight' | 'strokeDasharray') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  let fig = await stepTo(page, 0);
  const accent = await tokenColor(page, '--accent');
  expect(await style(fig.locator('rect.drx__cell--neg + .drx__v').first(), 'fill')).toBe(await tokenColor(page, '--warn-text'));
  expect(await style(fig.locator('rect.drx__cell:not(.drx__cell--neg) + .drx__v').first(), 'fill')).toBe(await tokenColor(page, '--text'));
  fig = await stepTo(page, 1);
  expect(await style(fig.locator('rect.drx__cell--clip').first(), 'stroke')).toBe(await tokenColor(page, '--text-2'));
  // 全局的高亮规则只给图元描边；λ 的字点亮时靠本图自己的规则换色、加粗
  const lam = fig.locator('.drx__lam').first();
  await lam.evaluate((el) => el.setAttribute('data-hl-on', ''));
  expect(await style(lam, 'fill')).toBe(accent);
  expect(await style(lam, 'fontWeight')).toBe('700');
  fig = await stepTo(page, 2);
  expect(await style(fig.locator('rect.drx__fill').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('rect.drx__prev').first(), 'stroke')).toBe(await tokenColor(page, '--text'));
  expect(await style(fig.locator('[data-v="upd"]'), 'color')).toBe(accent);
  fig = await stepTo(page, 4);
  expect(await style(fig.locator('line.drx__tick').first(), 'stroke')).toBe(await tokenColor(page, '--text'));
  // 浅色下 --warn 和 --warn-text 不同（深色里两者相同），负的超额 loss 是字，用 --warn-text；主题在加载时定，所以重新打开页面
  await page.emulateMedia({ colorScheme: 'light' });
  fig = await stepTo(page, 0);
  const lightText = await tokenColor(page, '--warn-text');
  expect(lightText).not.toBe(await tokenColor(page, '--warn'));
  expect(await style(fig.locator('rect.drx__cell--neg + .drx__v').first(), 'fill')).toBe(lightText);
  fig = await stepTo(page, 2);
  expect(await style(fig.locator('rect.drx__fill').first(), 'fill')).toBe(await tokenColor(page, '--accent'));
});

test('the figure fits at every step, data-curation, data-constrained-scaling and difficulty-curriculum list it, and it is the fifth page of the module', async ({ page }) => {
  test.slow();
  const fig = await stepTo(page, 0);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let s = 0; s < 5; s++) {
    if (s > 0) await next.click();
    await expectFiguresFit(page);
    // 字都在画板里（左右留 1.5、上下留 0.5 个单位：getBBox 的高度含字体的上下留白）
    const out = await fig.locator('.drx svg').evaluate((svg: SVGSVGElement) => {
      const vb = svg.viewBox.baseVal;
      return [...svg.querySelectorAll<SVGTextElement>('text')]
        .filter((t) => {
          const b = t.getBBox();
          return b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5;
        })
        .map((t) => t.textContent);
    });
    expect(out, `step ${s + 1}`).toEqual([]);
  }
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['data-constrained-scaling', 'data-curation', 'difficulty-curriculum', 'mid-training-annealing']);
  await page.goto('pretraining/data-curation/');
  await expect(page.locator('#related a[href$="pretraining/data-mixing/"]')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText(TITLE);
  await page.goto('rl-gym/difficulty-curriculum/');
  await expect(page.locator('#related a[href$="pretraining/data-mixing/"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-qid="curriculum-compare"]')).toContainText(TITLE);
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 5)).toEqual(['scaling-laws', 'inference-aware-scaling', 'training-stability', 'data-curation', 'data-mixing']);
  await expect(page.locator('article[data-topic="data-mixing"]')).toContainText('5 道面试题 · 含手撕');
});
