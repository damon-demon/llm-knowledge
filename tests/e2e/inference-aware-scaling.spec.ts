import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/inference-aware-scaling/';
const TITLE = '「超过 Chinchilla：推理成本、过训练与下游指标的预测」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  train: ['return (b / rest) ** (1 / beta)'],
  total: ['return 6 * n * d_tr + 2 * n * d_inf'],
  chin: ['u, v = beta * (l - e) / s, alpha * (l - e) / s'],
  opt: ['slope = 6 * n * d * (1 - alpha * u / (beta * r)) + 2 * n * d_inf'],
} as const;
/** 每个 key 在图里挂了几个元素（D_inf > 0 时）：train 是训练的曲线和图例；total 是推理和合计的曲线、两个图例和一行读数；chin、opt 各是圆点、图例和一行读数 */
const IN_FIG = { train: 2, total: 5, chin: 3, opt: 3 } as const;
const S = { l: 'ℓ（目标 loss）', dinf: 'D_inf（推理 token 总数）' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['chin-n', 'chin-tpp', 'opt-n', 'opt-tpp', 'chin-total', 'opt-total', 'saving'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

test('ℓ = 2.7 and D_inf = 10¹² start at 3.28×10⁹ against 9.89×10⁸ and a 54.6% saving, and each slider moves its own input', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  for (const k of ['l', 'dinf'] as const) expect((await slider(fig, k).boundingBox())!.width, k).toBeGreaterThan(100);
  const box = fig.locator('.icx');
  const at = async (l: string, dinf: string, label: string) => {
    await expect(box).toHaveAttribute('data-l', l);
    await expect(box).toHaveAttribute('data-dinf', dinf);
    await expect(slider(fig, 'l')).toHaveAttribute('aria-valuetext', l);
    await expect(slider(fig, 'dinf')).toHaveAttribute('aria-valuetext', label);
  };
  await at('2.7', '1000000000000', '10¹²');
  await expect(fig.locator('.icx__curve')).toHaveCount(3);
  expect(await reads(fig)).toEqual(['3.28×10⁹', '10.0', '9.89×10⁸', '220', '7.21×10²¹', '3.27×10²¹', '54.6%']);

  await slider(fig, 'dinf').press('Home');
  await at('2.7', '0', '0');
  expect(await reads(fig)).toEqual(['3.28×10⁹', '10.0', '3.28×10⁹', '10.0', '6.47×10²⁰', '6.47×10²⁰', '0.0%']);
  // 没有推理时没有推理那条线，两个圆点重合
  await expect(fig.locator('.icx__curve')).toHaveCount(2);
  await expect(fig.locator('.icx__curve.icx__infer')).toHaveCount(0);
  const dot = (cls: string) => fig.locator(`circle.${cls}[data-hl]`).evaluate((c) => [c.getAttribute('cx'), c.getAttribute('cy')]);
  expect(await dot('icx__opt')).toEqual(await dot('icx__chin'));
  await slider(fig, 'dinf').press('End');
  await at('2.7', '10000000000000', '10¹³');
  expect(await reads(fig)).toEqual(['3.28×10⁹', '10.0', '6.36×10⁸', '1499', '6.63×10²²', '1.64×10²²', '75.3%']);
  await slider(fig, 'l').press('Home');
  await at('2.5', '10000000000000', '10¹³');
  expect(await reads(fig)).toEqual(['1.01×10¹⁰', '10.0', '2.36×10⁹', '589', '2.08×10²³', '6.70×10²²', '67.7%']);
  await slider(fig, 'l').press('End');
  await at('3.0', '10000000000000', '10¹³');
  expect(await reads(fig)).toEqual(['1.00×10⁹', '10.0', '1.65×10⁸', '4003', '2.01×10²²', '3.96×10²¹', '80.2%']);
  for (let i = 0; i < 2; i++) await slider(fig, 'dinf').press('ArrowLeft');
  await at('3.0', '100000000000', '10¹¹');
  expect(await reads(fig)).toEqual(['1.00×10⁹', '10.0', '3.99×10⁸', '89.8', '2.60×10²⁰', '1.65×10²⁰', '36.4%']);
  await slider(fig, 'l').press('ArrowLeft');
  await at('2.9', '100000000000', '10¹¹');
  expect(await reads(fig)).toEqual(['1.42×10⁹', '10.0', '6.22×10⁸', '68.5', '4.05×10²⁰', '2.84×10²⁰', '30.0%']);
  expect(errors).toEqual([]);
});

test('each linked line lights its curves, dot or readout, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['train', 'total', 'chin', 'opt'] as const) {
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
  const opt = fig.locator('circle.icx__opt[data-hl="opt"]');
  await opt.scrollIntoViewIfNeeded();
  await point(opt, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.opt[0]);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.opt + 1);
  const chin = fig.locator('circle.icx__chin[data-hl="chin"]');
  await point(chin, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.chin[0]);
  const row = fig.locator('.icx__row[data-hl="total"]');
  await point(row, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.total[0]);
  await expect(fig.locator('.icx__curve[data-hl-on]')).toHaveCount(2);
});

test('the code solves for the tokens, adds the two costs and bisects the derivative, and the page has five questions with one 对比 and no 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/inference_aware_scaling.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def tokens_for_loss(n, l, e, a, b, alpha, beta):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi[data-type="计算"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="概念"]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="开放"]')).toHaveCount(1);
  const article = page.locator('.article');
  await expect(article).toContainText('「参数量与 FLOPs（6ND）」那一页');
  await expect(article).toContainText('「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页');
  await expect(article).toContainText('「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页');
  await expect(article).toContainText('「RL scaling：ProRL 与 ScaleRL」那一页');
});

test('training takes the accent colour, inference a dashed purple, the total the text colour, and the two dots stand apart, in dark mode, and the optimal dot takes --warn in light mode too', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeDasharray' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const want = { train: await tokenColor(page, '--accent'), infer: await tokenColor(page, '--viz-latent'), total: await tokenColor(page, '--text') };
  for (const [k, colour] of Object.entries(want)) {
    expect(await style(fig.locator(`.icx__curve.icx__${k} .icx__line`), 'stroke'), k).toBe(colour);
    // 图例的短线和曲线一样
    expect(await style(fig.locator(`.icx__key.icx__${k} .icx__line`), 'stroke'), k).toBe(colour);
    expect(await style(fig.locator(`.icx__curve.icx__${k} .icx__hit`), 'stroke'), k).toBe('rgba(0, 0, 0, 0)');
  }
  expect(await style(fig.locator('.icx__curve.icx__infer .icx__line'), 'strokeDasharray')).toBe('4px, 3px');
  expect(await style(fig.locator('.icx__curve.icx__train .icx__line'), 'strokeDasharray')).toBe('none');
  expect(await style(fig.locator('.icx__curve.icx__total .icx__line'), 'strokeWidth')).toBe('2.2px');
  expect(await style(fig.locator('circle.icx__opt[data-hl]'), 'fill')).toBe(await tokenColor(page, '--warn'));
  expect(await style(fig.locator('circle.icx__chin[data-hl]'), 'fill')).toBe(await tokenColor(page, '--surface'));
  expect(await style(fig.locator('circle.icx__chin[data-hl]'), 'stroke')).toBe(want.total);
  // 亮起时透明的粗线不显出来，最省的点描正文色的边（全站的亮起规则不能盖过它们）
  await fig.locator('.icx__curve.icx__total').evaluate((el) => el.setAttribute('data-hl-on', ''));
  expect(await style(fig.locator('.icx__curve.icx__total .icx__hit'), 'stroke')).toBe('rgba(0, 0, 0, 0)');
  await fig.locator('circle.icx__opt[data-hl]').evaluate((el) => el.setAttribute('data-hl-on', ''));
  expect(await style(fig.locator('circle.icx__opt[data-hl]'), 'stroke')).toBe(want.total);
  // 浅色下 --warn 和 --warn-text 不同（深色里两者相同），圆点用的是 --warn；主题在加载时定，所以重新打开页面
  await page.emulateMedia({ colorScheme: 'light' });
  const light = await open(page);
  expect(await tokenColor(page, '--warn')).not.toBe(await tokenColor(page, '--warn-text'));
  expect(await style(light.locator('circle.icx__opt[data-hl]'), 'fill')).toBe(await tokenColor(page, '--warn'));
});

/** 出了画板的字，和图例里相互压住的段 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.icx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    for (const t of svg.querySelectorAll<SVGTextElement>('text')) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    // 第一行图例的三段（短线加名字），第二行的两段（圆点加名字）
    const keys = [...svg.querySelectorAll<SVGGraphicsElement>('.icx__key')].map((g) => g.getBBox());
    if (keys.length !== 5) out.push(`图例有 ${keys.length} 段`);
    for (let i = 0; i < keys.length; i++)
      for (let j = i + 1; j < keys.length; j++) {
        const a = keys[i];
        const b = keys[j];
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`图例 ${i} 和 ${j}`);
      }
    return out;
  });
}

test('the figure fits, and the labels stay on the board at the four corners of the sliders', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.icx');
  for (const lk of ['Home', 'End'] as const) {
    await slider(fig, 'l').press(lk);
    for (const dk of ['Home', 'End'] as const) {
      await slider(fig, 'dinf').press(dk);
      await expect(box).toHaveAttribute('data-dinf', dk === 'Home' ? '0' : '10000000000000');
      expect(await stray(fig), `${lk} ${dk}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('scaling-laws and params-flops point here, scaling-laws lists it as related both ways, and it is the second page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['scaling-laws', 'data-constrained-scaling']);
  for (const p of ['pretraining/scaling-laws/', 'transformer/params-flops/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
  }
  await page.goto('pretraining/scaling-laws/');
  await expect(page.locator('#related a[href$="pretraining/inference-aware-scaling/"]')).toHaveCount(1);
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 2)).toEqual(['scaling-laws', 'inference-aware-scaling']);
  await expect(page.locator('article[data-topic="inference-aware-scaling"]')).toContainText('5 道面试题 · 含手撕');
});
