import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/scaling-laws/';
const TITLE = '「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  loss: ['return e + a / n**alpha + b / d**beta'],
  opt: ['exp_n = beta / s'],
  iso: ['return -k1 / (2 * k2)'],
  fit: ['return np.exp(logk), p'],
} as const;
/** 每个 key 在图里挂了几个元素：loss 是四条曲线和第一行图例；iso 是上下两图的 8 个顶点、图例的圆点和一行读数；fit 是直线、图例和一行读数 */
const IN_FIG = { loss: 5, opt: 1, iso: 10, fit: 3 } as const;
const S = { alpha: 'α（参数量那一项的指数）', beta: 'β（数据量那一项的指数）' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['slope', 'a', 'tpp-0', 'tpp-1', 'tpp-2', 'tpp-3'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

test('α = β = 0.30 starts at slope 0.500 and ten tokens per parameter, and each slider moves its own exponent', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.slx');
  const at = async (alpha: string, beta: string) => {
    await expect(box).toHaveAttribute('data-alpha', alpha);
    await expect(box).toHaveAttribute('data-beta', beta);
    await expect(slider(fig, 'alpha')).toHaveAttribute('aria-valuetext', alpha);
    await expect(slider(fig, 'beta')).toHaveAttribute('aria-valuetext', beta);
  };
  await at('0.30', '0.30');
  await expect(fig.locator('.slx__curve')).toHaveCount(4);
  await expect(fig.locator('.slx__pt')).toHaveCount(28);
  expect(await reads(fig)).toEqual(['0.500', '0.500', '10.0', '10.0', '10.0', '10.0']);

  await slider(fig, 'alpha').press('End');
  await at('0.50', '0.30');
  expect(await reads(fig)).toEqual(['0.376', '0.375', '1.36', '2.39', '4.31', '7.56']);
  await slider(fig, 'beta').press('Home');
  await at('0.50', '0.15');
  expect(await reads(fig)).toEqual(['0.232', '0.231', '0.0556', '0.191', '0.655', '2.26']);
  await slider(fig, 'alpha').press('Home');
  await at('0.15', '0.15');
  expect(await reads(fig)).toEqual(['0.500', '0.500', '10.0', '10.0', '10.0', '10.0']);
  await slider(fig, 'beta').press('End');
  await at('0.15', '0.50');
  expect(await reads(fig)).toEqual(['0.768', '0.769', '1799', '524', '153', '44.3']);
  for (let i = 0; i < 3; i++) await slider(fig, 'alpha').press('ArrowRight');
  await at('0.30', '0.50');
  expect(await reads(fig)).toEqual(['0.624', '0.625', '73.4', '41.8', '23.2', '13.2']);
  expect(errors).toEqual([]);
});

test('each linked line lights its curves, vertices, line or readout, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['loss', 'opt', 'iso', 'fit'] as const) {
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
  const vtx = fig.locator('.slx__vtx[data-c="2"]').first();
  await vtx.scrollIntoViewIfNeeded();
  await point(vtx, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.iso[0]);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.iso + 1);
  const row = fig.locator('.slx__row[data-hl="fit"]');
  await point(row, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.fit[0]);
  // 取的模型（小点）不挂 key
  await expect(fig.locator('.slx__pt[data-hl]')).toHaveCount(0);
});

test('the code is the loss, the closed form, the parabola vertex and the power-law fit, and the page has six questions with one 对比 and one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/scaling_laws.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def chinchilla_loss(n, d, e, a, b, alpha, beta):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="计算"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="概念"]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="开放"]')).toHaveCount(1);
  const article = page.locator('.article');
  await expect(article).toContainText('「参数量与 FLOPs（6ND）」那一页');
  await expect(article).toContainText('「MoE 细粒度专家与共享专家（DeepSeekMoE）」那一页');
});

test('the four budgets share the accent colour and grow denser (higher stroke opacity) with the budget, the vertices take the warning colour, in dark mode, and the vertices take --warn, not --warn-text, in light mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeOpacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const opacity: number[] = [];
  for (let i = 0; i < 4; i++) {
    const line = fig.locator(`.slx__curve[data-c="${i}"] .slx__line`);
    expect(await style(line, 'stroke')).toBe(accent);
    opacity.push(Number(await style(line, 'strokeOpacity')));
    // 图例里同一个预算的短线和曲线一样浓
    expect(await style(fig.locator(`.slx__key .slx__c--${i} .slx__line`), 'strokeOpacity')).toBe(String(opacity[i]));
  }
  expect(opacity).toEqual([...opacity].sort((a, b) => a - b));
  expect(new Set(opacity).size).toBe(4);
  expect(await style(fig.locator('.slx__vtx').first(), 'fill')).toBe(await tokenColor(page, '--warn'));
  expect(await style(fig.locator('.slx__fit .slx__line'), 'stroke')).toBe(accent);
  // 透明的粗线接指针
  expect(await style(fig.locator('.slx__curve[data-c="0"] .slx__hit'), 'stroke')).toBe('rgba(0, 0, 0, 0)');
  expect(await style(fig.locator('.slx__fit .slx__hit'), 'stroke')).toBe('rgba(0, 0, 0, 0)');
  // 亮起时透明的粗线不显出来，顶点描正文色的边（全站的亮起规则不能盖过它们）
  await fig.locator('.slx__curve[data-c="0"]').evaluate((el) => el.setAttribute('data-hl-on', ''));
  expect(await style(fig.locator('.slx__curve[data-c="0"] .slx__hit'), 'stroke')).toBe('rgba(0, 0, 0, 0)');
  await fig.locator('.slx__fit').evaluate((el) => el.setAttribute('data-hl-on', ''));
  expect(await style(fig.locator('.slx__fit .slx__hit'), 'stroke')).toBe('rgba(0, 0, 0, 0)');
  const vtx = fig.locator('.slx__vtx[data-c="0"]').first();
  await vtx.evaluate((el) => el.setAttribute('data-hl-on', ''));
  expect(await style(vtx, 'stroke')).toBe(await tokenColor(page, '--text'));
  // 浅色下 --warn 和 --warn-text 不同（深色里两者相同），顶点用的是 --warn；主题在加载时定，所以重新打开页面
  await page.emulateMedia({ colorScheme: 'light' });
  const light = await open(page);
  expect(await tokenColor(page, '--warn')).not.toBe(await tokenColor(page, '--warn-text'));
  expect(await style(light.locator('.slx__vtx').first(), 'fill')).toBe(await tokenColor(page, '--warn'));
});

/** 出了画板的字，和图例里相互压住的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.slx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    for (const t of svg.querySelectorAll<SVGTextElement>('text')) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    // 第一行图例的「算力 C：」和四段（短线加预算），第二行的两段
    const keys = [...svg.querySelectorAll<SVGGraphicsElement>('.slx__key[data-hl="loss"] > .slx__name, .slx__key .slx__c, .slx__key[data-hl="iso"], .slx__key--fit')].map((g) => g.getBBox());
    if (keys.length !== 7) out.push(`图例有 ${keys.length} 段`);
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
  const box = fig.locator('.slx');
  for (const ak of ['Home', 'End'] as const) {
    await slider(fig, 'alpha').press(ak);
    for (const bk of ['Home', 'End'] as const) {
      await slider(fig, 'beta').press(bk);
      await expect(box).toHaveAttribute('data-beta', bk === 'Home' ? '0.15' : '0.50');
      expect(await stray(fig), `${ak} ${bk}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('params-flops, moe-fine-grained-shared and rl-scaling point here, the first two list it as related, and scaling-laws opens the pretraining module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['data-constrained-scaling', 'inference-aware-scaling', 'moe-fine-grained-shared', 'params-flops', 'training-stability']);
  for (const p of ['transformer/params-flops/', 'architectures/moe-fine-grained-shared/', 'alignment-rl/rl-scaling/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
  }
  for (const p of ['transformer/params-flops/', 'architectures/moe-fine-grained-shared/']) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="pretraining/scaling-laws/"]'), p).toHaveCount(1);
  }
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids[0]).toBe('scaling-laws');
  await expect(page.locator('article[data-topic="scaling-laws"]')).toContainText('6 道面试题 · 含手撕');
  await page.goto('./');
  await expect(page.locator('a[data-module="pretraining"]')).toHaveAttribute('href', /\/pretraining\/$/);
});
