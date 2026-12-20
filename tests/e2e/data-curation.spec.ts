import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/data-curation/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  prob: ['return 1 - (1 - s**r) ** b'],
  thr: ['return (1 / b) ** (1 / r)'],
  steep: ['return ((r - 1) / (r * b - 1)) ** (1 / r)'],
  cut: ['return sorted((i, j) for i, j in pairs if jaccard(sets[i], sets[j]) >= t)'],
  fp: ['fp = candidate_probability(lo, b, r)'],
  fn: ['fn = (1 - hi**r) ** b'],
} as const;
/** 每个 key 在图里挂了几个元素：prob 是曲线和它的图例；thr、steep、cut 各是图例、图上的线或点和一行读数；fp、fn 各是一个点和一行读数 */
const IN_FIG = { prob: 2, thr: 3, steep: 3, cut: 3, fp: 2, fn: 2 } as const;
const S = { b: 'b（签名切成几段）', r: 'r（每段几个哈希值）', t: 't（去重阈值）' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['k', 'thr', 'steep', 'cut', 'fp', 'fn'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

test('b = 14, r = 8 and t = 0.75 start at a threshold of 0.719 and a candidate probability of 0.772 at t, and each slider moves its own input', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.lshx');
  const at = async (b: string, r: string, t: string) => {
    await expect(box).toHaveAttribute('data-b', b);
    await expect(box).toHaveAttribute('data-r', r);
    await expect(box).toHaveAttribute('data-t', t);
    await expect(slider(fig, 'b')).toHaveAttribute('aria-valuetext', b);
    await expect(slider(fig, 'r')).toHaveAttribute('aria-valuetext', r);
    await expect(slider(fig, 't')).toHaveAttribute('aria-valuetext', t);
  };
  await at('14', '8', '0.75');
  expect(await reads(fig)).toEqual(['112', '0.719', '0.708', '0.772', '0.0533', '3.78×10⁻⁴']);
  // 图例里也有一个空心圆和一个实心点，图上的这几个带 data-hl
  await expect(fig.locator('circle.lshx__steep[data-hl]')).toHaveCount(1);
  await expect(fig.locator('circle.lshx__probe[data-hl]')).toHaveCount(2);

  await slider(fig, 'b').press('Home');
  await at('1', '8', '0.75');
  // b = 1：整个签名都相同才是候选，曲线是 s⁸，没有拐点
  expect(await reads(fig)).toEqual(['8', '1.000', '没有', '0.100', '0.00391', '0.570']);
  await expect(fig.locator('circle.lshx__steep[data-hl]')).toHaveCount(0);
  await slider(fig, 'r').press('End');
  await at('1', '10', '0.75');
  expect(await reads(fig)).toEqual(['10', '1.000', '没有', '0.0563', '9.77×10⁻⁴', '0.651']);
  await slider(fig, 'b').press('End');
  await at('20', '10', '0.75');
  expect(await reads(fig)).toEqual(['200', '0.741', '0.734', '0.686', '0.0194', '1.89×10⁻⁴']);
  await expect(fig.locator('circle.lshx__steep[data-hl]')).toHaveCount(1);
  await slider(fig, 'r').press('Home');
  await at('20', '1', '0.75');
  // r = 1：曲线是 1 − (1 − s)²⁰，假阴性 0.1²⁰ 直接算，不是 1 减去候选概率
  expect(await reads(fig)).toEqual(['20', '0.050', '没有', '1.00', '1.00', '1.00×10⁻²⁰']);
  await slider(fig, 't').press('Home');
  await at('20', '1', '0.55');
  for (let i = 0; i < 6; i++) await slider(fig, 'b').press('ArrowLeft');
  for (let i = 0; i < 7; i++) await slider(fig, 'r').press('ArrowRight');
  await at('14', '8', '0.55');
  expect(await reads(fig)).toEqual(['112', '0.719', '0.708', '0.111', '0.0533', '3.78×10⁻⁴']);
  await slider(fig, 't').press('End');
  await at('14', '8', '0.85');
  expect(await reads(fig)).toEqual(['112', '0.719', '0.708', '0.988', '0.0533', '3.78×10⁻⁴']);
  expect(errors).toEqual([]);
});

test('each linked line lights its marks or readout, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['prob', 'thr', 'steep', 'cut', 'fp', 'fn'] as const) {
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
  // 曲线的外框中心不在曲线上：指在曲线上 s = 0.3 的那个点（路径的第 61 个点）
  const hit = fig.locator('.lshx__curve .lshx__hit');
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const p = el as SVGPathElement;
    const [x, y] = p.getAttribute('d')!.split(' ')[60].slice(1).split(',').map(Number);
    const m = p.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('lshx__hit');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.prob[0]);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.prob + 1);
  await point(fig.locator('circle.lshx__steep[data-hl]'), mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.steep[0]);
  await point(fig.locator('circle.lshx__probe[data-hl="fn"]'), mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.fn[0]);
  await point(fig.locator('.lshx__cutline .lshx__hitbox'), mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.cut[0]);
  await point(fig.locator('.lshx__row[data-hl="thr"]'), mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.thr[0]);
});

test('the code has shingles, Jaccard, the signature, the bands and the verified dedup, and the page has six questions with one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/data_curation.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def shingles(text, n=5):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(3);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(6);
  await expect(code).toContainText('def minhash_signature(shingle_set, k, seed=0):');
  await expect(code).toContainText('def near_duplicates(texts, b, r, t, n=5, seed=0):');
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const article = page.locator('.article');
  for (const t of [
    '「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页',
    '「数据配比：DoReMi、Data Mixing Laws 与 RegMix」那一页',
    '「数据受限的 scaling：重复的 token 值多少」那一页',
    '「预训练里的合成数据：改写、教科书与模型崩溃」那一页',
  ])
    await expect(article).toContainText(t);
});

test('the curve takes the accent colour, the probes the warning colour, and the hit strokes stay transparent when lit, in dark mode, and the probes take --warn, not --warn-text, in light mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const warn = await tokenColor(page, '--warn');
  const text = await tokenColor(page, '--text');
  const grey = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.lshx__curve .lshx__curve-line'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('circle.lshx__steep[data-hl]'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('circle.lshx__probe[data-hl="fp"]'), 'fill')).toBe(warn);
  expect(await style(fig.locator('.lshx__thrline .lshx__thr'), 'stroke')).toBe(text);
  expect(await style(fig.locator('.lshx__cutline .lshx__cut'), 'stroke')).toBe(grey);
  // 全局的高亮规则给图元描边；透明的线和窄条点亮时也不能被描出来
  for (const [g, sel] of [['.lshx__curve', '.lshx__hit'], ['.lshx__cutline', '.lshx__hitbox'], ['.lshx__thrline', '.lshx__hitbox']] as const) {
    await fig.locator(g).evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(fig.locator(`${g} ${sel}`), 'stroke'), g).toMatch(/^(rgba\(0, 0, 0, 0\)|none)$/);
    expect(await style(fig.locator(`${g} ${sel}`), 'fill'), g).toMatch(/^(rgba\(0, 0, 0, 0\)|none)$/);
  }
  expect(await style(fig.locator('.lshx__curve .lshx__curve-line'), 'strokeWidth')).toBe('3px');
  // 浅色下 --warn 和 --warn-text 不同（深色里两者相同），圆点用的是 --warn；主题在加载时定，所以重新打开页面
  await page.emulateMedia({ colorScheme: 'light' });
  const light = await open(page);
  const lightWarn = await tokenColor(page, '--warn');
  expect(lightWarn).not.toBe(await tokenColor(page, '--warn-text'));
  expect(await style(light.locator('circle.lshx__probe[data-hl="fp"]'), 'fill')).toBe(lightWarn);
  expect(await style(light.locator('circle.lshx__probe[data-hl="fn"]'), 'fill')).toBe(lightWarn);
  expect(await style(light.locator('.lshx__curve .lshx__curve-line'), 'stroke')).toBe(await tokenColor(page, '--accent'));
});

/** 出了画板的字，和压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.lshx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    const texts = [...svg.querySelectorAll<SVGTextElement>('text')];
    for (const t of texts) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    // 图例的五段字两两不压住
    const keys = [...svg.querySelectorAll<SVGTextElement>('.lshx__key text')].map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of keys.entries())
      for (const [nb, b] of keys.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`图例：${na} 压住 ${nb}`);
    return out;
  });
}

test('the figure fits, and the labels stay on the board at the four corners of b and r', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.lshx');
  for (const bk of ['Home', 'End'] as const) {
    await slider(fig, 'b').press(bk);
    for (const rk of ['Home', 'End'] as const) {
      await slider(fig, 'r').press(rk);
      await expect(box).toHaveAttribute('data-r', rk === 'Home' ? '1' : '10');
      expect(await stray(fig), `${bk} ${rk}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('it is the fourth page of the module, and lists data-mixing, data-constrained-scaling, synthetic-data and sft-data-selection as related', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#related a')).toHaveCount(4);
  await expect(page.locator('#related a[href$="sft-peft/sft-data-selection/"]')).toHaveCount(1);
  await expect(page.locator('#related a[href$="pretraining/synthetic-data/"]')).toHaveCount(1);
  await expect(page.locator('#related a[href$="pretraining/data-mixing/"]')).toHaveCount(1);
  await expect(page.locator('#related a[href$="pretraining/data-constrained-scaling/"]')).toHaveCount(1);
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 4)).toEqual(['scaling-laws', 'inference-aware-scaling', 'training-stability', 'data-curation']);
  await expect(page.locator('article[data-topic="data-curation"]')).toContainText('6 道面试题 · 含手撕');
});
