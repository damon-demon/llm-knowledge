import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'optimization/lr-schedules/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['WSD 的衰减段', '梯度噪声 σ²'] as const;
const TITLE = '「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页';
const KINDS = ['const', 'cos', 'wsd', 'lin'] as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
/** 读数：每种调度 loss、偏差、噪声、面积 */
const reads = (fig: Locator) => Promise.all(KINDS.flatMap((k) => ['loss', 'bias', 'noise', 'area'].map((p) => fig.locator(`[data-v="${k}-${p}"]`).textContent())));
const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
/** 读数的写法：a × 10⁻ᵏ，数和乘号之间是不换行的空格 */
const E = (a: string, k: number) => `${a}\u00a0×\u00a010${[...String(k)].map((c) => SUP[c]).join('')}`;
/** KaTeX 的公式：按源码找（渲染出来的字和 MathML 混在一起，不好按文字比） */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

/** 两个取值都在自己的格子里、只占一行 */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(2);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

const DEFAULT = [E('1.27', -2), E('6.10', -5), E('1.26', -2), '990.5', E('1.44', -3), E('3.44', -4), E('1.10', -3), '549.95', E('1.37', -3), E('9.00', -5), E('1.28', -3), '891', E('9.99', -4), E('4.18', -4), E('5.81', -4), '501'];

test('every slider track is wider than 100px, every name and value fits, and both sliders move the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.lsx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：WSD 最后 200 步衰减（20%，读 anneal-recipes.ts 的 AN_DECAY），σ² = 0.02
  await expect(slider(fig, 'WSD 的衰减段')).toHaveAttribute('aria-valuetext', '200\u00a0步（20%）');
  await expect(slider(fig, '梯度噪声 σ²')).toHaveAttribute('aria-valuetext', '0.02');
  for (const [a, v] of [['data-d', '200'], ['data-s', '0.02']] as const) await expect(box, a).toHaveAttribute(a, v);
  expect(await reads(fig)).toEqual(DEFAULT);
  await expect(box.locator('svg')).toHaveAttribute('aria-label', `WSD 最后 200 步衰减、噪声 σ² = 0.02：1000 步以后 loss 的期望，常数是 ${E('1.27', -2)}、余弦是 ${E('1.44', -3)}、WSD 是 ${E('1.37', -3)}、线性降到 0 是 ${E('9.99', -4)}`);
  await inside(fig, '200 步、0.02');
  // 衰减段的两端：100 步时 WSD 排到余弦后面，500 步时比线性降到 0 还低；别的三行不变
  await slider(fig, 'WSD 的衰减段').press('Home');
  await expect(slider(fig, 'WSD 的衰减段')).toHaveAttribute('aria-valuetext', '100\u00a0步（10%）');
  await expect(box).toHaveAttribute('data-d', '100');
  expect(await reads(fig)).toEqual([...DEFAULT.slice(0, 8), E('1.87', -3), E('7.40', -5), E('1.80', -3), '941', ...DEFAULT.slice(12)]);
  await inside(fig, '100 步、0.02');
  await slider(fig, 'WSD 的衰减段').press('End');
  await expect(slider(fig, 'WSD 的衰减段')).toHaveAttribute('aria-valuetext', '500\u00a0步（50%）');
  await expect(box).toHaveAttribute('data-d', '500');
  expect(await reads(fig)).toEqual([...DEFAULT.slice(0, 8), E('9.78', -4), E('1.62', -4), E('8.16', -4), '741', ...DEFAULT.slice(12)]);
  await inside(fig, '500 步、0.02');
  // 噪声的两端：0 时只剩偏差，常数最低；0.1 时线性降到 0 最低
  await to(fig, 'WSD 的衰减段', 1);
  await slider(fig, '梯度噪声 σ²').press('Home');
  await expect(slider(fig, '梯度噪声 σ²')).toHaveAttribute('aria-valuetext', '0');
  await expect(box).toHaveAttribute('data-s', '0');
  expect(await reads(fig)).toEqual([E('6.10', -5), E('6.10', -5), '0', '990.5', E('3.44', -4), E('3.44', -4), '0', '549.95', E('9.00', -5), E('9.00', -5), '0', '891', E('4.18', -4), E('4.18', -4), '0', '501']);
  await inside(fig, '200 步、0');
  await to(fig, '梯度噪声 σ²', 1);
  expect((await reads(fig)).filter((_, i) => i % 4 === 0)).toEqual([E('2.59', -3), E('5.63', -4), E('3.47', -4), E('5.34', -4)]);
  await slider(fig, '梯度噪声 σ²').press('End');
  await expect(slider(fig, '梯度噪声 σ²')).toHaveAttribute('aria-valuetext', '0.1');
  expect(await reads(fig)).toEqual([E('6.32', -2), E('6.10', -5), E('6.32', -2), '990.5', E('5.83', -3), E('3.44', -4), E('5.48', -3), '549.95', E('6.51', -3), E('9.00', -5), E('6.42', -3), '891', E('3.32', -3), E('4.18', -4), E('2.90', -3), '501']);
  await inside(fig, '200 步、0.1');
  await slider(fig, 'WSD 的衰减段').press('End');
  expect((await reads(fig)).slice(8, 12)).toEqual([E('4.24', -3), E('1.62', -4), E('4.08', -3), '741']);
  await inside(fig, '500 步、0.1');
  // 两边的虚线在 WSD 开始衰减的那一步
  const guides = fig.locator('line.lsx__guide:not(.lsx__swatch)');
  await expect(guides).toHaveCount(2);
  expect(await guides.evaluateAll((els) => els.map((el) => el.getAttribute('x1')))).toEqual(['105', '308']);
  await to(fig, 'WSD 的衰减段', 1);
  expect(await guides.evaluateAll((els) => els.map((el) => el.getAttribute('x1')))).toEqual(['150', '354.8']);
  expect(errors).toEqual([]);
});

/** 指着一条线：折线按坐标点在第 n 个点上 */
async function pointAtLine(page: Page, hit: Locator, n: number, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el, i) => {
    const m = (el as SVGGraphicsElement).getScreenCTM()!;
    const p = (el as SVGPolylineElement).points.getItem(i);
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  }, n);
  const want = await hit.evaluate((el) => el.parentElement!.getAttribute('data-hl'));
  expect(await page.evaluate(({ x, y }) => { const el = document.elementFromPoint(x, y); return `${el?.getAttribute('class')} ${el?.parentElement?.getAttribute('data-hl')}`; }, xy)).toBe(`lsx__hitline ${want}`);
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

/** 左边（第 0 条）、右边（第 1 条）的热区 */
const hit = (fig: Locator, k: string, side: 0 | 1) => fig.locator(`.lsx__sched--${k} polyline.lsx__hitline`).nth(side);
const PAIRS = ['const', 'cos', 'wsd', 'lin', 'guide'] as const;
const LINES = { cos: 'return lr_min + (peak - lr_min) * (1 + math.cos(math.pi * x)) / 2', wsd: 'return peak * (total - t) / decay', lin: 'return peak * (total - t) / (total - warmup)' } as const;

test('each linked code line and readout row lights its schedule, and pointing at a curve lights its row and code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组（两边各一条线）、一行读数，余弦、WSD、线性降到 0 在代码里各挂一行；图例没有 key，点亮别的调度时变淡，「WSD 开始衰减」点亮哪组都变淡
  for (const key of ['cos', 'wsd', 'lin'] as const) {
    const fig = await open(page);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator(`.lsx__sched--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator(`.lsx__row-read[data-hl="${key}"]`), key).toHaveAttribute('data-hl-on', '');
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    for (const p of PAIRS) await expect(fig.locator(`.lsx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', p === key ? '1' : '0.25');
  }
  // 常数在代码里没有对应的行：点亮它的读数，图里那一组亮，一共两处
  let fig = await open(page);
  await point(fig.locator('.lsx__row-read[data-hl="const"]'), mobile);
  await expect(fig.locator('.lsx__sched--const')).toHaveAttribute('data-hl-on', '');
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  for (const p of PAIRS) await expect(fig.locator(`.lsx__pair--${p}`), `const ${p}`).toHaveCSS('opacity', p === 'const' ? '1' : '0.25');
  fig = await open(page);
  const row = fig.locator('.lsx__row-read[data-hl-on]');
  const code = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着左边的余弦（第 300 步）、线性降到 0（第 300 步）、WSD（第 900 步）、常数（第 900 步）和右边的 WSD（第 900 步）；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  await pointAtLine(page, hit(fig, 'cos', 0), 58, mobile);
  await expect(row).toHaveAttribute('data-hl', 'cos');
  await expect(code).toContainText(LINES.cos);
  await pointAtLine(page, hit(fig, 'lin', 0), 58, mobile);
  await expect(row).toHaveAttribute('data-hl', 'lin');
  await expect(code).toContainText(LINES.lin);
  await pointAtLine(page, hit(fig, 'wsd', 0), 178, mobile);
  await expect(row).toHaveAttribute('data-hl', 'wsd');
  await pointAtLine(page, hit(fig, 'const', 0), 178, mobile);
  await expect(row).toHaveAttribute('data-hl', 'const');
  await expect(code).toHaveCount(0);
  await pointAtLine(page, hit(fig, 'wsd', 1), 180, mobile);
  await expect(row).toHaveAttribute('data-hl', 'wsd');
  await expect(code).toContainText(LINES.wsd);
  await expect(row).toHaveCount(1);
  // 右边挨得比热区还近的另外三条（默认设定）：指着每条线上离别的线最远的那个点（余弦第 975 步、线性降到 0 第 990 步、常数第 1000 步），亮的是它自己
  for (const [k, n] of [['cos', 195], ['lin', 198], ['const', 200]] as const) {
    await pointAtLine(page, hit(fig, k, 1), n, mobile);
    await expect(row, `right ${k}`).toHaveAttribute('data-hl', k);
  }
  // 框、网格、虚线、看得见的线、图例和字都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.lsx__frame', 'line.lsx__grid', 'line.lsx__guide', 'polyline.lsx__curve', 'line.lsx__swatch', 'text.lsx__name', 'text.lsx__title', 'text.lsx__tick', 'text.lsx__ytick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the curves take their colours and dashes, and pointing at a schedule lights both of its curves in --link-hl, shades its row and dims the other legend pairs, in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const CLEAR = 'rgba(0, 0, 0, 0)';
  const DASH = { const: '4px, 3px', cos: 'none', wsd: 'none', lin: '1.5px, 2px' } as const;
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const tok = (t: string) => tokenColor(page, t);
    const COLOR = { const: await tok('--viz-muted'), cos: await tok('--accent'), wsd: await tok('--viz-latent'), lin: await tok('--ok') } as const;
    const hl = await tok('--link-hl');
    expect(new Set([hl, ...Object.values(COLOR)]).size, `${scheme}: the lit colour is none of the four`).toBe(5);
    for (const k of KINDS) {
      const curves = fig.locator(`.lsx__sched--${k} polyline.lsx__curve`);
      await expect(curves, `${scheme} ${k}`).toHaveCount(2);
      for (const c of await curves.all()) {
        await expect(c, `${scheme} ${k}`).toHaveCSS('stroke', COLOR[k]);
        await expect(c, `${scheme} ${k}`).toHaveCSS('stroke-width', '1.5px');
        await expect(c, `${scheme} ${k}`).toHaveCSS('stroke-dasharray', DASH[k]);
      }
      // 图例的线和图里的一样
      await expect(fig.locator(`.lsx__pair--${k} line.lsx__swatch`), `${scheme} ${k}`).toHaveCSS('stroke', COLOR[k]);
      await expect(fig.locator(`.lsx__pair--${k} line.lsx__swatch`), `${scheme} ${k}`).toHaveCSS('stroke-dasharray', DASH[k]);
      for (const h of await fig.locator(`.lsx__sched--${k} polyline.lsx__hitline`).all()) {
        await expect(h, `${scheme} ${k}`).toHaveCSS('stroke-linecap', 'round');
        await expect(h, `${scheme} ${k}`).toHaveCSS('stroke', CLEAR);
      }
      await expect(fig.locator(`.lsx__row-read[data-hl="${k}"]`), scheme).toHaveCSS('background-color', CLEAR);
    }
    await expect(fig.locator('.lsx__key text')).toHaveText(['常数', '余弦', 'WSD', '线性降到 0', 'WSD 开始衰减']);
    expect(await fig.locator('[data-v="cos-loss"]').evaluate((el) => getComputedStyle(el).color), scheme).toBe(COLOR.cos);
    // 真的用指针指着左边的余弦：两条余弦描 2.5px 的 --link-hl，别的线不变，第二行读数有底色
    await pointAtLine(page, hit(fig, 'cos', 0), 58, mobile);
    for (const c of await fig.locator('.lsx__sched--cos polyline.lsx__curve').all()) {
      await expect(c, scheme).toHaveCSS('stroke', hl);
      await expect(c, scheme).toHaveCSS('stroke-width', '2.5px');
    }
    for (const k of ['const', 'wsd', 'lin'] as const) await expect(fig.locator(`.lsx__sched--${k} polyline.lsx__curve`).first(), `${scheme} ${k}`).toHaveCSS('stroke', COLOR[k]);
    await expect(fig.locator('.lsx__pair--cos line.lsx__swatch'), scheme).toHaveCSS('stroke', COLOR.cos);
    await expect(fig.locator('.lsx__row-read[data-hl="cos"]'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(fig.locator('.lsx__row-read[data-hl="lin"]'), scheme).toHaveCSS('background-color', CLEAR);
    for (const p of PAIRS) await expect(fig.locator(`.lsx__pair--${p}`), `${scheme} ${p}`).toHaveCSS('opacity', p === 'cos' ? '1' : '0.25');
    // 指着右边的 WSD
    await pointAtLine(page, hit(fig, 'wsd', 1), 180, mobile);
    await expect(fig.locator('.lsx__sched--wsd polyline.lsx__curve').last(), scheme).toHaveCSS('stroke', hl);
    await expect(fig.locator('.lsx__sched--cos polyline.lsx__curve').first(), scheme).toHaveCSS('stroke', COLOR.cos);
    for (const p of PAIRS) await expect(fig.locator(`.lsx__pair--${p}`), `${scheme} ${p}`).toHaveCSS('opacity', p === 'wsd' ? '1' : '0.25');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.lsx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    const texts = [...svg.querySelectorAll<SVGTextElement>('text')];
    for (const t of texts) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const boxes = texts.map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of boxes.entries())
      for (const [nb, b] of boxes.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`${na} 压住 ${nb}`);
    return out;
  });
}

test('the figure fits, the frames carry their titles and ticks, and no label leaves the board or covers another at any setting', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.lsx__title')).toHaveText(['学习率（峰值是 1）', 'loss 的期望（对数刻度）']);
  await expect(fig.locator('text.lsx__ytick')).toHaveText(['0', '0.5', '1', '1', '10⁻²', '10⁻⁴']);
  await expect(fig.locator('text.lsx__tick')).toHaveText(['0', '500', '1000', '0', '500', '1000', '步数 t', '步数 t']);
  for (let d = 0; d <= 3; d++) {
    await to(fig, 'WSD 的衰减段', d);
    for (let s = 0; s <= 3; s++) {
      await to(fig, '梯度噪声 σ²', s);
      expect(await stray(fig), `decay ${d} noise ${s}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('the code is the 手撕 of the page, the page has six questions, and the answers carry their numbers', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/schedules.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def warmup_cosine(t, total, warmup, peak, lr_min):');
  for (const t of ["def wsd(t, total, warmup, decay, peak, shape='linear'):", 'def linear_to_zero(t, total, warmup, peak):', 'def schedule_free_sgd(grad, x1, lr, beta, steps):', 'y = (1 - beta) * z + beta * x', 'c = 1 / (t + 1)', 'drop = math.sqrt((t - (total - decay)) / decay)'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前 warmup_cosine 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  for (const t of ['def nqm', 'def figure_readouts', 'def _js', 'def _check_run', 'def _check_floor', 'def _check_decay', 'def _check_sf', 'def stationary_variance']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 3], ['计算', 1], ['对比', 1], ['开放', 0], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const qa = (id: string) => page.locator(`#interview .qi[data-qid="lrsched-${id}"]`);
  const cmp = qa('compare');
  await expect(cmp.locator('.qi__fig')).toHaveCount(1);
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  for (const s of ['在图上看。', '是线性降到 0 的 12.7 倍', '常数 990.5、WSD 891、余弦 549.95、线性降到 0 是 501（按峰值的步数）', '偏差的顺序正好和面积的顺序相反', '衰减段 100 步的 WSD', '排到余弦后面；500 步时是', '这是一个玩具，顺序只在这个设定里成立', '冷却 20% 的 WSD 能追上余弦'])
    await expect(cmp, s).toContainText(s);
  for (const s of ['\\sigma^2 = 0.02', '9.99\\times10^{-4}', '1.37\\times10^{-3}', '1.44\\times10^{-3}', '1.27\\times10^{-2}', '6.10\\times10^{-5}', '1.26\\times10^{-2}', '4.18\\times10^{-4}', '5.81\\times10^{-4}', '\\sigma^2 = 0', '9.00\\times10^{-5}', '3.44\\times10^{-4}', '\\sigma^2 = 0.004', '3.47\\times10^{-4}', '5.34\\times10^{-4}', '5.63\\times10^{-4}', '2.59\\times10^{-3}', '\\sigma^2 = 0.1', '3.32\\times10^{-3}', '5.83\\times10^{-3}', '6.51\\times10^{-3}', '6.32\\times10^{-2}', '1.87\\times10^{-3}', '9.78\\times10^{-4}', '7.40\\times10^{-5}', '1.62\\times10^{-4}', '1.80\\times10^{-3}', '8.16\\times10^{-4}'])
    await tex(cmp, s);
  const calc = qa('calc');
  for (const s of ['前 200 步预热', '最后 2000 步衰减：第 8000 步还是峰值', '合计 5490.95', '合计 8901', '合计 5001', '是余弦的 1.62 倍、线性降到 0 的 1.78 倍', '（余弦有 10% 的底）']) await expect(calc, s).toContainText(s);
  for (const s of ['T = 10000', '3\\times10^{-4}', 'u = (t - 200)/9800', '3\\times10^{-5} + 2.7\\times10^{-4}', 'u = 1/2', '1.65\\times10^{-4}', 'u = 0.898', '3.69\\times10^{-5}', '1.5\\times10^{-7}', '1000/2000 = 1.5\\times10^{-4}', '(1 - \\sqrt{0.5})', '8.79\\times10^{-5}', '(10000 - t)/9800', '3.06\\times10^{-5}', '201/2 = 100.5', '0.1\\cdot9800 + 0.9\\cdot9801/2 = 5390.45', '7800 + 2001/2', '9801/2'])
    await tex(calc, s);
  const warm = qa('warmup');
  for (const s of ['5 个 epoch 升到 3.2（8k 的 batch）', '256 的 batch 是 23.60%，8k 的不预热 24.84%，先用一段低的常数学习率 25.88%，逐步升 23.74%', '从 0.1 开始', '第 5 步开始（本页算的）', '都预热总步数的 10%（附录 A），本页的图预热 2%', 'Post-LN 和 Pre-LN 的细节见「norm 的位置：Post-LN、Pre-LN、Sandwich、Peri-LN」那一页。', '2609.33041（2 位作者，只看了摘要）'])
    await expect(warm, s).toContainText(s);
  for (const s of ['2/\\eta', '\\rho_\\infty = 2/(1-\\beta_2) - 1', '\\rho_t > 4', '\\beta_2 = 0.999', '\\eta_t = \\eta\\sqrt{1-\\beta_2^t}']) await tex(warm, s);
  const shapes = qa('shapes');
  for (const s of ['常降到峰值的 10%', '表 3 的 10 个问题里，除了 ViT，线性都和余弦持平或更好（论文的说法）', '117M 到 3.5B 的语言模型（C4，1 万步）', '衰减占总 token 的 10% 就够，2.5% 不够', '半衰期 5000 步（20B token）', '模型大小的 192 倍（Chinchilla 是 20 倍）', '冷却到总步数的 20% 左右收益不再增加', '短的冷却（不到 20%）', '在 0.1B 到 1.2B 上', '0.99 到 0.999 的衰减因子', '在 1B 和 8B 上', '锐度约是不衰减的 2 到 3 倍', '2607.12360（3 位作者，只看了摘要）', '同年的 2608.24814（7 位作者，只看了摘要）'])
    await expect(shapes, s).toContainText(s);
  for (const s of ['T_{\\text{cur}}/T_i', 'RG/\\sqrt T', '\\eta_t \\propto 1 - t/T', 'T - t', '1/(\\eta\\lambda)', 'S_1 = \\sum_i\\eta_i', 'L = L_0 + A\\,S_1^{-\\alpha} - C\\,S_2', '\\eta^2']) await tex(shapes, s);
  const free = qa('free');
  for (const s of ['论文把学习率记作', 'Polyak–Ruppert 平均', 'primal averaging（式 (6)–(7)）', '（论文把', '210M 上', '每批 2M token', '（AdamW 在 4M）', '120M 的模型、每个参数 1000 个 token 时', '所需的训练时间比线性衰减短 31%（线性衰减要多训 45%）', '每个参数 20 到 100 个 token', '150M 训到 32 倍 Chinchilla、300M 训到 16 倍', 'MLCommons 2024 AlgoPerf', '2607.10959（2 位作者，只看了摘要）'])
    await expect(free, s).toContainText(s);
  for (const s of ['y_t = (1-\\beta)z_t + \\beta x_t', 'c_{t+1} = 1/(t+1)', '\\beta = 0', '\\beta = 1', '\\beta \\approx 0.9', 'R = \\lVert x_1 - x^\\star\\rVert', '\\eta = R/(G\\sqrt T)', '\\mathbb E[F(x_T) - F(x^\\star)] \\le RG/\\sqrt T', 't/T', '\\sqrt{1-\\beta_2^t}', '(\\beta_1, \\beta_2) = (0.9, 0.95)', '(0.95, 0.99)', '1/\\sqrt t', 'O(1/\\sqrt T)'])
    await tex(free, s);
  const hand = qa('code');
  for (const s of ['LinearLR(1/W, 1, W − 1)', 'CosineAnnealingLR(T_max = T − W, eta_min)', 'LinearLR(1, 0, T − W)', 'LinearLR(1, 0, D)', 'torch 2.12.0、2.15.0 的 LinearLR 不收 0 作为起点的倍数', 'c = 1 / (t + 1)']) await expect(hand, s).toContainText(s);
  for (const s of ['1/W', 'W - 1', 'T - D', '1/(t+1)', '10^{-13}']) await tex(hand, s);
  const article = page.locator('.prose');
  for (const s of [
    '预热、衰减时 mid-training 换成什么数据，见「Mid-training 与退火：最后阶段喂什么数据」那一页。',
    'AdamW 的 weight decay 怎样跟着学习率调度变，见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。',
    'Adam 的偏差修正和二次函数上的梯度下降，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。',
    'WSD 最后 200 步衰减',
    '常数是线性降到 0 的 12.7 倍',
    '把 WSD 的衰减段拖到 500 步，它比线性降到 0 还低',
    '一个 5 维的二次函数，不是语言模型',
    '衰减段的面积约 67.18，线性的是 100.5（本页算的）',
    '和 40 万条随机轨迹的平均一致',
  ])
    await expect(article, s).toContainText(s);
  for (const s of ['\\sigma^2 = 0.02', '9.99\\times10^{-4}', 'D = 200', 's^\\ast = \\frac{\\eta\\sigma^2h}{2h - \\eta h^2} = \\frac{\\eta\\sigma^2}{2 - \\eta h}', '\\eta_t \\le 1', 'c_{t+1} = 1/(t+1)', '\\eta\\sigma^2/(2 - \\eta h)', '[0, T)', '[0, T]', '[0, 1]']) await tex(article, s);
  // 速览：三个数和要点里的数
  await expect(page.locator('#overview .stat__v')).toHaveText(['60%', '20%', '5 个 epoch']);
  for (const s of ['从 0.1 线性升到 3.2，top-1 错误率 23.74%，和 256 的 batch 的 23.60% 接近，不预热是 24.84%', '常降到峰值的 10%', '610M 的模型线性降到 0、每个参数 80 个 token', '每个参数 200 个 token', '衰减占总 token 的 10% 就够', '冷却段占到总步数的 20% 左右以后收益不再增加', '算力只要后者的 40%'])
    await expect(page.locator('#overview'), s).toContainText(s);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2607.10959', '2607.12360', '2608.24814', '2609.33041']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('sgd-momentum-adam and adamw-weight-decay list it as related both ways and point here, mid-training-annealing points here twice, the glossary sends WSD here, and it is the seventh page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['adamw-weight-decay', 'batch-size-noise-scale', 'hyperparameter-transfer', 'sgd-momentum-adam']);
  await expect(page.locator('#gl-wsd')).toHaveCount(1);
  await expect(page.locator('#gl-wsd .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const CASES = [
    ['optimization/sgd-momentum-adam/', '.prose', `学习率怎样预热、怎样降下来，见${TITLE}。`, true],
    ['optimization/adamw-weight-decay/', '.prose', `预热、余弦、WSD 这些调度本身，以及线性降到 0 为什么好，见${TITLE}。`, true],
    ['pretraining/mid-training-annealing/', '.prose', `学习率调度的形状、为什么衰减时 loss 降得快，见${TITLE}。`, false],
    ['pretraining/mid-training-annealing/', '#interview', `不同的形状体现了偏差和方差的权衡，这些见${TITLE}。`, false],
  ] as const;
  for (const [p, where, text, rel] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/lr-schedules/"]'), p).toHaveCount(rel ? 1 : 0);
    await expect(page.locator(where).filter({ hasText: text }), p).toHaveCount(1);
    await expect(page.locator(where), p).not.toContainText('留给以后讲优化的模块');
  }
  // 还在 mid-training-annealing：缩写表里 WSD 的「详解」链接到本页
  await expect(page.locator('#gl-wsd .gl-pop__link')).toHaveAttribute('href', /\/optimization\/lr-schedules\/$/);
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 7)).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'lion-sign-descent', 'muon', 'shampoo-soap', 'optimizer-memory', 'lr-schedules']);
  await expect(page.locator('article[data-topic="lr-schedules"]')).toContainText('6 道面试题 · 含手撕');
});
