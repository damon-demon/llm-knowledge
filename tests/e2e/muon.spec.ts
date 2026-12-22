import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'optimization/muon/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['方法', '步数 k'] as const;
const NB = '\u00a0';
const LINES = {
  norm: 'X = X / max(np.linalg.norm(X), eps)',
  poly: 'X = a * X + (b * A + c * A @ A) @ X',
  iter: 'for _ in range(int(steps)):',
} as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['fro', 'smin', 'smax', 'coef', 'slope', 'p1', 'min', 'max', 'err'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
/** KaTeX 的公式：按源码找（渲染出来的字和 MathML 混在一起，不好按文字比） */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);
/** 10 的幂：图里的读数用不换行的空格 */
const sci = (m: string, e: string) => `${m}${NB}×${NB}10${e}`;
const QUINTIC = ['1.29', sci('7.8', '⁻⁴'), '0.78', '3.4445σ − 4.7750σ³ + 2.0315σ⁵', '3.4445', '0.701'];
const CUBIC = ['1.29', sci('7.8', '⁻⁴'), '0.78', '1.5σ − 0.5σ³', '1.5', '1.000'];

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

/** 两个取值都在自己的格子里、只占一行（「五次」这样的字放不下时会折成两行，「10」放不下时伸出格子） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(2);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

test('every slider track is wider than 100px, every name and value fits, and the method and the number of steps move the singular values', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.nsx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  const title = fig.locator('text.nsx__title').nth(1);
  // 初值：五次、5 步
  for (const [name, v] of [['方法', '五次'], ['步数 k', '5']] as const) await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', v);
  for (const [a, v] of [['data-method', '1'], ['data-k', '5']] as const) await expect(box, a).toHaveAttribute(a, v);
  expect(await reads(fig)).toEqual([...QUINTIC, '0.37', '1.16', '0.63']);
  await expect(title).toHaveText('走 5 步以后的 16 个奇异值');
  // 正则不折叠空白：步数和「步」之间是不换行的空格
  await expect(fig.locator('.nsx__row-read[data-hl="iter"]')).toContainText(/走 5\u00a0步以后：最小 /);
  // 7 步以后读数停住（对比题和图示一节读的数）
  await to(fig, '步数 k', 7);
  await expect(box).toHaveAttribute('data-k', '7');
  expect(await reads(fig)).toEqual([...QUINTIC, '0.68', '1.13', '0.32']);
  await slider(fig, '步数 k').press('End');
  await expect(slider(fig, '步数 k')).toHaveAttribute('aria-valuetext', '10');
  await expect(title).toHaveText('走 10 步以后的 16 个奇异值');
  expect(await reads(fig)).toEqual([...QUINTIC, '0.68', '1.13', '0.32']);
  await inside(fig, '五次、10 步');
  // 0 步：就是除以 Frobenius 范数以后的样子；1 步
  await slider(fig, '步数 k').press('Home');
  await expect(slider(fig, '步数 k')).toHaveAttribute('aria-valuetext', '0');
  expect(await reads(fig)).toEqual([...QUINTIC, sci('7.8', '⁻⁴'), '0.78', '1.00']);
  await inside(fig, '五次、0 步');
  await slider(fig, '步数 k').press('ArrowRight');
  expect(await reads(fig)).toEqual([...QUINTIC, sci('2.7', '⁻³'), '1.18', '1.00']);
  // 切到三次：1 步、5 步、10 步
  await slider(fig, '方法').press('Home');
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', '三次');
  await expect(box).toHaveAttribute('data-method', '0');
  expect(await reads(fig)).toEqual([...CUBIC, sci('1.2', '⁻³'), '0.93', '1.00']);
  await to(fig, '步数 k', 5);
  expect(await reads(fig)).toEqual([...CUBIC, sci('5.9', '⁻³'), '1.00', '0.99']);
  await slider(fig, '步数 k').press('End');
  expect(await reads(fig)).toEqual([...CUBIC, '0.045', '1.00', '0.96']);
  await inside(fig, '三次、10 步');
  await slider(fig, '步数 k').press('Home');
  await inside(fig, '三次、0 步');
  await slider(fig, '方法').press('End');
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', '五次');
  expect(errors).toEqual([]);
});

/** 指着一条线：折线按坐标点在第 n 个点上，直线点在中点 */
async function pointAtLine(page: Page, hit: Locator, n: number, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el, i) => {
    const m = (el as SVGGraphicsElement).getScreenCTM()!;
    let p: { x: number; y: number };
    if (el instanceof SVGPolylineElement) p = el.points.getItem(i);
    else {
      const l = el as SVGLineElement;
      p = { x: (l.x1.baseVal.value + l.x2.baseVal.value) / 2, y: (l.y1.baseVal.value + l.y2.baseVal.value) / 2 };
    }
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  }, n);
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('nsx__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

const PAIRS = ['cur', 'other', 'exact', 'dot'] as const;

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组和一行读数；图例的四对没有 key：另一个方法和精确点亮哪组都变淡，当前方法讲 poly 和 iter，奇异值讲 iter
  const WANT = { norm: ['0.25', '0.25', '0.25', '0.25'], poly: ['1', '0.25', '0.25', '0.25'], iter: ['1', '0.25', '0.25', '1'] } as const;
  for (const key of ['norm', 'poly', 'iter'] as const) {
    const fig = await open(page);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(fig.locator(`.nsx__row-read[data-hl="${key}"]`), key).toHaveAttribute('data-hl-on', '');
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    for (const [i, p] of PAIRS.entries()) await expect(fig.locator(`.nsx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', WANT[key][i]);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着左边的曲线（第 60 个点）、右边的曲线（第 150 个点）、底下的短线、读数、代码和左边的曲线；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  await pointAtLine(page, fig.locator('.nsx__poly polyline.nsx__hitline'), 60, mobile);
  await expect(lit).toContainText(LINES.poly);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAtLine(page, fig.locator('.nsx__iter polyline.nsx__hitline'), 150, mobile);
  await expect(lit).toContainText(LINES.iter);
  await pointAtLine(page, fig.locator('.nsx__norm line.nsx__hitline'), 0, mobile);
  await expect(lit).toContainText(LINES.norm);
  await point(fig.locator('.nsx__row-read[data-hl="poly"]'), mobile);
  await expect(lit).toContainText(LINES.poly);
  await point(page.locator(`${CODE} .ac__ln[data-hl="iter"] span`).first(), mobile);
  await expect(lit).toContainText(LINES.iter);
  await pointAtLine(page, fig.locator('.nsx__poly polyline.nsx__hitline'), 60, mobile);
  await expect(lit).toContainText(LINES.poly);
  await expect(lit).toHaveCount(1);
  // 框、网格、点线、看得见的线、短线、圆点、图例和字都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.nsx__frame', 'line.nsx__grid', 'line.nsx__exact', 'polyline.nsx__curve', 'polyline.nsx__curve--other', 'line.nsx__rug', 'circle.nsx__dot', 'line.nsx__swatch', 'circle.nsx__swatch', 'text.nsx__name', 'text.nsx__title', 'text.nsx__tick', 'text.nsx__ytick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the 手撕 of the page, the page has six questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/muon.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def newton_schulz(G, coeffs=QUINTIC, steps=5, eps=1e-7):');
  await expect(code).toContainText('def muon_step(W, G, buf, lr, momentum=0.95, nesterov=True,');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前 newton_schulz 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  for (const t of ['def figure_readouts', 'def _check_matrix', 'def _js']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 3], ['计算', 1], ['对比', 1], ['开放', 0], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="muon-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of [
    '默认是五次、5 步，除以 Frobenius 范数 1.29 以后奇异值从',
    '到 0.78，走 5 步以后最小 0.37、最大 1.16，离 1 最远 0.63',
    '拖到 7 步，最小 0.68、最大 1.13，离 1 最远 0.32，再拖到 10 步也是这三个数',
    '最大 1.00，离 1 最远 0.99；拖到 10 步，最小 0.045，离 1 最远还是 0.96',
    '离 1 最远 1.00；走 1 步',
    '处到 1.20、在 1 处是 0.701，三次的在 1 处正好是 1',
    '离 1 最远约 0.32',
    '最后在 0.68 到 1.13 之间来回',
    '，三次走 10 步只到 0.045，五次走 5 步到 0.37、走 6 步到 1.05；五次走 5 步能把归一化以后大于约',
    '的奇异值都推到 0.68 以上，',
    '只到 0.05 左右（本页算的）',
  ])
    await expect(body, s).toContainText(s);
  // 答案里用 KaTeX 写的图上的数
  for (const s of ['7.8\\times10^{-4}', '5.9\\times10^{-3}', '2.7\\times10^{-3}', '1.2\\times10^{-3}', '\\sigma \\approx 0.55', 'p^\\prime(0) = 1.5', 'p(1) = 1', 'p^\\prime(0) = 3.4445', 'p(1) = 0.701', '1.5\\times10^{-3}']) await tex(body, s);
  const calc = page.locator('#interview .qi[data-qid="muon-calc"]');
  for (const s of ['时是 0.51%', '时是 4.1%（本页算的）', '时是 0.7%', '时是 0.5%', '约 52% 的训练算力', '（不算嵌入）', '按拟合的缩放律比，图 1a 里', '不算每步多出来的计算', '从 0.1B 的 1.4 倍降到 1.2B 的 1.1 倍', '约 1.3 倍，最高 1.4 倍', '直接用 AdamW 调好的学习率和 weight decay']) await expect(calc, s).toContainText(s);
  for (const s of ['6d^3', '30d^3', '30d^3/(6d^2B) = 5d/B', '2(2d_{\\text{in}}d_{\\text{out}}^2 + d_{\\text{out}}^3)', 'B = 4\\times10^6', 'B = 5\\times10^5', 'd = 768', 'B = 524288', 'd = 16384', 'B = 1.6\\times10^7', '1/\\sqrt{\\max(d_{\\text{out}}, d_{\\text{in}})}', '0.2\\times64 = 12.8', '0.2\\eta', '\\eta/64', '8\\times10^{-4}', '9\\times10^{-4}']) await tex(calc, s);
  const ns = page.locator('#interview .qi[data-qid="muon-ns"]');
  for (const s of ['Frobenius 范数是 1.29，最大的奇异值只剩 0.78', '图里走 7 步以后读数停在最小 0.68、最大 1.13', '只走 5 步就够了', '774M', '是 3.340，Keller Jordan 的系数是 3.398', '2.913 对 2.921', '本页没有核对它们的设定']) await expect(ns, s).toContainText(s);
  for (const s of ['7.8\\times10^{-4}', '5.9\\times10^{-3}', '\\epsilon = 10^{-7}', '(0, \\sqrt3)', '[0.7, 1.3]', '(3.4445, -4.7750, 2.0315)', 'p(1) = 0.701', 'p^\\prime(0) = 1.5']) await tex(ns, s);
  const which = page.locator('#interview .qi[data-qid="muon-which"]');
  for (const s of ['似乎推不出来，是经验', '（本页的测试核对了）', '32B 激活 / 1.04T 总参', '15.5T token', '最大 logit 很快超过 1000', '写明是一个假设', '2.15.0 的文档也这样建议：Muon 是给隐藏层的二维参数用的', '用不用要看任务（本页的读法）']) await expect(which, s).toContainText(s);
  for (const s of ['\\tau = 100', '\\gamma_j = \\tau/S_{\\max}^j', '\\sqrt{\\gamma_j}', '0.2\\sqrt{\\max(d_{\\text{out}}, d_{\\text{in}})}']) await tex(which, s);
  const steep = page.locator('#interview .qi[data-qid="muon-steepest"]');
  for (const s of ['（本页的测试核对了）', '这是推测，博客没有证明', '（本页的读法）', '代码是 buf.lerp_(grad, 1 - momentum)', '不累积的 Shampoo，并注明这个说法出自 Rohan Anil 2024 年的一条帖子。']) await expect(steep, s).toContainText(s);
  for (const s of ['\\eta = 10^{-3}', '\\lambda = 0.1', '\\beta = 0.95', '1/(1-\\beta)', '(\\operatorname{tr}\\Sigma/h)']) await tex(steep, s);
  const article = page.locator('.prose');
  for (const s of [
    '下的最速下降，见「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页。',
    '每步的衰减和时间尺度见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。',
    'Kimi K2 的 QK-Clip 逐个 head 的式子，见「QK-norm 与 attention logit 增长」那一页',
    '切分本身见「ZeRO-1/2/3 与 FSDP」那一页。',
    '除以 Frobenius 范数 1.29 以后是',
    '默认是五次、5 步，最小的奇异值到 0.37、最大的到 1.16；拖到 7 步，最小 0.68、最大 1.13，再往后读数不变',
    '大的已经是 1.00；拖到 10 步，最小的也只到 0.045',
    '到 0.78，就是右边底下的 16 条短线',
    '处到最高约 1.20、在',
    '处到最低约 0.68；',
    '奇异值涨上来以后就在 0.68 和 1.13 之间来回',
    '这些都是 16 个按式子取的奇异值在 float64 里精确算的示意。',
    '对比题里本页算的数，图里那个矩阵',
    '只用 numpy、math 和标准库的 numbers、decimal（守卫判断数和打印数时用）。',
  ])
    await expect(article, s).toContainText(s);
  for (const s of ['7.8\\times10^{-4}', '5.9\\times10^{-3}', '10^{-3}', 'p(1) = 0.701', '\\sigma \\approx 0.55', '\\sigma \\approx 1.05', '[0.682, 1.134]', 'p(0.682)']) await tex(article, s);
  // 这一段在「推导」和测试那一段各写一次，两处都要在
  await expect(article.locator('annotation[encoding="application/x-tex"]', { hasText: '[0.682, 1.134]' }), 'band').toHaveCount(2);
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['3.4445', '0.2', '0.51%']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2606.21514', '2608.26288', '2609.11655', '2610.30280']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the current curves take the accent, the other method the muted dashes, the exact line and the ticks the text colour, and pointing at a group lights it in --link-hl, shades its readout row and dims the legend pairs it does not hold, in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const muted = await tokenColor(page, '--viz-muted');
    const text = await tokenColor(page, '--text');
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const poly = fig.locator('.nsx__poly polyline.nsx__curve');
    const iter = fig.locator('.nsx__iter polyline.nsx__curve');
    const others = fig.locator('polyline.nsx__curve--other');
    const exact = fig.locator('line.nsx__exact:not(.nsx__swatch)');
    const rug = fig.locator('line.nsx__rug');
    const dots = fig.locator('circle.nsx__dot:not(.nsx__swatch)');
    await expect(others).toHaveCount(2);
    await expect(exact).toHaveCount(2);
    await expect(rug).toHaveCount(16);
    await expect(dots).toHaveCount(16);
    for (const l of [poly, iter]) expect(await style(l, 'stroke'), scheme).toBe(accent);
    for (const l of await others.all()) {
      expect(await style(l, 'stroke'), scheme).toBe(muted);
      await expect(l, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    }
    for (const l of await exact.all()) {
      expect(await style(l, 'stroke'), scheme).toBe(text);
      await expect(l, scheme).toHaveCSS('stroke-dasharray', '1px, 2px');
    }
    expect(await style(rug.first(), 'stroke'), scheme).toBe(text);
    expect(await style(dots.first(), 'fill'), scheme).toBe(accent);
    // 图例的三条线和圆点和图里的一样
    const sw = fig.locator('.nsx__key line.nsx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).stroke)), scheme).toEqual([accent, muted, text]);
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).strokeDasharray)), scheme).toEqual(['none', '4px, 3px', '1px, 2px']);
    expect(await style(fig.locator('.nsx__key circle.nsx__swatch'), 'fill'), scheme).toBe(accent);
    await expect(fig.locator('.nsx__key text')).toHaveText(['当前方法', '另一个方法', '精确：都是 1', '奇异值（走 k 步以后）']);
    expect(await style(fig.locator('[data-v="err"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.nsx__row-read[data-hl="${key}"]`);
    for (const k of ['norm', 'poly', 'iter']) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (want: readonly string[]) => Promise.all(PAIRS.map((p, i) => expect(fig.locator(`.nsx__pair--${p}`), `${scheme} ${p}`).toHaveCSS('opacity', want[i])));
    await pairs(['1', '1', '1', '1']);
    // 真的用指针指着左边的曲线：它变成 2.5px 的 --link-hl，透明的粗线 12px、两头是圆的、只在描边上接指针，第二行读数有底色
    const hit = fig.locator('.nsx__poly polyline.nsx__hitline');
    await pointAtLine(page, hit, 60, mobile);
    await expect(fig.locator('.nsx__poly'), scheme).toHaveAttribute('data-hl-on', '');
    await expect(poly, scheme).toHaveCSS('stroke', hl);
    await expect(poly, scheme).toHaveCSS('stroke-width', '2.5px');
    expect(await style(iter, 'stroke'), scheme).toBe(accent);
    expect(await style(others.first(), 'stroke'), scheme).toBe(muted);
    expect(await style(rug.first(), 'stroke'), scheme).toBe(text);
    await expect(hit, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hit, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hit, scheme).toHaveCSS('pointer-events', 'stroke');
    for (const h of [hit, fig.locator('.nsx__norm line.nsx__hitline')]) await expect(h, scheme).toHaveCSS('stroke-linecap', 'round');
    await expect(row('poly'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('iter'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['1', '0.25', '0.25', '0.25']);
    // 指着底下的短线：16 条都变成 2.5px 的 --link-hl，第一行读数有底色
    await pointAtLine(page, fig.locator('.nsx__norm line.nsx__hitline'), 0, mobile);
    await expect(rug.first(), scheme).toHaveCSS('stroke', hl);
    await expect(rug.last(), scheme).toHaveCSS('stroke-width', '2.5px');
    expect(await style(poly, 'stroke'), scheme).toBe(accent);
    expect(await style(dots.first(), 'fill'), scheme).toBe(accent);
    await expect(row('norm'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('poly'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '0.25', '0.25', '0.25']);
    // 指着右边的曲线：曲线变成 2.5px 的 --link-hl，圆点填 --link-hl、描 1px 的 --text，第三行读数有底色
    await pointAtLine(page, fig.locator('.nsx__iter polyline.nsx__hitline'), 150, mobile);
    await expect(iter, scheme).toHaveCSS('stroke', hl);
    await expect(iter, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(dots.first(), scheme).toHaveCSS('fill', hl);
    await expect(dots.last(), scheme).toHaveCSS('stroke', text);
    await expect(dots.last(), scheme).toHaveCSS('stroke-width', '1px');
    expect(await style(poly, 'stroke'), scheme).toBe(accent);
    expect(await style(rug.first(), 'stroke'), scheme).toBe(text);
    for (const l of await exact.all()) expect(await style(l, 'stroke'), scheme).toBe(text);
    await expect(row('iter'), scheme).not.toHaveCSS('background-color', CLEAR);
    await pairs(['1', '0.25', '0.25', '1']);
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.nsx svg').evaluate((svg: SVGSVGElement) => {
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

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another for either method at any number of steps', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.nsx__ytick')).toHaveText(['0.5', '1', '0.5', '1']);
  await expect(fig.locator('text.nsx__tick')).toHaveText(['0', '0.5', '1', '10⁻⁴', '10⁻³', '10⁻²', '10⁻¹', '1', 'σ', '归一化以后的 σ（对数刻度）']);
  await expect(fig.locator('text.nsx__title')).toHaveText(['一步：σ 换成 p(σ)', '走 5 步以后的 16 个奇异值']);
  for (const m of [0, 1]) {
    await to(fig, '方法', m);
    for (let k = 0; k <= 10; k++) {
      await to(fig, '步数 k', k);
      expect(await stray(fig), `method ${m} k ${k}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('lion-sign-descent and adamw-weight-decay list it as related both ways and point here, lora and deltanet-family point here one way, and the module lists it fourth', async ({ page }) => {
  const TITLE = '「Muon 与 MuonClip：Newton–Schulz 正交化」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['lion-sign-descent', 'shampoo-soap', 'adamw-weight-decay', 'hyperparameter-transfer']);
  const CASES = [
    ['optimization/lion-sign-descent/', `按奇异值而不是按坐标把更新拉平的 Muon，见${TITLE}。`, 1],
    ['optimization/adamw-weight-decay/', `Muon 怎样让更新的均方根对齐 AdamW、直接用 AdamW 调好的学习率和 weight decay，见${TITLE}。`, 1],
    ['sft-peft/lora/', `Muon 本身见${TITLE}。`, 0],
    ['architectures/deltanet-family/', `Muon 本身见${TITLE}。`, 0],
  ] as const;
  for (const [p, text, n] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/muon/"]'), p).toHaveCount(n);
    await expect(page.locator('.prose, #interview').filter({ hasText: text }), p).not.toHaveCount(0);
  }
  // reviewed: true 的两页不改，只从本页单向指过去
  for (const p of ['transformer/qk-norm/', 'transformer/attention-variants/']) {
    await page.goto(p);
    await expect(page.locator('a[href$="optimization/muon/"]'), p).toHaveCount(0);
  }
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 4)).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'lion-sign-descent', 'muon']);
  await expect(page.locator('article[data-topic="muon"]')).toContainText('6 道面试题 · 含手撕');
});
