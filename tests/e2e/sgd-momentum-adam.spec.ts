import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'optimization/sgd-momentum-adam/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['方法', 'κ', '学习率 η', '偏差修正'] as const;
const LINES = {
  momentum: 'return theta - lr * d, b',
  adam: 'return theta - lr * m_hat / (np.sqrt(v_hat) + eps), m, v',
  bias: 'm_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)',
} as const;
const NB = '\u00a0';
const sci = (m: string, e: string) => `${m}${NB}×${NB}10${e}`;
const step = (n: number) => `第${NB}${n}${NB}步`;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['ratio', 'first', 'sgd', 'dx', 'dy'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; the method, κ, η and the bias switch move the path and the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.opx');
  // 名字写短（D190 以后放不下会换行）：每个滑块的轨道都要比 100 像素宽，名字只占一行（一行约 23px）
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：SGD、κ = 100、η = 0.19、修正开
  for (const [name, v] of [['方法', 'SGD'], ['κ', '100'], ['学习率 η', '0.19'], ['偏差修正', '开']] as const) await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', v);
  for (const [a, v] of [['data-method', '0'], ['data-kappa', '100'], ['data-eta', '0.19'], ['data-bc', '0']] as const) await expect(box, a).toHaveAttribute(a, v);
  expect(await reads(fig)).toEqual([sci('5.7', '⁻³'), step(37), sci('5.7', '⁻³'), '0.019', '0.950']);
  await expect(fig.locator('.opx__first')).toHaveCount(0);
  const solid = () => fig.locator('.opx__curve polyline.opx__loss').getAttribute('points');
  const dashed = () => fig.locator('polyline.opx__loss--ref').getAttribute('points');
  expect(await solid()).toBe(await dashed());
  // 方法的三档：动量、Adam（第 1 步那一段只在 Adam 时有）
  await slider(fig, '方法').press('ArrowRight');
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', '动量');
  await expect(box).toHaveAttribute('data-method', '1');
  expect(await reads(fig)).toEqual([sci('5.2', '⁻³'), step(43), sci('5.7', '⁻³'), '0.019', '0.950']);
  expect(await solid()).not.toBe(await dashed());
  await slider(fig, '方法').press('End');
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', 'Adam');
  expect(await reads(fig)).toEqual([sci('3.2', '⁻³'), step(11), sci('5.7', '⁻³'), '0.190', '0.190']);
  await expect(fig.locator('.opx__first')).toHaveCount(1);
  await expect(fig.locator('[data-hl="bias"]')).toHaveCount(2);
  // 偏差修正的两端：关掉时第 1 步是 3.16 倍
  await slider(fig, '偏差修正').press('End');
  await expect(slider(fig, '偏差修正')).toHaveAttribute('aria-valuetext', '关');
  await expect(box).toHaveAttribute('data-bc', '1');
  expect(await reads(fig)).toEqual([sci('1.0', '⁻³'), step(24), sci('5.7', '⁻³'), '0.601', '0.601']);
  await expect(fig.locator('.opx__row-read[data-hl="bias"]')).toContainText('（都是 η 的 3.16 倍）');
  await slider(fig, '偏差修正').press('Home');
  await expect(fig.locator('.opx__row-read[data-hl="bias"]')).toContainText('（都是 η 的 1.00 倍）');
  // η 的两端和对比题用到的 0.05：Adam 在 κ 的两端轨迹一样
  await to(fig, '学习率 η', 2);
  await expect(slider(fig, '学习率 η')).toHaveAttribute('aria-valuetext', '0.05');
  expect(await reads(fig)).toEqual([sci('7.8', '⁻⁵'), step(11), sci('2.3', '⁻²'), '0.050', '0.050']);
  const path = () => fig.locator('polyline.opx__path').getAttribute('points');
  const at100 = await path();
  await slider(fig, 'κ').press('Home');
  await expect(slider(fig, 'κ')).toHaveAttribute('aria-valuetext', '1');
  await expect(box).toHaveAttribute('data-kappa', '1');
  expect(await path()).toBe(at100);
  expect(await reads(fig)).toEqual([sci('1.2', '⁻³'), step(24), sci('7.9', '⁻³¹'), '0.050', '0.050']);
  await slider(fig, 'κ').press('End');
  await slider(fig, '方法').press('Home');
  await expect(fig.locator('[data-v="first"]')).toHaveText('50 步内都没有');
  await expect(fig.locator('.opx__row-read[data-hl="momentum"]')).toHaveText(`SGD：50 步后 loss 是起点的 ${sci('2.3', '⁻²')}，50 步内都没有低于 1%`);
  await slider(fig, '方法').press('ArrowRight');
  expect(await reads(fig)).toEqual([sci('4.8', '⁻³'), step(23), sci('2.3', '⁻²'), '0.005', '0.250']);
  await slider(fig, '学习率 η').press('Home');
  await expect(slider(fig, '学习率 η')).toHaveAttribute('aria-valuetext', '0.01');
  await slider(fig, '学习率 η').press('End');
  await expect(slider(fig, '学习率 η')).toHaveAttribute('aria-valuetext', '0.19');
  expect(errors).toEqual([]);
});

/** 指着一条折线：折线的包围盒不贴着线，所以按坐标点在第 n 个点上 */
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
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('opx__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  /** 每个 key 在图里挂了几个元素（method 是「方法」的档）：轨迹一组、loss 曲线一组和第一行读数；bias 是第 1 步那一段和第三行读数；最后一项是图例的透明度 */
  const CASES = [
    ['momentum', 0, 3, '1'],
    ['adam', 2, 3, '1'],
    ['bias', 2, 2, '0.25'],
    ['momentum', 2, 0, '0.25'],
    ['bias', 0, 0, '0.25'],
  ] as const;
  for (const [key, method, n, legend] of CASES) {
    const fig = await open(page);
    await to(fig, '方法', method);
    await expect(fig.locator('.opx__key'), key).toHaveCSS('opacity', '1');
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), `${key} ${method}`).toHaveCount(n);
    await expect(page.locator('[data-hl-on]'), `${key} ${method}`).toHaveCount(n + 1);
    // 图例没有 key：讲的是轨迹和 loss 曲线，它们点亮时不变淡，别的点亮时变淡
    await expect(fig.locator('.opx__key'), `${key} ${method}`).toHaveCSS('opacity', legend);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着轨迹（第 30 个点）、loss 曲线（第 20 个点）和第一行读数，亮的是当前方法的 return。
  // 触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  await pointAtLine(page, fig.locator('.opx__walk polyline.opx__hitline'), 30, mobile);
  await expect(lit).toContainText(LINES.momentum);
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
  await slider(fig, '方法').press('End');
  await pointAtLine(page, fig.locator('.opx__curve polyline.opx__hitline'), 20, mobile);
  await expect(lit).toContainText(LINES.adam);
  // 第 1 步那一段：指着它的中点，亮的是偏差修正那一行
  await pointAtLine(page, fig.locator('.opx__first line.opx__hitline'), 0, mobile);
  await expect(lit).toContainText(LINES.bias);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAtLine(page, fig.locator('.opx__walk polyline.opx__hitline'), 30, mobile);
  await expect(lit).toContainText(LINES.adam);
  await slider(fig, '方法').press('Home');
  await point(fig.locator('.opx__row-read[data-hl="momentum"]'), mobile);
  await expect(lit).toContainText(LINES.momentum);
  await point(page.locator(`${CODE} .ac__ln[data-hl="adam"] span`).first(), mobile);
  await expect(lit).toContainText(LINES.adam);
  await pointAtLine(page, fig.locator('.opx__curve polyline.opx__hitline'), 20, mobile);
  await expect(lit).toContainText(LINES.momentum);
  await expect(lit).toHaveCount(1);
  // 框、等高线、十字、网格、线、圆点、图例和字都不接指针（第 1 步那一段只在 Adam 时有）
  await slider(fig, '方法').press('End');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.opx__frame', 'ellipse.opx__contour', 'line.opx__min', 'line.opx__grid', 'polyline.opx__path', 'polyline.opx__loss', 'line.opx__step1', 'circle.opx__end', 'circle.opx__start', 'line.opx__swatch', 'text.opx__name', 'text.opx__title', 'text.opx__tick', 'text.opx__ytick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the 手撕 of the page, the page has six questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/adam.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def sgd_momentum_step(theta, g, buf, lr, beta, nesterov=False):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前 sgd_momentum_step 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(0);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  // 1280 下一行放不下，签名拆成两行
  await expect(code).toContainText('def adam_step(theta, g, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8,');
  await expect(code).toContainText('bias_correction=True):');
  for (const t of ['def figure_readouts', 'def figure_path', 'def _check_lr', 'def _js']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="sgdadam-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of ['第 37 步才低于 1%', '第 43 步，反而更晚', '第 11 步', '一直没有低于 1%', '动量第 23 步低于 1%', '各走 0.050', '时 SGD 反而远好过 Adam，50 步后是']) await expect(body, s).toContainText(s);
  const calc = page.locator('#interview .qi[data-qid="sgdadam-calc"]');
  for (const s of ['13.5 步', '69.0 步', '692.8 步', '0.990', '0.091']) await expect(calc, s).toContainText(s);
  const bias = page.locator('#interview .qi[data-qid="sgdadam-bias"]');
  for (const s of ['3.16 倍', '0.447 倍', '约 6.57', '1.258 倍']) await expect(bias, s).toContainText(s);
  // KaTeX 写的读数在 textContent 里出现三次，钉 TeX 注释：对比题「在图上看」和「这是一个玩具」的 loss 比、Adam 的步长，偏差修正题的两个倍数
  const tex = (loc: Locator, t: string) => loc.locator('annotation[encoding="application/x-tex"]', { hasText: t });
  for (const t of ['5.7\\times10^{-3}', '5.2\\times10^{-3}', '3.2\\times10^{-3}', '2.3\\times10^{-2}', '4.8\\times10^{-3}', '7.8\\times10^{-5}', '7.9\\times10^{-31}', '1.2\\times10^{-3}', '4.2\\times10^{-2}', '3.7\\times10^{-4}', '0.8\\eta', '0.4\\eta'])
    await expect(tex(body, t), t).toHaveCount(1);
  for (const t of ['0.1/0.0316 \\approx 3.16', '0.1/0.224 \\approx 0.447']) await expect(tex(bias, t), t).toHaveCount(1);
  // D263 改写的句子：对比题里动量振荡的方向比 SGD 还慢，半衰期那一条说 v 减半而 √v 只降到 1/√2，「记号」多了往回数的步数和只在个别回答里用的符号
  for (const s of ['每步只缩到', '还慢，陡的方向要振荡很久']) await expect(body, s).toContainText(s);
  for (const s of ['也要这么久才减半', '这时只降到原来的']) await expect(calc, s).toContainText(s);
  for (const s of ['是往回数的步数', '只在个别回答里用的符号在那个回答里定义']) await expect(page.locator('.prose'), s).toContainText(s);
  for (const s of ['缩到 1% 只要约 23 步', '第 33 步和第 45 步']) await expect(page.locator('#interview .qi[data-qid="sgdadam-momentum"]'), s).toContainText(s);
  await expect(page.locator('#interview .qi[data-qid="sgdadam-why-adam"]')).toContainText('见「ZeRO-1/2/3 与 FSDP」那一页。');
  await expect(page.locator('#interview .qi[data-qid="sgdadam-calc"]')).toContainText('见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页。');
  const article = page.locator('.prose');
  await expect(article).toContainText('和 spike 的关系，见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页。');
  await expect(article).toContainText('梯度裁剪最早怎样提出，见「MLP 反向传播」那一页。');
  await expect(article).toContainText('再把「偏差修正」关掉，加粗的第一步变成原来的 3.16 倍长。');
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['3.16', '692.8', '2.3%']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2609.30957', '2609.37535']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the path and the solid curve take the accent, the dashed SGD curve and the contours the muted colour of the legend, and pointing at a group lights it in --link-hl, shades its readout row and dims the legend only for the first step, in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    await slider(fig, '方法').press('End');
    const accent = await tokenColor(page, '--accent');
    const muted = await tokenColor(page, '--viz-muted');
    const text = await tokenColor(page, '--text');
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const path = fig.locator('polyline.opx__path:not(.opx__swatch)');
    const curve = fig.locator('.opx__curve polyline.opx__loss');
    const dashed = fig.locator('polyline.opx__loss--ref');
    const step1 = fig.locator('line.opx__step1');
    expect(await style(path, 'stroke'), scheme).toBe(accent);
    expect(await style(curve, 'stroke'), scheme).toBe(accent);
    expect(await style(dashed, 'stroke'), scheme).toBe(muted);
    await expect(dashed, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    expect(await style(fig.locator('ellipse.opx__contour').first(), 'stroke'), scheme).toBe(muted);
    expect(await style(fig.locator('line.opx__min').first(), 'stroke'), scheme).toBe(text);
    expect(await style(step1, 'stroke'), scheme).toBe(text);
    await expect(step1, scheme).toHaveCSS('stroke-width', '3px');
    expect(await style(fig.locator('circle.opx__end'), 'fill'), scheme).toBe(accent);
    // 图例的实线、虚线和十字和图里的一样，字也是对的那一个的
    const sw = fig.locator('.opx__key line.opx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).stroke)), scheme).toEqual([accent, muted, text, text]);
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).strokeDasharray)), scheme).toEqual(['none', '4px, 3px', 'none', 'none']);
    await expect(fig.locator('.opx__key text')).toHaveText(['当前方法', 'SGD（同样的 κ、η）', '起点', '最低点']);
    expect(await style(fig.locator('.opx__key circle.opx__swatch'), 'fill'), scheme).toBe(await style(fig.locator('circle.opx__start:not(.opx__swatch)'), 'fill'));
    expect(await style(fig.locator('[data-v="ratio"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.opx__row-read[data-hl="${key}"]`);
    await expect(row('adam'), scheme).toHaveCSS('background-color', CLEAR);
    // 真的用指针指着轨迹：轨迹和 loss 实线变成 2.5px 的 --link-hl，终点填 --link-hl、描 1px 的 --text，透明的粗线 12px、只在描边上接指针，
    // 第一行读数有底色、第三行没有，虚线不变，讲轨迹的图例不变淡
    const hitline = fig.locator('.opx__walk polyline.opx__hitline');
    await pointAtLine(page, hitline, 30, mobile);
    await expect(fig.locator('.opx__walk'), scheme).toHaveAttribute('data-hl-on', '');
    await expect(path, scheme).toHaveCSS('stroke', hl);
    await expect(path, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(curve, scheme).toHaveCSS('stroke', hl);
    await expect(fig.locator('circle.opx__end'), scheme).toHaveCSS('fill', hl);
    await expect(fig.locator('circle.opx__end'), scheme).toHaveCSS('stroke', text);
    expect(await style(dashed, 'stroke'), scheme).toBe(muted);
    await expect(hitline, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hitline, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hitline, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(row('adam'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('bias'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(fig.locator('.opx__key'), scheme).toHaveCSS('opacity', '1');
    // 指着第 1 步那一段：它变成 4px 的 --link-hl，轨迹不亮，第三行读数有底色，图例变淡
    await pointAtLine(page, fig.locator('.opx__first line.opx__hitline'), 0, mobile);
    await expect(fig.locator('.opx__first'), scheme).toHaveAttribute('data-hl-on', '');
    await expect(step1, scheme).toHaveCSS('stroke', hl);
    await expect(step1, scheme).toHaveCSS('stroke-width', '4px');
    expect(await style(path, 'stroke'), scheme).toBe(accent);
    await expect(row('bias'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('adam'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(fig.locator('.opx__key'), scheme).toHaveCSS('opacity', '0.25');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.opx svg').evaluate((svg: SVGSVGElement) => {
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

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another at any method, κ or η', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.opx__ytick')).toHaveText(['0.5', '0', '−0.5', '1', '1%', '10⁻⁴', '10⁻⁸']);
  await expect(fig.locator('text.opx__tick')).toHaveText(['−1', '0', '1', '0', '25', '50', '步数']);
  await expect(fig.locator('text.opx__title')).toHaveText(['轨迹（x 平、y 陡）', 'loss ÷ 起点的 loss']);
  for (const m of [0, 2]) {
    await to(fig, '方法', m);
    for (const [k, e] of [[0, 0], [6, 5], [3, 2]]) {
      await to(fig, 'κ', k);
      await to(fig, '学习率 η', e);
      expect(await stray(fig), `method ${m} κ ${k} η ${e}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('training-stability and mlp-backprop list it as related both ways and point here, the glossary sends SGD here, and it opens the optimization module', async ({ page }) => {
  const TITLE = '「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['training-stability', 'mlp-backprop', 'adamw-weight-decay', 'lion-sign-descent', 'lr-schedules']);
  await expect(page.locator('#gl-sgd')).toHaveCount(1);
  await expect(page.locator('#gl-sgd .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const CASES = [
    ['pretraining/training-stability/', '#interview', `更新式和偏差修正的推导见${TITLE}。`],
    ['coding/mlp-backprop/', '#interview', `裁剪在优化器步里的位置、它和 Adam 的关系见${TITLE}。`],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/sgd-momentum-adam/"]'), p).toHaveCount(1);
    await expect(page.locator(where), p).toContainText(text);
  }
  await expect(page.locator('#gl-sgd .gl-pop__link')).toHaveAttribute('href', /\/optimization\/sgd-momentum-adam\/$/);
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids[0]).toBe('sgd-momentum-adam');
  await expect(page.locator('article[data-topic="sgd-momentum-adam"]')).toContainText('6 道面试题 · 含手撕');
  await page.goto('./');
  await expect(page.locator('a[data-module="optimization"]')).toHaveAttribute('href', /optimization\/$/);
});
