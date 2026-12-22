import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'optimization/adamw-weight-decay/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['学习率 η', 'λ', '衰减'] as const;
const LINES = {
  tau: 'return tau, tau / steps',
  decay: 'theta = theta * (1 - lr * weight_decay)',
  norm: 'return lr / math.sqrt(2 * decay - decay * decay)',
} as const;
const NB = '\u00a0';
const steps = (n: number) => `${n}${NB}步`;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['tau', 'ratio', 'last', 'init', 'end', 'eq'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; η, λ and the decay switch move the curves and the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.wdx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：η = 10⁻³、λ = 0.1、乘学习率；τ 正好是 10000 步，圆点在左边面板的右边框上
  for (const [name, v] of [['学习率 η', '10⁻³'], ['λ', '0.1'], ['衰减', '乘学习率']] as const) await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', v);
  for (const [a, v] of [['data-eta', '0.001'], ['data-lam', '0.1'], ['data-mode', '0']] as const) await expect(box, a).toHaveAttribute(a, v);
  expect(await reads(fig)).toEqual([steps(10000), '1.00', '9.5%', '36.8%', '0.066', '0.071']);
  await expect(fig.locator('circle.wdx__dot:not(.wdx__swatch)')).toHaveAttribute('cx', '186');
  await expect(fig.locator('.wdx__row-read[data-hl="tau"]')).toContainText('时间尺度 τ = 1/(ηλ) = ');
  // D263：第二行读数说的是指数移动平均里的份额，不是当前权重的
  await expect(fig.locator('.wdx__row-read[data-hl="decay"]')).toContainText('的更新在指数移动平均里占 ');
  // 对比题：η 拖到 3 × 10⁻³（最右一档），再切到「不乘学习率」
  await slider(fig, '学习率 η').press('End');
  await expect(slider(fig, '学习率 η')).toHaveAttribute('aria-valuetext', `3${NB}×${NB}10⁻³`);
  await expect(box).toHaveAttribute('data-eta', '0.003');
  expect(await reads(fig)).toEqual([steps(3333), '0.33', '25.9%', '5.0%', '0.12', '0.12']);
  const share = () => fig.locator('.wdx__share polyline.wdx__line').getAttribute('points');
  const faster = await share();
  await slider(fig, '衰减').press('End');
  await expect(slider(fig, '衰减')).toHaveAttribute('aria-valuetext', '不乘学习率');
  await expect(box).toHaveAttribute('data-mode', '1');
  // 三个取值都在一行里：「不乘学习率」比默认的 4.5em 取值列宽，601px 以上不放宽会折成两行
  const valueLines = await fig.locator('.viz-slider__value').evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  expect(valueLines).toHaveLength(3);
  for (const h of valueLines) expect(h, 'one line').toBeLessThan(2);
  expect(await reads(fig)).toEqual([steps(10000), '1.00', '9.5%', '36.8%', '0.20', '0.21']);
  await expect(fig.locator('.wdx__row-read[data-hl="tau"]')).toContainText('时间尺度 τ = 1/(10⁻³λ) = ');
  // 「不乘学习率」时左边只看 λ：拖 η 左边不动、右边动
  const free = await share();
  expect(free).not.toBe(faster);
  const norm = () => fig.locator('.wdx__norm polyline.wdx__line').getAttribute('points');
  const n3 = await norm();
  await slider(fig, '学习率 η').press('Home');
  await expect(slider(fig, '学习率 η')).toHaveAttribute('aria-valuetext', `2.5${NB}×${NB}10⁻⁴`);
  // 最宽的两个取值都在：η 的「2.5 × 10⁻⁴」不放宽取值列时伸出格子，1280px 下压到 λ 的名字上
  const over = await fig.locator('.viz-slider__value').evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over).toHaveLength(3);
  for (const o of over) expect(o, 'value inside its column').toBeLessThanOrEqual(0);
  expect(await share()).toBe(free);
  expect(await norm()).not.toBe(n3);
  expect(await reads(fig)).toEqual([steps(10000), '1.00', '9.5%', '36.8%', '0.018', '0.018']);
  // 切回「乘学习率」：η = 2.5 × 10⁻⁴ 时 τ 是训练的 4 倍，没有圆点
  await slider(fig, '衰减').press('Home');
  await expect(box).toHaveAttribute('data-mode', '0');
  expect(await reads(fig)).toEqual([steps(40000), '4.00', '2.5%', '77.9%', '0.027', '0.035']);
  await expect(fig.locator('circle.wdx__dot:not(.wdx__swatch)')).toHaveCount(0);
  // λ 的两端（η 回到 10⁻³）：图示一节读的数
  await to(fig, '学习率 η', 2);
  await expect(box).toHaveAttribute('data-eta', '0.001');
  await slider(fig, 'λ').press('End');
  await expect(slider(fig, 'λ')).toHaveAttribute('aria-valuetext', '1');
  await expect(box).toHaveAttribute('data-lam', '1');
  expect(await reads(fig)).toEqual([steps(1000), '0.10', '63.2%', '0.0%', '0.022', '0.022']);
  await expect(fig.locator('circle.wdx__dot:not(.wdx__swatch)')).toHaveAttribute('cx', '51');
  await slider(fig, 'λ').press('Home');
  await expect(slider(fig, 'λ')).toHaveAttribute('aria-valuetext', '0.01');
  expect(await reads(fig)).toEqual([steps(100000), '10.00', '1.0%', '90.5%', '0.097', '0.22']);
  await expect(fig.locator('circle.wdx__dot:not(.wdx__swatch)')).toHaveCount(0);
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
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('wdx__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组和一行读数；图例的三对（实线、虚线、圆点）没有 key，点亮的组里没有它讲的东西时变淡
  const PAIRS = { tau: ['0.25', '1', '1'], decay: ['1', '0.25', '0.25'], norm: ['1', '1', '0.25'] } as const;
  for (const key of ['tau', 'decay', 'norm'] as const) {
    const fig = await open(page);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(fig.locator(`.wdx__row-read[data-hl="${key}"]`), key).toHaveAttribute('data-hl-on', '');
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    for (const [i, p] of ['line', 'ref', 'dot'].entries()) await expect(fig.locator(`.wdx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', PAIRS[key][i]);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着份量曲线（第 50 个点）、1 − 1/e 的虚线和范数曲线（第 50 个点）、读数、代码和平衡值的虚线；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  await pointAtLine(page, fig.locator('.wdx__share polyline.wdx__hitline'), 50, mobile);
  await expect(lit).toContainText(LINES.decay);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAtLine(page, fig.locator('.wdx__tau line.wdx__hitline'), 0, mobile);
  await expect(lit).toContainText(LINES.tau);
  await pointAtLine(page, fig.locator('.wdx__norm polyline.wdx__hitline'), 50, mobile);
  await expect(lit).toContainText(LINES.norm);
  await point(fig.locator('.wdx__row-read[data-hl="tau"]'), mobile);
  await expect(lit).toContainText(LINES.tau);
  await point(page.locator(`${CODE} .ac__ln[data-hl="decay"] span`).first(), mobile);
  await expect(lit).toContainText(LINES.decay);
  await pointAtLine(page, fig.locator('.wdx__norm line.wdx__hitline'), 0, mobile);
  await expect(lit).toContainText(LINES.norm);
  await expect(lit).toHaveCount(1);
  // 框、格线、看得见的线、圆点、图例和字都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.wdx__frame', 'line.wdx__grid', 'polyline.wdx__line', 'line.wdx__ref', 'circle.wdx__dot', 'line.wdx__swatch', 'text.wdx__name', 'text.wdx__title', 'text.wdx__tick', 'text.wdx__ytick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the 手撕 of the page, the page has five questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/adamw.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def adamw_step(theta, g, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8,');
  await expect(code).toContainText('weight_decay=0.01, decoupled=True):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前 adamw_step 的 def 两行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  for (const t of ['def figure_readouts', 'def figure_decay', 'def _check_lr', 'def _js']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 0], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="wdecay-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of [
    '训练步数的 1.00 倍，最后 1000 步的更新占 9.5%，初始化还剩 36.8%，均方根从 0.020 走到 0.066，平衡值 0.071',
    '变成 3333 步（0.33 倍），初始化只剩 5.0%，均方根走到 0.12，已经在平衡值 0.12 上',
    '回到 10000 步、初始化 36.8%，均方根却走到 0.20、平衡值 0.21，是默认的 3 倍',
    '默认是 0.014',
    '时是 0.024，不乘学习率时仍是 0.014',
    '是 40000 步、训练的 4.00 倍，初始化还剩 77.9%，均方根 0.027 离平衡值 0.035 还远',
  ])
    await expect(body, s).toContainText(s);
  // D263：衰减不乘学习率时仍乘日程的系数；一维的参数不动要有「梯度一直是 0」这个条件
  await expect(body).toContainText('（有调度时是');
  await expect(page.locator('#interview .qi[data-qid="wdecay-code"]')).toContainText('梯度一直是 0 时，矩阵每步乘上');
  // KaTeX 写的数在 textContent 里出现三次，钉 TeX 注释：对比题里两个平衡值读数之比，计算题的范数和带动量的转角，图注里初始化剩下的份额
  const tex = (loc: Locator, t: string) => loc.locator('annotation[encoding="application/x-tex"]', { hasText: t });
  await expect(tex(body, '0.12/0.071')).toHaveCount(1);
  const calc = page.locator('#interview .qi[data-qid="wdecay-calc"]');
  for (const s of ['4.53', '0.0707', '平衡值读数 0.071', '0.0141 弧度（约 0.81°）', '弧度（约 0.19°）', '（6.40）', '（3.20）', '（0.0200 弧度）', '10000 步变成 5000 步', '偏差修正和动量']) await expect(calc, s).toContainText(s);
  for (const t of ['\\sqrt{4.096/0.19999} \\approx 4.53', '3.24\\times10^{-3}']) await expect(tex(calc, t), t).toHaveCount(1);
  const l2 = page.locator('#interview .qi[data-qid="wdecay-l2"]');
  for (const s of ['差约 950 倍', '缩到 0.990 和 9.900', '各缩了 0.098 和 0.0998', '相对低 15%']) await expect(l2, s).toContainText(s);
  const ema = page.locator('#interview .qi[data-qid="wdecay-ema"]');
  for (const s of ['是 33333 步（本页算的）', '约 4 个 epoch', '附录的文字写的是', '每个参数 80 个 token', '仍乘日程的系数']) await expect(ema, s).toContainText(s);
  const article = page.locator('.prose');
  await expect(article).toContainText('Adam 的更新式和偏差修正见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。');
  await expect(article).toContainText('数据有限时 weight decay 取多大，见「数据受限的 scaling：重复的 token 值多少」那一页。');
  for (const s of ['圆点落在左边面板的右边框上', '最后 1000 步的更新占了 63.2%，均方根很快停在 0.022', '圆点不见了，初始化还剩 90.5%', '左边不动，右边的平衡值和学习率成正比', '在指数移动平均里一共占的份额', '梯度大的坐标受的正则小得多', '只乘日程的系数', '偏差修正和动量']) await expect(article, s).toContainText(s);
  await expect(tex(article, '1/e \\approx 36.8\\%')).toHaveCount(1);
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['10000', '0.21', '15%']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2606.16899', '2608.24814', '2611.29588']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the curves take the accent, the dashed lines the muted colour of the legend, the dot the text colour, and pointing at a group lights it in --link-hl, shades its readout row and dims the legend pairs it does not hold, in both themes', async ({ page }, info) => {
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
    const shareLine = fig.locator('.wdx__share polyline.wdx__line');
    const normLine = fig.locator('.wdx__norm polyline.wdx__line');
    const tauRef = fig.locator('.wdx__tau line.wdx__ref');
    const eqRef = fig.locator('.wdx__norm line.wdx__ref');
    const dot = fig.locator('circle.wdx__dot:not(.wdx__swatch)');
    for (const l of [shareLine, normLine]) expect(await style(l, 'stroke'), scheme).toBe(accent);
    for (const l of [tauRef, eqRef]) {
      expect(await style(l, 'stroke'), scheme).toBe(muted);
      await expect(l, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    }
    expect(await style(dot, 'fill'), scheme).toBe(text);
    // 图例的实线、虚线和圆点和图里的一样
    const sw = fig.locator('.wdx__key line.wdx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).stroke)), scheme).toEqual([accent, muted]);
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).strokeDasharray)), scheme).toEqual(['none', '4px, 3px']);
    expect(await style(fig.locator('.wdx__key circle.wdx__swatch'), 'fill'), scheme).toBe(text);
    await expect(fig.locator('.wdx__key text')).toHaveText(['当前设定', '1 − 1/e 和平衡值', 'k = τ']);
    expect(await style(fig.locator('[data-v="tau"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.wdx__row-read[data-hl="${key}"]`);
    for (const k of ['tau', 'decay', 'norm']) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (want: readonly string[]) => Promise.all(['line', 'ref', 'dot'].map((p, i) => expect(fig.locator(`.wdx__pair--${p}`), `${scheme} ${p}`).toHaveCSS('opacity', want[i])));
    await pairs(['1', '1', '1']);
    // 真的用指针指着份量曲线：它变成 2.5px 的 --link-hl，透明的粗线 12px、只在描边上接指针，第二行读数有底色，别的不变
    const hit = fig.locator('.wdx__share polyline.wdx__hitline');
    await pointAtLine(page, hit, 50, mobile);
    await expect(fig.locator('.wdx__share'), scheme).toHaveAttribute('data-hl-on', '');
    await expect(shareLine, scheme).toHaveCSS('stroke', hl);
    await expect(shareLine, scheme).toHaveCSS('stroke-width', '2.5px');
    expect(await style(normLine, 'stroke'), scheme).toBe(accent);
    expect(await style(tauRef, 'stroke'), scheme).toBe(muted);
    await expect(hit, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hit, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hit, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(row('decay'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('tau'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['1', '0.25', '0.25']);
    // 指着 1 − 1/e 的虚线：它变成 2.5px 的 --link-hl、还是虚线，圆点填 --link-hl、描 1px 的 --text，第一行读数有底色
    await pointAtLine(page, fig.locator('.wdx__tau line.wdx__hitline'), 0, mobile);
    await expect(fig.locator('.wdx__tau'), scheme).toHaveAttribute('data-hl-on', '');
    await expect(tauRef, scheme).toHaveCSS('stroke', hl);
    await expect(tauRef, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(tauRef, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    await expect(dot, scheme).toHaveCSS('fill', hl);
    await expect(dot, scheme).toHaveCSS('stroke', text);
    expect(await style(eqRef, 'stroke'), scheme).toBe(muted);
    expect(await style(shareLine, 'stroke'), scheme).toBe(accent);
    await expect(row('tau'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('decay'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '1', '1']);
    // 指着范数曲线：范数曲线和平衡值的虚线一起亮，第三行读数有底色
    await pointAtLine(page, fig.locator('.wdx__norm polyline.wdx__hitline'), 50, mobile);
    await expect(normLine, scheme).toHaveCSS('stroke', hl);
    await expect(eqRef, scheme).toHaveCSS('stroke', hl);
    expect(await style(tauRef, 'stroke'), scheme).toBe(muted);
    await expect(row('norm'), scheme).not.toHaveCSS('background-color', CLEAR);
    await pairs(['1', '1', '0.25']);
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.wdx svg').evaluate((svg: SVGSVGElement) => {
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

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another at any η, λ or decay switch', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.wdx__ytick')).toHaveText(['0', '0.5', '1', '1', '0.1', '0.01']);
  await expect(fig.locator('text.wdx__tick')).toHaveText(['0', '5000', '10000', '回看的步数 k', '0', '5000', '10000', '步数']);
  await expect(fig.locator('text.wdx__title')).toHaveText(['回看 k 步的更新占多少', '每个坐标的均方根（对数轴）']);
  for (const m of [0, 1]) {
    await to(fig, '衰减', m);
    for (const [e, l] of [[0, 0], [4, 4], [2, 2], [4, 0]]) {
      await to(fig, '学习率 η', e);
      await to(fig, 'λ', l);
      expect(await stray(fig), `mode ${m} η ${e} λ ${l}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('sgd-momentum-adam lists it as related both ways and points here, data-constrained-scaling points here, and the module lists it second', async ({ page }) => {
  const TITLE = '「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['sgd-momentum-adam', 'lion-sign-descent', 'muon', 'lr-schedules', 'batch-size-noise-scale', 'hyperparameter-transfer']);
  await page.goto('optimization/sgd-momentum-adam/');
  await expect(page.locator('#related a[href$="optimization/adamw-weight-decay/"]')).toHaveCount(1);
  await expect(page.locator('.prose')).toContainText(`Adam 怎样加 weight decay，见${TITLE}。`);
  await page.goto('pretraining/data-constrained-scaling/');
  await expect(page.locator('#interview')).toContainText(`weight decay 本身怎样起作用（和 L2 的区别、乘不乘学习率、时间尺度和平衡范数），见${TITLE}。`);
  await expect(page.locator('#interview')).not.toContainText('留给以后讲优化器的模块');
  await expect(page.locator('#related a[href$="optimization/adamw-weight-decay/"]')).toHaveCount(0);
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 2)).toEqual(['sgd-momentum-adam', 'adamw-weight-decay']);
  await expect(page.locator('article[data-topic="adamw-weight-decay"]')).toContainText('5 道面试题 · 含手撕');
});
