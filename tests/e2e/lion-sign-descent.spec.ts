import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'optimization/lion-sign-descent/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['梯度方向 φ', '范数'] as const;
const LINES = {
  dir: "u = (g / n2 if n2 > 0 else 0 * g) if norm == 'l2' else np.sign(g)",
  dual: 'dual = float(g @ u)',
  step: 'return -(dual / sharpness) * u',
} as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['u', 'ulen', 'angle', 'dual', 'step'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
/** KaTeX 的公式：按源码找（渲染出来的字和 MathML 混在一起，不好按文字比） */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; the angle and the norm move the direction, the dual norm and the step', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.stx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  const on = fig.locator('.stx__ball--on');
  // 初值：30°、ℓ2；方向就是 g，圆标成当前的单位球
  for (const [name, v] of [['梯度方向 φ', '30°'], ['范数', 'ℓ2']] as const) await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', v);
  for (const [a, v] of [['data-angle', '30'], ['data-norm', '0']] as const) await expect(box, a).toHaveAttribute(a, v);
  expect(await reads(fig)).toEqual(['(0.87, 0.50)', '1.00', '0°', '1.00', '1.00']);
  await expect(on).toHaveCount(1);
  expect(await on.evaluate((el) => el.tagName)).toBe('circle');
  await expect(fig.locator('.stx__row-read[data-hl="dual"]')).toContainText('对偶范数 gᵀu = ‖g‖₂ = ');
  // 切到 ℓ∞（对比题和图示一节读的数）：方向跳到正方形的角，正方形标成当前的
  await slider(fig, '范数').press('End');
  await expect(slider(fig, '范数')).toHaveAttribute('aria-valuetext', 'ℓ∞');
  await expect(box).toHaveAttribute('data-norm', '1');
  expect(await reads(fig)).toEqual(['(1.00, 1.00)', '1.41', '15°', '1.37', '1.93']);
  expect(await on.evaluate((el) => el.tagName)).toBe('rect');
  await expect(fig.locator('.stx__row-read[data-hl="dual"]')).toContainText('对偶范数 gᵀu = ‖g‖₁ = ');
  // 45°：一步最长，2.00；圆点在 (39.43, 142.57)，右边的圆点在 ℓ∞ 曲线的最高处
  await to(fig, '梯度方向 φ', 3);
  await expect(slider(fig, '梯度方向 φ')).toHaveAttribute('aria-valuetext', '45°');
  await expect(box).toHaveAttribute('data-angle', '45');
  expect(await reads(fig)).toEqual(['(1.00, 1.00)', '1.41', '0°', '1.41', '2.00']);
  for (const [a, v] of [['cx', '39.43'], ['cy', '142.57']] as const) await expect(fig.locator('circle.stx__stepdot:not(.stx__swatch)'), a).toHaveAttribute(a, v);
  for (const [a, v] of [['cx', '305'], ['cy', '40.3']] as const) await expect(fig.locator('circle.stx__dot'), a).toHaveAttribute(a, v);
  // 15°：夹角 30°
  await to(fig, '梯度方向 φ', 1);
  expect(await reads(fig)).toEqual(['(1.00, 1.00)', '1.41', '30°', '1.22', '1.73']);
  // 两端：0° 和 90° 时 g 有一个坐标是 0，sign 取 0，方向落在边的中点，和 ℓ2 一样
  await slider(fig, '梯度方向 φ').press('Home');
  await expect(slider(fig, '梯度方向 φ')).toHaveAttribute('aria-valuetext', '0°');
  await expect(box).toHaveAttribute('data-angle', '0');
  expect(await reads(fig)).toEqual(['(1.00, 0.00)', '1.00', '0°', '1.00', '1.00']);
  await slider(fig, '梯度方向 φ').press('End');
  await expect(slider(fig, '梯度方向 φ')).toHaveAttribute('aria-valuetext', '90°');
  await expect(box).toHaveAttribute('data-angle', '90');
  expect(await reads(fig)).toEqual(['(0.00, 1.00)', '1.00', '0°', '1.00', '1.00']);
  // 回到 ℓ2、15°：方向又是 g
  await slider(fig, '范数').press('Home');
  await expect(slider(fig, '范数')).toHaveAttribute('aria-valuetext', 'ℓ2');
  await to(fig, '梯度方向 φ', 1);
  expect(await reads(fig)).toEqual(['(0.97, 0.26)', '1.00', '0°', '1.00', '1.00']);
  expect(await on.evaluate((el) => el.tagName)).toBe('circle');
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
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('stx__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

const PAIRS = ['g', 'cur', 'other', 'step'] as const;

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组和一行读数；图例的四对没有 key：g 和另一个范数点亮哪组都变淡，当前范数讲 dir 和 dual，一步讲 step
  const WANT = { dir: ['0.25', '1', '0.25', '0.25'], dual: ['0.25', '1', '0.25', '0.25'], step: ['0.25', '0.25', '0.25', '1'] } as const;
  for (const key of ['dir', 'dual', 'step'] as const) {
    const fig = await open(page);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(fig.locator(`.stx__row-read[data-hl="${key}"]`), key).toHaveAttribute('data-hl-on', '');
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    for (const [i, p] of PAIRS.entries()) await expect(fig.locator(`.stx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', WANT[key][i]);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着方向 u、右边的曲线（第 45 个点）、一步、读数、代码和方向；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  await pointAtLine(page, fig.locator('.stx__dir line.stx__hitline'), 0, mobile);
  await expect(lit).toContainText(LINES.dir);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAtLine(page, fig.locator('.stx__dual polyline.stx__hitline'), 45, mobile);
  await expect(lit).toContainText(LINES.dual);
  await pointAtLine(page, fig.locator('.stx__step line.stx__hitline'), 0, mobile);
  await expect(lit).toContainText(LINES.step);
  await point(fig.locator('.stx__row-read[data-hl="dir"]'), mobile);
  await expect(lit).toContainText(LINES.dir);
  await point(page.locator(`${CODE} .ac__ln[data-hl="dual"] span`).first(), mobile);
  await expect(lit).toContainText(LINES.dual);
  await pointAtLine(page, fig.locator('.stx__dir line.stx__hitline'), 0, mobile);
  await expect(lit).toContainText(LINES.dir);
  await expect(lit).toHaveCount(1);
  // 框、轴、单位球、看得见的线、圆点、图例和字都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.stx__frame', 'line.stx__axis', 'line.stx__grid', 'circle.stx__ball', 'line.stx__g', 'circle.stx__gtip', 'line.stx__u', 'circle.stx__utip', 'line.stx__stepline', 'circle.stx__stepdot', 'polyline.stx__curve', 'circle.stx__dot', 'line.stx__swatch', 'text.stx__name', 'text.stx__title', 'text.stx__tick', 'text.stx__ytick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the 手撕 of the page, the page has five questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/lion.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def lion_step(theta, g, m, lr, beta1=0.9, beta2=0.99, weight_decay=0.0):');
  await expect(code).toContainText('def steepest_step(g, norm, sharpness=1.0):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前 lion_step 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  for (const t of ['def figure_readouts', 'def figure_grad', 'def _check_lr', 'def _js']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 0], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="lion-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of [
    '默认在 30°',
    '方向是 (0.87, 0.50)，和梯度的夹角 0°，对偶范数 1.00，一步的长度 1.00',
    '方向变成 (1.00, 1.00)，长度 1.41，和梯度的夹角 15°，对偶范数 1.37，一步的长度 1.93',
    '拖到 45°，夹角 0°，对偶范数 1.41，一步的长度 2.00',
    '拖到 15°，夹角 30°，对偶范数 1.22，长度 1.73',
    '方向是 (1.00, 0.00)',
    '是 1.00 和 0°',
    '45° 时最高',
    '各坐标一样大时是',
    '一档的 2 倍',
    '的曲线平在 1',
  ])
    await expect(body, s).toContainText(s);
  // 答案里用 KaTeX 写的图上的数：ℓ∞ 曲线的式子和它在 45° 的最高值
  for (const s of ['\\cos\\varphi + \\sin\\varphi', '\\sqrt2']) await tex(body, s);
  const calc = page.locator('#interview .qi[data-qid="lion-calc"]');
  for (const s of ['是 33333 步（本页算的）', '框是 3.33，换成 1 时是 1（本页算的）', 'AdamW 的学习率都是 Lion 的 10 倍', '这是经验，不是定理', '最优的 weight decay 约 0.6，AdamW 约 0.1', '相应取 0.3 到 1']) await expect(calc, s).toContainText(s);
  for (const s of ['6.4\\times10^{-3}', '1.92\\times10^{-3}', '\\eta\\sqrt n', '1 - 3\\times10^{-5}', '8\\times10^{-3}']) await tex(calc, s);
  const what = page.locator('#interview .qi[data-qid="lion-what"]');
  for (const s of ['调成 0.95、0.98', '低约 2 个百分点', 'AdamW 最优的 batch 是 256、Lion 是 4096', '高 2.5 个百分点（77.9% 对 75.4%）', '差距最多 5%，有时还更好', '加速是 1.07 倍', '是 1.32 倍', '是否同样通不过这个检验，摘要没有说']) await expect(what, s).toContainText(s);
  const steep = page.locator('#interview .qi[data-qid="lion-steepest"]');
  for (const s of ['（证明在论文的附录 B）', '（本页的测试核对了）', '这是本页的读法，不是那两篇论文的说法', 'torch 默认的 0.9 和 0.999 不相等']) await expect(steep, s).toContainText(s);
  const article = page.locator('.prose');
  await expect(article).toContainText('见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。');
  await expect(article).toContainText('weight decay 乘学习率时每步的衰减和时间尺度，见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。');
  await expect(article).toContainText('用 LionW 做 LoRA 和全量微调时最好的学习率差多少，见「LoRA：低秩更新、α/r 与合并回去」那一页。');
  for (const s of ['默认在 30°', '一步的长度 1.00', '跳到正方形的角 (1.00, 1.00)', '差 15°，一步的长度变成 1.93；拖到 45°，长度 2.00', '落在正方形一条边的中点，和', '它走的方向不会跟着转', '平在 1，', '盖住），末端带圆点的点线是锐度', '是两个因子']) await expect(article, s).toContainText(s);
  await tex(article, '\\cos\\varphi + \\sin\\varphi');
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['3–10', '4096', '0.6']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2608.05136', '2609.35392']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the direction and the curve take the accent, g the text colour, the other norm the muted dashes of the legend, and pointing at a group lights it in --link-hl, shades its readout row and dims the legend pairs it does not hold, in both themes', async ({ page }, info) => {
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
    const u = fig.locator('.stx__dir line.stx__u');
    const utip = fig.locator('circle.stx__utip');
    const other = fig.locator('line.stx__u--other:not(.stx__swatch)');
    const g = fig.locator('line.stx__g:not(.stx__swatch)');
    const stepLine = fig.locator('line.stx__stepline');
    const stepDot = fig.locator('circle.stx__stepdot:not(.stx__swatch)');
    const curve = fig.locator('.stx__dual polyline.stx__curve');
    const otherCurve = fig.locator('polyline.stx__curve--other');
    const dot = fig.locator('circle.stx__dot');
    for (const l of [u, stepLine, curve]) expect(await style(l, 'stroke'), scheme).toBe(accent);
    for (const l of [utip, stepDot, dot]) expect(await style(l, 'fill'), scheme).toBe(accent);
    expect(await style(g, 'stroke'), scheme).toBe(text);
    for (const l of [other, otherCurve]) {
      expect(await style(l, 'stroke'), scheme).toBe(muted);
      await expect(l, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    }
    await expect(stepLine, scheme).toHaveCSS('stroke-dasharray', '2px, 2px');
    // 当前的单位球描 --text，另一个描 --viz-muted
    expect(await style(fig.locator('.stx__ball--on'), 'stroke'), scheme).toBe(text);
    expect(await style(fig.locator('.stx__ball:not(.stx__ball--on)'), 'stroke'), scheme).toBe(muted);
    // 图例的三条线和圆点和图里的一样
    const sw = fig.locator('.stx__key line.stx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).stroke)), scheme).toEqual([text, accent, muted]);
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).strokeDasharray)), scheme).toEqual(['none', 'none', '4px, 3px']);
    expect(await style(fig.locator('.stx__key circle.stx__swatch'), 'fill'), scheme).toBe(accent);
    await expect(fig.locator('.stx__key text')).toHaveText(['梯度 g', '当前范数', '另一个范数', '一步 Δθ（h = 1）']);
    expect(await style(fig.locator('[data-v="dual"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.stx__row-read[data-hl="${key}"]`);
    for (const k of ['dir', 'dual', 'step']) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (want: readonly string[]) => Promise.all(PAIRS.map((p, i) => expect(fig.locator(`.stx__pair--${p}`), `${scheme} ${p}`).toHaveCSS('opacity', want[i])));
    await pairs(['1', '1', '1', '1']);
    // 真的用指针指着方向 u：它变成 2.5px 的 --link-hl，末端的圆点填 --link-hl、描 1px 的 --text，透明的粗线 12px、只在描边上接指针，第一行读数有底色
    const hit = fig.locator('.stx__dir line.stx__hitline');
    await pointAtLine(page, hit, 0, mobile);
    await expect(fig.locator('.stx__dir'), scheme).toHaveAttribute('data-hl-on', '');
    await expect(u, scheme).toHaveCSS('stroke', hl);
    await expect(u, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(utip, scheme).toHaveCSS('fill', hl);
    await expect(utip, scheme).toHaveCSS('stroke', text);
    expect(await style(curve, 'stroke'), scheme).toBe(accent);
    expect(await style(stepLine, 'stroke'), scheme).toBe(accent);
    expect(await style(g, 'stroke'), scheme).toBe(text);
    await expect(hit, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hit, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hit, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(row('dir'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('dual'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '1', '0.25', '0.25']);
    // 指着右边的曲线：曲线变成 2.5px 的 --link-hl，圆点填 --link-hl，第二行读数有底色
    await pointAtLine(page, fig.locator('.stx__dual polyline.stx__hitline'), 45, mobile);
    await expect(curve, scheme).toHaveCSS('stroke', hl);
    await expect(curve, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(dot, scheme).toHaveCSS('fill', hl);
    await expect(dot, scheme).toHaveCSS('stroke', text);
    expect(await style(u, 'stroke'), scheme).toBe(accent);
    expect(await style(otherCurve, 'stroke'), scheme).toBe(muted);
    await expect(row('dual'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('dir'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '1', '0.25', '0.25']);
    // 指着一步：线变成 2.5px 的 --link-hl、还是点线，圆点填 --link-hl，第三行读数有底色
    await pointAtLine(page, fig.locator('.stx__step line.stx__hitline'), 0, mobile);
    await expect(stepLine, scheme).toHaveCSS('stroke', hl);
    await expect(stepLine, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(stepLine, scheme).toHaveCSS('stroke-dasharray', '2px, 2px');
    await expect(stepDot, scheme).toHaveCSS('fill', hl);
    expect(await style(curve, 'stroke'), scheme).toBe(accent);
    await expect(row('step'), scheme).not.toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '0.25', '0.25', '1']);
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.stx svg').evaluate((svg: SVGSVGElement) => {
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

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another at any angle or norm', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.stx__ytick')).toHaveText(['1', '1.2', '1.4']);
  await expect(fig.locator('text.stx__tick')).toHaveText(['−1', '0', '1', '0°', '45°', '90°', '梯度方向 φ']);
  await expect(fig.locator('text.stx__title')).toHaveText(['单位球（半径 1）', '对偶范数 gᵀu']);
  for (const n of [0, 1]) {
    await to(fig, '范数', n);
    for (let a = 0; a < 7; a++) {
      await to(fig, '梯度方向 φ', a);
      expect(await stray(fig), `norm ${n} angle ${a}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('sgd-momentum-adam and adamw-weight-decay list it as related both ways and point here, lora does not, and the module lists the three pages in order', async ({ page }) => {
  const TITLE = '「Lion 与符号更新：signSGD、Lion 与最速下降的范数视角」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['sgd-momentum-adam', 'adamw-weight-decay']);
  const CASES = [
    ['optimization/sgd-momentum-adam/', `按坐标取符号更新的 signSGD 和 Lion，见${TITLE}。`],
    ['optimization/adamw-weight-decay/', `换成 Lion 时学习率和 weight decay 怎样换算，见${TITLE}。`],
  ] as const;
  for (const [p, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/lion-sign-descent/"]'), p).toHaveCount(1);
    await expect(page.locator('.prose'), p).toContainText(text);
  }
  // lora 的 related 已有 5 个（前沿文件 D 节说不加），只从本页单向指过去
  await page.goto('sft-peft/lora/');
  await expect(page.locator('#related a[href$="optimization/lion-sign-descent/"]')).toHaveCount(0);
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'lion-sign-descent']);
  await expect(page.locator('article[data-topic="lion-sign-descent"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「优化器与训练动态」卡片：3 个知识点、16 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('3 个知识点 · 16 题');
});
