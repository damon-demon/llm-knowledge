import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'position-encoding/absolute-position/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['位置 m', '投影'] as const;
const LINES = {
  pe: 'return pe',
  dot: 'return pe[m] @ pe[n] / (np.linalg.norm(pe[m]) * np.linalg.norm(pe[n]))',
  proj: 'return q @ k / (np.linalg.norm(q) * np.linalg.norm(k))',
} as const;
const NB = '\u00a0';

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['c0', 'top', 'gap', 'sq'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
const top = (n: number) => `Δ${NB}=${NB}${n}`;

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; the position and the switch move the frame, the curves and the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.apx');
  // 名字写短（D190 以后放不下会换行）：每个滑块的轨道都要比 100 像素宽，名字只占一行（一行约 23px）
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：m = 8、不投影，实线和虚线重合
  await expect(slider(fig, '位置 m')).toHaveAttribute('aria-valuetext', '8');
  await expect(slider(fig, '投影')).toHaveAttribute('aria-valuetext', '不投影');
  await expect(box).toHaveAttribute('data-m', '8');
  await expect(box).toHaveAttribute('data-proj', '0');
  await expect(fig.locator('rect.apx__cell')).toHaveCount(1024);
  expect(await reads(fig)).toEqual(['1.000', top(0), '0.000', '16.000']);
  expect(await fig.locator('rect.apx__row').getAttribute('y')).toBe('45.5');
  const solid = () => fig.locator('polyline.apx__line:not(.apx__line--ref)').getAttribute('points');
  const dashed = () => fig.locator('polyline.apx__line--ref').getAttribute('points');
  expect(await solid()).toBe(await dashed());
  // 位置的两端：m = 31 和 m = 0，不投影时读数不变
  await slider(fig, '位置 m').press('End');
  await expect(slider(fig, '位置 m')).toHaveAttribute('aria-valuetext', '31');
  await expect(box).toHaveAttribute('data-m', '31');
  expect(await fig.locator('rect.apx__row').getAttribute('y')).toBe('114.5');
  expect(await reads(fig)).toEqual(['1.000', top(0), '0.000', '16.000']);
  expect(await solid()).toBe(await dashed());
  await slider(fig, '位置 m').press('Home');
  await expect(slider(fig, '位置 m')).toHaveAttribute('aria-valuetext', '0');
  expect(await fig.locator('rect.apx__row').getAttribute('y')).toBe('21.5');
  // 开关的两端：随机投影时 m = 0 的实线就是虚线，m = 8 时分开
  await slider(fig, '投影').press('End');
  await expect(slider(fig, '投影')).toHaveAttribute('aria-valuetext', '随机投影');
  await expect(box).toHaveAttribute('data-proj', '1');
  expect(await reads(fig)).toEqual(['0.691', top(0), '0.000', '16.000']);
  expect(await solid()).toBe(await dashed());
  await to(fig, '位置 m', 8);
  expect(await reads(fig)).toEqual(['0.764', top(12), '0.329', '16.000']);
  expect(await solid()).not.toBe(await dashed());
  expect(await fig.locator('circle.apx__top:not(.apx__swatch)').getAttribute('cx')).toBe('110');
  await slider(fig, '位置 m').press('End');
  expect(await reads(fig)).toEqual(['0.760', top(0), '0.128', '16.000']);
  await slider(fig, '投影').press('Home');
  await expect(slider(fig, '投影')).toHaveAttribute('aria-valuetext', '不投影');
  await expect(box).toHaveAttribute('data-proj', '0');
  expect(await reads(fig)).toEqual(['1.000', top(0), '0.000', '16.000']);
  expect(errors).toEqual([]);
});

/** 指着一条曲线：折线的包围盒不贴着线，所以按坐标点在第 30 个点上 */
async function pointAtCurve(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const p = (el as SVGPolylineElement).points.getItem(30);
    const m = (el as SVGPolylineElement).getScreenCTM()!;
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('apx__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  /** 每个 key 在图里挂了几个元素（proj 要先打开开关）：热图一组和平方和的读数、曲线一组和第一行读数；最后一项是图例的透明度 */
  const CASES = [
    ['pe', 0, 2, '0.25'],
    ['dot', 0, 2, '1'],
    ['proj', 1, 2, '1'],
    ['proj', 0, 0, '0.25'],
  ] as const;
  for (const [key, proj, n, legend] of CASES) {
    const fig = await open(page);
    if (proj) await slider(fig, '投影').press('End');
    await expect(fig.locator('.apx__key'), key).toHaveCSS('opacity', '1');
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), `${key} ${proj}`).toHaveCount(n);
    await expect(page.locator('[data-hl-on]'), `${key} ${proj}`).toHaveCount(n + 1);
    // 图例没有 key：讲的是曲线，曲线点亮时不变淡，别的点亮时变淡
    await expect(fig.locator('.apx__key'), `${key} ${proj}`).toHaveCSS('opacity', legend);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着热图（落到透明的矩形上），亮的是 sinusoidal 的 return
  await point(fig.locator('rect.apx__hit'), mobile);
  await expect(lit).toContainText(LINES.pe);
  await pointAtCurve(page, fig.locator('polyline.apx__hitline').nth(1), mobile);
  await expect(lit).toContainText(LINES.dot);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(fig.locator('.apx__row-read[data-hl="pe"]'), mobile);
  await expect(lit).toContainText(LINES.pe);
  await slider(fig, '投影').press('End');
  await pointAtCurve(page, fig.locator('polyline.apx__hitline').nth(1), mobile);
  await expect(lit).toContainText(LINES.proj);
  // 格子、框、线、圆点、网格、图例和字都不接指针：格子的中间落到的是透明的矩形
  const b = (await fig.locator('rect.apx__cell').nth(500).boundingBox())!;
  const at = await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [b.x + b.width / 2, b.y + b.height / 2]);
  expect(at).toBe('apx__hit');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.apx__cell', 'rect.apx__frame', 'rect.apx__row', 'line.apx__grid', 'polyline.apx__line', 'circle.apx__top', 'line.apx__swatch', 'text.apx__name', 'text.apx__rowname', 'text.apx__tick', 'text.apx__ytick', 'text.apx__mlabel'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the 手撕 of the page, the page has five questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/position-encoding/absolute_position.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def sinusoidal(T, d, base=10000.0):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前 sinusoidal 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(code).toContainText('def learned_lookup(table, positions):');
  for (const t of ['def figure_readouts', 'def figure_curve', 'def projections', 'def _check_d']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="abspos-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of ['读数一直是「最多相差 0.000」', '最多相差 0.329', '余弦是 0.764', '最多相差 0.128 到 0.329']) await expect(body, s).toContainText(s);
  await expect(page.locator('#interview .qi[data-qid="abspos-calc"]')).toContainText('6.06');
  await expect(page.locator('#interview .qi[data-qid="abspos-calc"]')).toContainText('786,432');
  await expect(page.locator('#interview .qi[data-qid="abspos-shift"]')).toContainText('见「RoPE 旋转位置编码」那一页。');
  const article = page.locator('.prose');
  await expect(article).toContainText('RoPE 本身见「RoPE 旋转位置编码」那一页；嵌入为什么要乘上');
  await expect(article).toContainText('见「Weight Tying 与 Embedding 设计」那一页。');
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['6.06 × 10⁴', '786,432', '4.92 / 4.92']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  await expect(article).not.toContainText('2607.18759');
  await expect(page.locator('#overview')).not.toContainText('2607.18759');
  await expect(page.locator(FIG)).not.toContainText('2607.18759');
  await expect(page.locator('#interview')).toContainText('2607.18759');
});

test('the cells and the solid line take the accent and the dashed line the muted colour of their legend swatches, and pointing at a group outlines it in --link-hl without stroking the cells, shades its readout row and dims the rest (the legend only while the heatmap is lit), in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'opacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const muted = await tokenColor(page, '--viz-muted');
    const cell = fig.locator('rect.apx__cell').nth(1);
    const solid = fig.locator('.apx__curves polyline.apx__line:not(.apx__line--ref)');
    const dashed = fig.locator('.apx__curves polyline.apx__line--ref');
    expect(await style(cell, 'fill'), scheme).toBe(accent);
    expect(await style(solid, 'stroke'), scheme).toBe(accent);
    expect(await style(dashed, 'stroke'), scheme).toBe(muted);
    await expect(dashed, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    // 图例的实线、虚线和圆点和图里的一样，字也是对的那一个的
    const sw = fig.locator('.apx__key line.apx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).stroke)), scheme).toEqual([accent, muted]);
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).strokeDasharray)), scheme).toEqual(['none', '4px, 3px']);
    await expect(fig.locator('.apx__key text')).toHaveText(['位置 m 的曲线', 'm = 0 的曲线', '实线的最高点']);
    expect(await style(fig.locator('.apx__key circle.apx__swatch'), 'fill'), scheme).toBe(accent);
    expect(await style(fig.locator('[data-v="gap"]'), 'color'), scheme).toBe(accent);
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const heat = fig.locator('.apx__heat');
    const curves = fig.locator('.apx__curves');
    const row = (key: string) => fig.locator(`.apx__row-read[data-hl="${key}"]`);
    await expect(row('pe'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(curves, scheme).toHaveCSS('opacity', '1');
    // 真的用指针指着热图：框描 2.5px 的 --link-hl，格子不描边（描了就连成一片），透明的矩形没有边、照样接指针，
    // 平方和那一行有底色，曲线一组和图例变淡
    const hit = heat.locator('rect.apx__hit');
    await point(hit, mobile);
    await expect(heat, scheme).toHaveAttribute('data-hl-on', '');
    await expect(cell, scheme).toHaveCSS('stroke', 'none');
    expect(await style(cell, 'fill'), scheme).toBe(accent);
    await expect(heat.locator('rect.apx__frame'), scheme).toHaveCSS('stroke', hl);
    await expect(heat.locator('rect.apx__frame'), scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(hit, scheme).toHaveCSS('stroke', 'none');
    await expect(hit, scheme).toHaveCSS('fill', CLEAR);
    await expect(hit, scheme).toHaveCSS('pointer-events', 'all');
    await expect(row('pe'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('dot'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(curves, scheme).toHaveCSS('opacity', '0.25');
    await expect(fig.locator('.apx__key'), scheme).toHaveCSS('opacity', '0.25');
    // 指着实线：两条线变成 2.5px 的 --link-hl（虚线仍是虚的），圆点填 --link-hl，透明的粗线 12px 宽、只在描边上接指针，
    // 第一行读数有底色，热图一组变淡，讲这两条线的图例不变淡
    const hitline = curves.locator('polyline.apx__hitline').nth(1);
    await pointAtCurve(page, hitline, mobile);
    await expect(curves, scheme).toHaveAttribute('data-hl-on', '');
    await expect(solid, scheme).toHaveCSS('stroke', hl);
    await expect(solid, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(dashed, scheme).toHaveCSS('stroke', hl);
    await expect(dashed, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    await expect(curves.locator('circle.apx__top'), scheme).toHaveCSS('fill', hl);
    await expect(hitline, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hitline, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hitline, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(row('dot'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('pe'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(heat, scheme).toHaveCSS('opacity', '0.25');
    await expect(fig.locator('.apx__key'), scheme).toHaveCSS('opacity', '1');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.apx svg').evaluate((svg: SVGSVGElement) => {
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

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another at any position with either switch state', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.apx__ytick')).toHaveText(['0', '8', '16', '24', '31', '1', '0.5', '0']);
  await expect(fig.locator('text.apx__tick')).toHaveText(['0', '8', '16', '24', '31', '0', '16', '32', '48', '63']);
  await expect(fig.locator('text.apx__rowname')).toHaveText(['位置', '维度', '余弦', 'Δ']);
  for (const p of [0, 1]) {
    await to(fig, '投影', p);
    for (const m of [0, 1, 8, 16, 30, 31]) {
      await to(fig, '位置 m', m);
      await expect(fig.locator('.apx')).toHaveAttribute('data-m', String(m));
      expect(await stray(fig), `proj ${p} m ${m}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('every related page lists it back, rope and chat-template point here, and it is the first page of the module', async ({ page }) => {
  const TITLE = '「绝对位置编码：sinusoidal 与可学习的位置嵌入」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['rope']);
  for (const p of related) {
    await page.goto(`position-encoding/${p}/`);
    await expect(page.locator('#related a[href$="position-encoding/absolute-position/"]'), p).toHaveCount(1);
  }
  await page.goto('position-encoding/rope/');
  await expect(page.locator('.prose')).toContainText(`（1706.03762 的 sinusoidal，或者可学习的位置嵌入，见${TITLE}）`);
  await page.goto('sft-peft/chat-template/');
  await expect(page.locator('.prose')).toContainText(`这种位置嵌入见${TITLE}）`);
  await page.goto('position-encoding/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['absolute-position', 'rope', 'rope-interpolation', 'rope-base-length', 'partial-rope']);
  await expect(page.locator('article[data-topic="absolute-position"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「位置编码」卡片：5 个知识点、28 道题
  await page.goto('');
  await expect(page.locator('a[data-module="position-encoding"]')).toContainText('5 个知识点 · 28 题');
});
