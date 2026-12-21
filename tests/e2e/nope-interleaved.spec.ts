import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'position-encoding/nope-interleaved/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['位置 m', '温度'] as const;
const LINES = {
  layers: 'return (np.arange(n_layers) + 1) % interval == 0',
  uniform: 'return w @ v',
  llama4: 'return 1.0 + attn_scale * np.log1p(np.floor((p + 1) / floor_scale))',
  plain: 'return 1.0 / (1.0 + (T - 1) * np.exp(-scale * gap))',
} as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const v = (fig: Locator, key: string) => fig.locator(`[data-v="${key}"]`).textContent();
const curve = (fig: Locator) => Promise.all(['w13', 'w20', 'w24', 'scale'].map((k) => v(fig, k)));

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; the position moves the frame and the temperature switch lifts the curve from 8192 on', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.nox');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：位置 8、不调温度
  await expect(slider(fig, '位置 m')).toHaveAttribute('aria-valuetext', '8');
  await expect(slider(fig, '温度')).toHaveAttribute('aria-valuetext', '不调');
  await expect(box).toHaveAttribute('data-m', '8');
  await expect(box).toHaveAttribute('data-temp', '0');
  // 顶上 48 层，第 3、7、…、47 层（从 0 数）不加位置编码
  await expect(fig.locator('.nox__layers rect.nox__layer')).toHaveCount(48);
  expect(await fig.locator('.nox__layers rect.nox__layer--nope').evaluateAll((els) => els.map((el) => el.getAttribute('data-l')))).toEqual(
    Array.from({ length: 12 }, (_, i) => String(4 * i + 3)),
  );
  await expect(fig.locator('rect.nox__bar')).toHaveCount(64);
  expect(await v(fig, 'frac')).toBe('1/9');
  expect(await fig.locator('rect.nox__cur').getAttribute('x')).toBe('61.2');
  expect(await curve(fig)).toEqual(['0.497', '0.008', '0.000', '1.000']);
  const ref = fig.locator('polyline.nox__line--ref');
  const cur = fig.locator('polyline.nox__line:not(.nox__line--ref)');
  expect(await cur.getAttribute('points')).toBe(await ref.getAttribute('points'));
  // 位置的两端
  await slider(fig, '位置 m').press('Home');
  await expect(box).toHaveAttribute('data-m', '0');
  expect(await v(fig, 'frac')).toBe('1/1');
  await slider(fig, '位置 m').press('End');
  await expect(slider(fig, '位置 m')).toHaveAttribute('aria-valuetext', '63');
  expect(await v(fig, 'frac')).toBe('1/64');
  expect(await fig.locator('rect.nox__cur').getAttribute('x')).toBe('182.2');
  // 温度切到 Llama 4：T ≤ 4096 的三个点不动，从 8192 起实线高出来，虚线不动
  const plain = (await ref.getAttribute('points'))!;
  await slider(fig, '温度').press('End');
  await expect(slider(fig, '温度')).toHaveAttribute('aria-valuetext', 'Llama 4');
  await expect(box).toHaveAttribute('data-temp', '1');
  expect(await curve(fig)).toEqual(['0.649', '0.380', '0.316', '1.486']);
  expect(await ref.getAttribute('points')).toBe(plain);
  const pts = (await cur.getAttribute('points'))!.split(' ');
  expect(pts.slice(0, 3)).toEqual(plain.split(' ').slice(0, 3));
  expect(pts[3]).toBe('259,90.65');
  expect(plain.split(' ')[3]).toBe('259,107.3');
  await expect(fig.locator('.nox__row-read[data-hl="llama4"]')).toContainText('Llama 4：目标的权重在 T = 8192 时 0.649');
  await slider(fig, '温度').press('Home');
  expect(await curve(fig)).toEqual(['0.497', '0.008', '0.000', '1.000']);
  expect(errors).toEqual([]);
});

/** 透明的粗线是一条折线，外框的中心不在线上，hover 等不到它接指针：取第 8、9 个点（T = 2^17、2^18）的中点，算出它在屏幕上的位置，确认那里最上面的是它，再把指针移过去 */
async function pointAtCurve(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const pl = el as SVGPolylineElement;
    const [a, b] = [pl.points.getItem(7), pl.points.getItem(8)];
    const [x, y] = [(a.x + b.x) / 2, (a.y + b.y) / 2];
    const m = pl.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('nox__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  /** 每个 key 在图里挂了几个元素（按「温度」的档）：一组图形加一行读数 */
  const CASES = [
    ['layers', 0, 2],
    ['uniform', 0, 2],
    ['plain', 0, 2],
    ['plain', 1, 0],
    ['llama4', 1, 2],
    ['llama4', 0, 0],
  ] as const;
  for (const [key, temp, n] of CASES) {
    const fig = await open(page);
    if (temp) await slider(fig, '温度').press('End');
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), `${key} ${temp}`).toHaveCount(n);
    await expect(page.locator('[data-hl-on]'), `${key} ${temp}`).toHaveCount(n + 1);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着顶上一行、柱子（落到透明的矩形上）、曲线（落到透明的粗线上），亮的是各自的那一行
  await point(fig.locator('.nox__layers rect.nox__hit'), mobile);
  await expect(lit).toContainText(LINES.layers);
  await point(fig.locator('.nox__bars rect.nox__hit'), mobile);
  await expect(lit).toContainText(LINES.uniform);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAtCurve(page, fig.locator('polyline.nox__hitline'), mobile);
  await expect(lit).toContainText(LINES.plain);
  await slider(fig, '温度').press('End');
  await pointAtCurve(page, fig.locator('polyline.nox__hitline'), mobile);
  await expect(lit).toContainText(LINES.llama4);
  await point(fig.locator('.nox__row-read[data-hl="layers"]'), mobile);
  await expect(lit).toContainText(LINES.layers);
  // 格子、柱子、框、线、网格和字都不接指针：格子和柱子的中间落到的是透明的矩形
  const at = async (loc: Locator) => {
    const b = (await loc.boundingBox())!;
    return page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [b.x + b.width / 2, b.y + b.height / 2]);
  };
  expect(await at(fig.locator('rect.nox__layer').nth(7))).toBe('nox__hit');
  expect(await at(fig.locator('rect.nox__bar[data-k="2"]'))).toBe('nox__hit');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.nox__layer', 'rect.nox__bar', 'rect.nox__cur', 'line.nox__grid', 'line.nox__floor', 'polyline.nox__line', 'rect.nox__swatch', 'text.nox__rowname', 'text.nox__tick', 'text.nox__ytick', 'text.nox__flabel', 'text.nox__name'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the page\'s optional solution with no 手撕 question, the page has six questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/position-encoding/nope_interleaved.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def nope_layers(n_layers, interval):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前 nope_layers 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  for (const t of ['def ssmax(z, s):', 'def swan_scale(p, a=362.0):']) await expect(code, t).toContainText(t);
  for (const t of ['def figure_readouts', 'def figure_curve', 'def _check_positions']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 2], ['对比', 1], ['开放', 1], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="nope-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of ['时目标的权重是 0.497', '到 4096 两条线重合', '8192 时 0.649', '主色的 12 格是不加位置编码的层'])
    await expect(body, s).toContainText(s);
  const calc = page.locator('#interview .qi[data-qid="nope-llama4-calc"]');
  for (const s of ['48 层里是第 3、7、…、47 层，共 12 层', '是分块不是滑动窗口', '到 10M 时不加位置编码的层里 query 乘上约 1.716']) await expect(calc.locator('.answer__body'), s).toContainText(s);
  for (const s of ['目标的 logit 只高 9，要加上', '不加位置编码的层里 query 乘上 1.486', '右边是示意（目标的 logit 比其余的高 9）']) await expect(body, s).toContainText(s);
  const scale = page.locator('#interview .qi[data-qid="nope-scale"] .answer__body');
  for (const s of ['回到 0.380', '已经约 1.228', '时约 1.767', '都在 0.98 以上', '会不会趋于 0，看这个系数和']) await expect(scale, s).toContainText(s);
  const article = page.locator('.prose');
  await expect(article).toContainText('RoPE 本身见「RoPE 旋转位置编码」那一页；');
  await expect(article).toContainText('见「partial RoPE：只给一部分维度加位置」那一页。');
  await expect(article).toContainText('所以本页「图示」一节里那条实线还在往下走');
  await expect(article).toContainText('不加位置编码的层可以靠因果 mask 得到位置，');
  await expect(page.locator('#interview .qi[data-qid="nope-extrap"] .answer__body')).toContainText('也就是每个头的');
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['12 / 48', '8192', '1 : 3']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2609.09085', '2611.40623', '2609.38109', '2612.18111', '2609.38530']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the NoPE layers and the bars take the accent colour, the RoPE layers the muted one, and pointing at a group lights it without stroking the layers or bars, shades its readout row and dims the rest (the legend only while the bars are lit), in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'opacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const muted = await tokenColor(page, '--viz-muted');
    const hl = await tokenColor(page, '--link-hl');
    const text = await tokenColor(page, '--text');
    expect(hl).not.toBe(accent);
    const layers = fig.locator('.nox__layers');
    const bars = fig.locator('.nox__bars');
    const curves = fig.locator('.nox__curves');
    const key = fig.locator('.nox__key');
    const row = (k: string) => fig.locator(`.nox__row-read[data-hl="${k}"]`);
    expect(await style(layers.locator('rect.nox__layer--nope').first(), 'fill'), scheme).toBe(accent);
    expect(await style(layers.locator('rect.nox__layer').first(), 'fill'), scheme).toBe(muted);
    expect(await style(bars.locator('rect.nox__bar').first(), 'fill'), scheme).toBe(accent);
    expect(await style(curves.locator('polyline.nox__line--ref'), 'stroke'), scheme).toBe(muted);
    await expect(curves.locator('polyline.nox__line--ref'), scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    expect(await style(fig.locator('[data-v="frac"]'), 'color'), scheme).toBe(accent);
    await expect(key, scheme).toHaveCSS('opacity', '1');
    // 真的指着顶上一行：不加位置编码的格子填 --link-hl，用 RoPE 的不变，格子都不描边（描了就连成一片），透明的矩形没有边、照样接指针，
    // 第三行读数有底色，柱子和曲线变淡，讲这两种层的图例不变淡
    const hit = layers.locator('rect.nox__hit');
    await point(hit, mobile);
    await expect(layers, scheme).toHaveAttribute('data-hl-on', '');
    expect(await style(layers.locator('rect.nox__layer--nope').first(), 'fill'), scheme).toBe(hl);
    expect(await style(layers.locator('rect.nox__layer').first(), 'fill'), scheme).toBe(muted);
    await expect(layers.locator('rect.nox__layer--nope').first(), scheme).toHaveCSS('stroke', 'none');
    await expect(layers.locator('rect.nox__layer').first(), scheme).toHaveCSS('stroke', 'none');
    await expect(hit, scheme).toHaveCSS('stroke', 'none');
    await expect(hit, scheme).toHaveCSS('fill', CLEAR);
    await expect(hit, scheme).toHaveCSS('pointer-events', 'all');
    await expect(row('layers'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('uniform'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(bars, scheme).toHaveCSS('opacity', '0.25');
    await expect(curves, scheme).toHaveCSS('opacity', '0.25');
    await expect(key, scheme).toHaveCSS('opacity', '1');
    // 指着柱子：柱子填 --link-hl、不描边，框 1.5px 的 --text（和亮着的柱子分得开），第一行读数有底色，图例变淡
    await point(bars.locator('rect.nox__hit'), mobile);
    expect(await style(bars.locator('rect.nox__bar').first(), 'fill'), scheme).toBe(hl);
    await expect(bars.locator('rect.nox__bar').first(), scheme).toHaveCSS('stroke', 'none');
    await expect(key, scheme).toHaveCSS('opacity', '0.25');
    await expect(bars.locator('rect.nox__cur'), scheme).toHaveCSS('stroke', text);
    await expect(bars.locator('rect.nox__cur'), scheme).toHaveCSS('stroke-width', '1.5px');
    await expect(row('uniform'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(layers, scheme).toHaveCSS('opacity', '0.25');
    // 指着曲线：两条线 2.5px 的 --link-hl，虚线仍是虚的，透明的粗线 12px 宽、只在描边上接指针，第二行读数有底色，图例不变淡
    const hitline = curves.locator('polyline.nox__hitline');
    await pointAtCurve(page, hitline, mobile);
    await expect(curves, scheme).toHaveAttribute('data-hl-on', '');
    await expect(curves.locator('polyline.nox__line').last(), scheme).toHaveCSS('stroke', hl);
    await expect(curves.locator('polyline.nox__line').last(), scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(curves.locator('polyline.nox__line--ref'), scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    await expect(hitline, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hitline, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hitline, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(row('plain'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(bars, scheme).toHaveCSS('opacity', '0.25');
    await expect(key, scheme).toHaveCSS('opacity', '1');
    // 温度切到 Llama 4 再指着曲线：实线 2.5px 的 --link-hl，不调的虚线不是当前档的曲线，仍是灰色的 1.5px 虚线
    const fig2 = await open(page);
    await slider(fig2, '温度').press('End');
    const curves2 = fig2.locator('.nox__curves');
    await pointAtCurve(page, curves2.locator('polyline.nox__hitline'), mobile);
    await expect(curves2, scheme).toHaveAttribute('data-hl-on', '');
    await expect(fig2.locator('.nox__row-read[data-hl="llama4"]'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(curves2.locator('polyline.nox__line').last(), scheme).toHaveCSS('stroke', hl);
    await expect(curves2.locator('polyline.nox__line').last(), scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(curves2.locator('polyline.nox__line--ref'), scheme).toHaveCSS('stroke', muted);
    await expect(curves2.locator('polyline.nox__line--ref'), scheme).toHaveCSS('stroke-width', '1.5px');
    await expect(curves2.locator('polyline.nox__line--ref'), scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
  }
});

/** 出了画板的字和压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.nox svg').evaluate((svg: SVGSVGElement) => {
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

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another at either temperature and any position', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.nox__tick')).toHaveText(['0', '3', '47', '0', '31', '63', '2¹⁰', '2¹³', '2¹⁶', '2²⁰', '2²⁴']);
  await expect(fig.locator('text.nox__ytick')).toHaveText(['0', '0', '0.5', '0.5', '1', '1']);
  await expect(fig.locator('text.nox__rowname')).toHaveText(['48 层', '这一层的输出', '目标分到的权重', '位置 m', '上下文长度 T']);
  await expect(fig.locator('text.nox__flabel')).toHaveText('8192');
  await expect(fig.locator('text.nox__name')).toHaveText(['不加位置编码', 'RoPE', '开关的档', '不调']);
  for (const t of [0, 1]) {
    await to(fig, '温度', t);
    for (const m of [0, 8, 31, 63]) {
      await to(fig, '位置 m', m);
      await expect(fig.locator('.nox')).toHaveAttribute('data-m', String(m));
      expect(await stray(fig), `temp ${t} m ${m}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('absolute-position, relative-position-bias, rope-base-length and partial-rope list it as related both ways, rope and hybrid-architectures point here, and it is the last page of the module', async ({ page }) => {
  test.slow();
  const TITLE = '「NoPE 与交错 NoPE（iRoPE）：不加位置编码的层」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['absolute-position', 'relative-position-bias', 'rope-base-length', 'partial-rope']);
  for (const p of related) {
    await page.goto(`position-encoding/${p}/`);
    await expect(page.locator('#related a[href$="position-encoding/nope-interleaved/"]'), p).toHaveCount(1);
  }
  const CASES = [
    ['position-encoding/rope/', '#interview', `一种解释认为这也是不加位置编码（NoPE）的 decoder 仍然能工作的原因，见${TITLE}。`],
    ['position-encoding/absolute-position/', '#interview', `不加位置编码的层怎样工作，见${TITLE}。`],
    ['architectures/hybrid-architectures/', '#interview', `不加位置编码的层怎样从因果 mask 得到位置，见${TITLE}。`],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(text);
  }
  await page.goto('position-encoding/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['absolute-position', 'relative-position-bias', 'rope', 'rope-interpolation', 'rope-base-length', 'partial-rope', 'nope-interleaved']);
  // 没有手撕题，但正文有「手撕」一节，卡片也写「含手撕」
  await expect(page.locator('article[data-topic="nope-interleaved"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「位置编码」卡片：7 个知识点、40 道题
  await page.goto('');
  await expect(page.locator('a[data-module="position-encoding"]')).toContainText('7 个知识点 · 40 题');
});
