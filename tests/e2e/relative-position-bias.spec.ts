import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'position-encoding/relative-position-bias/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['方法', 'head h'] as const;
const LINES = {
  slopes: 'return np.array(_pow2_slopes(n_heads))',
  alibi: 'return np.where(j <= i, bias, -np.inf)',
  t5: 'return out + np.where(n < max_exact, n, large)',
  weight: 'return e / e.sum(axis=-1, keepdims=True)',
} as const;
const NB = '\u00a0';

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const v = (fig: Locator, key: string) => fig.locator(`[data-v="${key}"]`).textContent();
const weights = (fig: Locator) => Promise.all(['w0', 'w31', 'half'].map((k) => v(fig, k)));

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; the method and the head change the matrix, the bars and the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.pbx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：ALiBi、第 4 个头
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', 'ALiBi');
  await expect(slider(fig, 'head h')).toHaveAttribute('aria-valuetext', '4');
  await expect(box).toHaveAttribute('data-method', '1');
  await expect(box).toHaveAttribute('data-h', '4');
  await expect(fig.locator('rect.pbx__cell')).toHaveCount(528);
  await expect(fig.locator('rect.pbx__bar')).toHaveCount(32);
  await expect(fig.locator('line.pbx__bstart')).toHaveCount(0);
  expect([await v(fig, 'slope'), await v(fig, 'far')]).toEqual(['1/16', '−31/16']);
  expect(await weights(fig)).toEqual(['0.070', '0.010', `≤${NB}9`]);
  expect(await fig.locator('line.pbx__half').getAttribute('x1')).toBe('269');
  // 头的两端
  await slider(fig, 'head h').press('Home');
  await expect(slider(fig, 'head h')).toHaveAttribute('aria-valuetext', '1');
  await expect(box).toHaveAttribute('data-h', '1');
  expect([await v(fig, 'slope'), await v(fig, 'far')]).toEqual(['1/2', '−31/2']);
  expect(await weights(fig)).toEqual(['0.393', '0.000', `≤${NB}1`]);
  expect(await fig.locator('line.pbx__half').getAttribute('x1')).toBe('226.6');
  await slider(fig, 'head h').press('End');
  await expect(slider(fig, 'head h')).toHaveAttribute('aria-valuetext', '8');
  expect([await v(fig, 'slope'), await v(fig, 'far')]).toEqual(['1/256', '−31/256']);
  expect(await weights(fig)).toEqual(['0.033', '0.029', `≤${NB}15`]);
  // 方法的两端：T5 分桶时第一行读数换成桶数，柱子下面多出 6 条短线
  await slider(fig, '方法').press('Home');
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', 'T5 分桶');
  await expect(box).toHaveAttribute('data-method', '0');
  await expect(fig.locator('[data-v="slope"]')).toHaveCount(0);
  expect(await v(fig, 'wide')).toBe(`6${NB}个桶`);
  await expect(fig.locator('line.pbx__bstart')).toHaveCount(6);
  expect(await fig.locator('line.pbx__bstart').evaluateAll((els) => els.map((el) => el.getAttribute('x1')))).toEqual(['300.8', '316.7', '327.3', '343.2', '359.1', '380.3']);
  expect(await weights(fig)).toEqual(['0.033', '0.029', `≤${NB}15`]);
  await slider(fig, 'head h').press('Home');
  await expect(box).toHaveAttribute('data-h', '1');
  expect(await weights(fig)).toEqual(['0.393', '0.000', `≤${NB}1`]);
  await to(fig, 'head h', 3);
  await expect(box).toHaveAttribute('data-h', '4');
  expect(await weights(fig)).toEqual(['0.069', '0.010', `≤${NB}9`]);
  // 同一个桶里的柱子一样高：距离 16、17、18 都在第 16 号桶
  const h = (k: number) => fig.locator(`rect.pbx__bar[data-k="${k}"]`).getAttribute('height');
  expect(await h(16)).toBe(await h(17));
  expect(await h(17)).toBe(await h(18));
  expect(await h(18)).not.toBe(await h(19));
  await slider(fig, '方法').press('End');
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', 'ALiBi');
  await expect(fig.locator('line.pbx__bstart')).toHaveCount(0);
  expect(await h(16)).not.toBe(await h(17));
  expect(errors).toEqual([]);
});

/** 竖的虚线没有宽度，hover 等不到它「可见」：算出透明粗线中点在屏幕上的位置，确认那里最上面的是它，再把指针移过去 */
async function pointAtLine(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const l = el as SVGLineElement;
    const [x, y] = [l.x1.baseVal.value, (l.y1.baseVal.value + l.y2.baseVal.value) / 2];
    const m = l.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('pbx__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  /** 每个 key 在图里挂了几个元素（按「方法」的档）：矩阵和第一行读数（T5 时还有短线那一组）、柱子一组和第二行读数、第三行读数 */
  const CASES = [
    ['alibi', 1, 2],
    ['alibi', 0, 0],
    ['t5', 0, 3],
    ['t5', 1, 0],
    ['weight', 1, 2],
    ['slopes', 1, 1],
  ] as const;
  for (const [key, method, n] of CASES) {
    const fig = await open(page);
    if (!method) await slider(fig, '方法').press('Home');
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), `${key} ${method}`).toHaveCount(n);
    await expect(page.locator('[data-hl-on]'), `${key} ${method}`).toHaveCount(n + 1);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着矩阵（落到透明的矩形上）亮的是 alibi_bias 的 return；指着柱子、虚线亮的是 causal_weights 的 return
  await point(fig.locator('rect.pbx__hit'), mobile);
  await expect(lit).toContainText(LINES.alibi);
  await point(fig.locator('rect.pbx__bhit'), mobile);
  await expect(lit).toContainText(LINES.weight);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // 手机上再点一次同一组会熄掉，所以中间先点第三行读数
  await point(fig.locator('.pbx__row-read[data-hl="slopes"]'), mobile);
  await expect(lit).toContainText(LINES.slopes);
  await pointAtLine(page, fig.locator('line.pbx__hitline'), mobile);
  await expect(lit).toContainText(LINES.weight);
  await slider(fig, '方法').press('Home');
  await point(fig.locator('rect.pbx__hit'), mobile);
  await expect(lit).toContainText(LINES.t5);
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
  // 格子、框、柱子、虚线、短线、网格和字都不接指针：格子的中间落到的是透明的矩形，柱子的中间落到的是另一块透明的矩形
  const at = async (loc: Locator) => {
    const b = (await loc.boundingBox())!;
    return page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [b.x + b.width / 2, b.y + b.height / 2]);
  };
  expect(await at(fig.locator('rect.pbx__cell').nth(300))).toBe('pbx__hit');
  expect(await at(fig.locator('rect.pbx__bar[data-k="2"]'))).toBe('pbx__bhit');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.pbx__cell', 'rect.pbx__frame', 'rect.pbx__row', 'line.pbx__grid', 'rect.pbx__bar', 'line.pbx__half', 'line.pbx__bstart', 'text.pbx__rowname', 'text.pbx__tick', 'text.pbx__ytick', 'text.pbx__hlabel'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the 手撕 of the page, the page has six questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/position-encoding/relative_position_bias.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def alibi_slopes(n_heads):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前 alibi_slopes 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  for (const t of ['def shaw_index(rel, k):', 'def causal_weights(scores, bias):']) await expect(code, t).toContainText(t);
  for (const t of ['def figure_readouts', 'def figure_bias_row', 'def first_distance', 'def _pow2_slopes']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="relbias-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of ['距离 0 的权重 0.070、距离 31 的 0.010，一半的权重落在距离 9 以内', '16、19、21、24、27、31', '第 1 个头一半的权重落在距离 1 以内，第 8 个头要到 15'])
    await expect(body, s).toContainText(s);
  await expect(body).toContainText('见「RoPE 插值：PI、NTK-aware、YaRN 与 LongRoPE」那一页。');
  const calc = page.locator('#interview .qi[data-qid="relbias-alibi-calc"]');
  for (const s of ['补的排在后面，不插在中间', '距离 208 以后这个头的权重严格为 0', '（约 2.54），距离 206、207 的权重也舍入成 0', '也就是从距离 175 起，除以这一行的和以后从 173 起']) await expect(calc.locator('.answer__body'), s).toContainText(s);
  const article = page.locator('.prose');
  await expect(article).toContainText('绝对位置编码见「绝对位置编码：sinusoidal 与可学习的位置嵌入」那一页。');
  await expect(article).toContainText('见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页。');
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['33', '32 / 128', '1/2 … 1/256']);
  await expect(page.locator('#overview')).toContainText('偏移 1 到 7 是第 17 到 23 号，这一边只用到第 17 到 31 号这 15 个桶。');
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2608.03994', '2611.31113', '2611.01472']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the cells and bars take the accent colour, the half line and the bucket marks the text colour, and pointing at a group outlines it in --link-hl without stroking the cells or bars, shades its readout row and dims the rest, in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'opacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const text = await tokenColor(page, '--text');
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const mat = fig.locator('.pbx__mat');
    const bars = fig.locator('.pbx__bars');
    const half = bars.locator('line.pbx__half');
    const row = (key: string) => fig.locator(`.pbx__row-read[data-hl="${key}"]`);
    expect(await style(fig.locator('rect.pbx__cell').first(), 'fill'), scheme).toBe(accent);
    expect(await style(bars.locator('rect.pbx__bar').first(), 'fill'), scheme).toBe(accent);
    expect(await style(half, 'stroke'), scheme).toBe(text);
    await expect(half, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    expect(await style(fig.locator('[data-v="w0"]'), 'color'), scheme).toBe(accent);
    await expect(row('alibi'), scheme).toHaveCSS('background-color', CLEAR);
    // 真的指着矩阵：框描 2.5px 的 --link-hl，格子不描边（描了就连成一片），透明的矩形没有边、照样接指针，第一行读数有底色，柱子一组变淡
    const hit = mat.locator('rect.pbx__hit');
    await point(hit, mobile);
    await expect(mat, scheme).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('rect.pbx__cell').first(), scheme).toHaveCSS('stroke', 'none');
    await expect(mat.locator('rect.pbx__frame'), scheme).toHaveCSS('stroke', hl);
    await expect(mat.locator('rect.pbx__frame'), scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(hit, scheme).toHaveCSS('stroke', 'none');
    await expect(hit, scheme).toHaveCSS('fill', CLEAR);
    await expect(hit, scheme).toHaveCSS('pointer-events', 'all');
    await expect(row('alibi'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('weight'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(bars, scheme).toHaveCSS('opacity', '0.25');
    // 指着虚线：柱子填 --link-hl、不描边（柱子之间只隔 1.4，描了就连成一片），虚线 2.5px 的 --link-hl、仍是虚的，
    // 透明的粗线 12px 宽、只在描边上接指针，第二行读数有底色，矩阵变淡
    const hitline = bars.locator('line.pbx__hitline');
    await pointAtLine(page, hitline, mobile);
    await expect(bars, scheme).toHaveAttribute('data-hl-on', '');
    expect(await style(bars.locator('rect.pbx__bar').first(), 'fill'), scheme).toBe(hl);
    await expect(bars.locator('rect.pbx__bar').first(), scheme).toHaveCSS('stroke', 'none');
    await expect(half, scheme).toHaveCSS('stroke', hl);
    await expect(half, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(half, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    await expect(hitline, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hitline, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hitline, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(row('weight'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('alibi'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(mat, scheme).toHaveCSS('opacity', '0.25');
    // T5 分桶时指着矩阵，短线那一组跟着亮：2px 的 --link-hl；不亮时是 1px 的正文颜色
    await slider(fig, '方法').press('Home');
    const marks = fig.locator('line.pbx__bstart');
    expect(await style(marks.first(), 'stroke'), scheme).toBe(text);
    await expect(marks.first(), scheme).toHaveCSS('stroke-width', '1px');
    await point(mat.locator('rect.pbx__hit'), mobile);
    await expect(fig.locator('.pbx__buckets'), scheme).toHaveAttribute('data-hl-on', '');
    await expect(marks.first(), scheme).toHaveCSS('stroke', hl);
    await expect(marks.first(), scheme).toHaveCSS('stroke-width', '2px');
    await expect(row('t5'), scheme).not.toHaveCSS('background-color', CLEAR);
  }
});

/** 出了画板的字、压在一起的字，和压住字的短线 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.pbx svg').evaluate((svg: SVGSVGElement) => {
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
    for (const l of svg.querySelectorAll<SVGLineElement>('line.pbx__bstart')) {
      const a = l.getBBox();
      for (const [nb, b] of boxes) if (a.x <= b.x + b.width && b.x <= a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`短线压住 ${nb}`);
    }
    return out;
  });
}

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another for either method at any head', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.pbx__tick')).toHaveText(['0', '31', '0', '8', '16', '24', '31']);
  await expect(fig.locator('text.pbx__ytick')).toHaveText(['0', '31', '0', '0.2', '0.4']);
  await expect(fig.locator('text.pbx__rowname')).toHaveText(['key 位置 j', 'i', '距离 i − j', '最后一行的权重']);
  await expect(fig.locator('text.pbx__hlabel')).toHaveText('一半');
  for (const m of [0, 1]) {
    await to(fig, '方法', m);
    for (const h of [1, 2, 4, 6, 8]) {
      await to(fig, 'head h', h - 1);
      await expect(fig.locator('.pbx')).toHaveAttribute('data-h', String(h));
      expect(await stray(fig), `method ${m} head ${h}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('every related page lists it back, rope-interpolation points here, and it is the second page of the module', async ({ page }) => {
  const TITLE = '「相对位置与注意力偏置：Shaw、T5 bias 与 ALiBi」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['absolute-position', 'rope-interpolation', 'nope-interleaved']);
  for (const p of related) {
    await page.goto(`position-encoding/${p}/`);
    await expect(page.locator('#related a[href$="position-encoding/relative-position-bias/"]'), p).toHaveCount(1);
  }
  await page.goto('position-encoding/rope-interpolation/');
  await expect(page.locator('#interview')).toContainText(`摘要说纯 BF16 训练时 ALiBi 看起来的优势在调好温度以后也没有了，见${TITLE}。`);
  await page.goto('position-encoding/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids[1]).toBe('relative-position-bias');
  await expect(page.locator('article[data-topic="relative-position-bias"]')).toContainText('6 道面试题 · 含手撕');
});
