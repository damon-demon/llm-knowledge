import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/fp8-training/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「FP8 与 FP4 训练：缩放粒度、DeepSeek-V3 的配方与 MXFP8 / NVFP4」那一页';
const SLIDER = '离群通道的倍数';
const WINDOW = ['2609.37852', '2611.03344', '2609.33591', '2611.12832', '2610.24343', '2607.04422', '2609.22870', '2607.26515'] as const;
const ANN = 'annotation[encoding="application/x-tex"]';
const KEYS = ['tensor', 'tile', 'block', 'mx'] as const;
type Key = (typeof KEYS)[number];
const NAMES: Record<Key, string> = { tensor: '逐张量', tile: '1×128', block: '128×128', mx: '微缩放 1×32' };
const KIND: Record<Key, string> = { tensor: 'FP32', tile: 'FP32', block: 'FP32', mx: '8 位，2 的幂' };
const SCALES: Record<Key, string> = { tensor: '1', tile: '512', block: '4', mx: '2,048' };
const BITS: Record<Key, string> = { tensor: '1/2048', tile: '1/4', block: '1/512', mx: '1/4' };
const LINES: Record<Key, string> = { tensor: "'tensor': (rows, cols),", tile: "'tile': (1, 128),", block: "'block': (128, 128),", mx: "'mx': (1, 32)," };
/** 六档：倍数、逐张量的 γ，每种粒度的平均误差、变成 0 的个数和占比（和 tests/unit/fp8-scaling.test.tsx 的表一样） */
const FS = ['1', '10', '100', '1,000', '10,000', '100,000'] as const;
const GAMMA = ['0.00415', '0.0364', '0.364', '3.64', '36.4', '364'] as const;
const READ: readonly Record<Key, readonly [string, string, string]>[] = [
  { tensor: ['2.26%', '1', '0.00153%'], tile: ['2.24%', '1', '0.00153%'], block: ['2.26%', '1', '0.00153%'], mx: ['2.25%', '1', '0.00153%'] },
  { tensor: ['2.26%', '3', '0.00460%'], tile: ['2.25%', '1', '0.00153%'], block: ['2.26%', '2', '0.00306%'], mx: ['2.25%', '1', '0.00153%'] },
  { tensor: ['2.35%', '28', '0.0429%'], tile: ['2.27%', '9', '0.0138%'], block: ['2.31%', '16', '0.0245%'], mx: ['2.26%', '4', '0.00613%'] },
  { tensor: ['3.27%', '325', '0.498%'], tile: ['2.40%', '51', '0.0781%'], block: ['2.75%', '162', '0.248%'], mx: ['2.30%', '16', '0.0245%'] },
  { tensor: ['11.9%', '3,171', '4.86%'], tile: ['3.65%', '449', '0.688%'], block: ['7.05%', '1,553', '2.38%'], mx: ['2.72%', '144', '0.221%'] },
  { tensor: ['62.5%', '29,280', '44.9%'], tile: ['13.2%', '4,316', '6.61%'], block: ['32.0%', '14,460', '22.2%'], mx: ['5.70%', '1,462', '2.24%'] },
];
const NB = '\u00a0';
const rowText = (i: number, k: Key) => {
  const [err, zero, share] = READ[i][k];
  return `${NAMES[k]}：${SCALES[k]}${NB}个 scale（${KIND[k]}），每个值摊 ${BITS[k]}${NB}bit；平均相对误差 ${err}，变成 0 的 ${zero}${NB}个，占 ${share}`;
};
const lastRow = (i: number) => `离群通道以外共 65,280${NB}个值；逐张量的 γ = amax/448 = ${GAMMA[i]}，x/γ 的绝对值不超过 2⁻¹⁰（最小的次正规数 2⁻⁹ 的一半）就变成 0`;
const aria = (i: number) =>
  `离群通道乘上 ${FS[i]}${NB}倍时，平均相对误差是${KEYS.map((k) => `${NAMES[k]} ${READ[i][k][0]}`).join('、')}；变成 0 的依次是 ${KEYS.map((k) => READ[i][k][1]).join('、')}${NB}个（共 65,280${NB}个值）；逐张量的 γ = ${GAMMA[i]}`;

/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator(ANN, { hasText: s }), s).not.toHaveCount(0);

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}
const slider = (fig: Locator) => fig.getByRole('slider', { name: SLIDER, exact: true });
/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, n: number) {
  await slider(fig).press('Home');
  for (let i = 0; i < n; i++) await slider(fig).press('ArrowRight');
}
const reads = (fig: Locator) =>
  fig.locator('.f8x__read').evaluate((el, keys) => keys.map((k) => el.querySelector(`[data-v="${k}"]`)?.textContent ?? null), [...KEYS.flatMap((k) => [k, `${k}-zero`, `${k}-share`]), 'n', 'gamma']);

test('the slider track is wider than 100px, its name and value fit, and every setting gives its readouts, its aria-label and its band', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  expect((await slider(fig).boundingBox())!.width).toBeGreaterThan(100);
  expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${SLIDER}$`) }).boundingBox())!.height).toBeLessThan(30);
  const box = fig.locator('.f8x');
  const rows = () => fig.locator('.f8x__row-read').evaluateAll((els) => els.map((e) => e.textContent));
  const at = async (i: number) => {
    const tag = FS[i];
    await expect(slider(fig), tag).toHaveAttribute('aria-valuetext', FS[i]);
    await expect(fig.locator('.viz-slider__value'), tag).toHaveText(FS[i]);
    const over = await fig.locator('.viz-slider__value').evaluate((el) => el.scrollWidth - el.clientWidth);
    expect(over, `${tag}: value inside its column`).toBeLessThanOrEqual(0);
    await expect(box, tag).toHaveAttribute('data-f', FS[i].replaceAll(',', ''));
    expect(await reads(fig), tag).toEqual([...KEYS.flatMap((k) => READ[i][k]), '65,280', GAMMA[i]]);
    expect(await rows(), tag).toEqual([...KEYS.map((k) => rowText(i, k)), lastRow(i)]);
    await expect(box.locator('svg'), tag).toHaveAttribute('aria-label', aria(i));
    // 当前那一档：灰底在它那四根条后面，刻度加粗
    await expect(fig.locator('text.f8x__tick--cur'), tag).toHaveText(FS[i]);
    const band = (await fig.locator('rect.f8x__cur').boundingBox())!;
    const cur = (await fig.locator('text.f8x__tick--cur').boundingBox())!;
    expect(Math.abs(band.x + band.width / 2 - (cur.x + cur.width / 2)), tag).toBeLessThan(1);
    for (const k of KEYS) {
      const bar = (await fig.locator(`.f8x__set--${k} rect.f8x__bar`).nth(i).boundingBox())!;
      expect(bar.x >= band.x - 0.01 && bar.x + bar.width <= band.x + band.width + 0.01, `${tag} ${k} on the band`).toBe(true);
    }
  };
  // 初值 1,000 倍；再从 1 倍走到 100,000 倍
  await at(3);
  await to(fig, 0);
  for (let i = 0; i < FS.length; i++) {
    if (i > 0) await slider(fig).press('ArrowRight');
    await at(i);
  }
  // 条不随滑块变：六档的条一直都在，同一档里逐张量 > 128×128 > 1×128 > 微缩放从 100 倍起
  const heights = (k: Key) => fig.locator(`.f8x__set--${k} rect.f8x__bar`).evaluateAll((els) => els.map((e) => Number(e.getAttribute('height'))));
  const h = Object.fromEntries(await Promise.all(KEYS.map(async (k) => [k, await heights(k)] as const))) as Record<Key, number[]>;
  for (const k of KEYS) expect(h[k], k).toHaveLength(6);
  for (let i = 2; i < 6; i++) expect(h.tensor[i] > h.block[i] && h.block[i] > h.tile[i] && h.tile[i] > h.mx[i], FS[i]).toBe(true);
  for (const k of KEYS) for (let i = 0; i < 5; i++) expect(h[k][i + 1], `${k} ${FS[i]}`).toBeGreaterThanOrEqual(h[k][i]);
  expect(errors).toEqual([]);
});

/** 指着一根条或图例的色块的中心：那里最上面的就是它（只按内部接指针），属于同一个 key */
async function pointAt(page: Page, el: Locator, key: Key, mobile: boolean) {
  await el.evaluate((e) => e.scrollIntoView({ block: 'center' }));
  const b = (await el.boundingBox())!;
  const xy = { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy), key).toMatch(new RegExp(`^f8x__(bar|chip) f8x__bar--${key}$`));
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.closest('[data-hl]')?.getAttribute('data-hl'), xy), key).toBe(key);
  if (mobile && (b.width < 8 || b.height < 8)) {
    // 触屏上 Chromium 会把点在不到 8px 的目标上的一下挪到旁边：这里把上面命中测试给出的那个当作点到的，按触屏的顺序发 pointerdown 和 click
    await el.dispatchEvent('pointerdown', { pointerType: 'touch', isPrimary: true, bubbles: true });
    await el.dispatchEvent('click', { detail: 1, bubbles: true });
  } else if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}
const barOf = (fig: Locator, key: Key, n: number) => fig.locator(`.f8x__set--${key} rect.f8x__bar`).nth(n);
const chipOf = (fig: Locator, key: Key) => fig.locator(`.f8x__set--${key} rect.f8x__chip`);

test('each readout row lights its granularity and its code line, and pointing at a bar or a legend chip lights the row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of KEYS) {
    const fig = await open(page);
    const row = fig.locator(`.f8x__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    await expect(fig.locator(`.f8x__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toHaveText(LINES[key]);
    for (const p of KEYS) await expect(fig.locator(`.f8x__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', p === key ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = fig.locator('.f8x__row-read[data-hl-on]');
  const go = async (el: Locator, key: Key, tag: string) => {
    await pointAt(page, el, key, mobile);
    await expect(lit, tag).toHaveAttribute('data-hl', key);
    await expect(lit, tag).toHaveCount(1);
  };
  // 每种粒度最矮的（1 倍）、最高的（100,000 倍）条和图例的色块；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  for (const [key, n] of [['tensor', 0], ['tile', 0], ['block', 0], ['mx', 0], ['tensor', 5], ['tile', 5], ['block', 5], ['mx', 5], ['tile', 3]] as const) await go(barOf(fig, key, n), key, `bar ${key} ${n}`);
  for (const key of KEYS) await go(chipOf(fig, key), key, `chip ${key}`);
  if (mobile) {
    // 触屏上再点一次同一个色块就取消
    await pointAt(page, chipOf(fig, 'mx'), 'mx', mobile);
    await expect(fig.locator('[data-hl-on]')).toHaveCount(0);
  }
  // 代码的一行也点亮图里的那一组
  await point(page.locator(`${CODE} .ac__ln[data-hl="block"] span`).first(), mobile);
  await expect(fig.locator('.f8x__set--block')).toHaveAttribute('data-hl-on', '');
  await expect(fig.locator('.f8x__row-read[data-hl="block"]')).toHaveAttribute('data-hl-on', '');
  // 条和色块只按内部接指针，字、灰底、刻度和轴线不接
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.f8x__bar', 'rect.f8x__chip']) expect(await pe(fig.locator(sel).first()), sel).toBe('fill');
  for (const sel of ['text.f8x__title', 'text.f8x__name', 'text.f8x__tick', 'line.f8x__axis', 'line.f8x__grid', 'rect.f8x__cur']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the bars take their colours, and pointing lights a granularity in --link-hl at 1.5px in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'fillOpacity' | 'strokeWidth' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const [accent, latent, ok, muted, surface, hl] = await Promise.all(['--accent', '--viz-latent', '--ok', '--viz-muted', '--surface', '--link-hl'].map((t) => tokenColor(page, t)));
    for (const c of [accent, latent, ok, muted]) expect(hl, scheme).not.toBe(c);
    const COLOR: Record<Key, string> = { tensor: muted, tile: accent, block: latent, mx: ok };
    const OPACITY: Record<Key, string> = { tensor: '0.6', tile: '0.9', block: '0.4', mx: '0.6' };
    for (const k of KEYS)
      for (const el of [barOf(fig, k, 0), barOf(fig, k, 5), chipOf(fig, k)])
        expect([await style(el, 'fill'), await style(el, 'fillOpacity'), await style(el, 'stroke'), await style(el, 'strokeWidth')], `${scheme} ${k}`).toEqual([COLOR[k], OPACITY[k], surface, '0.5px']);
    expect([await style(fig.locator('rect.f8x__cur'), 'fill'), await style(fig.locator('rect.f8x__cur'), 'fillOpacity')], scheme).toEqual([muted, '0.15']);
    await expect(fig.locator('.f8x__key text')).toHaveText(KEYS.map((k) => NAMES[k]));
    expect(await style(fig.locator('[data-v="tensor"]'), 'color'), scheme).toBe(accent);
    const row = (key: Key) => fig.locator(`.f8x__row-read[data-hl="${key}"]`);
    for (const k of KEYS) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    // 真的用指针指着 128×128 的一根条：它的六根条和色块描 1.5px 的 --link-hl，填色不变；别的粒度不描
    await pointAt(page, barOf(fig, 'block', 4), 'block', mobile);
    for (const el of [barOf(fig, 'block', 0), barOf(fig, 'block', 5), chipOf(fig, 'block')]) {
      await expect(el, scheme).toHaveCSS('stroke', hl);
      await expect(el, scheme).toHaveCSS('stroke-width', '1.5px');
      expect(await style(el, 'fill'), scheme).toBe(latent);
    }
    for (const k of ['tensor', 'tile', 'mx'] as const) expect(await style(barOf(fig, k, 0), 'stroke'), `${scheme} ${k}`).toBe(surface);
    await expect(row('block'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('tile'), scheme).toHaveCSS('background-color', CLEAR);
    for (const k of KEYS) await expect(fig.locator(`.f8x__pair--${k}`), `${scheme} ${k}`).toHaveCSS('opacity', k === 'block' ? '1' : '0.25');
    await pointAt(page, chipOf(fig, 'mx'), 'mx', mobile);
    await expect(barOf(fig, 'mx', 2), scheme).toHaveCSS('stroke', hl);
    expect(await style(barOf(fig, 'block', 2), 'stroke'), scheme).toBe(surface);
  }
});

/** 出了画板的字、压在一起的字、压在色块上的名字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.f8x svg').evaluate((svg: SVGSVGElement) => {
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
    for (const t of svg.querySelectorAll<SVGTextElement>('text')) {
      const b = t.getBBox();
      for (const r of svg.querySelectorAll<SVGRectElement>('rect.f8x__chip, rect.f8x__bar')) {
        const c = r.getBBox();
        if (b.x < c.x + c.width && c.x < b.x + b.width && b.y < c.y + c.height && c.y < b.y + b.height) out.push(`${t.textContent} 压住条`);
      }
    }
    return out;
  });
}

test('the figure fits, the axis and the legend carry their labels, the note says what is drawn, and no label leaves the board or covers another', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.f8x__title')).toHaveText('离群通道以外的值的平均相对误差（纵轴取对数）');
  await expect(fig.locator('text.f8x__tick')).toHaveText(['1%', '10%', '100%', ...FS, '离群通道乘上的倍数（示意）']);
  await expect(fig.locator('rect.f8x__bar')).toHaveCount(24);
  await expect(fig.locator('rect.f8x__chip')).toHaveCount(4);
  const note = fig.locator('.f8x__note');
  for (const t of [
    '示意：X 是 256 × 256 的激活（token × 通道），每个值是 mulberry32（种子 1）的四个均匀随机数之和减 2，第 20 个通道（从 0 数）乘上滑块的倍数',
    '1×128 是每个 token 每 128 个通道一个（DeepSeek-V3 2412.19437 v2 §3.3.2 给激活的分组）',
    '（DeepSeek-V3 给权重的分组，这里用在同一个 X 上只为比较）',
    '前三种的 scale γ = amax/448，位数按 FP32 的 32 位记（图里用 64 位浮点算）',
    '照 2506.08027 v2 附录 A.1 把 amax/448 向上取到 2 的幂，存成 8 位的指数',
    '条高是离群通道以外 65,280 个值的相对误差的平均，变成 0 的算 100%',
    '离群通道自己的误差不在图里。',
    '图里只有量化，没有矩阵乘和累加。',
  ])
    await expect(note, t).toContainText(t);
  await expect(fig).toHaveAttribute('aria-label', 'FP8 的四种缩放粒度：拖动离群通道的倍数，看离群通道以外的值误差多大、有多少变成 0');
  for (let i = 0; i < FS.length; i++) {
    await to(fig, i);
    expect(await stray(fig), FS[i]).toEqual([]);
  }
  await expectFiguresFit(page);
});

test('the code is the 手撕 of the page, the page has five questions, and every number in the answers is on its own item', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/fp8_training.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('E4M3_MAX = 448.0  # E4M3 最大的有限值（E5M2 是 57344）');
  for (const t of ['def e4m3(v):', 'step = np.ldexp(1.0, np.maximum(e, -6) - 3)', 'def block_shape(g, rows, cols):', 'def scale_of(amax):', 'def mx_scale(amax):', 'def quant_fp8(x, g):', 'def dequant(q, scales, g):', 'def fp8_matmul(x, w):', 'acc += (part * scale).astype(np.float32)', 'def delayed_scales(amaxes, window):', 'def current_scales(amaxes):'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 E4M3_MAX 和 def 一行
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual([...KEYS]);
  for (const t of ['def _check_gran', 'def _check_amax', 'def _check_matrix', 'def _check_shape', 'def _check_inner', 'def _check_history', 'def _js', 'def _num', 'def _int', 'def figure_', '_mulberry32', 'FIG_', '_prec3']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 1], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  expect(await page.locator('#interview .qi').evaluateAll((els) => els.map((el) => el.getAttribute('data-qid')))).toEqual(['fp8t-gemms', 'fp8t-scale-calc', 'fp8t-compare', 'fp8t-fp4', 'fp8t-handwrite']);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="fp8t-${id}"]`);
  const item = (id: string, label: string) => q(id).locator('.answer__body li').filter({ hasText: label });
  const has = async (loc: Locator, texts: readonly string[], maths: readonly string[] = []) => {
    await expect(loc, texts[0] ?? maths[0]).toHaveCount(1);
    for (const s of texts) await expect(loc, s).toContainText(s);
    for (const s of maths) await tex(loc, s);
  };
  /** 每一条答案按这个次序、以这个小标题开头，没有别的条 */
  const order = async (id: string, labels: readonly string[]) => {
    const lis = await q(id).locator('.answer__body > ul > li').evaluateAll((els) => els.map((e) => (e.textContent ?? '').trimStart()));
    expect(lis.length, id).toBe(labels.length);
    expect(labels.map((l) => lis.findIndex((t) => t.startsWith(l))), id).toEqual(labels.map((_, i) => i));
  };
  // 概念题
  await order('gemms', ['三个矩阵乘。', '格式。', '留在高精度。', '状态和通信。', '累加。', '在线的 amax。', '追问：attention 里的矩阵乘也能用 FP8 吗？']);
  await has(item('gemms', '三个矩阵乘。'), ['（Fprop）', '（Dgrad）', '（Wgrad）', '2412.19437 v2 §3.3.1 说 DeepSeek-V3 这三个都用 FP8', '输出是 BF16 或 FP32，理论上比 BF16 快一倍'], ['Y = XW', '\\nabla X = \\nabla Y\\,W^\\top', '\\nabla W = X^\\top\\nabla Y']);
  await has(item('gemms', '格式。'), ['E4M3（最大 448，最小的次正规数', 'E5M2（最大 57,344，最小的次正规数', '（2209.05433 v2 表 1）', '2209.05433 v2 §3 建议权重和激活用 E4M3、梯度用 E5M2', 'Transformer Engine 2.21 的 Format.HYBRID 就是前向 E4M3、反向 E5M2', 'DeepSeek-V3 所有张量都用 E4M3（§3.3.2）', '2506.08027 v2 §3.2.2', '8B 的模型训 1 万亿 token 时', '843M 的模型上两种差不多', '按自定义的 E5M6 存，scale 取 2 的幂（§3.3.3）', 'MoE 里 dispatch 之前量化成 FP8 的激活也取 2 的幂的 scale'], ['2^{-9}', '2^{-16}']);
  await has(item('gemms', '留在高精度。'), ['§3.3.1 列出 embedding、输出头、MoE 的门控、归一化和 attention 算子', '§3.3.3 说 AdamW 的两个矩用 BF16，主参数和用来累积 batch 的梯度留在 FP32', '2506.08027 v2 §3.2.1 只把带权重的矩阵乘', '（本页的读法）', '2505.20524 v2 §5.2 说序列长时吞吐卡在 attention 的点积上', '吞吐比 BF16 最多高 43%']);
  await has(item('gemms', '状态和通信。'), ['2310.18313 v2（FP8-LM）', '（§2.1）', '每个参数 6 字节，常规的是 16 字节（§2.2）', '2409.12517 v2 §5.2 两个矩都用 FP8（一阶 E4M3，二阶 E5M2）', 'DeepSeek-V3 的 dispatch 用 FP8、combine 留在 BF16（§3.3.3）', '见「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页。']);
  await has(item('gemms', '累加。'), ['§3.3.2 说 H800 上 FP8 矩阵乘的累加只保留约 14 位', '内维 4,096 的初步测试里最大相对误差接近 2%', '（4 个 WGMMA）', '§3.5.2（v2）说 Tensor Core 把 32 个乘积按最大的指数对齐，每个只留最高的 14 位，这是 Hopper 的缺陷'], ['N_C = 128']);
  await has(item('gemms', '在线的 amax。'), ['delayed quantization', '在线算每个 1×128 和 128×128 块的 amax', '没有出现不可恢复的 loss spike，也没有回滚']);
  await has(item('gemms', '追问：attention'), ['2026 年的 2609.37852 v2（5 位作者，只看了摘要）：摘要说，', '569M', '1.67B 和 5.29B', '摘要说，它的 Delta-Matching', '同年的 2611.03344（3 位作者，只看了摘要）：摘要说，', '速度是每种负载上最快的基线的 1.10 到 1.40 倍（B200）和 1.06 到 1.42 倍（B300）', '同年的 2609.33591 v3（3 位作者，只看了摘要）：摘要说，', '124M 参数、2.5B token', '高 0.007 nats']);
  // 计算题
  await order('scale-calc', ['scale。', '和离群值同一块。', 'MXFP8 的那一组。', '别的块。', 'scale 的位数。', '核对。']);
  await has(item('scale-calc', 'scale。'), ['逐张量 1 个', '65,536 个值都用它', '1×128 有 512 个', '管 128 个值', '128×128 有 4 个，离群值那一块管 16,384 个值', 'MXFP8 有 2,048 个，离群值那一组的 4.46 向上取到 8，只管 32 个值'], ['\\gamma = 2000/448 \\approx 4.46', '2/448 \\approx 0.00446', '2^{-7} = 0.0078125']);
  await has(item('scale-calc', '和离群值同一块。'), ['0.01 除以 4.46 是 0.00224', '小了 12.8%', '2 除以 4.46 是 0.448，取 0.4375，还原成 1.95，小了 2.34%', '离群值自己落在 448，原样还原'], ['2^{-6}', '2^{-9}\\times4.46 = 0.00872', '2^{-10}\\gamma \\approx 0.00436']);
  await has(item('scale-calc', 'MXFP8 的那一组。'), ['scale 是 8：0.01 是 0.00125', '还原成 0.0156，大了 56.3%', '离群值是 250，128 到 256 之间间隔 16，取 256，还原成 2,048，大了 2.40%', '2 是 0.25，原样还原', '代价是 scale 最多大一倍']);
  await has(item('scale-calc', '别的块。'), ['0.01 是 2.24，取 2.25，还原成 0.0100，大了 0.446%', '2 落在 448', '0.01 是 1.28，取 1.25，还原成 0.00977，小了 2.34%', '不是微缩放更差']);
  await has(item('scale-calc', 'scale 的位数。'), ['32/65,536 = 1/2048、32/128 = 1/4、32/16,384 = 1/512 bit', '每个值 1/4 bit，合计 8.25 bit', '7,168 维的 token 按 1×128 有 56 个 FP32 的 scale，224 字节', '按 MXFP8 是 224 个 8 位的 scale，也是 224 字节（本页算的）', '56 个缩放因子、224 字节和 1×128 的 FP32 scale 对得上（本页的读法）']);
  await has(item('scale-calc', '核对。'), ['quant_fp8']);
  // 对比题：每一条答案里的数钉在它自己的那一条上
  await expect(q('compare').locator('.qi__fig')).toHaveCount(1);
  await expect(q('compare').locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await order('compare', ['在图上看。', '为什么是这个顺序。', '代价。', '怎样选。']);
  await has(item('compare', '在图上看。'), [
    '图是示意（256 × 256 的合成激活，第 20 个通道乘上倍数）',
    '1 倍时四种都在 2.24% 到 2.26%',
    '1,000 倍（初值）时逐张量、1×128、128×128、微缩放依次是 3.27%、2.40%、2.75%、2.30%，变成 0 的有 325、51、162、16 个',
    '100,000 倍时是 62.5%、13.2%、32.0%、5.70%，逐张量有 29,280 个值（44.9%）变成 0，微缩放只有 1,462 个（2.24%）',
    '四种的 scale 依次是 1、512、4、2,048 个',
  ]);
  await has(item('compare', '为什么是这个顺序。'), ['65,280 个值都和离群通道共用', '256 × 127 = 32,512 个', '比 1×128 每个 token 用自己的大', '256 × 31 = 7,936 个（本页的读法）']);
  await has(item('compare', '代价。'), ['每个值 1/2048、1/4、1/512、1/4 bit', '标准的 FP8 矩阵乘不直接支持（2412.19437 v2 §3.3.2）', 'Blackwell 上 MXFP8 的吞吐是 BF16 的 2 倍', '2310.10537 v3 §3 说转换成 MX 格式和转置不能交换次序', '2506.08027 v2 §3.2.1 每个张量存两份']);
  await has(item('compare', '怎样选。'), ['用 1×128 或微缩放', '128×128 就够', '（本页的读法）', 'DeepSeek-V3 附录 B.2 说按块（128×128）量化激活的梯度时，一个约 16B 参数、训了约 300B token 的 MoE 发散了', '它推测是因为激活的梯度在 token 之间很不均匀', '（反向按 128×1）']);
  // 开放题
  await order('fp4', ['格式。', 'NVFP4 的配方。', '卡在 Wgrad。', 'RL 的 rollout。', '追问：损失对得上就够了吗？', '追问：RL 里整条流水线都用低精度呢？']);
  await has(item('fp4', '格式。'), ['（2509.25149 v2 §2）', 'MXFP4 每 32 个值共用一个 2 的幂', '0 到 6 的 8 个非负值', '见「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页。']);
  await has(item('fp4', 'NVFP4 的配方。'), ['2509.25149 v2 §4：约 15% 的线性层留在高精度', '（12B 的模型留了 16%）', '16 × 16 的随机 Hadamard 变换', '16 × 16 的二维块', '12B 参数的混合 Mamba-Transformer、10 万亿 token，和 FP8 比', '稳定阶段损失的相对误差一直低于 1%，学习率衰减到最后略高于 1.5%', 'scale 在线算、存成 FP32', '8B 的模型训 1 万亿 token 时', 'MMLU-pro 62.58%，FP8 的基线是 62.62%（v2 摘要）', '（附录 A.1）', 'MXFP4 要多训 36% 的 token 才赶上 NVFP4 的损失（§5）', '没有测训练的速度']);
  await has(item('fp4', '卡在 Wgrad。'), ['2605.09825 v4', 'AMD Instinct MI355X', '训到验证困惑度 3.3', '多 8% 到 9%', '多 10% 到 11%', '多 26% 到 27%', '确定的 Hadamard 变换把它拉回 8% 到 9%', '每步快 20%', '端到端快 9% 到 10%（表 2）']);
  await has(item('fp4', 'RL 的 rollout。'), ['2601.18150 v2', 'rollout 的吞吐最多高 44%', '见「训推不一致与修正」那一页。']);
  await has(item('fp4', '追问：损失对得上'), ['2026 年的 2611.12832（2 位作者，只看了摘要）：摘要说，', '1.32 倍和 1.52 倍', '验证损失只差 0.5% 和 2%', '摘要说，评估低精度的配方时', '同年的 2610.24343（10 位作者，只看了摘要）：摘要说，', '8B 稠密和 30B-A3B 的 MoE、最多 1 万亿 token', '同年的 2607.04422 v2（6 位作者，只看了摘要）：摘要说，', '2.267 和 2.286，差 0.838%', '低 0.10 个百分点']);
  await has(item('fp4', '追问：RL 里'), ['2026 年的 2609.22870（8 位作者，只看了摘要）：摘要说，', '摘要说，它的 Calibrated Clipping', '8B 到 32B', '同年的 2607.26515 v2（13 位作者，只看了摘要）：摘要说，', '从 3.59% 缩到 1.39%']);
  // 手撕题：答案里的代码、要点、易错和怎样验证
  await order('handwrite', ['代码。', '要点。', '易错。', '怎样验证。']);
  await has(item('handwrite', '代码。'), ['def e4m3(v):', 'def quant(x, br, bc):', "qx, sx = quant(np.asarray(x, dtype=np.float64), 1, 128)", "qw, sw = quant(np.asarray(w, dtype=np.float64), 128, 128)", 'acc = np.zeros((qx.shape[0], qw.shape[1]), dtype=np.float32)', 'm = max(amaxes[max(0, t - window):t] or [a])']);
  await has(item('handwrite', '要点。'), ['np.frexp 给出指数，正规数的间隔是它所在的 2 的幂的 1/8', 'np.round 恰在中间时取偶数'], ['2^{-9}', '2^{-18}', '2^{25}']);
  await has(item('handwrite', '易错。'), ['scale 写成 448/amax', '拿 E5M2 的 57,344 当最大值', '1×128 沿错了维（沿 token 切）', 'torch 2.12.0 上超过 464 的数变成 NaN，2.15.0 截到 ±448', '或窗口差一']);
  await has(item('handwrite', '怎样验证。'), ['127 个非负有限值原样不动', 'torch 2.12.0、2.15.0 先截到 ±448 再转 float8_e4m3fn', '会得到 1，精确的舍入是 1.125', '每块里都有一个 14 的整数数据上 scale 是', 'current scaling 不截，窗口的两端'], ['2^{-30}', '2^{-5}', 'XW']);
});

test('the prose, the callout, the derivation, the overview and the test paragraph say what the page derives and where it reads it, and the window papers are only in follow-ups', async ({ page }) => {
  await page.goto(URL);
  const article = page.locator('.prose');
  await expect(article.locator('mark')).toHaveCount(1);
  for (const t of [
    '2412.19437 v2 §3.3.1 说 DeepSeek-V3 把一个线性层的三个矩阵乘（前向、对输入的梯度、对权重的梯度）都换成 FP8 的输入',
    '最大只有 448，转换前要给一块值乘一个 scale',
    '每 128 个元素把 Tensor Core 的部分和提升到 FP32 累加（§3.3.2）',
    '见「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页。',
    '见「FFN 与 GLU 变体（SwiGLU）」那一页。',
    '见「优化器状态与显存：8-bit 优化器、GaLore 与主参数」那一页。',
    '见「训推不一致与修正」那一页。',
    '初值是 1,000 倍：逐张量 3.27%、1×128 2.40%、128×128 2.75%、微缩放 2.30%，变成 0 的依次是 325、51、162、16 个；拖到 100,000 倍，逐张量的误差到 62.5%，44.9% 的值变成 0。',
    '本页「手撕」一节的代码里对应的那一行也亮',
    '图是示意：',
    '前三种的 scale 是 amax/448，位数按 FP32 记，图里用 64 位浮点算',
    '条高是离群通道以外 65,280 个值的相对误差的平均，按这些设定精确算出',
    '（2209.05433 v2 表 1）；相邻两个 2 的幂之间有 8 个格点，间隔是下面那个 2 的幂的 1/8',
    '直接变成 0（本页推的）',
    '（128×128，§3.3.2）。§3.3.2 没写这两种 scale 的格式，本页按 FP32 记；「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页 FP8 dispatch 每份的 56 个缩放因子是 224 字节，正是每个 4 字节。',
    '（OCP 的 MX 规范 v1.0 §5.4.1）',
    '规范 §6.3 建议（should，不是必须）',
    '就是 2310.10537 v3 算法 1 的',
    '2506.08027 v2 附录 A.1 改成把 amax/448 向上取到 2 的幂',
    'v2 §3.3 说向下取会让缩放后的值超出范围、多出量化噪声',
    'v1 §3.1 说 843M 的模型用 OCP 的取法训 300B token 时发散，训 1T token 时和 BF16 的差距越拉越大',
    '前向沿 ',
    'Dgrad 沿输出通道加，Wgrad 沿 token 加',
    'DeepSeek-V3 附录 B.2 说激活在前向按 1×128、反向按 128×1',
    '§3.5.2 说反向要把它读出来、反量化、转置、重新量化成 128×1 再存回去',
    '前向和 Dgrad 能用同一份（本页的读法）',
    '128 是明显提高精度又不多花时间的最小间隔',
    '不模拟 Tensor Core 里约 14 位的累加',
    'Transformer Engine 2.21 的 DelayedScaling 默认 amax_history_len=1024、amax_compute_algo=\'max\'',
    'FP8-LM 的附录 A.2（2310.18313 v2）',
    '2409.12517 v2 §2 说它假设各步的统计量一样，容易受离群值影响',
    '（本页推的，本页的测试核对）',
    'Float8CurrentScaling',
    '守卫用到文件开头的 _check_gran、_check_amax、_check_matrix、_check_shape、_check_inner 和 _check_history',
    '只用 NumPy 和标准库的 math、numbers、decimal。',
    '测试（solutions/distributed/test_fp8_training.py，在 torch 2.12.0 和 2.15.0 上跑过）核对：',
    '和 src/lib/low-bit.ts 的单元测试里 e4m3 的 15 条一样',
    '两万个随机数',
    '不截断时 2.12.0 给 NaN、2.15.0 给 ±448',
    '这些只读出来记下',
    '300 × 290 的矩阵上四种粒度的每一块',
    '（微缩放落在 224 到 448）',
    '从 100 倍起误差和变成 0 的个数都是逐张量 > 128×128 > 1×128 > 微缩放',
    '（5 × 300 乘 300 × 200 等四种形状）',
    '窗口长度 1、3、1,024 时的每一步',
    'solutions/inference/activation_fp8_fp4.py 的 fake_quant_fp8 和 solutions/rl-basics/mulberry32.py 按文件路径载入对照',
    '（读单元测试里的那张表），守卫和错误信息一样。',
  ])
    await expect(article, t).toContainText(t);
  for (const s of [
    '\\gamma = \\frac{\\mathrm{amax}}{448},\\quad \\hat x = \\gamma\\cdot\\mathrm{e4m3}(x/\\gamma)',
    '\\gamma_{\\text{MX}} = 2^{\\lceil\\log_2(\\mathrm{amax}/448)\\rceil}',
    'Y &= XW',
    '\\nabla X &= \\nabla Y\\,W^\\top',
    '\\nabla W &= X^\\top\\,\\nabla Y',
    '\\lvert x\\rvert < 2^{-6}\\gamma',
    '\\lvert x\\rvert \\le 2^{-10}\\gamma',
    '2^{\\lfloor\\log_2\\mathrm{amax}\\rfloor - 8}',
    '[256, 512)',
    'N_C = 128',
    '(448/\\mathrm{amax})/2^{\\text{margin}}',
  ])
    await tex(article, s);
  await expect(page.locator('.prose .callout')).toHaveCount(1);
  // 速览
  await expect(page.locator('#overview .stat__v')).toHaveText(['448', '1×128 / 128×128', '< 0.25%']);
  for (const t of ['（约 16B 参数、1.33T token 和 230B、0.9T 两个消融模型，2412.19437 v2 附录 B.1）', 'AdamW 的两个矩存 BF16（§3.3.3）', '（本页推的）', '2409.12517 v2 §2 说它容易受离群值影响', '2605.09825 v4 用 MXFP4 从头训练 Llama 3.1-8B，说量化 Wgrad 是收敛变差的主要原因']) await expect(page.locator('#overview'), t).toContainText(t);
  await tex(page.locator('#overview'), '\\gamma = \\mathrm{amax}/448');
  // 2026 年 6 月以后的论文只在答案的追问里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    const li = page.locator('#interview .answer__body li').filter({ hasText: id });
    await expect(li, id).toHaveCount(1);
    expect(((await li.textContent()) ?? '').trimStart(), id).toMatch(/^追问：/);
  }
});

test('the notation defines this page letters and names the clashes, and those pages name this one in theirs', async ({ page }) => {
  await page.goto(URL);
  const note = page.locator('.prose p').filter({ hasText: '记号。' });
  await expect(note).toHaveCount(1);
  for (const s of [
    '是一个线性层的输入（激活），每行一个 token、每列一个通道；',
    '是它的权重，行是输入通道、列是输出通道；',
    '是损失对它们的梯度；矩阵乘里被加起来的那一维叫内维，写成文字。',
    '是某个张量里的一个值，',
    '是它量化再还原以后的值；',
    '是一块里绝对值的最大值，',
    '是这块的 scale，',
    '是就近舍入到 E4M3（恰在中间取尾数偶的一边，超过 448 截到 448）。',
    '是 DeepSeek-V3 提升累加的间隔（2412.19437 v2 §3.3.2 的写法）。',
    'delayed scaling 的历史长度写成文字，Transformer Engine 记作 amax_history_len。',
    '「激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化」那一页的',
    '和本页一样，它的',
    '是 SmoothQuant 的平滑因子，NVFP4 的两级 scale 记作',
    '「优化器状态与显存：8-bit 优化器、GaLore 与主参数」那一页的',
    '，行是输出，和本页的',
    '差一个转置。',
    '「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的',
    '是 Thakur 等的每字节归约时间，',
    '是 Patarasuk 和 Yuan 的元素数。',
    '「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页的',
    '是 GeLU 的输出。',
    '「ZeRO-1/2/3 与 FSDP」那一页的',
    '是一层的参数分片和梯度分片。',
    '「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页的',
    '是 DeepSeek-V3 技术报告表 2 里对权重的梯度那部分的时间。',
    '「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页的',
    '是一行里的一个分数。',
  ])
    await expect(note, s).toContainText(s);
  expect(`|${(await note.locator(ANN).allTextContents()).join('|')}|`).toBe(
    '|X|W|Y = XW|\\nabla Y|\\nabla X|\\nabla W|x|\\hat x|\\mathrm{amax}|\\gamma|\\mathrm{e4m3}(\\cdot)|N_C|X|W|s|s_{enc}|s_b|W|d_{\\text{out}}\\times d_{\\text{in}}|W|\\gamma|X|Y|W|\\nabla W|W|x|',
  );
  // 别的页的「记号」点名本页的那半句：按每一个分句钉，字母前后各带一个邻居
  const CASES = [
    ['distributed/collectives-ddp/', ['本页的式子不计；', '是一块的 scale。', '是 Patarasuk 和 Yuan 的元素数，', '是一个线性层的输入。'], ['|\\gamma|\\gamma|T|', '|X|X|s|'], 2],
    ['distributed/tensor-parallel/', ['是 GeLU 的输出（', '是一个线性层的输出），'], ['|Y|Y|Z|'], 1],
    ['distributed/zero-fsdp/', ['是一层的参数分片和梯度分片（', '是一个线性层的整个权重和它的梯度）。手撕题的代码里'], ['|W|\\nabla W|W|\\nabla W|N|'], 1],
    ['distributed/pipeline-parallel/', ['和其中对权重那部分的时间（', '是一个线性层的权重），'], ['|W|W|F\\&B|'], 1],
    ['distributed/context-parallel/', ['是一行里的一个分数（', '是某个张量里的一个值）；'], ['|x|x|o|'], 1],
  ] as const;
  for (const [p, clauses, letters, n] of CASES) {
    await page.goto(p);
    const para = page.locator('.prose p').filter({ hasText: '记号。' }).filter({ hasText: `${TITLE}的` });
    await expect(para, p).toHaveCount(1);
    expect(((await para.textContent()) ?? '').split(`${TITLE}的`).length - 1, p).toBe(n);
    for (const c of clauses) await expect(para, `${p} ${c}`).toContainText(c);
    const ann = `|${(await para.locator(ANN).allTextContents()).join('|')}|`;
    for (const l of letters) expect(ann, `${p} ${l}`).toContain(l);
  }
});

test('the glossary MXFP8 explains itself here, the related list is pinned, the four pages that point here carry their sentence and list it back, and it is the eighth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['activation-fp8-fp4', 'expert-parallel', 'optimizer-memory', 'train-inference-mismatch']);
  // MXFP8 的详解就是本页；FP8、MXFP4、NVFP4 的详解在激活量化那一页
  await expect(page.locator('#gl-mxfp8')).toHaveCount(1);
  await expect(page.locator('#gl-mxfp8 .gl-pop__link')).toHaveCount(0);
  await expect(page.locator('#gl-mxfp8')).toContainText('Microscaling FP8 · 微缩放 8 位浮点');
  await expect(page.locator('#gl-mxfp8 .gl-pop__desc')).toHaveText('微缩放（Microscaling）规范里的 8 位格式：每 32 个 FP8 值共用一个 8 位的 scale，scale 只能是 2 的幂，平均每个值 8.25 bit。Blackwell 的 Tensor Core 支持。');
  for (const id of ['#gl-fp8', '#gl-mxfp4', '#gl-nvfp4']) await expect(page.locator(`${id} .gl-pop__link`), id).toHaveAttribute('href', /inference\/activation-fp8-fp4\/$/);
  const CASES = [
    ['inference/activation-fp8-fp4/', 'lowbit-kernel', `预训练里 FP8、FP4 怎样定 scale、哪些矩阵乘用低精度、什么留在高精度，见${TITLE}。`],
    ['alignment-rl/train-inference-mismatch/', 'mismatch-sources', `训练本身用 FP8 时每个矩阵乘怎样缩放、什么留在高精度，见${TITLE}。`],
    ['optimization/optimizer-memory/', 'optmem-master', `矩阵乘用 FP8 训练时优化器状态和主参数各留什么精度，见${TITLE}。`],
    ['distributed/expert-parallel/', 'ep-a2a-heavy', `2603.13606 v3 §IV-B），scale 怎样定见${TITLE}；限制每个 token 去的节点数`],
  ] as const;
  for (const [p, qid, text] of CASES) {
    await page.goto(p);
    await expect(page.locator(`#interview .qi[data-qid="${qid}"]`).filter({ hasText: text }), p).toHaveCount(1);
    await expect(page.locator('#related a[href$="distributed/fp8-training/"]'), p).toHaveCount(1);
  }
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel', 'activation-recompute', 'pipeline-parallel', 'context-parallel', 'expert-parallel', 'fp8-training']);
  await expect(page.locator('article[data-topic="fp8-training"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：8 个知识点、6 + 6 + 6 + 5 + 6 + 5 + 5 + 5 = 44 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('8 个知识点 · 44 题');
});
