import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'position-encoding/rope-base-length/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['base b', '训练长度 L'] as const;
const LINES = {
  ladder: 'return 2 * math.pi / theta',
  incomplete: 'return np.flatnonzero(wavelengths(d, base) > L)',
  bf16: 'return 2.0 ** (e - bits)',
} as const;
const NB = '\u00a0';

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['lo', 'hi', 'L', 'inc', 'm', 'bf16', 'fp32'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
const pairs = (n: number) => `${n}${NB}对`;
const inc = (fig: Locator) => fig.locator('rect.rbl__bar--inc:not(.rbl__swatch)').evaluateAll((els) => els.map((el) => Number(el.getAttribute('data-i'))));
const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, k) => a + k);

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; the base and the training length move the bars, the line and the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.rbl');
  // 名字写短（D190 以后放不下会换行）：每个滑块的轨道都要比 100 像素宽，名字只占一行（一行约 23px）
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：b = 10⁴、L = 4096，第 46 到 63 对转不满一圈
  await expect(slider(fig, 'base b')).toHaveAttribute('aria-valuetext', '10⁴');
  await expect(slider(fig, '训练长度 L')).toHaveAttribute('aria-valuetext', '4096');
  await expect(box).toHaveAttribute('data-base', '10000');
  await expect(box).toHaveAttribute('data-l', '4096');
  await expect(fig.locator('rect.rbl__bar:not(.rbl__swatch)')).toHaveCount(64);
  expect(await inc(fig)).toEqual(range(46, 63));
  expect(await reads(fig)).toEqual(['6.28', `5.44${NB}×${NB}10⁴`, '4096', pairs(18), '4095', '16', '1/4096']);
  await expect(fig.locator('[data-v="range"]')).toHaveText('第 46 到 63 对');
  await expect(fig.locator('text.rbl__llabel')).toHaveText('L = 4096');
  expect(await fig.locator('line.rbl__len').getAttribute('y1')).toBe('77.81');
  expect(await fig.locator('rect.rbl__bar[data-i="0"]').getAttribute('height')).toBe('11.97');
  // base 的两端：10⁷ 时 38 对，500 时一对都没有
  await slider(fig, 'base b').press('End');
  await expect(slider(fig, 'base b')).toHaveAttribute('aria-valuetext', '10⁷');
  await expect(box).toHaveAttribute('data-base', '10000000');
  expect(await inc(fig)).toEqual(range(26, 63));
  expect(await reads(fig)).toEqual(['6.28', `4.88${NB}×${NB}10⁷`, '4096', pairs(38), '4095', '16', '1/4096']);
  await slider(fig, 'base b').press('Home');
  await expect(slider(fig, 'base b')).toHaveAttribute('aria-valuetext', '500');
  await expect(box).toHaveAttribute('data-base', '500');
  expect(await inc(fig)).toEqual([]);
  expect(await reads(fig)).toEqual(['6.28', `2.85${NB}×${NB}10³`, '4096', pairs(0), '4095', '16', '1/4096']);
  await expect(fig.locator('[data-v="range"]')).toHaveCount(0);
  // Llama 3 的 5 × 10⁵：4096 内 32 对，32768 内 22 对；base 换回 10⁴、L = 32768 时 4 对
  await to(fig, 'base b', 2);
  await expect(slider(fig, 'base b')).toHaveAttribute('aria-valuetext', '5 × 10⁵');
  expect(await inc(fig)).toEqual(range(32, 63));
  await to(fig, '训练长度 L', 3);
  await expect(slider(fig, '训练长度 L')).toHaveAttribute('aria-valuetext', '32768');
  await expect(box).toHaveAttribute('data-l', '32768');
  expect(await inc(fig)).toEqual(range(42, 63));
  expect(await reads(fig)).toEqual(['6.28', `2.56${NB}×${NB}10⁶`, '32768', pairs(22), '32767', '128', '1/512']);
  await to(fig, 'base b', 1);
  expect(await inc(fig)).toEqual(range(60, 63));
  await expect(fig.locator('text.rbl__llabel')).toHaveText('L = 32768');
  // 训练长度的两端
  await slider(fig, '训练长度 L').press('End');
  await expect(slider(fig, '训练长度 L')).toHaveAttribute('aria-valuetext', '131072');
  await expect(box).toHaveAttribute('data-l', '131072');
  expect(await reads(fig)).toEqual(['6.28', `5.44${NB}×${NB}10⁴`, '131072', pairs(0), '131071', '512', '1/128']);
  await slider(fig, '训练长度 L').press('Home');
  await expect(slider(fig, '训练长度 L')).toHaveAttribute('aria-valuetext', '2048');
  await expect(box).toHaveAttribute('data-l', '2048');
  expect(await reads(fig)).toEqual(['6.28', `5.44${NB}×${NB}10⁴`, '2048', pairs(23), '2047', '8', '1/8192']);
  expect(await inc(fig)).toEqual(range(41, 63));
  expect(errors).toEqual([]);
});

/** 指着虚线 L：横线的包围盒是 0 高，所以按坐标点在它的中点上 */
async function pointAtLine(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const l = el as SVGLineElement;
    const [x, y] = [(l.x1.baseVal.value + l.x2.baseVal.value) / 2, l.y1.baseVal.value];
    const m = l.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('rbl__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  /** 每个 key 在图里挂了几个元素：柱子一组和波长的读数、虚线一组和转不满一圈的读数、间隔的读数 */
  const CASES = [
    ['ladder', 2],
    ['incomplete', 2],
    ['bf16', 1],
  ] as const;
  for (const [key, n] of CASES) {
    const fig = await open(page);
    await expect(fig.locator('.rbl__key'), key).toHaveCSS('opacity', '1');
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(n);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n + 1);
    // 图例讲的是柱子和 L 那条虚线：点亮柱子（ladder）或虚线（incomplete）时不变淡，点亮间隔那一行（bf16）时变淡
    await expect(fig.locator('.rbl__key'), key).toHaveCSS('opacity', key === 'bf16' ? '0.25' : '1');
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着柱子（落到透明的矩形上），亮的是 wavelengths 的 return。矩形的中间压着虚线的粗线，所以点在左下方
  const hit = fig.locator('.rbl__bars rect.rbl__hit');
  await hit.scrollIntoViewIfNeeded();
  const hb = (await hit.boundingBox())!;
  const position = { x: hb.width * 0.25, y: hb.height * 0.9 };
  if (mobile) await hit.tap({ position });
  else await hit.hover({ position });
  await expect(lit).toContainText(LINES.ladder);
  await pointAtLine(page, fig.locator('line.rbl__hitline'), mobile);
  await expect(lit).toContainText(LINES.incomplete);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(fig.locator('.rbl__row-read[data-hl="bf16"]'), mobile);
  await expect(lit).toContainText(LINES.bf16);
  // 柱子、网格、虚线、图例和字都不接指针：柱子的中间落到的是透明的矩形
  const b = (await fig.locator('rect.rbl__bar[data-i="30"]').boundingBox())!;
  const at = await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [b.x + b.width / 2, b.y + b.height / 2]);
  expect(at).toBe('rbl__hit');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.rbl__bar', 'line.rbl__grid', 'line.rbl__len', 'rect.rbl__swatch', 'text.rbl__name', 'text.rbl__rowname', 'text.rbl__tick', 'text.rbl__ytick', 'text.rbl__llabel'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the optional solution of the page, the page has five questions without a 手撕 one, and the glossary’s ABF points here', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/position-encoding/rope_base_length.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def wavelengths(d, base):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前 wavelengths 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(3);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(code).toContainText('def bf16_round(x):');
  await expect(code).not.toContainText('def figure_readouts');
  await expect(code).not.toContainText('def num(x):');
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 2], ['对比', 1], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="ropebase-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of ['转不满一圈的是 18 对（第 46 到 63 对）', '变成 32 对', '还有 22 对', '只剩 4 对', '就一对都没有', '位置 32767 附近 BF16 相邻两个数差 128'])
    await expect(body, s).toContainText(s);
  const calc = page.locator('#interview .qi[data-qid="ropebase-precision"]');
  await expect(calc).toContainText('BF16 差');
  await expect(calc).toContainText('4095 舍入成 4096');
  await expect(page.locator('#interview .qi[data-qid="ropebase-critical"]')).toContainText('见「RoPE 旋转位置编码」那一页「面试追问」一节里讲波长的那道题');
  const article = page.locator('.prose');
  await expect(article).toContainText('改频率的插值办法（PI、NTK-aware、YaRN）见「RoPE 插值：PI、NTK-aware、YaRN 与 LongRoPE」那一页。');
  await expect(page.locator('#interview .qi[data-qid="ropebase-abf"]')).toContainText('PI 见「RoPE 插值：PI、NTK-aware、YaRN 与 LongRoPE」那一页。');
  // 2026 年 6 月以后的论文只在答案里
  for (const id of ['2606.23687', '2611.37952']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
  // 缩写表的 ABF 指向本页：本页的弹出框没有链接，rope-interpolation 那一页的链到这里
  await expect(page.locator('#gl-abf')).toHaveCount(1);
  await expect(page.locator('#gl-abf .gl-pop__link')).toHaveCount(0);
  await expect(page.locator('#gl-abf .gl-pop__desc')).toContainText('把 RoPE 的 base 调大');
  await page.goto('position-encoding/rope-interpolation/');
  await expect(page.locator('#gl-abf .gl-pop__link')).toHaveAttribute('href', /\/position-encoding\/rope-base-length\/$/);
});

test('the bars take the accent and the never-finishing ones the warning colour of their legend swatches, and pointing at a group shades its readout row and dims the rest (the bars keep their own colours with no outline, the line of L turns into a solid --link-hl line while the never-finishing bars do not dim, the legend dims only while the readout of the BF16 spacing is lit) while its hit shapes stay clear, in dark mode and again in light mode', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'opacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const warn = await tokenColor(page, '--warn');
    const bar = fig.locator('rect.rbl__bar[data-i="10"]');
    const inc = fig.locator('rect.rbl__bar--inc[data-i="50"]');
    expect(await style(bar, 'fill'), scheme).toBe(accent);
    expect(await style(inc, 'fill'), scheme).toBe(warn);
    // 图例的两块和图里的两种柱子一样，字也是对的那一块的
    const sw = fig.locator('.rbl__key rect.rbl__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).fill)), scheme).toEqual([accent, warn]);
    await expect(fig.locator('.rbl__key text')).toHaveText(['在 L 内转得满一圈', 'λᵢ > L，在 L 内转不满一圈']);
    expect(await style(fig.locator('text.rbl__ytick').first(), 'fill'), scheme).toBe(await tokenColor(page, '--text-2'));
    expect(await style(fig.locator('[data-v="inc"]'), 'color'), scheme).toBe(accent);
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const bars = fig.locator('.rbl__bars');
    const limit = fig.locator('.rbl__limit');
    const row = (key: string) => fig.locator(`.rbl__row-read[data-hl="${key}"]`);
    // 没点亮时：读数行没有底色，什么都不变淡
    await expect(row('ladder'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(limit, scheme).toHaveCSS('opacity', '1');
    // 真的用指针指着柱子（落到透明的矩形上；矩形的中间压着虚线的粗线，所以点在左下方）：
    // 柱子保持自己的填充色、不描边（站点规则给的 2.5px 的 stroke-width 还在，但 stroke 是 none），透明的矩形没有边、照样接指针，波长那一行有底色，另外两行没有，虚线变淡、图例不变淡
    const hit = bars.locator('rect.rbl__hit');
    await hit.scrollIntoViewIfNeeded();
    const hb = (await hit.boundingBox())!;
    const position = { x: hb.width * 0.25, y: hb.height * 0.9 };
    if (mobile) await hit.tap({ position });
    else await hit.hover({ position });
    await expect(bars, scheme).toHaveAttribute('data-hl-on', '');
    await expect(bar, scheme).toHaveCSS('stroke', 'none');
    await expect(inc, scheme).toHaveCSS('stroke', 'none');
    expect(await style(bar, 'fill'), scheme).toBe(accent);
    expect(await style(inc, 'fill'), scheme).toBe(warn);
    await expect(hit, scheme).toHaveCSS('stroke', 'none');
    await expect(hit, scheme).toHaveCSS('fill', CLEAR);
    await expect(hit, scheme).toHaveCSS('pointer-events', 'all');
    await expect(row('ladder'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('incomplete'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(row('bf16'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(limit, scheme).toHaveCSS('opacity', '0.25');
    await expect(fig.locator('.rbl__key'), scheme).toHaveCSS('opacity', '1');
    // 指着 L 那条虚线：虚线变成 2.5px 的 --link-hl 实线，透明的粗线 12px 宽、只在描边上接指针，
    // 转不满一圈那一行有底色；转得满一圈的柱子变淡，转不满的那几对正是这条线说的，不变淡
    const hitline = limit.locator('line.rbl__hitline');
    await pointAtLine(page, hitline, mobile);
    await expect(limit, scheme).toHaveAttribute('data-hl-on', '');
    const len = limit.locator('line.rbl__len');
    await expect(len, scheme).toHaveCSS('stroke', hl);
    await expect(len, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(len, scheme).toHaveCSS('stroke-dasharray', 'none');
    await expect(hitline, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hitline, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hitline, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(row('incomplete'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('ladder'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(bars, scheme).toHaveCSS('opacity', '1');
    await expect(bar, scheme).toHaveCSS('opacity', '0.25');
    await expect(inc, scheme).toHaveCSS('opacity', '1');
    await expect(fig.locator('.rbl__key'), scheme).toHaveCSS('opacity', '1');
    // 指着间隔那一行：柱子整组变淡，转不满一圈的也一样，图例也变淡
    await point(row('bf16'), mobile);
    await expect(row('bf16'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(bars, scheme).toHaveCSS('opacity', '0.25');
    await expect(fig.locator('.rbl__key'), scheme).toHaveCSS('opacity', '0.25');
    await expect(bar, scheme).toHaveCSS('opacity', '1');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.rbl svg').evaluate((svg: SVGSVGElement) => {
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

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another at any base and L', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.rbl__ytick')).toHaveText(['1', '10²', '10⁴', '10⁶', '10⁸']);
  await expect(fig.locator('text.rbl__tick')).toHaveText(['0', '16', '32', '48', '63']);
  await expect(fig.locator('text.rbl__rowname')).toHaveText(['λᵢ', '第 i 对']);
  for (let b = 0; b < 5; b++) {
    await to(fig, 'base b', b);
    for (let l = 0; l < 5; l++) {
      await to(fig, '训练长度 L', l);
      await expect(fig.locator('.rbl')).toHaveAttribute('data-l', String([2048, 4096, 8192, 32768, 131072][l]));
      expect(await stray(fig), `base ${b} L ${l}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('rope-interpolation and mid-training-annealing point here and list it as related both ways, and it is the page after rope-interpolation in the module', async ({ page }) => {
  const TITLE = '「RoPE 的 base 与训练长度：调大 base、base 的下界与 PoSE」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['rope-interpolation', 'mid-training-annealing', 'nope-interleaved']);
  const CASES = [
    ['position-encoding/rope-interpolation/', '#interview .qi[data-qid="ropeinterp-ntk"]', `Code Llama 的论文自己写的是调大 base period，ABF 这个名字出自 Llama 2 Long 的论文，见${TITLE}。`],
    ['pretraining/mid-training-annealing/', '.prose', `mid-training 里的长上下文扩展（调大 RoPE 的 base、在更长的序列上接着训），见${TITLE}。`],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(text);
    await expect(page.locator('#related a[href$="position-encoding/rope-base-length/"]'), p).toHaveCount(1);
  }
  await page.goto('position-encoding/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.indexOf('rope-base-length')).toBe(ids.indexOf('rope-interpolation') + 1);
  await expect(page.locator('article[data-topic="rope-base-length"]')).toContainText('5 道面试题 · 含手撕');
});
