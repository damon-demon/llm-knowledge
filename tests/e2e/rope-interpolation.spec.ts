import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'position-encoding/rope-interpolation/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['方法', '倍数 s'] as const;
const LINES = {
  pi: 'return inv_freq(d, base) / s',
  ntk: 'return inv_freq(d, base * s ** (d / (d - 2)))',
  ramp: 'return np.clip((np.asarray(r, dtype=float) - alpha) / (beta - alpha), 0.0, 1.0)',
  yarn: 'return (1 - g) * theta / s + g * theta',
  temp: 'return 1.0 if s <= 1 else 0.1 * math.log(s) + 1.0',
} as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['hi', 'lo', 'keep', 'full', 'mid', 'oob', 'temp'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
const pairs = (n: number) => `${n}\u00a0对`;
/** 第 i 对的柱高（属性值，lib 的 rsxH 算的） */
const heights = (fig: Locator, is: number[]) => Promise.all(is.map((i) => fig.locator(`rect.rpi__bar[data-i="${i}"]`).getAttribute('height')));

/** 「方法」先到 PI，再往右走 n 档 */
async function methodTo(fig: Locator, n: number) {
  await slider(fig, '方法').press('Home');
  for (let i = 0; i < n; i++) await slider(fig, '方法').press('ArrowRight');
}

/** 「倍数 s」先到 2，再往右走 n 档 */
async function scaleTo(fig: Locator, n: number) {
  await slider(fig, '倍数 s').press('Home');
  for (let i = 0; i < n; i++) await slider(fig, '倍数 s').press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; PI, NTK-aware and YaRN at s = 2, 8 and 32 give their readouts and bar heights', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.rpi');
  // 名字写短（D190 以后放不下会换行）：每个滑块的轨道都要比 100 像素宽，名字只占一行（一行约 23px）
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：PI、s = 8，64 根柱子一样长，都到 ×1/8
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', 'PI');
  await expect(slider(fig, '倍数 s')).toHaveAttribute('aria-valuetext', '8');
  await expect(box).toHaveAttribute('data-method', '0');
  await expect(box).toHaveAttribute('data-s', '8');
  await expect(fig.locator('rect.rpi__bar:not(.rpi__swatch)')).toHaveCount(64);
  await expect(fig.locator('rect.rpi__bar--oob:not(.rpi__swatch)')).toHaveCount(0);
  expect(await reads(fig)).toEqual(['1/8', '1/8', pairs(0), pairs(64), pairs(0), pairs(0), '不改']);
  expect(await heights(fig, [0, 32, 63])).toEqual(['66', '66', '66']);
  await expect(fig.locator('.rpi__read')).toContainText('在 L 内转不满一圈的 18 对里');
  // NTK-aware：第 0 对不动，第 63 对除以 8，第 46 到 62 对是警示色
  await methodTo(fig, 1);
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', 'NTK-aware');
  await expect(box).toHaveAttribute('data-method', '1');
  expect(await reads(fig)).toEqual(['1', '1/8', pairs(1), pairs(1), pairs(62), pairs(17), '不改']);
  expect(await heights(fig, [0, 32, 63])).toEqual(['0', '33.52', '66']);
  const oob = fig.locator('rect.rpi__bar--oob:not(.rpi__swatch)');
  await expect(oob).toHaveCount(17);
  expect(await oob.evaluateAll((els) => els.map((el) => Number(el.getAttribute('data-i'))))).toEqual(Array.from({ length: 17 }, (_, k) => 46 + k));
  // 两端的 s 也是 17 对
  await slider(fig, '倍数 s').press('End');
  await expect(slider(fig, '倍数 s')).toHaveAttribute('aria-valuetext', '32');
  await expect(box).toHaveAttribute('data-s', '32');
  expect(await reads(fig)).toEqual(['1', '1/32', pairs(1), pairs(1), pairs(62), pairs(17), '不改']);
  await slider(fig, '倍数 s').press('Home');
  await expect(slider(fig, '倍数 s')).toHaveAttribute('aria-valuetext', '2');
  await expect(box).toHaveAttribute('data-s', '2');
  await expect(oob).toHaveCount(17);
  // YaRN：21 对不动、18 对除以 s、25 对过渡，没有警示色，温度随 s 变
  await slider(fig, '方法').press('End');
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', 'YaRN');
  await expect(box).toHaveAttribute('data-method', '2');
  expect(await reads(fig)).toEqual(['1', '1/2', pairs(21), pairs(18), pairs(25), pairs(0), '1.069']);
  await expect(fig.locator('[data-v="logit"]')).toHaveText('1.143');
  await scaleTo(fig, 2);
  await expect(box).toHaveAttribute('data-s', '8');
  expect(await reads(fig)).toEqual(['1', '1/8', pairs(21), pairs(18), pairs(25), pairs(0), '1.208']);
  await expect(fig.locator('[data-v="logit"]')).toHaveText('1.459');
  await expect(oob).toHaveCount(0);
  expect(await heights(fig, [20, 21, 32, 45, 46])).toEqual(['0', '0.23', '40.31', '65.97', '66']);
  await expect(fig.locator('.rpi__read')).toContainText('注意力的温度：q、k 各乘上 √(1/t) = 0.1 ln s + 1 = 1.208，logits 乘上 1/t = 1.459');
  await slider(fig, '倍数 s').press('End');
  await expect(fig.locator('[data-v="temp"]')).toHaveText('1.347');
  await expect(fig.locator('[data-v="logit"]')).toHaveText('1.813');
  // 回到 PI：温度一行是「不改」
  await slider(fig, '方法').press('Home');
  await expect(fig.locator('[data-v="temp"]')).toHaveText('不改');
  await expect(fig.locator('[data-v="logit"]')).toHaveCount(0);
  expect(errors).toEqual([]);
});

/** 指着斜坡的一条虚线：竖线的包围盒是 0 宽，所以按坐标点在它的中点上 */
async function pointAtBound(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const l = el as SVGLineElement;
    const [x, y] = [l.x1.baseVal.value, (l.y1.baseVal.value + l.y2.baseVal.value) / 2];
    const m = l.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('rpi__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('each linked line lights its part of the figure (a method’s line only while that method is shown), and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  /** 每个 key 要先选的方法和它在图里挂了几个元素：方法的柱子和第一行读数、两条虚线一组、温度一行 */
  const CASES = [
    ['pi', 0, 2],
    ['ntk', 1, 2],
    ['yarn', 2, 2],
    ['ramp', 0, 1],
    ['temp', 2, 1],
  ] as const;
  for (const [key, method, n] of CASES) {
    const fig = await open(page);
    await methodTo(fig, method);
    await expect(fig.locator('.rpi__key'), key).toHaveCSS('opacity', '1');
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(n);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n + 1);
    // 图例讲的是柱子：点亮柱子（pi、ntk、yarn）时不变淡，点亮两条虚线（ramp）或温度那一行（temp）时变淡
    await expect(fig.locator('.rpi__key'), key).toHaveCSS('opacity', key === 'ramp' || key === 'temp' ? '0.25' : '1');
  }
  // 显示 PI 时，NTK-aware 的那一行在图里没有东西可亮
  {
    const fig = await open(page);
    const line = page.locator(`${CODE} .ac__ln[data-hl="ntk"]`);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]')).toHaveCount(1);
    await expect(fig.locator('[data-hl-on]')).toHaveCount(0);
  }
  const fig = await open(page);
  await methodTo(fig, 2);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着柱子（落到透明的矩形上），亮的是 YaRN 的那一行
  const hit = fig.locator('.rpi__bars[data-hl="yarn"] rect.rpi__hit');
  await hit.scrollIntoViewIfNeeded();
  await point(hit, mobile);
  await expect(lit).toContainText(LINES.yarn);
  await pointAtBound(page, fig.locator('line.rpi__hitline').first(), mobile);
  await expect(lit).toContainText(LINES.ramp);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  await point(fig.locator('.rpi__row-read[data-hl="temp"]'), mobile);
  await expect(lit).toContainText(LINES.temp);
  // 柱子、网格、虚线、图例和字都不接指针：柱子的中间落到的是透明的矩形
  const b = (await fig.locator('rect.rpi__bar[data-i="50"]').boundingBox())!;
  const at = await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [b.x + b.width / 2, b.y + b.height / 2]);
  expect(at).toBe('rpi__hit');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.rpi__bar', 'line.rpi__grid', 'line.rpi__bound', 'rect.rpi__swatch', 'text.rpi__name', 'text.rpi__rowname', 'text.rpi__tick', 'text.rpi__ytick', 'text.rpi__blabel'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the required solution of the page, the page has six questions with one 手撕, and the glossary sends PI, NTK and YaRN here', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/position-encoding/rope_interpolation.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def inv_freq(d, base):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前 inv_freq 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(3);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(code).toContainText('def dynamic_scale(T, L):');
  await expect(code).not.toContainText('def figure_readouts');
  await expect(code).not.toContainText('def yarn_inv_freq_index_ramp');
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 3], ['对比', 1], ['计算', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="ropeinterp-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(cmp.locator('.answer__body')).toContainText('在图上看。');
  await expect(cmp.locator('.answer__body')).toContainText('读数是「有 17 对」转过训练时没见过的角度');
  await expect(cmp.locator('.answer__body')).toContainText('一直是 17 对');
  await expect(cmp.locator('.answer__body')).toContainText('温度一行是 1.208 和 1.459');
  const calc = page.locator('#interview .qi[data-qid="ropeinterp-yarn-calc"]');
  await expect(calc).toContainText('共 21 对');
  await expect(calc).toContainText('共 18 对');
  await expect(calc).toContainText('共 25 对');
  await expect(calc).toContainText('按论文乘上 0.281，按这个实现乘上 0.596');
  const article = page.locator('.prose');
  await expect(article).toContainText('见「RoPE 旋转位置编码」那一页。');
  await expect(page.locator('#interview .qi[data-qid="ropeinterp-why"]')).toContainText('见「RoPE 旋转位置编码」那一页「面试追问」一节里讲波长的那道题');
  await expect(page.locator('#interview .qi[data-qid="ropeinterp-dynamic"]')).toContainText('KV cache 本身见「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页。');
  // 2026 年 6 月以后的论文只在答案里
  for (const id of ['2607.07678', '2607.19363', '2611.31113']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
  // 缩写表的 PI、NTK、YaRN 指向本页：本页的弹出框没有链接，rope 那一页的链到这里
  for (const id of ['pi', 'ntk', 'yarn']) {
    await expect(page.locator(`#gl-${id}`), id).toHaveCount(1);
    await expect(page.locator(`#gl-${id} .gl-pop__link`), id).toHaveCount(0);
  }
  await expect(page.locator('#gl-pi .gl-pop__desc')).toContainText('把位置 m 线性压缩成 m/s');
  await page.goto('position-encoding/rope/');
  for (const id of ['pi', 'ntk', 'yarn']) await expect(page.locator(`#gl-${id} .gl-pop__link`), id).toHaveAttribute('href', /\/position-encoding\/rope-interpolation\/$/);
  await expect(page.locator('#gl-rope .gl-pop__link')).toHaveCount(0); // RoPE 仍然指向 rope 那一页
});

test('the bars take the accent and the out-of-range ones the warning colour of their legend swatches, and pointing at a group shades its readout row and dims the rest (the bars keep their own colours with no outline, the two dashed lines turn into solid --link-hl lines, the legend dims only while something other than the bars is lit) while its hit shapes stay clear, in dark mode and again in light mode', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'opacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    await methodTo(fig, 1);
    const accent = await tokenColor(page, '--accent');
    const warn = await tokenColor(page, '--warn');
    const bar = fig.locator('rect.rpi__bar[data-i="10"]');
    const out = fig.locator('rect.rpi__bar--oob[data-i="50"]');
    expect(await style(bar, 'fill'), scheme).toBe(accent);
    expect(await style(out, 'fill'), scheme).toBe(warn);
    // 图例的两块和图里的两种柱子一样，字也是对的那一块的
    const sw = fig.locator('.rpi__key rect.rpi__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).fill)), scheme).toEqual([accent, warn]);
    await expect(fig.locator('.rpi__key text')).toHaveText(['第 i 对的 θ′ᵢ/θᵢ', '转不满一圈、到 sL 时超出见过的角度']);
    // 纵轴上 ×1/s 那一格是主色，其余是 --text-2
    await expect(fig.locator('text.rpi__ytick--s')).toHaveText('×1/8');
    expect(await style(fig.locator('text.rpi__ytick--s'), 'fill'), scheme).toBe(accent);
    expect(await style(fig.locator('text.rpi__ytick').first(), 'fill'), scheme).toBe(await tokenColor(page, '--text-2'));
    expect(await style(fig.locator('[data-v="oob"]'), 'color'), scheme).toBe(accent);
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const bars = fig.locator('.rpi__bars[data-hl="ntk"]');
    const ramp = fig.locator('.rpi__ramp');
    const methodRow = fig.locator('.rpi__row-read[data-hl="ntk"]');
    const tempRow = fig.locator('.rpi__row-read[data-hl="temp"]');
    // 没点亮时：读数行没有底色，什么都不变淡
    await expect(methodRow, scheme).toHaveCSS('background-color', CLEAR);
    await expect(ramp, scheme).toHaveCSS('opacity', '1');
    // 真的用指针指着柱子（落到透明的矩形上）：柱子保持自己的填充色、不描边（站点规则给的 2.5px 的 stroke-width 还在，但 stroke 是 none），透明的矩形没有边、照样接指针，
    // 这个方法的那一行读数有底色，温度一行没有，斜坡变淡、图例不变淡
    const hit = bars.locator('rect.rpi__hit');
    await hit.scrollIntoViewIfNeeded();
    await point(hit, mobile);
    await expect(bars, scheme).toHaveAttribute('data-hl-on', '');
    await expect(bars.locator('rect.rpi__bar').first(), scheme).toHaveCSS('stroke', 'none');
    await expect(out, scheme).toHaveCSS('stroke', 'none');
    expect(await style(bar, 'fill'), scheme).toBe(accent);
    expect(await style(out, 'fill'), scheme).toBe(warn);
    await expect(hit, scheme).toHaveCSS('stroke', 'none');
    await expect(hit, scheme).toHaveCSS('fill', CLEAR);
    await expect(hit, scheme).toHaveCSS('pointer-events', 'all');
    await expect(methodRow, scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(tempRow, scheme).toHaveCSS('background-color', CLEAR);
    await expect(ramp, scheme).toHaveCSS('opacity', '0.25');
    await expect(fig.locator('.rpi__key'), scheme).toHaveCSS('opacity', '1');
    // 指着斜坡的一条虚线：两条虚线变成 2.5px 的 --link-hl 实线，透明的粗线 12px 宽、只在描边上接指针，柱子变淡
    await pointAtBound(page, ramp.locator('line.rpi__hitline').first(), mobile);
    await expect(ramp, scheme).toHaveAttribute('data-hl-on', '');
    for (const b of await ramp.locator('line.rpi__bound').all()) {
      await expect(b, scheme).toHaveCSS('stroke', hl);
      await expect(b, scheme).toHaveCSS('stroke-width', '2.5px');
      await expect(b, scheme).toHaveCSS('stroke-dasharray', 'none');
    }
    const hitline = ramp.locator('line.rpi__hitline').first();
    await expect(hitline, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hitline, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hitline, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(bars, scheme).toHaveCSS('opacity', '0.25');
    await expect(fig.locator('.rpi__key'), scheme).toHaveCSS('opacity', '0.25');
    await expect(methodRow, scheme).toHaveCSS('background-color', CLEAR);
    // 指着温度那一行：图例也变淡
    await point(tempRow, mobile);
    await expect(tempRow, scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(fig.locator('.rpi__key'), scheme).toHaveCSS('opacity', '0.25');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.rpi svg').evaluate((svg: SVGSVGElement) => {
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

test('the figure fits, the two bounds sit at pairs 20.94 and 45.03 with their names, and the labels stay on the board for every method and s', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  // β 那条在左（r = 32，第 20.94 对），α 那条在右（r = 1，第 45.03 对）
  await expect(fig.locator('text.rpi__blabel')).toHaveText(['r = β = 32', 'r = α = 1']);
  expect(await fig.locator('line.rpi__bound').evaluateAll((els) => els.map((el) => el.getAttribute('x1')))).toEqual(['157.51', '282.74']);
  await expect(fig.locator('text.rpi__rowname')).toHaveText(['第 i 对', 'rᵢ']);
  await expect(fig.locator('text.rpi__tick')).toHaveText(['0', '652', '16', '65.2', '32', '6.52', '48', '0.652', '63', '0.0753']);
  for (let m = 0; m < 3; m++) {
    await methodTo(fig, m);
    for (let s = 0; s < 5; s++) {
      await scaleTo(fig, s);
      await expect(fig.locator('.rpi')).toHaveAttribute('data-s', String(2 ** (s + 1)));
      expect(await stray(fig), `method ${m} s ${2 ** (s + 1)}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('rope lists it as related both ways, and it is the page after rope in the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toContain('rope');
  await page.goto('position-encoding/rope/');
  await expect(page.locator('#related a[href$="position-encoding/rope-interpolation/"]')).toHaveCount(1);
  await page.goto('position-encoding/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.indexOf('rope-interpolation')).toBe(ids.indexOf('rope') + 1);
  await expect(page.locator('article[data-topic="rope-interpolation"]')).toContainText('6 道面试题 · 含手撕');
});
