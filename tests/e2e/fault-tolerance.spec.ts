import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/fault-tolerance/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「大规模训练的容错：checkpoint 间隔、异步保存、弹性与掉队者」那一页';
const SLIDERS = ['卡数 N', '单卡故障间隔 M₁', '保存时间 δ', '重启时间 R'] as const;
const KEYS = ['sync', 'async', 'mem'] as const;
const PAIRS = ['sync', 'async', 'mem', 'best', 'young', 'wall'] as const;
const WINDOW = ['2607.04749', '2609.18178', '2610.07593', '10.1145/3789240.3829152', '10.1145/3832783.3834462'] as const;
const LINES = {
  sync: 'wait = math.expm1((tau + stall) / mtbf)',
  mem: 'down = math.exp(restart / mtbf)',
  async: 'if tau < write:',
} as const;
const NB = '\u00a0';
const READS = ['mtbf', 'syncYoung', 'syncFirst', 'syncBest', 'syncLost', 'asyncYoung', 'asyncFirst', 'asyncBest', 'asyncLost', 'memYoung', 'memFirst', 'memBest', 'memLost'] as const;
// 几个设定的读数（和 tests/unit/ckpt-interval.test.tsx 的 TABLE 里那几行一样）：卡数、单卡的故障间隔、保存时间、重启时间各是第几档
const ROWS: Record<string, string> = {
  '2 0 1 1': '10,000 30,000 1 10/3.00 小时/19.0 分钟/16.1%/18.3 分钟/15.0%/6.00 分钟/8.89%/5.93 分钟/8.52%/6.00 分钟/3.89%/5.93 分钟/3.83%/false',
  '0 0 0 0': '1,000 30,000 0.5 5/30.0 小时/42.4 分钟/2.63%/42.1 分钟/2.61%/19.0 分钟/1.33%/18.9 分钟/1.32%/19.0 分钟/1.11%/18.9 分钟/1.11%/false',
  '0 2 0 0': '1,000 100,000 0.5 5/100 小时/77.5 分钟/1.37%/77.1 分钟/1.37%/34.6 分钟/0.661%/34.6 分钟/0.659%/34.6 分钟/0.594%/34.6 分钟/0.593%/false',
  '4 0 3 1': '100,000 30,000 5 10/18.0 分钟/13.4 分钟/130%/10.3 分钟/75.5%/1.90 分钟/66.1%/5.00 分钟/51.3%/1.90 分钟/16.1%/1.83 分钟/15.0%/true',
  '4 1 1 1': '100,000 50,000 1 10/30.0 分钟/7.75 分钟/59.2%/7.09 分钟/45.3%/2.45 分钟/41.5%/2.38 分钟/34.0%/2.45 分钟/11.5%/2.38 分钟/11.0%/false',
  '4 2 3 2': '100,000 100,000 5 20/1.00 小时/24.5 分钟/74.2%/21.3 分钟/53.8%/3.46 分钟/39.1%/5.00 分钟/32.7%/3.46 分钟/7.44%/3.40 分钟/7.22%/true',
};

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
/** 读数的字（不换行的空格换成普通空格再比；\u00a0 本身在第一个 test 里逐字核对） */
const reads = async (fig: Locator) => (await Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()))).map((s) => s!.replaceAll(NB, ' '));
/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);

/** 四个滑块各拖到第几档（先到最左边，再往右走） */
async function set(fig: Locator, at: readonly number[]) {
  for (const [i, name] of SLIDERS.entries()) {
    await slider(fig, name).press('Home');
    for (let k = 0; k < at[i]; k++) await slider(fig, name).press('ArrowRight');
  }
}

/** 四个取值都在自己的格子里、只占一行（「100,000 小时」最宽） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(4);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

test('every slider track is wider than 100px, every name and value fits, each slider moves its own input, and six settings give the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.ckx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  const at = async (key: string) => {
    const [head, ...vals] = ROWS[key].split('/');
    const [n, m1, d, r] = head.split(' ');
    const bound = vals.pop()!;
    await expect(slider(fig, '卡数 N'), key).toHaveAttribute('aria-valuetext', n);
    await expect(slider(fig, '单卡故障间隔 M₁'), key).toHaveAttribute('aria-valuetext', `${m1}${NB}小时`);
    await expect(slider(fig, '保存时间 δ'), key).toHaveAttribute('aria-valuetext', `${d}${NB}分钟`);
    await expect(slider(fig, '重启时间 R'), key).toHaveAttribute('aria-valuetext', `${r}${NB}分钟`);
    await expect(box, key).toHaveAttribute('data-n', n.replaceAll(',', ''));
    await expect(box, key).toHaveAttribute('data-m1', m1.replaceAll(',', ''));
    await expect(box, key).toHaveAttribute('data-delta', d);
    await expect(box, key).toHaveAttribute('data-restart', r);
    await expect(box, key).toHaveAttribute('data-bound', bound);
    expect(await reads(fig), key).toEqual(vals);
    await expect(fig.locator('text.ckx__title'), key).toHaveText(`整个任务平均 ${vals[0]} 出一次故障：丢掉的墙钟时间（对数刻度）`);
    // 异步保存的最低点被写一次的时间顶住时，读数和读屏说明换一种说法，Young 的三角不画
    await expect(fig.locator('.ckx__row-read[data-hl="async"]'), key).toContainText(bound === 'true' ? 'τ 不能比写一次短，最低点顶在' : '曲线的最低点');
    await expect(fig.locator('.ckx__mk--async polygon.ckx__tri'), key).toHaveCount(bound === 'true' ? 0 : 1);
    await expect(fig.locator('svg[role="img"]'), key).toHaveAttribute('aria-label', new RegExp(bound === 'true' ? '异步保存被写一次的时间顶在' : '异步保存的最低点在'));
    await inside(fig, key);
  };
  // 初值：1 万张卡、每张卡 30,000 小时、保存 1 分钟、重启 10 分钟
  await at('2 0 1 1');
  // toHaveText 会把不换行的空格折成普通的空格，读数行和读屏说明里的 \u00a0 逐字核对
  expect(await fig.locator('.ckx__row-read').evaluateAll((els) => els.map((e) => e.textContent))).toEqual([
    `10,000${NB}张卡、每张卡平均 30,000${NB}小时出一次故障：整个任务平均 3.00${NB}小时 出一次`,
    `同步保存（每次停 1${NB}分钟，从存储重启 10${NB}分钟）：Young 的 τ* 19.0${NB}分钟，一阶估的损失 16.1%；曲线的最低点 18.3${NB}分钟，损失 15.0%`,
    `异步保存（每次停 0.1${NB}分钟，后台写 1${NB}分钟，从存储重启 10${NB}分钟）：Young 的 τ* 6.00${NB}分钟，一阶估的损失 8.89%；曲线的最低点 5.93${NB}分钟，损失 8.52%`,
    `内存副本（每次停 0.1${NB}分钟，从别的节点的内存恢复 1${NB}分钟）：Young 的 τ* 6.00${NB}分钟，一阶估的损失 3.89%；曲线的最低点 5.93${NB}分钟，损失 3.83%`,
  ]);
  await expect(fig.locator('svg[role="img"]')).toHaveAttribute(
    'aria-label',
    `10,000${NB}张卡、每张卡平均 30,000${NB}小时出一次故障，整个任务平均 3.00${NB}小时 出一次；保存 1${NB}分钟、从存储重启 10${NB}分钟时，同步保存的最低点在 18.3${NB}分钟，损失 15.0%；异步保存的最低点在 5.93${NB}分钟，损失 8.52%；内存副本的最低点在 5.93${NB}分钟，损失 3.83%`,
  );
  // 每个滑块只动自己的输入：从初值起各拖一档
  await slider(fig, '卡数 N').press('ArrowRight');
  await expect(box).toHaveAttribute('data-n', '30000');
  await expect(box).toHaveAttribute('data-m1', '30000');
  await slider(fig, '卡数 N').press('ArrowLeft');
  await slider(fig, '单卡故障间隔 M₁').press('ArrowRight');
  await expect(box).toHaveAttribute('data-n', '10000');
  await expect(box).toHaveAttribute('data-m1', '50000');
  await slider(fig, '单卡故障间隔 M₁').press('ArrowLeft');
  await slider(fig, '保存时间 δ').press('ArrowRight');
  await expect(box).toHaveAttribute('data-delta', '2');
  await expect(box).toHaveAttribute('data-restart', '10');
  await slider(fig, '保存时间 δ').press('ArrowLeft');
  await slider(fig, '重启时间 R').press('ArrowRight');
  await expect(box).toHaveAttribute('data-delta', '1');
  await expect(box).toHaveAttribute('data-restart', '20');
  for (const key of ['0 0 0 0', '0 2 0 0', '4 1 1 1', '4 0 3 1', '4 2 3 2']) {
    await set(fig, key.split(' ').map(Number));
    await at(key);
  }
  // 被顶住时读屏说明的那一段，逐字
  await expect(fig.locator('svg[role="img"]')).toHaveAttribute('aria-label', new RegExp(`异步保存被写一次的时间顶在 5.00${NB}分钟，损失 32.7%`));
  expect(errors).toEqual([]);
});

/**
 * 指着一条线、一个圆或一个三角：线按坐标点在离 x 最近的那个点上，圆点在圆心，三角点在重心。切开的圆点在原来的圆心再往远离弦的一边走半个半径处：
 * 390 宽、触屏点按时 Chromium 会把落点挪向旁边的形状，离弦 1.7 px 以内点内存副本那一块亮的是异步保存（2.0 px 起亮内存副本），圆心离弦只有 0.94 px
 */
async function pointAt(page: Page, el: Locator, x: number, want: string, mobile: boolean) {
  await el.evaluate((e) => e.scrollIntoView({ block: 'center' }));
  const xy = await el.evaluate((e, x0) => {
    const m = (e as SVGGraphicsElement).getScreenCTM()!;
    let p: { x: number; y: number };
    if (e instanceof SVGPolylineElement) {
      const pts = [...Array(e.points.numberOfItems).keys()].map((i) => e.points.getItem(i));
      p = pts.reduce((a, b) => (Math.abs(b.x - x0) < Math.abs(a.x - x0) ? b : a));
    } else if (e instanceof SVGCircleElement) p = { x: e.cx.baseVal.value, y: e.cy.baseVal.value };
    else if (e instanceof SVGPathElement) {
      // 切开的圆是 M 弦的一端 A r r 0 1 1 弦的另一端 Z：圆心在弦的中点往大弧那边 √(r² − (弦长/2)²) 处，再往前走 r/2
      const [x1, y1, r, , , , , x2, y2] = e.getAttribute('d')!.replace(/[MAZ]/g, ' ').trim().split(/\s+/).map(Number);
      const [vx, vy] = [x2 - x1, y2 - y1];
      const l = Math.hypot(vx, vy);
      const h = Math.sqrt(r * r - (l / 2) ** 2) + r / 2;
      p = { x: (x1 + x2) / 2 + (h * vy) / l, y: (y1 + y2) / 2 - (h * vx) / l };
    } else {
      const pts = [...Array((e as SVGPolygonElement).points.numberOfItems).keys()].map((i) => (e as SVGPolygonElement).points.getItem(i));
      p = { x: pts.reduce((s, q) => s + q.x, 0) / pts.length, y: pts.reduce((s, q) => s + q.y, 0) / pts.length };
    }
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  }, x);
  // 指针落在这一组自己的形状上（线是剪开的带子，记号是它自己的填充）
  const hit = await page.evaluate(({ x, y }) => {
    const e = document.elementFromPoint(x, y);
    return `${e?.getAttribute('class')} ${e?.closest('[data-hl]')?.getAttribute('data-hl')}`;
  }, xy);
  expect(hit, want).toBe(want);
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}
const curveOf = (fig: Locator, key: string) => fig.locator(`.ckx__set--${key} polyline.ckx__curve`);
const dotOf = (fig: Locator, key: string) => fig.locator(`.ckx__mk--${key} .ckx__dot`);
const triOf = (fig: Locator, key: string) => fig.locator(`.ckx__mk--${key} polygon.ckx__tri`);
/** 默认时三条线在 τ = 1 分钟（x = 129）处隔得最开，也离圆和三角远 */
const AT_X = 129;

/**
 * 每条线上每隔两个点取一个，指针都落在这条线自己的一组（带子，或它自己的圆和三角）上。不算的点：线的两端（带子的边上）、
 * 离画图区的上沿（y = 24，损失 100%）不到 1 的，和离别的线不到 2 的（带子剪到两条线的中点，那里两条线也看不出分开）。
 * 别的线的圆和三角画在三块带子后面，盖住这条线的一小段时，指针落在那个记号上（看得见的也是它），这样的点每个设定上不超过 2 个
 */
async function everyPointHitsItsOwn(page: Page, fig: Locator, at: string) {
  await fig.locator('.ckx svg').evaluate((e) => e.scrollIntoView({ block: 'center' }));
  const ys = await fig.locator('polyline.ckx__curve').evaluateAll((els) =>
    els.slice(0, 3).map((e) => Object.fromEntries([...Array((e as SVGPolylineElement).points.numberOfItems).keys()].map((i) => {
      const p = (e as SVGPolylineElement).points.getItem(i);
      return [p.x, p.y];
    }))),
  );
  let checked = 0;
  let covered = 0;
  for (const [ki, key] of KEYS.entries()) {
    const others = ys.filter((_, j) => j !== ki);
    const { bad, n, under } = await curveOf(fig, key).evaluate((e, [k, others]) => {
      const pl = e as SVGPolylineElement;
      const m = pl.getScreenCTM()!;
      const out: string[] = [];
      let n = 0;
      let under = 0;
      for (let i = 3; i < pl.points.numberOfItems - 1; i += 3) {
        const p = pl.points.getItem(i);
        if (p.y < 25 || others.some((o) => o[p.x] !== undefined && Math.abs(o[p.x] - p.y) < 2)) continue;
        n++;
        const x = m.a * p.x + m.c * p.y + m.e;
        const y = m.b * p.x + m.d * p.y + m.f;
        const el = document.elementFromPoint(x, y);
        const hit = el?.closest('[data-hl]')?.getAttribute('data-hl');
        if (hit !== k && el?.closest('.ckx__mk') && el.matches('.ckx__dot, .ckx__tri')) under++;
        else if (hit !== k) out.push(`${i} (${p.x}, ${p.y}) → ${hit}`);
      }
      return { bad: out, n, under };
    }, [key, others] as const);
    expect(bad, `${at} ${key}`).toEqual([]);
    checked += n;
    covered += under;
  }
  expect(covered, at).toBeLessThanOrEqual(2);
  // 每个设定上查过的点不少（三条线一共 161 个采样点的三分之一左右）
  expect(checked, at).toBeGreaterThan(60);
}

test('each readout row lights its curve, its markers and its code lines, and pointing at a curve, a dot or a triangle lights the row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂两组（线和热区、线上的记号）、一行读数；在解法里 sync、mem 各挂一行，async 两行
  for (const key of KEYS) {
    const fig = await open(page);
    const row = fig.locator(`.ckx__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    await expect(fig.locator(`.ckx__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator(`.ckx__mk--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(3);
    const n = key === 'async' ? 2 : 1;
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3 + n);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toHaveCount(n);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`).first(), key).toContainText(LINES[key]);
    if (key === 'async') await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`).nth(1)).toContainText('return max((lo + hi) / 2 * mtbf, write)');
    // 图例的三条线变淡（自己那一对除外），竖虚线和它的图例跟着 async，圆和三角的图例不变淡
    for (const p of PAIRS) {
      const on = p === key || p === 'best' || p === 'young' || (p === 'wall' && key === 'async');
      await expect(fig.locator(`.ckx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', on ? '1' : '0.25');
    }
    await expect(fig.locator('line.ckx__wall--plot'), key).toHaveCSS('opacity', key === 'async' ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = fig.locator('.ckx__row-read[data-hl-on]');
  // 默认的设定：每条线上的点都落在自己的一组上
  await everyPointHitsItsOwn(page, fig, 'default');
  // 相邻两次指的 key 都不一样（触屏上再点一次同一个 key 会取消）
  const seq = [
    ['sync', curveOf(fig, 'sync'), 'ckx__hitband sync'],
    ['async', curveOf(fig, 'async'), 'ckx__hitband async'],
    ['mem', curveOf(fig, 'mem'), 'ckx__hitband mem'],
    ['sync', dotOf(fig, 'sync'), 'ckx__dot ckx__fill--sync sync'],
    ['mem', triOf(fig, 'mem'), 'ckx__tri ckx__fill--mem mem'],
    ['async', dotOf(fig, 'async'), 'ckx__dot ckx__fill--async async'],
    ['sync', triOf(fig, 'sync'), 'ckx__tri ckx__fill--sync sync'],
    ['mem', dotOf(fig, 'mem'), 'ckx__dot ckx__fill--mem mem'],
    ['async', triOf(fig, 'async'), 'ckx__tri ckx__fill--async async'],
  ] as const;
  for (const [key, el, want] of seq) {
    await pointAt(page, el, AT_X, want, mobile);
    await expect(lit, want).toHaveAttribute('data-hl', key);
    await expect(lit, want).toHaveCount(1);
  }
  if (mobile) {
    // 再点一次同一组就取消
    await pointAt(page, triOf(fig, 'async'), AT_X, 'ckx__tri ckx__fill--async async', mobile);
    await expect(lit).toHaveCount(0);
    await expect(fig.locator('[data-hl-on]')).toHaveCount(0);
  }
  // 卡数、保存时间拉到最大（异步保存顶在竖虚线上）和四个角，每条线上的点也都落在自己的一组上
  for (const at of [[4, 0, 3, 1], [0, 0, 0, 0], [4, 2, 3, 2], [0, 2, 0, 2], [4, 0, 0, 0]]) {
    await set(fig, at);
    await everyPointHitsItsOwn(page, fig, at.join(' '));
  }
  // 两个圆叠在一起时（1,000 张卡、100,000 小时、保存 0.5 分钟、重启 5 分钟）各画中垂线自己那一边，指着各自看得见的那一块亮的是各自那一组
  await set(fig, [0, 2, 0, 0]);
  for (const key of ['mem', 'async'] as const) {
    await expect(dotOf(fig, key), key).toHaveJSProperty('tagName', 'path');
    await pointAt(page, dotOf(fig, key), AT_X, `ckx__dot ckx__fill--${key} ${key}`, mobile);
    await expect(lit, key).toHaveAttribute('data-hl', key);
    await expect(lit, key).toHaveCount(1);
  }
  // 代码的一行也点亮图里的那一组
  await point(page.locator(`${CODE} .ac__ln[data-hl="mem"] span`).first(), mobile);
  await expect(fig.locator('.ckx__set--mem')).toHaveAttribute('data-hl-on', '');
  await expect(fig.locator('.ckx__mk--mem')).toHaveAttribute('data-hl-on', '');
  // 框、网格、竖虚线、看得见的线、图例和字都不接指针；热区接全部，圆和三角只接填充
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.ckx__frame', 'line.ckx__grid', 'line.ckx__wall--plot', 'polyline.ckx__curve', 'line.ckx__swatch', 'circle.ckx__swatch', 'polygon.ckx__swatch', 'line.ckx__wall.ckx__swatch', 'text.ckx__name', 'text.ckx__title', 'text.ckx__tick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  expect(await pe(fig.locator('polygon.ckx__hitband').first())).toBe('all');
  for (const sel of ['.ckx__mk circle.ckx__dot', '.ckx__mk path.ckx__dot', '.ckx__mk polygon.ckx__tri']) expect(await pe(fig.locator(sel).first()), sel).toBe('fill');
});

test('the code is the main region of the solution, the page has five questions and no 手撕 question, and every number in the answers, the prose and the callout is there', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/fault_tolerance.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def job_mtbf(m1, n):');
  for (const t of ['def young_interval(delta, mtbf):', 'def waste_first_order(tau, delta, mtbf, restart=0):', 'def lost_share(tau, mtbf, stall, restart=0, write=0):', 'def best_interval(mtbf, stall, write=0):', 'if mid + math.log1p(-mid) + x > 0:', 'def save_state(model, optimizer, scheduler, step, data_pos):', "'rng': torch.get_rng_state()", 'state = torch.load(io.BytesIO(blob), weights_only=True)', "torch.set_rng_state(state['rng'])"])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['async', 'sync', 'mem', 'async']);
  for (const t of ['def figure_readouts', 'def _js', 'def _pos', 'def make_run', 'def train', 'DATA_X', 'def figure_save']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 0]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  expect(await page.locator('#interview .qi').evaluateAll((els) => els.map((el) => el.getAttribute('data-qid')))).toEqual(['fault-young', 'fault-calc', 'fault-ckpt', 'fault-compare', 'fault-100k']);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="fault-${id}"]`);
  const has = async (loc: Locator, texts: readonly string[], maths: readonly string[]) => {
    for (const s of texts) await expect(loc, s).toContainText(s);
    for (const s of maths) await tex(loc, s);
  };
  const item = (id: string, head: string) => q(id).locator('.answer__body li').filter({ hasText: head });
  await has(item('young', '记账。'), ['（本页推的一阶近似）'], ['\\phi(\\tau) = \\delta/\\tau + \\tau/(2M) + R/M', '(\\tau/2 + R)/M']);
  await has(item('young', '最小。'), ['前两项合起来 10.54%（本页算的）'], ['\\tau^* = \\sqrt{2\\delta M}', '\\phi(\\tau^*) = \\sqrt{2\\delta/M} + R/M', '\\tau^* = \\sqrt{360} = 18.97']);
  await has(item('young', '谁写的。'), ['Young 1974 和 Daly 2006 的原文本页没有读到，只看了元数据。', '2410.18124 v1 §1 把 Young 的结果写成', '1302.3752 v2 §1 把含保存的周期写成', '把', '归给 Daly'], ['T_c = \\sqrt{2T_fT_s}', 'T_{\\text{opt}} = \\sqrt{2\\mu C} + C', '\\sqrt{2(\\mu + R)C} + C']);
  await has(item('young', '精确的模型。'), ['1302.3752 v2 §3', '那篇说这是精确值，Daly 2006 的式 (20) 是同一个式子', '（本页推的，见「推导」一节）'], ['Me^{R/M}(e^{(\\tau+\\delta)/M} - 1)', 'e^{(\\tau+\\delta)/M}(1 - \\tau/M) = 1']);
  await has(item('young', '比一阶短。'), ['18.31 分钟，丢 10.17%；在 Young 的 18.97 分钟上丢 10.18%', '（本页的测试核对）'], ['-u - \\ln(1 - u) = \\delta/M', 'u^2/2 + u^3/3 + \\dots']);
  await has(item('young', '什么时候不准。'), ['每张卡 50,000 小时时', '保存停 1 分钟、重启 10 分钟', '一阶估丢 25.8% + 33.3% = 59.2%，精确的最低点是 7.09 分钟、丢 45.3%（本页算的）', '每张卡 30,000 小时、保存 5 分钟时是 130%，精确的是 75.5%'], ['M = 30', '\\tau^* = 7.75']);
  await has(item('young', '追问：'), ['间隔只降到原来的 1/10，前两项升到原来的 10 倍'], ['\\delta/(2M)', '\\tau^{*2} = 2\\delta M']);
  await has(item('calc', '任务的 MTBF。'), ['约 3.05 小时（本页的模型）', '54 天（77,760 分钟）里有 419 次意外中断（2407.21783 v3 §3.3.4），平均 185.6 分钟一次', '§3.3.1 说最多用到 16K 张 H100', '每张卡约 50,677 小时（本页算的）'], ['M = M_1/N = 50000\\times60/16384 = 183.1']);
  await has(item('calc', 'Young 的间隔。'), ['各 5.23%，合起来 10.45%', '；一共 15.9%', '最低点 18.48 分钟，丢 14.87%'], ['\\tau^* = \\sqrt{2\\times1\\times183.1} = 19.14', 'R/M = 10/183.1 = 5.46\\%']);
  await has(item('calc', '停顿降到 0.1 分钟。'), ['前两项合起来 3.30%', '还是 5.46%，一共 8.77%（精确的最低点 5.99 分钟、丢 8.41%）'], ['\\tau^* = \\sqrt{2\\times0.1\\times183.1} = 6.05', '1/\\sqrt{10}']);
  await has(item('calc', '10 万张卡。'), ['一阶估 25.8% + 33.3% = 59.2%，精确的最低点 7.09 分钟、丢 45.3%（本页算的）', '每 18 分钟坏一次，相当于每张卡约 30,000 小时（本页算的）'], ['M = 50000\\times60/100000 = 30', '\\tau^* = \\sqrt{60} = 7.75']);
  await has(item('ckpt', '模型和优化器。'), ['每个参数一共 16 字节（见「ZeRO-1/2/3 与 FSDP」那一页）'], []);
  await has(item('ckpt', '学习率调度。'), ['LRScheduler.state_dict', 'param_groups', '每 3 步减半的 StepLR', '10 步以后的学习率都是 0.0025，不是 0.00125'], []);
  await has(item('ckpt', '随机数状态。'), ["2.12.0 是 'cuda'，2.15.0 是 None（取当前的加速器）", 'torch.cuda.get_rng_state_all'], []);
  await has(item('ckpt', '数据读到哪里、第几步。'), ['DataLoader、RandomSampler、DistributedSampler 都没有 state_dict', 'PaLM（2204.02311 v5 §5）', '（见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页）'], []);
  await has(item('ckpt', '逐位一样。'), ['一口气训 10 步，和训 5 步、存、读进另一个 seed 建的对象、再训 5 步', '（v5 §5）'], []);
  await has(item('ckpt', '换卡数、换并行方式。'), ['get_state_dict', 'ByteCheckpoint（2407.20143 v4）', '平均降到原来的 1/54.20，保存、读取的时间最多降到原来的 1/9.96、1/8.80', '表 4 里 128 张卡用 FSDP 微调 4B 的 vDiT 那一行', 'v1 的摘要说保存、读取的开销最多降到原来的 1/529.22 和 1/3.51'], []);
  const cmp = q('compare');
  await expect(cmp.locator('.qi__fig')).toHaveCount(1);
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await has(item('compare', '异步保存。'), ['2402.15627 v1 §4.4', '这一段只要几秒', 'HDFS', '（默认是 CPU 内存）', '标着 experimental', '有进程组时还要有 CPU 的后端（gloo）'], []);
  await has(item('compare', '内存副本。'), ['（本页的图里取 1 分钟，示意）'], []);
  await has(item('compare', '最低点。'), ['（本页推的）'], ['\\tau^* = \\sqrt{2\\times\\text{停顿}\\times M}']);
  await has(
    item('compare', '在图上看。'),
    [
      '图是示意',
      '默认 1 万张卡、每张卡 30,000 小时、保存 1 分钟、从存储重启 10 分钟，整个任务平均 3.00 小时出一次故障',
      '同步保存的最低点 18.3 分钟、丢 15.0%',
      '异步保存（停 0.1 分钟、后台写 1 分钟）的最低点 5.93 分钟、丢 8.52%',
      '内存副本（停 0.1 分钟、重启 1 分钟）的最低点也是 5.93 分钟，丢 3.83%',
      '同步保存的最低点 10.3 分钟、丢 75.5%（一阶估是 130%）',
      '异步保存不受限的最低点 1.83 分钟比写一次的 5 分钟短，顶在 5.00 分钟，丢 51.3%',
      '内存副本 1.83 分钟、丢 15.0%',
    ],
    ['M = 18.0'],
  );
  await has(item('compare', '追问：'), ['2026 年的 2609.18178（2 位作者，只看了摘要）', '1.216B 参数', '最多多出 656.7%，占 32.5 GiB 主机内存，每小时往存储写 3.39 TB', '16 张 RTX 5880', 'Mistral-7B', '冷启动的 1.197 倍', 'NVRx', '1.194 倍（checkpoint 是 5 步以前的），18 步以前时是 1.698 倍'], []);
  await has(item('100k', '坏得更勤。'), ['同步恢复最多要 10 分钟，只剩 8 分钟训练，有效训练时间是 8/18 = 44%', 'SPARe（2603.00357 v3）', '最多 60 万张卡时', '少 40% 到 50%'], ['\\sqrt{10}']);
  await has(item('100k', '换掉容错的单位。'), ['FT-HSDP（2602.00277 v1）', 'FTAR', '98K 张 H100 上（12 份副本、每份 8,192 张卡、分在 4 栋楼）', '一共停了约 3 分钟，其中 60 秒是检测故障的超时', '这是分析，不是长时间跑出来的数', '256 张卡上训 3B 激活参数的 MoE'], ['(8 + 7\\times11/12)/18 = 80\\%']);
  await has(item('100k', '弹性。'), ['（默认 1:1）', '--max-restarts（默认 0）', '所有还活着的 worker 都被马上杀掉', 'WORLD_SIZE', '重启是整组重来'], []);
  await has(item('100k', '掉队者。'), ['2407.21783 v3 §3.3.4 说一个掉队者就能拖慢几千张卡', '约 0.5% 的机器明显慢', '慢约 10% 的几台机器', 'MFU 提高了约 0.7%', 'NCCL 默认 10 分钟超时（别的后端 30 分钟）', 'Kubernetes'], []);
  await has(item('100k', '指标。'), ['Llama 3 的训练在 90% 以上', '2402.15627 v1 §6.3', 'ByteCheckpoint（2407.20143 v4 §1）叫它 ETTR', '（本页的读法）'], []);
  await has(item('100k', '别的指标呢？'), ['（doi 10.1145/3832783.3834462，11 位作者，只看了摘要）', 'ETPR', '三个月里的几千个训练任务', '同年 SIGCOMM 的一篇（doi 10.1145/3789240.3829152，41 位作者，只看了摘要）', '降到原来的 1/11'], ['O(N)']);
  await has(item('100k', '不停下来？'), ['2026 年的 2607.04749（6 位作者，只看了摘要）', 'Megatron-LM', '1/6.37 到 1/2.33', '同年的 2610.07593（12 位作者，只看了摘要）：v2 的摘要说', '最多 64 张 H100', '最多少用 50% 的卡', '基线的 90% 以上'], []);
  // 每个追问里报告论文的每一句都带「摘要说」
  for (const id of ['compare', '100k']) {
    for (const li of await q(id).locator('.answer__body li').filter({ hasText: '只看了摘要' }).all()) {
      const t = (await li.textContent())!.replace(/^追问：[^？]*？/, '');
      for (const s of t.split('。').filter((x) => x.trim())) expect(s, s).toContain('摘要说');
    }
  }
  const article = page.locator('.prose');
  await has(
    article,
    [
      '466 次中断，47 次是计划内的维护，419 次是意外的，约 78% 归到确认的或怀疑的硬件问题，GPU 的问题占 58.7%',
      '只有三次需要大量的人工介入',
      '有效训练时间在 90% 以上',
      '出了 loss spike 怎样回滚、跳数据，见「训练稳定性：loss spike、z-loss 与输出 logit 发散」那一页。',
      '要看 all-reduce 怎样同步梯度，见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。',
      'RL 训练里只恢复出故障的那个角色，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。',
      '异步保存只停 0.1 分钟',
      '默认 1 万张卡、每张卡 30,000 小时、保存 1 分钟、从存储重启 10 分钟，整个任务平均 3.00 小时出一次故障，同步保存的最低点 18.3 分钟、丢 15.0%，异步保存 5.93 分钟、丢 8.52%，内存副本 5.93 分钟、丢 3.83%',
      '卡数拉到 10 万、保存拉到 5 分钟时，异步保存的最低点顶在竖虚线上',
      '图是示意',
      '内存副本假设也停 0.1 分钟，从别的节点的内存恢复只要 1 分钟',
      '（本页的模型）',
      '本页的测试按指数分布抽故障时刻模拟了三组设定',
      '最低点是 18.31 分钟，Young 的是 18.97 分钟',
      '（每组 10 万段）',
      '和每十倍 2,000 个点的暴力搜索一样',
      'R 取 0、5、20 分钟时不动',
      '在 180 种设定上的读数逐个一样，读数离四舍五入的中点都在最后一位的 0.001 以外',
      '只用标准库的 decimal、io、math、numbers',
    ],
    [
      'M = \\frac{M_1}{N}',
      '\\phi(\\tau) &\\approx \\frac{\\delta}{\\tau} + \\frac{\\tau}{2M} + \\frac{R}{M}',
      '\\mathbb{E}_x &= M\\big(e^{x/M} - 1\\big)',
      'Me^{R/M}(e^{(\\tau+\\delta)/M} - 1)',
      'e^{(\\tau+\\delta)/M}\\Big(1 - \\frac{\\tau}{M}\\Big) &= 1',
      '\\frac{u^2}{2} + \\frac{u^3}{3} + \\dots &= \\frac{\\delta}{M}',
      '\\max(\\tau_{\\text{opt}}, w)',
      '-u - \\ln(1 - u) = \\delta/M',
    ],
  );
  // 「记号」：本页的字母，和另外五页、两篇论文的写法
  const note = page.locator('.prose p').filter({ hasText: '记号。' });
  await expect(note).toHaveCount(1);
  await has(
    note,
    [
      '是整个任务的 MTBF',
      '是异步保存后台写一次的时间',
      '「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的',
      '是一次 all-reduce 里每张卡的缓冲区的字节数',
      '是第一个桶），',
      '个桶就绪的时刻。',
      '「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页的',
      '是为一个 B、一个 W 存的激活，',
      '是 GPipe 论文里的 micro-batch 数。',
      '「ZeRO-1/2/3 与 FSDP」那一页的',
      '是数据并行的卡数，本页的',
      '「参数量与 FLOPs（6ND）」那一页和「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页的',
      '是参数个数。',
    ],
    ['M = M_1/N', 'T_f', 'T_s', '\\mu', 'M_i', 'R_i', 'M_B', 'M_W', '\\mathbb{E}_x'],
  );
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['√(2δM)', '419 次', '44% → 80%']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the curves, the dots and the triangles take their colours, and pointing lights them in --link-hl in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeDasharray' | 'strokeWidth') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const [accent, ok, text, text2, surface, hl] = await Promise.all(['--accent', '--ok', '--text', '--text-2', '--surface', '--link-hl'].map((t) => tokenColor(page, t)));
    // 点亮的描边和每一种填色、线色都不一样（不用 --warn 填色）
    for (const c of [accent, ok, text, text2]) expect(hl, scheme).not.toBe(c);
    const COLOR = { sync: accent, async: ok, mem: text } as const;
    const DASH = { sync: 'none', async: '4px, 3px', mem: 'none' } as const;
    for (const k of KEYS) {
      expect([await style(curveOf(fig, k), 'stroke'), await style(curveOf(fig, k), 'strokeDasharray'), await style(curveOf(fig, k), 'strokeWidth')], `${scheme} ${k}`).toEqual([COLOR[k], DASH[k], '1.5px']);
      expect([await style(dotOf(fig, k), 'fill'), await style(dotOf(fig, k), 'stroke'), await style(dotOf(fig, k), 'strokeWidth')], `${scheme} ${k}`).toEqual([COLOR[k], surface, '0.75px']);
      expect([await style(triOf(fig, k), 'fill'), await style(triOf(fig, k), 'stroke')], `${scheme} ${k}`).toEqual([COLOR[k], surface]);
      const band = fig.locator(`.ckx__set--${k} polygon.ckx__hitband`);
      expect([await style(band, 'fill'), await style(band, 'stroke'), await style(band, 'strokeWidth')], `${scheme} ${k}`).toEqual([CLEAR, 'none', '0px']);
    }
    const wall = fig.locator('line.ckx__wall--plot');
    expect([await style(wall, 'stroke'), await style(wall, 'strokeDasharray')], scheme).toEqual([ok, '2px, 2px']);
    // 图例的线和图里的一样；最低点和三角的图例是灰的；竖虚线的图例是绿色虚线
    const sw = fig.locator('.ckx__key line.ckx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => `${getComputedStyle(el).stroke} ${getComputedStyle(el).strokeDasharray}`)), scheme).toEqual([`${accent} none`, `${ok} 4px, 3px`, `${text} none`, `${ok} 2px, 2px`]);
    expect([await style(fig.locator('.ckx__key circle.ckx__swatch'), 'fill'), await style(fig.locator('.ckx__key polygon.ckx__swatch'), 'fill')], scheme).toEqual([text2, text2]);
    await expect(fig.locator('.ckx__key text')).toHaveText(['同步保存', '异步保存', '内存副本', '曲线的最低点', 'Young 的一阶估计', '异步保存要 τ ≥ δ']);
    const row = (key: string) => fig.locator(`.ckx__row-read[data-hl="${key}"]`);
    for (const k of KEYS) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    await expect(fig.locator('[data-v="syncBest"]'), scheme).toHaveCSS('color', accent);
    // 指着异步保存的线：它变成 2.5px 的 --link-hl，它的圆和三角描 1.5px 的 --link-hl、填色不变，热区仍然透明、描边宽 0
    await pointAt(page, curveOf(fig, 'async'), AT_X, 'ckx__hitband async', mobile);
    await expect(curveOf(fig, 'async'), scheme).toHaveCSS('stroke', hl);
    await expect(curveOf(fig, 'async'), scheme).toHaveCSS('stroke-width', '2.5px');
    for (const el of [dotOf(fig, 'async'), triOf(fig, 'async')]) {
      await expect(el, scheme).toHaveCSS('stroke', hl);
      await expect(el, scheme).toHaveCSS('stroke-width', '1.5px');
      await expect(el, scheme).toHaveCSS('fill', ok);
    }
    const band = fig.locator('.ckx__set--async polygon.ckx__hitband');
    await expect(band, scheme).toHaveCSS('stroke', 'none');
    await expect(band, scheme).toHaveCSS('stroke-width', '0px');
    await expect(band, scheme).toHaveCSS('fill', CLEAR);
    expect(await style(curveOf(fig, 'sync'), 'stroke'), scheme).toBe(accent);
    expect(await style(dotOf(fig, 'sync'), 'stroke'), scheme).toBe(surface);
    await expect(row('async'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(fig.locator('.ckx__set--sync'), scheme).toHaveCSS('opacity', '0.25');
    await expect(wall, scheme).toHaveCSS('opacity', '1');
    // 指着同步保存的圆：线和记号点亮，竖虚线变淡
    await pointAt(page, dotOf(fig, 'sync'), AT_X, 'ckx__dot ckx__fill--sync sync', mobile);
    await expect(curveOf(fig, 'sync'), scheme).toHaveCSS('stroke', hl);
    await expect(dotOf(fig, 'sync'), scheme).toHaveCSS('stroke-width', '1.5px');
    await expect(dotOf(fig, 'sync'), scheme).toHaveCSS('fill', accent);
    await expect(wall, scheme).toHaveCSS('opacity', '0.25');
    // 指着内存副本的三角
    await pointAt(page, triOf(fig, 'mem'), AT_X, 'ckx__tri ckx__fill--mem mem', mobile);
    await expect(triOf(fig, 'mem'), scheme).toHaveCSS('stroke', hl);
    await expect(curveOf(fig, 'mem'), scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(triOf(fig, 'mem'), scheme).toHaveCSS('fill', text);
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.ckx svg').evaluate((svg: SVGSVGElement) => {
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

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.ckx__tick')).toHaveText(['1%', '10%', '100%', '0.1', '1', '10', '100', '1000', 'checkpoint 间隔 τ（分钟，对数刻度）']);
  await expect(fig.locator('.ckx__note')).toContainText('示意：卡数、故障间隔和三种保存方式的时间都是随手取的');
  await expect(fig.locator('.ckx__note')).toContainText('1302.3752 v2 §3');
  await expect(fig.locator('.ckx__note')).toContainText('所以 τ ≥ w（竖虚线）');
  for (const at of [[2, 0, 1, 1], [0, 0, 0, 0], [4, 2, 3, 2], [4, 0, 3, 0], [0, 2, 0, 2]]) {
    await set(fig, at);
    expect(await stray(fig), at.join(' ')).toEqual([]);
  }
  await expectFiguresFit(page);
});

test('the glossary MTBF and ETTR point here, four pages list it as related both ways, two point here, two name its letters, and it is the tenth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['parallelism-planning', 'training-stability', 'collectives-ddp', 'rl-frameworks']);
  // MTBF、ETTR 的详解就是本页
  await expect(page.locator('#gl-mtbf .gl-pop__link')).toHaveCount(0);
  await expect(page.locator('#gl-mtbf .gl-pop__desc')).toHaveText('平均多久出一次故障。N 张卡各自独立、按指数分布出故障时，整个任务的 MTBF 是一张卡的 1/N，卡越多坏得越勤；checkpoint 的间隔按它来定。');
  await expect(page.locator('#gl-ettr .gl-pop__link')).toHaveCount(0);
  await expect(page.locator('#gl-ettr .gl-pop__desc')).toHaveText('一个训练任务真正在做有用训练的时间和它经过的墙钟时间之比，出故障、重启、保存 checkpoint 停下的时间都不算有效。');
  const CASES = [
    ['pretraining/training-stability/', 'stability-handle', `训练中途机器坏了时多久存一次 checkpoint、要存哪些东西才能逐位接上，见${TITLE}。`],
    ['rl-gym/rl-frameworks/', 'rlfw-tradeoffs', `预训练时怎样按故障间隔定 checkpoint 的间隔、怎样只重启坏掉的那一份数据并行副本，见${TITLE}。`],
    ['distributed/collectives-ddp/', null, ''],
    ['distributed/parallelism-planning/', null, ''],
  ] as const;
  for (const [p, qid, text] of CASES) {
    await page.goto(p);
    if (qid) await expect(page.locator(`#interview .qi[data-qid="${qid}"]`).filter({ hasText: text }), p).toHaveCount(1);
    await expect(page.locator('#related a[href$="distributed/fault-tolerance/"]'), p).toHaveCount(1);
  }
  // 本页的「记号」点名的两页，它们的「记号」也说了本页的 M、M_1（collectives-ddp 还说了 R）
  for (const [p, texts, maths] of [
    ['distributed/collectives-ddp/', ['的', '是整个任务平均多久出一次故障，', '是一张卡的，', '是出故障以后重启的时间，和本页的', '不是一回事）。'], ['M_1', 'R_i']],
    ['distributed/pipeline-parallel/', ['的', '是整个任务平均多久出一次故障，', '是一张卡的），'], ['M_1', 'M_B']],
  ] as const) {
    await page.goto(p);
    const note = page.locator('.prose p').filter({ hasText: `${TITLE}的` });
    await expect(note, p).toHaveCount(1);
    for (const t of texts) await expect(note, `${p} ${t}`).toContainText(t);
    for (const s of maths) await tex(note, s);
  }
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 10)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel', 'activation-recompute', 'pipeline-parallel', 'context-parallel', 'expert-parallel', 'fp8-training', 'parallelism-planning', 'fault-tolerance']);
  // 没有手撕题，但正文有「手撕」一节，卡片也写「含手撕」
  await expect(page.locator('article[data-topic="fault-tolerance"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：10 个知识点、6 + 6 + 6 + 5 + 6 + 5 + 5 + 5 + 6 + 5 = 55 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('10 个知识点 · 55 题');
});
