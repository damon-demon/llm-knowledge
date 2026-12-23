import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/expert-parallel/';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const TITLE = '「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页';
const WINDOW = ['2606.04101', '2608.28511', '2609.35481', '2610.00671', '2610.05744', '2610.09372'] as const;
const ANN = 'annotation[encoding="application/x-tex"]';
/** 读数里数和单位之间是不断行的空格，写成 ~ */
const nb = (s: string) => s.replaceAll('~', '\u00a0');
/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator(ANN, { hasText: s }), s).not.toHaveCount(0);

// 图里的路由、份数矩阵、每个 expert 的份数，和 tests/unit/ep-a2a.test.tsx 一样按 EA_LOGITS 手算（e 在 GPU ⌊e/2⌋，t 在 GPU ⌊t/4⌋）
const ROUTE = [[2, 0], [2, 4], [3, 1], [6, 3], [2, 7], [0, 3], [2, 5], [6, 0], [2, 6], [3, 2], [4, 0], [7, 2], [2, 1], [5, 6], [3, 4], [7, 2]];
const SEND = [
  [2, 4, 1, 1],
  [2, 3, 1, 2],
  [1, 4, 1, 2],
  [1, 3, 2, 2],
];
const SEND_T = SEND[0].map((_, j) => SEND.map((r) => r[j]));
const LOADS = [4, 2, 9, 5, 3, 2, 4, 3];
const MATS = ['none', 'none', 'dispatch', 'dispatch', 'combine', 'combine', 'bwd'] as const;
const KEYS = ['route', 'permute', 'dispatch', 'expert', 'combine', 'unpermute', 'bwd'] as const;
type Key = (typeof KEYS)[number];
const TITLES = [
  '① 路由：每个 token 选 2 个 expert',
  '② permute：按目的卡排好',
  '③ dispatch：一次 all-to-all',
  '④ expert 计算：最忙的卡决定这一层多久',
  '⑤ combine：反方向再一次 all-to-all',
  '⑥ unpermute：放回原位，按门权重加起来',
  '⑦ 反向：再两次 all-to-all',
];
const ARIA = [
  nb('16~个 token 各选 2~个 expert，一共 32~份'),
  nb('发给四张卡的份数 GPU~0 2 / 4 / 1 / 1，GPU~1 2 / 3 / 1 / 2，GPU~2 1 / 4 / 1 / 2，GPU~3 1 / 3 / 2 / 2'),
  nb('8~份留在本卡，24~份过网络，共 336~KiB；GPU~1 从别的卡收 11~份'),
  nb('每张卡算 6 / 14 / 5 / 7~份，GPU~1 最忙，是平均的 1.75~倍；容量 4 时超出 6~份'),
  nb('份数矩阵是 dispatch 的转置，GPU~1 往别的卡发 11~份'),
  't0 的门权重 0.731、0.269',
  nb('MoE 层不重算时每层每一步 4~次 all-to-all，过网络 96~份、1,344~KiB'),
];
/** 每一行读数的字（textContent，保留不断行的空格） */
const ROW_TEXT: Record<Key, string> = {
  route: nb('16~个 token 各选 2~个 expert，一共 32~份；8~个 expert 平均各 4~份，4~张卡平均各 8~份'),
  permute: nb('每张卡发给 GPU~0 / 1 / 2 / 3 的份数：GPU~0~2 / 4 / 1 / 1，GPU~1~2 / 3 / 1 / 2，GPU~2~1 / 4 / 1 / 2，GPU~3~1 / 3 / 2 / 2'),
  dispatch: nb('dispatch：对角线上的 8~份留在本卡，24~份过网络，每份 14~KiB（7,168~个 BF16），共 336~KiB；从别的卡收得最多的是 GPU~1，11~份（154~KiB），平均每张卡 6~份'),
  expert: nb('每个 expert 收到 4 / 2 / 9 / 5 / 3 / 2 / 4 / 3~份，每张卡 6 / 14 / 5 / 7~份；GPU~1 要算 14~份，是平均的 1.75~倍；容量因子取 1 时 C = 4，超出的有 6~份'),
  combine: nb('combine：份数矩阵是 dispatch 的转置，往别的卡发得最多的是 GPU~1，11~份；过网络的份数、字节数和 dispatch 一样'),
  unpermute: nb('t0 的门：softmax 以后 e2 0.437、e0 0.161，只留这两个、再除以它们的和，得 0.731、0.269；y0 就是 e2、e0 的输出按这两个权重相加（e2 那份从 GPU~1 回来，e0 那份没离开 GPU~0）'),
  bwd: nb('MoE 层不重算时，训练时每层每一步 4~次 all-to-all，过网络 96~份、1,344~KiB，平均每个 token 84~KiB'),
};
/** 每一步有哪几行读数（从第几步起显示） */
const ROWS: readonly (readonly Key[])[] = [1, 2, 3, 4, 5, 6, 7].map((n) => KEYS.slice(0, n));
/** 每个 key 在解法里的行 */
const LINES: Record<Key, readonly string[]> = {
  route: ["idx = np.argsort(-p, axis=1, kind='stable')[:, :k]"],
  permute: ["o = np.argsort(dst, kind='stable')"],
  dispatch: ['recv = all_to_all(chunks)'],
  expert: ['keep[t, j] = seen[idx[t, j]] < cap', 'ys[es == e] = ffn(experts[g * epg:(g + 1) * epg][e - g * epg], xs[es == e])'],
  combine: ['back = all_to_all(outs)'],
  unpermute: ['o[t, j] = np.concatenate(back[r])', 'y = (gate[..., None] * o).sum(axis=1)'],
  bwd: ['recv = all_to_all(chunks)', 'back = all_to_all(outs)'],
};
/** 每个 key 在图里的那一组（dispatch、combine、bwd 是同一个矩阵，key 跟着步走） */
const GROUP: Record<Key, string> = {
  route: '.eax__route',
  permute: '.eax__perm',
  dispatch: '.eax__mat',
  expert: '.eax__exp',
  combine: '.eax__mat',
  unpermute: '.eax__out',
  bwd: '.eax__mat',
};
const VISIBLE = 'rect.eax__cell, rect.eax__seg, rect.eax__mcell, rect.eax__ocell, rect.eax__bar';

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

/** 按按钮：触屏上点按。Playwright 在触屏项目里的 click 会把鼠标移过去，鼠标可能正好停在带 data-hl 的格子上，触发悬停高亮 */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 走到第 n 步（从 0 起） */
async function stepTo(fig: Locator, n: number, mobile: boolean) {
  const now = Number((await fig.locator('.viz-stepper__count').textContent())!.split(' / ')[0]) - 1;
  const button = fig.getByRole('button', { name: n > now ? '下一步 →' : '← 上一步' });
  for (let i = 0; i < Math.abs(n - now); i++) await press(button, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 7`);
}

/** 指着一个看得见的格子的中心：那里最上面的是同一组里一样大的透明矩形 */
async function pointAt(page: Page, cell: Locator, mobile: boolean) {
  await cell.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const b = (await cell.boundingBox())!;
  const xy = { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('eax__hit');
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.closest('[data-hl]')?.getAttribute('data-hl'), xy)).toBe(await cell.evaluate((el) => el.closest('[data-hl]')!.getAttribute('data-hl')));
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the stepper walks the seven steps with their titles, aria-labels, cells, matrices and readout rows', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.eax');
  const next = fig.getByRole('button', { name: '下一步 →' });
  const prev = fig.getByRole('button', { name: '← 上一步' });
  await expect(prev).toHaveAttribute('aria-disabled', 'true');
  for (let n = 0; n < 7; n++) {
    if (n > 0) await next.click();
    const tag = `step ${n + 1}`;
    await expect(fig.locator('.viz-stepper__count'), tag).toHaveText(`${n + 1} / 7`);
    await expect(fig.locator('.viz-stepper__title'), tag).toHaveText(TITLES[n]);
    await expect(box, tag).toHaveAttribute('data-step', String(n));
    await expect(box, tag).toHaveAttribute('data-mat', MATS[n]);
    await expect(box.locator('svg.viz-svg'), tag).toHaveAttribute('aria-label', `专家并行第 ${n + 1} 步，${TITLES[n]}；${ARIA[n]}`);
    // 每一步画了哪几组：token 的格子一直在，段从 ② 起，矩阵从 ③ 起，柱从 ④ 起，输出从 ⑥ 起；每个格子一个接指针的矩形
    const counts = { cell: 32, seg: n >= 1 ? 16 : 0, mcell: MATS[n] === 'none' ? 0 : 16, bar: n >= 3 ? 8 : 0, ocell: n >= 5 ? 16 : 0 };
    for (const [k, c] of Object.entries(counts)) await expect(box.locator(`rect.eax__${k}`), `${tag} ${k}`).toHaveCount(c);
    await expect(box.locator('rect.eax__hit'), tag).toHaveCount(Object.values(counts).reduce((a, b) => a + b, 0));
    expect(await box.locator('.eax__row').evaluateAll((els) => els.map((e) => [e.getAttribute('data-hl'), e.textContent])), tag).toEqual(ROWS[n].map((k) => [k, ROW_TEXT[k]]));
    // 矩阵：③④ 是 dispatch 的份数，⑤⑥ 是它的转置，⑦ 又是 dispatch 的；行发列收，右边是行的合计、下面是列的合计
    const mat = box.locator('.eax__mat');
    if (MATS[n] === 'none') await expect(mat, tag).toHaveCount(0);
    else {
      const m = MATS[n] === 'combine' ? SEND_T : SEND;
      await expect(mat, tag).toHaveAttribute('data-hl', MATS[n]);
      await expect(mat.locator('text.eax__ctext'), tag).toHaveText(m.flat().map(String));
      const rows = m.map((r) => r.reduce((a, b) => a + b, 0));
      const cols = m[0].map((_, j) => m.reduce((a, r) => a + r[j], 0));
      await expect(box.locator('text.eax__sum'), tag).toHaveText([...rows, ...cols].map(String));
      await expect(box.locator('rect.eax__mcell--local'), tag).toHaveCount(4);
    }
  }
  // 格子里的字：token 选的 expert、每段的份数、每个 expert 的份数和输出
  await expect(box.locator('.eax__route text.eax__ctext')).toHaveText(ROUTE.flat().map((e) => `e${e}`));
  await expect(box.locator('rect.eax__cell--local')).toHaveCount(8);
  await expect(box.locator('.eax__perm text.eax__ctext')).toHaveText(SEND.flat().map(String));
  await expect(box.locator('rect.eax__seg--local')).toHaveCount(4);
  await expect(box.locator('text.eax__count')).toHaveText(LOADS.map(String));
  await expect(box.locator('.eax__out text.eax__ctext')).toHaveText(Array.from({ length: 16 }, (_, t) => `y${t}`));
  expect(await box.locator('text.eax__glabel').evaluateAll((els) => els.map((e) => [e.getAttribute('class'), e.textContent]))).toEqual(
    [6, 14, 5, 7].map((c, g) => [g === 1 ? 'eax__glabel eax__glabel--max' : 'eax__glabel', nb(`GPU ${g} ${c}~份`)]),
  );
  await expect(box.locator('text.eax__title')).toHaveText(['按目的卡排好、要发出去的份（格里是份数）', '收回来、放回原位、按门权重加起来的输出', '反向第一次的份数（和 dispatch 同向）', '每个 expert 收到的份数（虚线是容量 4）']);
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  for (let n = 5; n >= 0; n--) await prev.click();
  await expect(box).toHaveAttribute('data-step', '0');
  await expect(box.locator('.eax__row')).toHaveCount(1);
  expect(errors).toEqual([]);
});

test('every visible cell takes the pointer through a transparent rect of exactly its size in its own group, and nothing visible takes it', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const fig = await open(page);
  for (const n of [3, 5, 6]) {
    await stepTo(fig, n, mobile);
    const svg = fig.locator('.eax svg');
    await svg.evaluate((el) => el.scrollIntoView({ block: 'center' }));
    // 每个看得见的格子的中心和四个角附近，最上面的都是同一组里位置、大小和它一样的透明矩形
    const bad = await svg.evaluate((root, sel) => {
      const out: string[] = [];
      for (const r of root.querySelectorAll<SVGRectElement>(sel)) {
        const b = r.getBoundingClientRect();
        const key = r.closest('[data-hl]')?.getAttribute('data-hl');
        for (const [fx, fy] of [[0.5, 0.5], [0.12, 0.12], [0.88, 0.12], [0.12, 0.88], [0.88, 0.88]]) {
          const el = document.elementFromPoint(b.left + b.width * fx, b.top + b.height * fy);
          const same = el?.getAttribute('class') === 'eax__hit' && el.closest('[data-hl]')?.getAttribute('data-hl') === key && ['x', 'y', 'width', 'height'].every((a) => el.getAttribute(a) === r.getAttribute(a));
          if (!same) out.push(`${r.getAttribute('class')} (${r.getAttribute('x')}, ${r.getAttribute('y')}) at ${fx}, ${fy}: ${el?.getAttribute('class')}`);
        }
      }
      return out;
    }, VISIBLE);
    expect(bad, `step ${n + 1}`).toEqual([]);
  }
  // ⑦ 上什么都画了：看得见的格子、段、柱、线和字都不接指针，接指针的矩形接
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of [
    'rect.eax__cell', 'rect.eax__seg', 'rect.eax__mcell', 'rect.eax__ocell', 'rect.eax__bar', 'rect.eax__sw', 'rect.eax__chip', 'line.eax__cap',
    'text.eax__gpu', 'text.eax__title', 'text.eax__label', 'text.eax__name', 'text.eax__glabel', 'text.eax__tok', 'text.eax__elabel', 'text.eax__ctext', 'text.eax__sum', 'text.eax__count',
  ])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  for (const g of ['.eax__route', '.eax__perm', '.eax__mat', '.eax__exp', '.eax__out']) await expect(fig.locator(`${g} rect.eax__hit`).first(), g).toHaveCSS('pointer-events', 'all');
});

test('pointing at every kind of cell lights its group, its readout row and its code lines, with a 2px --link-hl stroke and clear hit rects, in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'fillOpacity' | 'stroke' | 'strokeWidth' | 'strokeDasharray' | 'opacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const [muted, accent, ok, latent, text2, text, hl] = await Promise.all(['--viz-muted', '--accent', '--ok', '--viz-latent', '--text-2', '--text', '--link-hl'].map((t) => tokenColor(page, t)));
    // 颜色是 expert 所在的卡（矩阵：dispatch 按列、combine 按行）；点亮的描边和四种填色都不一样；GPU 3 的紫按 0.55 填（0.35 时和 GPU 1 的主色太近），别的按 0.35
    const FILL = [muted, accent, ok, latent];
    for (const c of FILL) expect(hl, scheme).not.toBe(c);
    await stepTo(fig, 3, mobile);
    for (const [g, c] of FILL.entries()) {
      const sw = fig.locator(`rect.eax__sw.eax__c${g}`);
      expect([await style(sw, 'fill'), await style(sw, 'fillOpacity')], `${scheme} GPU ${g}`).toEqual([c, g === 3 ? '0.55' : '0.35']);
    }
    const cell = (t: number, slot: number) => fig.locator('.eax__route rect.eax__cell').nth(2 * t + slot);
    // t1 选的 e2（GPU 1）不在本卡；t0 选的 e0 在本卡，虚线框
    expect([await style(cell(1, 0), 'fill'), await style(cell(1, 0), 'stroke'), await style(cell(1, 0), 'strokeDasharray')], scheme).toEqual([accent, text2, 'none']);
    expect([await style(cell(0, 1), 'fill'), await style(cell(0, 1), 'stroke')], scheme).toEqual([muted, text]);
    expect(await style(cell(0, 1), 'strokeDasharray'), scheme).not.toBe('none');
    const mcell = (i: number, j: number) => fig.locator('.eax__mat rect.eax__mcell').nth(4 * i + j);
    expect(await style(mcell(0, 2), 'fill'), `${scheme} dispatch colours by column`).toBe(ok);
    const bar = (e: number) => fig.locator('rect.eax__bar').nth(e);
    // 依次指着 ④ 的四种格子、⑥ 的 combine 矩阵和输出、⑦ 的反向矩阵和柱；触屏上再点同一组会取消，所以相邻两次的 key 都不一样
    const seq: [number, Key, () => Locator][] = [
      [3, 'route', () => cell(9, 0)],
      [3, 'permute', () => fig.locator('.eax__perm rect.eax__seg').nth(5)],
      [3, 'dispatch', () => mcell(2, 1)],
      [3, 'expert', () => bar(2)],
      [5, 'combine', () => mcell(1, 2)],
      [5, 'unpermute', () => fig.locator('.eax__out rect.eax__ocell').nth(0)],
      [6, 'bwd', () => mcell(3, 3)],
      [6, 'expert', () => bar(5)],
    ];
    for (const [n, key, target] of seq) {
      await stepTo(fig, n, mobile);
      const tag = `${scheme} ${n + 1} ${key}`;
      await pointAt(page, target(), mobile);
      await expect(page.locator('[data-hl-on]'), tag).toHaveCount(2 + LINES[key].length);
      await expect(fig.locator(GROUP[key]), tag).toHaveAttribute('data-hl-on', '');
      await expect(fig.locator('.eax__row[data-hl-on]'), tag).toHaveAttribute('data-hl', key);
      await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), tag).toContainText([...LINES[key]]);
      await expect(target(), tag).toHaveCSS('stroke', hl);
      await expect(target(), tag).toHaveCSS('stroke-width', '2px');
      const hit = fig.locator(`${GROUP[key]} rect.eax__hit`).first();
      for (const [p, v] of [['stroke', 'none'], ['stroke-width', '0px'], ['fill', CLEAR]] as const) await expect(hit, `${tag} ${p}`).toHaveCSS(p, v);
      await expect(fig.locator(GROUP[key]), tag).toHaveCSS('opacity', '1');
      const other = key === 'route' ? '.eax__perm' : '.eax__route';
      await expect(fig.locator(other), tag).toHaveCSS('opacity', '0.25');
      expect(await style(fig.locator(`${other} rect`).first(), 'stroke'), tag).not.toBe(hl);
    }
    // 输出的格子填 --surface-2，点亮时也描 2px 的 --link-hl（上面查过），没点亮的组照常
    if (mobile) {
      // 再点一次同一组：取消
      await pointAt(page, bar(5), mobile);
      await expect(page.locator('[data-hl-on]'), scheme).toHaveCount(0);
      await expect(page.locator('html'), scheme).not.toHaveAttribute('data-hl-active', '');
    }
  }
});

test('each readout row and each code line lights its group, and the matrix key follows the step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const fig = await open(page);
  // ⑦：七行读数都在；图里没有 dispatch、combine 的矩阵（这一步的矩阵是反向的第一次），那两行只点亮自己和代码
  await stepTo(fig, 6, mobile);
  for (const key of KEYS) {
    const row = fig.locator(`.eax__row[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    const inFigure = !(key === 'dispatch' || key === 'combine');
    await expect(page.locator('[data-hl-on]'), key).toHaveCount((inFigure ? 2 : 1) + LINES[key].length);
    await expect(row, key).toHaveAttribute('data-hl-on', '');
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toContainText([...LINES[key]]);
    if (inFigure) await expect(fig.locator(GROUP[key]), key).toHaveAttribute('data-hl-on', '');
    else await expect(fig.locator('.eax [data-hl-on]'), key).toHaveCount(1);
  }
  // 代码的一行点亮图里的那一组：③ 的矩阵是 dispatch 的，⑤ 的是 combine 的，⑦ 的是反向的
  const code = page.locator(CODE);
  for (const [n, key, nth] of [[2, 'dispatch', 0], [4, 'combine', 0], [6, 'bwd', 1], [6, 'unpermute', 1], [6, 'expert', 0]] as const) {
    await stepTo(fig, n, mobile);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`).nth(nth);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator(GROUP[key]), `${n + 1} ${key}`).toHaveAttribute('data-hl', key);
    await expect(fig.locator(GROUP[key]), `${n + 1} ${key}`).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator(`.eax__row[data-hl="${key}"]`), `${n + 1} ${key}`).toHaveAttribute('data-hl-on', '');
    await expect(page.locator('[data-hl-on]'), `${n + 1} ${key}`).toHaveCount(2 + LINES[key].length);
  }
});

/** 出了画板的字、压在一起的字、出了自己格子的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.eax svg').evaluate((svg: SVGSVGElement) => {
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
    // 格子里的字左右各留 1.5 个单位
    for (const t of svg.querySelectorAll<SVGTextElement>('text.eax__ctext')) {
      const r = t.previousElementSibling as SVGRectElement;
      const b = t.getBBox();
      const c = r.getBBox();
      if (b.x < c.x + 1.5 || b.x + b.width > c.x + c.width - 1.5) out.push(`格子：${t.textContent}`);
    }
    return out;
  });
}

test('the figure fits, every label fits its cell, and no label leaves the board or covers another at any step', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const fig = await open(page);
  await expectFiguresFit(page);
  for (let n = 0; n < 7; n++) {
    await stepTo(fig, n, mobile);
    expect(await stray(fig), `step ${n + 1}`).toEqual([]);
  }
  await expectFiguresFit(page);
  await expect(fig.locator('text.eax__gpu')).toHaveText(['GPU 0 · e0 e1', 'GPU 1 · e2 e3', 'GPU 2 · e4 e5', 'GPU 3 · e6 e7']);
  await expect(fig.locator('text.eax__name')).toHaveText('颜色是 expert 所在的卡；虚线框是 expert 就在本卡上，这一份不过网络');
  await expect(fig.locator('.eax__note')).toContainText('按 DeepSeek-V3 的隐藏维度 7,168、BF16 算是 14,336 字节，就是 14 KiB（1 KiB 是 1,024 字节）；第 ⑦ 步的 4 次都按 BF16 算。');
  await expect(fig.locator('.eax__note')).toContainText('是上界。容量线只是对照，图里的几步都不丢 token。');
  // 说明里的论文都带版本
  const caps: string[] = [];
  for (let n = 0; n < 7; n++) {
    await stepTo(fig, n, mobile);
    caps.push((await fig.locator('.viz-stepper__text').textContent()) ?? '');
  }
  expect(caps.join('').match(/\d{4}\.\d{5} v\d/g)).toEqual(['2504.14960 v3', '2412.19437 v2', '2006.16668 v1', '2412.19437 v2']);
  expect(caps[2]).toContain('每份按 DeepSeek-V3 的隐藏维度 7,168、BF16 算是 14 KiB');
  expect(caps[3]).toContain('C = ⌈1 × 2 × 16 / 8⌉ = 4');
});

test('the code is the 手撕 of the page and the page has five questions of five types', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/expert_parallel.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def route_topk(logits, k):');
  for (const t of [
    'def capacity_keep(idx, n_experts, cap):',
    'def permute(idx, keep, gpus, n_experts):',
    'def all_to_all(chunks):',
    'return [[chunks[i][j] for i in range(g)] for j in range(g)]',
    'def ep_moe_forward(x, logits, experts, k, gpus, capacity_factor=None):',
    'def ep_moe_backward(dy, cache):',
    'np.add.at(dx, t, np.concatenate(back[r]))',
    'np.put_along_axis(dlogits, idx, dsel, axis=1)',
  ])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(13); // 12 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['route', 'expert', 'permute', 'dispatch', 'expert', 'combine', 'unpermute', 'unpermute', 'bwd', 'bwd']);
  for (const t of ['def _js', 'def _num', 'def _int', 'def _check_pos_int', 'def _softmax_rows', 'def _check_route', 'def _check_layout', 'def _check_forward', 'def _check_dy', 'def capacity(', 'def ffn', 'def _split', 'def expert_gpu', 'def token_gpu', 'def moe_forward_dense', 'def send_counts', 'def wire_copies', 'def a2a_bytes_per_token', 'def training_bytes_per_token', 'def figure_', 'FIG_LOGITS'])
    await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  expect(await page.locator('#interview .qi').evaluateAll((els) => els.map((el) => [el.getAttribute('data-qid'), el.getAttribute('data-type')]))).toEqual([
    ['ep-calc', '计算'],
    ['ep-steps', '概念'],
    ['ep-compare', '对比'],
    ['ep-a2a-heavy', '开放'],
    ['ep-handwrite', '手撕'],
  ]);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-qid="ep-compare"] .qi__fig')).toHaveCount(1);
  // 手撕题的代码：路由、块转置和不丢 token 的前向
  const hw = page.locator('#interview .qi[data-qid="ep-handwrite"] .answer__body pre');
  await expect(hw).toHaveCount(1);
  for (const t of ['def route_topk(logits, k):', 'def all_to_all(chunks):', 'def ep_moe_forward(x, logits, experts, k, gpus):', 'w = experts[g * epg:(g + 1) * epg][e - g * epg]', 'return (gate[..., None] * o).sum(axis=1)'])
    await expect(hw, t).toContainText(t);
});

test('every number in the five answers is there, each on its own item', async ({ page }) => {
  await page.goto(URL);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="ep-${id}"]`);
  const item = (id: string, label: string) => q(id).locator('.answer__body li').filter({ hasText: label });
  const has = async (id: string, label: string, texts: readonly string[], maths: readonly string[] = []) => {
    const li = item(id, label);
    await expect(li, `${id} ${label}`).toHaveCount(1);
    for (const s of texts) await expect(li, `${id} ${label}: ${s}`).toContainText(s);
    for (const s of maths) await tex(li, s);
  };
  /** 一道题的各条按这个顺序 */
  const order = async (id: string, labels: readonly string[]) => {
    const lis = await q(id).locator('.answer__body > ul > li').evaluateAll((els) => els.map((e) => (e.textContent ?? '').trimStart()));
    expect(labels.map((l) => lis.findIndex((t) => t.startsWith(l))), id).toEqual(labels.map((_, i) => i));
  };
  await order('calc', ['一次 all-to-all。', '一层一步四次。', 'FP8 的一份。', '一层一步。', '跨节点的份数。', '追问：']);
  await order('steps', ['放法。', '路由和 permute。', 'dispatch。', 'expert 计算。', 'combine 和 unpermute。', '反向。', '权重的梯度。', '追问：']);
  await order('compare', ['在图上看。', 'dispatch 和 combine。', '最忙的卡。', '容量因子取 1。', '怎样缓解。', '追问：']);
  await order('a2a-heavy', ['先分清是带宽还是等人。', '少发。', '藏起来。', '换通信库。', '减不均衡。', '改模型。', '追问：']);
  await order('handwrite', ['代码。', '要点。', '易错。', '反向。', '怎样验证。']);
  for (const s of ['h = 7168', 'k = 8']) await tex(q('calc').locator('.qi__q'), s);
  await has('calc', '一次 all-to-all。', ['就是 14 KiB（1 KiB 是 1,024 字节）', '路由和 token 在哪张卡无关时，8 份里平均', '字节，110.25 KiB（本页算的）'], ['7168\\times2 = 14336', '8\\times14336\\times63/64 = 112896']);
  await has('calc', '一层一步四次。', ['MoE 层不重算时，前向的 dispatch、combine，反向两次，共', '字节，正好 441 KiB', '64 张卡时是 225,792 字节，训练再乘 2', '「MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离」那一页的'], ['4\\times112896 = 451584', '2\\cdot k\\cdot 2d\\cdot(G-1)/G']);
  await has('calc', 'FP8 的一份。', ['2412.19437 v2 §3.3.3', '前向和反向的 combine 都留在 BF16', '2603.13606 v3 §IV-B', 'FP8 的 7,168 字节加 56 个缩放因子 224 字节，共 7,392 字节', '（低延迟模式 dispatch 的每份前面还有一个记着源 token 编号的头，本页不算）', '是 BF16 的 0.516 倍，不是正好一半'], ['8\\times7392\\times63/64 = 58212']);
  await has('calc', '一层一步。', ['2603.13606 v3 §III-F1', '本页把 2412.19437 v2 §3.3.3 读成前向和反向的 dispatch 用 FP8', '约 334 KiB，是全用 BF16 的 75.8%；不算缩放因子是 75%'], ['2\\times58212 + 2\\times112896 = 342216']);
  await has('calc', '跨节点的份数。', ['最多送到 4 个节点', '（本页按 §3.2.2 算的）', '平均每个节点选 3.2 个 expert', 'expert 最多可以选到 13 个（'], ['4\\times7392 = 29568', '4\\times3.2']);
  await has('calc', '追问：', ['2026 年的 2608.28511（2 位作者，只看了摘要）', 'CE-MoE', '2B 到 31.5B', '31.5B 时它少用 33.3% 的 GPU 小时']);
  await has('steps', '放法。', ['GShard（2006.16668 v1）图 3', '2504.14960 v3 §3.2', '只要求两边的流水线并行一样'], ['E/G']);
  await has('steps', '路由和 permute。', ['（2504.14960 v3 §3.1.2）']);
  await has('steps', 'dispatch。', ['2504.14960 v3 §3.3 用的是 All-to-All-V', 'torch 2.12.0 和 2.15.0 的 torch.distributed.all_to_all_single 用 output_split_sizes、input_split_sizes', 'torch.distributed.all_to_all 收两个张量的列表（每张卡一个），没有这两个参数，两个的文档都说是实验性的']);
  await has('steps', 'expert 计算。', ['torch.nn.functional.grouped_mm', '各个 expert 的权重形状一样、token 数可以不一样，这在 MoE 层里常见', '目前要求输入是计算能力 8.0 起的 CUDA 卡上的 BF16']);
  await has('steps', 'combine 和 unpermute。', ['份数矩阵是 dispatch 的转置', '2603.13606 v3 §III-B']);
  await has('steps', '反向。', ['（本页的测试按内积核对）', '一层一步共四次', 'torch.distributed.nn.functional.all_to_all_single 在前向时把两组 split sizes 对调着存下来', '2603.13606 v3 §III-F1', '一层一步就是六次（本页推的；2412.19437 v2 §3.2.3 说 DeepSeek-V3 重算的是 RMSNorm 和 MLA 的 up-projection）']);
  await has('steps', '权重的梯度。', ['Expert-DP（EDP）']);
  await has('steps', '追问：', ['2026 年的 2610.00671（7 位作者，只看了摘要）', 'MegaFlux', '8 张 B200 上每个方向 147 种配置里', '前向的几何平均是固定放法的同一套 megakernel 的 1.45 倍，反向 1.28 倍，最高 2.14 倍和 2.64 倍', 'DeepSeek-V4-Pro', '1.13 到 1.26 倍']);
  // 对比题：「在图上看」的每个数都对着图
  const cmp = q('compare');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(cmp.locator('.qi__q')).toContainText('16 个 token 的路由偏向 e2 时（图里的打分是假设的），');
  await expect(item('compare', '在图上看。')).toHaveText(
    '在图上看。 一共 32 份（示意，16 个 token 的 router 打分是假设的，偏向 e2），8 个 expert 平均各 4 份，4 张卡平均各 8 份。第 ② 步每张卡发给 GPU 0 / 1 / 2 / 3 的份数是 GPU 0 2 / 4 / 1 / 1，GPU 1 2 / 3 / 1 / 2，GPU 2 1 / 4 / 1 / 2，GPU 3 1 / 3 / 2 / 2。第 ③ 步 dispatch 对角线上的 8 份留在本卡，24 份过网络，每份 14 KiB，共 336 KiB；从别的卡收得最多的是 GPU 1，11 份（154 KiB），平均每张卡 6 份。第 ④ 步每个 expert 收到 4 / 2 / 9 / 5 / 3 / 2 / 4 / 3 份，每张卡 6 / 14 / 5 / 7 份，GPU 1 要算 14 份，是平均的 1.75 倍；容量因子取 1 时容量是 4，超出的有 6 份。第 ⑤ 步 combine 的矩阵是转置，往别的卡发得最多的是 GPU 1，11 份。第 ⑥ 步 t0 的两个 expert 是 e2 和 e0，softmax 的概率是 0.437 和 0.161，归一化以后的门权重是 0.731 和 0.269。第 ⑦ 步 MoE 层不重算时一层一步 4 次 all-to-all，96 份过网络，1,344 KiB，平均每个 token 84 KiB。',
  );
  await has('compare', 'dispatch 和 combine。', ['（GPU 1）在 combine 时发得最多', '正好是路由和 token 在哪张卡无关时的平均', '（本页算的）', 'GPU 1 从别的卡收 11 份，平均是 6 份'], ['32\\times3/4']);
  await has('compare', '最忙的卡。', ['GPU 1 要算 14 份（e2 的 9 份加 e3 的 5 份）', `（见「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页）`, '2412.19437 v2 §2.1.2']);
  await has('compare', '容量因子取 1。', ['和「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页一样', 'e2 留下 t0、t1、t4、t6，丢掉 t8、t12 的第一选择和 t9、t11、t15 的第二选择', 'e3 留下 t2、t9、t14 的第一选择和 t3 的第二选择，丢掉 t5 的第二选择（本页的测试逐个核对）', 'GPU 1 只算 8 份，要发的份少了 6 份，过网络的从 24 份降到 19 份（t5 的那一份本来就留在本卡）', 't8、t12 只剩第二选择'], ['C = \\lceil 1\\times2\\times16/8\\rceil = 4']);
  await has('compare', '怎样缓解。', [
    '见「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页',
    '见「MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离」那一页',
  ]);
  await has('compare', '追问：', [
    '2026 年的 2606.04101（13 位作者，只看了摘要，v1 和 v2 已撤回，这里是 v3）',
    'UltraEP',
    '在最多 256 张卡、106B 到 671B 的 MoE 模型上',
    '理想吞吐的 94.3%，是不做平衡的 1.49 倍',
    '从 1.30 到 4.01 降到 1.01 到 1.04',
    '同年的 2609.35481（6 位作者，只看了摘要）',
    '复制热门 expert、把 token 改送别的卡的决定',
    '在 32 张 H800 上接进 Megatron-LM，三个 MoE 模型的端到端训练吞吐提高 6.2% 到 11.4%',
  ]);
  await has('a2a-heavy', '先分清是带宽还是等人。', ['（本页的对比题）', '按本页计算题的算法']);
  await has('a2a-heavy', '少发。', ['每份 7,392 字节，BF16 是 14,336 字节（不算记着源 token 编号的头；2412.19437 v2 §3.3.3，2603.13606 v3 §IV-B）', '（2412.19437 v2 §3.2.2）', '（本页的图把它算成两份，是上界）', '2504.14960 v3 §3.2']);
  await has('a2a-heavy', '藏起来。', ['2412.19437 v2 §3.2.1 的 DualPipe', '用 H800 的 132 个里的 20 个（§3.5.1）', '（§3.2.2）']);
  await has('a2a-heavy', '换通信库。', ['（2603.13606 v3 的第 8 篇参考文献）', 'NVSHMEM 和 IBGDA', '（256 个 expert、隐藏维度 7,168、128 个 token、top-8、BF16）', '在 2 到 8 个节点上和 DeepEP 一样快或更快、单节点慢约 4%', '在 1 到 4 个节点上慢 5% 到 12%、8 个节点时持平', '在 vLLM 0.10 上跑 Qwen3-30B-A3B，吞吐比 DeepEP 低 7% 到 10%', '没有测，接口还是实验性的', '和换成 NCCL 2.29 做网络后端的 DeepEP 比，两边走同一套传输', '所以 dispatch 的领先比报的大、combine 的差距比报的小', '（1、2、4 个节点；这里的 DeepEP 是 v1.2.1，用默认的 NVSHMEM 和 IBGDA）', '（训练和推理的 prefill 用的）']);
  await has('a2a-heavy', '减不均衡。', ['（概念题和对比题的追问）']);
  await has('a2a-heavy', '改模型。', ['（计算题的追问）']);
  await has('a2a-heavy', '追问：', [
    '2026 年的 2610.09372（3 位作者，只看了摘要）',
    '每个节点 8 张 MI300X',
    '32 路专家并行、top-2 时这些集合通信能占训练一步的 45%，top-6 时 60%',
    '最多去掉 58% 要发的行',
    '从 12.5% 升到 59%',
    '在 attention 之后的 reduce-scatter 里把每个 token 送到预计放着它下一层 expert 的卡上',
    '8 到 64 路专家并行',
    '把 all-to-all 的时间降到原来的 1/2.63 到 1/1.16，一步的时间最多降到原来的 1/1.41',
    '两种方法都不改路由的结果和 expert 的参数',
    '同年的 2610.05744（11 位作者，只看了摘要）',
    'CIPHER-MoE',
    'top-1 expert 的负载最多降了 64.9 个百分点，训练速度是原来的 1.10 到 1.94 倍',
  ]);
  await has('handwrite', '要点。', ['照着 order 放回（token, 第几选择）那一格', '门权重最后乘一次'], ['\\lfloor e/(E/G)\\rfloor']);
  await has('handwrite', '易错。', ['combine 时没有转置', '没用 permute 的逆'], ['k']);
  await has('handwrite', '反向。', ['两次，方向和前向反过来', '没选中的打分梯度是 0']);
  await has('handwrite', '怎样验证。', ['在 1、2、4、8 张卡上的输出比', '两边逐位一样', 'torch 的自动求导（float64）', '一层的前向加反向正好四次', '依次是 dispatch 的、它的转置、dispatch 的、它的转置'], ['10^{-13}']);
});

test('the prose, the callout, the notation, the overview and the 测试 paragraph carry their numbers, and the 2026 papers are only in the follow-ups', async ({ page }) => {
  await page.goto(URL);
  const article = page.locator('.prose');
  for (const t of [
    '和容量见「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页。',
    '负载均衡的辅助损失和偏置见「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页。',
    '推理时的大规模专家并行和热门 expert 的副本见「MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离」那一页。',
    'all-to-all 这个原语见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。',
    '第 ③ 步的矩阵行是发、列是收，对角线上的 8 份留在本卡，24 份过网络；第 ④ 步 GPU 1 要算 14 份，是平均的 1.75 倍，别的卡等它；第 ⑤ 步的矩阵是第 ③ 步的转置；第 ⑦ 步的矩阵和第 ③ 步一样',
    'DeepSeek-V3 的设定下按 BF16 是一次 112,896 字节、一层一步 451,584 字节（计算题）',
    '训练时反向还要再来两次，MoE 层不重算时一层一步四次。',
    '（GPU 0 放 e0 和 e1，GPU 1 放 e2 和 e3，依此类推）、16 个 token（GPU 0 上是 t0 到 t3，GPU 1 上是 t4 到 t7，依此类推）',
    '和本页「手撕」一节里做这一步的一两行代码一起高亮',
    'token 平均分在各卡上、路由和 token 在哪张卡无关时，一份落在本卡的概率是',
    '训练时 MoE 层不重算的话一层一步四次；',
    '和 _split（按份数矩阵的一行切块），文件开头还有 expert_gpu、token_gpu。文件后面还有不切分的同一层 moe_forward_dense、按定义数份数矩阵的 send_counts、wire_copies、',
    '（2412.19437 v2 §3.2.2）',
    'GShard 把 token 分成组、每组各自排队（2006.16668 v1 §2.2），2504.14960 v3 §3.3 说按整条序列丢和按子序列丢两种都可以，它默认按子序列丢',
    '2412.19437 v2 §2.1.2 说 DeepSeek-V3 训练和推理都不丢 token',
    '（GShard 式 (2) 的两层 ReLU FFN）',
  ])
    await expect(article, t).toContainText(t);
  await expect(article.locator('mark')).toHaveCount(1);
  const callout = article.locator('.callout');
  await expect(callout).toHaveCount(1);
  for (const t of ['图是示意：16 个 token 的 router 打分是假设的（偏向 e2）', 't9 选了同一张卡上的 e3 和 e2，算两份，是上界', '每份按 DeepSeek-V3 的隐藏维度 7,168、BF16 算 14 KiB，第 ⑦ 步的四次都按 BF16 算', '容量线只是对照，图里的几步都不丢 token'])
    await expect(callout, t).toContainText(t);
  for (const s of ['k\\cdot\\frac{G-1}{G}\\cdot h\\ \\text{个元素}', 'sbk']) await tex(article, s);
  // 推导以「记号」开头：每个符号按出现的顺序，别的页的同名符号也说了
  const first = await page.locator('.prose h2', { hasText: '推导' }).evaluate((h) => h.nextElementSibling?.textContent ?? '');
  expect(first.startsWith('记号。')).toBe(true);
  const note = page.locator('.prose p', { hasText: '记号。' });
  await expect(note).toHaveCount(1);
  await expect(note.locator(ANN)).toHaveText(['G', 'E', 'k', 'e', '\\lfloor e/(E/G)\\rfloor', 'i', 'j', 'r', 'i', 'j', 'h', 's', 'b', 'sb', 'C', '\\text{cf}', 'd', 'T', 'T', 's', 'd', 'd', 'B', 'f', 's', 'N', 's', 'b', 'N', 'K', 'G', 'k', 'k', 's', 'k', 's', 'E_i', 'i', 'N', 'k', 'G', 'G', 'G', 'C', 'h', 'd', 'G', 'C']);
  for (const t of ['1 KiB 是 1,024 字节', '（2412.19437 v2 也写', '「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页的', '是分成的段数', 'reshard_after_forward 重新切到的小组的卡数', '是 recursive doubling 的步号', '「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页的', '「MHA / MQA / GQA / MLA」那一页的', 'GShard（2006.16668 v1）的', '「FFN 与 GLU 变体（SwiGLU）」那一页的', '是 router 的打分', '它的代码里', '是 ring 的第几轮', '是 ring 的步号', '是 USP 论文说的 GQA 组数', '表示 KV head 数', '是卡的编号（从 0 起），第', '张卡发给第', '是最忙的那张卡。', '是 router 的打分，', '是按负载调的偏置。', '是细粒度（granularity）。', '表示训练的算力。'])
    await expect(note, t).toContainText(t);
  // 测试那一段说的都是 test_expert_parallel.py 核对过的
  const tests = article.locator('p', { hasText: '测试（solutions/distributed/test_expert_parallel.py' });
  await expect(tests).toHaveCount(1);
  for (const t of ['在 torch 2.12.0 和 2.15.0 上跑过', '不丢和容量因子 0.5、1、1.25 时都和不切分的层逐位一样（整数值的数据）', '容量的 4、160、5，图里丢掉的 6 份逐个对上', '图的容量因子取 1 时 GPU 1 只算 8 份、过网络 19 份', '（实测最大', '计算题的 112,896、451,584、58,212、342,216 字节，0.516、75.8%、75%、334 KiB', 'solutions/inference/moe_inference.py 的 a2a_bytes_per_token（按文件路径读）的前向两次对得上，经 InfiniBand 最多 29,568 字节', '本页「手撕」题里的代码在 1、2、4、8 张卡上和不切分的层逐位一样', '的 32 个读数逐个对上', '前向、反向的四次 all-to-all（解法里不重算）的份数矩阵依次是', 'torch 的 all_to_all_single 和 all_to_all 只用 inspect 读（参数和默认值、两个实验性的说明、', 'grouped_mm 的文档也这样读，不建进程组'])
    await expect(tests, t).toContainText(t);
  for (const s of ['10^{-13}', '3.6\\times10^{-15}', '\\lfloor e/(E/G)\\rfloor']) await tex(tests, s);
  // 速览：三个数，五条要点
  await expect(page.locator('#overview .stat__v')).toHaveText(['4 次', '441 KiB', '1:1']);
  for (const t of ['（2412.19437 v2 图 4）', '全按 BF16（本页算的）', '2412.19437 v2 §3.2.1 说跨节点的专家并行让计算和通信约是 1:1', 'DISPATCH(F)、DISPATCH(B)、COMBINE(F)、COMBINE(B)', '按 BF16 是一次 112,896 字节，MoE 层不重算时一层一步四次 451,584 字节，正好 441 KiB', '路由和 token 在哪张卡无关时，每次 all-to-all', 'MoE 层不重算时一层一步共四次（', '224 字节的缩放因子，不算低延迟模式 dispatch 每份的头，2603.13606 v3 §IV-B）', 'combine 在 1 到 4 个节点上慢 5% 到 12%、8 个节点时持平（NCCL EP 报的是主机上调 C 接口的时间，DeepEP 报的是 GPU 上 kernel 的时间）；高吞吐模式还没有测', 'MoE 层不重算时，训练时每层每步的 all-to-all', '（GShard，2006.16668 v1 图 3）', '2504.14960 v3 §3.1.2 把它们分成 token dispatching、expert computation 和 token restore 三个阶段', '用的是 All-to-All-V（§3.3）', 'torch 2.12.0 和 2.15.0 带自动求导的 all_to_all_single 在反向时把两组 split sizes 对调', '每个 token 最多送到 4 个节点，先经 InfiniBand 送到目标节点上同号的卡', '它不丢 token（§2.1.2）', 'MoE 层不重算时一层一步四次。每个 token 每次发出 k 份隐状态，路由和 token 在哪张卡无关时平均 (G − 1)/G 份过网络', '时是 342,216 字节，是全用 BF16 的 75.8%（本页对 2412.19437 v2 §3.3.3 的读法）', '2,048 张 H800，16 路流水线并行、跨 8 个节点的 64 路专家并行、ZeRO-1 数据并行，不用张量并行', '（NVLink 160 GB/s，约是 InfiniBand 50 GB/s 的 3.2 倍）', '20 个流式多处理器', 'dispatch 在 2 到 8 个节点上不慢于 DeepEP、单节点慢约 4%，combine 在 1 到 4 个节点上慢 5% 到 12%', '（DeepEP 这时换成 NCCL 2.29 做网络后端，两边走同一套传输）'])
    await expect(page.locator('#overview'), t).toContainText(t);
  // 2026 年 6 月以后的论文只在答案的追问里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    const lis = page.locator('#interview .answer__body li').filter({ hasText: id });
    await expect(lis, id).toHaveCount(1);
    await expect(lis, id).toContainText(/^追问：/);
  }
  // 文献按年份排，每一篇都在页上引了
  const ids = await page.locator('#references a[href*="arxiv.org"]').evaluateAll((as) => as.map((a) => a.getAttribute('href')!.match(/\d{4}\.\d{5}/)![0]));
  expect(ids).toEqual(['2006.16668', '2412.19437', '2504.14960', '2603.13606', '2606.04101', '2608.28511', '2609.35481', '2610.00671', '2610.05744', '2610.09372']);
  for (const id of ids) await expect(page.locator('#overview, .prose, #interview').filter({ hasText: id }), id).not.toHaveCount(0);
});

test('the glossary EP points here, the MoE pages and collectives-ddp point here, five pages list it as related both ways, and it is the seventh page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['moe-inference', 'moe-load-balancing', 'pipeline-parallel', 'context-parallel', 'collectives-ddp']);
  // EP 的详解就是本页
  await expect(page.locator('#gl-ep')).toHaveCount(1);
  await expect(page.locator('#gl-ep .gl-pop__link')).toHaveCount(0);
  await expect(page.locator('#gl-ep .gl-pop__desc')).toHaveText('把一层 MoE 的 expert 分到多张卡上，每张卡只放其中几个；前向时每个 MoE 层前后各做一次 all-to-all，把 token 送到它选的 expert 所在的卡，再把结果收回来，训练的反向再做两次。');
  const CASES = [
    ['architectures/moe-basics/', 'moe-basics-tradeoffs', `训练时反向还要两次，这几次 all-to-all 怎样做、字节数怎样算，见${TITLE}。`, 0],
    ['architectures/moe-load-balancing/', 'moe-lb-why', `最忙的卡也是 dispatch 时收的份数最多的卡，见${TITLE}。`, 1],
    ['inference/moe-inference/', 'moe-inf-wide-ep', `和推理时的 32 路、320 路不是一回事，训练时的专家并行见${TITLE}。`, 1],
    ['distributed/collectives-ddp/', 'coll-primitives', `混合专家模型把 token 分给不同卡上的专家时用 all-to-all，见${TITLE}。`, 1],
    ['distributed/pipeline-parallel/', null, '', 1],
    ['distributed/context-parallel/', null, '', 1],
  ] as const satisfies readonly (readonly [string, string | null, string, number])[];
  for (const [p, qid, text, rel] of CASES) {
    await page.goto(p);
    if (qid) await expect(page.locator(`#interview .qi[data-qid="${qid}"]`).filter({ hasText: text }), p).toHaveCount(1);
    await expect(page.locator('#related a[href$="distributed/expert-parallel/"]'), p).toHaveCount(rel);
  }
  // 本页的「记号」点名的四页，它们的「记号」也说了本页的 E、k（collectives-ddp、zero-fsdp 还说了 s，context-parallel 还说了 G）
  // 字母也按顺序钉住（前后各带一个邻居）：zero-fsdp 的在它自己的 spec 里按整串核对
  for (const [p, texts, letters] of [
    ['distributed/collectives-ddp/', ['是 expert 数，', '是每个 token 选的 expert 数，', '是序列长度）'], '|i|E|k|s|p|'],
    ['distributed/activation-recompute/', ['是每个 token 选的 expert 数）'], '|k|k|g(n)|'],
    ['distributed/zero-fsdp/', ['是每个 token 选的 expert 数，', '表示序列长度；'], null],
    ['distributed/context-parallel/', ['是每个 token 选的 expert 数，', '是专家并行的卡数。'], '|c|r|k|G|'],
  ] as const) {
    await page.goto(p);
    const note = page.locator('.prose p').filter({ hasText: `${TITLE}的` });
    await expect(note, p).toHaveCount(1);
    for (const t of texts) await expect(note, `${p} ${t}`).toContainText(t);
    if (letters) expect(`|${(await note.locator(ANN).allTextContents()).join('|')}|`, p).toContain(letters);
  }
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 7)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel', 'activation-recompute', 'pipeline-parallel', 'context-parallel', 'expert-parallel']);
  await expect(page.locator('article[data-topic="expert-parallel"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「分布式训练 / Infra」卡片：7 个知识点、6 + 6 + 6 + 5 + 6 + 5 + 5 = 39 道题
  await page.goto('');
  await expect(page.locator('a[data-module="distributed"]')).toContainText('7 个知识点 · 39 题');
});
