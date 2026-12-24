import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/pipeline-parallel/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页';
const SLIDERS = ['调度', '流水线级数 p', 'micro-batch 数 m'] as const;
const KINDS = ['GPipe', '1F1B', '交错 1F1B（v = 2）', 'ZB-H1'] as const;
const PS = [2, 4, 8] as const;
const MS = [8, 16, 32] as const;
const WINDOW = ['2606.30634'] as const;
const KEYS = ['fwd', 'bwd', 'wgrad', 'idle'] as const;
type Key = (typeof KEYS)[number];
const LINES: Record<Key, string> = {
  fwd: "deps = [('F', j, k - 1)] if k > 0 else []",
  bwd: "deps = [('F', j, k)] + ([('B', j, k + 1)] if k < p * v - 1 else [])",
  wgrad: "deps = [('B', j, k)]",
  idle: 'return span, [span - sum(a[4] - a[3] for a in lane) for lane in runs]',
};

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}
/** 一种设定：调度、p、m 的序号 */
async function set(fig: Locator, k: number, p: number, m: number) {
  await to(fig, '调度', k);
  await to(fig, '流水线级数 p', p);
  await to(fig, 'micro-batch 数 m', m);
}
const READS = ['fwd', 'bwd', 'wgrad', 'idle', 'share', 'rel', 'span', 'peak'] as const;
/** 读数；没有 W 那一行时 wgrad 是 null */
const reads = (fig: Locator) => fig.locator('.psx__read').evaluate((el, keys) => keys.map((k) => el.querySelector(`[data-v="${k}"]`)?.textContent ?? null), [...READS]);
/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);
const texOf = (loc: Locator, s: string) => loc.locator('annotation[encoding="application/x-tex"]').filter({ hasText: new RegExp(`^${s.replace(/[\\^$.*+?()[\]{}|]/g, '\\$&')}$`) });

/** 三个取值都在自己的格子里、只占一行（「交错 1F1B（v = 2）」最宽） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(3);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

test('every slider track is wider than 100px, every name and value fits, and the ends and the settings the page cites give the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  const box = fig.locator('.psx');
  const at = async (k: number, p: number, m: number, want: readonly (string | null)[]) => {
    const tag = `${KINDS[k]} ${PS[p]} ${MS[m]}`;
    await set(fig, k, p, m);
    await expect(slider(fig, '调度'), tag).toHaveAttribute('aria-valuetext', KINDS[k]);
    await expect(slider(fig, '流水线级数 p'), tag).toHaveAttribute('aria-valuetext', String(PS[p]));
    await expect(slider(fig, 'micro-batch 数 m'), tag).toHaveAttribute('aria-valuetext', String(MS[m]));
    await expect(box, tag).toHaveAttribute('data-kind', ['gpipe', '1f1b', 'inter', 'zbh1'][k]);
    await expect(box, tag).toHaveAttribute('data-p', String(PS[p]));
    await expect(box, tag).toHaveAttribute('data-m', String(MS[m]));
    expect(await reads(fig), tag).toEqual(want);
    const [, , , idle, share, rel, span, peak] = want;
    const note = ['', '', '（一个 chunk 的算 1/2 个）', '（只等 W 的也算一个）'][k];
    await expect(box.locator('svg'), tag).toHaveAttribute('aria-label', `${KINDS[k]}，p = ${PS[p]}、m = ${MS[m]}：一步用时 ${span}，每级空闲 ${idle}，占一步的 ${share}，是理想时间 3m 的 ${rel}；每级最多同时存 ${peak}\u00a0个 micro-batch 的激活${note}`);
    await expect(box.locator('.psx__lane'), tag).toHaveCount(PS[p]);
    await inside(fig, tag);
  };
  const rows = () => fig.locator('.psx__row-read').evaluateAll((els) => els.map((e) => e.textContent));
  const x8 = (s: string) => Array(8).fill(s).join('、');
  // 初值：GPipe、p = 4、m = 8
  await at(0, 1, 0, ['8', '16', null, '9', '27.3%', '3/8', '33', '8、8、8、8']);
  expect(await rows()).toEqual([
    '前向 F：每级 8\u00a0次、每次 1，共 8',
    '反向（B 和 W 一起）：每级 8\u00a0次、每次 2，共 16',
    '每级空闲（气泡）9，占一步的 27.3%，是理想时间 3m 的 3/8，就是 (p − 1)/m',
    '一步用时 33；每级最多同时存 8、8、8、8\u00a0个 micro-batch 的激活',
  ]);
  // 「图示」一节说到的四种调度（p = 4、m = 8）
  await at(1, 1, 0, ['8', '16', null, '9', '27.3%', '3/8', '33', '4、3、2、1']);
  await at(2, 1, 0, ['8', '16', null, '4.5', '15.8%', '3/16', '28.5', '5.5、4.5、3.5、2.5']);
  expect(await rows()).toEqual([
    '前向 F：每级 16\u00a0次、每次 1/2，共 8',
    '反向（B 和 W 一起）：每级 16\u00a0次、每次 1，共 16',
    '每级空闲（气泡）4.5，占一步的 15.8%，是理想时间 3m 的 3/16，就是 (p − 1)/(vm)',
    '一步用时 28.5；每级最多同时存 5.5、4.5、3.5、2.5\u00a0个 micro-batch 的激活（一个 chunk 的算 1/2 个）',
  ]);
  await at(3, 1, 0, ['8', '8', '8', '3', '11.1%', '1/8', '27', '4、4、4、4']);
  expect(await rows()).toEqual([
    '前向 F：每级 8\u00a0次、每次 1，共 8',
    'B（对输入的梯度）：每级 8\u00a0次、每次 1，共 8',
    'W（对权重的梯度）：每级 8\u00a0次、每次 1，共 8',
    '每级空闲（气泡）3，占一步的 11.1%，是理想时间 3m 的 1/8，就是 (p − 1)/(3m)',
    '一步用时 27；每级最多同时存 4、4、4、4\u00a0个 micro-batch 的激活（只等 W 的也算一个）',
  ]);
  // 对比题：p = 8、m = 32 的四种，再把 m 拖回 8
  await at(0, 2, 2, ['32', '64', null, '21', '17.9%', '7/32', '117', x8('32')]);
  await at(1, 2, 2, ['32', '64', null, '21', '17.9%', '7/32', '117', '8、7、6、5、4、3、2、1']);
  await at(2, 2, 2, ['32', '64', null, '10.5', '9.86%', '7/64', '106.5', '11.5、10.5、9.5、8.5、7.5、6.5、5.5、4.5']);
  await at(3, 2, 2, ['32', '32', '32', '7', '6.80%', '7/96', '103', x8('8')]);
  await at(0, 2, 0, ['8', '16', null, '21', '46.7%', '7/8', '45', x8('8')]);
  await at(2, 2, 0, ['8', '16', null, '10.5', '30.4%', '7/16', '34.5', '8、8、8、8、7.5、6.5、5.5、4.5']);
  await at(3, 2, 0, ['8', '8', '8', '7', '22.6%', '7/24', '31', x8('8')]);
  // 两头：p = 2、m = 8 的 GPipe，p = 2、m = 32 的 ZB-H1
  await at(0, 0, 0, ['8', '16', null, '3', '11.1%', '1/8', '27', '8、8']);
  await at(3, 0, 2, ['32', '32', '32', '1', '1.03%', '1/96', '97', '2、2']);
  expect(errors).toEqual([]);
});

/** 指着一个方块或图例的色块的中心：那里最上面的就是它（方块只按内部接指针），属于同一个 key */
async function pointAt(page: Page, el: Locator, key: Key, mobile: boolean) {
  await el.evaluate((e) => e.scrollIntoView({ block: 'center' }));
  const b = (await el.boundingBox())!;
  const xy = { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy), key).toMatch(new RegExp(`^psx__(act|chip) psx__act--${key}( psx__act--c1)?$`));
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.closest('[data-hl]')?.getAttribute('data-hl'), xy), key).toBe(key);
  if (mobile && b.width < 8) {
    // 触屏上 Chromium 会把点在不到 8px 宽的方块上的一下挪到旁边的方块（所以窄的方块有图例的色块可点）：
    // 这里把上面命中测试给出的那个方块当作点到的，按触屏的顺序发 pointerdown 和 click
    await el.dispatchEvent('pointerdown', { pointerType: 'touch', isPrimary: true, bubbles: true });
    await el.dispatchEvent('click', { detail: 1, bubbles: true });
  } else if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}
const blockOf = (fig: Locator, key: Key, n: number) => fig.locator(`.psx__set--${key} rect.psx__act`).nth(n);
const chipOf = (fig: Locator, key: Key) => fig.locator(`.psx__set--${key} rect.psx__chip`);

test('each readout row lights its group and its code line, and pointing at a block or a legend chip lights the row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组（那一类的全部方块、方块里的数字、图例里的色块）、一行读数、解法里的一行；最后一行读数没有 key。W 只在 ZB-H1 里有
  for (const key of KEYS) {
    const fig = await open(page);
    if (key === 'wgrad') await set(fig, 3, 1, 0);
    const row = fig.locator(`.psx__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    await expect(fig.locator(`.psx__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toContainText(LINES[key]);
    const shown = key === 'wgrad' ? KEYS : (['fwd', 'bwd', 'idle'] as const);
    for (const p of shown) await expect(fig.locator(`.psx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', p === key ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = fig.locator('.psx__row-read[data-hl-on]');
  const go = async (el: Locator, key: Key, tag: string) => {
    await pointAt(page, el, key, mobile);
    await expect(lit, tag).toHaveAttribute('data-hl', key);
    await expect(lit, tag).toHaveCount(1);
  };
  // 默认（GPipe、p = 4、m = 8）：每一类的第一块、最后一块和图例的色块；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  for (const [key, n] of [['fwd', 0], ['bwd', 0], ['idle', 0], ['fwd', -1], ['idle', -1], ['bwd', -1]] as const) await go(blockOf(fig, key, n), key, `block ${key} ${n}`);
  for (const key of ['fwd', 'bwd', 'idle'] as const) await go(chipOf(fig, key), key, `chip ${key}`);
  // ZB-H1、p = 8、m = 32：每个方块只有 352/103 宽；W 的方块和色块
  await set(fig, 3, 2, 2);
  for (const [key, n] of [['wgrad', 0], ['bwd', 5], ['wgrad', -1], ['idle', 3], ['fwd', 40]] as const) await go(blockOf(fig, key, n), key, `zb block ${key} ${n}`);
  for (const key of ['wgrad', 'idle', 'fwd', 'bwd'] as const) await go(chipOf(fig, key), key, `zb chip ${key}`);
  // 交错、p = 8、m = 32：一个 chunk 的前向只有 1/2，最窄的方块；第二个 chunk 的方块
  await set(fig, 2, 2, 2);
  await go(fig.locator('.psx__set--fwd rect.psx__act--c1').first(), 'fwd', 'inter c1');
  await go(blockOf(fig, 'bwd', 7), 'bwd', 'inter bwd');
  await go(fig.locator('.psx__set--fwd rect.psx__act:not(.psx__act--c1)').nth(9), 'fwd', 'inter c0');
  // 代码的一行也点亮图里的那一组
  await point(page.locator(`${CODE} .ac__ln[data-hl="idle"] span`).first(), mobile);
  await expect(fig.locator('.psx__set--idle')).toHaveAttribute('data-hl-on', '');
  // 方块和色块只按内部接指针，字和轴不接
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  await set(fig, 0, 1, 0);
  for (const sel of ['rect.psx__act', 'rect.psx__chip']) expect(await pe(fig.locator(sel).first()), sel).toBe('fill');
  for (const sel of ['text.psx__title', 'text.psx__lane', 'text.psx__name', 'text.psx__tick', 'text.psx__mb', 'line.psx__axis']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the blocks take their colours, and pointing lights a group in --link-hl at 1.5px in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'fillOpacity' | 'strokeWidth' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const [accent, latent, ok, muted, surface, hl, onAccent] = await Promise.all(['--accent', '--viz-latent', '--ok', '--viz-muted', '--surface', '--link-hl', '--on-accent'].map((t) => tokenColor(page, t)));
    for (const c of [accent, latent, ok, muted]) expect(hl, scheme).not.toBe(c);
    const COLOR: Record<Key, string> = { fwd: accent, bwd: ok, wgrad: latent, idle: muted };
    const OPACITY: Record<Key, string> = { fwd: '1', bwd: '1', wgrad: '1', idle: '0.3' };
    await set(fig, 3, 1, 0);
    for (const k of KEYS) {
      for (const el of [blockOf(fig, k, 0), blockOf(fig, k, -1), chipOf(fig, k)]) {
        expect([await style(el, 'fill'), await style(el, 'fillOpacity'), await style(el, 'stroke'), await style(el, 'strokeWidth')], `${scheme} ${k}`).toEqual([COLOR[k], OPACITY[k], surface, '0.5px']);
      }
    }
    await expect(fig.locator('.psx__key text')).toHaveText(['前向 F', 'B（对输入的梯度）', 'W（对权重的梯度）', '空闲']);
    // 方块里的 micro-batch 编号是 --on-accent（三种填色上的对比度见 tests/unit/contrast.test.ts）
    for (const k of ['fwd', 'bwd', 'wgrad'] as const) expect(await style(fig.locator(`.psx__set--${k} text.psx__mb`).first(), 'fill'), `${scheme} ${k} label`).toBe(onAccent);
    expect(await style(fig.locator('[data-v="span"]'), 'color'), scheme).toBe(accent);
    const row = (key: Key) => fig.locator(`.psx__row-read[data-hl="${key}"]`);
    for (const k of KEYS) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    // 真的用指针指着一块 B：这一类的方块和色块描 1.5px 的 --link-hl，填色不变；别的类不描
    await pointAt(page, blockOf(fig, 'bwd', 3), 'bwd', mobile);
    for (const el of [blockOf(fig, 'bwd', 0), blockOf(fig, 'bwd', -1), chipOf(fig, 'bwd')]) {
      await expect(el, scheme).toHaveCSS('stroke', hl);
      await expect(el, scheme).toHaveCSS('stroke-width', '1.5px');
      expect(await style(el, 'fill'), scheme).toBe(ok);
    }
    for (const k of ['fwd', 'wgrad', 'idle'] as const) expect(await style(blockOf(fig, k, 0), 'stroke'), `${scheme} ${k}`).toBe(surface);
    await expect(row('bwd'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('fwd'), scheme).toHaveCSS('background-color', CLEAR);
    for (const k of KEYS) await expect(fig.locator(`.psx__pair--${k}`), `${scheme} ${k}`).toHaveCSS('opacity', k === 'bwd' ? '1' : '0.25');
    for (const k of ['fwd', 'wgrad', 'idle'] as const) await expect(fig.locator(`.psx__set--${k}`), `${scheme} ${k}`).toHaveCSS('opacity', '0.25');
    // 交错：第二个 chunk 的方块半透明，空闲的方块 0.3
    await pointAt(page, chipOf(fig, 'idle'), 'idle', mobile);
    await expect(blockOf(fig, 'idle', 0), scheme).toHaveCSS('stroke', hl);
    await set(fig, 2, 1, 0);
    const c1 = fig.locator('.psx__set--fwd rect.psx__act--c1').first();
    expect([await style(c1, 'fill'), await style(c1, 'fillOpacity')], scheme).toEqual([accent, '0.55']);
    const b1 = fig.locator('.psx__set--bwd rect.psx__act--c1').first();
    expect([await style(b1, 'fill'), await style(b1, 'fillOpacity')], scheme).toEqual([ok, '0.55']);
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.psx svg').evaluate((svg: SVGSVGElement) => {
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
    // 图例的名字不压在色块上
    for (const t of svg.querySelectorAll<SVGTextElement>('text.psx__name')) {
      const b = t.getBBox();
      for (const r of svg.querySelectorAll<SVGRectElement>('rect.psx__chip')) {
        const c = r.getBBox();
        if (b.x < c.x + c.width && c.x < b.x + b.width && b.y < c.y + c.height && c.y < b.y + b.height) out.push(`${t.textContent} 压住色块`);
      }
    }
    return out;
  });
}

test('the figure fits, the lanes and the axis carry their labels, the blocks hold their micro-batch only where they fit, and no label leaves the board or covers another', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.psx__title')).toHaveText('每一级在一步里做什么（GPipe，横轴是时间）');
  await expect(fig.locator('text.psx__lane')).toHaveText(['第 0 级', '第 1 级', '第 2 级', '第 3 级']);
  await expect(fig.locator('text.psx__tick')).toHaveText(['0', '5', '10', '15', '20', '25', '30', '时间（前向 T_F = 1，示意）']);
  await expect(fig.locator('.psx__key text')).toHaveText(['前向 F', '反向（B 和 W 一起）', '空闲']);
  // m = 8、不是交错的调度时每个方块里写着第几个 micro-batch：4 级各 16 个
  await expect(fig.locator('text.psx__mb')).toHaveCount(64);
  await expect(fig.locator('.psx__set--fwd text.psx__mb').first()).toHaveText('0');
  await expect(fig.locator('.psx__set--bwd text.psx__mb').last()).toHaveText('7');
  await expect(fig.locator('.psx__note')).toContainText('m = 8 时 GPipe、1F1B 和 ZB-H1 的方块里写着第几个 micro-batch（从 0 数），交错的方块太窄，不写。');
  for (const [k, p, m, labels] of [[0, 1, 0, 64], [3, 1, 0, 96], [2, 1, 0, 0], [2, 2, 2, 0], [0, 0, 2, 0], [3, 2, 0, 192], [1, 2, 1, 0]] as const) {
    await set(fig, k, p, m);
    const tag = `${k} ${p} ${m}`;
    await expect(fig.locator('text.psx__mb'), tag).toHaveCount(labels);
    expect(await stray(fig), tag).toEqual([]);
  }
  await expect(fig.locator('text.psx__tick')).toHaveText(['0', '10', '20', '30', '40', '50', '60', '时间（前向 T_F = 1，示意）']);
  await expectFiguresFit(page);
});

test('the code is the 手撕 of the page, the page has six questions, and every number in the answers, the prose and the callout is there', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/pipeline_schedules.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def gpipe(p, m):');
  for (const t of ['def one_f_one_b(p, m, split=False):', 'f = min(m, p - r)', 'if len(waiting) > r:', 'def interleaved(p, m, v=2):', 'f = min(v * m, 2 * (p - r - 1) + (v - 1) * p)', 'def simulate(order, dur, v=1):', 'raise ValueError(DEADLOCK)', 'def bubble(runs):', "def peak_in_flight(runs, v=1, last='B'):", 'out.append(Fraction(most, v))'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['fwd', 'bwd', 'wgrad', 'idle']);
  for (const t of ['def _check_pm', 'def _check_inter', 'def _check_order', 'def _js', 'def _num', 'def _int', 'def run', 'def closed_form', 'def micro_batches', 'def p2p_bytes', 'def figure_readouts', 'DEADLOCK =', 'DURATIONS']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="pipe-${id}"]`);
  const item = (id: string, label: string) => q(id).locator('.answer__body li').filter({ hasText: label });
  const has = async (loc: Locator, texts: readonly string[], maths: readonly string[] = []) => {
    for (const s of texts) await expect(loc, s).toContainText(s);
    for (const s of maths) await tex(loc, s);
  };
  // 对比题：每一条答案里的数钉在它自己的那一条上
  await expect(q('compare').locator('.qi__fig')).toHaveCount(1);
  await expect(q('compare').locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await has(item('compare', '在图上看。'), [
    'GPipe 一步 117，每级空 21，占一步的 17.9%，是理想时间',
    '的 7/32，每级都存 32 个',
    '1F1B 的一步、空闲一样，第 0 级存 8 个，往后每级少一个，最后一级 1 个',
    '交错 1F1B 一步 106.5，每级空 10.5，占 9.86%，是理想时间的 7/64，第 0 级存 11.5 个（一个 chunk 算半个），最后一级 4.5 个',
    'ZB-H1 一步 103，每级空 7，占 6.80%，是理想时间的 7/96，每级都存 8 个',
    '拖回 8，GPipe 每级空的还是 21，占一步的 46.7%；交错的第 0 到 3 级都是 8 个',
  ]);
  await expect(texOf(item('compare', '在图上看。'), '3m = 96')).toHaveCount(1);
  await has(item('compare', 'GPipe 和 1F1B。'), ['第 0 级只有 GPipe 的 1/4', '2104.04473 v5 §2.2.1 用 PipeDream-Flush']);
  await has(item('compare', '交错。'), ['个 micro-batch 的激活', '§5.3.2 在 96 张卡上比较 GPT-3 175B 的吞吐（图 12）', '（论文没画出这一组）'], ['m \\ge 2p', '(p - 1)/v', 'm = p']);
  await has(item('compare', '峰值激活和 1F1B 一样'), ['峰值不变', '（还要 micro-batch 够多）'], ['(i - 1)M_W', 'M_W < M_B', '(2p - 1)M_B']);
  await has(item('compare', '怎么选。'), ['见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页'], ['N_{\\text{DP}}\\,b']);
  // 计算题
  await has(item('calc', 'micro-batch 数。'), ['是 '], ['m = 512/16 = 32']);
  await has(item('calc', '按这里的记账'), ['还占一步的 17.9%'], ['(p - 1)/m = 7/32 = 21.875\\%', 'm + p - 1 = 39', '7/39 = 17.9\\%', 'M \\ge 4K']);
  await has(item('calc', '本页算的）'), [], ['(p - 1)/(vm) = 7/64 = 10.9375\\%', '7/71 = 9.86\\%', '7/96 = 7.29\\%', '7/103 = 6.80\\%', '3mT_F']);
  await has(item('calc', '将近一半的时间空着'), ['（占 30.4%）', '（占 22.6%）'], ['7/8 = 87.5\\%', '7/15 = 46.7\\%', '7/16 = 43.75\\%', '7/24 = 29.2\\%']);
  await has(item('calc', '点对点传的量。'), ['是 64 MiB（67.1 MB', '共 4 GiB', '8 GiB（§2.2.2）', '8 MiB', '§5.7 在 96 张 A100 上用交错的调度测 GPT-3 175B', '吞吐最多高 11%'], ['bsh = 1\\times4096\\times8192 = 2^{25}', 'bsh/t']);
  // bubble 题：每一条的数和说法钉在它自己的那一条上
  await has(item('bubble', 'bubble。'), ['2104.04473 v5 §2.2：', '（§2.2.1）'], ['t_{pb} = (p - 1)(t_f + t_b)', '(p - 1)/(m + p - 1)', 'O((K - 1)/(M + K - 1))']);
  await has(item('bubble', '1F1B。'), ['torch 2.12.0 和 2.15.0', '1B1F', '1806.03377 v1 §3.3 说开头由输入的那一级先收下', '2401.10241 v1 §2 说每一级通常比后一级多做一个前向'], ['\\min(m, p - r)']);
  await has(item('bubble', '为什么一样大。'), ['（本页的读法）', '一步用时、每级空闲都一样']);
  await has(item('bubble', 'GPipe 怎样省激活。'), ['1811.06965 v5 §2.3：'], ['O\\big(mb + \\tfrac{L}{p}\\,b\\big)', 'O(mbL)', 'M \\ge 4K']);
  await has(item('bubble', '追问：为什么热身是'), ['一步从 33 变成 54', '一步还是 33，每级多存一个', '（本页的读法）', '（本页的测试核对）']);
  // zero bubble 题
  await has(item('zero-bubble', '拆开反向。'), ['2401.10241 v1 §1：', '什么时候做都行（§2）']);
  await has(item('zero-bubble', 'ZB-H1。'), ['ZB1P', '本页的测试核对', '（本页的规则，要'], ['(p - 1)(T_F + T_B + T_W)', '(p - 1)(T_F + T_B - T_W)', 'T_W < T_F < T_B']);
  await has(item('zero-bubble', '显存。'), ['§2.3：', '本页的图把只等 W 的 micro-batch 也算一个'], ['M_B = sb(34h + 5as)', 'M_W = 32sbh', '(p - i + 1)M_B + (i - 1)M_W', 'pM_B']);
  await has(item('zero-bubble', 'ZB-H2。'), ['§2.2：', '§4 把事先的同步换成事后的校验'], ['(2p - 1)M_B']);
  await has(item('zero-bubble', 'ZB-V。'), ['§6：', '论文说约是 ZB-H2 的一半', '要求每张卡正好两个 stage'], ['2p']);
  await has(item('zero-bubble', '实测。'), ['最多比 1F1B 高 23%', '最多高 31%', '1.5B 到 28.3B', '7% 到 55%', '1F1B 的 1/2', '降到 1/3 时吞吐相当', '代价只是级间的通信翻倍', '最多 32 张 A100（4 个节点', '和 GPT-3 类似的模型的吞吐', '不训到收敛']);
  // DualPipe 题
  await has(item('dualpipe', '问题。'), ['2,048 张 H800（每个节点 8 张）', '16 路流水线并行、跨 8 个节点的 64 路专家并行', '约为 1:1']);
  await has(item('dualpipe', '做法。'), ['20 个 SM', '8 个 PP rank、20 个 micro-batch', '（图 4）']);
  await has(item('dualpipe', '表 2。'), ['（本页换算的，测试核对）', '只多'], ['(PP - 1)(F + B)', '(PP - 1)(F + B - 2W)', '(\\tfrac{PP}{2} - 1)(F\\&B + B - 3W)', 'PP + 1', '1/PP', 'T_B + T_W']);
  await has(item('dualpipe', 'Chimera。'), ['1.16 到 2.34 倍', '最多降到原来的一半', '13 亿参数的 GPT-2', '2,048 个 GPU 节点']);
  await has(item('dualpipe', '什么时候值得用。'), ['ScheduleDualPipeV', 'torch 2.12.0 和 2.15.0'], ['2p']);
  await has(item('dualpipe', '追问：能不能不 flush'), ['最多是数据并行的 5 倍', '最多提高到 20 倍、最终的精度相近', '64 张 V100 上、38 亿参数', '（5 位作者，只看了摘要）', '最多 100 亿参数']);
  for (const s of ['摘要说，PipeDream-2BW 不管流水线多深', '摘要说，延迟一步时退化多少主要看优化器', '摘要说，它还提出一种和优化器无关'])
    await expect(item('dualpipe', '追问：能不能不 flush'), s).toContainText(s);
  // 手撕题：答案里的代码、要点和怎样验证
  await has(item('handwrite', '代码。'), ["def peak_in_flight(runs, last='B'):", "raise ValueError('deadlock')"]);
  await has(item('handwrite', '要点。'), ['Fraction', 'sorted'], ['cp + r', 't_f/v']);
  await has(item('handwrite', '怎样验证。'), ['每个顺序里每个动作恰好一次；', '取 1、2、3、4、8，', '取 1 到 5、8、16 时每个动作都在它能开始的最早时刻开始', 'torch 2.12.0、2.15.0'], ['p = 1', 'm = 1']);
  const article = page.locator('.prose');
  await has(article, [
    '见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。',
    '见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。',
    '见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。',
    '见「ZeRO-1/2/3 与 FSDP」那一页。',
    '2104.04473 v5 §3.2 的 Takeaway #1',
    '一步 33，每级空 9，占一步的 27.3%，是理想时间',
    '每级最多存 4、3、2、1 个；交错 1F1B 一步 28.5，每级空 4.5；ZB-H1 一步 27，每级空 3，是 1F1B 的三分之一，每级都存 4 个',
    '图是示意：前向',
    'DualPipe 不在图里，2412.19437 v2 用图 5 的一个例子（8 个 PP rank、20 个 micro-batch）画出整个调度。',
    '124 层的量（本页的测试用模拟核对）',
    '本页的 ZB-H1 规则',
    '§3.3.1 算的是不开张量并行、卡数不变的情形',
    '本页按这个排法算的，测试核对',
    '占一步的比例离四舍五入的中点最近的是',
    '（ZB-H2 还要 micro-batch 够多）',
    '本页「手撕」一节的代码里对应的那一行也亮',
    '交错 1F1B 的第二个 chunk 画得淡一些',
    '报错信息里的数用文件开头的 _js 照 TypeScript 的 String 打印。',
    '多一个时一步不变，每级多存一个、最多',
    '时第 0 到 2 级被',
    '（p2p_bytes 的每个元素的字节数也换成 1 和 4 核对）',
    '（读单元测试里的那张表和 lib 的常数来比），守卫和错误信息一样（每一句也在 lib 里找',
  ], ['t_{pb} &= (p - 1)(t_f + t_b)', '\\frac{t_{pb}}{t_{id}} &= \\frac{p - 1}{m}', '\\frac{t_{pb}^{\\text{int}}}{t_{id}} &= \\frac1v\\cdot\\frac{p - 1}{m}', 'L\\Big(1 + \\frac{p - 1}{pv}\\Big)', '\\text{ZB-H1} &= (p - 1)(T_F + T_B - T_W)', 'm = \\frac{\\text{全局 batch}}{N_{\\text{DP}}\\,b}', '\\min(vm, 2(p - r - 1) + (v - 1)p)', 'vm = 16', '7/39 = 17.948\\ldots\\%']);
  // 速览：PP 第一次出现时写全称，交错的第一级只在 m ≥ 2p 时多存，1F1B 热身以后先反向
  for (const t of ['然后一个反向、一个前向交替。', 'all-to-all、流水线并行（PP）的通信重叠起来']) await expect(page.locator('#overview'), t).toContainText(t);
  await tex(page.locator('#overview'), 'm \\ge 2p');
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['(p − 1)/m', '1/v', '1/3']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
  // PP 的详解就是本页
  await expect(page.locator('#gl-pp')).toContainText('Pipeline Parallelism · 流水线并行');
  await expect(page.locator('#gl-pp .gl-pop__link')).toHaveCount(0);
});

test('the notation names the clashes with six pages, and those pages name this one', async ({ page }) => {
  await page.goto(URL);
  const note = page.locator('.prose p').filter({ hasText: '记号。' });
  await expect(note).toHaveCount(1);
  for (const s of [
    '「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页照 2205.05198 把交错的 chunk 数记作',
    '（论文的 interleaving stages，就是本页的',
    '「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页的',
    '是 MLP 的第二个矩阵',
    '「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的',
    '「ZeRO-1/2/3 与 FSDP」那一页的',
    '是每个参数的优化器状态占的字节数',
    '「参数量与 FLOPs（6ND）」那一页的',
    '「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页的',
    '的动作里 B 是整个反向，I 是对输入的梯度，W 是对权重的梯度',
    '它的代码里',
    '是 ring 的第几轮，分步图里的',
    '是参数分片。',
    '是 Ring Attention 论文记的带宽。',
    '「大规模训练的容错：checkpoint 间隔、异步保存、弹性与掉队者」那一页的',
    '是整个任务平均多久出一次故障，',
  ])
    await expect(note, s).toContainText(s);
  for (const s of ['N_{\\text{DP}}', 'N_{\\text{DP}}\\,b\\,m', 'T_B + T_W', 'F\\&B', 't_{pb}', 't_{id}', 'PP']) await tex(note, s);
  // 别的页的「记号」点名本页的那半句：按每一个分句钉
  const CASES = [
    ['distributed/activation-recompute/', `${TITLE}照 Megatron 的写法把交错的 chunk 数记作`, ['、一步的 micro-batch 数记作', '引 GPipe 论文的式子时把级数记作', '只用作 DeepSeek-V3 技术报告表 2 里一个完整的反向 chunk 的时间，不把全局 batch 的大小记作'], []],
    ['distributed/activation-recompute/', `四种调度怎样排、每级最多同时存几个 micro-batch 的激活，见${TITLE}，那一页把交错的 chunk 数记作`, [], []],
    ['distributed/tensor-parallel/', `${TITLE}的`, ['是一条流水线一步的 micro-batch 数', '只用在 DeepSeek-V3 技术报告的表 2 里，是一个完整的反向 chunk 的时间（全局 batch 写成文字）', '也是流水线的级数'], []],
    ['distributed/collectives-ddp/', `${TITLE}的`, ['是级的序号', '是 GPipe 论文里的 micro-batch 数（v1 到 v4 记作', '是一级上前向、对输入的梯度、对权重的梯度的时间'], ['T_F', 'M_B']],
    ['distributed/zero-fsdp/', `${TITLE}的`, ['是 GPipe 论文里的级数', '在那一页记作', '是 DeepSeek-V3 技术报告表 2 里对权重的梯度那部分的时间，不是本页分步图里的参数分片'], ['N_{\\text{DP}}']],
    ['distributed/fault-tolerance/', `${TITLE}的`, ['是为一个 B、一个 W 存的激活，', '是 GPipe 论文里的 micro-batch 数。'], ['M_B']],
  ] as const;
  for (const [p, text, clauses, maths] of CASES) {
    await page.goto(p);
    const para = page.locator('.prose p').filter({ hasText: text });
    await expect(para, `${p} ${text}`).toHaveCount(1);
    for (const c of clauses) await expect(para, `${p} ${c}`).toContainText(c);
    for (const s of maths) await tex(para, s);
  }
  await page.goto('distributed/collectives-ddp/');
  await expect(page.locator('#interview li').filter({ hasText: `（流水线并行，见${TITLE}）` })).toHaveCount(1);
});

test('activation-recompute, context-parallel, expert-parallel and parallelism-planning list it as related both ways, activation-recompute points here, and it is the fifth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['activation-recompute', 'context-parallel', 'expert-parallel', 'parallelism-planning']);
  await page.goto('distributed/activation-recompute/');
  await expect(page.locator('#related a[href$="distributed/pipeline-parallel/"]')).toHaveCount(1);
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 5)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel', 'activation-recompute', 'pipeline-parallel']);
  await expect(page.locator('article[data-topic="pipeline-parallel"]')).toContainText('6 道面试题 · 含手撕');
});
