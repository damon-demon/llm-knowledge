import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/context-parallel/';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const TITLE = '「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页';
const WINDOW = ['2612.04363', '2606.08476', '2609.33133', '2607.01817', '10.1007/s44443-026-00910-4'] as const;
const KINDS = ['full', 'diag', 'skip'] as const;
const LINES = {
  skip: "if kind == 'skip':",
  full: 'o_b, l_b = block_attention(*args)',
  diag: 'o_b, l_b = block_attention(*args, qp, pos[src][kb])',
  ring: 'kv = [kv[(r - 1) % n] for r in range(n)]',
} as const;
const TITLES = ['① 两种切法：每卡两块 query', '② 第 1 轮：先算自己的 K、V', '③ 第 2 轮：按顺序切时 GPU 0 空等', '④ 第 3 轮：按顺序切时空等的卡多了一张', '⑤ 第 4 轮：传了 3 次，算完'] as const;
/** 每一步的读数（和 src/lib/cp-ring.ts 的 crReadouts、单元测试的表一样） */
const READS: Record<string, string>[] = [
  { 'full-c-sum': '1 / 5 / 9 / 13', 'full-h-sum': '7 / 7 / 7 / 7', 'diag-c-sum': '2 / 2 / 2 / 2', 'diag-h-sum': '2 / 2 / 2 / 2', 'skip-c-sum': '13 / 9 / 5 / 1', 'skip-h-sum': '7 / 7 / 7 / 7', 'work-c': '2 / 6 / 10 / 14', 'work-h': '8 / 8 / 8 / 8', 'time-c': '14', 'time-h': '8' },
  { src: '0 / 1 / 2 / 3', 'full-c': '1 / 1 / 1 / 1', 'full-h': '1 / 1 / 1 / 1', 'diag-c': '2 / 2 / 2 / 2', 'diag-h': '2 / 2 / 2 / 2', 'skip-c': '1 / 1 / 1 / 1', 'skip-h': '1 / 1 / 1 / 1', 'full-c-sum': '1 / 1 / 1 / 1', 'full-h-sum': '1 / 1 / 1 / 1', 'work-c': '2 / 2 / 2 / 2', 'work-h': '2 / 2 / 2 / 2', 'time-c': '2', 'time-h': '2' },
  { src: '3 / 0 / 1 / 2', 'full-c': '0 / 4 / 4 / 4', 'full-h': '2 / 2 / 2 / 2', 'diag-c': '0 / 0 / 0 / 0', 'skip-c': '4 / 0 / 0 / 0', 'skip-h': '2 / 2 / 2 / 2', 'full-c-sum': '1 / 5 / 5 / 5', 'full-h-sum': '3 / 3 / 3 / 3', 'work-c': '2 / 6 / 6 / 6', 'work-h': '4 / 4 / 4 / 4', 'time-c': '6', 'time-h': '4' },
  { src: '2 / 3 / 0 / 1', 'full-c': '0 / 0 / 4 / 4', 'full-h': '2 / 2 / 2 / 2', 'skip-c': '4 / 4 / 0 / 0', 'skip-h': '2 / 2 / 2 / 2', 'full-c-sum': '1 / 5 / 9 / 9', 'full-h-sum': '5 / 5 / 5 / 5', 'work-c': '2 / 6 / 10 / 10', 'work-h': '6 / 6 / 6 / 6', 'time-c': '10', 'time-h': '6' },
  { src: '1 / 2 / 3 / 0', 'full-c': '0 / 0 / 0 / 4', 'full-h': '2 / 2 / 2 / 2', 'skip-c': '4 / 4 / 4 / 0', 'skip-h': '2 / 2 / 2 / 2', 'full-c-sum': '1 / 5 / 9 / 13', 'full-h-sum': '7 / 7 / 7 / 7', 'diag-c-sum': '2 / 2 / 2 / 2', 'work-c': '2 / 6 / 10 / 14', 'work-h': '8 / 8 / 8 / 8', 'time-c': '14', 'time-h': '8' },
];

/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);
/** 答案里加粗标题是 label 的那一条（正好一条） */
const item = async (q: Locator, label: string) => {
  const li = q.locator('.answer__body li').filter({ has: q.page().locator('strong', { hasText: new RegExp(`^${label.replace(/[?？()（）]/g, '\\$&')}$`) }) });
  await expect(li, label).toHaveCount(1);
  return li;
};
const has = async (loc: Locator, texts: readonly string[], maths: readonly string[] = []) => {
  for (const s of texts) await expect(loc, s).toContainText(s);
  for (const s of maths) await tex(loc, s);
};

/** 按按钮：触屏上点按 */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 5`);
  return fig;
}

/** 指着一个接指针的形状里面的一点：先看 elementFromPoint 落在它自己身上，再悬停或点按 */
async function pointAt(page: Page, el: Locator, mobile: boolean, where: 'centre' | 'lower' | 'upper' = 'centre') {
  await el.evaluate((e) => e.scrollIntoView({ block: 'center' }));
  const xy = await el.evaluate((e, w) => {
    const r = e.getBoundingClientRect();
    const [fx, fy] = w === 'centre' ? [0.5, 0.5] : w === 'lower' ? [0.25, 0.75] : [0.75, 0.25];
    return { x: r.left + fx * r.width, y: r.top + fy * r.height };
  }, where);
  const own = await el.evaluate((e, p) => document.elementFromPoint(p.x, p.y) === e, xy);
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
  return own;
}

/** 画板里的字：都在画板里、互不相压，条右边的数不压在条上 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.crx svg').evaluate((svg: SVGSVGElement) => {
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
    for (const t of svg.querySelectorAll<SVGTextElement>('text.crx__val, text.crx__gpu')) {
      const b = t.getBBox();
      for (const r of svg.querySelectorAll<SVGGraphicsElement>('.crx__hit')) {
        const c = r.getBBox();
        if (b.x < c.x + c.width && c.x < b.x + b.width && b.y < c.y + c.height && c.y < b.y + b.height) out.push(`${t.textContent} 压住接指针的形状`);
      }
    }
    return out;
  });
}

test('the stepper walks the totals and the ring’s four rounds: counter, data-step, title, aria-label, cell states and every readout at every step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expect(fig).toHaveAttribute('aria-label', '因果 Ring Attention：4 张卡、序列切成 8 块，按顺序切和头尾配对并排，一轮一轮看每卡算哪些块');
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let s = 0; s < 5; s++) {
    if (s > 0) await press(next, mobile);
    await expect(fig.locator('.viz-stepper__count'), `${s}`).toHaveText(`${s + 1} / 5`);
    await expect(fig.locator('.viz-stepper__title'), `${s}`).toHaveText(TITLES[s]);
    await expect(fig.locator('.crx'), `${s}`).toHaveAttribute('data-step', String(s));
    const rd = READS[s];
    await expect(fig.locator('.crx svg'), `${s}`).toHaveAttribute('aria-label', `Ring Attention 第 ${s + 1} 步，${TITLES[s]}；每卡${s === 0 ? '一共' : '累计'}的计算量（对角块记 1/2），按顺序切 ${rd['work-c']}，头尾配对 ${rd['work-h']}；每轮等最忙的卡，共 ${rd['time-c']}\u00a0块和 ${rd['time-h']}\u00a0块的时间`);
    // 「GPU」和它的号、轮数和「轮」之间是不断行的空格（手机上不拆开）
    if (s > 0) expect(await fig.locator('.crx__row-read[data-hl="ring"]').textContent(), `${s}`).toBe(`第 ${s}\u00a0轮，GPU\u00a00 到 GPU\u00a03 手里的 K、V 来自 GPU\u00a0${rd.src}`);
    for (const [k, v] of Object.entries(rd)) await expect(fig.locator(`[data-v="${k}"]`), `${s} ${k}`).toHaveText(v);
    // 每张网格 64 格：28 个整块、8 个对角块、28 个不用算的块
    await expect(fig.locator('.crx__cell--full'), `${s}`).toHaveCount(56);
    await expect(fig.locator('.crx__cell--diag'), `${s}`).toHaveCount(16);
    await expect(fig.locator('.crx__cell--skip'), `${s}`).toHaveCount(56);
    if (s === 0) {
      await expect(fig.locator('.crx__cell.crx__st--all')).toHaveCount(128);
      await expect(fig.locator('[data-v="src"]')).toHaveCount(0);
    } else {
      // 每轮每卡拿到一张卡的两块 K、V，对自己的两块 query：每张网格 16 格
      await expect(fig.locator('.crx__cell.crx__st--now'), `${s}`).toHaveCount(32);
      await expect(fig.locator('.crx__cell.crx__st--done'), `${s}`).toHaveCount(32 * (s - 1));
      await expect(fig.locator('.crx__cell.crx__st--todo'), `${s}`).toHaveCount(32 * (4 - s));
      // 本轮拿到但不用算的块（虚线框）：按顺序切 4、4、8、12，头尾配对 4、8、8、8
      await expect(fig.locator('.crx__cell--skip.crx__st--now'), `${s}`).toHaveCount([8, 12, 16, 20][s - 1]);
    }
  }
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its kind of block in both grids and the bars, and its readout row', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await stepTo(page, 1, mobile);
  const code = page.locator(CODE);
  for (const key of ['full', 'diag', 'skip', 'ring'] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator(`.crx__row-read[data-hl="${key}"]`), key).toHaveAttribute('data-hl-on', '');
    if (key !== 'ring') await expect(fig.locator(`.crx__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    // 一组形状（或没有）、一行读数和代码那一行
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(key === 'ring' ? 2 : 3);
    for (const p of ['g0', 'g1', 'g2', 'g3', 'now', 'done', 'todo']) await expect(fig.locator(`.crx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', '0.25');
    for (const k of KINDS) await expect(fig.locator(`.crx__pair--${k}`), `${key} ${k}`).toHaveCSS('opacity', k === key ? '1' : '0.25');
    await expect(fig.locator('.crx__pair--held'), key).toHaveCSS('opacity', key === 'skip' ? '1' : '0.25');
  }
});

test('every kind of shape takes the pointer on its own visible extent and lights its set in --link-hl, in both themes; a second tap turns it off', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeWidth' | 'strokeDasharray' | 'pointerEvents') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto(URL);
    const fig = await stepTo(page, 1, mobile);
    const [accent, ok, latent, text, muted, hl] = await Promise.all(['--accent', '--ok', '--viz-latent', '--text', '--viz-muted', '--link-hl'].map((t) => tokenColor(page, t)));
    // 四张卡的颜色：格子、条和行号旁的色块
    for (const [g, c] of [[0, accent], [1, ok], [2, latent], [3, text]] as const) {
      expect(hl, `${scheme} g${g}`).not.toBe(c);
      for (const sel of [`.crx__cell--full.crx__g${g}`, `.crx__cell--diag.crx__g${g}`, `.crx__bar.crx__g${g}`, `.crx__chip.crx__g${g}`]) expect(await style(fig.locator(sel).first(), 'fill'), `${scheme} ${sel}`).toBe(c);
    }
    expect(await style(fig.locator('.crx__cell--skip').first(), 'fill'), scheme).toBe('none');
    expect(await style(fig.locator('.crx__cell--skip:not(.crx__st--now)').first(), 'stroke'), scheme).toBe(muted);
    expect(await style(fig.locator('.crx__cell--skip.crx__st--now').first(), 'strokeDasharray'), scheme).toBe('2px, 2px');
    // 看得见的形状和字不接指针，透明的形状接，而且不描边
    for (const sel of ['.crx__cell--full', '.crx__cell--diag', '.crx__cell--skip', '.crx__bar', '.crx__chip', '.crx__swatch', 'text.crx__num', 'text.crx__val', 'text.crx__name', 'text.crx__title']) expect(await style(fig.locator(sel).first(), 'pointerEvents'), sel).toBe('none');
    const hits = fig.locator('.crx__hit');
    await expect(hits).toHaveCount(56 + 8 + 16 + 8 + 56);
    for (const n of [0, 60, 100]) {
      expect(await style(hits.nth(n), 'pointerEvents'), `${n}`).toBe('all');
      expect(await style(hits.nth(n), 'strokeWidth'), `${n}`).toBe('0px');
    }
    const hit = (kind: string, n: number) => fig.locator(`.crx__set--${kind} .crx__hit`).nth(n);
    // 相邻两次指的 key 都不一样（触屏上再点一次同一个 key 会取消，换一步时也接着上一步的最后一个）：左边的整块、两张网格的对角块、虚线框、两种条、右边的整块
    const TARGETS = [
      ['full', hit('full', 0), 'centre'],
      ['diag', hit('diag', 0), 'lower'],
      ['skip', hit('skip', 0), 'centre'],
      ['full', hit('full', 63), 'centre'],
      ['diag', hit('diag', 23), 'centre'],
      ['skip', hit('skip', 55), 'centre'],
      ['full', hit('full', 28), 'centre'],
      ['diag', hit('diag', 15), 'lower'],
    ] as const;
    // 每一步都指一遍：从第 2 步走到第 5 步（ring 的 4 轮），再退回第 1 步（一共要算的）
    const next = fig.getByRole('button', { name: '下一步 →' });
    const prev = fig.getByRole('button', { name: '← 上一步' });
    for (const [n, step] of [1, 2, 3, 4, 0].entries()) {
      if (step === 0) for (let i = 0; i < 4; i++) await press(prev, mobile);
      else if (n > 0) await press(next, mobile);
      await expect(fig.locator('.viz-stepper__count'), `${scheme} ${step}`).toHaveText(`${step + 1} / 5`);
      for (const [i, [kind, el, where]] of TARGETS.entries()) {
        const at = `${scheme} 第 ${step + 1} 步 ${i} ${kind}`;
        expect(await pointAt(page, el, mobile, where), at).toBe(true);
        await expect(fig.locator(`.crx__set--${kind}`), at).toHaveAttribute('data-hl-on', '');
        await expect(fig.locator('.crx__set[data-hl-on]'), at).toHaveCount(1);
        await expect(fig.locator(`.crx__row-read[data-hl="${kind}"]`), at).toHaveAttribute('data-hl-on', '');
        await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), at).toContainText(LINES[kind]);
        for (const sel of ['.crx__cell', ...(kind === 'skip' ? [] : ['.crx__bar'])]) {
          const lit = fig.locator(`.crx__set--${kind} ${sel}`).first();
          expect(await style(lit, 'stroke'), `${at} ${sel}`).toBe(hl);
          expect(await style(lit, 'strokeWidth'), `${at} ${sel}`).toBe('1.5px');
          expect(await style(lit, 'strokeDasharray'), `${at} ${sel}`).toBe('none');
        }
        expect(await style(el, 'strokeWidth'), at).toBe('0px');
        expect(await style(el, 'stroke'), at).toBe('none');
      }
      // 对角块的右上半不接指针（那一半不算）
      const diag = hit('diag', 3);
      await diag.evaluate((e) => e.scrollIntoView({ block: 'center' }));
      const upper = await diag.evaluate((e) => {
        const r = e.getBoundingClientRect();
        return document.elementFromPoint(r.left + 0.85 * r.width, r.top + 0.15 * r.height)?.closest('.crx__set--diag') ?? null;
      });
      expect(upper, `${scheme} ${step}`).toBeNull();
    }
    if (mobile) {
      // 再点一次同一个对角块：全部取消
      expect(await pointAt(page, hit('diag', 15), mobile, 'lower'), scheme).toBe(true);
      await expect(page.locator('[data-hl-on]'), scheme).toHaveCount(0);
    }
  }
});

test('the figure fits and no label leaves the board, covers another or sits on a shape at every step', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  await expect(fig.locator('text.crx__title')).toHaveText(['按顺序切', '头尾配对', '每卡的计算量（整块记 1，对角块记 1/2）']);
  await expect(fig.locator('text.crx__name')).toHaveText(['GPU 0', 'GPU 1', 'GPU 2', 'GPU 3', '整块', '对角块', '不用算', '本轮在算', '之前的轮', '还没轮到', '拿到但不用算']);
  await expect(fig.locator('.crx__note')).toContainText('示意：4 张卡、序列切成 8 块，每格是一块 query 对一块 key 的分数');
  for (const t of ['要算的格子和条的颜色同它。', '后面淡一些的一段是对角块（每块记 1/2）。', '时间只数计算、不算传输', 'Llama 3 先 all-gather K、V，不绕环；Ulysses 和 Striped Attention 都不在图里。'])
    await expect(fig.locator('.crx__note'), t).toContainText(t);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let s = 0; s < 5; s++) {
    if (s > 0) await next.click();
    await expect(fig.locator('.crx')).toHaveAttribute('data-step', String(s));
    expect(await stray(fig), `${s}`).toEqual([]);
    await expect(fig.locator('text.crx__val')).toHaveText(READS[s]['work-c'].split(' / ').concat(READS[s]['work-h'].split(' / ')));
  }
  await expectFiguresFit(page);
});

test('the code is the 手撕 of the page, the page has five questions, and every number in the answers is there, item by item', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/context_parallel.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def contiguous_layout(n):');
  for (const t of ['return [[r, 2 * n - 1 - r] for r in range(n)]', "return 'diag' if kc == qc else 'skip'", 'out = np.logaddexp(lse, lse_new)', 'return w * o + w_new * o_new, out', 'def ring_attention(q, k, v, layout, causal=True, log=None):', 'def ulysses_all_to_all(shards, log=None):', 'def ulysses_all_to_all_inverse(parts, log=None):'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前的 def 一行
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['skip', 'full', 'diag', 'ring']);
  for (const t of ['def figure_readouts', 'def _js', 'def _num', 'def _check_shards', 'def _check_heads', 'def _check_seq', 'def all_to_all', 'def ulysses_attention', 'def causal_pairs', 'def ring_kv_elements', 'def overlap_block', 'def attention(', 'class Log', 'def _check_gpus', 'def _check_chunks', 'def _check_qkv', 'def _check_ring', 'def unshard', 'def ulysses_elements']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['手撕', 1]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="cp-${id}"]`);

  const cmp = q('compare');
  await expect(cmp.locator('.qi__fig')).toHaveCount(1);
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await has(await item(cmp, '在图上看。'), ['（示意，4 张卡、8 块）', '第 3 步按顺序切时 GPU 0 拿到的 4 块都在上三角，', '按顺序切每卡 1 / 5 / 9 / 13 个整块，头尾配对每卡 7 个，两种切法每卡都有 2 个对角块。', '依次是 0 / 1 / 2 / 3、3 / 0 / 1 / 2、2 / 3 / 0 / 1、1 / 2 / 3 / 0', '4 轮传 3 次', '拿到但不用算的是 4 / 0 / 0 / 0，第 4、5 步空等的卡多到 2 张、3 张', '按顺序切要 14 块的时间，头尾配对 8 块']);
  await has(await item(cmp, 'Megatron 的序列并行。'), ['（2205.05198 v1 §4.2.2）', '一层的前向 2 次 all-gather、2 次 reduce-scatter', '本页按张量并行那一页的式子取前向的一半'], ['4\\frac{t-1}{t}sh']);
  await has(await item(cmp, 'Ulysses。'), ['（2309.14509 v2 §3.1）', '论文 §3.2 说每条链路的量是', '（本页推的）', '正好是它的 1/8，论文说 Megatron 的是', '倍。限制是 head 数'], ['a/N', '4sh/N', '4Nh/P', '4\\frac{N-1}{N^2}sh', 'N = t = 8', '3.5sh', '0.4375sh']);
  // P 是卡数，在它写的 4Nh/P 之后单独出现两次（「P 是卡数」和「P 倍」）
  await expect((await item(cmp, 'Ulysses。')).locator('annotation[encoding="application/x-tex"]').filter({ hasText: /^P$/ })).toHaveCount(2);
  await has(await item(cmp, 'Ring Attention。'), ['（2310.01889 v4 §3、算法 1）', '（本页的数法：最后一轮收到的不再往下传；算法 1 的循环写的是', '轮、每轮之后都传）', '论文附录的代码记的是还没归一化的分子、分母和每行的最大值', '和 all-gather K、V 一样多'], ['2\\frac{N-1}{N}sh_{kv}', '1.75sh']);
  await has(await item(cmp, '怎么组合。'), ['2405.07719 v5 §3 把卡排成二维', 'Ulysses 是 8 次 all-to-all', 'Ring 是点对点的 4 份', '6 次 all-gather 和 4 次 reduce-scatter，共 10 份', '（2407.21783 v3 §3.3.2，见计算题）'], ['8/N']);

  const rm = q('ring-merge');
  await has(await item(rm, '合并。'), ['split-KV 的合并是同一个式子', 'torch 2.12.0 和 2.15.0', '代数上一样（本页推的，测试按数核对）'], ['\\mathrm{lse} = \\log(e^{\\mathrm{lse}_1} + e^{\\mathrm{lse}_2})', 'o - \\sigma(\\mathrm{lse}_b - \\mathrm{lse})(o - o_b)', '\\mathrm{lse} - \\log\\sigma(\\mathrm{lse} - \\mathrm{lse}_b)']);
  await has(await item(rm, '为什么对。'), ['2310.01889 v4 §3 说这是内层循环对 K、V 块的置换不变性', '更早的 2105.13120 v3 也沿环传 K、V，但先传 K 算出整行的分数、再传 V']);
  await has(await item(rm, '因果。'), ['算出来是 0/0', '两块这样的合并起来是 nan', '（本页的写法）'], ['(0, -\\infty)']);
  await has(await item(rm, '藏住传输。'), ['A100 的 312 TFLOPs、NVLink 300 GB/s 时', '表里写 1.0K，再乘上 6 说每卡的序列最短要 6.2K（论文没有推这个 6）', '走 12.5 GB/s 的 InfiniBand 时', '是 24,960，v4 的表 2 印的是 24.5K 和 149.5K', '每卡的块要大一倍（本页推的）'], ['4hc^2', '4ch\\beta', 'c \\ge F\\beta', 'F/B', 'c \\ge 1040']);
  await has(await item(rm, '反向。'), ['论文说反向也一样重叠', '反向总是用 all-to-all 的调用把 dK、dV 发给下一张卡（还是沿环传）']);
  await has(await item(rm, '追问：能不能把传输放进 attention 的 kernel 里？'), ['2026 年的 2612.04363（7 位作者，只看了摘要）：摘要说，', '在双向、流式、因果 prefill 和 chunked prefill 几种负载上，用 2、4、8 张 B200 时，', '13 个开源 CP 库里最快的那个的 1.12、1.23、1.39 倍', '最多降了 15%（双向视频）、28%（流式视频）、35%（图像扩散）和 4% 到 17%（LLM 的 prefill）']);

  const cc = q('causal-calc');
  await expect(cc.locator('.qi__q')).toContainText('131,072 个 token 的序列（2407.21783 v3 表 4）');
  await has(await item(cc, '切块。'), ['32 块，每块 4,096 个 token；两种切法每卡都是 8,192 个 token', '（本页的规则）']);
  await has(await item(cc, '按顺序切。'), ['GPU 0 是 1 个整块，计算量 2；GPU 15 是 61 个，计算量 62，是 GPU 0 的 31 倍', 'GPU 0 是 33,558,528 对，GPU 15 是 1,040,191,488 对'], ['4r + 1']);
  await has(await item(cc, '头尾配对。'), ['每卡都是 31 个整块和 2 个对角块，计算量 32，(query, key) 对都是 536,875,008', '的 1/16'], ['31 - r', 's(s + 1)/2']);
  await has(await item(cc, '时间。'), ['按顺序切是 62，头尾配对是 32，是它的 1.9375 倍', '按顺序切第 1 轮是 2，之后每轮都有卡算 4 个整块', '1,040,191,488 比 536,875,008，约 1.937 倍'], ['2 - 1/N', '2 + 4\\times15 = 62', '2 + 2\\times15 = 32', '4N - 2', '2N']);
  await has(await item(cc, '别的切法。'), ['2311.09431 v1 的 Striped Attention', '（§1）', '最多是 Ring Attention 的 1.45 倍（A100 和 TPUv4），16 个 TPUv4 上 786K 时是 1.65 倍', '它的表 2 里 256K 时 TPUv4 上 3B 的模型是 1.50 倍', '差不多是 GPU 0 的 7 倍（按块数、对角块记半块是 3.5 比 0.5，本页算的）'], ['i \\bmod N']);
  await has(await item(cc, '文档打包。'), ['不一定均衡（本页推的）', '2605.08524 v1 的摘要说', '最多 256 张卡', '1.13 到 2.21 倍']);
  await has(await item(cc, '追问：一条序列里打包了长短不一的文档，或者一个 prompt 带着很多条回答时，CP 还能怎样少传、少等？'), [
    '2026 年的 2606.08476（8 位作者，只看了摘要）：摘要说，',
    '最多是最好的 CP 框架的 1.63 倍',
    '同年的 2609.33133（6 位作者，只看了摘要）：摘要说，',
    '最多 64 个加速器上，平均每步的时间降到动态 CP 的 1/1.18（最多 1/2.23），降到带 prompt 复用的 Megatron ring CP 基线的 1/2.63、不复用的 1/7.08',
    '同年 Journal of King Saud University Computer and Information Sciences 的一篇（doi 10.1007/s44443-026-00910-4，6 位作者，只看了摘要）：摘要说，',
    '归一化吞吐总的几何平均是它实现的基线里最强的那个的 1.93 倍',
  ]);

  const ul = q('ulysses');
  await has(await item(ul, '为什么。'), ['2309.14509 v2 没写这个条件；2405.07719 v5 §3 说 Ulysses 的度不能超过 head 数，2310.01889 v4 §6 也说它受 head 数限制']);
  await has(await item(ul, 'GQA、MQA。'), ['Llama 3 8B 的 KV head 是 8，Ulysses 的度最多 8', '（本页推的，测试在', '代价是每卡收发的 K、V 变成原来的'], ['a_{kv} = 2', 'a_{kv} = 1']);
  // 复制的份数和收发变多的倍数都是 N/a_kv
  await expect((await item(ul, 'GQA、MQA。')).locator('annotation[encoding="application/x-tex"]').filter({ hasText: /^N\/a_\{kv\}$/ })).toHaveCount(2);
  await has(await item(ul, '二维。'), ['Llama 3 8B 要 16 路时，Ulysses 取 8、Ring 取 2']);
  await has(await item(ul, '和张量并行。'), ['2405.07719 v5 §3 说两者冲突', '（本页推的）', '张量并行、Ulysses、Ring、ZeRO 数据并行、流水线并行', '（2407.21783 v3 §3.3.2）'], ['a/t', 'a_{kv}/t']);
  await has(await item(ul, '通信。'), ['2309.14509 v2 §3.2', '2405.07719 v5 §4 说', '这是本页的读法）'], ['1/G', 'a/a_{kv}']);
  await has(await item(ul, '追问：Ulysses 的 all-to-all 和计算能重叠吗？'), ['2026 年的 2607.01817（4 位作者，只看了摘要）：摘要说，', '比 Ulysses 快 10% 到 17.5%，比 Ring Attention 快 5% 到 14.5%，在 Wan2.2 上端到端快 6.8%', '摘要说，理论分析表明收益和通信占的比例正相关', '比例超过 20% 时推荐用']);

  const hw = q('handwrite');
  await expect(hw.locator('.answer__body pre')).toContainText('def ring_attention(q, k, v, n):');
  await expect(hw.locator('.answer__body pre')).toContainText('chunks = [[r, 2 * n - 1 - r] for r in range(n)]');
  await has(await item(hw, '易错。'), ['（结果不变，但和图里每轮的 K、V 来源对不上）'], ['2N - 2 - r']);
  await has(await item(hw, '要点。'), ['每卡开始时手里是自己的 K、V', 'K、V 要带着「来自哪张卡」一起转，才知道这几块 key 的编号。', '同一块是对角块、按全局位置加 mask，在后面的整块不算。', '合并按 lse 加权，第一块直接当状态。', '收到的', '段按序列的顺序拼起来，head 数要能被'], ['(r - j) \\bmod N', 'N - 1']);
  await has(await item(hw, '怎样验证。'), ['float64 下', '到 8、两种切法、每块 1 或 3 个 token', '分数放大到 lse 有 861 时也不溢出', '对角线上和以下的块各算一次，上三角的一块也没算'], ['N = 1', '2.2\\times10^{-15}']);

  // 2026 年 6 月以后的论文只在答案里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(page.locator('.prose'), id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the overview, the prose, the callout and the derivation carry their numbers, formulas, sources and versions', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#overview .stat__v')).toHaveText(['1.75×', '1K', '128K']);
  for (const t of ['（示意，本页的规则，是 2 − 1/N 倍）', '（2310.01889 v4 表 2）', '（2407.21783 v3 §3.3.2、表 4）', '（本页推的）', '2405.07719 v5 §3', 'USP', '"alltoall"']) await expect(page.locator('#overview'), t).toContainText(t);
  const prose = page.locator('.prose');
  await has(prose, [
    '见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。',
    '见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页。',
    '见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。',
    '见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。',
    '见「MHA / MQA / GQA / MLA」那一页。',
    '按顺序切每卡 1 / 5 / 9 / 13 个整块，头尾配对每卡 7 个',
    '按顺序切共 14 块的时间，头尾配对 8 块',
    '图是示意：4 张卡、序列切成 8 块',
    'torch 2.12.0 和 2.15.0 的私有类 _HeadTailLoadBalancer 给的排列也一样',
    '本页读的论文版本是 2105.13120 v3、2205.05198 v1、2309.14509 v2、2310.01889 v4、2311.09431 v1、2405.07719 v5、2407.21783 v3 和 2605.08524 v1。',
    '（2407.21783 写作 CP，2309.14509 写作',
    '的 block size）',
    '「ZeRO-1/2/3 与 FSDP」那一页的',
    '「参数量与 FLOPs（6ND）」那一页的',
    '是 DeepSeek-V3 技术报告表 2 里一个完整的反向 chunk 的时间，',
    '是词表的大小，',
    '是词的编号，',
    '是 MLP 的第二个矩阵。',
    '是 split-KV 的段号（',
    '也是 head 的维度）',
    '是参数量，',
    '是上下文长度，',
    '是隐藏维度，',
    '是 head 数，',
    '是 KV head 数。「MHA / MQA / GQA / MLA」那一页的',
    '是 GQA 的组数；这两页的',
    '都是本页的',
    '也是卡数（数据并行的），',
    '重新切到的小组的卡数，',
    '是分片的编号。',
    '是 ring 的步号，',
    '是 recursive doubling 的步号，',
    '是缓冲区切成的片的序号。',
    '是分成的段数，',
    '是论文附录 A 里的 micro-batch 大小。',
    '是 chunk 的序号，',
    '是级的序号。',
    '是一个 head 的维度（手撕题里',
    '是 token 的序号，',
    '的下标是第几块 key，',
    '是一行里的一个分数（',
    '是已经合并的状态，',
    '是新来的一块，',
    '是 sigmoid。',
    '只在 Ulysses 那道题里，是 2405.07719 v5 说的 GQA 组数，本页读作每组的 query head 数',
    '一条序列、一层的前向，每张卡发出的元素数（本页推的）',
    'A100 的 312 TFLOPs、NVLink 300 GB/s 时',
    '（本页推的）。按 (query, key) 对精确地数',
    '_attention 模块里的 set_rotate_method("alltoall") 换成',
    '这时不加因果 mask 的 attention 会报错',
    '一个 head 时 q、k、v 写成二维也一样，「手撕」题答案里的代码也一样，',
    '每卡发出的元素数是上面 Ring 那一行（V 和 K 一样宽、不一样宽时都对）；',
    '的输出和不切的逐位相等（加不加 mask 都是），',
    '（58 比 10，头尾配对每卡 34；ring 上每卡一块时 GPU 3 和 GPU 0 按块数是 3.5 比 0.5）',
    '每块归哪张卡在',
    '（16 个 token、4 张卡和 8 个 token、2 张卡各一次），不起进程组。',
    '文件开头还有不切的 attention，文件后面还有 unshard（',
    'attention 的激活有一项和序列长度成正比，',
  ], [
    'h_{kv} = h\\,a_{kv}/a',
    'B = 1/\\beta',
    'o_b',
    '\\mathrm{lse}_b',
    '\\sigma',
    'a/a_{kv}',
    '\\text{序列并行} &= 4\\,\\frac{t-1}{t}\\,sh',
    '\\text{Ulysses} &= \\frac{N-1}{N}\\cdot\\frac{s}{N}\\,(2h + 2h_{kv})',
    '\\text{Ring} &= 2\\,\\frac{N-1}{N}\\,s\\,h_{kv}',
    'o &= e^{\\mathrm{lse}_1 - \\mathrm{lse}}\\,o_1 + e^{\\mathrm{lse}_2 - \\mathrm{lse}}\\,o_2',
    '\\frac{4hc^2}{F} \\ge 4ch\\,\\beta \\iff c \\ge F\\beta',
    'F\\beta = 1040',
    '2F\\beta',
    '\\text{按顺序切} &= 2 + 4(N - 1) = 4N - 2',
    '\\text{头尾配对} &= 2 + 2(N - 1) = 2N',
  ]);
  await expect(page.locator('.prose .callout')).toContainText('的 Striped Attention 不在图里。');
  // CP 的详解就是本页，SP 的详解在张量并行那一页
  await expect(page.locator('#gl-cp')).toContainText('Context Parallelism · 上下文并行');
  await expect(page.locator('#gl-cp')).toContainText('attention 要的 K、V 沿环一块一块传过来，或者先 all-gather 再算。');
  await expect(page.locator('#gl-cp .gl-pop__link')).toHaveCount(0);
});

test('tensor-parallel, flash-attention, pipeline-parallel, expert-parallel and parallelism-planning list it as related both ways, tensor-parallel, flash-attention and rope point here, zero-fsdp, collectives-ddp, activation-recompute and pipeline-parallel name its letters in their notation, the SP entry quotes 2309.14509 v2, and it is the sixth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['tensor-parallel', 'flash-attention', 'pipeline-parallel', 'expert-parallel', 'parallelism-planning']);
  const CASES = [
    ['distributed/tensor-parallel/', '.prose', `序列并行只切 attention 以外的部分；attention 本身也分到多张卡上的做法（Ring Attention 按序列切，Ulysses 换成按 head 切），见${TITLE}。`],
    ['distributed/tensor-parallel/', '.prose', `${TITLE}的`],
    ['inference/flash-attention/', '.prose', `上下文并行的 Ring Attention 每收到一块 K、V 也这样合并，见${TITLE}。`],
    ['inference/flash-attention/', '.prose', `${TITLE}的`],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="distributed/context-parallel/"]'), p).toHaveCount(1);
    await expect(page.locator(where).filter({ hasText: text }), `${p} ${text}`).toHaveCount(1);
  }
  await page.goto('distributed/tensor-parallel/');
  await expect(page.locator('.prose p', { hasText: `${TITLE}的` })).toContainText('是 attention 的值投影，');
  await expect(page.locator('.prose p', { hasText: `${TITLE}的` })).toContainText('是 ring 的第几轮，');
  await expect(page.locator('.prose p', { hasText: `${TITLE}的` })).toContainText('是 Ring Attention 论文记的带宽）');
  await expect(page.locator('#gl-sp')).toContainText('DeepSpeed Ulysses 的论文（2309.14509 v2）把自己叫作 DeepSpeed sequence parallelism（§1、图 2）。');
  await page.goto('inference/flash-attention/');
  await expect(page.locator('.prose p', { hasText: `${TITLE}的` })).toContainText('是卡数，序列长度记作');
  await page.goto('distributed/pipeline-parallel/');
  await expect(page.locator('#related a[href$="distributed/context-parallel/"]')).toHaveCount(1);
  // 本页的「记号」点名的四页，它们的「记号」也点名本页
  for (const [p, texts] of [
    ['distributed/zero-fsdp/', ['也是卡数（上下文并行一组里的）', '也是序列长度，', '是 ring 的第几轮，', '是 key 块的编号，', '是每字节的传输时间']],
    ['distributed/collectives-ddp/', ['也是卡数（上下文并行一组里的）', '也是卡的序号，', '是序列长度，', '是 ring 的第几轮，', '是 key 块的编号。']],
    ['distributed/activation-recompute/', ['是上下文并行一组里的卡数', '是 key 块的编号，', '是 Ring Attention 论文记的带宽，', '和本页一样。']],
    ['distributed/pipeline-parallel/', ['是卡的序号，', '是上下文并行一组里的卡数，', '是一块的 token 数', '是每张卡每秒的浮点运算数，', '是 Ring Attention 论文记的带宽']],
  ] as const) {
    await page.goto(p);
    const note = page.locator('.prose p').filter({ hasText: `${TITLE}的` });
    await expect(note, p).toHaveCount(1);
    for (const t of texts) await expect(note, `${p} ${t}`).toContainText(t);
  }
  await page.goto('position-encoding/rope/');
  await expect(page.locator('#related a[href$="distributed/context-parallel/"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi[data-qid="rope-long-context-plan"]')).toContainText(`按序列切分的并行（context parallel，见${TITLE}）`);
  await expect(page.locator('#interview .qi[data-qid="rope-long-context-plan"]')).toContainText('以后讲长上下文的模块会展开');
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 6)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel', 'activation-recompute', 'pipeline-parallel', 'context-parallel']);
  await expect(page.locator('article[data-topic="context-parallel"]')).toContainText('5 道面试题 · 含手撕');
});
