import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/mid-training-annealing/';
const TITLE = '「Mid-training 与退火：最后阶段喂什么数据」那一页';
const CODE = 'figure.ac';
const NAMES = ['单阶段余弦', 'WSD 退火换数据', '分叉短退火'];
const KINDS = ['cosine', 'wsd', 'branch'] as const;
const LINES = {
  cosine: 'return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * t))',
  decay: 'return peak * (total - step) / decay',
  mix: 'return mix_anneal if step >= boundary else mix_main',
} as const;
const panel = (page: Page, kind: string) => page.locator(`.anp[data-anp="${kind}"]`);
/** 维度表第 i 列（不算行名）的三格 */
const column = (page: Page, i: number) =>
  page.locator('figure.cmp tbody tr').evaluateAll((rs, j) => rs.map((r) => r.querySelectorAll('td')[j]?.textContent?.trim()), i);
/** 指到一条线的中点（路径长度的一半处）：电脑上把鼠标移过去，触屏上点一下 */
async function pointAtMiddle(page: Page, path: Locator, mobile: boolean) {
  await path.scrollIntoViewIfNeeded();
  const p = await path.evaluate((el: SVGPathElement) => {
    const q = el.getPointAtLength(el.getTotalLength() / 2);
    const m = el.getScreenCTM()!;
    return { x: q.x * m.a + q.y * m.c + m.e, y: q.x * m.b + q.y * m.d + m.f };
  });
  if (mobile) await page.touchscreen.tap(p.x, p.y);
  else await page.mouse.move(p.x, p.y);
}

test('the three panels: the learning rate, the data, the switch points and what evaluating one dataset costs', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [kind, band, cands, guides, ticks, sw, ev] of [
    ['cosine', 1, 0, 0, ['1', '0', '0', '100%'], '不换', '100%'],
    ['wsd', 2, 0, 1, ['1', '0', '0', '80%', '100%'], '80% 处', '20%'],
    ['branch', 2, 3, 2, ['1', '0', '0', '50%', '80%', '100%'], '50%（分叉）和 80% 处', '10%'],
  ] as const) {
    const p = panel(page, kind);
    await expect(p.locator('.anp__band rect'), kind).toHaveCount(band);
    await expect(p.locator('.anp__cand'), kind).toHaveCount(cands);
    await expect(p.locator('.anp__guide'), kind).toHaveCount(guides);
    await expect(p.locator('.anp__tick'), kind).toHaveText([...ticks]);
    await expect(p.locator('[data-v="switch"]'), kind).toHaveText(sw);
    await expect(p.locator('[data-v="eval"]'), kind).toHaveText(ev);
  }
  // 余弦一条线挂 cosine；WSD 和分叉的衰减段挂 decay，分叉另有一条虚线的短退火
  await expect(panel(page, 'cosine').locator('.anp__seg')).toHaveAttribute('data-hl', 'cosine');
  for (const kind of ['wsd', 'branch']) await expect(panel(page, kind).locator('.anp__seg'), kind).toHaveAttribute('data-hl', 'decay');
  await expect(panel(page, 'wsd').locator('.anp__seg .anp__lr')).toHaveAttribute('d', 'M284.4,8 L350,60');
  await expect(panel(page, 'branch').locator('.anp__ramp')).toHaveAttribute('d', 'M186,8 L218.8,60');
  await expect(panel(page, 'wsd').locator('.anp__anneal')).toHaveAttribute('x', '284.4');
  await expect(panel(page, 'branch').locator('.anp__note')).toHaveText(['3 份候选数据，各退火一次', '× 3']);
  await expect(panel(page, 'wsd').locator('svg')).toHaveAttribute('aria-label', 'WSD 退火换数据：学习率预热、恒定，最后 20% 线性降到 0，80% 处换成退火的配比；换数据：80% 处；评估一份数据要多训 20%');
  await expect(page.locator('figure.cmp thead th')).toHaveText(['做法', '换数据的时机', '能否复用', '评估一份数据', '主要风险']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
  // 维度表「评估一份数据」一列和三个面板的读数是同一组数
  expect(await column(page, 2)).toEqual(['重训一遍（100%）', '重做衰减（20%）', '一次短退火（10%）']);
  expect(await column(page, 0)).toEqual(['不换', '最后 10%–20%', '每次退火各换一份']);
});

test('pointing at a learning rate or a data bar lights its line of code; pointing at a readout lights every panel and its column; the plain line, the main band, the guides and the labels take no pointer', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  for (const [kind, key, lit] of [
    ['cosine', 'cosine', 1],
    ['wsd', 'decay', 2],
    ['branch', 'decay', 2],
  ] as const) {
    await page.goto(URL);
    await pointAtMiddle(page, panel(page, kind).locator('.anp__seg .anp__lr').last(), mobile);
    await expect(page.locator('.anp__seg[data-hl-on]'), kind).toHaveCount(lit);
    await expect(page.locator(`.anp__seg[data-hl="${key}"][data-hl-on]`), kind).toHaveCount(lit);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), kind).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), kind).toHaveCount(lit + 1);
  }
  for (const target of ['.anp__anneal', '.anp__cand'] as const) {
    await page.goto(URL);
    const t = panel(page, 'branch').locator(target).first();
    await t.scrollIntoViewIfNeeded();
    await point(t, mobile);
    // 两个面板的退火配比、分叉面板的候选数据，加上代码里的一行
    await expect(page.locator('.anp__anneal[data-hl-on]'), target).toHaveCount(2);
    await expect(page.locator('.anp__cands[data-hl-on]'), target).toHaveCount(1);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), target).toContainText(LINES.mix);
    await expect(page.locator('[data-hl-on]'), target).toHaveCount(4);
  }
  for (const [key, header] of [
    ['switch', '换数据的时机'],
    ['eval', '评估一份数据'],
  ] as const) {
    await page.goto(URL);
    const row = panel(page, 'wsd').locator(`.anp__row[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    // 三个面板的这一行、维度表的表头和三格
    await expect(page.locator('.anp__row[data-hl-on]'), key).toHaveCount(3);
    await expect(page.locator('figure.cmp thead th[data-hl-on]'), key).toHaveText(header);
    await expect(page.locator('figure.cmp .cmp__table [data-hl-on]'), key).toHaveCount(4);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(7);
  }
  await page.goto(URL);
  for (const sel of ['.anp__plain', '.anp__main', '.anp__guide', '.anp__tick', '.anp__note'])
    expect(await panel(page, 'branch').locator(sel).first().evaluate((el) => getComputedStyle(el).pointerEvents), sel).toBe('none');
  // 恒定段那条线的中点接到指针的不是它
  const plain = panel(page, 'wsd').locator('.anp__plain');
  await plain.scrollIntoViewIfNeeded();
  expect(await plain.evaluate((el: SVGPathElement) => {
    const q = el.getPointAtLength(el.getTotalLength() / 2);
    const m = el.getScreenCTM()!;
    return document.elementFromPoint(q.x * m.a + q.y * m.c + m.e, q.x * m.b + q.y * m.d + m.f)?.closest('.anp__plain, [data-hl]') ? 'live' : 'dead';
  })).toBe('dead');
});

test('each linked line of the code lights its part of the figure', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, n] of [
    ['cosine', 1],
    ['decay', 2],
    ['mix', 3],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator(`figure.cmp [data-hl="${key}"][data-hl-on]`), key).toHaveCount(n);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n + 1);
  }
});

test('the code is the hand-written solution of the page, and the page has five questions and no 手撕 question', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/mid_training_annealing.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def wsd_lr(step, warmup, stable, decay, peak):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前 wsd_lr 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(code).toContainText('def staged_sample(docs, total_steps, boundary, mix_main, mix_anneal, seed):');
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="对比"] .qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(page.locator('#interview .qi[data-type="对比"] .answer__body')).toContainText('在图上看。');
  // 整句核对，只在正文（.prose）里找
  const article = page.locator('.prose');
  for (const t of [
    '这一段叫 mid-training（预训练主体和后训练之间的一段），它的标志是学习率在退火，也就是从峰值往下降、最后接近 0。',
    '各来源的权重怎样定，见「数据配比：DoReMi、Data Mixing Laws 与 RegMix」那一页。',
    '用老师的 logits 而不是数据本身来训，见「预训练蒸馏：用老师的 logits 训小模型」那一页。',
  ])
    await expect(article).toContainText(t);
  await expect(page.locator('#gl-wsd')).toHaveCount(1);
  await expect(page.locator('#gl-wsd .gl-pop__link')).toHaveAttribute('href', /\/optimization\/lr-schedules\/$/); // 详解在学习率调度那一页
});

test('the learning rate takes the accent, the anneal mixture --ok, the candidates --warn, the main mixture --viz-muted and the guides --text-2, in dark mode and again in light mode', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto(URL);
    const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
    const accent = await tokenColor(page, '--accent');
    for (const kind of KINDS) {
      const p = panel(page, kind);
      expect(await style(p.locator('.anp__seg .anp__lr').first(), 'stroke'), `${scheme} ${kind}`).toBe(accent);
      expect(await style(p.locator('.anp__seg .anp__lr').first(), 'fill'), `${scheme} ${kind}`).toBe('none');
      expect(await style(p.locator('.anp__main'), 'fill'), `${scheme} ${kind}`).toBe(await tokenColor(page, '--viz-muted'));
      expect(await style(p.locator('[data-v="eval"]'), 'color'), `${scheme} ${kind}`).toBe(accent);
    }
    for (const kind of ['wsd', 'branch']) {
      expect(await style(panel(page, kind).locator('.anp__anneal'), 'fill'), `${scheme} ${kind}`).toBe(await tokenColor(page, '--ok'));
      expect(await style(panel(page, kind).locator('.anp__guide').first(), 'stroke'), `${scheme} ${kind}`).toBe(await tokenColor(page, '--text-2'));
    }
    expect(await style(panel(page, 'branch').locator('.anp__cand').first(), 'fill'), scheme).toBe(await tokenColor(page, '--warn'));
    expect(await style(panel(page, 'branch').locator('.anp__ramp'), 'stroke'), scheme).toBe(accent);
    expect(await panel(page, 'branch').locator('.anp__ramp').evaluate((el) => getComputedStyle(el).strokeDasharray), scheme).not.toBe('none');
    // 点亮以后：命中路径还是透明的，学习率线换成联动色；候选数据的三条有细的正文色边，分得开
    await pointAtMiddle(page, panel(page, 'wsd').locator('.anp__seg .anp__lr').last(), mobile);
    await expect(page.locator('.anp__seg[data-hl-on]'), scheme).toHaveCount(2);
    expect(await style(panel(page, 'wsd').locator('.anp__seg[data-hl-on] .anp__hit').first(), 'stroke'), scheme).toBe('rgba(0, 0, 0, 0)');
    expect(await style(panel(page, 'wsd').locator('.anp__seg[data-hl-on] .anp__lr').first(), 'stroke'), scheme).toBe(await tokenColor(page, '--link-hl'));
    const cand = panel(page, 'branch').locator('.anp__cand').first();
    await cand.scrollIntoViewIfNeeded();
    await point(cand, mobile);
    await expect(page.locator('.anp__cands[data-hl-on]'), scheme).toHaveCount(1);
    expect(await style(cand, 'stroke'), scheme).toBe(await tokenColor(page, '--text'));
  }
});

test('the panels stack in one column with their axes lined up, with no arrows, and the labels stay on the board', async ({ page }) => {
  await page.goto(URL);
  const boxes = await Promise.all(NAMES.map(async (n) => (await page.locator(`[data-cmp-panel="${n}"] .cmp__panel`).boundingBox())!));
  const svgs = await Promise.all(KINDS.map(async (k) => (await panel(page, k).locator('svg').boundingBox())!));
  for (let i = 1; i < 3; i++) {
    expect(boxes[i].y).toBeGreaterThan(boxes[i - 1].y + boxes[i - 1].height - 1);
    expect(Math.abs(boxes[i].width - boxes[0].width)).toBeLessThan(1);
    expect(Math.abs(svgs[i].x - svgs[0].x)).toBeLessThan(1);
    expect(Math.abs(svgs[i].width - svgs[0].width)).toBeLessThan(1);
  }
  for (const arrow of await page.locator('figure.cmp .cmp__arrow').all()) await expect(arrow).toBeHidden();
  // viewBox 宽 360、高 110：每个字都在板子里（左右留 1、上下留 0），两两不压住
  const m = await page.locator('figure.cmp').evaluate((root) =>
    [...root.querySelectorAll('.anp')].map((p) =>
      [...p.querySelectorAll('.anp__tick, .anp__note')].map((t) => {
        const r = (t as SVGGraphicsElement).getBBox();
        return { label: t.textContent ?? '', x0: r.x, x1: r.x + r.width, y0: r.y, y1: r.y + r.height };
      }),
    ),
  );
  expect(m.map((p) => p.length)).toEqual([4, 5, 8]);
  for (const texts of m) {
    for (const x of texts) {
      expect(x.x0, x.label).toBeGreaterThanOrEqual(1);
      expect(x.x1, x.label).toBeLessThanOrEqual(359);
      expect(x.y0, x.label).toBeGreaterThanOrEqual(0);
      expect(x.y1, x.label).toBeLessThanOrEqual(110);
    }
    for (let i = 0; i < texts.length; i++)
      for (let j = i + 1; j < texts.length; j++) {
        const [a, b] = [texts[i], texts[j]];
        const apart = a.x1 <= b.x0 || b.x1 <= a.x0 || a.y1 <= b.y0 || b.y1 <= a.y0;
        expect(apart, `${a.label} / ${b.label}`).toBe(true);
      }
  }
  await expectFiguresFit(page);
});

test('data-mixing and pretraining-distillation point here and list it as related, it lists mid-training-for-rl too, and it is the tenth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['data-mixing', 'pretraining-distillation', 'mid-training-for-rl', 'instruction-tuning', 'model-merging', 'rope-base-length']);
  await page.goto('pretraining/data-mixing/');
  await expect(page.locator('.prose')).toContainText(`退火阶段换配比、上采样高质量数据，见${TITLE}。`);
  await expect(page.locator('#interview .qi[data-qid="datamix-why"]')).toContainText(`退火阶段换配比、上采样高质量数据，见${TITLE}。`);
  await expect(page.locator('#related a[href$="pretraining/mid-training-annealing/"]')).toHaveCount(1);
  await page.goto('pretraining/pretraining-distillation/');
  await expect(page.locator('#interview .qi[data-qid="ptdistill-loss"]')).toContainText(`mid-training 是什么、退火（把学习率从峰值降下来）时喂什么数据，见${TITLE}。`);
  await expect(page.locator('#related a[href$="pretraining/mid-training-annealing/"]')).toHaveCount(1);
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(7, 10)).toEqual(['pretraining-distillation', 'mtp-objective', 'mid-training-annealing']);
  await expect(page.locator('article[data-topic="mid-training-annealing"]')).toContainText('5 道面试题 · 含手撕');
});
