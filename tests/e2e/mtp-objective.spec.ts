import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/mtp-objective/';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const TITLE = '「多 token 预测作为训练目标」那一页';
const TITLES = ['下一个 token', '并行的头（Gloeckle 等，n = 3）', '顺序的模块（DeepSeek-V3，深度 1）', '损失的权重', '一个头一个头地反传'];
/** 每个 key 在哪一步看、代码里那一行的字、图里挂了几个元素 */
const KEYS = {
  target: { step: 1, line: 'out[i - 1, :, : t - i] = tokens[:, i:]', n: 4 },
  shared: { step: 1, line: 'return self.unembed(self.heads[i](z))', n: 2 },
  embed: { step: 2, line: 'e = model.emb(tokens[:, k : t - 1])', n: 2 },
  weight: { step: 3, line: 'return main + lam / depth * mtp', n: 7 },
  head: { step: 4, line: 'loss.backward()', n: 5 },
  trunk: { step: 4, line: 'z.backward(z_leaf.grad)', n: 3 },
} as const;

/** 按按钮：触屏上点按，免得鼠标停在带 data-hl 的元素上触发悬停高亮 */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 打开页面，从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 5`);
  return fig;
}

/** 第 row 行里写的字 */
const row = (fig: Locator, r: number) => fig.locator(`.mtx__row[data-row="${r}"] .mtx__v`);

test('the stepper: next-token prediction, three parallel heads, a sequential module of depth 1, the loss weights and the logits held at once', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await stepTo(page, 0);
  const next = fig.getByRole('button', { name: '下一步 →' });
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const text = fig.locator('.viz-stepper__text');

  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[0]);
  await expect(fig.locator('rect.mtx__in')).toHaveCount(6);
  await expect(fig.locator('.mtx__inrow .mtx__v')).toHaveText(['x₁', 'x₂', 'x₃', 'x₄', 'x₅', 'x₆']);
  await expect(fig.locator('rect.mtx__cell')).toHaveCount(5);
  await expect(fig.locator('rect.mtx__none')).toHaveCount(1);
  await expect(row(fig, 0)).toHaveText(['x₂', 'x₃', 'x₄', 'x₅', 'x₆']);
  await expect(v('targets')).toHaveText('5');
  await expect(text).toContainText('6 个位置里 5 个有目标');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[1]);
  await expect(fig.locator('rect.mtx__cell')).toHaveCount(12);
  await expect(fig.locator('rect.mtx__none')).toHaveCount(6);
  await expect(row(fig, 1)).toHaveText(['x₃', 'x₄', 'x₅', 'x₆']);
  await expect(row(fig, 2)).toHaveText(['x₄', 'x₅', 'x₆']);
  await expect(fig.locator('.mtx__name')).toHaveText(['输入', '头 1', '头 2', '头 3']);
  await expect(v('targets')).toHaveText('12');
  await expect(v('shared')).toHaveText('3 个头共用 1 个');
  await expect(text).toContainText('18 格里 12 格有目标；头 1 就是下一个 token 预测。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[2]);
  await expect(fig.locator('.mtx__name')).toHaveText(['输入', '主模型', '拼上的嵌入', 'MTP 模块 1']);
  await expect(row(fig, 1)).toHaveText(['x₂', 'x₃', 'x₄', 'x₅']);
  await expect(row(fig, 2)).toHaveText(['x₃', 'x₄', 'x₅', 'x₆']);
  await expect(fig.locator('rect.mtx__emb')).toHaveCount(4);
  await expect(v('targets')).toHaveText('5 + 4 = 9');
  await expect(v('embed')).toHaveText('x₂ 到 x₅');
  await expect(text).toContainText('深度 1 就是本页的 n = 2。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[3]);
  await expect(fig.locator('rect.mtx__in')).toHaveCount(0);
  expect(await fig.locator('rect.mtx__bar').evaluateAll((rs) => rs.map((r) => r.getAttribute('width')))).toEqual(['240', '240', '240', '240', '72', '24']);
  await expect(fig.locator('.mtx__head')).toHaveText(['Gloeckle 等，n = 3', 'DeepSeek-V3，深度 1']);
  await expect(v('weight')).toHaveText('0.3 → 0.1');
  await expect(text).toContainText('λ 前 10T token 是 0.3、后 4.8T token 是 0.1。');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText(TITLES[4]);
  expect(await fig.locator('.mtx__mem').evaluateAll((gs) => gs.map((g) => g.getAttribute('data-logits')))).toEqual(['3', '1']);
  await expect(fig.locator('rect.mtx__logits')).toHaveCount(4);
  await expect(fig.locator('rect.mtx__trunk')).toHaveCount(2);
  await expect(v('head')).toHaveText('3 份 → 1 份');
  await expect(v('trunk')).toHaveText('d 维');
  await expect(text).toContainText('峰值从 nV + d 降到 V + d（2404.19737 §2）。');
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure at its step', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const [key, k] of Object.entries(KEYS)) {
    const fig = await stepTo(page, k.step, mobile);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(k.line);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(k.n);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(k.n + 1);
  }
});

test('pointing at the cells, the shared unembedding, an embedding, a bar, the logits and the trunk lights its line; the empty cells, the inputs and the labels take no pointer', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [step, sel, key] of [
    [1, 'rect.mtx__cell', 'target'],
    [1, 'rect.mtx__shared', 'shared'],
    [2, 'rect.mtx__emb', 'embed'],
    [3, 'rect.mtx__bar', 'weight'],
    [4, 'rect.mtx__logits', 'head'],
    [4, 'rect.mtx__trunk', 'trunk'],
  ] as const) {
    const fig = await stepTo(page, step, mobile);
    const el = fig.locator(sel).first();
    await el.scrollIntoViewIfNeeded();
    await point(el, mobile);
    await expect(lit, key).toContainText(KEYS[key].line);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(KEYS[key].n + 1);
  }
  const fig = await stepTo(page, 1, mobile);
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.mtx__none', 'rect.mtx__in', '.mtx__v', '.mtx__name']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  // 格子里的字不接指针：点在字上，落到的是下面的格子
  await fig.locator('.mtx__row[data-row="0"]').scrollIntoViewIfNeeded();
  const box = (await fig.locator('.mtx__row[data-row="0"] .mtx__v').first().boundingBox())!;
  const hit = await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [box.x + box.width / 2, box.y + box.height / 2]);
  expect(hit).toBe('mtx__cell');
});

test('the code is the hand-written solution of the page, and the page has five questions with one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/mtp_objective.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def mtp_targets(tokens, n):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前 mtp_targets 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(6);
  await expect(code).toContainText('def parallel_backward_one_head_at_a_time(model, tokens):');
  await expect(code).toContainText('def sequential_loss(model, tokens, lam):');
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const type of ['概念', '计算', '对比', '开放', '手撕'])
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="对比"] .qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(page.locator('#interview .qi[data-type="对比"] .answer__body')).toContainText('在图上看。');
  const article = page.locator('.prose');
  for (const t of [
    '这是投机解码的事，见「Medusa、EAGLE 与 MTP：自带的草稿头」那一页。本页只讲它作为训练目标的那一面。',
    '用老师的整个分布当目标，是另一种让每个位置的训练信号更密的办法，见「预训练蒸馏：用老师的 logits 训小模型」那一页。',
  ])
    await expect(article).toContainText(t);
  // 缩写表的 MTP 改指本页
  await expect(page.locator('#gl-mtp')).toHaveCount(1);
  await expect(page.locator('#gl-mtp .gl-pop__link')).toHaveCount(0); // 当前页就是详解
});

test('the cells and the logits take the accent, the embeddings and the trunk green, the empty cells --text-2, in dark mode and again in light mode', async ({ page }) => {
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    let fig = await stepTo(page, 1);
    const accent = await tokenColor(page, '--accent');
    expect(await style(fig.locator('rect.mtx__cell').first(), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('rect.mtx__none').first(), 'stroke'), scheme).toBe(await tokenColor(page, '--text-2'));
    expect(await style(fig.locator('rect.mtx__shared'), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('[data-v="targets"]'), 'color'), scheme).toBe(accent);
    fig = await stepTo(page, 2);
    expect(await style(fig.locator('rect.mtx__emb').first(), 'stroke'), scheme).toBe(await tokenColor(page, '--ok'));
    fig = await stepTo(page, 3);
    expect(await style(fig.locator('rect.mtx__bar').first(), 'fill'), scheme).toBe(accent);
    fig = await stepTo(page, 4);
    expect(await style(fig.locator('rect.mtx__logits').first(), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('rect.mtx__trunk').first(), 'stroke'), scheme).toBe(await tokenColor(page, '--ok'));
  }
});

test('the figure fits at every step, medusa-eagle-mtp and pretraining-distillation list it, and it is the ninth page of the module', async ({ page }) => {
  test.slow();
  const fig = await stepTo(page, 0);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let s = 0; s < 5; s++) {
    if (s > 0) await next.click();
    await expectFiguresFit(page);
    // 字和框都在画板里（左右留 1.5、上下留 0.5 个单位：getBBox 的高度含字体的上下留白）
    const out = await fig.locator('.mtx svg').evaluate((svg: SVGSVGElement) => {
      const vb = svg.viewBox.baseVal;
      return [...svg.querySelectorAll<SVGGraphicsElement>('text, rect')]
        .filter((t) => {
          const b = t.getBBox();
          return b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5;
        })
        .map((t) => t.textContent || t.getAttribute('class'));
    });
    expect(out, `step ${s + 1}`).toEqual([]);
  }
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['medusa-eagle-mtp', 'pretraining-distillation']);
  await page.goto('inference/medusa-eagle-mtp/');
  await expect(page.locator('#related a[href$="pretraining/mtp-objective/"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-qid="draft-heads-mtp"]')).toContainText(`它作为训练目标的收益、代价和实现，见${TITLE}。`);
  await page.goto('pretraining/pretraining-distillation/');
  await expect(page.locator('#related a[href$="pretraining/mtp-objective/"]')).toHaveCount(1);
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(7, 9)).toEqual(['pretraining-distillation', 'mtp-objective']);
  await expect(page.locator('article[data-topic="mtp-objective"]')).toContainText('5 道面试题 · 含手撕');
});
