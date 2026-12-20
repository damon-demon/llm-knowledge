import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/pretraining-distillation/';
const TITLE = '「预训练蒸馏：用老师的 logits 训小模型」那一页';
const CODE = 'figure.ac';
const NAMES = ['one-hot', '完整分布', 'top-K 归一化', 'top-K 加其余'];
const KINDS = ['hard', 'soft', 'renorm', 'rest'] as const;
const TOKENS = ['好', '热', '冷', '闷', '差', '晴', '干', '怪', '糟', '美'];
const LINES = {
  hard: 'ce = F.cross_entropy(student_logits.reshape(-1, v), targets.reshape(-1))',
  soft: 'kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1).mean()',
  renorm: 'log_q = topk_logprobs.log_softmax(-1)',
  rest: 'r_t = (1 - q.sum(-1)).clamp_min(0)',
  store: 'return tokens * k * (idx_bytes + prob_bytes)',
} as const;
const panel = (page: Page, kind: string) => page.locator(`.kdp[data-kdp="${kind}"]`);
/** 维度表第 i 列（不算行名）的四格 */
const column = (page: Page, i: number) =>
  page.locator('figure.cmp tbody tr').evaluateAll((rs, j) => rs.map((r) => r.querySelectorAll('td')[j]?.textContent?.trim()), i);

test('the four panels: the target of each kind over the teacher, the probabilities to store and the gradient when the student equals the teacher', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [kind, bars, rest, stored, grad, first] of [
    ['hard', 1, 0, '0', '1.5', '84'],
    ['soft', 10, 0, '10', '0', '33.6'],
    ['renorm', 3, 0, '3', '0.46', '43.64'],
    ['rest', 4, 1, '3', '0', '33.6'],
  ] as const) {
    const p = panel(page, kind);
    await expect(p.locator('.kdp__teacher rect'), kind).toHaveCount(10);
    await expect(p.locator('.kdp__target rect'), kind).toHaveCount(bars);
    await expect(p.locator('.kdp__rest'), kind).toHaveCount(rest);
    await expect(p.locator('.kdp__target rect').first(), kind).toHaveAttribute('height', first);
    await expect(p.locator('.kdp__tok'), kind).toHaveText(kind === 'rest' ? [...TOKENS, '其余'] : TOKENS);
    await expect(p.locator('[data-v="stored"]'), kind).toHaveText(stored);
    await expect(p.locator('[data-v="grad"]'), kind).toHaveText(grad);
  }
  // one-hot 的条在「热」（第 1 格）上；桶在第 10 格，高 0.23
  await expect(panel(page, 'hard').locator('.kdp__target rect')).toHaveAttribute('x', await panel(page, 'soft').locator('.kdp__target rect').nth(1).getAttribute('x') ?? '');
  await expect(panel(page, 'rest').locator('.kdp__rest')).toHaveAttribute('height', '19.32');
  await expect(panel(page, 'renorm').locator('svg')).toHaveAttribute('aria-label', 'top-K 归一化：好 0.519、热 0.325、冷 0.156；要存 3 个概率，学生等于老师时的梯度 0.46');
  await expect(panel(page, 'rest').locator('svg')).toHaveAttribute('aria-label', 'top-K 加其余：好 0.4、热 0.25、冷 0.12，其余 0.23；要存 3 个概率，学生等于老师时的梯度 0');
  await expect(page.locator('figure.cmp thead th')).toHaveText(['目标', '每个 token 存多少', '损失有几项', '尾部的梯度', '学生等于老师时', '老师']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
  expect(await column(page, 0)).toEqual(['0（就是数据）', '500 KB', '384 B', '384 B']);
  // 维度表「学生等于老师时」一列和四个面板的读数是同一组数
  expect(await column(page, 3)).toEqual(['1.5', '0', '0.46', '0']);
});

test('pointing at a panel\'s bars lights its line of code; pointing at a readout lights every panel and its column; the outlines and the labels take no pointer', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  for (const kind of KINDS) {
    await page.goto(URL);
    const target = kind === 'rest' ? panel(page, kind).locator('.kdp__rest') : panel(page, kind).locator('.kdp__target rect').first();
    await target.scrollIntoViewIfNeeded();
    await point(target, mobile);
    await expect(page.locator('.kdp__target[data-hl-on]'), kind).toHaveCount(1);
    await expect(panel(page, kind).locator('.kdp__target[data-hl-on]'), kind).toHaveCount(1);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), kind).toContainText(LINES[kind]);
    await expect(page.locator('[data-hl-on]'), kind).toHaveCount(2);
  }
  for (const [key, header, inCode] of [
    ['store', '每个 token 存多少', 1],
    ['grad', '学生等于老师时', 0],
  ] as const) {
    await page.goto(URL);
    const row = panel(page, 'renorm').locator(`.kdp__row[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    // 四个面板的这一行、维度表的表头和四格，store 再加代码里的一行
    await expect(page.locator('.kdp__row[data-hl-on]'), key).toHaveCount(4);
    await expect(page.locator('figure.cmp thead th[data-hl-on]'), key).toHaveText(header);
    await expect(page.locator('figure.cmp .cmp__table [data-hl-on]'), key).toHaveCount(5);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toHaveCount(inCode);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(9 + inCode);
  }
  // 老师的虚线框、token 的字和刻度不接指针：one-hot 面板「好」那个字的中心接到指针的不是字
  await page.goto(URL);
  for (const sel of ['.kdp__teacher rect', '.kdp__tok', '.kdp__tick'])
    expect(await panel(page, 'hard').locator(sel).first().evaluate((el) => getComputedStyle(el).pointerEvents), sel).toBe('none');
  const tok = panel(page, 'hard').locator('.kdp__tok').first();
  await tok.scrollIntoViewIfNeeded();
  expect(await tok.evaluate((el) => {
    const r = el.getBoundingClientRect();
    return document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2)?.closest('.kdp__tok, [data-hl]') ? 'live' : 'dead';
  })).toBe('dead');
});

test('each linked line of the code lights its part of the figure', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const key of [...KINDS, 'store'] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    if (key === 'store') {
      await expect(page.locator('.kdp__row[data-hl-on]'), key).toHaveCount(4);
      await expect(page.locator('figure.cmp .cmp__table [data-hl-on]'), key).toHaveCount(5);
      await expect(page.locator('[data-hl-on]'), key).toHaveCount(10);
    } else {
      await expect(panel(page, key).locator('.kdp__target[data-hl-on]'), key).toHaveCount(1);
      await expect(page.locator('[data-hl-on]'), key).toHaveCount(2);
    }
  }
});

test('the code is the hand-written solution of the page, and the page has five questions with one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/pretraining_distillation.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def kd_loss(student_logits, teacher_logits, tau=1.0, lam=1.0, targets=None):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前 kd_loss 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(code).toContainText('def topk_kd_loss(student_logits, topk_idx, topk_logprobs, mode):');
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 1], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  // 整句核对，只在正文（.prose）里找
  const article = page.locator('.prose');
  for (const t of [
    '小模型常常要训远超算力最优的 token 数（见「超过 Chinchilla：推理成本、过训练与下游指标的预测」那一页），预训练蒸馏就是在这时把老师的分布当作更好的目标。',
    '用老师生成的文本（而不是 logits）来训，是合成数据，见「预训练里的合成数据：改写、教科书与模型崩溃」那一页。',
    'SFT（监督微调）阶段在老师生成的回答上训小模型，见「R1 式 RL：推理模型是怎么训出来的」那一页。',
  ])
    await expect(article).toContainText(t);
});

test('the targets take the accent, the bucket --warn and the teacher\'s outline --text-2, in dark mode and again in light mode', async ({ page }) => {
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto(URL);
    const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
    const accent = await tokenColor(page, '--accent');
    for (const kind of KINDS) {
      const p = panel(page, kind);
      expect(await style(p.locator('.kdp__target rect').first(), 'fill'), `${scheme} ${kind}`).toBe(accent);
      expect(await style(p.locator('.kdp__teacher rect').first(), 'stroke'), `${scheme} ${kind}`).toBe(await tokenColor(page, '--text-2'));
      expect(await style(p.locator('.kdp__teacher rect').first(), 'fill'), `${scheme} ${kind}`).toBe('none');
      expect(await style(p.locator('[data-v="grad"]'), 'color'), `${scheme} ${kind}`).toBe(accent);
      expect(await style(p.locator('.kdp__tok').first(), 'fill'), `${scheme} ${kind}`).toBe(await tokenColor(page, '--text'));
    }
    expect(await style(panel(page, 'rest').locator('.kdp__rest'), 'fill'), scheme).toBe(await tokenColor(page, '--warn'));
  }
});

test('the panels sit two by two on desktop and stack on mobile, with no arrows, and the labels stay on the board', async ({ page }, info) => {
  await page.goto(URL);
  const [a, b, c, d] = await Promise.all(NAMES.map(async (n) => (await page.locator(`[data-cmp-panel="${n}"] .cmp__panel`).boundingBox())!));
  if (info.project.name === 'mobile') {
    expect(b.y).toBeGreaterThan(a.y + a.height - 1);
    expect(c.y).toBeGreaterThan(b.y + b.height - 1);
    expect(d.y).toBeGreaterThan(c.y + c.height - 1);
  } else {
    expect(Math.abs(b.y - a.y)).toBeLessThan(1);
    expect(Math.abs(d.y - c.y)).toBeLessThan(1);
    expect(c.y).toBeGreaterThan(a.y + a.height - 1);
    expect(Math.abs(c.x - a.x)).toBeLessThan(1);
  }
  for (const box of [b, c, d]) expect(Math.abs(box.width - a.width)).toBeLessThan(1);
  for (const arrow of await page.locator('figure.cmp .cmp__arrow').all()) await expect(arrow).toBeHidden();
  // viewBox 宽 300、高 122：每个字都在板子里，token 的字不出自己那一格（格宽 24）
  const m = await page.locator('figure.cmp').evaluate((root) =>
    [...root.querySelectorAll('.kdp__tok, .kdp__tick')].map((t) => {
      const r = (t as SVGGraphicsElement).getBBox();
      return { label: t.textContent ?? '', cls: t.getAttribute('class'), x0: r.x, x1: r.x + r.width, y0: r.y, y1: r.y + r.height };
    }),
  );
  expect(m.length).toBe(4 * (10 + 3) + 1);
  for (const x of m) {
    expect(x.x0, x.label).toBeGreaterThanOrEqual(1);
    expect(x.x1, x.label).toBeLessThanOrEqual(299);
    expect(x.y0, x.label).toBeGreaterThanOrEqual(0);
    expect(x.y1, x.label).toBeLessThanOrEqual(122);
    if (x.cls === 'kdp__tok') expect(x.x1 - x.x0, x.label).toBeLessThanOrEqual(24);
  }
  await expectFiguresFit(page);
});

test('synthetic-data and post-training-distillation point here and list it as related both ways, and it is the eighth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['synthetic-data', 'mtp-objective', 'mid-training-annealing', 'post-training-distillation']);
  await page.goto('pretraining/synthetic-data/');
  await expect(page.locator('.prose')).toContainText(`用老师的 logits 而不是老师生成的文本训小模型，见${TITLE}。`);
  await expect(page.locator('#related a[href$="pretraining/pretraining-distillation/"]')).toHaveCount(1);
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['scaling-laws', 'inference-aware-scaling', 'training-stability', 'data-curation', 'data-mixing', 'data-constrained-scaling', 'synthetic-data', 'pretraining-distillation']);
  await expect(page.locator('article[data-topic="pretraining-distillation"]')).toContainText('5 道面试题 · 含手撕');
});
