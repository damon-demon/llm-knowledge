import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'pretraining/data-constrained-scaling/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「数据受限的 scaling：重复的 token 值多少」那一页';
const LINES = {
  raw: 'return u_d * epochs',
  eff: 'return u_d + u_d * r_star * -math.expm1(-r_d / r_star)',
  cap: 'return u_d * (1 + r_star)',
  marg: 'return math.exp(-r_d / r_star)',
} as const;
/** 每个 key 在图里挂了几个元素：raw、eff 各是图例、线、点和一行读数；cap 是图例、虚线和一行读数；marg 只有一行读数 */
const IN_FIG = { raw: 4, eff: 4, cap: 3, marg: 1 } as const;
const S = { e: 'epoch 数（同一份数据训几遍）', s: 'R_D*（重复的价值衰减得多慢）' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['rep', 'raw', 'eff', 'ratio', 'marg', 'cap'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
/** 竖的细线的 x，两个点的 (cx, cy)，上限虚线的 y */
const geo = (fig: Locator) =>
  fig.locator('.edx svg').evaluate((svg) => {
    const n = (sel: string, a: string) => Number(svg.querySelector(sel)!.getAttribute(a));
    return {
      guide: n('line.edx__guide', 'x1'),
      raw: [n('circle.edx__dot--raw', 'cx'), n('circle.edx__dot--raw', 'cy')],
      eff: [n('circle.edx__dot--eff', 'cx'), n('circle.edx__dot--eff', 'cy')],
      cap: n('.edx__capline line.edx__cap', 'y1'),
    };
  });

test('4 epochs at R_D* = 15.4 keep 93.1% of the raw tokens, and each slider moves its own input', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.edx');
  const at = async (e: string, s: string) => {
    await expect(box).toHaveAttribute('data-epochs', e);
    await expect(box).toHaveAttribute('data-rstar', s);
    await expect(slider(fig, 'e')).toHaveAttribute('aria-valuetext', e);
    await expect(slider(fig, 's')).toHaveAttribute('aria-valuetext', s);
  };
  await at('4', '15.4');
  expect(await reads(fig)).toEqual(['3', '4', '3.73', '93.1%', '0.823', '16.4']);
  // 竖的细线和两个点在同一个 epoch 上，有效数据的点在原始 token 的点下面、在虚线下面（SVG 的 y 向下）
  let g = await geo(fig);
  expect(g.raw[0]).toBe(g.guide);
  expect(g.eff[0]).toBe(g.guide);
  expect(g.eff[1]).toBeGreaterThan(g.raw[1]);
  expect(g.eff[1]).toBeGreaterThan(g.cap);

  await slider(fig, 'e').press('Home');
  await at('1', '15.4');
  // 训一遍没有重复：两个点重合在左下角
  expect(await reads(fig)).toEqual(['0', '1', '1.00', '100.0%', '1.000', '16.4']);
  g = await geo(fig);
  expect(g.raw).toEqual([34, 188]);
  expect(g.eff).toEqual([34, 188]);
  await slider(fig, 'e').press('End');
  await at('64', '15.4');
  expect(await reads(fig)).toEqual(['63', '64', '16.14', '25.2%', '0.017', '16.4']);
  await slider(fig, 's').press('Home');
  await at('64', '5');
  // R_D* = 5：D′ 停在上限 6 附近，最后一遍的价值写成 10 的幂
  expect(await reads(fig)).toEqual(['63', '64', '6.00', '9.4%', '3.37×10⁻⁶', '6.0']);
  // 只差约 1.7×10⁻⁵ 个 U_D，坐标取两位小数以后和虚线一样高，但不会更高
  g = await geo(fig);
  expect(g.eff[1]).toBeGreaterThanOrEqual(g.cap);
  await slider(fig, 's').press('End');
  await at('64', '30');
  expect(await reads(fig)).toEqual(['63', '64', '27.33', '42.7%', '0.122', '31.0']);
  for (let i = 0; i < 4; i++) await slider(fig, 'e').press('ArrowLeft');
  for (let i = 0; i < 2; i++) await slider(fig, 's').press('ArrowLeft');
  await at('16', '15.4');
  expect(await reads(fig)).toEqual(['15', '16', '10.59', '66.2%', '0.378', '16.4']);
  expect(errors).toEqual([]);
});

test('each linked line lights its marks or readout, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['raw', 'eff', 'cap', 'marg'] as const) {
    const fig = await open(page);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key] + 1);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key]);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 曲线和对角线的外框中心不一定在线上：取曲线上 8 个 epoch 的点（路径的第 61 个点）、对角线上 3/4 处的点
  const onPath = async (sel: string, pick: (d: string) => number[]) => {
    const hit = fig.locator(sel);
    await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
    const xy = pick((await hit.getAttribute('d'))!);
    return hit.evaluate((el, [x, y]) => {
      const m = (el as SVGGraphicsElement).getScreenCTM()!;
      return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
    }, xy);
  };
  const tapAt = async (xy: { x: number; y: number }) => {
    if (mobile) await page.touchscreen.tap(xy.x, xy.y);
    else await page.mouse.move(xy.x, xy.y);
  };
  const curve = await onPath('.edx__curve .edx__hit', (d) => d.split(' ')[60].slice(1).split(',').map(Number));
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.parentElement?.getAttribute('class'), curve)).toBe('edx__curve');
  await tapAt(curve);
  await expect(lit).toContainText(LINES.eff);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.eff + 1);
  const diag = await onPath('.edx__diag .edx__hit', (d) => {
    const [a, b] = d.split(' ').map((t) => t.slice(1).split(',').map(Number));
    return [a[0] + 0.75 * (b[0] - a[0]), a[1] + 0.75 * (b[1] - a[1])];
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.parentElement?.getAttribute('class'), diag)).toBe('edx__diag');
  await tapAt(diag);
  await expect(lit).toContainText(LINES.raw);
  await point(fig.locator('.edx__capline .edx__hitbox'), mobile);
  await expect(lit).toContainText(LINES.cap);
  await point(fig.locator('circle.edx__dot--eff'), mobile);
  await expect(lit).toContainText(LINES.eff);
  await point(fig.locator('.edx__row[data-hl="marg"]'), mobile);
  await expect(lit).toContainText(LINES.marg);
  expect(await fig.locator('line.edx__guide').evaluate((el) => getComputedStyle(el).pointerEvents)).toBe('none');
});

test('the code has the raw tokens, the effective data, the last pass, the ceiling and the inverse, and the page has five questions without a 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/pretraining/data_constrained_scaling.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def raw_tokens(u_d, epochs):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(code).toContainText('def repetitions_for(ratio, r_star=R_D_STAR):');
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 1], ['计算', 1], ['对比', 1], ['开放', 2], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const article = page.locator('.article');
  // 整句核对：scaling-laws 的标题在「推导」的记号里还出现一次，只查标题抓不住「直觉」里少了这一句
  for (const t of [
    '参数化的 loss 和它怎样拟合，见「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页。',
    '过训练本身见「超过 Chinchilla：推理成本、过训练与下游指标的预测」那一页。',
    '去重和过滤先决定了独有数据有多少，见「网页数据流水线：去重与质量过滤」那一页。',
    '混合里各来源的权重怎样定，见「数据配比：DoReMi、Data Mixing Laws 与 RegMix」那一页。',
    '把网页改写成别的说法是重复之外另一种多用数据的办法，见「预训练里的合成数据：改写、教科书与模型崩溃」那一页。',
  ])
    await expect(article).toContainText(t);
  // 两道题的答案里各指向一页，和正文的整句分开查
  for (const [qid, t] of [
    ['multiepoch-compare', '「网页数据流水线：去重与质量过滤」那一页'],
    ['multiepoch-mixture', '「数据配比：DoReMi、Data Mixing Laws 与 RegMix」那一页'],
  ] as const)
    await expect(page.locator(`#interview .qi[data-qid="${qid}"]`), qid).toContainText(t);
});

test('the curve and its dot take the accent, the diagonal the secondary text colour, and the hit strokes stay transparent when lit, in dark mode and again in light mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeWidth' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const grey = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.edx__curve .edx__eff-line'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('circle.edx__dot--eff'), 'fill')).toBe(accent);
  expect(await style(fig.locator('.edx__diag .edx__raw-line'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('circle.edx__dot--raw'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('.edx__capline line.edx__cap'), 'stroke')).toBe(await tokenColor(page, '--text'));
  expect(await style(fig.locator('[data-v="eff"]'), 'color')).toBe(accent);
  // 全局的高亮规则给图元描边；透明的粗线和窄条点亮时也不能被描出来
  for (const [g, sel] of [['.edx__curve', '.edx__hit'], ['.edx__diag', '.edx__hit'], ['.edx__capline', '.edx__hitbox']] as const) {
    await fig.locator(g).evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(fig.locator(`${g} ${sel}`), 'stroke'), g).toMatch(/^(rgba\(0, 0, 0, 0\)|none)$/);
    expect(await style(fig.locator(`${g} ${sel}`), 'fill'), g).toMatch(/^(rgba\(0, 0, 0, 0\)|none)$/);
  }
  expect(await style(fig.locator('.edx__curve .edx__eff-line'), 'strokeWidth')).toBe('3px');
  expect(await style(fig.locator('.edx__diag .edx__raw-line'), 'strokeWidth')).toBe('3px');
  // 主题在加载时定，所以重新打开页面再查一遍浅色
  await page.emulateMedia({ colorScheme: 'light' });
  const light = await open(page);
  expect(await style(light.locator('.edx__curve .edx__eff-line'), 'stroke')).toBe(await tokenColor(page, '--accent'));
  expect(await style(light.locator('.edx__diag .edx__raw-line'), 'stroke')).toBe(await tokenColor(page, '--text-2'));
  expect(await style(light.locator('.edx__capline line.edx__cap'), 'stroke')).toBe(await tokenColor(page, '--text'));
  expect(await tokenColor(page, '--accent')).not.toBe(accent);
});

/** 出了画板的字，和压在一起的图例 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.edx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    for (const t of [...svg.querySelectorAll<SVGTextElement>('text')]) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const keys = [...svg.querySelectorAll<SVGTextElement>('.edx__key text')].map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of keys.entries())
      for (const [nb, b] of keys.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`图例：${na} 压住 ${nb}`);
    return out;
  });
}

test('the figure fits, and the labels stay on the board at the four corners of the sliders', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.edx');
  for (const ek of ['Home', 'End'] as const) {
    await slider(fig, 'e').press(ek);
    for (const sk of ['Home', 'End'] as const) {
      await slider(fig, 's').press(sk);
      await expect(box).toHaveAttribute('data-rstar', sk === 'Home' ? '5' : '30');
      expect(await stray(fig), `${ek} ${sk}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('scaling-laws, data-curation, data-mixing and synthetic-data point here, five pages list it as related both ways, and it is the sixth page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['scaling-laws', 'inference-aware-scaling', 'data-curation', 'data-mixing', 'synthetic-data']);
  // data-curation 和 data-mixing 的正文和一道题的答案里各有一句指过来：分开查，删掉任一句都会失败
  for (const [p, qid] of [['pretraining/data-curation/', 'curation-why-dedup'], ['pretraining/data-mixing/', 'datamix-laws-regmix']] as const) {
    await page.goto(p);
    await expect(page.locator('.prose'), p).toContainText(TITLE);
    await expect(page.locator(`#interview .qi[data-qid="${qid}"]`), p).toContainText(TITLE);
  }
  for (const p of ['pretraining/scaling-laws/', 'pretraining/synthetic-data/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
  }
  for (const p of ['pretraining/scaling-laws/', 'pretraining/inference-aware-scaling/', 'pretraining/data-curation/', 'pretraining/data-mixing/', 'pretraining/synthetic-data/']) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="pretraining/data-constrained-scaling/"]'), p).toHaveCount(1);
  }
  await page.goto('pretraining/scaling-laws/');
  await expect(page.locator('#interview .qi[data-qid="scalelaw-three-methods"]')).toContainText(TITLE);
  await page.goto('pretraining/inference-aware-scaling/');
  await expect(page.locator('#interview .qi[data-qid="overtrain-fit"]')).toContainText(TITLE);
  await page.goto('pretraining/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 6)).toEqual(['scaling-laws', 'inference-aware-scaling', 'training-stability', 'data-curation', 'data-mixing', 'data-constrained-scaling']);
  await expect(page.locator('article[data-topic="data-constrained-scaling"]')).toContainText('5 道面试题 · 含手撕');
});
