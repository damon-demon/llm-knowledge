import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'optimization/batch-size-noise-scale/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页';
const SLIDERS = ['batch B', '噪声尺度'] as const;
const WINDOW = ['2608.29296', '2608.30320', '2609.39767', '2610.08975', '2611.24331', '2612.03183', '2612.07110'] as const;
const LINES = { steps: 'steps = 1 + b_noise / b', samples: 'examples = 1 + b / b_noise', lin: 'return lr * b_new / b_old', sqrt: 'return lr * math.sqrt(b_new / b_old)' } as const;
const KEYS = ['steps', 'samples', 'crit', 'lin', 'sqrt'] as const;
const PAIRS = ['steps', 'samples', 'crit', 'now', 'lin', 'sqrt', 'opt', 'twice'] as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['steps', 'samples', 'crit', 'lin', 'cross', 'sqrt'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
/** KaTeX 的公式：按源码找（渲染出来的字和 MathML 混在一起，不好按文字比） */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

/** 两个取值都在自己的格子里、只占一行（「16384」最宽） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(2);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

test('every slider track is wider than 100px, every name and value fits, and both ends of both sliders give the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.bnx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：B = 1024，噪声尺度 1024，正好在临界点上
  const at = async (b: string, n: string, want: string[]) => {
    await expect(slider(fig, 'batch B'), `${b} ${n}`).toHaveAttribute('aria-valuetext', b);
    await expect(slider(fig, '噪声尺度'), `${b} ${n}`).toHaveAttribute('aria-valuetext', n);
    await expect(box, `${b} ${n}`).toHaveAttribute('data-b', b);
    await expect(box, `${b} ${n}`).toHaveAttribute('data-n', n);
    expect(await reads(fig), `${b} ${n}`).toEqual(want);
    await inside(fig, `B = ${b}、噪声尺度 ${n}`);
  };
  await at('1024', '1024', ['2', '2', '1024', '1.88', '1152', '0.471']);
  // toHaveText 会把不断行的空格折成普通的空格，读数里的 \u00a0 用 textContent 逐字核对
  expect(await fig.locator('.bnx__row-read').evaluateAll((els) => els.map((e) => e.textContent))).toEqual([
    '步数是最少步数的 2\u00a0倍',
    '样本数是最少样本数的 2\u00a0倍',
    '临界 batch：1024（这里取成等于噪声尺度），B 等于它时步数、样本数都是最少的 2\u00a0倍',
    '线性规则（从 B = 64 起，学习率乘上 B/64）：最优步长的 1.88\u00a0倍；B 超过 1152 就过了 2\u00a0倍',
    '平方根规则（学习率乘上 √(B/64)）：最优步长的 0.471\u00a0倍，B 等于噪声尺度时最低',
  ]);
  await slider(fig, 'batch B').press('Home');
  await at('64', '1024', ['17', '1.0625', '1024', '1.00', '1152', '1.00']);
  await slider(fig, 'batch B').press('End');
  await at('16384', '1024', ['1.0625', '17', '1024', '16.0', '1152', '1.00']);
  await slider(fig, '噪声尺度').press('Home');
  await at('16384', '256', ['1.015625', '65', '256', '52.0', '384', '3.25']);
  await slider(fig, 'batch B').press('Home');
  await at('64', '256', ['5', '1.25', '256', '1.00', '384', '1.00']);
  await slider(fig, '噪声尺度').press('End');
  await at('64', '4096', ['65', '1.015625', '4096', '1.00', '4224', '1.00']);
  await slider(fig, 'batch B').press('End');
  await at('16384', '4096', ['1.25', '5', '4096', '4.92', '4224', '0.308']);
  // 正文和对比题里说到的另外几个设定
  await to(fig, 'batch B', 4);
  await at('1024', '4096', ['5', '1.25', '4096', '1.23', '4224', '0.308']);
  await to(fig, 'batch B', 6);
  await at('4096', '4096', ['2', '2', '4096', '1.97', '4224', '0.246']);
  await to(fig, '噪声尺度', 1);
  await to(fig, 'batch B', 5);
  await at('2048', '1024', ['1.5', '3', '1024', '2.82', '1152', '0.499']);
  expect(errors).toEqual([]);
});

/** 指着一条线或临界点的圈：折线按坐标点在第 n 个点上，圈点在圆心 */
async function pointAt(page: Page, hit: Locator, n: number, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el, i) => {
    const m = (el as SVGGraphicsElement).getScreenCTM()!;
    const p = el instanceof SVGPolylineElement ? el.points.getItem(i) : { x: (el as SVGCircleElement).cx.baseVal.value, y: (el as SVGCircleElement).cy.baseVal.value };
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  }, n);
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe(await hit.getAttribute('class'));
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}
const hitOf = (fig: Locator, key: string) => (key === 'crit' ? fig.locator('.bnx__set--crit circle.bnx__hitring') : fig.locator(`.bnx__set--${key} polyline.bnx__hitline`));
/** 默认设定下指的点：步数在 B = 128（第 20 个点），样本数在 8192（第 140 个），线性规则在 8192，平方根规则在 256（第 40 个），彼此和临界点的圈都隔得开 */
const AT = { steps: 20, samples: 140, crit: 0, lin: 140, sqrt: 40 } as const;

test('each readout row lights its group and its code line, and pointing at a curve or the ring lights the row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组、一行读数；steps、samples、lin、sqrt 在解法里各挂一行，crit 没有代码。图例的八对没有 key：每一对讲它那一组，当前 B、最优步长、2 倍点亮哪一组都变淡
  for (const key of KEYS) {
    const fig = await open(page);
    const row = fig.locator(`.bnx__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    await expect(fig.locator(`.bnx__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(key === 'crit' ? 2 : 3);
    if (key !== 'crit') await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toContainText(LINES[key]);
    for (const p of PAIRS) await expect(fig.locator(`.bnx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', p === key ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = fig.locator('.bnx__row-read[data-hl-on]');
  // 指着步数、临界点的圈、线性规则、样本数、平方根规则，再回到步数；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  for (const key of ['steps', 'crit', 'lin', 'samples', 'sqrt', 'steps'] as const) {
    await pointAt(page, hitOf(fig, key), AT[key], mobile);
    await expect(lit, key).toHaveAttribute('data-hl', key);
    await expect(lit, key).toHaveCount(1);
  }
  // 代码的一行也点亮图里的那一组
  await point(page.locator(`${CODE} .ac__ln[data-hl="lin"] span`).first(), mobile);
  await expect(fig.locator('.bnx__set--lin')).toHaveAttribute('data-hl-on', '');
  // 框、网格、参考线、当前 B、看得见的线、点、圈、右边的竖线、图例和字都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.bnx__frame', 'line.bnx__grid', 'line.bnx__opt', 'line.bnx__twice', 'line.bnx__now', 'line.bnx__critline', 'circle.bnx__ring', 'polyline.bnx__curve', 'circle.bnx__dot', 'line.bnx__swatch', 'circle.bnx__swatch', 'text.bnx__name', 'text.bnx__title', 'text.bnx__tick', 'text.bnx__ytick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  await expect(fig.locator('circle.bnx__hitring'), 'hitring').toHaveCSS('pointer-events', 'all');
});

test('the code is the 手撕 of the page, the page has six questions, and every number in the answers, the prose and the callout is there', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/noise_scale.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def noise_scale_two_batches(g_small, g_big, b_small, b_big):');
  for (const t of ['g2 = (b_big * n_big - b_small * n_small) / (b_big - b_small)', 'tr = (n_small - n_big) / (1 / b_small - 1 / b_big)', 'def ema_noise_scale(g2s, trs, beta):', 'def b_simple(per_example_grads):', 'return beta2 ** (b_new / b_old)'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['steps', 'samples', 'lin', 'sqrt']);
  for (const t of ['def figure_readouts', 'def _js', 'def _check_two', 'def _check_rows', 'def b_noise', 'def sgd_progress']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="bsz-${id}"]`);
  const has = async (loc: Locator, texts: readonly string[], maths: readonly string[]) => {
    for (const s of texts) await expect(loc, s).toContainText(s);
    for (const s of maths) await tex(loc, s);
  };
  const cmp = q('compare');
  await expect(cmp.locator('.qi__fig')).toHaveCount(1);
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await has(
    cmp.locator('.answer__body'),
    [
      '在图上看。',
      '线性规则是最优步长的 1.88 倍，平方根规则是 0.471 倍；读数说 B 超过 1152 时线性规则就过了 2 倍',
      '线性规则只剩最优的约 22%，平方根规则还有约 72%（本页算的）',
      '2048 时 2.82、16384 时 16.0',
      '降到 1024 时的 0.471，再回到 16384 时的 1.00',
      '过 2 倍的 batch 是 384',
      '样本数是 65 倍，线性规则 52.0 倍，平方根规则也到了 3.25 倍',
      '线性规则只有 1.23 倍，平方根规则 0.308 倍',
      '时线性规则 1.97 倍，平方根规则最低，0.246 倍，线性规则要到 4224 才过 2 倍',
      '128 和 256 是 1.06 和 1.18',
      '学习率只需要约 3 倍，平方根规则说是 32 倍',
    ],
    ['c(2 - c)', 'B = 64', 'B = 16384', '1024^2/64 = 16384', 'B = 1024', 'B = 4096'],
  );
  await has(
    q('noise'),
    ['脚注 6 说', '那里训练速度是最大的 50%（图 3 的说明）', '时还有 96%', '时只剩 64%', '（本页推的）', '§2.4 列了六条', '结果好坏参半（脚注 7）'],
    ['\\varepsilon_{\\text{opt}} = \\varepsilon_{\\max}/(1 + B_{\\text{noise}}/B)', 'B_{\\text{noise}} = \\operatorname{tr}(H\\Sigma)/(G^\\top HG)', 'B_{\\text{simple}} = \\operatorname{tr}\\Sigma/\\lvert G\\rvert^2', 'c = 0.8', 'c = 1.6', 'c = 2'],
  );
  await has(
    q('calc'),
    ['是 5、2、1.25', '是 1.25、2、5', '步数少了 60%，token 多用 60%', '步数只再少 37.5%，token 却多用 150%', '三种 batch 是 0.2、0.5、0.8', '只变成原来的 2.5、4 倍', '一步的下降剩 64%', '是 0.8 倍（下降 96%）', '正好是最优（本页算的', '（1 位作者，只看了摘要）', '125M 到 1B'],
    ['E_{\\min} = B_{\\text{crit}}S_{\\min} = 10^{10}', '5\\times10^4', '1.25\\times10^4', '1.25\\times10^{10}', '5\\times10^{10}', 'D = D_{\\min}(1 + B/B_{\\text{crit}})'],
  );
  await has(
    q('grow'),
    ['通常涨一个数量级以上', '从 20（SVHN 上的自编码器）到超过一千万', 'loss 每降 13% 约翻一倍', '85M 到 1.2B', '指数只有 0.087', '多 20% 开销', '（指数 0.383 和 0.462', '只省约 4%', '前 40 亿到 120 亿个 token', '从 3.2 万个 token', '320 万个 token', '（7 位作者，只看了摘要）', '（36 位作者，只看了摘要）', '125B 参数', '激活 6B', '（5 位作者，只看了摘要）', '（6 位作者，只看了摘要）', '最多缩短 29%'],
    ['B_*\\approx2\\times10^8', '\\alpha_B\\approx0.21', '\\gamma = 24/25', 'B_{\\text{crit}}/5', 'B_{\\text{crit}}\\approx10\\sqrt s'],
  );
  await has(
    q('change'),
    ['从 0.1 线性加到 3.2', '23.74% ±0.09', '23.60% ±0.12', '超过 64k 时按线性规则训会发散', '学习率只要约 3 倍', '降到 1 是 0.9999，降到 64 是 0.99361（本页算的）', '是 0.99361 对 0.99375', '约 0.21，batch 从 63 到 2016', '应该调', '（3 位作者，只看了摘要）', '0.001% 的方向', '最多 59.5%', '8% 的训练', '把 batch 乘上 16 时'],
    ['\\beta_2^* = \\beta_2^{B^*/B}', '\\kappa\\ge20', '0.1\\cdot\\sqrt{32}', '\\epsilon\' = \\epsilon/\\sqrt\\kappa', 'B/(\\eta\\lambda D)'],
  );
  await has(
    q('twobatch'),
    ['（脚注 11）', '约 5% 是负的', '最后是 101.4', '比值是 21.51，按整个数据集算是 20.92', '（4 位作者，只看了摘要）', '400 多条', '11M 到 1B'],
    ['B_{\\text{simple}} = 100', '\\beta = 0.999', 'n/(n - 1)'],
  );
  const article = page.locator('.prose');
  await has(
    article,
    [
      '学习率的预热和衰减见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。',
      'weight decay 的时间尺度见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。',
      '见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。',
      'Kaplan 等按临界 batch 修正的算力见「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页。',
      '见「ZeRO-1/2/3 与 FSDP」那一页。',
      '线性规则是最优步长的 1.88 倍，平方根规则是 0.471 倍',
      '步数只剩 1.0625 倍、样本数是 17 倍，线性规则到了 16.0 倍，平方根规则回到 1.00',
      '步数是 5 倍、样本数 1.25 倍，线性规则只有 1.23 倍',
      '线性规则在 batch 超过噪声尺度加 128 以后',
      'batch 固定时临界 batch 等于噪声尺度按 batch 无穷大时的步数等权平均',
      '（这几条都是本页推的）',
    ],
    ['B = 64', 'c(2 - c)\\,\\Delta L_{\\text{opt}}', 'B = B_{\\text{noise}} + 2B_0', 'B_{\\text{noise}}^2/B_0', '2\\sqrt{B_0B_{\\text{noise}}}/(B_0 + B_{\\text{noise}})', '\\tau', 'E_{\\min} = B_{\\text{noise}}S_{\\min}'],
  );
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['2 倍', '13%', '0.9999']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the curves, the ring and the reference lines take their colours, and pointing lights them in --link-hl in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'strokeDasharray') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const tok = (t: string) => tokenColor(page, t);
    const [accent, latent, ok, text, text2, surface, hl] = await Promise.all(['--accent', '--viz-latent', '--ok', '--text', '--text-2', '--surface', '--link-hl'].map(tok));
    for (const c of [accent, latent, ok]) expect(hl, scheme).not.toBe(c);
    const COLOR = { steps: accent, samples: latent, lin: ok, sqrt: latent } as const;
    const DASH = { steps: 'none', samples: 'none', lin: 'none', sqrt: '4px, 3px' } as const;
    const curve = (k: keyof typeof COLOR) => fig.locator(`.bnx__set--${k} polyline.bnx__curve`);
    const dot = (k: keyof typeof COLOR) => fig.locator(`.bnx__set--${k} circle.bnx__dot`);
    for (const k of ['steps', 'samples', 'lin', 'sqrt'] as const) {
      expect(await style(curve(k), 'stroke'), `${scheme} ${k}`).toBe(COLOR[k]);
      expect(await style(curve(k), 'strokeDasharray'), `${scheme} ${k}`).toBe(DASH[k]);
      expect(await style(dot(k), 'fill'), `${scheme} ${k}`).toBe(COLOR[k]);
      expect(await style(dot(k), 'stroke'), `${scheme} ${k}`).toBe(surface);
    }
    const ring = fig.locator('.bnx__set--crit circle.bnx__ring');
    const critline = fig.locator('line.bnx__critline');
    expect(await style(ring, 'stroke'), scheme).toBe(text);
    expect(await style(critline, 'stroke'), scheme).toBe(text);
    expect(await style(critline, 'strokeDasharray'), scheme).toBe('2px, 2px');
    const now = fig.locator('line.bnx__now:not(.bnx__swatch)');
    await expect(now).toHaveCount(2);
    for (const l of await now.all()) {
      expect(await style(l, 'stroke'), scheme).toBe(text2);
      expect(await style(l, 'strokeDasharray'), scheme).toBe('1px, 2px');
    }
    const opt = fig.locator('line.bnx__opt:not(.bnx__swatch)');
    const twice = fig.locator('line.bnx__twice:not(.bnx__swatch)');
    expect([await style(opt, 'stroke'), await style(opt, 'strokeDasharray')], scheme).toEqual([text2, 'none']);
    expect([await style(twice, 'stroke'), await style(twice, 'strokeDasharray')], scheme).toEqual([text2, '4px, 3px']);
    // 图例的线和圈和图里的一样
    const sw = fig.locator('.bnx__key line.bnx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => `${getComputedStyle(el).stroke} ${getComputedStyle(el).strokeDasharray}`)), scheme).toEqual([
      `${accent} none`,
      `${latent} none`,
      `${text2} 1px, 2px`,
      `${ok} none`,
      `${latent} 4px, 3px`,
      `${text2} none`,
      `${text2} 4px, 3px`,
    ]);
    expect(await style(fig.locator('.bnx__key circle.bnx__swatch'), 'stroke'), scheme).toBe(text);
    await expect(fig.locator('.bnx__key text')).toHaveText(['步数', '样本数', '临界 batch', '当前 B', '线性规则', '平方根规则', '最优步长', '2 倍：loss 的期望不再下降']);
    expect(await style(fig.locator('[data-v="lin"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.bnx__row-read[data-hl="${key}"]`);
    for (const k of KEYS) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (on: string | null) => Promise.all(PAIRS.map((p) => expect(fig.locator(`.bnx__pair--${p}`), `${scheme} ${on} ${p}`).toHaveCSS('opacity', on === null || p === on ? '1' : '0.25')));
    await pairs(null);
    // 真的用指针指着步数的线：它和它的点变成 --link-hl（线 2.5px，点描 1px 的 --text），透明的粗线 12px、圆头、只在描边上接指针
    const hit = hitOf(fig, 'steps');
    await pointAt(page, hit, AT.steps, mobile);
    await expect(curve('steps'), scheme).toHaveCSS('stroke', hl);
    await expect(curve('steps'), scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(dot('steps'), scheme).toHaveCSS('fill', hl);
    await expect(dot('steps'), scheme).toHaveCSS('stroke', text);
    expect(await style(curve('samples'), 'stroke'), scheme).toBe(latent);
    expect(await style(ring, 'stroke'), scheme).toBe(text);
    await expect(hit, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hit, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hit, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(hit, scheme).toHaveCSS('stroke-linecap', 'round');
    await expect(row('steps'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('samples'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs('steps');
    // 指着临界点的圈：圈和右边的竖线都变成 2.5px 的 --link-hl，两条左边的线不变
    await pointAt(page, hitOf(fig, 'crit'), 0, mobile);
    await expect(ring, scheme).toHaveCSS('stroke', hl);
    await expect(ring, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(critline, scheme).toHaveCSS('stroke', hl);
    expect(await style(curve('steps'), 'stroke'), scheme).toBe(accent);
    expect(await style(curve('samples'), 'stroke'), scheme).toBe(latent);
    await expect(row('crit'), scheme).not.toHaveCSS('background-color', CLEAR);
    await pairs('crit');
    // 指着平方根规则的线
    await pointAt(page, hitOf(fig, 'sqrt'), AT.sqrt, mobile);
    await expect(curve('sqrt'), scheme).toHaveCSS('stroke', hl);
    await expect(dot('sqrt'), scheme).toHaveCSS('fill', hl);
    expect(await style(curve('lin'), 'stroke'), scheme).toBe(ok);
    expect(await style(critline, 'stroke'), scheme).toBe(text);
    await expect(row('sqrt'), scheme).not.toHaveCSS('background-color', CLEAR);
    await pairs('sqrt');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.bnx svg').evaluate((svg: SVGSVGElement) => {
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
  await expect(fig.locator('text.bnx__title')).toHaveText(['步数、样本数是最少的几倍', '学习率是最优步长的几倍']);
  await expect(fig.locator('text.bnx__ytick')).toHaveText(['1', '2', '4', '16', '64', '1/8', '1', '2', '8', '64']);
  await expect(fig.locator('text.bnx__tick')).toHaveText(['64', '256', '1024', '4096', '16384', '64', '256', '1024', '4096', '16384', 'batch B（对数刻度）', 'batch B（对数刻度）']);
  // 字都不随滑块动，四个角和默认各查一次
  for (const [b, n] of [[4, 1], [0, 0], [8, 0], [0, 2], [8, 2]] as const) {
    await to(fig, 'batch B', b);
    await to(fig, '噪声尺度', n);
    expect(await stray(fig), `B ${b} n ${n}`).toEqual([]);
  }
  await expectFiguresFit(page);
});

test('lr-schedules and adamw-weight-decay list it as related both ways and point here, and it is the eighth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['lr-schedules', 'adamw-weight-decay']);
  const CASES = [
    ['optimization/lr-schedules/', '.prose', `换 batch 时学习率、Adam 二阶矩的衰减率和 weight decay 怎样跟着变、临界 batch 是什么，见${TITLE}。`],
    ['optimization/adamw-weight-decay/', '#interview', `batch 变时怎样让这个比例不变、学习率和数据量不变时 weight decay 为什么跟 batch 成正比（临界 batch 以下），见${TITLE}。`],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/batch-size-noise-scale/"]'), p).toHaveCount(1);
    await expect(page.locator(where).filter({ hasText: text }), p).toHaveCount(1);
  }
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'lion-sign-descent', 'muon', 'shampoo-soap', 'optimizer-memory', 'lr-schedules', 'batch-size-noise-scale']);
  await expect(page.locator('article[data-topic="batch-size-noise-scale"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「优化器与训练动态」卡片：8 个知识点、44 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('8 个知识点 · 44 题');
});
