import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/parallelism-planning/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「并行策略怎么定：显存估算、MFU 与 3D / 4D 并行的组合」那一页';
const SLIDERS = ['配置 t × p × N_DP', 'ZeRO', '重算'] as const;
const WINDOW = ['2609.14306', '2611.08660', '10.1145/3839112'] as const;
const KEYS = ['param', 'grad', 'optim', 'act', 'compute', 'recomp', 'bubble'] as const;
const ALL_KEYS = [...KEYS, 'tp', 'dp', 'pp'] as const;
const ANN = 'annotation[encoding="application/x-tex"]';
/** 每个 key 在解法里的那一行（去掉行尾的 @hl 标记） */
const LINES = {
  param: "param = BYTES['param'] * share / (n_dp if zero >= 3 else 1)",
  grad: "grad = BYTES['grad'] * share / (n_dp if zero >= 2 else 1)",
  optim: "optim = BYTES['optim'] * share / (n_dp if zero >= 1 else 1)",
  act: 'return Fraction(34 * s * b * h + score, t)',
  compute: 'compute = (1 - bubble) / hfu_over_mfu(s, h, recompute)',
  recomp: 'return (1 + Fraction(2 * s, 9 * h)) / (1 + Fraction(s, 6 * h))',
  bubble: 'return Fraction(p - 1, v * m + p - 1)',
  tp: 'tp = m * Fraction(L, p) * calls * Fraction(2 * (t - 1), t) * bsh * nbytes',
  dp: 'dp = times * Fraction(n_dp - 1, n_dp) * Fraction(psi, t * p) * nbytes',
  pp: 'pp = m * Fraction(bsh, t) * nbytes if p > 1 else Fraction(0)',
} as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['param', 'grad', 'optim', 'act', 'total', 'fit', 'm', 'bubble', 'recomp', 'compute', 'tp', 'dp', 'pp'] as const;
/** 读数里数和单位之间是不断行的空格，换成普通空格再比 */
const reads = (fig: Locator) => Promise.all(READS.map(async (k) => (await fig.locator(`[data-v="${k}"]`).textContent())?.replaceAll('\u00a0', ' ')));
/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator(ANN, { hasText: s }), s).not.toHaveCount(0);

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}
async function set(fig: Locator, c: number, z: number, r: number) {
  await to(fig, SLIDERS[0], c);
  await to(fig, SLIDERS[1], z);
  await to(fig, SLIDERS[2], r);
}

/** 三个取值都在自己的格子里、只占一行（「1 × 1 × 64」最宽） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(3);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

/** 设定（配置、ZeRO、重算的序号）、三个滑块的取值和十三个读数：正文、计算题、对比题说到的设定和几个两头 */
const AT = [
  [1, 1, 1, '8 × 1 × 8', 'ZeRO-1', '选择性重算', ['17.5 GB', '17.5 GB', '13.1 GB', '11.4 GB', '59.5 GB', '放得下', '32', '0', '2.50%', '97.5%', '1.20 TB', '30.6 GB', '0']],
  [0, 0, 0, '1 × 1 × 64', 'DDP', '不重算', ['140 GB', '140 GB', '840 GB', '521 GB', '1.64 TB', '放不下', '4', '0', '0', '100%', '0', '276 GB', '0']],
  [0, 3, 2, '1 × 1 × 64', 'ZeRO-3', '整层重算', ['2.19 GB', '2.19 GB', '13.1 GB', '5.37 GB', '22.9 GB', '放得下', '4', '0', '25.0%', '75.0%', '0', '1.65 TB', '0']],
  [0, 3, 1, '1 × 1 × 64', 'ZeRO-3', '选择性重算', ['2.19 GB', '2.19 GB', '13.1 GB', '91.3 GB', '109 GB', '放不下', '4', '0', '2.50%', '97.5%', '0', '1.65 TB', '0']],
  [3, 1, 1, '1 × 8 × 8', 'ZeRO-1', '选择性重算', ['17.5 GB', '17.5 GB', '13.1 GB', '91.3 GB', '139 GB', '放不下', '32', '17.9%', '2.05%', '80.0%', '0', '30.6 GB', '2.15 GB']],
  [3, 1, 2, '1 × 8 × 8', 'ZeRO-1', '整层重算', ['17.5 GB', '17.5 GB', '13.1 GB', '5.37 GB', '53.5 GB', '放得下', '32', '17.9%', '20.5%', '61.5%', '0', '30.6 GB', '2.15 GB']],
  [2, 1, 1, '4 × 2 × 8', 'ZeRO-1', '选择性重算', ['17.5 GB', '17.5 GB', '13.1 GB', '22.8 GB', '70.9 GB', '放得下', '32', '3.03%', '2.42%', '94.5%', '515 GB', '30.6 GB', '537 MB']],
  [2, 3, 0, '4 × 2 × 8', 'ZeRO-3', '不重算', ['2.19 GB', '2.19 GB', '13.1 GB', '130 GB', '148 GB', '放不下', '32', '3.03%', '0', '97.0%', '515 GB', '1.47 TB', '537 MB']],
  [4, 0, 0, '8 × 8 × 1', 'DDP', '不重算', ['2.19 GB', '2.19 GB', '13.1 GB', '65.1 GB', '82.6 GB', '放不下', '256', '2.66%', '0', '97.3%', '1.20 TB', '0', '2.15 GB']],
  [4, 3, 0, '8 × 8 × 1', 'ZeRO-3', '不重算', ['2.19 GB', '2.19 GB', '13.1 GB', '65.1 GB', '82.6 GB', '放不下', '256', '2.66%', '0', '97.3%', '1.20 TB', '0', '2.15 GB']],
  [1, 1, 0, '8 × 1 × 8', 'ZeRO-1', '不重算', ['17.5 GB', '17.5 GB', '13.1 GB', '65.1 GB', '113 GB', '放不下', '32', '0', '0', '100%', '1.20 TB', '30.6 GB', '0']],
  [1, 3, 1, '8 × 1 × 8', 'ZeRO-3', '选择性重算', ['2.19 GB', '2.19 GB', '13.1 GB', '11.4 GB', '28.9 GB', '放得下', '32', '0', '2.50%', '97.5%', '1.20 TB', '1.47 TB', '0']],
  [1, 0, 2, '8 × 1 × 8', 'DDP', '整层重算', ['17.5 GB', '17.5 GB', '105 GB', '5.37 GB', '145 GB', '放不下', '32', '0', '25.0%', '75.0%', '1.80 TB', '30.6 GB', '0']],
] as const;
const RECOMP = ['none', 'sel', 'full'] as const;

test('every slider track is wider than 100px, every name and value fits, and the settings the page cites give the readouts, aria-label and data attributes', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.ppx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  let first = true;
  for (const [c, z, r, cfg, zero, re, want] of AT) {
    const tag = `${c}${z}${r}`;
    // 第一行是初值，不拖滑块
    if (!first) await set(fig, c, z, r);
    first = false;
    for (const [i, v] of [cfg, zero, re].entries()) await expect(slider(fig, SLIDERS[i]), tag).toHaveAttribute('aria-valuetext', v);
    const [t, p, n] = cfg.split(' × ');
    for (const [a, v] of [['data-t', t], ['data-p', p], ['data-ndp', n], ['data-m', want[6]], ['data-zero', String(z)], ['data-recomp', RECOMP[r]], ['data-fit', want[5] === '放得下' ? '1' : '0']] as const)
      await expect(box, `${tag} ${a}`).toHaveAttribute(a, v);
    expect(await reads(fig), tag).toEqual(want);
    const nb = (s: string) => s.replaceAll(' GB', '\u00a0GB').replaceAll(' TB', '\u00a0TB').replaceAll(' MB', '\u00a0MB');
    const [, , , , total, fit, m, bubble, recomp, compute, tp, dp, pp] = want.map(nb);
    await expect(box.locator('svg.viz-svg'), tag).toHaveAttribute(
      'aria-label',
      `并行配置 t × p × N_DP = ${cfg}（m = ${m}）、${zero}、${re}：每张卡显存 ${total}，80\u00a0GB 的卡${fit}；bubble ${bubble}，重算 ${recomp}，MFU 上限 ${compute}（示意）；每张卡每步发张量并行 ${tp}、数据并行 ${dp}，流水线相邻两级之间每个方向 ${pp}`,
    );
    await expect(fig.locator('text.ppx__total'), tag).toHaveText(total.replaceAll('\u00a0', ' '));
    await inside(fig, tag);
  }
  // 读数行逐字核对（toHaveText 会把不断行的空格折成普通的空格，这里用 textContent）：最后一个设定 8 × 1 × 8、DDP、整层重算
  expect(await fig.locator('.ppx__row-read').evaluateAll((els) => els.map((e) => e.textContent))).toEqual([
    '参数（BF16，每个 2\u00a0字节）：17.5\u00a0GB',
    '梯度（BF16，每个 2\u00a0字节）：17.5\u00a0GB',
    '优化器状态（FP32 的主参数和 Adam 的两个矩，每个参数 12\u00a0字节）：105\u00a0GB',
    '激活（1F1B 的第一级存 min(m, p) 个 micro-batch，每个 L/p 层）：5.37\u00a0GB',
    '每张卡合计 145\u00a0GB，80\u00a0GB 的卡放不下',
    'bubble（1F1B 的 (p − 1)/(m + p − 1)，m = 256/N_DP = 32）：0',
    '重算多做的前向（占一步）：25.0%',
    'MFU 上限（示意，只扣 bubble 和重算）：75.0%',
    '张量并行：每张卡每步发 1.80\u00a0TB',
    '数据并行：每张卡每步发 30.6\u00a0GB',
    '流水线：相邻两级之间每个方向每步传 0',
  ]);
  // 滑块的两头
  await set(fig, 4, 3, 2);
  for (const [i, v] of ['8 × 8 × 1', 'ZeRO-3', '整层重算'].entries()) await expect(slider(fig, SLIDERS[i])).toHaveAttribute('aria-valuetext', v);
  await inside(fig, 'ends');
  expect(errors).toEqual([]);
});

/** 指着一个元素的中心（一段看得见的颜色、一块接指针的矩形或一个小格）：那里最上面的是同一个 key 的接指针的矩形或小格 */
async function pointAt(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const b = (await hit.boundingBox())!;
  const xy = { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toMatch(/^ppx__(hit|slot)$/);
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.closest('[data-hl]')?.getAttribute('data-hl'), xy)).toBe(await hit.evaluate((el) => el.closest('[data-hl]')!.getAttribute('data-hl')));
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}
const hitOf = (fig: Locator, key: string) => fig.locator(`.ppx__set--${key} rect.ppx__hit`);
const slotOf = (fig: Locator, key: string) => fig.locator(`.ppx__set--${key} rect.ppx__slot`);

test('each readout row lights its group and its code line, and pointing at every segment and slot lights its row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 七个 key 在图里挂一组（条里的那一段、它的小格和色块、它们接指针的矩形）、一行读数和解法里的一行；tp、dp、pp 只有读数和代码行，合计那一行没有 key
  for (const key of ALL_KEYS) {
    const fig = await open(page);
    // bubble 在初值的配置里是 0，不画；换到 4 × 2 × 8
    if (key === 'bubble') await set(fig, 2, 1, 1);
    const row = fig.locator(`.ppx__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    const inFig = (KEYS as readonly string[]).includes(key);
    if (inFig) await expect(fig.locator(`.ppx__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(inFig ? 2 : 1);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(inFig ? 3 : 2);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toContainText(LINES[key]);
    for (const p of KEYS) await expect(fig.locator(`.ppx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', p === key ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = fig.locator('.ppx__row-read[data-hl-on]');
  // 初值下指着两根条上看得见的每一段（接指针的矩形正好盖住它自己那一段），再按同样的次序指着条右边的小格（8 宽）；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  const order = ['param', 'grad', 'optim', 'act', 'compute', 'recomp'] as const;
  for (const [where, at] of [['hit', hitOf], ['slot', slotOf]] as const)
    for (const key of order) {
      await pointAt(page, at(fig, key), mobile);
      await expect(lit, `${where} ${key}`).toHaveAttribute('data-hl', key);
      await expect(lit, `${where} ${key}`).toHaveCount(1);
    }
  // 4 × 2 × 8：bubble 是 3.03%，那一段很窄，指它自己的矩形和它的小格都点亮 bubble
  await set(fig, 2, 1, 1);
  for (const [key, at] of [['bubble', hitOf], ['compute', slotOf], ['bubble', slotOf]] as const) {
    await pointAt(page, at(fig, key), mobile);
    await expect(lit, key).toHaveAttribute('data-hl', key);
    await expect(lit, key).toHaveCount(1);
  }
  if (mobile) {
    // 触屏上再点一次同一组取消
    const b = (await slotOf(fig, 'bubble').boundingBox())!;
    await page.touchscreen.tap(b.x + b.width / 2, b.y + b.height / 2);
    await expect(lit).toHaveCount(0);
  }
  // 1 × 1 × 64、DDP、不重算：显存超出 160 GB 的部分不画，参数和梯度的段还在，激活那一段被截掉，只在小格里指得到
  await set(fig, 0, 0, 0);
  await expect(fig.locator('.ppx__set--act rect.ppx__seg')).toHaveCount(0);
  await pointAt(page, slotOf(fig, 'act'), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'act');
  // 代码的一行也点亮图里的那一组
  await set(fig, 1, 1, 1);
  await point(page.locator(`${CODE} .ac__ln[data-hl="optim"] span`).first(), mobile);
  await expect(fig.locator('.ppx__set--optim')).toHaveAttribute('data-hl-on', '');
  // 看得见的段、色块、图例、轴和字都不接指针，接指针的矩形接
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.ppx__seg', 'rect.ppx__chip', 'rect.ppx__swatch', 'line.ppx__axis', 'line.ppx__cap', 'text.ppx__name', 'text.ppx__title', 'text.ppx__total', 'text.ppx__tick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  await expect(fig.locator('rect.ppx__hit').first()).toHaveCSS('pointer-events', 'all');
  await expect(fig.locator('rect.ppx__slot').first()).toHaveCSS('pointer-events', 'all');
  // 初值没有 bubble：那一段、它的小格、色块和接指针的矩形都不画
  for (const r of ['rect.ppx__hit', 'rect.ppx__seg', 'rect.ppx__slot', 'rect.ppx__chip']) await expect(fig.locator(`.ppx__set--bubble ${r}`), r).toHaveCount(0);
});

test('the segments take their colours, the hit rects stay clear, and pointing lights a segment in --link-hl in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'fillOpacity' | 'strokeWidth' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    await set(fig, 2, 1, 1);
    const tok = (t: string) => tokenColor(page, t);
    const [accent, latent, ok, muted, surface, hl] = await Promise.all(['--accent', '--viz-latent', '--ok', '--viz-muted', '--surface', '--link-hl'].map(tok));
    for (const c of [accent, latent, ok, muted]) expect(hl, scheme).not.toBe(c);
    const COLOR = { param: accent, grad: ok, optim: latent, act: muted, compute: accent, recomp: latent, bubble: muted } as const;
    const OPACITY = { param: '1', grad: '1', optim: '0.55', act: '1', compute: '1', recomp: '0.55', bubble: '0.4' } as const;
    const seg = (k: keyof typeof COLOR) => fig.locator(`.ppx__set--${k} rect.ppx__seg`);
    const chip = (k: keyof typeof COLOR) => fig.locator(`.ppx__set--${k} rect.ppx__chip`);
    for (const k of KEYS) {
      expect([await style(seg(k), 'fill'), await style(seg(k), 'fillOpacity'), await style(seg(k), 'stroke')], `${scheme} ${k}`).toEqual([COLOR[k], OPACITY[k], surface]);
      expect([await style(chip(k), 'fill'), await style(chip(k), 'fillOpacity'), await style(chip(k), 'stroke')], `${scheme} ${k} chip`).toEqual([COLOR[k], OPACITY[k], surface]);
      const sw = fig.locator(`.ppx__pair--${k} rect.ppx__swatch`);
      expect([await style(sw, 'fill'), await style(sw, 'fillOpacity')], `${scheme} ${k} swatch`).toEqual([COLOR[k], OPACITY[k]]);
    }
    await expect(fig.locator('.ppx__key text')).toHaveText(['参数', '梯度', '优化器状态', '激活', '计算（MFU 上限）', '重算多做的前向', 'bubble']);
    expect(await style(fig.locator('[data-v="total"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.ppx__row-read[data-hl="${key}"]`);
    for (const k of ALL_KEYS) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (on: string | null) => Promise.all(KEYS.map((p) => expect(fig.locator(`.ppx__pair--${p}`), `${scheme} ${on} ${p}`).toHaveCSS('opacity', on === null || p === on ? '1' : '0.25')));
    await pairs(null);
    // 真的用指针指着 bubble 那一段：段和小格里的色块描 2px 的 --link-hl，填色不变；接指针的矩形点亮时也是透明、不描边、描边宽 0；图例的色块不描边
    for (const [k, other] of [['bubble', 'recomp'], ['optim', 'grad']] as const) {
      await pointAt(page, hitOf(fig, k), mobile);
      for (const r of [seg(k), chip(k)]) {
        await expect(r, `${scheme} ${k}`).toHaveCSS('stroke', hl);
        await expect(r, `${scheme} ${k}`).toHaveCSS('stroke-width', '2px');
      }
      expect(await style(seg(k), 'fill'), scheme).toBe(COLOR[k]);
      for (const r of [hitOf(fig, k), slotOf(fig, k), hitOf(fig, other), slotOf(fig, other)]) {
        await expect(r, `${scheme} ${k}`).toHaveCSS('stroke', 'none');
        await expect(r, `${scheme} ${k}`).toHaveCSS('stroke-width', '0px');
        await expect(r, `${scheme} ${k}`).toHaveCSS('fill', CLEAR);
      }
      expect(await style(seg(other), 'stroke'), scheme).toBe(surface);
      expect(await style(fig.locator(`.ppx__pair--${k} rect.ppx__swatch`), 'stroke'), scheme).toBe(surface);
      await expect(row(k), scheme).not.toHaveCSS('background-color', CLEAR);
      await expect(row(other), scheme).toHaveCSS('background-color', CLEAR);
      await pairs(k);
    }
  }
});

/** 出了画板的字、压在一起的字、压在接指针的矩形上的合计 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.ppx svg').evaluate((svg: SVGSVGElement) => {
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
    for (const t of svg.querySelectorAll<SVGTextElement>('text.ppx__total')) {
      const b = t.getBBox();
      for (const r of svg.querySelectorAll<SVGRectElement>('rect.ppx__hit, rect.ppx__slot, rect.ppx__seg')) {
        const c = r.getBBox();
        if (b.x < c.x + c.width && c.x < b.x + b.width && b.y < c.y + c.height && c.y < b.y + b.height) out.push(`${t.textContent} 压住矩形`);
      }
    }
    return out;
  });
}

test('the figure fits, the bars and axes carry their labels, and no label leaves the board or covers another', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.ppx__title')).toHaveText(['每张卡的显存（虚线是 80 GB）', '一步的时间（示意：只扣 bubble 和重算）']);
  await expect(fig.locator('text.ppx__tick')).toHaveText(['0', '40 GB', '80 GB', '120 GB', '160 GB', '0', '25%', '50%', '75%', '100%']);
  for (const t of ['示意：一个 70B 模型（Ψ 取 7 × 10¹⁰ 个参数，约和 Llama 2 70B 一样多；激活按 GPT 式的层算，隐藏维度 8,192、64 个头、80 层，不是 Llama 2 70B 的 GQA 和 SwiGLU，这样的层只有 12Lh² ≈ 6.44 × 10¹⁰ 个参数，Ψ 往上取到名字里的 70B），序列长度 4,096，micro-batch b = 1，64 张 80 GB 的卡，全局 batch 256 条序列', '这五种配置都是 80 层的量', '显存超出 160 GB 的部分不画，合计写在右边', '没算通信和掉队，所以计算那一段只是 MFU 的上限', '每根条右边的小色块按条里从左往右的顺序各对应一段，窄的段、画不下的段也可以指着它的色块。'])
    await expect(fig.locator('.ppx__note'), t).toContainText(t);
  for (const [c, z, r] of [[1, 1, 1], [0, 0, 0], [0, 3, 2], [3, 1, 1], [2, 1, 1], [4, 0, 0], [4, 3, 2], [3, 0, 0]] as const) {
    await set(fig, c, z, r);
    expect(await stray(fig), `${c}${z}${r}`).toEqual([]);
  }
  await expectFiguresFit(page);
});

test('the code is the optional solution of the page, the page has six questions and no 手撕 question, and every number in the answers is there', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/parallel_plan.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def feasible(gpus, t, p, n_dp, a, h, L, batch, b=1):');
  for (const t of ['tp_ok = a % t == 0 and 4 * h % t == 0', 'share = Fraction(psi, t * p)', "if recompute == 'full':", 'return Fraction(min(v * m, v * p + p - 1) * L, p * v)', 'return 6 * psi + 12 * L * s * h', 'calls = 6 if recompute == \'full\' else 4', 'times = 2 if zero <= 1 else (m + 1 if zero == 2 else 3 * m)', 'n_dp = gpus // (t * p)', 'out.append((t, p, n_dp, total))'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(12);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['param', 'grad', 'optim', 'act', 'bubble', 'recomp', 'compute', 'tp', 'dp', 'pp']);
  for (const t of ['def figure_readouts', 'def figure_memory', 'def _js', 'def _num', 'def _int', 'def _check_pos_ints', 'def _check_pos_real', 'def _check_zero', 'def _check_recompute', 'def _check_pmv', 'NAMES = {', 'BYTES = {', 'FIG_CONFIGS'])
    await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 2], ['对比', 1], ['开放', 1], ['手撕', 0]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  expect(await page.locator('#interview .qi').evaluateAll((els) => els.map((el) => el.getAttribute('data-qid')))).toEqual(['parplan-memory-calc', 'parplan-mfu-calc', 'parplan-batch-bubble', 'parplan-mfu-loss', 'parplan-compare', 'parplan-order']);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="parplan-${id}"]`);
  const has = async (loc: Locator, texts: readonly string[], maths: readonly string[]) => {
    for (const s of texts) await expect(loc, s).toContainText(s);
    for (const s of maths) await tex(loc, s);
  };
  const cmp = q('compare');
  await expect(cmp.locator('.qi__fig')).toHaveCount(1);
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  // 每一条答案里的数钉在它自己的那一条上
  const item = (loc: Locator, label: string) => loc.locator('.answer__body li').filter({ hasText: new RegExp(`^${label.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`) });
  for (const [label, texts, maths] of [
    ['在图上看。', ['示意：ZeRO 拖到 ZeRO-1、重算拖到选择性重算，配置依次拖到 8 × 1 × 8、4 × 2 × 8 和 1 × 8 × 8。', '每张卡的合计是 59.5 GB、70.9 GB、139 GB，最后一种放不下；激活是 11.4 GB、22.8 GB、91.3 GB，模型状态三种都是 48.1 GB。', 'bubble 是 0、3.03%、17.9%，MFU 的上限是 97.5%、94.5%、80.0%。', '张量并行每张卡每步发 1.20 TB、515 GB、0，数据并行三种都是 30.6 GB，流水线相邻两级之间每个方向 0、537 MB、2.15 GB。'], []],
    ['8 × 1 × 8。', ['没有流水线，也就没有 bubble，激活最小', '4 次 all-reduce，每张卡每步 1.20 TB，要走节点内的 NVLink', '2104.04473 v5 §5.4.1 用 161B 的 GPT 模型', '张量并行的度等于一个节点的卡数（8）时最快'], []],
    ['4 × 2 × 8。', ['第一级存 2 个 micro-batch、每个 40 层，还是 80 层的量', '激活翻倍', '张量并行的通信降到 8 × 1 × 8 的 3/7（每张卡 40 层而不是 80 层', '是 3/2 而不是 7/4），级间每个方向传 537 MB，可以跨节点'], ['1/33 = 3.03\\%', '2(t - 1)/t']],
    ['1 × 8 × 8。', ['不切层内，8 级流水线', '激活是 8 × 1 × 8 的 8 倍，合计 139 GB，用 ZeRO-1 放不下', '换整层重算是 53.5 GB，放得下，MFU 的上限降到 61.5%'], ['m = 32', '7/39 = 17.9\\%']],
    ['怎么选。', ['本页的读法', 'MFU 的上限最高', '4 × 2 × 8 用 3% 的 bubble 换来不到一半的张量并行通信', '要配整层重算', '所以 MFU 的上限只是上界'], []],
  ] as const) await has(item(cmp, label), texts, maths);
  await expect(cmp.locator('.answer__body li')).toHaveCount(5);
  const mem = q('memory-calc');
  for (const [label, texts, maths] of [
    ['模型状态。', ['不切时是 140 GB（1 GB 按', '和「ZeRO-1/2/3 与 FSDP」那一页 70B 在 64 张卡上的数一样'], ['\\Psi/(tp) = 8.75\\times10^9', '35 + 105/8 = 48.125', '17.5 + 122.5/8 = 32.8125', '140/8 = 17.5', '16\\Psi/64 = 17.5']],
    ['一层的激活。', ['2205.05198 v1 §4', '每层 814 MB', '每层 1.63 GB', '143 MB 和 285 MB', '67.1 MB，不随'], ['sbh = 4096\\times8192 = 2^{25}', '5as/h = 160', '194sbh/t', '34sbh/t', '2sbh']],
    ['第一级存几层。', ['是 1 个、80 层', '是 2 个、每个 40 层，都是 80 层的量', '时三种做法是 65.1 GB、11.4 GB 和 5.37 GB', '时是 130 GB、22.8 GB 和 5.37 GB'], ['m = 256/8 = 32', '\\min(m, p)']],
    ['放得下吗。', ['（本页算的）', '用 ZeRO-1 加选择性重算是 59.5 GB，放得下', 'ZeRO-1 不重算 113 GB、ZeRO-3 不重算 82.6 GB，都放不下', 'ZeRO-2、ZeRO-3 加选择性重算是 44.2 GB 和 28.9 GB', '用 ZeRO-1 加选择性重算是 70.9 GB，放得下', 'ZeRO-3 不重算 148 GB，放不下', 'ZeRO-2、ZeRO-3 加选择性重算是 55.6 GB 和 40.3 GB', '整层重算时两种配置一样，DDP 145 GB 放不下，ZeRO-1 是 53.5 GB', 'DDP 不管怎样重算都放不下'], []],
    ['没算的。', ['反向时重算出来的那一层的激活也没算，整层重算时它是一层不重算的量，', ' 时 814 MB（本页推的）。', '59.5 GB 离 80 GB 还有 20 GB 多，70.9 GB 只剩 9 GB 多（本页的读法）'], ['t = 8']],
    ['追问：上下文再长', ['2026 年的 2609.14306（4 位作者，只看了摘要）', '摘要说，长上下文', '120B 到 667B', '1M 的上下文长度，是调好的 FSDP2 基线能训到的 8 到 32 倍，吞吐最多是它的 10.4 倍'], []],
  ] as const) await has(item(mem, label), texts, maths);
  const mfu = q('mfu-calc');
  for (const [label, texts, maths] of [
    ['每个 token 的 FLOPs。', ['2204.02311 v5 附录 B', '（前向', 'attention 那一项是', '的 7.67%（本页算的）'], ['6\\Psi', '6LH(2QT)', '12Lsh', '6\\times7\\times10^{10} + 12\\times80\\times4096\\times8192 = 4.52\\times10^{11}']],
    ['MFU。', ['是 44.2%，少算了 attention 那一项', '2204.02311 v5 §4.1', '不算重算（rematerialization）'], ['\\frac{4.52\\times10^{11}\\times21000}{64\\times312\\times10^{12}} = 47.6\\%']],
    ['HFU。', ['2205.05198 v1 §6.3', '输出层不重算，实际略低（本页推的）', '的前向，各', '次运算（2205.05198 v1 附录 A 的正文），Transformer 层的运算是不重算时的', '是 48.7%（本页推的）。', '是这两个矩阵乘前向加反向的量，和正文对不上（本页核对的）。'], ['47.6\\%\\times4/3 = 63.4\\%', '47.6\\%\\times40/39 = 48.8\\%', '4Lsh', 'QK^\\top', '2bs^2h', '(1 + 2s/9h)/(1 + s/6h) = 40/39', '(1 + s/3h)/(1 + s/6h) = 14/13', '12bs^2h', '4\\times(24Bsh^2 + 4Bs^2h)']],
    ['和别的页对上。', ['184,320 个 A100 GPU 小时', '是 39.1%，见「参数量与 FLOPs（6ND）」那一页。'], ['6.74\\times10^9', '2.0\\times10^{12}']],
    ['追问：论文里', ['3,072 张 A100）每张卡每秒', '是峰值的 52%', '词表 51,200，本页算的）约 0.750', 'MFU 是 46.2%、HFU 是 57.8%，之比是 1.25', '75% 的非 attention 前向运算和全部 attention 前向运算'], ['163\\times10^{12}', '163/312\\times0.750 = 39.2\\%', 'h = 25600', 'L = 128', 's = 2048']],
  ] as const) await has(item(mfu, label), texts, maths);
  await has(mfu.locator('.qi__q'), ['21,000 个 token'], ['312\\times10^{12}', '\\Psi = 7\\times10^{10}']);
  const bb = q('batch-bubble');
  for (const [label, texts, maths] of [
    ['micro-batch 数。', ['2104.04473 v5 §3.1', '见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页'], ['m = B/(N_{\\text{DP}}\\,b)']],
    ['算一下。', ['空着的时间占得越来越多'], ['7/39 = 17.9\\%', '7/23 = 30.4\\%', '7/15 = 46.7\\%']],
    ['不矛盾。', ['§3.3.1', 'bubble 是理想时间的 21.9%、18.8%、12.5%（占一步的 17.9%、15.8%、11.1%）', '论文说未必能把数据并行加到卡数那么多'], ['(N - N_{\\text{DP}})\\,b/B', 'N = 64']],
    ['怎么办。', ['每个数据并行组的 batch 从 32 条降到 16 条，MFU 从 43% 降到 41%（2407.21783 v3 表 4）', '见「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页'], ['(p - 1)/(vm + p - 1)']],
    ['追问：把 micro-batch', ['2104.04473 v5 §3.4', '它的例子里两种 batch 大小的最优', '都是 4', 'Takeaway #3'], []],
  ] as const) await has(item(bb, label), texts, maths);
  const loss = q('mfu-loss');
  for (const [label, texts] of [
    ['batch 不够分。', ['2407.21783 v3 表 4', '、数据并行 64，每组 32 条序列，MFU 43%；16,384 张卡时数据并行 128、每组 16 条，41%', '（本页的读法）']],
    ['计算和通信之比变小。', ['2402.15627 v1 表 2', 'batch 6,144 不变，3,072、6,144、8,192、12,288 张卡上的 MFU 是 59.1%、57.3%、54.9%、55.2%', 'Megatron-LM 是 48.7%、47.8%、43.3%、41.2%']],
    ['数据并行的通信没藏住。', ['2205.05198 v1 §6.3', '（2,240 张 A100）', '一步从 37.83 秒变成 39.15 秒，MFU 从 56.0% 降到 54.2%', 'MFU 从 58.0% 升到 59.5%', '§3.2 说数据并行的 all-gather 在一个模型 chunk 的前向之前发起']],
    ['跨节点的那一维。', ['2104.04473 v5 §5.4.1', '（本页的读法）', '延迟最多几十微秒']],
    ['追问：生产集群', ['2026 年 ACM Queue 的一篇（doi 10.1145/3839112，1 位作者，只看了摘要）', '这 50% 的拖累', '实际的执行成本翻倍', '主张把 MFU 当作首要的运维指标']],
  ] as const) await has(item(loss, label), texts, []);
  const ord = q('order');
  for (const [label, texts, maths] of [
    ['先定模型并行。', ['Takeaway #1（§3.2）', 'Takeaway #2（§3.3.2）', '数据并行每个 batch 只 all-reduce 一次'], ['tp']],
    ['再按带宽从里往外排。', ['2407.21783 v3 §3.3.2', 'DP（即 FSDP）在最外层', '（TP、CP、PP、DP，v3 的数；v1 和 v2 印的数据并行是 4），MFU 38%', '2410.06511 v3 §3.3.4', '度通常不超过 8'], ['8\\times16\\times16\\times8 = 16384']],
    ['MoE 的专家并行。', ['2412.19437 v2 §3.2', '在 2,048 张 H800 上用 16 路流水线并行、跨 8 个节点的 64 路专家并行和 ZeRO-1 的数据并行，不用张量并行', '2504.14960 v3 §3.2', 'TP × CP × DP × PP', 'TP × EP × DP × PP', '只要求流水线的那一维一致'], []],
    ['ZeRO 和重算一起调。', ['（论文没说是 ZeRO 的哪一级）', '8K 序列不开激活检查点也能训', '（比如 512 张卡以内）'], []],
    ['用工具搜。', ['显存估算器和性能预测工具', '2201.12023 v3', '能追上或超过手调的模型并行系统'], []],
    ['追问：自动搜出来', ['2026 年的 2611.08660（12 位作者，只看了摘要）', '最多四维的网格、最多 128 张 H100', '在大多数配置上追平或超过专家写的 TorchTitan 方案，吞吐最多高 18.3%'], []],
  ] as const) await has(item(ord, label), texts, maths);
});

test('the prose, the callout, the notation, the derivation, the test paragraph and the overview carry their numbers, and the window papers are only in the answers', async ({ page }) => {
  await page.goto(URL);
  const article = page.locator('.prose');
  const has = async (loc: Locator, texts: readonly string[], maths: readonly string[]) => {
    for (const s of texts) await expect(loc, s).toContainText(s);
    for (const s of maths) await tex(loc, s);
  };
  await has(
    article,
    [
      '张量并行怎样切、通信多少，见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。',
      '流水线的调度和 bubble 见「流水线并行：GPipe、1F1B、交错调度、zero bubble 与 DualPipe」那一页。',
      '长序列怎样切，见「上下文并行：Ring Attention、Ulysses 与因果负载均衡」那一页。',
      'MoE 的 expert 怎样分到卡上，见「专家并行与 all-to-all：dispatch / combine、DeepEP 与训练时的负载」那一页。',
      '模型状态怎样切到数据并行的卡上，见「ZeRO-1/2/3 与 FSDP」那一页。',
      '每层的激活怎样记账，见「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页。',
      '见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。',
      'MFU 和训练时间怎样估，见「参数量与 FLOPs（6ND）」那一页。',
      '参数 17.5 GB、梯度 17.5 GB、优化器状态 13.1 GB、激活 11.4 GB，合计 59.5 GB，放得下',
      '重算多做的前向占一步的 2.50%，MFU 的上限是 97.5%；张量并行每张卡每步发 1.20 TB，数据并行 30.6 GB',
      '拖到 1 × 8 × 8，激活是 91.3 GB，合计 139 GB，放不下，bubble 是 17.9%；再换整层重算，合计 53.5 GB，MFU 的上限降到 61.5%',
      '1 × 1 × 64 只有 ZeRO-3 加整层重算放得下（22.9 GB），数据并行每张卡每步发 1.65 TB；8 × 8 × 1 没有数据并行，ZeRO 不起作用',
      '每根条右边是每段一个小色块，顺序和条里一样，窄的段也可以指着它的色块',
      '图是示意：一个 70B 模型（',
      '约和 Llama 2 70B 一样多；激活按 GPT 式的层算',
      '反向时重算出来的那一层的激活和显存碎片都不画',
      '不是 Llama 2 70B 的 GQA 和 SwiGLU',
      '64 张 80 GB 的卡，全局 batch 256 条序列',
      '激活按 2205.05198 v1 §4 的账',
      '所以计算那一段只是 MFU 的上限',
      '序列并行反向时多出的 all-gather 不算',
      '（2104.04473 v5 §3.1 记作',
      '上下文并行和专家并行的度写成文字',
      '是一个 optimizer step 里累积的 micro-batch 数（本页的',
      '是 ring 的步号，',
      '是第几个 micro-batch，Thakur 等的',
      '是上下文并行一组里的卡数，',
      '是 Ring Attention 论文记的带宽。',
      '是 DeepSeek-V3 技术报告表 2 里一个完整的反向 chunk 的时间，它把全局 batch 写成文字，',
      '把交错的 chunk 数记作',
      '是一个位置上 logit 的最大值，',
      '是 MLP 的第二个矩阵。',
      '也是一步的 batch 大小，按样本数计，一条序列算一个样本时就是本页的',
      '是层数、头数、每个头的维度和序列长度；',
      '是论文的 batch 大小。',
      '本页读的论文版本是 2104.04473 v5、2201.12023 v3、2204.02311 v5、2205.05198 v1、2402.15627 v1、2407.21783 v3、2410.06511 v3、2412.19437 v2 和 2504.14960 v3。',
      '（2205.05198 v1 §4.2.3）',
      '（2104.04473 v5 §3.2）；整层重算时重算的前向再多 2 次',
      '后一个式子按附录 A 的正文算：选择性重算每层每个 micro-batch 多 ',
      ' 次运算，式 7 去掉词表那一项后每层是 ',
      '，是正文的 3 倍，两处对不上（本页核对的，「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页也这样说）。',
      '（本页推的）。图里一步的时间只扣 bubble 和重算',
      '怎么定（本页的读法）。',
      '纯 Python，本页可选的解法，没有手撕题。',
      'solutions/distributed/test_parallel_plan.py',
      '在 torch 2.12.0 和 2.15.0 的两套环境里都跑过',
      '的 112 / 38.5 / 26.25 / 14 GB（7B、8 张卡）、1,120 GB、约 155 GB 和 17.5 GB（70B、64 张卡）一样',
      ' 取 1,024 到 8,192，',
      '取 1、2、4、8，',
      '取 1 和 2）',
      '取 1 到 8、',
      '取 1 到 24，交错的',
      '取 2 到 4），GPT-3 按 2205.05198 表 3 切是 124 层',
      '7/39、7/23、7/15',
      'HFU/MFU 的 40/39（并在四种形状上核对',
      '，GPT-3 是 112/111；式 8 比式 7 是 14/13）和 4/3，表 1 那一行的 0.750 和 39.2%，PaLM 540B 的 1.25；计算题的 47.6%、44.2%、63.4%、48.8% 和 48.7%（也换一组形状和 H100 的峰值再算一次）',
      '再算出 39.1%',
      'ZeRO-3 每个 micro-batch 420 GB，也换一组',
      '再核对一次；放得下的配置（',
      '一直试到层数，一个节点 4 张卡时没有',
      '、每张卡 60 GB，和',
      '的 8 层小模型）；页面上计算题、对比题和「图示」一节的数（由图的孪生和解法的函数算出，再在页面的源文件里找）',
      '在全部 60 种设定上逐个对上',
      '298.49370912 GB，差末位的 0.0063',
    ],
    [
      'N = tpN_{\\text{DP}}',
      'B = N_{\\text{DP}}\\,b\\,m',
      '\\text{DDP} &= \\frac{\\Psi}{tp}\\,(2 + 2 + 12)',
      '\\text{ZeRO-3} &= \\frac{\\Psi}{tp}\\cdot\\frac{16}{N_{\\text{DP}}} = \\frac{16\\Psi}{N}',
      '\\text{一层，不重算} &= \\frac{sbh}{t}\\Big(34 + \\frac{5as}{h}\\Big)',
      '\\text{一层，选择性重算} &= \\frac{34sbh}{t}',
      '\\text{一层，整层重算} &= 2sbh',
      '\\text{第一级存的层数} &= \\frac Lp\\min(m, p)',
      'L(1 + (p - 1)/(pv))',
      'm &= \\frac{B}{N_{\\text{DP}}\\,b}',
      '\\text{bubble 占一步} &= \\frac{p - 1}{m + p - 1}',
      '(N - N_{\\text{DP}})\\,b/B',
      '\\text{张量并行} &= m\\cdot\\frac Lp\\cdot8bsh\\,\\frac{t - 1}{t}',
      '\\text{数据并行} &= 2\\cdot\\frac{\\Psi}{tp}\\cdot\\frac{N_{\\text{DP}} - 1}{N_{\\text{DP}}}',
      '\\text{流水线} &= m\\cdot\\frac{bsh}{t}',
      '(m + 1)\\Psi/(tp)',
      '3\\Psi/(tp)',
      '\\text{MFU} &= \\frac{\\text{每秒 token 数}\\times(6\\Psi + 12Lsh)}{N\\times\\text{单卡峰值}}',
      '\\frac{\\text{HFU}}{\\text{MFU}} &= \\frac{1 + 2s/9h}{1 + s/6h}\\ \\ (\\text{选择性重算})',
      '4bs^2h',
      '72bsh^2 + 12bs^2h',
      '6LH(2QT)',
      '4\\times(24Bsh^2 + 4Bs^2h)',
      '(m + 1)\\Psi',
      '3m\\Psi',
    ],
  );
  await expect(page.locator('.prose mark')).toHaveCount(1);
  await expect(page.locator('.prose mark')).toContainText('不变时，数据并行的卡越多，每条流水线的 micro-batch 越少，bubble 越大。');
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['16Ψ/(tp)', '(p − 1)/(m + p − 1)', '38%–43%']);
  for (const t of ['Llama 3 405B 在 8,192 到 16,384 张 H100 上是 38% 到 43%', '2104.04473 v5 表 1 的「峰值的 52%」含重算的那遍前向，按模型 FLOPs 约是 39%（本页算的）', '整层重算是 4/3（本页推的）', '8,192 张 H100 上是 43%、16,384 张上 41%', '3,072 到 12,288 张卡从 59.1% 降到 55.2%', '[TP, CP, PP, DP]'])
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
  expect(ids).toEqual(['2104.04473', '2201.12023', '2204.02311', '2205.05198', '2402.15627', '2407.21783', '2410.06511', '2412.19437', '2504.14960', '2609.14306', '2611.08660']);
  for (const id of ids) await expect(page.locator('#overview, .prose, #interview').filter({ hasText: id }), id).not.toHaveCount(0);
  await expect(page.locator('#references a[href="https://doi.org/10.1145/3839112"]')).toHaveCount(1);
  // MFU、HFU 的详解在别的页
  await expect(page.locator('#gl-mfu .gl-pop__link')).not.toHaveCount(0);
});

test('eight pages list it as related both ways, three point here, seven name its letters in their notation, and it is the ninth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'pipeline-parallel', 'context-parallel', 'collectives-ddp', 'activation-recompute', 'fp8-training', 'fault-tolerance']);
  const CASES = [
    ['distributed/zero-fsdp/', '#interview .qi[data-qid="zero-choose-70b"]', `把显存、bubble 和通信放在一起比张量、流水线和数据并行的几种组合，见${TITLE}。`],
    ['distributed/activation-recompute/', '.prose p', `由吞吐算 MFU、把重算和 bubble 一起算进一步的时间，见${TITLE}。`],
    ['distributed/pipeline-parallel/', '.prose p', `全局 batch、卡数和每种并行的度怎样一起定，见${TITLE}。`],
    ['distributed/tensor-parallel/', null, ''],
    ['distributed/context-parallel/', null, ''],
    ['distributed/collectives-ddp/', null, ''],
    ['distributed/fp8-training/', null, ''],
    ['distributed/fault-tolerance/', null, ''],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="distributed/parallelism-planning/"]'), p).toHaveCount(1);
    if (where) await expect(page.locator(where).filter({ hasText: text }), p).toHaveCount(1);
  }
  // 本页的「记号」点名的七页，它们的「记号」也点名本页的字母：按分句钉，字母也按顺序钉住（前后各带一个邻居）
  for (const [p, after, texts, letters] of [
    ['distributed/zero-fsdp/', '的', ['是所有的卡数（张量、流水线和数据并行的度之积，本页的', '在那一页记作', '是一条流水线一步的 micro-batch 数（本页的', '是序列长度。本页读的论文版本是 1710.03740 v3'], '|N|N|N_{\\text{DP}}|m|A|s|'],
    ['distributed/activation-recompute/', '的', ['是一条流水线一步的 micro-batch 数，交错的 chunk 数记作', '（本页的', '是全局 batch（一步的序列条数），', '是所有的卡数。字节数按'], '|m|v|m|B|N|'],
    ['distributed/pipeline-parallel/', '把', ['把全局 batch 记作', '是所有的卡数，', '和本页一样。'], '|B = N_{\\text{DP}}\\,b\\,m|N = tpN_{\\text{DP}}|m|v|p|b|'],
    ['distributed/tensor-parallel/', '的', ['是一条流水线一步的 micro-batch 数，', '是全局 batch（一步的序列条数）。「参数量与 FLOPs（6ND）」那一页用'], '|m|B|d|'],
    ['distributed/context-parallel/', '的', ['是所有的卡数（张量、流水线和数据并行的度之积），上下文并行的度和每张卡的峰值写成文字，', '是全局 batch（一步的序列条数）。本页读的论文版本是 2105.13120 v3'], '|N|B|'],
    ['distributed/collectives-ddp/', '的', ['是所有的卡数（张量、流水线和数据并行的度之积），', '是一条流水线一步的 micro-batch 数（本页的', '是流水线的级数，', '是 attention 的头数，', '是序列长度。「Batch 大小与梯度噪声尺度'], '|N|m|A|p|a|s|D|'],
    ['optimization/batch-size-noise-scale/', '的', ['也是一步的 batch 大小，按序列条数计，一条序列算一个样本。'], '|G_{\\text{est}}|B|'],
  ] as const) {
    await page.goto(p);
    const note = page.locator('.prose p').filter({ hasText: `${TITLE}${after}` });
    await expect(note, p).toHaveCount(1);
    for (const t of texts) await expect(note, `${p} ${t}`).toContainText(t);
    expect(`|${(await note.locator(ANN).allTextContents()).join('|')}|`, p).toContain(letters);
  }
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 9)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel', 'activation-recompute', 'pipeline-parallel', 'context-parallel', 'expert-parallel', 'fp8-training', 'parallelism-planning']);
  await expect(page.locator('article[data-topic="parallelism-planning"]')).toContainText('6 道面试题 · 含手撕');
});
