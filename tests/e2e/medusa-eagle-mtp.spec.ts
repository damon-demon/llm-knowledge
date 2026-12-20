import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'inference/medusa-eagle-mtp/';
const TITLE = 'Medusa、EAGLE 与 MTP：自带的草稿头';
const CODE = 'figure.ac';
const NAMES = ['独立草稿模型', 'Medusa', 'EAGLE', 'MTP'];
const TREE_LINE = 'parents.append(p)';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

/**
 * 对准细线外面的透明命中线：折线取第 1、2 个点、直线取两端，连线的中点往下 3 个单位（在 1 到 1.3 宽的细线外、10 宽的命中线里）。
 * 先确认这一点上最上面的元素就是命中线，再悬停或点一下。
 */
async function pointAtHit(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    let ends: [number, number, number, number];
    if (el instanceof SVGPolylineElement) {
      const p = el.points;
      ends = [p[0].x, p[0].y, p[1].x, p[1].y];
    } else {
      const l = el as SVGLineElement;
      ends = [l.x1.baseVal.value, l.y1.baseVal.value, l.x2.baseVal.value, l.y2.baseVal.value];
    }
    const [x, y] = [(ends[0] + ends[2]) / 2, (ends[1] + ends[3]) / 2 + 3];
    const m = (el as SVGGraphicsElement).getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('dhx__hit');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the four panels: what each draft reads, which drafts read the one before, the candidates and the readouts', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const names = await page.locator('figure.cmp [data-cmp-panel]').evaluateAll((els) => els.map((el) => el.getAttribute('data-cmp-panel')));
  expect(names).toEqual(NAMES);
  const want = [
    // 草稿读什么、串行跑几次、候选路径、节点、隐状态的箭头、读「很」的箭头、主色的箭头、草稿 token
    ['token', '2', '1', '2', 0, 1, 1, 2],
    ['隐状态', '1', '4', '6', 2, 0, 0, 4],
    ['隐状态和 token', '2', '1', '2', 1, 1, 2, 2],
    ['隐状态和 token', '2', '1', '2', 1, 1, 2, 2],
  ] as const;
  for (const [i, name] of NAMES.entries()) {
    const p = panel(page, name);
    const [input, passes, paths, nodes, bus, feed, chain, drafts] = want[i];
    for (const [key, text] of Object.entries({ input, passes, paths, nodes })) await expect(p.locator(`[data-v="${key}"]`), `${name} ${key}`).toHaveText(text);
    await expect(p.locator('.dhx__bus'), name).toHaveCount(bus);
    await expect(p.locator('.dhx__input .dhx__feed'), name).toHaveCount(feed);
    await expect(p.locator('.dhx__chain .dhx__line'), name).toHaveCount(chain);
    await expect(p.locator('.dhx__tok--draft'), name).toHaveCount(drafts);
    await expect(p.locator('.dhx__tok--target'), name).toHaveCount(1);
    await expect(p.locator('.dhx__box'), name).toHaveCount(2);
  }
  await expect(panel(page, 'Medusa').locator('.dhx__edge')).toHaveCount(6);
  await expect(panel(page, 'EAGLE').locator('.dhx__carry-t')).toHaveText('特征');
  await expect(panel(page, 'MTP').locator('.dhx__carry-t')).toHaveText('隐状态');
  await expect(panel(page, 'MTP').locator('.dhx__box text')).toHaveText(['模块 1', '模块 2']);
  const table = page.locator('figure.cmp .cmp__table');
  await expect(table.locator('thead th')).toHaveText(['做法', '额外参数', '训练', '草稿自回归', '无损', '代表加速']);
  await expect(table.locator('tbody th')).toHaveText(NAMES);
  await expect(table.locator('tbody tr td:nth-of-type(3)')).toHaveText(['是', '否', '是，在特征上', '是，深度之间']);
  await expect(table.locator('tbody tr td:nth-of-type(5)')).toHaveText(['3.4 倍', '2.18 倍', '3.01 倍', '1.8 倍']);
  expect(errors).toEqual([]);
});

test('pointing at a draft box, an input arrow, an accent arrow or a tree edge lights the same thing in every panel, its readouts, its column and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 草稿的框：4 个面板的框、维度表「额外参数」一列（表头和 4 格）；代码里没有这一行
  await point(panel(page, 'EAGLE').locator('.dhx__box').first(), mobile);
  await expect(page.locator('.dhx__draft[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(5);
  await expect(lit).toHaveCount(0);
  await expect(page.locator('[data-hl-on]')).toHaveCount(9);
  // 送进草稿的箭头：4 个面板的这一组、4 行「草稿读」
  await pointAtHit(page, panel(page, '独立草稿模型').locator('.dhx__input .dhx__hit').first(), mobile);
  await expect(page.locator('.dhx__row[data-hl-on] [data-v="input"]')).toHaveText(['token', '隐状态', '隐状态和 token', '隐状态和 token']);
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
  // 主色的箭头：除 Medusa 外 3 个面板、4 行「串行跑」、维度表「草稿自回归」一列
  await pointAtHit(page, panel(page, 'EAGLE').locator('.dhx__chain .dhx__hit').first(), mobile);
  await expect(page.locator('.dhx__chain[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('.dhx__row[data-hl-on] [data-v="passes"]')).toHaveText(['2', '1', '2', '2']);
  await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(5);
  await expect(page.locator('[data-hl-on]')).toHaveCount(12);
  // Medusa 候选之间的连线：连线、4 行「候选」、candidate_tree 记下父节点的一行
  await pointAtHit(page, panel(page, 'Medusa').locator('.dhx__tree .dhx__hit').first(), mobile);
  await expect(page.locator('.dhx__row[data-hl-on] [data-v="paths"]')).toHaveText(['1', '4', '1', '1']);
  await expect(lit).toContainText(TREE_LINE);
  await expect(page.locator('[data-hl-on]')).toHaveCount(6);
  // 读数那一行也点亮图里的东西
  await point(panel(page, 'MTP').locator('.dhx__row[data-hl="chain"]'), mobile);
  await expect(page.locator('.dhx__chain[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('[data-hl-on]')).toHaveCount(12);
});

test('the linked line of the code lights the tree, the candidate readouts and nothing else', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const line = page.locator(`${CODE} .ac__ln[data-hl="tree"]`);
  await expect(line).toHaveCount(1);
  await expect(line).toContainText(TREE_LINE);
  await line.scrollIntoViewIfNeeded();
  await point(line.locator('span').first(), mobile);
  await expect(page.locator('.dhx__tree[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(6);
});

test('the code is the candidate tree, its mask and its verification, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/medusa_eagle_mtp.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def candidate_tree(sizes):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(1);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['投机解码：draft–verify 与无损的拒绝采样', 'Diffusion 语言模型：masked diffusion、LLaDA 与 block diffusion']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the target token and the draft outlines keep the accent, the draft boxes the latent stroke in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const p = panel(page, 'EAGLE');
  expect(await p.locator('.dhx__tok--target').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await p.locator('.dhx__tok--draft').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await p.locator('.dhx__chain .dhx__line').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await p.locator('.dhx__box rect').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--viz-latent'));
  expect(await p.locator('[data-v="passes"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('two by two on desktop and one column on mobile, with no arrows, and the labels fit their boxes', async ({ page }, info) => {
  await page.goto(URL);
  const b = await Promise.all(NAMES.map(async (n) => (await panel(page, n).locator('.cmp__panel').boundingBox())!));
  if (info.project.name === 'mobile') {
    for (let i = 1; i < 4; i++) expect(b[i].y, NAMES[i]).toBeGreaterThan(b[i - 1].y + b[i - 1].height - 1);
  } else {
    expect(Math.abs(b[1].y - b[0].y)).toBeLessThan(1);
    expect(Math.abs(b[3].y - b[2].y)).toBeLessThan(1);
    expect(Math.abs(b[2].x - b[0].x)).toBeLessThan(1);
    expect(b[2].y).toBeGreaterThan(b[0].y + b[0].height - 1);
  }
  for (const x of b) expect(Math.abs(x.width - b[0].width)).toBeLessThan(1);
  for (const arrow of await page.locator('figure.cmp .cmp__arrow').all()) await expect(arrow).toBeHidden();
  // 按实际渲染的字宽量（viewBox 宽 300）：框里的字左右各留 2，token 框宽 30，隐状态的小框宽 48；「输出头」在 x = 55 到第一个框左边（x = 114）之间；位置号在 100 宽的一列里
  const m = await page.locator('figure.cmp .cmp__panels').evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room }));
    return [
      ...all('.dhx__box text', 72 - 4),
      ...all('.dhx__tok-t, .dhx__tok-d', 30 - 4),
      ...all('.dhx__port-t', 48 - 4),
      ...all('.dhx__lab:not(.dhx__carry-t)', 114 - 55),
      ...all('.dhx__carry-t', 100 - 4),
      ...all('.dhx__pos', 100 - 4),
    ];
  });
  expect(m.length).toBe(8 + (4 + 10) + 4 + 4 + 2 + 12);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
  await expectFiguresFit(page);
});

test('the glossary sends EAGLE here and MTP to mtp-objective; speculative-decoding and diffusion-lm point here and back, and mtp-objective is related', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-eagle', '#gl-mtp']) await expect(page.locator(id), id).toHaveCount(1);
  await expect(page.locator('#gl-eagle .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  await expect(page.locator('#gl-mtp .gl-pop__link')).toHaveAttribute('href', /pretraining\/mtp-objective\/$/);
  const others = ['inference/speculative-decoding', 'architectures/diffusion-lm'];
  await expect(page.locator('#related a')).toHaveCount(others.length + 1);
  await expect(page.locator('#related a[href$="pretraining/mtp-objective/"]')).toHaveCount(1);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/medusa-eagle-mtp/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await expect(page.locator('#gl-eagle .gl-pop__link'), `${other} #gl-eagle`).toHaveAttribute('href', /inference\/medusa-eagle-mtp\/$/);
    await expect(page.locator('#gl-mtp .gl-pop__link'), `${other} #gl-mtp`).toHaveAttribute('href', /pretraining\/mtp-objective\/$/);
    await page.goto(URL);
  }
});

test('the inference module lists medusa-eagle-mtp eleventh, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(7, 11)).toEqual(['sampling-strategies', 'constrained-decoding', 'speculative-decoding', 'medusa-eagle-mtp']);
  await expect(page.locator('article[data-topic="medusa-eagle-mtp"]')).toContainText('5 道面试题 · 含手撕');
});
