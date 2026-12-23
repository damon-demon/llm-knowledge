import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/moe-inference/';
const TITLE = 'MoE 推理：大规模专家并行、负载均衡与 attention–FFN 分离';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  tpe: 'return [batch * p for p in q]',
  ridge: 'return batch * k / active',
  gpu: 'return [sum(tokens[g * per:(g + 1) * per]) for g in range(gpus)]',
  a2a: 'return 2 * k * hidden * nbytes * (gpus - 1) / gpus',
} as const;

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};
const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const press = async (fig: Locator, name: string, key: string, times = 1) => {
  const s = slider(fig, name);
  await s.focus();
  for (let i = 0; i < times; i++) await s.press(key);
};
const bars = async (fig: Locator, experts: number, hot: number, gpus: number, seps: number) => {
  await expect(fig.locator('.mie__bar')).toHaveCount(experts);
  await expect(fig.locator('.mie__bar--hot')).toHaveCount(hot);
  await expect(fig.locator('.mie__gpu')).toHaveCount(gpus);
  await expect(fig.locator('.mie__sep')).toHaveCount(seps);
};

/** 对准虚线外面的透明命中线：取线段上 at 处的一点，往下挪 dy 个单位（在 1 宽的虚线外、8 宽的命中线里），先确认这一点上最上面的是命中线 */
async function pointAtHit(page: Page, hit: Locator, mobile: boolean, at: number, dy: number) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate(
    (el, [t, d]) => {
      const l = el as SVGLineElement;
      const [x1, y1, x2, y2] = [l.x1.baseVal.value, l.y1.baseVal.value, l.x2.baseVal.value, l.y2.baseVal.value];
      const [x, y] = [x1 + (x2 - x1) * t, y1 + (y2 - y1) * t + d];
      const m = l.getScreenCTM()!;
      return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
    },
    [at, dy],
  );
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('mie__hit');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the explorable: the default, eight and sixty-four GPUs with the batch they gather, skewed routing, and more GPUs than experts', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  for (const [name, text] of [['expert 数 E', '256'], ['每个 token 选 k 个', '8'], ['batch（token 数）', '64'], ['专家并行的卡数', '8 张'], ['路由', '均匀']] as const) {
    await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', text);
  }
  await readouts(fig, { mean: '2', active: '222', per: '2.3', ai: '2.3', max: '2', bound: '受显存带宽限制', epg: '32', imb: '1', a2a: '196', step: '12.3' });
  await bars(fig, 256, 0, 8, 7);
  await expect(fig.locator('.mie')).toHaveAttribute('data-routing', '均匀');
  await press(fig, '路由', 'ArrowRight');
  await readouts(fig, { active: '145', ai: '3.53', max: '64', imb: '1.62' });
  await expect(fig.locator('.mie')).toHaveAttribute('data-routing', '偏斜');
  // moe-inf-compare：8 张卡、一步 512 个 token，均匀和偏斜
  await press(fig, '路由', 'Home');
  await press(fig, 'batch（token 数）', 'ArrowRight', 3);
  await readouts(fig, { mean: '16', active: '256', ai: '16', max: '16', imb: '1', step: '98' });
  await press(fig, '路由', 'ArrowRight');
  await readouts(fig, { active: '252', ai: '16.2', max: '512', imb: '1.62' });
  await bars(fig, 256, 4, 8, 7);
  // 64 张卡、一步 4096 个 token：卡多于 16 张时不画分隔线
  await press(fig, 'batch（token 数）', 'End');
  await press(fig, '专家并行的卡数', 'End');
  await readouts(fig, { mean: '128', ai: '128', max: '4096', bound: '受显存带宽限制', epg: '4', imb: '8.17', a2a: '221', step: '882' });
  await bars(fig, 256, 37, 64, 0);
  await press(fig, '路由', 'Home');
  await readouts(fig, { max: '128', imb: '1' });
  await bars(fig, 256, 0, 64, 0);
  // 8 个 expert、64 张卡：只用到 8 张，每个 token 选中全部 8 个，过了拐点
  await press(fig, 'expert 数 E', 'Home');
  await readouts(fig, { mean: '4096', active: '8', ai: '4096', bound: '受算力限制', epg: '1', a2a: '196', step: '784' });
  await bars(fig, 8, 8, 8, 7);
  await expect(fig.locator('.mie__row[data-hl="gpu"]')).toContainText('（卡比 expert 多，只用到 8 张）');
  await press(fig, '每个 token 选 k 个', 'Home');
  await readouts(fig, { mean: '512', ai: '512', a2a: '24.5', step: '98' });
  await press(fig, '专家并行的卡数', 'Home');
  await readouts(fig, { epg: '8', imb: '1', a2a: '0', step: '0' });
  await bars(fig, 8, 8, 1, 0);
  await expect(fig.locator('.mie__row[data-hl="gpu"]')).not.toContainText('只用到');
  expect(errors).toEqual([]);
});

test('pointing at the bars, the ridge, a GPU or a readout lights the same thing and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  await point(fig.locator('.mie__bar').nth(100), mobile);
  await expect(fig.locator('.mie__bars[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.mie__row[data-hl-on] [data-v="mean"]')).toHaveText('2');
  await expect(lit).toContainText(LINES.tpe);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // 拐点的虚线外面有一条透明的命中线
  await pointAtHit(page, fig.locator('.mie__ridge .mie__hit'), mobile, 0.5, 3);
  await expect(fig.locator('.mie__ridge[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.mie__row[data-hl-on] [data-v="bound"]')).toHaveText('受显存带宽限制');
  await expect(lit).toContainText(LINES.ridge);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(fig.locator('.mie__gpu').nth(2), mobile);
  await expect(fig.locator('.mie__gpus[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.mie__row[data-hl-on] [data-v="epg"]')).toHaveText('32');
  await expect(lit).toContainText(LINES.gpu);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // all-to-all 只有读数和代码
  await point(fig.locator('.mie__row[data-hl="a2a"]'), mobile);
  await expect(lit).toContainText(LINES.a2a);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
});

test('each linked line of the code lights its part of the figure', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await hydrate(page, FIG);
  const code = page.locator(CODE);
  for (const [key, n] of [['tpe', 3], ['ridge', 3], ['gpu', 3], ['a2a', 2]] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the model of the figure plus the replication, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/moe_inference.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def select_probs(experts, k, skew=False):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「PD 分离：prefill 与 decode 分到不同的 GPU」那一页');
  await expect(page.locator('.article')).toContainText('token 平均分在各卡上、路由和 token 在哪张卡无关时，平均'); // 和专家并行那一页的条件一样
});

test('the hot experts keep the accent colour, the ridge the warning colour and the GPUs the latent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await press(fig, '路由', 'ArrowRight');
  await press(fig, 'batch（token 数）', 'End');
  await expect(fig.locator('.mie__bar--hot')).toHaveCount(37);
  const accent = await tokenColor(page, '--accent');
  const fill = (l: Locator) => l.evaluate((el) => getComputedStyle(el).fill);
  const stroke = (l: Locator) => l.evaluate((el) => getComputedStyle(el).stroke);
  expect(await fill(fig.locator('.mie__bar--hot').first())).toBe(accent);
  expect(await fill(fig.locator('.mie__bar:not(.mie__bar--hot)').first())).toBe(await tokenColor(page, '--viz-muted'));
  expect(await stroke(fig.locator('.mie__ridge-l'))).toBe(await tokenColor(page, '--warn'));
  expect(await fill(fig.locator('.mie__gpu').first())).toBe(await tokenColor(page, '--viz-latent'));
  expect(await stroke(fig.locator('.mie__mean'))).toBe(await tokenColor(page, '--text'));
  expect(await fig.locator('[data-v="imb"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figure fits, the labels fit their slots, and the sliders line up', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  // 两行标题从 x = 36 起，留在 300 宽的图里（右边留 1.5）；刻度右对齐在 x = 33；轴名居中在柱的宽度 256 里。64 张卡时轴名最长
  await press(fig, '专家并行的卡数', 'End');
  await expect(fig.locator('.mie__axis')).toHaveText('expert 0 到 255，按编号连续地分给 64 张卡');
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room }));
    return [...all('.mie__title', 300 - 36 - 1.5), ...all('.mie__ax', 33 - 1), ...all('.mie__axis', 292 - 36)];
  });
  expect(m.length).toBe(2 + 4 + 1);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
  await expectFiguresFit(page);
  const rows = await fig.locator('.viz-slider').evaluateAll((els) =>
    els.map((el) => {
      const name = el.querySelector('.viz-slider__label span')!;
      const range = el.querySelector('input[type="range"]')!;
      return { name: name.getBoundingClientRect().height / parseFloat(getComputedStyle(name).fontSize), box: el.getBoundingClientRect().left, left: range.getBoundingClientRect().left };
    }),
  );
  expect(rows).toHaveLength(5);
  for (const r of rows) expect(r.name).toBeLessThan(2);
  const sameColumn = rows.filter((r) => Math.abs(r.box - rows[0].box) < 1);
  expect(sameColumn.length).toBeGreaterThan(1);
  for (const r of sameColumn) expect(Math.abs(r.left - rows[0].left)).toBeLessThan(1);
});

test('the glossary sends EP to expert-parallel; moe-basics points here in its trade-offs, and moe-basics, moe-load-balancing, pd-disaggregation and expert-parallel are related both ways', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-ep')).toHaveCount(1);
  await expect(page.locator('#gl-ep .gl-pop__link')).toHaveAttribute('href', /\/distributed\/expert-parallel\/$/); // 详解在专家并行那一页
  const others = ['architectures/moe-basics', 'architectures/moe-load-balancing', 'inference/pd-disaggregation', 'distributed/expert-parallel'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/moe-inference/"]'), other).toHaveCount(1);
    await page.goto(URL);
  }
  await page.goto('architectures/moe-basics/');
  await expect(page.locator('#interview .qi[data-qid="moe-basics-tradeoffs"]')).toContainText(`「${TITLE}」那一页`);
});

test('the inference module lists moe-inference fourteenth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(12, 14)).toEqual(['activation-fp8-fp4', 'moe-inference']);
  await expect(page.locator('article[data-topic="moe-inference"]')).toContainText('5 道面试题 · 含手撕');
});
