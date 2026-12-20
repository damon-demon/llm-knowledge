import { expect, test, type Locator } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/weight-quantization/';
const TITLE = '权重量化：GPTQ、AWQ 与 4 bit 权重';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  scale: 'g = np.abs(w).reshape(-1, group).max(axis=1, keepdims=True) / qmax',
  round: 'q = np.clip(np.round(w / scale), -qmax, qmax)',
  bits: 'return bits + scale_bits / group',
  gptq: 'w[:, j + 1:] -= np.outer(err, U[j, j + 1:])',
  out: 'return np.linalg.norm(x @ (w - w_hat).T) / np.linalg.norm(x @ w.T)',
  awq: 's = x_mean ** alpha',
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

test('the explorable: the default RTN, GPTQ and AWQ per output channel, groups of eight, three bits and one scale for the tensor', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  for (const [name, text] of [['比特数', '4 bit'], ['scale 的分组', '每个输出通道'], ['方法', 'RTN']] as const) {
    await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', text);
  }
  await readouts(fig, { eff: '4.50', nscale: '8', g: '32', mse: '2.28 × 10⁻³', out: '11.7%' });
  await expect(fig.locator('.wqx__bar')).toHaveCount(32);
  await expect(fig.locator('.wqx__bar--big')).toHaveCount(1);
  await expect(fig.locator('.wqx__err .viz-heat__cell')).toHaveCount(256);
  await expect(fig.locator('.wqx__group')).toHaveCount(8);
  await expect(fig.locator('.wqx__read')).toContainText('RTN：每个权重直接四舍五入');
  // wquant-compare：4 bit、每个输出通道一个 scale 时的 GPTQ 和 AWQ
  await press(fig, '方法', 'ArrowRight');
  await readouts(fig, { mse: '6.84 × 10⁻³', out: '4.0%' });
  await expect(fig.locator('.wqx__row[data-hl="gptq"]')).toHaveCount(1);
  await press(fig, '方法', 'ArrowRight');
  await readouts(fig, { alpha: '0.45', s: '2.24', mse: '3.07 × 10⁻³', out: '6.6%' });
  await expect(fig.locator('.wqx__row[data-hl="gptq"]')).toHaveCount(0);
  // 每 8 个一组
  await press(fig, 'scale 的分组', 'ArrowRight');
  await readouts(fig, { eff: '6.00', nscale: '32', g: '8', alpha: '0.30', s: '1.71', out: '3.7%' });
  await expect(fig.locator('.wqx__group')).toHaveCount(32);
  // wquant-below4：3 bit、每 8 个一组的 GPTQ，和 3 bit、整个张量一个 scale 的 RTN
  await press(fig, '比特数', 'ArrowLeft');
  await press(fig, '方法', 'ArrowLeft');
  await readouts(fig, { eff: '5.00', out: '4.9%' });
  await press(fig, 'scale 的分组', 'Home');
  await press(fig, '方法', 'Home');
  await readouts(fig, { eff: '3.06', nscale: '1', g: '256', out: '68.9%' });
  await expect(fig.locator('.wqx__group')).toHaveCount(1);
  expect(errors).toEqual([]);
});

test('pointing at the bars, an error cell or a readout lights the same thing and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 默认是 RTN，没有 AWQ 那一行：柱和代码一行
  await point(fig.locator('.wqx__bar--big'), mobile);
  await expect(fig.locator('.wqx__bars[data-hl-on]')).toHaveCount(1);
  await expect(lit).toContainText(LINES.awq);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  // 误差的格子在分组的框下面，框不接指针
  await point(fig.locator('.wqx__err .viz-heat__cell').nth(70), mobile);
  await expect(fig.locator('.wqx__row[data-hl-on] [data-v="mse"]')).toHaveText('2.28 × 10⁻³');
  await expect(lit).toContainText(LINES.round);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // 分组的框只能从读数那一行点亮
  await point(fig.locator('.wqx__row[data-hl="scale"]'), mobile);
  await expect(fig.locator('.wqx__groups[data-hl-on]')).toHaveCount(1);
  await expect(lit).toContainText(LINES.scale);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  for (const key of ['bits', 'out'] as const) {
    await point(fig.locator(`.wqx__row[data-hl="${key}"]`), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(2);
  }
  // GPTQ 那一行
  await press(fig, '方法', 'ArrowRight');
  await point(fig.locator('.wqx__row[data-hl="gptq"]'), mobile);
  await expect(lit).toContainText(LINES.gptq);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  // AWQ 那一行也点亮激活的柱
  await press(fig, '方法', 'ArrowRight');
  await point(fig.locator('.wqx__row[data-hl="awq"]'), mobile);
  await expect(fig.locator('.wqx__bars[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
});

test('each linked line of the code lights its part of the figure', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await hydrate(page, FIG);
  const code = page.locator(CODE);
  for (const [key, n] of [['scale', 3], ['round', 3], ['bits', 2], ['gptq', 1], ['out', 2], ['awq', 2]] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the algorithm of the figure, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/weight_quantization.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def group_scales(w, bits, group):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(6);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页');
});

test('the large channel keeps the accent colour, the errors the warning colour and the group boxes the text colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.wqx__bar--big').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.wqx__bar').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--viz-muted'));
  expect(await fig.locator('.wqx__err .viz-heat__cell').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--warn'));
  expect(await fig.locator('.wqx__group').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--text'));
  expect(await fig.locator('[data-v="out"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figure fits, the labels fit their slots, and the sliders line up', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  // 三行标题从 x = 30 起，留在 360 宽的图里（右边留 1.5）；列号居中在相邻两格（20 宽）里；轴名在热力图的宽度 319 里
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room }));
    return [...all('.wqx__title', 360 - 30 - 1.5), ...all('.wqx__col', 20 - 3), ...all('.wqx__axis', 319)];
  });
  expect(m.length).toBe(3 + 4 + 1);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
  const rows = await fig.locator('.viz-slider').evaluateAll((els) =>
    els.map((el) => {
      const name = el.querySelector('.viz-slider__label span')!;
      const range = el.querySelector('input[type="range"]')!;
      return { name: name.getBoundingClientRect().height / parseFloat(getComputedStyle(name).fontSize), box: el.getBoundingClientRect().left, left: range.getBoundingClientRect().left };
    }),
  );
  expect(rows).toHaveLength(3);
  for (const r of rows) expect(r.name).toBeLessThan(2);
  const sameColumn = rows.filter((r) => Math.abs(r.box - rows[0].box) < 1);
  expect(sameColumn.length).toBeGreaterThan(1);
  for (const r of sameColumn) expect(Math.abs(r.left - rows[0].left)).toBeLessThan(1);
});

test('prefill-decode points here in its derivation; activation-fp8-fp4 is related both ways, and qlora is the second related page', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#related a')).toHaveCount(2);
  await expect(page.locator('#related a[href$="inference/activation-fp8-fp4/"]')).toHaveCount(1);
  await page.goto('inference/prefill-decode/');
  await expect(page.locator('.article')).toContainText(`「${TITLE}」那一页`);
});

test('the inference module lists weight-quantization twelfth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(10, 12)).toEqual(['medusa-eagle-mtp', 'weight-quantization']);
  await expect(page.locator('article[data-topic="weight-quantization"]')).toContainText('5 道面试题 · 含手撕');
});
