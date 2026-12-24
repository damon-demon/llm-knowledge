import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'inference/activation-fp8-fp4/';
const TITLE = '激活量化与低精度格式：SmoothQuant、FP8、FP4 与 KV 量化';
const CODE = 'figure.ac';
const NAMES = ['INT8', 'FP8 E4M3', 'MXFP4', 'NVFP4'];
const E2M1_LINE = 'i = i + (tie & (i % 2 == 1)).long()';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

/**
 * 对准细线外面的透明命中线：取线段上 at 处的一点，往下挪 dy 个单位（在 1 到 1.6 宽的细线外、8 宽的命中线里）。
 * 先确认这一点上最上面的元素就是命中线，再悬停或点一下。
 */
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
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('lbp__hit');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the four panels: the shared scales, the outlier, the values that became zero and the readouts', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const names = await page.locator('figure.cmp [data-cmp-panel]').evaluateAll((els) => els.map((el) => el.getAttribute('data-cmp-panel')));
  expect(names).toEqual(NAMES);
  const want = [
    // 平均比特数、scale、离群值量化成、其余 31 个的平均误差、变成 0 的个数、括号（共用一个 scale 的块）
    ['8', '0.181', '23', '0.0487', '2', 1],
    ['8', '0.0513', '23', '0.0115', '0', 1],
    ['4.25', '4', '24', '0.562', '26', 1],
    ['4.5', '3.83、0.188', '23', '0.297', '13', 2],
  ] as const;
  for (const [i, name] of NAMES.entries()) {
    const p = panel(page, name);
    const [bits, scale, out, err, zeros, blocks] = want[i];
    for (const [key, text] of Object.entries({ bits, scale, out, err, zeros })) await expect(p.locator(`[data-v="${key}"]`), `${name} ${key}`).toHaveText(text);
    await expect(p.locator('.lbp__tick'), name).toHaveCount(31);
    await expect(p.locator('.lbp__tick--zero'), name).toHaveCount(Number(zeros));
    await expect(p.locator('.lbp__err'), name).toHaveCount(32);
    await expect(p.locator('.lbp__bar--out'), name).toHaveCount(2);
    await expect(p.locator('.lbp__br'), name).toHaveCount(blocks);
    await expect(p.locator('.lbp__out'), name).toHaveText(`23 → ${out}`);
  }
  await expect(panel(page, 'INT8').locator('.lbp__scale text')).toHaveText(['这个 token 共用 scale 0.181']);
  await expect(panel(page, 'NVFP4').locator('.lbp__scale text')).toHaveText(['16 个共用 scale 3.83', '16 个共用 scale 0.188']);
  const table = page.locator('figure.cmp .cmp__table');
  await expect(table.locator('thead th')).toHaveText(['格式', '平均比特数', '元素的范围', 'scale 的粒度和格式', '硬件', '用途']);
  await expect(table.locator('tbody th')).toHaveText(NAMES);
  await expect(table.locator('tbody tr td:nth-of-type(1)')).toHaveText(['约 8', '约 8', '4.25', '4.5']);
  await expect(table.locator('tbody tr td:nth-of-type(4)')).toHaveText(['A100、H100', 'H100、B200', 'B200', 'B200']);
  expect(errors).toEqual([]);
});

test('pointing at a quantized value, a bracket, the errors or a readout lights the same thing in every panel, its column and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  const cells = page.locator('figure.cmp .cmp__table [data-hl-on]');
  // MXFP4 量化后的短横：MXFP4 和 NVFP4 的短横、离群值的标注、读数，和 e2m1 舍入的那一行
  await pointAtHit(page, panel(page, 'MXFP4').locator('.lbp__q .lbp__hit').first(), mobile, 0.5, 3);
  await expect(page.locator('.lbp__q[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('.lbp__out[data-hl-on]')).toHaveText(['23 → 24', '23 → 23']);
  await expect(page.locator('.lbp__row[data-hl-on] [data-v="out"]')).toHaveText(['24', '23']);
  await expect(lit).toContainText(E2M1_LINE);
  await expect(page.locator('[data-hl-on]')).toHaveCount(7);
  // 括号：4 个面板的 scale、4 行读数、维度表「scale 的粒度和格式」一列（表头和 4 格）、代码里算 scale 的 4 行
  await pointAtHit(page, panel(page, 'NVFP4').locator('.lbp__scale .lbp__hit').first(), mobile, 0.25, -3);
  await expect(page.locator('.lbp__scale[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('.lbp__row[data-hl-on] [data-v="scale"]')).toHaveText(['0.181', '0.0513', '4', '3.83、0.188']);
  await expect(cells).toHaveCount(5);
  await expect(lit).toHaveCount(4);
  await expect(page.locator('[data-hl-on]')).toHaveCount(17);
  // 误差柱：4 个面板的误差、4 行读数；维度表和代码里没有
  await point(panel(page, 'INT8').locator('.lbp__errhit'), mobile);
  await expect(page.locator('.lbp__errs[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('.lbp__row[data-hl-on] [data-v="err"]')).toHaveText(['0.0487', '0.0115', '0.562', '0.297']);
  await expect(cells).toHaveCount(0);
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
  // 平均比特数那一行读数：4 行读数、维度表「平均比特数」一列、avg_bits 的一行
  await point(panel(page, 'NVFP4').locator('.lbp__row[data-hl="bits"]'), mobile);
  await expect(page.locator('.lbp__row[data-hl-on] [data-v="bits"]')).toHaveText(['8', '8', '4.25', '4.5']);
  await expect(cells).toHaveCount(5);
  await expect(page.locator('[data-hl-on]')).toHaveCount(10);
  // INT8 和 FP8 的短横各自只点亮自己的面板、读数和代码里的一行
  for (const name of ['INT8', 'FP8 E4M3']) {
    await pointAtHit(page, panel(page, name).locator('.lbp__q .lbp__hit').first(), mobile, 0.5, 3);
    await expect(panel(page, name).locator('.lbp__q[data-hl-on]'), name).toHaveCount(1);
    await expect(lit, name).toHaveCount(1);
    await expect(page.locator('[data-hl-on]'), name).toHaveCount(4);
  }
});

test('the e2m1 line of the code lights the MXFP4 and NVFP4 values and nothing else', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const line = page.locator(`${CODE} .ac__ln[data-hl="e2m1"]`);
  await expect(line).toHaveCount(1);
  await expect(line).toContainText(E2M1_LINE);
  await line.scrollIntoViewIfNeeded();
  await point(line.locator('span').first(), mobile);
  await expect(page.locator('[data-lbp="mxfp4"] .lbp__q[data-hl-on], [data-lbp="nvfp4"] .lbp__q[data-hl-on]')).toHaveCount(2);
  await expect(page.locator('[data-hl-on]')).toHaveCount(7);
});

test('the code is SmoothQuant, the four formats and KIVI, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/activation_fp8_fp4.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def smooth_quant_scales(x_absmax, w_absmax, alpha=0.5):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(8);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['权重量化：GPTQ、AWQ 与 4 bit 权重', 'FlashAttention 1/2/3：分块、online softmax 与 split-KV', '训推不一致与修正']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the quantized values and the readouts keep the accent, the zeros and the errors the warning colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const warn = await tokenColor(page, '--warn');
  const p = panel(page, 'MXFP4');
  expect(await p.locator('.lbp__tick:not(.lbp__tick--zero)').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await p.locator('.lbp__tick--zero').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(warn);
  expect(await p.locator('.lbp__err').first().evaluate((el) => getComputedStyle(el).fill)).toBe(warn);
  expect(await p.locator('.lbp__bar').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--viz-muted'));
  expect(await p.locator('[data-v="err"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('two by two on desktop and one column on mobile, with no arrows, and the labels fit their room', async ({ page }, info) => {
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
  // 按实际渲染的字宽量（viewBox 宽 300）：scale 写在括号下面，左右各留 2；坐标轴的字在 x = 26 左边；离群值的标注到右边框为止
  const m = await page.locator('figure.cmp .cmp__panels').evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const out: { label: string | null; len: number; room: number }[] = [];
    for (const p of root.querySelectorAll('[data-lbp]')) {
      const texts = [...p.querySelectorAll('.lbp__scale text')];
      for (const t of texts) out.push({ label: t.textContent, len: len(t), room: (32 / texts.length) * 8.25 - 2 - 4 });
      for (const t of p.querySelectorAll('.lbp__ax')) out.push({ label: t.textContent, len: len(t), room: 26 });
      for (const t of p.querySelectorAll('.lbp__out')) out.push({ label: t.textContent, len: len(t), room: 300 - Number(t.getAttribute('x')) });
    }
    return out;
  });
  expect(m.length).toBe(5 + 4 * 6 + 4);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
  await expectFiguresFit(page);
});

test('the glossary sends INT8, INT4, FP4, MXFP4, NVFP4 and FP8 here; weight-quantization, flash-attention, train-inference-mismatch and fp8-training point here and back', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-int8', '#gl-int4', '#gl-fp4', '#gl-mxfp4', '#gl-nvfp4', '#gl-fp8']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  const others = ['inference/weight-quantization', 'inference/flash-attention', 'alignment-rl/train-inference-mismatch', 'distributed/fp8-training'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/activation-fp8-fp4/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    if (other !== 'inference/weight-quantization') {
      await expect(page.locator('#gl-fp8 .gl-pop__link'), other).toHaveAttribute('href', /inference\/activation-fp8-fp4\/$/);
    }
    await page.goto(URL);
  }
});

test('the inference module lists activation-fp8-fp4 thirteenth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(11, 13)).toEqual(['weight-quantization', 'activation-fp8-fp4']);
  await expect(page.locator('article[data-topic="activation-fp8-fp4"]')).toContainText('6 道面试题 · 含手撕');
});
