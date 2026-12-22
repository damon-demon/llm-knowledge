import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'sft-peft/qlora/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「QLoRA：NF4、双重量化与微调的显存账」那一页';
const SLIDERS = ['模型', '秩 r', '块大小', '双重量化'] as const;
const LINES = {
  mem: 'qlora = weights + BYTES_FROZEN * (total - lin) + BYTES_TRAIN * n_lora',
  bits: 'return 8 / block + 32 / (block * DQ_BLOCK)',
  nf4: 'return v / v.max()',
  int4: 'return np.arange(-7, 8) / 7',
} as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const reads = (fig: Locator) => Promise.all(['full', 'lora', 'qlora', 'bits', 'consts', 'nf4', 'int4'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

test('every slider track is wider than 100px and every name is one line; Llama 3 8B at r = 64: 128.5, 18.7 and 8.4 GB, 4.127 bit, and the errors move with the block', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.qlx');
  // 名字写短（D190 以后放不下会换行）：每个滑块的轨道都要比 100 像素宽，名字只占一行（一行约 23px）
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  for (const [name, v] of [['模型', 'Llama 3 8B'], ['秩 r', '64'], ['块大小', '64'], ['双重量化', '开']] as const) await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', v);
  await expect(box).toHaveAttribute('data-model', 'Llama 3 8B');
  expect(await reads(fig)).toEqual(['128.5 GB', '18.7 GB', '8.4 GB', '4.127', '0.127', '8.60 × 10⁻³', '11.76 × 10⁻³']);
  await expect(fig.locator('.qlx__bar')).toHaveCount(3);
  await expect(fig.locator('.qlx__bar[data-row="QLoRA"] rect')).toHaveCount(4);
  await expect(fig.locator('.qlx__bar[data-row="全量微调"] polygon')).toHaveCount(1);
  await expect(fig.locator('.qlx__gpu')).toHaveCount(1);
  await expect(fig.locator('.qlx__levels--nf4 line')).toHaveCount(16);
  await expect(fig.locator('.qlx__levels--int4 line')).toHaveCount(15);
  // 关掉双重量化：常数 0.5 bit，QLoRA 8.7 GB
  await slider(fig, '双重量化').press('Home');
  await expect(box).toHaveAttribute('data-dq', 'off');
  expect(await reads(fig)).toEqual(['128.5 GB', '18.7 GB', '8.7 GB', '4.500', '0.500', '8.60 × 10⁻³', '11.76 × 10⁻³']);
  // 每 32 个一块：常数 1 bit，误差变小
  await slider(fig, '块大小').press('Home');
  await expect(box).toHaveAttribute('data-block', '32');
  expect(await reads(fig)).toEqual(['128.5 GB', '18.7 GB', '9.1 GB', '5.000', '1.000', '7.67 × 10⁻³', '9.40 × 10⁻³']);
  // 每 256 个一块、开双重量化：常数只剩 0.032 bit，INT4 的误差涨得更快
  await slider(fig, '块大小').press('End');
  await slider(fig, '双重量化').press('End');
  await expect(box).toHaveAttribute('data-block', '256');
  await expect(box).toHaveAttribute('data-dq', 'on');
  expect(await reads(fig)).toEqual(['128.5 GB', '18.7 GB', '8.3 GB', '4.032', '0.032', '9.72 × 10⁻³', '16.09 × 10⁻³']);
  // 换成 70B：三条竖线都在横轴以内
  await slider(fig, '模型').press('End');
  await expect(box).toHaveAttribute('data-model', 'Llama 3 70B');
  expect(await reads(fig)).toEqual(['1128.9 GB', '154.4 GB', '52.0 GB', '4.032', '0.032', '9.72 × 10⁻³', '16.09 × 10⁻³']);
  await expect(fig.locator('.qlx__gpu')).toHaveCount(3);
  await slider(fig, '秩 r').press('Home');
  await expect(box).toHaveAttribute('data-r', '8');
  expect(await reads(fig)).toEqual(['1128.9 GB', '142.8 GB', '40.4 GB', '4.032', '0.032', '9.72 × 10⁻³', '16.09 × 10⁻³']);
  // 1B：横轴只到 6 GB，没有竖线
  await slider(fig, '模型').press('Home');
  await expect(box).toHaveAttribute('data-model', 'Llama 3.2 1B');
  expect((await reads(fig)).slice(0, 3)).toEqual(['19.8 GB', '2.6 GB', '1.1 GB']);
  await expect(fig.locator('.qlx__gpu')).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  /** 每个 key 在图里挂了几个元素：mem 是三根横条和第一行读数，nf4、int4 是一排格点和一行读数 */
  const IN_FIG = { mem: 4, bits: 1, nf4: 2, int4: 2 } as const;
  for (const key of ['mem', 'bits', 'nf4', 'int4'] as const) {
    const fig = await open(page);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key] + 1);
    for (const sw of await fig.locator('rect.qlx__dead').all()) await expect(sw, key).toHaveCSS('opacity', key === 'mem' ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着 NF4 那一排（落到透明的矩形上），亮的是 nf4 那一行
  const nf4 = fig.locator('.qlx__levels--nf4 rect.qlx__hit');
  await nf4.scrollIntoViewIfNeeded();
  await point(nf4, mobile);
  await expect(lit).toContainText(LINES.nf4);
  await point(fig.locator('.qlx__levels--int4 rect.qlx__hit'), mobile);
  await expect(lit).toContainText(LINES.int4);
  await point(fig.locator('.qlx__bar[data-row="LoRA"] rect').first(), mobile);
  await expect(lit).toContainText(LINES.mem);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.mem + 1);
  await point(fig.locator('.qlx__row[data-hl="bits"]'), mobile);
  await expect(lit).toContainText(LINES.bits);
  // 格点的竖线、直方图、坐标轴、字都不接指针：格点那一排的中间落到的是透明的矩形
  const b = (await nf4.boundingBox())!;
  const at = await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [b.x + b.width / 2, b.y + b.height / 2]);
  expect(at).toBe('qlx__hit');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['line.qlx__lv', 'rect.qlx__hist', 'line.qlx__axis', 'g.qlx__gpu', 'text.qlx__label', 'text.qlx__tick', 'text.qlx__name', 'text.qlx__val', 'rect.qlx__dead']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the hand-written solution of the page, the page has five questions with one 手撕, and the pointers are there', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/sft-peft/qlora_nf4.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def nf4_levels(offset=0.9677083):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前 def 的一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(code).toContainText('def quantize_blockwise(w, levels, block=64):');
  await expect(code).not.toContainText('def figure_readouts');
  await expect(code).not.toContainText('def samples');
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['对比', 1], ['计算', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="qlora-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(cmp).toContainText('合计 8.4 GB。');
  await expect(cmp).toContainText('在图上看。');
  await expect(page.locator('#interview .qi[data-qid="qlora-dq"] .answer__body')).toContainText('bit（2305.14314 §3 的数）。');
  const prose = page.locator('.prose');
  for (const t of ['这笔账见「LoRA：低秩更新、α/r 与合并回去」那一页。', 'RTN、分组和有效比特数，见「权重量化：GPTQ、AWQ 与 4 bit 权重」那一页；', '16 字节一个参数的来历，见「ZeRO-1/2/3 与 FSDP」那一页。']) await expect(prose).toContainText(t);
  // NF4 登记在缩写表里，详解就是本页，所以本页的弹出框没有「详解」链接
  await expect(page.locator('#gl-nf4')).toHaveCount(1);
  await expect(page.locator('#gl-nf4 .gl-pop__link')).toHaveCount(0);
});

test('the trained part is the accent, the constants are the second colour, the ticks light up and the hit rectangles stay clear, in dark mode and again in light mode', async ({ page }) => {
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const q = fig.locator('.qlx__bar[data-row="QLoRA"]');
    expect(await style(q.locator('.qlx__seg--train'), 'fill'), scheme).toBe(accent);
    expect(await style(q.locator('.qlx__seg--const'), 'fill'), scheme).toBe(await tokenColor(page, '--viz-latent'));
    expect(await style(fig.locator('.qlx__levels--nf4 line').first(), 'stroke'), scheme).toBe(accent);
    expect(await style(fig.locator('.qlx__levels--int4 line').first(), 'stroke'), scheme).toBe(await tokenColor(page, '--text-2'));
    expect(await style(fig.locator('[data-v="qlora"]'), 'color')).toBe(accent);
    // 点亮以后：格点的竖线变成 --link-hl（和主色不同），透明的矩形仍然看不见
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const row = fig.locator('.qlx__levels--nf4');
    await row.evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(row.locator('line').first(), 'stroke')).toBe(hl);
    expect(await style(row.locator('rect.qlx__hit'), 'stroke')).toBe('none');
    expect(await style(row.locator('rect.qlx__hit'), 'fill')).toBe('rgba(0, 0, 0, 0)');
    await q.evaluate((el) => el.setAttribute('data-hl-on', ''));
    expect(await style(q.locator('.qlx__seg--train'), 'stroke')).toBe(hl);
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.qlx svg').evaluate((svg: SVGSVGElement) => {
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
    // 横条和条上的字不重叠
    for (const r of svg.querySelectorAll<SVGRectElement>('.qlx__bar rect, .qlx__bar polygon')) {
      const b = (r as SVGGraphicsElement).getBBox();
      if (b.width === 0) continue;
      for (const [n, t] of boxes) if (t.x < b.x + b.width - 0.01 && b.x < t.x + t.width && t.y < b.y + b.height && b.y < t.y + t.height) out.push(`横条压住 ${n}`);
    }
    return out;
  });
}

test('the figure fits, and the labels stay on the board for every model at the ends of the rank and block sliders', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.qlx');
  for (const [m, name] of ['Llama 3.2 1B', 'Llama 3 8B', 'Llama 3 70B'].entries()) {
    await slider(fig, '模型').press('Home');
    for (let i = 0; i < m; i++) await slider(fig, '模型').press('ArrowRight');
    await expect(box).toHaveAttribute('data-model', name);
    for (const rk of ['Home', 'End'] as const) {
      await slider(fig, '秩 r').press(rk);
      for (const bk of ['Home', 'End'] as const) {
        await slider(fig, '块大小').press(bk);
        await expect(box).toHaveAttribute('data-block', bk === 'Home' ? '32' : '256');
        expect(await stray(fig), `${name} ${rk} ${bk}`).toEqual([]);
      }
    }
  }
  await expectFiguresFit(page);
});

test('two pages point here, both list it as related, and it is the sixth page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['lora', 'peft-variants', 'weight-quantization', 'optimizer-memory']);
  for (const [p, where, t, both] of [
    ['sft-peft/lora/', '.prose', `再省就要把冻结的权重也压小，这就是 QLoRA，见${TITLE}。`, true],
    ['inference/weight-quantization/', '#interview .qi[data-qid="wquant-below4"]', `微调时把底座存成 4 bit、只训练 LoRA，见${TITLE}。`, true],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(t);
    await expect(page.locator('#related a[href$="sft-peft/qlora/"]'), p).toHaveCount(both ? 1 : 0);
  }
  await page.goto('sft-peft/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 6)).toEqual(['instruction-tuning', 'chat-template', 'sft-data-selection', 'sft-data-synthesis', 'lora', 'qlora']);
  await expect(page.locator('article[data-topic="qlora"]')).toContainText('5 道面试题 · 含手撕');
});
