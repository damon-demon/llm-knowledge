import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'optimization/optimizer-memory/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['主参数', 'GaLore 的 r'] as const;
const TITLE = '「优化器状态与显存：8-bit 优化器、GaLore 与主参数」那一页';

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['master', 'adamw', 'fp32', 'int8', 'scale', 'r', 'each', 'ratio'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
const totals = (fig: Locator) => fig.locator('text.omx__total').allTextContents();
/** KaTeX 的公式：按源码找（渲染出来的字和 MathML 混在一起，不好按文字比） */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);
/** 读数里数和「字节」之间是不换行的空格 */
const B = (x: string) => `${x}\u00a0字节`;
const FIXED = [B('4'), B('1'), B('0.004')];

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

/** 两个取值都在自己的格子里、只占一行（「1024」「2048」放不下时伸出格子） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(2);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

test('every slider track is wider than 100px, every name and value fits, and the master switch and the rank move the bars', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.omx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：存 FP32 的主参数，r = 1024
  for (const [name, v] of [['主参数', 'FP32'], ['GaLore 的 r', '1024']] as const) await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', v);
  for (const [a, v] of [['data-master', '0'], ['data-r', '1024']] as const) await expect(box, a).toHaveAttribute(a, v);
  expect(await reads(fig)).toEqual([`FP32，${B('4')}`, B('16'), ...FIXED, '1024', B('1'), '37.5%']);
  expect(await totals(fig)).toEqual(['16', '10.004', '11', '12', '8.002', '8']);
  await expect(fig.locator('rect.omx__seg--master:not(.omx__swatch)')).toHaveCount(6);
  await inside(fig, 'FP32、r = 1024');
  // 不存主参数：每根条去掉 4 字节
  await slider(fig, '主参数').press('End');
  await expect(slider(fig, '主参数')).toHaveAttribute('aria-valuetext', '不存');
  await expect(box).toHaveAttribute('data-master', '1');
  expect(await reads(fig)).toEqual(['不存', B('12'), ...FIXED, '1024', B('1'), '37.5%']);
  expect(await totals(fig)).toEqual(['12', '6.004', '7', '8', '4.002', '4']);
  await expect(fig.locator('.omx__row-read[data-hl="master"]')).toHaveText(`主参数 不存，更新直接写进 BF16 的参数：AdamW 合计 ${B('12')}`);
  await expect(fig.locator('rect.omx__seg--master:not(.omx__swatch)')).toHaveCount(0);
  await inside(fig, '不存、r = 1024');
  // r 的两端：128 和 2048
  await slider(fig, 'GaLore 的 r').press('Home');
  await expect(slider(fig, 'GaLore 的 r')).toHaveAttribute('aria-valuetext', '128');
  await expect(box).toHaveAttribute('data-r', '128');
  expect(await reads(fig)).toEqual(['不存', B('12'), ...FIXED, '128', B('0.125'), '4.6875%']);
  expect((await totals(fig))[2]).toBe('4.375');
  await inside(fig, '不存、r = 128');
  await slider(fig, 'GaLore 的 r').press('End');
  await expect(slider(fig, 'GaLore 的 r')).toHaveAttribute('aria-valuetext', '2048');
  expect(await reads(fig)).toEqual(['不存', B('12'), ...FIXED, '2048', B('2'), '75%']);
  expect((await totals(fig))[2]).toBe('10');
  await inside(fig, '不存、r = 2048');
  await slider(fig, '主参数').press('Home');
  expect(await totals(fig)).toEqual(['16', '10.004', '14', '12', '8.002', '8']);
  await inside(fig, 'FP32、r = 2048');
  await to(fig, 'GaLore 的 r', 0);
  expect((await totals(fig))[2]).toBe('8.375');
  await inside(fig, 'FP32、r = 128');
  await to(fig, 'GaLore 的 r', 3);
  expect(await reads(fig)).toEqual([`FP32，${B('4')}`, B('16'), ...FIXED, '1024', B('1'), '37.5%']);
  expect(errors).toEqual([]);
});

/** 指着一段条：点在它的中心 */
async function pointAtSeg(page: Page, seg: Locator, mobile: boolean) {
  await seg.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const b = (await seg.boundingBox())!;
  const xy = { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe(await seg.getAttribute('class'));
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

const PAIRS = ['bf16', 'master', 'm', 'v', 'extra'] as const;
const seg = (fig: Locator, opt: number, part: string) => fig.locator(`rect.omx__seg--${part}[data-opt="${opt}"]`);

test('each readout row lights its group of segments, and pointing at a segment lights its row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组、一行读数，页面上没有别的地方挂（解法不挂 key）；图例的五对没有 key：BF16 点亮哪组都变淡，主参数只讲 master，m、v、缩放和投影矩阵讲 moments 和 galore
  const WANT = { master: ['0.25', '1', '0.25', '0.25', '0.25'], moments: ['0.25', '0.25', '1', '1', '1'], galore: ['0.25', '0.25', '1', '1', '1'] } as const;
  const COUNT = { master: 6, moments: 7, galore: 3 } as const;
  for (const key of ['master', 'moments', 'galore'] as const) {
    const fig = await open(page);
    const row = fig.locator(`.omx__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    await expect(fig.locator(`.omx__${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator(`.omx__${key} rect.omx__seg`), key).toHaveCount(COUNT[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(2);
    for (const [i, p] of PAIRS.entries()) await expect(fig.locator(`.omx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', WANT[key][i]);
  }
  // 不存主参数时 master 组是空的，点亮第一行时「主参数」那一对也变淡
  let fig = await open(page);
  await slider(fig, '主参数').press('End');
  await point(fig.locator('.omx__row-read[data-hl="master"]'), mobile);
  await expect(fig.locator('.omx__master')).toHaveAttribute('data-hl-on', '');
  for (const p of PAIRS) await expect(fig.locator(`.omx__pair--${p}`), `empty master ${p}`).toHaveCSS('opacity', '0.25');
  fig = await open(page);
  const lit = fig.locator('.omx__row-read[data-hl-on]');
  // 指着 AdamW 的主参数、AdamW 的 v、GaLore 的投影矩阵、Lion / Muon 的主参数、Adafactor 的主参数、GaLore 的 m；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  await pointAtSeg(page, seg(fig, 0, 'master'), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'master');
  await pointAtSeg(page, seg(fig, 0, 'v'), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'moments');
  await pointAtSeg(page, seg(fig, 2, 'extra'), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'galore');
  await pointAtSeg(page, seg(fig, 3, 'master'), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'master');
  await pointAtSeg(page, seg(fig, 3, 'm'), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'moments');
  await pointAtSeg(page, seg(fig, 2, 'm'), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'galore');
  await expect(lit).toHaveCount(1);
  // BF16 的段不在任何一组里：指着它什么都不亮
  if (!mobile) {
    await pointAtSeg(page, seg(fig, 0, 'param'), mobile);
    await expect(page.locator('[data-hl-on]')).toHaveCount(0);
  }
  // 字、横轴、图例都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['text.omx__title', 'text.omx__label', 'text.omx__total', 'text.omx__tick', 'line.omx__axis', 'rect.omx__swatch', 'text.omx__name']) expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the optional solution of the page, the page has five questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/optimizer_memory.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def blockwise_quantize(x, block=BLOCK, bits=8):');
  for (const t of ['def dequantize(q, scales, block=BLOCK, bits=8):', 'def bf16_round(x):', 'def galore_state(d_out, d_in, r):', 'b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000', 'return short * r + 2 * long * r']) await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前 blockwise_quantize 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(0);
  for (const t of ['def bytes_per_param', 'def figure_readouts', 'def _js', 'def _check_quant']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 1], ['计算', 2], ['对比', 1], ['开放', 1], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const cmp = page.locator('#interview .qi[data-qid="optmem-compare"]');
  await expect(cmp.locator('.qi__fig')).toHaveCount(1);
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  for (const s of [
    '在图上看。',
    '六根条的合计是 AdamW 16、8-bit AdamW 10.004、GaLore 11、Lion / Muon 12、Adafactor 8.002、SGD 8 字节',
    '每 2048 个数一个缩放，共 0.004 字节，图上看不见（缩放按 FP32 算是本页的取法）',
    '各 1 字节，状态是 AdamW 的 37.5%',
    'Adafactor 的二阶矩只有 0.002 字节',
    'AdamW 12、8-bit AdamW 6.004、GaLore 7、Lion / Muon 8、Adafactor 4.002、SGD 4',
    '投影矩阵各 0.125 字节，合计 8.375，状态是 AdamW 的 4.6875%',
    '时各 2 字节，合计 14，是 75%',
    '要到边长的 2/3 才和 AdamW 一样（本页算的）',
  ])
    await expect(body, s).toContainText(s);
  for (const s of ['r = 1024', 'r = 128', 'r = 2048']) await tex(body, s);
  const bytes = page.locator('#interview .qi[data-qid="optmem-bytes"]');
  for (const s of ['是 112 GB，一张 80 GB 的卡放不下', '字节，84 GB', '合计约 8.002 字节、56.01 GB', '只剩主参数，8 字节、56 GB', '合计约 10.004 字节、70.03 GB', '缩放只占 8-bit 状态的 0.2%', 'AdamW 84 GB，Lion 和 Muon 56 GB，8-bit AdamW 42.03 GB，Adafactor 28.01 GB，SGD 28 GB', 'torch 2.12.0、2.15.0 的文档建议 bias 和嵌入用 AdamW', '它说 LoRA 约 2 字节']) await expect(bytes, s).toContainText(s);
  for (const s of ['N = 7\\times10^9', '2 + 2 + 4 + 4 = 12', '4\\cdot2\\cdot4096/4096^2 = 1/512', '2\\cdot4/2048\\approx0.004']) await tex(bytes, s);
  const q8 = page.locator('#interview .qi[data-qid="optmem-8bit"]');
  for (const s of ['平均误差约是没有异常值时的 108 倍', '3 到 5 个数量级', '7 个数量级', '88.6 对 88.7', '（带动量的 SGD）77.1 对 77.2', 'batch 为 1 时', '加上稳定嵌入层还有 80%', '29.0 对 29.1', '困惑度 9.0 对 9.0，省 8.5 GB', '最大能微调 762M 的 GPT-2', '8 bit 能到 1.5B 的（论文的表 2 把两者叫作 medium 和 large）', '90% 的运行不稳定，三个改动都加上以后是 0%', '（本页的读法）']) await expect(q8, s).toContainText(s);
  for (const s of ['B = 2048', 's_b = \\max_i\\lvert x_{b,i}\\rvert', '10^{-7}', '\\sqrt v']) await tex(q8, s);
  const gal = page.locator('#interview .qi[data-qid="optmem-galore"]');
  for (const s of ['37.5%；和', '是 75%', '是 4.6875%（本页算的）', '26,738,688 个数，是 AdamW 的 29.7%', '在 50 到 1000 之间差别不大', '困惑度 15.64，满秩是 15.56', '4.38G 对 7.80G', '14.65，8-bit Adam 是 14.61（单次运行）', '降低 9.6G（65.5%）', '降低 13.5G', '总显存降低 63.3%', '只要 22.0G', '正文没有推导，本页不用它', '0.73 对 0.74', '约 39 个', '困惑度是 18.7', '以后是 19.3']) await expect(gal, s).toContainText(s);
  for (const s of ['d_{\\text{out}}r + 2d_{\\text{in}}r', '3\\times2^{22}', '2^{25}', '2(d_{\\text{out}} + d_{\\text{in}})r', 'T = 200', '\\alpha = 0.25', '4096\\times11008']) await tex(gal, s);
  const master = page.locator('#interview .qi[data-qid="optmem-master"]');
  for (const s of ['（本页算的，本页的测试和 torch 2.12.0、2.15.0 的转换逐位核对了）', '连加 1000 次', '在 FP32 里加到 2.000', '往上的更新不超过', '的 1/256 到 1/128', '是更新的 2048 倍以上时', '右移 12 位以上', '相对准确率降低 80%', '增加 50%', '附录 A.3', '图 9 里即使 batch 最小也接近 FP32']) await expect(master, s).toContainText(s);
  for (const s of ['1 + 2^{-7}\\approx1.0078', '1 - 2^{-8}', '2^{-8}\\approx0.0039', '2^{-9}\\approx0.0020', '2^{-14}\\approx6.1\\times10^{-5}', '2^{-24}', 'w/256', 'w/512', '\\beta_2 = 0.95', '1.7\\times10^{-3}']) await tex(master, s);
  const article = page.locator('.prose');
  for (const s of [
    '16 字节是怎么来的、ZeRO 怎样把它们切到多张卡上，见「ZeRO-1/2/3 与 FSDP」那一页。',
    '分页优化器把状态在显存不够时换到 CPU 内存，见「QLoRA：NF4、双重量化与微调的显存账」那一页。',
    '这笔账怎么变，见「LoRA：低秩更新、α/r 与合并回去」那一页。',
    'Adafactor 怎样只存每行、每列的二阶矩，见「Shampoo 与 Adafactor：Kronecker 预条件与分解的二阶矩」那一页。',
    'Muon 为什么只用于隐藏层的二维矩阵，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。',
    '本身，见「SGD、动量与 Adam：偏差修正、ε 与 β₂」那一页。',
    'AdamW 16、8-bit AdamW 10.004、GaLore 11、Lion / Muon 12、Adafactor 8.002、SGD 8 字节',
    '关掉主参数，每根条都去掉 4 字节，AdamW 变成 12',
    'GaLore 的状态只有 AdamW 的 4.6875%；拖到 2048，是 75%',
  ])
    await expect(article, s).toContainText(s);
  for (const s of ['B = 2048', 's_b/254', '2d_{\\text{out}}d_{\\text{in}}', '3\\times2^{22}', '1 + 2^{-7}', '1 - 2^{-8}', 'w/256']) await tex(article, s);
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['16 字节', '2048', '37.5%']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2607.05872', '2609.35392', '2611.31166', '2611.31113']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the segments take their colours, and pointing at a group lights it in --link-hl (the warning-coloured master segments in a thin --text outline), shades its readout row and dims the legend pairs it does not hold, in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'fillOpacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const tok = async (t: string) => tokenColor(page, t);
    const COLOR = { param: await tok('--viz-muted'), grad: await tok('--viz-muted'), master: await tok('--warn'), m: await tok('--accent'), v: await tok('--viz-latent'), extra: await tok('--ok') } as const;
    const surface = await tok('--surface');
    const hl = await tok('--link-hl');
    const text = await tok('--text');
    for (const [part, c] of Object.entries(COLOR)) {
      const segs = fig.locator(`rect.omx__seg--${part}:not(.omx__swatch)`);
      expect(await segs.evaluateAll((els) => [...new Set(els.map((el) => getComputedStyle(el).fill))]), `${scheme} ${part}`).toEqual([c]);
      expect(await style(segs.first(), 'stroke'), `${scheme} ${part}`).toBe(surface);
    }
    expect(await style(seg(fig, 0, 'grad'), 'fillOpacity'), scheme).toBe('0.6');
    expect(await style(seg(fig, 0, 'param'), 'fillOpacity'), scheme).toBe('1');
    // 图例的色块和图里的一样
    const sw = fig.locator('.omx__key rect.omx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).fill)), scheme).toEqual([COLOR.param, COLOR.master, COLOR.m, COLOR.v, COLOR.extra]);
    await expect(fig.locator('.omx__key text')).toHaveText(['BF16 参数、梯度', '主参数', '一阶矩 m', '二阶矩 v', '缩放、投影矩阵']);
    expect(await style(fig.locator('[data-v="ratio"]'), 'color'), scheme).toBe(COLOR.m);
    const row = (key: string) => fig.locator(`.omx__row-read[data-hl="${key}"]`);
    for (const k of ['master', 'moments', 'galore']) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (want: readonly string[]) => Promise.all(PAIRS.map((p, i) => expect(fig.locator(`.omx__pair--${p}`), `${scheme} ${p}`).toHaveCSS('opacity', want[i])));
    await pairs(['1', '1', '1', '1', '1']);
    // 真的用指针指着 AdamW 的主参数：主参数段本身是警示色、和 --link-hl 一样，六段描 1px 的 --text，别的段不变，第一行读数有底色
    await pointAtSeg(page, seg(fig, 0, 'master'), mobile);
    await expect(fig.locator('.omx__master'), scheme).toHaveAttribute('data-hl-on', '');
    for (const s of await fig.locator('.omx__master rect').all()) {
      await expect(s, scheme).toHaveCSS('stroke', text);
      await expect(s, scheme).toHaveCSS('stroke-width', '1px');
    }
    expect(await style(seg(fig, 0, 'v'), 'stroke'), scheme).toBe(surface);
    expect(await style(seg(fig, 2, 'm'), 'stroke'), scheme).toBe(surface);
    await expect(row('master'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('moments'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '1', '0.25', '0.25', '0.25']);
    // 指着 AdamW 的 m：四根条的状态段亮，GaLore 的不亮，第二行读数有底色
    await pointAtSeg(page, seg(fig, 0, 'm'), mobile);
    await expect(seg(fig, 4, 'v'), scheme).toHaveCSS('stroke', hl);
    await expect(seg(fig, 4, 'v'), scheme).toHaveCSS('stroke-width', '2px');
    await expect(seg(fig, 1, 'extra'), scheme).toHaveCSS('stroke', hl);
    expect(await style(seg(fig, 2, 'm'), 'stroke'), scheme).toBe(surface);
    expect(await style(seg(fig, 0, 'master'), 'stroke'), scheme).toBe(surface);
    await expect(row('moments'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('master'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '0.25', '1', '1', '1']);
    // 指着 GaLore 的投影矩阵：它的三段亮，第三行读数有底色
    await pointAtSeg(page, seg(fig, 2, 'extra'), mobile);
    for (const p of ['m', 'v', 'extra']) await expect(seg(fig, 2, p), `${scheme} ${p}`).toHaveCSS('stroke', hl);
    expect(await style(seg(fig, 0, 'm'), 'stroke'), scheme).toBe(surface);
    await expect(row('galore'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('moments'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs(['0.25', '0.25', '1', '1', '1']);
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.omx svg').evaluate((svg: SVGSVGElement) => {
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
    // 合计的字不压住任何一段条
    for (const t of svg.querySelectorAll<SVGTextElement>('text.omx__total')) {
      const a = t.getBBox();
      for (const r of svg.querySelectorAll<SVGRectElement>('rect.omx__seg:not(.omx__swatch)')) {
        const b = r.getBBox();
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`${t.textContent} 压住条`);
      }
    }
    return out;
  });
}

test('the figure fits, the axis carries its labels, and no label leaves the board or covers another at any setting', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.omx__label')).toHaveText(['AdamW', '8-bit AdamW', 'GaLore', 'Lion / Muon', 'Adafactor', 'SGD']);
  await expect(fig.locator('text.omx__tick')).toHaveText(['0', '4', '8', '12', '16', '每个参数的字节']);
  await expect(fig.locator('text.omx__title')).toHaveText('每个参数占的字节');
  for (const m of [0, 1]) {
    await to(fig, '主参数', m);
    for (let r = 0; r <= 4; r++) {
      await to(fig, 'GaLore 的 r', r);
      expect(await stray(fig), `master ${m} r ${r}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('shampoo-soap, zero-fsdp and qlora list it as related both ways and point here, and it is the sixth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['shampoo-soap', 'zero-fsdp', 'qlora']);
  const CASES = [
    ['optimization/shampoo-soap/', '.prose', `Adafactor 和别的优化器每个参数各占几个字节、怎样把状态压到 8 bit，见${TITLE}。`],
    ['distributed/zero-fsdp/', '.prose', `换成别的优化器、或把状态压到 8 bit 时这笔账怎么变，见${TITLE}。`],
    ['sft-peft/qlora/', '#interview', `优化器状态本身有多大、怎样把它压到 8 bit 或只在低秩子空间里存，见${TITLE}。`],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/optimizer-memory/"]'), p).toHaveCount(1);
    await expect(page.locator(where).filter({ hasText: text }), p).toHaveCount(1);
  }
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 6)).toEqual(['sgd-momentum-adam', 'adamw-weight-decay', 'lion-sign-descent', 'muon', 'shampoo-soap', 'optimizer-memory']);
  // 没有手撕题，但正文有「手撕」一节，卡片也写「含手撕」
  await expect(page.locator('article[data-topic="optimizer-memory"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「优化器与训练动态」卡片：6 个知识点、32 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('6 个知识点 · 32 题');
});
