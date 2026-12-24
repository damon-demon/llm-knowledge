import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/activation-recompute/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「激活显存与重计算：每层激活的账、选择性重算与 offload」那一页';
const SLIDERS = ['序列长度 s', '张量并行 t', '序列并行', '选择性重算', 'FlashAttention'] as const;
const WINDOW = ['2609.14306', '2610.13003', '2611.09614'] as const;
const KEYS = ['score', 'attn', 'mlp', 'ln', 'mask'] as const;
const LINES = {
  score: "'score': 0 if selective or flash else 5 * a * s * s * b / t,",
  attn: "'attn': 2 * sbh / d + 8 * sbh / t,",
  mlp: "'mlp': 2 * sbh / d + 16 * sbh / t,",
  ln: "'ln': 4 * sbh / d,",
  mask: "'mask': 2 * sbh / d,",
} as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['score', 'attn', 'mlp', 'ln', 'mask', 'score0', 'attn0', 'mlp0', 'ln0', 'mask0', 'layer', 'ratio', 'model', 'model0'] as const;
/** 读数里数和单位之间是不断行的空格，换成普通空格再比 */
const reads = (fig: Locator) => Promise.all(READS.map(async (k) => (await fig.locator(`[data-v="${k}"]`).textContent())?.replaceAll('\u00a0', ' ')));
/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

/** 五个取值都在自己的格子里、只占一行（「32768」最宽） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(5);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

/** 一种设定：五个滑块的序号和开关 */
async function set(fig: Locator, si: number, ti: number, sp: number, sel: number, fa: number) {
  await to(fig, '序列长度 s', si);
  await to(fig, '张量并行 t', ti);
  await to(fig, '序列并行', sp);
  await to(fig, '选择性重算', sel);
  await to(fig, 'FlashAttention', fa);
}

test('every slider track is wider than 100px, every name and value fits, and the ends and the settings the page cites give the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.amx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  const at = async (s: string, t: string, sw: readonly [string, string, string], want: string[]) => {
    const tag = `${s} ${t} ${sw.join('')}`;
    await expect(slider(fig, '序列长度 s'), tag).toHaveAttribute('aria-valuetext', s);
    await expect(slider(fig, '张量并行 t'), tag).toHaveAttribute('aria-valuetext', t);
    for (const [i, name] of (['序列并行', '选择性重算', 'FlashAttention'] as const).entries()) await expect(slider(fig, name), tag).toHaveAttribute('aria-valuetext', sw[i]);
    await expect(box, tag).toHaveAttribute('data-s', s);
    await expect(box, tag).toHaveAttribute('data-t', t);
    expect(await reads(fig), tag).toEqual(want);
    await inside(fig, tag);
  };
  const OFF = ['关', '关', '关'] as const;
  // 初值：s = 2048、t = 8，三个开关都关，是表 2 只开张量并行的那一行
  await at('2048', '8', OFF, ['252 MB', '75.5 MB', '101 MB', '101 MB', '50.3 MB', '2.01 GB', '252 MB', '453 MB', '101 MB', '50.3 MB', '579 MB', '20.2%', '55.6 GB', '275 GB']);
  // toHaveText 会把不断行的空格折成普通的空格，读数行用 textContent 逐字核对
  expect(await fig.locator('.amx__row-read').evaluateAll((els) => els.map((e) => e.textContent))).toEqual([
    '分数和 softmax（5as²b）：252\u00a0MB，什么都不开时 2.01\u00a0GB',
    'attention 的线性部分（10sbh）：75.5\u00a0MB，什么都不开时 252\u00a0MB',
    'MLP（18sbh）：101\u00a0MB，什么都不开时 453\u00a0MB',
    'LayerNorm 的输入（4sbh）：101\u00a0MB，什么都不开时 101\u00a0MB',
    '两个 dropout 的 mask（2sbh）：50.3\u00a0MB，什么都不开时 50.3\u00a0MB',
    '每层 579\u00a0MB，是什么都不开的 20.2%；96\u00a0层 55.6\u00a0GB，什么都不开时 275\u00a0GB',
  ]);
  // 两个滑块的两头
  await slider(fig, '序列长度 s').press('Home');
  await at('1024', '8', OFF, ['62.9 MB', '37.7 MB', '50.3 MB', '50.3 MB', '25.2 MB', '503 MB', '126 MB', '226 MB', '50.3 MB', '25.2 MB', '226 MB', '24.3%', '21.7 GB', '89.4 GB']);
  await slider(fig, '张量并行 t').press('Home');
  await at('1024', '1', OFF, ['503 MB', '126 MB', '226 MB', '50.3 MB', '25.2 MB', '503 MB', '126 MB', '226 MB', '50.3 MB', '25.2 MB', '931 MB', '100%', '89.4 GB', '89.4 GB']);
  await slider(fig, '序列长度 s').press('End');
  await at('32768', '1', OFF, ['515 GB', '4.03 GB', '7.25 GB', '1.61 GB', '805 MB', '515 GB', '4.03 GB', '7.25 GB', '1.61 GB', '805 MB', '529 GB', '100%', '50.8 TB', '50.8 TB']);
  await slider(fig, '张量并行 t').press('End');
  await at('32768', '8', OFF, ['64.4 GB', '1.21 GB', '1.61 GB', '1.61 GB', '805 MB', '515 GB', '4.03 GB', '7.25 GB', '1.61 GB', '805 MB', '69.7 GB', '13.2%', '6.69 TB', '50.8 TB']);
  // 三个开关：正文和对比题里说到的设定
  const D0 = ['2.01 GB', '252 MB', '453 MB', '101 MB', '50.3 MB'];
  await set(fig, 1, 3, 1, 0, 0);
  await at('2048', '8', ['开', '关', '关'], ['252 MB', '31.5 MB', '56.6 MB', '12.6 MB', '6.29 MB', ...D0, '359 MB', '12.5%', '34.4 GB', '275 GB']);
  await set(fig, 1, 3, 0, 1, 0);
  await at('2048', '8', ['关', '开', '关'], ['0', '75.5 MB', '101 MB', '101 MB', '50.3 MB', ...D0, '327 MB', '11.4%', '31.4 GB', '275 GB']);
  const BOTH = ['0', '31.5 MB', '56.6 MB', '12.6 MB', '6.29 MB', ...D0, '107 MB', '3.73%', '10.3 GB', '275 GB'];
  await set(fig, 1, 3, 1, 1, 0);
  await at('2048', '8', ['开', '开', '关'], BOTH);
  // FlashAttention 去掉的是同一段：单开、和选择性重算一起开，读数都一样
  await set(fig, 1, 3, 1, 0, 1);
  await at('2048', '8', ['开', '关', '开'], BOTH);
  await set(fig, 1, 3, 1, 1, 1);
  await at('2048', '8', ['开', '开', '开'], BOTH);
  // t = 1 时序列并行开不开一样
  await set(fig, 1, 0, 1, 0, 0);
  await at('2048', '1', ['开', '关', '关'], [...D0, ...D0, '2.87 GB', '100%', '275 GB', '275 GB']);
  const B5 = ['515 GB', '4.03 GB', '7.25 GB', '1.61 GB', '805 MB'];
  await set(fig, 5, 0, 0, 0, 1);
  await at('32768', '1', ['关', '关', '开'], ['0', '4.03 GB', '7.25 GB', '1.61 GB', '805 MB', ...B5, '13.7 GB', '2.59%', '1.31 TB', '50.8 TB']);
  await set(fig, 5, 3, 1, 1, 0);
  await at('32768', '8', ['开', '开', '关'], ['0', '503 MB', '906 MB', '201 MB', '101 MB', ...B5, '1.71 GB', '0.323%', '164 GB', '50.8 TB']);
  expect(errors).toEqual([]);
});

/** 指着一个元素的中心（一段看得见的颜色、一块接指针的矩形或一个小格）：那里最上面的是同一个 key 的接指针的矩形或小格 */
async function pointAt(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const b = (await hit.boundingBox())!;
  const xy = { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toMatch(/^amx__(hit|slot)$/);
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.closest('[data-hl]')?.getAttribute('data-hl'), xy)).toBe(await hit.evaluate((el) => el.closest('[data-hl]')!.getAttribute('data-hl')));
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}
/** 每一项盖住它自己那一段的接指针的矩形、它在条右边的小格：n = 0 是「什么都不开」那根条，1 是当前设置 */
const hitOf = (fig: Locator, key: string, n: number) => fig.locator(`.amx__set--${key} rect.amx__hit`).nth(n);
const slotOf = (fig: Locator, key: string, n: number) => fig.locator(`.amx__set--${key} rect.amx__slot`).nth(n);

test('each readout row lights its group and its code line, and pointing at a segment of either bar lights the row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组（两根条里的那一段、它的小格和色块、它们接指针的矩形）、一行读数、解法里的一行；合计那一行没有 key。图例的五对没有 key：每一对讲它那一组，点亮别的组时变淡
  for (const key of KEYS) {
    const fig = await open(page);
    const row = fig.locator(`.amx__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    await expect(fig.locator(`.amx__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toContainText(LINES[key]);
    for (const p of KEYS) await expect(fig.locator(`.amx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', p === key ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = fig.locator('.amx__row-read[data-hl-on]');
  // 默认设定下指着两根条上的每一段（接指针的矩形正好盖住它自己那一段，下面那根条上的 attn、mask 只有 6.32、4.21 宽），再按同样的次序指着每一段在条右边的小格（8 宽）；触屏上再点一次同一个 key 会取消，所以相邻两次指的 key 都不一样
  const order = [['score', 0], ['attn', 1], ['mlp', 1], ['ln', 1], ['mask', 1], ['score', 1], ['mask', 0], ['ln', 0], ['mlp', 0], ['attn', 0]] as const;
  for (const [where, at] of [['hit', hitOf], ['slot', slotOf]] as const)
    for (const [key, n] of order) {
      await pointAt(page, at(fig, key, n), mobile);
      await expect(lit, `${where} ${key} ${n}`).toHaveAttribute('data-hl', key);
      await expect(lit, `${where} ${key} ${n}`).toHaveCount(1);
    }
  // 表 2 的 359 MB 那一行（s = 2048、t = 8、开序列并行）：下面那根条上 MLP 那一段只有 4.74 宽，夹在 attention 和 LayerNorm 中间；指着它看得见的绿色点亮的是 MLP，不是 attention
  await set(fig, 1, 3, 1, 0, 0);
  await pointAt(page, fig.locator('.amx__set--mlp rect.amx__seg').nth(1), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'mlp');
  await expect(lit).toHaveCount(1);
  await expect(fig.locator('.amx__set--attn')).not.toHaveAttribute('data-hl-on', '');
  // 指着 dropout 的 mask 的小格（那一段只有 0.53 宽）点亮的是 mask
  await pointAt(page, slotOf(fig, 'mask', 1), mobile);
  await expect(lit).toHaveAttribute('data-hl', 'mask');
  await expect(lit).toHaveCount(1);
  await set(fig, 1, 3, 0, 0, 0);
  // 代码的一行也点亮图里的那一组
  await point(page.locator(`${CODE} .ac__ln[data-hl="ln"] span`).first(), mobile);
  await expect(fig.locator('.amx__set--ln')).toHaveAttribute('data-hl-on', '');
  // 看得见的段、图例、轴和字都不接指针，接指针的矩形接
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.amx__seg', 'rect.amx__chip', 'rect.amx__swatch', 'line.amx__axis', 'text.amx__name', 'text.amx__title', 'text.amx__label', 'text.amx__total', 'text.amx__tick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  await expect(fig.locator('rect.amx__hit').first()).toHaveCSS('pointer-events', 'all');
  await expect(fig.locator('rect.amx__slot').first()).toHaveCSS('pointer-events', 'all');
  // 开了选择性重算，下面那根条没有分数那一段，也没有它的小格、色块和接指针的矩形
  await set(fig, 1, 3, 0, 1, 0);
  for (const r of ['rect.amx__hit', 'rect.amx__seg', 'rect.amx__slot', 'rect.amx__chip']) await expect(fig.locator(`.amx__set--score ${r}`), r).toHaveCount(1);
});

test('the code is the 手撕 of the page, the page has five questions, and every number in the answers, the prose and the callout is there', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/activation_recompute.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def activation_bytes(s, b, h, a, t=1, sp=False, selective=False, flash=False):');
  for (const t of ['d = t if sp else 1', 'def segment_sizes(n, segments):', 'return [q + 1] * r + [q] * (segments - r)', 'x = checkpoint(_run, list(blocks[lo:lo + k]), x, use_reentrant=False)', 'def best_segments(n):', 'if k * (k + 1) < n:'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['score', 'attn', 'mlp', 'ln', 'mask']);
  for (const t of ['def figure_readouts', 'def figure_terms', 'def _js', 'def _num', 'def _int', 'def _check_shape', 'def _check_switches', 'def _check_segments', 'def _check_pos_int', 'def chen_cost', 'def full_recompute_bytes', 'def _run']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['手撕', 1]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="actmem-${id}"]`);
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
      '分数和 softmax 那一段是 252 MB（什么都不开时 2.01 GB），每层 579 MB，是什么都不开的 20.2%，96 层 55.6 GB',
      'LayerNorm 的输入从 101 MB 降到 12.6 MB，两个 dropout 的 mask 从 50.3 MB 降到 6.29 MB，attention 的线性部分从 75.5 MB 降到 31.5 MB，MLP 从 101 MB 降到 56.6 MB（',
      '共用的输入和 MLP 第一个线性层的输入也切了），每层 359 MB',
      '只开选择性重算，分数那一段没了，每层 327 MB',
      '两个都开是 107 MB，是什么都不开的 3.73%，96 层 10.3 GB',
      '拖到 32768',
      '放回 1，分数那一段是 515 GB，占一层 529 GB 的大头',
      '开 FlashAttention 以后每层 13.7 GB，是 2.59%，96 层 1.31 TB',
      '每层还有 1.71 GB，96 层 164 GB',
      '一层里 97.4% 是这一段（本页算的，515 GB 比 529 GB）',
      '4 次 all-reduce 换成 4 次 all-gather 加 4 次 reduce-scatter',
      '（3 位作者，只看了摘要）',
      '训练的峰值吞吐是原来的 141 倍，主机链路的带宽只是原来的 3.9 倍',
      '11% 到 38%',
      '96% 到 100% 的吞吐，是最好的基线的 1.10 到 1.11 倍',
      '基于 trace 的模拟',
    ],
    ['s = 2048', 't = 8', 's = 32768', 't = 1', '10sbh', 's^2'],
  );
  // 每一条答案里的数和说法钉在它自己的那一条上（同一个式子在答案里出现几次时，只查出现过钉不住是哪一条的）
  const item = (label: string) => cmp.locator('.answer__body li').filter({ hasText: label });
  const texOf = (loc: Locator, s: string) => loc.locator('annotation[encoding="application/x-tex"]').filter({ hasText: new RegExp(`^${s.replace(/[\\^$.*+?()[\]{}|]/g, '\\$&')}$`) });
  await expect(texOf(item('在图上看。'), 't = 8')).toHaveCount(2);
  await expect(texOf(item('序列并行。'), 't = 1')).toHaveCount(1);
  await expect(texOf(item('选择性重算和 FlashAttention。'), 't = 1')).toHaveCount(1);
  await expect(texOf(item('整层重算。'), '2sbh')).toHaveCount(1);
  for (const [label, s] of [
    ['序列并行。', '代价是反向时 attention 和 MLP 各多一次 all-gather，每层两次'],
    ['序列并行。', '（§4.2.2 只写了 MLP 的那一次，attention 的那一次是本页按式 4 推的）'],
    ['选择性重算和 FlashAttention。', '2205.14135 §3.1 说这可以看作一种选择性的梯度检查点'],
    ['整层重算。', '训 MT-NLG 时每张卡只有三层，能调的粒度太粗'],
    ['offload。', '（pin_memory 默认是 False）'],
    ['offload。', '（pin_memory=False 时是同步的 tensor.cpu()），反向用到时才拷回来，不预取，也不另开 stream（torch 2.12.0 和 2.15.0 的源码）'],
    ['追问：主机链路', '2015 年的 Titan X 上'],
    ['追问：主机链路', '用一半的激活显存保住了不限显存时 96% 到 100% 的吞吐'],
  ] as const) await expect(item(label), s).toContainText(s);
  await has(
    q('calc'),
    ['2.87 GB', '579 MB', '359 MB', '327 MB', '107 MB', '50.3 MB', '共 124 层', '71.8 GB、44.5 GB、40.6 GB、13.3 GB 和 6.24 GB', '每张卡 43.75 GB', '加起来约 57 GB', '是 1.332（本页推的', '预期多 33%', 'MFU 是 51.4%、HFU 是 52.8%', '（4 位作者，只看了摘要）', '120B 到 667B', '1M 的上下文长度', '8 到 32 倍', '吞吐最多是它的 10.4 倍', '这个长度是调好的 FSDP2 基线能训到的 8 到 32 倍'],
    ['sbh = 2048\\times12288 = 25165824', 'sbh(10 + 24/8 + 80/8) = 23sbh', 'sbh(34 + 80)/8 = 14.25sbh', 'sbh(10 + 24/8) = 13sbh', '34sbh/8 = 4.25sbh', '1 + (p - 1)/(pm) = 1 + 7/24', 't\\times p = 64', 'v = 51200', '1 + s/6h\\approx1.028'],
  );
  await has(
    q('checkpoint'),
    ['往下取整的 2 段是 5.5', '是 10 段，共 19.6 层的量', 'Griewank 和 Walther 的 Revolve', 'torch 2.12.0 和 2.15.0', 'use_reentrant=False', 'early_stop=True', 'n // segments', 'Gradients will be None', 'preserve_rng_state=True', 'determinism_check', '附录 B.4', '论文说所以可能不常用'],
    ['O(n/k) + O(k)', 'k = \\sqrt n', 'O(2\\sqrt n)', 'n/(k(k + 1)) - 1', 'k(k + 1)\\ge n', '16/3', 'n = 96', 'g(n) = k + g(n/(k + 1))', 'k\\log_{k+1}n', '\\log_2 n'],
  );
  await has(
    q('cost'),
    ['预期多 33%', '从 19.6 ms 变成 27.2 ms，多 39%', '530B 和 1T 上是 36%', '多约 30% 的运行时间', '省 70% 的激活', '只多 2.7% 的 FLOPs', '65% 和 1.6%', '多 7%（再加序列并行是 4%）', '2% 对 36%', '只有约 0.9%', '312 TFLOPs', '约是 4/3（本页推的）', '29.0%、31.8%、29.7%、32.1%', '2240 张卡', '从 37.83 秒变成 39.15 秒', '从 56.0% 降到 54.2%', '42.1% 快 29%', '（2 位作者，只看了摘要）', '三分之二', '1.7%、1.2% 和 2.5%', '时是 43.5%）', '（图 7 的两种设定，不同层数的 ResNet 和不同展开步数的 LSTM）', '530B 和 1T 上序列并行加选择性重算对整层重算是 2% 对 36%（图 8）', '重算的开销少了 90% 以上', '可以只重算三分之二的层组件'],
    ['2sbh', '5as^2b', 's = 2048', '4Bs^2h', '1 + s/6h'],
  );
  await has(q('handwrite'), ['use_reentrant=False', 'preserve_rng_state', 'torch.equal', '训练 5 步', 'torch 2.12.0 和 2.15.0'], ['10sbh', '34sbh', '5as^2b', 'n/k + k', '2sbh']);
  const article = page.locator('.prose');
  await has(
    article,
    [
      '见「ZeRO-1/2/3 与 FSDP」那一页。',
      '见「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页。',
      '见「MLP 反向传播」那一页。',
      '见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页。',
      '见「参数量与 FLOPs（6ND）」那一页。',
      '分数和 softmax 只剩 252 MB',
      '每层 579 MB，是什么都不开的 20.2%',
      '开序列并行，每层 359 MB；再开选择性重算，每层 107 MB，96 层 10.3 GB',
      '上面那根条几乎全是分数和 softmax（515 GB），开 FlashAttention 以后每层只剩 13.7 GB',
      '条的右边先是每段一个小色块（顺序和条里一样，窄的段也可以指着它的色块），再是一层的合计',
      '图是示意：按 2205.05198 v1 §4.1 的账算',
      'FlashAttention 去掉分数和 softmax 那一段是本页推的',
      '（本页推的，GPT-3 是 1.332）',
      'torch 2.12.0 和 2.15.0',
      '一样是 micro-batch 的大小（本页只用这些式子的比值',
    ],
    ['11sbh + 5as^2b', '2as^2b + 2sbh', '19sbh', '2\\times2sbh = 4sbh', '\\text{每层} = sbh\\Big(34 + \\frac{5as}{h}\\Big)', '\\text{再加序列并行} &= \\frac{34sbh}{t}', '&= O(2\\sqrt n)\\quad (k = \\sqrt n)', '1 - \\frac{n}{k(k + 1)}', 'g(n) = k + g\\Big(\\frac{n}{k + 1}\\Big) = k\\log_{k+1}n', 'L(1 + (p - 1)/(pm))', '80/114 = 70.2\\%'],
  );
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['80', '70%', '2√n']);
  for (const t of ['时是 43.5%，本页算的', '从 48G 降到 7G', '（2205.05198 式 2、式 4）', '（2205.05198 §5）']) await expect(page.locator('#overview'), t).toContainText(t);
  // 2026 年 6 月以后的论文只在答案里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
  // HFU 的详解就是本页
  await expect(page.locator('#gl-hfu')).toHaveCount(1);
  await expect(page.locator('#gl-hfu .gl-pop__link')).toHaveCount(0);
});

test('the segments take their colours, the hit rects stay clear, and pointing lights a segment in --link-hl in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'fillOpacity' | 'strokeWidth' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const tok = (t: string) => tokenColor(page, t);
    const [accent, latent, ok, muted, surface, hl] = await Promise.all(['--accent', '--viz-latent', '--ok', '--viz-muted', '--surface', '--link-hl'].map(tok));
    for (const c of [accent, latent, ok, muted]) expect(hl, scheme).not.toBe(c);
    const COLOR = { score: latent, attn: accent, mlp: ok, ln: muted, mask: muted } as const;
    const OPACITY = { score: '1', attn: '1', mlp: '1', ln: '1', mask: '0.45' } as const;
    const seg = (k: keyof typeof COLOR, n: number) => fig.locator(`.amx__set--${k} rect.amx__seg`).nth(n);
    for (const k of KEYS) {
      for (const n of [0, 1]) {
        expect(await style(seg(k, n), 'fill'), `${scheme} ${k} ${n}`).toBe(COLOR[k]);
        expect(await style(seg(k, n), 'fillOpacity'), `${scheme} ${k} ${n}`).toBe(OPACITY[k]);
        expect(await style(seg(k, n), 'stroke'), `${scheme} ${k} ${n}`).toBe(surface);
      }
      // 图例的色块、条右边小格里的色块和条里的一样
      const sw = fig.locator(`.amx__pair--${k} rect.amx__swatch`);
      expect([await style(sw, 'fill'), await style(sw, 'fillOpacity')], `${scheme} ${k}`).toEqual([COLOR[k], OPACITY[k]]);
      for (const n of [0, 1]) {
        const chip = fig.locator(`.amx__set--${k} rect.amx__chip`).nth(n);
        expect([await style(chip, 'fill'), await style(chip, 'fillOpacity'), await style(chip, 'stroke')], `${scheme} ${k} ${n} chip`).toEqual([COLOR[k], OPACITY[k], surface]);
      }
    }
    await expect(fig.locator('.amx__key text')).toHaveText(['分数和 softmax', 'attention 的线性部分', 'MLP', 'LayerNorm', 'dropout 的 mask']);
    expect(await style(fig.locator('[data-v="layer"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.amx__row-read[data-hl="${key}"]`);
    for (const k of KEYS) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (on: string | null) => Promise.all(KEYS.map((p) => expect(fig.locator(`.amx__pair--${p}`), `${scheme} ${on} ${p}`).toHaveCSS('opacity', on === null || p === on ? '1' : '0.25')));
    await pairs(null);
    // 真的用指针指着下面那根条的 mask：两根条上的 mask 描 2px 的 --link-hl，填色不变；接指针的矩形点亮时也是透明、不描边；图例的色块不描边
    const hit = hitOf(fig, 'mask', 1);
    await pointAt(page, hit, mobile);
    for (const n of [0, 1]) {
      await expect(seg('mask', n), `${scheme} ${n}`).toHaveCSS('stroke', hl);
      await expect(seg('mask', n), `${scheme} ${n}`).toHaveCSS('stroke-width', '2px');
      expect(await style(seg('mask', n), 'fill'), scheme).toBe(muted);
    }
    for (const n of [0, 1]) {
      await expect(hitOf(fig, 'mask', n), `${scheme} ${n}`).toHaveCSS('stroke', 'none');
      await expect(hitOf(fig, 'mask', n), `${scheme} ${n}`).toHaveCSS('fill', CLEAR);
      await expect(slotOf(fig, 'mask', n), `${scheme} ${n}`).toHaveCSS('stroke', 'none');
      await expect(slotOf(fig, 'mask', n), `${scheme} ${n}`).toHaveCSS('fill', CLEAR);
      // 描边宽也是 0：pointer-events: all 时描边那一圈也接指针，点亮时不能多占旁边的段
      for (const r of [hitOf(fig, 'mask', n), slotOf(fig, 'mask', n), hitOf(fig, 'ln', n)]) await expect(r, `${scheme} ${n}`).toHaveCSS('stroke-width', '0px');
      // 小格里的色块和段一起描 2px 的 --link-hl
      await expect(fig.locator('.amx__set--mask rect.amx__chip').nth(n), `${scheme} ${n}`).toHaveCSS('stroke', hl);
      await expect(fig.locator('.amx__set--mask rect.amx__chip').nth(n), `${scheme} ${n}`).toHaveCSS('stroke-width', '2px');
    }
    expect(await style(seg('ln', 1), 'stroke'), scheme).toBe(surface);
    expect(await style(fig.locator('.amx__pair--mask rect.amx__swatch'), 'stroke'), scheme).toBe(surface);
    await expect(row('mask'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('ln'), scheme).toHaveCSS('background-color', CLEAR);
    await pairs('mask');
    // 指着「什么都不开」那根条的分数那一段
    await pointAt(page, hitOf(fig, 'score', 0), mobile);
    await expect(seg('score', 0), scheme).toHaveCSS('stroke', hl);
    await expect(seg('score', 1), scheme).toHaveCSS('stroke', hl);
    expect(await style(seg('mask', 0), 'stroke'), scheme).toBe(surface);
    await expect(hitOf(fig, 'score', 0), scheme).toHaveCSS('stroke', 'none');
    await expect(row('score'), scheme).not.toHaveCSS('background-color', CLEAR);
    await pairs('score');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.amx svg').evaluate((svg: SVGSVGElement) => {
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
    // 合计的字不压在接指针的矩形和小格上
    for (const t of svg.querySelectorAll<SVGTextElement>('text.amx__total')) {
      const b = t.getBBox();
      for (const r of svg.querySelectorAll<SVGRectElement>('rect.amx__hit, rect.amx__slot')) {
        const c = r.getBBox();
        if (b.x < c.x + c.width && c.x < b.x + b.width && b.y < c.y + c.height && c.y < b.y + b.height) out.push(`${t.textContent} 压住接指针的矩形`);
      }
    }
    return out;
  });
}

test('the figure fits, the bars and the axis carry their labels, and no label leaves the board or covers another', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.amx__title')).toHaveText('一层存下的激活（GPT-3 175B 的形状，micro-batch 为 1）');
  await expect(fig.locator('text.amx__label')).toHaveText(['什么都不开', '当前设置']);
  await expect(fig.locator('text.amx__tick')).toHaveText(['0', '25%', '50%', '75%', '100%', '占「什么都不开」那一层的比例']);
  await expect(fig.locator('text.amx__total')).toHaveText(['2.87 GB', '579 MB']);
  await expect(fig.locator('.amx__note')).toContainText('每根条右边的小色块按条里从左往右的顺序各对应一段，窄的段也可以指着它的色块。');
  // 默认、两个滑块的四个角、开关全开，各查一次
  for (const [si, ti, sp, sel, fa] of [[1, 3, 0, 0, 0], [0, 0, 0, 0, 0], [5, 0, 0, 0, 0], [0, 3, 1, 1, 1], [5, 3, 0, 0, 0], [5, 3, 1, 1, 1], [5, 0, 0, 0, 1]] as const) {
    await set(fig, si, ti, sp, sel, fa);
    expect(await stray(fig), `${si}${ti}${sp}${sel}${fa}`).toEqual([]);
  }
  await expectFiguresFit(page);
});

test('zero-fsdp, tensor-parallel, mlp-backprop, flash-attention, pipeline-parallel and parallelism-planning list it as related both ways, four of them point here, and it is the fourth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'mlp-backprop', 'flash-attention', 'pipeline-parallel', 'parallelism-planning']);
  const CASES = [
    ['coding/mlp-backprop/', '#interview', `一层 Transformer 存多少激活、选择性重算和整层重算各省多少，见${TITLE}。`],
    ['distributed/zero-fsdp/', '#interview', `每层的激活怎样记账、这几种办法各省多少，见${TITLE}。`],
    ['distributed/tensor-parallel/', '.prose', `张量并行以外怎样再省激活（选择性重算、整层重算和 offload），见${TITLE}。`],
    ['inference/flash-attention/', null, ''],
    ['distributed/pipeline-parallel/', '.prose', `每级存下的激活怎样记账、交错时第一级存多少层的量，见${TITLE}。`],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="distributed/activation-recompute/"]'), p).toHaveCount(1);
    if (where) await expect(page.locator(where).filter({ hasText: text }), p).toHaveCount(1);
  }
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 4)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel', 'activation-recompute']);
  await expect(page.locator('article[data-topic="activation-recompute"]')).toContainText('5 道面试题 · 含手撕');
});
