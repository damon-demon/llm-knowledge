import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/collectives-ddp/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const TITLE = '「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页';
const SLIDERS = ['卡数 N', '桶的上限'] as const;
const WINDOW = ['2606.22768', '2607.13332', '2610.03457', '10.1145/3789240.3829152', '10.1145/3789240.3828748', '10.1109/HPEC72120.2026.11802082'] as const;
const LINES = {
  ring: 'return [np.concatenate(p) for p in parts], sends',
  rd: 'partner = [i ^ k for i in range(p)]',
  hier: 'out, s2 = ring_all_reduce([parts[i][j] for i in ids])',
  comm: 'if total >= caps[min(k, len(caps) - 1)]:',
} as const;
const KEYS = ['ring', 'rd', 'hier', 'cross', 'bwd', 'comm', 'exposed'] as const;
const PAIRS = ['ring', 'rd', 'hier', 'cross', 'bwd', 'comm', 'exposed', 'end'] as const;
const NB = '\u00a0';

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['ringS', 'ringB', 'rdS', 'rdB', 'hierS', 'hierB', 'cross', 'bwd', 'buckets', 'sizes', 'comm', 'exposed'] as const;
/** 读数的字（不换行的空格换成普通空格再比；\u00a0 本身在第一个 test 里逐字核对） */
const reads = async (fig: Locator) => (await Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()))).map((s) => s!.replaceAll(NB, ' '));
/** KaTeX 的公式：按源码找 */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

/** 两个取值都在自己的格子里、只占一行（「256 MiB」最宽） */
async function inside(fig: Locator, at: string) {
  const vals = fig.locator('.viz-slider__value');
  const over = await vals.evaluateAll((els) => els.map((el) => el.scrollWidth - el.clientWidth));
  expect(over, at).toHaveLength(2);
  for (const o of over) expect(o, `${at}: value inside its column`).toBeLessThanOrEqual(0);
  const lines = await vals.evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  for (const h of lines) expect(h, `${at}: one line`).toBeLessThan(2);
}

// 左边七档卡数、右边五档桶的上限的读数（和 tests/unit/collectives.test.tsx 的 TABLE_N、TABLE_CAP 一样）
const LEFT: Record<string, string[]> = {
  '16': ['600 µs', '58.2 ms', '26.0 µs', '46.1 ms', '68.0 µs', '12.9 ms', '1.29 MiB'],
  '64': ['2.52 ms', '63.0 ms', '66.1 µs', '108 ms', '308 µs', '16.0 ms', '2.70 MiB'],
  '1024': ['40.9 ms', '102 ms', '146 µs', '231 ms', '5.11 ms', '21.7 ms', '23.8 MiB'],
};
const RIGHT: Record<string, string[]> = {
  '4': ['4.32 ms', '12', '16、8、16、8、16、8、16、8、16、8、16、8', '5.90 ms', '2.06 ms'],
  '16': ['4.32 ms', '7', '16、24、24、24、24、24、8', '4.36 ms', '866 µs'],
  '25': ['4.32 ms', '4', '40、32、40、32', '3.44 ms', '798 µs'],
  '64': ['4.32 ms', '3', '64、72、8', '3.13 ms', '1.60 ms'],
  '256': ['4.32 ms', '1', '144', '2.51 ms', '2.51 ms'],
};

test('every slider track is wider than 100px, every name and value fits, and both ends of both sliders give the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.clx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  const at = async (n: string, cap: string) => {
    await expect(slider(fig, '卡数 N'), `${n} ${cap}`).toHaveAttribute('aria-valuetext', n);
    await expect(slider(fig, '桶的上限'), `${n} ${cap}`).toHaveAttribute('aria-valuetext', `${cap}${NB}MiB`);
    await expect(box, `${n} ${cap}`).toHaveAttribute('data-n', n);
    await expect(box, `${n} ${cap}`).toHaveAttribute('data-cap', cap);
    expect(await reads(fig), `${n} ${cap}`).toEqual([...LEFT[n], ...RIGHT[cap]]);
    await expect(fig.locator('text.clx__title').first(), `${n} ${cap}`).toHaveText(`${n} 卡 all-reduce 的时间`);
    await inside(fig, `N = ${n}、上限 ${cap} MiB`);
  };
  // 初值：64 张卡，桶的上限 25 MiB
  await at('64', '25');
  // toHaveText 会把不换行的空格折成普通的空格，读数行里的 \u00a0 用 textContent 逐字核对
  expect(await fig.locator('.clx__row-read').evaluateAll((els) => els.map((e) => e.textContent))).toEqual([
    `ring：1${NB}KiB 时 2.52${NB}ms，1${NB}GiB 时 63.0${NB}ms`,
    `recursive doubling：66.1${NB}µs、108${NB}ms`,
    `分层：308${NB}µs、16.0${NB}ms`,
    `消息小于 2.70${NB}MiB 时 recursive doubling 最快，再大分层最快`,
    `反向 4.32${NB}ms，梯度装进 4${NB}个桶：40、32、40、32${NB}MiB`,
    `通信合计 3.44${NB}ms（这些桶在 64${NB}卡上都是分层最快）`,
    `反向结束以后还要等 798${NB}µs`,
  ]);
  await slider(fig, '卡数 N').press('Home');
  await at('16', '25');
  await slider(fig, '桶的上限').press('Home');
  await at('16', '4');
  await slider(fig, '卡数 N').press('End');
  await at('1024', '4');
  await slider(fig, '桶的上限').press('End');
  await at('1024', '256');
  await slider(fig, '卡数 N').press('Home');
  await at('16', '256');
  // 对比题里说到的另外两档桶
  await to(fig, '卡数 N', 2);
  await to(fig, '桶的上限', 1);
  await at('64', '16');
  await to(fig, '桶的上限', 3);
  await at('64', '64');
  expect(errors).toEqual([]);
});

/** 指着一条线、交点的圈或右边的一段：线按坐标点在第 n 个点上，圈点在圆心，矩形点在中心 */
async function pointAt(page: Page, el: Locator, n: number, want: string, mobile: boolean) {
  await el.evaluate((e) => e.scrollIntoView({ block: 'center' }));
  const xy = await el.evaluate((e, i) => {
    const m = (e as SVGGraphicsElement).getScreenCTM()!;
    let p: { x: number; y: number };
    if (e instanceof SVGPolylineElement) p = e.points.getItem(i);
    else if (e instanceof SVGCircleElement) p = { x: e.cx.baseVal.value, y: e.cy.baseVal.value };
    else {
      const r = e as SVGRectElement;
      p = { x: r.x.baseVal.value + r.width.baseVal.value / 2, y: r.y.baseVal.value + r.height.baseVal.value / 2 };
    }
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  }, n);
  // 指针落在这一组自己的热区上（线是剪开的带子，圈是透明的大圈，右边是那一段本身）
  const hit = await page.evaluate(({ x, y }) => {
    const e = document.elementFromPoint(x, y);
    return `${e?.getAttribute('class')} ${e?.closest('[data-hl]')?.getAttribute('data-hl')}`;
  }, xy);
  expect(hit, want).toBe(want);
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}
const curveOf = (fig: Locator, key: string) => fig.locator(`.clx__set--${key} polyline.clx__curve`);
/** 默认 64 张卡时指的点：ring 在 1/32 MiB（第 40 个点），recursive doubling 在 1/128 MiB（第 24 个），分层在约 430 MiB（第 150 个）；三条线在这些地方彼此隔着 15 px 以上，也离交点的圈远 */
const AT = { ring: 40, rd: 24, hier: 150 } as const;
const target = (fig: Locator, key: (typeof KEYS)[number]) => {
  if (key === 'ring' || key === 'rd' || key === 'hier') return { el: curveOf(fig, key), n: AT[key], want: `clx__hitband ${key}` };
  if (key === 'cross') return { el: fig.locator('circle.clx__hitring'), n: 0, want: 'clx__hitring cross' };
  if (key === 'exposed') return { el: fig.locator('rect.clx__exposed').first(), n: 0, want: 'clx__exposed exposed' };
  return { el: fig.locator(`.clx__set--${key} rect.clx__seg`).nth(1), n: 0, want: `clx__seg clx__seg--${key} clx__seg--b ${key}` };
};

test('each readout row lights its group and its code line, and pointing at a curve, the ring or a segment lights the row', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  // 每个 key 在图里挂一组、一行读数；ring、rd、hier、comm 在解法里各挂一行。图例的八对没有 key：每一对讲它那一组，「反向结束」点亮哪一组都变淡
  for (const key of KEYS) {
    const fig = await open(page);
    const row = fig.locator(`.clx__row-read[data-hl="${key}"]`);
    await row.scrollIntoViewIfNeeded();
    await point(row, mobile);
    await expect(fig.locator(`.clx__set--${key}`), key).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(2);
    const coded = key in LINES;
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(coded ? 3 : 2);
    if (coded) await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toContainText(LINES[key as keyof typeof LINES]);
    for (const p of PAIRS) await expect(fig.locator(`.clx__pair--${p}`), `${key} ${p}`).toHaveCSS('opacity', p === key ? '1' : '0.25');
  }
  const fig = await open(page);
  const lit = fig.locator('.clx__row-read[data-hl-on]');
  // 相邻两次指的 key 都不一样（触屏上再点一次同一个 key 会取消）
  for (const key of ['ring', 'cross', 'rd', 'bwd', 'hier', 'comm', 'exposed', 'ring'] as const) {
    const t = target(fig, key);
    await pointAt(page, t.el, t.n, t.want, mobile);
    await expect(lit, key).toHaveAttribute('data-hl', key);
    await expect(lit, key).toHaveCount(1);
  }
  // 卡数两头，三条线也都指得到（交点移动，指的点不变）
  for (const n of [0, 6]) {
    await to(fig, '卡数 N', n);
    for (const key of ['rd', 'hier', 'ring'] as const) {
      const t = target(fig, key);
      await pointAt(page, t.el, t.n, t.want, mobile);
      await expect(lit, `${n} ${key}`).toHaveAttribute('data-hl', key);
    }
  }
  // 代码的一行也点亮图里的那一组
  await point(page.locator(`${CODE} .ac__ln[data-hl="hier"] span`).first(), mobile);
  await expect(fig.locator('.clx__set--hier')).toHaveAttribute('data-hl-on', '');
  // 框、网格、反向结束的线、看得见的线和圈、图例和字都不接指针
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.clx__frame', 'line.clx__grid', 'line.clx__end', 'polyline.clx__curve', 'circle.clx__ring', 'line.clx__swatch', 'rect.clx__swatch', 'circle.clx__swatch', 'text.clx__name', 'text.clx__title', 'text.clx__tick', 'text.clx__ytick'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
  for (const sel of ['polygon.clx__hitband', 'circle.clx__hitring', '.clx__set rect.clx__seg', '.clx__set rect.clx__exposed']) expect(await pe(fig.locator(sel).first()), sel).toBe('all');
});

test('the code is the 手撕 of the page, the page has six questions, and every number in the answers, the prose and the callout is there', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/collectives.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def ring_all_reduce(bufs):');
  for (const t of ['def recursive_doubling_all_reduce(bufs):', 'def hierarchical_all_reduce(bufs, g):', 'def ddp_buckets(sizes, caps):', 'p = 1 << (n.bit_length() - 1)', 'cur[r + 1] = cur[r + 1] + cur[r]', 'parts[ids[(j + 1) % g]][c] += data'])
    await expect(code, t).toContainText(t);
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 几行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  expect(await code.locator('.ac__ln[data-hl]').evaluateAll((els) => els.map((el) => el.getAttribute('data-hl')))).toEqual(['ring', 'rd', 'hier', 'comm']);
  for (const t of ['def figure_readouts', 'def _js', 'def _check_bufs', 'def allreduce_time', 'def comm_timeline', 'def accumulate_and_sync', 'def grad_ready_order', 'def _check_nodes', 'def _check_sizes']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const) await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const q = (id: string) => page.locator(`#interview .qi[data-qid="coll-${id}"]`);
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
      '1 KiB 时 recursive doubling 66.1 µs、分层 308 µs、ring 2.52 ms；1 GiB 时分层 16.0 ms、ring 63.0 ms、recursive doubling 108 ms',
      '消息小于 2.70 MiB 时 recursive doubling 最快',
      '右边反向 4.32 ms，梯度装进 4 个桶（40、32、40、32 MiB），通信合计 3.44 ms，反向结束以后还要等 798 µs',
      'ring 在 1 KiB 时从 600 µs 涨到 40.9 ms',
      '1 GiB 时从 58.2 ms 涨到 102 ms',
      'recursive doubling 在 1 KiB 时从 26.0 µs 到 146 µs，卡数每翻一倍多一步、多约 20 µs',
      '1 GiB 时从 46.1 ms 到 231 ms',
      '分层在 1 GiB 时只从 12.9 ms 到 21.7 ms',
      '交点从 1.29 MiB 移到 23.8 MiB',
      '12 个桶的通信合计 5.90 ms，比 4.32 ms 的反向还长',
      '多等 2.06 ms',
      '16 MiB 时 7 个桶，多等 866 µs；25 MiB 时最少，798 µs',
      '64 MiB 时 3 个桶（64、72、8 MiB），通信合计 3.13 ms',
      '多等 1.60 ms',
      '256 MiB 时 144 MiB 的梯度全在一个桶里',
      '2.51 ms 全露在外面',
      '12 个桶就是 3.70 ms（本页算的）',
      '默认 25MB',
      '在两台机器的 16 张 V100 上测到，用 NCCL 时 ResNet-50 的桶 10MB 到 25MB 最快',
      '是 50MB',
      '每个节点 8 条跨节点链路只用上 1 条',
      '（doi 10.1109/HPEC72120.2026.11802082，3 位作者，只看了摘要）',
      '实测把时间降到原来的 1/2.2',
      '用 Gloo 时两个模型都是 5MB',
      '§4.2',
      '§6.1 说最优的桶大小可能随模型变大、但比线性慢',
      '默认 64 张卡、桶的上限 25 MiB',
      '从 16 张到 1024 张',
      '4 MiB 时每个张量自成一桶',
    ],
    ['14\\alpha_{\\text{in}} + 14\\alpha_{\\text{out}} = 308', 'N-1', '2M\\beta_{\\text{out}}'],
  );
  await has(
    q('primitives'),
    ['nccl-tests', '只要用的是点对点的收发', '记在 Rabenseifner 名下', '见「ZeRO-1/2/3 与 FSDP」那一页。'],
    ['2(N-1)/N', '(N-1)/N', '2\\frac{N-1}{N}M'],
  );
  await has(
    q('algorithms'),
    ['§5.3', '引理 4', '定理 1', '§4.5', '（本页算的）', '§4.4、§5.1', '（本页推的）', '1811.05233 v2 §2.2', '1807.11205', 'NCCLHierarchicalAllreduce', 'NCCL 2.32.3', 'CollnetDirect', 'nBytes', 'NCCL 2.4'],
    ['2(N-1)\\alpha + 2\\frac{N-1}{N}M\\beta', '\\lceil 2(N-1)X/N\\rceil', '\\log_2N\\,(\\alpha + M\\beta)', 'r\\oplus2^k', '\\log_2N/2'],
  );
  await has(
    q('calc'),
    ['（14 GB）', '也收 24.5 GB', '合计约 0.245 秒', '约是 ring 的 21%（本页算的）', '（doi 10.1145/3789240.3829152，41 位作者，只看了摘要）', '最多是机架内的 30 倍', '缩短到 1/11', '占用减半'],
    ['1.4\\times10^{10}', '2\\times\\frac78\\times14 = 24.5', '2M = 28', '24.5\\times10^9\\times10^{-11} = 0.245', '= 140', '= 17.92', '3\\times(10\\,\\mu\\text{s} + 10.24\\text{ ns})\\approx30.03'],
  );
  await has(
    q('low-bandwidth'),
    [
      '见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。',
      '分别快 38% 和 57%',
      '图 11(b)',
      '端到端的通信量最多降到 1/5',
      '最多是 Adam 的 3.3 倍',
      '秩 2 时每个 epoch 发 8 MB（论文表 3 写的压缩比是 136 倍）、SGD 发 1023 MB，每个 batch 的时间少 23%，测试精度 94.4% 对 94.3%',
      '困惑度是 15.02',
      '15.30',
      '通信只有它的 1/500',
      '14.72',
      '（10 位作者，只看了摘要）',
      '（5 位作者，只看了摘要）',
      '从 75% 降到 8%',
      '33.4',
      '32.6',
      '28.2',
      '（doi 10.1145/3789240.3828748，30 位作者，只看了摘要）',
      '最多压到 1/4',
      '15.2%',
      '（12 位作者，只看了摘要）',
      '330 个',
      '8.6B 参数、5000 亿 token',
      '63%',
    ],
    ['H = 500', '1/A'],
  );
  await has(
    q('handwrite'),
    ['（find_unused_parameters=False 时）', '1 MiB（dist._DEFAULT_FIRST_BUCKET_BYTES）', '300 组固定种子的随机例子', 'dist._compute_bucket_assignment_by_size'],
    ['r\\oplus2^k', '2\\frac{N/g-1}{N}M'],
  );
  const article = page.locator('.prose');
  await has(
    article,
    [
      '见「ZeRO-1/2/3 与 FSDP」那一页。',
      '见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。',
      '1 KiB 时 recursive doubling 66.1 µs 最快，1 GiB 时分层 16.0 ms 最快，交点在 2.70 MiB',
      '通信合计 3.44 ms，比 4.32 ms 的反向短，反向结束以后还要等 798 µs',
      'ring 在 1 KiB 时要 40.9 ms，交点移到 23.8 MiB',
      '12 个桶的通信合计 5.90 ms，比反向还长，要等 2.06 ms',
      '2.51 ms 的通信全在反向之后',
      '图是示意',
      '每个节点 8 条跨节点链路只用上 1 条',
      '默认的第一个桶是 1 MiB',
      '最后一个在 5.118 ms 结束，比反向多 798 µs',
      '§3.2.4',
    ],
    ['M^* = \\Delta_\\alpha/\\Delta_\\beta', '\\Delta_\\alpha = 11\\times2 + 11\\times20 = 242', '1.25\\times5 + 2.78125\\times30 = 89.6875', 'M^*\\approx2.70', 'S_i = \\max(R_i, E_{i-1})', '\\frac{1}{NA}\\sum_{r,a}\\nabla\\ell_{r,a}'],
  );
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['2(N−1)/N', '25MB', '38.0%']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文（含说明框）和图里都没有
  for (const id of WINDOW) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the curves, the ring and the segments take their colours, and pointing lights them in --link-hl in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'strokeDasharray') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const tok = (t: string) => tokenColor(page, t);
    const [accent, latent, ok, text, text2, hl] = await Promise.all(['--accent', '--viz-latent', '--ok', '--text', '--text-2', '--link-hl'].map(tok));
    // 点亮的描边和每一种填色、线色都不一样（反向结束后的那一截填 --text，不用和 --link-hl 一样的 --warn）
    for (const c of [accent, latent, ok, text, text2]) expect(hl, scheme).not.toBe(c);
    const COLOR = { ring: accent, rd: ok, hier: latent } as const;
    const DASH = { ring: 'none', rd: '4px, 3px', hier: 'none' } as const;
    for (const k of ['ring', 'rd', 'hier'] as const) {
      expect(await style(curveOf(fig, k), 'stroke'), `${scheme} ${k}`).toBe(COLOR[k]);
      expect(await style(curveOf(fig, k), 'strokeDasharray'), `${scheme} ${k}`).toBe(DASH[k]);
    }
    const ring = fig.locator('.clx__set--cross circle.clx__ring');
    expect(await style(ring, 'stroke'), scheme).toBe(text);
    const end = fig.locator('line.clx__end:not(.clx__swatch)');
    expect([await style(end, 'stroke'), await style(end, 'strokeDasharray')], scheme).toEqual([text2, '2px, 2px']);
    const comm = fig.locator('.clx__set--comm rect.clx__seg');
    expect(await style(comm.first(), 'fill'), scheme).toBe(accent);
    expect(await style(comm.nth(1), 'fill'), scheme).not.toBe(accent);
    const exposed = fig.locator('.clx__set--exposed rect.clx__exposed');
    expect(await style(exposed, 'fill'), scheme).toBe(text);
    const bwd = fig.locator('.clx__set--bwd rect.clx__seg');
    expect(await style(bwd.first(), 'fill'), scheme).not.toBe(await style(bwd.nth(1), 'fill'));
    // 图例的线、圈和块和图里的一样
    const sw = fig.locator('.clx__key line.clx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => `${getComputedStyle(el).stroke} ${getComputedStyle(el).strokeDasharray}`)), scheme).toEqual([`${accent} none`, `${ok} 4px, 3px`, `${latent} none`, `${text2} 2px, 2px`]);
    expect(await style(fig.locator('.clx__key circle.clx__swatch'), 'stroke'), scheme).toBe(text);
    expect(await fig.locator('.clx__key rect.clx__swatch').evaluateAll((els) => els.map((el) => getComputedStyle(el).fill)), scheme).toEqual([await style(bwd.first(), 'fill'), accent, text]);
    await expect(fig.locator('.clx__key text')).toHaveText(['ring', 'recursive doubling', '分层', '交点', '反向', '通信', '反向结束后的通信', '反向结束']);
    expect(await style(fig.locator('[data-v="rdS"]'), 'color'), scheme).toBe(accent);
    const row = (key: string) => fig.locator(`.clx__row-read[data-hl="${key}"]`);
    for (const k of KEYS) await expect(row(k), scheme).toHaveCSS('background-color', CLEAR);
    const pairs = (on: string | null) => Promise.all(PAIRS.map((p) => expect(fig.locator(`.clx__pair--${p}`), `${scheme} ${on} ${p}`).toHaveCSS('opacity', on === null || p === on ? '1' : '0.25')));
    await pairs(null);
    // 指着 recursive doubling 的线：它变成 2.5px 的 --link-hl，热区的带子仍然透明、没有描边
    const t = target(fig, 'rd');
    await pointAt(page, t.el, t.n, t.want, mobile);
    await expect(curveOf(fig, 'rd'), scheme).toHaveCSS('stroke', hl);
    await expect(curveOf(fig, 'rd'), scheme).toHaveCSS('stroke-width', '2.5px');
    const band = fig.locator('.clx__set--rd polygon.clx__hitband');
    await expect(band, scheme).toHaveCSS('stroke', 'none');
    await expect(band, scheme).toHaveCSS('fill', CLEAR);
    // 描边宽也是 0：pointer-events: all 时描边那一圈也接指针，点亮时不能多占旁边的线
    await expect(band, scheme).toHaveCSS('stroke-width', '0px');
    expect(await style(curveOf(fig, 'hier'), 'stroke'), scheme).toBe(latent);
    expect(await style(ring, 'stroke'), scheme).toBe(text);
    await expect(row('rd'), scheme).not.toHaveCSS('background-color', CLEAR);
    await pairs('rd');
    // 指着交点的圈：圈变成 2.5px 的 --link-hl，透明的大圈没有描边
    const c = target(fig, 'cross');
    await pointAt(page, c.el, c.n, c.want, mobile);
    await expect(ring, scheme).toHaveCSS('stroke', hl);
    await expect(ring, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(fig.locator('circle.clx__hitring'), scheme).toHaveCSS('stroke', 'none');
    await expect(fig.locator('circle.clx__hitring'), scheme).toHaveCSS('fill', CLEAR);
    await expect(fig.locator('circle.clx__hitring'), scheme).toHaveCSS('stroke-width', '0px');
    expect(await style(curveOf(fig, 'rd'), 'stroke'), scheme).toBe(ok);
    await pairs('cross');
    // 指着一个通信的桶：这一组的每个桶描 1.5px 的 --link-hl，填色不变
    const m = target(fig, 'comm');
    await pointAt(page, m.el, m.n, m.want, mobile);
    await expect(comm.first(), scheme).toHaveCSS('stroke', hl);
    await expect(comm.first(), scheme).toHaveCSS('stroke-width', '1.5px');
    expect(await style(comm.first(), 'fill'), scheme).toBe(accent);
    expect(await style(bwd.first(), 'stroke'), scheme).not.toBe(hl);
    await pairs('comm');
    // 指着反向结束后的那一截：它描 1.5px 的 --link-hl（不是全局规则的 2.5px），填色不变
    const e = target(fig, 'exposed');
    await pointAt(page, e.el, e.n, e.want, mobile);
    await expect(exposed, scheme).toHaveCSS('stroke', hl);
    await expect(exposed, scheme).toHaveCSS('stroke-width', '1.5px');
    expect(await style(exposed, 'fill'), scheme).toBe(text);
    await pairs('exposed');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.clx svg').evaluate((svg: SVGSVGElement) => {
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
  await expect(fig.locator('text.clx__title')).toHaveText(['64 卡 all-reduce 的时间', '64 卡上的 DDP：反向和通信']);
  await expect(fig.locator('text.clx__ytick')).toHaveText(['10 µs', '0.1 ms', '1 ms', '10 ms', '0.1 s', '1 s', '反向', '通信']);
  await expect(fig.locator('text.clx__tick')).toHaveText(['1 KiB', '1 MiB', '1 GiB', '0 ms', '2 ms', '4 ms', '6 ms', '每张卡的消息（对数刻度）', '时间']);
  await expect(fig.locator('.clx__note')).toContainText('示意：两级的 α-β 模型，常数是随手取的');
  // 字都不随滑块动，四个角和默认各查一次
  for (const [n, c] of [[2, 2], [0, 0], [6, 0], [0, 4], [6, 4]] as const) {
    await to(fig, '卡数 N', n);
    await to(fig, '桶的上限', c);
    expect(await stray(fig), `N ${n} cap ${c}`).toEqual([]);
  }
  await expectFiguresFit(page);
});

test('zero-fsdp and batch-size-noise-scale list it as related both ways and point here, and it is the first page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['zero-fsdp', 'tensor-parallel', 'batch-size-noise-scale', 'expert-parallel', 'parallelism-planning', 'fault-tolerance']);
  const CASES = [
    ['distributed/zero-fsdp/', '#interview', `ring、recursive doubling 和分层的 all-reduce 各在什么时候快，见${TITLE}。`],
    ['optimization/batch-size-noise-scale/', '#interview', `多卡上累积时每个 optimizer step 只同步一次梯度，DDP 怎样分桶、和反向重叠，见${TITLE}。`],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="distributed/collectives-ddp/"]'), p).toHaveCount(1);
    await expect(page.locator(where).filter({ hasText: text }), p).toHaveCount(1);
  }
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 2)).toEqual(['collectives-ddp', 'zero-fsdp']);
  await expect(page.locator('article[data-topic="collectives-ddp"]')).toContainText('6 道面试题 · 含手撕');
});
