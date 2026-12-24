import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'distributed/zero-fsdp/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('each panel shards one more kind of model state', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3 / FSDP']);
  const own: Record<string, number> = { DDP: 0, 'ZeRO-1': 4, 'ZeRO-2': 8, 'ZeRO-3 / FSDP': 12 };
  for (const [name, n] of Object.entries(own)) await expect(panel(page, name).locator('.zs__own')).toHaveCount(n);
  await expect(panel(page, 'DDP').locator('.zs__val')).toHaveText('16Ψ（基准）');
  await expect(panel(page, 'ZeRO-3 / FSDP').locator('.zs__val')).toHaveText('4Ψ（DDP 的 25%）');
  // ZeRO 论文 64 卡、7.5B 的数字
  await expect(page.locator('figure.cmp tbody tr').nth(3).locator('td').nth(3)).toHaveText('1.88 GB');
});

test('pointing at an optimizer-state shard highlights that state in all four panels', async ({ page }, info) => {
  await page.goto(URL);
  const shard = panel(page, 'ZeRO-1').locator('.zs__own[data-hl="optim"]').first();
  await point(shard, info.project.name === 'mobile');
  await expect(page.locator('html')).toHaveAttribute('data-hl-active', '');
  await expect(page.locator('figure.cmp [data-hl="optim"][data-hl-on]')).toHaveCount(28); // 4 + 8 + 8 + 8
  await expect(page.locator('figure.cmp [data-hl="param"][data-hl-on]')).toHaveCount(0);
});

test('on mobile the four panels form a 2×2 grid', async ({ page }, info) => {
  test.skip(info.project.name !== 'mobile', 'mobile layout only');
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [a, b, c, d] = [await box('DDP'), await box('ZeRO-1'), await box('ZeRO-2'), await box('ZeRO-3 / FSDP')];
  expect(Math.abs(a.y - b.y)).toBeLessThan(1);
  expect(b.x).toBeGreaterThan(a.x + a.width - 1);
  expect(c.y).toBeGreaterThan(a.y + a.height - 1);
  expect(Math.abs(c.x - a.x)).toBeLessThan(1);
  expect(Math.abs(d.y - c.y)).toBeLessThan(1);
});

test('the FSDP stepper walks one layer through all-gather and reduce-scatter', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const count = fig.locator('.viz-stepper__count');
  const held = fig.locator('.fsdp__held');
  const prev = fig.getByRole('button', { name: '← 上一步' });
  const next = fig.getByRole('button', { name: '下一步 →' });
  await expect(count).toHaveText('1 / 7');
  await expect(held).toHaveText('每卡持有：W 1/4 · ∇W 0/4');
  await expect(prev).toHaveAttribute('aria-disabled', 'true');

  await next.click();
  await expect(fig.locator('.viz-stepper__title')).toHaveText('forward 前：all-gather 参数');
  await expect(held).toHaveText('每卡持有：W 4/4 · ∇W 0/4');
  await expect(fig.locator('.fsdp__band[data-hl="ag"]')).toHaveCount(1);

  for (let i = 0; i < 4; i++) await next.click();
  await expect(count).toHaveText('6 / 7');
  await expect(fig.locator('.fsdp__band[data-hl="rs"]')).toHaveCount(1);
  await expect(held).toHaveText('每卡持有：W 1/4 · ∇W 1/4');

  await next.click();
  await expect(count).toHaveText('7 / 7');
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  await next.click({ force: true }); // 已经是最后一步，不再前进（aria-disabled 的按钮 Playwright 默认会一直等它可用，所以要 force）
  await expect(count).toHaveText('7 / 7');
});

test('the reduce-scatter line in the code lights up the reduce-scatter band', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 5; i++) await next.click(); // 第 6 步：reduce-scatter 梯度
  await expect(fig.locator('.viz-stepper__count')).toHaveText('6 / 7');
  const line = page.locator('figure.ac .ac__ln[data-hl="rs"]');
  await line.scrollIntoViewIfNeeded();
  await point(line, info.project.name === 'mobile');
  await expect(fig.locator('.fsdp__band[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
});

test('stepping while a key is highlighted keeps the band in sync with its data-hl', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  const press = async () => {
    // 鼠标仍停在代码行上：用键盘前进，才不会因为指针移开而取消高亮
    await next.focus();
    await page.keyboard.press('Enter');
  };
  const band = fig.locator('.fsdp__band');
  const count = fig.locator('.viz-stepper__count');

  // (a) 先高亮再翻页：第 2 步 all-gather 的色条带 ag，翻到第 3 步（无通信）后不能还亮着
  await next.click();
  await expect(count).toHaveText('2 / 7');
  const ag = page.locator('figure.ac .ac__ln[data-hl="ag"]').first();
  await ag.scrollIntoViewIfNeeded();
  await point(ag, mobile);
  await expect(band).toHaveAttribute('data-hl-on', '');
  await press();
  await expect(count).toHaveText('3 / 7');
  await expect(band).not.toHaveAttribute('data-hl');
  await expect(fig.locator('.fsdp__band[data-hl-on]')).toHaveCount(0);

  // (b) rs 已经在高亮时翻到 reduce-scatter 步：色条要补上高亮
  const rs = page.locator('figure.ac .ac__ln[data-hl="rs"]');
  await rs.scrollIntoViewIfNeeded();
  await point(rs, mobile);
  await expect(page.locator('html')).toHaveAttribute('data-hl-active', '');
  for (let i = 0; i < 3; i++) await press();
  await expect(count).toHaveText('6 / 7');
  await expect(band).toHaveAttribute('data-hl', 'rs');
  await expect(band).toHaveAttribute('data-hl-on', '');
});

test('band labels on the accent color stay readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  await fig.getByRole('button', { name: '下一步 →' }).click(); // all-gather：色条用主色
  const label = fig.locator('.fsdp__band .viz-block__label');
  await expect(label).toHaveText('all-gather 参数');
  expect(await label.evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});

/** 一个 KaTeX 公式的 TeX 原文里含有 s */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);
const ANN = 'annotation[encoding="application/x-tex"]';
/** parts 都在 text 里，且按这个顺序 */
const inOrder = (text: string, parts: string[]) => {
  const at = parts.map((p) => text.indexOf(p));
  return at.every((i) => i >= 0) && at.every((i, k) => k === 0 || i > at[k - 1]);
};
const WINDOW = ['2606.27153', '2609.21594', '2610.39412'];

test('推导 opens with the notation: Ψ and N against the other pages, K, A, β per element against β per byte, and the versions read', async ({ page }) => {
  await page.goto(URL);
  const first = await page.locator('.prose h2', { hasText: '推导' }).evaluate((h) => h.nextElementSibling?.textContent ?? '');
  expect(first.startsWith('记号。')).toBe(true);
  const note = page.locator('.prose p', { hasText: '记号。' });
  await expect(note).toHaveCount(1);
  for (const t of [
    '这是 1910.02054 的写法，「优化器状态与显存：8-bit 优化器、GaLore 与主参数」那一页把它记作',
    '「参数量与 FLOPs（6ND）」那一页的',
    '也是参数个数，本模块的',
    '是数据并行的卡数（1910.02054 记作',
    '1 GB 按',
    '是一个 optimizer step 里累积的 micro-batch 数',
    '是每个元素的传输时间，本页的消息按元素数计；「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页的消息按字节数',
    '是每字节的时间',
    '激活值那道题里',
    '本页读的论文版本是 1710.03740 v3、1910.02054 v3（v1 已撤回，ZeRO-R 只在 v3 里）、1604.06174 v2、2006.15704 v1、2101.06840 v1、2104.07857 v1、2304.11277 v2、2306.10209 v1、2410.06511 v3',
    '7.5B、64 卡的 1.88 GB 是 1910.02054 v3 的表 1，同一篇的图 1 和 §5.3 写的是 1.9 GB',
  ])
    await expect(note, t).toContainText(t);
  for (const s of ['\\Psi', 'N_d', 'K = 12', '10^9', '(N-1)/N', '\\alpha', '\\beta', 'M', '\\nabla W', 'O(\\sqrt n)']) await tex(note, s);
  // 每个定义跟着它的符号：符号按出现的顺序，定义的话也按这个顺序
  await expect(note.locator(ANN)).toHaveText(['\\Psi', 'N', 'N', 'N', 'N_d', 'K', 'K = 12', '10^9', '\\Psi', '(N-1)/N', 'A', '\\alpha', '\\beta', 'M', '\\beta', 'k', 'n', 'W', '\\nabla W', 'W', '\\nabla W', 'N', 'r', 's', 'j', 'k', 'k', 's', 'O(\\sqrt n)', 'n', 's', 'A', 'j', 'n = sb', 's', 'k', 'K', 'K', 's', 'N', 'N_{\\text{DP}}', 'W', 'N', 's', 'j', 'k', '\\beta', 'N', 'N', 'N_{\\text{DP}}', 'm', 'A', 's']);
  expect(inOrder((await note.textContent()) ?? '', ['是模型的参数个数', '是每个参数的优化器状态占的字节数', '每步通信量按每张卡发出的元素个数算（收到的一样多），以', '是一个 optimizer step 里累积的 micro-batch 数', '是每发一条消息的固定开销', '是每个元素的传输时间', '是 recursive doubling 的步号', '是一层的参数分片和梯度分片', '是一个线性层的整个权重和它的梯度', '卡数写作 n（就是', '是卡的编号', '是 ring 的第几轮', '是分片的编号', '是 forward 以后重新切到的小组的卡数', '是每个 token 选的 expert 数', '表示序列长度', '是层数', '是序列长度', '是 MLP 的第一个矩阵', '是词的编号', '也是序列长度', '是分成的段数'])).toBe(true);
});

test('the 对比 question reads the four panels, the table and the stepper, and says when 3AΨ holds', async ({ page }) => {
  await page.goto(URL);
  const cmp = page.locator('#interview .qi[data-qid="zero-comm-volume"]');
  await expect(cmp).toHaveAttribute('data-type', '对比');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  for (const t of [
    '在图上看。',
    '16Ψ（基准）、7Ψ（DDP 的 44%）、5.5Ψ（DDP 的 34%）、4Ψ（DDP 的 25%）',
    '「7.5B、N = 64」一列是 120 GB、31.4 GB、16.6 GB、1.88 GB（1910.02054 v3 的表 1）',
    '前三行都是',
    '按 1910.02054 v3 §7 的算法',
    '一步只有一个 micro-batch',
    '就是 1910.02054 v3 §7.2.2 说的 1.5 倍',
    '第 2、4 步是这两次 all-gather，第 6 步是 reduce-scatter',
    '通信量是 1.5 倍，不代表时间是 1.5 倍',
    '后两个数假设每个 micro-batch 都通信；2304.11277 v2 §3.3.4 说 FSDP 也可以不通信地累积',
    '（本页算的），代价是梯度不再分片',
  ])
    await expect(cmp, t).toContainText(t);
  for (const s of ['2\\Psi', '3\\Psi', '4\\Psi', 'N = 4', '(N-1)/N', '(A+1)\\Psi', '3A\\Psi', '(2A+1)\\Psi']) await tex(cmp, s);
  // 每个式子跟着它的方案：同一个式子在答案里出现几次，只查出现过钉不住是哪一条的
  const li = (s: string) => cmp.locator('li', { hasText: s });
  await expect(li('在图上看。').locator(ANN)).toHaveText(['N = 4', '2\\Psi', '3\\Psi']);
  await expect(li('DDP（第一个面板）。').locator(ANN)).toHaveText(['\\Psi', '\\Psi', '2\\Psi']);
  await expect(li('ZeRO-1、ZeRO-2（第二、三个面板）。').locator(ANN)).toHaveText(['\\Psi', '\\Psi', '2\\Psi']);
  await expect(li('ZeRO-3（第四个面板）。').locator(ANN)).toHaveText(['\\Psi', '\\Psi', '\\Psi', '3\\Psi', '3\\Psi', '4\\Psi']);
  await expect(li('梯度累积。').locator(ANN)).toHaveText(['A', '2\\Psi', '(A+1)\\Psi', '3A\\Psi', '(2A+1)\\Psi']);
  expect(inOrder((await li('梯度累积。').textContent()) ?? '', ['DDP / ZeRO-1 仍为', 'ZeRO-2 约', 'ZeRO-3 约', '那样 ZeRO-3 约'])).toBe(true);
  // 答案读的表格：「7.5B、N = 64」一列和「每步通信」一列
  const rows = page.locator('figure.cmp tbody tr');
  expect(await rows.evaluateAll((rs) => rs.map((r) => r.querySelectorAll('td')[3].textContent?.trim()))).toEqual(['120 GB', '31.4 GB', '16.6 GB', '1.88 GB']);
  expect(await rows.evaluateAll((rs) => rs.map((r) => r.querySelectorAll('td')[4].querySelector('annotation')?.textContent))).toEqual(['2\\Psi', '2\\Psi', '2\\Psi', '3\\Psi']);
  // 答案读的数就是图里的
  await expect(page.locator('[data-cmp-panel="ZeRO-2"] .zs__val')).toHaveText('5.5Ψ（DDP 的 34%）');
  await expect(page.locator('figure.cmp tbody tr').nth(2).locator('td').nth(3)).toHaveText('16.6 GB');
});

test('zero-fsdp2-vs-fsdp1 gives the frozen-parameter rules of torch 2.12.0 and 2.15.0 and keeps the window papers on matrix optimizers in its follow-up', async ({ page }) => {
  await page.goto(URL);
  const q = page.locator('#interview .qi[data-qid="zero-fsdp2-vs-fsdp1"]');
  for (const t of [
    'torch 2.12.0 和 2.15.0 的 fully_shard 有一个相关参数 reshard_after_forward。',
    'None（默认）对根模块是 False、对别的模块是 True',
    'TorchTitan（2410.06511 v3 附录 B.1）报告',
    '没有写用了几张卡、什么硬件',
    'FP32 的 reduce-scatter 只跑一个除法的 kernel（先把本地的梯度除以卡数，不再前后各除一次卡数的平方根）',
    'TorchTitan 默认让最后一个 block 在 forward 以后不重新切分（backward 一开始就要再拼它）',
    '整除分片那一维的卡数，不取 1 和那一维的卡数本身）',
    '文档说代价是比 True 多占显存（比 False 少是本页的读法）',
    'torch 2.12.0 和 2.15.0 的 FSDP1 文档说，use_orig_params=False（默认）时每个 FSDP 实例管的参数必须全都冻结或全都不冻结',
    '按参数切分放宽了对冻结参数的限制',
    'pytorch/pytorch 的 issue #114299',
    '可以放进同一个 fully_shard 组（本页的读法，这几份文档都没有提到 LoRA）',
    'LoRA 本身见「LoRA：低秩更新、α/r 与合并回去」那一页。',
    '见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。',
    '见「Shampoo 与 Adafactor：Kronecker 预条件与分解的二阶矩」那一页。',
  ])
    await expect(q, t).toContainText(t);
  await expect(page.locator('#related a[href$="sft-peft/lora/"]')).toHaveCount(1);
  await expect(page.locator('#related a[href$="optimization/muon/"]')).toHaveCount(0);
  const ask = q.locator('p', { hasText: '追问：按参数切分以后，Muon 这类要整块矩阵的优化器怎么办？' });
  await expect(ask).toHaveCount(1);
  for (const t of [
    '2026 年的 2606.27153（11 位作者，只看了摘要）：摘要说',
    '原生的 Muon 实现的开销是前向加反向的 2 倍以上（说的是实现的开销，不是 Newton–Schulz 的 FLOPs，本页的读法）',
    '端到端每步的时间降到原来的 1/1.48 到 1/3.01、优化器步的时间降到原来的 1/6.85 到 1/163.00',
    '在具身基础模型和大语言模型的训练里',
    '（摘要没写和哪种实现比）',
    '整个系统平均每步的时间比 PyTorch FSDP2 少 29.7%',
    '分布式 Muon 的 profiler 步时比别的系统少 5.4% 到 16.0%',
    '同年的 2609.21594（17 位作者，只看了摘要）：摘要说',
    '平均每步的时间比 PyTorch FSDP2 少 29.7%',
    '同年的 2610.39412（3 位作者，只看了摘要）：摘要说',
    '每个块都落在一个分片里时，除了在数据并行的各卡之间同步激活的二阶矩，不需要别的通信',
  ])
    await expect(ask, t).toContainText(t);
  const text = (await ask.textContent()) ?? '';
  // 三篇的顺序，每一句讲论文的话都以「摘要说」开头
  expect(WINDOW.map((id) => text.indexOf(id))).toEqual([...WINDOW.map((id) => text.indexOf(id))].sort((a, b) => a - b));
  expect(text.match(/摘要说/g)).toHaveLength(6);
  for (const id of WINDOW) {
    await expect(page.locator('.prose'), id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator('figure.cmp'), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the cited results carry their versions and settings: ZeRO++, ZeRO-R, the rate limiter, and the no-accumulation condition', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#overview')).toContainText('ZeRO-2 再切梯度，不累积梯度时每步通信量都和 DDP 一样是');
  const choose = page.locator('#interview .qi[data-qid="zero-choose-70b"]');
  await expect(choose).toContainText('2306.10209 v1 报告，权重用 INT8、节点内多存一份权重、梯度用 INT4 时，每步跨节点的通信量从 ZeRO-3 的');
  await expect(choose).toContainText('即 1/4（不算节点内的通信）');
  await expect(choose.locator('li', { hasText: 'ZeRO++' }).locator(ANN)).toHaveText(['3\\Psi', '0.75\\Psi']);
  await expect(choose).toContainText('不是本页「记号」说的元素个数');
  await expect(page.locator('#interview .qi[data-qid="zero-what-remains"]')).toContainText('1910.02054 v3 的 ZeRO-R 专门处理激活值分片（在模型并行的卡之间切掉重复的激活值）');
  const prose = page.locator('.prose');
  for (const t of ['每步通信量（每张卡，不累积梯度）。', 'FSDP 有一个 rate limiter（2304.11277 v2 §3.4.2）', 'torch 2.12.0 和 2.15.0 的 FSDP1 用 limit_all_gathers=True（默认）让 CPU 最多领先两个 all-gather', '同两版的 fully_shard 文档说，FSDP2 不用 record_stream，不需要这样阻塞 CPU。'])
    await expect(prose, t).toContainText(t);
});
