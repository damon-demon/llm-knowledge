import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point } from './viz-helpers';

const URL = 'distributed/tensor-parallel/';
const TITLE = '「张量并行与序列并行：Megatron 的列切、行切与 SP」那一页';
/** 一格的文字，公式换回 $TeX$ */
const column = (page: Page, i: number) =>
  page.locator('figure.cmp tbody tr').evaluateAll(
    (rs, j) =>
      rs.map((r) => {
        const c = r.querySelectorAll('td')[j]?.cloneNode(true) as HTMLElement;
        c.querySelectorAll('.katex').forEach((k) => k.replaceWith(`$${k.querySelector('annotation')?.textContent ?? ''}$`));
        return c.textContent?.trim();
      }),
    i,
  );
/** 一个 KaTeX 公式的 TeX 原文里含有 s */
const tex = (loc: Locator, s: string) => expect(loc.locator('annotation[encoding="application/x-tex"]', { hasText: s }), s).not.toHaveCount(0);
/** 一个元素的文字，公式换回 $TeX$，空白合成一个 */
const flat = (loc: Locator) =>
  loc.evaluate((el) => {
    const c = el.cloneNode(true) as HTMLElement;
    for (const k of c.querySelectorAll('.katex')) k.replaceWith('$' + (k.querySelector('annotation')?.textContent ?? '') + '$');
    return c.textContent?.replace(/\s+/g, ' ').trim();
  });
const has = async (loc: Locator, texts: string[], formulas: string[] = []) => {
  for (const t of texts) await expect(loc, t).toContainText(t);
  for (const s of formulas) await tex(loc, s);
};
const q = (page: Page, id: string) => page.locator(`#interview .qi[data-qid="tp-${id}"]`);
const WINDOW_RE = /26(0[6-9]|1[0-2])\.\d{5}/;

test('the table compares no split, TP and TP + SP on shapes, communication and activations, with no empty board', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('thead th')).toHaveText(['切法', 'LayerNorm 的输入', 'MLP 的中间激活', '每层的通信', '每层的激活（字节）']);
  await expect(fig.locator('tbody th')).toHaveText(['不切', 'TP', 'TP + SP']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('每层的激活（字节）');
  await expect(fig.locator('tbody td.cmp__key')).toHaveCount(3);
  // 和 solutions/distributed/tensor_parallel.py 的模拟、layer_activation_bytes 一样（test_the_compare_cells_are_the_simulation_and_the_formulas 逐格核对）
  expect(await column(page, 0)).toEqual(['$s\\times b\\times h$', '$s\\times b\\times h$', '$\\tfrac{s}{t}\\times b\\times h$']);
  expect(await column(page, 1)).toEqual(['$s\\times b\\times 4h$', '$s\\times b\\times \\tfrac{4h}{t}$', '$s\\times b\\times \\tfrac{4h}{t}$']);
  expect(await column(page, 2)).toEqual(['无', '4 次 all-reduce', '4 次 all-gather、4 次 reduce-scatter']);
  expect(await column(page, 3)).toEqual(['$sbh(34 + \\tfrac{5as}{h})$', '$sbh(10 + \\tfrac{24}{t} + \\tfrac{5as}{ht})$', '$\\tfrac{sbh}{t}(34 + \\tfrac{5as}{h})$']);
  await expect(fig.locator('.cmp__panel')).toHaveCount(0);
  await expect(fig.locator('.cmp__board')).toBeHidden();
  await has(
    fig.locator('figcaption'),
    [
      '每一格是一个 micro-batch 在一张卡上的量',
      '形状按 2205.05198 v1 的',
      '「MLP 的中间激活」是',
      '（GeLU 的输入和输出也是这个形状）',
      'TP 一行照 1909.08053 v4 §3，TP + SP 一行照 2205.05198 v1 §4.2.2',
      '形状是本页按它的切法写的。',
      '前向、反向各占一半',
      '不含嵌入和交叉熵。',
      '乘上每个元素的字节数（BF16 是 2）就是字节；这是 2104.04473 v5 §3.2 写的（v3 起才有这句），2205.05198 v1 说序列并行用的带宽和它一样。',
      '序列并行为省显存在反向多做的两次 all-gather（每个块一次，收齐只存了本卡一段的 LayerNorm 输出）、整层重算时重算的前向多做的两次 all-reduce，表里和这个数都没有算。',
      '「每层的激活」一列是 2205.05198 v1 的式 (1)、(2)、(4)，按 16 位的激活、1 字节的 dropout mask 算，不重算。',
      '底色突出的这一列是三行的分别',
      '指着「MLP 的中间激活」或「每层的通信」一格，本页「手撕」一节的代码里对应的行会亮起来。',
      '本页「手撕」一节的测试核对了每一格，形状按本页的切法核对，通信的次数和通信量用模拟，激活和式子对上。',
      '时三行的形状和激活一样，也都不通信。',
    ],
    ['s\\times b\\times h', 'X^s_i', 'Z^h_i', 'h\\to 4h', '8bsh\\tfrac{t-1}{t}', '10sbh', 't = 1', '1/t'],
  );
  // 图注和表里不放 2026 年 6 月以后的论文
  await expect(fig).not.toContainText(WINDOW_RE);
  await expectFiguresFit(page);
});

test('pointing at a linked column lights its lines in the code, and pointing at a line lights the column', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  const table = page.locator('figure.cmp');
  const code = page.locator('figure.ac');
  await expect(table.locator('[data-hl="col"]')).toHaveCount(4); // 表头和三格
  await expect(table.locator('[data-hl="comm"]')).toHaveCount(4);
  await expect(code.locator('.ac__ln[data-hl="col"]')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl="comm"]')).toHaveCount(2);
  await point(table.locator('td[data-hl="col"]').first(), mobile);
  await expect(page.locator('html')).toHaveAttribute('data-hl-active', '');
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl-on]')).toContainText('ys = [gelu(x_i @ a_i) for x_i, a_i in zip(xs, a_cols)]');
  await expect(table.locator('td[data-hl-on]')).toHaveCount(3);
  await expect(table.locator('th[data-hl-on]')).toHaveCount(1);
  await point(table.locator('td[data-hl="comm"]').nth(1), mobile);
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl-on]').first()).toContainText('return all_reduce(zs, comm)');
  await expect(code.locator('.ac__ln[data-hl-on]').last()).toContainText('return all_reduce(dxs, comm)[0], das, dbs');
  await expect(table.locator('td[data-hl="col"][data-hl-on]')).toHaveCount(0);
  // 手机上再点一次同一组会熄掉：先指 col 的那一行，再指 comm 的
  await point(code.locator('.ac__ln[data-hl="col"]'), mobile);
  await expect(table.locator('td[data-hl="col"][data-hl-on]')).toHaveCount(3);
  await point(code.locator('.ac__ln[data-hl="comm"]').last(), mobile);
  await expect(table.locator('td[data-hl-on]')).toHaveCount(3);
  await expect(table.locator('td[data-hl="comm"][data-hl-on]')).toHaveCount(3);
});

test('the page has six questions with a 手撕 question, shows the solution, pins the numbers of its answers and names its helpers', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#overview .stat__v')).toHaveText(['4 次', '1/t', '76%']);
  const overview = page.locator('#overview');
  await has(
    overview,
    [
      '每张卡每层每个 micro-batch 发 8bsh(t − 1)/t 个元素，2104.04473 建议 TP 一般用到一台服务器的卡数为止',
      '按 ring 算这几次的通信量不变（反向为省显存另有 all-gather）',
      '反向各再 all-gather 一次（一层 2 次，和计算重叠；本页按式 (4) 推的）',
      '每层的激活降到不切的 1/t',
      '多一次同步（式 (2)）',
      '图 4 说一共 4 次',
      '（2104.04473 v5 §3.2，v3 起才有这句）',
      'Megatron-LM 的代码（commit 4be0120f）是三次',
      '8 路时 50,257 补到 51,200',
      '§6.2 实测 reduce-scatter 加 all-gather 比一次 all-reduce 慢',
      '§5.4.1 在每台 8 张 A100 的服务器上用 161B 参数的 GPT 模型、64 张卡比',
      '8.3B 在 512 张 V100 上（8 路 TP、64 路数据并行）相对 39 TFLOPs 的单卡基线的扩展效率；§5.1 和图 5 写的是 74%',
      '一层前向、反向一共的 all-reduce（1909.08053 v4 图 4，每次 b·s·h 个元素）',
      'TP 加序列并行时，每层的激活是不切时的几分之一（2205.05198 v1 式 (4)）',
    ],
    ['Y = \\mathrm{GeLU}(XA)', 'Z = \\mathrm{Dropout}(YB)', '8bsh\\tfrac{t-1}{t}', 'b\\times s\\times V', 'g_{\\text{sp}}', '\\bar g_{\\text{sp}}', 'sbh(34 + 5as/h)', 'sbh(10 + 24/t + 5as/(ht))', '\\tfrac{sbh}{t}(34 + 5as/h)', 't = 8'],
  );
  await expect(overview.locator('.abbrs dt', { hasText: /^SP$/ })).toHaveCount(1);
  await expect(page.locator('#gl-sp')).toContainText('Sequence Parallelism · 序列并行');
  await expect(page.locator('#gl-sp')).toContainText('Ulysses 一类按序列切 attention 的做法属于上下文并行。');
  await expect(page.locator('#gl-sp')).toContainText('DeepSpeed Ulysses 的论文（2309.14509 v2）把自己叫作 DeepSpeed sequence parallelism（§1、图 2）。');
  // 本页就是 SP、TP 的详解，弹出框里不再链回本页
  await expect(page.locator('#gl-sp .gl-pop__link, #gl-tp .gl-pop__link')).toHaveCount(0);

  await has(
    q(page, 'mlp-split'),
    [
      '（后一个写在图 3a 里）',
      '（式 (3)），中间不用同步',
      '（本页推的；三篇论文都没有写这条，2104.04473 v5 表 1 里',
      '的配置都满足，Megatron-LM 的代码（commit 4be0120f）在 KV head 数不少于',
      'GQA、MQA 的 KV head 在 TP 下怎样分到各卡，见「MHA / MQA / GQA / MLA」那一页。',
      '1909.08053 v4 图 4 说一共 4 次',
      '见「FFN 与 GLU 变体（SwiGLU）」那一页（那一页的',
      '（本页推的，本页的测试核对了两种切法）',
    ],
    ['[A_1, \\dots, A_t]', '[B_1; \\dots; B_t]', 'Y_i = \\mathrm{GeLU}(XA_i)', '\\mathrm{GeLU}(X_1A_1 + X_2A_2) \\ne \\mathrm{GeLU}(X_1A_1) + \\mathrm{GeLU}(X_2A_2)'],
  );
  await has(
    q(page, 'operators'),
    [
      '1909.08053 v4 图 3 的说明',
      '代码 1 的',
      '（本页的测试核对了，只用一张卡的部分和时',
      '（图 5）',
      '2205.05198 v1 §4.2.2 把这一段按',
      '一层前向、反向一共 4 次 all-gather 和 4 次 reduce-scatter，只加 TP 时是 4 次 all-reduce。',
      '（本页的测试核对了模拟的一层里总量相同，不含反向多做的 all-gather）',
      '这一次不在「4 次和 4 次」里（本页的读法）',
      '的代码（commit 4be0120f）在序列并行时也是每个按列切的线性层只存本卡那段输入',
      '所以一层的反向多 2 次 all-gather（本页推的）。',
      '表 4（22B 的一层，',
      '前向从 7.7 ms 降到 7.2 ms',
      '前向加反向从 19.6 ms 降到 19.0 ms',
      '论文说序列并行主要的好处是省下的激活显存。',
    ],
    ['dX = \\sum_i dU_iA_i^\\top', 'U_i = XA_i', 'dA_i = X^\\top dU_i', 'dB_i = Y_i^\\top dZ', '2\\tfrac{t-1}{t}bsh', '\\tfrac{t-1}{t}bsh', 'bsh/t'],
  );
  await has(
    q(page, 'calc'),
    [
      'BF16 是 64 MiB',
      '112 MiB',
      '448 MiB，正是 2104.04473 v5 §3.2 的',
      '80 层是 35 GiB',
      '每层 6 次、672 MiB，80 层 52.5 GiB（本页推的；§3.2 的式子不含这两次）',
      '按示意的带宽（本页的取法）',
      '和每张卡 400 TFLOPs 的示意算力',
      '16 位峰值是 312 TFLOPs，下面示意的 400 TFLOPs 比它还高',
      '时只多 1/6（本页算的）。',
      '35 GiB 要 0.125 s',
      '（一张 200 Gbps 的网卡）时约 1.5 s',
      '2205.05198 v1 式 (7) 去掉词表那一项，不算重算',
      '每张卡按 400 TFLOPs 算（示意）要 0.536 s',
      '通信约是计算的 0.23 倍',
      '跨节点约是 2.8 倍，TP 就成了瓶颈（本页算的）',
      '（本页推的）',
    ],
    ['bsh = 4096\\times8192 = 2^{25}', '2\\cdot\\tfrac{7}{8}', '8bsh\\tfrac{t-1}{t}', '72bsh^2(1 + s/6h)', '2.144\\times10^{14}', '72bsh^2(1 + s/6h)/t', '\\tfrac{t-1}{9h(1 + s/6h)}', '8bsh\\tfrac{2t-1}{2t}'],
  );

  const cmp = q(page, 'compare');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await has(
    cmp,
    [
      '在图上看。',
      '（2205.05198 v1 §4.2.2 写成',
      '只加 TP 时每层前向、反向各 2 次 all-reduce（表里的 4 次），序列并行换成前向、反向各 2 次 all-gather 和 2 次 reduce-scatter，按 ring 每张卡每层每个 micro-batch 都是',
      '的式 (1)、(2)、(4)（16 位的激活',
      '表里没有算。不切时不通信。',
      '在反向多做的两次 all-gather（每个块一次）',
      '这是图 7 里 22B 到 1T 的四个模型',
      '论文说这些结果含附录 B 的显存优化。',
      '（16 位的激活、1 字节的 dropout mask）',
      '整个是不切时的',
      '2205.05198 v1 §6.1 说序列并行和选择性重算各把激活砍掉约一半，合起来不到只加 TP（式 (2)）时的 20%。',
    ],
    ['h\\to 4h', 's\\times b\\times \\tfrac{4h}{t}', '\\tfrac{s}{t}\\times b\\times h', '24sbh', '5as^2b', '10sbh', '5as/h = 80', 's\\times b\\times h', 's\\times b\\times 4h', '8bsh\\tfrac{t-1}{t}', '1/t'],
  );
  // 「在图上看」读到的三格（公式换回 $TeX$）
  const look = await flat(cmp.locator('li', { hasText: '在图上看。' }));
  expect(look).toContain(
    '每层不切是 $114\\,sbh$，约 2.87 GB；只加 TP 是 $23\\,sbh$，约 0.579 GB；加上序列并行是 $14.25\\,sbh$，约 0.359 GB（1 GB 按 $10^9$ 字节，本页算的，测试核对了）',
  );

  await has(
    q(page, 'degree'),
    [
      '2104.04473 v5 §3.2 的 Takeaway #1 说',
      'TP 的度等于一台的卡数（8）时最快',
      '§3.3.2 给的理由是 TP 每个 micro-batch 都要 all-reduce',
      '上最多 20B 参数的模型都好用',
      '用一个 161B 参数的 GPT 模型（图 13 的说明写 162.2B）、64 张卡比',
      '层不够大时 GPU 不一定跑得满',
      '的四个模型（22B 到 1T）都取',
      '（本页推的，三篇论文都没有写这条）',
      '附录 D.1',
      '的代码（commit 4be0120f）在 KV head 数不少于',
      '（表 7 是 8.3B、8 路 TP，head 从 16 个加到 32 个，从 82% 降到 77%）',
      '50,257 补到 51,200，8 路时每张卡 6,400',
      'Takeaway #2',
      '共 512 张 V100（附录 B.1）',
      '节点内 TP、节点间 FSDP 的组合见「ZeRO-1/2/3 与 FSDP」那一页。',
      '每步同步权重时要重新切分，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。',
      'torch 2.12.0 和 2.15.0 的 torch.distributed.tensor.parallel 用 parallelize_module',
      'ColwiseParallel 把 nn.Linear 的权重',
      '切成 Shard(0)，就是本页按列切',
      'RowwiseParallel 切成 Shard(1)',
      'SequenceParallel 管 nn.LayerNorm、nn.Dropout 和 RMSNorm 那一段',
      '文档说目前只支持交叉熵',
    ],
    ['128\\times8 = 1024', 't\\cdot p', '\\text{out}\\times\\text{in}'],
  );
  const hw = q(page, 'handwrite');
  await has(
    hw,
    [
      'def tp_mlp(x, a, b, t):',
      'return sum(parts)  # g：all-reduce',
      'def vocab_parallel_ce(logits, targets):',
      'm = np.max([l.max(axis=1) for l in logits], axis=0)  # all-reduce，取最大值',
      'return np.log(sums) - pred',
      '_VocabParallelCrossEntropy（commit 4be0120f）',
      'k <= v',
      'GeLU 放到求和之后（只有',
      '有一列 logit 加了 1000，目标落在每段的第一个和最后一个词上',
      '交叉熵 3 次、每次',
      '按 ring 算的通信量一样（模拟里不算反向多做的 all-gather）。',
    ],
    ['n = sb', 'iV/t', 't = 1'],
  );

  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/distributed/tensor_parallel.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def tp_mlp(x, a, b, t, comm):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(4); // 3 个 @step，加上第 1 步之前 tp_mlp 的开头
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await has(code, [
    'xs = [x] * t  # f 的前向是恒等，每张卡都有完整的 X',
    'dxs.append(du_i @ a_i.T)  # 只是 dX 的一个部分和',
    "m = all_reduce([l.max(axis=1) for l in logits], comm, op='max')",
    'k = targets - i * v  # 目标在这一段词表里的下标',
    'return [np.log(s) - p for s, p in zip(sums, pred)]',
  ]);
  // region 外的名字：代码里不显示，「手撕」一节的文字逐个点到
  const HIDDEN = [
    '_check_int', '_check_ranks', '_check_axis0', '_check_mlp', '_check_dz', '_check_ids', '_check_ce', 'GELU_C', 'gelu_grad', 'ring_volume', 'all_gather', 'reduce_scatter',
    'vocab_parallel_embedding', 'sp_mlp', 'pad_vocab', 'tp_comm_bytes', 'layer_activation_bytes', '_GspBar', 'make_weights', 'shard_weights', '_attention', 'dense_layer', 'tp_layer',
  ];
  const hand = page.locator('.prose p', { hasText: '本页的手撕题。' });
  for (const name of HIDDEN) {
    await expect(code, name).not.toContainText(`def ${name}`);
    await expect(hand, name).toContainText(name);
  }
  for (const t of ['def _num', 'def _js', 'def gelu(', 'class Comm', 'def all_reduce', 'class _F(', 'class _G(', 'class _Gsp(', 'WEIGHTS = (', 'COLUMN = (', 'ROW = ('])
    await expect(code, t).not.toContainText(t);
  for (const t of ['WEIGHTS', 'COLUMN', 'ROW', '_F', '_G', '_Gsp', 'Comm', 'all_reduce', 'gelu']) await expect(hand, t).toContainText(t);

  const prose = page.locator('.prose');
  await expect(prose.locator('mark')).toHaveCount(1);
  await has(
    prose,
    [
      'ring 上每张卡发多少，见「集合通信与数据并行：通信原语、all-reduce 的算法与 DDP 的分桶」那一页。',
      '节点内 TP 加节点间 FSDP 的组合，见「ZeRO-1/2/3 与 FSDP」那一页。',
      '每步要重新切分权重，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。',
      '是 LayerNorm 的输出，不是本页的 GeLU 的输出',
      '是 LayerNorm 的输入，',
      '是 GeLU 的输出（本页的',
      '的分桶」那一页的',
      '也是每个节点的卡数。',
      '（为省显存，反向还要把两个块的输入各 all-gather 一次）',
      '2104.04473 的 Takeaway #1 用',
      '「参数量与 FLOPs（6ND）」那一页用',
      '「ZeRO-1/2/3 与 FSDP」那一页的',
      '「FFN 与 GLU 变体（SwiGLU）」那一页的',
      '「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页的',
      '1909.08053 v4 附录 B.2 说，并行块外面（残差路径上）的 dropout 每张卡用同一个种子',
      '这就是 2104.04473 v5 §3.2 的式子。',
      '这三次 all-reduce 是 Megatron-LM 的 _VocabParallelCrossEntropy（commit 4be0120f）的做法。',
      '填 0 是同一份代码的 VocabParallelEmbedding。',
      '只用 numpy、torch、math 和标准库的 numbers、decimal。',
      '三次 all-reduce 各是',
      '和直接查表逐位一样、只 all-reduce 一次',
      '（读源码，不起进程组）',
      '守卫的两侧（报错里的数用 _js 照 TypeScript 的 String 打印），不改调用者的数组；对比题、计算题里的数和词表补齐的 51,200。',
      '给出不切的 MLP 按序列切开的各段，前向的通信量和',
      '序列并行时前向、反向各 2 次 all-gather 和 2 次 reduce-scatter，模拟里通信量一样（不算反向多做的 all-gather）；',
      '讲式 (2) 的按行切时照论文写',
      '那一页和「ZeRO-1/2/3 与 FSDP」那一页的',
      '是 Patarasuk 和 Yuan 的元素数，',
      '是 token 数，',
      '是 attention 的值投影，',
    ],
    [
      'Y_i &= \\mathrm{GeLU}(XA_i)',
      'Z &= \\mathrm{Dropout}\\Big(\\sum_{i=1}^{t} Y_iB_i\\Big)',
      'dU_i &= (dZ\\,B_i^\\top)\\odot\\mathrm{GeLU}\'(U_i)',
      'dB_i &= Y_i^\\top dZ',
      'dA_i &= X^\\top dU_i',
      'dX &= \\sum_{i=1}^{t} dU_iA_i^\\top',
      '8bsh\\,\\frac{t-1}{t}',
      '\\frac{t-1}{9h\\,(1 + s/6h)}',
      '\\text{loss} = \\log\\sum_{j=1}^{V} e^{z_j - m} - (z_y - m)',
      '11sbh + 5as^2b',
      '19sbh',
      'sbh\\Big(10 + \\frac{24}{t} + \\frac{5as}{ht}\\Big)',
      '\\frac{sbh}{t}\\Big(34 + \\frac{5as}{h}\\Big)',
      '\\sqrt{2/\\pi}',
      'g_{\\text{sp}}',
      '\\bar f',
    ],
  );
  // 2026 年 6 月以后的论文哪里都没有（本页不需要）
  await expect(page.locator('main')).not.toContainText(WINDOW_RE);
});

test('rl-frameworks and collectives-ddp list it as related both ways, rl-frameworks and zero-fsdp point here, TP links here from other pages, and it is the third page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['collectives-ddp', 'activation-recompute', 'rl-frameworks', 'context-parallel', 'parallelism-planning']);
  const CASES = [
    ['rl-gym/rl-frameworks/', '#interview', true, '张量并行怎样按列、按行切一层的矩阵', `，见${TITLE}。`],
    ['distributed/zero-fsdp/', '#interview', false, '张量并行每层怎样切、通信多少', `，见${TITLE}。`],
  ] as const;
  for (const [p, where, listed, head, tail] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="distributed/tensor-parallel/"]'), p).toHaveCount(listed ? 1 : 0);
    await expect(page.locator(where).filter({ hasText: head }).filter({ hasText: tail }), p).toHaveCount(1);
  }
  await page.goto('distributed/collectives-ddp/');
  await expect(page.locator('#related a[href$="distributed/tensor-parallel/"]')).toHaveCount(1);
  // 别的页上 TP 的弹出框链到本页
  await page.goto('transformer/attention-variants/');
  await expect(page.locator('#gl-tp .gl-pop__link')).toHaveAttribute('href', /distributed\/tensor-parallel\/$/);
  await expect(page.locator('#gl-tp .gl-pop__link')).toHaveText('→ 详解：张量并行与序列并行：Megatron 的列切、行切与 SP');
  await page.goto('distributed/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 3)).toEqual(['collectives-ddp', 'zero-fsdp', 'tensor-parallel']);
  await expect(page.locator('article[data-topic="tensor-parallel"]')).toContainText('6 道面试题 · 含手撕');
});
