import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit } from './viz-helpers';

const URL = 'optimization/hyperparameter-transfer/';
const TITLE = '「超参怎样随规模迁移：μP、深度与 token 数」那一页';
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
const WINDOW = ['2606.16899', '2608.20061', '2609.08690', '2611.15291', '2611.31166'];

test('the table compares the standard parameterization, μP and CompleteP on what each scales, with no empty board', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('thead th')).toHaveText(['参数化', '隐藏层的 Adam 学习率', '输出层的初始化方差', '输出层的乘子', '残差分支的乘子', '隐藏层的 weight decay']);
  await expect(fig.locator('tbody th')).toHaveText(['标准参数化', 'μP', 'CompleteP']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('隐藏层的 Adam 学习率');
  await expect(fig.locator('tbody td.cmp__key')).toHaveCount(3);
  // 前四列和 solutions/optimization/mup_lr.py 的 rules 一样，weight decay 一列和 weight_decay_for 一样（test_the_compare_cells_are_the_rules 逐格核对）
  expect(await column(page, 0)).toEqual(['$\\eta_0$', '$\\eta_0/m_w$', '$\\eta_0/m_w$']);
  expect(await column(page, 1)).toEqual(['$\\sigma_0^2/m_w$', '$\\sigma_0^2$', '$\\sigma_0^2$']);
  expect(await column(page, 2)).toEqual(['1', '$1/m_w$', '$1/m_w$']);
  expect(await column(page, 3)).toEqual(['1', '1', '$1/m_L$']);
  expect(await column(page, 4)).toEqual(['$\\lambda_0$', '$\\lambda_0 m_w$', '$\\lambda_0 m_w$']);
  await expect(fig.locator('.cmp__panel')).toHaveCount(0);
  await expect(fig.locator('.cmp__board')).toBeHidden();
  const cap = fig.locator('figcaption');
  for (const t of [
    '每一格是相对基准模型（宽',
    '是这一层在基准模型上的学习率、初始化方差和 weight decay',
    '底色突出的一列「隐藏层的 Adam 学习率」是标准参数化和 μP 的分别',
    '标准参数化和 μP 两行照 2203.03466 v2 的表 8，标准参数化是表里括号中的那一种',
    'CompleteP 一行照 2505.01618 v4 的表 1（pre-LN 的 Transformer、AdamW，',
    '学习率、初始化方差和乘子都和表 8 一样，它的标准参数化连初始化方差也不随宽度变。',
    '2203.03466 v2 的表 3 是 μP 等价的另一种写法，输出层不乘',
    '嵌入的初始化方差和学习率、输出层的学习率都不变。',
    '2505.01618 v4 表 1 还按宽度（CompleteP 在残差块里也按深度）缩 AdamW 的',
    '2203.03466 v2 的定义 4.1 把 attention 的 logit 换成',
    '「隐藏层的 weight decay」一列照 2505.01618 v4 表 1，μP 和 CompleteP 都乘上',
    '2203.03466 v2 附录 B.3 说 AdamW 的 weight decay 不随宽度变，本页读成每步的衰减',
    '和 2405.13698 v3 式 (15) 一样',
    '论文摘要里给的 mup 库（v1.0.0）给 torch 的 AdamW 把',
    '在 ResNet-18 上看到最优的学习率随宽度变了很多。',
    '从 40M 的代理迁到 6.7B 的 GPT-3，调参花了预训练的 7%。',
    '1.5B 不算嵌入的参数、每个参数 20 个 token 时，CompleteP 比 μP 的算力降低 11.8%（最优的宽深比）和 34.4%（179 层），这是按拟合的 loss 和算力的幂律算的。',
    '本页「手撕」一节的 rules 算前四列，测试核对了每一格。',
  ])
    await expect(cap, t).toContainText(t);
  for (const s of ['m_w = d/d_0', 'm_L = L/L_0', 'm_w = m_L = 1', '1/\\text{fan-in}^2', '\\alpha = 1', 'q^\\top k/d_k', '\\eta\\lambda']) await tex(cap, s);
  // 图注和表里不放 2026 年 6 月以后的论文
  await expect(fig).not.toContainText(/26(0[6-9]|1[0-2])\.\d{5}/);
  await expectFiguresFit(page);
});

test('the page has five questions without a 手撕 question, shows the optional solution, pins the numbers of its answers and keeps window papers in the answers', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#overview .stat__v')).toHaveText(['7%', '1/L', '34.4%']);
  const overview = page.locator('#overview');
  for (const t of [
    '从 13M 的代理迁到 350M 的模型、从 40M 的代理迁到 6.7B 的 GPT-3，后者调参只花了预训练的 7%',
    '2505.01618 在 2 到 128 层之间迁移了超参',
    '从 40M 的代理（宽 256）迁到 6.7B 的 GPT-3（宽 4096、32 个残差块），调参只花了预训练的 7%',
    '论文说它同时看模型和数据的大小（§6）',
    '它比 μP 的算力降低 11.8%（最优的宽深比）和 34.4%（179 层）',
    '610M、每个参数 20 个 token 时看到最优的比例在 batch 63 到 2016 个序列之间都约是 0.21',
    '落在 AdamW 通常的 0.2 到 0.4 里，就能直接用 AdamW 调好的学习率和 weight decay（2502.16982 v1 §2.2、§3.2）',
    '2411.15124 v5 的 SFT 是 8B 用',
  ])
    await expect(overview, t).toContainText(t);
  for (const s of ['1.084\\,(D/N)^{-0.527}', '\\eta_{\\text{opt}} = 0.3118\\,C^{-0.1250}', 'B_{\\text{opt}} = 0.2920\\,C^{0.3271}', 'm_L^{-\\alpha}', 'm_L^{\\alpha-1}', '1/\\sqrt L', '5\\times10^{-6}', '2\\times10^{-6}'])
    await tex(overview, s);
  await expect(overview).not.toContainText(/26(0[6-9]|1[0-2])\.\d{5}/);

  const drift = page.locator('#interview .qi[data-qid="hpxfer-drift"]');
  for (const t of [
    '（本页的读法）',
    '（示意，固定种子 0）',
    '走 3 步 Adam',
    '宽从 64 到 1024',
    '矩阵的输出（ReLU 之前）变化的均方根从 0.41 涨到 4.38，是 10.7 倍，每加宽一倍都变大',
    '五个宽度都在 0.41 到 0.44 之间',
    '10 层、宽 256（8 个 head、每个 32 维）',
    '约 13M 参数',
    '随机试 256 组超参',
    '从 Megatron 默认超参的 1.731 降到 1.683',
    '目标是它的 168 倍',
    '调参花了预训练的 7%，按附录 F.4 的式子算是 6.5%（本页算的）',
    '验证 loss 是 1.98，重新训的 6.7B 是 2.03',
    '两倍大的 13B',
    '达到一定的下限（例如 256、4、32、128、5000）',
    '1.2B 以内',
    '20% 到 30% 的等效 token 加速',
  ])
    await expect(drift, t).toContainText(t);
  for (const s of ['10^{-2}', '10^5', '10^6', '\\eta\\lVert x\\rVert_1', '1/\\text{fan-in}']) await tex(drift, s);

  const derive = page.locator('#interview .qi[data-qid="hpxfer-derive"]');
  for (const t of ['（本页的推导）', '（本页的读法）', '（本页的测试核对了，表 3 和表 8 的输出层走 5 步 Adam 逐位一样）', '引理 J.1', '（定义 4.1）', '附录 D.2', '同一张表把 Muon 的两种学习率规则称为有争议的，本页不引它给 Muon 的规则。'])
    await expect(derive, t).toContainText(t);
  for (const s of [
    '\\Delta W = -\\eta\\operatorname{sign}(gx^\\top)',
    '(\\Delta Wx)_i = -\\eta\\operatorname{sign}(g_i)\\lVert x\\rVert_1',
    'c = 1/m_w',
    'c^2\\sigma_0^2 = \\sigma_0^2/m_w^2',
    'c\\,\\eta_0 = \\eta_0/m_w',
    'q^\\top k/\\sqrt{d_k}',
    '1/d_{\\text{in}}',
  ])
    await tex(derive, s);

  const calc = page.locator('#interview .qi[data-qid="hpxfer-calc"]');
  for (const t of [
    '标准参数化下三层都用',
    '（本页算的，测试核对了）',
    '2505.01618 v4 的基准模型正是宽 256、2 层',
    '要乘上 16（2405.13698 v3 式 (15)',
    '就是代理的 16 倍',
    '从 63 到 2016 个序列，最优的比例都稳定在 0.21 左右',
    '262144 个 token',
    '比例 0.21 给出',
    '约 0.20（本页算的）',
    '每个参数 1 个 token 时是 1.084，20 个时 0.224，1000 个时 0.028（本页按拟合算的',
    '从约 1.0 降到 0.01',
    '不是比例固定时的 0.5（本页算的）',
    '1,800 次预训练',
    '总参数 12B、只激活 1/64 专家',
    '10T token',
    '总参数 155B、激活 17B',
  ])
    await expect(calc, t).toContainText(t);
  for (const s of [
    'm_w = 4096/256 = 16',
    '10^{-2}/16 = 6.25\\times10^{-4}',
    '1/256',
    'm_L = 32/2 = 16',
    '1.5625\\times10^{-4}',
    'D = 20\\times610\\text{M} = 1.22\\times10^{10}',
    '\\eta = 10^{-3}',
    '\\lambda \\approx 0.10',
    '2^{-0.527}',
    '2^{-1}\\cdot2^{0.527} = 2^{-0.473}\\approx 0.720',
    'R^2 = 0.95',
  ])
    await tex(calc, s);

  const cmp = page.locator('#interview .qi[data-qid="hpxfer-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  for (const t of [
    '在图上看。',
    '是基准的 1 倍',
    '隐藏层的 weight decay 是 1 倍、16 倍、16 倍（本页算的）',
    '只有残差分支一列看',
    '在 2 到 128 层之间迁移了超参（300M token、batch 128、',
    '发现 7',
    '附录 D.4',
    '本页把 B.3 读成每步的衰减不变',
    '11.8%（最优的宽深比，宽 1984、32 层）和 34.4%（宽 832、179 层）',
    '表 2 写的是 −19.6% 和 −23.7%',
    '宽深比低到 11.8 时仍离算力最优不到 1%，μP 只能低到 38.7',
  ])
    await expect(cmp, t).toContainText(t);
  for (const s of ['1/16', '\\lambda_0 = 0', '\\alpha = 0.5', '\\eta\\lambda']) await tex(cmp, s);
  // 「在图上看」读到的每一格（公式换回 $TeX$）
  const look = await cmp.locator('li', { hasText: '在图上看。' }).evaluate((li) => {
    const c = li.cloneNode(true) as HTMLElement;
    for (const k of c.querySelectorAll('.katex')) k.replaceWith('$' + (k.querySelector('annotation')?.textContent ?? '') + '$');
    return c.textContent?.replace(/\s+/g, ' ').trim();
  });
  expect(look).toContain('输出层的初始化方差是 $1/16$、1 倍、1 倍；输出层的乘子是 1、$1/16$、$1/16$；残差分支的乘子是 1、1、$1/16$；隐藏层的 weight decay 是 1 倍、16 倍、16 倍（本页算的）');

  const plan = page.locator('#interview .qi[data-qid="hpxfer-plan"]');
  for (const t of [
    '宽 256、4 层、batch 32、序列 128、5000 步这样的量级',
    '7B（30 层、宽 4096、序列 4096、2.0T token）',
    '（本页算的）',
    'AdamW 通常的 0.2 到 0.4 对齐',
    "adjust_lr_fn='match_rms_adamw'",
    '2.15.0 还多了一种 spectral_unclamped，2.12.0 没有',
    '线性衰减，warmup 占 3%，2 个 epoch，batch 128（表 11、§4.3）',
    '的 1/84',
    'Kaplan 和 Chinchilla 的结论不一致的原因之一',
    '1B 到 7B 的模型上',
    '实验里通常是 1 个',
    '见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。',
    '见「Scaling law：Kaplan、Chinchilla 与怎样拟合」那一页。',
    '细节见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。',
    '见「LoRA：低秩更新、α/r 与合并回去」那一页。',
    '见「灾难性遗忘：怎样测、为什么 SFT 忘得多、怎样缓解」那一页。',
    '见「RL scaling：ProRL 与 ScaleRL」那一页。',
  ])
    await expect(plan, t).toContainText(t);
  for (const s of [
    '\\eta_{\\text{opt}} = 0.3118\\,C^{-0.1250}',
    'B_{\\text{opt}} = 0.2920\\,C^{0.3271}',
    '10^{17}',
    '2\\times10^{19}',
    '10^{20}',
    'C \\approx 8.46\\times10^{22}',
    '4.2\\times10^{-4}',
    '9.2\\times10^6',
    '2304\\times4096 = 9437184',
    '0.2\\sqrt{\\max(d_{\\text{out}}, d_{\\text{in}})}',
    '\\sqrt{\\max(1, d_{\\text{out}}/d_{\\text{in}})}',
    '5\\times10^{-6}',
    '2\\times10^{-6}',
    '1/L',
  ])
    await tex(plan, s);

  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/optimization/mup_lr.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def depth_scaling(m_L, alpha):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前 depth_scaling 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(0);
  for (const t of ['return m_L ** -alpha, m_L ** (alpha - 1)', "r.update(residual=res, hidden_lr=r['hidden_lr'] * lr)", 'lam = B / (eta * ratio * D)', 'W[i] = W[i] - lrs[i] * step'])
    await expect(code).toContainText(t);
  for (const t of ['def adam_lrs', 'def timescale_ratio', 'def power_lines_ratio', 'def deepseek_optimum', 'def _check_pos', 'def _forward', 'def _num', 'def _js', 'def _check_int', 'def _check_param', 'def _check_alpha', 'def _rms', 'def _grads', 'def deepseek_flops_per_token', 'ADAM = (', 'WIDTHS = (']) await expect(code).not.toContainText(t);

  const prose = page.locator('.prose');
  await expect(prose.locator('mark')).toHaveCount(1);
  for (const t of [
    'AdamW 的时间尺度和它占训练的比例，见「AdamW 与 weight decay：解耦、时间尺度与平衡范数」那一页。',
    'Muon 把更新的均方根对齐到 AdamW、沿用它的超参，见「Muon 与 MuonClip：Newton–Schulz 正交化」那一页。',
    '学习率在训练中怎样变（warmup、衰减），见「学习率调度：warmup、余弦、WSD 与 schedule-free」那一页。',
    'batch 多大合适、换 batch 时学习率怎样跟，见「Batch 大小与梯度噪声尺度：临界 batch 与换 batch 的规则」那一页。',
    '把误差不超过最小值 0.25% 的超参都算作接近最优',
    '（倍数、学习率、batch、数据量都是正的有限数',
    '固定种子 0 下的二十个数',
    '标准参数化每次加宽都变大、μP 下最大的不到最小的 1.1 倍',
    '宽 32 到 512 时也是这样',
    '和模型的输出变化的均方根。',
    '走 1 步、3 步一样',
    '只用 numpy、math 和标准库的 numbers、decimal。',
  ])
    await expect(prose, t).toContainText(t);
  for (const s of [
    'h_{\\ell+1} = h_\\ell + L^{-\\alpha}F_\\ell(h_\\ell)',
    '\\lambda_{\\text{opt}} = \\frac{B}{\\eta D\\cdot 1.084\\,(D/N)^{-0.527}}',
    'D^{-0.473}',
    'M = 72\\,n_{\\text{layer}}d_{\\text{model}}^2 + 12\\,n_{\\text{layer}}d_{\\text{model}}l_{\\text{seq}}',
    '\\alpha \\ge 0.5',
    '\\alpha \\le 1',
    '\\beta_1 = 0.9',
    '\\beta_2 = 0.999',
    '\\epsilon = 10^{-8}',
    '3\\times10^{-3}',
    'm_w = 16',
    'm_L = 4',
  ])
    await tex(prose, s);
  for (const id of WINDOW) {
    await expect(prose, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('lr-schedules, batch-size-noise-scale, adamw-weight-decay and muon list it as related both ways and point here, scaling-laws, instruction-tuning and rl-scaling point here, and it is the ninth page of the module', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['adamw-weight-decay', 'muon', 'lr-schedules', 'batch-size-noise-scale']);
  const CASES = [
    ['optimization/adamw-weight-decay/', '.prose', true, `模型变宽、batch 或数据量变了时`, `μP 下 weight decay 该不该随宽度变，见${TITLE}。`],
    ['optimization/muon/', '.prose', true, '更新的均方根对齐 AdamW 以后，学习率和 weight decay 怎样从小模型迁到大模型', `，见${TITLE}。`],
    ['optimization/lr-schedules/', '.prose', true, '峰值学习率本身怎样随宽度、深度和 token 数迁移', `，见${TITLE}。`],
    ['optimization/batch-size-noise-scale/', '.prose', true, '模型变宽、变深时学习率怎样迁移', `，见${TITLE}。`],
    ['pretraining/scaling-laws/', '.prose', false, '最优学习率和 weight decay 怎样随规模迁移', `，见${TITLE}。`],
    ['sft-peft/instruction-tuning/', '.prose', false, 'SFT 的学习率为什么要另外搜、和预训练的差多少', `，见${TITLE}。`],
    ['alignment-rl/rl-scaling/', '#interview', false, '和超参迁移本身', `，见${TITLE}。`],
  ] as const;
  for (const [p, where, listed, head, tail] of CASES) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="optimization/hyperparameter-transfer/"]'), p).toHaveCount(listed ? 1 : 0);
    await expect(page.locator(where).filter({ hasText: head }).filter({ hasText: tail }), p).toHaveCount(1);
  }
  await page.goto('optimization/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual([
    'sgd-momentum-adam',
    'adamw-weight-decay',
    'lion-sign-descent',
    'muon',
    'shampoo-soap',
    'optimizer-memory',
    'lr-schedules',
    'batch-size-noise-scale',
    'hyperparameter-transfer',
  ]);
  // 没有手撕题，但正文有「手撕」一节，卡片也写「含手撕」
  await expect(page.locator('article[data-topic="hyperparameter-transfer"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「优化器与训练动态」卡片：9 个知识点、6 + 5 + 5 + 6 + 5 + 5 + 6 + 6 + 5 = 49 道题
  await page.goto('');
  await expect(page.locator('a[data-module="optimization"]')).toContainText('9 个知识点 · 49 题');
});
