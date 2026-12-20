import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit } from './viz-helpers';

const URL = 'sft-peft/peft-variants/';
const TITLE = '「LoRA 的变体与其他 PEFT 做法」那一页';
/** 维度表第 i 列（不算行名）的七格 */
const column = (page: Page, i: number) =>
  page.locator('figure.cmp tbody tr').evaluateAll((rs, j) => rs.map((r) => r.querySelectorAll('td')[j]?.textContent?.trim()), i);

test('the table compares seven ways to fine-tune on five dimensions, merging is the key column, with no empty board', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('thead th')).toHaveText(['做法', '改哪里', '可训练参数占比', '能否合并', '初始化', '代表结果']);
  await expect(fig.locator('tbody th')).toHaveText(['LoRA', 'DoRA', 'VeRA', 'adapter', 'prefix tuning', 'prompt tuning', '(IA)³']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText('能否合并');
  await expect(fig.locator('tbody td.cmp__key')).toHaveCount(7);
  expect(await column(page, 0)).toEqual(['线性层加低秩更新', '拆成幅度和方向', '共享的随机矩阵', '层里串瓶颈 MLP', '每层加键和值', '输入前加向量', '缩放 K、V 和 FFN']);
  // 和 solutions/sft-peft/peft_variants.py 的 compare_counts、share 算出来的一样
  expect(await column(page, 1)).toEqual(['0.52%', '0.54%', '0.0022%', '0.42%', '0.0082%', '0.0051%', '0.0065%']);
  expect(await column(page, 2)).toEqual(['能', '能', '能', '不能', '不能', '不能', '单任务时能']);
  expect(await column(page, 3)).toEqual(['一个为 0、一个随机', '幅度取每行的范数', '一个向量为 0', '接近恒等', '随机', '随机或词的嵌入', '全是 1']);
  expect(await column(page, 4)).toEqual(['常和全量微调相当', '常识推理高 3.7', '接近 LoRA', 'GLUE 差 0.4', '表格到文本相当', '11B 才追上', 'RAFT 75.8%']);
  await expect(fig.locator('.cmp__panel')).toHaveCount(0);
  await expect(fig.locator('.cmp__board')).toBeHidden();
  const cap = fig.locator('figcaption');
  await expect(cap).toContainText('可训练参数占比按 Llama 3 8B 算（8,030,261,248 个参数，形状同「参数量与 FLOPs（6ND）」那一页）');
  await expect(cap).toContainText('78.4 对同样秩的 LoRA 的 74.7（2402.09353 v6 表 1，v1 是 78.1）');
  await expect(cap).toContainText('在 Llama-2-7B 的代码和数学上，常用的低秩设置下不如全量微调，持续预训练里每种配置都更差（2405.09673 v2）');
  await expectFiguresFit(page);
});

test('the page has five questions without a 手撕 question, shows the optional solution, and keeps window papers in the answers', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['对比', 1], ['计算', 1], ['开放', 1], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const cmp = page.locator('#interview .qi[data-qid="peftvar-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(cmp).toContainText('DoRA 多 1,376,256 个幅度，共 43,319,296（0.54%）');
  await expect(cmp).toContainText('在图上看。');
  await expect(page.locator('#interview .qi[data-qid="peftvar-rslora"] .answer__body')).toContainText('的 use_rslora=True 把缩放设成 lora_alpha / math.sqrt(r)。');
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/sft-peft/peft_variants.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def lora_scale(alpha, r, rank_stabilized=False):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(0);
  await expect(code).toContainText('self.m = nn.Parameter(base.weight.detach().norm(dim=1))');
  await expect(code).toContainText('norm = v.norm(dim=1, keepdim=True).detach()');
  for (const t of ['def compare_counts', 'def vera_params', 'def _check_count']) await expect(code).not.toContainText(t);
  const prose = page.locator('.prose');
  for (const t of [
    '最常用的是 LoRA（Low-Rank Adaptation），见「LoRA：低秩更新、α/r 与合并回去」那一页。',
    '把冻结的底座再量化成 4 bit，见「QLoRA：NF4、双重量化与微调的显存账」那一页。',
  ])
    await expect(prose).toContainText(t);
  const moe = page.locator('#interview .qi[data-qid="peftvar-moe"]');
  await expect(moe).toContainText('MoE 层本身见「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页。');
  await expect(moe).toContainText('见「MoE 负载均衡：辅助损失、z-loss 与 aux-loss-free」那一页「面试追问」一节里讲按 micro-batch 还是整个 batch 统计的那道题末尾讲后训练的追问。');
  for (const id of ['2606.31813', '2609.25655', '2610.32142']) {
    await expect(prose, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
  // PEFT 登记在缩写表里，详解就是本页，所以本页的弹出框没有「详解」链接
  await expect(page.locator('#gl-peft')).toHaveCount(1);
  await expect(page.locator('#gl-peft .gl-pop__link')).toHaveCount(0);
});

test('three pages point here, two list it as related both ways, and it is the seventh page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['lora', 'qlora']);
  for (const [p, where, t, both] of [
    ['sft-peft/lora/', '#interview .qi[data-qid="lora-vs-full"]', `（9 种一起比的只有 Qwen3-0.6B 的数学和 Gemma-3-1B 的常识推理）。这些变体各改了 LoRA 的哪一处，见${TITLE}。`, true],
    ['sft-peft/qlora/', '#interview .qi[data-qid="qlora-train"]', `用权重的主成分初始化、只量化残差的 QPiSSA，见${TITLE}「面试追问」一节里讲 LoRA+ 和 PiSSA 的那道题。`, true],
    ['architectures/moe-load-balancing/', '#interview .qi[data-qid="moe-lb-scope"]', `用硬分配强制同样的先验时效果大幅下降。MoE 上做 PEFT 要注意什么，见${TITLE}「面试追问」一节里讲 MoE 的那道题。`, false],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(t);
    await expect(page.locator('#related a[href$="sft-peft/peft-variants/"]'), p).toHaveCount(both ? 1 : 0);
  }
  // 别的页上 PEFT 的弹出框链到本页
  await expect(page.locator('#gl-peft .gl-pop__link')).toHaveAttribute('href', /\/sft-peft\/peft-variants\/$/);
  await page.goto('sft-peft/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['instruction-tuning', 'chat-template', 'sft-data-selection', 'sft-data-synthesis', 'lora', 'qlora', 'peft-variants']);
  // 没有手撕题，但正文有「手撕」一节，卡片也写「含手撕」
  await expect(page.locator('article[data-topic="peft-variants"]')).toContainText('5 道面试题 · 含手撕');
  await page.goto('');
  await expect(page.locator('a[data-module="sft-peft"]')).toContainText('7 个知识点 · 38 题');
});
