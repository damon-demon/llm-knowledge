import { expect, test } from '@playwright/test';
import { expectFiguresFit } from './viz-helpers';

const URL = 'sft-peft/instruction-tuning/';
const TITLE = '「指令微调：SFT 在学什么」那一页';
/** 维度表第 i 列（不算行名）的三格 */
const column = (page: import('@playwright/test').Page, i: number) =>
  page.locator('figure.cmp tbody tr').evaluateAll((rs, j) => rs.map((r) => r.querySelectorAll('td')[j]?.textContent?.trim()), i);

test('the table compares pretraining, multi-task instruction tuning and chat SFT on five dimensions, with the loss tokens as the key column and no empty board', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('thead th')).toHaveText(['做法', '数据和规模', '输入的格式', '算损失的 token', '学到什么', '评测']);
  await expect(fig.locator('tbody th')).toHaveText(['预训练', '多任务指令微调', '对话式 SFT']);
  await expect(fig.locator('thead th.cmp__key')).toHaveText(['算损失的 token']);
  await expect(fig.locator('tbody td.cmp__key')).toHaveCount(3);
  expect(await column(page, 0)).toEqual(['原始文本，万亿 token', '62 个数据集改写', '千到百万条回答']);
  expect(await column(page, 1)).toEqual(['纯文本', '指令模板', '多轮对话模板']);
  expect(await column(page, 2)).toEqual(['全部', '目标那一段', '助手的回答']);
  expect(await column(page, 3)).toEqual(['知识和语言', '照指令做新任务', '格式和风格']);
  expect(await column(page, 4)).toEqual(['困惑度、少样本', '留出的任务类型', '人或模型的偏好']);
  // 没有面板、也没有图例：上面的点阵框不画，维度表下面直接是图注
  await expect(fig.locator('.cmp__panel')).toHaveCount(0);
  await expect(fig.locator('.cmp__board')).toBeHidden();
  await expect(fig.locator('.cmp__table')).toBeVisible();
  await expect(fig.locator('figcaption')).toContainText('2.49T 个 token（2109.01652 v5 §2.4）');
  await expect(fig.locator('figcaption')).toContainText('到 Tulu 3 约 94 万个 prompt（2411.15124 v5 表 7）');
  await expectFiguresFit(page);
});

test('the page has five questions without a 手撕, the comparison question opens on the figure, and window papers stay out of the text', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导']);
  await expect(page.locator('figure.ac')).toHaveCount(0);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 3], ['对比', 1], ['开放', 1], ['计算', 0], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const cmp = page.locator('#interview .qi[data-qid="ift-compare"]');
  await expect(cmp).toContainText('对照本页「图示」一节，');
  await expect(cmp).toContainText('在图上看。');
  // 正文的指针在 .prose 里找（.article 也包含面试题）
  const prose = page.locator('.prose');
  for (const t of [
    'SFT 作为 RLHF 的第一步、后面两步怎样做，见「RLHF 流程、RLAIF 与 Constitutional AI」那一页。',
    '只在对的回答上做 SFT 和策略梯度是什么关系，见「策略梯度定理与 REINFORCE」那一页。',
    '指令和问答格式的数据混进预训练的最后阶段，见「Mid-training 与退火：最后阶段喂什么数据」那一页。',
    '所以是 offline 的（「on-policy、off-policy 与 offline RL」那一页）。',
  ])
    await expect(prose).toContainText(t);
  // 2026 年 6 月以后的论文只在答案里
  for (const id of ['2608.26661', '2611.14912', '2611.38365']) {
    await expect(prose, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
  await expect(page.locator('#interview .qi[data-qid="ift-sft-vs-rl"]')).toContainText('（「R1 式 RL：推理模型是怎么训出来的」那一页）');
});

test('four pages point here, mid-training-annealing lists it as related both ways, the glossary sends SFT here, and it opens the sft-peft module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['chat-template', 'sft-data-selection', 'sft-data-synthesis', 'catastrophic-forgetting', 'mid-training-annealing']);
  await expect(page.locator('#gl-sft .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  for (const [p, where, text] of [
    ['pretraining/mid-training-annealing/', '#interview .qi[data-qid="midtrain-what"]', `SFT 的目标和数据见${TITLE}。`],
    ['rl-basics/on-off-policy/', '#interview .qi[data-qid="onoff-offline"]', `SFT 的数据和目标见${TITLE}。`],
    ['rl-basics/policy-gradient/', '.prose', `SFT 本身在学什么，见${TITLE}。`],
    ['alignment-rl/rlhf-rlaif/', '#interview .qi[data-qid="rlhf-stages"]', `SFT 学到什么、数据还能从哪来，见${TITLE}。`],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(text);
  }
  // 还在 rlhf-rlaif：缩写表里 SFT 的说明改了，弹出框有「详解」链接
  await expect(page.locator('#gl-sft .gl-pop__desc')).toHaveText('在人写或模型生成的「指令 → 回答」数据上继续用下一个 token 的交叉熵训练；RLHF 一般从 SFT 模型出发。');
  await expect(page.locator('#gl-sft .gl-pop__link')).toHaveAttribute('href', /\/sft-peft\/instruction-tuning\/$/);
  await page.goto('pretraining/mid-training-annealing/');
  await expect(page.locator('#related a[href$="sft-peft/instruction-tuning/"]')).toHaveCount(1);
  await page.goto('sft-peft/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids[0]).toBe('instruction-tuning');
  await expect(page.locator('article[data-topic="instruction-tuning"]')).toContainText('5 道面试题');
  await expect(page.locator('article[data-topic="instruction-tuning"]')).not.toContainText('含手撕');
  await page.goto('./');
  await expect(page.locator('a[data-module="sft-peft"]')).toHaveAttribute('href', /sft-peft\/$/);
});
