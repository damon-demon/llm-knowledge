import { expect, test } from '@playwright/test';
import { expectFiguresFit } from './viz-helpers';

const URL = 'sft-peft/sft-data-selection/';
const TITLE = '「SFT 数据：质量、数量与怎样挑」那一页';
/** 维度表第 i 列（不算行名）的五格 */
const column = (page: import('@playwright/test').Page, i: number) =>
  page.locator('figure.cmp tbody tr').evaluateAll((rs, j) => rs.map((r) => r.querySelectorAll('td')[j]?.textContent?.trim()), i);

test('the table compares five ways to pick SFT data on five dimensions, with no empty board', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('thead th')).toHaveText(['办法', '需要什么', '挑一次的成本', '偏向', '论文报告的比例', '已知的失败情形']);
  await expect(fig.locator('tbody th')).toHaveText(['随机', '强模型打分', 'IFD', 'LESS', '多样性采样']);
  await expect(fig.locator('.cmp__key')).toHaveCount(0);
  expect(await column(page, 0)).toEqual(['什么都不要', '打分的模型', '要训的模型', '目标样例、梯度', '嵌入']);
  expect(await column(page, 1)).toEqual(['几乎为零', '每条调一次', '每条两次前向', '每条 4 次反向', '每条一次嵌入']);
  expect(await column(page, 2)).toEqual(['和池子一样', '打分标准', '指令帮不上忙', '像目标样例', '离群、少见']);
  expect(await column(page, 3)).toEqual(['对照组', '9,229 条、6K 条', '5% 到 10%', '5%', '没有单独报告']);
  expect(await column(page, 4)).toEqual(['池子不平衡', '分数挤在几档', '大池子不如随机', '大池子算不动', '不看质量']);
  await expect(fig.locator('.cmp__panel')).toHaveCount(0);
  await expect(fig.locator('.cmp__board')).toBeHidden();
  await expect(fig.locator('figcaption')).toContainText('「9,229 条」是 AlpaGasus 从 Alpaca 的 52,002 条里留下的（2307.08701 §2.3）');
  await expect(fig.locator('figcaption')).toContainText('是 2503.01807 在 580 万条的池子上的结果。');
  await expectFiguresFit(page);
});

test('the page has five questions without a 手撕 question, shows the optional solution, and keeps window papers in the answers', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 1], ['对比', 1], ['计算', 1], ['开放', 2], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const cmp = page.locator('#interview .qi[data-qid="sftsel-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  await expect(cmp).toContainText('在图上看。');
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/sft-peft/sft_data_selection.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def bigram_counts(docs, vocab):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code).not.toContainText('def coverage_radius');
  await expect(page.locator('#interview .qi[data-qid="sftsel-ifd"] .answer__body')).toContainText('剩下的按 IFD 从大到小，挑 B。');
  const prose = page.locator('.prose');
  for (const t of [
    's1 的数据怎样配合解码时的预算强制，见「Thinking budget：预算控制与 budget forcing」那一页。',
    '预训练数据的去重和质量过滤，见「网页数据流水线：去重与质量过滤」那一页。',
    'RL 里按通过率挑题和排课程，见「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页。',
  ])
    await expect(prose).toContainText(t);
  for (const id of ['2609.33780', '2612.14277']) {
    await expect(prose, id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
  await expect(page.locator('#interview .qi[data-qid="sftsel-repeat"]')).toContainText('见「数据受限的 scaling：重复的 token 值多少」那一页。');
});

test('five pages point here, four list it as related both ways, and it is the third page of the module', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['instruction-tuning', 'sft-data-synthesis', 'thinking-budget', 'data-curation', 'difficulty-curriculum']);
  for (const [p, where, t, both] of [
    ['sft-peft/instruction-tuning/', '.prose', `SFT 的数据怎样挑、挑多少、训几遍，见${TITLE}。`, true],
    ['reasoning/thinking-budget/', '#interview .qi[data-qid="budget-forcing"]', `这 1,000 道怎样挑、只用一个标准时差多少，见${TITLE}。`, true],
    ['pretraining/data-curation/', '.prose', `SFT 数据的挑选（用强模型打分、按要训的模型自己的信号、按梯度相似度），见${TITLE}。`, true],
    ['rl-gym/difficulty-curriculum/', '.prose', `SFT 阶段怎样挑数据，见${TITLE}。`, true],
    ['pretraining/data-constrained-scaling/', '.prose', `长 CoT 的 SFT 里固定更新步数时，少量数据多训几遍可以好于更多数据训一遍，见${TITLE}。`, false],
  ] as const) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(t);
    await expect(page.locator('#related a[href$="sft-peft/sft-data-selection/"]'), p).toHaveCount(both ? 1 : 0);
  }
  await page.goto('sft-peft/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 3)).toEqual(['instruction-tuning', 'chat-template', 'sft-data-selection']);
  // 没有手撕题，但正文有「手撕」一节，卡片也写「含手撕」
  await expect(page.locator('article[data-topic="sft-data-selection"]')).toContainText('5 道面试题 · 含手撕');
});
