import { expect, test } from '@playwright/test';

// Plan 3 结束时的 5 个样例知识点；改了题目数量要同步改这里
const SAMPLES = [
  { module: 'transformer', topic: 'attention-variants', tile: '1 个知识点 · 5 题', papers: 4 },
  { module: 'position-encoding', topic: 'rope', tile: '1 个知识点 · 7 题', papers: 8 },
  { module: 'distributed', topic: 'zero-fsdp', tile: '1 个知识点 · 6 题', papers: 9 },
  { module: 'alignment-rl', topic: 'ppo-dpo-grpo', tile: '1 个知识点 · 7 题', papers: 12 },
  // coding 模块：自己的 mlp-backprop（6 题）+ 其他 4 个知识点里的手撕题（各 1 道）
  { module: 'coding', topic: 'mlp-backprop', tile: '5 个知识点 · 10 题', papers: 6 },
];

test('exactly the five sample modules are clickable', async ({ page }) => {
  await page.goto('./');
  await expect(page.locator('a[data-module]')).toHaveCount(SAMPLES.length);
  for (const s of SAMPLES) await expect(page.locator(`a[data-module="${s.module}"]`)).toContainText(s.tile);
});

test('the quiz bank holds all 31 questions in five type groups', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.locator('[data-bank-count]')).toHaveText('31');
  await expect(page.locator('[data-bank-group]')).toHaveCount(5);
  const perType: [string, number][] = [
    ['概念', 11],
    ['对比', 5],
    ['计算', 7],
    ['开放', 3],
    ['手撕', 5],
  ];
  for (const [type, n] of perType) await expect(page.locator(`#bank-root .qi[data-type="${type}"]`)).toHaveCount(n);
});

test('every sample topic has the six numbered sections, an annotated solution and arXiv papers', async ({ page }) => {
  for (const s of SAMPLES) {
    await page.goto(`${s.module}/${s.topic}/`);
    await expect(page.locator('h2[data-n]')).toHaveText(['直觉', '图示', '推导', '手撕', '面试追问', '论文']);
    await expect(page.locator('figure.ac')).toHaveCount(1);
    await expect(page.locator('.badge--warn')).toHaveText('未审核');
    await expect(page.locator('#references a[href^="https://arxiv.org/abs/"]')).toHaveCount(s.papers);
  }
});

test('the coding module lists its own topic first, then 手撕 from the other modules', async ({ page }) => {
  await page.goto('coding/');
  await expect(page.locator('.cards').first().locator('article[data-topic]')).toHaveCount(1);
  await expect(page.locator('.cards').first().locator('article[data-topic="mlp-backprop"]')).toBeVisible();
  const others = page.locator('section', { has: page.getByRole('heading', { name: '其他模块中的手撕' }) });
  await expect(others.locator('article[data-topic]')).toHaveCount(4);
});

test('related topics link the samples together', async ({ page }) => {
  const links: [string, string[]][] = [
    ['transformer/attention-variants/', ['position-encoding/rope/']],
    ['position-encoding/rope/', ['transformer/attention-variants/']],
    ['distributed/zero-fsdp/', ['alignment-rl/ppo-dpo-grpo/', 'coding/mlp-backprop/']],
    ['alignment-rl/ppo-dpo-grpo/', ['distributed/zero-fsdp/']],
    ['coding/mlp-backprop/', ['distributed/zero-fsdp/']],
  ];
  for (const [from, to] of links) {
    await page.goto(from);
    await expect(page.locator('#related a')).toHaveCount(to.length);
    for (const t of to) await expect(page.locator(`#related a[href$="/${t}"]`)).toHaveCount(1);
  }
});
