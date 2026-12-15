import { expect, test } from '@playwright/test';
import { ALL_QUESTIONS, CLICKABLE_MODULES, moduleStats, tileText, topic, TOPICS, TYPE_COUNTS } from './content';

// 站点级的数字都从 src/content 里算（见 ./content.ts），增删知识点和题目不用改这里。
// 只有第一阶段的 5 个样例还有写死的结构要求：六节编号、一份带标注的手撕代码、原有的相关链接。
const PHASE1 = [
  { module: 'transformer', topic: 'attention-variants', related: ['position-encoding/rope/'] },
  { module: 'position-encoding', topic: 'rope', related: ['transformer/attention-variants/'] },
  { module: 'distributed', topic: 'zero-fsdp', related: ['alignment-rl/ppo-dpo-grpo/', 'coding/mlp-backprop/'] },
  { module: 'alignment-rl', topic: 'ppo-dpo-grpo', related: ['distributed/zero-fsdp/'] },
  { module: 'coding', topic: 'mlp-backprop', related: ['distributed/zero-fsdp/'] },
];

test('the home page links exactly the modules that have content, with their counts', async ({ page }) => {
  await page.goto('./');
  await expect(page.locator('a[data-module]')).toHaveCount(CLICKABLE_MODULES.length);
  for (const id of CLICKABLE_MODULES) await expect(page.locator(`a[data-module="${id}"]`)).toContainText(tileText(id));
});

test('the quiz bank holds every question in the content files, grouped by type', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.locator('[data-bank-count]')).toHaveText(String(ALL_QUESTIONS.length));
  await expect(page.locator('[data-bank-group]')).toHaveCount(TYPE_COUNTS.length);
  for (const [type, n] of TYPE_COUNTS) await expect(page.locator(`#bank-root .qi[data-type="${type}"]`)).toHaveCount(n);
});

test('every topic page shows its questions, arXiv papers, review badge and related links', async ({ page }) => {
  for (const t of TOPICS) {
    await page.goto(`${t.module}/${t.id}/`);
    await expect(page.locator('#interview .qi'), t.id).toHaveCount(t.questions.length);
    await expect(page.locator('#references a[href^="https://arxiv.org/abs/"]'), t.id).toHaveCount(t.arxivPapers);
    await expect(page.locator('.badge--warn'), t.id).toHaveCount(t.reviewed ? 0 : 1);
    if (!t.reviewed) await expect(page.locator('.badge--warn')).toHaveText('未审核');
    await expect(page.locator('#related a'), t.id).toHaveCount(t.related.length);
    for (const r of t.related) {
      const target = topic(r);
      await expect(page.locator(`#related a[href$="/${target.module}/${target.id}/"]`), `${t.id} → ${r}`).toHaveCount(1);
    }
  }
});

test('the five phase-1 samples keep the six numbered sections, one annotated solution and their links', async ({ page }) => {
  for (const s of PHASE1) {
    await page.goto(`${s.module}/${s.topic}/`);
    await expect(page.locator('h2[data-n]')).toHaveText(['直觉', '图示', '推导', '手撕', '面试追问', '论文']);
    await expect(page.locator('figure.ac')).toHaveCount(1);
    for (const r of s.related) await expect(page.locator(`#related a[href$="/${r}"]`), `${s.topic} → ${r}`).toHaveCount(1);
  }
});

test('the coding module lists its own topics first, then 手撕 from the other modules', async ({ page }) => {
  await page.goto('coding/');
  const own = TOPICS.filter((t) => t.module === 'coding');
  const others = TOPICS.filter((t) => t.module !== 'coding' && t.coding);
  expect(own.length + others.length).toBe(moduleStats('coding').topics);
  const first = page.locator('.cards').first();
  await expect(first.locator('article[data-topic]')).toHaveCount(own.length);
  for (const t of own) await expect(first.locator(`article[data-topic="${t.id}"]`)).toBeVisible();
  const section = page.locator('section', { has: page.getByRole('heading', { name: '其他模块中的手撕' }) });
  await expect(section.locator('article[data-topic]')).toHaveCount(others.length);
  for (const t of others) await expect(section.locator(`article[data-topic="${t.id}"]`)).toHaveCount(1);
});
