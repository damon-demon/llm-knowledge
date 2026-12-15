import { expect, test } from '@playwright/test';
import { ALL_QUESTIONS, CLICKABLE_MODULES, moduleStats, tileText, topic, TOPICS, TYPE_COUNTS } from './content';

// 站点级的数字都从 src/content 里算（见 ./content.ts），增删知识点和题目不用改这里。
// 每个知识点一个 test：哪一页出错，报告里直接是那一页的名字。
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

// 知识点页上 h2[data-n] 的固定顺序：正文四节（图示、手撕可以没有），然后是面试追问和论文
const BODY_SECTIONS = ['直觉', '图示', '推导', '手撕'];
const BODY_REQUIRED = ['直觉', '推导'];
const SECTION_ORDER = [...BODY_SECTIONS, '面试追问', '论文'];

for (const t of TOPICS) {
  test(`${t.module}/${t.id}: questions, arXiv papers, review badge, related links and section order`, async ({ page }) => {
    await page.goto(`${t.module}/${t.id}/`);
    await expect(page.locator('#interview .qi')).toHaveCount(t.questions.length);
    await expect(page.locator('#references a[href^="https://arxiv.org/abs/"]')).toHaveCount(t.arxivPapers);
    await expect(page.locator('.badge--warn')).toHaveCount(t.reviewed ? 0 : 1);
    if (!t.reviewed) await expect(page.locator('.badge--warn')).toHaveText('未审核');
    await expect(page.locator('#related a')).toHaveCount(t.related.length);
    for (const r of t.related) {
      const target = topic(r);
      await expect(page.locator(`#related a[href$="/${target.module}/${target.id}/"]`), `→ ${r}`).toHaveCount(1);
      // 相关链接是双向的：A 列了 B，B 也要列 A
      expect(target.related, `${r} 的 related 里没有 ${t.id}`).toContain(t.id);
    }

    for (const s of t.sections) expect(BODY_SECTIONS, `正文里多了一节「${s}」`).toContain(s);
    for (const s of BODY_REQUIRED) expect(t.sections, `正文里缺「${s}」一节`).toContain(s);
    const present = [...t.sections, '面试追问', ...(t.papers > 0 ? ['论文'] : [])];
    await expect(page.locator('h2[data-n]')).toHaveText(SECTION_ORDER.filter((s) => present.includes(s)));
  });
}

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
