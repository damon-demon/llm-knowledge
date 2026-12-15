# 阅读节奏改版 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让详解页 / 题库页的章节明显分开（大编号 + 分隔线 + 留白、速览 TL;DR 框），并在阅读模式下把长答案截断为 3 行、可展开。

**Architecture:** 章节样式纯 CSS：rehype 插件和页面给标题加 `data-n` / `data-key`，`global.css` 用属性选择器排版。答案截断由一个纯函数（`src/lib/clamp.ts`，可单测）+ 一个浏览器脚本（`src/components/content/clamp.ts`，ResizeObserver 按实际高度判断）实现，CSS 只在 `html[data-mode='read']` 下生效，所以自测模式与无 JS 时都显示全文。

**Tech Stack:** Astro 7.5.1、TypeScript、Vitest 4、Playwright（desktop 1280×800 + mobile 390×844）。

**Spec:** `docs/superpowers/specs/2026-12-14-reading-rhythm-design.md`

## Global Constraints

- 本地开发/预览服务器只监听 localhost：不得使用 `--host`，不得在配置里设置 `server.host`。
- `src/lib/*.ts` 之间只用相对路径导入（保证 Vitest 可直接运行）；`.astro` 文件和组件脚本用 `@/` 别名（`@/*` → `src/*`）。
- 只用现有 CSS 变量（`--border`、`--accent`、`--text-2`、`--surface-2` 等），不新增硬编码颜色；深色模式靠变量自动适配。
- 等宽字体（`var(--font-mono)`）用于编号与英文小标签。不加载 Web 字体。
- 浏览器持久化只允许 `llmk:mode`、`llmk:theme` 两个键；截断 / 展开状态不持久化。
- 标题保留现有 `data-label` 属性（现有测试依赖），heading id 与目录不变。
- 阅读模式下答案的 `<details>` 仍为 `open`；截断只是视觉效果。没有 JS 时显示全文。
- 不改 `package.json` / `package-lock.json`（不新增依赖）。
- **本机运行 E2E 的方式**：4321 端口被无关程序占用（不得触碰），且 agent 环境变量会让 `astro preview` 进入后台模式。一律用：`npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e [-- <files>]`；跑完确认 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 为空。

## File Structure

- Modify `src/lib/rehype-section-labels.ts` — 标准章节 h2 额外输出 `data-n`、`data-key`。
- Modify `src/styles/global.css` — 用 `h2[data-key]` / `h2[data-n]` 替换旧的 `h2[data-label]` 样式。
- Modify `src/pages/[module]/[topic].astro` — 速览改为 TL;DR 框；面试追问 / 论文标题加 `data-n`、`data-key`。
- Modify `src/pages/quiz/index.astro` — 题型分组标题加 `data-key`。
- Create `src/lib/clamp.ts` — `shouldClamp`、`lineHeightPx` 纯函数。
- Create `src/components/content/clamp.ts` — `initClamp()` 浏览器脚本。
- Modify `src/components/content/QuestionItem.astro` — 展开按钮、截断样式、加载脚本。
- Modify `src/components/quiz/random.ts` — 随机模式克隆题目时去掉截断状态与按钮。
- Tests: `tests/unit/sections.test.ts`（改）、`tests/unit/clamp.test.ts`（新）、`tests/e2e/topic.spec.ts`（加用例）、`tests/e2e/quiz-bank.spec.ts`（加用例）、`tests/e2e/clamp.spec.ts`（新）。

---

### Task 1: 章节标题与 TL;DR 速览框

**Files:**
- Modify: `src/lib/rehype-section-labels.ts`
- Modify: `src/styles/global.css`（第 29–30 行的两条 `h2[data-label]` 规则）
- Modify: `src/pages/[module]/[topic].astro`（速览 section、面试追问 h2、论文 h2、`<style>`）
- Modify: `src/pages/quiz/index.astro`（frontmatter 导入、题型分组 h2）
- Test: `tests/unit/sections.test.ts`、`tests/e2e/topic.spec.ts`、`tests/e2e/quiz-bank.spec.ts`

**Interfaces:**
- Consumes: `findSection(title): SectionDef | undefined`、`formatLabel(s: SectionDef): string`、`SectionDef { title; key; n }`、`OVERVIEW` / `INTERVIEW` / `REFERENCES`（`src/lib/sections.ts`）；`TYPE_KEYS: Record<QuestionType, string>`（`src/lib/types.ts`）
- Produces: DOM 约定——标准章节 `h2[data-label][data-n][data-key]`；题库分组 `[data-bank-group] h2[data-key]`；速览 `section#overview.tldr`，其标题 `h2.tldr__title`

- [ ] **Step 1: 改单元测试（先失败）**

在 `tests/unit/sections.test.ts` 中，把
```ts
    expect(html).toContain('<h2 data-label="01 // intuition">直觉</h2>');
```
改为
```ts
    expect(html).toContain('<h2 data-label="01 // intuition" data-n="01" data-key="intuition">直觉</h2>');
```

- [ ] **Step 2: 加 E2E 用例（先失败）**

在 `tests/e2e/topic.spec.ts` 末尾追加：
```ts
test('section headings show a big number, a key label and a divider', async ({ page }) => {
  await page.goto(URL);
  const h = page.locator('h2[data-n="01"]');
  await expect(h).toHaveAttribute('data-key', 'intuition');
  const s = await h.evaluate((el) => ({
    before: getComputedStyle(el, '::before').content,
    after: getComputedStyle(el, '::after').content,
    border: getComputedStyle(el).borderTopWidth,
  }));
  expect(s.before).toBe('"01"');
  expect(s.after).toBe('"intuition"');
  expect(s.border).toBe('1px');
  await expect(page.locator('#interview h2')).toHaveAttribute('data-n', '05');
  await expect(page.locator('#references h2')).toHaveAttribute('data-n', '06');
});

test('overview is a TL;DR box', async ({ page }) => {
  await page.goto(URL);
  const box = page.locator('section#overview.tldr');
  await expect(box).toBeVisible();
  await expect(box.locator('h2.tldr__title')).toContainText('TL;DR');
  await expect(box.locator('h2.tldr__title')).toContainText('速览');
  expect(await box.evaluate((el) => getComputedStyle(el).borderTopWidth)).toBe('1px');
});
```

在 `tests/e2e/quiz-bank.spec.ts` 末尾追加：
```ts
test('bank group headings carry an English key label', async ({ page }) => {
  await page.goto('quiz/');
  const h = page.locator('[data-bank-group] h2').first();
  await expect(h).toHaveAttribute('data-key', 'concept');
  expect(await h.evaluate((el) => getComputedStyle(el).borderTopWidth)).toBe('1px');
});
```

- [ ] **Step 3: 运行，确认失败**

Run: `npm test -- tests/unit/sections.test.ts`
Expected: FAIL（输出里没有 `data-n`）。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e -- tests/e2e/topic.spec.ts tests/e2e/quiz-bank.spec.ts`
Expected: 新增的 3 个用例 FAIL（desktop、mobile 各一次），其余 PASS。

- [ ] **Step 4: 实现 rehype 插件**

`src/lib/rehype-section-labels.ts` 整体替换为：
```ts
import { visit } from 'unist-util-visit';
import type { Element, ElementContent, Root } from 'hast';
import { findSection, formatLabel } from './sections';

function textOf(node: Element | ElementContent): string {
  if (node.type === 'text') return node.value;
  if (node.type === 'element') return node.children.map(textOf).join('');
  return '';
}

/**
 * 给标准章节的 h2 加 data-label / data-n / data-key（样式里用 ::before 显示编号、::after 显示英文标签），
 * 不改动标题文字，因此不影响 heading id 和目录。
 */
export function rehypeSectionLabels() {
  return (tree: Root) => {
    visit(tree, 'element', (node: Element) => {
      if (node.tagName !== 'h2') return;
      const s = findSection(textOf(node));
      if (s) node.properties = { ...node.properties, dataLabel: formatLabel(s), dataN: s.n, dataKey: s.key };
    });
  };
}
```

- [ ] **Step 5: 实现标题样式**

在 `src/styles/global.css` 中，删除这两行：
```css
h2[data-label] { font-size: 1.2rem; margin: 2.4rem 0 0.8rem; scroll-margin-top: 72px; }
h2[data-label]::before { content: attr(data-label); display: block; font-family: var(--font-mono); font-size: 0.68rem; font-weight: 500; letter-spacing: 0.12em; text-transform: uppercase; color: var(--accent); margin-bottom: 2px; }
```
在原位置写入：
```css
/* 章节标题：上分隔线 + 大留白 + 英文小标签；带 data-n 的再加左侧大号编号 */
h2[data-key] { font-size: 1.5rem; line-height: 1.25; margin: 3.5rem 0 1rem; padding-top: 1.4rem; border-top: 1px solid var(--border); scroll-margin-top: 72px; }
h2[data-key]::after { content: attr(data-key); display: block; font-family: var(--font-mono); font-size: 0.68rem; font-weight: 500; letter-spacing: 0.14em; text-transform: uppercase; color: var(--text-2); margin-top: 4px; }
h2[data-n] { display: grid; grid-template-columns: auto minmax(0, 1fr); column-gap: 14px; align-items: end; }
h2[data-n]::before { content: attr(data-n); grid-column: 1; grid-row: 1; font-family: var(--font-mono); font-size: 2.1rem; font-weight: 700; line-height: 1; color: var(--accent); }
h2[data-n]::after { grid-column: 2; }
@media (max-width: 600px) {
  h2[data-key] { font-size: 1.3rem; margin-top: 2.5rem; padding-top: 1.1rem; }
  h2[data-n]::before { font-size: 1.7rem; }
}
```

- [ ] **Step 6: 详解页：TL;DR 框与固定章节标题**

在 `src/pages/[module]/[topic].astro` 中：

把
```astro
      <section id={OVERVIEW.key}>
        <h2 data-label={formatLabel(OVERVIEW)}>{OVERVIEW.title}</h2>
```
改为
```astro
      <section id={OVERVIEW.key} class="tldr">
        <h2 class="tldr__title"><span class="tldr__tag mono">TL;DR</span>{OVERVIEW.title}</h2>
```

把
```astro
        <h2 data-label={formatLabel(INTERVIEW)}>{INTERVIEW.title}</h2>
```
改为
```astro
        <h2 data-label={formatLabel(INTERVIEW)} data-n={INTERVIEW.n} data-key={INTERVIEW.key}>{INTERVIEW.title}</h2>
```

把
```astro
            <h2 data-label={formatLabel(REFERENCES)}>{REFERENCES.title}</h2>
```
改为
```astro
            <h2 data-label={formatLabel(REFERENCES)} data-n={REFERENCES.n} data-key={REFERENCES.key}>{REFERENCES.title}</h2>
```

在同一文件 `<style>` 中，`.keypoints { padding-left: 1.2em; }` 这一行之后插入：
```css
  .tldr { background: var(--surface-2); border: 1px solid var(--border); border-radius: var(--radius); padding: 14px 18px 8px; margin: 1rem 0 0.5rem; }
  .tldr__title { display: flex; align-items: baseline; gap: 10px; font-size: 1rem; margin: 0 0 6px; }
  .tldr__tag { font-size: 0.7rem; font-weight: 600; letter-spacing: 0.14em; color: var(--accent); }
  .tldr .lead { color: var(--text); margin-bottom: 0.4rem; }
  .tldr .keypoints { margin: 0.4rem 0 0.4rem; }
```

- [ ] **Step 7: 题库页分组标题**

在 `src/pages/quiz/index.astro` 的 frontmatter 中，`import { flattenQuestions, groupByType } from '@/lib/quiz';` 之后加一行：
```ts
import { TYPE_KEYS } from '@/lib/types';
```

把
```astro
          <h2 class="group__title">{g.type}</h2>
```
改为
```astro
          <h2 data-key={TYPE_KEYS[g.type]}>{g.type}</h2>
```

- [ ] **Step 8: 运行，确认通过**

Run: `npm test`
Expected: 全部 PASS。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部 passed（含 1 个 skipped：mobile 的 header 搜索用例）。跑完确认 4399 端口无监听。

- [ ] **Step 9: Commit**

```bash
git add src tests
git commit -m "feat: numbered section headings with dividers and a TL;DR overview box"
```

---

### Task 2: 阅读模式下答案只露前 3 行

**Files:**
- Create: `src/lib/clamp.ts`、`src/components/content/clamp.ts`
- Modify: `src/components/content/QuestionItem.astro`、`src/components/quiz/random.ts`（`show()` 函数）
- Test: `tests/unit/clamp.test.ts`（新）、`tests/e2e/clamp.spec.ts`（新）

**Interfaces:**
- Consumes: `QuestionItem` 的 DOM：`.qi[data-qid]` > `details.qi__answer[data-reveal]` > `.answer`；`html[data-mode='read'|'test']`（`src/components/layout/reveal.ts` 设置）；随机模式 `show(el)` 克隆 `.qi` 到 `[data-rand-slot]`
- Produces:
  - `shouldClamp(contentHeight: number, lineHeight: number, lines?: number): boolean`
  - `lineHeightPx(lineHeight: string, fontSize: string, fallback?: number): number`
  - `initClamp(root?: ParentNode): void`
  - DOM 约定：`.qi[data-clamp="on"]` = 已判定需要截断；`.qi[data-expanded="true"]` = 已展开；按钮 `button.qi__more[data-more]`（未截断时 `hidden`）

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/clamp.test.ts`:
```ts
import { describe, expect, it } from 'vitest';
import { lineHeightPx, shouldClamp } from '../../src/lib/clamp';

describe('shouldClamp', () => {
  it('clamps only when content is taller than lines + 1', () => {
    expect(shouldClamp(100, 20)).toBe(true); // 5 行
    expect(shouldClamp(80, 20)).toBe(false); // 正好 4 行：展开后只多一行，不截断
    expect(shouldClamp(60, 20)).toBe(false); // 3 行
  });
  it('respects a custom line count', () => {
    expect(shouldClamp(70, 20, 2)).toBe(true);
    expect(shouldClamp(60, 20, 2)).toBe(false);
  });
  it('never clamps on missing or invalid measurements', () => {
    expect(shouldClamp(0, 20)).toBe(false);
    expect(shouldClamp(100, 0)).toBe(false);
    expect(shouldClamp(Number.NaN, 20)).toBe(false);
  });
});

describe('lineHeightPx', () => {
  it('uses a resolved px line-height directly', () => {
    expect(lineHeightPx('25.5px', '15px')).toBe(25.5);
  });
  it('multiplies a unitless line-height by the font size', () => {
    expect(lineHeightPx('1.5', '16px')).toBe(24);
  });
  it('falls back for "normal"', () => {
    expect(lineHeightPx('normal', '10px')).toBe(17);
    expect(lineHeightPx('normal', '10px', 2)).toBe(20);
  });
});
```

- [ ] **Step 2: 运行，确认失败**

Run: `npm test -- tests/unit/clamp.test.ts`
Expected: FAIL，无法解析 `../../src/lib/clamp`。

- [ ] **Step 3: 实现纯函数**

`src/lib/clamp.ts`:
```ts
/** 内容高度超过 lines + 1 行才截断，避免"展开"后只多出一行。测量无效（0 / NaN）时不截断。 */
export function shouldClamp(contentHeight: number, lineHeight: number, lines = 3): boolean {
  if (!(contentHeight > 0) || !(lineHeight > 0)) return false;
  return contentHeight > lineHeight * (lines + 1);
}

/** 把 getComputedStyle 的 line-height 换算成像素："25.5px" 直接用；"1.5" 乘字号；"normal" 用 fallback 倍数。 */
export function lineHeightPx(lineHeight: string, fontSize: string, fallback = 1.7): number {
  const lh = parseFloat(lineHeight);
  if (lineHeight.trim().endsWith('px') && lh > 0) return lh;
  const fs = parseFloat(fontSize);
  return (lh > 0 ? lh : fallback) * fs;
}
```

- [ ] **Step 4: 运行，确认通过**

Run: `npm test -- tests/unit/clamp.test.ts`
Expected: PASS。

- [ ] **Step 5: 写失败的 E2E 测试**

`tests/e2e/clamp.spec.ts`:
```ts
import { expect, test, type Locator } from '@playwright/test';

const URL = 'transformer/attention-variants/';
// 这道题的答案含一段代码和两段文字，在桌面和手机宽度下都明显超过 4 行
const LONG = '#interview .qi[data-qid="attn-variants-gqa-expand"]';

const overflow = (answer: Locator) => answer.evaluate((el) => el.scrollHeight - el.clientHeight);

test('long answers are clamped in read mode and toggle on click', async ({ page }) => {
  await page.goto(URL);
  const qi = page.locator(LONG);
  await expect(qi).toHaveAttribute('data-clamp', 'on');
  const more = qi.locator('[data-more]');
  await expect(more).toBeVisible();
  await expect(more).toHaveText('展开全文 ↓');
  expect(await overflow(qi.locator('.answer'))).toBeGreaterThan(10);

  await more.click();
  await expect(qi).toHaveAttribute('data-expanded', 'true');
  await expect(more).toHaveText('收起 ↑');
  expect(await overflow(qi.locator('.answer'))).toBeLessThanOrEqual(1);

  await more.click();
  await expect(qi).not.toHaveAttribute('data-expanded', 'true');
  await expect(more).toHaveText('展开全文 ↓');
});

test('the expand button is visible exactly on clamped answers', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator(LONG)).toHaveAttribute('data-clamp', 'on');
  const rows = await page.locator('#interview .qi').evaluateAll((els) =>
    els.map((el) => ({
      clamped: el.getAttribute('data-clamp') === 'on',
      button: !(el.querySelector('[data-more]') as HTMLElement).hidden,
    })),
  );
  expect(rows).toHaveLength(5);
  for (const r of rows) expect(r.button).toBe(r.clamped);
});

test('test mode reveals the full answer without a button', async ({ page }) => {
  await page.goto(URL);
  await page.getByRole('button', { name: '自测' }).click();
  const qi = page.locator(LONG);
  await qi.locator('summary').click();
  await expect(qi.locator('.answer')).toBeVisible();
  await expect(qi.locator('[data-more]')).toBeHidden();
  expect(await overflow(qi.locator('.answer'))).toBeLessThanOrEqual(1);
});

test('random mode reveals the full answer without a button', async ({ page }) => {
  await page.goto('quiz/#random');
  await page.getByLabel('手撕', { exact: true }).check();
  await page.getByRole('button', { name: '开始', exact: true }).click();
  await page.locator('[data-rand-reveal]').click();
  const slot = page.locator('[data-rand-slot]');
  await expect(slot.locator('.answer')).toBeVisible();
  await expect(slot.locator('[data-more]')).toHaveCount(0);
  await expect(slot.locator('.qi')).not.toHaveAttribute('data-clamp', 'on');
  expect(await overflow(slot.locator('.answer'))).toBeLessThanOrEqual(1);
});
```

- [ ] **Step 6: 运行，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e -- tests/e2e/clamp.spec.ts`
Expected: 前 3 个用例 FAIL（没有 `data-clamp` / `[data-more]`）；第 4 个可能已 PASS（随机模式当前就是全文）——这是预期的回归保护。

- [ ] **Step 7: 实现浏览器脚本**

`src/components/content/clamp.ts`:
```ts
import { lineHeightPx, shouldClamp } from '../../lib/clamp';

const MORE = '展开全文 ↓';
const LESS = '收起 ↑';

/** 按答案的实际渲染高度决定是否截断；不可见（details 折叠、面板隐藏）时不判断，等它可见后 ResizeObserver 会再触发。 */
function evaluate(answer: HTMLElement): void {
  const qi = answer.closest<HTMLElement>('.qi');
  const btn = qi?.querySelector<HTMLButtonElement>('[data-more]');
  if (!qi || !btn) return;
  if (answer.getClientRects().length === 0) return;
  const cs = getComputedStyle(answer);
  const on = shouldClamp(answer.scrollHeight, lineHeightPx(cs.lineHeight, cs.fontSize));
  if (on) {
    qi.dataset.clamp = 'on';
  } else {
    delete qi.dataset.clamp;
    delete qi.dataset.expanded;
    btn.textContent = MORE;
  }
  btn.hidden = !on;
}

export function initClamp(root: ParentNode = document): void {
  const observer = new ResizeObserver((entries) => {
    for (const e of entries) evaluate(e.target as HTMLElement);
  });
  root.querySelectorAll<HTMLElement>('.qi').forEach((qi) => {
    const answer = qi.querySelector<HTMLElement>('.answer');
    const btn = qi.querySelector<HTMLButtonElement>('[data-more]');
    if (!answer || !btn) return;
    observer.observe(answer);
    btn.addEventListener('click', () => {
      const expanded = qi.dataset.expanded === 'true';
      if (expanded) delete qi.dataset.expanded;
      else qi.dataset.expanded = 'true';
      btn.textContent = expanded ? MORE : LESS;
    });
  });
}
```

- [ ] **Step 8: 改 QuestionItem**

在 `src/components/content/QuestionItem.astro` 中，把
```astro
    <div class="answer" set:html={answer} />
```
改为
```astro
    <div class="answer" set:html={answer} />
    <button type="button" class="qi__more" data-more hidden>展开全文 ↓</button>
```

在 `</div>`（`.qi` 结束标签）和 `<style>` 之间插入：
```astro
<script>
  import { initClamp } from '@/components/content/clamp';
  initClamp();
</script>
```

在 `<style>` 中，把
```css
  .answer { font-size: 0.94rem; border-top: 1px dashed var(--border); margin-top: 6px; padding-top: 4px; }
```
改为
```css
  .answer { font-size: 0.94rem; line-height: 1.7; border-top: 1px dashed var(--border); margin-top: 6px; padding-top: 6px; }
  .answer > :global(:first-child) { margin-top: 0; }
  .answer > :global(:last-child) { margin-bottom: 0; }
  /* 只在阅读模式下截断；自测模式揭晓答案时显示全文 */
  :global(html[data-mode='read']) .qi[data-clamp='on']:not([data-expanded='true']) .answer {
    max-height: 5.1em; /* 3 行 × 1.7 */
    overflow: hidden;
    -webkit-mask-image: linear-gradient(#000 55%, transparent);
    mask-image: linear-gradient(#000 55%, transparent);
  }
  .qi__more { font: inherit; font-size: 0.8rem; font-weight: 600; color: var(--accent); background: none; border: 0; padding: 4px 0 0; cursor: pointer; }
  :global(html[data-mode='test']) .qi__more { display: none; }
```

- [ ] **Step 9: 随机模式去掉截断**

在 `src/components/quiz/random.ts` 的 `show()` 中，把
```ts
    const clone = el.cloneNode(true) as HTMLElement;
    clone.hidden = false;
```
改为
```ts
    const clone = el.cloneNode(true) as HTMLElement;
    clone.hidden = false;
    // 随机模式揭晓后始终显示全文：去掉题库里的截断状态和展开按钮
    delete clone.dataset.clamp;
    delete clone.dataset.expanded;
    clone.querySelector('[data-more]')?.remove();
```

- [ ] **Step 10: 运行，确认通过**

Run: `npm test`
Expected: 全部 PASS。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部 passed（含 1 个 skipped）。跑完确认 4399 端口无监听。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 SITE_BASE=/llm-knowledge/ npm run check`，之后不带 `SITE_BASE` 再跑一次 `npm run build`。
Expected: 全部通过。

- [ ] **Step 11: Commit**

```bash
git add src tests
git commit -m "feat: clamp long answers to three lines in read mode"
```

---

## Self-Review Notes

- Spec 覆盖：2.1 大编号 / 分隔线 / 留白 / 英文小标签（Task 1 Step 4–6）；TL;DR 框（Task 1 Step 6）；题库分组标题（Task 1 Step 7）；首页、模块页不改（不触碰 `.group__title` 及其他用法）。2.2 阅读模式截断、>4 行才截断、按钮切换、无 JS 显示全文（Task 2 Step 3、7、8）；自测模式全文（Step 8 的 `html[data-mode='read']` 限定 + 按钮隐藏）；随机模式全文（Step 9）；两页共用（QuestionItem）。§4 验收测试对应 Task 1 Step 1–2、Task 2 Step 1、5。
- 类型一致性：`shouldClamp` / `lineHeightPx` 在 Task 2 Step 3 定义、Step 7 使用；`data-clamp="on"`、`data-expanded="true"`、`[data-more]` 在 Step 7、8、9 与 E2E 中一致。
