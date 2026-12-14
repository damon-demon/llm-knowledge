# Plan 1：网站骨架与基础设施 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 搭好可部署的静态网站骨架：首页知识地图、模块页、详解页、quiz（题库 + 随机）、阅读/自测开关、亮/暗主题、搜索、质量检查与 GitHub Pages 自动部署。用 1 个真实知识点（`attention-variants`）驱动所有页面。

**Architecture:** Astro 静态站。内容在 `src/content/`（`modules.yaml` + 每个知识点一个 MDX），构建时由 Zod schema + `checkContent()` 做全站校验。所有纯逻辑放在 `src/lib/*.ts`（Vitest 测试）；页面与组件是 `.astro`，交互用少量原生 TS 脚本；端到端行为用 Playwright 测试（电脑 1280px + 手机 390px 两个 project）。

**Tech Stack:** Astro + @astrojs/mdx、TypeScript、remark-math + rehype-katex（KaTeX）、Shiki（Astro 内置）、unified（渲染头部字段里的 Markdown）、Pagefind（静态搜索）、Vitest、Playwright、GitHub Actions。

**本计划之后：** Plan 2 = 可视化组件库（React、基础图元、`<Compare>`/`<Stepper>`/`<Explorable>`/`<AnnotatedCode>`、`solutions/` + pytest）；Plan 3 = 5 个样板主题内容。设计文档：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。

## Global Constraints

- Node ≥ 22（本机 v25，CI 用 24），包管理器 npm；提交 `package-lock.json`。
- Astro 纯静态输出（不装任何 SSR adapter），`trailingSlash: 'always'`。
- `site` / `base` 只从环境变量 `SITE_URL` / `SITE_BASE` 读取，默认 `http://localhost:4321` 和 `/`。
- 所有站内链接必须经过 `withBase()`（`src/lib/url.ts`），禁止手写以 `/` 开头的站内路径。
- `src/lib/*.ts` 之间只用相对路径导入（保证 Vitest 可直接运行）；`.astro` 文件和组件脚本用 `@/` 别名（`@/*` → `src/*`）。
- `<html lang="zh-CN">`（Pagefind 中文分词依赖它）。界面文案用中文，术语保留英文。
- 浏览器持久化只允许两个键：`llmk:mode`（`read` | `test`）、`llmk:theme`（`light` | `dark`）。不存任何学习进度。
- 亮色配色：正文 `#1f2328`、次要 `#656d76`、边框 `#e3e5e8`、背景 `#fcfcfd`、主色 `#3b4fd8`；语义色：⚠️ `#e5a000`/`#fff8e6`，💡 `#3b4fd8`/`#f1f3ff`，✓ `#1a7f37`/`#effaf2`，荧光笔 `#ffe58a`，联动高亮 `#e5a000`。
- 字体：正文与标题用系统无衬线（`-apple-system, "PingFang SC", "Noto Sans SC", sans-serif`）；等宽（`"SF Mono", "JetBrains Mono", Menlo, monospace`）用于 chip、章节标签、数字卡、代码。不加载 Web 字体。
- 本地开发/预览服务器只监听 localhost：不得使用 `--host`，不得在配置里设置 `server.host`。
- 网站对公网公开：内容只用公开资料，不放任何公司内部材料。
- 本计划不引入 React（Plan 2 再加）。

---

## File Structure

| 文件 | 职责 |
|---|---|
| `package.json` / `package-lock.json` | 依赖与脚本 |
| `astro.config.ts` | Astro 配置：site/base、MDX、remark/rehype 插件、Shiki 双主题 |
| `tsconfig.json` | 继承 astro strict，`@/*` 别名 |
| `vitest.config.ts` | 单元测试配置 |
| `playwright.config.ts` | E2E 配置（desktop / mobile 两个 project） |
| `.gitignore` | 忽略构建产物、`.superpowers/` 等 |
| `src/content.config.ts` | 内容集合 + Zod schema |
| `src/content/modules.yaml` | 22 个模块定义 |
| `src/content/topics/transformer/attention-variants.mdx` | 驱动页面的真实知识点（Plan 3 会扩写） |
| `src/lib/types.ts` | 共享类型与常量（题型、分组、模块数据、知识点数据） |
| `src/lib/url.ts` | `joinBase` / `withBase` |
| `src/lib/format.ts` | `formatMonth` |
| `src/lib/content-checks.ts` | `checkContent` / `folderOf`：跨文件校验 |
| `src/lib/site-model.ts` | `buildSite` / `hasCoding`：排序、按模块分组、统计 |
| `src/lib/site.ts` | `loadSite`：读集合 → 校验 → `buildSite`（依赖 `astro:content`，不做单测） |
| `src/lib/markdown.ts` | `renderMarkdown` / `renderInline`：头部字段 Markdown → HTML（含 KaTeX） |
| `src/lib/sections.ts` | 标准章节定义、`sectionLabel`、`TocItem` |
| `src/lib/rehype-section-labels.ts` | rehype 插件：给正文 h2 加 `data-label` |
| `src/lib/graph.ts` | `starLayout` / `truncate`：相关知识点星形图布局 |
| `src/lib/quiz.ts` | 题目展开、筛选、按题型分组、洗牌、无重复抽题 |
| `src/styles/tokens.css` / `src/styles/global.css` | 主题变量 / 全站基础样式与共享小部件 |
| `src/layouts/BaseLayout.astro` | HTML 外壳、头部、主题与模式初始化 |
| `src/components/layout/*` | `PrefsInit`、`Header`、`ModeToggle`、`ThemeToggle`、`reveal.ts`、`theme.ts` |
| `src/components/home/ModuleTile.astro` | 首页模块卡片 |
| `src/components/card/TopicCard.astro` | 模块页知识点卡片 |
| `src/components/content/*` | `Callout`、`StatCards`、`QuestionItem`、`Toc`、`RelatedGraph` |
| `src/components/quiz/bank.ts` / `random.ts` | quiz 两种模式的客户端逻辑 |
| `src/components/search/search.ts` | 搜索页客户端逻辑（Pagefind JS API） |
| `src/pages/index.astro` | 首页 |
| `src/pages/[module]/index.astro` | 模块页 |
| `src/pages/[module]/[topic].astro` | 详解页 |
| `src/pages/quiz/index.astro` | quiz 页 |
| `src/pages/search/index.astro` / `src/pages/404.astro` | 搜索页 / 404 |
| `tests/unit/*.test.ts` | Vitest |
| `tests/e2e/*.spec.ts` | Playwright |
| `.github/workflows/deploy.yml` | CI 与部署 |
| `README.md` | 开发、写作、部署说明 |

---

### Task 1: 项目脚手架与 `withBase`

**Files:**
- Create: `.gitignore`, `package.json`（npm 生成）, `tsconfig.json`, `astro.config.ts`, `vitest.config.ts`, `src/lib/url.ts`, `src/pages/index.astro`
- Test: `tests/unit/url.test.ts`

**Interfaces:**
- Consumes: 无
- Produces: `joinBase(base: string, path?: string): string`；`withBase(path?: string): string`（基于 `import.meta.env.BASE_URL`）；npm 脚本 `dev` / `build` / `preview` / `test`

- [ ] **Step 1: 初始化 git 与 npm 项目**

```bash
cd /Users/damonzym/Desktop/life/LLM_knowledge
git init -b main
npm init -y
npm pkg set name=llm-knowledge private=true type=module
npm pkg delete main keywords author license description
npm install astro @astrojs/mdx
npm install -D typescript vitest @types/node
npm pkg set scripts.dev="astro dev" scripts.build="astro build" scripts.preview="astro preview --port 4321" scripts.test="vitest run"
npx astro --version
```

Expected: 最后一行打印 Astro 版本号（记下来；后续如遇 API 差异，以该版本官方文档为准）。

- [ ] **Step 2: 写配置文件**

`.gitignore`:
```gitignore
node_modules/
dist/
.astro/
.superpowers/
test-results/
playwright-report/
.DS_Store
```

`tsconfig.json`:
```json
{
  "extends": "astro/tsconfigs/strict",
  "include": [".astro/types.d.ts", "**/*"],
  "exclude": ["dist", "node_modules"],
  "compilerOptions": {
    "paths": { "@/*": ["./src/*"] }
  }
}
```

`astro.config.ts`:
```ts
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';

const site = process.env.SITE_URL ?? 'http://localhost:4321';
const base = process.env.SITE_BASE ?? '/';

export default defineConfig({
  site,
  base,
  trailingSlash: 'always',
  integrations: [mdx()],
});
```

`vitest.config.ts`:
```ts
import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['tests/unit/**/*.test.ts'],
    environment: 'node',
  },
});
```

- [ ] **Step 3: 写失败的测试**

`tests/unit/url.test.ts`:
```ts
import { describe, expect, it } from 'vitest';
import { joinBase } from '../../src/lib/url';

describe('joinBase', () => {
  it('returns the base itself for an empty path', () => {
    expect(joinBase('/')).toBe('/');
    expect(joinBase('/repo/')).toBe('/repo/');
  });
  it('adds a trailing slash to the base when missing', () => {
    expect(joinBase('/repo', 'quiz/')).toBe('/repo/quiz/');
  });
  it('strips leading slashes from the path', () => {
    expect(joinBase('/repo/', '/quiz/')).toBe('/repo/quiz/');
    expect(joinBase('/', '//transformer/gqa/')).toBe('/transformer/gqa/');
  });
});
```

- [ ] **Step 4: 运行测试，确认失败**

Run: `npm test`
Expected: FAIL，提示无法解析 `../../src/lib/url`。

- [ ] **Step 5: 实现 `url.ts` 和最小首页**

`src/lib/url.ts`:
```ts
/** 把站内路径拼到 base 上。path 不要以 / 开头也没关系。 */
export function joinBase(base: string, path = ''): string {
  const b = base.endsWith('/') ? base : `${base}/`;
  return b + path.replace(/^\/+/, '');
}

/** 站内链接必须经过这里，保证部署在 /<repo>/ 子路径时也正确。 */
export function withBase(path = ''): string {
  return joinBase(import.meta.env.BASE_URL, path);
}
```

`src/pages/index.astro`（Task 5 会替换）:
```astro
---
import { withBase } from '@/lib/url';
---
<!doctype html>
<html lang="zh-CN">
  <head>
    <meta charset="utf-8" />
    <title>LLM 面试复习</title>
  </head>
  <body>
    <a href={withBase()}>LLM 面试复习</a>
  </body>
</html>
```

- [ ] **Step 6: 运行测试与构建，确认通过**

Run: `npm test && npm run build && ls dist/index.html`
Expected: Vitest 3 passed；Astro 构建完成；打印 `dist/index.html`。

- [ ] **Step 7: Commit**

```bash
git add .gitignore package.json package-lock.json tsconfig.json astro.config.ts vitest.config.ts src tests docs
git commit -m "chore: scaffold Astro project with withBase helper"
```

---

### Task 2: 内容模型与全站校验

**Files:**
- Create: `src/lib/types.ts`, `src/lib/content-checks.ts`, `src/lib/site-model.ts`, `src/lib/site.ts`, `src/content.config.ts`, `src/content/modules.yaml`, `src/content/topics/transformer/attention-variants.mdx`
- Modify: `src/pages/index.astro`（调用 `loadSite()` 让校验在构建中执行）
- Test: `tests/unit/content-checks.test.ts`, `tests/unit/site-model.test.ts`, `tests/unit/fixtures.ts`

**Interfaces:**
- Consumes: 无
- Produces:
  - `QUESTION_TYPES`（`['概念','对比','计算','开放','手撕'] as const`）、`QuestionType`、`TYPE_KEYS: Record<QuestionType, string>`
  - `GROUP_IDS`、`GroupId`、`GROUPS: ReadonlyArray<{ id: GroupId; name: string }>`、`CODING_MODULE = 'coding'`、`RESERVED_IDS`
  - `ModuleData { id; name; group: GroupId; order; description; highlights: string[] }`
  - `Stat { value; label }`、`Paper { title; arxiv?; url?; year }`、`QuestionData { id; type: QuestionType; q; a }`
  - `TopicData { id; folder; title; module; order; summary; keyPoints: string[]; stats: Stat[]; questions: QuestionData[]; related: string[]; papers: Paper[]; reviewed: boolean; updated: Date }`
  - `folderOf(filePath: string | undefined): string`；`checkContent(input: { modules: ModuleData[]; topics: TopicData[]; today: Date }): string[]`
  - `hasCoding(t: TopicData): boolean`；`buildSite(modules, topics): Site`，其中 `Site { modules; topics; topicsByModule: Map<string, TopicData[]>; codingTopics: TopicData[]; moduleHasContent(id): boolean; moduleStats(id): { topics: number; questions: number }; getModule(id): ModuleData; getTopic(id): TopicData }`
  - `loadSite(): Promise<Site>`（构建时内容不合法则抛错）

- [ ] **Step 1: 写 `types.ts`**

`src/lib/types.ts`:
```ts
export const QUESTION_TYPES = ['概念', '对比', '计算', '开放', '手撕'] as const;
export type QuestionType = (typeof QUESTION_TYPES)[number];

/** 题型 → CSS class 后缀 */
export const TYPE_KEYS: Record<QuestionType, string> = {
  概念: 'concept',
  对比: 'compare',
  计算: 'calc',
  开放: 'open',
  手撕: 'code',
};

export const GROUP_IDS = ['foundations', 'models', 'post-training', 'inference-apps', 'cross-cutting'] as const;
export type GroupId = (typeof GROUP_IDS)[number];

export const GROUPS: ReadonlyArray<{ id: GroupId; name: string }> = [
  { id: 'foundations', name: '基础层' },
  { id: 'models', name: '模型与训练' },
  { id: 'post-training', name: '后训练' },
  { id: 'inference-apps', name: '推理与应用' },
  { id: 'cross-cutting', name: '横向模块' },
];

export const CODING_MODULE = 'coding';

/** 这些名字被固定页面占用，不能用作模块 id 或知识点 id */
export const RESERVED_IDS: readonly string[] = ['quiz', 'search', 'pagefind', '404'];

export interface ModuleData {
  id: string;
  name: string;
  group: GroupId;
  order: number;
  description: string;
  highlights: string[];
}

export interface Stat {
  value: string;
  label: string;
}

export interface Paper {
  title: string;
  arxiv?: string;
  url?: string;
  year: number;
}

export interface QuestionData {
  id: string;
  type: QuestionType;
  q: string;
  a: string;
}

export interface TopicData {
  id: string;
  folder: string;
  title: string;
  module: string;
  order: number;
  summary: string;
  keyPoints: string[];
  stats: Stat[];
  questions: QuestionData[];
  related: string[];
  papers: Paper[];
  reviewed: boolean;
  updated: Date;
}
```

- [ ] **Step 2: 写测试夹具与失败的测试**

`tests/unit/fixtures.ts`:
```ts
import type { ModuleData, QuestionData, TopicData } from '../../src/lib/types';

export function makeModule(overrides: Partial<ModuleData> = {}): ModuleData {
  return {
    id: 'transformer',
    name: 'Transformer 架构',
    group: 'foundations',
    order: 3,
    description: 'desc',
    highlights: ['MHA'],
    ...overrides,
  };
}

export function makeQuestion(overrides: Partial<QuestionData> = {}): QuestionData {
  return { id: 'q-1', type: '概念', q: '问题？', a: '答案', ...overrides };
}

export function makeTopic(overrides: Partial<TopicData> = {}): TopicData {
  return {
    id: 'attention-variants',
    folder: 'transformer',
    title: 'MHA / MQA / GQA / MLA',
    module: 'transformer',
    order: 1,
    summary: 's',
    keyPoints: ['a', 'b', 'c'],
    stats: [],
    questions: [makeQuestion({ id: 'q-1' }), makeQuestion({ id: 'q-2' }), makeQuestion({ id: 'q-3' })],
    related: [],
    papers: [],
    reviewed: false,
    updated: new Date('2026-12-01T00:00:00Z'),
    ...overrides,
  };
}
```

`tests/unit/content-checks.test.ts`:
```ts
import { describe, expect, it } from 'vitest';
import { checkContent, folderOf } from '../../src/lib/content-checks';
import { makeModule, makeQuestion, makeTopic } from './fixtures';

const today = new Date(2026, 11, 14); // 本地时间 2026-12-14

describe('folderOf', () => {
  it('returns the parent folder name of a topic file', () => {
    expect(folderOf('src/content/topics/transformer/attention-variants.mdx')).toBe('transformer');
  });
  it('returns empty string when path is missing', () => {
    expect(folderOf(undefined)).toBe('');
  });
});

describe('checkContent', () => {
  it('accepts valid content', () => {
    expect(checkContent({ modules: [makeModule()], topics: [makeTopic()], today })).toEqual([]);
  });

  it('rejects duplicate module ids and reserved ids', () => {
    const errors = checkContent({
      modules: [makeModule(), makeModule(), makeModule({ id: 'quiz' })],
      topics: [],
      today,
    });
    expect(errors).toContain('module "transformer": duplicate id');
    expect(errors).toContain('module "quiz": id is reserved');
  });

  it('rejects unknown module and folder mismatch', () => {
    const errors = checkContent({
      modules: [makeModule()],
      topics: [makeTopic({ module: 'nope', folder: 'transformer' })],
      today,
    });
    expect(errors).toContain('topic "attention-variants": module "nope" does not exist');
    expect(errors).toContain('topic "attention-variants": file is in folder "transformer" but module is "nope"');
  });

  it('rejects missing or self related topics', () => {
    const errors = checkContent({
      modules: [makeModule()],
      topics: [makeTopic({ related: ['attention-variants', 'rope'] })],
      today,
    });
    expect(errors).toContain('topic "attention-variants": related contains itself');
    expect(errors).toContain('topic "attention-variants": related topic "rope" does not exist');
  });

  it('rejects question ids reused across topics', () => {
    const a = makeTopic({ id: 'a', questions: [makeQuestion({ id: 'dup' }), makeQuestion({ id: 'a2' }), makeQuestion({ id: 'a3' })] });
    const b = makeTopic({ id: 'b', questions: [makeQuestion({ id: 'dup' }), makeQuestion({ id: 'b2' }), makeQuestion({ id: 'b3' })] });
    const errors = checkContent({ modules: [makeModule()], topics: [a, b], today });
    expect(errors).toContain('topic "b": question id "dup" already used in topic "a"');
  });

  it('rejects reserved topic ids', () => {
    const errors = checkContent({ modules: [makeModule()], topics: [makeTopic({ id: 'search' })], today });
    expect(errors).toContain('topic "search": id is reserved');
  });

  it('rejects updated dates in the future but accepts today', () => {
    const ok = checkContent({ modules: [makeModule()], topics: [makeTopic({ updated: new Date('2026-12-14T00:00:00Z') })], today });
    expect(ok).toEqual([]);
    const bad = checkContent({ modules: [makeModule()], topics: [makeTopic({ updated: new Date('2026-12-15T00:00:00Z') })], today });
    expect(bad).toContain('topic "attention-variants": updated date 2026-12-15 is in the future');
  });
});
```

`tests/unit/site-model.test.ts`:
```ts
import { describe, expect, it } from 'vitest';
import { buildSite, hasCoding } from '../../src/lib/site-model';
import { makeModule, makeQuestion, makeTopic } from './fixtures';

const modules = [
  makeModule({ id: 'coding', name: '手撕代码', group: 'cross-cutting', order: 21 }),
  makeModule({ id: 'ml-basics', name: 'ML 基础', order: 1 }),
  makeModule({ id: 'transformer', order: 3 }),
];

const codeQ = makeQuestion({ id: 'code-1', type: '手撕' });
const t1 = makeTopic({ id: 't1', module: 'transformer', folder: 'transformer', order: 2 });
const t2 = makeTopic({
  id: 't2',
  module: 'transformer',
  folder: 'transformer',
  order: 1,
  questions: [codeQ, makeQuestion({ id: 'x2' }), makeQuestion({ id: 'x3' })],
});

describe('hasCoding', () => {
  it('is true only when a 手撕 question exists', () => {
    expect(hasCoding(t1)).toBe(false);
    expect(hasCoding(t2)).toBe(true);
  });
});

describe('buildSite', () => {
  const site = buildSite(modules, [t1, t2]);

  it('sorts modules by order and topics by module order then topic order', () => {
    expect(site.modules.map((m) => m.id)).toEqual(['ml-basics', 'transformer', 'coding']);
    expect(site.topics.map((t) => t.id)).toEqual(['t2', 't1']);
  });

  it('groups topics by module, including empty modules', () => {
    expect(site.topicsByModule.get('transformer')?.map((t) => t.id)).toEqual(['t2', 't1']);
    expect(site.topicsByModule.get('ml-basics')).toEqual([]);
  });

  it('aggregates topics with 手撕 questions into the coding module', () => {
    expect(site.codingTopics.map((t) => t.id)).toEqual(['t2']);
    expect(site.moduleHasContent('coding')).toBe(true);
    expect(site.moduleHasContent('ml-basics')).toBe(false);
    expect(site.moduleHasContent('transformer')).toBe(true);
  });

  it('computes module stats; coding counts only 手撕 questions of aggregated topics', () => {
    expect(site.moduleStats('transformer')).toEqual({ topics: 2, questions: 6 });
    expect(site.moduleStats('coding')).toEqual({ topics: 1, questions: 1 });
    expect(site.moduleStats('ml-basics')).toEqual({ topics: 0, questions: 0 });
  });

  it('looks up modules and topics by id and throws on unknown ids', () => {
    expect(site.getModule('transformer').name).toBe('Transformer 架构');
    expect(site.getTopic('t1').id).toBe('t1');
    expect(() => site.getTopic('nope')).toThrow('unknown topic "nope"');
    expect(() => site.getModule('nope')).toThrow('unknown module "nope"');
  });
});
```

- [ ] **Step 3: 运行测试，确认失败**

Run: `npm test`
Expected: FAIL，无法解析 `content-checks` / `site-model`。

- [ ] **Step 4: 实现 `content-checks.ts` 与 `site-model.ts`**

`src/lib/content-checks.ts`:
```ts
import { RESERVED_IDS, type ModuleData, type TopicData } from './types';

export interface CheckInput {
  modules: ModuleData[];
  topics: TopicData[];
  today: Date;
}

/** 'src/content/topics/transformer/x.mdx' → 'transformer' */
export function folderOf(filePath: string | undefined): string {
  if (!filePath) return '';
  const parts = filePath.split(/[\\/]/);
  return parts.length >= 2 ? parts[parts.length - 2] : '';
}

/** YAML 日期是 UTC 零点；today 取本地日历日。两者都折算成"日历日"再比较。 */
function yamlDay(d: Date): number {
  return Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate());
}
function localDay(d: Date): number {
  return Date.UTC(d.getFullYear(), d.getMonth(), d.getDate());
}
function isoDay(d: Date): string {
  return d.toISOString().slice(0, 10);
}

export function checkContent({ modules, topics, today }: CheckInput): string[] {
  const errors: string[] = [];

  const moduleIds = new Set<string>();
  for (const m of modules) {
    if (moduleIds.has(m.id)) errors.push(`module "${m.id}": duplicate id`);
    if (RESERVED_IDS.includes(m.id)) errors.push(`module "${m.id}": id is reserved`);
    moduleIds.add(m.id);
  }

  const topicIds = new Set(topics.map((t) => t.id));
  const questionOwner = new Map<string, string>();

  for (const t of topics) {
    if (RESERVED_IDS.includes(t.id)) errors.push(`topic "${t.id}": id is reserved`);
    if (!moduleIds.has(t.module)) errors.push(`topic "${t.id}": module "${t.module}" does not exist`);
    if (t.folder !== t.module) {
      errors.push(`topic "${t.id}": file is in folder "${t.folder}" but module is "${t.module}"`);
    }
    for (const r of t.related) {
      if (r === t.id) errors.push(`topic "${t.id}": related contains itself`);
      else if (!topicIds.has(r)) errors.push(`topic "${t.id}": related topic "${r}" does not exist`);
    }
    for (const q of t.questions) {
      const owner = questionOwner.get(q.id);
      if (owner) errors.push(`topic "${t.id}": question id "${q.id}" already used in topic "${owner}"`);
      else questionOwner.set(q.id, t.id);
    }
    if (yamlDay(t.updated) > localDay(today)) {
      errors.push(`topic "${t.id}": updated date ${isoDay(t.updated)} is in the future`);
    }
  }

  return errors;
}
```

`src/lib/site-model.ts`:
```ts
import { CODING_MODULE, type ModuleData, type TopicData } from './types';

export interface ModuleStats {
  topics: number;
  questions: number;
}

export interface Site {
  modules: ModuleData[];
  topics: TopicData[];
  topicsByModule: Map<string, TopicData[]>;
  /** coding 模块之外、含"手撕"题的知识点，在 coding 模块页汇总展示 */
  codingTopics: TopicData[];
  moduleHasContent(id: string): boolean;
  moduleStats(id: string): ModuleStats;
  getModule(id: string): ModuleData;
  getTopic(id: string): TopicData;
}

export function hasCoding(t: TopicData): boolean {
  return t.questions.some((q) => q.type === '手撕');
}

export function buildSite(modules: ModuleData[], topics: TopicData[]): Site {
  const mods = [...modules].sort((a, b) => a.order - b.order);
  const modIndex = new Map(mods.map((m, i) => [m.id, i]));
  const sorted = [...topics].sort(
    (a, b) =>
      (modIndex.get(a.module) ?? 0) - (modIndex.get(b.module) ?? 0) ||
      a.order - b.order ||
      a.id.localeCompare(b.id),
  );

  const topicsByModule = new Map<string, TopicData[]>(mods.map((m) => [m.id, []]));
  for (const t of sorted) topicsByModule.get(t.module)?.push(t);

  const codingTopics = sorted.filter((t) => t.module !== CODING_MODULE && hasCoding(t));
  const modById = new Map(mods.map((m) => [m.id, m]));
  const topicById = new Map(sorted.map((t) => [t.id, t]));

  function moduleStats(id: string): ModuleStats {
    const own = topicsByModule.get(id) ?? [];
    let topicsCount = own.length;
    let questions = own.reduce((n, t) => n + t.questions.length, 0);
    if (id === CODING_MODULE) {
      topicsCount += codingTopics.length;
      questions += codingTopics.reduce((n, t) => n + t.questions.filter((q) => q.type === '手撕').length, 0);
    }
    return { topics: topicsCount, questions };
  }

  return {
    modules: mods,
    topics: sorted,
    topicsByModule,
    codingTopics,
    moduleHasContent: (id) => moduleStats(id).topics > 0,
    moduleStats,
    getModule(id) {
      const m = modById.get(id);
      if (!m) throw new Error(`unknown module "${id}"`);
      return m;
    },
    getTopic(id) {
      const t = topicById.get(id);
      if (!t) throw new Error(`unknown topic "${id}"`);
      return t;
    },
  };
}
```

- [ ] **Step 5: 运行测试，确认通过**

Run: `npm test`
Expected: 全部 PASS（url 3 + content-checks 9 + site-model 6）。

- [ ] **Step 6: 写内容集合、`loadSite`、模块清单与知识点**

`src/content.config.ts`:
```ts
import { defineCollection } from 'astro:content';
import { file, glob } from 'astro/loaders';
import { z } from 'astro/zod';
import { GROUP_IDS, QUESTION_TYPES } from './lib/types';

const modules = defineCollection({
  loader: file('src/content/modules.yaml'),
  schema: z.object({
    name: z.string().min(1),
    group: z.enum(GROUP_IDS),
    order: z.number().int(),
    description: z.string().min(1),
    highlights: z.array(z.string().min(1)).min(1).max(3),
  }),
});

const question = z.object({
  id: z.string().regex(/^[a-z0-9]+(-[a-z0-9]+)*$/),
  type: z.enum(QUESTION_TYPES),
  q: z.string().min(1),
  a: z.string().min(1),
});

const topics = defineCollection({
  loader: glob({
    base: './src/content/topics',
    pattern: '**/*.mdx',
    // id = 文件名（不含扩展名），全站唯一
    generateId: ({ entry }) => entry.split('/').pop()!.replace(/\.mdx$/, ''),
  }),
  schema: z.object({
    title: z.string().min(1),
    module: z.string().min(1),
    order: z.number().int(),
    summary: z.string().min(1),
    keyPoints: z.array(z.string().min(1)).min(3).max(5),
    stats: z.array(z.object({ value: z.string().min(1), label: z.string().min(1) })).max(3).default([]),
    questions: z.array(question).min(3),
    related: z.array(z.string()).default([]),
    papers: z
      .array(
        z.object({
          title: z.string().min(1),
          arxiv: z.string().optional(),
          url: z.string().url().optional(),
          year: z.number().int(),
        }),
      )
      .default([]),
    reviewed: z.boolean(),
    updated: z.coerce.date(),
  }),
});

export const collections = { modules, topics };
```

`src/lib/site.ts`:
```ts
import { getCollection } from 'astro:content';
import { checkContent, folderOf } from './content-checks';
import { buildSite, type Site } from './site-model';
import type { ModuleData, TopicData } from './types';

let cached: Promise<Site> | undefined;

/** 构建期读取全部内容并校验。任何页面都通过它拿数据；结果在一次构建内缓存。 */
export function loadSite(): Promise<Site> {
  cached ??= load();
  return cached;
}

async function load(): Promise<Site> {
  const moduleEntries = await getCollection('modules');
  const topicEntries = await getCollection('topics');
  const modules: ModuleData[] = moduleEntries.map((e) => ({ ...e.data, id: e.id }));
  const topics: TopicData[] = topicEntries.map((e) => ({ ...e.data, id: e.id, folder: folderOf(e.filePath) }));
  const errors = checkContent({ modules, topics, today: new Date() });
  if (errors.length > 0) {
    throw new Error(`内容校验失败：\n${errors.map((e) => `  - ${e}`).join('\n')}`);
  }
  return buildSite(modules, topics);
}
```

`src/content/modules.yaml`:
```yaml
- id: ml-basics
  name: ML 基础
  group: foundations
  order: 1
  description: 反向传播、激活函数、初始化、损失函数、正则化与数值精度等深度学习基本功。
  highlights: [反向传播, 初始化, 数值精度]
- id: optimization
  name: 优化器与训练动态
  group: foundations
  order: 2
  description: 从 SGD 到 AdamW、Muon，以及学习率调度、weight decay 和 batch size 的训练动态。
  highlights: [AdamW, Muon, WSD]
- id: transformer
  name: Transformer 架构
  group: foundations
  order: 3
  description: attention 的推导与变体、归一化、FFN、残差流，以及参数量与 FLOPs 的估算。
  highlights: [MHA / GQA / MLA, RMSNorm, 6ND]
- id: position-encoding
  name: 位置编码
  group: foundations
  order: 4
  description: 绝对位置、RoPE、ALiBi、NoPE，以及长度外推方法。
  highlights: [RoPE, ALiBi, YaRN]
- id: tokenization
  name: Tokenization
  group: foundations
  order: 5
  description: BPE、WordPiece、Unigram 等分词算法，词表大小的权衡与 tokenizer-free 路线。
  highlights: [BPE, byte-level, BLT]
- id: architectures
  name: 新架构 / 替代架构
  group: models
  order: 6
  description: MoE、线性 attention、状态空间模型、混合架构、稀疏 attention 与 diffusion 语言模型。
  highlights: [MoE, Mamba, Gated DeltaNet]
- id: pretraining
  name: 预训练
  group: models
  order: 7
  description: scaling law、数据流水线、合成数据、mid-training 与训练稳定性。
  highlights: [Chinchilla, 数据配比, z-loss]
- id: distributed
  name: 分布式训练 / Infra
  group: models
  order: 8
  description: 数据/张量/流水线/专家并行、ZeRO 与 FSDP、通信原语、显存估算与 MFU。
  highlights: [ZeRO, 1F1B, Ring Attention]
- id: hardware
  name: GPU 与硬件
  group: models
  order: 9
  description: GPU 存储层级、Tensor Core、roofline 模型、CUDA 编程模型与互联拓扑。
  highlights: [roofline, HBM / SRAM, Triton]
- id: rl-basics
  name: RL 基础
  group: post-training
  order: 10
  description: MDP、Bellman 方程、policy gradient、actor-critic、TD 与重要性采样，是后训练 RL 的前置。
  highlights: [policy gradient, actor-critic, 重要性采样]
- id: sft-peft
  name: SFT 与 PEFT
  group: post-training
  order: 11
  description: 指令微调、数据合成、LoRA 系列、model merging 与蒸馏。
  highlights: [LoRA, model merging, 蒸馏]
- id: alignment-rl
  name: 对齐与 RL
  group: post-training
  order: 12
  description: RLHF、奖励模型、PPO、DPO 系列、GRPO 系列以及 RL 训练中的各种工程细节。
  highlights: [PPO, DPO, GRPO]
- id: reasoning
  name: Reasoning
  group: post-training
  order: 13
  description: CoT、test-time compute scaling、R1 式 RL、搜索与长度控制。
  highlights: [test-time compute, R1, PRM 搜索]
- id: rl-gym
  name: RL Gym / 环境
  group: post-training
  order: 14
  description: RL 环境与 verifier 的设计、多轮交互、异步 rollout 系统与环境规模化。
  highlights: [verifier, 异步 rollout, 工具调用 RL]
- id: inference
  name: 推理优化
  group: inference-apps
  order: 15
  description: KV cache、批处理调度、FlashAttention、投机解码、量化与 PD 分离。
  highlights: [KV cache, FlashAttention, 投机解码]
- id: long-context
  name: 长上下文
  group: inference-apps
  order: 16
  description: 长度外推、长上下文评估与 KV 压缩。
  highlights: [YaRN, RULER, attention sink]
- id: multimodal
  name: 多模态
  group: inference-apps
  order: 17
  description: ViT 与 CLIP、VLM 架构、diffusion 与 flow matching、语音与 Omni 模型。
  highlights: [CLIP, VLM 架构, flow matching]
- id: agent-rag
  name: Agent 与 RAG
  group: inference-apps
  order: 18
  description: 工具调用、规划与记忆、context engineering、RAG 与 agent 评估。
  highlights: [ReAct, RAG, MCP]
- id: evaluation
  name: 评估
  group: cross-cutting
  order: 19
  description: 主流 benchmark、数据污染、LLM-as-judge、pass@k 与评估的统计方法。
  highlights: [benchmark, LLM-as-judge, pass@k]
- id: interpretability-safety
  name: 可解释性与安全
  group: cross-cutting
  order: 20
  description: 机制可解释性、表征干预、幻觉，以及 jailbreak 与 prompt injection 等安全问题。
  highlights: [SAE, induction head, jailbreak]
- id: coding
  name: 手撕代码
  group: cross-cutting
  order: 21
  description: 面试常考的从零实现，并汇总其他模块中带手撕章节的知识点。
  highlights: [反向传播, BPE, 采样]
- id: papers
  name: 论文与模型
  group: cross-cutting
  order: 22
  description: 代表模型拆解、前沿开放问题与论文时间线。
  highlights: [DeepSeek-V3, 开放问题, 时间线]
```

````mdx
---
title: MHA / MQA / GQA / MLA
module: transformer
order: 3
summary: 让多个 query head 共享或压缩 K/V，用很小的效果损失换取大幅缩小的 KV cache
keyPoints:
  - MHA：每个 query head 各有一组 K/V，KV cache 最大
  - MQA：所有 head 共享 1 组 K/V，cache 降为 MHA 的 $1/H$，效果略降
  - GQA：分 $G$ 组共享，cache 为 MHA 的 $G/H$，效果接近 MHA
  - MLA：把 K/V 压成低秩 latent 再缓存，配合解耦 RoPE 实现矩阵吸收
stats:
  - { value: "1/H", label: "MQA 的 KV cache（相对 MHA）" }
  - { value: "G/H", label: "GQA 的 KV cache（相对 MHA）" }
questions:
  - id: attn-variants-kv-cache-size
    type: 计算
    q: 一个 32 层、hidden size 4096、32 个 query head 的模型，用 GQA（8 个 KV head）和 BF16，序列长度 4096、batch 1 时 KV cache 占多少显存？
    a: |
      $d_h = 4096 / 32 = 128$。每层每个 token 要存 K 和 V：$2 \times 8 \times 128 = 2048$ 个数。

      总数 $= 2048 \times 32 \text{ 层} \times 4096 \text{ tokens} = 2^{28}$ 个数，BF16 每个 2 字节，共 $2^{29}$ 字节 = **512 MiB**。

      如果是 MHA（32 个 KV head），是它的 4 倍，即 2 GiB；GQA 省了 75%。
  - id: attn-variants-why-gqa
    type: 对比
    q: 为什么主流模型多用 GQA，而不是更省显存的 MQA？
    a: |
      - **效果**：MQA 只剩 1 组 K/V，表达能力下降，质量损失更明显，训练也可能更不稳定；GQA 用 $G$ 组（常见 8 组）折中，效果接近 MHA，解码速度接近 MQA。
      - **张量并行**：GQA 的 KV head 可以按 TP 度切到各卡上；MQA 只有 1 个 KV head，每张卡都要复制一份。
      - **迁移成本**：GQA 论文表明，用原预训练约 5% 的算力就能把 MHA checkpoint uptrain 成 GQA。
  - id: attn-variants-decode-bound
    type: 概念
    q: 为什么缩小 KV cache 能加快解码？
    a: |
      解码阶段每步只生成 1 个 token，计算量很小，但每一步都要从显存读出全部 KV cache，属于 **memory-bound**（算术强度低）。

      KV cache 越小，每步读的字节越少，延迟越低；省下的显存还能放更大的 batch，提高吞吐。
  - id: attn-variants-mla-rope
    type: 概念
    q: MLA 为什么要单独处理 RoPE？
    a: |
      MLA 缓存的是低秩 latent $c^{KV}$。推理时希望把 K 的上投影矩阵吸收进 Q 的投影里，避免显式还原 K。

      但 RoPE 会在 Q、K 之间插入一个随位置变化的旋转矩阵，矩阵乘法不能交换顺序，吸收就失效了。

      DeepSeek-V2 的做法是**解耦 RoPE**：另用一小段维度单独承载带 RoPE 的 key（所有 head 共享，一起缓存），其余维度不加 RoPE，照常吸收。
  - id: attn-variants-gqa-expand
    type: 手撕
    q: 用 PyTorch 写出 GQA 中把 G 组 K/V 扩展给 H 个 query head 的那一步，并说明为什么用 repeat_interleave。
    a: |
      ```python
      # k, v: (B, G, T, D) -> (B, H, T, D)
      k = k.repeat_interleave(H // G, dim=1)
      v = v.repeat_interleave(H // G, dim=1)
      ```

      `repeat_interleave` 让相邻的 $H/G$ 个 query head 共享同一组 K/V（query head $h$ 对应 KV 组 $\lfloor h \cdot G / H \rfloor$）。

      如果误用 `k.repeat(1, H // G, 1, 1)`，得到的是 kv0, kv1, …, kv0, kv1 交替排列，query head 与 K/V 的对应关系就和分组约定对不上了。
related: []
papers:
  - { title: "Attention Is All You Need", arxiv: "1706.03762", year: 2017 }
  - { title: "Fast Transformer Decoding: One Write-Head is All You Need", arxiv: "1911.02150", year: 2019 }
  - { title: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", arxiv: "2305.13245", year: 2023 }
  - { title: "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model", arxiv: "2405.04434", year: 2024 }
reviewed: false
updated: 2026-12-14
---

## 直觉

解码阶段每生成一个 token，都要把之前所有 token 的 K、V 从显存读一遍。这一步的瓶颈是**显存带宽**，不是算力。K/V 存得越少，每步读得越快，同样的显存也能放下更大的 batch。

MHA 给每个 query head 配一组独立的 K/V。MQA、GQA、MLA 都在回答同一个问题：**K/V 能不能少存一点，同时尽量不掉效果？**

- MQA：所有 query head 共用 1 组 K/V
- GQA：query head 分成 $G$ 组，组内共用 1 组 K/V
- MLA：不减少 head，而是把 K/V 压缩成一个低维 latent 向量来缓存

## 推导

每层、每个 token 要缓存 K 和 V 各 $n_{kv} \cdot d_h$ 个数，所以总的 KV cache 为：

$$
\text{KV cache} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot T \cdot B \cdot \text{bytes}
$$

其中 $L$ 是层数，$T$ 是序列长度，$B$ 是 batch size。MHA 的 $n_{kv} = H$，GQA 为 $G$，MQA 为 $1$。
````

保存为 `src/content/topics/transformer/attention-variants.mdx`（上面四个反引号之间的内容）。

修改 `src/pages/index.astro`（让构建执行内容校验；Task 5 会整体替换）：
```astro
---
import { loadSite } from '@/lib/site';
import { withBase } from '@/lib/url';
const site = await loadSite();
---
<!doctype html>
<html lang="zh-CN">
  <head>
    <meta charset="utf-8" />
    <title>LLM 面试复习</title>
  </head>
  <body>
    <a href={withBase()}>LLM 面试复习</a>
    <p>{site.modules.length} modules · {site.topics.length} topics</p>
  </body>
</html>
```

- [ ] **Step 7: 构建并确认校验已接入**

Run: `npm run build && grep -o '22 modules · 1 topics' dist/index.html`
Expected: 构建成功，打印 `22 modules · 1 topics`。

- [ ] **Step 8: Commit**

```bash
git add src tests
git commit -m "feat: content collections with cross-file validation"
```

---

### Task 3: Markdown 渲染与章节标签

**Files:**
- Create: `src/lib/markdown.ts`, `src/lib/sections.ts`, `src/lib/rehype-section-labels.ts`
- Modify: `astro.config.ts`
- Test: `tests/unit/markdown.test.ts`, `tests/unit/sections.test.ts`

**Interfaces:**
- Consumes: 无
- Produces:
  - `renderMarkdown(md: string): Promise<string>`（块级 HTML，含 KaTeX）；`renderInline(md: string): Promise<string>`（去掉外层 `<p>`）
  - `SectionDef { title; key; n }`；常量 `OVERVIEW`、`BODY_SECTIONS`（直觉/图示/推导/手撕）、`INTERVIEW`、`REFERENCES`；`formatLabel(s): string`（`'01 // intuition'`）；`findSection(title): SectionDef | undefined`；`sectionLabel(title): string | null`；`TocItem { id: string; title: string; n: string | null }`
  - `rehypeSectionLabels()`：rehype 插件，给标题匹配 `BODY_SECTIONS` 的 `<h2>` 加 `data-label`

- [ ] **Step 1: 安装依赖**

```bash
npm install katex remark-math rehype-katex unified remark-parse remark-rehype rehype-stringify unist-util-visit
npm install -D @types/hast
```

- [ ] **Step 2: 写失败的测试**

`tests/unit/markdown.test.ts`:
```ts
import { describe, expect, it } from 'vitest';
import { renderInline, renderMarkdown } from '../../src/lib/markdown';

describe('renderMarkdown', () => {
  it('renders inline and display math with KaTeX', async () => {
    const html = await renderMarkdown('设 $x^2$ 为平方。\n\n$$\na + b\n$$');
    expect(html).toContain('class="katex"');
    expect(html).toContain('katex-display');
  });
  it('renders fenced code blocks with a language class', async () => {
    const html = await renderMarkdown('```python\nprint(1)\n```');
    expect(html).toContain('<pre><code class="language-python">');
  });
  it('renders lists and bold text', async () => {
    const html = await renderMarkdown('- **a**\n- b');
    expect(html).toContain('<li><strong>a</strong></li>');
  });
});

describe('renderInline', () => {
  it('drops the wrapping paragraph', async () => {
    expect(await renderInline('**a** b')).toBe('<strong>a</strong> b');
  });
  it('keeps math', async () => {
    expect(await renderInline('降为 $1/H$')).toContain('class="katex"');
  });
});
```

`tests/unit/sections.test.ts`:
```ts
import { describe, expect, it } from 'vitest';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkRehype from 'remark-rehype';
import rehypeStringify from 'rehype-stringify';
import { formatLabel, INTERVIEW, sectionLabel } from '../../src/lib/sections';
import { rehypeSectionLabels } from '../../src/lib/rehype-section-labels';

describe('sectionLabel', () => {
  it('maps standard body section titles to numbered labels', () => {
    expect(sectionLabel('直觉')).toBe('01 // intuition');
    expect(sectionLabel(' 手撕 ')).toBe('04 // implementation');
  });
  it('returns null for non-standard titles', () => {
    expect(sectionLabel('补充说明')).toBeNull();
  });
  it('formats fixed sections', () => {
    expect(formatLabel(INTERVIEW)).toBe('05 // interview');
  });
});

describe('rehypeSectionLabels', () => {
  async function run(md: string): Promise<string> {
    const file = await unified().use(remarkParse).use(remarkRehype).use(rehypeSectionLabels).use(rehypeStringify).process(md);
    return String(file);
  }
  it('adds data-label to standard h2 headings only', async () => {
    const html = await run('## 直觉\n\n文字\n\n## 其他\n\n### 推导');
    expect(html).toContain('<h2 data-label="01 // intuition">直觉</h2>');
    expect(html).toContain('<h2>其他</h2>');
    expect(html).toContain('<h3>推导</h3>');
  });
});
```

- [ ] **Step 3: 运行测试，确认失败**

Run: `npm test`
Expected: FAIL，无法解析 `markdown` / `sections` / `rehype-section-labels`。

- [ ] **Step 4: 实现三个模块**

`src/lib/markdown.ts`:
```ts
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkMath from 'remark-math';
import remarkRehype from 'remark-rehype';
import rehypeKatex from 'rehype-katex';
import rehypeStringify from 'rehype-stringify';

const processor = unified().use(remarkParse).use(remarkMath).use(remarkRehype).use(rehypeKatex).use(rehypeStringify);

/** 头部字段（keyPoints、问答）里的 Markdown → HTML。内容由我们自己撰写，不处理用户输入。 */
export async function renderMarkdown(md: string): Promise<string> {
  return String(await processor.process(md)).trim();
}

/** 单段文字的行内渲染：去掉外层 <p>。 */
export async function renderInline(md: string): Promise<string> {
  const html = await renderMarkdown(md);
  const m = /^<p>([\s\S]*)<\/p>$/.exec(html);
  return m ? m[1] : html;
}
```

`src/lib/sections.ts`:
```ts
export interface SectionDef {
  title: string;
  key: string;
  n: string;
}

export const OVERVIEW: SectionDef = { title: '速览', key: 'overview', n: '00' };
export const BODY_SECTIONS: readonly SectionDef[] = [
  { title: '直觉', key: 'intuition', n: '01' },
  { title: '图示', key: 'visual', n: '02' },
  { title: '推导', key: 'derivation', n: '03' },
  { title: '手撕', key: 'implementation', n: '04' },
];
export const INTERVIEW: SectionDef = { title: '面试追问', key: 'interview', n: '05' };
export const REFERENCES: SectionDef = { title: '论文', key: 'references', n: '06' };

export interface TocItem {
  id: string;
  title: string;
  n: string | null;
}

export function formatLabel(s: SectionDef): string {
  return `${s.n} // ${s.key}`;
}

export function findSection(title: string): SectionDef | undefined {
  return BODY_SECTIONS.find((s) => s.title === title.trim());
}

export function sectionLabel(title: string): string | null {
  const s = findSection(title);
  return s ? formatLabel(s) : null;
}
```

`src/lib/rehype-section-labels.ts`:
```ts
import { visit } from 'unist-util-visit';
import type { Element, ElementContent, Root } from 'hast';
import { sectionLabel } from './sections';

function textOf(node: Element | ElementContent): string {
  if (node.type === 'text') return node.value;
  if (node.type === 'element') return node.children.map(textOf).join('');
  return '';
}

/** 给标准章节的 h2 加 data-label（样式里用 ::before 显示），不改动标题文字，因此不影响 heading id 和目录。 */
export function rehypeSectionLabels() {
  return (tree: Root) => {
    visit(tree, 'element', (node: Element) => {
      if (node.tagName !== 'h2') return;
      const label = sectionLabel(textOf(node));
      if (label) node.properties = { ...node.properties, dataLabel: label };
    });
  };
}
```

- [ ] **Step 5: 运行测试，确认通过**

Run: `npm test`
Expected: 全部 PASS。

- [ ] **Step 6: 把插件接入 Astro**

`astro.config.ts` 改为：
```ts
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { rehypeSectionLabels } from './src/lib/rehype-section-labels';

const site = process.env.SITE_URL ?? 'http://localhost:4321';
const base = process.env.SITE_BASE ?? '/';

export default defineConfig({
  site,
  base,
  trailingSlash: 'always',
  integrations: [mdx()],
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex, rehypeSectionLabels],
    shikiConfig: { themes: { light: 'github-light', dark: 'github-dark' } },
  },
});
```

- [ ] **Step 7: 构建**

Run: `npm run build`
Expected: 构建成功（正文渲染会在 Task 7 的 E2E 中验证）。

- [ ] **Step 8: Commit**

```bash
git add package.json package-lock.json astro.config.ts src/lib tests/unit
git commit -m "feat: markdown rendering with KaTeX and numbered section labels"
```

---

### Task 4: 基础布局、主题与阅读/自测开关

**Files:**
- Create: `src/styles/tokens.css`, `src/styles/global.css`, `src/layouts/BaseLayout.astro`, `src/components/layout/PrefsInit.astro`, `src/components/layout/Header.astro`, `src/components/layout/ModeToggle.astro`, `src/components/layout/ThemeToggle.astro`, `src/components/layout/reveal.ts`, `src/components/layout/theme.ts`, `playwright.config.ts`
- Modify: `src/pages/index.astro`, `package.json`（脚本）
- Test: `tests/e2e/prefs.spec.ts`

**Interfaces:**
- Consumes: `withBase`（Task 1）
- Produces:
  - `BaseLayout` props：`{ title: string; description?: string }`，默认插槽为页面正文
  - 约定：任何 `<details data-reveal>` 在阅读模式下展开、自测模式下折叠；`[data-mode-btn="read"|"test"]` 按钮切换模式；`[data-theme-toggle]` 切换主题
  - `reveal.ts`：`type Mode = 'read' | 'test'`、`getMode()`、`applyMode(mode)`、`setMode(mode)`、`initReveal()`；`theme.ts`：`initTheme()`
  - 全局 CSS 类：`.mono` `.muted` `.lead` `.crumb` `.chips` `.chip` `.badge` `.badge--warn` `.btn` `.btn--primary` `.seg` `.icon-btn` `.group__title` `.prose` `.answer`，以及 `h2[data-label]::before` 章节标签样式
  - npm 脚本 `test:e2e`

- [ ] **Step 1: 安装 Playwright，写配置**

```bash
npm install -D @playwright/test
npx playwright install chromium
npm pkg set scripts.test:e2e="playwright test"
```

`playwright.config.ts`:
```ts
import { defineConfig } from '@playwright/test';

const rawBase = process.env.SITE_BASE ?? '/';
const base = rawBase.endsWith('/') ? rawBase : `${rawBase}/`;
const origin = 'http://localhost:4321';

export default defineConfig({
  testDir: 'tests/e2e',
  fullyParallel: true,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? 'github' : 'list',
  use: { baseURL: `${origin}${base}`, trace: 'retain-on-failure' },
  projects: [
    { name: 'desktop', use: { browserName: 'chromium', viewport: { width: 1280, height: 800 } } },
    {
      name: 'mobile',
      use: { browserName: 'chromium', viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true, deviceScaleFactor: 3 },
    },
  ],
  webServer: {
    command: 'npm run preview',
    url: `${origin}${base}`,
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  },
});
```

- [ ] **Step 2: 写失败的 E2E 测试**

`tests/e2e/prefs.spec.ts`:
```ts
import { expect, test } from '@playwright/test';

test('mode toggle switches and persists across reloads', async ({ page }) => {
  await page.goto('./');
  const html = page.locator('html');
  await expect(html).toHaveAttribute('data-mode', 'read');
  await page.getByRole('button', { name: '自测' }).click();
  await expect(html).toHaveAttribute('data-mode', 'test');
  await page.reload();
  await expect(html).toHaveAttribute('data-mode', 'test');
  await expect(page.getByRole('button', { name: '自测' })).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('button', { name: '阅读' })).toHaveAttribute('aria-pressed', 'false');
});

test('theme toggle switches and persists across reloads', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light' });
  await page.goto('./');
  const html = page.locator('html');
  await expect(html).toHaveAttribute('data-theme', 'light');
  await page.getByRole('button', { name: '切换暗色主题' }).click();
  await expect(html).toHaveAttribute('data-theme', 'dark');
  await page.reload();
  await expect(html).toHaveAttribute('data-theme', 'dark');
});

test('theme follows the system preference on first visit', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto('./');
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
});
```

- [ ] **Step 3: 运行，确认失败**

Run: `npm run build && npm run test:e2e -- tests/e2e/prefs.spec.ts`
Expected: FAIL（首页还没有 `data-mode`、按钮）。

- [ ] **Step 4: 写样式**

`src/styles/tokens.css`:
```css
:root {
  --bg: #fcfcfd;
  --surface: #ffffff;
  --surface-2: #f6f8fa;
  --text: #1f2328;
  --text-2: #656d76;
  --border: #e3e5e8;
  --accent: #3b4fd8;
  --accent-soft: #eef2ff;
  --warn: #e5a000;
  --warn-bg: #fff8e6;
  --ask: #3b4fd8;
  --ask-bg: #f1f3ff;
  --ok: #1a7f37;
  --ok-bg: #effaf2;
  --mark: #ffe58a;
  --link-hl: #e5a000;
  --dot: #d0d7de;
  --font-sans: -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Noto Sans SC', 'Microsoft YaHei', sans-serif;
  --font-mono: 'SF Mono', 'JetBrains Mono', Menlo, Consolas, monospace;
  --radius: 8px;
  --content-w: 760px;
  color-scheme: light;
}

html[data-theme='dark'] {
  --bg: #0f1115;
  --surface: #161a20;
  --surface-2: #1c2129;
  --text: #e6e8eb;
  --text-2: #9aa4af;
  --border: #2a3038;
  --accent: #7c8cff;
  --accent-soft: rgba(124, 140, 255, 0.14);
  --warn: #f0b429;
  --warn-bg: rgba(240, 180, 41, 0.12);
  --ask: #7c8cff;
  --ask-bg: rgba(124, 140, 255, 0.12);
  --ok: #3fb950;
  --ok-bg: rgba(63, 185, 80, 0.12);
  --mark: rgba(255, 229, 138, 0.35);
  --link-hl: #f0b429;
  --dot: #2a3038;
  color-scheme: dark;
}
```

`src/styles/global.css`:
```css
*, *::before, *::after { box-sizing: border-box; }
html { background: var(--bg); color: var(--text); font-family: var(--font-sans); font-size: 16px; line-height: 1.7; -webkit-text-size-adjust: 100%; }
body { margin: 0; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
h1, h2, h3 { line-height: 1.3; letter-spacing: -0.01em; }
h1 { font-size: 1.9rem; margin: 0.4rem 0 0.6rem; }
[hidden] { display: none !important; }

.page { max-width: 1180px; margin: 0 auto; padding: 24px 20px 80px; }
.mono { font-family: var(--font-mono); }
.muted { color: var(--text-2); }
.lead { color: var(--text-2); margin-top: 0; }
.crumb { font-family: var(--font-mono); font-size: 0.78rem; color: var(--text-2); }
.crumb a { color: var(--text-2); }

.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip { font-family: var(--font-mono); font-size: 0.72rem; padding: 1px 7px; border-radius: 4px; background: var(--accent-soft); color: var(--accent); white-space: nowrap; }
.badge { font-size: 0.7rem; padding: 1px 8px; border-radius: 999px; border: 1px solid var(--border); color: var(--text-2); background: var(--surface-2); white-space: nowrap; }
.badge--warn { border-color: var(--warn); color: var(--warn); background: var(--warn-bg); }

.btn { font: inherit; font-size: 0.9rem; padding: 6px 16px; border-radius: var(--radius); border: 1px solid var(--border); background: var(--surface); color: var(--text); cursor: pointer; }
.btn--primary { background: var(--accent); border-color: var(--accent); color: #fff; }
.seg { display: inline-flex; border: 1px solid var(--border); border-radius: 999px; overflow: hidden; flex-shrink: 0; }
.seg button { font: inherit; font-size: 0.8rem; padding: 3px 12px; border: 0; background: transparent; color: var(--text); cursor: pointer; }
.seg button[aria-pressed='true'] { background: var(--accent); color: #fff; }
.icon-btn { font-size: 1rem; width: 32px; height: 32px; flex-shrink: 0; border-radius: 999px; border: 1px solid var(--border); background: var(--surface); color: var(--text); cursor: pointer; }

h2[data-label] { font-size: 1.2rem; margin: 2.4rem 0 0.8rem; scroll-margin-top: 72px; }
h2[data-label]::before { content: attr(data-label); display: block; font-family: var(--font-mono); font-size: 0.68rem; font-weight: 500; letter-spacing: 0.12em; text-transform: uppercase; color: var(--accent); margin-bottom: 2px; }
.group__title { font-family: var(--font-mono); font-size: 0.72rem; font-weight: 500; letter-spacing: 0.12em; text-transform: uppercase; color: var(--text-2); margin: 1.8rem 0 0.7rem; }

mark { background: linear-gradient(transparent 58%, var(--mark) 58%); color: inherit; padding: 0 1px; }
details > summary { cursor: pointer; }

.prose code:not(pre code), .answer code:not(pre code) { font-family: var(--font-mono); font-size: 0.85em; padding: 1px 5px; border-radius: 4px; background: var(--accent-soft); color: var(--accent); }
.prose pre, .answer pre { font-family: var(--font-mono); font-size: 0.82rem; line-height: 1.6; padding: 12px 14px; border-radius: var(--radius); border: 1px solid var(--border); background: var(--surface-2); overflow-x: auto; }
.katex-display { overflow-x: auto; overflow-y: hidden; padding: 4px 0; }
html[data-theme='dark'] .astro-code,
html[data-theme='dark'] .astro-code span { color: var(--shiki-dark) !important; background-color: var(--shiki-dark-bg) !important; }
```

- [ ] **Step 5: 写布局与头部组件**

`src/components/layout/PrefsInit.astro`（在首屏绘制前应用偏好，避免闪烁）:
```astro
<script is:inline>
  (function () {
    var root = document.documentElement;
    try {
      root.dataset.mode = localStorage.getItem('llmk:mode') === 'test' ? 'test' : 'read';
      var theme = localStorage.getItem('llmk:theme');
      if (theme !== 'light' && theme !== 'dark') {
        theme = window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
      }
      root.dataset.theme = theme;
    } catch (e) {}
  })();
</script>
```

`src/components/layout/reveal.ts`:
```ts
export type Mode = 'read' | 'test';
const MODE_KEY = 'llmk:mode';

export function getMode(): Mode {
  return document.documentElement.dataset.mode === 'test' ? 'test' : 'read';
}

/** 阅读模式展开、自测模式折叠所有 details[data-reveal]，并同步开关按钮状态。 */
export function applyMode(mode: Mode): void {
  document.documentElement.dataset.mode = mode;
  document.querySelectorAll<HTMLDetailsElement>('details[data-reveal]').forEach((d) => {
    d.open = mode === 'read';
  });
  document.querySelectorAll<HTMLElement>('[data-mode-btn]').forEach((b) => {
    b.setAttribute('aria-pressed', String(b.dataset.modeBtn === mode));
  });
}

export function setMode(mode: Mode): void {
  try {
    localStorage.setItem(MODE_KEY, mode);
  } catch {
    /* 隐私模式下忽略 */
  }
  applyMode(mode);
}

export function initReveal(): void {
  applyMode(getMode());
  document.querySelectorAll<HTMLElement>('[data-mode-btn]').forEach((b) => {
    b.addEventListener('click', () => setMode(b.dataset.modeBtn === 'test' ? 'test' : 'read'));
  });
}
```

`src/components/layout/theme.ts`:
```ts
const THEME_KEY = 'llmk:theme';

export function initTheme(): void {
  const root = document.documentElement;
  document.querySelectorAll<HTMLButtonElement>('[data-theme-toggle]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const next = root.dataset.theme === 'dark' ? 'light' : 'dark';
      root.dataset.theme = next;
      try {
        localStorage.setItem(THEME_KEY, next);
      } catch {
        /* 隐私模式下忽略 */
      }
    });
  });
}
```

`src/components/layout/ModeToggle.astro`:
```astro
<div class="seg" role="group" aria-label="模式">
  <button type="button" data-mode-btn="read" aria-pressed="true">阅读</button>
  <button type="button" data-mode-btn="test" aria-pressed="false">自测</button>
</div>
```

`src/components/layout/ThemeToggle.astro`:
```astro
<button type="button" class="icon-btn" data-theme-toggle aria-label="切换暗色主题">◐</button>
```

`src/components/layout/Header.astro`:
```astro
---
import { withBase } from '@/lib/url';
import ModeToggle from './ModeToggle.astro';
import ThemeToggle from './ThemeToggle.astro';
---
<header class="site-header">
  <div class="site-header__inner">
    <a class="brand" href={withBase()}>LLM<span class="brand__dim">//</span>面试复习</a>
    <nav class="site-nav" aria-label="主导航">
      <a href={withBase('quiz/')}>题库</a>
    </nav>
    <form class="site-search" action={withBase('search/')} method="get" role="search">
      <input type="search" name="q" placeholder="搜索知识点 / 题目…" aria-label="搜索" />
    </form>
    <a class="site-search-link" href={withBase('search/')} aria-label="搜索">🔍</a>
    <ModeToggle />
    <ThemeToggle />
  </div>
</header>

<style>
  .site-header { position: sticky; top: 0; z-index: 10; background: color-mix(in srgb, var(--bg) 88%, transparent); backdrop-filter: blur(8px); border-bottom: 1px solid var(--border); }
  .site-header__inner { max-width: 1180px; margin: 0 auto; padding: 10px 20px; display: flex; align-items: center; gap: 14px; }
  .brand { font-weight: 700; color: var(--text); white-space: nowrap; }
  .brand:hover { text-decoration: none; }
  .brand__dim { color: var(--accent); font-family: var(--font-mono); margin: 0 2px; }
  .site-nav { display: flex; gap: 12px; font-size: 0.9rem; white-space: nowrap; }
  .site-search { margin-left: auto; }
  .site-search input { font: inherit; font-size: 0.85rem; width: 220px; padding: 5px 10px; border-radius: var(--radius); border: 1px solid var(--border); background: var(--surface-2); color: var(--text); }
  .site-search-link { display: none; margin-left: auto; }
  @media (max-width: 720px) {
    .site-header__inner { gap: 10px; padding: 8px 14px; }
    .site-search { display: none; }
    .site-search-link { display: inline; }
  }
</style>
```

`src/layouts/BaseLayout.astro`:
```astro
---
import 'katex/dist/katex.min.css';
import '@/styles/tokens.css';
import '@/styles/global.css';
import PrefsInit from '@/components/layout/PrefsInit.astro';
import Header from '@/components/layout/Header.astro';

interface Props {
  title: string;
  description?: string;
}
const SITE_NAME = 'LLM 面试复习';
const { title, description = 'LLM Research Scientist 面试快速复习' } = Astro.props;
const fullTitle = title === SITE_NAME ? title : `${title} · ${SITE_NAME}`;
---
<!doctype html>
<html lang="zh-CN" data-mode="read" data-theme="light">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <meta name="description" content={description} />
    <title>{fullTitle}</title>
    <PrefsInit />
  </head>
  <body>
    <Header />
    <main class="page"><slot /></main>
    <script>
      import { initReveal } from '@/components/layout/reveal';
      import { initTheme } from '@/components/layout/theme';
      initReveal();
      initTheme();
    </script>
  </body>
</html>
```

`src/pages/index.astro`（Task 5 会替换）:
```astro
---
import BaseLayout from '@/layouts/BaseLayout.astro';
import { loadSite } from '@/lib/site';
const site = await loadSite();
---
<BaseLayout title="LLM 面试复习">
  <h1>LLM Research Scientist 面试复习</h1>
  <p class="muted mono">{site.modules.length} modules · {site.topics.length} topics</p>
</BaseLayout>
```

- [ ] **Step 6: 运行，确认通过**

Run: `npm run build && npm run test:e2e -- tests/e2e/prefs.spec.ts`
Expected: 6 passed（3 个测试 × desktop/mobile）。

- [ ] **Step 7: Commit**

```bash
git add package.json package-lock.json playwright.config.ts src tests/e2e
git commit -m "feat: base layout, theme and read/test mode toggles"
```

---

### Task 5: 首页（分组卡片墙）

**Files:**
- Create: `src/components/home/ModuleTile.astro`
- Modify: `src/pages/index.astro`（整体替换）
- Test: `tests/e2e/home.spec.ts`

**Interfaces:**
- Consumes: `loadSite()`、`Site.moduleStats`、`Site.moduleHasContent`、`GROUPS`、`withBase`、`BaseLayout`
- Produces: 首页 DOM 约定：每个分组 `section[data-group]`；每个模块卡 `[data-module="<id>"]`，有内容时是 `<a>`，否则是 `<div>` 并含"待补充"徽标

- [ ] **Step 1: 写失败的 E2E 测试**

`tests/e2e/home.spec.ts`:
```ts
import { expect, test } from '@playwright/test';

test('home shows 22 modules in 5 groups', async ({ page }) => {
  await page.goto('./');
  await expect(page.locator('section[data-group]')).toHaveCount(5);
  await expect(page.locator('[data-module]')).toHaveCount(22);
  await expect(page.locator('section[data-group="foundations"] h2')).toHaveText('基础层');
});

test('module with content is a link with stats', async ({ page }) => {
  await page.goto('./');
  const tile = page.locator('a[data-module="transformer"]');
  await expect(tile).toBeVisible();
  await expect(tile).toHaveAttribute('href', /transformer\/$/);
  await expect(tile).toContainText('1 个知识点 · 5 题');
});

test('module without content is greyed out and not a link', async ({ page }) => {
  await page.goto('./');
  const tile = page.locator('[data-module="rl-gym"]');
  await expect(tile).toContainText('待补充');
  await expect(page.locator('a[data-module="rl-gym"]')).toHaveCount(0);
});
```

- [ ] **Step 2: 运行，确认失败**

Run: `npm run build && npm run test:e2e -- tests/e2e/home.spec.ts`
Expected: FAIL（还没有 `section[data-group]`）。

- [ ] **Step 3: 实现**

`src/components/home/ModuleTile.astro`:
```astro
---
import type { ModuleData } from '@/lib/types';
import { withBase } from '@/lib/url';

interface Props {
  module: ModuleData;
  topics: number;
  questions: number;
  hasContent: boolean;
}
const { module: m, topics, questions, hasContent } = Astro.props;
const Tag = hasContent ? 'a' : 'div';
---
<Tag
  class:list={['tile', `tile--${m.group}`, { 'tile--empty': !hasContent }]}
  href={hasContent ? withBase(`${m.id}/`) : undefined}
  data-module={m.id}
>
  <div class="tile__head">
    <span class="tile__name">{m.name}</span>
    {!hasContent && <span class="badge">待补充</span>}
  </div>
  <div class="tile__meta mono">{topics} 个知识点 · {questions} 题</div>
  <div class="chips">{m.highlights.map((h) => <span class="chip">{h}</span>)}</div>
</Tag>

<style>
  .tile { display: block; border: 1px solid var(--border); border-left: 3px solid var(--g, var(--accent)); border-radius: var(--radius); padding: 12px 14px; background: var(--surface); color: var(--text); transition: transform 0.15s, box-shadow 0.15s; }
  a.tile:hover { text-decoration: none; transform: translateY(-2px); box-shadow: 0 4px 14px rgb(0 0 0 / 0.06); }
  .tile--empty { opacity: 0.55; }
  .tile__head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .tile__name { font-weight: 600; }
  .tile__meta { font-size: 0.72rem; color: var(--text-2); margin: 2px 0 8px; }
  .tile--foundations { --g: #5b8def; }
  .tile--models { --g: #e8913a; }
  .tile--post-training { --g: #47b881; }
  .tile--inference-apps { --g: #b36ae2; }
  .tile--cross-cutting { --g: #8a8a8e; }
</style>
```

`src/pages/index.astro`:
```astro
---
import BaseLayout from '@/layouts/BaseLayout.astro';
import ModuleTile from '@/components/home/ModuleTile.astro';
import { loadSite } from '@/lib/site';
import { GROUPS } from '@/lib/types';

const site = await loadSite();
const totalQuestions = site.topics.reduce((n, t) => n + t.questions.length, 0);
---
<BaseLayout title="LLM 面试复习">
  <section class="hero">
    <h1>LLM Research Scientist 面试复习</h1>
    <p class="muted mono">{site.modules.length} modules · {site.topics.length} topics · {totalQuestions} questions</p>
  </section>
  {
    GROUPS.map((g) => (
      <section class="group" data-group={g.id}>
        <h2 class="group__title">{g.name}</h2>
        <div class="tiles">
          {site.modules
            .filter((m) => m.group === g.id)
            .map((m) => {
              const s = site.moduleStats(m.id);
              return <ModuleTile module={m} topics={s.topics} questions={s.questions} hasContent={site.moduleHasContent(m.id)} />;
            })}
        </div>
      </section>
    ))
  }
</BaseLayout>

<style>
  .hero { margin-bottom: 0.5rem; }
  .tiles { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
  @media (max-width: 960px) { .tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 600px) { .tiles { grid-template-columns: minmax(0, 1fr); } }
</style>
```

- [ ] **Step 4: 运行，确认通过**

Run: `npm run build && npm run test:e2e -- tests/e2e/home.spec.ts tests/e2e/prefs.spec.ts`
Expected: 全部 passed。

- [ ] **Step 5: Commit**

```bash
git add src tests/e2e
git commit -m "feat: home page knowledge map"
```

---

### Task 6: 模块页与知识点卡片

**Files:**
- Create: `src/components/card/TopicCard.astro`, `src/pages/[module]/index.astro`
- Test: `tests/e2e/module.spec.ts`

**Interfaces:**
- Consumes: `loadSite()`、`Site.topicsByModule`、`Site.codingTopics`、`hasCoding`、`renderInline`、`CODING_MODULE`、`withBase`
- Produces: 路由 `/<module>/`（仅对 `moduleHasContent` 为真的模块生成）；卡片 DOM `article[data-topic="<id>"]`，要点在 `details.kp[data-reveal]` 中

- [ ] **Step 1: 写失败的 E2E 测试**

`tests/e2e/module.spec.ts`:
```ts
import { expect, test } from '@playwright/test';

test('module page lists topic cards', async ({ page }) => {
  await page.goto('transformer/');
  await expect(page.getByRole('heading', { level: 1, name: 'Transformer 架构' })).toBeVisible();
  const card = page.locator('article[data-topic="attention-variants"]');
  await expect(card).toBeVisible();
  await expect(card).toContainText('5 道面试题 · 含手撕');
  await expect(card.getByRole('link', { name: 'MHA / MQA / GQA / MLA' })).toHaveAttribute('href', /transformer\/attention-variants\/$/);
});

test('read mode shows key points; test mode hides them until clicked', async ({ page }) => {
  await page.goto('transformer/');
  const card = page.locator('article[data-topic="attention-variants"]');
  const points = card.locator('.kp ul');
  await expect(points).toBeVisible();
  await expect(card.locator('.card__summary')).toBeVisible();

  await page.getByRole('button', { name: '自测' }).click();
  await expect(points).toBeHidden();
  await expect(card.locator('.card__summary')).toBeHidden();
  await card.getByText('点击显示要点').click();
  await expect(points).toBeVisible();
});

test('coding module aggregates topics that contain 手撕 questions', async ({ page }) => {
  await page.goto('coding/');
  await expect(page.getByRole('heading', { name: '其他模块中的手撕' })).toBeVisible();
  await expect(page.locator('article[data-topic="attention-variants"]')).toBeVisible();
});
```

- [ ] **Step 2: 运行，确认失败**

Run: `npm run build && npm run test:e2e -- tests/e2e/module.spec.ts`
Expected: FAIL（404）。

- [ ] **Step 3: 实现**

`src/components/card/TopicCard.astro`:
```astro
---
import type { TopicData } from '@/lib/types';
import { withBase } from '@/lib/url';
import { renderInline } from '@/lib/markdown';
import { hasCoding } from '@/lib/site-model';

interface Props {
  topic: TopicData;
}
const { topic: t } = Astro.props;
const href = withBase(`${t.module}/${t.id}/`);
const points = await Promise.all(t.keyPoints.map(renderInline));
---
<article class="card" data-topic={t.id}>
  <h3 class="card__title"><a href={href}>{t.title}</a></h3>
  <p class="card__summary">{t.summary}</p>
  <details class="kp" data-reveal open>
    <summary>
      <span class="kp__prompt">它是什么？为什么用？代价是什么？</span>
      <span class="kp__show">点击显示要点</span>
    </summary>
    <ul>{points.map((p) => <li set:html={p} />)}</ul>
  </details>
  <div class="card__foot mono">
    <span>{t.questions.length} 道面试题{hasCoding(t) && ' · 含手撕'}</span>
    <a href={href}>详解 →</a>
  </div>
</article>

<style>
  .card { display: flex; flex-direction: column; gap: 6px; border: 1px solid var(--border); border-left: 3px solid var(--accent); border-radius: var(--radius); padding: 14px 16px; background: var(--surface); }
  .card__title { margin: 0; font-size: 1.05rem; }
  .card__title a { color: var(--text); }
  .card__summary { margin: 0; color: var(--text-2); font-size: 0.92rem; }
  .kp ul { margin: 4px 0 0 1.1em; padding: 0; font-size: 0.92rem; }
  .kp > summary { list-style: none; background: var(--surface-2); border-radius: 6px; padding: 10px; text-align: center; color: var(--text-2); font-size: 0.88rem; }
  .kp > summary::-webkit-details-marker { display: none; }
  .kp__show { display: block; color: var(--accent); font-weight: 600; margin-top: 2px; }
  .kp[open] .kp__show { display: none; }
  :global(html[data-mode='read']) .kp > summary { display: none; }
  :global(html[data-mode='test']) .card__summary { display: none; }
  .card__foot { margin-top: auto; display: flex; justify-content: space-between; gap: 8px; font-size: 0.72rem; color: var(--text-2); border-top: 1px dashed var(--border); padding-top: 6px; }
</style>
```

`src/pages/[module]/index.astro`:
```astro
---
import BaseLayout from '@/layouts/BaseLayout.astro';
import TopicCard from '@/components/card/TopicCard.astro';
import { loadSite } from '@/lib/site';
import { CODING_MODULE } from '@/lib/types';
import { withBase } from '@/lib/url';

export async function getStaticPaths() {
  const site = await loadSite();
  return site.modules.filter((m) => site.moduleHasContent(m.id)).map((m) => ({ params: { module: m.id } }));
}

const site = await loadSite();
const m = site.getModule(Astro.params.module!);
const own = site.topicsByModule.get(m.id) ?? [];
const aggregated = m.id === CODING_MODULE ? site.codingTopics : [];
---
<BaseLayout title={m.name} description={m.description}>
  <nav class="crumb"><a href={withBase()}>首页</a> / {m.name}</nav>
  <h1>{m.name}</h1>
  <p class="lead">{m.description}</p>
  {own.length > 0 && <div class="cards">{own.map((t) => <TopicCard topic={t} />)}</div>}
  {
    aggregated.length > 0 && (
      <section>
        <h2 class="group__title">其他模块中的手撕</h2>
        <div class="cards">{aggregated.map((t) => <TopicCard topic={t} />)}</div>
      </section>
    )
  }
</BaseLayout>

<style>
  .cards { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
  @media (max-width: 760px) { .cards { grid-template-columns: minmax(0, 1fr); } }
</style>
```

- [ ] **Step 4: 运行，确认通过**

Run: `npm run build && npm run test:e2e -- tests/e2e/module.spec.ts`
Expected: 6 passed。

- [ ] **Step 5: Commit**

```bash
git add src tests/e2e
git commit -m "feat: module pages with topic cards and coding aggregation"
```

---

### Task 7: 详解页

**Files:**
- Create: `src/lib/format.ts`, `src/lib/graph.ts`, `src/components/content/Callout.astro`, `src/components/content/StatCards.astro`, `src/components/content/QuestionItem.astro`, `src/components/content/Toc.astro`, `src/components/content/RelatedGraph.astro`, `src/pages/[module]/[topic].astro`
- Modify: `src/content/topics/transformer/attention-variants.mdx`（推导章节末尾加一个 Callout）
- Test: `tests/unit/format.test.ts`, `tests/unit/graph.test.ts`, `tests/e2e/topic.spec.ts`

**Interfaces:**
- Consumes: `loadSite()`、`renderMarkdown`、`renderInline`、`OVERVIEW`/`INTERVIEW`/`REFERENCES`/`formatLabel`/`findSection`/`TocItem`、`TYPE_KEYS`、`withBase`
- Produces:
  - `formatMonth(d: Date): string`（`'2026-12'`）
  - `starLayout(n: number, cx: number, cy: number, rx: number, ry?: number): { x: number; y: number }[]`；`truncate(s: string, max: number): string`
  - `<Callout type?="warn"|"ask"|"ok" title?>`（MDX 中通过 `import Callout from '@/components/content/Callout.astro'` 使用）
  - `<StatCards stats={Stat[]} />`
  - `<QuestionItem question topicId topicTitle moduleId showSource? />`，DOM：`.qi[data-qid][data-module][data-type][data-text]`，答案在 `details.qi__answer[data-reveal]` 中；Task 8/9 复用
  - 路由 `/<module>/<topic>/`；正文容器带 `data-pagefind-body`（Task 10 搜索索引用）

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/format.test.ts`:
```ts
import { describe, expect, it } from 'vitest';
import { formatMonth } from '../../src/lib/format';

describe('formatMonth', () => {
  it('formats a YAML date as YYYY-MM', () => {
    expect(formatMonth(new Date('2026-12-14T00:00:00Z'))).toBe('2026-12');
    expect(formatMonth(new Date('2027-03-01T00:00:00Z'))).toBe('2027-03');
  });
});
```

`tests/unit/graph.test.ts`:
```ts
import { describe, expect, it } from 'vitest';
import { starLayout, truncate } from '../../src/lib/graph';

describe('starLayout', () => {
  it('returns no points for zero nodes', () => {
    expect(starLayout(0, 0, 0, 10)).toEqual([]);
  });
  it('places a single node straight above the center', () => {
    expect(starLayout(1, 50, 50, 20, 10)).toEqual([{ x: 50, y: 40 }]);
  });
  it('spreads nodes evenly clockwise from the top', () => {
    expect(starLayout(4, 0, 0, 10)).toEqual([
      { x: 0, y: -10 },
      { x: 10, y: 0 },
      { x: 0, y: 10 },
      { x: -10, y: 0 },
    ]);
  });
});

describe('truncate', () => {
  it('keeps short strings', () => {
    expect(truncate('KV cache', 10)).toBe('KV cache');
  });
  it('cuts long strings and appends an ellipsis, counting CJK characters as one', () => {
    expect(truncate('多头注意力机制的变体', 5)).toBe('多头注意…');
  });
});
```

- [ ] **Step 2: 运行，确认失败**

Run: `npm test`
Expected: FAIL，无法解析 `format` / `graph`。

- [ ] **Step 3: 实现 `format.ts` 与 `graph.ts`**

`src/lib/format.ts`:
```ts
/** YAML 日期（UTC 零点）→ 'YYYY-MM' */
export function formatMonth(d: Date): string {
  return `${d.getUTCFullYear()}-${String(d.getUTCMonth() + 1).padStart(2, '0')}`;
}
```

`src/lib/graph.ts`:
```ts
export interface Point {
  x: number;
  y: number;
}

const round = (v: number): number => Math.round(v * 100) / 100 || 0; // `|| 0` 把 -0 变成 0

/** n 个点均匀分布在椭圆上，从正上方开始顺时针。 */
export function starLayout(n: number, cx: number, cy: number, rx: number, ry: number = rx): Point[] {
  return Array.from({ length: n }, (_, i) => {
    const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
    return { x: round(cx + rx * Math.cos(a)), y: round(cy + ry * Math.sin(a)) };
  });
}

/** 按字符（而非 UTF-16 单元）截断，超长时以 … 结尾，总长度不超过 max。 */
export function truncate(s: string, max: number): string {
  const chars = Array.from(s);
  return chars.length <= max ? s : `${chars.slice(0, max - 1).join('')}…`;
}
```

- [ ] **Step 4: 运行，确认通过**

Run: `npm test`
Expected: 全部 PASS。

- [ ] **Step 5: 写失败的 E2E 测试**

`tests/e2e/topic.spec.ts`:
```ts
import { expect, test } from '@playwright/test';

const URL = 'transformer/attention-variants/';

test('topic page shows header, badges and freshness', async ({ page }) => {
  await page.goto(URL);
  await expect(page.getByRole('heading', { level: 1, name: 'MHA / MQA / GQA / MLA' })).toBeVisible();
  await expect(page.getByText('未审核', { exact: true })).toBeVisible();
  await expect(page.locator('.topic-meta')).toContainText('内容更新于 2026-12');
});

test('body sections get numbered labels and math renders', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('h2[data-label="01 // intuition"]')).toHaveText('直觉');
  await expect(page.locator('h2[data-label="03 // derivation"]')).toHaveText('推导');
  expect(await page.locator('.katex').count()).toBeGreaterThan(3);
  await expect(page.locator('.callout--warn')).toBeVisible();
});

test('toc links to all sections', async ({ page }) => {
  await page.goto(URL);
  const toc = page.locator('nav.toc');
  for (const id of ['overview', 'interview', 'references']) {
    await expect(toc.locator(`a[href="#${id}"]`)).toHaveCount(1);
  }
  await expect(toc.locator('a', { hasText: '直觉' })).toHaveCount(1);
});

test('interview answers follow the read/test mode', async ({ page }) => {
  await page.goto(URL);
  const first = page.locator('#interview .qi__answer').first();
  await expect(first).toHaveAttribute('open', '');
  await page.getByRole('button', { name: '自测' }).click();
  await expect(first).not.toHaveAttribute('open', '');
  await expect(page.locator('#interview .qi')).toHaveCount(5);
});

test('references link to arXiv', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#references a[href="https://arxiv.org/abs/2305.13245"]')).toHaveCount(1);
});
```

- [ ] **Step 6: 运行，确认失败**

Run: `npm run build && npm run test:e2e -- tests/e2e/topic.spec.ts`
Expected: FAIL（404）。

- [ ] **Step 7: 实现内容组件**

`src/components/content/Callout.astro`:
```astro
---
interface Props {
  type?: 'warn' | 'ask' | 'ok';
  title?: string;
}
const META = {
  warn: { icon: '⚠️', title: '易错' },
  ask: { icon: '💡', title: '追问' },
  ok: { icon: '✓', title: '结论' },
} as const;
const { type = 'ok', title } = Astro.props;
const meta = META[type];
---
<aside class={`callout callout--${type}`} role="note">
  <div class="callout__title"><span aria-hidden="true">{meta.icon}</span> {title ?? meta.title}</div>
  <div class="callout__body"><slot /></div>
</aside>

<style>
  .callout { border-left: 3px solid var(--c); background: var(--c-bg); border-radius: 0 var(--radius) var(--radius) 0; padding: 8px 14px; margin: 1rem 0; font-size: 0.94rem; }
  .callout--warn { --c: var(--warn); --c-bg: var(--warn-bg); }
  .callout--ask { --c: var(--ask); --c-bg: var(--ask-bg); }
  .callout--ok { --c: var(--ok); --c-bg: var(--ok-bg); }
  .callout__title { font-weight: 600; color: var(--c); font-size: 0.85rem; }
  .callout__body :global(p) { margin: 0.3rem 0; }
</style>
```

`src/components/content/StatCards.astro`:
```astro
---
import type { Stat } from '@/lib/types';
interface Props {
  stats: Stat[];
}
const { stats } = Astro.props;
---
{
  stats.length > 0 && (
    <div class="stats">
      {stats.map((s) => (
        <div class="stat">
          <div class="stat__v mono">{s.value}</div>
          <div class="stat__l">{s.label}</div>
        </div>
      ))}
    </div>
  )
}

<style>
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 0.8rem 0; }
  .stat { border: 1px solid var(--border); border-top: 3px solid var(--accent); border-radius: var(--radius); padding: 8px 12px; background: var(--surface); }
  .stat__v { font-size: 1.4rem; font-weight: 700; color: var(--accent); line-height: 1.3; }
  .stat__l { font-size: 0.75rem; color: var(--text-2); }
  @media (max-width: 600px) {
    .stats { display: flex; overflow-x: auto; scroll-snap-type: x mandatory; }
    .stat { flex: 0 0 70%; scroll-snap-align: start; }
  }
</style>
```

`src/components/content/QuestionItem.astro`:
```astro
---
import { TYPE_KEYS, type QuestionData } from '@/lib/types';
import { renderInline, renderMarkdown } from '@/lib/markdown';
import { withBase } from '@/lib/url';

interface Props {
  question: QuestionData;
  topicId: string;
  topicTitle: string;
  moduleId: string;
  showSource?: boolean;
}
const { question: q, topicId, topicTitle, moduleId, showSource = false } = Astro.props;
const qHtml = await renderInline(q.q);
const answer = await renderMarkdown(q.a);
const text = `${q.q} ${topicTitle}`.toLowerCase();
---
<div class="qi" data-qid={q.id} data-module={moduleId} data-type={q.type} data-text={text}>
  <div class="qi__head">
    <span class={`chip qi__type qi__type--${TYPE_KEYS[q.type]}`}>{q.type}</span>
    <span class="qi__q" set:html={qHtml} />
  </div>
  <details class="qi__answer" data-reveal open>
    <summary>显示答案</summary>
    <div class="answer" set:html={answer} />
    {showSource && <a class="qi__src mono" href={withBase(`${moduleId}/${topicId}/`)}>去知识点详解 · {topicTitle} →</a>}
  </details>
</div>

<style>
  .qi { border: 1px solid var(--border); border-radius: var(--radius); padding: 10px 14px; margin: 10px 0; background: var(--surface); }
  .qi__head { display: flex; gap: 8px; align-items: baseline; }
  .qi__type { flex-shrink: 0; }
  .qi__type--calc { background: var(--warn-bg); color: var(--warn); }
  .qi__type--compare { background: var(--ok-bg); color: var(--ok); }
  .qi__type--open { background: var(--surface-2); color: var(--text-2); }
  .qi__type--code { background: #1f2328; color: #fff; }
  .qi__q { font-weight: 600; }
  .qi__answer > summary { font-size: 0.8rem; color: var(--accent); margin-top: 6px; }
  .qi__answer[open] > summary { color: var(--text-2); }
  .answer { font-size: 0.94rem; border-top: 1px dashed var(--border); margin-top: 6px; padding-top: 4px; }
  .qi__src { display: inline-block; font-size: 0.75rem; margin-top: 4px; }
</style>
```

`src/components/content/Toc.astro`:
```astro
---
import type { TocItem } from '@/lib/sections';
interface Props {
  items: TocItem[];
}
const { items } = Astro.props;
---
<nav class="toc" aria-label="目录">
  <details class="toc__box" open>
    <summary class="mono">目录</summary>
    <ol>
      {
        items.map((i) => (
          <li>
            <a href={`#${i.id}`} data-toc-link={i.id}>
              {i.n && <span class="toc__n mono">{i.n}</span>}
              {i.title}
            </a>
          </li>
        ))
      }
    </ol>
  </details>
</nav>

<script>
  const box = document.querySelector<HTMLDetailsElement>('.toc__box');
  if (box && window.matchMedia('(max-width: 960px)').matches) box.open = false;
  const links = new Map<string, HTMLElement>();
  document.querySelectorAll<HTMLElement>('[data-toc-link]').forEach((a) => links.set(a.dataset.tocLink!, a));
  const observer = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        links.forEach((a) => a.classList.remove('is-active'));
        links.get(e.target.id)?.classList.add('is-active');
      }
    },
    { rootMargin: '-80px 0px -70% 0px' },
  );
  links.forEach((_, id) => {
    const el = document.getElementById(id);
    if (el) observer.observe(el);
  });
</script>

<style>
  .toc { position: sticky; top: 72px; font-size: 0.85rem; }
  .toc__box > summary { font-size: 0.72rem; letter-spacing: 0.12em; color: var(--text-2); text-transform: uppercase; }
  .toc ol { list-style: none; margin: 6px 0 0; padding: 0 0 0 10px; border-left: 2px solid var(--border); }
  .toc li { margin: 4px 0; }
  .toc a { color: var(--text-2); }
  .toc a.is-active { color: var(--accent); font-weight: 600; }
  .toc__n { font-size: 0.7rem; margin-right: 6px; opacity: 0.7; }
  @media (max-width: 960px) {
    .toc { position: static; border: 1px solid var(--border); border-radius: var(--radius); padding: 8px 12px; background: var(--surface); }
  }
</style>
```

`src/components/content/RelatedGraph.astro`:
```astro
---
import { starLayout, truncate } from '@/lib/graph';
interface Props {
  center: string;
  nodes: { title: string; href: string }[];
}
const { center, nodes } = Astro.props;
const W = 640;
const H = 280;
const CX = W / 2;
const CY = H / 2;
const pts = starLayout(nodes.length, CX, CY, 230, 100);
---
<svg class="rg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${center} 的相关知识点`}>
  {pts.map((p) => <line x1={CX} y1={CY} x2={p.x} y2={p.y} class="rg__edge" />)}
  <rect x={CX - 80} y={CY - 18} width="160" height="36" rx="18" class="rg__center" />
  <text x={CX} y={CY + 5} text-anchor="middle" class="rg__center-t">{truncate(center, 12)}</text>
  {
    nodes.map((n, i) => (
      <a href={n.href}>
        <rect x={pts[i].x - 70} y={pts[i].y - 15} width="140" height="30" rx="15" class="rg__node" />
        <text x={pts[i].x} y={pts[i].y + 5} text-anchor="middle" class="rg__t">
          {truncate(n.title, 10)}
        </text>
      </a>
    ))
  }
</svg>

<style>
  .rg { width: 100%; height: auto; border: 1px solid var(--border); border-radius: var(--radius); background-color: var(--surface); background-image: radial-gradient(var(--dot) 1px, transparent 1px); background-size: 12px 12px; }
  .rg__edge { stroke: var(--border); stroke-width: 1.5; }
  .rg__center { fill: var(--accent); }
  .rg__center-t { fill: #fff; font-size: 13px; font-weight: 600; }
  .rg__node { fill: var(--surface); stroke: var(--accent); stroke-width: 1.3; }
  .rg__t { fill: var(--text); font-size: 12px; }
  a:hover .rg__node { fill: var(--accent-soft); }
</style>
```

- [ ] **Step 8: 实现详解页**

`src/pages/[module]/[topic].astro`:
```astro
---
import { getEntry, render } from 'astro:content';
import BaseLayout from '@/layouts/BaseLayout.astro';
import StatCards from '@/components/content/StatCards.astro';
import QuestionItem from '@/components/content/QuestionItem.astro';
import Toc from '@/components/content/Toc.astro';
import RelatedGraph from '@/components/content/RelatedGraph.astro';
import { loadSite } from '@/lib/site';
import { renderInline } from '@/lib/markdown';
import { formatMonth } from '@/lib/format';
import { findSection, formatLabel, INTERVIEW, OVERVIEW, REFERENCES, type TocItem } from '@/lib/sections';
import { withBase } from '@/lib/url';

export async function getStaticPaths() {
  const site = await loadSite();
  return site.topics.map((t) => ({ params: { module: t.module, topic: t.id } }));
}

const site = await loadSite();
const t = site.getTopic(Astro.params.topic!);
const m = site.getModule(t.module);
const entry = await getEntry('topics', t.id);
if (!entry) throw new Error(`missing topic entry "${t.id}"`);
const { Content, headings } = await render(entry);
const points = await Promise.all(t.keyPoints.map(renderInline));
const related = t.related.map((id) => site.getTopic(id));

const tocItems: TocItem[] = [
  { id: OVERVIEW.key, title: OVERVIEW.title, n: OVERVIEW.n },
  ...headings.filter((h) => h.depth === 2).map((h) => ({ id: h.slug, title: h.text, n: findSection(h.text)?.n ?? null })),
  { id: INTERVIEW.key, title: INTERVIEW.title, n: INTERVIEW.n },
  ...(t.papers.length > 0 ? [{ id: REFERENCES.key, title: REFERENCES.title, n: REFERENCES.n }] : []),
  ...(related.length > 0 ? [{ id: 'related', title: '相关知识点', n: null }] : []),
];
---
<BaseLayout title={t.title} description={t.summary}>
  <div class="detail">
    <article class="article" data-pagefind-body>
      <nav class="crumb"><a href={withBase()}>首页</a> / <a href={withBase(`${m.id}/`)}>{m.name}</a></nav>
      <div class="title-row">
        <h1>{t.title}</h1>
        {!t.reviewed && <span class="badge badge--warn">未审核</span>}
      </div>
      <p class="topic-meta mono">{m.id} · {t.questions.length} questions · 内容更新于 {formatMonth(t.updated)}</p>

      <section id={OVERVIEW.key}>
        <h2 data-label={formatLabel(OVERVIEW)}>{OVERVIEW.title}</h2>
        <p class="lead">{t.summary}</p>
        <StatCards stats={t.stats} />
        <ul class="keypoints">{points.map((p) => <li set:html={p} />)}</ul>
      </section>

      <div class="prose"><Content /></div>

      <section id={INTERVIEW.key}>
        <h2 data-label={formatLabel(INTERVIEW)}>{INTERVIEW.title}</h2>
        {t.questions.map((q) => <QuestionItem question={q} topicId={t.id} topicTitle={t.title} moduleId={t.module} />)}
      </section>

      {
        t.papers.length > 0 && (
          <section id={REFERENCES.key}>
            <h2 data-label={formatLabel(REFERENCES)}>{REFERENCES.title}</h2>
            <ul class="papers">
              {t.papers.map((p) => {
                const href = p.arxiv ? `https://arxiv.org/abs/${p.arxiv}` : p.url;
                return (
                  <li>
                    {href ? <a href={href} rel="noopener">{p.title}</a> : p.title}
                    <span class="muted mono"> · {p.year}{p.arxiv && ` · arXiv:${p.arxiv}`}</span>
                  </li>
                );
              })}
            </ul>
          </section>
        )
      }

      {
        related.length > 0 && (
          <section id="related">
            <h2 class="group__title">相关知识点</h2>
            <RelatedGraph center={t.title} nodes={related.map((r) => ({ title: r.title, href: withBase(`${r.module}/${r.id}/`) }))} />
          </section>
        )
      }
    </article>
    <aside class="toc-col"><Toc items={tocItems} /></aside>
  </div>
</BaseLayout>

<style>
  .detail { display: grid; grid-template-columns: minmax(0, 1fr) 200px; gap: 48px; }
  .article { max-width: var(--content-w); min-width: 0; }
  .article section { scroll-margin-top: 72px; }
  .title-row { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  .title-row h1 { margin-bottom: 0.2rem; }
  .topic-meta { font-size: 0.75rem; color: var(--text-2); margin: 0 0 0.5rem; }
  .keypoints { padding-left: 1.2em; }
  .papers { padding-left: 1.2em; font-size: 0.92rem; }
  .prose :global(h2) { scroll-margin-top: 72px; }
  @media (max-width: 960px) {
    .detail { grid-template-columns: minmax(0, 1fr); gap: 16px; }
    .toc-col { order: -1; }
  }
</style>
```

- [ ] **Step 9: 在知识点里使用 Callout**

在 `src/content/topics/transformer/attention-variants.mdx` 的 frontmatter 结束线 `---` 之后、`## 直觉` 之前插入一行导入：
```mdx
import Callout from '@/components/content/Callout.astro';
```

在文件末尾（`推导` 章节最后一段之后）追加：
```mdx

<Callout type="warn">
$n_{kv}$ 指的是 **KV head 的数量**，不是 query head 的数量。用 GQA 的模型（例如 Llama 3 8B：32 个 query head、8 个 KV head）算显存时，最容易在这里代错。
</Callout>
```

- [ ] **Step 10: 运行，确认通过**

Run: `npm test && npm run build && npm run test:e2e -- tests/e2e/topic.spec.ts`
Expected: 全部 passed。

如果构建报 MDX 表达式错误（例如 `Could not parse expression with acorn`，指向 `$n_{kv}$` 里的花括号），说明当前 MDX 版本没有让 remark-math 先于 MDX 表达式解析。处理方式：把 MDX **正文**中数学公式里的 `{` `}` 写成 `\{` `\}`，并在 README 的写作约定里记录这一条（头部字段里的公式不受影响，因为它们走 `renderMarkdown`）。

- [ ] **Step 11: Commit**

```bash
git add src tests
git commit -m "feat: topic detail page with toc, interview questions and references"
```

---

### Task 8: Quiz 逻辑与题库模式

**Files:**
- Create: `src/lib/quiz.ts`, `src/components/quiz/bank.ts`, `src/pages/quiz/index.astro`
- Test: `tests/unit/quiz.test.ts`, `tests/e2e/quiz-bank.spec.ts`

**Interfaces:**
- Consumes: `loadSite()`、`QuestionItem`（Task 7）、`QUESTION_TYPES`
- Produces:
  - `QuizQuestion extends QuestionData { topicId; topicTitle; moduleId }`；`flattenQuestions(topics: TopicData[]): QuizQuestion[]`
  - `QuizFilter { modules?: readonly string[]; types?: readonly string[]; query?: string }`（空数组 = 不限）；`Filterable { moduleId; type; text }`；`matchesFilter(item: Filterable, f: QuizFilter): boolean`
  - `groupByType<T extends { type: QuestionType }>(qs: T[]): { type: QuestionType; questions: T[] }[]`
  - `Rng = () => number`；`shuffle<T>(items: readonly T[], rng?: Rng): T[]`；`Deck<T> { next(): T | null; readonly total: number; readonly position: number }`；`createDeck<T>(items: readonly T[], rng?: Rng): Deck<T>`
  - `initBank(root: HTMLElement): void`
  - quiz 页 DOM 约定：`[data-tab="bank"|"random"]` 标签按钮、`[data-panel="bank"|"random"]` 面板；`#bank-root` 内 `[data-bank-module]`、`[data-bank-search]`、`[data-bank-count]`、`[data-bank-group]`；题目节点 `.qi`（来自 QuestionItem）。Task 9 在 `[data-panel="random"]` 里实现随机模式，并以 `#bank-root .qi` 作为题目池。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/quiz.test.ts`:
```ts
import { describe, expect, it } from 'vitest';
import { createDeck, flattenQuestions, groupByType, matchesFilter, shuffle } from '../../src/lib/quiz';
import { makeQuestion, makeTopic } from './fixtures';

function seeded(seed: number): () => number {
  // mulberry32
  let a = seed;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

describe('flattenQuestions', () => {
  it('attaches topic and module info to each question', () => {
    const t = makeTopic({ id: 'gqa', title: 'GQA', module: 'transformer' });
    const qs = flattenQuestions([t]);
    expect(qs).toHaveLength(3);
    expect(qs[0]).toMatchObject({ id: 'q-1', topicId: 'gqa', topicTitle: 'GQA', moduleId: 'transformer' });
  });
});

describe('matchesFilter', () => {
  const item = { moduleId: 'transformer', type: '计算', text: 'kv cache 显存 gqa' };
  it('treats empty filters as match-all', () => {
    expect(matchesFilter(item, {})).toBe(true);
    expect(matchesFilter(item, { modules: [], types: [], query: '  ' })).toBe(true);
  });
  it('filters by module and type', () => {
    expect(matchesFilter(item, { modules: ['transformer'] })).toBe(true);
    expect(matchesFilter(item, { modules: ['inference'] })).toBe(false);
    expect(matchesFilter(item, { types: ['概念', '计算'] })).toBe(true);
    expect(matchesFilter(item, { types: ['手撕'] })).toBe(false);
  });
  it('matches the query case-insensitively', () => {
    expect(matchesFilter(item, { query: 'GQA' })).toBe(true);
    expect(matchesFilter(item, { query: '显存' })).toBe(true);
    expect(matchesFilter(item, { query: 'rope' })).toBe(false);
  });
});

describe('groupByType', () => {
  it('groups in canonical type order and drops empty groups', () => {
    const qs = [makeQuestion({ id: 'a', type: '手撕' }), makeQuestion({ id: 'b', type: '概念' }), makeQuestion({ id: 'c', type: '手撕' })];
    const groups = groupByType(qs);
    expect(groups.map((g) => g.type)).toEqual(['概念', '手撕']);
    expect(groups[1].questions.map((q) => q.id)).toEqual(['a', 'c']);
  });
});

describe('shuffle', () => {
  it('returns a permutation without mutating the input', () => {
    const input = [1, 2, 3, 4, 5, 6];
    const out = shuffle(input, seeded(1));
    expect([...out].sort()).toEqual(input);
    expect(input).toEqual([1, 2, 3, 4, 5, 6]);
  });
  it('is deterministic for a given rng', () => {
    expect(shuffle([1, 2, 3, 4, 5], seeded(7))).toEqual(shuffle([1, 2, 3, 4, 5], seeded(7)));
  });
});

describe('createDeck', () => {
  it('yields every item exactly once and then null', () => {
    const deck = createDeck(['a', 'b', 'c', 'd'], seeded(3));
    expect(deck.total).toBe(4);
    const seen: string[] = [];
    for (let x = deck.next(); x !== null; x = deck.next()) seen.push(x);
    expect([...seen].sort()).toEqual(['a', 'b', 'c', 'd']);
    expect(deck.position).toBe(4);
    expect(deck.next()).toBeNull();
  });
  it('tracks the position of the current card', () => {
    const deck = createDeck([1, 2, 3]);
    expect(deck.position).toBe(0);
    deck.next();
    expect(deck.position).toBe(1);
  });
});
```

- [ ] **Step 2: 运行，确认失败**

Run: `npm test`
Expected: FAIL，无法解析 `quiz`。

- [ ] **Step 3: 实现 `quiz.ts`**

`src/lib/quiz.ts`:
```ts
import { QUESTION_TYPES, type QuestionData, type QuestionType, type TopicData } from './types';

export interface QuizQuestion extends QuestionData {
  topicId: string;
  topicTitle: string;
  moduleId: string;
}

export function flattenQuestions(topics: TopicData[]): QuizQuestion[] {
  return topics.flatMap((t) => t.questions.map((q) => ({ ...q, topicId: t.id, topicTitle: t.title, moduleId: t.module })));
}

/** 空数组或空字符串表示"不限" */
export interface QuizFilter {
  modules?: readonly string[];
  types?: readonly string[];
  query?: string;
}

export interface Filterable {
  moduleId: string;
  type: string;
  text: string;
}

export function matchesFilter(item: Filterable, f: QuizFilter): boolean {
  if (f.modules && f.modules.length > 0 && !f.modules.includes(item.moduleId)) return false;
  if (f.types && f.types.length > 0 && !f.types.includes(item.type)) return false;
  const q = (f.query ?? '').trim().toLowerCase();
  return q === '' || item.text.toLowerCase().includes(q);
}

export function groupByType<T extends { type: QuestionType }>(qs: T[]): { type: QuestionType; questions: T[] }[] {
  return QUESTION_TYPES.map((type) => ({ type, questions: qs.filter((q) => q.type === type) })).filter(
    (g) => g.questions.length > 0,
  );
}

export type Rng = () => number;

/** Fisher–Yates，返回新数组 */
export function shuffle<T>(items: readonly T[], rng: Rng = Math.random): T[] {
  const a = [...items];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

export interface Deck<T> {
  next(): T | null;
  readonly total: number;
  /** 已经发出的张数（= 当前题的序号，从 1 开始计） */
  readonly position: number;
}

/** 一轮之内不重复：开始时洗一次牌，按顺序发完为止。 */
export function createDeck<T>(items: readonly T[], rng: Rng = Math.random): Deck<T> {
  const order = shuffle(items, rng);
  let pos = 0;
  return {
    next: () => (pos < order.length ? order[pos++] : null),
    get total() {
      return order.length;
    },
    get position() {
      return pos;
    },
  };
}
```

- [ ] **Step 4: 运行，确认通过**

Run: `npm test`
Expected: 全部 PASS。

- [ ] **Step 5: 写失败的 E2E 测试**

`tests/e2e/quiz-bank.spec.ts`:
```ts
import { expect, test } from '@playwright/test';

test('bank mode groups questions by type', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.getByRole('tab', { name: '题库模式' })).toHaveAttribute('aria-selected', 'true');
  await expect(page.locator('[data-bank-group]')).toHaveCount(4);
  await expect(page.locator('[data-bank-count]')).toHaveText('5');
  await expect(page.locator('#bank-root .qi .qi__src').first()).toHaveAttribute('href', /transformer\/attention-variants\/$/);
});

test('search narrows the list and hides empty groups', async ({ page }) => {
  await page.goto('quiz/');
  await page.getByLabel('搜索题目').fill('repeat_interleave');
  await expect(page.locator('[data-bank-count]')).toHaveText('1');
  await expect(page.locator('#bank-root .qi:visible')).toHaveCount(1);
  await expect(page.locator('#bank-root .qi:visible')).toHaveAttribute('data-qid', 'attn-variants-gqa-expand');
  await expect(page.locator('[data-bank-group]:visible')).toHaveCount(1);
});

test('module filter keeps matching questions', async ({ page }) => {
  await page.goto('quiz/');
  await page.getByLabel('按模块筛选').selectOption('transformer');
  await expect(page.locator('[data-bank-count]')).toHaveText('5');
});

test('answers follow read/test mode in bank', async ({ page }) => {
  await page.goto('quiz/');
  const first = page.locator('#bank-root .qi__answer').first();
  await expect(first).toHaveAttribute('open', '');
  await page.getByRole('button', { name: '自测' }).click();
  await expect(first).not.toHaveAttribute('open', '');
});
```

- [ ] **Step 6: 运行，确认失败**

Run: `npm run build && npm run test:e2e -- tests/e2e/quiz-bank.spec.ts`
Expected: FAIL（404）。

- [ ] **Step 7: 实现题库模式与页面**

`src/components/quiz/bank.ts`:
```ts
import { matchesFilter } from '../../lib/quiz';

export function initBank(root: HTMLElement): void {
  const moduleSel = root.querySelector<HTMLSelectElement>('[data-bank-module]')!;
  const search = root.querySelector<HTMLInputElement>('[data-bank-search]')!;
  const count = root.querySelector<HTMLElement>('[data-bank-count]')!;
  const items = [...root.querySelectorAll<HTMLElement>('.qi')];
  const groups = [...root.querySelectorAll<HTMLElement>('[data-bank-group]')];

  const apply = (): void => {
    const filter = { modules: moduleSel.value ? [moduleSel.value] : [], query: search.value };
    let shown = 0;
    for (const el of items) {
      const ok = matchesFilter({ moduleId: el.dataset.module!, type: el.dataset.type!, text: el.dataset.text! }, filter);
      el.hidden = !ok;
      if (ok) shown++;
    }
    for (const g of groups) g.hidden = g.querySelector('.qi:not([hidden])') === null;
    count.textContent = String(shown);
  };

  moduleSel.addEventListener('change', apply);
  search.addEventListener('input', apply);
  apply();
}
```

`src/pages/quiz/index.astro`:
```astro
---
import BaseLayout from '@/layouts/BaseLayout.astro';
import QuestionItem from '@/components/content/QuestionItem.astro';
import { loadSite } from '@/lib/site';
import { flattenQuestions, groupByType } from '@/lib/quiz';

const site = await loadSite();
const all = flattenQuestions(site.topics);
const groups = groupByType(all);
const modulesWithQ = site.modules.filter((m) => all.some((q) => q.moduleId === m.id));
---
<BaseLayout title="题库" description="按题型浏览或随机抽取 LLM 面试题">
  <h1>题库</h1>
  <div class="tabs" role="tablist" aria-label="题库模式">
    <button type="button" role="tab" data-tab="bank" aria-selected="true">题库模式</button>
    <button type="button" role="tab" data-tab="random" aria-selected="false">随机模式</button>
  </div>

  <section data-panel="bank" id="bank-root">
    <div class="filters">
      <select data-bank-module aria-label="按模块筛选">
        <option value="">全部模块</option>
        {modulesWithQ.map((m) => <option value={m.id}>{m.name}</option>)}
      </select>
      <input type="search" data-bank-search placeholder="搜索题目…" aria-label="搜索题目" />
      <span class="muted mono">共 <b data-bank-count>{all.length}</b> 题</span>
    </div>
    <nav class="chips type-jump" aria-label="跳到题型">
      {groups.map((g) => <a class="chip" href={`#type-${g.type}`}>{g.type} · {g.questions.length}</a>)}
    </nav>
    {
      groups.map((g) => (
        <section class="bank-group" data-bank-group id={`type-${g.type}`}>
          <h2 class="group__title">{g.type}</h2>
          {g.questions.map((q) => (
            <QuestionItem question={q} topicId={q.topicId} topicTitle={q.topicTitle} moduleId={q.moduleId} showSource />
          ))}
        </section>
      ))
    }
  </section>

  <section data-panel="random" hidden></section>

  <script>
    import { initBank } from '@/components/quiz/bank';

    const tabs = [...document.querySelectorAll<HTMLButtonElement>('[data-tab]')];
    const panels = [...document.querySelectorAll<HTMLElement>('[data-panel]')];
    function show(name: string): void {
      tabs.forEach((t) => t.setAttribute('aria-selected', String(t.dataset.tab === name)));
      panels.forEach((p) => {
        p.hidden = p.dataset.panel !== name;
      });
    }
    tabs.forEach((t) =>
      t.addEventListener('click', () => {
        show(t.dataset.tab!);
        history.replaceState(null, '', t.dataset.tab === 'random' ? '#random' : location.pathname + location.search);
      }),
    );
    show(location.hash === '#random' ? 'random' : 'bank');
    initBank(document.getElementById('bank-root')!);
  </script>
</BaseLayout>

<style>
  .tabs { display: inline-flex; border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden; margin-bottom: 16px; }
  .tabs button { font: inherit; font-size: 0.9rem; padding: 6px 18px; border: 0; background: var(--surface); color: var(--text); cursor: pointer; }
  .tabs button[aria-selected='true'] { background: var(--accent); color: #fff; }
  .filters { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 10px; }
  .filters select, .filters input { font: inherit; font-size: 0.9rem; padding: 5px 10px; border-radius: var(--radius); border: 1px solid var(--border); background: var(--surface); color: var(--text); }
  .filters input { flex: 1 1 200px; }
  .bank-group { scroll-margin-top: 72px; }
</style>
```

- [ ] **Step 8: 运行，确认通过**

Run: `npm test && npm run build && npm run test:e2e -- tests/e2e/quiz-bank.spec.ts`
Expected: 全部 passed。

- [ ] **Step 9: Commit**

```bash
git add src tests
git commit -m "feat: quiz bank mode with module filter and search"
```

---

### Task 9: Quiz 随机模式

**Files:**
- Create: `src/components/quiz/random.ts`
- Modify: `src/pages/quiz/index.astro`（填充 `[data-panel="random"]`，脚本里调用 `initRandom`）
- Test: `tests/e2e/quiz-random.spec.ts`

**Interfaces:**
- Consumes: `createDeck`、`matchesFilter`、`Deck`（Task 8）；题目池 `#bank-root .qi`
- Produces: `initRandom(root: HTMLElement, pool: HTMLElement): void`；随机面板 DOM：`input[name="rand-module"]`、`input[name="rand-type"]`、`[data-rand-start]`、`[data-rand-empty]`、`[data-rand-stage]`、`[data-rand-progress]`、`[data-rand-slot]`、`[data-rand-reveal]`、`[data-rand-next]`、`[data-rand-done]`、`[data-rand-restart]`

- [ ] **Step 1: 写失败的 E2E 测试**

`tests/e2e/quiz-random.spec.ts`:
```ts
import { expect, test } from '@playwright/test';

test('random mode deals every question once per round', async ({ page }) => {
  await page.goto('quiz/#random');
  await expect(page.getByRole('tab', { name: '随机模式' })).toHaveAttribute('aria-selected', 'true');
  await page.getByRole('button', { name: '开始', exact: true }).click();
  const progress = page.locator('[data-rand-progress]');
  await expect(progress).toHaveText('1 / 5');

  const answer = page.locator('[data-rand-slot] .qi__answer');
  await expect(answer).not.toHaveAttribute('open', '');
  // 用 data 属性定位，避免和题目里的 <summary>显示答案</summary> 混淆
  await page.locator('[data-rand-reveal]').click();
  await expect(answer).toHaveAttribute('open', '');

  const seen = new Set<string>();
  for (let i = 1; i <= 5; i++) {
    await expect(progress).toHaveText(`${i} / 5`);
    seen.add((await page.locator('[data-rand-slot] .qi').getAttribute('data-qid'))!);
    await page.locator('[data-rand-next]').click();
  }
  expect(seen.size).toBe(5);
  await expect(page.getByText('本轮完成')).toBeVisible();
});

test('answers stay hidden in random mode even in read mode', async ({ page }) => {
  await page.goto('quiz/#random');
  await expect(page.locator('html')).toHaveAttribute('data-mode', 'read');
  await page.getByRole('button', { name: '开始', exact: true }).click();
  await expect(page.locator('[data-rand-slot] .qi__answer')).not.toHaveAttribute('open', '');
});

test('type filter limits the round', async ({ page }) => {
  await page.goto('quiz/#random');
  await page.getByLabel('手撕', { exact: true }).check();
  await page.getByRole('button', { name: '开始', exact: true }).click();
  await expect(page.locator('[data-rand-progress]')).toHaveText('1 / 1');
  await expect(page.locator('[data-rand-slot] .qi')).toHaveAttribute('data-type', '手撕');
});
```

- [ ] **Step 2: 运行，确认失败**

Run: `npm run build && npm run test:e2e -- tests/e2e/quiz-random.spec.ts`
Expected: FAIL（找不到"开始"按钮）。

- [ ] **Step 3: 实现随机模式**

`src/components/quiz/random.ts`:
```ts
import { createDeck, matchesFilter, type Deck } from '../../lib/quiz';

export function initRandom(root: HTMLElement, pool: HTMLElement): void {
  const $ = <T extends HTMLElement>(sel: string): T => root.querySelector<T>(sel)!;
  const setup = $('[data-rand-setup]');
  const empty = $('[data-rand-empty]');
  const stage = $('[data-rand-stage]');
  const progress = $('[data-rand-progress]');
  const slot = $('[data-rand-slot]');
  const done = $('[data-rand-done]');
  const checked = (name: string): string[] =>
    [...root.querySelectorAll<HTMLInputElement>(`input[name="${name}"]:checked`)].map((i) => i.value);

  let deck: Deck<HTMLElement> | null = null;

  function show(el: HTMLElement): void {
    const clone = el.cloneNode(true) as HTMLElement;
    clone.hidden = false;
    // 随机模式的答案不受阅读/自测开关控制，始终先折叠
    clone.querySelectorAll('details').forEach((d) => {
      d.removeAttribute('data-reveal');
      d.open = false;
    });
    slot.replaceChildren(clone);
    progress.textContent = `${deck!.position} / ${deck!.total}`;
  }

  function advance(): void {
    const el = deck?.next() ?? null;
    if (!el) {
      stage.hidden = true;
      done.hidden = false;
      return;
    }
    show(el);
  }

  function start(): void {
    const filter = { modules: checked('rand-module'), types: checked('rand-type') };
    const items = [...pool.querySelectorAll<HTMLElement>('.qi')].filter((el) =>
      matchesFilter({ moduleId: el.dataset.module!, type: el.dataset.type!, text: '' }, filter),
    );
    if (items.length === 0) {
      empty.hidden = false;
      return;
    }
    empty.hidden = true;
    deck = createDeck(items);
    setup.hidden = true;
    done.hidden = true;
    stage.hidden = false;
    advance();
  }

  $('[data-rand-start]').addEventListener('click', start);
  $('[data-rand-next]').addEventListener('click', advance);
  $('[data-rand-reveal]').addEventListener('click', () => {
    slot.querySelectorAll('details').forEach((d) => {
      d.open = true;
    });
  });
  $('[data-rand-restart]').addEventListener('click', () => {
    done.hidden = true;
    setup.hidden = false;
  });
}
```

在 `src/pages/quiz/index.astro` 中，把 `<section data-panel="random" hidden></section>` 替换为：
```astro
  <section data-panel="random" id="random-root" hidden>
    <div data-rand-setup>
      <fieldset class="pick-group">
        <legend class="group__title">模块（不选 = 全部）</legend>
        {modulesWithQ.map((m) => <label class="pick"><input type="checkbox" name="rand-module" value={m.id} /> {m.name}</label>)}
      </fieldset>
      <fieldset class="pick-group">
        <legend class="group__title">题型（不选 = 全部）</legend>
        {groups.map((g) => <label class="pick"><input type="checkbox" name="rand-type" value={g.type} /> {g.type}</label>)}
      </fieldset>
      <button type="button" class="btn btn--primary" data-rand-start>开始</button>
      <p class="muted" data-rand-empty hidden>当前范围内没有题目。</p>
    </div>
    <div data-rand-stage hidden>
      <div class="muted mono" data-rand-progress></div>
      <div data-rand-slot></div>
      <div class="actions">
        <button type="button" class="btn" data-rand-reveal>显示答案</button>
        <button type="button" class="btn btn--primary" data-rand-next>下一题</button>
      </div>
    </div>
    <div data-rand-done hidden>
      <p>本轮完成 🎉</p>
      <button type="button" class="btn btn--primary" data-rand-restart>重新开始</button>
    </div>
  </section>
```

在同一文件的 `<script>` 中，`import { initBank } ...` 下面加一行导入，并在末尾 `initBank(...)` 之后加一行调用：
```ts
import { initRandom } from '@/components/quiz/random';
```
```ts
initRandom(document.getElementById('random-root')!, document.getElementById('bank-root')!);
```

在同一文件的 `<style>` 末尾追加：
```css
  .pick-group { border: 0; padding: 0; margin: 0 0 12px; display: flex; flex-wrap: wrap; gap: 8px 14px; }
  .pick-group legend { width: 100%; margin: 0.6rem 0 0.4rem; }
  .pick { font-size: 0.9rem; display: inline-flex; align-items: center; gap: 4px; cursor: pointer; }
  .actions { display: flex; gap: 10px; justify-content: flex-end; margin-top: 8px; }
```

- [ ] **Step 4: 运行，确认通过**

Run: `npm run build && npm run test:e2e -- tests/e2e/quiz-random.spec.ts tests/e2e/quiz-bank.spec.ts`
Expected: 全部 passed。

- [ ] **Step 5: Commit**

```bash
git add src tests/e2e
git commit -m "feat: quiz random mode with no-repeat rounds"
```

---

### Task 10: 搜索与 404

**Files:**
- Create: `src/components/search/search.ts`, `src/pages/search/index.astro`, `src/pages/404.astro`
- Modify: `package.json`（`build` 脚本追加 Pagefind）
- Test: `tests/e2e/search.spec.ts`

**Interfaces:**
- Consumes: 详解页 `[data-pagefind-body]`（Task 7）、Header 搜索表单（Task 4，提交到 `search/?q=`）
- Produces: `initSearch(): Promise<void>`；搜索页 DOM：`[data-search-input]`、`[data-search-status]`、`[data-search-results]`

- [ ] **Step 1: 安装 Pagefind 并接入构建**

```bash
npm install -D pagefind
npm pkg set scripts.build="astro build && pagefind --site dist"
```

- [ ] **Step 2: 写失败的 E2E 测试**

`tests/e2e/search.spec.ts`:
```ts
import { expect, test } from '@playwright/test';

test('search finds topics by English keyword', async ({ page }) => {
  await page.goto('search/?q=GQA');
  await expect(page.locator('[data-search-results] a').first()).toHaveAttribute('href', /transformer\/attention-variants\/$/);
});

test('search finds topics by Chinese keyword', async ({ page }) => {
  await page.goto('search/?q=显存');
  await expect(page.locator('[data-search-results] li')).not.toHaveCount(0);
});

test('header search box submits to the search page', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name === 'mobile', '手机端头部只显示搜索图标');
  await page.goto('./');
  await page.getByRole('searchbox', { name: '搜索' }).fill('GQA');
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(/search\/\?q=GQA/);
  await expect(page.locator('[data-search-results] li')).not.toHaveCount(0);
});

test('unknown pages return the 404 page', async ({ page }) => {
  const res = await page.goto('does-not-exist/');
  expect(res?.status()).toBe(404);
  await expect(page.getByRole('heading', { name: '页面不存在' })).toBeVisible();
});
```

- [ ] **Step 3: 运行，确认失败**

Run: `npm run build && npm run test:e2e -- tests/e2e/search.spec.ts`
Expected: FAIL（搜索页与 404 页不存在）。

- [ ] **Step 4: 实现**

`src/components/search/search.ts`:
```ts
interface PagefindResultData {
  url: string;
  excerpt: string;
  meta: { title?: string };
}
interface PagefindModule {
  options(o: Record<string, unknown>): Promise<void>;
  init(): void;
  search(q: string): Promise<{ results: { data(): Promise<PagefindResultData> }[] }>;
}

export async function initSearch(): Promise<void> {
  const input = document.querySelector<HTMLInputElement>('[data-search-input]')!;
  const status = document.querySelector<HTMLElement>('[data-search-status]')!;
  const list = document.querySelector<HTMLOListElement>('[data-search-results]')!;
  const base = import.meta.env.BASE_URL;

  let pagefind: PagefindModule;
  try {
    pagefind = (await import(/* @vite-ignore */ `${base}pagefind/pagefind.js`)) as PagefindModule;
  } catch {
    status.textContent = '搜索索引不可用：请先运行 npm run build，再用 npm run preview 访问。';
    return;
  }
  await pagefind.options({ baseUrl: base });
  pagefind.init();

  let seq = 0;
  async function run(q: string): Promise<void> {
    const mine = ++seq;
    if (!q.trim()) {
      list.replaceChildren();
      status.textContent = '';
      return;
    }
    const res = await pagefind.search(q);
    const data = await Promise.all(res.results.slice(0, 20).map((r) => r.data()));
    if (mine !== seq) return; // 只渲染最新一次查询
    status.textContent = `${res.results.length} 条结果`;
    list.replaceChildren(
      ...data.map((d) => {
        const li = document.createElement('li');
        const a = document.createElement('a');
        a.href = d.url;
        a.textContent = d.meta.title ?? d.url;
        const p = document.createElement('p');
        p.innerHTML = d.excerpt; // Pagefind 生成的摘要（来自本站内容），含 <mark>
        li.append(a, p);
        return li;
      }),
    );
  }

  let timer: number | undefined;
  input.addEventListener('input', () => {
    window.clearTimeout(timer);
    timer = window.setTimeout(() => void run(input.value), 200);
  });

  const initial = new URL(location.href).searchParams.get('q');
  if (initial) {
    input.value = initial;
    await run(initial);
  }
}
```

`src/pages/search/index.astro`:
```astro
---
import BaseLayout from '@/layouts/BaseLayout.astro';
---
<BaseLayout title="搜索">
  <h1>搜索</h1>
  <input class="search-input" type="search" data-search-input placeholder="输入关键词，例如 GQA、显存…" aria-label="搜索关键词" />
  <p class="muted mono" data-search-status></p>
  <ol class="results" data-search-results></ol>
  <script>
    import { initSearch } from '@/components/search/search';
    void initSearch();
  </script>
</BaseLayout>

<style>
  .search-input { font: inherit; width: 100%; max-width: var(--content-w); padding: 10px 14px; border-radius: var(--radius); border: 1px solid var(--border); background: var(--surface); color: var(--text); }
  .results { list-style: none; padding: 0; max-width: var(--content-w); }
  .results :global(li) { border-bottom: 1px solid var(--border); padding: 10px 0; }
  .results :global(li a) { font-weight: 600; }
  .results :global(li p) { margin: 4px 0 0; font-size: 0.9rem; color: var(--text-2); }
</style>
```

`src/pages/404.astro`:
```astro
---
import BaseLayout from '@/layouts/BaseLayout.astro';
import { withBase } from '@/lib/url';
---
<BaseLayout title="页面不存在">
  <h1>页面不存在</h1>
  <p class="lead">这个页面可能还没写，或者链接有误。</p>
  <p><a href={withBase()}>← 回到首页</a></p>
</BaseLayout>
```

- [ ] **Step 5: 运行，确认通过**

Run: `npm run build && npm run test:e2e -- tests/e2e/search.spec.ts`
Expected: 全部 passed（mobile 下 header 用例显示为 skipped）。

- [ ] **Step 6: Commit**

```bash
git add package.json package-lock.json src tests/e2e
git commit -m "feat: static search with Pagefind and 404 page"
```

---

### Task 11: 全站冒烟测试

**Files:**
- Test: `tests/e2e/smoke.spec.ts`

**Interfaces:**
- Consumes: 所有页面
- Produces: 爬取全站链接、在两种视口下检查 HTTP 200、无 JS 报错、手机端无横向溢出的测试

- [ ] **Step 1: 写测试**

`tests/e2e/smoke.spec.ts`:
```ts
import { expect, test } from '@playwright/test';

test('every page renders without errors', async ({ page, baseURL }, testInfo) => {
  test.setTimeout(180_000);
  const start = new URL(baseURL!);
  const queue: string[] = [start.pathname];
  const seen = new Set<string>();
  const errors: string[] = [];

  page.on('pageerror', (e) => errors.push(`${page.url()} pageerror: ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(`${page.url()} console: ${m.text()}`);
  });

  while (queue.length > 0) {
    const path = queue.shift()!;
    if (seen.has(path)) continue;
    seen.add(path);

    const res = await page.goto(new URL(path, start.origin).href);
    expect(res?.status(), path).toBe(200);

    if (testInfo.project.name === 'mobile') {
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      expect(overflow, `${path} 横向溢出 ${overflow}px`).toBeLessThanOrEqual(1);
    }

    const hrefs = await page.$$eval('a[href]', (as) => as.map((a) => (a as HTMLAnchorElement).href));
    for (const h of hrefs) {
      const u = new URL(h);
      if (u.origin !== start.origin || !u.pathname.startsWith(start.pathname)) continue;
      if (u.pathname.includes('/pagefind/')) continue;
      if (!seen.has(u.pathname)) queue.push(u.pathname);
    }
  }

  // 首页、题库、搜索、transformer、coding、详解页 至少 6 个
  expect(seen.size).toBeGreaterThanOrEqual(6);
  expect(errors).toEqual([]);
});
```

- [ ] **Step 2: 运行**

Run: `npm run build && npm run test:e2e -- tests/e2e/smoke.spec.ts`
Expected: 2 passed。若失败，按报错逐个修复对应页面（常见原因：手机端某元素过宽 → 给该元素加 `min-width: 0` / `overflow-x: auto`；控制台报错 → 修复对应脚本），修复后重跑直至通过。

- [ ] **Step 3: 跑完整检查**

Run: `npm test && npm run build && npm run test:e2e`
Expected: Vitest 全部 PASS；Playwright 全部 passed（含 1 个 skipped）。

- [ ] **Step 4: Commit**

```bash
git add tests/e2e src
git commit -m "test: crawl-based smoke test for all pages on desktop and mobile"
```

---

### Task 12: CI 与 GitHub Pages 部署

**Files:**
- Create: `.github/workflows/deploy.yml`, `README.md`
- Modify: `package.json`（`check` 脚本）

**Interfaces:**
- Consumes: `npm test`、`npm run build`、`npm run test:e2e`；环境变量 `SITE_URL`、`SITE_BASE`（Task 1）
- Produces: push 到 `main` → 测试 → 构建 → E2E → 发布到 GitHub Pages → 匿名访问校验

- [ ] **Step 1: 确认 Action 的最新主版本**

打开以下 releases 页面，记录各自最新主版本号，在 Step 2 的 YAML 中使用（下面写的是 2026-12 文档中出现的版本；若已有更新的主版本，以最新为准）：
- https://github.com/actions/checkout/releases（文档示例：v6）
- https://github.com/actions/setup-node/releases
- https://github.com/actions/upload-pages-artifact/releases（文档示例：v4）
- https://github.com/actions/deploy-pages/releases（文档示例：v4）

- [ ] **Step 2: 写工作流**

`.github/workflows/deploy.yml`（`setup-node@v6` 以 Step 1 查到的版本为准）:
```yaml
name: CI & Deploy

on:
  push:
    branches: [main]
  pull_request:
  workflow_dispatch:

permissions:
  contents: read

concurrency:
  group: pages-${{ github.ref }}
  cancel-in-progress: false

jobs:
  build:
    runs-on: ubuntu-latest
    env:
      SITE_URL: https://${{ github.repository_owner }}.github.io
      # 仓库名就是 <owner>.github.io 时，把这一行改成 SITE_BASE: /
      SITE_BASE: /${{ github.event.repository.name }}/
    steps:
      - uses: actions/checkout@v6
      - uses: actions/setup-node@v6
        with:
          node-version: 24
          cache: npm
      - run: npm ci
      - run: npm test
      - run: npm run build
      - run: npx playwright install --with-deps chromium
      - run: npm run test:e2e
      - uses: actions/upload-pages-artifact@v4
        if: github.event_name != 'pull_request'
        with:
          path: dist

  deploy:
    if: github.event_name != 'pull_request' && github.ref == 'refs/heads/main'
    needs: build
    runs-on: ubuntu-latest
    permissions:
      pages: write
      id-token: write
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - id: deployment
        uses: actions/deploy-pages@v4
      - name: Verify the public site is reachable anonymously
        run: |
          curl --fail --silent --show-error --location "${{ steps.deployment.outputs.page_url }}" -o /dev/null
          curl --fail --silent --show-error --location "${{ steps.deployment.outputs.page_url }}quiz/" -o /dev/null
```

- [ ] **Step 3: 本地模拟子路径部署**

```bash
npm pkg set scripts.check="npm test && npm run build && npm run test:e2e"
SITE_BASE=/llm-knowledge/ npm run check
```
Expected: 全部通过（验证所有链接在 `/<repo>/` 子路径下也正确）。

- [ ] **Step 4: 写 README**

`README.md`:
````markdown
# LLM 面试复习

LLM Research Scientist 面试快速复习网站。Astro 静态站，部署在 GitHub Pages。

## 开发

```bash
npm install
npm run dev          # http://localhost:4321（只监听本机）
npm test             # 单元测试（Vitest）
npm run build        # 构建 + 生成搜索索引（dist/）
npm run test:e2e     # 端到端测试（会自动启动 npm run preview）
npm run check        # 以上全部
```

首次运行 E2E 前执行一次 `npx playwright install chromium`。搜索只在 `build` 之后可用（`npm run preview`）。

## 写一个知识点

1. 在 `src/content/topics/<模块 id>/` 下新建 `<知识点 id>.mdx`，模块 id 见 `src/content/modules.yaml`。
2. 头部字段：`title`、`module`、`order`、`summary`、`keyPoints`（3–5 条）、`questions`（≥3 道，`id` 全站唯一，`type` ∈ 概念/对比/计算/开放/手撕）、`reviewed`、`updated`；可选 `stats`、`related`、`papers`。
3. 正文用标准二级标题：`## 直觉`、`## 图示`、`## 推导`、`## 手撕`（会自动显示 `01 // intuition` 这类编号标签）。
4. 提示框：在 frontmatter 后写 `import Callout from '@/components/content/Callout.astro';`，正文中用 `<Callout type="warn|ask|ok">…</Callout>`。
5. 新写或修改的内容 `reviewed: false`；审核通过后改为 `true` 并更新 `updated`。
6. 只用公开资料：网站对整个互联网公开。

构建时会校验头部字段、`related` 是否存在、题目 id 是否重复、`updated` 是否晚于今天，有错误构建会失败。

## 部署

1. 在 GitHub 新建一个**公开**仓库（免费版 Pages 需要公开仓库）。网站会对整个互联网公开。
2. `git remote add origin <仓库地址> && git push -u origin main`。
3. 仓库 **Settings → Pages → Build and deployment → Source** 选 **GitHub Actions**。
4. 之后每次 push 到 `main`，`.github/workflows/deploy.yml` 会依次跑单元测试、构建、E2E，全部通过才发布，并以匿名身份访问一次确认站点可达。
5. 网址：`https://<用户名>.github.io/<仓库名>/`。如果仓库名就是 `<用户名>.github.io`，把工作流里的 `SITE_BASE` 改成 `/`。
````

- [ ] **Step 5: Commit**

```bash
git add .github README.md package.json
git commit -m "ci: test, build and deploy to GitHub Pages"
```

- [ ] **Step 6: 首次部署（需要用户明确同意后才执行）**

这一步会把代码和内容**公开发布到互联网**，且需要在 GitHub 上创建仓库。执行前必须先向用户确认：仓库名、仓库公开、网站公开可访问。

用户同意后：
1. 用户在 GitHub 网页上创建公开仓库（本机没有 `gh` CLI），把仓库地址告诉执行者。
2. 执行：
   ```bash
   git remote add origin <仓库地址>
   git push -u origin main
   ```
3. 用户在仓库 Settings → Pages 把 Source 设为 GitHub Actions；如果第一次运行因此失败，到 Actions 页面点 **Re-run all jobs**。
4. 等待工作流通过后，匿名访问校验：
   ```bash
   curl --fail --silent --show-error --location "https://<用户名>.github.io/<仓库名>/" -o /dev/null && echo PUBLIC_OK
   ```
   Expected: 打印 `PUBLIC_OK`。再用手机浏览器打开该地址，实际浏览首页、详解页、quiz 两种模式（设计文档验收标准第 5 条）。

---

## Self-Review Notes

- **Spec 覆盖**：4.1（Task 4）、4.2（Task 5）、4.3（Task 6）、4.4（Task 7；滚动叙事按设计第二阶段才做）、4.5（Task 8–9）、5.1–5.2（Task 2）、6（Task 4 的 tokens/global + 各组件样式）、7.2 中的 `<Callout>`/`<StatCards>`（Task 7），其余交互组件与 5.3 标注语法在 Plan 2；9.3 审核标记与 `updated`（Task 7）；10 的内容校验/Vitest/Playwright（Task 2、11），pytest 在 Plan 2；11 部署（Task 12）；14 中"Pagefind 中文分词"已核实 Pagefind 默认发行版支持中文分词，并由 Task 10 的中文搜索用例验证。
- **类型一致性**：`TopicData`/`ModuleData`/`QuestionData`（Task 2）在 Task 5–9 中按同名字段使用；`QuizQuestion` 继承 `QuestionData`，可直接传给 `QuestionItem`；`TocItem { id, title, n }` 在 Task 3 定义、Task 7 使用；`Site.moduleStats` / `moduleHasContent` / `codingTopics` 在 Task 2 定义、Task 5–6 使用。
