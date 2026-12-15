# 缩写表 + 并排对比图 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 给详解页加上缩写全称（TL;DR 里的"本页缩写" + 首次出现点开弹出全称 + 构建检查），并在"02 图示"一节放 MHA / MQA / GQA / MLA 的并排对比图。

**Architecture:**
- 全站缩写表放在 `src/data/glossary.ts`。`src/lib/glossary.ts` 提供纯文本工具函数，构建检查和"本页缩写"列表都用它。
- `src/lib/rehype-glossary.ts` 是 rehype 插件，把每个缩写在本页的第一次出现包成 `<button popovertarget>`。它同时接入 Astro 的 markdown 管线（处理 MDX 正文）和 `src/lib/markdown.ts`（处理题目，详解页按顺序渲染，共享同一个 `seen` 集合）。
- 弹出框用原生 Popover API 加 CSS anchor positioning。
- 对比图 `HeadShareCompare.astro` 是纯静态的 SVG + HTML 组件。

**Tech Stack:** Astro 7.5 (static) + MDX、unified / rehype（hast）、Vitest 4、Playwright（desktop 1280×800、mobile 390×844）。

Spec：`docs/superpowers/specs/2026-12-14-glossary-and-compare-design.md`

## Global Constraints

- **端口：** 绝不碰 4321 端口（本机另有一个无关的服务）。
  - E2E 的运行方式只有一种：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有残留进程。
- **完整检查：** `npm test && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`。
- **依赖：** 不新增任何依赖。
- **import 路径：** `src/lib/**` 和 `src/data/**` 里一律用相对路径，因为 `astro.config.ts` 会直接 import 这些文件，不能用 `@/` 别名。`.astro` 组件和页面里可以用 `@/`。
- **大小写：** 缩写匹配区分大小写。
- **全大写缩写的定义：** 只含大写字母和数字、至少 2 个大写字母、前后不紧挨字母或数字。
- **界面文案逐字使用：**
  - `本页缩写`
  - `→ 详解：`
  - `↑ 回看图示对比`
  - 图例文字：`query head`、`缓存的 K/V`、`低秩 latent`、`底部条：每个 token、每层的 KV cache，同一比例尺`
- **内容：** 只用公开资料。使用包容性用语。
- **分支：** 所有工作在 `glossary-compare` 分支上进行，每个任务单独提交。

---

## File Structure

| 文件 | 职责 |
|---|---|
| `src/lib/types.ts`（改） | 新增 `GlossaryEntry`、`GlossaryData`；`TopicData` 加 `body` |
| `src/data/glossary.ts`（新） | 全站缩写表数据 |
| `src/lib/glossary.ts`（新） | 纯函数：识别缩写、剔除非正文、匹配词条、生成 id、计算本页缩写列表 |
| `src/lib/content-checks.ts`（改） | 新增 `checkGlossary` |
| `src/lib/site.ts`（改） | 传入 `body`，调用 `checkGlossary` |
| `src/lib/rehype-glossary.ts`（新） | rehype 插件：标注首次出现 |
| `src/lib/markdown.ts`（改） | `renderMarkdown` / `renderInline` 增加 `glossarySeen` 选项 |
| `astro.config.ts`（改） | 把插件接入 MDX 正文 |
| `src/styles/global.css`（改） | `.gl` 按钮样式（按钮由插件生成，不在任何组件的作用域里） |
| `src/components/content/AbbrList.astro`（新） | TL;DR 里的"本页缩写" |
| `src/components/content/AbbrPopovers.astro`（新） | 每个词条的弹出框 |
| `src/components/content/QuestionItem.astro`（改） | 可选 `html`、`figureHref` prop |
| `src/pages/[module]/[topic].astro`（改） | 逐题渲染、生成缩写列表、渲染弹出框、计算图示链接 |
| `src/styles/tokens.css`（改） | `--viz-latent` |
| `src/components/content/HeadShareCompare.astro`（新） | 并排对比图 |
| `src/content/topics/transformer/attention-variants.mdx`（改） | 新增 `## 图示` 一节 |
| `README.md`（改） | 写作说明：缩写表、对比图 |

---

### Task 1: 缩写表数据 + 文本工具 + 构建检查

**Files:**
- Modify: `src/lib/types.ts`
- Create: `src/data/glossary.ts`
- Create: `src/lib/glossary.ts`
- Modify: `src/lib/content-checks.ts`
- Modify: `src/lib/site.ts`
- Modify: `tests/unit/fixtures.ts`
- Create: `tests/unit/glossary.test.ts`
- Modify: `tests/unit/content-checks.test.ts`
- Modify: `README.md`

**Interfaces:**
- Produces (types, `src/lib/types.ts`)：
  - `GlossaryEntry { term; full; zh; desc; topic? }`
  - `GlossaryData { entries; ignore }`
  - `TopicData.body: string`
- Produces (`src/lib/glossary.ts`)：
  - `findAbbreviations(text): string[]`
  - `proseOf(md): string`
  - `buildIndex(data): GlossaryIndex`，其中 `GlossaryIndex { byTerm: Map<string, GlossaryEntry>; pattern: RegExp | null; ignore: Set<string> }`
  - `findTerms(text, index): string[]`
  - `unknownAbbreviations(text, index): string[]`
  - `glossaryId(term): string`
- Produces：`GLOSSARY: GlossaryData`（`src/data/glossary.ts`）。
- Produces：`checkGlossary(glossary: GlossaryData, topics: TopicData[]): string[]`（`src/lib/content-checks.ts`）。

- [ ] **Step 1: 建分支**

```bash
git checkout -b glossary-compare
```

- [ ] **Step 2: 写类型**

在 `src/lib/types.ts` 的 `TopicData` 里，`updated: Date;` 后面加一行：

```ts
  /** MDX 正文原文（不含 frontmatter），只用于构建期检查 */
  body: string;
```

文件末尾追加：

```ts
/** 缩写表的一条 */
export interface GlossaryEntry {
  /** 原文写法，区分大小写，如 'MHA'、'RoPE'、'BF16' */
  term: string;
  /** 英文全称 */
  full: string;
  /** 中文名 */
  zh: string;
  /** 一句话解释 */
  desc: string;
  /** 详解所在的知识点 id */
  topic?: string;
}

export interface GlossaryData {
  entries: GlossaryEntry[];
  /** 不需要解释的全大写词（单位等）：不检查、不标注 */
  ignore: string[];
}
```

在 `tests/unit/fixtures.ts` 的 `makeTopic` 里，`updated: new Date('2026-12-01T00:00:00Z'),` 后面加 `body: '',`。

- [ ] **Step 3: 写失败的单元测试 `tests/unit/glossary.test.ts`**

```ts
import { describe, expect, it } from 'vitest';
import {
  buildIndex,
  findAbbreviations,
  findTerms,
  glossaryId,
  proseOf,
  unknownAbbreviations,
} from '../../src/lib/glossary';
import type { GlossaryData } from '../../src/lib/types';

const entry = (term: string) => ({ term, full: 'f', zh: 'z', desc: 'd' });
const data: GlossaryData = {
  entries: [entry('KV'), entry('KV cache'), entry('GQA'), entry('RoPE'), entry('BF16')],
  ignore: ['GB'],
};
const index = buildIndex(data);

describe('findAbbreviations', () => {
  it('finds all-caps words with at least two capital letters', () => {
    expect(findAbbreviations('GQA 和 KV、BF16、FP8')).toEqual(['GQA', 'KV', 'BF16', 'FP8']);
  });
  it('ignores single-capital, mixed-case and embedded words', () => {
    expect(findAbbreviations('H100 A100 RoPE MoE SwiGLU DeepSeek-V2 Q K V')).toEqual([]);
  });
  it('splits on CJK text and hyphens', () => {
    expect(findAbbreviations('用GQA的 MLA-style')).toEqual(['GQA', 'MLA']);
  });
});

describe('proseOf', () => {
  const abbr = (md: string) => findAbbreviations(proseOf(md));
  it('drops fenced and inline code', () => {
    expect(abbr('```py\nNUM_HEADS = 8\n```\n看 `CUDA_HOME`')).toEqual([]);
  });
  it('drops inline and display math', () => {
    expect(abbr('$\\text{KV}$ 与\n$$\n\\mathrm{FFN}\n$$')).toEqual([]);
  });
  it('keeps link text but drops the URL', () => {
    expect(abbr('[GQA 论文](https://x.org/ABC)')).toEqual(['GQA']);
  });
  it('drops MDX import lines and JSX tags but keeps text between tags', () => {
    expect(abbr("import Callout from '@/x';\n<Callout title=\"TP 注意\">GQA 很常用</Callout>")).toEqual(['GQA']);
  });
  it('drops HTML and MDX comments', () => {
    expect(abbr('<!-- FIXME -->{/* TODO */}正文')).toEqual([]);
  });
});

describe('findTerms', () => {
  it('returns glossary terms in order of first appearance, once each', () => {
    expect(findTerms('GQA 比 KV cache 小，GQA 与 KV', index)).toEqual(['GQA', 'KV cache', 'KV']);
  });
  it('is case-sensitive and respects word boundaries', () => {
    expect(findTerms('gqa rope GQAs xKV', index)).toEqual([]);
    expect(findTerms('RoPE 与 BF16', index)).toEqual(['RoPE', 'BF16']);
  });
  it('returns nothing for an empty glossary', () => {
    const empty = buildIndex({ entries: [], ignore: [] });
    expect(empty.pattern).toBeNull();
    expect(findTerms('GQA', empty)).toEqual([]);
  });
});

describe('unknownAbbreviations', () => {
  it('lists abbreviations missing from both the glossary and the ignore list, once each', () => {
    expect(unknownAbbreviations('GQA、TP、GB、TP、SFT', index)).toEqual(['TP', 'SFT']);
  });
});

describe('glossaryId', () => {
  it('builds a lowercase id usable as an element id and anchor name', () => {
    expect(glossaryId('BF16')).toBe('gl-bf16');
    expect(glossaryId('RoPE')).toBe('gl-rope');
    expect(glossaryId('KV cache')).toBe('gl-kv-cache');
  });
});
```

- [ ] **Step 4: 运行，确认失败**

Run: `npx vitest run tests/unit/glossary.test.ts`
Expected: FAIL（`Failed to resolve import "../../src/lib/glossary"`）

- [ ] **Step 5: 实现 `src/lib/glossary.ts`**

```ts
import type { GlossaryData, GlossaryEntry } from './types';

/** 至少 2 个大写字母、只由大写字母和数字组成、前后不紧挨字母数字的词，如 GQA、KV、BF16 */
const ABBR = /(?<![A-Za-z0-9])[A-Z][A-Z0-9]*[A-Z][A-Z0-9]*(?![A-Za-z0-9])/g;

export function findAbbreviations(text: string): string[] {
  return [...text.matchAll(ABBR)].map((m) => m[0]);
}

/**
 * 只保留 Markdown / MDX 里的正文文字：去掉代码块、行内代码、数学公式、HTML / MDX 注释、
 * 链接地址、import / export 行和 JSX / HTML 标签（标签之间的文字保留）。
 */
export function proseOf(md: string): string {
  return md
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/`[^`\n]*`/g, ' ')
    .replace(/\$\$[\s\S]*?\$\$/g, ' ')
    .replace(/\$[^$\n]*\$/g, ' ')
    .replace(/<!--[\s\S]*?-->/g, ' ')
    .replace(/\{\/\*[\s\S]*?\*\/\}/g, ' ')
    .replace(/\]\([^)]*\)/g, '] ')
    .replace(/^(?:import|export)\s.*$/gm, ' ')
    .replace(/<\/?[A-Za-z][^>]*>/g, ' ');
}

export interface GlossaryIndex {
  byTerm: Map<string, GlossaryEntry>;
  /** 匹配任一词条：长词优先、区分大小写、前后不紧挨字母数字；没有词条时为 null */
  pattern: RegExp | null;
  ignore: Set<string>;
}

const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const unique = <T>(xs: T[]): T[] => [...new Set(xs)];

export function buildIndex(data: GlossaryData): GlossaryIndex {
  const byTerm = new Map(data.entries.map((e) => [e.term, e] as const));
  const terms = [...byTerm.keys()].sort((a, b) => b.length - a.length).map(escapeRe);
  const pattern = terms.length > 0 ? new RegExp(`(?<![A-Za-z0-9])(?:${terms.join('|')})(?![A-Za-z0-9])`, 'g') : null;
  return { byTerm, pattern, ignore: new Set(data.ignore) };
}

/** 文本里出现的缩写表词条：按第一次出现的顺序、去重 */
export function findTerms(text: string, index: GlossaryIndex): string[] {
  if (!index.pattern) return [];
  return unique([...text.matchAll(index.pattern)].map((m) => m[0]));
}

/** 文本里既不在缩写表、也不在忽略表里的全大写缩写：按出现顺序、去重 */
export function unknownAbbreviations(text: string, index: GlossaryIndex): string[] {
  return unique(findAbbreviations(text).filter((a) => !index.byTerm.has(a) && !index.ignore.has(a)));
}

/** 词条对应的弹出框 id；加上 `--` 前缀就是 CSS anchor 名 */
export function glossaryId(term: string): string {
  return `gl-${term.toLowerCase().replace(/[^a-z0-9]+/g, '-')}`;
}
```

- [ ] **Step 6: 运行，确认通过**

Run: `npx vitest run tests/unit/glossary.test.ts`
Expected: PASS

- [ ] **Step 7: 写 `checkGlossary` 的失败测试**

在 `tests/unit/content-checks.test.ts` 顶部：
- 把 import 改为 `import { checkContent, checkGlossary, folderOf } from '../../src/lib/content-checks';`
- 再加一行 `import type { GlossaryData } from '../../src/lib/types';`

然后在文件末尾追加：

```ts
describe('checkGlossary', () => {
  const entry = (term: string, extra: Partial<GlossaryData['entries'][number]> = {}) => ({
    term,
    full: 'full',
    zh: '中文',
    desc: '解释',
    ...extra,
  });
  // makeTopic 的标题是 'MHA / MQA / GQA / MLA'
  const glossary = (extra: GlossaryData['entries'] = [], ignore: string[] = []): GlossaryData => ({
    entries: [entry('MHA', { topic: 'attention-variants' }), entry('MQA'), entry('GQA'), entry('MLA'), ...extra],
    ignore,
  });

  it('accepts a valid glossary and fully covered content', () => {
    expect(checkGlossary(glossary(), [makeTopic()])).toEqual([]);
  });

  it('reports an unknown abbreviation in the body once, with the topic id', () => {
    const t = makeTopic({ body: '## 直觉\n\nTP 和 TP' });
    expect(checkGlossary(glossary(), [t])).toEqual([
      'topic "attention-variants": abbreviation "TP" is not in the glossary — add it to entries in src/data/glossary.ts, or to ignore if it needs no explanation (code and math are not checked)',
    ]);
  });

  it('scans summary, stats labels, key points, questions and answers', () => {
    const t = makeTopic({
      summary: 'AAA',
      stats: [{ value: '1/H', label: 'BBB' }],
      keyPoints: ['CCC', 'b', 'c'],
      questions: [
        makeQuestion({ id: 'q-1', q: 'DDD？' }),
        makeQuestion({ id: 'q-2', a: 'EEE' }),
        makeQuestion({ id: 'q-3' }),
      ],
    });
    const unknown = checkGlossary(glossary(), [t]).map((e) => /"([A-Z]+)" is not/.exec(e)?.[1]);
    expect(unknown).toEqual(['AAA', 'BBB', 'CCC', 'DDD', 'EEE']);
  });

  it('skips code, math, ignored words and paper titles', () => {
    const t = makeTopic({
      body: '```py\nNUM_HEADS = 8\n```\n\n`CUDA` 与 $\\text{FFN}$，显存 80 GB',
      papers: [{ title: 'XYZ: A Paper', year: 2024 }],
    });
    expect(checkGlossary(glossary([], ['GB']), [t])).toEqual([]);
  });

  it('validates the glossary itself', () => {
    const bad = glossary(
      [
        entry('MHA'),
        entry('KV cache'),
        entry('KV-cache'),
        entry('TP', { zh: ' ' }),
        entry('SFT', { topic: 'nope' }),
        entry('GB'),
      ],
      ['GB'],
    );
    expect(checkGlossary(bad, [makeTopic()])).toEqual([
      'glossary "MHA": duplicate term',
      'glossary "KV-cache": id "gl-kv-cache" collides with "KV cache"',
      'glossary "TP": zh is empty',
      'glossary "SFT": topic "nope" does not exist',
      'glossary "GB": also listed in ignore',
    ]);
  });
});
```

- [ ] **Step 8: 运行，确认失败**

Run: `npx vitest run tests/unit/content-checks.test.ts`
Expected: FAIL（`checkGlossary is not a function` 或 import 报错）

- [ ] **Step 9: 实现 `checkGlossary`**

`src/lib/content-checks.ts` 顶部的 import 改为：

```ts
import { buildIndex, glossaryId, proseOf, unknownAbbreviations } from './glossary';
import { RESERVED_IDS, type GlossaryData, type ModuleData, type TopicData } from './types';
```

文件末尾追加：

```ts
/** 缩写表自身是否合法，以及每个知识点里有没有未登记的全大写缩写（论文标题不查） */
export function checkGlossary(glossary: GlossaryData, topics: TopicData[]): string[] {
  const errors: string[] = [];
  const topicIds = new Set(topics.map((t) => t.id));
  const ignore = new Set(glossary.ignore);
  const terms = new Set<string>();
  const ids = new Map<string, string>();

  for (const e of glossary.entries) {
    const name = `glossary "${e.term}"`;
    if (terms.has(e.term)) errors.push(`${name}: duplicate term`);
    terms.add(e.term);
    const id = glossaryId(e.term);
    const other = ids.get(id);
    if (other !== undefined && other !== e.term) errors.push(`${name}: id "${id}" collides with "${other}"`);
    ids.set(id, e.term);
    for (const field of ['term', 'full', 'zh', 'desc'] as const) {
      if (!e[field].trim()) errors.push(`${name}: ${field} is empty`);
    }
    if (e.topic !== undefined && !topicIds.has(e.topic)) errors.push(`${name}: topic "${e.topic}" does not exist`);
    if (ignore.has(e.term)) errors.push(`${name}: also listed in ignore`);
  }

  const index = buildIndex(glossary);
  for (const t of topics) {
    const texts = [
      t.title,
      t.summary,
      ...t.stats.map((s) => s.label),
      ...t.keyPoints,
      ...t.questions.flatMap((q) => [q.q, q.a]),
      t.body,
    ];
    const unknown = new Set(texts.flatMap((s) => unknownAbbreviations(proseOf(s), index)));
    for (const a of unknown) {
      errors.push(`topic "${t.id}": abbreviation "${a}" is not in the glossary — add it to entries in src/data/glossary.ts, or to ignore if it needs no explanation (code and math are not checked)`);
    }
  }
  return errors;
}
```

- [ ] **Step 10: 运行，确认通过**

Run: `npx vitest run tests/unit/content-checks.test.ts tests/unit/glossary.test.ts`
Expected: PASS

- [ ] **Step 11: 写缩写表数据 `src/data/glossary.ts`**

```ts
import type { GlossaryData } from '../lib/types';

/**
 * 全站缩写表。正文里出现的全大写缩写（至少 2 个大写字母，如 GQA、BF16）必须登记在这里，否则构建失败。
 * 大小写混写的缩写（RoPE、MoE）不强制登记；登记后同样会被标注、列入"本页缩写"。
 * topic 填详解所在的知识点 id，弹出框里会出现"→ 详解"链接（当前页就是该知识点时不显示）。
 */
export const GLOSSARY: GlossaryData = {
  entries: [
    {
      term: 'MHA',
      full: 'Multi-Head Attention',
      zh: '多头注意力',
      desc: '每个 query head 都有自己独立的一组 K/V，KV cache 最大。',
      topic: 'attention-variants',
    },
    {
      term: 'MQA',
      full: 'Multi-Query Attention',
      zh: '多查询注意力',
      desc: '所有 query head 共享同一组 K/V，KV cache 降为 MHA 的 1/H。',
      topic: 'attention-variants',
    },
    {
      term: 'GQA',
      full: 'Grouped-Query Attention',
      zh: '分组查询注意力',
      desc: 'query head 分成 G 组，组内共享一组 K/V，介于 MHA 和 MQA 之间。',
      topic: 'attention-variants',
    },
    {
      term: 'MLA',
      full: 'Multi-head Latent Attention',
      zh: '多头潜在注意力',
      desc: 'DeepSeek-V2 提出：把 K/V 压缩成低秩 latent 向量再缓存。',
      topic: 'attention-variants',
    },
    { term: 'KV', full: 'Key / Value', zh: '键 / 值', desc: '注意力里的键和值；KV cache 指解码时缓存下来的历史 token 的 K、V。' },
    {
      term: 'RoPE',
      full: 'Rotary Position Embedding',
      zh: '旋转位置编码',
      desc: '按位置旋转 Q、K 的各对维度，使注意力分数只依赖相对位置。',
    },
    { term: 'TP', full: 'Tensor Parallelism', zh: '张量并行', desc: '把一层内的权重矩阵切分到多张卡上并行计算。' },
    {
      term: 'BF16',
      full: 'bfloat16 (Brain Floating Point)',
      zh: '脑浮点 16 位',
      desc: '16 位浮点格式：8 位指数、7 位尾数，数值范围与 FP32 相同、精度更低。',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
};
```

- [ ] **Step 12: 接入构建 `src/lib/site.ts`**

- import 改为 `import { checkContent, checkGlossary, folderOf } from './content-checks';`
- 新增一行 `import { GLOSSARY } from '../data/glossary';`
- `load()` 里对应的两行改为：

```ts
  const topics: TopicData[] = topicEntries.map((e) => ({
    ...e.data,
    id: e.id,
    folder: folderOf(e.filePath),
    body: e.body ?? '',
  }));
  const errors = [...checkContent({ modules, topics, today: new Date() }), ...checkGlossary(GLOSSARY, topics)];
```

- [ ] **Step 13: 验证构建检查真的生效**

1. 临时在 `src/content/topics/transformer/attention-variants.mdx` 的 `## 直觉` 段落末尾加一句 `SFT 也会用到。`，然后运行 `npm run build`。
   Expected: 构建失败，输出里包含 `topic "attention-variants": abbreviation "SFT" is not in the glossary — add it to entries in src/data/glossary.ts, or to ignore if it needs no explanation (code and math are not checked)`。
2. 用 `git checkout src/content/topics/transformer/attention-variants.mdx` 撤销这句，再运行 `npm run build`。
   Expected: 构建成功。

- [ ] **Step 14: README 写作说明**

在 `README.md`「写一个知识点」的第 4 条后面插入新的第 5 条，原来的 5、6 顺延为 6、7：

```markdown
5. 缩写：正文里出现的全大写缩写（至少 2 个大写字母，如 GQA、BF16）必须先登记到 `src/data/glossary.ts`（英文全称、中文名、一句话解释、可选的详解知识点）。详解页会在 TL;DR 里列出本页缩写，并在每个缩写第一次出现的地方加虚下划线，点开显示全称。代码和公式里的不算。
```

再把列表下面那句"构建时会校验……"改为：

```markdown
构建时会校验头部字段、`related` 是否存在、题目 id 是否重复、`updated` 是否晚于今天、缩写是否已登记，有错误构建会失败。
```

- [ ] **Step 15: 完整检查**

Run: `npm test && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部通过。然后用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出。

- [ ] **Step 16: Commit**

```bash
git add src/lib/types.ts src/data/glossary.ts src/lib/glossary.ts src/lib/content-checks.ts src/lib/site.ts tests/unit/fixtures.ts tests/unit/glossary.test.ts tests/unit/content-checks.test.ts README.md
git commit -m "feat: site-wide glossary with a build check for unregistered abbreviations"
```

---

### Task 2: rehype 插件 + renderMarkdown 标注选项

**Files:**
- Create: `src/lib/rehype-glossary.ts`
- Modify: `src/lib/markdown.ts`
- Create: `tests/unit/rehype-glossary.test.ts`
- Modify: `tests/unit/markdown.test.ts`

**Interfaces:**
- Consumes（Task 1）：
  - `buildIndex`、`glossaryId`、`GlossaryIndex`（`src/lib/glossary.ts`）
  - `GLOSSARY`（`src/data/glossary.ts`）
  - `GlossaryData`（`src/lib/types.ts`）
- Produces：
  - `rehypeGlossary(options?: { glossary?: GlossaryData })`，是 unified 插件。
    - 读 `file.data.glossarySeen?: Set<string>`；没有时每个文件新建一个。
    - 把本次新标注的词按顺序写进 `file.data.astro.frontmatter.glossaryMarked: string[]`（仅当 `file.data.astro.frontmatter` 存在时）。
  - `glossaryButton(term): Element`
- Produces：`renderMarkdown(md, opts?: RenderOptions)`、`renderInline(md, opts?: RenderOptions)`，其中 `RenderOptions { glossarySeen?: Set<string> }`。
  - 不传 `glossarySeen` 时行为和现在完全一样。
- 生成的按钮 HTML（hast-util-to-html 的输出，属性顺序固定）：

  ```html
  <button type="button" class="gl" popovertarget="gl-gqa" data-term="GQA" style="anchor-name: --gl-gqa">GQA</button>
  ```

- [ ] **Step 1: 写失败的测试 `tests/unit/rehype-glossary.test.ts`**

````ts
import { describe, expect, it } from 'vitest';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkMath from 'remark-math';
import remarkRehype from 'remark-rehype';
import rehypeKatex from 'rehype-katex';
import rehypeStringify from 'rehype-stringify';
import { rehypeGlossary } from '../../src/lib/rehype-glossary';
import type { GlossaryData } from '../../src/lib/types';

const glossary: GlossaryData = {
  entries: [
    { term: 'GQA', full: 'Grouped-Query Attention', zh: '分组查询注意力', desc: 'd' },
    { term: 'KV', full: 'Key / Value', zh: '键 / 值', desc: 'd' },
  ],
  ignore: [],
};

async function run(md: string, data: Record<string, unknown> = {}) {
  const file = await unified()
    .use(remarkParse)
    .use(remarkMath)
    .use(remarkRehype)
    .use(rehypeKatex)
    .use(rehypeGlossary, { glossary })
    .use(rehypeStringify)
    .process({ value: md, data });
  return { html: String(file), data: file.data as Record<string, any> };
}

const marks = (html: string) => [...html.matchAll(/data-term="([^"]+)"/g)].map((m) => m[1]);
const BTN = (term: string, id: string) =>
  `<button type="button" class="gl" popovertarget="${id}" data-term="${term}" style="anchor-name: --${id}">${term}</button>`;

describe('rehypeGlossary', () => {
  it('wraps only the first occurrence of each term', async () => {
    const { html } = await run('GQA 和 KV，再说 GQA 与 KV');
    expect(html).toBe(`<p>${BTN('GQA', 'gl-gqa')} 和 ${BTN('KV', 'gl-kv')}，再说 GQA 与 KV</p>`);
  });

  it('skips headings, links, code and math, then marks the next plain occurrence', async () => {
    const md = '## GQA 标题\n\n[GQA](https://x.org) 与 `GQA` 与 $\\text{GQA}$\n\n```py\nGQA = 1\n```\n\n正文 GQA';
    const { html } = await run(md);
    expect(marks(html)).toEqual(['GQA']);
    expect(html).toContain(`<p>正文 ${BTN('GQA', 'gl-gqa')}</p>`);
    expect(html).toContain('<h2>GQA 标题</h2>');
  });

  it('leaves text without glossary terms untouched', async () => {
    const { html } = await run('gqa kv GQAs');
    expect(html).toBe('<p>gqa kv GQAs</p>');
  });

  it('shares a seen set across renders', async () => {
    const seen = new Set(['GQA']);
    const { html } = await run('GQA 和 KV', { glossarySeen: seen });
    expect(marks(html)).toEqual(['KV']);
    expect([...seen]).toEqual(['GQA', 'KV']);
  });

  it('writes the newly marked terms into the Astro frontmatter in order', async () => {
    const { data } = await run('KV 与 GQA，GQA', { astro: { frontmatter: {} } });
    expect(data.astro.frontmatter.glossaryMarked).toEqual(['KV', 'GQA']);
  });

  it('reports only terms marked in this render', async () => {
    const { data } = await run('KV 与 GQA', { glossarySeen: new Set(['GQA']), astro: { frontmatter: {} } });
    expect(data.astro.frontmatter.glossaryMarked).toEqual(['KV']);
  });
});
````

- [ ] **Step 2: 运行，确认失败**

Run: `npx vitest run tests/unit/rehype-glossary.test.ts`
Expected: FAIL（无法解析 `../../src/lib/rehype-glossary`）

- [ ] **Step 3: 实现 `src/lib/rehype-glossary.ts`**

```ts
import type { Element, Root } from 'hast';
import { GLOSSARY } from '../data/glossary';
import { buildIndex, glossaryId, type GlossaryIndex } from './glossary';
import type { GlossaryData } from './types';

/** 这些元素里的文字不标注：链接、按钮、代码、标题、公式等 */
const SKIP_TAGS = new Set(['a', 'button', 'code', 'pre', 'kbd', 'script', 'style', 'svg', 'math', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']);

/** hast 元素、文本，以及 MDX 的 JSX 元素（mdxJsxFlowElement / mdxJsxTextElement）共用的最小结构 */
interface AnyNode {
  type: string;
  value?: string;
  tagName?: string;
  properties?: Record<string, unknown>;
  children?: AnyNode[];
}

/** vfile.data 上约定的字段 */
interface GlossaryFileData {
  /** 调用方传入、跨多次渲染共享的"已标注"集合；没有则每个文件单独计算 */
  glossarySeen?: Set<string>;
  astro?: { frontmatter?: Record<string, unknown> };
}

/** 包住缩写的按钮：点一下打开同 id 的弹出框；anchor-name 让弹出框能定位到它旁边 */
export function glossaryButton(term: string): Element {
  const id = glossaryId(term);
  return {
    type: 'element',
    tagName: 'button',
    properties: { type: 'button', className: ['gl'], popoverTarget: id, dataTerm: term, style: `anchor-name: --${id}` },
    children: [{ type: 'text', value: term }],
  };
}

function skipped(node: AnyNode): boolean {
  if (node.tagName && SKIP_TAGS.has(node.tagName)) return true;
  const cls = node.properties?.className;
  return Array.isArray(cls) && cls.some((c) => String(c).startsWith('katex'));
}

/** 把一段文字里还没标注过的词条包成按钮；没有可标注的词时返回 null */
function splitText(value: string, pattern: RegExp, seen: Set<string>): AnyNode[] | null {
  const out: AnyNode[] = [];
  let last = 0;
  for (const m of value.matchAll(pattern)) {
    const term = m[0];
    if (seen.has(term)) continue;
    seen.add(term);
    if (m.index > last) out.push({ type: 'text', value: value.slice(last, m.index) });
    out.push(glossaryButton(term) as AnyNode);
    last = m.index + term.length;
  }
  if (out.length === 0) return null;
  if (last < value.length) out.push({ type: 'text', value: value.slice(last) });
  return out;
}

function walk(node: AnyNode, index: GlossaryIndex, seen: Set<string>): void {
  const children = node.children;
  if (!children || !index.pattern) return;
  for (let i = 0; i < children.length; i++) {
    const child = children[i];
    if (child.type === 'text') {
      const parts = splitText(child.value ?? '', index.pattern, seen);
      if (parts) {
        children.splice(i, 1, ...parts);
        i += parts.length - 1;
      }
    } else if (child.type === 'element' || child.type === 'mdxJsxFlowElement' || child.type === 'mdxJsxTextElement') {
      if (!skipped(child)) walk(child, index, seen);
    }
  }
}

/**
 * 把每个缩写表词条在"本页"第一次出现的地方包成 <button class="gl">。
 * 本次新标注的词按顺序写进 Astro 的 frontmatter.glossaryMarked，页面通过 render(entry).remarkPluginFrontmatter 读取。
 */
export function rehypeGlossary(options: { glossary?: GlossaryData } = {}) {
  const index = buildIndex(options.glossary ?? GLOSSARY);
  return (tree: Root, file: { data: unknown }) => {
    const data = file.data as GlossaryFileData;
    const seen = data.glossarySeen ?? new Set<string>();
    const before = seen.size;
    walk(tree as unknown as AnyNode, index, seen);
    // Set 按插入顺序迭代，新标注的词都在末尾
    const marked = [...seen].slice(before);
    if (data.astro?.frontmatter) data.astro.frontmatter.glossaryMarked = marked;
  };
}
```

- [ ] **Step 4: 运行，确认通过**

Run: `npx vitest run tests/unit/rehype-glossary.test.ts`
Expected: PASS。

如果按钮的属性顺序或写法和 `BTN` 不一致，说明 hast-util-to-html 的序列化方式不同。这时以实际输出为准修正 `BTN`，但必须保留这几样：
- `type="button"`
- `class="gl"`
- `popovertarget`
- `data-term`
- `style` 里的 `anchor-name: --gl-…`

- [ ] **Step 5: 写 markdown.ts 的失败测试**

在 `tests/unit/markdown.test.ts` 末尾追加：

```ts
describe('glossary marking', () => {
  it('marks first occurrences and records them in the shared seen set', async () => {
    const seen = new Set<string>();
    const first = await renderMarkdown('GQA 与 MHA，GQA', { glossarySeen: seen });
    expect(first.match(/class="gl"/g)).toHaveLength(2);
    expect(first).toContain('data-term="GQA"');
    expect(first).toContain('data-term="MHA"');
    const second = await renderMarkdown('GQA 再次出现', { glossarySeen: seen });
    expect(second).not.toContain('class="gl"');
    expect([...seen]).toEqual(['GQA', 'MHA']);
  });
  it('does not mark anything without options', async () => {
    expect(await renderMarkdown('GQA')).toBe('<p>GQA</p>');
  });
  it('renderInline passes the seen set through and still drops the paragraph', async () => {
    const html = await renderInline('BF16 显存', { glossarySeen: new Set() });
    expect(html.startsWith('<button')).toBe(true);
    expect(html).toContain('data-term="BF16"');
  });
});
```

- [ ] **Step 6: 运行，确认失败**

Run: `npx vitest run tests/unit/markdown.test.ts`
Expected: FAIL（第一和第三个新测试找不到 `class="gl"`）

- [ ] **Step 7: 实现 `src/lib/markdown.ts`**

整个文件替换为：

```ts
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkMath from 'remark-math';
import remarkRehype from 'remark-rehype';
import rehypeKatex from 'rehype-katex';
import rehypeStringify from 'rehype-stringify';
import { rehypeGlossary } from './rehype-glossary';

const base = () => unified().use(remarkParse).use(remarkMath).use(remarkRehype).use(rehypeKatex);
const plain = base().use(rehypeStringify);
const marking = base().use(rehypeGlossary).use(rehypeStringify);

export interface RenderOptions {
  /** 传入时标注缩写：只标 seen 里还没有的词的第一次出现，并把它们加进 seen */
  glossarySeen?: Set<string>;
}

/** 头部字段（keyPoints、问答）里的 Markdown → HTML。内容由我们自己撰写，不处理用户输入。 */
export async function renderMarkdown(md: string, opts: RenderOptions = {}): Promise<string> {
  const file = opts.glossarySeen
    ? await marking.process({ value: md, data: { glossarySeen: opts.glossarySeen } })
    : await plain.process(md);
  return String(file).trim();
}

/** 单段文字的行内渲染：去掉外层 <p>。 */
export async function renderInline(md: string, opts: RenderOptions = {}): Promise<string> {
  const html = await renderMarkdown(md, opts);
  const m = /^<p>([\s\S]*)<\/p>$/.exec(html);
  return m ? m[1] : html;
}
```

- [ ] **Step 8: 运行全部单元测试**

Run: `npm test`
Expected: PASS（全部通过，包括原有的 markdown 测试）

- [ ] **Step 9: Commit**

```bash
git add src/lib/rehype-glossary.ts src/lib/markdown.ts tests/unit/rehype-glossary.test.ts tests/unit/markdown.test.ts
git commit -m "feat: rehype plugin that marks the first occurrence of each glossary term"
```

---

### Task 3: 详解页接入——本页缩写、弹出框、跨题标注

**Files:**
- Modify: `src/lib/glossary.ts`（追加 `PageAbbr`、`pageTerms`、`pageAbbrs`）
- Modify: `tests/unit/glossary.test.ts`
- Modify: `astro.config.ts`
- Modify: `src/styles/global.css`
- Create: `src/components/content/AbbrList.astro`
- Create: `src/components/content/AbbrPopovers.astro`
- Modify: `src/components/content/QuestionItem.astro`
- Modify: `src/pages/[module]/[topic].astro`
- Create: `tests/e2e/glossary.spec.ts`

**Interfaces:**
- Consumes：
  - `rehypeGlossary`（Task 2，写入 `frontmatter.glossaryMarked`）
  - `renderMarkdown` / `renderInline` 的 `{ glossarySeen }` 选项（Task 2）
  - `buildIndex`、`findTerms`、`proseOf`、`glossaryId`（Task 1）
  - `GLOSSARY`（Task 1）
- Produces：
  - `PageAbbr extends GlossaryEntry { id: string; href?: string; topicTitle?: string }`
  - `pageTerms(texts: string[], extra: Iterable<string>, index: GlossaryIndex): string[]`
  - `pageAbbrs(terms: string[], index: GlossaryIndex, currentTopic: string, link: (topicId: string) => { title: string; href: string }): PageAbbr[]`
  - `QuestionItem` 新增可选 prop `html?: { q: string; a: string }`。Task 4 还会再加 `figureHref`。
- DOM 约定，Task 4 和测试都依赖这些：
  - 弹出框是 `div#gl-xx[popover].gl-pop[data-pagefind-ignore]`
  - 本页缩写是 `#overview .abbrs dl > div > dt + dd`

- [ ] **Step 1: 写 `pageTerms` / `pageAbbrs` 的失败测试**

在 `tests/unit/glossary.test.ts`：
- import 列表里加上 `pageAbbrs, pageTerms`；
- 文件末尾追加：

```ts
describe('pageTerms', () => {
  it('lists terms across page texts in order of first appearance, skipping code and math', () => {
    const texts = ['MHA / GQA', '用 `RoPE` 和 $KV$', 'KV cache 与 BF16，GQA'];
    const idx = buildIndex({ entries: [entry('MHA'), entry('GQA'), entry('RoPE'), entry('KV cache'), entry('BF16')], ignore: [] });
    expect(pageTerms(texts, [], idx)).toEqual(['MHA', 'GQA', 'KV cache', 'BF16']);
  });
  it('appends marked terms the text scan missed, ignoring unknown ones', () => {
    expect(pageTerms(['GQA'], ['RoPE', 'GQA', 'NOPE'], index)).toEqual(['GQA', 'RoPE']);
  });
});

describe('pageAbbrs', () => {
  const idx = buildIndex({
    entries: [entry('GQA'), { ...entry('MHA'), topic: 'attention-variants' }, { ...entry('TP'), topic: 'parallelism' }],
    ignore: [],
  });
  const link = (id: string) => ({ title: `标题 ${id}`, href: `/x/${id}/` });
  it('adds the popover id and a topic link only when the topic is another page', () => {
    expect(pageAbbrs(['GQA', 'MHA', 'TP'], idx, 'attention-variants', link)).toEqual([
      { ...entry('GQA'), id: 'gl-gqa', href: undefined, topicTitle: undefined },
      { ...entry('MHA'), topic: 'attention-variants', id: 'gl-mha', href: undefined, topicTitle: undefined },
      { ...entry('TP'), topic: 'parallelism', id: 'gl-tp', href: '/x/parallelism/', topicTitle: '标题 parallelism' },
    ]);
  });
});
```

- [ ] **Step 2: 运行，确认失败**

Run: `npx vitest run tests/unit/glossary.test.ts`
Expected: FAIL（`pageTerms is not a function`）

- [ ] **Step 3: 实现，在 `src/lib/glossary.ts` 末尾追加**

```ts
/** 详解页上展示的一条缩写 */
export interface PageAbbr extends GlossaryEntry {
  /** 弹出框 id，等于 glossaryId(term) */
  id: string;
  /** 详解链接：词条有 topic 且不是当前页时才有 */
  href?: string;
  topicTitle?: string;
}

/**
 * 本页缩写，按第一次出现的顺序。
 * texts：页面上的 Markdown 片段，按页面顺序排列。
 * extra：插件标注过、但文字扫描可能漏掉的词（例如只出现在 JSX 子元素里），补在最后。
 */
export function pageTerms(texts: string[], extra: Iterable<string>, index: GlossaryIndex): string[] {
  const found = texts.flatMap((s) => findTerms(proseOf(s), index));
  return unique([...found, ...[...extra].filter((t) => index.byTerm.has(t))]);
}

export function pageAbbrs(
  terms: string[],
  index: GlossaryIndex,
  currentTopic: string,
  link: (topicId: string) => { title: string; href: string },
): PageAbbr[] {
  return terms.map((term) => {
    const e = index.byTerm.get(term)!;
    const target = e.topic && e.topic !== currentTopic ? link(e.topic) : undefined;
    return { ...e, id: glossaryId(term), href: target?.href, topicTitle: target?.title };
  });
}
```

- [ ] **Step 4: 运行，确认通过**

Run: `npx vitest run tests/unit/glossary.test.ts`
Expected: PASS

- [ ] **Step 5: 写失败的 E2E `tests/e2e/glossary.spec.ts`**

```ts
import { expect, test } from '@playwright/test';

const URL = 'transformer/attention-variants/';
const TERMS = ['MHA', 'MQA', 'GQA', 'MLA', 'KV', 'RoPE', 'BF16', 'TP'];

test('the TL;DR box lists every abbreviation on the page in order of appearance', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#overview .abbrs__label')).toHaveText('本页缩写');
  await expect(page.locator('#overview .abbrs dt')).toHaveText(TERMS);
  await expect(page.locator('#overview .abbrs dd').first()).toHaveText('Multi-Head Attention 多头注意力');
});

test('each abbreviation is marked once, at its first occurrence outside the TL;DR box', async ({ page }) => {
  await page.goto(URL);
  for (const term of TERMS) await expect(page.locator(`.gl[data-term="${term}"]`)).toHaveCount(1);
  await expect(page.locator('.prose .gl[data-term="MHA"]')).toHaveCount(1);
  await expect(page.locator('#interview .gl[data-term="BF16"]')).toHaveCount(1);
  await expect(page.locator('#overview .gl')).toHaveCount(0);
  await expect(page.locator(':is(h1, h2, h3, a, code, pre, .katex) .gl')).toHaveCount(0);
});

test('clicking an abbreviation opens its full name; Escape and outside clicks close it', async ({ page }) => {
  await page.goto(URL);
  const term = page.locator('.prose .gl[data-term="MHA"]');
  const pop = page.locator('#gl-mha');
  await expect(pop).toBeHidden();
  await expect(pop).toHaveAttribute('data-pagefind-ignore');
  await term.click();
  await expect(pop).toBeVisible();
  await expect(pop).toContainText('Multi-Head Attention');
  await expect(pop).toContainText('多头注意力');
  await expect(pop).toContainText('每个 query head 都有自己独立的一组 K/V');
  await page.keyboard.press('Escape');
  await expect(pop).toBeHidden();
  await term.click();
  await expect(pop).toBeVisible();
  await page.mouse.click(4, 300);
  await expect(pop).toBeHidden();
});

test('an open popover sits below its term and inside the viewport', async ({ page }) => {
  await page.goto(URL);
  const vw = page.viewportSize()!.width;
  for (const term of ['MHA', 'BF16', 'RoPE']) {
    const btn = page.locator(`.gl[data-term="${term}"]`);
    await btn.scrollIntoViewIfNeeded();
    await btn.click();
    const pop = page.locator(`#gl-${term.toLowerCase()}`);
    await expect(pop).toBeVisible();
    const b = (await btn.boundingBox())!;
    const p = (await pop.boundingBox())!;
    expect(p.y).toBeGreaterThanOrEqual(b.y + b.height - 1);
    expect(p.x).toBeGreaterThanOrEqual(0);
    expect(p.x + p.width).toBeLessThanOrEqual(vw);
    await page.keyboard.press('Escape');
  }
});

test('the popover stays inside the viewport when its term sits at the right edge', async ({ page }) => {
  await page.goto(URL);
  await page.evaluate(() => {
    const btn = document.querySelector('.prose .gl[data-term="MHA"]')!;
    const p = document.createElement('p');
    p.style.textAlign = 'right';
    p.append(btn);
    document.querySelector('.prose')!.prepend(p);
  });
  await page.locator('.gl[data-term="MHA"]').click();
  const p = (await page.locator('#gl-mha').boundingBox())!;
  expect(p.x).toBeGreaterThanOrEqual(0);
  expect(p.x + p.width).toBeLessThanOrEqual(page.viewportSize()!.width);
});

test('the quiz page does not mark abbreviations', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.locator('.qi').first()).toBeVisible();
  await expect(page.locator('.gl')).toHaveCount(0);
});
```

- [ ] **Step 6: 构建并运行，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/glossary.spec.ts`
Expected: FAIL（找不到 `.abbrs__label` / `.gl`），只有 quiz 那一条通过。

- [ ] **Step 7: 插件接入 MDX 正文**

`astro.config.ts`：
- 加一行 `import { rehypeGlossary } from './src/lib/rehype-glossary';`
- 把 `rehypePlugins: [rehypeKatex, rehypeSectionLabels],` 改为 `rehypePlugins: [rehypeKatex, rehypeSectionLabels, rehypeGlossary],`

- [ ] **Step 8: `.gl` 按钮样式**

在 `src/styles/global.css` 末尾追加：

```css
/* 缩写首次出现：看起来是正文文字 + 虚下划线，点一下打开弹出框（按钮由 rehype-glossary 生成） */
.gl {
  font: inherit;
  letter-spacing: inherit;
  color: inherit;
  background: none;
  border: 0;
  padding: 0;
  margin: 0;
  cursor: help;
  text-decoration: underline dotted var(--accent);
  text-decoration-thickness: 1.5px;
  text-underline-offset: 3px;
}
.gl:hover,
.gl:focus-visible {
  color: var(--accent);
}
```

- [ ] **Step 9: 新建 `src/components/content/AbbrList.astro`**

```astro
---
import type { PageAbbr } from '@/lib/glossary';

interface Props {
  items: PageAbbr[];
}
const { items } = Astro.props;
---
{
  items.length > 0 && (
    <div class="abbrs">
      <p class="abbrs__label" id="abbrs-label">本页缩写</p>
      <dl aria-labelledby="abbrs-label">
        {items.map((a) => (
          <div class="abbrs__item">
            <dt class="mono">{a.term}</dt>
            <dd>{a.full} <span class="abbrs__zh">{a.zh}</span></dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

<style>
  .abbrs { margin: 0.6rem 0 0.5rem; padding-top: 0.5rem; border-top: 1px dashed var(--border); font-size: 0.8rem; line-height: 1.6; }
  .abbrs__label { margin: 0 0 2px; font-size: 0.7rem; letter-spacing: 0.08em; color: var(--text-2); }
  .abbrs dl { display: flex; flex-wrap: wrap; gap: 2px 16px; margin: 0; }
  .abbrs__item { display: flex; gap: 6px; align-items: baseline; }
  .abbrs dt { font-weight: 600; color: var(--accent); }
  .abbrs dd { margin: 0; }
  .abbrs__zh { color: var(--text-2); }
</style>
```

- [ ] **Step 10: 新建 `src/components/content/AbbrPopovers.astro`**

```astro
---
import type { PageAbbr } from '@/lib/glossary';

interface Props {
  items: PageAbbr[];
}
const { items } = Astro.props;
---
{
  items.map((a) => (
    <div id={a.id} popover class="gl-pop" style={`position-anchor: --${a.id}`} data-pagefind-ignore>
      <p class="gl-pop__title"><strong class="mono">{a.term}</strong> · {a.full} · {a.zh}</p>
      <p class="gl-pop__desc">{a.desc}</p>
      {a.href && <a class="gl-pop__link" href={a.href}>→ 详解：{a.topicTitle}</a>}
    </div>
  ))
}

<style>
  .gl-pop {
    width: min(320px, calc(100vw - 24px));
    box-sizing: border-box;
    padding: 10px 14px;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    background: var(--surface);
    color: var(--text);
    box-shadow: 0 6px 20px rgb(0 0 0 / 0.12);
    font-size: 0.85rem;
    line-height: 1.6;
  }
  .gl-pop p { margin: 0; }
  .gl-pop p + p { margin-top: 2px; }
  .gl-pop__title strong { color: var(--accent); }
  .gl-pop__desc { color: var(--text-2); }
  .gl-pop__link { display: inline-block; margin-top: 4px; font-size: 0.8rem; }
  /*
   * 支持 anchor positioning：贴在缩写下方、左边对齐缩写；靠近右边缘时整体左移，两侧始终留 12px；
   * 下方放不下时翻到上方。不支持时保持浏览器默认的居中显示。
   * （不用 position-area 的 span-left / span-right：手机上居中的词两边都放不下 320px，会全部判定失败。）
   */
  @supports (position-anchor: --a) {
    .gl-pop {
      inset: auto;
      margin: 0;
      top: calc(anchor(bottom) + 6px);
      left: clamp(12px, anchor(left), calc(100vw - 12px - min(320px, 100vw - 24px)));
      position-try-fallbacks: flip-block;
    }
  }
</style>
```

- [ ] **Step 11: QuestionItem 接收预渲染的 HTML**

在 `src/components/content/QuestionItem.astro` 里：

`Props` 加一项：

```ts
  /** 页面预先渲染好的题干和答案 HTML（详解页用它跨题共享缩写标注）；不传时组件自己渲染 */
  html?: { q: string; a: string };
```

把：

```ts
const { question: q, topicId, topicTitle, moduleId, showSource = false } = Astro.props;
const qHtml = await renderInline(q.q);
const answer = await renderMarkdown(q.a);
```

改为：

```ts
const { question: q, topicId, topicTitle, moduleId, showSource = false, html } = Astro.props;
const qHtml = html?.q ?? (await renderInline(q.q));
const answer = html?.a ?? (await renderMarkdown(q.a));
```

- [ ] **Step 12: 详解页 `src/pages/[module]/[topic].astro`**

1. import 区追加：

```ts
import AbbrList from '@/components/content/AbbrList.astro';
import AbbrPopovers from '@/components/content/AbbrPopovers.astro';
import { GLOSSARY } from '@/data/glossary';
import { buildIndex, pageAbbrs, pageTerms } from '@/lib/glossary';
```

   并把 `import { renderInline } from '@/lib/markdown';` 改为 `import { renderInline, renderMarkdown } from '@/lib/markdown';`。

2. 把 `const { Content, headings } = await render(entry);` 改为 `const { Content, headings, remarkPluginFrontmatter } = await render(entry);`。紧跟在 `const related = …` 那一行后面插入：

```ts
// 缩写：正文里已标注过的词由插件写入；题目按页面顺序逐题渲染、共享 seen，只标剩下的第一次出现。
// 不能交给各个 QuestionItem 自己渲染——Astro 并行渲染同级组件，顺序没有保证。
const seen = new Set<string>((remarkPluginFrontmatter.glossaryMarked as string[] | undefined) ?? []);
const questionHtml: { q: string; a: string }[] = [];
for (const q of t.questions) {
  questionHtml.push({
    q: await renderInline(q.q, { glossarySeen: seen }),
    a: await renderMarkdown(q.a, { glossarySeen: seen }),
  });
}
const glossaryIndex = buildIndex(GLOSSARY);
const abbrs = pageAbbrs(
  pageTerms(
    [t.title, t.summary, ...t.stats.map((s) => s.label), ...t.keyPoints, t.body, ...t.questions.flatMap((q) => [q.q, q.a])],
    seen,
    glossaryIndex,
  ),
  glossaryIndex,
  t.id,
  (id) => {
    const target = site.getTopic(id);
    return { title: target.title, href: withBase(`${target.module}/${target.id}/`) };
  },
);
```

3. 在 TL;DR 里，`<ul class="keypoints">…</ul>` 后面加一行 `<AbbrList items={abbrs} />`。

4. 面试题改为传入预渲染的 HTML：

```astro
        {t.questions.map((q, i) => <QuestionItem question={q} topicId={t.id} topicTitle={t.title} moduleId={t.module} html={questionHtml[i]} />)}
```

5. 在 `<div class="detail">…</div>` 的结束标签之后、`</BaseLayout>` 之前加一行 `<AbbrPopovers items={abbrs} />`。

- [ ] **Step 13: 构建并运行 glossary E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/glossary.spec.ts`
Expected: PASS（desktop + mobile 全部通过）。

按失败的测试排查：
- **"marked once" 失败，MHA 在 `#interview` 里又标了一次：** 说明 `remarkPluginFrontmatter.glossaryMarked` 没有读到。先在页面里临时 `console.log(remarkPluginFrontmatter)` 确认字段名，不要绕开插件改用文字扫描。
- **"inside the viewport" 失败：** 调整 `.gl-pop` 的 `left` / `top` 计算（例如把 `clamp()` 换成等价的 `max(12px, min(anchor(left), …))`），不要放宽测试。

- [ ] **Step 14: 完整检查**

Run: `npm test && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部通过（原有的 clamp、quiz、search、topic 等用例不受影响）。然后用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出。

- [ ] **Step 15: Commit**

```bash
git add src/lib/glossary.ts tests/unit/glossary.test.ts astro.config.ts src/styles/global.css src/components/content/AbbrList.astro src/components/content/AbbrPopovers.astro src/components/content/QuestionItem.astro 'src/pages/[module]/[topic].astro' tests/e2e/glossary.spec.ts
git commit -m "feat: abbreviation list in TL;DR and first-occurrence popovers on topic pages"
```

---

### Task 4: 并排对比图 + 对比题链回图示

**Files:**
- Modify: `src/styles/tokens.css`
- Create: `src/components/content/HeadShareCompare.astro`
- Modify: `src/content/topics/transformer/attention-variants.mdx`
- Modify: `src/components/content/QuestionItem.astro`
- Modify: `src/pages/[module]/[topic].astro`
- Modify: `README.md`
- Create: `tests/e2e/figure.spec.ts`

**Interfaces:**
- Consumes：
  - `findSection`（`src/lib/sections.ts`，标题 '图示' 对应 key 'visual'）
  - `headings`（页面里 `render(entry)` 的返回值，元素形如 `{ depth, slug, text }`）
  - QuestionItem 的 `html` prop（Task 3）
- Produces：
  - `HeadShareCompare` 组件，props 为 `{ heads: number; panels: Panel[] }`，默认 slot 是图注。其中 `Panel { name: string; note: string; kv: number | 'latent'; cache: number; ratio?: string }`。
  - DOM：`figure.hsc`、`.hsc__panel[data-hsc-panel=<name>]`、`.hsc__name`、`.hsc__q`、`.hsc__kv`、`.hsc__lat`、`.hsc__ln`、`.hsc__bar > .hsc__fill`、`figcaption.hsc__cap`。
  - QuestionItem 新增可选 prop `figureHref?: string`，只对 `type === '对比'` 的题渲染 `a.qi__fig`。

- [ ] **Step 1: 写失败的 E2E `tests/e2e/figure.spec.ts`**

```ts
import { expect, test } from '@playwright/test';

const URL = 'transformer/attention-variants/';

test('the visual section sits between intuition and derivation', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导']);
  await expect(page.locator('h2[data-label="02 // visual"]')).toHaveText('图示');
  await expect(page.locator('nav.toc a', { hasText: '图示' })).toHaveCount(1);
});

test('four panels show how query heads share K/V, with the cache on one scale', async ({ page }) => {
  await page.goto(URL);
  const fig = page.locator('figure.hsc');
  await expect(fig.locator('.hsc__name')).toHaveText(['MHA', 'MQA', 'GQA', 'MLA']);
  // [query head, KV 方块, latent 条, 条宽比例]；MLA 的那个 KV 方块是共享的解耦 RoPE key
  const expected: Record<string, [number, number, number, number]> = {
    MHA: [8, 8, 0, 1],
    MQA: [8, 1, 0, 0.125],
    GQA: [8, 2, 0, 0.25],
    MLA: [8, 1, 1, 0.28125],
  };
  for (const [name, [q, kv, lat, ratio]] of Object.entries(expected)) {
    const panel = fig.locator(`[data-hsc-panel="${name}"]`);
    await expect(panel.locator('.hsc__q')).toHaveCount(q);
    await expect(panel.locator('.hsc__kv')).toHaveCount(kv);
    await expect(panel.locator('.hsc__lat')).toHaveCount(lat);
    await expect(panel.locator('.hsc__ln')).toHaveCount(8);
    const r = await panel.evaluate(
      (el) => el.querySelector('.hsc__fill')!.getBoundingClientRect().width / el.querySelector('.hsc__bar')!.clientWidth,
    );
    expect(r).toBeCloseTo(ratio, 2);
  }
  await expect(fig.locator('[data-hsc-panel="GQA"] svg')).toHaveAttribute('aria-label', 'GQA：8 个 query head，2 组 K/V');
  await expect(fig.locator('[data-hsc-panel="MLA"] svg')).toHaveAttribute('aria-label', 'MLA：8 个 query head，共享一个低秩 latent');
  await expect(fig.locator('[data-hsc-panel="MQA"] .hsc__val')).toHaveText('2·dh（1/8）');
  await expect(fig.locator('figcaption .katex').first()).toBeVisible();
});

test('panels form one row on desktop and a 2×2 grid on mobile without horizontal scroll', async ({ page }, info) => {
  await page.goto(URL);
  const tops = await page
    .locator('figure.hsc .hsc__panel')
    .evaluateAll((els) => els.map((e) => Math.round(e.getBoundingClientRect().top)));
  expect(tops).toHaveLength(4);
  if (info.project.name === 'mobile') {
    expect(tops[0]).toBe(tops[1]);
    expect(tops[2]).toBe(tops[3]);
    expect(tops[2]).toBeGreaterThan(tops[0]);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  } else {
    expect(new Set(tops).size).toBe(1);
  }
});

test('only comparison questions link back to the figure', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  const link = page.locator('.qi[data-qid="attn-variants-why-gqa"] .qi__fig');
  await expect(link).toHaveText('↑ 回看图示对比');
  await expect(link).toHaveAttribute('href', '#图示');
  await link.click();
  await expect(page.locator('h2[data-key="visual"]')).toBeInViewport();
});

test('the quiz page has no figure links', async ({ page }) => {
  await page.goto('quiz/');
  await expect(page.locator('.qi').first()).toBeVisible();
  await expect(page.locator('.qi__fig')).toHaveCount(0);
});
```

- [ ] **Step 2: 构建并运行，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/figure.spec.ts`
Expected: FAIL（没有「图示」一节和 `figure.hsc`），只有 quiz 那一条通过。

- [ ] **Step 3: 颜色 token**

在 `src/styles/tokens.css` 中：
- `:root` 里 `--dot: #d0d7de;` 后面加 `--viz-latent: #8250df;`
- `html[data-theme='dark']` 里 `--dot: #2a3038;` 后面加 `--viz-latent: #a371f7;`

- [ ] **Step 4: 新建 `src/components/content/HeadShareCompare.astro`**

```astro
---
/**
 * 并排对比"query head 怎么共享 K/V"：每个面板画 query head → KV head 的连线，
 * 底部条是每个 token、每层要缓存的数（单位 d_h），所有面板同一比例尺。默认 slot 是图注（Markdown）。
 */
interface Panel {
  name: string;
  note: string;
  /** KV head 个数；'latent' 表示 MLA 式低秩 latent 缓存 */
  kv: number | 'latent';
  /** 每 token、每层缓存的数，单位 d_h */
  cache: number;
  /** 数值后面的补充说明，如 '1/8' */
  ratio?: string;
}
interface Props {
  heads: number;
  panels: Panel[];
}
const { heads, panels } = Astro.props;

const W = 200; // SVG 宽
const PAD = 14; // 左右留白
const R = 6; // query head 半径
const QY = 14; // query head 圆心 y
const KY = 64; // KV 方块顶边 y
const KS = 12; // KV 方块边长
const H = KY + KS + 4; // SVG 高

const qx = (h: number) => PAD + ((W - 2 * PAD) * (h + 0.5)) / heads;
const maxCache = Math.max(...panels.map((p) => p.cache));
const fmt = (n: number) => String(Number(n.toFixed(2)));

interface Shape {
  qs: number[];
  lines: { from: number; to: number }[];
  kvs: number[];
  latent?: { x: number; w: number };
  label: string;
}

function shape(p: Panel): Shape {
  const qs = Array.from({ length: heads }, (_, h) => qx(h));
  if (p.kv === 'latent') {
    const x0 = W * 0.28;
    const x1 = W * 0.66;
    return {
      qs,
      lines: qs.map((x, h) => ({ from: x, to: x0 + ((x1 - x0) * (h + 0.5)) / heads })),
      kvs: [x1 + 10 + KS / 2], // 所有 head 共享的解耦 RoPE key
      latent: { x: x0, w: x1 - x0 },
      label: `${p.name}：${heads} 个 query head，共享一个低秩 latent`,
    };
  }
  const kv = p.kv;
  const group = (h: number) => Math.floor((h * kv) / heads);
  const kvs = Array.from({ length: kv }, (_, j) => {
    const members = qs.filter((_, h) => group(h) === j);
    return members.reduce((s, x) => s + x, 0) / members.length;
  });
  return {
    qs,
    lines: qs.map((x, h) => ({ from: x, to: kvs[group(h)] })),
    kvs,
    label: `${p.name}：${heads} 个 query head，${kv} 组 K/V`,
  };
}
const shapes = panels.map(shape);
const cols = Math.min(panels.length, 4);
---
<figure class="hsc" style={`--cols: ${cols}`}>
  <div class="hsc__board">
    <div class="hsc__grid">
      {
        panels.map((p, i) => {
          const s = shapes[i];
          const latent = p.kv === 'latent';
          return (
            <div class="hsc__panel" data-hsc-panel={p.name}>
              <div class="hsc__name mono">{p.name}</div>
              <div class="hsc__note">{p.note}</div>
              <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={s.label}>
                {s.lines.map((l) => (
                  <line class:list={['hsc__ln', { 'hsc__ln--dashed': latent }]} x1={l.from} y1={QY + R} x2={l.to} y2={KY} />
                ))}
                {s.qs.map((x) => <circle class="hsc__q" cx={x} cy={QY} r={R} />)}
                {s.latent && <rect class="hsc__lat" x={s.latent.x} y={KY} width={s.latent.w} height={KS} rx="3" />}
                {s.kvs.map((x) => <rect class="hsc__kv" x={x - KS / 2} y={KY} width={KS} height={KS} rx="2" />)}
              </svg>
              <div class="hsc__bar" aria-hidden="true">
                <span class:list={['hsc__fill', { 'hsc__fill--latent': latent }]} style={`width: ${(p.cache / maxCache) * 100}%`} />
              </div>
              <div class="hsc__val mono">
                {fmt(p.cache)}·d<sub>h</sub>{p.ratio && <span class="hsc__ratio">（{p.ratio}）</span>}
              </div>
            </div>
          );
        })
      }
    </div>
    <div class="hsc__legend">
      <span><i class="hsc__sw hsc__sw--q"></i>query head</span>
      <span><i class="hsc__sw hsc__sw--kv"></i>缓存的 K/V</span>
      <span><i class="hsc__sw hsc__sw--lat"></i>低秩 latent</span>
      <span>底部条：每个 token、每层的 KV cache，同一比例尺</span>
    </div>
  </div>
  <figcaption class="hsc__cap"><slot /></figcaption>
</figure>

<style>
  .hsc { margin: 1rem 0 1.25rem; }
  .hsc__board {
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 12px;
    background-color: var(--surface);
    background-image: radial-gradient(var(--dot) 1px, transparent 1px);
    background-size: 12px 12px;
  }
  .hsc__grid { display: grid; grid-template-columns: repeat(var(--cols), minmax(0, 1fr)); gap: 10px; }
  .hsc__panel { min-width: 0; background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 8px 8px 10px; }
  .hsc__name { font-weight: 700; font-size: 0.9rem; text-align: center; }
  .hsc__note { font-size: 0.72rem; line-height: 1.4; min-height: 2.8em; color: var(--text-2); text-align: center; }
  .hsc svg { display: block; width: 100%; height: auto; margin: 6px 0 8px; }
  .hsc__ln { stroke: var(--text-2); stroke-opacity: 0.55; stroke-width: 1.2; }
  .hsc__ln--dashed { stroke-dasharray: 3 2; }
  .hsc__q { fill: var(--accent); }
  .hsc__kv { fill: var(--warn); }
  .hsc__lat { fill: var(--viz-latent); }
  .hsc__bar { height: 8px; border: 1px solid var(--border); border-radius: 3px; background: var(--surface-2); overflow: hidden; }
  .hsc__fill { display: block; height: 100%; background: var(--warn); }
  .hsc__fill--latent { background: var(--viz-latent); }
  .hsc__val { font-size: 0.75rem; margin-top: 4px; }
  .hsc__ratio { color: var(--text-2); }
  .hsc__legend { display: flex; flex-wrap: wrap; gap: 4px 14px; margin-top: 10px; font-size: 0.75rem; color: var(--text-2); }
  .hsc__sw { display: inline-block; width: 10px; height: 10px; margin-right: 4px; vertical-align: -1px; border-radius: 2px; }
  .hsc__sw--q { background: var(--accent); border-radius: 50%; }
  .hsc__sw--kv { background: var(--warn); }
  .hsc__sw--lat { background: var(--viz-latent); }
  .hsc__cap { margin-top: 8px; font-size: 0.85rem; line-height: 1.6; color: var(--text-2); }
  .hsc__cap :global(p) { margin: 0.2rem 0; }
  @media (max-width: 600px) {
    .hsc__board { padding: 8px; }
    .hsc__grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  }
</style>
```

- [ ] **Step 5: 在 `attention-variants.mdx` 加「图示」一节**

1. 在 `import Callout from '@/components/content/Callout.astro';` 下一行加：

```mdx
import HeadShareCompare from '@/components/content/HeadShareCompare.astro';
```

2. 在 `## 直觉` 一节结尾（`- MLA：不减少 head，…` 那一行之后）和 `## 推导` 之间插入下面这段。JSX 标签和图注之间的空行必须保留，否则图注不会被当作 Markdown 解析：

```mdx
## 图示

<HeadShareCompare
  heads={8}
  panels={[
    { name: 'MHA', note: '每个 head 一组 K/V', kv: 8, cache: 16 },
    { name: 'MQA', note: '所有 head 共享 1 组', kv: 1, cache: 2, ratio: '1/8' },
    { name: 'GQA', note: '分 2 组，组内共享', kv: 2, cache: 4, ratio: '1/4' },
    { name: 'MLA', note: '只缓存低秩 latent', kv: 'latent', cache: 4.5, ratio: '≈ GQA 2.25 组' },
  ]}
>

以 $H = 8$ 个 query head、GQA 分 $G = 2$ 组为例。连线表示每个 query head 读哪一组 K/V；底部条是每个 token、每层要缓存的数，四根条用同一比例尺：MHA 为 $2Hd_h$，GQA 为 $2Gd_h$，MQA 为 $2d_h$。MLA 取 DeepSeek-V2 的设置：latent 维度 $d_c = 4d_h$，外加所有 head 共享的 $d_h/2$ 维解耦 RoPE key，合计 $4.5\,d_h$，相当于只有 2.25 组的 GQA。

</HeadShareCompare>
```

- [ ] **Step 6: QuestionItem 的「回看图示」链接**

在 `src/components/content/QuestionItem.astro` 里：

`Props` 加一项：

```ts
  /** 本页「图示」一节的锚点；有值时，对比题的答案下方显示「↑ 回看图示对比」 */
  figureHref?: string;
```

解构改为：

```ts
const { question: q, topicId, topicTitle, moduleId, showSource = false, html, figureHref } = Astro.props;
```

在 `<button type="button" class="qi__more" …>展开全文 ↓</button>` 的下一行加：

```astro
    {figureHref && q.type === '对比' && <a class="qi__fig" href={figureHref}>↑ 回看图示对比</a>}
```

`<style>` 里 `.qi__src` 那一行之前加：

```css
  .qi__fig { display: block; width: fit-content; font-size: 0.8rem; margin-top: 4px; }
```

- [ ] **Step 7: 详解页传入 `figureHref`**

在 `src/pages/[module]/[topic].astro` 里：

1. 紧跟在 `const related = …` 那一行后面插入：

```ts
const visual = headings.find((h) => h.depth === 2 && findSection(h.text)?.key === 'visual');
const figureHref = visual ? `#${visual.slug}` : undefined;
```

2. 面试题那一行改为：

```astro
        {t.questions.map((q, i) => <QuestionItem question={q} topicId={t.id} topicTitle={t.title} moduleId={t.module} html={questionHtml[i]} figureHref={figureHref} />)}
```

- [ ] **Step 8: README**

在 `README.md`「写一个知识点」的缩写那一条（第 5 条）后面插入新的第 6 条，后面的条目顺延：

```markdown
6. 并排对比图（"query head 怎么共享 K/V"这类）：在 `## 图示` 下用 `import HeadShareCompare from '@/components/content/HeadShareCompare.astro';`，写 `<HeadShareCompare heads={8} panels={[{ name, note, kv, cache, ratio? }]}>图注</HeadShareCompare>`。`kv` 是 KV head 个数或 `'latent'`，`cache` 是每 token、每层缓存的数（单位 d_h）。有「图示」一节时，对比题下方会自动出现「↑ 回看图示对比」。
```

- [ ] **Step 9: 构建并运行 figure E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/figure.spec.ts tests/e2e/glossary.spec.ts`
Expected: PASS（desktop + mobile）。

glossary 的期望不变：RoPE 现在第一次出现在图注里，所以标注落在 `.prose`；但每个词仍然只标注一次，本页缩写的顺序也不变。

- [ ] **Step 10: 完整检查**

Run: `npm test && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部通过。然后用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出。

- [ ] **Step 11: Commit**

```bash
git add src/styles/tokens.css src/components/content/HeadShareCompare.astro src/content/topics/transformer/attention-variants.mdx src/components/content/QuestionItem.astro 'src/pages/[module]/[topic].astro' README.md tests/e2e/figure.spec.ts
git commit -m "feat: side-by-side MHA/MQA/GQA/MLA figure in the visual section, linked from comparison answers"
```
