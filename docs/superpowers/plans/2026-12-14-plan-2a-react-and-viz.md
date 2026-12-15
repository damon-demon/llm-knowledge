# Plan 2a：React 岛 + 可视化组件 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 接入 React，只在需要交互的地方水合。做出 5 个样例知识点要用的 SVG 图元，以及 Explorable、Stepper、Compare 三个组件和全页联动高亮；把 attention-variants 的「图示」迁到 Compare 上。顺带补上 Plan 1 遗留的质量门：类型检查、E2E 端口、CI 加固。

**Architecture:**
- React 组件放在 `src/components/viz/`，由 `@astrojs/react` 渲染：不加 `client:*` 时只在构建期输出静态 HTML，需要交互的组件才加 `client:visible`。
- 几何计算（点的分布、箭头、K/V 连线、步号）是 `src/lib/viz-layout.ts` 里的纯函数，有单元测试；图元只负责把结果画成 SVG。
- 样式全部在 `src/styles/viz.css`，颜色只用 `tokens.css` 的变量，暗色主题自动适配。
- `Compare` 是纯静态的 Astro 组件，由并排面板、演变箭头和维度表组成。
- 联动高亮是一个全页的 DOM 小模块：任何元素写上 `data-hl="key"` 就参与联动，跨多个 Astro 岛和静态 HTML 都有效。

**Tech Stack:**
- Astro 7.5（static）+ MDX
- `@astrojs/react` 7.1 + React 19.3
- TypeScript 7（`tsc`）
- Vitest 4，另加 jsdom 31 做 TSX 交互测试
- Playwright 1.66（desktop 1280×800、mobile 390×844）
- GitHub Actions（Node 24）

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`，见 §7 可视化组件、§10 质量门、§12 第一期交付。
- 本计划是 Plan 2 的前半部分。后半部分是 `docs/superpowers/plans/2026-12-14-plan-2b-annotated-code-and-ci.md`（带标注的手撕代码、pytest、Shiki、对比度），在本计划合并后执行。

## Design decisions

Spec 留了余地的地方，本计划这样定：

1. **Compare 替换 HeadShareCompare。** 删除 `HeadShareCompare.astro`，K/V 共享图改写成 React 组件 `HeadShare`，放进通用的 `Compare` + `ComparePanel`。`figure.spec.ts` 有意更新：加上演变箭头和维度表。手机上默认保持用户在效果图里确认过的 2×2 网格（演变箭头在手机上隐藏，差异看维度表）；内容宽的对比可以写 `mobile="stack"`，改成 spec §7.2 的上下堆叠、箭头朝下。（控制者按用户 2026-12-14 确认的效果图修订）
2. **联动高亮用全页 DOM 模块，不用 spec §7.4 说的 React context。** context 跨不了多个 Astro 岛，也覆盖不到静态 HTML（Compare 的维度表、手撕代码都是静态的）。全页同时只高亮一个 key：电脑上鼠标悬停，触屏上点按切换。
3. **图元用 React TSX 写。** 不加 client 指令时在构建期渲染成静态 SVG，不发任何 JS。
4. **不引入 Motion / D3。** 现在的需求用 CSS transition 加手写几何就够了（YAGNI）。
5. **图元只做 5 个样例知识点要用的。** 有 `Board`（点阵画板）、`Block`（张量方块，可等分成格）、`HeadRow`、`Arrow`、`Slider`。heatmap、timeline 推迟到第二期。
6. **Stepper 不自动播放，任何尺寸都一样。** 只有「上一步 / 下一步」两个按钮；焦点在图内时也可以按 ← / →。
7. **Explorable / Stepper 的 children 是函数**（函数不能作为 props 传进水合的岛），所以每个用法包成一个自己的组件。例如 `KvCacheExplorer`，MDX 里写 `<KvCacheExplorer client:visible />`。
8. **attention-variants 的「推导」加一个 KV cache 计算器（Explorable）**，用来端到端验证水合。Stepper 本期只有 jsdom 单元测试，第一次上页面是在 Plan 3（zero-fsdp / mlp-backprop）。
9. **类型检查 = `astro sync && tsc --noEmit`，只查 .ts / .tsx。** `@astrojs/check` 0.9.12 只支持 TypeScript 5 / 6，和项目的 TypeScript 7 不兼容，所以 .astro 文件的类型检查推迟。
10. **E2E 和 `npm run preview` 默认端口改为 4399。** Playwright 启动 preview 时设 `ASTRO_PREVIEW_BACKGROUND=0`，这样在 AI 助手的终端里 preview 也由 Playwright 管理进程。
11. **CI 加固。**
    - checkout 不保留凭据；
    - 两个 job 都设超时；
    - 加 typecheck 步骤；
    - 失败时上传 `test-results/`（Playwright trace），保留 7 天。内容只有这个公开网站的页面，不含任何凭据。
12. **顺手修掉 Plan 1 遗留的四个小问题：**
    - renderInline 遇到多段落时输出不配对的标签；
    - proseOf 没去掉 `~~~` 围栏；
    - 论文链接只允许 http(s)；
    - 「含手撕」也认正文里的 `## 手撕` 一节。
13. **`@types/node` 从 ^26 降到 ^24**，和 CI 的 Node 24 一致；同时删掉 package.json 里 npm init 留下的 `directories`。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`。只跑某个文件时，在后面加 `-- tests/e2e/<文件>.spec.ts`。
  - E2E 测的是 `dist/`，改了代码要先 `npm run build`。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。
  - 不加 `--host`，不绑定 `0.0.0.0`：所有本地服务只监听本机。
- **完整检查：** `npm run typecheck && npm test && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`。Task 1 加上 `typecheck` 脚本之前，用去掉第一段的版本。
- **依赖：** 只新增本计划列出的依赖，版本照写。
  - 每次改依赖都用 `npx -y npm@11.21.3 install …`。CI 的 Node 24 自带 npm 11.21.3，别的 npm 版本生成的 `package-lock.json` 会让 CI 的 `npm ci` 失败。
  - 改完跑 `npx -y npm@11.21.3 ci`，确认能装上。
- **import 路径：**
  - `src/lib/**`、`src/data/**` 一律用相对路径，因为 `astro.config.ts` 直接 import 这些文件。
  - `src/components/viz/**` 也用相对路径，因为它们被 Vitest 测试，而 `vitest.config.ts` 没有配置 `@/` 别名。
  - `.astro` 组件和页面可以用 `@/`。
- **React：**
  - 默认静态渲染（不加 `client:*`），只有要交互的组件才加 `client:visible`。
  - React 组件没有作用域样式，样式写在 `src/styles/viz.css`。
  - 颜色只用 `src/styles/tokens.css` 里的 CSS 变量，暗色主题靠变量自动切换。
- **每个新组件都要检查：**
  - 两种尺寸：1280×800 和 390×844（Playwright 的 `desktop` / `mobile` 项目）；
  - 亮色和暗色两套主题（`html[data-theme='dark']`）；
  - 不能破坏阅读 / 自测模式（`html[data-mode]`）、答案折叠、缩写弹出框和 Pagefind 搜索索引。
- **界面文案逐字使用：**
  - Stepper 按钮：`← 上一步`、`下一步 →`
  - KV cache 计算器：
    - 滑块：`KV head 数 G`、`序列长度 T`
    - 行名：`MHA（32 组）`、`当前：G = <G>`、`MQA（1 组）`
    - 说明：`32 层、32 个 query head、d<sub>h</sub> = 128、BF16、batch 1（与 Llama 3 8B 相同的配置）`
  - 对比图：
    - 图例：`query head`、`缓存的 K/V`、`低秩 latent`、`底部条：每个 token、每层的 KV cache，同一比例尺`
    - 箭头：`全部共享 1 组`、`放宽到 G 组`、`改为压缩 K/V`
    - 维度表：左上角 `变体`，列名 `KV head 数`、`每 token、每层缓存`、`相对 MHA`、`效果`
- **内容：** 只用公开资料，网站对整个互联网公开。使用包容性用语。
- **分支与提交：** 在 `plan-2a-viz` 分支上工作，每个任务一个提交。不要 push、不要合并，由控制方合并和部署。

---

## File Structure

| 文件 | 职责 |
|---|---|
| `package.json` / `package-lock.json`（改） | 新依赖；`typecheck` 脚本；preview 端口 4399；删 `directories` |
| `tsconfig.json`（改） | JSX 设置；排除 `.venv`、`test-results`、`playwright-report` |
| `playwright.config.ts`（改） | 默认端口 4399；`ASTRO_PREVIEW_BACKGROUND=0` |
| `vitest.config.ts`（改） | 也收 `.test.tsx` |
| `astro.config.ts`（改） | 接入 `react()` |
| `.github/workflows/deploy.yml`（改） | 加固 + typecheck 步骤 |
| `src/lib/markdown.ts`、`glossary.ts`、`content-checks.ts`、`site-model.ts`（改） | 四个遗留修复 |
| `src/lib/viz-layout.ts`（新） | 纯几何函数 |
| `src/lib/kv-cache.ts`（新） | KV cache 字节数 |
| `src/lib/format.ts`（改） | `formatBytes` |
| `src/lib/highlight.ts`（新） | 联动高亮的纯状态转移 |
| `src/components/viz/primitives/*.tsx`、`tone.ts`（新） | 图元 |
| `src/components/viz/Explorable.tsx`、`Stepper.tsx`（新） | 交互外壳：滑块 / 分步 |
| `src/components/viz/KvCacheExplorer.tsx`（新） | attention-variants 的 KV cache 计算器 |
| `src/components/viz/HeadShare.tsx`（新） | 一个变体的 K/V 共享图（Compare 面板内容） |
| `src/components/viz/highlight.ts`（新） | 联动高亮的 DOM 绑定 |
| `src/components/compare/Compare.astro`、`ComparePanel.astro`（新） | 并排对比：面板 + 演变箭头 + 维度表 |
| `src/components/content/HeadShareCompare.astro`（删） | 被 Compare + HeadShare 取代 |
| `src/styles/viz.css`（新）、`src/styles/tokens.css`（改） | 可视化样式；`--viz-muted` |
| `src/layouts/BaseLayout.astro`（改） | 引入 `viz.css`；初始化联动高亮 |
| `src/content/topics/transformer/attention-variants.mdx`（改） | 「图示」迁到 Compare；「推导」加计算器 |
| `tests/unit/*.test.ts(x)`、`tests/e2e/*.spec.ts` | 见各任务 |
| `README.md`（改） | 开发命令、组件写法 |

---

### Task 1: 质量门：类型检查、E2E 端口、CI 加固

**推荐模型：** mid

**Files:**
- Modify: `package.json`
- Modify: `package-lock.json`（由 npm 生成）
- Modify: `tsconfig.json`
- Modify: `playwright.config.ts`
- Modify: `.github/workflows/deploy.yml`
- Modify: `README.md`

**Interfaces:**
- Produces：
  - `npm run typecheck`，执行 `astro sync && tsc --noEmit`；
  - E2E / preview 默认端口 4399；
  - `npm run check` = `npm run typecheck && npm test && npm run build && npm run test:e2e`。

- [ ] **Step 1: 建分支**

```bash
git checkout -b plan-2a-viz
```

- [ ] **Step 2: 确认还没有类型检查**

Run: `npm run typecheck`
Expected: 失败，报 `npm error Missing script: "typecheck"`

- [ ] **Step 3: 改 `package.json` 的脚本，删掉 `directories`**

1. 删掉这 3 行：

```json
  "directories": {
    "doc": "docs"
  },
```

2. 把 `"scripts"` 整块换成：

```json
  "scripts": {
    "test": "vitest run",
    "typecheck": "astro sync && tsc --noEmit",
    "dev": "astro dev",
    "build": "astro build && pagefind --site dist",
    "preview": "astro preview --port 4399",
    "test:e2e": "playwright test",
    "check": "npm run typecheck && npm test && npm run build && npm run test:e2e"
  },
```

- [ ] **Step 4: `@types/node` 换成和 CI 一致的 24，并用 npm 11.21.3 重新生成 lockfile**

```bash
npx -y npm@11.21.3 install -D @types/node@^24.19.5
```

Expected: 成功。`package.json` 的 devDependencies 里变成 `"@types/node": "^24.19.5"`，`package-lock.json` 被更新。可能出现 `npm warn install-scripts … fsevents` 之类的警告，不影响。

- [ ] **Step 5: 排除不该被 tsc 扫描的目录**

`tsconfig.json` 的 `"exclude"` 那一行改为：

```json
  "exclude": ["dist", "node_modules", ".venv", "test-results", "playwright-report"],
```

- [ ] **Step 6: 跑类型检查**

Run: `npm run typecheck`
Expected: `astro sync` 输出几行 `[content] …`，最后一行是 `[types] Generated …`。之后 tsc 没有任何输出，退出码 0。

- [ ] **Step 7: Playwright 默认端口 4399，preview 不自动转入后台**

`playwright.config.ts` 里：

1. 把这两行

```ts
// E2E_PORT: 默认 4321；本机该端口被占用时可改用其他端口，例如 E2E_PORT=4399
const port = process.env.E2E_PORT ?? '4321';
```

改为：

```ts
// E2E_PORT：预览服务器端口，默认 4399（不用 Astro 默认的 4321，避免和本机其他服务冲突）
const port = process.env.E2E_PORT ?? '4399';
```

2. 在 `webServer` 里 `timeout: 120_000,` 的下一行加：

```ts
    // 在 AI 编码助手的终端里，astro preview 会自动转入后台运行；'0' 关掉这个行为，让 Playwright 能管理它的进程
    env: { ASTRO_PREVIEW_BACKGROUND: '0' },
```

- [ ] **Step 8: 加固 CI**

用下面的内容整个替换 `.github/workflows/deploy.yml`。和原来相比的改动：
- build job 加 `timeout-minutes: 30`，deploy job 加 `timeout-minutes: 10`；
- checkout 设 `persist-credentials: false`；
- `npm ci` 之后加 `npm run typecheck`；
- E2E 失败时上传 `test-results/`。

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
    timeout-minutes: 30
    env:
      SITE_URL: https://${{ github.repository_owner }}.github.io
      # 仓库名就是 <owner>.github.io 时，把这一行改成 SITE_BASE: /
      SITE_BASE: /${{ github.event.repository.name }}/
    steps:
      - uses: actions/checkout@v7
        with:
          # 后续步骤不需要 git 凭据，不把 token 留在 .git/config 里
          persist-credentials: false
      - uses: actions/setup-node@v7
        with:
          node-version: 24
          cache: npm
      - run: npm ci
      - run: npm run typecheck
      - run: npm test
      - run: npm run build
      - run: npx playwright install --with-deps chromium
      - run: npm run test:e2e
      # 失败时上传 Playwright 的 trace，方便排查；内容只是这个公开网站的页面，不含任何凭据
      - uses: actions/upload-artifact@v7
        if: failure()
        with:
          name: playwright-test-results
          path: test-results/
          retention-days: 7
          if-no-files-found: ignore
      - uses: actions/upload-pages-artifact@v5
        if: github.event_name != 'pull_request'
        with:
          path: dist

  deploy:
    if: github.event_name != 'pull_request' && github.ref == 'refs/heads/main'
    needs: build
    runs-on: ubuntu-latest
    timeout-minutes: 10
    permissions:
      pages: write
      id-token: write
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - id: deployment
        uses: actions/deploy-pages@v5
      - name: Verify the public site is reachable anonymously
        run: |
          curl --retry 3 --retry-all-errors --fail --silent --show-error --location "${{ steps.deployment.outputs.page_url }}" -o /dev/null
          curl --retry 3 --retry-all-errors --fail --silent --show-error --location "${{ steps.deployment.outputs.page_url }}quiz/" -o /dev/null
          curl --retry 3 --retry-all-errors --fail --silent --show-error --location "${{ steps.deployment.outputs.page_url }}transformer/attention-variants/" -o /dev/null
```

- [ ] **Step 9: README 的开发命令**

把 `README.md` 里从 `## 开发` 到 `## 写一个知识点` 之前的内容整个替换为：

````markdown
## 开发

```bash
npm install
npm run dev          # http://localhost:4321（只监听本机）
npm run typecheck    # 类型检查（astro sync + tsc；只查 .ts / .tsx）
npm test             # 单元测试（Vitest）
npm run build        # 构建 + 生成搜索索引（dist/）
npm run test:e2e     # 端到端测试（会自动启动 npm run preview）
npm run check        # 以上全部
```

首次运行 E2E 前执行一次 `npx playwright install chromium`。E2E 和 `npm run preview` 默认用 4399 端口（只监听本机）；被占用时可用 `E2E_PORT` 指定其他端口，例如 `E2E_PORT=4400 npm run test:e2e`。搜索只在 `build` 之后可用（`npm run preview`）。

````

再把「## 部署」第 4 条里的 `会依次跑单元测试、构建、E2E` 改为 `会依次跑类型检查、单元测试、构建、E2E`。

- [ ] **Step 10: 确认 CI 能用 lockfile 装上**

Run: `npx -y npm@11.21.3 ci`
Expected: 成功，最后是 `added … packages`（可能有 `npm warn install-scripts` 警告），退出码 0。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npm test && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部通过（E2E 有几个 `skipped` 是正常的，它们只在某个项目里跑）。

Run: `lsof -nP -iTCP:4399 -sTCP:LISTEN`
Expected: 没有输出

- [ ] **Step 12: Commit**

```bash
git add package.json package-lock.json tsconfig.json playwright.config.ts .github/workflows/deploy.yml README.md
git commit -m "chore: typecheck gate, E2E port 4399, CI hardening"
```

---

### Task 2: Plan 1 遗留的四个小修复

**推荐模型：** cheap

**Files:**
- Modify: `src/lib/markdown.ts`
- Modify: `src/lib/glossary.ts`
- Modify: `src/lib/content-checks.ts`
- Modify: `src/lib/site-model.ts`
- Test: `tests/unit/markdown.test.ts`
- Test: `tests/unit/glossary.test.ts`
- Test: `tests/unit/content-checks.test.ts`
- Test: `tests/unit/site-model.test.ts`

**Interfaces:**
- Produces（签名不变，只改行为）：
  - `renderInline(md, opts?)`：多段落时原样返回 `<p>…</p>\n<p>…</p>`；
  - `proseOf(md)`：也去掉 `~~~` 围栏；
  - `checkContent(…)`：论文 `url` 必须以 `http://` 或 `https://` 开头；
  - `hasCoding(t)`：有「手撕」题，或正文有一行恰好是 `## 手撕`，都返回 true。

- [ ] **Step 1: 写失败的测试**

1. `tests/unit/markdown.test.ts`：在 `describe('renderInline'` 里、`it('drops the wrapping paragraph'` 那个用例之后插入：

```ts
  it('keeps multi-paragraph input as balanced paragraphs', async () => {
    expect(await renderInline('a\n\nb')).toBe('<p>a</p>\n<p>b</p>');
  });
```

2. `tests/unit/glossary.test.ts`：在 `describe('proseOf'` 里、`it('drops fenced and inline code'` 那个用例之后插入：

```ts
  it('drops tilde fences too', () => {
    expect(abbr('~~~py\nNUM_HEADS = 8\n~~~\nGQA')).toEqual(['GQA']);
  });
```

3. `tests/unit/content-checks.test.ts`：文件末尾追加：

```ts

describe('checkContent: paper links', () => {
  it('accepts http(s) paper urls and rejects other schemes', () => {
    const ok = makeTopic({ papers: [{ title: 'A', url: 'https://example.org/a', year: 2024 }, { title: 'B', arxiv: '2305.13245', year: 2023 }] });
    expect(checkContent({ modules: [makeModule()], topics: [ok], today })).toEqual([]);
    const bad = makeTopic({ papers: [{ title: 'X', url: 'javascript:alert(1)', year: 2024 }] });
    expect(checkContent({ modules: [makeModule()], topics: [bad], today })).toEqual([
      'topic "attention-variants": paper "X" url must start with http:// or https://',
    ]);
  });
});
```

4. `tests/unit/site-model.test.ts`：把整个 `describe('hasCoding', …)` 块换成：

```ts
describe('hasCoding', () => {
  it('is true when a 手撕 question exists', () => {
    expect(hasCoding(t1)).toBe(false);
    expect(hasCoding(t2)).toBe(true);
  });
  it('is also true when the body has a 手撕 section', () => {
    expect(hasCoding(makeTopic({ body: '## 直觉\n\n正文\n\n## 手撕\n\n<AnnotatedCode />' }))).toBe(true);
    expect(hasCoding(makeTopic({ body: '## 直觉\n\n手撕代码见下一节\n\n### 手撕' }))).toBe(false);
  });
});
```

- [ ] **Step 2: 跑测试，确认这 4 个新用例失败**

Run: `npm test`
Expected: 4 个用例 FAIL：
- `keeps multi-paragraph input as balanced paragraphs`：实际是 `a</p>\n<p>b`；
- `drops tilde fences too`：实际多了 `"NUM"`、`"HEADS"`；
- `accepts http(s) paper urls and rejects other schemes`：实际是 `[]`；
- `is also true when the body has a 手撕 section`：实际是 false。

其余用例通过。

- [ ] **Step 3: 实现**

1. `src/lib/markdown.ts`：`renderInline` 里的 `return m ? m[1] : html;` 改为：

```ts
  // 只有一个段落时才去掉 <p>；多段落原样返回，避免留下不配对的 </p><p>
  return m && !/<\/?p[\s>]/.test(m[1]) ? m[1] : html;
```

2. `src/lib/glossary.ts`：`proseOf` 里 ``.replace(/```[\s\S]*?```/g, ' ')`` 的下一行加：

```ts
    .replace(/~~~[\s\S]*?~~~/g, ' ')
```

3. `src/lib/content-checks.ts`：在 `checkContent` 的知识点循环里，`for (const q of t.questions) { … }` 块结束之后、`if (yamlDay(t.updated) > localDay(today)) {` 之前插入：

```ts
    for (const p of t.papers) {
      if (p.url !== undefined && !/^https?:\/\//.test(p.url)) {
        errors.push(`topic "${t.id}": paper "${p.title}" url must start with http:// or https://`);
      }
    }
```

4. `src/lib/site-model.ts`：`hasCoding` 换成：

```ts
/** 含手撕：有"手撕"题，或正文里有 `## 手撕` 一节 */
export function hasCoding(t: TopicData): boolean {
  return t.questions.some((q) => q.type === '手撕') || /^##[ \t]+手撕[ \t]*$/m.test(t.body);
}
```

- [ ] **Step 4: 跑测试，确认全部通过**

Run: `npm test`
Expected: 全部 PASS

- [ ] **Step 5: 完整检查**

Run: `npm run typecheck && npm test && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部通过。

Run: `lsof -nP -iTCP:4399 -sTCP:LISTEN`
Expected: 没有输出

- [ ] **Step 6: Commit**

```bash
git add src/lib/markdown.ts src/lib/glossary.ts src/lib/content-checks.ts src/lib/site-model.ts tests/unit/markdown.test.ts tests/unit/glossary.test.ts tests/unit/content-checks.test.ts tests/unit/site-model.test.ts
git commit -m "fix: balanced multi-paragraph renderInline, tilde fences, http(s) paper links, 手撕 sections"
```

---

### Task 3: 接入 React + 图元 + 几何函数

**推荐模型：** mid

**Files:**
- Modify: `package.json`、`package-lock.json`（新依赖）
- Modify: `astro.config.ts`
- Modify: `tsconfig.json`
- Modify: `vitest.config.ts`
- Create: `src/lib/viz-layout.ts`
- Create: `src/components/viz/primitives/tone.ts`
- Create: `src/components/viz/primitives/Board.tsx`
- Create: `src/components/viz/primitives/Block.tsx`
- Create: `src/components/viz/primitives/HeadRow.tsx`
- Create: `src/components/viz/primitives/Arrow.tsx`
- Create: `src/components/viz/primitives/Slider.tsx`
- Create: `src/styles/viz.css`
- Modify: `src/styles/tokens.css`
- Modify: `src/layouts/BaseLayout.astro`
- Test: `tests/unit/viz-layout.test.ts`
- Test: `tests/unit/primitives.test.tsx`

**Interfaces:**
- Produces（`src/lib/viz-layout.ts`）：
  - `spread(n: number, x0: number, x1: number): number[]`：把区间等分成 n 格，取每格中心；
  - `groupOf(h: number, heads: number, groups: number): number`：相邻的 `heads/groups` 个 head 一组；
  - `arrowHead(x1, y1, x2, y2, size = 7): ArrowHead`，其中 `ArrowHead { points: string; base: { x: number; y: number } }`；
  - `HS = { W: 200, PAD: 14, R: 6, QY: 14, KY: 64, KS: 12, H: 80 }`；
  - `headShareLayout(heads: number, kv: number | 'latent'): HeadShareShape`，其中 `HeadShareShape { qs: number[]; links: { from: number; to: number }[]; kvs: number[]; latent: { x: number; w: number } | null }`；
  - `clampStep(step: number, total: number): number`。
- Produces（`src/components/viz/primitives/`，全部是具名导出）：
  - `type Tone = 'muted' | 'accent' | 'warn' | 'ok' | 'latent'`，`toneClass(tone): string`，返回 `viz-tone-<tone>`；
  - `Board({ width, height, label, framed = true, children })`；
  - `Block({ x, y, w, h, tone = 'muted', hl?, label?, cells = 1, dashed = false, className? })`；
  - `HeadRow({ n, x, width, y, r = 6, tone = 'accent', hl? })`；
  - `Arrow({ x1, y1, x2, y2, tone = 'muted', hl?, head = true, dashed = false, label? })`；
  - `Slider({ label, min, max, step = 1, value, display, onChange })`。
- Produces（CSS 类，`src/styles/viz.css`）：`.viz-board`、`.viz-svg`、`.viz-tone-*`、`.viz-head`、`.viz-block*`、`.viz-arrow*`。
- Produces（CSS 变量）：`--viz-muted`。

- [ ] **Step 1: 装依赖，用 npm 11.21.3 生成 lockfile**

```bash
npx -y npm@11.21.3 install @astrojs/react@^7.1.10 react@^19.3.1 react-dom@^19.3.1
npx -y npm@11.21.3 install -D @types/react@^19.3.4 @types/react-dom@^19.3.0
npx -y npm@11.21.3 ci
```

Expected: 三条都成功，`npm ci` 最后是 `added … packages`。之后 `package.json` 里：
- dependencies 有 `"@astrojs/react": "^7.1.10"`、`"react": "^19.3.1"`、`"react-dom": "^19.3.1"`；
- devDependencies 有 `"@types/react": "^19.3.4"`、`"@types/react-dom": "^19.3.0"`。

- [ ] **Step 2: 接入 React，让 TS 和 Vitest 认识 TSX**

1. `astro.config.ts`：在 `import mdx from '@astrojs/mdx';` 下一行加：

```ts
import react from '@astrojs/react';
```

再把 `integrations: [mdx()],` 改为：

```ts
  integrations: [mdx(), react()],
```

2. `tsconfig.json` 的 `"compilerOptions"` 改为：

```json
  "compilerOptions": {
    "paths": { "@/*": ["./src/*"] },
    "jsx": "react-jsx",
    "jsxImportSource": "react"
  }
```

3. `vitest.config.ts` 的 `include` 改为：

```ts
    include: ['tests/unit/**/*.test.ts', 'tests/unit/**/*.test.tsx'],
```

- [ ] **Step 3: 写几何函数的失败测试 `tests/unit/viz-layout.test.ts`**

```ts
import { describe, expect, it } from 'vitest';
import { arrowHead, clampStep, groupOf, headShareLayout, HS, spread } from '../../src/lib/viz-layout';

describe('spread', () => {
  it('puts n points at the centers of n equal cells', () => {
    expect(spread(4, 0, 8)).toEqual([1, 3, 5, 7]);
    expect(spread(1, 10, 20)).toEqual([15]);
    expect(spread(0, 0, 8)).toEqual([]);
  });
});

describe('groupOf', () => {
  it('groups neighbouring heads together', () => {
    expect([0, 1, 2, 3, 4, 5, 6, 7].map((h) => groupOf(h, 8, 2))).toEqual([0, 0, 0, 0, 1, 1, 1, 1]);
    expect([0, 1, 2, 3, 4, 5].map((h) => groupOf(h, 6, 3))).toEqual([0, 0, 1, 1, 2, 2]);
  });
});

describe('arrowHead', () => {
  it('points at the end and stops the line at the base', () => {
    const a = arrowHead(0, 0, 10, 0, 4);
    expect(a.points).toBe('10,0 6,2 6,-2');
    expect(a.base).toEqual({ x: 6, y: 0 });
  });
  it('works for vertical arrows', () => {
    expect(arrowHead(0, 0, 0, 10, 4).base).toEqual({ x: 0, y: 6 });
  });
});

describe('headShareLayout', () => {
  it('links each query head to the center of its group', () => {
    const s = headShareLayout(8, 2);
    expect(s.qs).toEqual(spread(8, HS.PAD, HS.W - HS.PAD));
    expect(s.kvs).toHaveLength(2);
    expect(s.kvs[0]).toBeCloseTo((s.qs[0] + s.qs[3]) / 2, 6);
    expect(s.kvs[1]).toBeCloseTo((s.qs[4] + s.qs[7]) / 2, 6);
    expect(s.links.map((l) => l.to)).toEqual([0, 0, 0, 0, 1, 1, 1, 1].map((g) => s.kvs[g]));
    expect(s.latent).toBeNull();
  });
  it('gives MHA one K/V per head and MQA a single shared one', () => {
    expect(headShareLayout(8, 8).kvs).toEqual(headShareLayout(8, 8).qs);
    expect(headShareLayout(8, 1).kvs).toEqual([HS.W / 2]);
  });
  it('draws MLA as a latent bar plus one shared RoPE key', () => {
    const s = headShareLayout(8, 'latent');
    expect(s.latent).not.toBeNull();
    expect(s.kvs).toHaveLength(1);
    expect(s.links).toHaveLength(8);
    for (const l of s.links) {
      expect(l.to).toBeGreaterThanOrEqual(s.latent!.x);
      expect(l.to).toBeLessThanOrEqual(s.latent!.x + s.latent!.w);
    }
  });
  it('rejects K/V counts that do not divide the heads', () => {
    expect(() => headShareLayout(8, 3)).toThrow('kv must be a positive integer that divides heads (heads=8, kv=3)');
    expect(() => headShareLayout(8, 0)).toThrow('divides heads');
    expect(() => headShareLayout(0, 1)).toThrow('heads must be a positive integer');
  });
});

describe('clampStep', () => {
  it('keeps the step inside [0, total - 1]', () => {
    expect(clampStep(-1, 3)).toBe(0);
    expect(clampStep(1, 3)).toBe(1);
    expect(clampStep(5, 3)).toBe(2);
    expect(clampStep(0, 0)).toBe(0);
  });
});
```

- [ ] **Step 4: 跑测试，确认失败**

Run: `npx vitest run tests/unit/viz-layout.test.ts`
Expected: FAIL，报 `Error: Cannot find module '../../src/lib/viz-layout'`

- [ ] **Step 5: 实现 `src/lib/viz-layout.ts`**

```ts
/** n 个点均匀铺在 [x0, x1] 上：把区间等分成 n 格，取每格的中心 */
export function spread(n: number, x0: number, x1: number): number[] {
  return Array.from({ length: n }, (_, i) => x0 + ((x1 - x0) * (i + 0.5)) / n);
}

/** 共 heads 个 query head、分 groups 组时，第 h 个 head 属于哪一组（相邻的 heads/groups 个 head 一组） */
export function groupOf(h: number, heads: number, groups: number): number {
  return Math.floor((h * groups) / heads);
}

const r2 = (n: number) => Number(n.toFixed(2));

export interface ArrowHead {
  /** <polygon points> 用的三个顶点 */
  points: string;
  /** 箭头底边中点：线段画到这里为止，避免线头从箭尖穿出 */
  base: { x: number; y: number };
}

/** 从 (x1, y1) 指向 (x2, y2) 的线段，在终点处的三角形箭头 */
export function arrowHead(x1: number, y1: number, x2: number, y2: number, size = 7): ArrowHead {
  const len = Math.hypot(x2 - x1, y2 - y1) || 1;
  const ux = (x2 - x1) / len;
  const uy = (y2 - y1) / len;
  const bx = x2 - ux * size;
  const by = y2 - uy * size;
  const px = -uy * size * 0.5;
  const py = ux * size * 0.5;
  return {
    points: `${r2(x2)},${r2(y2)} ${r2(bx + px)},${r2(by + py)} ${r2(bx - px)},${r2(by - py)}`,
    base: { x: r2(bx), y: r2(by) },
  };
}

/** HeadShare 图的固定几何（SVG 坐标）：宽、留白、query head 半径与圆心 y、KV 方块顶边 y 与边长、高 */
export const HS = { W: 200, PAD: 14, R: 6, QY: 14, KY: 64, KS: 12, H: 80 } as const;

export interface HeadShareShape {
  /** 每个 query head 的圆心 x */
  qs: number[];
  /** 每个 query head 的连线：从圆心 x 连到 KV（或 latent 上某点）的 x */
  links: { from: number; to: number }[];
  /** 每个 KV 方块的中心 x；MLA 只有一个（所有 head 共享的解耦 RoPE key） */
  kvs: number[];
  /** MLA 的低秩 latent 条；其他变体为 null */
  latent: { x: number; w: number } | null;
}

/** query head → KV 的连线布局。kv 是 KV head 个数（必须整除 heads），或 'latent'（MLA） */
export function headShareLayout(heads: number, kv: number | 'latent'): HeadShareShape {
  if (!Number.isInteger(heads) || heads < 1) throw new Error(`HeadShare: heads must be a positive integer, got ${heads}`);
  const qs = spread(heads, HS.PAD, HS.W - HS.PAD);
  if (kv === 'latent') {
    const x0 = HS.W * 0.28;
    const x1 = HS.W * 0.66;
    return {
      qs,
      links: qs.map((x, h) => ({ from: x, to: x0 + ((x1 - x0) * (h + 0.5)) / heads })),
      kvs: [x1 + 10 + HS.KS / 2],
      latent: { x: x0, w: x1 - x0 },
    };
  }
  if (!Number.isInteger(kv) || kv < 1 || heads % kv !== 0) {
    throw new Error(`HeadShare: kv must be a positive integer that divides heads (heads=${heads}, kv=${kv})`);
  }
  const kvs = Array.from({ length: kv }, (_, j) => {
    const members = qs.filter((_, h) => groupOf(h, heads, kv) === j);
    return members.reduce((s, x) => s + x, 0) / members.length;
  });
  return { qs, links: qs.map((x, h) => ({ from: x, to: kvs[groupOf(h, heads, kv)] })), kvs, latent: null };
}

/** 把步号限制在 [0, total - 1] */
export function clampStep(step: number, total: number): number {
  return Math.min(Math.max(step, 0), Math.max(total - 1, 0));
}
```

- [ ] **Step 6: 跑测试，确认通过**

Run: `npx vitest run tests/unit/viz-layout.test.ts`
Expected: PASS（9 个用例）

- [ ] **Step 7: 写图元的失败测试 `tests/unit/primitives.test.tsx`**

图元不加 client 指令时由 React 在构建期渲染成静态 HTML，所以直接测 `renderToStaticMarkup` 的输出。

```tsx
import type { ReactElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { Arrow } from '../../src/components/viz/primitives/Arrow';
import { Block } from '../../src/components/viz/primitives/Block';
import { Board } from '../../src/components/viz/primitives/Board';
import { HeadRow } from '../../src/components/viz/primitives/HeadRow';
import { Slider } from '../../src/components/viz/primitives/Slider';

const html = (el: ReactElement) => renderToStaticMarkup(el);

describe('Board', () => {
  it('wraps an accessible SVG in a dotted frame', () => {
    expect(html(<Board width={100} height={50} label="图"><circle /></Board>)).toBe(
      '<div class="viz-board"><svg class="viz-svg" viewBox="0 0 100 50" role="img" aria-label="图"><circle></circle></svg></div>',
    );
  });
  it('can drop the frame', () => {
    expect(html(<Board width={10} height={10} label="x" framed={false}>{null}</Board>)).toBe(
      '<svg class="viz-svg" viewBox="0 0 10 10" role="img" aria-label="x"></svg>',
    );
  });
});

describe('Block', () => {
  it('draws a toned rect with cell dividers, a label and a highlight key', () => {
    const out = html(<Block x={0} y={0} w={30} h={10} tone="accent" hl="kv" label="P" cells={3} />);
    expect(out).toContain('<g class="viz-block viz-tone-accent" data-hl="kv">');
    expect(out).toContain('<rect class="viz-block__rect" x="0" y="0" width="30" height="10" rx="2"></rect>');
    expect(out.match(/class="viz-block__cell"/g)).toHaveLength(2);
    expect(out).toContain('x1="10"');
    expect(out).toContain('x1="20"');
    expect(out).toContain('>P</text>');
  });
  it('defaults to a muted block without data-hl', () => {
    const out = html(<Block x={0} y={0} w={10} h={10} />);
    expect(out).toContain('class="viz-block viz-tone-muted"');
    expect(out).not.toContain('data-hl');
  });
});

describe('HeadRow', () => {
  it('spreads n heads across the given width', () => {
    const out = html(<svg><HeadRow n={2} x={0} width={20} y={5} hl="q" /></svg>);
    expect(out.match(/<circle /g)).toHaveLength(2);
    expect(out).toContain('cx="5" cy="5" r="6" data-hl="q"');
    expect(out).toContain('cx="15"');
  });
});

describe('Arrow', () => {
  it('draws a line that stops at the arrow head, plus an optional label', () => {
    const out = html(<svg><Arrow x1={0} y1={0} x2={10} y2={0} label="共享" /></svg>);
    expect(out).toContain('<line class="viz-arrow__line" x1="0" y1="0" x2="3" y2="0"></line>');
    expect(out).toContain('<polygon class="viz-arrow__head" points="10,0 3,3.5 3,-3.5"></polygon>');
    expect(out).toContain('>共享</text>');
  });
  it('can be a plain dashed link', () => {
    const out = html(<svg><Arrow x1={0} y1={0} x2={0} y2={10} head={false} dashed hl="expand" /></svg>);
    expect(out).not.toContain('<polygon');
    expect(out).toContain('stroke-dasharray="3 2"');
    expect(out).toContain('data-hl="expand"');
  });
});

describe('Slider', () => {
  it('labels a range input and shows the formatted value', () => {
    const out = html(<Slider label="位置" min={0} max={8} value={3} display="3 格" onChange={() => {}} />);
    expect(out).toBe(
      '<div class="viz-slider"><label class="viz-slider__label"><span>位置</span><input type="range" min="0" max="8" step="1" value="3"/></label><output class="viz-slider__value mono">3 格</output></div>',
    );
  });
});
```

- [ ] **Step 8: 跑测试，确认失败**

Run: `npx vitest run tests/unit/primitives.test.tsx`
Expected: FAIL，报 `Error: Cannot find module '../../src/components/viz/primitives/Arrow'`

- [ ] **Step 9: 实现图元**

`src/components/viz/primitives/tone.ts`：

```ts
/** 图元配色，对应 src/styles/viz.css 里的 .viz-tone-*：muted 灰（不在讨论的部分）、accent 主色（当前讨论的部分），其余为语义色 */
export type Tone = 'muted' | 'accent' | 'warn' | 'ok' | 'latent';

export const toneClass = (tone: Tone): string => `viz-tone-${tone}`;
```

`src/components/viz/primitives/Board.tsx`：

```tsx
import type { ReactNode } from 'react';

interface Props {
  /** SVG 坐标系的宽、高（viewBox），实际显示宽度跟随容器 */
  width: number;
  height: number;
  /** 读屏用的图片说明 */
  label: string;
  /** true 时外面加一层带点阵背景的边框（单独成图时用）；放进 Compare 面板时用 false */
  framed?: boolean;
  children: ReactNode;
}

/** 点阵画板：所有 SVG 图的外壳 */
export function Board({ width, height, label, framed = true, children }: Props) {
  const svg = (
    <svg className="viz-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label}>
      {children}
    </svg>
  );
  return framed ? <div className="viz-board">{svg}</div> : svg;
}
```

`src/components/viz/primitives/Block.tsx`：

```tsx
import { toneClass, type Tone } from './tone';

interface Props {
  x: number;
  y: number;
  w: number;
  h: number;
  tone?: Tone;
  /** 联动高亮的 key，写到 data-hl 上 */
  hl?: string;
  /** 方块里居中显示的文字 */
  label?: string;
  /** 竖向等分成几格（例如显存切成 N 份） */
  cells?: number;
  dashed?: boolean;
  className?: string;
}

/** 张量方块 / 带文字的节点框 */
export function Block({ x, y, w, h, tone = 'muted', hl, label, cells = 1, dashed = false, className }: Props) {
  const dividers = Array.from({ length: Math.max(0, cells - 1) }, (_, i) => x + (w * (i + 1)) / cells);
  return (
    <g className={['viz-block', toneClass(tone), className].filter(Boolean).join(' ')} data-hl={hl}>
      <rect className="viz-block__rect" x={x} y={y} width={w} height={h} rx={2} strokeDasharray={dashed ? '4 3' : undefined} />
      {dividers.map((dx) => (
        <line key={dx} className="viz-block__cell" x1={dx} y1={y} x2={dx} y2={y + h} />
      ))}
      {label && (
        <text className="viz-block__label" x={x + w / 2} y={y + h / 2} textAnchor="middle" dominantBaseline="central">
          {label}
        </text>
      )}
    </g>
  );
}
```

`src/components/viz/primitives/HeadRow.tsx`：

```tsx
import { spread } from '../../../lib/viz-layout';
import { toneClass, type Tone } from './tone';

interface Props {
  /** head 个数 */
  n: number;
  /** 这一行占据的横向区间 [x, x + width]，head 均匀分布 */
  x: number;
  width: number;
  y: number;
  r?: number;
  tone?: Tone;
  hl?: string;
}

/** 一行 head（圆点） */
export function HeadRow({ n, x, width, y, r = 6, tone = 'accent', hl }: Props) {
  return (
    <g className="viz-heads">
      {spread(n, x, x + width).map((cx, i) => (
        <circle key={i} className={`viz-head ${toneClass(tone)}`} cx={cx} cy={y} r={r} data-hl={hl} />
      ))}
    </g>
  );
}
```

`src/components/viz/primitives/Arrow.tsx`：

```tsx
import { arrowHead } from '../../../lib/viz-layout';
import { toneClass, type Tone } from './tone';

interface Props {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  tone?: Tone;
  hl?: string;
  /** false 时只画连线、不画箭头 */
  head?: boolean;
  dashed?: boolean;
  /** 线段中点上方的文字 */
  label?: string;
}

/** 箭头 / 连线 */
export function Arrow({ x1, y1, x2, y2, tone = 'muted', hl, head = true, dashed = false, label }: Props) {
  const tip = head ? arrowHead(x1, y1, x2, y2) : null;
  const end = tip ? tip.base : { x: x2, y: y2 };
  return (
    <g className={`viz-arrow ${toneClass(tone)}`} data-hl={hl}>
      <line className="viz-arrow__line" x1={x1} y1={y1} x2={end.x} y2={end.y} strokeDasharray={dashed ? '3 2' : undefined} />
      {tip && <polygon className="viz-arrow__head" points={tip.points} />}
      {label && (
        <text className="viz-arrow__label" x={(x1 + x2) / 2} y={(y1 + y2) / 2 - 4} textAnchor="middle">
          {label}
        </text>
      )}
    </g>
  );
}
```

`src/components/viz/primitives/Slider.tsx`：

```tsx
interface Props {
  label: string;
  min: number;
  max: number;
  step?: number;
  value: number;
  /** 滑块右边显示的当前值 */
  display: string;
  onChange: (value: number) => void;
}

/** 参数滑块：手机上占满整行 */
export function Slider({ label, min, max, step = 1, value, display, onChange }: Props) {
  return (
    <div className="viz-slider">
      <label className="viz-slider__label">
        <span>{label}</span>
        <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.currentTarget.value))} />
      </label>
      <output className="viz-slider__value mono">{display}</output>
    </div>
  );
}
```

- [ ] **Step 10: 跑测试，确认通过**

Run: `npx vitest run tests/unit/primitives.test.tsx`
Expected: PASS（8 个用例）

- [ ] **Step 11: 样式和颜色变量**

1. 新建 `src/styles/viz.css`。后面的任务会往这个文件末尾追加各组件的样式。

```css
/* 可视化组件的全局样式：React 图元和 Compare 共用（React 组件没有 Astro 的作用域样式） */

/* ---------- 图元 ---------- */
.viz-tone-muted { --tone: var(--viz-muted); }
.viz-tone-accent { --tone: var(--accent); }
.viz-tone-warn { --tone: var(--warn); }
.viz-tone-ok { --tone: var(--ok); }
.viz-tone-latent { --tone: var(--viz-latent); }

.viz-board {
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 12px;
  background-color: var(--surface);
  background-image: radial-gradient(var(--dot) 1px, transparent 1px);
  background-size: 12px 12px;
}
.viz-svg { display: block; width: 100%; height: auto; overflow: visible; }
.viz-svg text { font-family: var(--font-mono); font-size: 11px; fill: var(--text); }
.viz-head { fill: var(--tone); }
.viz-block__rect { fill: var(--tone); stroke: var(--tone); stroke-width: 1; }
.viz-block__cell { stroke: var(--surface); stroke-width: 1.5; }
.viz-tone-muted .viz-block__rect { fill: var(--surface-2); stroke: var(--viz-muted); }
.viz-arrow__line { stroke: var(--tone); stroke-opacity: 0.6; stroke-width: 1.2; }
.viz-arrow__head { fill: var(--tone); }
.viz-svg .viz-arrow__label { font-size: 10px; fill: var(--text-2); }
```

2. `src/styles/tokens.css`：在 `:root` 块里 `--viz-latent: #8250df;` 的下一行加：

```css
  --viz-muted: #8c959f;
```

在 `html[data-theme='dark']` 块里 `--viz-latent: #a371f7;` 的下一行加：

```css
  --viz-muted: #6e7681;
```

3. `src/layouts/BaseLayout.astro`：在 `import '@/styles/global.css';` 的下一行加：

```astro
import '@/styles/viz.css';
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npm test && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部通过。页面上还没有用到图元，E2E 结果和 Task 2 相同。

Run: `lsof -nP -iTCP:4399 -sTCP:LISTEN`
Expected: 没有输出

- [ ] **Step 13: Commit**

```bash
git add package.json package-lock.json astro.config.ts tsconfig.json vitest.config.ts src/lib/viz-layout.ts src/components/viz/primitives src/styles/viz.css src/styles/tokens.css src/layouts/BaseLayout.astro tests/unit/viz-layout.test.ts tests/unit/primitives.test.tsx
git commit -m "feat: React islands, SVG viz primitives and layout helpers"
```

---

### Task 4: Explorable + Stepper + KV cache 计算器

**推荐模型：** mid

**Files:**
- Modify: `package.json`、`package-lock.json`（jsdom）
- Modify: `src/lib/format.ts`
- Create: `src/lib/kv-cache.ts`
- Create: `src/components/viz/Explorable.tsx`
- Create: `src/components/viz/Stepper.tsx`
- Create: `src/components/viz/KvCacheExplorer.tsx`
- Modify: `src/styles/viz.css`（末尾追加）
- Modify: `src/content/topics/transformer/attention-variants.mdx`
- Modify: `README.md`
- Test: `tests/unit/format.test.ts`
- Test: `tests/unit/kv-cache.test.ts`
- Test: `tests/unit/interactive.test.tsx`
- Test: `tests/e2e/explorable.spec.ts`

**Interfaces:**
- Consumes（Task 3）：`Slider`、`clampStep`、`.viz-*` 样式。
- Produces：
  - `formatBytes(bytes: number): string`（`src/lib/format.ts`），按 1024 进位，单位 B / KiB / MiB / GiB / TiB，最多 1 位小数；
  - `src/lib/kv-cache.ts`：
    - `interface KvCacheConfig { layers; kvHeads; headDim; tokens; batch; bytesPerValue }`（都是 number）；
    - `kvCacheBytes(c: KvCacheConfig): number`；
  - `src/components/viz/Explorable.tsx`（具名导出）：
    - `Explorable({ label, params: ParamDef[], children: (values: Record<string, number>) => ReactNode })`；
    - `ParamDef { key; label; min; max; step?; initial; format?: (v: number) => string }`；
  - `src/components/viz/Stepper.tsx`（具名导出）：
    - `Stepper({ label, steps: StepDef[], children: (step: number) => ReactNode })`，step 从 0 开始；
    - `StepDef { title: string; caption?: string }`；
  - `src/components/viz/KvCacheExplorer.tsx`（默认导出，无 props）；
  - DOM：`figure.viz-explorable`、`figure.viz-stepper`、`.kvx__row[data-kvx="mha|cur|mqa"]`。

- [ ] **Step 1: 装 jsdom（交互组件的单元测试要用 DOM）**

```bash
npx -y npm@11.21.3 install -D jsdom@^31.3.0
npx -y npm@11.21.3 ci
```

Expected: 成功，devDependencies 里有 `"jsdom": "^31.3.0"`。本机 Node 不是 22 / 24 时会有一条 `npm warn EBADENGINE … jsdom` 警告，不影响；CI 用的是 Node 24。

- [ ] **Step 2: 写失败的单元测试**

1. `tests/unit/format.test.ts`：第一行的 import 改为：

```ts
import { formatBytes, formatMonth } from '../../src/lib/format';
```

文件末尾追加：

```ts

describe('formatBytes', () => {
  it('uses binary units with at most one decimal', () => {
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(2 ** 29)).toBe('512 MiB');
    expect(formatBytes(2 ** 31)).toBe('2 GiB');
    expect(formatBytes(1.5 * 2 ** 30)).toBe('1.5 GiB');
    expect(formatBytes(2 ** 36)).toBe('64 GiB');
    expect(formatBytes(2 ** 50)).toBe('1024 TiB');
  });
});
```

2. 新建 `tests/unit/kv-cache.test.ts`：

```ts
import { describe, expect, it } from 'vitest';
import { kvCacheBytes } from '../../src/lib/kv-cache';

describe('kvCacheBytes', () => {
  it('counts K and V for every layer, KV head, dimension, token and batch item', () => {
    // Llama 3 8B：32 层、8 个 KV head、d_h = 128、BF16；4K token、batch 1 → 512 MiB
    expect(kvCacheBytes({ layers: 32, kvHeads: 8, headDim: 128, tokens: 4096, batch: 1, bytesPerValue: 2 })).toBe(2 ** 29);
    expect(kvCacheBytes({ layers: 1, kvHeads: 1, headDim: 1, tokens: 1, batch: 3, bytesPerValue: 2 })).toBe(12);
  });
});
```

3. 新建 `tests/unit/interactive.test.tsx`（文件第一行的注释让这个文件在 jsdom 里跑）：

```tsx
// @vitest-environment jsdom
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { Stepper } from '../../src/components/viz/Stepper';
import { Explorable } from '../../src/components/viz/Explorable';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
});

const button = (name: string) => [...host.querySelectorAll('button')].find((b) => b.textContent?.includes(name))!;

describe('Stepper', () => {
  const steps = [{ title: '第一步' }, { title: '第二步', caption: '说明' }, { title: '第三步' }];
  it('starts at the first step with 上一步 disabled', () => {
    act(() => root.render(<Stepper label="demo" steps={steps}>{(i) => <p className="fig">fig {i}</p>}</Stepper>));
    expect(host.querySelector('.fig')!.textContent).toBe('fig 0');
    expect(host.querySelector('.viz-stepper__count')!.textContent).toBe('1 / 3');
    expect(button('上一步').disabled).toBe(true);
    expect(button('下一步').disabled).toBe(false);
  });
  it('moves with the buttons and stops at both ends', () => {
    act(() => root.render(<Stepper label="demo" steps={steps}>{(i) => <p className="fig">fig {i}</p>}</Stepper>));
    act(() => button('下一步').click());
    expect(host.querySelector('.viz-stepper__title')!.textContent).toBe('第二步');
    expect(host.querySelector('.viz-stepper__text')!.textContent).toBe('说明');
    act(() => button('下一步').click());
    expect(host.querySelector('.fig')!.textContent).toBe('fig 2');
    expect(button('下一步').disabled).toBe(true);
    act(() => button('上一步').click());
    expect(host.querySelector('.viz-stepper__count')!.textContent).toBe('2 / 3');
  });
  it('moves with the arrow keys while focus is inside', () => {
    act(() => root.render(<Stepper label="demo" steps={steps}>{(i) => <p className="fig">fig {i}</p>}</Stepper>));
    const fig = host.querySelector('figure')!;
    act(() => { fig.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true })); });
    expect(host.querySelector('.fig')!.textContent).toBe('fig 1');
    act(() => { fig.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true })); });
    expect(host.querySelector('.fig')!.textContent).toBe('fig 0');
  });
});

describe('Explorable', () => {
  it('renders sliders with formatted values and redraws on input', () => {
    act(() =>
      root.render(
        <Explorable label="demo" params={[{ key: 'p', label: '位置', min: 0, max: 8, initial: 2, format: (v) => `${v} 格` }]}>
          {(v) => <p className="fig">p = {v.p}</p>}
        </Explorable>,
      ),
    );
    const input = host.querySelector<HTMLInputElement>('input[type=range]')!;
    expect(input.value).toBe('2');
    expect(host.querySelector('output')!.textContent).toBe('2 格');
    act(() => {
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!;
      setter.call(input, '5');
      input.dispatchEvent(new Event('input', { bubbles: true }));
    });
    expect(host.querySelector('.fig')!.textContent).toBe('p = 5');
    expect(host.querySelector('output')!.textContent).toBe('5 格');
  });
});
```

- [ ] **Step 3: 跑测试，确认失败**

Run: `npx vitest run tests/unit/format.test.ts tests/unit/kv-cache.test.ts tests/unit/interactive.test.tsx`
Expected: 三个文件都 FAIL：
- `format.test.ts`：`formatBytes is not a function`；
- `kv-cache.test.ts`：`Cannot find module '../../src/lib/kv-cache'`；
- `interactive.test.tsx`：`Cannot find module '../../src/components/viz/Stepper'`。

- [ ] **Step 4: 实现**

1. `src/lib/format.ts` 末尾追加：

```ts

const BYTE_UNITS = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];

/** 536870912 → '512 MiB'；1.5 GiB → '1.5 GiB'。按 1024 进位，最多保留 1 位小数 */
export function formatBytes(bytes: number): string {
  let v = bytes;
  let u = 0;
  while (v >= 1024 && u < BYTE_UNITS.length - 1) {
    v /= 1024;
    u++;
  }
  return `${Number(v.toFixed(1))} ${BYTE_UNITS[u]}`;
}
```

2. `src/lib/kv-cache.ts`：

```ts
export interface KvCacheConfig {
  layers: number;
  /** KV head 个数（MHA 等于 query head 数，GQA 为组数 G，MQA 为 1） */
  kvHeads: number;
  headDim: number;
  tokens: number;
  batch: number;
  /** 每个数占几个字节：BF16 / FP16 为 2 */
  bytesPerValue: number;
}

/** KV cache 字节数 = 2（K 和 V）· L · n_kv · d_h · T · B · bytes */
export function kvCacheBytes(c: KvCacheConfig): number {
  return 2 * c.layers * c.kvHeads * c.headDim * c.tokens * c.batch * c.bytesPerValue;
}
```

3. `src/components/viz/Explorable.tsx`：

```tsx
import { useState, type ReactNode } from 'react';
import { Slider } from './primitives/Slider';

export interface ParamDef {
  key: string;
  label: string;
  min: number;
  max: number;
  step?: number;
  initial: number;
  /** 滑块右边显示的文字；不传时显示数值本身 */
  format?: (value: number) => string;
}

interface Props {
  label: string;
  params: ParamDef[];
  /** 按当前参数画图 */
  children: (values: Record<string, number>) => ReactNode;
}

/** 参数滑块 + 随参数变化的图 */
export function Explorable({ label, params, children }: Props) {
  const [values, setValues] = useState<Record<string, number>>(() => Object.fromEntries(params.map((p) => [p.key, p.initial])));
  return (
    <figure className="viz-explorable" aria-label={label}>
      <div className="viz-explorable__stage">{children(values)}</div>
      <div className="viz-explorable__controls">
        {params.map((p) => (
          <Slider
            key={p.key}
            label={p.label}
            min={p.min}
            max={p.max}
            step={p.step}
            value={values[p.key]}
            display={p.format ? p.format(values[p.key]) : String(values[p.key])}
            onChange={(v) => setValues((cur) => ({ ...cur, [p.key]: v }))}
          />
        ))}
      </div>
    </figure>
  );
}
```

4. `src/components/viz/Stepper.tsx`：

```tsx
import { useState, type ReactNode } from 'react';
import { clampStep } from '../../lib/viz-layout';

export interface StepDef {
  title: string;
  caption?: string;
}

interface Props {
  /** 读屏用的整体说明 */
  label: string;
  steps: StepDef[];
  /** 按当前步（从 0 开始）画图 */
  children: (step: number) => ReactNode;
}

/** 分步动画：只用"上一步 / 下一步"切换，不自动播放；焦点在组件内时也可以用 ← / → */
export function Stepper({ label, steps, children }: Props) {
  const [i, setI] = useState(0);
  if (steps.length === 0) throw new Error(`Stepper "${label}": steps is empty`);
  const go = (d: number) => setI((cur) => clampStep(cur + d, steps.length));
  const s = steps[i];
  return (
    <figure
      className="viz-stepper"
      aria-label={label}
      onKeyDown={(e) => {
        if (e.key === 'ArrowLeft') go(-1);
        if (e.key === 'ArrowRight') go(1);
      }}
    >
      <div className="viz-stepper__stage" data-step={i}>
        {children(i)}
      </div>
      <figcaption className="viz-stepper__cap" aria-live="polite">
        <span className="viz-stepper__count mono">
          {i + 1} / {steps.length}
        </span>
        <strong className="viz-stepper__title">{s.title}</strong>
        {s.caption && <span className="viz-stepper__text">{s.caption}</span>}
      </figcaption>
      <div className="viz-stepper__nav">
        <button type="button" className="btn" onClick={() => go(-1)} disabled={i === 0}>
          ← 上一步
        </button>
        <button type="button" className="btn btn--primary" onClick={() => go(1)} disabled={i === steps.length - 1}>
          下一步 →
        </button>
      </div>
    </figure>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/format.test.ts tests/unit/kv-cache.test.ts tests/unit/interactive.test.tsx`
Expected: PASS（3 个文件；`interactive.test.tsx` 有 4 个用例）

- [ ] **Step 6: 写 KV cache 计算器的失败 E2E `tests/e2e/explorable.spec.ts`**

```ts
import { expect, test } from '@playwright/test';

const URL = 'transformer/attention-variants/';

test('the KV cache explorer hydrates and recomputes as the sliders move', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = page.locator('figure.viz-explorable');
  await fig.scrollIntoViewIfNeeded();
  const val = (k: string) => fig.locator(`[data-kvx="${k}"] .kvx__val`);
  // 服务端渲染的初始值：G = 8、T = 4K，和"计算"题的答案一致
  await expect(val('mha')).toHaveText('2 GiB');
  await expect(val('cur')).toHaveText('512 MiB');
  await expect(val('mqa')).toHaveText('64 MiB');
  // client:visible：滚到可见后才加载脚本，astro-island 去掉 ssr 属性表示已水合
  await expect(page.locator('astro-island:has(figure.viz-explorable)')).not.toHaveAttribute('ssr', '');

  const g = fig.getByLabel('KV head 数 G');
  await g.focus();
  await g.press('ArrowLeft'); // G = 4
  await expect(fig.locator('[data-kvx="cur"] .kvx__name')).toHaveText('当前：G = 4');
  await expect(val('cur')).toHaveText('256 MiB');
  await g.press('Home'); // G = 1，与 MQA 相同
  await expect(val('cur')).toHaveText('64 MiB');

  const t = fig.getByLabel('序列长度 T');
  await t.focus();
  await t.press('End'); // T = 128K
  await expect(fig.locator('.viz-slider__value').nth(1)).toHaveText('128K');
  await expect(val('mha')).toHaveText('64 GiB');
  await expect(val('cur')).toHaveText('2 GiB');
  expect(errors).toEqual([]);
});

test('bars share one scale', async ({ page }) => {
  await page.goto(URL);
  const ratio = (k: string) =>
    page.locator(`[data-kvx="${k}"] .kvx__bar`).evaluate((el) => el.querySelector('.kvx__fill')!.getBoundingClientRect().width / el.clientWidth);
  expect(await ratio('mha')).toBeCloseTo(1, 2);
  expect(await ratio('cur')).toBeCloseTo(0.25, 2);
  expect(await ratio('mqa')).toBeCloseTo(1 / 32, 2);
});

test('sliders span the full width on mobile', async ({ page }, info) => {
  test.skip(info.project.name !== 'mobile', 'mobile layout only');
  await page.goto(URL);
  const fig = page.locator('figure.viz-explorable');
  const figWidth = await fig.evaluate((el) => el.clientWidth);
  for (const input of await fig.locator('input[type="range"]').all()) {
    const w = await input.evaluate((el) => el.getBoundingClientRect().width);
    expect(w).toBeGreaterThan(figWidth * 0.85);
  }
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e -- tests/e2e/explorable.spec.ts`
Expected: 除了 skipped 的那个，其余用例全部 FAIL：页面上还没有 `figure.viz-explorable`，定位器等待超时。

- [ ] **Step 7: 实现计算器 `src/components/viz/KvCacheExplorer.tsx`**

```tsx
import { formatBytes } from '../../lib/format';
import { kvCacheBytes } from '../../lib/kv-cache';
import { Explorable } from './Explorable';

/** 与 Llama 3 8B 相同的配置：32 层、32 个 query head、d_h = 128；BF16，batch 1 */
const BASE = { layers: 32, headDim: 128, batch: 1, bytesPerValue: 2 };
const HEADS = 32;

/** 拖动 KV head 数 G 和序列长度 T，看 MHA / GQA / MQA 的 KV cache（同一比例尺） */
export default function KvCacheExplorer() {
  return (
    <Explorable
      label="KV cache 大小随 KV head 数和序列长度变化"
      params={[
        { key: 'g', label: 'KV head 数 G', min: 0, max: 5, initial: 3, format: (v) => String(2 ** v) },
        { key: 't', label: '序列长度 T', min: 10, max: 17, initial: 12, format: (v) => `${2 ** (v - 10)}K` },
      ]}
    >
      {({ g, t }) => {
        const tokens = 2 ** t;
        const kvHeads = 2 ** g;
        const rows = [
          { key: 'mha', name: `MHA（${HEADS} 组）`, kv: HEADS },
          { key: 'cur', name: `当前：G = ${kvHeads}`, kv: kvHeads },
          { key: 'mqa', name: 'MQA（1 组）', kv: 1 },
        ];
        const max = kvCacheBytes({ ...BASE, kvHeads: HEADS, tokens });
        return (
          <div className="kvx">
            {rows.map((r) => {
              const bytes = kvCacheBytes({ ...BASE, kvHeads: r.kv, tokens });
              return (
                <div className="kvx__row" data-kvx={r.key} key={r.key}>
                  <span className="kvx__name">{r.name}</span>
                  <span className="kvx__bar">
                    <span className="kvx__fill" style={{ width: `${(bytes / max) * 100}%` }} />
                  </span>
                  <span className="kvx__val mono">{formatBytes(bytes)}</span>
                </div>
              );
            })}
            <p className="kvx__note">
              32 层、32 个 query head、d<sub>h</sub> = 128、BF16、batch 1（与 Llama 3 8B 相同的配置）
            </p>
          </div>
        );
      }}
    </Explorable>
  );
}
```

- [ ] **Step 8: 样式**

在 `src/styles/viz.css` 末尾追加，前面空一行：

```css
/* ---------- Slider / Explorable / Stepper ---------- */
.viz-explorable, .viz-stepper { margin: 1rem 0 1.25rem; border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 14px; background: var(--surface); }
.viz-explorable__controls { display: grid; gap: 6px 18px; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); margin-top: 10px; padding-top: 10px; border-top: 1px dashed var(--border); }
.viz-slider { display: grid; grid-template-columns: auto minmax(0, 1fr) 4.5em; grid-template-areas: 'name range value'; align-items: center; gap: 4px 10px; font-size: 0.85rem; }
.viz-slider__label { display: contents; }
.viz-slider__label span { grid-area: name; white-space: nowrap; color: var(--text-2); }
.viz-slider input[type='range'] { grid-area: range; width: 100%; min-width: 0; margin: 0; accent-color: var(--accent); }
.viz-slider__value { grid-area: value; text-align: right; font-weight: 600; }
.viz-stepper__cap { display: flex; flex-wrap: wrap; gap: 4px 10px; align-items: baseline; margin-top: 10px; font-size: 0.9rem; }
.viz-stepper__count { font-size: 0.75rem; color: var(--accent); }
.viz-stepper__text { flex-basis: 100%; color: var(--text-2); font-size: 0.85rem; }
.viz-stepper__nav { display: flex; justify-content: flex-end; gap: 10px; margin-top: 10px; }
.viz-stepper__nav .btn:disabled { opacity: 0.45; cursor: default; }
@media (max-width: 600px) {
  /* 手机：滑块占满整行，标签在上；按钮加大 */
  .viz-slider { grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: 'name value' 'range range'; }
  .viz-slider input[type='range'] { height: 32px; }
  .viz-stepper__nav .btn { flex: 1; min-height: 44px; }
}

/* ---------- KV cache 计算器 ---------- */
.kvx__row { display: grid; grid-template-columns: 9.5em minmax(0, 1fr) 5.5em; gap: 10px; align-items: center; font-size: 0.85rem; margin: 6px 0; }
.kvx__bar { height: 10px; border: 1px solid var(--border); border-radius: 3px; background: var(--surface-2); overflow: hidden; }
.kvx__fill { display: block; height: 100%; background: var(--viz-muted); transition: width 0.2s; }
.kvx__row[data-kvx='cur'] .kvx__fill { background: var(--accent); }
.kvx__row[data-kvx='cur'] .kvx__name { font-weight: 600; }
.kvx__val { text-align: right; }
.kvx__note { margin: 8px 0 0; font-size: 0.75rem; color: var(--text-2); }
@media (max-width: 600px) {
  .kvx__row { grid-template-columns: minmax(0, 1fr) auto; }
  .kvx__bar { grid-column: 1 / -1; grid-row: 2; }
}
```

- [ ] **Step 9: 放到 attention-variants 的「推导」里**

`src/content/topics/transformer/attention-variants.mdx`：

1. 在 `import HeadShareCompare from '@/components/content/HeadShareCompare.astro';` 的下一行加：

```mdx
import KvCacheExplorer from '@/components/viz/KvCacheExplorer';
```

2. 在 `其中 $L$ 是层数，$T$ 是序列长度，$B$ 是 batch size。MHA 的 $n_{kv} = H$，GQA 为 $G$，MQA 为 $1$。` 这一段之后、`<Callout type="warn">` 之前插入下面的内容，前后各空一行：

```mdx
下面按 Llama 3 8B 的配置算一算。拖动滑块，看 KV head 数和序列长度怎么影响 KV cache：

<KvCacheExplorer client:visible />
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e -- tests/e2e/explorable.spec.ts`
Expected: PASS（desktop 2 个通过、1 个 skipped；mobile 3 个通过）

- [ ] **Step 11: README 加「组件」一节**

在 `README.md` 的 `## 部署` 之前插入：

```markdown
## 组件

交互组件用 React 写（`src/components/viz/`），在 MDX 里 import 后使用。不加 `client:*` 指令时只在构建期渲染成静态 HTML；需要交互的才加 `client:visible`（滚动到可见时才加载脚本）。新组件要在电脑（1280×800）和手机（390×844）、亮色和暗色主题下都检查一遍。

- **Explorable（参数滑块 + 随参数变化的图）**：`import { Explorable } from '@/components/viz/Explorable';`。`params` 是 `{ key, label, min, max, step?, initial, format? }[]`，`children` 是 `(values) => 图`。`children` 是函数，不能直接从 MDX 传给水合的组件，所以每个用法包成一个自己的组件（例子：`src/components/viz/KvCacheExplorer.tsx`），MDX 里写 `<KvCacheExplorer client:visible />`。手机上滑块占满整行。
- **Stepper（分步动画）**：`import { Stepper } from '@/components/viz/Stepper';`。`steps` 是 `{ title, caption? }[]`，`children` 是 `(step) => 图`（step 从 0 开始）。和 Explorable 一样包成自己的组件，用 `client:visible`。只有「上一步 / 下一步」两个按钮（焦点在图内时也可以按 ← / →），不自动播放。
- **图元**（`src/components/viz/primitives/`）：`Board`（点阵画板，所有 SVG 图的外壳）、`Block`（张量方块，可等分成格）、`HeadRow`（一行 head 圆点）、`Arrow`（箭头 / 连线）、`Slider`（滑块）。配色用 `tone`：`muted` 灰（不在讨论的部分）、`accent` 主色（当前讨论的部分）、`warn`、`ok`、`latent`。颜色都来自 `src/styles/tokens.css`，暗色主题自动适配；样式在 `src/styles/viz.css`。

```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npm test && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部通过

Run: `lsof -nP -iTCP:4399 -sTCP:LISTEN`
Expected: 没有输出

- [ ] **Step 13: Commit**

```bash
git add package.json package-lock.json src/lib/format.ts src/lib/kv-cache.ts src/components/viz/Explorable.tsx src/components/viz/Stepper.tsx src/components/viz/KvCacheExplorer.tsx src/styles/viz.css src/content/topics/transformer/attention-variants.mdx README.md tests/unit/format.test.ts tests/unit/kv-cache.test.ts tests/unit/interactive.test.tsx tests/e2e/explorable.spec.ts
git commit -m "feat: Explorable and Stepper, with a KV cache explorer on attention-variants"
```

---

### Task 5: Compare + HeadShare，「图示」迁移到 Compare

**推荐模型：** mid

**Files:**
- Create: `src/components/viz/HeadShare.tsx`
- Create: `src/components/compare/Compare.astro`
- Create: `src/components/compare/ComparePanel.astro`
- Delete: `src/components/content/HeadShareCompare.astro`
- Modify: `src/styles/viz.css`（末尾追加）
- Modify: `src/content/topics/transformer/attention-variants.mdx`
- Modify: `README.md`
- Test: `tests/unit/head-share.test.tsx`
- Test: `tests/e2e/figure.spec.ts`（重写）

**Interfaces:**
- Consumes（Task 3）：
  - `Board`、`Block`、`HeadRow`、`Arrow`；
  - `HS`、`headShareLayout`；
  - `type Tone`（`src/components/viz/primitives/tone.ts`）。
- Produces：
  - `HeadShare`（默认导出，`src/components/viz/HeadShare.tsx`）：
    - props：`{ name: string; heads: number; kv: number | 'latent'; cache: number; max: number; ratio?: string }`；
    - 联动 key：`q`（query head）、`kv`（缓存的 K/V 和 latent）、`expand`（query head → K/V 的连线；MLA 的虚线不带 key）；
  - `Compare.astro`：
    - props：`{ label; legend?: LegendItem[]; legendNote?; corner?; columns?: CompareColumn[]; rows?: CompareRow[]; mobile?: 'grid' | 'stack' }`，具名 slot `caption`；
    - 导出类型 `CompareColumn { label; key?; hl? }`、`CompareRow { name; cells: string[] }`、`LegendItem { tone: Tone; label; round? }`；
  - `ComparePanel.astro`：props `{ name; note?; from? }`，必须是 `Compare` 的直接子元素；
  - DOM：`figure.cmp`、`[data-cmp-panel="<name>"]`、`.cmp__arrow`、`.cmp__from`、`table.cmp__table`、带 `hl` 的列的 `th` / `td[data-hl]`。

- [ ] **Step 1: 写 HeadShare 的失败测试 `tests/unit/head-share.test.tsx`**

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import HeadShare from '../../src/components/viz/HeadShare';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('HeadShare', () => {
  it('draws query heads, grouped K/V blocks, links and the cache bar for GQA', () => {
    const out = renderToStaticMarkup(<HeadShare name="GQA" heads={8} kv={2} cache={4} max={16} ratio="1/4" />);
    expect(out).toContain('aria-label="GQA：8 个 query head，2 组 K/V"');
    expect(count(out, /<circle class="viz-head viz-tone-accent"/g)).toBe(8);
    expect(count(out, /class="viz-block viz-tone-warn hs__kv" data-hl="kv"/g)).toBe(2);
    expect(count(out, /<g class="viz-arrow viz-tone-muted" data-hl="expand">/g)).toBe(8);
    expect(out).toContain('style="width:25%"');
    expect(out).toContain('<div class="hs__val mono">4·d<sub>h</sub><span class="hs__ratio">（1/4）</span></div>');
  });
  it('draws MLA as a latent bar plus one RoPE key, with dashed links outside the expand highlight', () => {
    const out = renderToStaticMarkup(<HeadShare name="MLA" heads={8} kv="latent" cache={4.5} max={16} />);
    expect(out).toContain('aria-label="MLA：8 个 query head，共享一个低秩 latent"');
    expect(count(out, /hs__latent/g)).toBe(1);
    expect(count(out, /hs__kv/g)).toBe(1);
    expect(count(out, /stroke-dasharray="3 2"/g)).toBe(8);
    expect(out).not.toContain('data-hl="expand"');
    expect(out).toContain('hs__fill hs__fill--latent');
  });
  it('rejects a cache larger than the scale', () => {
    expect(() => renderToStaticMarkup(<HeadShare name="X" heads={8} kv={8} cache={20} max={16} />)).toThrow(
      'HeadShare "X": need 0 <= cache <= max and max > 0',
    );
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/head-share.test.tsx`
Expected: FAIL，报 `Error: Cannot find module '../../src/components/viz/HeadShare'`

- [ ] **Step 3: 实现 `src/components/viz/HeadShare.tsx`**

```tsx
import { HS, headShareLayout } from '../../lib/viz-layout';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';
import { HeadRow } from './primitives/HeadRow';

interface Props {
  name: string;
  heads: number;
  /** KV head 个数（必须整除 heads）；'latent' 表示 MLA 式低秩 latent 缓存 */
  kv: number | 'latent';
  /** 每个 token、每层缓存的数，单位 d_h */
  cache: number;
  /** 同一张对比图里最大的 cache，用来统一底部条的比例尺 */
  max: number;
  /** 数值后面的补充说明，如 '1/8' */
  ratio?: string;
}

const fmt = (n: number) => String(Number(n.toFixed(2)));

/**
 * 一个变体里 query head 怎么共享 K/V：上排 query head，下排缓存的 K/V（或 MLA 的 latent），
 * 底部条是每个 token、每层的 KV cache。联动 key：q、kv、expand（query head 读哪组 K/V 的连线）。
 */
export default function HeadShare({ name, heads, kv, cache, max, ratio }: Props) {
  if (!(max > 0) || !(cache >= 0) || cache > max) throw new Error(`HeadShare "${name}": need 0 <= cache <= max and max > 0`);
  const s = headShareLayout(heads, kv);
  const latent = kv === 'latent';
  const label = latent ? `${name}：${heads} 个 query head，共享一个低秩 latent` : `${name}：${heads} 个 query head，${kv} 组 K/V`;
  return (
    <div className="hs" data-hs={name}>
      <Board width={HS.W} height={HS.H} label={label} framed={false}>
        {s.links.map((l, i) => (
          <Arrow key={`l${i}`} x1={l.from} y1={HS.QY + HS.R} x2={l.to} y2={HS.KY} head={false} dashed={latent} hl={latent ? undefined : 'expand'} />
        ))}
        <HeadRow n={heads} x={HS.PAD} width={HS.W - 2 * HS.PAD} y={HS.QY} r={HS.R} hl="q" />
        {s.latent && <Block x={s.latent.x} y={HS.KY} w={s.latent.w} h={HS.KS} tone="latent" hl="kv" className="hs__latent" />}
        {s.kvs.map((x, i) => (
          <Block key={`k${i}`} x={x - HS.KS / 2} y={HS.KY} w={HS.KS} h={HS.KS} tone="warn" hl="kv" className="hs__kv" />
        ))}
      </Board>
      <div className="hs__bar" aria-hidden="true">
        <span className={latent ? 'hs__fill hs__fill--latent' : 'hs__fill'} style={{ width: `${(cache / max) * 100}%` }} />
      </div>
      <div className="hs__val mono">
        {fmt(cache)}·d<sub>h</sub>
        {ratio && <span className="hs__ratio">（{ratio}）</span>}
      </div>
    </div>
  );
}
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npx vitest run tests/unit/head-share.test.tsx`
Expected: PASS（3 个用例）

- [ ] **Step 5: 重写 `tests/e2e/figure.spec.ts`（有意更新）**

用下面的内容整个替换。和旧版相比：
- 选择器从 `.hsc*` 换成 `figure.cmp` / `.hs*`；
- 每个面板多检查连线数；
- 新增演变箭头和维度表两个用例；
- 手机上保持 2×2 网格，演变箭头在手机上隐藏；
- 最后两个「回看图示」用例不变。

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
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('.cmp__name')).toHaveText(['MHA', 'MQA', 'GQA', 'MLA']);
  // [query head, KV 方块, latent 条, 连线, 条宽比例]；MLA 的那个 KV 方块是共享的解耦 RoPE key
  const expected: Record<string, [number, number, number, number, number]> = {
    MHA: [8, 8, 0, 8, 1],
    MQA: [8, 1, 0, 8, 0.125],
    GQA: [8, 2, 0, 8, 0.25],
    MLA: [8, 1, 1, 8, 0.28125],
  };
  for (const [name, [q, kv, lat, links, ratio]] of Object.entries(expected)) {
    const panel = fig.locator(`[data-cmp-panel="${name}"]`);
    await expect(panel.locator('circle.viz-head')).toHaveCount(q);
    await expect(panel.locator('.hs__kv')).toHaveCount(kv);
    await expect(panel.locator('.hs__latent')).toHaveCount(lat);
    await expect(panel.locator('.viz-arrow')).toHaveCount(links);
    const r = await panel.locator('.hs').evaluate(
      (el) => el.querySelector('.hs__fill')!.getBoundingClientRect().width / el.querySelector('.hs__bar')!.clientWidth,
    );
    expect(r).toBeCloseTo(ratio, 2);
  }
  await expect(fig.locator('[data-cmp-panel="GQA"] svg')).toHaveAttribute('aria-label', 'GQA：8 个 query head，2 组 K/V');
  await expect(fig.locator('[data-cmp-panel="MLA"] svg')).toHaveAttribute('aria-label', 'MLA：8 个 query head，共享一个低秩 latent');
  await expect(fig.locator('[data-cmp-panel="MQA"] .hs__val')).toHaveText('2·dh（1/8）');
  await expect(fig.locator('figcaption .katex').first()).toBeVisible();
});

test('labeled arrows connect neighbouring panels on desktop and are hidden in the mobile grid', async ({ page }, info) => {
  await page.goto(URL);
  const fig = page.locator('figure.cmp');
  await expect(fig.locator('.cmp__arrow:visible')).toHaveCount(info.project.name === 'mobile' ? 0 : 3);
  await expect(fig.locator('.cmp__from')).toHaveText(['全部共享 1 组', '放宽到 G 组', '改为压缩 K/V']);
});

test('the dimension table lists every variant and highlights the key columns', async ({ page }) => {
  await page.goto(URL);
  const table = page.locator('figure.cmp table.cmp__table');
  await expect(table.locator('tbody th')).toHaveText(['MHA', 'MQA', 'GQA', 'MLA']);
  await expect(table.locator('thead th.cmp__key')).toHaveText(['KV head 数', '每 token、每层缓存']);
  await expect(table.locator('tbody td.cmp__key')).toHaveCount(8);
  await expect(table.locator('tbody tr').nth(2).locator('td').nth(2)).toHaveText('1/4');
});

test('panels form one row on desktop and a 2×2 grid on mobile without horizontal scroll', async ({ page }, info) => {
  await page.goto(URL);
  const boxes = await page
    .locator('figure.cmp .cmp__panel')
    .evaluateAll((els) => els.map((e) => { const r = e.getBoundingClientRect(); return { top: Math.round(r.top), left: Math.round(r.left) }; }));
  expect(boxes).toHaveLength(4);
  if (info.project.name === 'mobile') {
    expect(boxes[0].top).toBe(boxes[1].top);
    expect(boxes[2].top).toBe(boxes[3].top);
    expect(boxes[2].top).toBeGreaterThan(boxes[0].top);
    expect(boxes[2].left).toBe(boxes[0].left);
    expect(boxes[1].left).toBeGreaterThan(boxes[0].left);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  } else {
    expect(new Set(boxes.map((b) => b.top)).size).toBe(1);
    expect(await page.locator('.cmp__glyph').nth(1).evaluate((el) => getComputedStyle(el, '::before').content)).toBe('"→"');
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

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e -- tests/e2e/figure.spec.ts`
Expected: 中间 4 个用例 FAIL（页面上还没有 `figure.cmp`）；第一个用例（章节顺序）和最后两个用例（回看图示链接）通过。

- [ ] **Step 6: 实现 Compare**

`src/components/compare/ComparePanel.astro`：

```astro
---
interface Props {
  /** 变体名，显示在面板顶部，也写到 data-cmp-panel 上 */
  name: string;
  /** 名字下面的一句话说明 */
  note?: string;
  /** 从上一个面板演变过来的说明，显示在两个面板之间的箭头上；第一个面板不显示箭头 */
  from?: string;
}
const { name, note, from } = Astro.props;
---
<div class="cmp__item" data-cmp-panel={name}>
  <div class="cmp__arrow">
    <span class="cmp__glyph" aria-hidden="true"></span>
    {from && <span class="cmp__from">{from}</span>}
  </div>
  <section class="cmp__panel" aria-label={name}>
    <div class="cmp__name mono">{name}</div>
    {note && <div class="cmp__note">{note}</div>}
    <div class="cmp__body"><slot /></div>
  </section>
</div>
```

`src/components/compare/Compare.astro`：

```astro
---
import { renderInline } from '@/lib/markdown';
import type { Tone } from '@/components/viz/primitives/tone';

export interface CompareColumn {
  label: string;
  /** 关键差异列：整列高亮 */
  key?: boolean;
  /** 联动高亮的 key：这一列的表头和单元格都写上 data-hl */
  hl?: string;
}
export interface CompareRow {
  name: string;
  /** 每列一个单元格，支持行内 Markdown 和 $公式$ */
  cells: string[];
}
export interface LegendItem {
  tone: Tone;
  label: string;
  /** 圆形色块（默认方形） */
  round?: boolean;
}
interface Props {
  /** 读屏用的整体说明 */
  label: string;
  legend?: LegendItem[];
  /** 图例后面的一句补充说明 */
  legendNote?: string;
  /** 维度表左上角的表头 */
  corner?: string;
  columns?: CompareColumn[];
  rows?: CompareRow[];
  /** 手机上的排法：'grid'（默认，两列网格，4 个面板就是 2×2，箭头隐藏）或 'stack'（上下堆叠，箭头朝下） */
  mobile?: 'grid' | 'stack';
}
const { label, legend = [], legendNote, corner = '', columns = [], rows = [], mobile = 'grid' } = Astro.props;
for (const r of rows) {
  if (r.cells.length !== columns.length) {
    throw new Error(`Compare "${label}": row "${r.name}" has ${r.cells.length} cells, expected ${columns.length}`);
  }
}
const cells = await Promise.all(rows.map((r) => Promise.all(r.cells.map((c) => renderInline(c)))));
const hasCaption = Astro.slots.has('caption');
---
<figure class:list={['cmp', { 'cmp--stack': mobile === 'stack' }]} aria-label={label}>
  <div class="cmp__board">
    <div class="cmp__panels"><slot /></div>
    {
      (legend.length > 0 || legendNote) && (
        <div class="cmp__legend">
          {legend.map((l) => (
            <span>
              <i class:list={['cmp__sw', `viz-tone-${l.tone}`, { 'cmp__sw--round': l.round }]} />
              {l.label}
            </span>
          ))}
          {legendNote && <span>{legendNote}</span>}
        </div>
      )
    }
  </div>
  {
    rows.length > 0 && (
      <div class="cmp__table-wrap">
        <table class="cmp__table">
          <thead>
            <tr>
              <th scope="col">{corner}</th>
              {columns.map((c) => (
                <th scope="col" class:list={{ cmp__key: c.key }} data-hl={c.hl}>
                  {c.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr>
                <th scope="row" class="mono">{r.name}</th>
                {columns.map((c, j) => (
                  <td class:list={{ cmp__key: c.key }} data-hl={c.hl} set:html={cells[i][j]} />
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    )
  }
  {hasCaption && <figcaption class="cmp__cap"><slot name="caption" /></figcaption>}
</figure>
```

- [ ] **Step 7: 样式**

在 `src/styles/viz.css` 末尾追加，前面空一行：

```css
/* ---------- HeadShare（Compare 面板里的 K/V 共享图） ---------- */
.hs .viz-svg { margin: 6px 0 8px; }
.hs .viz-arrow__line { stroke: var(--text-2); stroke-opacity: 0.55; }
.hs__bar { height: 8px; border: 1px solid var(--border); border-radius: 3px; background: var(--surface-2); overflow: hidden; }
.hs__fill { display: block; height: 100%; background: var(--warn); }
.hs__fill--latent { background: var(--viz-latent); }
.hs__val { font-size: 0.75rem; margin-top: 4px; }
.hs__ratio { color: var(--text-2); }

/* ---------- Compare：并排面板 + 演变箭头 + 维度表 ---------- */
.cmp { margin: 1rem 0 1.25rem; }
.cmp__board {
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 12px;
  background-color: var(--surface);
  background-image: radial-gradient(var(--dot) 1px, transparent 1px);
  background-size: 12px 12px;
}
/* 面板和箭头交替排成一行：轨道依次是 面板 1fr、箭头 58px、面板 1fr……第一个面板前的箭头隐藏 */
.cmp__panels { display: grid; grid-auto-flow: column; grid-auto-columns: minmax(0, 1fr) 58px; }
.cmp__item { display: contents; }
.cmp__item:first-child > .cmp__arrow { display: none; }
.cmp__arrow { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 2px; padding: 0 4px; text-align: center; font-size: 0.68rem; line-height: 1.35; color: var(--text-2); }
.cmp__glyph::before { content: '→'; font-size: 1.1rem; line-height: 1; color: var(--accent); }
.cmp__panel { min-width: 0; background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 8px 8px 10px; }
.cmp__name { font-weight: 700; font-size: 0.9rem; text-align: center; }
.cmp__note { font-size: 0.72rem; line-height: 1.4; min-height: 2.8em; color: var(--text-2); text-align: center; }
.cmp__legend { display: flex; flex-wrap: wrap; gap: 4px 14px; margin-top: 10px; font-size: 0.75rem; color: var(--text-2); }
.cmp__sw { display: inline-block; width: 10px; height: 10px; margin-right: 4px; vertical-align: -1px; border-radius: 2px; background: var(--tone); }
.cmp__sw--round { border-radius: 50%; }
.cmp__table-wrap { overflow-x: auto; margin-top: 10px; }
.cmp__table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
.cmp__table th, .cmp__table td { padding: 5px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
.cmp__table thead th { font-size: 0.75rem; color: var(--text-2); font-weight: 600; }
.cmp__table .cmp__key { background: var(--accent-soft); }
.cmp__table thead .cmp__key { color: var(--accent); }
.cmp__cap { margin-top: 8px; font-size: 0.85rem; line-height: 1.6; color: var(--text-2); }
.cmp__cap p { margin: 0.2rem 0; }
@media (max-width: 600px) {
  .cmp__board { padding: 8px; }
  /* 手机默认：两列网格（4 个面板就是用户确认过的 2×2），演变箭头隐藏，差异看维度表 */
  .cmp__panels { grid-auto-flow: row; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-auto-columns: auto; gap: 8px; }
  .cmp__arrow { display: none; }
  /* mobile="stack"：上下堆叠，箭头朝下 */
  .cmp--stack .cmp__panels { grid-template-columns: minmax(0, 1fr); gap: 0; }
  .cmp--stack .cmp__arrow { display: flex; flex-direction: row; gap: 6px; padding: 4px 0; }
  .cmp--stack .cmp__item:first-child > .cmp__arrow { display: none; }
  .cmp--stack .cmp__glyph::before { content: '↓'; }
}
```

- [ ] **Step 8: 迁移 attention-variants 的「图示」，删除旧组件**

`src/content/topics/transformer/attention-variants.mdx`：

1. 把 `import HeadShareCompare from '@/components/content/HeadShareCompare.astro';` 这一行换成三行：

```mdx
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import HeadShare from '@/components/viz/HeadShare';
```

2. 把 `## 图示` 下面从 `<HeadShareCompare` 到 `</HeadShareCompare>`（含）的整段换成下面的内容。图注文字一字不改，只是挪进了 `<Fragment slot="caption">`。`<Fragment slot="caption">` 后面和 `</Fragment>` 前面的空行必须保留，否则图注不会按 Markdown 解析：

```mdx
<Compare
  label="MHA / MQA / GQA / MLA：query head 怎么共享 K/V"
  legend={[
    { tone: 'accent', label: 'query head', round: true },
    { tone: 'warn', label: '缓存的 K/V' },
    { tone: 'latent', label: '低秩 latent' },
  ]}
  legendNote="底部条：每个 token、每层的 KV cache，同一比例尺"
  corner="变体"
  columns={[
    { label: 'KV head 数', key: true, hl: 'kv' },
    { label: '每 token、每层缓存', key: true },
    { label: '相对 MHA' },
    { label: '效果' },
  ]}
  rows={[
    { name: 'MHA', cells: ['$H = 8$', '$16\\,d_h$', '1', '基准'] },
    { name: 'MQA', cells: ['1', '$2\\,d_h$', '1/8', '略降'] },
    { name: 'GQA', cells: ['$G = 2$', '$4\\,d_h$', '1/4', '接近 MHA'] },
    { name: 'MLA', cells: ['不按 head 缓存', '$4.5\\,d_h$', '9/32', '论文报告不弱于 MHA'] },
  ]}
>
  <ComparePanel name="MHA" note="每个 head 一组 K/V">
    <HeadShare name="MHA" heads={8} kv={8} cache={16} max={16} />
  </ComparePanel>
  <ComparePanel name="MQA" note="所有 head 共享 1 组" from="全部共享 1 组">
    <HeadShare name="MQA" heads={8} kv={1} cache={2} max={16} ratio="1/8" />
  </ComparePanel>
  <ComparePanel name="GQA" note="分 2 组，组内共享" from="放宽到 G 组">
    <HeadShare name="GQA" heads={8} kv={2} cache={4} max={16} ratio="1/4" />
  </ComparePanel>
  <ComparePanel name="MLA" note="缓存低秩 latent + RoPE key" from="改为压缩 K/V">
    <HeadShare name="MLA" heads={8} kv="latent" cache={4.5} max={16} ratio="≈ GQA 2.25 组" />
  </ComparePanel>
  <Fragment slot="caption">

以 $H = 8$ 个 query head、GQA 分 $G = 2$ 组为例。连线表示每个 query head 读哪一组 K/V；底部条是每个 token、每层要缓存的数，四根条用同一比例尺：MHA 为 $2Hd_h$，GQA 为 $2Gd_h$，MQA 为 $2d_h$。MLA 取 DeepSeek-V2 的设置：latent 维度 $d_c = 4d_h$，外加所有 head 共享的 $d_h/2$ 维解耦 RoPE key，合计 $4.5\,d_h$，相当于只有 2.25 组的 GQA。注意 MLA 的缓存与 head 数无关：DeepSeek-V2 有 128 个 head，MLA 的 KV cache 只有 MHA 的约 1.8%。

  </Fragment>
</Compare>
```

3. 删除旧组件：

```bash
git rm src/components/content/HeadShareCompare.astro
```

Run: `grep -rn "HeadShareCompare" src tests`
Expected: 没有输出

- [ ] **Step 9: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e -- tests/e2e/figure.spec.ts`
Expected: PASS（desktop、mobile 各 7 个）

- [ ] **Step 10: README**

1. 把「写一个知识点」里的第 6 条（以 `6. 并排对比图（"query head 怎么共享 K/V"这类）：` 开头的那一整行）换成：

```markdown
6. 并排对比图：在 `## 图示` 下用 `Compare` + `ComparePanel`，写法见下面「组件」一节，例子是 `src/content/topics/transformer/attention-variants.mdx`。有「图示」一节时，对比题下方会自动出现「↑ 回看图示对比」。
```

2. 在「## 组件」列表的末尾（`- **图元**…` 那一条之后）追加：

```markdown
- **Compare（并排对比）**：`import Compare from '@/components/compare/Compare.astro';`、`import ComparePanel from '@/components/compare/ComparePanel.astro';`。
  - `<Compare label legend? legendNote? corner? columns? rows?>` 里直接放若干个 `<ComparePanel name note? from?>…</ComparePanel>`（必须是直接子元素）。电脑上面板排成一行，面板之间的箭头上写 `from`（从上一个变体怎么演变过来）；手机上默认排成两列网格（4 个面板就是 2×2），箭头隐藏；面板内容宽时写 `mobile="stack"`，改成上下堆叠、箭头朝下。
  - `columns` 是维度表的列 `{ label, key?, hl? }`：`key: true` 的列整列高亮（关键差异），`hl` 是联动高亮的 key。`rows` 是 `{ name, cells }`，`cells` 每列一格，支持行内 Markdown 和 `$公式$`；格数不对构建会失败。
  - 图注写在 `<Fragment slot="caption">…</Fragment>` 里，前后各空一行，才会按 Markdown 解析。
  - 面板里可以放任意组件，例如 `HeadShare`（`import HeadShare from '@/components/viz/HeadShare';`，写 `<HeadShare name heads kv cache max ratio? />`：`kv` 是 KV head 个数或 `"latent"`，`cache` 是每个 token、每层缓存的数（单位 d_h），`max` 是同一张图里最大的 `cache`，四根条因此用同一比例尺）。
```

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npm test && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部通过

Run: `lsof -nP -iTCP:4399 -sTCP:LISTEN`
Expected: 没有输出

- [ ] **Step 12: Commit**

```bash
git add src/components/viz/HeadShare.tsx src/components/compare src/styles/viz.css src/content/topics/transformer/attention-variants.mdx README.md tests/unit/head-share.test.tsx tests/e2e/figure.spec.ts
git commit -m "feat: Compare with evolution arrows and a dimension table; HeadShare replaces HeadShareCompare"
```

（`git rm` 已经把删除加进了暂存区。）

---

### Task 6: 全页联动高亮

**推荐模型：** cheap

**Files:**
- Create: `src/lib/highlight.ts`
- Create: `src/components/viz/highlight.ts`
- Modify: `src/layouts/BaseLayout.astro`
- Modify: `src/styles/viz.css`（末尾追加）
- Modify: `README.md`
- Test: `tests/unit/highlight.test.ts`
- Test: `tests/e2e/highlight.spec.ts`

**Interfaces:**
- Consumes（Task 5）：
  - 对比图里带 `data-hl="q" | "kv" | "expand"` 的 SVG 元素；
  - 维度表里 `hl: 'kv'` 那一列的 `th` / `td[data-hl="kv"]`。
- Produces：
  - `src/lib/highlight.ts`：
    - `type HighlightEvent = { type: 'enter' | 'leave' | 'tap'; key: string } | { type: 'clear' }`；
    - `nextHighlight(active: string | null, e: HighlightEvent): string | null`；
  - `src/components/viz/highlight.ts`：`initHighlight(): void`，可重复调用；
  - DOM 约定（Plan 2b 的 AnnotatedCode 也用它）：
    - 任何带 `data-hl="<key>"` 的元素都参与联动；
    - 当前 key 的所有元素加 `data-hl-on`；
    - 有高亮时 `<html>` 加 `data-hl-active`。

- [ ] **Step 1: 写状态转移的失败测试 `tests/unit/highlight.test.ts`**

```ts
import { describe, expect, it } from 'vitest';
import { nextHighlight } from '../../src/lib/highlight';

describe('nextHighlight', () => {
  it('follows the mouse: enter sets the key, leave clears only that key', () => {
    expect(nextHighlight(null, { type: 'enter', key: 'kv' })).toBe('kv');
    expect(nextHighlight('kv', { type: 'enter', key: 'q' })).toBe('q');
    expect(nextHighlight('kv', { type: 'leave', key: 'kv' })).toBeNull();
    expect(nextHighlight('q', { type: 'leave', key: 'kv' })).toBe('q');
  });
  it('toggles on tap', () => {
    expect(nextHighlight(null, { type: 'tap', key: 'kv' })).toBe('kv');
    expect(nextHighlight('kv', { type: 'tap', key: 'kv' })).toBeNull();
    expect(nextHighlight('q', { type: 'tap', key: 'kv' })).toBe('kv');
  });
  it('clears', () => {
    expect(nextHighlight('kv', { type: 'clear' })).toBeNull();
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/highlight.test.ts`
Expected: FAIL，报 `Error: Cannot find module '../../src/lib/highlight'`

- [ ] **Step 3: 实现 `src/lib/highlight.ts`**

```ts
/** 联动高亮的事件：鼠标移入 / 移出某个 key，点按（触屏）某个 key，或清除 */
export type HighlightEvent = { type: 'enter' | 'leave' | 'tap'; key: string } | { type: 'clear' };

/** 给定当前高亮的 key 和一个事件，返回新的 key（null 表示没有高亮） */
export function nextHighlight(active: string | null, e: HighlightEvent): string | null {
  switch (e.type) {
    case 'enter':
      return e.key;
    case 'leave':
      return active === e.key ? null : active;
    case 'tap':
      return active === e.key ? null : e.key;
    case 'clear':
      return null;
  }
}
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npx vitest run tests/unit/highlight.test.ts`
Expected: PASS（3 个用例）

- [ ] **Step 5: 写失败的 E2E `tests/e2e/highlight.spec.ts`**

```ts
import { expect, test } from '@playwright/test';

const URL = 'transformer/attention-variants/';

test('pointing at the KV column highlights the cached K/V in every panel', async ({ page }, info) => {
  await page.goto(URL);
  const cell = page.locator('figure.cmp tbody tr').nth(2).locator('td[data-hl="kv"]');
  const blocks = page.locator('figure.cmp .cmp__panels [data-hl="kv"]');
  await expect(blocks).toHaveCount(13); // 8 + 1 + 2 + (1 latent + 1 RoPE key)
  if (info.project.name === 'mobile') {
    await cell.tap();
  } else {
    await cell.hover();
  }
  await expect(page.locator('html')).toHaveAttribute('data-hl-active', '');
  await expect(page.locator('figure.cmp .cmp__panels [data-hl-on]')).toHaveCount(13);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveCount(1);
  // 其余联动元素变淡（有 0.15s 过渡，用 poll 等它结束）
  const q = page.locator('[data-cmp-panel="MHA"] circle[data-hl="q"]').first();
  await expect.poll(() => q.evaluate((el) => getComputedStyle(el).opacity)).toBe('0.25');
  if (info.project.name === 'mobile') {
    await cell.tap();
  } else {
    await page.mouse.move(2, 2);
  }
  await expect(page.locator('[data-hl-on]')).toHaveCount(0);
  await expect(page.locator('html')).not.toHaveAttribute('data-hl-active', '');
});

test('on touch screens, tapping blank space clears the highlight', async ({ page }, info) => {
  test.skip(info.project.name !== 'mobile', 'touch only');
  await page.goto(URL);
  await page.locator('[data-cmp-panel="GQA"] .hs__kv').first().tap();
  await expect(page.locator('[data-hl-on]').first()).toBeVisible();
  await page.locator('h1').tap();
  await expect(page.locator('[data-hl-on]')).toHaveCount(0);
});

test('a mouse click does not pin the highlight', async ({ page }, info) => {
  test.skip(info.project.name === 'mobile', 'mouse only');
  await page.goto(URL);
  const cell = page.locator('figure.cmp tbody td[data-hl="kv"]').first();
  await cell.click();
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(4);
  await page.mouse.move(2, 2);
  await expect(page.locator('[data-hl-on]')).toHaveCount(0);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e -- tests/e2e/highlight.spec.ts`
Expected: FAIL：`data-hl-active` 和 `[data-hl-on]` 都不会出现。

- [ ] **Step 6: 实现 DOM 绑定 `src/components/viz/highlight.ts`**

```ts
import { nextHighlight, type HighlightEvent } from '../../lib/highlight';

/**
 * 全页共用一个"当前高亮的 key"：代码行（@hl 标注）、图里的元素、维度表的单元格只要写了同一个 data-hl，就一起高亮。
 * 电脑上鼠标悬停，触屏上点按（再点一次或点空白处取消）。点在按钮、链接上不触发。
 * 高亮的元素加 data-hl-on，<html> 加 data-hl-active；样式见 src/styles/viz.css。
 */
let active: string | null = null;
let bound = false;

function apply(next: string | null): void {
  if (next === active) return;
  active = next;
  document.querySelectorAll('[data-hl-on]').forEach((el) => el.removeAttribute('data-hl-on'));
  if (next) document.querySelectorAll(`[data-hl="${CSS.escape(next)}"]`).forEach((el) => el.setAttribute('data-hl-on', ''));
  document.documentElement.toggleAttribute('data-hl-active', next !== null);
}

function send(e: HighlightEvent): void {
  apply(nextHighlight(active, e));
}

function keyOf(target: EventTarget | null): string | null {
  if (!(target instanceof Element)) return null;
  return target.closest('[data-hl]')?.getAttribute('data-hl') ?? null;
}

export function initHighlight(): void {
  if (bound) return;
  bound = true;
  document.addEventListener('pointerover', (e) => {
    if (e.pointerType !== 'mouse') return;
    const key = keyOf(e.target);
    if (key) send({ type: 'enter', key });
  });
  document.addEventListener('pointerout', (e) => {
    if (e.pointerType !== 'mouse') return;
    const key = keyOf(e.target);
    if (key && keyOf(e.relatedTarget) !== key) send({ type: 'leave', key });
  });
  document.addEventListener('click', (e) => {
    // 鼠标已经靠悬停处理；键盘触发的 click 的 pointerType 是 ''
    if (!(e instanceof PointerEvent) || e.pointerType === 'mouse' || e.pointerType === '') return;
    if (e.target instanceof Element && e.target.closest('button, a, input, summary')) return;
    const key = keyOf(e.target);
    send(key ? { type: 'tap', key } : { type: 'clear' });
  });
}
```

- [ ] **Step 7: 在每个页面初始化**

`src/layouts/BaseLayout.astro` 底部的 `<script>` 改为：

```astro
    <script>
      import { initReveal } from '@/components/layout/reveal';
      import { initTheme } from '@/components/layout/theme';
      import { initHighlight } from '@/components/viz/highlight';
      initReveal();
      initTheme();
      initHighlight();
    </script>
```

- [ ] **Step 8: 样式**

在 `src/styles/viz.css` 末尾追加，前面空一行。这一节必须在 Compare 那一节之后：`.cmp__table [data-hl-on]` 和 `.cmp__table .cmp__key` 的优先级相同，写在后面，高亮的底色才能盖过关键列的底色。

```css
/* ---------- 联动高亮（src/components/viz/highlight.ts 写 data-hl-on / html[data-hl-active]） ---------- */
.viz-svg [data-hl] { transition: opacity 0.15s; }
html[data-hl-active] .viz-svg [data-hl]:not([data-hl-on]) { opacity: 0.25; }
.viz-svg [data-hl-on]:is(circle, rect, line, polygon, path),
.viz-svg [data-hl-on] :is(circle, rect, line, polygon, path) {
  stroke: var(--link-hl);
  stroke-width: 2.5px;
  stroke-opacity: 1;
}
.cmp__table [data-hl] { cursor: default; }
.cmp__table [data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

- [ ] **Step 9: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e -- tests/e2e/highlight.spec.ts`
Expected: PASS（desktop 2 个通过、1 个 skipped；mobile 2 个通过、1 个 skipped）

- [ ] **Step 10: README**

在「## 组件」列表的末尾（`- **Compare（并排对比）**…` 那一条和它的子列表之后）追加：

```markdown
- **联动高亮**：任何元素写上 `data-hl="<key>"`，全页同一个 key 的元素就会一起高亮：电脑上鼠标悬停，手机上点一下（再点一次或点空白处取消）。图元的 `hl` 属性、`Compare` 列的 `hl` 都是在写这个属性。attention-variants 用到的 key：`q`（query head）、`kv`（缓存的 K/V）、`expand`（query head 读哪组 K/V 的连线）。
```

- [ ] **Step 11: 完整检查 + 暴露面检查**

Run: `npm run typecheck && npm test && npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npm run test:e2e`
Expected: 全部通过

Run: `grep -rnE "0\.0\.0\.0|--host" src tests astro.config.ts playwright.config.ts package.json .github`
Expected: 没有输出（所有服务只监听本机）

Run: `lsof -nP -iTCP:4399 -sTCP:LISTEN`
Expected: 没有输出

- [ ] **Step 12: Commit**

```bash
git add src/lib/highlight.ts src/components/viz/highlight.ts src/layouts/BaseLayout.astro src/styles/viz.css README.md tests/unit/highlight.test.ts tests/e2e/highlight.spec.ts
git commit -m "feat: page-wide linked highlighting via data-hl"
```

---

## Self-review

- **Spec 覆盖：**
  - §7.1 图元：张量方块、head 行、箭头 / 连线、滑块、点阵画板 → Task 3。heatmap、timeline 推迟（见 Design decisions 5）。
  - §7.2 组件和手机适配：
    - Explorable 滑块占满整行 → Task 4；
    - Stepper 只有按钮、不自动播放 → Task 4；
    - Compare 手机布局（默认 2×2 网格；`mobile="stack"` 上下堆叠、箭头朝下）→ Task 5。
  - §7.3 Compare 规则：
    - 同一比例尺 → `HeadShare` 的 `max`；
    - 演变箭头写差异 → `from`；
    - 维度表、关键列高亮 → `columns[].key`；
    - 同一套颜色 → 图例和 tone 共用 `viz-tone-*`。
  - §7.4 联动高亮 → Task 6，用 DOM 模块代替 context，见 Design decisions 2。
  - §10 质量门：typecheck、CI 加固 → Task 1。
  - AnnotatedCode、pytest、Shiki、对比度在 Plan 2b。
- **占位符：** 每个代码步骤都给了完整代码。改动已有文件的地方，都给了原文定位和替换后的文字。
- **类型一致：**
  - `headShareLayout` / `HS` 在 Task 3 定义，在 Task 5 使用；`clampStep` 在 Task 3 定义，在 Task 4 使用。
  - `Tone` 在 Task 3 定义，`Compare.astro` 引用它。
  - `data-hl` 的 key（`q`、`kv`、`expand`）在 Task 5 的 `HeadShare` 和 MDX 里写入，Task 6 的测试使用；Plan 2b 的 GQA 代码沿用同样的 key。
- **中间状态：** 每个任务结束时完整检查都能通过。
  - Task 4 时页面上还是旧的 `HeadShareCompare`，计算器和它互不影响。
  - Task 5 时章节还是 `直觉 / 图示 / 推导`，Plan 2b 加 `手撕` 时再更新 `figure.spec.ts` 的第一个用例。
