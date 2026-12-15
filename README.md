# LLM 面试复习

LLM Research Scientist 面试快速复习网站。Astro 静态站，部署在 GitHub Pages。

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

## 写一个知识点

1. 在 `src/content/topics/<模块 id>/` 下新建 `<知识点 id>.mdx`，模块 id 见 `src/content/modules.yaml`。
2. 头部字段：`title`、`module`、`order`、`summary`、`keyPoints`（3–5 条）、`questions`（≥3 道，`id` 全站唯一，`type` ∈ 概念/对比/计算/开放/手撕）、`reviewed`、`updated`；可选 `stats`、`related`、`papers`。
3. 正文用标准二级标题：`## 直觉`、`## 图示`、`## 推导`、`## 手撕`（会自动显示 `01 // intuition` 这类编号标签）。
4. 提示框：在 frontmatter 后写 `import Callout from '@/components/content/Callout.astro';`，正文中用 `<Callout type="warn|ask|ok">…</Callout>`。
5. 缩写：正文里出现的全大写缩写（至少 2 个大写字母，如 GQA、BF16）必须先登记到 `src/data/glossary.ts`（英文全称、中文名、一句话解释、可选的详解知识点）。详解页会在 TL;DR 里列出本页缩写，并在每个缩写第一次出现的地方加虚下划线，点开显示全称。代码和公式里的不算。用 `npm run dev` 预览时，改了 `src/data/glossary.ts` 需要重启 dev server，正文里的标注才会更新。
6. 并排对比图（"query head 怎么共享 K/V"这类）：在 `## 图示` 下用 `import HeadShareCompare from '@/components/content/HeadShareCompare.astro';`，写 `<HeadShareCompare heads={8} panels={[{ name, note, kv, cache, ratio? }]}>图注</HeadShareCompare>`。`kv` 是 KV head 个数或 `'latent'`，`cache` 是每 token、每层缓存的数（单位 d_h）。有「图示」一节时，对比题下方会自动出现「↑ 回看图示对比」。
7. 新写或修改的内容 `reviewed: false`；审核通过后改为 `true` 并更新 `updated`。
8. 只用公开资料：网站对整个互联网公开。

构建时会校验头部字段、`related` 是否存在、题目 id 是否重复、`updated` 是否晚于今天、缩写是否已登记，有错误构建会失败。

## 部署

1. 在 GitHub 新建一个**公开**仓库（免费版 Pages 需要公开仓库）。网站会对整个互联网公开。
2. 先设置 Pages：仓库 **Settings → Pages → Build and deployment → Source** 选 **GitHub Actions**（必须在第一次 push 之前，否则首次 `deploy-pages` 会失败）。
3. `git remote add origin <仓库地址> && git push -u origin main`。如果首次运行仍在部署步骤失败，到 **Actions** 页面点 **Re-run all jobs** 即可。
4. 之后每次 push 到 `main`，`.github/workflows/deploy.yml` 会依次跑类型检查、单元测试、构建、E2E，全部通过才发布，并以匿名身份访问一次确认站点可达。
5. 网址：`https://<用户名>.github.io/<仓库名>/`。如果仓库名就是 `<用户名>.github.io`，把工作流里的 `SITE_BASE` 改成 `/`。
