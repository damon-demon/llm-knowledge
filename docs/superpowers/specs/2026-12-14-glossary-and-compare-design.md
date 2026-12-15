# 缩写表 + 并排对比图 设计

日期：2026-12-14 · 状态：已确认（用户在浏览器里看过效果图，回复"没问题，继续执行吧"）

## 1. 要解决的问题

1. **缩写没有全称。** 详解页上 MHA、GQA、BF16、TP 这类缩写直接出现，没有地方给出全称。
2. **对比内容没有图。** 本站的核心卖点是"对比一目了然"，可是 MHA / MQA / GQA / MLA 这一页只有文字，没有并排对比的图。

## 2. 用户确认过的方案

- **缩写（方案 C）：**
  - 全站一份缩写表，每条记录英文全称、中文名、一句话解释，以及可选的详解知识点。
  - 详解页 TL;DR 框底部增加一行"本页缩写"，完整列出本页出现过的缩写。
  - 每个缩写在本页第一次出现时带虚下划线，点一下弹出全称；之后再出现就是普通文字。
  - 构建检查：正文里出现缩写表里没有的全大写缩写时，构建失败。
- **对比图：** 放在"02 图示"一节，位于 01 直觉和 03 推导之间。
  - 四个小面板并排（small multiples），每个面板画 query head → KV head 的连线。
  - 每个面板底部有一根 KV cache 条，四根条用同一比例尺。
  - 手机上排成 2×2 网格，不横向滚动。
  - "对比"类面试题的答案下面放一个链接，跳回这张图。

## 3. 缩写表

### 3.1 数据：`src/data/glossary.ts`

用 TypeScript 写数据，原因有两个：`astro.config.ts` 里的 rehype 插件要直接 import 它；也不必再引入 YAML 解析库。

```ts
interface GlossaryEntry {
  term: string;   // 原文写法，区分大小写：'MHA'、'RoPE'、'BF16'
  full: string;   // 英文全称
  zh: string;     // 中文名
  desc: string;   // 一句话解释
  topic?: string; // 详解所在的知识点 id（可选）
}
interface GlossaryData { entries: GlossaryEntry[]; ignore: string[] }
```

- `ignore` 收录不需要解释的全大写词，目前是存储单位：KB、MB、GB、TB。
- 首批词条覆盖现有内容：MHA、MQA、GQA、MLA、KV、RoPE、TP、BF16。

### 3.2 什么算"缩写"（构建检查用）

- 一个词只由大写字母和数字组成，并且至少有 2 个大写字母，就算缩写。例子：GQA、KV、BF16、FP8。
- H100、A100 只有 1 个大写字母，不算。RoPE、MoE、LoRA 这类大小写混写的词也不算。
- 前后紧挨着英文字母或数字时不算，所以 SwiGLU 里的 GLU 不会被识别。
- 混写缩写（RoPE 等）可以登记进缩写表，登记后照样标注和列出，只是检查不强制要求登记。

### 3.3 检查哪些文字

- **检查范围：** title、summary、stats 的 label、keyPoints、每道题的 q 和 a、MDX 正文。
- **剔除范围：** 代码块、行内代码、`$…$` / `$$…$$` 公式、链接地址、MDX 的 import/export 行、JSX 标签本身、HTML 和 MDX 注释。
- **不检查：** papers 的论文标题，因为那是原文照抄。模块的名称、描述和亮点也不检查（它们不在详解页显示）。
- **报错格式：** `topic "<id>": abbreviation "<X>" is not in the glossary — add it to entries in src/data/glossary.ts, or to ignore if it needs no explanation (code and math are not checked)`。
- **缩写表自身也要校验：**
  - term 不能重复；
  - 生成的 id 不能冲突；
  - term、full、zh、desc 不能为空；
  - topic 必须是存在的知识点；
  - term 不能同时出现在 ignore 里。

### 3.4 首次出现标注

- **怎么标：** 一个 rehype 插件把每个缩写在本页的第一次出现包成：
  ```html
  <button type="button" class="gl" popovertarget="gl-mha" data-term="MHA" style="anchor-name: --gl-mha">MHA</button>
  ```
- **不标的位置：** a、button、code、pre、kbd、script、style、svg、math、h1–h6，以及 class 以 `katex` 开头的元素里面的文字。
- **MDX 的 JSX 元素**（例如 Callout）不跳过，要进入它的 children 继续处理。
- **"本页第一次"的范围：** 正文 → 面试题（按页面顺序，每题先 q 后 a）。TL;DR 框里不标注，因为"本页缩写"就在旁边。页面标题也不标注。
  - 正文由 Astro 的 markdown 管线处理，插件把本页正文里标注过的词写进 `file.data.astro.frontmatter.glossaryMarked`，页面通过 `render(entry).remarkPluginFrontmatter` 读到。
  - 详解页在 frontmatter 里按顺序渲染所有题目，共享同一个 `seen` 集合，起始值就是正文已经标注过的词。渲染好的 HTML 通过新的可选 prop 交给 QuestionItem。
  - 不能让各个 QuestionItem 各自渲染：Astro 会并行渲染同级组件，顺序没有保证。
- **题库页（/quiz/）不标注。**

### 3.5 弹出框

- **实现：** 用原生 Popover API，`popover="auto"` 自带点击外部关闭、Esc 关闭、同时只开一个。不需要写 JS。
- **结构：** 每个词条一个 `<div id="gl-xx" popover class="gl-pop" data-pagefind-ignore>`，放在页面里。内容依次是：
  - 「**MHA** · Multi-Head Attention · 多头注意力」；
  - 一句话解释；
  - 如果词条有 topic，并且 topic 不是当前页，再加一行「→ 详解：<知识点标题>」链接。
- **定位：**
  - 支持 CSS anchor positioning 的浏览器（用 `@supports (position-anchor: --a)` 判断）：用 `position-anchor: --gl-xx` 定位在词下方、左边对齐缩写；靠近右边缘时整体左移（`left: clamp(12px, anchor(left), …)`，两侧始终留 12px）；下方放不下时翻到上方（`flip-block`）。
  - 不支持的浏览器：用浏览器默认样式，弹出框居中显示。
- **宽度：** `min(320px, 100vw - 24px)`。在 390px 宽的手机上，弹出框必须完整落在视口里。
- **交互：** 点击（或触摸）打开，桌面端也一样。不做悬停打开：悬停打开后再点击会被切换成关闭，体验反而更乱。

### 3.6 "本页缩写"

- **位置：** TL;DR 框底部，上面一条虚线分隔，小标题是「本页缩写」。
- **内容：** 每项显示「**MHA** Multi-Head Attention 多头注意力」，HTML 结构是 `dl > div > dt + dd`。
- **顺序：** 按第一次出现的顺序：标题 → summary → stats → keyPoints → 正文 → 题目。插件标注过、但文字扫描没扫到的词，补在列表最后。
- 本页没有缩写时，整行不显示。
- 每个列表项都有对应的弹出框。

## 4. 并排对比图

### 4.1 组件：`src/components/content/HeadShareCompare.astro`

```ts
interface Panel {
  name: string;           // 'MHA'
  note: string;           // '每个 head 一组 K/V'
  kv: number | 'latent';  // KV head 个数；'latent' 表示 MLA 式低秩缓存
  cache: number;          // 每 token、每层缓存的数，单位 d_h
  ratio?: string;         // 额外说明，如 '1/8'
}
interface Props { heads: number; panels: Panel[] }
// 默认 slot 是图注（Markdown，可以写 $公式$），渲染在 <figcaption> 里。
```

- **结构：** `<figure class="hsc">`。每个面板依次是：名称（mono 粗体）、一行说明、SVG、KV cache 条、数值标签「16·d<sub>h</sub>（1/8）」。
- **SVG 只画三样东西：**
  - 顶部 `heads` 个 query head 圆点，颜色用 `--accent`；
  - 底部的 KV head 方块，颜色用 `--warn`；
  - 两者之间的连线，颜色用 `--text-2`，带透明度。
- **连线规则：** query head h 连到 KV 组 ⌊h·kv/heads⌋，KV 方块的横坐标取它那组 query head 的平均值。
- **`kv: 'latent'` 时：**
  - 中间画一根宽条代表低秩 latent，用新色板 `--viz-latent`（浅色 #8250df、深色 #a371f7）；
  - 旁边画一个小 `--warn` 方块，代表所有 head 共享的解耦 RoPE key；
  - 连线用虚线。
- **KV cache 条和数值标签用 HTML 写**，这样手机上字号不会被 SVG 缩小。
  - 条宽 = cache / 所有面板中最大的 cache × 100%；
  - 普通面板的填充色是 `--warn`，latent 面板是 `--viz-latent`。
- **图例：** query head、缓存的 K/V、低秩 latent。
- **无障碍：** 每个 SVG 设置 `role="img"`，并加 `aria-label`，例如「MHA：8 个 query head，8 组 K/V」「MLA：8 个 query head，共享一个低秩 latent」。
- **布局：**
  - 桌面端：每行最多 4 列，`grid-template-columns: repeat(min(N,4), minmax(0,1fr))`；
  - 600px 以下改为 2 列；
  - 底板用 `--dot` 点阵背景，和效果图一致。

### 4.2 内容

在 `attention-variants.mdx` 的「直觉」和「推导」之间加一节「## 图示」，以 H = 8、GQA 的 G = 2 为例：

| 面板 | kv | cache | ratio |
|---|---|---|---|
| MHA：每个 head 一组 K/V | 8 | 16 | — |
| MQA：所有 head 共享 1 组 | 1 | 2 | 1/8 |
| GQA：分 2 组，组内共享 | 2 | 4 | 1/4 |
| MLA：只缓存低秩 latent | latent | 4.5 | ≈ GQA 2.25 组 |

图注写在 slot 里，交代三点：
- 连线和条的含义；
- MLA 的数字取自 DeepSeek-V2：$d_c = 4d_h$，外加所有 head 共享的 $d_h/2$ 解耦 RoPE key，合计 $4.5\,d_h$。论文里的说法是"相当于只有 2.25 组的 GQA"。
- 数字的来源：MHA 是 $2 n_h d_h$，GQA 是 $2 G d_h$，MQA 是 $2 d_h$。

### 4.3 对比题链回图示

- 本页正文有「图示」一节时，详解页把 `figureHref="#<图示 heading slug>"` 传给 QuestionItem。
- `type === '对比'` 的题目在答案下方显示 `<a class="qi__fig">↑ 回看图示对比</a>`。
- 题库页不传这个 prop，所以不会显示。

## 5. 不做的事

- 题库页的缩写标注（以后可以复用同一个插件）。
- 全站缩写总表页面。
- 悬停打开弹出框。
- 交互式图（Plan 2 的 viz 组件和 React 不在这次范围内）。
- 章节编号：保持现有的固定编号，本页显示为 01 02 03 05 06。

## 6. 测试

- **单元测试：**
  - 缩写识别（边界、数字、混写、前后紧挨字母）；
  - 正文剔除（代码、公式、链接、import、JSX、注释）；
  - 词条匹配（长词优先、区分大小写、按出现顺序去重）；
  - 缩写表校验的每一条规则；
  - rehype 插件：只标第一次；跳过 code、a、标题、KaTeX；共享 `seen`；写入 `glossaryMarked`；
  - `renderMarkdown` 的标注选项。
- **E2E（桌面 + 手机）：**
  - "本页缩写"的内容和顺序；
  - 每个词全页最多一个 `.gl`；
  - MHA 标在正文里、BF16 标在题目里；
  - 标题、代码、公式、链接里没有 `.gl`；
  - 点击打开、Esc 关闭、点外部关闭；
  - 桌面端弹出框在词的下方；手机端弹出框完整落在视口里；
  - 题库页没有 `.gl`；
  - 图示一节位于直觉和推导之间；四个面板的 KV 方块数是 8 / 1 / 2 / 1（MLA 那个是解耦 RoPE key），latent 条只出现在 MLA；
  - 条宽比例为 100% / 12.5% / 25% / 28.125%；
  - 桌面端四个面板排成一行；手机端排成 2×2，且页面不横向滚动；
  - 图注里有 KaTeX；
  - 只有对比题有「回看图示」链接；
  - 目录里有 02 图示。
