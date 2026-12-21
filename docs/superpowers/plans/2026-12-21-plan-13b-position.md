# Plan 13b：位置编码（二）绝对位置、相对位置偏置与不加位置编码的层 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 8 批 `position-encoding`（「位置编码」，D212）两份计划（13a、13b，D216）的第二份，也是这个模块的最后一份。13b 写 RoPE 一族以外的三页：order 1 的绝对位置编码（sinusoidal 的平移是逐对的旋转、可学习的位置表、为什么自注意力需要位置），order 2 的相对位置偏置（Shaw、`Transformer-XL`、T5 的分桶、ALiBi），order 7 的不加位置编码的层（NoPE 怎样从因果 mask 得到位置、长上下文时的温度、Llama 4 的交错和两篇 1 : 3 交错的论文）。新题 17 道（前沿文件 `.superpowers/sdd/phase2-batch8-position-encoding-frontier.md` 的 A1、A2、A7 和 D 节表格的第 1、2、7 行）。已有页面只加指向和 `related`。

本计划不登记新缩写（`ALiBi`、`NoPE`、`iRoPE` 大小写混合，D216；`T5` 只有一个大写字母，构建不查）。做完以后 position-encoding 模块有 7 个知识点、40 道题，首页「位置编码」的卡片是「7 个知识点 · 40 题」，「手撕代码」是「103 个知识点 · 88 题」。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「13b 决定」一节（规划时已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-21-plan-13b-position.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `absolute-position`（绝对位置编码：sinusoidal 与可学习的位置嵌入） | 1 | Explorable（`AbsPosExplorer`）：$d = 32$、$b = 10^4$ 时位置 0–31 的 sinusoidal 热图（框出第 $m$ 行）和 $q_m$、$k_{m+\Delta}$ 的余弦随 $\Delta = 0$–63 的曲线（实线是当前的 $m$，虚线是 $m = 0$）；滑块「位置 m」和「投影」（不投影、随机投影，示意） | 必做，NumPy：`absolute_position.py`（`sinusoidal`、`offset_matrix`、`pe_cosine`、`projected_cosine`、`learned_lookup`；region 外是两个投影和图的读数） | 5 |
| `relative-position-bias`（相对位置与注意力偏置：Shaw、T5 bias 与 ALiBi） | 2 | Explorable（`RelBiasExplorer`）：32 个位置、8 个头的因果注意力里一个头的 32 × 32 偏置矩阵和最后一行的权重随距离的 32 根柱子；滑块「方法」（T5 分桶（示意）、ALiBi（精确））和「head h」（1 到 8） | 必做，NumPy：`relative_position_bias.py`（`alibi_slopes`、`alibi_bias`、`t5_bucket`、`shaw_index`、`causal_weights`；region 外是每个桶的第一个距离、图的偏置和读数） | 6 |
| `nope-interleaved`（NoPE 与交错 NoPE（iRoPE）：不加位置编码的层） | 7 | Explorable（`NopeExplorer`）：顶上一行 Llama 4 Scout 的 48 层（12 层不加位置编码），左边因果 mask 下均匀注意力的输出 $1/(m+1)$（精确），右边一个目标 key 的权重随上下文长度 $T = 2^{10}$–$2^{24}$ 的曲线（示意）；滑块「位置 m」和「温度」（不调、Llama 4） | 可选，NumPy：`nope_interleaved.py`（`nope_layers`、`uniform_output`、`llama4_scale`、`ssmax`、`swan_scale`、`target_weight`；region 外是图的曲线和读数），没有手撕题 | 6 |

**Architecture:**
- **一共 6 个任务：Task 1、3、5 是三张图，Task 2、4、6 是用它们的三页。** 每页的图放在它前面的任务里（图的库、组件、单元测试和 CSS 一起），页面任务写解法、pytest、页面、spec 和指针。nope-interleaved 放在最后：它的 `related` 指向 absolute-position、relative-position-bias（本计划的另两页）和 13a 的 rope-base-length、partial-rope，正文指向 13a 的 rope、partial-rope，放在最后时这些页面都已经存在，任何时候都没有指向还没建的页面的句子。指向一页的句子在那一页建好的任务里加（Task 2 加 rope、chat-template 指向 absolute-position 的两句，Task 4 加 rope-interpolation 指向 relative-position-bias 的一句，Task 6 加 rope、absolute-position、hybrid-architectures 指向 nope-interleaved 的三句）。
- 图的数和几何放在 `src/lib/`（`abs-position.ts`、`rel-bias.ts`、`nope.ts`），是纯函数，用 Vitest 测，不依赖已有的库。组件用 `renderToStaticMarkup` 测：画图部分是命名导出的 `PosPlot({ proj, m })`、`BiasPlot({ method, h })`、`NopePlot({ temp, m })`，单元测试直接渲染它们；两个滑块的参数导出成 `AP_PARAMS`、`PB_PARAMS`、`NP_PARAMS`，单元测试逐个核对名字、范围、初值和每一档的写法。
  - 每张图在 `solutions/position-encoding/` 里有一个 Python 孪生（`absolute_position.py`、`relative_position_bias.py`、`nope_interleaved.py` 里的 `figure_readouts`），图里的读数逐个对上，守卫也对等（TypeScript 拒绝的坏值，Python 一样拒绝，报一样的话）。`solutions/position-encoding/` 里的测试按 pytest 默认的 prepend 导入，`pytest.ini` 不用改。
- **图里的数分两种，说明里写明。** 精确的：sinusoidal 的热图和不投影时的余弦（$d = 32$、$b = 10^4$）、ALiBi 的偏置和权重（$m_h = 2^{-h}$）、因果 mask 下均匀注意力的输出 $1/(m+1)$（2305.19466 附录 C.1 的构造）、Llama 4 的层和温度（`transformers` v5.27.1 的默认）。示意的：随机投影（$W = I + 0.2(2u - 1)$，$u$ 来自固定种子 2 的 mulberry32）、T5 每个桶的偏置（$-m_h$ 乘上这个桶里最近的距离；学出来的值不是这样）、目标 key 的 logit 差固定为 9。示意的部分在图下的说明和提示框里写「示意」，不冒充测出来的结果。读数在每个滑块设定上都离进位的中点远（单元测试逐个查）。
- **页数：** 124 → 125（Task 2）→ 126（Task 4）→ 127（Task 6），Task 1、3、5 不加页。模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算。
- **已有页面只加指向、改 `related`：** 一共 32 处「原文 / 改成」。其中 23 处锚在本计划开始以前就在分支上的 20 条原文上（3 条各用两次：README 图组件清单里 `RopeExplorer` 那一条的开头 Task 1、3 各用一次，联动 key 里 rope 的两个 key 和解法清单里 `rope.py` 那一条 Task 2、4 各用一次），逐条列在末尾「依赖已有页面的原文」，**其中 18 条在 13a 写的或改过的文件上**（rope、rope-interpolation、rope-base-length、partial-rope 四页，partial-rope、rope-base-length 的 spec，README 的三个清单），13a 合并以前它的核对和审核还会改这些文件，执行前要复核；另外 2 条在 chat-template、hybrid-architectures 上。其余 9 处锚在本计划前面的任务写的行上（absolute-position、relative-position-bias 的 `related`，absolute-position 的一句，这两页 spec 里 `related`、模块顺序和首页卡片的断言），写的是前面那个任务写完以后的样子，不在末尾的清单里。`src/styles/viz.css` 有 3 处「末尾追加」（Task 1、3、5），不用原文定位。
- **`related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改：Task 2 后 absolute-position 是 `[rope]`、rope 的末尾加 absolute-position（共 5 个）；Task 4 后 absolute-position 是 `[rope, relative-position-bias]`，relative-position-bias 是 `[absolute-position, rope-interpolation]`，rope-interpolation 的末尾加 relative-position-bias（共 4 个）；Task 6 后 nope-interleaved 是 `[absolute-position, relative-position-bias, rope-base-length, partial-rope]`，这四页的末尾各加 nope-interleaved（absolute-position 3 个、relative-position-bias 3 个、rope-base-length 3 个、partial-rope 3 个）。hybrid-architectures 只加正文的一句，`related` 不改（它已经有 5 个，都是架构模块的页）。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy（已有的依赖）。三个解法都只用 NumPy。规划时本机的 Python 是 3.14.6（numpy 2.4.6、pytest 9.0.3），CI 版本的 venv `/private/tmp/p8d-t215` 是 numpy 2.5.5、pytest 9.2.0，两边的结果一样。测试不依赖哪个版本的库才有的行为、不依赖时钟和 libm 的最后一位：三角函数、对数和乘方在不同的 libm（和 NumPy 的 SIMD 实现）上最后几位可能不同，比较写 `rtol=0` 和明确的绝对误差，理由写在注释里；T5 的分桶另按 `transformers` v5.27.1 那样用 float32 算一遍、逐个相等；没有用 SciPy。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 position-encoding 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable）、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch8-position-encoding-frontier.md`。相关的条目：A1 absolute-position、A2 relative-position-bias、A7 nope-interleaved，以及它们引用的 B、C 条目（2026 年 6 月以后的只进追问）；D 节表格的第 1、2、7 行和表格之后的说明（13b 的指针和 `related`、可选的 chat-template 指针、E11 的可建性清单、不写的清单）；E 节。`.superpowers/sdd/progress.md` 的 D212、D216。
- 第 1 批约定和 5a–13a 的决定：`.superpowers/sdd/batch1-conventions.md`，尤其是「12a 审核后确认的事实」「12b 审核后确认的事实」「12c 决定」「13a 决定」（本计划的 Design decision 9 逐条落实了；执行前再读一遍，控制方以后又加了的照它改）。
- 上一份计划：`docs/superpowers/plans/2026-12-20-plan-13a-rope.md`，格式、检查顺序和 Explorable 的写法都和本计划一样；Explorable 见 `src/components/viz/RopeScaleExplorer.tsx`、`RopeBaseExplorer.tsx`，「方法」那种两档的开关照 `RopeScaleExplorer` 的「方法」滑块。
- 内容范例：13a 的 `src/content/topics/position-encoding/rope-interpolation.mdx`（Explorable 加手撕）、`rope-base-length.mdx`（可选的解法、没有手撕题）、`rope.mdx`（本模块的记号）。

**前置条件和分支：** 13a 合并以后的 `main`。本计划在 13a 的计划重放出来的树（`.superpowers/sdd/13a-logs/bundles/plan-13a-replay.bundle` 的 `e8a091c`）的副本上演练和重放；那棵树是 13a 的计划**在核对和审核修改以前**的样子，13a 合并以前会改掉其中一些行。本计划锚在 13a 写的文件上的原文都尽量短，在末尾「依赖已有页面的原文」里单独列出；预期的数字写成相对开始前的增量。控制方从 `main` 建 `plan-13b-position`。开始前按末尾的检查命令逐条复核；改了测试的个数，按「预期的数字」一节的说明平移。

```bash
git switch plan-13b-position
test -f docs/superpowers/plans/2026-12-20-plan-13a-rope.md && test -f src/content/topics/position-encoding/rope.mdx && test -f src/content/topics/position-encoding/rope-interpolation.mdx && test -f src/content/topics/position-encoding/rope-base-length.mdx && test -f src/content/topics/position-encoding/partial-rope.mdx && test -f src/components/viz/RopeScaleExplorer.tsx && test -f src/content/topics/architectures/hybrid-architectures.mdx && test -f src/content/topics/sft-peft/chat-template.mdx && test -f tests/e2e/slider-track.spec.ts && test ! -e src/content/topics/position-encoding/absolute-position.mdx && test ! -e src/content/topics/position-encoding/relative-position-bias.mdx && test ! -e src/content/topics/position-encoding/nope-interleaved.mdx && test ! -e src/lib/abs-position.ts && test ! -e src/lib/rel-bias.ts && test ! -e src/lib/nope.ts && test "$(command grep -rc 'apx__\|pbx__\|nox__' src tests | command grep -v ':0$' | wc -l | tr -d ' ')" = 0 && echo 'ready for plan 13b'
```

Expected：打印 `ready for plan 13b`（最后一项确认 CSS 前缀 `apx__`、`pbx__`、`nox__` 还没有人用过；13a 的 `RopeBaseExplorer` 用了 `rbl__` 和 `RBX`、`RB_PARAMS`、`rbReadouts` 这些名字，所以相对位置偏置的图用 `pb` 前缀）。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：三页各一道（E12），题干都以「对照本页「图示」一节，」开头，答案里各有一条「**在图上看。**」，按它点名的设定核对过。** `abspos-compare` 比 sinusoidal、可学习的位置表和 RoPE（AbsPosExplorer 的默认 $m = 8$ 不投影，再切到随机投影），`relbias-compare` 比 T5 的分桶和 ALiBi（RelBiasExplorer 的默认 ALiBi、第 4 个头，切到 T5 分桶，拖到第 1 个和第 8 个头），`nope-compare` 比 Llama 4、`RNope-SWA` 和 `SWAN-GPT` 的交错和温度（NopeExplorer 的默认「不调」，切到「Llama 4」）。三道都是对着图的文字对比题（12a–13a 的先例），**要用户在批次审核时确认**，不同意的改成概念题（id、题数不变）。
2. **任务顺序、order、前缀和标题。** `AbsPosExplorer`（Task 1）→ absolute-position（2）→ `RelBiasExplorer`（3）→ relative-position-bias（4）→ `NopeExplorer`（5）→ nope-interleaved（6），理由见 Architecture。order 照前沿文件 D 表：absolute-position 1、relative-position-bias 2、nope-interleaved 7（13a 的四页是 3–6）。题目 id 前缀 `abspos-`、`relbias-`、`nope-`。CSS 前缀 `apx__`、`pbx__`、`nox__`（规划时在 `src`、`tests` 里查过没人用；`rbx__` 没有人用，但 13a 的 `src/lib/rope-base.ts` 已经导出 `RBX`、`RB_PARAMS`、`rbReadouts`、`rbxMid`，相对位置偏置的库和组件一律用 `PB` / `pb` / `pbx__`，不会和它们混）。库文件 `src/lib/abs-position.ts`、`src/lib/rel-bias.ts`、`src/lib/nope.ts`。标题见上表。
3. **记号（模块的记号照 rope 页和 13a 已有的选择）：** absolute-position 的 $d$ 是嵌入的维数，$m$、$n$ 是位置，偏移是 $\Delta$，$\omega_i = b^{-2i/d}$ 是第 $i$ 对的频率，$PE_m$ 是位置 $m$ 的编码，$M_\Delta$ 是平移 $\Delta$ 的分块旋转；relative-position-bias 的 $i$、$j$ 是 query 和 key 的位置（因果注意力里 $j \le i$），Shaw 的截断距离是 $k$，T5 的桶数 $N$、最远的距离 $D$，ALiBi 第 $h$ 个头的斜率 $m_h$、头数 $H$；nope-interleaved 的 $m$ 是 query 的位置（从 0 数，位置 0 是 `<bos>`），$T$ 是当前的长度（一行里的 key 数），目标 key 的 logit 差是 $g$，乘在 logit 上的数是 $\lambda$，Llama 4 和 `SWAN-GPT` 的式子里 query 的位置是 $p$。每页一个符号只有一个意思，「记号」一段定义正文、keyPoints 和「推导」用到的每个符号。和 attention-basics、attention-variants 的 $q$、$k$ 一致。各页完整的记号见「13b 决定」。
4. **缩写表（D216、E5）：** 不登记新缩写。`ALiBi`、`NoPE`、`iRoPE`、`SSMax` 大小写混合，构建不查（12b 的 LoRA 先例）；`T5` 只有一个大写字母，构建也不查。构建会拦下的名字都放反引号：`BERT`、`BLEU`、`BLOOM`、`MPT-7B`、`KERPLE`、`FIRE`、`Transformer-XL`（连字符后面的 `XL` 也会被拦下）、`SWAN-GPT`、`NIAH`、`RULER`、`PG19`；`RoBERTa`、`xPos`、`RNope-SWA`（`SWA` 已经登记）构建不拦，按「名字放反引号」也放反引号。`title`、`summary`、`stats` 里不能放反引号，这几个名字在那里换成文字或 arXiv 号（relative-position-bias 的 summary 写「Dai 等」）。三张图里的字没有要登记的缩写：图里只有已经登记的 `RoPE` 和构建不查的 `T5`、`ALiBi`，`figabbr.py` 查三张图的源文件都是 `[]`。
5. **可选的手撕（nope-interleaved）写了、不出手撕题，要用户在批次审核时确认：** `nope_interleaved.py`（NumPy，7 个 pytest）把 Llama 4 的层和温度、均匀注意力、SSMax、`SWAN-GPT` 的放大和目标被摊薄后的权重落到代码上，图的曲线和读数也由它算、测试逐个对上。「手撕」一节让卡片写「含手撕」、首页「手撕代码」多 1 个知识点、题数不变（D162、D171、D181、D191、D202、D211、13a 的先例）。absolute-position、relative-position-bias 的解法是必做的，各有一道手撕题。
6. **示意和精确。** 见 Architecture。三页的提示框各写一句哪些是精确算的、哪些是示意（absolute-position：随机投影；relative-position-bias：T5 每个桶的偏置；nope-interleaved：logit 差固定为 9 的目标）。
7. **2026 年 6 月以后的论文（D36、E11 的严格读法）：** 9 篇（absolute-position 1 篇 2607.18759；relative-position-bias 3 篇 2608.03994、2611.31113、2611.01472；nope-interleaved 5 篇 2609.09085、2611.40623、2609.38109、2612.18111、2609.38530），只在「**追问」开头的段落里，第一次出现写「2026 年的 xxxx（N 位作者，只看了摘要）」，转述摘要的每一句都带「摘要说」（或「摘要没有给…」）；图注、图里的字里不出现。规划时只读了摘要。`TRONTOR`（EMNLP 2026 Findings，没有 arXiv 号）没有写。
8. **写作口径（前沿文件 E 节、brief 和 11a–13a 的教训）：**
   - 每一句外推的结论都写明设定：模型和大小、训练长度和测到的长度、数据或基准、比的是谁、是不是微调过（ALiBi 的 1.3B、1024 到 2048；2404.12224 的 1.1B、2048；`RNope-SWA` 的 8B、训练到 128k、测到 256k；`SWAN-GPT` 的 0.5B 消融模型训练长度 1K 和 8B 改造后的 32K）。「外推」和「插值」照原文的用法。
   - 配置和代码里的数带版本或日期：Hugging Face `transformers` 写 tag（v5.27.1），模型的配置写仓库（Llama 4 Scout 的 `meta-llama` 仓库要登录，页面写 `unsloth` 镜像的配置），Meta 的博客写日期（2025 年 4 月 5 日）。
   - 引用本页的题写「见本页「面试追问」一节里讲…的那道题」，别的页的题写「那一页「面试追问」一节里讲…的那道题」，别的页写「「〈标题〉」那一页」，读者看到的文字里不写题目 id。
   - 具体的 checkpoint、模型、数据集、基准和配置的键放反引号，登记过的缩写不放；`title`、`summary`、`stats` 里不放反引号。
9. **11b–13a 审核后确认的事实，本计划这样落实：**
   - **钉住哪个是哪个。** 三张图的单元测试钉每个格子、每根柱子、每条线的点、每个刻度和行名的位置（用 lib 的 `apx*`、`pbx*`、`npx*` 算）、每条虚线和短线的位置、图例的每一对（色块和名字）、每个读数的 key 在它自己那一行、每个滑块的名字、范围、初值和每一档的写法（`AP_PARAMS`、`PB_PARAMS`、`NP_PARAMS`）。E2E 在初值和两端查每个滑块的 `aria-valuetext`。
   - **每个参数都变一次，守卫两边都钉，两个孪生都钉。** $d$、$b$、头数、桶数、最远距离、$k$、层数和间隔、Llama 4 的两个常数、SSMax 的 $s$、`SWAN-GPT` 的 $a$、档位都在测试里换过值；阈值（$p + 1 = 8192$、T5 的第 16 号桶、距离 128）两边各钉一个点；每个守卫拒绝的一侧钉报错的整句，接受的一侧钉边界上的值能过，Python 和 TS 的同一个守卫报同样的话。
   - **注释说查了的，后面就有断言。** 图下的说明和图注里每一句关于图的形状的话，在所有滑块设定上用 lib 打印出来核对过（例如「同一个桶里的柱子一样高」在 8 个头上逐根对过，「两条线到 4096 重合」逐点相等）。
   - **条件跟着走。** 原文的限定照写（2305.19466 的两个定理是存在性的；2501.00073 只在合成任务上；SSMax 的实验都在 RoPE 模型上；2404.12224 说它仍不如 YaRN）；摘要没说的，页面说没说；标准结果和本页自己的推导不挂到某篇论文上（sinusoidal 的平移矩阵是本页推的，1706.03762 只说了「能线性表示」）。
   - **「记号」写全**，图注里的符号也放 `$…$`；**标签、图注、读数在 1280 和 390 下都放得下。**
   - 滑块的名字写短：「位置 m」「投影」、「方法」「head h」、「位置 m」「温度」。三页的 spec 第一个测试查每个滑块 `boundingBox().width > 100`、名字只占一行；`tests/e2e/slider-track.spec.ts` 也会逐页量到。两档的开关照 13a 的 `RopeScaleExplorer` 的「方法」，是 `min: 0, max: 1` 的滑块，`aria-valuetext` 是档的名字。
   - 命中路径写 `.viz-svg .xx__hit, .viz-svg [data-hl-on] .xx__hit { … }`，点亮时要赢的规则加 `.viz-svg` 前缀，点亮的描边（2.5px 的 `--link-hl`）和填充颜色不同；细线垫 12px 的透明粗线；没有 key 的图例在它不讲的组点亮时变淡、讲的那一组点亮时不变淡（13a 的 D230、D232：`html[data-hl-active]:not(:has(.xx__curves[data-hl-on])) .viz-svg .xx__key { opacity: 0.25; }`）；全站的规则给点亮的组里每个矩形描 2.5px 的 `--link-hl`，三张图里的小格子和细柱子描了就连成一片，所以它们点亮时 `stroke: none`，靠框、填充和别的组变淡显出来（13a 的 D230）；看起来能点、其实没有响应的元素设 `pointer-events: none`。
   - **点亮时的 CSS 在 E2E 里真的用指针点亮、两种主题都查**：描边的颜色和 2.5px、虚线仍是虚线、透明的矩形没有边且 `pointer-events: all`、透明的粗线 12px 且 `pointer-events: stroke`、点亮的读数行有底色而别的行没有、点亮的格子和柱子没有描边、别的组变淡，图例只在它不讲的组点亮时变淡。
   - `@step` 的说明里不写全角冒号；⚠️、💡 的注释紧贴在它解释的那一行上面，守卫放在 `@step` 那一行下面、⚠️ / 💡 注释上面；页面显示的代码用到没显示的辅助函数或常量时，「手撕」那一段写一句它是什么、在哪个文件里。
   - 读数里数和单位之间是不换行的空格（`\u00a0`），单元测试按 `\u00a0` 比对；JS 的 `toFixed` 和 Python 的格式化在正好的中点上舍入方向不同，所以图的读数都离中点远（单元测试逐个查），nope 的位置读数只写分数 $1/(m+1)$。
   - 锚在前面任务写的行上的「原文」，写的是那个任务改完以后的样子（12b 的 D204-1 / C26）；执行时前面的任务被审核改过，先按改过的复核。
10. **每页加了什么（和已有页面的分工）：** attention-basics 讲缩放点积（absolute-position 只链接它，不重推；它 `reviewed: true`，不改）；rope 讲 RoPE 本身（absolute-position 的对比题和 relative-position-bias 的「乘一个旋转」只一句指过去）；rope-interpolation 讲扩展时的温度（relative-position-bias 的追问指过去）；partial-rope 讲只转一部分维度和 NoPE 的 loss 尖峰（nope-interleaved 指过去）；hybrid-architectures 讲线性层和 attention 层的混合（nope-interleaved 指过去，hybrid-architectures 的「位置信息」一条指回来）；flash-attention 讲分块和 online softmax，不讲 ALiBi（relative-position-bias 自己写 FlashAttention v2.4.0 的 `alibi_slopes`，fact-check B 的错误 1）；以后的长上下文模块讲滑动窗口的外推和 attention sink（本计划只在追问里提一句）。absolute-position 讲为什么需要位置、sinusoidal 的平移和可学习的表；relative-position-bias 讲把距离加进注意力的四种办法；nope-interleaved 讲不加位置编码的层和它们的温度。
11. **`related` 和指针（前沿文件 D 节、E4、D216）：** 见 Architecture 和「13b 决定」的指针一条。改到的已有页面都是 `reviewed: false`，`reviewed`、`updated` 都不动。本计划不改 `reviewed: true` 的页面（attention-basics、attention-variants、weight-tying、params-flops 不动）。

### 联动 key

| 页面 | key | 图里 | 代码里 |
|---|---|---|---|
| absolute-position | `pe`、`dot`、`proj` | 热图和第三行读数（平方和）；不投影时的两条曲线、圆点和第一行读数；随机投影时的两条曲线、圆点和第一行读数（`dot`、`proj` 按「投影」的档只有一个在图里） | `sinusoidal`、`pe_cosine`、`projected_cosine` 的 return |
| relative-position-bias | `t5`、`alibi`、`weight`、`slopes` | 当前方法的矩阵和第一行读数（T5 时还有柱子下面的短线）；柱子、虚线和第二行读数；第三行读数 | `t5_bucket`、`alibi_bias`、`causal_weights`、`alibi_slopes` 的 return |
| nope-interleaved | `layers`、`uniform`、`plain`、`llama4` | 顶上一行和第三行读数；柱子和第一行读数；当前档的曲线和第二行读数（`plain`、`llama4` 按「温度」的档只有一个在图里） | `nope_layers`、`uniform_output`、`target_weight`、`llama4_scale` 的 return |

每页的 key 不重复；两页之间可以重复（联动只在一页之内）。

### 核对过的数字

规划时按 2026-12-20 能取到的版本读了原文的相关小节（核对笔记在 `.superpowers/sdd/13b-logs/facts-abs.md`、`facts-relbias.md`、`facts-nope.md`，下载的原文在 `13b-logs/dl-*/`），页面里的数都写了出处（节、式、表、图、版本）。图里的数、「推导」里代入的数和计算题的数由本计划的代码算出，测试逐个核对；「13b 决定」列出最需要再核对的事实。

### 维度表和公式的余量

规划时量的（1280 和 390，亮色和暗色一样；Task 2、4、6 的 Step 12 有命令和预期输出，量的是演练树上最后的样子，4397 端口）：
- 维度表：三页新页都没有（`tables=[]`）。改到的已有页面里有表的只有 partial-rope（7 行 4 列），1280 下 `cw` 760px、自然宽度 663px，余量 97px，和 13a 量的一样；390 下表格在自己的框里横向滚动，页面不滚。
- 公式（「推导」和答案里的 display）：1280 下最小余量 absolute-position 450px、relative-position-bias 475px、nope-interleaved 455px；390 下展开全部答案，最小余量 40px、65px、45px，都不滚动，没有 `\qquad`。relative-position-bias 的 T5 分桶式和 ALiBi 的式子一行放不下，写成 `aligned`（T5 的先写 $b(n)$ 再写 $\rho(n)$，ALiBi 的把 $m\cdot$ 放在第一行；最初的拆法在 390 下只剩 8px 和 10px）。改到的已有页面：rope 445px / 35px、rope-interpolation 481px / 71px、rope-base-length 441px / 31px、partial-rope 461px / 51px（四页和 13a 量的一样），chat-template 593px / 183px，hybrid-architectures 461px / 51px，都是 `cut=0`、`pageOverflow=0`，390 下没有滚动的式子。
- 代码块：1280 下三页的 AnnotatedCode 和答案里的代码块都不横向滚动（`pre-scroll.mjs` 报 `[]`）。absolute-position 有一行、relative-position-bias 有两行报错的守卫宽 725px，离 758px 的框的右边还有 33px（`acwide.mjs` 列出离右边不到 40px 的行）；nope-interleaved 没有这样的行。390 下在自己的框里滚动（D62）。
- 滑块的轨道：十种宽度（390 到 1600px）下三张图的两条轨道最窄都是 220px（1024 下的「位置 m」「head h」），名字都只占一行（23px）。图里的字在 1280 和 390 下都在画板里、互不重叠（AbsPosExplorer 26 个，RelBiasExplorer 17 个，NopeExplorer 27 个）。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/nope-interleaved.spec.ts`。4397 是规划时演练用的端口，本计划的 E2E 命令都写 4397；控制方指定别的端口时（实施者一般是 4399），全文的 4397 一起换。量宽度时起的预览写 4399（实施本计划时由控制方分配给实施者），见下面的「测量工具」。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 确认没有输出。停服务只停自己开的，按自己记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 会自己转到后台，PID 在它打印的那一行里）。别的代理可能同时在 4393–4396、4398 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **shell：** 命令都写 `command grep`、`command find`。macOS 的 `sed -i` 要写成 `sed -i ''`。不带引号的 heredoc 里不要写反引号。zsh 里变量后面紧跟冒号时写成 `"${rev}:path"`，zsh 也不会按空格拆开 `$G` 这样的变量（要拆时写成数组 `"${G[@]}"`，或写成脚本用 bash 跑）。不要用 `git stash`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `command grep`、图的源文件里的缩写、`papers` 的核对、`@step` 里的全角冒号、全角冒号的检查。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 6 到 7 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto`、点击或水合上超时；单独重跑那个 spec 能过的，不算失败。
- **日期：** 新页面的 `updated` 写实施当天的日期（控制方给出，或者 `date +%F`，本地时间）。下面三个新页面的文件里写的 `updated: 2026-12-20` 只是占位，建页面时就换成实施当天。构建拒绝晚于本地当天的日期（D183），不要用 `TZ` 之类的办法绕过。被改的已有页面的 `updated`、`reviewed` 都不动（本计划不整页改写已有页面）。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/13b-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/13b-logs/bak`），不要只放在 `/tmp`。这个目录里已经有规划时演练的日志和快照（`rec/`、`tmpl/`、`bak/`、`bundles/`、`dl-*/`、`*.out`、`*.log`、几个脚本和三份核对笔记 `facts-*.md`），不用管；备份文件的名字是文件名加 `.bak`。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 和 `.superpowers/sdd/13b-logs/slack390.mjs`、`svgfit.mjs`、`sliderw.mjs`、`scripts/acwide.mjs` 在仓库根目录直接 `node …` 运行，不要拷进仓库根目录。`measure.mjs` 加 `SHOTS=0` 不存截图。量的时候开一个 preview：`npx astro preview --port 4399 --host 127.0.0.1`，每条命令都写 `ORIGIN=http://127.0.0.1:4399/`（`13b-logs` 里的几个脚本不写时默认是规划时演练用的 4397，`measure.mjs` 默认 4398，所以一定要写）。量完按 PID 停掉；4399 被别人占着时换一个空端口。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/position-encoding/test_relative_position_bias.py`。`pytest.ini` 的 `addopts` 已经有 `-q`，命令里不要再加 `-q`，变异检查时用 `-q -o addopts=` 换掉它。`pytest.ini` 不用改（见 Architecture）。
  - CI 版本的 venv：`/private/tmp/p8d-t215`，它是指向 `.superpowers/sdd/ci-venv` 的符号链接；不在时用 `ln -sfn "$PWD/.superpowers/sdd/ci-venv" /private/tmp/p8d-t215` 重建，不要改这个 venv。每个任务的完整检查也用它跑一遍 `python -m pytest`；没有就跳过，在报告里说。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/13b-logs/bak/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查和完整检查不要同时跑（AnnotatedCode 在构建时读解法文件），两个变异检查也不要同时跑（它们共用备份）。提交前再清一次 `__pycache__`。
  - 有的变异会让循环停不下来（例如 T5 分桶里找每个桶的第一个距离时把 `<` 改成 `<=`）：库和解法里的这种循环都有上限（距离 128），一个变异跑了 5 分钟还没结束就按 PID 停掉，算「抓得住」以外的问题记下来，不要让它一直跑。
- **import 路径：** `src/lib/**` 和 `src/components/viz/**` 用相对路径（Vitest 没有 `@/` 别名）；MDX 和 `.astro` 用 `@/`；解法和测试按模块名 import（`from relative_position_bias import …`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`，`updated` 写实施当天（见上面的「日期」）。不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`。`reviewed: true` 的页面一页都不改（本计划改的 6 个已有页面 rope、rope-interpolation、rope-base-length、partial-rope、chat-template、hybrid-architectures 都是 `reviewed: false`；attention-basics、attention-variants、weight-tying、params-flops 是 `reviewed: true`，不动）。
  - YAML 的普通标量里不能有「空格 + 冒号 + 空格」，也不能以反引号开头（这样的行整行加单引号）。keyPoints 最多 5 条，单引号里的 `'` 写成 `''`；单引号的标量里不能有英文的单引号。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。
  - 题目 `id` 用 kebab-case、全站唯一，前缀见 Design decision 2。题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 「对比」题题干以「对照本页「图示」一节，」开头；答案里有一条「**在图上看。**」对着图说。
  - 论文的 `year` 用 arXiv 编号的年份，没有 arXiv 号的用 `url` 和发表的年份（博客、代码和文档写读到的那一版的 tag 或日期）。`papers` 按年份排，同一年里 arXiv 条目按 id 排在前面。页面里按 id 引用的论文都进 `papers`，没引用的不进。
  - **2026 年 6 月以后的论文：** 见 Design decision 7。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。连字符连着的名字（`Transformer-XL` 的 `XL`、`SWAN-GPT`）也会被拦下。罗马数字单独写也会被拦下。
  - **写作口径：** 见 Design decision 8。第一次出现的术语写全称；名字放反引号。
  - 措辞（4a 终审）：完整检查里的 `command grep` 查的那几种说法都不要写（同一行里先有「少」后有「倍」也会命中，「多少」也算；「至少」也算；「缩小」也算；「乘以」「单作者」也算，同一行里「省」或「慢」后面有「倍」也算）；倍数写「是它的 x 倍」；乘法写「乘上 x」；「最多」表示 up to；引用别的页面写「「〈页面标题〉」那一页」，引用本页写「本页「〈节名〉」一节」；不写题目 id；不写「下一题」；正文里的数学符号放进 `$…$`，代码标识符放进反引号；一句话里最多一个全角冒号（页面标题里的冒号也算：一句只引一个带冒号的标题，引用它的那一句里不能再有别的全角冒号；`python3 .superpowers/sdd/10c-logs/colons.py <文件>` 检查）；不写给写作者看的话（规划、作者、计划这类词）；颜色的说法两种主题都成立（写主色、警示色、灰色，不写深浅）；百分数和百分点分清。
  - 公式宽度：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行，放不下的拆成两个 `$$` 或用 `aligned`；新页面在 390 上不能有滚动的公式，答案里的显示公式要短。
  - 代码块宽度：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`pre-scroll.mjs` 报 0），注释写短、不要对齐注释，长的一行拆成两行（一行超过约 90 个字符时 AnnotatedCode 在 1280 下就会滚动，`scripts/acwide.mjs` 列出是哪一行）。
  - 本计划没有维度表（Compare）；以后加表时 1280 下余量至少 30px（CI 的字体宽约 1.2%），390 下不横向溢出。
  - MDX 里组件属性不能出现 `>`。正文里 `$…$` 以外不要写 `{`、`}`。`Callout` 的 `type` 只有 `warn`、`ask`、`ok`。
- **代码：**
  - 手撕代码用 `# @step:n 说明`（单独一行，说明里不写全角冒号）、`# @hl:key`、`# @region:main` / `# @endregion` 标记；⚠️ 和 💡 的注释各占一行，放在它解释的那一行代码正上方，守卫放在注释上面。
  - 一个页面里的 `data-hl` key 不重复（见「联动 key」）。
  - 三个解法都只用 NumPy；比较的值都用 float64。三角函数、`exp`、`log` 的结果在不同的 libm 上最后几位可能不同，测试里和它们比较时写 `rtol=0` 和明确的 `atol`，理由写在注释里；逐个相等只用在整数、2 的幂和按同一个式子算出来的两边。
  - 每个守卫两侧都钉：拒绝的一侧钉报错的整句（`match` 写全），接受的一侧钉边界上的值能过；有 TypeScript 孪生的，两边报同样的话（逐字一样）。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`。条形上不写字。`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀见 Design decision 2。
  - 命中路径写成 `.viz-svg .xx__hit, .viz-svg [data-hl-on] .xx__hit { … }`（D166）。点亮时要赢的规则也加 `.viz-svg` 前缀。细的柱子和小格子垫一块透明的矩形、细的线垫一条 12px 的透明粗线接指针；看起来能点、其实没有响应的元素设 `pointer-events: none`。
  - 带 `data-hl` 的 `g` 不要嵌套。SVG 里的文字宽度要实测（`svgfit.mjs`、spec 里的 `expectFiguresFit`）。
  - React 组件里一段文字有变量时用一个模板字符串写成一个文字节点（单元测试查没有注释节点）。
  - 单元测试钉「哪一个是哪一个」（Design decision 9 的第一条）：每个格子、每根柱子、每个刻度、每条虚线和短线、每个图例对、每个读数的 key 和每个滑块的参数（组件导出的 `XX_PARAMS`）；图下的说明里关于形状的每一句在所有设定上用 lib 核对。
  - E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。手机上用 `tap`。Explorable 用 `hydrate()` 等水合以后再操作。点亮时的样式用真的指针（`hover`，手机上 `tap`）点亮以后查，两种主题各查一遍（Design decision 9）。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试（brief 点名的几种都在：sinusoidal 的频率写成 $10000^{2i/d}$ 或 $i/d$、sin 和 cos 两维对调或不交错、平移矩阵的符号或转置；可学习的位置表越界时悄悄截断；ALiBi 的斜率不成等比、公比写错、头数不是 2 的幂时的规则写错、偏置的符号、$|i - j|$ 和 $j - i$；T5 分桶一个距离一个桶和按对数分桶的边界差一、最远距离不截断、单向和双向混了；均匀注意力写成 $1/m$、mask 去掉对角线；温度乘错了一边，或者 $T$ 用了训练长度而不是当前长度；图里每一个格子、每一根柱子、每一行、每个刻度、图例对、读数的 key、滑块的名字、范围、初值和写法的对调，守卫两侧的放宽和收紧，点亮时的线宽、虚线、底色和变淡）。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。原文在文件里恰好出现一次，可能只是一行里的一段；代码块末尾的换行只是排版，不算在原文里。用编辑工具做精确替换，不要凭印象重写整段。「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。本计划开始以前就有的原文对不上时，按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`position-encoding/nope-interleaved/`）。
- **分支与提交：** 在 `plan-13b-position` 分支上工作（控制方在 13a 合并以后从 `main` 建），每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链，并删掉 `node_modules/.astro`；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/abs-position.ts`、`src/components/viz/AbsPosExplorer.tsx`、`tests/unit/abs-position.test.tsx`（新） | sinusoidal 编码、随机投影（固定种子）、余弦曲线、读数和几何，absolute-position 的 Explorable | 1 |
| `src/styles/viz.css`（末尾追加） | `apx__`、`pbx__`、`nox__` 各一节 | 1、3、5 |
| `solutions/position-encoding/absolute_position.py` + `test_absolute_position.py`（新） | sinusoidal、平移矩阵、两种余弦、可学习的位置表和图的读数（NumPy，必做） | 2 |
| `src/content/topics/position-encoding/absolute-position.mdx`、`tests/e2e/absolute-position.spec.ts`（新；Task 4 改 `related` 和 spec 的三处，Task 6 改 `related`、加一句指针、改 spec 的 `related`） | 知识点内容和 E2E | 2 |
| `src/lib/rel-bias.ts`、`src/components/viz/RelBiasExplorer.tsx`、`tests/unit/rel-bias.test.tsx`（新） | ALiBi 的斜率和偏置、T5 的分桶和每个桶的第一个距离、最后一行的权重、读数和几何，relative-position-bias 的 Explorable | 3 |
| `solutions/position-encoding/relative_position_bias.py` + `test_relative_position_bias.py`（新） | ALiBi 的斜率和偏置矩阵、T5 的分桶、Shaw 的截断下标、因果的权重和图的读数（NumPy，必做） | 4 |
| `src/content/topics/position-encoding/relative-position-bias.mdx`、`tests/e2e/relative-position-bias.spec.ts`（新；Task 6 改 `related` 和 spec 的两处） | 知识点内容和 E2E | 4 |
| `src/lib/nope.ts`、`src/components/viz/NopeExplorer.tsx`、`tests/unit/nope.test.tsx`（新） | Llama 4 的层、均匀注意力的输出、Llama 4 的温度、目标的权重曲线、读数和几何，nope-interleaved 的 Explorable | 5 |
| `solutions/position-encoding/nope_interleaved.py` + `test_nope_interleaved.py`（新） | 交错的层、均匀注意力、Llama 4 的温度、SSMax、`SWAN-GPT` 的放大、目标的权重和图的曲线（NumPy，可选） | 6 |
| `src/content/topics/position-encoding/nope-interleaved.mdx`、`tests/e2e/nope-interleaved.spec.ts`（新） | 知识点内容和 E2E | 6 |
| rope 的 MDX（Task 2 改 `related` 和「直觉」的一句，Task 6 改 `rope-relative` 答案里的一句） | 指向 absolute-position、nope-interleaved（rope 的 spec 只查「相关」里有哪几页，不用改） | 2、6 |
| chat-template 的 MDX（Task 2 加一句） | 指向 absolute-position（`related` 不改） | 2 |
| rope-interpolation 的 MDX 和 spec（Task 4） | 一句指针和 `related` | 4 |
| rope-base-length、partial-rope 的 MDX 和 spec（Task 6）；partial-rope 的 spec（Task 2 改成只查自己排在 rope-base-length 后面、不再查首页卡片） | `related`，模块顺序的断言 | 2、6 |
| hybrid-architectures 的 MDX（Task 6 加一句） | 指向 nope-interleaved（`related` 不改） | 6 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–6 |

## 预期的数字

**基线（明确的假设）：** `e8a091c`（13a 的计划在核对和审核以前重放出来的树）上的完整检查，规划时在副本上量的：typecheck 0，Vitest 139 个文件 / 1299 个测试，pytest 两个 Python 都是 1159，124 页，E2E 1700 passed + 12 skipped，题库 574（概念 181、对比 106、计算 95、开放 111、手撕 81），首页「位置编码」「4 个知识点 · 23 题」、「手撕代码」「100 个知识点 · 86 题」、「预训练」「11 个知识点 · 60 题」、「SFT 与 PEFT」「10 个知识点 · 55 题」。这和 13a 的计划写的 Task 6 以后的数字一样。

> 13a 的核对和审核会在合并以前改它的测试，`main` 上的数可能和这里不同。开始前先跑一次完整检查，记下实际的基线；下表每一格按同样的差值平移，**增量**（最后一列）不变。规划结束时 `plan-13a-rope` 在 `e5ef4b5`（13a 的 Task 6 审核以后），它的提交说明写的是 Vitest 139 / 1315、pytest 1159、124 页、E2E 1700 + 12，只有 Vitest 多 16 个测试；那样的话下表的 Vitest 测试数每格加 16（Task 6 以后 142 / 1371），别的不变。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前 | 139 / 1299 | 1159 | 124 | 1700 / 12 | 574 | — |
| Task 1 | 140 / 1319 | 1159 | 124 | 1700 / 12 | 574 | `abs-position.test.tsx` 20 个（+1 / +20） |
| Task 2 | 140 / 1319 | 1171 | 125 | 1714 / 12 | 579 | `test_absolute_position.py` 12 个；`absolute-position.spec.ts` 6 个 × 2 个项目 + samples 2 个；知识点 1 页；题 +5 |
| Task 3 | 141 / 1338 | 1171 | 125 | 1714 / 12 | 579 | `rel-bias.test.tsx` 19 个（+1 / +19） |
| Task 4 | 141 / 1338 | 1182 | 126 | 1728 / 12 | 585 | `test_relative_position_bias.py` 11 个；`relative-position-bias.spec.ts` 6 个 × 2 个项目 + samples 2 个；知识点 1 页；题 +6 |
| Task 5 | 142 / 1355 | 1182 | 126 | 1728 / 12 | 585 | `nope.test.tsx` 17 个（+1 / +17） |
| Task 6 | 142 / 1355 | 1189 | 127 | 1742 / 12 | 591 | `test_nope_interleaved.py` 7 个；`nope-interleaved.spec.ts` 6 个 × 2 个项目 + samples 2 个；知识点 1 页；题 +6 |

从开始前到 Task 6 一共：Vitest +3 个文件 / +56 个测试，pytest +30，页面 +3，E2E +42 passed，题库 +17。

**站点级的数字：**
- 题库：Task 2 后 579 道（概念 183、对比 107、计算 96、开放 111、手撕 82），Task 4 后 585 道（概念 185、对比 108、计算 97、开放 112、手撕 83），Task 6 后 591 道（概念 187、对比 109、计算 99、开放 113、手撕 83）。13b 加了 17 道：absolute-position 5（概念 2，对比、计算、手撕各 1）、relative-position-bias 6（概念 2，对比、计算、开放、手撕各 1）、nope-interleaved 6（概念 2、计算 2，对比、开放各 1）。
- 首页卡片：「位置编码」从「4 个知识点 · 23 题」到 Task 2 后「5 · 28」、Task 4 后「6 · 34」、Task 6 后「7 个知识点 · 40 题」；「手撕代码」从「100 个知识点 · 86 题」到 Task 2 后「101 · 87」、Task 4 后「102 · 88」、Task 6 后「103 个知识点 · 88 题」（nope-interleaved 有「手撕」一节、没有手撕题）；其他模块不变（「预训练」仍是「11 个知识点 · 60 题」，「SFT 与 PEFT」仍是「10 个知识点 · 55 题」）。
- 模块页 `/position-encoding/`：Task 6 后 7 张卡片，按 order 排：absolute-position「5 道面试题 · 含手撕」，relative-position-bias「6 道面试题 · 含手撕」，rope「7 道面试题 · 含手撕」，rope-interpolation「6 道面试题 · 含手撕」，rope-base-length「5 道面试题 · 含手撕」，partial-rope「5 道面试题 · 含手撕」，nope-interleaved「6 道面试题 · 含手撕」。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出（`home.spec.ts`、`module.spec.ts`、`smoke.spec.ts`、`samples.spec.ts` 都不用手改）；每个页面任务的完整检查用 `command grep` 核对一次题数。**写死模块的顺序和首页「位置编码」卡片的只有一个 spec，跟着最后加的那一页走：** 13a 以后是 `partial-rope.spec.ts`；Task 2 把它换到 `absolute-position.spec.ts`（partial-rope 的 spec 只查自己在 rope-base-length 后面），Task 4 换到 `relative-position-bias.spec.ts`（absolute-position 的 spec 只查自己排第一），Task 6 换到 `nope-interleaved.spec.ts`（relative-position-bias 的 spec 只查自己排第二；nope-interleaved 的 spec 钉 7 个 id 的顺序、自己那张卡片的「6 道面试题 · 含手撕」和首页的「7 个知识点 · 40 题」）。

---

## Tasks

### Task 1: absolute-position 的 Explorable（`AbsPosExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/abs-position.ts`、`src/components/viz/AbsPosExplorer.tsx`、`tests/unit/abs-position.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `apx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`、`Board`、全站的联动高亮（和 13a 的 `RopeScaleExplorer` 一样的用法）。不调用 `src/lib/rope.ts`（sinusoidal 的频率和 RoPE 的频率是同一个式子，但本页的库自己算，守卫的话也是自己的）。
- Produces：
  - `src/lib/abs-position.ts`：设定 `AP_D`（32）、`AP_BASE`（10000）、`AP_ROWS`（32 个位置）、`AP_DELTAS`（64 个偏移）、`AP_SEED`（2）、`AP_EPS`（0.2）；开关 `AP_PROJ_NAMES`（`不投影`、`随机投影`）、`AP_KEYS`（`dot`、`proj`）、`AP_PROJ_INIT`（0）、`AP_M_INIT`（8）；`apOmega(i, d, base)`（$\omega_i = b^{-2i/d}$）、`apPE(m, d, base)`（偶数维 sin、奇数维 cos，交错）、`apCosine(a, b)`、`apProjections(d, seed, eps)`（$W = I + \varepsilon(2u - 1)$，$u$ 来自 mulberry32，先填 $W_Q$ 再填 $W_K$，按行）、`apCurve(proj, m)`（$\Delta = 0$ 到 63 的余弦）、`apReadouts(proj, m)`（`name`、`key`、`m`、`c0`、`top`、`gap`、`sq`）；几何 `APX`、`apxCol`、`apxRow`、`apxX`、`apxY`、`apxFill`。坏的参数抛整句（$d$ 不是正偶数、base 不大于 1、对的下标越界、位置不是非负整数、两个向量长度不同或为空、零向量的余弦、扰动不是非负的有限数、开关不是 0 或 1、位置、维、偏移越界、余弦不在 $[0, 1]$、值不在 $[-1, 1]$）。
  - `src/components/viz/AbsPosExplorer.tsx`：命名导出 `PosPlot({ proj, m })`、默认导出 `AbsPosExplorer`（页面里用 `client:visible`），两个滑块的参数导出成 `AP_PARAMS`（单元测试逐个核对名字、范围、初值和每一档的写法）。滑块的 key 是 `m`、`p`，名字是「位置 m」「投影」。
  - 联动 key：`pe`（热图和第三行读数）、`dot`（不投影时的曲线和第一行读数）、`proj`（随机投影时的曲线和第一行读数）；`dot`、`proj` 按「投影」的档只有一个在图里。Task 2 的解法给这三个 key 各挂一行代码。
  - 类名（Task 2 的 E2E 用）：`apx`（`data-proj`、`data-m`）、`apx__heat`、`apx__hit`、`apx__cell`、`apx__frame`、`apx__row`、`apx__mlabel`、`apx__ytick`、`apx__tick`、`apx__rowname`、`apx__grid`、`apx__curves`、`apx__hitline`、`apx__line`、`apx__line--ref`、`apx__top`、`apx__key`、`apx__swatch`、`apx__name`、`apx__read`、`apx__row-read`、`apx__note`，读数的 `b[data-v]`（`c0`、`top`、`gap`、`sq`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/abs-position.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import AbsPosExplorer, { AP_PARAMS, PosPlot } from '../../src/components/viz/AbsPosExplorer';
import {
  AP_BASE,
  AP_D,
  AP_DELTAS,
  AP_EPS,
  AP_KEYS,
  AP_M_INIT,
  AP_PROJ_INIT,
  AP_PROJ_NAMES,
  AP_ROWS,
  AP_SEED,
  APX,
  apCosine,
  apCurve,
  apOmega,
  apPE,
  apProjections,
  apReadouts,
  apxCol,
  apxFill,
  apxRow,
  apxX,
  apxY,
} from '../../src/lib/abs-position';
import { mulberry32 } from '../../src/lib/mulberry32';

const render = (p: number, m: number) => renderToStaticMarkup(<PosPlot proj={p} m={m} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, k) => a + k);
const cells = (html: string) => [...html.matchAll(/<rect class="apx__cell" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)" fill-opacity="([\d.]+)"/g)];
const lines = (html: string) => [...html.matchAll(/<polyline class="(apx__[^"]*)" points="([^"]*)"/g)].map((m) => [m[1], m[2]]);
const points = (c: number[]) => c.map((x, k) => `${apxX(k)},${apxY(x)}`).join(' ');
const NB = '\u00a0';
// 随机投影时，m = 0 到 31 各自的读数：Δ = 0 处的余弦、实线最高点的 Δ、和 m = 0 的曲线最多差多少
const C0 = '0.691,0.710,0.688,0.620,0.577,0.625,0.705,0.759,0.764,0.721,0.693,0.699,0.683,0.652,0.657,0.678,0.682,0.697,0.726,0.742,0.758,0.761,0.736,0.706,0.685,0.674,0.690,0.715,0.707,0.691,0.722,0.760'.split(',');
const TOP = [0, 0, 0, 0, 1, 1, 0, 0, 12, 11, 0, 0, 6, 5, 3, 2, 1, 1, 0, 0, 0, 0, 0, 0, 6, 5, 4, 0, 2, 1, 1, 0];
const GAP = '0.000,0.141,0.227,0.227,0.310,0.312,0.212,0.257,0.329,0.313,0.264,0.209,0.197,0.297,0.326,0.251,0.206,0.217,0.186,0.171,0.213,0.263,0.267,0.220,0.175,0.175,0.216,0.248,0.230,0.200,0.167,0.128'.split(',');

describe('the sinusoidal encoding', () => {
  it('the setting: d = 32, b = 10⁴, 32 rows, 64 offsets, seed 2, ε = 0.2, the switch’s two states and keys', () => {
    expect([AP_D, AP_BASE, AP_ROWS, AP_DELTAS, AP_SEED, AP_EPS]).toEqual([32, 10000, 32, 64, 2, 0.2]);
    expect(AP_PROJ_NAMES).toEqual(['不投影', '随机投影']);
    expect(AP_KEYS).toEqual(['dot', 'proj']);
    expect([AP_PROJ_INIT, AP_M_INIT]).toEqual([0, 8]);
  });

  it('ωᵢ = b^(−2i/d): 1 on pair 0, falling by b^(−2/d) a pair, so the last pair of d = 32 is 10⁴^(−30/32)', () => {
    expect(apOmega(0, 32, 1e4)).toBe(1);
    expect(apOmega(15, 32, 1e4)).toBeCloseTo(10 ** -3.75, 15);
    for (let i = 1; i < 16; i++) expect(apOmega(i, 32, 1e4) / apOmega(i - 1, 32, 1e4)).toBeCloseTo(10 ** -0.25, 14);
    // b 和 d 换一次：d = 4、b = 100 时第 1 对是 100^(−1/2) = 0.1
    expect(apOmega(1, 4, 100)).toBeCloseTo(0.1, 15);
    // 守卫的两侧：第 15 对、d = 2、b 比 1 大一点能过；第 16 对、-1、1.5、奇数的 d、b = 1 报错
    expect(apOmega(0, 2, 1.0001)).toBe(1);
    for (const bad of [16, -1, 1.5]) expect(() => apOmega(bad, 32, 1e4)).toThrow(`pair index must be in [0, 15], got ${bad}`);
    expect(() => apOmega(0, 3, 1e4)).toThrow('d must be a positive even integer, got 3');
    expect(() => apOmega(0, 0, 1e4)).toThrow('d must be a positive even integer, got 0');
    expect(() => apOmega(0, 32, 1)).toThrow('the base b must be greater than 1, got 1');
  });

  it('dimension 2i is sin(m ωᵢ) and dimension 2i + 1 is cos(m ωᵢ)', () => {
    expect(apPE(0, 32, 1e4)).toEqual(Array.from({ length: 32 }, (_, j) => (j % 2 ? 1 : 0)));
    const p = apPE(3, 4, 100);
    // atol 1e-15：同一个 libm 算的 sin、cos，留末位的余地
    [Math.sin(3), Math.cos(3), Math.sin(0.3), Math.cos(0.3)].forEach((x, j) => expect(Math.abs(p[j] - x)).toBeLessThan(1e-15));
    const q = apPE(7, 32, 1e4);
    for (let i = 0; i < 16; i++) {
      expect(q[2 * i]).toBe(Math.sin(7 * apOmega(i, 32, 1e4)));
      expect(q[2 * i + 1]).toBe(Math.cos(7 * apOmega(i, 32, 1e4)));
    }
    // 守卫的两侧：位置 0 能过（上面），-1 和 1.5 报错
    expect(() => apPE(-1, 32, 1e4)).toThrow('the position must be a non-negative integer, got -1');
    expect(() => apPE(1.5, 32, 1e4)).toThrow('the position must be a non-negative integer, got 1.5');
    expect(() => apPE(0, 5, 1e4)).toThrow('d must be a positive even integer, got 5');
    expect(() => apPE(0, 32, 0.5)).toThrow('the base b must be greater than 1, got 0.5');
  });

  it('PE_m · PE_n = Σ cos((m − n) ωᵢ), so it depends only on m − n; every row’s squares sum to d/2', () => {
    for (const [m, n] of [[0, 5], [10, 15], [31, 36], [7, 7], [40, 3]]) {
      const dot = apPE(m, 32, 1e4).reduce((s, x, j) => s + x * apPE(n, 32, 1e4)[j], 0);
      const sum = range(0, 15).reduce((s, i) => s + Math.cos((m - n) * apOmega(i, 32, 1e4)), 0);
      // atol 1e-12：cos(a)cos(b) + sin(a)sin(b) 和 cos(a − b) 在末几位上不同
      expect(Math.abs(dot - sum)).toBeLessThan(1e-12);
    }
    for (const m of [0, 1, 31, 1000]) expect(Math.abs(apPE(m, 32, 1e4).reduce((s, x) => s + x * x, 0) - 16)).toBeLessThan(1e-12);
  });

  it('the cosine, with its guards', () => {
    expect(apCosine([1, 0], [0, 2])).toBe(0);
    expect(apCosine([3, 4], [6, 8])).toBe(1);
    expect(apCosine([1, 1], [-1, -1])).toBe(-1);
    expect(apCosine([1, 2, 2], [2, 1, 2])).toBeCloseTo(8 / 9, 15);
    expect(() => apCosine([1, 2], [1, 2, 3])).toThrow('two vectors of the same positive length, got 2 and 3');
    expect(() => apCosine([], [])).toThrow('two vectors of the same positive length, got 0 and 0');
    expect(() => apCosine([0, 0], [1, 2])).toThrow('the cosine of a zero vector is undefined');
    expect(() => apCosine([1, 2], [0, 0])).toThrow('the cosine of a zero vector is undefined');
  });
});

describe('the random projection and the curve', () => {
  it('W = I + ε(2u − 1), u drawn from mulberry32(seed): W_Q first, then W_K, both by rows', () => {
    const r = mulberry32(2);
    const u = Array.from({ length: 2 * 32 * 32 }, () => r());
    const { wq, wk } = apProjections(32, 2, 0.2);
    expect([wq.length, wq[0].length, wk.length, wk[31].length]).toEqual([32, 32, 32, 32]);
    expect(wq[0][0]).toBe(1 + 0.2 * (2 * u[0] - 1));
    expect(wq[0][1]).toBe(0.2 * (2 * u[1] - 1));
    expect(wq[1][0]).toBe(0.2 * (2 * u[32] - 1));
    expect(wq[31][31]).toBe(1 + 0.2 * (2 * u[1023] - 1));
    expect(wk[0][0]).toBe(1 + 0.2 * (2 * u[1024] - 1));
    expect(wk[2][5]).toBe(0.2 * (2 * u[1024 + 69] - 1));
    // ε = 0 是单位阵；种子和 d 换一次
    const id = apProjections(4, 7, 0);
    expect(id.wq).toEqual([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]);
    expect(id.wk).toEqual(id.wq);
    expect(apProjections(2, 3, 1).wq[0][0]).toBe(2 * mulberry32(3)());
    expect(() => apProjections(32, 2, -0.1)).toThrow('the perturbation size must be a non-negative finite number, got -0.1');
    expect(() => apProjections(32, 2, NaN)).toThrow('the perturbation size must be a non-negative finite number, got NaN');
    expect(() => apProjections(3, 2, 0.2)).toThrow('d must be a positive even integer, got 3');
  });

  it('without the projection the curve is the average of cos(Δ ωᵢ) over the 16 pairs, the same at every m', () => {
    const want = range(0, 63).map((dl) => range(0, 15).reduce((s, i) => s + Math.cos(dl * apOmega(i, 32, 1e4)), 0) / 16);
    for (const m of range(0, 31)) {
      const c = apCurve(0, m);
      expect(c.length).toBe(64);
      // atol 1e-12：和上面一样，两种算法在末几位上不同
      c.forEach((x, dl) => expect(Math.abs(x - want[dl])).toBeLessThan(1e-12));
    }
    expect(want[0]).toBe(1);
    expect(Math.min(...want)).toBeGreaterThan(0.33);
  });

  it('with it, q = W_Q PE_m and k = W_K PE_{m+Δ}, and the curve moves with m', () => {
    const { wq, wk } = apProjections(32, 2, 0.2);
    const mv = (w: number[][], x: number[]) => w.map((row) => row.reduce((s, a, j) => s + a * x[j], 0));
    for (const [m, dl] of [[0, 0], [8, 12], [31, 63], [5, 1]]) {
      const want = apCosine(mv(wq, apPE(m, 32, 1e4)), mv(wk, apPE(m + dl, 32, 1e4)));
      expect(apCurve(1, m)[dl]).toBe(want);
    }
    // W_Q 和 W_K 对调的话，m = 8、Δ = 12 处的余弦不一样
    expect(Math.abs(apCosine(mv(wk, apPE(8, 32, 1e4)), mv(wq, apPE(20, 32, 1e4))) - apCurve(1, 8)[12])).toBeGreaterThan(0.01);
    // 守卫的两侧：开关 0、1 和位置 0、31 能过，别的报错
    expect(apCurve(1, 31).length).toBe(64);
    for (const bad of [2, -1, 0.5]) expect(() => apCurve(bad, 0)).toThrow(`the projection switch is 0 or 1, got ${bad}`);
    for (const bad of [32, -1, 2.5]) expect(() => apCurve(0, bad)).toThrow(`position ${bad} out of range`);
  });
});

describe('the readouts', () => {
  it('at every m with either switch state', () => {
    const off = range(0, 31).map((m) => apReadouts(0, m));
    const on = range(0, 31).map((m) => apReadouts(1, m));
    expect(off.map((r) => [r.c0, r.top, r.gap, r.sq])).toEqual(Array(32).fill(['1.000', 0, '0.000', '16.000']));
    expect(on.map((r) => r.c0)).toEqual(C0);
    expect(on.map((r) => r.top)).toEqual(TOP);
    expect(on.map((r) => r.gap)).toEqual(GAP);
    expect(on.map((r) => r.sq)).toEqual(Array(32).fill('16.000'));
    expect([off[3].name, off[3].key, on[3].name, on[3].key, on[3].m]).toEqual(['不投影', 'dot', '随机投影', 'proj', 3]);
  });

  it('no readout near a rounding midpoint and no near-tie for the top', () => {
    let worst = 1;
    let margin = Infinity;
    for (const p of [0, 1])
      for (const m of range(0, 31)) {
        const c = apCurve(p, m);
        const ref = apCurve(p, 0);
        const gap = Math.max(...c.map((x, k) => Math.abs(x - ref[k])));
        for (const x of p ? [c[0], gap] : []) worst = Math.min(worst, Math.abs(((x * 1000) % 1) - 0.5));
        const sorted = [...c].sort((a, b) => b - a);
        margin = Math.min(margin, sorted[0] - sorted[1]);
      }
    // 最近的一个离中点 0.03 个末位（第三位小数）；最高点比第二高的高出 9 × 10⁻⁵ 以上，比各种 libm 的末位差别大得多
    expect(worst).toBeGreaterThan(0.03);
    expect(margin).toBeGreaterThan(5e-5);
  });
});

describe('PosPlot', () => {
  it('1024 cells, row m at y = 22 + 3m and dimension j at x = 50 + 10j, each filled (value + 1)/2', () => {
    const cs = cells(render(0, 8));
    expect(cs.length).toBe(1024);
    cs.forEach((c, k) => {
      const r = Math.floor(k / 32);
      const j = k % 32;
      expect([Number(c[1]), Number(c[2]), Number(c[3]), Number(c[4]), Number(c[5])]).toEqual([apxCol(j), apxRow(r), 10, 3, apxFill(apPE(r, 32, 1e4)[j])]);
    });
    // 第 0 行：sin 0 = 0 填一半，cos 0 = 1 填满；第 1 行第 0 维是 sin 1
    expect(cs.slice(0, 4).map((c) => Number(c[5]))).toEqual([0.5, 1, 0.5, 1]);
    expect(Number(cs[32][5])).toBe(Number(((Math.sin(1) + 1) / 2).toFixed(3)));
    // 热图不随滑块变
    expect(cells(render(1, 31)).map((c) => c[0])).toEqual(cs.map((c) => c[0]));
  });

  it('the note’s two sentences on the columns: the left ones change fast, the right eight hardly change over the 32 rows', () => {
    const col = (j: number) => range(0, 31).map((r) => apxFill(apPE(r, 32, 1e4)[j]));
    const spread = (xs: number[]) => Math.max(...xs) - Math.min(...xs);
    expect(spread(col(0))).toBeGreaterThan(0.99);
    expect(spread(col(1))).toBeGreaterThan(0.99);
    for (const j of range(24, 31)) expect(spread(col(j))).toBeLessThan(0.02);
  });

  it('the frame around row m, its label and the heatmap’s ticks', () => {
    const html = render(0, 8);
    expect(html).toContain('<rect class="apx__row" x="49" y="45.5" width="322" height="4"></rect><text class="apx__mlabel" x="374" y="50.5">m</text>');
    expect(render(0, 31)).toContain('<rect class="apx__row" x="49" y="114.5" width="322" height="4"></rect><text class="apx__mlabel" x="374" y="119.5">m</text>');
    expect(render(1, 0)).toContain('<rect class="apx__row" x="49" y="21.5" width="322" height="4"></rect>');
    expect(html).toContain('<rect class="apx__hit" x="50" y="22" width="320" height="96"></rect>');
    expect(html).toContain('<rect class="apx__frame" x="50" y="22" width="320" height="96"></rect></g>');
    const yt = [...html.matchAll(/class="apx__ytick" x="46" y="([\d.]+)" text-anchor="end">([^<]*)</g)].map((m) => [m[2], Number(m[1])]);
    expect(yt).toEqual([
      ['0', 26.5],
      ['8', 50.5],
      ['16', 74.5],
      ['24', 98.5],
      ['31', 119.5],
      ['1', 149],
      ['0.5', 184],
      ['0', 219],
    ]);
    const ticks = [...html.matchAll(/class="apx__tick" x="([\d.]+)" y="(\d+)" text-anchor="middle">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])]);
    expect(ticks).toEqual([
      ...[0, 8, 16, 24, 31].map((j) => [String(j), apxCol(j) + 5, 18]),
      ...[0, 16, 32, 48, 63].map((k) => [String(k), apxX(k), 230]),
    ]);
    expect([...html.matchAll(/class="apx__rowname" x="(\d+)" y="(\d+)">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['位置', 4, 72],
      ['维度', 4, 18],
      ['余弦', 4, 184],
      ['Δ', 373, 230],
    ]);
    expect(count(html, /class="apx__grid"/g)).toBe(3);
    expect(html).toContain('<line class="apx__grid" x1="50" y1="146" x2="365" y2="146"></line>');
    expect(html).toContain('<line class="apx__grid" x1="50" y1="216" x2="365" y2="216"></line>');
  });

  it('the solid line is the current m and the dashed one m = 0, each with a hit line under it; the dot sits on the solid line’s top', () => {
    for (const [p, m] of [[0, 8], [1, 8], [1, 0], [1, 31], [0, 31]]) {
      const html = render(p, m);
      const cur = apCurve(p, m);
      const ref = apCurve(p, 0);
      expect(lines(html)).toEqual([
        ['apx__hitline', points(ref)],
        ['apx__hitline', points(cur)],
        ['apx__line apx__line--ref', points(ref)],
        ['apx__line', points(cur)],
      ]);
      const top = apReadouts(p, m).top;
      expect(html).toContain(`<circle class="apx__top" cx="${apxX(top)}" cy="${apxY(cur[top])}" r="2.5"></circle></g>`);
      expect(html).toContain(`<g class="apx__curves" data-hl="${AP_KEYS[p]}">`);
      expect(html).toContain(`data-proj="${p}" data-m="${m}"`);
    }
    // 不投影时两条线重合；随机投影时 m = 8 的实线从 Δ = 0 起就和虚线分开，最高点在 Δ = 12
    expect(points(apCurve(0, 8))).toBe(points(apCurve(0, 0)));
    expect(points(apCurve(0, 8)).startsWith('50,146 ')).toBe(true);
    const on = render(1, 8);
    expect(on).toContain('<polyline class="apx__line" points="50,162.51 55,166.72 ');
    expect(on).toContain('<polyline class="apx__line apx__line--ref" points="50,167.61 55,172.66 ');
    expect(on).toContain('<circle class="apx__top" cx="110" cy="161.82" r="2.5"></circle>');
  });

  it('the note’s sentences on the switch hold at every m: off, the lines coincide; on, they part for m ≠ 0 and the cosine at Δ = 0 is below 1', () => {
    for (const m of range(0, 31)) {
      expect(points(apCurve(0, m))).toBe(points(apCurve(0, 0)));
      if (m > 0) {
        expect(points(apCurve(1, m))).not.toBe(points(apCurve(1, 0)));
        expect(Number(apReadouts(1, m).gap)).toBeGreaterThan(0.1);
      }
      expect(apCurve(1, m)[0]).toBeLessThan(0.77);
    }
  });

  it('the keys: pe on the heatmap and its readout, dot or proj on the curves and the first readout, none on the second; the legend pairs', () => {
    for (const p of [0, 1]) {
      const html = render(p, 8);
      expect(count(html, /data-hl="pe"/g)).toBe(2);
      expect(count(html, new RegExp(`data-hl="${AP_KEYS[p]}"`, 'g'))).toBe(2);
      expect(count(html, new RegExp(`data-hl="${AP_KEYS[1 - p]}"`, 'g'))).toBe(0);
      expect(count(html, /class="apx__hit"/g)).toBe(1);
    }
    const html = render(0, 8);
    expect(html).toContain('<line class="apx__swatch apx__line" x1="4" y1="245" x2="16" y2="245"></line><text class="apx__name" x="20" y="248">位置 m 的曲线</text>');
    expect(html).toContain('<line class="apx__swatch apx__line apx__line--ref" x1="110" y1="245" x2="122" y2="245"></line><text class="apx__name" x="126" y="248">m = 0 的曲线</text>');
    expect(html).toContain('<circle class="apx__swatch apx__top" cx="214" cy="245" r="2.5"></circle><text class="apx__name" x="220" y="248">实线的最高点</text>');
  });

  it('the readout rows carry their keys and the numbers', () => {
    const off = render(0, 8);
    expect(['c0', 'top', 'gap', 'sq'].map((k) => v(off, k))).toEqual(['1.000', `Δ${NB}=${NB}0`, '0.000', '16.000']);
    expect(off).toContain(`<p class="apx__row-read" data-hl="dot">不投影：Δ = 0（同一个位置）的余弦 <b data-v="c0">1.000</b>，实线最高点在 <b data-v="top">Δ${NB}=${NB}0</b></p>`);
    expect(off).toContain('<p class="apx__row-read">和 m = 0 的曲线（虚线）最多相差 <b data-v="gap">0.000</b></p>');
    expect(off).toContain('<p class="apx__row-read" data-hl="pe">框出的第 8 行：32 个数的平方和 <b data-v="sq">16.000</b>（每一对 sin² + cos² = 1）</p>');
    const on = render(1, 8);
    expect(['c0', 'top', 'gap', 'sq'].map((k) => v(on, k))).toEqual(['0.764', `Δ${NB}=${NB}12`, '0.329', '16.000']);
    expect(on).toContain('<p class="apx__row-read" data-hl="proj">随机投影：Δ = 0（同一个位置）的余弦 ');
    expect(['c0', 'top', 'gap'].map((k) => v(render(1, 31), k))).toEqual(['0.760', `Δ${NB}=${NB}0`, '0.128']);
    expect(render(1, 3)).toContain('框出的第 3 行：');
    expect(on).toContain('aria-label="随机投影、m = 8：Δ = 0 处的余弦 0.764，曲线最高点在 Δ = 12，和 m = 0 的曲线最多相差 0.329"');
  });

  it('the geometry: the heatmap from (50, 22), the curve from 1 at y = 146 to 0 at y = 216, everything inside the board', () => {
    expect([apxCol(0), apxCol(31), apxRow(0), apxRow(31)]).toEqual([50, 360, 22, 115]);
    expect([apxX(0), apxX(63), apxY(1), apxY(0.5), apxY(0)]).toEqual([50, 365, 146, 181, 216]);
    expect(apxY(1 + 1e-12)).toBe(146);
    expect([apxFill(-1), apxFill(0), apxFill(1), apxFill(0.2345)]).toEqual([0, 0.5, 1, 0.617]);
    // 热图的底边在曲线的顶上，隔开一行字；刻度、图例都在画板里
    expect(apxRow(31) + APX.RH + 14).toBeLessThan(APX.CY);
    expect(APX.TICK_Y - 9).toBeGreaterThan(apxY(0) + 3);
    expect(APX.LEGEND_Y - APX.TICK_Y).toBeGreaterThanOrEqual(13);
    expect(APX.LEGEND_Y + 3).toBeLessThan(APX.H);
    expect(apxCol(31) + APX.CW + 4 + 20).toBeLessThan(APX.W);
    // 守卫的两侧
    for (const bad of [-1, 32, 0.5]) expect(() => apxCol(bad)).toThrow(`dimension ${bad} out of range`);
    for (const bad of [-1, 32]) expect(() => apxRow(bad)).toThrow(`position ${bad} out of range`);
    for (const bad of [-1, 64, 1.5]) expect(() => apxX(bad)).toThrow(`offset ${bad} out of range`);
    expect(() => apxY(-0.01)).toThrow('a cosine in [0, 1], got -0.01');
    expect(() => apxY(1.01)).toThrow('a cosine in [0, 1], got 1.01');
    expect(() => apxFill(1.5)).toThrow('a value in [-1, 1], got 1.5');
    expect(() => apxFill(-1.5)).toThrow('a value in [-1, 1], got -1.5');
  });

  it('the explorer starts at m = 8 without the projection, with the two slider labels', () => {
    const html = renderToStaticMarkup(<AbsPosExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="sinusoidal 位置编码和两个位置的余弦：拖动位置 m、打开或关上随机投影，看热图里框出的那一行、余弦随偏移 Δ 的曲线和读数">');
    expect(html).toContain('<p class="apx__note">设定：嵌入 d = 32 维（16 对），base b = 10⁴。上面的热图是位置 0 到 31 的 sinusoidal 编码，一行一个位置、一列一维：第 2i 维是 sin(m·ωᵢ)，第 2i + 1 维是 cos(m·ωᵢ)，ωᵢ = b^(−2i/d)。每格的填色比例是 (值 + 1)/2，−1 不填、+1 填满；左边几列随位置变得快，右边几列在这 32 个位置里几乎不变。下面是 q 和 k 的余弦随偏移 Δ（0 到 63）的曲线，q 取自位置 m、k 取自位置 m + Δ，实线是当前的 m，虚线是 m = 0。「不投影」时 q、k 就是两个位置的编码，余弦等于 cos(Δ·ωᵢ) 对 16 对的平均，只看 Δ，拖动 m 时实线一直和虚线重合。「随机投影」时 q、k 各乘上 W_Q、W_K，这两个矩阵是单位阵加上 0.2 乘上 [−1, 1) 里的随机数（固定种子，示意，不是训练出来的矩阵）：m 不是 0 时实线离开虚线，Δ = 0 处的余弦也不到 1。热图和不投影的曲线按这个设定精确算出，随机投影的曲线只是示意。</p>');
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['位置 m', '投影']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['8', '不投影']);
    expect(html).toContain('data-proj="0" data-m="8"');
    expect(v(html, 'gap')).toBe('0.000');
    expect(html).toContain('「不投影」时 q、k 就是两个位置的编码，余弦等于 cos(Δ·ωᵢ) 对 16 对的平均，只看 Δ，拖动 m 时实线一直和虚线重合。');
    expect(html).toContain('（固定种子，示意，不是训练出来的矩阵）');
    expect(html).toContain('热图和不投影的曲线按这个设定精确算出，随机投影的曲线只是示意。');
    expect(html).not.toContain('<!--');
  });

  it('AP_PARAMS: the position slider runs 0 to 31 and the switch has two states, with every step’s format', () => {
    expect(AP_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(AP_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([['m', '位置 m', 0, 31, 8], ['p', '投影', 0, 1, 0]]);
    expect(range(0, 31).map((i) => AP_PARAMS[0].format(i))).toEqual(range(0, 31).map(String));
    expect([0, 1].map((i) => AP_PARAMS[1].format(i))).toEqual(['不投影', '随机投影']);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/abs-position.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/AbsPosExplorer`（文件还不存在）。

- [ ] **Step 3: 编码、投影、曲线和几何**

新建 `src/lib/abs-position.ts`：

```ts
import { mulberry32 } from './mulberry32';

/** absolute-position 的图的设定：嵌入 d = 32 维（16 对），base b = 10⁴；热图画位置 0 到 31，曲线画偏移 Δ = 0 到 63 */
export const AP_D = 32;
export const AP_BASE = 10000;
export const AP_ROWS = 32;
export const AP_DELTAS = 64;
/** 「随机投影」的 W_Q、W_K：单位阵加上 ε 乘上 [−1, 1) 里的随机数，随机数来自固定种子的 mulberry32（先 W_Q 后 W_K，都按行） */
export const AP_SEED = 2;
export const AP_EPS = 0.2;
/** 「投影」开关的两档、它们的联动 key，和「位置 m」滑块的初值 */
export const AP_PROJ_NAMES: readonly string[] = ['不投影', '随机投影'];
export const AP_KEYS: readonly string[] = ['dot', 'proj'];
export const AP_PROJ_INIT = 0;
export const AP_M_INIT = 8;

function checkD(d: number) {
  if (!(Number.isInteger(d) && d >= 2 && d % 2 === 0)) throw new Error(`d must be a positive even integer, got ${d}`);
}
function checkBase(base: number) {
  if (!(base > 1)) throw new Error(`the base b must be greater than 1, got ${base}`);
}

/** 第 i 对的角频率 ωᵢ = b^(−2i/d)：第 0 对是 1，第 d/2 − 1 对是 b^(−(d−2)/d) */
export function apOmega(i: number, d: number, base: number): number {
  checkD(d);
  checkBase(base);
  if (!(Number.isInteger(i) && i >= 0 && i < d / 2)) throw new Error(`pair index must be in [0, ${d / 2 - 1}], got ${i}`);
  return base ** ((-2 * i) / d);
}

/** 位置 m 的 sinusoidal 编码（d 维）：第 2i 维是 sin(m ωᵢ)，第 2i + 1 维是 cos(m ωᵢ) */
export function apPE(m: number, d: number, base: number): number[] {
  if (!(Number.isInteger(m) && m >= 0)) throw new Error(`the position must be a non-negative integer, got ${m}`);
  checkD(d);
  checkBase(base);
  const out: number[] = [];
  for (let i = 0; i < d / 2; i++) {
    const a = m * apOmega(i, d, base);
    out.push(Math.sin(a), Math.cos(a));
  }
  return out;
}

/** 两个向量的余弦 a·b/(|a||b|) */
export function apCosine(a: number[], b: number[]): number {
  if (a.length !== b.length || a.length === 0) throw new Error(`two vectors of the same positive length, got ${a.length} and ${b.length}`);
  let ab = 0;
  let aa = 0;
  let bb = 0;
  for (let j = 0; j < a.length; j++) {
    ab += a[j] * b[j];
    aa += a[j] * a[j];
    bb += b[j] * b[j];
  }
  if (!(aa > 0 && bb > 0)) throw new Error('the cosine of a zero vector is undefined');
  return ab / Math.sqrt(aa * bb);
}

/** 「随机投影」的两个 d × d 矩阵：W = I + ε(2u − 1)，u 依次取自 mulberry32(seed)，先填 W_Q 再填 W_K，都按行 */
export function apProjections(d: number, seed: number, eps: number): { wq: number[][]; wk: number[][] } {
  checkD(d);
  if (!(eps >= 0 && Number.isFinite(eps))) throw new Error(`the perturbation size must be a non-negative finite number, got ${eps}`);
  const rand = mulberry32(seed);
  const mat = () => Array.from({ length: d }, (_, r) => Array.from({ length: d }, (_, c) => (r === c ? 1 : 0) + eps * (2 * rand() - 1)));
  const wq = mat();
  const wk = mat();
  return { wq, wk };
}

const matVec = (w: number[][], x: number[]) => w.map((row) => row.reduce((s, v, j) => s + v * x[j], 0));
const PROJ = apProjections(AP_D, AP_SEED, AP_EPS);

function checkProj(proj: number) {
  if (!(proj === 0 || proj === 1)) throw new Error(`the projection switch is 0 or 1, got ${proj}`);
}
function checkRow(m: number) {
  if (!(Number.isInteger(m) && m >= 0 && m < AP_ROWS)) throw new Error(`position ${m} out of range`);
}

/** 曲线：Δ = 0 到 AP_DELTAS − 1 上 q_m 和 k_{m+Δ} 的余弦；不投影时 q、k 就是两个位置的编码，随机投影时各乘上 W_Q、W_K */
export function apCurve(proj: number, m: number): number[] {
  checkProj(proj);
  checkRow(m);
  const q = apPE(m, AP_D, AP_BASE);
  const qq = proj ? matVec(PROJ.wq, q) : q;
  return Array.from({ length: AP_DELTAS }, (_, delta) => {
    const k = apPE(m + delta, AP_D, AP_BASE);
    return apCosine(qq, proj ? matVec(PROJ.wk, k) : k);
  });
}

/** 图下面的读数：Δ = 0 处的余弦、曲线最高点的 Δ、和 m = 0 的曲线最多差多少（三位小数），框出的那一行的平方和 */
export function apReadouts(proj: number, m: number) {
  const c = apCurve(proj, m);
  const ref = apCurve(proj, 0);
  let top = 0;
  for (let k = 1; k < c.length; k++) if (c[k] > c[top]) top = k;
  const gap = Math.max(...c.map((x, k) => Math.abs(x - ref[k])));
  const sq = apPE(m, AP_D, AP_BASE).reduce((s, x) => s + x * x, 0);
  return { name: AP_PROJ_NAMES[proj], key: AP_KEYS[proj], m, c0: c[0].toFixed(3), top, gap: gap.toFixed(3), sq: sq.toFixed(3) };
}

/** 图的几何：上面是 32 行 × 32 列的热图，下面是余弦曲线（纵轴 0 到 1），横轴每个 Δ 占 DX */
export const APX = {
  W: 400,
  H: 254,
  X0: 50,
  CW: 10,
  RH: 3,
  HY: 22,
  CY: 146,
  CH: 70,
  DX: 5,
  NAME_X: 4,
  TICK_Y: 230,
  LEGEND_Y: 248,
} as const;

/** 热图第 j 列的左边 */
export function apxCol(j: number): number {
  if (!(Number.isInteger(j) && j >= 0 && j < AP_D)) throw new Error(`dimension ${j} out of range`);
  return APX.X0 + j * APX.CW;
}
/** 热图第 m 行的上边 */
export function apxRow(m: number): number {
  checkRow(m);
  return APX.HY + m * APX.RH;
}
/** 曲线上偏移 Δ 的 x */
export function apxX(delta: number): number {
  if (!(Number.isInteger(delta) && delta >= 0 && delta < AP_DELTAS)) throw new Error(`offset ${delta} out of range`);
  return APX.X0 + delta * APX.DX;
}
/** 余弦 v 的 y：1 在 CY，0 在 CY + CH（算出来的 1 可能多出末位，留 10⁻⁹） */
export function apxY(v: number): number {
  if (!(v >= 0 && v <= 1 + 1e-9)) throw new Error(`a cosine in [0, 1], got ${v}`);
  return Number((APX.CY + (1 - Math.min(v, 1)) * APX.CH).toFixed(2));
}
/** 热图一格的填色比例 (值 + 1)/2，三位小数 */
export function apxFill(x: number): number {
  if (!(x >= -1 - 1e-12 && x <= 1 + 1e-12)) throw new Error(`a value in [-1, 1], got ${x}`);
  return Number(((x + 1) / 2).toFixed(3));
}
```

热图和「不投影」的曲线按 1706.03762 §3.5 的式子精确算（$d = 32$、$b = 10^4$）。「随机投影」是示意：$W_Q$、$W_K$ 是单位阵加上 $[-0.2, 0.2)$ 的均匀扰动，种子固定为 2，不代表训练出来的投影；Task 2 的页面在提示框里写明。

- [ ] **Step 4: 组件**

新建 `src/components/viz/AbsPosExplorer.tsx`：

```tsx
import {
  AP_BASE,
  AP_D,
  AP_DELTAS,
  AP_EPS,
  AP_KEYS,
  AP_M_INIT,
  AP_PROJ_INIT,
  AP_PROJ_NAMES,
  AP_ROWS,
  APX,
  apCurve,
  apPE,
  apReadouts,
  apxCol,
  apxFill,
  apxRow,
  apxX,
  apxY,
} from '../../lib/abs-position';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 热图不随滑块变：位置 0 到 31 的编码，每格的填色比例 (值 + 1)/2 */
const HEAT = Array.from({ length: AP_ROWS }, (_, m) => apPE(m, AP_D, AP_BASE).map(apxFill));
const HEAT_W = AP_D * APX.CW;
const HEAT_H = AP_ROWS * APX.RH;
const ROW_TICKS = [0, 8, 16, 24, 31];
const COL_TICKS = [0, 8, 16, 24, 31];
const D_TICKS = [0, 16, 32, 48, 63];
const V_TICKS = [1, 0.5, 0];
const points = (c: number[]) => c.map((v, k) => `${apxX(k)},${apxY(v)}`).join(' ');

/**
 * 上面：位置 0 到 31 的 sinusoidal 编码的热图（一行一个位置、一列一维），框出第 m 行；
 * 下面：q_m 和 k_{m+Δ} 的余弦随 Δ 的曲线，实线是当前的 m，虚线是 m = 0，圆点是实线的最高点。
 * 联动 key：pe（热图和平方和的读数 ↔ absolute_position.py 里 sinusoidal 的 return）、
 * dot / proj（两条曲线、圆点和第一行读数，按开关的档 ↔ pe_cosine / projected_cosine 的 return）；第二行读数没有 key。
 */
export function PosPlot({ proj, m }: { proj: number; m: number }) {
  const rd = apReadouts(proj, m);
  const cur = apCurve(proj, m);
  const ref = apCurve(proj, 0);
  const key = AP_KEYS[proj];
  const rowY = apxRow(m);
  const xEnd = apxX(AP_DELTAS - 1);
  return (
    <div className="apx" data-proj={proj} data-m={m}>
      <Board
        width={APX.W}
        height={APX.H}
        label={`${rd.name}、m = ${m}：Δ = 0 处的余弦 ${rd.c0}，曲线最高点在 Δ = ${rd.top}，和 m = 0 的曲线最多相差 ${rd.gap}`}
      >
        <g className="apx__heat" data-hl="pe">
          <rect className="apx__hit" x={APX.X0} y={APX.HY} width={HEAT_W} height={HEAT_H} />
          {HEAT.flatMap((row, r) =>
            row.map((f, j) => <rect key={`${r}-${j}`} className="apx__cell" x={apxCol(j)} y={apxRow(r)} width={APX.CW} height={APX.RH} fillOpacity={f} />),
          )}
          <rect className="apx__frame" x={APX.X0} y={APX.HY} width={HEAT_W} height={HEAT_H} />
        </g>
        <rect className="apx__row" x={APX.X0 - 1} y={rowY - 0.5} width={HEAT_W + 2} height={APX.RH + 1} />
        <text className="apx__mlabel" x={APX.X0 + HEAT_W + 4} y={rowY + 4.5}>
          m
        </text>
        {ROW_TICKS.map((r) => (
          <text key={r} className="apx__ytick" x={APX.X0 - 4} y={apxRow(r) + 4.5} textAnchor="end">
            {String(r)}
          </text>
        ))}
        {COL_TICKS.map((j) => (
          <text key={j} className="apx__tick" x={apxCol(j) + APX.CW / 2} y={APX.HY - 4} textAnchor="middle">
            {String(j)}
          </text>
        ))}
        <text className="apx__rowname" x={APX.NAME_X} y={APX.HY + 50}>
          位置
        </text>
        <text className="apx__rowname" x={APX.NAME_X} y={APX.HY - 4}>
          维度
        </text>
        {V_TICKS.map((v) => (
          <g key={v}>
            <line className="apx__grid" x1={APX.X0} y1={apxY(v)} x2={xEnd} y2={apxY(v)} />
            <text className="apx__ytick" x={APX.X0 - 4} y={apxY(v) + 3} textAnchor="end">
              {String(v)}
            </text>
          </g>
        ))}
        <text className="apx__rowname" x={APX.NAME_X} y={APX.CY + 38}>
          余弦
        </text>
        {D_TICKS.map((k) => (
          <text key={k} className="apx__tick" x={apxX(k)} y={APX.TICK_Y} textAnchor="middle">
            {String(k)}
          </text>
        ))}
        <text className="apx__rowname" x={xEnd + 8} y={APX.TICK_Y}>
          Δ
        </text>
        <g className="apx__curves" data-hl={key}>
          <polyline className="apx__hitline" points={points(ref)} />
          <polyline className="apx__hitline" points={points(cur)} />
          <polyline className="apx__line apx__line--ref" points={points(ref)} />
          <polyline className="apx__line" points={points(cur)} />
          <circle className="apx__top" cx={apxX(rd.top)} cy={apxY(cur[rd.top])} r={2.5} />
        </g>
        <g className="apx__key">
          <line className="apx__swatch apx__line" x1={4} y1={APX.LEGEND_Y - 3} x2={16} y2={APX.LEGEND_Y - 3} />
          <text className="apx__name" x={20} y={APX.LEGEND_Y}>
            位置 m 的曲线
          </text>
          <line className="apx__swatch apx__line apx__line--ref" x1={110} y1={APX.LEGEND_Y - 3} x2={122} y2={APX.LEGEND_Y - 3} />
          <text className="apx__name" x={126} y={APX.LEGEND_Y}>
            m = 0 的曲线
          </text>
          <circle className="apx__swatch apx__top" cx={214} cy={APX.LEGEND_Y - 3} r={2.5} />
          <text className="apx__name" x={220} y={APX.LEGEND_Y}>
            实线的最高点
          </text>
        </g>
      </Board>
      <div className="apx__read">
        <p className="apx__row-read" data-hl={key}>
          {`${rd.name}：Δ = 0（同一个位置）的余弦 `}
          <b data-v="c0">{rd.c0}</b>
          {'，实线最高点在 '}
          <b data-v="top">{`Δ\u00a0=\u00a0${rd.top}`}</b>
        </p>
        <p className="apx__row-read">
          {'和 m = 0 的曲线（虚线）最多相差 '}
          <b data-v="gap">{rd.gap}</b>
        </p>
        <p className="apx__row-read" data-hl="pe">
          {`框出的第 ${m} 行：${AP_D} 个数的平方和 `}
          <b data-v="sq">{rd.sq}</b>
          {'（每一对 sin² + cos² = 1）'}
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：位置 m 和「投影」开关（不投影、随机投影）；导出给单元测试核对 */
export const AP_PARAMS = [
  { key: 'm', label: '位置 m', min: 0, max: AP_ROWS - 1, initial: AP_M_INIT, format: (v: number) => String(v) },
  { key: 'p', label: '投影', min: 0, max: AP_PROJ_NAMES.length - 1, initial: AP_PROJ_INIT, format: (v: number) => AP_PROJ_NAMES[v] },
];

export default function AbsPosExplorer() {
  return (
    <Explorable label="sinusoidal 位置编码和两个位置的余弦：拖动位置 m、打开或关上随机投影，看热图里框出的那一行、余弦随偏移 Δ 的曲线和读数" params={AP_PARAMS}>
      {({ m, p }) => (
        <>
          <PosPlot proj={p} m={m} />
          <p className="apx__note">
            {`设定：嵌入 d = ${AP_D} 维（${AP_D / 2} 对），base b = 10⁴。上面的热图是位置 0 到 ${AP_ROWS - 1} 的 sinusoidal 编码，一行一个位置、一列一维：第 2i 维是 sin(m·ωᵢ)，第 2i + 1 维是 cos(m·ωᵢ)，ωᵢ = b^(−2i/d)。每格的填色比例是 (值 + 1)/2，−1 不填、+1 填满；左边几列随位置变得快，右边几列在这 ${AP_ROWS} 个位置里几乎不变。下面是 q 和 k 的余弦随偏移 Δ（0 到 ${AP_DELTAS - 1}）的曲线，q 取自位置 m、k 取自位置 m + Δ，实线是当前的 m，虚线是 m = 0。「不投影」时 q、k 就是两个位置的编码，余弦等于 cos(Δ·ωᵢ) 对 ${AP_D / 2} 对的平均，只看 Δ，拖动 m 时实线一直和虚线重合。「随机投影」时 q、k 各乘上 W_Q、W_K，这两个矩阵是单位阵加上 ${AP_EPS} 乘上 [−1, 1) 里的随机数（固定种子，示意，不是训练出来的矩阵）：m 不是 0 时实线离开虚线，Δ = 0 处的余弦也不到 1。热图和不投影的曲线按这个设定精确算出，随机投影的曲线只是示意。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

热图垫一块透明的大矩形接指针，两条曲线各垫一条透明的粗线；格子、框、曲线、网格线和图例自己不接指针。点亮热图时只给框描 2.5px 的 `--link-hl`，格子不描边（全站的规则会给点亮的组里每个矩形描边，32 × 32 的格子描了就连成一片）；图例讲的是两条曲线和圆点，曲线点亮时不变淡，点亮热图（指着热图、第三行读数或 `pe` 那行代码）时才变淡。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/abs-position.test.tsx`
Expected：`Tests  20 passed (20)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- AbsPosExplorer（absolute-position 的 Explorable；数据和几何在 src/lib/abs-position.ts） ---------- */
.viz-svg .apx__name, .viz-svg .apx__rowname { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .apx__ytick, .viz-svg .apx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .apx__mlabel { font-size: 9px; fill: var(--text); }
.viz-svg .apx__name, .viz-svg .apx__rowname, .viz-svg .apx__ytick, .viz-svg .apx__tick, .viz-svg .apx__mlabel { pointer-events: none; }
.apx__cell { fill: var(--accent); stroke: none; }
.apx__frame { fill: none; stroke: var(--border); stroke-width: 1; }
.apx__row { fill: none; stroke: var(--text); stroke-width: 1.5; }
.apx__grid { stroke: var(--border); stroke-width: 1; }
.apx__line { fill: none; stroke: var(--accent); stroke-width: 1.5; }
.apx__line--ref { stroke: var(--viz-muted); stroke-dasharray: 4 3; }
.apx__top { fill: var(--accent); stroke: var(--surface); stroke-width: 1; }
/* 格子很小、线很细：热图垫一块透明的大矩形，两条线各垫一条透明的粗线接指针，格子、框、线、圆点和网格线自己不接 */
.viz-svg .apx__cell, .viz-svg .apx__frame, .viz-svg .apx__row, .viz-svg .apx__grid, .viz-svg .apx__line, .viz-svg .apx__top, .viz-svg .apx__swatch { pointer-events: none; }
.viz-svg .apx__hit, .viz-svg [data-hl-on] .apx__hit { fill: transparent; stroke: none; pointer-events: all; }
.viz-svg .apx__hitline, .viz-svg [data-hl-on] .apx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: stroke; }
/* 全站的规则给点亮的组里每个矩形描 2.5px 的 --link-hl：格子只有 10 × 3，描了就连成一片，所以格子不描边，框描 */
.viz-svg [data-hl-on] .apx__cell { stroke: none; }
.viz-svg [data-hl-on] .apx__frame { stroke: var(--link-hl); stroke-width: 2.5px; }
.viz-svg [data-hl-on] .apx__line { stroke: var(--link-hl); stroke-width: 2.5px; }
.viz-svg [data-hl-on] .apx__top { fill: var(--link-hl); }
/* 图例讲的是两条曲线和圆点：曲线点亮时图例不变淡，点亮热图时才变淡 */
html[data-hl-active]:not(:has(.apx__curves[data-hl-on])) .viz-svg .apx__key { opacity: 0.25; }
.apx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.apx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.apx__read b { color: var(--accent); white-space: nowrap; }
.apx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.apx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/abs-position.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/13b-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 40 条改 `src/lib/abs-position.ts`，第 41 到 62 条改 `src/components/viz/AbsPosExplorer.tsx`：

1. `return base ** ((-2 * i) / d);` 改成 `return base ** ((2 * i) / d);`（频率写成 $b^{2i/d}$）：`14 failed`
2. `return base ** ((-2 * i) / d);` 改成 `return base ** (-i / d);`（指数里写成 $i/d$）：`13 failed`
3. `out.push(Math.sin(a), Math.cos(a));` 改成 `out.push(Math.cos(a), Math.sin(a));`（sin 和 cos 的维对调）：`7 failed`
4. `out.push(Math.sin(a), Math.cos(a));` 改成 `out.splice(i, 0, Math.sin(a)); out.push(Math.cos(a));`（不交错：前一半全是 sin、后一半全是 cos）：`8 failed`
5. `const a = m * apOmega(i, d, base);` 改成 `const a = (m + 1) * apOmega(i, d, base);`（位置从 1 数起）：`7 failed`
6. `if (!(Number.isInteger(m) && m >= 0))` 改成 `if (!(Number.isInteger(m) && m >= 1))`：`1 failed`
7. `if (!(base > 1))` 改成 `if (!(base >= 1))`：`1 failed`
8. `if (!(Number.isInteger(d) && d >= 2 && d % 2 === 0))` 改成 `if (!(Number.isInteger(d) && d >= 4 && d % 2 === 0))`：`2 failed`
9. `if (!(Number.isInteger(i) && i >= 0 && i < d / 2))` 改成 `if (!(Number.isInteger(i) && i >= 0 && i <= d / 2))`：`1 failed`
10. `return ab / Math.sqrt(aa * bb);` 改成 `return ab / (aa * bb);`：`7 failed`
11. `if (!(aa > 0 && bb > 0))` 改成 `if (!(aa > 0))`：`1 failed`
12. `if (a.length !== b.length || a.length === 0)` 改成 `if (a.length !== b.length)`：`1 failed`
13. `(r === c ? 1 : 0) + eps * (2 * rand() - 1)` 改成 `(r === c ? 1 : 0) + eps * rand()`（随机数不减去一半）：`6 failed`
14. 把 `  const wq = mat();` 和下一行 `  const wk = mat();` 对调（先填 W_K）：`5 failed`
15. `return { wq, wk };` 改成 `return { wq: wq[0].map((_, c) => wq.map((row) => row[c])), wk };`（W_Q 按列填，等于转置）：`6 failed`
16. `if (!(eps >= 0 && Number.isFinite(eps)))` 改成 `if (!(eps > 0 && Number.isFinite(eps)))`：`1 failed`
17. `const qq = proj ? matVec(PROJ.wq, q) : q;` 改成 `const qq = proj ? matVec(PROJ.wk, q) : q;`（q 也乘 W_K）：`6 failed`
18. `return apCosine(qq, proj ? matVec(PROJ.wk, k) : k);` 改成 `return apCosine(qq, proj ? matVec(PROJ.wq, k) : k);`（k 也乘 W_Q）：`6 failed`
19. `const k = apPE(m + delta, AP_D, AP_BASE);` 改成 `const k = apPE(Math.abs(m - delta), AP_D, AP_BASE);`（k 取在 m − Δ）：`8 failed`
20. `if (!(proj === 0 || proj === 1))` 改成 `if (!(proj >= 0 && proj <= 1))`：`1 failed`
21. `if (!(Number.isInteger(m) && m >= 0 && m < AP_ROWS))` 改成 `if (!(Number.isInteger(m) && m >= 0 && m <= AP_ROWS))`：`2 failed`
22. `for (let k = 1; k < c.length; k++) if (c[k] > c[top]) top = k;` 改成 `for (let k = 1; k < c.length; k++) if (c[k] < c[top]) top = k;`（读出最低点）：`3 failed`
23. `apReadouts` 里的 `const ref = apCurve(proj, 0);` 改成 `const ref = apCurve(0, 0);`（总是和不投影的曲线比；组件里也有一行一样的，这一条只改 lib）：`2 failed`
24. `gap: gap.toFixed(3)` 改成 `gap: gap.toFixed(2)`：`3 failed`
25. `c0: c[0].toFixed(3)` 改成 `c0: c[1].toFixed(3)`：`2 failed`
26. `.reduce((s, x) => s + x * x, 0);` 改成 `.reduce((s, x) => s + Math.abs(x), 0);`（平方和写成绝对值之和）：`2 failed`
27. `export const AP_SEED = 2;` 改成 `export const AP_SEED = 3;`：`7 failed`
28. `export const AP_EPS = 0.2;` 改成 `export const AP_EPS = 0.25;`：`7 failed`
29. `export const AP_M_INIT = 8;` 改成 `export const AP_M_INIT = 0;`：`3 failed`
30. `export const AP_KEYS: readonly string[] = ['dot', 'proj'];` 改成 `export const AP_KEYS: readonly string[] = ['proj', 'dot'];`：`3 failed`
31. `export const AP_PROJ_NAMES: readonly string[] = ['不投影', '随机投影'];` 改成 `export const AP_PROJ_NAMES: readonly string[] = ['随机投影', '不投影'];`：`5 failed`
32. `  CY: 146,` 改成 `  CY: 150,`：`3 failed`
33. `return Number((APX.CY + (1 - Math.min(v, 1)) * APX.CH).toFixed(2));` 改成 `return Number((APX.CY + Math.min(v, 1) * APX.CH).toFixed(2));`（纵轴上下颠倒）：`3 failed`
34. `return Number(((x + 1) / 2).toFixed(3));` 改成 `return Number(((1 - x) / 2).toFixed(3));`（填色反过来）：`2 failed`
35. `return APX.HY + m * APX.RH;` 改成 `return APX.HY + (AP_ROWS - 1 - m) * APX.RH;`（热图的行上下颠倒）：`2 failed`
36. `if (!(Number.isInteger(j) && j >= 0 && j < AP_D))` 改成 `if (!(Number.isInteger(j) && j >= 0 && j <= AP_D))`：`1 failed`
37. `return APX.X0 + delta * APX.DX;` 改成 `return APX.X0 + (delta + 1) * APX.DX;`：`3 failed`
38. `if (!(v >= 0 && v <= 1 + 1e-9))` 改成 `if (!(v >= 0 && v <= 1.1))`：`1 failed`
39. `if (!(v >= 0 && v <= 1 + 1e-9))` 改成 `if (!(v >= -0.1 && v <= 1 + 1e-9))`：`1 failed`
40. `if (!(x >= -1 - 1e-12 && x <= 1 + 1e-12))` 改成 `if (!(x >= -2 && x <= 2))`：`1 failed`
41. `<g className="apx__curves" data-hl={key}>` 改成 `<g className="apx__curves" data-hl="dot">`（曲线总是挂不投影的 key）：`2 failed`
42. `<p className="apx__row-read" data-hl={key}>` 改成 `<p className="apx__row-read" data-hl="dot">`（第一行读数总是挂不投影的 key）：`2 failed`
43. `<p className="apx__row-read" data-hl="pe">` 改成 `<p className="apx__row-read">`（平方和一行没有 key）：`2 failed`
44. `<g className="apx__heat" data-hl="pe">` 改成 `<g className="apx__heat">`：`1 failed`
45. `x={apxCol(j)} y={apxRow(r)}` 改成 `x={apxCol(r)} y={apxRow(j)}`（热图转置）：`1 failed`
46. `<polyline className="apx__line apx__line--ref" points={points(ref)} />` 改成 `<polyline className="apx__line apx__line--ref" points={points(cur)} />`（虚线画成当前的 m）：`1 failed`
47. `<polyline className="apx__line" points={points(cur)} />` 改成 `<polyline className="apx__line" points={points(ref)} />`（实线画成 m = 0）：`1 failed`
48. 删掉 `          <polyline className="apx__hitline" points={points(cur)} />` 这一行（实线没有命中的粗线）：`1 failed`
49. `cy={apxY(cur[rd.top])}` 改成 `cy={apxY(ref[rd.top])}`（圆点画在虚线上）：`1 failed`
50. `const rowY = apxRow(m);` 改成 `const rowY = apxRow(Math.min(m + 1, AP_ROWS - 1));`（框错一行）：`1 failed`
51. `<line className="apx__swatch apx__line" x1={4}` 改成 `<line className="apx__swatch apx__line apx__line--ref" x1={4}`（图例的实线画成虚线）：`1 failed`
52. `const ROW_TICKS = [0, 8, 16, 24, 31];` 改成 `const ROW_TICKS = [0, 10, 20, 31];`：`1 failed`
53. `const D_TICKS = [0, 16, 32, 48, 63];` 改成 `const D_TICKS = [0, 20, 40, 63];`：`1 failed`
54. `const V_TICKS = [1, 0.5, 0];` 改成 `const V_TICKS = [1, 0.6, 0];`：`1 failed`
55. `          维度` 改成 `          维`：`1 failed`
56. `const HEAT = Array.from({ length: AP_ROWS }, (_, m) => apPE(m, AP_D, AP_BASE).map(apxFill));` 改成 `const HEAT = Array.from({ length: AP_ROWS }, (_, m) => apPE(m, AP_D, AP_BASE).map((x) => apxFill(-x)));`：`1 failed`
57. `fillOpacity={f}` 改成 `fillOpacity={1 - f}`：`1 failed`
58. `{ key: 'm', label: '位置 m',` 改成 `{ key: 'm', label: '位置',`：`2 failed`
59. `initial: AP_M_INIT, format: (v: number) => String(v) }` 改成 `initial: AP_M_INIT, format: (v: number) => String(v + 1) }`：`2 failed`
60. `format: (v: number) => AP_PROJ_NAMES[v] }` 改成 `format: (v: number) => AP_PROJ_NAMES[1 - v] }`（开关的两档写反）：`2 failed`
61. `max: AP_ROWS - 1, initial: AP_M_INIT` 改成 `max: AP_ROWS - 2, initial: AP_M_INIT`：`1 failed`
62. `拖动 m 时实线一直和虚线重合` 改成 `拖动 m 时实线跟着移动`：`1 failed`

lib 的几条是 brief 点名的几种错（频率写成 $b^{2i/d}$ 或 $b^{-i/d}$、sin 和 cos 对调、不交错、位置从 1 数起）和投影的种子、顺序、扰动，守卫的每一侧都放宽或收紧一格（12c 的教训：只钉拒绝的一侧时，放宽或收紧边界的变异都活下来），测试在两侧各钉了一个值；组件的几条是格子、框、刻度、行名、曲线的实线和虚线、圆点、命中的粗线、读数的 key、图例的色块、说明里的句子，第 58 到 61 条是 `AP_PARAMS` 的名字、写法、两档的顺序和范围。

- [ ] **Step 8: README**

`README.md`，图组件清单里 `RopeExplorer` 那一条的开头（原文是那一行的前半句，13a 没有改它），前面插一条 `AbsPosExplorer`：

原文：

```yaml
  - `RopeExplorer`（rope）：Explorable，拖动 query 位置 m 和 key 位置 n；
```

改成：

```yaml
  - `AbsPosExplorer`（absolute-position 的 Explorable，`client:visible`）：嵌入 d = 32 维（16 对）、b = 10⁴ 时的 sinusoidal 编码。上面是位置 0 到 31 的热图（一行一个位置、一列一维，第 2i 维 sin(m·ωᵢ)、第 2i + 1 维 cos(m·ωᵢ)，ωᵢ = b^(−2i/d)；每格的填色比例 (值 + 1)/2），框出第 m 行；下面是 q_m 和 k_{m+Δ} 的余弦随偏移 Δ = 0 到 63 的曲线，实线是当前的 m，虚线是 m = 0，圆点是实线的最高点。两个滑块是「位置 m」（0 到 31，初值 8）和「投影」（不投影、随机投影，初值不投影）。不投影时余弦是 cos(Δ·ωᵢ) 对 16 对的平均，每个 m 上都一样（实线和虚线重合，最高点在 Δ = 0）；随机投影时 q、k 各乘上 W = I + 0.2(2u − 1)（u 来自 `mulberry32(2)`，先 W_Q 后 W_K，都按行；示意），m ≠ 0 时实线离开虚线（最多相差 0.128 到 0.329），Δ = 0 处的余弦在 0.577 到 0.764 之间。三行读数：Δ = 0 处的余弦和最高点的 Δ、和 m = 0 的曲线最多相差多少、框出那一行的平方和（总是 16）。数据和几何在 `src/lib/abs-position.ts`（`apOmega`、`apPE`、`apCosine`、`apProjections`、`apCurve`、`apReadouts`，复用 `mulberry32.ts`）。滑块的参数导出成 `AP_PARAMS` 给单元测试核对。联动 key：`pe`（热图和平方和的读数）、`dot` / `proj`（按开关的档：两条曲线、圆点和第一行读数；第二行读数没有 key）。
  - `RopeExplorer`（rope）：Explorable，拖动 query 位置 m 和 key 位置 n；
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  140 passed (140)`、`Tests  1319 passed (1319)`（多了 `abs-position.test.tsx` 的 20 个）；pytest `1159 passed`（和开始前一样）；`124 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1159 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1700 passed`、`12 skipped`（和开始前一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "apx__" src/styles/viz.css`
Expected：`24`（新加的一节里写了 `apx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/lib/abs-position.ts src/components/viz/AbsPosExplorer.tsx tests/unit/abs-position.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/13b-logs/figabbr.py src/components/viz/AbsPosExplorer.tsx src/lib/abs-position.ts`
Expected：`AbsPosExplorer.tsx []` 和 `abs-position.ts []`（图里没有全大写的缩写）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/abs-position.ts src/components/viz/AbsPosExplorer.tsx tests/unit/abs-position.test.tsx src/styles/viz.css README.md
git commit -m "feat: AbsPosExplorer, absolute-position's Explorable: the sinusoidal encoding of positions 0 to 31 at d = 32 and b = 10^4 as a heatmap with row m framed, and the cosine of q_m and k_{m+Delta} over Delta = 0 to 63, solid for the current m and dashed for m = 0, with a dot on the solid line's top; a 「位置 m」 slider and a 「投影」 switch (不投影, 随机投影 with W = I + 0.2(2u - 1) from mulberry32(2), W_Q first, by rows, captioned 示意); without the projection the curve is the mean of cos(Delta omega_i) at every m, with it the lines part for every m from 1 to 31 (by 0.128 to 0.329) and the cosine at Delta = 0 stays below 1; data and geometry in src/lib/abs-position.ts with guards on both sides, AP_PARAMS exported, the keys pe, dot and proj, a unit test pinning every cell, tick, line, legend pair, readout and slider label (62 mutations killed), the apx__ CSS section and README's figure list (Vitest 140 files / 1319 tests, pytest 1159, 124 pages)"
```

---

### Task 2: absolute-position 知识点（Explorable 在 Task 1），rope 和 chat-template 指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；rope 两处、chat-template 一处、partial-rope 的 spec 三处、README 两处各按原文替换）

**Files:**
- Create: `solutions/position-encoding/absolute_position.py`、`solutions/position-encoding/test_absolute_position.py`、`src/content/topics/position-encoding/absolute-position.mdx`、`tests/e2e/absolute-position.spec.ts`
- Modify: `src/content/topics/position-encoding/rope.mdx`（`related` 和「直觉」一节的一句）、`src/content/topics/sft-peft/chat-template.mdx`（「推导」一节的一句）、`tests/e2e/partial-rope.spec.ts`（模块的顺序和首页卡片改由本页的 spec 查）、`README.md`（联动 key、解法清单）

**Interfaces:**
- Consumes：Task 1 的 `AbsPosExplorer`（默认导出，`client:visible`；滑块名「位置 m」「投影」；联动 key `pe`、`dot`、`proj`；类名和读数的 `b[data-v]` 见 Task 1 的 Produces）和 `src/lib/abs-position.ts` 的 `apCurve`、`apReadouts`、`apProjections`（本任务的 `figure_curve`、`figure_readouts`、`projections` 和它们逐个对上）；rope 的 `related` 和「直觉」一节第二段的括号、chat-template「推导」一节的括号、partial-rope 的 spec 的三处、README 里 rope 的两个 key 和 `position-encoding/rope.py` 那一条（见「依赖已有页面的原文」）。
- Produces：
  - `solutions/position-encoding/absolute_position.py`（NumPy，必做）：region 里的 `sinusoidal(T, d, base=10000.0)`、`offset_matrix(delta, d, base=10000.0)`、`pe_cosine(m, n, d, base=10000.0)`、`projected_cosine(m, n, wq, wk, d, base=10000.0)`、`learned_lookup(table, positions)`；region 外的 `_check_d`、`_check_base`、`_check_pos`、常数 `D`、`BASE`、`ROWS`、`DELTAS`、`SEED`、`EPS`、`projections(d=D, seed=SEED, eps=EPS)`、`figure_curve(proj, m)`、`figure_readouts(proj, m)`。代码里挂的 key：`pe`、`dot`、`proj`，各一行。
  - 页面 `position-encoding/absolute-position`：标题「绝对位置编码：sinusoidal 与可学习的位置嵌入」，`order: 1`，5 道题 `abspos-why`（概念）、`abspos-shift`（概念）、`abspos-compare`（对比）、`abspos-calc`（计算）、`abspos-code`（手撕）；`related: [rope]`（Task 4 在末尾加 relative-position-bias，Task 6 再加 nope-interleaved）。
  - rope 的 `related` 末尾加 absolute-position（共 5 个），「直觉」一节讲 sinusoidal 的括号指向本页；chat-template「推导」一节讲位置编号的括号指向本页（`related` 不改）。`tests/e2e/partial-rope.spec.ts` 只查 partial-rope 排在 rope-base-length 后面，模块的顺序和首页「位置编码」卡片由本页的 spec 查（Task 4 再挪到 relative-position-bias 的 spec）。README 的联动 key 清单在 rope 的两个 key 前面多了本页的一段、解法清单在 `position-encoding/rope.py` 前面多了 `position-encoding/absolute_position.py` 一条（Task 4、Task 6 接在它们后面）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/position-encoding/test_absolute_position.py`：

```python
import math

import numpy as np
import pytest

from absolute_position import (
    figure_curve,
    figure_readouts,
    learned_lookup,
    offset_matrix,
    pe_cosine,
    projected_cosine,
    projections,
    sinusoidal,
)
from mulberry32 import mulberry32

# 随机投影时 m = 0 到 31 的读数，和 tests/unit/abs-position.test.tsx 的 C0、TOP、GAP 一样
C0 = '0.691,0.710,0.688,0.620,0.577,0.625,0.705,0.759,0.764,0.721,0.693,0.699,0.683,0.652,0.657,0.678,0.682,0.697,0.726,0.742,0.758,0.761,0.736,0.706,0.685,0.674,0.690,0.715,0.707,0.691,0.722,0.760'.split(',')
TOP = [0, 0, 0, 0, 1, 1, 0, 0, 12, 11, 0, 0, 6, 5, 3, 2, 1, 1, 0, 0, 0, 0, 0, 0, 6, 5, 4, 0, 2, 1, 1, 0]
GAP = '0.000,0.141,0.227,0.227,0.310,0.312,0.212,0.257,0.329,0.313,0.264,0.209,0.197,0.297,0.326,0.251,0.206,0.217,0.186,0.171,0.213,0.263,0.267,0.220,0.175,0.175,0.216,0.248,0.230,0.200,0.167,0.128'.split(',')
# atol 1e-12：不同 libm 的 sin、cos 在末几位上不同，和角公式展开以后的误差也在这个量级以下
ATOL = 1e-12


def omega(d, base):
    return np.array([base ** (-2 * i / d) for i in range(d // 2)])


def test_sinusoidal_interleaves_sin_and_cos_with_frequencies_base_to_the_minus_2i_over_d():
    pe = sinusoidal(8, 32)
    assert pe.shape == (8, 32)
    assert pe[0].tolist() == [0.0, 1.0] * 16
    w = omega(32, 1e4)
    for m in range(8):
        np.testing.assert_allclose(pe[m, 0::2], np.sin(m * w), rtol=0, atol=ATOL)
        np.testing.assert_allclose(pe[m, 1::2], np.cos(m * w), rtol=0, atol=ATOL)
    # 第 0 对的频率是 1，最后一对是 10⁴^(−30/32)：第 1 行第 0 维是 sin 1，第 31 维是 cos(10^(−3.75))
    assert abs(pe[1, 0] - math.sin(1)) < ATOL
    assert abs(pe[1, 31] - math.cos(10 ** -3.75)) < ATOL
    # d 和 base 都换一次：d = 4、b = 100 时第 1 对的频率是 0.1
    np.testing.assert_allclose(sinusoidal(4, 4, 100.0)[3], [math.sin(3), math.cos(3), math.sin(0.3), math.cos(0.3)], rtol=0, atol=ATOL)


def test_sinusoidal_every_row_has_squares_summing_to_d_over_2_so_each_dimension_has_rms_one_over_root_2():
    pe = sinusoidal(2000, 64)
    np.testing.assert_allclose((pe ** 2).sum(axis=1), 32.0, rtol=0, atol=ATOL)
    np.testing.assert_allclose(np.sqrt((pe ** 2).mean(axis=1)), 1 / math.sqrt(2), rtol=0, atol=ATOL)


def test_the_longest_wavelength_at_d_512_is_2_pi_times_10000_to_the_510_over_512():
    lam = 2 * math.pi / omega(512, 1e4)
    assert abs(lam[0] - 2 * math.pi) < ATOL
    assert f'{lam[-1]:.3e}' == '6.061e+04'
    assert lam[-1] < 2 * math.pi * 1e4
    # GPT-2 小模型的位置表：1024 个位置、每个 768 维
    assert 1024 * 768 == 786_432


def test_sinusoidal_guards_on_both_sides():
    assert sinusoidal(1, 2, 1.0001).shape == (1, 2)
    for bad in (0, -1, 1.5):
        with pytest.raises(ValueError, match=f'the number of positions T must be a positive integer, got {bad}'):
            sinusoidal(bad, 32)
    for bad in (0, 3, 2.0):
        with pytest.raises(ValueError, match=f'd must be a positive even integer, got {bad}'):
            sinusoidal(4, bad)
    with pytest.raises(ValueError, match='the base b must be greater than 1, got 1'):
        sinusoidal(4, 32, 1)


def test_offset_matrix_moves_every_position_by_delta():
    pe = sinusoidal(200, 32)
    for delta in (0, 1, 7, 50, 120):
        M = offset_matrix(delta, 32)
        for m in (0, 3, 40, 79):
            np.testing.assert_allclose(M @ pe[m], pe[m + delta], rtol=0, atol=ATOL)
    # 第 0 对：(sin 1, cos 1) 从 (sin 0, cos 0) = (0, 1) 转过来，M_1 的第一行是 (cos 1, sin 1, 0, …)
    M1 = offset_matrix(1, 32)
    assert abs(M1[0, 0] - math.cos(1)) < ATOL and abs(M1[0, 1] - math.sin(1)) < ATOL
    assert abs(M1[1, 0] + math.sin(1)) < ATOL and abs(M1[1, 1] - math.cos(1)) < ATOL
    assert np.count_nonzero(np.abs(M1) > 0) == 64  # 16 个 2×2 块，块外都是 0
    # base 换一次
    pe100 = sinusoidal(20, 8, 100.0)
    np.testing.assert_allclose(offset_matrix(5, 8, 100.0) @ pe100[3], pe100[8], rtol=0, atol=ATOL)


def test_offset_matrix_is_a_rotation_that_only_depends_on_delta():
    M = offset_matrix(9, 32)
    np.testing.assert_allclose(M.T @ M, np.eye(32), rtol=0, atol=ATOL)
    np.testing.assert_allclose(offset_matrix(0, 32), np.eye(32), rtol=0, atol=ATOL)
    np.testing.assert_allclose(offset_matrix(4, 32) @ offset_matrix(5, 32), M, rtol=0, atol=ATOL)
    # 转置是往回转：M_Δ 的转置等于 M_{−Δ}，它把位置 m + Δ 送回 m
    np.testing.assert_allclose(M.T, offset_matrix(-9, 32), rtol=0, atol=ATOL)
    pe = sinusoidal(30, 32)
    np.testing.assert_allclose(M.T @ pe[20], pe[11], rtol=0, atol=ATOL)
    with pytest.raises(ValueError, match='d must be a positive even integer, got 5'):
        offset_matrix(1, 5)
    with pytest.raises(ValueError, match='the base b must be greater than 1, got 0.5'):
        offset_matrix(1, 32, 0.5)


def test_pe_cosine_is_the_mean_of_cos_over_pairs_and_only_depends_on_m_minus_n():
    w = omega(32, 1e4)
    for m, n in ((0, 5), (10, 15), (31, 36), (7, 7), (40, 3)):
        assert abs(pe_cosine(m, n, 32) - np.mean(np.cos((m - n) * w))) < ATOL
    assert abs(pe_cosine(3, 10, 32) - pe_cosine(25, 32, 32)) < ATOL
    assert abs(pe_cosine(10, 3, 32) - pe_cosine(3, 10, 32)) < ATOL  # 对 m − n 对称，分不出前后
    assert abs(pe_cosine(6, 6, 32) - 1) < ATOL
    assert abs(pe_cosine(0, 4, 4, 100.0) - (math.cos(4) + math.cos(0.4)) / 2) < ATOL
    # 守卫的两侧：位置 0 能过（上面），-1 和 1.5 报错，和 abs-position.ts 的 apPE 报一样的话
    for bad in (-1, 1.5):
        with pytest.raises(ValueError, match=f'the position must be a non-negative integer, got {bad}'):
            pe_cosine(bad, 0, 32)
        with pytest.raises(ValueError, match=f'the position must be a non-negative integer, got {bad}'):
            pe_cosine(0, bad, 32)


def test_projected_cosine_keeps_only_delta_for_matrices_that_commute_with_the_rotations_and_not_in_general():
    eye = np.eye(32)
    for m, n in ((0, 5), (12, 30)):
        assert abs(projected_cosine(m, n, eye, eye, 32) - pe_cosine(m, n, 32)) < ATOL
    # 按对分块、每块是 a·I + b·J（缩放加旋转）的矩阵和每个 M_Δ 都可交换：分数仍只看 m − n
    a = np.linspace(0.5, 2.0, 16)
    b = np.linspace(-0.3, 0.4, 16)
    A = np.zeros((32, 32))
    A[0::2, 0::2], A[0::2, 1::2], A[1::2, 0::2], A[1::2, 1::2] = np.diag(a), np.diag(b), np.diag(-b), np.diag(a)
    np.testing.assert_allclose(A @ offset_matrix(7, 32), offset_matrix(7, 32) @ A, rtol=0, atol=ATOL)
    assert abs(projected_cosine(2, 9, A, eye, 32) - projected_cosine(20, 27, A, eye, 32)) < ATOL
    # 随机投影：同一个偏移，换一个 m 余弦就变
    wq, wk = projections()
    assert abs(projected_cosine(0, 12, wq, wk, 32) - projected_cosine(8, 20, wq, wk, 32)) > 0.1
    # q 乘的是 W_Q、k 乘的是 W_K：对调以后不一样
    assert abs(projected_cosine(8, 20, wq, wk, 32) - projected_cosine(8, 20, wk, wq, 32)) > 0.01
    with pytest.raises(ValueError, match='the position must be a non-negative integer, got -2'):
        projected_cosine(-2, 0, wq, wk, 32)
    with pytest.raises(ValueError, match='the position must be a non-negative integer, got -2'):
        projected_cosine(0, -2, wq, wk, 32)


def test_learned_lookup_reads_rows_and_rejects_positions_past_the_table():
    table = np.arange(12.0).reshape(4, 3)
    assert learned_lookup(table, [0, 3]).tolist() == [[0, 1, 2], [9, 10, 11]]
    assert learned_lookup(table, np.array([[1], [2]])).shape == (2, 1, 3)
    assert learned_lookup(table, []).shape == (0, 3)
    # 表的最后一行能读，再往后一行报错，而不是裁到最后一行
    with pytest.raises(IndexError, match=r'positions must be in \[0, 3\], got 0 to 4'):
        learned_lookup(table, [0, 4])
    with pytest.raises(IndexError, match=r'positions must be in \[0, 3\], got -1 to 2'):
        learned_lookup(table, [-1, 2])
    with pytest.raises(ValueError, match='positions must be integers, got dtype float64'):
        learned_lookup(table, [1.0])


def test_projections_are_identity_plus_eps_times_centred_mulberry32_draws_wq_first_by_rows():
    r = mulberry32(2)
    u = [r() for _ in range(2 * 32 * 32)]
    wq, wk = projections()
    assert wq.shape == wk.shape == (32, 32)
    assert wq[0, 0] == 1 + 0.2 * (2 * u[0] - 1)
    assert wq[0, 1] == 0.2 * (2 * u[1] - 1)
    assert wq[1, 0] == 0.2 * (2 * u[32] - 1)
    assert wk[0, 0] == 1 + 0.2 * (2 * u[1024] - 1)
    assert wk[2, 5] == 0.2 * (2 * u[1024 + 69] - 1)
    i4, k4 = projections(4, 7, 0.0)
    assert i4.tolist() == np.eye(4).tolist() and k4.tolist() == np.eye(4).tolist()
    assert projections(2, 3, 1.0)[0][0, 0] == 2 * mulberry32(3)()
    for bad in (-0.1, math.nan):
        with pytest.raises(ValueError, match='the perturbation size must be a non-negative finite number'):
            projections(32, 2, bad)
    with pytest.raises(ValueError, match='d must be a positive even integer, got 3'):
        projections(3)


def test_figure_readouts_equal_the_typescript_ones():
    off = [figure_readouts(0, m) for m in range(32)]
    on = [figure_readouts(1, m) for m in range(32)]
    assert all((r['c0'], r['top'], r['gap'], r['sq']) == ('1.000', 0, '0.000', '16.000') for r in off)
    assert [r['c0'] for r in on] == C0
    assert [r['top'] for r in on] == TOP
    assert [r['gap'] for r in on] == GAP
    assert (off[3]['name'], off[3]['key'], on[3]['name'], on[3]['key'], on[3]['m']) == ('不投影', 'dot', '随机投影', 'proj', 3)
    # 不投影时每个 m 的曲线都一样：cos(Δ·ω_i) 对 16 对的平均
    w = omega(32, 1e4)
    for m in (0, 8, 31):
        np.testing.assert_allclose(figure_curve(0, m), [np.mean(np.cos(k * w)) for k in range(64)], rtol=0, atol=ATOL)
    # 没有读数挨着四舍五入的中点，最高点也没有几乎一样高的第二名
    worst, margin = 1.0, math.inf
    for m in range(32):
        c, ref = figure_curve(1, m), figure_curve(1, 0)
        gap = max(abs(x - y) for x, y in zip(c, ref))
        worst = min(worst, abs((c[0] * 1000) % 1 - 0.5), abs((gap * 1000) % 1 - 0.5))
        s = sorted(c, reverse=True)
        margin = min(margin, s[0] - s[1])
    assert worst > 0.03
    assert margin > 5e-5


def test_figure_guards_on_both_sides():
    assert len(figure_curve(1, 31)) == 64
    for bad in (2, -1, 0.5):
        with pytest.raises(ValueError, match=f'the projection switch is 0 or 1, got {bad}'):
            figure_curve(bad, 0)
    for bad in (32, -1, 2.5):
        with pytest.raises(ValueError, match=f'position {bad} out of range'):
            figure_curve(0, bad)
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/position-encoding/test_absolute_position.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'absolute_position'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/position-encoding/absolute_position.py`：

```python
"""绝对位置编码（absolute-position 的手撕）：sinusoidal 位置编码、平移矩阵 M_Δ、两个位置的余弦（投影前和投影后）、查可学习的位置表（NumPy）。

图的 TypeScript 孪生是 src/lib/abs-position.ts，figure_readouts 和它的 apReadouts 逐个对上。
"""
import math

import numpy as np

from mulberry32 import mulberry32

D, BASE, ROWS, DELTAS = 32, 10000.0, 32, 64  # 图的设定：嵌入 32 维（16 对）、base 10⁴、热图 32 行、曲线 64 个偏移
SEED, EPS = 2, 0.2  # 随机投影：W = I + ε(2u − 1)，u 来自 mulberry32(2)
PROJ_NAMES = ('不投影', '随机投影')
KEYS = ('dot', 'proj')


def _check_d(d):
    if not (isinstance(d, int) and d >= 2 and d % 2 == 0):
        raise ValueError(f'd must be a positive even integer, got {d}')


def _check_base(base):
    if not base > 1:
        raise ValueError(f'the base b must be greater than 1, got {base}')


def _check_pos(m):
    if not (isinstance(m, int) and m >= 0):
        raise ValueError(f'the position must be a non-negative integer, got {m}')


# @region:main
def sinusoidal(T, d, base=10000.0):
    # @step:1 第 i 对的角频率 ω_i = base^(−2i/d)，位置 0 到 T − 1 各转 m·ω_i
    if not (isinstance(T, int) and T >= 1):
        raise ValueError(f'the number of positions T must be a positive integer, got {T}')
    _check_d(d)
    _check_base(base)
    omega = base ** (-np.arange(0, d, 2) / d)
    angle = np.arange(T)[:, None] * omega[None, :]
    # @step:2 第 2i 维放 sin，第 2i + 1 维放 cos，一对挨着一对
    pe = np.empty((T, d))
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle)
    return pe  # @hl:pe


def offset_matrix(delta, d, base=10000.0):
    # @step:3 每一对一个 2×2 的块，PE_{m+Δ} = M_Δ PE_m，只看 Δ、不看 m
    _check_d(d)
    _check_base(base)
    omega = base ** (-2 * np.arange(d // 2) / d)
    c, s = np.cos(delta * omega), np.sin(delta * omega)
    M = np.zeros((d, d))
    # 💡 sin(a + b) = cos b·sin a + sin b·cos a，cos(a + b) = −sin b·sin a + cos b·cos a
    M[0::2, 0::2] = np.diag(c)
    M[0::2, 1::2] = np.diag(s)
    M[1::2, 0::2] = np.diag(-s)
    M[1::2, 1::2] = np.diag(c)
    return M


def pe_cosine(m, n, d, base=10000.0):
    # @step:4 两个位置编码本身的余弦，等于 cos((m − n)·ω_i) 对 d/2 对的平均
    _check_pos(m)
    _check_pos(n)
    pe = sinusoidal(max(m, n) + 1, d, base)
    return pe[m] @ pe[n] / (np.linalg.norm(pe[m]) * np.linalg.norm(pe[n]))  # @hl:dot


def projected_cosine(m, n, wq, wk, d, base=10000.0):
    # @step:5 位置加在输入上、先过 W_Q 和 W_K 再算余弦，一般就和 m 有关了
    _check_pos(m)
    _check_pos(n)
    pe = sinusoidal(max(m, n) + 1, d, base)
    q, k = wq @ pe[m], wk @ pe[n]
    return q @ k / (np.linalg.norm(q) * np.linalg.norm(k))  # @hl:proj


def learned_lookup(table, positions):
    # @step:6 可学习的位置表有 L 行，表外的位置没有参数
    positions = np.asarray(positions)
    if positions.size and not np.issubdtype(positions.dtype, np.integer):
        raise ValueError(f'positions must be integers, got dtype {positions.dtype}')
    L = table.shape[0]
    lo, hi = (positions.min(), positions.max()) if positions.size else (0, 0)
    # ⚠️ 不能裁到 L − 1 了事：那样位置 L、L + 1 …… 读到的全是同一行
    if lo < 0 or hi >= L:
        raise IndexError(f'positions must be in [0, {L - 1}], got {lo} to {hi}')
    return table[positions.astype(int)]
# @endregion


def projections(d=D, seed=SEED, eps=EPS):
    """W_Q、W_K = I + ε(2u − 1)，u 依次取自 mulberry32(seed)，先填 W_Q 再填 W_K，都按行；和 abs-position.ts 的 apProjections 一样。"""
    _check_d(d)
    if not (eps >= 0 and math.isfinite(eps)):
        raise ValueError(f'the perturbation size must be a non-negative finite number, got {eps}')
    rand = mulberry32(seed)

    def mat():
        return np.eye(d) + eps * np.array([[2 * rand() - 1 for _ in range(d)] for _ in range(d)])

    wq = mat()
    wk = mat()
    return wq, wk


def figure_curve(proj, m):
    """AbsPosExplorer 的曲线（d = 32、b = 10⁴）：Δ = 0 到 63 上 q_m 和 k_{m+Δ} 的余弦，和 apCurve 一样。"""
    if proj not in (0, 1):
        raise ValueError(f'the projection switch is 0 or 1, got {proj}')
    if not (isinstance(m, int) and 0 <= m < ROWS):
        raise ValueError(f'position {m} out of range')
    if proj == 0:
        return [pe_cosine(m, m + k, D, BASE) for k in range(DELTAS)]
    wq, wk = projections()
    return [projected_cosine(m, m + k, wq, wk, D, BASE) for k in range(DELTAS)]


def figure_readouts(proj, m):
    """AbsPosExplorer 的读数：和 src/lib/abs-position.ts 的 apReadouts 一样（三位小数写成字符串）。"""
    c = figure_curve(proj, m)
    ref = figure_curve(proj, 0)
    top = int(np.argmax(c))
    gap = max(abs(x - y) for x, y in zip(c, ref))
    sq = float(np.sum(sinusoidal(m + 1, D, BASE)[m] ** 2))
    return {'name': PROJ_NAMES[proj], 'key': KEYS[proj], 'm': m, 'c0': f'{c[0]:.3f}', 'top': top, 'gap': f'{gap:.3f}', 'sq': f'{sq:.3f}'}
```

`projections` 用和 `src/lib/abs-position.ts` 一样的 mulberry32（种子 2）、一样的顺序（先 $W_Q$ 后 $W_K$，按行）生成两个投影，测试逐个元素和 TypeScript 的写法对上；`learned_lookup` 遇到超出表的位置报错，不截断。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/position-encoding/test_absolute_position.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/position-encoding/test_absolute_position.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `12 passed`。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/position-encoding/test_absolute_position.py -o addopts= -q`，看到失败后恢复（先 `cp solutions/position-encoding/absolute_position.py .superpowers/sdd/13b-logs/bak/absolute_position.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/position-encoding/absolute_position.py`：

1. `omega = base ** (-np.arange(0, d, 2) / d)` 改成 `omega = base ** (np.arange(0, d, 2) / d)`（频率写成 $b^{2i/d}$）：`5 failed`
2. `omega = base ** (-np.arange(0, d, 2) / d)` 改成 `omega = base ** (-np.arange(0, d // 2) / d)`（指数里写成 $i/d$）：`6 failed`
3. `pe[:, 0::2] = np.sin(angle)` 改成 `pe[:, 0::2] = np.cos(angle)`（偶数维也放 cos）：`7 failed`
4. `pe[:, 1::2] = np.cos(angle)` 改成 `pe[:, 1::2] = np.sin(angle)`（奇数维也放 sin）：`7 failed`
5. `pe[:, 0::2] = np.sin(angle)` 改成 `pe[:, :d // 2] = np.sin(angle)`（sin 放在前一半，不交错）：`7 failed`
6. `angle = np.arange(T)[:, None] * omega[None, :]` 改成 `angle = np.arange(1, T + 1)[:, None] * omega[None, :]`（位置从 1 数起）：`2 failed`
7. `omega = base ** (-2 * np.arange(d // 2) / d)` 改成 `omega = base ** (-np.arange(d // 2) / d)`（平移矩阵的频率写成 $b^{-i/d}$）：`2 failed`
8. `M[0::2, 1::2] = np.diag(s)` 改成 `M[0::2, 1::2] = np.diag(-s)`（右上角的符号反了）：`3 failed`
9. `M[1::2, 0::2] = np.diag(-s)` 改成 `M[1::2, 0::2] = np.diag(s)`（左下角的符号反了）：`3 failed`
10. `    return M` 改成 `    return M.T`（返回转置，等于往回转）：`2 failed`
11. `raise IndexError(f'positions must be in [0, {L - 1}], got {lo} to {hi}')` 改成 `positions = np.clip(positions, 0, L - 1)`（超出的位置裁到表的两端，不报错）：`1 failed`
12. `if lo < 0 or hi >= L:` 改成 `if hi >= L:`（负的位置不拦）：`1 failed`
13. `if lo < 0 or hi >= L:` 改成 `if lo < 0 or hi > L:`（第 L 行也放过去）：`1 failed`
14. `if positions.size and not np.issubdtype(positions.dtype, np.integer):` 改成 `if False:`（不是整数的位置不拦）：`1 failed`
15. `return pe[m] @ pe[n] / (np.linalg.norm(pe[m]) * np.linalg.norm(pe[n]))  # @hl:dot` 改成 `return pe[m] @ pe[n]  # @hl:dot`（点积不除以长度）：`3 failed`
16. `q, k = wq @ pe[m], wk @ pe[n]` 改成 `q, k = wq @ pe[m], wq @ pe[n]`（k 也乘 W_Q）：`2 failed`
17. `q, k = wq @ pe[m], wk @ pe[n]` 改成 `q, k = pe[m] @ wq, pe[n] @ wk`（按行向量乘，等于乘上转置）：`2 failed`
18. `if not (isinstance(m, int) and m >= 0):` 改成 `if not (isinstance(m, int) and m >= -1):`：`1 failed`
19. `if not (isinstance(d, int) and d >= 2 and d % 2 == 0):` 改成 `if not (isinstance(d, int) and d >= 4 and d % 2 == 0):`：`2 failed`
20. `if not base > 1:` 改成 `if not base >= 1:`：`1 failed`
21. `if not (isinstance(T, int) and T >= 1):` 改成 `if not (isinstance(T, int) and T >= 0):`：`1 failed`
22. `return np.eye(d) + eps * np.array([[2 * rand() - 1 for _ in range(d)] for _ in range(d)])` 改成 `return np.eye(d) + eps * np.array([[rand() for _ in range(d)] for _ in range(d)])`（随机数不减去一半）：`3 failed`
23. 把 `    wq = mat()` 和下一行 `    wk = mat()` 对调（先填 W_K）：`3 failed`
24. `if not (eps >= 0 and math.isfinite(eps)):` 改成 `if not (eps > 0 and math.isfinite(eps)):`：`1 failed`
25. `top = int(np.argmax(c))` 改成 `top = int(np.argmin(c))`（读出最低点）：`1 failed`
26. `ref = figure_curve(proj, 0)` 改成 `ref = figure_curve(0, 0)`（总是和不投影的曲线比）：`1 failed`
27. `'gap': f'{gap:.3f}'` 改成 `'gap': f'{gap:.2f}'`：`1 failed`
28. `if proj not in (0, 1):` 改成 `if proj not in (0, 1, 2):`：`1 failed`
29. `if not (isinstance(m, int) and 0 <= m < ROWS):` 改成 `if not (isinstance(m, int) and 0 <= m <= ROWS):`：`1 failed`
30. `SEED, EPS = 2, 0.2` 改成 `SEED, EPS = 2, 0.25`：`2 failed`
31. `return [pe_cosine(m, m + k, D, BASE) for k in range(DELTAS)]` 改成 `return [pe_cosine(m, abs(m - k), D, BASE) for k in range(DELTAS)]`（k 取在 m − Δ）：`1 failed`
32. `sq = float(np.sum(sinusoidal(m + 1, D, BASE)[m] ** 2))` 改成 `sq = float(np.mean(sinusoidal(m + 1, D, BASE)[m] ** 2))`：`1 failed`

这些错和 Task 1 的单元测试抓的是同一套（频率的式子、sin 和 cos 的交错、位置从几数起），另外是平移矩阵的符号和转置、投影前后的余弦、可学习的表越界时截断、守卫的两侧和图的读数；TypeScript 和 Python 两边都查过。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/absolute-position.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'position-encoding/absolute-position/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['位置 m', '投影'] as const;
const LINES = {
  pe: 'return pe',
  dot: 'return pe[m] @ pe[n] / (np.linalg.norm(pe[m]) * np.linalg.norm(pe[n]))',
  proj: 'return q @ k / (np.linalg.norm(q) * np.linalg.norm(k))',
} as const;
const NB = '\u00a0';

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const READS = ['c0', 'top', 'gap', 'sq'] as const;
const reads = (fig: Locator) => Promise.all(READS.map((k) => fig.locator(`[data-v="${k}"]`).textContent()));
const top = (n: number) => `Δ${NB}=${NB}${n}`;

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; the position and the switch move the frame, the curves and the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.apx');
  // 名字写短（D190 以后放不下会换行）：每个滑块的轨道都要比 100 像素宽，名字只占一行（一行约 23px）
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：m = 8、不投影，实线和虚线重合
  await expect(slider(fig, '位置 m')).toHaveAttribute('aria-valuetext', '8');
  await expect(slider(fig, '投影')).toHaveAttribute('aria-valuetext', '不投影');
  await expect(box).toHaveAttribute('data-m', '8');
  await expect(box).toHaveAttribute('data-proj', '0');
  await expect(fig.locator('rect.apx__cell')).toHaveCount(1024);
  expect(await reads(fig)).toEqual(['1.000', top(0), '0.000', '16.000']);
  expect(await fig.locator('rect.apx__row').getAttribute('y')).toBe('45.5');
  const solid = () => fig.locator('polyline.apx__line:not(.apx__line--ref)').getAttribute('points');
  const dashed = () => fig.locator('polyline.apx__line--ref').getAttribute('points');
  expect(await solid()).toBe(await dashed());
  // 位置的两端：m = 31 和 m = 0，不投影时读数不变
  await slider(fig, '位置 m').press('End');
  await expect(slider(fig, '位置 m')).toHaveAttribute('aria-valuetext', '31');
  await expect(box).toHaveAttribute('data-m', '31');
  expect(await fig.locator('rect.apx__row').getAttribute('y')).toBe('114.5');
  expect(await reads(fig)).toEqual(['1.000', top(0), '0.000', '16.000']);
  expect(await solid()).toBe(await dashed());
  await slider(fig, '位置 m').press('Home');
  await expect(slider(fig, '位置 m')).toHaveAttribute('aria-valuetext', '0');
  expect(await fig.locator('rect.apx__row').getAttribute('y')).toBe('21.5');
  // 开关的两端：随机投影时 m = 0 的实线就是虚线，m = 8 时分开
  await slider(fig, '投影').press('End');
  await expect(slider(fig, '投影')).toHaveAttribute('aria-valuetext', '随机投影');
  await expect(box).toHaveAttribute('data-proj', '1');
  expect(await reads(fig)).toEqual(['0.691', top(0), '0.000', '16.000']);
  expect(await solid()).toBe(await dashed());
  await to(fig, '位置 m', 8);
  expect(await reads(fig)).toEqual(['0.764', top(12), '0.329', '16.000']);
  expect(await solid()).not.toBe(await dashed());
  expect(await fig.locator('circle.apx__top:not(.apx__swatch)').getAttribute('cx')).toBe('110');
  await slider(fig, '位置 m').press('End');
  expect(await reads(fig)).toEqual(['0.760', top(0), '0.128', '16.000']);
  await slider(fig, '投影').press('Home');
  await expect(slider(fig, '投影')).toHaveAttribute('aria-valuetext', '不投影');
  await expect(box).toHaveAttribute('data-proj', '0');
  expect(await reads(fig)).toEqual(['1.000', top(0), '0.000', '16.000']);
  expect(errors).toEqual([]);
});

/** 指着一条曲线：折线的包围盒不贴着线，所以按坐标点在第 30 个点上 */
async function pointAtCurve(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const p = (el as SVGPolylineElement).points.getItem(30);
    const m = (el as SVGPolylineElement).getScreenCTM()!;
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('apx__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  /** 每个 key 在图里挂了几个元素（proj 要先打开开关）：热图一组和平方和的读数、曲线一组和第一行读数；最后一项是图例的透明度 */
  const CASES = [
    ['pe', 0, 2, '0.25'],
    ['dot', 0, 2, '1'],
    ['proj', 1, 2, '1'],
    ['proj', 0, 0, '0.25'],
  ] as const;
  for (const [key, proj, n, legend] of CASES) {
    const fig = await open(page);
    if (proj) await slider(fig, '投影').press('End');
    await expect(fig.locator('.apx__key'), key).toHaveCSS('opacity', '1');
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), `${key} ${proj}`).toHaveCount(n);
    await expect(page.locator('[data-hl-on]'), `${key} ${proj}`).toHaveCount(n + 1);
    // 图例没有 key：讲的是曲线，曲线点亮时不变淡，别的点亮时变淡
    await expect(fig.locator('.apx__key'), `${key} ${proj}`).toHaveCSS('opacity', legend);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着热图（落到透明的矩形上），亮的是 sinusoidal 的 return
  await point(fig.locator('rect.apx__hit'), mobile);
  await expect(lit).toContainText(LINES.pe);
  await pointAtCurve(page, fig.locator('polyline.apx__hitline').nth(1), mobile);
  await expect(lit).toContainText(LINES.dot);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(fig.locator('.apx__row-read[data-hl="pe"]'), mobile);
  await expect(lit).toContainText(LINES.pe);
  await slider(fig, '投影').press('End');
  await pointAtCurve(page, fig.locator('polyline.apx__hitline').nth(1), mobile);
  await expect(lit).toContainText(LINES.proj);
  // 格子、框、线、圆点、网格、图例和字都不接指针：格子的中间落到的是透明的矩形
  const b = (await fig.locator('rect.apx__cell').nth(500).boundingBox())!;
  const at = await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [b.x + b.width / 2, b.y + b.height / 2]);
  expect(at).toBe('apx__hit');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.apx__cell', 'rect.apx__frame', 'rect.apx__row', 'line.apx__grid', 'polyline.apx__line', 'circle.apx__top', 'line.apx__swatch', 'text.apx__name', 'text.apx__rowname', 'text.apx__tick', 'text.apx__ytick', 'text.apx__mlabel'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the 手撕 of the page, the page has five questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/position-encoding/absolute_position.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def sinusoidal(T, d, base=10000.0):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前 sinusoidal 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(code).toContainText('def learned_lookup(table, positions):');
  for (const t of ['def figure_readouts', 'def figure_curve', 'def projections', 'def _check_d']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="abspos-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of ['读数一直是「最多相差 0.000」', '最多相差 0.329', '余弦是 0.764', '最多相差 0.128 到 0.329']) await expect(body, s).toContainText(s);
  await expect(page.locator('#interview .qi[data-qid="abspos-calc"]')).toContainText('6.06');
  await expect(page.locator('#interview .qi[data-qid="abspos-calc"]')).toContainText('786,432');
  await expect(page.locator('#interview .qi[data-qid="abspos-shift"]')).toContainText('见「RoPE 旋转位置编码」那一页。');
  const article = page.locator('.prose');
  await expect(article).toContainText('RoPE 本身见「RoPE 旋转位置编码」那一页；嵌入为什么要乘上');
  await expect(article).toContainText('见「Weight Tying 与 Embedding 设计」那一页。');
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['6.06 × 10⁴', '786,432', '4.92 / 4.92']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  await expect(article).not.toContainText('2607.18759');
  await expect(page.locator('#overview')).not.toContainText('2607.18759');
  await expect(page.locator(FIG)).not.toContainText('2607.18759');
  await expect(page.locator('#interview')).toContainText('2607.18759');
});

test('the cells and the solid line take the accent and the dashed line the muted colour of their legend swatches, and pointing at a group outlines it in --link-hl without stroking the cells, shades its readout row and dims the rest (the legend only while the heatmap is lit), in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'opacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    // 主题在加载时定，所以换了配色要重新打开页面
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const muted = await tokenColor(page, '--viz-muted');
    const cell = fig.locator('rect.apx__cell').nth(1);
    const solid = fig.locator('.apx__curves polyline.apx__line:not(.apx__line--ref)');
    const dashed = fig.locator('.apx__curves polyline.apx__line--ref');
    expect(await style(cell, 'fill'), scheme).toBe(accent);
    expect(await style(solid, 'stroke'), scheme).toBe(accent);
    expect(await style(dashed, 'stroke'), scheme).toBe(muted);
    await expect(dashed, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    // 图例的实线、虚线和圆点和图里的一样，字也是对的那一个的
    const sw = fig.locator('.apx__key line.apx__swatch');
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).stroke)), scheme).toEqual([accent, muted]);
    expect(await sw.evaluateAll((els) => els.map((el) => getComputedStyle(el).strokeDasharray)), scheme).toEqual(['none', '4px, 3px']);
    await expect(fig.locator('.apx__key text')).toHaveText(['位置 m 的曲线', 'm = 0 的曲线', '实线的最高点']);
    expect(await style(fig.locator('.apx__key circle.apx__swatch'), 'fill'), scheme).toBe(accent);
    expect(await style(fig.locator('[data-v="gap"]'), 'color'), scheme).toBe(accent);
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const heat = fig.locator('.apx__heat');
    const curves = fig.locator('.apx__curves');
    const row = (key: string) => fig.locator(`.apx__row-read[data-hl="${key}"]`);
    await expect(row('pe'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(curves, scheme).toHaveCSS('opacity', '1');
    // 真的用指针指着热图：框描 2.5px 的 --link-hl，格子不描边（描了就连成一片），透明的矩形没有边、照样接指针，
    // 平方和那一行有底色，曲线一组和图例变淡
    const hit = heat.locator('rect.apx__hit');
    await point(hit, mobile);
    await expect(heat, scheme).toHaveAttribute('data-hl-on', '');
    await expect(cell, scheme).toHaveCSS('stroke', 'none');
    expect(await style(cell, 'fill'), scheme).toBe(accent);
    await expect(heat.locator('rect.apx__frame'), scheme).toHaveCSS('stroke', hl);
    await expect(heat.locator('rect.apx__frame'), scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(hit, scheme).toHaveCSS('stroke', 'none');
    await expect(hit, scheme).toHaveCSS('fill', CLEAR);
    await expect(hit, scheme).toHaveCSS('pointer-events', 'all');
    await expect(row('pe'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('dot'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(curves, scheme).toHaveCSS('opacity', '0.25');
    await expect(fig.locator('.apx__key'), scheme).toHaveCSS('opacity', '0.25');
    // 指着实线：两条线变成 2.5px 的 --link-hl（虚线仍是虚的），圆点填 --link-hl，透明的粗线 12px 宽、只在描边上接指针，
    // 第一行读数有底色，热图一组变淡，讲这两条线的图例不变淡
    const hitline = curves.locator('polyline.apx__hitline').nth(1);
    await pointAtCurve(page, hitline, mobile);
    await expect(curves, scheme).toHaveAttribute('data-hl-on', '');
    await expect(solid, scheme).toHaveCSS('stroke', hl);
    await expect(solid, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(dashed, scheme).toHaveCSS('stroke', hl);
    await expect(dashed, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    await expect(curves.locator('circle.apx__top'), scheme).toHaveCSS('fill', hl);
    await expect(hitline, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hitline, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hitline, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(row('dot'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('pe'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(heat, scheme).toHaveCSS('opacity', '0.25');
    await expect(fig.locator('.apx__key'), scheme).toHaveCSS('opacity', '1');
  }
});

/** 出了画板的字、压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.apx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    const texts = [...svg.querySelectorAll<SVGTextElement>('text')];
    for (const t of texts) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const boxes = texts.map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of boxes.entries())
      for (const [nb, b] of boxes.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`${na} 压住 ${nb}`);
    return out;
  });
}

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another at any position with either switch state', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.apx__ytick')).toHaveText(['0', '8', '16', '24', '31', '1', '0.5', '0']);
  await expect(fig.locator('text.apx__tick')).toHaveText(['0', '8', '16', '24', '31', '0', '16', '32', '48', '63']);
  await expect(fig.locator('text.apx__rowname')).toHaveText(['位置', '维度', '余弦', 'Δ']);
  for (const p of [0, 1]) {
    await to(fig, '投影', p);
    for (const m of [0, 1, 8, 16, 30, 31]) {
      await to(fig, '位置 m', m);
      await expect(fig.locator('.apx')).toHaveAttribute('data-m', String(m));
      expect(await stray(fig), `proj ${p} m ${m}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('every related page lists it back, rope and chat-template point here, and it is the first page of the module', async ({ page }) => {
  const TITLE = '「绝对位置编码：sinusoidal 与可学习的位置嵌入」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['rope']);
  for (const p of related) {
    await page.goto(`position-encoding/${p}/`);
    await expect(page.locator('#related a[href$="position-encoding/absolute-position/"]'), p).toHaveCount(1);
  }
  await page.goto('position-encoding/rope/');
  await expect(page.locator('.prose')).toContainText(`（1706.03762 的 sinusoidal，或者可学习的位置嵌入，见${TITLE}）`);
  await page.goto('sft-peft/chat-template/');
  await expect(page.locator('.prose')).toContainText(`这种位置嵌入见${TITLE}）`);
  await page.goto('position-encoding/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['absolute-position', 'rope', 'rope-interpolation', 'rope-base-length', 'partial-rope']);
  await expect(page.locator('article[data-topic="absolute-position"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「位置编码」卡片：5 个知识点、28 道题
  await page.goto('');
  await expect(page.locator('a[data-module="position-encoding"]')).toContainText('5 个知识点 · 28 题');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/absolute-position.spec.ts`
Expected：`124 page(s) built`；`12 failed`（6 个测试 × 2 个项目，页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/position-encoding/absolute-position.mdx`（`updated` 换成实施当天）：

````markdown
---
title: 绝对位置编码：sinusoidal 与可学习的位置嵌入
module: position-encoding
order: 1
summary: 不带 mask 的 self-attention 看不出 token 的顺序。最早的办法是把一个只和位置有关的向量加到 token 嵌入上：原始 Transformer 用固定的 sinusoidal，GPT-2 一类的模型用学出来的位置表。sinusoidal 的两个位置之间只差一个按偏移旋转的矩阵，两个位置编码的点积只看偏移；可它加在投影之前，过了 query、key 的投影以后分数又和绝对位置有关，这是 RoPE 把旋转挪到投影之后的原因。学出来的表只有训练时的那么多行，更长的位置没有参数。
keyPoints:
  - 'sinusoidal（1706.03762 §3.5）：第 $2i$ 维是 $\sin(m\omega_i)$、第 $2i+1$ 维是 $\cos(m\omega_i)$，$\omega_i = 10000^{-2i/d}$，论文说波长从 $2\pi$ 到 $10000\cdot2\pi$ 成等比；和 token 嵌入相加，两者都是 $d$ 维。'
  - '$PE_{m+\Delta} = M_\Delta PE_m$，$M_\Delta$ 按对分块、每块是转 $\Delta\omega_i$ 的旋转，只看偏移；所以 $PE_m^\top PE_n = \sum_i \cos\big((m-n)\omega_i\big)$ 只看 $m - n$。论文只说「假设」这能让模型容易学会按相对位置注意，没有给证明。'
  - '位置加在输入上时，$q_m^\top k_n$ 展开成内容–内容、内容–位置、位置–内容、位置–位置四项，中间两项带着单个位置的编码，最后一项也只在 $W_Q^\top W_K$ 和所有 $M_\Delta$ 可交换时才只看 $m - n$；RoPE 把旋转放到 $W_Q$、$W_K$ 之后，分数才只看相对位置。'
  - '可学习的位置表是 $L \times d$ 的参数（GPT-2 小模型是 $1024 \times 768 = 786{,}432$ 个），表外的位置没有参数：`transformers` v5.27.1 的 GPT-2 前向不检查长度，位置下标到 1024 时 CPU 上的 PyTorch 直接报 `IndexError`。'
  - '1706.03762 从 v2 起写了两种做法的对比：Transformer base 换成学出来的位置表，newstest2013 英德开发集上困惑度一样是 4.92，`BLEU` 25.7 对 25.8（表 3 的 E 行）；选 sinusoidal 是因为它「可能」外推。ALiBi 的论文（2108.12409 v2 §2.1）说 sinusoidal 在实际中只能外推到比训练长度多几十个 token。'
stats:
  - { value: "6.06 × 10⁴", label: "d = 512、base 10⁴ 时 sinusoidal 最长的波长 2π·10000^(510/512)" }
  - { value: "786,432", label: "GPT-2 小模型的位置表 1024 × 768 的参数量" }
  - { value: "4.92 / 4.92", label: "Transformer base 用 sinusoidal 和学出来的位置表时 newstest2013 开发集的困惑度（1706.03762 v7 表 3）" }
questions:
  - id: abspos-why
    type: 概念
    q: self-attention 为什么需要位置编码？decoder 有因果 mask 时还需要吗？
    a: |
      - **排列等变。** 不带 mask 的 self-attention 里，每个位置的输出是所有 value 的加权和，权重只看 query 和 key 的内容。把输入的 token 打乱，输出就按同样的方式打乱，每个 token 自己得到的结果不变；前馈层、LayerNorm 都逐个位置算，也不看顺序。所以没有位置信息时，「狗咬人」和「人咬狗」里每个词的表示一样。
      - **原始 Transformer 的做法。** 1706.03762 §3.5 说模型没有循环、也没有卷积，要用到顺序就得注入相对或绝对位置的信息；做法是把位置编码加到编码器和解码器最底层的输入嵌入上，位置编码和嵌入一样是 $d_{\text{model}}$ 维，才能相加。
      - **因果 mask 本身会泄露顺序。** 位置 $m$ 只能看前 $m + 1$ 个 token，同样的内容在不同的位置上算出的结果不一样。最简单的例子是所有 token 都一样时，位置 $m$ 的注意力平均分给 $m + 1$ 个 token。Kazemnejad 等（2305.19466）§5.1 的定理 1 说，不加位置编码时第一层就能从这种不对称里在隐状态中恢复出绝对位置。
      - **还要不要加。** 同一篇论文在一组推理和数学的合成任务上比较（约 1.07 亿参数的 decoder、每个任务从头训练、训练样本最长 $L = 20$、测到 $2L$、看答案完全对上的比例），不加位置编码的模型长度泛化反而最好，ALiBi、RoPE 和 sinusoidal 都不适合这些任务上的长度泛化。这是小模型、合成任务上的结论。
  - id: abspos-shift
    type: 概念
    q: 推导 sinusoidal 的平移性质 $PE_{m+\Delta} = M_\Delta PE_m$，为什么两个位置编码的点积只看 $m - n$？加到输入上、过了 $W_Q$、$W_K$ 以后还是这样吗？
    a: |
      - **一对维度。** 第 $i$ 对是 $(\sin m\omega_i, \cos m\omega_i)$。记 $\alpha = m\omega_i$、$\delta = \Delta\omega_i$、$c = \cos\delta$、$s = \sin\delta$，和角公式给出

        $$
        \begin{aligned}
        \sin(\alpha + \delta) &= c\sin\alpha + s\cos\alpha \\
        \cos(\alpha + \delta) &= -s\sin\alpha + c\cos\alpha
        \end{aligned}
        $$

        也就是乘上 $2\times2$ 的块 $\begin{pmatrix} c & s \\ -s & c \end{pmatrix}$，把 $d/2$ 个这样的块放在对角线上就是 $M_\Delta$。它只看 $\Delta$、不看 $m$，而且是正交矩阵：$M_\Delta^\top = M_{-\Delta}$，$M_a M_b = M_{a+b}$。1706.03762 §3.5 只说「假设」这能让模型容易学会按相对位置注意，因为 $PE_{pos+k}$ 能写成 $PE_{pos}$ 的线性函数，没有写出这个矩阵。
      - **点积。** 每一对贡献 $\sin m\omega_i \sin n\omega_i + \cos m\omega_i \cos n\omega_i = \cos\big((m-n)\omega_i\big)$，所以 $PE_m^\top PE_n = \sum_i \cos\big((m-n)\omega_i\big)$，只看 $m - n$；它对 $m - n$ 是偶函数，分不出谁在前面。
      - **过了投影。** 输入是 $x_m = e_m + PE_m$（$e_m$ 是 token 嵌入）。记 $A = W_Q^\top W_K$，

        $$
        \begin{aligned}
        q_m^\top k_n ={}& e_m^\top A\, e_n \\
        &+ e_m^\top A\, PE_n \\
        &+ PE_m^\top A\, e_n \\
        &+ PE_m^\top A\, PE_n
        \end{aligned}
        $$

        中间两项里只有一个位置的编码，和绝对位置有关。最后一项写成 $PE_0^\top M_m^\top A\, M_n PE_0$，只有 $A$ 和所有的 $M_\Delta$ 都可交换时（比如它也按对分块、每块是缩放加旋转）才等于 $PE_0^\top A\, M_{n-m} PE_0$、只看 $n - m$，一般的 $W_Q$、$W_K$ 做不到。本页「图示」一节打开「随机投影」时就是这种情况。
      - **RoPE 的做法。** 把旋转挪到投影之后：$q_m = R_m W_Q x_m$、$k_n = R_n W_K x_n$，$q_m^\top k_n = x_m^\top W_Q^\top R_{n-m} W_K\, x_n$，不管 $W_Q$、$W_K$ 是什么，位置都只以 $n - m$ 的形式出现，见「RoPE 旋转位置编码」那一页。
  - id: abspos-compare
    type: 对比
    q: 对照本页「图示」一节，sinusoidal、可学习的位置表和 RoPE 三种做法，位置分别从哪里进来？$q^\top k$ 和什么有关？能不能用到训练时没见过的位置？
    a: |
      - **sinusoidal。** 固定的函数、没有参数，加在输入上。任何位置都算得出编码；两个位置编码本身的点积只看偏移，过了投影就不再只看偏移。算得出不等于能外推：ALiBi 的论文（2108.12409 v2 §2.2 和附录表 2）用 16 层、1024 维、8 个头的语言模型在 `WikiText-103` 上按 $L = 512$ 训练，验证集的困惑度在 $L + 20$ 以内还在变好、到 $L + 50$ 持平，再长就变差，长度 512 时 20.05，1012 时 43.54，15512 时 406.01。
      - **可学习的位置表。** $L \times d$ 的参数，和模型一起训练。`BERT`（1810.04805）v2 的附录 A.2 说前 90% 的步数用长度 128 的序列、最后 10% 用 512，「为了学到位置嵌入」；GPT-2 把上下文从 512 加到 1024（论文 §2.3）。表外的位置没有参数，ALiBi 的论文的脚注说这种做法没有办法编码大于 $L$ 的位置。效果上，1706.03762 v2 起的表 3 E 行把 Transformer base 的 sinusoidal 换成学出来的表，newstest2013 英德开发集的困惑度一样是 4.92，`BLEU` 25.7 对 25.8，论文说结果几乎一样；表里每种只有一个数，没有给误差。
      - **RoPE。** 不加在输入上，在投影之后按位置旋转 $q$、$k$，分数只看相对位置；任何位置都算得出，能外推多远是另一回事，见「RoPE 插值：PI、NTK-aware、YaRN 与 LongRoPE」那一页。
      - **在图上看。** 「不投影」时曲线就是两个 sinusoidal 编码本身的余弦：把位置 $m$ 从 0 拖到 31，实线一直和虚线重合，读数一直是「最多相差 0.000」，最高点一直在 $\Delta = 0$。打开「随机投影」，$q$、$k$ 先乘上 $W_Q$、$W_K$ 再算余弦，相当于位置加在输入上以后过了投影；把 $m$ 拖回 8，实线和虚线最多相差 0.329，$\Delta = 0$ 处的余弦是 0.764，最高点跑到 $\Delta = 12$；$m$ 取 1 到 31 时最多相差 0.128 到 0.329。RoPE 在投影之后才转，内容不变时分数像「不投影」那样不随 $m$ 变。热图的每一行都是按公式算出来的，换成学出来的表，第 $L$ 行以后就没有了。
      - **追问：学出来的绝对位置为什么外推不了，除了表外没有参数？** 2026 年的 2607.18759（3 位作者，只看了摘要）：摘要说，在一个只考按固定偏移取回 token 的小任务上，差别来自训练出的 head 的隐式偏好。摘要说，RoPE 让注意力的 logit 只是相对偏移的函数，训练长度上学到的选择规则在更长的长度上原样重现；摘要说学出来的绝对位置让训练范围外的位置不受约束，训练出的 head 钉在训练范围里的一个固定的绝对位置上。摘要还说这些现象能迁移到一个在完整的长度泛化任务上训练的多层多头 Transformer；摘要没有给模型的规模。
  - id: abspos-calc
    type: 计算
    q: $d = 512$、base $10^4$ 时 sinusoidal 最短和最长的波长各是多少？GPT-2 小模型的位置表有多少参数？位置编码和 token 嵌入的量级怎样比？
    a: |
      - **波长。** 第 $i$ 对的波长 $\lambda_i = 2\pi/\omega_i = 2\pi\cdot10000^{2i/d}$。最短的是 $i = 0$：$2\pi \approx 6.28$。最长的是 $i = d/2 - 1 = 255$：$2\pi\cdot10000^{510/512} = 2\pi\cdot10^{3.984} \approx 6.06\times10^4$，比论文说的上限 $10000\cdot2\pi \approx 6.28\times10^4$ 小一点，因为指数最大是 $(d-2)/d$。
      - **位置表的参数。** GPT-2 小模型有 1024 个位置、每个 768 维（`openai-community/gpt2` 的配置里 `n_positions` 是 1024、`n_embd` 是 768），位置表是 $1024\times768 = 786{,}432$ 个参数。整个模型的参数怎样逐项数，见「参数量与 FLOPs（6ND）」那一页。
      - **量级。** sinusoidal 每一对的平方和是 $\sin^2 + \cos^2 = 1$，所以每个位置的编码平方和是 $d/2$、每维的均方根是 $1/\sqrt2$，不随位置变（本页「图示」一节的第三行读数，$d = 32$ 时总是 16）。原始 Transformer 把嵌入乘上 $\sqrt{d_{\text{model}}}$ 以后再加位置编码，两者的量级怎样对上，见「Weight Tying 与 Embedding 设计」那一页。
  - id: abspos-code
    type: 手撕
    q: 手撕：sinusoidal 位置编码和平移矩阵 $M_\Delta$，再写一个查可学习位置表的函数，位置超出表的时候报错。
    a: |
      - **代码。**

        ```python
        import numpy as np

        def sinusoidal(T, d, base=10000.0):
            omega = base ** (-np.arange(0, d, 2) / d)
            angle = np.arange(T)[:, None] * omega[None, :]
            pe = np.empty((T, d))
            pe[:, 0::2] = np.sin(angle)
            pe[:, 1::2] = np.cos(angle)
            return pe

        def offset_matrix(delta, d, base=10000.0):
            omega = base ** (-np.arange(0, d, 2) / d)
            c, s = np.cos(delta * omega), np.sin(delta * omega)
            M = np.zeros((d, d))
            M[0::2, 0::2], M[0::2, 1::2] = np.diag(c), np.diag(s)
            M[1::2, 0::2], M[1::2, 1::2] = np.diag(-s), np.diag(c)
            return M

        def learned_lookup(table, positions):
            positions = np.asarray(positions)
            if positions.size and positions.max() >= len(table):
                raise IndexError('position past the table')
            return table[positions]
        ```

      - **要点。** 指数是 $-2i/d$，$i$ 是对的下标，`np.arange(0, d, 2)` 正好是 $2i$；偶数维放 $\sin$、奇数维放 $\cos$，一对挨着一对；$M_\Delta$ 每块第一行是 $(c, s)$、第二行是 $(-s, c)$，写反了就是往回转；位置表不能把超出的位置裁到最后一行，那样所有更长的位置读到的是同一个向量。
      - **怎样验证。** 位置 0 的编码是 $(0, 1, 0, 1, \dots)$；对多组 $m$、$\Delta$ 检查 $M_\Delta PE_m = PE_{m+\Delta}$，$M_\Delta$ 正交、$M_\Delta^\top = M_{-\Delta}$；两个位置编码的点积等于 $\sum_i\cos\big((m-n)\omega_i\big)$；每一行的平方和是 $d/2$；表的最后一行能读，再往后一行报错。
papers:
  - { title: "Attention Is All You Need", arxiv: "1706.03762", year: 2017 }
  - { title: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", arxiv: "1810.04805", year: 2018 }
  - { title: "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation", arxiv: "2108.12409", year: 2021 }
  - { title: "The Impact of Positional Encoding on Length Generalization in Transformers", arxiv: "2305.19466", year: 2023 }
  - { title: "Relative Positions Generalize, Absolute Positions Memorize: An Implicit-Bias Account of Length Generalization in Attention", arxiv: "2607.18759", year: 2026 }
related: [rope]
reviewed: false
updated: 2026-12-20
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import AbsPosExplorer from '@/components/viz/AbsPosExplorer';

## 直觉

self-attention 本身看不出顺序：每个位置的输出是 value 的加权和，权重只看 query 和 key 的内容，把输入的 token 打乱，输出也只是跟着打乱。最早的办法是给每个位置一个向量，加到这个位置的 token 嵌入上。一种是固定的 sinusoidal：每一对维度按一个频率转圈，第 0 对转得最快，往后的对频率成等比地变慢。另一种是可学习的位置表，每个位置一行参数，和模型一起训练。

<mark>sinusoidal 的好处是两个位置之间只差一个旋转：$PE_{m+\Delta} = M_\Delta PE_m$，所以两个位置编码的点积只看偏移 $\Delta$。可是它加在 $W_Q$、$W_K$ 之前，投影一搅，注意力分数又和绝对位置有关；RoPE 把同样的旋转挪到投影之后，分数才只看相对位置。</mark>学出来的位置表没有这种结构，也只有训练时的那么多行。

RoPE 本身见「RoPE 旋转位置编码」那一页；嵌入为什么要乘上 $\sqrt d$ 再和位置编码相加，见「Weight Tying 与 Embedding 设计」那一页。

## 图示

<AbsPosExplorer client:visible />

上面的热图是位置 0 到 31 的编码，一行一个位置：左边几列（频率高的对）随位置一格一格地变，右边几列（频率低的对）在这 32 个位置里几乎不变，波长从第 0 对的 $2\pi$ 涨到第 15 对的 $2\pi\cdot10^{3.75} \approx 3.5\times10^4$。下面的实线是位置 $m$ 和 $m + \Delta$ 的余弦，默认 $m = 8$、不投影：曲线从 $\Delta = 0$ 的 1 起伏着往下走，拖动 $m$ 时它一动不动，始终和 $m = 0$ 的虚线重合。打开「随机投影」，$q$、$k$ 先各乘上一个固定的矩阵再算余弦，实线马上离开虚线（$m = 8$ 时最多相差 0.329），最高点也不再在 $\Delta = 0$。

<Callout type="warn">

热图和「不投影」的曲线按嵌入 $d = 32$ 维、$b = 10^4$ 精确算出。「随机投影」的 $W_Q$、$W_K$ 是单位阵加上 0.2 乘上 $[-1, 1)$ 里的随机数（固定种子），只是示意：训练出来的矩阵不是这样，这条曲线只说明一般的矩阵会让分数和 $m$ 有关，不说明真实的模型里差多少。

</Callout>

## 推导

**记号。** $d$ 是嵌入的维数（偶数），$i = 0, \dots, d/2 - 1$ 是对的下标；$m$、$n$ 是位置，$\Delta$ 是偏移；$b$ 是 base（原论文取 $10^4$），$\omega_i = b^{-2i/d}$ 是第 $i$ 对的角频率，$\lambda_i = 2\pi/\omega_i$ 是它的波长。$PE_m$ 是位置 $m$ 的 $d$ 维编码，$e_m$ 是位置 $m$ 上的 token 嵌入，$x_m = e_m + PE_m$ 是这一层的输入；$W_Q$、$W_K$ 是 query 和 key 的投影，$q_m = W_Q x_m$、$k_n = W_K x_n$，$A = W_Q^\top W_K$；$M_\Delta$ 是平移矩阵，$R_m$ 是 RoPE 在位置 $m$ 的旋转矩阵。可学习的位置表 $P$ 有 $L$ 行，第 $m$ 行是 $P_m$。

**sinusoidal。** 第 $i$ 对维度（1706.03762 §3.5，论文写作 $\sin(pos/10000^{2i/d_{\text{model}}})$）：

$$
\begin{aligned}
PE_{m,2i} &= \sin(m\,\omega_i) \\
PE_{m,2i+1} &= \cos(m\,\omega_i)
\end{aligned}
$$

**平移。** 和角公式给出 $PE_{m+\Delta} = M_\Delta PE_m$，$M_\Delta$ 按对分块，第 $i$ 块是

$$
\begin{pmatrix} \cos\Delta\omega_i & \sin\Delta\omega_i \\ -\sin\Delta\omega_i & \cos\Delta\omega_i \end{pmatrix}
$$

**点积。** $PE_m^\top PE_n = \sum_i \cos\big((m-n)\,\omega_i\big)$，除以 $\lVert PE_m\rVert\,\lVert PE_n\rVert = d/2$ 就是图里「不投影」的余弦。

**过了投影。** $q_m^\top k_n = x_m^\top A\, x_n$ 展开成内容–内容、内容–位置、位置–内容、位置–位置四项；位置–位置那一项是 $PE_0^\top M_m^\top A\, M_n PE_0$，$A$ 和 $M_\Delta$ 不可交换时就和 $m$ 有关。RoPE 换成 $q_m = R_m W_Q x_m$、$k_n = R_n W_K x_n$，得到 $q_m^\top k_n = x_m^\top W_Q^\top R_{n-m} W_K\, x_n$。

**可学习的位置表。** $x_m = e_m + P_m$，$P \in \mathbb{R}^{L\times d}$；$m \ge L$ 时 $P_m$ 不存在。

## 手撕

NumPy，本页的手撕题。`sinusoidal` 是 $T$ 个位置（0 到 $T - 1$）的编码，`offset_matrix` 是平移矩阵 $M_\Delta$，`pe_cosine`、`projected_cosine` 是投影前、后两个位置的余弦，`learned_lookup` 查可学习的位置表。守卫用到文件开头的 `_check_d`、`_check_base`、`_check_pos`（$d$ 是正偶数、base 大于 1、位置是非负整数），只用 `numpy`。

<AnnotatedCode src="position-encoding/absolute_position.py" region="main" />

测试（`solutions/position-encoding/test_absolute_position.py`）核对：偶数维是 $\sin(m\omega_i)$、奇数维是 $\cos(m\omega_i)$，位置 0 是 $(0, 1, 0, 1, \dots)$，换 $d$ 和 base 也对；每一行的平方和是 $d/2$；$d = 512$ 时最长的波长是 $6.061\times10^4$；$M_\Delta PE_m = PE_{m+\Delta}$，$M_\Delta$ 正交、$M_0 = I$、$M_a M_b = M_{a+b}$、转置等于 $M_{-\Delta}$；两个位置编码的余弦等于 $\cos\big((m-n)\omega_i\big)$ 的平均、只看 $m - n$；投影矩阵和所有 $M_\Delta$ 可交换时余弦仍只看 $m - n$，随机投影时不是；位置表最后一行能读、再往后一行和负的位置报错、不是整数的位置报错；守卫的两侧；图里的读数和 `src/lib/abs-position.ts` 逐个对上。
````

「推导」一节的平移矩阵 $M_\Delta$ 和「为什么过了 $W_Q$、$W_K$ 就不再只看 $m - n$」是本页自己推的，1706.03762 §3.5 只说了「对任意固定的偏移，$PE_{pos+k}$ 能表示成 $PE_{pos}$ 的线性函数」；页面照这样写，不把推导挂到论文上。

- [ ] **Step 9: rope、chat-template、partial-rope 的 spec、README**

先建页面再改 rope 的 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。

`src/content/topics/position-encoding/rope.mdx`，rope 的 `related`（13a 的 Task 6 写的这一行）：

原文：

```yaml
related: [attention-variants, attention-basics, rope-interpolation, partial-rope]
```

改成：

```yaml
related: [attention-variants, attention-basics, rope-interpolation, partial-rope, absolute-position]
```

`src/content/topics/position-encoding/rope.mdx`，「直觉」一节第二段的括号（13a 的 Task 6 写的这一句）：

原文：

```markdown
（1706.03762 的 sinusoidal，或者可学习的位置嵌入）
```

改成：

```markdown
（1706.03762 的 sinusoidal，或者可学习的位置嵌入，见「绝对位置编码：sinusoidal 与可学习的位置嵌入」那一页）
```

`src/content/topics/sft-peft/chat-template.mdx`，「推导」一节「打包为什么和单独算一样」那一段的括号（只加正文的指针，`related` 不改）：

原文：

```markdown
（Krell 等的 `BERT`，测试里的小模型）
```

改成：

```markdown
（Krell 等的 `BERT`，测试里的小模型；这种位置嵌入见「绝对位置编码：sinusoidal 与可学习的位置嵌入」那一页）
```

`tests/e2e/partial-rope.spec.ts`，最后一个测试的名字的末尾（13a 的 Task 5 写的）：

原文：

```ts
and it is the last page of the module so far'
```

改成：

```ts
and it is the page after rope-base-length in the module'
```

`tests/e2e/partial-rope.spec.ts`，模块页的顺序（整个列表改由 absolute-position 的 spec 核对）：

原文：

```ts
  expect(ids).toEqual(['rope', 'rope-interpolation', 'rope-base-length', 'partial-rope']);
```

改成：

```ts
  expect(ids.indexOf('partial-rope')).toBe(ids.indexOf('rope-base-length') + 1);
```

`tests/e2e/partial-rope.spec.ts`，首页卡片的三行（改由 absolute-position 的 spec 核对）：

原文：

```ts
  // 首页的「位置编码」卡片：4 个知识点、23 道题
  await page.goto('');
  await expect(page.locator('a[data-module="position-encoding"]')).toContainText('4 个知识点 · 23 题');
```

改成：

```ts

```

`README.md`，「联动高亮」那一条里 rope 的两个 key 前面：

原文：

```markdown
rope 的 `freq`（每对维度的频率）
```

改成：

```markdown
absolute-position 的 `pe`（热图和平方和的读数，对 `absolute_position.py` 里 `sinusoidal` 的 return）、`dot`、`proj`（按开关的档：两条曲线、圆点和第一行读数，各对 `pe_cosine` 和 `projected_cosine` 的 return）；rope 的 `freq`（每对维度的频率）
```

`README.md`，手撕代码清单里 `position-encoding/rope.py` 那一条前面：

原文：

```markdown
、`position-encoding/rope.py`（PyTorch
```

改成：

```markdown
、`position-encoding/absolute_position.py`（NumPy，absolute-position 的手撕题；sinusoidal 位置编码、平移矩阵 M_Δ、两个位置的余弦（投影前和投影后）、查可学习的位置表，图里的读数用 `figure_readouts` 算。测试核对偶数维是 sin(mωᵢ)、奇数维是 cos(mωᵢ)、位置 0 是 (0, 1, 0, 1, …)，换 d 和 base 也对，每一行的平方和是 d/2、每维的均方根是 1/√2，d = 512 时最长的波长是 6.061 × 10⁴、GPT-2 小模型的位置表有 786,432 个参数，M_Δ PE_m = PE_{m+Δ}（M_1 第一行是 (cos 1, sin 1, 0, …)，16 个 2×2 块以外都是 0，换 base 也对），M_Δ 正交、M_0 = I、M_a M_b = M_{a+b}、转置等于 M_{−Δ}，两个位置编码的余弦等于 cos((m − n)ωᵢ) 的平均、只看 m − n、对 m − n 对称，投影是单位阵时等于不投影的余弦、投影和所有 M_Δ 可交换时仍只看 m − n、随机投影时随 m 变、W_Q 和 W_K 对调时不同，位置表最后一行能读、再往后一行和负的位置报错（不是裁到最后一行）、不是整数的位置报错、空的位置给出 0 行，随机投影的矩阵和 mulberry32 逐个对上（先 W_Q 后 W_K、按行，ε = 0 是单位阵），T、d、base、位置、ε、开关和位置的档位不合法时报的错（和 TS 一样），以及图里的读数和 `src/lib/abs-position.ts` 逐个对上、没有读数挨着四舍五入的中点、最高点没有几乎一样高的第二名）、`position-encoding/rope.py`（PyTorch
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/absolute-position.spec.ts tests/e2e/rope.spec.ts tests/e2e/partial-rope.spec.ts tests/e2e/chat-template.spec.ts tests/e2e/slider-track.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts tests/e2e/module.spec.ts`
Expected：`125 page(s) built`；0 failed。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/absolute-position.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/13b-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `.viz-svg [data-hl-on] .apx__frame { stroke: var(--link-hl); stroke-width: 2.5px; }` 改成 `.viz-svg [data-hl-on] .apx__frame { stroke: var(--link-hl); stroke-width: 1px; }`（`src/styles/viz.css`，点亮的热图框太细）：`2 failed`
- `.viz-svg [data-hl-on] .apx__line { stroke: var(--link-hl); stroke-width: 2.5px; }` 改成 `.viz-svg [data-hl-on] .apx__line { stroke: var(--accent); stroke-width: 2.5px; }`（`src/styles/viz.css`，点亮的曲线不换颜色）：`2 failed`
- `.viz-svg [data-hl-on] .apx__top { fill: var(--link-hl); }` 改成 `.viz-svg [data-hl-on] .apx__top { fill: var(--accent); }`（`src/styles/viz.css`，点亮时圆点不换颜色）：`2 failed`
- `html[data-hl-active]:not(:has(.apx__curves[data-hl-on])) .viz-svg .apx__key { opacity: 0.25; }` 改成 `html[data-hl-active]:not(:has(.apx__curves[data-hl-on])) .viz-svg .apx__key { opacity: 1; }`（`src/styles/viz.css`，图例从不变淡）：`4 failed`
- `html[data-hl-active]:not(:has(.apx__curves[data-hl-on])) .viz-svg .apx__key` 改成 `html[data-hl-active] .viz-svg .apx__key`（`src/styles/viz.css`，曲线点亮时讲曲线的图例也变淡）：`4 failed`
- `.viz-svg [data-hl-on] .apx__cell { stroke: none; }` 改成 `.viz-svg [data-hl-on] .apx__cell { stroke-opacity: 1; }`（`src/styles/viz.css`，点亮的热图每个格子都描上 2.5px，连成一片）：`2 failed`
- `.viz-svg [data-hl-on] .apx__hitline { fill: none; stroke: transparent; stroke-width: 12px;` 改成 `.viz-svg [data-hl-on] .apx__hitline { fill: none; stroke: transparent; stroke-width: 4px;`（`src/styles/viz.css`，命中的粗线太细）：`2 failed`
- `.apx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }` 改成 `.apx__row-read[data-hl-on] { background: transparent; }`（`src/styles/viz.css`，点亮的读数行没有底色）：`2 failed`
- `.apx__line--ref { stroke: var(--viz-muted); stroke-dasharray: 4 3; }` 改成 `.apx__line--ref { stroke: var(--viz-muted); }`（`src/styles/viz.css`，虚线画成实线）：`2 failed`
- `.viz-svg .apx__cell, .viz-svg .apx__frame, ` 改成 `.viz-svg .apx__frame, `（`src/styles/viz.css`，格子接指针）：`4 failed`
- `return pe  # @hl:pe` 改成 `return pe`（`solutions/position-encoding/absolute_position.py`，热图的 key 没有挂到代码上）：`4 failed`
- `return q @ k / (np.linalg.norm(q) * np.linalg.norm(k))  # @hl:proj` 改成 `return q @ k / (np.linalg.norm(q) * np.linalg.norm(k))  # @hl:dot`（`solutions/position-encoding/absolute_position.py`，投影后的余弦挂错 key）：`2 failed`
- `<AbsPosExplorer client:visible />` 改成 `<AbsPosExplorer />`（`src/content/topics/position-encoding/absolute-position.mdx`，图不水合）：`8 failed`
- `读数一直是「最多相差 0.000」` 改成 `读数一直是「最多相差 0」`（`src/content/topics/position-encoding/absolute-position.mdx`，对比题的读数和图不一样）：`2 failed`
- `，或者可学习的位置嵌入，见「绝对位置编码：sinusoidal 与可学习的位置嵌入」那一页）` 改成 `，或者可学习的位置嵌入）`（`src/content/topics/position-encoding/rope.mdx`，rope 不指过来）：`2 failed`

前十条是 Task 1 的样式（点亮时的线宽和颜色、圆点、图例只在点亮的不是曲线时变淡、点亮的格子不描边、透明粗线的 12px、读数行的底色、虚线、格子不接指针），只有真的用指针点亮、在两种主题下查计算样式才抓得住（12c 的 T4 I3、T6 I2：手工设 `data-hl-on` 时这类变异都活下来）；后五条是本页的解法挂的 key、图的水合、对比题里的读数和 rope 指过来的一句。去掉 rope 的 `related` 里的本页不用试，`related` 不是双向的话构建就失败。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  140 passed (140)`、`Tests  1319 passed (1319)`（和 Task 1 一样）；pytest `1171 passed`（多了 `test_absolute_position.py` 的 12 个）；`125 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1171 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1714 passed`、`12 skipped`（本页的 spec 6 × 2 个，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 183、对比 107、计算 96、开放 111、手撕 82，共 579 题。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(位置编码|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('位置编码', '5 个知识点 · 28 题')`、`('手撕代码', '101 个知识点 · 87 题')`。

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/content/topics/position-encoding/absolute-position.mdx solutions/position-encoding/absolute_position.py solutions/position-encoding/test_absolute_position.py tests/e2e/absolute-position.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/position-encoding/absolute_position.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/position-encoding/absolute-position.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/position-encoding/absolute-position.mdx
```

Expected：`absolute-position.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/position-encoding/absolute-position.mdx src/content/topics/position-encoding/rope.mdx src/content/topics/sft-peft/chat-template.mdx`
Expected：没有输出（rope、chat-template 加的两句各引了一个带冒号的标题，句子里没有别的全角冒号）。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs position-encoding/absolute-position/ position-encoding/rope/ sft-peft/chat-template/; done`
Expected：两种配色一样。本页 `tables=[] displays=4 cut=0 minDisplaySlack=450 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；rope 是 `tables=[] displays=4 cut=0 minDisplaySlack=445 pageOverflow=0`（和 13a 量的一样），chat-template 是 `tables=[] displays=4 cut=0 minDisplaySlack=593 pageOverflow=0`，390 下两页都是 `pageOverflow=0 scrollingDisplays=0`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs position-encoding/absolute-position/ position-encoding/rope/ sft-peft/chat-template/ position-encoding/`
Expected：1280 下四页都是 `scrollingPre=[] scrollingAc=[]`。390 下本页的 AnnotatedCode 在自己的框里多出 330px、手撕题答案里的代码块多出 207px，rope 的是 273px 和 285px，chat-template 的是 323px 和 324px，不算问题（D62）；模块页是 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/13b-logs/slack390.mjs position-encoding/absolute-position/`
Expected：`displays=4 min390=40`，没有 `LOW` 行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/13b-logs/svgfit.mjs figure.viz-explorable position-encoding/absolute-position/`
Expected：`[1280] position-encoding/absolute-position/ texts=26 pageOverflow=0 svgWidth=704` 和 `[390] position-encoding/absolute-position/ texts=26 pageOverflow=0 svgWidth=294`，下面没有别的行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/13b-logs/sliderw.mjs position-encoding/absolute-position/`（十种宽度下两条滑块轨道的宽度和名字的高度）
Expected：「位置 m」和「投影」390 下都是 320px、480 下 410px、600 下 256px；601 下 407 和 423px、700 下 506 和 522px；800、900、1280、1600 下 232 和 248px；1024 下 220 和 236px。两条的名字高度都是 23px（一行）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/13b-logs/scripts/acwide.mjs position-encoding/absolute-position/`（1280 下 AnnotatedCode 里离框的右边不到 40px 的行）
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide"` 里只有一行 725px（`sinusoidal` 的守卫里报错的那一行，离框的右边还有 33px）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：上面的热图 32 行 × 32 列，左边几列一行一变、右边几列几乎不变，第 $m$ 行有框、右边写着 $m$；下面两条曲线从 $\Delta = 0$ 的 1 往下走，「不投影」时拖动「位置 m」实线一直和虚线重合，切到「随机投影」以后（$m \ne 0$ 时）两条线分开、实线在 $\Delta = 0$ 处低于 1；指着代码里挂了 key 的三行，图里对应的热图、曲线或读数亮起来（`dot`、`proj` 只在选中那一档时亮），指着热图或曲线，对应的代码亮；点亮热图时格子不描边、图例变淡，点亮曲线时图例不变淡；390 下两个滑块各占一行，名字都只占一行，读数不出框。「推导」一节的式子在 390 下不滚动；「手撕」一节的代码块只显示 region 里的五个函数。rope 那一页「直觉」一节讲 sinusoidal 的括号链到本页、「相关」里有本页；chat-template 那一页「推导」一节讲位置编号的括号链到本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/position-encoding/absolute_position.py solutions/position-encoding/test_absolute_position.py src/content/topics/position-encoding/absolute-position.mdx tests/e2e/absolute-position.spec.ts src/content/topics/position-encoding/rope.mdx src/content/topics/sft-peft/chat-template.mdx tests/e2e/partial-rope.spec.ts README.md
git commit -m "feat: absolute-position topic, the first page of the position-encoding module, with why self-attention needs positions (permutation equivariance, 1706.03762 §3.5, the causal mask leaking order with 2305.19466's theorem 1 and its synthetic length-generalization setting named), the sinusoidal shift PE_{m+Delta} = M_Delta PE_m derived pair by pair with the dot product depending on m - n only and the four-term expansion showing why it stops after W_Q and W_K unless A commutes with every M_Delta, the figure-anchored 对比 of sinusoidal, learned tables and RoPE (ALiBi's 20.05 / 43.54 / 406.01 at 512 / 1012 / 15512 on WikiText-103, BERT v2 A.2's 128 then 512, GPT-2's 1024, 1706.03762's table 3 row E 4.92 / 25.7 against 4.92 / 25.8, a window follow-up on 2607.18759), the wavelengths 2 pi to 6.06 x 10^4 at d = 512 and GPT-2's 786,432 position parameters; AbsPosExplorer in the figure section with a warning that the random projection is a 示意, the derivation with every symbol defined, and a required NumPy solution with a 手撕 question (sinusoidal, offset_matrix, pe_cosine, projected_cosine and learned_lookup in the region, projections, figure_curve and figure_readouts outside it), tested on both Pythons (the interleaving and frequencies with d and b varied, the squares summing to d/2, M_Delta as a rotation with transpose M_{-Delta}, the cosine depending on m - n only and the projected one only for commuting matrices, the table's last row read and the next one rejected instead of clipped, the projections drawn as TypeScript draws them, the readouts equal to src/lib/abs-position.ts and the guards on both sides) and E2E (12 tests over sliders, linking in both directions, code, questions, both themes' colours and lit styles, stray labels, related and the module's order); rope lists this page as related and points to it, chat-template points to it, partial-rope's spec no longer pins the module's last page and home card (this page's spec does, 5 pages, 28 questions), README lists the solution and the keys (Vitest 140 files / 1319, pytest 1171, 125 pages)"
```

---

### Task 3: relative-position-bias 的 Explorable（`RelBiasExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/rel-bias.ts`、`src/components/viz/RelBiasExplorer.tsx`、`tests/unit/rel-bias.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `pbx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`、`Board`、全站的联动高亮。不调用 13a 的 `src/lib/rope-base.ts`（它导出的 `RBX`、`RB_PARAMS`、`rbReadouts`、`rbxMid` 和本任务无关，本任务的名字一律用 `PB` / `pb` / `pbx`，见 Design decision 2）。
- Produces：
  - `src/lib/rel-bias.ts`：设定 `PB_T`（32 个位置）、`PB_H`（8 个头）、`PB_BUCKETS`（32）、`PB_MAX_DIST`（128）；开关 `PB_METHODS`（`T5 分桶`、`ALiBi`）、`PB_KEYS`（`t5`、`alibi`）、`PB_METHOD_INIT`（1，即 ALiBi）、`PB_HEAD_INIT`（4）；`pbSlope(h, H)`（$m_h = 2^{-8h/H}$，$H$ 是 2 的幂）、`t5Bucket(rel, bidirectional, numBuckets = 32, maxDistance = 128)`（照 `transformers` v5.27.1 的 `_relative_position_bucket`，`rel` 是 key 的位置减 query 的位置）、`t5FirstDistance(b)`（单向时第 `b` 号桶里最近的距离，往上找到 128 为止）、`pbBias(method, h, i, j)`（ALiBi 精确的 $-m_h(i - j)$；T5 取 $-m_h$ 乘上这个距离所在的桶里最近的距离，示意）、`pbWeights(method, h)`（最后一行 $i = 31$ 在内容分数都一样时的 32 个权重，按距离 0 到 31 排）、`pbReadouts(method, h)`（`name`、`key`、`h`、`slope`、`far`、`w0`、`w31`、`half`、`wide`）；几何 `PBX`、`pbxCol`、`pbxRow`、`pbxBar`、`pbxMid`、`pbxH`、`pbxFill`。坏的参数抛整句（头数不是 2 的幂、头的下标越界、相对位置不是整数、桶数不是 4 的正整数倍、最远距离不大于一个距离一个桶的上限、桶号越界、开关不是 0 或 1、不满足 $0 \le j \le i < 32$、行、列、距离越界、权重不在 $[0, 0.4]$、偏置大于 0）。
  - `src/components/viz/RelBiasExplorer.tsx`：命名导出 `BiasPlot({ method, h })`、默认导出 `RelBiasExplorer`（页面里用 `client:visible`），两个滑块的参数导出成 `PB_PARAMS`（单元测试逐个核对名字、范围、初值和每一档的写法）。滑块的 key 是 `m`、`h`，名字是「方法」「head h」；「方法」是两档的开关，初值是 ALiBi。
  - 联动 key：`t5`、`alibi`（当前方法的矩阵和第一行读数；T5 时柱子下面的短线那一组也挂 `t5`）、`weight`（柱子、一半处的虚线和第二行读数）、`slopes`（第三行读数）。Task 4 的解法给这四个 key 各挂一行代码。
  - 类名（Task 4 的 E2E 用）：`pbx`（`data-method`、`data-h`）、`pbx__mat`、`pbx__hit`、`pbx__cell`、`pbx__frame`、`pbx__row`、`pbx__bars`、`pbx__bhit`、`pbx__bar`（`data-k`）、`pbx__hitline`、`pbx__half`、`pbx__hlabel`、`pbx__buckets`、`pbx__bstart`、`pbx__tick`、`pbx__ytick`、`pbx__rowname`、`pbx__grid`、`pbx__read`、`pbx__row-read`、`pbx__note`，读数的 `b[data-v]`（`slope`、`far`、`wide`、`w0`、`w31`、`half`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/rel-bias.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RelBiasExplorer, { BiasPlot, PB_PARAMS } from '../../src/components/viz/RelBiasExplorer';
import {
  PB_BUCKETS,
  PB_H,
  PB_HEAD_INIT,
  PB_KEYS,
  PB_MAX_DIST,
  PB_METHOD_INIT,
  PB_METHODS,
  PB_T,
  PBX,
  pbBias,
  pbReadouts,
  pbSlope,
  pbWeights,
  pbxBar,
  pbxCol,
  pbxFill,
  pbxH,
  pbxMid,
  pbxRow,
  t5Bucket,
  t5FirstDistance,
} from '../../src/lib/rel-bias';

const render = (method: number, h: number) => renderToStaticMarkup(<BiasPlot method={method} h={h} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, k) => a + k);
const cells = (html: string) => [...html.matchAll(/<rect class="pbx__cell" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)" fill-opacity="([\d.]+)"/g)];
const bars = (html: string) => [...html.matchAll(/<rect class="pbx__bar" data-k="(\d+)" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"/g)];
const NB = '\u00a0';
// decoder 的分桶：距离 n = 0 到 31 各自的桶，和第 b = 0 到 31 个桶里最近的距离
const DEC = [...range(0, 15), 16, 16, 16, 17, 17, 18, 18, 18, 19, 19, 19, 20, 20, 20, 20, 21];
const FIRST = [...range(0, 15), 16, 19, 21, 24, 27, 31, 35, 40, 46, 52, 59, 67, 77, 87, 99, 113];
// 最后一行内容分数都一样时，h = 1 到 8 的距离 0 的权重、距离 31 的权重和一半的权重落在的距离
const W0 = {
  t5: ['0.393', '0.220', '0.118', '0.069', '0.048', '0.039', '0.035', '0.033'],
  alibi: ['0.393', '0.221', '0.120', '0.070', '0.049', '0.039', '0.035', '0.033'],
};
const W31 = ['0.000', '0.000', '0.002', '0.010', '0.018', '0.024', '0.028', '0.029'];
const HALF = [1, 2, 5, 9, 12, 14, 15, 15];

describe('the ALiBi slopes and the T5 buckets', () => {
  it('the setting: 32 positions, 8 heads, 32 buckets reaching 128, the switch’s two states and keys', () => {
    expect([PB_T, PB_H, PB_BUCKETS, PB_MAX_DIST]).toEqual([32, 8, 32, 128]);
    expect(PB_METHODS).toEqual(['T5 分桶', 'ALiBi']);
    expect(PB_KEYS).toEqual(['t5', 'alibi']);
    expect([PB_METHOD_INIT, PB_HEAD_INIT]).toEqual([1, 4]);
  });

  it('the slope of head h is 2^(−8h/H): 1/2, 1/4, …, 1/256 for 8 heads, each half the one before', () => {
    expect(range(1, 8).map((h) => pbSlope(h, 8))).toEqual(range(1, 8).map((h) => 1 / 2 ** h));
    // H 换一次：16 个头时从 2^(−1/2) 开始，第 16 个还是 1/256；4 个头时第 2 个是 1/16；1 个头是 1/256
    expect(pbSlope(1, 16)).toBe(2 ** -0.5);
    expect(pbSlope(16, 16)).toBe(1 / 256);
    expect(pbSlope(2, 4)).toBe(1 / 16);
    expect(pbSlope(1, 1)).toBe(1 / 256);
    // 守卫的两侧：h = 1 和 h = H 能过（上面），0、H + 1、1.5 和不是 2 的幂的 H 报错
    for (const bad of [0, 9, 1.5]) expect(() => pbSlope(bad, 8)).toThrow(`head ${bad} out of range 1 to 8`);
    for (const bad of [12, 0, 6]) expect(() => pbSlope(1, bad)).toThrow(`the number of heads must be a power of 2 here, got ${bad}`);
  });

  it('the decoder buckets: one per distance below 16, then logarithmic up to 128, everything beyond in the last one; keys after the query share bucket 0', () => {
    expect(range(0, 31).map((n) => t5Bucket(-n, false))).toEqual(DEC);
    expect(range(0, 31).map(t5FirstDistance)).toEqual(FIRST);
    // 最后一个桶从 113 开始，128 和更远的都在里面
    expect([112, 113, 127, 128, 1000].map((n) => t5Bucket(-n, false))).toEqual([30, 31, 31, 31, 31]);
    expect([1, 5, 1000].map((r) => t5Bucket(r, false))).toEqual([0, 0, 0]);
    // 每个桶里最近的距离确实分到这个桶，少 1 就分到前一个桶
    for (const b of range(1, 31)) {
      expect(t5Bucket(-FIRST[b], false)).toBe(b);
      expect(t5Bucket(-(FIRST[b] - 1), false)).toBe(b - 1);
    }
  });

  it('the encoder buckets: half for keys after the query, 8 exact distances each side, the rest logarithmic up to 128', () => {
    expect([0, 7, -7, 11, 12, -11, -12, 90, 91, -90, -91, 1000, -1000].map((r) => t5Bucket(r, true))).toEqual([0, 23, 7, 24, 25, 8, 9, 30, 31, 14, 15, 31, 15]);
    expect(range(1, 7).map((r) => t5Bucket(r, true))).toEqual(range(17, 23));
    expect(range(1, 7).map((r) => t5Bucket(-r, true))).toEqual(range(1, 7));
  });

  it('the bucket count and the farthest distance change the buckets', () => {
    expect(range(0, 39).map((n) => t5Bucket(-n, false, 8, 32))).toEqual([0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, ...Array(20).fill(7)]);
    expect([16, 20, 23, 24, 31, 32, 63, 64, 100].map((n) => t5Bucket(-n, false, 32, 64))).toEqual([16, 18, 20, 20, 23, 24, 31, 31, 31]);
    // 守卫的两侧：桶数 4、最远 17 能过，别的报错
    expect([t5Bucket(-2, false, 4, 3), t5Bucket(-3, false, 4, 3)]).toEqual([2, 3]);
    expect(t5Bucket(-16, false, 32, 17)).toBe(16);
    expect(() => t5Bucket(0.5, false)).toThrow('the relative position must be an integer, got 0.5');
    for (const bad of [6, 0, 2]) expect(() => t5Bucket(-1, false, bad)).toThrow(`the number of buckets must be a positive multiple of 4, got ${bad}`);
    expect(() => t5Bucket(-1, false, 32, 16)).toThrow('max_distance must be larger than 16, got 16');
    expect(() => t5Bucket(-1, true, 32, 8)).toThrow('max_distance must be larger than 8, got 8');
    for (const bad of [32, -1, 1.5]) expect(() => t5FirstDistance(bad)).toThrow(`bucket ${bad} out of range`);
  });
});

describe('the bias and the weights', () => {
  it('ALiBi is −mₕ·(i − j) exactly; the T5 sketch is −mₕ times the nearest distance in the bucket', () => {
    for (const h of range(1, 8))
      for (const [i, j] of [[31, 0], [31, 14], [10, 3], [5, 4]]) {
        expect(pbBias(1, h, i, j)).toBe(-(i - j) / 2 ** h);
        expect(pbBias(0, h, i, j)).toBe(-FIRST[DEC[i - j]] / 2 ** h);
      }
    expect([pbBias(0, 4, 31, 0), pbBias(0, 4, 31, 14), pbBias(0, 4, 31, 13), pbBias(0, 4, 31, 12)]).toEqual([-31 / 16, -1, -1, -19 / 16]);
    expect(pbBias(1, 4, 31, 14)).toBe(-17 / 16);
    expect(pbBias(1, 3, 7, 7) === 0 && pbBias(0, 3, 7, 7) === 0).toBe(true);
    // 守卫的两侧：j = 0、j = i、i = 31 能过（上面），别的报错
    expect(() => pbBias(2, 1, 1, 0)).toThrow('the method switch is 0 or 1, got 2');
    for (const bad of [0, 9]) expect(() => pbBias(1, bad, 1, 0)).toThrow(`head ${bad} out of range 1 to 8`);
    for (const [i, j] of [[32, 0], [4, 5], [3, -1], [1.5, 0]]) expect(() => pbBias(1, 1, i, j)).toThrow(`need 0 ≤ j ≤ i < 32, got i = ${i}, j = ${j}`);
  });

  it('the last row’s weights sum to 1; ALiBi’s are geometric, rᵏ(1 − r)/(1 − r³²) with r = e^(−mₕ); T5’s are equal inside a bucket', () => {
    for (const h of range(1, 8)) {
      const r = Math.exp(-1 / 2 ** h);
      const a = pbWeights(1, h);
      const t = pbWeights(0, h);
      expect(a.length).toBe(32);
      // atol 1e-15：两种算法求和的次序不同，差在末位
      a.forEach((x, k) => expect(Math.abs(x - (r ** k * (1 - r)) / (1 - r ** 32))).toBeLessThan(1e-15));
      expect(Math.abs(a.reduce((s, x) => s + x, 0) - 1)).toBeLessThan(1e-15);
      expect(Math.abs(t.reduce((s, x) => s + x, 0) - 1)).toBeLessThan(1e-15);
      for (let k = 1; k < 32; k++) {
        if (DEC[k] === DEC[k - 1]) expect(t[k]).toBe(t[k - 1]);
        else expect(t[k]).toBeLessThan(t[k - 1]);
        expect(a[k]).toBeLessThan(a[k - 1]);
      }
      // 距离 0 到 15 两种一样：T5 的权重只是归一化的分母不同
      expect(Math.abs(t[3] / t[0] - a[3] / a[0])).toBeLessThan(1e-15);
    }
    for (const m of [0, 1]) for (const bad of [0, 9]) expect(() => pbWeights(m, bad)).toThrow(`head ${bad} out of range 1 to 8`);
  });
});

describe('the readouts', () => {
  it('at every head with either method', () => {
    for (const m of [0, 1]) {
      const rs = range(1, 8).map((h) => pbReadouts(m, h));
      expect(rs.map((r) => r.w0)).toEqual(W0[PB_KEYS[m] as 't5' | 'alibi']);
      expect(rs.map((r) => r.w31)).toEqual(W31);
      expect(rs.map((r) => r.half)).toEqual(HALF);
      expect(rs.map((r) => r.slope)).toEqual(range(1, 8).map((h) => `1/${2 ** h}`));
      expect(rs.map((r) => r.far)).toEqual(range(1, 8).map((h) => `−31/${2 ** h}`));
      expect(rs.map((r) => r.wide)).toEqual(Array(8).fill(6));
      expect([rs[2].name, rs[2].key, rs[2].h]).toEqual([PB_METHODS[m], PB_KEYS[m], 3]);
    }
  });

  it('the half mark: the bars up to it hold at least half the weight and the ones before it less', () => {
    for (const m of [0, 1])
      for (const h of range(1, 8)) {
        const w = pbWeights(m, h);
        const half = pbReadouts(m, h).half;
        const upTo = (k: number) => w.slice(0, k + 1).reduce((s, x) => s + x, 0);
        expect(upTo(half)).toBeGreaterThanOrEqual(0.5);
        expect(upTo(half - 1)).toBeLessThan(0.5);
      }
  });

  it('no readout near a rounding midpoint and no running sum near one half', () => {
    let worst = 1;
    let margin = 1;
    for (const m of [0, 1])
      for (const h of range(1, 8)) {
        const w = pbWeights(m, h);
        for (const x of [w[0], w[31]]) worst = Math.min(worst, Math.abs(((x * 1000) % 1) - 0.5));
        let acc = 0;
        for (const x of w) {
          acc += x;
          margin = Math.min(margin, Math.abs(acc - 0.5));
        }
      }
    // 最近的一个离中点 0.013 个末位（第三位小数）；累加的权重离 0.5 最近的差 8 × 10⁻⁵，比各种 libm 的末位差别大得多
    expect(worst).toBeGreaterThan(0.01);
    expect(margin).toBeGreaterThan(5e-5);
  });
});

describe('BiasPlot', () => {
  it('528 cells, one per j ≤ i, row i at y = 28 + 4.4i and column j at x = 44 + 4.4j, each filled e^(bias)', () => {
    for (const [m, h] of [[1, 4], [0, 4], [1, 1], [0, 8]]) {
      const cs = cells(render(m, h));
      expect(cs.length).toBe(528);
      let k = 0;
      for (let i = 0; i < 32; i++)
        for (let j = 0; j <= i; j++) {
          const c = cs[k++];
          expect([Number(c[1]), Number(c[2]), Number(c[3]), Number(c[4]), Number(c[5])]).toEqual([pbxCol(j), pbxRow(i), 4.4, 4.4, pbxFill(pbBias(m, h, i, j))]);
        }
    }
    // ALiBi 第 4 个头的最后一行：距离 17 是 e^(−17/16)；T5 的距离 16、17、18 在一个桶里，都是 e^(−1)
    const last = (m: number) => cells(render(m, 4)).slice(496).map((c) => Number(c[5]));
    expect(last(1)[31 - 17]).toBe(0.346);
    expect([16, 17, 18].map((d) => last(0)[31 - d])).toEqual([0.368, 0.368, 0.368]);
    expect([last(0)[31 - 19], last(0)[0], last(0)[31]]).toEqual([0.305, 0.144, 1]);
    expect(cells(render(1, 1))[1][5]).toBe('0.607');
  });

  it('the frames, the ticks and the names', () => {
    const html = render(1, 4);
    expect(html).toContain('<g class="pbx__mat" data-hl="alibi"><rect class="pbx__hit" x="44" y="28" width="140.8" height="140.8"></rect>');
    expect(html).toContain('<rect class="pbx__frame" x="44" y="28" width="140.8" height="140.8"></rect></g><rect class="pbx__row" x="43" y="163.9" width="142.8" height="5.4"></rect>');
    const ticks = [...html.matchAll(/class="pbx__tick" x="([\d.]+)" y="(\d+)" text-anchor="middle">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])]);
    expect(ticks).toEqual([
      ['0', 46.2, 24],
      ['31', 182.6, 24],
      ...[0, 8, 16, 24, 31].map((k) => [String(k), pbxMid(k), 183]),
    ]);
    const yt = [...html.matchAll(/class="pbx__ytick" x="(\d+)" y="([\d.]+)" text-anchor="end">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])]);
    expect(yt).toEqual([
      ['0', 40, 33.2],
      ['31', 40, 169.6],
      ['0', 212, 171.8],
      ['0.2', 212, 103.8],
      ['0.4', 212, 35.8],
    ]);
    expect([...html.matchAll(/class="pbx__rowname" x="([\d.]+)" y="([\d.]+)"(?: text-anchor="(\w+)")?>([^<]*)</g)].map((m) => [m[4], Number(m[1]), Number(m[2]), m[3] ?? ''])).toEqual([
      ['key 位置 j', 114.4, 24, 'middle'],
      ['i', 40, 101.4, 'end'],
      ['距离 i − j', 385.6, 196, 'end'],
      ['最后一行的权重', 216, 196, ''],
    ]);
    expect(count(html, /class="pbx__grid"/g)).toBe(3);
    expect(html).toContain('<line class="pbx__grid" x1="216" y1="168.8" x2="385.6" y2="168.8"></line>');
    expect(html).toContain('<line class="pbx__grid" x1="216" y1="32.8" x2="385.6" y2="32.8"></line>');
  });

  it('32 bars, one per distance, as tall as the weight; the dashed line right of the bar where half the weight is reached', () => {
    for (const [m, h] of [[0, 4], [1, 4], [1, 1], [0, 8]]) {
      const html = render(m, h);
      const w = pbWeights(m, h);
      const bs = bars(html);
      expect(bs.map((b) => Number(b[1]))).toEqual(range(0, 31));
      bs.forEach((b, k) => expect([Number(b[2]), Number(b[3]), Number(b[4]), Number(b[5])]).toEqual([pbxBar(k), Number((168.8 - pbxH(w[k])).toFixed(2)), 3.9, pbxH(w[k])]));
      const x = Number((216 + (pbReadouts(m, h).half + 1) * 5.3).toFixed(2));
      expect(html).toContain(`<line class="pbx__hitline" x1="${x}" y1="32.8" x2="${x}" y2="168.8"></line><line class="pbx__half" x1="${x}" y1="32.8" x2="${x}" y2="168.8"></line><text class="pbx__hlabel" x="${Number((x + 2).toFixed(2))}" y="28.8">一半</text></g>`);
    }
    const t5 = render(0, 4);
    expect(t5).toContain('<g class="pbx__bars" data-hl="weight"><rect class="pbx__bhit" x="216" y="32.8" width="169.6" height="136"></rect><rect class="pbx__bar" data-k="0" x="216.7" y="145.36" width="3.9" height="23.44"></rect>');
    expect(t5).toContain('<rect class="pbx__bar" data-k="31" x="381" y="165.42" width="3.9" height="3.38"></rect><line class="pbx__hitline" x1="269" ');
    expect(render(1, 1)).toContain('<line class="pbx__half" x1="226.6" ');
  });

  it('with T5, the short lines under the bars mark where each bucket past 15 starts; with ALiBi there are none', () => {
    const lines = (html: string) => [...html.matchAll(/<line class="pbx__bstart" x1="([\d.]+)" y1="([\d.]+)" x2="([\d.]+)" y2="([\d.]+)"/g)].map((m) => m.slice(1).map(Number));
    for (const h of [1, 4, 8]) {
      expect(lines(render(0, h))).toEqual([16, 19, 21, 24, 27, 31].map((k) => [Number((216 + k * 5.3).toFixed(2)), 169.8, Number((216 + k * 5.3).toFixed(2)), 172.8]));
      expect(render(0, h)).toContain('<g class="pbx__buckets" data-hl="t5"><line class="pbx__bstart" x1="300.8" ');
      expect(count(render(1, h), /pbx__bstart|pbx__buckets/g)).toBe(0);
    }
    expect([16, 19, 21, 24, 27, 31]).toEqual(range(16, 21).map(t5FirstDistance));
  });

  it('the keys: t5 or alibi on the matrix and the first readout (and the bucket lines with T5), weight on the bars and the second, slopes on the third', () => {
    const a = render(1, 4);
    const t = render(0, 4);
    expect([count(a, /data-hl="alibi"/g), count(a, /data-hl="t5"/g), count(a, /data-hl="weight"/g), count(a, /data-hl="slopes"/g)]).toEqual([2, 0, 2, 1]);
    expect([count(t, /data-hl="alibi"/g), count(t, /data-hl="t5"/g), count(t, /data-hl="weight"/g), count(t, /data-hl="slopes"/g)]).toEqual([0, 3, 2, 1]);
    for (const html of [a, t]) {
      expect(count(html, /class="pbx__hit"/g)).toBe(1);
      expect(count(html, /class="pbx__bhit"/g)).toBe(1);
      expect(count(html, /class="pbx__hitline"/g)).toBe(1);
    }
    expect(a).toContain('data-method="1" data-h="4"');
    expect(t).toContain('data-method="0" data-h="4"');
  });

  it('the readout rows carry their keys and the numbers', () => {
    const a = render(1, 4);
    expect(['slope', 'far', 'w0', 'w31', 'half'].map((k) => v(a, k))).toEqual(['1/16', '−31/16', '0.070', '0.010', `≤${NB}9`]);
    expect(a).toContain('<p class="pbx__row-read" data-hl="alibi">ALiBi：第 4 个头的斜率 mₕ = <b data-v="slope">1/16</b>，距离 31 处的偏置 <b data-v="far">−31/16</b></p>');
    expect(a).toContain(`<p class="pbx__row-read" data-hl="weight">最后一行内容分数都一样时：距离 0 的权重 <b data-v="w0">0.070</b>，距离 31 的 <b data-v="w31">0.010</b>，一半的权重落在距离 <b data-v="half">≤${NB}9</b> 以内</p>`);
    expect(a).toContain('<p class="pbx__row-read" data-hl="slopes">8 个头的斜率是 1/2、1/4、…、1/256，后一个是前一个的一半</p>');
    const t = render(0, 4);
    expect(t).toContain(`<p class="pbx__row-read" data-hl="t5">T5 分桶：距离 0 到 15 一个距离一个桶，16 到 31 只分到 <b data-v="wide">6${NB}个桶</b>（第 16 到 21 号），偏置是示意</p>`);
    expect(['w0', 'w31', 'half'].map((k) => v(t, k))).toEqual(['0.069', '0.010', `≤${NB}9`]);
    expect(v(t, 'slope')).toBeUndefined();
    expect(['slope', 'far', 'half'].map((k) => v(render(1, 8), k))).toEqual(['1/256', '−31/256', `≤${NB}15`]);
    expect(t).toContain('aria-label="T5 分桶、第 4 个头：最后一行内容分数都一样时，距离 0 的权重 0.069，一半的权重落在距离 9 以内"');
    expect(render(1, 2)).toContain('aria-label="ALiBi、第 2 个头：最后一行内容分数都一样时，距离 0 的权重 0.221，一半的权重落在距离 2 以内"');
  });

  it('the geometry: the matrix from (44, 28) down to the bars’ baseline, the bars from x = 216, everything inside the board', () => {
    expect([pbxCol(0), pbxCol(31), pbxRow(0), pbxRow(31)]).toEqual([44, 180.4, 28, 164.4]);
    expect([pbxBar(0), pbxBar(31), pbxMid(0), pbxMid(31)]).toEqual([216.7, 381, 218.65, 382.95]);
    expect([pbxH(0), pbxH(0.25), pbxH(0.4)]).toEqual([0, 85, 136]);
    expect([pbxFill(0), pbxFill(-1), pbxFill(-Infinity), pbxFill(-0.0004)]).toEqual([1, 0.368, 0, 1]);
    expect(PBX.Y0 + PB_T * PBX.C).toBeCloseTo(PBX.BY, 12);
    // 最高的柱子不到 0.4；矩阵的右边和权重的刻度隔开；短线、刻度、名字自上而下不重叠（9px 的数字从基线往上不到 9px），都在画板里
    for (const m of [0, 1]) for (const h of range(1, 8)) expect(Math.max(...pbWeights(m, h))).toBeLessThan(0.4);
    expect(PBX.X0 + PB_T * PBX.C + 10).toBeLessThan(PBX.BX0 - 4 - 16);
    expect(PBX.TICK_Y - 9).toBeGreaterThan(PBX.BY + 4);
    expect(PBX.NAME_Y - PBX.TICK_Y).toBeGreaterThanOrEqual(13);
    expect(PBX.NAME_Y + 3).toBeLessThan(PBX.H);
    expect(PBX.BX0 + PB_T * PBX.BW).toBeLessThan(PBX.W - 10);
    // 守卫的两侧
    for (const bad of [-1, 32, 0.5]) expect(() => pbxCol(bad)).toThrow(`column ${bad} out of range`);
    for (const bad of [-1, 32]) expect(() => pbxRow(bad)).toThrow(`row ${bad} out of range`);
    for (const bad of [-1, 32, 1.5]) expect(() => pbxBar(bad)).toThrow(`distance ${bad} out of range`);
    for (const bad of [-0.01, 0.41, NaN]) expect(() => pbxH(bad)).toThrow(`a weight in [0, 0.4], got ${bad}`);
    for (const bad of [0.1, NaN]) expect(() => pbxFill(bad)).toThrow(`a bias of at most 0, got ${bad}`);
  });

  it('the explorer starts at ALiBi, head 4, with the two slider labels and the note’s sentences', () => {
    const html = renderToStaticMarkup(<RelBiasExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="T5 的分桶偏置和 ALiBi 的线性偏置：切换方法、拖动第几个头，看 32 × 32 的偏置矩阵、最后一行的权重随距离怎样变和读数">');
    expect(html).toContain('<p class="pbx__note">设定：32 个位置、8 个头的因果注意力。左边第 i 行是 query 位置 i、第 j 列是 key 位置 j，只画 j ≤ i；每格的填色比例是 e 的偏置次方，也就是内容分数相同时这个偏置把未归一化的权重乘上多少，0 不填、1 填满。ALiBi 的偏置是 −mₕ·(i − j)，第 h 个头的斜率 mₕ = 2^(−8h/H)，8 个头时就是 2^(−h)，按这个设定精确算出。T5 按 decoder 的分桶（单向、32 个桶、最远 128）：距离 0 到 15 一个距离一个桶，往后按对数分桶，图里 16 到 31 落进第 16 到 21 号桶。T5 每个桶的偏置是学出来的，图里取 −mₕ 乘上这个桶里最近的距离，只是示意，看得出哪些距离共用一个偏置，不代表学出来的值。右边是框出的最后一行（i = 31）在内容分数都一样时的权重，按距离 i − j 排，虚线左边的柱子加起来刚过一半；T5 分桶时柱子下面的短线是每个桶开始的距离（16、19、21、24、27、31），同一个桶里的柱子一样高。</p>');
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['方法', 'head h']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['ALiBi', '4']);
    expect(html).toContain('data-method="1" data-h="4"');
    expect(html).toContain('第 h 个头的斜率 mₕ = 2^(−8h/H)，8 个头时就是 2^(−h)，按这个设定精确算出。');
    expect(html).toContain('图里 16 到 31 落进第 16 到 21 号桶。');
    expect(html).toContain('图里取 −mₕ 乘上这个桶里最近的距离，只是示意，看得出哪些距离共用一个偏置，不代表学出来的值。');
    expect(html).toContain('T5 分桶时柱子下面的短线是每个桶开始的距离（16、19、21、24、27、31），同一个桶里的柱子一样高。');
    expect(html).not.toContain('<!--');
  });

  it('PB_PARAMS: the switch has two states and the head slider runs 1 to 8, with every step’s format', () => {
    expect(PB_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(PB_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([['m', '方法', 0, 1, 1], ['h', 'head h', 1, 8, 4]]);
    expect([0, 1].map((i) => PB_PARAMS[0].format(i))).toEqual(['T5 分桶', 'ALiBi']);
    expect(range(1, 8).map((i) => PB_PARAMS[1].format(i))).toEqual(range(1, 8).map(String));
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/rel-bias.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/RelBiasExplorer`（文件还不存在）。

- [ ] **Step 3: 斜率、分桶、偏置、权重和几何**

新建 `src/lib/rel-bias.ts`：

```ts
/** relative-position-bias 的图的设定：32 个位置的因果偏置矩阵，8 个头；T5 按 decoder 的分桶（单向，32 个桶，最远 128） */
export const PB_T = 32;
export const PB_H = 8;
export const PB_BUCKETS = 32;
export const PB_MAX_DIST = 128;
/** 「方法」开关的两档、它们的联动 key，和两个滑块的初值 */
export const PB_METHODS: readonly string[] = ['T5 分桶', 'ALiBi'];
export const PB_KEYS: readonly string[] = ['t5', 'alibi'];
export const PB_METHOD_INIT = 1;
export const PB_HEAD_INIT = 4;

/** H 是 2 的幂时第 h 个头（h = 1 到 H）的 ALiBi 斜率 2^(−8h/H) */
export function pbSlope(h: number, H: number): number {
  if (!(Number.isInteger(H) && H >= 1 && (H & (H - 1)) === 0)) throw new Error(`the number of heads must be a power of 2 here, got ${H}`);
  if (!(Number.isInteger(h) && h >= 1 && h <= H)) throw new Error(`head ${h} out of range 1 to ${H}`);
  return 2 ** ((-8 * h) / H);
}

/**
 * T5 的分桶（和 transformers v5.27.1 的 T5Attention._relative_position_bucket 一样）：rel = key 的位置 − query 的位置。
 * 双向时一半的桶给 rel > 0；单向（decoder）时只看 rel ≤ 0 的距离 n = −rel。n 小于 max_exact = 桶数的一半时一个距离一个桶，
 * 往后按 log(n/max_exact)/log(max_distance/max_exact) 分到剩下的桶，超过的都落进最后一个桶。
 */
export function t5Bucket(rel: number, bidirectional: boolean, numBuckets = PB_BUCKETS, maxDistance = PB_MAX_DIST): number {
  if (!Number.isInteger(rel)) throw new Error(`the relative position must be an integer, got ${rel}`);
  if (!(Number.isInteger(numBuckets) && numBuckets >= 4 && numBuckets % 4 === 0)) throw new Error(`the number of buckets must be a positive multiple of 4, got ${numBuckets}`);
  let nb = numBuckets;
  let out = 0;
  let n: number;
  if (bidirectional) {
    nb = nb / 2;
    if (rel > 0) out += nb;
    n = Math.abs(rel);
  } else {
    n = Math.max(-rel, 0);
  }
  const maxExact = nb / 2;
  if (!(maxDistance > maxExact)) throw new Error(`max_distance must be larger than ${maxExact}, got ${maxDistance}`);
  if (n < maxExact) return out + n;
  const large = maxExact + Math.floor((Math.log(n / maxExact) / Math.log(maxDistance / maxExact)) * (nb - maxExact));
  return out + Math.min(large, nb - 1);
}

/** decoder 的第 b 个桶里最近的距离（图的 T5 示意偏置用它） */
export function t5FirstDistance(b: number): number {
  if (!(Number.isInteger(b) && b >= 0 && b < PB_BUCKETS)) throw new Error(`bucket ${b} out of range`);
  let n = 0;
  while (n < PB_MAX_DIST && t5Bucket(-n, false) < b) n++;
  return n;
}

function checkMethod(method: number) {
  if (!(method === 0 || method === 1)) throw new Error(`the method switch is 0 or 1, got ${method}`);
}
function checkHead(h: number) {
  if (!(Number.isInteger(h) && h >= 1 && h <= PB_H)) throw new Error(`head ${h} out of range 1 to ${PB_H}`);
}

/**
 * 第 h 个头给 query 位置 i、key 位置 j（j ≤ i）的偏置。ALiBi 是精确的 −mₕ·(i − j)；
 * T5 的偏置是学出来的，图里取 −mₕ 乘上这个距离所在的桶里最近的距离（示意，只为看出分桶）。
 */
export function pbBias(method: number, h: number, i: number, j: number): number {
  checkMethod(method);
  checkHead(h);
  if (!(Number.isInteger(i) && Number.isInteger(j) && j >= 0 && j <= i && i < PB_T)) throw new Error(`need 0 ≤ j ≤ i < ${PB_T}, got i = ${i}, j = ${j}`);
  const mu = pbSlope(h, PB_H);
  const dist = method === 1 ? i - j : t5FirstDistance(t5Bucket(j - i, false));
  return -mu * dist;
}

/** 最后一行（i = 31）内容分数都一样时的注意力权重，按距离 k = i − j = 0 到 31 排 */
export function pbWeights(method: number, h: number): number[] {
  const i = PB_T - 1;
  const e = Array.from({ length: PB_T }, (_, k) => Math.exp(pbBias(method, h, i, i - k)));
  const z = e.reduce((s, x) => s + x, 0);
  return e.map((x) => x / z);
}

/** 2 的整数次幂写成 1/整数 */
function frac(x: number): string {
  return `1/${Math.round(1 / x)}`;
}

/** 图下面的读数 */
export function pbReadouts(method: number, h: number) {
  const w = pbWeights(method, h);
  let acc = 0;
  let half = 0;
  while (acc + w[half] < 0.5) acc += w[half++];
  const mu = pbSlope(h, PB_H);
  return {
    name: PB_METHODS[method],
    key: PB_KEYS[method],
    h,
    slope: frac(mu),
    far: `−${PB_T - 1}/${Math.round(1 / mu)}`,
    w0: w[0].toFixed(3),
    w31: w[PB_T - 1].toFixed(3),
    half,
    wide: new Set(Array.from({ length: 16 }, (_, k) => t5Bucket(-(16 + k), false))).size,
  };
}

/** 图的几何：左边是 32 × 32 的偏置矩阵（只画 j ≤ i），右边是最后一行的权重随距离的柱子 */
export const PBX = {
  W: 400,
  H: 200,
  X0: 44,
  Y0: 28,
  C: 4.4,
  BX0: 216,
  BW: 5.3,
  BAR: 3.9,
  BY: 168.8,
  SCALE: 340,
  TICK_Y: 183,
  NAME_Y: 196,
} as const;

/** 矩阵第 j 列的左边、第 i 行的上边 */
export function pbxCol(j: number): number {
  if (!(Number.isInteger(j) && j >= 0 && j < PB_T)) throw new Error(`column ${j} out of range`);
  return Number((PBX.X0 + j * PBX.C).toFixed(2));
}
export function pbxRow(i: number): number {
  if (!(Number.isInteger(i) && i >= 0 && i < PB_T)) throw new Error(`row ${i} out of range`);
  return Number((PBX.Y0 + i * PBX.C).toFixed(2));
}
/** 距离 k 那根柱子的左边和中线 */
export function pbxBar(k: number): number {
  if (!(Number.isInteger(k) && k >= 0 && k < PB_T)) throw new Error(`distance ${k} out of range`);
  return Number((PBX.BX0 + k * PBX.BW + (PBX.BW - PBX.BAR) / 2).toFixed(2));
}
export function pbxMid(k: number): number {
  return Number((pbxBar(k) + PBX.BAR / 2).toFixed(2));
}
/** 权重 w 的柱高 */
export function pbxH(w: number): number {
  if (!(w >= 0 && w <= 0.4)) throw new Error(`a weight in [0, 0.4], got ${w}`);
  return Number((w * PBX.SCALE).toFixed(2));
}
/** 格子的填色比例 e^(偏置)，三位小数 */
export function pbxFill(bias: number): number {
  if (!(bias <= 0)) throw new Error(`a bias of at most 0, got ${bias}`);
  return Number(Math.exp(bias).toFixed(3));
}
```

ALiBi 的矩阵、柱子和斜率按 2108.12409 §3 精确算（8 个头时 $m_h = 2^{-h}$）。T5 的桶号和 `transformers` v5.27.1 一样（单向、32 个桶、最远 128：距离 0 到 15 一个距离一个桶，16 到 127 按对数分到第 16 到 31 号，128 以后都是第 31 号）；T5 每个桶的偏置是学出来的，图里取 $-m_h$ 乘上这个桶里最近的距离，只是示意，Task 4 的页面在提示框里写明。`t5FirstDistance` 的循环到 128 为止，变异把 `<` 改成 `<=` 时也会停下。

- [ ] **Step 4: 组件**

新建 `src/components/viz/RelBiasExplorer.tsx`：

```tsx
import {
  PB_BUCKETS,
  PB_H,
  PB_HEAD_INIT,
  PB_KEYS,
  PB_MAX_DIST,
  PB_METHOD_INIT,
  PB_METHODS,
  PB_T,
  PBX,
  pbBias,
  pbReadouts,
  pbWeights,
  pbxBar,
  pbxCol,
  pbxFill,
  pbxH,
  pbxMid,
  pbxRow,
  t5FirstDistance,
} from '../../lib/rel-bias';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const N = PB_T * PBX.C;
const K_TICKS = [0, 8, 16, 24, 31];
const W_TICKS = [0, 0.2, 0.4];
const TOP = Number((PBX.BY - 0.4 * PBX.SCALE).toFixed(2));
/** decoder 里距离 16 到 31 分到的几个桶各自最近的距离 */
const STARTS = [16, 17, 18, 19, 20, 21].map(t5FirstDistance);
const yW = (w: number) => Number((PBX.BY - pbxH(w)).toFixed(2));
/** 距离 k 的那一格的左边（柱子在格里居中） */
const slotX = (k: number) => Number((PBX.BX0 + k * PBX.BW).toFixed(2));

/**
 * 左边：32 × 32 的因果偏置矩阵（只画 j ≤ i），每格的填色比例是 e^(偏置)，框出最后一行；
 * 右边：最后一行在内容分数都一样时的权重，按距离 i − j 排，虚线左边的柱子加起来刚过一半；T5 分桶时柱子下面的短线标出距离 16 到 31 分到的每个桶从哪个距离开始。
 * 联动 key：t5 / alibi（矩阵和第一行读数，T5 分桶时还有桶的短线，按开关的档 ↔ relative_position_bias.py 里 t5_bucket / alibi_bias 的 return）、
 * weight（柱子、虚线和第二行读数 ↔ causal_weights 的 return）、slopes（第三行读数 ↔ alibi_slopes 的 return）。
 */
export function BiasPlot({ method, h }: { method: number; h: number }) {
  const rd = pbReadouts(method, h);
  const w = pbWeights(method, h);
  const key = PB_KEYS[method];
  const halfX = slotX(rd.half + 1);
  const cells = [];
  for (let i = 0; i < PB_T; i++)
    for (let j = 0; j <= i; j++)
      cells.push(<rect key={`${i}-${j}`} className="pbx__cell" x={pbxCol(j)} y={pbxRow(i)} width={PBX.C} height={PBX.C} fillOpacity={pbxFill(pbBias(method, h, i, j))} />);
  return (
    <div className="pbx" data-method={method} data-h={h}>
      <Board
        width={PBX.W}
        height={PBX.H}
        label={`${rd.name}、第 ${h} 个头：最后一行内容分数都一样时，距离 0 的权重 ${rd.w0}，一半的权重落在距离 ${rd.half} 以内`}
      >
        <g className="pbx__mat" data-hl={key}>
          <rect className="pbx__hit" x={PBX.X0} y={PBX.Y0} width={N} height={N} />
          {cells}
          <rect className="pbx__frame" x={PBX.X0} y={PBX.Y0} width={N} height={N} />
        </g>
        <rect className="pbx__row" x={PBX.X0 - 1} y={pbxRow(PB_T - 1) - 0.5} width={N + 2} height={PBX.C + 1} />
        {[0, PB_T - 1].map((k) => (
          <g key={k}>
            <text className="pbx__tick" x={pbxCol(k) + PBX.C / 2} y={PBX.Y0 - 4} textAnchor="middle">
              {String(k)}
            </text>
            <text className="pbx__ytick" x={PBX.X0 - 4} y={pbxRow(k) + PBX.C / 2 + 3} textAnchor="end">
              {String(k)}
            </text>
          </g>
        ))}
        <text className="pbx__rowname" x={PBX.X0 + N / 2} y={PBX.Y0 - 4} textAnchor="middle">
          key 位置 j
        </text>
        <text className="pbx__rowname" x={PBX.X0 - 4} y={PBX.Y0 + N / 2 + 3} textAnchor="end">
          i
        </text>
        {W_TICKS.map((t) => (
          <g key={t}>
            <line className="pbx__grid" x1={PBX.BX0} y1={yW(t)} x2={PBX.BX0 + PB_T * PBX.BW} y2={yW(t)} />
            <text className="pbx__ytick" x={PBX.BX0 - 4} y={yW(t) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        <g className="pbx__bars" data-hl="weight">
          <rect className="pbx__bhit" x={PBX.BX0} y={TOP} width={PB_T * PBX.BW} height={PBX.BY - TOP} />
          {w.map((x, k) => (
            <rect key={k} className="pbx__bar" data-k={k} x={pbxBar(k)} y={yW(x)} width={PBX.BAR} height={pbxH(x)} />
          ))}
          <line className="pbx__hitline" x1={halfX} y1={TOP} x2={halfX} y2={PBX.BY} />
          <line className="pbx__half" x1={halfX} y1={TOP} x2={halfX} y2={PBX.BY} />
          <text className="pbx__hlabel" x={Number((halfX + 2).toFixed(2))} y={Number((TOP - 4).toFixed(2))}>
            一半
          </text>
        </g>
        {method === 0 && (
          <g className="pbx__buckets" data-hl="t5">
            {STARTS.map((k) => (
              <line key={k} className="pbx__bstart" x1={slotX(k)} y1={Number((PBX.BY + 1).toFixed(2))} x2={slotX(k)} y2={Number((PBX.BY + 4).toFixed(2))} />
            ))}
          </g>
        )}
        {K_TICKS.map((k) => (
          <text key={k} className="pbx__tick" x={pbxMid(k)} y={PBX.TICK_Y} textAnchor="middle">
            {String(k)}
          </text>
        ))}
        <text className="pbx__rowname" x={PBX.BX0 + PB_T * PBX.BW} y={PBX.NAME_Y} textAnchor="end">
          距离 i − j
        </text>
        <text className="pbx__rowname" x={PBX.BX0} y={PBX.NAME_Y}>
          最后一行的权重
        </text>
      </Board>
      <div className="pbx__read">
        <p className="pbx__row-read" data-hl={key}>
          {method === 1 ? (
            <>
              {`ALiBi：第 ${h} 个头的斜率 mₕ = `}
              <b data-v="slope">{rd.slope}</b>
              {'，距离 31 处的偏置 '}
              <b data-v="far">{rd.far}</b>
            </>
          ) : (
            <>
              {'T5 分桶：距离 0 到 15 一个距离一个桶，16 到 31 只分到 '}
              <b data-v="wide">{`${rd.wide}\u00a0个桶`}</b>
              {'（第 16 到 21 号），偏置是示意'}
            </>
          )}
        </p>
        <p className="pbx__row-read" data-hl="weight">
          {'最后一行内容分数都一样时：距离 0 的权重 '}
          <b data-v="w0">{rd.w0}</b>
          {'，距离 31 的 '}
          <b data-v="w31">{rd.w31}</b>
          {'，一半的权重落在距离 '}
          <b data-v="half">{`≤\u00a0${rd.half}`}</b>
          {' 以内'}
        </p>
        <p className="pbx__row-read" data-hl="slopes">
          {`${PB_H} 个头的斜率是 1/2、1/4、…、1/256，后一个是前一个的一半`}
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：「方法」开关（T5 分桶、ALiBi）和第几个头；导出给单元测试核对 */
export const PB_PARAMS = [
  { key: 'm', label: '方法', min: 0, max: PB_METHODS.length - 1, initial: PB_METHOD_INIT, format: (v: number) => PB_METHODS[v] },
  { key: 'h', label: 'head h', min: 1, max: PB_H, initial: PB_HEAD_INIT, format: (v: number) => String(v) },
];

export default function RelBiasExplorer() {
  return (
    <Explorable label="T5 的分桶偏置和 ALiBi 的线性偏置：切换方法、拖动第几个头，看 32 × 32 的偏置矩阵、最后一行的权重随距离怎样变和读数" params={PB_PARAMS}>
      {({ m, h }) => (
        <>
          <BiasPlot method={m} h={h} />
          <p className="pbx__note">
            {`设定：${PB_T} 个位置、${PB_H} 个头的因果注意力。左边第 i 行是 query 位置 i、第 j 列是 key 位置 j，只画 j ≤ i；每格的填色比例是 e 的偏置次方，也就是内容分数相同时这个偏置把未归一化的权重乘上多少，0 不填、1 填满。ALiBi 的偏置是 −mₕ·(i − j)，第 h 个头的斜率 mₕ = 2^(−8h/H)，${PB_H} 个头时就是 2^(−h)，按这个设定精确算出。T5 按 decoder 的分桶（单向、${PB_BUCKETS} 个桶、最远 ${PB_MAX_DIST}）：距离 0 到 15 一个距离一个桶，往后按对数分桶，图里 16 到 31 落进第 16 到 21 号桶。T5 每个桶的偏置是学出来的，图里取 −mₕ 乘上这个桶里最近的距离，只是示意，看得出哪些距离共用一个偏置，不代表学出来的值。右边是框出的最后一行（i = 31）在内容分数都一样时的权重，按距离 i − j 排，虚线左边的柱子加起来刚过一半；T5 分桶时柱子下面的短线是每个桶开始的距离（16、19、21、24、27、31），同一个桶里的柱子一样高。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

矩阵和柱子各垫一块透明的大矩形接指针，一半处的虚线垫一条透明的粗线；格子、框、柱子、虚线、短线、网格线和字自己不接指针。点亮矩阵时只给框描 2.5px 的 `--link-hl`，点亮柱子时柱子换成 `--link-hl` 的填充，格子和柱子都不描边（4.4 宽的格子、只隔 1.4 的柱子描了就连成一片）。这张图没有图例（颜色只有一种，读数写明哪个是哪个）。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/rel-bias.test.tsx`
Expected：`Tests  19 passed (19)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- RelBiasExplorer（relative-position-bias 的 Explorable；数据和几何在 src/lib/rel-bias.ts） ---------- */
.viz-svg .pbx__rowname { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .pbx__ytick, .viz-svg .pbx__tick, .viz-svg .pbx__hlabel { font-size: 9px; fill: var(--text-2); }
.viz-svg .pbx__rowname, .viz-svg .pbx__ytick, .viz-svg .pbx__tick, .viz-svg .pbx__hlabel { pointer-events: none; }
.pbx__cell { fill: var(--accent); stroke: none; }
.pbx__frame { fill: none; stroke: var(--border); stroke-width: 1; }
.pbx__row { fill: none; stroke: var(--text); stroke-width: 1.5; }
.pbx__grid { stroke: var(--border); stroke-width: 1; }
.pbx__bar { fill: var(--accent); stroke: none; }
.pbx__half { stroke: var(--text); stroke-width: 1.5; stroke-dasharray: 4 3; }
.pbx__bstart { stroke: var(--text); stroke-width: 1; }
/* 格子和柱子很小、虚线很细：矩阵和柱子各垫一块透明的大矩形，虚线垫一条透明的粗线接指针，别的都不接 */
.viz-svg .pbx__cell, .viz-svg .pbx__frame, .viz-svg .pbx__row, .viz-svg .pbx__grid, .viz-svg .pbx__bar, .viz-svg .pbx__half, .viz-svg .pbx__bstart { pointer-events: none; }
.viz-svg .pbx__hit, .viz-svg .pbx__bhit, .viz-svg [data-hl-on] .pbx__hit, .viz-svg [data-hl-on] .pbx__bhit { fill: transparent; stroke: none; pointer-events: all; }
.viz-svg .pbx__hitline, .viz-svg [data-hl-on] .pbx__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: stroke; }
.viz-svg [data-hl-on] .pbx__frame { stroke: var(--link-hl); stroke-width: 2.5px; }
/* 全站的规则给点亮的组里每个矩形描 2.5px 的 --link-hl：格子 4.4 宽、柱子之间只隔 1.4，描了就连成一片，所以格子和柱子不描边 */
.viz-svg [data-hl-on] .pbx__cell { stroke: none; }
.viz-svg [data-hl-on] .pbx__bar { fill: var(--link-hl); stroke: none; }
.viz-svg [data-hl-on] .pbx__half { stroke: var(--link-hl); stroke-width: 2.5px; }
.viz-svg [data-hl-on] .pbx__bstart { stroke: var(--link-hl); stroke-width: 2px; }
.pbx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.pbx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.pbx__read b { color: var(--accent); white-space: nowrap; }
.pbx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.pbx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/rel-bias.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/13b-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 43 条改 `src/lib/rel-bias.ts`，第 44 到 66 条改 `src/components/viz/RelBiasExplorer.tsx`：

1. `return 2 ** ((-8 * h) / H);` 改成 `return 2 ** ((-8 * (h - 1)) / H);`（第 1 个头的斜率写成 1）：`9 failed`
2. `return 2 ** ((-8 * h) / H);` 改成 `return 2 ** ((-4 * h) / H);`（公比写成 2^(−4/H)）：`9 failed`
3. `if (!(Number.isInteger(H) && H >= 1 && (H & (H - 1)) === 0))` 改成 `if (!(Number.isInteger(H) && H >= 1))`（不是 2 的幂的头数也按同一个公式算）：`1 failed`
4. `if (!(Number.isInteger(h) && h >= 1 && h <= H))` 改成 `if (!(Number.isInteger(h) && h >= 1 && h < H))`：`11 failed`
5. `const dist = method === 1 ? i - j : t5FirstDistance(t5Bucket(j - i, false));` 改成 `const dist = method === 1 ? j - i : t5FirstDistance(t5Bucket(j - i, false));`（ALiBi 的偏置变成正的）：`10 failed`
6. `const dist = method === 1 ? i - j : t5FirstDistance(t5Bucket(j - i, false));` 改成 `const dist = method === 1 ? i - j : t5FirstDistance(t5Bucket(i - j, false));`（rel 的符号反了，decoder 把所有距离放进桶 0）：`7 failed`
7. `const dist = method === 1 ? i - j : t5FirstDistance(t5Bucket(j - i, false));` 改成 `const dist = method === 1 ? i - j : t5FirstDistance(t5Bucket(j - i, true));`（图里用了双向的分桶）：`6 failed`
8. `return -mu * dist;` 改成 `return -dist / 8;`（偏置不看头）：`6 failed`
9. `const maxExact = nb / 2;` 改成 `const maxExact = nb / 2 - 1;`（一个距离一个桶的边界早了一个）：`10 failed`
10. `const large = maxExact + Math.floor(` 改成 `const large = maxExact + Math.round(`：`10 failed`
11. `return out + Math.min(large, nb - 1);` 改成 `return out + Math.min(large, nb);`（最后一个桶多出一个）：`3 failed`
12. `return out + Math.min(large, nb - 1);` 改成 `return out + large;`（远处不截断）：`3 failed`
13. `if (rel > 0) out += nb;` 改成 `if (rel >= 0) out += nb;`：`1 failed`
14. `n = Math.abs(rel);` 改成 `n = Math.max(rel, 0);`（双向时只看后面的 key）：`1 failed`
15. `n = Math.max(-rel, 0);` 改成 `n = Math.abs(rel);`（单向时把后面的 key 也按距离分桶）：`1 failed`
16. 删掉 `    nb = nb / 2;` 这一行（双向时桶数不减半）：`2 failed`
17. `Math.log(n / maxExact) / Math.log(maxDistance / maxExact)` 改成 `Math.log(n / maxExact) / Math.log(maxDistance)`：`10 failed`
18. `* (nb - maxExact));` 改成 `* nb);`：`11 failed`
19. `if (!(Number.isInteger(numBuckets) && numBuckets >= 4 && numBuckets % 4 === 0))` 改成 `if (!(Number.isInteger(numBuckets) && numBuckets % 4 === 0))`：`1 failed`
20. `if (!(maxDistance > maxExact))` 改成 `if (!(maxDistance >= maxExact))`：`1 failed`
21. `if (!Number.isInteger(rel)) throw new Error(` 改成 `if (Number.isNaN(rel)) throw new Error(`（小数的 rel 也收）：`1 failed`
22. `t5Bucket(-n, false) < b) n++;` 改成 `t5Bucket(-n, false) <= b) n++;`（取成下一个桶的第一个距离）：`7 failed`
23. `if (!(Number.isInteger(b) && b >= 0 && b < PB_BUCKETS))` 改成 `if (!(Number.isInteger(b) && b >= 0 && b <= PB_BUCKETS))`：`1 failed`
24. `j >= 0 && j <= i && i < PB_T))` 改成 `j >= 0 && j <= i && i <= PB_T))`：`1 failed`
25. `const i = PB_T - 1;` 改成 `const i = PB_T - 2;`（取倒数第二行）：`12 failed`
26. `Math.exp(pbBias(method, h, i, i - k))` 改成 `Math.exp(pbBias(method, h, i, k))`（按 key 的位置排，不按距离排）：`4 failed`
27. `return e.map((x) => x / z);` 改成 `return e;`（不归一化）：`10 failed`
28. `while (acc + w[half] < 0.5) acc += w[half++];` 改成 `while (acc < 0.5) acc += w[half++];`（虚线右移一根）：`4 failed`
29. `slope: frac(mu),` 改成 `slope: frac(mu / 2),`：`2 failed`
30. `${PB_T - 1}/${Math.round(1 / mu)}` 改成 `${PB_T}/${Math.round(1 / mu)}`：`2 failed`
31. `w0: w[0].toFixed(3),` 改成 `w0: w[1].toFixed(3),`：`2 failed`
32. `w31: w[PB_T - 1].toFixed(3),` 改成 `w31: w[PB_T - 2].toFixed(3),`：`2 failed`
33. `{ length: 16 }, (_, k) => t5Bucket(-(16 + k), false)` 改成 `{ length: 15 }, (_, k) => t5Bucket(-(16 + k), false)`（只数到距离 30）：`2 failed`
34. `export const PB_HEAD_INIT = 4;` 改成 `export const PB_HEAD_INIT = 3;`：`3 failed`
35. `export const PB_METHOD_INIT = 1;` 改成 `export const PB_METHOD_INIT = 0;`：`3 failed`
36. `export const PB_KEYS: readonly string[] = ['t5', 'alibi'];` 改成 `export const PB_KEYS: readonly string[] = ['alibi', 't5'];`：`5 failed`
37. `export const PB_MAX_DIST = 128;` 改成 `export const PB_MAX_DIST = 64;`：`11 failed`
38. `return Number((PBX.X0 + j * PBX.C).toFixed(2));` 改成 `return Number((PBX.X0 + j * PBX.BW).toFixed(2));`：`2 failed`
39. `return Number((PBX.BX0 + k * PBX.BW + (PBX.BW - PBX.BAR) / 2).toFixed(2));` 改成 `return Number((PBX.BX0 + k * PBX.BW).toFixed(2));`（柱子不居中）：`2 failed`
40. `return Number((w * PBX.SCALE).toFixed(2));` 改成 `return Number((w * 300).toFixed(2));`：`3 failed`
41. `return Number(Math.exp(bias).toFixed(3));` 改成 `return Number(Math.exp(bias / 2).toFixed(3));`：`2 failed`
42. `if (!(w >= 0 && w <= 0.4))` 改成 `if (!(w >= 0 && w <= 0.5))`：`1 failed`
43. `if (!(bias <= 0))` 改成 `if (!(bias < 0))`：`8 failed`
44. `x={pbxCol(j)} y={pbxRow(i)}` 改成 `x={pbxCol(i)} y={pbxRow(j)}`（矩阵转置，画成上三角）：`1 failed`
45. `for (let j = 0; j <= i; j++)` 改成 `for (let j = 0; j < i; j++)`（不画对角线）：`1 failed`
46. `fillOpacity={pbxFill(pbBias(method, h, i, j))}` 改成 `fillOpacity={pbxFill(pbBias(1, h, i, j))}`（T5 时也画 ALiBi 的矩阵）：`1 failed`
47. `y={pbxRow(PB_T - 1) - 0.5}` 改成 `y={pbxRow(0) - 0.5}`（框出第一行）：`1 failed`
48. `<g className="pbx__mat" data-hl={key}>` 改成 `<g className="pbx__mat" data-hl="alibi">`：`1 failed`
49. `<g className="pbx__bars" data-hl="weight">` 改成 `<g className="pbx__bars" data-hl={key}>`：`2 failed`
50. `const halfX = slotX(rd.half + 1);` 改成 `const halfX = slotX(rd.half);`（虚线画在那根柱子的左边）：`1 failed`
51. `y={yW(x)} width={PBX.BAR}` 改成 `y={TOP} width={PBX.BAR}`（柱子从顶上往下长）：`1 failed`
52. `{method === 0 && (` 改成 `{method === 1 && (`（短线跟着 ALiBi 出现）：`2 failed`
53. `const STARTS = [16, 17, 18, 19, 20, 21].map(t5FirstDistance);` 改成 `const STARTS = [16, 17, 18, 19, 20, 21];`（短线画在桶号上）：`1 failed`
54. `x={pbxMid(k)} y={PBX.TICK_Y}` 改成 `x={pbxBar(k)} y={PBX.TICK_Y}`（距离的刻度没对准柱子中线）：`1 failed`
55. `const W_TICKS = [0, 0.2, 0.4];` 改成 `const W_TICKS = [0, 0.1, 0.2];`：`1 failed`
56. `<p className="pbx__row-read" data-hl={key}>` 改成 `<p className="pbx__row-read">`：`2 failed`
57. `<p className="pbx__row-read" data-hl="slopes">` 改成 `<p className="pbx__row-read" data-hl="alibi">`：`2 failed`
58. `{method === 1 ? (` 改成 `{method === 0 ? (`（两种方法的第一行读数对调）：`1 failed`
59. `<b data-v="w0">{rd.w0}</b>` 改成 `<b data-v="w0">{rd.w31}</b>`：`1 failed`
60. `≤\u00a0${rd.half}` 改成 `≤ ${rd.half}`（不换行空格写成普通空格）：`1 failed`
61. `一半的权重落在距离 ${rd.half} 以内` 改成 `一半的权重落在距离 ${rd.half + 1} 以内`（图的说明差一）：`1 failed`
62. `{ key: 'h', label: 'head h',` 改成 `{ key: 'h', label: 'h',`：`2 failed`
63. `min: 1, max: PB_H, initial: PB_HEAD_INIT` 改成 `min: 1, max: PB_H - 1, initial: PB_HEAD_INIT`：`1 failed`
64. `format: (v: number) => PB_METHODS[v] }` 改成 `format: (v: number) => PB_METHODS[1 - v] }`（开关的两档写反）：`2 failed`
65. `同一个桶里的柱子一样高。` 改成 `同一个桶里的柱子不一样高。`：`1 failed`
66. `const yW = (w: number) => Number((PBX.BY - pbxH(w)).toFixed(2));` 改成 `const yW = (w: number) => Number((PBX.BY + pbxH(w)).toFixed(2));`（柱子和网格往下画）：`2 failed`

lib 的几条是 brief 点名的几种错（斜率不成等比、公比写错、偏置的符号、$|i - j|$ 和 $j - i$、一个距离一个桶和按对数分桶的边界差一、最远距离不截断、单向和双向混了）和守卫、边界、几何，守卫的每一侧都放宽或收紧一格；组件的几条是矩阵的格子和框、柱子、一半处的虚线、短线的位置和个数、刻度和行名、读数的 key 和写法、说明里的句子，第 62 到 64 条是 `PB_PARAMS` 的名字、范围和两档的顺序。

- [ ] **Step 8: README**

`README.md`，图组件清单里 `RopeExplorer` 那一条的开头（13a 没有改它；Task 1 在它前面插了 `AbsPosExplorer`），前面插一条 `RelBiasExplorer`，排在 `AbsPosExplorer` 后面：

原文：

```yaml
  - `RopeExplorer`（rope）：Explorable，拖动 query 位置 m 和 key 位置 n；
```

改成：

```yaml
  - `RelBiasExplorer`（relative-position-bias 的 Explorable，`client:visible`）：32 个位置、8 个头的因果注意力。左边是一个头的 32 × 32 偏置矩阵（只画 j ≤ i，每格的填色比例 e^(偏置)），框出最后一行；右边是最后一行（i = 31）在内容分数都一样时的权重，按距离 i − j = 0 到 31 排成 32 根柱子，虚线标出一半的权重落到哪根柱子为止。两个滑块是「方法」（T5 分桶、ALiBi，初值 ALiBi）和「head h」（1 到 8，初值 4）。ALiBi 的偏置是 −mₕ·(i − j)，mₕ = 2^(−8h/8) = 2^(−h)，精确；T5 按 decoder 的分桶（单向、32 个桶、最远 128，和 `transformers` v5.27.1 的 `_relative_position_bucket` 一样），每个桶的偏置取 −mₕ 乘上这个桶里最近的距离（示意），距离 16 到 31 只落进第 16 到 21 号桶，柱子下面的短线标出这几个桶的起点（16、19、21、24、27、31）。三行读数：ALiBi 的斜率和距离 31 处的偏置（T5 时换成 16 到 31 分到几个桶）、距离 0 和 31 的权重和一半的权重落在的距离、8 个头的斜率（静态）。数据和几何在 `src/lib/rel-bias.ts`（`pbSlope`、`t5Bucket`、`t5FirstDistance`、`pbBias`、`pbWeights`、`pbReadouts`）。滑块的参数导出成 `PB_PARAMS` 给单元测试核对。联动 key：`t5` / `alibi`（按开关的档：矩阵、T5 时的短线和第一行读数）、`weight`（柱子、虚线和第二行读数）、`slopes`（第三行读数）。
  - `RopeExplorer`（rope）：Explorable，拖动 query 位置 m 和 key 位置 n；
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  141 passed (141)`、`Tests  1338 passed (1338)`（多了 `rel-bias.test.tsx` 的 19 个）；pytest `1171 passed`（和 Task 2 一样）；`125 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1171 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1714 passed`、`12 skipped`（和 Task 2 一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "pbx__" src/styles/viz.css`
Expected：`23`（新加的一节里写了 `pbx__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/lib/rel-bias.ts src/components/viz/RelBiasExplorer.tsx tests/unit/rel-bias.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/13b-logs/figabbr.py src/components/viz/RelBiasExplorer.tsx src/lib/rel-bias.ts`
Expected：`RelBiasExplorer.tsx []` 和 `rel-bias.ts []`（`T5` 只有一个大写字母，`ALiBi` 大小写混合，构建都不查）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/rel-bias.ts src/components/viz/RelBiasExplorer.tsx tests/unit/rel-bias.test.tsx src/styles/viz.css README.md
git commit -m "feat: RelBiasExplorer, relative-position-bias's Explorable: one head of a 32-position, 8-head causal attention, its 32 x 32 bias matrix (j <= i only, each cell filled e^(bias)) with the last row framed, and that row's weights over the distance i - j = 0 to 31 as 32 bars with a dashed line where half the weight is reached; a 「方法」 switch (T5 分桶, ALiBi; ALiBi first) and a 「head h」 slider (1 to 8, 4 first); ALiBi exact with slope 2^(-h), T5 bucketed as transformers v5.27.1's _relative_position_bucket does for a decoder (32 buckets up to 128) with each bucket's bias -m_h times the nearest distance in it (captioned 示意), so distances 16 to 31 share buckets 16 to 21 and short marks under the bars show where each starts (16, 19, 21, 24, 27, 31); readouts of the slope and the bias at distance 31 (with T5, how many buckets 16 to 31 fall into), the weights at 0 and 31 and the half-weight distance, and the 8 slopes; data and geometry in src/lib/rel-bias.ts with guards on both sides and the bucket search bounded at 128, PB_PARAMS exported, the keys t5, alibi, weight and slopes, a unit test pinning every cell, bar, mark, tick, readout and slider label (66 mutations killed), the pbx__ CSS section and README's figure list (Vitest 141 files / 1338 tests, pytest 1171, 125 pages)"
```

---

### Task 4: relative-position-bias 知识点（Explorable 在 Task 3），rope-interpolation 指过来

**推荐模型：** standard（解法、测试、页面、spec 照抄；rope-interpolation 两处、absolute-position 和它的 spec 三处、README 两处各按原文替换）

**Files:**
- Create: `solutions/position-encoding/relative_position_bias.py`、`solutions/position-encoding/test_relative_position_bias.py`、`src/content/topics/position-encoding/relative-position-bias.mdx`、`tests/e2e/relative-position-bias.spec.ts`
- Modify: `src/content/topics/position-encoding/rope-interpolation.mdx`（`related` 和一条追问的一句）、`src/content/topics/position-encoding/absolute-position.mdx`（`related`）、`tests/e2e/absolute-position.spec.ts`（`related` 的断言；模块的顺序和首页卡片改由本页的 spec 查）、`README.md`（联动 key、解法清单）

**Interfaces:**
- Consumes：Task 3 的 `RelBiasExplorer`（默认导出，`client:visible`；滑块名「方法」「head h」；联动 key `t5`、`alibi`、`weight`、`slopes`；类名和读数的 `b[data-v]` 见 Task 3 的 Produces）和 `src/lib/rel-bias.ts` 的 `pbBias`、`pbReadouts`、`t5FirstDistance`（本任务的 `figure_bias_row`、`figure_readouts`、`first_distance` 和它们逐个对上）；Task 2 写的 absolute-position 的 `related` 和它的 spec 的两处；rope-interpolation 的 `related` 和讲 2611.31113 的那条追问（13a 写的）、README 里 rope 的两个 key 和 `position-encoding/rope.py` 那一条（Task 2 已经在它们前面插了 absolute-position 的段落，本任务接在 Task 2 那一段后面，见「依赖已有页面的原文」）。
- Produces：
  - `solutions/position-encoding/relative_position_bias.py`（NumPy，必做）：region 里的 `alibi_slopes(n_heads)`、`alibi_bias(T, slopes)`、`t5_bucket(rel, bidirectional, num_buckets=32, max_distance=128)`、`shaw_index(rel, k)`、`causal_weights(scores, bias)`；region 外的常数 `METHODS`、`KEYS`、`_pow2_slopes(n)`、`first_distance(b)`、`figure_bias_row(method, h)`、`figure_readouts(method, h)`。代码里挂的 key：`slopes`、`alibi`、`t5`、`weight`，各一行。
  - 页面 `position-encoding/relative-position-bias`：标题「相对位置与注意力偏置：Shaw、T5 bias 与 ALiBi」，`order: 2`，6 道题 `relbias-ways`（概念）、`relbias-xl`（概念）、`relbias-alibi-calc`（计算）、`relbias-compare`（对比）、`relbias-content`（开放）、`relbias-code`（手撕）；`related: [absolute-position, rope-interpolation]`（Task 6 在末尾加 nope-interleaved）。
  - absolute-position 的 `related` 变成 `[rope, relative-position-bias]`；rope-interpolation 的 `related` 末尾加 relative-position-bias（共 4 个），讲 2611.31113 的那条追问的末尾指向本页。absolute-position 的 spec 只查它排第一，模块的顺序和首页「位置编码」卡片由本页的 spec 查（Task 6 再挪到 nope-interleaved 的 spec）。README 的联动 key 清单在 absolute-position 那一段后面多了本页的一段、解法清单在 `absolute_position.py` 后面多了 `relative_position_bias.py` 一条。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/position-encoding/test_relative_position_bias.py`：

```python
import math

import numpy as np
import pytest

from relative_position_bias import (
    alibi_bias,
    alibi_slopes,
    causal_weights,
    figure_bias_row,
    figure_readouts,
    first_distance,
    shaw_index,
    t5_bucket,
)

# decoder 的分桶：距离 0 到 31 各自的桶、每个桶里最近的距离，和 tests/unit/rel-bias.test.tsx 的 DEC、FIRST 一样
DEC = list(range(16)) + [16, 16, 16, 17, 17, 18, 18, 18, 19, 19, 19, 20, 20, 20, 20, 21]
FIRST = list(range(16)) + [16, 19, 21, 24, 27, 31, 35, 40, 46, 52, 59, 67, 77, 87, 99, 113]
# h = 1 到 8 的读数，和单元测试的 W0、W31、HALF 一样
W0 = {
    0: ['0.393', '0.220', '0.118', '0.069', '0.048', '0.039', '0.035', '0.033'],
    1: ['0.393', '0.221', '0.120', '0.070', '0.049', '0.039', '0.035', '0.033'],
}
W31 = ['0.000', '0.000', '0.002', '0.010', '0.018', '0.024', '0.028', '0.029']
HALF = [1, 2, 5, 9, 12, 14, 15, 15]
# atol 1e-15：2 的非整数次幂按两种次序算，差在末位；权重是 32 个 exp 的和，也只差末位
ATOL = 1e-15


def test_alibi_slopes_for_a_power_of_2_are_a_geometric_sequence_starting_at_2_to_the_minus_8_over_h():
    assert alibi_slopes(8).tolist() == [2.0 ** -h for h in range(1, 9)]
    np.testing.assert_allclose(alibi_slopes(16), [2 ** (-h / 2) for h in range(1, 17)], rtol=0, atol=ATOL)
    np.testing.assert_allclose(alibi_slopes(16)[1:] / alibi_slopes(16)[:-1], 2 ** -0.5, rtol=0, atol=ATOL)
    assert alibi_slopes(1).tolist() == [2.0 ** -8]
    assert alibi_slopes(2).tolist() == [2.0 ** -4, 2.0 ** -8]
    # 最后一个头的斜率总是 2^(−8)
    for n in (1, 2, 4, 8, 16, 32, 64):
        assert abs(alibi_slopes(n)[-1] - 2 ** -8) < ATOL


def test_alibi_slopes_for_other_head_counts_take_the_nearest_power_of_2_then_every_other_slope_of_twice_as_many():
    s12 = alibi_slopes(12)
    np.testing.assert_allclose(s12, [2 ** -h for h in range(1, 9)] + [2 ** -0.5, 2 ** -1.5, 2 ** -2.5, 2 ** -3.5], rtol=0, atol=ATOL)
    assert alibi_slopes(6).tolist() == [2.0 ** -2, 2.0 ** -4, 2.0 ** -6, 2.0 ** -8, 2.0 ** -1, 2.0 ** -3]
    assert alibi_slopes(3).tolist() == [2.0 ** -4, 2.0 ** -8, 2.0 ** -2]
    # 头数加一，只在后面补一个，前面的不动；补的斜率不在前面那组里
    np.testing.assert_allclose(alibi_slopes(13)[:12], s12, rtol=0, atol=ATOL)
    assert len(alibi_slopes(13)) == 13 and alibi_slopes(13)[12] not in s12
    # 守卫的两侧：1 个头能过（上面），0、−1 和小数报错
    for bad in (0, -1, 2.5):
        with pytest.raises(ValueError, match=f'the number of heads must be a positive integer, got {bad}'):
            alibi_slopes(bad)


def test_alibi_bias_is_minus_slope_times_distance_below_the_diagonal_and_minus_infinity_above():
    b = alibi_bias(5, [0.5, 0.25])
    assert b.shape == (2, 5, 5)
    for h, mu in enumerate((0.5, 0.25)):
        for i in range(5):
            for j in range(5):
                assert b[h, i, j] == (-mu * (i - j) if j <= i else -math.inf)
    assert b[0, 4].tolist() == [-2.0, -1.5, -1.0, -0.5, 0.0]
    assert alibi_bias(1, [1.0]).tolist() == [[[0.0]]]
    for bad in (0, 1.5):
        with pytest.raises(ValueError, match=f'the number of positions T must be a positive integer, got {bad}'):
            alibi_bias(bad, [0.5])


def test_t5_decoder_buckets_one_per_distance_below_16_then_logarithmic_up_to_128():
    assert t5_bucket(-np.arange(32), False).tolist() == DEC
    assert [first_distance(b) for b in range(32)] == FIRST
    assert t5_bucket(-np.array([112, 113, 127, 128, 1000]), False).tolist() == [30, 31, 31, 31, 31]
    # 单向时 key 在 query 后面的都落进桶 0
    assert t5_bucket(np.array([1, 5, 1000]), False).tolist() == [0, 0, 0]
    for b in range(1, 32):
        assert int(t5_bucket(-FIRST[b], False)) == b
        assert int(t5_bucket(-(FIRST[b] - 1), False)) == b - 1


def test_t5_encoder_buckets_give_half_the_buckets_to_keys_after_the_query():
    rel = np.array([0, 7, -7, 11, 12, -11, -12, 90, 91, -90, -91, 1000, -1000])
    assert t5_bucket(rel, True).tolist() == [0, 23, 7, 24, 25, 8, 9, 30, 31, 14, 15, 31, 15]
    assert t5_bucket(np.arange(1, 8), True).tolist() == list(range(17, 24))
    assert t5_bucket(-np.arange(1, 8), True).tolist() == list(range(1, 8))
    out = t5_bucket(np.arange(-40, 41).reshape(9, 9), True)
    assert out.shape == (9, 9) and np.issubdtype(out.dtype, np.integer)


def test_t5_buckets_in_float32_as_transformers_computes_them_are_the_same_up_to_2000():
    n = np.arange(2000)
    for bidirectional, nb in ((False, 32), (True, 16)):
        me = nb // 2
        r32 = np.log(np.maximum(n, me).astype(np.float32) / np.float32(me)) / np.float32(math.log(128 / me))
        large = np.minimum(me + (r32 * (nb - me)).astype(np.int64), nb - 1)
        want = np.where(n < me, n, large)
        assert t5_bucket(-n, bidirectional).tolist() == want.tolist()


def test_t5_bucket_count_and_farthest_distance_change_the_buckets_with_guards_on_both_sides():
    assert t5_bucket(-np.arange(40), False, 8, 32).tolist() == [0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 5, 5] + [6] * 8 + [7] * 20
    assert t5_bucket(-np.array([16, 20, 23, 24, 31, 32, 63, 64, 100]), False, 32, 64).tolist() == [16, 18, 20, 20, 23, 24, 31, 31, 31]
    assert t5_bucket(-np.array([2, 3]), False, 4, 3).tolist() == [2, 3]
    assert int(t5_bucket(-16, False, 32, 17)) == 16
    with pytest.raises(ValueError, match='relative positions must be integers, got dtype float64'):
        t5_bucket(np.array([0.5]), False)
    for bad in (6, 0, 2):
        with pytest.raises(ValueError, match=f'the number of buckets must be a positive multiple of 4, got {bad}'):
            t5_bucket(-1, False, bad)
    with pytest.raises(ValueError, match='max_distance must be larger than 16, got 16'):
        t5_bucket(-1, False, 32, 16)
    with pytest.raises(ValueError, match='max_distance must be larger than 8, got 8'):
        t5_bucket(-1, True, 32, 8)
    for bad in (32, -1):
        with pytest.raises(ValueError, match=f'bucket {bad} out of range'):
            first_distance(bad)


def test_shaw_clips_distances_past_k_into_a_table_of_2k_plus_1_rows():
    assert shaw_index(np.arange(-5, 6), 2).tolist() == [0, 0, 0, 0, 1, 2, 3, 4, 4, 4, 4]
    rows = shaw_index(np.arange(-100, 101), 16)
    assert rows.min() == 0 and rows.max() == 32 and len(set(rows.tolist())) == 33
    # i − j 和 j − i 落在不同的行：表分得出前后
    assert int(shaw_index(3, 16)) != int(shaw_index(-3, 16))
    assert int(shaw_index(0, 1)) == 1
    for bad in (0, 1.5):
        with pytest.raises(ValueError, match=f'the clipping distance k must be a positive integer, got {bad}'):
            shaw_index(0, bad)


def test_causal_weights_rows_sum_to_one_and_masked_keys_get_zero():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(2, 6, 6))
    w = causal_weights(scores, alibi_bias(6, [0.5, 0.125]))
    np.testing.assert_allclose(w.sum(axis=-1), 1.0, rtol=0, atol=ATOL)
    assert (w[:, np.triu_indices(6, 1)[0], np.triu_indices(6, 1)[1]] == 0).all()
    assert w[0, 0, 0] == 1.0
    # 内容分数都一样时，ALiBi 的一行是等比的：w_k ∝ e^(−m_h·k)
    r = math.exp(-0.5)
    row = causal_weights(np.zeros(32), alibi_bias(32, [0.5])[0, 31])
    np.testing.assert_allclose(row[::-1], [r ** k * (1 - r) / (1 - r ** 32) for k in range(32)], rtol=0, atol=ATOL)
    # 分数整体加一个常数不改变权重
    np.testing.assert_allclose(causal_weights(scores + 3.0, alibi_bias(6, [0.5, 0.125])), w, rtol=0, atol=1e-12)


def test_figure_bias_row_is_exact_alibi_or_the_t5_sketch_with_equal_bias_inside_a_bucket():
    for h in range(1, 9):
        mu = 2.0 ** -h
        assert figure_bias_row(1, h).tolist() == [-mu * k for k in range(32)]
        t5 = figure_bias_row(0, h)
        assert t5.tolist() == [-mu * FIRST[DEC[k]] for k in range(32)]
        for k in range(1, 32):
            assert (t5[k] == t5[k - 1]) == (DEC[k] == DEC[k - 1])
    for bad in (2, -1):
        with pytest.raises(ValueError, match=f'the method switch is 0 or 1, got {bad}'):
            figure_bias_row(bad, 1)
    for bad in (0, 9):
        with pytest.raises(ValueError, match=f'head {bad} out of range 1 to 8'):
            figure_bias_row(1, bad)


def test_figure_readouts_equal_the_typescript_ones():
    for m in (0, 1):
        rs = [figure_readouts(m, h) for h in range(1, 9)]
        assert [r['w0'] for r in rs] == W0[m]
        assert [r['w31'] for r in rs] == W31
        assert [r['half'] for r in rs] == HALF
        assert [r['slope'] for r in rs] == [f'1/{2 ** h}' for h in range(1, 9)]
        assert [r['far'] for r in rs] == [f'−31/{2 ** h}' for h in range(1, 9)]
        assert [r['wide'] for r in rs] == [6] * 8
        assert (rs[2]['name'], rs[2]['key'], rs[2]['h']) == (('T5 分桶', 'ALiBi')[m], ('t5', 'alibi')[m], 3)
    # 没有读数挨着四舍五入的中点，累加的权重也不挨着 0.5
    worst, margin = 1.0, 1.0
    for m in (0, 1):
        for h in range(1, 9):
            w = causal_weights(np.zeros(32), figure_bias_row(m, h))
            worst = min(worst, abs((w[0] * 1000) % 1 - 0.5), abs((w[-1] * 1000) % 1 - 0.5))
            margin = min(margin, float(np.min(np.abs(np.cumsum(w) - 0.5))))
            half = figure_readouts(m, h)['half']
            assert w[: half + 1].sum() >= 0.5 > w[:half].sum()
    assert worst > 0.01
    assert margin > 5e-5
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/position-encoding/test_relative_position_bias.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'relative_position_bias'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/position-encoding/relative_position_bias.py`：

```python
"""相对位置与注意力偏置（relative-position-bias 的手撕）：ALiBi 的斜率（含不是 2 的幂的头数）和偏置矩阵、T5 的分桶、Shaw 的截断，和带偏置的因果 softmax 的权重（NumPy）。

图的 TypeScript 孪生是 src/lib/rel-bias.ts，figure_readouts 和它的 pbReadouts 逐个对上。
"""
import math

import numpy as np

T, H = 32, 8  # 图的设定：32 个位置、8 个头
METHODS = ('T5 分桶', 'ALiBi')
KEYS = ('t5', 'alibi')


def _pow2_slopes(n):
    start = 2.0 ** (-8.0 / n)
    return [start ** (k + 1) for k in range(n)]


# @region:main
def alibi_slopes(n_heads):
    # @step:1 头数是 2 的幂时，斜率是首项和公比都为 2^(−8/H) 的等比数列
    if not (isinstance(n_heads, int) and n_heads >= 1):
        raise ValueError(f'the number of heads must be a positive integer, got {n_heads}')
    if n_heads & (n_heads - 1) == 0:
        return np.array(_pow2_slopes(n_heads))  # @hl:slopes
    # @step:2 不是 2 的幂时先取最近的 2 的幂 c 的 c 个斜率，再从 2c 个头的斜率里隔一个取一个，补够 H 个
    c = 2 ** math.floor(math.log2(n_heads))
    return np.array(_pow2_slopes(c) + _pow2_slopes(2 * c)[0::2][: n_heads - c])


def alibi_bias(T, slopes):
    # @step:3 第 h 个头给 query i、key j 加 −m_h·(i − j)，j > i 的位置被因果 mask 盖住
    if not (isinstance(T, int) and T >= 1):
        raise ValueError(f'the number of positions T must be a positive integer, got {T}')
    i = np.arange(T)[:, None]
    j = np.arange(T)[None, :]
    dist = (i - j).astype(float)
    # ⚠️ 距离是 i − j ≥ 0，偏置是它乘上 −m_h：离得越远减得越多
    bias = -np.asarray(slopes, dtype=float)[:, None, None] * dist
    return np.where(j <= i, bias, -np.inf)  # @hl:alibi


def t5_bucket(rel, bidirectional, num_buckets=32, max_distance=128):
    # @step:4 rel = key 的位置 − query 的位置；双向时一半的桶给 rel > 0，单向时只看往回的距离
    rel = np.asarray(rel)
    if not np.issubdtype(rel.dtype, np.integer):
        raise ValueError(f'relative positions must be integers, got dtype {rel.dtype}')
    if not (isinstance(num_buckets, int) and num_buckets >= 4 and num_buckets % 4 == 0):
        raise ValueError('the number of buckets must be a positive multiple of 4, '
                         f'got {num_buckets}')
    out = np.zeros_like(rel)
    if bidirectional:
        num_buckets //= 2
        out = out + (rel > 0) * num_buckets
        n = np.abs(rel)
    else:
        n = np.maximum(-rel, 0)
    max_exact = num_buckets // 2
    if not max_distance > max_exact:
        raise ValueError(f'max_distance must be larger than {max_exact}, '
                         f'got {max_distance}')
    # @step:5 近处一个距离一个桶，远处按对数分桶，超过的都落进最后一个桶
    span = math.log(max_distance / max_exact)
    ratio = np.log(np.maximum(n, max_exact) / max_exact) / span
    large = max_exact + np.floor(ratio * (num_buckets - max_exact))
    large = np.minimum(large, num_buckets - 1).astype(n.dtype)
    return out + np.where(n < max_exact, n, large)  # @hl:t5


def shaw_index(rel, k):
    # @step:6 Shaw 等的相对位置表只有 2k + 1 行，距离超过 k 的截断成 ±k
    if not (isinstance(k, int) and k >= 1):
        raise ValueError(f'the clipping distance k must be a positive integer, got {k}')
    return np.clip(np.asarray(rel), -k, k) + k


def causal_weights(scores, bias):
    # @step:7 内容分数加上偏置再做 softmax，被 mask 的位置（−inf）权重是 0
    z = np.asarray(scores, dtype=float) + bias
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)  # @hl:weight
# @endregion


def first_distance(b):
    """decoder 的第 b 个桶里最近的距离（图的 T5 示意偏置用它），和 rel-bias.ts 的 t5FirstDistance 一样。"""
    if not (isinstance(b, int) and 0 <= b < 32):
        raise ValueError(f'bucket {b} out of range')
    n = 0
    while n < 128 and int(t5_bucket(-n, False)) < b:
        n += 1
    return n


def figure_bias_row(method, h):
    """最后一行（i = 31）的偏置，按距离 k = 0 到 31 排：ALiBi 精确，T5 取 −m_h 乘上这个桶里最近的距离（示意）。"""
    if method not in (0, 1):
        raise ValueError(f'the method switch is 0 or 1, got {method}')
    if not (isinstance(h, int) and 1 <= h <= H):
        raise ValueError(f'head {h} out of range 1 to {H}')
    mu = alibi_slopes(H)[h - 1]
    k = np.arange(T)
    dist = k if method == 1 else np.array([first_distance(int(b)) for b in t5_bucket(-k, False)])
    return -mu * dist


def figure_readouts(method, h):
    """RelBiasExplorer 的读数：和 src/lib/rel-bias.ts 的 pbReadouts 一样。"""
    w = causal_weights(np.zeros(T), figure_bias_row(method, h))
    half = int(np.searchsorted(np.cumsum(w), 0.5))
    mu = alibi_slopes(H)[h - 1]
    return {
        'name': METHODS[method],
        'key': KEYS[method],
        'h': h,
        'slope': f'1/{round(1 / mu)}',
        'far': f'−{T - 1}/{round(1 / mu)}',
        'w0': f'{w[0]:.3f}',
        'w31': f'{w[-1]:.3f}',
        'half': half,
        'wide': len(set(t5_bucket(-np.arange(16, 32), False).tolist())),
    }
```

`alibi_slopes` 照 ALiBi 作者的代码补头数不是 2 的幂时的斜率（先取最近的 2 的幂那一组，再从两倍头数的那一组里隔一个取一个，接在后面）；`t5_bucket` 照 `transformers` v5.27.1 的 `_relative_position_bucket` 写（`rel` 是 key 的位置减 query 的位置），测试另按它那样用 float32 算到 2000、逐个相等；`first_distance` 的循环到 128 为止。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/position-encoding/test_relative_position_bias.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/position-encoding/test_relative_position_bias.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `11 passed`。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/position-encoding/test_relative_position_bias.py -o addopts= -q`，看到失败后恢复（先 `cp solutions/position-encoding/relative_position_bias.py .superpowers/sdd/13b-logs/bak/relative_position_bias.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/position-encoding/relative_position_bias.py`：

1. `start = 2.0 ** (-8.0 / n)` 改成 `start = 2.0 ** (8.0 / n)`（斜率的指数符号反了）：`4 failed`
2. `return [start ** (k + 1) for k in range(n)]` 改成 `return [start ** k for k in range(n)]`（从 1 开始）：`4 failed`
3. `return [start ** (k + 1) for k in range(n)]` 改成 `return [start * 0.5 ** k for k in range(n)]`（公比总是 1/2，8 个头时碰巧对）：`2 failed`
4. `if n_heads & (n_heads - 1) == 0:` 改成 `if n_heads % 2 == 0:`（把偶数都当成 2 的幂）：`1 failed`
5. `c = 2 ** math.floor(math.log2(n_heads))` 改成 `c = 2 ** math.ceil(math.log2(n_heads))`：`1 failed`
6. `_pow2_slopes(2 * c)[0::2][: n_heads - c]` 改成 `_pow2_slopes(2 * c)[1::2][: n_heads - c]`（补的取成了 2c 组里原有的那些）：`1 failed`
7. `return np.array(_pow2_slopes(c) + _pow2_slopes(2 * c)[0::2][: n_heads - c])` 改成 `return np.array(sorted(_pow2_slopes(c) + _pow2_slopes(2 * c)[0::2][: n_heads - c], reverse=True))`（补的插到中间）：`1 failed`
8. `n_heads >= 1)` 改成 `n_heads >= 0)`：`1 failed`
9. `bias = -np.asarray(slopes, dtype=float)[:, None, None] * dist` 改成 `bias = np.asarray(slopes, dtype=float)[:, None, None] * dist`（偏置的符号反了，越远越重要）：`2 failed`
10. `dist = (i - j).astype(float)` 改成 `dist = (j - i).astype(float)`（距离写成 j − i）：`2 failed`
11. `dist = (i - j).astype(float)` 改成 `dist = np.abs(i - j).astype(float)`（因果 mask 下 j ≤ i，和原式一样，是等价的变异）：`0 failed`
12. `return np.where(j <= i, bias, -np.inf)  # @hl:alibi` 改成 `return np.where(j < i, bias, -np.inf)  # @hl:alibi`（对角线也被盖住）：`2 failed`
13. `n = np.maximum(-rel, 0)` 改成 `n = np.abs(rel)`（单向时也看后面的 key）：`1 failed`
14. `n = np.maximum(-rel, 0)` 改成 `n = np.maximum(rel, 0)`（单向时看的方向反了）：`5 failed`
15. `out = out + (rel > 0) * num_buckets` 改成 `out = out + (rel < 0) * num_buckets`（双向时把后一半给了往回的距离）：`2 failed`
16. 删掉 `        num_buckets //= 2` 这一行（双向时桶数不减半）：`3 failed`
17. `max_exact = num_buckets // 2` 改成 `max_exact = num_buckets // 2 + 1`（一个距离一个桶的边界差一）：`6 failed`
18. `return out + np.where(n < max_exact, n, large)  # @hl:t5` 改成 `return out + np.where(n <= max_exact, n, large)  # @hl:t5`（在边界上两边都是 max_exact，是等价的变异）：`0 failed`
19. `large = np.minimum(large, num_buckets - 1).astype(n.dtype)` 改成 `large = large.astype(n.dtype)`（远处不和最后一个桶取小）：`4 failed`
20. `large = np.minimum(large, num_buckets - 1).astype(n.dtype)` 改成 `large = np.minimum(large, num_buckets).astype(n.dtype)`：`4 failed`
21. `span = math.log(max_distance / max_exact)` 改成 `span = math.log(max_distance)`：`6 failed`
22. `large = max_exact + np.floor(ratio * (num_buckets - max_exact))` 改成 `large = max_exact + np.round(ratio * (num_buckets - max_exact))`（四舍五入代替取整）：`6 failed`
23. `num_buckets % 4 == 0):` 改成 `num_buckets % 2 == 0):`：`1 failed`
24. `if not max_distance > max_exact:` 改成 `if not max_distance >= max_exact:`：`1 failed`
25. `return np.clip(np.asarray(rel), -k, k) + k` 改成 `return np.clip(np.asarray(rel), -k, k)`（没有平移到 0 起，行号是负的）：`1 failed`
26. `return np.clip(np.asarray(rel), -k, k) + k` 改成 `return np.clip(np.asarray(rel), -k, k - 1) + k`（截断差一）：`1 failed`
27. `k >= 1):` 改成 `k >= 0):`：`1 failed`
28. `return e / e.sum(axis=-1, keepdims=True)  # @hl:weight` 改成 `return e / e.sum()  # @hl:weight`（整个数组一起归一化）：`1 failed`
29. `while n < 128 and int(t5_bucket(-n, False)) < b:` 改成 `while n < 64 and int(t5_bucket(-n, False)) < b:`：`1 failed`
30. `while n < 128 and int(t5_bucket(-n, False)) < b:` 改成 `while n < 128 and int(t5_bucket(-n, False)) <= b:`（取成下一个桶的第一个距离）：`3 failed`
31. `dist = k if method == 1 else` 改成 `dist = k if method == 0 else`（开关的两档对调）：`2 failed`
32. `'w31': f'{w[-1]:.3f}',` 改成 `'w31': f'{w[-2]:.3f}',`：`1 failed`
33. `half = int(np.searchsorted(np.cumsum(w), 0.5))` 改成 `half = int(np.searchsorted(np.cumsum(w), 0.5)) + 1`：`1 failed`
34. `T, H = 32, 8` 改成 `T, H = 32, 16`：`2 failed`

第 11、18 条是等价的变异，写在这里是为了说明测试为什么不该抓住它们：因果 mask 下 $j \le i$，$|i - j|$ 和 $i - j$ 一样；距离正好是 16 时按对数分桶也落在第 16 号。其余的错和 Task 3 的单元测试抓的是同一套（斜率的式子和补法、偏置的符号、分桶的边界、最远距离、单向和双向），另外是 Shaw 的截断、权重的归一化、守卫的两侧和图的读数；TypeScript 和 Python 两边都查过。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/relative-position-bias.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'position-encoding/relative-position-bias/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['方法', 'head h'] as const;
const LINES = {
  slopes: 'return np.array(_pow2_slopes(n_heads))',
  alibi: 'return np.where(j <= i, bias, -np.inf)',
  t5: 'return out + np.where(n < max_exact, n, large)',
  weight: 'return e / e.sum(axis=-1, keepdims=True)',
} as const;
const NB = '\u00a0';

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const v = (fig: Locator, key: string) => fig.locator(`[data-v="${key}"]`).textContent();
const weights = (fig: Locator) => Promise.all(['w0', 'w31', 'half'].map((k) => v(fig, k)));

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; the method and the head change the matrix, the bars and the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.pbx');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：ALiBi、第 4 个头
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', 'ALiBi');
  await expect(slider(fig, 'head h')).toHaveAttribute('aria-valuetext', '4');
  await expect(box).toHaveAttribute('data-method', '1');
  await expect(box).toHaveAttribute('data-h', '4');
  await expect(fig.locator('rect.pbx__cell')).toHaveCount(528);
  await expect(fig.locator('rect.pbx__bar')).toHaveCount(32);
  await expect(fig.locator('line.pbx__bstart')).toHaveCount(0);
  expect([await v(fig, 'slope'), await v(fig, 'far')]).toEqual(['1/16', '−31/16']);
  expect(await weights(fig)).toEqual(['0.070', '0.010', `≤${NB}9`]);
  expect(await fig.locator('line.pbx__half').getAttribute('x1')).toBe('269');
  // 头的两端
  await slider(fig, 'head h').press('Home');
  await expect(slider(fig, 'head h')).toHaveAttribute('aria-valuetext', '1');
  await expect(box).toHaveAttribute('data-h', '1');
  expect([await v(fig, 'slope'), await v(fig, 'far')]).toEqual(['1/2', '−31/2']);
  expect(await weights(fig)).toEqual(['0.393', '0.000', `≤${NB}1`]);
  expect(await fig.locator('line.pbx__half').getAttribute('x1')).toBe('226.6');
  await slider(fig, 'head h').press('End');
  await expect(slider(fig, 'head h')).toHaveAttribute('aria-valuetext', '8');
  expect([await v(fig, 'slope'), await v(fig, 'far')]).toEqual(['1/256', '−31/256']);
  expect(await weights(fig)).toEqual(['0.033', '0.029', `≤${NB}15`]);
  // 方法的两端：T5 分桶时第一行读数换成桶数，柱子下面多出 6 条短线
  await slider(fig, '方法').press('Home');
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', 'T5 分桶');
  await expect(box).toHaveAttribute('data-method', '0');
  await expect(fig.locator('[data-v="slope"]')).toHaveCount(0);
  expect(await v(fig, 'wide')).toBe(`6${NB}个桶`);
  await expect(fig.locator('line.pbx__bstart')).toHaveCount(6);
  expect(await fig.locator('line.pbx__bstart').evaluateAll((els) => els.map((el) => el.getAttribute('x1')))).toEqual(['300.8', '316.7', '327.3', '343.2', '359.1', '380.3']);
  expect(await weights(fig)).toEqual(['0.033', '0.029', `≤${NB}15`]);
  await to(fig, 'head h', 3);
  await expect(box).toHaveAttribute('data-h', '4');
  expect(await weights(fig)).toEqual(['0.069', '0.010', `≤${NB}9`]);
  // 同一个桶里的柱子一样高：距离 16、17、18 都在第 16 号桶
  const h = (k: number) => fig.locator(`rect.pbx__bar[data-k="${k}"]`).getAttribute('height');
  expect(await h(16)).toBe(await h(17));
  expect(await h(17)).toBe(await h(18));
  expect(await h(18)).not.toBe(await h(19));
  await slider(fig, '方法').press('End');
  await expect(slider(fig, '方法')).toHaveAttribute('aria-valuetext', 'ALiBi');
  await expect(fig.locator('line.pbx__bstart')).toHaveCount(0);
  expect(await h(16)).not.toBe(await h(17));
  expect(errors).toEqual([]);
});

/** 竖的虚线没有宽度，hover 等不到它「可见」：算出透明粗线中点在屏幕上的位置，确认那里最上面的是它，再把指针移过去 */
async function pointAtLine(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const l = el as SVGLineElement;
    const [x, y] = [l.x1.baseVal.value, (l.y1.baseVal.value + l.y2.baseVal.value) / 2];
    const m = l.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('pbx__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  /** 每个 key 在图里挂了几个元素（按「方法」的档）：矩阵和第一行读数（T5 时还有短线那一组）、柱子一组和第二行读数、第三行读数 */
  const CASES = [
    ['alibi', 1, 2],
    ['alibi', 0, 0],
    ['t5', 0, 3],
    ['t5', 1, 0],
    ['weight', 1, 2],
    ['slopes', 1, 1],
  ] as const;
  for (const [key, method, n] of CASES) {
    const fig = await open(page);
    if (!method) await slider(fig, '方法').press('Home');
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), `${key} ${method}`).toHaveCount(n);
    await expect(page.locator('[data-hl-on]'), `${key} ${method}`).toHaveCount(n + 1);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着矩阵（落到透明的矩形上）亮的是 alibi_bias 的 return；指着柱子、虚线亮的是 causal_weights 的 return
  await point(fig.locator('rect.pbx__hit'), mobile);
  await expect(lit).toContainText(LINES.alibi);
  await point(fig.locator('rect.pbx__bhit'), mobile);
  await expect(lit).toContainText(LINES.weight);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // 手机上再点一次同一组会熄掉，所以中间先点第三行读数
  await point(fig.locator('.pbx__row-read[data-hl="slopes"]'), mobile);
  await expect(lit).toContainText(LINES.slopes);
  await pointAtLine(page, fig.locator('line.pbx__hitline'), mobile);
  await expect(lit).toContainText(LINES.weight);
  await slider(fig, '方法').press('Home');
  await point(fig.locator('rect.pbx__hit'), mobile);
  await expect(lit).toContainText(LINES.t5);
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
  // 格子、框、柱子、虚线、短线、网格和字都不接指针：格子的中间落到的是透明的矩形，柱子的中间落到的是另一块透明的矩形
  const at = async (loc: Locator) => {
    const b = (await loc.boundingBox())!;
    return page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [b.x + b.width / 2, b.y + b.height / 2]);
  };
  expect(await at(fig.locator('rect.pbx__cell').nth(300))).toBe('pbx__hit');
  expect(await at(fig.locator('rect.pbx__bar[data-k="2"]'))).toBe('pbx__bhit');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.pbx__cell', 'rect.pbx__frame', 'rect.pbx__row', 'line.pbx__grid', 'rect.pbx__bar', 'line.pbx__half', 'line.pbx__bstart', 'text.pbx__rowname', 'text.pbx__tick', 'text.pbx__ytick', 'text.pbx__hlabel'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the 手撕 of the page, the page has six questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/position-encoding/relative_position_bias.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def alibi_slopes(n_heads):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前 alibi_slopes 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  for (const t of ['def shaw_index(rel, k):', 'def causal_weights(scores, bias):']) await expect(code, t).toContainText(t);
  for (const t of ['def figure_readouts', 'def figure_bias_row', 'def first_distance', 'def _pow2_slopes']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 1], ['对比', 1], ['开放', 1], ['手撕', 1]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="relbias-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of ['距离 0 的权重 0.070、距离 31 的 0.010，一半的权重落在距离 9 以内', '16、19、21、24、27、31', '第 1 个头一半的权重落在距离 1 以内，第 8 个头要到 15'])
    await expect(body, s).toContainText(s);
  await expect(body).toContainText('见「RoPE 插值：PI、NTK-aware、YaRN 与 LongRoPE」那一页。');
  const calc = page.locator('#interview .qi[data-qid="relbias-alibi-calc"]');
  for (const s of ['补的排在后面，不插在中间', '距离 208 以后这个头的权重严格为 0']) await expect(calc.locator('.answer__body'), s).toContainText(s);
  const article = page.locator('.prose');
  await expect(article).toContainText('绝对位置编码见「绝对位置编码：sinusoidal 与可学习的位置嵌入」那一页。');
  await expect(article).toContainText('见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页。');
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['33', '32 / 128', '1/2 … 1/256']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2608.03994', '2611.31113', '2611.01472']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the cells and bars take the accent colour, the half line and the bucket marks the text colour, and pointing at a group outlines it in --link-hl without stroking the cells or bars, shades its readout row and dims the rest, in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'opacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const text = await tokenColor(page, '--text');
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const mat = fig.locator('.pbx__mat');
    const bars = fig.locator('.pbx__bars');
    const half = bars.locator('line.pbx__half');
    const row = (key: string) => fig.locator(`.pbx__row-read[data-hl="${key}"]`);
    expect(await style(fig.locator('rect.pbx__cell').first(), 'fill'), scheme).toBe(accent);
    expect(await style(bars.locator('rect.pbx__bar').first(), 'fill'), scheme).toBe(accent);
    expect(await style(half, 'stroke'), scheme).toBe(text);
    await expect(half, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    expect(await style(fig.locator('[data-v="w0"]'), 'color'), scheme).toBe(accent);
    await expect(row('alibi'), scheme).toHaveCSS('background-color', CLEAR);
    // 真的指着矩阵：框描 2.5px 的 --link-hl，格子不描边（描了就连成一片），透明的矩形没有边、照样接指针，第一行读数有底色，柱子一组变淡
    const hit = mat.locator('rect.pbx__hit');
    await point(hit, mobile);
    await expect(mat, scheme).toHaveAttribute('data-hl-on', '');
    await expect(fig.locator('rect.pbx__cell').first(), scheme).toHaveCSS('stroke', 'none');
    await expect(mat.locator('rect.pbx__frame'), scheme).toHaveCSS('stroke', hl);
    await expect(mat.locator('rect.pbx__frame'), scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(hit, scheme).toHaveCSS('stroke', 'none');
    await expect(hit, scheme).toHaveCSS('fill', CLEAR);
    await expect(hit, scheme).toHaveCSS('pointer-events', 'all');
    await expect(row('alibi'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('weight'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(bars, scheme).toHaveCSS('opacity', '0.25');
    // 指着虚线：柱子填 --link-hl、不描边（柱子之间只隔 1.4，描了就连成一片），虚线 2.5px 的 --link-hl、仍是虚的，
    // 透明的粗线 12px 宽、只在描边上接指针，第二行读数有底色，矩阵变淡
    const hitline = bars.locator('line.pbx__hitline');
    await pointAtLine(page, hitline, mobile);
    await expect(bars, scheme).toHaveAttribute('data-hl-on', '');
    expect(await style(bars.locator('rect.pbx__bar').first(), 'fill'), scheme).toBe(hl);
    await expect(bars.locator('rect.pbx__bar').first(), scheme).toHaveCSS('stroke', 'none');
    await expect(half, scheme).toHaveCSS('stroke', hl);
    await expect(half, scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(half, scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    await expect(hitline, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hitline, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hitline, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(row('weight'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('alibi'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(mat, scheme).toHaveCSS('opacity', '0.25');
    // T5 分桶时指着矩阵，短线那一组跟着亮：2px 的 --link-hl；不亮时是 1px 的正文颜色
    await slider(fig, '方法').press('Home');
    const marks = fig.locator('line.pbx__bstart');
    expect(await style(marks.first(), 'stroke'), scheme).toBe(text);
    await expect(marks.first(), scheme).toHaveCSS('stroke-width', '1px');
    await point(mat.locator('rect.pbx__hit'), mobile);
    await expect(fig.locator('.pbx__buckets'), scheme).toHaveAttribute('data-hl-on', '');
    await expect(marks.first(), scheme).toHaveCSS('stroke', hl);
    await expect(marks.first(), scheme).toHaveCSS('stroke-width', '2px');
    await expect(row('t5'), scheme).not.toHaveCSS('background-color', CLEAR);
  }
});

/** 出了画板的字、压在一起的字，和压住字的短线 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.pbx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    const texts = [...svg.querySelectorAll<SVGTextElement>('text')];
    for (const t of texts) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const boxes = texts.map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of boxes.entries())
      for (const [nb, b] of boxes.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`${na} 压住 ${nb}`);
    for (const l of svg.querySelectorAll<SVGLineElement>('line.pbx__bstart')) {
      const a = l.getBBox();
      for (const [nb, b] of boxes) if (a.x <= b.x + b.width && b.x <= a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`短线压住 ${nb}`);
    }
    return out;
  });
}

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another for either method at any head', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.pbx__tick')).toHaveText(['0', '31', '0', '8', '16', '24', '31']);
  await expect(fig.locator('text.pbx__ytick')).toHaveText(['0', '31', '0', '0.2', '0.4']);
  await expect(fig.locator('text.pbx__rowname')).toHaveText(['key 位置 j', 'i', '距离 i − j', '最后一行的权重']);
  await expect(fig.locator('text.pbx__hlabel')).toHaveText('一半');
  for (const m of [0, 1]) {
    await to(fig, '方法', m);
    for (const h of [1, 2, 4, 6, 8]) {
      await to(fig, 'head h', h - 1);
      await expect(fig.locator('.pbx')).toHaveAttribute('data-h', String(h));
      expect(await stray(fig), `method ${m} head ${h}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('every related page lists it back, rope-interpolation points here, and it is the second page of the module', async ({ page }) => {
  const TITLE = '「相对位置与注意力偏置：Shaw、T5 bias 与 ALiBi」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['absolute-position', 'rope-interpolation']);
  for (const p of related) {
    await page.goto(`position-encoding/${p}/`);
    await expect(page.locator('#related a[href$="position-encoding/relative-position-bias/"]'), p).toHaveCount(1);
  }
  await page.goto('position-encoding/rope-interpolation/');
  await expect(page.locator('#interview')).toContainText(`摘要说纯 BF16 训练时 ALiBi 看起来的优势也来自温度没调，见${TITLE}。`);
  await page.goto('position-encoding/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['absolute-position', 'relative-position-bias', 'rope', 'rope-interpolation', 'rope-base-length', 'partial-rope']);
  await expect(page.locator('article[data-topic="relative-position-bias"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「位置编码」卡片：6 个知识点、34 道题
  await page.goto('');
  await expect(page.locator('a[data-module="position-encoding"]')).toContainText('6 个知识点 · 34 题');
});
```

一半处的虚线是竖的，没有宽度，Playwright 的 `hover` 等不到它「可见」：spec 里的 `pointAtLine` 算出透明粗线中点的屏幕位置，先确认那里最上面的元素就是它，再把鼠标移过去（手机上点那个位置）。手机上再点一次同一组会熄掉，所以 spec 在两次点同一组之间先点别的组。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/relative-position-bias.spec.ts`
Expected：`125 page(s) built`；`12 failed`（6 个测试 × 2 个项目，页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/position-encoding/relative-position-bias.mdx`（`updated` 换成实施当天）：

````markdown
---
title: 相对位置与注意力偏置：Shaw、T5 bias 与 ALiBi
module: position-encoding
order: 2
summary: 相对位置的办法不给每个位置一个向量，而是在注意力里直接用两个位置隔多远。Shaw 等给 key 和 value 加一个按偏移查表的向量，偏移超过 k 就截断；Dai 等把分数的四项改写成只含相对位置；T5 给每个头、每个距离桶学一个标量加在 logit 上，32 个桶按对数分到 128；ALiBi 不学任何东西，第 h 个头按距离线性地减一个固定斜率乘上距离。偏置只看距离，能用到比训练更长的序列，代价是远处的权重被压得很小。
keyPoints:
  - 'Shaw 等（1803.02155 §3.2）：偏移 $j - i$ 截断到 $[-k, k]$，key 和 value 各学一张 $2k + 1$ 行的表，加到 $x_jW^K$、$x_jW^V$ 上；base 模型取 $k = 16$。论文说截断让模型能用到训练时没见过的长度，表 2 里 $k \ge 2$ 以后 `BLEU` 差别不大。'
  - '`Transformer-XL`（1901.02860 §3.3）要跨段复用隐状态，绝对位置会让两段的位置分不开；它把 $q^\top k$ 的四项里 key 的位置换成不学的 sinusoidal $R_{i-j}$，query 的位置换成两个可学的向量 $u$、$v$。'
  - 'T5（1910.10683 §2.1）：每个头给每个距离桶学一个标量，加到 logit 上；32 个桶，前一半一个距离一个桶，后一半按对数分到 128，再远的都在最后一个桶。decoder 单向，32 个桶都给往回的距离；encoder 双向，两边各 16 个。'
  - 'ALiBi（2108.12409 §3）：网络里不加任何位置嵌入，第 $h$ 个头给距离 $i - j$ 加 $-m_h(i - j)$，$H$ 个头时 $m_h = 2^{-8h/H}$，8 个头就是 $1/2$ 到 $1/256$；斜率固定不学。头数不是 2 的幂时怎样取斜率，论文没有写，只在作者的代码里。'
  - 'ALiBi 的摘要说，1.3B 参数的模型在长度 1024 上训练、外推到 2048，困惑度和在 2048 上训练的 sinusoidal 模型一样，训练快 11%、显存省 11%。FlashAttention 从 v2.4 起接受 `alibi_slopes`，斜率由调用方给。'
stats:
  - { value: "33", label: "Shaw 等的 base 模型 k = 16 时每张相对位置表的行数 2k + 1" }
  - { value: "32 / 128", label: "T5 的桶数和最远的距离，超过 128 的都落进最后一个桶" }
  - { value: "1/2 … 1/256", label: "8 个头时 ALiBi 的斜率，每个是前一个的一半" }
questions:
  - id: relbias-ways
    type: 概念
    q: 相对位置有哪几种进到注意力里的方式？Shaw、`Transformer-XL`、T5 和 ALiBi 各加在哪里？
    a: |
      - **加在 key 和 value 上的向量。** Shaw 等（1803.02155 §3.1）给每对位置一条边 $a^K_{ij}$、$a^V_{ij}$，分数里用 $x_jW^K + a^K_{ij}$、输出里用 $x_jW^V + a^V_{ij}$（式 3、4）。$a_{ij}$ 只看偏移 $j - i$，截断到 $[-k, k]$，每张表只有 $2k + 1$ 行。base 模型取 $k = 16$，每层每个头各一张；big 模型取 $k = 8$。
      - **把分数的四项改写成相对的。** `Transformer-XL`（1901.02860 §3.3）把绝对位置时 $q^\top k$ 展开的四项里 key 的位置换成 $R_{i-j}$（不学的 sinusoidal），query 的位置换成可学的 $u$、$v$，内容和位置的 key 各用一个矩阵。论文说 Shaw 的写法只有其中两项。
      - **logit 上加一个学出来的标量。** T5（1910.10683 §2.1）每个头给每个距离桶学一个数，加到算注意力权重的 logit 上；32 个桶按对数分到 128，论文说所有层共用这组参数。
      - **logit 上加一个固定的线性偏置。** ALiBi（2108.12409 §3）不学，第 $h$ 个头加 $-m_h\cdot(i - j)$，网络里任何地方都不加位置嵌入。
      - **乘一个旋转。** RoPE 不加东西，按位置旋转 $q$、$k$，分数里位置只以 $i - j$ 出现，见「RoPE 旋转位置编码」那一页。PaTH 的论文（2505.16381 §2.1）把 sinusoidal 和 ALiBi 归为加性的位置编码，RoPE 是乘性的。
  - id: relbias-xl
    type: 概念
    q: 为什么 `Transformer-XL` 必须用相对位置？它改写后的四项各是什么意思？
    a: |
      - **跨段复用隐状态。** `Transformer-XL` 把上一段的隐状态缓存下来给下一段用。论文 §3.3 说，如果还用绝对位置编码，两段的输入加的都是同一组 $U_{1:L}$，模型分不出 $x_{\tau,j}$ 和 $x_{\tau+1,j}$ 的位置差别，性能会大幅下降。所以它只在每一层的注意力分数里放相对位置，不放在输入嵌入上；论文说绝对位置能从相对距离递归地恢复出来。
      - **四项。** 记 $E_{x_i}$ 是第 $i$ 个 token 的嵌入，改写后的分数是

        $$
        \begin{aligned}
        A^{\text{rel}}_{i,j} ={}& E_{x_i}^\top W_q^\top W_{k,E}\, E_{x_j} \\
        &+ E_{x_i}^\top W_q^\top W_{k,R}\, R_{i-j} \\
        &+ u^\top W_{k,E}\, E_{x_j} \\
        &+ v^\top W_{k,R}\, R_{i-j}
        \end{aligned}
        $$

        论文说四项依次是按内容寻址、和内容有关的位置偏置、全局的内容偏置、全局的位置偏置。$u$、$v$ 换掉了原来 query 那一侧的位置，因为 query 的位置对所有 key 都一样。
      - **和 Shaw 的区别。** 论文说 Shaw 的写法只有前两项，而且把 $W_{k,R}R$ 合成一个可学的矩阵，丢掉了 sinusoidal 的归纳偏好；`Transformer-XL` 的 $R$ 用 sinusoidal，论文说这样在某个记忆长度上训练的模型，评估时用的记忆可以是训练时的好几倍。
      - **代价。** 直接算要对每一对 $(i, j)$ 算 $W_{k,R}R_{i-j}$，和长度成平方；$i - j$ 只有 0 到序列长度这么多种取值，论文的附录 B 把它降到线性。
  - id: relbias-alibi-calc
    type: 计算
    q: 8 个头的 ALiBi 斜率是多少？16 个头、12 个头呢？内容分数都一样时，第 1 个头和第 8 个头上距离 100 的 key 的权重是距离 0 的多少？
    a: |
      - **8 个和 16 个头。** 论文 §3 写的是 8 个头时 $1/2, 1/4, \dots, 1/256$；16 个头时把相邻两个取几何平均，从 $2^{-0.5}$ 开始、公比也是 $2^{-0.5}$，到 $2^{-8}$；$H$ 个头时从 $2^{-8/H}$ 开始、公比是它本身，最后一个头总是 $2^{-8}$。
      - **12 个头。** 论文只训练了 8 头和 16 头的模型，没有写头数不是 2 的幂时怎么办。作者的代码（`ofirpress/attention_with_linear_biases`）和 `transformers` v5.27.1 的 `BLOOM` 实现先取最近的 2 的幂 $c = 8$ 的 8 个斜率，再从 16 个头的斜率里隔一个取一个，补上 4 个。结果是 $2^{-1}, \dots, 2^{-8}$ 后面接 $2^{-0.5}, 2^{-1.5}, 2^{-2.5}, 2^{-3.5}$，补的排在后面，不插在中间。
      - **距离 100。** 偏置是 $-100\,m_h$，内容分数一样时两个 key 的权重之比是 $e^{-100m_h}$。第 1 个头 $m_1 = 1/2$，比是 $e^{-50} \approx 1.9\times10^{-22}$，几乎看不到；第 8 个头 $m_8 = 1/256$，比是 $e^{-0.39} \approx 0.68$，还看得很清楚。所以斜率大的头只看近处，斜率小的头看得远。
      - **会不会下溢。** 第 1 个头上距离 $n$ 和距离 0 的权重之比是 $e^{-n/2}$。FP32 能表示的最小正数是 $2^{-149} \approx 1.4\times10^{-45}$，$e^{-104}$ 已经不到它的一半，算出来就是 0，所以距离 208 以后这个头的权重严格为 0。
      - **追问：线性偏置一直往下减，远处的 key 会不会完全看不见？** 2026 年的 2608.03994（5 位作者，只看了摘要）：摘要说，ALiBi 线性增长的偏置最终会在浮点精度下下溢，让很大一部分注意力权重变成 0，受影响的头部分地「失明」。摘要说，他们形式化了每个头失明的距离，在预训练好的 ALiBi 模型里确认了这个现象，还用改过的斜率和四种缓解办法预训练了 1.48 亿参数的 decoder。摘要说，用截断防止下溢以后，下游基准和联想检索上的表现不变，说明下溢不一定让 ALiBi 模型变差；摘要说，换成对数距离加显式的斜率明显改善了联想检索，在训练长度以外尤其如此。
  - id: relbias-compare
    type: 对比
    q: 对照本页「图示」一节，T5 的分桶偏置和 ALiBi 的线性偏置有什么不同？哪个更能用到比训练更长的序列？
    a: |
      - **T5。** 学出来的标量，每个头一组。32 个桶里前一半一个距离一个桶，后一半按对数分到 128，再远的都在最后一个桶；decoder 是单向的，32 个桶都给往回的距离，encoder 是双向的，两边各 16 个。论文说一层对 128 以外的距离不敏感，但后面的层能组合前面层的局部信息，对更远的偏移变得敏感。`transformers` v5.27.1 的 T5 只在每个栈的第一层建这张表，后面的层复用算好的偏置，交叉注意力不加。
      - **ALiBi。** 不学，偏置随距离线性下降，斜率按头固定。摘要说 1.3B 参数的模型在长度 1024 上训练、外推到 2048，困惑度和在 2048 上训练的 sinusoidal 模型一样。`BLOOM`（2211.05100 §3.2.3）说选它还因为在原来的长度上训练更平稳、下游更好；`MPT-7B` 的博客（2023 年 5 月 5 日）说它的 StoryWriter 版本在 65k 长的片段上微调，测试时外推到 84k。
      - **外推的方式不同。** T5 在 128 以外偏置是一个常数，远处的 key 之间没有区别；ALiBi 把远处压得越来越小，`xPos` 的论文（2212.10554 §2）说它像一个软的滑动窗口，缺了长距离的依赖。所以 ALiBi「能外推」更多是困惑度不崩，不等于用得上远处的信息。
      - **在图上看。** 默认 ALiBi、第 4 个头：最后一行的柱子一根比一根矮，距离 0 的权重 0.070、距离 31 的 0.010，一半的权重落在距离 9 以内。切到「T5 分桶」：距离 0 到 15 和 ALiBi 一样，从 16 起矩阵最后一行里同一个桶的几格颜色一样，柱子 16 到 18 一样高，柱子下面的短线标出 16、19、21、24、27、31 这几个桶的起点。拖动第几个头（两种方法下这两个数一样）：第 1 个头一半的权重落在距离 1 以内，第 8 个头要到 15。
      - **追问：调好温度以后，ALiBi 还比 RoPE 外推得好吗？** 2026 年的 2611.31113（1 位作者，只看了摘要）：摘要说，在没有主权重的纯 BF16 训练里，基线在训练长度以外不准 37% 到 58%，分块稀疏预训练、注意力 dropout 和 ALiBi 因此看起来好 6% 到 35%。摘要说，每个模型、每个长度调一次温度以后，这三种优势都没有了，ALiBi 落后 RoPE 5%。摘要没有给这组实验的模型规模和指标。温度怎样影响扩展方法的比较，见「RoPE 插值：PI、NTK-aware、YaRN 与 LongRoPE」那一页。
  - id: relbias-content
    type: 开放
    q: 这些偏置只看距离、不看内容。想让位置也跟着内容变，有哪些做法？
    a: |
      - **按内容数位置。** CoPE（2405.18719 §4）用门 $g_{ij} = \sigma(q_i^\top k_j)$ 决定一个 key 算不算数，位置是门的累加 $p_{ij} = \sum_{t=j}^{i} g_{it}$，门全是 1 时就是普通的相对位置 $i - j + 1$。摘要说这样能按第几个词、名词或句子寻址，能做选择性复制、计数和 Flip-Flop 这些常见位置编码做不了的任务。附录里还有一个 ALiBi 式的版本 $q_i^\top k_j + m_h\cdot p_{ij}$。
      - **按内容旋转。** PaTH（2505.16381 §2）把 RoPE 的固定旋转换成和输入有关的类 Householder 变换 $H_t = I - \beta_t w_t w_t^\top$，分数里乘上从 $j + 1$ 到 $i$ 的连乘；每个 $H_s$ 都是同一个旋转时就是 RoPE。论文给了 FlashAttention 式的分块算法，v2 的摘要说能通过继续预训练把预训练好的 RoPE 模型转成 PaTH。
      - **把偏置函数学出来。** `FIRE`（2310.04418 §3）的偏置是 $f_\theta\big(\psi(i-j)/\psi(\max\{L, i\})\big)$，$f_\theta$ 是一个小 MLP，$\psi(x) = \log(cx + 1)$，$c$ 和 $L$ 都可学。定理 3.1 说，对给定的长度 $L_0$、在 $0 < j \le i \le L_0$ 上，它能精确表示 T5、ALiBi、`KERPLE` 和 Sandwich 的偏置。
      - **换一个核函数。** `KERPLE`（2205.09921 §4）的对数变体是 $c - r_1\log(1 + r_2|i - j|)$（$r_1$、$r_2 > 0$ 是学的参数，$c$ 是常数，softmax 里会消掉）；取三角核 $c - |i - j|$ 就退化成 ALiBi。
      - **追问：上下文越来越长时，注意力会不会被摊薄？** 2026 年的 2611.01472（1 位作者，只看了摘要）：摘要说，他们研究一种只用当前和更早的行的非平衡最优传输算子，分数有界时，随着上下文变长，它分给任何固定窗口的权重趋于 0，并按能不能防止这种摊薄给位置编码分类。摘要说，预注册的实验用 2500 万和 1 亿参数的语言模型，这个算子的损失外推比 softmax 好，探索性的比较则更偏向一个显式的距离偏置，代价小得多。
  - id: relbias-code
    type: 手撕
    q: 手撕：ALiBi 的斜率（包括头数不是 2 的幂的情况）和带因果 mask 的偏置矩阵，再写 T5 的分桶。
    a: |
      - **代码。**

        ```python
        import math
        import numpy as np

        def alibi_slopes(n):
            def pow2(n):
                start = 2.0 ** (-8.0 / n)
                return [start ** (k + 1) for k in range(n)]
            if n & (n - 1) == 0:
                return np.array(pow2(n))
            c = 2 ** math.floor(math.log2(n))
            return np.array(pow2(c) + pow2(2 * c)[0::2][: n - c])

        def alibi_bias(T, slopes):
            i, j = np.arange(T)[:, None], np.arange(T)[None, :]
            bias = -np.asarray(slopes)[:, None, None] * (i - j)
            return np.where(j <= i, bias, -np.inf)

        def t5_bucket(rel, bidirectional, num_buckets=32, max_distance=128):
            rel = np.asarray(rel)
            out = np.zeros_like(rel)
            if bidirectional:
                num_buckets //= 2
                out += (rel > 0) * num_buckets
                n = np.abs(rel)
            else:
                n = np.maximum(-rel, 0)
            me = num_buckets // 2
            r = np.log(np.maximum(n, me) / me) / math.log(max_distance / me)
            large = np.minimum(me + np.floor(r * (num_buckets - me)), num_buckets - 1)
            return out + np.where(n < me, n, large.astype(n.dtype))
        ```

      - **要点。** 斜率从 $2^{-8/H}$ 开始、公比也是它；头数不是 2 的幂时补的斜率来自两倍头数的那一组、隔一个取一个，接在后面。偏置是 $-m_h(i - j)$，距离越远减得越多，符号写反就成了越远越重要；$j > i$ 的位置是 $-\infty$。T5 的 `rel` 是 key 的位置减 query 的位置，单向时只看往回的距离 $\max(-\text{rel}, 0)$，一个距离一个桶的边界是桶数的一半，对数那一段要和最后一个桶取小。
      - **怎样验证。** 8 个头的斜率是 $2^{-1}$ 到 $2^{-8}$，12 个头的最后四个是 $2^{-0.5}$ 到 $2^{-3.5}$；偏置矩阵的对角线是 0、对角线以上是 $-\infty$；decoder 的分桶在距离 0 到 15 是距离本身，16 到 18 是第 16 号桶，113 起都是第 31 号；encoder 里 key 在后面的偏移从第 16 号桶起；内容分数一样时，ALiBi 一行的权重按 $e^{-m_h}$ 成等比。
papers:
  - { title: "Self-Attention with Relative Position Representations", arxiv: "1803.02155", year: 2018 }
  - { title: "Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context", arxiv: "1901.02860", year: 2019 }
  - { title: "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer", arxiv: "1910.10683", year: 2019 }
  - { title: "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation", arxiv: "2108.12409", year: 2021 }
  - { title: "KERPLE: Kernelized Relative Positional Embedding for Length Extrapolation", arxiv: "2205.09921", year: 2022 }
  - { title: "BLOOM: A 176B-Parameter Open-Access Multilingual Language Model", arxiv: "2211.05100", year: 2022 }
  - { title: "A Length-Extrapolatable Transformer", arxiv: "2212.10554", year: 2022 }
  - { title: "Functional Interpolation for Relative Positions Improves Long Context Transformers", arxiv: "2310.04418", year: 2023 }
  - { title: "Contextual Position Encoding: Learning to Count What's Important", arxiv: "2405.18719", year: 2024 }
  - { title: "PaTH Attention: Position Encoding via Accumulating Householder Transformations", arxiv: "2505.16381", year: 2025 }
  - { title: "When Attention Goes Blind: Numerical Failure in ALiBi Positional Encodings", arxiv: "2608.03994", year: 2026 }
  - { title: "Attention Temperature Confounds Zero-Shot Context Extension", arxiv: "2611.31113", year: 2026 }
  - { title: "Causal Optimal-Transport Attention: Positional Priors and Length Extrapolation", arxiv: "2611.01472", year: 2026 }
related: [absolute-position, rope-interpolation]
reviewed: false
updated: 2026-12-20
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import RelBiasExplorer from '@/components/viz/RelBiasExplorer';

## 直觉

绝对位置编码给每个位置一个向量，加在输入上；相对位置的办法跳过这一步，在注意力里直接用 query 和 key 隔多远。最早的 Shaw 等给每个偏移学一个向量，加到 key 和 value 上；`Transformer-XL` 把分数拆成四项，只留相对的位置。后来越来越简单：T5 给每个距离桶学一个标量，加到 logit 上；ALiBi 连学都不学，按距离线性地往下减。

<mark>偏置只看距离 $i - j$，不看绝对位置，训练时没见过的位置也有定义；代价是远处被压得很小（ALiBi）或者都挤进同一个桶（T5）。</mark>绝对位置编码见「绝对位置编码：sinusoidal 与可学习的位置嵌入」那一页。FlashAttention 怎样把 ALiBi 的偏置算进分块里，见「FlashAttention 1/2/3：分块、online softmax 与 split-KV」那一页。

## 图示

<RelBiasExplorer client:visible />

左边是 32 个位置、8 个头的因果注意力里一个头的偏置矩阵，每格的填色比例是 $e^{\text{偏置}}$：对角线上偏置是 0，填满；离对角线越远填得越少（T5 分桶时同一个桶里的几格一样）。默认 ALiBi、第 4 个头（斜率 $1/16$）：框出的最后一行在内容分数都一样时，距离 0 的权重是 0.070、距离 31 的是 0.010，一半的权重落在距离 9 以内。拖到第 1 个头，斜率 $1/2$，一半的权重落在距离 1 以内；第 8 个头斜率 $1/256$，要到距离 15。切到「T5 分桶」，距离 0 到 15 和 ALiBi 一样，16 到 31 只分到 6 个桶，同一个桶里的柱子一样高。

<Callout type="warn">

ALiBi 的矩阵和柱子按 $m_h = 2^{-h}$ 精确算出。T5 每个桶的偏置是学出来的，图里取 $-m_h$ 乘上这个桶里最近的距离，只是示意：它只说明哪些距离共用一个偏置，不代表训练出来的值。

</Callout>

## 推导

**记号。** $i$ 是 query 的位置，$j$ 是 key 的位置，因果注意力里 $j \le i$；$x_i$ 是第 $i$ 个位置的输入，$W^Q$、$W^K$、$W^V$ 是投影，$d_z$ 是每个头的维数。Shaw 的截断距离是 $k$，$w^K$、$w^V$ 是两张 $2k + 1$ 行的可学习的表，$a^K_{ij}$、$a^V_{ij}$ 是从表里按截断后的距离取出的向量。`Transformer-XL` 的 $R_{i-j}$ 是距离 $i - j$ 的 sinusoidal 编码，$u$、$v$ 是两个学出来的向量。T5 的桶数是 $N$（取 32），$n_e = N/2$，最远的距离是 $D$（取 128），$n$ 是往回的距离，$b(n)$ 是它落进的桶，$\rho(n)$ 是下面的式子里取整以前的那一项。ALiBi 有 $H$ 个头，第 $h$ 个头的斜率是 $m_h$。

**Shaw 等。** 分数（1803.02155 式 4）是

$$
e_{ij} = \frac{x_i W^Q \big(x_j W^K + a^K_{ij}\big)^\top}{\sqrt{d_z}}
$$

其中 $a^K_{ij} = w^K_{\mathrm{clip}(j-i,\,k)}$，$\mathrm{clip}(x, k) = \max(-k, \min(k, x))$；value 那一侧的 $a^V_{ij}$ 一样。

**`Transformer-XL`。** 四项里 key 的位置换成 sinusoidal 的 $R_{i-j}$，query 的位置换成 $u$、$v$，见本页「面试追问」一节里讲 `Transformer-XL` 为什么必须用相对位置的那道题。

**T5 的分桶。** 代码里的相对位置是 key 的位置减 query 的位置，即 $j - i$；单向时只看往回的距离 $n = \max(i - j, 0)$，$n < n_e$ 时桶号就是 $n$，否则

$$
\begin{aligned}
b(n) &= \min\big(N - 1,\; n_e + \lfloor \rho(n) \rfloor\big),\\
\rho(n) &= \frac{\ln(n/n_e)}{\ln(D/n_e)}\,(N - n_e)
\end{aligned}
$$

双向时先把 $N$ 减半，key 在 query 后面的再加上 $N/2$。

**ALiBi。** 2108.12409 §3 写成（位置从 1 数起，论文把第 $h$ 个头的斜率写作 $m$）

$$
\begin{aligned}
\mathrm{softmax}\big(&q_i K^\top + m \cdot {}\\
&[-(i-1), \dots, -2, -1, 0]\big)
\end{aligned}
$$

$H$ 是 2 的幂时 $m_h = 2^{-8h/H}$。论文的脚注说这个偏置不乘 $1/\sqrt{d_z}$。作者的代码给第 $j$ 列加 $m_h\,j$（每一行都一样），和 $-m_h(i - j)$ 只差每一行的常数 $m_h\,i$，softmax 不变。

## 手撕

NumPy，本页的手撕题。`alibi_slopes` 是 ALiBi 的斜率，`alibi_bias` 是带因果 mask 的偏置矩阵，`t5_bucket` 是 T5 的分桶（和 `transformers` v5.27.1 的 `_relative_position_bucket` 一样），`shaw_index` 是 Shaw 的截断查表，`causal_weights` 把内容分数和偏置加起来做 softmax，只用 `numpy`。

<AnnotatedCode src="position-encoding/relative_position_bias.py" region="main" />

测试（`solutions/position-encoding/test_relative_position_bias.py`）核对：2 的幂个头的斜率是 $2^{-8h/H}$、公比是 $2^{-8/H}$、最后一个总是 $2^{-8}$；12、6、3 个头的斜率按代码的规则补在后面；偏置矩阵在对角线以下是 $-m_h(i - j)$、以上是 $-\infty$；decoder 的 32 个桶的边界、encoder 两边的桶、换桶数和最远距离以后的桶，按 `transformers` v5.27.1 那样用 float32 算到 2000 也一样；Shaw 的表有 $2k + 1$ 行；权重每行加起来是 1、被 mask 的是 0，内容分数一样时 ALiBi 的一行成等比；守卫的两侧；图里的读数和 `src/lib/rel-bias.ts` 逐个对上。
````

`Transformer-XL` 的四项是 1901.02860 §3.3 的式子；T5 分桶的写法照 `transformers` v5.27.1 的 `_relative_position_bucket`，1910.10683 §2.1 只说了 32 个桶、范围对数地增长到 128；ALiBi 头数不是 2 的幂时的补法在作者的代码里，论文没有写；页面照这样分开写，不把代码的细节挂到论文上。

- [ ] **Step 9: rope-interpolation、absolute-position 和它的 spec、README**

先建页面再改 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。下面 absolute-position 和它的 spec 的三处原文是 Task 2 写的。

`src/content/topics/position-encoding/rope-interpolation.mdx`，frontmatter 的 related（13a 写的）：

原文：

```yaml
related: [rope, rope-base-length, partial-rope]
```

改成：

```yaml
related: [rope, rope-base-length, partial-rope, relative-position-bias]
```

`src/content/topics/position-encoding/rope-interpolation.mdx`，2611.31113 那条追问的最后一句（13a 写的）后面接一句：

原文：

```markdown
；它建议报告扩展结果时用调好的温度。
```

改成：

```markdown
；它建议报告扩展结果时用调好的温度。摘要说纯 BF16 训练时 ALiBi 看起来的优势也来自温度没调，见「相对位置与注意力偏置：Shaw、T5 bias 与 ALiBi」那一页。
```

`src/content/topics/position-encoding/absolute-position.mdx`，frontmatter 的 related（Task 2 写的）：

原文：

```yaml
related: [rope]
```

改成：

```yaml
related: [rope, relative-position-bias]
```

`tests/e2e/absolute-position.spec.ts`，related 的核对（Task 2 写的）：

原文：

```ts
  expect(related).toEqual(['rope']);
```

改成：

```ts
  expect(related).toEqual(['rope', 'relative-position-bias']);
```

`tests/e2e/absolute-position.spec.ts`，模块页的顺序和首页卡片（Task 2 写的）：本页只核对自己排第一，整个模块的顺序和卡片挪到 relative-position-bias 的 spec：

原文：

```ts
  expect(ids).toEqual(['absolute-position', 'rope', 'rope-interpolation', 'rope-base-length', 'partial-rope']);
  await expect(page.locator('article[data-topic="absolute-position"]')).toContainText('5 道面试题 · 含手撕');
  // 首页的「位置编码」卡片：5 个知识点、28 道题
  await page.goto('');
  await expect(page.locator('a[data-module="position-encoding"]')).toContainText('5 个知识点 · 28 题');
```

改成：

```ts
  expect(ids[0]).toBe('absolute-position');
  await expect(page.locator('article[data-topic="absolute-position"]')).toContainText('5 道面试题 · 含手撕');
```

`README.md`，「联动高亮」那一条里 rope 的两个 key 前面（Task 2 在这里插了 absolute-position 的 key，本任务接在它后面）：

原文：

```markdown
rope 的 `freq`（每对维度的频率）
```

改成：

```markdown
relative-position-bias 的 `t5` / `alibi`（按「方法」的档：矩阵、T5 时的短线和第一行读数，各对 `relative_position_bias.py` 里 `t5_bucket` 和 `alibi_bias` 的 return）、`weight`（柱子、虚线和第二行读数，对 `causal_weights` 的 return）、`slopes`（第三行读数，对 `alibi_slopes` 的 return）；rope 的 `freq`（每对维度的频率）
```

`README.md`，手撕代码清单里 `position-encoding/rope.py` 那一条前面（Task 2 在这里插了 absolute_position.py，本任务接在它后面）：

原文：

```markdown
、`position-encoding/rope.py`（PyTorch
```

改成：

```markdown
、`position-encoding/relative_position_bias.py`（NumPy，relative-position-bias 的手撕题；ALiBi 的斜率（头数不是 2 的幂时按作者代码的规则补）、带因果 mask 的 ALiBi 偏置矩阵、T5 的分桶（和 `transformers` v5.27.1 的 `_relative_position_bucket` 一样）、Shaw 的截断查表、带偏置的因果 softmax，图里的读数用 `figure_readouts` 算。测试核对 2 的幂个头的斜率是 2^(−8h/H)、公比 2^(−8/H)、最后一个总是 2^(−8)，12、6、3 个头的斜率接在后面、加一个头前面的不动，偏置矩阵对角线以下是 −m(i − j)、以上是 −∞，decoder 的 32 个桶（0 到 15 一个距离一个桶，16 到 18 是第 16 号桶，113 起是第 31 号）、每个桶的第一个距离、encoder 两边的桶、换桶数和最远距离以后的桶、按 `transformers` v5.27.1 那样用 float32 算到 2000 也一样，Shaw 的表有 2k + 1 行、分得出前后，权重每行加起来是 1、被 mask 的是 0、内容分数一样时 ALiBi 的一行成等比、分数整体加常数不变，图里的偏置（ALiBi 精确、T5 同一个桶一样），守卫的两侧（和 TS 一样的话），以及图里的读数和 `src/lib/rel-bias.ts` 逐个对上、没有读数挨着四舍五入的中点、累加的权重不挨着 0.5）、`position-encoding/rope.py`（PyTorch
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/relative-position-bias.spec.ts tests/e2e/absolute-position.spec.ts tests/e2e/rope-interpolation.spec.ts tests/e2e/slider-track.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts tests/e2e/module.spec.ts`
Expected：`126 page(s) built`；0 failed。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/relative-position-bias.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/13b-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `.viz-svg [data-hl-on] .pbx__frame { stroke: var(--link-hl); stroke-width: 2.5px; }` 改成 `.viz-svg [data-hl-on] .pbx__frame { stroke: var(--link-hl); stroke-width: 1px; }`（`src/styles/viz.css`，点亮的矩阵框太细）：`2 failed`
- `.viz-svg [data-hl-on] .pbx__bar { fill: var(--link-hl); stroke: none; }` 改成 `.viz-svg [data-hl-on] .pbx__bar { fill: var(--accent); stroke: none; }`（`src/styles/viz.css`，点亮时柱子不换颜色）：`2 failed`
- `.viz-svg [data-hl-on] .pbx__bar { fill: var(--link-hl); stroke: none; }` 改成 `.viz-svg [data-hl-on] .pbx__bar { fill: var(--link-hl); }`（`src/styles/viz.css`，点亮的柱子都描上 2.5px，连成一片）：`2 failed`
- `.viz-svg [data-hl-on] .pbx__cell { stroke: none; }` 改成 `.viz-svg [data-hl-on] .pbx__cell { stroke-opacity: 1; }`（`src/styles/viz.css`，点亮的矩阵每个格子都描上 2.5px，连成一片）：`2 failed`
- `.viz-svg [data-hl-on] .pbx__half { stroke: var(--link-hl); stroke-width: 2.5px; }` 改成 `.viz-svg [data-hl-on] .pbx__half { stroke: var(--link-hl); stroke-width: 2.5px; stroke-dasharray: none; }`（`src/styles/viz.css`，点亮的虚线变成实线）：`2 failed`
- `.viz-svg [data-hl-on] .pbx__bstart { stroke: var(--link-hl); stroke-width: 2px; }` 改成 `.viz-svg [data-hl-on] .pbx__bstart { stroke: var(--link-hl); stroke-width: 1px; }`（`src/styles/viz.css`，点亮时短线不加粗）：`2 failed`
- `.viz-svg .pbx__hitline, .viz-svg [data-hl-on] .pbx__hitline { fill: none; stroke: transparent; stroke-width: 12px;` 改成 `.viz-svg .pbx__hitline, .viz-svg [data-hl-on] .pbx__hitline { fill: none; stroke: transparent; stroke-width: 4px;`（`src/styles/viz.css`，命中的粗线太细）：`2 failed`
- `.viz-svg [data-hl-on] .pbx__bhit { fill: transparent; stroke: none; pointer-events: all; }` 改成 `.viz-svg [data-hl-on] .pbx__bhit { fill: transparent; stroke: var(--link-hl); pointer-events: all; }`（`src/styles/viz.css`，透明的矩形有了边）：`2 failed`
- `.pbx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }` 改成 `.pbx__row-read[data-hl-on] { background: transparent; }`（`src/styles/viz.css`，点亮的读数行没有底色）：`2 failed`
- `.pbx__half { stroke: var(--text); stroke-width: 1.5; stroke-dasharray: 4 3; }` 改成 `.pbx__half { stroke: var(--text); stroke-width: 1.5; }`（`src/styles/viz.css`，虚线画成实线）：`2 failed`
- `.viz-svg .pbx__cell, .viz-svg .pbx__frame, ` 改成 `.viz-svg .pbx__frame, `（`src/styles/viz.css`，格子接指针）：`4 failed`
- `return np.where(j <= i, bias, -np.inf)  # @hl:alibi` 改成 `return np.where(j <= i, bias, -np.inf)`（`solutions/position-encoding/relative_position_bias.py`，ALiBi 的 key 没有挂到代码上）：`4 failed`
- `return e / e.sum(axis=-1, keepdims=True)  # @hl:weight` 改成 `return e / e.sum(axis=-1, keepdims=True)  # @hl:slopes`（`solutions/position-encoding/relative_position_bias.py`，权重挂错 key）：`2 failed`
- `<RelBiasExplorer client:visible />` 改成 `<RelBiasExplorer />`（`src/content/topics/position-encoding/relative-position-bias.mdx`，图不水合）：`8 failed`
- `距离 0 的权重 0.070、距离 31 的 0.010` 改成 `距离 0 的权重 0.07、距离 31 的 0.01`（`src/content/topics/position-encoding/relative-position-bias.mdx`，对比题的读数和图的写法不一样）：`2 failed`
- `order: 2` 改成 `order: 8`（`src/content/topics/position-encoding/relative-position-bias.mdx`，排到模块的最后）：`2 failed`
- `摘要说纯 BF16 训练时 ALiBi 看起来的优势也来自温度没调，见「相对位置与注意力偏置：Shaw、T5 bias 与 ALiBi」那一页。` 改成 `摘要说纯 BF16 训练时 ALiBi 看起来的优势也来自温度没调。`（`src/content/topics/position-encoding/rope-interpolation.mdx`，rope-interpolation 不指过来）：`2 failed`

前十一条是 Task 3 的样式（点亮时的线宽、颜色、点亮的柱子和格子不描边、虚线、短线、透明粗线的 12px、透明矩形没有边、读数行的底色、格子不接指针），只有真的用指针点亮、在两种主题下查计算样式才抓得住；后六条是本页的解法挂的 key、图的水合、对比题里的读数、本页的 `order` 和 rope-interpolation 指过来的一句。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  141 passed (141)`、`Tests  1338 passed (1338)`（和 Task 3 一样）；pytest `1182 passed`（多了 `test_relative_position_bias.py` 的 11 个）；`126 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1182 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1728 passed`、`12 skipped`（本页的 spec 6 × 2 个，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 185、对比 108、计算 97、开放 112、手撕 83，共 585 题。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(位置编码|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('位置编码', '6 个知识点 · 34 题')`、`('手撕代码', '102 个知识点 · 88 题')`。

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/content/topics/position-encoding/relative-position-bias.mdx solutions/position-encoding/relative_position_bias.py solutions/position-encoding/test_relative_position_bias.py tests/e2e/relative-position-bias.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/position-encoding/relative_position_bias.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/position-encoding/relative-position-bias.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/position-encoding/relative-position-bias.mdx
```

Expected：`relative-position-bias.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/position-encoding/relative-position-bias.mdx src/content/topics/position-encoding/rope-interpolation.mdx`
Expected：没有输出。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs position-encoding/relative-position-bias/ position-encoding/rope-interpolation/; done`
Expected：两种配色一样。本页 `tables=[] displays=4 cut=0 minDisplaySlack=475 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`；rope-interpolation 是 `tables=[] displays=6 cut=0 minDisplaySlack=481 pageOverflow=0`（和 13a 量的一样），390 下 `pageOverflow=0 scrollingDisplays=0`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs position-encoding/relative-position-bias/ position-encoding/rope-interpolation/ position-encoding/`
Expected：1280 下三页都是 `scrollingPre=[] scrollingAc=[]`。390 下本页的 AnnotatedCode 在自己的框里多出 330px、手撕题答案里的代码块多出 364px，rope-interpolation 的是 280px 和 152px，不算问题（D62）；模块页是 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/13b-logs/slack390.mjs position-encoding/relative-position-bias/`
Expected：`displays=4 min390=65`，没有 `LOW` 行（T5 分桶的式子 67px，ALiBi 的 65px）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/13b-logs/svgfit.mjs figure.viz-explorable position-encoding/relative-position-bias/`
Expected：`[1280] position-encoding/relative-position-bias/ texts=17 pageOverflow=0 svgWidth=704` 和 `[390] position-encoding/relative-position-bias/ texts=17 pageOverflow=0 svgWidth=294`，下面没有别的行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/13b-logs/sliderw.mjs position-encoding/relative-position-bias/`（十种宽度下两条滑块轨道的宽度和名字的高度）
Expected：「方法」和「head h」390 下都是 320px、480 下 410px、600 下 256px；601 下 423 和 407px、700 下 522 和 506px；800、900、1280、1600 下 248 和 232px；1024 下 236 和 220px。两条的名字高度都是 23px（一行）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/13b-logs/scripts/acwide.mjs position-encoding/relative-position-bias/`（1280 下 AnnotatedCode 里离框的右边不到 40px 的行）
Expected：一个代码框，`"cw": 758`、`"sw": 758`（不滚动），`"wide"` 里只有两行 725px（`alibi_slopes`、`alibi_bias` 的守卫里报错的那两行，离框的右边还有 33px）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：左边的三角矩阵只有对角线和它下面的格子，越往左下越淡，最后一行有框；ALiBi 时拖动「head h」，第 1 个头只有对角线附近有颜色、第 8 个头整行都有，右边的柱子从距离 0 往右等比地变矮，一半处的虚线跟着往右挪；切到「T5 分桶」以后，距离 16 到 31 的柱子几根一组一样高，柱子下面的短线标出 16、19、21、24、27、31 这几个桶的起点，第一行读数写着 6 个桶；指着代码里挂了 key 的四行，图里对应的矩阵、柱子或读数亮起来（`t5`、`alibi` 只在选中那种方法时亮），指着矩阵、柱子或虚线，对应的代码亮；390 下两个滑块各占一行，名字都只占一行，读数不出框。「推导」一节的式子在 390 下不滚动；「手撕」一节的代码块只显示 region 里的五个函数。rope-interpolation 那一页讲 2611.31113 的追问末尾链到本页，「相关」里有本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/position-encoding/relative_position_bias.py solutions/position-encoding/test_relative_position_bias.py src/content/topics/position-encoding/relative-position-bias.mdx tests/e2e/relative-position-bias.spec.ts src/content/topics/position-encoding/rope-interpolation.mdx src/content/topics/position-encoding/absolute-position.mdx tests/e2e/absolute-position.spec.ts README.md
git commit -m "feat: relative-position-bias topic, the second page of the position-encoding module, with four ways to put distance into attention (Shaw's clipped tables of 2k + 1 rows for keys and values, 1803.02155 §3.2 with k = 16 for base; Transformer-XL's four terms with the key's position as the fixed sinusoid R_{i-j} and the query's as the learned u and v, 1901.02860 §3.3; T5's one learned scalar per head and bucket, 32 buckets up to 128 in 1910.10683 §2.1 and the bucketing as transformers v5.27.1's _relative_position_bucket, the decoder's 32 one-sided buckets and the encoder's 16 a side; ALiBi's fixed -m_h (i - j) with m_h = 2^(-8h/H), 2108.12409 §3, the non-power-of-2 rule only in the authors' code, the bias not scaled by 1/sqrt(d), the 1.3B model trained at 1024 and run at 2048 as its abstract states), PaTH's additive / multiplicative split, CoPE's gated counting, KERPLE's logarithmic kernel reducing to ALiBi for the triangle kernel, FIRE, BLOOM and MPT-7B as ALiBi users and FlashAttention's alibi_slopes from v2.4.0; RelBiasExplorer in the figure section with a warning that T5's per-bucket bias is a 示意, the figure-anchored 对比 of T5 buckets and ALiBi (weights 0.070 and 0.010 at distances 0 and 31 for head 4, half the weight within distance 9, the bucket starts 16, 19, 21, 24, 27 and 31, head 1 at distance 1 and head 8 at 15), the FP32 underflow of head 1 past distance 208, window follow-ups on 2608.03994, 2611.31113 and 2611.01472, the derivation with every symbol defined and the two widest displays split for 390 px, and a required NumPy solution with a 手撕 question (alibi_slopes, alibi_bias, t5_bucket, shaw_index and causal_weights in the region, first_distance, figure_bias_row and figure_readouts outside it), tested on both Pythons (the slopes for 8, 16, 12, 6 and 3 heads, the bias below and above the diagonal, the decoder's and encoder's buckets with the bucket count and farthest distance varied, transformers v5.27.1's float32 arithmetic agreeing up to 2000, Shaw's clipping, the weights' rows, the readouts equal to src/lib/rel-bias.ts and the guards on both sides) and E2E (12 tests over sliders, linking in both directions, code, questions, both themes' colours and lit styles with the cells and bars unstroked, stray labels, related and the module's order); rope-interpolation lists this page as related and its 2611.31113 follow-up points here, absolute-position lists it as related, absolute-position's spec pins only its own place (this page's spec pins the module, 6 pages, 34 questions), README lists the solution and the keys (Vitest 141 files / 1338, pytest 1182, 126 pages)"
```

---

### Task 5: nope-interleaved 的 Explorable（`NopeExplorer`）

**推荐模型：** standard（三个新文件照抄；CSS 末尾追加；README 一处按原文替换）

**Files:**
- Create: `src/lib/nope.ts`、`src/components/viz/NopeExplorer.tsx`、`tests/unit/nope.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `nox__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`、`Board`、全站的联动高亮。
- Produces：
  - `src/lib/nope.ts`：设定 `NP_LAYERS`（48）、`NP_INTERVAL`（4）、`NP_M`（64 个位置）、`NP_GAP`（目标的 logit 差 9）、`NP_FLOOR`（8192）、`NP_ATTN_SCALE`（0.1）、`NP_KS`（横轴 $T = 2^k$，$k = 10$ 到 24）；开关 `NP_TEMPS`（`不调`、`Llama 4`）、`NP_KEYS`（`plain`、`llama4`）、`NP_TEMP_INIT`（0）、`NP_M_INIT`（8）；`npIsNope(layer)`（第 `layer` 层（从 0 数）是不是不加位置编码的层，`layer + 1` 是 4 的倍数）、`npUniform(m)`（$1/(m + 1)$）、`npLlama4Scale(p)`（$1 + 0.1\ln(1 + \lfloor (p + 1)/8192 \rfloor)$）、`npTarget(T, gap, scale)`（$T$ 个 key 里比其余高 `gap` 的目标、logit 整体乘上 `scale` 以后的权重）、`npCurve(temp)`（$T = 2^{10}$ 到 $2^{24}$ 时目标的权重；Llama 4 那一档按最后一个 query 的位置 $p = T - 1$ 乘上温度）、`npReadouts(temp, m)`（`name`、`key`、`m`、`frac`、`w13`、`w20`、`w24`、`scale20`）；几何 `NPX`、`npxLayer`、`npxBar`、`npxY`、`npxK`。坏的参数抛整句（层号越界、位置不是非负整数、key 数不是正整数、logit 差不是有限数或缩放不是正数、开关不是 0 或 1、位置越界、值不在 $[0, 1]$、$k$ 不在 10 到 24）。
  - `src/components/viz/NopeExplorer.tsx`：命名导出 `NopePlot({ temp, m })`、默认导出 `NopeExplorer`（页面里用 `client:visible`），两个滑块的参数导出成 `NP_PARAMS`（单元测试逐个核对名字、范围、初值和每一档的写法）。滑块的 key 是 `m`、`t`，名字是「位置 m」「温度」；「温度」是两档的开关，初值是「不调」。
  - 联动 key：`layers`（顶上一行和第三行读数）、`uniform`（左边的柱子、当前位置的框和第一行读数）、`plain`、`llama4`（当前档的曲线和第二行读数；按「温度」的档只有一个在图里）。Task 6 的解法给这四个 key 各挂一行代码。
  - 类名（Task 6 的 E2E 用）：`nox`（`data-temp`、`data-m`）、`nox__layers`、`nox__layer`、`nox__layer--nope`、`nox__hit`、`nox__bars`、`nox__bar`、`nox__cur`、`nox__curves`、`nox__hitline`、`nox__line`、`nox__line--ref`、`nox__floor`、`nox__flabel`、`nox__grid`、`nox__tick`、`nox__ytick`、`nox__rowname`、`nox__key`、`nox__swatch`、`nox__name`、`nox__read`、`nox__row-read`、`nox__note`，读数的 `b[data-v]`（`frac`、`w13`、`w20`、`w24`、`scale`）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/nope.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import NopeExplorer, { NP_PARAMS, NopePlot } from '../../src/components/viz/NopeExplorer';
import {
  NP_ATTN_SCALE,
  NP_FLOOR,
  NP_GAP,
  NP_INTERVAL,
  NP_KEYS,
  NP_KS,
  NP_LAYERS,
  NP_M,
  NP_M_INIT,
  NP_TEMP_INIT,
  NP_TEMPS,
  NPX,
  npCurve,
  npIsNope,
  npLlama4Scale,
  npReadouts,
  npTarget,
  npUniform,
  npxBar,
  npxK,
  npxLayer,
  npxY,
} from '../../src/lib/nope';

const render = (t: number, m: number) => renderToStaticMarkup(<NopePlot temp={t} m={m} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, k) => a + k);
const lines = (html: string) => [...html.matchAll(/<polyline class="(nox__[^"]*)" points="([^"]*)"/g)].map((m) => [m[1], m[2]]);
const points = (c: number[]) => c.map((w, i) => `${npxK(NP_KS[i])},${npxY(w)}`).join(' ');
const NB = '\u00a0';
// 两档在 T = 2^10 到 2^24 时目标的权重（六位小数），和 solutions/position-encoding/test_nope_interleaved.py 一样
const PLAIN = [0.887904, 0.798327, 0.664292, 0.497302, 0.330926, 0.198264, 0.110039, 0.058223, 0.029984, 0.01522, 0.007668, 0.003849, 0.001928, 0.000965, 0.000483];
const LLAMA4 = [0.887904, 0.798327, 0.664292, 0.648634, 0.570711, 0.512826, 0.471821, 0.441864, 0.418292, 0.39823, 0.380103, 0.363103, 0.346833, 0.331107, 0.315844];

describe('the layers, the uniform output and the temperature', () => {
  it('the setting: 48 layers, every 4th without positions, 64 positions, a gap of 9, the 8192 and 0.1 of Llama 4, T = 2^10 to 2^24, the switch’s two states and keys', () => {
    expect([NP_LAYERS, NP_INTERVAL, NP_M, NP_GAP, NP_FLOOR, NP_ATTN_SCALE]).toEqual([48, 4, 64, 9, 8192, 0.1]);
    expect(NP_KS).toEqual(range(10, 24));
    expect(NP_TEMPS).toEqual(['不调', 'Llama 4']);
    expect(NP_KEYS).toEqual(['plain', 'llama4']);
    expect([NP_TEMP_INIT, NP_M_INIT]).toEqual([0, 8]);
  });

  it('layers 3, 7, …, 47 (from 0) take no positions: 12 of 48, the 4th of every group', () => {
    const nope = range(0, 47).filter(npIsNope);
    expect(nope).toEqual(range(0, 11).map((g) => 4 * g + 3));
    expect(nope.length).toBe(12);
    // 守卫的两侧：第 0 层和第 47 层能过，-1、48、1.5 报错
    for (const bad of [-1, 48, 1.5]) expect(() => npIsNope(bad)).toThrow(`layer ${bad} out of range 0 to 47`);
  });

  it('with equal scores and only <bos> carrying a 1, position m spreads its attention over m + 1 keys and outputs 1/(m + 1)', () => {
    expect([0, 1, 3, 8, 63].map(npUniform)).toEqual([1, 0.5, 0.25, 1 / 9, 1 / 64]);
    // 每一个位置都不同、往后越来越小，前馈层分得开
    for (let m = 1; m < 1000; m++) expect(npUniform(m)).toBeLessThan(npUniform(m - 1));
    for (const bad of [-1, 1.5]) expect(() => npUniform(bad)).toThrow(`the position must be a non-negative integer, got ${bad}`);
  });

  it('Llama 4 multiplies the query at position p by 1 + 0.1·ln(1 + ⌊(p + 1)/8192⌋): 1 below 8191, a step every 8192 positions', () => {
    expect([0, 8190].map(npLlama4Scale)).toEqual([1, 1]);
    expect(npLlama4Scale(8191)).toBe(1 + 0.1 * Math.log(2));
    expect(npLlama4Scale(16382)).toBe(npLlama4Scale(8191));
    expect(npLlama4Scale(16383)).toBe(1 + 0.1 * Math.log(3));
    expect(npLlama4Scale(2 ** 20 - 1)).toBe(1 + 0.1 * Math.log(129));
    expect(npLlama4Scale(10 * 2 ** 20 - 1)).toBe(1 + 0.1 * Math.log(1281));
    for (const bad of [-1, 2.5]) expect(() => npLlama4Scale(bad)).toThrow(`the position must be a non-negative integer, got ${bad}`);
  });

  it('a target with a gap g over T − 1 equal keys gets 1/(1 + (T − 1)e^(−sg)), which falls towards 0 as T grows', () => {
    expect(npTarget(1, 9, 1)).toBe(1);
    expect(npTarget(2, 0, 1)).toBe(0.5);
    // atol 1e-15：两种写法差在末位
    expect(Math.abs(npTarget(8192, 9, 1) - Math.exp(9) / (Math.exp(9) + 8191))).toBeLessThan(1e-15);
    expect(Math.abs(npTarget(100, 2, 1.5) - Math.exp(3) / (Math.exp(3) + 99))).toBeLessThan(1e-15);
    for (let k = 1; k < 30; k++) expect(npTarget(2 ** k, 9, 1)).toBeLessThan(npTarget(2 ** (k - 1), 9, 1));
    for (const bad of [0, 1.5]) expect(() => npTarget(bad, 9, 1)).toThrow(`the number of keys must be a positive integer, got ${bad}`);
    expect(() => npTarget(8, NaN, 1)).toThrow('the gap must be finite and the scale positive, got NaN and 1');
    expect(() => npTarget(8, 9, 0)).toThrow('the gap must be finite and the scale positive, got 9 and 0');
  });

  it('the two curves: the same up to T = 2^12, then the scaled one keeps the target far above the plain one', () => {
    const p = npCurve(0);
    const l = npCurve(1);
    // atol 5e-7：只核对到第六位小数
    p.forEach((w, i) => expect(Math.abs(w - PLAIN[i])).toBeLessThan(5e-7));
    l.forEach((w, i) => expect(Math.abs(w - LLAMA4[i])).toBeLessThan(5e-7));
    expect(l.slice(0, 3)).toEqual(p.slice(0, 3));
    for (let i = 3; i < 15; i++) expect(l[i] - p[i]).toBeGreaterThan(0.15);
    for (const bad of [2, -1, 0.5]) expect(() => npCurve(bad)).toThrow(`the temperature switch is 0 or 1, got ${bad}`);
  });
});

describe('the readouts', () => {
  it('at every position with either switch state', () => {
    for (const m of range(0, 63)) {
      expect(npReadouts(0, m)).toEqual({ name: '不调', key: 'plain', m, frac: `1/${m + 1}`, w13: '0.497', w20: '0.008', w24: '0.000', scale20: '1.000' });
      expect(npReadouts(1, m)).toEqual({ name: 'Llama 4', key: 'llama4', m, frac: `1/${m + 1}`, w13: '0.649', w20: '0.380', w24: '0.316', scale20: '1.486' });
    }
    for (const bad of [64, -1, 2.5]) expect(() => npReadouts(0, bad)).toThrow(`position ${bad} out of range`);
    expect(() => npReadouts(2, 0)).toThrow('the temperature switch is 0 or 1, got 2');
  });

  it('no readout near a rounding midpoint', () => {
    let worst = 1;
    for (const t of [0, 1]) {
      const c = npCurve(t);
      for (const x of [c[3], c[10], c[14], t ? npLlama4Scale(2 ** 20 - 1) : 1]) worst = Math.min(worst, Math.abs(((x * 1000) % 1) - 0.5));
    }
    // 最近的一个是 T = 2^24 时不调的 0.000483，离中点 0.017 个末位
    expect(worst).toBeGreaterThan(0.01);
  });
});

describe('NopePlot', () => {
  it('48 layer cells from x = 70, 6.5 apart, the 4th of every group in the NoPE class; ticks at layers 1, 4 and 48', () => {
    const html = render(0, 8);
    const cells = [...html.matchAll(/<rect class="(nox__layer[^"]*)" data-l="(\d+)" x="([\d.]+)" y="12" width="5.5" height="9"><\/rect>/g)];
    expect(cells.map((c) => Number(c[2]))).toEqual(range(0, 47));
    cells.forEach((c, l) => expect([c[1], Number(c[3])]).toEqual([npIsNope(l) ? 'nox__layer nox__layer--nope' : 'nox__layer', npxLayer(l)]));
    expect(html).toContain('<g class="nox__layers" data-hl="layers"><rect class="nox__hit" x="70" y="12" width="312" height="9"></rect>');
    expect(html).toContain('<text class="nox__rowname" x="4" y="20">48 层</text>');
    const ticks = [...html.matchAll(/class="nox__tick" x="([\d.]+)" y="(\d+)" text-anchor="middle">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])]);
    expect(ticks).toEqual([
      ['1', 72.75, 31],
      ['4', 92.25, 31],
      ['48', 378.25, 31],
      ['0', 45.1, 176],
      ['31', 113.3, 176],
      ['63', 183.7, 176],
      ...[['2¹⁰', 226], ['2¹³', 259], ['2¹⁶', 292], ['2²⁰', 336], ['2²⁴', 380]].map(([t, x]) => [t, x, 176]),
    ]);
  });

  it('64 bars of 1/(m + 1), the frame around position m, and the hit rect under them', () => {
    for (const m of [0, 8, 63]) {
      const html = render(0, m);
      const bars = [...html.matchAll(/<rect class="nox__bar" data-k="(\d+)" x="([\d.]+)" y="([\d.]+)" width="1.6" height="([\d.]+)"><\/rect>/g)];
      expect(bars.map((b) => Number(b[1]))).toEqual(range(0, 63));
      bars.forEach((b, i) => expect([Number(b[2]), Number(b[3]), Number(b[4])]).toEqual([npxBar(i), npxY(npUniform(i)), Number((162 - npxY(npUniform(i))).toFixed(2))]));
      const y = npxY(npUniform(m));
      expect(html).toContain(`<rect class="nox__cur" x="${Number((npxBar(m) - 0.7).toFixed(2))}" y="${Number((y - 0.7).toFixed(2))}" width="3" height="${Number((162 - y + 1.4).toFixed(2))}"></rect></g>`);
      expect(html).toContain(`data-temp="0" data-m="${m}"`);
    }
    expect(render(1, 0)).toContain('<rect class="nox__cur" x="43.6" y="51.3" width="3" height="111.4"></rect>');
    expect(render(1, 8)).toContain('<g class="nox__bars" data-hl="uniform"><rect class="nox__hit" x="44" y="52" width="140.8" height="110"></rect><rect class="nox__bar" data-k="0" x="44.3" y="52" width="1.6" height="110"></rect>');
  });

  it('the solid line is the switch’s state with a hit line under it, the dashed one never scaled; the 8192 line where Llama 4 starts', () => {
    for (const t of [0, 1]) {
      const html = render(t, 8);
      expect(lines(html)).toEqual([
        ['nox__hitline', points(npCurve(t))],
        ['nox__line nox__line--ref', points(npCurve(0))],
        ['nox__line', points(npCurve(t))],
      ]);
      expect(html).toContain(`<g class="nox__curves" data-hl="${NP_KEYS[t]}">`);
      expect(html).toContain('<line class="nox__floor" x1="259" y1="52" x2="259" y2="162"></line><text class="nox__flabel" x="261" y="61">8192</text>');
    }
    expect(points(npCurve(0)).startsWith('226,64.33 237,74.18 248,88.93 259,107.3 ')).toBe(true);
    expect(points(npCurve(1)).startsWith('226,64.33 237,74.18 248,88.93 259,90.65 ')).toBe(true);
    expect(points(npCurve(1)).endsWith(' 380,127.26')).toBe(true);
  });

  it('the grids, the y ticks, the names and the legend', () => {
    const html = render(0, 8);
    expect(count(html, /class="nox__grid"/g)).toBe(6);
    expect(html).toContain('<line class="nox__grid" x1="44" y1="162" x2="184.8" y2="162"></line><line class="nox__grid" x1="226" y1="162" x2="380" y2="162"></line>');
    const yt = [...html.matchAll(/class="nox__ytick" x="(\d+)" y="([\d.]+)" text-anchor="end">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])]);
    expect(yt).toEqual([
      ['0', 40, 165],
      ['0', 222, 165],
      ['0.5', 40, 110],
      ['0.5', 222, 110],
      ['1', 40, 55],
      ['1', 222, 55],
    ]);
    expect([...html.matchAll(/class="nox__rowname" x="([\d.]+)" y="(\d+)"[^>]*>([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['48 层', 4, 20],
      ['这一层的输出', 44, 46],
      ['目标分到的权重', 226, 46],
      ['位置 m', 114.4, 192],
      ['上下文长度 T', 303, 192],
    ]);
    expect([...html.matchAll(/class="nox__name" x="(\d+)" y="208">([^<]*)</g)].map((m) => [m[2], Number(m[1])])).toEqual([
      ['不加位置编码', 16],
      ['RoPE', 96],
      ['开关的档', 242],
      ['不调', 316],
    ]);
    expect(html).toContain('<rect class="nox__swatch nox__layer nox__layer--nope" x="4" y="200" width="8" height="8"></rect>');
    expect(html).toContain('<line class="nox__swatch nox__line nox__line--ref" x1="300" y1="205" x2="312" y2="205"></line>');
  });

  it('the keys: layers on the strip and the third readout, uniform on the bars and the first, plain or llama4 on the curves and the second', () => {
    for (const t of [0, 1]) {
      const html = render(t, 8);
      expect(count(html, /data-hl="layers"/g)).toBe(2);
      expect(count(html, /data-hl="uniform"/g)).toBe(2);
      expect(count(html, new RegExp(`data-hl="${NP_KEYS[t]}"`, 'g'))).toBe(2);
      expect(count(html, new RegExp(`data-hl="${NP_KEYS[1 - t]}"`, 'g'))).toBe(0);
      expect(count(html, /class="nox__hit"/g)).toBe(2);
      expect(count(html, /class="nox__hitline"/g)).toBe(1);
    }
  });

  it('the readout rows carry their keys and the numbers', () => {
    const p = render(0, 8);
    expect(['frac', 'w13', 'w20', 'w24', 'scale'].map((k) => v(p, k))).toEqual(['1/9', '0.497', '0.008', '0.000', '1.000']);
    expect(p).toContain(`<p class="nox__row-read" data-hl="uniform">位置 8：均匀地分给 9${NB}个 key，输出 <b data-v="frac">1/9</b></p>`);
    expect(p).toContain('<p class="nox__row-read" data-hl="plain">不调：目标的权重在 T = 8192 时 <b data-v="w13">0.497</b>，T = 2^20 时 <b data-v="w20">0.008</b>，T = 2^24 时 <b data-v="w24">0.000</b>；T = 2^20 时 q 乘上 <b data-v="scale">1.000</b></p>');
    expect(p).toContain(`<p class="nox__row-read" data-hl="layers">48 层里每 4 层的第 4 层不加位置编码，共 12${NB}层</p>`);
    const l = render(1, 63);
    expect(['frac', 'w13', 'w20', 'w24', 'scale'].map((k) => v(l, k))).toEqual(['1/64', '0.649', '0.380', '0.316', '1.486']);
    expect(l).toContain('<p class="nox__row-read" data-hl="llama4">Llama 4：目标的权重在 T = 8192 时 ');
    expect(render(0, 0)).toContain('aria-label="位置 0 的输出 1/1；不调：T = 8192 时目标的权重 0.497，T = 2^20 时 0.008"');
    expect(l).toContain('aria-label="位置 63 的输出 1/64；Llama 4：T = 8192 时目标的权重 0.649，T = 2^20 时 0.380"');
  });

  it('the geometry: everything inside the board, the strip above the panels, the ticks, names and legend in rows that do not touch', () => {
    expect([npxLayer(0), npxLayer(47), npxBar(0), npxBar(63), npxK(10), npxK(24)]).toEqual([70, 375.5, 44.3, 182.9, 226, 380]);
    expect([npxY(0), npxY(0.5), npxY(1)]).toEqual([162, 107, 52]);
    expect(npxLayer(47) + NPX.SW).toBeLessThan(NPX.W - 4);
    expect(NPX.X0 + NP_M * NPX.BW + 16).toBeLessThan(npxK(10) - 4 - 13);
    // 层号是 9px 的数字，基线以下没有笔画；行名是 10px 的汉字，从基线往上约 10px：两行之间留 5px
    expect(NPX.Y0 - 6 - 10 - (NPX.SY + NPX.SH + 10)).toBeGreaterThanOrEqual(5);
    expect(NPX.TICK_Y - 7).toBeGreaterThan(npxY(0) + 3);
    expect(NPX.NAME_Y - NPX.TICK_Y).toBeGreaterThanOrEqual(13);
    expect(NPX.LEGEND_Y - NPX.NAME_Y).toBeGreaterThanOrEqual(13);
    expect(NPX.LEGEND_Y + 3).toBeLessThan(NPX.H);
    // 守卫的两侧
    for (const bad of [-1, 48, 0.5]) expect(() => npxLayer(bad)).toThrow(`layer ${bad} out of range 0 to 47`);
    for (const bad of [-1, 64]) expect(() => npxBar(bad)).toThrow(`position ${bad} out of range`);
    for (const bad of [9, 25, 12.5]) expect(() => npxK(bad)).toThrow(`k ${bad} out of range 10 to 24`);
    for (const bad of [-0.01, 1.01, NaN]) expect(() => npxY(bad)).toThrow(`a value in [0, 1], got ${bad}`);
  });

  it('the explorer starts at position 8 without the temperature, with the two slider labels and the note’s sentences', () => {
    const html = renderToStaticMarkup(<NopeExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="不加位置编码的层、因果 mask 下的均匀注意力和 Llama 4 的温度：拖动位置 m、切换温度，看 48 层里哪些层不加位置编码、位置 m 这一层的输出和目标的权重随上下文长度怎样变">');
    expect(html).toContain('<p class="nox__note">顶上是 Llama 4 Scout 的 48 层（transformers v5.27.1 的默认设置）：每 4 层的第 4 层不加位置编码、看全部的上文，其余的层用 RoPE、只看自己所在的 8192 个 token 一块。左边按 2305.19466 附录 C.1 的构造精确算出：内容分数都一样、只有位置 0 的 &lt;bos&gt; 的 value 是 1，因果 mask 下位置 m 均匀地看 m + 1 个 key，这一层的输出就是 1/(m + 1)，后面的前馈层能从它读出 m。右边是示意：T 个 key 里一个目标的 logit 比其余的高 9，其余的都一样；不调温度时 T 越大目标分到的越少，Llama 4 那一档给最后一个 query 乘上 1 + 0.1·ln(1 + ⌊T/8192⌋)，虚线是不调的那条。</p>');
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['位置 m', '温度']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['8', '不调']);
    expect(html).toContain('data-temp="0" data-m="8"');
    expect(html).toContain('左边按 2305.19466 附录 C.1 的构造精确算出');
    expect(html).toContain('右边是示意：T 个 key 里一个目标的 logit 比其余的高 9，其余的都一样；');
    expect(html).toContain('Llama 4 那一档给最后一个 query 乘上 1 + 0.1·ln(1 + ⌊T/8192⌋)，虚线是不调的那条。');
    expect(html).not.toContain('<!--');
  });

  it('NP_PARAMS: the position slider runs 0 to 63 and the switch has two states, with every step’s format', () => {
    expect(NP_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(NP_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([['m', '位置 m', 0, 63, 8], ['t', '温度', 0, 1, 0]]);
    expect(range(0, 63).map((i) => NP_PARAMS[0].format(i))).toEqual(range(0, 63).map(String));
    expect([0, 1].map((i) => NP_PARAMS[1].format(i))).toEqual(['不调', 'Llama 4']);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/nope.test.tsx`
Expected：失败，报找不到 `../../src/components/viz/NopeExplorer`（文件还不存在）。

- [ ] **Step 3: 层、均匀注意力、温度、目标的权重和几何**

新建 `src/lib/nope.ts`：

```ts
/** nope-interleaved 的图的设定：Llama 4 Scout 的 48 层（每 4 层的第 4 层不加位置编码）、因果 mask 下 64 个位置的均匀注意力、目标 key 的 logit 比其余的高 9 */
export const NP_LAYERS = 48;
export const NP_INTERVAL = 4;
export const NP_M = 64;
export const NP_GAP = 9;
/** Llama 4 的温度：q 乘上 1 + 0.1·ln(1 + ⌊(p + 1)/8192⌋)，只在不加位置编码的层 */
export const NP_FLOOR = 8192;
export const NP_ATTN_SCALE = 0.1;
/** 右边的横轴：上下文长度 T = 2^k，k = 10 到 24 */
export const NP_KS: readonly number[] = Array.from({ length: 15 }, (_, i) => 10 + i);
/** 「温度」开关的两档、它们的联动 key，和两个滑块的初值 */
export const NP_TEMPS: readonly string[] = ['不调', 'Llama 4'];
export const NP_KEYS: readonly string[] = ['plain', 'llama4'];
export const NP_TEMP_INIT = 0;
export const NP_M_INIT = 8;

function checkLayer(layer: number) {
  if (!(Number.isInteger(layer) && layer >= 0 && layer < NP_LAYERS)) throw new Error(`layer ${layer} out of range 0 to ${NP_LAYERS - 1}`);
}

/** 第 layer 层（从 0 数）是不是不加位置编码的层：(layer + 1) 是 4 的倍数 */
export function npIsNope(layer: number): boolean {
  checkLayer(layer);
  return (layer + 1) % NP_INTERVAL === 0;
}

/** 内容分数都一样、只有 <bos> 的 value 是 1 时，位置 m（从 0 数，<bos> 在位置 0）这一层的输出：均匀地分给 m + 1 个 key，得到 1/(m + 1) */
export function npUniform(m: number): number {
  if (!(Number.isInteger(m) && m >= 0)) throw new Error(`the position must be a non-negative integer, got ${m}`);
  return 1 / (m + 1);
}

/** Llama 4 给位置 p（从 0 数）的 query 乘的数：1 + 0.1·ln(1 + ⌊(p + 1)/8192⌋)，p + 1 < 8192 时是 1 */
export function npLlama4Scale(p: number): number {
  if (!(Number.isInteger(p) && p >= 0)) throw new Error(`the position must be a non-negative integer, got ${p}`);
  return 1 + NP_ATTN_SCALE * Math.log(1 + Math.floor((p + 1) / NP_FLOOR));
}

/** T 个 key 里一个目标的 logit 比其余 T − 1 个高 gap，logit 整体乘上 scale 以后目标分到的权重 */
export function npTarget(T: number, gap: number, scale: number): number {
  if (!(Number.isInteger(T) && T >= 1)) throw new Error(`the number of keys must be a positive integer, got ${T}`);
  if (!(Number.isFinite(gap) && Number.isFinite(scale) && scale > 0)) throw new Error(`the gap must be finite and the scale positive, got ${gap} and ${scale}`);
  return 1 / (1 + (T - 1) * Math.exp(-scale * gap));
}

function checkPos(m: number) {
  if (!(Number.isInteger(m) && m >= 0 && m < NP_M)) throw new Error(`position ${m} out of range`);
}

function checkTemp(temp: number) {
  if (!(temp === 0 || temp === 1)) throw new Error(`the temperature switch is 0 or 1, got ${temp}`);
}

/** 右边的曲线：T = 2^10 到 2^24 时目标的权重；Llama 4 那一档按最后一个 query 的位置 p = T − 1 乘上温度 */
export function npCurve(temp: number): number[] {
  checkTemp(temp);
  return NP_KS.map((k) => {
    const T = 2 ** k;
    return npTarget(T, NP_GAP, temp ? npLlama4Scale(T - 1) : 1);
  });
}

/** 图下面的读数 */
export function npReadouts(temp: number, m: number) {
  checkTemp(temp);
  checkPos(m);
  const c = npCurve(temp);
  const at = (k: number) => c[NP_KS.indexOf(k)];
  return {
    name: NP_TEMPS[temp],
    key: NP_KEYS[temp],
    m,
    frac: `1/${m + 1}`,
    w13: at(13).toFixed(3),
    w20: at(20).toFixed(3),
    w24: at(24).toFixed(3),
    scale20: (temp ? npLlama4Scale(2 ** 20 - 1) : 1).toFixed(3),
  };
}

/** 图的几何：顶上一行 48 层，左边是 64 个位置的输出，右边是目标的权重随 log₂ T 的曲线 */
export const NPX = {
  W: 400,
  H: 214,
  SX0: 70,
  SW: 6.5,
  SY: 12,
  SH: 9,
  X0: 44,
  BW: 2.2,
  BAR: 1.6,
  Y0: 52,
  YH: 110,
  RX0: 226,
  RDX: 11,
  TICK_Y: 176,
  NAME_Y: 192,
  LEGEND_Y: 208,
} as const;

/** 第 layer 层那一格的左边 */
export function npxLayer(layer: number): number {
  checkLayer(layer);
  return Number((NPX.SX0 + layer * NPX.SW).toFixed(2));
}
/** 位置 m 那根柱子的左边 */
export function npxBar(m: number): number {
  checkPos(m);
  return Number((NPX.X0 + m * NPX.BW + (NPX.BW - NPX.BAR) / 2).toFixed(2));
}
/** 权重或输出 v ∈ [0, 1] 的纵坐标 */
export function npxY(v: number): number {
  if (!(v >= 0 && v <= 1)) throw new Error(`a value in [0, 1], got ${v}`);
  return Number((NPX.Y0 + NPX.YH * (1 - v)).toFixed(2));
}
/** T = 2^k 的横坐标 */
export function npxK(k: number): number {
  if (!(Number.isInteger(k) && k >= NP_KS[0] && k <= NP_KS[NP_KS.length - 1])) throw new Error(`k ${k} out of range 10 to 24`);
  return NPX.RX0 + (k - NP_KS[0]) * NPX.RDX;
}
```

顶上一行和温度照 `transformers` v5.27.1 的 Llama 4 默认设置（`no_rope_layer_interval` 4、`floor_scale` 8192、`attn_scale` 0.1，温度只乘在不加位置编码的层的 query 上）；左边按 2305.19466 附录 C.1 的构造精确算（内容分数都一样、只有位置 0 的 `<bos>` 的 value 是 1，因果 mask 下位置 $m$ 的输出是 $1/(m + 1)$）。右边是示意：一个目标的 logit 比其余的高 9，不代表哪个模型测出来的分数，Task 6 的页面在提示框里写明。

- [ ] **Step 4: 组件**

新建 `src/components/viz/NopeExplorer.tsx`：

```tsx
import {
  NP_FLOOR,
  NP_GAP,
  NP_INTERVAL,
  NP_KEYS,
  NP_KS,
  NP_LAYERS,
  NP_M,
  NP_M_INIT,
  NP_TEMP_INIT,
  NP_TEMPS,
  NPX,
  npCurve,
  npIsNope,
  npReadouts,
  npUniform,
  npxBar,
  npxK,
  npxLayer,
  npxY,
} from '../../lib/nope';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const M_TICKS = [0, 31, 63];
const K_TICKS = [10, 13, 16, 20, 24];
const V_TICKS = [0, 0.5, 1];
const SUP: Record<string, string> = { 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const pow2 = (k: number) => `2${String(k).replace(/\d/g, (c) => SUP[c])}`;
const LEFT_W = NP_M * NPX.BW;
const points = (c: number[]) => c.map((w, i) => `${npxK(NP_KS[i])},${npxY(w)}`).join(' ');
const PLAIN = points(npCurve(0));

/**
 * 顶上：Llama 4 Scout 的 48 层，每 4 层的第 4 层不加位置编码（主色），其余用 RoPE（灰色）；
 * 左边：内容分数都一样、只有 <bos> 的 value 是 1 时，位置 0 到 63 这一层的输出 1/(m + 1)，框出位置 m；
 * 右边：一个目标 key 的 logit 比其余的高 9 时，它分到的权重随上下文长度 T = 2^10 到 2^24 的曲线，虚线不调温度，实线是开关的档。
 * 联动 key：layers（顶上一行和第三行读数 ↔ nope_interleaved.py 里 nope_layers 的 return）、
 * uniform（柱子和第一行读数 ↔ uniform_output 的 return）、plain / llama4（按开关的档：曲线和第二行读数 ↔ target_weight / llama4_scale 的 return）。
 */
export function NopePlot({ temp, m }: { temp: number; m: number }) {
  const rd = npReadouts(temp, m);
  const key = NP_KEYS[temp];
  const cur = points(npCurve(temp));
  return (
    <div className="nox" data-temp={temp} data-m={m}>
      <Board
        width={NPX.W}
        height={NPX.H}
        label={`位置 ${m} 的输出 ${rd.frac}；${rd.name}：T = 8192 时目标的权重 ${rd.w13}，T = 2^20 时 ${rd.w20}`}
      >
        <g className="nox__layers" data-hl="layers">
          <rect className="nox__hit" x={NPX.SX0} y={NPX.SY} width={NP_LAYERS * NPX.SW} height={NPX.SH} />
          {Array.from({ length: NP_LAYERS }, (_, l) => (
            <rect key={l} className={npIsNope(l) ? 'nox__layer nox__layer--nope' : 'nox__layer'} data-l={l} x={npxLayer(l)} y={NPX.SY} width={NPX.SW - 1} height={NPX.SH} />
          ))}
        </g>
        <text className="nox__rowname" x={4} y={NPX.SY + 8}>
          48 层
        </text>
        {[1, 4, 48].map((l) => (
          <text key={l} className="nox__tick" x={Number((npxLayer(l - 1) + (NPX.SW - 1) / 2).toFixed(2))} y={NPX.SY + NPX.SH + 10} textAnchor="middle">
            {String(l)}
          </text>
        ))}
        {V_TICKS.map((v) => (
          <g key={v}>
            <line className="nox__grid" x1={NPX.X0} y1={npxY(v)} x2={NPX.X0 + LEFT_W} y2={npxY(v)} />
            <line className="nox__grid" x1={npxK(10)} y1={npxY(v)} x2={npxK(24)} y2={npxY(v)} />
            <text className="nox__ytick" x={NPX.X0 - 4} y={npxY(v) + 3} textAnchor="end">
              {String(v)}
            </text>
            <text className="nox__ytick" x={npxK(10) - 4} y={npxY(v) + 3} textAnchor="end">
              {String(v)}
            </text>
          </g>
        ))}
        <text className="nox__rowname" x={NPX.X0} y={NPX.Y0 - 6}>
          这一层的输出
        </text>
        <text className="nox__rowname" x={npxK(10)} y={NPX.Y0 - 6}>
          目标分到的权重
        </text>
        <g className="nox__bars" data-hl="uniform">
          <rect className="nox__hit" x={NPX.X0} y={NPX.Y0} width={LEFT_W} height={NPX.YH} />
          {Array.from({ length: NP_M }, (_, i) => (
            <rect key={i} className="nox__bar" data-k={i} x={npxBar(i)} y={npxY(npUniform(i))} width={NPX.BAR} height={Number((NPX.Y0 + NPX.YH - npxY(npUniform(i))).toFixed(2))} />
          ))}
          <rect className="nox__cur" x={Number((npxBar(m) - 0.7).toFixed(2))} y={Number((npxY(npUniform(m)) - 0.7).toFixed(2))} width={NPX.BAR + 1.4} height={Number((NPX.Y0 + NPX.YH - npxY(npUniform(m)) + 1.4).toFixed(2))} />
        </g>
        <line className="nox__floor" x1={npxK(13)} y1={NPX.Y0} x2={npxK(13)} y2={NPX.Y0 + NPX.YH} />
        <text className="nox__flabel" x={npxK(13) + 2} y={NPX.Y0 + 9}>
          {String(NP_FLOOR)}
        </text>
        <g className="nox__curves" data-hl={key}>
          <polyline className="nox__hitline" points={cur} />
          <polyline className="nox__line nox__line--ref" points={PLAIN} />
          <polyline className="nox__line" points={cur} />
        </g>
        {M_TICKS.map((i) => (
          <text key={`m${i}`} className="nox__tick" x={Number((npxBar(i) + NPX.BAR / 2).toFixed(2))} y={NPX.TICK_Y} textAnchor="middle">
            {String(i)}
          </text>
        ))}
        {K_TICKS.map((k) => (
          <text key={`k${k}`} className="nox__tick" x={npxK(k)} y={NPX.TICK_Y} textAnchor="middle">
            {pow2(k)}
          </text>
        ))}
        <text className="nox__rowname" x={NPX.X0 + LEFT_W / 2} y={NPX.NAME_Y} textAnchor="middle">
          位置 m
        </text>
        <text className="nox__rowname" x={(npxK(10) + npxK(24)) / 2} y={NPX.NAME_Y} textAnchor="middle">
          上下文长度 T
        </text>
        <g className="nox__key">
          <rect className="nox__swatch nox__layer nox__layer--nope" x={4} y={NPX.LEGEND_Y - 8} width={8} height={8} />
          <text className="nox__name" x={16} y={NPX.LEGEND_Y}>
            不加位置编码
          </text>
          <rect className="nox__swatch nox__layer" x={84} y={NPX.LEGEND_Y - 8} width={8} height={8} />
          <text className="nox__name" x={96} y={NPX.LEGEND_Y}>
            RoPE
          </text>
          <line className="nox__swatch nox__line" x1={226} y1={NPX.LEGEND_Y - 3} x2={238} y2={NPX.LEGEND_Y - 3} />
          <text className="nox__name" x={242} y={NPX.LEGEND_Y}>
            开关的档
          </text>
          <line className="nox__swatch nox__line nox__line--ref" x1={300} y1={NPX.LEGEND_Y - 3} x2={312} y2={NPX.LEGEND_Y - 3} />
          <text className="nox__name" x={316} y={NPX.LEGEND_Y}>
            不调
          </text>
        </g>
      </Board>
      <div className="nox__read">
        <p className="nox__row-read" data-hl="uniform">
          {`位置 ${m}：均匀地分给 ${m + 1}\u00a0个 key，输出 `}
          <b data-v="frac">{rd.frac}</b>
        </p>
        <p className="nox__row-read" data-hl={key}>
          {`${rd.name}：目标的权重在 T = 8192 时 `}
          <b data-v="w13">{rd.w13}</b>
          {'，T = 2^20 时 '}
          <b data-v="w20">{rd.w20}</b>
          {'，T = 2^24 时 '}
          <b data-v="w24">{rd.w24}</b>
          {'；T = 2^20 时 q 乘上 '}
          <b data-v="scale">{rd.scale20}</b>
        </p>
        <p className="nox__row-read" data-hl="layers">
          {`${NP_LAYERS} 层里每 ${NP_INTERVAL} 层的第 ${NP_INTERVAL} 层不加位置编码，共 ${NP_LAYERS / NP_INTERVAL}\u00a0层`}
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：位置 m 和「温度」开关（不调、Llama 4）；导出给单元测试核对 */
export const NP_PARAMS = [
  { key: 'm', label: '位置 m', min: 0, max: NP_M - 1, initial: NP_M_INIT, format: (v: number) => String(v) },
  { key: 't', label: '温度', min: 0, max: NP_TEMPS.length - 1, initial: NP_TEMP_INIT, format: (v: number) => NP_TEMPS[v] },
];

export default function NopeExplorer() {
  return (
    <Explorable label="不加位置编码的层、因果 mask 下的均匀注意力和 Llama 4 的温度：拖动位置 m、切换温度，看 48 层里哪些层不加位置编码、位置 m 这一层的输出和目标的权重随上下文长度怎样变" params={NP_PARAMS}>
      {({ m, t }) => (
        <>
          <NopePlot temp={t} m={m} />
          <p className="nox__note">
            {`顶上是 Llama 4 Scout 的 ${NP_LAYERS} 层（transformers v5.27.1 的默认设置）：每 ${NP_INTERVAL} 层的第 ${NP_INTERVAL} 层不加位置编码、看全部的上文，其余的层用 RoPE、只看自己所在的 8192 个 token 一块。左边按 2305.19466 附录 C.1 的构造精确算出：内容分数都一样、只有位置 0 的 <bos> 的 value 是 1，因果 mask 下位置 m 均匀地看 m + 1 个 key，这一层的输出就是 1/(m + 1)，后面的前馈层能从它读出 m。右边是示意：T 个 key 里一个目标的 logit 比其余的高 ${NP_GAP}，其余的都一样；不调温度时 T 越大目标分到的越少，Llama 4 那一档给最后一个 query 乘上 1 + 0.1·ln(1 + ⌊T/8192⌋)，虚线是不调的那条。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

顶上一行和左边的柱子各垫一块透明的大矩形接指针，右边当前档的曲线垫一条透明的粗线；格子、柱子、曲线、网格线、8192 的虚线和字自己不接指针。点亮顶上一行时不加位置编码的格子换成 `--link-hl` 的填充，点亮柱子时柱子换成 `--link-hl` 的填充、当前位置的框描 2.5px，格子和柱子都不描边（48 个小格、64 根细柱子描了就连成一片）；图例讲的是两种层和两条线，这两组点亮时不变淡，点亮左边的柱子（指着柱子、第一行读数或 `uniform` 那行代码）时才变淡。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/nope.test.tsx`
Expected：`Tests  17 passed (17)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- NopeExplorer（nope-interleaved 的 Explorable；数据和几何在 src/lib/nope.ts） ---------- */
.viz-svg .nox__name, .viz-svg .nox__rowname { font-family: var(--font-sans); font-size: 10px; fill: var(--text); }
.viz-svg .nox__ytick, .viz-svg .nox__tick, .viz-svg .nox__flabel { font-size: 9px; fill: var(--text-2); }
.viz-svg .nox__name, .viz-svg .nox__rowname, .viz-svg .nox__ytick, .viz-svg .nox__tick, .viz-svg .nox__flabel { pointer-events: none; }
.nox__layer { fill: var(--viz-muted); stroke: none; }
.nox__layer--nope { fill: var(--accent); }
.nox__bar { fill: var(--accent); stroke: none; }
.nox__cur { fill: none; stroke: var(--text); stroke-width: 1.5; }
.nox__grid { stroke: var(--border); stroke-width: 1; }
.nox__floor { stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 2 2; }
.nox__line { fill: none; stroke: var(--accent); stroke-width: 1.5; }
.nox__line--ref { stroke: var(--viz-muted); stroke-dasharray: 4 3; }
/* 格子和柱子很小、线很细：顶上一行和柱子各垫一块透明的大矩形，实线垫一条透明的粗线接指针，别的都不接 */
.viz-svg .nox__layer, .viz-svg .nox__bar, .viz-svg .nox__cur, .viz-svg .nox__grid, .viz-svg .nox__floor, .viz-svg .nox__line, .viz-svg .nox__swatch { pointer-events: none; }
.viz-svg .nox__hit, .viz-svg [data-hl-on] .nox__hit { fill: transparent; stroke: none; pointer-events: all; }
.viz-svg .nox__hitline, .viz-svg [data-hl-on] .nox__hitline { fill: none; stroke: transparent; stroke-width: 12px; pointer-events: stroke; }
/* 全站的规则给点亮的组里每个矩形描 2.5px 的 --link-hl：48 层的小格和 64 根柱子描了就连成一片，所以它们不描边 */
.viz-svg [data-hl-on] .nox__layer, .viz-svg [data-hl-on] .nox__bar { stroke: none; }
.viz-svg [data-hl-on] .nox__layer--nope { fill: var(--link-hl); }
.viz-svg [data-hl-on] .nox__bar { fill: var(--link-hl); }
.viz-svg [data-hl-on] .nox__cur { stroke: var(--link-hl); stroke-width: 2.5px; }
.viz-svg [data-hl-on] .nox__line { stroke: var(--link-hl); stroke-width: 2.5px; }
/* 图例讲的是顶上一行的两种层和右边的两条线：这两组点亮时图例不变淡，点亮左边的柱子时才变淡 */
html[data-hl-active]:not(:has(.nox__layers[data-hl-on], .nox__curves[data-hl-on])) .viz-svg .nox__key { opacity: 0.25; }
.nox__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.nox__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.nox__read b { color: var(--accent); white-space: nowrap; }
.nox__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.nox__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/nope.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/13b-logs/bak/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 53 条改 `src/lib/nope.ts`，第 54 到 83 条改 `src/components/viz/NopeExplorer.tsx`：

1. `return (layer + 1) % NP_INTERVAL === 0;` 改成 `return layer % NP_INTERVAL === 0;`（从第 0 层数起，不加位置编码的成了第 0、4、…、44 层）：`1 failed`
2. `return (layer + 1) % NP_INTERVAL === 0;` 改成 `return (layer + 1) % NP_INTERVAL !== 0;`（反过来，36 层不加位置编码）：`1 failed`
3. `export const NP_INTERVAL = 4;` 改成 `export const NP_INTERVAL = 3;`（每 3 层一个）：`4 failed`
4. `export const NP_LAYERS = 48;` 改成 `export const NP_LAYERS = 40;`：`10 failed`
5. `layer >= 0 && layer < NP_LAYERS` 改成 `layer >= 0 && layer <= NP_LAYERS`（层号的上界放宽一格）：`2 failed`
6. `layer >= 0 && layer < NP_LAYERS` 改成 `layer >= 1 && layer < NP_LAYERS`（层号的下界收紧一格）：`9 failed`
7. `layer >= 0 && layer < NP_LAYERS` 改成 `layer >= -1 && layer < NP_LAYERS`（层号的下界放宽一格）：`2 failed`
8. `Number.isInteger(layer) && layer` 改成 `layer`（层号可以是小数）：`2 failed`
9. `return 1 / (m + 1);` 改成 `return 1 / m;`（位置从 1 数起，<bos> 不算）：`8 failed`
10. `return 1 / (m + 1);` 改成 `return 1 / (m + 2);`：`2 failed`
11. `Number.isInteger(m) && m >= 0)) throw` 改成 `Number.isInteger(m) && m >= 1)) throw`（均匀输出的下界收紧一格）：`8 failed`
12. `Number.isInteger(m) && m >= 0)) throw` 改成 `Number.isInteger(m) && m >= -1)) throw`（均匀输出的下界放宽一格）：`1 failed`
13. `Math.log(1 + Math.floor((p + 1) / NP_FLOOR))` 改成 `Math.log(1 + Math.floor(p / NP_FLOOR))`（位置差一，第一级跳到 8192）：`5 failed`
14. `Math.log(1 + Math.floor((p + 1) / NP_FLOOR))` 改成 `Math.log(1 + (p + 1) / NP_FLOOR)`（不取整，温度连续地长）：`3 failed`
15. `return 1 + NP_ATTN_SCALE * Math.log(` 改成 `return 1 + Math.log(NP_ATTN_SCALE + `（0.1 乘错了地方）：`5 failed`
16. `export const NP_FLOOR = 8192;` 改成 `export const NP_FLOOR = 8000;`：`6 failed`
17. `export const NP_ATTN_SCALE = 0.1;` 改成 `export const NP_ATTN_SCALE = 0.2;`：`6 failed`
18. `Number.isInteger(p) && p >= 0` 改成 `Number.isInteger(p) && p >= 1`（温度的下界收紧一格）：`1 failed`
19. `Number.isInteger(p) && p >= 0` 改成 `Number.isInteger(p) && p >= -1`（温度的下界放宽一格）：`1 failed`
20. `return 1 / (1 + (T - 1) * Math.exp(-scale * gap));` 改成 `return 1 / (1 + T * Math.exp(-scale * gap));`（目标自己也算进其余的 key）：`3 failed`
21. `return 1 / (1 + (T - 1) * Math.exp(-scale * gap));` 改成 `return 1 / (1 + (T - 1) * Math.exp(-gap));`（温度没有乘进去）：`5 failed`
22. `return 1 / (1 + (T - 1) * Math.exp(-scale * gap));` 改成 `return 1 / (1 + (T - 1) * Math.exp(-gap / scale));`（温度除到了 logit 上，放反了）：`5 failed`
23. `return 1 / (1 + (T - 1) * Math.exp(-scale * gap));` 改成 `return 1 / (1 + (T - 1) * Math.exp(scale * gap));`（差的符号反了）：`5 failed`
24. `Number.isInteger(T) && T >= 1` 改成 `Number.isInteger(T) && T >= 0`（key 数的下界放宽一格）：`1 failed`
25. `Number.isInteger(T) && T >= 1` 改成 `Number.isInteger(T) && T >= 2`（key 数的下界收紧一格）：`1 failed`
26. `Number.isFinite(scale) && scale > 0` 改成 `Number.isFinite(scale) && scale >= 0`（温度可以是 0）：`1 failed`
27. `Number.isFinite(gap) && Number.isFinite(scale)` 改成 `Number.isFinite(scale)`（gap 可以是 NaN）：`1 failed`
28. `temp === 0 || temp === 1` 改成 `temp === 0 || temp >= 1`（开关可以是 2）：`2 failed`
29. `temp ? npLlama4Scale(T - 1) : 1` 改成 `temp ? 1 : npLlama4Scale(T - 1)`（两档对调）：`4 failed`
30. `temp ? npLlama4Scale(T - 1) : 1` 改成 `temp ? npLlama4Scale(T - 2) : 1`（按倒数第二个 query 的位置算）：`4 failed`
31. `temp ? npLlama4Scale(T - 1) : 1` 改成 `temp ? npLlama4Scale(NP_FLOOR - 1) : 1`（温度按固定的位置 8191 算，拿一个固定的长度代替当前的 T）：`4 failed`
32. `Array.from({ length: 15 }, (_, i) => 10 + i)` 改成 `Array.from({ length: 14 }, (_, i) => 10 + i)`（横轴少了 2^24）：`12 failed`
33. `export const NP_GAP = 9;` 改成 `export const NP_GAP = 8;`：`6 failed`
34. `w13: at(13).toFixed(3),` 改成 `w13: at(12).toFixed(3),`（第一个读数取了 4096）：`2 failed`
35. `w20: at(20).toFixed(3),` 改成 `w20: at(20).toFixed(2),`：`2 failed`
36. `scale20: (temp ? npLlama4Scale(2 ** 20 - 1) : 1).toFixed(3),` 改成 `scale20: npLlama4Scale(2 ** 20 - 1).toFixed(3),`（不调时也写 1.486）：`2 failed`
37. `1/${m + 1}` 改成 `1/${m}`（分数写成 1/m）：`2 failed`
38. `name: NP_TEMPS[temp],` 改成 `name: NP_TEMPS[1 - temp],`：`2 failed`
39. `key: NP_KEYS[temp],` 改成 `key: NP_KEYS[0],`：`1 failed`
40. `m >= 0 && m < NP_M` 改成 `m >= 0 && m <= NP_M`（位置的上界放宽一格）：`2 failed`
41. `m >= 0 && m < NP_M` 改成 `m >= 1 && m < NP_M`（位置的下界收紧一格）：`9 failed`
42. `export const NP_M_INIT = 8;` 改成 `export const NP_M_INIT = 9;`：`3 failed`
43. `export const NP_TEMPS: readonly string[] = ['不调', 'Llama 4'];` 改成 `export const NP_TEMPS: readonly string[] = ['Llama 4', '不调'];`：`5 failed`
44. `return Number((NPX.SX0 + layer * NPX.SW).toFixed(2));` 改成 `return Number((NPX.SX0 + (layer + 1) * NPX.SW).toFixed(2));`：`2 failed`
45. `NPX.X0 + m * NPX.BW + (NPX.BW - NPX.BAR) / 2` 改成 `NPX.X0 + m * NPX.BW`（柱子不在格子里居中）：`3 failed`
46. `NPX.Y0 + NPX.YH * (1 - v)` 改成 `NPX.Y0 + NPX.YH * v`（纵轴上下颠倒）：`4 failed`
47. `v >= 0 && v <= 1` 改成 `v >= 0 && v < 1`（纵轴的上界收紧）：`8 failed`
48. `v >= 0 && v <= 1` 改成 `v >= 0 && v <= 1.05`（纵轴的上界放宽）：`1 failed`
49. `return NPX.RX0 + (k - NP_KS[0]) * NPX.RDX;` 改成 `return NPX.RX0 + (k - 9) * NPX.RDX;`：`4 failed`
50. `k >= NP_KS[0] && k` 改成 `k > NP_KS[0] && k`（横轴的下界收紧一格）：`1 failed`
51. `k <= NP_KS[NP_KS.length - 1]` 改成 `k < NP_KS[NP_KS.length - 1]`（横轴的上界收紧一格）：`1 failed`
52. `TICK_Y: 176,` 改成 `TICK_Y: 168,`（刻度压到柱子底下）：`2 failed`
53. `LEGEND_Y: 208,` 改成 `LEGEND_Y: 212,`（图例出了下边）：`2 failed`
54. `className={npIsNope(l) ? 'nox__layer nox__layer--nope' : 'nox__layer'}` 改成 `className={npIsNope(l) ? 'nox__layer' : 'nox__layer nox__layer--nope'}`（主色和灰色对调）：`1 failed`
55. `width={NPX.SW - 1} height={NPX.SH} />` 改成 `width={NPX.SW} height={NPX.SH} />`（层与层之间没有缝）：`1 failed`
56. `{[1, 4, 48].map((l) => (` 改成 `{[1, 4, 47].map((l) => (`：`1 failed`
57. `y={NPX.SY + NPX.SH + 10}` 改成 `y={NPX.SY + NPX.SH + 12}`：`1 failed`
58. `x={npxBar(i)} y={npxY(npUniform(i))}` 改成 `x={npxBar(i)} y={npxY(npUniform(i + 1))}`（柱子错一位）：`1 failed`
59. `x={Number((npxBar(m) - 0.7).toFixed(2))}` 改成 `x={Number((npxBar(m + 1) - 0.7).toFixed(2))}`（框错一根柱子）：`2 failed`
60. 删掉 `<rect className="nox__hit" x={NPX.X0} y={NPX.Y0} width={LEFT_W} height={NPX.YH} />`（柱子下面没有透明的矩形）：`2 failed`
61. `<line className="nox__floor" x1={npxK(13)}` 改成 `<line className="nox__floor" x1={npxK(12)}`（竖的虚线标在 4096）：`1 failed`
62. `<polyline className="nox__line nox__line--ref" points={PLAIN} />` 改成 `<polyline className="nox__line nox__line--ref" points={cur} />`（虚线跟着开关走）：`1 failed`
63. `<polyline className="nox__hitline" points={cur} />` 改成 `<polyline className="nox__hitline" points={PLAIN} />`（命中的粗线在虚线下面）：`1 failed`
64. `<g className="nox__curves" data-hl={key}>` 改成 `<g className="nox__curves" data-hl="plain">`（曲线总是挂不调的 key）：`2 failed`
65. `<p className="nox__row-read" data-hl={key}>` 改成 `<p className="nox__row-read" data-hl="llama4">`（第二行读数总是挂 Llama 4 的 key）：`2 failed`
66. `<p className="nox__row-read" data-hl="layers">` 改成 `<p className="nox__row-read">`（第三行读数没有 key）：`2 failed`
67. `<g className="nox__bars" data-hl="uniform">` 改成 `<g className="nox__bars">`：`2 failed`
68. `<g className="nox__layers" data-hl="layers">` 改成 `<g className="nox__layers" data-hl="uniform">`：`2 failed`
69. `<p className="nox__row-read" data-hl="uniform">` 改成 `<p className="nox__row-read" data-hl="layers">`：`2 failed`
70. `const K_TICKS = [10, 13, 16, 20, 24];` 改成 `const K_TICKS = [10, 14, 16, 20, 24];`：`1 failed`
71. `const M_TICKS = [0, 31, 63];` 改成 `const M_TICKS = [0, 32, 63];`：`1 failed`
72. `2${String(k).replace(/\d/g, (c) => SUP[c])}` 改成 `2^${k}`（刻度写成 2^10）：`1 failed`
73. `<b data-v="w24">{rd.w24}</b>` 改成 `<b data-v="w24">{rd.w20}</b>`：`1 failed`
74. `<b data-v="scale">{rd.scale20}</b>` 改成 `<b data-v="scale">{rd.w20}</b>`：`1 failed`
75. `共 ${NP_LAYERS / NP_INTERVAL}` 改成 `共 ${NP_INTERVAL}`：`1 failed`
76. `T = 2^20 时 ${rd.w20}` 改成 `T = 2^20 时 ${rd.w24}`（图的 aria-label 写错读数）：`1 failed`
77. `<line className="nox__swatch nox__line nox__line--ref" x1={300}` 改成 `<line className="nox__swatch nox__line" x1={300}`（图例的虚线画成实线）：`1 failed`
78. `<rect className="nox__swatch nox__layer nox__layer--nope" x={4}` 改成 `<rect className="nox__swatch nox__layer" x={4}`（图例的主色块成了灰色）：`1 failed`
79. `右边是示意：` 改成 `右边：`（说明里不说右边是示意）：`1 failed`
80. `左边按 2305.19466 附录 C.1 的构造精确算出` 改成 `左边按 2305.19466 的构造算出`：`1 failed`
81. `format: (v: number) => NP_TEMPS[v] },` 改成 `format: (v: number) => NP_KEYS[v] },`（开关显示成 key）：`2 failed`
82. `min: 0, max: NP_M - 1,` 改成 `min: 0, max: NP_M,`：`1 failed`
83. `label: '位置 m', min` 改成 `label: '位置', min`：`2 failed`

lib 的几条先是 brief 点名的错：均匀的输出写成 $1/m$（第 9 条），温度放反、除到 logit 上（第 22 条），温度按固定的位置 8191 算、拿一个固定的长度代替当前的 $T$（第 31 条）。mask 的对角线在 TypeScript 里没有对应的写法（`npUniform` 直接写 $1/(m + 1)$），由 Task 6 的 pytest 抓（`uniform_output` 真的按因果 mask 算 softmax）。其余是别的常见错（不加位置编码的层从第 0 层数起或反过来、间隔写错、Llama 4 的温度在位置上差一、不取整、0.1 乘错地方、两档对调、目标自己也算进其余的 key）和读数、几何，守卫的每一侧都放宽或收紧一格。组件的几条是格子的颜色和缝、层号、柱子和框、透明的矩形、8192 的虚线、两条曲线和命中的粗线、读数的 key 和写法、图的 aria-label、图例、说明里的句子，第 81 到 83 条是 `NP_PARAMS` 的写法、范围和名字。

- [ ] **Step 8: README**

`README.md`，图组件清单里 `ZeroShards` 那一条前面（13a 在它前面加了 `RopeBaseExplorer`），插一条 `NopeExplorer`，排在 position-encoding 的图的最后：

原文：

```yaml
  - `ZeroShards`（zero-fsdp 的 Compare 面板，静态）：
```

改成：

```yaml
  - `NopeExplorer`（nope-interleaved 的 Explorable，`client:visible`）：顶上一行是 Llama 4 Scout 的 48 层（`transformers` v5.27.1 的默认），每 4 层的第 4 层不加位置编码（主色，第 3、7、…、47 层，从 0 数），其余的用 RoPE（灰色）；左边是 64 个位置在 2305.19466 附录 C.1 的构造下这一层的输出 1/(m + 1)（所有 key 的内容一样、只有位置 0 的 `<bos>` 的 value 是 1，精确），框出位置 m；右边是一个目标 key 的 logit 比其余的高 9 时它分到的权重随上下文长度 T = 2^10 到 2^24 的曲线（示意），虚线是不调温度，实线是开关的档，Llama 4 那一档按最后一个 query 的位置 p = T − 1 给 logits 乘上 1 + 0.1·ln(1 + ⌊(p + 1)/8192⌋)，竖的虚线标出 8192。两个滑块是「位置 m」（0 到 63，初值 8）和「温度」（不调、Llama 4，初值不调）。三行读数：位置 m 的输出、T = 8192、2^20、2^24 时目标的权重和 T = 2^20 时 q 乘的数、48 层里不加位置编码的层数（静态）。数据和几何在 `src/lib/nope.ts`（`npIsNope`、`npUniform`、`npLlama4Scale`、`npTarget`、`npCurve`、`npReadouts`）。滑块的参数导出成 `NP_PARAMS` 给单元测试核对。联动 key：`layers`（顶上一行和第三行读数）、`uniform`（柱子和第一行读数）、`plain` / `llama4`（按开关的档：曲线和第二行读数）。
  - `ZeroShards`（zero-fsdp 的 Compare 面板，静态）：
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  142 passed (142)`、`Tests  1355 passed (1355)`（多了 `nope.test.tsx` 的 17 个）；pytest `1182 passed`（和 Task 4 一样）；`126 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1182 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1728 passed`、`12 skipped`（和 Task 4 一样，本任务没有页面）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -c "nox__" src/styles/viz.css`
Expected：`25`（新加的一节里写了 `nox__` 的行；开始前是 0）。

- [ ] **Step 10: 图的源文件里的措辞和缩写**

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/lib/nope.ts src/components/viz/NopeExplorer.tsx tests/unit/nope.test.tsx`
Expected：没有输出。

Run: `python3 -I .superpowers/sdd/13b-logs/figabbr.py src/components/viz/NopeExplorer.tsx src/lib/nope.ts`
Expected：`NopeExplorer.tsx []` 和 `nope.ts []`（图里的全大写词只有登记过的 `RoPE`）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/nope.ts src/components/viz/NopeExplorer.tsx tests/unit/nope.test.tsx src/styles/viz.css README.md
git commit -m "feat: NopeExplorer, nope-interleaved's Explorable: a strip of Llama 4 Scout's 48 layers as transformers v5.27.1 sets them by default, every 4th (layers 3, 7, ..., 47 from 0) without positions in the accent colour and the other 36 with RoPE in the muted one; the output 1/(m + 1) of positions 0 to 63 under 2305.19466 appendix C.1's construction (equal keys, only the bos value is 1, exact) as 64 bars with position m framed; and the weight of one target key whose logit is 9 above the rest over the context length T = 2^10 to 2^24 (captioned 示意), dashed without a temperature and solid for the switch's state, Llama 4 multiplying the last query at p = T - 1 by 1 + 0.1 ln(1 + floor((p + 1)/8192)) with a dashed line at 8192; a 「位置 m」 slider (0 to 63, 8 first) and a 「温度」 switch (不调, Llama 4; 不调 first); readouts of position m's output, the target's weight at 8192, 2^20 and 2^24 with the query's factor at 2^20 (0.497, 0.008, 0.000 and 1.000 without, 0.649, 0.380, 0.316 and 1.486 with Llama 4), and the 12 of 48 layers; data and geometry in src/lib/nope.ts with guards on both sides, NP_PARAMS exported, the keys layers, uniform, plain and llama4, transparent hit rectangles under the strip and the bars and a transparent wide line under the curve, the layers and bars never stroked when lit and the legend dimmed only while the bars are lit, a unit test pinning every layer cell, bar, tick, line, legend entry, readout and slider label (83 mutations killed), the nox__ CSS section and README's figure list (Vitest 142 files / 1355 tests, pytest 1182, 126 pages)"
```

---

### Task 6: nope-interleaved 知识点（Explorable 在 Task 5），五页列成相关、三页指过来，模块收尾

**推荐模型：** standard（解法、测试、页面、spec 照抄；四页的 `related`、三页正文各一句、四个 spec 五处、README 两处各按原文替换）

**Files:**
- Create: `solutions/position-encoding/nope_interleaved.py`、`solutions/position-encoding/test_nope_interleaved.py`、`src/content/topics/position-encoding/nope-interleaved.mdx`、`tests/e2e/nope-interleaved.spec.ts`
- Modify: `src/content/topics/position-encoding/absolute-position.mdx`（`related` 和 `abspos-why` 的一句）、`src/content/topics/position-encoding/relative-position-bias.mdx`（`related`）、`src/content/topics/position-encoding/rope-base-length.mdx`（`related`）、`src/content/topics/position-encoding/partial-rope.mdx`（`related`）、`src/content/topics/position-encoding/rope.mdx`（`rope-relative` 的一句）、`src/content/topics/architectures/hybrid-architectures.mdx`（「**位置信息。**」那一条的一句，`related` 不改）、`tests/e2e/partial-rope.spec.ts`、`tests/e2e/rope-base-length.spec.ts`、`tests/e2e/absolute-position.spec.ts`（`related` 的断言）、`tests/e2e/relative-position-bias.spec.ts`（`related` 的断言；模块的顺序和首页卡片改由本页的 spec 查）、`README.md`（联动 key、解法清单）

**Interfaces:**
- Consumes：Task 5 的 `NopeExplorer`（默认导出，`client:visible`；滑块名「位置 m」「温度」；联动 key `layers`、`uniform`、`plain`、`llama4`；类名和读数的 `b[data-v]` 见 Task 5 的 Produces）和 `src/lib/nope.ts` 的 `npCurve`、`npReadouts`（本任务的 `figure_curve`、`figure_readouts` 和它们逐个对上）；Task 2、Task 4 写的 absolute-position、relative-position-bias 的 `related`、`abspos-why` 的一句和两页 spec 的断言；13a 写的 rope-base-length、partial-rope 的 `related` 和它们 spec 的断言；rope 的 `rope-relative`、hybrid-architectures 的「**位置信息。**」、README 里 zero-fsdp 的 key 和 `distributed/zero_fsdp.py` 那一条（见「依赖已有页面的原文」）。
- Produces：
  - `solutions/position-encoding/nope_interleaved.py`（NumPy，可选，没有对应的手撕题）：region 里的 `nope_layers(n_layers, interval)`、`uniform_output(T)`、`llama4_scale(positions, floor_scale=FLOOR, attn_scale=ATTN_SCALE)`、`ssmax(z, s)`、`swan_scale(p, a=362.0)`、`target_weight(T, gap, scale=1.0)`；region 外的常数 `LAYERS`、`INTERVAL`、`M`、`GAP`、`FLOOR`、`ATTN_SCALE`、`KS`、`TEMPS`、`KEYS`，`_check_positions(p)`、`figure_curve(temp)`、`figure_readouts(temp, m)`。代码里挂的 key：`layers`、`uniform`、`llama4`、`plain`，各一行。
  - 页面 `position-encoding/nope-interleaved`：标题「NoPE 与交错 NoPE（iRoPE）：不加位置编码的层」，`order: 7`，6 道题 `nope-why`（概念）、`nope-extrap`（概念）、`nope-llama4-calc`（计算）、`nope-compare`（对比）、`nope-scale`（计算）、`nope-when`（开放），没有手撕题；正文有「手撕」一节（可选的代码），模块页的卡片照样写「含手撕」；`related: [absolute-position, relative-position-bias, rope-base-length, partial-rope]`。
  - absolute-position、relative-position-bias、rope-base-length、partial-rope 的 `related` 末尾各加 nope-interleaved（分别是 3、3、3、3 个）；absolute-position 的 `abspos-why`、rope 的 `rope-relative`、hybrid-architectures 的「**位置信息。**」各在末尾加一句指向本页。relative-position-bias 的 spec 只查它排第二，模块的顺序（7 个知识点）和首页「位置编码」卡片（`7 个知识点 · 40 题`）由本页的 spec 查。README 的联动 key 清单在 zero-fsdp 的 key 前面多了本页的一段、解法清单在 `distributed/zero_fsdp.py` 前面多了 `position-encoding/nope_interleaved.py` 一条。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/position-encoding/test_nope_interleaved.py`：

```python
import math

import numpy as np
import pytest

from nope_interleaved import (
    figure_curve,
    figure_readouts,
    llama4_scale,
    nope_layers,
    ssmax,
    swan_scale,
    target_weight,
    uniform_output,
)

# 图右边的两条曲线（T = 2^10 到 2^24），和 tests/unit/nope.test.tsx 的 PLAIN、LLAMA4 一样，都是四舍五入到 6 位的
PLAIN = [0.887904, 0.798327, 0.664292, 0.497302, 0.330926, 0.198264, 0.110039, 0.058223, 0.029984, 0.01522, 0.007668, 0.003849, 0.001928, 0.000965, 0.000483]
LLAMA4 = [0.887904, 0.798327, 0.664292, 0.648634, 0.570711, 0.512826, 0.471821, 0.441864, 0.418292, 0.39823, 0.380103, 0.363103, 0.346833, 0.331107, 0.315844]
# atol 1e-15：NumPy 和 math 的对数、exp 不保证逐位一样（看平台和 SIMD），差在末位；1/(m + 1) 那里除了 <bos> 一项都是 0，求和的次序不影响结果
ATOL = 1e-15


def test_nope_layers_are_every_fourth_layer_counting_from_one_and_twelve_of_forty_eight():
    mask = nope_layers(48, 4)
    assert mask.shape == (48,) and mask.dtype == bool
    assert np.flatnonzero(mask).tolist() == list(range(3, 48, 4))
    assert int(mask.sum()) == 12
    # 第 0 层（最底下那层）用 RoPE，每组 4 层的最后一层不加
    assert not mask[0] and mask[3] and not mask[4]
    assert np.flatnonzero(nope_layers(24, 4)).tolist() == [3, 7, 11, 15, 19, 23]
    assert nope_layers(5, 1).all()
    assert not nope_layers(3, 4).any()
    # 守卫的两侧：1 层、间隔 1 能过（上面），0、−1 和小数报错
    for n, k in ((0, 4), (-1, 4), (2.5, 4), (48, 0), (48, -1), (48, 1.5)):
        with pytest.raises(ValueError, match=f'need two positive integers, got {n} and {k}'):
            nope_layers(n, k)
    assert nope_layers(1, 1).tolist() == [True]


def test_uniform_attention_under_the_causal_mask_writes_one_over_m_plus_one_and_the_position_can_be_read_back():
    out = uniform_output(64)
    assert out.shape == (64,)
    np.testing.assert_allclose(out, [1 / (m + 1) for m in range(64)], rtol=0, atol=ATOL)
    # 位置 0 只看自己（<bos>），输出是 1；位置 1 看 2 个 key，输出 1/2
    assert out[0] == 1.0 and out[1] == 0.5
    # 越往后越小、两两不同：前馈层从 1/(m + 1) 能读回 m
    assert np.all(np.diff(out) < 0)
    assert np.rint(1 / out - 1).astype(int).tolist() == list(range(64))
    assert uniform_output(1).tolist() == [1.0]
    for bad in (0, -1, 2.5):
        with pytest.raises(ValueError, match=f'T must be a positive integer, got {bad}'):
            uniform_output(bad)


def test_llama4_scale_is_one_below_8192_then_steps_by_a_tenth_of_ln_every_8192_positions():
    p = np.arange(0, 8191)
    assert llama4_scale(p).tolist() == [1.0] * 8191
    # p + 1 = 8192 是第一级：1 + 0.1·ln 2
    assert abs(llama4_scale(8191) - (1 + 0.1 * math.log(2))) < ATOL
    # 每一级里是常数，到 p + 1 = 16384 才跳到 1 + 0.1·ln 3
    block = llama4_scale(np.arange(8191, 16383))
    assert np.ptp(block) < ATOL
    assert abs(llama4_scale(16383) - (1 + 0.1 * math.log(3))) < ATOL
    for q in (131071, 262143, 2 ** 20 - 1, 10485759):
        assert abs(llama4_scale(q) - (1 + 0.1 * math.log(1 + (q + 1) // 8192))) < ATOL
    assert f'{float(llama4_scale(2 ** 20 - 1)):.3f}' == '1.486'
    assert f'{float(llama4_scale(10485759)):.3f}' == '1.716'
    # 两个常数换了，跳的地方和幅度跟着变
    assert abs(llama4_scale(1023, floor_scale=1024) - (1 + 0.1 * math.log(2))) < ATOL
    assert abs(llama4_scale(8191, attn_scale=0.2) - (1 + 0.2 * math.log(2))) < ATOL
    for bad in (-1, [0, -3], 2.5):
        with pytest.raises(ValueError, match='positions must be non-negative integers'):
            llama4_scale(bad)


def test_ssmax_multiplies_the_logits_by_s_ln_t_where_t_is_the_number_of_keys_in_the_row():
    rng = np.random.default_rng(0)
    for T in (2, 7, 100):
        z = rng.normal(size=(3, T))
        y = 0.4 * math.log(T) * z
        e = np.exp(y - y.max(axis=-1, keepdims=True))
        np.testing.assert_allclose(ssmax(z, 0.4), e / e.sum(axis=-1, keepdims=True), rtol=0, atol=ATOL)
    # s = 1/ln T 时就是普通的 softmax
    z = rng.normal(size=50)
    e = np.exp(z - z.max())
    np.testing.assert_allclose(ssmax(z, 1 / math.log(50)), e / e.sum(), rtol=0, atol=ATOL)
    # 目标比其余的高 g、s·g = 1 时，目标的权重是 1/(2 − 1/T)：T 再大也不会被摊到 0
    for T in (10, 1000, 100000):
        z = np.zeros(T)
        z[0] = 2.0
        assert abs(ssmax(z, 0.5)[0] - 1 / (2 - 1 / T)) < 1e-12


def test_swan_scale_is_log_base_362_of_362_plus_p_and_never_below_one():
    assert abs(swan_scale(0) - 1.0) < ATOL
    assert abs(swan_scale(1024) - math.log(362 + 1024, 362)) < ATOL
    assert f'{float(swan_scale(1024)):.3f}' == '1.228'
    assert f'{float(swan_scale(32768)):.3f}' == '1.767'
    s = swan_scale(np.arange(0, 40000, 100))
    assert abs(s[0] - 1.0) < ATOL and np.all(np.diff(s) > 0)
    assert abs(swan_scale(100, a=10.0) - math.log10(110)) < ATOL
    for bad in (-1, 3.5):
        with pytest.raises(ValueError, match='positions must be non-negative integers'):
            swan_scale(bad)


def test_target_weight_equals_the_softmax_of_one_high_logit_among_equal_ones():
    for T, gap, scale in ((1, 9.0, 1.0), (5, 2.0, 1.0), (100, 9.0, 1.3), (4096, 9.0, 1.0)):
        z = np.zeros(T)
        z[0] = gap
        y = scale * z
        e = np.exp(y - y.max())
        assert abs(target_weight(T, gap, scale) - (e / e.sum())[0]) < 1e-12
    assert target_weight(1, 9.0) == 1.0
    w = target_weight(np.array([2 ** k for k in range(10, 25)]), 9.0)
    assert np.all(np.diff(w) < 0)
    # logit 乘上大于 1 的数，目标分到的变多
    assert target_weight(2 ** 20, 9.0, 1.5) > target_weight(2 ** 20, 9.0)
    for bad in (0, -2, 2.5):
        with pytest.raises(ValueError, match='the number of keys must be positive integers'):
            target_weight(bad, 9.0)


def test_figure_curves_and_readouts_equal_the_typescript_ones():
    # atol 5e-7：PLAIN、LLAMA4 是四舍五入到 6 位的
    np.testing.assert_allclose(figure_curve(0), PLAIN, rtol=0, atol=5e-7)
    np.testing.assert_allclose(figure_curve(1), LLAMA4, rtol=0, atol=5e-7)
    # T ≤ 4096 时 p + 1 < 8192，两条曲线一样；T = 8192 起 Llama 4 那条高
    assert figure_curve(1)[:3].tolist() == figure_curve(0)[:3].tolist()
    assert np.all(figure_curve(1)[3:] > figure_curve(0)[3:])
    assert figure_readouts(0, 8) == {
        'name': '不调', 'key': 'plain', 'm': 8, 'frac': '1/9', 'w13': '0.497', 'w20': '0.008', 'w24': '0.000', 'scale20': '1.000',
    }
    assert figure_readouts(1, 63) == {
        'name': 'Llama 4', 'key': 'llama4', 'm': 63, 'frac': '1/64', 'w13': '0.649', 'w20': '0.380', 'w24': '0.316', 'scale20': '1.486',
    }
    assert figure_readouts(0, 0)['frac'] == '1/1'
    for t in (-1, 2, 0.5):
        with pytest.raises(ValueError, match=f'the temperature switch is 0 or 1, got {t}'):
            figure_readouts(t, 8)
    for m in (-1, 64, 2.5):
        with pytest.raises(ValueError, match=f'position {m} out of range'):
            figure_readouts(0, m)
```

- [ ] **Step 2: 跑 pytest，确认失败**

Run: `npm run test:py -- solutions/position-encoding/test_nope_interleaved.py`
Expected：收集时报 `ModuleNotFoundError: No module named 'nope_interleaved'`（`1 error`）。

- [ ] **Step 3: 解法**

新建 `solutions/position-encoding/nope_interleaved.py`：

```python
"""不加位置编码的层（nope-interleaved 的代码，没有对应的手撕题）：Llama 4 的层怎样交错、因果 mask 下均匀注意力给出的位置信号、Llama 4 的温度、SSMax 和 SWAN-GPT 的放大、目标 key 被摊薄的权重（NumPy）。

图的 TypeScript 孪生是 src/lib/nope.ts，figure_readouts 和它的 npReadouts 逐个对上。
"""
import math

import numpy as np

LAYERS, INTERVAL, M, GAP = 48, 4, 64, 9.0  # 图的设定：Llama 4 Scout 的 48 层、每 4 层一层不加位置编码、64 个位置、目标的 logit 高 9
FLOOR, ATTN_SCALE = 8192, 0.1  # Llama 4 的温度
KS = tuple(range(10, 25))  # 右边的横轴 T = 2^10 到 2^24
TEMPS = ('不调', 'Llama 4')
KEYS = ('plain', 'llama4')


def _check_positions(p):
    p = np.asarray(p)
    if not np.issubdtype(p.dtype, np.integer) or (p.size and p.min() < 0):
        raise ValueError('positions must be non-negative integers')
    return p


# @region:main
def nope_layers(n_layers, interval):
    # @step:1 第 layer 层（从 0 数）在 (layer + 1) 是 interval 的倍数时不加位置编码，其余的层用 RoPE
    ok = all(isinstance(v, int) and v >= 1 for v in (n_layers, interval))
    if not ok:
        raise ValueError(f'need two positive integers, got {n_layers} and {interval}')
    return (np.arange(n_layers) + 1) % interval == 0  # @hl:layers


def uniform_output(T):
    # @step:2 内容分数都一样，只有位置 0 的 <bos> 的 value 是 1，因果 mask 下位置 m 均匀地看 m + 1 个 key
    if not (isinstance(T, int) and T >= 1):
        raise ValueError(f'T must be a positive integer, got {T}')
    i = np.arange(T)[:, None]
    j = np.arange(T)[None, :]
    # ⚠️ 对角线也要看：位置 m 看的是 0 到 m，一共 m + 1 个，不是 m 个
    scores = np.where(j <= i, 0.0, -np.inf)
    w = np.exp(scores - scores.max(axis=1, keepdims=True))
    w = w / w.sum(axis=1, keepdims=True)
    v = np.zeros(T)
    v[0] = 1.0
    return w @ v  # @hl:uniform


def llama4_scale(positions, floor_scale=FLOOR, attn_scale=ATTN_SCALE):
    # @step:3 Llama 4 给不加位置编码的层里位置 p 的 query 乘上 1 + 0.1·ln(1 + ⌊(p + 1)/8192⌋)，每 8192 个位置跳一级
    p = _check_positions(positions)
    return 1.0 + attn_scale * np.log1p(np.floor((p + 1) / floor_scale))  # @hl:llama4


def ssmax(z, s):
    # @step:4 SSMax 把 softmax 的底换成 T^s，相当于 logit 乘上 s·ln T，T 是这一行实际的 key 数
    z = np.asarray(z, dtype=float)
    T = z.shape[-1]
    y = s * math.log(T) * z
    e = np.exp(y - y.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def swan_scale(p, a=362.0):
    # @step:5 SWAN-GPT 拟合出的放大 log_a(a + p)，p 是位置，p = 0 时是 1，不会小于 1
    p = _check_positions(p)
    return np.log(a + p) / math.log(a)


def target_weight(T, gap, scale=1.0):
    # @step:6 T 个 key 里一个目标的 logit 比其余 T − 1 个高 gap，logit 乘上 scale 以后它分到的权重
    T = np.asarray(T)
    if not np.issubdtype(T.dtype, np.integer) or (T.size and T.min() < 1):
        raise ValueError('the number of keys must be positive integers')
    return 1.0 / (1.0 + (T - 1) * np.exp(-scale * gap))  # @hl:plain
# @endregion


def figure_curve(temp):
    """右边的曲线：T = 2^10 到 2^24 时目标的权重；Llama 4 那一档按最后一个 query 的位置 p = T − 1 乘上温度。"""
    if temp not in (0, 1):
        raise ValueError(f'the temperature switch is 0 or 1, got {temp}')
    T = np.array([2 ** k for k in KS])
    scale = llama4_scale(T - 1) if temp else 1.0
    return target_weight(T, GAP, scale)


def figure_readouts(temp, m):
    """NopeExplorer 的读数：和 src/lib/nope.ts 的 npReadouts 一样。"""
    c = figure_curve(temp)
    if not (isinstance(m, int) and 0 <= m < M):
        raise ValueError(f'position {m} out of range')
    at = lambda k: c[KS.index(k)]
    return {
        'name': TEMPS[temp],
        'key': KEYS[temp],
        'm': m,
        'frac': f'1/{m + 1}',
        'w13': f'{at(13):.3f}',
        'w20': f'{at(20):.3f}',
        'w24': f'{at(24):.3f}',
        'scale20': f'{float(llama4_scale(2 ** 20 - 1)) if temp else 1.0:.3f}',
    }
```

`nope_layers` 和 `llama4_scale` 照 `transformers` v5.27.1 的 Llama 4（`no_rope_layer_interval`、`floor_scale`、`attn_scale` 三个默认值；温度只乘在不加位置编码的层的 query 上）；`uniform_output` 照 2305.19466 附录 C.1 的构造，真的按因果 mask 算一遍 softmax 再乘 value，测试再核对它等于 $1/(m + 1)$；`ssmax` 照 2501.19399 式 2，$T$ 取这一行实际的 key 数；`swan_scale` 是 2504.08719 推理时的放大 $\log_a(a + p)$，$a = 362$。

- [ ] **Step 4: 跑 pytest，确认通过**

Run: `npm run test:py -- solutions/position-encoding/test_nope_interleaved.py`，再用 `/private/tmp/p8d-t215/bin/python -m pytest solutions/position-encoding/test_nope_interleaved.py` 跑一次（没有这个 venv 就跳过）
Expected：两次都是 `7 passed`。跑完 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/position-encoding/test_nope_interleaved.py -o addopts= -q`，看到失败后恢复（先 `cp solutions/position-encoding/nope_interleaved.py .superpowers/sdd/13b-logs/bak/nope_interleaved.py.bak`，看完 `cp` 回来，再 `cmp`；每次跑之前清掉 `__pycache__`）。都改 `solutions/position-encoding/nope_interleaved.py`：

1. `return (np.arange(n_layers) + 1) % interval == 0  # @hl:layers` 改成 `return np.arange(n_layers) % interval == 0  # @hl:layers`（从第 0 层起每 4 层一层，层号差一）：`1 failed`
2. `% interval == 0  # @hl:layers` 改成 `% interval != 0  # @hl:layers`（选成了用 RoPE 的层）：`1 failed`
3. `v >= 1 for v` 改成 `v >= 0 for v`：`1 failed`
4. `for v in (n_layers, interval))` 改成 `for v in (n_layers,))`（不查间隔）：`1 failed`
5. `scores = np.where(j <= i, 0.0, -np.inf)` 改成 `scores = np.where(j < i, 0.0, -np.inf)`（不看对角线，位置 0 什么都看不到）：`1 failed`
6. `scores = np.where(j <= i, 0.0, -np.inf)` 改成 `scores = np.where(j >= i, 0.0, -np.inf)`（mask 的方向反了）：`1 failed`
7. `w = w / w.sum(axis=1, keepdims=True)` 改成 `w = w / np.maximum(w.sum(axis=1, keepdims=True) - 1, 1)`（分母少数了一个 key，输出 1/m）：`1 failed`
8. `v[0] = 1.0` 改成 `v[-1] = 1.0`（value 是 1 的不是 <bos>）：`1 failed`
9. `T >= 1):` 改成 `T >= 2):`：`1 failed`
10. `np.floor((p + 1) / floor_scale)` 改成 `np.floor(p / floor_scale)`（第一级晚一个位置）：`2 failed`
11. `return 1.0 + attn_scale * np.log1p(np.floor((p + 1) / floor_scale))  # @hl:llama4` 改成 `return 1.0 + attn_scale * np.log(np.floor((p + 1) / floor_scale))  # @hl:llama4`（对数里少了 1）：`2 failed`
12. `return 1.0 + attn_scale * np.log1p(np.floor((p + 1) / floor_scale))  # @hl:llama4` 改成 `return 1.0 + attn_scale * np.floor(np.log1p((p + 1) / floor_scale))  # @hl:llama4`（先取对数再取整）：`2 failed`
13. `return 1.0 + attn_scale * np.log1p(` 改成 `return attn_scale * np.log1p(`（少了 1）：`2 failed`
14. `p.min() < 0):` 改成 `p.min() < -1):`：`2 failed`
15. `y = s * math.log(T) * z` 改成 `y = s * math.log(1024) * z`（用训练长度，不随这一行的 key 数变）：`1 failed`
16. `y = s * math.log(T) * z` 改成 `y = s * z / math.log(T)`（对数放到了分母）：`1 failed`
17. `T = z.shape[-1]` 改成 `T = z.size`（key 数按整个数组算）：`1 failed`
18. `def swan_scale(p, a=362.0):` 改成 `def swan_scale(p, a=1024.0):`（底换成训练长度）：`1 failed`
19. `return np.log(a + p) / math.log(a)` 改成 `return np.log(p) / math.log(a)`（p = 0 时是负无穷）：`1 failed`
20. `return 1.0 / (1.0 + (T - 1) * np.exp(-scale * gap))  # @hl:plain` 改成 `return 1.0 / (1.0 + T * np.exp(-scale * gap))  # @hl:plain`（把目标自己也算进其余的里）：`2 failed`
21. `return 1.0 / (1.0 + (T - 1) * np.exp(-scale * gap))  # @hl:plain` 改成 `return 1.0 / (1.0 + (T - 1) * np.exp(-gap))  # @hl:plain`（忘了乘 scale）：`2 failed`
22. `T.min() < 1):` 改成 `T.min() < 0):`：`1 failed`
23. `scale = llama4_scale(T - 1) if temp else 1.0` 改成 `scale = llama4_scale(T - 1) ** 2 if temp else 1.0`（像 YaRN 那样 q 和 k 都乘，logits 乘上平方）：`1 failed`
24. `scale = llama4_scale(T - 1) if temp else 1.0` 改成 `scale = 1.0 if temp else llama4_scale(T - 1)`（开关的两档对调）：`1 failed`
25. `if temp not in (0, 1):` 改成 `if temp not in (0, 1, 2):`：`1 failed`
26. `'frac': f'1/{m + 1}',` 改成 `'frac': f'1/{m}',`：`1 failed`
27. `'w20': f'{at(20):.3f}',` 改成 `'w20': f'{at(21):.3f}',`：`1 failed`
28. `float(llama4_scale(2 ** 20 - 1))` 改成 `float(llama4_scale(2 ** 24 - 1))`：`1 failed`
29. `0 <= m < M):` 改成 `0 <= m <= M):`：`1 failed`
30. `LAYERS, INTERVAL, M, GAP = 48, 4, 64, 9.0` 改成 `LAYERS, INTERVAL, M, GAP = 48, 4, 64, 8.0`：`1 failed`
31. `FLOOR, ATTN_SCALE = 8192, 0.1` 改成 `FLOOR, ATTN_SCALE = 4096, 0.1`：`2 failed`
32. `KS = tuple(range(10, 25))` 改成 `KS = tuple(range(10, 24))`：`1 failed`

brief 点名的错都在这里：mask 的对角线不看（第 5 条，位置 0 什么都看不到），分母少数一个 key、输出成了 $1/m$（第 7 条），SSMax 的 $\ln T$ 换成训练长度 1024、不随这一行的 key 数变（第 15 条），$\ln T$ 放到了分母、温度放反（第 16 条），`SWAN-GPT` 的底换成训练长度（第 18 条），像 YaRN 那样 q 和 k 都乘、logits 乘上平方（第 23 条）。其余的和 Task 5 的单元测试抓的是同一套（层号差一、选反了层、温度的取整和位置差一、目标自己也算进其余的 key、两档对调），另外是 mask 的方向、value 是 1 的不是 `<bos>`、key 数按整个数组算、守卫的两侧和图的读数；TypeScript 和 Python 两边都查过。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/nope-interleaved.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'position-encoding/nope-interleaved/';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const SLIDERS = ['位置 m', '温度'] as const;
const LINES = {
  layers: 'return (np.arange(n_layers) + 1) % interval == 0',
  uniform: 'return w @ v',
  llama4: 'return 1.0 + attn_scale * np.log1p(np.floor((p + 1) / floor_scale))',
  plain: 'return 1.0 / (1.0 + (T - 1) * np.exp(-scale * gap))',
} as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const v = (fig: Locator, key: string) => fig.locator(`[data-v="${key}"]`).textContent();
const curve = (fig: Locator) => Promise.all(['w13', 'w20', 'w24', 'scale'].map((k) => v(fig, k)));

/** 滑块先到最左边，再往右走 n 档 */
async function to(fig: Locator, name: string, n: number) {
  await slider(fig, name).press('Home');
  for (let i = 0; i < n; i++) await slider(fig, name).press('ArrowRight');
}

test('every slider track is wider than 100px and every name is one line; the position moves the frame and the temperature switch lifts the curve from 8192 on', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.nox');
  for (const name of SLIDERS) {
    expect((await slider(fig, name).boundingBox())!.width, name).toBeGreaterThan(100);
    expect((await fig.locator('.viz-slider__label span', { hasText: new RegExp(`^${name}$`) }).boundingBox())!.height, name).toBeLessThan(30);
  }
  // 初值：位置 8、不调温度
  await expect(slider(fig, '位置 m')).toHaveAttribute('aria-valuetext', '8');
  await expect(slider(fig, '温度')).toHaveAttribute('aria-valuetext', '不调');
  await expect(box).toHaveAttribute('data-m', '8');
  await expect(box).toHaveAttribute('data-temp', '0');
  // 顶上 48 层，第 3、7、…、47 层（从 0 数）不加位置编码
  await expect(fig.locator('.nox__layers rect.nox__layer')).toHaveCount(48);
  expect(await fig.locator('.nox__layers rect.nox__layer--nope').evaluateAll((els) => els.map((el) => el.getAttribute('data-l')))).toEqual(
    Array.from({ length: 12 }, (_, i) => String(4 * i + 3)),
  );
  await expect(fig.locator('rect.nox__bar')).toHaveCount(64);
  expect(await v(fig, 'frac')).toBe('1/9');
  expect(await fig.locator('rect.nox__cur').getAttribute('x')).toBe('61.2');
  expect(await curve(fig)).toEqual(['0.497', '0.008', '0.000', '1.000']);
  const ref = fig.locator('polyline.nox__line--ref');
  const cur = fig.locator('polyline.nox__line:not(.nox__line--ref)');
  expect(await cur.getAttribute('points')).toBe(await ref.getAttribute('points'));
  // 位置的两端
  await slider(fig, '位置 m').press('Home');
  await expect(box).toHaveAttribute('data-m', '0');
  expect(await v(fig, 'frac')).toBe('1/1');
  await slider(fig, '位置 m').press('End');
  await expect(slider(fig, '位置 m')).toHaveAttribute('aria-valuetext', '63');
  expect(await v(fig, 'frac')).toBe('1/64');
  expect(await fig.locator('rect.nox__cur').getAttribute('x')).toBe('182.2');
  // 温度切到 Llama 4：n ≤ 4096 的三个点不动，从 8192 起实线高出来，虚线不动
  const plain = (await ref.getAttribute('points'))!;
  await slider(fig, '温度').press('End');
  await expect(slider(fig, '温度')).toHaveAttribute('aria-valuetext', 'Llama 4');
  await expect(box).toHaveAttribute('data-temp', '1');
  expect(await curve(fig)).toEqual(['0.649', '0.380', '0.316', '1.486']);
  expect(await ref.getAttribute('points')).toBe(plain);
  const pts = (await cur.getAttribute('points'))!.split(' ');
  expect(pts.slice(0, 3)).toEqual(plain.split(' ').slice(0, 3));
  expect(pts[3]).toBe('259,90.65');
  expect(plain.split(' ')[3]).toBe('259,107.3');
  await expect(fig.locator('.nox__row-read[data-hl="llama4"]')).toContainText('Llama 4：目标的权重在 T = 8192 时 0.649');
  await slider(fig, '温度').press('Home');
  expect(await curve(fig)).toEqual(['0.497', '0.008', '0.000', '1.000']);
  expect(errors).toEqual([]);
});

/** 透明的粗线是一条折线，外框的中心不在线上，hover 等不到它接指针：取第 8、9 个点（T = 2^17、2^18）的中点，算出它在屏幕上的位置，确认那里最上面的是它，再把指针移过去 */
async function pointAtCurve(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const pl = el as SVGPolylineElement;
    const [a, b] = [pl.points.getItem(7), pl.points.getItem(8)];
    const [x, y] = [(a.x + b.x) / 2, (a.y + b.y) / 2];
    const m = pl.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('nox__hitline');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('each linked line lights its part of the figure, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  /** 每个 key 在图里挂了几个元素（按「温度」的档）：一组图形加一行读数 */
  const CASES = [
    ['layers', 0, 2],
    ['uniform', 0, 2],
    ['plain', 0, 2],
    ['plain', 1, 0],
    ['llama4', 1, 2],
    ['llama4', 0, 0],
  ] as const;
  for (const [key, temp, n] of CASES) {
    const fig = await open(page);
    if (temp) await slider(fig, '温度').press('End');
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(fig.locator('[data-hl-on]'), `${key} ${temp}`).toHaveCount(n);
    await expect(page.locator('[data-hl-on]'), `${key} ${temp}`).toHaveCount(n + 1);
  }
  const fig = await open(page);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 指着顶上一行、柱子（落到透明的矩形上）、曲线（落到透明的粗线上），亮的是各自的那一行
  await point(fig.locator('.nox__layers rect.nox__hit'), mobile);
  await expect(lit).toContainText(LINES.layers);
  await point(fig.locator('.nox__bars rect.nox__hit'), mobile);
  await expect(lit).toContainText(LINES.uniform);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAtCurve(page, fig.locator('polyline.nox__hitline'), mobile);
  await expect(lit).toContainText(LINES.plain);
  await slider(fig, '温度').press('End');
  await pointAtCurve(page, fig.locator('polyline.nox__hitline'), mobile);
  await expect(lit).toContainText(LINES.llama4);
  await point(fig.locator('.nox__row-read[data-hl="layers"]'), mobile);
  await expect(lit).toContainText(LINES.layers);
  // 格子、柱子、框、线、网格和字都不接指针：格子和柱子的中间落到的是透明的矩形
  const at = async (loc: Locator) => {
    const b = (await loc.boundingBox())!;
    return page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.getAttribute('class'), [b.x + b.width / 2, b.y + b.height / 2]);
  };
  expect(await at(fig.locator('rect.nox__layer').nth(7))).toBe('nox__hit');
  expect(await at(fig.locator('rect.nox__bar[data-k="2"]'))).toBe('nox__hit');
  const pe = (loc: Locator) => loc.evaluate((el) => getComputedStyle(el).pointerEvents);
  for (const sel of ['rect.nox__layer', 'rect.nox__bar', 'rect.nox__cur', 'line.nox__grid', 'line.nox__floor', 'polyline.nox__line', 'rect.nox__swatch', 'text.nox__rowname', 'text.nox__tick', 'text.nox__ytick', 'text.nox__flabel', 'text.nox__name'])
    expect(await pe(fig.locator(sel).first()), sel).toBe('none');
});

test('the code is the page\'s optional solution with no 手撕 question, the page has six questions, and the compare question reads the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/position-encoding/nope_interleaved.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def nope_layers(n_layers, interval):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前 nope_layers 的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  for (const t of ['def ssmax(z, s):', 'def swan_scale(p, a=362.0):']) await expect(code, t).toContainText(t);
  for (const t of ['def figure_readouts', 'def figure_curve', 'def _check_positions']) await expect(code, t).not.toContainText(t);
  await expect(page.locator('.prose h2[data-key]')).toHaveText(['直觉', '图示', '推导', '手撕']);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  for (const [type, n] of [['概念', 2], ['计算', 2], ['对比', 1], ['开放', 1], ['手撕', 0]] as const)
    await expect(page.locator(`#interview .qi[data-type="${type}"]`), type).toHaveCount(n);
  const cmp = page.locator('#interview .qi[data-qid="nope-compare"]');
  await expect(cmp.locator('.qi__q')).toContainText(/^对照本页「图示」一节，/);
  const body = cmp.locator('.answer__body');
  await expect(body).toContainText('在图上看。');
  for (const s of ['时目标的权重是 0.497', '到 4096 两条线重合', '8192 时 0.649', '主色的 12 格是不加位置编码的层'])
    await expect(body, s).toContainText(s);
  const calc = page.locator('#interview .qi[data-qid="nope-llama4-calc"]');
  for (const s of ['48 层里是第 3、7、…、47 层，共 12 层', '是分块不是滑动窗口']) await expect(calc.locator('.answer__body'), s).toContainText(s);
  const article = page.locator('.prose');
  await expect(article).toContainText('RoPE 本身见「RoPE 旋转位置编码」那一页；');
  await expect(article).toContainText('见「partial RoPE：只给一部分维度加位置」那一页。');
  // 速览的三个数
  await expect(page.locator('#overview .stat__v')).toHaveText(['12 / 48', '8192', '1 : 3']);
  // 2026 年 6 月以后的论文只在答案里，速览、正文和图里都没有
  for (const id of ['2609.09085', '2611.40623', '2609.38109', '2612.18111', '2609.38530']) {
    await expect(article, id).not.toContainText(id);
    await expect(page.locator('#overview'), id).not.toContainText(id);
    await expect(page.locator(FIG), id).not.toContainText(id);
    await expect(page.locator('#interview'), id).toContainText(id);
  }
});

test('the NoPE layers and the bars take the accent colour, the RoPE layers the muted one, and pointing at a group lights it without stroking the layers or bars, shades its readout row and dims the rest (the legend only while the bars are lit), in both themes', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color' | 'opacity') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const CLEAR = 'rgba(0, 0, 0, 0)';
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const fig = await open(page);
    const accent = await tokenColor(page, '--accent');
    const muted = await tokenColor(page, '--viz-muted');
    const hl = await tokenColor(page, '--link-hl');
    expect(hl).not.toBe(accent);
    const layers = fig.locator('.nox__layers');
    const bars = fig.locator('.nox__bars');
    const curves = fig.locator('.nox__curves');
    const key = fig.locator('.nox__key');
    const row = (k: string) => fig.locator(`.nox__row-read[data-hl="${k}"]`);
    expect(await style(layers.locator('rect.nox__layer--nope').first(), 'fill'), scheme).toBe(accent);
    expect(await style(layers.locator('rect.nox__layer').first(), 'fill'), scheme).toBe(muted);
    expect(await style(bars.locator('rect.nox__bar').first(), 'fill'), scheme).toBe(accent);
    expect(await style(curves.locator('polyline.nox__line--ref'), 'stroke'), scheme).toBe(muted);
    await expect(curves.locator('polyline.nox__line--ref'), scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    expect(await style(fig.locator('[data-v="frac"]'), 'color'), scheme).toBe(accent);
    await expect(key, scheme).toHaveCSS('opacity', '1');
    // 真的指着顶上一行：不加位置编码的格子填 --link-hl，用 RoPE 的不变，格子都不描边（描了就连成一片），透明的矩形没有边、照样接指针，
    // 第三行读数有底色，柱子和曲线变淡，讲这两种层的图例不变淡
    const hit = layers.locator('rect.nox__hit');
    await point(hit, mobile);
    await expect(layers, scheme).toHaveAttribute('data-hl-on', '');
    expect(await style(layers.locator('rect.nox__layer--nope').first(), 'fill'), scheme).toBe(hl);
    expect(await style(layers.locator('rect.nox__layer').first(), 'fill'), scheme).toBe(muted);
    await expect(layers.locator('rect.nox__layer--nope').first(), scheme).toHaveCSS('stroke', 'none');
    await expect(layers.locator('rect.nox__layer').first(), scheme).toHaveCSS('stroke', 'none');
    await expect(hit, scheme).toHaveCSS('stroke', 'none');
    await expect(hit, scheme).toHaveCSS('fill', CLEAR);
    await expect(hit, scheme).toHaveCSS('pointer-events', 'all');
    await expect(row('layers'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(row('uniform'), scheme).toHaveCSS('background-color', CLEAR);
    await expect(bars, scheme).toHaveCSS('opacity', '0.25');
    await expect(curves, scheme).toHaveCSS('opacity', '0.25');
    await expect(key, scheme).toHaveCSS('opacity', '1');
    // 指着柱子：柱子填 --link-hl、不描边，框 2.5px 的 --link-hl，第一行读数有底色，图例变淡
    await point(bars.locator('rect.nox__hit'), mobile);
    expect(await style(bars.locator('rect.nox__bar').first(), 'fill'), scheme).toBe(hl);
    await expect(bars.locator('rect.nox__bar').first(), scheme).toHaveCSS('stroke', 'none');
    await expect(key, scheme).toHaveCSS('opacity', '0.25');
    await expect(bars.locator('rect.nox__cur'), scheme).toHaveCSS('stroke', hl);
    await expect(bars.locator('rect.nox__cur'), scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(row('uniform'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(layers, scheme).toHaveCSS('opacity', '0.25');
    // 指着曲线：两条线 2.5px 的 --link-hl，虚线仍是虚的，透明的粗线 12px 宽、只在描边上接指针，第二行读数有底色，图例不变淡
    const hitline = curves.locator('polyline.nox__hitline');
    await pointAtCurve(page, hitline, mobile);
    await expect(curves, scheme).toHaveAttribute('data-hl-on', '');
    await expect(curves.locator('polyline.nox__line').last(), scheme).toHaveCSS('stroke', hl);
    await expect(curves.locator('polyline.nox__line').last(), scheme).toHaveCSS('stroke-width', '2.5px');
    await expect(curves.locator('polyline.nox__line--ref'), scheme).toHaveCSS('stroke-dasharray', '4px, 3px');
    await expect(hitline, scheme).toHaveCSS('stroke', CLEAR);
    await expect(hitline, scheme).toHaveCSS('stroke-width', '12px');
    await expect(hitline, scheme).toHaveCSS('pointer-events', 'stroke');
    await expect(row('plain'), scheme).not.toHaveCSS('background-color', CLEAR);
    await expect(bars, scheme).toHaveCSS('opacity', '0.25');
    await expect(key, scheme).toHaveCSS('opacity', '1');
  }
});

/** 出了画板的字和压在一起的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.nox svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    const texts = [...svg.querySelectorAll<SVGTextElement>('text')];
    for (const t of texts) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const boxes = texts.map((t) => [t.textContent, t.getBBox()] as const);
    for (const [i, [na, a]] of boxes.entries())
      for (const [nb, b] of boxes.slice(i + 1))
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`${na} 压住 ${nb}`);
    return out;
  });
}

test('the figure fits, the axes carry their labels, and no label leaves the board or covers another at either temperature and any position', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  await expect(fig.locator('text.nox__tick')).toHaveText(['1', '4', '48', '0', '31', '63', '2¹⁰', '2¹³', '2¹⁶', '2²⁰', '2²⁴']);
  await expect(fig.locator('text.nox__ytick')).toHaveText(['0', '0', '0.5', '0.5', '1', '1']);
  await expect(fig.locator('text.nox__rowname')).toHaveText(['48 层', '这一层的输出', '目标分到的权重', '位置 m', '上下文长度 T']);
  await expect(fig.locator('text.nox__flabel')).toHaveText('8192');
  await expect(fig.locator('text.nox__name')).toHaveText(['不加位置编码', 'RoPE', '开关的档', '不调']);
  for (const t of [0, 1]) {
    await to(fig, '温度', t);
    for (const m of [0, 8, 31, 63]) {
      await to(fig, '位置 m', m);
      await expect(fig.locator('.nox')).toHaveAttribute('data-m', String(m));
      expect(await stray(fig), `temp ${t} m ${m}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('absolute-position, relative-position-bias, rope-base-length and partial-rope list it as related both ways, rope and hybrid-architectures point here, and it is the last page of the module', async ({ page }) => {
  const TITLE = '「NoPE 与交错 NoPE（iRoPE）：不加位置编码的层」那一页';
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related).toEqual(['absolute-position', 'relative-position-bias', 'rope-base-length', 'partial-rope']);
  for (const p of related) {
    await page.goto(`position-encoding/${p}/`);
    await expect(page.locator('#related a[href$="position-encoding/nope-interleaved/"]'), p).toHaveCount(1);
  }
  const CASES = [
    ['position-encoding/rope/', '#interview', `这也是不加位置编码（NoPE）的 decoder 仍然能工作的原因，见${TITLE}。`],
    ['position-encoding/absolute-position/', '#interview', `不加位置编码的层怎样工作，见${TITLE}。`],
    ['architectures/hybrid-architectures/', '#interview', `不加位置编码的层怎样从因果 mask 得到位置，见${TITLE}。`],
  ] as const;
  for (const [p, where, text] of CASES) {
    await page.goto(p);
    await expect(page.locator(where), p).toContainText(text);
  }
  await page.goto('position-encoding/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['absolute-position', 'relative-position-bias', 'rope', 'rope-interpolation', 'rope-base-length', 'partial-rope', 'nope-interleaved']);
  // 没有手撕题，但正文有「手撕」一节，卡片也写「含手撕」
  await expect(page.locator('article[data-topic="nope-interleaved"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「位置编码」卡片：7 个知识点、40 道题
  await page.goto('');
  await expect(page.locator('a[data-module="position-encoding"]')).toContainText('7 个知识点 · 40 题');
});
```

右边当前档的曲线垫的透明粗线是一条折线，外框的中心不在线上，Playwright 的 `hover` 等不到它接指针：spec 里的 `pointAtCurve` 取折线上 $T = 2^{17}$、$2^{18}$ 两点的中点，算出它在屏幕上的位置，先确认那里最上面的元素就是它，再把鼠标移过去（手机上点那个位置）。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/nope-interleaved.spec.ts`
Expected：`126 page(s) built`；`12 failed`（6 个测试 × 2 个项目，页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/position-encoding/nope-interleaved.mdx`（`updated` 换成实施当天）：

```markdown
---
title: NoPE 与交错 NoPE（iRoPE）：不加位置编码的层
module: position-encoding
order: 7
summary: 不加任何位置编码的因果语言模型也能工作，因为因果 mask 让每个位置看到的 key 数不同，均匀的注意力就能数出前面有几个 token；双向的模型做不到。它能比 RoPE 多外推一点，但上下文变长时注意力被摊薄，要放大 softmax 前的 logit。Llama 4 每 4 层的第 4 层不加位置编码、看全部的上文，其余的层用 RoPE、按 8192 个 token 分块，不加的层的 query 随位置乘上一级一级变大的温度；另外两篇论文按 1 比 3 交错全局 NoPE 层和滑动窗口 RoPE 层。
keyPoints:
  - '2203.16634 训练了不加位置编码的因果语言模型（论文叫 NoPos），the Pile 上从 125M 到 1.3B 参数，困惑度和加了位置编码的接近；摘要猜想因果注意力让模型能推断每个 token 前面有多少个 token。同样不加位置编码的掩码语言模型训练失败，困惑度 147.18，加了的在 4 左右（表 4）。'
  - '2305.19466 §5.1 的定理 1 说，不加位置编码时第一层就能恢复绝对位置：附录 C.1 的构造里只有 `<bos>` 的 value 是 1，所有 key 一样时位置 $t$ 均匀地看 $t$ 个 key，输出 $1/t$。定理 2 说后面的层能在此基础上实现相对位置。两个都是存在性的结论。'
  - '2404.12224：1.1B 参数、训练长度 2048 的 NoPE 模型能延长 20%（RoPE 只有 10%）；把 logit 的缩放统一乘上 1.2 就能到 4K，给 704 个头各找一个缩放后 16K 上的困惑度也不崩，但论文说仍不如 YaRN。'
  - 'Llama 4（`transformers` v5.27.1）：48 层里每 4 层的第 4 层不加位置编码、看全部的上文，共 12 层；其余 36 层用 RoPE、只看自己所在的 8192 个 token 一块，还对 q、k 做归一化。不加的层里位置 $p$ 的 query 乘上 $1 + 0.1\ln(1 + \lfloor (p+1)/8192 \rfloor)$。'
  - '`RNope-SWA`（2501.18795）和 `SWAN-GPT`（2504.08719）都是 1 层看全部上文的 NoPE 配 3 层滑动窗口的 RoPE，窗口分别是 4096 和 512；后者推理时给 logits 乘上 $\log_a(a + p)$，$p$ 是位置，$a = 362$。Gemma 3 也交错局部和全局层，但所有层都用 RoPE。'
stats:
  - { value: "12 / 48", label: "Llama 4 Scout 不加位置编码的层数和总层数（transformers v5.27.1 的默认，每 4 层的第 4 层）" }
  - { value: "8192", label: "Llama 4 的 RoPE 层分块的大小，也是温度每跳一级经过的位置数" }
  - { value: "1 : 3", label: "2501.18795 和 2504.08719 里看全部上文的 NoPE 层和滑动窗口 RoPE 层的配比，窗口 4096 和 512" }
questions:
  - id: nope-why
    type: 概念
    q: 不加任何位置编码，因果语言模型为什么还能知道 token 的顺序？双向的模型呢？
    a: |
      - **实验上能用。** 2203.16634（v2）在 WikiText-103 和 the Pile 上训练不加位置编码的因果语言模型，论文叫 NoPos，the Pile 上从 125M 到 1.3B 参数。1.3B、长度 1024 时验证困惑度是 13.10，可学习的位置嵌入是 13.05，ALiBi 是 12.51（表 1）。摘要说它们仍然有竞争力，探针显示网络里学到了绝对位置的隐式概念；§5 说这个模型四层以内就带上了位置信息。
      - **因果 mask 让它能数前面有几个 token。** 摘要的猜想是，因果注意力让模型能推断每个 token 能看到多少个前面的 token，从而近似出绝对位置。2305.19466 §5.1 的定理 1 把它做成了构造：附录 C.1 里只有 `<bos>` 的 value 是 1，所有 key 的内容一样，位置 $t$（论文从 1 数）均匀地看 $t$ 个 key，输出 $1/t$，前馈层再从 $1/t$ 读出 $t$。定理 2 说后面的层可以在此基础上实现相对位置。两个定理都只说存在这样的参数，论文说 SGD 实际学到哪一种并不清楚，§5.2 的标题说实践中学到的是相对位置。
      - **双向的模型不行。** 没有因果 mask 时，每个位置看到的 key 一样多，注意力对顺序不变。2203.16634 §6 用 `RoBERTa` large 的结构在 the Pile 上训练掩码语言模型（每条 128 个 token），不加位置编码的困惑度是 147.18，加了的都在 4 左右（表 4），论文说它训练失败。
      - **别的解释。** 2501.00073 提出另一个假说，不加位置编码时相邻位置的嵌入比远处的更相似，模型有可能据此重建位置。它的实验是在合成任务上训练的小模型，作者也说这些观察不一定推广到别的结构。
      - **追问：因果 mask 还会带来什么？** 2026 年的 2609.09085（9 位作者，只看了摘要）：摘要说，大模型常在序列的第一个位置出现注意力汇聚（attention sink）和巨大的激活，不管那里是什么 token。摘要说，他们的实验表明，因果 mask 造成的注意力自我集中，以及随后注意力输出里 value 不混合，促成了这两个现象。
  - id: nope-extrap
    type: 概念
    q: 不加位置编码的模型能用到比训练更长的序列吗？为什么还要放大 softmax 前的 logit？
    a: |
      - **能多走一点，但有上限。** 2404.12224 用 TinyLlama 的代码训练了一个 1.1B 参数、不加位置编码的模型，训练长度 2048，约 100B token。§1 说它能把训练长度延长 20%（到 2.4K）而困惑度不明显上升，同样设置的 RoPE 只能延长 10%。再长就不行了，`PG19` 上 4K 的困惑度是 326.9（表 2）。
      - **失败和注意力被分散有关。** 摘要说，NoPE 泛化失败和注意力分布的分散有关。§2.4 说把 softmax 前的缩放从 $1/\sqrt d$ 统一放大到 $1.2/\sqrt d$、参数都不动，就能到 4K；长度是训练长度的 2 倍时缩放约要乘上 1.2，4 倍时约 1.5，8 倍时约 1.8。论文把这叫调温度，乘在 logit 上的数越大，注意力越集中。只在训练长度以外放大、或者随位置增大，论文说都没有更好。
      - **每个头一个缩放。** §3.2 给每个头一个 $\lambda^{(h)}$（22 层、每层 32 个头，共 704 个参数），冻结模型、只在长序列上微调这些数，约束 $\lambda^{(h)} \ge 1/\sqrt d$。在 18K 上找好以后，`PG19` 上 16K 的困惑度是 30.4，不调时超过 1000（表 2）。§4.2 说它比 NTK 略好，但还是不如 YaRN，近距离的困惑度尤其差一些。
      - **追问：不加位置编码的模型会不会也记住了训练窗口里的位置？** 2026 年的 2611.40623（4 位作者，只看了摘要）：摘要说，他们的探针表明，不加显式位置编码的模型仍可能过拟合训练窗口里学到的绝对位置模式。摘要说，用同一种位置编码的结构可以保持相似的注意力熵，却在把需要的证据排得多靠前上差别很大。摘要没有给模型的规模。
  - id: nope-llama4-calc
    type: 计算
    q: Llama 4 Scout 的 48 层里哪些层不加位置编码？这些层的 query 在位置 8191、131071 和 $2^{20} - 1$ 上各乘多少？
    a: |
      - **哪些层。** Meta 的博客（2025 年 4 月 5 日）说，Llama 4 的一个关键创新是交错的、不加位置嵌入的注意力层，再加上推理时对注意力的温度缩放，合起来叫 iRoPE，i 指交错（interleaved），也指支持「无限」上下文的长远目标；博客没有给层的比例。`transformers` v5.27.1 的 `Llama4TextConfig` 默认 `no_rope_layer_interval = 4`，第 $l$ 层（从 0 数）在 $l + 1$ 是 4 的倍数时不加位置编码。48 层里是第 3、7、…、47 层，共 12 层，其余 36 层用 RoPE。
      - **两种层的区别。** RoPE 层按 `attention_chunk_size = 8192` 分块，query 只看自己所在的那 8192 个 token 里的 key，是分块不是滑动窗口；它们还对旋转后的 q、k 做不带权重的 RMS 归一化。不加位置编码的层用普通的因果 mask，看全部的上文，不做这个归一化。
      - **温度。** 不加位置编码的层里，位置 $p$（从 0 数）的 query 乘上 $1 + 0.1\ln\big(1 + \lfloor (p+1)/8192 \rfloor\big)$，key 不变，$p + 1 < 8192$ 时是 1。$p = 8191$ 时是 $1 + 0.1\ln 2 \approx 1.069$；$p = 131071$ 时 $\lfloor 131072/8192 \rfloor = 16$，是 $1 + 0.1\ln 17 \approx 1.283$；$p = 2^{20} - 1$ 时是 $1 + 0.1\ln 129 \approx 1.486$。每 8192 个位置跳一级，一级里不变。
      - **和 YaRN 的温度比。** YaRN 给 q 和 k 各乘一个数，logits 乘上它的平方，所有位置一样；Llama 4 只乘 q，logits 只乘一次，只在不加位置编码的层、随位置变。Meta 的参考代码的注释说，这是 2501.19399 的温度调节，改成了不影响短上下文、只在很长的上下文起作用。
      - **配置里的长度。** `unsloth` 镜像的 Scout Instruct 配置里 `max_position_embeddings` 是 10485760（约 10M），`rope_scaling` 的 factor 是 16；base 版本是 262144（256K），factor 是 8。博客说 Scout 预训练和后训练都用 256K 的长度，支持 10M 的上下文；到 10M 时 query 乘上约 1.716。
  - id: nope-compare
    type: 对比
    q: 对照本页「图示」一节，Llama 4、`RNope-SWA` 和 `SWAN-GPT` 怎样交错不加位置编码的层？上下文变长时，它们怎样让目标不被摊薄？
    a: |
      - **Llama 4。** 每 4 层的第 4 层不加位置编码、看全部的上文，其余的层用 RoPE、按 8192 个 token 分块。不加位置编码的层的 query 乘上随位置一级一级变大的温度，见本页「面试追问」一节里算 Llama 4 温度的那道题。
      - **`RNope-SWA`。** 2501.18795（v2，NeurIPS 2025）在 Command R+ 的结构上做了三处改动，去掉 QK-norm，加入看全部上文的 NoPE 层，RoPE 层用 4096 的滑动窗口。看全部上文的层和窗口层按 1 : 3 交错，前者放在每组的最后，32 层里有 8 层。8B 的模型训练到 128k，`NIAH` 在 256k 上是 9.97，全注意力、RoPE 的 $\theta$ 调到 800 万的基线是 8.25（表 5）。`SWAN-GPT` 的论文说它没有动态的注意力缩放。
      - **`SWAN-GPT`。** 2504.08719 也是 1 层看全部上文的 NoPE 配 3 层滑动窗口的 RoPE，窗口 512，每组先放 NoPE 层。推理时给 logits 乘上 $\log_a(a + p)$，$p$ 是位置，$a = 362$ 是在训练长度 1K 的 0.5B 消融模型上拟合的，$p = 0$ 时是 1、不会小于 1；论文说主要是全局的 NoPE 层需要它。在这个消融模型上，缩放让 8K 上的 `NIAH` 从 0.171 升到 0.957，16K 上从 0.005 升到 0.907。
      - **在图上看。** 顶上一行是 Llama 4 Scout 的 48 层，主色的 12 格是不加位置编码的层。右边默认「不调」，$T = 8192$ 时目标的权重是 0.497，$2^{20}$ 时 0.008，$2^{24}$ 时 0.000。切到「Llama 4」，$T$ 到 4096 两条线重合，因为 $p + 1 < 8192$ 时温度是 1；从 8192 起实线高出来，8192 时 0.649，$2^{20}$ 时 0.380（query 乘上 1.486），$2^{24}$ 时 0.316。实线还在往下走，因为温度只是 $1 + 0.1\ln(\cdot)$，比 $\ln T$ 长得慢得多；要不往下走，logit 要乘上和 $\ln T$ 成正比的数，SSMax 就是这样做的。
      - **追问：只有看全部上文的层不加位置编码，位置信息从哪里来？** 2026 年的 2609.38109（4 位作者，只看了摘要）：摘要说，滑动窗口注意力和门控线性注意力在残差流里造成近因偏好，这种偏好传到全局注意力的 logits 上、被它选用。摘要说，和只有全局 NoPE 注意力、位置信息只来自因果 mask 的模型不同，混合模型里的近因偏好能在长序列上保持。
  - id: nope-scale
    type: 计算
    q: 一个目标 key 的 logit 比其余 $T - 1$ 个高 9，其余的都一样。$T = 8192$ 和 $2^{20}$ 时它分到多少权重？SSMax 怎样让它不被摊薄？
    a: |
      - **摊薄。** 目标的权重是 $w = e^9/(e^9 + T - 1) = 1/\big(1 + (T - 1)e^{-9}\big)$，$e^9 \approx 8103$。$T = 8192$ 时 $w \approx 0.497$，$T = 2^{20}$ 时 $w \approx 0.008$。logit 的差不变，key 多了目标就分得少，大约按 $e^9/T$ 往下掉。
      - **SSMax。** 2501.19399 把 softmax 的底 $e$ 换成 $T^s$，$z_i \mapsto T^{s z_i}/\sum_j T^{s z_j}$（式 2），等于 logit 乘上 $s\ln T$；实现时给 query 乘上 $s\ln T$（式 11），$s$ 每层每个头学一个。目标的权重变成 $1/\big(1 + (T - 1)T^{-9s}\big)$，$9s \ge 1$ 时 $(T - 1)T^{-9s} < 1$，不管 $T$ 多大 $w$ 都大于 1/2。论文 §2.2 的说法是，比其余的高出约 $1/s$ 的元素会得到集中的注意力。
      - **设置。** SSMax 的实验都是 162M 参数、用 RoPE 的模型，训练长度 1024，评估长上下文时还把 RoPE 的 $\theta$ 从 1 万调到 50 万、不再训练。论文说一开始就用 SSMax 的模型在长度约是训练长度 10 倍的序列上损失更低、检索更好，已经开始预训练的模型中途换成 SSMax 也能得到一部分。所以这不是在 NoPE 模型上的结果。
      - **Llama 4 和 `SWAN-GPT`。** Llama 4 乘的数在 8192 以内是 1，到 $p + 1 = 2^{20}$ 才 1.486，$w$ 从 0.008 回到 0.380。`SWAN-GPT` 的 $\log_{362}(362 + p)$ 在 $p = 1024$ 时约 1.228，$p = 32768$ 时约 1.767。两个都比 $s\ln T$ 长得慢，短的上下文几乎不变。
  - id: nope-when
    type: 开放
    q: 要做长上下文，该不该在模型里放不加位置编码的层？从头训练和改造现成的 RoPE 模型各要注意什么？
    a: |
      - **不是都这样做。** Gemma 3（2503.19786）也交错局部和全局层，5 层局部（窗口 1024）配 1 层全局，但所有层都用 RoPE，全局层的 base 从 1 万调到 100 万，局部层保持 1 万。
      - **从头训练。** `RNope-SWA` 和 `SWAN-GPT` 都是从头训练的交错结构，长度外推比全用 RoPE 的基线好，见本页「面试追问」一节里对比三种交错的那道题。完全不加位置编码可能训练不稳，NoPE 出现降不回去的 loss 尖峰、加 QK-norm 以后消失的例子，见「partial RoPE：只给一部分维度加位置」那一页。
      - **改造现成的模型。** `SWAN-GPT` 把一个在 8K 长度上预训练了 15T token 的 8B RoPE 模型改成 1 : 3 的结构，从原来的权重初始化，全局层去掉位置编码、局部层改成 512 的窗口，再在 32K 长度上继续预训练 315B token，约原来算力的 2%。在 `RULER` 上，32K 以内它比 Llama 3.1 8B 和 Qwen2.5 7B 都低一些，64K、128K、256K 上是 80.5、77.8、73.2（表 4）。
      - **混合架构。** 线性层和 attention 层混合时，有的模型的 attention 层直接不加位置编码，位置交给线性层，见「混合架构：线性层与 attention 层怎么配比」那一页。
      - **追问：把现成的 Transformer 改成混合模型时，RoPE 能去掉吗？** 2026 年的 2612.18111（6 位作者，只看了摘要）：摘要说，从头预训练的混合模型可以不要位置编码，但从预训练好的 Transformer 改造出来的混合模型会继承 RoPE 和它在训练长度上的限制。摘要说，蒸馏后期才去掉 RoPE 会损失 7.3 分、再也补不回来，早期在随机的步上去掉则损失很小。摘要说，在 4 个基座、8 个混合模型上，他们的模型在训练窗口以内 24 格里有 22 格和保留 RoPE 的版本相差不到 3 分，在 256k（训练长度的 4 倍）上持平或更好。
      - **追问：只在局部层放位置编码，检索方式会变吗？** 2026 年的 2609.38530（2 位作者，只看了摘要）：摘要说，在 8 个家族的 22 个开放权重模型上，标准的 RoPE 模型主要靠位置检索，位置编码的混合结构转向语义检索。摘要说，长上下文上报告的提升掩盖了一个取舍，局部层用 RoPE、全局层不加的结构在多目标检索和问答上比 RoPE 好，但在区分相互竞争的 key 时变差。
papers:
  - { title: "Transformer Language Models without Positional Encodings Still Learn Positional Information", arxiv: "2203.16634", year: 2022 }
  - { title: "The Impact of Positional Encoding on Length Generalization in Transformers", arxiv: "2305.19466", year: 2023 }
  - { title: "Length Generalization of Causal Transformers without Position Encoding", arxiv: "2404.12224", year: 2024 }
  - { title: "Position Information Emerges in Causal Transformers Without Positional Encodings via Similarity of Nearby Embeddings", arxiv: "2501.00073", year: 2024 }
  - { title: "Rope to Nope and Back Again: A New Hybrid Attention Strategy", arxiv: "2501.18795", year: 2025 }
  - { title: "Scalable-Softmax Is Superior for Attention", arxiv: "2501.19399", year: 2025 }
  - { title: "Gemma 3 Technical Report", arxiv: "2503.19786", year: 2025 }
  - { title: "SWAN-GPT: An Efficient and Scalable Approach for Long-Context Language Modeling", arxiv: "2504.08719", year: 2025 }
  - { title: "It's Not RoPE that Creates Sinks: The Role of Self-Concentration and Value-Non-Mixing in Attention", arxiv: "2609.09085", year: 2026 }
  - { title: "How Local Mixing Encodes Relative Position in Global NoPE Attention", arxiv: "2609.38109", year: 2026 }
  - { title: "Shifting Mechanisms: How Positional Encoding Choice Shapes In-Context Retrieval", arxiv: "2609.38530", year: 2026 }
  - { title: "Explaining Length Extrapolation Across Attention Architectures", arxiv: "2611.40623", year: 2026 }
  - { title: "Gordian: Cutting the Knot to Upcycle Transformers into Position-Free Long-Context Hybrids", arxiv: "2612.18111", year: 2026 }
related: [absolute-position, relative-position-bias, rope-base-length, partial-rope]
reviewed: false
updated: 2026-12-20
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import NopeExplorer from '@/components/viz/NopeExplorer';

## 直觉

不加任何位置编码，注意力对 key 的顺序是不变的，打乱上文的顺序，每个 query 的输出不变。但 decoder 有因果 mask：位置 $m$ 只看 $m + 1$ 个 key，每个位置看到的 key 数都不同。即使所有 key 的内容一样，均匀的注意力也会给出和 $m$ 有关的输出，模型由此数出前面有几个 token。

<mark>不加位置编码的层靠因果 mask 得到位置，没有一个按训练长度设定的频率或表，所以训练时没见过的长度也有定义；代价是上下文变长时注意力被摊薄，要把 logit 放大。</mark>Llama 4 只让每 4 层里的一层这样做，其余的层用 RoPE、只看近处。RoPE 本身见「RoPE 旋转位置编码」那一页；只给一部分维度加 RoPE 是另一种折中，见「partial RoPE：只给一部分维度加位置」那一页。

## 图示

<NopeExplorer client:visible />

顶上一行是 Llama 4 Scout 的 48 层（`transformers` v5.27.1 的默认），主色的 12 格是不加位置编码的层，其余 36 格用 RoPE。左边按 2305.19466 附录 C.1 的构造算出：所有 key 的内容一样、只有位置 0 的 `<bos>` 的 value 是 1，位置 $m$ 均匀地看 $m + 1$ 个 key，这一层的输出就是 $1/(m + 1)$。默认框出位置 8，输出 $1/9$；拖动「位置 m」，柱子一根比一根矮，但两两不同，后面的层能从它读出位置。右边是一个目标 key 的 logit 比其余的高 9 时它分到的权重，默认「不调」，$T = 8192$ 时 0.497，$2^{20}$ 时 0.008。切到「Llama 4」，到 4096 两条线重合，从 8192 起实线高出来，$2^{20}$ 时 0.380。

<Callout type="warn">

左边的输出是精确算出的，但那组参数是论文为了说明能做到而构造的，不是训练出来的模型。右边是示意：logit 的差固定为 9、其余的 key 都一样，只说明 key 变多时目标怎样被摊薄、温度怎样把它拉回来；Llama 4 那条按最后一个 query 的位置 $p = T - 1$ 乘上温度。

</Callout>

## 推导

**记号。** $m$ 是 query 的位置，从 0 数，位置 0 是 `<bos>`，2305.19466 从 1 数，记作 $t = m + 1$；$\alpha_{mj}$ 是位置 $m$ 给位置 $j$ 的权重，$v_j$ 是 value，$o_m$ 是这一层在位置 $m$ 的输出。$T$ 是一行里的 key 数（因果 mask 下也是序列的长度），目标的 logit 比其余的高 $g$，$\lambda$ 是乘在 logit 上的数，$w$ 是目标分到的权重，$z_i$ 是一行里第 $i$ 个 logit（SSMax 的式子照原文的下标）；$d$ 是每个头的维数，$h$ 是头的下标；$s$ 是 SSMax 每层每个头学的数，$a$ 是 `SWAN-GPT` 拟合的常数，$p$ 是 query 的位置（Llama 4 和 `SWAN-GPT` 的式子用它），$l$ 是层号，从 0 数。

**均匀注意力给出位置。** 所有 logit 一样时，因果 mask 下 $\alpha_{mj} = 1/(m + 1)$（$j \le m$）。取 $v_0 = 1$、其余的 $v_j = 0$，

$$
o_m = \sum_{j=0}^{m} \alpha_{mj}\, v_j = \frac{1}{m + 1}
$$

它随 $m$ 单调地变小，前馈层能把它解码成 $m$。没有因果 mask 时，长度 $T$ 的序列里每个位置都看全部 $T$ 个 key，输出都是 $1/T$，位置就丢了。

**目标被摊薄。** 一个目标比其余 $T - 1$ 个高 $g$，logit 乘上 $\lambda$ 以后

$$
w = \frac{e^{\lambda g}}{e^{\lambda g} + T - 1} = \frac{1}{1 + (T - 1)\,e^{-\lambda g}}
$$

$\lambda$ 不变时，$T$ 变大，$w$ 趋于 0。要让 $w$ 不往下走，$(T - 1)e^{-\lambda g}$ 不能变大，$\lambda$ 要跟着 $\ln T$ 成正比地长。SSMax 取 $\lambda = s\ln T$；`SWAN-GPT` 取 $\lambda = \log_a(a + p)$；Llama 4 取

$$
\lambda(p) = 1 + 0.1\,\ln\Big(1 + \Big\lfloor \frac{p + 1}{8192} \Big\rfloor\Big)
$$

只乘 query，只在不加位置编码的层。

**Llama 4 的层。** 第 $l$ 层（从 0 数）在 $(l + 1) \bmod 4 = 0$ 时不加位置编码，48 层里是 12 层。

## 手撕

NumPy，本页可选，没有手撕题：`nope_layers` 选出 Llama 4 里不加位置编码的层，`uniform_output` 是因果 mask 下的均匀注意力，`llama4_scale` 是 Llama 4 的温度，`ssmax` 是 SSMax，`swan_scale` 是 `SWAN-GPT` 的放大，`target_weight` 是目标被摊薄后的权重，只用 `numpy`。

<AnnotatedCode src="position-encoding/nope_interleaved.py" region="main" />

测试（`solutions/position-encoding/test_nope_interleaved.py`）核对：48 层里第 3、7、…、47 层不加位置编码，换层数和间隔也对；均匀注意力的输出是 $1/(m + 1)$，从它能读回 $m$；Llama 4 的温度在 8191 以内是 1，每 8192 个位置跳一级，跳的地方和幅度跟着两个常数变；SSMax 等于 logit 乘上 $s\ln T$，$T$ 是这一行的 key 数；`SWAN-GPT` 的放大从 1 开始、单调地长；目标的权重和直接算 softmax 一样；守卫的两侧；图里的曲线和读数和 `src/lib/nope.ts` 逐个对上。
```

层的交错、分块和温度照 `transformers` v5.27.1 的 `Llama4TextConfig` 和 `modeling_llama4.py` 写，Meta 的博客只说了交错的、不加位置嵌入的层和推理时的温度缩放，没有给比例；2203.16634 和 2305.19466 的结论照论文的说法写（定理是存在性的，不说训练一定学到这种解）；`RNope-SWA`、`SWAN-GPT` 的配比和窗口、SSMax 的式子都照各自论文的版本。右边的曲线是示意，提示框里写明。

- [ ] **Step 9: 四页的 `related`、三页正文、四个 spec、README**

先建页面再改 `related`：`related` 要指向已有的页面，而且必须双向，构建才过。下面 absolute-position、relative-position-bias 和它们的 spec 的原文是 Task 2、Task 4 写的，rope-base-length、partial-rope 和它们的 spec 的原文是 13a 写的。

`src/content/topics/position-encoding/absolute-position.mdx`，frontmatter 的 related（Task 4 写的）：

原文：

```yaml
related: [rope, relative-position-bias]
```

改成：

```yaml
related: [rope, relative-position-bias, nope-interleaved]
```

`src/content/topics/position-encoding/absolute-position.mdx`，abspos-why 的「还要不要加」那一条的末尾（Task 2 写的）：

原文：

```markdown
这是小模型、合成任务上的结论。
```

改成：

```markdown
这是小模型、合成任务上的结论。不加位置编码的层怎样工作，见「NoPE 与交错 NoPE（iRoPE）：不加位置编码的层」那一页。
```

`src/content/topics/position-encoding/relative-position-bias.mdx`，frontmatter 的 related（Task 4 写的）：

原文：

```yaml
related: [absolute-position, rope-interpolation]
```

改成：

```yaml
related: [absolute-position, rope-interpolation, nope-interleaved]
```

`src/content/topics/position-encoding/rope-base-length.mdx`，frontmatter 的 related（13a 写的）：

原文：

```yaml
related: [rope-interpolation, mid-training-annealing]
```

改成：

```yaml
related: [rope-interpolation, mid-training-annealing, nope-interleaved]
```

`src/content/topics/position-encoding/partial-rope.mdx`，frontmatter 的 related（13a 写的）：

原文：

```yaml
related: [rope, rope-interpolation]
```

改成：

```yaml
related: [rope, rope-interpolation, nope-interleaved]
```

`src/content/topics/position-encoding/rope.mdx`，rope-relative 的「追问时可以补一句」那一段的末尾（13a 升级过这一页，这一句没改）：

原文：

```markdown
这也是不加位置编码（NoPE）的 decoder 仍然能工作的原因。
```

改成：

```markdown
这也是不加位置编码（NoPE）的 decoder 仍然能工作的原因，见「NoPE 与交错 NoPE（iRoPE）：不加位置编码的层」那一页。
```

`src/content/topics/architectures/hybrid-architectures.mdx`，「**位置信息。**」那一条的末尾（只加正文的指针，不改 related）：

原文：

```markdown
作者推测是 Mamba 层提供了隐式的位置信息。
```

改成：

```markdown
作者推测是 Mamba 层提供了隐式的位置信息。不加位置编码的层怎样从因果 mask 得到位置，见「NoPE 与交错 NoPE（iRoPE）：不加位置编码的层」那一页。
```

`tests/e2e/partial-rope.spec.ts`，related 的断言（13a 写的）：

原文：

```ts
  expect(related).toEqual(['rope', 'rope-interpolation']);
```

改成：

```ts
  expect(related).toEqual(['rope', 'rope-interpolation', 'nope-interleaved']);
```

`tests/e2e/rope-base-length.spec.ts`，related 的断言（13a 写的）：

原文：

```ts
  expect(related).toEqual(['rope-interpolation', 'mid-training-annealing']);
```

改成：

```ts
  expect(related).toEqual(['rope-interpolation', 'mid-training-annealing', 'nope-interleaved']);
```

`tests/e2e/absolute-position.spec.ts`，related 的断言（Task 4 写的）：

原文：

```ts
  expect(related).toEqual(['rope', 'relative-position-bias']);
```

改成：

```ts
  expect(related).toEqual(['rope', 'relative-position-bias', 'nope-interleaved']);
```

`tests/e2e/relative-position-bias.spec.ts`，related 的断言（Task 4 写的）：

原文：

```ts
  expect(related).toEqual(['absolute-position', 'rope-interpolation']);
```

改成：

```ts
  expect(related).toEqual(['absolute-position', 'rope-interpolation', 'nope-interleaved']);
```

`tests/e2e/relative-position-bias.spec.ts`，模块里的顺序和首页卡片（Task 4 写的）：整个模块的断言搬到 nope-interleaved 的 spec，这里只留自己的位置：

原文：

```ts
  expect(ids).toEqual(['absolute-position', 'relative-position-bias', 'rope', 'rope-interpolation', 'rope-base-length', 'partial-rope']);
  await expect(page.locator('article[data-topic="relative-position-bias"]')).toContainText('6 道面试题 · 含手撕');
  // 首页的「位置编码」卡片：6 个知识点、34 道题
  await page.goto('');
  await expect(page.locator('a[data-module="position-encoding"]')).toContainText('6 个知识点 · 34 题');
```

改成：

```ts
  expect(ids[1]).toBe('relative-position-bias');
  await expect(page.locator('article[data-topic="relative-position-bias"]')).toContainText('6 道面试题 · 含手撕');
```

`README.md`，「联动高亮」那一条里 zero-fsdp 的 key 前面（13a 在这里写了 rope-base-length 的 key）：

原文：

```markdown
；zero-fsdp 的 `param`、`grad`、`optim`
```

改成：

```markdown
；nope-interleaved 的 `layers`（顶上一行和第三行读数，对 `nope_interleaved.py` 里 `nope_layers` 的 return）、`uniform`（柱子和第一行读数，对 `uniform_output` 的 return）、`plain` / `llama4`（按「温度」的档：曲线和第二行读数，各对 `target_weight` 和 `llama4_scale` 的 return）；zero-fsdp 的 `param`、`grad`、`optim`
```

`README.md`，手撕代码清单里 `distributed/zero_fsdp.py` 那一条前面（13a 在这里写了 partial_rope.py）：

原文：

```markdown
、`distributed/zero_fsdp.py`（用 NumPy 模拟多卡
```

改成：

```markdown
、`position-encoding/nope_interleaved.py`（NumPy，可选，nope-interleaved 没有手撕题；Llama 4 里不加位置编码的层、因果 mask 下的均匀注意力、Llama 4 的温度、SSMax、`SWAN-GPT` 的放大 log_a(a + p) 和目标被摊薄后的权重，图里的曲线和读数用 `figure_curve`、`figure_readouts` 算。测试核对 48 层里第 3、7、…、47 层不加位置编码、换层数和间隔也对，均匀注意力的输出是 1/(m + 1)、能读回 m，Llama 4 的温度在 8191 以内是 1、每 8192 个位置跳一级、跳的地方和幅度跟着两个常数变，SSMax 等于 logit 乘上 s·ln T、T 是这一行的 key 数，`SWAN-GPT` 的放大从 1 开始、单调地长，目标的权重和直接算 softmax 一样，守卫的两侧，以及图里的曲线和读数和 `src/lib/nope.ts` 逐个对上）、`distributed/zero_fsdp.py`（用 NumPy 模拟多卡
```

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/nope-interleaved.spec.ts tests/e2e/absolute-position.spec.ts tests/e2e/relative-position-bias.spec.ts tests/e2e/rope.spec.ts tests/e2e/rope-base-length.spec.ts tests/e2e/partial-rope.spec.ts tests/e2e/hybrid-architectures.spec.ts tests/e2e/slider-track.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts tests/e2e/module.spec.ts`
Expected：`127 page(s) built`；0 failed。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/nope-interleaved.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/13b-logs/bak/`，看完 `cp` 回来，再 `cmp`）；最后一条改完恢复以后再 `npm run build` 一次：

- `.viz-svg [data-hl-on] .nox__layer, .viz-svg [data-hl-on] .nox__bar { stroke: none; }` 改成 `.viz-svg [data-hl-on] .nox__layer, .viz-svg [data-hl-on] .nox__bar { stroke-opacity: 1; }`（`src/styles/viz.css`，点亮的小格和柱子都描上 2.5px，连成一片）：`2 failed`
- `.viz-svg [data-hl-on] .nox__layer--nope { fill: var(--link-hl); }` 改成 `.viz-svg [data-hl-on] .nox__layer--nope { fill: var(--accent); }`（`src/styles/viz.css`，点亮时不加位置编码的格子不换颜色）：`2 failed`
- `.viz-svg [data-hl-on] .nox__bar { fill: var(--link-hl); }` 改成 `.viz-svg [data-hl-on] .nox__bar { fill: var(--accent); }`（`src/styles/viz.css`，点亮时柱子不换颜色）：`2 failed`
- `.viz-svg [data-hl-on] .nox__cur { stroke: var(--link-hl); stroke-width: 2.5px; }` 改成 `.viz-svg [data-hl-on] .nox__cur { stroke: var(--link-hl); stroke-width: 1.5px; }`（`src/styles/viz.css`，点亮时框不加粗）：`2 failed`
- `.viz-svg [data-hl-on] .nox__line { stroke: var(--link-hl); stroke-width: 2.5px; }` 改成 `.viz-svg [data-hl-on] .nox__line { stroke: var(--accent); stroke-width: 2.5px; }`（`src/styles/viz.css`，点亮的曲线不换颜色）：`2 failed`
- `.nox__key { opacity: 0.25; }` 改成 `.nox__key { opacity: 1; }`（`src/styles/viz.css`，图例从不变淡）：`2 failed`
- `html[data-hl-active]:not(:has(.nox__layers[data-hl-on], .nox__curves[data-hl-on])) .viz-svg .nox__key` 改成 `html[data-hl-active] .viz-svg .nox__key`（`src/styles/viz.css`，点亮顶上一行或曲线时讲它们的图例也变淡）：`2 failed`
- `.viz-svg .nox__hit, .viz-svg [data-hl-on] .nox__hit {` 改成 `.viz-svg .nox__hit {`（`src/styles/viz.css`，点亮时透明的矩形被描上边）：`2 failed`
- `.viz-svg .nox__hitline, .viz-svg [data-hl-on] .nox__hitline { fill: none; stroke: transparent; stroke-width: 12px;` 改成 `.viz-svg .nox__hitline, .viz-svg [data-hl-on] .nox__hitline { fill: none; stroke: transparent; stroke-width: 4px;`（`src/styles/viz.css`，命中的粗线太细）：`2 failed`
- `.nox__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }` 改成 `.nox__row-read[data-hl-on] { background: transparent; }`（`src/styles/viz.css`，点亮的读数行没有底色）：`2 failed`
- `.nox__line--ref { stroke: var(--viz-muted); stroke-dasharray: 4 3; }` 改成 `.nox__line--ref { stroke: var(--viz-muted); }`（`src/styles/viz.css`，虚线画成实线）：`2 failed`
- `.nox__layer--nope { fill: var(--accent); }` 改成 `.nox__layer--nope { fill: var(--viz-muted); }`（`src/styles/viz.css`，不加位置编码的层和用 RoPE 的一样是灰色）：`2 failed`
- `.viz-svg .nox__layer, .viz-svg .nox__bar, ` 改成 `.viz-svg .nox__bar, `（`src/styles/viz.css`，格子接指针）：`2 failed`
- `return (np.arange(n_layers) + 1) % interval == 0  # @hl:layers` 改成 `return (np.arange(n_layers) + 1) % interval == 0`（`solutions/position-encoding/nope_interleaved.py`，顶上一行的 key 没有挂到代码上）：`4 failed`
- `return 1.0 / (1.0 + (T - 1) * np.exp(-scale * gap))  # @hl:plain` 改成 `return 1.0 / (1.0 + (T - 1) * np.exp(-scale * gap))  # @hl:llama4`（`solutions/position-encoding/nope_interleaved.py`，目标的权重挂错 key）：`2 failed`
- `    # ⚠️ 对角线也要看` 改成 `    # 对角线也要看`（`solutions/position-encoding/nope_interleaved.py`，⚠️ 标记没了）：`2 failed`
- `<NopeExplorer client:visible />` 改成 `<NopeExplorer />`（`src/content/topics/position-encoding/nope-interleaved.mdx`，图不水合）：`8 failed`
- `8192 时 0.649` 改成 `8192 时 0.65`（`src/content/topics/position-encoding/nope-interleaved.mdx`，对比题的读数和图的写法不一样）：`2 failed`
- `order: 7` 改成 `order: 3`（`src/content/topics/position-encoding/nope-interleaved.mdx`，排到模块的中间）：`2 failed`
- `仍然能工作的原因，见「NoPE 与交错 NoPE（iRoPE）：不加位置编码的层」那一页。` 改成 `仍然能工作的原因。`（`src/content/topics/position-encoding/rope.mdx`，rope 不指过来）：`2 failed`
- `作者推测是 Mamba 层提供了隐式的位置信息。不加位置编码的层怎样从因果 mask 得到位置，见「NoPE 与交错 NoPE（iRoPE）：不加位置编码的层」那一页。` 改成 `作者推测是 Mamba 层提供了隐式的位置信息。`（`src/content/topics/architectures/hybrid-architectures.mdx`，hybrid-architectures 不指过来）：`2 failed`

前十三条是 Task 5 的样式（点亮的小格和柱子不描边、点亮时的颜色和线宽、框、图例只在点亮柱子时变淡、透明的矩形没有边、透明粗线的 12px、读数行的底色、虚线、两种层的颜色、格子不接指针），只有真的用指针点亮、在两种主题下查计算样式才抓得住；后八条是本页的解法挂的 key 和 ⚠️ 标记、图的水合、对比题里的读数、本页的 `order`，以及 rope、hybrid-architectures 指过来的两句。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  142 passed (142)`、`Tests  1355 passed (1355)`（和 Task 5 一样）；pytest `1189 passed`（多了 `test_nope_interleaved.py` 的 7 个）；`127 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（没有这个 venv 就跳过）
Expected：`1189 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1742 passed`、`12 skipped`（本页的 spec 6 × 2 个，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 187、对比 109、计算 99、开放 113、手撕 83，共 591 题（手撕和 Task 4 一样，本页没有手撕题）。

Run: `python3 -c 'import re;s=open("dist/index.html",encoding="utf-8").read();t=re.sub(r"<[^>]+>"," ",s);t=re.sub(r"\s+"," ",t);[print(m) for m in re.findall(r"(位置编码|手撕代码) (\d+ 个知识点 · \d+ 题|待补充)",t)]'`
Expected：`('位置编码', '7 个知识点 · 40 题')`、`('手撕代码', '103 个知识点 · 88 题')`（本页有「手撕」一节，算进「手撕代码」的知识点数；没有手撕题，题数不变）。

Run: `command grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少\|乘以\|单作者\|省.*倍\|慢.*倍" src/content/topics/position-encoding/nope-interleaved.mdx solutions/position-encoding/nope_interleaved.py solutions/position-encoding/test_nope_interleaved.py tests/e2e/nope-interleaved.spec.ts`
Expected：没有输出。

Run: `command grep -n '@step:[0-9]* .*：' solutions/position-encoding/nope_interleaved.py`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里，`papers` 里的每一篇正文都引到了，2026 年 6 月以后的 id 只出现在答案里：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))))' src/content/topics/position-encoding/nope-interleaved.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' src/content/topics/position-encoding/nope-interleaved.mdx
```

Expected：`nope-interleaved.mdx [] []`，第二行 `[]`。

每句话最多一个全角冒号：

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/position-encoding/nope-interleaved.mdx src/content/topics/position-encoding/rope.mdx src/content/topics/position-encoding/absolute-position.mdx`
Expected：没有输出（加的两句各引了一个带冒号的标题，句子里没有别的全角冒号）。

Run: `python3 .superpowers/sdd/10c-logs/colons.py src/content/topics/architectures/hybrid-architectures.mdx | wc -l`
Expected：`5`，和改之前一样（这 5 句是这一页原来就有的，本任务加的一句不在其中；改之前先跑一次记下来）。

- [ ] **Step 12: 量公式、代码块和图**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（用 `lsof -nP -t -iTCP:4399 -sTCP:LISTEN` 找到监听的 PID，`ps -o command= -p <PID>` 确认是本仓库的 `astro preview`）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs position-encoding/nope-interleaved/ position-encoding/rope/ position-encoding/absolute-position/ position-encoding/relative-position-bias/ position-encoding/rope-base-length/ position-encoding/partial-rope/ architectures/hybrid-architectures/; done`
Expected：两种配色一样。本页 `tables=[] displays=3 cut=0 minDisplaySlack=455 pageOverflow=0`，390 下 `pageOverflow=0 scrollingDisplays=0`。别的六页和改之前一样：rope 445px、absolute-position 450px、relative-position-bias 475px、rope-base-length 441px、hybrid-architectures 461px（这五页 `tables=[]`），partial-rope 的表 `{"cw":760,"nat":663,"slack":97}`、公式 461px；都是 `cut=0 pageOverflow=0`，390 下都是 `pageOverflow=0 scrollingDisplays=0`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs position-encoding/nope-interleaved/ position-encoding/rope-base-length/ position-encoding/partial-rope/ architectures/hybrid-architectures/ position-encoding/`
Expected：1280 下五页都是 `scrollingPre=[] scrollingAc=[]`。390 下本页的 AnnotatedCode 在自己的框里多出 301px（本页没有手撕题，答案里没有代码块），rope-base-length 的 AnnotatedCode 多出 301px、partial-rope 的 321px，不算问题（D62）；hybrid-architectures 和模块页是 `scrollingPre=[] scrollingAc=[]`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/13b-logs/slack390.mjs position-encoding/nope-interleaved/ architectures/hybrid-architectures/`
Expected：`[390] position-encoding/nope-interleaved/ displays=3 min390=45` 和 `[390] architectures/hybrid-architectures/ displays=4 min390=51`，没有 `LOW` 行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/13b-logs/svgfit.mjs figure.viz-explorable position-encoding/nope-interleaved/`
Expected：`[1280] position-encoding/nope-interleaved/ texts=27 pageOverflow=0 svgWidth=704` 和 `[390] position-encoding/nope-interleaved/ texts=27 pageOverflow=0 svgWidth=294`，下面没有别的行。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/13b-logs/sliderw.mjs position-encoding/nope-interleaved/`（十种宽度下两条滑块轨道的宽度和名字的高度）
Expected：「位置 m」和「温度」390 下都是 320px、480 下 410px、600 下 256px；601 下 407 和 423px、700 下 506 和 522px；800、900、1280、1600 下 232 和 248px；1024 下 220 和 236px。两条的名字高度都是 23px（一行）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/13b-logs/scripts/acwide.mjs position-encoding/nope-interleaved/`（1280 下 AnnotatedCode 里离框的右边不到 40px 的行）
Expected：一个代码框，`"cw": 758`、`"sw": 758`、`"wide": []`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍：顶上一行 48 格，每 4 格的第 4 格是主色、其余是灰色；左边 64 根柱子从 1 往下越来越矮、两两不同，位置 $m$ 那根有框；右边的虚线从左上往右下落到接近 0，「不调」时实线和虚线重合，切到「Llama 4」以后实线从 8192 那条竖的虚线起高出来、到 $2^{24}$ 还在 0.3 以上；指着代码里挂了 key 的四行，图里对应的顶上一行、柱子、曲线或读数亮起来（`plain`、`llama4` 只在选中那一档时亮），指着顶上一行、柱子或曲线，对应的代码亮；点亮时小格和柱子不描边，图例只在柱子点亮时变淡；390 下两个滑块各占一行，名字都只占一行，读数不出框。「推导」一节的式子在 390 下不滚动；「手撕」一节的代码块只显示 region 里的六个函数，没有手撕题。absolute-position、relative-position-bias、rope-base-length、partial-rope 的「相关」里有本页；rope 的 `rope-relative`、absolute-position 的 `abspos-why` 和 hybrid-architectures 讲位置信息的那一条末尾链到本页；模块页上本页排最后，首页「位置编码」卡片写着 7 个知识点、40 题。

- [ ] **Step 14: 提交**

```bash
git add solutions/position-encoding/nope_interleaved.py solutions/position-encoding/test_nope_interleaved.py src/content/topics/position-encoding/nope-interleaved.mdx tests/e2e/nope-interleaved.spec.ts src/content/topics/position-encoding/absolute-position.mdx src/content/topics/position-encoding/relative-position-bias.mdx src/content/topics/position-encoding/rope-base-length.mdx src/content/topics/position-encoding/partial-rope.mdx src/content/topics/position-encoding/rope.mdx src/content/topics/architectures/hybrid-architectures.mdx tests/e2e/partial-rope.spec.ts tests/e2e/rope-base-length.spec.ts tests/e2e/absolute-position.spec.ts tests/e2e/relative-position-bias.spec.ts README.md
git commit -m "feat: nope-interleaved topic, the seventh and last page of the position-encoding module, with why a causal model without positions still knows the order (2203.16634's NoPos at 125M to 1.3B on the Pile close to learned and ALiBi, its masked language model failing at a perplexity of 147.18, 2305.19466's theorem 1 with appendix C.1's 1/t construction and theorem 2, both existence results, and 2501.00073's alternative read with its own caveats), how far it extrapolates and why the logits need scaling (2404.12224's 20 percent against RoPE's 10 at 1.1B and 2048, a uniform 1.2 to reach 4K, 704 per-head scales fine-tuned to 16K and still behind YaRN), Llama 4 Scout as transformers v5.27.1 sets it (no_rope_layer_interval 4, so layers 3, 7, ..., 47 from 0 take no positions and see the whole context, the other 36 use RoPE in 8192-token chunks with q and k normalised, and the query of the NoPE layers at position p multiplied by 1 + 0.1 ln(1 + floor((p + 1)/8192)), 1.069 at 8191, 1.283 at 131071 and 1.486 at 2^20 - 1), Meta's blog naming iRoPE without a ratio, SSMax's T^s base (2501.19399 eq. 2 and 11) and the 1 to 3 interleaving of RNope-SWA (2501.18795, window 4096) and SWAN-GPT (2504.08719, window 512, log_a(a + p) with a = 362), Gemma 3 interleaving local and global layers that all use RoPE; NopeExplorer in the figure section with a warning that the right panel is a 示意, the figure-anchored 对比 of plain softmax and Llama 4's temperature (0.497 and 0.649 at 8192, 0.008 and 0.380 at 2^20, 0.000 and 0.316 at 2^24), the derivation with every symbol defined, window papers only in answers (2609.09085, 2609.38109, 2609.38530, 2611.40623, 2612.18111), and an optional NumPy solution without a 手撕 question (nope_layers, uniform_output, llama4_scale, ssmax, swan_scale and target_weight in the region, figure_curve and figure_readouts outside it), tested on both Pythons (the layers with the count and interval varied, the uniform output computed through the causal softmax and read back to m, Llama 4's steps with both constants varied, SSMax against the logits times s ln T with T the row's own key count, SWAN-GPT's factor from 1 and increasing, the target's weight against a direct softmax, the guards on both sides and the figure's curves and readouts equal to src/lib/nope.ts) and E2E, whose theme test points for real at the strip, the bars and the curve's hit line in both themes; absolute-position, relative-position-bias, rope-base-length and partial-rope list it as related, rope's rope-relative, absolute-position's abspos-why and hybrid-architectures' note on positions point to it, relative-position-bias's spec only pins its own place and this page's spec pins the module's order (7 pages) and home card (40 questions), README lists the solution and the keys (Vitest 142 files / 1355, pytest 1189, 127 pages)"
```

---

## 依赖已有页面的原文

下面 20 条原文在本计划开始以前就在分支上（重放的基线 `e8a091c`），一共用 23 次（第 1、8、9 条各用两次，见各条）；另外 9 处「原文」锚在本计划前面的任务写的行上（Task 4 改 absolute-position 的 `related` 和它的 spec 的两处，Task 6 改 absolute-position、relative-position-bias 的 `related`、absolute-position 的一句和两页 spec 的三处），不在这里，执行时前面的任务被审核改过的话，按改过的样子复核。
- **18 条在 13a 写的或改过的文件上，执行前要复核**：rope 的三处（`related`、「直觉」的括号、`rope-relative` 的一句；前两处是 13a 的 Task 6 写的），rope-interpolation 的两处，rope-base-length、partial-rope 的 `related`，partial-rope 的 spec 的四处，rope-base-length 的 spec 的一处，README 三个清单里的六处。规划时的基线是 13a 的计划在核对和审核**以前**重放出来的树，13a 合并以前这些文件还会改。
- 其余 2 条在以前的批次写的页面上：chat-template「推导」一节的一句、hybrid-architectures「**位置信息。**」那一条（两页都是 `reviewed: false`）。

规划时在重放的基线（`e8a091c` 的副本）上逐条确认过，20 行都打印 `1`；也用只读的 `git show` 在真仓库的 `main`（12c 合并以后）和正在实施的 `plan-13a-rope` 上查过：13a 以前就有的 9 条（第 1、4、8、9、12、15、16、19、20 条）在两边都打印 `1`，13a 新写的 11 条在 `plan-13a-rope` 上也都打印 `1`（规划结束时再查了一次，分支在 `e5ef4b5`，13a 的 Task 6 审核以后，20 条都是 `1`）。开始前在本分支上再跑一遍，每行都应该打印 `1`；有不是 `1` 的，按那一条的「找不到时」处理，处理完在那个任务的提交说明里不用另写。

1. Task 1 和 Task 3，`README.md`，图组件清单里 `RopeExplorer` 那一条的开头（`  - \`RopeExplorer\`（rope）：Explorable，拖动 query 位置 m 和 key 位置 n；`），Task 1 在它前面插 `AbsPosExplorer`，Task 3 在它前面（`AbsPosExplorer` 后面）插 `RelBiasExplorer`。找不到时：这一条被别的计划改过：在同一个清单里找到 `RopeExplorer` 那一条，照「改成」把新条目插在它前面，别的条目不动。
2. Task 2，`src/content/topics/position-encoding/rope.mdx`，`related` 的末尾加 absolute-position（共 5 个）。这一行是 13a 的 Task 6 写的。找不到时：这一行变了（13a 的审核或别的计划给这一页改过 `related`）：在现有的列表末尾加上 `absolute-position`，别的不动；加完超过 8 个时停下来问控制方。
3. Task 2，`src/content/topics/position-encoding/rope.mdx`，「直觉」一节第二段讲 sinusoidal 的括号，改成指向本计划的页面。这一句是 13a 的 Task 6 写的。找不到时：这句被改写了：在「直觉」一节里找到讲原始 Transformer 加 sinusoidal 或可学习位置嵌入的那一句，把「改成」里的「见「绝对位置编码：sinusoidal 与可学习的位置嵌入」那一页」接在括号里；找不到这句时停下来问控制方，不要另找地方。Task 2 的 spec 钉着改完以后的括号，跟着这一句写。
4. Task 2，`src/content/topics/sft-peft/chat-template.mdx`，「推导」一节「打包为什么和单独算一样」那一段里 Krell 等的括号。找不到时：这句被改写了：把「改成」里的指针接在同一段讲位置编号从 0 重新数的那一句的末尾；找不到这一段时停下来问控制方。Task 2 的 spec 钉着改完以后的那一句。
5. Task 2，`tests/e2e/partial-rope.spec.ts`，最后一个测试的名字的末尾。13a 的 Task 5 写的。找不到时：这个测试的名字变了：把名字里说「本模块到目前为止的最后一页」的部分换成「改成」里的说法，别的不动。
6. Task 2，`tests/e2e/partial-rope.spec.ts`，模块页的顺序（改成只查 partial-rope 排在 rope-base-length 后面）。找不到时：这一行变了：把查整个模块顺序的那一行换成「改成」那一行。
7. Task 2，`tests/e2e/partial-rope.spec.ts`，首页卡片的三行（删掉，由本计划的 spec 查）。找不到时：这三行变了（13a 改了题数）：删掉 partial-rope 的 spec 里查首页「位置编码」卡片的那几行，题数照 13a 合并以后的数在本计划的 spec 里平移（见「预期的数字」）。
8. Task 2 和 Task 4，`README.md`，「联动高亮」那一条里 rope 的两个 key（`rope 的 \`freq\`（每对维度的频率）`）前面：Task 2 插 absolute-position 的三个 key，Task 4 插 relative-position-bias 的四个 key（接在 Task 2 那一段后面）。找不到时：这一条被别的计划改过：在同一个清单里找到 rope 的 key，照「改成」把新的一段插在它前面，别的条目不动。
9. Task 2 和 Task 4，`README.md`，手撕代码清单里 `position-encoding/rope.py`（PyTorch）那一条前面：Task 2 插 `absolute_position.py`，Task 4 插 `relative_position_bias.py`（接在 Task 2 那一条后面）。找不到时：这一条被别的计划改过：在同一个清单里找到 `rope.py` 那一条，照「改成」把新条目插在它前面，别的条目不动。
10. Task 4，`src/content/topics/position-encoding/rope-interpolation.mdx`，`related` 的末尾加 relative-position-bias（共 4 个）。13a 写的。找不到时：这一行变了：在现有的列表末尾加上 `relative-position-bias`，别的不动；加完超过 8 个时停下来问控制方。
11. Task 4，`src/content/topics/position-encoding/rope-interpolation.mdx`，讲 2611.31113 的那条追问的最后一句后面接一句指针。13a 写的。找不到时：这句被改写或删掉了：把「改成」里新加的一句接在同一条追问的末尾；找不到讲 2611.31113 的追问时，接在 rope-interpolation 讲 YaRN 温度的那道题的答案末尾，并告诉控制方。Task 4 的 spec 钉着新加的那一句。
12. Task 5，`README.md`，图组件清单里 `ZeroShards` 那一条前面（13a 在它前面加了 `RopeBaseExplorer`），插 `NopeExplorer`。找不到时：这一条被别的计划改过：在同一个清单里找到 position-encoding 的最后一个图组件（13a 以后是 `RopeBaseExplorer`），把新条目接在它后面。
13. Task 6，`src/content/topics/position-encoding/rope-base-length.mdx`，`related` 的末尾加 nope-interleaved（共 3 个）。13a 写的。找不到时：在现有的列表末尾加上 `nope-interleaved`，别的不动；加完超过 8 个时停下来问控制方。
14. Task 6，`src/content/topics/position-encoding/partial-rope.mdx`，`related` 的末尾加 nope-interleaved（共 3 个）。13a 写的。找不到时：同上一条。
15. Task 6，`src/content/topics/position-encoding/rope.mdx`，`rope-relative` 的答案里讲 NoPE 的 decoder 仍然能工作的那一句，句号前面加指针。13a 升级过这一页，这一句没改。找不到时：这句被改写或删掉了：把「改成」里的指针接在 rope 的答案里讲不加位置编码的 decoder 的那一句末尾；找不到时停下来问控制方，不要另找地方。Task 6 的 spec 钉着改完以后的那一句。
16. Task 6，`src/content/topics/architectures/hybrid-architectures.mdx`，「**位置信息。**」那一条的末尾（Mamba 层提供隐式位置信息的那一句后面）接一句指针。找不到时：这句被改写了：把「改成」里新加的一句接在「**位置信息。**」那一条的末尾；找不到这一条时停下来问控制方。Task 6 的 spec 钉着新加的那一句。
17. Task 6，`tests/e2e/partial-rope.spec.ts`，`related` 的断言。13a 写的。找不到时：照 partial-rope 的 MDX 现在的 `related` 写断言（顺序和 MDX 一样）。
18. Task 6，`tests/e2e/rope-base-length.spec.ts`，`related` 的断言。13a 写的。找不到时：同上一条，照 rope-base-length 的 MDX。
19. Task 6，`README.md`，「联动高亮」那一条里 zero-fsdp 的 key 前面（13a 在这里写了 rope-base-length 的 key），插 nope-interleaved 的四个 key。找不到时：在同一个清单里找到 position-encoding 的最后一页的 key，把新的一段接在它后面。
20. Task 6，`README.md`，手撕代码清单里 `distributed/zero_fsdp.py` 那一条前面（13a 在这里写了 `partial_rope.py`），插 `nope_interleaved.py`。找不到时：在同一个清单里找到 position-encoding 的最后一个解法，把新条目接在它后面。

检查命令（在仓库根目录跑，每行都应该打印 `1`，顺序和上面的编号一样）：

```bash
command grep -cF '  - `RopeExplorer`（rope）：Explorable，拖动 query 位置 m 和 key 位置 n；' README.md
command grep -cxF 'related: [attention-variants, attention-basics, rope-interpolation, partial-rope]' src/content/topics/position-encoding/rope.mdx
command grep -cF '（1706.03762 的 sinusoidal，或者可学习的位置嵌入）' src/content/topics/position-encoding/rope.mdx
command grep -cF '（Krell 等的 `BERT`，测试里的小模型）' src/content/topics/sft-peft/chat-template.mdx
command grep -cF "and it is the last page of the module so far'" tests/e2e/partial-rope.spec.ts
command grep -cxF "  expect(ids).toEqual(['rope', 'rope-interpolation', 'rope-base-length', 'partial-rope']);" tests/e2e/partial-rope.spec.ts
python3 -c 'print(open("tests/e2e/partial-rope.spec.ts", encoding="utf-8").read().count("  // 首页的「位置编码」卡片：4 个知识点、23 道题\n  await page.goto(\x27\x27);\n  await expect(page.locator(\x27a[data-module=\"position-encoding\"]\x27)).toContainText(\x274 个知识点 · 23 题\x27);\n"))'
command grep -cF 'rope 的 `freq`（每对维度的频率）' README.md
command grep -cF '、`position-encoding/rope.py`（PyTorch' README.md
command grep -cxF 'related: [rope, rope-base-length, partial-rope]' src/content/topics/position-encoding/rope-interpolation.mdx
command grep -cF '；它建议报告扩展结果时用调好的温度。' src/content/topics/position-encoding/rope-interpolation.mdx
command grep -cF '  - `ZeroShards`（zero-fsdp 的 Compare 面板，静态）：' README.md
command grep -cxF 'related: [rope-interpolation, mid-training-annealing]' src/content/topics/position-encoding/rope-base-length.mdx
command grep -cxF 'related: [rope, rope-interpolation]' src/content/topics/position-encoding/partial-rope.mdx
command grep -cF '这也是不加位置编码（NoPE）的 decoder 仍然能工作的原因。' src/content/topics/position-encoding/rope.mdx
command grep -cF '作者推测是 Mamba 层提供了隐式的位置信息。' src/content/topics/architectures/hybrid-architectures.mdx
command grep -cxF "  expect(related).toEqual(['rope', 'rope-interpolation']);" tests/e2e/partial-rope.spec.ts
command grep -cxF "  expect(related).toEqual(['rope-interpolation', 'mid-training-annealing']);" tests/e2e/rope-base-length.spec.ts
command grep -cF '；zero-fsdp 的 `param`、`grad`、`optim`' README.md
command grep -cF '、`distributed/zero_fsdp.py`（用 NumPy 模拟多卡' README.md
```

## Self-review

- **brief 的覆盖：** 三页新页（absolute-position、relative-position-bias、nope-interleaved），order 1、2、7，新题 5 + 6 + 6 = 17 道，题目 id 前缀 `abspos-`、`relbias-`、`nope-`，每页一道对比题、对着本页的图；三张 Explorable（`AbsPosExplorer`、`RelBiasExplorer`、`NopeExplorer`）的数都在 `src/lib/` 里精确算出，玩具（随机投影、T5 每个桶的偏置、目标的 logit 高 9）的图注和说明写「示意」；必做的 `absolute_position.py`、`relative_position_bias.py`（NumPy，各有一道手撕题），nope-interleaved 的 `nope_interleaved.py` 是可选解法、没有手撕题；`related` 都不超过 8 个、都是双向的，rope、rope-interpolation、rope-base-length、partial-rope、chat-template、hybrid-architectures 的指针加在正文或答案里；不登记 ALiBi、NoPE、iRoPE；`reviewed: true` 的四页不动；窗口以后的 9 篇论文只在答案的「**追问」段落里；「13b 决定」接在 `batch1-conventions.md` 的末尾。
- **13a 审核的教训：** 逐条对过（Design decision 9）：版本号每次出现都写（页面、README、提交说明、代码注释、计划的文字，`transformers` v5.27.1、FlashAttention v2.4.0、llama-models v0.2.0）；「在图上看」的走法换下一个读数以前把滑块拖回去；「越……越……」在同桶、同值的地方加限定；三张图的 aria-label 和说明在单元测试里整句钉住；速览的三个 stats 和 `#overview` 里没有窗口以后的 id 由 E2E 钉住；「记号」定义了正文、keyPoints 和「推导」用到的每个符号；倍数照「是它的 x 倍」「乘上」写，完整检查的 `command grep` 加了「乘以」「单作者」「省……倍」「慢……倍」。
- **变异检查：** 单元测试 Task 1、3、5 各 62、66、83 条，pytest Task 2、4、6 各 32、34、32 条，E2E Task 2、4、6 各 15、17、21 条，每条写了改哪一行、应该看到几个失败。每张清单都在演练树上逐条跑过（改了测试以后整张重跑），失败的个数和清单一致；Task 4 的 pytest 里有 2 条是等价的变异（第 11、18 条，0 个失败，清单里写了为什么等价），其余都被抓住。
- **没有占位：** 每一步的代码、命令和预期输出都写全了；三个新页面、三个解法和它们的测试、三个组件、三个库文件和单元测试、三个 spec、三段 CSS 都是演练树上的文件原样贴进来的。
- **名字一致：** Task 1、3、5 的 Interfaces 里的函数名、`data-v`、联动 key 和 Task 2、4、6 的 spec、页面、`@hl` 一致（演练时每个任务的 E2E 都过了）；三个 Python 孪生的读数和守卫和 TypeScript 的逐个相同（单元测试和 pytest 钉的是同一组数、同一句报错）。
- **演练时改过的地方（都已经在上面的文字里）：** 全站给点亮的矩形描 2.5px 的规则让热图的小格、64 根柱子和 48 层的小格连成一片，三段 CSS 各加 `stroke: none`；图例在它讲的那一组点亮时不能变淡，AbsPosExplorer 和 NopeExplorer 的两段 CSS 改成只在点亮别的组时变淡（RelBiasExplorer 没有图例），E2E 用真的指针逐组查；竖的虚线和曲线的透明粗线 Playwright 点不中，spec 里算出线上一点再 `elementFromPoint`（`pointAtLine`、`pointAtCurve`）；RelBiasExplorer 的桶起点短线和刻度的字压在一起（E2E 查出来），刻度往下挪；relative-position-bias 有两个式子 390 下比框宽，拆成 `aligned`；NopeExplorer 的层号守卫和位置守卫各写了两遍，单行的变异改不到其中一个，抽成 `checkLayer`、`checkPos`；Task 5 的变异清单加了两条（温度放错一边、拿固定长度代替 $T$）；nope-interleaved 的 spec 里残留的「n = 8192」改成 $T$（完整的 E2E 查出来），README、测试名和页面里的 $n$ 都统一成 $T$；`transformers` 没写版本的地方（页面、README、提交说明、代码注释、计划的文字）都补上 v5.27.1；AbsPosExplorer 和 NopeExplorer 的 CSS 里讲图例的旧注释删掉。最后的测量查出 relative-position-bias 的 T5 分桶式和 ALiBi 的式子在 390 下只剩 8px 和 10px，改成先写 $b(n)$ 再写 $\rho(n)$（「记号」加上这两个符号）、把 $m\cdot$ 放在第一行，余量变成 67px 和 65px；absolute-position、relative-position-bias 的 AnnotatedCode 里有三行报错的守卫离框的右边只有 33px，不滚动，照实写进预期输出。
- **重放：** 计划写完以后，在 `e8a091c` 的一份新副本（从 `12c-logs/bundles/p12c-cmp-amended.bundle` 克隆，再取 `13a-logs/bundles/plan-13a-replay.bundle`）上只按本计划的文字逐个任务重放（`.superpowers/sdd/13b-logs/replay.py`）：6 个任务都干净地提交（Task 1 到 6 依次是 `1e06765`、`98ba4bc`、`7b025cf`、`1a736f2`、`6196f9a`、`373adce`），每个任务的「原文」都正好用上、没有剩下的。每个任务后的检查都和「预期的数字」一致：typecheck 都是 0；Vitest 140/1319、140/1319、141/1338、141/1338、142/1355、142/1355；pytest 1159、1171、1171、1182、1182、1189（两种 Python 一样）；124、125、125、126、126、127 页；题库 574、579、579、585、585、591；卡片 位置编码 4 · 23、5 · 28、5 · 28、6 · 34、6 · 34、7 · 40，手撕代码 100 · 86、101 · 87、101 · 87、102 · 88、102 · 88、103 · 88。Task 6 以后的 E2E 是 1742 passed、12 skipped（Task 1–5 的 E2E 数在演练树上逐个任务跑过，1700、1714、1714、1728、1728）。重放的最终的树和演练树逐个文件一样（`diff -rq`，不算 `node_modules`、`dist`、`.git`）；宽度和滑块轨道在演练树最后的样子上量的（4397 端口，亮暗两种）。6 个 format-patch 在 `.superpowers/sdd/13b-logs/bundles/replay-patches/`，bundle 是 `.superpowers/sdd/13b-logs/bundles/plan-13b-replay.bundle`（需要 `e8a091c`）；20 条检查命令在重放的基线上都打印 `1`。
