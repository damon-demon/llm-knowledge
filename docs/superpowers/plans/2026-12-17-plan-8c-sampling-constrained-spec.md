# Plan 8c：采样策略、Constrained decoding、投机解码、Medusa / EAGLE / MTP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 5 批（inference 模块，D61）的第三份计划。8a 写了 order 1–3（prefill-decode、flash-attention、paged-attention），8b 写了 order 4–7（continuous-batching、prefix-caching、kv-tiered-cache、pd-disaggregation）；8c 接着写 order 8–11 的四页：采样策略、constrained decoding、投机解码、Medusa / EAGLE / MTP，共 21 题。另外按前沿文件 D 节之后「8c」一条，从第 3 批的 self-consistency、第 4 批的 diffusion-lm 和 8a 的 prefill-decode 各加一句指过来（没有 `reviewed: true` 的页面被改）。

本计划登记三个缩写：`JSON`（`topic: 'constrained-decoding'`，Task 4）、`MTP`、`EAGLE`（`topic: 'medusa-eagle-mtp'`，Task 8）。做完以后 inference 模块有 11 个知识点、58 道题。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「8c 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-17-plan-8c-sampling-constrained-spec.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `sampling-strategies`（采样策略：temperature、top-k、top-p 与 min-p） | 8 | Explorable（`SamplingExplorer`，示意）：12 个候选 token 的玩具 logits，尖锐（「床前明月」后面）和平坦（「今天心情很」后面）两个预设；滑块是温度、top-k、top-p、min-p，按温度 → top-k → top-p → min-p 的顺序（Hugging Face transformers 的顺序）；每个 token 两根柱（只除以温度的概率、截断并重新归一化以后的概率），截断线和截掉的标记；读数是熵、每一步之后剩几个 | 必做，NumPy：`sampling_strategies.py`（`softmax`、`apply_temperature`、`top_k_filter`、`top_p_filter`、`min_p_filter`、`sampling_probs`、`sample`） | 5 |
| `constrained-decoding`（Constrained decoding 与结构化输出） | 9 | Stepper（`ConstrainedStepper`，5 步，示意）：玩具语法「{"n":」后接数字再接「}」，按字符走的确定有限自动机（8 个状态），10 个 token 的词表。① 解码前建好的索引；② mask 作用到 logits；③ 逐个解码，多字符 token 跨状态；④ jump-forward 和重新分词；⑤ 逐步 mask 造成的分布扭曲（0.75 / 0.25 对条件分布 0.625 / 0.375） | 必做，纯 Python：`constrained_decoding.py`（`step`、`walk`、`build_token_index`、`masked_probs`、`forced_text`、`retokenize`、`constrained_greedy`） | 5 |
| `speculative-decoding`（投机解码：draft–verify 与无损的拒绝采样） | 10 | Explorable（`SpecDecodeExplorer`，示意）：滑块是接受率 α、草稿长度 γ、草稿写一个 token 的相对时间 c；横轴 γ = 1 到 8，柱是每轮平均写出的 token 数 τ，折线是相对逐个解码的加速 τ / (γc + 1)，圈是最好的 γ；假设每个位置的接受相互独立、概率相同（2211.17192 §3.1） | 必做，NumPy：`speculative_decoding.py`（`residual_distribution`、`verify`、`speculative_step`、`generate`、`acceptance_rate`、`expected_tokens`、`speedup`、`best_gamma`） | 6 |
| `medusa-eagle-mtp`（Medusa、EAGLE 与 MTP：自带的草稿头） | 11 | Compare（`DraftHeadsPanel`，四个面板，示意）：目标模型上一轮在位置 t+1 写出「很」，独立草稿模型、Medusa、EAGLE、MTP 给位置 t+2、t+3 出草稿：各读什么、草稿之间有没有依赖、一轮串行跑几次、Medusa 的 4 条候选路径；维度表 4 行 × 5 列（额外参数、训练、草稿自回归、无损、代表加速） | 选做，NumPy：`medusa_eagle_mtp.py`（`candidate_tree`、`tree_attention_mask`、`verify_tree_greedy`） | 5 |

**Architecture:**
- **Task 1、3、5、7 是四张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `SamplingExplorer`、`SpecDecodeExplorer` 是 Explorable（`client:visible`），画图的是命名导出的 `SamplingPlot({ preset, settings })`、`SpecDecodePlot({ alpha, gamma, c })`；`ConstrainedStepper` 是 Stepper（`client:visible`），画图的是命名导出的 `ConstrainedFigure({ step })`；单元测试直接渲染这三个，不经过滑块和按钮。`DraftHeadsPanel` 是 Compare 面板里的静态组件（构建时渲染，不加 `client:` 指令），按 `kind` 画一个面板。`SamplingExplorer`、`ConstrainedStepper` 的 softmax 和熵用已有的 `src/lib/attention.ts`。
- **Task 2、4、6、8 各写一个知识点：** 解法和 pytest（`solutions/inference/`，8a 已经建了这个目录）、内容（MDX，`src/content/topics/inference/`）、E2E，以及已有页面的指向和 `related`。代码里带 `@hl` 的行和图联动。四个解法互不 import（`constrained_decoding.py` 只用 `math`，其余三个用 NumPy）。
- **模块从 7 页变成 11 页：** 模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算，不用改；8a、8b 的 spec 里没有写死「模块页有几张卡片」的断言要改（8b 已经改成只看前几张），只有 `tests/e2e/prefill-decode.spec.ts` 的 `#related a` 个数跟着改（Task 6）。
- **已有页面只加指向、改 `related`：** 一共 35 处「原文 / 改成」。
  - 21 处的原文在 8c 开始以前就在 `main` 上，锚在 11 个位置上：README 的三个固定位置（图组件清单、联动 key 清单、现有的解法）各用 4 次，`src/data/glossary.ts` 的词条列表末尾用 2 次，self-consistency 的一句和 `related`、prefill-decode 的一句（8a 的页）和 `related`（8b 改过的行）、`tests/e2e/prefill-decode.spec.ts` 的一行（8b 改过的行）、diffusion-lm 的一句和 `related` 各用 1 次。
  - 另外 14 处的原文是本计划前面的任务写的（Task 2、4、6 写的页面和 spec，Task 4、6、8 改）。
  - 前一类在末尾「依赖已有页面的原文」一节逐条列出，每条都给了对不上时怎么办；8a 页面上的那一句只锚最短的一小段，标「8a 页面，执行前要复核」，8b 改过的两行标「8b 页面，执行前要复核」。`src/styles/viz.css` 另有 4 处「末尾追加」（Task 1、3、5、7），不用原文。
- **缩写和 `related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改；反向链接排在新页面写好以后。前面的页面指向后面的页面（sampling-strategies → constrained-decoding、speculative-decoding，constrained-decoding → speculative-decoding，speculative-decoding → medusa-eagle-mtp）在后面那一页的任务里加。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy（已有的依赖）。`constrained_decoding.py` 是纯 Python。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 inference 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable、Stepper）、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch5-frontier.md`。相关的条目：
  - A 节：A8 sampling-strategies、A9 constrained-decoding、A10 speculative-decoding、A11 medusa-eagle-mtp，以及它们引用的 B、C 条目（DSpark、Windowed-MTP、XPress、DForkTree、Grammar-as-a-Drafter、La Rosa 的 2609.15476 等）。
  - D 节：表格的第 8–11 行和表格之后的说明（8c 的反向链接、建议的 `related`、题目 id 前缀 `sampling-`、`constrained-`、`spec-dec-`、`draft-heads-`、解法文件名、E11 可建性核对里每页可用的论文、要核对的 [记忆] 条目）。
  - E 节（D61：全部按建议执行）：E4、E10（已有页面只加一句）、E5（缩写）、E11、E15（2026 年 6 月以后的论文只放面试追问）、E12（对比题）、E13（示意数据）。
- 第 1 批约定和 5a–8b 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5c 审核后确认的事实」里的公式宽度规则、「6a」到「7c 审核后确认的事实」、「8a 决定」「8a 审核后确认的事实（8b 起照用）」「8b 决定」，以及控制方在 8b 合并时追加的「8b 审核后确认的事实（8c 起照用）」）。
- 上一份计划：`docs/superpowers/plans/2026-12-17-plan-8b-batching-caching-pd.md`，格式和检查顺序与本计划一样。
- 内容范例：`src/content/topics/inference/prefill-decode.mdx`（Explorable）、`src/content/topics/inference/prefix-caching.mdx`（Stepper）、`src/content/topics/inference/pd-disaggregation.mdx`（Compare + 维度表）、`src/components/viz/PrefillDecodeExplorer.tsx`（Explorable 的写法）、`src/components/viz/RadixCacheStepper.tsx`（Stepper 的写法）、`src/components/viz/PdTimelinePanel.tsx`（Compare 面板的写法）、`src/components/compare/Compare.astro`。

**前置条件和分支：** 8b（`plan-8b-batching-caching-pd` 分支上的 8 个任务和审核修正）已经合进 `main`（`78af3a2`）；本计划提交在 `plan-8c-sampling-constrained-spec` 分支上（控制方从 `main` 建），执行也在这个分支上。计划作者演练和重放用的 base 就是 `78af3a2`。开始前确认：

```bash
git switch plan-8c-sampling-constrained-spec
test -f docs/superpowers/plans/2026-12-17-plan-8c-sampling-constrained-spec.md && test -f docs/superpowers/plans/2026-12-17-plan-8b-batching-caching-pd.md && test ! -e src/content/topics/inference/sampling-strategies.mdx && test ! -e src/content/topics/inference/constrained-decoding.mdx && test ! -e src/content/topics/inference/speculative-decoding.mdx && test ! -e src/content/topics/inference/medusa-eagle-mtp.mdx && test ! -e solutions/inference/sampling_strategies.py && grep -q "^title: Self-consistency 与投票聚合$" src/content/topics/reasoning/self-consistency.mdx && grep -q "^title: Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT$" src/content/topics/inference/prefill-decode.mdx && grep -q "^title: Diffusion 语言模型：masked diffusion、LLaDA 与 block diffusion$" src/content/topics/architectures/diffusion-lm.mdx && grep -q "^title: Continuous batching：迭代级调度与 chunked prefill$" src/content/topics/inference/continuous-batching.mdx && grep -q "^title: SDPA 与 causal mask$" src/content/topics/transformer/attention-basics.mdx && grep -q "^title: Best-of-N、PRM 引导的 beam search 与 MCTS$" src/content/topics/reasoning/bon-beam-mcts.mdx && grep -q "^export function softmax" src/lib/attention.ts && grep -q "^export function entropy" src/lib/attention.ts && ! grep -q "term: 'JSON'\|term: 'MTP'\|term: 'EAGLE'" src/data/glossary.ts && [ "$(grep -c 'smp\|cdx\|sdx\|dhx' src/styles/viz.css)" = 0 ] && echo "ready for plan 8c"
```

Expected：打印 `ready for plan 8c`。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：四页各一道（E12）。** `draft-heads-compare` 是 Compare 页的，比的是图里四个面板和维度表；`sampling-compare`（Explorable：两个预设、温度 1 和 2 时 top-k、top-p、min-p 各留下几个）、`constrained-compare`（Stepper：第 ③、④、⑤ 步，逐个解码和 jump-forward 各调几次模型、重新分词、逐步 mask 和条件分布差多少）、`spec-dec-compare`（Explorable：小草稿模型、照抄输入时的 n-gram、对话时的 n-gram 三组设置下的 τ、加速和最好的 γ）是 Explorable 和 Stepper 页的，照 6a–8b 的做法。题干都以「对照本页「图示」一节，」开头，只比图里画出来、拖得出来的东西。**要用户在批次审核时确认 `sampling-compare`、`constrained-compare` 和 `spec-dec-compare`**：不同意的话改成「概念」题（id、题数不变），对应 spec 里「↑ 回看图示对比」的计数（`.qi__fig`）和 `data-type="对比"` 的计数改成 0。
2. **任务顺序、order 和前缀。** `SamplingExplorer`（Task 1）→ sampling-strategies（2）→ `ConstrainedStepper`（3）→ constrained-decoding（4）→ `SpecDecodeExplorer`（5）→ speculative-decoding（6）→ `DraftHeadsPanel`（7）→ medusa-eagle-mtp（8）。order 按前沿文件 D 表：8、9、10、11，接在 8b 的四页后面。采样是后三页的前提（mask 作用在采样之前，拒绝采样依赖采样分布），所以排在最前。题目 id 前缀 `sampling-`、`constrained-`、`spec-dec-`、`draft-heads-`；CSS 前缀 `smp__`、`cdx__`、`sdx__`、`dhx__`（开始前的检查确认 `viz.css` 里没有这四个前缀；`spx` 已经被 sparse-attention 的 `SparseMaskPanel` 用了，不要用）。
3. **指向和 `related`。** 已有的页面按标题指过去（见 Global Constraints 的标题列表）；inference 模块里 8d 才写的页面（量化、MoE 推理）和还不存在的模块（hardware、long-context、pretraining 等）只写纯文字，不加链接、不按标题指。`related` 两边在同一个任务里改；前面的页面指向后面的页面在后面那一页的任务里加（Task 4 改 Task 2 的页，Task 6 改 Task 2、4 的页，Task 8 改 Task 6 的页）。
4. **采样的顺序和并列（Task 1、2）。** 温度 → top-k → top-p → min-p，后一步在前一步重新归一化以后的分布上算，和 Hugging Face transformers 主分支（2026-12-17）的 `_get_logits_processor` 一样（min-p 论文说 HF 把温度放在截断之后，和现在的代码不符，页面照代码写、并写明论文的说法）。top-k 和第 k 个并列的都留下（HF 的写法，所以可能多于 k 个；vLLM 的 Triton 路径按下标只留 k 个，页面写了）；top-p 留下越过 p 的那一个；`k`、`p`、`min_p` 取不截的值时原样返回。
5. **玩具数据和孪生实现（E13）。** 四张图的数都在 `src/lib/` 里按公式精确算出，图注都有「示意」二字；玩具的 logits、语法、词表、token 都是编的，不对应哪个模型。每一页的解法和图用同一套规则（`spRun` 和 `sampling_probs`，`cdIndex` 和 `build_token_index`，`sdTokens` 和 `expected_tokens`，`candidateTree` 和 `candidate_tree`），测试锁定同样的读数；每个「确认测试抓得住典型的错误」一步写了另一边对应的那个错误。
6. **自动机和文法写中文（Task 3、4）。** 正文和答案写「确定有限自动机」「下推自动机」「上下文无关文法」「结束符」，不写 `FSM`、`DFA`、`PDA`、`CFG`、`EOS`（这些没有登记，也不登记）；论文里的叫法照写在论文标题里。
7. **什么时候无损。** 只有精确的拒绝采样（按 min(1, p/q) 接受、被拒从 max(0, p − q) 归一化的残差采、全部接受时多采一个）和它在树上的推广（SpecInfer、EAGLE 那样逐个子节点做、被拒就换成残差）保持目标模型的分布；温度 0 时按 greedy 比对和它等价。greedy 验证用在采样时、Medusa 的典型接受、SpecDec 的 Spec-Verification、Leviathan 附录 A.5 的 lenience、Grammar-as-a-Drafter 不算 logits 就收下文法草稿，都不是无损的；页面每处说「无损」都带这个条件。数值上也只能指望同分布、不能指望逐字相同（2302.01318 §6.1）。
8. **独立接受的假设。** τ = (1 − α^(γ+1)) / (1 − α) 和加速 τ / (γc + 1) 假设每个位置被接受的概率都是 α、相互独立（2211.17192 §3.1 的 simplifying assumption），加速还假设目标模型并行算 γ + 1 个位置和算 1 个一样快（§3.3）；凡是用到这两个式子的地方（keyPoints、正文、图注、读数、答案、`spec-dec-calc`）都写了这个假设。pytest 用不随前缀变的 p、q 检验公式（这时接受严格相互独立）。
9. **[记忆] 的数都核对过（E13）。** 前沿文件标 [记忆] 的条目（1805.04833、2202.00666、2310.07177、2305.09781、2402.02057、2411.04975）都读了原文；论文的数都带测试设置和版本，见「核对过的数字」。页面里不写核对不了的数；只在图里或摘要里出现、正文对不出的（XGrammar 的 80 倍、Medusa v1 摘要的 3.6 倍）写明出处或不写。
10. **加速的写法。** 每个倍数都带「相对谁、什么模型（草稿和目标）、什么硬件（型号和张数）、batch、温度、任务或数据集」，论文没写的写「没写」；论文的「up to」写「最多」；同一篇几个版本的数不同时写明用的是哪个版本；倍数小于 1 时写「是原来的 0.93 倍」「比不投机慢」，不写「慢 x 倍」。
11. **接受率和接受长度分开。** α（或 β）是一个位置上草稿被接受的概率；τ 是一轮平均写出的 token 数（算上目标模型自己写的那一个，最少是 1）。Medusa 论文的「Acc. rate」其实是每步写出的 token 数，DFlash 的 τ 也算上 bonus token，页面照这个区分写。
12. **四张图（示意）。**
    - **`SamplingExplorer`（Task 1）：** 默认（尖锐、温度 1、top-p 0.9）留下「光」「下」；温度 2 时 top-p 要 8 个 token 才凑够 0.9，min-p 0.1 只留 3 个；温度 3 时 min-p 0.1 也全留下。灰色的柱是只除以温度的概率、主色的柱是截断并重新归一化以后的。联动 key：`temp`、`topk`、`topp`、`minp`、`renorm`。
    - **`ConstrainedStepper`（Task 3）：** 状态 0 下合法的只有 `{` 和 `{"`；mask 以后 `{"` 0.731、`{` 0.269；逐个解码写出 `{"`、`n`、`":` 调 3 次模型；jump-forward 直接拼上 `{"n":`、不调用模型，重新分词还是那三个 token（字符唯一不等于切法唯一）；状态 5 逐步 mask 给 `{"n":1}` 0.75、`{"n":17}` 0.25，条件分布是 0.625 和 0.375。联动 key：`index`、`eos`、`mask`、`walk`、`jump`。
    - **`SpecDecodeExplorer`（Task 5）：** 默认 α 0.8、γ 4、c 0.1：τ 3.36、加速 2.40，最好的 γ 是 6（2.47）；α = c = 0.5 时最好的是 γ = 1，只是持平，读数补一句「γ 取多少都不比逐个解码快」。联动 key：`accept`、`tokens`、`speedup`、`best`。
    - **`DraftHeadsPanel`（Task 7）：** 四种做法读什么照论文：独立草稿模型只读 token；Medusa 的头读目标模型位置 t 的隐状态、互不相读（2401.10774 §2.1.1）；EAGLE 的草稿层读特征和往后错一位的 token（2401.15077 §3、§4.1）；MTP 的第 k 个模块读上一深度的隐状态和 token 的 embedding（2412.19437 §2.2）。Medusa 每个头取前 2 名，候选树 6 个节点、4 条路径；EAGLE 实际用树、DeepSeek-V3 的 MTP 只有 1 个深度，图里画一条链、两个深度，图注写明。四种做法是并列的，Compare 在电脑上排成 2 × 2、手机上一列，不画演变箭头。联动 key：`draft`、`input`、`chain`、`tree`。
13. **2026 年 6 月以后的论文（arXiv 编号 2606 起）严格只放进面试追问（D36、E11、E15）。**
    - 它们不出现在 keyPoints、stats、summary、正文的 `Callout`、「直觉」「推导」、图注和图里的文字里（D39）；只在题目答案里以「**追问：…**」开头的段落里出现，写成「2026 年的 2609.15476」，限定词照搬摘要，摘要没写的设置写明「没写」，单作者的写明。本计划用到的：sampling-strategies 的 2609.15476（单作者）；constrained-decoding 的 2609.23742（单作者）、2611.28349（Grammar-as-a-Drafter）；speculative-decoding 的 2607.05147（DSpark）、2609.24150、2611.05611（Hybrid Spark）、2612.01605；medusa-eagle-mtp 的 2607.05147、2607.21535（Windowed-MTP，单作者）、2608.02438（XPress）、2611.12356（DForkTree）。
    - 2026 年 6 月以前的 2026 年论文可以进正文：2602.01518（Qrita）、2604.11012（Min-k）、2602.06036（DFlash）、2604.12989（DDTree）。
14. **缩写（E5，D61）。**
    - 登记 `JSON`（Task 4）、`MTP`、`EAGLE`（Task 8）。新登记的缩写第一次出现时写出全称或中文：constrained-decoding 正文第一处写「JSON（JavaScript Object Notation，一种文本数据格式）」；medusa-eagle-mtp 正文第一处写「EAGLE（Extrapolation Algorithm for Greater Language-model Efficiency）」「MTP（Multi-Token Prediction，多 token 预测）」（`EAGLE` 的全称照 2401.15077 v3 正文）。`EAGLE-2`、`EAGLE-3`、`MTP-1` 这类带连字符的名字在别的页上放反引号。
    - 正文里不写：自动机和文法的缩写（Design decision 6）、`GCD`（写「文法约束解码」）、`TPU`（只在反引号里，`TPU-v4`）、`TV`（只在公式里写 $\mathrm{TV}$，正文写「总变差距离」）、`MT`、`FC`、`LM`、`AR`、`TPS`、`PMI`（`MT-Bench` 放反引号，其余写中文），以及 8a、8b 列的 `FA2`、`FA3`、`IO`、`GEMM`、`GEMV`、`SM`、`TBT`、`ITL`、`AFD`、`DP`、`EP`、`PP`、`SSD`、`DRAM`、`COW`。每个页面任务的完整检查里有一条 `grep -nwE` 核对（论文标题里的不算；medusa-eagle-mtp 那一条先去掉反引号里的内容）。
    - 放进反引号的模型名、数据集和硬件：`PaLM`、`Mistral 7B`、`Llama 3 70B`、`Llama 3 8B`、`GPT-OSS-20B`（sampling-strategies）；`Llama-3.1`、`Llama-3.1 8B`、`Llama-3.1-8B-Instruct`、`GPT-3.5 Turbo`、`Ryzen 9 7950X`、`RTX 4090`（constrained-decoding）；`Chinchilla`、`BLEU`、`LLaMA-2-chat-7B`、`TinyLlama-1.1B`、`Vicuna-33B`、`Llama-3.1-8B`、`Llama-3.1-8B-Instruct`、`AgenticSQL`、`RULER`、`CWE`、`MT-Bench`、`DeepSeek-V4`、`MTP-1`、`EAGLE-2`、`EAGLE-3`（speculative-decoding）；`Vicuna-7B`、`Vicuna-33B`、`Vicuna 7B`、`Vicuna 13B`、`LLaMA2-Chat 70B`、`LLaMA-Instruct 3.1 8B`、`DeepSeek-V3`、`DeepSeek-V4`、`MTP-1`、`Qwen3-4B`、`Qwen3-8B`、`T5-XXL`、`T5-small`、`TPU-v4`、`MT-Bench`、`MBPP`（medusa-eagle-mtp）。keyPoints 里的模型名也加反引号；`stats` 的 `label` 是纯文字，不加（D49）。
    - 论文名、方法名和系统名直接写：Medusa、Hydra、EAGLE、EAGLE-2、EAGLE-3（keyPoints 和正文里作方法名）、DFlash、DDTree、DSpark、XPress、DForkTree、Windowed-MTP、SpecInfer、SpecDec、MagicDec、Lookahead decoding、SuffixDecoding、Outlines、XGrammar、SGLang、vLLM、Qrita、Min-k。
    - 标题、`summary`、`stats` 的 `label` 和 `value`、词条的 `full` / `zh` / `desc` 是纯文字（D49）：没有 `$` 公式和反引号，也不能有没登记的全大写词。
15. **`related`（8c 做完以后）。** sampling-strategies `[self-consistency, constrained-decoding, speculative-decoding]`；constrained-decoding `[sampling-strategies, speculative-decoding]`；speculative-decoding `[prefill-decode, sampling-strategies, constrained-decoding, medusa-eagle-mtp]`；medusa-eagle-mtp `[speculative-decoding, diffusion-lm]`。已有页面：self-consistency 加 sampling-strategies（Task 2），变成 5 个；prefill-decode 加 speculative-decoding（Task 6），变成 5 个；diffusion-lm 加 medusa-eagle-mtp（Task 8），变成 2 个。和前沿文件 D 节末尾建议的 `related` 一致。
16. **已有页面的最小改动（E4、E10）。** 被改的页面都不改 `reviewed`、`updated`；没有 `reviewed: true` 的页面被改。
    - self-consistency（第 3 批，等用户审）：`sc-what` 答案里「论文给 `PaLM` 540B 用的是温度 0.7、只在概率最高的 40 个 token 里采，估计的是调整过的分布」那个括号的末尾加「；温度和截断怎样改分布，见「采样策略：temperature、top-k、top-p 与 min-p」那一页」（Task 2），`related` 加 sampling-strategies。
    - prefill-decode（8a 的页，8b 改过 `related`）：`prefill-code` 答案里「（比如投机解码的验证）」换成带指向的括号（Task 6），`related` 加 speculative-decoding，`tests/e2e/prefill-decode.spec.ts` 的 `#related a` 4 → 5。
    - diffusion-lm（第 4 批，等用户审）：「推导」里 block diffusion 一段的最后加一句指向 medusa-eagle-mtp（Task 8），`related` 加 medusa-eagle-mtp。
    - 8a、8b 页面上的一句只锚最短的一小段（「依赖已有页面的原文」一节标了「执行前要复核」）。改了什么都列进「8c 决定」，让用户在批次审核时一起看。
17. **图里文字的宽度和命中（D43、D41、D48）。** 四张图里每类 SVG 文字都由各自的 spec 用 `getComputedTextLength()` 量过，不超过格子、行或框的宽度减 3（每边至少 1.5）。细线（截断线、折线、自动机的边、草稿头之间的箭头和 Medusa 的连线）都有一条透明的命中线（`__hit`），E2E 对准细线外面、命中线里面的一点悬停，先用 `elementFromPoint` 确认那一点最上面的就是命中线。计划作者沿每条细线取几十个点用 `elementFromPoint` 统计过（「8b 审核后确认的事实」）：`DraftHeadsPanel` 四个面板 510 个点、`SamplingExplorer` 默认的 15 个点都落在自己那一组；`SpecDecodeExplorer` 的折线 105 个点里有 2 个落在最好的 γ 的圈上（圈就画在折线上，高亮的是 `best`，可以接受）。要接鼠标的格子和框都有填充色（D48）。
18. **只读了摘要的论文。** 2026 年 6 月以后的 10 篇（2607.05147 在两页里用）只用了 arXiv 摘要，措辞照摘要，限定词照搬。其余论文读了原文的相关小节（见「核对过的数字」）。论文的推测写「推测」「认为」「论文的看法是」，结论写「说」「测到」；计划作者自己推的写「这是推算」「计划作者推的」。

### 联动 key

| 页面 | key | 图里 | 代码里（`@hl` 行） |
|---|---|---|---|
| sampling-strategies | `temp` | 灰色的柱、温度那一行读数 | `apply_temperature` 里 `return logits / temperature` |
| | `topk` | top-k 的竖线、截掉的 token 下面的 k、读数里那一格 | `top_k_filter` 里 `return np.where(logits >= kth, logits, -np.inf)` |
| | `topp` | top-p 的竖线、截掉的 token 下面的 p、读数里那一格 | `top_p_filter` 里 `n = int(np.searchsorted(cum, p)) + 1` |
| | `minp` | min-p 的横线、截掉的 token 下面的 m、读数里那一格 | `min_p_filter` 里 `return np.where(probs >= min_p * probs.max(), logits, -np.inf)` |
| | `renorm` | 主色的柱、最后一行读数 | `sampling_probs` 里 `return softmax(z)` |
| constrained-decoding | `index` | 当前状态下合法的 token 的框、索引里的格子、第 ① 步的读数 | `build_token_index` 里 `legal[t] = nxt` |
| | `eos` | 接受状态、索引里结束符那一格 | `legal[t] = ACCEPT` |
| | `mask` | mask 以后的柱、第 ② 和第 ⑤ 步的读数 | `masked_probs` 里 `w = [math.exp(z - m) if t in legal else 0.0 for t, z in enumerate(logits)]` |
| | `walk` | 逐个解码的横条、第 ③ 步的读数 | `walk` 里 `state = step(state, ch)` |
| | `jump` | jump-forward 的横条、第 ④ 步的读数 | `forced_text` 里 `text += outs[0]` |
| speculative-decoding | `accept` | 接受率那一行读数（图里没有） | `verify` 里 `if rng.random() < min(1.0, p[x] / q[x]):` |
| | `tokens` | 柱、τ 那一行读数 | `expected_tokens` 里 `return (1 - alpha ** (gamma + 1)) / (1 - alpha)` |
| | `speedup` | 折线、加速那一行读数 | `speedup` 里 `return expected_tokens(alpha, gamma) / (gamma * c + 1)` |
| | `best` | 圈、最好的 γ 那一行读数 | `best_gamma` 里 `return best` |
| medusa-eagle-mtp | `draft` | 四个面板里草稿的框、维度表「额外参数」一列 | 没有代码 |
| | `input` | 送进草稿的箭头、「草稿读」那一行读数 | 没有代码 |
| | `chain` | 后一个位置读前一个位置草稿的主色箭头、「串行跑」那一行读数、维度表「草稿自回归」一列 | 没有代码 |
| | `tree` | Medusa 候选之间的连线、「候选」那一行读数 | `candidate_tree` 里 `parents.append(p)` |

### 核对过的数字

计划作者和四个核对 agent 从 arXiv 取原文（HTML 默认是最新版，图里的数从 PDF 读）、读了对应小节核对，括号里是读的版本；标「摘要」的只读了 arXiv 摘要页。代码从 GitHub 的原始文件读（2026-12-17 的主分支）。前沿文件里标 [记忆] 的条目都在下面核对过。**事实核对时请重新读一遍这些小节**，尤其是「最需要核对的事实」（「8c 决定」里列出）。

**版本：** 几个版本之间数字或说法不同的，页面都标了版本或避开了那个数：
- 1904.09751（nucleus sampling）v1（2019 年 4 月）是另一篇（GPT 117M、WritingPrompts，没有表 1 和 HUSE）；页面写 v2（ICLR 2020）。
- 2407.01082（min-p）v1 的标题是「Min P Sampling: Balancing Creativity and Coherence at High Temperature」；页面写 v8 的式 (1)–(3) 和表 2。
- 2202.00666（typical sampling）v6（2025）加了勘误，说式 (12) 的形式化有误、按贪心的过程定义；页面照过程写。
- 2307.09702（Outlines）v1 的标题是「…for LLMs」；2312.07104（SGLang）v1（2023 年 12 月，另一个标题）没有压缩的自动机，jump-forward 只在 v2 的附录 B.2。
- 2501.10868（JSONSchemaBench）v1、v2 的标题和 v3 不同；页面写 v3 的标题、表 8 和表 2。
- 2305.13971 v1、v2 的标题是「Flexible Grammar-Based Constrained Decoding for Language Models」；页面写 v3 以后的标题。
- 2405.21047（GAD）的收敛定理在 v4（2026-09-02）修过证明；页面写「渐近」。
- 2203.16487（SpecDec）v1–v4 叫 Generalized Aggressive Decoding；页面写 v6。
- 2408.11049（MagicDec）v3 的摘要是另一组数（`Llama2-7B-32K` 2 倍、`Llama-3.1-8B` 1.84 倍，8 张 A100）；页面写 v5 的表 2。
- 2305.09781（SpecInfer）v2 的摘要是 1.3 到 2.4 倍；页面写 v4 的标题，多步投机采样的证明在 v2 的附录 A（v4 只引用）。
- 2411.04975（SuffixDecoding）v1 的标题和数都不同；页面写 v3。
- 2401.10774（Medusa）v1 和 arXiv 列表页的摘要是 Medusa-2「2.3 到 3.6 倍」，v3（ICML 2024 定稿）的摘要、§1、§4 是「2.3 到 2.8 倍」，3.6 倍只是 `MT-Bench` 里 Extraction 一类；页面只用 §3.1 的数。
- 2401.15077（EAGLE）v1 的摘要是 `MT-Bench` 上 3 倍、比 Lookahead 快 2 倍、比 Medusa 快 1.6 倍；页面写 v3 的摘要和表 1。
- 2503.01840（EAGLE-3）v1 的摘要没有 SGLang 那一句；页面写 v3 的 §4.3。
- 2402.05109（Hydra）v1 的摘要是 2.71 倍；页面写 v2 的 2.70 倍。
- 2602.06036（DFlash）v2（ICML 2026 定稿）和 v1 的表 1 一样；页面写 v2。

**各页的数：**
- **sampling-strategies**
  - 1904.09751（v2，§4.1、表 1、图注）：`GPT-2 Large`、WebText；p「通常在 0.9 到 1」是图注的话，0.95 只是主表的设置，不是推荐值；top-k 归给 Fan 等 2018、Holtzman 2018 和 Radford 2019。
  - 1805.04833（§5.4）：k = 10，和调过的温度一起用。
  - 2202.00666：τ 随任务变（故事生成 0.2、摘要 0.95），结论是质量「相当」、重复更少。
  - 2407.01082（v8，式 (1)–(3)、表 2）：p_base 在 0.05 到 0.1；主实验的温度 0.7 到 3.0；`Mistral 7B` 上 GSM8K 温度 0.7 时 top-p 比 min-p 高（36.09 对 35.18），表 2 的数都低于 greedy（39.35）；GPQA Main、5-shot、温度 3.0 时 min-p 24.55、top-p 0.46。
  - 2506.13681（全文，v2）：三位作者；人工评测漏了数据、统计检验做错（Bonferroni 校正后 12 个比较里 1 个显著）；控制超参数个数以后 GSM8K 上不胜过基线；采用量的说法撤回。
  - 2604.11012（Min-k，v1，表 1、算法 1）：严格的温度不变只对截断点证明；算法在原始 logits 上截断、再除以温度；`LLaMA-3-8B-Instruct`、GSM8K。
  - 2602.01518（Qrita，v4，表 2）：1.41 倍是 `GPT-OSS-20B` 一行三种设置（k = 50、p = 0.9、两个都开）的平均，相对 vLLM 之前默认的采样实现（脚注），一张 H100、输入 256、输出 1024，batch 论文没写。
  - Hugging Face transformers（`generation/utils.py` 的 `_get_logits_processor`、`logits_process.py`）和 vLLM（`topk_topp_sampler.py`、`topk_topp_triton.py`）的主分支代码：处理的顺序和并列的规则（Design decision 4）。
  - 2026 年 6 月以后（摘要）：2609.15476（单作者；13 个模型、温度 0.7、1.0、1.3，6 个模型在 0.7 到 1.3 之间 MMLU-Pro 掉 17 到 38 分；因果的说法带「suggest」）。
- **constrained-decoding**
  - 2307.09702（Outlines，v4，§3、§4）：每个状态查一次哈希表，「平均 $O(1)$」是 §3 的原话；论文没说和词表大小无关，也没给建索引的复杂度；文法的部分（§4）只是草图；和 Guidance 的比较只有一张没有图注的图。
  - 2411.15100（XGrammar，v3，§3.1、§3.2、§4.1）：`Llama-3.1` 的词表和 JSON 的文法下，依赖上下文的 token 1134 个，展开上下文以后 120 个；「最多快 3 倍」（JSON Schema）「100 倍以上」（文法）只比算 mask 的时间，`Ryzen 9 7950X` 加 `RTX 4090`；§1 的 80 倍在图里对不出，页面写明是 §1 的话；TPOT 6.2 和 6.3 毫秒是表 2。
  - 2312.07104（SGLang，v2，§6.3、附录 B.2、B.3）：jump-forward 和压缩的自动机；修正的办法是把前面的文字和压缩边上的文字一起重新分词；JSON 解码吞吐 1.6 倍，论文没写这一组的模型和 GPU；附录 B.3 承认概率会被扭曲。
  - 2405.21047（GAD，v4，例 2、例 3、定理 2）：保证是渐近的；17 个长度为 5 的串的例子，GCD 30% 以「1」结尾，不加约束的 `Mixtral-8x7B-Instruct` 约 90%。
  - 2501.10868（JSONSchemaBench，v3，表 8、表 2）：9,558 个 schema；「快 50%」是 Guidance 在 batch 1 时的 fast-forward；质量最多提高 4 个百分点（`Llama-3.1-8B`）。
  - 2408.02442（「Let Me Speak Freely?」，v3）：这里的约束解码是 API 的 JSON 模式，论文只是假设它怎么实现；Last Letter 的大幅下降来自键的顺序（GPT 3.5 Turbo 的 JSON 模式 100% 把答案放在理由前面）；`gpt-4o-mini` 的真正按 schema 约束只在 v3 里，接近自由文本。
  - 2305.13971（v3 以后的标题，附录 F）：beam 宽度 2；似然错位是假设。
  - 2502.05111 读了全文，页面没有引用（17.71 倍只是对 SynCode 的几何平均，离线时比 Outlines 慢 30 倍，没写硬件）。
  - 2026 年 6 月以后（摘要）：2609.23742（单作者，小模型）、2611.28349（Grammar-as-a-Drafter；文法草稿不算 logits 就收下，摘要说这会改变输出分布，所以不是无损的；1.05 到 1.58 倍是 TPU 上的 Rust 实现）。
- **speculative-decoding**
  - 2211.17192（v2，§2.2、§3.1、定义 3.7、定理 3.8、推论 3.9、表 1、表 2、附录 A.3、A.5）：式 (1) 假设接受相互独立、概率相同；定理 3.8 还假设并行算 γ + 1 个位置不多花时间；推论 3.9 只说了「α > c 就有加速」这一个方向（反方向是计划作者推的）；表 1 的 3.69 倍和 1.63 倍是按公式、c 和 ĉ 都取 0 算的；表 2 的 `T5-XXL`（11B）配 `T5-small`、英德翻译、温度 0、一个 `TPU-v4`、batch 1 是 3.4 倍，最好的草稿在各任务上 2.3 到 3.4 倍，对照是 T5X 的实现；实验里 c 都小于 0.05。
  - 2302.01318（v1，§2、§6.1、§6.3、图 1）：字母和 Leviathan 相反（q 是目标、p 是草稿）；4B 的草稿（d_model 6144、8 层），16 张 `TPU-v4`，K = 4、batch 1，1.92 到 2.46 倍；无损是「在硬件的数值精度内」；`Chinchilla` 上加速随 K 增大先趋平再下降。
  - 2203.16487（v6，§3.2、§4.3.2、表 6）：Spec-Verification 的 β = 3、τ = 1.0，和目标 greedy 的一致程度按 `BLEU` 算是 86.52，论文仍写「lossless」（指质量没掉）。
  - 2408.11049（MagicDec，v5，表 2）：最多 2.51 倍是 SnapKV 的自投机、8 张 H100、RULER、100K 的 prefill、batch 41、γ 11、greedy；临界长度以下投机反而慢（`Llama-3.1-8B`、A100、4000 时 0.76 到 0.90 倍）。
  - 2310.07177（OSD，v4，表 1、表 3）：接受率提高 0.10 到 0.65 是离线蒸馏（对没蒸馏的草稿）；1.42 到 2.17 倍是一张 A100-80G、llama.cpp、batch 1、对逐个解码。
  - 2305.09781（SpecInfer，v4 的标题，v2 附录 A）：A10 24GB；单节点 1.5 到 2.5 倍、两节点 2.4 到 2.8 倍，对 vLLM、TGI、FasterTransformer；batch 变大加速变小。
  - 2402.02057（Lookahead decoding，v1，附录 B）：greedy 和采样都精确；`MT-Bench` 1.8 倍是 `LLaMA-2-chat-7B`、A100、batch 1；每步多花 56 到 120 倍的计算量，batch 大时可能变慢。
  - 2411.04975（SuffixDecoding，v3）：`AgenticSQL`（不公开）上 5.3 倍，`Llama-3.1-8B-Instruct`、一张 H100、batch 1、对逐个解码；SWE-Bench 上 2.5 倍；「exactly preserves」是声明，没证明。
  - 2026 年 6 月以后（摘要）：2607.05147（DSpark；`DeepSeek-V4` 线上、吞吐相同时每个用户的生成速度比 `MTP-1` 高 60% 到 85%）、2609.24150、2611.05611（Hybrid Spark；对话、温度约 0 时 0.97 到 1.01 倍）、2612.01605。
- **medusa-eagle-mtp**
  - 2401.10774（Medusa，v3，§2.1.1、§2.3.1、§3.1、图 4、附录 A.2）：每个头一层带残差的前馈层（权重初始化为 0）加自己的输出矩阵（初始化成原输出头的拷贝），第 k 个头预测 t+k+1，训练 5 个头；`Vicuna-7B` 的 Medusa-2 默认 64 个节点、深 4 层的稀疏树；Medusa-1 一张 A100 训 5 小时；典型接受的阈值 $\min(\epsilon, \delta \exp(-H))$，第一个 token 总用 greedy，附录 A.2 说不追求分布一致；§3.1 的 `Vicuna-7B` Medusa-1 2.18 倍、Medusa-2 2.83 倍，13B 是 2.33 倍和 2.83 倍，对照是 Hugging Face 的默认实现、`MT-Bench`、batch 1，GPU 和温度没写；论文没说表是用哪种接受规则测的。
  - 2401.15077（EAGLE，v3，§3、§4.1、图 4、表 1、附录 A.2）：特征是输出头前面的隐状态（second-to-top-layer）；草稿是冻结的嵌入层和输出头加一个全连接层和一层 decoder，可训参数 7B 时 0.24B、70B 时 0.99B；图 4 的消融（`Vicuna 7B`、`MT-Bench`、温度 0）1.5 → 1.9 → 2.8 倍；70B 的草稿 4 张 A100（40G）训 1 到 2 天；验证是逐个子节点的多轮投机采样；摘要的 2.7 到 3.5 倍对应表 1 的三个任务、温度 0 和 1（2.65 到 3.52），`MT-Bench` 温度 0 是 3.01 倍，GPU 没写。
  - 2406.16858（EAGLE-2，v2，§3、表 1）：置信度低于 0.05 的 token 接受率约 0.04、高于 0.95 的约 0.98（`Vicuna 7B`、Alpaca）；7B 时重排后留 60 个节点、深 6 层；摘要的 3.05 到 4.26 倍只是表 1 的 `MT-Bench` 一列，六个任务是 2.5 到 5 倍；比 EAGLE 快 20% 到 40% 对应温度 0；GPU、batch 没写。
  - 2503.01840（EAGLE-3，v3，§3、§4.3、图 1、表 1、表 3）：6.47 倍是 `Vicuna 13B`、HumanEval、温度 0、batch 1，GPU 没写；比 EAGLE-2 快 20% 到 40%；融合哪几层没写；SGLang 团队在一张 H100、`LLaMA-Instruct 3.1 8B`、SGLang v0.4.4、链长 3、`MT-Bench` 上测，batch 64 时 1.38 倍，EAGLE 在 batch 24 时 0.93 倍。
  - 2404.19737（Gloeckle 等，v1，§2、§3.2、附录）：n 个独立的头（各一层 Transformer）共用一个输出矩阵；7B、预测 4 个、1T 代码 token 的模型代码上 3.0 倍（每次前向 3.5 个 token），500B 文本 token 的 7B 模型文本上约 2.7 倍，greedy 的自投机，batch 42，论文说加速在不同 batch 下基本不变；13B 上 HumanEval 和 `MBPP` 的 pass@1 相对提高 12% 和 17%。
  - 2412.19437（DeepSeek-V3，v2，§2.2、§4.2、§5.4.3）：D 个串行的模块（共用嵌入层和输出头、一个 Transformer 块、$d \times 2d$ 的投影），输入是上一深度的隐状态和真实 token 的嵌入（各自归一化后拼起来）；D = 1，损失权重前 10T 个 token 0.3、之后 0.1；第二个 token 的接受率 85% 到 90%、每秒生成的 token 数 1.8 倍，没写硬件、batch、温度和对照；MTP 模块的参数量论文里没有（「14B」只在 README）。
  - 2402.05109（Hydra，v2）：Hydra++ 在 `Vicuna-33B` 上比 Medusa 快 1.31 倍、在 `Vicuna-7B` 上比逐个解码快 2.70 倍，`MT-Bench`、batch 1、greedy、单张 A100。
  - 2602.06036（DFlash，v2，§4、§5、表 1）：5 层的 block diffusion 草稿，目标模型 5 层的隐状态注入草稿每一层的 K、V，块长 16；`Qwen3-4B`、`Qwen3-8B`，MATH-500、温度 0 时 6.09 和 6.08 倍，平均温度 0 时 4.9 倍、温度 1 时 4.1 倍，H200、Hugging Face Transformers、相对逐个解码，batch 没写；温度 1 时的验证规则论文没描述。
  - 2604.12989（DDTree，v1）：按逐位置分布的乘积用堆选树，最优只对这个替代目标成立；验证是匹配目标 token，论文不说无损。
  - 2026 年 6 月以后（摘要）：2607.05147（DSpark，33 位作者）、2607.21535（Windowed-MTP，单作者；混合模型里只有 9% 到 25% 的层是全注意力，两类混合模型的三个模型、1M 上下文、一张卡、SGLang 上每个 decode 步比原生 MTP 快 1.28 到 1.44 倍，接受率相同时 TPOT 按同样的比例改善）、2608.02438（XPress，v1 拼作 xPress）、2611.12356（DForkTree；离开草稿的 greedy 路径以后 top-1 准确率从 89% 掉到 18%）。
- **计划作者自己算的（不是论文的数）：** 四张图的全部读数（Design decision 12）；`sampling-temperature` 的三组概率和熵、`sampling-compare` 每种设置留下的个数和概率；`constrained-compare` 的调用次数和概率；`spec-dec-calc` 的 β = 0.7、τ 2.53、加速 1.95、最好的 γ = 4（1.98）和 `spec-dec-compare` 的三组数（查 n-gram 的 α 是假设的，题干和答案都写了）；推论 3.9 的反方向 $\sum\alpha^i \le 1 + \gamma\alpha \le 1 + \gamma c$；`draft-heads-mtp` 里每轮平均写出 $1 + \alpha \approx 1.85$ 到 $1.9$ 个 token（写了「这是推算」）。

### 维度表和公式的余量

计划作者在演练树（`main` 的 `78af3a2` 加 Task 1–8 的提交）上用 `npx astro preview --port 4396 --host 127.0.0.1` 量过（执行时换成 4399）；表格余量是 1280 宽时表格容器宽减去表格按 `max-content` 排开的宽度，公式余量是每个 `.katex-display` 的 `clientWidth` 减去 `.katex-html > .katex-base` 的总宽，答案全部展开；代码块是每个 `pre` 和 AnnotatedCode 的 `.ac__code` 的 `scrollWidth − clientWidth`：

| 页面 | 表格余量（1280） | display 公式 | 最小余量 1280 / 390 | 390 页面横向溢出 | 390 会滚动的公式 | 1280 会滚动的代码块 |
|---|---|---|---|---|---|---|
| sampling-strategies | 没有表格 | 3 | 429 / 19px | 0 | 无 | 无 |
| constrained-decoding | 没有表格 | 3 | 454 / 44px | 0 | 无 | 无 |
| speculative-decoding | 没有表格 | 4 | 477 / 67px | 0 | 无 | 无 |
| medusa-eagle-mtp | 132px（760 − 628），亮暗一样 | 0 | — | 0 | 无 | 无 |

每个公式的余量（1280 / 390）：sampling-strategies 推导里温度 599 / 189、重新归一化 572 / 162、min-p 的等价式 429 / 19；constrained-decoding 推导里读完一个 token 的 $\delta^*$ 454 / 44、mask 以后的分布 495 / 85、条件分布正比于 $p \cdot c$ 507 / 97；speculative-decoding 推导里残差 $p'(x)$ 521 / 111、$\Pr[X = x]$ 477 / 67、$\tau$ 572 / 162、$S(\gamma)$ 478 / 68（$\Pr[X = x]$ 那一行原来写到 `= p(x)`，390 上只剩 6px，删掉末尾以后是 67px）。四页的答案里都没有 display 公式，没有 `\qquad`。

被改的已有页面在 1280 上：self-consistency、prefill-decode 的 `pre` 和 AnnotatedCode 都不滚动，公式和改之前一样（prefill-decode 最小余量 492px，diffusion-lm 484px）；diffusion-lm 的 AnnotatedCode 超出 59px，是改动之前就有的（D62 的全站清单），本计划不碰。390 上各页的 `pre` 和 AnnotatedCode 在自己的框里滚动、medusa-eagle-mtp 的维度表按 `stack` 排成卡片，页面没有横向溢出。演练时 `constrained_decoding.py` 有两行、`medusa_eagle_mtp.py` 有一行在 1280 上超出，都拆短了（AnnotatedCode 不能在 1280 上滚动）。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/sampling-strategies.spec.ts`。4399 是 6a–8b 执行时用的端口；控制方指定别的端口时，全文的 4399 一起换（计划作者演练时用的是 4396）。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。同一个检查出口只占一个端口；端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。停服务只停自己开的，按自己启动时记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 在有的终端里会自己转到后台，`Ctrl+C` 停不掉时按 PID 停；进程名显示成 `node …/astro.mjs preview`）。别的代理可能同时在 4395–4398 上跑服务，那些进程一律不碰（「8b 审核后确认的事实」）。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py` → `npm run build` → E2E 全量 → 题数和措辞的 `grep`、`papers` 的核对。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 2.5 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto` 或点击上超时；单独重跑那个 spec 能过的，不算失败。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/8c-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/8c-logs`），不要只放在 `/tmp`。这个目录里已经有计划作者演练时的日志和快照（`rec/`、`tmpl/`、`work/`、`bak/`、`t*-*.log`、几个脚本），不用管，备份文件的名字和它们不冲突。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 在仓库根目录直接 `node .superpowers/sdd/tools/…` 运行，不要拷进仓库根目录。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/inference/test_sampling_strategies.py`。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。加 `-o addopts=` 能看到失败的测试名。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/8c-logs/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查里不要试会让循环走不出去的改动（例如 Task 8 的「找孩子时不看父节点」）：测试会卡住，任务里列出的变异都试过、不会卡住。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/sampling-strategies`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法和测试按模块名 import：`from sampling_strategies import …`、`from constrained_decoding import …`、`from speculative_decoding import …`、`from medusa_eagle_mtp import candidate_tree, tree_attention_mask, verify_tree_greedy`。四个解法互不 import，`pytest.ini` 不用改。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-17`；不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`。
  - YAML 的普通标量（不加引号的字符串）里不能有「空格 + 冒号 + 空格」。keyPoints 不能以反引号开头，最多 5 条（schema 的上限）。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序（`samples.spec.ts` 查：演练时把一节写成「细节」，全量 E2E 失败了 2 个）。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`sampling-`、`constrained-`、`spec-dec-`、`draft-heads-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 「对比」题只写本页图示里真的画出来的对比，题干以「对照本页「图示」一节，」开头（用「，」不用「：」）：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`1904.09751` 是 2019，`2602.06036` 是 2026）。`papers` 按 arXiv id 排序，标题和别的页面已有的写法一致（2203.11171 在 self-consistency、sampling-strategies 两页写法相同；2312.07104 在 prefix-caching、constrained-decoding 两页写法相同）。页面里按 id 引用的论文都进 `papers`（每个页面任务的完整检查里有一条命令核对），没引用的不进。
  - **2026 年 6 月以后的论文（D36）：** 见 Design decision 13。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。本计划登记的见 Design decision 14。每个新登记的缩写在正文里第一次出现时写出全称或中文（词表的弹出说明不算）。
  - **写作口径：** 见 Design decision 7、8、10、11。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」或「降到原来的 1/x」，不写「缩小 x 倍」「少 x 倍」；完整检查里的 `grep` 查「缩小」「少…倍」（同一行里先有「少」后有「倍」就会命中，所以同一段里写倍数时不用「少」）；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`top_p_filter`、`candidate_tree`）；
    - 一句话里不出现两个全角冒号（页面标题里的冒号不算）。
  - 「6a」到「7c 审核后确认的事实」照用：给写作者看的话不要漏进页面（「窗口内」「带作者的限定」）；限定词要同步；注释跟着正文改；2026 年 6 月以后的论文 id 也不进图注和图里的字（D39）；多个版本时标版本；公式记号全页一致；孪生实现两边都有能区分方案的测试；人工看一遍要做全四种（1280 / 390 × 亮 / 暗）加悬停；事实核查改了一句，全页找同一说法的兄弟句；「它」紧跟在另一个主语后面时写出主语；两种做法叠加时不要写「或者」；百分点和百分比分开写；标题、`summary`、`stats`、词条是纯文字（D49）；数值性质写清条件；颜色词两个主题都成立（写「颜色淡」、主色、警示色，不写「越深 / 越浅」「浅色」「全白」）；论文自相矛盾时两个都写；比较的对象照论文；每页自己定义符号；面板的说明在 1280 上一行放下；结论还是推测看论文自己怎么说；只对部分情形成立的说法写条件；理由归给说这句话的论文；指向别页时目标页要真的讲到；答案里的代码块在 1280 不横向滚。
  - 「8a 审核后确认的事实」照用：基准测试的数带测试设置（没写的写「论文没写模型和 GPU」）；只对部分结构成立的话带条件，兄弟句一起改；同一个数在一页里只有一种写法；罗马数字的表号和节号不写；评审给的替换文字也要过缩写和禁用词检查；统计口径写清楚；一页里一个符号只有一个意思（spec-dec 页的接受率写 α、Chen 等的字母相反时写明）；测试里每个 `max(...)` 两边都走到、非默认参数也测、argmax 类的断言让最大值不在第一个位置、组件测试每一步断言没有 `<!-- -->`；新页的 AnnotatedCode 在 1280 上也不横向滚动（`pre-scroll.mjs` 的 `scrollingAc`）；red E2E 在构建时就失败时，另外证明 spec 不是空的。
  - **「8b 审核后确认的事实」（8c 起照用）：**
    - 事实核查改了一句，核查者同时列出页面上说同一件事的其他句子（summary、keyPoints、直觉、`<mark>`、Callout、答案、手撕引言），每处给出改法；本计划写页面时已经按这个对过一遍（例如「无损」的条件在四页的 keyPoints、直觉、Callout 和答案里一致）。
    - 词条的 `zh`、`desc` 也过禁用词检查（本计划的 `JSON`、`MTP`、`EAGLE` 三条查过）。
    - 「实测」只用于论文说测了的数；论文按公式算出来的（2211.17192 表 1 的 3.69 倍）写「按公式算的」「不是实测」。
    - 图的假设写全：影响读数的假设写进图注或答案（spec-dec 的图注写了接受相互独立、验证不多花时间；medusa-eagle-mtp 的图注写了 EAGLE 实际用树、MTP 只有 1 个深度）。
    - 对比题题干用「，」不用「：」；模型名在 keyPoints 里也加反引号（keyPoints 走 `renderInline`），`stats` 的 `label` 是纯文字、不加。
    - 孪生实现一起修：一边补了测试，另一边同样的缺口当场一起补。
    - 测试要分得出顺序类的错误实现（采样的四步换顺序、top-p 少留越过 p 的那一个、候选树的编号错位，各任务的变异清单里都有）。
    - 修复让某行代码变成多余时删掉它，变异清单里对应的一条随之作废，写进报告。
    - 命中层（D48）：所有命中路径在自己那一组里，可见的细线不被别的组的命中路径盖住；检查时沿细线取几十个点用 `elementFromPoint` 统计（Design decision 17），不要只看一个中点。不接指针的小字设 `pointer-events: none`。
    - 代理不碰别人的进程：只按自己启动时记下的 PID 结束进程。
    - red E2E 的变体：页面先被词表或 `related` 指向时构建会失败，可以把页面移走或把正文换成占位；本计划的四个页面任务都把 red E2E 排在登记缩写和改别的页面之前，构建不会失败，直接是 spec 的 16 个测试各自失败。报告里写明用的是哪种。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「Self-consistency 与投票聚合」「Best-of-N、PRM 引导的 beam search 与 MCTS」「SDPA 与 causal mask」「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」「Continuous batching：迭代级调度与 chunked prefill」「Diffusion 语言模型：masked diffusion、LLaDA 与 block diffusion」，以及本计划的四页「采样策略：temperature、top-k、top-p 与 min-p」「Constrained decoding 与结构化输出」「投机解码：draft–verify 与无损的拒绝采样」「Medusa、EAGLE 与 MTP：自带的草稿头」。
  - 指向还没有的页面和模块只写纯文字，不加链接（Design decision 3）。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出，在 1280 宽下检查维度表。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行；答案里的公式要短；公式里的中文 `\text{…}` 也算宽度；量每个 display 的余量是不是负的，不要只看能不能滚动。
  - 代码块宽度（7c、8a 的教训）：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`scrollWidth − clientWidth ≤ 0`），注释写短、不要对齐注释，长的一行拆成两行；每个页面任务的量宽度一步用 `pre-scroll.mjs` 核对。
  - 表格余量：维度表在 1280 上的余量至少 30px（CI 的 Linux 字体约宽 1.2%）。格子写短，要说的放进答案和图下的说明。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里公式以外不要写 `{`、`}`（constrained-decoding 的 `{"n":` 这类字符写在反引号里）。`ComparePanel` 的 `note`、`from` 是纯文字，反引号会原样显示，不要在里面写反引号。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`；主色方块上的字用 `--on-accent`。本计划没有新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`smp__`（Task 1）、`cdx__`（Task 3）、`sdx__`（Task 5）、`dhx__`（Task 7）。
  - HTML 元素（读数的行）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - 要接鼠标的 SVG 方块不要 `fill: none`（接不到指针事件）：用表面色或警示色的底填充；细线加透明的命中线（Design decision 17）。
  - SVG 里的文字宽度要实测（D43）：见 Design decision 17。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点，或者把变量放进自己的元素（组件已经这样写了）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 手机上的点击：E2E 在 390 的项目里用 `tap`，不用 `click`（`viz-helpers.ts` 的 `point()` 已经这样做）。Stepper 的按钮、Explorable 的滑块用 `hydrate()` 等水合以后再操作。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6、8 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落、答案里的一句）。
  - 代码块末尾的换行只是排版，不算在原文里；原文是一整句时，替换只换这一句。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行（代码块的第一行不是空行）。
  - 原文是 8c 之前就有的那些，对不上时按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`inference/sampling-strategies/`）。
- **分支与提交：** 在 `plan-8c-sampling-constrained-spec` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`；`node_modules` 可能是符号链接）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链（「7a 审核后确认的事实」）；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/sampling-strategies.ts`、`src/components/viz/SamplingExplorer.tsx`、`tests/unit/sampling-strategies.test.tsx`（新） | 温度和三种截断、两个预设，sampling-strategies 的 Explorable | 1 |
| `src/styles/viz.css`（末尾追加） | `smp__`、`cdx__`、`sdx__`、`dhx__` 各一节 | 1、3、5、7 |
| `solutions/inference/sampling_strategies.py` + `test_sampling_strategies.py`（新） | 温度、top-k、top-p、min-p 和采样（NumPy） | 2 |
| `src/content/topics/inference/sampling-strategies.mdx`（新；Task 4、6 改 `related` 和一句） | 知识点内容 | 2 |
| `src/content/topics/reasoning/self-consistency.mdx`（改） | 一句指向、`related` | 2 |
| `tests/e2e/sampling-strategies.spec.ts`、`constrained-decoding.spec.ts`、`speculative-decoding.spec.ts`、`medusa-eagle-mtp.spec.ts`（新；前三个在后面的任务里改「指过来的页」那个测试） | 每个新知识点的 E2E，也查别的页面指过来 | 2、4、6、8 |
| `src/lib/constrained-decoding.ts`、`src/components/viz/ConstrainedStepper.tsx`、`tests/unit/constrained-decoding.test.tsx`（新） | 玩具自动机、词表、索引、mask、jump-forward，constrained-decoding 的 Stepper | 3 |
| `solutions/inference/constrained_decoding.py` + `test_constrained_decoding.py`（新） | 自动机、token 索引、mask、jump-forward 和重新分词、约束下的 greedy（纯 Python） | 4 |
| `src/content/topics/inference/constrained-decoding.mdx`（新；Task 6 改 `related` 和一句） | 知识点内容 | 4 |
| `src/data/glossary.ts`（改） | 登记 `JSON`（Task 4）、`MTP`、`EAGLE`（Task 8） | 4、8 |
| `src/lib/speculative-decoding.ts`、`src/components/viz/SpecDecodeExplorer.tsx`、`tests/unit/speculative-decoding.test.tsx`（新） | τ、加速和最好的 γ，speculative-decoding 的 Explorable | 5 |
| `solutions/inference/speculative_decoding.py` + `test_speculative_decoding.py`（新） | 残差分布、一轮验证、整段生成、分布检验和公式（NumPy） | 6 |
| `src/content/topics/inference/speculative-decoding.mdx`（新；Task 8 改 `related` 和一句） | 知识点内容 | 6 |
| `src/content/topics/inference/prefill-decode.mdx`、`tests/e2e/prefill-decode.spec.ts`（改，8a 的页，8b 改过） | 一句指向、`related`、`#related a` 的个数 | 6 |
| `src/lib/draft-heads.ts`、`src/components/viz/DraftHeadsPanel.tsx`、`tests/unit/draft-heads.test.tsx`（新） | 四种草稿的面板、候选树，medusa-eagle-mtp 的 Compare 面板 | 7 |
| `solutions/inference/medusa_eagle_mtp.py` + `test_medusa_eagle_mtp.py`（新） | 候选树、树形 mask、greedy 树验证（NumPy） | 8 |
| `src/content/topics/inference/medusa-eagle-mtp.mdx`（新） | 知识点内容 | 8 |
| `src/content/topics/architectures/diffusion-lm.mdx`（改） | 一句指向、`related` | 8 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–8 |

## 预期的数字

**基线：** 计划作者在 `main` 的 `78af3a2`（8b 合并、审核修正都做完）的副本上跑了一遍完整检查，又在上面逐个任务演练、再在另一份新副本上从头重放了一遍：Vitest 91 个文件 690 个测试、pytest 480、69 页、E2E `911 passed`、`11 skipped`、题库 300 道（概念 92、对比 55、计算 52、开放 57、手撕 44），首页「推理优化」的卡片是「7 个知识点 · 37 题」，「手撕代码」是「50 个知识点 · 49 题」。和「8b 决定」里的终态一样。

> `main` 在 8c 开始前如果又有提交改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（8b 终态） | 91 / 690 | 480 | 69 | 911 / 11 | 300 | — |
| Task 1 | 92 / 705 | 480 | 69 | 911 / 11 | 300 | `sampling-strategies.test.tsx` 15 个 |
| Task 2 | 92 / 705 | 497 | 70 | 929 / 11 | 305 | `test_sampling_strategies.py` 17 个；本页 1 页；`sampling-strategies.spec.ts` 8 个 × 2 个项目 + samples 2 个 |
| Task 3 | 93 / 720 | 497 | 70 | 929 / 11 | 305 | `constrained-decoding.test.tsx` 15 个 |
| Task 4 | 93 / 720 | 507 | 71 | 947 / 11 | 310 | `test_constrained_decoding.py` 10 个；`constrained-decoding.spec.ts` 8 × 2 + 2 |
| Task 5 | 94 / 729 | 507 | 71 | 947 / 11 | 310 | `speculative-decoding.test.tsx` 9 个 |
| Task 6 | 94 / 729 | 516 | 72 | 965 / 11 | 316 | `test_speculative_decoding.py` 9 个；`speculative-decoding.spec.ts` 8 × 2 + 2 |
| Task 7 | 95 / 737 | 516 | 72 | 965 / 11 | 316 | `draft-heads.test.tsx` 8 个 |
| Task 8 | 95 / 737 | 523 | 73 | 983 / 11 | 321 | `test_medusa_eagle_mtp.py` 7 个；`medusa-eagle-mtp.spec.ts` 8 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。

**站点级的数字：**
- 题库：Task 2 后 305 道（概念 92、对比 56、计算 53、开放 59、手撕 45），Task 4 后 310 道（94、57、53、60、46），Task 6 后 316 道（96、58、54、61、47），Task 8 后 321 道（概念 98、对比 59、计算 54、开放 62、手撕 48）。8c 加了 21 道：sampling-strategies 5（对比、计算、手撕各 1，开放 2）、constrained-decoding 5（概念 2，对比、开放、手撕各 1）、speculative-decoding 6（概念 2，对比、计算、开放、手撕各 1）、medusa-eagle-mtp 5（概念 2，对比、开放、手撕各 1）。
- 首页卡片：「推理优化」从「7 个知识点 · 37 题」到 Task 2 后「8 个知识点 · 42 题」、Task 4 后「9 个知识点 · 47 题」、Task 6 后「10 个知识点 · 53 题」、Task 8 后「11 个知识点 · 58 题」；「手撕代码」从「50 个知识点 · 49 题」到 Task 2 后「51 个知识点 · 50 题」、Task 4 后「52 个知识点 · 51 题」、Task 6 后「53 个知识点 · 52 题」、Task 8 后「54 个知识点 · 53 题」（四页都有 `## 手撕` 一节和一道手撕题）；其他模块不变。
- 模块页 `/inference/`：Task 8 后 11 张卡片，sampling-strategies、constrained-decoding、medusa-eagle-mtp 写「5 道面试题 · 含手撕」，speculative-decoding 写「6 道面试题 · 含手撕」。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6、8 的完整检查用 `grep` 核对一次题数。

---

## Tasks

### Task 1: sampling-strategies 的图（`SamplingExplorer`）

**推荐模型：** standard（温度、三种截断和重新归一化；数都按公式精确算）

**Files:**
- Create: `src/lib/sampling-strategies.ts`、`src/components/viz/SamplingExplorer.tsx`、`tests/unit/sampling-strategies.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `smp__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`src/lib/attention.ts` 的 `softmax(logits)`（`-Infinity` 的项权重为 0）和 `entropy(p)`（自然对数）；`Explorable`（`params` 里的 `step`）、`Board`。页面里用 `<SamplingExplorer client:visible />`（Task 2）。
- Produces：
  - `src/lib/sampling-strategies.ts`：`SpPreset`（`key: 'sharp' | 'flat'`、`label`、`tokens`、`logits`）、`SP_PRESETS`（尖锐：「床前明月」后面 `光 下 照 饭 车 狗 跑 书 钱 鞋 雨 鱼`，logits `5, 3, 2.5, 0, -0.2, …, -1.6`；平坦：「今天心情很」后面 `好 差 棒 乱 累 美 平 爽 烦 糟 绿 方`，logits `1.2, 1.1, …, 0.3, -1.5, -2`）、`SpSettings`（`T`、`k`、`p`、`minP`）、`applyTemperature(z, T)`、`topKFilter(z, k)`（并列的都留下，`k ≤ 0` 或 `k ≥` 词表大小时不截）、`topPFilter(z, p)`（越过 `p` 的那一个也留下，并列的按下标，`p ≥ 1` 时不截）、`minPFilter(z, minP)`（`minP ≤ 0` 时不截）、`SpStage`（`'topk' | 'topp' | 'minp'`）、`SpResult`（`tempered`、`final`、`cutBy`、`after`、`minPThreshold`）、`spRun(logits, settings)`（温度 → top-k → top-p → min-p）、滑块 `SP_S`、`SP_T`（1 到 30，除以 10）、`SP_K`（1 到 12，12 是不截）、`SP_P`（50 到 100，步长 5，除以 100）、`SP_M`（0 到 50，步长 5，除以 100）、`spSettings(t, k, p, m)`、`fmt2`；几何 `SP`（`W` 300、`H` 160、`X0` 30、`X1` 294、`PITCH` 22、`BAR` 8、`Y0` 124、`Y1` 12、`LABEL_Y` 137、`MARK_Y` 150）、`spCx(i)`、`spY(prob)`、`spCut(n)`、`SP_Y_TICKS`。
  - `src/components/viz/SamplingExplorer.tsx`：`SamplingPlot({ preset, settings })`（单元测试用）和默认导出 `SamplingExplorer`。`div.smp[data-preset]`，SVG 里温度之后的概率 `g.smp__temp[data-hl="temp"]`（灰色的柱）、截断以后的概率 `g.smp__final[data-hl="renorm"]`（主色的柱，`rect[data-i]`，截掉的没有）、token 的字 `text.smp__tok`（截掉的加 `smp__tok--cut`）、截掉的标记 `text.smp__mark[data-hl="topk|topp|minp"]`（`k`、`p`、`m`）、top-k 的竖线 `g.smp__k[data-hl="topk"]`、top-p 的竖线 `g.smp__p[data-hl="topp"]`、min-p 的横线 `g.smp__m[data-hl="minp"]`（每条线是 `line.smp__hit` 加 `line.smp__line`，这一步开着才画）；读数 `div.smp__read` 三行：`p.smp__row[data-hl="temp"]`（`b[data-v="q0"]`、`b[data-v="h0"]`）、`p.smp__stages`（三个 `span.smp__cell`，开着时带 `data-hl`，`b[data-v="topk"]`、`[data-v="topp"]`、`[data-v="minp"]` 写「n 个」或「不截」）、`p.smp__row[data-hl="renorm"]`（`b[data-v="kept"]`、`[data-v="top"]`、`[data-v="h1"]`）。滑块名：「预设」「温度」「top-k」「top-p」「min-p」。
  - 联动 key：`temp`、`topk`、`topp`、`minp`、`renorm`。Task 2 的 `sampling_strategies.py` 五个都用。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/sampling-strategies.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { SamplingPlot } from '../../src/components/viz/SamplingExplorer';
import { entropy, softmax } from '../../src/lib/attention';
import { applyTemperature, minPFilter, SP, SP_PRESETS, spCut, spCx, spRun, spSettings, spY, topKFilter, topPFilter } from '../../src/lib/sampling-strategies';

const [SHARP, FLAT] = SP_PRESETS;
const run = (preset: (typeof SP_PRESETS)[number], T: number, k: number, p: number, minP: number) => spRun(preset.logits, { T, k, p, minP });
const kept = (z: number[]) => z.map((v, i) => (v > -Infinity ? i : -1)).filter((i) => i >= 0);
const v = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('sampling-strategies filters', () => {
  it('the presets: 12 tokens each, logits strictly decreasing (no ties on the figure)', () => {
    for (const s of SP_PRESETS) {
      expect(s.tokens).toHaveLength(12);
      expect(s.logits).toHaveLength(12);
      for (let i = 1; i < 12; i++) expect(s.logits[i]).toBeLessThan(s.logits[i - 1]);
    }
  });
  it('temperature divides the logits: low T tends to the argmax, higher T raises the entropy', () => {
    expect(applyTemperature([2, 1, -1], 0.5)).toEqual([4, 2, -2]);
    expect(Math.max(...softmax(applyTemperature([...SHARP.logits], 0.1)))).toBeGreaterThan(0.9999999);
    for (const s of SP_PRESETS) {
      const h = [0.5, 1, 1.5, 2, 2.5, 3].map((T) => entropy(run(s, T, 12, 1, 0).tempered));
      for (let i = 1; i < h.length; i++) expect(h[i]).toBeGreaterThan(h[i - 1]);
      expect(h[5]).toBeLessThan(Math.log(12));
    }
  });
  it('top-k keeps the k largest and every tie at the k-th value; k off or k >= the vocabulary changes nothing', () => {
    expect(kept(topKFilter([1, 3, 2, 0], 2))).toEqual([1, 2]);
    expect(kept(topKFilter([3, 2, 2, 1], 2))).toEqual([0, 1, 2]);
    expect(topKFilter([3, 2, 1], 3)).toEqual([3, 2, 1]);
    expect(topKFilter([3, 2, 1], 0)).toEqual([3, 2, 1]);
    // 温度不改变 logit 的大小顺序，top-k 留下的集合和温度无关
    expect(run(SHARP, 0.5, 4, 1, 0).cutBy).toEqual(run(SHARP, 3, 4, 1, 0).cutBy);
  });
  it('top-p keeps the smallest head reaching p, including the token that crosses p; ties go by index; p = 1 changes nothing', () => {
    const z = [0.5, 0.3, 0.2].map(Math.log);
    expect(kept(topPFilter(z, 0.45))).toEqual([0]);
    expect(kept(topPFilter(z, 0.6))).toEqual([0, 1]);
    expect(kept(topPFilter(z, 0.85))).toEqual([0, 1, 2]);
    expect(kept(topPFilter([0.2, 0.5, 0.3].map(Math.log), 0.6))).toEqual([1, 2]);
    expect(kept(topPFilter([1, 1, 1, 1], 0.3))).toEqual([0, 1]);
    expect(topPFilter(z, 1)).toEqual(z);
  });
  it('min-p keeps the tokens with at least min-p times the largest probability; min-p = 0 changes nothing', () => {
    const z = [0.6, 0.3, 0.07, 0.03].map(Math.log);
    expect(kept(minPFilter(z, 0.1))).toEqual([0, 1, 2]);
    expect(kept(minPFilter(z, 0.2))).toEqual([0, 1]);
    expect(kept(minPFilter([0.3, 0.25, 0.25, 0.2].map(Math.log), 0.1))).toEqual([0, 1, 2, 3]);
    expect(minPFilter(z, 0)).toEqual(z);
    // 只看和最大概率的比：先截掉一部分、重新归一化，min-p 截掉的还是那几个
    expect(kept(minPFilter(topKFilter(z, 3), 0.2))).toEqual([0, 1]);
  });
});

describe('sampling-strategies on the figure', () => {
  it('the default (sharp, T 1, top-p 0.9) keeps 光 and 下', () => {
    const r = run(SHARP, 1, 12, 0.9, 0);
    expect(r.after).toEqual({ topk: 12, topp: 2, minp: 2 });
    expect(r.final[0]).toBeCloseTo(0.880797, 6);
    expect(r.final.slice(2)).toEqual(Array(10).fill(0));
    expect(r.cutBy).toEqual([null, null, ...Array(10).fill('topp')]);
  });
  it('the sharp preset at T 2: top-p needs 8 tokens to reach 0.9, min-p 0.1 keeps 3; at T 3 min-p keeps all 12, top-p 10', () => {
    expect(run(SHARP, 2, 12, 0.9, 0).after.minp).toBe(8);
    expect(run(SHARP, 2, 12, 1, 0.1).after.minp).toBe(3);
    expect(run(SHARP, 3, 12, 1, 0.1).after.minp).toBe(12);
    expect(run(SHARP, 3, 12, 0.9, 0).after.minp).toBe(10);
    expect(run(SHARP, 2, 12, 1, 0.1).minPThreshold).toBeCloseTo(0.0461624, 6);
  });
  it('the flat preset at T 1: top-k 5 drops five plausible tokens, top-p 0.9 keeps 9, min-p 0.1 keeps 10', () => {
    expect(run(FLAT, 1, 5, 1, 0).after.minp).toBe(5);
    expect(run(FLAT, 1, 12, 0.9, 0).after.minp).toBe(9);
    expect(run(FLAT, 1, 12, 1, 0.1).after.minp).toBe(10);
    expect(run(FLAT, 1.5, 12, 1, 0.1).after.minp).toBe(12);
  });
  it('top-p runs on the renormalised top-k distribution, so top-k then top-p can keep fewer than both alone', () => {
    const r = run(SHARP, 2, 5, 0.9, 0);
    expect(r.after).toEqual({ topk: 5, topp: 3, minp: 3 });
    expect(r.cutBy).toEqual([null, null, null, 'topp', 'topp', ...Array(7).fill('topk')]);
    expect(run(SHARP, 2, 12, 0.9, 0).after.topp).toBe(8);
  });
  it('a cut token is marked by the first stage that drops it; the final distribution sums to 1', () => {
    const r = run(SHARP, 2, 9, 0.95, 0.1);
    expect(r.cutBy.slice(3)).toEqual(['minp', 'minp', 'minp', 'minp', 'minp', 'topp', 'topk', 'topk', 'topk']);
    expect(r.final.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(spSettings(7, 40, 95, 5)).toEqual({ T: 0.7, k: 40, p: 0.95, minP: 0.05 });
  });
  it('the geometry fits: bars inside the plot, cut lines on the token boundaries', () => {
    expect(spY(1)).toBe(SP.Y1);
    expect(spY(0)).toBe(SP.Y0);
    expect(spCx(0) - SP.BAR - 1).toBeGreaterThanOrEqual(SP.X0);
    expect(spCx(11) + 1 + SP.BAR).toBeLessThanOrEqual(SP.X1);
    expect(spCut(12)).toBe(SP.X1);
    expect(spCut(2)).toBe((spCx(1) + spCx(2)) / 2);
  });
});

describe('SamplingPlot', () => {
  it('the default readouts, the top-p line and ten tokens marked p', () => {
    const html = renderToStaticMarkup(<SamplingPlot preset={SHARP} settings={spSettings(10, 12, 90, 0)} />);
    expect([v(html, 'q0'), v(html, 'h0'), v(html, 'topk'), v(html, 'topp'), v(html, 'minp'), v(html, 'kept'), v(html, 'top'), v(html, 'h1')]).toEqual(['0.80', '0.74', '不截', '2 个', '不截', '2', '0.88', '0.37']);
    expect(count(html, /class="smp__p"/g)).toBe(1);
    expect(count(html, /class="smp__k"/g)).toBe(0);
    expect(count(html, /class="smp__m"/g)).toBe(0);
    expect(count(html, /class="smp__mark" data-hl="topp"/g)).toBe(10);
    expect(count(html, /data-hl="topp"/g)).toBe(12);
    expect(count(html, /data-hl="topk"/g)).toBe(0);
    expect(count(html, /class="smp__tok smp__tok--cut"/g)).toBe(10);
    expect(html.match(/<g class="smp__final"[^>]*>(.*?)<\/g>/)?.[1].match(/<rect/g)).toHaveLength(2);
    expect(html).toContain(`viewBox="0 0 ${SP.W} ${SP.H}"`);
    expect(html).not.toContain('<!-- -->');
  });
  it('all three stages on: both cut lines, the min-p threshold and the marks by stage', () => {
    const html = renderToStaticMarkup(<SamplingPlot preset={SHARP} settings={spSettings(20, 9, 95, 10)} />);
    expect([v(html, 'topk'), v(html, 'topp'), v(html, 'minp'), v(html, 'kept')]).toEqual(['9 个', '8 个', '3 个', '3']);
    expect(count(html, /class="smp__hit"/g)).toBe(3);
    expect(count(html, /class="smp__mark" data-hl="minp"[^>]*>m</g)).toBe(5);
    expect(count(html, /class="smp__mark" data-hl="topk"[^>]*>k</g)).toBe(3);
    expect(count(html, /data-hl="minp"/g)).toBe(1 + 1 + 5);
    expect(html).toContain(`x1="${spCut(9)}"`);
    expect(html).toContain(`y1="${spY(0.1 * Math.max(...run(SHARP, 2, 9, 0.95, 0.1).tempered))}"`);
  });
  it('min-p alone at T 3 on the sharp preset cuts nothing: the threshold is drawn, no token is marked', () => {
    const html = renderToStaticMarkup(<SamplingPlot preset={SHARP} settings={spSettings(30, 12, 100, 10)} />);
    expect([v(html, 'minp'), v(html, 'kept'), v(html, 'h0'), v(html, 'h1')]).toEqual(['12 个', '12', '2.17', '2.17']);
    expect(count(html, /class="smp__m"/g)).toBe(1);
    expect(count(html, /class="smp__mark"/g)).toBe(0);
    expect(count(html, /smp__tok--cut/g)).toBe(0);
  });
  it('the flat preset with top-k 5: the k line after the fifth token, the stage cells without a key when off', () => {
    const html = renderToStaticMarkup(<SamplingPlot preset={FLAT} settings={spSettings(10, 5, 100, 0)} />);
    expect([v(html, 'topk'), v(html, 'topp'), v(html, 'kept'), v(html, 'top'), v(html, 'h1')]).toEqual(['5 个', '不截', '5', '0.24', '1.60']);
    expect(html).toContain(`x1="${spCut(5)}"`);
    expect(count(html, /<span class="smp__cell">/g)).toBe(2);
    expect(html).toContain('data-preset="flat"');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/sampling-strategies.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/SamplingExplorer'`（或 `../../src/lib/sampling-strategies`）。

- [ ] **Step 3: 截断和几何**

新建 `src/lib/sampling-strategies.ts`：

```ts
/**
 * sampling-strategies「图示」：12 个 token 的玩具 logits，先除以温度，再依次做 top-k、top-p、min-p，最后重新归一化（示意）。
 * 顺序和 Hugging Face transformers 一样：温度 → top-k → top-p → min-p；top-p 和 min-p 都在上一步重新归一化之后的分布上算。
 * 被截掉的 token 的 logit 记成 -Infinity，softmax 之后概率是 0。和 solutions/inference/sampling_strategies.py 是同一套算法。
 */
import { softmax } from './attention';

export interface SpPreset {
  key: 'sharp' | 'flat';
  label: string;
  /** 12 个候选 token，按 logit 从大到小排好 */
  tokens: readonly string[];
  logits: readonly number[];
}
/** 尖锐：「床前明月」后面几乎只能是「光」，另有两个说得通的字，九个不靠谱的字的 logit 挤在 0 附近；平坦：「今天心情很」后面十个字都说得通，最后两个不靠谱 */
export const SP_PRESETS: readonly SpPreset[] = [
  { key: 'sharp', label: '尖锐（床前明月）', tokens: ['光', '下', '照', '饭', '车', '狗', '跑', '书', '钱', '鞋', '雨', '鱼'], logits: [5, 3, 2.5, 0, -0.2, -0.4, -0.6, -0.8, -1, -1.2, -1.4, -1.6] },
  { key: 'flat', label: '平坦（今天心情很）', tokens: ['好', '差', '棒', '乱', '累', '美', '平', '爽', '烦', '糟', '绿', '方'], logits: [1.2, 1.1, 1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, -1.5, -2] },
];

export interface SpSettings {
  T: number;
  /** k ≥ 词表大小时不截 */
  k: number;
  /** p ≥ 1 时不截 */
  p: number;
  /** minP ≤ 0 时不截 */
  minP: number;
}

export const applyTemperature = (z: readonly number[], T: number): number[] => z.map((v) => v / T);

/** top-k：留下 logit 不小于第 k 大的 token，和第 k 个并列的都留下（Hugging Face 的做法） */
export function topKFilter(z: readonly number[], k: number): number[] {
  if (k <= 0 || k >= z.length) return [...z];
  const kth = [...z].sort((a, b) => b - a)[k - 1];
  return z.map((v) => (v >= kth ? v : -Infinity));
}

/** top-p：按概率从大到小（并列的按下标）累加，留下累计概率第一次达到 p 时的那些 token，越过 p 的那一个也留下 */
export function topPFilter(z: readonly number[], p: number): number[] {
  if (p >= 1) return [...z];
  const probs = softmax([...z]);
  const order = probs.map((_, i) => i).sort((a, b) => probs[b] - probs[a] || a - b);
  const keep = new Set<number>();
  let cum = 0;
  for (const i of order) {
    keep.add(i);
    cum += probs[i];
    if (cum >= p) break;
  }
  return z.map((v, i) => (keep.has(i) ? v : -Infinity));
}

/** min-p：留下概率不低于 minP × 最大概率的 token；阈值跟着最大概率缩放 */
export function minPFilter(z: readonly number[], minP: number): number[] {
  if (minP <= 0) return [...z];
  const probs = softmax([...z]);
  const thr = minP * Math.max(...probs);
  return z.map((v, i) => (probs[i] >= thr ? v : -Infinity));
}

export type SpStage = 'topk' | 'topp' | 'minp';
export interface SpResult {
  /** 只除以温度、没截断的分布 */
  tempered: number[];
  /** 截断、重新归一化之后的分布 */
  final: number[];
  /** 每个 token 被哪一步截掉，留下的是 null */
  cutBy: (SpStage | null)[];
  /** 每一步之后还剩几个 token */
  after: Record<SpStage, number>;
  /** min-p 的阈值，按温度之后的分布算（min-p 只看和最大概率的比，前两步的重新归一化不改变这个比） */
  minPThreshold: number | null;
}

const alive = (z: number[]) => z.filter((v) => v > -Infinity).length;

export function spRun(logits: readonly number[], s: SpSettings): SpResult {
  const z0 = applyTemperature(logits, s.T);
  const zk = topKFilter(z0, s.k);
  const zp = topPFilter(zk, s.p);
  const zm = minPFilter(zp, s.minP);
  const tempered = softmax(z0);
  const cutBy = zm.map((v, i): SpStage | null => (zk[i] === -Infinity ? 'topk' : zp[i] === -Infinity ? 'topp' : v === -Infinity ? 'minp' : null));
  return {
    tempered,
    final: softmax(zm),
    cutBy,
    after: { topk: alive(zk), topp: alive(zp), minp: alive(zm) },
    minPThreshold: s.minP > 0 ? s.minP * Math.max(...tempered) : null,
  };
}

/** 滑块：预设、温度 0.1 到 3（滑块值除以 10）、k 1 到 12（12 是不截）、p 0.5 到 1（除以 100，1 是不截）、min-p 0 到 0.5（除以 100，0 是不截） */
export const SP_S = { min: 0, max: 1, initial: 0 } as const;
export const SP_T = { min: 1, max: 30, initial: 10 } as const;
export const SP_K = { min: 1, max: 12, initial: 12 } as const;
export const SP_P = { min: 50, max: 100, step: 5, initial: 90 } as const;
export const SP_M = { min: 0, max: 50, step: 5, initial: 0 } as const;
export const spSettings = (t: number, k: number, p: number, m: number): SpSettings => ({ T: t / 10, k, p: p / 100, minP: m / 100 });

/** 读数和滑块里的数：概率、熵保留两位小数 */
export const fmt2 = (x: number): string => x.toFixed(2);

/** 几何（viewBox 300 × 160）：12 个 token 每个占 22，左边灰色的柱是温度之后的概率，右边主色的柱是截断、重新归一化之后的；纵轴概率 0 到 1 */
export const SP = { W: 300, H: 160, X0: 30, X1: 294, PITCH: 22, BAR: 8, Y0: 124, Y1: 12, LABEL_Y: 137, MARK_Y: 150 } as const;
export const spCx = (i: number): number => SP.X0 + SP.PITCH * i + SP.PITCH / 2;
export const spY = (prob: number): number => SP.Y0 - prob * (SP.Y0 - SP.Y1);
/** 第 n 个 token 后面的分隔线（留下前 n 个时截断线画在这里） */
export const spCut = (n: number): number => SP.X0 + SP.PITCH * n;
export const SP_Y_TICKS = [0, 0.25, 0.5, 0.75, 1];
```

顺序（Design decision 4）：温度 → top-k → top-p → min-p，和 Hugging Face transformers 的 `_get_logits_processor` 一样，每一步在上一步重新归一化以后的分布上算。所以 top-p 在 top-k 之后时，累计的是 top-k 留下的那几个重新归一化以后的概率，留下的可能比两者单独留下的交集还少（单元测试里尖锐、温度 2、top-k 5、top-p 0.9 只剩 3 个）。min-p 只看和最大概率的比，最大的那个 token 前两步不会被截，所以 min-p 的阈值按温度之后的分布画，截掉的和放在哪一步无关。两个预设的 logits 严格递减，图上没有并列；并列的规则由 `topKFilter`、`topPFilter` 的测试单独检查。

- [ ] **Step 4: 组件**

新建 `src/components/viz/SamplingExplorer.tsx`：

```tsx
import { entropy } from '../../lib/attention';
import {
  fmt2,
  SP,
  SP_K,
  SP_M,
  SP_P,
  SP_PRESETS,
  SP_S,
  SP_T,
  SP_Y_TICKS,
  spCut,
  spCx,
  spRun,
  spSettings,
  spY,
  type SpPreset,
  type SpSettings,
  type SpStage,
} from '../../lib/sampling-strategies';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  preset: SpPreset;
  settings: SpSettings;
}

const MARK: Record<SpStage, string> = { topk: 'k', topp: 'p', minp: 'm' };

/** 一步截断之后剩几个：这一步没开时写「不截」，不带联动 key */
function StageCell({ stage, name, on, n }: { stage: SpStage; name: string; on: boolean; n: number }) {
  return (
    <span className="smp__cell" data-hl={on ? stage : undefined}>
      {`${name} `}
      <b data-v={stage}>{on ? `${n} 个` : '不截'}</b>
    </span>
  );
}

/**
 * 12 个 token 按 logit 从大到小排开，每个 token 两根柱：左边灰色的是只除以温度的概率，右边主色的是截断、重新归一化之后的概率（截掉的没有）。
 * 竖的虚线是 top-k 截在哪，竖的实线是 top-p 截在哪，警示色的横线是 min-p 的阈值（按灰色的柱量）；截掉的 token 下面标着是哪一步截的。
 * 联动 key：temp（灰色的柱和温度那一行读数）、topk / topp / minp（各自的线、截掉的标记和读数里那一格）、renorm（主色的柱和最后一行读数）。
 */
export function SamplingPlot({ preset, settings }: Props) {
  const r = spRun(preset.logits, settings);
  const kept = r.after.minp;
  const on = { topk: settings.k < preset.logits.length, topp: settings.p < 1, minp: settings.minP > 0 };
  const top = Math.max(...r.final);
  return (
    <div className="smp" data-preset={preset.key}>
      <Board width={SP.W} height={SP.H} label={`${preset.label}，温度 ${settings.T.toFixed(1)}：截断以后留下 ${kept} 个 token，最大的概率 ${fmt2(top)}`}>
        {SP_Y_TICKS.map((t) => (
          <g key={t}>
            <line className="smp__grid" x1={SP.X0} y1={spY(t)} x2={SP.X1} y2={spY(t)} />
            <text className="smp__tick" x={SP.X0 - 3} y={spY(t) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        <g className="smp__temp" data-hl="temp">
          {r.tempered.map((q, i) => (
            <rect key={i} x={spCx(i) - SP.BAR - 1} y={spY(q)} width={SP.BAR} height={SP.Y0 - spY(q)} />
          ))}
        </g>
        <g className="smp__final" data-hl="renorm">
          {r.final.map((q, i) => (q > 0 ? <rect key={i} data-i={i} x={spCx(i) + 1} y={spY(q)} width={SP.BAR} height={SP.Y0 - spY(q)} /> : null))}
        </g>
        <line className="smp__axis" x1={SP.X0} y1={SP.Y0} x2={SP.X1} y2={SP.Y0} />
        {preset.tokens.map((t, i) => (
          <text key={t} className={r.cutBy[i] ? 'smp__tok smp__tok--cut' : 'smp__tok'} x={spCx(i)} y={SP.LABEL_Y} textAnchor="middle">
            {t}
          </text>
        ))}
        {r.cutBy.map((c, i) =>
          c ? (
            <text key={i} className="smp__mark" data-hl={c} x={spCx(i)} y={SP.MARK_Y} textAnchor="middle">
              {MARK[c]}
            </text>
          ) : null,
        )}
        {on.topk && (
          <g className="smp__k" data-hl="topk">
            <line className="smp__hit" x1={spCut(r.after.topk)} y1={SP.Y1} x2={spCut(r.after.topk)} y2={SP.Y0} />
            <line className="smp__line" x1={spCut(r.after.topk)} y1={SP.Y1} x2={spCut(r.after.topk)} y2={SP.Y0} />
          </g>
        )}
        {on.topp && (
          <g className="smp__p" data-hl="topp">
            <line className="smp__hit" x1={spCut(r.after.topp)} y1={SP.Y1} x2={spCut(r.after.topp)} y2={SP.Y0} />
            <line className="smp__line" x1={spCut(r.after.topp)} y1={SP.Y1} x2={spCut(r.after.topp)} y2={SP.Y0} />
          </g>
        )}
        {r.minPThreshold !== null && (
          <g className="smp__m" data-hl="minp">
            <line className="smp__hit" x1={SP.X0} y1={spY(r.minPThreshold)} x2={SP.X1} y2={spY(r.minPThreshold)} />
            <line className="smp__line" x1={SP.X0} y1={spY(r.minPThreshold)} x2={SP.X1} y2={spY(r.minPThreshold)} />
          </g>
        )}
      </Board>
      <div className="smp__read mono">
        <p className="smp__row" data-hl="temp">
          {`温度 ${settings.T.toFixed(1)}：最大的概率 `}
          <b data-v="q0">{fmt2(Math.max(...r.tempered))}</b>
          {'，熵 '}
          <b data-v="h0">{fmt2(entropy(r.tempered))}</b>
          {' nat'}
        </p>
        <p className="smp__row smp__stages">
          {'依次截断：'}
          <StageCell stage="topk" name="top-k" on={on.topk} n={r.after.topk} />
          {' → '}
          <StageCell stage="topp" name="top-p" on={on.topp} n={r.after.topp} />
          {' → '}
          <StageCell stage="minp" name="min-p" on={on.minp} n={r.after.minp} />
        </p>
        <p className="smp__row" data-hl="renorm">
          {'重新归一化：留下 '}
          <b data-v="kept">{kept}</b>
          {' 个，最大的概率 '}
          <b data-v="top">{fmt2(top)}</b>
          {'，熵 '}
          <b data-v="h1">{fmt2(entropy(r.final))}</b>
          {' nat'}
        </p>
      </div>
    </div>
  );
}

/** 选一个预设，拖动温度、top-k、top-p、min-p，看留下哪些 token、重新归一化以后的概率（sampling-strategies 页「图示」） */
export default function SamplingExplorer() {
  return (
    <Explorable
      label="12 个候选 token 的玩具 logits：选尖锐或平坦的预设，拖动温度和三种截断，看留下哪些 token、重新归一化以后的概率和熵"
      params={[
        { key: 's', label: '预设', min: SP_S.min, max: SP_S.max, initial: SP_S.initial, format: (v) => SP_PRESETS[v].label },
        { key: 't', label: '温度', min: SP_T.min, max: SP_T.max, initial: SP_T.initial, format: (v) => (v / 10).toFixed(1) },
        { key: 'k', label: 'top-k', min: SP_K.min, max: SP_K.max, initial: SP_K.initial, format: (v) => (v === SP_K.max ? '不截' : String(v)) },
        { key: 'p', label: 'top-p', min: SP_P.min, max: SP_P.max, step: SP_P.step, initial: SP_P.initial, format: (v) => (v === SP_P.max ? '不截' : fmt2(v / 100)) },
        { key: 'm', label: 'min-p', min: SP_M.min, max: SP_M.max, step: SP_M.step, initial: SP_M.initial, format: (v) => (v === SP_M.min ? '不截' : fmt2(v / 100)) },
      ]}
    >
      {({ s, t, k, p, m }) => (
        <>
          <SamplingPlot preset={SP_PRESETS[s]} settings={spSettings(t, k, p, m)} />
          <p className="smp__note">
            {'每个字两根柱：左边灰色的是只除以温度的概率，右边主色的是截断、重新归一化以后的概率，截掉的字没有主色的柱，下面标着是哪一步截的（k 是 top-k，p 是 top-p，m 是 min-p）。竖的虚线是 top-k 截在哪，竖的实线是 top-p 截在哪，警示色的横线是 min-p 的阈值（最大概率乘以 min-p，按灰色的柱量）。顺序和 Hugging Face transformers 一样：温度、top-k、top-p、min-p，后一步在前一步重新归一化以后的分布上算。示意：logits 是编的，只有 12 个候选；真实的词表有十几万个 token，长尾更长。熵用自然对数。'}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/sampling-strategies.test.tsx`
Expected：`Tests  15 passed (15)`。

- [ ] **Step 6: 样式**

先确认前缀没人用过（`spx` 已经是 sparse-attention 的 `SparseMaskPanel` 在用，样式会串）。Run: `grep -c 'smp' src/styles/viz.css`，Expected：`0`。

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- SamplingExplorer（sampling-strategies 的「图示」：12 个 token 的玩具 logits，温度、top-k、top-p、min-p 之后留下哪些） ---------- */
.smp .viz-svg { max-width: 560px; margin-inline: auto; }
.smp__grid { stroke: var(--border); stroke-width: 1; }
.smp__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .smp__tick { font-size: 8.5px; fill: var(--text-2); }
/* 左边灰色的柱：只除以温度的概率；右边主色的柱：截断、重新归一化以后的概率 */
.smp__temp rect { fill: color-mix(in srgb, var(--viz-muted) 55%, transparent); }
.smp__final rect { fill: var(--accent); }
.viz-svg .smp__tok { font-size: 9px; fill: var(--text); }
.viz-svg .smp__tok--cut { fill: var(--text-2); }
.viz-svg .smp__mark { font-size: 7.5px; font-weight: 600; fill: var(--text-2); }
/* 截断线：top-k 竖的虚线、top-p 竖的实线、min-p 警示色的横线 */
.smp__line { stroke-width: 1.5; }
.smp__k .smp__line { stroke: var(--text); stroke-dasharray: 3 2; }
.smp__p .smp__line { stroke: var(--text); }
.smp__m .smp__line { stroke: var(--warn-text); stroke-dasharray: 4 2; }
/* 细线外面的透明命中层，指针落得上去 */
.viz-svg .smp__hit, .viz-svg [data-hl-on] .smp__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.smp__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.smp__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.smp__read b { color: var(--accent); }
.smp__cell { padding: 0 2px; border-radius: 4px; white-space: nowrap; }
.smp__row[data-hl-on], .smp__cell[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.smp__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
/* 「预设」滑块的取值是一段文字，比默认的 4.5em 宽 */
.viz-explorable:has(.smp) .viz-slider { grid-template-columns: auto minmax(0, 1fr) 10em; }
@media (max-width: 600px) {
  .viz-explorable:has(.smp) .viz-slider { grid-template-columns: minmax(0, 1fr) auto; }
}
```

三条截断线都很细，外面各套一条 10px 宽的透明命中线（`smp__hit`，D48 的做法：8b 的 `kvt__hit`、`cbt__hit`），E2E 用 `point()` 指上去也联动；高亮时命中线保持透明。灰色的柱用 `--viz-muted` 加透明度、主色的柱用 `--accent`，截掉的字用 `--text-2`；min-p 的横线是警示色的虚线，top-k 是 `--text` 的虚线、top-p 是 `--text` 的实线。读数里的数字用 `--accent`。本计划不加新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。SVG 里的文字在 Task 2 的 E2E 里用 `getComputedTextLength()` 量（D43）。「预设」滑块的取值是一段 9 个字的文字，滑块的值那一列放宽到 10em（`kvt__` 一节的做法），手机上换回两行的排法。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/sampling-strategies.test.tsx`，看到失败后恢复（先 `cp src/lib/sampling-strategies.ts .superpowers/sdd/8c-logs/sampling-strategies.ts.bak`、`cp src/components/viz/SamplingExplorer.tsx .superpowers/sdd/8c-logs/SamplingExplorer.tsx.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. top-k 丢掉和第 k 个并列的：`return z.map((v) => (v >= kth ? v : -Infinity));` 改成 `return z.map((v) => (v > kth ? v : -Infinity));`：`6 failed`。
2. top-p 不留越过 p 的那一个：把 `    keep.add(i);`、`    cum += probs[i];`、`    if (cum >= p) break;` 三行的顺序改成 `    cum += probs[i];`、`    if (cum >= p) break;`、`    keep.add(i);`：`8 failed`。
3. top-p 在没截过的分布上算、再和 top-k 取交集：`const zp = topPFilter(zk, s.p);` 改成 `const zp = topPFilter(z0, s.p).map((v, i) => (zk[i] === -Infinity ? -Infinity : v));`：`3 failed`。
4. min-p 的阈值不随最大概率缩放：`const thr = minP * Math.max(...probs);` 改成 `const thr = minP;`：`4 failed`。
5. 温度乘到 logit 上：`z.map((v) => v / T)` 改成 `z.map((v) => v * T)`：`7 failed`。
6. top-p 里并列的按下标倒着排：`probs[b] - probs[a] || a - b` 改成 `probs[b] - probs[a] || b - a`：`1 failed`。
7. （组件）k 取 12（不截）时也画 top-k 的线：`const on = { topk: settings.k < preset.logits.length,` 改成 `const on = { topk: settings.k <= preset.logits.length,`：`1 failed`。
8. 截掉的标记记成最后一步而不是第一步：`zk[i] === -Infinity ? 'topk' : zp[i] === -Infinity ? 'topp'` 改成 `zp[i] === -Infinity ? 'topp' : zk[i] === -Infinity ? 'topk'`：`3 failed`。

第 1 到 5 条在 Task 2 的 Python 一侧有对应的错误，那边的测试也抓得住（两边用同样的预设和同样的读数）。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（8b 加的 `PdTimelinePanel` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `SamplingExplorer`（sampling-strategies，`client:visible`）：Explorable，12 个候选 token 的玩具 logits，两个预设：尖锐（「床前明月」后面几乎只能是「光」，另有「下」「照」两个说得通的字，九个不靠谱的字挤在 0 附近）和平坦（「今天心情很」后面十个字都说得通，最后两个不靠谱）；滑块是温度（0.1 到 3）、top-k（1 到 12，12 是不截）、top-p（0.5 到 1，1 是不截）、min-p（0 到 0.5，0 是不截）。顺序和 Hugging Face transformers 一样：温度 → top-k → top-p → min-p，后一步在前一步重新归一化以后的分布上算；top-k 和第 k 个并列的都留下，top-p 留下越过 p 的那一个。每个 token 两根柱：灰色的是只除以温度的概率，主色的是截断、重新归一化以后的概率；竖的虚线是 top-k 截在哪、竖的实线是 top-p、警示色的横线是 min-p 的阈值，截掉的 token 下面标着 k、p、m。默认（尖锐、温度 1、top-p 0.9）留下「光」「下」；温度 2 时 top-p 要 8 个 token 才凑够 0.9，min-p 0.1 只留 3 个；温度 3 时 min-p 0.1 也全留下。读数是温度之后的最大概率和熵、每一步之后剩几个、重新归一化以后的个数、最大概率和熵（自然对数）。联动 key：`temp`（灰色的柱和温度那一行）、`topk`、`topp`、`minp`（各自的线、截掉的标记和读数里那一格）、`renorm`（主色的柱和最后一行）。数据和几何在 `src/lib/sampling-strategies.ts`，和 `solutions/inference/sampling_strategies.py` 是同一套算法。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  92 passed (92)`、`Tests  705 passed (705)`；pytest `480 passed`；`69 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`911 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/sampling-strategies.ts src/components/viz/SamplingExplorer.tsx tests/unit/sampling-strategies.test.tsx src/styles/viz.css README.md
git commit -m "feat: SamplingExplorer for sampling-strategies (twelve toy tokens with a sharp and a flat preset; temperature, top-k with ties kept, top-p and min-p applied in the Hugging Face order, each on the renormalised output of the previous step: tempered and final probabilities, the cut lines and the min-p threshold, which stage dropped each token, entropy and kept-count readouts)"
```

---

### Task 2: sampling-strategies 知识点（温度、三种截断和采样的 NumPy 解法 + 页面 + E2E），inference 模块的第八页；从 self-consistency 指过来

**推荐模型：** standard（内容照抄；已有的页只加一句和 `related`）

**Files:**
- Create: `solutions/inference/sampling_strategies.py`、`solutions/inference/test_sampling_strategies.py`、`tests/e2e/sampling-strategies.spec.ts`、`src/content/topics/inference/sampling-strategies.mdx`
- Modify: `src/content/topics/reasoning/self-consistency.mdx`（一句和 `related`）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 1 的 `SamplingExplorer`（`client:visible`）和它的联动 key `temp`、`topk`、`topp`、`minp`、`renorm`，两个预设和 `spRun` 的读数；`AnnotatedCode`、`Callout`。
- Produces：
  - `softmax(logits)`、`apply_temperature(logits, temperature)`、`top_k_filter(logits, k)`、`top_p_filter(logits, p)`、`min_p_filter(logits, min_p)`（截掉的记成 `-np.inf`；`k <= 0` 或不小于词表大小、`p >= 1`、`min_p <= 0` 时原样返回同一个数组）、`sampling_probs(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0)`（按温度 → top-k → top-p → min-p 的顺序，返回重新归一化以后的概率）、`sample(logits, rng, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0)`（温度 0 时返回 argmax，否则 `rng.choice`）。NumPy，不 import 别的解法；后面的任务也不 import 这个文件。
  - 页面 `inference/sampling-strategies`（标题「采样策略：temperature、top-k、top-p 与 min-p」），题目 id：`sampling-temperature`（计算）、`sampling-compare`（对比）、`sampling-min-p`（开放）、`sampling-settings`（开放）、`sampling-code`（手撕）。`related: [self-consistency]`（Task 4 加 constrained-decoding，Task 6 加 speculative-decoding）。
  - `@hl` 行：`temp`（`apply_temperature` 的 return）、`topk`（`top_k_filter` 的 return）、`topp`（`top_p_filter` 里算留几个的一行）、`minp`（`min_p_filter` 的 return）、`renorm`（`sampling_probs` 的 return）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/inference/test_sampling_strategies.py`：

```python
import numpy as np
import pytest

from sampling_strategies import (apply_temperature, min_p_filter, sample, sampling_probs,
                                 softmax, top_k_filter, top_p_filter)

# sampling-strategies 页的图：两个预设，12 个 token 按 logit 从大到小排好
SHARP = np.array([5, 3, 2.5, 0, -0.2, -0.4, -0.6, -0.8, -1, -1.2, -1.4, -1.6])
FLAT = np.array([1.2, 1.1, 1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, -1.5, -2])


def kept(z):
    return np.flatnonzero(np.isfinite(z)).tolist()


def n_kept(logits, **kw):
    return int((sampling_probs(logits, **kw) > 0).sum())


def test_temperature_divides_the_logits_and_low_temperature_tends_to_the_argmax():
    assert apply_temperature(np.array([2.0, 1.0, -1.0]), 0.5).tolist() == [4, 2, -2]
    assert sampling_probs(SHARP, temperature=0.1)[0] > 0.9999999
    h = [-(q[q > 0] * np.log(q[q > 0])).sum() for q in (sampling_probs(FLAT, temperature=t) for t in (0.5, 1, 2, 3))]
    assert all(a < b for a, b in zip(h, h[1:])) and h[-1] < np.log(12)


def test_temperature_zero_and_top_k_one_are_greedy():
    rng = np.random.default_rng(0)
    for _ in range(20):
        z = rng.normal(size=8)
        assert sample(z, rng, temperature=0) == int(np.argmax(z))
        assert sample(z, rng, top_k=1) == int(np.argmax(z))


def test_top_k_keeps_every_tie_at_the_kth_value():
    assert kept(top_k_filter(np.array([1.0, 3, 2, 0]), 2)) == [1, 2]
    assert kept(top_k_filter(np.array([3.0, 2, 2, 1]), 2)) == [0, 1, 2]
    z = np.array([3.0, 2, 1])
    assert top_k_filter(z, 3) is z and top_k_filter(z, 0) is z


def test_top_p_keeps_the_smallest_head_reaching_p_including_the_crossing_token():
    z = np.log([0.5, 0.3, 0.2])
    assert [kept(top_p_filter(z, p)) for p in (0.45, 0.6, 0.85)] == [[0], [0, 1], [0, 1, 2]]
    assert kept(top_p_filter(np.log([0.2, 0.5, 0.3]), 0.6)) == [1, 2]
    assert kept(top_p_filter(np.zeros(4), 0.3)) == [0, 1]  # 并列的按下标
    assert top_p_filter(z, 1.0) is z


def test_min_p_scales_its_threshold_with_the_largest_probability():
    z = np.log([0.6, 0.3, 0.07, 0.03])
    assert kept(min_p_filter(z, 0.1)) == [0, 1, 2]
    assert kept(min_p_filter(z, 0.2)) == [0, 1]
    assert kept(min_p_filter(np.log([0.3, 0.25, 0.25, 0.2]), 0.1)) == [0, 1, 2, 3]
    assert min_p_filter(z, 0.0) is z
    # min-p 留下的正好是离最大 logit 不超过 T·ln(1/min_p) 的那些：窗口随温度线性变宽
    rng = np.random.default_rng(1)
    for _ in range(200):
        z, t, m = rng.normal(scale=2, size=10), rng.uniform(0.3, 3), rng.uniform(0.02, 0.5)
        got = np.isfinite(min_p_filter(apply_temperature(z, t), m))
        assert (got == (z >= z.max() + t * np.log(m) - 1e-9)).all()


def test_the_defaults_change_nothing():
    assert np.allclose(sampling_probs(FLAT), softmax(FLAT))
    assert np.allclose(sampling_probs(SHARP, top_k=12, top_p=1.0, min_p=0.0), softmax(SHARP))


@pytest.mark.parametrize("logits, kw, n", [
    (SHARP, dict(top_p=0.9), 2),
    (SHARP, dict(temperature=2, top_p=0.9), 8),
    (SHARP, dict(temperature=2, min_p=0.1), 3),
    (SHARP, dict(temperature=3, min_p=0.1), 12),
    (SHARP, dict(temperature=3, top_p=0.9), 10),
    (FLAT, dict(top_k=5), 5),
    (FLAT, dict(top_p=0.9), 9),
    (FLAT, dict(min_p=0.1), 10),
    (FLAT, dict(temperature=1.5, min_p=0.1), 12),
])
def test_the_figure_counts(logits, kw, n):
    assert n_kept(logits, **kw) == n


def test_top_p_after_top_k_runs_on_the_renormalised_distribution():
    # top-k 5 留下 5 个、top-p 0.9 单独留 8 个；先 top-k 再 top-p 只剩 3 个，比两者的交集还少
    assert n_kept(SHARP, temperature=2, top_k=5) == 5
    assert n_kept(SHARP, temperature=2, top_k=5, top_p=0.9) == 3
    q = sampling_probs(SHARP, temperature=2, top_k=9, top_p=0.95, min_p=0.1)
    assert np.flatnonzero(q).tolist() == [0, 1, 2]
    assert q.sum() == pytest.approx(1.0)


def test_sampled_frequencies_match_the_truncated_distribution():
    rng = np.random.default_rng(0)
    kw = dict(temperature=2, top_p=0.9)
    q = sampling_probs(SHARP, **kw)
    counts = np.bincount([sample(SHARP, rng, **kw) for _ in range(20000)], minlength=12)
    assert counts[8:].sum() == 0
    assert np.abs(counts / 20000 - q).max() < 0.01
```

两个预设和 Task 1 的 `SP_PRESETS` 一样，`test_the_figure_counts` 的 9 组设置和单元测试里的读数一一对应。采样频率的测试用固定种子 `default_rng(0)` 抽 2 万次。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/inference/test_sampling_strategies.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'sampling_strategies'`。

- [ ] **Step 3: 实现**

新建 `solutions/inference/sampling_strategies.py`：

```python
"""采样策略：温度、top-k、top-p、min-p，截断以后重新归一化再采样。NumPy。
顺序和 Hugging Face transformers 一样：温度 → top-k → top-p → min-p，后一步在前一步重新归一化以后的分布上算；
被截掉的 token 的 logit 记成 -inf，softmax 以后概率是 0。和 sampling-strategies 页的图是同一套算法。"""
import numpy as np


# @region:main
def softmax(logits):
    e = np.exp(logits - np.max(logits))
    return e / e.sum()


def apply_temperature(logits, temperature):
    # @step:1 温度：logit 除以 T；T < 1 分布变尖，T > 1 变平，T → 0 趋向 argmax
    return logits / temperature  # @hl:temp


def top_k_filter(logits, k):
    # @step:2 top-k：留下 logit 不小于第 k 大的；k ≤ 0 或不小于词表大小时不截
    if k <= 0 or k >= logits.size:
        return logits
    kth = np.sort(logits)[-k]
    # ⚠️ 用 >=：和第 k 个并列的都留下（Hugging Face 的做法），留下的可能多于 k 个
    return np.where(logits >= kth, logits, -np.inf)  # @hl:topk


def top_p_filter(logits, p):
    # @step:3 top-p：按概率从大到小累加（并列的按下标），留下累计概率第一次达到 p 时的那些
    if p >= 1:
        return logits
    probs = softmax(logits)
    order = np.argsort(-probs, kind="stable")
    cum = np.cumsum(probs[order])
    # 💡 越过 p 的那一个也留下，所以至少留 1 个
    n = int(np.searchsorted(cum, p)) + 1  # @hl:topp
    keep = np.zeros(logits.size, dtype=bool)
    keep[order[:n]] = True
    return np.where(keep, logits, -np.inf)


def min_p_filter(logits, min_p):
    # @step:4 min-p：阈值是 min_p 乘以最大的概率，模型越确定截得越狠；min_p ≤ 0 时不截
    if min_p <= 0:
        return logits
    probs = softmax(logits)
    return np.where(probs >= min_p * probs.max(), logits, -np.inf)  # @hl:minp


def sampling_probs(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0):
    # @step:5 依次做四步，每一步都在上一步重新归一化以后的分布上算
    z = apply_temperature(np.asarray(logits, dtype=float), temperature)
    z = min_p_filter(top_p_filter(top_k_filter(z, top_k), top_p), min_p)
    return softmax(z)  # @hl:renorm


def sample(logits, rng, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0):
    # @step:6 温度 0 当作 greedy；否则按截断、重新归一化以后的分布抽一个
    if temperature == 0:
        return int(np.argmax(logits))
    probs = sampling_probs(logits, temperature, top_k, top_p, min_p)
    return int(rng.choice(probs.size, p=probs))
# @endregion
```

和 Task 1 的 `spRun` 一一对应：top-k 用 `>=` 留下并列的；top-p 用稳定排序、`np.searchsorted` 找第一个累计概率不小于 $p$ 的位置再加 1（越过 $p$ 的那一个也留下；浮点误差让累计概率到不了 $p$ 时，`order[:n]` 取到全部）；min-p 的阈值乘以最大概率。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/inference/test_sampling_strategies.py`
Expected：`17 passed`。

Run: `npm run test:py`
Expected：`497 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/inference/sampling_strategies.py .superpowers/sdd/8c-logs/sampling_strategies.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/inference/test_sampling_strategies.py -o addopts=`，看完 `cp .superpowers/sdd/8c-logs/sampling_strategies.py.bak solutions/inference/sampling_strategies.py` 改回去：
1. top-k 丢掉并列的：把 `return np.where(logits >= kth, logits, -np.inf)` 改成 `return np.where(logits > kth, logits, -np.inf)`。Expected：`4 failed, 13 passed`（`test_top_k_keeps_every_tie_at_the_kth_value`、`test_temperature_zero_and_top_k_one_are_greedy`、`test_top_p_after_top_k_runs_on_the_renormalised_distribution` 和 `test_the_figure_counts` 里 top-k 5 的那一组）。
2. top-p 不留越过 p 的那一个：把 `n = int(np.searchsorted(cum, p)) + 1` 改成 `n = int(np.searchsorted(cum, p))`。Expected：`6 failed, 11 passed`。
3. top-p 在没截过的分布上算、再和 top-k 取交集：把 `    z = min_p_filter(top_p_filter(top_k_filter(z, top_k), top_p), min_p)` 改成 `    z = min_p_filter(np.where(np.isfinite(top_k_filter(z, top_k)), top_p_filter(z, top_p), -np.inf), min_p)`。Expected：`1 failed, 16 passed`（`test_top_p_after_top_k_runs_on_the_renormalised_distribution`）。
4. min-p 的阈值不随最大概率缩放：把 `probs >= min_p * probs.max()` 改成 `probs >= min_p`。Expected：`4 failed, 13 passed`。
5. 温度乘到 logit 上：把 `return logits / temperature` 改成 `return logits * temperature`。Expected：`8 failed, 9 passed`。
6. top-p 里并列的按下标倒着排：把 `order = np.argsort(-probs, kind="stable")` 改成 `order = probs.size - 1 - np.argsort(-probs[::-1], kind="stable")`。Expected：`1 failed, 16 passed`（`test_top_p_keeps_the_smallest_head_reaching_p_including_the_crossing_token`）。
7. 温度 0 不是 greedy：把 `        return int(np.argmax(logits))` 改成 `        return int(np.argmin(logits))`。Expected：`1 failed, 16 passed`（`test_temperature_zero_and_top_k_one_are_greedy`）。
8. min-p 取 0 时也截：把 `    if min_p <= 0:` 改成 `    if min_p < 0:`。Expected：`1 failed, 16 passed`（`test_min_p_scales_its_threshold_with_the_largest_probability`，`is` 的断言）。

第 1 到 5 条和 Task 1 的 TS 一侧第 1 到 5 条是同一个错误，两边都抓得住；第 1 条就是 ⚠️ 注释说的那个错误。

恢复后 `cmp .superpowers/sdd/8c-logs/sampling_strategies.py.bak solutions/inference/sampling_strategies.py` 没有输出，再跑一次，`17 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/sampling-strategies.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/sampling-strategies/';
const TITLE = '采样策略：temperature、top-k、top-p 与 min-p';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  temp: 'return logits / temperature',
  topk: 'return np.where(logits >= kth, logits, -np.inf)',
  topp: 'n = int(np.searchsorted(cum, p)) + 1',
  minp: 'return np.where(probs >= min_p * probs.max(), logits, -np.inf)',
  renorm: 'return softmax(z)',
} as const;

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};
const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const press = async (fig: Locator, name: string, key: string, times = 1) => {
  const s = slider(fig, name);
  await s.focus();
  for (let i = 0; i < times; i++) await s.press(key);
};

/** 对准细线外面的透明命中线：竖线往右挪 3px、横线往下挪 3px，在 1.5px 宽的线外、10px 宽的命中线里；先确认这一点上最上面的是命中线 */
async function pointAtHit(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const l = el as SVGLineElement;
    const [x1, x2, y1, y2] = [l.x1, l.x2, l.y1, l.y2].map((a) => a.baseVal.value);
    const vertical = x1 === x2;
    const x = (x1 + x2) / 2 + (vertical ? 3 : 0);
    const y = (y1 + y2) / 2 + (vertical ? 0 : 3);
    const m = l.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('smp__hit');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the explorable: top-p keeps two tokens at T 1, eight at T 2; min-p keeps three at T 2 and all twelve at T 3; top-k 5 on the flat preset', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const plot = fig.locator('.smp');
  for (const [name, text] of [['预设', '尖锐（床前明月）'], ['温度', '1.0'], ['top-k', '不截'], ['top-p', '0.90'], ['min-p', '不截']] as const) {
    await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', text);
  }
  await readouts(fig, { q0: '0.80', h0: '0.74', topk: '不截', topp: '2 个', minp: '不截', kept: '2', top: '0.88', h1: '0.37' });
  await expect(fig.locator('.smp__final rect')).toHaveCount(2);
  await expect(fig.locator('.smp__mark')).toHaveCount(10);
  await expect(fig.locator('.smp__p')).toHaveCount(1);
  await expect(fig.locator('.smp__k, .smp__m')).toHaveCount(0);
  // 温度 2：头部变薄，top-p 要 8 个才凑够 0.9
  await press(fig, '温度', 'ArrowRight', 10);
  await expect(slider(fig, '温度')).toHaveAttribute('aria-valuetext', '2.0');
  await readouts(fig, { q0: '0.46', h0: '1.78', topp: '8 个', kept: '8', top: '0.50' });
  // 换成 min-p 0.1：只留 3 个
  await press(fig, 'top-p', 'End');
  await press(fig, 'min-p', 'ArrowRight', 2);
  await expect(slider(fig, 'min-p')).toHaveAttribute('aria-valuetext', '0.10');
  await readouts(fig, { topp: '不截', minp: '3 个', kept: '3', top: '0.60', h1: '0.94' });
  await expect(fig.locator('.smp__mark[data-hl="minp"]')).toHaveCount(9);
  // 温度 3：min-p 的窗口变宽，全部留下
  await press(fig, '温度', 'End');
  await readouts(fig, { minp: '12 个', kept: '12', h0: '2.17', h1: '2.17' });
  await expect(fig.locator('.smp__mark')).toHaveCount(0);
  await expect(fig.locator('.smp__m')).toHaveCount(1);
  // 平坦的预设、温度 1：min-p 0.1 留 10 个；top-k 5 砍掉一半说得通的字
  await press(fig, '预设', 'End');
  await expect(plot).toHaveAttribute('data-preset', 'flat');
  await press(fig, '温度', 'Home');
  await press(fig, '温度', 'ArrowRight', 9);
  await readouts(fig, { minp: '10 个', kept: '10' });
  await press(fig, 'min-p', 'Home');
  await press(fig, 'top-k', 'Home');
  await press(fig, 'top-k', 'ArrowRight', 4);
  await expect(slider(fig, 'top-k')).toHaveAttribute('aria-valuetext', '5');
  await readouts(fig, { topk: '5 个', minp: '不截', kept: '5', top: '0.24', h1: '1.60' });
  await expect(fig.locator('.smp__mark[data-hl="topk"]')).toHaveCount(7);
  expect(errors).toEqual([]);
});

test('pointing at a bar, a cut line, a mark or a readout lights the same thing and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  await point(fig.locator('.smp__temp rect').first(), mobile);
  await expect(fig.locator('.smp__row[data-hl-on] [data-v="h0"]')).toHaveText('0.74');
  await expect(lit).toContainText(LINES.temp);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(fig.locator('.smp__final rect').first(), mobile);
  await expect(fig.locator('.smp__row[data-hl-on] [data-v="kept"]')).toHaveText('2');
  await expect(lit).toContainText(LINES.renorm);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // top-p 的线、10 个标记、读数那一格和代码一行
  await pointAtHit(page, fig.locator('.smp__p .smp__hit'), mobile);
  await expect(lit).toContainText(LINES.topp);
  await expect(page.locator('[data-hl-on]')).toHaveCount(13);
  // 手机上再点一次同一个 key 会取消高亮，中间先点一下别的
  await point(fig.locator('.smp__temp rect').first(), mobile);
  await point(fig.locator('.smp__mark').first(), mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(13);
  await point(fig.locator('.smp__temp rect').first(), mobile);
  await point(fig.locator('.smp__cell[data-hl="topp"]'), mobile);
  await expect(fig.locator('.smp__p[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(13);
  // 温度 2、top-k 5、min-p 0.1：两条线各自联动
  await press(fig, '温度', 'ArrowRight', 10);
  await press(fig, 'top-p', 'End');
  await press(fig, 'min-p', 'ArrowRight', 2);
  await press(fig, 'top-k', 'Home');
  await press(fig, 'top-k', 'ArrowRight', 4);
  await readouts(fig, { topk: '5 个', minp: '3 个' });
  await pointAtHit(page, fig.locator('.smp__m .smp__hit'), mobile);
  await expect(lit).toContainText(LINES.minp);
  await expect(page.locator('[data-hl-on]')).toHaveCount(1 + 1 + 2 + 1);
  await pointAtHit(page, fig.locator('.smp__k .smp__hit'), mobile);
  await expect(lit).toContainText(LINES.topk);
  await expect(page.locator('[data-hl-on]')).toHaveCount(1 + 1 + 7 + 1);
  // 没开的一步那一格不链代码
  await point(fig.locator('.smp__cell').nth(1), mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(0);
});

test('each linked line of the code lights its part of the figure', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await hydrate(page, FIG);
  const code = page.locator(CODE);
  for (const [key, n] of [['temp', 3], ['topk', 1], ['topp', 13], ['minp', 1], ['renorm', 3]] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the algorithm of the figure, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/sampling_strategies.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def softmax(logits):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 softmax
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['Best-of-N、PRM 引导的 beam search 与 MCTS', 'Self-consistency 与投票聚合', 'Continuous batching：迭代级调度与 chunked prefill']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the final bars keep the accent colour and the min-p line the warning colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await press(fig, 'min-p', 'ArrowRight', 2);
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.smp__final rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.smp__m .smp__line').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('[data-v="kept"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
  expect(await fig.locator('.smp__tok--cut').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--text-2'));
});

test('the figure fits, the labels fit their slots, and the slider values stay on one line', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  await press(fig, '预设', 'End'); // 取值最长的：「平坦（今天心情很）」
  await press(fig, 'top-k', 'Home');
  await press(fig, 'min-p', 'ArrowRight', 2);
  await expectFiguresFit(page);
  // D43：字和标记居中在 22 宽的格子里，左右各留 1.5；纵轴的数右对齐在 x = 27，左边留 1.5
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room }));
    return [...all('.smp__tok', 22 - 3), ...all('.smp__mark', 22 - 3), ...all('.smp__tick', 27 - 1.5)];
  });
  expect(m.length).toBe(12 + 11 + 5);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
  const values = await fig.locator('.viz-slider__value').evaluateAll((els) => els.map((el) => el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).fontSize)));
  expect(values).toHaveLength(5);
  for (const h of values) expect(h).toBeLessThan(2);
});

test('self-consistency points here and back', async ({ page }) => {
  await page.goto(URL);
  const others = ['reasoning/self-consistency'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/sampling-strategies/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
});

test('the inference module lists sampling-strategies eighth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['prefill-decode', 'flash-attention', 'paged-attention', 'continuous-batching', 'prefix-caching', 'kv-tiered-cache', 'pd-disaggregation', 'sampling-strategies']);
  await expect(page.locator('article[data-topic="sampling-strategies"]')).toContainText('5 道面试题 · 含手撕');
});
```

三条截断线很细，`pointAtHit` 对准它们外面透明的命中线（竖线往右 3px、横线往下 3px），先用 `elementFromPoint` 确认指到的是 `smp__hit`。手机上再点一次同一个 key 会取消高亮，所以连着指两个同 key 的东西时中间先点一下别的。高亮的个数：`topp` 是线、读数那一格、10 个标记和代码一行，共 13。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/sampling-strategies.spec.ts`
Expected：`69 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/inference/sampling-strategies.mdx`：

```mdx
---
title: 采样策略：temperature、top-k、top-p 与 min-p
module: inference
order: 8
summary: '模型每一步给出整个词表上的分布，下一个 token 怎么挑。greedy 只取最大的，开放式生成里容易重复；直接按分布采样，又会采到长尾里不靠谱的 token。温度先把 logit 除以 T，T 小于 1 分布变尖，大于 1 变平；截断再砍掉长尾、重新归一化：top-k 留固定个数，top-p 留累计概率达到 p 的最小头部，min-p 留概率不低于最大概率乘以一个系数的。温度和截断的先后、几种截断怎么叠，结果都不一样；min-p 在高温下的优势，也有人重新评估以后不认同'
keyPoints:
  - '温度：$p_i \propto \exp(z_i/T)$。$T \to 0$ 趋向 greedy（只取最大的），$T \to \infty$ 趋向均匀分布；除以正数不改变 logit 的大小顺序，所以 top-k 留下哪些 token 和温度无关，top-p 和 min-p 留下的却跟着温度变'
  - 'top-k 留概率最大的 $k$ 个；top-p（nucleus，1904.09751）留累计概率达到 $p$ 的最小头部，个数随分布的形状变。Holtzman 等的理由：固定的 $k$ 在平坦的分布上太小、容易平淡，在尖锐的分布上太大、会把不合适的 token 也留下'
  - 'min-p（2407.01082）留概率不低于 $p_{\min}$ 乘以最大概率的 token，等价于留下 logit 比最大值低不超过 $T\ln(1/p_{\min})$ 的：模型越确定截得越狠，但这个窗口随温度线性变宽，温度足够高时也截不住长尾'
  - '顺序：Hugging Face transformers 按温度、top-k、top-p、min-p 的顺序做，后一步在前一步重新归一化以后的分布上算，所以先 top-k 再 top-p 留下的可能比两者单独留下的交集还少；min-p 只看和最大概率的比，放在最后不受前面重新归一化的影响'
  - 'min-p 的证据有争议：原文（2407.01082 v8）报告 `Mistral 7B` 在 GPQA Main 上温度 3 时 min-p 的准确率是 24.55%，top-p 0.9 是 0.46%；再评估（2506.13681）认为原文的人工评测漏了数据、统计检验做错，在超参数一样多时 min-p 没有超过基线'
stats:
  - { value: "0.9 到 1", label: "1904.09751 v2 说 top-p 的 p 通常取的范围；论文的主表用 0.95，top-k 用 40 和 640" }
  - { value: "24.55% / 0.46%", label: "min-p 原文 v8：Mistral 7B、GPQA Main（5-shot）、温度 3 时 min-p 和 top-p 0.9 的准确率；温度 0.7 时 GSM8K 上 top-p 反而略高（36.09% 对 35.18%）" }
  - { value: "1 / 12", label: "2506.13681 重新分析 min-p 原文的人工评测：12 组比较做多重比较校正以后，只有 1 组支持 min-p 更好" }
questions:
  - id: sampling-temperature
    type: 计算
    q: 一步的三个候选 token，logit 是 2、1、0。温度取 1、0.5、2 时概率各是多少？温度趋向 0 和无穷大时呢？温度改变了谁大谁小吗？greedy 和 beam search 又怎么选？
    a: |
      按 $p_i = \exp(z_i/T) / \sum_j \exp(z_j/T)$ 算（熵用自然对数）：

      - **$T = 1$**：0.665、0.245、0.090，熵 0.83。
      - **$T = 0.5$**：logit 变成 4、2、0，概率 0.867、0.117、0.016，熵 0.44，分布变尖。
      - **$T = 2$**：logit 变成 1、0.5、0，概率 0.506、0.307、0.186，熵 1.02，分布变平。
      - **$T \to 0$**：最大的那个概率趋向 1，就是 greedy。除以 0 没有定义，本页的解法把温度 0 单独当作 greedy。
      - **$T \to \infty$**：logit 都趋向 0，分布趋向均匀，三个都是 1/3，熵趋向 $\ln 3 \approx 1.10$。

      **谁大谁小不变。** 任意两个 token 的概率之比是 $p_i/p_j = \exp((z_i - z_j)/T)$，$T > 0$ 时大的还是大的，温度只改变差距。所以 top-k 留下哪 $k$ 个和温度无关；top-p 和 min-p 看的是概率本身，温度一变，留下的个数也变（见本页「推导」一节）。

      **greedy。** 每一步取概率最大的 token，结果是确定的。开放式的长文本生成里，Holtzman 等（1904.09751 v2）说 beam search 这类最大化似然的解码会退化：文本平淡、不连贯，或者陷进重复的循环；他们还发现一个短语每重复一次，再被重复的概率就更高。

      **beam search。** 每一步保留累计对数概率最大的 $b$ 个前缀，最后取最好的一条。机器翻译、摘要这类答案比较确定的任务常用；推理模型里拿 PRM 打分引导的 beam search，见「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页。
  - id: sampling-compare
    type: 对比
    q: 对照本页「图示」一节，top-k、top-p、min-p 各按什么截？尖锐和平坦两个预设、温度 1 和 2 时各留下几个？为什么说固定的 k 不合适？min-p 又在什么时候也截不住？
    a: |
      数都是图里玩具 logits 算出来的（示意），三种截断都在温度之后做。

      - **top-k 按个数截。** 尖锐的预设（「床前明月」）、温度 1、$k = 5$：留下「光」「下」「照」和两个不靠谱的字「饭」「车」，重新归一化以后它们的概率还被抬高了一点。平坦的预设（「今天心情很」）、$k = 5$：只留前 5 个，「美」「平」「爽」「烦」「糟」五个说得通的字也被砍掉。这就是 1904.09751 说的，$k$ 小了在平坦的分布上太保守，$k$ 大了在尖锐的分布上把不合适的也留下。
      - **top-p 按累计概率截。** 温度 1、$p = 0.9$：尖锐的留 2 个（「光」0.80 加「下」0.11），平坦的留 9 个，个数跟着分布的形状变。
      - **min-p 按和最大概率的比截。** 温度 1、$p_{\min} = 0.1$：尖锐的阈值是 0.080，也留 2 个；平坦的阈值是 0.015，留 10 个，正好把「绿」「方」砍掉。

      **温度升到 2。** 尖锐的预设里「光」的概率从 0.80 降到 0.46，九个不靠谱的字加起来从 2.5% 涨到 23.6%。top-p 0.9 要累计到第 8 个才够 0.9，混进来 5 个不靠谱的字；min-p 0.1 的阈值是 0.046，只留「光」「下」「照」3 个。这是 min-p 原文（2407.01082）的主要论点：高温下 top-p 会被长尾撑大，min-p 跟着最大概率走。

      **温度升到 3。** min-p 0.1 也全部留下（12 个），top-p 0.9 留 10 个。min-p 留下的是 logit 比最大值低不超过 $T \ln(1/p_{\min})$ 的 token：温度 2 时窗口是 4.6，「饭」低 5，截掉；温度 3 时窗口是 6.9，最低的「鱼」也只低 6.6，全部留下。窗口随温度线性变宽，所以 min-p 也不是对温度不敏感，只是比 top-p 晚一些失守。

      **叠在一起时顺序有关系。** 尖锐的预设、温度 2：top-k 5 单独留 5 个，top-p 0.9 单独留 8 个，先 top-k 再 top-p 却只剩 3 个，因为 top-p 累计的是 top-k 留下的 5 个重新归一化以后的概率。

      **图没画的。** 真实的词表有十几万个 token，1904.09751 说长尾由几万个概率很低的 token 组成，合起来的概率被高估了；12 个 token 的玩具只能示意这件事。
  - id: sampling-min-p
    type: 开放
    q: min-p 说自己在高温下兼顾质量和多样性，证据是什么？2506.13681 怎么反驳的？面试里怎么看这类结论相反的论文？
    a: |
      **原文的证据（2407.01082 v8）。** 规则是留下概率不低于 $p_{\min} \cdot p_{\max}$ 的 token，论文建议 $p_{\min}$ 取 0.05 到 0.1。主实验在 `Mistral 7B` 上，温度 0.7 到 3，主要和 top-p 0.9 比，在 vLLM 上跑：

      - **GPQA Main（5-shot）**：温度 3 时 min-p 24.55%，top-p 0.46%，只调温度是 0.89%。
      - **GSM8K（8-shot 的 CoT）**：温度 1.5 时 min-p 18.42%，top-p 0.68%。
      - **低温时差不多**：温度 0.7 时 GSM8K 上 top-p 36.09%，比 min-p 的 35.18% 还高；GSM8K 上这些数都低于论文另报的 greedy（39.35%）。min-p 赢的是同一个高温下的别的采样方法，不是 greedy。
      - **人工评测**：`Llama 3 70B` 写故事，打分的人认为 min-p 在质量和多样性上更好。

      **再评估（2506.13681，三位作者）。** 它逐条检查了原文的四类证据：

      - **人工评测**：原文漏掉了另一个基线（直接采样）的分数，占全部分数的 1/3；把所有设置合在一起只做了一次 t 检验。分开做 12 组比较、按比较的次数校正以后，只有 1 组支持 min-p 更好（显著性水平 0.05）。重新分析的结论是，min-p 在质量、多样性和两者的权衡上都没有超过基线。
      - **基准测试**：只在 GSM8K 上，9 个模型、温度从 0 到 3 每隔 0.1 取一个、每种采样方法 6 个超参数值、3 个随机种子，约 6000 个 A100 小时。超参数的个数一样多时，min-p 没有超过别的采样方法。
      - **LLM 当裁判的评测**：方法写得不清楚，min-p 报了两次结果里高的那次，top-p 报了低的那次。
      - **社区采用的数字**：原文说的仓库数和星数查不到，正式版已经删掉。

      再评估自己也承认，数据弱弱地显示 min-p 有时在高温下有用，但那个温度下所有方法的绝对分数都比常用温度差得多。

      **面试里怎么看。** 看比较是不是公平：每种方法调了几个超参数、和谁比、有没有和 greedy 或低温比、换个实现结果还在不在（原文第二次人工评测换成先温度后截断的实现，见本页「推导」一节）。结论相反的两篇都要引，说清各自的设置。

      **追问：有没有不受温度影响的截断？** 2026 年的 Min-k（2604.11012）按排好序的 logit 里加权的落差最大的位置截断，在原始 logit 上截完再除以温度，所以截在哪和温度无关。在 `Llama 3 8B` Instruct、GSM8K 上，温度 3 时 Min-k 76.02%、min-p 0.1 是 28.81%、top-p 0.9 是 2.50%；温度 1 时几种方法只差 1 到 2 个百分点。人工评测里它和 top-nσ 的差别不显著。
  - id: sampling-settings
    type: 开放
    q: 评测、self-consistency 和线上服务各该怎样设温度和截断？温度设成 0 就一定每次一样吗？
    a: |
      **评测。** 要可比，就要把温度和截断写进结果：同一个模型换个温度，准确率可以差很多。min-p 原文（2407.01082 v8）里 `Mistral 7B` 在 GSM8K 上只调温度时，温度 0.7 是 29.56%，温度 1.5 已经是 0，论文另报的 greedy 是 39.35%。用采样评测时报多次采样的平均（例如 pass@1 的估计），只跑一次的数会随随机种子变。

      **self-consistency。** 投票要求多条推理各不相同，所以要采样，不能用 greedy。2203.11171 给 `PaLM` 540B 用的是温度 0.7、只在概率最高的 40 个 token 里采（见「Self-consistency 与投票聚合」那一页）。截断会让投票估计的是截断以后的分布，不是模型原本的分布。

      **线上服务。** 要确定、可复现的输出（抽取、分类）用 greedy 或很低的温度；要多样的输出用更高的温度，再加 top-p 或 min-p 砍掉长尾，温度越高越需要截断（见本页「图示」一节）。

      **温度 0 不一定每次一样。** greedy 本身是确定的，但推理服务把不同请求拼成 batch，batch 的大小一变，矩阵乘的归约顺序就变，浮点误差让概率最大的那个 token 偶尔换人，后面的输出就分叉了。原因和怎样做到每次一样，见「Continuous batching：迭代级调度与 chunked prefill」那一页。

      **追问：常用的温度下截断还有用吗？** 2026 年的 2609.15476（单作者，只看了摘要）在 13 个开源模型上，用 GSM8K 和 MMLU-Pro、温度 0.7、1.0、1.3 测：6 个模型在 MMLU-Pro 上从 0.7 到 1.3 掉了 17 到 38 个百分点，另外 7 个最多掉 10 个；掉的分来自写到长度上限或者没给答案的生成。摘要说，截断采样主要在高温明显伤害准确率时才有用；准确率不随温度变的模型上，测过的截断方法都没有超过只调温度。
  - id: sampling-code
    type: 手撕
    q: 用 NumPy 实现温度、top-k、top-p、min-p 和采样：截断的 token 的 logit 记成负无穷，最后重新归一化。top-k 遇到并列怎么办？top-p 越过 p 的那个留不留？
    a: |
      实现见本页「手撕」一节的 `sampling_strategies.py`，要点：

      - **温度**：logit 除以 $T$；$T = 0$ 单独当作 greedy。
      - **top-k**：取第 $k$ 大的 logit 作阈值，留下不小于它的。用 `>=`，和第 $k$ 个并列的都留下，所以可能多于 $k$ 个（Hugging Face 的做法；vLLM 的 Triton 实现只留 $k$ 个，并列时留下标小的）。
      - **top-p**：按概率从大到小排（并列的按下标，排序要稳定），累加，留到累计概率第一次达到 $p$ 的那一个为止，越过 $p$ 的那个也留下，所以至少留 1 个。用 `np.searchsorted(cum, p)` 找第一个不小于 $p$ 的位置，再加 1。
      - **min-p**：阈值是 $p_{\min}$ 乘以最大的概率，留下不低于阈值的。
      - **重新归一化**：截掉的记成 $-\infty$，再做一次 softmax，它们的概率就是 0。

      **测试要查的。** 温度很低时等于 argmax，$k = 1$ 等于 greedy；$p = 1$、$p_{\min} = 0$ 时分布不变；top-k 的并列；top-p 留下越过 $p$ 的那个；min-p 留下的正好是 logit 比最大值低不超过 $T\ln(1/p_{\min})$ 的；先 top-k 再 top-p 比交集少；固定随机种子采 2 万次，频率和截断以后的分布差不到 0.01，截掉的一次也没采到。
related:
  - self-consistency
papers:
  - { title: "Hierarchical Neural Story Generation", arxiv: "1805.04833", year: 2018 }
  - { title: "The Curious Case of Neural Text Degeneration", arxiv: "1904.09751", year: 2019 }
  - { title: "Locally Typical Sampling", arxiv: "2202.00666", year: 2022 }
  - { title: "Self-Consistency Improves Chain of Thought Reasoning in Language Models", arxiv: "2203.11171", year: 2022 }
  - { title: "Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs", arxiv: "2407.01082", year: 2024 }
  - { title: "Min-p, Max Exaggeration: A Critical Analysis of Min-p Sampling in Language Models", arxiv: "2506.13681", year: 2025 }
  - { title: "Qrita: High-performance Top-k and Top-p Algorithm for GPUs using Pivot-based Truncation and Selection", arxiv: "2602.01518", year: 2026 }
  - { title: "Min-k Sampling: Decoupling Truncation from Temperature Scaling via Relative Logit Dynamics", arxiv: "2604.11012", year: 2026 }
  - { title: "Temperature Fragility and the Conditional Benefits of Truncation Sampling", arxiv: "2609.15476", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import SamplingExplorer from '@/components/viz/SamplingExplorer';

## 直觉

模型每一步给出整个词表上的分布，下一个 token 要从里面挑一个。最简单的是 greedy：每次取概率最大的。它是确定的，但写长文时容易平淡、重复，越重复越出不来。另一头是直接按分布采样：每个 token 都有机会，可词表有十几万个 token，长尾里每个都不太可能，合起来却不小，一不留神就采到一个不靠谱的字，后面跟着跑偏。

采样策略就是在这两头之间调。温度调整个分布的尖和平：logit 除以 $T$，$T$ 小于 1 时大的更大，$T$ 大于 1 时差距被抹平。截断直接砍掉长尾，只在头部采：top-k 留固定个数，top-p 留累计概率达到 $p$ 的那一截，min-p 留概率不低于最大概率乘以一个系数的。截完再重新归一化，让留下的概率加起来是 1。

<mark>温度改变分布的形状，截断砍掉长尾再重新归一化。top-k 留固定个数，top-p 和 min-p 留下的个数随分布的形状和温度变；先后顺序和叠法不同，留下的 token 也不同。</mark>

## 图示

<SamplingExplorer client:visible />

12 个候选 token 的玩具 logits，两个预设：尖锐的是「床前明月」后面，几乎只能是「光」，另有「下」「照」两个说得通的字，九个不靠谱的字挤在一起；平坦的是「今天心情很」后面，十个字都说得通，最后两个不靠谱。每个字两根柱：灰色的是只除以温度的概率，主色的是截断、重新归一化以后的概率。默认是尖锐的预设、温度 1、top-p 0.9，只留下「光」「下」。把温度拖到 2，top-p 要 8 个字才凑够 0.9；把 top-p 拖到 1、min-p 拖到 0.1，只剩 3 个。再把温度拖到 3，min-p 也全部留下。换成平坦的预设、top-k 5，一半说得通的字被砍掉。电脑上把鼠标移到柱、截断线或读数上（手机上点一下），「手撕」里对应的一行一起高亮。

## 推导

**温度。** logit 是 $z_i$，温度 $T > 0$：

$$
p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

两个 token 的概率之比 $p_i / p_j = \exp((z_i - z_j)/T)$：$T \to 0$ 时最大的那个独占全部概率，$T \to \infty$ 时趋向均匀分布，$T$ 不改变谁大谁小。

**截断和重新归一化。** 截断留下一个集合 $V$，在 $V$ 里重新归一化：

$$
p'_i = \frac{p_i}{\sum_{j \in V} p_j}, \quad i \in V
$$

- **top-k**：$V$ 是概率最大的 $k$ 个（1805.04833 写故事时用 $k = 10$）。个数固定，留下哪些和温度无关（顺序不变），留下的概率怎么分仍然随温度变。
- **top-p**（1904.09751）：$V$ 是满足 $\sum_{i \in V} p_i \ge p$ 的最小集合，也就是按概率从大到小累加、到第一次达到 $p$ 为止。温度越高头部越薄，要的 token 越多。
- **min-p**（2407.01082）：$V = \{\, i : p_i \ge p_{\min}\, p_{\max} \,\}$，$p_{\max}$ 是最大的概率。代入温度的公式：

$$
\frac{p_i}{p_{\max}} \ge p_{\min} \iff z_i \ge z_{\max} - T \ln \frac{1}{p_{\min}}
$$

min-p 留下的是 logit 比最大值低不超过 $T \ln(1/p_{\min})$ 的 token。这个窗口随温度线性变宽：$p_{\min} = 0.1$ 时，温度 1 是 2.3，温度 3 是 6.9。

**顺序。** 温度和截断谁先谁后，对 top-k 没有影响，对 top-p 和 min-p 有影响。Hugging Face transformers 的 `_get_logits_processor` 先做温度，再依次做 top-k、top-p、min-p，后一步在前一步重新归一化以后的分布上算。所以先 top-k 再 top-p 时，top-p 累计的是 top-k 留下的那几个放大以后的概率，留下的不多于两者单独留下的交集，有时更少。min-p 只看 $p_i / p_{\max}$，重新归一化不改变这个比，最大的那个前面也不会被截掉，所以前面的截断不改变 min-p 对剩下的 token 的判断；min-p 要是放在 top-p 前面，top-p 累计的就是 min-p 留下的、放大以后的概率，留下的可能更少。min-p 原文说它最早的人工评测用的实现是先截断、后除以温度，第二次人工评测换成了先温度、后截断。

**另一种截法：typical sampling**（2202.00666）。它不按概率大小留，而是按每个 token 的信息量 $-\log p_i$ 离这一步的熵有多近排，从最近的开始取，累计概率达到 $\tau$ 为止。所以熵高的一步里，概率最大的 token 反而可能被截掉。论文按任务选 $\tau$（写故事 0.2、摘要 0.95），说质量和 top-k、top-p 相当、重复更少。

**和投机解码的关系。** 投机解码用拒绝采样保证输出的分布等于目标模型的采样分布。用了温度和截断时，验证用的目标分布要换成目标模型截断、重新归一化以后的分布，草稿一侧用它自己实际采样的分布；两边的设置不必一样，只是两个分布差得越远，草稿被接受得越少。

<Callout type="warn">
截断要先排序，词表十几万时这一步本身很贵。Qrita（2602.01518 v4）先按 logit 的均值和标准差估一个阈值、砍掉大部分 token，再在剩下的里面分四段搜阈值，论文说输出和按稳定排序的做法一致；在 vLLM 上服务 `GPT-OSS-20B`（一张 H100，输入 256、输出 1024 个 token），端到端吞吐比 vLLM 之前默认的采样实现最多高 1.41 倍（三种截断设置的平均，论文没写 batch）。实现上还有一个容易忽略的差别：并列的 token 留不留。Hugging Face 的 top-k 把和第 $k$ 个并列的都留下，vLLM 的 Triton 实现只留 $k$ 个；top-p 在边界上的并列取决于排序稳不稳定。
</Callout>

## 手撕

NumPy：温度、top-k、top-p、min-p 四个函数，每个都把截掉的 token 的 logit 设成负无穷；`sampling_probs` 按 Hugging Face 的顺序把四步串起来，最后 softmax 重新归一化；`sample` 按这个分布抽一个，温度 0 时直接取 argmax。和本页的图是同一套算法。测试检查温度很低时等于 argmax、默认参数不改分布、top-k 的并列、top-p 留下越过 $p$ 的那一个、min-p 的窗口随温度线性变宽、先 top-k 再 top-p 比交集少，以及固定随机种子下的采样频率。

<AnnotatedCode src="inference/sampling_strategies.py" region="main" />
```

页面里的数（Design decision 5、9）：图的读数、`sampling-compare` 里每种设置留下的个数和概率、`sampling-temperature` 的三组概率和熵都按公式精确算出（计划作者算的，不是论文的数）。论文的数见「核对过的数字」：1904.09751 写 v2（ICLR 版，`GPT-2 Large`、WebText），p 的范围「通常在 0.9 到 1」是图注的话，0.95 只是主表的设置；min-p 的数写 v8 的表 2（Mistral 7B），GSM8K 上 top-p 在温度 0.7 时更高、这些数都低于 greedy 一起写；2506.13681 的四条照它的摘要和正文；Min-k 的数是它表 1 的 `LLaMA-3-8B-Instruct`、GSM8K；Qrita 的 1.41 倍是 v4 表 2 `GPT-OSS-20B` 一行三种设置的平均、相对 vLLM 之前默认的采样实现，batch 论文没写。Hugging Face 的处理顺序和并列的规则按 transformers、vLLM 主分支 2026-12-17 的代码。2026 年 6 月以后的只有 2609.15476，只在 `sampling-settings` 以「**追问」开头的段落里（D36），而且只看了摘要。

本页的对比题 `sampling-compare` 比的是图里拖得出来的设置（两个预设、温度 1 和 2 时 top-k、top-p、min-p 各留下几个），是 Explorable 页的对比题，交给用户在这一批里一起看（Design decision 1、E12）。

- [ ] **Step 9: self-consistency 的一句和 `related`**

`src/content/topics/reasoning/self-consistency.mdx`，`sc-what` 答案里温度 0.7、top-k 40 那一句的括号末尾：

原文：

```markdown
估计的是调整过的分布）。
```

改成：

```markdown
估计的是调整过的分布；温度和截断怎样改分布，见「采样策略：temperature、top-k、top-p 与 min-p」那一页）。
```

`src/content/topics/reasoning/self-consistency.mdx`，`related`：

原文：

```yaml
related: [chain-of-thought, test-time-scaling, bon-beam-mcts, parallel-thinking]
```

改成：

```yaml
related: [chain-of-thought, test-time-scaling, bon-beam-mcts, parallel-thinking, sampling-strategies]
```

self-consistency 是第 3 批的页（`reviewed: false`，等用户审），只加这一句，`updated` 不改。它的 E2E 不数 `#related a`，不用改。

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/sampling-strategies.spec.ts tests/e2e/self-consistency.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts`
Expected：`70 page(s) built`；`156 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单，在「mlp-backprop 的计算图节点」前面（8b 加的 pd-disaggregation 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
sampling-strategies 的 `temp`（灰色的柱、温度那一行读数和 `apply_temperature` 的 return）、`topk`、`topp`、`minp`（各自的截断线、截掉的 token 下面的标记、读数里那一格和 `top_k_filter` 的 return、`top_p_filter` 里算留几个的一行、`min_p_filter` 的 return）、`renorm`（主色的柱、最后一行读数和 `sampling_probs` 的 return）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」，在 `coding/mlp_backprop.py` 前面（8b 加的 `inference/pd_disaggregation.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`inference/sampling_strategies.py`（温度、top-k、top-p、min-p 和采样，截掉的 logit 记成负无穷，按 Hugging Face 的顺序串起来再重新归一化，NumPy；测试检查温度很低时等于 argmax、温度 0 和 k = 1 是 greedy、默认参数不改分布、top-k 留下并列的、top-p 留下越过 p 的那一个且并列按下标、min-p 的窗口随温度线性变宽、先 top-k 再 top-p 比交集少、sampling-strategies 的图里每种设置留下的个数，以及固定随机种子下的采样频率）、`coding/mlp_backprop.py`（NumPy
```

`pytest.ini` 不用改：这个解法不 import 别的目录。

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  92 passed (92)`、`Tests  705 passed (705)`（本任务不加单元测试）；pytest `497 passed`；`70 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`929 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 92、对比 56、计算 53、开放 59、手撕 45，共 305 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/inference solutions/inference`
Expected：没有输出。

Run: `grep -nwE "FA2|FA3|IO|GEMM|GEMV|COW|DRAM|SM|TBT|ITL|EP|PD|SSD|LRU|RDMA|AFD|DP|PP|FSM|DFA|PDA|CFG|EOS" src/content/topics/inference/sampling-strategies.mdx | grep -v "{ title:"`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/inference/sampling-strategies.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`sampling-strategies.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 只有 `sampling-settings` 追问里的 2609.15476（人工看一遍）。

- [ ] **Step 13: 量表格、公式和代码块**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/sampling-strategies/; done
ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs inference/sampling-strategies/ reasoning/self-consistency/
```

Expected：1280 一行 `tables=[] displays=3 cut=0 minDisplaySlack=429`；390 一行 `pageOverflow=0 scrollingDisplays=0`；`pre-scroll` 的两个 `[1280]` 行都是 `scrollingPre=[] scrollingAc=[]`。390 上两页的 AnnotatedCode 和 self-consistency 的 `pre` 在自己的框里滚动，可以接受。演练时量到的三个公式的余量（1280 / 390）：温度 599 / 189、重新归一化 572 / 162、min-p 的等价式 429 / 19；答案里没有 display 公式。数字差几个像素没关系，余量是负的才要改。

- [ ] **Step 14: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/inference/sampling-strategies/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停或点一次：
- 1280 宽：12 个字排一行，每个字一根灰色的柱和一根主色的柱；默认只有「光」「下」有主色的柱，「照」到「鱼」下面标着 p，「下」和「照」之间一条竖的实线。纵轴 0 到 1，刻度不压到柱。
- 把温度拖到 2：灰色的柱变平，竖线移到第 8 个字后面；top-p 拖到 1、min-p 拖到 0.1：出现警示色的虚线横线，「饭」以后标 m；温度拖到 3：横线降到最矮的灰色柱下面，所有字都有主色的柱。
- 鼠标移到 top-p 的竖线上（线的右边一点）：线、10 个 p、读数里「top-p 2 个」那一格和「手撕」里 `n = int(np.searchsorted(cum, p)) + 1` 一行一起高亮；移到一根主色的柱上：所有主色的柱、最后一行读数和 `return softmax(z)`。
- `sampling-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。正文里 GPT、GPQA、GSM8K、HF 之类有词表的弹出说明。
- 390 宽：图缩到屏宽，12 个字不挤在一起；滑块上下排，「预设」的取值在一行里；页面没有横向滚动，展开所有答案也没有。
- 暗色主题：灰色的柱、主色的柱、警示色的横线和读数里的数字都看得清，截掉的字颜色淡一些但读得出。
- 模块页 `/inference/` 第八张卡片写「5 道面试题 · 含手撕」；首页「推理优化」写「8 个知识点 · 42 题」，「手撕代码」写「51 个知识点 · 50 题」。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 15: 提交**

```bash
git add solutions/inference/sampling_strategies.py solutions/inference/test_sampling_strategies.py tests/e2e/sampling-strategies.spec.ts src/content/topics/inference/sampling-strategies.mdx src/content/topics/reasoning/self-consistency.mdx README.md
git commit -m "feat: sampling-strategies topic, the eighth page of the inference module, with temperature, top-k, top-p and min-p on a twelve-token toy distribution, the order of temperature and truncation, the min-p evidence and its re-examination, sampling settings for evaluation and serving, and the four filters and a sampler in NumPy, tests and E2E; link it from self-consistency"
```

---

### Task 3: constrained-decoding 的图（`ConstrainedStepper`）

**推荐模型：** standard（一个按字符走的小自动机和 10 个 token 的词表；索引、jump-forward 和分布扭曲的数都精确算）

**Files:**
- Create: `src/lib/constrained-decoding.ts`、`src/components/viz/ConstrainedStepper.tsx`、`tests/unit/constrained-decoding.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `cdx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`src/lib/attention.ts` 的 `softmax(logits)`（`-Infinity` 的项权重为 0）；`Stepper`（`steps: StepDef[]`，`children(step)`）、`Board`。页面里用 `<ConstrainedStepper client:visible />`（Task 4）。
- Produces：
  - `src/lib/constrained-decoding.ts`：`CD_STATES`（8）、`CD_START`（0）、`CD_ACCEPT`（7）、`cdNext(state, ch)`（走不通返回 `null`）、`CD_EDGES`、`CD_VOCAB`（`{`、`{"`、`n`、`"`、`":`、`:`、`1`、`17`、`}`、`null`，`null` 是结束符）、`CD_EOS`（9）、`cdLabel(t)`（结束符写成「结束」）、`cdWalk(state, text)`、`cdIndex()`（每个状态一个 `Map<token, 走到的状态>`）、`cdForced(state)`（`{ text, to }`）、`cdTokenize(state, text)`（最长匹配，返回 token 下标）、`CD_LOGITS0`、`cdMasked(state, logits)`、`CD_P5`、`CD_CLOSE`、`cdDistortion()`（`{ masked, conditioned }`）、`fmt3`；几何 `CD`（`W` 320、`H` 176）、`cdSx(s)`、`cdChipX(t)`、`cdChipCx(t)`、`cdBarY(p)`。
  - `src/components/viz/ConstrainedStepper.tsx`：`CD_STEP_DEFS`（5 步）、`cdFrame(step)`、`ConstrainedFigure({ step })`（单元测试用）和默认导出 `ConstrainedStepper`。`div.cdx[data-step]`，SVG 里状态 `g.cdx__state[data-s]`（当前状态加 `cdx__state--on`，接受状态带 `data-hl="eos"` 和外圈 `circle.cdx__ring`）、横条 `g.cdx__span--tok[data-hl="walk"]` 和 `g.cdx__span--jump[data-hl="jump"]`、token 的框 `g.cdx__chip--ok[data-t]`（合法的，`data-hl="index"`，结束符是 `eos`）和 `g.cdx__chip--no`、柱 `g.cdx__free`（灰）和 `g.cdx__masked[data-hl="mask"]`（主色，`rect[data-t]`）、索引 `text.cdx__rowlabel` 和 `text.cdx__cell[data-hl="index|eos"]`；读数 `div.cdx__read` 里的 `p.cdx__row`，`b[data-v]` 依次是第 ① 步 `legal`、`masked`，第 ② 步 `free`、`pick`、`p-pick`、`p-other`，第 ③ 步 `decoded`、`calls`、`state`，第 ④ 步 `forced`、`calls`、`retok`，第 ⑤ 步 `m1`、`m17`、`c1`、`c17`。
  - 联动 key：`index`、`eos`、`mask`、`walk`、`jump`。Task 4 的 `constrained_decoding.py` 五个都用。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/constrained-decoding.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { CD_STEP_DEFS, ConstrainedFigure, cdFrame } from '../../src/components/viz/ConstrainedStepper';
import { CD, CD_ACCEPT, CD_EOS, CD_LOGITS0, CD_VOCAB, cdChipX, cdDistortion, cdForced, cdIndex, cdLabel, cdMasked, cdNext, cdSx, cdTokenize, cdWalk } from '../../src/lib/constrained-decoding';

const v = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const labels = (m: Map<number, number>) => [...m.keys()].map(cdLabel);
const unescape = (s: string | undefined) => s?.replace(/&quot;/g, '"');

/** 不经过自动机的暴力检查：列出语言里数字最多 3 位的所有串，状态 s 取一个走到 s 的前缀，看「前缀 + token」是不是某个串的开头 */
const D = [...'0123456789'];
const DIGIT_STRINGS = [...D, ...D.flatMap((a) => D.map((b) => a + b)), ...D.flatMap((a) => D.flatMap((b) => D.map((c) => a + b + c)))];
const LANGUAGE = DIGIT_STRINGS.map((d) => `{"n":${d}}`);
const REACH = ['', '{', '{"', '{"n', '{"n"', '{"n":', '{"n":1', '{"n":1}'];

describe('constrained-decoding automaton and index', () => {
  it('the automaton reads {"n": then digits then }, and only state 7 accepts', () => {
    for (const s of LANGUAGE) expect(cdWalk(0, s), s).toBe(CD_ACCEPT);
    for (const s of ['{"n":}', '{"n"1}', '{"m":1}', '{"n":1}}', '{"n":a}']) expect(cdWalk(0, s) === CD_ACCEPT, s).toBe(false);
    expect(cdWalk(0, '{"n":')).toBe(5);
    expect(cdNext(6, '}')).toBe(7);
    expect(cdNext(7, '}')).toBeNull();
  });
  it('multi-character tokens cross states: {" from 0 to 2, ": from 3 to 5, 17 from 5 to 6; ": is illegal at 1', () => {
    expect(cdWalk(0, '{"')).toBe(2);
    expect(cdWalk(3, '":')).toBe(5);
    expect(cdWalk(5, '17')).toBe(6);
    expect(cdWalk(6, '17')).toBe(6);
    expect(cdWalk(1, '":')).toBeNull();
  });
  it('the index lists the legal tokens of every state, the end token only in the accepting state', () => {
    const index = cdIndex();
    expect(index.map(labels)).toEqual([['{', '{"'], ['"'], ['n'], ['"', '":'], [':'], ['1', '17'], ['1', '17', '}'], ['结束']]);
    expect(index[3].get(4)).toBe(5);
    expect(index[CD_ACCEPT].get(CD_EOS)).toBe(CD_ACCEPT);
  });
  it('the index agrees with a brute-force check on prefixes of strings in the language', () => {
    const index = cdIndex();
    REACH.forEach((pre, s) => {
      expect(cdWalk(0, pre), pre).toBe(s);
      CD_VOCAB.forEach((text, t) => {
        const ok = text === null ? LANGUAGE.includes(pre) : LANGUAGE.some((w) => w.startsWith(pre + text));
        expect(index[s].has(t), `state ${s}, token ${cdLabel(t)}`).toBe(ok);
      });
    });
  });
  it('the forced text: {"n": from the start, "n": after {, nothing where the digits branch or after }', () => {
    expect(cdForced(0)).toEqual({ text: '{"n":', to: 5 });
    expect(cdForced(1)).toEqual({ text: '"n":', to: 5 });
    expect(cdForced(5)).toEqual({ text: '', to: 5 });
    expect(cdForced(6)).toEqual({ text: '', to: 6 });
    expect(cdForced(CD_ACCEPT)).toEqual({ text: '', to: CD_ACCEPT });
  });
  it('retokenising the forced text takes the longest legal token: {" n ":, not five single characters', () => {
    expect(cdTokenize(0, '{"n":').map(cdLabel)).toEqual(['{"', 'n', '":']);
    expect(cdTokenize(1, '"n":').map(cdLabel)).toEqual(['"', 'n', '":']);
    expect(cdTokenize(5, '17}').map(cdLabel)).toEqual(['17', '}']);
    expect(() => cdTokenize(0, 'n')).toThrow();
  });
  it('the mask: the unconstrained argmax is ", after masking {" 0.731 and { 0.269', () => {
    const m = cdMasked(0, CD_LOGITS0);
    expect(m[1]).toBeCloseTo(0.731059, 6);
    expect(m[0]).toBeCloseTo(0.268941, 6);
    expect(m.filter((p) => p > 0)).toHaveLength(2);
    expect(CD_LOGITS0.indexOf(Math.max(...CD_LOGITS0))).toBe(3);
  });
  it('distortion: masking step by step gives 0.75 / 0.25, conditioning on a grammatical output 0.625 / 0.375', () => {
    const d = cdDistortion();
    expect(d.masked[0]).toBeCloseTo(0.75, 12);
    expect(d.masked[1]).toBeCloseTo(0.25, 12);
    expect(d.conditioned[0]).toBeCloseTo(0.625, 12);
    expect(d.conditioned[1]).toBeCloseTo(0.375, 12);
  });
  it('the geometry fits: states and chips inside the board, the grid above the bottom', () => {
    expect(cdSx(0) - CD.R - 2.5).toBeGreaterThanOrEqual(0);
    expect(cdSx(7) + CD.R + 2.5).toBeLessThanOrEqual(CD.W);
    expect(cdChipX(9) + CD.CHIP_W).toBeLessThanOrEqual(CD.W);
    expect(CD.GRID_Y0 + CD.GRID * 8).toBeLessThanOrEqual(CD.H);
    expect(CD.BAR_Y0 - CD.BAR_H).toBeGreaterThan(CD.CHIP_Y + CD.CHIP_H);
  });
});

describe('ConstrainedFigure', () => {
  it('five steps, each with a title', () => {
    expect(CD_STEP_DEFS).toHaveLength(5);
    expect(cdFrame(0).state).toBe(0);
    expect(cdFrame(2).state).toBe(5);
    expect(cdFrame(3).spans).toEqual([{ from: 0, to: 5, label: '{"n":', kind: 'jump' }]);
  });
  it('step 1: two legal chips under the index key, eight masked, the whole index below, the readout lists them', () => {
    const html = renderToStaticMarkup(<ConstrainedFigure step={0} />);
    expect(count(html, /class="cdx__chip cdx__chip--ok" data-hl="index"/g)).toBe(2);
    expect(count(html, /class="cdx__cell" data-hl="index"/g)).toBe(12);
    expect(count(html, /class="cdx__rowlabel"/g)).toBe(8);
    expect(count(html, /cdx__chip--no/g)).toBe(8);
    expect(unescape(v(html, 'legal'))).toBe('{、{"');
    expect(v(html, 'masked')).toBe('8');
    expect(count(html, /cdx__state--on" data-s="0"/g)).toBe(1);
    expect(count(html, /data-hl="eos"/g)).toBe(2);
    expect(html).not.toContain('<!-- -->');
  });
  it('step 2: grey bars for all ten tokens, accent bars only for the two legal ones, no index', () => {
    const html = renderToStaticMarkup(<ConstrainedFigure step={1} />);
    expect(count(html, /cdx__cell/g)).toBe(0);
    expect(html.match(/<g class="cdx__free">(.*?)<\/g>/)?.[1].match(/<rect/g)).toHaveLength(10);
    expect(html.match(/<g class="cdx__masked" data-hl="mask">(.*?)<\/g>/)?.[1].match(/<rect/g)).toHaveLength(2);
    expect([unescape(v(html, 'free')), unescape(v(html, 'pick')), v(html, 'p-pick'), v(html, 'p-other')]).toEqual(['"', '{"', '0.731', '0.269']);
    expect(html).not.toContain('<!-- -->');
  });
  it('step 3: three token spans under the walk key and the whole index', () => {
    const html = renderToStaticMarkup(<ConstrainedFigure step={2} />);
    expect(count(html, /class="cdx__span cdx__span--tok" data-hl="walk"/g)).toBe(3);
    expect(count(html, /class="cdx__cell" data-hl="index"/g)).toBe(12);
    expect(count(html, /class="cdx__cell" data-hl="eos"/g)).toBe(1);
    expect(count(html, /class="cdx__rowlabel"/g)).toBe(8);
    expect([unescape(v(html, 'decoded')), v(html, 'calls'), v(html, 'state')]).toEqual(['{" n ":', '3', '5']);
    expect(count(html, /cdx__state--on" data-s="5"/g)).toBe(1);
    expect(html).not.toContain('<!-- -->');
  });
  it('step 4: one jump span, no model call, the same tokens after retokenising, the index below', () => {
    const html = renderToStaticMarkup(<ConstrainedFigure step={3} />);
    expect(count(html, /class="cdx__cell"/g)).toBe(13);
    expect(count(html, /class="cdx__span cdx__span--jump" data-hl="jump"/g)).toBe(1);
    expect(count(html, /cdx__span--tok/g)).toBe(0);
    expect([unescape(v(html, 'forced')), v(html, 'calls'), unescape(v(html, 'retok'))]).toEqual(['{"n":', '0', '{" n ":']);
    expect(html).toContain('逐个解码要 3 次');
    expect(html).toContain(`width="${cdSx(5) - cdSx(0) - 2}"`);
  });
  it('step 5: the state-5 bars and the two distributions over whole outputs, no index', () => {
    const html = renderToStaticMarkup(<ConstrainedFigure step={4} />);
    expect(count(html, /cdx__cell/g)).toBe(0);
    expect(html.match(/<g class="cdx__masked" data-hl="mask">(.*?)<\/g>/)?.[1].match(/data-t="(\d)"/g)).toEqual(['data-t="6"', 'data-t="7"']);
    expect([v(html, 'm1'), v(html, 'm17'), v(html, 'c1'), v(html, 'c17')]).toEqual(['0.750', '0.250', '0.625', '0.375']);
    expect(html.match(/cdx__chip--ok" data-hl="index" data-t="(\d)"/g)).toEqual(['cdx__chip--ok" data-hl="index" data-t="6"', 'cdx__chip--ok" data-hl="index" data-t="7"']);
    expect(html).not.toContain('<!-- -->');
  });
});
```

索引的测试不经过 `cdIndex`：列出语言里数字最多 3 位的全部 1110 个串，看「走到状态 s 的前缀 + token」是不是其中某个串的开头。3 位够用：任何一个 token 最多再读 2 个数字。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/constrained-decoding.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/ConstrainedStepper'`（或 `../../src/lib/constrained-decoding`）。

- [ ] **Step 3: 自动机、索引和几个数**

新建 `src/lib/constrained-decoding.ts`：

```ts
/**
 * constrained-decoding「图示」：玩具语法 {"n": 后接一个或多个数字再接 }，10 个 token 的玩具词表（示意）。
 * 语法写成按字符走的确定有限自动机：状态 0 到 7，7 是接受状态。每个 token 从某个状态起按字符走一遍，走得通就在这个状态下合法；
 * 结束符只在接受状态合法。和 solutions/inference/constrained_decoding.py 是同一套算法。
 */
import { softmax } from './attention';

export const CD_STATES = 8;
export const CD_START = 0;
export const CD_ACCEPT = 7;
const DIGITS = '0123456789';

/** 按字符走一步，走不通返回 null */
export function cdNext(state: number, ch: string): number | null {
  const fixed: Record<number, string> = { 0: '{', 1: '"', 2: 'n', 3: '"', 4: ':' };
  if (state in fixed) return ch === fixed[state] ? state + 1 : null;
  if (state === 5) return DIGITS.includes(ch) ? 6 : null;
  if (state === 6) return DIGITS.includes(ch) ? 6 : ch === '}' ? 7 : null;
  return null;
}

/** 状态之间的边，图上按这个画：5 → 6 和 6 的自环是「数字」 */
export const CD_EDGES: readonly { from: number; to: number; label: string }[] = [
  { from: 0, to: 1, label: '{' },
  { from: 1, to: 2, label: '"' },
  { from: 2, to: 3, label: 'n' },
  { from: 3, to: 4, label: '"' },
  { from: 4, to: 5, label: ':' },
  { from: 5, to: 6, label: '数字' },
  { from: 6, to: 6, label: '数字' },
  { from: 6, to: 7, label: '}' },
];

/** 10 个 token；null 是结束符 */
export const CD_VOCAB: readonly (string | null)[] = ['{', '{"', 'n', '"', '":', ':', '1', '17', '}', null];
export const CD_EOS = 9;
export const cdLabel = (t: number): string => CD_VOCAB[t] ?? '结束';

/** 一个 token 从 state 起按字符走，走完到哪个状态；中途走不通返回 null */
export function cdWalk(state: number, text: string): number | null {
  let s: number | null = state;
  for (const ch of text) {
    s = cdNext(s, ch);
    if (s === null) return null;
  }
  return s;
}

/** 每个状态下合法的 token 和走到的状态（Outlines 的索引：解码前算好，每一步只查表） */
export function cdIndex(): Map<number, number>[] {
  const index: Map<number, number>[] = [];
  for (let s = 0; s < CD_STATES; s++) {
    const m = new Map<number, number>();
    CD_VOCAB.forEach((text, t) => {
      if (text === null) {
        if (s === CD_ACCEPT) m.set(t, s);
      } else {
        const n = cdWalk(s, text);
        if (n !== null) m.set(t, n);
      }
    });
    index.push(m);
  }
  return index;
}

const ALPHABET = ['{', '"', 'n', ':', '}', ...DIGITS];

/** 从 state 起只有一条路可走的那段字符，和走完到的状态（jump-forward 直接拼上的部分）；接受状态和有分叉的状态停下 */
export function cdForced(state: number): { text: string; to: number } {
  let s = state;
  let text = '';
  while (s !== CD_ACCEPT) {
    const outs = ALPHABET.filter((ch) => cdNext(s, ch) !== null);
    if (outs.length !== 1) break;
    text += outs[0];
    s = cdNext(s, outs[0])!;
  }
  return { text, to: s };
}

/** 按词表把一段强制的文字重新分词：每次取这个状态下合法、又是剩下文字开头的最长 token */
export function cdTokenize(state: number, text: string): number[] {
  const index = cdIndex();
  const out: number[] = [];
  let s = state;
  let rest = text;
  while (rest.length > 0) {
    let best = -1;
    for (const t of index[s].keys()) {
      const v = CD_VOCAB[t];
      if (v !== null && rest.startsWith(v) && (best < 0 || v.length > (CD_VOCAB[best] as string).length)) best = t;
    }
    if (best < 0) throw new Error(`cdTokenize: no token fits "${rest}" at state ${s}`);
    out.push(best);
    s = index[s].get(best)!;
    rest = rest.slice((CD_VOCAB[best] as string).length);
  }
  return out;
}

/** 第 ② 步：模型在状态 0 给 10 个 token 的 logit（编的），最大的是不合法的 " */
export const CD_LOGITS0: readonly number[] = [1, 2, -1, 2.5, 0, -1.5, 0.5, -0.5, -1, -2];

/** 加 mask：不合法的 logit 记成 -Infinity，再 softmax */
export function cdMasked(state: number, logits: readonly number[]): number[] {
  const legal = cdIndex()[state];
  return softmax(logits.map((z, t) => (legal.has(t) ? z : -Infinity)));
}

/**
 * 第 ⑤ 步：状态 5（{"n": 之后）模型给 " 0.6、1 0.3、17 0.1（想写成字符串 "17"）；
 * 写了 1 以后 } 0.5，写了 17 以后 } 0.9，其余的概率都给了不合法的 token。
 */
export const CD_P5: readonly number[] = [0, 0, 0, 0.6, 0, 0, 0.3, 0.1, 0, 0];
export const CD_CLOSE = { 6: 0.5, 7: 0.9 } as const;

/** 两个完整输出 {"n":1} 和 {"n":17}：每一步 mask 再重新归一化，和按「输出合乎语法」条件化以后的概率 */
export function cdDistortion(): { masked: [number, number]; conditioned: [number, number] } {
  const m = cdMasked(5, CD_P5.map((p) => (p > 0 ? Math.log(p) : -Infinity)));
  // 写了 1 或 17 以后，合法的只有数字和 }，模型给数字的概率是 0，mask 以后 } 是 1
  const masked: [number, number] = [m[6], m[7]];
  const joint = [CD_P5[6] * CD_CLOSE[6], CD_P5[7] * CD_CLOSE[7]];
  const z = joint[0] + joint[1];
  return { masked, conditioned: [joint[0] / z, joint[1] / z] };
}

export const fmt3 = (x: number): string => x.toFixed(3);

/** 几何（viewBox 320 × 176）：上面是自动机，8 个状态排成一行，下面一行是已经解码的 token 跨过哪几个状态；中间是 10 个 token；最下面第 ②、⑤ 步画概率的柱，第 ③ 步画索引 */
export const CD = { W: 320, H: 176, SX0: 22, SX: 39, SY: 30, R: 8, SPAN_Y: 42, SPAN_H: 11, CHIP_X0: 18, CHIP: 30, CHIP_W: 28, CHIP_Y: 62, CHIP_H: 15, BAR_Y0: 164, BAR_H: 72, BAR: 8, GRID_Y0: 86, GRID: 10 } as const;
export const cdSx = (s: number): number => CD.SX0 + CD.SX * s;
export const cdChipX = (t: number): number => CD.CHIP_X0 + CD.CHIP * t;
export const cdChipCx = (t: number): number => cdChipX(t) + CD.CHIP_W / 2;
export const cdBarY = (p: number): number => CD.BAR_Y0 - p * CD.BAR_H;
```

语法故意很小（Design decision 5）：页面讲的是「按字符走的自动机 + 词表」怎样变成每一步的 mask，不是 JSON Schema 的全部写法。词表里有跨好几个字符、也跨好几个状态的 token（`{"`、`":`、`17`），所以索引要从每个状态起把每个 token 按字符走完；这是 Outlines（2307.09702 §3）索引的做法，解码前对每个状态、每个 token 走一遍，解码时每一步只查表。结束符只在接受状态合法。`cdForced` 在字符的层面找唯一的一条路（每个状态只有一条出边就接着走），和 SGLang（2312.07104 v2 附录 B.2）的 jump-forward 一样；拼上的字符按词表重新分词，这里取每一步最长的合法 token（示意：真实的 tokenizer 按自己的规则切）。第 ⑤ 步的两个完整输出是 `{"n":1}` 和 `{"n":17}`：逐步 mask 在状态 5 把「1」「17」的 0.3、0.1 归一化成 0.75、0.25，之后合法的只有数字和「}」，模型给数字的概率是 0，「}」都是 1；条件化要乘上模型自己给「}」的 0.5 和 0.9，得到 0.15 比 0.09，也就是 0.625 比 0.375（Grammar-Aligned Decoding，2405.21047 的问题设定）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/ConstrainedStepper.tsx`：

```tsx
import { softmax } from '../../lib/attention';
import {
  CD,
  CD_ACCEPT,
  CD_EDGES,
  CD_EOS,
  CD_LOGITS0,
  CD_P5,
  CD_STATES,
  CD_VOCAB,
  cdBarY,
  cdChipCx,
  cdChipX,
  cdDistortion,
  cdForced,
  cdIndex,
  cdLabel,
  cdMasked,
  cdSx,
  cdTokenize,
  cdWalk,
  fmt3,
} from '../../lib/constrained-decoding';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 5 步的标题和说明：索引照 Outlines（2307.09702 §3），jump-forward 和重新分词照 SGLang（2312.07104 v2 附录 B.2），分布扭曲照 Grammar-Aligned Decoding（2405.21047）的问题设定 */
export const CD_STEP_DEFS: StepDef[] = [
  {
    title: '① 每个状态下哪些 token 合法：解码前就查好',
    caption:
      '语法是「{"n":」后接一个或多个数字再接「}」，写成按字符走的确定有限自动机：上面 8 个圆是状态，边上写着要读的字符，双圈的 7 是接受状态。词表 10 个 token，「{"」「":」「17」都跨好几个字符。解码前从每个状态起把每个 token 按字符走一遍，走得通就记进索引（下面的表：行是状态，列是 token，格子里是读完走到的状态，空着的不合法，结束符只在接受状态 7 合法）。开始时在状态 0，合法的只有「{」和「{"」（主色的框），另外 8 个被 mask（虚线框）。',
  },
  {
    title: '② mask 作用在 logits 上：不合法的记成负无穷',
    caption:
      '灰色的柱是模型在状态 0 给的概率（logits 是编的）：最大的是「"」，直接取最大会写出一个不合法的开头。mask 把 8 个不合法的 logit 记成负无穷再 softmax，只剩「{"」和「{」，主色的柱是重新归一化以后的概率；greedy 取「{"」。',
  },
  {
    title: '③ 一个 token 跨过好几个状态',
    caption:
      '接着逐个 token 解码，写出「{"」「n」「":」，自动机下面的横条标出每个 token 跨过哪几个状态：「{"」走过 0、1、2，「":」走过 3、4、5。所以建索引时要把每个 token 按字符走完，不能只看第一个字符；只看第一个字符的话，「":」在状态 1 也算合法，可它读到「:」就走不通了。现在到了状态 5，合法的是「1」和「17」。',
  },
  {
    title: '④ 只有一条路时直接拼上（jump-forward）',
    caption:
      '从状态 0 到状态 5，自动机每一步都只有一条边，「{"n":」是唯一的写法，不用问模型。jump-forward 直接把这 5 个字符拼上（警示色的横条），不调用模型，第 ③ 步逐个解码要调 3 次。字符唯一不等于切法唯一：索引里状态 0 下「{」和「{"」都合法，所以拼上的文字要按词表重新分词，这里取最长的合法 token，得到「{"」「n」「":」。到状态 5 又有分叉（写哪个数字），从这里起再问模型。',
  },
  {
    title: '⑤ 每一步各自重新归一化，分布被扭曲',
    caption:
      '状态 5 模型给「"」0.6（它想写成字符串），「1」0.3，「17」0.1；mask 以后「1」0.75，「17」0.25。写了「1」以后模型给「}」0.5，写了「17」以后给 0.9，其余的都给了不合法的 token。逐步 mask 只看眼前一步，「1」开头的输出占 0.75；按「输出合乎语法」条件化，应该是 0.3 × 0.5 比 0.1 × 0.9，也就是 0.625 比 0.375。',
  },
];

interface Span {
  from: number;
  to: number;
  label: string;
  kind: 'tok' | 'jump';
}

interface Frame {
  state: number;
  spans: Span[];
  bars: { free: number[]; masked: number[] } | null;
  grid: boolean;
}

/** 每一步画什么：当前状态、自动机下面的横条、最下面的柱（第 ②、⑤ 步）或索引（第 ①、③、④ 步） */
export function cdFrame(step: number): Frame {
  const toks = cdTokenize(0, cdForced(0).text);
  const decoded: Span[] = [];
  let s = 0;
  for (const t of toks) {
    const to = cdWalk(s, CD_VOCAB[t] as string)!;
    decoded.push({ from: s, to, label: cdLabel(t), kind: 'tok' });
    s = to;
  }
  const f = cdForced(0);
  if (step === 0) return { state: 0, spans: [], bars: null, grid: true };
  if (step === 1) return { state: 0, spans: [], bars: { free: softmax([...CD_LOGITS0]), masked: cdMasked(0, CD_LOGITS0) }, grid: false };
  if (step === 2) return { state: s, spans: decoded, bars: null, grid: true };
  if (step === 3) return { state: f.to, spans: [{ from: 0, to: f.to, label: f.text, kind: 'jump' }], bars: null, grid: true };
  const logs = CD_P5.map((p) => (p > 0 ? Math.log(p) : -Infinity));
  return { state: s, spans: decoded, bars: { free: [...CD_P5], masked: cdMasked(5, logs) }, grid: false };
}

function Chain({ state }: { state: number }) {
  return (
    <>
      {CD_EDGES.map((e) =>
        e.from === e.to ? (
          <g key={`${e.from}${e.to}`}>
            <path className="cdx__edge" d={`M${cdSx(e.from) - 4},${CD.SY - CD.R + 1} C${cdSx(e.from) - 12},${CD.SY - 26} ${cdSx(e.from) + 12},${CD.SY - 26} ${cdSx(e.from) + 4},${CD.SY - CD.R + 1}`} />
            <text className="cdx__elabel" x={cdSx(e.from)} y={CD.SY - 21} textAnchor="middle">
              {e.label}
            </text>
          </g>
        ) : (
          <g key={`${e.from}${e.to}`}>
            <line className="cdx__edge" x1={cdSx(e.from) + CD.R} y1={CD.SY} x2={cdSx(e.to) - CD.R} y2={CD.SY} />
            <text className="cdx__elabel" x={(cdSx(e.from) + cdSx(e.to)) / 2} y={CD.SY - 4} textAnchor="middle">
              {e.label}
            </text>
          </g>
        ),
      )}
      {Array.from({ length: CD_STATES }, (_, s) => (
        <g key={s} className={s === state ? 'cdx__state cdx__state--on' : 'cdx__state'} data-hl={s === CD_ACCEPT ? 'eos' : undefined} data-s={s}>
          {s === CD_ACCEPT && <circle className="cdx__ring" cx={cdSx(s)} cy={CD.SY} r={CD.R + 2.5} />}
          <circle cx={cdSx(s)} cy={CD.SY} r={CD.R} />
          <text x={cdSx(s)} y={CD.SY + 3} textAnchor="middle">
            {String(s)}
          </text>
        </g>
      ))}
    </>
  );
}

function Readouts({ step }: { step: number }) {
  const legal = [...cdIndex()[0].keys()];
  if (step === 0)
    return (
      <p className="cdx__row" data-hl="index">
        {'状态 0 合法：'}
        <b data-v="legal">{legal.map(cdLabel).join('、')}</b>
        {'；被 mask 的 '}
        <b data-v="masked">{String(CD_VOCAB.length - legal.length)}</b>
        {' 个'}
      </p>
    );
  if (step === 1) {
    const free = softmax([...CD_LOGITS0]);
    const m = cdMasked(0, CD_LOGITS0);
    const top = free.indexOf(Math.max(...free));
    const pick = m.indexOf(Math.max(...m));
    return (
      <>
        <p className="cdx__row">
          {'不加约束取最大：'}
          <b data-v="free">{cdLabel(top)}</b>
          {`（${fmt3(free[top])}），不合法`}
        </p>
        <p className="cdx__row" data-hl="mask">
          {'mask 以后：'}
          <b data-v="pick">{cdLabel(pick)}</b>
          {' '}
          <b data-v="p-pick">{fmt3(m[pick])}</b>
          {`、${cdLabel(0)} `}
          <b data-v="p-other">{fmt3(m[0])}</b>
        </p>
      </>
    );
  }
  const tokIds = cdTokenize(0, cdForced(0).text);
  const toks = tokIds.map(cdLabel).join(' ');
  if (step === 2)
    return (
      <p className="cdx__row" data-hl="walk">
        {'已解码 '}
        <b data-v="decoded">{toks}</b>
        {'，调了 '}
        <b data-v="calls">{String(tokIds.length)}</b>
        {` 次模型，走过 ${cdForced(0).text.length} 个字符，到状态 `}
        <b data-v="state">{String(cdFrame(2).state)}</b>
      </p>
    );
  if (step === 3)
    return (
      <>
        <p className="cdx__row" data-hl="jump">
          {'只有一条路的一段 '}
          <b data-v="forced">{cdForced(0).text}</b>
          {' 直接拼上，调了 '}
          <b data-v="calls">0</b>
          {` 次模型（逐个解码要 ${tokIds.length} 次）`}
        </p>
        <p className="cdx__row">
          {'按词表重新分词：'}
          <b data-v="retok">{toks}</b>
        </p>
      </>
    );
  const d = cdDistortion();
  return (
    <>
      <p className="cdx__row" data-hl="mask">
        {'逐步 mask：{"n":1} '}
        <b data-v="m1">{fmt3(d.masked[0])}</b>
        {'，{"n":17} '}
        <b data-v="m17">{fmt3(d.masked[1])}</b>
      </p>
      <p className="cdx__row">
        {'按合乎语法条件化：{"n":1} '}
        <b data-v="c1">{fmt3(d.conditioned[0])}</b>
        {'，{"n":17} '}
        <b data-v="c17">{fmt3(d.conditioned[1])}</b>
      </p>
    </>
  );
}

/**
 * 第 step 步：上面是自动机（当前状态用主色），下面一行横条是已经解码的 token 读过的边（字符在边上）；中间 10 个 token 的框，在当前状态下合法的是主色的实线框；
 * 最下面第 ② 和第 ⑤ 步画概率（灰色是不加约束的，主色是 mask、重新归一化以后的），第 ①、③、④ 步画索引。
 * 联动 key：index（合法的框和索引的格子）、walk（逐个解码的横条）、jump（jump-forward 的横条）、mask（主色的柱和 mask 以后的读数）、eos（接受状态和结束符那一格）。
 */
export function ConstrainedFigure({ step }: { step: number }) {
  const f = cdFrame(step);
  const index = cdIndex();
  const legal = index[f.state];
  return (
    <div className="cdx" data-step={step}>
      <Board width={CD.W} height={CD.H} label={`Constrained decoding 第 ${step + 1} 步：${CD_STEP_DEFS[step].title}`}>
        <Chain state={f.state} />
        {f.spans.map((sp) => (
          <g key={`${sp.from}-${sp.label}`} className={`cdx__span cdx__span--${sp.kind}`} data-hl={sp.kind === 'jump' ? 'jump' : 'walk'}>
            <rect x={cdSx(sp.from) + 1} y={CD.SPAN_Y} width={cdSx(sp.to) - cdSx(sp.from) - 2} height={CD.SPAN_H} rx={2} />
            <text x={(cdSx(sp.from) + cdSx(sp.to)) / 2} y={CD.SPAN_Y + 8} textAnchor="middle">
              {sp.label}
            </text>
          </g>
        ))}
        {CD_VOCAB.map((_, t) => (
          <g key={t} className={legal.has(t) ? 'cdx__chip cdx__chip--ok' : 'cdx__chip cdx__chip--no'} data-hl={legal.has(t) ? (t === CD_EOS ? 'eos' : 'index') : undefined} data-t={t}>
            <rect x={cdChipX(t)} y={CD.CHIP_Y} width={CD.CHIP_W} height={CD.CHIP_H} rx={3} />
            <text x={cdChipCx(t)} y={CD.CHIP_Y + 11} textAnchor="middle">
              {cdLabel(t)}
            </text>
          </g>
        ))}
        {f.bars && (
          <>
            <g className="cdx__free">
              {f.bars.free.map((p, t) => (
                <rect key={t} x={cdChipCx(t) - CD.BAR - 1} y={cdBarY(p)} width={CD.BAR} height={CD.BAR_Y0 - cdBarY(p)} />
              ))}
            </g>
            <g className="cdx__masked" data-hl="mask">
              {f.bars.masked.map((p, t) => (p > 0 ? <rect key={t} data-t={t} x={cdChipCx(t) + 1} y={cdBarY(p)} width={CD.BAR} height={CD.BAR_Y0 - cdBarY(p)} /> : null))}
            </g>
            <line className="cdx__axis" x1={CD.CHIP_X0} y1={CD.BAR_Y0} x2={cdChipX(9) + CD.CHIP_W} y2={CD.BAR_Y0} />
          </>
        )}
        {f.grid &&
          index.map((m, s) => (
            <g key={s}>
              <text className="cdx__rowlabel" x={CD.CHIP_X0 - 4} y={CD.GRID_Y0 + CD.GRID * s + 7.5} textAnchor="end">
                {String(s)}
              </text>
              {[...m.entries()].map(([t, to]) => (
                <text key={t} className="cdx__cell" data-hl={t === CD_EOS ? 'eos' : 'index'} x={cdChipCx(t)} y={CD.GRID_Y0 + CD.GRID * s + 7.5} textAnchor="middle">
                  {`→${to}`}
                </text>
              ))}
            </g>
          ))}
      </Board>
      <div className="cdx__read mono">
        <Readouts step={step} />
      </div>
    </div>
  );
}

/** constrained-decoding 页「图示」：玩具语法和 10 个 token 的词表，五步 */
export default function ConstrainedStepper() {
  return (
    <Stepper label="Constrained decoding：一个按字符走的自动机、10 个 token 的词表，逐步看 mask、跨状态的 token、jump-forward 和分布扭曲" steps={CD_STEP_DEFS}>
      {(step) => <ConstrainedFigure step={step} />}
    </Stepper>
  );
}
```

横条从一个状态的圆心画到另一个的圆心，字符在边上，相邻两个 token 的横条之间空 2 个单位。图的高度 5 步都一样（Stepper 切换时不跳）：下半张图第 ②、⑤ 步画柱，第 ①、③、④ 步画索引（第 ① 步讲索引怎么建，第 ④ 步用它说明字符唯一不等于切法唯一）。读数里的调用次数用 `cdTokenize(0, cdForced(0).text).length` 算，不写死。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/constrained-decoding.test.tsx`
Expected：`Tests  15 passed (15)`。

- [ ] **Step 6: 样式**

先确认前缀没人用过。Run: `grep -c 'cdx' src/styles/viz.css`，Expected：`0`。

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- ConstrainedStepper（constrained-decoding 的「图示」：按字符走的自动机、10 个 token 的词表，mask、跨状态的 token、jump-forward 和分布扭曲） ---------- */
.cdx .viz-svg { max-width: 560px; margin-inline: auto; }
.cdx__edge { fill: none; stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .cdx__elabel { font-size: 7.5px; fill: var(--text-2); }
.cdx__state circle { fill: var(--surface); stroke: var(--viz-muted); stroke-width: 1; }
.cdx__state .cdx__ring { fill: none; }
.viz-svg .cdx__state text { font-size: 8px; fill: var(--text); pointer-events: none; }
/* 当前状态：主色实心 */
.cdx__state--on circle:not(.cdx__ring) { fill: var(--accent); stroke: var(--accent); }
.viz-svg .cdx__state--on text { fill: var(--on-accent); font-weight: 700; }
/* 自动机下面的横条：逐个解码的 token 跨过的状态是主色描边，jump-forward 直接拼上的是警示色 */
.cdx__span rect { fill: var(--surface); stroke-width: 1; }
.cdx__span--tok rect { stroke: var(--accent); }
.cdx__span--jump rect { fill: var(--warn-bg); stroke: var(--warn-text); }
.viz-svg .cdx__span text { font-size: 7.5px; fill: var(--text); pointer-events: none; }
/* 当前状态下合法的 token：主色实线框；被 mask 的：灰色虚线框 */
.cdx__chip--ok rect { fill: var(--surface); stroke: var(--accent); stroke-width: 1.5; }
.cdx__chip--no rect { fill: none; stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 2 1.5; }
.viz-svg .cdx__chip text { font-size: 8px; fill: var(--text); pointer-events: none; }
.viz-svg .cdx__chip--no text { fill: var(--text-2); }
/* 灰色的柱：不加约束的概率；主色的柱：mask、重新归一化以后的概率 */
.cdx__free rect { fill: color-mix(in srgb, var(--viz-muted) 55%, transparent); }
.cdx__masked rect { fill: var(--accent); }
.cdx__axis { stroke: var(--viz-muted); stroke-width: 1; }
/* 第 ③ 步的索引：行是状态，格子里是走到的状态 */
.viz-svg .cdx__rowlabel { font-size: 7.5px; fill: var(--text-2); }
.viz-svg .cdx__cell { font-size: 7.5px; fill: var(--accent); }
.viz-svg .cdx__cell[data-hl-on] { font-weight: 700; }
.cdx__read { margin: 8px 0 0; font-size: 0.78rem; line-height: 1.7; }
.cdx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.cdx__read b { color: var(--accent); }
.cdx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

当前状态是主色实心的圆、字用 `--on-accent`；合法的 token 是主色实线框，被 mask 的是 `--viz-muted` 的虚线框、字用 `--text-2`；jump-forward 的横条用 `--warn-bg` 填、`--warn-text` 描边（Task 1 的 min-p 横线也是警示色，两张图不在同一页）。灰色的柱和 Task 1 一样用 `--viz-muted` 加透明度。本计划不加新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。SVG 里的字（框里的 token、索引的格子）在 Task 4 的 E2E 里用 `getComputedTextLength()` 量。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/constrained-decoding.test.tsx`，看到失败后恢复（先 `cp src/lib/constrained-decoding.ts .superpowers/sdd/8c-logs/constrained-decoding.ts.bak`、`cp src/components/viz/ConstrainedStepper.tsx .superpowers/sdd/8c-logs/ConstrainedStepper.tsx.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. 结束符在每个状态都合法：`if (s === CD_ACCEPT) m.set(t, s);` 改成 `m.set(t, s);`：`7 failed`。
2. 只看 token 的第一个字符：`const n = cdWalk(s, text);` 改成 `const n = cdNext(s, text[0]);`：`9 failed`。
3. 有分叉也接着拼：`if (outs.length !== 1) break;` 改成 `if (outs.length === 0) break;`：`7 failed`。
4. 重新分词取最短的 token：`v.length > (CD_VOCAB[best] as string).length` 改成 `v.length < (CD_VOCAB[best] as string).length`：`3 failed`。
5. mask 以后不重新归一化：`return softmax(logits.map((z, t) => (legal.has(t) ? z : -Infinity)));` 改成 `const p = softmax([...logits]); return p.map((x, t) => (legal.has(t) ? x : 0));`：`4 failed`。
6. 条件化时漏乘模型给「}」的概率：`const joint = [CD_P5[6] * CD_CLOSE[6], CD_P5[7] * CD_CLOSE[7]];` 改成 `const joint = [CD_P5[6], CD_P5[7]];`：`2 failed`。
7. 状态 6 不能再读数字：`if (state === 6) return DIGITS.includes(ch) ? 6 : ch === '}' ? 7 : null;` 改成 `if (state === 6) return ch === '}' ? 7 : null;`：`11 failed`。
8. （组件）合法的框总按状态 0 画：`const legal = index[f.state];` 改成 `const legal = index[0];`：`1 failed`。
9. （组件）jump-forward 的横条也挂 `walk`：`data-hl={sp.kind === 'jump' ? 'jump' : 'walk'}` 改成 `data-hl="walk"`：`1 failed`。

第 1 到 5 条在 Task 4 的 Python 一侧有对应的错误，那边的测试也抓得住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 1 加的 `SamplingExplorer` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `ConstrainedStepper`（constrained-decoding，`client:visible`）：Stepper，玩具语法是「{"n":」后接一个或多个数字再接「}」，写成按字符走的确定有限自动机（状态 0 到 7，7 是接受状态），词表 10 个 token（`{`、`{"`、`n`、`"`、`":`、`:`、`1`、`17`、`}` 和结束符，示意）。① 下面是解码前建好的全部 8 个状态的索引，状态 0 下合法的只有 `{` 和 `{"`，另外 8 个被 mask；② 模型（logits 是编的）最想写 `"`，mask 以后 `{"` 0.731、`{` 0.269；③ 逐个解码写出 `{"`、`n`、`":`，调 3 次模型，`{"` 跨过状态 0 到 2；④ jump-forward 把唯一的写法 `{"n":` 直接拼上，不调用模型，按词表重新分词还是 `{"`、`n`、`":`（索引里状态 0 下 `{` 和 `{"` 都合法，字符唯一不等于切法唯一）；⑤ 状态 5 逐步 mask 给 `{"n":1}` 0.75、`{"n":17}` 0.25，按「输出合乎语法」条件化应该是 0.625 和 0.375。当前状态主色实心，合法的 token 是主色实线框、被 mask 的是虚线框，灰色的柱不加约束、主色的柱 mask 以后。数据和几何在 `src/lib/constrained-decoding.ts`，和 `solutions/inference/constrained_decoding.py` 是同一套算法。联动 key：`index`（合法的框和索引的格子）、`eos`（接受状态和结束符那一格）、`mask`（主色的柱和 mask 以后的读数）、`walk`（逐个解码的横条和第 ③ 步的读数）、`jump`（jump-forward 的横条和第 ④ 步的读数）。读数是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `cdx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  93 passed (93)`、`Tests  720 passed (720)`；pytest `497 passed`；`70 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`929 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/constrained-decoding.ts src/components/viz/ConstrainedStepper.tsx tests/unit/constrained-decoding.test.tsx src/styles/viz.css README.md
git commit -m "feat: ConstrainedStepper for constrained-decoding (a toy grammar for an object with one number field as a character automaton of eight states and a ten-token vocabulary: the legal tokens of the start state, the mask on the logits and renormalisation, tokens that cross several states and the whole token index, jump-forward over the only path with retokenisation, and masking step by step against conditioning on a grammatical output)"
```

---

### Task 4: constrained-decoding 知识点（自动机、索引、mask 和 jump-forward 的纯 Python 解法 + 页面 + E2E），inference 模块的第九页；登记 `JSON`；和 sampling-strategies 互相指

**推荐模型：** standard（内容照抄；本计划 Task 2 的页只加一句和 `related`）

**Files:**
- Create: `solutions/inference/constrained_decoding.py`、`solutions/inference/test_constrained_decoding.py`、`tests/e2e/constrained-decoding.spec.ts`、`src/content/topics/inference/constrained-decoding.mdx`
- Modify: `src/data/glossary.ts`（`JSON`）、`src/content/topics/inference/sampling-strategies.mdx`（一句和 `related`，Task 2 的页）、`tests/e2e/sampling-strategies.spec.ts`（Task 2 的 spec：指过来的页多了一个）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 3 的 `ConstrainedStepper`（`client:visible`）和它的联动 key `index`、`eos`、`mask`、`walk`、`jump`，玩具语法、10 个 token 的词表、`CD_LOGITS0` 和第 ⑤ 步的概率；`AnnotatedCode`、`Callout`。
- Produces：
  - `step(state, ch)`、`walk(state, text)`（走不通返回 `None`）、`build_token_index(vocab, eos)`（每个状态一个 `dict`：合法的 token 下标 → 读完走到的状态）、`masked_probs(logits, legal)`、`forced_text(state)`（`(text, 走到的状态)`）、`retokenize(state, text, vocab, index)`（`(tokens, 走到的状态)`，没有合法的 token 时抛 `ValueError`）、`constrained_greedy(next_logits, vocab, eos, max_tokens=32, jump_forward=False)`（`(tokens, 调用模型的次数)`，到了 `max_tokens` 还没选到结束符抛 `RuntimeError`）；常量 `ACCEPT`（7）、`N_STATES`（8）。纯 Python，只用 `math`。
  - 页面 `inference/constrained-decoding`（标题「Constrained decoding 与结构化输出」），题目 id：`constrained-mask`（概念）、`constrained-cfg`（概念）、`constrained-compare`（对比）、`constrained-quality`（开放）、`constrained-code`（手撕）。`related: [sampling-strategies]`。
  - `@hl` 行：`walk`（`walk` 里读一个字符的一行）、`index`（`build_token_index` 里记下合法 token 的一行）、`eos`（记下结束符的一行）、`mask`（`masked_probs` 里只对合法 token 取 `exp` 的一行）、`jump`（`forced_text` 里拼上一个字符的一行）。
  - 缩写 `JSON`（`topic: 'constrained-decoding'`）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/inference/test_constrained_decoding.py`：

```python
import math
import random

import pytest

from constrained_decoding import (ACCEPT, build_token_index, constrained_greedy, forced_text, masked_probs,
                                  retokenize, step, walk)

# constrained-decoding 页的图：10 个 token，最后一个是结束符
VOCAB = ["{", '{"', "n", '"', '":', ":", "1", "17", "}", None]
EOS = 9
LOGITS0 = [1, 2, -1, 2.5, 0, -1.5, 0.5, -0.5, -1, -2]
# 不经过自动机：列出语言里数字最多 3 位的全部串（任何一个 token 最多再读 2 个数字，3 位够用）
D = "0123456789"
LANGUAGE = ['{"n":' + d + "}" for d in [*D, *(a + b for a in D for b in D), *(a + b + c for a in D for b in D for c in D)]]
REACH = ["", "{", '{"', '{"n', '{"n"', '{"n":', '{"n":1', '{"n":1}']  # 第 s 个走到状态 s


def text_of(tokens):
    return "".join(VOCAB[t] for t in tokens)


def log(ps):
    return [math.log(p) if p > 0 else -math.inf for p in ps]


def random_model(seed):
    """玩具模型：logits 只取决于已经写出的文字，不管它是怎么切成 token 的"""
    def next_logits(tokens):
        rng = random.Random(f"{seed}:{text_of(tokens)}")
        return [rng.gauss(0, 2) for _ in VOCAB]
    return next_logits


def figure_model(tokens):
    """图的第 ② 到 ④ 步：开头用 LOGITS0，之后偏爱长的 token，写了数字以后想收尾"""
    text = text_of(tokens)
    if text == "":
        return LOGITS0
    if text[-1] in D:
        return [0] * 8 + [1, 1]
    return [len(v) if v else 0 for v in VOCAB]


def test_the_automaton_accepts_exactly_the_grammar():
    assert len(LANGUAGE) == 1110 and all(walk(0, w) == ACCEPT for w in LANGUAGE)
    for w in ['{"n":}', '{"n"1}', '{"m":1}', '{"n":1}}', '{"n":a}', ""]:
        assert walk(0, w) != ACCEPT, w
    assert walk(0, '{"n":') == 5 and walk(3, '":') == 5 and walk(1, '":') is None
    assert step(6, "}") == ACCEPT and step(ACCEPT, "}") is None


def test_the_index_matches_a_brute_force_check_on_prefixes_of_the_language():
    index = build_token_index(VOCAB, EOS)
    for s, pre in enumerate(REACH):
        assert walk(0, pre) == s
        for t, tok in enumerate(VOCAB):
            ok = pre in LANGUAGE if tok is None else any(w.startswith(pre + tok) for w in LANGUAGE)
            assert (t in index[s]) == ok, (s, tok)


def test_multi_character_tokens_cross_states_and_the_end_token_is_legal_only_in_the_accepting_state():
    index = build_token_index(VOCAB, EOS)
    assert index[0] == {0: 1, 1: 2} and index[3] == {3: 4, 4: 5} and index[6] == {6: 6, 7: 6, 8: 7}
    assert [s for s in range(8) if EOS in index[s]] == [ACCEPT] and index[ACCEPT] == {EOS: ACCEPT}


def test_forced_text_and_retokenization():
    assert forced_text(0) == ('{"n":', 5) and forced_text(1) == ('"n":', 5)
    assert forced_text(5) == ("", 5) and forced_text(6) == ("", 6) and forced_text(ACCEPT) == ("", ACCEPT)
    index = build_token_index(VOCAB, EOS)
    assert retokenize(0, '{"n":', VOCAB, index) == ([1, 2, 4], 5)
    assert retokenize(5, "17}", VOCAB, index) == ([7, 8], ACCEPT)
    with pytest.raises(ValueError):
        retokenize(0, "n", VOCAB, index)


def test_the_mask_renormalises_the_legal_tokens_in_their_old_ratio():
    index = build_token_index(VOCAB, EOS)
    p = masked_probs(LOGITS0, index[0])
    assert p[1] == pytest.approx(0.731059, abs=1e-6) and p[0] == pytest.approx(0.268941, abs=1e-6)
    assert [t for t, x in enumerate(p) if x > 0] == [0, 1]
    assert max(range(10), key=LOGITS0.__getitem__) == 3  # 不加约束取最大，是不合法的 "


def test_masking_step_by_step_is_not_conditioning_on_a_grammatical_output():
    # 图的第 ⑤ 步：状态 5 模型给 " 0.6、1 0.3、17 0.1；写了 1 以后 } 0.5，写了 17 以后 0.9，其余的给了不合法的 token
    index = build_token_index(VOCAB, EOS)
    p5 = [0, 0, 0, 0.6, 0, 0, 0.3, 0.1, 0, 0]
    close = {6: 0.5, 7: 0.9}
    first = masked_probs(log(p5), index[5])
    masked = {t: first[t] * masked_probs(log([0] * 8 + [close[t], 1 - close[t]]), index[6])[8] for t in (6, 7)}
    joint = {t: p5[t] * close[t] for t in (6, 7)}
    assert masked[6] == pytest.approx(0.75) and masked[7] == pytest.approx(0.25)
    assert joint[6] / sum(joint.values()) == pytest.approx(0.625) and joint[7] / sum(joint.values()) == pytest.approx(0.375)


def test_the_figure_three_calls_by_hand_and_none_for_the_forced_part_with_jump_forward():
    plain, n_plain = constrained_greedy(figure_model, VOCAB, EOS)
    jumped, n_jump = constrained_greedy(figure_model, VOCAB, EOS, jump_forward=True)
    assert plain == jumped == [1, 2, 4, 7, 8] and text_of(plain) == '{"n":17}'
    assert (n_plain, n_jump) == (6, 3)


def test_the_output_is_always_grammatical_with_random_logits():
    for seed in range(200):
        tokens, calls = constrained_greedy(random_model(seed), VOCAB, EOS)
        assert walk(0, text_of(tokens)) == ACCEPT and calls == len(tokens) + 1, seed


def test_jump_forward_writes_the_same_text_with_fewer_model_calls():
    for seed in range(200):
        model = random_model(seed)
        plain, n_plain = constrained_greedy(model, VOCAB, EOS)
        jumped, n_jump = constrained_greedy(model, VOCAB, EOS, jump_forward=True)
        head = next(i for i in range(1, len(plain) + 1) if walk(0, text_of(plain[:i])) == 5)
        assert text_of(jumped) == text_of(plain) and jumped[:3] == [1, 2, 4], seed
        assert n_jump == n_plain - head, seed


def test_a_model_that_never_closes_runs_into_max_tokens():
    def loves_digits(tokens):
        return [0, 0, 0, 0, 0, 0, 5, 0, 0, 0]
    with pytest.raises(RuntimeError):
        constrained_greedy(loves_digits, VOCAB, EOS, max_tokens=12)
```

词表、`LOGITS0` 和第 ⑤ 步的概率和 Task 3 的 `CD_VOCAB`、`CD_LOGITS0`、`CD_P5`、`CD_CLOSE` 一样。索引的测试和 Task 3 的单元测试一样不经过自动机，直接列出语言里的 1110 个串。`random_model` 的 logits 只取决于已经写出的文字（`random.Random` 用字符串作种子，每次运行都一样），所以逐个解码和 jump-forward 在强制的那段之后看到同样的文字、做同样的选择；真实的模型看的是 token，换一种切法，后面的分布也可能变（见 `constrained-compare` 的答案）。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/inference/test_constrained_decoding.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'constrained_decoding'`。

- [ ] **Step 3: 实现**

新建 `solutions/inference/constrained_decoding.py`：

```python
"""Constrained decoding：按字符走的自动机、每个状态的合法 token 索引、mask 以后的 greedy 解码和 jump-forward。纯 Python。
玩具语法是 {"n": 后接一个或多个数字再接 }；词表里有跨好几个字符的 token，结束符记成 None。
和 constrained-decoding 页的图是同一套算法。"""
import math


# @region:main
DIGITS = "0123456789"
FIXED = {0: "{", 1: '"', 2: "n", 3: '"', 4: ":"}  # 状态 0 到 4 各只认一个字符
ACCEPT, N_STATES = 7, 8
ALPHABET = '{"n:}' + DIGITS


def step(state, ch):
    # @step:1 自动机读一个字符：状态 0 到 7，7 是接受状态；走不通返回 None
    if state in FIXED:
        return state + 1 if ch == FIXED[state] else None
    if state == 5:
        return 6 if ch in DIGITS else None
    if state == 6:
        return 6 if ch in DIGITS else (ACCEPT if ch == "}" else None)
    return None


def walk(state, text):
    # @step:2 一个 token 可能跨好几个字符、好几个状态：从 state 起把字符逐个读完
    for ch in text:
        state = step(state, ch)  # @hl:walk
        if state is None:
            return None
    return state


def build_token_index(vocab, eos):
    # @step:3 解码前算好每个状态下合法的 token 和读完走到的状态（Outlines 的索引），解码时每一步只查表
    index = []
    for s in range(N_STATES):
        legal = {}
        for t, text in enumerate(vocab):
            if t == eos:
                if s == ACCEPT:
                    legal[t] = ACCEPT  # @hl:eos
                continue
            # ⚠️ 要把整个 token 读完，不能只看第一个字符：「":」在状态 1 读得进「"」，读到「:」就走不通了
            nxt = walk(s, text)
            if nxt is not None:
                legal[t] = nxt  # @hl:index
        index.append(legal)
    return index


def masked_probs(logits, legal):
    # @step:4 mask：不合法的 logit 记成负无穷再 softmax，合法的 token 按原来的比例重新归一化
    m = max(logits[t] for t in legal)
    w = [math.exp(z - m) if t in legal else 0.0 for t, z in enumerate(logits)]  # @hl:mask
    total = sum(w)
    return [x / total for x in w]


def forced_text(state):
    # @step:5 jump-forward：从 state 起每一步只有一个字符可写的那一段，不用问模型；到接受状态或有分叉的状态停下
    text = ""
    while state != ACCEPT:
        outs = [ch for ch in ALPHABET if step(state, ch) is not None]
        if len(outs) != 1:
            break
        text += outs[0]  # @hl:jump
        state = step(state, outs[0])
    return text, state


def retokenize(state, text, vocab, index):
    # 💡 拼上的字符要按词表重新分词（这里每次取最长的合法 token），不要一个字符一个 token：那种切法模型训练时很少见到
    tokens = []
    while text:
        fits = [t for t in index[state] if vocab[t] and text.startswith(vocab[t])]
        if not fits:
            raise ValueError(f"no legal token starts {text!r} at state {state}")
        t = max(fits, key=lambda t: len(vocab[t]))
        tokens.append(t)
        state = index[state][t]
        text = text[len(vocab[t]):]
    return tokens, state


def constrained_greedy(next_logits, vocab, eos, max_tokens=32, jump_forward=False):
    # @step:6 逐步 mask 的 greedy：next_logits(tokens) 是模型；选到结束符就停，返回写出的 token 和调用模型的次数
    index = build_token_index(vocab, eos)
    state, tokens, calls = 0, [], 0
    while len(tokens) < max_tokens:
        text = forced_text(state)[0] if jump_forward else ""
        if text:
            new, state = retokenize(state, text, vocab, index)
            tokens += new
            continue
        probs = masked_probs(next_logits(tokens), index[state])
        calls += 1
        t = max(range(len(probs)), key=probs.__getitem__)
        if t == eos:
            return tokens, calls
        tokens.append(t)
        state = index[state][t]
    raise RuntimeError("no end token within max_tokens")
# @endregion
```

和 Task 3 的 `src/lib/constrained-decoding.ts` 一一对应：`step` 是 `cdNext`，`build_token_index` 是 `cdIndex`，`forced_text` 是 `cdForced`，`retokenize` 是 `cdTokenize`，`masked_probs` 是 `cdMasked`（纯 Python 里不用 `-inf` 再 softmax，直接只对合法的 token 取 `exp`，结果一样）。`constrained_greedy` 并列时取下标小的。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/inference/test_constrained_decoding.py`
Expected：`10 passed`。

Run: `npm run test:py`
Expected：`507 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/inference/constrained_decoding.py .superpowers/sdd/8c-logs/constrained_decoding.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/inference/test_constrained_decoding.py -o addopts=`，看完 `cp .superpowers/sdd/8c-logs/constrained_decoding.py.bak solutions/inference/constrained_decoding.py` 改回去：
1. 结束符在每个状态都合法：把 `                if s == ACCEPT:` 改成 `                if s >= 0:`。Expected：`6 failed, 4 passed`。
2. 只看 token 的第一个字符：把 `nxt = walk(s, text)` 改成 `nxt = step(s, text[0])`。Expected：`6 failed, 4 passed`（就是 ⚠️ 注释说的那个错误）。
3. 有分叉也接着拼：把 `        if len(outs) != 1:` 改成 `        if not outs:`。Expected：`3 failed, 7 passed`。
4. 重新分词取最短的 token：把 `t = max(fits, key=lambda t: len(vocab[t]))` 改成 `t = min(fits, key=lambda t: len(vocab[t]))`。Expected：`3 failed, 7 passed`。
5. mask 以后不重新归一化（除以整个词表的和）：把 `    total = sum(w)` 改成 `    total = sum(math.exp(z - m) for z in logits)`。Expected：`2 failed, 8 passed`（`test_the_mask_renormalises_the_legal_tokens_in_their_old_ratio`、`test_masking_step_by_step_is_not_conditioning_on_a_grammatical_output`）。
6. 状态 6 不能再读数字：把 `        return 6 if ch in DIGITS else (ACCEPT if ch == "}" else None)` 改成 `        return ACCEPT if ch == "}" else None`。Expected：`8 failed, 2 passed`。
7. 不数模型的调用：把 `        calls += 1` 改成 `        calls += 0`。Expected：`3 failed, 7 passed`。
8. 撞到长度上限时返回一段前缀：把 `    raise RuntimeError("no end token within max_tokens")` 改成 `    return tokens, calls`。Expected：`1 failed, 9 passed`（`test_a_model_that_never_closes_runs_into_max_tokens`）。

第 1 到 5 条和 Task 3 的 TS 一侧第 1、2、3、4、5 条是同一个错误，两边都抓得住。

恢复后 `cmp .superpowers/sdd/8c-logs/constrained_decoding.py.bak solutions/inference/constrained_decoding.py` 没有输出，再跑一次，`10 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/constrained-decoding.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/constrained-decoding/';
const TITLE = 'Constrained decoding 与结构化输出';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const LINES = {
  walk: 'state = step(state, ch)',
  index: 'legal[t] = nxt',
  eos: 'legal[t] = ACCEPT',
  mask: 'w = [math.exp(z - m) if t in legal else 0.0 for t, z in enumerate(logits)]',
  jump: 'text += outs[0]',
} as const;

/** 按按钮：触屏上点按（照 flash-attention.spec.ts：click 会把鼠标移过去，可能正好停在带 data-hl 的元素上） */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 5`);
  return fig;
}

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

/**
 * D43：按实际渲染的字宽量（viewBox 宽 320）。框里的 token 每边至少留 1.5（框宽 28），索引的格子按 30 的间距；
 * 横条里的字不超过横条宽减 3；边上的字不超过两个圆之间的 23；状态的数字在直径 16 的圆里；行号在 x = 14 右对齐。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    const spanRoom = (t: Element) => (t.parentElement!.querySelector('rect') as SVGRectElement).width.baseVal.value - 3;
    return [
      ...all('.cdx__chip text', () => 28 - 3),
      ...all('.cdx__cell', () => 30 - 3),
      ...all('.cdx__span text', spanRoom),
      ...all('.cdx__elabel', () => 39 - 16),
      ...all('.cdx__state text', () => 16 - 2),
      ...all('.cdx__rowlabel', () => 14 - 1),
    ];
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) expect(x.len, `"${x.label}" fits`).toBeLessThanOrEqual(x.room);
}

test('the stepper walks the toy grammar: the legal tokens, the mask, three calls by hand, none with jump-forward, and the distortion', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 5');
  await expect(fig.locator('.cdx__state--on')).toHaveAttribute('data-s', '0');
  await expect(fig.locator('.cdx__chip--ok text')).toHaveText(['{', '{"']);
  await expect(fig.locator('.cdx__chip--no')).toHaveCount(8);
  await readouts(fig, { legal: '{、{"', masked: '8' });

  await next.click();
  await expect(fig.locator('.cdx__free rect')).toHaveCount(10);
  await expect(fig.locator('.cdx__masked rect')).toHaveCount(2);
  await readouts(fig, { free: '"', pick: '{"', 'p-pick': '0.731', 'p-other': '0.269' });

  await next.click();
  await expect(fig.locator('.cdx__span--tok text')).toHaveText(['{"', 'n', '":']);
  await expect(fig.locator('.cdx__state--on')).toHaveAttribute('data-s', '5');
  await expect(fig.locator('.cdx__cell')).toHaveCount(13);
  await readouts(fig, { decoded: '{" n ":', calls: '3', state: '5' });

  await next.click();
  await expect(fig.locator('.cdx__span--jump text')).toHaveText('{"n":');
  await expect(fig.locator('.cdx__span--tok')).toHaveCount(0);
  await readouts(fig, { forced: '{"n":', calls: '0', retok: '{" n ":' });
  await expect(fig.locator('.cdx__row[data-hl="jump"]')).toHaveText('只有一条路的一段 {"n": 直接拼上，调了 0 次模型（逐个解码要 3 次）');

  await next.click();
  await expect(fig.locator('.cdx__masked rect')).toHaveCount(2);
  await expect(fig.locator('.cdx__chip--ok text')).toHaveText(['1', '17']);
  await readouts(fig, { m1: '0.750', m17: '0.250', c1: '0.625', c17: '0.375' });
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [step, key, n] of [
    // 状态 0 下合法的 2 个框 + 索引里 12 个格子 + 读数那一行 + 代码一行
    [0, 'index', 16],
    // 主色的柱（一组）+ mask 以后那一行 + 代码一行
    [1, 'mask', 3],
    // 3 个横条 + 读数那一行 + 代码一行
    [2, 'walk', 5],
    // 状态 5 下合法的 2 个框 + 索引里 12 个格子 + 代码一行
    [2, 'index', 15],
    // 接受状态 + 结束符那一格 + 代码一行
    [2, 'eos', 3],
    // jump-forward 的横条 + 读数那一行 + 代码一行
    [3, 'jump', 3],
    [4, 'mask', 3],
  ] as const) {
    await page.goto(URL);
    await stepTo(page, step, mobile);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), `${step} ${key}`).toHaveCount(n);
  }
});

test('pointing at a legal token, a span, a bar or the end-token cell lights the same key and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [step, target, key, n] of [
    [0, '.cdx__chip--ok rect', 'index', 16],
    [1, '.cdx__masked rect', 'mask', 3],
    [2, '.cdx__span--tok rect', 'walk', 5],
    [2, '.cdx__cell[data-hl="eos"]', 'eos', 3],
    [3, '.cdx__span--jump rect', 'jump', 3],
  ] as const) {
    await page.goto(URL);
    const fig = await stepTo(page, step, mobile);
    await point(fig.locator(target).first(), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
  await page.goto(URL);
  const fig = await stepTo(page, 0, mobile);
  await point(fig.locator('.cdx__chip--ok rect').first(), mobile);
  await expect(fig.locator('.cdx__row[data-hl-on] [data-v="legal"]')).toHaveText('{、{"');
});

test('the code is the algorithm of the figure, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/constrained_decoding.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('DIGITS = "0123456789"');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的常量
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「采样策略：temperature、top-k、top-p 与 min-p」那一页');
});

test('the current state and the legal tokens keep the accent colour and the jump-forward span the warning colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  let fig = await stepTo(page, 1);
  expect(await style(fig.locator('.cdx__state--on circle'), 'fill')).toBe(accent);
  expect(await style(fig.locator('.cdx__state--on text'), 'fill')).toBe(await tokenColor(page, '--on-accent'));
  expect(await style(fig.locator('.cdx__chip--ok rect').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.cdx__masked rect').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('[data-v="p-pick"]'), 'color')).toBe(accent);
  expect(await style(fig.locator('.cdx__chip--no text').first(), 'fill')).toBe(await tokenColor(page, '--text-2'));
  await page.goto(URL);
  fig = await stepTo(page, 3);
  expect(await style(fig.locator('.cdx__span--jump rect'), 'stroke')).toBe(await tokenColor(page, '--warn-text'));
});

test('the figure fits, and every label fits its box, its span or its cell at every step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await expectFiguresFit(page);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 5; i++) {
    await expect(fig.locator('.viz-stepper__count')).toHaveText(`${i + 1} / 5`);
    await expectLabelsFit(fig);
    if (i < 4) await press(next, mobile);
  }
  await expectFiguresFit(page);
});

test('the glossary sends JSON here; sampling-strategies points here and back', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-json')).toHaveCount(1);
  await expect(page.locator('#gl-json .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['inference/sampling-strategies'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/constrained-decoding/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
});

test('the inference module lists constrained-decoding ninth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 9)).toEqual(['prefill-decode', 'flash-attention', 'paged-attention', 'continuous-batching', 'prefix-caching', 'kv-tiered-cache', 'pd-disaggregation', 'sampling-strategies', 'constrained-decoding']);
  await expect(page.locator('article[data-topic="constrained-decoding"]')).toContainText('5 道面试题 · 含手撕');
});
```

主色的柱是一组 `g.cdx__masked[data-hl="mask"]`，高亮时算 1 个。指向框和横条时对准里面的 `rect`（框和横条里的字不接指针）。每一组都重新打开页面再走到那一步，手机上不会因为连点同一个 key 取消高亮。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/constrained-decoding.spec.ts`
Expected：`70 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/inference/constrained-decoding.mdx`：

```mdx
---
title: Constrained decoding 与结构化输出
module: inference
order: 9
summary: '要模型的输出合乎 JSON Schema 或某个正则，只靠提示不保险。constrained decoding 在每一步把不合语法的 token 的 logit 记成负无穷再选：语法写成按字符走的自动机，解码前对每个状态算好哪些 token 读得进去，解码时只查表；只有一种写法的一段可以不问模型、直接拼上（jump-forward）。写完的输出一定合乎语法，但每一步各自重新归一化，得到的分布不等于把模型的分布限制到合乎语法的输出上'
keyPoints:
  - 'mask：不合法的 token 的 logit 记成 $-\infty$ 再 softmax，合法的按原来的比例重新归一化。合法是指从当前状态起，这个 token 的字符一个一个都读得进去；一个 token 常跨好几个字符、好几个状态（如 `{"`），所以要读完整个 token，不能只看第一个字符；结束符只在接受状态合法'
  - 'Outlines（2307.09702）解码前从自动机的每个状态起把词表走一遍，建出「状态 → 合法的 token」的索引，解码时按当前状态查表，论文说用哈希表平均 $O(1)$；不建索引，每一步都要扫一遍词表，代价是 $O(N)$（$N$ 是词表大小）'
  - '正则写不出任意深的嵌套，JSON 和代码要用上下文无关文法，状态里带一个栈（下推自动机）。XGrammar（2411.15100）把只看栈顶就能定的 token 解码前算好，只把要看整个栈的留到解码时检查：`Llama-3.1` 的词表、JSON 的文法下，后一类是约 12.8 万个里的 1134 个，不到 1%'
  - 'jump-forward（SGLang，2312.07104 v2 附录 B）：自动机里只有一条路的一段直接拼上，不调用模型，再把文字重新分词。逐个解码可能选别的切法，所以两者写出的 token 不一定一样；SGLang 自己也说压缩的自动机会扭曲概率'
  - '逐步 mask 不等于按「输出合乎语法」条件化：每一步只看眼前哪些 token 合法，不看写下去模型还愿不愿意按语法写完。Grammar-Aligned Decoding（2405.21047）的例子里，要求写一个以 1 结尾的二进制串，不加约束的模型约 90% 做到，加了语法约束只剩 30%'
stats:
  - { value: "1134 / 约 12.8 万", label: "XGrammar：Llama-3.1 的词表、JSON 的文法下，要看整个栈才能定合不合法的 token 数；再做上下文扩展剩 120 个" }
  - { value: "1.6 倍", label: "SGLang v2：在它的 JSON 解码测试上，压缩的自动机加 jump-forward 让吞吐变成不压缩时的 1.6 倍（论文没写这一组的模型和 GPU）" }
  - { value: "30% / 约 90%", label: "Grammar-Aligned Decoding 的例子：要求写一个以 1 结尾的二进制串，加语法约束的解码和不加约束的 Mixtral-8x7B-Instruct 以 1 结尾的比例" }
questions:
  - id: constrained-mask
    type: 概念
    q: 要模型的输出一定合乎一个 JSON Schema 或正则，constrained decoding 每一步做什么？哪些 token 算合法？为什么要在解码前建索引？写完的输出一定合乎语法吗？
    a: |
      **每一步。** 模型照常算出整个词表的 logits；这一步不合法的 token 的 logit 记成 $-\infty$，再 softmax，合法的 token 按原来的比例重新归一化，然后照常 greedy 或采样（温度和截断见「采样策略：temperature、top-k、top-p 与 min-p」那一页）。XGrammar（2411.15100 v3 §2.1）就是这样描述的。

      **哪些 token 合法。** 语法先写成按字符走的自动机：嵌套深度固定的 JSON Schema 可以展开成正则，正则可以变成确定有限自动机，每个状态读一个字符走到下一个状态。解码时记住当前状态；一个 token 合法，是指从当前状态起把它的字符一个一个读进去都走得通。词表里的 token 常跨好几个字符，也就跨好几个状态（本页图里的 `{"` 从状态 0 走到 2），所以要读完整个 token，不能只看第一个字符。结束符只在接受状态合法。

      **为什么建索引。** 每一步把十几万个 token 都走一遍太慢。Outlines（2307.09702 §3）在解码前从自动机的每个状态起把词表走一遍，建出「状态 → 合法的 token 和读完走到的状态」的索引，解码时只按当前状态查表；论文说用哈希表时这一步平均 $O(1)$，不建索引则每一步都是 $O(N)$（$N$ 是词表大小）。索引只和语法、词表有关，同一个 schema 的请求可以共用。

      **写完的输出一定合乎语法吗。** 还要几个条件。索引在 token 的层面要既不漏放也不多放：JSONSchemaBench（2501.10868 v3）用 JSON Schema 的官方测试集查出过各家引擎放得太宽或太严的例子。每个走得到的状态都要还能走到接受状态，否则 mask 会把所有 token 都去掉；结束符只能在接受状态合法；而且要在长度上限之前写完。自动机里有环（比如数字可以一直写下去），模型一直不选结束符，就会被长度上限截断，留下一段不合语法的前缀；本页的解法遇到这种情况抛错。
  - id: constrained-cfg
    type: 概念
    q: 正则够不够描述 JSON？换成上下文无关文法，每一步的 mask 难在哪？XGrammar 怎么把它做快？
    a: |
      **正则不够。** 有限自动机只有有限个状态，记不住任意深的嵌套：要知道写到了第几层、每层该用 `}` 还是 `]` 收尾，需要一个栈。JSON、代码这类可以任意嵌套的格式要用上下文无关文法，对应的自动机带一个栈，叫下推自动机。一个 JSON Schema 的嵌套深度固定时，可以展开成正则；schema 里有递归就不行。Outlines（2307.09702 §4）写了扩展到上下文无关文法的思路，没有给算法和测速。

      **难在哪。** 一个 token 合不合法取决于整个栈，栈的内容在解码前没法穷举，所以不能像正则那样把每个状态的合法 token 全部算好。一个 token 还可能跨过文法元素的边界，读到一半就要弹栈或压栈。

      **XGrammar（2411.15100 v3 §3）的做法。**

      - **分两类。** 读的时候不会回到上一层规则的 token，只看栈顶就能定，解码前按栈顶的节点算好、存成缓存；会回到上一层的，要看整个栈，留到解码时跑一遍下推自动机。在 `Llama-3.1` 的词表（约 12.8 万个 token）和 JSON 的文法上，后一类只有 1134 个，不到 1%；再预先算好每条规则结束以后可能接的字符串（上下文扩展），剩 120 个。
      - **栈的回退。** 几个可能的栈合成一棵树（持久化的栈），回退到之前的状态只要改指针。jump-forward 以后重新分词，就要回退几个 token。
      - **和 GPU 重叠。** mask 在 CPU 上算，只依赖已经写出的 token，可以和 GPU 上的前向同时做，采样前再同步。

      **速度。** 只比算 mask 的时间（`Llama-3.1-8B-Instruct` 的词表，`Ryzen 9 7950X` 加 `RTX 4090`，和 Outlines v1.0、llama.cpp b3998 等里最快的比）：JSON Schema 上每个 token 最多快 3 倍，上下文无关文法上快 100 倍以上，JSON 上 XGrammar 每个 token 不到 40 微秒。论文还说端到端最多快 80 倍（一张 H100，和 vLLM v0.6.3 加 Outlines、llama.cpp 比），但图里的数对不出是哪一组。在它接入的推理引擎上，开不开 XGrammar，`Llama-3.1 8B` 的 TPOT 是 6.2 和 6.3 毫秒（论文表 2，batch 1，JSON Schema）；这要求 CPU 算 mask 比 GPU 的一次前向快。
  - id: constrained-compare
    type: 对比
    q: 对照本页「图示」一节，逐个 token 解码、jump-forward 和逐步 mask 的分布各在哪一步？各调几次模型，得到什么 token、什么概率？jump-forward 什么时候和逐个解码一样？
    a: |
      数都是图里的玩具语法、10 个 token 的词表和编的概率算的（示意）。

      - **第 ③ 步，逐个 token 解码。** 从状态 0 写到状态 5，调 3 次模型，写出 `{"`、`n`、`":`，每次在当前状态的合法 token 里取 mask 以后最大的。`{"` 走过状态 0、1、2，`":` 走过 3、4、5。
      - **第 ④ 步，jump-forward。** 状态 0 到 5 每一步只有一条边，`{"n":` 是唯一的写法，直接拼上，不调用模型；拼上的 5 个字符按词表取最长的合法 token，重新分词得到的也是 `{"`、`n`、`":`。SGLang（2312.07104 v2 附录 B.2）把之前的文字连同拼上的一段用原来的分词器整个重新分词，因为直接切开可能改变意思。
      - **第 ⑤ 步，分布。** 状态 5 模型给 `"` 0.6、`1` 0.3、`17` 0.1。逐步 mask 给 `1` 0.75、`17` 0.25，之后 `}` 都是唯一合法的，两个完整的输出就是 0.75 和 0.25。按「输出合乎语法」条件化，还要乘上模型自己给 `}` 的 0.5 和 0.9：两个输出正比于 0.3 × 0.5 = 0.15 和 0.1 × 0.9 = 0.09，也就是 0.625 和 0.375。逐步 mask 高估了 `1`，它不看写了 `1` 以后模型有多愿意收尾。

      **jump-forward 什么时候和逐个解码一样。** 要求强制的这段字符只有一种合法的切法，而且没有合法的 token 跨过这段的头尾。按字节切的分词器里，每个字符本身也是 token，2 个字符以上的强制段几乎总有好几种切法：逐个解码可能选别的切法，jump-forward 只取分词器给的那一种，两者写出的 token 可以不同，概率也就不同。SGLang 的附录 B.3 自己也说压缩的自动机会扭曲概率。本页解法的测试里，玩具模型只看写出的文字、不看切法，所以两种解码写出同样的文字；真实的模型不是这样。

      **代价和好处。** SGLang v2 §6.3 说，在它的 JSON 解码测试上，压缩的自动机让吞吐变成不压缩时的 1.6 倍（论文没写这一组的模型和 GPU）；预处理好的自动机不给一批请求共用、每个请求重做一遍的话，吞吐要再除以 2.4。
  - id: constrained-quality
    type: 开放
    q: 结构化输出会不会让模型答得更差？「Let Me Speak Freely?」和 JSONSchemaBench 的结论为什么相反？线上怎么用？
    a: |
      **说会变差的（2408.02442 v3）。** 在 GSM8K、Last Letter 等推理任务上比三种格式要求：接口的 JSON mode（论文假设它的实现和 constrained decoding 类似，并没有控制解码器）、在提示里要求格式、先自由回答再转格式。要求越严，推理任务一般掉得越多。但掉得最多的那一组另有原因：`GPT-3.5 Turbo` 在 JSON mode 下 100% 把 answer 键写在 reason 键前面，等于不推理直接答。提示里放 schema 也会伤准确率，那是提示层面的事。分类任务上 JSON mode 有时反而更好，论文猜测是因为可选的答案被限制住了。v3 加的一组 `gpt-4o-mini` 真按 schema 约束输出时，和自由回答差得不多（GSM8K 91.71% 对 94.57%）。

      **说不变差、略好的（JSONSchemaBench，2501.10868 v3）。** 用 `Llama-3.1-8B-Instruct`，推理的字段写在答案前面，同样三个推理任务上各家 constrained decoding 都比不加约束高，最多高约 4 个百分点（GSM8K 从 80.1% 到 Guidance 的 83.8%）。速度上（一张 A100，batch 1），Guidance 跳过强制的 token，每个输出 token 的时间不到不加约束的一半，Outlines 和 llama.cpp 却差不多是两倍。Guidance 在它的三项比较里都排第一，论文有几位作者来自 Microsoft，基准也放在 guidance-ai 的仓库下，读的时候要知道。

      **怎么看。** 两篇的差别主要在怎么约束：键的顺序、schema 写得好不好、是不是真按 schema 约束。分布扭曲是另一个来源：逐步 mask 偏向每一步局部看起来行的路（见本页「推导」一节），Grammar-Aligned Decoding（2405.21047）的例子里以 1 结尾的只剩 30%。更早的 2305.13971 用宽度 2 的 beam search 做语法约束，在信息抽取和成分句法分析上，得分最高的输出总是空串，作者猜测是语法和模型的似然对不上。

      **线上怎么用。** 推理过程的字段放在答案前面，或者先自由写、最后再约束出结构；schema 里把每个字段写清楚；格式的正确率和内容的正确率分开评测。

      **追问：小模型加了约束，问题就没了吗？** 2026 年的 2609.23742（单作者，只看了摘要）在 0.6B 到 4B 的五个模型、14 个结构化输出任务上比较不加约束、Outlines 和 XGrammar：加约束以后合乎 schema 的比例从 78.6% 到 92.9% 变成 100%，但内容的正确率还有差距，而且随模型大小变。类型转换的错误约束都能救回来，多步的函数调用这类理解指令的错误救不回来。摘要说，合乎 schema 是内容正确的必要条件，不是充分条件。

      **追问：强制的那段能不能顺便给投机解码当草稿？** 2026 年的 Grammar-as-a-Drafter（2611.28349 v3，两位作者，只看了摘要）把文法里只有一条出边的 token 塞进投机解码的草稿，验证时不算它们的 logits、直接接受。摘要说在一个 JSON 的测试上，每次验证平均接受的 token 数从 1.30–2.06 升到 3.64–5.43，下游任务的准确率不变；v1、v2 的摘要也承认这样做会改变输出的分布，所以它不是无损的。
  - id: constrained-code
    type: 手撕
    q: 用纯 Python 实现玩具语法的 constrained decoding：按字符走的自动机、每个状态的合法 token 索引、mask 以后的 greedy，再加上 jump-forward。怎么测写出的输出一定合乎语法？
    a: |
      实现见本页「手撕」一节的 `constrained_decoding.py`，要点：

      - **自动机**：`step(state, ch)` 读一个字符，走不通返回 `None`；`walk` 把一个 token 的字符逐个读完。
      - **索引**：对每个状态、每个 token 调一次 `walk`，走得通就记下走到的状态；结束符只在接受状态合法。
      - **mask**：不合法的记成负无穷再 softmax；用纯 Python 写，就是只对合法的 token 取 `exp`，再除以它们的和。
      - **greedy**：每一步按当前状态查索引，取 mask 以后最大的，选到结束符就停；到了长度上限还没停就抛错，不返回不合语法的前缀。
      - **jump-forward**：从当前状态起每一步只有一个字符可写时，把这段直接拼上，按词表取最长的合法 token 重新分词，不调用模型。

      **测试要查的。** 不经过索引，直接列出语言里数字最多 3 位的全部 1110 个串，检查每个状态下放行的 token 正好是「前缀加上它还能写成某个串」的那些；随机 logits 下 200 次解码的输出都被自动机接受；jump-forward 写出同样的文字、调用模型的次数正好减去强制那段的 token 数；只想写数字的模型撞到长度上限时抛错；图里第 ② 步和第 ⑤ 步的概率。
related:
  - sampling-strategies
papers:
  - { title: "Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning", arxiv: "2305.13971", year: 2023 }
  - { title: "Efficient Guided Generation for Large Language Models", arxiv: "2307.09702", year: 2023 }
  - { title: "SGLang: Efficient Execution of Structured Language Model Programs", arxiv: "2312.07104", year: 2023 }
  - { title: "Grammar-Aligned Decoding", arxiv: "2405.21047", year: 2024 }
  - { title: "Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models", arxiv: "2408.02442", year: 2024 }
  - { title: "XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models", arxiv: "2411.15100", year: 2024 }
  - { title: "JSONSchemaBench: A Rigorous Benchmark of Structured Outputs for Language Models", arxiv: "2501.10868", year: 2025 }
  - { title: "Constrained Decoding Eliminates Structural Failures in Small LLMs but Reveals a Scale-Dependent Semantic Gap", arxiv: "2609.23742", year: 2026 }
  - { title: "Grammar-as-a-Drafter: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs", arxiv: "2611.28349", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import ConstrainedStepper from '@/components/viz/ConstrainedStepper';

## 直觉

让模型输出 JSON（JavaScript Object Notation，一种文本数据格式）、函数调用的参数或者别的固定格式，光在提示里说「请输出 JSON」并不保险：可能多一个逗号、漏一个引号，或者在 JSON 前面先寒暄一句。constrained decoding 直接管解码这一步。模型照常给出整个词表上的分布，凡是写下去就不可能合乎格式的 token，概率都清零，只在剩下的里面选。

格式先写成按字符走的自动机，解码时记住它走到了哪个状态。一个 token 合不合法，就看它的字符从这个状态起能不能一个一个读进去。为了不在每一步扫一遍十几万个 token，解码前就对每个状态把整个词表走一遍，建好索引。有的地方格式只允许一种写法（比如固定的键名），连模型都不用问，直接拼上。

<mark>每一步把不合语法的 token 的 logit 记成负无穷再重新归一化，写完的输出一定合乎语法，索引让每一步只查一次表。代价在分布上：每一步各自重新归一化，不等于把模型的分布限制到合乎语法的输出上。</mark>

## 图示

<ConstrainedStepper client:visible />

玩具语法是 `{"n":` 后接一个或多个数字再接 `}`，也就是只有一个数字字段的 JSON 对象；词表 10 个 token，模型的概率是编的。第 ① 步看解码前建好的索引和状态 0 下哪些 token 合法，第 ② 步看 mask 怎样改概率，第 ③ 步逐个 token 解码，看一个 token 怎样跨过好几个状态；第 ④ 步用 jump-forward 把唯一的写法直接拼上，第 ⑤ 步比较逐步 mask 和按「输出合乎语法」条件化得到的分布。电脑上把鼠标移到图里的框、横条或柱上（手机上点一下），「手撕」里对应的一行一起高亮。

## 推导

**自动机和索引。** 语法写成确定有限自动机：状态集合 $Q$，起始状态 $q_0$，接受状态的集合 $F$，转移 $\delta(q, c)$ 读一个字符 $c$。一个 token 是一串字符 $v = c_1 c_2 \cdots c_m$，从状态 $q$ 起把它读完：

$$
\delta^*(q, v) = \delta(\cdots \delta(\delta(q, c_1), c_2) \cdots, c_m)
$$

中途有一步没有定义，$v$ 在 $q$ 下就不合法。索引 $\sigma(q)$ 是状态 $q$ 下合法的 token 和读完走到的状态，也就是所有 $\delta^*(q, v)$ 有定义的 $(v, \delta^*(q, v))$；结束符只放进 $q \in F$ 的 $\sigma(q)$。建索引要对每个状态、每个 token 走一遍，按 Outlines 的算法 4 的循环，大约是状态数乘以词表大小再乘以 token 的平均长度。论文没写这个式子，只说索引在采样之外建好，运行时间可以不计。

**mask 和重新归一化。** 当前状态是 $q_t$，合法的 token 的集合是 $A_t$：

$$
\tilde p(v \mid x_{<t}) = \frac{p(v \mid x_{<t})\, \mathbb{1}[v \in A_t]}{\sum_{u \in A_t} p(u \mid x_{<t})}
$$

**逐步 mask 不等于条件化。** 想要的是把模型的分布限制到语法的语言 $L$ 上：$Q(x) = p(x)\, \mathbb{1}[x \in L] / p(L)$。把它拆成每一步的条件概率，要乘上「写了 $v$ 以后，模型接着写下去最终合乎语法的概率」$c(x_{<t} v)$，Grammar-Aligned Decoding（2405.21047）叫它 expected future grammaticality：

$$
Q(v \mid x_{<t}) \propto p(v \mid x_{<t})\, c(x_{<t} v)
$$

逐步 mask 相当于把所有 $c > 0$ 的都当成 1。只有在每一步、所有合法的 $v$ 的 $c$ 都相等时两者才一样，比如答案只是选一个 token、选完就结束的选择题。本页图的第 ⑤ 步里，写了 `1` 以后模型只有 0.5 的概率收尾，写了 `17` 以后有 0.9，mask 却把两者都当成 1，于是 `1` 的概率从 0.625 被抬到 0.75。Grammar-Aligned Decoding 给的 ASAp 把采过的样本里被 mask 掉的概率记下来，逐步修正 $c$ 的估计，论文证明的是采样次数趋于无穷时收敛，有限次时仍有偏差。

**jump-forward。** 从状态 $q$ 起如果每一步只有一个字符可读，这一段字符串是唯一的写法，可以直接拼上，不调用模型；SGLang（2312.07104 v2 附录 B）把这种只有一条出边的边连起来，叫压缩的自动机。拼上的是字符，模型要的是 token，所以要按词表重新分词，SGLang 把之前的文字连同拼上的一段一起重新分词。逐个解码可能选别的切法，也可能用一个 token 跨过这一段的边界，这两种情况下 jump-forward 写出的 token 和逐个解码不同。

<Callout type="warn">
正则写不出任意深的嵌套：JSON 和代码要用上下文无关文法，状态里带一个栈（下推自动机），一个 token 合不合法要看整个栈，没法在解码前全部算好。XGrammar（2411.15100 v3）把只看栈顶就能定的 token 解码前算好、按栈顶的节点缓存，只把要看整个栈的留到解码时检查；在 `Llama-3.1` 的词表和 JSON 的文法上，后一类不到 1%。它还把算 mask 放在 CPU 上，和 GPU 的前向同时做。
</Callout>

## 手撕

纯 Python：`step` 和 `walk` 按字符走自动机，`build_token_index` 在解码前建出每个状态的合法 token，`masked_probs` 做 mask 和重新归一化，`forced_text` 和 `retokenize` 做 jump-forward，`constrained_greedy` 把它们串起来。语法、词表和本页的图一样。测试检查索引和直接列举语言里的串得到的结果一致、随机 logits 下输出都合乎语法、jump-forward 写出同样的文字而调用模型的次数更少、撞到长度上限时抛错，以及图里的几个概率。

<AnnotatedCode src="inference/constrained_decoding.py" region="main" />
```

正文里的 `{"n":` 这类字符写在反引号里：MDX 正文里的花括号会被当成表达式（题目答案按 Markdown 渲染，不受影响，答案里也统一写成反引号）。页面里的数（Design decision 5、9）：图的读数、`constrained-compare` 里每一步的概率和调用次数都按公式精确算出（计划作者算的，不是论文的数）。论文的数见「核对过的数字」：Outlines 写 v4（「平均 $O(1)$」是 §3 的原话，论文没有说和词表大小无关，也没给建索引的复杂度）；XGrammar 写 v3（1134 个、120 个是 §3.1、§3.2 的 `Llama-3.1` 和 JSON 的文法；「最多快 3 倍」「100 倍以上」是 §4.1 只比算 mask 的时间，硬件是 `Ryzen 9 7950X` 加 `RTX 4090`；80 倍是 §1 的话，图里对不出；TPOT 6.2 和 6.3 毫秒是表 2）；SGLang 写 v2（v1 没有压缩的自动机，jump-forward 只在附录 B.2 出现，1.6 倍是 §6.3，论文没写这一组的模型和 GPU）；Grammar-Aligned Decoding 写 v4（30% 和约 90% 是例 2、例 3，收敛定理是渐近的）；JSONSchemaBench 写 v3 的标题和表 8、表 2；「Let Me Speak Freely?」写 v3（`gpt-4o-mini` 一组只在 v3 里）；2305.13971 是 v3 以后的标题，beam 宽度 2 在附录 F。2026 年 6 月以后的只有 2609.23742、2611.28349，只在 `constrained-quality` 以「**追问」开头的段落里（D36），而且只看了摘要。

本页的对比题 `constrained-compare` 比的是图里第 ③、④、⑤ 步，是 Stepper 页的对比题，交给用户在这一批里一起看（Design decision 1、E12）。

- [ ] **Step 9: 登记 `JSON`**

`src/data/glossary.ts`，`entries` 的最后（8b 加的 `PD` 后面）：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'JSON',
      full: 'JavaScript Object Notation',
      zh: 'JSON 数据格式',
      desc: '用花括号、方括号、键值对、字符串和数字写成的文本数据格式，结构化输出最常见的目标。JSON Schema 再规定有哪些键、每个值是什么类型；constrained decoding 按它在每一步把不合格式的 token 去掉。',
      topic: 'constrained-decoding',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

本页之前没有页面写 `JSON`（`grep -rlw JSON src/content` 只有本页）。

- [ ] **Step 10: sampling-strategies 的一句和 `related`，Task 2 的 spec**

`src/content/topics/inference/sampling-strategies.mdx`，「推导」一节「截断和重新归一化」那一段：

原文：

```markdown
截断留下一个集合 $V$，在 $V$ 里重新归一化：
```

改成：

```markdown
截断留下一个集合 $V$，在 $V$ 里重新归一化（constrained decoding 的 mask 也是这样，$V$ 换成这一步合乎语法的 token，见「Constrained decoding 与结构化输出」那一页）：
```

`src/content/topics/inference/sampling-strategies.mdx`，`related`：

原文：

```yaml
related:
  - self-consistency
```

改成：

```yaml
related:
  - self-consistency
  - constrained-decoding
```

`tests/e2e/sampling-strategies.spec.ts`，指过来的页：

原文：

```ts
test('self-consistency points here and back', async ({ page }) => {
  await page.goto(URL);
  const others = ['reasoning/self-consistency'];
```

改成：

```ts
test('self-consistency and constrained-decoding point here and back', async ({ page }) => {
  await page.goto(URL);
  const others = ['reasoning/self-consistency', 'inference/constrained-decoding'];
```

- [ ] **Step 11: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/constrained-decoding.spec.ts tests/e2e/sampling-strategies.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts`
Expected：`71 page(s) built`；`164 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: README**

`README.md`，联动 key 清单，在「mlp-backprop 的计算图节点」前面（Task 2 加的 sampling-strategies 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
constrained-decoding 的 `index`（当前状态下合法的 token 的框、第 ③ 步索引里的格子、第 ① 步的读数和 `build_token_index` 里记下合法 token 的一行）、`eos`（接受状态、索引里结束符那一格和记下结束符的一行）、`mask`（mask 以后的柱、第 ② 和第 ⑤ 步的读数和 `masked_probs` 里只对合法 token 取 exp 的一行）、`walk`（逐个解码的横条、第 ③ 步的读数和 `walk` 里读一个字符的一行）、`jump`（jump-forward 的横条、第 ④ 步的读数和 `forced_text` 里拼上一个字符的一行）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」，在 `coding/mlp_backprop.py` 前面（Task 2 加的 `inference/sampling_strategies.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`inference/constrained_decoding.py`（玩具语法的按字符走的自动机、每个状态的合法 token 索引、mask 以后重新归一化、jump-forward 和重新分词、逐步 mask 的 greedy 解码，纯 Python；测试检查索引和直接列举语言里的串一致、结束符只在接受状态合法、随机 logits 下输出都合乎语法、jump-forward 写出同样的文字而调用模型的次数正好减去强制那段的 token 数、撞到长度上限时抛错，以及 constrained-decoding 页的图里的概率）、`coding/mlp_backprop.py`（NumPy
```

`pytest.ini` 不用改：这个解法不 import 别的目录。

- [ ] **Step 13: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  93 passed (93)`、`Tests  720 passed (720)`（本任务不加单元测试）；pytest `507 passed`；`71 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`947 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 94、对比 57、计算 53、开放 60、手撕 46，共 310 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/inference solutions/inference`
Expected：没有输出。（`少.*倍` 会抓到同一行里先有「多少」「至少」后有「倍」的句子，改写时避开。）

Run: `grep -nwE "FA2|FA3|IO|GEMM|GEMV|COW|DRAM|SM|TBT|ITL|EP|PD|SSD|LRU|RDMA|AFD|DP|PP|FSM|DFA|PDA|CFG|EOS|GCD|MTP|TPU|API|BPE|XML" src/content/topics/inference/constrained-decoding.mdx | grep -v "{ title:"`
Expected：没有输出（自动机、文法和结束符写中文；`MTP` 到 Task 8 才登记）。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/inference/constrained-decoding.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`constrained-decoding.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 只有 `constrained-quality` 两段追问里的 2609.23742 和 2611.28349（人工看一遍）。

- [ ] **Step 14: 量表格、公式和代码块**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/constrained-decoding/; done
ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs inference/constrained-decoding/ inference/sampling-strategies/
```

Expected：1280 一行 `tables=[] displays=3 cut=0 minDisplaySlack=454`（sampling-strategies 还是 `minDisplaySlack=429`）；390 一行 `pageOverflow=0 scrollingDisplays=0`；`pre-scroll` 的两个 `[1280]` 行都是 `scrollingPre=[] scrollingAc=[]`。390 上两页的 AnnotatedCode 在自己的框里滚动，可以接受。演练时量到的三个公式的余量（1280 / 390）：读完一个 token 的 $\delta^*$ 454 / 44、mask 以后的分布 495 / 85、条件分布正比于 $p \cdot c$ 507 / 97；答案里没有 display 公式。数字差几个像素没关系，余量是负的才要改。代码最长的一行在 1280 上不能超出框：演练时 `retokenize` 里 `fits = …` 那一行原来写成 `is not None and …`、`RuntimeError` 的说明原来是一整句英文，1280 上横向滚动 76px，改短以后为 0。

- [ ] **Step 15: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/inference/constrained-decoding/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每一步都点一次「下一步」，再悬停或点一次：
- 第 ① 步：8 个圆排一行，0 是主色实心，7 有双圈；边上写着要读的字符，6 上面有一个写着「数字」的自环。下面 10 个框，`{` 和 `{"` 是主色的实线框，另外 8 个是虚线框，最后一个写「结束」。下半张图是 8 行的索引，行号在左边，格子在对应的 token 下面，最后一行只有结束符那一格。
- 第 ② 步：每个 token 一根灰色的柱，`"` 最高；`{"` 和 `{` 旁边各有一根主色的柱，`{"` 的更高。
- 第 ③ 步：圆 5 变成主色，下面三段主色描边的横条 `{"`、`n`、`":` 首尾相接、中间留一点空；`1`、`17` 两个框是实线，索引还在下面。
- 第 ④ 步：一整段警示色的横条 `{"n":` 从圆 0 到圆 5，索引还在下面；第 ⑤ 步：`"`、`1`、`17` 三根灰色的柱，`1`、`17` 旁边两根主色的柱。
- 鼠标移到第 ③ 步的一段横条上：三段横条、「已解码」那一行和「手撕」里 `state = step(state, ch)` 一行一起高亮；移到索引里结束符那一格：接受状态 7、这一格和 `legal[t] = ACCEPT` 一行。
- `constrained-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。正文里 JSON、CPU、GPU、TPOT 弹出说明，JSON 的弹出框里没有「→ 详解」。sampling-strategies 页「推导」一节多了一句指过来，`related` 里多了本页。
- 390 宽：图缩到屏宽，框里的字和索引的格子不挤；页面没有横向滚动，展开所有答案也没有。
- 暗色主题：当前状态的圆、合法的框、主色的柱、警示色的横条和读数里的数字都看得清。
- 模块页 `/inference/` 第九张卡片写「5 道面试题 · 含手撕」；首页「推理优化」写「9 个知识点 · 47 题」，「手撕代码」写「52 个知识点 · 51 题」。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 16: 提交**

```bash
git add solutions/inference/constrained_decoding.py solutions/inference/test_constrained_decoding.py tests/e2e/constrained-decoding.spec.ts src/content/topics/inference/constrained-decoding.mdx src/data/glossary.ts src/content/topics/inference/sampling-strategies.mdx tests/e2e/sampling-strategies.spec.ts README.md
git commit -m "feat: constrained-decoding topic, the ninth page of the inference module, with the mask and renormalisation, the token index over a character automaton, grammars that need a stack, jump-forward and retokenisation, the distortion of masking step by step and the evidence on output quality, and the automaton, index, masked greedy decoding and jump-forward in pure Python, tests and E2E; register JSON; link it from sampling-strategies"
```

---

### Task 5: speculative-decoding 的图（`SpecDecodeExplorer`）

**推荐模型：** standard（三个滑块和两条公式；τ、加速和最好的 γ 都精确算）

**Files:**
- Create: `src/lib/speculative-decoding.ts`、`src/components/viz/SpecDecodeExplorer.tsx`、`tests/unit/speculative-decoding.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `sdx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`（`params: { key, label, min, max, step?, initial, format }[]`，`children(values)`）、`Board`。页面里用 `<SpecDecodeExplorer client:visible />`（Task 6）。
- Produces：
  - `src/lib/speculative-decoding.ts`：滑块范围 `SD_A`（50 到 95，步长 5，初值 80，除以 100 是 α）、`SD_G`（1 到 8，初值 4）、`SD_C`（0 到 50，步长 5，初值 10，除以 100 是 c）；`sdTokens(alpha, gamma)`（τ = (1 − α^(γ+1)) / (1 − α)，α = 1 时是 γ + 1）、`sdCycle(gamma, c)`（γc + 1）、`sdSpeedup(alpha, gamma, c)`、`sdBest(alpha, c, max = 8)`（一样大取小的 γ）、`sdLengths(alpha, gamma)`（一轮写出 1 到 γ + 1 个 token 的概率）、`fmt2`；几何 `SD`（`W` 300、`H` 170）、`SD_Y_TICKS`、`sdX(gamma)`、`sdY(v)`。
  - `src/components/viz/SpecDecodeExplorer.tsx`：`SpecDecodePlot({ alpha, gamma, c })`（单元测试用）和默认导出 `SpecDecodeExplorer`。`div.sdx`，SVG 里柱 `g.sdx__tokens[data-hl="tokens"]` 下 8 个 `rect.sdx__bar[data-g]`（当前的 γ 加 `sdx__bar--on`）、折线 `g.sdx__speedup[data-hl="speedup"]`（透明的 `polyline.sdx__hit`、`polyline.sdx__line` 和 8 个 `circle.sdx__dot`）、圈 `circle.sdx__best[data-hl="best"]`；读数 `div.sdx__read` 里 4 行 `p.sdx__row`（`data-hl` 依次是 `accept`、`tokens`、`speedup`、`best`），`b[data-v]` 是 `alpha`、`gamma`、`tau`、`cost`、`speedup`、`best`、`best-s`；`p.sdx__note` 是图下的说明。
  - 联动 key：`accept`、`tokens`、`speedup`、`best`。Task 6 的 `speculative_decoding.py` 四个都用（`accept` 在图里只有读数那一行）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/speculative-decoding.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { SpecDecodePlot } from '../../src/components/viz/SpecDecodeExplorer';
import { SD, SD_A, SD_C, SD_G, sdBest, sdCycle, sdLengths, sdSpeedup, sdTokens, sdX, sdY } from '../../src/lib/speculative-decoding';

const v = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const ALPHAS = Array.from({ length: (SD_A.max - SD_A.min) / SD_A.step + 1 }, (_, i) => (SD_A.min + i * SD_A.step) / 100);
const COSTS = Array.from({ length: (SD_C.max - SD_C.min) / SD_C.step + 1 }, (_, i) => (SD_C.min + i * SD_C.step) / 100);

describe('speculative-decoding expectations', () => {
  it('tokens per round: (1 − α^(γ+1)) / (1 − α); one token with no draft, γ + 1 when everything is accepted', () => {
    expect(sdTokens(0.8, 4)).toBeCloseTo(3.3616, 12);
    expect(sdTokens(0.6, 1)).toBeCloseTo(1.6, 12);
    expect(sdTokens(0.8, 0)).toBe(1);
    expect(sdTokens(1, 5)).toBe(6);
  });
  it('the number of tokens per round has a truncated geometric distribution whose mean is the formula', () => {
    for (const a of [0.5, 0.8, 0.95]) {
      for (let g = 1; g <= SD_G.max; g++) {
        const d = sdLengths(a, g);
        expect(d).toHaveLength(g + 1);
        expect(d.reduce((x, y) => x + y, 0)).toBeCloseTo(1, 12);
        expect(d.reduce((x, p, i) => x + (i + 1) * p, 0)).toBeCloseTo(sdTokens(a, g), 12);
      }
    }
  });
  it('the speedup τ / (γc + 1) and the best draft length on the default and a few other settings', () => {
    expect(sdCycle(4, 0.1)).toBeCloseTo(1.4, 12);
    expect(sdSpeedup(0.8, 4, 0.1)).toBeCloseTo(2.401143, 6);
    expect(sdBest(0.8, 0.1)).toBe(6);
    expect(sdSpeedup(0.8, 6, 0.1)).toBeCloseTo(2.46964, 5);
    expect(sdBest(0.6, 0.1)).toBe(3);
    expect(sdBest(0.9, 0.05)).toBe(8);
    expect(sdBest(0.5, 0.3)).toBe(1);
    expect(sdSpeedup(0.5, 1, 0.5)).toBeCloseTo(1, 12);
  });
  it('with no draft cost the speedup grows with γ; with γ = 1 there is a speedup exactly when α > c (2211.17192 corollary 3.9)', () => {
    for (const a of ALPHAS) for (let g = 1; g < SD_G.max; g++) expect(sdSpeedup(a, g + 1, 0)).toBeGreaterThan(sdSpeedup(a, g, 0));
    for (const a of ALPHAS) for (const c of COSTS) expect(sdSpeedup(a, 1, c) > 1 + 1e-12, `${a} ${c}`).toBe(a > c + 1e-12);
  });
  it('the geometry fits: every bar and point inside the plot for every slider value', () => {
    const top = Math.max(...ALPHAS.map((a) => sdTokens(a, SD_G.max)));
    expect(top).toBeLessThan(SD.YMAX);
    expect(sdY(top)).toBeGreaterThan(SD.Y1);
    expect(sdX(1) - SD.BAR / 2).toBeGreaterThan(SD.X0);
    expect(sdX(SD_G.max) + SD.BAR / 2).toBeLessThan(SD.X1);
    expect(sdY(0)).toBe(SD.Y0);
  });
});

describe('SpecDecodePlot', () => {
  it('the default: τ 3.36 at γ 4, speedup 2.40, best γ 6 at 2.47', () => {
    const html = renderToStaticMarkup(<SpecDecodePlot alpha={0.8} gamma={4} c={0.1} />);
    expect([v(html, 'alpha'), v(html, 'gamma'), v(html, 'tau'), v(html, 'cost'), v(html, 'speedup'), v(html, 'best'), v(html, 'best-s')]).toEqual(['0.80', '4', '3.36', '1.40', '2.40', '6', '2.47']);
    expect(count(html, /class="sdx__bar[^"]*"/g)).toBe(8);
    expect(html).toMatch(/class="sdx__bar sdx__bar--on" data-g="4"/);
    expect(count(html, /class="sdx__dot[^"]*"/g)).toBe(8);
    expect(html).toContain(`class="sdx__best" data-hl="best" cx="${sdX(6)}"`);
    expect(html).not.toContain('不比逐个解码快');
    expect(html).not.toContain('<!-- -->');
  });
  it('one element per key in the plot, one readout row per key', () => {
    const html = renderToStaticMarkup(<SpecDecodePlot alpha={0.8} gamma={4} c={0.1} />);
    for (const key of ['tokens', 'speedup', 'best']) expect(count(html, new RegExp(`data-hl="${key}"`, 'g')), key).toBe(2);
    expect(count(html, /data-hl="accept"/g)).toBe(1);
    expect(count(html, /class="sdx__hit"/g)).toBe(1);
  });
  it('α = c = 0.5: the best is γ = 1 and it only breaks even, and no γ beats decoding one token at a time', () => {
    const html = renderToStaticMarkup(<SpecDecodePlot alpha={0.5} gamma={4} c={0.5} />);
    expect([v(html, 'tau'), v(html, 'speedup'), v(html, 'best'), v(html, 'best-s')]).toEqual(['1.94', '0.65', '1', '1.00']);
    expect(html).toContain('α 不大于 c，γ 取多少都不比逐个解码快');
  });
  it('α 0.95 with no draft cost: τ grows to 7.40 at γ 8 and the best is the longest draft', () => {
    const html = renderToStaticMarkup(<SpecDecodePlot alpha={0.95} gamma={8} c={0} />);
    expect([v(html, 'tau'), v(html, 'cost'), v(html, 'speedup'), v(html, 'best')]).toEqual(['7.40', '1.00', '7.40', '8']);
  });
});
```

「α > c 时 γ = 1 就有加速」那一条对两个滑块的全部取值都查：γ = 1 时加速是 (1 + α) / (1 + c)（2211.17192 推论 3.9）。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/speculative-decoding.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/SpecDecodeExplorer'`（或 `../../src/lib/speculative-decoding`）。

- [ ] **Step 3: 公式和几何**

新建 `src/lib/speculative-decoding.ts`：

```ts
/**
 * speculative-decoding「图示」：草稿模型一次写 γ 个 token，目标模型一次前向把它们和下一个位置一起验证（示意）。
 * 假设每个草稿 token 被接受的概率都是 α，各个位置相互独立（Leviathan 等，2211.17192 §3.1）；
 * 草稿模型写一个 token 的时间是目标模型一次前向的 c 倍，目标模型一次验证 γ + 1 个位置和写 1 个 token 一样快（§3.3）。
 * 和 solutions/inference/speculative_decoding.py 的 expected_tokens、speedup、best_gamma 是同一套公式。
 */

/** 滑块：接受率 α（除以 100）、草稿长度 γ、草稿的相对时间 c（除以 100） */
export const SD_A = { min: 50, max: 95, step: 5, initial: 80 } as const;
export const SD_G = { min: 1, max: 8, initial: 4 } as const;
export const SD_C = { min: 0, max: 50, step: 5, initial: 10 } as const;

/** 每次验证平均写出的 token 数（接受长度 τ）：(1 − α^(γ+1)) / (1 − α)，算上最后目标模型自己写的那一个 */
export function sdTokens(alpha: number, gamma: number): number {
  if (alpha >= 1) return gamma + 1;
  return (1 - alpha ** (gamma + 1)) / (1 - alpha);
}

/** 一轮（草稿写 γ 个、目标验证一次）的时间，以目标模型一次前向为 1 */
export const sdCycle = (gamma: number, c: number): number => gamma * c + 1;

/** 相对逐个 token 解码的加速：τ / (γc + 1)（2211.17192 定理 3.8） */
export const sdSpeedup = (alpha: number, gamma: number, c: number): number => sdTokens(alpha, gamma) / sdCycle(gamma, c);

/** 1 到 max 里加速最大的 γ（一样大时取小的） */
export function sdBest(alpha: number, c: number, max: number = SD_G.max): number {
  let best = 1;
  for (let g = 2; g <= max; g++) if (sdSpeedup(alpha, g, c) > sdSpeedup(alpha, best, c) + 1e-12) best = g;
  return best;
}

/** 一轮写出 k 个 token 的概率（k = 1 到 γ + 1）：前 k − 1 个草稿被接受、第 k 个被拒，k = γ + 1 时全部接受 */
export function sdLengths(alpha: number, gamma: number): number[] {
  return Array.from({ length: gamma + 1 }, (_, i) => (i === gamma ? alpha ** gamma : alpha ** i * (1 - alpha)));
}

export const fmt2 = (x: number): string => x.toFixed(2);

/** 几何（viewBox 300 × 170）：横轴是 γ = 1 到 8，纵轴 0 到 8；柱是接受长度 τ，折线是加速，虚线是不加速的 1 */
export const SD = { W: 300, H: 170, X0: 30, X1: 294, Y0: 140, Y1: 12, YMAX: 8, BAR: 14, LABEL_Y: 153, AXIS_Y: 166 } as const;
export const SD_Y_TICKS = [0, 2, 4, 6, 8] as const;
export const sdX = (gamma: number): number => SD.X0 + ((gamma - 0.5) * (SD.X1 - SD.X0)) / SD_G.max;
export const sdY = (v: number): number => SD.Y0 - (Math.min(v, SD.YMAX) * (SD.Y0 - SD.Y1)) / SD.YMAX;
```

公式照 Leviathan 等（2211.17192）：§3.1 假设每个位置被接受的概率都是 α、相互独立，一轮写出的 token 数是截断在 γ + 1 的几何分布，期望是式 (1)；定理 3.8 的加速 τ / (γc + 1) 还假设目标模型并行算 γ + 1 个位置和算 1 个一样快（§3.3）。τ 算上了最后目标模型自己写的那一个 token（被拒时从残差分布采、全部接受时多写一个），所以最少是 1。c 的范围到 0.5：论文的实验里 c 都小于 0.05（定义 3.7 后面），c 大才看得出「草稿太贵」。

- [ ] **Step 4: 组件**

新建 `src/components/viz/SpecDecodeExplorer.tsx`：

```tsx
import {
  fmt2,
  SD,
  SD_A,
  SD_C,
  SD_G,
  SD_Y_TICKS,
  sdBest,
  sdCycle,
  sdSpeedup,
  sdTokens,
  sdX,
  sdY,
} from '../../lib/speculative-decoding';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  alpha: number;
  gamma: number;
  c: number;
}

const GAMMAS = Array.from({ length: SD_G.max }, (_, i) => i + 1);

/**
 * 横轴是草稿长度 γ = 1 到 8。灰色的柱是每轮平均写出的 token 数 τ（当前的 γ 用主色），折线是相对逐个解码的加速，
 * 虚线是不加速的 1，警示色的圈是加速最大的 γ。
 * 联动 key：accept（接受率那一行读数）、tokens（柱和 τ 那一行）、speedup（折线和加速那一行）、best（圈和最好的 γ 那一行）。
 */
export function SpecDecodePlot({ alpha, gamma, c }: Props) {
  const tau = sdTokens(alpha, gamma);
  const s = sdSpeedup(alpha, gamma, c);
  const best = sdBest(alpha, c);
  const pts = GAMMAS.map((g) => `${sdX(g)},${sdY(sdSpeedup(alpha, g, c))}`).join(' ');
  const even = alpha <= c + 1e-9;
  return (
    <div className="sdx">
      <Board width={SD.W} height={SD.H} label={`接受率 ${fmt2(alpha)}、草稿长度 ${gamma}、草稿的相对时间 ${fmt2(c)}：每轮平均写出 ${fmt2(tau)} 个 token，加速 ${fmt2(s)} 倍；最好的草稿长度是 ${best}`}>
        {SD_Y_TICKS.map((t) => (
          <g key={t}>
            <line className="sdx__grid" x1={SD.X0} y1={sdY(t)} x2={SD.X1} y2={sdY(t)} />
            <text className="sdx__tick" x={SD.X0 - 3} y={sdY(t) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        <line className="sdx__one" x1={SD.X0} y1={sdY(1)} x2={SD.X1} y2={sdY(1)} />
        <g className="sdx__tokens" data-hl="tokens">
          {GAMMAS.map((g) => (
            <rect key={g} className={g === gamma ? 'sdx__bar sdx__bar--on' : 'sdx__bar'} data-g={g} x={sdX(g) - SD.BAR / 2} y={sdY(sdTokens(alpha, g))} width={SD.BAR} height={SD.Y0 - sdY(sdTokens(alpha, g))} />
          ))}
        </g>
        <g className="sdx__speedup" data-hl="speedup">
          <polyline className="sdx__hit" points={pts} />
          <polyline className="sdx__line" points={pts} />
          {GAMMAS.map((g) => (
            <circle key={g} className={g === gamma ? 'sdx__dot sdx__dot--on' : 'sdx__dot'} cx={sdX(g)} cy={sdY(sdSpeedup(alpha, g, c))} r={g === gamma ? 3 : 2.2} />
          ))}
        </g>
        <circle className="sdx__best" data-hl="best" cx={sdX(best)} cy={sdY(sdSpeedup(alpha, best, c))} r={5.5} />
        {GAMMAS.map((g) => (
          <text key={g} className={g === gamma ? 'sdx__g sdx__g--on' : 'sdx__g'} x={sdX(g)} y={SD.LABEL_Y} textAnchor="middle">
            {String(g)}
          </text>
        ))}
        <text className="sdx__axis" x={(SD.X0 + SD.X1) / 2} y={SD.AXIS_Y} textAnchor="middle">
          草稿长度 γ
        </text>
      </Board>
      <div className="sdx__read mono">
        <p className="sdx__row" data-hl="accept">
          {'接受率 α '}
          <b data-v="alpha">{fmt2(alpha)}</b>
          {'：每个草稿 token 被接受的概率'}
        </p>
        <p className="sdx__row" data-hl="tokens">
          {'γ = '}
          <b data-v="gamma">{String(gamma)}</b>
          {' 时每轮平均写出 τ = '}
          <b data-v="tau">{fmt2(tau)}</b>
          {' 个 token'}
        </p>
        <p className="sdx__row" data-hl="speedup">
          {'一轮的时间 γc + 1 = '}
          <b data-v="cost">{fmt2(sdCycle(gamma, c))}</b>
          {'，加速 τ / (γc + 1) = '}
          <b data-v="speedup">{fmt2(s)}</b>
        </p>
        <p className="sdx__row" data-hl="best">
          {'最好的 γ = '}
          <b data-v="best">{String(best)}</b>
          {'，加速 '}
          <b data-v="best-s">{fmt2(sdSpeedup(alpha, best, c))}</b>
          {even ? '（α 不大于 c，γ 取多少都不比逐个解码快）' : ''}
        </p>
      </div>
    </div>
  );
}

/** speculative-decoding 页「图示」：拖动接受率、草稿长度和草稿的相对时间，看每轮写出几个 token、加速多少、草稿写多长最好 */
export default function SpecDecodeExplorer() {
  return (
    <Explorable
      label="投机解码的期望：拖动接受率 α、草稿长度 γ 和草稿模型的相对时间 c，看每轮平均写出的 token 数、相对逐个解码的加速和最好的草稿长度"
      params={[
        { key: 'a', label: '接受率 α', min: SD_A.min, max: SD_A.max, step: SD_A.step, initial: SD_A.initial, format: (v) => fmt2(v / 100) },
        { key: 'g', label: '草稿长度 γ', min: SD_G.min, max: SD_G.max, initial: SD_G.initial, format: (v) => String(v) },
        { key: 'c', label: '草稿的相对时间 c', min: SD_C.min, max: SD_C.max, step: SD_C.step, initial: SD_C.initial, format: (v) => fmt2(v / 100) },
      ]}
    >
      {({ a, g, c }) => (
        <>
          <SpecDecodePlot alpha={a / 100} gamma={g} c={c / 100} />
          <p className="sdx__note">
            {'灰色的柱是每轮（草稿模型写 γ 个、目标模型验证一次）平均写出的 token 数 τ，算上验证时目标模型自己写的那一个，当前的 γ 用主色；折线是相对逐个解码的加速 τ / (γc + 1)，虚线是不加速的 1，警示色的圈是加速最大的 γ。示意：公式照 2211.17192，假设每个草稿 token 被接受的概率都是 α、各位置相互独立，目标模型一次验证 γ + 1 个位置和写一个 token 一样快（batch 小、受显存带宽限制时近似成立）；c 是草稿模型写一个 token 的时间，以目标模型一次前向为 1。真实的接受率随位置和内容变，相邻位置之间也相关。'}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

纵轴 0 到 8 同时是 τ（个 token）和加速（倍）：两者都是「相对逐个解码一次写 1 个」的比值，c = 0 时两者相等。滑块取值里 τ 最大是 α 0.95、γ 8 时的 7.40，画得下。α 不大于 c 时 1 + α + … + α^γ ≤ 1 + γα ≤ 1 + γc，γ 取多少都不比逐个解码快，最好的是不投机（γ = 0，横轴不画）；图里最好的 γ 是 1、加速不到 1（相等时正好是 1），读数补一句「γ 取多少都不比逐个解码快」。滑块范围里只有 α = c = 0.5 是这种情况。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/speculative-decoding.test.tsx`
Expected：`Tests  9 passed (9)`。

- [ ] **Step 6: 样式**

先确认前缀没人用过。Run: `grep -c 'sdx' src/styles/viz.css`，Expected：`0`。

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- SpecDecodeExplorer（speculative-decoding 的「图示」：接受率、草稿长度和草稿的相对时间，每轮写出几个 token、加速多少） ---------- */
.sdx .viz-svg { max-width: 560px; margin-inline: auto; }
.sdx__grid { stroke: var(--border); stroke-width: 1; }
.viz-svg .sdx__tick, .viz-svg .sdx__g, .viz-svg .sdx__axis { font-size: 8.5px; fill: var(--text-2); }
.viz-svg .sdx__g--on { fill: var(--accent); font-weight: 700; }
/* 虚线：不加速的 1 */
.sdx__one { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 3 3; }
/* 灰色的柱：每轮平均写出的 token 数，当前的 γ 用主色 */
.sdx__bar { fill: color-mix(in srgb, var(--viz-muted) 55%, transparent); }
.sdx__bar--on { fill: var(--accent); }
/* 折线：加速；警示色的圈：加速最大的 γ */
.sdx__line { fill: none; stroke: var(--text); stroke-width: 1.5; }
.sdx__dot { fill: var(--text); }
.sdx__dot--on { fill: var(--accent); stroke: var(--surface); stroke-width: 1; }
.sdx__best { fill: none; stroke: var(--warn-text); stroke-width: 1.8; }
/* 折线外面的透明命中层，指针落得上去 */
.viz-svg .sdx__hit, .viz-svg [data-hl-on] .sdx__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.sdx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.sdx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.sdx__read b { color: var(--accent); }
.sdx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.sdx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
/* 三个滑块的名字长短不一：名字一栏固定 9em（最长的「草稿的相对时间 c」约 7.8em），三条滑条的左端对齐 */
.viz-explorable:has(.sdx) .viz-slider { grid-template-columns: 9em minmax(0, 1fr) 4.5em; }
@media (max-width: 600px) {
  .viz-explorable:has(.sdx) .viz-slider { grid-template-columns: minmax(0, 1fr) auto; }
}
```

柱和 Task 1 的灰柱一样用 `--viz-muted` 加透明度，当前的 γ 用主色；折线用 `--text`，最好的 γ 用 `--warn-text` 的圈（不同页，不和 Task 3 的 jump-forward 撞）。折线细，外面套一条 10px 的透明 `sdx__hit` 让指针落得上去；全局的 `[data-hl]` 变暗规则会改它的描边，所以选择器带上 `[data-hl-on]` 也写一遍透明。默认的滑块每个各排各的，名字一栏是 `auto`，三个名字长短不一，三条滑条的左端就对不齐；这张图把名字一栏固定成 9em，窄屏回到默认的「名字和数一行、滑条一行」。本计划不加新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/speculative-decoding.test.tsx`，看到失败后恢复（先 `cp src/lib/speculative-decoding.ts .superpowers/sdd/8c-logs/speculative-decoding.ts.bak`、`cp src/components/viz/SpecDecodeExplorer.tsx .superpowers/sdd/8c-logs/SpecDecodeExplorer.tsx.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. τ 漏了目标模型自己写的那一个：`return (1 - alpha ** (gamma + 1)) / (1 - alpha);` 改成 `return (1 - alpha ** gamma) / (1 - alpha);`：`7 failed`。
2. 一轮的时间不随草稿长度变：`=> gamma * c + 1;` 改成 `=> c + 1;`：`3 failed`。
3. 最好的 γ 从 2 找起：`let best = 1;` 和下一行的 `for (let g = 2;` 改成 `let best = 2;`、`for (let g = 3;`：`2 failed`。
4. 一轮写出的个数漏了全部接受的情形：`(i === gamma ? alpha ** gamma : alpha ** i * (1 - alpha))` 改成 `(alpha ** i * (1 - alpha))`：`1 failed`。
5. α = 1 时除以 0：`if (alpha >= 1) return gamma + 1;` 改成 `if (alpha > 1) return gamma + 1;`：`1 failed`。
6. （组件）主色的柱画在最好的 γ 上：`className={g === gamma ? 'sdx__bar sdx__bar--on' : 'sdx__bar'}` 改成 `className={g === best ? 'sdx__bar sdx__bar--on' : 'sdx__bar'}`：`1 failed`。
7. （组件）α 等于 c 时不提示：`const even = alpha <= c + 1e-9;` 改成 `const even = alpha < c;`：`1 failed`。

第 1、2、3 条在 Task 6 的 Python 一侧有对应的错误，那边的测试也抓得住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 3 加的 `ConstrainedStepper` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `SpecDecodeExplorer`（speculative-decoding，`client:visible`）：Explorable，滑块是接受率 α（0.5 到 0.95）、草稿长度 γ（1 到 8）和草稿模型写一个 token 的相对时间 c（0 到 0.5，以目标模型一次前向为 1）。横轴是 γ = 1 到 8：灰色的柱是每轮平均写出的 token 数 τ = (1 − α^(γ+1)) / (1 − α)（接受长度，算上目标模型自己写的那一个），当前的 γ 用主色；折线是相对逐个解码的加速 τ / (γc + 1)，虚线是不加速的 1，警示色的圈是加速最大的 γ。公式照 2211.17192（§3.1 的接受率相同、相互独立的假设和定理 3.8），示意。默认 α 0.8、γ 4、c 0.1：τ 3.36，加速 2.40，最好的 γ 是 6（2.47）；α = c = 0.5 时最好的是 γ = 1，只是持平。读数是接受率、τ、一轮的时间 γc + 1 和加速、最好的 γ。联动 key：`accept`（接受率那一行和 `verify` 里按 min(1, p/q) 接受的一行）、`tokens`（柱、τ 那一行和 `expected_tokens` 的 return）、`speedup`（折线、加速那一行和 `speedup` 的 return）、`best`（圈、最好的 γ 那一行和 `best_gamma` 的 return）。数据和几何在 `src/lib/speculative-decoding.ts`，和 `solutions/inference/speculative_decoding.py` 是同一套公式。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  94 passed (94)`、`Tests  729 passed (729)`；pytest `507 passed`；`71 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`947 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/speculative-decoding.ts src/components/viz/SpecDecodeExplorer.tsx tests/unit/speculative-decoding.test.tsx src/styles/viz.css README.md
git commit -m "feat: SpecDecodeExplorer for speculative-decoding (sliders for the acceptance rate, the draft length and the draft model's time relative to one target forward: the expected tokens per round under independent acceptance, the speedup over decoding one token at a time and the best draft length, after 2211.17192 section 3, with the break-even case where the acceptance rate does not exceed the cost)"
```

---

### Task 6: speculative-decoding 知识点（残差分布、一轮验证和分布检验的 NumPy 解法 + 页面 + E2E），inference 模块的第十页；和 prefill-decode、sampling-strategies、constrained-decoding 互相指

**推荐模型：** standard（内容照抄；prefill-decode 是 8a 的页，只加半句和 `related`，那两处的原文在 8b 改过的行上，执行前要复核）

**Files:**
- Create: `solutions/inference/speculative_decoding.py`、`solutions/inference/test_speculative_decoding.py`、`tests/e2e/speculative-decoding.spec.ts`、`src/content/topics/inference/speculative-decoding.mdx`
- Modify: `src/content/topics/inference/prefill-decode.mdx`（半句和 `related`，8a 的页）、`tests/e2e/prefill-decode.spec.ts`（`#related a` 的个数）、`src/content/topics/inference/sampling-strategies.mdx`（半句和 `related`，Task 2 的页）、`tests/e2e/sampling-strategies.spec.ts`、`src/content/topics/inference/constrained-decoding.mdx`（半句和 `related`，Task 4 的页）、`tests/e2e/constrained-decoding.spec.ts`、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 5 的 `SpecDecodeExplorer`（`client:visible`）和它的联动 key `accept`、`tokens`、`speedup`、`best`，滑块的范围和默认值（α 0.80、γ 4、c 0.10）；`AnnotatedCode`、`Callout`。
- Produces：
  - `residual_distribution(p, q)`、`verify(p_rows, q_rows, tokens, rng)`（返回这一轮写出的 token 列表，1 到 γ + 1 个）、`speculative_step(target_probs, draft_probs, prefix, gamma, rng)`（两个模型都是「前缀 → 下一个 token 的分布」的函数）、`generate(target_probs, draft_probs, prefix, gamma, n, rng)`（`(tokens, 轮数)`）、`acceptance_rate(p, q)`、`expected_tokens(alpha, gamma)`、`speedup(alpha, gamma, c)`、`best_gamma(alpha, c, max_gamma=8)`。NumPy，不 import 别的解法。Task 8 不用这个文件。
  - 页面 `inference/speculative-decoding`（标题「投机解码：draft–verify 与无损的拒绝采样」），题目 id：`spec-dec-why`（概念）、`spec-dec-lossless`（概念）、`spec-dec-calc`（计算）、`spec-dec-gamma`（开放）、`spec-dec-compare`（对比）、`spec-dec-code`（手撕）。`related: [prefill-decode, sampling-strategies, constrained-decoding]`（Task 8 加 `medusa-eagle-mtp`）。
  - `@hl` 行：`accept`（`verify` 里按 min(1, p/q) 接受的一行）、`tokens`（`expected_tokens` 的 return）、`speedup`（`speedup` 的 return）、`best`（`best_gamma` 的 return）。
  - Task 8 要改的两处原文：本页 `spec-dec-lossless` 答案里「- **候选树也可以无损。**」开头的一条，和 `related` 的最后一行 `  - constrained-decoding`。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/inference/test_speculative_decoding.py`：

```python
from collections import Counter
from itertools import product

import numpy as np
import pytest

from speculative_decoding import (acceptance_rate, best_gamma, expected_tokens, generate, residual_distribution,
                                  speculative_step, speedup, verify)

# speculative-decoding 页 spec-dec-calc 的例子：3 个 token，目标 P、草稿 Q
P = np.array([0.5, 0.3, 0.2])
Q = np.array([0.2, 0.5, 0.3])


def toy_model(seed, vocab=3, scale=1.5):
    """玩具模型：下一个 token 的分布只取决于前缀（前缀作种子），同一个前缀每次都一样"""
    cache = {}

    def probs(ctx):
        key = tuple(ctx)
        if key not in cache:
            z = np.random.default_rng([seed, len(key), *key]).normal(size=vocab) * scale
            e = np.exp(z - z.max())
            cache[key] = e / e.sum()
        return cache[key]
    return probs


def greedy_of(model):
    """把一个模型变成 greedy：分布换成 argmax 的 one-hot"""
    return lambda ctx: np.eye(3)[int(np.argmax(model(ctx)))]


def test_the_residual_and_the_acceptance_rate_of_the_page_example():
    assert np.allclose(residual_distribution(P, Q), [1, 0, 0])
    assert acceptance_rate(P, Q) == pytest.approx(0.7)
    assert acceptance_rate(P, Q) == pytest.approx(1 - 0.5 * np.abs(P - Q).sum())
    # 证明里的那一行：接受时得到 min(p, q)，被拒的概率 1 − β 乘以残差，加起来是 p
    assert np.allclose(np.minimum(P, Q) + (1 - acceptance_rate(P, Q)) * residual_distribution(P, Q), P)
    r = residual_distribution(Q, P)
    assert np.allclose(r, [0, 2 / 3, 1 / 3]) and r.sum() == pytest.approx(1)


def test_one_position_outputs_the_target_distribution_and_accepts_with_sum_of_min():
    rng = np.random.default_rng(0)
    n = 20000
    first, accepted = Counter(), 0
    for _ in range(n):
        x = int(rng.choice(3, p=Q))
        out = verify([P, P], [Q], [x], rng)
        first[out[0]] += 1
        accepted += len(out) == 2
    assert np.allclose([first[t] / n for t in range(3)], P, atol=0.015)
    assert accepted / n == pytest.approx(0.7, abs=0.015)


def exact_sequence_probs(model, n):
    out = {}
    for seq in product(range(3), repeat=n):
        out[seq] = float(np.prod([model(list(seq[:i]))[t] for i, t in enumerate(seq)]))
    return out


def test_whole_sequences_have_the_target_distribution():
    target, draft = toy_model(1), toy_model(2)
    rng = np.random.default_rng(0)
    runs = 20000
    counts = Counter(tuple(generate(target, draft, [], 2, 3, rng)[0]) for _ in range(runs))
    exact = exact_sequence_probs(target, 3)
    tv = 0.5 * sum(abs(counts[s] / runs - p) for s, p in exact.items())
    assert tv < 0.03
    # 草稿自己的分布离目标不近：不是因为草稿和目标差不多才通过
    assert 0.5 * sum(abs(p - exact_sequence_probs(draft, 3)[s]) for s, p in exact.items()) > 0.3


def test_a_draft_equal_to_the_target_is_always_accepted():
    model = toy_model(3)
    rng = np.random.default_rng(0)
    for gamma in (1, 3, 5):
        assert len(speculative_step(model, model, [0], gamma, rng)) == gamma + 1
    tokens, rounds = generate(model, model, [], 3, 12, rng)
    assert len(tokens) == 12 and rounds == 3


def test_a_draft_that_is_always_wrong_still_writes_one_target_token_per_round():
    target = lambda ctx: np.array([1.0, 0.0, 0.0])
    draft = lambda ctx: np.array([0.0, 1.0, 0.0])
    tokens, rounds = generate(target, draft, [], 4, 7, np.random.default_rng(0))
    assert tokens == [0] * 7 and rounds == 7


def test_greedy_verification_reproduces_the_target_greedy_decoding_token_by_token():
    target, draft = greedy_of(toy_model(1)), greedy_of(toy_model(2))
    expected = []
    for _ in range(10):
        expected.append(int(np.argmax(target(expected))))
    for seed in range(3):
        tokens, rounds = generate(target, draft, [], 3, 10, np.random.default_rng(seed))
        assert tokens == expected and rounds < 10


def test_the_mean_tokens_per_round_matches_the_formula_when_acceptance_is_independent():
    # p、q 不随前缀变：每个位置的接受相互独立、概率都是 sum(min(p, q)) = 0.7，公式是精确的期望
    rng = np.random.default_rng(0)
    for gamma in (1, 4):
        lengths = [len(speculative_step(lambda c: P, lambda c: Q, [], gamma, rng)) for _ in range(10000)]
        assert np.mean(lengths) == pytest.approx(expected_tokens(0.7, gamma), abs=0.04)
        assert min(lengths) == 1 and max(lengths) == gamma + 1


def test_the_formulas_give_the_numbers_on_the_page():
    assert expected_tokens(0.8, 4) == pytest.approx(3.3616)
    assert expected_tokens(0.8, 0) == pytest.approx(1)
    assert expected_tokens(1, 5) == 6
    assert speedup(0.8, 4, 0.1) == pytest.approx(2.401143, abs=1e-6)
    assert [best_gamma(0.8, 0.1), best_gamma(0.6, 0.1), best_gamma(0.9, 0.05), best_gamma(0.5, 0.3)] == [6, 3, 8, 1]
    assert speedup(0.8, 6, 0.1) == pytest.approx(2.46964, abs=1e-5)
    assert speedup(0.5, 1, 0.5) == pytest.approx(1)
    # spec-dec-calc：α 0.7、γ 3 时 τ 2.53，c 0.1 时加速 1.95，最好的 γ 是 4（1.98）
    assert expected_tokens(0.7, 3) == pytest.approx(2.533, abs=1e-3)
    assert speedup(0.7, 3, 0.1) == pytest.approx(1.9485, abs=1e-4)
    assert best_gamma(0.7, 0.1) == 4 and speedup(0.7, 4, 0.1) == pytest.approx(1.9808, abs=1e-4)


def test_gamma_one_helps_exactly_when_alpha_exceeds_c_and_with_free_drafts_longer_is_better():
    alphas = [a / 100 for a in range(50, 96, 5)]
    costs = [c / 100 for c in range(0, 51, 5)]
    for a in alphas:
        for c in costs:
            assert (speedup(a, 1, c) > 1 + 1e-12) == (a > c + 1e-12), (a, c)
        assert all(speedup(a, g + 1, 0) > speedup(a, g, 0) for g in range(1, 8))
        assert best_gamma(a, 0) == 8
```

`P`、`Q` 是页面 `spec-dec-calc` 的例子。`toy_model` 的分布只取决于前缀（`np.random.default_rng` 用前缀作种子，同一个前缀每次一样，结果缓存起来），目标和草稿用不同的种子，两者在 3 个 token 的序列上的总变差距离是 0.72，所以整段的分布检验不是因为草稿和目标差不多才通过的。整段检验固定种子跑两万次，演练时量到的总变差距离是 0.010，门槛 0.03。`p`、`q` 不随前缀变时，每个位置的接受严格相互独立、概率都是 $\sum\min(p, q) = 0.7$，所以平均长度那条测试检验的是公式本身（Design decision 8）。整个文件演练时约 1.2 秒。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/inference/test_speculative_decoding.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'speculative_decoding'`。

- [ ] **Step 3: 实现**

新建 `solutions/inference/speculative_decoding.py`：

```python
"""投机解码：草稿模型先写 γ 个 token，目标模型一次前向算出这 γ 个位置和后面一个位置的分布；从左到右按 min(1, p/q)
接受，第一个被拒的位置从残差分布重采，全部接受时再多采一个。NumPy。精确的拒绝采样下，写出的 token 和直接从目标
模型采样同分布（2211.17192 附录 A.1）。expected_tokens、speedup、best_gamma 和 speculative-decoding 页的图是同一套公式。"""
import numpy as np


# @region:main
def residual_distribution(p, q):
    # @step:1 被拒以后的分布：max(0, p − q) 归一化（p 是目标模型的分布，q 是草稿模型的）
    r = np.maximum(p - q, 0.0)
    return r / r.sum()


def verify(p_rows, q_rows, tokens, rng):
    # @step:2 验证：p_rows 是目标模型在 γ 个草稿位置和后面一个位置的分布（γ + 1 行），q_rows 是草稿的（γ 行）
    out = []
    for p, q, x in zip(p_rows, q_rows, tokens):
        # ⚠️ 按 min(1, p/q) 的概率接受；只看 x 是不是 p 里最大的，就成了 greedy 验证，采样时不再无损
        if rng.random() < min(1.0, p[x] / q[x]):  # @hl:accept
            out.append(int(x))
        else:
            out.append(int(rng.choice(p.size, p=residual_distribution(p, q))))
            return out
    # 💡 全部接受：目标模型在后面一个位置的分布已经算好，再采一个，这一轮写出 γ + 1 个
    out.append(int(rng.choice(p_rows[-1].size, p=p_rows[-1])))
    return out


def speculative_step(target_probs, draft_probs, prefix, gamma, rng):
    # @step:3 一轮：草稿模型自回归地写 γ 个；目标模型的 γ + 1 行在真实系统里是一次前向（这里逐个调用，结果一样）
    ctx, tokens, q_rows = list(prefix), [], []
    for _ in range(gamma):
        q = draft_probs(ctx)
        x = int(rng.choice(q.size, p=q))
        q_rows.append(q)
        tokens.append(x)
        ctx.append(x)
    p_rows = [target_probs(list(prefix) + tokens[:i]) for i in range(gamma + 1)]
    return verify(p_rows, q_rows, tokens, rng)


def generate(target_probs, draft_probs, prefix, gamma, n, rng):
    # @step:4 一轮一轮地写到 n 个 token，返回 token 和调用目标模型的轮数（每轮至少写出 1 个）
    out, rounds = [], 0
    while len(out) < n:
        out += speculative_step(target_probs, draft_probs, list(prefix) + out, gamma, rng)
        rounds += 1
    return out[:n], rounds


def acceptance_rate(p, q):
    # @step:5 一个草稿 token 被接受的概率：sum(min(p, q)) = 1 − 总变差距离，两个分布越像越接近 1
    return float(np.minimum(p, q).sum())


def expected_tokens(alpha, gamma):
    # @step:6 每轮平均写出的 token 数（接受长度 τ）：假设每个位置被接受的概率都是 alpha、相互独立
    if alpha >= 1:
        return gamma + 1
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)  # @hl:tokens


def speedup(alpha, gamma, c):
    # @step:7 相对逐个解码的加速：一轮的时间是 gamma * c + 1（以目标模型一次前向为 1）
    return expected_tokens(alpha, gamma) / (gamma * c + 1)  # @hl:speedup


def best_gamma(alpha, c, max_gamma=8):
    # @step:8 1 到 max_gamma 里加速最大的草稿长度，一样大时取小的
    best = 1
    for g in range(2, max_gamma + 1):
        if speedup(alpha, g, c) > speedup(alpha, best, c) + 1e-12:
            best = g
    return best  # @hl:best
# @endregion
```

规则照 Leviathan 等（2211.17192 算法 1）：接受的门槛是 `rng.random() < min(1.0, p[x] / q[x])`（论文写成 $r > p/q$ 就拒），被拒从 `max(0, p − q)` 归一化以后的分布采，全部接受时从第 γ + 1 行再采一个。`q[x]` 不会是 0（`x` 是从 `q` 采的）；被拒只会发生在某个 `p[x] < q[x]` 时，这时一定有别的 token `p > q`，残差的和大于 0。`expected_tokens`、`speedup`、`best_gamma` 和 Task 5 的 `sdTokens`、`sdSpeedup`、`sdBest` 一一对应（一样大时都取小的 γ，比较时都留 `1e-12` 的余量）。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/inference/test_speculative_decoding.py`
Expected：`9 passed`。

Run: `npm run test:py`
Expected：`516 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/inference/speculative_decoding.py .superpowers/sdd/8c-logs/speculative_decoding.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/inference/test_speculative_decoding.py -o addopts=`，看完 `cp .superpowers/sdd/8c-logs/speculative_decoding.py.bak solutions/inference/speculative_decoding.py` 改回去：
1. greedy 验证（⚠️ 注释说的那个错误）：把 `if rng.random() < min(1.0, p[x] / q[x]):` 改成 `if x == int(np.argmax(p)):`。Expected：`4 failed, 5 passed`（一个位置和整段的分布、草稿等于目标、平均长度）。
2. `p`、`q` 写反：把 `min(1.0, p[x] / q[x])` 改成 `min(1.0, q[x] / p[x])`。Expected：`5 failed, 4 passed`。
3. 被拒以后直接从 `p` 采：把 `p=residual_distribution(p, q))))` 改成 `p=p)))`。Expected：`2 failed, 7 passed`（`test_one_position_outputs_the_target_distribution_and_accepts_with_sum_of_min`、`test_whole_sequences_have_the_target_distribution`）。
4. 残差不截到 0：把 `r = np.maximum(p - q, 0.0)` 改成 `r = np.abs(p - q)`。Expected：`5 failed, 4 passed`。
5. 忘了全部接受时多采的那一个：删掉 `    out.append(int(rng.choice(p_rows[-1].size, p=p_rows[-1])))` 这一行。Expected：`3 failed, 6 passed`；整段的分布检验照样通过（分布不错，每轮少写一个）。
6. 被拒以后不停：删掉 `else` 分支里的 `            return out`（缩进 12 个空格的那一行）。Expected：`5 failed, 4 passed`。
7. 目标模型的行错开一位：把 `tokens[:i]) for i in range(gamma + 1)]` 改成 `tokens[:i + 1]) for i in range(gamma + 1)]`。Expected：`3 failed, 6 passed`。
8. τ 漏了目标模型写的那一个：把 `return (1 - alpha ** (gamma + 1)) / (1 - alpha)` 改成 `return (1 - alpha ** gamma) / (1 - alpha)`。Expected：`3 failed, 6 passed`。
9. 一轮的时间不随草稿长度变：把 `/ (gamma * c + 1)` 改成 `/ (c + 1)`。Expected：`1 failed, 8 passed`（`test_the_formulas_give_the_numbers_on_the_page`）。
10. 最好的 γ 从 2 找起：把 `    best = 1` 和下一行的 `    for g in range(2,` 改成 `    best = 2`、`    for g in range(3,`。Expected：`1 failed, 8 passed`。
11. 不数轮数：把 `        rounds += 1` 改成 `        rounds += 0`。Expected：`2 failed, 7 passed`。
12. α = 1 时除以 0：把 `if alpha >= 1:` 改成 `if alpha > 1:`。Expected：`1 failed, 8 passed`。

第 8、9、10、12 条和 Task 5 的 TS 一侧第 1、2、3、5 条是同一个错误，两边都抓得住。

恢复后 `cmp .superpowers/sdd/8c-logs/speculative_decoding.py.bak solutions/inference/speculative_decoding.py` 没有输出，再跑一次，`9 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/speculative-decoding.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'inference/speculative-decoding/';
const TITLE = '投机解码：draft–verify 与无损的拒绝采样';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  accept: 'if rng.random() < min(1.0, p[x] / q[x]):',
  tokens: 'return (1 - alpha ** (gamma + 1)) / (1 - alpha)',
  speedup: 'return expected_tokens(alpha, gamma) / (gamma * c + 1)',
  best: 'return best',
} as const;

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};
const slider = (fig: Locator, name: string) => fig.getByRole('slider', { name, exact: true });
const press = async (fig: Locator, name: string, key: string, times = 1) => {
  const s = slider(fig, name);
  await s.focus();
  for (let i = 0; i < times; i++) await s.press(key);
};

/**
 * 对准细的或空心的图元：hit 是折线外面的透明命中线，取第 1、2 个点连线的中点往下 3 个单位（在 1.5 宽的折线外、10 宽的命中线里）；
 * ring 是空心的圈，取它右边的描边。先确认这一点上最上面的元素就是它，再悬停或点一下。
 */
async function pointAt(page: Page, el: Locator, kind: 'hit' | 'ring', mobile: boolean) {
  await el.evaluate((e) => e.scrollIntoView({ block: 'center' }));
  const xy = await el.evaluate((e, k) => {
    let x: number;
    let y: number;
    if (k === 'hit') {
      const pts = (e as SVGPolylineElement).points;
      [x, y] = [(pts[0].x + pts[1].x) / 2, (pts[0].y + pts[1].y) / 2 + 3];
    } else {
      const c = e as SVGCircleElement;
      [x, y] = [c.cx.baseVal.value + c.r.baseVal.value, c.cy.baseVal.value];
    }
    const m = (e as SVGGraphicsElement).getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  }, kind);
  const cls = await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy);
  expect(cls).toBe(kind === 'hit' ? 'sdx__hit' : 'sdx__best');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the explorable: the default draft, the setting of the calculation question, a break-even draft and a free draft', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  for (const [name, text] of [['接受率 α', '0.80'], ['草稿长度 γ', '4'], ['草稿的相对时间 c', '0.10']] as const) {
    await expect(slider(fig, name), name).toHaveAttribute('aria-valuetext', text);
  }
  await readouts(fig, { alpha: '0.80', gamma: '4', tau: '3.36', cost: '1.40', speedup: '2.40', best: '6', 'best-s': '2.47' });
  await expect(fig.locator('.sdx__bar')).toHaveCount(8);
  await expect(fig.locator('.sdx__bar--on')).toHaveAttribute('data-g', '4');
  await expect(fig.locator('.sdx__dot')).toHaveCount(8);
  await expect(fig.locator('.sdx__read')).not.toContainText('不比逐个解码快');
  // spec-dec-calc：α 0.7、γ 3、c 0.1
  await press(fig, '接受率 α', 'ArrowLeft', 2);
  await press(fig, '草稿长度 γ', 'ArrowLeft');
  await readouts(fig, { alpha: '0.70', gamma: '3', tau: '2.53', cost: '1.30', speedup: '1.95', best: '4', 'best-s': '1.98' });
  await expect(fig.locator('.sdx__bar--on')).toHaveAttribute('data-g', '3');
  // α = c = 0.5：最好的是 γ = 1，只是持平
  await press(fig, '接受率 α', 'Home');
  await press(fig, '草稿的相对时间 c', 'End');
  await readouts(fig, { alpha: '0.50', tau: '1.88', cost: '2.50', speedup: '0.75', best: '1', 'best-s': '1.00' });
  await expect(fig.locator('.sdx__read')).toContainText('α 不大于 c，γ 取多少都不比逐个解码快');
  // spec-dec-compare：c = 0，α 0.95 和 0.5，γ 8
  await press(fig, '草稿的相对时间 c', 'Home');
  await press(fig, '草稿长度 γ', 'End');
  await readouts(fig, { tau: '2.00', cost: '1.00', speedup: '2.00', best: '8', 'best-s': '2.00' });
  await press(fig, '接受率 α', 'End');
  await readouts(fig, { alpha: '0.95', gamma: '8', tau: '7.40', speedup: '7.40', best: '8' });
  await expect(fig.locator('.sdx__read')).not.toContainText('不比逐个解码快');
  expect(errors).toEqual([]);
});

test('pointing at the bars, the line, the ring or a readout lights the same thing and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  await point(fig.locator('.sdx__bar--on'), mobile);
  await expect(fig.locator('.sdx__row[data-hl-on] [data-v="tau"]')).toHaveText('3.36');
  await expect(lit).toContainText(LINES.tokens);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAt(page, fig.locator('.sdx__hit'), 'hit', mobile);
  await expect(fig.locator('.sdx__row[data-hl-on] [data-v="speedup"]')).toHaveText('2.40');
  await expect(lit).toContainText(LINES.speedup);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await pointAt(page, fig.locator('.sdx__best'), 'ring', mobile);
  await expect(fig.locator('.sdx__row[data-hl-on] [data-v="best"]')).toHaveText('6');
  await expect(lit).toContainText(LINES.best);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  // 接受率只有读数那一行：读数和代码一行
  await point(fig.locator('.sdx__row[data-hl="accept"]'), mobile);
  await expect(lit).toContainText(LINES.accept);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  // 读数那一行也点亮图里的柱
  await point(fig.locator('.sdx__row[data-hl="tokens"]'), mobile);
  await expect(fig.locator('.sdx__tokens[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
});

test('each linked line of the code lights its part of the figure', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await hydrate(page, FIG);
  const code = page.locator(CODE);
  for (const [key, n] of [['accept', 2], ['tokens', 3], ['speedup', 3], ['best', 3]] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the algorithm of the figure, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/speculative_decoding.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def residual_distribution(p, q):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT', '采样策略：temperature、top-k、top-p 与 min-p', 'Constrained decoding 与结构化输出']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the current bar keeps the accent colour and the best ring the warning colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.sdx__bar--on').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.sdx__best').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('.sdx__line').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--text'));
  expect(await fig.locator('[data-v="speedup"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figure fits, the labels fit their slots, and the sliders line up', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  await expectFiguresFit(page);
  // 横轴的数居中在 33 宽的格子里，纵轴的数右对齐在 x = 27，左边留 1.5；轴名在 300 宽的图里
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room }));
    return [...all('.sdx__g', 33 - 3), ...all('.sdx__tick', 27 - 1.5), ...all('.sdx__axis', 264)];
  });
  expect(m.length).toBe(8 + 5 + 1);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
  const rows = await fig.locator('.viz-slider').evaluateAll((els) =>
    els.map((el) => {
      const name = el.querySelector('.viz-slider__label span')!;
      const range = el.querySelector('input[type="range"]')!;
      return { name: name.getBoundingClientRect().height / parseFloat(getComputedStyle(name).fontSize), box: el.getBoundingClientRect().left, left: range.getBoundingClientRect().left };
    }),
  );
  expect(rows).toHaveLength(3);
  for (const r of rows) expect(r.name).toBeLessThan(2);
  // 排在同一栏的滑块（电脑上是第 1 和第 3 个，手机上全部），滑条的左端对齐
  const sameColumn = rows.filter((r) => Math.abs(r.box - rows[0].box) < 1);
  expect(sameColumn.length).toBeGreaterThan(1);
  for (const r of sameColumn) expect(Math.abs(r.left - rows[0].left)).toBeLessThan(1);
});

test('prefill-decode, sampling-strategies and constrained-decoding point here and back', async ({ page }) => {
  await page.goto(URL);
  const others = ['inference/prefill-decode', 'inference/sampling-strategies', 'inference/constrained-decoding'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/speculative-decoding/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
});

test('the inference module lists speculative-decoding tenth, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(7, 10)).toEqual(['sampling-strategies', 'constrained-decoding', 'speculative-decoding']);
  await expect(page.locator('article[data-topic="speculative-decoding"]')).toContainText('6 道面试题 · 含手撕');
});
```

柱是一组 `g.sdx__tokens[data-hl="tokens"]`、折线是一组 `g.sdx__speedup[data-hl="speedup"]`，高亮时各算 1 个，加上读数那一行和代码一行是 3 个；接受率只有读数那一行，是 2 个。折线细、圈是空心的，指针要落在透明的命中线和圈的描边上，`pointAt` 先用 `elementFromPoint` 确认那一点最上面的就是它。滑块对齐的测试只比排在同一栏的滑块（电脑上三个滑块排成两栏，第 1、3 个在同一栏）。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/speculative-decoding.spec.ts`
Expected：`71 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/inference/speculative-decoding.mdx`：

```mdx
---
title: 投机解码：draft–verify 与无损的拒绝采样
module: inference
order: 10
summary: 'decode 每一步受显存带宽限制，目标模型一次前向算几个位置和算一个差不多快。投机解码让便宜的草稿模型先写 γ 个 token，目标模型一次前向把它们验证一遍：按 min(1, p/q) 的概率逐个接受，第一个被拒的位置从残差 max(0, p − q) 重采，全部接受再多采一个，写出的 token 和直接从目标模型采样同分布。每轮写出几个 token 取决于接受率，加速还要扣掉草稿模型花的时间；只有精确的拒绝采样无损，batch 大时验证也不再免费'
keyPoints:
  - '为什么能快：decode 每一步读一遍权重和 KV，batch 小时受显存带宽限制；目标模型把 $\gamma$ 个草稿位置和后面一个位置放进同一次前向，读的权重不变，用时和写一个 token 差不多（Chen 等，2302.01318 §4.1）。每轮至少写出 1 个 token，所以目标模型串行调用的次数不会多于逐个解码'
  - '规则：草稿 token $x$ 以概率 $\min(1, p(x)/q(x))$ 接受（$p$ 是目标模型的分布，$q$ 是草稿模型的），被拒就从 $\max(0, p - q)$ 归一化以后的残差重采，后面的草稿作废；全部接受时从目标模型多采一个。写出的分布恰好是 $p$（Leviathan 等，2211.17192 附录 A.1）。greedy 是特例，草稿等于目标的 argmax 就接受'
  - '接受率和接受长度：一个位置的接受率 $\beta = \sum_x \min(p(x), q(x))$，等于 1 减去 $p$、$q$ 的总变差距离。假设每个位置都以概率 $\alpha$ 接受、相互独立，每轮平均写出 $\tau = (1 - \alpha^{\gamma+1})/(1 - \alpha)$ 个 token，算上目标模型自己写的那一个'
  - '加速：草稿模型跑一次的时间是目标模型的 $c$ 倍，再假设目标模型验证 $\gamma + 1$ 个位置不多花时间，加速是 $\tau/(\gamma c + 1)$（2211.17192 定理 3.8）。$\alpha > c$ 时 $\gamma = 1$ 就有加速，$\alpha \le c$ 时不投机更好；$c > 0$ 时有一个最好的 $\gamma$'
  - '只有精确的拒绝采样（和按同样规则验证一棵候选树的做法）无损，SpecDec（2203.16487）那样「草稿在目标的前几名里就接受」的规则不是。batch 大时验证 $\gamma + 1$ 个位置不再免费；上下文很长时读 KV 占大头，MagicDec（2408.11049）在大 batch 下仍测到加速'
stats:
  - { value: "1 − 总变差距离", label: "一个位置上草稿 token 被接受的概率 β = Σ min(p, q)：两个分布一样时是 1，没有重叠时是 0（2211.17192 定理 3.5）" }
  - { value: "3.69 倍 / 1.63 倍", label: "2211.17192 表 1：接受率 0.8、草稿长度 5、草稿的成本当作 0 时，按公式算的加速和算术运算量的增加（不是实测）" }
  - { value: "2.51 倍", label: "MagicDec（2408.11049 v5）：Llama-3.1-8B 用压缩过的自己的 KV 当草稿，8 块 H100、10 万 token 的上下文、batch 41、greedy，相对逐个解码（这篇论文的最大值）" }
questions:
  - id: spec-dec-why
    type: 概念
    q: 投机解码为什么能让 decode 变快？目标模型一次验证好几个草稿 token，为什么用时和写一个 token 差不多？什么时候这一点不成立，代价又是什么？
    a: |
      **为什么快。** decode 每一步每个请求只写一个 token，却要读一遍全部权重和这个请求的 KV；batch 小时这一步受显存带宽限制，算力大半闲着（见「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页）。投机解码让便宜的草稿模型先自回归地写 $\gamma$ 个 token，目标模型再把这 $\gamma$ 个位置和后面一个位置放进同一次前向。线性层的输入从 1 行变成 $\gamma + 1$ 行，读的权重不变，算术强度约乘 $\gamma + 1$，只要还低于 GPU 的拐点，用时几乎不变；attention 读的也是同一份 KV。Chen 等（2302.01318 §4.1）的说法是，草稿长度 $K$ 小时线性层受显存带宽限制，KV cache 的大小不随 $K$ 变，attention 这部分几乎没有差别（他们的 $K$ 就是本页的 $\gamma$）。

      **为什么不会更慢（按目标模型的调用算）。** 每轮至少写出 1 个 token：第一个被拒的位置由目标模型从残差分布重采，全部接受时目标模型在后面一个位置再采一个。所以目标模型串行调用的次数不会多于逐个解码（2211.17192 §2.1）。墙钟时间还要加上草稿模型的时间，见本页的图和「推导」一节。

      **什么时候不成立。**

      - **batch 大。** decode 已经接近受算力限制时，算 $\gamma + 1$ 个位置的时间接近 $\gamma + 1$ 倍，验证不再免费。MagicDec（2408.11049 式 (2)）把这一项写成验证和解码一步的时间比 $T_V(\gamma)/T_T$，它随 batch 变大。上下文很长时情况又不同，见下面讲草稿长度的那道题。
      - **草稿不便宜或猜不准。** 草稿的相对时间 $c$ 大、接受率 $\alpha$ 低时，草稿花的时间抵不上多写的 token；$\alpha \le c$ 时 $\gamma$ 取多少都不比逐个解码快（「推导」一节）。

      **代价。** 多算的是被拒的那些位置。2211.17192 表 1 按公式算（草稿的成本当作 0）：$\alpha = 0.8$、$\gamma = 5$ 时加速 3.69 倍，总的算术运算量是逐个解码的 1.63 倍；论文 §6 也说，没有多余算力的配置用这个方法没有好处。显存里还要多放一个草稿模型和它的 KV cache。

      **追问：它改善的是哪个指标？** 每个输出 token 的时间（TPOT）。TTFT 基本不变：prefill 还是目标模型把提示算一遍，草稿模型也要 prefill 同一个提示，多花一点时间。
  - id: spec-dec-lossless
    type: 概念
    q: 验证的规则是什么？为什么写出的 token 和直接从目标模型采样同分布？greedy 时规则变成什么？哪些「放宽」的验证不再无损？
    a: |
      **规则（2211.17192 算法 1，2302.01318 算法 2）。** 目标模型的分布记 $p$，草稿模型的记 $q$。从左到右看草稿 token $x$，以概率 $\min(1, p(x)/q(x))$ 接受；被拒就从残差 $\max(0, p - q)$ 归一化以后的分布采一个 token 代替它，后面的草稿全部作废。$\gamma$ 个都接受时，从目标模型在后面一个位置的分布再采一个。Chen 等（2302.01318）的字母和这里相反，$q$ 是目标、$p$ 是草稿。

      **为什么同分布。** 先看一个位置。记 $m(x) = \min(p(x), q(x))$，接受的总概率 $\beta = \sum_x m(x)$。草稿写出 $x$ 并被接受的概率是 $q(x)\min(1, p(x)/q(x)) = m(x)$；被拒的概率是 $1 - \beta$，这时从残差采到 $x$ 的概率是 $(p(x) - m(x))/(1 - \beta)$。两项相加正好是 $p(x)$（2211.17192 附录 A.1，2302.01318 的定理 1）。两篇论文都只证了一个位置。多个位置时，被接受的前缀和逐个采样同分布，下一个位置在这个前缀上又是同样的论证；被拒以后，后面的草稿是接在被拒的 token 后面写的，前缀已经变了，所以要作废。

      **greedy。** 温度 0 时 $p$、$q$ 都是 argmax 上的 one-hot。草稿等于目标的 argmax 时 $p(x)/q(x) = 1$，一定接受；否则 $p(x) = 0$，一定被拒，残差就是 $p$ 本身，于是写下目标的 argmax。输出和目标模型的 greedy 解码逐 token 相同。Leviathan 等（§2.2）把 argmax、top-k、温度都看成「先把分布改好，再标准采样」，验证时目标一侧用改过的分布，草稿一侧用它实际采样的分布。温度和截断见「采样策略：temperature、top-k、top-p 与 min-p」那一页。

      **数值上的无损。** Chen 等写的是「在硬件的数值精度内」保持目标的分布。投机和逐个解码的计算图不同、随机数的用法也不同，即使 greedy，某一步的 logits 差一点就可能选出别的 token，之后整段都不一样，所以只能指望同分布，不能指望逐字相同（2302.01318 §6.1）。

      **不再无损的放宽。**

      - **SpecDec（2203.16487 v6 §3.2）的 Spec-Verification。** 草稿 token 只要在目标模型的前 3 名里、对数似然离第一名不超过 1.0 就接受。输出和目标模型的 greedy 结果不一样，按 `BLEU` 算的一致程度是 86.52（表 6）；论文仍然说「lossless」，指的是生成质量没掉。
      - **Leviathan 等附录 A.5 的 lenience。** 把接受的门槛按一个系数放松，换更高的接受率；论文其余的实验都用最严格的版本。
      - **候选树也可以无损。** SpecInfer（2305.09781）一次验证一棵候选树，采样时逐个试子节点，每被拒一次就把目标的分布换成残差再试下一个（多步投机采样，证明在 v2 的附录 A）。

      **追问：一个位置上的接受率最高能到多少？** $\beta = \sum_x \min(p(x), q(x)) = 1 - \mathrm{TV}(p, q)$，$\mathrm{TV}$ 是总变差距离。只用一个草稿、又要求输出严格服从 $p$ 时，「输出等于草稿」的概率最大也就是 $1 - \mathrm{TV}(p, q)$（概率论里的耦合不等式，不是这两篇论文的话），所以这个规则在单个位置上已经是最好的。
  - id: spec-dec-calc
    type: 计算
    q: 词表只有 3 个 token，目标模型的分布 $p = (0.5, 0.3, 0.2)$，草稿模型的 $q = (0.2, 0.5, 0.3)$。草稿写出每个 token 时被接受的概率是多少？一个位置的接受率 $\beta$ 呢？被拒以后从什么分布重采，写出的 token 服从什么分布？假设每个位置的接受率都是 $\beta$、相互独立，草稿长度 $\gamma = 3$ 时每轮平均写出几个 token？草稿模型的相对时间 $c = 0.1$ 时加速多少，$\gamma$ 取几最好？
    a: |
      **接受的概率。** 第 1 个 token 的 $q = 0.2 \le p = 0.5$，一定接受；第 2 个是 $0.3/0.5 = 0.6$，第 3 个是 $0.2/0.3 \approx 0.667$。按草稿写出它们的概率加权，$\beta = 0.2 \times 1 + 0.5 \times 0.6 + 0.3 \times 2/3 = 0.7$，也就是 $\sum_x \min(p(x), q(x)) = 0.2 + 0.3 + 0.2$。总变差距离是 $\frac{1}{2}(0.3 + 0.2 + 0.1) = 0.3$，$1 - 0.3$ 也是 0.7。

      **残差和写出的分布。** $\max(0, p - q) = (0.3, 0, 0)$，归一化以后是 $(1, 0, 0)$，被拒以后一定写第 1 个 token。写出第 1 个 token 的概率是 $0.2 + 0.3 \times 1 = 0.5$（接受来的加上被拒以后重采的），第 2 个是 $0.5 \times 0.6 = 0.3$，第 3 个是 $0.3 \times 2/3 = 0.2$，正好是 $p$。

      **每轮写出的 token 数。** $\tau = 1 + 0.7 + 0.7^2 + 0.7^3 = (1 - 0.7^4)/(1 - 0.7) \approx 2.53$。其中被接受的草稿平均 1.53 个，另外 1 个是目标模型写的（被拒时重采的，或全部接受时多写的）。$\beta = 0.7$ 是每个位置的接受率，$\tau = 2.53$ 是每轮的接受长度，两者不要混；有的论文报的接受长度不算目标模型写的那一个，比较数字时先看定义。

      **加速。** 以目标模型一次前向为 1，一轮的时间是 $\gamma c + 1 = 1.3$（还假设目标模型验证 4 个位置和写 1 个一样快），加速约 $2.53/1.3 \approx 1.95$ 倍。$\gamma = 3, 4, 5, 6$ 时依次约 1.95、1.98、1.96、1.91 倍，$\gamma$ 更小时更低，最好的是 $\gamma = 4$。在本页的图上把接受率调到 0.70、草稿长度调到 3、草稿的相对时间调到 0.10，读数就是这几个数（最好的 $\gamma = 4$，加速 1.98）。

      **这个估算什么时候准。** 只有每个位置的 $p$、$q$ 都是这一对时，接受才严格相互独立、概率都是 0.7，本页「手撕」的测试就是这样检验公式的。真实模型的接受率随位置和内容变，相邻位置之间也相关；2211.17192 附录 A.3 把理论和实测的差距部分归因于这个假设。
  - id: spec-dec-gamma
    type: 开放
    q: 草稿长度 $\gamma$ 怎么选？为什么 batch 大了投机解码的收益变小，上下文很长时又可能变大？线上系统怎么处理？
    a: |
      **按公式。** 草稿不花时间（$c = 0$）时加速就是 $\tau$，随 $\gamma$ 单调增，上限是 $1/(1 - \alpha)$（2211.17192 §3.6），越长越好。$c > 0$ 时分母随 $\gamma$ 线性增长、分子有上限，所以有一个最好的 $\gamma$，论文的图 3 画的就是它随 $\alpha$、$c$ 的变化，本页的图也能拖出来。接受率高的内容（代码、照抄输入）可以写长一些，低的写短一些；$\alpha \le c$ 时干脆不投机。

      **按实测。** 公式假设接受率处处相同、相互独立，验证也不多花时间。Chen 等（2302.01318 §6.3、图 1）在 `Chinchilla` 上看到，加速随 $K$ 增大先趋平甚至下降，XSum 加 nucleus 采样时 $K = 3$ 的延迟最低；$K$ 大时整段生成时间的方差也变大，在意 P90、P99 延迟时是个问题。

      **batch 大时收益变小。** 逐个解码在 batch 大时已经接近受算力限制，验证 $\gamma + 1$ 个位置的计算接近 $\gamma + 1$ 倍，被拒的位置算了也白算，还占了别的请求能用的算力。MagicDec（2408.11049 式 (2)）把 Leviathan 公式里的「1」换成验证和解码一步的时间比 $T_V(\gamma)/T_T$，这一项随 batch 增大。SpecInfer（2305.09781 §6.2）也说 batch 越大，它相对现有系统的提升越小。Lookahead decoding（2402.02057 §5.5）在 7B 模型上每步要多算 120 倍的 FLOPs，作者说在受算力限制的环境（比如 batch 大）里可能变慢。

      **上下文很长时又变大。** 上下文长时每一步主要在读 KV，而验证和解码读的是同一份 KV，这部分时间被 $\gamma + 1$ 个位置分摊，即使 batch 大，验证也又变得划算（MagicDec v5 §3.2）。它的草稿是目标模型自己，只读压缩过的一小份 KV（StreamingLLM 那样的窗口，或 SnapKV），草稿的成本不随上下文变长。在 8 块 H100、`Llama-3.1-8B`、`RULER` 的 `CWE` 任务、10 万 token 的上下文、batch 41、$\gamma = 11$、greedy 时，比逐个解码快 2.51 倍（表 2），是这篇论文的最大值。上下文短于一个临界长度时反过来：8 块 A100 上 `Llama-3.1-8B`、上下文 4000、batch 32 到 256，投机解码只有逐个解码的 0.76 到 0.90 倍（表 3）。

      **线上。** 不固定一个 $\gamma$，按每个请求、每一步的负载决定验证多长：负载轻时多投机，batch 满了少投机或不投机。

      **追问：DeepSeek 线上怎么定验证的长度？** 2026 年的 DSpark（2607.05147，只看了摘要）按估计的「前缀还没被拒」的概率和引擎的吞吐曲线，给每个请求定验证多长；部署在 `DeepSeek-V4` 的线上服务里，和原来的 `MTP-1` 相比，吞吐相同时每个用户的生成速度提高 60% 到 85%。
  - id: spec-dec-compare
    type: 对比
    q: 对照本页「图示」一节，比较两种草稿：一个小草稿模型（假设 $\alpha = 0.8$、$c = 0.1$），和从提示、历史输出里查 n-gram 的草稿（不跑模型，$c$ 取 0；假设照抄输入多的任务上 $\alpha = 0.95$，普通对话上 $\alpha = 0.5$）。每轮写出几个 token，加速多少，草稿该写多长？图里没算进去的成本是什么？
    a: |
      **图上的数（$\alpha$、$c$ 是假设的，示意）。**

      - **小草稿模型（$\alpha = 0.8$、$c = 0.1$，图的默认值）。** $\gamma = 4$ 时每轮平均写出 3.36 个 token，加速 2.40 倍；最好的是 $\gamma = 6$，2.47 倍。再写长，草稿花的时间比多接受的 token 涨得快。
      - **查 n-gram，照抄输入多（$\alpha = 0.95$、$c = 0$）。** $\gamma = 8$ 时每轮 7.40 个，加速也是 7.40 倍（$c = 0$ 时两者相等），而且还在涨，上限是 $1/(1 - \alpha) = 20$；草稿不花时间，越长越好。
      - **查 n-gram，普通对话（$\alpha = 0.5$、$c = 0$）。** $\gamma = 8$ 时每轮 2.00 个，上限是 2。

      **图里没算进去的。** 图假设验证 $\gamma + 1$ 个位置和写 1 个一样快，所以查 n-gram 在对话上看起来也有 2 倍。实际上对话里常常查不到匹配，根本交不出草稿；batch 大时，验证一段多半会被拒的长草稿，要占别的请求能用的算力（见上面讲草稿长度的那道题）。草稿模型那边要多占显存、和目标模型用同一个词表，接受率还要靠训练提高。Online Speculative Decoding（2310.07177 v4）用线上请求里目标模型的分布定期蒸馏草稿（实验里每 8 个请求更新一次）。离线蒸馏两个 epoch，接受率比没蒸馏时高 0.10 到 0.65（表 1）；在单块 A100、llama.cpp、batch 1 上，四个数据集比逐个解码快 1.42 到 2.17 倍（表 3，最高的是 `TinyLlama-1.1B` 配 `Vicuna-33B`、在 Spider 上）。

      **不用草稿模型的几种。**

      - **Lookahead decoding（2402.02057）。** 没有草稿模型，用同一个模型的 Jacobi 迭代并行产出 n-gram 放进池子，在同一次前向里验证；greedy 和采样都保持分布（附录 B）。`LLaMA-2-chat-7B`、A100、batch 1、greedy 时，在 `MT-Bench` 上比开了 FlashAttention 的逐个解码快 1.8 倍；代价是每步多算很多 FLOPs。
      - **SuffixDecoding（2411.04975 v3）。** 用后缀树缓存提示和以前的输出，在 CPU 上查，每个草稿 token 约 20 微秒，匹配越长草稿写得越长。它针对 agent 那类重复的负载：`Llama-3.1-8B-Instruct`、单块 H100、batch 1 时，在不公开的 `AgenticSQL` 上比逐个解码快 5.3 倍；在普通的 Spec-Bench 上，单用它不如 `EAGLE-2`、`EAGLE-3` 和 Token Recycling。
      - **固定格式。** 输出有固定格式时，语法只允许一种写法的一段连验证都不用，直接拼上（jump-forward，见「Constrained decoding 与结构化输出」那一页）。

      **追问：两种草稿能不能一起用？** 下面两篇是 2026 年的，只看了摘要。Hybrid Spark（2611.05611，两位作者）每一步同时跑模型草稿和 n-gram 草稿，给每个请求挑更好的一条；价格是「这个验证槽位在 batch 里别处能挣到的 goodput」，把两种草稿放到同一个尺度上。在 vLLM 里用 DSpark 加 n-gram，代码编辑上 batch 4 时输出吞吐是只用 DSpark 的 1.10 到 1.62 倍，batch 128 时 1.04 到 1.27 倍，温度约 0 的对话上 0.97 到 1.01 倍。改错任务几乎是照抄输入，2612.01605（两位作者）在英、德、乌克兰语的文档级数据上，从提示里取草稿在 batch 1 时快 12.24 倍，而草稿模型的基线在 60 个配置里有 53 个比逐个解码还慢。

      **追问：草稿模型该用什么目标训练？** 采样验证的接受率是 $\sum_x \min(p(x), q(x)) = 1 - \mathrm{TV}(p, q)$，所以直接优化总变差距离比 KL 更对路（这个等式是推导）。2026 年的 2609.24150（只看了摘要）为 greedy 验证推导了期望接受长度的损失，为采样验证用考虑前后位置依赖的窗口总变差损失，摘要说在多种目标和草稿模型上都比 KL 训练得到的接受长度更长。
  - id: spec-dec-code
    type: 手撕
    q: 用 NumPy 实现投机采样的一轮：给定目标模型和草稿模型（输入前缀，输出下一个 token 的分布），草稿写 $\gamma$ 个，目标模型验证，返回这一轮写出的 token。怎样测试它是无损的？
    a: |
      **实现（本页「手撕」一节的代码）。**

      1. `residual_distribution(p, q)`：`max(0, p - q)` 归一化。
      2. `verify`：从左到右，`rng.random() < min(1, p[x] / q[x])` 就接受，否则从残差采一个、立刻返回；全部接受时从最后一行再采一个。
      3. `speculative_step`：草稿模型自回归地采 $\gamma$ 个，记下每一步的 $q$；目标模型在「前缀加前 $i$ 个草稿」（$i = 0, \dots, \gamma$）上的 $\gamma + 1$ 行分布，真实系统里是一次前向。

      **容易错的地方。**

      - 接受的门槛写成「草稿是不是 $p$ 的 argmax」：那是 greedy 验证，采样时输出分布就错了。
      - 写反成 $\min(1, q/p)$：Chen 等的论文里字母是反的，照抄要小心。
      - 被拒以后直接从 $p$ 采、不减去 $q$：接受的那部分概率算了两遍。
      - 被拒以后没停，接着验证后面的草稿：它们是接在被拒的 token 后面写的。
      - 目标模型的行错开一位：第 $i$ 个草稿要用「前缀加前 $i - 1$ 个草稿」上的分布验证。
      - 忘了全部接受时多采的那一个：分布不错，但每轮少写一个 token。

      **怎么测。**

      - **一个位置。** $p$、$q$ 固定，重复两万次，写出的 token 的频率接近 $p$，接受的比例接近 $\sum_x \min(p(x), q(x))$。
      - **整段。** 用前缀作种子的随机小模型当目标和草稿（两者的分布差得远），固定种子跑两万次、每次写 3 个 token，27 种序列的频率和目标模型逐个采样的精确概率比，总变差距离小于 0.03。把接受规则换成 greedy、残差换成 $p$、被拒以后不停，这个测试都会失败。
      - **特例。** 草稿等于目标时每轮写出 $\gamma + 1$ 个；草稿总猜错时每轮写 1 个、全是目标的 token；两个模型都 greedy 时，输出和目标模型的 greedy 解码逐 token 相同。
      - **公式。** $p$、$q$ 不随前缀变时接受严格相互独立，每轮平均写出的个数接近 $(1 - \alpha^{\gamma+1})/(1 - \alpha)$。
related:
  - prefill-decode
  - sampling-strategies
  - constrained-decoding
papers:
  - { title: "Speculative Decoding: Exploiting Speculative Execution for Accelerating Seq2seq Generation", arxiv: "2203.16487", year: 2022 }
  - { title: "Fast Inference from Transformers via Speculative Decoding", arxiv: "2211.17192", year: 2022 }
  - { title: "Accelerating Large Language Model Decoding with Speculative Sampling", arxiv: "2302.01318", year: 2023 }
  - { title: "SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification", arxiv: "2305.09781", year: 2023 }
  - { title: "Online Speculative Decoding", arxiv: "2310.07177", year: 2023 }
  - { title: "Break the Sequential Dependency of LLM Inference Using Lookahead Decoding", arxiv: "2402.02057", year: 2024 }
  - { title: "MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding", arxiv: "2408.11049", year: 2024 }
  - { title: "SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications", arxiv: "2411.04975", year: 2024 }
  - { title: "DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation", arxiv: "2607.05147", year: 2026 }
  - { title: "Acceptance-Aware Draft Model Training for Speculative Decoding", arxiv: "2609.24150", year: 2026 }
  - { title: "Hybrid Spark: Adaptive Speculative Decoding That Lets the Content Choose the Drafter", arxiv: "2611.05611", year: 2026 }
  - { title: "Prompt-Based Speculative Decoding for Grammatical Error Correction", arxiv: "2612.01605", year: 2026 }
reviewed: false
updated: 2026-12-17
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import SpecDecodeExplorer from '@/components/viz/SpecDecodeExplorer';

## 直觉

LLM 逐个 token 解码，每写一个都要把整个模型跑一遍；batch 小时这一步的时间几乎都花在读权重上，多算几个位置不怎么加时间。投机解码让一个便宜的草稿模型先往后猜 $\gamma$ 个 token，目标模型一次前向把它们全部检查一遍。猜对的直接收下，第一个猜错的地方由目标模型改写，后面的作废。猜得越准，目标模型跑一次写出的 token 越多。

关键是怎么检查。如果只看草稿是不是目标模型的 greedy 选择，采样时输出就变了；按拒绝采样的规则接受和改写，写出的 token 和直接从目标模型采样同分布。

<mark>草稿模型猜，目标模型一次前向验证。按 $\min(1, p/q)$ 接受、被拒从残差 $\max(0, p - q)$ 重采，输出分布不变；加速取决于接受率、草稿长度和草稿模型的成本，batch 小、受显存带宽限制时最划算。</mark>

## 图示

<SpecDecodeExplorer client:visible />

三个滑块是接受率 $\alpha$、草稿长度 $\gamma$ 和草稿模型的相对时间 $c$（草稿模型跑一次的时间除以目标模型跑一次的时间）。柱是每轮平均写出的 token 数 $\tau$，折线是相对逐个解码的加速，圈是加速最大的 $\gamma$。公式在「推导」一节，假设每个位置的接受相互独立、目标模型验证 $\gamma + 1$ 个位置和写 1 个一样快。电脑上把鼠标移到柱、折线、圈或读数上（手机上点一下），「手撕」里对应的一行一起高亮。

## 推导

**一个位置。** 目标模型在这个位置的分布是 $p$，草稿模型的是 $q$，草稿写了 $x \sim q$，以概率 $\min(1, p(x)/q(x))$ 接受。记 $m(x) = \min(p(x), q(x))$、$\beta = \sum_x m(x)$，被拒以后从残差分布采：

$$
p'(x) = \frac{\max(0,\, p(x) - q(x))}{1 - \beta}
$$

分母就是 $\sum_u \max(0, p(u) - q(u))$。写出 $x$ 的概率是两项之和：

$$
\Pr[X = x] = m(x) + (1 - \beta)\, p'(x)
$$

第一项是草稿写出 $x$ 并被接受，$q(x)\min(1, p(x)/q(x)) = m(x)$；第二项是被拒（概率 $1 - \beta$）以后从残差采到 $x$，而 $(1 - \beta)\, p'(x) = \max(0, p(x) - q(x)) = p(x) - m(x)$。两项相加正好是 $p(x)$，所以每个位置写出的 token 都服从 $p$（2211.17192 附录 A.1）。$\beta$ 就是这个位置的接受率，等于 1 减去 $p$、$q$ 的总变差距离。

**一轮。** 草稿模型自回归地写 $x_1, \dots, x_\gamma$；目标模型一次前向算出 $\gamma + 1$ 个位置的分布 $p_1, \dots, p_{\gamma+1}$，第 $i$ 个位置的条件是前缀加 $x_1, \dots, x_{i-1}$。从 $i = 1$ 起逐个按上面的规则验证，第一个被拒的位置写下从残差采的 token，这一轮结束；$\gamma$ 个都接受时从 $p_{\gamma+1}$ 再采一个。被接受的前缀和逐个采样同分布，每个位置又是同样的论证，所以整轮同分布；每轮写出 1 到 $\gamma + 1$ 个 token。

**接受长度。** 假设每个位置的接受率都是 $\alpha$、相互独立（2211.17192 §3.1 的简化假设），被接受的草稿数是截断在 $\gamma$ 的几何分布，每轮写出的 token 数的期望是

$$
\tau = \sum_{i=0}^{\gamma} \alpha^i = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}
$$

这里算上了目标模型自己写的那一个。本页把 $\alpha$ 叫接受率（每个位置），$\tau$ 叫接受长度（每轮），有的论文报的接受长度不算目标模型写的那个。

**加速。** 草稿模型跑一次的时间是目标模型的 $c$ 倍。再假设目标模型并行算 $\gamma + 1$ 个位置不多花时间（§3.3），以目标模型一次前向为 1，一轮的时间是 $\gamma c + 1$，相对逐个解码的加速（定理 3.8）是

$$
S(\gamma) = \frac{\tau}{\gamma c + 1} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)}
$$

$c = 0$ 时 $S$ 随 $\gamma$ 单调增，上限是 $1/(1 - \alpha)$；$c > 0$ 时有一个最好的整数 $\gamma$，按数值找（§3.5）。$\gamma = 1$ 时 $S = (1 + \alpha)/(1 + c)$，所以 $\alpha > c$ 就一定有加速（推论 3.9）。反过来，$\alpha \le c$ 时 $\sum_{i=0}^{\gamma} \alpha^i \le 1 + \gamma\alpha \le 1 + \gamma c$，任何 $\gamma$ 都不比逐个解码快。

<Callout type="warn">
无损只在精确的拒绝采样下成立，按同样规则验证一棵候选树的做法也算（如 SpecInfer 的多步投机采样）。只看草稿是不是目标 argmax 的 greedy 验证，greedy 解码时无损，采样时会改变输出分布；SpecDec（2203.16487）那样「草稿在目标的前几名里就接受」的放宽规则，换来更高的接受率，输出也不再是目标模型的。上面的期望和加速还依赖两个假设，各位置的接受相互独立、验证 $\gamma + 1$ 个位置不多花时间；batch 大时后一条不成立。
</Callout>

## 手撕

NumPy：`residual_distribution` 算残差分布，`verify` 按 $\min(1, p/q)$ 逐个接受、被拒从残差重采、全部接受再多采一个，`speculative_step` 把草稿模型和目标模型串成一轮，`generate` 一轮一轮写到 $n$ 个 token；`acceptance_rate`、`expected_tokens`、`speedup` 和 `best_gamma` 是「推导」一节的公式，和本页的图同一套。测试检查一个位置和整段序列写出的 token 都服从目标分布（固定种子、大量采样）、草稿等于目标时全部接受、两个模型都 greedy 时和目标的 greedy 解码逐 token 相同，以及接受相互独立时每轮平均写出的个数接近公式。

<AnnotatedCode src="inference/speculative_decoding.py" region="main" />
```

页面里的数（Design decision 5、9）：图的读数、`spec-dec-calc` 和 `spec-dec-compare` 里的 τ、加速和最好的 γ 都按公式精确算出（计划作者算的）；`spec-dec-compare` 里查 n-gram 的 α 是假设的，题干和答案都写了。论文的数见「核对过的数字」：2211.17192 写 v2（表 1 的 3.69 倍和 1.63 倍是按公式、c 和 ĉ 都取 0 算的；推论 3.9 只说了「α > c 就有加速」这一个方向，反方向 $\sum\alpha^i \le 1 + \gamma\alpha \le 1 + \gamma c$ 是计划作者推的）；2302.01318 只有 v1，字母和 Leviathan 相反；2203.16487 写 v6（v1 到 v4 叫 Generalized Aggressive Decoding，Spec-Verification 的 β = 3、τ = 1.0 在 §4.3.2，86.52 在表 6）；MagicDec 写 v5（2.51 倍是表 2 的一行，v3 的摘要是另一组数）；Online Speculative Decoding 写 v4（0.10 到 0.65 是表 1 的离线蒸馏，1.42 到 2.17 倍是表 3）；SpecInfer 写 v4 的标题，多步投机采样的证明在 v2 的附录 A；Lookahead decoding 只有 v1；SuffixDecoding 写 v3（v1 的标题和数都不同）。2026 年 6 月以后的四篇（2607.05147、2609.24150、2611.05611、2612.01605）只在以「**追问」开头的段落里（D36），而且只看了摘要。

本页的对比题 `spec-dec-compare` 比的是图里拖得出来的三组设置（小草稿模型、照抄输入时的 n-gram、对话时的 n-gram），是 Explorable 页的对比题，交给用户在这一批里一起看（Design decision 1、E12）。

- [ ] **Step 9: prefill-decode 的半句和 `related`（8a 的页），它的 spec**

`src/content/topics/inference/prefill-decode.mdx`，`prefill-code` 答案里讲 mask 的那一条：

原文：

```markdown
（比如投机解码的验证）
```

改成：

```markdown
（比如投机解码的验证，见「投机解码：draft–verify 与无损的拒绝采样」那一页）
```

`src/content/topics/inference/prefill-decode.mdx`，`related`（8b 页面，执行前要复核，这一行是 8b 的 Task 8 加的）：

原文：

```yaml
  - pd-disaggregation
papers:
```

改成：

```yaml
  - pd-disaggregation
  - speculative-decoding
papers:
```

`tests/e2e/prefill-decode.spec.ts`，`#related a` 的个数（8b 页面，执行前要复核，8b 把它从 2 改成了 4）：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(4);
```

改成：

```ts
  await expect(page.locator('#related a')).toHaveCount(5);
```

- [ ] **Step 10: sampling-strategies 和 constrained-decoding 的半句和 `related`，它们的 spec**

`src/content/topics/inference/sampling-strategies.mdx`，「推导」一节「和投机解码的关系」那一段：

原文：

```markdown
只是两个分布差得越远，草稿被接受得越少。
```

改成：

```markdown
只是两个分布差得越远，草稿被接受得越少（规则和证明见「投机解码：draft–verify 与无损的拒绝采样」那一页）。
```

`src/content/topics/inference/sampling-strategies.mdx`，`related`：

原文：

```yaml
related:
  - self-consistency
  - constrained-decoding
```

改成：

```yaml
related:
  - self-consistency
  - constrained-decoding
  - speculative-decoding
```

`tests/e2e/sampling-strategies.spec.ts`，指过来的页：

原文：

```ts
test('self-consistency and constrained-decoding point here and back', async ({ page }) => {
  await page.goto(URL);
  const others = ['reasoning/self-consistency', 'inference/constrained-decoding'];
```

改成：

```ts
test('self-consistency, constrained-decoding and speculative-decoding point here and back', async ({ page }) => {
  await page.goto(URL);
  const others = ['reasoning/self-consistency', 'inference/constrained-decoding', 'inference/speculative-decoding'];
```

`src/content/topics/inference/constrained-decoding.mdx`，`constrained-quality` 答案里 Grammar-as-a-Drafter 那段追问的最后一句：

原文：

```markdown
所以它不是无损的。
```

改成：

```markdown
所以它不是无损的（投机解码什么时候无损，见「投机解码：draft–verify 与无损的拒绝采样」那一页）。
```

`src/content/topics/inference/constrained-decoding.mdx`，`related`：

原文：

```yaml
related:
  - sampling-strategies
papers:
```

改成：

```yaml
related:
  - sampling-strategies
  - speculative-decoding
papers:
```

`tests/e2e/constrained-decoding.spec.ts`，指过来的页：

原文：

```ts
test('the glossary sends JSON here; sampling-strategies points here and back', async ({ page }) => {
```

改成：

```ts
test('the glossary sends JSON here; sampling-strategies and speculative-decoding point here and back', async ({ page }) => {
```

`tests/e2e/constrained-decoding.spec.ts`，同一个测试：

原文：

```ts
  const others = ['inference/sampling-strategies'];
```

改成：

```ts
  const others = ['inference/sampling-strategies', 'inference/speculative-decoding'];
```

- [ ] **Step 11: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/speculative-decoding.spec.ts tests/e2e/sampling-strategies.spec.ts tests/e2e/constrained-decoding.spec.ts tests/e2e/prefill-decode.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts`
Expected：`72 page(s) built`；`198 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: README**

`README.md`，联动 key 清单，在「mlp-backprop 的计算图节点」前面（Task 4 加的 constrained-decoding 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
speculative-decoding 的 `accept`（接受率那一行读数和 `verify` 里按 min(1, p/q) 接受的一行）、`tokens`（柱、τ 那一行读数和 `expected_tokens` 的 return）、`speedup`（折线、加速那一行读数和 `speedup` 的 return）、`best`（圈、最好的 γ 那一行读数和 `best_gamma` 的 return）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」，在 `coding/mlp_backprop.py` 前面（Task 4 加的 `inference/constrained_decoding.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`inference/speculative_decoding.py`（残差分布、按 min(1, p/q) 逐个接受的验证、草稿模型和目标模型串成的一轮和一轮一轮写到 n 个 token、接受率、每轮平均写出的 token 数、加速和最好的草稿长度，NumPy；测试检查一个位置和整段序列写出的 token 服从目标分布（固定种子、大量采样，接受规则换成 greedy、残差换成目标分布、被拒以后不停都会让它失败）、草稿等于目标时全部接受、草稿总猜错时每轮写 1 个、两个模型都 greedy 时和目标的 greedy 解码逐 token 相同、接受相互独立时每轮平均写出的个数接近公式，以及 speculative-decoding 页的图里的数）、`coding/mlp_backprop.py`（NumPy
```

`pytest.ini` 不用改：这个解法不 import 别的目录。

- [ ] **Step 13: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  94 passed (94)`、`Tests  729 passed (729)`（本任务不加单元测试）；pytest `516 passed`；`72 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`965 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 96、对比 58、计算 54、开放 61、手撕 47，共 316 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/inference solutions/inference`
Expected：没有输出。

Run: `grep -nwE "FA2|FA3|IO|GEMM|GEMV|COW|DRAM|SM|TBT|ITL|EP|PD|SSD|LRU|RDMA|AFD|DP|PP|FSM|DFA|PDA|CFG|EOS|GCD|TPU|API|BPE|XML" src/content/topics/inference/speculative-decoding.mdx | grep -v "{ title:"`
Expected：没有输出。（本页的 `MTP-1`、`EAGLE-2`、`EAGLE-3`、`TPU` 只出现在反引号里，或者不出现；`TV` 只在公式里，写成 $\mathrm{TV}$。）

本页和改过的三页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
for f in src/content/topics/inference/speculative-decoding.mdx src/content/topics/inference/sampling-strategies.mdx src/content/topics/inference/constrained-decoding.mdx src/content/topics/inference/prefill-decode.mdx; do
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
done
```

Expected：四页各一行 `… [] [] True` 和一行 `[]`。本页答案里 2026 年 6 月以后的 id 只在四段追问里（`spec-dec-gamma` 一段、`spec-dec-compare` 两段，人工看一遍）。

- [ ] **Step 14: 量表格、公式和代码块**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/speculative-decoding/ inference/sampling-strategies/ inference/constrained-decoding/ inference/prefill-decode/; done
ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs inference/speculative-decoding/ inference/sampling-strategies/ inference/constrained-decoding/ inference/prefill-decode/
```

Expected：本页 1280 一行 `tables=[] displays=4 cut=0 minDisplaySlack=477`，390 一行 `pageOverflow=0 scrollingDisplays=0`；另外三页和改之前一样（sampling-strategies `minDisplaySlack=429`、constrained-decoding `454`、prefill-decode `492`，390 都是 `pageOverflow=0 scrollingDisplays=0`）；`pre-scroll` 的四个 `[1280]` 行都是 `scrollingPre=[] scrollingAc=[]`。演练时量到本页四个公式的余量（1280 / 390）：残差 $p'(x)$ 521 / 111、$\Pr[X = x]$ 477 / 67、$\tau$ 572 / 162、$S(\gamma)$ 478 / 68；答案里没有 display 公式。$\Pr[X = x]$ 那一行原来写到 `= p(x)`，390 上只剩 6px，删掉末尾、改在正文里说「两项相加正好是 $p(x)$」以后是 67px。数字差几个像素没关系，余量是负的才要改。

- [ ] **Step 15: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/inference/speculative-decoding/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗）：
- 图：横轴 γ = 1 到 8，8 根灰色的柱从左到右变高，γ = 4 那根是主色；折线从 1.64 左右升到 2.47 附近再略降，γ = 4 的点落在主色的柱上，是主色的点加一圈底色的描边；γ = 6 有一个警示色的圈；虚线在 1 的高度。读数四行：接受率 0.80，τ 3.36，一轮的时间 1.40、加速 2.40，最好的 γ = 6、加速 2.47。
- 拖滑块：接受率调到 0.70、草稿长度 3，读数是 τ 2.53、加速 1.95、最好的 γ = 4（1.98），和 `spec-dec-calc` 一致；接受率 0.50、相对时间 0.50 时读数末尾多了「（α 不大于 c，γ 取多少都不比逐个解码快）」。
- 鼠标移到柱上：柱、τ 那一行和「手撕」里 `expected_tokens` 的 return 一起高亮；移到折线上、圈上、读数上同理；移到接受率那一行，代码里 `if rng.random() < min(1.0, p[x] / q[x]):` 一行高亮。
- 电脑上三个滑块排成两栏，第 1、3 个的滑条左端对齐；390 宽时每个滑块是「名字和数一行、滑条一行」。
- `spec-dec-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。正文里 KV、LLM、TTFT、TPOT、GPU、CPU、KL 弹出说明。prefill-decode、sampling-strategies、constrained-decoding 三页各多了一句指过来，`related` 里多了本页。
- 390 宽：图缩到屏宽，横轴的数和读数不挤（「加速 τ / (γc + 1) = 2.40」那一行可以折到两行）；页面没有横向滚动，展开所有答案也没有。
- 暗色主题：主色的柱、警示色的圈、折线（`--text`，暗色下是浅色的线）和读数里的数字都看得清。
- 模块页 `/inference/` 第十张卡片写「6 道面试题 · 含手撕」；首页「推理优化」写「10 个知识点 · 53 题」，「手撕代码」写「53 个知识点 · 52 题」。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 16: 提交**

```bash
git add solutions/inference/speculative_decoding.py solutions/inference/test_speculative_decoding.py tests/e2e/speculative-decoding.spec.ts src/content/topics/inference/speculative-decoding.mdx src/content/topics/inference/prefill-decode.mdx tests/e2e/prefill-decode.spec.ts src/content/topics/inference/sampling-strategies.mdx tests/e2e/sampling-strategies.spec.ts src/content/topics/inference/constrained-decoding.mdx tests/e2e/constrained-decoding.spec.ts README.md
git commit -m "feat: speculative-decoding topic, the tenth page of the inference module, with why one target forward can verify several draft tokens, the rejection rule and the proof that the output keeps the target distribution, acceptance rate against acceptance length, the speedup with the draft cost and the best draft length, large batches and long contexts, and draft models against n-gram drafts, and the residual distribution, one speculative step and a distribution test in NumPy, tests and E2E; link it from prefill-decode, sampling-strategies and constrained-decoding"
```

---

### Task 7: medusa-eagle-mtp 的图（`DraftHeadsPanel`）

**推荐模型：** standard（四个静态面板，几何是固定的；候选树的编号规则要和 Task 8 的 Python 一致）

**Files:**
- Create: `src/lib/draft-heads.ts`、`src/components/viz/DraftHeadsPanel.tsx`、`tests/unit/draft-heads.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `dhx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Board`（`width`、`height`、`label`、`framed`）、`arrowHead(x1, y1, x2, y2, size)`（`src/lib/viz-layout.ts`，返回 `{ points, base }`）。页面里用 `<DraftHeadsPanel kind="draft" />` 等，放在 `Compare` 的 `ComparePanel` 里，静态，不加 `client:` 指令（Task 8）。
- Produces：
  - `src/lib/draft-heads.ts`：`DhKind`（`'draft' | 'medusa' | 'eagle' | 'mtp'`）、`DH_KINDS`、`DH_TARGET`（「很」，目标模型上一轮在位置 t+1 写出的 token）、`DH_TOP`（位置 t+2、t+3 的候选，`[['好', '热'], ['，', '啊']]`，示意）、`DH_SPEC`（每种做法的 `boxes`、`hidden`、`token`、`chain`、`carry`、`sizes`）、`candidateTree(sizes)`（返回每个节点的父节点，-1 是树根，按层编号）、`treeStats(parents)`（`{ nodes, paths }`）、`dhPasses(kind)`、`dhInput(kind)`、几何 `DH`（`W` 300、`H` 150）、`dhTokBottom(kind)`。
  - `src/components/viz/DraftHeadsPanel.tsx`：默认导出 `DraftHeadsPanel({ kind })`。`div.dhx[data-dhx]`，SVG 里草稿的两个框 `g.dhx__draft[data-hl="draft"]`、送进草稿的箭头 `g.dhx__input[data-hl="input"]`（`dhx__bus` 是隐状态的箭头，`dhx__feed` 是 token 的箭头）、后一个位置读前一个位置草稿的箭头 `g.dhx__chain[data-hl="chain"]`（Medusa 没有）、Medusa 候选之间的连线 `g.dhx__tree[data-hl="tree"]`（只有 Medusa 有，6 条 `line.dhx__edge`）；读数 `div.dhx__read` 里 3 行 `p.dhx__row`（`data-hl` 依次是 `input`、`chain`、`tree`），`b[data-v]` 是 `input`、`passes`、`paths`、`nodes`。
  - 联动 key：`draft`、`input`、`chain`、`tree`。Task 8 的维度表用 `draft`（「额外参数」一列）和 `chain`（「草稿自回归」一列），`medusa_eagle_mtp.py` 用 `tree`（`candidate_tree` 记下父节点的一行）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/draft-heads.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import DraftHeadsPanel from '../../src/components/viz/DraftHeadsPanel';
import { candidateTree, DH_KINDS, DH_SPEC, DH_TOP, dhInput, dhPasses, treeStats } from '../../src/lib/draft-heads';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const html = (k: (typeof DH_KINDS)[number]) => renderToStaticMarkup(<DraftHeadsPanel kind={k} />);
const v = (h: string, key: string) => h.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('draft-heads data', () => {
  it('the candidate tree combines every candidate of one level with every candidate of the next, numbered level by level', () => {
    expect(candidateTree([2, 2])).toEqual([-1, -1, 0, 0, 1, 1]);
    expect(candidateTree([1, 1])).toEqual([-1, 0]);
    expect(candidateTree([3])).toEqual([-1, -1, -1]);
    expect(candidateTree([2, 1, 2])).toEqual([-1, -1, 0, 1, 2, 2, 3, 3]);
    expect(candidateTree([])).toEqual([]);
  });
  it('nodes and paths: a path ends at a leaf, so a chain has one path and two heads of two candidates have four', () => {
    expect(treeStats(candidateTree([2, 2]))).toEqual({ nodes: 6, paths: 4 });
    expect(treeStats(candidateTree([1, 1]))).toEqual({ nodes: 2, paths: 1 });
    expect(treeStats(candidateTree([3]))).toEqual({ nodes: 3, paths: 3 });
    expect(treeStats(candidateTree([2, 1, 2]))).toEqual({ nodes: 8, paths: 4 });
    // 每层的候选两两组合：路径数是各层候选数的乘积
    for (const sizes of [[2, 2], [3, 2], [2, 3, 2], [1, 4]]) {
      expect(treeStats(candidateTree(sizes)).paths).toBe(sizes.reduce((a, b) => a * b, 1));
    }
  });
  it('what each way of drafting reads: only the separate draft model ignores the hidden state, only Medusa ignores the token and drafts all positions at once', () => {
    expect(DH_KINDS.filter((k) => !DH_SPEC[k].hidden)).toEqual(['draft']);
    expect(DH_KINDS.filter((k) => !DH_SPEC[k].token)).toEqual(['medusa']);
    expect(DH_KINDS.filter((k) => !DH_SPEC[k].chain)).toEqual(['medusa']);
    expect(DH_KINDS.map(dhPasses)).toEqual([2, 1, 2, 2]);
    expect(DH_KINDS.map(dhInput)).toEqual(['token', '隐状态', '隐状态和 token', '隐状态和 token']);
    expect(DH_KINDS.map((k) => DH_SPEC[k].carry)).toEqual([null, null, '特征', '隐状态']);
  });
});

describe('DraftHeadsPanel', () => {
  it('every panel: the three positions, the target model with its hidden state, the token it wrote and two draft boxes', () => {
    for (const k of DH_KINDS) {
      const h = html(k);
      expect(h).toContain(`data-dhx="${k}"`);
      expect(count(h, /class="dhx__pos"/g)).toBe(3);
      expect(h).toContain('目标模型');
      expect(h).toContain('隐状态');
      expect(count(h, /dhx__tok--target/g)).toBe(1);
      expect(count(h, /class="dhx__box"/g)).toBe(2);
      expect(count(h, /data-hl="draft"/g)).toBe(1);
      expect(count(h, /data-hl="input"/g)).toBe(2);
    }
  });
  it('the separate draft model: no arrow from the hidden state, the token goes in, the first draft feeds the second', () => {
    const h = html('draft');
    expect(count(h, /class="dhx__bus"/g)).toBe(0);
    expect(count(h, /class="dhx__feed"/g)).toBe(2);
    expect(count(h, /data-hl="chain"/g)).toBe(2);
    expect(count(h, /class="dhx__carry"/g)).toBe(0);
    expect(count(h, /dhx__tok--draft/g)).toBe(2);
    expect(count(h, /data-hl="tree"/g)).toBe(1);
    expect([v(h, 'input'), v(h, 'passes'), v(h, 'paths'), v(h, 'nodes')]).toEqual(['token', '2', '1', '2']);
    expect(h).toContain(' 次，一个位置一次');
  });
  it('Medusa: the hidden state goes to both heads, no token goes in, the heads do not read each other, and the top two of each head make a tree', () => {
    const h = html('medusa');
    expect(count(h, /class="dhx__bus"/g)).toBe(2);
    expect(count(h, /class="dhx__feed"/g)).toBe(0);
    expect(count(h, /data-hl="chain"/g)).toBe(1);
    expect(count(h, /dhx__tok--draft/g)).toBe(4);
    for (const t of DH_TOP.flat()) expect(h).toContain(`data-tok="${t}"`);
    expect(count(h, /data-hl="tree"/g)).toBe(2);
    // 「很」连到 t+2 的两个候选，t+2 的每个候选连到 t+3 的两个候选
    expect(count(h, /class="dhx__edge"/g)).toBe(2 + 4);
    expect([v(h, 'input'), v(h, 'passes'), v(h, 'paths'), v(h, 'nodes')]).toEqual(['隐状态', '1', '4', '6']);
    expect(h).toContain(' 次，两个头同时出');
  });
  it('EAGLE and MTP: the hidden state and the token go into the first box, the second box reads the first box and the first draft', () => {
    for (const [k, carry, box] of [
      ['eagle', '特征', '草稿层'],
      ['mtp', '隐状态', '模块 2'],
    ] as const) {
      const h = html(k);
      expect(count(h, /class="dhx__bus"/g)).toBe(1);
      expect(count(h, /class="dhx__feed"/g)).toBe(2);
      expect(count(h, /class="dhx__carry"/g)).toBe(1);
      expect(h).toContain(`>${carry}</text>`);
      expect(h).toContain(`>${box}</text>`);
      expect(count(h, /dhx__tok--draft/g)).toBe(2);
      expect(count(h, /data-hl="tree"/g)).toBe(1);
      expect([v(h, 'input'), v(h, 'passes'), v(h, 'paths'), v(h, 'nodes')]).toEqual(['隐状态和 token', '2', '1', '2']);
    }
  });
  it('the thin links have a transparent hit line under them', () => {
    for (const k of DH_KINDS) {
      const h = html(k);
      const lines = count(h, /class="dhx__line"/g) + count(h, /class="dhx__edge"/g);
      expect(count(h, /class="dhx__hit"/g)).toBe(lines);
    }
  });
});
```

候选树那两条直接查编号和「路径数等于各层候选数的乘积」；四个面板的测试数箭头、框和读数，区分得开「Medusa 的两个头各读隐状态、互不相读」和「EAGLE、MTP 第二个框读第一个框」。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/draft-heads.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/DraftHeadsPanel'`（或 `../../src/lib/draft-heads`）。

- [ ] **Step 3: 数据和几何**

新建 `src/lib/draft-heads.ts`：

```ts
/**
 * medusa-eagle-mtp 页 Compare 面板的数据和几何（示意）：同一个目标模型上一轮在位置 t+1 写出「很」，
 * 四种做法给位置 t+2、t+3 出草稿。独立草稿模型、EAGLE、MTP 各出一条链；Medusa 的两个头各取前 2 名，组合成一棵候选树。
 */
export type DhKind = 'draft' | 'medusa' | 'eagle' | 'mtp';
export const DH_KINDS: DhKind[] = ['draft', 'medusa', 'eagle', 'mtp'];

/** 目标模型上一轮写出的 token（位置 t+1） */
export const DH_TARGET = '很';
/** 位置 t+2、t+3 的候选，按草稿给的概率从大到小；一条链的做法只取第一个 */
export const DH_TOP: string[][] = [
  ['好', '热'],
  ['，', '啊'],
];

export interface DhSpec {
  /** 每个草稿位置一个框，框里的字 */
  boxes: [string, string];
  /** 草稿读不读目标模型在位置 t 的隐状态 */
  hidden: boolean;
  /** 第一步草稿读不读目标模型写出的 token（位置 t+1） */
  token: boolean;
  /** 位置 t+3 的草稿读不读位置 t+2 的草稿（草稿是不是自回归） */
  chain: boolean;
  /** 两个框之间传的向量（EAGLE 的特征、MTP 的隐状态）；没有就是 null */
  carry: string | null;
  /** 每个草稿位置的候选数 */
  sizes: number[];
}

export const DH_SPEC: Record<DhKind, DhSpec> = {
  draft: { boxes: ['小模型', '小模型'], hidden: false, token: true, chain: true, carry: null, sizes: [1, 1] },
  medusa: { boxes: ['头 1', '头 2'], hidden: true, token: false, chain: false, carry: null, sizes: [2, 2] },
  eagle: { boxes: ['草稿层', '草稿层'], hidden: true, token: true, chain: true, carry: '特征', sizes: [1, 1] },
  mtp: { boxes: ['模块 1', '模块 2'], hidden: true, token: true, chain: true, carry: '隐状态', sizes: [1, 1] },
};

/**
 * 候选树：sizes[d] 是第 d 层每个节点的孩子数（Medusa 第 d + 1 个头取前 sizes[d] 名），各层的候选两两组合。
 * 节点按层编号（同一层里按父节点、再按名次），返回每个节点的父节点；-1 是树根，也就是目标模型写出的 token。
 */
export function candidateTree(sizes: number[]): number[] {
  const parents: number[] = [];
  let level = [-1];
  for (const s of sizes) {
    const next: number[] = [];
    for (const p of level) {
      for (let c = 0; c < s; c++) {
        next.push(parents.length);
        parents.push(p);
      }
    }
    level = next;
  }
  return parents;
}

/** 树的节点数和路径数（路径数就是叶子数：不是任何节点的父节点） */
export function treeStats(parents: number[]): { nodes: number; paths: number } {
  const inner = new Set(parents.filter((p) => p >= 0));
  return { nodes: parents.length, paths: parents.length - inner.size };
}

/** 一轮里草稿要串行跑几次：自回归的每个位置一次，不自回归的（Medusa 的头）一次全出 */
export const dhPasses = (k: DhKind): number => (DH_SPEC[k].chain ? DH_SPEC[k].sizes.length : 1);

/** 草稿读什么，读数里的字 */
export function dhInput(k: DhKind): string {
  const s = DH_SPEC[k];
  if (s.hidden && s.token) return '隐状态和 token';
  return s.hidden ? '隐状态' : 'token';
}

/** 面板几何（SVG 坐标）：三列是位置 t+1、t+2、t+3 */
export const DH = {
  W: 300,
  H: 150,
  /** 三列的中心 x */
  COLS: [50, 150, 250],
  POS_Y: 9,
  /** token 框：一条链时一个，Medusa 的候选两个叠起来 */
  TOK_W: 30,
  TOK_H: 18,
  TOK_Y: 13,
  CAND_H: 16,
  CAND_Y: [13, 33],
  /** 草稿的框 */
  BOX_W: 72,
  BOX_H: 24,
  BOX_Y: 64,
  /** 隐状态的小框坐在目标模型的上沿 */
  PORT_W: 48,
  PORT_H: 16,
  PORT_Y: 104,
  BUS_Y: 112,
  TGT_X: 8,
  TGT_Y: 120,
  TGT_W: 284,
  TGT_H: 24,
} as const;

/** 草稿 token 框的底边 y：一条链是一个框的底，Medusa 是两个候选叠起来的底 */
export const dhTokBottom = (k: DhKind): number => (DH_SPEC[k].sizes[0] > 1 ? DH.CAND_Y[1] + DH.CAND_H : DH.TOK_Y + DH.TOK_H);
```

四种做法读什么（Design decision 12）：独立草稿模型只读 token（Leviathan 等 2211.17192、Chen 等 2302.01318）；Medusa 的头读目标模型最后一层在位置 t 的隐状态，第 k 个头预测位置 t+k+1，头和头之间互不相读（Cai 等 2401.10774 §2.1.1）；EAGLE 的草稿层读位置 t 的特征（最后一层输出头前面的隐状态）和往后错一位的 token「很」，预测下一个特征，再过目标模型的输出头得到 token，第二步读自己预测的特征和第一个草稿（Li 等 2401.15077 §3、§4.1）；MTP 第 1 个模块读主干在位置 t 的隐状态和「很」的 embedding，第 2 个模块读第 1 个模块的隐状态和第一个草稿，输出头和主干共用（DeepSeek-V3 2412.19437 §2.2）。面板只画到两个草稿位置，Medusa 每个头只取前 2 名（论文默认的树更大，见页面）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/DraftHeadsPanel.tsx`：

```tsx
import { arrowHead } from '../../lib/viz-layout';
import { candidateTree, DH, DH_SPEC, DH_TARGET, DH_TOP, dhInput, dhPasses, dhTokBottom, treeStats, type DhKind } from '../../lib/draft-heads';
import { Board } from './primitives/Board';

interface Props {
  kind: DhKind;
}

const LABEL: Record<DhKind, string> = {
  draft: '独立草稿模型：另一个小模型只读 token，读目标模型写出的「很」出位置 t+2 的「好」，再读「好」出位置 t+3 的「，」，一个接一个跑两次；不读目标模型的隐状态',
  medusa: 'Medusa：目标模型位置 t 的隐状态同时送进头 1 和头 2，头 1 出位置 t+2 的前两名「好」「热」，头 2 出位置 t+3 的前两名「，」「啊」，两个头互不相读，也不读「很」；候选两两组合成一棵 6 个节点、4 条路径的树',
  eagle: 'EAGLE：草稿层读目标模型的特征（位置 t 的隐状态）和「很」，预测下一个特征，经目标模型的输出头得到「好」；同一个草稿层再读预测的特征和「好」，得到「，」',
  mtp: 'MTP：模块 1 读主干位置 t 的隐状态和「很」，经共用的输出头得到「好」；模块 2 读模块 1 的隐状态和「好」，得到「，」；每个深度一个模块',
};

/** 一段折线箭头：points 依次连起来，最后一段画箭头；外面套一条透明的宽线接指针 */
function Link({ points, cls }: { points: [number, number][]; cls: string }) {
  const [x1, y1] = points[points.length - 2];
  const [x2, y2] = points[points.length - 1];
  const tip = arrowHead(x1, y1, x2, y2, 6);
  const line = [...points.slice(0, -1), [tip.base.x, tip.base.y]].map(([x, y]) => `${x},${y}`).join(' ');
  const all = points.map(([x, y]) => `${x},${y}`).join(' ');
  return (
    <g className={cls}>
      <polyline className="dhx__hit" points={all} />
      <polyline className="dhx__line" points={line} />
      <polygon className="dhx__head" points={tip.points} />
    </g>
  );
}

/**
 * medusa-eagle-mtp 页 Compare 面板（静态）：三列是位置 t+1、t+2、t+3。底下是目标模型和它在位置 t 的隐状态，
 * 左上是目标模型上一轮写出的「很」（主色实心），右边两列是草稿（虚线框），中间一排是草稿要跑的框。
 * 联动 key：draft（草稿的框 ↔ 维度表「额外参数」一列）；input（隐状态和「很」送进草稿的箭头、「草稿读」那一行）；
 * chain（后一个位置读前一个位置草稿的箭头、「串行跑」那一行 ↔「草稿自回归」一列）；
 * tree（Medusa 候选之间的连线、「候选」那一行 ↔ medusa_eagle_mtp.py 里 candidate_tree 记下父节点的一行）。
 */
export default function DraftHeadsPanel({ kind }: Props) {
  const s = DH_SPEC[kind];
  const [c0, c1, c2] = DH.COLS;
  const tree = s.sizes[0] > 1;
  const { nodes, paths } = treeStats(candidateTree(s.sizes));
  const tokBottom = dhTokBottom(kind);
  const boxMid = DH.BOX_Y + DH.BOX_H / 2;
  const boxBottom = DH.BOX_Y + DH.BOX_H;
  const half = DH.TOK_W / 2;
  const candMid = (j: number) => DH.CAND_Y[j] + DH.CAND_H / 2;
  const tokMid = DH.TOK_Y + DH.TOK_H / 2;
  return (
    <div className="dhx" data-dhx={kind}>
      <Board width={DH.W} height={DH.H} label={LABEL[kind]} framed={false}>
        {DH.COLS.map((x, i) => (
          <text key={x} className="dhx__pos" x={x} y={DH.POS_Y} textAnchor="middle">
            {`t+${i + 1}`}
          </text>
        ))}
        <g className="dhx__tgt">
          <rect x={DH.TGT_X} y={DH.TGT_Y} width={DH.TGT_W} height={DH.TGT_H} rx={4} />
          <text x={(c1 + c2) / 2} y={DH.TGT_Y + 16} textAnchor="middle">
            目标模型
          </text>
          <rect className="dhx__port" x={c0 - DH.PORT_W / 2} y={DH.PORT_Y} width={DH.PORT_W} height={DH.PORT_H} rx={3} />
          <text className="dhx__port-t" x={c0} y={DH.PORT_Y + 11.5} textAnchor="middle">
            隐状态
          </text>
        </g>
        <Link points={[[c0, DH.PORT_Y], [c0, DH.TOK_Y + DH.TOK_H]]} cls="dhx__out" />
        <text className="dhx__lab" x={c0 + 5} y={(DH.PORT_Y + DH.TOK_Y + DH.TOK_H) / 2 + 3}>
          输出头
        </text>
        {tree ? (
          <g className="dhx__tree" data-hl="tree">
            {[0, 1].map((j) => (
              <g key={`a${j}`}>
                <line className="dhx__hit" x1={c0 + half} y1={tokMid} x2={c1 - half} y2={candMid(j)} />
                <line className="dhx__edge" x1={c0 + half} y1={tokMid} x2={c1 - half} y2={candMid(j)} />
              </g>
            ))}
            {[0, 1].flatMap((a) =>
              [0, 1].map((b) => (
                <g key={`b${a}${b}`}>
                  <line className="dhx__hit" x1={c1 + half} y1={candMid(a)} x2={c2 - half} y2={candMid(b)} />
                  <line className="dhx__edge" x1={c1 + half} y1={candMid(a)} x2={c2 - half} y2={candMid(b)} />
                </g>
              )),
            )}
          </g>
        ) : null}
        <g className="dhx__input" data-hl="input">
          {s.hidden ? <Link points={[[c0 + DH.PORT_W / 2, DH.BUS_Y], [c1, DH.BUS_Y], [c1, boxBottom]]} cls="dhx__bus" /> : null}
          {s.hidden && !s.chain ? <Link points={[[c1, DH.BUS_Y], [c2, DH.BUS_Y], [c2, boxBottom]]} cls="dhx__bus" /> : null}
          {s.token ? <Link points={[[c0 + half, tokMid + 3], [c1 - 28, DH.BOX_Y]]} cls="dhx__feed" /> : null}
        </g>
        {s.chain ? (
          <g className="dhx__chain" data-hl="chain">
            <Link points={[[c1 + half, tokMid + 3], [c2 - 28, DH.BOX_Y]]} cls="dhx__feed" />
            {s.carry ? (
              <>
                <Link points={[[c1 + DH.BOX_W / 2, boxMid + 4], [c2 - DH.BOX_W / 2, boxMid + 4]]} cls="dhx__carry" />
                <text className="dhx__lab dhx__carry-t" x={(c1 + c2) / 2} y={boxMid + 15} textAnchor="middle">
                  {s.carry}
                </text>
              </>
            ) : null}
          </g>
        ) : null}
        {[c1, c2].map((x) => (
          <Link key={x} points={[[x, DH.BOX_Y], [x, tokBottom + 2]]} cls="dhx__out" />
        ))}
        <rect className="dhx__tok dhx__tok--target" x={c0 - half} y={DH.TOK_Y} width={DH.TOK_W} height={DH.TOK_H} rx={3} />
        <text className="dhx__tok-t" x={c0} y={DH.TOK_Y + 13} textAnchor="middle">
          {DH_TARGET}
        </text>
        {[c1, c2].map((x, d) =>
          tree ? (
            <g key={x} className="dhx__cands">
              <rect className="dhx__group" x={x - half - 3} y={DH.CAND_Y[0] - 2} width={DH.TOK_W + 6} height={DH.CAND_Y[1] + DH.CAND_H - DH.CAND_Y[0] + 4} rx={4} />
              {DH_TOP[d].map((t, j) => (
                <g key={t}>
                  <rect className="dhx__tok dhx__tok--draft" data-tok={t} x={x - half} y={DH.CAND_Y[j]} width={DH.TOK_W} height={DH.CAND_H} rx={3} />
                  <text className="dhx__tok-d" x={x} y={DH.CAND_Y[j] + 12} textAnchor="middle">
                    {t}
                  </text>
                </g>
              ))}
            </g>
          ) : (
            <g key={x}>
              <rect className="dhx__tok dhx__tok--draft" data-tok={DH_TOP[d][0]} x={x - half} y={DH.TOK_Y} width={DH.TOK_W} height={DH.TOK_H} rx={3} />
              <text className="dhx__tok-d" x={x} y={DH.TOK_Y + 13} textAnchor="middle">
                {DH_TOP[d][0]}
              </text>
            </g>
          ),
        )}
        <g className="dhx__draft" data-hl="draft">
          {[c1, c2].map((x, d) => (
            <g key={x} className="dhx__box">
              <rect x={x - DH.BOX_W / 2} y={DH.BOX_Y} width={DH.BOX_W} height={DH.BOX_H} rx={4} />
              <text x={x} y={DH.BOX_Y + 15.5} textAnchor="middle">
                {s.boxes[d]}
              </text>
            </g>
          ))}
        </g>
      </Board>
      <div className="dhx__read mono">
        <p className="dhx__row" data-hl="input">
          {'草稿读 '}
          <b data-v="input">{dhInput(kind)}</b>
        </p>
        <p className="dhx__row" data-hl="chain">
          {'草稿串行跑 '}
          <b data-v="passes">{String(dhPasses(kind))}</b>
          {s.chain ? ' 次，一个位置一次' : ' 次，两个头同时出'}
        </p>
        <p className="dhx__row" data-hl="tree">
          {'候选 '}
          <b data-v="paths">{String(paths)}</b>
          {' 条路径、'}
          <b data-v="nodes">{String(nodes)}</b>
          {' 个节点'}
        </p>
      </div>
    </div>
  );
}
```

三列是位置 t+1、t+2、t+3。底下的长框是目标模型，左上角坐着它在位置 t 的隐状态；一条箭头从隐状态经「输出头」到左上的「很」（目标模型上一轮自己写的）。草稿的框排在中间一排，向上的箭头指到它出的草稿。Medusa 的两个候选叠在一列里，外面一圈细框；它的连线从「很」连到 t+2 的两个候选、再从每个 t+2 的候选连到两个 t+3 的候选，就是 Task 8 的 `candidate_tree([2, 2])`（6 个节点、4 条路径）。箭头和连线都细，每条外面套一条透明的 `dhx__hit`，单元测试数得出两者一样多。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/draft-heads.test.tsx`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 6: 样式**

先确认前缀没人用过。Run: `grep -c 'dhx' src/styles/viz.css`，Expected：`0`。

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- DraftHeadsPanel（medusa-eagle-mtp 的「图示」：独立草稿模型、Medusa、EAGLE、MTP 给同样两个位置出草稿） ---------- */
/* 四个面板排成 2 × 2（一行四个太窄），手机上一个一列；面板之间没有演变关系，不画箭头 */
.cmp:has(.dhx) .cmp__panels { grid-auto-flow: row; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-auto-columns: auto; gap: 8px; }
.cmp:has(.dhx) .cmp__arrow { display: none; }
.dhx .viz-svg { max-width: 380px; margin: 4px auto 6px; }
.viz-svg .dhx__pos, .viz-svg .dhx__lab { font-size: 8px; fill: var(--text-2); }
.dhx__tgt rect { fill: var(--surface-2); stroke: var(--viz-muted); stroke-width: 1; }
.dhx__tgt .dhx__port { fill: var(--surface); }
.viz-svg .dhx__tgt text { font-size: 9px; fill: var(--text); }
/* 目标模型写出的 token 用主色实心，草稿用主色虚线框 */
.dhx__tok--target { fill: var(--accent); }
.viz-svg .dhx__tok-t { font-size: 11px; fill: var(--on-accent); }
.dhx__tok--draft { fill: var(--surface); stroke: var(--accent); stroke-width: 1; stroke-dasharray: 3 2; }
.viz-svg .dhx__tok-d { font-size: 11px; fill: var(--text); }
.dhx__group { fill: none; stroke: var(--viz-muted); stroke-width: 0.8; }
.dhx__box rect { fill: var(--surface); stroke: var(--viz-latent); stroke-width: 1.4; }
.viz-svg .dhx__box text { font-size: 9.5px; fill: var(--text); }
.dhx__line, .dhx__edge { fill: none; stroke: var(--text-2); stroke-width: 1; }
.dhx__head { fill: var(--text-2); }
/* 草稿读前一个位置的那几条用主色 */
.dhx__chain .dhx__line { stroke: var(--accent); stroke-width: 1.3; }
.dhx__chain .dhx__head { fill: var(--accent); }
/* 线细，外面套一条 10px 的透明线接指针；全局的 [data-hl-on] 规则会改描边，所以带上它再写一遍 */
.viz-svg .dhx__hit, .viz-svg [data-hl-on] .dhx__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.dhx__read { margin: 2px 0 0; font-size: 0.75rem; line-height: 1.7; }
.dhx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.dhx__read b { color: var(--accent); }
.dhx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
@media (max-width: 600px) {
  .cmp:has(.dhx) .cmp__panels { grid-template-columns: minmax(0, 1fr); }
}
```

`Compare` 默认在电脑上排成一行、面板之间留 58px 画演变箭头；四个面板一行太窄，这里改成 2 × 2，手机上一列，箭头都不画（四种做法是并列的，不是一个演变成另一个，Design decision 12）。`.cmp:has(.grv)` 那一节已经这样藏过箭头。草稿的框用 `--viz-latent` 描边（和别的页「中间的计算」一样），目标模型写出的 token 用主色实心，草稿用主色虚线框，后一个位置读前一个位置草稿的箭头用主色。本计划不加新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/draft-heads.test.tsx`，看到失败后恢复（先 `cp src/lib/draft-heads.ts .superpowers/sdd/8c-logs/draft-heads.ts.bak`、`cp src/components/viz/DraftHeadsPanel.tsx .superpowers/sdd/8c-logs/DraftHeadsPanel.tsx.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. 孩子都挂在这一层的第一个节点上：`parents.push(p);` 改成 `parents.push(level[0]);`：`3 failed`。
2. 下一层还是从树根长：`level = next;` 改成 `level = level;`：`5 failed`。
3. 路径数数成了内部节点：`paths: parents.length - inner.size` 改成 `paths: inner.size`：`2 failed`。
4. Medusa 也按位置一个一个跑：`(DH_SPEC[k].chain ? DH_SPEC[k].sizes.length : 1)` 改成 `(DH_SPEC[k].sizes.length)`：`2 failed`。
5. Medusa 的头也读 token：Medusa 那一行的 `hidden: true, token: false` 改成 `hidden: true, token: true`：`2 failed`。
6. 读数漏了两样都读的情形：删掉 `  if (s.hidden && s.token) return '隐状态和 token';` 这一行：`2 failed`。
7. （组件）EAGLE、MTP 的第二个框也直接读隐状态：`{s.hidden && !s.chain ? <Link` 改成 `{s.hidden ? <Link`：`1 failed`。
8. （组件）Medusa 的 t+2 候选只连到一个 t+3 候选：`[0, 1].map((b) => (` 改成 `[a].map((b) => (`：`1 failed`。
9. （组件）独立草稿模型也画两个框之间传的向量：`{s.carry ? (` 改成 `{s.chain ? (`：`1 failed`。

第 1、2 条在 Task 8 的 Python 一侧有对应的错误（`candidate_tree` 的同一行），那边的测试也抓得住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 5 加的 `SpecDecodeExplorer` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `DraftHeadsPanel`（medusa-eagle-mtp 的 Compare 面板，静态）：`<DraftHeadsPanel kind="draft|medusa|eagle|mtp" />`，目标模型上一轮在位置 t+1 写出「很」，四种做法给位置 t+2、t+3 出草稿（token 是随手取的，示意）。三列是位置 t+1、t+2、t+3；底下是目标模型和它在位置 t 的隐状态，左上是目标模型写出的 token（主色实心），右边两列是草稿（主色虚线框），中间一排是草稿要跑的框（`--viz-latent` 描边）。独立草稿模型只读 token，两个「小模型」一个接一个跑；Medusa 的「头 1」「头 2」都只读隐状态，各取前 2 名，候选之间两两连线（6 个节点、4 条路径）；EAGLE 的「草稿层」（同一层跑两次）和 MTP 的「模块 1」「模块 2」读隐状态和「很」，第二个框再读第一个框传来的特征或隐状态和第一个草稿。主色的箭头是后一个位置读前一个位置的草稿；细线外面套一条透明的 `dhx__hit` 接指针。下面的读数是草稿读什么、一轮串行跑几次、候选的路径数和节点数。电脑上 2 × 2，手机上一列，不画演变箭头。联动 key：`draft`（草稿的框和维度表的「额外参数」一列）、`input`（送进草稿的箭头和「草稿读」那一行）、`chain`（主色的箭头、「串行跑」那一行和「草稿自回归」一列）、`tree`（Medusa 候选之间的连线、「候选」那一行和 `candidate_tree` 记下父节点的一行）。数据和几何在 `src/lib/draft-heads.ts`，其中 `candidateTree` 和 `solutions/inference/medusa_eagle_mtp.py` 的 `candidate_tree` 是同一个编号规则；读数是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `dhx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  95 passed (95)`、`Tests  737 passed (737)`；pytest `516 passed`；`72 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`965 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/draft-heads.ts src/components/viz/DraftHeadsPanel.tsx tests/unit/draft-heads.test.tsx src/styles/viz.css README.md
git commit -m "feat: DraftHeadsPanel for medusa-eagle-mtp (one target token drafted four ways: a separate draft model that reads tokens, Medusa heads that read the hidden state with the top two of each head combined into a candidate tree, an EAGLE draft layer that reads the feature and the token, and MTP modules chained depth by depth; what each draft reads, how many serial passes a round takes, and the paths and nodes of the candidates)"
```

---

### Task 8: medusa-eagle-mtp 知识点（候选树、树形 mask 和 greedy 树验证的 NumPy 解法 + 页面 + E2E），inference 模块的第十一页；登记 `MTP`、`EAGLE`；和 speculative-decoding、diffusion-lm 互相指

**推荐模型：** standard（内容照抄；diffusion-lm 是第 4 批的页，`reviewed: false`，只加一句和 `related`）

**Files:**
- Create: `solutions/inference/medusa_eagle_mtp.py`、`solutions/inference/test_medusa_eagle_mtp.py`、`tests/e2e/medusa-eagle-mtp.spec.ts`、`src/content/topics/inference/medusa-eagle-mtp.mdx`
- Modify: `src/data/glossary.ts`（`MTP`、`EAGLE`）、`src/content/topics/inference/speculative-decoding.mdx`（一句和 `related`，Task 6 的页）、`tests/e2e/speculative-decoding.spec.ts`（Task 6 的 spec：指过来的页多了一个）、`src/content/topics/architectures/diffusion-lm.mdx`（一句和 `related`，第 4 批的页）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 7 的 `DraftHeadsPanel`（`kind` 取 `draft`、`medusa`、`eagle`、`mtp`，静态）和它的联动 key `draft`、`input`、`chain`、`tree`，图里的 token（「很」，候选「好」「热」和「，」「啊」）和读数（草稿读 token / 隐状态 / 隐状态和 token，串行跑 2 / 1 / 2 / 2 次，候选 1 / 4 / 1 / 1 条路径）；`candidateTree` 的编号规则；`Compare`（`label`、`legend`、`legendNote`、`corner`、`columns`、`rows`、`mobile`，`caption` 插槽）、`ComparePanel`（`name`、`note`）、`AnnotatedCode`、`Callout`。Task 6 的页面 `inference/speculative-decoding`。
- Produces：
  - `candidate_tree(sizes)`（返回每个节点的父节点，-1 是树根，按层编号，和 `candidateTree` 一样）、`tree_attention_mask(parents)`（`n × n` 的布尔矩阵，节点 i 看得见 j 当且仅当 j 是 i 自己或祖先）、`verify_tree_greedy(tree_tokens, parents, target_argmax)`（返回这一轮写出的 token 列表，`target_argmax[0]` 是树根后面的 greedy 结果，`target_argmax[i + 1]` 是节点 i 后面的）。NumPy，不 import 别的解法。
  - 页面 `inference/medusa-eagle-mtp`（标题「Medusa、EAGLE 与 MTP：自带的草稿头」），题目 id：`draft-heads-medusa`（概念）、`draft-heads-eagle`（概念）、`draft-heads-mtp`（开放）、`draft-heads-compare`（对比）、`draft-heads-code`（手撕）。`related: [speculative-decoding, diffusion-lm]`。
  - `@hl` 行：`tree`（`candidate_tree` 里 `parents.append(p)` 那一行）。
  - 缩写 `MTP`、`EAGLE`（`topic: 'medusa-eagle-mtp'`）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/inference/test_medusa_eagle_mtp.py`：

```python
import itertools

import numpy as np

from medusa_eagle_mtp import candidate_tree, tree_attention_mask, verify_tree_greedy

V = 4


def greedy_next(seq):
    # 玩具目标模型：greedy 结果只由整个前缀决定，固定种子，重复调用结果一样
    return int(np.random.default_rng([7, len(seq), *seq]).integers(V))


def greedy_decode(prefix, n):
    seq = list(prefix)
    for _ in range(n):
        seq.append(greedy_next(seq))
    return seq[len(prefix):]


def path_to(parents, i):
    path = []
    while i != -1:
        path.append(i)
        i = parents[i]
    return path[::-1]


def target_argmax(prefix, tokens, parents):
    # 带树形 mask 的那一次前向：树根后面一个，加上每个节点后面一个（节点只看前缀、树根和自己的祖先）
    rows = [greedy_next(list(prefix))]
    for i in range(len(parents)):
        rows.append(greedy_next(list(prefix) + [tokens[j] for j in path_to(parents, i)]))
    return rows


def test_candidate_tree_numbers_nodes_level_by_level_like_the_figure():
    assert candidate_tree([2, 2]) == [-1, -1, 0, 0, 1, 1]
    assert candidate_tree([1, 1]) == [-1, 0]
    assert candidate_tree([3]) == [-1, -1, -1]
    assert candidate_tree([2, 1, 2]) == [-1, -1, 0, 1, 2, 2, 3, 3]
    assert candidate_tree([]) == []
    # 路径数（叶子数）是各层候选数的乘积
    for sizes in ([2, 2], [3, 2], [2, 3, 2], [1, 4]):
        parents = candidate_tree(sizes)
        leaves = len(parents) - len({p for p in parents if p >= 0})
        assert leaves == int(np.prod(sizes))


def test_a_chain_gives_the_causal_mask():
    for n in (1, 2, 5):
        assert np.array_equal(tree_attention_mask(candidate_tree([1] * n)), np.tril(np.ones((n, n), dtype=bool)))


def test_each_node_sees_exactly_itself_and_its_ancestors():
    for sizes in ([2, 2], [2, 3, 2], [3, 1, 2]):
        parents = candidate_tree(sizes)
        mask = tree_attention_mask(parents)
        assert mask.dtype == bool and mask.shape == (len(parents), len(parents))
        for i in range(len(parents)):
            assert set(np.flatnonzero(mask[i])) == set(path_to(parents, i))
    # 两个头各取前 2 名：节点 2 的父节点是 0，看不见兄弟 3 和另一枝的 1、4、5
    mask = tree_attention_mask([-1, -1, 0, 0, 1, 1])
    assert mask[2].tolist() == [True, False, True, False, False, False]


def test_greedy_tree_verification_writes_what_greedy_decoding_writes():
    rng = np.random.default_rng(0)
    for trial in range(300):
        sizes = [int(s) for s in rng.integers(1, 4, size=int(rng.integers(1, 4)))]
        parents = candidate_tree(sizes)
        prefix = [int(t) for t in rng.integers(V, size=3)]
        # 同一个头的前几名互不相同：兄弟节点的 token 不重复
        tokens = [0] * len(parents)
        for p in sorted(set(parents)):
            kids = [i for i, q in enumerate(parents) if q == p]
            for i, t in zip(kids, rng.permutation(V)):
                tokens[i] = int(t)
        out = verify_tree_greedy(tokens, parents, target_argmax(prefix, tokens, parents))
        assert out == greedy_decode(prefix, len(out))
        # 接受的是最长的一条：没有哪条从树根出发的路径和 greedy 结果对得更长
        best = max(
            (len(p) for i in range(len(parents)) for p in [path_to(parents, i)] if [tokens[j] for j in p] == greedy_decode(prefix, len(p))),
            default=0,
        )
        assert len(out) == best + 1


def test_nothing_accepted_writes_only_the_target_token():
    prefix = [1, 2, 3]
    first = greedy_next(prefix)
    other = [t for t in range(V) if t != first]
    parents = candidate_tree([3, 2])
    tokens = other + list(itertools.islice(itertools.cycle(range(V)), 6))
    assert verify_tree_greedy(tokens, parents, target_argmax(prefix, tokens, parents)) == [first]


def test_a_chain_of_the_target_greedy_tokens_is_accepted_whole_plus_one():
    prefix = [0, 3]
    chain = greedy_decode(prefix, 4)
    parents = candidate_tree([1, 1, 1, 1])
    out = verify_tree_greedy(chain, parents, target_argmax(prefix, chain, parents))
    assert out == greedy_decode(prefix, 5)


def test_the_matching_branch_is_followed_even_when_it_is_not_the_first_child():
    # 第二名才对：树根下面是 [错, 对]，「对」下面也是 [错, 对]
    prefix = [2, 2]
    g = greedy_decode(prefix, 3)
    wrong = [(t + 1) % V for t in g]
    parents = candidate_tree([2, 2])
    tokens = [wrong[0], g[0], 0, 0, wrong[1], g[1]]
    out = verify_tree_greedy(tokens, parents, target_argmax(prefix, tokens, parents))
    assert out == g
```

玩具目标模型 `greedy_next` 的 greedy 结果只由整个前缀决定（`np.random.default_rng` 用前缀作种子），`target_argmax` 模拟带树形 mask 的那一次前向：节点 i 后面的结果只看前缀和从树根到 i 的路径。随机树里兄弟节点的 token 互不相同（同一个头的前几名本来就不重复），所以每一步最多一个孩子匹配，验证写出的应该和逐个 greedy 解码逐 token 相同。整个文件演练时约 0.3 秒。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/inference/test_medusa_eagle_mtp.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'medusa_eagle_mtp'`。

- [ ] **Step 3: 实现**

新建 `solutions/inference/medusa_eagle_mtp.py`：

```python
"""Medusa 的候选树：每个头取前几名，各层的候选两两组合成一棵树；树形 attention mask 让每个节点只看前缀、树根和
自己的祖先，整棵树放进目标模型的一次前向；按目标模型的 greedy 结果从树根往下走，接受最长的一条路径。NumPy。
candidate_tree 和 medusa-eagle-mtp 页的图（src/lib/draft-heads.ts 的 candidateTree）是同一个编号规则。"""
import numpy as np


# @region:main
def candidate_tree(sizes):
    # @step:1 第 d 层每个节点有 sizes[d] 个孩子（第 d + 1 个头的前几名），节点按层编号，-1 是树根（目标模型写出的 token）
    parents = []
    level = [-1]
    for s in sizes:
        nxt = []
        for p in level:
            for _ in range(s):
                nxt.append(len(parents))
                parents.append(p)  # @hl:tree
        level = nxt
    return parents


def tree_attention_mask(parents):
    # @step:2 树里的 n 个节点之间的 mask：节点 i 看得见 j，当且仅当 j 是 i 自己或 i 的祖先；前缀和树根每个节点都看得见，不在这张表里
    n = len(parents)
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        j = i
        while j != -1:
            mask[i, j] = True
            j = parents[j]
    return mask


def verify_tree_greedy(tree_tokens, parents, target_argmax):
    # @step:3 target_argmax[0] 是目标模型在树根后面的 greedy 结果，target_argmax[i + 1] 是在节点 i 后面的，带树形 mask 的一次前向全部算出
    out = []
    node = -1
    while True:
        want = int(target_argmax[node + 1])
        # 💡 目标模型自己的结果总是写出：一个候选都没接受，这一轮也写出 1 个 token
        out.append(want)
        # @step:4 孩子里有和目标模型一样的，就沿它往下走；没有就停
        # ⚠️ 比的是 greedy 结果，只在温度 0 时和逐个解码一样；采样时要逐个子节点做拒绝采样
        kids = [i for i, p in enumerate(parents) if p == node]
        child = next((i for i in kids if tree_tokens[i] == want), None)
        if child is None:
            return out
        node = child
# @endregion
```

编号规则和 Task 7 的 `candidateTree` 一样：一层一层地给当前层的每个节点接 `sizes[d]` 个孩子，先记下孩子的编号再追加父节点，所以父节点总排在孩子前面。mask 只管树里的节点之间；前缀和树根每个节点都看得见（实际实现里它们在 KV cache 里），不在这张表里。验证只比 greedy 结果，⚠️ 那一行说的是它只在温度 0 时和逐个解码一样（Design decision 7）。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/inference/test_medusa_eagle_mtp.py`
Expected：`7 passed`。

Run: `npm run test:py`
Expected：`523 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/inference/medusa_eagle_mtp.py .superpowers/sdd/8c-logs/medusa_eagle_mtp.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/inference/test_medusa_eagle_mtp.py -o addopts=`，看完 `cp .superpowers/sdd/8c-logs/medusa_eagle_mtp.py.bak solutions/inference/medusa_eagle_mtp.py` 改回去：
1. 孩子都挂在这一层的第一个节点上：把 `parents.append(p)  # @hl:tree` 改成 `parents.append(level[0])  # @hl:tree`。Expected：`2 failed, 5 passed`。
2. 下一层记的是父节点而不是孩子：把 `nxt.append(len(parents))` 改成 `nxt.append(p)`。Expected：`5 failed, 2 passed`。
3. mask 一格都不设：把 `        j = i`（缩进 8 个空格的那一行）改成 `        j = -1`。Expected：`2 failed, 5 passed`。
4. 节点看不见自己：同一行改成 `        j = parents[i]`。Expected：`2 failed, 5 passed`。
5. mask 写成转置（祖先看见后代）：把 `mask[i, j] = True` 改成 `mask[j, i] = True`。Expected：`2 failed, 5 passed`。
6. 目标模型的结果错开一位：把 `target_argmax[node + 1]` 改成 `target_argmax[node]`。Expected：`3 failed, 4 passed`。
7. 停下时丢了目标模型自己写的那一个：把 `            return out`（缩进 12 个空格的那一行）改成 `            return out[:-1] or out`。Expected：`3 failed, 4 passed`。
8. 不管匹不匹配都走第一个孩子：把 `child = next((i for i in kids if tree_tokens[i] == want), None)` 改成 `child = next((i for i in kids), None)`。Expected：`3 failed, 4 passed`。
9. 只在树根写目标模型的结果：把 `        out.append(want)`（缩进 8 个空格的那一行）改成 `        out.append(want) if node == -1 else None`。Expected：`3 failed, 4 passed`。
10. 下一层还是从树根长：把 `        level = nxt` 改成 `        level = level`。Expected：`4 failed, 3 passed`。

第 1、10 条和 Task 7 的 TS 一侧第 1、2 条是同一个错误，两边都抓得住。不要试「找孩子时不看父节点」（把 `if p == node` 去掉）：走下去以后可能回到同一个节点，测试会死循环。

恢复后 `cmp .superpowers/sdd/8c-logs/medusa_eagle_mtp.py.bak solutions/inference/medusa_eagle_mtp.py` 没有输出，再跑一次，`7 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/medusa-eagle-mtp.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'inference/medusa-eagle-mtp/';
const TITLE = 'Medusa、EAGLE 与 MTP：自带的草稿头';
const CODE = 'figure.ac';
const NAMES = ['独立草稿模型', 'Medusa', 'EAGLE', 'MTP'];
const TREE_LINE = 'parents.append(p)';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

/**
 * 对准细线外面的透明命中线：折线取第 1、2 个点、直线取两端，连线的中点往下 3 个单位（在 1 到 1.3 宽的细线外、10 宽的命中线里）。
 * 先确认这一点上最上面的元素就是命中线，再悬停或点一下。
 */
async function pointAtHit(page: Page, hit: Locator, mobile: boolean) {
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    let ends: [number, number, number, number];
    if (el instanceof SVGPolylineElement) {
      const p = el.points;
      ends = [p[0].x, p[0].y, p[1].x, p[1].y];
    } else {
      const l = el as SVGLineElement;
      ends = [l.x1.baseVal.value, l.y1.baseVal.value, l.x2.baseVal.value, l.y2.baseVal.value];
    }
    const [x, y] = [(ends[0] + ends[2]) / 2, (ends[1] + ends[3]) / 2 + 3];
    const m = (el as SVGGraphicsElement).getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('dhx__hit');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('the four panels: what each draft reads, which drafts read the one before, the candidates and the readouts', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const names = await page.locator('figure.cmp [data-cmp-panel]').evaluateAll((els) => els.map((el) => el.getAttribute('data-cmp-panel')));
  expect(names).toEqual(NAMES);
  const want = [
    // 草稿读什么、串行跑几次、候选路径、节点、隐状态的箭头、读「很」的箭头、主色的箭头、草稿 token
    ['token', '2', '1', '2', 0, 1, 1, 2],
    ['隐状态', '1', '4', '6', 2, 0, 0, 4],
    ['隐状态和 token', '2', '1', '2', 1, 1, 2, 2],
    ['隐状态和 token', '2', '1', '2', 1, 1, 2, 2],
  ] as const;
  for (const [i, name] of NAMES.entries()) {
    const p = panel(page, name);
    const [input, passes, paths, nodes, bus, feed, chain, drafts] = want[i];
    for (const [key, text] of Object.entries({ input, passes, paths, nodes })) await expect(p.locator(`[data-v="${key}"]`), `${name} ${key}`).toHaveText(text);
    await expect(p.locator('.dhx__bus'), name).toHaveCount(bus);
    await expect(p.locator('.dhx__input .dhx__feed'), name).toHaveCount(feed);
    await expect(p.locator('.dhx__chain .dhx__line'), name).toHaveCount(chain);
    await expect(p.locator('.dhx__tok--draft'), name).toHaveCount(drafts);
    await expect(p.locator('.dhx__tok--target'), name).toHaveCount(1);
    await expect(p.locator('.dhx__box'), name).toHaveCount(2);
  }
  await expect(panel(page, 'Medusa').locator('.dhx__edge')).toHaveCount(6);
  await expect(panel(page, 'EAGLE').locator('.dhx__carry-t')).toHaveText('特征');
  await expect(panel(page, 'MTP').locator('.dhx__carry-t')).toHaveText('隐状态');
  await expect(panel(page, 'MTP').locator('.dhx__box text')).toHaveText(['模块 1', '模块 2']);
  const table = page.locator('figure.cmp .cmp__table');
  await expect(table.locator('thead th')).toHaveText(['做法', '额外参数', '训练', '草稿自回归', '无损', '代表加速']);
  await expect(table.locator('tbody th')).toHaveText(NAMES);
  await expect(table.locator('tbody tr td:nth-of-type(3)')).toHaveText(['是', '否', '是，在特征上', '是，深度之间']);
  await expect(table.locator('tbody tr td:nth-of-type(5)')).toHaveText(['3.4 倍', '2.18 倍', '3.01 倍', '1.8 倍']);
  expect(errors).toEqual([]);
});

test('pointing at a draft box, an input arrow, an accent arrow or a tree edge lights the same thing in every panel, its readouts, its column and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  // 草稿的框：4 个面板的框、维度表「额外参数」一列（表头和 4 格）；代码里没有这一行
  await point(panel(page, 'EAGLE').locator('.dhx__box').first(), mobile);
  await expect(page.locator('.dhx__draft[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(5);
  await expect(lit).toHaveCount(0);
  await expect(page.locator('[data-hl-on]')).toHaveCount(9);
  // 送进草稿的箭头：4 个面板的这一组、4 行「草稿读」
  await pointAtHit(page, panel(page, '独立草稿模型').locator('.dhx__input .dhx__hit').first(), mobile);
  await expect(page.locator('.dhx__row[data-hl-on] [data-v="input"]')).toHaveText(['token', '隐状态', '隐状态和 token', '隐状态和 token']);
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
  // 主色的箭头：除 Medusa 外 3 个面板、4 行「串行跑」、维度表「草稿自回归」一列
  await pointAtHit(page, panel(page, 'EAGLE').locator('.dhx__chain .dhx__hit').first(), mobile);
  await expect(page.locator('.dhx__chain[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('.dhx__row[data-hl-on] [data-v="passes"]')).toHaveText(['2', '1', '2', '2']);
  await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(5);
  await expect(page.locator('[data-hl-on]')).toHaveCount(12);
  // Medusa 候选之间的连线：连线、4 行「候选」、candidate_tree 记下父节点的一行
  await pointAtHit(page, panel(page, 'Medusa').locator('.dhx__tree .dhx__hit').first(), mobile);
  await expect(page.locator('.dhx__row[data-hl-on] [data-v="paths"]')).toHaveText(['1', '4', '1', '1']);
  await expect(lit).toContainText(TREE_LINE);
  await expect(page.locator('[data-hl-on]')).toHaveCount(6);
  // 读数那一行也点亮图里的东西
  await point(panel(page, 'MTP').locator('.dhx__row[data-hl="chain"]'), mobile);
  await expect(page.locator('.dhx__chain[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('[data-hl-on]')).toHaveCount(12);
});

test('the linked line of the code lights the tree, the candidate readouts and nothing else', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const line = page.locator(`${CODE} .ac__ln[data-hl="tree"]`);
  await expect(line).toHaveCount(1);
  await expect(line).toContainText(TREE_LINE);
  await line.scrollIntoViewIfNeeded();
  await point(line.locator('span').first(), mobile);
  await expect(page.locator('.dhx__tree[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(6);
});

test('the code is the candidate tree, its mask and its verification, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/inference/medusa_eagle_mtp.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def candidate_tree(sizes):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(1);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['投机解码：draft–verify 与无损的拒绝采样', 'Diffusion 语言模型：masked diffusion、LLaDA 与 block diffusion']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the target token and the draft outlines keep the accent, the draft boxes the latent stroke in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const p = panel(page, 'EAGLE');
  expect(await p.locator('.dhx__tok--target').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await p.locator('.dhx__tok--draft').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await p.locator('.dhx__chain .dhx__line').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await p.locator('.dhx__box rect').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--viz-latent'));
  expect(await p.locator('[data-v="passes"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('two by two on desktop and one column on mobile, with no arrows, and the labels fit their boxes', async ({ page }, info) => {
  await page.goto(URL);
  const b = await Promise.all(NAMES.map(async (n) => (await panel(page, n).locator('.cmp__panel').boundingBox())!));
  if (info.project.name === 'mobile') {
    for (let i = 1; i < 4; i++) expect(b[i].y, NAMES[i]).toBeGreaterThan(b[i - 1].y + b[i - 1].height - 1);
  } else {
    expect(Math.abs(b[1].y - b[0].y)).toBeLessThan(1);
    expect(Math.abs(b[3].y - b[2].y)).toBeLessThan(1);
    expect(Math.abs(b[2].x - b[0].x)).toBeLessThan(1);
    expect(b[2].y).toBeGreaterThan(b[0].y + b[0].height - 1);
  }
  for (const x of b) expect(Math.abs(x.width - b[0].width)).toBeLessThan(1);
  for (const arrow of await page.locator('figure.cmp .cmp__arrow').all()) await expect(arrow).toBeHidden();
  // 按实际渲染的字宽量（viewBox 宽 300）：框里的字左右各留 2，token 框宽 30，隐状态的小框宽 48；「输出头」在 x = 55 到第一个框左边（x = 114）之间；位置号在 100 宽的一列里
  const m = await page.locator('figure.cmp .cmp__panels').evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room }));
    return [
      ...all('.dhx__box text', 72 - 4),
      ...all('.dhx__tok-t, .dhx__tok-d', 30 - 4),
      ...all('.dhx__port-t', 48 - 4),
      ...all('.dhx__lab:not(.dhx__carry-t)', 114 - 55),
      ...all('.dhx__carry-t', 100 - 4),
      ...all('.dhx__pos', 100 - 4),
    ];
  });
  expect(m.length).toBe(8 + (4 + 10) + 4 + 4 + 2 + 12);
  for (const x of m) expect(x.len, `"${x.label}"`).toBeLessThanOrEqual(x.room);
  await expectFiguresFit(page);
});

test('the glossary sends EAGLE and MTP here; speculative-decoding and diffusion-lm point here and back', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-eagle', '#gl-mtp']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  const others = ['inference/speculative-decoding', 'architectures/diffusion-lm'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="inference/medusa-eagle-mtp/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    for (const id of ['#gl-eagle', '#gl-mtp']) await expect(page.locator(`${id} .gl-pop__link`), `${other} ${id}`).toHaveAttribute('href', /inference\/medusa-eagle-mtp\/$/);
    await page.goto(URL);
  }
});

test('the inference module lists medusa-eagle-mtp eleventh, with code', async ({ page }) => {
  await page.goto('inference/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(7, 11)).toEqual(['sampling-strategies', 'constrained-decoding', 'speculative-decoding', 'medusa-eagle-mtp']);
  await expect(page.locator('article[data-topic="medusa-eagle-mtp"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-cmp-panel]` 是 `display: contents`，量面板的位置要取它里面的 `.cmp__panel`。指草稿的框时，4 个面板的 `g.dhx__draft` 各算 1 个，加上维度表「额外参数」一列的表头和 4 格是 9 个；送进草稿的箭头是 4 组加 4 行读数；主色的箭头是 3 组（Medusa 没有）、4 行读数和「草稿自回归」一列的 5 格，共 12 个；Medusa 的连线是 1 组、4 行读数和代码一行，共 6 个。箭头和连线都细，`pointAtHit` 对准透明的命中线，先用 `elementFromPoint` 确认那一点最上面的就是它。字宽按渲染后的 `getComputedTextLength` 量，每种字一个上限。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/medusa-eagle-mtp.spec.ts`
Expected：`72 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 登记 `MTP`、`EAGLE`**

`src/data/glossary.ts`，`entries` 的最后（Task 4 加的 `JSON` 后面）：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'MTP',
      full: 'Multi-Token Prediction',
      zh: '多 token 预测',
      desc: '训练时每个位置除了下一个 token，再预测后面几个 token。DeepSeek-V3 用串行的 MTP 模块，推理时可以丢掉，也可以拿来当投机解码的草稿。',
      topic: 'medusa-eagle-mtp',
    },
    {
      term: 'EAGLE',
      full: 'Extrapolation Algorithm for Greater Language-model Efficiency',
      zh: 'EAGLE 草稿头',
      desc: '投机解码的一种草稿：用目标模型的嵌入层和输出头，加一层 decoder 在输出头前面的隐状态上自回归。EAGLE-2 让草稿树随置信度长，EAGLE-3 改成直接预测 token。',
      topic: 'medusa-eagle-mtp',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

`EAGLE` 的全称照 2401.15077 v3 正文（Extrapolation Algorithm for Greater Language-model Efficiency）。这两个词之前只出现在 Task 6 那一页的反引号里（`MTP-1`、`EAGLE-2`、`EAGLE-3`），不弹说明；本任务给 Task 6 那一页加的一句里有不带反引号的 `EAGLE`、`MTP`（本页标题），那一页从此弹出这两个词的说明，链接指到本页。diffusion-lm 加的一句也一样。

- [ ] **Step 9: 写页面**

新建 `src/content/topics/inference/medusa-eagle-mtp.mdx`：

```mdx
---
title: Medusa、EAGLE 与 MTP：自带的草稿头
module: inference
order: 11
summary: '投机解码的草稿不一定来自另一个模型。Medusa 在目标模型最后的隐状态上加几个头，每个头猜一个更远的位置，各头的前几名组合成一棵候选树，用树形 attention mask 一次验证；EAGLE 用一层 decoder 在特征层自回归，再把已经采出的 token 一起输进去，EAGLE-2 按草稿的置信度长出动态的树，EAGLE-3 改成直接预测 token、融合多层特征；MTP 是预训练时就一起训的多 token 预测模块，推理时可以丢掉，也可以拿来当草稿。草稿读目标模型的隐状态，便宜又猜得准；能否无损取决于验证规则和主干有没有改'
keyPoints:
  - 'Medusa（2401.10774）：第 $k$ 个头是一层带残差的前馈层加自己的输出矩阵，读目标模型位置 $t$ 的隐状态，预测位置 $t+k+1$（原来的输出头预测 $t+1$）。头和头之间互不相读，各头的前几名两两组合成候选树，路径数是各头取的个数之积'
  - '树形 attention：把树的所有节点排成一段放进目标模型的一次前向，mask 让每个节点只看前缀、树根和自己的祖先，位置编码按深度给；按目标模型的结果从树根往下走，接受最长的一条路径，再加上目标模型自己写的一个'
  - 'EAGLE（2401.15077）：草稿是目标模型的嵌入层和输出头（冻结）加一个全连接层和一层 decoder，在特征（输出头前面的隐状态）上自回归；输入里加上已经采出的、往后错一位的 token，消除采样带来的不确定。EAGLE-2（2406.16858）按草稿的置信度扩展、重排，长出随上下文变的树；EAGLE-3（2503.01840）去掉特征预测，训练时模拟多步草稿（training-time test），融合低、中、高三层特征'
  - 'MTP：Gloeckle 等（2404.19737）在共享主干上接 $n$ 个独立的头，同时预测后 $n$ 个 token；`DeepSeek-V3`（2412.19437）用 $D$ 个串行的模块，第 $k$ 个读上一深度的隐状态和真实 token 的嵌入，保留因果链，$D = 1$。训练时为了让主干更好，推理时可以丢掉，也可以当投机解码的草稿'
  - '能否无损看验证规则：精确的拒绝采样（树上逐个子节点做）和温度 0 时按 greedy 比对都不改变目标模型的输出；Medusa 的典型接受（概率够高就收下、第一个 token 用 greedy）不保持分布，Medusa-2 和主干一起微调，相对原模型也不再无损'
stats:
  - { value: "2.18 倍 / 2.83 倍", label: "Medusa-1 / Medusa-2 在 Vicuna-7B 上相对 Hugging Face 默认实现的加速（2401.10774 v3 §3.1，多轮对话评测集，batch 1，论文没写 GPU 和温度）" }
  - { value: "3.01 倍 / 6.47 倍", label: "EAGLE 在 LLaMA2-Chat 70B 的多轮对话评测上、EAGLE-3 在 Vicuna 13B 的 HumanEval 上相对逐个解码的加速（2401.15077 v3、2503.01840 v3，温度 0，batch 1，论文没写 GPU）" }
  - { value: "85%–90%", label: "DeepSeek-V3 的 MTP 模块猜第二个 token 的接受率，每秒生成的 token 数因此是原来的 1.8 倍（2412.19437 §5.4.3，没写硬件、batch、温度和对照）" }
questions:
  - id: draft-heads-medusa
    type: 概念
    q: Medusa 的头是什么结构、各自预测哪个位置？候选树和树形 attention mask 怎么构造？Medusa-1、Medusa-2 和典型接受各自无损吗？
    a: |
      **头。** 目标模型最后一层在位置 $t$ 的隐状态 $h_t$ 上加 $K$ 个头。第 $k$ 个头是一层带残差的前馈层，再接自己的输出矩阵（$d \times V$，初始化成原输出头的一份拷贝；前馈层的权重初始化为 0，所以一开始每个头都等于原输出头），预测位置 $t+k+1$；原来的输出头照旧预测 $t+1$（2401.10774 §2.1.1）。论文训练 5 个头。

      **头和头互不相读。** 每个头只读 $h_t$，第 $k$ 个头不知道前面的头选了哪个 token，也不读位置 $t+1$ 上目标模型写出的 token。所以越往后越难猜，论文也说 $k$ 越大预测越不确定。Hydra（2402.05109）把头改成读前面草稿 token 的嵌入（序列相关的头），Hydra++ 在 `Vicuna-33B` 上比 Medusa 快 1.31 倍、在 `Vicuna-7B` 上比逐个解码快 2.70 倍（`MT-Bench`、batch 1、greedy 验证、单张 A100）。

      **候选树。** 第 $k$ 个头取前 $s_k$ 名，各层的候选两两组合：第 1 层 $s_1$ 个节点，第 2 层每个节点下面 $s_2$ 个，……，路径数是 $\prod_k s_k$。本页的图里两个头各取前 2 名，6 个节点、4 条路径。全部组合太多，论文按估计的接受率贪心地选出一棵稀疏树，`Vicuna-7B` 的 Medusa-2 默认是 64 个节点、深 4 层的稀疏树。

      **树形 attention。** 把树的所有节点排成一段，和树根一起放进目标模型的一次前向，不用把每条路径各放一行 batch。mask 让每个节点只看前缀、树根和自己的祖先，同一层的兄弟、别的枝都看不见；位置编码按节点的深度给。目标模型一次算出每个节点后面的分布，再从树根往下验证，接受最长的一条路径。节点越多计算越多，论文图 4 里候选数多到一定程度，速度明显下降，所以树的大小是个权衡。

      **无损吗。**

      - **Medusa-1**：主干冻结，只训头（`Vicuna-7B` 用一张 A100 训 5 小时）。验证用拒绝采样时输出和原模型同分布，论文摘要说它无损。
      - **典型接受**：候选的概率高于 $\min(\epsilon, \delta \exp(-H))$（$H$ 是目标模型这一步的熵）就收下，第一个 token 总用 greedy（§2.3.1）。它换来更高的接受率，论文附录 A.2 也说不追求和原模型的分布一致，所以不是无损的。
      - **Medusa-2**：头和主干一起微调（LoRA 或 QLoRA，损失里保留原来的语言模型损失），头猜得更准，`Vicuna-7B`、13B 上都是 2.83 倍（Medusa-1 是 2.18 倍和 2.33 倍，都相对 Hugging Face 的默认实现，`MT-Bench`）；主干变了，相对原模型就不是无损的，论文报告质量基本不变。

      论文没说加速的表是用哪种接受规则测的，batch 都是 1，GPU 和温度也没写。
  - id: draft-heads-eagle
    type: 概念
    q: EAGLE 的草稿为什么在特征层自回归，又为什么要把往后错一位的 token 也输进去？EAGLE-2 的动态草稿树、EAGLE-3 的 training-time test 各解决什么问题？
    a: |
      **草稿长什么样。** EAGLE（2401.15077）说的特征是目标模型输出头前面的那个隐状态（论文叫 second-to-top-layer，不是倒数第二个 decoder 层）。草稿由三块组成，嵌入层和输出头直接用目标模型的、不训练，中间的自回归头是一个全连接层（把 $2d$ 维压回 $d$ 维）加一层 decoder。可训的参数在 7B 的目标上是 0.24B，70B 上是 0.99B。

      **为什么在特征层。** 论文的看法是特征序列比 token 序列更有规律，在特征上自回归更直接，猜下一个特征再用目标模型的输出头得到 token。图 4 的消融（`Vicuna 7B`、`MT-Bench`、温度 0，相对逐个解码）：草稿改用特征，加速从 1.5 倍到 1.9 倍。

      **为什么要错一位的 token。** 采样时，同一个特征 $f_t$ 后面写出的 token 是随机的，写的 token 不同，下一个特征也不同；只看特征序列猜不出下一个特征该是哪一个，论文叫它特征的不确定性。把已经采出的 token（比特征往后错一位）也输进去，草稿就知道走的是哪一枝：同一个消融里加速从 1.9 倍到 2.8 倍。训练用特征的回归损失加 0.1 倍的 token 交叉熵，特征上加均匀噪声；70B 的草稿用 4 张 A100（40G）训 1 到 2 天。

      **无损。** 验证用精确的投机采样，草稿树上每个节点逐个子节点做拒绝采样、被拒就把分布换成残差（附录 A.2，和 SpecInfer 一样），论文援引 Leviathan 等的证明说温度 0 和采样时分布都不变。摘要说 `LLaMA2-Chat 70B` 上相对逐个解码 2.7 到 3.5 倍，和表 1 里三个任务、温度 0 和 1 的范围对得上，batch 1，论文没写这些表的 GPU。

      **EAGLE-2（2406.16858）：动态草稿树。** EAGLE 的树形状是固定的；可是同一个位置的接受率随上下文变化很大，而草稿的置信度很接近接受率（`Vicuna 7B` 在 Alpaca 上，置信度低于 0.05 的 token 接受率约 0.04，高于 0.95 的约 0.98）。于是每层按路径上置信度的乘积（整条路径被接受的概率的近似）挑前几个节点往下扩展，扩展完再按这个值重排、留下前 $m$ 个节点去验证（7B 时 60 个、深 6 层）。草稿模型和验证都不改，不用训练，仍然无损。摘要说相对逐个解码 3.05 到 4.26 倍，对应表 1 里 7B、13B 的目标在 `MT-Bench` 上温度 0 和 1 的范围，六个任务合起来是 2.5 到 5 倍；摘要说比 EAGLE 快 20% 到 40%，按表 1 这是温度 0 的情形，温度 1 时差得更多；论文没写 GPU 和 batch。

      **EAGLE-3（2503.01840）：training-time test。** 论文观察到给 EAGLE 加训练数据提升有限，并把原因归到特征预测：最终要的是 token，要求先猜准特征是额外的约束。去掉特征损失、直接预测 token 以后，第一个草稿的接受率明显提高；但第二步的输入是草稿自己第一步的输出，离训练时见过的真实特征很远，第二个草稿的接受率很低。training-time test 就是训练时也把草稿自己的输出喂回去，模拟测试时的多步草稿。特征损失去掉以后，输入也不必是顶层特征，EAGLE-3 把低、中、高三层的特征拼起来、经全连接层压回 $d$ 维（具体哪几层论文没写）。论文说训练数据加多，加速成比例地提高（图 1，`LLaMA-Instruct 3.1 8B`），以前的做法没有这样的趋势。相对逐个解码最多 6.47 倍（`Vicuna 13B`、HumanEval、温度 0、batch 1），各模型平均比 EAGLE-2 快 20% 到 40%。SGLang 团队在一张 H100、`LLaMA-Instruct 3.1 8B`、SGLang v0.4.4 上测（链长 3、不用树、`MT-Bench`）：batch 64 时吞吐仍是不投机的 1.38 倍，EAGLE 在 batch 24 时已经比不投机慢（0.93 倍）。
  - id: draft-heads-mtp
    type: 开放
    q: MTP 的训练目标怎样变成推理时的草稿？Gloeckle 等的多 token 预测和 DeepSeek-V3 的 MTP 模块有什么不同？拿它当草稿，什么时候划算？
    a: |
      **训练目标。** 普通的语言模型每个位置只预测下一个 token；多 token 预测让每个位置再预测后面几个，损失加在一起。它首先是个训练目标（作为预训练目标本身，留给以后的 pretraining 模块），推理时预测更远位置的那部分正好能当草稿，验证照投机解码的规则做。

      **Gloeckle 等（2404.19737）：并行的头。** 共享的主干后面接 $n$ 个独立的头（各是一层 Transformer），再共用一个输出矩阵；第 $i$ 个头预测位置 $t+i$，只读主干的隐状态，头之间互不依赖，和 Medusa 一样是并行的。为了参数量可比，加 $n - 1$ 层头就从主干里去掉 $n - 1$ 层。推理默认只用下一个 token 的头，其余的头可以做 greedy 的自投机：7B、预测 4 个 token、在 1T 代码 token 上训练的模型，代码上相对逐个解码 3.0 倍（每次前向平均写出 3.5 个 token）；在 500B 个文本 token 上训练的 7B 模型，文本上约 2.7 倍；在 batch 42 下测，论文说加速在不同 batch 下基本不变。另一个结论是小模型用这个目标反而变差，13B 上 HumanEval 和 `MBPP` 的 pass@1 相对提高 12% 和 17%。

      **DeepSeek-V3（2412.19437 §2.2）：串行的模块。** $D$ 个模块，第 $k$ 个由共用的嵌入层、共用的输出头、一个 Transformer 块和一个 $d \times 2d$ 的投影矩阵组成。它的输入是上一深度在位置 $i$ 的隐状态和位置 $i+k$ 的真实 token 的嵌入（各自归一化后拼起来），预测位置 $i+k+1$。论文说它保留了每个深度的完整因果链，原则和 EAGLE 相似，只是目的是改善训练。$D = 1$，损失权重前 10T 个 token 是 0.3、之后是 0.1。推理时可以直接丢掉模块，主干照常工作；也可以拿来做投机解码，§5.4.3 说第二个 token 的接受率在不同话题上是 85% 到 90%，每秒生成的 token 数是原来的 1.8 倍，没写硬件、batch、温度和对照。按每轮 1 个草稿算，接受率 $\alpha$ 时每轮平均写出 $1 + \alpha \approx 1.85$ 到 $1.9$ 个 token，扣掉模块自己的时间，和 1.8 倍对得上（这是推算，论文没写）。

      **什么时候划算。**

      - **模块已经在模型里。** 不用另外训草稿，也不用对齐分词和分布；主干和模块一起训，猜得准。
      - **深度少时上限低。** $D = 1$ 时每轮最多写 2 个 token；想写得更长，要么训更多深度（每个深度一个模块、串行跑），要么把同一个模块反复用。
      - **batch 大时。** 验证多算的位置不再免费（见「投机解码：draft–verify 与无损的拒绝采样」那一页），草稿越长越要按负载取舍。

      **追问：MTP 之后，线上系统怎样用并行草稿？** 2026 年的 DSpark（2607.05147，只看了摘要）指出并行草稿一次前向出一长段，但 token 之间没有依赖，越往后接受率掉得越快；它在并行的主干上接一个轻量的串行模块，并按估计的「前缀还没被拒」的概率给每个请求定验证多长。部署在 `DeepSeek-V4` 的线上服务里，吞吐相同时，每个用户的生成速度比原来的 `MTP-1` 高 60% 到 85%。

      **追问：长上下文时草稿还便宜吗？** 2026 年的 Windowed-MTP（2607.21535，单作者，只看了摘要）指出，混合模型里只有 9% 到 25% 的层是全注意力，原生的全注意力 MTP 头每个草稿步却要读全部 KV，长上下文时一个草稿层读的量能和整个目标模型相当，难任务上甚至比不投机还慢。只给草稿加滑动窗口和 attention sink（验证仍看全文，分布不变）：两类混合模型的三个模型、1M 上下文、一张卡、SGLang 上，每个 decode 步比原生 MTP 快 1.28 到 1.44 倍；接受率相同时 TPOT 按同样的比例改善。
  - id: draft-heads-compare
    type: 对比
    q: 对照本页「图示」一节，独立草稿模型、Medusa、EAGLE、MTP 的草稿各读什么，一轮里要串行跑几次，给出几条候选路径？额外参数、要不要另外训练、能否无损又各是怎样？
    a: |
      图里四种做法都在给位置 $t+2$、$t+3$ 出草稿，目标模型上一轮已经在位置 $t+1$ 写出了「很」。

      - **独立草稿模型**：另一个小模型，只读 token，不读目标模型的隐状态。读「很」写出「好」，再读「好」写出「，」，串行跑 2 次，1 条路径。额外参数是一整个小模型，要另外训或用现成的同族小模型（分词要和目标模型一致），还要给它自己存一份 KV cache。
      - **Medusa**：两个头都只读目标模型位置 $t$ 的隐状态，不读「很」，头和头之间也互不相读，1 次全出；每个头取前 2 名，组合成 4 条路径、6 个节点的树。额外参数是每个头一层前馈层加一个输出矩阵；Medusa-1 只训头。
      - **EAGLE**：草稿层读隐状态和「很」，猜出下一个特征，经目标模型的输出头得到「好」；同一个草稿层再读这个特征和「好」，得到「，」。串行跑 2 次，1 条路径（真实的 EAGLE 也用树，图里只画一条链）。额外参数是一个全连接层加一层 decoder，目标冻结后单独训。
      - **MTP**：模块 1 读主干的隐状态和「很」，模块 2 读模块 1 的隐状态和「好」，结构和 EAGLE 几乎一样，差在每个深度一个模块、和主干在预训练时一起训。串行跑 2 次，1 条路径（DeepSeek-V3 只有 1 个深度，图里画了 2 个）。

      **能否无损。** 四种都能，条件是验证用精确的拒绝采样（温度 0 时按 greedy 比对）、目标模型本身不改。这和草稿怎么来无关；Medusa 的典型接受、Medusa-2 的联合微调是 Medusa 论文另外的选择，换来速度，代价是不再无损。

      **读隐状态的代价。** 读目标模型隐状态的草稿（后三种）便宜又猜得准，但和目标模型绑在一起，换一个目标模型就要重训；独立的小模型可以随便换。代表加速见维度表和图注，各项的模型、硬件和评测都不同，只能看量级，不能直接比大小。

      **追问：一次前向出一整块草稿，代价是什么？** 块状的 diffusion 草稿（如 DFlash）一次前向给出一整块，块里每个位置的分布只看块前面的上下文，彼此没有依赖，和 Medusa 的头一样。2026 年的 XPress（2608.02438，只看了摘要）指出这样采出的草稿每个 token 单看都可能，连起来在目标模型看来却不太可能，所以常常早早被拒；DForkTree（2611.12356，只看了摘要）发现草稿树一离开草稿自己的 greedy 路径，草稿的 top-1 准确率就从 89% 掉到 18%，原因是它的条件还是旧的前缀。
  - id: draft-heads-code
    type: 手撕
    q: 用 NumPy 写 Medusa 的候选树：各头的前几名组合成树、树形 attention mask，以及按目标模型的 greedy 结果验证这棵树，返回这一轮写出的 token。怎么测？
    a: |
      **实现（本页「手撕」一节的代码）。**

      1. `candidate_tree(sizes)`：一层一层地给当前层的每个节点接 `sizes[d]` 个孩子，节点按层编号，返回每个节点的父节点，树根记为 $-1$。
      2. `tree_attention_mask(parents)`：节点 $i$ 从自己沿父节点走到树根，路上的每个节点都设成看得见。
      3. `verify_tree_greedy(tree_tokens, parents, target_argmax)`：`target_argmax[0]` 是目标模型在树根后面的 greedy 结果，`target_argmax[i + 1]` 是在节点 $i$ 后面的，一次带 mask 的前向全部算出；从树根起，先写下目标模型的结果，再看孩子里有没有和它一样的，有就走下去，没有就停。

      **容易错的地方。**

      - 编号和父节点错位：孩子要接在当前层的每个节点下面，并且先记下自己的编号再追加。
      - mask 只设了自己、没沿父节点往上走，或者写成了转置（祖先看见后代）。
      - `target_argmax` 错开一位：节点 $i$ 后面的结果在第 $i + 1$ 个。
      - 停下时忘了写目标模型自己的那个 token，或者不管匹不匹配都走第一个孩子。
      - 位置编码（这段代码里没有）要按深度给，不能按排开以后的下标。

      **怎么测。**

      - **编号。** `candidate_tree([2, 2])` 是 `[-1, -1, 0, 0, 1, 1]`，和本页图的 `candidateTree` 一样；路径数等于各层候选数之积。
      - **mask。** 链状的树就是因果 mask（下三角）；每个节点看得见的恰好是自己和祖先，例如两个头各取前 2 名时节点 2 看不见兄弟 3 和另一枝。
      - **验证。** 用前缀作种子的玩具目标模型，随机的树（兄弟节点的 token 互不相同）验证 300 次，写出的 token 和目标模型逐个 greedy 解码的结果相同，长度是最长匹配路径加 1；一个候选都没对时只写出目标模型的 1 个 token；一条全对的链全部接受再多 1 个；对的是第二名时也能沿它走下去。
related:
  - speculative-decoding
  - diffusion-lm
papers:
  - { title: "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads", arxiv: "2401.10774", year: 2024 }
  - { title: "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty", arxiv: "2401.15077", year: 2024 }
  - { title: "Hydra: Sequentially-Dependent Draft Heads for Medusa Decoding", arxiv: "2402.05109", year: 2024 }
  - { title: "Better & Faster Large Language Models via Multi-token Prediction", arxiv: "2404.19737", year: 2024 }
  - { title: "EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees", arxiv: "2406.16858", year: 2024 }
  - { title: "DeepSeek-V3 Technical Report", arxiv: "2412.19437", year: 2024 }
  - { title: "EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test", arxiv: "2503.01840", year: 2025 }
  - { title: "DFlash: Block Diffusion for Flash Speculative Decoding", arxiv: "2602.06036", year: 2026 }
  - { title: "Accelerating Speculative Decoding with Block Diffusion Draft Trees", arxiv: "2604.12989", year: 2026 }
  - { title: "DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation", arxiv: "2607.05147", year: 2026 }
  - { title: "Windowed-MTP: Removing the Full-Context Draft-KV Tax at Million-Token Context", arxiv: "2607.21535", year: 2026 }
  - { title: "XPress: Parallel Refinement for Diffusion Drafters in Speculative Decoding", arxiv: "2608.02438", year: 2026 }
  - { title: "DForkTree: Accelerating Speculative Decoding with Fork-Aware Block Diffusion Draft Trees", arxiv: "2611.12356", year: 2026 }
reviewed: false
updated: 2026-12-17
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import DraftHeadsPanel from '@/components/viz/DraftHeadsPanel';

## 直觉

投机解码要一个便宜的草稿先往后猜几个 token，目标模型一次前向验证（见「投机解码：draft–verify 与无损的拒绝采样」那一页）。草稿最直接的来源是另一个小模型，可它要另外训练和部署，分词和分布要和目标模型对得上，还要占显存、存自己的 KV cache。

目标模型自己最后的隐状态里已经有不少关于后面几个 token 的信息。在它上面加几个轻量的头或一层小网络，草稿就几乎不花时间，也猜得更准。分歧在于草稿 token 之间有没有依赖：Medusa 的每个头各猜一个位置、互不相读，靠候选树多押几种组合；EAGLE（Extrapolation Algorithm for Greater Language-model Efficiency）和 DeepSeek-V3 的 MTP（Multi-Token Prediction，多 token 预测）让后一个位置读前一个位置的结果，一步一步往下猜。

<mark>草稿头读目标模型的隐状态，几乎不花额外的时间。Medusa 的头并行地猜、候选组合成树，用树形 attention mask 一次验证；EAGLE 和 MTP 在隐状态上自回归。能否无损只看验证规则和主干改没改，和草稿怎么来无关。</mark>

## 图示

<Compare
  label="独立草稿模型、Medusa、EAGLE、MTP 给同样两个位置出草稿：各读什么、草稿之间有没有依赖、一轮里串行跑几次、给出几条候选路径"
  legend={[
    { tone: 'accent', label: '目标模型上一轮写出的 token（实心）和草稿（虚线框）' },
    { tone: 'latent', label: '草稿要跑的框' },
  ]}
  legendNote="三列是位置 t+1、t+2、t+3；主色的箭头是后一个位置读前一个位置的草稿"
  corner="做法"
  columns={[
    { label: '额外参数', hl: 'draft' },
    { label: '训练' },
    { label: '草稿自回归', key: true, hl: 'chain' },
    { label: '无损' },
    { label: '代表加速' },
  ]}
  rows={[
    { name: '独立草稿模型', cells: ['整个小模型', '另训或用现成的', '是', '能', '3.4 倍'] },
    { name: 'Medusa', cells: ['每头一层加输出矩阵', '只训头', '否', 'Medusa-1 能', '2.18 倍'] },
    { name: 'EAGLE', cells: ['一层 decoder', '只训草稿层', '是，在特征上', '能', '3.01 倍'] },
    { name: 'MTP', cells: ['每个深度一个块', '随预训练一起训', '是，深度之间', '能', '1.8 倍'] },
  ]}
  mobile="stack"
>
  <ComparePanel name="独立草稿模型" note="另一个小模型，从嵌入层到输出头都是自己的">
    <DraftHeadsPanel kind="draft" />
  </ComparePanel>
  <ComparePanel name="Medusa" note="每个头一层前馈层加自己的输出矩阵，各取前 2 名">
    <DraftHeadsPanel kind="medusa" />
  </ComparePanel>
  <ComparePanel name="EAGLE" note="同一个草稿层跑两次，嵌入层和输出头用目标模型的">
    <DraftHeadsPanel kind="eagle" />
  </ComparePanel>
  <ComparePanel name="MTP" note="DeepSeek-V3 的模块，嵌入层和输出头与主干共用">
    <DraftHeadsPanel kind="mtp" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到草稿的框、送进草稿的箭头、主色的箭头、Medusa 候选之间的连线或下面的读数上（手机上点一下），四个面板里同一种东西、读数、维度表里对应的一列和「手撕」里对应的一行（有的话）一起高亮。

示意：前缀写到位置 $t$，目标模型上一轮在位置 $t+1$ 写出了「很」，四种做法给位置 $t+2$、$t+3$ 出草稿，token 是随手取的。EAGLE 和 Medusa 实际都用候选树，图里 EAGLE 只画一条链；DeepSeek-V3 的 MTP 只有 1 个深度，图里画了 2 个。「无损」一列的「能」都指验证用精确的拒绝采样（温度 0 时按 greedy 比对）、目标模型本身不改。代表加速都相对逐个解码、batch 1：独立草稿模型取 2211.17192 表 2 的 `T5-XXL`（11B）配 `T5-small`，英德翻译、温度 0、一个 `TPU-v4`；Medusa-1 取 2401.10774 v3 的 `Vicuna-7B`（逐个解码用的是 Hugging Face 的默认实现）；EAGLE 取 2401.15077 v3 的 `LLaMA2-Chat 70B`、温度 0；这两项都是 `MT-Bench`，论文没写 GPU。MTP 取 DeepSeek-V3（2412.19437 §5.4.3）说的每秒生成的 token 数 1.8 倍，报告没写硬件、batch 和对照。各项的模型、硬件和评测都不同，只能看量级。

  </Fragment>
</Compare>

## 推导

**树形 attention mask。** 候选树的节点排成一段（按层编号，父节点总在孩子前面），节点 $i$ 能看见节点 $j$ 当且仅当 $j$ 是 $i$ 自己或 $i$ 的祖先；前缀和树根通过 KV cache 每个节点都看得见。链状的树（每层 1 个）就是普通的因果 mask。位置编码按深度给，所以同一层的兄弟用同一个位置。目标模型一次前向算出每个节点后面的分布：

- **温度 0**：从树根起，看孩子里有没有和目标模型的 greedy 结果一样的，有就走下去，没有就停，再写下目标模型在停下处的结果。同一个头的前几名互不相同，所以每一步最多一个孩子匹配，写出的和逐个 greedy 解码一样。
- **采样**：EAGLE 和 SpecInfer 在每个节点上逐个子节点做拒绝采样，被拒一次就把目标的分布换成残差再试下一个，全部被拒就从残差采，写出的分布不变。

**一次出一整块。** DFlash（2602.06036）用一个 5 层的 block diffusion 模型当草稿，把目标模型几层的隐状态注入草稿每一层的 K、V，一次前向给出一整块（块长 16）的草稿；块内的位置互相看得见，但每个位置给的是各自的边缘分布，不随块内别的位置取什么而变。在 `Qwen3-4B`、`Qwen3-8B` 上，MATH-500、温度 0 时最多约 6.1 倍，各任务平均温度 0 时 4.9 倍、温度 1 时 4.1 倍（H200，Hugging Face Transformers，相对逐个解码，batch 没写）。DDTree（2604.12989）在这些逐位置的分布上用一个堆按「整条前缀的概率」挑出给定节点数下最好的草稿树，用只看祖先的 mask 一次验证；它证明的最优是对「各位置独立」这个替代目标而言的，不是对真实的接受率。diffusion 语言模型本身见「Diffusion 语言模型：masked diffusion、LLaDA 与 block diffusion」那一页。

<Callout type="warn">
草稿怎么来不决定是否无损。精确的拒绝采样（树上逐个子节点做）和温度 0 时按 greedy 比对，输出都和目标模型一样；Medusa 的典型接受不保持分布，Medusa-2 这类和主干一起微调的做法改了目标模型本身。论文报的加速大多是 batch 1，且 GPU 常常没写；batch 大时验证多算的位置不再免费。
</Callout>

## 手撕

NumPy：`candidate_tree` 把各头的前几名组合成树、按层编号（和本页图里的 `candidateTree` 同一个规则），`tree_attention_mask` 让每个节点只看自己和祖先，`verify_tree_greedy` 按目标模型的 greedy 结果从树根往下走、接受最长的一条路径。测试检查链状的树就是因果 mask、每个节点恰好看见自己的祖先，以及验证写出的 token 和逐个 greedy 解码一样。

<AnnotatedCode src="inference/medusa_eagle_mtp.py" region="main" />
```

页面里的数（Design decision 9、10）：图里的读数（路径数、节点数、串行跑几次）和 `draft-heads-compare` 里的数都由 Task 7 的 `src/lib/draft-heads.ts` 定下来；MTP 每轮平均写出 $1 + \alpha$ 个是计划作者按每轮 1 个草稿推的，答案里写了「这是推算」。论文的数见「核对过的数字」：Medusa 写 v3（2.18 倍、2.83 倍、2.33 倍是 §3.1 的 `Vicuna-7B`、13B，对照是 Hugging Face 的默认实现；v1 和 arXiv 列表页的摘要是「2.3 到 3.6 倍」，v3 正文是「2.3 到 2.8 倍」，本页只用 §3.1 的数；64 个节点的稀疏树、5 小时、典型接受的阈值在 §2.3.1 和附录）；EAGLE 写 v3（2.7 到 3.5 倍是 v3 的摘要，v1 的摘要是另一组数；3.01 倍是表 1 的 `LLaMA2-Chat 70B`、`MT-Bench`、温度 0；1.5、1.9、2.8 倍是图 4 的消融；0.24B、0.99B 和 4 张 A100 训 1 到 2 天在 §4）；EAGLE-2 写 v2（置信度和接受率的 0.04、0.98 在 §3，3.05 到 4.26 倍是摘要，2.5 到 5 倍是表 1 的全部格子）；EAGLE-3 写 v3（6.47 倍是表 1 的 `Vicuna 13B`、HumanEval、温度 0，SGLang 团队的 1.38 倍和 0.93 倍是 §4.3 的表 3，v1 没有这一段）；Gloeckle 等只有 v1（3.0 倍、3.5 个 token、2.7 倍、batch 42 在 §3.2 和附录，12%、17% 是 13B 的 HumanEval、`MBPP`）；DeepSeek-V3 写 v2（MTP 的结构在 §2.2，损失权重 0.3、0.1 在 §4.2，85% 到 90% 和 1.8 倍在 §5.4.3）；Hydra 写 v2（v1 的摘要是 2.71 倍）；DFlash 写 v2（表 1，H200，Hugging Face Transformers，batch 没写）；DDTree 只有 v1。2026 年 6 月以后的四篇（2607.05147、2607.21535、2608.02438、2611.12356）只在以「**追问」开头的段落里（D36），而且只看了摘要；正文和图注只用 2026 年 6 月以前的论文（E11）。

本页的对比题 `draft-heads-compare` 比的是图里画出来的四种做法（读什么、串行跑几次、几条路径）和维度表的几列，是 Compare 页的对比题（Design decision 1）。

- [ ] **Step 10: speculative-decoding 的一句和 `related`，Task 6 的 spec**

`src/content/topics/inference/speculative-decoding.mdx`，`spec-dec-lossless` 答案里「- **候选树也可以无损。**」那一条的末尾：

原文：

```markdown
（多步投机采样，证明在 v2 的附录 A）。
```

改成：

```markdown
（多步投机采样，证明在 v2 的附录 A）。Medusa、EAGLE 怎样造这棵树、怎样用树形 mask 一次验证，见「Medusa、EAGLE 与 MTP：自带的草稿头」那一页。
```

`src/content/topics/inference/speculative-decoding.mdx`，`related`：

原文：

```yaml
  - constrained-decoding
papers:
```

改成：

```yaml
  - constrained-decoding
  - medusa-eagle-mtp
papers:
```

`tests/e2e/speculative-decoding.spec.ts`，指过来的页：

原文：

```ts
test('prefill-decode, sampling-strategies and constrained-decoding point here and back', async ({ page }) => {
```

改成：

```ts
test('prefill-decode, sampling-strategies, constrained-decoding and medusa-eagle-mtp point here and back', async ({ page }) => {
```

`tests/e2e/speculative-decoding.spec.ts`，同一个测试：

原文：

```ts
  const others = ['inference/prefill-decode', 'inference/sampling-strategies', 'inference/constrained-decoding'];
```

改成：

```ts
  const others = ['inference/prefill-decode', 'inference/sampling-strategies', 'inference/constrained-decoding', 'inference/medusa-eagle-mtp'];
```

- [ ] **Step 11: diffusion-lm 的一句和 `related`（第 4 批的页）**

`src/content/topics/architectures/diffusion-lm.mdx`，「推导」一节 block diffusion 那一段的最后一句：

原文：

```markdown
离自回归还有距离。
```

改成：

```markdown
离自回归还有距离。block diffusion 也被用作投机解码的草稿模型，一次前向给出一整块草稿，见「Medusa、EAGLE 与 MTP：自带的草稿头」那一页。
```

`src/content/topics/architectures/diffusion-lm.mdx`，`related`：

原文：

```yaml
related: [looped-transformers]
```

改成：

```yaml
related: [looped-transformers, medusa-eagle-mtp]
```

diffusion-lm 的 `reviewed`、`updated` 不改（这一页是第 4 批的，`reviewed: false`，等用户审）。`tests/e2e/diffusion-lm.spec.ts` 不查 `related` 的个数，不用改；本页的 spec 查两边互相指。

- [ ] **Step 12: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/medusa-eagle-mtp.spec.ts tests/e2e/speculative-decoding.spec.ts tests/e2e/diffusion-lm.spec.ts tests/e2e/samples.spec.ts tests/e2e/home.spec.ts`
Expected：`73 page(s) built`；`182 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: README**

`README.md`，联动 key 清单，在「mlp-backprop 的计算图节点」前面（Task 6 加的 speculative-decoding 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
medusa-eagle-mtp 的 `draft`（四个面板里草稿的框和维度表的「额外参数」一列）、`input`（送进草稿的箭头和「草稿读」那一行读数）、`chain`（后一个位置读前一个位置草稿的主色箭头、「串行跑」那一行读数和「草稿自回归」一列）、`tree`（Medusa 候选之间的连线、「候选」那一行读数和 `candidate_tree` 里记下父节点的一行）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」，在 `coding/mlp_backprop.py` 前面（Task 6 加的 `inference/speculative_decoding.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`inference/medusa_eagle_mtp.py`（Medusa 的候选树：各头的前几名按层两两组合、树形 attention mask、按目标模型的 greedy 结果验证一棵树，NumPy；测试检查编号和 medusa-eagle-mtp 页的图一样、路径数是各层候选数之积、链状的树就是因果 mask、每个节点恰好看见自己和祖先、随机的树上验证写出的和逐个 greedy 解码一样且接受的是最长的匹配路径、一个候选都没对时只写目标模型的 1 个 token、对的是第二名时也沿它走下去）、`coding/mlp_backprop.py`（NumPy
```

`pytest.ini` 不用改：这个解法不 import 别的目录。

- [ ] **Step 14: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  95 passed (95)`、`Tests  737 passed (737)`（本任务不加单元测试）；pytest `523 passed`；`73 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`983 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 98、对比 59、计算 54、开放 62、手撕 48，共 321 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/inference solutions/inference`
Expected：没有输出。

Run: `sed 's/`[^`]*`//g' src/content/topics/inference/medusa-eagle-mtp.mdx | grep -nwE "FA2|FA3|IO|GEMM|GEMV|COW|DRAM|SM|TBT|ITL|EP|PD|SSD|LRU|RDMA|AFD|DP|PP|FSM|DFA|PDA|CFG|EOS|GCD|TPU|API|BPE|XML|MT|TV|FC|LM|AR" | grep -v "{ title:"`
Expected：没有输出。（先去掉反引号里的内容：本页的 `MT-Bench`、`MBPP`、`TPU-v4`、`T5-XXL` 都在反引号里，不算。）

本页和改过的两页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
for f in src/content/topics/inference/medusa-eagle-mtp.mdx src/content/topics/inference/speculative-decoding.mdx src/content/topics/architectures/diffusion-lm.mdx; do
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
done
```

Expected：三页各一行 `… [] [] True` 和一行 `[]`。本页答案里 2026 年 6 月以后的 id 只在四段追问里（`draft-heads-mtp` 两段、`draft-heads-compare` 两段，人工看一遍）。

- [ ] **Step 15: 量表格、公式和代码块**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs inference/medusa-eagle-mtp/ inference/speculative-decoding/ architectures/diffusion-lm/; done
ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs inference/medusa-eagle-mtp/ inference/speculative-decoding/ architectures/diffusion-lm/
```

Expected：本页 1280 一行 `tables=[{"cw":760,"nat":628,"slack":132}] displays=0 cut=0`（维度表的余量 132px，亮暗一样；本页没有 display 公式），390 一行 `pageOverflow=0 scrollingDisplays=0`；speculative-decoding 和改之前一样（`minDisplaySlack=477`），diffusion-lm 也一样（`displays=5`、`minDisplaySlack=484`），390 都是 `pageOverflow=0 scrollingDisplays=0`。`pre-scroll` 的 `[1280]` 行：本页和 speculative-decoding 都是 `scrollingPre=[] scrollingAc=[]`；diffusion-lm 是 `scrollingAc=[{"i":0,"over":59}]`，改之前就是这样（旧页的 AnnotatedCode 滚动在 D62 的全站清单里，本计划不改，Step 11 只加了一句正文）。演练时 `verify_tree_greedy` 里原来一行写成 `child = next((i for i, p in enumerate(parents) if p == node and tree_tokens[i] == want), None)`，1280 上多出 110px，拆成 `kids = …` 和 `child = …` 两行、⚠️ 那一行写短以后是 `[]`。数字差几个像素没关系，余量是负的才要改。

- [ ] **Step 16: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/inference/medusa-eagle-mtp/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗）：
- 图：电脑上 2 × 2，手机上一列，面板之间没有箭头。每个面板三列 t+1、t+2、t+3，左上是主色实心的「很」，底下是目标模型和左上角的「隐状态」。独立草稿模型没有从隐状态出来的箭头，两个「小模型」之间是主色的箭头；Medusa 两条箭头从隐状态分别通到「头 1」「头 2」，没有读「很」的箭头，t+2、t+3 各两个虚线框（「好」「热」和「，」「啊」），「很」到 t+2、t+2 到 t+3 有 6 条细线；EAGLE 两个「草稿层」之间写着「特征」，MTP 的「模块 1」「模块 2」之间写着「隐状态」。读数三行：草稿读什么、串行跑几次、候选几条路径几个节点（独立草稿模型 token / 2 / 1 条 2 个，Medusa 隐状态 / 1 / 4 条 6 个，EAGLE 和 MTP 隐状态和 token / 2 / 1 条 2 个）。
- 维度表六列：做法、额外参数、训练、草稿自回归、无损、代表加速；代表加速是 3.4 倍、2.18 倍、3.01 倍、1.8 倍，图注写了每个数的模型、评测、温度和硬件（没写的写了「没写」）。
- 鼠标移到草稿的框上：四个面板的框和维度表「额外参数」一列一起高亮；移到主色的箭头上：三个面板的主色箭头、四行「串行跑」和「草稿自回归」一列；移到 Medusa 的细线上：细线、四行「候选」和「手撕」里 `parents.append(p)  # @hl:tree` 一行；移到那一行代码上反过来。
- `draft-heads-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。正文里 KV、GPU、LLM、TPOT、HF 之类的缩写弹出说明，`EAGLE`、`MTP` 弹出说明但不带「详解」链接（当前页就是）。speculative-decoding、diffusion-lm 两页各多了一句指过来，`related` 里多了本页，那两页的 `EAGLE`、`MTP` 说明里有指到本页的链接。
- 390 宽：图缩到屏宽，面板里的字不出框；维度表按 `stack` 排成一张张卡片；页面没有横向滚动，展开所有答案也没有。
- 暗色主题：主色的「很」、虚线框、主色的箭头和读数里的数字都看得清，草稿框的描边是 `--viz-latent`。
- 模块页 `/inference/` 第十一张卡片写「5 道面试题 · 含手撕」；首页「推理优化」写「11 个知识点 · 58 题」，「手撕代码」写「54 个知识点 · 53 题」。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 17: 提交**

```bash
git add solutions/inference/medusa_eagle_mtp.py solutions/inference/test_medusa_eagle_mtp.py tests/e2e/medusa-eagle-mtp.spec.ts src/content/topics/inference/medusa-eagle-mtp.mdx src/data/glossary.ts src/content/topics/inference/speculative-decoding.mdx tests/e2e/speculative-decoding.spec.ts src/content/topics/architectures/diffusion-lm.mdx README.md
git commit -m "feat: medusa-eagle-mtp topic, the eleventh page of the inference module, with Medusa heads and their candidate tree, the tree attention mask, typical acceptance and what stays lossless, EAGLE drafting on features with the token shifted by one, the dynamic draft trees of EAGLE-2 and the training-time test of EAGLE-3, multi-token prediction from parallel heads to the sequential MTP modules of DeepSeek-V3 used as drafts, and the four ways of drafting compared, and the candidate tree, its mask and greedy tree verification in NumPy, tests and E2E; register MTP and EAGLE; link it from speculative-decoding and diffusion-lm"
```

---

## 依赖已有页面的原文

下面 11 条原文在 8c 开始以前就在仓库里，一共用了 21 次：
- 6 条在 8a 之前就有（第 1 批以来的各份计划写的），用了 16 次：README 里 12 次（图组件清单、联动 key 清单、现有的解法三条各 4 次），`src/data/glossary.ts` 的词条列表末尾 2 次，self-consistency 的一句和 `related` 各 1 次。
- 1 条在 8a 的页面上（prefill-decode 的「（比如投机解码的验证）」），用 1 次，标了「8a 页面，执行前要复核」。
- 2 条在 8b 改过的行上（prefill-decode 的 `related` 末尾、`tests/e2e/prefill-decode.spec.ts` 里 `#related a` 的个数），各用 1 次，标了「8b 页面，执行前要复核」。8c 只锚 `related` 的行和 README 的清单，不锚 8b 页面的正文。
- 2 条在第 4 批的 diffusion-lm 上（一句和 `related`），各用 1 次。

计划作者在 `main` 的 `78af3a2`（8b 合并、审核修正都做完）上逐条确认过，每条都恰好出现一次。同一条原文用了几次的（README 的三条、词条列表末尾），每次插入以后原文还是恰好一次、位置不变，后面的任务照样对得上。

`main` 在 8c 开始前还可能有只改措辞的提交。开始前在本分支上跑一遍，每行都应该打印 `1`：

```bash
grep -cF '  - `MlpBackpropStepper`（' README.md
grep -cF 'mlp-backprop 的计算图节点' README.md
grep -cF '、`coding/mlp_backprop.py`（NumPy' README.md
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("  ],\n  ignore: [\x27KB\x27, \x27MB\x27, \x27GB\x27, \x27TB\x27],"))'
grep -cF '估计的是调整过的分布）。' src/content/topics/reasoning/self-consistency.mdx
grep -cxF 'related: [chain-of-thought, test-time-scaling, bon-beam-mcts, parallel-thinking]' src/content/topics/reasoning/self-consistency.mdx
grep -cF '（比如投机解码的验证）' src/content/topics/inference/prefill-decode.mdx
python3 -c 'print(open("src/content/topics/inference/prefill-decode.mdx", encoding="utf-8").read().count("  - pd-disaggregation\npapers:"))'
grep -cF "  await expect(page.locator('#related a')).toHaveCount(4);" tests/e2e/prefill-decode.spec.ts
grep -cF '离自回归还有距离。' src/content/topics/architectures/diffusion-lm.mdx
grep -cxF 'related: [looped-transformers]' src/content/topics/architectures/diffusion-lm.mdx
```

有一条打印 `0`（或大于 `1`）时，按下面对应的一条处理：意思不变、位置不变，只把原文换成文件里现在的写法；改了什么记进「8c 决定」。

1. **README 图组件清单**（Task 1、3、5、7）：四条新的组件说明都加在 `MlpBackpropStepper` 那一条前面（清单里最后一个图组件，8b 加的 `PdTimelinePanel` 那一条后面），按 Task 1、3、5、7 的顺序。对不上时，加在清单最后一条图组件的前面。
2. **README 联动 key 清单**（Task 2、4、6、8）：都加在「mlp-backprop 的计算图节点」前面（清单里最后一个页面，8b 加的 pd-disaggregation 一段后面），按 Task 2、4、6、8 的顺序。对不上时，加在清单最后一个页面的前面，句号不动。
3. **README「现有的解法」**（Task 2、4、6、8）：都加在 `、`coding/mlp_backprop.py`（NumPy` 前面（8b 加的 `inference/pd_disaggregation.py` 后面）。对不上时，加在最后一个 `inference/` 解法的后面。
4. **`src/data/glossary.ts` 词条列表的末尾**（Task 4、8）：`JSON`、`MTP`、`EAGLE` 依次加在词条数组的最后一条（8b 加的 `PD`）后面、`],` 之前。`ignore` 那一行变了时，同样加在数组的 `],` 前面；某个缩写已经登记时不重复加，只确认它的 `topic` 是本计划写的那一页（开始前的 readiness 检查已经确认这三个都没登记）。
5. **self-consistency 的一句**（Task 2，第 3 批，等用户审）：`sc-what` 答案里讲蒙特卡洛估计的那一段，括号「（严格说要按模型原本的分布采样；论文给 `PaLM` 540B 用的是温度 0.7、只在概率最高的 40 个 token 里采，估计的是调整过的分布）」的末尾、右括号之前加「；温度和截断怎样改分布，见「采样策略：temperature、top-k、top-p 与 min-p」那一页」。这一句被改写时，加在讲温度 0.7 和前 40 个 token 的那个括号里。`reviewed`、`updated` 不动。
6. **self-consistency 的 `related`**（Task 2）：在现有的列表最后加 `sampling-strategies`（加完是 5 个）。
7. **prefill-decode 的「（比如投机解码的验证）」**（Task 6，8a 页面，执行前要复核）：`prefill-code` 答案里讲 mask 的那一条（「一次 decode 多个 token 时（比如投机解码的验证），mask 要按右下角对齐」），把括号换成「（比如投机解码的验证，见「投机解码：draft–verify 与无损的拒绝采样」那一页）」。这句被改写时，在讲「一次 decode 多个 token、mask 按右下角对齐」的那一句里加同样的指向。
8. **prefill-decode 的 `related`**（Task 6，8b 页面，执行前要复核）：在 `  - pd-disaggregation`（8b 的 Task 8 加的）和 `papers:` 之间加 `  - speculative-decoding`。`related` 被改写时，在现有的列表最后加这一项（加完是 5 个）。
9. **`tests/e2e/prefill-decode.spec.ts` 的 `#related a`**（Task 6，8b 页面，执行前要复核）：个数从 4 改成 5。这一行被改写时，按同样的意思改：`#related a` 的个数等于 prefill-decode 的 `related` 的项数。
10. **diffusion-lm 的「离自回归还有距离。」**（Task 8，第 4 批，等用户审）：「推导」一节 block diffusion 那一段（2503.09573 的困惑度上界、20.73、21.68、22.27）的最后一句后面加「block diffusion 也被用作投机解码的草稿模型，一次前向给出一整块草稿，见「Medusa、EAGLE 与 MTP：自带的草稿头」那一页。」这一句被改写时，加在那一段的末尾。`reviewed`、`updated` 不动。
11. **diffusion-lm 的 `related`**（Task 8）：在现有的列表最后加 `medusa-eagle-mtp`（加完是 2 个）。

另外 14 处原文是本计划写的，照抄前面的任务就一定对得上：
- Task 4 改 Task 2 写的：sampling-strategies 的「截断留下一个集合 $V$，在 $V$ 里重新归一化：」一句和 `related`、`tests/e2e/sampling-strategies.spec.ts` 的测试名。
- Task 6 改 Task 2、4 写的：sampling-strategies 的「只是两个分布差得越远，草稿被接受得越少。」一句和 `related`（Task 4 改过的那几行）、`tests/e2e/sampling-strategies.spec.ts` 的测试名和 `others`（Task 4 改过的）、constrained-decoding 的「所以它不是无损的。」一句和 `related`、`tests/e2e/constrained-decoding.spec.ts` 的测试名和 `others`。
- Task 8 改 Task 6 写的：speculative-decoding 的「（多步投机采样，证明在 v2 的附录 A）。」一句和 `related`、`tests/e2e/speculative-decoding.spec.ts` 的测试名和 `others`。

## 已知的取舍

- **对比题（Design decision 1，E12）。** sampling-strategies、speculative-decoding 是 Explorable 页、constrained-decoding 是 Stepper 页，也各写了一道对比题（`sampling-compare`、`spec-dec-compare`、`constrained-compare`），照 6a–8b 的做法。用户不同意时，把它们的 `type` 改成「概念」、题干去掉「对照本页「图示」一节，」，对应 spec 里 `.qi__fig` 和 `data-type="对比"` 的计数改成 0；三道都改时题库变成概念 101、对比 56。
- **采样的顺序照代码，不照 min-p 论文的说法（Design decision 4）。** min-p 论文说 Hugging Face 把温度放在截断之后；transformers 主分支的代码是温度在前。页面照代码写，并写明论文的说法和代码不一致。vLLM 的温度和 min-p 的先后没核对到（`vllm/v1/sample/sampler.py` 取不到），页面不写 vLLM 的顺序。
- **Qrita 和 vLLM 主分支。** 2026-12-17 的 vLLM 主分支 `topk_topp_triton.py` 里没有 Qrita 的 pivot 代码（是 radix select 和直方图），页面只写论文在 vLLM 上测的数和对照，不写「vLLM 默认用 Qrita」。
- **玩具自动机只有一条路径（Design decision 12）。** constrained-decoding 的语法只有一个数字字段，第 ⑤ 步的扭曲是「1 后面还能接 7」这一处；真实的 JSON Schema 有很多分叉，扭曲的程度随 schema 和模型变，图注写「示意」。
- **独立接受的公式只是估算（Design decision 8）。** 图和 `spec-dec-calc` 都用 τ = (1 − α^(γ+1)) / (1 − α)；真实的接受率随位置和内容变、相邻位置相关，batch 大时验证也不再免费。图注、答案和 Callout 都写了这两个假设，`spec-dec-gamma` 讲 batch 大时的取舍。
- **`spec-dec-compare` 里查 n-gram 的接受率是假设的。** 照抄输入和对话两种负载下的 α 没有论文给出统一的数，题干和答案都写「假设」。
- **medusa-eagle-mtp 的图只画两个草稿位置、一条链（Design decision 12）。** EAGLE 实际用候选树、DeepSeek-V3 的 MTP 只有 1 个深度，图注写明；Medusa 每个头只取前 2 名（论文默认 64 个节点的稀疏树）。
- **维度表的「代表加速」不能直接比。** 四个数的模型、硬件、评测都不同（`T5-XXL` 在 `TPU-v4` 上、`Vicuna-7B`、`LLaMA2-Chat 70B`、DeepSeek-V3 没写设置），图注逐个写了设置，答案说只能看量级。
- **Medusa 的「无损」一格写「Medusa-1 能」。** Medusa-2 和主干一起微调、典型接受不保持分布；论文没说表 1 用的是哪种接受规则，答案照实写。
- **`medusa_eagle_mtp.py` 只做 greedy 的树验证。** 采样时要逐个子节点做拒绝采样（EAGLE 附录 A.2、SpecInfer），代码的 ⚠️ 注释和答案写了；多步投机采样的完整实现在 speculative-decoding 那一页的思路上推广，不另写。
- **只读了摘要的论文（Design decision 18）。** 2026 年 6 月以后的 10 篇都只在面试追问里，措辞照摘要；单作者的（2609.15476、2609.23742、2607.21535）写明。
- **2502.05111 不进 `papers`。** 前沿文件 E11 列了它；核对以后它的数只对 SynCode、离线时反而比 Outlines 慢，页面没有用到，`papers` 只放页面里按 id 引用的论文。
- **diffusion-lm 的 AnnotatedCode 在 1280 上滚动 59px。** 这是改动之前就有的（D62 的全站清单），本计划只在正文里加一句，不碰代码。
- **8a、8b 页面上的改动。** prefill-decode 的一处纯文字换成指向，锚只取最短的一小段；`related` 和 spec 的那两行是 8b 改过的，按「依赖已有页面的原文」第 7–9 条处理。
- **inference 模块里还没有的页面、hardware 等模块还不存在。** 本计划的新页面只写事实，不指向它们（Design decision 3）；8d 写量化和 MoE 推理时，再把这四页里相关的纯文字换成指向。
- **演练的日志和本计划的备份在同一个目录。** `.superpowers/sdd/8c-logs/` 里已经有计划作者的日志和快照；执行时的备份文件名（`*.py.bak`、`*.ts.bak`、`*.tsx.bak`）和它们不冲突。

## Self-review

- **覆盖：** 前沿文件 D 表第 8–11 行的知识点、order、图、手撕、题数都有对应的任务（Task 1–8）；D 节之后「8c」一条的反向链接（self-consistency、diffusion-lm）在 Task 2 和 Task 8；建议的 `related`（prefill-decode 加 speculative-decoding，sampling-strategies、constrained-decoding、speculative-decoding、medusa-eagle-mtp 两两互指，self-consistency、diffusion-lm 各加一页）在 Task 2、4、6、8；8a 页面上的纯文字换成指向在 Task 6；缩写（登记 `JSON`、`MTP`、`EAGLE`；不写自动机和文法的缩写和 8a、8b 列的那些）在 Task 4、8 和每个页面任务的完整检查里；写作口径（什么时候无损、独立接受的假设、加速带设置、接受率和接受长度分开、采样的顺序照代码）在 Design decision 4、7、8、10、11 和四页的内容里；[记忆] 的条目都在「核对过的数字」里；E4、E5、E10–E13、E15 都在 Design decisions 里有对应的一条；「8a 审核后确认的事实」和「8b 审核后确认的事实」在 Global Constraints 和各任务里。
- **占位：** 计划里没有「TBD」「待补」；每个新文件都给了完整内容，每处修改都有原文和改成。
- **一致性：** 联动 key 在图（`src/lib/`、组件）、单元测试、解法的 `@hl`、MDX 的维度表和图注、E2E、README 里写法一致（`temp`、`topk`、`topp`、`minp`、`renorm`；`index`、`eos`、`mask`、`walk`、`jump`；`accept`、`tokens`、`speedup`、`best`；`draft`、`input`、`chain`、`tree`）。TS 和 Python 是同一组规则，测试锁定的数相同：两个预设在同样设置下留下的 token 和概率；同一个玩具自动机的索引、mask 和 jump-forward；同样的 α、γ、c 下的 τ、加速和最好的 γ；同样的 `sizes` 下的候选树编号。
- **数字：** 每个任务的 Vitest、pytest、页面、E2E、题库数字和「预期的数字」一节一致，增量逐个任务对过（15 + 15 + 9 + 8 个单元测试，17 + 10 + 9 + 7 个 pytest，四页的 spec 各 8 个 × 2 个项目加 samples 2 个，5 + 5 + 6 + 5 道题）。
- **重放：** 计划的文字在 `78af3a2` 的一份新副本上从 Task 1 重放到 Task 8，每个任务的提交信息和演练树一样，最后的 tree 和演练树逐字节相同（见「8c 决定」）。
