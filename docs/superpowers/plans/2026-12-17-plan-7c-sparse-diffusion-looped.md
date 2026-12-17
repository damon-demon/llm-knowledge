# Plan 7c：稀疏 attention、diffusion 语言模型与循环 Transformer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 4 批（architectures 模块，D24、D42）的第三份、也是最后一份计划。7c 写可训练稀疏 attention、diffusion 语言模型和循环 Transformer 三个知识点，共 15 题，是 architectures 模块的第 8 到第 10 页。另外按前沿文件 D 节之后「7c」一条，从已审的 attention-variants、7b 的 hybrid-architectures 和 6b 的 latent-reasoning 指过来；循环 Transformer 是前沿文件 E8 建议新增的知识点，spec 第 43 行和 `modules.yaml` 里 architectures 的描述一起补上。

本计划登记两个缩写：`NSA`、`DSA`（`topic: 'sparse-attention'`）。做完以后 architectures 模块有 10 个知识点、53 道题，第 4 批的内容写完。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「7c 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-17-plan-7c-sparse-diffusion-looped.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `sparse-attention`（可训练稀疏 attention：NSA、MoBA 与 DSA） | 8 | Compare（`SparseMaskPanel`，三个面板，示意）：16 个 token 的因果 attention、块长 4。NSA（压缩分支粗读每个完整的块，选择分支读当前块和另 1 块，滑动窗口读最近 4 个 token）、MoBA（当前块和按块内 key 均值选的 1 块）、DSA（indexer 选打分最高的 4 个 token）各让每个 query 逐个读哪些 key（94、88、58 对，全读是 136 对），为了挑先打多少分（28 个块摘要、24 个块、136 对），KV 存多少（都是 16 个 token）；维度表 3 行 × 4 列 | 必做，PyTorch：`sparse_attention.py`（`causal`、`block_topk_mask`、`token_topk_mask`、`sparse_attention`，mask 用 `torch.where`） | 5 |
| `diffusion-lm`（Diffusion 语言模型：masked diffusion、LLaDA 与 block diffusion） | 9 | Stepper（`RemaskStepper`，5 步，示意）：8 个 token 的回答。① 全是 `[MASK]`；② 一次前向同时预测所有被遮住的位置；③ 留下置信度最高的 2 个、其余重新遮住；④ 4 轮全部揭开（揭开的位置依次是 0 和 7、1 和 6、3 和 5、2 和 4，不是从左到右）；⑤ 块长 4 的 block diffusion（块 1 揭开以后固定、K 和 V 缓存起来，块 2 再去噪） | 必做，PyTorch：`diffusion_lm.py`（`mask_tokens`、`mdlm_loss`、`commit_count`、`remask_sample`，可选 block 模式） | 5 |
| `looped-transformers`（循环 Transformer：参数共享的深度与 Mixture-of-Recursions） | 10 | Compare（`LoopDepthPanel`，三个面板，示意）：6 个 token 走过同样的等效深度 8 层。标准 8 层；前段 1 层、2 层的循环块走 3 遍、后段 1 层；MoR（router 每一遍只留下 6、4、2 个 token）。独立的层 8、4、4，每个 token 过的层数（MoR 是 8、4、6、8、6、4），层计算和 KV 份数都是 48、48、36；维度表 3 行 × 5 列 | 可选，做了，PyTorch：`looped_transformers.py`（`mor_forward`）。没有手撕题，只有「手撕」一节（Design decision 7） | 5 |

**Architecture:**
- **Task 1、3、5 是三张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `SparseMaskPanel`、`LoopDepthPanel` 是 Compare 面板里的静态组件（构建时渲染，不加 `client:` 指令），按 `kind` 画一个面板；`RemaskStepper` 是 Stepper（`client:visible`），画图的是命名导出的 `RemaskFigure({ step })`，单元测试直接渲染它，不经过按钮。
- **Task 2、4、6 各写一个知识点：** 解法和 pytest（`solutions/architectures/`）、内容（MDX）、E2E，以及已有页面的指向和 `related`。代码里带 `@hl` 的行和图联动。
- **已有页面只改指向和 `related`：** 一共 19 处「原文 / 改成」。17 处的原文在 7c 之前就有，锚在 11 个位置上：README 的三个固定位置（图组件清单、联动 key 清单、现有的解法）各用 3 次；`src/data/glossary.ts` 的词条列表末尾、attention-variants 的 `related`、hybrid-architectures 的 `related`、`tests/e2e/hybrid-architectures.spec.ts` 的一行、latent-reasoning 的一句和 `related`、spec 第 43 行、`modules.yaml` 的一句各用 1 次。另外 2 处的原文是本计划 Task 4 写的（diffusion-lm 的 `related` 和一句）。前一类在末尾「依赖已有页面的原文」一节逐条列出，每条都给了对不上时怎么办。`src/styles/viz.css` 另有 3 处「末尾追加」（Task 1、3、5），不用原文。
- **缩写和 `related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改；反向链接排在新页面写好以后（Task 6 的 Step 9 在 Step 8 写页面之后），否则构建会因为 `related` 指向不存在的页面而失败。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9。三个解法都用 PyTorch（已经是依赖）。`test_sparse_attention.py` 从 `solutions/transformer/attention_basics.py` 导入 NumPy 的 `causal_mask`、`sdpa` 做对照（`pytest.ini` 的 `pythonpath` 已经有 `solutions/transformer`，不用改）。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 architectures 那一行（第 43 行，Task 6 补「循环 Transformer」）、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Stepper）、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch4-frontier.md`。相关的条目：
  - A 节：A8 sparse-attention、A9 diffusion-lm、A10 looped-transformers，以及它们引用的 B、C 条目。
  - D 节：表格的第 8–10 行和表格之后的说明（E11 可建性核对里三页的论文清单、7c 的反向链接、建议的 `related`、题目 id 前缀 `sparse-attn-`、`dlm-`、`loop-`、解法文件名、要登记和不要写的缩写、可复用的图元、写作口径、要核对的 [记忆] 条目）。
  - E 节（全部按建议执行，D42）：E6（稀疏 attention 的边界）、E7（diffusion-lm 的边界）、E8（新增 looped-transformers）、E9（DeepSeek-V4 按 id 算窗口内）、E10（已审页面只做最小改动）、E11、E12（对比题）、E13（示意数据）、E14（diffusion-lm 的 `related`）、E15（2026 年 6 月以后的论文只放面试追问）。
- 第 1 批约定和 5a–7b 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5c 审核后确认的事实」里的公式宽度规则、「5d 审核后确认的事实」里 `torch.where` 和「推测」的写法、「6a」「6b」「6c」「7a」「7b 审核后确认的事实」，以及「7b 决定」里踩到的坑）。
- 上一份计划：`docs/superpowers/plans/2026-12-17-plan-7b-linear-ssm-hybrid.md`，格式和检查顺序与本计划一样。
- 内容范例：`src/content/topics/architectures/deltanet-family.mdx`（Compare + 维度表）、`src/content/topics/architectures/linear-attention.mdx`（Compare 面板里的格子图）、`src/components/viz/DeltaRulePanel.tsx` 和 `src/lib/delta-toy.ts`（静态面板的写法）、`src/components/viz/Stepper.tsx` 和 `src/components/viz/MismatchStepper.tsx`（Stepper 的写法）、`src/components/compare/Compare.astro`、`solutions/transformer/attention_basics.py`（Task 2 的对照）、`src/content/topics/reasoning/latent-reasoning.mdx`（「循环深度」一条，Task 6 指过来）。

**前置条件和分支：** 7b（`plan-7b-linear-ssm-hybrid` 分支上的 8 个任务和审核修正 `13256df`、`d1048b0`、`d5101aa`）已经合进 `main`（`d5101aa`）；本计划提交在 `plan-7c-sparse-diffusion-looped` 分支上（控制方从 `main` 建），执行也在这个分支上。开始前确认：

```bash
git switch plan-7c-sparse-diffusion-looped
test -f docs/superpowers/plans/2026-12-17-plan-7c-sparse-diffusion-looped.md && test -f docs/superpowers/plans/2026-12-17-plan-7b-linear-ssm-hybrid.md && grep -q "^title: 混合架构：线性层与 attention 层怎么配比$" src/content/topics/architectures/hybrid-architectures.mdx && grep -q "^title: MHA / MQA / GQA / MLA$" src/content/topics/transformer/attention-variants.mdx && grep -q "^title: Latent reasoning：连续思维与循环深度$" src/content/topics/reasoning/latent-reasoning.mdx && grep -q "^title: SDPA 与 causal mask$" src/content/topics/transformer/attention-basics.mdx && grep -q "^def causal_mask" solutions/transformer/attention_basics.py && grep -q "^def sdpa" solutions/transformer/attention_basics.py && grep -q "term: 'SWA'" src/data/glossary.ts && ! grep -q "term: 'NSA'" src/data/glossary.ts && ! test -e src/content/topics/architectures/sparse-attention.mdx && ! test -e solutions/architectures/sparse_attention.py && echo "ready for plan 7c"
```

Expected：打印 `ready for plan 7c`。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **任务顺序和 order。** `SparseMaskPanel`（Task 1）→ sparse-attention（2）→ `RemaskStepper`（3）→ diffusion-lm（4）→ `LoopDepthPanel`（5）→ looped-transformers（6）。order 按前沿文件 D 表：8、9、10，排在 7b 的四页后面。diffusion-lm 在 Task 4 时 `related` 是空的，Task 6 和 looped-transformers 一起改成 `[looped-transformers]`。
2. **2026 年 6 月以后的论文（arXiv 编号 2606 起）严格只放进面试追问（D36、E11、E15）。**
   - 它们不出现在 keyPoints、stats、summary、正文的 `Callout`、「直觉」「推导」、图注和图里的文字里（D39）；只在题目答案里以「**追问：…**」开头的段落里出现，写成「2026 年的 2611.21917」，限定词照搬摘要（「摘要说」「报告」「认为」），版本不同时标版本。本计划用到的：sparse-attention 的 2606.13392（v2）、2606.19348、2608.01662、2608.30320、2611.03768、2611.21917（v2）；diffusion-lm 的 2606.19005、2606.25331、2606.26493（v2）、2611.24636；looped-transformers 的 2606.04438（v2）、2609.01343（v3）、2610.07591（v2）、2611.05234、2611.39694（v2）。preprints.org 上的循环模型综述没有 arXiv 编号，只在 `loop-matching` 的一段追问里按标题提及，不进 `papers`。
   - DeepSeek-V4（2606.19348）的 v1 日期是 2026 年 4 月，按 E9 一律按 id 处理，算窗口内，只进追问；sparse-attention 的 DSA 正文只依据 2512.02556。
   - 2602.15014、2603.28458、2605.07363、2605.07721 早于 2026 年 6 月，可以进正文和 keyPoints；照年份规则写 `year: 2026`。
3. **对比题：三页各一道，照 6a–7b（E12）。** `sparse-attn-compare`、`loop-compare` 是 Compare 页；`dlm-compare`（第 4 步的整段去噪和第 5 步的 block diffusion：每一轮看得见哪些位置、每次前向算几个位置、哪些 K、V 能缓存、揭开的顺序）是 Stepper 页的。题干都以「对照本页「图示」一节，…」开头，只比图里画出来的东西。**要用户在批次审核时确认 `dlm-compare`**：不同意的话改成「概念」题（id、题数不变），`diffusion-lm.spec.ts` 里「↑ 回看图示对比」的计数（`.qi__fig`）和 `data-type="对比"` 的计数改成 0。
4. **sparse-attention 的图（Task 1，`SparseMaskPanel`，示意）。** 16 × 16 的格子，行是 query、列是 key，右上的 120 格是看不见的未来（表面色、虚线描边）。最上面一行是每个 key 自己的打分（`fill-opacity` 就是打分），key 0 是开头的 token、key 9 是一个孤立的高分 token；打分再加一点「越近越相关」。块长 4、选 2 块（含当前块）、窗口 4、选 4 个 token，都按 16 个 token 取得很小。NSA 和 MoBA 在玩具里用同一个块打分（块内打分的平均），压缩块和选择块一样长、不重叠。最后 4 行里 key 9 所在的块被块内平均拉低，MoBA 选不到 key 9，DSA 从第 9 行起都选中了它。联动 key：`block`、`win`、`token`、`kv`。
5. **diffusion-lm 的图（Task 3，`RemaskStepper`，示意）。** 提示「周末做什么？」，回答 8 个 token（我 们 明 天 去 公 园 。），去噪 4 轮、每轮揭开 2 个，第 $k$ 轮揭开 $\lfloor 8k/4 \rfloor - \lfloor 8(k-1)/4 \rfloor$ 个。置信度是一张固定的 4 × 8 的表（`DLM_CONF[r][p]` 是回答里已经揭开 $2r$ 个 token 时位置 $p$ 的置信度），玩具模型只看已经揭开了几个；第 1 轮位置 2 猜成「今」、置信度 0.35，被重新遮住，第 2 轮才预测成「明」。第 5 步换成块长 4 的 block diffusion：揭开的位置依次是 0 和 1、2 和 3、5 和 7、4 和 6，模型看得见的回答长度是 4、4、8、8。联动 key：`pred`、`keep`、`block`。
6. **looped-transformers 的图（Task 5，`LoopDepthPanel`，示意）。** 6 个 token，等效深度 8 层（前段 1 层、2 层的循环块走 3 遍、后段 1 层，对应 MoR 的 Middle-Cycle）。MoR 的打分是一张固定的 3 × 6 的表（`LP_SCORES`），按层级 top-k 留下 6、4、2 个 token：只在上一遍留下的 token 里挑，第 3 遍 token 5 的打分最高（0.95），但它第 2 遍已经退出，不能回来。每个 token 走的遍数是 3、1、2、3、2、1，过的层数是 8、4、6、8、6、4。一个 token 过一层算一次层计算、存一份 K、V；循环面板按每一遍各存一份算（Ouro 的默认做法），MoR 只为走到这一遍的 token 存（2507.10524 的 recursion-wise caching）。退出以后跳过的格子用表面色填充、`--viz-muted` 虚线描边：不用 `fill: none`，否则这些格子接不到鼠标，E2E 的 `point()` 会超时。联动 key：`shared`、`exit`、`route`、`kv`。
7. **解法和测试。**
   - `sparse_attention.py`（Task 2）：`causal(T)`、`block_topk_mask(block_scores, B, k)`（MoBA 的做法：当前块必选、算在 $k$ 里，未来的块不选、也不占名额）、`token_topk_mask(index_scores, k)`（DSA 的做法，看得见的不足 $k$ 个时全选）、`sparse_attention(q, k, v, mask)`（用 `torch.where` 把没选的位置设成 $-\infty$）。测试 11 个（含参数化）：$k$ 不小于块数时等于完整的因果 attention（和 `attention_basics` 的 `sdpa` 对照）；块级 mask 不看未来；当前块总在、算在 $k$ 里；token 级每个 query 恰好选 $k$ 个（不足 $k$ 个时全选）；没读的 key 不影响输出；改未来的 token 不改过去的输出；和 Task 1 的 TS 用同一组打分（`IMP`），选出同样的格子。
   - `diffusion_lm.py`（Task 4）：`mask_tokens`、`mdlm_loss`（只在被遮住的位置算交叉熵，除以 $t \cdot L$，照 LLaDA 算法 1）、`commit_count`、`remask_sample`（已经揭开的位置置信度设成 $-\infty$；block 模式只把当前块为止的序列喂给模型）。测试 13 个：$t = 1$ 时全部遮住；损失只来自被遮住的位置、$t$ 减半时加倍；每轮揭开的个数加起来正好是回答长度（$L = 10$、$N = 4$ 时是 2、3、2、3）；知道原文的模型能恢复原文；揭开的 token 以后不变；block 模式不改动已固定的块；和 Task 3 的 TS 用同一张置信度表（`CONF`），两种模式揭开的顺序一样。
   - `looped_transformers.py`（Task 6）：`mor_forward(prelude, block, coda, router, x, capacities)`，上一遍没留下的 token 用 `torch.where` 把打分设成 $-\infty$，再取 top-k、按原来的顺序排好，用 `index_copy` 写回。测试 9 个：所有 token 都留下时等于手动展开的循环；和 Task 5 的 TS 用同一张打分表（`SCORES`），挑出同样的深度；退出的 token 不再回来、状态不变；循环块按原来的顺序只看到留下的 token，总数是各 token 遍数之和（12）；router 的打分乘在输出上；容量逐步不增，否则 `ValueError`。
   - 三组孪生实现（选块和选 token、低置信度重遮、层级 top-k）两边都有能区分方案的测试：每个「确认测试抓得住典型的错误」一步写了另一边对应的那个错误。
   - looped-transformers 的手撕在前沿文件里是可选的，这里做了，但不出手撕题：页面有 `## 手撕` 一节和 `AnnotatedCode`，题目是概念 2、对比、计算、开放各 1。站点的 `hasCoding` 看到 `## 手撕` 一节，模块页照样标「含手撕」，首页「手撕代码」的卡片多 1 个知识点、不多题。
8. **联动 key**（每页里一个 key 只表示一种东西，见下表）。
9. **缩写。** 登记 `NSA`、`DSA`（`topic: 'sparse-attention'`，Task 2）。
   - 正文用到的全大写词都已登记（`KV`、`GQA`、`MLA`、`MHA`、`MQA`、`MoE`、`FFN`、`MLP`、`SFT`、`RL`、`GPU`、`BF16`、`FP8`、`PPL`、`CoT`、`SWA`、`LLM`、`MMLU`、`GSM8K`、`MATH` 等）。`MATH500` 写成 MATH-500。
   - 放进反引号的方法名、模型名和术语：sparse-attention 的 `NOSA`、`NOSA-8B`、`HISA`、`MISA`、`MSA`、`CSA`、`HCA`、`QSA`、`H2O`、`RULER`、`InfLLM-V2`、`GLM-5`、`Qwen3.8-Flash-Next`、`MiniCPM4.1-8B`、`Llama-3.1-8B`；diffusion-lm 的 `[MASK]`、`D3PM`、`SEDD`、`SUBS`、`MaskGIT`、`LM1B`、`BERT`、`Duo`、`GPT-4o`、`LLaMA`、`LLaDA 8B Instruct`、`Qwen2.5 7B`、`Huginn-0125`、`A100-40GB`、`MBPP`、`BBH`、`ARC-Challenge`、`Sumi`、`iLLaDA`、`TwoTower`、`Nemotron-3-Nano-30B-A3B`、`Clover-35B-A3B-Preview`、`GB300`、`SWE-bench Verified`；looped-transformers 的 `ACT`、`ALBERT`、`BERT-large`、`MELT`、`SMELT`、`TALA`、`LoopMoE`、`ARLoop`、`Ouro-1.4B-Thinking`、`Huginn-3.5B`、`Qwen3.5-2B`、`TinyLlama 1.1B`、`Pythia 1B`、`Gemma 2B`、`Gemma3 12B`、`ALBERT-large`、`BBH`、`ARC-C`、`WMT14`、`BLEU`、`IterAdaLN`。
   - 论文名、方法名和架构名直接写：NSA、MoBA、DSA、DeepSeek-V3.2、DeepSeek-V4、LongCat Sparse Attention、LLaDA、Universal Transformer、Relaxed Recursive Transformers、Mixture-of-Recursions、MoR、Mixture-of-Depths、Ouro、PonderNet、Recurrent Looped Transformer。**和前沿文件不一样的一处：** D 节第 3 条要把 `MoBA`、`MoR` 放进反引号，本计划直接写。两页的标题（D49，纯文字，不能有反引号）都有这两个名字，`MoBA` 只是大小写混写、不受缩写检查，`MoR` 同理；正文和标题写法一致，和 7b 直接写 DeltaNet、KDA 的做法一样。要用户在批次审核时一起看。
   - 正文里不写：`dLLM`、`MDLM`（写 diffusion 语言模型、masked diffusion，论文按 id 引用）、`GDN`、`HLA`、`LBL`、`EP`、`SAE`。完整检查里有一条 `grep -nwE` 核对（论文标题里的不算）。
   - 标题、`summary`、`stats` 的 `label` 和 `value`、词条的 `full` / `zh` / `desc` 是纯文字（D49）：没有 `$` 公式和反引号，也不能有没登记的全大写词。所以 diffusion-lm 的 stats 写「1/t」不写 $1/t$；looped-transformers 的 stats 里 Ouro-1.4B-Thinking 不加反引号，summary 写「r 遍」。
10. **写作口径（前沿文件 D 节、E6、E7）。**
    - 稀疏 attention 省的是计算和每一步的读取，KV cache 仍然全部保留（`NOSA` 这类方法另加约束才能卸载）；打分器本身也看全部前缀。NSA 的 11.6 倍是论文按读取量估计的「Expected Speedup」，不是实测；实测的 9.0 倍、6.0 倍是 kernel 对 Triton 写的 FlashAttention-2。稀疏 kernel、indexer 的服务端优化交 inference / hardware，training-free 稀疏和 KV 驱逐交 long-context（都只写纯文字）。
    - diffusion-lm 只讲文本的离散扩散；$t$ 是遮住比例，$1/t$ 是 LLaDA 式 3 写出来的，2406.07524 没有直接写（答案里交代是代入 $\alpha_t = 1 - t$ 得到的）。LLaDA v1 和 v3 的数和说法不同，页面标版本（Design decision 2 之外的版本见「核对过的数字」）。
    - looped-transformers 先分清参数相同还是计算相同：Ouro 和 4B、8B 比是参数相同的比较，MoR 的 43.1 对 42.3 是训练 FLOPs 相同；共享省的是参数，不是计算。Ouro 只留最后一遍 KV 的做法写「试过」（只在解码时，prefill 仍要每一遍各一份，MATH-500 掉 2 个点）；`MELT` 说没能完全复现 Ouro 的结果、Ouro 公开的代码不会真的提前退出，这两条写明是 `MELT` 的附录说的。Huginn（2502.05171）的数字只在 latent-reasoning，本页只指过去。
    - 总参数和激活参数都写（「35B 总参、3B 激活」）；只在一个设置里测过的结论写明设置（规模、token 数、基准、硬件、batch）。
11. **`related`（7c 做完以后）。**
    - 新页面：sparse-attention `[attention-variants, hybrid-architectures]`；diffusion-lm `[looped-transformers]`（E14：依据是 2510.14961 把循环深度模型的采样器和 diffusion 语言模型联系起来，这是本模块里和它联系最弱的一条，用户觉得牵强可以留空）；looped-transformers `[latent-reasoning, diffusion-lm]`。
    - 已有页面：attention-variants 加 `sparse-attention`（4 → 5，依据是 DSA 建在 MLA 的 MQA 模式上，2512.02556 §2.1 核对过）；hybrid-architectures 加 `sparse-attention`（4 → 5）；latent-reasoning 加 `looped-transformers`（2 → 3）。
12. **已审页面和 7b 页面的最小改动（E10）。**
    - attention-variants（`reviewed: true`、`updated: 2026-12-15`）：只在 `related` 末尾加 `sparse-attention`，不改 `reviewed`、`updated`，正文不加指向（sparse-attention 的推导指过去：「MHA / MQA / GQA / MLA」那一页）。它的 spec 不断言 `related`，不用改。
    - hybrid-architectures（7b，`reviewed: false`）：只在 `related` 末尾加 `sparse-attention`；它的 spec 逐个查「相关知识点」，`others` 的列表加一项（测试名不改）。正文不改，sparse-attention 的 `sparse-attn-savings` 最后一条追问指过去。
    - latent-reasoning（6b，`reviewed: false`、`updated: 2026-12-16`）：「循环深度」一条末尾加一句指针，`related` 加 `looped-transformers`，`reviewed`、`updated` 不动。
    - spec 第 43 行补「、循环 Transformer（Universal Transformer、MoR、Ouro）」，`modules.yaml` 的描述改成「…稀疏 attention、diffusion 语言模型与循环 Transformer。」（E8）。
    - 只有新页面写 `updated: 2026-12-16`、`reviewed: false`；被改的已有页面保留原来的值。改了什么都列进「7c 决定」，让用户在批次审核时一起看。
13. **指向还没有的模块只写纯文字。** inference、hardware、long-context、multimodal、pretraining、papers 都只写事实，不加链接。已有的页面按标题指过去（见 Global Constraints 的标题列表）。
14. **图里文字的宽度和命中（D43、D41、D48）。** `SparseMaskPanel` 的 SVG 里没有文字，读数是 HTML。`RemaskStepper` 的格子里的字、行名和块括号的标签由 `diffusion-lm.spec.ts` 用 `getComputedTextLength()` 在每一步核对（不超过格子、行或括号的宽度）；`LoopDepthPanel` 的 51 个 SVG 文字由 `looped-transformers.spec.ts` 用 `getBBox()` 核对都在 viewBox 里。三张图都没有虚线的强调色块（D41 不涉及）：sparse-attention 看不见的格子、looped-transformers 跳过的格子都是表面色填充、`--viz-muted` 虚线描边。没有透明的命中层（D48 不涉及）。Compare 面板的说明（`note`）在 1280 和 390 上都是一行（计划作者量过）；Stepper 第 5 步的标题和读数在 390 上折成两行，折在词和词之间。
15. **只读了摘要的论文和 2026 年 6 月以后的论文。** 本计划读了原文核对的是 2026 年 6 月以前的论文（见「核对过的数字」）；`HISA`（2603.28458）只读了 v1、v3、v5 的摘要和 v5 的结果句，`MISA`（2605.07363）只读了摘要和结果句；2026 年 6 月以后的只用了 arXiv 摘要和前沿文件，措辞照摘要，限定词照搬。论文的推测写「推测」「认为」（`MELT` 的作者推测 Ouro 的代码算完每一遍是为了后面 token 的 KV；2507.15857 推测 diffusion 计算效率低的原因之一）。

### 联动 key

| 页面 | key | 图里 | 代码里（`@hl` 行） |
|---|---|---|---|
| sparse-attention | `block` | NSA、MoBA 两个面板里选中的块 | `block_topk_mask` 里 `top = s.topk(min(k, nb), dim=1).indices` |
| | `win` | NSA 面板里滑动窗口的格子 | 没有代码（只在图里） |
| | `token` | DSA 面板里选中的 token | `token_topk_mask` 里 `top = s.topk(min(k, T), dim=1).indices` |
| | `kv` | 三个面板「KV 存 16 个 token」那一行、维度表的 KV cache 一列 | `sparse_attention` 里 `scores = q @ k.T / math.sqrt(q.shape[-1])` |
| diffusion-lm | `pred` | 第 2 步预测的那一行、「前向几次」那一行读数 | `remask_sample` 里算置信度的一行 `conf, pred = logits[s:e].softmax(dim=-1).max(dim=-1)` |
| | `keep` | 每一轮揭开的格子、「已揭开」那一行读数 | `remask_sample` 里 `keep = conf.topk(commit_count(k, per_block, block)).indices` |
| | `block` | 第 5 步两个块的括号、第 5 步第 3 行读数 | `remask_sample` 里 `logits = model(x[:e])` |
| looped-transformers | `shared` | 循环和 MoR 面板里循环块的格子 | `mor_forward` 里 `out = h[idx] + g[idx, None] * block(h[idx])` |
| | `exit` | MoR 面板里退出以后跳过的格子 | `mor_forward` 里 `h = h.index_copy(0, idx, out)` |
| | `route` | MoR 面板最上面每个 token 过几层的那一行、「每个 token 过 4 到 8 层」那一行读数 | `mor_forward` 里 `idx = score.topk(k).indices.sort().values` |
| | `kv` | 三个面板「KV 存几份」那一行、维度表的 KV 一列 | 没有代码 |

### 核对过的数字

标「全文」的是计划作者和三个核对 agent 从 arXiv 取原文（HTML 默认是最新版）、读了对应小节核对的，括号里是读的版本；标「摘要」的只读了 arXiv 摘要。前沿文件里标 [记忆] 的条目（NSA 的分支和块大小、MoBA 的块均值和当前块必选、DSA 的 $k = 2048$、建在 MLA 上和预热阶段、$1/t$ 的写法、LLaDA 的 2.3T token 和低置信度重遮、2507.15857 的数据受限结论、Universal Transformer 的 `ACT`、ALBERT 1909.11942、D3PM 2107.03006、LLaDA 2502.09992）都在下面核对过。**事实核对时请重新读一遍标「全文」的小节**，尤其是「最需要核对的事实」（「7c 决定」里列出）。

**版本：** 几个版本之间数字或说法不同的，页面都标了版本或避开了那个数：
- 2502.11089（NSA）v1 → v2 改了式 7–9 的下标，实验的数没变；页面的式子照 v2。
- 2510.13602（`NOSA`）v1 说 1B、比 InfLLM-V2 快 2.3 倍，v3 是 1B、3B、8B 和 5.04 倍；页面写 v3。2603.28458（`HISA`）v5 去掉了 v1、v3 里「完全相同的选择」「IoU 超过 99%」的说法，arXiv 的摘要元数据还是旧的；页面写 v5 的 IoU 和 1.65 倍。
- 2502.09992（LLaDA）v1、v2 和 v3 不同：古诗的正向 / 反向 v3 是 51.8 / 45.6、v1 和 v2 是 48.8 / 42.4；摘要 v3 是「表现相当」、v1 是「超过」；Instruct 的主要结果 v1 是半自回归（GSM8K 78.6）、v3 是整段去噪（69.4）。页面都标了 v1 或 v3。
- 2507.15857 v1 → v7 修正了临界计算量公式的单位，页面不写这个公式；v7 正文的半衰期 512.85、31.93 和表 1 第二步拟合的 493.89、31.19 不一样，页面两个都写；v7 对 token 顺序的解释比 v1 强（加了消融），页面写 v7。
- 2310.16834（`SEDD`）v1 和 v3 的数不同（v3：困惑度好 25% 到 75%，比 GPT-2 好），页面只写方法、不写这些数。
- 2507.10524（MoR）v3 加了附录 C.1（1.7B 上普通 Transformer 略好），页面标 v3。2510.25741（Ouro）摘要写「可比最多 12B 的模型」，正文写 1.4B、2.6B 和 4B、8B 相当（v1 到 v6 一样），页面两个都写，并按表 8 写 2.6B 输给 `Gemma3 12B` 的基准。2605.07721（`MELT`）的 arXiv 摘要页还是 v1、v2 的训练方法，v3 改成分块训练、给每一遍加 50 个 token 的滑动窗口；页面写 v3 的做法和数。
- 2026 年 6 月以后的：2606.13392、2606.26493、2611.21917、2606.04438、2610.07591、2611.39694 写 v2，2609.01343 写 v3。

**各页的数：**
- **sparse-attention**
  - 2502.11089（全文 v2，§3.2 式 5、§3.3、§4.1、表 4）：三个分支各有自己的 K、V，门是各自的 MLP 加 sigmoid（不是在分支之间做 softmax）；压缩块长 $l = 32$、步长 $d = 16$，选择块长 $l' = 64$、选 $n = 16$ 块（含固定的 1 个开头块和 2 个本地块），窗口 $w = 512$；同一个 GQA 组的 head 共享选中的块；64k 时解码一步读 5632 对 65536 个等效 token，11.6 倍是按读取量估计的「Expected Speedup」；kernel 在 A100 上对 Triton 写的 FlashAttention-2 前向 9.0 倍、反向 6.0 倍。
  - 2502.13189（全文 v1，§2.2 式 6、§2.3、§3）：块的打分是 $q$ 和块内 key 均值的内积，门是 0/1 的 top-k；当前块强制选中（论文没有写成 $+\infty$）、算在 $k$ 里，块内用因果 mask，未来的块不选；8K、块长 512、选 3 块时最后一个 token 的稀疏度 81.25%；摘要说已用于 Kimi 的长上下文服务。
  - 2512.02556（全文 v1，§2.1 式 1、§2.1.1、§2.2、图 3）：indexer 的式子；论文没给 indexer 的头数（「少量的头」，64 来自 2605.07363）；每个 query token 选 $k = 2048$ 个；FP8；建在 MLA 的 MQA 模式上；从上下文已扩到 128K 的 V3.1-Terminus 继续训练，预热 1000 步 × 16 × 128K = 2.1B token、学习率 $10^{-3}$，稀疏训练 15000 步 × 480 × 128K = 943.7B token、学习率 $7.3 \times 10^{-6}$；indexer 的输入从计算图断开；核心 attention 从 $O(L^2)$ 到 $O(Lk)$、indexer 仍是 $O(L^2)$；「没有观察到明显的性能下降」是 V3.2-Exp 的评测。
  - 2511.11571（全文 v2，和 v1 的数一样）：选块的信噪比随 $\sqrt{d_h / B}$ 增长，建议更小的块和 key 上的短因果卷积。2510.13602（全文 v3）：引言说可训练稀疏 attention 不减小 KV cache；不依赖 query 的部分保证相邻两步重合不低于 75%；8B、96K 输入、一张 A800 经 PCIe 4.0 时解码吞吐最多 5.04 倍，来自同样的 KV 显存能放下 16 倍的 batch。2603.28458（摘要和结果句，v5）：按层分组的 IoU 92.58% 到 94.94%、最长的位置降到 78.66%；DeepSeek-V3.2 上 8 张 H200、128K 输入、512 个输出 token 时吞吐 1.65 倍。2605.07363（摘要和结果句，v1）：64 个 indexer 头只用 8 个，不训练，LongBench 平均分差不到 0.5。
  - 2026 年 6 月以后（摘要）：2606.13392（v2）、2606.19348、2608.01662、2608.30320、2611.03768、2611.21917（v2；InfLLM-V2 一类只有少数几个「盲」的头，MoBA 里这样的头很多）。
- **diffusion-lm**
  - 2502.09992（全文 v3，也查了 v1、v2；§2.1–§2.4、式 3、算法 1、4、5、附录 B.6、表 4、表 9）：$t$ 在 $[0, 1]$ 上均匀取（算法 1 写 $(0, 1]$），损失除以 $t \cdot L$（$L$ 是序列长度，不是被遮住的个数）；上界的证明是引用的；8B、从头预训练 2.3T token、450 万对 SFT 数据（100 万人工标注、350 万合成）、没有 RL；低置信度重遮 70.0 对随机重遮 21.3（Base，GSM8K，回答长度和步数都是 256）；主要结果每步揭开 1 个；揭开的 token 不再重遮；和 KV cache 不兼容；算法 5 第 15 行的注释照字面读和正文对不上，按正文实现。
  - 2406.07524（全文 v2，§3.4 式 12、13、§3.5、附录 D、E.1）：连续时间上界的权重是 $\alpha'_t / (1 - \alpha_t)$，论文没有直接写 $1/t$；「masked language modeling 损失的加权平均」；`SUBS` 参数化（揭开的 token 原样带过去、不预测 `[MASK]`）。2107.03006（全文 v3）：吸收态转移。2310.16834（全文 v3）：只写方法。
  - 2503.09573（全文 v3，也查了 v1，§3、§4、表 3、表 4）：块长 1 时训练目标在期望上等于自回归；块长 4、8、16 的困惑度上界 20.73、21.68、22.27，普通 masked diffusion 22.98，自回归 17.54（OpenWebText、524B token、110M）；把两遍拼成一次前向快 20% 到 25%；块长 4 只是 diffusion 模型里最好。
  - 2507.15857（全文 v7，也查了 v1）：C4 上 100 个 diffusion 和 100 个自回归模型（7M 到 2.5B），不重复的 token 2500 万、5000 万、1 亿，最多 800 个 epoch；1 亿个时 diffusion 在 500 个 epoch、自回归在 50 个达到最好；半衰期见「版本」。2602.15014（全文 v1，§3.2.2）：约 16 倍降到约 14 倍（训练时把 $1/t$ 换成常数）；引言里「差距在 12% 以内」的说法和 §3.2.2 对不上，页面不写。2505.22618（全文 v3）：27.6 倍是和原版 LLaDA 比（0.7 到 19.3 token/s，GSM8K 8-shot、生成长度 1024、一张 A100、batch 1，准确率 77.3 到 76.0）；cache 是近似的；batch 大时追不上 `LLaMA`。2509.24389（全文 v1）：1.4B 激活、7B 非嵌入参数。2510.14961（全文 v1）：batch 1、`A100-40GB` 上 4.4 到 4.8 倍，HumanEval 低 2.44 个百分点，FLOPs 不降；「可以自然地看成」是摘要的话，结论一节用问句。
  - 2026 年 6 月以后（摘要）：2606.19005、2606.25331（标题是「Improved Large Language Diffusion Models」）、2606.26493（v2；98.7% 的质量和 2.42 倍吞吐没有说怎样算、在什么硬件上测）、2611.24636（35B 总参、3B 激活；680 token/s 是内部 agent 负载上「报告」的数）。
- **looped-transformers**
  - 1807.03819（全文 v3，§2.1、§2.2、§3.1、§4、附录 B）：自注意力和转移函数在所有步共享，固定步数时就是参数绑定的多层 Transformer；`ACT` 让每个位置各自停，停下的状态往后复制；bAbI 的平均步数 3.8、3.1、2.3；计算通用要「内存足够」、步数随输入长度增长，不依赖 `ACT`；WMT14 上好 0.9 `BLEU` 的是不带 `ACT` 的 base（`ACT` 在机器翻译上略差）。1909.11942（全文 v6）：默认共享全部层；18M 对 334M 是因式分解的嵌入加全部共享，只共享时是 31M 对 108M；共享会掉点，`ALBERT-large` 不如 `BERT-large`。
  - 2410.20672（全文 v3）：`Gemma 2B` 的 18 层只留前 9 层、走 2 遍；严格共享时 Stepwise 初始化最好，放松（每一遍各加 LoRA）时 Average 最好；2 到 3 倍的吞吐是 oracle 退出和模拟估计的（最好 2.66 倍），不是实测。
  - 2507.10524（全文 v3，也查了 v1，§2、表 2、表 3、附录 C.1）：式 2.1；expert choice 和 token choice；recursion-wise caching 的 KV 是 $(N_r+1)/2N_r$，recursive sharing 是 $1/N_r$ 但读写量不降；因果问题用 router 上的辅助损失（主推）或辅助 router 解决；360M、同样的训练 FLOPs 下 43.1 对 42.3，MoR 167M、普通 Transformer 315M；135M 不如普通 Transformer，1.7B（v3 附录 C.1）普通 Transformer 略好；2.06 倍是走 4 遍的 MoR 在最大 batch 下（360M，没算更新 KV 的时间），这个版本的 few-shot 平均 41.6。
  - 2510.25741（全文 v6 的 PDF，也查了 v1、v5）：1.4B 是 24 层、2.6B 是 48 层（从 1.4B 复制层扩上来），MHA，走 4 遍；7.7T token，最初 3T 走 8 遍；退出门和熵正则、$\beta$ 从 0.1 降到 0.05；默认每一遍各存一份 KV（4 倍）；只留最后一遍的 KV 只在解码时可行（prefill 仍要每一遍各一份），表 14（1.4B）里 MATH-500 从 82.40 到 80.40、GSM8K 从 78.92 到 78.85；多数基准上 1.4B、2.6B 和 4B、8B 相当（表 8、表 14）。2404.02258（全文 v1）：expert choice 的 top-k，最好的设置是容量 12.5%、每隔一个 block 路由一次。
  - 2605.07721（全文 v3，也查了 v1、v2，§3、表 3、表 10、附录 B、E）：每层一份跨遍共享的 KV、可学习的门、最近 50 个 token 另留每一遍的；分块训练（墙钟约慢 10 倍）并从 Ouro 蒸馏；一张 H100 生成 32k token 时 KV 显存 5.96 GB 对 `Ouro-1.4B-Thinking` 的 23.71 GB，数学平均 61.5 对 62.3，batch 1 解码 13.5 降到 8.5 token/s；附录 B 只共享最后一遍时 AIME、AMC、MATH-500 都是 0；附录 E 说 Ouro 公开的代码不会真的提前退出、没能完全复现 Ouro 的结果。页面不写表 3 的最大 batch（和表 10 对不上）和 HLE 的数。2502.05171（全文 v2，只读了结构）：前段、循环块、后段，每一遍重新喂前段的输出。
  - 2026 年 6 月以后（摘要）：2606.04438（v2，9 个下游基准的平均提升从 3B 的 1 分多到 9B 的约 3 分，摘要说是初步的证据）、2609.01343（v3，「可能」照搬摘要的 may underlie）、2610.07591（v2，合成任务、3 个种子，最多在 40 bit 上训练、奇偶校验推广到 256 bit）、2611.05234（和 Qwen3.5-2B「有竞争力」，不是「相当」）、2611.39694（v2；`TALA` 是方法名不是标题，46.7% 是同样训练损失下和带 MLA 的循环 Transformer 在同样 KV 预算下比）。综述（preprints.org，Crossref 的记录）：822 条核实过的实证结论。
- **计划作者自己算的（不是论文的数）：** 三张图的玩具（94、88、58、136 对，28、24、136 个打分，16 个 token 的 KV；揭开顺序和 4、4、8、8；8、4、4 个层，8、4、6、8、6、4 层，48、48、36 次）；`sparse-attn-nsa` 的 64k 和 8k 的读取量；`dlm-steps` 的步数和前向次数；`loop-cost` 的 0.40B、20 层、$2.0 \times 10^9$ FLOPs、每 token 8 KiB 和 160 KiB、32K 时 5 GiB 和 2 GiB、MoR 平均 2.5 遍。

### 维度表和公式的余量

计划作者在演练树（`main` 的 `d5101aa` 加 Task 1–6 的提交）上用 `npx astro preview --port 4396 --host 127.0.0.1` 量过（执行时换成 4399）；表格余量是 1280 宽时表格容器宽减去表格按 `max-content` 排开的宽度，公式余量是每个 `.katex-display` 的 `clientWidth` 减去 `.katex-html > .katex-base` 的总宽，答案全部展开：

| 页面 | 表格余量（1280） | display 公式 | 最小余量 1280 / 390 | 390 页面横向溢出 | 390 会滚动的公式 |
|---|---|---|---|---|---|
| sparse-attention | 250px（760 − 510） | 3 | 518 / 108px | 0 | 无 |
| diffusion-lm | 没有表格 | 5 | 484 / 74px | 0 | 无 |
| looped-transformers | 112px（760 − 648） | 5 | 427 / 17px | 0 | 无 |

每个公式的余量（1280 / 390）：sparse-attention 推导里 NSA 的输出 534 / 124、MoBA 的块打分 595 / 185、DSA 的 indexer 518 / 108；diffusion-lm 推导里前向过程 513 / 103、LLaDA 式 3（`aligned` 两行）484 / 74、block diffusion 的分解 505 / 95，答案里 `dlm-objective` 的一个 544 / 134、`dlm-steps` 的一个 570 / 160；looped-transformers 推导里 Universal Transformer 429 / 19、前段–循环块–后段 427 / 17、MoR 的一遍 431 / 21、Ouro 的目标 471 / 61，答案里 `loop-cost` 的一个 554 / 144。1280 上没有被截断的公式；没有 `\qquad`。演练时 LLaDA 式 3 写成一行在 390 上是 −46px，改成 `aligned` 两行；looped-transformers 前段–循环块–后段那一行用 `\qquad` 连三个式子时 390 上是 −22px，改用 `\quad`。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/sparse-attention.spec.ts`。4399 是 6a–7b 执行时用的端口；控制方指定别的端口时，全文的 4399 一起换（计划作者演练时用的是 4396）。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。同一个检查出口只占一个端口；端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。停服务只停自己开的，按 `lsof` 查到的 PID 停（`astro preview` 在有的终端里会自己转到后台，`Ctrl+C` 停不掉时按 PID 停；进程名显示成 `node …/astro.mjs preview`）。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py` → `npm run build` → E2E 全量 → 题数和措辞的 `grep`、`papers` 的核对。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 1.5–3 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto` 或点击上超时；单独重跑那个 spec 能过的，不算失败。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/7c-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/7c-logs`），不要只放在 `/tmp`。这个目录里已经有计划作者演练时的日志和快照（`rec/`、`tmpl/`、`t*-*.log`、几个脚本），不用管，备份文件的名字和它们不冲突。
- **测量和悬停工具就地运行：** `.superpowers/sdd/tools/measure.mjs` 在仓库根目录直接 `node .superpowers/sdd/tools/…` 运行，不要拷进仓库根目录。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/architectures/test_sparse_attention.py`。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。加 `-o addopts=` 能看到失败的测试名。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/7c-logs/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - PyTorch 里的 mask 用 `torch.where` 选，不乘布尔值（「5d 审核后确认的事实」）：`sparse_attention` 的 $-\infty$、`remask_sample` 里已经揭开的位置、`mor_forward` 里上一遍没留下的 token 都这样写。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/sparse-attention`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法和测试按模块名 import：`from sparse_attention import block_topk_mask`、`from attention_basics import causal_mask, sdpa`、`from diffusion_lm import remask_sample`、`from looped_transformers import mor_forward`。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-16`；不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，`reviewed: true` 的页面也不改 `reviewed`。
  - YAML 的普通标量（不加引号的字符串）里不能有「空格 + 冒号 + 空格」。keyPoints 不能以反引号开头，最多 5 条（schema 的上限）。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`sparse-attn-`、`dlm-`、`loop-`（`attn-` 开头的已有 `attn-basics-`、`attn-variants-`；`latent-` 被 latent-reasoning 占用）。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 「对比」题只写本页图示里真的画出来的对比，题干以「对照本页「图示」一节，…」开头：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`2512.02556` 是 2025，`2605.07721` 是 2026）；没有 arXiv 编号的不进 `papers`。`papers` 按 arXiv id 排序，标题和别的页面已有的写法一致（2502.05171、2510.14961 在 latent-reasoning、diffusion-lm 已有）。页面里按 id 引用的论文都进 `papers`（每个页面任务的完整检查里有一条命令核对）。
  - **2026 年 6 月以后的论文（D36）：** 见 Design decision 2。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。本计划登记的见 Design decision 9。
  - **写作口径：** 见 Design decision 10。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」，不写「缩小 x 倍」「少 x 倍」；完整检查里的 `grep` 查「缩小」「少…倍」（同一行里先有「少」后有「倍」就会命中，所以同一段里写倍数时不用「少」：looped-transformers 写「独立参数不如标准模型多」）；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`block_topk_mask`、`mor_forward`）。
  - 「6a 审核后确认的事实」（6b 起照用）：给写作者看的话不要漏进页面（「窗口内」「带作者的限定」）；限定词要同步（答案里带了限定，keyPoints、summary、推导里的同一个说法也要带上）；注释跟着正文改。
  - 「6b 审核后确认的事实」（6c 起照用）：2026 年 6 月以后的论文 id 也不进图注和图里的字（D39）；多个版本时标版本；公式记号全页一致；孪生实现两边都有能区分方案的测试；人工看一遍要做全四种（1280 / 390 × 亮 / 暗）加悬停。
  - 「6c 审核后确认的事实」（7a 起照用）：事实核查改了一句，全页找同一说法的兄弟句；「它」紧跟在另一个主语后面时写出主语（本计划写完三页后逐个查过）；两种做法叠加时不要写「或者」；百分点和百分比分开写。
  - 「7a 审核后确认的事实」（7b 起照用）：标题、`summary`、`stats` 的 `label` 和 `value`、词条是纯文字（D49）；数值性质写清条件；同一个模型的两种取整写明出处；「设计目的」不写成「效果」。
  - 「7b 审核后确认的事实」（7c 起照用）：颜色词两个主题都成立（写「颜色越浓 / 越淡」、主色、紫色、绿色、灰色，不写「越深 / 越浅」「浅紫」「全白」；图注、`aria-label`、`legendNote`、页面正文一起查）；论文自相矛盾时两个都写（2507.15857 的半衰期）；比较的对象照论文（NSA 的 kernel 对 FlashAttention-2、Fast-dLLM 的 27.6 倍对原版 LLaDA）；每页自己定义符号（keyPoints 里第一次用 $L$、$d_h$、$B$、$l_P$、$N_r$ 时就写出是什么）；面板的说明在 1280 上一行放下。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「SDPA 与 causal mask」「MHA / MQA / GQA / MLA」「混合架构：线性层与 attention 层怎么配比」「Delta rule 家族：DeltaNet、Gated DeltaNet 与 KDA」「MoE 基础：稀疏 FFN、top-k 路由与容量」「参数量与 FLOPs（6ND）」「残差连接的扩展：HC / mHC / AttnRes」「Latent reasoning：连续思维与循环深度」，以及本计划的三页「可训练稀疏 attention：NSA、MoBA 与 DSA」「Diffusion 语言模型：masked diffusion、LLaDA 与 block diffusion」「循环 Transformer：参数共享的深度与 Mixture-of-Recursions」。
  - 指向还没有的模块只写纯文字，不加链接（Design decision 13）。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出，在 1280 宽下检查维度表。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行，拆开写（或用 `aligned` / `gathered` 一行一个，或用 `\quad`）；答案里的公式要短；公式里的中文 `\text{…}` 也算宽度；量每个 display 的余量是不是负的，不要只看能不能滚动。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里公式以外不要写 `{`、`}`。`ComparePanel` 的 `note`、`from` 是纯文字，反引号会原样显示，不要在里面写反引号；面板的说明一行在 1280 上最多约 10 个汉字。
  - `[MASK]` 在 MDX 正文和答案里放进反引号（`MASK` 是没登记的全大写词）；组件里的字（`RemaskStepper` 的格子、Stepper 的标题）不经过缩写检查。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`；主色方块上的字用 `--on-accent`。本计划没有新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`spx__`（Task 1）、`dlx__`（Task 3）、`lpx__`（Task 5）。
  - HTML 元素（读数的行）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - 要接鼠标的 SVG 方块不要 `fill: none`（接不到指针事件）：用表面色填充（Design decision 6）。
  - SVG 里的文字宽度要实测（D43）：见 Design decision 14。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点（组件已经这样写了，单元测试都断言没有 `<!-- -->`）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 手机上的点击：E2E 在 390 的项目里用 `tap`，不用 `click`（`viz-helpers.ts` 的 `point()` 已经这样做）。Stepper 的按钮用 `hydrate()` 等水合以后再点。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落、答案里的一句）。
  - 代码块末尾的换行只是排版，不算在原文里；原文是一整句时，替换只换这一句。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行（代码块的第一行不是空行）。
  - 原文是 7c 之前就有的那些，对不上时按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`architectures/sparse-attention/`）。
- **分支与提交：** 在 `plan-7c-sparse-diffusion-looped` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`；`node_modules` 可能是符号链接）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链（「7a 审核后确认的事实」）；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/sparse-attention.ts`、`src/components/viz/SparseMaskPanel.tsx`、`tests/unit/sparse-attention.test.tsx`（新） | sparse-attention 的 Compare 面板 | 1 |
| `src/styles/viz.css`（末尾追加） | `spx__`、`dlx__`、`lpx__` 各一节 | 1、3、5 |
| `solutions/architectures/sparse_attention.py` + `test_sparse_attention.py`（新） | 块级和 token 级 top-k 的 mask、按 mask 的 attention（PyTorch） | 2 |
| `src/content/topics/architectures/sparse-attention.mdx`（新） | 知识点内容 | 2 |
| `src/data/glossary.ts`（改） | 登记 `NSA`、`DSA` | 2 |
| `src/content/topics/transformer/attention-variants.mdx`（改，`reviewed: true`） | `related` | 2 |
| `src/content/topics/architectures/hybrid-architectures.mdx`、`tests/e2e/hybrid-architectures.spec.ts`（改） | `related` 和它的 spec 里的列表 | 2 |
| `tests/e2e/sparse-attention.spec.ts`、`diffusion-lm.spec.ts`、`looped-transformers.spec.ts`（新） | 每个新知识点的 E2E，也查别的页面指过来 | 2、4、6 |
| `src/lib/remask.ts`、`src/components/viz/RemaskStepper.tsx`、`tests/unit/remask.test.tsx`（新） | diffusion-lm 的 Stepper | 3 |
| `solutions/architectures/diffusion_lm.py` + `test_diffusion_lm.py`（新） | 遮住、损失、低置信度重遮的采样器（PyTorch） | 4 |
| `src/content/topics/architectures/diffusion-lm.mdx`（新；Task 6 改 `related` 和一句） | 知识点内容 | 4 |
| `src/lib/looped.ts`、`src/components/viz/LoopDepthPanel.tsx`、`tests/unit/looped.test.tsx`（新） | looped-transformers 的 Compare 面板 | 5 |
| `solutions/architectures/looped_transformers.py` + `test_looped_transformers.py`（新） | MoR 的前向（PyTorch） | 6 |
| `src/content/topics/architectures/looped-transformers.mdx`（新） | 知识点内容（有「手撕」一节，没有手撕题） | 6 |
| `src/content/topics/reasoning/latent-reasoning.mdx`（改） | 一句指针、`related` | 6 |
| `docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`、`src/content/modules.yaml`（改） | spec 第 43 行、architectures 的描述 | 6 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–6 |

## 预期的数字

**基线：** 计划作者在 `main` 的 `d5101aa`（7b 合并、审核修正和终审修正都做完）的副本上跑了一遍完整检查，又在上面逐个任务演练、再在另一份新副本上从头重放了一遍：Vitest 81 个文件 579 个测试、pytest 375、58 页、E2E `733 passed`、`11 skipped`、题库 248 道（概念 75、对比 45、计算 41、开放 50、手撕 37）。和「7b 决定」里演练时的数字一样（7b 的审核修正只在已有的测试里加了断言）。

> `main` 在 7c 开始前如果又有提交改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（7b 终态） | 81 / 579 | 375 | 58 | 733 / 11 | 248 | — |
| Task 1 | 82 / 587 | 375 | 58 | 733 / 11 | 248 | `sparse-attention.test.tsx` 8 个 |
| Task 2 | 82 / 587 | 386 | 59 | 751 / 11 | 253 | `test_sparse_attention.py` 11 个；`sparse-attention.spec.ts` 8 个 × 2 个项目 + samples 2 个 |
| Task 3 | 83 / 599 | 386 | 59 | 751 / 11 | 253 | `remask.test.tsx` 12 个 |
| Task 4 | 83 / 599 | 399 | 60 | 767 / 11 | 258 | `test_diffusion_lm.py` 13 个；`diffusion-lm.spec.ts` 7 × 2 + 2 |
| Task 5 | 84 / 607 | 399 | 60 | 767 / 11 | 258 | `looped.test.tsx` 8 个 |
| Task 6 | 84 / 607 | 408 | 61 | 785 / 11 | 263 | `test_looped_transformers.py` 9 个；`looped-transformers.spec.ts` 8 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。

**站点级的数字：**
- 题库：Task 2 后 253 道（概念 76、对比 46、计算 42、开放 51、手撕 38），Task 4 后 258 道（77、47、43、52、39），Task 6 后 263 道（概念 79、对比 48、计算 44、开放 53、手撕 39）。7c 加了 15 道：sparse-attention 5（概念、计算、对比、开放、手撕各 1）、diffusion-lm 5（同上）、looped-transformers 5（概念 2、对比、计算、开放各 1）。
- 首页卡片：「新架构 / 替代架构」从「7 个知识点 · 38 题」到 Task 2 后「8 个知识点 · 43 题」、Task 4 后「9 个知识点 · 48 题」、Task 6 后「10 个知识点 · 53 题」；「手撕代码」从「40 个知识点 · 42 题」到 Task 2 后「41 个知识点 · 43 题」、Task 4 后「42 个知识点 · 44 题」、Task 6 后「43 个知识点 · 44 题」（looped-transformers 有「手撕」一节、没有手撕题）；其他模块不变。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6 的完整检查用 `grep` 核对一次题数。

---

## Tasks

### Task 1: sparse-attention 的图（`SparseMaskPanel`）

**推荐模型：** standard（格子按规则算；三个面板用同一组玩具打分）

**Files:**
- Create: `src/lib/sparse-attention.ts`、`src/components/viz/SparseMaskPanel.tsx`、`tests/unit/sparse-attention.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `spx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Board`（`width`、`height`、`label`、`framed`）；页面里放进 `Compare` / `ComparePanel`（Task 2）。
- Produces：
  - `src/lib/sparse-attention.ts`：`SpKind = 'nsa' | 'moba' | 'dsa'`、`SP_KINDS`、`SP_T = 16`、`SP_B = 4`、`SP_TOPK_BLOCKS = 2`、`SP_WINDOW = 4`、`SP_TOPK_TOKENS = 4`、`SP_FULL = 136`、`SP_IMP`（16 个 key 自己的打分）、`recency(d)`、`relevance(i, j)`、`blockScore(i, b)`、`selectedBlocks(i)`、`selectedTokens(i)`、`SpCell = 'future' | 'win' | 'block' | 'cmp' | 'token' | 'skip'`、`cellOf(kind, i, j)`、`countCells(kind, cell)`、`finePairs(kind)`、`scoreCount(kind)`、`scoreText(kind)`；几何 `SP`、`spX`、`spY`、`SP_GRID`。
  - `src/components/viz/SparseMaskPanel.tsx`：默认导出 `SparseMaskPanel({ kind })`，静态（不加 `client:` 指令）。最上面一行是 16 个 `rect.spx__key`（`data-j`，`fill-opacity` 属性就是打分）；每类格子画在自己的 `g.spx__g.spx__g--<cell>` 里，能联动的写 `data-hl`：`block`（NSA、MoBA 选中的块）、`win`（NSA 的滑动窗口）、`token`（DSA 选中的 token）；`future`、`skip`、`cmp` 不联动。每个格子是 `rect.spx__cell.spx__cell--<cell>`，带 `data-i`、`data-j`（从 0 起）。读数 `p.spx__row` 三行：`b[data-v="fine"]` 是逐个读的对数，`[data-v="score"]` 是为了挑先打多少分，第三行 `data-hl="kv"`、`b[data-v="kv"]` 是 KV 存多少个 token。
  - 联动 key：`block`、`win`、`token`、`kv`，Task 2 的 `sparse_attention.py` 用 `block`、`token`、`kv`（`win` 只在图里）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/sparse-attention.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import SparseMaskPanel from '../../src/components/viz/SparseMaskPanel';
import { cellOf, countCells, finePairs, scoreText, selectedBlocks, selectedTokens, SP, SP_FULL, SP_GRID, SP_KINDS, SP_T, spX, spY } from '../../src/lib/sparse-attention';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('sparse-attention data', () => {
  it('no panel reads the future, and the cells of each panel add up to the 136 causal pairs', () => {
    expect(SP_FULL).toBe(136);
    for (const k of SP_KINDS) {
      expect(countCells(k, 'future')).toBe(120);
      for (let i = 0; i < SP_T; i++) for (let j = i + 1; j < SP_T; j++) expect(cellOf(k, i, j)).toBe('future');
    }
    expect(['win', 'block', 'cmp'].map((c) => countCells('nsa', c as 'win'))).toEqual([58, 36, 42]);
    expect(['block', 'skip'].map((c) => countCells('moba', c as 'block'))).toEqual([88, 48]);
    expect(['token', 'skip'].map((c) => countCells('dsa', c as 'token'))).toEqual([58, 78]);
    expect(SP_KINDS.map(finePairs)).toEqual([94, 88, 58]);
  });
  it('block selection: the current block is always chosen and counts toward k = 2; the other block comes from before it', () => {
    expect(selectedBlocks(0)).toEqual([0]);
    expect(selectedBlocks(3)).toEqual([0]);
    expect(selectedBlocks(5)).toEqual([0, 1]);
    expect(selectedBlocks(8)).toEqual([1, 2]);
    // 第 3 块的 query：第 1 块的平均最高，选中；key 9 所在的第 2 块被块内平均拉低，落选
    for (const i of [12, 13, 14, 15]) expect(selectedBlocks(i)).toEqual([1, 3]);
    expect(cellOf('moba', 15, 9)).toBe('skip');
    expect(cellOf('moba', 15, 15)).toBe('block');
  });
  it('token selection: exactly 4 tokens per query (all of them before that), and the needle is always kept once it is visible', () => {
    for (let i = 0; i < SP_T; i++) expect(selectedTokens(i)).toHaveLength(Math.min(4, i + 1));
    expect(selectedTokens(2)).toEqual([0, 1, 2]);
    expect(selectedTokens(12)).toEqual([0, 6, 9, 12]);
    expect(selectedTokens(15)).toEqual([0, 9, 14, 15]);
    for (let i = 9; i < SP_T; i++) expect(cellOf('dsa', i, 9)).toBe('token');
  });
  it('NSA: the window covers the last 4 tokens across block borders; the rest of the complete blocks are only seen through the compressed branch', () => {
    expect(cellOf('nsa', 13, 10)).toBe('win');
    expect(cellOf('nsa', 13, 9)).toBe('cmp');
    expect(cellOf('nsa', 13, 5)).toBe('block');
    expect(cellOf('nsa', 13, 0)).toBe('cmp');
    expect(cellOf('nsa', 4, 0)).toBe('block');
    expect(SP_KINDS.map(scoreText)).toEqual(['打分 28 个块摘要', '打分 24 个块', 'indexer 打分 136 对']);
  });
  it('the key strip and the grid fit in the board', () => {
    expect(SP_GRID).toBe(133);
    expect(spX(SP_T - 1) + SP.CELL).toBe(SP.X0 + SP_GRID);
    expect(SP.X0 + SP_GRID).toBeLessThanOrEqual(SP.W - 4);
    expect(SP.IMP_Y + SP.CELL).toBeLessThan(SP.Y0);
    expect(spY(SP_T - 1) + SP.CELL).toBeLessThanOrEqual(SP.H - 4);
    expect(spX(4) - spX(3)).toBe(SP.CELL + SP.BGAP);
  });
});

describe('SparseMaskPanel', () => {
  it('NSA: window, selected blocks and compressed blocks, with the key strip on top', () => {
    const out = renderToStaticMarkup(<SparseMaskPanel kind="nsa" />);
    expect(out).toContain('<div class="spx" data-spx="nsa">');
    expect(count(out, /class="spx__key"/g)).toBe(16);
    expect(out).toContain(`<rect class="spx__key" data-j="9" x="${spX(9)}" y="${SP.IMP_Y}" width="7" height="7" fill-opacity="0.9"></rect>`);
    expect(count(out, /class="spx__cell spx__cell--win"/g)).toBe(58);
    expect(count(out, /class="spx__cell spx__cell--block"/g)).toBe(36);
    expect(count(out, /class="spx__cell spx__cell--cmp"/g)).toBe(42);
    expect(count(out, /class="spx__cell spx__cell--future"/g)).toBe(120);
    expect(out).not.toContain('spx__cell--skip');
    expect(out).toContain('<g class="spx__g spx__g--block" data-hl="block">');
    expect(out).toContain('<g class="spx__g spx__g--win" data-hl="win">');
    expect(out).toContain('<g class="spx__g spx__g--cmp">');
    expect(out).toContain('<p class="spx__row">逐个读 <b data-v="fine">94</b> 对</p>');
    expect(out).toContain('<p class="spx__row" data-v="score">打分 28 个块摘要</p>');
    expect(out).toContain('<p class="spx__row" data-hl="kv">KV 存 <b data-v="kv">16</b> 个 token</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('MoBA: only whole blocks, the rest is skipped', () => {
    const out = renderToStaticMarkup(<SparseMaskPanel kind="moba" />);
    expect(count(out, /class="spx__cell spx__cell--block"/g)).toBe(88);
    expect(count(out, /class="spx__cell spx__cell--skip"/g)).toBe(48);
    expect(out).not.toContain('data-hl="win"');
    expect(out).toContain(`<rect class="spx__cell spx__cell--skip" data-i="15" data-j="9" x="${spX(9)}" y="${spY(15)}"`);
    expect(out).toContain('<b data-v="fine">88</b>');
    expect(out).toContain('打分 24 个块');
    expect(out).not.toContain('<!-- -->');
  });
  it('DSA: single tokens, scattered, and the indexer scores every visible pair', () => {
    const out = renderToStaticMarkup(<SparseMaskPanel kind="dsa" />);
    expect(count(out, /class="spx__cell spx__cell--token"/g)).toBe(58);
    expect(count(out, /class="spx__cell spx__cell--skip"/g)).toBe(78);
    expect(out).toContain('<g class="spx__g spx__g--token" data-hl="token">');
    expect(out).not.toContain('data-hl="block"');
    expect(out).toContain(`<rect class="spx__cell spx__cell--token" data-i="15" data-j="9" x="${spX(9)}" y="${spY(15)}"`);
    expect(out).toContain('<p class="spx__row" data-v="score">indexer 打分 136 对</p>');
    expect(out).not.toContain('<!-- -->');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/sparse-attention.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/SparseMaskPanel'`。

- [ ] **Step 3: 数据和几何**

新建 `src/lib/sparse-attention.ts`：

```ts
/**
 * sparse-attention「图示」：16 个 token 的因果 attention，三种可训练稀疏 attention 各让第 i 个 query 读哪些 key（行是 query，列是 key，从 0 起；j > i 看不见）。
 * 三个面板用同一组玩具打分 relevance(i, j) = SP_IMP[j] + recency(i − j)：key 0 是开头的 token，key 9 是一个孤立的高分 token（needle），其余是背景，
 * 再加上「越近越相关」的一点点。块长 4，一共 4 块。
 * NSA：三个分支。压缩分支把每个完整的块压成一个摘要粗读（紫色）；选择分支读 n = 2 块（当前块必选，另按块的打分选 1 块）；滑动窗口读最近 4 个 token。
 * MoBA：选 k = 2 块（当前块必选、算在 k 里，另按 q 和块内 key 均值的内积选 1 块），块里的 key 全读。
 * DSA：lightning indexer 给每个看得见的 token 打分，每个 query 选 k = 4 个 token（不足 4 个时全选）。
 * 和 solutions/architectures/sparse_attention.py 的 block_topk_mask（MoBA，k = 2）、token_topk_mask（DSA，k = 4）用同一组打分，选出的格子一样。
 * 示意：打分是随手取的，块长、k、窗口都按 16 个 token 取得很小（论文里 NSA 的块长 64、窗口 512，DSA 选 2048 个 token）。
 */

export type SpKind = 'nsa' | 'moba' | 'dsa';
export const SP_KINDS: readonly SpKind[] = ['nsa', 'moba', 'dsa'];

/** token 数、块长、选几块（含当前块）、NSA 的窗口、DSA 选几个 token */
export const SP_T = 16;
export const SP_B = 4;
export const SP_TOPK_BLOCKS = 2;
export const SP_WINDOW = 4;
export const SP_TOPK_TOKENS = 4;
/** 完整的因果 attention 要读的对数 */
export const SP_FULL = (SP_T * (SP_T + 1)) / 2;

/** 每个 key 自己的打分（示意）：key 0 是开头的 token，key 9 是孤立的高分 token，第 1 块整体中等 */
export const SP_IMP: readonly number[] = [0.7, 0.12, 0.08, 0.05, 0.4, 0.33, 0.45, 0.3, 0.04, 0.9, 0.06, 0.1, 0.2, 0.11, 0.25, 0.09];

/** 越近越相关：自己加 0.55，前一个加 0.32，再往前不加 */
export function recency(d: number): number {
  if (d === 0) return 0.55;
  if (d === 1) return 0.32;
  return 0;
}

/** 第 i 个 query 对第 j 个 key 的打分（只对 j ≤ i 有意义） */
export function relevance(i: number, j: number): number {
  return SP_IMP[j] + recency(i - j);
}

/** 第 b 块对第 i 个 query 的打分：块里 4 个 key 打分的平均（MoBA 的 q 和块内 key 均值的内积；NSA 压缩分支的打分在玩具里排序相同） */
export function blockScore(i: number, b: number): number {
  let s = 0;
  for (let j = b * SP_B; j < (b + 1) * SP_B; j++) s += relevance(i, j);
  return s / SP_B;
}

/** 第 i 个 query 选中的块（从小到大）：当前块必选，再从当前块之前的块里按打分选 SP_TOPK_BLOCKS − 1 块；未来的块不选 */
export function selectedBlocks(i: number): number[] {
  const cur = Math.floor(i / SP_B);
  const history = Array.from({ length: cur }, (_, b) => b).sort((a, b) => blockScore(i, b) - blockScore(i, a));
  return [cur, ...history.slice(0, SP_TOPK_BLOCKS - 1)].sort((a, b) => a - b);
}

/** 第 i 个 query 选中的 token（从小到大）：看得见的 i + 1 个里打分最高的 SP_TOPK_TOKENS 个，不足时全选 */
export function selectedTokens(i: number): number[] {
  const visible = Array.from({ length: i + 1 }, (_, j) => j).sort((a, b) => relevance(i, b) - relevance(i, a));
  return visible.slice(0, SP_TOPK_TOKENS).sort((a, b) => a - b);
}

/** 一个格子怎么读：win 滑动窗口、block 选中的块、cmp 只经过压缩分支的块摘要、token 选中的 token、skip 不读、future 看不见 */
export type SpCell = 'future' | 'win' | 'block' | 'cmp' | 'token' | 'skip';

export function cellOf(kind: SpKind, i: number, j: number): SpCell {
  if (j > i) return 'future';
  if (kind === 'dsa') return selectedTokens(i).includes(j) ? 'token' : 'skip';
  const inBlock = selectedBlocks(i).includes(Math.floor(j / SP_B));
  if (kind === 'moba') return inBlock ? 'block' : 'skip';
  if (i - j < SP_WINDOW) return 'win';
  return inBlock ? 'block' : 'cmp';
}

/** 16 × 16 里某一类格子的个数 */
export function countCells(kind: SpKind, c: SpCell): number {
  let n = 0;
  for (let i = 0; i < SP_T; i++) for (let j = 0; j < SP_T; j++) if (cellOf(kind, i, j) === c) n += 1;
  return n;
}

/** 逐个读的 (query, key) 对：NSA 是窗口加选中的块，MoBA 是选中的块，DSA 是选中的 token */
export function finePairs(kind: SpKind): number {
  if (kind === 'nsa') return countCells('nsa', 'win') + countCells('nsa', 'block');
  return countCells(kind, kind === 'moba' ? 'block' : 'token');
}

/**
 * 为了选，要先打多少分：NSA 的压缩分支给每个完整的块算一个摘要的打分（第 i 个 query 有 ⌊(i + 1)/4⌋ 个）；
 * MoBA 给当前块之前的每一块打分（当前块必选，不用打分）；DSA 的 indexer 给看得见的每个 token 打分。
 */
export function scoreCount(kind: SpKind): number {
  let n = 0;
  for (let i = 0; i < SP_T; i++) {
    if (kind === 'nsa') n += Math.floor((i + 1) / SP_B);
    else if (kind === 'moba') n += Math.floor(i / SP_B);
    else n += i + 1;
  }
  return n;
}

/** 读数里「打分」那一行 */
export function scoreText(kind: SpKind): string {
  if (kind === 'nsa') return `打分 ${scoreCount('nsa')} 个块摘要`;
  if (kind === 'moba') return `打分 ${scoreCount('moba')} 个块`;
  return `indexer 打分 ${scoreCount('dsa')} 对`;
}

/** 几何（SVG 坐标）：最上面一行是每个 key 自己的打分，下面是 16 × 16 的格子；块与块之间多空 2 */
export const SP = {
  W: 150,
  X0: 8,
  IMP_Y: 2,
  CELL: 7,
  GAP: 1,
  BGAP: 3,
  Y0: 13,
  H: 150,
} as const;
const STEP = SP.CELL + SP.GAP;
export const spX = (j: number): number => SP.X0 + j * STEP + Math.floor(j / SP_B) * (SP.BGAP - SP.GAP);
export const spY = (i: number): number => SP.Y0 + i * STEP + Math.floor(i / SP_B) * (SP.BGAP - SP.GAP);
/** 格子的边长（16 格、15 个空隙，其中 3 个是块间的） */
export const SP_GRID = spX(SP_T - 1) + SP.CELL - SP.X0;
```

玩具的打分（`SP_IMP`）是计划作者挑的，要同时满足三件事，改的时候三件一起看：所有 key 的打分两两不同，DSA 的 top-4 没有并列；第 1 块（key 4–7）的平均高于 key 9 所在的第 2 块，第 12–15 行的 MoBA 选不到 key 9；滑动窗口跨过块的边界（第 13 行的窗口是 key 10–13），NSA 和 MoBA 的面板不一样。Task 2 的 pytest 用同一组数（`IMP`）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/SparseMaskPanel.tsx`：

```tsx
import { cellOf, finePairs, scoreText, SP, SP_B, SP_IMP, SP_T, SP_TOPK_BLOCKS, SP_TOPK_TOKENS, SP_WINDOW, spX, spY, type SpCell, type SpKind } from '../../lib/sparse-attention';
import { Board } from './primitives/Board';

interface Props {
  kind: SpKind;
}

const LABEL: Record<SpKind, string> = {
  nsa: `NSA：16 个 token、块长 ${SP_B}；压缩分支粗读每个完整的块，选择分支读当前块和另 1 块，滑动窗口读最近 ${SP_WINDOW} 个 token，逐个读 ${finePairs('nsa')} 对`,
  moba: `MoBA：16 个 token、块长 ${SP_B}；每个 query 读 ${SP_TOPK_BLOCKS} 块，当前块必选，另按 q 和块内 key 均值的内积选 1 块，逐个读 ${finePairs('moba')} 对`,
  dsa: `DSA：16 个 token；lightning indexer 给看得见的每个 token 打分，每个 query 读打分最高的 ${SP_TOPK_TOKENS} 个，逐个读 ${finePairs('dsa')} 对`,
};

/** 每一类格子画在自己的 g 里；能联动的写上 data-hl */
const GROUPS: { cell: SpCell; hl?: string }[] = [
  { cell: 'future' },
  { cell: 'skip' },
  { cell: 'cmp' },
  { cell: 'block', hl: 'block' },
  { cell: 'win', hl: 'win' },
  { cell: 'token', hl: 'token' },
];

/**
 * sparse-attention 页 Compare 面板（静态）：16 × 16 的格子里，行是 query、列是 key，虚线格看不见（j > i）。
 * 最上面一行是每个 key 自己的打分（颜色越浓越高）：key 0 是开头的 token，key 9 是孤立的高分 token。
 * 主色是选中的块（NSA、MoBA）或选中的 token（DSA），绿色是 NSA 的滑动窗口，紫色是 NSA 只经过压缩分支粗读的块，灰色是不读的格子。
 * 联动 key：block（NSA、MoBA 选中的块 ↔ sparse_attention.py 里 block_topk_mask 选块的一行）；token（DSA 选中的 token ↔ token_topk_mask 选 token 的一行）；
 * win（NSA 的滑动窗口，只在图里）；kv（三个面板「KV 存 16 个 token」那一行 ↔ sparse_attention 里算全部打分的一行）。
 */
export default function SparseMaskPanel({ kind }: Props) {
  const cells = Array.from({ length: SP_T * SP_T }, (_, n) => ({ i: Math.floor(n / SP_T), j: n % SP_T }));
  return (
    <div className="spx" data-spx={kind}>
      <Board width={SP.W} height={SP.H} label={LABEL[kind]} framed={false}>
        <g className="spx__imp">
          {SP_IMP.map((v, j) => (
            <rect key={j} className="spx__key" data-j={j} x={spX(j)} y={SP.IMP_Y} width={SP.CELL} height={SP.CELL} fillOpacity={v} />
          ))}
        </g>
        {GROUPS.map(({ cell, hl }) => {
          const own = cells.filter((c) => cellOf(kind, c.i, c.j) === cell);
          if (own.length === 0) return null;
          return (
            <g key={cell} className={`spx__g spx__g--${cell}`} data-hl={hl}>
              {own.map((c) => (
                <rect key={`${c.i}-${c.j}`} className={`spx__cell spx__cell--${cell}`} data-i={c.i} data-j={c.j} x={spX(c.j)} y={spY(c.i)} width={SP.CELL} height={SP.CELL} />
              ))}
            </g>
          );
        })}
      </Board>
      <div className="spx__read mono">
        <p className="spx__row">
          {'逐个读 '}
          <b data-v="fine">{String(finePairs(kind))}</b>
          {' 对'}
        </p>
        <p className="spx__row" data-v="score">
          {scoreText(kind)}
        </p>
        <p className="spx__row" data-hl="kv">
          {'KV 存 '}
          <b data-v="kv">{String(SP_T)}</b>
          {' 个 token'}
        </p>
      </div>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/sparse-attention.test.tsx`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- SparseMaskPanel（sparse-attention 的 Compare 面板：NSA、MoBA、DSA 各让每个 query 读哪些 key） ---------- */
/* 三个面板是三种方法，不是演变关系：这张图不画箭头，三个面板等宽 */
.cmp:has(.spx) .cmp__panels { grid-auto-columns: minmax(0, 1fr); gap: 8px; }
.cmp:has(.spx) .cmp__arrow { display: none; }
.spx .viz-svg { max-width: 220px; margin: 6px auto 8px; }
/* 每个 key 自己的打分：颜色的浓淡（fill-opacity 属性）就是打分，这里不能再写 fill-opacity */
.spx__key { fill: var(--text-2); }
.spx__cell--block, .spx__cell--token { fill: var(--accent); fill-opacity: 0.85; }
.spx__cell--win { fill: var(--ok); fill-opacity: 0.85; }
.spx__cell--cmp { fill: var(--viz-latent); fill-opacity: 0.45; }
.spx__cell--skip { fill: var(--surface-2); stroke: var(--viz-muted); stroke-width: 0.4; }
.spx__cell--future { fill: none; stroke: var(--viz-muted); stroke-width: 0.4; stroke-dasharray: 1.5 1.5; stroke-opacity: 0.6; }
.spx__read { margin: 0; font-size: 0.78rem; line-height: 1.7; }
.spx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.spx__read b { color: var(--accent); }
.spx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

照 `LinAttnPanel` 的写法（`.cmp:has(.lna)`）：三个面板等宽、不画箭头；页面用 `mobile="stack"`，手机上三个面板上下排，`.cmp:has(.spx) .cmp__arrow` 比 `.cmp--stack .cmp__arrow` 更具体，箭头在手机上也不出现。格子不写字（D43 不涉及）。没有虚线的强调色块（D41）：看不见的格子不填充，只有 `--viz-muted` 的虚线描边；不读的格子是 `--surface-2` 填充加细实线。没有透明的命中层（D48）：格子都是实心的 `rect`。本计划不加新的文字和背景组合。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/sparse-attention.test.tsx`，看到失败后恢复（先 `cp src/lib/sparse-attention.ts .superpowers/sdd/7c-logs/sparse-attention.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. 当前块不算在 k 里：`history.slice(0, SP_TOPK_BLOCKS - 1)` 改成 `history.slice(0, SP_TOPK_BLOCKS)`：`5 failed`。
2. 未来的块也参加竞争：`Array.from({ length: cur }, (_, b) => b)` 改成 `Array.from({ length: SP_T / SP_B }, (_, b) => b).filter((b) => b !== cur)`：`4 failed`。
3. token 选成打分最低的：`relevance(i, b) - relevance(i, a)` 改成 `relevance(i, a) - relevance(i, b)`：`2 failed`。
4. 对角线也遮住：`if (j > i) return 'future';` 改成 `if (j >= i) return 'future';`：`6 failed`。
5. 窗口多一格：`if (i - j < SP_WINDOW)` 改成 `if (i - j <= SP_WINDOW)`：`3 failed`。
6. 块选成打分最低的：`blockScore(i, b) - blockScore(i, a)` 改成 `blockScore(i, a) - blockScore(i, b)`：`4 failed`。

第 1、2、3、4 条在 Task 2 的 Python 一侧各有对应的错误（`topk` 多取一块、`<` 改成 `!=`、`largest=False`、`tril(-1)`），那边的测试也抓得住；第 5 条是 NSA 的窗口，只在图里；第 6 条对应 Python 一侧玩具的测试（`test_the_toy_of_the_figure`）。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（7b 加的 `HybridMemoryExplorer` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `SparseMaskPanel`（sparse-attention 的 Compare 面板，静态）：`<SparseMaskPanel kind="nsa|moba|dsa" />`，16 个 token 的因果 attention 画成 16 × 16 的格子（行是 query、列是 key，块长 4），最上面一行是每个 key 自己的打分（颜色的浓淡；key 0 是开头的 token，key 9 是孤立的高分 token）。三个面板用同一组玩具打分：NSA 的压缩分支粗读每个完整的块（紫色）、选择分支读当前块和另 1 块（主色）、滑动窗口读最近 4 个 token（`--ok`）；MoBA 读当前块和另 1 块（按块内打分的平均选），最后 4 行里 key 9 所在的块被块内平均拉低、落选；DSA 每个 query 读打分最高的 4 个 token。读数是逐个读的对数（94、88、58，全读是 136）、为了选要先打多少分、KV 存多少个 token（都是 16）。联动 key：`block`（NSA、MoBA 选中的块）、`win`（NSA 的窗口）、`token`（DSA 选中的 token）、`kv`（「KV 存 16 个 token」那一行）。数据和几何在 `src/lib/sparse-attention.ts`，和 `solutions/architectures/sparse_attention.py` 的 `block_topk_mask`、`token_topk_mask` 选出的格子一样。三个面板不是演变关系，不画箭头（`viz.css` 的 `.cmp:has(.spx)`）。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `spx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  82 passed (82)`、`Tests  587 passed (587)`；pytest `375 passed`；`58 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`733 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/sparse-attention.ts src/components/viz/SparseMaskPanel.tsx tests/unit/sparse-attention.test.tsx src/styles/viz.css README.md
git commit -m "feat: SparseMaskPanel for sparse-attention (NSA, MoBA and DSA on one toy: which keys each query reads, block or token, what is scored to choose them, and that the KV cache stays full)"
```

---

### Task 2: sparse-attention 知识点（块级和 token 级 top-k 的 PyTorch 解法 + 页面 + E2E），architectures 模块的第八页；登记 `NSA`、`DSA`；从 attention-variants、hybrid-architectures 指过来

**推荐模型：** standard（内容照抄；已有的页只改 `related`）

**Files:**
- Create: `solutions/architectures/sparse_attention.py`、`solutions/architectures/test_sparse_attention.py`、`tests/e2e/sparse-attention.spec.ts`、`src/content/topics/architectures/sparse-attention.mdx`
- Modify: `src/data/glossary.ts`（`NSA`、`DSA`）、`src/content/topics/transformer/attention-variants.mdx`（`related`，已审）、`src/content/topics/architectures/hybrid-architectures.mdx`（`related`）、`tests/e2e/hybrid-architectures.spec.ts`（`related` 的列表）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 1 的 `SparseMaskPanel`（静态，`kind="nsa|moba|dsa"`）和它的联动 key `block`、`win`、`token`、`kv`；`solutions/transformer/attention_basics.py` 的 `causal_mask(T)`、`sdpa(q, k, v, mask)`（NumPy，测试里做对照，`pytest.ini` 的 `pythonpath` 已经有 `solutions/transformer`）。
- Produces：
  - `causal(T)`（`(T, T)` 的 bool，下三角为 True）、`block_topk_mask(block_scores, B, k)`（`block_scores` 是 `(T, T // B)`，返回 `(T, T)` 的 bool mask）、`token_topk_mask(index_scores, k)`（`index_scores` 是 `(T, T)`）、`sparse_attention(q, k, v, mask)`（`q`、`k` 是 `(T, d)`，`v` 是 `(T, d_v)`）。mask 里 True 表示这个 query 读这个 key。
  - 页面 `architectures/sparse-attention`（标题「可训练稀疏 attention：NSA、MoBA 与 DSA」），题目 id：`sparse-attn-native`（概念）、`sparse-attn-nsa`（计算）、`sparse-attn-compare`（对比）、`sparse-attn-savings`（开放）、`sparse-attn-impl`（手撕）。`related: [attention-variants, hybrid-architectures]`。
  - `@hl` 行：`block`（`block_topk_mask` 里取 topk 的一行）、`token`（`token_topk_mask` 里取 topk 的一行）、`kv`（`sparse_attention` 里对全部 key 打分的一行）。维度表的「KV cache」一列也是 `kv`。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/architectures/test_sparse_attention.py`：

```python
import numpy as np
import pytest
import torch

from attention_basics import causal_mask, sdpa
from sparse_attention import block_topk_mask, causal, sparse_attention, token_topk_mask

# 和 src/lib/sparse-attention.ts 同一组玩具打分：每个 key 自己的打分，加上「越近越相关」
IMP = [0.7, 0.12, 0.08, 0.05, 0.4, 0.33, 0.45, 0.3, 0.04, 0.9, 0.06, 0.1, 0.2, 0.11, 0.25, 0.09]


def toy_scores():
    T = len(IMP)
    rec = torch.zeros(T, T, dtype=torch.float64)
    rec.diagonal().fill_(0.55)  # 自己
    rec.diagonal(-1).fill_(0.32)  # 前一个 token
    rel = torch.tensor(IMP, dtype=torch.float64)[None, :] + rec
    return rel, rel.reshape(T, T // 4, 4).mean(dim=2)  # token 的打分和每一块的打分（块内 4 个 key 的平均）


def make(T=12, d=4, dv=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(T, d, generator=g, dtype=torch.float64)
    k = torch.randn(T, d, generator=g, dtype=torch.float64)
    v = torch.randn(T, dv, generator=g, dtype=torch.float64)
    return q, k, v


def rand_scores(T, n, seed=1):
    return torch.randn(T, n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


@pytest.mark.parametrize("k", [3, 4, 9])
def test_k_at_least_the_number_of_blocks_is_full_causal_attention(k):
    q, kk, v = make(T=12)
    mask = block_topk_mask(rand_scores(12, 3), 4, k)
    assert torch.equal(mask, causal(12))
    full = sdpa(q.numpy(), kk.numpy(), v.numpy(), causal_mask(12))
    np.testing.assert_allclose(sparse_attention(q, kk, v, mask).numpy(), full, rtol=1e-12)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_block_mask_never_sees_the_future(k):
    # 未来的块打分最高也不选
    s = rand_scores(12, 3)
    s[:, 2] += 100.0
    mask = block_topk_mask(s, 4, k)
    assert not (mask & ~causal(12)).any()
    assert not mask[:8, 8:].any()
    # 未来的块也不能占掉名额：第 1 块的 query 前面只有第 0 块，k ≥ 2 时一定选上它
    assert mask[4:8, :4].all() == (k >= 2)


def test_the_current_block_is_always_chosen_and_counts_toward_k():
    s = rand_scores(16, 4)
    s[torch.arange(16), torch.arange(16) // 4] = -100.0  # 当前块的打分最低
    mask = block_topk_mask(s, 4, 2)
    for i in range(16):
        start = i // 4 * 4
        assert mask[i, start:i + 1].all()
        chosen = {j // 4 for j in range(16) if mask[i, j]}
        assert len(chosen) == min(2, i // 4 + 1)


def test_token_mask_keeps_exactly_k_per_query_or_all_of_them():
    mask = token_topk_mask(rand_scores(10, 10, seed=2), 4)
    assert mask.sum(dim=1).tolist() == [min(4, i + 1) for i in range(10)]
    assert not (mask & ~causal(10)).any()
    assert torch.equal(token_topk_mask(rand_scores(10, 10, seed=2), 10), causal(10))


def test_unread_keys_do_not_change_the_output():
    q, k, v = make(T=12)
    mask = token_topk_mask(rand_scores(12, 12, seed=3), 3)
    out = sparse_attention(q, k, v, mask)
    k2, v2 = k.clone(), v.clone()
    k2[~mask[11]] += 5.0
    v2[~mask[11]] -= 7.0
    torch.testing.assert_close(sparse_attention(q, k2, v2, mask)[11], out[11])
    assert not torch.isnan(out).any()


def test_changing_future_tokens_does_not_change_past_outputs():
    q, k, v = make(T=12)
    mask = block_topk_mask(rand_scores(12, 3), 4, 2)
    before = sparse_attention(q, k, v, mask)
    k2, v2 = k.clone(), v.clone()
    k2[7:] *= 3.0
    v2[7:] += 1.0
    after = sparse_attention(q, k2, v2, mask)
    torch.testing.assert_close(after[:7], before[:7])


def test_the_toy_of_the_figure():
    rel, blocks = toy_scores()
    moba = block_topk_mask(blocks, 4, 2)
    assert int(moba.sum()) == 88
    assert {j // 4 for j in range(16) if moba[15, j]} == {1, 3}
    assert not moba[15, 9]  # 打分最高的 key 9 所在的第 2 块被块内平均拉低，落选
    dsa = token_topk_mask(rel, 4)
    assert int(dsa.sum()) == 58
    assert torch.nonzero(dsa[15]).flatten().tolist() == [0, 9, 14, 15]
    assert torch.nonzero(dsa[12]).flatten().tolist() == [0, 6, 9, 12]
```

`test_block_mask_never_sees_the_future` 的最后一条专门抓「未来的块也参加竞争」：解法最后和因果 mask 取与，未来的 key 怎样都读不到，但未来的块要是占了名额，第 1 块的 query 就选不上第 0 块。`test_the_toy_of_the_figure` 和 Task 1 的单元测试用同一组打分（`IMP` 就是 `SP_IMP`），锁定同样的 88、58 对和第 12、15 行选中的 token。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/architectures/test_sparse_attention.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'sparse_attention'`。

- [ ] **Step 3: 实现**

新建 `solutions/architectures/sparse_attention.py`：

```python
"""可训练稀疏 attention 的两种选择方式和按 mask 做的 attention，PyTorch。
块级 top-k（MoBA 的做法：当前块必选、算在 k 里，未来的块不选）和 token 级 top-k（DSA 的做法：indexer 打分以后每个 query 选 k 个 token），
都返回 (T, T) 的 bool mask（True 表示这个 query 读这个 key）；sparse_attention 只在 mask 为 True 的位置上做 softmax attention。"""
import math

import torch


# @region:main
def causal(T):
    # @step:1 因果 mask：第 i 个 query 只看 j ≤ i 的 key
    return torch.ones(T, T, dtype=torch.bool).tril()


def block_topk_mask(block_scores, B, k):
    # @step:2 块级 top-k：block_scores[i, b] 是第 i 个 query 对第 b 块的打分（MoBA 用 q 和块内 key 均值的内积），块长 B
    T, nb = block_scores.shape
    cur = torch.arange(T) // B  # 每个 query 所在的块
    b = torch.arange(nb)
    # ⚠️ 未来的块不能参加竞争（打分设成 −∞）；当前块必选（设成 +∞），并且算在 k 里
    s = torch.where(b[None, :] < cur[:, None], block_scores, -math.inf)
    s = torch.where(b[None, :] == cur[:, None], math.inf, s)
    top = s.topk(min(k, nb), dim=1).indices  # @hl:block
    # 前面不足 k 块时，topk 也会取到 −∞ 的块，这些不算
    chosen = torch.zeros(T, nb, dtype=torch.bool).scatter(1, top, True) & (s > -math.inf)
    # 💡 选中的块里的 key 全读；当前块里仍按因果，只读到自己为止
    return chosen[:, torch.arange(T) // B] & causal(T)


def token_topk_mask(index_scores, k):
    # @step:3 token 级 top-k：index_scores[i, j] 是 indexer 给第 i 个 query、第 j 个 key 的打分，每个 query 选打分最高的 k 个（看得见的不足 k 个时全选）
    T = index_scores.shape[0]
    s = torch.where(causal(T), index_scores, -math.inf)
    top = s.topk(min(k, T), dim=1).indices  # @hl:token
    return torch.zeros(T, T, dtype=torch.bool).scatter(1, top, True) & causal(T)


def sparse_attention(q, k, v, mask):
    # @step:4 按 mask 做 softmax attention：q、k 是 (T, d)，v 是 (T, d_v)，mask 是 (T, T) 的 bool
    # 💡 打分照样对全部 key 算（K、V 全量留在 cache 里），只是 mask 为 False 的不进 softmax；真正的 kernel 只读选中的块或 token
    scores = q @ k.T / math.sqrt(q.shape[-1])  # @hl:kv
    # ⚠️ 用 torch.where 把没选中的位置设成 −∞，不要把打分乘上布尔 mask：乘 0 得到的是 0 分，softmax 以后照样有权重
    scores = torch.where(mask, scores, -math.inf)
    return scores.softmax(dim=-1) @ v
# @endregion
```

不导入别的解法：完整的因果 attention 在「SDPA 与 causal mask」那一页（NumPy 的 `attention_basics.py`），只在测试里拿来对照。MoBA 论文的写法是把当前块的门直接设成 1；代码里把当前块的打分设成 $+\infty$，效果一样（选中、而且算在 $k$ 里），页面的 `sparse-attn-impl` 交代了这一点。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/architectures/test_sparse_attention.py`
Expected：`11 passed`。

Run: `npm run test:py`
Expected：`386 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/architectures/sparse_attention.py .superpowers/sdd/7c-logs/sparse_attention.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/architectures/test_sparse_attention.py -o addopts=`，看完 `cp .superpowers/sdd/7c-logs/sparse_attention.py.bak solutions/architectures/sparse_attention.py` 改回去：
1. 当前块不算在 k 里：把 `top = s.topk(min(k, nb), dim=1).indices` 改成 `top = s.topk(min(k + 1, nb), dim=1).indices`。Expected：`3 failed, 8 passed`（`test_block_mask_never_sees_the_future[1]`、`test_the_current_block_is_always_chosen_and_counts_toward_k`、`test_the_toy_of_the_figure`）。
2. 未来的块也参加竞争：把 `b[None, :] < cur[:, None]` 改成 `b[None, :] != cur[:, None]`。Expected：`3 failed, 8 passed`（`test_block_mask_never_sees_the_future[2]`、`test_the_current_block_is_always_chosen_and_counts_toward_k`、`test_the_toy_of_the_figure`；最后和因果 mask 取与，未来的 key 仍然读不到，抓住它的是「名额被占」）。
3. token 选成打分最低的：把 `s.topk(min(k, T), dim=1)` 改成 `s.topk(min(k, T), dim=1, largest=False)`。Expected：`3 failed, 8 passed`（`test_the_toy_of_the_figure`、`test_token_mask_keeps_exactly_k_per_query_or_all_of_them`、`test_unread_keys_do_not_change_the_output`）。
4. 把打分乘上布尔 mask：把 `scores = torch.where(mask, scores, -math.inf)` 改成 `scores = scores * mask`。Expected：`5 failed, 6 passed`（`test_k_at_least_the_number_of_blocks_is_full_causal_attention` 的三个、`test_changing_future_tokens_does_not_change_past_outputs`、`test_unread_keys_do_not_change_the_output`）。
5. 对角线也遮住：把 `.tril()` 改成 `.tril(-1)`。Expected：`8 failed, 3 passed`（通过的只有 `test_block_mask_never_sees_the_future` 的三个）。
6. 当前块不强制选：把 `s = torch.where(b[None, :] == cur[:, None], math.inf, s)` 改成 `s = torch.where(b[None, :] == cur[:, None], block_scores, s)`。Expected：`2 failed, 9 passed`（`test_the_current_block_is_always_chosen_and_counts_toward_k`、`test_the_toy_of_the_figure`）。

第 1、2、3、5 条和 Task 1 的 TS 一侧第 1、2、3、4 条（当前块不算在 k 里、未来的块参加竞争、token 选成打分最低的、对角线也遮住）是同一个错误，两边都抓得住。

恢复后 `cmp .superpowers/sdd/7c-logs/sparse_attention.py.bak solutions/architectures/sparse_attention.py` 没有输出，再跑一次，`11 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/sparse-attention.spec.ts`：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'architectures/sparse-attention/';
const CODE = 'figure.ac';
const NAMES = ['NSA', 'MoBA', 'DSA'];
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);
const keysOf = (els: Element[]) => els.map((el) => Number(el.getAttribute('data-j')));

test('the three panels read 94, 88 and 58 of the 136 causal pairs, by blocks, a window or tokens, and all keep 16 tokens of KV', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, block, win, cmp, token, skip, fine, score] of [
    ['NSA', 36, 58, 42, 0, 0, '94', '打分 28 个块摘要'],
    ['MoBA', 88, 0, 0, 0, 48, '88', '打分 24 个块'],
    ['DSA', 0, 0, 0, 58, 78, '58', 'indexer 打分 136 对'],
  ] as const) {
    const p = panel(page, name);
    await expect(p.locator('.spx__cell--block'), name).toHaveCount(block);
    await expect(p.locator('.spx__cell--win'), name).toHaveCount(win);
    await expect(p.locator('.spx__cell--cmp'), name).toHaveCount(cmp);
    await expect(p.locator('.spx__cell--token'), name).toHaveCount(token);
    await expect(p.locator('.spx__cell--skip'), name).toHaveCount(skip);
    await expect(p.locator('.spx__cell--future'), name).toHaveCount(120);
    await expect(p.locator('.spx__key'), name).toHaveCount(16);
    await expect(p.locator('[data-v="fine"]'), name).toHaveText(fine);
    await expect(p.locator('[data-v="score"]'), name).toHaveText(score);
    await expect(p.locator('[data-v="kv"]'), name).toHaveText('16');
  }
  // 最后一行：MoBA 读当前块（12–15）和第 1 块（4–7），key 9 所在的第 2 块落选；DSA 按 token 选中了 key 9
  const row = (name: string, cls: string) => panel(page, name).locator(`.spx__cell--${cls}[data-i="15"]`).evaluateAll(keysOf);
  expect(await row('MoBA', 'block')).toEqual([4, 5, 6, 7, 12, 13, 14, 15]);
  expect(await row('DSA', 'token')).toEqual([0, 9, 14, 15]);
  expect(await row('NSA', 'win')).toEqual([12, 13, 14, 15]);
  expect(await row('NSA', 'block')).toEqual([4, 5, 6, 7]);
  expect(await row('NSA', 'cmp')).toEqual([0, 1, 2, 3, 8, 9, 10, 11]);
  await expect(page.locator('figure.cmp thead th')).toHaveText(['方法', '选择粒度', '打分器', '训练方式', 'KV cache']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

test('pointing at a chosen block, the window, a chosen token or a KV readout lights the same thing in every panel and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await point(panel(page, 'MoBA').locator('.spx__cell--block').first(), mobile);
  // NSA、MoBA 选中的块 + 代码一行
  await expect(page.locator('.spx__g--block[data-hl-on]')).toHaveCount(2);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('top = s.topk(min(k, nb), dim=1).indices');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(panel(page, 'NSA').locator('.spx__cell--win').first(), mobile);
  // 滑动窗口只在 NSA 里，没有代码
  await expect(page.locator('.spx__g--win[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(1);
  await point(panel(page, 'DSA').locator('.spx__cell--token').first(), mobile);
  await expect(page.locator('.spx__g--token[data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('top = s.topk(min(k, T), dim=1).indices');
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  await point(panel(page, 'DSA').locator('.spx__row[data-hl="kv"]'), mobile);
  // 三行读数 + 维度表的 KV cache 一列（表头和三格）+ 代码一行
  await expect(page.locator('.spx__row[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(4);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('scores = q @ k.T / math.sqrt(q.shape[-1])');
  await expect(page.locator('[data-hl-on]')).toHaveCount(8);
});

test('each linked line of the code lights its cells and readouts', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['block', 'top = s.topk(min(k, nb), dim=1).indices', 3],
    ['token', 'top = s.topk(min(k, T), dim=1).indices', 2],
    ['kv', 'scores = q @ k.T / math.sqrt(q.shape[-1])', 8],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/sparse_attention.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def causal(T):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「SDPA 与 causal mask」那一页');
  await expect(page.locator('.article')).toContainText('「MHA / MQA / GQA / MLA」那一页');
  await expect(page.locator('.article')).toContainText('「混合架构：线性层与 attention 层怎么配比」那一页');
});

test('chosen blocks and tokens keep the accent fill, the window the ok colour and the compressed blocks the latent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const fill = (name: string, cls: string) => panel(page, name).locator(`.spx__cell--${cls}`).first().evaluate((el) => getComputedStyle(el).fill);
  expect(await fill('NSA', 'block')).toBe(accent);
  expect(await fill('MoBA', 'block')).toBe(accent);
  expect(await fill('DSA', 'token')).toBe(accent);
  expect(await fill('NSA', 'win')).toBe(await tokenColor(page, '--ok'));
  expect(await fill('NSA', 'cmp')).toBe(await tokenColor(page, '--viz-latent'));
  for (const name of NAMES) {
    expect(await panel(page, name).locator('[data-v="fine"]').evaluate((el) => getComputedStyle(el).color), name).toBe(accent);
  }
});

test('the panels sit side by side on desktop and stack on mobile, with no arrows, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, 'NSA').locator('.cmp__panel').boundingBox())!;
  const b = (await panel(page, 'MoBA').locator('.cmp__panel').boundingBox())!;
  const c = (await panel(page, 'DSA').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') {
    expect(b.y).toBeGreaterThan(a.y + a.height - 1);
    expect(c.y).toBeGreaterThan(b.y + b.height - 1);
  } else {
    expect(Math.abs(b.y - a.y)).toBeLessThan(1);
    expect(Math.abs(c.y - a.y)).toBeLessThan(1);
  }
  expect(Math.abs(b.width - a.width)).toBeLessThan(1);
  expect(Math.abs(c.width - a.width)).toBeLessThan(1);
  for (const arrow of await page.locator('figure.cmp .cmp__arrow').all()) await expect(arrow).toBeHidden();
  await expectFiguresFit(page);
});

test('the glossary sends NSA and DSA here, and attention-variants and hybrid-architectures point here', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['#gl-nsa', '#gl-dsa']) {
    await expect(page.locator(id), id).toHaveCount(1);
    await expect(page.locator(`${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  const others = ['transformer/attention-variants', 'architectures/hybrid-architectures'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="architectures/sparse-attention/"]'), other).toHaveCount(1);
    await page.goto(URL);
  }
});

test('the architectures module lists sparse-attention eighth, with code', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared', 'linear-attention', 'mamba-ssm', 'deltanet-family', 'hybrid-architectures', 'sparse-attention']);
  await expect(page.locator('article[data-topic="sparse-attention"]')).toContainText('含手撕');
});
```

高亮的个数：`block` 是 NSA、MoBA 两个面板的 `g.spx__g--block` 和代码一行，共 3；`win` 只有 NSA 的 `g.spx__g--win`，共 1（没有代码）；`token` 是 DSA 的 `g.spx__g--token` 和代码一行，共 2；`kv` 是三个面板的第三行读数、维度表「KV cache」一列的表头和三格、代码一行，共 8。手机上三个面板上下排（`mobile="stack"`），箭头都是隐藏的。最后一条测试里两个已有的页面只查 `related`：本计划不在它们的正文里加指向（Design decision 12）。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/sparse-attention.spec.ts`
Expected：`58 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/architectures/sparse-attention.mdx`：

````mdx
---
title: 可训练稀疏 attention：NSA、MoBA 与 DSA
module: architectures
order: 8
summary: 长上下文时，full attention 每生成一个 token 都要读前面全部的 KV，prefill 的计算随长度平方增长。可训练稀疏 attention 让每个 query 只逐个读挑出来的一部分 key，而且从训练时就这样读：NSA 用压缩、选块、滑动窗口三个分支，MoBA 按 query 和块内 key 均值的内积选块，DSA 用一个轻量的 indexer 给每个历史 token 打分、选打分最高的一批 token。三者省的是计算和每一步的读取，KV cache 仍然全部保留；挑之前要先打分，DSA 的 indexer 仍要扫描全部前缀
keyPoints:
  - 训练时就稀疏和推理时才稀疏：NSA（2502.11089）认为推理时才稀疏的方法大多只在 prefill 或只在解码时稀疏，和 GQA 这类共享 KV 的结构也不配；在训练好的 full attention 模型上事后稀疏，会让模型偏离预训练时的优化轨迹。可训练的稀疏 attention 在预训练（NSA、MoBA）或继续训练（DSA）时就用稀疏的读法
  - NSA 的三个分支（2502.11089）各有自己的 K、V，用 sigmoid 门加权相加：压缩分支把每个长 32、步长 16 的块用 MLP 压成一个 key；选择分支按压缩分支的 attention 打分选 16 个长 64 的块（含固定的 1 个开头块和 2 个本地块），同一个 GQA 组的 head 共享选中的块；滑动窗口读最近 512 个 token
  - MoBA（2502.13189）把 MoE 的路由用到 attention 上：块的打分是 $q$ 和块内 key 均值的内积，选 top-k 块；当前块必选、算在 $k$ 里，块内用因果 mask，未来的块不选；不加参数，可以和 full attention 按层或分阶段混用，摘要说已用于 Kimi 的长上下文服务
  - DSA（DeepSeek-V3.2，2512.02556）：lightning indexer 给第 $t$ 个 query 和前面的第 $s$ 个 token 打分 $I_{t,s} = \sum_j w^I_{t,j} \operatorname{ReLU}(q^I_{t,j} \cdot k^I_s)$（$j$ 是 indexer 的头），每个 query 选打分最高的 2048 个 token；建在 MLA 的 MQA 模式上，从上下文已扩到 128K 的 V3.1-Terminus 继续训练：先冻住主模型、只训 indexer 对齐稠密 attention 的分布，再一起训
  - 省的是计算和读取，不省 KV：选中的 key 每一步都在变，全部 KV 都要留着；打分器本身也看全部前缀，DSA 的 indexer 仍是 $O(L^2)$（$L$ 是序列长度）。块级（NSA、MoBA）访存连续，但块的摘要会稀释块里单个关键的 token，2511.11571 算出选块的信噪比随 $\sqrt{d_h / B}$ 增长（$d_h$ 是 head 的维度，$B$ 是块长）；token 级（DSA）更细，访存不连续
stats:
  - { value: "5632 / 65536", label: "NSA 在 64k 上下文时解码一步读的等效 token 数对 full attention，论文按读取量估计的加速是 11.6 倍（2502.11089 表 4）" }
  - { value: "2048", label: "DSA 每个 query token 选的 key-value 个数（DeepSeek-V3.2）" }
  - { value: "81.25%", label: "MoBA 在 8K 长度、块长 512、选 3 块时最后一个 token 的稀疏度（1 − 3 × 512 / 8192）" }
questions:
  - id: sparse-attn-native
    type: 概念
    q: 「推理时才稀疏」和「训练时就稀疏」的 attention 有什么区别？NSA 为什么认为前者省不了多少，也不容易做好？
    a: |
      推理时才稀疏（training-free）指模型用 full attention 训练好，推理时按某个规则只读一部分 KV，比如 Quest 按块里 key 逐维的最大、最小值估计块的打分，`H2O` 按累积的 attention 打分丢掉 token。NSA（2502.11089）§2 把这类方法的问题分成两类：

      - **省不了多少（§2.1）**：
        - 只在一个阶段稀疏：`H2O` 这一类只在解码时稀疏，prefill 还要先做算 attention map、建索引这样的预处理；MInference 这一类只管 prefill。
        - 和共享 KV 的结构不配：GQA 里同一组的几个 query head 共用一份 KV，Quest 这样每个 head 各选各的，一组要从显存读的是这一组所有 head 选中部分的并集，读取量省不下来。
      - **不容易做好（§2.2）**：
        - 事后稀疏会让模型偏离预训练时的优化轨迹。论文引用的结果是 top 20% 的 attention 只覆盖 70% 的 attention 总分，预训练模型里 retrieval head 这样的结构推理时容易被剪掉。
        - 想把选择也训练起来又有障碍：k-means 聚类、SimHash 这些离散操作不可微；按 token 选的方法反向传播时要读大量不连续的 KV，用不上 FlashAttention 这样的 kernel。

      训练时就稀疏（native / trainable）指在预训练（NSA、MoBA）或继续训练（DSA）时就用稀疏 attention：参数在训练中适应稀疏的读法，选择的规则从一开始就按训练和推理都能高效实现来设计（NSA 按块选、同一组的 head 共享选择）。NSA 摘要说，用 NSA 预训练的模型在通用基准、长上下文任务和指令推理上持平或超过 full attention 模型。

      **追问：NSA 为什么不给选择单独加一个损失？** NSA §6.1 在 3B 的模型上试过两种替代：用辅助损失训练的选择器（另加 query 和每块的代表 key，用 KL 散度监督块的重要性）和 Quest 那样不加参数的选择（训练开头先用 1000 步 full attention），loss 都比 NSA 差。NSA 选块用的打分是压缩分支 attention 的副产品，不加参数、也不加损失。DSA 后来正是用 KL 散度让 indexer 对齐稠密 attention 的分布（本页「推导」一节）。

      **追问：块选择在 GQA 下按什么粒度做？** NSA 把一个 GQA 组里所有 query head 的打分加起来，整组共享一组选中的块；MoBA 每个 head 各选各的；DSA 建在 MLA 的 MQA 模式上，一个 token 的所有 query head 共享一组 token。2026 年的 2606.13392（`MSA`，v2）同样建在 GQA 上：一个轻量的 Index Branch 给 KV 块打分，每个 GQA 组各自选 top-k 块，Main Branch 只在选中的块上做精确的块稀疏 attention。摘要说在一个 109B 参数、原生多模态训练的模型上和 GQA 持平，1M 上下文时每个 token 的 attention 计算降到 1/28.4；配合自己设计的 kernel，在 H800 上 prefill 快 14.2 倍、解码快 7.6 倍（摘要没有写这两个数是在多长的上下文上测的）。
  - id: sparse-attn-nsa
    type: 计算
    q: NSA 的配置是压缩块长 $l = 32$、步长 $d = 16$，选择块长 $l' = 64$、选 $n = 16$ 块，滑动窗口 $w = 512$。上下文里已有 $L = 65{,}536$ 个 token 时，解码一步每个分支最多读多少个 token？和 full attention 比呢？8k 的上下文呢？
    a: |
      论文 §5.2：解码一步最多读 $\lfloor (L - l)/d \rfloor$ 个压缩 token、$n l'$ 个选中的 token 和 $w$ 个邻近的 token。

      - 压缩分支：$\lfloor (65{,}536 - 32)/16 \rfloor = 4094$ 个压缩 token。
      - 选择分支：$n l' = 16 \times 64 = 1024$ 个 token（16 块里含固定的 1 个开头块和 2 个本地块）。
      - 滑动窗口：$w = 512$ 个 token。

      一共 $4094 + 1024 + 512 = 5630$，论文表 4 写 5632（读取量按等效的 token 数计）；full attention 要读 65,536 个，$65{,}536 / 5632 \approx 11.6$。8k 时是 $\lfloor 8160/16 \rfloor + 1024 + 512 = 2046$，表 4 写 2048，$8192 / 2048 = 4$。上下文越长越省：选择和窗口两项是常数，只有压缩分支随长度增长，约为长度的 1/16。

      这两个倍数是论文按读取量估计的「Expected Speedup」：解码的算术强度低、受显存带宽限制，表 4 的说明是期望的加速大约和读取量成线性关系，不是实测的延迟。实测的是 kernel：8 卡 A100 上，和同样用 Triton 写的 FlashAttention-2 比，64k 时前向快 9.0 倍、反向快 6.0 倍。

      读得少，存的并不少：选择分支随时可能选到任何一块，KV cache 里仍然要存全部 65,536 个 token 的 K、V（本页「面试追问」一节的 `sparse-attn-savings`）。

      **追问：DSA 之后 DeepSeek 又怎样压缩 attention？** 2026 年的 2606.19348（DeepSeek-V4 的预览版）介绍了两个 MoE 模型：DeepSeek-V4-Pro 是 1.6T 总参、49B 激活，DeepSeek-V4-Flash 是 284B 总参、13B 激活，都支持 1M 上下文，预训练用了 32T 以上的 token。attention 是 `CSA`（Compressed Sparse Attention）和 `HCA`（Heavily Compressed Attention）的混合。摘要说 1M 上下文时，V4-Pro 每个 token 推理的 FLOPs 是 DeepSeek-V3.2 的 27%，KV cache 是 10%；摘要没有说 `CSA`、`HCA` 和 DSA 的 indexer 是什么关系。
  - id: sparse-attn-compare
    type: 对比
    q: 对照本页「图示」一节，比较 NSA、MoBA、DSA 三个面板：每个 query 逐个读哪些 key，为了挑要先打多少分，KV 存多少？为什么最后几行里 MoBA 漏掉了打分最高的 key 9，DSA 却选中了它？
    a: |
      三个面板是同一个玩具：16 个 token 的因果 attention，块长 4，一共 4 块，key 从 0 数起。打分是每个 key 自己的打分（最上面一行，key 0 是开头的 token，key 9 是一个孤立的高分 token）加上一点「越近越相关」。完整的因果 attention 要读 136 对。

      - **NSA**：每行先用滑动窗口读最近 4 个 token（绿色，一共 58 对），选择分支再读当前块和按块打分另选的 1 块（前面有块时）里窗口以外的部分（主色，36 对），逐个读 94 对；其余完整的块只经过压缩分支的摘要粗读（紫色）。为了选块，压缩分支给每个完整的块算一个摘要的打分，16 行一共 28 个。
      - **MoBA**：每行读 2 块，当前块（块内按因果，只读到自己）和按块打分选出的 1 块，块里的 key 全读，一共 88 对。当前块必选、不用打分，只给当前块之前的块打分，一共 24 个。
      - **DSA**：indexer 给每行看得见的每个 token 都打分，16 行一共 136 对，和完整的 attention 一样多，只是每个打分便宜得多；每行读打分最高的 4 个 token，58 对。
      - **KV**：三个面板都存全部 16 个 token。每行选中的块、token 都不一样，后面的 query 还可能选到前面没选的，哪个都不能扔。

      key 9 在第 2 块（key 8 到 11）里，这一块别的三个 key 打分都很低，块的平均在第 12 行是 0.355（key 11 离得近，打分高一点），第 13 到 15 行是 0.275；第 1 块（key 4 到 7）四个 key 都中等，平均 0.37。第 12 到 15 行的当前块是第 3 块，只能再选 1 块，按平均选中的是第 1 块，key 9 所在的块落选，MoBA 这 4 行都读不到 key 9。DSA 按 token 打分，这 4 行都选中了 key 9。NSA 在这里同样选第 1 块，只有第 12 行靠滑动窗口读到 key 9（窗口是 key 9 到 12），第 13 到 15 行只能经过第 2 块的摘要粗读。

      块级选择访存连续、适合硬件，代价就是块的摘要会稀释块里单个关键的 token；token 级选择更细，但每一步读的 KV 不连续。
  - id: sparse-attn-savings
    type: 开放
    q: 可训练稀疏 attention 省的是什么、不省什么？上下文再长下去，新的瓶颈在哪里？
    a: |
      **省的：计算和读取。** DeepSeek-V3.2 说 DSA 把主模型核心 attention 的复杂度从 $O(L^2)$ 降到 $O(Lk)$，$k \ll L$ 是每个 query 选中的 token 数（取 2048）。解码每一步要从显存读的 KV 也随之减小；解码受显存带宽限制，读取量降下来就快（NSA 按读取量估计 64k 时快 11.6 倍，见本页「面试追问」一节的 `sparse-attn-nsa`）。

      **不省的：KV cache 的存储。** 每个 query 选中的块或 token 都不一样，后面的 query 随时可能选到前面没选的，全部 KV 都得留在显存里。`NOSA`（2510.13602）的引言就说，可训练的稀疏 attention 不减小 KV cache，因为任何一个 KV 都可能被某个 query 读到，所以在显存的限制下也放不下更大的 batch。`NOSA` 的做法是训练时就保证相邻两步解码选中的 token 大部分相同：把预算分成按 query 选的和不依赖 query 的两部分，后者保证重合的比例不低于 75%。这样大部分 KV 可以放在 CPU 内存里，每一步只换入一小部分新选中的块。v3 报告 8B 模型在 96K 输入时解码吞吐最多是 full attention 的 5.04 倍（一张 A800，经 PCIe 4.0 和 CPU 交换），这个数来自 GPU 上同样大的 KV 显存能放下 16 倍的 batch，不是单条序列变快。

      **挑之前要先打分。** 打分器自己也要看全部前缀：DSA 的 indexer 仍然是 $O(L^2)$，论文说它的计算比 MLA 少得多（头少、可以用 FP8 实现）；NSA 的压缩分支每一步读约 $L/16$ 个压缩 token，也随长度增长。上下文越长，这一项占的比例越大。

      - `HISA`（2603.28458，v5）先给块的池化表示打分、筛掉不相关的块，再只在留下的候选块里用原来的 indexer 按 token 精选，不用训练。`HISA` 近似而不是精确复现 DSA 的选择：按层分组的 IoU 在 92.58% 到 94.94% 之间，到最长的位置降到 78.66%。v5 报告在 DeepSeek-V3.2 上（8 张 H200、128K 输入、512 个输出 token）吞吐是官方 DSA 实现的 1.65 倍。
      - `MISA`（2605.07363）把 indexer 的头当成一池 expert，按 query 路由，只算其中几个头：DeepSeek-V3.2 的 indexer 有 64 个头，`MISA` 只用 8 个，不训练，LongBench 的平均分和稠密的 DSA indexer 相差不到 0.5。

      **挑的粒度。** 块级选择（NSA、MoBA）访存连续，适合 GPU；代价是块的摘要会稀释块里单个关键的 token（本页图里的 key 9）。2511.11571 把 MoBA 的选块看成信噪比问题：块的打分用块内 key 的平均，信噪比随 $\sqrt{d_h / B}$ 增长（$d_h$ 是 head 的维度，$B$ 是块长），所以建议用更小的块，并在 key 上加一个短的因果卷积，让相关的 token 在块里聚到一起。token 级选择（DSA）更细，但读的 KV 不连续。

      **追问：indexer 会不会成为新的瓶颈？** 2026 年的 2611.03768 说，DSA（DeepSeek-V3.2 和 `GLM-5` 系列的 attention）每一层前面的 lightning indexer 都要给整个 cache 打分、留下打分最高的 $k = 2048$ 个 token，长上下文时解码的时间花在 indexer 的扫描上，而不是它供给的稀疏 attention。相邻层选中的 token 几乎一样，于是让一层读上一个 indexer 层的选择，indexer 就能和本层的 attention 同时算，不用重新训练、不加权重。和 IndexCache（只让一部分层保留 indexer）组合以后，保留比例同为 1/2 时，解码比单用 IndexCache 最多快 14.5%（DeepSeek-V3.2）和 9.8%（`GLM-5`）；128K 上下文、保留比例 1/4 时，解码吞吐是原模型的 1.32 倍；LongBench、`RULER` 等的准确率和 IndexCache 相差在几个百分点以内。2026 年的 2608.01662（LongCat Sparse Attention）针对同样两个代价，indexer $O(L^2)$ 的打分和不连续的访存，用了三种办法：流式感知的索引（把分散的 KV 转成连续的布局）、跨层索引（一层的结果给相邻几层复用，配合跨层蒸馏）、分层索引（由粗到细，逐步收窄每个 query 的候选集）。摘要说从 69B 总参、3B 激活到 560B 总参、27B 激活的 scaling 实验里，在通用和长上下文基准上都和 full attention 持平。

      **追问：块级选择会漏掉什么？** 2026 年的 2611.21917（v2）以「按精确的 attention 质量选块」作参照，发现长上下文检索的损失来自选择器把关键的 token 排得太低，而不是预算不够。四个 `InfLLM-V2` 家族的 checkpoint 和 `NOSA-8B` 都在同样的 3 个「盲头」上丢掉多键检索：这些 head 本来要看关键的 token，块内 key 的平均摘要却把唯一起决定作用的那个 token 稀释了。不训练，只在这几个 head 上用 full attention，或换成一个 4-bit 的打分器（预算不变），都能补回大部分损失：`MiniCPM4.1-8B` 在 64K 上的多键检索准确率从 54.1% 升到 97.5%，和所有 head 都用 full attention 持平。摘要也说 MoBA 里这样的 head 很多。

      **追问：混合架构里的 full attention 层也能换成稀疏的吗？** 2026 年的 2608.30320 介绍的 `Qwen3.8-Flash-Next`（125B 总参、6B 激活）每 4 层里有 1 层 full attention，继续预训练时这些层换成了 `QSA`：按 micro-block 的粒度打分，用的是一个压缩的轻量 indexer。这个模型怎样配比线性层和 full attention 层，见「混合架构：线性层与 attention 层怎么配比」那一页。
  - id: sparse-attn-impl
    type: 手撕
    q: 用 PyTorch 写块级 top-k（MoBA 的做法：当前块必选、未来的块不选）和 token 级 top-k（DSA 的做法）两种选择，都返回 bool mask，再按 mask 做 softmax attention，并说明怎样测试。
    a: |
      完整代码和测试见本页「手撕」一节。关键几行：

      ```python
      s = torch.where(b[None, :] < cur[:, None], block_scores, -math.inf)  # 只有当前块之前的块参加竞争
      s = torch.where(b[None, :] == cur[:, None], math.inf, s)              # 当前块必选，算在 k 里
      top = s.topk(min(k, nb), dim=1).indices
      scores = torch.where(mask, scores, -math.inf)                         # 没选中的不进 softmax
      ```

      要点：

      - **块级**：先算每个 query 所在的块；未来的块打分设成 $-\infty$，当前块设成 $+\infty$，保证选中、而且算在 $k$ 里（MoBA 论文的写法是把当前块的门直接设成 1）；前面不足 $k$ 块时 topk 会取到 $-\infty$ 的块，要去掉；选中的块里的 key 全读，最后和因果 mask 取与，当前块里只读到自己。
      - **token 级**：看不见的位置设成 $-\infty$ 再取 topk，看得见的不足 $k$ 个时全选，同样和因果 mask 取与。
      - **attention**：用 `torch.where` 把没选中的打分设成 $-\infty$，不要乘布尔 mask：乘 0 得到的是 0 分，softmax 以后照样有权重。
      - **测试**：$k$ 不小于块数时等于完整的因果 attention（和「SDPA 与 causal mask」那一页 NumPy 的 `sdpa` 对照）；未来的块打分再高也不选，也不占名额；当前块总在、算在 $k$ 里；token 级每个 query 恰好选 $\min(k, i + 1)$ 个；没读的 key、value 改了不影响输出；改未来的 token 不影响过去的输出；和本页图里的玩具用同一组打分，选出同样的格子。
related: [attention-variants, hybrid-architectures]
papers:
  - { title: "Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention", arxiv: "2502.11089", year: 2025 }
  - { title: "MoBA: Mixture of Block Attention for Long-Context LLMs", arxiv: "2502.13189", year: 2025 }
  - { title: "NOSA: Native and Offloadable Sparse Attention", arxiv: "2510.13602", year: 2025 }
  - { title: "Optimizing Mixture of Block Attention", arxiv: "2511.11571", year: 2025 }
  - { title: "DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models", arxiv: "2512.02556", year: 2025 }
  - { title: "HISA: Efficient Hierarchical Indexing for Fine-Grained Sparse Attention", arxiv: "2603.28458", year: 2026 }
  - { title: "MISA: Mixture of Indexer Sparse Attention for Long-Context LLM Inference", arxiv: "2605.07363", year: 2026 }
  - { title: "MiniMax Sparse Attention", arxiv: "2606.13392", year: 2026 }
  - { title: "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence", arxiv: "2606.19348", year: 2026 }
  - { title: "LongCat Sparse Attention: Taming the Lightning via Streaming-aware Hierarchical Cross-Layer Indexing", arxiv: "2608.01662", year: 2026 }
  - { title: "On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability", arxiv: "2608.30320", year: 2026 }
  - { title: "Multi-layer Indexer: Overlapping Selection and Attention in DeepSeek Sparse Attention", arxiv: "2611.03768", year: 2026 }
  - { title: "Lost in a Few Heads: Diagnosing and Repairing Block Selection in Sparse Attention", arxiv: "2611.21917", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import SparseMaskPanel from '@/components/viz/SparseMaskPanel';

## 直觉

full attention 里，每个 query 都要和前面所有的 key 打分：prefill 的计算随长度平方增长，解码每一步都要把前面全部的 K、V 从显存读一遍。可是对一个 query 来说，真正起作用的 key 往往只占一部分，而且相邻的 key 打分常常相近（NSA §6.2 的可视化）。稀疏 attention 让每个 query 只逐个读挑出来的一部分 key：挑哪些由一个便宜的打分决定，挑出来的照常做 softmax attention。

「可训练」的意思是从训练时就这样读：模型在训练里适应稀疏的读法，而不是先训好 full attention、推理时再剪。三种做法的区别在挑的粒度和打分的办法：NSA、MoBA 按块挑，DSA 按 token 挑。

<mark>可训练稀疏 attention 省的是计算和每一步从显存读的 KV，不省 KV cache 的存储；挑之前要先打分，打分器本身也要看全部前缀。</mark>

## 图示

<Compare
  label="16 个 token 的因果 attention：NSA、MoBA、DSA 各让每个 query 逐个读哪些 key，为了挑要先打多少分，KV 存多少"
  legend={[
    { tone: 'accent', label: '选中的块或 token' },
    { tone: 'ok', label: '滑动窗口（NSA）' },
    { tone: 'latent', label: '只经过压缩分支的摘要（NSA）' },
    { tone: 'muted', label: '不读' },
  ]}
  legendNote="每个面板的格子：行是 query，列是 key，虚线格是看不见的未来；最上面一行是每个 key 自己的打分，颜色越浓越高"
  corner="方法"
  columns={[
    { label: '选择粒度', key: true },
    { label: '打分器' },
    { label: '训练方式' },
    { label: 'KV cache', hl: 'kv' },
  ]}
  rows={[
    { name: 'NSA', cells: ['块，另有窗口和压缩', '压缩分支的打分', '从头预训练', '全部保留'] },
    { name: 'MoBA', cells: ['块', '块内 key 的均值', '从头或继续训练', '全部保留'] },
    { name: 'DSA', cells: ['token', 'lightning indexer', '继续训练', '全部保留'] },
  ]}
  mobile="stack"
>
  <ComparePanel name="NSA" note="压缩、选块、滑动窗口">
    <SparseMaskPanel kind="nsa" />
  </ComparePanel>
  <ComparePanel name="MoBA" note="按块均值选 2 块">
    <SparseMaskPanel kind="moba" />
  </ComparePanel>
  <ComparePanel name="DSA" note="indexer 选 4 个 token">
    <SparseMaskPanel kind="dsa" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到格子或下面的读数上（手机上点一下），同一种东西和「手撕」里算它的一行一起高亮；「KV 存 16 个 token」那一行还连着维度表的最后一列。

示意：打分是随手取的，每个 key 自己的打分（最上面一行，key 0 是开头的 token，key 9 是一个孤立的高分 token）加上一点「越近越相关」；块长 4、选 2 块（含当前块）、窗口 4、选 4 个 token，都按 16 个 token 取得很小（论文里 NSA 的选择块长 64、窗口 512，DSA 选 2048 个 token）。NSA 和 MoBA 在玩具里用同一个块打分（块内打分的平均），压缩块和选择块一样长、不重叠。NSA 的压缩分支对每个完整的块都算一个摘要，图里每个格子按读得最细的那个分支上色，只经过摘要的格子才是紫色。完整的因果 attention 是 136 对。

  </Fragment>
</Compare>

## 推导

**NSA：三个分支加门。** 第 $t$ 个 query 的输出是三个分支的加权和（2502.11089 式 5）：

$$
o_t = \sum_{c \in \mathcal{C}} g_t^c \operatorname{Attn}(q_t, \tilde K_t^c, \tilde V_t^c)
$$

$\mathcal{C} = \{\text{cmp}, \text{slc}, \text{win}\}$ 是压缩、选择、滑动窗口三个分支。每个分支有自己的 K、V，论文的说法是防止各分支之间走捷径；门 $g_t^c \in [0, 1]$ 由输入特征经过 MLP 和 sigmoid 算出，三个门各自独立，不是一个 softmax。

- 压缩：把长 $l$、步长 $d$ 的块（$d < l$，相邻的块有重叠）用一个带块内位置编码的 MLP 压成一个 key，value 也一样。
- 选择：$q_t$ 和压缩 key 做 softmax，得到每个压缩块的打分，按位置换算成每个长 $l'$ 的选择块的打分，选打分最高的 $n$ 块逐个读。GQA 里同一组的 query head 把打分加起来、共享选中的块，解码时一组只读一份。
- 滑动窗口：读最近的 $w$ 个 token。论文的解释是局部的模式学得快，单独给一个分支，压缩和选择两个分支就不会被局部模式带偏。

**MoBA：把块当成 expert。** 序列切成长 $B$ 的块，第 $i$ 块的打分是 query 和块内 key 的平均做内积（2502.13189 式 6）：

$$
s_i = \big\langle q, \operatorname{mean}(K_{I_i}) \big\rangle
$$

选打分最高的 $k$ 块，选中的块里的 key 一起做一次 softmax attention（门只取 0 或 1，不加权）。两条规则保证因果：未来的块打分设成 $-\infty$、不选；query 所在的当前块总是选中（门直接设成 1），块内用因果 mask。当前块算在 $k$ 里：论文取 $k = 3$ 时，每个 query 最多读 2 个历史块和当前块；论文把当前块比作 MoE 里的共享 expert。MoBA 没有新参数，所以每一层都可以在 MoBA 和 full attention 之间切换：1.5B 参数、30B token、32K 上下文的模型先用 MoBA 训 90% 的 token、最后 10% 换成 full attention，loss 和一直用 full attention 的几乎一样；`Llama-3.1-8B` 扩到 1M 上下文的那组实验保留最后 3 层 full attention。论文推测 SFT 时 MoBA 有时不好，是因为 prompt 不算 loss、梯度稀疏。

**DSA：先打分，再按 token 挑。** lightning indexer 给第 $t$ 个 query 和前面的第 $s$ 个 token 打分（2512.02556 式 1）：

$$
I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j} \operatorname{ReLU}\big(q^I_{t,j} \cdot k^I_s\big)
$$

$H^I$ 是 indexer 的头数（论文只说是少量的头），$q^I_{t,j}$、$w^I_{t,j}$ 由第 $t$ 个 token 算出，$k^I_s$ 由第 $s$ 个 token 算出、所有 indexer 头共用；用 ReLU 是为了吞吐，indexer 可以用 FP8 实现。每个 query 取打分最高的 $k = 2048$ 个 token，主 attention 只读这些 token 的 KV。DeepSeek-V3.2 把 DSA 建在 MLA 的 MQA 模式上：每个 latent 向量（MLA 存的 KV）被一个 token 的所有 query head 共用，一组选中的 token 就服务所有的头（MLA 见「MHA / MQA / GQA / MLA」那一页）。

DSA 从上下文已扩到 128K 的 DeepSeek-V3.1-Terminus 继续训练，分两个阶段：

- 预热：保持稠密 attention，冻住 indexer 以外的所有参数。把主 attention 在所有头上的打分加起来、沿序列做 L1 归一化，得到目标分布 $p_{t,:}$，用 $D_{\mathrm{KL}}(p_{t,:} \,\|\, \operatorname{softmax}(I_{t,:}))$ 训练 indexer。学习率 $10^{-3}$，1000 步，每步 16 条 128K 的序列，共 2.1B token。
- 稀疏训练：换上 top-k 选择，所有参数一起训练。indexer 的 KL 只算在选中的 token 上；indexer 的输入从计算图上断开，indexer 只从 KL 损失学，主模型只从语言模型损失学。学习率 $7.3 \times 10^{-6}$，15000 步，每步 480 条 128K 的序列，共 943.7B token。

论文说 DSA 把主模型核心 attention 的复杂度从 $O(L^2)$ 降到 $O(Lk)$（$L$ 是序列长度）；indexer 仍是 $O(L^2)$，但计算比 V3.1-Terminus 的 MLA 少得多。和 V3.1-Terminus 比，论文说在短上下文和长上下文的任务上都没有观察到明显的性能下降（V3.2-Exp 的评测）。

<Callout type="warn">
本页的三种方法都把全部 KV 留在显存里：选中的块或 token 每一步都在变，以后的 query 随时可能选到现在没选的。这三种方法省的是计算和每一步的读取，不是 KV cache 的存储；`NOSA`（2510.13602）这类方法要在训练时就约束相邻两步选中的 token 大部分相同，才能把 KV 放到 CPU 内存里。
</Callout>

## 手撕

下面用 PyTorch 写块级 top-k（MoBA 的做法）和 token 级 top-k（DSA 的做法）两种选择，都返回 bool mask，再按 mask 做 softmax attention；完整的因果 attention 用「SDPA 与 causal mask」那一页的 `sdpa` 对照。测试检查：$k$ 不小于块数时等于完整的因果 attention；块级的 mask 不看未来，未来的块也不占名额；当前块总在、算在 $k$ 里；token 级每个 query 恰好选 $\min(k, i + 1)$ 个；没读的 key、value 改了不影响输出；改未来的 token 不影响过去的输出；和本页图里 MoBA、DSA 两个面板用同一组玩具打分，选出同样的格子。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="architectures/sparse_attention.py" region="main" />
````

写法上的几点（Global Constraints 之外的）：
- `title`、`summary`、`stats` 的 `label` 和 `value` 是纯文字（D49）：summary 里不写公式；stats 的 label 写「1 − 3 × 512 / 8192」这样的纯文字算式。
- NSA 的 11.6 倍在 stats、`sparse-attn-nsa`、`sparse-attn-savings` 里都带「按读取量估计」：它是表 4 的「Expected Speedup」，不是实测的延迟；实测的只有 kernel 的 9.0 倍、6.0 倍（8 卡 A100、对 Triton 写的 FlashAttention-2）。
- NSA 的预训练 token 数不写：§4.1 写 270B，引言写 260B。
- MoBA 的稀疏度只写 81.25%（8K、块长 512、选 3 块的算式）：同一段后面又写了「up to 75%」。当前块写「门直接设成 1」，不写「打分设成 $+\infty$」（那是本页代码的写法，`sparse-attn-impl` 交代了）。
- DSA 的 indexer 头数不写具体的数：2512.02556 只说「少量的头」；64 个头出自 `MISA`（2605.07363），只在 `sparse-attn-savings` 里、照 `MISA` 的说法写。DSA 和 V3.1-Terminus 持平是 V3.2-Exp 的评测，照原文写「没有观察到明显的性能下降」。
- `HISA` 写 v5 的说法（近似 DSA 的选择，IoU 92.58% 到 94.94%）：v1、v3 说「精确」「IoU 超过 99%」，v5 撤回了。`NOSA` 写 v3 的数（5.04 倍，并写明它来自同样显存放下 16 倍的 batch）：v1 摘要是 1B 模型、2.3 倍。
- 2026 年 6 月以后的六篇（2606.13392、2606.19348、2608.01662、2608.30320、2611.03768、2611.21917）只在三道题以「**追问」开头的段落里；`MSA` 的 14.2 倍、7.6 倍照摘要写「没有写这两个数是在多长的上下文上测的」，不写模型名（摘要正文里没有）。
- 方法名：NSA、DSA 已登记；MoBA 大小写混写，和 DeltaNet 一样直接写（标题、面板名里也是）；`H2O`、`NOSA`、`HISA`、`MISA`、`MSA`、`CSA`、`HCA`、`QSA`、`GLM-5`、`RULER`、`InfLLM-V2`、`NOSA-8B`、`MiniCPM4.1-8B`、`Qwen3.8-Flash-Next`、`Llama-3.1-8B` 放进反引号。
- 记号：上下文长度是 $L$；NSA 的压缩块长、步长、选择块长、块数、窗口是 $l$、$d$、$l'$、$n$、$w$；MoBA 的块长是 $B$；选中的块或 token 数是 $k$；head 的维度写 $d_h$（不和 NSA 的步长 $d$ 混）；DSA 的 indexer 量都带上标 $I$。

- [ ] **Step 9: 词表**

`src/data/glossary.ts`，在词表最后一条（7b 加的 `SWA`）后面：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'NSA',
      full: 'Native Sparse Attention',
      zh: '原生稀疏注意力',
      desc: '可以从预训练开始就用的稀疏注意力：压缩、选块、滑动窗口三个分支各有自己的 K、V，用门加权相加；同一个 GQA 组的 head 共享选中的块。',
      topic: 'sparse-attention',
    },
    {
      term: 'DSA',
      full: 'DeepSeek Sparse Attention',
      zh: 'DeepSeek 稀疏注意力',
      desc: 'DeepSeek-V3.2 的稀疏注意力：一个轻量的 lightning indexer 给每个历史 token 打分，每个 query 只读打分最高的 2048 个 token；建在 MLA 上，从稠密模型继续训练得到。',
      topic: 'sparse-attention',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

- [ ] **Step 10: attention-variants（已审）和 hybrid-architectures 的 `related`**

只加 `related`，不加正文里的指向（Design decision 12）；attention-variants 的 `reviewed: true`、`updated: 2026-12-15` 不动。

`src/content/topics/transformer/attention-variants.mdx`：

原文：

```mdx
related: [rope, attention-basics, qk-norm, params-flops]
```

改成：

```mdx
related: [rope, attention-basics, qk-norm, params-flops, sparse-attention]
```

`src/content/topics/architectures/hybrid-architectures.mdx`：

原文：

```mdx
related: [linear-attention, mamba-ssm, deltanet-family, gated-attention]
```

改成：

```mdx
related: [linear-attention, mamba-ssm, deltanet-family, gated-attention, sparse-attention]
```

hybrid-architectures 的 spec 断言「相关知识点」的个数，并逐个打开对方页面，查对方的 `related` 有它、对方的正文有它的标题（本页 `sparse-attn-savings` 最后一条追问写了「混合架构：线性层与 attention 层怎么配比」那一页）。

`tests/e2e/hybrid-architectures.spec.ts`：

原文：

```ts
  const others = ['architectures/linear-attention', 'architectures/mamba-ssm', 'architectures/deltanet-family', 'transformer/gated-attention'];
```

改成：

```ts
  const others = ['architectures/linear-attention', 'architectures/mamba-ssm', 'architectures/deltanet-family', 'transformer/gated-attention', 'architectures/sparse-attention'];
```

那条测试的名字（「…the three linear pages and gated-attention point here」）不改：少动一处 7b 的文字。`tests/e2e/attention-variants` 相关的 spec（`module.spec.ts`、`glossary.spec.ts`、`figure.spec.ts`、`a11y.spec.ts`、`search.spec.ts`）都不断言 `related`，不用改。

- [ ] **Step 11: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/sparse-attention.spec.ts tests/e2e/hybrid-architectures.spec.ts tests/e2e/glossary.spec.ts tests/e2e/samples.spec.ts`
Expected：`59 page(s) built`；`144 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面（7b 加的 hybrid-architectures 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
sparse-attention 的 `block`（NSA、MoBA 两个面板里选中的块和 `sparse_attention.py` 里 `block_topk_mask` 选块的一行）、`win`（NSA 面板里滑动窗口的格子，只在图里）、`token`（DSA 面板里选中的 token 和 `token_topk_mask` 选 token 的一行）、`kv`（三个面板「KV 存 16 个 token」那一行、维度表的 KV cache 一列和 `sparse_attention` 里对全部 key 打分的一行）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」那一句，在 `coding/mlp_backprop.py` 前面（7b 加的 `architectures/deltanet_family.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`architectures/sparse_attention.py`（块级 top-k 和 token 级 top-k 两种选择的 bool mask，按 mask 做的 softmax attention，PyTorch；测试检查不看未来、当前块总在并算在 k 里、每个 query 恰好选 k 个，k 不小于块数时和 `attention_basics` 的 `sdpa` 一致）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 13: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  82 passed (82)`、`Tests  587 passed (587)`（本任务不加单元测试）；pytest `386 passed`；`59 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`751 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 76、对比 46、计算 42、开放 51、手撕 38，共 253 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/architectures solutions/architectures | grep -v "/moe"`
Expected：没有输出（7a 的三页不在本计划的检查范围里）。

Run: `grep -nwE "LBL|EP|SAE|GDN|HLA|dLLM|MDLM" src/content/topics/architectures/sparse-attention.mdx | grep -v "{ title:"`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/architectures/sparse-attention.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`sparse-attention.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 都在以「**追问」开头的段落里（人工看一遍 `sparse-attn-native`、`sparse-attn-nsa`、`sparse-attn-savings`）。

- [ ] **Step 14: 量表格和公式**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行（不要把脚本拷进仓库根目录）：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs architectures/sparse-attention/; done
```

Expected：1280 一行 `tables=[{"cw":760,"nat":510,"slack":250}]`（至少要 30），`displays=3 cut=0 minDisplaySlack=518`；390 一行 `pageOverflow=0 scrollingDisplays=0`。演练时量到的每个公式的余量：推导里的三个（NSA 的输出、MoBA 的块打分、DSA 的 indexer）1280 上 534、595、518px，390 上 124、185、108px；答案里没有 display 公式。数字差几个像素没关系，余量是负的、表格余量不到 30 才要改。

- [ ] **Step 15: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/architectures/sparse-attention/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停或点一次：
- 1280 宽：三个面板并排、等宽，之间没有箭头。每个面板最上面一行 16 个灰色小方块，颜色浓淡不同，key 0、key 9 最浓；下面 16 × 16 的格子，右上的 120 格是虚线。NSA：对角线一带是绿色的窗口，左下是主色的块和紫色的块；MoBA：整块整块的主色，其余是灰底的格子；DSA：主色的格子零零散散，第 9 列从第 9 行起一直是主色。读数三行，不折行：`逐个读 94 对` / `88` / `58`，`打分 28 个块摘要` / `打分 24 个块` / `indexer 打分 136 对`，`KV 存 16 个 token`。维度表「选择粒度」一列有底色。
- 鼠标移到 MoBA 的一个主色格子上：NSA、MoBA 的块和「手撕」里 `top = s.topk(min(k, nb), dim=1).indices` 一行一起高亮，其余变淡；移到 NSA 的绿色格子上：只有窗口；移到 DSA 的主色格子上：DSA 的 token 和 `token_topk_mask` 的 topk 一行；移到「KV 存 16 个 token」上：三行读数、维度表的 KV cache 一列和 `scores = …` 一行。
- `sparse-attn-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。推导一节的三个公式没有被截断。正文里 NSA、DSA 有词表的弹出说明，弹出框里没有「详解」链接。
- 390 宽：三个面板上下排，每个格子图不超过 220px 宽、居中，读数不折行；维度表在自己的框里横向滚动；展开所有答案，页面没有横向滚动；代码块在自己的框里横向滚动。
- 暗色主题：主色、绿色、紫色的格子和读数里的数字都看得清，虚线格看得出来但不抢眼。
- 模块页 `/architectures/` 有八张卡片，本页排第八，写「5 道面试题 · 含手撕」；`/transformer/attention-variants/` 和 `/architectures/hybrid-architectures/` 的「相关知识点」有本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 16: 提交**

```bash
git add solutions/architectures/sparse_attention.py solutions/architectures/test_sparse_attention.py tests/e2e/sparse-attention.spec.ts src/content/topics/architectures/sparse-attention.mdx src/data/glossary.ts src/content/topics/transformer/attention-variants.mdx src/content/topics/architectures/hybrid-architectures.mdx tests/e2e/hybrid-architectures.spec.ts README.md
git commit -m "feat: sparse-attention topic, the eighth page of the architectures module, with block-level and token-level top-k selection and masked attention in PyTorch, tests and E2E; register NSA and DSA; link it from attention-variants and hybrid-architectures"
```

---

### Task 3: diffusion-lm 的图（`RemaskStepper`）

**推荐模型：** standard（采样规则照 LLaDA 的低置信度重遮；置信度是一张固定的表）

**Files:**
- Create: `src/lib/remask.ts`、`src/components/viz/RemaskStepper.tsx`、`tests/unit/remask.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `dlx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Board`（`width`、`height`、`label`）、`Stepper`（`label`、`steps: StepDef[]`、`children(step)`）；页面用 `client:visible` 放进「图示」（Task 4）。
- Produces：
  - `src/lib/remask.ts`：`DLM_PROMPT = '周末做什么？'`、`DLM_ANSWER`（8 个 token：我 们 明 天 去 公 园 。）、`DLM_L = 8`、`DLM_STEPS = 4`（去噪的轮数）、`DLM_BLOCK = 4`、`DLM_CONF`（4 × 8，`DLM_CONF[r][p]` 是回答里已经揭开 2r 个 token 时位置 p 的置信度）、`DLM_WRONG = { r: 0, p: 2, token: '今' }`、`predOf(r, p)`、`commitCount(k, steps, len)`（第 k 轮揭开 ⌊len·k/steps⌋ − ⌊len·(k−1)/steps⌋ 个）、`DlmMode = 'full' | 'block'`、`Round`（`visible`、`pred`、`keep`、`after`）、`runSampler(mode)`、`DlmCell = 'mask' | 'pred' | 'top' | 'wrong' | 'new' | 'done' | 'none'`、`Row`、`Frame`（`rows`、`done`、`calls`、`width`、`block`）、`DLM_STEP_COUNT = 5`、`frameAt(step)`；几何 `DL`、`dlX`、`dlY`、`DL_GRID`。
  - `src/components/viz/RemaskStepper.tsx`：`DLM_STEP_DEFS`（5 步的标题和说明）、`RemaskFigure({ step })`（单元测试用）、默认导出 `RemaskStepper()`（`Stepper` 包一层）。每个格子是 `g.dlx__cell.dlx__cell--<kind>`（带 `data-p`），里面一个 `rect`，有字时一个 `text`，预测的格子下面多一个 `text.dlx__conf`（置信度）。预测的那一行是 `g.dlx__state.dlx__state--pred`（`data-hl="pred"`）；每一行这一轮揭开的格子包在 `g.dlx__new`（`data-hl="keep"`）里；第 5 步的两个块括号是 `g.dlx__blocks`（`data-hl="block"`），没有位置编号 `g.dlx__idx`。读数 `p.dlx__row`：`b[data-v="done"]`（「k / 8」，`data-hl="keep"`）、`b[data-v="calls"]` 和 `b[data-v="width"]`（前向几次、每次算几个回答位置，前向过才有 `data-hl="pred"`），第 5 步多一行 `data-hl="block"`。
  - 联动 key：`pred`、`keep`、`block`，Task 4 的 `diffusion_lm.py` 三个都用。
  - 两种模式每一轮揭开的位置：整段一起去噪是 `[0, 7]`、`[1, 6]`、`[3, 5]`、`[2, 4]`；block 模式是 `[0, 1]`、`[2, 3]`、`[5, 7]`、`[4, 6]`，模型看得见的回答位置是 4、4、8、8。Task 4 的 pytest 用同一张置信度表（`CONF`）锁定这两组。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/remask.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { DLM_STEP_DEFS, RemaskFigure } from '../../src/components/viz/RemaskStepper';
import { commitCount, DL, DL_GRID, DLM_ANSWER, DLM_CONF, DLM_L, DLM_STEP_COUNT, DLM_WRONG, dlX, dlY, frameAt, predOf, runSampler } from '../../src/lib/remask';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const texts = (html: string, cls: string) => [...html.matchAll(new RegExp(`<g class="${cls}" data-p="(\\d)"><rect[^>]*></rect><text[^>]*>([^<]*)</text>`, 'g'))].map((m) => `${m[1]}${m[2]}`);

describe('remask data', () => {
  it('each round commits ⌊L·k/N⌋ − ⌊L·(k−1)/N⌋ tokens, which add up to L', () => {
    expect([1, 2, 3, 4].map((k) => commitCount(k, 4, 8))).toEqual([2, 2, 2, 2]);
    // 8 个位置分 3 轮：不能整除时前面少、后面多
    expect([1, 2, 3].map((k) => commitCount(k, 3, 8))).toEqual([2, 3, 3]);
    expect([1, 2].map((k) => commitCount(k, 2, 4))).toEqual([2, 2]);
  });
  it('full mode: every round predicts all masked positions and keeps the 2 most confident, not left to right', () => {
    const rounds = runSampler('full');
    expect(rounds.map((r) => r.keep)).toEqual([
      [0, 7],
      [1, 6],
      [3, 5],
      [2, 4],
    ]);
    expect(rounds.map((r) => r.pred.length)).toEqual([8, 6, 4, 2]);
    expect(rounds.map((r) => r.visible)).toEqual([8, 8, 8, 8]);
    expect(rounds[3].after).toEqual(DLM_ANSWER);
  });
  it('a committed token never changes and is never predicted again', () => {
    for (const mode of ['full', 'block'] as const) {
      const rounds = runSampler(mode);
      const seen = new Set<number>();
      for (const r of rounds) {
        for (const q of r.pred) expect(seen.has(q.p)).toBe(false);
        for (const p of r.keep) seen.add(p);
        for (const p of seen) expect(r.after[p]).toBe(DLM_ANSWER[p]);
      }
      expect(seen.size).toBe(DLM_L);
    }
  });
  it('the wrong first guess has low confidence, is remasked and later predicted correctly', () => {
    expect(predOf(DLM_WRONG.r, DLM_WRONG.p)).toBe('今');
    expect(predOf(1, DLM_WRONG.p)).toBe('明');
    const first = runSampler('full')[0];
    expect(first.pred.find((q) => q.p === DLM_WRONG.p)).toEqual({ p: 2, token: '今', conf: 0.35 });
    expect(first.keep).not.toContain(DLM_WRONG.p);
    expect(first.after[DLM_WRONG.p]).toBeNull();
    // 每一轮要比较的置信度互不相同：选谁不靠排序的先后
    for (const r of [...runSampler('full'), ...runSampler('block')]) expect(new Set(r.pred.map((q) => q.conf)).size).toBe(r.pred.length);
  });
  it('block mode: block 1 is finished before block 2 starts, and the model sees only up to the current block', () => {
    const rounds = runSampler('block');
    expect(rounds.map((r) => r.keep)).toEqual([
      [0, 1],
      [2, 3],
      [5, 7],
      [4, 6],
    ]);
    expect(rounds.map((r) => r.visible)).toEqual([4, 4, 8, 8]);
    expect(rounds[0].after.slice(4)).toEqual([undefined, undefined, undefined, undefined]);
    expect(rounds[1].after.slice(0, 4)).toEqual(DLM_ANSWER.slice(0, 4));
    for (const r of rounds.slice(2)) expect(r.pred.every((q) => q.p >= 4)).toBe(true);
  });
  it('the five frames: rows, revealed count, forward passes and positions per pass', () => {
    const frames = [0, 1, 2, 3, 4].map(frameAt);
    expect(frames.map((f) => f.rows.map((r) => r.label))).toEqual([
      ['开始'],
      ['开始', '第 1 轮预测'],
      ['开始', '第 1 轮预测', '第 1 轮后'],
      ['第 1 轮后', '第 2 轮后', '第 3 轮后', '第 4 轮后'],
      ['第 1 轮后', '第 2 轮后', '第 3 轮后', '第 4 轮后'],
    ]);
    expect(frames.map((f) => f.done)).toEqual([0, 0, 2, 8, 8]);
    expect(frames.map((f) => f.calls)).toEqual([0, 1, 1, 4, 4]);
    expect(frames.map((f) => f.width)).toEqual([8, 8, 8, 8, 4]);
    expect(frames.map((f) => f.block)).toEqual([false, false, false, false, true]);
    expect(frames[1].rows[1].cells.map((c) => c.kind)).toEqual(['top', 'pred', 'wrong', 'pred', 'pred', 'pred', 'pred', 'top']);
    expect(frames[4].rows[0].cells.map((c) => c.kind)).toEqual(['new', 'new', 'mask', 'mask', 'none', 'none', 'none', 'none']);
    expect(() => frameAt(DLM_STEP_COUNT)).toThrow();
  });
  it('the geometry fits: 8 cells inside the board, 4 rows above the bottom', () => {
    expect(DL_GRID).toBe(8 * DL.CW + 7 * DL.G);
    expect(dlX(DLM_L - 1) + DL.CW).toBeLessThanOrEqual(DL.W - 4);
    // 第 1 轮预测那一行下面还有置信度的小字
    expect(dlY(3) + DL.CH).toBeLessThanOrEqual(DL.H - 2);
    expect(dlY(1) + DL.CH + 9).toBeLessThan(dlY(2));
  });
});

describe('RemaskFigure', () => {
  it('step 1: eight [M] cells under the prompt and the position numbers', () => {
    const html = renderToStaticMarkup(<RemaskFigure step={0} />);
    expect(count(html, /class="dlx__cell dlx__cell--mask"/g)).toBe(DLM_L);
    expect(html).toContain('提示：周末做什么？');
    expect([...html.matchAll(/<g class="dlx__idx">(.*?)<\/g>/g)][0][1].match(/>(\d)</g)).toHaveLength(DLM_L);
    expect(html).toContain('<b data-v="done">0 / 8</b>');
    expect(html).toContain('<b data-v="calls">0</b>');
    expect(html).not.toContain('data-hl="pred"');
    expect(html).not.toContain('data-hl="block"');
    expect(html).not.toContain('<!-- -->');
  });
  it('step 2: one prediction row with a confidence under every cell, the wrong guess marked', () => {
    const html = renderToStaticMarkup(<RemaskFigure step={1} />);
    expect(count(html, /<g class="dlx__state dlx__state--pred" data-hl="pred">/g)).toBe(1);
    expect([...html.matchAll(/<text class="dlx__conf"[^>]*>([^<]+)<\/text>/g)].map((m) => m[1])).toEqual(DLM_CONF[0].map((c) => c.toFixed(2)));
    expect(texts(html, 'dlx__cell dlx__cell--pred dlx__cell--wrong')).toEqual(['2今']);
    expect(texts(html, 'dlx__cell dlx__cell--pred dlx__cell--top')).toEqual(['0我', '7。']);
    expect(html).toMatch(/<p class="dlx__row" data-hl="pred">前向 <b data-v="calls">1<\/b> 次，每次算 <b data-v="width">8<\/b> 个回答位置<\/p>/);
    expect(html).not.toContain('<!-- -->');
  });
  it('steps 3–4: the kept tokens are grouped under keep, the rest go back to [M]', () => {
    const s3 = renderToStaticMarkup(<RemaskFigure step={2} />);
    expect(count(s3, /<g class="dlx__new" data-hl="keep">/g)).toBe(1);
    expect(texts(s3, 'dlx__cell dlx__cell--new')).toEqual(['0我', '7。']);
    expect(count(s3, /class="dlx__cell dlx__cell--mask"/g)).toBe(DLM_L + 6);
    expect(s3).toContain('<b data-v="done">2 / 8</b>');
    const s4 = renderToStaticMarkup(<RemaskFigure step={3} />);
    expect(count(s4, /<g class="dlx__new" data-hl="keep">/g)).toBe(4);
    expect(texts(s4, 'dlx__cell dlx__cell--new')).toEqual(['0我', '7。', '1们', '6园', '3天', '5公', '2明', '4去']);
    expect(count(s4, /class="dlx__conf"/g)).toBe(0);
    expect(s4).toContain('<b data-v="done">8 / 8</b>');
    expect(s4).toContain('<b data-v="calls">4</b>');
    for (const h of [s3, s4]) expect(h).not.toContain('<!-- -->');
  });
  it('step 5: two block brackets, empty cells for the block not yet generated and 4 positions per pass', () => {
    const html = renderToStaticMarkup(<RemaskFigure step={4} />);
    expect(count(html, /data-hl="block"/g)).toBe(2);
    expect([...html.matchAll(/<g class="dlx__blk"><path[^>]*><\/path><text[^>]*>([^<]+)<\/text>/g)].map((m) => m[1])).toEqual(['块 1（KV 缓存）', '块 2']);
    expect(html).not.toContain('class="dlx__idx"');
    // 第 1、2 轮块 2 还没生成：各 4 个空格子
    expect(count(html, /class="dlx__cell dlx__cell--none"/g)).toBe(8);
    expect(texts(html, 'dlx__cell dlx__cell--new')).toEqual(['0我', '1们', '2明', '3天', '5公', '7。', '4去', '6园']);
    expect(html).toContain('<b data-v="width">4</b>');
    expect(html).not.toContain('<!-- -->');
  });
  it('five steps; captions cite only papers from before June 2026, and the figure says it is a sketch', () => {
    expect(DLM_STEP_DEFS).toHaveLength(DLM_STEP_COUNT);
    const text = DLM_STEP_DEFS.map((s) => `${s.title} ${s.caption ?? ''}`).join(' ');
    for (const id of ['2406.07524', '2502.09992', '2503.09573']) expect(text).toContain(id);
    expect(text).not.toMatch(/\b26(0[6-9]|1[0-2])\.\d{5}\b/);
    expect(renderToStaticMarkup(<RemaskFigure step={0} />)).toMatch(/<p class="dlx__note">示意：/);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/remask.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/RemaskStepper'`。

- [ ] **Step 3: 数据和几何**

新建 `src/lib/remask.ts`：

```ts
/**
 * diffusion-lm「图示」：masked diffusion LM 用低置信度重遮（low-confidence remasking）生成一段 8 个 token 的回答。
 * 每一轮模型对所有被遮住的位置同时给出预测和置信度（预测 token 的概率），按计划揭开 ⌊L·k/N⌋ − ⌊L·(k−1)/N⌋ 个置信度最高的，
 * 其余重新遮住；揭开的 token 以后不再改。block 模式把回答切成长 4 的块，块和块之间从左到右，块内同样去噪。
 * 置信度是一张固定的表（示意）：模型按「回答里已经揭开了几个 token」查表，DLM_CONF[r][p] 是揭开 2r 个时位置 p 的置信度，
 * 已经揭开的位置的值不会被用到（填 0.99，揭开的位置要是没排除掉就会被重新选中）。第 0 轮位置 2 猜成「今」，置信度很低，不会被揭开。
 * 和 solutions/architectures/diffusion_lm.py 的 remask_sample 配同一个玩具模型时，每一轮揭开的位置一样（test_diffusion_lm.py）。
 */

export const DLM_PROMPT = '周末做什么？';
export const DLM_ANSWER: readonly string[] = ['我', '们', '明', '天', '去', '公', '园', '。'];
/** 回答长度、去噪的轮数、block 模式的块长 */
export const DLM_L = 8;
export const DLM_STEPS = 4;
export const DLM_BLOCK = 4;
/** 揭开 2r 个 token 时每个位置的置信度（r = 0, 1, 2, 3） */
export const DLM_CONF: readonly (readonly number[])[] = [
  [0.62, 0.41, 0.35, 0.3, 0.38, 0.33, 0.45, 0.9],
  [0.99, 0.85, 0.4, 0.55, 0.48, 0.52, 0.7, 0.99],
  [0.99, 0.99, 0.58, 0.8, 0.62, 0.88, 0.75, 0.95],
  [0.99, 0.99, 0.75, 0.99, 0.93, 0.99, 0.9, 0.99],
];
/** 唯一的错误预测：什么都还没揭开时，位置 2 猜成「今」 */
export const DLM_WRONG = { r: 0, p: 2, token: '今' } as const;

export function predOf(r: number, p: number): string {
  return r === DLM_WRONG.r && p === DLM_WRONG.p ? DLM_WRONG.token : DLM_ANSWER[p];
}

/** 第 k 轮（从 1 起，共 steps 轮）揭开几个：⌊len·k/steps⌋ − ⌊len·(k−1)/steps⌋ */
export function commitCount(k: number, steps: number, len: number): number {
  return Math.floor((len * k) / steps) - Math.floor((len * (k - 1)) / steps);
}

export type DlmMode = 'full' | 'block';

export interface Round {
  /** 这一轮模型看得见的回答位置数（block 模式只看到当前块为止） */
  visible: number;
  /** 这一轮预测的位置（当前块里还遮着的），和预测、置信度 */
  pred: { p: number; token: string; conf: number }[];
  /** 这一轮揭开的位置，从小到大 */
  keep: number[];
  /** 这一轮以后回答的样子：null 是 [MASK]，undefined 是 block 模式里还没生成的块 */
  after: (string | null | undefined)[];
}

/** 跑一遍采样器：full 是整段一起去噪 DLM_STEPS 轮，block 是每块 DLM_STEPS / 块数 轮 */
export function runSampler(mode: DlmMode): Round[] {
  const block = mode === 'full' ? DLM_L : DLM_BLOCK;
  const nBlocks = DLM_L / block;
  const perBlock = DLM_STEPS / nBlocks;
  const x: (string | null)[] = Array(DLM_L).fill(null);
  const rounds: Round[] = [];
  for (let b = 0; b < nBlocks; b++) {
    const s = b * block;
    const e = s + block;
    for (let k = 1; k <= perBlock; k++) {
      const r = Math.floor(x.filter((t) => t !== null).length / 2);
      const masked = Array.from({ length: e - s }, (_, i) => s + i).filter((p) => x[p] === null);
      const pred = masked.map((p) => ({ p, token: predOf(r, p), conf: DLM_CONF[r][p] }));
      const n = commitCount(k, perBlock, block);
      const keep = [...pred].sort((a, c) => c.conf - a.conf).slice(0, n).map((q) => q.p).sort((a, c) => a - c);
      for (const p of keep) x[p] = predOf(r, p);
      rounds.push({ visible: e, pred, keep, after: x.map((t, p) => (p < e ? t : undefined)) });
    }
  }
  return rounds;
}

/** 一个格子怎么画：mask 遮着、pred 预测（top 是这一轮会留下的、wrong 是猜错的）、new 这一轮揭开、done 以前揭开、none 还没生成 */
export type DlmCell = 'mask' | 'pred' | 'top' | 'wrong' | 'new' | 'done' | 'none';

export interface Row {
  label: string;
  cells: { p: number; kind: DlmCell; text: string; conf?: number }[];
}

export interface Frame {
  rows: Row[];
  /** 已揭开几个、模型前向几次、每次算几个回答位置；block 是否画块 */
  done: number;
  calls: number;
  width: number;
  block: boolean;
}

export const DLM_STEP_COUNT = 5;

const maskRow = (label: string): Row => ({ label, cells: DLM_ANSWER.map((_, p) => ({ p, kind: 'mask', text: '[M]' })) });

function afterRow(label: string, rd: Round): Row {
  return {
    label,
    cells: rd.after.map((t, p) => {
      if (t === undefined) return { p, kind: 'none', text: '' };
      if (t === null) return { p, kind: 'mask', text: '[M]' };
      return { p, kind: rd.keep.includes(p) ? 'new' : 'done', text: t };
    }),
  };
}

/** 第 step 步（从 0 起）画哪几行、读数是多少 */
export function frameAt(step: number): Frame {
  if (!(Number.isInteger(step) && step >= 0 && step < DLM_STEP_COUNT)) throw new Error(`step ${step} out of range`);
  const full = runSampler('full');
  const first = full[0];
  const predRow: Row = {
    label: '第 1 轮预测',
    cells: first.pred.map((q) => ({
      p: q.p,
      kind: first.keep.includes(q.p) ? 'top' : q.token !== DLM_ANSWER[q.p] ? 'wrong' : 'pred',
      text: q.token,
      conf: q.conf,
    })),
  };
  const count = (rd: Round) => rd.after.filter((t) => t !== null && t !== undefined).length;
  if (step === 0) return { rows: [maskRow('开始')], done: 0, calls: 0, width: DLM_L, block: false };
  if (step === 1) return { rows: [maskRow('开始'), predRow], done: 0, calls: 1, width: DLM_L, block: false };
  if (step === 2) return { rows: [maskRow('开始'), predRow, afterRow('第 1 轮后', first)], done: count(first), calls: 1, width: DLM_L, block: false };
  if (step === 3) return { rows: full.map((rd, i) => afterRow(`第 ${i + 1} 轮后`, rd)), done: count(full[full.length - 1]), calls: full.length, width: DLM_L, block: false };
  const blk = runSampler('block');
  return { rows: blk.map((rd, i) => afterRow(`第 ${i + 1} 轮后`, rd)), done: count(blk[blk.length - 1]), calls: blk.length, width: DLM_BLOCK, block: true };
}

/** 几何（SVG 坐标）：最上面一行是提示，下面一行是位置编号（block 模式换成两个块的括号），再往下最多 4 行状态 */
export const DL = {
  W: 350,
  X0: 60,
  CW: 32,
  G: 4,
  PROMPT_Y: 11,
  IDX_Y: 27,
  Y0: 34,
  CH: 24,
  RG: 14,
  H: 182,
} as const;
export const dlX = (p: number): number => DL.X0 + p * (DL.CW + DL.G);
export const dlY = (row: number): number => DL.Y0 + row * (DL.CH + DL.RG);
/** 8 个格子的总宽 */
export const DL_GRID = dlX(DLM_L - 1) + DL.CW - DL.X0;
```

置信度表是计划作者挑的，改的时候要同时看三件事：每一轮要比较的几个置信度两两不同（没有并列）；第 1 轮位置 2 的「今」排在最后几名，揭不开；整段去噪揭开的顺序不是从左到右（第 1 轮就揭开结尾的「。」）。表里已经揭开的位置填 0.99：要是代码没把揭开的位置排除掉，它们会被重新选中，测试抓得住（Step 7 第 3 条）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/RemaskStepper.tsx`：

```tsx
import { DL, DLM_BLOCK, DLM_L, DLM_PROMPT, DLM_STEP_COUNT, dlX, dlY, frameAt, type DlmCell } from '../../lib/remask';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 5 步的标题和说明：机制照 2406.07524、2502.09992（低置信度重遮）、2503.09573（block diffusion） */
export const DLM_STEP_DEFS: StepDef[] = [
  {
    title: '① 回答的 8 个位置全是 [MASK]',
    caption: '生成前先放一段全是 [MASK] 的回答（图里写成 [M]，长 8 个 token），提示「周末做什么？」放在前面不动。回答长度和去噪轮数都是事先定好的超参数。LLaDA（2502.09992）的模型是不带因果 mask 的 Transformer，每个位置都看得到整段序列。',
  },
  {
    title: '② 第 1 轮：一次前向，同时预测所有被遮住的位置',
    caption: '每个 [MASK] 都得到一个预测（取概率最大的 token）和它的置信度（这个 token 的概率）。训练时随机遮住一部分 token、只在遮住的位置算交叉熵（2406.07524），学的正是这件事。结尾的「。」最有把握（0.90）；位置 2 猜成了「今」，把握很低（0.35）。',
  },
  {
    title: '③ 留下置信度最高的 2 个，其余重新遮住',
    caption: 'LLaDA 的低置信度重遮（low-confidence remasking）：这一轮按计划揭开 8 / 4 = 2 个，就留下置信度最高的「我」和「。」，其余 6 个位置的预测丢掉、重新变回 [MASK]，「今」也在其中。揭开的 token 以后不再改。',
  },
  {
    title: '④ 重复 4 轮，全部揭开',
    caption: '每一轮都对剩下的 [MASK] 重新预测，再留下最有把握的 2 个：第 2 轮有了「我」「。」作上下文，「们」「园」最有把握；位置 2 从第 2 轮起预测成了「明」，第 4 轮才揭开。4 轮一共 4 次前向，每次都要算全部 8 个位置：attention 是双向的，回答里每揭开一个 token，所有位置（连同提示）从第 2 层起的 K、V 都会跟着变，不能像自回归那样缓存。揭开的顺序也不是从左到右。',
  },
  {
    title: '⑤ block diffusion：块和块之间从左到右，块内去噪',
    caption: 'block diffusion（2503.09573）把回答切成块（这里块长 4），块和块之间用块级因果的 attention。块 1 去噪 2 轮、全部揭开以后固定下来，它的 KV 可以缓存；块 2 只看提示、块 1 和自己，同样去噪 2 轮。块长取 1 时每块只有一个 token，生成就是一次一个 token 的自回归。',
  },
];

if (DLM_STEP_DEFS.length !== DLM_STEP_COUNT) throw new Error('DLM_STEP_DEFS must match DLM_STEP_COUNT');

/** 揭开的新 token 联动 keep，预测的一整行联动 pred */
const CELL_CLASS: Record<DlmCell, string> = {
  mask: 'dlx__cell dlx__cell--mask',
  pred: 'dlx__cell dlx__cell--pred',
  top: 'dlx__cell dlx__cell--pred dlx__cell--top',
  wrong: 'dlx__cell dlx__cell--pred dlx__cell--wrong',
  new: 'dlx__cell dlx__cell--new',
  done: 'dlx__cell dlx__cell--done',
  none: 'dlx__cell dlx__cell--none',
};

const BLOCK_LABELS = ['块 1（KV 缓存）', '块 2'];

/** 第 step 步：上面是提示和位置编号（第 ⑤ 步换成两个块的括号），下面一行一行是回答的样子 */
export function RemaskFigure({ step }: { step: number }) {
  const f = frameAt(step);
  return (
    <div className="dlx" data-step={step}>
      <Board width={DL.W} height={DL.H} label={`masked diffusion 生成第 ${step + 1} 步：${DLM_STEP_DEFS[step].title}`}>
        <text className="dlx__prompt" x={DL.X0} y={DL.PROMPT_Y}>
          {`提示：${DLM_PROMPT}`}
        </text>
        {f.block ? (
          <g className="dlx__blocks" data-hl="block">
            {BLOCK_LABELS.map((label, b) => {
              const x0 = dlX(b * DLM_BLOCK);
              const x1 = dlX((b + 1) * DLM_BLOCK - 1) + DL.CW;
              return (
                <g key={b} className="dlx__blk">
                  <path d={`M${x0} ${DL.IDX_Y + 5} V${DL.IDX_Y + 2} H${x1} V${DL.IDX_Y + 5}`} />
                  <text x={(x0 + x1) / 2} y={DL.IDX_Y - 2} textAnchor="middle">
                    {label}
                  </text>
                </g>
              );
            })}
          </g>
        ) : (
          <g className="dlx__idx">
            {Array.from({ length: DLM_L }, (_, p) => (
              <text key={p} x={dlX(p) + DL.CW / 2} y={DL.IDX_Y} textAnchor="middle">
                {String(p)}
              </text>
            ))}
          </g>
        )}
        {f.rows.map((row, r) => {
          const isPred = row.cells.some((c) => c.conf !== undefined);
          const fresh = row.cells.filter((c) => c.kind === 'new');
          const rest = row.cells.filter((c) => c.kind !== 'new');
          const cell = (c: (typeof row.cells)[number]) => (
            <g key={c.p} className={CELL_CLASS[c.kind]} data-p={c.p}>
              <rect x={dlX(c.p)} y={dlY(r)} width={DL.CW} height={DL.CH} rx={3} />
              {c.text && (
                <text x={dlX(c.p) + DL.CW / 2} y={dlY(r) + DL.CH / 2} textAnchor="middle" dominantBaseline="central">
                  {c.text}
                </text>
              )}
              {c.conf !== undefined && (
                <text className="dlx__conf" x={dlX(c.p) + DL.CW / 2} y={dlY(r) + DL.CH + 9} textAnchor="middle">
                  {c.conf.toFixed(2)}
                </text>
              )}
            </g>
          );
          return (
            <g key={r} className={isPred ? 'dlx__state dlx__state--pred' : 'dlx__state'} data-hl={isPred ? 'pred' : undefined}>
              <text className="dlx__label" x={DL.X0 - 6} y={dlY(r) + DL.CH / 2} textAnchor="end" dominantBaseline="central">
                {row.label}
              </text>
              {rest.map(cell)}
              {fresh.length > 0 && (
                <g className="dlx__new" data-hl="keep">
                  {fresh.map(cell)}
                </g>
              )}
            </g>
          );
        })}
      </Board>
      <div className="dlx__read mono">
        <p className="dlx__row" data-hl="keep">
          {'已揭开 '}
          <b data-v="done">{`${f.done} / ${DLM_L}`}</b>
          {' 个 token'}
        </p>
        <p className="dlx__row" data-hl={f.calls > 0 ? 'pred' : undefined}>
          {'前向 '}
          <b data-v="calls">{String(f.calls)}</b>
          {' 次，每次算 '}
          <b data-v="width">{String(f.width)}</b>
          {' 个回答位置'}
        </p>
        {f.block && (
          <p className="dlx__row" data-hl="block">
            {'块 1 揭开以后固定，KV 缓存起来；块 2 每次只看提示、块 1 和块 2'}
          </p>
        )}
      </div>
      <p className="dlx__note">示意：置信度是一张固定的表，玩具模型按回答里已经揭开了几个 token 查表；每一轮揭开几个按 8 个位置、4 轮平均分。</p>
    </div>
  );
}

/** diffusion-lm 页「图示」的分步动画：全 [MASK] → 同时预测 → 留下最有把握的、其余重遮 → 4 轮揭开 → block diffusion */
export default function RemaskStepper() {
  return (
    <Stepper label="masked diffusion 语言模型怎样生成：8 个 [MASK] 的回答，每一轮同时预测、留下置信度最高的 2 个、其余重新遮住，4 轮全部揭开；最后换成块长 4 的 block diffusion" steps={DLM_STEP_DEFS}>
      {(step) => <RemaskFigure step={step} />}
    </Stepper>
  );
}
```

说明里引的论文都在 2606 以前：2406.07524（masked diffusion 的训练目标）、2502.09992（LLaDA 的低置信度重遮，揭开的 token 不再改）、2503.09573（block diffusion，块级因果的 attention、KV 缓存、块长 1 时就是自回归）。`[MASK]` 和 `[M]` 只出现在图里，不进页面正文的缩写检查。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/remask.test.tsx`
Expected：`Tests  12 passed (12)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- RemaskStepper（diffusion-lm 的「图示」：全 [MASK]、同时预测、低置信度重遮、4 轮揭开、block diffusion） ---------- */
.dlx .viz-svg { max-width: 560px; margin-inline: auto; }
.viz-svg .dlx__prompt { font-size: 10px; fill: var(--text-2); }
.viz-svg .dlx__idx text, .viz-svg .dlx__blk text { font-size: 8.5px; fill: var(--text-2); }
.dlx__blk path { fill: none; stroke: var(--text-2); stroke-width: 1; }
.viz-svg .dlx__label { font-size: 8.5px; fill: var(--text-2); }
.dlx__cell rect { fill: var(--surface); stroke: var(--accent); stroke-width: 1; }
.viz-svg .dlx__cell text { font-size: 11px; fill: var(--text); }
.dlx__cell--mask rect { fill: var(--surface-2); stroke: var(--viz-muted); stroke-dasharray: 2 2; }
.viz-svg .dlx__cell--mask text { font-size: 9px; fill: var(--text-2); }
.dlx__cell--top rect { stroke-width: 2; }
.viz-svg .dlx__cell--top text { fill: var(--accent); font-weight: 700; }
.dlx__cell--wrong rect { stroke: var(--warn-text); stroke-dasharray: 3 2; }
.viz-svg .dlx__cell--wrong text { fill: var(--warn-text); font-weight: 700; }
.dlx__cell--new rect { fill: var(--accent); }
.viz-svg .dlx__cell--new text { fill: var(--on-accent); font-weight: 700; }
.dlx__cell--done rect { fill: color-mix(in srgb, var(--accent) 16%, var(--surface)); }
.dlx__cell--none rect { fill: none; stroke: var(--viz-muted); stroke-dasharray: 2 2; stroke-opacity: 0.6; }
.viz-svg .dlx__cell .dlx__conf { font-size: 8.5px; font-weight: 400; fill: var(--text-2); }
.viz-svg .dlx__cell--top .dlx__conf { font-weight: 700; fill: var(--accent); }
.viz-svg .dlx__cell--wrong .dlx__conf { font-weight: 700; fill: var(--warn-text); }
.dlx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.dlx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.dlx__read b { color: var(--accent); }
.dlx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.dlx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

格子里的字只用 `--text`、`--text-2`、`--accent`、`--warn-text`、`--on-accent`（主色底上的字）：揭开的格子是主色底、`--on-accent` 的字；以前揭开的是主色 16% 混进 `--surface` 的底、`--text` 的字；猜错的「今」是 `--warn-text` 的虚线描边和字。虚线只用在 `[M]`、猜错的格子和还没生成的空格子上，都不是强调色的实心块（D41）。行名写在 `x = DL.X0 − 6` 往左（右对齐），Task 4 的 E2E 量它的左边不出板（D43）。没有透明的命中层（D48）：格子都是实心的 `rect`，块括号是 1px 的线、旁边有字。板子的高度 5 步都一样（182），切换时页面不跳。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/remask.test.tsx`，看到失败后恢复（先 `cp src/lib/remask.ts .superpowers/sdd/7c-logs/remask.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. 揭开的个数取上整：`return Math.floor((len * k) / steps) - Math.floor((len * (k - 1)) / steps);` 改成 `return Math.ceil((len * k) / steps) - Math.ceil((len * (k - 1)) / steps);`：`1 failed`。
2. 留下置信度最低的：`.sort((a, c) => c.conf - a.conf)` 改成 `.sort((a, c) => a.conf - c.conf)`：`8 failed`。
3. 揭开的位置也重新预测：`.filter((p) => x[p] === null);` 改成 `.filter(() => true);`：`7 failed`。
4. block 模式的后一块提前可见：`after: x.map((t, p) => (p < e ? t : undefined))` 改成 `after: x.map((t) => t)`：`3 failed`。
5. 每一块都去噪 4 轮：`const perBlock = DLM_STEPS / nBlocks;` 改成 `const perBlock = DLM_STEPS;`：`3 failed`。
6. 猜错的格子标反：`q.token !== DLM_ANSWER[q.p] ? 'wrong'` 改成 `q.token === DLM_ANSWER[q.p] ? 'wrong'`：`2 failed`。

第 1、2、3、4 条在 Task 4 的 Python 一侧各有对应的错误（`commit_count` 取上整、`topk(largest=False)`、不把揭开的位置设成 −∞、block 模式喂进整段），那边的测试也抓得住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 1 加的 `SparseMaskPanel` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `RemaskStepper`（diffusion-lm，`client:visible`）：Stepper，masked diffusion 语言模型用低置信度重遮生成一段 8 个 token 的回答（提示「周末做什么？」），走 5 步：回答全是 `[MASK]`（图里写成 `[M]`）、一次前向同时预测所有位置（每格下面是置信度，位置 2 猜成「今」，警示色虚线框）、留下置信度最高的 2 个（主色描边）其余重新遮住、4 轮全部揭开（依次揭开位置 0 和 7、1 和 6、3 和 5、2 和 4，不是从左到右）、block diffusion（块长 4，块 1 揭开以后固定、KV 缓存，块 2 每次只算 4 个位置；还没生成的块画成虚线空格子）；画图的是 `RemaskFigure`（`step`）。置信度是一张固定的表（示意），玩具模型按回答里已经揭开的 token 数查表；规则和 `solutions/architectures/diffusion_lm.py` 的 `remask_sample` 一样，数据和几何在 `src/lib/remask.ts`。联动 key：`pred`（预测那一行和前向次数）、`keep`（每一轮揭开的格子和「已揭开」那一行）、`block`（第 5 步的块括号和那一行读数）。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `dlx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  83 passed (83)`、`Tests  599 passed (599)`；pytest `386 passed`；`59 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`751 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/remask.ts src/components/viz/RemaskStepper.tsx tests/unit/remask.test.tsx src/styles/viz.css README.md
git commit -m "feat: RemaskStepper for diffusion-lm (an 8-token answer generated by low-confidence remasking: all [MASK], one forward predicts every position, keep the 2 most confident and remask the rest, 4 rounds, then block diffusion with block 4)"
```

---

### Task 4: diffusion-lm 知识点（遮住、损失和低置信度重遮采样器的 PyTorch 解法 + 页面 + E2E），architectures 模块的第九页

**推荐模型：** standard（内容照抄；不改已有的页）

**Files:**
- Create: `solutions/architectures/diffusion_lm.py`、`solutions/architectures/test_diffusion_lm.py`、`tests/e2e/diffusion-lm.spec.ts`、`src/content/topics/architectures/diffusion-lm.mdx`
- Modify: `README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 3 的 `RemaskStepper`（`client:visible`）和它的联动 key `pred`、`keep`、`block`；Task 3 的置信度表（pytest 里的 `CONF` 就是 `DLM_CONF`）。
- Produces：
  - `mask_tokens(x0, t, mask_id, generator=None)`（`x0` 是 `(batch, L)` 的 token id，`t` 是 `(batch,)`，返回遮住以后的序列和 bool 的 `masked`）、`mdlm_loss(logits, x0, masked, t)`（`logits` 是 `(batch, L, V)`，返回标量）、`commit_count(k, steps, length)`、`remask_sample(model, prompt, L, steps, mask_id, block=None)`（`model` 吃一维的 token 序列、返回 `(长度, V)` 的 logits；返回回答和每一轮的 `(模型看得见的回答长度, 揭开的位置)`）。
  - 页面 `architectures/diffusion-lm`（标题「Diffusion 语言模型：masked diffusion、LLaDA 与 block diffusion」），题目 id：`dlm-objective`（概念）、`dlm-steps`（计算）、`dlm-compare`（对比）、`dlm-vs-ar`（开放）、`dlm-impl`（手撕）。`related: []`，Task 6 改成 `[looped-transformers]`。
  - `@hl` 行：`block`（`logits = model(x[:e])`）、`pred`（算置信度的一行）、`keep`（取 topk 的一行）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/architectures/test_diffusion_lm.py`：

```python
import pytest
import torch
import torch.nn.functional as F

from diffusion_lm import commit_count, mask_tokens, mdlm_loss, remask_sample

MASK = 9
# 和 src/lib/remask.ts 同一个玩具：回答「我们明天去公园。」是 token 0–7，「今」是 8，提示的 6 个字是 10–15
PROMPT = torch.arange(10, 16)
ANSWER = list(range(8))
WRONG = 8
# 回答里已经揭开 2r 个 token 时每个位置的置信度
CONF = [
    [0.62, 0.41, 0.35, 0.3, 0.38, 0.33, 0.45, 0.9],
    [0.99, 0.85, 0.4, 0.55, 0.48, 0.52, 0.7, 0.99],
    [0.99, 0.99, 0.58, 0.8, 0.62, 0.88, 0.75, 0.95],
    [0.99, 0.99, 0.75, 0.99, 0.93, 0.99, 0.9, 0.99],
]


class ToyModel:
    """按回答里已经揭开的 token 数查置信度表：预测的 token 拿 conf 的概率，其余 15 个 token 平分剩下的；记下每次喂进来的序列"""

    def __init__(self):
        self.seen = []

    def __call__(self, x):
        self.seen.append(x.clone())
        ans = x[len(PROMPT):]
        r = int((ans != MASK).sum()) // 2
        probs = torch.full((len(x), 16), 1 / 16, dtype=torch.float64)
        for p in range(len(ans)):
            c = CONF[r][p]
            tok = WRONG if (r, p) == (0, 2) else ANSWER[p]
            probs[len(PROMPT) + p] = (1 - c) / 15
            probs[len(PROMPT) + p, tok] = c
        return probs.log()


def oracle(x0, seed=0):
    """知道原文的模型：每个位置都预测原文，置信度随机"""
    g = torch.Generator().manual_seed(seed)

    def model(x):
        logits = torch.randn(len(x), 16, generator=g, dtype=torch.float64)
        target = torch.cat([PROMPT, x0])[: len(x)]
        logits[torch.arange(len(x)), target] = 10.0 + torch.rand(len(x), generator=g, dtype=torch.float64)
        return logits

    return model


def test_t_one_masks_everything_and_t_zero_nothing():
    x0 = torch.randint(0, 8, (3, 50), generator=torch.Generator().manual_seed(0))
    xt, masked = mask_tokens(x0, torch.ones(3), MASK, torch.Generator().manual_seed(1))
    assert masked.all() and (xt == MASK).all()
    xt, masked = mask_tokens(x0, torch.zeros(3), MASK, torch.Generator().manual_seed(1))
    assert not masked.any() and torch.equal(xt, x0)


def test_each_token_is_masked_with_probability_t_and_the_rest_are_kept():
    x0 = torch.randint(0, 8, (4, 20000), generator=torch.Generator().manual_seed(0))
    t = torch.tensor([0.1, 0.3, 0.5, 0.9])
    xt, masked = mask_tokens(x0, t, MASK, torch.Generator().manual_seed(2))
    assert torch.allclose(masked.double().mean(dim=1), t.double(), atol=0.01)
    assert torch.equal(xt[~masked], x0[~masked])
    assert (xt[masked] == MASK).all()


def test_the_loss_comes_only_from_masked_positions():
    g = torch.Generator().manual_seed(3)
    x0 = torch.randint(0, 16, (2, 6), generator=g)
    masked = torch.tensor([[1, 0, 1, 0, 0, 1], [0, 1, 1, 1, 0, 0]], dtype=torch.bool)
    t = torch.tensor([0.5, 0.5])
    logits = torch.randn(2, 6, 16, generator=g, dtype=torch.float64)
    other = logits.clone()
    other[~masked] = torch.randn(int((~masked).sum()), 16, generator=g, dtype=torch.float64) * 5
    assert mdlm_loss(other, x0, masked, t).item() == pytest.approx(mdlm_loss(logits, x0, masked, t).item(), rel=1e-12)
    # −(1/(t·L)) Σ 被遮住的位置的 log p，再对 batch 求平均
    logp = F.log_softmax(logits, dim=-1).gather(-1, x0[..., None])[..., 0]
    want = sum(-logp[b][masked[b]].sum().item() / (0.5 * 6) for b in range(2)) / 2
    assert mdlm_loss(logits, x0, masked, t).item() == pytest.approx(want, rel=1e-12)


def test_the_loss_is_weighted_by_one_over_t_and_divided_by_the_length():
    g = torch.Generator().manual_seed(4)
    x0 = torch.randint(0, 16, (1, 8), generator=g)
    masked = torch.zeros(1, 8, dtype=torch.bool)
    masked[0, [1, 4]] = True
    logits = torch.randn(1, 8, 16, generator=g, dtype=torch.float64)
    one = mdlm_loss(logits, x0, masked, torch.tensor([1.0])).item()
    # 同一组被遮住的位置，t 减半，损失加倍
    assert mdlm_loss(logits, x0, masked, torch.tensor([0.5])).item() == pytest.approx(2 * one, rel=1e-12)
    ce = F.cross_entropy(logits[0], x0[0], reduction="none")
    assert one == pytest.approx((ce[1] + ce[4]).item() / 8, rel=1e-12)


def test_the_commit_schedule_adds_up_to_the_length():
    assert [commit_count(k, 4, 8) for k in range(1, 5)] == [2, 2, 2, 2]
    assert [commit_count(k, 3, 8) for k in range(1, 4)] == [2, 3, 3]
    assert [commit_count(k, 4, 10) for k in range(1, 5)] == [2, 3, 2, 3]
    for L, N in [(7, 3), (256, 64), (5, 5)]:
        assert sum(commit_count(k, N, L) for k in range(1, N + 1)) == L


@pytest.mark.parametrize("block", [None, 4, 2])
def test_an_oracle_recovers_the_text(block):
    x0 = torch.tensor([3, 1, 4, 1, 5, 2, 6, 5])
    out, trace = remask_sample(oracle(x0), PROMPT, 8, 4, MASK, block=block)
    assert torch.equal(out, x0)
    assert sorted(p for _, keep in trace for p in keep) == list(range(8))


def test_the_toy_of_the_figure_unmasks_the_same_positions():
    out, trace = remask_sample(ToyModel(), PROMPT, 8, 4, MASK)
    assert out.tolist() == ANSWER
    assert trace == [(8, [0, 7]), (8, [1, 6]), (8, [3, 5]), (8, [2, 4])]
    out, trace = remask_sample(ToyModel(), PROMPT, 8, 4, MASK, block=4)
    assert out.tolist() == ANSWER
    assert trace == [(4, [0, 1]), (4, [2, 3]), (8, [5, 7]), (8, [4, 6])]


def test_a_committed_token_never_changes_and_the_wrong_first_guess_is_remasked():
    model = ToyModel()
    out, _ = remask_sample(model, PROMPT, 8, 4, MASK)
    # 第 2 轮喂进来的序列：只揭开了第 1 轮留下的 0 和 7，「今」被重新遮住
    assert model.seen[1][len(PROMPT):].tolist() == [0, MASK, MASK, MASK, MASK, MASK, MASK, 7]
    for x in model.seen:
        ans = x[len(PROMPT):]
        known = ans != MASK
        assert torch.equal(ans[known], out[known])


def test_block_mode_feeds_only_up_to_the_current_block_and_leaves_finished_blocks_alone():
    model = ToyModel()
    out, _ = remask_sample(model, PROMPT, 8, 4, MASK, block=4)
    P = len(PROMPT)
    assert [len(x) for x in model.seen] == [P + 4, P + 4, P + 8, P + 8]
    # 第 2 块开始时第 1 块已经全部揭开，之后不变
    for x in model.seen[2:]:
        assert x[P:P + 4].tolist() == ANSWER[:4]
    assert all(torch.equal(x[:P], PROMPT) for x in model.seen)
    assert out.tolist() == ANSWER


def test_full_mode_sees_the_whole_answer_every_round():
    model = ToyModel()
    remask_sample(model, PROMPT, 8, 4, MASK)
    assert [len(x) for x in model.seen] == [len(PROMPT) + 8] * 4


def test_lengths_that_do_not_divide_are_rejected():
    with pytest.raises(ValueError):
        remask_sample(ToyModel(), PROMPT, 8, 4, MASK, block=3)
    with pytest.raises(ValueError):
        remask_sample(ToyModel(), PROMPT, 8, 3, MASK, block=4)
```

`ToyModel` 和 Task 3 的 `src/lib/remask.ts` 用同一张置信度表：预测的 token 拿 `conf` 的概率，其余 15 个 token 平分剩下的，softmax 的最大值就是表里的数。`test_the_toy_of_the_figure_unmasks_the_same_positions` 锁定图里两种模式每一轮揭开的位置。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/architectures/test_diffusion_lm.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'diffusion_lm'`。

- [ ] **Step 3: 实现**

新建 `solutions/architectures/diffusion_lm.py`：

```python
"""masked diffusion 语言模型的三个部件，PyTorch。
mask_tokens 是前向过程（每个 token 各自以概率 t 换成 mask），mdlm_loss 是训练目标（只在被遮住的位置算交叉熵、乘上 1/t，LLaDA 的式 3 和算法 1），
remask_sample 是低置信度重遮的采样器：每一轮同时预测所有被遮住的位置，留下置信度最高的几个、其余重新遮住；
block 模式把回答切成块，块和块之间从左到右，块内照样去噪。"""
import math

import torch
import torch.nn.functional as F


# @region:main
def mask_tokens(x0, t, mask_id, generator=None):
    # @step:1 前向过程：x0 是 (batch, L) 的 token id，t 是 (batch,) 的遮住比例，每个 token 各自以概率 t 换成 mask_id
    masked = torch.rand(x0.shape, generator=generator) < t[:, None]
    return torch.where(masked, mask_id, x0), masked


def mdlm_loss(logits, x0, masked, t):
    # @step:2 训练目标：logits 是 (batch, L, V)，masked 是 mask_tokens 返回的 bool
    ce = F.cross_entropy(logits.transpose(1, 2), x0, reduction="none")  # (batch, L)
    # ⚠️ 没被遮住的位置不算损失：用 torch.where 设成 0；除以 t·L（L 是序列长度），不是除以被遮住的个数
    ce = torch.where(masked, ce, 0.0)
    return (ce.sum(dim=1) / (t * x0.shape[1])).mean()


def commit_count(k, steps, length):
    # 第 k 轮（从 1 起，共 steps 轮）揭开几个：⌊length·k/steps⌋ − ⌊length·(k−1)/steps⌋，加起来正好是 length
    return length * k // steps - length * (k - 1) // steps


@torch.no_grad()
def remask_sample(model, prompt, L, steps, mask_id, block=None):
    # @step:3 从一段全是 mask_id 的回答开始；model 吃一维的 token 序列，返回 (序列长度, V) 的 logits
    P = prompt.shape[0]
    x = torch.cat([prompt, torch.full((L,), mask_id, dtype=prompt.dtype)])
    block = block or L
    if L % block or steps % (L // block):
        raise ValueError("L must be divisible by block, and steps by the number of blocks")
    per_block = steps // (L // block)
    trace = []
    for s in range(P, P + L, block):
        e = s + block
        for k in range(1, per_block + 1):
            # @step:4 每一轮：一次前向，同时预测当前块里所有被遮住的位置，置信度是预测出的 token 的概率
            # 💡 block 模式只把当前块为止的序列喂给模型：前面的块已经固定（块级因果时它们的 K、V 可以缓存），后面的块还没生成
            logits = model(x[:e])  # @hl:block
            conf, pred = logits[s:e].softmax(dim=-1).max(dim=-1)  # @hl:pred
            # ⚠️ 已经揭开的位置不再参加竞争：置信度设成 −∞，揭开的 token 以后不再改
            conf = torch.where(x[s:e] == mask_id, conf, -math.inf)
            keep = conf.topk(commit_count(k, per_block, block)).indices  # @hl:keep
            # @step:5 留下置信度最高的几个，其余位置这一轮的预测丢掉、仍是 mask_id
            x[s + keep] = pred[keep]
            trace.append((e - P, sorted((s - P + keep).tolist())))
    return x[P:], trace
# @endregion
```

函数名 `mdlm_loss` 照前沿文件的写法（代码标识符，不受「正文不写 `MDLM`」的限制；页面正文只在反引号里写 `mdlm_loss`）。损失除以 $t \cdot L$ 照 LLaDA 算法 1；`commit_count` 和 LLaDA 算法 5 的 $\lfloor L(1-s) \rfloor$ 一致（$s = 1 - k/N$）。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/architectures/test_diffusion_lm.py`
Expected：`13 passed`。

Run: `npm run test:py`
Expected：`399 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/architectures/diffusion_lm.py .superpowers/sdd/7c-logs/diffusion_lm.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/architectures/test_diffusion_lm.py -o addopts=`，看完 `cp .superpowers/sdd/7c-logs/diffusion_lm.py.bak solutions/architectures/diffusion_lm.py` 改回去：
1. 揭开的个数取上整：把 `return length * k // steps - length * (k - 1) // steps` 改成 `return -(-length * k // steps) + (-length * (k - 1) // steps)`。Expected：`1 failed, 12 passed`（`test_the_commit_schedule_adds_up_to_the_length`）。
2. 留下置信度最低的：把 `keep = conf.topk(commit_count(k, per_block, block)).indices` 改成 `keep = conf.topk(commit_count(k, per_block, block), largest=False).indices`。Expected：`5 failed, 8 passed`（`test_a_committed_token_never_changes_and_the_wrong_first_guess_is_remasked`、`test_an_oracle_recovers_the_text[None]`、`test_an_oracle_recovers_the_text[4]`、`test_block_mode_feeds_only_up_to_the_current_block_and_leaves_finished_blocks_alone`、`test_the_toy_of_the_figure_unmasks_the_same_positions`）。
3. 揭开的位置也参加竞争：把 `conf = torch.where(x[s:e] == mask_id, conf, -math.inf)` 改成 `conf = conf`。Expected：`4 failed, 9 passed`（`test_an_oracle_recovers_the_text[None]`、`test_an_oracle_recovers_the_text[4]`、`test_block_mode_feeds_only_up_to_the_current_block_and_leaves_finished_blocks_alone`、`test_the_toy_of_the_figure_unmasks_the_same_positions`）。
4. block 模式把整段喂进去：把 `logits = model(x[:e])  # @hl:block` 改成 `logits = model(x)  # @hl:block`。Expected：`1 failed, 12 passed`（`test_block_mode_feeds_only_up_to_the_current_block_and_leaves_finished_blocks_alone`）。
5. 所有位置都算损失：把 `ce = torch.where(masked, ce, 0.0)` 改成 `ce = ce`。Expected：`2 failed, 11 passed`（`test_the_loss_comes_only_from_masked_positions`、`test_the_loss_is_weighted_by_one_over_t_and_divided_by_the_length`）。
6. 除以被遮住的个数：把 `return (ce.sum(dim=1) / (t * x0.shape[1])).mean()` 改成 `return (ce.sum(dim=1) / masked.sum(dim=1)).mean()`。Expected：`1 failed, 12 passed`（`test_the_loss_is_weighted_by_one_over_t_and_divided_by_the_length`）。
7. 遮住的概率写反：把 `masked = torch.rand(x0.shape, generator=generator) < t[:, None]` 改成 `masked = torch.rand(x0.shape, generator=generator) < 1 - t[:, None]`。Expected：`2 failed, 11 passed`（`test_each_token_is_masked_with_probability_t_and_the_rest_are_kept`、`test_t_one_masks_everything_and_t_zero_nothing`）。

第 1、2、3、4 条和 Task 3 的 TS 一侧第 1、2、3、4 条（取上整、留下置信度最低的、揭开的位置也重新预测、后一块提前可见）是同一个错误，两边都抓得住。

恢复后 `cmp .superpowers/sdd/7c-logs/diffusion_lm.py.bak solutions/architectures/diffusion_lm.py` 没有输出，再跑一次，`13 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/diffusion-lm.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'architectures/diffusion-lm/';
const CODE = 'figure.ac';

/** 按按钮：触屏上点按（照 moe-load-balancing.spec.ts：click 会把鼠标移过去，可能正好停在带 data-hl 的行上） */
async function press(button: Locator, mobile: boolean) {
  if (mobile) await button.tap();
  else await button.click();
}

/** 从第 1 步往后走 n 步 */
async function stepTo(page: Page, n: number, mobile = false) {
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < n; i++) await press(next, mobile);
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 5`);
  return fig;
}

/** 按实际渲染的字宽量：格子里的字每边至少留 1.5 个单位，行名的左边离板子的左边至少 3 个单位，块的名字放得进括号 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const cells = [...root.querySelectorAll('.dlx__cell')].flatMap((g) => {
      const w = Number(g.querySelector('rect')!.getAttribute('width'));
      return [...g.querySelectorAll('text')].map((t) => ({ label: t.textContent, len: len(t), room: w - 3 }));
    });
    const rows = [...root.querySelectorAll('.dlx__label')].map((t) => ({ label: t.textContent, len: len(t), room: Number(t.getAttribute('x')) - 3 }));
    const blocks = [...root.querySelectorAll('.dlx__blk')].map((g) => {
      const d = g.querySelector('path')!.getAttribute('d')!.match(/-?\d+(?:\.\d+)?/g)!.map(Number);
      const t = g.querySelector('text')!;
      return { label: t.textContent, len: len(t), room: d[3] - d[0] - 3 };
    });
    return [...cells, ...rows, ...blocks];
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) expect(x.len, `"${x.label}" fits`).toBeLessThanOrEqual(x.room);
}

test('the stepper reveals two tokens a round by confidence, not left to right, then block by block', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 5');
  await expect(fig.locator('.dlx__cell--mask')).toHaveCount(8);
  await expect(fig.locator('.dlx__idx text')).toHaveText(['0', '1', '2', '3', '4', '5', '6', '7']);
  await expect(v('done')).toHaveText('0 / 8');
  await expect(v('calls')).toHaveText('0');

  await next.click();
  await expect(fig.locator('.dlx__state--pred')).toHaveCount(1);
  await expect(fig.locator('.dlx__conf')).toHaveText(['0.62', '0.41', '0.35', '0.30', '0.38', '0.33', '0.45', '0.90']);
  await expect(fig.locator('.dlx__cell--wrong text').first()).toHaveText('今');
  await expect(fig.locator('.dlx__cell--top text:not(.dlx__conf)')).toHaveText(['我', '。']);
  await expect(v('calls')).toHaveText('1');
  await expect(v('width')).toHaveText('8');

  await next.click();
  await expect(fig.locator('.dlx__cell--new text')).toHaveText(['我', '。']);
  await expect(v('done')).toHaveText('2 / 8');

  await next.click();
  await expect(fig.locator('.dlx__state--pred')).toHaveCount(0);
  await expect(fig.locator('.dlx__cell--new text')).toHaveText(['我', '。', '们', '园', '天', '公', '明', '去']);
  await expect(v('done')).toHaveText('8 / 8');
  await expect(v('calls')).toHaveText('4');
  await expect(v('width')).toHaveText('8');

  await next.click();
  await expect(fig.locator('.dlx__blk text')).toHaveText(['块 1（KV 缓存）', '块 2']);
  await expect(fig.locator('.dlx__idx')).toHaveCount(0);
  await expect(fig.locator('.dlx__cell--none')).toHaveCount(8);
  await expect(fig.locator('.dlx__cell--new text')).toHaveText(['我', '们', '明', '天', '公', '。', '去', '园']);
  await expect(v('calls')).toHaveText('4');
  await expect(v('width')).toHaveText('4');
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights up its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  const light = async (key: string, text: string) => {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
  };
  let fig = await stepTo(page, 1, mobile);
  await light('pred', 'conf, pred = logits[s:e].softmax(dim=-1).max(dim=-1)');
  // 预测的那一行 + 「前向 1 次」那一行读数 + 代码一行
  await expect(fig.locator('.dlx__state--pred[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.dlx__row[data-hl="pred"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);

  await page.goto(URL);
  fig = await stepTo(page, 4, mobile);
  await light('keep', 'keep = conf.topk(commit_count(k, per_block, block)).indices');
  // 4 轮各自揭开的格子 + 「已揭开」那一行 + 代码一行
  await expect(fig.locator('.dlx__new[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('[data-hl-on]')).toHaveCount(6);
  await light('block', 'logits = model(x[:e])');
  // 两个块的括号（一个 g）+ 第 3 行读数 + 代码一行
  await expect(fig.locator('.dlx__blocks[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.dlx__row[data-hl="block"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await light('pred', 'conf, pred = logits[s:e].softmax(dim=-1).max(dim=-1)');
  // 第 5 步没有预测的那一行，只有「前向 4 次」那一行读数
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
});

test('pointing at a revealed cell lights every round of revealed cells, the revealed readout and the line that keeps them', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const fig = await stepTo(page, 3, mobile);
  await point(fig.locator('.dlx__new .dlx__cell').first(), mobile);
  await expect(fig.locator('.dlx__new[data-hl-on]')).toHaveCount(4);
  await expect(fig.locator('.dlx__row[data-hl="keep"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('keep = conf.topk(commit_count(k, per_block, block)).indices');
  await expect(page.locator('[data-hl-on]')).toHaveCount(6);
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/diffusion_lm.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def mask_tokens(x0, t, mask_id, generator=None):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['SDPA 与 causal mask', 'MoE 基础：稀疏 FFN、top-k 路由与容量', 'Delta rule 家族：DeltaNet、Gated DeltaNet 与 KDA', 'Latent reasoning：连续思维与循环深度']) {
    await expect(page.locator('.article')).toContainText(`「${title}」那一页`);
  }
});

test('revealed cells keep the accent fill and the wrong guess the warning text colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await stepTo(page, 1);
  const accent = await tokenColor(page, '--accent');
  const warn = await tokenColor(page, '--warn-text');
  expect(await fig.locator('.dlx__cell--wrong rect').evaluate((el) => getComputedStyle(el).stroke)).toBe(warn);
  expect(await fig.locator('.dlx__cell--wrong text:not(.dlx__conf)').evaluate((el) => getComputedStyle(el).fill)).toBe(warn);
  expect(await fig.locator('.dlx__cell--top text:not(.dlx__conf)').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.dlx__cell--top rect').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  await fig.getByRole('button', { name: '下一步 →' }).click();
  expect(await fig.locator('.dlx__cell--new rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.dlx__cell--new text').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
  expect(await fig.locator('[data-v="done"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figures fit, and every label fits its cell, its row or its bracket at every step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await expectFiguresFit(page);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 5; i++) {
    await expect(fig.locator('.viz-stepper__count')).toHaveText(`${i + 1} / 5`);
    await expectLabelsFit(fig);
    if (i < 4) await press(next, mobile);
  }
  await expectFiguresFit(page);
});

test('the architectures module lists diffusion-lm ninth, with code', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 9)).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared', 'linear-attention', 'mamba-ssm', 'deltanet-family', 'hybrid-architectures', 'sparse-attention', 'diffusion-lm']);
  await expect(page.locator('article[data-topic="diffusion-lm"]')).toContainText('含手撕');
});
```

高亮的个数：第 2 步的 `pred` 是预测的那一行、「前向 1 次」那一行读数和代码一行，共 3；第 5 步的 `keep` 是 4 行里各自的 `g.dlx__new`、「已揭开」那一行和代码一行，共 6，`block` 是块括号的 `g.dlx__blocks`、第 3 行读数和代码一行，共 3，`pred` 只剩「前向 4 次」那一行和代码一行，共 2。`expectLabelsFit` 是 D43：每一步都量格子里的字（每边至少 1.5 个单位）、行名（右对齐在 `x` 处，左边离板子至少 3 个单位）和块的名字（放得进括号）。`related` 留到 Task 6（looped-transformers 的 spec 里查两边）。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/diffusion-lm.spec.ts`
Expected：`59 page(s) built`；`14 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/architectures/diffusion-lm.mdx`：

````mdx
---
title: Diffusion 语言模型：masked diffusion、LLaDA 与 block diffusion
module: architectures
order: 9
summary: 自回归模型从左到右一次生成一个 token。masked diffusion 语言模型换一种生成方式：训练时把文本里的 token 随机换成掩码，只在被遮住的位置学着猜原来的 token；生成时从一整段掩码开始，每一轮同时预测所有被遮住的位置，留下最有把握的几个、其余重新遮住。LLaDA 从头训练到 8B，block diffusion 让块和块之间从左到右、块内去噪，换回了 KV cache 和不定长的生成。masked diffusion 能并行地揭开 token、不受从左到右的顺序限制，代价是整段去噪时每一轮都要重算整段，训练到自回归模型同样的验证损失也要多花很多计算
keyPoints:
  - 前向过程把每个 token 各自以概率 $t$ 换成 `[MASK]`；训练目标只在被遮住的位置算交叉熵、乘上 $1/t$（LLaDA，2502.09992 式 3），是负对数似然的上界。遮住比例在 0 到 1 之间随机，所以它是不同遮住比例的 masked language modeling 损失的加权平均（2406.07524）
  - 采样从一整段长 $L$ 的 `[MASK]` 开始，走 $N$ 轮：每一轮一次前向同时预测所有被遮住的位置，留下置信度（预测 token 的概率）最高的几个、其余重新遮住，第 $k$ 轮结束时一共揭开 $\lfloor Lk/N \rfloor$ 个；揭开的 token 以后不再改。LLaDA v3 表 9 里，随机重遮在 GSM8K 上只有 21.3，低置信度重遮是 70.0（Base，回答长度和步数都是 256）
  - LLaDA 8B 不用因果 mask，从头预训练 2.3T token，再用 450 万对数据做 SFT；v3 的摘要说它和自建的自回归基线表现相当（v1 写的是超过），古诗的反向补全上比 `GPT-4o` 好、正向差得多
  - block diffusion（2503.09573）：块和块之间从左到右、块内做 diffusion，块级因果的 attention 让前面块的 K、V 可以缓存，生成长度也不再固定；块长 1 时训练目标在期望上等于自回归，块长取整段就是普通的 masked diffusion。块长 4 的 block diffusion 是这篇论文里最好的 diffusion 模型，OpenWebText 上的困惑度上界 20.73，同样设置的自回归是 17.54
  - 和自回归比：数据受限、同一批数据要重复很多遍时 diffusion 更耐用（2507.15857，不重复的 token 只有 2500 万到 1 亿个时）；数据充足时要达到同样的验证损失，masked diffusion 要约 16 倍的计算，训练时把 $1/t$ 换成常数约 14 倍（2602.15014）；整段去噪的 attention 是双向的，不能直接用 KV cache
stats:
  - { value: "2.3T", label: "LLaDA 8B 从头预训练用的 token 数（2502.09992），之后用 450 万对数据做 SFT" }
  - { value: "约 16 倍到约 14 倍", label: "数据充足时 masked diffusion 达到自回归模型同样的验证损失要多花的计算，后者是训练时把 1/t 的权重换成常数（2602.15014）" }
  - { value: "20.73 对 17.54", label: "OpenWebText 上块长 4 的 block diffusion 和自回归模型的困惑度，前者是上界（2503.09573，524B token）" }
questions:
  - id: dlm-objective
    type: 概念
    q: masked diffusion 语言模型的前向过程和训练目标是什么？为什么说训练目标是加权的 masked language modeling 损失，$1/t$ 从哪来？
    a: |
      **前向过程。** 取一个遮住比例 $t \in (0, 1]$，序列里每个 token 各自以概率 $t$ 换成 `[MASK]`，换掉的不再变回来（吸收态）。$t = 1$ 时全部遮住，$t$ 接近 0 时几乎不遮。这是 `D3PM`（2107.03006）吸收态转移的一个特例：每一步每个 token 要么不变、要么以一定概率变成 `[MASK]`，最后所有的概率都落在 `[MASK]` 上。2406.07524 的写法是 $q(z_t \mid x) = \operatorname{Cat}(z_t;\ \alpha_t x + (1 - \alpha_t) m)$，$m$ 是 `[MASK]` 的 one-hot；实验用的是 $\alpha_t = 1 - t$，论文按 $\sigma(t) = -\log(1 - t)$ 把它叫作 log-linear 调度。

      **训练目标。** 只在被遮住的位置算交叉熵，乘上 $1/t$（LLaDA，2502.09992 式 3，见本页「推导」一节）：

      $$
      \frac{1}{t} \sum_{i:\, x_t^i = \mathrm{M}} -\log p_\theta(x_0^i \mid x_t)
      $$

      再对 $t$、数据和遮住的方式取期望。LLaDA 引用 2406.07524 等三篇的证明：它是模型负对数似然的上界。算法 1 里每条序列的损失除以 $t \cdot L$（$L$ 是序列长度），不是除以被遮住的个数。

      - **为什么是加权的 masked language modeling 损失**：固定一个 $t$，就是 `BERT` 那样「遮住一部分、猜被遮住的」交叉熵；对 $t$ 取期望，就是不同遮住比例的损失按 $1/t$ 加权平均。2406.07524 摘要的说法是「经典 masked language modeling 损失的混合」。和 `BERT` 不同的是遮住比例在 0 到 1 之间随机（`BERT` 用固定的比例），而且有 $1/t$ 的权重；LLaDA 说 `MaskGIT` 的训练目标少了 $1/t$，和最大似然没有理论上的联系。
      - **$1/t$ 从哪来**：2406.07524 的连续时间上界（式 12、13）给被遮住位置的交叉熵乘上 $-\alpha'_t / (1 - \alpha_t)$；$\alpha_t = 1 - t$ 时 $\alpha'_t = -1$、$1 - \alpha_t = t$，权重就是 $1/t$。这一步是代入得到的，2406.07524 原文没有直接写 $1/t$，LLaDA 的式 3 写了。可以这样理解：被遮住的平均有 $tL$ 个，乘上 $1/t$ 正好抵消个数随 $t$ 的变化。
      - **模型怎么配合**：2406.07524 的 `SUBS` 参数化有两条，输出里 `[MASK]` 的 logit 设成 $-\infty$，没被遮住的位置直接照抄输入。所以式 13 虽然对所有位置求和，没被遮住的位置不贡献损失。

      **追问：除了换成 `[MASK]`，还有别的加噪方式吗？** `D3PM` 里已经有均匀转移：每个 token 以一定概率换成词表里的任意一个，最后是均匀分布。2310.16834（`SEDD`）学的是只差一个 token 的两个序列的概率之比（concrete score），用 score entropy 训练，吸收态和均匀两种转移都试了，论文的实验里吸收态更好。2602.15014 给出了 uniform-state 和插值两类离散扩散的 scaling law（摘要说是第一次）：uniform-state 的反向过程可以多次修改同一个位置（论文叫「自我纠错」），步数很小时采样效果更好；要达到自回归模型的困惑度，uniform-state 的 `Duo` 约要 23 倍的计算。论文的结论是困惑度在同一类方法里有用，跨类比较可能误导：似然更差的一类，采样可能更快、更实用。2026 年的 2606.19005（`Sumi`）从头预训练了一个 7B 的 uniform diffusion 语言模型，用了 1.5T token；摘要说它在知识、推理和代码基准上和 token 预算相近的自回归模型有竞争力，常识基准落后，作者认为偏教育的数据配比可能是原因之一。
  - id: dlm-steps
    type: 计算
    q: 提示长 $P = 512$、回答长 $L = 256$，用 LLaDA 的低置信度重遮采样 $N = 64$ 步。每一步揭开几个 token？一共要几次前向、每次前向算多少个位置？和带 KV cache 的自回归比呢？换成块长 32 的 block diffusion、总步数不变呢？$L = 10$、$N = 4$ 时每一步揭开几个？
    a: |
      LLaDA 的采样（2502.09992 §2.4、算法 5）让时间从 $t = 1$ 每步减 $1/N$，从 $t$ 走到 $s = t - 1/N$ 时预测所有被遮住的位置，按置信度留下一部分，使 $s$ 时揭开的个数是 $\lfloor L(1 - s) \rfloor$，也就是第 $k$ 步结束时 $\lfloor Lk/N \rfloor$ 个。第 $k$ 步揭开

      $$
      \Big\lfloor \frac{Lk}{N} \Big\rfloor - \Big\lfloor \frac{L(k-1)}{N} \Big\rfloor
      $$

      个，其余重新遮住。

      - **每步揭开几个**：$L = 256$、$N = 64$ 时每步 4 个。$L = 10$、$N = 4$ 时累计揭开 $\lfloor 10/4 \rfloor = 2$、$\lfloor 20/4 \rfloor = 5$、$\lfloor 30/4 \rfloor = 7$、10 个，每步揭开 2、3、2、3 个。本页图里是 $L = 8$、$N = 4$，每步 2 个。
      - **整段去噪**：前向 64 次。attention 是双向的，回答里每揭开一些 token，所有位置（连同提示）从第 2 层起的 K、V 都会跟着变，每一步都要把 $P + L = 768$ 个位置整段重算，一共 $64 \times 768 = 49{,}152$ 个位置。LLaDA 论文的主要结果每步只揭开 1 个（$N = L$，v3 附录 B.6），就是 $256 \times 768 = 196{,}608$ 个。
      - **自回归**：prefill 一次算 512 个位置、给出第 1 个 token，之后每次前向只算 1 个新位置（前面的 K、V 在 cache 里），一共 256 次前向、$512 + 255 = 767$ 个位置。整段去噪的前向次数是自回归的 1/4，算的位置却约是 64 倍。
      - **block diffusion**：8 块，每块 $64 / 8 = 8$ 步、每步揭开 4 个。块级因果的 attention 下，当前块只看提示、前面的块和自己，前面的 K、V 不再变，可以缓存（2503.09573），每步只算当前块的 32 个位置：prefill 512 个，去噪 $64 \times 32 = 2048$ 个。缓存的应该是揭开以后的 K、V，而每块最后一步的输入里还有 `[MASK]`，所以一块揭开以后要再算一次它的 32 个位置（可以和下一块的第一步合进同一次前向），前 7 块一共 224 个。合计 $512 + 2048 + 224 = 2784$ 个，约是自回归的 3.6 倍。

      这几个数要分开看：batch 小的时候，一次前向的时间主要花在从显存读权重上，前向的次数少就可能更快；batch 大了计算成为瓶颈，多算的位置就要付出代价。2505.22618 的局限一节说，batch 小时它加速以后的 LLaDA 吞吐和 `LLaMA` 相当甚至更高，batch 变大以后就追不上了。
  - id: dlm-compare
    type: 对比
    q: 对照本页「图示」一节，比较第 4 步的整段去噪和第 5 步的 block diffusion：每一轮模型看得见哪些位置、每次前向算几个位置、哪些 K、V 能缓存、揭开的顺序有什么不同？块长取 1 和取整段时各是什么？
    a: |
      图里的回答长 8 个 token（位置从 0 数起），一共 4 轮、每轮揭开 2 个。

      - **整段去噪（第 4 步）**：每一轮都把提示和整段回答喂进去，算全部 8 个回答位置，4 次前向一共 32 个（不算提示）。attention 是双向的，还没揭开的位置也会影响已揭开位置的表示，K、V 每一轮都在变，不能缓存。揭开的顺序只看置信度：依次是位置 0 和 7、1 和 6、3 和 5、2 和 4，第 1 轮就揭开了结尾的「。」，不是从左到右。
      - **block diffusion（第 5 步，块长 4）**：块 1（位置 0 到 3）去噪 2 轮、全部揭开以后固定，块 2 再去噪 2 轮。块 1 去噪时模型只看提示和块 1，块 2 去噪时看提示、块 1 和块 2，每次前向只算当前块的 4 个位置，4 次一共 16 个。块 1 揭开以后它的 K、V 不再变，可以缓存（要按揭开后的 token 再算一次，图里没画）。块内的顺序仍然只看置信度（块 2 先揭开 5 和 7），块和块之间从左到右。
      - **两头**：块长取 1 时每块只有一个 token，每块一步就揭开，生成就是一次一个 token 的自回归；2503.09573 说这时训练目标在期望上等于自回归的负对数似然。块长取整段就是第 4 步的整段去噪。块越小越接近自回归：能缓存的越多、每次算的位置越少，但每一轮能并行揭开的 token 也越少。

      图里的置信度是一张固定的表，玩具模型只按回答里已经揭开了几个 token 查表，块 2 的预测并不真的依赖块 1 写了什么；真实的模型里，块 2 的每一个预测都以块 1 为条件。

      **追问：块长取 1 时，困惑度为什么还比自回归差？** 2503.09573 在 `LM1B` 上训了 16B token：块长 1 的困惑度上界是 25.56，自回归是 22.88。论文的解释是方差：自回归每一步在所有 token 上算交叉熵，diffusion 的目标只在被遮住的 token 上算，平均只有一半，估计梯度用的 token 少了一半，训练的方差更大。训练时总是全部遮住，块长 1 的目标就和自回归一样，困惑度也到了 22.88。于是论文把遮住比例从 $[0, 1]$ 上的均匀分布换成截断的区间 $[\beta, \omega]$，按训练方差选区间：块长 4 时取 $[0.45, 0.95]$，块长 16 时取 $[0.3, 0.8]$，块越小、遮得越多。
  - id: dlm-vs-ar
    type: 开放
    q: diffusion 语言模型能替代自回归模型吗？它比自回归强在哪里、弱在哪里？
    a: |
      **可能强的地方：**

      - **并行、不限顺序**：一次前向可以揭开好几个 token，揭开的顺序也不必从左到右。但每步揭开几个是质量和速度的取舍：LLaDA 论文的主要结果每步只揭开 1 个（v3 附录 B.6，步数等于回答长度）。2505.22618 认为并行解码掉质量的根源是各位置按条件独立来采样，破坏了 token 之间的依赖（两个位置各自合理、拼在一起不搭），改成只揭开置信度超过阈值（默认 0.9）的 token。
      - **双向**：LLaDA 用 496 对中国古诗做「给一句，写下一句或上一句」的测试，`LLaDA 8B Instruct` 正向 51.8、反向 45.6，`GPT-4o` 是 82.7 和 34.3（v3 表 4；v1、v2 里 LLaDA 是 48.8 和 42.4）。正向远不如 `GPT-4o`，好的是两个方向差距小。论文的直观解释是 LLaDA 对 token 一视同仁，没有从左到右的归纳偏置。
      - **数据受限时更耐用**：2507.15857 在 C4 上训了 100 个 masked diffusion 和 100 个自回归模型（7M 到 2.5B 参数），不重复的 token 只有 2500 万、5000 万、1 亿个，最多重复 800 个 epoch。算力充足而数据少时，diffusion 的验证损失更低、下游更好：1 亿个不重复 token 时 diffusion 在 500 个 epoch 达到最好，自回归在 50 个。论文拟合的「数据复用的半衰期」diffusion 是 512.85 个 epoch，自回归是 31.93（v7 §3.2 的正文；表 1 第二步的拟合写作 493.89 和 31.19）。作者的解释是随机遮住相当于在很多种 token 顺序上训练，是一种隐式的数据增强（v7 加了一组消融：自回归模型在几种固定的 token 顺序上训练，顺序越多验证损失越低）。论文的建议：算力受限用自回归，数据受限用 diffusion。

      **弱的地方：**

      - **计算效率**：数据充足、只训一个 epoch 时，要达到自回归同样的验证损失，masked diffusion 要约 16 倍的计算（2602.15014 复现了这一点；训练时把 $1/t$ 的权重换成常数，降到约 14 倍）。2507.15857 推测原因之一是自回归每次更新在所有 token 上都有监督，diffusion 只在被遮住的那部分上算损失。
      - **似然**：2503.09573 里最好的 diffusion 模型（块长 4 的 block diffusion）在 OpenWebText 上的困惑度上界是 20.73，同样设置的自回归是 17.54。
      - **KV cache 和长度**：整段去噪的 attention 是双向的，回答里每揭开一些 token，前面的 K、V 就会变，不能像自回归那样缓存（LLaDA 说它和 KV cache 不兼容）；回答的长度也要事先定好，LLaDA 把它当作超参数，生成完丢掉结束符后面的部分。2505.22618 不重新训练，按块解码、给 LLaDA 加上近似的 KV cache（同一块的几步共用一份，块解完再整体刷新）和按阈值的并行解码：GSM8K 8-shot、生成长度 1024、一张 A100、batch 1 时，吞吐从 0.7 升到 19.3 token/s（27.6 倍），准确率从 77.3 到 76.0。这个倍数是和原版 LLaDA 比，不是和自回归模型比。
      - **实际的并行度**：2602.15014 在 1.7B 的规模上比较 GSM8K 时说，基于置信度的采样实际上会退化成从左到右的生成，所以所有模型都改成从左到右、一次一个 token 地生成；`Duo` 的 65.8 高过自回归的 62.9，是在 GSM8K 专门的 SFT 之后、用这种生成方式得到的。

      **追问：diffusion 语言模型从头训练能追上自回归吗？** 2026 年的 2606.25331（`iLLaDA`）是一个从头训练、完全双向 attention 的 8B masked diffusion 模型，预训练 12T token，SFT 用 25B token 的指令语料训 12 个 epoch。摘要说和 LLaDA 比，Base 在 `BBH` 上高 21.6 分、`ARC-Challenge` 上高 14.9 分，Instruct 在 MATH 上高 14.5 分、HumanEval 上高 16.5 分，在若干基准上和 `Qwen2.5 7B` 有竞争力。它同时换了多选题的打分方法（基于置信度），多选基准上的提升有多少来自评测方法，摘要没有分开。

      **追问：能不能复用已有的自回归模型？** 2026 年的 2606.26493（`TwoTower`，v2）把「表示上下文」和「迭代去噪」拆成两个塔：冻结的自回归上下文塔按因果处理干净的 token，可训练的去噪塔在块内用双向 attention、通过 cross-attention 读上下文，一块一块地生成。它建在 `Nemotron-3-Nano-30B-A3B`（30B 的 Mamba-Transformer 混合 MoE）上，训了约 2.1T token。摘要说它保留了自回归基线 98.7% 的质量，生成的实际吞吐是 2.42 倍；摘要没有说质量怎样算、吞吐在什么硬件和 batch 上测。

      **追问：diffusion 语言模型能和线性 attention 结合吗？** 2026 年的 2611.24636（`Clover-35B-A3B-Preview`）是一个 35B 总参、3B 激活的 MoE diffusion 语言模型，支持思考模式。它把 Gated DeltaNet 改造成适合 block diffusion 的形式：已经生成的上下文存在循环记忆里，当前块内用双向的 softmax attention，从历史记忆读出的结果和当前块的 token 在同一个 softmax 里竞争。摘要说它在评测的 7 个 agent 指标上领先报告里的基线（`SWE-bench Verified` 73.6、Terminal-Bench 2.1 51.7）；在内部的 agent 负载上，一张 `GB300`、BF16、batch 1 时报告的生成速度是 680 token/s。Gated DeltaNet 见「Delta rule 家族：DeltaNet、Gated DeltaNet 与 KDA」那一页。

      **追问：循环深度的模型和 diffusion 语言模型有什么关系？** 2510.14961 给循环深度的 Transformer 设计了一个 diffusion forcing 式的采样器：不等一个位置的循环收敛，就先从中间状态解出草稿、往后推进一个位置，下一次前向同时细化前面几个位置的草稿。模型照旧是因果的，信息仍然从左往右传，FLOPs 并没有降下来，只是更好地用上了 GPU 的并行。在 3.5B 的 `Huginn-0125` 上不用调参，batch 1、`A100-40GB` 上比固定 32 次循环的自回归采样快 4.4 到 4.8 倍（GSM8K、MATH-500、HumanEval、`MBPP`），HumanEval 的准确率低 2.44 个百分点。摘要说这类模型可以自然地看成很强的连续（但仍是因果的）diffusion 语言模型，结论一节是用问句提出的。`Huginn-0125` 见「Latent reasoning：连续思维与循环深度」那一页。
  - id: dlm-impl
    type: 手撕
    q: 用 PyTorch 写 masked diffusion 的前向过程（遮住 token）、训练损失和低置信度重遮的采样器（可选 block 模式），并说明怎样测试。
    a: |
      完整代码和测试见本页「手撕」一节。关键几行：

      ```python
      masked = torch.rand(x0.shape, generator=generator) < t[:, None]
      ce = torch.where(masked, ce, 0.0)                              # 没遮住的位置不算
      return (ce.sum(dim=1) / (t * x0.shape[1])).mean()              # 除以 t·L
      conf = torch.where(x[s:e] == mask_id, conf, -math.inf)         # 揭开的不再竞争
      keep = conf.topk(commit_count(k, per_block, block)).indices
      ```

      要点：

      - **遮住**：每个 token 各自和 $t$ 比一个均匀随机数，用 `torch.where` 换成 `mask_id`，同时返回遮住了哪些位置（算损失要用）。
      - **损失**：逐位置的交叉熵用 `torch.where` 把没遮住的位置设成 0，每条序列除以 $t \cdot L$（LLaDA 算法 1）。除以被遮住的个数就丢掉了 $1/t$ 的权重。
      - **采样**：每一轮一次前向，置信度取预测 token 的概率（softmax 的最大值）；已经揭开的位置置信度设成 $-\infty$，不再参加竞争；第 $k$ 轮留下置信度最高的 $\lfloor Lk/N \rfloor - \lfloor L(k-1)/N \rfloor$ 个，其余位置这一轮的预测丢掉。LLaDA 算法 5 第 15 行的注释照字面读是「置信度最低的 $n_{\mathrm{un}}$ 个位置重新遮住」，和正文对不上；按正文实现，留下置信度最高的 $n_{\mathrm{un}}$ 个。
      - **block 模式**：只把当前块为止的序列喂给模型，只在当前块里选；块长要整除回答长度，步数要整除块数。
      - **测试**：$t = 1$ 时全部遮住，$t = 0$ 时都不遮；遮住的比例接近 $t$；改没遮住位置的 logits，损失不变；同一组被遮住的位置，$t$ 减半损失加倍；每轮揭开的个数加起来正好是 $L$（$L = 10$、$N = 4$ 是 2、3、2、3）；知道原文的模型能恢复原文；和本页图里的玩具用同一张置信度表，揭开同样的位置；揭开的 token 以后不变；block 模式每次喂进去的长度是提示加 4、4、8、8，第 1 块揭开以后不变。
related: []
papers:
  - { title: "Structured Denoising Diffusion Models in Discrete State-Spaces", arxiv: "2107.03006", year: 2021 }
  - { title: "Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution", arxiv: "2310.16834", year: 2023 }
  - { title: "Simple and Effective Masked Diffusion Language Models", arxiv: "2406.07524", year: 2024 }
  - { title: "Large Language Diffusion Models", arxiv: "2502.09992", year: 2025 }
  - { title: "Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models", arxiv: "2503.09573", year: 2025 }
  - { title: "Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding", arxiv: "2505.22618", year: 2025 }
  - { title: "Diffusion Beats Autoregressive in Data-Constrained Settings", arxiv: "2507.15857", year: 2025 }
  - { title: "LLaDA-MoE: A Sparse MoE Diffusion Language Model", arxiv: "2509.24389", year: 2025 }
  - { title: "Efficient Parallel Samplers for Recurrent-Depth Models and Their Connection to Diffusion Language Models", arxiv: "2510.14961", year: 2025 }
  - { title: "Scaling Beyond Masked Diffusion Language Models", arxiv: "2602.15014", year: 2026 }
  - { title: "Sumi: Open Uniform Diffusion Language Model from Scratch", arxiv: "2606.19005", year: 2026 }
  - { title: "Improved Large Language Diffusion Models", arxiv: "2606.25331", year: 2026 }
  - { title: "Nemotron-Labs-TwoTower: Diffusion Language Modeling with Pretrained Autoregressive Context", arxiv: "2606.26493", year: 2026 }
  - { title: "Clover-35B-A3B-Preview Technical Report", arxiv: "2611.24636", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import RemaskStepper from '@/components/viz/RemaskStepper';

## 直觉

自回归模型从左到右一次生成一个 token，每个 token 只看前面的。diffusion 语言模型换一种生成方式：先放一段全是 `[MASK]` 的回答，模型一次前向同时猜所有被遮住的位置，每一轮只留下最有把握的几个、其余重新遮住，几轮以后全部揭开。训练时反过来：把一段文本随机遮住一部分（比例在 0 到 1 之间随机取），让模型猜被遮住的 token。模型的 attention 不加因果 mask，每个位置都看得到整段（因果 mask 见「SDPA 与 causal mask」那一页）。

<mark>masked diffusion 语言模型训练时随机遮住一部分 token，只在被遮住的位置算交叉熵并乘上 $1/t$；生成时每一轮同时预测所有被遮住的位置，留下置信度最高的几个，揭开的 token 以后不再改。</mark>

## 图示

<RemaskStepper client:visible />

电脑上把鼠标移到预测的那一行、揭开的格子、第 5 步的块括号或下面的读数上（手机上点一下），同一种东西和「手撕」里算它的一行一起高亮。

示意：置信度是一张固定的表，玩具模型只看回答里已经揭开了几个 token；回答长 8 个 token、去噪 4 轮，每轮揭开 2 个。真实的模型每一轮都以已经揭开的 token 为条件重新预测：图里第 1 轮位置 2 猜成「今」、把握很低，被重新遮住，第 2 轮有了「我」「。」以后预测成了「明」。

## 推导

**前向过程。** 时间 $t$ 从 0 走到 1，每个 token 各自以概率 $t$ 变成 `[MASK]`，变成 `[MASK]` 的不再变回来（LLaDA 附录 A.1 式 8）：

$$
q(x_t^i \mid x_0^i) = \begin{cases} 1 - t, & x_t^i = x_0^i \\ t, & x_t^i = \mathrm{M} \end{cases}
$$

$\mathrm{M}$ 是 `[MASK]`。LLaDA 说取成线性，是假设文本里的信息平均和 token 数成正比。

**训练目标。** LLaDA（2502.09992）式 3：

$$
\begin{aligned}
\mathcal{L}(\theta) = -\mathbb{E}_{t, x_0, x_t}\Big[ & \frac{1}{t} \sum_{i=1}^{L} \mathbf{1}[x_t^i = \mathrm{M}] \\
& \cdot \log p_\theta(x_0^i \mid x_t) \Big]
\end{aligned}
$$

$t$ 在 $[0, 1]$ 上均匀地取（算法 1 写的是 $(0, 1]$），$L$ 是序列长度，模型是不带因果 mask 的 Transformer。LLaDA 引用 2406.07524 等三篇的证明：$\mathcal{L}(\theta)$ 是负对数似然的上界。SFT 时只遮回答、提示不动；补在回答后面的结束符也算回答的一部分，同样会被遮住、参加训练。

**采样。** 生成长度和步数 $N$ 都是事先定的超参数。从全是 `[MASK]` 的回答开始，时间从 $t$ 走到 $s = t - 1/N$ 时，把提示和当前的回答一起喂进去，同时预测所有被遮住的位置（取概率最大的 token），再按某种规则把一部分重新遮住，使 $s$ 时揭开 $\lfloor L(1 - s) \rfloor$ 个（2502.09992 §2.4、算法 4 和 5）。已经揭开的 token 不会被重新遮住。LLaDA 说按原理重遮应该是随机的，也试了低置信度重遮：置信度低的重新遮住，和 `MaskGIT` 的做法一样。v3 表 9（Base，回答长度和步数都是 256）里随机重遮在 GSM8K 上是 21.3，低置信度重遮是 70.0。论文推测低置信度重遮的作用类似自回归模型默认用的退火采样。

**LLaDA 的规模。** LLaDA 8B 是 32 层、隐藏维度 4096 的 Transformer，32 个 query head、32 个 KV head（普通的 MHA），不加因果 mask；从头预训练 2.3T token（序列长 4096），用了 0.13M 个 H800 GPU 小时，再用 450 万对数据做 SFT（100 万对人工标注、350 万对合成），没有做 RL。v3 和 v1 的说法不一样：v3 的摘要说它和自建的自回归基线「表现相当」（v1 写的是超过），Instruct 的主要结果改成整段去噪（GSM8K 69.4），v1 用的是分块的半自回归重遮（78.6）。2509.24389（LLaDA-MoE）把它换成 MoE：7B 非嵌入参数、1.4B 激活，64 个 expert 选 8 个，预训练约 20T token（MoE 见「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页）。

**block diffusion。** 把长 $L$ 的序列切成 $B$ 块、每块长 $L'$，块和块之间按自回归分解，每一块用 diffusion 建模（2503.09573 式 4）：

$$
\log p_\theta(x) = \sum_{b=1}^{B} \log p_\theta\big(x^b \mid x^{<b}\big)
$$

一个 Transformer 服务所有的块，attention 用块级因果的 mask：第 $b$ 块的 token 看第 1 到第 $b$ 块。生成时一块一块地来，前面块的 K、V 像自回归那样缓存；块内可以并行地揭开，生成的长度也不再受训练长度限制。$L' = 1$ 时训练目标在期望上等于自回归的负对数似然，$L' = L$ 就是普通的 masked diffusion。训练时每一块都要过两遍模型，一遍是加噪的块（算损失），一遍是干净的块（给后面的块当上下文）；论文把两者拼成一个长 $2L$ 的输入、配一个专门的 attention mask，一次前向算完，比分两遍快 20% 到 25%。结果（110M 参数）：OpenWebText 上训 524B token，块长 4、8、16 的困惑度上界是 20.73、21.68、22.27，普通的 masked diffusion 是 22.98，自回归是 17.54。论文说这是 diffusion 模型里最好的结果，离自回归还有距离。

<Callout type="warn">
「重遮」只把这一轮刚预测出来、还没揭开的位置放回 `[MASK]`；已经揭开的 token 以后不再改（LLaDA 算法 4、5，2503.09573 附录 C.5 也是这样）。所以 masked diffusion 揭开以后改不了错，第 1 轮就揭开的 token 只能靠置信度把关。能反复修改同一个位置的是 uniform-state 的离散扩散（本页「面试追问」一节的 `dlm-objective`）。
</Callout>

## 手撕

下面用 PyTorch 写 masked diffusion 的三个部件：前向过程（遮住 token）、训练损失（只在被遮住的位置算交叉熵，除以 $t \cdot L$）和低置信度重遮的采样器（可选 block 模式）。测试检查：$t = 1$ 时全部遮住；损失只来自被遮住的位置，$t$ 减半时加倍；每轮揭开的个数加起来正好是回答长度；知道原文的模型能恢复原文；揭开的 token 以后不变；block 模式只把当前块为止的序列喂给模型，揭开的块以后不变；和本页图里的玩具用同一张置信度表，揭开同样的位置。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="architectures/diffusion_lm.py" region="main" />
````

写法上的几点（Global Constraints 之外的）：
- 正文不写 `dLLM`、`MDLM`（反引号里也不写，完整检查的 `grep -nwE` 会抓）：2406.07524 按编号引用，写「masked diffusion」；2505.22618 的方法名里有 `dLLM`，正文也只写编号，标题照原样留在 `papers` 里。`LM` 没有登记，「diffusion LM」写成「diffusion 语言模型」；`BD3-LM`、`LM1B` 这类带大写缩写的名字放进反引号或者不写。
- LLaDA 的数分版本：v3 的古诗 51.8、45.6（v1、v2 是 48.8、42.4），Instruct 的 GSM8K v3 69.4（整段去噪）、v1 78.6（半自回归）；摘要的「表现相当」是 v3（v1 是「超过」）。2507.15857 的半衰期写 v7 §3.2 正文的 512.85、31.93，括号里另写表 1 第二步拟合的 493.89、31.19（论文自相矛盾时两个都写），不写引言里的「约 15」（那是 Muennighoff 等人对自回归的估计）。2602.15014 的「约 12%」写成「约 16 倍降到约 14 倍」（§3.2.2），不写引言那句「差距在 12% 以内」。
- 2406.07524 原文没有直接写 $1/t$：`dlm-objective` 写明是把 $\alpha_t = 1 - t$ 代进式 12、13 得到的，$1/t$ 的式子归于 LLaDA 式 3。2406.07524 把 $\alpha_t = 1 - t$ 叫 log-linear 调度，页面照它的叫法、写出定义。
- 2505.22618 的 27.6 倍带设置（GSM8K 8-shot、生成长度 1024、一张 A100、batch 1），并写明是和原版 LLaDA 比；2602.15014 的 GSM8K 结果带「GSM8K 专门的 SFT、从左到右一次一个 token」。block diffusion 的困惑度都是上界，`LM1B` 的块长 1 一组带「16B token」。
- 2026 年 6 月以后的四篇（2606.19005、2606.25331、2606.26493、2611.24636）只在 `dlm-objective`、`dlm-vs-ar` 以「**追问」开头的段落里；`Clover-35B-A3B-Preview` 的 680 token/s 带「内部的 agent 负载、一张 `GB300`、BF16、batch 1」，`TwoTower` 写明摘要没有说质量怎样算、吞吐在什么硬件上测，`Sumi` 照摘要写「有竞争力」和「可能是原因之一」。
- 2510.14961 是 `related` 加 `looped-transformers` 的依据（前沿文件 D 节）；本任务只写纯文字，Task 6 在这一段末尾加指向循环 Transformer 那一页的一句。
- 方法名、模型名放进反引号：`D3PM`、`SEDD`、`SUBS`、`BERT`、`MaskGIT`、`Duo`、`Sumi`、`iLLaDA`、`TwoTower`、`Nemotron-3-Nano-30B-A3B`、`Clover-35B-A3B-Preview`、`GPT-4o`、`LLaDA 8B Instruct`、`LLaMA`、`Qwen2.5 7B`、`Huginn-0125`、`A100-40GB`、`GB300`；数据集 `LM1B`、`BBH`、`ARC-Challenge`、`MBPP`、`SWE-bench Verified`。LLaDA 和 Mamba、DeltaNet 一样直接写；`[MASK]` 在正文里放进反引号（`MASK` 是全大写）。
- 记号：遮住比例 $t$（LLaDA 的记号），序列长度或回答长度 $L$，步数 $N$，第 $k$ 步，提示长度 $P$，块长 $L'$、块数 $B$（2503.09573 的记号），`[MASK]` 在公式里写 $\mathrm{M}$。
- 本页没有维度表；推导里 LLaDA 式 3 在 390 上一行放不下，用 `aligned` 拆成两行（`\cdot` 接在第二行开头）。

- [ ] **Step 9: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/diffusion-lm.spec.ts tests/e2e/samples.spec.ts tests/e2e/glossary.spec.ts`
Expected：`60 page(s) built`；`132 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面（Task 2 加的 sparse-attention 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
diffusion-lm 的 `pred`（第 2 步预测的那一行、「前向几次」那一行读数和 `remask_sample` 里算置信度的一行）、`keep`（每一轮揭开的格子、「已揭开」那一行读数和 `remask_sample` 里取 topk 的一行）、`block`（第 5 步两个块的括号、第 3 行读数和 `remask_sample` 里把当前块为止的序列喂给模型的一行）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」那一句，在 `coding/mlp_backprop.py` 前面（Task 2 加的 `architectures/sparse_attention.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`architectures/diffusion_lm.py`（masked diffusion 的前向过程、只在被遮住的位置算交叉熵并除以 t·L 的损失、低置信度重遮的采样器和它的 block 模式，PyTorch；测试检查 t = 1 时全部遮住，损失只来自被遮住的位置、按 1/t 加权，每轮揭开的个数加起来是回答长度，知道原文的模型能恢复原文，揭开的 token 和揭开的块以后不变，并和 diffusion-lm 图里的玩具用同一张置信度表）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  83 passed (83)`、`Tests  599 passed (599)`（本任务不加单元测试）；pytest `399 passed`；`60 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`767 passed`、`11 skipped`（本页的 spec 7 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 77、对比 47、计算 43、开放 52、手撕 39，共 258 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/architectures solutions/architectures | grep -v "/moe"`
Expected：没有输出。

Run: `grep -nwE "LBL|EP|SAE|GDN|HLA|dLLM|MDLM" src/content/topics/architectures/diffusion-lm.mdx src/content/topics/architectures/sparse-attention.mdx | grep -v "{ title:"`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/architectures/diffusion-lm.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`diffusion-lm.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 都在以「**追问」开头的段落里（人工看一遍 `dlm-objective`、`dlm-vs-ar`）。

- [ ] **Step 12: 量公式**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs architectures/diffusion-lm/; done
```

Expected：1280 一行 `tables=[]`（本页没有表格），`displays=5 cut=0 minDisplaySlack=484`；390 一行 `pageOverflow=0 scrollingDisplays=0`。演练时量到的每个公式的余量：推导里的三个（前向过程、LLaDA 式 3、block diffusion 的分解）1280 上 513、484、505px，390 上 103、74、95px；答案里的两个（`dlm-objective` 的加权交叉熵、`dlm-steps` 的揭开个数）1280 上 544、570px，390 上 134、160px。式 3 写成一行时 390 上是 −46px，所以拆成两行。

- [ ] **Step 13: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/architectures/diffusion-lm/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每一步都点一下「下一步 →」：
- 第 1 步：最上面「提示：周末做什么？」，下面一行位置编号 0 到 7，一行 8 个虚线的 `[M]` 格子。读数「已揭开 0 / 8 个 token」「前向 0 次，每次算 8 个回答位置」，下面一行小字以「示意：」开头。
- 第 2 步：多一行「第 1 轮预测」：「我」和「。」是粗的主色描边、字是主色，位置 2 的「今」是警示色的虚线框和字，其余是细的主色描边；每格下面一个置信度（0.62 … 0.90），「我」「。」「今」的置信度加粗、带颜色。
- 第 3 步：再多一行「第 1 轮后」，「我」「。」是主色底，其余 6 格是 `[M]`。第 4 步换成 4 行（第 1 到第 4 轮后），每一行这一轮揭开的 2 格是主色底，以前揭开的是淡的主色底。第 5 步：位置编号换成两个括号「块 1（KV 缓存）」「块 2」，前两行的右边 4 格是虚线的空格子；读数多一行「块 1 揭开以后固定……」，「下一步 →」变灰。
- 每一步的标题和说明在图下面，第 5 步的说明里有 2503.09573。行名、括号上的字都不出板、不压格子；390 上图缩到整宽，格子里的字仍然看得清。
- 第 5 步把鼠标移到「手撕」的 `logits = model(x[:e])` 一行（手机上点一下）：块括号和读数的第 3 行高亮，其余变淡；移到 `keep = …` 一行：4 行里揭开的格子和「已揭开」那一行。
- `dlm-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。推导一节的式 3 是两行，没有被截断；页尾的警示框（「重遮」只放回还没揭开的位置）在暗色主题下看得清。
- 模块页 `/architectures/` 有九张卡片，本页排第九，写「5 道面试题 · 含手撕」。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 14: 提交**

```bash
git add solutions/architectures/diffusion_lm.py solutions/architectures/test_diffusion_lm.py tests/e2e/diffusion-lm.spec.ts src/content/topics/architectures/diffusion-lm.mdx README.md
git commit -m "feat: diffusion-lm topic, the ninth page of the architectures module, with the masking forward process, the 1/t-weighted masked cross-entropy and a low-confidence remasking sampler with a block mode in PyTorch, tests and E2E"
```

---

### Task 5: looped-transformers 的图（`LoopDepthPanel`）

**推荐模型：** standard（格子按规则算；MoR 的深度由一张固定的打分表按层级 top-k 挑出）

**Files:**
- Create: `src/lib/looped.ts`、`src/components/viz/LoopDepthPanel.tsx`、`tests/unit/looped.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `lpx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Board`（`width`、`height`、`label`、`framed`）；页面里放进 `Compare` / `ComparePanel`（Task 6）。
- Produces：
  - `src/lib/looped.ts`：`LpKind = 'dense' | 'loop' | 'mor'`、`LP_KINDS`、`LP_T = 6`（token 数）、`LP_BLOCK = 2`（循环块的层数）、`LP_R = 3`（走几遍）、`LP_ROWS = 8`（等效深度：前段 1 层 + 3 遍 × 2 层 + 后段 1 层）、`LP_CAPS = [6, 4, 2]`（MoR 每一遍留下几个 token）、`LP_SCORES`（3 × 6 的 router 打分，sigmoid 以后）、`lpDepths(scores?, caps?)`（每个 token 走几遍：`[3, 1, 2, 3, 2, 1]`）、`passOf(r)`、`rowLabel(kind, r)`、`LpCell = 'layer' | 'pre' | 'post' | 'shared' | 'exit'`、`cellOf(kind, r, t)`、`uniqueLayers(kind)`、`tokenLayers(kind)`、`layerCount(kind)`、`kvEntries(kind)`；几何 `LP`、`lpX`、`lpY`。
  - `src/components/viz/LoopDepthPanel.tsx`：默认导出 `LoopDepthPanel({ kind })`，静态（不加 `client:` 指令）。最上面一行 `g.lpx__head` 是每个 token 过几层（MoR 面板写 `data-hl="route"`）；左边 8 个 `text.lpx__rowlabel`；每类格子画在自己的 `g.lpx__g.lpx__g--<cell>` 里，`shared`（循环块）和 `exit`（MoR 退出以后跳过的遍）写同名的 `data-hl`；每个格子是 `rect.lpx__cell.lpx__cell--<cell>`，带 `data-r`、`data-t`（从 0 起）。循环和 MoR 面板右边有 3 个 `g.lpx__pass`（「第 s 遍」的括号）。读数 `p.lpx__row` 四行：`b[data-v="unique"]` 独立的层；`[data-v="depth"]` 每个 token 过几层（MoR 那一行写 `data-hl="route"`）；`b[data-v="compute"]` 层计算的次数；第四行 `data-hl="kv"`、`b[data-v="kv"]` 是 KV 存几份。
  - 联动 key：`shared`、`exit`、`route`、`kv`，Task 6 的 `looped_transformers.py` 用 `shared`、`exit`、`route`，`kv` 连着维度表的 KV 一列。
  - 读数：独立的层 8、4、4；每个 token 过 8 层、8 层、4 到 8 层；层计算 48、48、36 次；KV 48、48、36 份。Task 6 的 pytest 用同一张打分表（`SCORES`）锁定深度 `[3, 1, 2, 3, 2, 1]`。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/looped.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import LoopDepthPanel from '../../src/components/viz/LoopDepthPanel';
import { cellOf, kvEntries, layerCount, LP, LP_CAPS, LP_KINDS, LP_ROWS, LP_SCORES, LP_T, lpDepths, lpX, lpY, passOf, rowLabel, tokenLayers, uniqueLayers } from '../../src/lib/looped';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('looped data', () => {
  it('the router keeps 6, 4, 2 tokens and only re-scores the ones it kept last time', () => {
    expect(LP_CAPS).toEqual([6, 4, 2]);
    expect(lpDepths()).toEqual([3, 1, 2, 3, 2, 1]);
    // 第 3 遍 token 5 的打分最高，可它第 2 遍已经退出，不能回来
    expect(LP_SCORES[2][5]).toBeGreaterThan(Math.max(...LP_SCORES[2].slice(0, 5)));
    const d = lpDepths();
    for (let t = 0; t < LP_T; t++) expect(d[t]).toBeGreaterThanOrEqual(1);
    expect([1, 2, 3].map((k) => d.filter((x) => x >= k).length)).toEqual(LP_CAPS);
  });
  it('rows: prelude, the 2-layer block three times, coda; the standard model has 8 different layers', () => {
    expect(LP_ROWS).toBe(8);
    expect(Array.from({ length: LP_ROWS }, (_, r) => rowLabel('dense', r))).toEqual(['L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'L7', 'L8']);
    expect(Array.from({ length: LP_ROWS }, (_, r) => rowLabel('loop', r))).toEqual(['前段', '块 1', '块 2', '块 1', '块 2', '块 1', '块 2', '后段']);
    expect(Array.from({ length: LP_ROWS }, (_, r) => passOf(r))).toEqual([0, 1, 1, 2, 2, 3, 3, 0]);
  });
  it('cells: MoR skips the passes after a token exits, the other two never skip', () => {
    for (let r = 0; r < LP_ROWS; r++) for (let t = 0; t < LP_T; t++) expect(cellOf('dense', r, t)).toBe('layer');
    expect([0, 1, 7].map((r) => cellOf('loop', r, 0))).toEqual(['pre', 'shared', 'post']);
    expect(Array.from({ length: LP_ROWS }, (_, r) => cellOf('mor', r, 1))).toEqual(['pre', 'shared', 'shared', 'exit', 'exit', 'exit', 'exit', 'post']);
    expect(Array.from({ length: LP_ROWS }, (_, r) => cellOf('mor', r, 2))).toEqual(['pre', 'shared', 'shared', 'shared', 'shared', 'exit', 'exit', 'post']);
    expect(cellOf('mor', 6, 0)).toBe('shared');
  });
  it('readouts: 8, 4, 4 distinct layers; 48, 48, 36 layer passes; KV entries follow the passes', () => {
    expect(LP_KINDS.map(uniqueLayers)).toEqual([8, 4, 4]);
    expect(LP_KINDS.map((k) => tokenLayers(k))).toEqual([[8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8], [8, 4, 6, 8, 6, 4]]);
    expect(LP_KINDS.map(layerCount)).toEqual([48, 48, 36]);
    expect(LP_KINDS.map(kvEntries)).toEqual([48, 48, 36]);
    // 只看循环块：MoR 的 KV 是 2 × (6 + 4 + 2) = 24，循环块 × 3 是 36，比例 (3 + 1)/(2 · 3)
    expect((kvEntries('mor') - 12) / (kvEntries('loop') - 12)).toBeCloseTo(4 / 6, 12);
  });
  it('the geometry fits: header, 8 rows and the pass labels inside the board', () => {
    expect(lpX(LP_T - 1) + LP.CW).toBe(LP.X0 + 99);
    expect(LP.X0 + 99 + LP.BR_GAP).toBe(LP.BR_X);
    expect(LP.BR_X + 4 + 34).toBeLessThanOrEqual(LP.W);
    expect(LP.HEAD_Y).toBeLessThan(LP.Y0);
    expect(lpY(LP_ROWS - 1) + LP.CH).toBeLessThanOrEqual(LP.H - 4);
  });
});

describe('LoopDepthPanel', () => {
  it('standard: 48 independent layer cells, no shared block, no pass brackets', () => {
    const out = renderToStaticMarkup(<LoopDepthPanel kind="dense" />);
    expect(out).toContain('<div class="lpx" data-lpx="dense">');
    expect(count(out, /class="lpx__cell lpx__cell--layer"/g)).toBe(48);
    expect(out).not.toContain('data-hl="shared"');
    expect(out).not.toContain('lpx__pass');
    expect(count(out, /class="lpx__rowlabel"/g)).toBe(8);
    expect(out).toContain('<p class="lpx__row">独立的层 <b data-v="unique">8</b></p>');
    expect(out).toContain('<p class="lpx__row" data-v="depth">每个 token 过 <b>8</b> 层</p>');
    expect(out).toContain('<p class="lpx__row">层计算 <b data-v="compute">48</b> 次</p>');
    expect(out).toContain('<p class="lpx__row" data-hl="kv">KV 存 <b data-v="kv">48</b> 份</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('looped: one block drawn three times under shared, with three pass brackets', () => {
    const out = renderToStaticMarkup(<LoopDepthPanel kind="loop" />);
    expect(out).toContain('<g class="lpx__g lpx__g--shared" data-hl="shared">');
    expect(count(out, /class="lpx__cell lpx__cell--shared"/g)).toBe(36);
    expect(count(out, /class="lpx__cell lpx__cell--pre"/g)).toBe(6);
    expect(count(out, /class="lpx__cell lpx__cell--post"/g)).toBe(6);
    expect(count(out, /class="lpx__pass"/g)).toBe(3);
    expect(out).toContain('第 3 遍');
    expect(out).not.toContain('data-hl="route"');
    expect(out).toContain('<b data-v="unique">4</b>');
    expect(out).toContain('<b data-v="kv">48</b>');
    expect(out).not.toContain('<!-- -->');
  });
  it('MoR: router depths in the header, skipped cells after exit, fewer passes and KV entries', () => {
    const out = renderToStaticMarkup(<LoopDepthPanel kind="mor" />);
    expect(out).toContain('<g class="lpx__head" data-hl="route">');
    expect(count(out, /class="lpx__cell lpx__cell--shared"/g)).toBe(24);
    expect(count(out, /class="lpx__cell lpx__cell--exit"/g)).toBe(12);
    expect(out).toContain('<g class="lpx__g lpx__g--exit" data-hl="exit">');
    expect(out).toContain(`<rect class="lpx__cell lpx__cell--exit" data-r="3" data-t="1" x="${lpX(1)}" y="${lpY(3)}"`);
    expect(out).toContain('<p class="lpx__row" data-v="depth" data-hl="route">每个 token 过 <b>4</b> 到 <b>8</b> 层</p>');
    expect(out).toContain('<b data-v="compute">36</b>');
    expect(out).toContain('<b data-v="kv">36</b>');
    expect(out).not.toContain('<!-- -->');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/looped.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/LoopDepthPanel'`。

- [ ] **Step 3: 数据和几何**

新建 `src/lib/looped.ts`：

```ts
/**
 * looped-transformers「图示」：6 个 token 走过同样的等效深度 8 层，三种结构各用几组独立的权重、每个 token 过几层、KV 存几份。
 * 标准 8 层：8 个不同的层。循环：前段 1 层、2 层的循环块走 3 遍、后段 1 层（1 + 3 × 2 + 1 = 8），只有 4 个独立的层。
 * MoR：同样 4 个独立的层，循环块的每一遍前有一个 router 给 token 打分，按容量 6、4、2 只留下打分最高的 token（expert choice），
 * 而且只在上一遍留下的 token 里挑（层级筛选），没被留下的 token 跳过剩下的遍数，直接去后段。
 * 一个 token 每过一层就存一份 K、V：循环模型每一遍各存一份（Ouro 的默认做法），MoR 只为走到这一遍的 token 存（recursion-wise caching）。
 * 和 solutions/architectures/looped_transformers.py 的 mor_forward 用同一张打分表，挑出的深度一样（3、1、2、3、2、1）。
 * 示意：打分是随手取的，层数、遍数和容量都取得很小。
 */

export type LpKind = 'dense' | 'loop' | 'mor';
export const LP_KINDS: readonly LpKind[] = ['dense', 'loop', 'mor'];

/** token 数、循环块的层数、走几遍、等效深度（前段 1 层 + 3 遍 × 2 层 + 后段 1 层） */
export const LP_T = 6;
export const LP_BLOCK = 2;
export const LP_R = 3;
export const LP_ROWS = 1 + LP_R * LP_BLOCK + 1;
/** MoR 每一遍留下几个 token（MoR 论文 N_r = 3 时是全部、2/3、1/3） */
export const LP_CAPS: readonly number[] = [6, 4, 2];

/** router 打分（sigmoid 以后，示意）：第 s 行是第 s + 1 遍；第 3 遍 token 5 打分最高，可它第 2 遍已经退出 */
export const LP_SCORES: readonly (readonly number[])[] = [
  [0.8, 0.3, 0.6, 0.9, 0.7, 0.4],
  [0.85, 0.2, 0.55, 0.8, 0.6, 0.35],
  [0.9, 0.3, 0.4, 0.75, 0.5, 0.95],
];

/** 每个 token 走几遍循环块：每一遍只在上一遍留下的 token 里按打分取前 LP_CAPS[s] 个 */
export function lpDepths(scores: readonly (readonly number[])[] = LP_SCORES, caps: readonly number[] = LP_CAPS): number[] {
  const depth = new Array<number>(LP_T).fill(0);
  let alive = Array.from({ length: LP_T }, (_, t) => t);
  caps.forEach((k, s) => {
    alive = [...alive].sort((a, b) => scores[s][b] - scores[s][a]).slice(0, k);
    for (const t of alive) depth[t] += 1;
  });
  return depth;
}

/** 第 r 行属于循环块的第几遍（前段、后段和标准模型记 0） */
export function passOf(r: number): number {
  if (r === 0 || r === LP_ROWS - 1) return 0;
  return Math.floor((r - 1) / LP_BLOCK) + 1;
}

/** 行左边的名字：标准模型是 L1 到 L8；循环和 MoR 是前段、块 1、块 2（每一遍都是同一组）、后段 */
export function rowLabel(kind: LpKind, r: number): string {
  if (kind === 'dense') return `L${r + 1}`;
  if (r === 0) return '前段';
  if (r === LP_ROWS - 1) return '后段';
  return `块 ${((r - 1) % LP_BLOCK) + 1}`;
}

/** 一个格子：layer 标准模型的层、pre 前段、post 后段、shared 循环块、exit MoR 里 token 退出以后跳过的遍 */
export type LpCell = 'layer' | 'pre' | 'post' | 'shared' | 'exit';

export function cellOf(kind: LpKind, r: number, t: number): LpCell {
  if (kind === 'dense') return 'layer';
  if (r === 0) return 'pre';
  if (r === LP_ROWS - 1) return 'post';
  if (kind === 'mor' && passOf(r) > lpDepths()[t]) return 'exit';
  return 'shared';
}

/** 独立的层（几组权重） */
export function uniqueLayers(kind: LpKind): number {
  return kind === 'dense' ? LP_ROWS : 2 + LP_BLOCK;
}

/** 每个 token 过几层 */
export function tokenLayers(kind: LpKind): number[] {
  const d = lpDepths();
  return Array.from({ length: LP_T }, (_, t) => (kind === 'mor' ? 2 + LP_BLOCK * d[t] : LP_ROWS));
}

/** 层计算的总次数（每个 token 过一层算一次） */
export function layerCount(kind: LpKind): number {
  return tokenLayers(kind).reduce((a, b) => a + b, 0);
}

/** KV 存几份：一个 token 每过一层存一份；跳过的遍不存 */
export function kvEntries(kind: LpKind): number {
  let n = 0;
  for (let r = 0; r < LP_ROWS; r++) for (let t = 0; t < LP_T; t++) if (cellOf(kind, r, t) !== 'exit') n += 1;
  return n;
}

/** 几何（SVG 坐标）：最上面一行是每个 token 过几层，下面 8 行是层，右边是「第几遍」的括号 */
export const LP = {
  W: 176,
  X0: 30,
  CW: 14,
  G: 3,
  HEAD_Y: 9,
  Y0: 14,
  CH: 11,
  RG: 3,
  BR_GAP: 4,
  BR_X: 133,
  H: 128,
} as const;
export const lpX = (t: number): number => LP.X0 + t * (LP.CW + LP.G);
export const lpY = (r: number): number => LP.Y0 + r * (LP.CH + LP.RG);
```

打分表（`LP_SCORES`）是计划作者挑的，改的时候要同时看三件事：每一遍要比较的打分两两不同（没有并列）；第 2 遍留下的 4 个是 token 0、2、3、4；第 3 遍 token 5 的打分最高（0.95），可它第 2 遍已经退出，层级筛选不让它回来，留下的是 token 0、3。要是代码在所有 token 里挑，第 3 遍会选中 token 5，测试抓得住（Step 7 第 1 条）。Task 6 的 pytest 用同一张表（`SCORES`）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/LoopDepthPanel.tsx`：

```tsx
import { cellOf, kvEntries, layerCount, LP, LP_BLOCK, LP_R, LP_ROWS, LP_T, lpX, lpY, rowLabel, tokenLayers, uniqueLayers, type LpCell, type LpKind } from '../../lib/looped';
import { Board } from './primitives/Board';

interface Props {
  kind: LpKind;
}

const LABEL: Record<LpKind, string> = {
  dense: `标准 8 层：${LP_T} 个 token 各过 8 个不同的层，层计算 ${layerCount('dense')} 次，KV 存 ${kvEntries('dense')} 份`,
  loop: `循环：前段 1 层、${LP_BLOCK} 层的循环块走 ${LP_R} 遍、后段 1 层，只有 ${uniqueLayers('loop')} 个独立的层，每个 token 仍过 8 层，KV 每一遍各存一份，共 ${kvEntries('loop')} 份`,
  mor: `MoR：同样 ${uniqueLayers('mor')} 个独立的层，router 每一遍只留下打分最高的 6、4、2 个 token，每个 token 过 4 到 8 层，层计算 ${layerCount('mor')} 次，KV 只为走到这一遍的 token 存，共 ${kvEntries('mor')} 份`,
};

/** 每一类格子画在自己的 g 里；能联动的写上 data-hl */
const GROUPS: { cell: LpCell; hl?: string }[] = [
  { cell: 'layer' },
  { cell: 'pre' },
  { cell: 'post' },
  { cell: 'shared', hl: 'shared' },
  { cell: 'exit', hl: 'exit' },
];

/**
 * looped-transformers 页 Compare 面板（静态）：列是 6 个 token，行是从上往下走的 8 层，最上面一行是每个 token 过几层。
 * 紫色是独立的层，主色是循环块（同一组权重，每一遍都用它），灰色虚线是 MoR 里 token 退出以后跳过的遍。
 * 联动 key：shared（循环块的格子 ↔ looped_transformers.py 里调用循环块的一行）；exit（跳过的格子 ↔ 没选中的 token 状态不变的一行）；
 * route（MoR 每个 token 过几层的那一行和读数 ↔ router 挑 token 的一行）；kv（三个面板「KV 存几份」那一行 ↔ 维度表的 KV 一列）。
 */
export default function LoopDepthPanel({ kind }: Props) {
  const cells = Array.from({ length: LP_ROWS * LP_T }, (_, n) => ({ r: Math.floor(n / LP_T), t: n % LP_T }));
  const layers = tokenLayers(kind);
  const passes = kind === 'dense' ? [] : Array.from({ length: LP_R }, (_, s) => s + 1);
  return (
    <div className="lpx" data-lpx={kind}>
      <Board width={LP.W} height={LP.H} label={LABEL[kind]} framed={false}>
        <g className="lpx__head" data-hl={kind === 'mor' ? 'route' : undefined}>
          <text x={LP.X0 - 4} y={LP.HEAD_Y} textAnchor="end">
            层数
          </text>
          {layers.map((n, t) => (
            <text key={t} x={lpX(t) + LP.CW / 2} y={LP.HEAD_Y} textAnchor="middle">
              {String(n)}
            </text>
          ))}
        </g>
        {Array.from({ length: LP_ROWS }, (_, r) => (
          <text key={r} className="lpx__rowlabel" x={LP.X0 - 4} y={lpY(r) + LP.CH - 2.5} textAnchor="end">
            {rowLabel(kind, r)}
          </text>
        ))}
        {GROUPS.map(({ cell, hl }) => {
          const own = cells.filter((c) => cellOf(kind, c.r, c.t) === cell);
          if (own.length === 0) return null;
          return (
            <g key={cell} className={`lpx__g lpx__g--${cell}`} data-hl={hl}>
              {own.map((c) => (
                <rect key={`${c.r}-${c.t}`} className={`lpx__cell lpx__cell--${cell}`} data-r={c.r} data-t={c.t} x={lpX(c.t)} y={lpY(c.r)} width={LP.CW} height={LP.CH} />
              ))}
            </g>
          );
        })}
        {passes.map((s) => {
          const y1 = lpY(1 + (s - 1) * LP_BLOCK);
          const y2 = lpY(s * LP_BLOCK) + LP.CH;
          return (
            <g key={s} className="lpx__pass">
              <path d={`M${LP.BR_X} ${y1}h3V${y2}h-3`} />
              <text x={LP.BR_X + 6} y={(y1 + y2) / 2 + 3}>{`第 ${s} 遍`}</text>
            </g>
          );
        })}
      </Board>
      <div className="lpx__read mono">
        <p className="lpx__row">
          {'独立的层 '}
          <b data-v="unique">{String(uniqueLayers(kind))}</b>
        </p>
        {kind === 'mor' ? (
          <p className="lpx__row" data-v="depth" data-hl="route">
            {'每个 token 过 '}
            <b>{String(Math.min(...layers))}</b>
            {' 到 '}
            <b>{String(Math.max(...layers))}</b>
            {' 层'}
          </p>
        ) : (
          <p className="lpx__row" data-v="depth">
            {'每个 token 过 '}
            <b>{String(layers[0])}</b>
            {' 层'}
          </p>
        )}
        <p className="lpx__row">
          {'层计算 '}
          <b data-v="compute">{String(layerCount(kind))}</b>
          {' 次'}
        </p>
        <p className="lpx__row" data-hl="kv">
          {'KV 存 '}
          <b data-v="kv">{String(kvEntries(kind))}</b>
          {' 份'}
        </p>
      </div>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/looped.test.tsx`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- LoopDepthPanel（looped-transformers 的 Compare 面板：标准 8 层、循环块 × 3、MoR 逐 token 深度） ---------- */
.cmp:has(.lpx) .cmp__panels { grid-auto-columns: minmax(0, 1fr); gap: 8px; }
.cmp:has(.lpx) .cmp__arrow { display: none; }
.lpx .viz-svg { max-width: 220px; margin: 6px auto 8px; }
.viz-svg .lpx__head text, .viz-svg .lpx__rowlabel, .viz-svg .lpx__pass text { font-size: 8.5px; fill: var(--text-2); }
.lpx__pass path { fill: none; stroke: var(--text-2); stroke-width: 1; }
.lpx__cell--layer, .lpx__cell--pre, .lpx__cell--post { fill: var(--viz-latent); fill-opacity: 0.45; }
.lpx__cell--shared { fill: var(--accent); fill-opacity: 0.85; }
.lpx__cell--exit { fill: var(--surface); stroke: var(--viz-muted); stroke-width: 0.6; stroke-dasharray: 2 1.5; }
.lpx__head[data-hl-on] text { fill: var(--accent); font-weight: 700; }
.lpx__read { margin: 0; font-size: 0.78rem; line-height: 1.7; }
.lpx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.lpx__read b { color: var(--accent); }
.lpx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

照 `SparseMaskPanel` 的写法（`.cmp:has(.spx)`）：三个面板等宽、不画箭头；页面用 `mobile="stack"`，手机上三个面板上下排，箭头也不出现。格子里不写字；行名、表头的数字和「第 s 遍」是 8.5px 的 `--text-2`，在 176 宽的画布里放得下（单元测试的几何一条和 Task 6 的 E2E 都量）。没有虚线的强调色块（D41）：跳过的格子是 `--viz-muted` 的虚线描边，填充用 `--surface`（和面板底色一样）。没有透明的命中层（D48）：格子都是实心的 `rect`，跳过的格子也要指得到（Task 6 的 E2E 指着它），所以不能写 `fill: none`。本计划不加新的文字和背景组合。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/looped.test.tsx`，看到失败后恢复（先 `cp src/lib/looped.ts .superpowers/sdd/7c-logs/looped.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样；第 6 条备份的是组件）：
1. 没有层级筛选，每一遍都在全部 token 里挑：`[...alive].sort((a, b) => scores[s][b] - scores[s][a])` 改成 `Array.from({ length: LP_T }, (_, t) => t).sort((a, b) => scores[s][b] - scores[s][a])`：`2 failed`。
2. 留下打分最低的：`scores[s][b] - scores[s][a]` 改成 `scores[s][a] - scores[s][b]`：`4 failed`。
3. 退出早了一遍：`passOf(r) > lpDepths()[t]` 改成 `passOf(r) >= lpDepths()[t]`：`3 failed`。
4. 跳过的遍也存 KV：`if (cellOf(kind, r, t) !== 'exit') n += 1;` 改成 `n += 1;`：`2 failed`。
5. 每一遍只算 1 层：`2 + LP_BLOCK * d[t]` 改成 `2 + d[t]`：`2 failed`。
6. 跳过的格子不联动：`src/components/viz/LoopDepthPanel.tsx` 里 `{ cell: 'exit', hl: 'exit' }` 改成 `{ cell: 'exit' }`：`1 failed`。

第 1、2 条在 Task 6 的 Python 一侧各有对应的错误（去掉 `torch.where(alive, …)`、`largest=False`），那边的测试也抓得住；第 3、4、5 条是图里的读数；第 6 条 Task 6 的 E2E 也会发现（指着跳过的格子，代码那一行不亮）。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 3 加的 `RemaskStepper` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `LoopDepthPanel`（looped-transformers 的 Compare 面板，静态）：`<LoopDepthPanel kind="dense|loop|mor" />`，列是 6 个 token，行是从上往下走的等效深度 8 层，最上面一行是每个 token 过几层。标准 8 层是 8 个不同的层（紫色）；循环是前段 1 层、2 层的循环块（主色，同一组权重）走 3 遍、后段 1 层，只有 4 个独立的层；MoR 用同样 4 个独立的层，循环块的每一遍只留下 router 打分最高的 6、4、2 个 token，而且只在上一遍留下的 token 里挑，退出的 token 跳过剩下的遍（灰色虚线），每个 token 过 8、4、6、8、6、4 层。读数是独立的层（8、4、4）、每个 token 过几层、层计算的次数和 KV 存几份（都是 48、48、36；循环每一遍各存一份 KV，MoR 只为走到这一遍的 token 存）。联动 key：`shared`（循环块的格子）、`exit`（跳过的格子）、`route`（MoR 每个 token 过几层的那一行和读数）、`kv`（「KV 存几份」那一行）。打分表、数据和几何在 `src/lib/looped.ts`，和 `solutions/architectures/looped_transformers.py` 的 `mor_forward` 用同一张打分表、挑出的深度一样。三个面板不是演变关系，不画箭头（`viz.css` 的 `.cmp:has(.lpx)`）。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `lpx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  84 passed (84)`、`Tests  607 passed (607)`；pytest `399 passed`；`60 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`767 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/looped.ts src/components/viz/LoopDepthPanel.tsx tests/unit/looped.test.tsx src/styles/viz.css README.md
git commit -m "feat: LoopDepthPanel for looped-transformers (6 tokens through the same 8-layer depth: a standard 8-layer stack, a prelude, a 2-layer block looped 3 times and a coda, and MoR where a router keeps 6, 4 and 2 tokens per pass and exited tokens skip the rest; distinct layers, layer passes and KV entries)"
```

---

### Task 6: looped-transformers 知识点（MoR 前向的 PyTorch 解法 + 页面 + E2E + 反向链接），architectures 模块的第十页

**推荐模型：** standard（内容照抄；已有的页只加一句指针和 `related`）

**Files:**
- Create: `solutions/architectures/looped_transformers.py`、`solutions/architectures/test_looped_transformers.py`、`tests/e2e/looped-transformers.spec.ts`、`src/content/topics/architectures/looped-transformers.mdx`
- Modify: `src/content/topics/reasoning/latent-reasoning.mdx`（「循环深度」一条末尾一句指针；`related`）、`src/content/topics/architectures/diffusion-lm.mdx`（`dlm-vs-ar` 里 2510.14961 那段末尾一句指针；`related`）、`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`（第 43 行）、`src/content/modules.yaml`（`architectures` 的描述）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 5 的 `LoopDepthPanel`（静态，`kind="dense|loop|mor"`）和它的联动 key `shared`、`exit`、`route`、`kv`；Task 5 的打分表（pytest 里的 `SCORES` 就是 `LP_SCORES`）；`Compare` / `ComparePanel`。
- Produces：
  - `mor_forward(prelude, block, coda, router, x, capacities)`：`x` 是 `(T, d)` 的一段序列，`prelude`、`block`、`coda` 吃 `(n, d)`、吐 `(n, d)`，`router` 吃 `(T, d)`、吐 `(T, 1)` 的 logit，`capacities` 是每一遍留下几个 token（逐步不增，否则 `ValueError`）；返回后段的输出和每个 token 走了几遍（`(T,)` 的 long）。
  - 页面 `architectures/looped-transformers`（标题「循环 Transformer：参数共享的深度与 Mixture-of-Recursions」），题目 id：`loop-why`（概念）、`loop-compare`（对比）、`loop-mor`（概念）、`loop-cost`（计算）、`loop-matching`（开放）。没有手撕题（前沿文件 D 节：手撕可选），但有 `## 手撕` 一节，模块页照样标「含手撕」。`related: [latent-reasoning, diffusion-lm]`，两边对称。
  - `@hl` 行：`route`（`idx = score.topk(k).indices.sort().values`）、`shared`（`out = h[idx] + g[idx, None] * block(h[idx])`）、`exit`（`h = h.index_copy(0, idx, out)`）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/architectures/test_looped_transformers.py`：

```python
import pytest
import torch

from looped_transformers import mor_forward

# 和 src/lib/looped.ts 的 LP_SCORES 同一张打分表（sigmoid 以后）：第 s 行是第 s + 1 遍
SCORES = [
    [0.8, 0.3, 0.6, 0.9, 0.7, 0.4],
    [0.85, 0.2, 0.55, 0.8, 0.6, 0.35],
    [0.9, 0.3, 0.4, 0.75, 0.5, 0.95],
]
T, D = 6, 4


class TableRouter:
    """玩具 router：第 s 次调用返回打分表第 s 行的 logit，和输入无关"""

    def __init__(self):
        self.calls = 0

    def __call__(self, h):
        p = torch.tensor(SCORES[self.calls], dtype=h.dtype)
        self.calls += 1
        return torch.logit(p)[:, None]


class RecordingBlock:
    """逐个 token 的循环块（没有 attention，每个 token 的状态只看自己），记下每次送进来的状态"""

    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.W = torch.randn(D, D, generator=g, dtype=torch.float64) / D**0.5
        self.inputs = []

    def __call__(self, h):
        self.inputs.append(h.clone())
        return torch.tanh(h @ self.W)


def make(seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, D, generator=g, dtype=torch.float64)
    P = torch.randn(D, D, generator=g, dtype=torch.float64)
    return x, (lambda z: z @ P)


def identity(z):
    return z


def run(capacities, block=None):
    x, prelude = make()
    return mor_forward(prelude, block or RecordingBlock(), identity, TableRouter(), x, capacities)


def test_every_token_kept_every_pass_is_the_plain_loop():
    x, prelude = make()
    w = torch.randn(D, 1, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    router = lambda h: h @ w  # noqa: E731
    block = RecordingBlock()
    out, depth = mor_forward(prelude, block, identity, router, x, [T, T, T])
    h = prelude(x)
    for _ in range(3):
        h = h + torch.sigmoid(router(h)) * torch.tanh(h @ block.W)
    torch.testing.assert_close(out, h, rtol=1e-12, atol=1e-12)
    assert depth.tolist() == [3] * T


def test_the_toy_of_the_figure():
    _, depth = run([6, 4, 2])
    assert depth.tolist() == [3, 1, 2, 3, 2, 1]
    assert [int((depth >= k).sum()) for k in (1, 2, 3)] == [6, 4, 2]


def test_a_token_that_exited_never_comes_back():
    # 第 3 遍 token 5 的打分最高，可它第 2 遍已经退出
    assert SCORES[2][5] == max(SCORES[2])
    _, depth = run([6, 4, 2])
    assert depth[5].item() == 1


def test_exited_tokens_keep_their_state():
    out, depth = run([6, 4, 2])
    after1, _ = run([6])
    after2, _ = run([6, 4])
    for t in range(T):
        if depth[t] == 1:
            torch.testing.assert_close(out[t], after1[t], rtol=0, atol=0)
        if depth[t] == 2:
            torch.testing.assert_close(out[t], after2[t], rtol=0, atol=0)
    assert not torch.allclose(out[0], after2[0])  # token 0 走了第 3 遍，状态变了


def test_the_block_sees_only_the_kept_tokens_in_order_and_the_work_is_the_sum_of_depths():
    block = RecordingBlock()
    _, depth = run([6, 4, 2], block)
    assert [h.shape[0] for h in block.inputs] == [6, 4, 2]
    assert sum(h.shape[0] for h in block.inputs) == depth.sum().item() == 12
    after1, _ = run([6])
    # 第 2 遍送进循环块的是 token 0、2、3、4 第 1 遍之后的状态，按位置排好（循环块里的 attention 要按原来的顺序）
    torch.testing.assert_close(block.inputs[1], after1[[0, 2, 3, 4]], rtol=0, atol=0)


def test_the_router_score_scales_the_block_output():
    x, prelude = make()
    out, _ = mor_forward(prelude, lambda h: torch.ones_like(h), identity, TableRouter(), x, [T])
    g = torch.tensor(SCORES[0], dtype=torch.float64)[:, None]
    torch.testing.assert_close(out, prelude(x) + g, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("caps", [[6, 4, 5], [7], [6, 0, 1]])
def test_capacities_must_not_grow(caps):
    x, prelude = make()
    with pytest.raises(ValueError):
        mor_forward(prelude, RecordingBlock(), identity, TableRouter(), x, caps)
```

`TableRouter` 和 Task 5 的 `src/lib/looped.ts` 用同一张打分表：第 s 次调用返回第 s 行的 logit，sigmoid 以后就是表里的数。`RecordingBlock` 逐个 token 算（没有 attention），一个 token 的状态只看它自己，所以「退出的 token 状态不再变」可以拿只走 1 遍、2 遍的结果逐个对比。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/architectures/test_looped_transformers.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'looped_transformers'`。

- [ ] **Step 3: 实现**

新建 `solutions/architectures/looped_transformers.py`：

```python
"""Mixture-of-Recursions（MoR）的前向，PyTorch。
前段、一个走很多遍的循环块、后段，独立的参数只有这三段。每一遍之前 router 给 token 打分，按容量只留下打分最高的 token
（expert choice），而且只在上一遍留下的 token 里挑（层级筛选）；没留下的 token 状态不再变，直接带到后段。
所有 token 每一遍都留下时，就是普通的循环 Transformer（多了 router 的打分乘在循环块的输出上）。"""
import math

import torch


# @region:main
def mor_forward(prelude, block, coda, router, x, capacities):
    # @step:1 x 是一段 (T, d) 的序列；capacities[s] 是第 s + 1 遍留下几个 token，要逐步不增
    T = x.shape[0]
    if any(k > prev for prev, k in zip([T, *capacities], capacities)):
        raise ValueError("capacities 要逐步不增，并且不超过 token 数")
    h = prelude(x)
    alive = torch.ones(T, dtype=torch.bool)  # 上一遍留下的 token
    depth = torch.zeros(T, dtype=torch.long)
    for k in capacities:
        # @step:2 router 给每个 token 打分（sigmoid），在上一遍留下的 token 里取打分最高的 k 个
        g = torch.sigmoid(router(h)).squeeze(-1)
        # ⚠️ 层级筛选：上一遍没留下的 token 打分设成 −∞，退出以后不能回来
        score = torch.where(alive, g, -math.inf)
        idx = score.topk(k).indices.sort().values  # @hl:route
        # @step:3 只把留下的 token 按原来的顺序送进循环块；router 的打分乘在输出上，router 才有梯度
        # 💡 循环块里的 attention 只在这 k 个 token 之间算，KV 也只为它们存（recursion-wise caching）
        out = h[idx] + g[idx, None] * block(h[idx])  # @hl:shared
        # @step:4 写回留下的 token；没留下的 token 状态不变，直接带到后段
        h = h.index_copy(0, idx, out)  # @hl:exit
        alive = torch.zeros(T, dtype=torch.bool).index_fill(0, idx, True)
        depth = depth + alive.long()
    return coda(h), depth
# @endregion
```

更新照 2507.10524 式 2.1：被选中的 token 是 $g\,f(H) + H$，router 的打分乘在循环块的输出上。router 对所有 token 打分、再用 `torch.where` 把上一遍没留下的设成 $-\infty$（不要乘布尔 mask）；`topk` 选出的下标按位置排好再送进循环块，循环块里的 attention 要按原来的顺序。前沿文件 D 节提到可以参考 `reasoning/latent_reasoning.looped_forward`；本文件不 import 它（那边是 2502.05171 的输入注入写法，和 MoR 的更新不同）。

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/architectures/test_looped_transformers.py`
Expected：`9 passed`。

Run: `npm run test:py`
Expected：`408 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/architectures/looped_transformers.py .superpowers/sdd/7c-logs/looped_transformers.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/architectures/test_looped_transformers.py -o addopts=`，看完 `cp .superpowers/sdd/7c-logs/looped_transformers.py.bak solutions/architectures/looped_transformers.py` 改回去：
1. 没有层级筛选：把 `score = torch.where(alive, g, -math.inf)` 改成 `score = g`。Expected：`3 failed, 6 passed`（`test_a_token_that_exited_never_comes_back`、`test_exited_tokens_keep_their_state`、`test_the_toy_of_the_figure`）。
2. 留下打分最低的：把 `score.topk(k)` 改成 `score.topk(k, largest=False)`。Expected：`4 failed, 5 passed`（`test_a_token_that_exited_never_comes_back`、`test_exited_tokens_keep_their_state`、`test_the_block_sees_only_the_kept_tokens_in_order_and_the_work_is_the_sum_of_depths`、`test_the_toy_of_the_figure`）。
3. 不按位置排序：把 `.indices.sort().values` 改成 `.indices`。Expected：`1 failed, 8 passed`（`test_the_block_sees_only_the_kept_tokens_in_order_and_the_work_is_the_sum_of_depths`）。
4. router 的打分不乘在输出上：把 `g[idx, None] * block(h[idx])` 改成 `block(h[idx])`。Expected：`2 failed, 7 passed`（`test_every_token_kept_every_pass_is_the_plain_loop`、`test_the_router_score_scales_the_block_output`）。
5. 深度每一遍都加 1：把 `depth = depth + alive.long()` 改成 `depth = depth + 1`。Expected：`3 failed, 6 passed`（`test_a_token_that_exited_never_comes_back`、`test_the_block_sees_only_the_kept_tokens_in_order_and_the_work_is_the_sum_of_depths`、`test_the_toy_of_the_figure`）。
6. 丢掉残差：把 `out = h[idx] + g[idx, None]` 改成 `out = g[idx, None]`。Expected：`2 failed, 7 passed`（`test_every_token_kept_every_pass_is_the_plain_loop`、`test_the_router_score_scales_the_block_output`）。
7. 容量只和 token 数比：把 `if any(k > prev for` 改成 `if any(k > T for`。Expected：`2 failed, 7 passed`（`test_capacities_must_not_grow[caps0]`、`test_capacities_must_not_grow[caps2]`）。

第 1、2 条和 Task 5 的 TS 一侧第 1、2 条（每一遍都在全部 token 里挑、留下打分最低的）是同一个错误，两边都抓得住。

恢复后 `cmp .superpowers/sdd/7c-logs/looped_transformers.py.bak solutions/architectures/looped_transformers.py` 没有输出，再跑一次，`9 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/looped-transformers.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'architectures/looped-transformers/';
const TITLE = '循环 Transformer：参数共享的深度与 Mixture-of-Recursions';
const CODE = 'figure.ac';
const NAMES = ['标准', '循环', 'MoR'];
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

/** D43：行名、表头的数字和「第 s 遍」都在画布里（行名在格子左边，「第 s 遍」在括号右边） */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) =>
    [...root.querySelectorAll('.lpx svg')].flatMap((svg) => {
      const w = (svg as SVGSVGElement).viewBox.baseVal.width;
      return [...svg.querySelectorAll('text')].map((t) => {
        const b = (t as SVGTextElement).getBBox();
        return { label: t.textContent, left: b.x, right: b.x + b.width, w };
      });
    }),
  );
  expect(m.length).toBe(3 * 15 + 2 * 3);
  for (const x of m) {
    expect(x.left, `"${x.label}" left`).toBeGreaterThanOrEqual(0);
    expect(x.right, `"${x.label}" right`).toBeLessThanOrEqual(x.w);
  }
}

test('the three panels go 8 layers deep: 8, 4 and 4 distinct layers, 48, 48 and 36 layer passes and KV entries', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, layer, pre, shared, exit, pass, unique, depth, compute] of [
    ['标准', 48, 0, 0, 0, 0, '8', '每个 token 过 8 层', '48'],
    ['循环', 0, 6, 36, 0, 3, '4', '每个 token 过 8 层', '48'],
    ['MoR', 0, 6, 24, 12, 3, '4', '每个 token 过 4 到 8 层', '36'],
  ] as const) {
    const p = panel(page, name);
    await expect(p.locator('.lpx__cell--layer'), name).toHaveCount(layer);
    await expect(p.locator('.lpx__cell--pre'), name).toHaveCount(pre);
    await expect(p.locator('.lpx__cell--post'), name).toHaveCount(pre);
    await expect(p.locator('.lpx__cell--shared'), name).toHaveCount(shared);
    await expect(p.locator('.lpx__cell--exit'), name).toHaveCount(exit);
    await expect(p.locator('.lpx__pass'), name).toHaveCount(pass);
    await expect(p.locator('.lpx__rowlabel'), name).toHaveCount(8);
    await expect(p.locator('[data-v="unique"]'), name).toHaveText(unique);
    await expect(p.locator('[data-v="depth"]'), name).toHaveText(depth);
    await expect(p.locator('[data-v="compute"]'), name).toHaveText(compute);
    await expect(p.locator('[data-v="kv"]'), name).toHaveText(compute);
  }
  await expect(panel(page, 'MoR').locator('.lpx__head text')).toHaveText(['层数', '8', '4', '6', '8', '6', '4']);
  await expect(panel(page, '循环').locator('.lpx__rowlabel')).toHaveText(['前段', '块 1', '块 2', '块 1', '块 2', '块 1', '块 2', '后段']);
  // token 1 只走了第 1 遍，第 2、3 遍跳过；token 0 三遍都走
  const rows = (t: number) => panel(page, 'MoR').locator(`.lpx__cell--exit[data-t="${t}"]`).evaluateAll((els) => els.map((el) => Number(el.getAttribute('data-r'))));
  expect(await rows(1)).toEqual([3, 4, 5, 6]);
  expect(await rows(0)).toEqual([]);
  await expect(page.locator('figure.cmp thead th')).toHaveText(['结构', '独立参数', '等效深度', '每 token 计算', 'KV', '是否自适应']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

test('pointing at the shared block, a skipped pass, the MoR depths or a KV readout lights the same thing and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await point(panel(page, 'MoR').locator('.lpx__cell--shared').first(), mobile);
  // 循环和 MoR 的循环块 + 代码一行
  await expect(page.locator('.lpx__g--shared[data-hl-on]')).toHaveCount(2);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('out = h[idx] + g[idx, None] * block(h[idx])');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(panel(page, 'MoR').locator('.lpx__cell--exit').first(), mobile);
  await expect(page.locator('.lpx__g--exit[data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('h = h.index_copy(0, idx, out)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  await point(panel(page, 'MoR').locator('.lpx__row[data-v="depth"]'), mobile);
  // 表头那一行 + 读数 + 代码一行
  await expect(page.locator('.lpx__head[data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('idx = score.topk(k).indices.sort().values');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  await point(panel(page, '循环').locator('.lpx__row[data-hl="kv"]'), mobile);
  // 三行读数 + 维度表的 KV 一列（表头和三格），没有代码
  await expect(page.locator('.lpx__row[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(4);
  await expect(page.locator('[data-hl-on]')).toHaveCount(7);
});

test('each linked line of the code lights its cells and readouts', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, text, n] of [
    ['route', 'idx = score.topk(k).indices.sort().values', 3],
    ['shared', 'out = h[idx] + g[idx, None] * block(h[idx])', 3],
    ['exit', 'h = h.index_copy(0, idx, out)', 2],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the hand-written solution of the page, there is no coding question, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/architectures/looped_transformers.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def mor_forward(prelude, block, coda, router, x, capacities):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「Latent reasoning：连续思维与循环深度」那一页');
  await expect(page.locator('.article')).toContainText('「参数量与 FLOPs（6ND）」那一页');
  await expect(page.locator('.article')).toContainText('「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页');
  await expect(page.locator('.article')).toContainText('「残差连接的扩展：HC / mHC / AttnRes」那一页');
});

test('the shared block keeps the accent fill and the distinct layers the latent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const fill = (name: string, cls: string) => panel(page, name).locator(`.lpx__cell--${cls}`).first().evaluate((el) => getComputedStyle(el).fill);
  expect(await fill('循环', 'shared')).toBe(accent);
  expect(await fill('MoR', 'shared')).toBe(accent);
  const latent = await tokenColor(page, '--viz-latent');
  expect(await fill('标准', 'layer')).toBe(latent);
  expect(await fill('MoR', 'pre')).toBe(latent);
  for (const name of NAMES) {
    expect(await panel(page, name).locator('[data-v="unique"]').evaluate((el) => getComputedStyle(el).color), name).toBe(accent);
  }
});

test('the panels sit side by side on desktop and stack on mobile, with no arrows, and the labels and figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, '标准').locator('.cmp__panel').boundingBox())!;
  const b = (await panel(page, '循环').locator('.cmp__panel').boundingBox())!;
  const c = (await panel(page, 'MoR').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') {
    expect(b.y).toBeGreaterThan(a.y + a.height - 1);
    expect(c.y).toBeGreaterThan(b.y + b.height - 1);
  } else {
    expect(Math.abs(b.y - a.y)).toBeLessThan(1);
    expect(Math.abs(c.y - a.y)).toBeLessThan(1);
  }
  expect(Math.abs(b.width - a.width)).toBeLessThan(1);
  expect(Math.abs(c.width - a.width)).toBeLessThan(1);
  for (const arrow of await page.locator('figure.cmp .cmp__arrow').all()) await expect(arrow).toBeHidden();
  await expectLabelsFit(page.locator('figure.cmp'));
  await expectFiguresFit(page);
});

test('latent-reasoning and diffusion-lm point here and list this page as related', async ({ page }) => {
  await page.goto(URL);
  const others = ['reasoning/latent-reasoning', 'architectures/diffusion-lm'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="architectures/looped-transformers/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(`「${TITLE}」那一页`);
    await page.goto(URL);
  }
});

test('the architectures module lists looped-transformers tenth, with code, and its description names it', async ({ page }) => {
  await page.goto('architectures/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual(['moe-basics', 'moe-load-balancing', 'moe-fine-grained-shared', 'linear-attention', 'mamba-ssm', 'deltanet-family', 'hybrid-architectures', 'sparse-attention', 'diffusion-lm', 'looped-transformers']);
  await expect(page.locator('article[data-topic="looped-transformers"]')).toContainText('含手撕');
  await expect(page.locator('main')).toContainText('稀疏 attention、diffusion 语言模型与循环 Transformer。');
});
```

高亮的个数：指着 MoR 面板循环块的格子，`shared` 是循环和 MoR 两个面板的 `g.lpx__g--shared` 加代码一行，共 3；指着跳过的格子，`exit` 是 MoR 的 `g.lpx__g--exit` 加代码一行，共 2；指着 MoR「每个 token 过 4 到 8 层」那一行，`route` 是最上面那一行 `g.lpx__head`、这一行读数和代码一行，共 3；指着「KV 存几份」，`kv` 是三行读数加维度表 KV 一列的表头和三格，共 7，没有代码。`expectLabelsFit` 是 D43：每个面板的 15 个字（「层数」、6 个数、8 个行名）和循环、MoR 面板的 3 个「第 s 遍」都在 176 宽的画布里（`getBBox`）。最后两个测试查 `related` 两边对称、两边正文里的指针，以及模块页的顺序和描述。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/looped-transformers.spec.ts`
Expected：`60 page(s) built`；`16 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

这一步之前不要改 `latent-reasoning`、`diffusion-lm` 的 `related`：指向一个还不存在的知识点，构建会失败。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/architectures/looped-transformers.mdx`：

```mdx
---
title: 循环 Transformer：参数共享的深度与 Mixture-of-Recursions
module: architectures
order: 10
summary: 标准 Transformer 的每一层都有自己的参数。循环 Transformer 把同一组层在深度方向反复用：Universal Transformer 让所有层共享参数，前段、循环块、后段的写法在循环块两头留几层独立的层。参数少了，计算没有跟着少：循环块走 r 遍，每个 token 就要串行地算 r 遍，每一遍各存一份 KV 时，KV cache 也和不循环的深模型一样多。Mixture-of-Recursions 在每一遍之前用 router 挑出继续走的 token，提前退出的 token 不再计算，也不再为这些 token 存 KV。比较循环和不循环的模型，要先分清是参数相同还是计算相同
keyPoints:
  - 跨层共享：Universal Transformer（1807.03819）的自注意力和转移函数在所有层共享，固定步数时就是参数绑定的多层 Transformer，另加 `ACT` 让每个位置自己决定什么时候停；`ALBERT`（1909.11942）默认共享全部层的参数。共享省的是参数，不是计算：等效深度相同时，每个 token 要过的层数一样多
  - 前段–循环块–后段：前段 $l_P$ 层、循环块 $l_R$ 层走 $r$ 遍、后段 $l_C$ 层时，独立的参数是 $l_P + l_R + l_C$ 层，等效深度是 $l_P + r\,l_R + l_C$ 层。Relaxed Recursive Transformers（2410.20672）从预训练好的模型初始化循环块，再给每一遍各加一组 LoRA，放松共享的约束
  - MoR（2507.10524）：每一遍之前 router 给 token 打分，按容量只留下一部分 token 继续走循环块，expert choice 时只在上一遍留下的 token 里挑，退出的 token 状态不变。最多走 $N_r$ 遍、只为走到这一遍的 token 存 KV、容量按 $N_r/N_r, \dots, 1/N_r$ 排时，循环块的 KV 约是原来的 $(N_r+1)/2N_r$
  - 代价：每一遍各存一份 KV 时，KV 和等效深度一样多（Ouro 走 4 遍就要 4 份）；遍与遍要串行地算。Ouro（2510.25741）试过解码时只留最后一遍的 KV（prefill 仍要每一遍各一份）；`MELT`（2605.07721）让每层只留一份跨遍共享的 KV，最近 50 个 token 另留每一遍的
  - 比较口径：参数相同时，循环模型每个 token 多花了计算；计算相同时，循环模型的参数更少。Ouro 1.4B、2.6B（走 4 遍）在多数基准上和 4B、8B 的标准模型相当，是参数相同的比较；MoR 在同样的训练 FLOPs 下，360M 以上的规模常常好过普通 Transformer，135M 不如，v3 附录在 1.7B 上补的实验里普通 Transformer 略好
stats:
  - { value: "43.1 对 42.3", label: "360M 的规模、同样的训练 FLOPs 下，MoR（走 2 遍、expert choice）和普通 Transformer 的 few-shot 平均准确率，MoR 的参数只有 167M，普通 Transformer 是 315M（2507.10524）" }
  - { value: "7.7T", label: "Ouro 1.4B 和 2.6B 预训练用的 token 数（2510.25741），循环块走 4 遍，最初的 3T token 走的是 8 遍" }
  - { value: "23.71 GB 对 5.96 GB", label: "生成 32k 个 token 时，Ouro-1.4B-Thinking 每一遍各存一份 KV 和改成每层一份跨遍共享的 KV（另留最近 50 个 token 每一遍的）以后的 KV 显存（2605.07721 v3，一张 H100）" }
questions:
  - id: loop-why
    type: 概念
    q: 把同一组层在深度方向反复用（参数共享的深度）为什么可能有用？代价是什么？
    a: |
      **为什么可能有用：**

      - **同一个变换做很多遍**：Universal Transformer（1807.03819）不在序列上循环，而是在深度方向一遍遍修改每个位置的表示；自注意力和转移函数在所有层共享，固定步数时就是参数绑定的多层 Transformer。很多推理是「同一步做很多遍」：Ouro（2510.25741）的定理 1（非形式的）说，一层、一个 head 的循环 Transformer 走 $O(1 + \log_2 D)$ 遍就能回答图上的可达性问题，$D$ 是最长的最短路径。
      - **参数效率**：同样的参数换来更深的计算。`ALBERT`（1909.11942）附录里，参数一样多的 3 层模型明显好过 1 层，但收益递减，48 层反而变差。Ouro 1.4B、2.6B 在多数基准上和 4B、8B 的标准 Transformer 相当，论文说参数效率高 2 到 3 倍（这是参数相同的比较，见 `loop-matching`）。
      - **知识运用，而不是知识容量**：Ouro 在合成任务上训练 1M 到 40M 参数的小模型，循环和不循环的都约存 2 bit/参数的知识；循环模型在要组合事实、多跳推理的任务上更好。论文正文把这当作推测（conjecture），证据来自合成任务上的小模型，不是 Ouro 本身。
      - **按需分配计算**：难的 token 多走几遍、简单的少走，例如 Universal Transformer 的 `ACT`、本页的 MoR、Ouro 的退出门。

      **代价：**

      - **计算和延迟没有省**：等效深度相同时，每个 token 的 FLOPs 和要串行经过的层数都和标准模型一样；参数相同时，走 $r$ 遍就是约 $r$ 倍的计算。每一遍都要等上一遍算完。
      - **KV**：每一遍各存一份 KV 时，KV 和等效深度一样多。Ouro 说这样存的话，走 4 遍的模型要 4 份 KV。
      - **共享本身有代价**：`ALBERT` 共享全部参数后平均分降了 1.5（嵌入维度 128）和 2.5（嵌入维度 768），主要来自 FFN 的共享。`ALBERT-large`（18M）的平均分 82.4，不如 `BERT-large`（334M）的 85.2；18M 对 334M 同时来自共享和嵌入分解，只共享的 base 模型是 31M 对 108M。
      - **训练和外推**：Ouro 最初走 8 遍时出现 loss 尖峰和梯度振荡，改成 4 遍；论文说循环模型要比参数相同的 Transformer 用更小的学习率。

      **追问：推理时多走几遍，能换来更好的结果吗？** 要看训练时遍数怎么定。Ouro 训练时最多走 4 遍，推理时性能在 4 遍最好，往后下降（1.4B 的 MMLU：4 遍 67.45，8 遍 64.49）；论文里安全性的指标是个例外，超过 4 遍后仍在变好。2502.05171 训练时每次随机抽遍数，测试时多走几遍就是深度方向的推理算力，设置和结果见「Latent reasoning：连续思维与循环深度」那一页。循环深度模型的一种并行采样器（2510.14961）见「Diffusion 语言模型：masked diffusion、LLaDA 与 block diffusion」那一页的 `dlm-vs-ar`。

      **追问：循环模型的残差怎么设计？** 2026 年的 2611.05234（`ARLoop`）把循环模型的残差换成沿深度的 attention（基于 Attention Residuals）：每一层的输入按 attention 从之前各层的输出里有选择地聚合，而不是全加进同一条残差流。摘要说循环模型不需要完整的残差历史，遍数较多时，滑动窗口的深度 attention 和看全部历史一样好或更好；在 140M、370M 和 1 到 5 遍的对照里一直好过已有的循环残差设计；1.2B 的模型只用 0.5T token、走 3 遍，在评测的所有任务上超过 `Huginn-3.5B`，和 `Qwen3.5-2B` 等同尺寸的不循环模型有竞争力。Attention Residuals 见「残差连接的扩展：HC / mHC / AttnRes」那一页。
  - id: loop-compare
    type: 对比
    q: 对照本页「图示」一节，三个面板各有几个独立的层、每个 token 过几层、一共算几次层、存几份 KV、每个 token 的深度一不一样？循环面板的参数少了一半，为什么计算和 KV 没有跟着少？MoR 省下的是什么？
    a: |
      图里 6 个 token，等效深度都是 8 层；一个 token 过一层算一次层计算，存一份 K、V。

      - **标准**：8 个独立的层，每个 token 过 8 层，层计算 $6 \times 8 = 48$ 次，KV 48 份。
      - **循环**：前段 1 层、2 层的循环块走 3 遍、后段 1 层。独立的层只有 $1 + 2 + 1 = 4$ 个，等效深度仍是 $1 + 3 \times 2 + 1 = 8$ 层。每个 token 照样过 8 层，层计算 48 次；循环块每一遍各存一份 KV，也是 48 份。省下的只是权重：同一组权重用了 3 遍。
      - **MoR**：同样 4 个独立的层。每一遍之前 router 给 token 打分，第 1、2、3 遍分别留下打分最高的 6、4、2 个（expert choice），并且只在上一遍留下的 token 里挑：第 3 遍 token 5 打分最高，但 token 5 第 2 遍已经退出，不能回来。6 个 token 分别走 3、1、2、3、2、1 遍，过 8、4、6、8、6、4 层，层计算 36 次；只为走到这一遍的 token 存 KV，一共 36 份。
      - **MoR 省下的是计算和 KV**，参数和循环面板一样。只看循环块：KV 从 $2 \times 3 \times 6 = 36$ 份降到 $2 \times (6 + 4 + 2) = 24$ 份，是原来的 $2/3$，正好是 2507.10524 表 2 的 $(N_r + 1)/2N_r$（$N_r = 3$，容量按 $3/3$、$2/3$、$1/3$ 排）。退出的 token 也不参加后面几遍的 attention：第 3 遍的 attention 只在 2 个 token 之间算。

      图里的打分是一张固定的表，和 token 的内容无关；真实的 router 每一遍都按当前的隐状态打分。

      **追问：MoR 和 Mixture-of-Depths 有什么不同？** Mixture-of-Depths（2404.02258）也用 expert choice 的 top-k：每个 block 只让容量以内的 token 进 attention 和 MLP，其余 token 走残差、跳过这个 block；论文里最好的设置是容量 12.5%、每隔一个 block 路由一次。Mixture-of-Depths 的各层参数不共享，跳过的是不同的层；MoR 是在共享的循环块上决定每个 token 再走几遍。两者都把 router 的打分乘在 block 的输出上，router 才有梯度，也都要处理 top-k 不是因果的问题（见 `loop-mor`）。MoE 的 expert choice 见「MoE 基础：稀疏 FFN、top-k 路由与容量」那一页。
  - id: loop-mor
    type: 概念
    q: MoR 的 router 怎么决定每个 token 走几遍？expert choice 和 token choice 有什么不同，top-k 不是因果的问题怎么解决？走了不同遍数的 token，KV 怎么存？
    a: |
      **共享哪些层。** MoR（2507.10524）比较了 Cycle、Sequence 和两种 Middle 变体，用的是 Middle-Cycle：第一层和最后一层不共享，中间的层按 Cycle 循环（本页图里前段、后段各 1 层就是这个意思）。

      **expert choice。** 每一遍算作一个 expert，各自挑 top-k 个 token。第 $r$ 遍的打分是 $g^r_t = \sigma(\theta_r^\top H^r_t)$，被挑中的 token 更新成 $g^r_t\, f(H^r_t; \Phi') + H^r_t$，没被挑中的不变。只有第 $r$ 遍被挑中的 token 才能在第 $r + 1$ 遍再被挑（层级筛选），容量按 $N_r/N_r, \dots, 1/N_r$ 递减，效果像提前退出。容量是固定的，每一遍算多少事先知道。

      **token choice。** 第一遍之前，router 给每个 token 在 $N_r$ 个深度里选一个（top-1），这个 token 就连走那么多遍。没有信息泄漏，但和 MoE 一样要负载均衡：论文说即使加了显式的均衡损失，将近一半的训练步里各个深度的负载仍不均衡。论文的主要结果里 expert choice 更好。

      **top-k 不是因果的。** expert choice 的 top-k 是在整段序列上比较的：一个 token 能不能留下，取决于后面 token 的打分，自回归生成时还不知道。2507.10524 试了两种办法：给主 router 加一个二元交叉熵的辅助损失，把被选中的打分推向 1、其余推向 0，推理时只看这个 token 自己的打分就能判断（论文选这个，选中和没选中的打分分得很开）；或者另训一个只在推理时用的小 router 预测「会不会被选中」，梯度不传回主模型。Mixture-of-Depths（2404.02258）用的也是这两种办法，论文说辅助损失对语言建模目标的影响约 0.2% 到 0.3%。

      **KV 怎么存**（2507.10524 表 2，只算循环块，普通 Transformer 记为 1）：

      - **只为走到这一遍的 token 存**（recursion-wise caching）：第 $r$ 遍只缓存这一遍被选中的 token 的 K、V，attention 也只在这些 token 之间算。容量按上面那样排时，KV 显存和读写都约是 $(N_r + 1)/2N_r$，每层 attention 的 FLOPs 是 $(k/N_{\text{ctx}})^2$。
      - **只存第一遍的，以后复用**（recursive sharing）：所有 token 都走第一遍，只缓存第一遍的 K、V，后面每一遍都拿来用。KV 显存降到 $1/N_r$，但每一遍的 query 都要读完整的 K、V，读写没有减少，attention FLOPs 只降到 $k/N_{\text{ctx}}$。论文说 expert choice 配上这种存法掉点明显（走 3 遍：平均 41.9 对 42.6），token choice 可能从中受益。

      **结果。** 360M 的规模、同样的训练 FLOPs（$16.5 \times 10^{18}$）下，expert choice、走 2 遍的 MoR 只有 167M 参数，few-shot 平均 43.1；普通 Transformer 315M、42.3。论文把这归因于同样的 FLOPs 能训更多的 token（27B 对 20B）。isoFLOP 的比较里 135M 不如普通 Transformer，360M 以上常常更好；v3 附录 C.1 在 1.7B 上补的实验里普通 Transformer 略好（48.9 对 48.4），作者说这也可能说明 MoR 现在的设计不适合扩大规模。

      吞吐最多高 2.06 倍，是走 4 遍的 MoR 在最大 batch 下的数（360M 的规模，没算更新 KV 的时间）；这个版本的 few-shot 平均是 41.6，低于普通 Transformer。

      **追问：循环模型的 KV 还能怎么省？**

      - **Ouro 试过的做法**：解码时只留最后一遍的 KV。2510.25741 表 14（1.4B）里，每一遍各存一份时 GSM8K 78.92、MATH-500 82.40；只留最后一遍是 78.85 和 80.40，KV 是原来的 1/4；只留第一遍掉到 18.73 和 8.43。prefill 时每一遍仍要各存一份，复用会让 GSM8K 掉 10 分以上。`MELT`（2605.07721）在 32k token 的长推理上试了不训练的跨遍共享，AIME、MATH-500 等基准上都是 0 分，和 Ouro 的结果对不上；`MELT` 推测部分原因是 Ouro 用的是 few-shot CoT 的评测。
      - **`MELT` 的做法**：每层只留一份跨遍共享的 KV，每一遍用一个可学习的门更新这个 token 的隐状态，K、V 由隐状态投影出来；最近 50 个 token 另留每一遍的 KV。token 之间因此有了先后依赖，只能分块训练（墙钟时间约慢 10 倍），并从 Ouro 蒸馏。v3 在一张 H100 上生成 32k token：KV 显存 5.96 GB，`Ouro-1.4B-Thinking` 是 23.71 GB；数学平均 61.5 对 62.3；batch 1 的解码从 13.5 降到 8.5 token/s。

      **追问：KV 能不能压得更狠？** 2026 年的 2611.39694（`TALA`，v2）让所有层、所有遍共享一个由 token 嵌入导出的基础 latent，每一层每一遍只从当前隐状态导出一个紧凑的阶段 latent，两者经层专属的投影相加得到 K、V。摘要说 KV 压缩 12 倍时仍好过普通的循环 Transformer。同一篇 v2 加了 1.2B、100B token 的预训练：和 KV 预算相同、用 MLA 的循环 Transformer 比，达到同样的训练 loss 所需的 FLOPs 低 46.7%。
  - id: loop-cost
    type: 计算
    q: 一个循环模型前段 2 层、循环块 4 层、后段 2 层，循环块走 $r = 4$ 遍，$d = 2048$，每层参数按 $12d^2$ 算（不计嵌入）。独立参数多少？等效深度几层？前向每个 token 约多少 FLOPs？每层每个 token 存 K、V 各 $d$ 个数（MHA、BF16），每一遍各存一份时每个 token 的 KV 多大、32K 个 token 一共多大？只留最后一遍的呢？和等效深度相同、参数相同的标准模型比呢？换成 MoR、容量按 $4/4, 3/4, 2/4, 1/4$ 排呢？
    a: |
      - **独立参数**：$2 + 4 + 2 = 8$ 层，$8 \times 12 \times 2048^2 \approx 4.0 \times 10^8$，约 0.40B。
      - **等效深度**：$2 + 4 \times 4 + 2 = 20$ 层。
      - **前向 FLOPs**：每个权重对一个 token 每用一次是 2 FLOPs（「参数量与 FLOPs（6ND）」那一页），循环块的权重用了 4 次，所以按每个 token 经过的层算：$2 \times 20 \times 12 \times 2048^2 \approx 2.0 \times 10^9$（不算 attention 的打分）。
      - **KV**：每层每个 token $2 \times 2048 \times 2 = 8192$ 字节，也就是 8 KiB。每一遍各存一份时，每个 token 过 20 层，存 $20 \times 8 = 160$ KiB；32K 是 $2^{15}$ 个 token：

      $$
      2^{15} \times 160\,\mathrm{KiB} = 5\,\mathrm{GiB}
      $$

      只留最后一遍（前段、后段照常）：$2 + 4 + 2 = 8$ 层，每个 token 64 KiB，32K 个 token 是 2 GiB。

      - **和标准模型比**：等效深度相同的 20 层标准模型约 1.0B 参数，是循环模型的 2.5 倍；FLOPs、串行的层数和 KV 都和每一遍各存一份的循环模型一样。参数相同的 8 层标准模型：FLOPs 是 $2 \times 8 \times 12 \times 2048^2 \approx 8.1 \times 10^8$，KV 每个 token 64 KiB，解码时每个 token 串行经过 8 层；循环模型的计算和串行深度都是 8 层标准模型的 2.5 倍。
      - **MoR**：容量按 $4/4, 3/4, 2/4, 1/4$ 排时，一个 token 平均走 $1 + 0.75 + 0.5 + 0.25 = 2.5$ 遍，平均过 $2 + 4 \times 2.5 + 2 = 14$ 层，FLOPs 约 $2 \times 14 \times 12 \times 2048^2 \approx 1.4 \times 10^9$（不算 router）。只为走到这一遍的 token 存 KV：每个 token 平均 $14 \times 8 = 112$ KiB；循环块那部分是 $10/16 = 5/8$，正是 $(N_r + 1)/2N_r$（$N_r = 4$）。只存第一遍、以后复用：循环块只存 4 层，每个 token 一共 64 KiB，但每一遍都要把这些 K、V 读一遍。

      **追问：能不能让每个 token 的成本固定，让串行的深度随序列变长？** 2026 年的 2610.07591（Recurrent Looped Transformer，v2）把层分成并行的因果编码器和递归的解码器：每个 token 的解码器合并编码器的输出和上一个 token 解码器的最终状态，计算路径随序列变长，每个 token 的成本不变。摘要报告的是 6 个合成的算法任务（8 层的 5 种切法对 8 层的 Transformer，3 个随机种子）：最多在 40 bit 上训练，两种切法把奇偶校验推广到 256 bit、每个种子都是 100%，Transformer 停在随机水平；去掉反馈，奇偶校验和基于交换的 $S_5$ 置换追踪在每种切法下都掉到随机水平。这是沿序列方向的循环，和本页沿深度方向的循环不同。
  - id: loop-matching
    type: 开放
    q: 「循环一遍值不值一层」？为什么参数匹配和算力匹配的比较常常得出不同的结论？你会怎样设计一个公平的比较？
    a: |
      **两种口径。** 参数匹配：循环模型和标准模型参数一样多，循环模型每个 token 多算了约 $r$ 倍。算力匹配：两边每个 token 的 FLOPs 一样，循环模型的独立参数不如标准模型多。前者问「同样的参数，多算几遍值不值」，后者问「同样的计算，换成共享的参数值不值」。

      **参数匹配的结果：**

      - **Ouro**（2510.25741）：1.4B（24 层）、2.6B（48 层）都走 4 遍，正文说在多数基准上和 4B、8B 的标准 Transformer 相当（参数效率高 2 到 3 倍）。摘要写的是可比最多 12B 的模型：表 8 里 2.6B 在 MMLU、`BBH`、GSM8K、MATH-500 上高过 `Gemma3 12B`，在 `ARC-C`、HellaSwag、Winogrande 上低。走 4 遍时每个 token 的计算约是同参数标准模型的 4 倍。`MELT`（2605.07721）的附录说，在 `MELT` 的评测设置下没能完全复现 Ouro 的结果。
      - **Relaxed Recursive Transformers**（2410.20672）：`Gemma 2B` 的 18 层只留前 9 层的权重、走 2 遍（非嵌入参数 0.99B），续训 15B token 后超过同尺寸的 `TinyLlama 1.1B` 和 `Pythia 1B`（后者训了 300B token）。和原版 `Gemma 2B` 打平（58.4 对 58.6）的是每一遍加了秩 512 的 LoRA 的放松版本，参数更多，续训用了 60B token 和蒸馏。
      - **Universal Transformer**（1807.03819）：`WMT14` 英德翻译上比参数相同的 Transformer base 高 0.9 `BLEU`（28.9 对 28.0），这个结果没有用 `ACT`（论文说 `ACT` 在翻译上略差）。

      **算力匹配的结果：** MoR（2507.10524）在同样的训练 FLOPs 下，360M 以上常常好过普通 Transformer，135M 不如，1.7B 的补充实验里普通 Transformer 略好；收益的一部分来自同样的 FLOPs 训了更多 token。

      **为什么结论不同。** 参数匹配时循环模型多花了计算，赢了也可能只是因为算得多；算力匹配时循环模型少了参数，输了也可能只是因为参数少。两种比较回答的是两个问题。另外循环的代价不只是 FLOPs：每一遍各存一份 KV 时，KV 也按等效深度算，串行的延迟也按等效深度算。

      **怎样比较才公平：** 同时报告参数、每 token 的 FLOPs、KV 和延迟，至少给出参数匹配和算力匹配两组；训练 token 数要对齐（MoR 的收益部分来自更多 token）；看下游，不只看验证 loss；推理时的遍数和训练时一致（外推会变差，见 `loop-why`）。

      **追问：严格匹配 FLOPs、参数和 KV 以后，循环还有收益吗？** 2026 年的 2609.01343（`SMELT`，v3）在 MoE 上做：把中间一半的层循环两遍，同时让每 token 的 FLOPs、非嵌入总参数和 KV cache 都和不循环的基线接近（摘要的说法是 closely matching）。扩到 4 个规模、最多 54B 非嵌入参数，分别拟合 Chinchilla 式的 scaling law：在算力最优的前沿上省下 6.8% 到 18.0% 的训练 FLOPs；下游的收益比验证 loss 预示的更大，代码上最大。作者的机制分析说第二遍减弱了 attention sink、把注意力移到和内容相关的 token 上，并说这「可能」是收益的来源。2026 年的 2606.04438（`LoopMoE`，v2）用同时依赖遍数序号和 token 隐状态的调制（`IterAdaLN`）打破共享权重的对称性，在总参数、每 token 的 FLOPs 和激活子层的比例都相同的条件下和普通 MoE 比：9 个下游基准的平均提升从 3B 的 1 分多增加到 9B 的约 3 分，摘要说这是初步的证据。

      **追问：有没有对这类比较的系统综述？** 2026 年 preprints.org 上的一篇综述（Looped Language Models: A Survey and Meta-Analysis of Recurrent-Depth Transformers，不是 arXiv）从 7,323 篇候选里筛出 557 篇核心论文，把 822 条经过核实的实证结论按比较口径分类。摘要说，关于「一遍循环值不值一层」的多数表面矛盾，来自把参数匹配和算力匹配的结果放在一起比；综述的解读是一遍循环不如一组新的参数，所以参数是瓶颈时循环有帮助，在固定算力下用循环替代参数则有害。
related: [latent-reasoning, diffusion-lm]
papers:
  - { title: "Universal Transformers", arxiv: "1807.03819", year: 2018 }
  - { title: "ALBERT: A Lite BERT for Self-supervised Learning of Language Representations", arxiv: "1909.11942", year: 2019 }
  - { title: "Mixture-of-Depths: Dynamically allocating compute in transformer-based language models", arxiv: "2404.02258", year: 2024 }
  - { title: "Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA", arxiv: "2410.20672", year: 2024 }
  - { title: "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach", arxiv: "2502.05171", year: 2025 }
  - { title: "Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation", arxiv: "2507.10524", year: 2025 }
  - { title: "Efficient Parallel Samplers for Recurrent-Depth Models and Their Connection to Diffusion Language Models", arxiv: "2510.14961", year: 2025 }
  - { title: "Scaling Latent Reasoning via Looped Language Models", arxiv: "2510.25741", year: 2025 }
  - { title: "Memory-Efficient Looped Transformer: Decoupling Compute from Memory in Looped Language Models", arxiv: "2605.07721", year: 2026 }
  - { title: "LoopMoE: Unifying Iterative Computation with Mixture-of-Experts for Language Modeling", arxiv: "2606.04438", year: 2026 }
  - { title: "SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers", arxiv: "2609.01343", year: 2026 }
  - { title: "Recurrent Looped Transformer", arxiv: "2610.07591", year: 2026 }
  - { title: "ARLoop: Fully-Open Pre-trained Looped Transformers with Attention Residuals", arxiv: "2611.05234", year: 2026 }
  - { title: "Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents", arxiv: "2611.39694", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import LoopDepthPanel from '@/components/viz/LoopDepthPanel';

## 直觉

标准 Transformer 的 $L$ 层各有各的参数。循环 Transformer 只造一组层（循环块），让每个位置的表示在深度方向一遍遍经过这组层：参数按一组算，计算按走的遍数算。这样可能更省参数、更擅长「同一步做很多遍」的推理，还可以让不同的 token 走不同的遍数。代价是计算、串行的延迟和（通常的）KV cache 都没有因为参数少了而变少。

<mark>循环 Transformer 让同一组层走 $r$ 遍：独立的参数按一组算，等效深度、计算和每一遍各存一份时的 KV 按 $r$ 遍算；Mixture-of-Recursions 让 router 决定每个 token 走几遍，退出的 token 不再计算、不再存 KV。</mark>

## 图示

<Compare
  label="6 个 token 走过同样的等效深度 8 层：标准 8 层、循环块走 3 遍、MoR 逐个 token 决定走几遍，各有几个独立的层、每个 token 过几层、KV 存几份"
  legend={[
    { tone: 'latent', label: '独立的层' },
    { tone: 'accent', label: '循环块（每一遍都用同一组权重）' },
    { tone: 'muted', label: '退出以后跳过的遍（MoR）' },
  ]}
  legendNote="每个面板：列是 token，行是从上往下走的层；最上面一行是每个 token 过几层，右边的括号是循环块的第几遍"
  corner="结构"
  columns={[
    { label: '独立参数', key: true },
    { label: '等效深度' },
    { label: '每 token 计算' },
    { label: 'KV', hl: 'kv' },
    { label: '是否自适应' },
  ]}
  rows={[
    { name: '标准', cells: ['$L$ 层', '$L$ 层', '$L$ 层', '每层一份', '否'] },
    { name: '循环', cells: ['$l_P + l_R + l_C$ 层', '$l_P + r\\,l_R + l_C$ 层', '同等效深度', '每一遍各一份', '否，$r$ 固定'] },
    { name: 'MoR', cells: ['同循环', '每个 token 不同', '按各自的遍数', '只存走到这一遍的', '是，router 决定'] },
  ]}
  mobile="stack"
>
  <ComparePanel name="标准" note="8 个不同的层">
    <LoopDepthPanel kind="dense" />
  </ComparePanel>
  <ComparePanel name="循环" note="2 层的块走 3 遍">
    <LoopDepthPanel kind="loop" />
  </ComparePanel>
  <ComparePanel name="MoR" note="每遍留下 6、4、2 个">
    <LoopDepthPanel kind="mor" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到格子或下面的读数上（手机上点一下），同一种东西和「手撕」里算它的一行一起高亮；「KV 存几份」那一行还连着维度表的 KV 一列。

示意：打分是随手取的一张表，和 token 的内容无关；层数、遍数和容量都取得很小。一个 token 每过一层算一次层计算、存一份 K、V；循环面板按每一遍各存一份 KV 算（Ouro 的默认做法），MoR 只为走到这一遍的 token 存（2507.10524 的 recursion-wise caching）。前段、后段各 1 层，对应 MoR 的 Middle-Cycle：第一层和最后一层不共享。

  </Fragment>
</Compare>

## 推导

**跨层共享。** Universal Transformer（1807.03819）在深度方向一遍遍修改每个位置的表示：第 $t$ 步先加上位置和步数的嵌入 $P^t$，再过同一组自注意力和转移函数（按任务是全连接网络或可分离卷积）。简写成

$$
H^t = \operatorname{Block}\big(H^{t-1} + P^t\big),\quad t = 1, \dots, T
$$

论文说固定步数时，这就是所有层参数绑定的多层 Transformer。`ACT` 让每个位置各自预测一个停止概率，累计超过阈值就停，停下的位置状态原样往后复制，直到所有位置都停或者到了最大步数；bAbI 上需要 3 条事实的任务平均走 3.8 步，只需要 1 条的 2.3 步。论文还说，在内存足够、步数随输入长度增长的假设下，Universal Transformer 是计算通用的，这一点不依赖 `ACT`。`ALBERT`（1909.11942）默认共享全部层的参数（attention 和 FFN 都共享）。

**前段、循环块、后段。** 记三段的层为 $P$、$R$、$C$（各 $l_P$、$l_R$、$l_C$ 层），循环块走 $r$ 遍：

$$
h_0 = P(x),\quad h_i = R(h_{i-1}),\quad y = C(h_r)
$$

独立的参数是 $l_P + l_R + l_C$ 层，等效深度是 $l_P + r\,l_R + l_C$ 层。2502.05171 每一遍还把前段的输出重新喂给循环块（见「Latent reasoning：连续思维与循环深度」那一页）；Ouro 不分前段、后段，把整个层栈循环；MoR 的 Middle-Cycle 让第一层和最后一层独立。

Relaxed Recursive Transformers（2410.20672）从预训练好的模型改造：`Gemma 2B` 的 18 层只保留前 9 层的权重，前向把这 9 层走 2 遍（论文用的 Cycle 策略）。共享层有三种初始化：Stepwise（隔几层取一层，保留第一层和最后一层）、Average（绑在一起的层取平均）、Lower（直接用前几层）；严格共享时 Stepwise 最好，放松的版本 Average 最好。放松的办法是给每一遍的每个共享层各加一个 LoRA，用原始权重和共享权重之差的截断奇异值分解来初始化：秩为 0 就是严格的循环，满秩就能完全恢复原模型。论文还提出 Continuous Depth-wise Batching：不同的样本可以同时处在循环块的不同遍，提前退出的样本空出的位置马上补上；论文用 oracle 退出和模拟估计，吞吐有可能高 2 到 3 倍（最好 2.66 倍），不是实测的端到端加速。

**MoR 的一遍。** 2507.10524 式 2.1：

$$
H^{r+1}_t = \begin{cases} g^r_t\, f(H^r_t; \Phi') + H^r_t, & t \text{ 被选中} \\ H^r_t, & \text{否则} \end{cases}
$$

$t$ 是 token 的位置，$r$ 是第几遍，$f$ 是共享的循环块，$g^r_t$ 是 router 的打分（sigmoid 以后）。expert choice 时，第 $r$ 遍在上一遍留下的 token 里取打分最高的 $k_r$ 个，容量按 $N_r/N_r, \dots, 1/N_r$ 排；KV 的两种存法见「面试追问」一节的 `loop-mor`。

**Ouro 的预训练。** 2510.25741：1.4B 是 24 层，2.6B 是 48 层（从 1.4B 复制层扩上来），都是 MHA，循环 4 遍。一共 7.7T token；最初的 3T 走 8 遍，出现 loss 尖峰和梯度振荡以后改成 4 遍。每一遍的最后有一个退出门 $\lambda_t = \sigma(\mathrm{Linear}(h^{(t)}))$，第 $t$ 遍退出的概率是 $p(t \mid x) = \lambda_t \prod_{j < t}(1 - \lambda_j)$，最后一遍拿剩下的概率。第一阶段退出门和语言模型一起训，目标是按退出概率加权的损失减去熵正则：

$$
\mathcal{L} = \sum_{t=1}^{T_{\max}} p(t \mid x)\, \ell^{(t)} - \beta\, H\big(p(\cdot \mid x)\big)
$$

没有熵正则时，退出分布会塌到最后一遍上。先验取均匀分布时，这个目标相当于 $\beta$ 加权的负证据下界，和 PonderNet 的变分做法有关；$\beta$ 从 0.1 降到 0.05。第二阶段冻住语言模型、只训退出门：再走一遍、损失下降得不再明显，就该退出。推理时累计的退出概率超过阈值 $q$ 就停。`MELT`（2605.07721）的附录说，Ouro 公开的代码即使触发退出也会把每一遍都算完（门只决定用哪一遍的 logits），默认的阈值实际上关掉了提前退出；`MELT` 的作者推测原因是后面的 token 要用最后一遍的 KV。

<Callout type="warn">
参数共享省的是存权重的显存（和训练时的通信），不省计算：等效深度相同时，循环模型每个 token 的 FLOPs 和串行的层数都和标准模型一样，每一遍各存一份 KV 时 KV 也一样多。听到「1.4B 的循环模型比得上 4B」时，先问比较的是参数相同还是计算相同。
</Callout>

## 手撕

下面用 PyTorch 写 MoR 一段序列的前向（expert choice、层级筛选），前段、循环块、后段和 router 都由参数传进来。测试检查：所有 token 每一遍都留下时，等于手动展开的循环；和本页图里的玩具用同一张打分表，挑出同样的深度（3、1、2、3、2、1），退出的 token 不能回来；退出的 token 状态不再变；循环块只看见留下的 token、按原来的顺序排好，送进去的 token 总数等于各个 token 的深度之和；router 的打分乘在循环块的输出上；容量变大时报错。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="architectures/looped_transformers.py" region="main" />
```

写法上的几点（Global Constraints 之外的）：
- MoR 和 MoBA、LLaDA 一样直接写（大小写混写，不受缩写检查；标题里也只能写纯文字）；全大写的方法名、模型名放进反引号：`ACT`、`ALBERT`、`ALBERT-large`、`BERT-large`、`MELT`、`SMELT`、`TALA`，以及 `ARLoop`、`LoopMoE`、`IterAdaLN`、`Huginn-3.5B`、`Qwen3.5-2B`、`Gemma 2B`、`Gemma3 12B`、`TinyLlama 1.1B`、`Pythia 1B`、`Ouro-1.4B-Thinking`；数据集和指标 `BBH`、`ARC-C`、`WMT14`、`BLEU`。Ouro 和 LLaDA 一样直接写。`stats` 不能用反引号，所以里面不出现 `MELT`（写成「改成每层一份跨遍共享的 KV 以后」）。`SVD`、`ELBO`、`BCE` 没有登记，写成「截断奇异值分解」「负证据下界」「二元交叉熵」；`MATH500` 写成 MATH-500（`MATH` 已登记，`MATH500` 会被当成一个没登记的缩写）。
- Huginn（2502.05171）的设置和数字只在「Latent reasoning：连续思维与循环深度」那一页（第 3 批 E7）：本页只说它把前段的输出每一遍重新喂给循环块，并在 `loop-why` 的追问里链接过去。2510.14961 只用一句，指向 diffusion-lm 的 `dlm-vs-ar`。
- 2026 年 6 月以后的六篇（2606.04438、2609.01343、2610.07591、2611.05234、2611.39694，以及 preprints.org 上的综述）只在以「**追问」开头的段落里，按摘要的措辞带上限定：`SMELT` 是「closely matching」、机制是「可能」；`LoopMoE` 的「1 分多」和「初步的证据」；`ARLoop` 是「有竞争力」；Recurrent Looped Transformer 写明是合成的算法任务、单位是 bit；`TALA` 的 46.7% 是训练 loss、基线是 KV 预算相同的循环 + MLA，1.2B 的结果只在 v2。综述不是 arXiv，不进 `papers`，按标题写，「822 条经过核实的实证结论」照摘要。
- 数字的限定：Ouro 的「可比最多 12B」只在摘要，正文是 1.4B、2.6B 和 4B、8B 相当，表 8 里 2.6B 在 `ARC-C`、HellaSwag、Winogrande 上不如 `Gemma3 12B`；比较都是参数相同，走 4 遍的计算约是 4 倍；最初的 3T token 走 8 遍。Ouro 默认每一遍各存一份 KV，只留最后一遍是论文试过的解码时的做法（prefill 仍要 4 份，MATH-500 从 82.40 到 80.40）。MoR 的 2.06 倍是走 4 遍、最大 batch、360M、不算更新 KV 的时间，1.7B 的补充实验只在 v3。Relaxed Recursive 的 58.4 对 58.6 是秩 512 的放松版本；Stepwise 只对严格共享最好。Universal Transformer 的 +0.9 `BLEU` 没有用 `ACT`。`ALBERT` 的 18M 对 334M 同时来自共享和嵌入分解。`MELT` 的数是 v3（v1 没有滑动窗口，数也不同）。
- 记号：循环块走 $r$ 遍，三段的层数 $l_P$、$l_R$、$l_C$（和 latent-reasoning 页的 $\ell_R$ 同义），MoR 的递归次数 $N_r$、容量 $k$、上下文长度 $N_{\text{ctx}}$（2507.10524 的记号）。公式里不用 `\qquad`（Global Constraints），间隔用 `\quad`。
- 维度表 5 列，单元格要短（1280 上的余量 112px）。三个面板不是演变关系，不画箭头。

- [ ] **Step 9: 反向链接和描述**

`src/content/topics/reasoning/latent-reasoning.mdx`，「循环深度」一条的末尾：

原文：

```markdown
并证明循环模型能用 $T$ 遍模拟 $T$ 步 CoT。
```

改成：

```markdown
并证明循环模型能用 $T$ 遍模拟 $T$ 步 CoT。循环 Transformer 的架构设计和预训练见「循环 Transformer：参数共享的深度与 Mixture-of-Recursions」那一页。
```

`src/content/topics/reasoning/latent-reasoning.mdx`，`related`：

原文：

```markdown
related: [chain-of-thought, cot-faithfulness]
```

改成：

```markdown
related: [chain-of-thought, cot-faithfulness, looped-transformers]
```

`src/content/topics/architectures/diffusion-lm.mdx`，`dlm-vs-ar` 里 2510.14961 那段的末尾：

原文：

```markdown
`Huginn-0125` 见「Latent reasoning：连续思维与循环深度」那一页。
```

改成：

```markdown
`Huginn-0125` 见「Latent reasoning：连续思维与循环深度」那一页，循环 Transformer 本身见「循环 Transformer：参数共享的深度与 Mixture-of-Recursions」那一页。
```

`src/content/topics/architectures/diffusion-lm.mdx`，`related`：

原文：

```markdown
related: []
```

改成：

```markdown
related: [looped-transformers]
```

`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`，第 43 行末尾：

原文：

```markdown
、NSA/DSA、diffusion LM |
```

改成：

```markdown
、NSA/DSA、diffusion LM、循环 Transformer（Universal Transformer、MoR、Ouro） |
```

`src/content/modules.yaml`，`architectures` 的描述：

原文：

```markdown
稀疏 attention 与 diffusion 语言模型。
```

改成：

```markdown
稀疏 attention、diffusion 语言模型与循环 Transformer。
```

`latent-reasoning` 不改 `reviewed`、`updated`。

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/looped-transformers.spec.ts tests/e2e/latent-reasoning.spec.ts tests/e2e/diffusion-lm.spec.ts tests/e2e/samples.spec.ts tests/e2e/glossary.spec.ts`
Expected：`61 page(s) built`；`162 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面（Task 4 加的 diffusion-lm 一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
looped-transformers 的 `shared`（循环和 MoR 面板循环块的格子和 `mor_forward` 里调用循环块的一行）、`exit`（MoR 面板退出以后跳过的格子和写回、没留下的 token 状态不变的一行）、`route`（MoR 面板最上面每个 token 过几层的那一行、「每个 token 过 4 到 8 层」那一行读数和 router 取 topk 的一行）、`kv`（三个面板「KV 存几份」那一行和维度表的 KV 一列，没有代码）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」那一句，在 `coding/mlp_backprop.py` 前面（Task 4 加的 `architectures/diffusion_lm.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`architectures/looped_transformers.py`（Mixture-of-Recursions 一段序列的前向，expert choice 加层级筛选，PyTorch；测试检查所有 token 每一遍都留下时等于手动展开的循环，退出的 token 不能回来、状态不再变，循环块只看见留下的 token 并按原来的顺序排好，送进去的 token 总数等于各 token 的深度之和，router 的打分乘在循环块的输出上，并和 looped-transformers 图里的玩具用同一张打分表）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  84 passed (84)`、`Tests  607 passed (607)`（本任务不加单元测试）；pytest `408 passed`；`61 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`785 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 79、对比 48、计算 44、开放 53、手撕 39，共 263 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色" src/content/topics/architectures solutions/architectures | grep -v "/moe"`
Expected：没有输出。另外本页「少」和「倍」不在同一行：`grep -n "倍" src/content/topics/architectures/looped-transformers.mdx | grep -c "少"` 输出 `0`。

Run: `grep -nwE "LBL|EP|SAE|GDN|HLA|dLLM|MDLM" src/content/topics/architectures/looped-transformers.mdx src/content/topics/architectures/diffusion-lm.mdx src/content/topics/architectures/sparse-attention.mdx | grep -v "{ title:"`
Expected：没有输出。

Run: `grep -c "qquad" src/content/topics/architectures/looped-transformers.mdx`
Expected：`0`。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/architectures/looped-transformers.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
grep -n "26\(0[6-9]\|1[0-2]\)\.[0-9]\{5\}" "$f" | grep -v "{ title:" | grep -v "\*\*追问"
```

Expected：`looped-transformers.mdx [] [] True`、`[]`，第三条没有输出（2026 年 6 月以后的 id 所在的行都以「**追问」开头）。

- [ ] **Step 13: 量表格和公式**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`（另开一个终端），然后在仓库根目录就地运行：

```bash
for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs architectures/looped-transformers/; done
```

Expected：1280 一行 `tables=[{"cw":760,"nat":648,"slack":112}] displays=5 cut=0 minDisplaySlack=427`；390 一行 `pageOverflow=0 scrollingDisplays=0`。演练时量到的每个公式的余量：推导里的四个（Universal Transformer 的一步、前段–循环块–后段、MoR 式 2.1、Ouro 的熵正则目标）1280 上 429、427、431、471px，390 上 19、17、21、61px；`loop-cost` 答案里的 $2^{15} \times 160\,\mathrm{KiB}$ 1280 上 554px，390 上 144px。前段–循环块–后段那一个用 `\qquad` 时 390 上是 −22px。

- [ ] **Step 14: 人工看一遍**

预览还开着，打开 `http://127.0.0.1:4399/architectures/looped-transformers/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗）：
- 三个面板并排（390 上下排），没有箭头：最上面一行「层数」和 6 个数（MoR 是 8 4 6 8 6 4），左边 8 个行名（标准是 L1 到 L8；循环、MoR 是前段、块 1、块 2 ×3、后段），循环和 MoR 的右边有「第 1 遍」到「第 3 遍」三个括号。紫色是独立的层，主色是循环块；MoR 里 token 1、5 第 2、3 遍是虚线空格，token 2、4 第 3 遍是虚线空格。读数四行：独立的层 8/4/4，每个 token 过 8 层 / 8 层 / 4 到 8 层，层计算 48/48/36 次，KV 48/48/36 份。
- 维度表 5 列：独立参数（整列高亮）、等效深度、每 token 计算、KV、是否自适应；三行是标准、循环、MoR。390 上表格可以横向滚动，页面本身不横向滚动。
- 把鼠标移到 MoR「每个 token 过 4 到 8 层」那一行（手机上点一下）：最上面那一行数字变成主色加粗，读数这一行高亮，「手撕」里取 topk 的一行高亮，其余联动的元素变淡；移到虚线空格：MoR 的虚线空格和 `h = h.index_copy(0, idx, out)` 一行。
- `loop-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」；本页没有手撕题，「手撕」一节有代码。页尾的警示框在暗色主题下看得清。
- 模块页 `/architectures/` 有十张卡片，本页排第十，写「5 道面试题 · 含手撕」，模块描述以「…稀疏 attention、diffusion 语言模型与循环 Transformer。」结尾。`/reasoning/latent-reasoning/` 的「循环深度」一条末尾有指过来的一句，「相关知识点」里有本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 15: 提交**

```bash
git add solutions/architectures/looped_transformers.py solutions/architectures/test_looped_transformers.py tests/e2e/looped-transformers.spec.ts src/content/topics/architectures/looped-transformers.mdx src/content/topics/architectures/diffusion-lm.mdx src/content/topics/reasoning/latent-reasoning.mdx src/content/modules.yaml docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md README.md
git commit -m "feat: looped-transformers topic, the tenth page of the architectures module, with cross-layer sharing, the prelude, looped block and coda, Mixture-of-Recursions routing and its KV, parameter- and compute-matched comparisons, and an MoR forward pass in PyTorch, tests and E2E; link it from latent-reasoning and diffusion-lm; name it in the spec and the module description"
```

---

## 依赖已有页面的原文

下面 11 条原文在 7c 开始以前就在仓库里（spec、第 1 批以来的各份计划写的），一共用了 17 次：README 里 9 次（三条各 3 次），`src/data/glossary.ts`、attention-variants、hybrid-architectures、`tests/e2e/hybrid-architectures.spec.ts`、spec、`modules.yaml` 里各 1 次，latent-reasoning 里 2 次。计划作者在 `main` 的 `d5101aa`（7b 合并、审核修正和终审修正都做完）上逐条确认过，每条都恰好出现一次。同一条原文用了几次的（README 的三条），每次插入以后原文还是恰好一次、位置不变，后面的任务照样对得上。

`main` 在 7c 开始前还可能有只改措辞的提交。开始前在本分支上跑一遍，每行都应该打印 `1`：

```bash
grep -cF '  - `MlpBackpropStepper`（' README.md
grep -cF 'mlp-backprop 的计算图节点' README.md
grep -cF '、`coding/mlp_backprop.py`（NumPy' README.md
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("  ],\n  ignore: [\x27KB\x27, \x27MB\x27, \x27GB\x27, \x27TB\x27],"))'
grep -cF 'related: [rope, attention-basics, qk-norm, params-flops]' src/content/topics/transformer/attention-variants.mdx
grep -cF 'related: [linear-attention, mamba-ssm, deltanet-family, gated-attention]' src/content/topics/architectures/hybrid-architectures.mdx
grep -cF "  const others = ['architectures/linear-attention', 'architectures/mamba-ssm', 'architectures/deltanet-family', 'transformer/gated-attention'];" tests/e2e/hybrid-architectures.spec.ts
grep -cF '并证明循环模型能用 $T$ 遍模拟 $T$ 步 CoT。' src/content/topics/reasoning/latent-reasoning.mdx
grep -cF 'related: [chain-of-thought, cot-faithfulness]' src/content/topics/reasoning/latent-reasoning.mdx
grep -cF '、NSA/DSA、diffusion LM |' docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md
grep -cF '稀疏 attention 与 diffusion 语言模型。' src/content/modules.yaml
```

有一条打印 `0`（或大于 `1`）时，按下面对应的一条处理：意思不变、位置不变，只把原文换成文件里现在的写法；改了什么记进「7c 决定」。`related` 一行对不上时（别的提交加了知识点），在当时的列表末尾加上本计划要加的知识点，并确认不超过 8 个。

1. **README 图组件清单**（Task 1、3、5）：三条新的组件说明都加在 `MlpBackpropStepper` 那一条前面（清单里最后一个图组件），按 Task 1、3、5 的顺序。对不上时，加在清单最后一条图组件的前面。
2. **README 联动 key 清单**（Task 2、4、6）：都加在「mlp-backprop 的计算图节点」前面（清单里最后一个页面，7b 加的 hybrid-architectures 一段后面），按 Task 2、4、6 的顺序。对不上时，加在清单最后一个页面的前面，句号不动。
3. **README「现有的解法」**（Task 2、4、6）：都加在 `、`coding/mlp_backprop.py`（NumPy` 前面（7b 加的 `architectures/deltanet_family.py` 后面）。对不上时，加在最后一个 `architectures/` 解法的后面。
4. **`src/data/glossary.ts` 词条列表的末尾**（Task 2）：`NSA`、`DSA` 依次加在词条数组的最后一条（7b 加的 `SWA`）后面、`],` 之前。`ignore` 那一行变了时，同样加在数组的 `],` 前面；某个缩写已经登记时不重复加，只确认它的 `topic` 是 `sparse-attention`。
5. **attention-variants 的 `related`**（Task 2，`reviewed: true`）：末尾加 `sparse-attention`。`reviewed`、`updated` 不动。
6. **hybrid-architectures 的 `related`**（Task 2）：末尾加 `sparse-attention`。
7. **hybrid-architectures 的 spec 里 `others` 的列表**（Task 2）：列表末尾加 `'architectures/sparse-attention'`。这条测试被改写时，只要求它在逐个查「相关知识点」的那条测试里也查 sparse-attention：对方页面的「相关知识点」有 hybrid-architectures，对方的正文有「混合架构：线性层与 attention 层怎么配比」（sparse-attention 的 `sparse-attn-savings` 写了）。测试名不改。
8. **latent-reasoning「循环深度」一条的末尾**（Task 6）：在「并证明循环模型能用 $T$ 遍模拟 $T$ 步 CoT。」后面加「循环 Transformer 的架构设计和预训练见「循环 Transformer：参数共享的深度与 Mixture-of-Recursions」那一页。」。这一句被改写时，加在讲循环深度（2502.05171）那一条的末尾（`looped-transformers.spec.ts` 只查 latent-reasoning 的正文里有这个标题）。
9. **latent-reasoning 的 `related`**（Task 6）：末尾加 `looped-transformers`。
10. **spec 第 43 行**（Task 6）：architectures 那一行的最后一格末尾、` |` 前面加「、循环 Transformer（Universal Transformer、MoR、Ouro）」。这一格被改写时，同样加在这一格的末尾。
11. **`modules.yaml` 里 architectures 的描述**（Task 6）：句末改成「稀疏 attention、diffusion 语言模型与循环 Transformer。」。描述被改写时，保证它以这一句结尾（`looped-transformers.spec.ts` 查模块页的 `main` 里有这句）。

另外 2 处原文是本计划 Task 4 写的，照抄 Task 4 就一定对得上：diffusion-lm 的 `related: []` 和 `dlm-vs-ar` 里「`Huginn-0125` 见「Latent reasoning：连续思维与循环深度」那一页。」一句（Task 6 改）。

## 已知的取舍

- **对比题（Design decision 3，E12）。** diffusion-lm 是 Stepper 页，也写了一道对比题 `dlm-compare`（第 4 步和第 5 步），照 6a–7b 的做法。用户不同意时，把 `dlm-compare` 的 `type` 改成「概念」、题干去掉「对照本页「图示」一节，」，`diffusion-lm.spec.ts` 里 `.qi__fig` 和 `data-type="对比"` 的计数改成 0；题库变成概念 80、对比 47。
- **looped-transformers 有「手撕」一节、没有手撕题（Design decision 7）。** D 表里手撕是可选的；`mor_forward` 和 9 个测试放进了 `## 手撕`，题目照前沿文件的 5 题（概念 2、对比、计算、开放各 1）。模块页的卡片写「含手撕」，首页「手撕代码」的卡片多 1 个知识点、不多题。用户想要手撕题的话，可以另加一道 `loop-impl`（题数变成 6），或者把 `loop-mor` 改成手撕题。
- **`MoBA`、`MoR` 直接写，没有放进反引号（Design decision 9）。** 前沿文件 D 节第 3 条建议放反引号；两个名字都在标题里（D49 不能有反引号），正文和标题写法一致。`MSA`、`CSA`、`HCA`、`QSA`、`SMELT`、`TALA` 照前沿文件放进反引号。
- **diffusion-lm 的 `related` 只有 looped-transformers（E14）。** 依据是 2510.14961（循环深度模型的并行采样器和 diffusion 语言模型的联系），是本模块里最弱的一条；两页的追问互相指过去。用户觉得牵强时，两边的 `related` 都去掉（looped-transformers 剩 `[latent-reasoning]`），两个 spec 里查 `related` 的断言一起改，正文的指向可以留着。
- **改了 7b 页面的 spec。** hybrid-architectures 的 `related` 加了 `sparse-attention`，它的 spec 逐个查「相关知识点」，所以 `others` 的列表加一项；测试名（「…the three linear pages and gated-attention point here」）不改，少动一处 7b 的文字。
- **attention-variants（`reviewed: true`）只加 `related`。** 依据是 DSA 建在 MLA 的 MQA 模式上（2512.02556 §2.1 核对过）；正文不加指向，sparse-attention 的推导按标题指过去。
- **Ouro 和 `MELT` 的复现问题。** `MELT`（2605.07721 v3）的附录说没能完全复现 Ouro 的结果，并说 Ouro 公开的代码不会真的提前退出；页面写明是 `MELT` 的附录说的、`MELT` 的作者推测的原因，不当成定论。`MELT` 表 3 的最大 batch 一列和表 10 对不上、HLE 的数和「所有非数学基准更好」的说法矛盾，页面都不写。
- **循环模型的综述不在 arXiv 上。** preprints.org 的那篇只在 `loop-matching` 的一段追问里按标题提及，数字来自 Crossref 记录里的摘要（preprints.org 的页面挡了自动访问），不进 `papers`。
- **只读了摘要的论文（Design decision 15）。** 2026 年 6 月以后的 15 篇都只在面试追问里，措辞照摘要；`HISA`、`MISA` 早于窗口，但只读了摘要和结果句，页面只用了这些句子里的数。
- **三张图都是示意（E13）。** 打分、置信度表和容量都是随手取的，规模取得很小（16 个 token、8 个 token 的回答、6 个 token 和 8 层），不对应真实模型；图里的数都按规则精确算出（`src/lib/`），图注写「示意」，并写出论文里的真实配置（NSA 的选择块长 64、窗口 512，DSA 选 2048 个 token）。
- **Stepper 第 5 步在 390 上折行。** 标题「⑤ block diffusion：块和块之间从左到右，块内去噪」和第 3 行读数在 390 宽时折成两行，折在词和词之间；1280 上都是一行。改短要同时改组件、单元测试和 E2E，没有改。
- **推理部署（inference）、长上下文（long-context）、多模态（multimodal）等模块还不存在。** 本计划的新页面只写事实，不指向它们（Design decision 13）。
- **演练的日志和本计划的备份在同一个目录。** `.superpowers/sdd/7c-logs/` 里已经有计划作者的日志和快照；执行时的备份文件名（`*.py.bak`、`*.ts.bak`）和它们不冲突。

## Self-review

- **覆盖：** 前沿文件 D 表第 8–10 行的知识点、order、图、手撕、题数都有对应的任务（Task 1–6）；D 节之后「7c」一条的反向链接（attention-variants、latent-reasoning、spec 第 43 行、`modules.yaml`）在 Task 2 和 Task 6，建议的 `related` 都做了（hybrid-architectures 的 `sparse-attention` 在 Task 2）；缩写（登记 `NSA`、`DSA`；不写 `dLLM`、`MDLM`、`GDN`、`HLA`、`LBL`、`EP`）在 Task 2 和每个页面任务的完整检查里；写作口径（稀疏 attention 不省 KV、$1/t$ 的出处、参数相同和计算相同分开、总参和激活参数都写、单一设置写明设置）在 Design decision 10 和三页的内容里；[记忆] 的条目都在「核对过的数字」里；E6–E15 都在 Design decisions 里有对应的一条；「7b 审核后确认的事实」（颜色词、自相矛盾的数、比较对象、符号定义、面板说明一行）在 Global Constraints 里，三页按它查过。
- **占位：** 计划里没有「TBD」「待补」；每个新文件都给了完整内容，每处修改都有原文和改成。
- **一致性：** 联动 key 在图（`src/lib/`、组件）、单元测试、解法的 `@hl`、MDX 的维度表和图注、E2E、README 里写法一致（`block`、`win`、`token`、`kv`；`pred`、`keep`、`block`；`shared`、`exit`、`route`、`kv`）。TS 和 Python 是同一组规则，测试锁定的数相同：16 个 key 的打分（`SP_IMP` / `IMP`）和 MoBA、DSA 选出的格子；置信度表（`DLM_CONF` / `CONF`）和两种模式揭开的顺序（0 和 7、1 和 6、3 和 5、2 和 4；0 和 1、2 和 3、5 和 7、4 和 6）；打分表（`LP_SCORES` / `SCORES`）和每个 token 的遍数 3、1、2、3、2、1。
- **数字：** 每个任务的 Vitest、pytest、页面、E2E、题库数字和「预期的数字」一节一致，增量逐个任务对过（8 + 12 + 8 个单元测试，11 + 13 + 9 个 pytest，sparse-attention、looped-transformers 各 18 个 E2E、diffusion-lm 16 个，5 + 5 + 5 道题）。
- **重放：** 计划的文字在 `d5101aa` 的一份新副本上从 Task 1 重放到 Task 6，最后的 tree 和演练树逐字节相同（见「7c 决定」）。
