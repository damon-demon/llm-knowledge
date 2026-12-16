# Plan 5c：对齐与 RL 模块的 GRPO 一族（grpo-variants、loss-aggregation、entropy-collapse）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 2 批的第三份计划（D21：对齐与 RL 共 13 个新知识点，分 5a–5d 四份）。5c 写 GRPO 一族的三个知识点，并按前沿文件 A5 处理已有的 ppo-dpo-grpo 页：
- `align-grpo-variants`（id 不变）改成短版和指向 grpo-variants（A5.1、D20），题型从「对比」改成「概念」（见 Design decision 8）；
- 正文「之后的改进」加 CISPO 一条和指向，papers 加 MiniMax-M1（A5.5）；
- 补上 grpo-variants 的反向链接（A5.6）。

缩写新登记的只有 `CISPO`；`RLOO`、`DAPO`、`GSPO` 的 topic 改到 grpo-variants。做完以后对齐与 RL 模块有 11 个知识点、59 道题。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「5c 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `grpo-variants`（GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO，以 DAPO 为重点） | 9 | `<Compare>` 四个面板（`GrpoVariantPanel`）：Dr. GRPO、DAPO、GSPO、CISPO 各一个，每个面板是 GRPO 目标的五项（基线、std、聚合、比值、clip），这个变体改掉的两项用警示色；维度表 6 行（GRPO、RLOO 和四个变体）× 5 列 | PyTorch：RLOO 和 Dr. GRPO 的优势、DAPO 的 dynamic sampling、超长惩罚和 loss（非对称 clip、token 级平均）、GSPO 的序列级比值和 loss、CISPO 的 loss | 6 |
| `loss-aggregation`（token 级与序列级 loss 聚合） | 10 | 可调图（`AggWeightsExplorer`）：拖动一条正确回答和一条错误回答的长度，GRPO、DAPO、Dr. GRPO 三行矩形，宽是长度、高是每个 token 的权重、面积是这条回答的总权重 | PyTorch：按回答平均、按题平均、整个 batch 按 token 平均、除以常数、Balanced Aggregation；测试用自动求导读出每个 token 的权重 | 4 |
| `entropy-collapse`（熵塌缩与 clip-higher） | 11 | 可调图（`ClipHigherExplorer`）：拖动 $p_\text{old}$、$\varepsilon_\text{low}$、$\varepsilon_\text{high}$，阴影是 clip 之内还有梯度的 $p_\text{new}$ 范围，虚线是对称 $\varepsilon = 0.2$ 的上界 | PyTorch：clip 给新概率的上下界、数值稳定的 token 熵、逐 token 的协方差项、Clip-Cov 挑 token | 5 |

**Architecture:**
- **Task 1、3、5 是三张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `AggWeightsExplorer`、`ClipHigherExplorer` 是 Explorable（页面上 `client:visible` 水合）。真正画图的部分是命名导出的纯组件 `AggBars`、`ClipWedge`，单元测试直接渲染它们，不经过滑块。
  - `GrpoVariantPanel` 是静态组件，放在 Compare 面板里，不水合。面板的内容是 HTML（一个列表），不是 SVG。
- **Task 2、4、6 各写一个知识点：** PyTorch 解法和 pytest（`solutions/alignment-rl/`）、内容（MDX）、E2E。代码里带 `@hl` 的行和图联动。
- **ppo-dpo-grpo 只在 Task 2 里改**：`align-grpo-variants` 改短、「之后的改进」加 CISPO、papers 加 MiniMax-M1、`related` 加 grpo-variants。Task 4、6 只改 grpo-variants 页（指向新页的句子和 `related`）和 ppo-clip-gae 的 `related`。
- **缩写和 `related` 在用到的那个任务里登记、补齐。** 构建检查 `related` 必须双向，所以每个任务把两边一起改。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、PyTorch CPU。三个新解法都用 PyTorch，解法之间不互相导入；`test_grpo_variants.py` 从 `ppo_dpo_grpo` 导入 `grpo_advantages`、`grpo_loss` 做对照，`test_loss_aggregation.py` 从 `ppo_dpo_grpo` 导入 `grpo_loss`、从 `grpo_variants` 导入 `dapo_loss` 做对照。本地用 torch 2.12 验证过；CI 是 Python 3.13 + torch 2.15.0。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §5.2 头部字段、§5.3 手撕代码、§7.2 可调图、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch2-frontier.md`。相关的条目：
  - A 节：A9 grpo-variants、A10 loss-aggregation、A11 entropy-collapse；A5 ppo-dpo-grpo 的修改里 5c 做 A5.1（`align-grpo-variants` 改短）、A5.5（CISPO 一条和 MiniMax-M1）和 A5.6 里 grpo-variants 那条反向链接；A5.7（表格溢出）不用做：这张表现在在 1280 宽下还有 98px 余量。
  - B 节和 C 节里 2026 年 6 月以后的论文都只用摘要：2606.15455、2607.10169、2608.27982、2609.00444、2609.04063、2610.39295。
  - D 节：题数、图、手撕的分配和 order。
- 第 1 批约定和 5a、5b 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审、4b、4c、5a、5b 决定，尤其是「5a 审核后确认的事实」「5a 的教训」和「5b 决定」里给 5c 的 `related` 建议）。
- 上一份计划：`docs/superpowers/plans/2026-12-15-plan-5b-ppo-kl-dpo.md`，格式和检查顺序与本计划一样。
- 内容范例：`src/content/topics/alignment-rl/dpo-variants.mdx`（Compare 加静态面板、维度表）、`src/content/topics/alignment-rl/ppo-clip-gae.mdx`（Explorable）、`src/components/viz/Explorable.tsx`（`params` 和 render 函数）、`src/components/compare/Compare.astro`（`columns`、`rows`、`mobile="grid"`）。

**前置条件和分支：** 5b（到 `ae71f6b` 为止的 6 个任务和随后的事实核对修正）已经在 `main` 上；本计划提交在 `plan-5c-grpo-family` 分支上，执行也在这个分支上。开始前确认：

```bash
git switch plan-5c-grpo-family
test -f docs/superpowers/plans/2026-12-15-plan-5c-grpo-family.md && test -f src/content/topics/alignment-rl/dpo-variants.mdx && grep -q "related: \[zero-fsdp, rlhf-rlaif, reward-models, rlvr, ppo-clip-gae, kl-estimators, dpo-variants\]" src/content/topics/alignment-rl/ppo-dpo-grpo.mdx && grep -q "related: \[ppo-dpo-grpo, rlvr, kl-estimators\]" src/content/topics/alignment-rl/ppo-clip-gae.mdx && ! test -e src/content/topics/alignment-rl/grpo-variants.mdx && echo "ready for plan 5c"
```

Expected：打印 `ready for plan 5c`。没有打印就停下，找控制方确认分支。然后按下面「依赖 5b 的原文」一节逐条确认那 7 处原文在文件里恰好出现一次；有对不上的，按那一节的说明处理。

## Design decisions

1. **任务顺序和 order。** `GrpoVariantPanel`（Task 1）→ grpo-variants（2）→ `AggWeightsExplorer`（3）→ loss-aggregation（4）→ `ClipHigherExplorer`（5）→ entropy-collapse（6）。order 按前沿文件 D 节：grpo-variants 9、loss-aggregation 10、entropy-collapse 11，排在 rlvr（8）后面。loss-aggregation 和 entropy-collapse 都从 grpo-variants 展开（一个展开「长度聚合」那一项，一个展开「clip」那一项），`test_loss_aggregation.py` 还要导入 `grpo_variants.dapo_loss`，所以 grpo-variants 必须先做。
2. **每个知识点至少一张图，对比题只比图里画的东西。** 三页各一道对比题：`grpo-compare`（四个面板加维度表）、`agg-compare`（拖两条回答的长度）、`entropy-compare`（拖 $p_\text{old}$ 和两个 ε），题干都以「对照本页「图示」一节，…」开头。
   - grpo-variants 是几种方法并排比较，用 Compare 和维度表；loss-aggregation 和 entropy-collapse 要看的是「拖动一个量，权重或上界怎么变」，用 Explorable，没有维度表。
3. **grpo-variants 的图（Task 1，`GrpoVariantPanel`，D22）。**
   - 四个面板：Dr. GRPO、DAPO、GSPO、CISPO。每个面板从上到下是 GRPO 目标的五项，左边是名字（基线、std、聚合、比值、clip），右边是这一项在这个变体里的写法；改掉的两项用警示色边框和文字，其余照抄 GRPO（$\varepsilon = 0.2$）。最下面一行「和 GRPO 不同的 2 项」。
   - 每个变体正好改两项：Dr. GRPO 改 std（不除）和聚合（$1/(G \cdot L_\text{max})$）；DAPO 改聚合（$1/\sum_j|o_j|$）和 clip（$[0.8, 1.28]$）；GSPO 改比值（$s_i$ 序列级）和 clip（$\text{clip}(s_i)$）；CISPO 改聚合（和 DAPO 一样）和 clip（截断 stop-gradient 的权重）。DAPO 的另外两项改动（过滤全对全错的组、超长惩罚）改的是采样和奖励，不在目标的五项里，图注里写明。
   - GSPO 的聚合一行不标：$1/|y_i|$ 挪进了 $s_i$ 的指数，梯度里每个 token 的权重仍然是 $\frac{s_i\hat A_i}{G|y_i|}$（图注和 loss-aggregation 的 keyPoint 都这样写）。
   - 面板只有约 160px 宽，每项的值不超过 14 个等宽字符（演练时 1280 宽下最长的一项 `ρ_i,t token 级` 还剩 28.5px，390 宽的 2 × 2 网格里还剩 13px，都不折行）。
   - **面板之间没有箭头。** 四个变体都是直接从 GRPO 改出来的，不是演变关系，所以不写 `from`；Compare 在两个面板之间总会画一个空箭头，`viz.css` 的 `grv__` 一节用 `.cmp:has(.grv) .cmp__arrow { display: none; }` 只在这张图里去掉它，同时把四个面板设成等宽（`grid-auto-columns: minmax(0, 1fr)`）。`:has` 的先例是已有的 `.viz-explorable:has(.pfx)`。
   - 维度表 6 行（GRPO、RLOO、Dr. GRPO、DAPO、GSPO、CISPO）× 5 列（baseline、std 归一化、长度聚合、比值粒度、clip 方式），每列的 `hl` 和面板的行同名（`base`、`std`、`agg`、`ratio`、`clip`）。RLOO 只在表里：它把整条回答当一个动作，直接用策略梯度，后三列写「整条一个动作」「不用比值」「不 clip」。手机上 `mobile="grid"`（2 × 2）。
4. **loss-aggregation 的图（Task 3，`AggWeightsExplorer`）。**
   - 一组 $G = 2$ 个回答：一条正确（优势 +1）、一条错误（优势 −1）。两个滑块「正确回答的长度」「错误回答的长度」，200 到 2000，步长 200，初始 400 和 1600。
   - 三行：GRPO（$\frac{1}{G|o_i|}$）、DAPO（$\frac{1}{\sum_j|o_j|}$）、Dr. GRPO（$\frac{1}{G \cdot L_\text{max}}$，$L_\text{max} = 2000$）。每行两个矩形，正确回答在左（主色）、错误回答在右（警示色）；宽是长度，高是每个 token 的权重，面积就是这条回答的总权重。高度按每个 token 最大 $1/400$ 定比例（两条都是 200 时 GRPO 的高度是 $1/400$）。
   - 读数（HTML）是一张 3 × 4 的小表：每行的「正确 / 错误 每 token（×10⁻³）」和「正确 / 错误 总权重」。初始值 GRPO 1.25 / 0.31、0.50 / 0.50；DAPO 0.50 / 0.50、0.20 / 0.80；Dr. GRPO 0.25 / 0.25、0.10 / 0.40。
   - 联动 key `seq`、`token`、`const`：一行矩形、读数的一行和代码里 `sample_mean`、`prompt_mean`、`constant_norm` 的 return 一行。
5. **entropy-collapse 的图（Task 5，`ClipHigherExplorer`）。**
   - 横轴 $p_\text{old}$、纵轴 $p_\text{new}$，都是 0 到 1。阴影是 clip 之内还有梯度的范围：上边是 $A > 0$ 的上界 $\min(1, (1+\varepsilon_\text{high})p_\text{old})$（`data-hl="high"`），下边是 $A < 0$ 的下界 $(1-\varepsilon_\text{low})p_\text{old}$（`data-hl="low"`）；灰色虚线是对称 $\varepsilon = 0.2$ 的上界，细的对角线是 $p_\text{new} = p_\text{old}$；竖线标出当前的 $p_\text{old}$，两条界线上各有一个点。
   - 三个滑块：`p_old`（0.01 到 0.99，初始 0.01）、`ε_low`（0.10 到 0.40，初始 0.20）、`ε_high`（0.10 到 0.40，初始 0.28）。初始在 0.01 上：低概率 token 是这一页要讲的情形。
   - 读数（HTML，4 位小数）：「A > 0 上界 0.0128，只比 p_old 高 0.0028」「A < 0 下界 0.0080」「对称 ε = 0.2 时上界 0.0120」。上界不小于 1 时第一行写「不小于 1，等于不限」。
   - 上界大于 1 时点画在 $p_\text{new} = 1$ 上（`cy` 用 `Math.min(1, up)`），不跑出图。
6. **解法（`# @step` 分步，⚠️ / 💡 单独一行、说明它下面的那行代码，一行只写一个 `@hl`）。**
   - `grpo_variants.py`：`rloo_advantages`（baseline 一行 `@hl:base`）、`dr_grpo_advantages`（return 一行 `@hl:std`）、`keep_groups`、`overlong_penalty`、`dapo_loss`（clip 一行 `@hl:clip`、return 一行 `@hl:agg`）、`gspo_ratio`（`@hl:ratio`）、`gspo_loss`（clip 一行 `@hl:clip`）、`cispo_loss`（权重一行 `@hl:clip`、return 一行 `@hl:agg`）。8 步，2 个 ⚠️、2 个 💡，8 行 `@hl`。测试锁定页面上那道计算题的三组优势、除以 std 后每组优势的平方和都是 $G - 1$、Dynamic Sampling 只留下有对有错的组、超长惩罚的 5 个点、$\rho = 1.25$ 的 token 在 clip-higher 下还有梯度、token 级 loss 给每个 token 相同的权重、等长且对称 clip 时 DAPO 等于不带 KL 的 `grpo_loss`、GSPO 的比值是几何平均且不看 padding、GSPO 给一条回答的每个 token 相同的权重、GSPO 整条 clip、CISPO 保留 PPO 会 clip 掉的 token 的梯度、不 clip 时 CISPO 和 DAPO 梯度相同。
   - `loss_aggregation.py`：`sample_mean`（`@hl:seq`）、`prompt_mean`（`@hl:token`）、`batch_token_mean`（💡）、`constant_norm`（`@hl:const`）、`balanced_mean`。4 步，2 个 ⚠️、1 个 💡。测试用 `torch.autograd.grad` 读出每个 token 在 loss 里的权重，锁定页面上 400 / 1600 的例子，并和 `grpo_loss`、`dapo_loss` 对照。
   - `entropy_collapse.py`：`clip_bounds`（上界一行 `@hl:high`、下界一行 `@hl:low`）、`token_entropy`、`token_cov`、`clip_cov_keep`。4 步，2 个 ⚠️、2 个 💡。测试锁定计算题的数、均匀分布和 one-hot 的熵、bf16 输入、协方差的平均，并用有限差分核对「做一步自然策略梯度后熵的变化 ≈ $-\eta$ 乘上协方差」（softmax 策略、单步、精确的期望，不抽样）。
   - 三个文件只有 `@region:main` 里面的部分显示在页面上；每页的 `@hl` 名字不重复。
7. **ppo-dpo-grpo 的修改（A5，全在 Task 2）。**
   - `align-grpo-variants`：id 和题干不变，题型「对比」改成「概念」（见 Design decision 8）。答案留 GRPO 的目标公式，Dr. GRPO 一段（两种偏差，两处都去掉）、DAPO 一段（去掉 KL，四个改动各几个字），最后一句指向「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页。原来 DAPO 四项的展开、两种偏差的列表都挪到新页展开。E2E 检查短版里有新页的标题，而且这道题下面不再有「↑ 回看图示对比」（题型已经是概念）。
   - 正文「之后的改进」：GSPO 一条后面加 CISPO 一条和一句指向新页（A5.5）。papers 在 Dr. GRPO 后面加 MiniMax-M1（2506.13585，2025）。
8. **`align-grpo-variants` 的题型改成「概念」。** 这道题是 5b 以前写的「对比」题，但 ppo-dpo-grpo 页的图（三种方法各要几个模型）里没有画 GRPO 的变体，违反「对比题只比图里画的东西」（spec §7.3）；改短以后它只剩概念性的两段。对比放到 grpo-variants 的 `grpo-compare`。全站的对比题数因此 −1 +3（Task 2 后 21，Task 6 后 23）。
9. **联动 key**（见下表）。grpo-variants 的 `base`、`std`、`agg`、`ratio`、`clip`，loss-aggregation 的 `seq`、`token`、`const`，entropy-collapse 的 `high`、`low`；HTML 元素（面板的行、读数）的 `[data-hl-on]` 样式在各自的 CSS 一节里（`color-mix(in srgb, var(--link-hl) 22%, transparent)` 的底色），SVG 元素用全站的通用规则。
10. **缩写。**
    - Task 2 登记 `CISPO`（topic grpo-variants）；`RLOO`、`DAPO`、`GSPO` 的 topic 从 ppo-dpo-grpo 改成 grpo-variants。`GRPO`、`PPO`、`KL`、`AIME`、`MoE`（不是全大写）不动。
    - 正文里不要写的（都没登记）：`REINFORCE`（写「策略梯度」；论文标题里没关系）、`IS`（写「重要性采样权重」）、`TV`（写「全变差」）、`LM`、`A3B`（放进模型名的反引号里：`Qwen3-30B-A3B-Base`）、`SAPO`、`GAPO`、`RIPO`、`DPPO`、`DA3PO`、`SIGNBALANCE`、`HH`、`RAFT`、`TL;DR`。方法名和模型名放进反引号：`SAPO`、`GAPO`、`RIPO`、`Qwen2.5-32B`、`Qwen2.5-Math-7B`、`Qwen3-30B-A3B-Base`、`Qwen3-8B`、`DeepSeek-R1-Zero-Qwen-32B`、`Oat-Zero-7B`。ScaleRL、MiniMax-M1、Clip-Cov、KL-Cov、Routing Replay 不是全大写缩写，可以直接写。
    - 论文标题（`papers` 的 `title`）不检查：`REINFORCE`、`LLM`、`RLVR` 出现在标题里没关系。
11. **`related`（每个任务两边一起改）。**
    - Task 2：grpo-variants `[ppo-dpo-grpo, rlvr]`；ppo-dpo-grpo、rlvr 各加 grpo-variants。ppo-dpo-grpo 变成 8 个，是上限（RelatedGraph 的星形布局放 8 个）。
    - Task 4：loss-aggregation `[grpo-variants]`；grpo-variants 加 loss-aggregation。
    - Task 6：entropy-collapse `[grpo-variants, ppo-clip-gae]`；grpo-variants、ppo-clip-gae 各加 entropy-collapse（ppo-clip-gae 讲 clip 本身，entropy-collapse 讲 clip 对低概率 token 的副作用）。
    - 做完以后 grpo-variants 是 `[ppo-dpo-grpo, rlvr, loss-aggregation, entropy-collapse]`。
    - 5d 的页面（train-inference-mismatch、rl-scaling、reward-hacking）还不存在，不写；指向 Reasoning 模块的地方只写纯文字「Reasoning 模块」，不加链接（那个模块还没有页面）。5d 要补的 `related` 写在「5c 决定」里。
12. **范围。**
    - grpo-variants 讲五个方法，以 DAPO 为重点（D20）：DAPO 有一道概念题和一道开放题（Dynamic Sampling），推导一节写它的完整目标；`SAPO`（2511.20347）只在推导一节提一句。ScaleRL 的 loss 类型比较只引它的结论。
    - loss 聚合的展开放在 loss-aggregation；grpo-variants 只讲「各改了哪一项」，`grpo-compare` 的最后指向 loss-aggregation。
    - 熵和 clip-higher 的展开放在 entropy-collapse；grpo-variants 的 `grpo-dapo` 讲到 Clip-Higher 时指向它。
    - pass@k 之争和「RL 有没有扩展能力边界」留给 Reasoning 模块（D20），entropy-collapse 只在 `entropy-mitigation` 里写一句 2610.39295 的结论并说明在 Reasoning 模块展开。训推不一致、MoE 的 Routing Replay 细节留给 5d 的 train-inference-mismatch；grpo-variants 只写 GSPO 的动机。
13. **数字的来源和口径**（详见下面「核对过的数字」）。
    - 读了原文相关小节的：DAPO（2503.14476）§3.1–3.4、§4.1 和 Table 1；Dr. GRPO（2503.20783）§3.1–3.2、Table 2 的说明、附录 A 和 Listing 1；GSPO（2507.18071 v2）式 5–14 和 §5.1；MiniMax-M1（2506.13585）§3.1 和 Fig. 2；ScaleRL（2510.13786）§3.2 和 §4；2505.22617 的式 6、Lemma 1、Theorem 1–2、§4 和 Table 2；2605.04077 的式 19。
    - 其余论文只用 arXiv 摘要和前沿文件：RLOO（2402.14740）、2506.01939、2509.26114（v1 和 v2 的摘要都看过，页面用两版共有的结论）、2511.20347、2602.04879，以及 2026 年 6 月以后的 2606.15455、2607.10169、2608.27982、2609.00444、2609.04063、2610.39295。
    - 只在一篇论文、一个设置里看到的结论，正文写明设置，限定词照搬原文：例如 DAPO「从 `Qwen2.5-32B` 的预训练模型出发」、GSPO「在 `Qwen3-30B-A3B-Base` 上」、MiniMax-M1「在 `Qwen2.5-32B` 的预训练模型和 DAPO 的数学数据上」、2505.22617「在 11 个模型（4 个系列、0.5B 到 32B）上」「不做熵干预时」、2506.01939「在 `Qwen3-8B` 的推理回答里」。
    - keyPoint 写单篇论文的结论时带上 arXiv 号。
    - 所有计算出来的数字都由测试锁定，并用第二种方法（手算、另一段 Python）核对过。
14. **E2E 端口：** 一律用 4399（README 和 `playwright.config.ts` 的默认值），绝不碰 4321。新的 spec 不写只在一个项目里跑的 `test.skip`：布局在 desktop 和 mobile 上不同时，在同一个测试里按 `info.project.name` 分支，所以 skipped 一直是 11。

**联动 key（同一页里一个 key 只表示一种东西）：**

| 页面 | key | 图里 | 维度表 | 代码里 |
|---|---|---|---|---|
| grpo-variants | `base` | 四个面板的「基线」一行 | 「baseline」列（`key` 不设） | `rloo_advantages` 的 `baseline = …` |
| grpo-variants | `std` | 四个面板的「std」一行（Dr. GRPO 的标出） | 「std 归一化」列 | `dr_grpo_advantages` 的 return 一行 |
| grpo-variants | `agg` | 四个面板的「聚合」一行（Dr. GRPO、DAPO、CISPO 的标出） | 「长度聚合」列 | `dapo_loss`、`cispo_loss` 的 return 一行 |
| grpo-variants | `ratio` | 四个面板的「比值」一行（GSPO 的标出） | 「比值粒度」列 | `gspo_ratio` 的 return 一行 |
| grpo-variants | `clip` | 四个面板的「clip」一行（DAPO、GSPO、CISPO 的标出） | 「clip 方式」列 | `dapo_loss`、`gspo_loss` 的 `obj = …`，`cispo_loss` 的 `w = …` |
| loss-aggregation | `seq`、`token`、`const` | GRPO、DAPO、Dr. GRPO 那一行矩形，读数的那一行 | — | `sample_mean`、`prompt_mean`、`constant_norm` 的 return 一行 |
| entropy-collapse | `high`、`low` | 上界线、下界线和线上的点，读数的那一行 | — | `clip_bounds` 的 `upper = …`、`lower = …` |

**核对过的数字：**

图的读数（单元测试和 E2E 锁定）：
- grpo-variants（Task 1）：每个面板「和 GRPO 不同的 2 项」；GRPO 的五项是 `r_i − mean(r)`、`÷ std(r)`、`1/(G·|o_i|)`、`ρ_i,t token 级`、`[0.8, 1.2]`。
- loss-aggregation（Task 3，$G = 2$，每 token 的数以 $10^{-3}$ 为单位）：
  - 400 / 1600：GRPO $1/800 = 1.25$、$1/3200 = 0.3125$（显示 0.31），总权重 0.50 / 0.50；DAPO $1/2000 = 0.50$，总权重 0.20 / 0.80；Dr. GRPO $1/4000 = 0.25$，总权重 0.10 / 0.40。
  - 错误回答拖到 2000（E2E）：GRPO 错误回答 0.25；DAPO $1/2400 = 0.42$；Dr. GRPO 不变。两条都是 2000：三行一样，每 token 0.25。正确回答拖到 200、错误 2000：GRPO 正确回答 2.50。
- entropy-collapse（Task 5，4 位小数）：$p_\text{old} = 0.01$：上界 $1.28 \times 0.01 = 0.0128$（高出 0.0028）、下界 0.0080、对称上界 0.0120。E2E：$p_\text{old} = 0.99$：上界 $1.28 \times 0.99 = 1.2672$，读数写「不小于 1，等于不限」，点画在 $p_\text{new} = 1$ 上（`cy` 是 22）；$p_\text{old} = 0.9$：上界 1.1520、下界 0.7200、对称上界 1.0800；再把 $\varepsilon_\text{high}$ 调到 0.1：上界 0.9900，只比 $p_\text{old}$ 高 0.0900；$\varepsilon_\text{low}$ 调到 0.4：下界 0.5400。$1/1.28 \approx 0.78$：从这里起上界不小于 1。

解法和计算题（pytest 锁定）：
- grpo-variants（Task 2）：奖励 $(1, 0, 0, 0)$：均值 0.25，无偏 std 0.5，GRPO $(1.5, -0.5, -0.5, -0.5)$，Dr. GRPO $(0.75, -0.25, \dots)$，RLOO $(1, -1/3, \dots)$，是 Dr. GRPO 的 $4/3$ 倍；$(1, 1, 0, 0)$：std $\approx 0.577$，GRPO $\pm 0.866$，Dr. GRPO $\pm 0.5$，RLOO $\pm 2/3$。只减均值时两组优势的平方和是 0.75 和 1，除以无偏 std 以后都是 $G - 1 = 3$。超长惩罚（$L_\text{max} = 20480$、$L_\text{cache} = 4096$）：16384 以内 0，18432 是 −0.5，20480 以上 −1。$\rho = 1.25$、$A > 0$：对称 clip 下梯度 0，$\varepsilon_\text{high} = 0.28$ 时梯度正常。
- loss-aggregation（Task 4）：同上 400 / 1600 的权重，用自动求导读出；Balanced Aggregation 的式 19：$\frac{k}{G}\mathcal L_+ + \frac{G-k}{G}\mathcal L_-$。
- entropy-collapse（Task 6）：计算题同上；$p_\text{old} = 0.5$ 能多升 0.14，0.005 只能多升 0.0014（100 倍）；均匀分布的熵 $\log V$，one-hot 是 0；有限差分：步长缩小时，熵的变化和 $-\eta\,\mathrm{Cov}$ 的相对误差随之缩小。

论文里的数字（全文 = 读了原文相关小节；摘要 = 只读了 arXiv 摘要）：
- DAPO（2503.14476，全文）：从 `Qwen2.5-32B` 的预训练模型出发，奖励 ±1，去掉 KL（§2.3：长链推理时模型分布可能明显偏离初始模型）；$\varepsilon_\text{low} = 0.2$、$\varepsilon_\text{high} = 0.28$；$L_\text{max} = 20480$、$L_\text{cache} = 4096$；学习率 $10^{-6}$，每步 512 个 prompt × 16 个回答，每次 rollout 后 16 次梯度更新；Table 1（AIME 2024，avg@32，逐项累加）：朴素 GRPO 30、Overlong Filtering 36、Clip-Higher 38、Soft Overlong Punishment 41、token 级 loss 42、Dynamic Sampling 50；`DeepSeek-R1-Zero-Qwen-32B` 47，DAPO 用了它一半的训练步数。对称 clip 下 0.01 和 0.9 的 token 上界是 0.012 和 1.08；调大 $\varepsilon_\text{low}$ 会把低概率 token 压到 0、采样空间塌缩；按回答平均时熵和回答长度不健康地增长。
- Dr. GRPO（2503.20783，全文）：两种偏差（回答长度、std 带来的题目难度偏差）；附录 A：只减均值的优势和 RLOO 只差常数倍；Table 2 的说明和 Listing 1：不少开源 PPO 实现带长度偏差，按回答长度平均（如 OpenRLHF）或对整个 batch 的 token 平均（如 trl、verl）；修正是除以常数（代码里是最大生成长度，§3.2 说别的常数也行）；`Oat-Zero-7B` 从 `Qwen2.5-Math-7B` 出发，8 张 A100 训练 27 小时，AIME 2024 43.3%。
- GSPO（2507.18071 v2，全文）：$s_i = (\pi_\theta(y_i)/\pi_\text{old}(y_i))^{1/|y_i|}$；clip 范围 3e-4 / 4e-4（GRPO 的对照是 0.2 / 0.27）；被 clip 的 token 比例 GSPO 约 0.15、GRPO 约 0.0013，GSPO 仍然训练效率更高；`Qwen3-30B-A3B-Base` 上每次梯度更新后同一条回答激活的专家大约 10% 变了，GRPO 要靠 Routing Replay 才能收敛，GSPO 不需要；摘要：用在了最新的 Qwen3 模型上。
- MiniMax-M1（2506.13585，全文 §3.1）：CISPO 的式 4–7（截断重要性权重并 stop-gradient，不设下界）；However、Recheck、Wait、Aha 这类反思用的 token 概率低、比值大，PPO 第一次更新后就把它们 clip 掉；16 轮 off-policy 更新；Fig. 2：在 `Qwen2.5-32B` 的预训练模型和 DAPO 的数学数据上，CISPO 用一半的步数追平 DAPO。
- ScaleRL（2510.13786，全文 §3.2、§4）：超过 40 万 GPU 小时的消融，sigmoid 曲线拟合；按回答、按题、按 token 三种平均，按题平均渐近性能最高；loss 类型：GSPO 和 CISPO 的渐近性能明显高于 DAPO，CISPO 略好，最终 recipe 用 CISPO；在完整 recipe 上把 CISPO 换回 DAPO，渐近性能相近、效率差（B 2.01 对 1.77）；zero-variance filtering 只筛掉、不补采；通过率不低于 0.9 的题从之后的 epoch 里去掉（No-Positive-Resampling）；摘要把 loss 聚合、归一化、课程、off-policy 算法归为主要影响计算效率的设计。
- RLOO（2402.14740，摘要和前沿文件 A9）：RLHF 的设置下（reward model 给整条回答打分）把整条回答当作一个动作，baseline 用同一个 prompt 其余 $k-1$ 个样本的平均分，是无偏的估计；实验里 $k$ 取 2 和 4。
- 2505.22617（全文相关小节）：11 个模型（4 个系列、0.5B 到 32B），不做熵干预时 $R = -a\,e^H + b$；前 200 步（训练的 1/12）用掉 73% 的熵、拿到 76% 的提升，前 800 步拿到超过 93% 的提升；Lemma 1 和 Theorem 1–2（熵的变化约为 $-\eta\,\mathrm{Cov}$）；Clip-Cov 比例 $2\times10^{-4}$、区间 1 到 5；在 `Qwen2.5-7B` 和 `Qwen2.5-32B` 上平均成绩分别比 GRPO 高 2.0% 和 6.4%，熵保持在基线的 10 倍以上，32B 上 KL-Cov 把 AIME 2024 从 21.8 提到 36.8；熵奖励的系数 0.0001 和 0.001 几乎没有作用、0.01 让熵爆炸、0.005 能稳住熵但成绩没有超过基线。
- 2509.26114（摘要 v1、v2）：clip-low 提高熵、clip-high 降低熵；常用参数下 clip-high 占主导；奖励完全随机时熵也会下降。
- 2506.01939（摘要）：`Qwen3-8B` 的回答里约 50.64% 的 token 熵低于 0.01，只有 20% 高于 0.672；在 DAPO 里只对熵最高的 20% token 更新，32B 上 AIME 2024 +7.71、AIME 2025 +11.04。
- 2605.04077（全文式 19，摘要）：按 token 平均让正、负样本的总权重和长度绑定；Balanced Aggregation 正、负两侧分别 token 平均、按个数占比加权；在 DAPO 的框架里 6 个 benchmark 中 5 个更好。
- 摘要：2511.20347（`SAPO`，温度控制的平滑门代替硬 clip）、2602.04879（ratio clip 对低概率 token 罚得过重，改为直接约束分布差异）、2606.15455（多样性塌缩和过度训练）、2607.10169（`RIPO`，在黎曼几何下 clip）、2608.27982（难题优势放大）、2609.00444（`GAPO`，随优势调整 clip 边界）、2609.04063（GRPO 里的虚假优势）、2610.39295（pass@1 的提高都有 pass@k 的代价）。每条的措辞见页面；只写摘要里有的结论。

**维度表的余量（1280 宽，演练时用 Chromium 量的「放满需要的宽度」和框的宽度之差）：** grpo-variants 94px（放满要 666px，框宽 760px）。已有的页面里 glu-ffn 和 hyper-connections-attnres 只有 29px（本计划不改它们），ppo-dpo-grpo 98px（本计划只改它的题目和正文，不改表格），dpo-variants 272px。CI 的 Linux 字体大约宽 1.2%，94px 足够吸收。smoke 测试的检查是「不横向滚动」，余量只作参考。390 宽下三页都没有横向溢出。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/grpo-variants.spec.ts`。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。
  - 不加 `--host`，不绑定 `0.0.0.0`：所有本地服务只监听本机。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py` → `npm run build` → E2E 全量。每一步的预期输出写在任务里。每个任务结束时都跑 E2E 全量，只加单元测试的任务也一样：它的数字应该不变。本地 E2E 全量大约 50 秒，CI 大约慢一倍。
- **依赖：** 不新增任何 npm 或 Python 依赖。万一要改 npm 依赖，用 `npx -y npm@11.21.3 install …`（CI 的 Node 24 自带 npm 11.21.3）。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。
  - 做「确认测试抓得住典型的错误」那几步时，如果结果和预期对不上，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +` 再跑：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。
  - 这几步改的文件都还没提交：恢复要靠备份或手动改回，**不要用 `git checkout` / `git restore`**，那会把同一任务里其他还没提交的修改也一起冲掉（演练时就这样丢过一次）。最稳的做法是改之前 `cp <文件> /tmp/<文件名>.bak`，看完 `cp` 回来。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/grpo-variants`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法的测试按文件名 import 同目录的解法（`from grpo_variants import dapo_loss`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 头部：`reviewed: false`、`updated: 2026-12-16`；不用 YAML 锚点和 `<<:` 合并键。
  - `related` 只能指向已经存在的知识点，而且必须双向：A 列了 B，B 也要列 A。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`grpo-`、`agg-`、`entropy-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 每个知识点至少一张图（spec §1）。「对比」题只写本页图示里真的画出来的对比：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`2609.04063` 是 2026）；没有 arXiv 编号的博客用 `url` 和发表的年份。
  - 2026 年 6 月以后的论文，事实只能来自 `.superpowers/sdd/phase2-batch2-frontier.md` 或 arXiv 原文（本计划只用了摘要）。只在一个设置里测过的结论，写明设置（「在 X 上」），限定词照搬原文。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。
    - 代码、公式、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 label 和题目都要算。glossary 自己的 `desc` 构建不查，按正文的规则写。
    - 本计划新登记的只有 `CISPO`。
    - 正文里不要写 Design decision 10 列出的那些没登记的词。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」，不写「缩小 x 倍」；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`dapo_loss`、`grpo_loss`）。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「PPO、DPO 与 GRPO」「PPO 细节：clip、GAE 与 value model」「RLVR：可验证奖励的 RL」「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」「token 级与序列级 loss 聚合」「熵塌缩与 clip-higher」。
  - 指向还没有页面的模块（Reasoning）只写纯文字，不加链接。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出，在 1280 宽下检查维度表。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。Compare 的单元格不要以 `+ ` 开头，每格大约 14 个汉字以内。正文里公式以外不要写 `{`、`}`。
  - 任何题目和答案都不能包含 `repeat_interleave`。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`、`--on-accent`（主色方块上的字，通用规则已经处理）。本计划没有新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`grv__`（Task 1）、`agx__`（Task 3）、`chx__`（Task 5）。
  - HTML 元素（面板的行、读数）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点（任务里给出的组件已经这样写了，单元测试的字符串按它写）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落）。
  - 代码块末尾的换行只是排版，不算在原文里。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。
  - 引用 5b 写的或改过的文字的原文都很短，列在「依赖 5b 的原文」一节里；对不上时按那一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`alignment-rl/grpo-variants/`）。
- **分支与提交：** 在 `plan-5c-grpo-family` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/grpo-variants.ts`、`src/components/viz/GrpoVariantPanel.tsx`、`tests/unit/grpo-variants.test.tsx`（新） | grpo-variants 的 Compare 面板 | 1 |
| `src/styles/viz.css`（末尾追加） | `grv__`、`agx__`、`chx__` 各一节 | 1、3、5 |
| `solutions/alignment-rl/grpo_variants.py` + `test_grpo_variants.py`（新） | RLOO、Dr. GRPO、DAPO、GSPO、CISPO | 2 |
| `src/content/topics/alignment-rl/grpo-variants.mdx`（新，Task 4、6 改） | 知识点内容 | 2、4、6 |
| `src/lib/loss-aggregation.ts`、`src/components/viz/AggWeightsExplorer.tsx`、`tests/unit/loss-aggregation.test.tsx`（新） | loss-aggregation 的可调图 | 3 |
| `solutions/alignment-rl/loss_aggregation.py` + `test_loss_aggregation.py`（新） | 五种聚合方式 | 4 |
| `src/content/topics/alignment-rl/loss-aggregation.mdx`（新） | 知识点内容 | 4 |
| `src/lib/clip-higher.ts`、`src/components/viz/ClipHigherExplorer.tsx`、`tests/unit/clip-higher.test.tsx`（新） | entropy-collapse 的可调图 | 5 |
| `solutions/alignment-rl/entropy_collapse.py` + `test_entropy_collapse.py`（新） | clip 的上下界、token 熵、协方差、Clip-Cov | 6 |
| `src/content/topics/alignment-rl/entropy-collapse.mdx`（新） | 知识点内容 | 6 |
| `src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（改） | `align-grpo-variants` 改短、CISPO 一条、papers、`related` | 2 |
| `src/content/topics/alignment-rl/rlvr.mdx`、`ppo-clip-gae.mdx`（改） | `related` | 2、6 |
| `src/data/glossary.ts`（改） | `CISPO` 和三个 topic | 2 |
| `tests/e2e/grpo-variants.spec.ts`、`loss-aggregation.spec.ts`、`entropy-collapse.spec.ts`（新） | 每个新知识点的 E2E | 2、4、6 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–6 |


## 预期的数字

**基线（假设）：** 本计划在 `ae71f6b`（5b 的 Task 6，含 5b 到那时为止的修正）的副本上逐个任务演练过；写完计划时 `main` 上又多了两个 5b 的修正（`56c32cd` dpo-variants、`9bce59f` ppo-clip-gae 的一个 stat），它们不碰「依赖 5b 的原文」里的 7 处，测试个数也不变（pytest 在 `9bce59f` 上仍是 176）。那里的数字是 Vitest 382、pytest 176、31 页、E2E `383 passed`、`11 skipped`、题库 119 道（概念 43、对比 21、计算 22、开放 17、手撕 16）。

> pytest 是 176，不是 5b 计划写的 173：5b 的事实核对修正（`c03ea6d`、`ed47ec4`）在 `test_ppo_clip_gae.py`、`test_kl_estimators.py` 里加了测试。5b 之后如果还有修正改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时（Task 6 后的全量 E2E 是 `423 passed`、`11 skipped`，约 52 秒）：

| 任务结束后 | Vitest | pytest | 页面 | E2E passed / skipped | 增量从哪来 |
|---|---|---|---|---|---|
| 开始前（ae71f6b） | 382 | 176 | 31 | 383 / 11 | — |
| Task 1 | 388 | 176 | 31 | 383 / 11 | `grpo-variants.test.tsx` 6 个 |
| Task 2 | 388 | 193 | 32 | 399 / 11 | `test_grpo_variants.py` 17 个；`grpo-variants.spec.ts` 7 个 × 2 个项目 + samples 2 个 |
| Task 3 | 396 | 193 | 32 | 399 / 11 | `loss-aggregation.test.tsx` 8 个 |
| Task 4 | 396 | 200 | 33 | 411 / 11 | `test_loss_aggregation.py` 7 个；`loss-aggregation.spec.ts` 5 个 × 2 + 2 |
| Task 5 | 403 | 200 | 33 | 411 / 11 | `clip-higher.test.tsx` 7 个 |
| Task 6 | 403 | 207 | 34 | 423 / 11 | `test_entropy_collapse.py` 7 个；`entropy-collapse.spec.ts` 5 个 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`（Design decision 14）。

**站点级的数字：**
- 题库：Task 2 后 125 道（概念 46、对比 21、计算 23、开放 18、手撕 17），Task 4 后 129 道（47、22、24、18、18），Task 6 后 134 道（概念 48、对比 23、计算 25、开放 19、手撕 19）。5c 加了 15 道：grpo-variants 6、loss-aggregation 4、entropy-collapse 5，每页一道手撕题；`align-grpo-variants` 从对比改成概念（Task 2 的对比题 21 = 21 − 1 + 1）。
- 首页卡片：对齐与 RL 从「8 个知识点 · 44 题」到 Task 2 后「9 · 50」、Task 4 后「10 · 54」、Task 6 后「11 个知识点 · 59 题」；手撕代码从「18 个知识点 · 21 题」到「19 · 22」「20 · 23」「21 个知识点 · 24 题」（三页都有「手撕」一节和一道手撕题）；Transformer 不变，「11 个知识点 · 56 题」。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6 的完整检查用 `grep` 核对一次题数，Task 6 的「人工看一遍」看一次首页。


---

### Task 1: grpo-variants 的图（`GrpoVariantPanel`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/grpo-variants.ts`、`src/components/viz/GrpoVariantPanel.tsx`、`tests/unit/grpo-variants.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Compare` / `ComparePanel`（`src/components/compare/`，面板里放任意内容；`.cmp__panels` 是网格，两个面板之间有 `.cmp__arrow`）。本任务不改它们。
- Produces：
  - `src/lib/grpo-variants.ts`：类型 `GrvKind = 'drgrpo' | 'dapo' | 'gspo' | 'cispo'`、`GrvTerm = 'base' | 'std' | 'agg' | 'ratio' | 'clip'`；`GRV_KINDS`、`GRV_TERMS`、`GRV_LABEL`（基线、std、聚合、比值、clip）、`GRPO_TERMS`（GRPO 的五项）、`GRV_CHANGES`（每个变体改掉的两项）、`grvRows(kind)` 返回 `{ term, text, diff }[]`（五行，按 `GRV_TERMS` 的顺序）。
  - 组件：默认导出 `GrpoVariantPanel({ kind })`，外层 `div.grv[data-grv=kind]`；五行 `li.grv__row[data-hl=term]`，改掉的两行多一个类 `grv__row--diff`；每行里 `span.grv__k`（名字）和 `span.grv__v`（写法）；最下面 `div.grv__count`，里面 `b[data-v="n"]` 是不同的项数。
  - Task 2 的页面和 E2E 用到这些类名、`data-hl` 和维度表的 key。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/grpo-variants.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import GrpoVariantPanel from '../../src/components/viz/GrpoVariantPanel';
import { GRPO_TERMS, GRV_CHANGES, GRV_KINDS, GRV_TERMS, grvRows } from '../../src/lib/grpo-variants';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('grpo-variants data', () => {
  it('each variant changes exactly two of the five terms', () => {
    for (const k of GRV_KINDS) expect(Object.keys(GRV_CHANGES[k])).toHaveLength(2);
    expect(GRV_TERMS).toEqual(['base', 'std', 'agg', 'ratio', 'clip']);
  });
  it('which terms each variant changes: Dr. GRPO std and agg, DAPO and CISPO agg and clip, GSPO ratio and clip', () => {
    const changed = (k: (typeof GRV_KINDS)[number]) => grvRows(k).filter((r) => r.diff).map((r) => r.term);
    expect(changed('drgrpo')).toEqual(['std', 'agg']);
    expect(changed('dapo')).toEqual(['agg', 'clip']);
    expect(changed('gspo')).toEqual(['ratio', 'clip']);
    expect(changed('cispo')).toEqual(['agg', 'clip']);
    // 没有一种变体改基线：基线 r_i − mean(r) 四个面板都照抄
    for (const k of GRV_KINDS) expect(grvRows(k)[0]).toEqual({ term: 'base', text: GRPO_TERMS.base, diff: false });
  });
  it('DAPO raises only the upper clip bound to 1.28; DAPO and CISPO share the token-level aggregation', () => {
    expect(GRPO_TERMS.clip).toBe('[0.8, 1.2]');
    expect(GRV_CHANGES.dapo.clip).toBe('[0.8, 1.28]');
    expect(GRV_CHANGES.dapo.agg).toBe(GRV_CHANGES.cispo.agg);
  });
});

describe('GrpoVariantPanel', () => {
  it('Dr. GRPO: five rows in order, the std and aggregation rows marked, two differences', () => {
    const html = renderToStaticMarkup(<GrpoVariantPanel kind="drgrpo" />);
    expect(html).toContain('<div class="grv" data-grv="drgrpo">');
    expect(count(html, /class="grv__row/g)).toBe(5);
    expect(count(html, /class="grv__row grv__row--diff"/g)).toBe(2);
    expect(html).toContain('<li class="grv__row grv__row--diff" data-hl="std"><span class="grv__k">std</span><span class="grv__v">不除</span></li>');
    expect(html).toContain('<li class="grv__row grv__row--diff" data-hl="agg"><span class="grv__k">聚合</span><span class="grv__v">1/(G·L_max)</span></li>');
    expect(html).toContain('<li class="grv__row" data-hl="ratio"><span class="grv__k">比值</span><span class="grv__v">ρ_i,t token 级</span></li>');
    expect(html.indexOf('data-hl="base"')).toBeLessThan(html.indexOf('data-hl="clip"'));
    expect(html).toContain('和 GRPO 不同的 <b data-v="n">2</b> 项');
  });
  it('GSPO: the ratio becomes sequence-level and the clip acts on it; aggregation stays as in GRPO', () => {
    const html = renderToStaticMarkup(<GrpoVariantPanel kind="gspo" />);
    expect(html).toContain('<span class="grv__v">s_i 序列级</span>');
    expect(html).toContain('<span class="grv__v">clip(s_i)</span>');
    expect(html).toContain('<li class="grv__row" data-hl="agg"><span class="grv__k">聚合</span><span class="grv__v">1/(G·|o_i|)</span></li>');
  });
  it('CISPO: the clip moves onto a stop-gradient weight in front of log π', () => {
    const html = renderToStaticMarkup(<GrpoVariantPanel kind="cispo" />);
    expect(html).toContain('<li class="grv__row grv__row--diff" data-hl="clip"><span class="grv__k">clip</span><span class="grv__v">sg(clip ρ)</span></li>');
    expect(html).toContain('<li class="grv__row grv__row--diff" data-hl="agg"><span class="grv__k">聚合</span><span class="grv__v">1/Σ_j |o_j|</span></li>');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/grpo-variants.test.tsx`
Expected：失败，`Failed to resolve import`（组件和数据文件还不存在）。

- [ ] **Step 3: 实现数据**

`src/lib/grpo-variants.ts`（新建）：

```ts
/**
 * grpo-variants「图示」：GRPO 目标拆成五项（基线、除以 std、长度聚合、概率比、clip），
 * Dr. GRPO、DAPO、GSPO、CISPO 各改了其中两项。每个面板按同样的顺序列出五项，改掉的那几项用警示色。
 */

export type GrvKind = 'drgrpo' | 'dapo' | 'gspo' | 'cispo';
export type GrvTerm = 'base' | 'std' | 'agg' | 'ratio' | 'clip';

export const GRV_KINDS: readonly GrvKind[] = ['drgrpo', 'dapo', 'gspo', 'cispo'];
export const GRV_TERMS: readonly GrvTerm[] = ['base', 'std', 'agg', 'ratio', 'clip'];

/** 面板左列的名字 */
export const GRV_LABEL: Record<GrvTerm, string> = { base: '基线', std: 'std', agg: '聚合', ratio: '比值', clip: 'clip' };

/** GRPO 原来的写法（ε = 0.2）；面板很窄，每一项不超过 14 个字符宽 */
export const GRPO_TERMS: Record<GrvTerm, string> = {
  base: 'r_i − mean(r)',
  std: '÷ std(r)',
  agg: '1/(G·|o_i|)',
  ratio: 'ρ_i,t token 级',
  clip: '[0.8, 1.2]',
};

/** 每种方法改掉的项和改成的写法；没列出的项和 GRPO 相同 */
export const GRV_CHANGES: Record<GrvKind, Partial<Record<GrvTerm, string>>> = {
  drgrpo: { std: '不除', agg: '1/(G·L_max)' },
  dapo: { agg: '1/Σ_j |o_j|', clip: '[0.8, 1.28]' },
  gspo: { ratio: 's_i 序列级', clip: 'clip(s_i)' },
  cispo: { agg: '1/Σ_j |o_j|', clip: 'sg(clip ρ)' },
};

export interface GrvRow {
  term: GrvTerm;
  text: string;
  /** 这一项被这种方法改掉了 */
  diff: boolean;
}

/** 一个面板的五行：按 GRV_TERMS 的顺序，改掉的项换成新写法 */
export function grvRows(kind: GrvKind): GrvRow[] {
  const changes = GRV_CHANGES[kind];
  return GRV_TERMS.map((term) => {
    const text = changes[term];
    return text === undefined ? { term, text: GRPO_TERMS[term], diff: false } : { term, text, diff: true };
  });
}
```

- [ ] **Step 4: 实现组件**

`src/components/viz/GrpoVariantPanel.tsx`（新建）：

```tsx
import { GRV_LABEL, grvRows, type GrvKind } from '../../lib/grpo-variants';

interface Props {
  kind: GrvKind;
}

/**
 * 一种 GRPO 变体改了 GRPO 目标的哪几项（Compare 面板，静态，纯 HTML）。
 * 五行依次是基线、归一化、聚合、比值、clip；改掉的行用警示色的边框和文字，其余行照抄 GRPO 的写法。
 * 联动 key：base、std、agg、ratio、clip（每一行 ↔ 维度表的同名列 ↔ grpo_variants.py 里对应的行）。
 */
export default function GrpoVariantPanel({ kind }: Props) {
  const rows = grvRows(kind);
  const n = rows.filter((r) => r.diff).length;
  return (
    <div className="grv" data-grv={kind}>
      <ul className="grv__terms">
        {rows.map((r) => (
          <li key={r.term} className={r.diff ? 'grv__row grv__row--diff' : 'grv__row'} data-hl={r.term}>
            <span className="grv__k">{GRV_LABEL[r.term]}</span>
            <span className="grv__v">{r.text}</span>
          </li>
        ))}
      </ul>
      <div className="grv__count">
        {'和 GRPO 不同的 '}<b data-v="n">{n}</b>{' 项'}
      </div>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/grpo-variants.test.tsx`
Expected：`Tests  6 passed (6)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- GrpoVariantPanel（grpo-variants 的 Compare 面板：每种变体改了 GRPO 目标的哪几项） ---------- */
/* 四种变体都是直接从 GRPO 改出来的，彼此不是演变关系：这张图不画箭头，四个面板等宽 */
.cmp:has(.grv) .cmp__panels { grid-auto-columns: minmax(0, 1fr); gap: 8px; }
.cmp:has(.grv) .cmp__arrow { display: none; }
.grv__terms { list-style: none; margin: 6px 0 0; padding: 0; display: grid; gap: 3px; }
.grv__row { display: grid; grid-template-columns: 2.4em minmax(0, 1fr); gap: 4px; align-items: baseline; padding: 1px 3px; border: 1px solid transparent; border-radius: 4px; font-size: 0.7rem; line-height: 1.45; }
.grv__k { color: var(--text-2); }
.grv__v { font-family: var(--font-mono); overflow-wrap: anywhere; }
.grv__row--diff { border-color: var(--warn); }
.grv__row--diff .grv__v { color: var(--warn-text); }
.grv__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.grv__count { margin-top: 6px; font-size: 0.7rem; text-align: center; color: var(--text-2); }
.grv__count b { color: var(--warn-text); }
```

`.cmp:has(.grv)` 只匹配放了这种面板的 Compare：四个面板等宽，面板之间的空箭头不显示（Design decision 3）。别的页面的 Compare 不受影响。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/grpo-variants.test.tsx`，看完改回去（文件还没提交，不能用 `git checkout` 恢复，见 Global Constraints 的「Python」一条）：

1. Dr. GRPO 忘了改 std：在 `src/lib/grpo-variants.ts` 里把 `drgrpo: { std: '不除', agg: '1/(G·L_max)' },` 改成 `drgrpo: { agg: '1/(G·L_max)' },`。Expected：`Tests  3 failed | 3 passed (6)`（「each variant changes exactly two of the five terms」、「which terms each variant changes: Dr. GRPO std and agg, …」、「Dr. GRPO: five rows in order, the std and aggregation rows marked, …」）。
2. 改掉的项没有标出：在 `src/components/viz/GrpoVariantPanel.tsx` 里把 `className={r.diff ? 'grv__row grv__row--diff' : 'grv__row'}` 改成 `className="grv__row"`。Expected：`Tests  2 failed | 4 passed (6)`（「Dr. GRPO: five rows in order, …」、「CISPO: the clip moves onto a stop-gradient weight in front of log π」）。

恢复后再跑一次，`Tests  6 passed (6)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 `DpoLossPanel` 之后加一条（原文是 5b 写的 `DpoLossPanel` 那一行的结尾，见「依赖 5b 的原文」第 1 条）：

原文：

```markdown
`dlp__` 一节。
```

改成：

```markdown
`dlp__` 一节。
  - `GrpoVariantPanel`（grpo-variants 的 Compare 面板，静态）：`<GrpoVariantPanel kind="drgrpo|dapo|gspo|cispo" />`，GRPO 目标的五项（基线、std、聚合、比值、clip）从上到下各占一行，这种变体改掉的两项用警示色，其余照抄 GRPO，最下面是「和 GRPO 不同的 N 项」。数据在 `src/lib/grpo-variants.ts`。行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `grv__` 一节；同一节用 `.cmp:has(.grv)` 去掉了这张图面板之间的箭头（四个变体都直接从 GRPO 改出来，不是演变关系）。
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  388 passed (388)`；pytest `176 passed`；`31 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`383 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/grpo-variants.ts src/components/viz/GrpoVariantPanel.tsx tests/unit/grpo-variants.test.tsx src/styles/viz.css README.md
git commit -m "feat: GrpoVariantPanel for the four GRPO variants and the terms they change"
```


---

### Task 2: grpo-variants 知识点（RLOO、Dr. GRPO、DAPO、GSPO、CISPO 的 PyTorch 解法 + 页面 + E2E），`align-grpo-variants` 改短

**推荐模型：** standard（内容完整，照抄；有解法、pytest、缩写、ppo-dpo-grpo 的五处修改和两边的 `related`）

**Files:**
- Create: `solutions/alignment-rl/grpo_variants.py`、`solutions/alignment-rl/test_grpo_variants.py`、`tests/e2e/grpo-variants.spec.ts`、`src/content/topics/alignment-rl/grpo-variants.mdx`
- Modify: `src/data/glossary.ts`（`RLOO`、`DAPO`、`GSPO` 的 topic，新的 `CISPO`）、`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（`align-grpo-variants` 改短、CISPO 一条、papers、`related`）、`src/content/topics/alignment-rl/rlvr.mdx`（`related`）、`README.md`

**Interfaces:**
- Consumes：Task 1 的 `GrpoVariantPanel`（`@/components/viz/GrpoVariantPanel`，放在 `ComparePanel` 里，不水合）；`Compare`、`ComparePanel`、`Callout`；`AnnotatedCode`（`src="alignment-rl/grpo_variants.py" region="main"`）；`ppo_dpo_grpo.py` 已有的 `grpo_advantages(rewards)` 和 `grpo_loss(logp, old_logp, ref_logp, adv, mask, …)`（测试里做对照）。
- Produces：
  - `grpo_variants.py`：`rloo_advantages(rewards)`；`dr_grpo_advantages(rewards)`；`keep_groups(rewards)`（返回布尔向量）；`overlong_penalty(lengths, max_len=20480, cache=4096)`；`dapo_loss(logp, old_logp, adv, mask, eps_low=0.2, eps_high=0.28)`；`gspo_ratio(logp, old_logp, mask)`；`gspo_loss(logp, old_logp, adv, mask, eps_low=3e-4, eps_high=4e-4)`；`cispo_loss(logp, old_logp, adv, mask, eps_high)`。`rewards` 是 `(Q, G)`；`logp`、`old_logp`、`mask` 是 `(N, T)`，`adv` 是 `(N,)`。行尾 `@hl:base`、`@hl:std`、`@hl:ratio` 各一行，`@hl:clip` 三行，`@hl:agg` 两行。Task 4 的测试导入 `dapo_loss`。
  - 页面 `/alignment-rl/grpo-variants/`，标题「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」，章节是 直觉 / 图示 / 推导 / 手撕。
  - 6 道题：`grpo-rloo-calc`（计算）、`grpo-dapo`（概念）、`grpo-dynamic-sampling`（开放）、`grpo-gspo-cispo`（概念）、`grpo-compare`（对比）、`grpo-variants-impl`（手撕）。Task 4 给 `grpo-compare`、Task 6 给 `grpo-dapo` 各加一句指向。
  - 论文 10 篇。`related: [ppo-dpo-grpo, rlvr]`，Task 4 加 loss-aggregation，Task 6 加 entropy-collapse。
  - ppo-dpo-grpo 变成 `[zero-fsdp, rlhf-rlaif, reward-models, rlvr, ppo-clip-gae, kl-estimators, dpo-variants, grpo-variants]`（8 个），rlvr 变成 `[rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae, grpo-variants]`。
  - glossary：`RLOO`、`DAPO`、`GSPO` 的 topic 是 grpo-variants；新的 `CISPO`，topic grpo-variants。

- [ ] **Step 1: 写失败的 pytest**

`solutions/alignment-rl/test_grpo_variants.py`（新建）：

```python
import math

import pytest
import torch

from grpo_variants import cispo_loss, dapo_loss, dr_grpo_advantages, gspo_loss, gspo_ratio, keep_groups, overlong_penalty, rloo_advantages
from ppo_dpo_grpo import grpo_advantages, grpo_loss


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def t(*rows):
    return torch.tensor(rows, dtype=torch.float32)


def grad_of(fn, x):
    x = x.clone().requires_grad_()
    fn(x).backward()
    return x.grad


def test_rloo_is_the_mean_only_advantage_times_g_over_g_minus_one():
    r = rand(3, 5)
    torch.testing.assert_close(rloo_advantages(r), 5 / 4 * dr_grpo_advantages(r))
    # 逐个核对：第 i 个回答减去其余 4 个的平均
    for i in range(5):
        others = torch.cat([r[:, :i], r[:, i + 1 :]], dim=1)
        torch.testing.assert_close(rloo_advantages(r)[:, i], r[:, i] - others.mean(dim=1))


def test_the_page_example():
    # 本页「面试追问」的计算题：一组 4 个回答只有第一个对；另一组对了两个
    r = t([1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0])
    h = math.sqrt(3) / 2  # 0.866
    torch.testing.assert_close(grpo_advantages(r), t([1.5, -0.5, -0.5, -0.5], [h, h, -h, -h]), atol=1e-5, rtol=0)
    torch.testing.assert_close(dr_grpo_advantages(r), t([0.75, -0.25, -0.25, -0.25], [0.5, 0.5, -0.5, -0.5]))
    torch.testing.assert_close(rloo_advantages(r), t([1.0, -1 / 3, -1 / 3, -1 / 3], [2 / 3, 2 / 3, -2 / 3, -2 / 3]))


def test_dividing_by_std_gives_every_group_the_same_total_weight():
    # 除以（无偏的）std 以后，每组优势的平方和都是 G − 1；只减均值时，平方和就是组内的离差平方和
    r = t([1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0])
    torch.testing.assert_close((grpo_advantages(r) ** 2).sum(dim=1), t(3.0, 3.0), atol=1e-4, rtol=0)
    torch.testing.assert_close((dr_grpo_advantages(r) ** 2).sum(dim=1), t(0.75, 1.0))


def test_dynamic_sampling_drops_the_groups_that_are_all_right_or_all_wrong():
    r = t([1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0], [1.0, -1.0, -1.0, -1.0])
    assert keep_groups(r).tolist() == [False, False, True]
    # 被丢掉的组优势全是 0：留在 batch 里只会让有梯度的样本变少
    assert (grpo_advantages(r)[:2] == 0).all()
    assert (dr_grpo_advantages(r)[:2] == 0).all()


@pytest.mark.parametrize("length, penalty", [(10000, 0.0), (16384, 0.0), (18432, -0.5), (20480, -1.0), (30000, -1.0)])
def test_the_overlong_penalty_ramps_down_over_the_last_4096_tokens(length, penalty):
    assert overlong_penalty(torch.tensor([float(length)])).item() == pytest.approx(penalty)


def test_clip_higher_keeps_the_gradient_of_a_token_whose_ratio_is_1_25():
    # ρ = 1.25、A > 0：对称的 ε = 0.2 已经 clip（梯度 0），ε_high = 0.28 还没有
    old, mask, adv = torch.zeros(1, 1), torch.ones(1, 1), t(1.0)
    logp = torch.full((1, 1), math.log(1.25))
    assert grad_of(lambda x: dapo_loss(x, old, adv, mask, eps_high=0.2), logp).item() == 0.0
    assert grad_of(lambda x: dapo_loss(x, old, adv, mask), logp).item() == pytest.approx(-1.25)
    # A < 0 时下界照旧是 1 − 0.2：ρ = 0.75 已经越过，梯度 0
    assert grad_of(lambda x: dapo_loss(x, old, -adv, mask), torch.full((1, 1), math.log(0.75))).item() == 0.0


def test_the_token_level_loss_gives_every_token_the_same_weight():
    # 两条回答，长 2 和 6，优势 +1 和 −1，ρ = 1
    mask = t([1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1])
    logp, adv = torch.zeros(2, 6), t(1.0, -1.0)
    g = grad_of(lambda x: dapo_loss(x, logp, adv, mask), logp)
    torch.testing.assert_close(g, -adv[:, None] * mask / 8)
    # GRPO（β = 0）先在回答内平均：短回答每个 token 的权重是长回答的 3 倍
    g_grpo = grad_of(lambda x: grpo_loss(x, logp, logp, adv, mask, beta=0.0), logp)
    torch.testing.assert_close(g_grpo, -adv[:, None] * mask / t([2.0], [6.0]) / 2)


def test_with_equal_lengths_and_a_symmetric_clip_dapo_is_grpo_without_kl():
    logp, old = rand(3, 5, seed=1), rand(3, 5, seed=2)
    adv, mask = rand(3, seed=3), torch.ones(3, 5)
    torch.testing.assert_close(dapo_loss(logp, old, adv, mask, eps_high=0.2), grpo_loss(logp, old, old, adv, mask, beta=0.0))


def test_the_gspo_ratio_is_the_geometric_mean_of_the_token_ratios_and_ignores_padding():
    old = torch.zeros(2, 3)
    logp = torch.log(t([2.0, 0.5, 8.0], [2.0, 8.0, 123.0]))
    mask = t([1, 1, 1], [1, 1, 0])
    torch.testing.assert_close(gspo_ratio(logp, old, mask), t(2.0, 4.0))  # (2 × 0.5 × 8)^(1/3)，(2 × 8)^(1/2)


def test_gspo_gives_every_token_of_an_answer_the_same_weight():
    old = torch.zeros(2, 4)
    logp = rand(2, 4, seed=4) * 1e-4  # s 离 1 很近，不触发 clip
    mask = t([1, 1, 0, 0], [1, 1, 1, 1])
    adv = t(1.0, -1.0)
    g = grad_of(lambda x: gspo_loss(x, old, adv, mask), logp)
    s = gspo_ratio(logp, old, mask)
    torch.testing.assert_close(g, -(s * adv)[:, None] * mask / mask.sum(-1, keepdim=True) / 2)


def test_gspo_clips_a_whole_answer():
    # s = 1.001 > 1 + 4e-4、A > 0：整条回答的每个 token 都没有梯度
    old, logp = torch.zeros(1, 3), torch.full((1, 3), math.log(1.001))
    g = grad_of(lambda x: gspo_loss(x, old, t(1.0), torch.ones(1, 3)), logp)
    assert (g == 0).all()


def test_cispo_keeps_the_gradient_of_the_tokens_that_ppo_clips():
    old, mask = torch.zeros(1, 1), torch.ones(1, 1)
    # ρ = 2、A > 0：DAPO 已经 clip（梯度 0）；CISPO 的权重截到 1 + ε_high = 1.28，梯度还在
    logp = torch.full((1, 1), math.log(2.0))
    assert grad_of(lambda x: dapo_loss(x, old, t(1.0), mask), logp).item() == 0.0
    assert grad_of(lambda x: cispo_loss(x, old, t(1.0), mask, eps_high=0.28), logp).item() == pytest.approx(-1.28)
    # ρ = 0.5、A < 0：DAPO 被下界 clip；CISPO 没有下界，权重就是 0.5
    logp = torch.full((1, 1), math.log(0.5))
    assert grad_of(lambda x: dapo_loss(x, old, t(-1.0), mask), logp).item() == 0.0
    assert grad_of(lambda x: cispo_loss(x, old, t(-1.0), mask, eps_high=0.28), logp).item() == pytest.approx(0.5)


def test_without_clipping_cispo_has_the_same_gradient_as_dapo():
    old = rand(2, 5, seed=5)
    logp = old + rand(2, 5, seed=6) * 0.05  # ρ 离 1 不远，两边的 clip 都不生效
    mask = t([1, 1, 1, 0, 0], [1, 1, 1, 1, 1])
    adv = t(0.7, -1.2)
    g_c = grad_of(lambda x: cispo_loss(x, old, adv, mask, eps_high=0.28), logp)
    g_d = grad_of(lambda x: dapo_loss(x, old, adv, mask), logp)
    torch.testing.assert_close(g_c, g_d)
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_grpo_variants.py` 收集失败，`ModuleNotFoundError: No module named 'grpo_variants'`。

- [ ] **Step 3: 实现**

`solutions/alignment-rl/grpo_variants.py`（新建）：

```python
"""GRPO 的几个变体（PyTorch）：RLOO 和 Dr. GRPO 的优势，DAPO 的 dynamic sampling、超长惩罚和 loss，GSPO 和 CISPO 的 loss。"""

import torch


# @region:main
def rloo_advantages(rewards):
    # rewards: (Q, G)，每道题采样 G 个回答，G ≥ 2
    # @step:1 RLOO：baseline 是同一组里其余 G − 1 个回答的平均分，不除以 std
    G = rewards.shape[1]
    baseline = (rewards.sum(dim=1, keepdim=True) - rewards) / (G - 1)  # @hl:base
    # 💡 展开就是 G/(G − 1) 乘上 (r_i − mean)，和只减均值的优势只差一个常数倍
    return rewards - baseline


def dr_grpo_advantages(rewards):
    # @step:2 Dr. GRPO：只减组内均值，不除以 std
    # ⚠️ 除以 std 会放大 std 小的题（几乎全对或几乎全错的题），论文把它叫作题目难度上的偏差
    return rewards - rewards.mean(dim=1, keepdim=True)  # @hl:std


def keep_groups(rewards):
    # @step:3 DAPO 的 dynamic sampling：一组全对或全错时优势全是 0，这组不进 batch，继续采样直到 batch 填满
    return rewards.max(dim=1).values > rewards.min(dim=1).values


def overlong_penalty(lengths, max_len=20480, cache=4096):
    # @step:4 超长惩罚：长度超过 max_len − cache 以后线性扣分，到 max_len 扣到 −1；加在对错的奖励上
    over = (lengths - (max_len - cache)).clamp(min=0)
    return -(over / cache).clamp(max=1)


def dapo_loss(logp, old_logp, adv, mask, eps_low=0.2, eps_high=0.28):
    # logp / old_logp / mask: (N, T)；adv: (N,)，一条回答的 token 共享优势；DAPO 不加 KL 项
    # @step:5 clip-higher：上界放宽到 1 + ε_high，下界不变
    ratio = torch.exp(logp - old_logp)
    a = adv.unsqueeze(-1)
    obj = torch.min(ratio * a, ratio.clamp(1 - eps_low, 1 + eps_high) * a)  # @hl:clip
    # @step:6 token 级平均：所有回答的 token 一起平均，长回答的 token 不再被它自己的长度稀释
    return -(obj * mask).sum() / mask.sum()  # @hl:agg


def gspo_ratio(logp, old_logp, mask):
    # @step:7 GSPO：序列级的比值 s_i = (π_θ(y_i) / π_old(y_i))^(1/|y_i|)，就是 token 比值的几何平均
    return torch.exp(((logp - old_logp) * mask).sum(-1) / mask.sum(-1))  # @hl:ratio


def gspo_loss(logp, old_logp, adv, mask, eps_low=3e-4, eps_high=4e-4):
    # ⚠️ 几何平均以后 s_i 离 1 很近，clip 范围也要跟着缩小：论文用 3e-4 和 4e-4，GRPO 是 0.2
    s = gspo_ratio(logp, old_logp, mask)
    obj = torch.min(s * adv, s.clamp(1 - eps_low, 1 + eps_high) * adv)  # @hl:clip
    return -obj.mean()


def cispo_loss(logp, old_logp, adv, mask, eps_high):
    # @step:8 CISPO：clip 的是重要性权重本身，再 detach；每个 token 都保留 log π 的梯度
    w = torch.exp(logp - old_logp).clamp(max=1 + eps_high).detach()  # @hl:clip
    # 💡 PPO 和 DAPO 里被 clip 掉的 token 梯度是 0；这里只是权重被截到 1 + ε_high，而且没有下界
    return -(w * adv.unsqueeze(-1) * logp * mask).sum() / mask.sum()  # @hl:agg
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`193 passed`（新的 17 个）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次，都在 `solutions/alignment-rl/grpo_variants.py`），跑 `npm run test:py`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. RLOO 的 baseline 除以 $G$：把 `baseline = (rewards.sum(dim=1, keepdim=True) - rewards) / (G - 1)` 改成 `baseline = (rewards.sum(dim=1, keepdim=True) - rewards) / G`。Expected：`2 failed, 191 passed`（`test_rloo_is_the_mean_only_advantage_times_g_over_g_minus_one`、`test_the_page_example`）。
2. 上界没有放宽：把 `def dapo_loss(logp, old_logp, adv, mask, eps_low=0.2, eps_high=0.28):` 改成 `def dapo_loss(logp, old_logp, adv, mask, eps_low=0.2, eps_high=0.2):`。Expected：`1 failed, 192 passed`（`test_clip_higher_keeps_the_gradient_of_a_token_whose_ratio_is_1_25`）。
3. DAPO 还是按回答平均：把 `return -(obj * mask).sum() / mask.sum()  # @hl:agg` 改成 `return -((obj * mask).sum(-1) / mask.sum(-1)).mean()  # @hl:agg`。Expected：`2 failed, 191 passed`（`test_the_token_level_loss_gives_every_token_the_same_weight`、`test_without_clipping_cispo_has_the_same_gradient_as_dapo`）。
4. CISPO 的权重没有 detach：把 `.clamp(max=1 + eps_high).detach()` 改成 `.clamp(max=1 + eps_high)`。Expected：`2 failed, 191 passed`（`test_cispo_keeps_the_gradient_of_the_tokens_that_ppo_clips`、`test_without_clipping_cispo_has_the_same_gradient_as_dapo`）。
5. GSPO 的比值把 padding 也算进平均：把 `return torch.exp(((logp - old_logp) * mask).sum(-1) / mask.sum(-1))` 改成 `return torch.exp((logp - old_logp).mean(-1))`。Expected：`2 failed, 191 passed`（`test_the_gspo_ratio_is_the_geometric_mean_of_the_token_ratios_and_ignores_padding`、`test_gspo_gives_every_token_of_an_answer_the_same_weight`）。

恢复后再跑一次，`193 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/grpo-variants.spec.ts`（新建）：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'alignment-rl/grpo-variants/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('four panels without arrows, each with the two terms it changes marked', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['Dr. GRPO', 'DAPO', 'GSPO', 'CISPO']);
  // 四个变体都直接从 GRPO 改出来，面板之间不画箭头
  for (const a of await page.locator('figure.cmp .cmp__arrow').all()) await expect(a).toBeHidden();
  await expect(page.locator('.cmp__panels .grv__row')).toHaveCount(20);
  await expect(page.locator('.cmp__panels [data-v="n"]')).toHaveText(['2', '2', '2', '2']);
  await expect(panel(page, 'Dr. GRPO').locator('.grv__row--diff .grv__v')).toHaveText(['不除', '1/(G·L_max)']);
  await expect(panel(page, 'DAPO').locator('.grv__row--diff .grv__v')).toHaveText(['1/Σ_j |o_j|', '[0.8, 1.28]']);
  await expect(panel(page, 'GSPO').locator('.grv__row--diff .grv__v')).toHaveText(['s_i 序列级', 'clip(s_i)']);
  await expect(panel(page, 'CISPO').locator('.grv__row--diff .grv__v')).toHaveText(['1/Σ_j |o_j|', 'sg(clip ρ)']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(['GRPO', 'RLOO', 'Dr. GRPO', 'DAPO', 'GSPO', 'CISPO']);
});

test('pointing at the aggregation row links the four panels, the table column and the two token-level returns', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'DAPO').locator('.grv__row[data-hl="agg"]'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels .grv__row[data-hl-on] .grv__v')).toHaveText(['1/(G·L_max)', '1/Σ_j |o_j|', '1/(G·|o_i|)', '1/Σ_j |o_j|']);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('长度聚合');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['回答内平均', '整条一个动作', '除以常数', '所有 token 一起平均', '回答内平均', '所有 token 一起平均']);
  const lines = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(lines).toHaveCount(2);
  await expect(lines.nth(0)).toContainText('return -(obj * mask).sum() / mask.sum()');
  await expect(lines.nth(1)).toContainText('return -(w * adv.unsqueeze(-1) * logp * mask).sum() / mask.sum()');
});

test('the clip row links the three clip lines, and the baseline row links the leave-one-out baseline', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  await point(panel(page, 'CISPO').locator('.grv__row[data-hl="clip"]'), mobile);
  await expect(page.locator('.cmp__panels .grv__row--diff[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(6);
  const clip = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(clip).toHaveCount(3);
  await expect(clip.nth(0)).toContainText('ratio.clamp(1 - eps_low, 1 + eps_high)');
  await expect(clip.nth(1)).toContainText('s.clamp(1 - eps_low, 1 + eps_high)');
  await expect(clip.nth(2)).toContainText('.clamp(max=1 + eps_high).detach()');
  await point(panel(page, 'GSPO').locator('.grv__row[data-hl="base"]'), mobile);
  await expect(page.locator('.cmp__panels .grv__row[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('.cmp__panels .grv__row--diff[data-hl-on]')).toHaveCount(0);
  await expect(page.locator('figure.cmp td[data-hl-on]').nth(1)).toHaveText('其余 G − 1 个的平均');
  const base = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(base).toHaveCount(1);
  await expect(base).toContainText('baseline = (rewards.sum(dim=1, keepdim=True) - rewards) / (G - 1)');
});

test('the changed terms stay readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const v = panel(page, 'DAPO').locator('.grv__row--diff .grv__v').first();
  expect(await v.evaluate((el) => getComputedStyle(el).color)).toBe(await tokenColor(page, '--warn-text'));
});

test('the code is the hand-written solution of the page', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code).toHaveCount(1);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/grpo_variants.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def rloo_advantages(rewards):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(8);
});

test('the glossary sends RLOO, DAPO, GSPO and CISPO here, and the PPO, DPO and GRPO page points to this one', async ({ page }) => {
  await page.goto('alignment-rl/ppo-dpo-grpo/');
  for (const id of ['rloo', 'dapo', 'gspo', 'cispo']) await expect(page.locator(`#gl-${id} .gl-pop__link`), id).toHaveAttribute('href', /\/alignment-rl\/grpo-variants\/$/);
  const q = page.locator('#interview .qi[data-qid="align-grpo-variants"]');
  await expect(q).toContainText('「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页');
  await expect(q.locator('.qi__fig')).toHaveCount(0);
  await page.goto(URL);
  for (const id of ['rloo', 'dapo', 'gspo', 'cispo']) await expect(page.locator(`#gl-${id} .gl-pop__link`), id).toHaveCount(0);
});

test('the panels sit in a row on desktop and in a 2 × 2 grid on mobile, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [dr, dapo, gspo, cispo] = [await box('Dr. GRPO'), await box('DAPO'), await box('GSPO'), await box('CISPO')];
  if (info.project.name === 'mobile') {
    expect(Math.abs(dapo.y - dr.y)).toBeLessThan(1);
    expect(gspo.y).toBeGreaterThan(dr.y + dr.height - 1);
    expect(Math.abs(cispo.y - gspo.y)).toBeLessThan(1);
  } else {
    for (const b of [dapo, gspo, cispo]) expect(Math.abs(b.y - dr.y)).toBeLessThan(1);
    // 没有箭头：相邻两个面板之间只隔 8px 的 gap
    expect(dapo.x - (dr.x + dr.width)).toBeCloseTo(8, 0);
  }
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/grpo-variants.spec.ts`
Expected：`31 page(s) built`；页面还不存在，`14 failed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 写页面**

`src/content/topics/alignment-rl/grpo-variants.mdx`（新建）：

````mdx
---
title: GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO
module: alignment-rl
order: 9
summary: GRPO 的目标可以拆成五项：组内均值当基线、除以组内 std、按回答长度平均、token 级的概率比、对称的 clip。RLOO 的基线是其余回答的平均分，Dr. GRPO 去掉两种归一化，DAPO 放宽 clip 上界、改成所有 token 一起平均、过滤全对全错的组并去掉 KL，GSPO 把比值换成序列级，CISPO 改成截断重要性权重、保留每个 token 的梯度
keyPoints:
  - RLOO（2402.14740）的基线是同一组其余 $G-1$ 个回答的平均分；Dr. GRPO（2503.20783）指出，只减均值的 GRPO 优势和 RLOO 只差一个常数倍，GRPO 多出来的是除以 std
  - Dr. GRPO 指出 GRPO 的两种偏差：按回答长度平均让错误的长回答每个 token 受罚更少，除以 std 让太简单或太难的题权重更高；它把两处都去掉
  - DAPO（2503.14476）从 `Qwen2.5-32B` 出发，逐项加上四项改动，AIME 2024（avg@32）从朴素 GRPO 的 30 提到 50，最后加上的 Dynamic Sampling 涨得最多（42 → 50）；它还去掉了 KL 项
  - GSPO（2507.18071）先按长度取几何平均得到序列级的比值再 clip，clip 范围是 3e-4 和 4e-4；论文说用它训练 MoE 模型不需要 Routing Replay
  - CISPO（MiniMax-M1，2506.13585）截断重要性权重并 stop-gradient，被 clip 的 token 也保留梯度；ScaleRL（2510.13786）比较 loss 类型时，CISPO 和 GSPO 的渐近性能都明显高于 DAPO
stats:
  - { value: "30 → 50", label: "DAPO 的消融：朴素 GRPO 逐项加上四项改动后的 AIME 2024（avg@32）" }
  - { value: "0.2 / 0.28", label: "DAPO 的 clip 下界和上界：ε_low 和 ε_high" }
  - { value: "3e-4 / 4e-4", label: "GSPO 对序列级比值的 clip 范围（左、右）" }
questions:
  - id: grpo-rloo-calc
    type: 计算
    q: 一道题采样 4 个回答，奖励是 $(1, 0, 0, 0)$；另一道题是 $(1, 1, 0, 0)$。分别算 GRPO（除以无偏的 std）、Dr. GRPO 和 RLOO 的优势。除以 std 对两道题的影响有什么不同？
    a: |
      **第一题 $(1, 0, 0, 0)$。** 均值 0.25，无偏的 std 是 $\sqrt{(0.75^2 + 3 \times 0.25^2)/3} = 0.5$。

      - GRPO：$(1.5, -0.5, -0.5, -0.5)$。
      - Dr. GRPO（只减均值）：$(0.75, -0.25, -0.25, -0.25)$。
      - RLOO（减去其余 3 个的平均）：答对的那条是 $1 - 0 = 1$，答错的是 $0 - 1/3 = -1/3$。正好是 Dr. GRPO 的 $4/3$ 倍：

      $$r_i - \frac{1}{G-1}\sum_{j \ne i} r_j = \frac{G}{G-1}\big(r_i - \text{mean}(\mathbf r)\big)$$

      **第二题 $(1, 1, 0, 0)$。** 均值 0.5，std 是 $\sqrt{4 \times 0.25^2/3} \approx 0.577$。GRPO 是 $\pm 0.866$，Dr. GRPO 是 $\pm 0.5$，RLOO 是 $\pm 2/3$。

      **除以 std 的影响。** 只减均值时，两组优势的平方和是组内的离差平方和：第一题 0.75，第二题 1。除以无偏的 std 以后，两组的平方和都变成 $G - 1 = 3$：不管组内分数多分散，每道题在更新里的分量都一样。std 小的题被放大得多：第一题答对的那条从 0.75 放大到 1.5（2 倍），第二题从 0.5 到 0.866（约 1.7 倍）。Dr. GRPO 把这叫作题目难度上的偏差：std 小的题（太简单或太难）在更新里的权重更高。

      RLOO 和 Dr. GRPO 只差一个常数倍（$G$ 固定时），可以并进学习率；它们和 GRPO 的真正区别是除不除以 std。本页「手撕」一节的测试锁定了这些数。
  - id: grpo-dapo
    type: 概念
    q: DAPO 对 GRPO 做了哪些改动？各自解决什么问题？消融里哪一项涨得最多？
    a: |
      DAPO（2503.14476）从 `Qwen2.5-32B` 的预训练模型出发做 RL，奖励是规则判对错（答对 +1、答错 −1），去掉了 KL 项：论文认为训练长链推理的模型时，模型的分布可能明显偏离初始模型，所以不需要这个约束。优势仍然除以组内 std。四项改动：

      1. **Clip-Higher**：clip 的上下界分开，$\varepsilon_\text{low} = 0.2$，$\varepsilon_\text{high} = 0.28$。对称 clip 下，$\hat A > 0$ 时新概率最多到 $\pi_\text{old}(1 + \varepsilon)$：概率 0.01 的 token 最多升到 0.012，0.9 的 token 上限是 1.08，等于不限。低概率的探索 token 抬不起来，熵很快塌缩。下界不放宽：调大 $\varepsilon_\text{low}$ 会把低概率 token 压到 0，采样空间塌缩。
      2. **Dynamic Sampling**：一组全对或全错时优势全是 0，DAPO 又没有 KL 项，这组没有梯度。过采样，过滤掉准确率为 1 和 0 的组，直到 batch 填满。
      3. **token 级的 loss**：一组里所有 token 的 loss 加起来，再除以总 token 数 $\sum_i |o_i|$。按回答平均时，长回答里每个 token 的权重小：高质量的长回答学得不够，乱码、重复这类长回答也罚得不够；论文观察到熵和回答长度不健康地增长。
      4. **超长回答**：Overlong Filtering 屏蔽被截断样本的 loss；Soft Overlong Punishment 在长度超过 $L_\text{max} - L_\text{cache}$ 以后线性扣分，到 $L_\text{max}$ 扣到 −1，加在对错的奖励上。论文取 $L_\text{max} = 20480$、$L_\text{cache} = 4096$。

      **消融**（AIME 2024，avg@32，逐项累加）：朴素 GRPO 30，加上 Overlong Filtering 36，加上 Clip-Higher 38，加上 Soft Overlong Punishment 41，加上 token 级 loss 42，最后加上 Dynamic Sampling 50。最后一步涨得最多。对照：`DeepSeek-R1-Zero-Qwen-32B` 是 47，DAPO 只用了它一半的训练步数。

      注意这是累加的消融：每一行的提升是在前面的改动都已加上的基础上测的，不是各项单独的效果。训练设置：学习率 $10^{-6}$，每步 512 个 prompt、每个采 16 个回答，每次 rollout 之后做 16 次梯度更新。
  - id: grpo-dynamic-sampling
    type: 开放
    q: DAPO 的 Dynamic Sampling 为什么有效？代价是什么？还有什么别的做法？
    a: |
      **为什么有效。** GRPO 的优势是组内比较，一组全对或全错时优势全是 0。训练越往后，全对的组越多，一个 batch 里真正有梯度的样本越少。DAPO 把这些组过滤掉、继续采样补满 batch，每个 prompt 都带梯度。在它的累加消融里，这一步把 AIME 2024 从 42 提到 50。

      **代价。**

      - 要多采样才能凑满 batch。DAPO 认为这不一定拖慢训练：生成是同步的、没有流水化时，耗时主要花在长尾的样本上；论文报告训练时间没有明显变长，收敛反而更快。
      - 过滤不产生新的信号，只是不让 batch 浪费在零梯度的组上。太难的题一直采不到正确回答，就一直被过滤，模型从这些题上什么也学不到。
      - 2608.27982（`DA3PO`）分析了留下来的难题：Dynamic Sampling 对错误回答的推动比对稀有正确回答的强化更多，模型更多地在远离错误回答，没有充分利用难采到的正确回答。它直接放大难题上稀有正确回答的优势，和 DAPO 合起来改动不到 30 行代码，摘要报告超过 GRPO 和其他 GRPO 变体。

      **别的做法。**

      - 不补采、只筛掉：ScaleRL（2510.13786）的 recipe 把全对或全错的组排除在 loss 之外，但不补采新的题；另外把通过率不低于 0.9 的题从之后的 epoch 里去掉（No-Positive-Resampling）。
      - 改优势而不是改采样：除以 std 会放大分数几乎一样的组。2609.04063 指出，答案候选很少（比如选择题）时，靠猜答对的回答也会拿到很大的优势，并提出保留对错的符号、用全局的尺度重新平衡。

      回答时讲清：Dynamic Sampling 解决的是「batch 里有效样本太少」，不解决「难题上采不到正确回答」；后者要靠更多的采样、调整题目的难度分布，或者重新分配优势。
  - id: grpo-gspo-cispo
    type: 概念
    q: GSPO 和 CISPO 都在改 GRPO 的 token 级重要性比值，各自怎么改？动机有什么不同？
    a: |
      GRPO 给每个 token 一个比值 $\rho_{i,t} = \pi_\theta(o_{i,t}|\cdot)/\pi_\text{old}(o_{i,t}|\cdot)$，再 clip。

      **GSPO（2507.18071）：比值换成序列级。**

      $$s_i = \Big(\frac{\pi_\theta(y_i|x)}{\pi_\text{old}(y_i|x)}\Big)^{1/|y_i|} = \exp\Big(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\log\frac{\pi_\theta(y_{i,t}|x, y_{i,<t})}{\pi_\text{old}(y_{i,t}|x, y_{i,<t})}\Big)$$

      目标是 $\frac1G\sum_i \min\big(s_i\hat A_i,\ \text{clip}(s_i, 1-\varepsilon, 1+\varepsilon)\hat A_i\big)$，整条回答一起 clip。

      - 动机：论文认为 GRPO 的 token 级权重用法是 ill-posed 的。重要性采样要靠多个样本平均才能修正分布，每个位置只有一个样本，起不到修正作用，反而带来高方差的噪声；噪声随长度累积，又被 clip 放大，最后可能导致常常不可逆的崩溃。奖励给的是整条回答，比值也应该是整条回答的。
      - 几何平均以后 $s_i$ 离 1 很近，clip 范围是 3e-4 和 4e-4（对照的 GRPO 是 0.2 和 0.27）。GSPO 被 clip 掉的 token 比例比 GRPO 高两个数量级，训练效率反而更高。
      - MoE：在 `Qwen3-30B-A3B-Base` 上，每次梯度更新之后，同一条回答激活的专家大约有 10% 变了，token 级比值剧烈波动。GRPO 要靠 Routing Replay（训练时重放采样时的路由）才能收敛，GSPO 不需要。

      **CISPO（MiniMax-M1，2506.13585）：截断权重，不丢梯度。**

      $$\mathcal J_\text{CISPO} = \mathbb E\Big[\frac{1}{\sum_i|o_i|}\sum_{i=1}^G\sum_{t=1}^{|o_i|}\text{sg}(\hat r_{i,t})\,\hat A_{i,t}\log\pi_\theta(o_{i,t}|\cdot)\Big],\qquad \hat r_{i,t} = \text{clip}\big(r_{i,t},\ 1-\varepsilon^{IS}_\text{low},\ 1+\varepsilon^{IS}_\text{high}\big)$$

      - 动机：PPO 和 GRPO 的 clip 让越过边界的 token 梯度为 0。论文在它的混合架构上做 zero-RL 时发现，However、Recheck、Wait、Aha 这类在推理里起转折作用的 token 概率低、比值大，第一次 on-policy 更新以后就被 clip 掉，不再参与之后的 off-policy 更新。每批数据做 16 轮 off-policy 更新时，DAPO 的 clip-higher 效果有限。
      - 做法：截断重要性权重本身并 stop-gradient，再乘上 $\log\pi$ 的梯度：所有 token 都有梯度，只是权重被截断。论文不设下界（$\varepsilon^{IS}_\text{low}$ 取得很大），只调 $\varepsilon^{IS}_\text{high}$；不加 KL，用组内优势和 token 级 loss，也用了 DAPO 的 dynamic sampling 和长度惩罚。
      - 结果：在 `Qwen2.5-32B` 的预训练模型和 DAPO 的数学数据上，相同步数下 CISPO 的 AIME 2024 高于 DAPO 和 GRPO，用一半的步数追平 DAPO。

      **区别。** GSPO 换的是比值的粒度，clip 仍然把整条回答的梯度丢掉；CISPO 保留 token 级的比值，把 clip 从「丢梯度」改成「截权重」。ScaleRL（2510.13786）比较 loss 类型时，两者的渐近性能都明显高于 DAPO，CISPO 略好于 GSPO，最终的 recipe 用了 CISPO。
  - id: grpo-compare
    type: 对比
    q: 对照本页「图示」一节，Dr. GRPO、DAPO、GSPO、CISPO 各改了 GRPO 目标的哪几项？RLOO 和 GRPO 又差在哪？
    a: |
      每个面板从上到下是 GRPO 目标的五项：基线 $r_i - \text{mean}(\mathbf r)$、除以 $\text{std}(\mathbf r)$、长度聚合 $\frac{1}{G|o_i|}$、token 级比值 $\rho_{i,t}$、对称的 clip $[0.8, 1.2]$。四个变体各改了两项（面板里琥珀色的行）：

      - **Dr. GRPO**：归一化和聚合。不除以 std；长度聚合改成除以常数 $G \cdot L_\text{max}$。
      - **DAPO**：聚合和 clip。所有 token 一起平均（$1/\sum_j|o_j|$），clip 上界放宽到 1.28。另外两项改动（过滤全对全错的组、超长惩罚）改的是采样和奖励，不在目标的五项里。
      - **GSPO**：比值和 clip。比值换成序列级的 $s_i$，clip 作用在 $s_i$ 上。聚合一行没有标出：$1/|y_i|$ 挪进了 $s_i$ 的指数，求梯度时每个 token 的权重是 $\frac{s_i\hat A_i}{G|y_i|}$，和 GRPO 一样按回答长度平均。
      - **CISPO**：聚合和 clip。聚合和 DAPO 一样；clip 截的是权重，stop-gradient 以后乘上 $\log\pi$。

      表里另外两行：**GRPO** 本身是组内均值、除以 std、按回答平均、token 级比值、对称的 $\varepsilon = 0.2$。**RLOO** 比 GRPO 早，基线是其余 $G-1$ 个回答的平均分，不除以 std；它把整条回答当作一个动作，直接用策略梯度，不算比值也不 clip。

      没有一种变体改基线：组内比较是这一族方法共同的出发点，分歧在于怎么给组里的回答和 token 分配权重。
  - id: grpo-variants-impl
    type: 手撕
    q: 实现 DAPO 的 loss（非对称 clip、token 级平均）、过滤全对全错的组和超长惩罚，再写 GSPO 的序列级比值和 CISPO 的 loss。哪些地方容易写错？
    a: |
      完整代码和测试见本页「手撕」一节。核心几行：

      ```python
      obj = torch.min(ratio * a, ratio.clamp(1 - eps_low, 1 + eps_high) * a)
      dapo = -(obj * mask).sum() / mask.sum()

      s = torch.exp(((logp - old_logp) * mask).sum(-1) / mask.sum(-1))

      w = torch.exp(logp - old_logp).clamp(max=1 + eps_high).detach()
      cispo = -(w * adv.unsqueeze(-1) * logp * mask).sum() / mask.sum()
      ```

      容易写错的地方：

      1. **clip-higher 只放宽上界**：下界仍然是 $1 - 0.2$。两边都放宽，低概率 token 会被压到 0。
      2. **token 级平均的分母**是所有回答的有效 token 数 `mask.sum()`，不是每条回答各自的 `mask.sum(-1)`；后者就回到了 GRPO 的按回答平均。
      3. **GSPO 的比值在 log 空间里平均**：先对有效 token 的 log-ratio 求平均再取 exp，不要把 token 比值直接连乘（长回答会上溢或下溢），padding 也不能算进长度。clip 范围是 3e-4 和 4e-4，照搬 0.2 等于不 clip。
      4. **CISPO 的权重要 detach**，乘的是 `logp` 不是比值，也没有 `min`；论文不设下界。不 detach 的话，梯度里会多出权重本身的导数。
      5. **超长惩罚加在奖励上**，在算优势之前；Overlong Filtering 是另一回事：把被截断样本的 loss mask 掉。
      6. **过滤全对全错的组以后要补采**，否则 batch 变小，等于换了一个 batch 大小。
related: [ppo-dpo-grpo, rlvr]
papers:
  - { title: "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models", arxiv: "2402.03300", year: 2024 }
  - { title: "Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs", arxiv: "2402.14740", year: 2024 }
  - { title: "DAPO: An Open-Source LLM Reinforcement Learning System at Scale", arxiv: "2503.14476", year: 2025 }
  - { title: "Understanding R1-Zero-Like Training: A Critical Perspective", arxiv: "2503.20783", year: 2025 }
  - { title: "MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention", arxiv: "2506.13585", year: 2025 }
  - { title: "Group Sequence Policy Optimization", arxiv: "2507.18071", year: 2025 }
  - { title: "The Art of Scaling Reinforcement Learning Compute for LLMs", arxiv: "2510.13786", year: 2025 }
  - { title: "Soft Adaptive Policy Optimization", arxiv: "2511.20347", year: 2025 }
  - { title: "Learning from Hard Prompts: Difficulty-aware Advantage Amplification in Dynamic Sampling", arxiv: "2608.27982", year: 2026 }
  - { title: "Spurious Advantage Hidden in GRPO", arxiv: "2609.04063", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import GrpoVariantPanel from '@/components/viz/GrpoVariantPanel';

## 直觉

GRPO 的目标（推导见「PPO、DPO 与 GRPO」那一页，这里省略 KL 项）可以拆成五项：

$$
\frac1G\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\Big(\rho_{i,t}\hat A_i,\ \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\,\hat A_i\Big),\qquad \hat A_i = \frac{r_i - \text{mean}(\mathbf r)}{\text{std}(\mathbf r)}
$$

- **基线**：同一道题 $G$ 个回答的平均分。
- **归一化**：除以组内的 std。
- **长度聚合**：先在每条回答内按长度平均，再对 $G$ 条回答平均。
- **比值**：每个 token 一个新旧策略的概率比 $\rho_{i,t}$。
- **clip**：对称的 $[1-\varepsilon, 1+\varepsilon]$，$\varepsilon = 0.2$。

后来的方法大多只改其中一两项。RLOO 比 GRPO 早，基线是其余 $G-1$ 个回答的平均分，不除以 std。Dr. GRPO 去掉两种归一化。DAPO 放宽 clip 的上界、改成所有 token 一起平均，再加上过滤全对全错的组、超长回答的软惩罚，并去掉 KL。GSPO 把比值换成序列级。CISPO 把 clip 从「丢掉梯度」改成「截断权重」。

<mark>这些改动大多在调整权重：组里哪条回答、回答里哪个 token，在一次更新里占多大分量。</mark>

## 图示

<Compare
  label="Dr. GRPO、DAPO、GSPO、CISPO 各改了 GRPO 目标的哪两项"
  legend={[{ tone: 'warn', label: '和 GRPO 不同的项' }]}
  legendNote="每个面板从上到下是 GRPO 目标的五项；没标出的项照抄 GRPO"
  corner="方法"
  mobile="grid"
  columns={[
    { label: 'baseline', hl: 'base' },
    { label: 'std 归一化', hl: 'std' },
    { label: '长度聚合', hl: 'agg' },
    { label: '比值粒度', hl: 'ratio' },
    { label: 'clip 方式', hl: 'clip' },
  ]}
  rows={[
    { name: 'GRPO', cells: ['组内平均', '除以 std', '回答内平均', 'token 级', '对称，ε = 0.2'] },
    { name: 'RLOO', cells: ['其余 G − 1 个的平均', '不除', '整条一个动作', '不用比值', '不 clip'] },
    { name: 'Dr. GRPO', cells: ['组内平均', '不除', '除以常数', 'token 级', '对称'] },
    { name: 'DAPO', cells: ['组内平均', '除以 std', '所有 token 一起平均', 'token 级', '上界放宽到 0.28'] },
    { name: 'GSPO', cells: ['组内平均', '除以 std', '回答内平均', '序列级', '作用在 $s_i$ 上'] },
    { name: 'CISPO', cells: ['组内平均', '除以 std', '所有 token 一起平均', 'token 级', '截断权重，保留梯度'] },
  ]}
>
  <ComparePanel name="Dr. GRPO" note="去掉两种归一化">
    <GrpoVariantPanel kind="drgrpo" />
  </ComparePanel>
  <ComparePanel name="DAPO" note="放宽上界，token 级平均">
    <GrpoVariantPanel kind="dapo" />
  </ComparePanel>
  <ComparePanel name="GSPO" note="序列级的比值">
    <GrpoVariantPanel kind="gspo" />
  </ComparePanel>
  <ComparePanel name="CISPO" note="截断权重，不丢梯度">
    <GrpoVariantPanel kind="cispo" />
  </ComparePanel>
  <Fragment slot="caption">

四个变体都是直接从 GRPO 改出来的，彼此不是演变关系，所以面板之间没有箭头。电脑上把鼠标移到面板的某一行上（手机上点一下），四个面板的同一行、表格的同名一列和下面代码里对应的行会一起高亮。

GSPO 的聚合一行没有标出：$1/|y_i|$ 挪进了 $s_i$ 的指数，求梯度时每个 token 的权重仍然是 $\frac{s_i\hat A_i}{G|y_i|}$。DAPO 的另外两项改动（过滤全对全错的组、超长回答的软惩罚）改的是采样和奖励，不在目标的五项里。RLOO 把整条回答当作一个动作，直接用策略梯度，表里的后三列对它不适用。

  </Fragment>
</Compare>

## 推导

**RLOO 和只减均值。** RLOO（2402.14740）在 RLHF 的设置下（reward model 给整条回答打分）把整条回答当作一个动作，baseline 用同一个 prompt 其余 $k-1$ 个样本的平均分，这是一个无偏的估计；实验里 $k$ 取 2 和 4。论文的摘要说，PPO 的很多组件在这里没有必要。展开：

$$
A_i^\text{RLOO} = r_i - \frac{1}{G-1}\sum_{j \ne i} r_j = \frac{G}{G-1}\big(r_i - \text{mean}(\mathbf r)\big)
$$

Dr. GRPO 的附录也指出：只减均值的优势和 RLOO 只差一个常数倍。

**Dr. GRPO 的两种偏差**（2503.20783）：

- **按回答长度平均**：$\hat A_i > 0$ 时回答越短，每个 token 的梯度越大，偏向更短的正确回答；$\hat A_i < 0$ 时回答越长，每个 token 受罚越少，错误的回答越写越长。论文还指出不少开源 PPO 实现的 loss 也带长度偏差：有的按回答长度平均（如 OpenRLHF），有的对整个 batch 的 token 平均（如 trl、verl），分母都随回答长度变化。
- **除以 std**：std 小的题（太简单或太难）在更新里的权重更高。

修正是两处都去掉：优势只减均值，loss 在回答内求和以后除以一个常数（论文的代码用最大生成长度，并说别的常数也行）。`Oat-Zero-7B` 从 `Qwen2.5-Math-7B` 出发，在 8 张 A100 上训练 27 小时，AIME 2024 达到 43.3%。

**DAPO**（2503.14476）的目标：

$$
\mathcal J_\text{DAPO} = \mathbb E\Bigg[\frac{1}{\sum_{i=1}^G|o_i|}\sum_{i=1}^G\sum_{t=1}^{|o_i|}\min\Big(\rho_{i,t}\hat A_{i,t},\ \text{clip}(\rho_{i,t}, 1-\varepsilon_\text{low}, 1+\varepsilon_\text{high})\,\hat A_{i,t}\Big)\Bigg],\qquad 0 < \big|\{o_i : o_i\ \text{答对}\}\big| < G
$$

约束条件就是 Dynamic Sampling：留下的组既不全对也不全错。超长回答的软惩罚：

$$
R_\text{length}(y) = \begin{cases}0, & |y| \le L_\text{max} - L_\text{cache}\\[2pt] \dfrac{(L_\text{max} - L_\text{cache}) - |y|}{L_\text{cache}}, & L_\text{max} - L_\text{cache} < |y| \le L_\text{max}\\[2pt] -1, & |y| > L_\text{max}\end{cases}
$$

<Callout type="warn">
DAPO 的消融是逐项累加的（30、36、38、41、42、50）：每一行的提升是在前面的改动都已加上的基础上测的，不能读成各项单独的效果。
</Callout>

**GSPO**（2507.18071）的梯度（不考虑 clip）：

$$
\nabla_\theta\mathcal J_\text{GSPO} = \mathbb E\Big[\frac1G\sum_{i=1}^G s_i\hat A_i\cdot\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\nabla_\theta\log\pi_\theta(y_{i,t}|x, y_{i,<t})\Big]
$$

同一条回答的 token 权重相同。GRPO 的梯度里，每个 token 还要乘上它自己的 $\rho_{i,t}$，权重在回答内部参差不齐。论文的摘要说 GSPO 用在了最新的 Qwen3 模型上。`SAPO`（2511.20347）用一个由温度控制的平滑门代替硬 clip：GSPO 会压掉整条回答，它只压低有问题的 token。

**CISPO**（MiniMax-M1，2506.13585）的梯度是 $\text{sg}(\hat r_{i,t})\,\hat A_{i,t}\nabla_\theta\log\pi_\theta(o_{i,t})$：比值没越界时和 PPO 一样（$\nabla r = r\,\nabla\log\pi$），越界时权重停在边界上，梯度不归零。论文还给了一个统一的写法：加一个 token 级的 mask，把 PPO 会 clip 掉的 token 置 0，就回到 PPO 的信赖域。

**大规模的比较。** ScaleRL（2510.13786）用超过 40 万 GPU 小时做消融，用 sigmoid 曲线拟合算力和成绩。比较 loss 类型时，CISPO 和 GSPO 的渐近性能都明显高于 DAPO，CISPO 略好于 GSPO；最终的 recipe 用了 CISPO。不过在完整的 recipe 上把 CISPO 换回 DAPO 时，渐近性能相近，差别在效率上。它的摘要也说，loss 聚合、归一化这类细节主要影响计算效率，基本不改变渐近性能。

## 手撕

下面实现 RLOO 和 Dr. GRPO 的优势、DAPO 的 dynamic sampling、超长惩罚和 loss、GSPO 的序列级比值和 loss，以及 CISPO 的 loss；GRPO 的优势和 loss 复用「PPO、DPO 与 GRPO」那一页的 `grpo_advantages` 和 `grpo_loss`。测试检查：RLOO 正好是只减均值的 $G/(G-1)$ 倍；除以 std 以后每组优势的平方和都是 $G-1$；全对全错的组被过滤；超长惩罚在最后 4096 个 token 上从 0 降到 −1；比值 1.25 的 token 在 $\varepsilon_\text{high} = 0.28$ 下还有梯度；token 级平均给每个 token 相同的权重，长度相同、clip 对称时 DAPO 就是不带 KL 的 GRPO；GSPO 的比值是几何平均、忽略 padding、整条回答一起 clip；CISPO 在 DAPO 梯度为 0 的地方保留梯度，不越界时和 DAPO 一样；另外锁定本页「面试追问」里那道计算题的数字。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="alignment-rl/grpo_variants.py" region="main" />
````

- [ ] **Step 8: 登记缩写**

`src/data/glossary.ts`，`RLOO`、`DAPO` 两条改 topic：

原文：

```ts
      desc: '每题采样 k 个回答，每个回答的 baseline 用其余 k − 1 个的平均分，不需要 value model。',
      topic: 'ppo-dpo-grpo',
```

改成：

```ts
      desc: '每题采样 k 个回答，每个回答的 baseline 用其余 k − 1 个的平均分，不需要 value model。',
      topic: 'grpo-variants',
```

原文：

```ts
      desc: '在 GRPO 上做的四个改动：上下界分开的 clip、过滤无梯度的组、token 级平均的 loss、超长回答的长度惩罚。',
      topic: 'ppo-dpo-grpo',
```

改成：

```ts
      desc: '在 GRPO 上做的四个改动：上下界分开的 clip、过滤无梯度的组、token 级平均的 loss、超长回答的长度惩罚。',
      topic: 'grpo-variants',
```

`GSPO` 那一条改 topic，后面加 `CISPO`：

原文：

```ts
      desc: '序列似然比按长度做几何平均（s_i = (π_θ/π_old)^(1/|y_i|)）再 clip，动机是 MoE 模型里专家激活波动导致 token 级比值不稳定。',
      topic: 'ppo-dpo-grpo',
    },
```

改成：

```ts
      desc: '序列似然比按长度做几何平均（s_i = (π_θ/π_old)^(1/|y_i|)）再 clip，动机是 MoE 模型里专家激活波动导致 token 级比值不稳定。',
      topic: 'grpo-variants',
    },
    {
      term: 'CISPO',
      full: 'Clipped IS-weight Policy Optimization',
      zh: '截断重要性权重的策略优化',
      desc: '把重要性采样权重截断并 stop-gradient，再乘上 log π 的梯度：PPO 会 clip 掉的 token 也保留梯度。出自 MiniMax-M1。',
      topic: 'grpo-variants',
    },
```

- [ ] **Step 9: ppo-dpo-grpo 的四处修改（A5.1、A5.5）和两条反向链接**

`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`，`align-grpo-variants` 的题型改成概念，答案改短（原文从题目的 `id` 一行到 DAPO 第 4 项的最后一句）：

原文：

```mdx
  - id: align-grpo-variants
    type: 对比
    q: GRPO 的 loss 有哪些已知的偏差？Dr. GRPO 和 DAPO 各自怎么改？
    a: |
      GRPO 的目标（省略 KL 项）：

      $$\frac1G\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\Big(\rho_{i,t}\hat A_i,\ \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\,\hat A_i\Big),\qquad \hat A_i = \frac{r_i - \text{mean}(\mathbf r)}{\text{std}(\mathbf r)}$$

      $\rho_{i,t}$ 是新旧策略在第 $t$ 个 token 上的概率比。Dr. GRPO 指出两个归一化各带来一种偏差：

      - **除以回答长度 $|o_i|$**：答错（$\hat A_i < 0$）时，回答越长，每个 token 分到的惩罚越小，错误的回答会越写越长；答对时则偏向更短的回答。
      - **除以组内标准差**：分数几乎一样的组（太简单或太难的题）标准差很小，优势被放大，这些题在更新里的权重反而更高。

      **Dr. GRPO**：两处都去掉。不再除以标准差；也不按每个回答的长度平均，改成除以一个常数（例如最大生成长度）。

      **DAPO** 的四个改动：

      1. **Clip-Higher**：上下界分开设，$\varepsilon_\text{low} = 0.2$，$\varepsilon_\text{high} = 0.28$。放宽上界，原本概率低的 token 也能被明显抬高，保持探索，避免熵塌缩。
      2. **Dynamic Sampling**：过滤掉全对或全错的组（这些组的优势全是 0，没有梯度），继续采样，直到 batch 里都是有效的组。
      3. **token 级的 loss**：一组里所有 token 的 loss 加起来，再除以总 token 数 $\sum_i|o_i|$。长回答里的每个 token 不再因为回答长而被稀释。
      4. **Overlong Reward Shaping**：对超长的回答按长度逐步加罚，减少截断带来的 reward 噪声。论文的 Overlong Reward Shaping 包括两部分：Overlong Filtering 直接屏蔽被截断样本的 loss，Soft Overlong Punishment 对超长样本加按长度递增的惩罚。
```

改成：

```mdx
  - id: align-grpo-variants
    type: 概念
    q: GRPO 的 loss 有哪些已知的偏差？Dr. GRPO 和 DAPO 各自怎么改？
    a: |
      GRPO 的目标（省略 KL 项）：

      $$\frac1G\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\Big(\rho_{i,t}\hat A_i,\ \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\,\hat A_i\Big),\qquad \hat A_i = \frac{r_i - \text{mean}(\mathbf r)}{\text{std}(\mathbf r)}$$

      **Dr. GRPO** 指出两个归一化各带来一种偏差，并把两处都去掉：除以回答长度 $|o_i|$，答错时回答越长、每个 token 受罚越少，错误的回答越写越长；除以组内 std，太简单或太难的题权重更高。

      **DAPO** 去掉 KL 项，再做四个改动：clip 的上界放宽到 $1 + 0.28$、过滤全对或全错的组、所有 token 一起平均的 loss、超长回答的软惩罚。

      每个改动的动机和 DAPO 的消融数字，以及 RLOO、GSPO、CISPO 的做法，见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页。
```

同一个文件，紧接着上面「改成」的最后一行，**删掉一个空行和后面以 `      DAPO 还去掉了 KL 项` 开头的那一整行**（这一行的后半句 5b 改过，见「依赖 5b 的原文」第 3 条；不管它现在怎么写，整行删掉，它的意思已经并进上面的「**DAPO** 去掉 KL 项」）。删完以后，`那一页。` 的下一行是 `  - id: align-k3-kl`。

同一个文件，「推导」一节的「之后的改进」，在 GSPO 一条后面加 CISPO 一条和一句指向：

原文：

```mdx
- **GSPO**：序列似然比按长度做几何平均（$s_i = (\pi_\theta/\pi_\text{old})^{1/|y_i|}$）再 clip，动机是 MoE 模型里专家激活波动导致 token 级比值不稳定。
```

改成：

```mdx
- **GSPO**：序列似然比按长度做几何平均（$s_i = (\pi_\theta/\pi_\text{old})^{1/|y_i|}$）再 clip，动机是 MoE 模型里专家激活波动导致 token 级比值不稳定。
- **CISPO**（MiniMax-M1）：不把越过 clip 边界的 token 的梯度丢掉，而是截断重要性权重本身并 stop-gradient，每个 token 都保留梯度。

几种改法各改了 GRPO 目标的哪一项，见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页。
```

同一个文件，papers 在 Dr. GRPO 后面加 MiniMax-M1：

原文：

```mdx
  - { title: "Understanding R1-Zero-Like Training: A Critical Perspective", arxiv: "2503.20783", year: 2025 }
```

改成：

```mdx
  - { title: "Understanding R1-Zero-Like Training: A Critical Perspective", arxiv: "2503.20783", year: 2025 }
  - { title: "MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention", arxiv: "2506.13585", year: 2025 }
```

同一个文件，`related`（5b 写的，见「依赖 5b 的原文」第 2 条）：

原文：

```mdx
related: [zero-fsdp, rlhf-rlaif, reward-models, rlvr, ppo-clip-gae, kl-estimators, dpo-variants]
```

改成：

```mdx
related: [zero-fsdp, rlhf-rlaif, reward-models, rlvr, ppo-clip-gae, kl-estimators, dpo-variants, grpo-variants]
```

`src/content/topics/alignment-rl/rlvr.mdx`（5b 写的，见「依赖 5b 的原文」第 4 条）：

原文：

```mdx
related: [rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae]
```

改成：

```mdx
related: [rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae, grpo-variants]
```

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/grpo-variants.spec.ts tests/e2e/ppo-dpo-grpo.spec.ts tests/e2e/rlvr.spec.ts`
Expected：`32 page(s) built`；`33 passed`、`1 skipped`（ppo-dpo-grpo 原有的「on mobile the three panels stack」在 desktop 上跳过）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单（5b 加的 dpo-variants 那一段的最后，见「依赖 5b 的原文」第 5 条）：

原文：

```markdown
和 `average_logprob` 的一行）；
```

改成：

```markdown
和 `average_logprob` 的一行）；grpo-variants 的 `base`、`std`、`agg`、`ratio`、`clip`（四个面板的同名一行、表格的同名一列和 `grpo_variants.py` 里对应的行：`base` 是 RLOO 的 baseline，`std` 是 Dr. GRPO 只减均值的一行，`agg` 是 DAPO 和 CISPO 的 return 一行，`ratio` 是 GSPO 的序列级比值，`clip` 是 DAPO、GSPO、CISPO 的三行 clip）；
```

同一个文件，「手撕代码」一节现有解法的清单（5b 加的 `dpo_variants.py` 那一条的最后，见「依赖 5b 的原文」第 6 条）：

原文：

```markdown
从 `ppo_dpo_grpo` 导入 `sequence_logprob`）、
```

改成：

```markdown
从 `ppo_dpo_grpo` 导入 `sequence_logprob`）、`alignment-rl/grpo_variants.py`（RLOO 和 Dr. GRPO 的优势、DAPO 的 dynamic sampling、超长惩罚和 loss、GSPO 的序列级比值和 loss、CISPO 的 loss，PyTorch；测试从 `ppo_dpo_grpo` 导入 `grpo_advantages` 和 `grpo_loss` 做对照）、
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  388 passed (388)`（本任务不加单元测试）；pytest `193 passed`；`32 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`399 passed`、`11 skipped`（本页的 spec 14 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 46、对比 21、计算 23、开放 18、手撕 17，共 125 题（`align-grpo-variants` 从对比改成概念，本页加了一道对比题）。

- [ ] **Step 13: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/grpo-variants/`：
- 1280 宽：四个面板一行，等宽，面板之间没有箭头。每个面板五行（基线、std、聚合、比值、clip），每行的值一行写得下（最长的是 `ρ_i,t token 级`）；Dr. GRPO 的 std 和聚合、DAPO 的聚合和 clip、GSPO 的比值和 clip、CISPO 的聚合和 clip 是警示色的边框和文字；每个面板最下面「和 GRPO 不同的 2 项」。面板的说明一行写得下（「去掉两种归一化」「放宽上界，token 级平均」「序列级的比值」「截断权重，不丢梯度」）。
- 鼠标移到任何一个面板的「clip」一行：四个面板的 clip 一行一起有底色，表格「clip 方式」一列高亮，代码里 `dapo_loss`、`gspo_loss` 的 clip 一行和 `cispo_loss` 的 `w = …` 一行高亮。移到「聚合」：表格「长度聚合」一列和 `dapo_loss`、`cispo_loss` 的 return 两行高亮。移到「基线」：「baseline」一列和 `rloo_advantages` 的 `baseline = …` 高亮。
- 维度表 6 行 5 列，没有横向滚动条；RLOO 那一行是「其余 G − 1 个的平均」「不除」「整条一个动作」「不用比值」「不 clip」；GSPO 的 clip 一格里的 $s_i$ 正常渲染。图注两段，公式正常渲染。
- 390 宽：面板排成 2 × 2，每行的值不折行；维度表在自己的框里横向滚动；「手撕」的代码块在自己的框里横向滚动。
- 暗色主题：警示色的边框和文字、高亮的底色都看得清。
- `RLOO`、`DAPO`、`GSPO`、`CISPO` 第一次出现时有虚下划线，弹框里没有「详解」链接（就是本页）；在 ppo-dpo-grpo 页上点这四个缩写都能跳到本页。ppo-dpo-grpo 的 `align-grpo-variants` 是概念题，短版最后一句指向本页，下面没有「↑ 回看图示对比」；「之后的改进」里有 CISPO 一条和指向本页的一句；papers 里有 MiniMax-M1。页面底部「相关知识点」有 ppo-dpo-grpo 和 rlvr，两页底部都链回本页；ppo-dpo-grpo 的相关知识点图里 8 个节点不重叠。coding 模块页（`/coding/`）里列出了本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: 提交**

```bash
git add solutions/alignment-rl/grpo_variants.py solutions/alignment-rl/test_grpo_variants.py tests/e2e/grpo-variants.spec.ts src/content/topics/alignment-rl/grpo-variants.mdx src/data/glossary.ts src/content/topics/alignment-rl/ppo-dpo-grpo.mdx src/content/topics/alignment-rl/rlvr.mdx README.md
git commit -m "feat: grpo-variants topic with RLOO, Dr. GRPO, DAPO, GSPO and CISPO solutions, tests and E2E; shorten align-grpo-variants"
```


---

### Task 3: loss-aggregation 的图（`AggWeightsExplorer`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/loss-aggregation.ts`、`src/components/viz/AggWeightsExplorer.tsx`、`tests/unit/loss-aggregation.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Explorable`（`src/components/viz/Explorable.tsx`：`label`、`params: { key, label, min, max, step?, initial, format }[]`，children 是拿到各参数当前值的 render 函数）；图元 `Board`（`width`、`height`、`label`）。
- Produces：
  - `src/lib/loss-aggregation.ts`：类型 `AggMode = 'seq' | 'token' | 'const'`；`AGG_MODES`、`AGG_NAME`（GRPO、DAPO、Dr. GRPO）、`AGG_G = 2`、`AGG_LMAX = 2000`；`tokenWeight(mode, len, lens)`；`aggWeights(mode, lens)` 返回 `{ token: number[]; total: number[] }`；`agTok(w)`（乘 1000，两位小数）、`agSum(w)`（两位小数）；几何 `AG`、`AG_H`、`agW(len)`、`agH(w)`（超出 `AG.MAX_TOKEN_W` 时抛错）、`agBase(i)`。
  - 组件：默认导出 `AggWeightsExplorer`（两个滑块，名字是「正确回答的长度」「错误回答的长度」）；命名导出 `AggBars({ pos, neg })`，外层 `div.agx[data-lens="pos neg"]`。
  - 类名和 key：每行 `g.agx__mode[data-agx=mode][data-hl=mode]`，里面 `rect.agx__bar--pos`、`rect.agx__bar--neg`；读数 `p.agx__row[data-agx=mode][data-hl=mode]`，里面 `b[data-v="<mode>-tok-pos"]`、`-tok-neg`、`-sum-pos`、`-sum-neg`。图下的说明是 `p.agx__note`。
  - Task 4 的页面和 E2E 用到这些类名、读数和滑块的名字。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/loss-aggregation.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import AggWeightsExplorer, { AggBars } from '../../src/components/viz/AggWeightsExplorer';
import { AG, AG_H, agBase, agH, AGG_MODES, agSum, agTok, agW, aggWeights, tokenWeight } from '../../src/lib/loss-aggregation';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const LENS = [200, 400, 800, 1200, 1600, 2000];

describe('aggWeights', () => {
  it('at 400 and 1600 tokens: GRPO 1.25 / 0.31 per token and 0.5 each in total, DAPO 0.5 per token, Dr. GRPO 0.25', () => {
    const lens = [400, 1600];
    expect(aggWeights('seq', lens).token).toEqual([1 / 800, 1 / 3200]);
    expect(aggWeights('seq', lens).total).toEqual([0.5, 0.5]);
    expect(aggWeights('token', lens).token).toEqual([1 / 2000, 1 / 2000]);
    expect(aggWeights('token', lens).total.map(agSum)).toEqual(['0.20', '0.80']);
    expect(aggWeights('const', lens).token).toEqual([1 / 4000, 1 / 4000]);
    expect(aggWeights('const', lens).total.map(agSum)).toEqual(['0.10', '0.40']);
  });
  it('GRPO and DAPO hand out a total weight of 1; GRPO splits it evenly, DAPO by length', () => {
    for (const a of LENS)
      for (const b of LENS) {
        for (const m of ['seq', 'token'] as const) expect(aggWeights(m, [a, b]).total.reduce((x, y) => x + y)).toBeCloseTo(1, 12);
        expect(aggWeights('seq', [a, b]).total).toEqual([0.5, 0.5]);
        expect(aggWeights('token', [a, b]).total[1] / aggWeights('token', [a, b]).total[0]).toBeCloseTo(b / a, 12);
      }
  });
  it('Dr. GRPO keeps the same per-token weight whatever the lengths, and never hands out more than 1', () => {
    for (const a of LENS)
      for (const b of LENS) {
        const w = aggWeights('const', [a, b]);
        expect(w.token).toEqual([1 / 4000, 1 / 4000]);
        expect(w.total[0] + w.total[1]).toBeLessThanOrEqual(1);
      }
    // 两条回答都写满 L_max 时，三种方式完全相同
    for (const m of AGG_MODES) expect(tokenWeight(m, 2000, [2000, 2000])).toBe(1 / 4000);
  });
  it('formats per-token weights in units of 10⁻³ with two decimals', () => {
    expect(agTok(1 / 3200)).toBe('0.31');
    expect(agTok(1 / 800)).toBe('1.25');
    expect(agSum(0.5)).toBe('0.50');
  });
});

describe('geometry', () => {
  it('width follows the length, height follows the per-token weight, and the three rows fit the board', () => {
    expect([agW(200), agW(1000), agW(2000)]).toEqual([11.2, 56, 112]);
    expect([agH(1 / 400), agH(1 / 4000)]).toEqual([44, 4.4]);
    expect(() => agH(1 / 300)).toThrow('outside');
    expect([agBase(0), agBase(1), agBase(2)]).toEqual([66, 122, 178]);
    expect(AG_H).toBe(182);
    expect(AG.X_NEG + AG.MAX_W).toBeLessThanOrEqual(AG.W);
    // 最高的矩形（200 个 token 的 GRPO）不会顶到上一行
    expect(agBase(1) - agH(1 / 400)).toBeGreaterThan(agBase(0));
  });
});

describe('AggBars', () => {
  it('400 and 1600 tokens: three rows of two bars and the readouts', () => {
    const html = renderToStaticMarkup(<AggBars pos={400} neg={1600} />);
    expect(html).toContain('data-lens="400,1600"');
    expect(count(html, /class="agx__bar agx__bar--pos"/g)).toBe(3);
    expect(count(html, /class="agx__bar agx__bar--neg"/g)).toBe(3);
    expect(html).toContain('<g class="agx__mode" data-agx="seq" data-hl="seq">');
    expect(html).toContain(`<rect class="agx__bar agx__bar--pos" x="74" y="${66 - 22}" width="22.4" height="22"></rect>`);
    expect(html).toContain(`<rect class="agx__bar agx__bar--neg" x="198" y="${66 - 5.5}" width="89.6" height="5.5"></rect>`);
    expect([read(html, 'seq-tok-pos'), read(html, 'seq-tok-neg'), read(html, 'seq-sum-pos'), read(html, 'seq-sum-neg')]).toEqual(['1.25', '0.31', '0.50', '0.50']);
    expect([read(html, 'token-tok-pos'), read(html, 'token-sum-pos'), read(html, 'token-sum-neg')]).toEqual(['0.50', '0.20', '0.80']);
    expect([read(html, 'const-tok-neg'), read(html, 'const-sum-pos'), read(html, 'const-sum-neg')]).toEqual(['0.25', '0.10', '0.40']);
    expect(count(html, /class="agx__row" data-agx="(seq|token|const)" data-hl=/g)).toBe(3);
  });
  it('both answers at 2000 tokens: every bar is the same', () => {
    const html = renderToStaticMarkup(<AggBars pos={2000} neg={2000} />);
    for (const m of AGG_MODES) expect(read(html, `${m}-tok-pos`)).toBe('0.25');
    expect(count(html, /height="4.4"/g)).toBe(6);
  });
});

describe('AggWeightsExplorer', () => {
  it('starts at 400 and 1600 tokens with two sliders', () => {
    const html = renderToStaticMarkup(<AggWeightsExplorer />);
    expect(html).toContain('data-lens="400,1600"');
    expect(count(html, /type="range"/g)).toBe(2);
    expect(html).toContain('aria-valuetext="400"');
    expect(html).toContain('aria-valuetext="1600"');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/loss-aggregation.test.tsx`
Expected：失败，`Failed to resolve import`（组件和数据文件还不存在）。

- [ ] **Step 3: 实现数据和几何**

`src/lib/loss-aggregation.ts`（新建）：

```ts
/**
 * loss-aggregation「图示」的数据和几何：一道题采样 G = 2 个回答，一个答对（A = +1）、一个答错（A = −1），
 * 三种聚合方式下每个 token 在 loss 里的权重（不含优势）和每条回答的总权重。
 * GRPO 先在回答内平均再对回答平均，DAPO 把所有 token 一起平均，Dr. GRPO 除以常数 G·L_max。
 */

export type AggMode = 'seq' | 'token' | 'const';
export const AGG_MODES: readonly AggMode[] = ['seq', 'token', 'const'];
export const AGG_NAME: Record<AggMode, string> = { seq: 'GRPO', token: 'DAPO', const: 'Dr. GRPO' };

/** 一组的回答数和 Dr. GRPO 的最大生成长度 */
export const AGG_G = 2;
export const AGG_LMAX = 2000;

/** 长度为 len 的回答里，一个 token 的权重；lens 是同一组所有回答的长度 */
export function tokenWeight(mode: AggMode, len: number, lens: readonly number[]): number {
  if (mode === 'seq') return 1 / (lens.length * len);
  if (mode === 'token') return 1 / lens.reduce((a, b) => a + b, 0);
  return 1 / (lens.length * AGG_LMAX);
}

/** 每条回答的每 token 权重和总权重（总权重 = 每 token 权重乘上长度） */
export function aggWeights(mode: AggMode, lens: readonly number[]): { token: number[]; total: number[] } {
  const token = lens.map((l) => tokenWeight(mode, l, lens));
  return { token, total: token.map((w, i) => w * lens[i]) };
}

/** 读数：每 token 的权重按 ×10⁻³ 显示，总权重直接显示，都保留 2 位小数 */
export const agTok = (w: number): string => (w * 1000).toFixed(2);
export const agSum = (w: number): string => w.toFixed(2);

/** 几何：每种方式一行，左边是名字，右边两个矩形（宽 ∝ 长度，高 ∝ 每 token 的权重，面积 ∝ 总权重） */
export const AG = {
  W: 320,
  NAME_X: 4,
  X_POS: 74,
  X_NEG: 198,
  MAX_W: 112,
  TOP: 22,
  ROW_H: 44,
  ROW_GAP: 12,
  MAX_LEN: 2000,
  /** 每 token 权重的最大值：G = 2、长度 200 时 GRPO 和 DAPO 都是 1/400 */
  MAX_TOKEN_W: 1 / 400,
} as const;
export const AG_H = AG.TOP + AGG_MODES.length * AG.ROW_H + (AGG_MODES.length - 1) * AG.ROW_GAP + 4;

const r2 = (v: number) => Math.round(v * 100) / 100;
export const agW = (len: number): number => r2((len / AG.MAX_LEN) * AG.MAX_W);
export function agH(w: number): number {
  if (w > AG.MAX_TOKEN_W + 1e-12) throw new Error(`token weight ${w} outside the plot`);
  return r2((w / AG.MAX_TOKEN_W) * AG.ROW_H);
}
/** 第 i 行的底边 */
export const agBase = (i: number): number => AG.TOP + i * (AG.ROW_H + AG.ROW_GAP) + AG.ROW_H;
```

- [ ] **Step 4: 实现组件**

`src/components/viz/AggWeightsExplorer.tsx`（新建）：

```tsx
import { AG, AG_H, agBase, agH, AGG_LMAX, AGG_MODES, AGG_NAME, agSum, agTok, agW, aggWeights } from '../../lib/loss-aggregation';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** 正确回答和错误回答的长度（token 数） */
  pos: number;
  neg: number;
}

/**
 * 三行是 GRPO、DAPO、Dr. GRPO 三种聚合方式；每行左边的矩形是正确回答，右边是错误回答：
 * 宽是回答长度，高是每个 token 在 loss 里的权重，面积就是这条回答的总权重。下面的读数是同样的数。
 * 联动 key：seq、token、const（一行矩形、读数的一行 ↔ loss_aggregation.py 里对应的一行）。
 */
export function AggBars({ pos, neg }: Props) {
  const lens = [pos, neg];
  const ws = AGG_MODES.map((m) => aggWeights(m, lens));
  return (
    <div className="agx" data-lens={`${pos},${neg}`}>
      <Board width={AG.W} height={AG_H} label={`正确回答 ${pos} 个 token、错误回答 ${neg} 个 token 时，三种聚合方式下每个 token 的权重和每条回答的总权重`}>
        <text className="agx__head" x={AG.X_POS} y={12}>
          正确 A = +1
        </text>
        <text className="agx__head" x={AG.X_NEG} y={12}>
          错误 A = −1
        </text>
        {AGG_MODES.map((m, i) => {
          const base = agBase(i);
          const [hp, hn] = ws[i].token.map(agH);
          return (
            <g key={m} className="agx__mode" data-agx={m} data-hl={m}>
              <text className="agx__name" x={AG.NAME_X} y={base - 3}>
                {AGG_NAME[m]}
              </text>
              <line className="agx__base" x1={AG.X_POS} y1={base} x2={AG.X_NEG + AG.MAX_W} y2={base} />
              <rect className="agx__bar agx__bar--pos" x={AG.X_POS} y={base - hp} width={agW(pos)} height={hp} />
              <rect className="agx__bar agx__bar--neg" x={AG.X_NEG} y={base - hn} width={agW(neg)} height={hn} />
            </g>
          );
        })}
      </Board>
      <div className="agx__read mono">
        <p className="agx__th">
          <span />
          <span>每个 token ×10⁻³</span>
          <span>总权重</span>
        </p>
        {AGG_MODES.map((m, i) => (
          <p key={m} className="agx__row" data-agx={m} data-hl={m}>
            <span>{AGG_NAME[m]}</span>
            <span>
              <b data-v={`${m}-tok-pos`}>{agTok(ws[i].token[0])}</b>
              {' / '}
              <b data-v={`${m}-tok-neg`}>{agTok(ws[i].token[1])}</b>
            </span>
            <span>
              <b data-v={`${m}-sum-pos`}>{agSum(ws[i].total[0])}</b>
              {' / '}
              <b data-v={`${m}-sum-neg`}>{agSum(ws[i].total[1])}</b>
            </span>
          </p>
        ))}
      </div>
    </div>
  );
}

/** 拖动两条回答的长度，看三种聚合方式怎么分配权重（loss-aggregation 页「图示」） */
export default function AggWeightsExplorer() {
  return (
    <Explorable
      label="三种 loss 聚合方式：拖动正确回答和错误回答的长度，看每个 token 的权重和每条回答的总权重"
      params={[
        { key: 'pos', label: '正确回答的长度', min: 200, max: 2000, step: 200, initial: 400 },
        { key: 'neg', label: '错误回答的长度', min: 200, max: 2000, step: 200, initial: 1600 },
      ]}
    >
      {({ pos, neg }) => (
        <>
          <AggBars pos={pos} neg={neg} />
          <p className="agx__note">
            一道题采样 2 个回答，一个答对、一个答错，优势取 +1 和 −1。矩形的宽是回答长度，高是每个 token 在 loss 里的权重（不含优势），面积就是这条回答的总权重；读数里斜线前是正确回答，后是错误回答。Dr. GRPO 的常数取 G·L_max，L_max = {AGG_LMAX}。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/loss-aggregation.test.tsx`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- AggWeightsExplorer（loss-aggregation 的「图示」：三种聚合方式下每个 token 的权重） ---------- */
.agx .viz-svg { max-width: 420px; margin-inline: auto; }
.agx__base { stroke: var(--viz-muted); stroke-width: 1; }
.agx__bar--pos { fill: var(--accent); }
.agx__bar--neg { fill: var(--warn); }
.viz-svg .agx__name { font-size: 10px; fill: var(--text); }
.viz-svg .agx__head { font-size: 9.5px; fill: var(--text-2); }
.agx__read { margin: 10px auto 0; max-width: 420px; font-size: 0.8rem; line-height: 1.7; }
.agx__read p { display: grid; grid-template-columns: 5.5em minmax(0, 1fr) minmax(0, 1fr); gap: 6px; margin: 0; padding: 0 4px; border-radius: 4px; }
.agx__th { font-size: 0.72rem; color: var(--text-2); }
.agx__read b { color: var(--accent); font-weight: 600; }
.agx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.agx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次，都在 `src/lib/loss-aggregation.ts`），跑 `npx vitest run tests/unit/loss-aggregation.test.tsx`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. DAPO 也按回答平均：把 `if (mode === 'token') return 1 / lens.reduce((a, b) => a + b, 0);` 改成 `if (mode === 'token') return 1 / (lens.length * len);`。Expected：`Tests  3 failed | 5 passed (8)`（「at 400 and 1600 tokens: GRPO 1.25 / 0.31 per token and 0.5 each in total, …」、「GRPO and DAPO hand out a total weight of 1; GRPO splits it evenly, DAPO by length」、「400 and 1600 tokens: three rows of two bars and the readouts」）。
2. Dr. GRPO 忘了除以 $G$：把 `return 1 / (lens.length * AGG_LMAX);` 改成 `return 1 / AGG_LMAX;`。Expected：`Tests  4 failed | 4 passed (8)`（「at 400 and 1600 tokens: …」、「Dr. GRPO keeps the same per-token weight whatever the lengths, and never hands out more than 1」、「400 and 1600 tokens: three rows of two bars and the readouts」、「both answers at 2000 tokens: every bar is the same」）。

恢复后再跑一次，`Tests  8 passed (8)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 Task 1 加的 `GrpoVariantPanel` 之后加一条：

原文：

```markdown
不是演变关系）。
```

改成：

```markdown
不是演变关系）。
  - `AggWeightsExplorer`（loss-aggregation）：Explorable，拖动一条正确回答和一条错误回答的长度；画图的是 `AggBars`（`pos`、`neg`），GRPO、DAPO、Dr. GRPO 三行，每行两个矩形，宽是回答长度、高是每个 token 在 loss 里的权重、面积是这条回答的总权重，下面的读数是同样的数。数据和几何在 `src/lib/loss-aggregation.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `agx__` 一节。
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  396 passed (396)`；pytest `193 passed`；`32 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`399 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/loss-aggregation.ts src/components/viz/AggWeightsExplorer.tsx tests/unit/loss-aggregation.test.tsx src/styles/viz.css README.md
git commit -m "feat: AggWeightsExplorer for per-token weights under three loss aggregations"
```


---

### Task 4: loss-aggregation 知识点（五种聚合方式的 PyTorch 解法 + 页面 + E2E）

**推荐模型：** standard（内容完整，照抄；有解法、pytest 和两边的 `related`）

**Files:**
- Create: `solutions/alignment-rl/loss_aggregation.py`、`solutions/alignment-rl/test_loss_aggregation.py`、`tests/e2e/loss-aggregation.spec.ts`、`src/content/topics/alignment-rl/loss-aggregation.mdx`
- Modify: `src/content/topics/alignment-rl/grpo-variants.mdx`（`grpo-compare` 的一句指向、`related`）、`README.md`

**Interfaces:**
- Consumes：Task 3 的 `AggWeightsExplorer`（`@/components/viz/AggWeightsExplorer`，页面上 `client:visible`）；`Callout`；`AnnotatedCode`（`src="alignment-rl/loss_aggregation.py" region="main"`）；`ppo_dpo_grpo.py` 的 `grpo_loss` 和 Task 2 的 `grpo_variants.dapo_loss`（测试里做对照）。
- Produces：
  - `loss_aggregation.py`：`sample_mean(per_token, mask)`；`prompt_mean(per_token, mask)`；`batch_token_mean(per_token, mask)`；`constant_norm(per_token, mask, max_len)`；`balanced_mean(per_token, mask, adv)`。`per_token`、`mask` 是 `(Q, G, T)`（`per_token` 已经乘上了优势），`adv` 是 `(Q, G)`。行尾 `@hl:seq`、`@hl:token`、`@hl:const` 各一行。
  - 页面 `/alignment-rl/loss-aggregation/`，标题「token 级与序列级 loss 聚合」，章节是 直觉 / 图示 / 推导 / 手撕。
  - 4 道题：`agg-weights-calc`（计算）、`agg-compare`（对比）、`agg-tension`（概念）、`agg-impl`（手撕）。
  - 论文 6 篇。`related: [grpo-variants]`。
  - grpo-variants 变成 `[ppo-dpo-grpo, rlvr, loss-aggregation]`，`grpo-compare` 的最后一段指向本页。

- [ ] **Step 1: 写失败的 pytest**

`solutions/alignment-rl/test_loss_aggregation.py`（新建）：

```python
import pytest
import torch

from grpo_variants import dapo_loss
from loss_aggregation import balanced_mean, batch_token_mean, constant_norm, prompt_mean, sample_mean
from ppo_dpo_grpo import grpo_loss


def lengths_mask(*groups, T=None):
    # 每组若干个回答的长度 → (Q, G, T) 的 mask
    T = T or max(max(g) for g in groups)
    return torch.tensor([[[1.0] * n + [0.0] * (T - n) for n in g] for g in groups])


def weights(fn, mask, *args):
    # 每个 token 的权重：汇总结果对这个 token 的 loss 的导数
    x = torch.zeros(mask.shape, requires_grad=True)
    fn(x, mask, *args).backward()
    return x.grad


def per_answer(w, mask):
    # 每条回答的总权重
    return (w * mask).sum(-1)


def test_the_page_example():
    # 本页「图示」的初始状态和「面试追问」的计算题：一道题、两个回答，长 400 和 1600
    mask = lengths_mask([400, 1600])
    w = weights(sample_mean, mask)
    assert w[0, 0, 0].item() == pytest.approx(1 / 800) and w[0, 1, 0].item() == pytest.approx(1 / 3200)
    torch.testing.assert_close(per_answer(w, mask), torch.tensor([[0.5, 0.5]]))
    w = weights(prompt_mean, mask)
    assert w[0, 0, 0].item() == pytest.approx(1 / 2000) == w[0, 1, 0].item()
    torch.testing.assert_close(per_answer(w, mask), torch.tensor([[0.2, 0.8]]))
    w = weights(constant_norm, mask, 2000)
    torch.testing.assert_close(per_answer(w, mask), torch.tensor([[0.1, 0.4]]))


def test_padding_gets_no_weight():
    mask = lengths_mask([3, 5], [2, 4])
    junk = torch.where(mask > 0, torch.zeros_like(mask), torch.full_like(mask, 1e6))
    for fn, args in [(sample_mean, ()), (prompt_mean, ()), (batch_token_mean, ()), (constant_norm, (5,)), (balanced_mean, (torch.tensor([[1.0, -1.0], [-1.0, 1.0]]),))]:
        assert fn(junk, mask, *args).item() == 0.0
        assert (weights(fn, mask, *args)[mask == 0] == 0).all()


def test_grpo_loss_uses_the_sample_mean_and_dapo_loss_the_prompt_mean():
    # ρ = 1 时，loss 对 logp 的梯度是 −A 乘上这个 token 的权重
    mask = lengths_mask([2, 6, 3])
    m2, adv, logp = mask[0], torch.tensor([1.0, -0.5, 2.0]), torch.zeros(3, 6, requires_grad=True)
    grpo_loss(logp, logp.detach(), logp.detach(), adv, m2, beta=0.0).backward()
    torch.testing.assert_close(logp.grad, -adv[:, None] * weights(sample_mean, mask)[0])
    logp.grad = None
    dapo_loss(logp, logp.detach(), adv, m2).backward()
    torch.testing.assert_close(logp.grad, -adv[:, None] * weights(prompt_mean, mask)[0])


def test_prompt_mean_and_batch_token_mean_differ_once_prompts_have_different_total_lengths():
    mask = lengths_mask([2, 2], [6, 6])
    wp, wb = weights(prompt_mean, mask), weights(batch_token_mean, mask)
    assert wp[0, 0, 0].item() == pytest.approx(1 / 8) and wp[1, 0, 0].item() == pytest.approx(1 / 24)
    assert wb[0, 0, 0].item() == pytest.approx(1 / 16) == wb[1, 0, 0].item()
    # 每道题的回答总长度相同时，两者一样
    same = lengths_mask([2, 6], [5, 3])
    torch.testing.assert_close(weights(prompt_mean, same), weights(batch_token_mean, same))


def test_constant_norm_gives_every_token_the_same_weight_whatever_the_length():
    mask = lengths_mask([1, 7], [4, 2], T=8)
    w = weights(constant_norm, mask, 8)
    torch.testing.assert_close(w, mask / (2 * 2 * 8))


def test_balanced_mean_gives_positives_and_negatives_their_share_of_the_group():
    # 一组 4 个回答：1 个正样本长 10，3 个负样本各长 2
    mask = lengths_mask([10, 2, 2, 2])
    adv = torch.tensor([[1.5, -0.5, -0.5, -0.5]])
    total = per_answer(weights(balanced_mean, mask, adv), mask)
    torch.testing.assert_close(total, torch.tensor([[0.25, 0.25, 0.25, 0.25]]))
    # 按 token 平均时，正样本因为长，总权重是 10/16
    torch.testing.assert_close(per_answer(weights(prompt_mean, mask), mask), torch.tensor([[10 / 16, 2 / 16, 2 / 16, 2 / 16]]))
    # 正样本变短，balanced 的总权重不变
    short = lengths_mask([1, 2, 2, 2], T=10)
    torch.testing.assert_close(per_answer(weights(balanced_mean, short, adv), short), total)


def test_balanced_mean_handles_a_group_with_only_one_sign():
    mask = lengths_mask([3, 5])
    w = weights(balanced_mean, mask, torch.tensor([[1.0, 2.0]]))
    assert torch.isfinite(w).all()
    torch.testing.assert_close(w, weights(prompt_mean, mask))
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_loss_aggregation.py` 收集失败，`ModuleNotFoundError: No module named 'loss_aggregation'`。

- [ ] **Step 3: 实现**

`solutions/alignment-rl/loss_aggregation.py`（新建）：

```python
"""loss 的几种聚合方式（PyTorch）：每个 token 的 loss 怎么汇总成一个数。每个 token 拿到的权重，就是汇总结果对它的导数。"""

import torch


# @region:main
def sample_mean(per_token, mask):
    # per_token / mask: (Q, G, T)：Q 道题、每题 G 个回答、每个回答最多 T 个 token；per_token 已经乘上了优势
    # @step:1 GRPO：先在每条回答内按长度平均，再对所有回答平均；token 的权重是 1/(Q·G·|o_i|)
    return ((per_token * mask).sum(-1) / mask.sum(-1)).mean()  # @hl:seq


def prompt_mean(per_token, mask):
    # @step:2 DAPO 的公式：同一道题的所有 token 一起平均，再对题平均；权重是 1/(Q·Σ_j |o_j|)
    return ((per_token * mask).sum((1, 2)) / mask.sum((1, 2))).mean()  # @hl:token


def batch_token_mean(per_token, mask):
    # 💡 很多实现直接对整个 batch 的 token 平均：只有一道题时和 prompt_mean 一样，题多了，回答总长度越长的题权重越大
    return (per_token * mask).sum() / mask.sum()


def constant_norm(per_token, mask, max_len):
    # @step:3 Dr. GRPO：回答内求和，除以常数 L_max，再对所有回答平均；权重是 1/(Q·G·L_max)，和长度无关
    # ⚠️ 除以哪个常数都行，只相当于换了学习率；不能除以 batch 里实际的最大长度，那样又和长度有关了
    return ((per_token * mask).sum(-1) / max_len).mean()  # @hl:const


def balanced_mean(per_token, mask, adv):
    # adv: (Q, G)，每条回答的优势
    # @step:4 Balanced Aggregation：正、负样本各自在 token 上平均，再按它们在组里的个数占比 k/G、(G − k)/G 加权
    G = adv.shape[1]
    total = 0
    for side in (adv > 0, adv < 0):
        m = mask * side.unsqueeze(-1)
        # ⚠️ 一组里没有正样本（或没有负样本）时这一侧没有 token，分母要防 0；它的占比也是 0，这一项不起作用
        mean = (per_token * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)
        total = total + side.sum(1) / G * mean
    return total.mean()
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`200 passed`（新的 7 个）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次，都在 `solutions/alignment-rl/loss_aggregation.py`），跑 `npm run test:py`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. 按回答平均时除以 padding 后的长度：把 `return ((per_token * mask).sum(-1) / mask.sum(-1)).mean()  # @hl:seq` 改成 `return ((per_token * mask).sum(-1) / mask.shape[-1]).mean()  # @hl:seq`。Expected：`2 failed, 198 passed`（`test_the_page_example`、`test_grpo_loss_uses_the_sample_mean_and_dapo_loss_the_prompt_mean`）。
2. 按题平均写成了整个 batch 一起平均：把 `return ((per_token * mask).sum((1, 2)) / mask.sum((1, 2))).mean()  # @hl:token` 改成 `return (per_token * mask).sum() / mask.sum()  # @hl:token`。Expected：`1 failed, 199 passed`（`test_prompt_mean_and_batch_token_mean_differ_once_prompts_have_different_total_lengths`）。
3. Balanced Aggregation 的分母没有防 0：把 `/ m.sum((1, 2)).clamp(min=1)` 改成 `/ m.sum((1, 2))`。Expected：`1 failed, 199 passed`（`test_balanced_mean_handles_a_group_with_only_one_sign`）。
4. 正、负两侧各占一半，不按个数：把 `total = total + side.sum(1) / G * mean` 改成 `total = total + 0.5 * mean`。Expected：`2 failed, 198 passed`（`test_balanced_mean_gives_positives_and_negatives_their_share_of_the_group`、`test_balanced_mean_handles_a_group_with_only_one_sign`）。

恢复后再跑一次，`200 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/loss-aggregation.spec.ts`（新建）：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'alignment-rl/loss-aggregation/';
const CODE = 'figure.ac';

test('the weights explorer: GRPO splits evenly, DAPO and Dr. GRPO by length', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const all = async (m: string) => [await v(`${m}-tok-pos`).textContent(), await v(`${m}-tok-neg`).textContent(), await v(`${m}-sum-pos`).textContent(), await v(`${m}-sum-neg`).textContent()];
  // 初始：正确 400、错误 1600（本页的计算题）
  await expect(fig.locator('.agx')).toHaveAttribute('data-lens', '400,1600');
  await expect(fig.locator('.agx__bar')).toHaveCount(6);
  await expect(v('seq-tok-pos')).toHaveText('1.25');
  expect(await all('seq')).toEqual(['1.25', '0.31', '0.50', '0.50']);
  expect(await all('token')).toEqual(['0.50', '0.50', '0.20', '0.80']);
  expect(await all('const')).toEqual(['0.25', '0.25', '0.10', '0.40']);

  const neg = fig.getByRole('slider', { name: '错误回答的长度' });
  await neg.focus();
  await neg.press('End'); // 错误回答写满 2000
  await expect(neg).toHaveAttribute('aria-valuetext', '2000');
  await expect(v('token-tok-pos')).toHaveText('0.42');
  expect(await all('seq')).toEqual(['1.25', '0.25', '0.50', '0.50']);
  expect(await all('token')).toEqual(['0.42', '0.42', '0.17', '0.83']);
  expect(await all('const')).toEqual(['0.25', '0.25', '0.10', '0.50']);

  const pos = fig.getByRole('slider', { name: '正确回答的长度' });
  await pos.focus();
  await pos.press('End'); // 两条都是 2000：三行一样
  await expect(fig.locator('.agx')).toHaveAttribute('data-lens', '2000,2000');
  for (const m of ['seq', 'token', 'const']) expect(await all(m), m).toEqual(['0.25', '0.25', '0.50', '0.50']);
  await pos.press('Home'); // 正确 200：GRPO 的矩形最高
  await expect(pos).toHaveAttribute('aria-valuetext', '200');
  await expect(v('seq-tok-pos')).toHaveText('2.50');
  await expect(fig.locator('[data-agx="seq"] .agx__bar--pos')).toHaveAttribute('height', '44');
  expect(await all('token')).toEqual(['0.45', '0.45', '0.09', '0.91']);
  expect(errors).toEqual([]);
});

test('the three return lines of the code light up their row of bars and their readout', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const k of ['seq', 'token', 'const']) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`g[data-agx="${k}"][data-hl-on]`), k).toHaveCount(1);
    await expect(fig.locator(`.agx__row[data-agx="${k}"][data-hl-on]`), k).toHaveCount(1);
    // 一行矩形（一个 <g>）+ 读数的一行 + 代码行
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(3);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/loss_aggregation.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def sample_mean(per_token, mask):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the GRPO variants page points here from its comparison question', async ({ page }) => {
  await page.goto('alignment-rl/grpo-variants/');
  await expect(page.locator('#interview .qi[data-qid="grpo-compare"]')).toContainText('「token 级与序列级 loss 聚合」那一页');
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/loss-aggregation.spec.ts`
Expected：`32 page(s) built`；页面还不存在，`10 failed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 写页面**

`src/content/topics/alignment-rl/loss-aggregation.mdx`（新建）：

````mdx
---
title: token 级与序列级 loss 聚合
module: alignment-rl
order: 10
summary: 每个 token 的 loss 怎么汇总成一个数，决定了长回答和短回答、正确和错误的回答在一次更新里各占多少分量。GRPO 先在回答内平均，错误的长回答每个 token 受罚更少；DAPO 把所有 token 一起平均，正、负样本的总权重又和它们的长度绑在一起；Dr. GRPO 除以常数；Balanced Aggregation 把正、负样本分开平均
keyPoints:
  - 长度为 $|o_i|$ 的回答里每个 token 的权重：GRPO（2402.03300）是 $\frac{1}{G|o_i|}$，DAPO（2503.14476）是 $\frac{1}{\sum_j|o_j|}$，Dr. GRPO（2503.20783）是 $\frac{1}{G \cdot L_\text{max}}$
  - 按回答平均时，答错的长回答每个 token 受罚更少，错误的回答越写越长（Dr. GRPO 的论点）；DAPO 报告按回答平均时熵和回答长度不健康地增长
  - 按 token 平均时一条回答的总权重和它的长度成正比，正、负样本各占多少取决于它们有多长；Balanced Aggregation（2605.04077）在正、负样本内部分别做 token 平均，再按个数占比加权
  - GSPO（2507.18071）说的「序列级」是概率比的粒度，不是聚合方式：它的梯度里每个 token 的权重仍然带 $1/|y_i|$
  - ScaleRL（2510.13786）比较按回答、按题、按 token 三种平均，按题平均的渐近性能最高，最终的 recipe 用了它；它的摘要把 loss 聚合归进主要影响计算效率的一类
stats:
  - { value: "1.25 / 0.31", label: "GRPO 下，长 400 的正确回答和长 1600 的错误回答每个 token 的权重（×10⁻³）" }
  - { value: "0.2 / 0.8", label: "同样两条回答，DAPO 的 token 级平均给它们的总权重" }
  - { value: "1/(G·L_max)", label: "Dr. GRPO 每个 token 的权重，和回答长度无关" }
questions:
  - id: agg-weights-calc
    type: 计算
    q: 一道题采样 2 个回答：正确的长 400 个 token、优势 +1，错误的长 1600 个 token、优势 −1。分别按 GRPO（回答内平均）、DAPO（所有 token 一起平均）和 Dr. GRPO（除以 $G \cdot L_\text{max}$，$L_\text{max} = 2000$）算每个 token 的权重和每条回答的总权重。错误回答写满 2000 个 token 时呢？
    a: |
      **GRPO。** 权重是 $\frac{1}{G|o_i|}$：正确回答每个 token $1/800 = 1.25 \times 10^{-3}$，错误回答 $1/3200 \approx 0.31 \times 10^{-3}$。两条回答的总权重都是 $1/G = 0.5$。错误回答每个 token 受的罚只有正确回答每个 token 得到的奖励的 1/4。

      **DAPO。** 两条回答的每个 token 都是 $\frac{1}{400 + 1600} = 0.5 \times 10^{-3}$；总权重是 0.2 和 0.8，错误回答占了 80%。

      **Dr. GRPO。** 每个 token 都是 $\frac{1}{2 \times 2000} = 0.25 \times 10^{-3}$；总权重 0.1 和 0.4。一组之内的比例和 DAPO 一样，但分母不随这组的长度变：换一组更短的回答，Dr. GRPO 每个 token 的权重不变，DAPO 的会变大。

      **错误回答写满 2000 个 token。**

      - GRPO：错误回答每个 token 降到 $0.25 \times 10^{-3}$，总权重还是 0.5。回答越长，每个 token 受罚越少，这就是错误的回答越写越长的来源。
      - DAPO：每个 token $1/2400 \approx 0.42 \times 10^{-3}$，总权重约 0.17 和 0.83。
      - Dr. GRPO：每个 token 不变，总权重 0.1 和 0.5。

      本页「手撕」一节的测试锁定了 400 和 1600 这组数。
  - id: agg-compare
    type: 对比
    q: 对照本页「图示」一节，GRPO、DAPO、Dr. GRPO 三种聚合方式怎么分配权重？拖动两条回答的长度时，各自怎么变？
    a: |
      每个矩形的宽是回答长度，高是每个 token 的权重，面积是这条回答的总权重。

      - **GRPO**：两个矩形的面积永远相等（各 $1/G$）。回答越长，矩形越扁：每个 token 的权重和长度成反比。正确回答越短，它的每个 token 得到的奖励越大；错误回答越长，它的每个 token 受罚越少。这就是 Dr. GRPO 说的长度偏差：偏向短的正确回答和长的错误回答。
      - **DAPO**：两个矩形一样高（$1/\sum_j|o_j|$），面积和长度成正比。拖长任何一条，两个矩形一起变矮，长的那条占的面积更大。
      - **Dr. GRPO**：高度固定在 $1/(G \cdot L_\text{max})$，怎么拖都不变；面积和长度成正比，两条加起来不超过 1。
      - 两条都拖到 2000 时，三行完全一样：回答一样长时，三种方式没有区别。

      DAPO 和 Dr. GRPO 在一组之内都按长度分配，区别在组与组之间：DAPO 的分母随这组的总长度变，Dr. GRPO 的不变。图里只有一道题，看不出这一点，见本页「推导」一节。
  - id: agg-tension
    type: 概念
    q: 按回答平均和按 token 平均各有什么偏差？有没有两头兼顾的做法？
    a: |
      **按回答平均（GRPO）。** 每条回答的总权重相同，每个 token 的权重 $\frac{1}{G|o_i|}$ 和长度成反比：

      - 答错时回答越长，每个 token 受罚越少，模型可以靠写长来稀释惩罚，错误的回答越写越长（Dr. GRPO，2503.20783）；答对时偏向更短的回答。
      - DAPO（2503.14476）认为长回答里的 token 权重太小：高质量的长推理学得不够，乱码、重复的长回答也罚得不够；它观察到熵和回答长度不健康地增长。

      **按 token 平均（DAPO）。** 每个 token 权重相同，一条回答的总权重和它的长度成正比。Balanced Aggregation（2605.04077）把这叫作符号和长度的耦合：一组里正、负样本的总权重取决于它们各自有多长，而不只是有多少个。反过来，按回答平均等于隐式地降低了长回答的权重。

      **两头兼顾。**

      - Dr. GRPO 除以常数：每个 token 权重相同，而且不随这组的长度变；但一组之内，总权重仍和长度成正比。
      - Balanced Aggregation 在正、负样本内部分别做 token 平均，再按个数占比加权：

      $$J_\text{BA} = \frac{k}{G}\,\mathcal L_+ + \frac{G-k}{G}\,\mathcal L_-$$

      $k$ 是组里正样本的个数，$\mathcal L_+$、$\mathcal L_-$ 是正、负样本所有 token 的平均 loss。同一侧内部是 token 级的，长回答不被稀释；两侧之间按个数分，不受长度左右。论文在 DAPO 的框架里用 `Qwen2.5-Math-7B` 和 `Qwen3-1.7B` 实验，6 个 benchmark 里 5 个最好或并列最好；它也发现，哪种聚合方式更好取决于回答长度的差异有多大、正负样本的长度差有多大。

      回答时讲清：选聚合方式就是在决定长回答、正负样本各占多大分量。ScaleRL（2510.13786）的消融把 loss 聚合归进主要影响效率的一类，换一种聚合方式，不要指望上限大幅提高。
  - id: agg-impl
    type: 手撕
    q: 给定 $(Q, G, T)$ 的逐 token loss 和 mask，实现按回答平均、按题平均、整个 batch 按 token 平均、除以常数和 Balanced Aggregation。怎么测每个 token 实际拿到的权重？
    a: |
      完整代码和测试见本页「手撕」一节。前四种的核心：

      ```python
      sample = ((per_token * mask).sum(-1) / mask.sum(-1)).mean()
      prompt = ((per_token * mask).sum((1, 2)) / mask.sum((1, 2))).mean()
      batch = (per_token * mask).sum() / mask.sum()
      const = ((per_token * mask).sum(-1) / max_len).mean()
      ```

      **测权重。** 每个 token 的权重就是汇总结果对它的 loss 的导数。把逐 token 的 loss 设成一个 `requires_grad` 的零张量，汇总以后 `backward()`，`.grad` 就是权重；乘上 mask、按回答求和，得到每条回答的总权重。

      容易写错的地方：

      1. **分母只数有效 token**：用 `mask` 求和，不是张量的长度 `T`；padding 位置的 loss 也不能进分子。
      2. **按题平均和整个 batch 按 token 平均只在一道题时相同**；题多了，后者让回答总长度更长的题权重更大。
      3. **Dr. GRPO 的常数要固定**（比如最大生成长度），不能用这个 batch 里实际的最大长度。
      4. **Balanced Aggregation 里一组可能只有一种符号**：那一侧没有 token，分母要防 0。
      5. **梯度累积**：每个 micro-batch 各自平均再相加，和整个 batch 一起平均不一样；要做 token 级平均，得先数出整个 batch 的有效 token 数再除。
related: [grpo-variants]
papers:
  - { title: "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models", arxiv: "2402.03300", year: 2024 }
  - { title: "DAPO: An Open-Source LLM Reinforcement Learning System at Scale", arxiv: "2503.14476", year: 2025 }
  - { title: "Understanding R1-Zero-Like Training: A Critical Perspective", arxiv: "2503.20783", year: 2025 }
  - { title: "Group Sequence Policy Optimization", arxiv: "2507.18071", year: 2025 }
  - { title: "The Art of Scaling Reinforcement Learning Compute for LLMs", arxiv: "2510.13786", year: 2025 }
  - { title: "Balanced Aggregation: Understanding and Fixing Aggregation Bias in GRPO", arxiv: "2605.04077", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import AggWeightsExplorer from '@/components/viz/AggWeightsExplorer';

## 直觉

GRPO 这一族方法的 loss，是很多 token 的 loss 汇总成的一个数。汇总的方式决定了每个 token 在梯度里占多大分量：

- **按回答平均**（GRPO）：先在每条回答内平均，再对回答平均。每条回答分量相同，长回答里的每个 token 分得少。
- **按 token 平均**（DAPO）：所有 token 一起平均。每个 token 分量相同，长回答整体分得多。
- **除以常数**（Dr. GRPO）：回答内求和，再除以一个固定的长度。每个 token 分量相同，而且不随这一组的长度变。

<mark>同一组回答、同样的优势，换一种聚合方式，梯度就会把长回答和短回答、正确和错误的回答放在不同的分量上。</mark>

还有一种「序列级」容易混淆：GSPO 的序列级说的是概率比，不是聚合方式，见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页。

## 图示

<AggWeightsExplorer client:visible />

三行是三种聚合方式，每行左边的矩形是正确回答，右边是错误回答：宽是回答长度，高是每个 token 的权重，面积是这条回答的总权重。初始状态是本页「面试追问」里那道计算题：正确回答 400 个 token，错误回答 1600 个。拖动两个滑块：

- GRPO 一行的两个矩形面积始终相等，回答越长矩形越扁；
- DAPO 一行的两个矩形始终一样高，长的那条面积更大；
- Dr. GRPO 一行的高度怎么拖都不变；
- 两条都拖到 2000 时，三行完全一样。

## 推导

**写成权重。** 记一组 $G$ 条回答里第 $i$ 条第 $t$ 个 token 的 loss 为 $\ell_{i,t}$（已经乘上了优势）：

$$
\mathcal L_\text{GRPO} = \frac1G\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\ell_{i,t},\qquad \mathcal L_\text{DAPO} = \frac{1}{\sum_j|o_j|}\sum_{i=1}^G\sum_{t=1}^{|o_i|}\ell_{i,t},\qquad \mathcal L_\text{Dr. GRPO} = \frac{1}{G\,L_\text{max}}\sum_{i=1}^G\sum_{t=1}^{|o_i|}\ell_{i,t}
$$

$\ell_{i,t}$ 前面的系数就是它的权重。一条回答的总权重：GRPO 是 $1/G$，和长度无关；DAPO 是 $|o_i|/\sum_j|o_j|$；Dr. GRPO 是 $|o_i|/(G\,L_\text{max})$。

**一个 batch 有很多道题。** ScaleRL（2510.13786）把常见的做法分成三种：按回答平均（每条回答分量相同，如 GRPO）、按题平均（每道题分量相同，如 DAPO）、按 token 平均（batch 里所有 token 直接平均）。按题平均和按 token 平均只在一道题时相同；题多了，按 token 平均让回答总长度更长的题分量更大。Dr. GRPO 认为，即使对整个 batch 的 token 平均（它列出了 trl、verl 的实现），分母仍然随回答长度变化，也算一种长度偏差；只有除以常数，权重才完全和长度无关。

**和 GSPO 的区别。** GSPO 的梯度是 $\frac1G\sum_i s_i\hat A_i\cdot\frac{1}{|y_i|}\sum_t\nabla_\theta\log\pi_\theta(y_{i,t})$：每个 token 的权重 $\frac{s_i\hat A_i}{G|y_i|}$ 仍然和回答长度成反比，聚合方式和 GRPO 一样是按回答平均，改的只是概率比。

**有多重要。** ScaleRL 的消融里按题平均的渐近性能最高，最终的 recipe 用了它；但它的摘要把 loss 聚合和归一化、课程、off-policy 算法一起归为主要影响计算效率、不明显改变渐近性能的设计。

<Callout type="warn">
梯度累积会悄悄改掉聚合方式：每个 micro-batch 各自按 token 平均再相加，等于给每个 micro-batch 相同的分量，不管它有多少 token。要做真正的 token 级平均，得先数出整个 batch 的有效 token 数，每个 micro-batch 除以这个总数。
</Callout>

## 手撕

下面实现五种聚合方式：按回答平均、按题平均、整个 batch 按 token 平均、除以常数和 Balanced Aggregation。测试用自动求导读出每个 token 的权重，检查：本页计算题里的数；padding 的权重是 0；`grpo_loss` 用的是按回答平均，`dapo_loss` 用的是按题平均；各题总长度不同时，按题平均和按 token 平均不一样；除以常数时每个 token 权重相同；Balanced Aggregation 给正、负样本的总权重只看个数，不看长度，组里只有一种符号时也不出 NaN。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="alignment-rl/loss_aggregation.py" region="main" />
````

- [ ] **Step 8: grpo-variants 的指向和反向链接**

`src/content/topics/alignment-rl/grpo-variants.mdx`，`grpo-compare` 的最后一段（Task 2 写的）：

原文：

```mdx
      没有一种变体改基线：组内比较是这一族方法共同的出发点，分歧在于怎么给组里的回答和 token 分配权重。
```

改成：

```mdx
      没有一种变体改基线：组内比较是这一族方法共同的出发点，分歧在于怎么给组里的回答和 token 分配权重。三种长度聚合下每个 token 分到多少权重，见「token 级与序列级 loss 聚合」那一页。
```

同一个文件：

原文：

```mdx
related: [ppo-dpo-grpo, rlvr]
```

改成：

```mdx
related: [ppo-dpo-grpo, rlvr, loss-aggregation]
```

- [ ] **Step 9: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/loss-aggregation.spec.ts tests/e2e/grpo-variants.spec.ts`
Expected：`33 page(s) built`；`24 passed`（这两个 spec 都没有跳过的测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: README**

`README.md`，联动 key 清单（Task 2 加的 grpo-variants 那一段的最后）：

原文：

```markdown
`clip` 是 DAPO、GSPO、CISPO 的三行 clip）；
```

改成：

```markdown
`clip` 是 DAPO、GSPO、CISPO 的三行 clip）；loss-aggregation 的 `seq`、`token`、`const`（可调图里的一行矩形、读数的一行和 `loss_aggregation.py` 里 `sample_mean`、`prompt_mean`、`constant_norm` 的 return 一行）；
```

同一个文件，「手撕代码」一节现有解法的清单（Task 2 加的 `grpo_variants.py` 那一条的最后）：

原文：

```markdown
导入 `grpo_advantages` 和 `grpo_loss` 做对照）、
```

改成：

```markdown
导入 `grpo_advantages` 和 `grpo_loss` 做对照）、`alignment-rl/loss_aggregation.py`（按回答、按题、整个 batch 按 token 平均，除以常数，Balanced Aggregation，PyTorch；测试用自动求导读出每个 token 的权重，并和 `grpo_loss`、`dapo_loss` 对照）、
```

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  396 passed (396)`（本任务不加单元测试）；pytest `200 passed`；`33 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`411 passed`、`11 skipped`（本页的 spec 10 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 47、对比 22、计算 24、开放 18、手撕 18，共 129 题。

- [ ] **Step 12: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/loss-aggregation/`：
- 1280 宽：三行矩形，每行左边是名字（GRPO、DAPO、Dr. GRPO），名字不压住矩形；每行两个矩形，正确回答（主色）在左、错误回答（警示色）在右。初始 400 / 1600：GRPO 左边的矩形窄而高、右边的宽而矮，面积一样；DAPO 两个矩形一样高、右边宽四倍；Dr. GRPO 两个也一样高，比 DAPO 矮一半。下面的读数表四列对齐：GRPO 1.25 / 0.31、0.50 / 0.50，DAPO 0.50 / 0.50、0.20 / 0.80，Dr. GRPO 0.25 / 0.25、0.10 / 0.40。
- 把「错误回答的长度」拖到 2000：GRPO 右边的矩形变得更宽更矮（0.25），DAPO 两个都变矮（0.42）；Dr. GRPO 的高度不变。两个都拖到 2000：三行完全一样。
- 鼠标移到「手撕」里带琥珀色竖线的三行：`sample_mean` 的 return 一行让 GRPO 那一行矩形和读数的 GRPO 一行高亮，`prompt_mean` 对应 DAPO，`constant_norm` 对应 Dr. GRPO。
- 推导一节的公式正常渲染，`Callout` 是警示样式。
- 390 宽：图缩到屏幕宽度内，两个滑块都能拖；读数表不横向溢出；「手撕」的代码块在自己的框里横向滚动。
- 暗色主题：两种颜色的矩形、读数行的高亮底色都看得清。
- 页面底部「相关知识点」有 grpo-variants，那一页底部链回本页，`grpo-compare` 的最后一段指向本页。coding 模块页（`/coding/`）里列出了本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 提交**

```bash
git add solutions/alignment-rl/loss_aggregation.py solutions/alignment-rl/test_loss_aggregation.py tests/e2e/loss-aggregation.spec.ts src/content/topics/alignment-rl/loss-aggregation.mdx src/content/topics/alignment-rl/grpo-variants.mdx README.md
git commit -m "feat: loss-aggregation topic with five aggregation solutions, weight tests and E2E; link it from grpo-variants"
```


---

### Task 5: entropy-collapse 的图（`ClipHigherExplorer`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/clip-higher.ts`、`src/components/viz/ClipHigherExplorer.tsx`、`tests/unit/clip-higher.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Explorable`（同 Task 3）；图元 `Board`。
- Produces：
  - `src/lib/clip-higher.ts`：`CH_SYM = 0.2`；`clipBounds(p, epsLow, epsHigh)` 返回 `{ up, free, down, sym }`（`up` 是 $(1+\varepsilon_\text{high})p$，不截到 1；`free` 是 `up >= 1`）；`chFmt(v)`（4 位小数）；几何 `CH`、`chX(p)`、`chY(p)`、`upperPath(eps)`、`lowerPath(eps)`、`wedgePoints(epsLow, epsHigh)`。
  - 组件：默认导出 `ClipHigherExplorer`（三个滑块，名字是「p_old」「ε_low」「ε_high」）；命名导出 `ClipWedge({ p, epsLow, epsHigh })`，外层 `div.chx[data-p]`。
  - 类名和 key：阴影 `polygon.chx__wedge`；上界 `g.chx__bound--high[data-hl="high"]`、下界 `g.chx__bound--low[data-hl="low"]`，各有一条 `path.chx__line` 和一个 `circle.chx__dot`；对称上界 `path.chx__sym`；当前的 $p_\text{old}$ 是 `line.chx__now`。读数 `p.chx__row[data-chx="high"][data-hl="high"]`（`b[data-v="up"]`、`span[data-v="up-state"]`）、`p.chx__row[data-chx="low"][data-hl="low"]`（`b[data-v="down"]`）、`p.chx__row[data-chx="sym"]`（`b[data-v="sym"]`）。图下的说明是 `p.chx__note`。
  - Task 6 的页面和 E2E 用到这些类名、读数和滑块的名字。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/clip-higher.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ClipHigherExplorer, { ClipWedge } from '../../src/components/viz/ClipHigherExplorer';
import { CH, chFmt, chX, chY, clipBounds, lowerPath, upperPath, wedgePoints } from '../../src/lib/clip-higher';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('clipBounds', () => {
  it('DAPO’s example: with ε = 0.2 a token at 0.01 can only rise to 0.012, a token at 0.9 to 1.08 (no limit)', () => {
    expect(clipBounds(0.01, 0.2, 0.2).up).toBeCloseTo(0.012, 12);
    expect(clipBounds(0.9, 0.2, 0.2)).toMatchObject({ free: true });
    expect(clipBounds(0.9, 0.2, 0.2).up).toBeCloseTo(1.08, 12);
    expect(clipBounds(0.01, 0.2, 0.2).free).toBe(false);
  });
  it('ε_high = 0.28 lifts the cap for a token at 0.01 to 0.0128; the lower bound follows ε_low only', () => {
    const b = clipBounds(0.01, 0.2, 0.28);
    expect(chFmt(b.up)).toBe('0.0128');
    expect(chFmt(b.down)).toBe('0.0080');
    expect(chFmt(b.sym)).toBe('0.0120');
    expect(clipBounds(0.01, 0.3, 0.28).down).toBeCloseTo(0.007, 12);
    expect(clipBounds(0.01, 0.3, 0.28).up).toBe(b.up);
  });
  it('the room above p_old grows with p_old: a rare token gains 100 times less than a token at 0.5 does', () => {
    const gain = (p: number) => clipBounds(p, 0.2, 0.28).up - p;
    expect(gain(0.5) / gain(0.005)).toBeCloseTo(100, 9);
    // 上界从 p_old = 1/1.28 ≈ 0.78 起不小于 1
    expect(clipBounds(0.78, 0.2, 0.28).free).toBe(false);
    expect(clipBounds(0.79, 0.2, 0.28).free).toBe(true);
  });
});

describe('geometry', () => {
  it('maps [0, 1] × [0, 1] onto the plot; the upper bound bends where it reaches 1', () => {
    expect([chX(0), chX(0.5), chX(1)]).toEqual([38, 163, 288]);
    expect([chY(0), chY(0.5), chY(1)]).toEqual([262, 142, 22]);
    expect(upperPath(0.25)).toBe('M38,262 L238,22 L288,22');
    expect(lowerPath(0.2)).toBe('M38,262 L288,70');
    expect(wedgePoints(0.2, 0.25)).toBe('38,262 238,22 288,22 288,70');
    expect(CH.Y0 + 24).toBeLessThanOrEqual(CH.H);
  });
});

describe('ClipWedge', () => {
  it('p_old = 0.01: the two bounds, their dots on the p_old line and the readouts', () => {
    const html = renderToStaticMarkup(<ClipWedge p={0.01} epsLow={0.2} epsHigh={0.28} />);
    expect(html).toContain('data-p="0.01"');
    expect(html).toContain('<g class="chx__bound chx__bound--high" data-hl="high">');
    expect(html).toContain('<g class="chx__bound chx__bound--low" data-hl="low">');
    expect(html).toContain(`<circle class="chx__dot" cx="${chX(0.01)}" cy="${chY(0.0128)}" r="3.5"></circle>`);
    expect(html).toContain(`<circle class="chx__dot" cx="${chX(0.01)}" cy="${chY(0.008)}" r="3.5"></circle>`);
    expect([read(html, 'up'), read(html, 'down'), read(html, 'sym')]).toEqual(['0.0128', '0.0080', '0.0120']);
    expect(html).toContain('只比 p_old 高 <b>0.0028</b>');
    expect(count(html, /class="chx__row" data-chx="(high|low)" data-hl=/g)).toBe(2);
  });
  it('p_old = 0.9: the upper bound is above 1, so the dot sits on p_new = 1 and the readout says there is no limit', () => {
    const html = renderToStaticMarkup(<ClipWedge p={0.9} epsLow={0.2} epsHigh={0.28} />);
    expect(read(html, 'up')).toBe('1.1520');
    expect(html).toContain('<span data-v="up-state">，不小于 1，等于不限</span>');
    expect(html).toContain(`cy="${chY(1)}" r="3.5"`);
  });
});

describe('ClipHigherExplorer', () => {
  it('starts at p_old = 0.01, ε_low = 0.20, ε_high = 0.28 with three sliders', () => {
    const html = renderToStaticMarkup(<ClipHigherExplorer />);
    expect(html).toContain('data-p="0.01"');
    expect(count(html, /type="range"/g)).toBe(3);
    for (const v of ['0.01', '0.20', '0.28']) expect(html).toContain(`aria-valuetext="${v}"`);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/clip-higher.test.tsx`
Expected：失败，`Failed to resolve import`（组件和数据文件还不存在）。

- [ ] **Step 3: 实现数据和几何**

`src/lib/clip-higher.ts`（新建）：

```ts
/**
 * entropy-collapse「图示」的数据和几何：PPO 式 clip 给一个 token 的新概率留了多少空间。
 * clip 的是概率比 ρ = p_new / p_old：A > 0 时 ρ 超过 1 + ε_high、A < 0 时 ρ 低于 1 − ε_low，这个 token 就不再有梯度。
 * 换成概率：上界 (1 + ε_high)·p_old（超过 1 等于不限），下界 (1 − ε_low)·p_old。
 */

/** 对照用的对称 clip（PPO 和 GRPO 的默认值） */
export const CH_SYM = 0.2;

export interface ClipBounds {
  /** A > 0 时 p_new 的上界 (1 + ε_high)·p_old，没有截到 1 */
  up: number;
  /** 上界不小于 1：这个 token 实际上不受 clip 限制 */
  free: boolean;
  /** A < 0 时 p_new 的下界 (1 − ε_low)·p_old */
  down: number;
  /** 对称 ε = 0.2 时的上界 */
  sym: number;
}

export function clipBounds(p: number, epsLow: number, epsHigh: number): ClipBounds {
  const up = (1 + epsHigh) * p;
  return { up, free: up >= 1, down: (1 - epsLow) * p, sym: (1 + CH_SYM) * p };
}

/** 读数：4 位小数 */
export const chFmt = (v: number): string => v.toFixed(4);

/** 几何：横轴 p_old、纵轴 p_new，都是 0 到 1 */
export const CH = { W: 300, H: 290, X0: 38, X1: 288, Y0: 262, Y1: 22 } as const;
const r2 = (v: number) => Math.round(v * 100) / 100;
export const chX = (p: number): number => r2(CH.X0 + p * (CH.X1 - CH.X0));
export const chY = (p: number): number => r2(CH.Y0 - p * (CH.Y0 - CH.Y1));
const pt = (x: number, y: number) => `${chX(x)},${chY(y)}`;

/** A > 0 的上界：从原点沿 (1 + ε)·p 升到 1，再沿 p_new = 1 走到右边 */
export const upperPath = (eps: number): string => `M${pt(0, 0)} L${pt(1 / (1 + eps), 1)} L${pt(1, 1)}`;
/** A < 0 的下界：(1 − ε)·p */
export const lowerPath = (eps: number): string => `M${pt(0, 0)} L${pt(1, 1 - eps)}`;
/** 两条边界之间：这一步更新里 p_new 还有梯度的范围 */
export const wedgePoints = (epsLow: number, epsHigh: number): string => [pt(0, 0), pt(1 / (1 + epsHigh), 1), pt(1, 1), pt(1, 1 - epsLow)].join(' ');
```

- [ ] **Step 4: 实现组件**

`src/components/viz/ClipHigherExplorer.tsx`（新建）：

```tsx
import { CH, CH_SYM, chFmt, chX, chY, clipBounds, lowerPath, upperPath, wedgePoints } from '../../lib/clip-higher';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const TICKS = [0, 0.5, 1];

interface Props {
  p: number;
  epsLow: number;
  epsHigh: number;
}

/**
 * 横轴 p_old，纵轴 p_new。阴影是 clip 之内的范围：上边是 A > 0 的上界 min(1, (1 + ε_high)·p_old)，
 * 下边是 A < 0 的下界 (1 − ε_low)·p_old；虚线是对称 ε = 0.2 的上界，点线是 p_new = p_old。竖线标出当前的 p_old。
 * 联动 key：high、low（边界线和它上面的点、读数的一行 ↔ entropy_collapse.py 里 clip_bounds 对应的一行）。
 */
export function ClipWedge({ p, epsLow, epsHigh }: Props) {
  const b = clipBounds(p, epsLow, epsHigh);
  const x = chX(p);
  return (
    <div className="chx" data-p={p.toFixed(2)}>
      <Board width={CH.W} height={CH.H} label={`p_old = ${p.toFixed(2)}，ε_low = ${epsLow.toFixed(2)}，ε_high = ${epsHigh.toFixed(2)}：A > 0 时 p_new 的上界 ${chFmt(b.up)}，A < 0 时的下界 ${chFmt(b.down)}`}>
        <polygon className="chx__wedge" points={wedgePoints(epsLow, epsHigh)} />
        <line className="chx__axis" x1={CH.X0} y1={CH.Y0} x2={CH.X1} y2={CH.Y0} />
        <line className="chx__axis" x1={CH.X0} y1={CH.Y0} x2={CH.X0} y2={CH.Y1} />
        <line className="chx__diag" x1={chX(0)} y1={chY(0)} x2={chX(1)} y2={chY(1)} />
        <path className="chx__sym" d={upperPath(CH_SYM)} />
        <line className="chx__now" x1={x} y1={CH.Y0} x2={x} y2={CH.Y1} />
        <g className="chx__bound chx__bound--high" data-hl="high">
          <path className="chx__line" d={upperPath(epsHigh)} />
          <circle className="chx__dot" cx={x} cy={chY(Math.min(1, b.up))} r={3.5} />
        </g>
        <g className="chx__bound chx__bound--low" data-hl="low">
          <path className="chx__line" d={lowerPath(epsLow)} />
          <circle className="chx__dot" cx={x} cy={chY(b.down)} r={3.5} />
        </g>
        {TICKS.map((t) => (
          <g key={t}>
            <text className="chx__tick" x={chX(t)} y={CH.Y0 + 12} textAnchor="middle">
              {t}
            </text>
            <text className="chx__tick" x={CH.X0 - 5} y={chY(t) + 3} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        <text className="chx__tick" x={CH.X1} y={CH.Y0 + 24} textAnchor="end">
          p_old
        </text>
        <text className="chx__tick" x={CH.X0} y={CH.Y1 - 10} textAnchor="middle">
          p_new
        </text>
      </Board>
      <div className="chx__read mono">
        <p className="chx__row" data-chx="high" data-hl="high">
          {'A > 0：上界 (1 + ε_high)·p_old = '}<b data-v="up">{chFmt(b.up)}</b>
          {b.free ? (
            <span data-v="up-state">{'，不小于 1，等于不限'}</span>
          ) : (
            <span data-v="up-state">
              {'，只比 p_old 高 '}<b>{chFmt(b.up - p)}</b>
            </span>
          )}
        </p>
        <p className="chx__row" data-chx="low" data-hl="low">
          {'A < 0：下界 (1 − ε_low)·p_old = '}<b data-v="down">{chFmt(b.down)}</b>
        </p>
        <p data-chx="sym">
          {`对照：对称 ε = ${CH_SYM} 的上界是 `}<b data-v="sym">{chFmt(b.sym)}</b>
        </p>
      </div>
    </div>
  );
}

/** 拖动 p_old、ε_low、ε_high，看 clip 给一个 token 的新概率留了多少空间（entropy-collapse 页「图示」） */
export default function ClipHigherExplorer() {
  const fmt = (v: number) => (v / 100).toFixed(2);
  return (
    <Explorable
      label="clip-higher：拖动 p_old、ε_low 和 ε_high，看 A > 0 时 p_new 最多升到多少、A < 0 时最多降到多少"
      params={[
        { key: 'p', label: 'p_old', min: 1, max: 99, initial: 1, format: fmt },
        { key: 'lo', label: 'ε_low', min: 10, max: 40, initial: 20, format: fmt },
        { key: 'hi', label: 'ε_high', min: 10, max: 40, initial: 28, format: fmt },
      ]}
    >
      {({ p, lo, hi }) => (
        <>
          <ClipWedge p={p / 100} epsLow={lo / 100} epsHigh={hi / 100} />
          <p className="chx__note">
            clip 的是概率比 ρ = p_new / p_old：A &gt; 0 时 ρ 超过 1 + ε_high、A &lt; 0 时 ρ 低于 1 − ε_low，这个 token 就不再有梯度。阴影是还有梯度的范围；虚线是对称 ε = 0.2 的上界，点线是 p_new = p_old。只看这一个 token 的 clip，不考虑其他 token 的概率怎么变。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/clip-higher.test.tsx`
Expected：`Tests  7 passed (7)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- ClipHigherExplorer（entropy-collapse 的「图示」：clip 给新概率留了多少空间） ---------- */
.chx .viz-svg { max-width: 360px; margin-inline: auto; }
.chx__wedge { fill: var(--accent); fill-opacity: 0.12; stroke: none; }
.chx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.chx__diag { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 1 3; }
.chx__sym { fill: none; stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 4 3; }
.chx__now { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 2 2; }
.chx__line { fill: none; stroke-width: 2; }
.chx__bound--high .chx__line { stroke: var(--accent); }
.chx__bound--low .chx__line { stroke: var(--warn-text); }
.chx__dot { stroke: var(--surface); stroke-width: 1.2; }
.chx__bound--high .chx__dot { fill: var(--accent); }
.chx__bound--low .chx__dot { fill: var(--warn-text); }
.viz-svg .chx__tick { font-size: 9px; fill: var(--text-2); }
.chx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.chx__read p { margin: 0; border-radius: 4px; }
.chx__read b { color: var(--accent); }
.chx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.chx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/clip-higher.test.tsx`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. 上界用了 ε_low：在 `src/lib/clip-higher.ts` 里把 `const up = (1 + epsHigh) * p;` 改成 `const up = (1 + epsLow) * p;`。Expected：`Tests  4 failed | 3 passed (7)`（「ε_high = 0.28 lifts the cap for a token at 0.01 to 0.0128; …」、「the room above p_old grows with p_old: …」、「p_old = 0.01: the two bounds, their dots on the p_old line and the readouts」、「p_old = 0.9: the upper bound is above 1, …」）。
2. 上界超过 1 时点跑出图：在 `src/components/viz/ClipHigherExplorer.tsx` 里把 `cy={chY(Math.min(1, b.up))}` 改成 `cy={chY(b.up)}`。Expected：`Tests  1 failed | 6 passed (7)`（「p_old = 0.9: the upper bound is above 1, so the dot sits on p_new = 1 and the readout says there is no limit」）。

恢复后再跑一次，`Tests  7 passed (7)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 Task 3 加的 `AggWeightsExplorer` 之后加一条：

原文：

```markdown
`agx__` 一节。
```

改成：

```markdown
`agx__` 一节。
  - `ClipHigherExplorer`（entropy-collapse）：Explorable，拖动 p_old、ε_low 和 ε_high；画图的是 `ClipWedge`（`p`、`epsLow`、`epsHigh`），横轴 p_old、纵轴 p_new，阴影是 clip 之内还有梯度的范围（上边是 A > 0 的上界 min(1, (1 + ε_high)·p_old)，下边是 A < 0 的下界），虚线是对称 ε = 0.2 的上界，下面的读数是当前 p_old 的上下界。数据和几何在 `src/lib/clip-higher.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `chx__` 一节。
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  403 passed (403)`；pytest `200 passed`；`33 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`411 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/clip-higher.ts src/components/viz/ClipHigherExplorer.tsx tests/unit/clip-higher.test.tsx src/styles/viz.css README.md
git commit -m "feat: ClipHigherExplorer for the room symmetric clip and clip-higher leave a token"
```


---

### Task 6: entropy-collapse 知识点（clip 的上下界、token 熵、协方差和 Clip-Cov 的 PyTorch 解法 + 页面 + E2E）

**推荐模型：** standard（内容完整，照抄；有解法、pytest 和两边的 `related`）

**Files:**
- Create: `solutions/alignment-rl/entropy_collapse.py`、`solutions/alignment-rl/test_entropy_collapse.py`、`tests/e2e/entropy-collapse.spec.ts`、`src/content/topics/alignment-rl/entropy-collapse.mdx`
- Modify: `src/content/topics/alignment-rl/grpo-variants.mdx`（`grpo-dapo` 的一句指向、`related`）、`src/content/topics/alignment-rl/ppo-clip-gae.mdx`（`related`）、`README.md`

**Interfaces:**
- Consumes：Task 5 的 `ClipHigherExplorer`（`@/components/viz/ClipHigherExplorer`，页面上 `client:visible`）；`Callout`；`AnnotatedCode`（`src="alignment-rl/entropy_collapse.py" region="main"`）。
- Produces：
  - `entropy_collapse.py`：`clip_bounds(p_old, eps_low=0.2, eps_high=0.28)` 返回 `(lower, upper)`；`token_entropy(logits)`；`token_cov(logp, adv, mask)`；`clip_cov_keep(cov, mask, ratio=2e-4, low=1.0, high=5.0, generator=None)` 返回和 `cov` 同形的布尔张量（`False` 是这一步不参与梯度的 token）。行尾 `@hl:high`、`@hl:low` 各一行。
  - 页面 `/alignment-rl/entropy-collapse/`，标题「熵塌缩与 clip-higher」，章节是 直觉 / 图示 / 推导 / 手撕。
  - 5 道题：`entropy-mechanism`（概念）、`entropy-clip-calc`（计算）、`entropy-compare`（对比）、`entropy-mitigation`（开放）、`entropy-impl`（手撕）。
  - 论文 9 篇。`related: [grpo-variants, ppo-clip-gae]`。
  - grpo-variants 变成 `[ppo-dpo-grpo, rlvr, loss-aggregation, entropy-collapse]`，`grpo-dapo` 的答案指向本页；ppo-clip-gae 变成 `[ppo-dpo-grpo, rlvr, kl-estimators, entropy-collapse]`。

- [ ] **Step 1: 写失败的 pytest**

`solutions/alignment-rl/test_entropy_collapse.py`（新建）：

```python
import math

import pytest
import torch

from entropy_collapse import clip_bounds, clip_cov_keep, token_cov, token_entropy


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_the_page_example():
    # 本页「面试追问」的计算题和「图示」的初始状态：DAPO 的 ε_low = 0.2、ε_high = 0.28
    p = torch.tensor([0.01, 0.9])
    lower, upper = clip_bounds(p)
    torch.testing.assert_close(upper, torch.tensor([0.0128, 1.0]))
    torch.testing.assert_close(lower, torch.tensor([0.008, 0.72]))
    # 对称的 ε = 0.2：0.01 只能升到 0.012，0.9 的上界 1.08 截到 1
    _, sym = clip_bounds(p, eps_high=0.2)
    torch.testing.assert_close(sym, torch.tensor([0.012, 1.0]))


def test_a_rare_token_gains_a_hundred_times_less_room_than_a_token_at_one_half():
    p = torch.tensor([0.005, 0.5])
    _, upper = clip_bounds(p)
    gain = upper - p
    assert (gain[1] / gain[0]).item() == pytest.approx(100.0)


def test_entropy_of_a_uniform_and_of_a_one_hot_distribution():
    assert token_entropy(torch.zeros(7)).item() == pytest.approx(math.log(7))
    # 极大的 logit：其余 token 的概率下溢成 0，也不出 nan
    h = token_entropy(torch.tensor([1000.0, 0.0, 0.0]))
    assert torch.isfinite(h) and h.item() == pytest.approx(0.0, abs=1e-6)
    # 被屏蔽成 −inf 的 token 不贡献熵
    masked = torch.tensor([0.0, 0.0, -math.inf, -math.inf])
    assert token_entropy(masked).item() == pytest.approx(math.log(2))


def test_entropy_matches_the_definition_and_accepts_bf16_logits():
    logits = rand(3, 11, seed=1) * 3
    p = torch.softmax(logits, -1)
    torch.testing.assert_close(token_entropy(logits), -(p * p.log()).sum(-1))
    torch.testing.assert_close(token_entropy(logits.bfloat16()), token_entropy(logits.bfloat16().float()))
    assert token_entropy(logits.bfloat16()).dtype == torch.float32


def test_one_natural_gradient_step_changes_the_entropy_by_minus_eta_times_the_covariance():
    # softmax 策略，logits 沿优势走一步 z ← z + ηA：熵的变化 ≈ −η Cov_{a∼π}(log π(a), A(a))
    z, A, eta = rand(6, seed=2), rand(6, seed=3), 1e-3
    logp = torch.log_softmax(z, -1)
    pi = logp.exp()
    cov = (pi * (logp - (pi * logp).sum()) * (A - (pi * A).sum())).sum()
    dh = token_entropy(z + eta * A) - token_entropy(z)
    assert dh.item() == pytest.approx(-eta * cov.item(), rel=2e-2)


def test_token_cov_averages_to_the_covariance_over_valid_tokens():
    logp = -rand(2, 5, seed=4).abs()
    adv = torch.tensor([1.0, -0.5])
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0]])
    c = token_cov(logp, adv, mask)
    valid = mask > 0
    x, y = logp[valid], adv.unsqueeze(-1).expand_as(logp)[valid]
    torch.testing.assert_close(c[valid], (x - x.mean()) * (y - y.mean()))
    assert (c.sum() / mask.sum()).item() == pytest.approx(((x - x.mean()) * (y - y.mean())).mean().item())
    assert (c[~valid] == 0).all()
    # 概率最高、优势为正的 token，协方差项为正
    best = torch.where(valid[0], logp[0], torch.tensor(-math.inf)).argmax()
    assert c[0, best].item() > 0


def test_clip_cov_drops_exactly_k_tokens_and_only_among_the_candidates():
    cov = torch.linspace(-2, 8, 1000).view(10, 100)
    mask = torch.ones(10, 100)
    mask[:, 90:] = 0
    g = torch.Generator().manual_seed(0)
    keep = clip_cov_keep(cov, mask, ratio=0.01, generator=g)
    dropped = ~keep
    assert dropped.sum().item() == 9  # int(0.01 × 900)
    assert ((cov[dropped] >= 1) & (cov[dropped] <= 5)).all()
    assert (mask[dropped] == 1).all()
    # k 不超过候选的个数；ratio = 0 时一个都不挑
    cand = (cov >= 3.0) & (cov <= 3.1) & (mask > 0)
    assert cand.sum().item() == 10
    torch.testing.assert_close(~clip_cov_keep(cov, mask, ratio=1.0, low=3.0, high=3.1), cand)
    assert clip_cov_keep(cov, mask, ratio=0.0).all()
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_entropy_collapse.py` 收集失败，`ModuleNotFoundError: No module named 'entropy_collapse'`。

- [ ] **Step 3: 实现**

`solutions/alignment-rl/entropy_collapse.py`（新建）：

```python
"""熵塌缩相关的几段代码（PyTorch）：clip 给新概率留的上下界、从 logits 算 token 熵、逐 token 的协方差项和 Clip-Cov 挑 token。"""

import torch


# @region:main
def clip_bounds(p_old, eps_low=0.2, eps_high=0.28):
    # p_old: 采样时这个 token 的概率
    # @step:1 clip 换成概率：A > 0 时 p_new 超过上界、A < 0 时低于下界，这个 token 就没有梯度
    upper = ((1 + eps_high) * p_old).clamp(max=1)  # @hl:high
    lower = (1 - eps_low) * p_old  # @hl:low
    # 💡 上界是 p_old 的倍数：0.01 的 token 最多升到 0.0128，0.9 的 token 等于不限
    return lower, upper


def token_entropy(logits):
    # logits: (..., V)
    # @step:2 token 熵 H = −Σ p log p：先转成 float32，再用 log_softmax 一步算出 log p
    logp = torch.log_softmax(logits.float(), dim=-1)
    # ⚠️ 被屏蔽成 −inf 的 logit：p = 0、log p = −inf，0 乘上 −inf 是 nan，按 0·log 0 = 0 处理
    return -(logp.exp() * logp).nan_to_num(0.0).sum(-1)


def token_cov(logp, adv, mask):
    # logp: (N, T) 采样到的 token 的 log-prob；adv: (N,) 每条回答的优势；mask: (N, T)
    # @step:3 逐 token 的协方差项：log π 和优势各自减去有效 token 上的均值，再相乘
    a = adv.unsqueeze(-1).expand_as(logp)
    n = mask.sum()
    lp_c = logp - (logp * mask).sum() / n
    a_c = a - (a * mask).sum() / n
    # 💡 这一项为正的 token（概率高、优势为正，或者概率低、优势为负）在拉低熵；它在有效 token 上的平均就是协方差
    return lp_c * a_c * mask


def clip_cov_keep(cov, mask, ratio=2e-4, low=1.0, high=5.0, generator=None):
    # @step:4 Clip-Cov：在协方差项落在 [low, high] 的 token 里随机挑出 ratio 比例，这一步不让它们产生梯度
    cand = (mask > 0) & (cov >= low) & (cov <= high)
    k = min(int(ratio * mask.sum().item()), int(cand.sum().item()))
    idx = cand.flatten().nonzero().squeeze(-1)
    pick = idx[torch.randperm(idx.numel(), generator=generator)[:k]]
    keep = torch.ones(cov.numel(), dtype=torch.bool)
    keep[pick] = False
    # ⚠️ 挑中的 token 只是不参与这一次的梯度（loss 乘上 keep），不是从数据里删掉；k 不能超过候选的个数
    return keep.view_as(cov)
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`207 passed`（新的 7 个）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处改动（原文在文件里恰好出现一次，都在 `solutions/alignment-rl/entropy_collapse.py`），跑 `npm run test:py`，看完改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. 上界用了 ε_low：把 `upper = ((1 + eps_high) * p_old).clamp(max=1)  # @hl:high` 改成 `upper = ((1 + eps_low) * p_old).clamp(max=1)  # @hl:high`。Expected：`1 failed, 206 passed`（`test_the_page_example`）。
2. 上界没有截到 1：把同一行改成 `upper = (1 + eps_high) * p_old  # @hl:high`。Expected：`1 failed, 206 passed`（`test_the_page_example`）。
3. 被屏蔽的 logit 算出 nan：把 `return -(logp.exp() * logp).nan_to_num(0.0).sum(-1)` 改成 `return -(logp.exp() * logp).sum(-1)`。Expected：`1 failed, 206 passed`（`test_entropy_of_a_uniform_and_of_a_one_hot_distribution`）。
4. 没有转成 float32：把 `logp = torch.log_softmax(logits.float(), dim=-1)` 改成 `logp = torch.log_softmax(logits, dim=-1)`。Expected：`1 failed, 206 passed`（`test_entropy_matches_the_definition_and_accepts_bf16_logits`）。
5. 优势没有减均值：把 `a_c = a - (a * mask).sum() / n` 改成 `a_c = a`。Expected：`1 failed, 206 passed`（`test_token_cov_averages_to_the_covariance_over_valid_tokens`）。
6. Clip-Cov 不看协方差的区间：把 `cand = (mask > 0) & (cov >= low) & (cov <= high)` 改成 `cand = mask > 0`。Expected：`1 failed, 206 passed`（`test_clip_cov_drops_exactly_k_tokens_and_only_among_the_candidates`）。

恢复后再跑一次，`207 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/entropy-collapse.spec.ts`（新建）：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point } from './viz-helpers';

const URL = 'alignment-rl/entropy-collapse/';
const CODE = 'figure.ac';

test('the clip explorer: a rare token gains little room, a likely one has no limit', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：DAPO 的例子，p_old = 0.01、ε_low = 0.2、ε_high = 0.28
  await expect(fig.locator('.chx')).toHaveAttribute('data-p', '0.01');
  await expect(v('up')).toHaveText('0.0128');
  await expect(v('up-state')).toHaveText('，只比 p_old 高 0.0028');
  await expect(v('down')).toHaveText('0.0080');
  await expect(v('sym')).toHaveText('0.0120');

  const p = fig.getByRole('slider', { name: 'p_old' });
  await p.focus();
  await p.press('End'); // p_old = 0.99
  await expect(p).toHaveAttribute('aria-valuetext', '0.99');
  await expect(v('up')).toHaveText('1.2672');
  await expect(v('up-state')).toHaveText('，不小于 1，等于不限');
  await expect(fig.locator('.chx__bound--high .chx__dot')).toHaveAttribute('cy', '22');
  for (let i = 0; i < 9; i++) await p.press('ArrowLeft'); // p_old = 0.90
  await expect(p).toHaveAttribute('aria-valuetext', '0.90');
  await expect(v('up')).toHaveText('1.1520');
  await expect(v('down')).toHaveText('0.7200');
  await expect(v('sym')).toHaveText('1.0800');

  const hi = fig.getByRole('slider', { name: 'ε_high' });
  await hi.focus();
  await hi.press('Home'); // ε_high = 0.10：0.9 的 token 也受限了
  await expect(hi).toHaveAttribute('aria-valuetext', '0.10');
  await expect(v('up')).toHaveText('0.9900');
  await expect(v('up-state')).toHaveText('，只比 p_old 高 0.0900');
  const lo = fig.getByRole('slider', { name: 'ε_low' });
  await lo.focus();
  await lo.press('End'); // ε_low = 0.40
  await expect(v('down')).toHaveText('0.5400');
  expect(errors).toEqual([]);
});

test('the two bound lines of the code light up their line in the figure and their readout', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const k of ['high', 'low']) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(1);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`.chx__bound--${k}[data-hl-on]`), k).toHaveCount(1);
    await expect(fig.locator(`.chx__row[data-chx="${k}"][data-hl-on]`), k).toHaveCount(1);
    // 边界线和它的点（一个 <g>）+ 读数的一行 + 代码行
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(3);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/entropy_collapse.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def clip_bounds(p_old, eps_low=0.2, eps_high=0.28):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the GRPO variants page points here from its DAPO question', async ({ page }) => {
  await page.goto('alignment-rl/grpo-variants/');
  await expect(page.locator('#interview .qi[data-qid="grpo-dapo"]')).toContainText('「熵塌缩与 clip-higher」那一页');
});

test('the figures fit the viewport', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/entropy-collapse.spec.ts`
Expected：`33 page(s) built`；页面还不存在，`10 failed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 写页面**

`src/content/topics/alignment-rl/entropy-collapse.mdx`（新建）：

````mdx
---
title: 熵塌缩与 clip-higher
module: alignment-rl
order: 11
summary: RL 训练推理模型时，策略的熵常常在最初几百步里迅速下降，成绩随之见顶。熵的变化由 token 的 log 概率和优势的协方差决定；对称的 clip 让低概率 token 很难被抬高，DAPO 的 clip-higher 放宽了上界。其他缓解方法有 Clip-Cov 和 KL-Cov、只在高熵 token 上更新、按优势调整 clip 边界和换掉 clip 的度量
keyPoints:
  - 2505.22617 在 11 个模型（4 个系列、0.5B 到 32B）上发现，不做熵干预时成绩和熵近似满足 $R = -a\,e^{H} + b$：前 200 步就用掉 73% 的熵、拿到 76% 的提升，熵耗尽时成绩停在 $-a + b$
  - 同一篇证明，softmax 策略做一步自然策略梯度后，熵的变化约为 $-\eta\,\mathrm{Cov}(\log\pi, A)$：概率高、优势为正的 token 在拉低熵；据此提出 Clip-Cov 和 KL-Cov
  - 对称 clip 下，$A > 0$ 时新概率最多到 $(1+\varepsilon)\,p_\text{old}$：概率 0.01 的 token 只能升到 0.012，0.9 的 token 等于不限；DAPO（2503.14476）把上界放宽到 $\varepsilon_\text{high} = 0.28$，下界不动
  - 2509.26114 证明 clip-low 提高熵、clip-high 降低熵；常用参数下 clip-high 占主导，奖励完全随机时熵也会下降
  - 2506.01939 发现推理回答里只有约 20% 的 token 熵较高；在 DAPO 里只对这些 token 做策略梯度，32B 模型的 AIME 2024 和 2025 分别提高 7.71 和 11.04 分
stats:
  - { value: "73% / 76%", label: "前 200 步（整个训练的 1/12）用掉的熵和拿到的提升（2505.22617）" }
  - { value: "0.012 / 1.08", label: "对称 ε = 0.2 时，概率 0.01 和 0.9 的 token 在 A > 0 时的上界" }
  - { value: "0.0128", label: "ε_high = 0.28 时，概率 0.01 的 token 的上界" }
questions:
  - id: entropy-mechanism
    type: 概念
    q: RL 训练推理模型时，熵为什么会塌缩？熵的变化由什么决定？塌缩了会怎样？
    a: |
      **现象。** 2505.22617 在 11 个模型（4 个系列，0.5B 到 32B）上观察到：不做熵干预时，策略的熵在训练初期迅速下降，前 200 步（整个训练的 1/12）就用掉 73% 的熵、拿到 76% 的提升，前 800 步拿到超过 93% 的提升。成绩和熵近似满足

      $$R = -a\,e^{H} + b$$

      熵耗尽（$H = 0$）时，成绩停在 $-a + b$：熵换成绩，换完就到顶。论文强调这个关系只在不做熵干预时成立，也不认为它普遍适用。

      **机制。** 对 softmax 策略，一步更新后某个状态上熵的变化约为

      $$\Delta H \approx -\mathrm{Cov}_{a\sim\pi}\big(\log\pi(a),\ \Delta z_a\big)$$

      $z$ 是 logits。自然策略梯度下 $\Delta z_a = \eta A(a)$，于是 $\Delta H \approx -\eta\,\mathrm{Cov}(\log\pi, A)$：

      - 概率高、优势又为正的动作被继续抬高，熵下降；
      - 概率低、优势为正的动作被抬高，熵上升（协方差为负）。

      模型更容易采到、也更容易强化本来就高概率的答案，前一种情况占多数，熵就一路下降。普通策略梯度的结论类似，协方差里的 $A$ 换成 $\pi A$。

      **后果。** 熵低了，同一道题采样的回答越来越像：探索变少，GRPO 的组更容易全对或全错，有效的梯度变少。和 pass@k 的关系（采样次数多时被基座模型反超）放在 Reasoning 模块讨论。
  - id: entropy-clip-calc
    type: 计算
    q: PPO 用对称的 $\varepsilon = 0.2$。两个 token 的 $p_\text{old}$ 分别是 0.01 和 0.9，优势都为正。同一批数据的几次更新里，它们的概率升到多少就不再有梯度？DAPO 把上界放宽到 $\varepsilon_\text{high} = 0.28$ 呢？优势为负时下界是多少？
    a: |
      clip 的是比值 $\rho = p_\text{new}/p_\text{old}$：$A > 0$ 时 $\rho$ 超过 $1 + \varepsilon$，$\min$ 就取到截断的一支，梯度为 0。换成概率，上界是 $(1+\varepsilon)\,p_\text{old}$。

      - $\varepsilon = 0.2$：0.01 的 token 最多到 0.012，只比原来高 0.002；0.9 的 token 上界是 1.08，概率不可能超过 1，等于不限。
      - $\varepsilon_\text{high} = 0.28$：0.01 的 token 到 0.0128，高出 0.0028；0.9 的 token 仍然不限，从 $p_\text{old} = 1/1.28 \approx 0.78$ 起上界就不小于 1。
      - 优势为负：下界是 $(1 - \varepsilon_\text{low})\,p_\text{old}$，0.01 的 token 最低到 0.008，0.9 的到 0.72。

      能抬高的绝对量和 $p_\text{old}$ 成正比：0.5 的 token 能多升 0.14，是 0.005 的 token（0.0014）的 100 倍。高概率的 token 几乎不受约束，低概率的探索 token 被 clip 卡住，这是 DAPO 放宽上界的理由。下界不放宽：DAPO 认为调大 $\varepsilon_\text{low}$ 会把低概率 token 压到 0，采样空间随之塌缩。

      本页「手撕」一节的测试锁定了这些数。
  - id: entropy-compare
    type: 对比
    q: 对照本页「图示」一节，对称 clip 和 clip-higher 给不同概率的 token 留了多少空间？把 $\varepsilon_\text{low}$ 调大会怎样？
    a: |
      横轴是 $p_\text{old}$，纵轴是 $p_\text{new}$；阴影是 clip 之内还有梯度的范围，上边是 $A > 0$ 的上界，下边是 $A < 0$ 的下界，虚线是对称 $\varepsilon = 0.2$ 的上界。

      - **阴影在原点附近很窄**：上下界都是 $p_\text{old}$ 的倍数，$p_\text{old}$ 越小，绝对的空间越小。初始状态 $p_\text{old} = 0.01$：上界 0.0128，只比 $p_\text{old}$ 高 0.0028；对称时是 0.012。
      - **上界在 $p_\text{old} = 1/(1+\varepsilon_\text{high})$ 处碰到 1**：再往右，上界不小于 1，等于不限。把 $p_\text{old}$ 拖到 0.9，读数显示「等于不限」。
      - **clip-higher 只抬高上边**：拖大 $\varepsilon_\text{high}$，实线离虚线越来越远，低概率 token 的空间按比例变大，但仍然和 $p_\text{old}$ 成正比。
      - **调大 $\varepsilon_\text{low}$**：下边往下移，$A < 0$ 时 token 的概率能被压得更低。DAPO 不这样做，理由是低概率 token 会被压到 0。

      clip-higher 没有改变「空间和 $p_\text{old}$ 成正比」，只是放宽了比例；按优势调整边界、换掉比值这种度量，是在这一点上继续改，见本页「推导」一节。
  - id: entropy-mitigation
    type: 开放
    q: 防止熵过早塌缩有哪些办法？各有什么问题？
    a: |
      - **熵奖励**（loss 里减去 $\alpha H$）：系数难调。2505.22617 的实验里，系数 0.0001 和 0.001 几乎没有作用，0.01 让熵爆炸，0.005 能稳住熵，但成绩没有超过基线。
      - **对 reference 的 KL**：能拉住策略，但同一篇发现它会降低成绩。
      - **clip-higher**（DAPO）：放宽上界，熵下降得慢一些；2505.22617 观察到它在训练后期逐渐不稳定，成绩饱和后下降。
      - **Clip-Cov 和 KL-Cov**（2505.22617）：只管协方差项最大的一小部分 token。Clip-Cov 在协方差项落在一个很高的区间里的 token 中（论文取 1 到 5，是平均值的 500 倍以上）随机挑出 $2\times10^{-4}$ 的比例，不让它们产生梯度；KL-Cov 对协方差项最大的一部分 token（7B 取 $2\times10^{-3}$，32B 取 $2\times10^{-4}$）加一项到采样策略的 KL 惩罚。在 `Qwen2.5-7B` 和 `Qwen2.5-32B` 上，平均成绩分别比 GRPO 高 2.0% 和 6.4%，熵保持在基线的 10 倍以上；32B 上 KL-Cov 把 AIME 2024 从 21.8 提到 36.8。不是每个 benchmark 都提高。
      - **只在高熵 token 上更新**（2506.01939）：在 `Qwen3-8B` 的推理回答里，一半以上的 token 熵低于 0.01，只有 20% 高于 0.672，这些高熵 token 多是推理里的「分叉点」。在 DAPO 里只对熵最高的 20% token 做策略梯度，32B 模型的 AIME 2024 和 2025 分别提高 7.71 和 11.04 分，8B 和全部 token 更新相当；只用熵最低的 80% 则明显变差。
      - **按优势调整 clip 边界**：2609.00444（`GAPO`）指出，固定的边界让难题上稀有的正确回答和简单题上大量的正确回答被 clip 的比例差不多，可它们的学习信号差得很多。它让每条回答的边界随优势变化，不改奖励，PPO 和 GSPO 的代理目标不变；在基座通过率较低的数学和代码任务上（Qwen 和 Llama），Pass@1 和 Pass@k 都提高。
      - **换掉 clip 的度量**：2602.04879（`DPPO`）认为采样 token 的概率比只是策略差异的单样本噪声估计，低概率 token 的更新被罚得太重，高概率 token 的大幅变化又管得太松，改用直接估计的总变差或 KL 散度做约束。2607.10169（`RIPO`）认为 PPO 的 clip 隐含地用欧氏度量，在低概率区域过于保守、高概率区域过于激进，改成黎曼流形上的等距更新；摘要报告在 AIME 2024 上比 GRPO 最多高 60%，这是单一来源的大幅提升，要谨慎看待。

      回答时讲清：熵不是越高越好，目标是不让它过早耗尽；最直接的熵奖励反而最难调。pass@k 的下降还有别的解释：2606.15455 认为大多数 RLVR 更新是在已经做对的题上过度训练；2610.39295 用同一个恒等式同时推出熵塌缩和 pass@k 被基座模型反超。这部分在 Reasoning 模块展开。
  - id: entropy-impl
    type: 手撕
    q: 实现 clip 给新概率的上下界、从 logits 数值稳定地算 token 熵、逐 token 的协方差项和 Clip-Cov 挑 token。哪些地方容易写错？
    a: |
      完整代码和测试见本页「手撕」一节。核心几行：

      ```python
      upper = ((1 + eps_high) * p_old).clamp(max=1)
      logp = torch.log_softmax(logits.float(), dim=-1)
      entropy = -(logp.exp() * logp).nan_to_num(0.0).sum(-1)
      cov = (logp_tok - logp_tok_mean) * (adv - adv_mean) * mask
      ```

      容易写错的地方：

      1. **熵在 float32 里算**：bf16 的 logits 先转成 float32，再用 `log_softmax` 一步算出 $\log p$。
      2. **被屏蔽成 −inf 的 logit**：$p = 0$、$\log p = -\infty$，$0 \cdot (-\infty)$ 是 nan，要按 $0 \cdot \log 0 = 0$ 处理。
      3. **熵要完整的 logits**，对整个词表求和；协方差项只用采样到的 token 的 log-prob。
      4. **协方差项的均值只在有效 token 上算**，padding 不进分子也不进分母。
      5. **Clip-Cov 挑的个数不能超过候选的个数**；挑中的 token 只是这一步不产生梯度，不是从数据里删掉。
      6. **怎么测机制**：softmax 策略沿优势走一小步 $z \leftarrow z + \eta A$，熵的变化应当约等于 $-\eta\,\mathrm{Cov}(\log\pi, A)$，测试用有限差分核对。
related: [grpo-variants, ppo-clip-gae]
papers:
  - { title: "DAPO: An Open-Source LLM Reinforcement Learning System at Scale", arxiv: "2503.14476", year: 2025 }
  - { title: "The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models", arxiv: "2505.22617", year: 2025 }
  - { title: "Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning", arxiv: "2506.01939", year: 2025 }
  - { title: "Clip-Low Increases Entropy and Clip-High Decreases Entropy in Reinforcement Learning of Large Language Models", arxiv: "2509.26114", year: 2025 }
  - { title: "Rethinking the Trust Region in LLM Reinforcement Learning", arxiv: "2602.04879", year: 2026 }
  - { title: "Understanding Diversity Collapse in RLVR via the Lens of Overtraining", arxiv: "2606.15455", year: 2026 }
  - { title: "Beyond Euclidean Clipping: Overcoming Exploration Collapse in LLM RL via Riemannian Isometric Policy Optimization", arxiv: "2607.10169", year: 2026 }
  - { title: "Group Adaptive Clipping Policy Optimization", arxiv: "2609.00444", year: 2026 }
  - { title: "There Is No Free Lunch in RLVR: Every pass@1 Gain Has a pass@k Price", arxiv: "2610.39295", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import ClipHigherExplorer from '@/components/viz/ClipHigherExplorer';

## 直觉

RL 训练推理模型时，常见的曲线是：熵在头几百步里迅速下降，成绩快速上升，之后两者一起停住。熵低意味着每一步采样几乎总是选同一个 token，模型不再尝试别的写法。

熵往下走的原因在策略梯度本身：一个 token 的概率本来就高、这次的优势又为正，更新会把它抬得更高，分布更尖。反过来，低概率的「探索」token 想被抬高，先会撞上 clip：PPO 的 clip 按比值截断，概率越低，能抬高的绝对量越小。

<mark>熵塌缩是策略梯度强化高概率选择的自然结果；麻烦在于它来得太早，熵耗尽，成绩也就到顶了。</mark>

缓解的思路分两类：管住拉低熵的那些 token（Clip-Cov、KL-Cov、只在高熵 token 上更新）；给低概率 token 更多空间（clip-higher、按优势调整的边界、换掉 clip 的度量）。

## 图示

<ClipHigherExplorer client:visible />

横轴是采样时的概率 $p_\text{old}$，纵轴是更新后的概率 $p_\text{new}$。阴影是 clip 之内还有梯度的范围：上边是 $A > 0$ 时的上界，下边是 $A < 0$ 时的下界；虚线是对称 $\varepsilon = 0.2$ 的上界，点线是 $p_\text{new} = p_\text{old}$。初始状态是 DAPO 的例子：$p_\text{old} = 0.01$、$\varepsilon_\text{high} = 0.28$。拖动三个滑块：

- $p_\text{old}$ 越小，阴影越窄：上界只比 $p_\text{old}$ 高 $\varepsilon_\text{high}\,p_\text{old}$；
- $p_\text{old}$ 超过 $1/(1+\varepsilon_\text{high})$ 以后，上界不小于 1，等于不限；
- 拖大 $\varepsilon_\text{high}$，实线离虚线越来越远；拖大 $\varepsilon_\text{low}$，下边往下移。

## 推导

**熵和协方差**（2505.22617）。softmax 策略 $\pi(a) \propto e^{z_a}$ 的熵对 logits 的导数是

$$
\frac{\partial H}{\partial z_b} = -\pi_b\big(\log\pi_b - \mathbb E_{a\sim\pi}[\log\pi_a]\big)
$$

所以 logits 变化 $\Delta z$ 以后，$\Delta H \approx -\mathrm{Cov}_{a\sim\pi}(\log\pi_a, \Delta z_a)$。普通策略梯度给 $\Delta z_a = \eta\,\pi_a A_a$，自然策略梯度给 $\Delta z_a = \eta A_a$：

$$
\Delta H \approx -\eta\,\mathrm{Cov}_{a\sim\pi}\big(\log\pi_a,\ \pi_a A_a\big)\qquad\text{或}\qquad \Delta H \approx -\eta\,\mathrm{Cov}_{a\sim\pi}\big(\log\pi_a,\ A_a\big)
$$

训练时用一个 batch 里的 token 估计：每个 token 的协方差项是 $(\log\pi(y_i) - \overline{\log\pi})(A(y_i) - \bar A)$，均值取在所有有效 token 上。

**Clip-Cov 和 KL-Cov。** 两种方法都只动协方差项最大的一小部分 token。Clip-Cov 从协方差项落在 $[1, 5]$ 的 token 里随机挑 $2\times10^{-4}$ 的比例，不让它们产生梯度；KL-Cov 挑协方差项最大的一部分 token，加上它和采样策略之间的 KL 惩罚。

<Callout type="warn">
$R = -a\,e^{H} + b$ 是拟合出来的经验关系，论文说它只在不做熵干预时成立。加了熵奖励、clip-higher 这类干预，训练就不再沿着这条曲线走。
</Callout>

**clip 本身也会改变熵**（2509.26114）。clip-low（$A < 0$ 一侧的截断）提高熵，clip-high（$A > 0$ 一侧）降低熵。常用的参数下 clip-high 占主导，所以即使奖励完全随机，熵也会下降；把 clip-low 收得更紧可以提高熵，太激进时熵甚至会爆炸。这和 DAPO 的经验一致：放宽上界（少 clip 一些高的一侧）能减缓熵的下降。

**边界该不该一样。** clip-higher 仍然给所有 token 同一个比例。`GAPO`（2609.00444）让边界随优势变化，给学习信号更强的回答更多空间；`DPPO`（2602.04879）和 `RIPO`（2607.10169）认为问题出在用概率比衡量策略差异本身，前者改用直接估计的总变差或 KL 散度，后者改成黎曼流形上的等距更新。

## 手撕

下面实现 clip 给新概率的上下界、从 logits 数值稳定地算 token 熵、逐 token 的协方差项和 Clip-Cov 挑 token。测试检查：本页计算题里的上下界；低概率 token 能抬高的空间小 100 倍；均匀分布的熵是 $\log V$，极大的 logit 和被屏蔽成 −inf 的 logit 都不出 nan；bf16 的 logits 在 float32 里算；softmax 策略沿优势走一小步，熵的变化等于 $-\eta\,\mathrm{Cov}(\log\pi, A)$；协方差项在有效 token 上的平均就是协方差；Clip-Cov 只在候选里挑、挑的个数正好是 $k$。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="alignment-rl/entropy_collapse.py" region="main" />
````

- [ ] **Step 8: grpo-variants 的指向和两条反向链接**

`src/content/topics/alignment-rl/grpo-variants.mdx`，`grpo-dapo` 答案的最后一段（Task 2 写的）后面加一段：

原文：

```mdx
每次 rollout 之后做 16 次梯度更新。
```

改成：

```mdx
每次 rollout 之后做 16 次梯度更新。

      熵为什么会塌缩、clip 给不同概率的 token 留了多少空间，见「熵塌缩与 clip-higher」那一页。
```

同一个文件（Task 4 改过的）：

原文：

```mdx
related: [ppo-dpo-grpo, rlvr, loss-aggregation]
```

改成：

```mdx
related: [ppo-dpo-grpo, rlvr, loss-aggregation, entropy-collapse]
```

`src/content/topics/alignment-rl/ppo-clip-gae.mdx`（5b 写的，见「依赖 5b 的原文」第 7 条）：

原文：

```mdx
related: [ppo-dpo-grpo, rlvr, kl-estimators]
```

改成：

```mdx
related: [ppo-dpo-grpo, rlvr, kl-estimators, entropy-collapse]
```

- [ ] **Step 9: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/entropy-collapse.spec.ts tests/e2e/grpo-variants.spec.ts tests/e2e/ppo-clip-gae.spec.ts`
Expected：`34 page(s) built`；`36 passed`（三个 spec 都没有跳过的测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: README**

`README.md`，联动 key 清单（Task 4 加的 loss-aggregation 那一段的最后）：

原文：

```markdown
`constant_norm` 的 return 一行）；
```

改成：

```markdown
`constant_norm` 的 return 一行）；entropy-collapse 的 `high`、`low`（可调图里 A > 0 的上界线和 A < 0 的下界线、线上的点、读数的一行和 `clip_bounds` 里算上界、下界的两行）；
```

同一个文件，「手撕代码」一节现有解法的清单（Task 4 加的 `loss_aggregation.py` 那一条的最后）：

原文：

```markdown
并和 `grpo_loss`、`dapo_loss` 对照）、
```

改成：

```markdown
并和 `grpo_loss`、`dapo_loss` 对照）、`alignment-rl/entropy_collapse.py`（clip 给新概率的上下界、从 logits 算 token 熵、逐 token 的协方差项和 Clip-Cov 挑 token，PyTorch；测试用有限差分核对「熵的变化 ≈ −η 乘上协方差」）、
```

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  403 passed (403)`（本任务不加单元测试）；pytest `207 passed`；`34 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`423 passed`、`11 skipped`（本页的 spec 10 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 48、对比 23、计算 25、开放 19、手撕 19，共 134 题。

- [ ] **Step 12: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/alignment-rl/entropy-collapse/`：
- 1280 宽：横轴 $p_\text{old}$、纵轴 $p_\text{new}$；阴影从原点张开，上边是主色的上界线（到 $p_\text{new} = 1$ 以后变平），下边是下界线；灰色虚线是对称 $\varepsilon = 0.2$ 的上界，在主色上界线下面一点；左上角的「p_new」标签不被裁掉。初始 $p_\text{old} = 0.01$：竖线贴着纵轴，两个点几乎重合在原点附近；读数「A > 0 上界 0.0128，只比 p_old 高 0.0028」「A < 0 下界 0.0080」「对称 ε = 0.2 时上界 0.0120」。
- 把 `p_old` 拖到 0.99：上界的点停在图的上沿，读数写「不小于 1，等于不限」。`ε_high` 拖到 0.10：上界线落到对称虚线下面；`ε_low` 拖到 0.40：阴影的下边往下张开。
- 鼠标移到「手撕」里带琥珀色竖线的两行：`upper = …` 让上界线、它的点和读数的第一行高亮，`lower = …` 对应下界。
- 推导一节的公式正常渲染，`Callout` 是警示样式。
- 390 宽：图缩到屏幕宽度内，三个滑块都能拖；读数折行但不横向溢出；「手撕」的代码块在自己的框里横向滚动。
- 暗色主题：阴影、两条界线、灰色虚线和高亮的底色都看得清。
- 页面底部「相关知识点」有 grpo-variants 和 ppo-clip-gae，两页底部都链回本页；grpo-variants 的 `grpo-dapo` 最后一段指向本页。「面试追问」里提到 Reasoning 模块的地方是纯文字，没有链接。coding 模块页（`/coding/`）里列出了本页。
- 首页：对齐与 RL 的卡片是「11 个知识点 · 59 题」，手撕代码是「21 个知识点 · 24 题」，Transformer 不变（「11 个知识点 · 56 题」）。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 提交**

```bash
git add solutions/alignment-rl/entropy_collapse.py solutions/alignment-rl/test_entropy_collapse.py tests/e2e/entropy-collapse.spec.ts src/content/topics/alignment-rl/entropy-collapse.mdx src/content/topics/alignment-rl/grpo-variants.mdx src/content/topics/alignment-rl/ppo-clip-gae.mdx README.md
git commit -m "feat: entropy-collapse topic with clip-bound, entropy and covariance solutions, tests and E2E; link it from grpo-variants and ppo-clip-gae"
```


---

## 依赖 5b 的原文

下面 7 处原文是 5b 写的或改过的文字（其余原文都是 5b 之前就有的，5b 没有动过）。计划作者在 `ae71f6b`、`9bce59f` 和 5b 的演练副本上都确认过每一处恰好出现一次；5b 的事实核对如果又改了这些地方，执行时按「对不上时」一列处理，不要猜着改别处。

| # | 任务 | 文件 | 原文（或要删的那一行的开头） | 对不上时 |
|---|---|---|---|---|
| 1 | Task 1 Step 8 | `README.md` | `` `dlp__` 一节。``（`DpoLossPanel` 那一行的结尾） | 找到 `DpoLossPanel` 那一条（「各知识点的图」一组的最后一条），把新的一条加在它的下一行 |
| 2 | Task 2 Step 9 | `ppo-dpo-grpo.mdx` | `related: [zero-fsdp, rlhf-rlaif, reward-models, rlvr, ppo-clip-gae, kl-estimators, dpo-variants]` | 在实际的 `related` 末尾加 `grpo-variants`；超过 8 个就停下，找控制方 |
| 3 | Task 2 Step 9 | `ppo-dpo-grpo.mdx` | 删掉以 `      DAPO 还去掉了 KL 项` 开头的那一行（5b 改过它的后半句） | 这一行的开头 5b 没改，按开头找；找不到就看 `align-grpo-variants` 的答案里 DAPO 第 4 项后面还剩什么，把剩下的那一段删掉，保证新答案以「那一页。」结尾 |
| 4 | Task 2 Step 9 | `rlvr.mdx` | `related: [rlhf-rlaif, reward-models, prm-orm, ppo-dpo-grpo, ppo-clip-gae]` | 在实际的 `related` 末尾加 `grpo-variants` |
| 5 | Task 2 Step 11 | `README.md` | `` 和 `average_logprob` 的一行）；``（联动 key 清单里 dpo-variants 那一段的结尾） | 新的一段加在联动 key 清单里 dpo-variants 那一段的后面、mlp-backprop 那一段的前面 |
| 6 | Task 2 Step 11 | `README.md` | `` 从 `ppo_dpo_grpo` 导入 `sequence_logprob`）、``（`dpo_variants.py` 那一条的结尾） | 新的一条加在「手撕代码」清单里 `dpo_variants.py` 那一条的后面 |
| 7 | Task 6 Step 8 | `ppo-clip-gae.mdx` | `related: [ppo-dpo-grpo, rlvr, kl-estimators]` | 在实际的 `related` 末尾加 `entropy-collapse` |

还有两处不是原文、但和 5b 的状态有关：
- 「预期的数字」的基线（pytest 176 等）是在 `ae71f6b` 上量的；5b 之后的修正改了测试个数时，按增量平移（见那一节）。
- Task 2 Step 10 的「`33 passed`、`1 skipped`」包括 ppo-dpo-grpo 和 rlvr 两个已有的 spec；5b 之后如果有人给这两个 spec 加了测试，数字跟着变，0 failed 才是要求。

## Self-review

**需求覆盖：**

| 需求 | 在哪里 |
|---|---|
| D21：13 个新知识点分 4 份，5c 写 grpo-variants、loss-aggregation、entropy-collapse，共 15 题 | Task 2、4、6；order 见 Design decision 1 |
| D20：grpo-variants 讲 RLOO / Dr. GRPO / DAPO / GSPO / CISPO，以 DAPO 为重点 | `grpo-dapo`、`grpo-dynamic-sampling` 两道 DAPO 的题；推导一节写 DAPO 的完整目标；手撕的 `dapo_loss`、`keep_groups`、`overlong_penalty` |
| D22：Compare 四个面板（Dr. GRPO / DAPO / GSPO / CISPO），每个高亮它改的那一项，维度表 6 行；Compare 的切换模式推迟 | Task 1、Design decision 3；没有做切换模式 |
| A9：五个方法、ScaleRL 的 loss 类型比较、`SAPO` 一句、Dynamic Sampling 的代价和别的做法 | grpo-variants 的 6 道题和推导一节；`grpo-dynamic-sampling` 里 ScaleRL 的「不补采」和 2608.27982 |
| A10：拖动两条回答的长度看几种聚合下每个 token 的权重；几种聚合方式的手撕 | Task 3、4 |
| A11：拖动 $p_\text{old}$、两个 ε 看上界；熵的机制、缓解方法；token 熵和 Clip-Cov 的手撕 | Task 5、6 |
| A5.1：`align-grpo-variants`（id 不变）留短版和指向 | Task 2 Step 9；grpo-variants 的 E2E 检查短版里有新页的标题 |
| A5.5：「之后的改进」加 CISPO，papers 加 MiniMax-M1 | Task 2 Step 9 |
| A5.6：grpo-variants 的反向链接 | Task 2 的 `related` 两边一起改；ppo-dpo-grpo 最后 8 个 |
| 每页至少一张图，对比题只比图里的东西，题干以「对照本页「图示」一节，…」开头 | Design decision 2–5、8；`grpo-compare`、`agg-compare`、`entropy-compare`；`align-grpo-variants` 改成概念 |
| 维度表在 1280 宽下至少 30px 余量，390 宽不横向溢出 | 只有 grpo-variants 有维度表，余量 94px；三个 spec 的最后一个测试都调用 `expectFiguresFit`；smoke 测试逐页检查 |
| 缩写全部登记 | Design decision 10；构建检查兜底 |
| `related` 双向，只指向已经存在的页面；ppo-dpo-grpo 最多 8 个；不链 5d 的页面和 Reasoning 模块 | Design decision 11；每个任务两边一起改，构建和 `samples.spec.ts` 都查 |
| 措辞规则（乘上、「〈页面标题〉那一页」、本页「…」一节、不写「下一题」、公式放进 `$…$`） | Global Constraints；页面内容按这些规则写好（演练时用 `grep` 查过「下一题」「缩小」和每一处「一节」前面都是「本页」） |
| 文字颜色只用五个变量 | 三节 CSS 里的文字只用 `--text`、`--text-2`、`--accent`、`--warn-text` |
| 论文年份用 arXiv 年份；2026 年 6 月以后的只用摘要；限定词照搬；keyPoint 带 arXiv 号 | Design decision 13；「核对过的数字」 |
| 每页的 `data-hl` key 不重复，代码标注规则（`@step`、`@hl`、⚠️ / 💡 单独一行） | Design decision 6、9；三个 spec 的结构测试数段、数 ⚠️ / 💡、数 `@hl` 行 |
| 计算出来的数字有测试 | 「核对过的数字」逐条列出由哪个测试锁定 |
| E2E 端口 4399，不碰 4321 | Global Constraints；每个 E2E 步骤后都有 `lsof` 检查 |
| 不新增依赖 | Global Constraints |
| 头部 `reviewed: false`、`updated: 2026-12-16` | 三个新页面的头部 |

**占位符扫描：** 计划里没有留给执行者补的空（没有「类似 Task N」「自行补充」「之后再定」这类写法）；每个新文件给出完整内容，每处修改给出原文和改成，唯一的例外是 Task 2 Step 9 的「删掉以 … 开头的那一行」，原因见「依赖 5b 的原文」第 3 条。生成计划时用到的内部标记已经全部展开。

**名字和类型一致性：**
- 组件和属性：`GrpoVariantPanel kind="drgrpo|dapo|gspo|cispo"`、`AggWeightsExplorer` / `AggBars({ pos, neg })`、`ClipHigherExplorer` / `ClipWedge({ p, epsLow, epsHigh })`，在组件、单元测试、MDX、E2E 和 README 里写法一致。
- 滑块的名字（「正确回答的长度」「错误回答的长度」「p_old」「ε_low」「ε_high」）在组件和 E2E 的 `getByRole('slider', { name })` 里一致。
- 联动 key 见「联动 key」表；每个 `@hl` 行在 E2E 里都有对应的 `toContainText` 或计数，代码行的原文和解法文件逐字一致（演练时 E2E 通过）。
- `test_loss_aggregation.py` 导入的 `dapo_loss` 是 Task 2 定义的同名函数；`test_grpo_variants.py` 导入的 `grpo_advantages`、`grpo_loss` 是 `ppo_dpo_grpo.py` 已有的。
- 「确认测试抓得住典型的错误」里的失败个数和测试名是在演练副本上逐条改、逐条跑得到的；pytest 的个数按当时的总数写（Task 2：193，Task 4：200，Task 6：207）。
- 页面标题在别的页面里引用时和头部的 `title` 逐字一致（Global Constraints 列出了六个）。
- 演练方式：先在 5b 的演练副本上逐个任务实现、逐个跑完整检查；再在 `ae71f6b` 的副本上按本计划的「原文 / 改成」逐条替换、按给出的内容新建文件，逐个任务跑完整检查，每个任务的结果和上表一致。Task 2、4、6 的「写失败的 E2E」和「跑 E2E」两步的个数也是在 `ae71f6b` 副本对应的中间状态上跑出来的。

**已知的取舍：**
1. `align-grpo-variants` 从对比改成概念（Design decision 8）。题型变了，题库里的对比题因此少一道；如果控制方要保留对比，就得给 ppo-dpo-grpo 的图加上 GRPO 的变体，那不在本计划的范围里。
2. grpo-variants 的面板之间不画箭头，靠 `viz.css` 里的 `.cmp:has(.grv)` 实现。这依赖 Compare 现在的类名（`.cmp`、`.cmp__panels`、`.cmp__arrow`）；以后 Compare 改结构时，要一起改这两条规则。更干净的做法是给 Compare 加一个「不画箭头」的属性，但那要改共享组件和它的测试，本计划不做。
3. 390 宽下 2 × 2 网格里面板的值只剩 13px 余量（最长的 `ρ_i,t token 级`）。值的文字如果要改长，先在 390 宽下量一次；`overflow-wrap: anywhere` 兜底，不会横向溢出，但会折行。
4. 几处数字只读了摘要、没有读原文，事实核对时要对一下：RLOO（2402.14740）「$k$ 取 2 和 4」、2506.01939 的 50.64%、0.672、+7.71 和 +11.04、2509.26114 两版摘要的差别、2605.04077「6 个 benchmark 中 5 个更好」，以及六篇 2026 年 6 月以后的论文的措辞。
5. Dr. GRPO 关于开源实现的说法（按回答长度平均如 OpenRLHF，对整个 batch 的 token 平均如 trl、verl）来自 Listing 1 的注释和 Table 2 的说明；Table 2 的「是否无偏」一列在 arXiv HTML 里是空的，所以页面不写哪个实现「有偏」，只写「分母都随回答长度变化」。
6. `test_loss_aggregation.py` 导入 `grpo_variants.dapo_loss`，`test_grpo_variants.py` 和 `test_loss_aggregation.py` 导入 `ppo_dpo_grpo` 的函数。改这些函数时要一起跑这几个测试文件（`npm run test:py` 全量跑就行）。
7. `test_entropy_collapse.py` 的有限差分测试用 softmax 策略、单步、精确的期望（不抽样），所以是确定的；它验证的是 2505.22617 的一阶结论，不验证大步长时的行为。
8. 5d 的 `related`（train-inference-mismatch、rl-scaling、reward-hacking）只是建议（见 `.superpowers/sdd/batch1-conventions.md` 的「5c 决定」），以那份计划为准。
