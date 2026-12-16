# Plan 6c：想不想、想多久、怎么分 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 3 批（reasoning 模块，D24、D25）的第三份、也是最后一份计划。6c 写「几条推理同时走、想不想、想多久、想多了怎么办」四个知识点，共 19 题；另外按前沿文件 D 节之后「6c」一条，以及 6a、6b 留下的待办（`batch1-conventions.md` 的「6a 决定」「6b 决定」→「给 6c 的待办」），把已有页面里「Reasoning 模块之后讲过度思考时再展开」一类的纯文字换成指向新页面的句子，并补齐 `related`。

本计划不登记新缩写。做完以后 reasoning 模块有 12 个知识点、62 道题，整个模块写完。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「6c 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-16-plan-6c-thinking-control.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `parallel-thinking`（并行思考：从独立采样到原生并行推理） | 5 | Compare（`ParallelPanel`，三个面板）：独立采样（3 条推理各 4、6、5 步，答案 A、B、A，投票）、原生 fork–join（9 × 9 的注意力 mask，用 4a 的 `Heatmap` 画：前缀 2 个 token、两个分支 3 个和 2 个、汇总 2 个；下面一行位置编号）、多轮汇总（2 轮，每轮 3 个候选各 3 步，再汇总）；维度表 3 行 × 4 列 | 可选（做了），PyTorch：fork–join 的标段、注意力 mask、位置编号和按 mask 做的注意力 | 4 |
| `hybrid-thinking`（思考 / 不思考混合模式与推理强度） | 8 | Compare（`HybridPanel`，三个面板）：用户开关（提示里的标记，不思考时写空思考块）、模型自己选（第一个 token 决定）、外部路由（模型外面的路由器，虚线框）；每个面板上面是题目和做决定的一格，下面左边思考、右边不思考；维度表 3 行 × 4 列 | 无（D 表） | 5 |
| `thinking-budget`（Thinking budget：预算控制与 budget forcing） | 9 | Stepper（`BudgetStepper`，5 步）：s1 的 budget forcing 在一个按脚本出 token 的玩具模型上走一遍：不加预算（8 个 token 自己结束）、上限 5（接上 `</think>` 和「Final Answer:」）、下限 13（两次屏蔽结束标记、接上「Wait」，共 15 个 token），最后一步出读数 | 必做，纯 Python：budget forcing 的解码循环（上限、屏蔽结束标记、追加「Wait」、作答前缀） | 5 |
| `overthinking`（过度思考、提前退出与长度压缩） | 10 | Explorable（`LengthRewardExplorer`，示意）：横轴是回答长度（0 到 24576 个 token），三块从上到下是 Kimi k1.5 的组内长度奖励（答对、答错两条）、`L1-Exact` 的目标长度惩罚（两条）、`DAPO` 的软超长惩罚；六个滑块：组内最短、组内最长、目标长度、$\alpha$、长度上限、缓冲区 | 必做，PyTorch：三种长度奖励（DAPO 的复用 `grpo_variants.overlong_penalty`） | 5 |

**Architecture:**
- **Task 1、3、5、7 是四张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `ParallelPanel`、`HybridPanel` 是 Compare 面板里的静态组件（构建时渲染，不加 `client:` 指令），按 `kind` 画一个面板。
  - `BudgetStepper` 是 Stepper（`client:visible`），画图的是命名导出的纯组件 `BudgetFigure({ step })`；`LengthRewardExplorer` 是 Explorable（`client:visible`），画图的是 `LengthRewardPlots({ lo, hi, target, alpha, lmax, lcache })`。单元测试直接渲染这两个纯组件，不经过按钮和滑块。
- **Task 2、4、6、8 各写一个知识点：** 解法和 pytest（`solutions/reasoning/`，hybrid-thinking 没有）、内容（MDX）、E2E，以及已有页面的指向和 `related`。代码里带 `@hl` 的行和图联动。
- **已有页面只改指向和 `related`：** 一共 27 处「原文 / 改成」。21 处的原文在 6c 之前就有：10 处在页面里（6a 的 self-consistency、test-time-scaling，6b 的 r1-style-rl、cot-faithfulness，第 2 批的 grpo-variants、loss-aggregation），11 处是 README 的三个固定位置（图组件清单、联动 key 清单、现有的解法）。另外 6 处的原文是本计划前面的任务写的（hybrid-thinking、thinking-budget 的 `related` 和一句，test-time-scaling、r1-style-rl 被前面的任务改过的 `related`）。前一类在末尾「依赖 6a、6b 的原文」一节逐条列出，每条都给了对不上时怎么办；页面里的 10 处都锚在 `related:` 一行和「给 6c 的待办」点名的句子上，每条只有一行或一句。
- **缩写和 `related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向，所以每个任务把两边一起改。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9。`parallel_thinking.py`、`overthinking.py` 用 PyTorch（已经是依赖）；`thinking_budget.py` 是纯 Python。`overthinking.py` 从 `grpo_variants` 导入 `overlong_penalty(lengths, max_len=20480, cache=4096)`（5c 的函数，`pytest.ini` 的 `pythonpath = solutions/alignment-rl` 是 6a 加的）。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Stepper、Explorable）、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch3-frontier.md`。相关的条目：
  - A 节：A5 parallel-thinking、A8 hybrid-thinking、A9 thinking-budget、A10 overthinking，以及它们引用的 B、C 条目（B1、B2、B23、B24 等）。
  - D 节：表格的第 5、8、9、10 行和表格之后的说明（6c 的反向链接、建议的 `related`、题目 id 前缀 `para-`、`hybrid-`、`budget-`、`overthink-`、解法文件名、缩写、写作口径）。
  - E 节（建议全部采用，D25）：E2（三页的分界：想不想、想多久、想多了怎么办）、E10（Explorable 用示意数据）、E11（2026 年 6 月以后的论文只放进面试追问，控制方的 D36 要求严格执行，见 Design decision 2）、E12（`related` 数量）、E13。
- 第 1 批约定、5a–5d、6a、6b 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5c 审核后确认的事实」里的公式宽度规则、「5d 审核后确认的事实」里 `torch.where` 和「推测」的写法、「6a 审核后确认的事实」里的独立性、计划用语、限定词同步、命中线、测试要能区分方案，「6b 决定」里的待办和踩到的坑，「6b 审核后确认的事实」里的图注、版本、设置、`papers`、记号和孪生测试）。
- 上一份计划：`docs/superpowers/plans/2026-12-16-plan-6b-trained-reasoning.md`，格式和检查顺序与本计划一样。
- 内容范例：`src/content/topics/reasoning/latent-reasoning.mdx`（三个面板的 Compare）、`src/content/topics/reasoning/r1-style-rl.mdx`（Stepper）、`src/content/topics/reasoning/rl-reasoning-boundary.mdx`（Explorable）、`src/components/viz/Stepper.tsx`、`src/components/viz/Explorable.tsx`、`src/components/compare/Compare.astro`、`src/components/viz/primitives/Heatmap.tsx`。

**前置条件和分支：** 6b（`plan-6b-trained-reasoning` 分支上的 8 个任务和审核修正）已经合进 `main`；本计划提交在 `plan-6c-thinking-control` 分支上（控制方在 6b 合并后从 `main` 建），执行也在这个分支上。开始前确认：

```bash
git switch plan-6c-thinking-control
test -f docs/superpowers/plans/2026-12-16-plan-6c-thinking-control.md && grep -q "^title: R1 式 RL：推理模型是怎么训出来的$" src/content/topics/reasoning/r1-style-rl.mdx && grep -q "^title: CoT 忠实性与可监控性$" src/content/topics/reasoning/cot-faithfulness.mdx && grep -q "^title: Latent reasoning：连续思维与循环深度$" src/content/topics/reasoning/latent-reasoning.mdx && grep -q "^def overlong_penalty(lengths, max_len=20480, cache=4096):" solutions/alignment-rl/grpo_variants.py && grep -q "^pythonpath = solutions/alignment-rl" pytest.ini && ! test -e src/content/topics/reasoning/parallel-thinking.mdx && ! test -e solutions/reasoning/thinking_budget.py && echo "ready for plan 6c"
```

Expected：打印 `ready for plan 6c`。没有打印就停下，找控制方确认分支。然后按末尾「依赖 6a、6b 的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **任务顺序和 order。** `ParallelPanel`（Task 1）→ parallel-thinking（2）→ `HybridPanel`（3）→ hybrid-thinking（4）→ `BudgetStepper`（5）→ thinking-budget（6）→ `LengthRewardExplorer`（7）→ overthinking（8）。order 按前沿文件 D 节：5、8、9、10。后面的页面引用前面的页面，`related` 随页面出现两边一起补。
2. **2026 年 6 月以后的论文（arXiv 编号 2606 起）严格只放进面试追问（D36，控制方的决定，E11）。**
   - 它们不出现在 keyPoints、stats、summary、正文的 `Callout`、「直觉」「推导」、图注和图里的文字里（图注里哪怕只是一句「不是 X 的做法」也不行，D39）；只在题目的答案里出现，写成「2026 年的 2612.02436」，限定词照搬摘要（「摘要说」「在 X 上」「作者认为」）。正文按 2026 年 6 月以前的论文写。
   - 因此和前沿文件 D 表有两处不同：thinking-budget 的 Stepper 最后一步不引用 B1（2612.02436），图注只讲 s1（2501.19393）的机制，B1 的发现写进 `budget-wait` 的答案；hybrid-thinking 的「外部路由」面板照 `ThinkSwitcher`（2505.14183），不照 D 表写的「先打两份草稿」（那是 2026 年的 2606.23181，`DART`，写进 `hybrid-learn` 的答案）。
   - 2604.10739（2026 年 4 月）、2601.04805、2601.05593、2604.01302 早于 2026 年 6 月，可以进正文；本计划把它们放在 stats、keyPoints 或答案里，照年份规则写 `year: 2026`。
3. **对比题：四页各一道，照 6a、6b。** 前沿文件 D 节说只有 Compare 页写对比题，但 6a、6b 在 Explorable、Stepper、静态图的页面上也各写了一道，D 表的题数也是按有对比题算的。这里照 6a、6b：`para-compare`、`hybrid-compare`（这两页是 Compare）、`budget-compare`（Stepper）、`overthink-compare`（Explorable）。题干都以「对照本页「图示」一节，…」开头，只比图里画出来的东西：三个面板的关键路径、总步数、聚合方式和 mask 多挡掉的格子；三个面板谁来决定、不思考那一边的第一格和额外开销；三条 token 序列的思考长度、追加次数和改动的位置；三种长度奖励在初始设置下的分段点和两条线的关系。**要用户在批次审核时确认**：不同意的话，非 Compare 页的两道改成「概念」题（id、题数不变），E2E 里「↑ 回看图示对比」的计数（`.qi__fig`）改成 0。
4. **parallel-thinking 的图（Task 1，`ParallelPanel`）。** 三个面板同一个画板宽度（150）。
   - 投票：3 列，各 4、6、5 步（`par__step`，最长一列带 `path`），每列下面是答案（A、B、A，赢的主色），最下面一个主色的投票框「投票 → A」（`join`）。读数：关键路径 6 步、共 15 步；聚合「投票，A 得 2 票」。
   - fork–join：两个 `Heatmap`，前 7 行 `tone="muted"`、后 2 行（汇总）主色、带 `join`；`null` 是被挡掉的格子。警示色的虚线框 `rect.par__cut`（`cut`，透明填充，整个框都能悬停）圈出分支 B 的 2 行 × 分支 A 的 3 列；下面一行位置编号 `0 1 2 3 4 2 3 5 6`（`g.par__pos`，`path`）。读数：关键路径 7 步、共 9 步；聚合「汇总读全部分支」。
   - 多轮汇总：2 轮 × 3 个候选 × 3 步，中间一列带 `path`，每轮一个主色的汇总框（`join`），第二轮的写「汇总 → 答案」。读数：关键路径 8 步、共 20 步。
   - 维度表 4 列照前沿文件 D 表：KV 是否共享、关键路径（关键列，`path`）、要不要训练、聚合方式（`join`）。第一版单元格太长，余量只有 2px；缩短成现在的样子以后是 90px（见「维度表和公式的余量」）。
5. **hybrid-thinking 的图（Task 3，`HybridPanel`）。** 每个面板上面是题目、做决定的一格（主色，`who`；外部路由的是虚线框），下面分两边：左边思考（第一格、3 步推理、答案），右边不思考（主色的第一格 `skip`：空思考块、`</think>`、不思考模式，然后是答案），右下写「少写 4 格」。读数：谁决定（`who`）、额外开销（`cost`：没有、没有、多一次判断）。没有手撕，key 只连图、读数和维度表（「谁来决定」一列 `who`、「额外开销」一列 `cost`）。做决定的一格第一版写「模型写第一个 token」，放不下，改成「第一个 token」。
6. **thinking-budget 的图（Task 5，`BudgetStepper`）。**
   - 玩具模型 `scriptedThinker([8, 3, 2])`：第一次想 8 个 token 就写结束标记；每被追加一次「Wait」，再想 3 个、2 个。三条：不加预算（8 个，自己结束）、上限 5（5 个，接上 `</think>` 和「Final Answer:」，主色，`cap`）、下限 13（第 8、12 个位置是主色的「Wait」，`wait`，共 15 个，自己结束）。警示色的竖虚线标出上限和下限的位置。
   - 5 步：①只画不加预算的一条；②加上限 5 那条；③下限那条画到第一个「Wait」；④画完；⑤出读数（三行，`cap` 和 `wait` 各连一行）。
   - 解码循环 `budgetForcing(next, maxThink, minThink)` 和 `thinking_budget.py` 的 `budget_forcing` 一样：上限在循环条件里判断，所以上限正好等于模型想写的长度（8）时也算截断，9 才轮到模型自己结束；「Wait」算进思考的长度；下限超过上限时报错。
7. **overthinking 的图（Task 7，`LengthRewardExplorer`，示意）。**
   - 三块从上到下，纵轴都是 −1 到 1，横轴 0 到 24576 个 token。Kimi 只在组内最短到最长之间有定义（两条：答对的从 0.5 直线降到 −0.5；答错的到中点以前是 0，之后和答对的重合），两者相等时只画一个点；L1 两条平行线差 1 分，低于 −1 的部分剪掉（`clipBelow` 按线性插值算交点）；DAPO 一条，0 到 $L_\text{max} - L_\text{cache}$ 不扣，线性扣到 $L_\text{max}$ 时的 −1。
   - 滑块以 512 个 token 为一格：组内最短 0–24（初始 8，即 4096）、组内最长 24–48（初始 32，即 16384）、目标长度 1–47（初始 8）、$\alpha$ 1–10（以 $10^{-4}$ 为单位，初始 3，即 0.0003，照 `L1`）、长度上限 16–48（初始 40，即 20480）、缓冲区 1–16（初始 8，即 4096；后两个照 `DAPO`）。组内最短的上限和组内最长的下限都是 12288，两者只会相等不会交叉。
   - 联动 key：`kimi`、`l1`、`dapo`，每种奖励的线在一个 `g` 里（细线先画一条透明的宽命中线 `lrx__hit`），连读数的一行和代码里算这种奖励的一行。
8. **解法和测试。**
   - `parallel_thinking.py`（Task 2，PyTorch）：`segments`、`fork_join_mask`（`causal & (same_or_prefix | join)`）、`fork_join_positions`（汇总从最长分支走到的位置接着往下，`Multiverse` 的做法）、`masked_attention`（用 `torch.where` 把看不见的格子换成 −inf）。测试 7 个，其中一个改分支 B 的 key 和 value，检查前缀和分支 A 的输出不变、汇总的变了；一个和 `scaled_dot_product_attention(is_causal=True)` 对照。
   - `thinking_budget.py`（Task 6，纯 Python）：`scripted_thinker(segments)`（在 region 外面）、`budget_forcing(next_token, max_think=None, min_think=0)` 返回 `(thinking, waits, tail)`。测试 8 个，其中一个遍历所有上限 1–19 和下限的组合。
   - `overthinking.py`（Task 8，PyTorch）：`kimi_length_reward(lengths, correct)`（一组一样长时返回全 0；答错用 `torch.where(correct, lam, lam.clamp(max=0))`）、`l1_exact_reward(lengths, correct, target, alpha=0.0003)`、`dapo_length_reward(lengths, max_len=20480, cache=4096)`（直接返回 `overlong_penalty`）。测试 7 个，其中一个检查同样长度在不同的组里奖励不同（区分组内归一化和绝对长度惩罚）。
9. **联动 key**（每页里一个 key 只表示一种东西，见下表）。
10. **缩写。** 本计划不登记新缩写，正文用到的全大写词都已登记（`RL`、`SFT`、`GRPO`、`PPO`、`DAPO`、`KV`、`AIME`、`MATH`、`MMLU`、`GSM8K`、`GPQA`、`CoT`、`LLM` 等）。
    - 放进反引号的方法名、模型名：`APR`、`Multiverse`、`ParaThinker`、`Parallel-R1`、`NPR`、`Hogwild!`、`RSA`、`PaCoRe`、`DCR`、`HMMT`、`AdaptThink`、`Thinkless`、`ThinkSwitcher`、`NoThinking`、`DART`、`gpt-oss`、`AMC 2023`、`L1`、`L1-Exact`、`L1-Max`、`Elastic Reasoning`、`BudgetThinker`、`DeepScaleR-1.5B-Preview`、`Gemini 2.0 Flash Thinking`、`o1-preview`、`GPT-4o`、`DEER`、`TIP`、`ALP`、`DLER`、`TokenSkip`、`CoT-Valve`、`QLPO`、`o1`、`Qwen2.5-32B-Instruct`、`Qwen3-8B` 等。Qwen3、Kimi k1.5、s1、DeepSeek-R1 当论文名直接写（6a、6b 的先例）。
    - 正文里不写：`TTS`、`LRM`、`OPD`、`SC`、`BoN`（前沿文件 D 节），也不写 `STEM`（写「理工类」「理工科子集」）、`OSS`、`SGLang`、`AR`（写「自回归」）、`MATH500`（写 MATH-500）。
    - stats 的 label 不放模型名（overthinking 写「长推理模型」，不写 `o1`）。
11. **`related`（6c 做完以后）。**
    - 新页面：parallel-thinking `[self-consistency, test-time-scaling]`；hybrid-thinking `[r1-style-rl, thinking-budget, overthinking]`；thinking-budget `[test-time-scaling, hybrid-thinking, overthinking]`；overthinking `[thinking-budget, hybrid-thinking, r1-style-rl, loss-aggregation]`。都照前沿文件 D 节的建议。
    - 已有页面：self-consistency 加 `parallel-thinking`（4 个）；test-time-scaling 加 `parallel-thinking`、`thinking-budget`（5 个，reasoning 模块里最多的）；r1-style-rl 加 `hybrid-thinking`、`overthinking`（4 个）；loss-aggregation 加 `overthinking`（3 个）。
    - 不加的：grpo-variants（6 个，前沿文件 D 节：DAPO 一节只加一句指向 thinking-budget，不改 `related`）、cot-faithfulness（只把占位句换成指向 overthinking 的句子，`related` 不变）。rlvr、ppo-dpo-grpo 已经 8 个（上限），本计划不碰。没有页面超过 8 个。
12. **指向（已有页面里的纯文字换成句子）。** test-time-scaling 的「直觉」两条（顺序 → thinking-budget 是 6a 的待办；并行 → parallel-thinking 是本计划加的，和它对称）；r1-style-rl 的 `r1-aha` 两处（2611.26172 那一句后面加一句指向 thinking-budget，6b 的可选待办；「Reasoning 模块之后讲过度思考时再展开。」→ overthinking，6b 的待办）；cot-faithfulness 的 `faith-monitor` 一处（同一句占位 → overthinking，6b 的待办）；grpo-variants 的 `grpo-dapo` 一句（DAPO 超长惩罚之后指向 thinking-budget，前沿文件 D 节）；Task 4 写的 hybrid-thinking 在 Task 6 的 `hybrid-switch` 里加一条指向 thinking-budget（Qwen3 的思考预算建立在模式融合上）。只有新页面写 `updated: 2026-12-16`；被改的已有页面保留原来的 `updated`。
13. **指向别的模块的页面只写纯文字。** 本计划的新页面没有链接到还不存在的模块（inference、interpretability-safety、architectures、agent-rag、sft-peft、evaluation、multimodal）：并行解码的 KV 复用、多模态基准上的过度思考都只写事实，不写「见某模块」。
14. **只读了摘要的论文和 2026 年 6 月以后的论文。** 本计划读了原文核对的是 2026 年 6 月以前的论文（见「核对过的数字」）；2026 年 6 月以后的只用了 arXiv 摘要和前沿文件，措辞照摘要，限定词照搬（「摘要说」「在 X 上」「作者认为」）。论文的推测写「认为」「推测」。

### 联动 key

| 页面 | key | 图里 | 代码里（`@hl` 行） |
|---|---|---|---|
| parallel-thinking | `cut` | fork–join 面板里警示色的虚线框（分支 B 看不见分支 A 的一块） | `fork_join_mask` 里 `same_or_prefix = (k == -1) \| (q == k)` |
| | `join` | 投票框、两个汇总框、fork–join 汇总两行的 17 格、三个面板读数的第二行、维度表「聚合方式」一列 | `fork_join_mask` 里 `join = q == len(branch_lens)` |
| | `path` | 关键路径上的步骤、fork–join 的位置编号、三个面板读数的第一行、维度表「关键路径」一列 | 无 |
| hybrid-thinking | `who` | 做决定的一格、读数的第一行、维度表「谁来决定」一列 | 无（本页没有手撕） |
| | `skip` | 不思考那一边的第一格 | 无 |
| | `cost` | 读数的第二行、维度表「额外开销」一列 | 无 |
| thinking-budget | `wait` | 两个「Wait」、读数里下限那一行 | `budget_forcing` 里 `thinking.append(WAIT)` |
| | `cap` | 被强制接上的 `</think>` 和「Final Answer:」、读数里上限那一行 | `return thinking, waits, [END, ANSWER_PREFIX]` |
| overthinking | `kimi` | Kimi 的两条线、读数的第一行 | `kimi_length_reward` 里 `torch.where(correct, lam, lam.clamp(max=0))` |
| | `l1` | L1 的两条线、读数的第二行 | `l1_exact_reward` 的 return |
| | `dapo` | DAPO 的线、读数的第三行 | `dapo_length_reward` 的 return |

### 核对过的数字

标「全文」的是计划作者从 arXiv 取原文（HTML 或 PDF 转的文字）、读了对应小节核对的，括号里是读的版本（arXiv 的 HTML 默认给最新版）；标「摘要」的只读了 arXiv 摘要；标「前沿」的只来自 `.superpowers/sdd/phase2-batch3-frontier.md`。计划作者演练途中机器重启过一次，第一批取来的原文丢了；Task 1–6 的数字是重启前核对的（记录在计划作者的笔记里），Task 7–8 的数字是重启后重新取原文核对的。**事实核对时请重新读一遍标「全文」的小节**，尤其是「最需要核对的事实」（「6c 决定」里列出）。

**版本（「6b 审核后确认的事实」）：** 计划作者取了这 33 篇 2026 年 6 月以前的论文的 arXiv 页面，有多个版本的 20 篇又取了 v1 的摘要比对。摘要里的数字或说法在版本之间不同的只有两篇，页面里每处都标了版本：`DEER`（2504.15895）v1 是 DeepSeek 系列、4 个基准上缩短 31%–43%、准确率高 1.7%–5.7%，v3 是 10 个基准、11 个模型上 19.1%–80.1%、0.3%–5.0%（页面用 v3，答案里注出 v1）；2504.05185 的 v3 才把变长归到答错的回答上（页面用 v3）。`RSA`（2509.26626）v2 的摘要多了 ARC-AGI-2 的一句，页面没用。其余 18 篇摘要里的数字一致；正文里的数字读的是下面括号里的版本。

- **parallel-thinking**
  - 2504.15466（全文，v2）：`spawn()`、`join()`；从头训练 228M 的模型；Countdown；符号求解器生成 50 万条轨迹 SFT，再 GRPO；上下文 4k 时 83.4% 对 60.0%。
  - 2506.09991（全文，v2）：Map、Process、Reduce；各路径从同一个位置编号开始，汇总取最大值；`Qwen2.5-32B-Instruct` 上 1K 条数据 SFT，AIME 2024 上 53.8 对 54.6；平均并行度 1.15–1.18，平均提速 18.5%。
  - 2509.04475（全文 + 摘要，v1）：Tunnel Vision；路径共用位置编号、另加可学习的路径嵌入；汇总读各路径的 KV cache；8 条路径时 1.5B、7B 平均比串行高 12.3%、7.5%（摘要）。
  - 2509.07980（摘要）：比串行 RL 高 8.4%，前期探索、后期多角度验证。2512.07461（摘要）：`Qwen3-4B` 上最多提高 24.5%、最多快 4.6x。2504.06261（摘要）：共用注意力缓存。2509.26626（摘要）。2601.05593（摘要）：8B 模型 `HMMT` 2025 上 94.5%，约两百万 token。2604.01302（摘要）：16 个线程 × 16 轮，平均每道题 760 万 token，pass@1 追平 RL 模型的 pass@16。
  - 2026 年 6 月以后（摘要）：2608.15303（AIME 2024 93.3%、AIME 2025 92.0%，平均算力少约 27%，摘要没写模型）、2611.02104（LoRA，最多高 20 个百分点）。
- **hybrid-thinking**
  - 2505.09388（全文 v1，§4.3、表 22）：思考模式融合在推理 RL 之后继续 SFT；`/think`、`/no_think`；不思考的样本保留空思考块；多轮对话按最后一个标记；32B 按标记切换的准确率 88.7 → 98.9，AIME 2024 的思考模式 83.8 → 81.9 → 81.4；「We conjecture this degradation is due to the model being trained on a broader range of general tasks」。
  - 2505.13417（全文，v1）：优势 $\delta \cdot \mathbf{1}(y_1 = e) + R - \bar R_\text{ref}$；$\delta = 0.05$；重要性采样一半以 `</think>` 开头；1.5B 平均长度少 53%、准确率高 2.4 个百分点；隐式思考 7B 0.9% → 4.2%，1.5B 没有变多。
  - 2505.13379（全文，v2；底座 `DeepSeek-R1-Distill-Qwen-1.5B`，重启后重新核对）：`<short>`、`<think>`；奖励 1、$1 - \gamma$、−1；普通 GRPO 里控制 token 的权重 $1/(T+1)$，长回答 120 步内降到 10 条以下；分开归一化，$\alpha = 1/1000$；长推理减少 50%–90%（摘要）。
  - 2504.09858（全文，v1）：`DeepSeek-R1-Distill-Qwen-32B`，7 个数据集，700 个 token 时 `AMC 2023` 51.3 对 28.9。2505.14183（摘要）：20%–30%。2508.10925（全文，v1）：「Reasoning: low」，没有对 CoT 直接施加优化压力。2601.04805（摘要）：约 50%。
  - 2026 年 6 月以后（摘要）：2606.23181、2607.02770、2608.20256、2609.28682、2610.11765、2610.14270、2611.32131。
- **thinking-budget**
  - 2501.19393（全文 v3，§3、§5、表 3）：上限「appending the end-of-thinking token delimiter and optionally "Final Answer:"」；下限「suppress the generation of the end-of-thinking token delimiter and optionally append the string "Wait"」；AIME 2024 50% → 57%；追加多了平掉（flatten out）、太频繁会陷入 repetitive loops；s1K 从 16 个来源的 59,029 道里选 1,000 道，推理来自 `Gemini 2.0 Flash Thinking`；`Qwen2.5-32B-Instruct`，16 块 H100 训 26 分钟；budget forcing 的控制 100%；竞赛数学上比 `o1-preview` 最多高 27%。
  - 2503.04697（全文，v2；「up to 100% relative and 20% absolute」v2 的正文里还在，摘要里删了，重启后重新核对）：「Think for N tokens.」；N 从 U(100, 4000) 抽；$\alpha = 0.0003$；底座 `DeepScaleR-1.5B-Preview`；比 S1 最多高 100%（相对）、20%（绝对）；「1.5B L1 model surpasses GPT-4o at equal reasoning lengths」。
  - 2505.05315（全文，v2）：思考和作答两段预算；训练时截断；不设预算时 AIME 2024 上 token 少 32.1%。2506.13752（摘要）：Gamma 分布，最多高 26%，63% 的 token。2508.17196（摘要）：控制 token，SFT 再课程式 RL。2505.09388 §4.3：思考预算是融合以后自然出现的。
  - 2026 年 6 月以后（摘要）：2612.02436（B1：+0.67 个百分点、95% 置信区间 [−0.67, +2.00]、思考 token 多 28%、2000 个 token 处截断损失 10.8、30 道里 2 道、$p = 0.50$、42 组比较、6 个模型 +1.24、「Our pipeline does not reproduce the published s1-32B baseline」）、2611.26172（B2：budget internalization；三个小模型；强 KL、少截断；强制作答；在人为截断的轨迹上 SFT 能复现）。
- **overthinking**
  - 2412.21187（全文 v2，§1、§2；三个测试集 ASDIV、GSM8K、MATH500，模型 `QwQ-32B-Preview` 和 DeepSeek-R1）：「On average, o1-like models consumed 1,953% more tokens than conventional models to reach the same answer」；13 个解答；「In more than 92% of cases, the initial round of solutions produces the correct answer」。
  - 2501.18585（全文 v2，§2、§3.1；MATH500、GPQA Diamond、AIME 2024，`QwQ-32B-Preview` 和 DeepSeek-R1-671B）：错的比对的多用 225% 的 token、换思路频繁 418%；「over 70% of incorrect responses contain at least one correct thought」；`TIP` 在思路开头 $\beta$ 个位置内把换思路 token 的 logit 减去 $\alpha$。
  - 2504.15895（全文 v3，§3.2、§4）：转折处（「Wait」或按熵）换成「final answer」引出试探答案；置信度是每个 token 最大概率的平均；阈值 $\lambda = 0.95$；不够就撤回、沿原路接着想；11 个模型，缩短 19.1%–80.1%，准确率高 0.3%–5.0%。
  - 2501.12599（全文 v4，§2.3.3）：$\lambda = 0.5 - \frac{\text{len}(i) - \text{min\_len}}{\text{max\_len} - \text{min\_len}}$；答对 $\lambda$、答错 $\min(0, \lambda)$；max = min 时全为 0；「added to the original reward with a weighting parameter」；先不加、之后固定（warm up）。
  - 2504.05185（全文 v3，摘要、表 2）：答错的回答推着策略变长；两阶段 RL；R1 1.5B 只在 8 道 MATH 题上用 PPO；四个基准平均长度 6848 → 3119；MATH-500 84.2 → 81.0；MMLU 理工科子集 40.6 → 53.1。
  - 2506.05256（全文 v2，摘要、§4）：按解出率调惩罚；`DeepScaleR-1.5B` 平均 token 少 50%；$\beta = 10^{-7}$。2510.15110（全文 v1，摘要、表 1）：截断式长度惩罚 + batch 级奖励归一化、更高 clip 上界、动态采样；DeepSeek-R1-7B 平均长度 7747 → `DLER-R1-7B` 2405（−69%），各基准准确率都提高。2502.12067（全文 v3，摘要）：313 → 181、降不到 0.4%。2502.09601（全文 v1，摘要）：`QwQ-32B-Preview` 741 → 225、95.07% → 94.92%。2604.10739（摘要）。2503.14476（DAPO 式 13，5c 已核对）。
  - 2026 年 6 月以后（摘要）：2606.02835（多模态，最多高 21%，提前停止减少多余推理最多 50%）、2606.30852（4 个模型 5 个基准；5% 风险目标；10.4–17.0 个百分点；2.4–2.9 个点；18/44）、2607.21793（1.5B–32B，30%–70%）、2609.09989（3,520 种规则、三条标准、`DEER` 通过、省 32% 时 9 次里 1 次）、2609.31619（600 道题、最多 25%）。

### 维度表和公式的余量

计划作者在演练树上（`cfde06a` 加 Task 1–8 的提交）用 `npx astro preview --port 4396 --host 127.0.0.1` 量过（执行时换成 4399）；表格余量是 1280 宽时表格容器宽减去表格按 `max-content` 排开的宽度，公式余量是每个 `.katex-display` 的 `clientWidth` 减去 `.katex-html > .katex-base` 的总宽，答案全部展开：

| 页面 | 表格余量（1280） | display 公式 | 最小余量 1280 / 390 | 390 页面横向溢出 | 390 会滚动的公式 |
|---|---|---|---|---|---|
| parallel-thinking | 90px | 2 | 524 / 114px | 0 | 无 |
| hybrid-thinking | 210px | 4 | 443 / 33px | 0 | 无 |
| thinking-budget | 没有表格 | 2 | 441 / 31px | 0 | 无 |
| overthinking | 没有表格 | 2 | 475 / 65px | 0 | 无 |
| self-consistency | 没有表格 | 7 | 439 / 29px | 0 | 无 |
| test-time-scaling | 156px | 7 | 452 / 42px | 0 | 无 |
| r1-style-rl | 没有表格 | 5 | 425 / 15px | 0 | 无 |
| cot-faithfulness | 没有表格 | 2 | 426 / 16px | 0 | 无 |
| grpo-variants | 94px | 6 | 125 / −285px | 0 | 5 个（5c 的推导，本计划只改 `grpo-dapo` 答案里的一句文字，不动公式） |
| loss-aggregation | 没有表格 | 3 | 506 / 96px | 0 | 无 |

1280 上没有被截断的公式；没有 `\qquad`。overthinking 的 DAPO 分段式最初在 390 上比容器宽 1.2px（滚动检查不到 2px 没报出来），中间一行改成 `\dfrac` 以后余量 65px，计划里已经是改过的写法。答案里的 display 只有 `hybrid-route-calc` 的一行算式，是短的；其余都是行内式。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/parallel-thinking.spec.ts`。4399 是 6a、6b 执行时用的端口；控制方指定别的端口时，全文的 4399 一起换（计划作者演练时用的是 4396）。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。停服务只停自己开的，按 `lsof` 查到的 PID 停。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py` → `npm run build` → E2E 全量 → 题数和措辞的 `grep`。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 2–3 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto` 或点击上超时；单独重跑那个 spec 能过的，不算失败。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/6c-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/6c-logs`），不要只放在 `/tmp`（「6b 审核后确认的事实」：2026-12-16 的重启清空过 `/tmp`）。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/reasoning/test_parallel_thinking.py`。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。加 `-o addopts=` 能看到失败的测试名。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 `git checkout` / `git restore`**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/6c-logs/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - PyTorch 里的 mask 用 `torch.where` 选，不乘布尔值（「5d 审核后确认的事实」）：`masked_attention` 和 `kimi_length_reward` 都这样写。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/parallel-panels`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法按模块名 import：`from grpo_variants import overlong_penalty`（`pytest.ini` 的 `pythonpath` 保证找得到），测试按文件名 import 同目录的解法（`from overthinking import …`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-16`；不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`（hybrid-thinking 没有手撕），按这个顺序。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`para-`、`hybrid-`、`budget-`、`overthink-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 「对比」题只写本页图示里真的画出来的对比，题干以「对照本页「图示」一节，…」开头：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`2601.04805` 是 2026，`2412.21187` 是 2024）；没有 arXiv 编号的不进 `papers`。
  - **2026 年 6 月以后的论文（D36）：** 事实只能来自前沿文件或 arXiv 原文（本计划只用了摘要），而且只放进题目的答案，写成「2026 年的 2612.02436」；不进 keyPoints、stats、summary、正文的 `Callout`、「直觉」「推导」、图注和图里的文字。只在一个设置里测过的结论，写明设置（「在 X 上」），限定词照搬原文；论文的推测写「推测」「认为」。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 label 和题目都要算。本计划不登记新缩写（Design decision 10）。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」，不写「缩小 x 倍」「少 x 倍」「缩短 x 倍」（hybrid-thinking 写「用量乘上 $1980 / 4000 \approx 0.5$」）；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`fork_join_mask`、`overlong_penalty`）。
  - 「6a 审核后确认的事实」（6b 起照用）：
    - 同一道题、同一个模型的温度采样是独立同分布的；说「错误相关」时指的是成功率随题目变化。不要写「各次采样不独立」。
    - 给写作者看的话不要漏进页面：「窗口内」「带作者的限定」这一类。每个页面任务的完整检查里有一条 `grep`。
    - 限定词要同步：答案里带了限定（「摘要说」「在 X 上」「论文说」「作者认为」），keyPoints、summary、推导里的同一个说法也要带上。本计划已经对过一遍，照抄即可；执行时改了某处的说法，要 grep 同一篇论文在页面里的其他位置。
    - 注释跟着正文改：正文删掉的说法，解法里的 ⚠️/💡 注释也要一起删。
  - 「6b 审核后确认的事实」（6c 起照用），本计划的内容已经按这些写好：
    - 2026 年 6 月以后的论文 id 也不进图注和图里的字，哪怕只是一句「不是 X 的做法」（D39，和 D36 一起）。
    - 一篇论文有多个版本、数字或说法不同时，每处都标版本。本计划用到的数字在计划作者核对的版本里一致（见「核对过的数字」）；执行时改用别的版本的数字，要标出版本。
    - 只在一个设置里测过的结论，keyPoints 和 stats 的 label 也写设置（模型规模、基准），例如「1.5B 蒸馏模型在 Minerva Algebra、MATH-500、GSM8K 等基准上」。
    - 页面里按 id 引用的论文都进 `papers`（Task 2、4、6、8 的完整检查里有一条命令核对）。
    - 公式记号全页一致：overthinking 的长度都记作 $\ell$（引用 `L1` 时也是），thinking-budget 的实际长度沿用 `L1` 的 $n_y$，和解码时的思考长度 $\ell$ 分开写明。
    - Python 和 TS 的孪生实现（fork–join 的 mask 和位置编号、budget forcing 的循环、三种长度奖励）两边都有能区分方案的测试：每个「确认测试抓得住典型的错误」一步写了另一边对应的那个错误。
    - 人工看一遍要做全四种（1280 / 390 × 亮 / 暗）加悬停；悬停细线时对准透明命中路径上的点，不要对准 `g` 的包围盒中心。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「并行思考：从独立采样到原生并行推理」「思考 / 不思考混合模式与推理强度」「Thinking budget：预算控制与 budget forcing」「过度思考、提前退出与长度压缩」「Self-consistency 与投票聚合」「Test-time compute scaling：顺序、并行与搜索」「R1 式 RL：推理模型是怎么训出来的」「CoT 忠实性与可监控性」「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」「token 级与序列级 loss 聚合」。
  - 指向还不存在的模块的页面只写纯文字，不加链接（Design decision 13）。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出，在 1280 宽下检查维度表。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行，拆开写（或用 `aligned` 一行一个）；答案里的公式要短；公式里的中文 `\text{…}` 也算宽度（hybrid-thinking 的 `AdaptThink` 优势第一版在 390 宽下滚动 1px，去掉 $(x, y)$ 以后不滚了）。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里公式以外不要写 `{`、`}`。`ComparePanel` 的 `note`、`from` 是纯文字，反引号会原样显示，不要在里面写反引号，也不要写 `</think>`。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`；主色方块上的字用 `--on-accent`（`Block` 的通用规则；BudgetStepper 的主色格里的字也是这一组）。不要把字写在 `--warn` 的填充上（本计划的警示色只用在描边和字上：`par__cut` 的虚线框、`bfs__mark` 的竖线和字）。本计划没有新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`par__`（Task 1）、`hyb__`（Task 3）、`bfs__`（Task 5）、`lrx__`（Task 7）。
  - HTML 元素（读数的行）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - 带 `data-hl` 的细线（overthinking 的曲线）在同一个 `g` 里先画一条同样路径的透明宽线（`lrx__hit`，`stroke: transparent; stroke-width: 10px`，`[data-hl-on]` 下也保持透明），不然鼠标几乎悬停不到（6a 修正的 `bbm__backhit`）。parallel-thinking 的虚线框 `par__cut` 用透明填充，整个框都能悬停。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点（组件已经这样写了，单元测试都断言没有 `<!-- -->`）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试（fork–join 的汇总起点按总长度算、上限用 `<=`、Kimi 的答错不截到 0、按最长长度归一化……）。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6、8 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落、答案里的一句）。
  - 代码块末尾的换行只是排版，不算在原文里；原文是一整句时，替换只换这一句。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。
  - 原文是 6c 之前就有的那些，对不上时按「依赖 6a、6b 的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`reasoning/parallel-thinking/`）。
- **分支与提交：** 在 `plan-6c-thinking-control` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`；`node_modules` 可能是符号链接）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/parallel-panels.ts`、`src/components/viz/ParallelPanel.tsx`、`tests/unit/parallel-panels.test.tsx`（新） | parallel-thinking 的 Compare 面板 | 1 |
| `src/styles/viz.css`（末尾追加） | `par__`、`hyb__`、`bfs__`、`lrx__` 各一节 | 1、3、5、7 |
| `solutions/reasoning/parallel_thinking.py` + `test_parallel_thinking.py`（新） | fork–join 的标段、mask、位置编号、按 mask 的注意力 | 2 |
| `src/content/topics/reasoning/parallel-thinking.mdx`（新） | 知识点内容 | 2 |
| `src/lib/hybrid-panels.ts`、`src/components/viz/HybridPanel.tsx`、`tests/unit/hybrid-panels.test.tsx`（新） | hybrid-thinking 的 Compare 面板 | 3 |
| `src/content/topics/reasoning/hybrid-thinking.mdx`（新；Task 6 改 `related` 和 `hybrid-switch` 的一句，Task 8 改 `related`） | 知识点内容 | 4 |
| `src/lib/budget-forcing.ts`、`src/components/viz/BudgetStepper.tsx`、`tests/unit/budget-forcing.test.tsx`（新） | thinking-budget 的 Stepper | 5 |
| `solutions/reasoning/thinking_budget.py` + `test_thinking_budget.py`（新） | budget forcing 的解码循环 | 6 |
| `src/content/topics/reasoning/thinking-budget.mdx`（新；Task 8 改 `related`） | 知识点内容 | 6 |
| `src/lib/length-rewards.ts`、`src/components/viz/LengthRewardExplorer.tsx`、`tests/unit/length-rewards.test.tsx`（新） | overthinking 的可调图 | 7 |
| `solutions/reasoning/overthinking.py` + `test_overthinking.py`（新） | 三种长度奖励（PyTorch） | 8 |
| `src/content/topics/reasoning/overthinking.mdx`（新） | 知识点内容 | 8 |
| `src/content/topics/reasoning/self-consistency.mdx`（改） | `related` | 2 |
| `src/content/topics/reasoning/test-time-scaling.mdx`（改） | `related` 加两个、「直觉」两句指向 | 2、6 |
| `src/content/topics/reasoning/r1-style-rl.mdx`（改） | `related` 加两个、`r1-aha` 两处指向 | 4、6、8 |
| `src/content/topics/reasoning/cot-faithfulness.mdx`（改） | `faith-monitor` 的占位句 | 8 |
| `src/content/topics/alignment-rl/grpo-variants.mdx`（改） | `grpo-dapo` 加一句 | 6 |
| `src/content/topics/alignment-rl/loss-aggregation.mdx`（改） | `related` | 8 |
| `tests/e2e/parallel-thinking.spec.ts`、`hybrid-thinking.spec.ts`、`thinking-budget.spec.ts`、`overthinking.spec.ts`（新） | 每个新知识点的 E2E，也查已有页面的指向 | 2、4、6、8 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–8 |

## 预期的数字

**基线：** 计划作者在 `plan-6b-trained-reasoning` 的 `cfde06a`（6b 的 8 个任务、审核修正和终审修正都做完）的副本上逐个任务演练过。那里的数字是 Vitest 70 个文件 484 个测试、pytest 287、46 页、E2E `565 passed`、`11 skipped`、题库 191 道（概念 60、对比 34、计算 32、开放 36、手撕 29），和「6b 决定」里写的一致。

> 6b 合并时如果测试的个数和上面不同（例如之后的审核修正加了测试），下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（6b 终态） | 70 / 484 | 287 | 46 | 565 / 11 | 191 | — |
| Task 1 | 71 / 491 | 287 | 46 | 565 / 11 | 191 | `parallel-panels.test.tsx` 7 个 |
| Task 2 | 71 / 491 | 294 | 47 | 579 / 11 | 195 | `test_parallel_thinking.py` 7 个；`parallel-thinking.spec.ts` 6 个 × 2 个项目 + samples 2 个 |
| Task 3 | 72 / 496 | 294 | 47 | 579 / 11 | 195 | `hybrid-panels.test.tsx` 5 个 |
| Task 4 | 72 / 496 | 294 | 48 | 593 / 11 | 200 | `hybrid-thinking.spec.ts` 6 × 2 + 2 |
| Task 5 | 73 / 505 | 294 | 48 | 593 / 11 | 200 | `budget-forcing.test.tsx` 9 个 |
| Task 6 | 73 / 505 | 302 | 49 | 607 / 11 | 205 | `test_thinking_budget.py` 8 个；`thinking-budget.spec.ts` 6 × 2 + 2 |
| Task 7 | 74 / 514 | 302 | 49 | 607 / 11 | 205 | `length-rewards.test.tsx` 9 个 |
| Task 8 | 74 / 514 | 309 | 50 | 621 / 11 | 210 | `test_overthinking.py` 7 个；`overthinking.spec.ts` 6 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。

**站点级的数字：**
- 题库：Task 2 后 195 道（概念 61、对比 35、计算 32、开放 37、手撕 30），Task 4 后 200 道（62、36、33、39、30），Task 6 后 205 道（63、37、33、41、31），Task 8 后 210 道（概念 64、对比 38、计算 33、开放 43、手撕 32）。6c 加了 19 道：parallel-thinking 4（概念 1、对比 1、开放 1、手撕 1）、hybrid-thinking 5（概念 1、开放 2、对比 1、计算 1）、thinking-budget 5（概念 1、对比 1、开放 2、手撕 1）、overthinking 5（概念 1、对比 1、开放 2、手撕 1）。
- 首页卡片：Reasoning 从「8 个知识点 · 43 题」到 Task 2 后「9 · 47」、Task 4 后「10 · 52」、Task 6 后「11 · 57」、Task 8 后「12 个知识点 · 62 题」；手撕代码多 3 个知识点、3 题（hybrid-thinking 没有手撕）；其他模块不变。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6、8 的完整检查用 `grep` 核对一次题数。

---

## Tasks

### Task 1: parallel-thinking 的图（`ParallelPanel`）

**推荐模型：** standard（几何和数据照抄；mask 的计数要对）

**Files:**
- Create: `src/lib/parallel-panels.ts`、`src/components/viz/ParallelPanel.tsx`、`tests/unit/parallel-panels.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `par__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Block`、`Board`、`Heatmap`（`src/components/viz/primitives/`；`Heatmap` 的 `values` 里 `null` 是被 mask 的格子，画成 `rect.viz-heat__cell--masked`，普通格子是 `rect.viz-heat__cell[data-i][data-j][data-w]`，`hl` 写在普通格子上）。
- Produces：
  - `src/lib/parallel-panels.ts`：`ParKind = 'vote' | 'forkjoin' | 'rounds'`；`fjSegments()`、`fjMask()`、`fjPositions()`（默认前缀 2、分支 `[3, 2]`、汇总 2，和 Task 2 的 Python 一样）；`criticalPath(kind)`、`totalSteps(kind)`（6/15、7/9、8/20）；`voteWinner()`。
  - `src/components/viz/ParallelPanel.tsx`：默认导出 `ParallelPanel({ kind })`，静态（不加 `client:`）。根元素 `div.par[data-par]`；读数 `p.par__row[data-hl="path"]` 里 `b[data-v="path"]`、`b[data-v="total"]`，`p.par__row[data-hl="join"]` 里 `b[data-v="join"]`。
  - 联动 key：`path`（关键路径上的步骤、fork–join 的位置编号 `g.par__pos`、第一行读数）、`join`（投票框和汇总框 `.par__agg`、fork–join 汇总两行的 mask 格子、第二行读数）、`cut`（fork–join 里 `rect.par__cut`）。Task 2 的维度表和代码用同样的 key。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/parallel-panels.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ParallelPanel from '../../src/components/viz/ParallelPanel';
import { criticalPath, fjMask, fjPositions, fjSegments, MASK_SIZE, PAR, PAR_SPAN, parH, parY, POS_Y, synthRow, totalSteps, VOTE_ROW, voteWinner } from '../../src/lib/parallel-panels';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('parallel-panels data', () => {
  it('fork–join: branches see the prefix and themselves, never each other; the join sees everything before it; nothing sees the future', () => {
    expect(fjSegments()).toEqual([-1, -1, 0, 0, 0, 1, 1, 2, 2]);
    const m = fjMask();
    const seg = fjSegments();
    for (let i = 0; i < 9; i++)
      for (let j = 0; j < 9; j++) {
        if (j > i) expect(m[i][j]).toBe(false);
        else if (seg[i] === 2 || seg[j] === -1 || seg[i] === seg[j]) expect(m[i][j]).toBe(true);
        else expect(m[i][j]).toBe(false);
      }
    // 分支 B 的两行看不见分支 A 的三列：这 6 格是 fork–join 比普通因果 mask 多挡掉的
    let extra = 0;
    for (let i = 0; i < 9; i++) for (let j = 0; j <= i; j++) if (!m[i][j]) extra++;
    expect(extra).toBe(6);
    // 只有一个分支时就是普通的因果 mask
    const one = fjMask(2, [3], 2);
    one.forEach((row, i) => row.forEach((v, j) => expect(v).toBe(j <= i)));
  });
  it('fork–join positions: both branches start right after the prefix, the join continues from the longest branch', () => {
    expect(fjPositions()).toEqual([0, 1, 2, 3, 4, 2, 3, 5, 6]);
    expect(fjPositions(1, [2, 4], 1)).toEqual([0, 1, 2, 1, 2, 3, 4, 5]);
  });
  it('critical path and total steps: vote 6 of 15, fork–join 7 of 9, two rounds 8 of 20; the vote picks A with 2 votes', () => {
    expect([criticalPath('vote'), totalSteps('vote')]).toEqual([6, 15]);
    expect([criticalPath('forkjoin'), totalSteps('forkjoin')]).toEqual([7, 9]);
    expect([criticalPath('rounds'), totalSteps('rounds')]).toEqual([8, 20]);
    expect(voteWinner()).toEqual({ answer: 'A', votes: 2 });
    expect(voteWinner(['C', 'D', 'D'])).toEqual({ answer: 'D', votes: 2 });
    // fork–join 的关键路径就是最后一个位置编号 + 1
    expect(Math.max(...fjPositions()) + 1).toBe(criticalPath('forkjoin'));
  });
  it('the chains, the mask and the position row fit in their boards', () => {
    expect(PAR.X0 + PAR_SPAN + PAR.X0).toBe(PAR.W);
    expect(parY(VOTE_ROW) + PAR.NODE_H + 2).toBeLessThanOrEqual(parH('vote'));
    expect(parY(synthRow(1)) + PAR.NODE_H + 2).toBeLessThanOrEqual(parH('rounds'));
    expect(PAR.MX + MASK_SIZE).toBeLessThanOrEqual(PAR.W - 20);
    expect(POS_Y + 6).toBeLessThanOrEqual(parH('forkjoin'));
  });
});

describe('ParallelPanel', () => {
  it('vote: three chains of 4, 6 and 5 steps, answers A B A, one vote box; the longest chain is the critical path', () => {
    const out = renderToStaticMarkup(<ParallelPanel kind="vote" />);
    expect(out).toContain('<div class="par" data-par="vote">');
    expect(count(out, /class="viz-block viz-tone-muted par__step"/g)).toBe(15);
    expect(count(out, /class="viz-block viz-tone-muted par__step" data-hl="path"/g)).toBe(6);
    expect(count(out, /class="par__ans par__ans--win"/g)).toBe(2);
    expect(count(out, /class="par__ans"/g)).toBe(1);
    expect(out).toContain('<g class="viz-block viz-tone-accent par__agg" data-hl="join">');
    expect(out).toContain('>投票 → A</text>');
    expect(out).toContain('<p class="par__row" data-hl="path">关键路径 <b data-v="path">6</b> 步，共 <b data-v="total">15</b> 步</p>');
    expect(out).toContain('<p class="par__row" data-hl="join">聚合：<b data-v="join">投票，A 得 2 票</b></p>');
    expect(out).not.toContain('viz-heat');
    expect(out).not.toContain('<!-- -->');
  });
  it('fork–join: a 9 × 9 mask whose join rows carry the join key, a cut outline around the B-rows × A-columns block, and the position row', () => {
    const out = renderToStaticMarkup(<ParallelPanel kind="forkjoin" />);
    expect(count(out, /class="viz-heat__cell"/g) + count(out, /class="viz-heat__cell viz-heat__cell--masked"/g)).toBe(81);
    // 下三角（含对角线）45 格，减去分支 B 看不见分支 A 的 6 格；汇总的两行看得见 8 + 9 格
    expect(count(out, /class="viz-heat__cell" data-i/g)).toBe(39);
    expect(count(out, /class="viz-heat__cell" data-i="\d" data-j="\d" data-w="0.75" [^>]*data-hl="join"/g)).toBe(17);
    expect(count(out, /<rect class="par__cut" data-hl="cut"/g)).toBe(1);
    expect(out).toMatch(/<g class="par__pos" data-hl="path"><text class="par__poslabel"[^>]*>位置<\/text>(<text class="par__posnum"[^>]*>\d<\/text>){9}<\/g>/);
    const nums = [...out.matchAll(/class="par__posnum"[^>]*>(\d)</g)].map((m) => Number(m[1]));
    expect(nums).toEqual([0, 1, 2, 3, 4, 2, 3, 5, 6]);
    expect(out).toContain('<b data-v="path">7</b> 步，共 <b data-v="total">9</b> 步');
    expect(out).toContain('<b data-v="join">汇总读全部分支</b>');
    expect(out).not.toContain('par__agg');
    expect(out).not.toContain('<!-- -->');
  });
  it('rounds: two rounds of three 3-step candidates, each closed by a synthesis box', () => {
    const out = renderToStaticMarkup(<ParallelPanel kind="rounds" />);
    expect(count(out, /class="viz-block viz-tone-muted par__step"/g)).toBe(18);
    expect(count(out, /class="viz-block viz-tone-muted par__step" data-hl="path"/g)).toBe(6);
    expect(count(out, /<g class="viz-block viz-tone-accent par__agg" data-hl="join">/g)).toBe(2);
    expect(out).toContain('>汇总</text>');
    expect(out).toContain('>汇总 → 答案</text>');
    expect(out).toContain('<b data-v="path">8</b> 步，共 <b data-v="total">20</b> 步');
    expect(out).toContain('<b data-v="join">每轮汇总全部候选</b>');
    expect(out).not.toContain('par__cut');
    expect(out).not.toContain('<!-- -->');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/parallel-panels.test.tsx`
Expected：FAIL，报 `Failed to resolve import "../../src/components/viz/ParallelPanel"`（文件还不存在）。

- [ ] **Step 3: 实现数据和几何**

新建 `src/lib/parallel-panels.ts`：

```ts
/**
 * parallel-thinking「图示」：几条推理同时走的三种做法。
 * 独立采样：3 条推理互不相见，各自写到答案，最后对答案投票。
 * 原生 fork–join：一条序列里先写共享的前缀，再分成两个分支（互相看不见），最后写汇总，汇总读得到前面所有的 token。
 * 多轮汇总：每一轮 3 个候选各走 3 步，再由一次汇总读全部候选写出新的起点，共 2 轮。
 * 示意：长度、答案都是假设的，只用来比较关键路径、总步数和聚合方式。
 */

export type ParKind = 'vote' | 'forkjoin' | 'rounds';
export const PAR_KINDS: readonly ParKind[] = ['vote', 'forkjoin', 'rounds'];

/** 独立采样：3 条推理的长度和各自的答案 */
export const VOTE_LENS: readonly number[] = [4, 6, 5];
export const VOTE_ANSWERS: readonly string[] = ['A', 'B', 'A'];

/** 原生 fork–join：前缀 2 个 token，两个分支 3 个、2 个，汇总 2 个 */
export const FJ: { prefix: number; branches: readonly number[]; join: number } = { prefix: 2, branches: [3, 2], join: 2 };

/** 多轮汇总：2 轮，每轮 3 个候选，每个候选 3 步，每轮最后汇总一次（算 1 步） */
export const ROUNDS = 2;
export const CANDS = 3;
export const STEPS = 3;

/** 投票：得票最多的答案和票数（并列时先出现的赢） */
export function voteWinner(answers: readonly string[] = VOTE_ANSWERS): { answer: string; votes: number } {
  const counts = new Map<string, number>();
  for (const a of answers) counts.set(a, (counts.get(a) ?? 0) + 1);
  let best = { answer: '', votes: 0 };
  for (const [answer, votes] of counts) if (votes > best.votes) best = { answer, votes };
  return best;
}

/** 每个 token 属于哪一段：前缀 −1，第 b 个分支 b，汇总 = 分支的个数（和 parallel_thinking.py 的 segments 一样） */
export function fjSegments(prefix: number = FJ.prefix, branches: readonly number[] = FJ.branches, join: number = FJ.join): number[] {
  return [...Array(prefix).fill(-1), ...branches.flatMap((n, b) => Array(n).fill(b)), ...Array(join).fill(branches.length)];
}

/** fork–join 的注意力 mask：mask[i][j] 为 true 表示第 i 个 token 看得见第 j 个（和 fork_join_mask 一样） */
export function fjMask(prefix: number = FJ.prefix, branches: readonly number[] = FJ.branches, join: number = FJ.join): boolean[][] {
  const seg = fjSegments(prefix, branches, join);
  const J = branches.length;
  return seg.map((si, i) => seg.map((sj, j) => j <= i && (sj === -1 || si === sj || si === J)));
}

/** fork–join 的位置编号：每个分支都从前缀之后的同一个位置开始，汇总从最长分支走到的位置接着往下（和 fork_join_positions 一样） */
export function fjPositions(prefix: number = FJ.prefix, branches: readonly number[] = FJ.branches, join: number = FJ.join): number[] {
  const start = prefix + Math.max(...branches);
  return [
    ...Array.from({ length: prefix }, (_, i) => i),
    ...branches.flatMap((n) => Array.from({ length: n }, (_, i) => prefix + i)),
    ...Array.from({ length: join }, (_, i) => start + i),
  ];
}

/** 关键路径：从题目到答案要串行生成几步（决定延迟） */
export function criticalPath(kind: ParKind): number {
  if (kind === 'vote') return Math.max(...VOTE_LENS);
  if (kind === 'forkjoin') return FJ.prefix + Math.max(...FJ.branches) + FJ.join;
  return ROUNDS * (STEPS + 1);
}

/** 一共生成几步（决定总算力） */
export function totalSteps(kind: ParKind): number {
  if (kind === 'vote') return VOTE_LENS.reduce((a, b) => a + b, 0);
  if (kind === 'forkjoin') return FJ.prefix + FJ.branches.reduce((a, b) => a + b, 0) + FJ.join;
  return ROUNDS * (CANDS * STEPS + 1);
}

/** 几何（SVG 坐标，y 向下）。投票和多轮汇总：最上面是题目，下面一行一步；fork–join：一个 9 × 9 的 mask，下面一行位置编号 */
export const PAR = {
  W: 150,
  X0: 16,
  NODE_W: 30,
  NODE_H: 10,
  COL_GAP: 14,
  ROW_GAP: 5,
  Q_H: 14,
  TOP: 22,
  /** mask 的格子边长、空隙、左上角 */
  CELL: 10,
  GAP: 1,
  MX: 26,
  MY: 12,
} as const;
export const parX = (col: number): number => PAR.X0 + col * (PAR.NODE_W + PAR.COL_GAP);
export const parY = (row: number): number => PAR.TOP + row * (PAR.NODE_H + PAR.ROW_GAP);
/** 三列方块的总宽 */
export const PAR_SPAN = 3 * PAR.NODE_W + 2 * PAR.COL_GAP;
/** 投票框所在的行：最长那条推理的答案之后 */
export const VOTE_ROW = Math.max(...VOTE_LENS) + 1;
/** 多轮汇总里第 r 轮的第一行、汇总那一行 */
export const roundRow = (r: number): number => r * (STEPS + 1);
export const synthRow = (r: number): number => roundRow(r) + STEPS;
/** mask 里第 i 行（列）的左上角 */
export const cellXY = (i: number): number => i * (PAR.CELL + PAR.GAP);
/** mask 的边长、位置编号那一行的 y */
export const MASK_SIZE = fjSegments().length * (PAR.CELL + PAR.GAP) - PAR.GAP;
export const POS_Y = PAR.MY + MASK_SIZE + 9;
/** 每个面板的高：投票和多轮汇总到最后一个框的下边，fork–join 到位置编号那一行 */
export function parH(kind: ParKind): number {
  if (kind === 'forkjoin') return POS_Y + 8;
  const last = kind === 'vote' ? VOTE_ROW : synthRow(ROUNDS - 1);
  return parY(last) + PAR.NODE_H + 2 + 4;
}
```

- [ ] **Step 4: 实现组件**

新建 `src/components/viz/ParallelPanel.tsx`：

```tsx
import {
  CANDS,
  cellXY,
  criticalPath,
  FJ,
  fjMask,
  fjPositions,
  fjSegments,
  PAR,
  PAR_SPAN,
  parH,
  parX,
  parY,
  POS_Y,
  ROUNDS,
  roundRow,
  STEPS,
  synthRow,
  totalSteps,
  VOTE_ANSWERS,
  VOTE_LENS,
  VOTE_ROW,
  voteWinner,
  type ParKind,
} from '../../lib/parallel-panels';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';
import { Heatmap } from './primitives/Heatmap';

interface Props {
  kind: ParKind;
}

const win = voteWinner();
const LABEL: Record<ParKind, string> = {
  vote: `独立采样：3 条推理各走 ${VOTE_LENS.join('、')} 步，答案是 ${VOTE_ANSWERS.join('、')}，投票选出 ${win.answer}；关键路径 ${criticalPath('vote')} 步，共 ${totalSteps('vote')} 步`,
  forkjoin: `原生 fork–join：注意力 mask，前缀 ${FJ.prefix} 个 token，两个分支 ${FJ.branches.join('、')} 个互相看不见，汇总 ${FJ.join} 个读得到前面全部；位置编号 ${fjPositions().join(' ')}，关键路径 ${criticalPath('forkjoin')} 步，共 ${totalSteps('forkjoin')} 步`,
  rounds: `多轮汇总：${ROUNDS} 轮，每轮 ${CANDS} 个候选各走 ${STEPS} 步，再汇总一次；关键路径 ${criticalPath('rounds')} 步，共 ${totalSteps('rounds')} 步`,
};
const JOIN: Record<ParKind, string> = {
  vote: `投票，${win.answer} 得 ${win.votes} 票`,
  forkjoin: '汇总读全部分支',
  rounds: '每轮汇总全部候选',
};
const TOKEN = ['P', 'A', 'B', 'S'];

/**
 * parallel-thinking 页 Compare 面板（静态）。投票和多轮汇总纵向是时间、一行是一步；fork–join 画注意力 mask（行是 query，列是 key）。
 * 联动 key：path（关键路径上的步骤、fork–join 的位置编号、读数的第一行和维度表的「关键路径」一列）；
 * join（投票框、汇总框、fork–join 汇总的两行 mask、读数的第二行和「聚合方式」一列 ↔ parallel_thinking.py 里汇总看得见全部的一行）；
 * cut（fork–join 里分支 B 看不见分支 A 的那一块 ↔ 只看前缀和同一段的一行）。
 */
export default function ParallelPanel({ kind }: Props) {
  return (
    <div className="par" data-par={kind}>
      <Board width={PAR.W} height={parH(kind)} label={LABEL[kind]} framed={false}>
        {kind === 'vote' ? <VoteBody /> : kind === 'forkjoin' ? <ForkJoinBody /> : <RoundsBody />}
      </Board>
      <div className="par__read mono">
        <p className="par__row" data-hl="path">
          {'关键路径 '}
          <b data-v="path">{String(criticalPath(kind))}</b>
          {' 步，共 '}
          <b data-v="total">{String(totalSteps(kind))}</b>
          {' 步'}
        </p>
        <p className="par__row" data-hl="join">
          {'聚合：'}
          <b data-v="join">{JOIN[kind]}</b>
        </p>
      </div>
    </div>
  );
}

const cx = (col: number) => parX(col) + PAR.NODE_W / 2;
const bottom = (row: number) => parY(row) + PAR.NODE_H;

function Question() {
  return <Block x={PAR.X0} y={0} w={PAR_SPAN} h={PAR.Q_H} label="题目" className="par__q" />;
}

function VoteBody() {
  const longest = VOTE_LENS.indexOf(Math.max(...VOTE_LENS));
  return (
    <>
      <Question />
      {VOTE_LENS.map((n, c) => (
        <g key={c} className="par__chain">
          <line className="par__edge" x1={PAR.X0 + PAR_SPAN / 2} y1={PAR.Q_H} x2={cx(c)} y2={parY(0)} />
          {Array.from({ length: n }, (_, r) => (
            <g key={r}>
              {r > 0 && <line className="par__edge" x1={cx(c)} y1={bottom(r - 1)} x2={cx(c)} y2={parY(r)} />}
              <Block x={parX(c)} y={parY(r)} w={PAR.NODE_W} h={PAR.NODE_H} hl={c === longest ? 'path' : undefined} className="par__step" />
            </g>
          ))}
          <line className="par__edge" x1={cx(c)} y1={bottom(n - 1)} x2={cx(c)} y2={parY(n)} />
          <text className={VOTE_ANSWERS[c] === win.answer ? 'par__ans par__ans--win' : 'par__ans'} x={cx(c)} y={parY(n) + PAR.NODE_H / 2} textAnchor="middle" dominantBaseline="central">
            {VOTE_ANSWERS[c]}
          </text>
          <line className="par__edge" x1={cx(c)} y1={bottom(n)} x2={cx(c)} y2={parY(VOTE_ROW)} />
        </g>
      ))}
      <Block x={PAR.X0} y={parY(VOTE_ROW)} w={PAR_SPAN} h={PAR.NODE_H + 2} tone="accent" hl="join" label={`投票 → ${win.answer}`} className="par__agg" />
    </>
  );
}

function ForkJoinBody() {
  const seg = fjSegments();
  const mask = fjMask();
  const J = FJ.branches.length;
  const names = seg.map((s) => TOKEN[s + 1]);
  const vals = mask.map((row) => row.map((on) => (on ? 0.75 : null)));
  const firstJoin = seg.indexOf(J);
  const aCols = seg.flatMap((s, j) => (s === 0 ? [j] : []));
  const bRows = seg.flatMap((s, i) => (s === 1 ? [i] : []));
  const step = PAR.CELL + PAR.GAP;
  return (
    <>
      <Heatmap values={vals.slice(0, firstJoin)} x={PAR.MX} y={PAR.MY} cell={PAR.CELL} gap={PAR.GAP} tone="muted" rowLabels={names.slice(0, firstJoin)} colLabels={names} />
      <Heatmap values={vals.slice(firstJoin)} x={PAR.MX} y={PAR.MY + cellXY(firstJoin)} cell={PAR.CELL} gap={PAR.GAP} hl="join" rowLabels={names.slice(firstJoin)} />
      <rect
        className="par__cut"
        data-hl="cut"
        x={PAR.MX + cellXY(aCols[0]) - 1.5}
        y={PAR.MY + cellXY(bRows[0]) - 1.5}
        width={aCols.length * step - PAR.GAP + 3}
        height={bRows.length * step - PAR.GAP + 3}
        rx={2}
      />
      <g className="par__pos" data-hl="path">
        <text className="par__poslabel" x={PAR.MX - 4} y={POS_Y} textAnchor="end" dominantBaseline="central">
          位置
        </text>
        {fjPositions().map((p, j) => (
          <text key={j} className="par__posnum" x={PAR.MX + cellXY(j) + PAR.CELL / 2} y={POS_Y} textAnchor="middle" dominantBaseline="central">
            {String(p)}
          </text>
        ))}
      </g>
    </>
  );
}

function RoundsBody() {
  const longest = 1;
  return (
    <>
      <Question />
      {Array.from({ length: ROUNDS }, (_, r) => {
        const top = roundRow(r);
        const sy = parY(synthRow(r));
        const from = r === 0 ? PAR.Q_H : bottom(synthRow(r - 1)) + 2;
        const last = r === ROUNDS - 1;
        return (
          <g key={r} className="par__round">
            {Array.from({ length: CANDS }, (_, c) => (
              <g key={c}>
                <line className="par__edge" x1={PAR.X0 + PAR_SPAN / 2} y1={from} x2={cx(c)} y2={parY(top)} />
                {Array.from({ length: STEPS }, (_, s) => (
                  <g key={s}>
                    {s > 0 && <line className="par__edge" x1={cx(c)} y1={bottom(top + s - 1)} x2={cx(c)} y2={parY(top + s)} />}
                    <Block x={parX(c)} y={parY(top + s)} w={PAR.NODE_W} h={PAR.NODE_H} hl={c === longest ? 'path' : undefined} className="par__step" />
                  </g>
                ))}
                <line className="par__edge" x1={cx(c)} y1={bottom(top + STEPS - 1)} x2={cx(c)} y2={sy} />
              </g>
            ))}
            <Block x={PAR.X0} y={sy} w={PAR_SPAN} h={PAR.NODE_H + 2} tone="accent" hl="join" label={last ? '汇总 → 答案' : '汇总'} className="par__agg" />
          </g>
        );
      })}
    </>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/parallel-panels.test.tsx`
Expected：`Tests  7 passed (7)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- ParallelPanel（parallel-thinking 的「图示」：独立采样、原生 fork–join、多轮汇总） ---------- */
.par__edge { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .par__q .viz-block__label, .viz-svg .par__agg .viz-block__label { font-size: 9.5px; }
.viz-svg .par__ans { font-size: 9.5px; font-weight: 700; fill: var(--text-2); }
.viz-svg .par__ans--win { fill: var(--accent); }
.par__cut { fill: transparent; stroke: var(--warn-text); stroke-width: 1.5; stroke-dasharray: 3 2; }
.viz-svg .par__poslabel { font-size: 8.5px; fill: var(--text-2); }
.viz-svg .par__posnum { font-size: 8.5px; font-weight: 700; fill: var(--accent); }
.viz-svg .par__pos[data-hl-on] .par__poslabel { fill: var(--accent); font-weight: 700; }
.par__read { margin: 0; font-size: 0.78rem; line-height: 1.7; }
.par__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.par__read b { color: var(--accent); }
.par__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

`par__cut` 的填充是 `transparent`（不是 `none`），整个虚线框都能悬停、点到；描边是警示色，`[data-hl-on]` 时由全站规则换成 `--link-hl`。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/parallel-panels.test.tsx`，看到失败后恢复（先 `cp src/lib/parallel-panels.ts .superpowers/sdd/6c-logs/parallel-panels.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
- `fjMask` 里 `si === sj` 改成 `si >= sj`（分支 B 看得见分支 A）：`2 failed`。
- `fjPositions` 里汇总的起点改成 `prefix + branches.reduce((a, b) => a + b, 0)`（按扁平顺序接着编号）：`3 failed`。
- `fjMask` 去掉 `|| si === J`（汇总只看前缀和自己）：`2 failed`。

这三个错误在 Task 2 的 Python 一侧（`fork_join_mask`、`fork_join_positions`）也各有测试抓住（「6b 审核后确认的事实」：孪生实现两边一起测）。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `ParallelPanel`（parallel-thinking 的 Compare 面板，静态）：`<ParallelPanel kind="vote|forkjoin|rounds" />`，几条推理同时走的三种做法：独立采样是 3 列各 4、6、5 步，答案 A、B、A，最后一个投票框；原生 fork–join 画一个 9 × 9 的注意力 mask（前缀 2 个 token、两个分支 3 个和 2 个、汇总 2 个，行是 query、列是 key，虚线框是被挡掉的格子），警示色的虚线框圈出分支 B 看不见分支 A 的一块，下面一行是位置编号；多轮汇总是 2 轮、每轮 3 个候选各 3 步，每轮最后一个汇总框。读数是关键路径和总步数、聚合方式。数据和几何在 `src/lib/parallel-panels.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `par__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  71 passed (71)`、`Tests  491 passed (491)`；pytest `287 passed`；`46 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`565 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/parallel-panels.ts src/components/viz/ParallelPanel.tsx tests/unit/parallel-panels.test.tsx src/styles/viz.css README.md
git commit -m "feat: ParallelPanel figure for parallel-thinking (independent sampling, native fork–join mask, rounds of synthesis)"
```

---

### Task 2: parallel-thinking 知识点（fork–join 的 PyTorch 解法 + 页面 + E2E），从 self-consistency、test-time-scaling 指过来

**推荐模型：** standard（内容照抄；改两个已有页面，`related` 两边一起改）

**Files:**
- Create: `solutions/reasoning/parallel_thinking.py`、`solutions/reasoning/test_parallel_thinking.py`、`tests/e2e/parallel-thinking.spec.ts`、`src/content/topics/reasoning/parallel-thinking.mdx`
- Modify: `src/content/topics/reasoning/self-consistency.mdx`（`related`）、`src/content/topics/reasoning/test-time-scaling.mdx`（`related`、「直觉」里并行的一条）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 1 的 `ParallelPanel`；Compare 的 `columns[].hl`（维度表的列和图里同一个 key 一起高亮）。
- Produces：
  - `segments(n_prefix, branch_lens, n_join)`、`fork_join_mask(...)`（`[n, n]` 的布尔张量，`True` 是看得见）、`fork_join_positions(...)`、`masked_attention(q, k, v, mask)`。
  - 页面 `reasoning/parallel-thinking`，题目 id：`para-what`（概念）、`para-compare`（对比）、`para-aggregate`（开放）、`para-impl`（手撕）。
  - `@hl` 行：`cut`（`same_or_prefix = …`）、`join`（`join = q == len(branch_lens)`）。`path` 不连代码。
  - Task 6 改 test-time-scaling 的 `related` 时，原文是本任务改出来的那一行。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/reasoning/test_parallel_thinking.py`：

```python
import torch

from parallel_thinking import fork_join_mask, fork_join_positions, masked_attention, segments


def test_segments_label_the_prefix_each_branch_and_the_join():
    assert segments(2, [3, 2], 2).tolist() == [-1, -1, 0, 0, 0, 1, 1, 2, 2]


def test_one_branch_is_the_ordinary_causal_mask():
    m = fork_join_mask(2, [3], 2)
    assert torch.equal(m, torch.ones(7, 7, dtype=torch.bool).tril())


def test_branches_see_the_prefix_and_themselves_but_not_each_other():
    m = fork_join_mask(2, [3, 2], 2)
    a, b, prefix = [2, 3, 4], [5, 6], [0, 1]
    for i in b:
        assert all(not m[i, j] for j in a)
        assert all(m[i, j] for j in prefix)
        assert all(m[i, j] for j in b if j <= i)
    for i in a:
        assert all(m[i, j] for j in prefix + [j for j in a if j <= i])


def test_the_join_sees_everything_before_it_and_nothing_sees_the_future():
    m = fork_join_mask(2, [3, 2], 2)
    assert all(m[7, j] for j in range(8)) and all(m[8, j] for j in range(9))
    assert not m[7, 8]
    assert not m.triu(diagonal=1).any()
    # 比普通因果 mask 多挡掉的只有分支 B 看分支 A 的 2 × 3 = 6 格
    assert int((torch.ones(9, 9, dtype=torch.bool).tril() & ~m).sum()) == 6


def test_positions_restart_each_branch_and_continue_the_join_from_the_longest():
    assert fork_join_positions(2, [3, 2], 2).tolist() == [0, 1, 2, 3, 4, 2, 3, 5, 6]
    assert fork_join_positions(1, [2, 4], 1).tolist() == [0, 1, 2, 1, 2, 3, 4, 5]


def test_branch_a_cannot_read_branch_b_but_the_join_can():
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 9, 4).unbind(0)
    m = fork_join_mask(2, [3, 2], 2)
    out = masked_attention(q, k, v, m)
    k2, v2 = k.clone(), v.clone()
    k2[5:7] += 5.0  # 只改分支 B 的 key 和 value
    v2[5:7] -= 3.0
    out2 = masked_attention(q, k2, v2, m)
    assert torch.allclose(out[:5], out2[:5])  # 前缀和分支 A 不受影响
    assert not torch.allclose(out[7:], out2[7:])  # 汇总受影响
    # 分支 B 也读不到分支 A：只改分支 A，分支 B 的输出不变
    k3 = k.clone()
    k3[2:5] += 5.0
    assert torch.allclose(masked_attention(q, k3, v, m)[5:7], out[5:7])


def test_masked_attention_with_the_causal_mask_matches_sdpa():
    torch.manual_seed(1)
    q, k, v = torch.randn(3, 7, 4).unbind(0)
    m = fork_join_mask(2, [3], 2)
    ref = torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
    assert torch.allclose(masked_attention(q, k, v, m), ref, atol=1e-6)
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/reasoning/test_parallel_thinking.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'parallel_thinking'`。

- [ ] **Step 3: 实现**

新建 `solutions/reasoning/parallel_thinking.py`：

```python
"""原生并行思考的 fork–join：一条序列里的分支互相看不见，汇总看得见全部（Multiverse 一类的 mask 和位置编号），PyTorch。"""
import torch


# @region:main
def segments(n_prefix, branch_lens, n_join):
    # @step:1 给每个 token 标段：前缀 −1，第 b 个分支 b，汇总 = 分支的个数
    seg = [-1] * n_prefix
    for b, n in enumerate(branch_lens):
        seg += [b] * n
    seg += [len(branch_lens)] * n_join
    return torch.tensor(seg)


def fork_join_mask(n_prefix, branch_lens, n_join):
    # @step:2 mask[i, j] 为 True 表示第 i 个 token（query）看得见第 j 个（key）
    seg = segments(n_prefix, branch_lens, n_join)
    n = len(seg)
    causal = torch.ones(n, n, dtype=torch.bool).tril()
    q, k = seg[:, None], seg[None, :]
    same_or_prefix = (k == -1) | (q == k)  # 分支只看前缀和自己这一段 @hl:cut
    join = q == len(branch_lens)  # 汇总看得见前面所有分支 @hl:join
    return causal & (same_or_prefix | join)


def fork_join_positions(n_prefix, branch_lens, n_join):
    # @step:3 位置编号：每个分支都从前缀之后的同一个位置开始，汇总从最长分支走到的位置接着往下
    pos = list(range(n_prefix))
    for n in branch_lens:
        pos += range(n_prefix, n_prefix + n)
    start = n_prefix + max(branch_lens)
    # 💡 这是 Multiverse 的做法；ParaThinker 让各条路径共用位置编号，另给每条路径加一个可学习的嵌入来区分
    pos += range(start, start + n_join)
    return torch.tensor(pos)


def masked_attention(q, k, v, mask):
    # @step:4 按 mask 做注意力：看不见的格子用 torch.where 换成 −inf，再 softmax
    scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
    scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
    # ⚠️ 每一行至少要看得见一个 key（自己），否则整行都是 −inf，softmax 出 NaN
    return torch.softmax(scores, dim=-1) @ v
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/reasoning/test_parallel_thinking.py`
Expected：`7 passed`。

Run: `npm run test:py`
Expected：`294 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/reasoning/parallel_thinking.py .superpowers/sdd/6c-logs/parallel_thinking.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/reasoning/test_parallel_thinking.py -o addopts=`，看完 `cp .superpowers/sdd/6c-logs/parallel_thinking.py.bak solutions/reasoning/parallel_thinking.py` 改回去：

1. 汇总只看前缀和自己：把 `return causal & (same_or_prefix | join)` 改成 `return causal & same_or_prefix`。Expected：`4 failed, 3 passed`（`test_one_branch_is_the_ordinary_causal_mask`、`test_the_join_sees_everything_before_it_and_nothing_sees_the_future`、`test_branch_a_cannot_read_branch_b_but_the_join_can`、`test_masked_attention_with_the_causal_mask_matches_sdpa`）。
2. 后面的分支看得见前面的分支：把 `(k == -1) | (q == k)` 改成 `(k == -1) | (q >= k)`。Expected：`3 failed, 4 passed`（`test_branches_see_the_prefix_and_themselves_but_not_each_other`、`test_the_join_sees_everything_before_it_and_nothing_sees_the_future`、`test_branch_a_cannot_read_branch_b_but_the_join_can`）。
3. 汇总按扁平顺序接着编号：把 `start = n_prefix + max(branch_lens)` 改成 `start = n_prefix + sum(branch_lens)`。Expected：`1 failed, 6 passed`（`test_positions_restart_each_branch_and_continue_the_join_from_the_longest`）。
4. 乘布尔 mask 而不是用 `torch.where`：把 `scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))` 改成 `scores = scores * mask`。Expected：`2 failed, 5 passed`（`test_branch_a_cannot_read_branch_b_but_the_join_can`、`test_masked_attention_with_the_causal_mask_matches_sdpa`）。

前三个错误和 Task 1 的 TS 一侧（`fjMask`、`fjPositions`）一一对应，两边都抓得住；第 4 个只在 PyTorch 里有。

恢复后 `cmp .superpowers/sdd/6c-logs/parallel_thinking.py.bak solutions/reasoning/parallel_thinking.py` 没有输出，再跑一次，`7 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/parallel-thinking.spec.ts`：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/parallel-thinking/';
const CODE = 'figure.ac';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('independent chains vote, the fork–join mask hides the branches from each other, and the rounds synthesise twice', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['独立采样', '原生 fork–join', '多轮汇总']);
  const vote = panel(page, '独立采样');
  await expect(vote.locator('.par__step')).toHaveCount(15);
  await expect(vote.locator('.par__ans')).toHaveText(['A', 'B', 'A']);
  await expect(vote.locator('.par__agg')).toHaveText('投票 → A');
  await expect(vote.locator('[data-v="path"]')).toHaveText('6');
  await expect(vote.locator('[data-v="total"]')).toHaveText('15');
  await expect(vote.locator('[data-v="join"]')).toHaveText('投票，A 得 2 票');
  const fj = panel(page, '原生 fork–join');
  await expect(fj.locator('rect.viz-heat__cell')).toHaveCount(81);
  await expect(fj.locator('rect.viz-heat__cell--masked')).toHaveCount(42);
  await expect(fj.locator('rect.viz-heat__cell[data-hl="join"]')).toHaveCount(17);
  await expect(fj.locator('.par__cut')).toHaveCount(1);
  await expect(fj.locator('.par__posnum')).toHaveText(['0', '1', '2', '3', '4', '2', '3', '5', '6']);
  await expect(fj.locator('[data-v="path"]')).toHaveText('7');
  await expect(fj.locator('[data-v="total"]')).toHaveText('9');
  const rounds = panel(page, '多轮汇总');
  await expect(rounds.locator('.par__step')).toHaveCount(18);
  await expect(rounds.locator('.par__agg')).toHaveText(['汇总', '汇总 → 答案']);
  await expect(rounds.locator('[data-v="path"]')).toHaveText('8');
  await expect(rounds.locator('[data-v="total"]')).toHaveText('20');
});

test('pointing at the cut outline lights the line that keeps branches apart; pointing at a vote box lights every aggregation and its column', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  await point(panel(page, '原生 fork–join').locator('.par__cut'), mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(2);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('same_or_prefix = (k == -1) | (q == k)');
  await point(panel(page, '独立采样').locator('.par__agg'), mobile);
  // 投票框 + 读数；汇总的 17 格 + 读数；两个汇总框 + 读数
  await expect(page.locator('.cmp__panels [data-hl="join"][data-hl-on]')).toHaveCount(23);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('聚合方式');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(3);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('join = q == len(branch_lens)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(28);
});

test('the critical-path readout lights the critical steps, the position row and its column', async ({ page }, info) => {
  await page.goto(URL);
  const row = panel(page, '独立采样').locator('.par__row[data-hl="path"]');
  await row.scrollIntoViewIfNeeded();
  await point(row, info.project.name === 'mobile');
  // 最长一条的 6 步 + 读数；位置编号 + 读数；关键路径上的 6 步 + 读数
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(16);
  await expect(panel(page, '原生 fork–join').locator('.par__pos[data-hl-on]')).toHaveCount(1);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('关键路径');
  await expect(page.locator('[data-hl-on]')).toHaveCount(20);
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/parallel_thinking.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def segments(n_prefix, branch_lens, n_join):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「Test-time compute scaling：顺序、并行与搜索」那一页');
});

test('the vote and synthesis boxes, the join rows and the cut outline keep their colours in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  expect(await panel(page, '独立采样').locator('.par__agg .viz-block__rect').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, '多轮汇总').locator('.par__agg .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, '原生 fork–join').locator('rect.viz-heat__cell[data-hl="join"]').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, '原生 fork–join').locator('.par__cut').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await panel(page, '独立采样').locator('.par__ans--win').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, '独立采样').locator('[data-v="path"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the panels sit side by side on desktop and stack on mobile, the figures fit, and the sampling pages point here', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, '独立采样').locator('.cmp__panel').boundingBox())!;
  const c = (await panel(page, '多轮汇总').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') expect(c.y).toBeGreaterThan(a.y + a.height - 1);
  else expect(Math.abs(c.y - a.y)).toBeLessThan(1);
  await expectFiguresFit(page);
  await page.goto('reasoning/self-consistency/');
  await expect(page.locator('#related a[href$="reasoning/parallel-thinking/"]')).toHaveCount(1);
  await page.goto('reasoning/test-time-scaling/');
  await expect(page.locator('#related a[href$="reasoning/parallel-thinking/"]')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「并行思考：从独立采样到原生并行推理」那一页');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/parallel-thinking.spec.ts`
Expected：`46 page(s) built`；`12 failed`（页面还不存在，每个测试都要等到超时，比通过时慢得多，别当成卡住了）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/reasoning/parallel-thinking.mdx`：

````mdx
---
title: 并行思考：从独立采样到原生并行推理
module: reasoning
order: 5
summary: 一条长 CoT 只能沿一条路往下走，延迟由它的长度决定，开头走错了也很难回头。并行思考让几条推理同时走：独立采样各写各的、最后投票；原生并行在一条序列里分叉、汇合，分支共享前缀、互相看不见，汇总读得到全部分支；多轮汇总把并行生成和综合交替做几轮。延迟取决于最长的分支，总 token 却更多
keyPoints:
  - 动机：一条长 CoT 的关键路径长，开头的几步走偏以后很难回头（`ParaThinker`，2509.04475，称为 Tunnel Vision）；几条推理同时走，延迟取决于最长的一条，总 token 是各条之和
  - 原生 fork–join：一条序列里先写共享的前缀，再分成几个分支，分支之间互相看不见，最后的汇总读得到全部分支；`Multiverse`（2506.09991）让每个分支从同一个位置编号开始，汇总从最长分支走到的位置接着往下
  - 怎么学会分叉：`APR`（2504.15466）让模型用 spawn、join 一类的调用开子线程，先 SFT 再用 RL 训；`Multiverse`（2506.09991）只用 1K 条改写成并行结构的数据做 SFT；`Parallel-R1`（2509.07980）和 `NPR`（2512.07461）用 RL 训练并行思考
  - 聚合：投票只看最后的答案；汇总读得到每条推理的过程，可以比较、拼接、纠错，代价是要读更长的上下文。`RSA`（2509.26626）、`PaCoRe`（2601.05593）把「并行生成、再汇总」做成好几轮
stats:
  - { value: "83.4% vs 60.0%", label: "2504.15466：Countdown 上下文限制在 4k 时，自适应并行推理和串行搜索基线的准确率" }
  - { value: "53.8 vs 54.6", label: "2506.09991：32B 模型用同样 1K 条数据 SFT，并行版本和自回归版本在 AIME 2024 上的准确率" }
  - { value: "760 万", label: "2604.01302：竞赛编程上 16 个线程 × 16 轮，pass@1 追平 RL 模型的 pass@16 时平均每道题用的 token" }
questions:
  - id: para-what
    type: 概念
    q: 什么是并行思考？它和「采样多条、再投票」有什么不同？原生并行推理有哪些做法？
    a: |
      并行思考让几条推理同时走，再把结果合起来。最简单的是独立采样：同一个提示采 $N$ 条，各写各的，最后对答案投票（见「Self-consistency 与投票聚合」那一页）。它不用训练，但每条都要从头写到尾，彼此之间不交流，最后也只用到答案。

      原生并行推理让模型自己决定在哪里分叉、在哪里汇合：

      1. **`APR`**（2504.15466）：模型用 `spawn()` 开出子线程，子线程的上下文只有父线程传给它的那些 token；子线程写完以后用 `join()` 把结果交回，父线程只在自己原来的上下文和交回的结果上接着写。实验在 Countdown 上，从头训练一个 228M 的模型：先用符号求解器生成的 50 万条轨迹做 SFT，再用 GRPO 训。上下文限制在 4k 时准确率 83.4%，串行搜索的基线是 60.0%。
      2. **`Multiverse`**（2506.09991）：把生成组织成 Map、Process、Reduce 三段，用 `<Parallel>`、`<Path>`、`<Conclusion>` 一类的标签标出分支和汇总。各条路径从同一个位置编号开始、互相看不见；汇总时位置编号取各条路径走到的最大值，汇总读得到全部路径。在 `Qwen2.5-32B-Instruct` 上只用 1K 条改写成这种结构的数据做 SFT，AIME 2024 上 53.8，同样数据训的自回归模型是 54.6。
      3. **`ParaThinker`**（2509.04475）：用 `<think i>` 开出 $P$ 条路径，各条路径共用位置编号，另给每条路径加一个可学习的嵌入来区分；汇总直接读各条路径的 KV cache，不用重新 prefill。摘要说，8 条路径时 1.5B、7B 模型的平均准确率比串行的高 12.3%、7.5%。
      4. **用 RL 训**：`Parallel-R1`（2509.07980）先在简单题上用提示生成的并行轨迹做 SFT，再在难题上做 RL；摘要说比直接在难题上做 RL 的串行模型准确率高 8.4%，而且模型前期把并行当作探索、后期当作多角度验证。`NPR`（2512.07461）不用老师模型，先用 RL 让模型自己发现并行的格式，再自蒸馏、再做并行感知的 RL；摘要说在 `Qwen3-4B` 上最多提高 24.5%，推理最多快 4.6x。

      还有不训练的做法：`Hogwild!`（2504.06261）让几个推理进程共用同一份注意力缓存，彼此看得见对方正在写的内容。
  - id: para-compare
    type: 对比
    q: 对照本页「图示」一节，三种做法的关键路径、总步数和聚合方式有什么不同？fork–join 的 mask 比普通的因果 mask 多挡掉了哪几格？
    a: |
      - **独立采样**：3 条推理各走 4、6、5 步，共 15 步；关键路径是最长的那条，6 步。最后只看三个答案 A、B、A，投票选出 A（2 票）。
      - **原生 fork–join**：前缀 2 个 token、两个分支 3 个和 2 个、汇总 2 个，共 9 步。两个分支可以同时生成，关键路径是 $2 + 3 + 2 = 7$ 步，正好是最后一个位置编号 6 再加 1。汇总的两行 mask 看得见前面所有的 token（分别 8 格、9 格），所以聚合是模型自己写汇总。
      - **多轮汇总**：2 轮，每轮 3 个候选各 3 步，每轮最后汇总一次，共 $2 \times (9 + 1) = 20$ 步；关键路径是每轮 3 步加一次汇总，$2 \times 4 = 8$ 步。汇总读的是全部 3 个候选。

      fork–join 的 mask 在因果 mask 之外多挡掉 6 格：分支 B 的 2 行看不见分支 A 的 3 列（图里警示色的虚线框）。分支 A 看分支 B 本来就是看未来，因果 mask 已经挡掉了。汇总的两行不挡，这就是「汇合」。
  - id: para-aggregate
    type: 开放
    q: 投票和综合式汇总有什么区别？什么时候汇总能赢过投票？代价是什么？
    a: |
      **投票只看结论。** 多数投票数每个答案出现的次数（见「Self-consistency 与投票聚合」那一页）。它便宜、稳，但两个问题绕不开：正确答案在候选里是少数时投票选不出它；每条推理里有用的中间结果（算对的一步、发现的一个反例）全被丢掉。

      **汇总读过程。** 再调用一次模型（或者在 fork–join 里由模型自己写汇总段），读全部候选的推理，比较它们在哪里分歧、哪一步出错，写出新的答案或新的起点。

      - `RSA`（2509.26626）维护一组候选，每一步从中取几条让模型汇总成新的候选，作为下一轮的候选池，像进化算法一样迭代；只靠提示就能用，再用「知道要汇总」的 RL 训一下还有提升。
      - `PaCoRe`（2601.05593）每一轮开很多条并行轨迹，把发现压缩成长度有限的消息，再综合这些消息指导下一轮。用基于结果的 RL 端到端训练，摘要说一个 8B 模型在约两百万 token 的有效算力下，`HMMT` 2025 上到 94.5%。
      - 2604.01302 在竞赛编程上用多轮的「生成、验证、修改」流水线，16 个线程、每个线程 16 轮，平均每道题 760 万 token 时，pass@1 追平底下那个 RL 模型的 pass@16；它的线程彼此独立，修改发生在线程内部，最后按验证结果挑。
      - 2026 年的 2608.15303（`DCR`）的摘要说，正确的候选是少数、多数投票失败时，一次「调和」也常能把正确答案找回来；递归地分析分歧、追加算力，在 AIME 2024 上到 93.3%、AIME 2025 上到 92.0%，平均算力比固定算力的基线少约 27%。摘要没有说用的是哪个模型。
      - 2026 年的 2611.02104 不把候选放进上下文，而是在测试时把多条推理轨迹训进一个 LoRA，再让模型生成答案；摘要说在数学和理工类的基准上比最好的聚合基线最多高 20 个百分点。

      **代价。** 汇总要读全部候选，上下文随候选数变长（`PaCoRe` 压缩成消息就是为了这个）；汇总本身是一次生成，也会出错，可能把对的改错；多轮汇总的关键路径随轮数变长。候选很一致时，投票已经够了，汇总多花的算力换不来什么。
  - id: para-impl
    type: 手撕
    q: 用 PyTorch 写 fork–join 的注意力 mask：前缀共享、分支之间互相看不见、汇总看得见全部、保持因果；再写出位置编号，并用 mask 做一次注意力。
    a: |
      完整代码和测试见本页「手撕」一节。核心是给每个 token 标段，再用两个布尔条件拼出 mask：

      ```python
      q, k = seg[:, None], seg[None, :]
      same_or_prefix = (k == -1) | (q == k)    # 分支只看前缀和自己这一段
      join = q == len(branch_lens)             # 汇总看得见前面所有分支
      mask = causal & (same_or_prefix | join)
      ```

      要点：

      - **标段**：前缀 −1，第 $b$ 个分支 $b$，汇总等于分支的个数。
      - **因果**：所有条件都要和下三角的 `causal` 取与，汇总也不能看未来。
      - **位置编号**：每个分支都从前缀之后的同一个位置开始；汇总从最长分支走到的位置接着往下，这样汇总到每个分支的相对距离都不是负的。
      - **注意力**：看不见的格子用 `torch.where` 换成 −inf 再 softmax；每一行至少看得见自己，不会整行都是 −inf。
      - **测试**：只有一个分支时等于普通的因果 mask；分支互相看不见；汇总看得见前面全部；没有一格看得见未来；改分支 B 的 key 和 value，前缀和分支 A 的输出不变、汇总的输出变了；因果 mask 下和 PyTorch 的 `scaled_dot_product_attention` 一致。
related: [self-consistency, test-time-scaling]
papers:
  - { title: "Hogwild! Inference: Parallel LLM Generation via Concurrent Attention", arxiv: "2504.06261", year: 2025 }
  - { title: "Learning Adaptive Parallel Reasoning with Language Models", arxiv: "2504.15466", year: 2025 }
  - { title: "Multiverse: Your Language Models Secretly Decide How to Parallelize and Merge Generation", arxiv: "2506.09991", year: 2025 }
  - { title: "ParaThinker: Native Parallel Thinking as a New Paradigm to Scale LLM Test-time Compute", arxiv: "2509.04475", year: 2025 }
  - { title: "Parallel-R1: Towards Parallel Thinking via Reinforcement Learning", arxiv: "2509.07980", year: 2025 }
  - { title: "Recursive Self-Aggregation Unlocks Deep Thinking in Large Language Models", arxiv: "2509.26626", year: 2025 }
  - { title: "Native Parallel Reasoner: Reasoning in Parallelism via Self-Distilled Reinforcement Learning", arxiv: "2512.07461", year: 2025 }
  - { title: "PaCoRe: Learning to Scale Test-Time Compute with Parallel Coordinated Reasoning", arxiv: "2601.05593", year: 2026 }
  - { title: "Scaling Reasoning Tokens via RL and Parallel Thinking: Evidence From Competitive Programming", arxiv: "2604.01302", year: 2026 }
  - { title: "Divergent-Convergent Reasoning: Scaling Test-Time Compute through Structured Solution Synthesis", arxiv: "2608.15303", year: 2026 }
  - { title: "Consolidating Reasoning with Test-Time Training", arxiv: "2611.02104", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import ParallelPanel from '@/components/viz/ParallelPanel';

## 直觉

一条长 CoT 是串行的：第 100 个 token 要等前 99 个都写完，延迟由长度决定；开头几步走偏了，后面往往一路偏下去。「Test-time compute scaling：顺序、并行与搜索」那一页把多花的算力分成顺序、并行、搜索三种，本页讲并行这一种怎么做得更好。

最简单的并行是独立采样再投票。它的两个毛病都出在「独立」上：每条都要从头写，共同的前半段算了好几遍；几条推理之间不交流，最后只比答案。原生并行推理把几条分支放进同一条序列：共享前缀只写一次，分支之间互相看不见，最后由模型自己写一段汇总，读全部分支。

<mark>并行省的是延迟，不是算力：关键路径取决于最长的分支，总 token 是各条之和。聚合的方式决定了多花的算力能换回多少。</mark>

## 图示

<Compare
  label="几条推理同时走的三种做法"
  legend={[
    { tone: 'accent', label: '聚合：投票框、汇总框、汇总那几行的 mask' },
    { tone: 'muted', label: '一步推理、看得见的格子' },
  ]}
  legendNote="投票和多轮汇总纵向是时间、一行一步；fork–join 画的是注意力 mask，行是 query、列是 key，虚线格是看不见的"
  corner="做法"
  mobile="stack"
  columns={[
    { label: 'KV 是否共享' },
    { label: '关键路径', key: true, hl: 'path' },
    { label: '要不要训练' },
    { label: '聚合方式', hl: 'join' },
  ]}
  rows={[
    { name: '独立采样', cells: ['只共享提示', '最长的一条', '不要', '对最终答案投票'] },
    { name: '原生 fork–join', cells: ['共享前缀的 KV', '前缀 + 最长分支 + 汇总', '要（SFT 或 RL）', '模型自己写汇总'] },
    { name: '多轮汇总', cells: ['不共享，重新输入', '每轮最长候选 + 汇总', '可选', '每轮调用一次汇总'] },
  ]}
>
  <ComparePanel name="独立采样" note="3 条各写各的，最后投票">
    <ParallelPanel kind="vote" />
  </ComparePanel>
  <ComparePanel name="原生 fork–join" note="一条序列里分叉、汇合" from="共享前缀">
    <ParallelPanel kind="forkjoin" />
  </ComparePanel>
  <ComparePanel name="多轮汇总" note="每轮并行生成，再汇总一次" from="读过程">
    <ParallelPanel kind="rounds" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到 fork–join 面板的警示色虚线框上（手机上点一下），它和「手撕」里只看前缀和同一段的一行一起高亮；移到投票框或汇总框上，三个面板的聚合框、fork–join 汇总那两行的 mask、第二行读数、表格的「聚合方式」一列和代码里汇总看得见全部的一行一起高亮；移到第一行读数上，关键路径上的步骤、fork–join 的位置编号和「关键路径」一列一起高亮。

示意：长度和答案都是假设的。多轮汇总的 3 个候选一样长，图里标出其中一条作为关键路径；fork–join 的位置编号按 `Multiverse` 的规则排。

  </Fragment>
</Compare>

## 推导

**fork–join 的 mask。** 给每个 token 标段：前缀 $s = -1$，第 $b$ 个分支 $s = b$，汇总 $s = J$（$J$ 是分支的个数）。第 $i$ 个 token 看得见第 $j$ 个，当且仅当 $j \le i$，并且下面三条至少有一条成立：

$$
\begin{aligned}
&s_j = -1 &&\text{（前缀）} \\
&s_i = s_j &&\text{（同一段）} \\
&s_i = J &&\text{（汇总）}
\end{aligned}
$$

只有一个分支时，三条里总有一条成立，退化成普通的因果 mask。分支之间互相看不见，所以分支可以同时生成；训练时整条序列仍然一次前向，和普通的因果注意力一样。

**位置编号。** 每个分支都从前缀之后的同一个位置开始。汇总的起点取各分支走到的最大值，$p = n_\text{pre} + \max_b n_b$，这样汇总到每个分支的相对距离都不是负的。本页的例子是 $0, 1 \mid 2, 3, 4 \mid 2, 3 \mid 5, 6$。

**延迟和算力。** 分支同时生成时，关键路径和总步数分别是：

$$
\begin{aligned}
T_\text{路径} &= n_\text{pre} + \max_b n_b + n_\text{join} \\
T_\text{总} &= n_\text{pre} + \textstyle\sum_b n_b + n_\text{join}
\end{aligned}
$$

分支越均匀、越多，两者差得越多；只有一个分支很长时，并行几乎省不了延迟。`Multiverse` 报告的平均并行度只有 1.15 到 1.18，平均提速 18.5%：模型大部分时候还是在串行地写。

<Callout type="warn">
本页原生并行推理的结果大多来自数学题和 Countdown，模型在 228M 到 32B 之间，多数只和串行的版本比。`Multiverse` 的并行模型和同样数据训的自回归模型准确率相当（AIME 2024 上 53.8 对 54.6），收益在延迟上；准确率的提升（`ParaThinker`、`Parallel-R1`、`NPR`）是各自论文在自己的设置下报告的。
</Callout>

## 手撕

下面用 PyTorch 写 fork–join：给 token 标段、拼出注意力 mask、排位置编号，再用 mask 做一次注意力。测试检查：只有一个分支时等于普通的因果 mask；分支互相看不见；汇总看得见前面全部；没有一格看得见未来；改分支 B 的 key 和 value，前缀和分支 A 的输出不变、汇总的输出变了；因果 mask 下和 `scaled_dot_product_attention` 一致。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="reasoning/parallel_thinking.py" region="main" />
````

- [ ] **Step 9: 已有页面的指向和 `related`**

三处修改：两处让 `related` 双向（构建要求，6a 的待办），一处把 test-time-scaling「直觉」里并行的一条接到本页（和 Task 6 接到 thinking-budget 的顺序一条对称）。

`src/content/topics/reasoning/self-consistency.mdx`：

原文：

```mdx
related: [chain-of-thought, test-time-scaling, bon-beam-mcts]
```

改成：

```mdx
related: [chain-of-thought, test-time-scaling, bon-beam-mcts, parallel-thinking]
```

`src/content/topics/reasoning/test-time-scaling.mdx`：

原文：

```mdx
related: [chain-of-thought, self-consistency, bon-beam-mcts]
```

改成：

```mdx
related: [chain-of-thought, self-consistency, bon-beam-mcts, parallel-thinking]
```

`src/content/topics/reasoning/test-time-scaling.mdx`，「直觉」一节：

原文：

```mdx
- **并行**：独立采很多条完整的回答，投票，或者用验证器挑一条。
```

改成：

```mdx
- **并行**：独立采很多条完整的回答，投票，或者用验证器挑一条。让模型在一条序列里自己分叉、汇合的做法见「并行思考：从独立采样到原生并行推理」那一页。
```

（只改「直觉」里的这一条；答案 `tts-what` 里「**并行**：独立采多条完整的回答，再聚合。」那一条不动。顺序的一条由 Task 6 接到 thinking-budget。）

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/parallel-thinking.spec.ts`
Expected：`47 page(s) built`；`12 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
parallel-thinking 的 `cut`（fork–join 面板里分支 B 看不见分支 A 的警示色虚线框，以及 `parallel_thinking.py` 里只看前缀和同一段的一行）、`join`（投票框、汇总框、fork–join 汇总那两行的 mask、三个面板读数的第二行、维度表的「聚合方式」一列和代码里汇总看得见全部的一行）、`path`（关键路径上的步骤、fork–join 的位置编号、读数的第一行和「关键路径」一列）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」那一句，在 `coding/mlp_backprop.py` 前面：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`reasoning/parallel_thinking.py`（fork–join 的标段、注意力 mask 和位置编号，以及按 mask 做的注意力，PyTorch）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  491 passed (491)`（本任务不加单元测试）；pytest `294 passed`；`47 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`579 passed`、`11 skipped`（本页的 spec 12 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 61、对比 35、计算 32、开放 37、手撕 30，共 195 题。

Run: `grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立" src/content/topics/reasoning/parallel-thinking.mdx solutions/reasoning/parallel_thinking.py`
Expected：没有输出（「6a 审核后确认的事实」：给写作者看的话不要漏进页面）。

页面里按 id 引用的论文都在 `papers` 里（「6b 审核后确认的事实」）：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; listed=set(re.findall(r"arxiv: \"([0-9.]+)\"",fm)); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-listed))' src/content/topics/reasoning/parallel-thinking.mdx
```

Expected：打印 `[]`。

- [ ] **Step 13: 人工看一遍**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`，打开 `http://127.0.0.1:4399/reasoning/parallel-thinking/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停一次；悬停细线时对准透明命中路径上的点，不要对准 `g` 的包围盒中心：
- 1280 宽：三个面板并排。独立采样是 3 列（4、6、5 步，中间一列最长），答案 A、B、A，两个 A 是主色，下面是主色的「投票 → A」框；fork–join 是 9 × 9 的 mask，右上三角是虚线格，最后两行是主色，警示色的虚线框圈在第 6–7 行、第 3–5 列，下面一行位置编号 `0 1 2 3 4 2 3 5 6`；多轮汇总是两轮，每轮 3 列、一个汇总框。每个面板下面两行读数。维度表 3 行 4 列，「关键路径」一列加粗。
- 鼠标移到警示色虚线框上：它和「手撕」里 `same_or_prefix = …` 一行高亮，别的都变淡。移到投票框上：三个面板的聚合框、fork–join 汇总两行的格子、三个面板的第二行读数、「聚合方式」一列和 `join = …` 一行一起高亮。移到第一行读数上：关键路径上的步骤、位置编号和「关键路径」一列一起高亮。
- `para-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。推导一节的两个 `aligned` 公式没有被截断。
- 390 宽：三个面板上下排列；展开所有答案，页面没有横向滚动；公式不在自己的框里滚动；代码块在自己的框里横向滚动。
- 暗色主题：投票框、汇总框、汇总两行的格子是主色，警示色的虚线框看得清。
- 页面底部「相关知识点」有 self-consistency、test-time-scaling，两页底部也链回本页；test-time-scaling「直觉」里并行的一条有指向本页的一句。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 14: 提交**

```bash
git add solutions/reasoning/parallel_thinking.py solutions/reasoning/test_parallel_thinking.py tests/e2e/parallel-thinking.spec.ts src/content/topics/reasoning/parallel-thinking.mdx src/content/topics/reasoning/self-consistency.mdx src/content/topics/reasoning/test-time-scaling.mdx README.md
git commit -m "feat: parallel-thinking topic with the fork–join mask, positions and masked attention, tests and E2E; link it from self-consistency and test-time-scaling"
```

---

### Task 3: hybrid-thinking 的图（`HybridPanel`）

**推荐模型：** standard（几何和数据照抄）

**Files:**
- Create: `src/lib/hybrid-panels.ts`、`src/components/viz/HybridPanel.tsx`、`tests/unit/hybrid-panels.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `hyb__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Block`（`tone`、`hl`、`dashed`、`label`、`className`）、`Board`。
- Produces：
  - `src/lib/hybrid-panels.ts`：`HybridKind = 'switch' | 'self' | 'route'`；`HYBRID_KINDS`；`HYBRID[kind]`（`question`、`decide`、`external`、`think`、`skip`、`who`、`cost`）；`THINK_STEPS = 3`；几何 `HYB`、`hybY(row)`、`THINK_ROWS`、`SKIP_ROWS`、`HYB_H`、`leftCx`、`rightCx`。
  - `src/components/viz/HybridPanel.tsx`：默认导出 `HybridPanel({ kind })`，静态（不加 `client:`）。根元素 `div.hyb[data-hyb]`；读数 `p.hyb__row[data-hl="who"]` 里 `b[data-v="who"]`，`p.hyb__row[data-hl="cost"]` 里 `b[data-v="cost"]`。
  - 联动 key：`who`（做决定的一格 `g.hyb__dec`、第一行读数）、`skip`（不思考那一边的第一格 `g.hyb__skip`）、`cost`（第二行读数）。Task 4 的维度表用同样的 key；本页没有手撕。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/hybrid-panels.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import HybridPanel from '../../src/components/viz/HybridPanel';
import { HYB, HYB_H, HYBRID, HYBRID_KINDS, hybY, leftCx, rightCx, SKIP_ROWS, THINK_ROWS } from '../../src/lib/hybrid-panels';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('hybrid-panels data', () => {
  it('the user, the model and an outside router decide; only the router costs an extra call and sits outside the model', () => {
    expect(HYBRID_KINDS.map((k) => HYBRID[k].who)).toEqual(['用户', '模型自己', '外面的路由器']);
    expect(HYBRID_KINDS.map((k) => HYBRID[k].cost)).toEqual(['没有', '没有', '多一次判断']);
    expect(HYBRID_KINDS.map((k) => HYBRID[k].external)).toEqual([false, false, true]);
    expect(HYBRID_KINDS.map((k) => HYBRID[k].skip)).toEqual(['空思考块', '</think>', '不思考模式']);
  });
  it('the thinking side is longer than the skipping side, and both fit in the board', () => {
    expect(THINK_ROWS).toBe(5);
    expect(SKIP_ROWS).toBe(2);
    expect(hybY(THINK_ROWS - 1) + HYB.NODE_H).toBeLessThan(HYB_H);
    expect(HYB.X0 + HYB.COL_W).toBeLessThan(HYB.RIGHT_X);
    expect(HYB.RIGHT_X + HYB.COL_W).toBe(HYB.W - HYB.X0);
    expect(leftCx).toBeLessThan(HYB.DEC_X + HYB.DEC_W / 2);
    expect(rightCx).toBeGreaterThan(HYB.DEC_X + HYB.DEC_W / 2);
    expect(HYB.DEC_Y + HYB.DEC_H).toBeLessThan(HYB.LABEL_Y - 4);
    expect(HYB.LABEL_Y + 5).toBeLessThan(HYB.TOP);
  });
});

describe('HybridPanel', () => {
  it('switch: the user flag decides, and skipping writes an empty thinking block', () => {
    const out = renderToStaticMarkup(<HybridPanel kind="switch" />);
    expect(out).toContain('<div class="hyb" data-hyb="switch">');
    expect(out).toContain('>题目 + 用户的标记</text>');
    expect(out).toMatch(/<g class="viz-block viz-tone-accent hyb__dec" data-hl="who"><rect class="viz-block__rect" [^>]*><\/rect><text [^>]*>按用户的标记<\/text>/);
    expect(out).toContain('<g class="viz-block viz-tone-accent hyb__skip" data-hl="skip">');
    expect(out).toContain('>空思考块</text>');
    expect(count(out, /class="viz-block viz-tone-muted hyb__step"/g)).toBe(3);
    expect(count(out, /class="viz-block viz-tone-muted hyb__ans"/g)).toBe(2);
    expect(out).toContain('>少写 4 格</text>');
    expect(out).toContain('<p class="hyb__row" data-hl="who">谁决定：<b data-v="who">用户</b></p>');
    expect(out).toContain('<p class="hyb__row" data-hl="cost">额外开销：<b data-v="cost">没有</b></p>');
    expect(out).not.toContain('stroke-dasharray');
    expect(out).not.toContain('<!-- -->');
  });
  it('self: the first token decides, and skipping means writing </think> first', () => {
    const out = renderToStaticMarkup(<HybridPanel kind="self" />);
    expect(out).toContain('>第一个 token</text>');
    expect(out).toContain('>&lt;/think&gt;</text>');
    expect(out).toContain('>开始推理</text>');
    expect(out).toContain('<b data-v="who">模型自己</b>');
    expect(out).not.toContain('stroke-dasharray');
    expect(out).not.toContain('<!-- -->');
  });
  it('route: a dashed router outside the model picks the mode and costs one more decision', () => {
    const out = renderToStaticMarkup(<HybridPanel kind="route" />);
    expect(out).toMatch(/<g class="viz-block viz-tone-accent hyb__dec hyb__dec--ext" data-hl="who"><rect class="viz-block__rect" [^>]*stroke-dasharray="4 3"/);
    expect(out).toContain('>路由器选模式</text>');
    expect(out).toContain('>不思考模式</text>');
    expect(out).toContain('<b data-v="who">外面的路由器</b>');
    expect(out).toContain('<b data-v="cost">多一次判断</b>');
    expect(count(out, /stroke-dasharray/g)).toBe(1);
    expect(out).not.toContain('<!-- -->');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/hybrid-panels.test.tsx`
Expected：FAIL，报 `Failed to resolve import "../../src/components/viz/HybridPanel"`（文件还不存在）。

- [ ] **Step 3: 实现数据和几何**

新建 `src/lib/hybrid-panels.ts`：

```ts
/**
 * hybrid-thinking「图示」：一个模型既能思考也能不思考时，谁来决定走哪一边。
 * 用户开关：用户在提示里加标记，模板按标记切换，不思考时写一个空的思考块（Qwen3 一类）。
 * 模型自己选：模型写的第一个 token 决定，直接写 </think> 就是不思考（AdaptThink 一类）。
 * 外部路由：模型外面的路由器先读题目，再选思考或不思考的模式（ThinkSwitcher 一类）。
 * 示意：两边的长度是假设的，只用来比较谁来决定、在哪里分叉、多花什么。
 */

export type HybridKind = 'switch' | 'self' | 'route';
export const HYBRID_KINDS: readonly HybridKind[] = ['switch', 'self', 'route'];

export interface HybridSpec {
  /** 最上面的输入 */
  question: string;
  /** 做决定的那一格 */
  decide: string;
  /** 决定是不是在模型外面做的（虚线框） */
  external: boolean;
  /** 思考那一边、不思考那一边的第一格 */
  think: string;
  skip: string;
  /** 读数：谁决定、额外开销 */
  who: string;
  cost: string;
}

export const HYBRID: Record<HybridKind, HybridSpec> = {
  switch: { question: '题目 + 用户的标记', decide: '按用户的标记', external: false, think: '<think>', skip: '空思考块', who: '用户', cost: '没有' },
  self: { question: '题目', decide: '第一个 token', external: false, think: '开始推理', skip: '</think>', who: '模型自己', cost: '没有' },
  route: { question: '题目', decide: '路由器选模式', external: true, think: '思考模式', skip: '不思考模式', who: '外面的路由器', cost: '多一次判断' },
};

/** 思考那一边：第一格之后写几步推理再作答（示意） */
export const THINK_STEPS = 3;

/** 几何（SVG 坐标，y 向下）：题目、决定、两边分叉；左边是思考，右边是不思考 */
export const HYB = {
  W: 150,
  X0: 10,
  Q_H: 14,
  DEC_X: 30,
  DEC_Y: 24,
  DEC_W: 90,
  DEC_H: 14,
  /** 两边的列：左边 x 10–70，右边 x 80–140 */
  COL_W: 60,
  RIGHT_X: 80,
  TOP: 58,
  NODE_H: 10,
  ROW_GAP: 5,
  LABEL_Y: 49,
} as const;
export const hybY = (row: number): number => HYB.TOP + row * (HYB.NODE_H + HYB.ROW_GAP);
/** 左边一共几行：第一格、THINK_STEPS 步推理、答案 */
export const THINK_ROWS = THINK_STEPS + 2;
/** 右边：第一格、答案 */
export const SKIP_ROWS = 2;
export const HYB_H = hybY(THINK_ROWS - 1) + HYB.NODE_H + 4;
export const leftCx = HYB.X0 + HYB.COL_W / 2;
export const rightCx = HYB.RIGHT_X + HYB.COL_W / 2;
```

- [ ] **Step 4: 实现组件**

新建 `src/components/viz/HybridPanel.tsx`：

```tsx
import { HYB, HYB_H, HYBRID, hybY, leftCx, rightCx, SKIP_ROWS, THINK_ROWS, THINK_STEPS, type HybridKind } from '../../lib/hybrid-panels';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: HybridKind;
}

const LABEL: Record<HybridKind, string> = {
  switch: `用户开关：用户在提示里加标记，按标记思考或不思考；不思考时写一个空的思考块，接着作答；额外开销${HYBRID.switch.cost}`,
  self: `模型自己选：模型写的第一个 token 决定，第一个 token 是 </think> 就不思考、直接作答；额外开销${HYBRID.self.cost}`,
  route: `外部路由：模型外面的路由器先读题目，再选思考或不思考的模式；额外开销是${HYBRID.route.cost}`,
};

/**
 * hybrid-thinking 页 Compare 面板（静态）：上面是题目和做决定的一格，下面分成两边，左边思考（写几步推理再作答），右边不思考（直接作答）。
 * 联动 key：who（做决定的一格、读数的第一行和维度表的「谁来决定」一列）；skip（不思考那一边的第一格：空思考块、</think>、不思考模式）；cost（读数的第二行和「额外开销」一列）。
 * 本页没有手撕，key 只连图、读数和维度表。
 */
export default function HybridPanel({ kind }: Props) {
  const s = HYBRID[kind];
  const decBottom = HYB.DEC_Y + HYB.DEC_H;
  const decCx = HYB.DEC_X + HYB.DEC_W / 2;
  return (
    <div className="hyb" data-hyb={kind}>
      <Board width={HYB.W} height={HYB_H} label={LABEL[kind]} framed={false}>
        <Block x={HYB.X0} y={0} w={HYB.W - 2 * HYB.X0} h={HYB.Q_H} label={s.question} className="hyb__q" />
        <line className="hyb__edge" x1={decCx} y1={HYB.Q_H} x2={decCx} y2={HYB.DEC_Y} />
        <Block x={HYB.DEC_X} y={HYB.DEC_Y} w={HYB.DEC_W} h={HYB.DEC_H} tone="accent" hl="who" dashed={s.external} label={s.decide} className={s.external ? 'hyb__dec hyb__dec--ext' : 'hyb__dec'} />
        <line className="hyb__edge" x1={decCx} y1={decBottom} x2={leftCx} y2={hybY(0)} />
        <line className="hyb__edge" x1={decCx} y1={decBottom} x2={rightCx} y2={hybY(0)} />
        <text className="hyb__branch" x={HYB.X0 + 14} y={HYB.LABEL_Y} textAnchor="middle" dominantBaseline="central">
          思考
        </text>
        <text className="hyb__branch" x={HYB.W - HYB.X0 - 16} y={HYB.LABEL_Y} textAnchor="middle" dominantBaseline="central">
          不思考
        </text>
        {Array.from({ length: THINK_ROWS }, (_, r) => {
          const first = r === 0;
          const last = r === THINK_ROWS - 1;
          return (
            <g key={`t${r}`}>
              {r > 0 && <line className="hyb__edge" x1={leftCx} y1={hybY(r - 1) + HYB.NODE_H} x2={leftCx} y2={hybY(r)} />}
              <Block
                x={HYB.X0}
                y={hybY(r)}
                w={HYB.COL_W}
                h={HYB.NODE_H}
                label={first ? s.think : last ? '答案' : undefined}
                className={first ? 'hyb__start' : last ? 'hyb__ans' : 'hyb__step'}
              />
            </g>
          );
        })}
        {Array.from({ length: SKIP_ROWS }, (_, r) => (
          <g key={`s${r}`}>
            {r > 0 && <line className="hyb__edge" x1={rightCx} y1={hybY(r - 1) + HYB.NODE_H} x2={rightCx} y2={hybY(r)} />}
            {r === 0 ? (
              <Block x={HYB.RIGHT_X} y={hybY(0)} w={HYB.COL_W} h={HYB.NODE_H} tone="accent" hl="skip" label={s.skip} className="hyb__skip" />
            ) : (
              <Block x={HYB.RIGHT_X} y={hybY(r)} w={HYB.COL_W} h={HYB.NODE_H} label="答案" className="hyb__ans" />
            )}
          </g>
        ))}
        <text className="hyb__note" x={rightCx} y={hybY(SKIP_ROWS) + HYB.NODE_H / 2} textAnchor="middle" dominantBaseline="central">
          {`少写 ${THINK_STEPS + 1} 格`}
        </text>
      </Board>
      <div className="hyb__read mono">
        <p className="hyb__row" data-hl="who">
          {'谁决定：'}
          <b data-v="who">{s.who}</b>
        </p>
        <p className="hyb__row" data-hl="cost">
          {'额外开销：'}
          <b data-v="cost">{s.cost}</b>
        </p>
      </div>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/hybrid-panels.test.tsx`
Expected：`Tests  5 passed (5)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- HybridPanel（hybrid-thinking 的「图示」：用户开关、模型自己选、外部路由） ---------- */
.hyb__edge { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .hyb__q .viz-block__label, .viz-svg .hyb__dec .viz-block__label { font-size: 9px; }
.viz-svg .hyb__start .viz-block__label, .viz-svg .hyb__skip .viz-block__label, .viz-svg .hyb__ans .viz-block__label { font-size: 8px; }
.viz-svg .hyb__branch { font-size: 8.5px; font-weight: 700; fill: var(--text-2); }
.viz-svg .hyb__note { font-size: 8.5px; fill: var(--accent); font-weight: 600; }
.hyb__read { margin: 0; font-size: 0.78rem; line-height: 1.7; }
.hyb__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.hyb__read b { color: var(--accent); }
.hyb__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

做决定的一格和不思考的第一格用 `Block` 的 `tone="accent"`，字是 `--on-accent`（`Block` 的通用规则）；外部路由的那一格是 `dashed`，虚线由 `Block` 画。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/hybrid-panels.test.tsx`，看到失败后恢复（先 `cp src/lib/hybrid-panels.ts .superpowers/sdd/6c-logs/hybrid-panels.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
- 外部路由也写成没有额外开销：`cost: '多一次判断'` 改成 `cost: '没有'`：`2 failed`。
- 思考那一边少画一步：`export const THINK_STEPS = 3;` 改成 `export const THINK_STEPS = 2;`：`2 failed`。
- 路由器画在模型里面（不是虚线框）：`decide: '路由器选模式', external: true` 改成 `decide: '路由器选模式', external: false`：`2 failed`。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `HybridPanel`（hybrid-thinking 的 Compare 面板，静态）：`<HybridPanel kind="switch|self|route" />`，一个模型既能思考也能不思考时谁来决定：上面是题目和做决定的一格（用户的标记、模型写的第一个 token、模型外面的路由器，路由器是虚线框），下面分成两边，左边思考（第一格、3 步推理、答案），右边不思考（主色的第一格：空思考块、`</think>`、不思考模式，然后是答案）。读数是谁决定和额外开销。数据和几何在 `src/lib/hybrid-panels.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `hyb__` 一节。本页没有手撕，联动只连图、读数和维度表。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  72 passed (72)`、`Tests  496 passed (496)`；pytest `294 passed`；`47 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`579 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/hybrid-panels.ts src/components/viz/HybridPanel.tsx tests/unit/hybrid-panels.test.tsx src/styles/viz.css README.md
git commit -m "feat: HybridPanel figure for hybrid-thinking (user switch, model's own choice, outside router)"
```

---

### Task 4: hybrid-thinking 知识点（页面 + E2E，没有手撕），从 r1-style-rl 指过来

**推荐模型：** standard（内容照抄；改一个已有页面的 `related`）

**Files:**
- Create: `tests/e2e/hybrid-thinking.spec.ts`、`src/content/topics/reasoning/hybrid-thinking.mdx`
- Modify: `src/content/topics/reasoning/r1-style-rl.mdx`（`related`）、`README.md`（联动 key）

**Interfaces:**
- Consumes：Task 3 的 `HybridPanel`；Compare 的 `columns[].hl`。
- Produces：
  - 页面 `reasoning/hybrid-thinking`，题目 id：`hybrid-switch`（概念）、`hybrid-learn`（开放）、`hybrid-compare`（对比）、`hybrid-route-calc`（计算）、`hybrid-leakage`（开放）。没有 `## 手撕` 一节，也没有手撕题（D 表）。
  - Task 6 改它的 `related` 和 `hybrid-switch` 的一句，Task 8 再改 `related`；那三处的原文是本任务写的。
  - Task 8 改 r1-style-rl 的 `related` 时，原文是本任务改出来的那一行。

- [ ] **Step 1: 写失败的 E2E**

新建 `tests/e2e/hybrid-thinking.spec.ts`：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/hybrid-thinking/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('the user flag, the first token and an outside router decide; the skipping side starts with an empty block, </think> or the no-think mode', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['用户开关', '模型自己选', '外部路由']);
  await expect(page.locator('.hyb__dec')).toHaveText(['按用户的标记', '第一个 token', '路由器选模式']);
  await expect(page.locator('.hyb__skip')).toHaveText(['空思考块', '</think>', '不思考模式']);
  await expect(page.locator('.hyb__start')).toHaveText(['<think>', '开始推理', '思考模式']);
  await expect(page.locator('[data-v="who"]')).toHaveText(['用户', '模型自己', '外面的路由器']);
  await expect(page.locator('[data-v="cost"]')).toHaveText(['没有', '没有', '多一次判断']);
  for (const name of ['用户开关', '模型自己选', '外部路由']) {
    await expect(panel(page, name).locator('.hyb__step')).toHaveCount(3);
    await expect(panel(page, name).locator('.hyb__ans')).toHaveCount(2);
    await expect(panel(page, name).locator('.hyb__note')).toHaveText('少写 4 格');
  }
  await expect(panel(page, '外部路由').locator('.hyb__dec--ext')).toHaveCount(1);
  await expect(page.locator('.hyb__dec--ext')).toHaveCount(1);
});

test('pointing at a decision lights all three decisions, their readouts and the deciding column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, '模型自己选').locator('.hyb__dec'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="who"][data-hl-on]')).toHaveCount(6);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('谁来决定');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('[data-hl-on]')).toHaveCount(10);
});

test('the skipping blocks light together, and the overhead readout lights its column', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  await point(panel(page, '用户开关').locator('.hyb__skip'), mobile);
  await expect(page.locator('.hyb__skip[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
  const cost = panel(page, '外部路由').locator('.hyb__row[data-hl="cost"]');
  await cost.scrollIntoViewIfNeeded();
  await point(cost, mobile);
  await expect(page.locator('.hyb__row[data-hl-on]')).toHaveCount(3);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('额外开销');
  await expect(page.locator('[data-hl-on]')).toHaveCount(7);
});

test('the page has no hand-written code, the comparison question links back to the figure, and the router question adds up', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.ac')).toHaveCount(0);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-qid="hybrid-route-calc"]')).toContainText('1980');
  await expect(page.locator('.article')).toContainText('「R1 式 RL：推理模型是怎么训出来的」那一页');
});

test('the decisions and the skipping blocks keep the accent colour in dark mode, and only the router is dashed', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  for (const name of ['用户开关', '模型自己选', '外部路由']) {
    expect(await panel(page, name).locator('.hyb__dec .viz-block__rect').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
    expect(await panel(page, name).locator('.hyb__skip .viz-block__rect').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  }
  await expect(panel(page, '外部路由').locator('.hyb__dec .viz-block__rect')).toHaveAttribute('stroke-dasharray', '4 3');
  await expect(panel(page, '用户开关').locator('.hyb__dec .viz-block__rect')).not.toHaveAttribute('stroke-dasharray', /.+/);
  expect(await panel(page, '外部路由').locator('[data-v="cost"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the panels sit side by side on desktop and stack on mobile, the figures fit, and r1-style-rl points here', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, '用户开关').locator('.cmp__panel').boundingBox())!;
  const c = (await panel(page, '外部路由').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') expect(c.y).toBeGreaterThan(a.y + a.height - 1);
  else expect(Math.abs(c.y - a.y)).toBeLessThan(1);
  await expectFiguresFit(page);
  await page.goto('reasoning/r1-style-rl/');
  await expect(page.locator('#related a[href$="reasoning/hybrid-thinking/"]')).toHaveCount(1);
});
```

- [ ] **Step 2: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/hybrid-thinking.spec.ts`
Expected：`47 page(s) built`；`12 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 3: 写页面**

新建 `src/content/topics/reasoning/hybrid-thinking.mdx`：

```mdx
---
title: 思考 / 不思考混合模式与推理强度
module: reasoning
order: 8
summary: 推理模型每道题都长篇思考，简单题上又慢又贵。混合思考让一个模型既能思考也能不思考，关键是谁来决定：用户在提示里加标记、模型用第一个 token 自己选，或者模型外面的路由器先判断。不思考的一边能省下大部分 token，代价是判错的题、思考模式本身略降，以及「说不思考却还在推理」
keyPoints:
  - 三种决定方式：用户开关（Qwen3，2505.09388：提示里写 `/think` 或 `/no_think`，不思考时写一个空的思考块；`gpt-oss`，2508.10925：系统提示里写推理强度）；模型自己选（`AdaptThink`，2505.13417；`Thinkless`，2505.13379：用 RL 学第一个 token 选哪种模式）；外部路由（`ThinkSwitcher`，2505.14183：一个轻量的路由器先读题目）
  - 用户开关怎么训：Qwen3 在推理 RL 之后做「思考模式融合」，用思考和不思考两种数据继续 SFT，不思考的样本保留空的思考块；32B 模型在 AIME 2024 上的思考模式从 83.8 降到 81.9，论文推测是训了更多通用任务的代价
  - 模型自己选怎么训：`AdaptThink` 在准确率不低于参考模型的约束下多选不思考，只有不思考和思考的准确率差距小于 $\delta$ 的题才会被推向不思考；`Thinkless` 把控制 token 的 loss 和回答的 loss 分开归一化，防止训练初期塌到一种模式
  - 「不思考」不一定没在推理：`AdaptThink` 的 7B 模型选了不思考的回答里，带思考特征的比例从 0.9% 升到 4.2%；2601.04805 指出用 RL 训混合模型时，模型会被判成没思考、实际还在推理，拿到错的奖励
stats:
  - { value: "53%", label: "2505.13417：1.5B 蒸馏模型在三个数学数据集上平均回答长度减少的比例，准确率同时高 2.4 个百分点" }
  - { value: "88.7 → 98.9", label: "2505.09388：32B 模型按标记切换模式的准确率，思考模式融合之后、通用 RL 之后" }
  - { value: "50%–90%", label: "2505.13379：1.5B 蒸馏模型在 Minerva Algebra、MATH-500、GSM8K 等基准上长推理的使用减少的比例" }
questions:
  - id: hybrid-switch
    type: 概念
    q: 一个模型怎么同时支持思考和不思考？Qwen3 的用户开关是怎么训出来的？推理强度分级又是怎么回事？
    a: |
      **Qwen3 的用户开关**（2505.09388 §4.3）。后训练分四个阶段，第 3 阶段「思考模式融合」在推理 RL 之后的模型上继续 SFT：

      - 数据里同时有思考和不思考两种样本。思考的样本由第 2 阶段的模型自己拒绝采样得到，免得 SFT 把推理能力拉低；不思考的样本覆盖代码、数学、指令跟随、多语言、写作、问答、角色扮演等任务。
      - 用户在提问或系统消息里写 `/think`、`/no_think` 选模式。不思考的样本在回答里保留一个空的思考块，输出格式和思考时一样；开发者也可以直接在模板里接上一个空思考块，让模型不思考。
      - 默认是思考模式，所以有一部分思考样本不带标记；多轮对话里随机插入几个标记，回答按最后一个标记来。

      论文的表 22 给了这一步的代价：32B 模型按标记切换的准确率在第 3 阶段之后是 88.7，第 4 阶段（通用 RL）之后到 98.9；但难题上的思考模式变差了，AIME 2024 从 83.8 降到 81.9、再到 81.4。论文推测是训练覆盖了更多通用任务，削弱了处理复杂问题的专门能力，并说为了通用性接受了这个取舍。

      **推理强度分级。** `gpt-oss`（2508.10925）支持低、中、高三档推理强度，在系统提示里写「Reasoning: low」这样的关键词切换。模型卡还说没有对 CoT 直接施加优化压力，以便之后监控。

      - 2026 年的 2611.32131 比较了怎么训这种档位：带长度惩罚的 RL 能可靠地压缩单一策略（AIME 2025 上思考少 70%，准确率不降），但几个档位一起训时会塌到一起；多教师的 on-policy 蒸馏能把档位分开。作者把原因归到训练信号：序列级奖励分不清某个档位特有的行为和各档共有的行为。摘要也说，这种分开只在训练见过的状态上成立，不迁移到没见过的 agent 任务。
      - 2026 年的 Gemma 4 技术报告（2607.02770）也加入了思考模式。
  - id: hybrid-learn
    type: 开放
    q: 怎么让模型自己学会什么时候思考、什么时候直接答？模型自己选和外部路由各有什么做法？
    a: |
      **起点：不思考在简单题上就够了。** 2504.09858 用提示跳过思考（预填一句「我已经想完了」再关上思考块，称为 `NoThinking`），在 `DeepSeek-R1-Distill-Qwen-32B` 上发现，控制 token 数时它在 7 个推理数据集上胜过思考，低预算时差得更多，例如 700 个 token 时 `AMC 2023` 上 51.3 对 28.9。所以「每题都思考」并不划算，难的是事先知道哪些题可以不想。

      **模型自己选（RL）。**

      1. `AdaptThink`（2505.13417）：提示以 `<think>` 结尾，模型的第一个 token 是 `</think>` 就是不思考。目标是在平均准确率不低于参考模型的约束下，尽量多选不思考；换成拉格朗日形式后，优势是「选了不思考就加 $\delta$」再加上奖励减去参考模型的平均奖励。训练初期模型几乎不会选不思考，所以用重要性采样让一半样本以 `</think>` 开头、一半以正常的推理开头。`DeepSeek-R1-Distill-Qwen-1.5B` 上，三个数学数据集的平均回答长度减少 53%，准确率高 2.4 个百分点。
      2. `Thinkless`（2505.13379）：两个控制 token，`<short>` 和 `<think>`，先用长、短两种回答做热身 SFT，再做 RL；奖励是答对的短回答 1、答对的长回答 $1 - \gamma$、答错 −1。普通 GRPO 里控制 token 只是几千个 token 里的一个，按长度归一化后梯度又弱又偏，训练初期就塌到短回答（长回答在 120 步内降到 10 条以下）；`Thinkless` 把控制 token 和回答分开归一化，控制 token 乘一个系数 $\alpha$（论文取 1/1000）。摘要说长推理的使用减少 50% 到 90%。
      3. 2026 年的 2608.20256 让第一个 token 在不思考、短、长三种模式里选，在 GRPO 里学，每种模式有硬性的 token 上限。在 MATH 上训的一个 1.5B 蒸馏模型上，3 个种子平均：MATH-500 准确率 0.782（底座 0.796），平均回答长度从 4796 降到 2811 个 token；短模式比长模式更准，作者认为路由按难度分了题。

      **外部路由。** 不改模型，在外面加一个判断。`ThinkSwitcher`（2505.14183）训练一个轻量的切换模块，监督信号来自每种模式在题目上的相对表现；摘要说计算成本降 20% 到 30%，复杂任务上的准确率保持得很高。2026 年的 2606.23181（`DART`）不训练：先采两份便宜的不思考草稿，一致就直接作答，不一致再按草稿的熵给思考预算；摘要说多数设置下保持或提高「总是思考」的准确率，思考 token 少 32% 到 73%。

      **怎么选。** 外部路由不动模型，换模型也能用，但多一次判断，而且只看题目、看不到模型做到一半的状态；模型自己选不多花开销，但要 RL 训练，还要防模式塌缩和下面说的「偷偷思考」。
  - id: hybrid-compare
    type: 对比
    q: 对照本页「图示」一节，三个面板里分别是谁来决定思考还是不思考？不思考的那一边从哪一格开始？哪种做法多花了开销？
    a: |
      - **用户开关**：题目里带着用户的标记，做决定的一格是「按用户的标记」。不思考的一边从「空思考块」开始：格式和思考时一样，只是块里没有内容，接着就是答案。额外开销没有。
      - **模型自己选**：做决定的一格是「第一个 token」，由模型自己写。不思考的一边第一格就是 `</think>`，思考的一边第一格是「开始推理」。额外开销也没有，决定就是生成的一部分。
      - **外部路由**：做决定的是模型外面的路由器（虚线框），它选「思考模式」或「不思考模式」。这是三种里唯一多花开销的，读数写的是「多一次判断」。

      三个面板的两边一样长：思考的一边是第一格、3 步推理和答案，不思考的一边少写 4 格。三种做法的区别只在分叉点由谁决定、在哪里决定；省下的 token 是一样的。
  - id: hybrid-route-calc
    type: 计算
    q: 一个路由器每道题先花 200 个 token 判断，把 40% 的题送去思考（平均 4000 个 token），其余直接答（平均 300 个 token）。和总是思考比，平均每题用多少 token？送去直接答的题里如果有 10% 其实要思考才答得对，准确率损失多少？
    a: |
      平均每题的 token：

      $$
      200 + 0.4 \times 4000 + 0.6 \times 300 = 1980
      $$

      总是思考是 4000 个，所以用量乘上 $1980 / 4000 \approx 0.5$。

      路由器值不值，看送去思考的比例 $p$：$200 + 4000p + 300(1 - p) < 4000$，即 $p < 3500 / 3700 \approx 0.95$。几乎所有题都要思考时，判断本身的 200 个 token 就白花了。

      准确率：直接答的题占 60%，其中 10% 答错，损失是 $0.6 \times 0.1 = 6$ 个百分点（假设这些题思考时能答对）。路由器判错的代价就落在这里：把难题送去直接答。所以评估路由器时要同时看 token 和准确率，不能只看平均长度。
  - id: hybrid-leakage
    type: 开放
    q: 混合模型说自己「不思考」时，真的没在推理吗？怎么判断？用 RL 训不思考模式时要注意什么？
    a: |
      **不一定。** 「关掉思考」和「回答里没有推理」是两回事：

      - `AdaptThink`（2505.13417）检查了选不思考的回答里带「思考特征」（反思之类的关键词）的比例：7B 模型从原来的 0.9% 升到 4.2%，1.5B 模型没有变多。论文说 RL 可能在不思考模式里激活反思，要彻底去掉可以给这类样本 0 奖励。
      - 2601.04805 把这叫作训练混合模型时的 reward hacking：模型被判成没思考、其实在推理，拿到了不该拿的奖励。它不用 SFT，而是按同一道题思考时最终解答部分的长度，给不思考的回答设各自的长度上限；摘要说 token 用量比几个 1.5B、7B 的底座少约 50%。
      - Qwen3 的思考模式融合也有代价：难题上的思考模式略降（见本页「图示」一节的表）。

      **之后的证据。**

      - 2026 年的 2609.28682 用因果中介的方法审计在不思考模式下的后训练：沿一个从底座推出的激活方向干预，摘要说泄漏真实存在、有因果作用而且很大，在 9 个不思考模式增益为正的检查点上，泄漏占增益的 42% 到 79%。
      - 2026 年的 2610.14270 在 `Qwen3-1.7B`、`4B`、`8B` 的不思考模式下用 GRPO 训：准确率升高的同时回答变长、反思变多，内部激活向思考模式移动；摘要说在 `Qwen3-8B` 上把一个和思考相关的低维激活子空间换回原模型的值，去掉了大部分 RL 增益。这两篇的结论方向一致。
      - 2026 年的 2610.11765 认为「关掉思考模式」和「没有长轨迹」都不是可靠的代理，用空思考率、问题与答前文字的相关度、评审判定的显式推理率三个指标，在 6 个模型上发现显式的「不要思考」指令不能可靠地去掉可见的推理，答案越开放推理越普遍。

      **实践上的含义。** 评估「不思考」的增益时，不要只看模式标记，要看回答里有没有推理、长度变没变；做 RL 时给不思考的回答设长度上限，或对检测到的隐式推理不给奖励；比较不思考模式的 RL 增益时，要排除「其实是把思考模式搬了过来」。
related: [r1-style-rl]
papers:
  - { title: "Reasoning Models Can Be Effective Without Thinking", arxiv: "2504.09858", year: 2025 }
  - { title: "Qwen3 Technical Report", arxiv: "2505.09388", year: 2025 }
  - { title: "Thinkless: LLM Learns When to Think", arxiv: "2505.13379", year: 2025 }
  - { title: "AdaptThink: Reasoning Models Can Learn When to Think", arxiv: "2505.13417", year: 2025 }
  - { title: "ThinkSwitcher: When to Think Hard, When to Think Fast", arxiv: "2505.14183", year: 2025 }
  - { title: "gpt-oss-120b & gpt-oss-20b Model Card", arxiv: "2508.10925", year: 2025 }
  - { title: "Thinking-Based Non-Thinking: Solving the Reward Hacking Problem in Training Hybrid Reasoning Models via Reinforcement Learning", arxiv: "2601.04805", year: 2026 }
  - { title: "DART: Draft-Agreement Routing for Training-Free Adaptive Thinking Budgets in Hybrid Reasoning Models", arxiv: "2606.23181", year: 2026 }
  - { title: "Gemma 4 Technical Report", arxiv: "2607.02770", year: 2026 }
  - { title: "Learning When to Think: Adaptive Reasoning for Test-Time Compute Allocation", arxiv: "2608.20256", year: 2026 }
  - { title: "Thinking Leakage: A Causal Audit of NoThink Post-Training in Hybrid Reasoning Models", arxiv: "2609.28682", year: 2026 }
  - { title: "Thinking Inertia: LLMs Keep Thinking When Told Not To", arxiv: "2610.11765", year: 2026 }
  - { title: "The Thinking Leakage in Reinforcement Learning for LLMs", arxiv: "2610.14270", year: 2026 }
  - { title: "Rethinking Reasoning Effort Training in Large Language Models: On-Policy Distillation or Reinforcement Learning?", arxiv: "2611.32131", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import HybridPanel from '@/components/viz/HybridPanel';

## 直觉

推理模型的长篇思考是 RL 训出来的（见「R1 式 RL：推理模型是怎么训出来的」那一页），可它对每道题都这么想：问「2 + 3 等于几」也要先写一大段。分开部署一个思考模型和一个不思考的模型又贵又麻烦，于是有了混合思考：一个模型两种模式都会，每道题走其中一边。

省下的 token 都在不思考的那一边，真正的问题是谁来决定走哪一边：用户最清楚自己要不要等，模型最清楚自己会不会，外面的路由器则不用动模型。

<mark>混合思考的难点不在「不思考」本身，而在分叉点：谁决定、凭什么决定，以及决定了不思考以后，模型是不是真的没在推理。</mark>

## 图示

<Compare
  label="一个模型既能思考也能不思考时，谁来决定走哪一边"
  legend={[
    { tone: 'accent', label: '做决定的一格、不思考那一边的第一格' },
    { tone: 'muted', label: '题目、推理的步骤、答案' },
  ]}
  legendNote="左边思考：第一格、3 步推理、答案；右边不思考：第一格之后直接作答"
  corner="做法"
  mobile="stack"
  columns={[
    { label: '谁来决定', key: true, hl: 'who' },
    { label: '要不要训练' },
    { label: '额外开销', hl: 'cost' },
    { label: '典型失败' },
  ]}
  rows={[
    { name: '用户开关', cells: ['用户的标记', '两种数据一起 SFT', '没有', '思考模式略降'] },
    { name: '模型自己选', cells: ['第一个 token', 'RL 学何时思考', '没有', '模式塌缩、偷偷推理'] },
    { name: '外部路由', cells: ['外面的路由器', '训一个路由器', '多一次判断', '难题判成简单'] },
  ]}
>
  <ComparePanel name="用户开关" note="提示里的标记决定">
    <HybridPanel kind="switch" />
  </ComparePanel>
  <ComparePanel name="模型自己选" note="模型写的第一个 token 决定" from="交给模型">
    <HybridPanel kind="self" />
  </ComparePanel>
  <ComparePanel name="外部路由" note="模型外面的路由器先判断" from="挪到外面">
    <HybridPanel kind="route" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到做决定的一格上（手机上点一下），三个面板的这一格、第一行读数和表格的「谁来决定」一列一起高亮；移到不思考那一边的第一格上，三个面板的这一格一起高亮；移到第二行读数上，三个面板的这一行和「额外开销」一列一起高亮。

示意：两边的长度是假设的。三个面板各举一类做法：用户开关照 Qwen3（2505.09388），模型自己选照 `AdaptThink`（2505.13417，`Thinkless` 用的是两个控制 token），外部路由照 `ThinkSwitcher`（2505.14183）。表里的「典型失败」：Qwen3 的思考模式在难题上略降；`Thinkless` 指出普通 GRPO 会塌到一种模式，`AdaptThink` 发现不思考的回答里仍有少量推理；路由器只看题目，会把难题判成简单题。

  </Fragment>
</Compare>

## 推导

**`AdaptThink` 什么时候推向不思考。** 记 $e$ 为结束思考的 token（`</think>`），$y_1$ 是模型写的第一个 token，$R$ 是答对与否的奖励，$\bar R_\text{ref}(x)$ 是参考模型在题目 $x$ 上的平均奖励。约束「准确率不低于参考模型」换成拉格朗日形式以后，每条回答的优势是：

$$
A = \delta \cdot \mathbf{1}(y_1 = e) + R - \bar R_\text{ref}
$$

把一组回答按模式分开，思考和不思考的平均优势分别是：

$$
\begin{aligned}
\bar A_\text{思考} &= \bar R_\text{思考} - \bar R_\text{ref} \\
\bar A_\text{不思考} &= \delta + \bar R_\text{不思考} - \bar R_\text{ref}
\end{aligned}
$$

只有 $\bar A_\text{不思考}$ 既大于 0、又大于 $\bar A_\text{思考}$ 时，选 $e$ 的概率才会上升，也就是

$$
\bar R_\text{不思考} + \delta > \max(\bar R_\text{ref}, \bar R_\text{思考})
$$

所以 $\delta$ 是愿意为省 token 让出的准确率：不思考和思考（以及参考模型）的准确率差距小于 $\delta$ 的题，才会被推向不思考。论文取 $\delta = 0.05$；$\delta$ 越大，越多的题走不思考，回答越短。

**`Thinkless` 为什么要分开归一化。** 普通 GRPO 把一条回答的 $T + 1$ 个 token（1 个控制 token 加 $T$ 个回答 token）一起平均，控制 token 的权重是 $1/(T+1)$：长回答里它几乎没有分量，而且长、短回答的 $T$ 差很多，`<think>` 比 `<short>` 学得更慢。`Thinkless` 让控制 token 单独占一项，乘一个和长度无关的系数 $\alpha$，回答部分再按自己的长度平均。

<Callout type="warn">
本页模型自己选的结果来自 1.5B、7B 的蒸馏模型和数学题（`AdaptThink`、`Thinkless`、2601.04805），Qwen3 的数字来自它自己的 32B 模型。这些方法在别的任务、更大的模型上省多少、掉多少，各论文没有给出统一的比较。
</Callout>
```

- [ ] **Step 4: 已有页面的 `related`**

`src/content/topics/reasoning/r1-style-rl.mdx`：

原文：

```mdx
related: [grpo-variants, rl-reasoning-boundary]
```

改成：

```mdx
related: [grpo-variants, rl-reasoning-boundary, hybrid-thinking]
```

（本页「直觉」第一段已经指向「R1 式 RL：推理模型是怎么训出来的」那一页。r1-style-rl 正文不加指向本页的句子，前沿文件 D 节只要求 `related`。）

- [ ] **Step 5: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/hybrid-thinking.spec.ts`
Expected：`48 page(s) built`；`12 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 6: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
hybrid-thinking 的 `who`（三个面板做决定的一格、读数的第一行和维度表的「谁来决定」一列）、`skip`（不思考那一边的第一格）、`cost`（读数的第二行和「额外开销」一列），这一页没有手撕，key 只连图、读数和维度表；mlp-backprop 的计算图节点
```

- [ ] **Step 7: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  496 passed (496)`；pytest `294 passed`（本页没有解法）；`48 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`593 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 62、对比 36、计算 33、开放 39、手撕 30，共 200 题。

Run: `grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立" src/content/topics/reasoning/hybrid-thinking.mdx`
Expected：没有输出。

页面里按 id 引用的论文都在 `papers` 里（「6b 审核后确认的事实」）：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; listed=set(re.findall(r"arxiv: \"([0-9.]+)\"",fm)); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-listed))' src/content/topics/reasoning/hybrid-thinking.mdx
```

Expected：打印 `[]`。

- [ ] **Step 8: 人工看一遍**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`，打开 `http://127.0.0.1:4399/reasoning/hybrid-thinking/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停一次；悬停细线时对准透明命中路径上的点，不要对准 `g` 的包围盒中心：
- 1280 宽：三个面板并排。每个面板最上面是题目，下面一格主色的做决定的格子（外部路由的是虚线框），再往下分成两边：左边「思考」一列 5 格（第一格、3 步、答案），右边「不思考」一列 2 格（主色的第一格、答案），右下写「少写 4 格」。读数两行：谁决定、额外开销。维度表 3 行 4 列，「谁来决定」一列加粗。
- 鼠标移到做决定的一格上：三个面板的这一格、第一行读数和「谁来决定」一列一起高亮。移到不思考的第一格上：三个面板的这一格一起高亮。移到第二行读数上：三行读数和「额外开销」一列一起高亮。
- `hybrid-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」；`hybrid-route-calc` 的答案算出 1980。推导一节的四个公式没有被截断。
- 390 宽：三个面板上下排列；展开所有答案，页面没有横向滚动；公式不在自己的框里滚动。
- 暗色主题：做决定的一格和不思考的第一格是主色，格子里的字看得清。
- 页面底部「相关知识点」有 r1-style-rl，r1-style-rl 底部也链回本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 9: 提交**

```bash
git add tests/e2e/hybrid-thinking.spec.ts src/content/topics/reasoning/hybrid-thinking.mdx src/content/topics/reasoning/r1-style-rl.mdx README.md
git commit -m "feat: hybrid-thinking topic (user switch, model's own choice, outside router) with E2E; link it from r1-style-rl"
```

---

### Task 5: thinking-budget 的图（`BudgetStepper`）

**推荐模型：** standard（解码循环和 Task 6 的 Python 是同一个，注意上限和下限的比较是 `<`）

**Files:**
- Create: `src/lib/budget-forcing.ts`、`src/components/viz/BudgetStepper.tsx`、`tests/unit/budget-forcing.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `bfs__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Stepper`（`steps: StepDef[]`，子元素是 `(step) => …`）、`Board`。
- Produces：
  - `src/lib/budget-forcing.ts`：`END`、`WAIT`、`ANSWER_PREFIX`、`THINK`；`SEGMENTS = [8, 3, 2]`、`CAP = 5`、`FLOOR = 13`；`scriptedThinker(segments)`；`budgetForcing(next, maxThink = null, minThink = 0)` 返回 `{ thinking, waits, tail }`（下限超过上限时抛错）；`lanes()`（`free`、`cap`、`floor` 三条）；`BUDGET_STEP_COUNT = 5`、`visibleTokens(step, lane)`、`showReadout(step)`；几何 `BF`、`CELL_W`、`BF_H`、`laneY(lane)`、`tokenBoxes(tokens)`。
  - `src/components/viz/BudgetStepper.tsx`：`BUDGET_STEPS`（5 步的标题和说明）、命名导出的纯组件 `BudgetFigure({ step })`、默认导出 `BudgetStepper`（页面里用 `client:visible`）。根元素 `div.bfs[data-step]`；每条是 `g.bfs__lane[data-lane]`（还没画到的加 `bfs__lane--todo`）；token 是 `g.bfs__tok`（「Wait」加 `--wait`，被强制接上的两格加 `--forced`，自己写的 `</think>` 加 `--end`）；上限、下限的竖线是 `g.bfs__mark`；最后一步的读数 `p.bfs__row[data-lane]` 里 `b[data-v="len"]`、`b[data-v="waits"]`。
  - 联动 key：`wait`（两个「Wait」、读数里下限那一行）、`cap`（被强制接上的 `</think>` 和「Final Answer:」、读数里上限那一行）。Task 6 的代码用同样的 key。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/budget-forcing.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { BudgetFigure, BUDGET_STEPS } from '../../src/components/viz/BudgetStepper';
import { ANSWER_PREFIX, BF, budgetForcing, CAP, END, FLOOR, lanes, scriptedThinker, showReadout, THINK, tokenBoxes, visibleTokens, WAIT } from '../../src/lib/budget-forcing';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('budget-forcing data', () => {
  it('without a budget the toy model thinks 8 tokens and ends by itself', () => {
    const r = budgetForcing(scriptedThinker());
    expect(r.thinking).toEqual(Array(8).fill(THINK));
    expect(r.waits).toBe(0);
    expect(r.tail).toEqual([END]);
  });
  it('a cap of 5 cuts the thinking at 5 tokens and forces the end marker and the answer prefix', () => {
    const r = budgetForcing(scriptedThinker(), CAP);
    expect(r.thinking).toHaveLength(5);
    expect(r.tail).toEqual([END, ANSWER_PREFIX]);
    // 上限正好等于模型想写的长度时，循环先到上限，结束标记是强制接上的；多 1 个才轮到模型自己结束
    expect(budgetForcing(scriptedThinker(), 8).tail).toEqual([END, ANSWER_PREFIX]);
    expect(budgetForcing(scriptedThinker(), 9).tail).toEqual([END]);
  });
  it('a floor of 13 suppresses the end twice, appending Wait at positions 8 and 12, and stops at 15 tokens', () => {
    const r = budgetForcing(scriptedThinker(), null, FLOOR);
    expect(r.thinking).toHaveLength(15);
    expect(r.waits).toBe(2);
    expect(r.thinking.flatMap((t, i) => (t === WAIT ? [i] : []))).toEqual([8, 12]);
    expect(r.tail).toEqual([END]);
    // 正好在下限结束时不追加
    expect(budgetForcing(scriptedThinker(), null, 8).waits).toBe(0);
    expect(budgetForcing(scriptedThinker(), null, 9).waits).toBe(1);
  });
  it('a floor above the cap is rejected; with both set the cap still wins', () => {
    expect(() => budgetForcing(scriptedThinker(), 5, 6)).toThrow();
    const r = budgetForcing(scriptedThinker(), 10, 10);
    expect(r.thinking).toHaveLength(10);
    expect(r.waits).toBe(1);
    expect(r.tail).toEqual([END, ANSWER_PREFIX]);
  });
  it('the steps reveal one lane after another and the readout only at the end', () => {
    expect([0, 1, 2, 3, 4].map((s) => [visibleTokens(s, 0), visibleTokens(s, 1), visibleTokens(s, 2)])).toEqual([
      [9, 0, 0],
      [9, 7, 0],
      [9, 7, 9],
      [9, 7, 16],
      [9, 7, 16],
    ]);
    expect([0, 1, 2, 3, 4].map(showReadout)).toEqual([false, false, false, false, true]);
    expect(BUDGET_STEPS).toHaveLength(5);
  });
  it('every lane fits in the board', () => {
    for (const l of lanes()) {
      const boxes = tokenBoxes([...l.result.thinking, ...l.result.tail]);
      const last = boxes[boxes.length - 1];
      expect(last.x + last.w).toBeLessThanOrEqual(BF.W);
    }
  });
});

describe('BudgetFigure', () => {
  it('step 1 draws only the free lane: 8 tokens and a natural end', () => {
    const out = renderToStaticMarkup(<BudgetFigure step={0} />);
    expect(count(out, /class="bfs__tok"/g)).toBe(8);
    expect(count(out, /class="bfs__tok bfs__tok--end"/g)).toBe(1);
    expect(out).not.toContain('bfs__tok--forced');
    expect(out).not.toContain('bfs__read');
    expect(count(out, /bfs__lane--todo/g)).toBe(2);
    expect(out).not.toContain('<!-- -->');
  });
  it('step 2 adds the capped lane: the forced end and the answer prefix carry the cap key, and the cap line is drawn', () => {
    const out = renderToStaticMarkup(<BudgetFigure step={1} />);
    expect(count(out, /<g class="bfs__tok bfs__tok--forced" data-hl="cap">/g)).toBe(2);
    expect(out).toContain('>Final Answer:</text>');
    expect(out).toContain('>上限 5</text>');
    expect(out).not.toContain('bfs__tok--wait');
  });
  it('step 3 stops at the first Wait, step 4 shows both Waits and the floor line, step 5 adds the readout', () => {
    expect(count(renderToStaticMarkup(<BudgetFigure step={2} />), /<g class="bfs__tok bfs__tok--wait" data-hl="wait">/g)).toBe(1);
    const four = renderToStaticMarkup(<BudgetFigure step={3} />);
    expect(count(four, /<g class="bfs__tok bfs__tok--wait" data-hl="wait">/g)).toBe(2);
    expect(four).toContain('>下限 13</text>');
    expect(four).not.toContain('bfs__read');
    const five = renderToStaticMarkup(<BudgetFigure step={4} />);
    expect(five).toContain('<p class="bfs__row" data-lane="free">不加预算：思考 <b data-v="len">8</b> 个 token，追加 <b data-v="waits">0</b> 次「Wait」，自己结束</p>');
    expect(five).toContain('<p class="bfs__row" data-lane="cap" data-hl="cap">上限 5：思考 <b data-v="len">5</b> 个 token，追加 <b data-v="waits">0</b> 次「Wait」，被截断</p>');
    expect(five).toContain('<p class="bfs__row" data-lane="floor" data-hl="wait">下限 13：思考 <b data-v="len">15</b> 个 token，追加 <b data-v="waits">2</b> 次「Wait」，自己结束</p>');
    expect(five).not.toContain('<!-- -->');
    expect(() => renderToStaticMarkup(<BudgetFigure step={5} />)).toThrow();
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/budget-forcing.test.tsx`
Expected：FAIL，报 `Failed to resolve import "../../src/components/viz/BudgetStepper"`（文件还不存在）。

- [ ] **Step 3: 实现数据、解码循环和几何**

新建 `src/lib/budget-forcing.ts`：

```ts
/**
 * thinking-budget「图示」：s1（2501.19393）的 budget forcing，在一个按脚本出 token 的玩具模型上走一遍。
 * 玩具模型：第一次想写 8 个 token 就结束思考；每被追加一次「Wait」，就再想 3 个、2 个 token（之后都是 2 个）。
 * 三种情况：不加预算；上限 5（到上限就接上 </think> 和「Final Answer:」）；下限 13（想结束时屏蔽 </think>，接上「Wait」）。
 * 和 solutions/reasoning/thinking_budget.py 的 budget_forcing 是同一个循环，测试锁定的数字相同。示意：长度是假设的。
 */

export const END = '</think>';
export const WAIT = 'Wait';
export const ANSWER_PREFIX = 'Final Answer:';
export const THINK = 't';

/** 玩具模型：第 k 次（从 0 起）开始想时要想几个 token 才结束 */
export const SEGMENTS = [8, 3, 2] as const;
export const CAP = 5;
export const FLOOR = 13;

/** 按脚本出 token：距上一个 Wait（或开头）已经写了 want 个 token 就写 </think>，否则写一个普通 token */
export function scriptedThinker(segments: readonly number[] = SEGMENTS): (thinking: readonly string[]) => string {
  return (thinking) => {
    const waits = thinking.filter((t) => t === WAIT).length;
    const want = segments[Math.min(waits, segments.length - 1)];
    const last = thinking.lastIndexOf(WAIT);
    const since = thinking.length - (last + 1);
    return since >= want ? END : THINK;
  };
}

export interface ForcingResult {
  thinking: string[];
  waits: number;
  /** 思考之后接上的：自然结束是 [</think>]，到上限被截断是 [</think>, Final Answer:] */
  tail: string[];
}

/** budget forcing 的解码循环（和 thinking_budget.py 一样）：maxThink 是上限（null 不设），minThink 是下限 */
export function budgetForcing(next: (thinking: readonly string[]) => string, maxThink: number | null = null, minThink = 0): ForcingResult {
  if (maxThink !== null && minThink > maxThink) throw new Error(`下限 ${minThink} 不能超过上限 ${maxThink}`);
  const thinking: string[] = [];
  let waits = 0;
  while (maxThink === null || thinking.length < maxThink) {
    const tok = next(thinking);
    if (tok === END) {
      if (thinking.length < minThink) {
        thinking.push(WAIT);
        waits += 1;
        continue;
      }
      return { thinking, waits, tail: [END] };
    }
    thinking.push(tok);
  }
  return { thinking, waits, tail: [END, ANSWER_PREFIX] };
}

export type LaneId = 'free' | 'cap' | 'floor';
export interface Lane {
  id: LaneId;
  label: string;
  result: ForcingResult;
}

/** 图里的三条：不加预算、上限 5、下限 13 */
export function lanes(): Lane[] {
  const t = scriptedThinker();
  return [
    { id: 'free', label: '不加预算', result: budgetForcing(t) },
    { id: 'cap', label: `上限 ${CAP}`, result: budgetForcing(t, CAP) },
    { id: 'floor', label: `下限 ${FLOOR}`, result: budgetForcing(t, null, FLOOR) },
  ];
}

/** 每一步画到哪里：第几条画了多少个 token（含结尾），以及读数出不出来 */
export const BUDGET_STEP_COUNT = 5;
export function visibleTokens(step: number, lane: number): number {
  const all = lanes()[lane];
  const n = all.result.thinking.length + all.result.tail.length;
  if (lane === 0) return n;
  if (lane === 1) return step >= 1 ? n : 0;
  if (step < 2) return 0;
  if (step === 2) return all.result.thinking.indexOf(WAIT) + 1;
  return n;
}
export const showReadout = (step: number): boolean => step === BUDGET_STEP_COUNT - 1;

/** 几何（SVG 坐标）：每条一行，左边是名字，右边一格一个 token；Wait、</think>、Final Answer: 的格子更宽 */
export const BF = {
  W: 360,
  LABEL_W: 50,
  TOP: 16,
  LANE_GAP: 34,
  CELL_H: 14,
  GAP: 2,
} as const;
export const CELL_W: Record<string, number> = { [THINK]: 14, [WAIT]: 26, [END]: 38, [ANSWER_PREFIX]: 68 };
export const BF_H = BF.TOP + 3 * BF.LANE_GAP - 6;
export const laneY = (lane: number): number => BF.TOP + lane * BF.LANE_GAP;

/** 一条里每个 token 的左边 x 和宽度 */
export function tokenBoxes(tokens: readonly string[]): { x: number; w: number }[] {
  let x = BF.LABEL_W;
  return tokens.map((t) => {
    const w = CELL_W[t];
    const box = { x, w };
    x += w + BF.GAP;
    return box;
  });
}
```

`scriptedThinker` 的参数写成 `readonly number[]`：默认值 `SEGMENTS` 是 `as const` 的只读元组，不能赋给 `number[]`。

- [ ] **Step 4: 实现组件**

新建 `src/components/viz/BudgetStepper.tsx`：

```tsx
import { ANSWER_PREFIX, BF, BF_H, BUDGET_STEP_COUNT, CAP, END, FLOOR, laneY, lanes, showReadout, tokenBoxes, visibleTokens, WAIT } from '../../lib/budget-forcing';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 5 步的标题和说明：机制照 s1（2501.19393） */
export const BUDGET_STEPS: StepDef[] = [
  {
    title: '① 不加预算：模型自己决定想多久',
    caption: `玩具模型想 8 个 token 以后写出思考结束标记 ${END}，接着作答。s1 的 budget forcing 不改权重，只在解码时盯着思考的长度：太长就截断，太短就不让它结束。`,
  },
  {
    title: `② 到上限就截断：接上 ${END} 和「${ANSWER_PREFIX}」`,
    caption: `上限是 ${CAP} 个 token。写满 ${CAP} 个时模型还没想完，解码循环直接接上思考结束标记，再接上「${ANSWER_PREFIX}」（s1 说这一句是可选的），让模型提前结束思考、给出当前最好的答案。`,
  },
  {
    title: `③ 想提前结束：屏蔽 ${END}，接上「${WAIT}」`,
    caption: `下限是 ${FLOOR} 个 token。模型写了 8 个 token 就想结束，这时还不够下限：解码循环不让 ${END} 出来，改为接上「${WAIT}」（s1 说也是可选的），鼓励模型回头检查刚才的推理。`,
  },
  {
    title: '④ 继续生成，直到过了下限',
    caption: `「${WAIT}」之后玩具模型又想了 3 个 token，还是不够 ${FLOOR} 个，再屏蔽一次、再接一个「${WAIT}」；之后想了 2 个 token，过了下限，这次 ${END} 放行。s1 说太频繁地屏蔽结束标记，会让模型陷入重复的循环，而不是接着推理。`,
  },
  {
    title: '⑤ 读数：思考了多少 token，追加了几次',
    caption: `同一个模型、同一道题：不加预算想 8 个 token；上限 ${CAP} 时被截断在 ${CAP} 个；下限 ${FLOOR} 时追加了 2 次「${WAIT}」，一共写了 15 个（「${WAIT}」也算在思考里）。上限只截断，下限只延长，两者可以一起设。`,
  },
];

if (BUDGET_STEPS.length !== BUDGET_STEP_COUNT) throw new Error('BUDGET_STEPS must match BUDGET_STEP_COUNT');

const SHORT: Record<string, string> = { [END]: END, [WAIT]: WAIT, [ANSWER_PREFIX]: ANSWER_PREFIX };

/** 第 step 步：三条 token 序列（画到这一步为止），上限和下限的竖线，最后一步出读数 */
export function BudgetFigure({ step }: { step: number }) {
  if (!(Number.isInteger(step) && step >= 0 && step < BUDGET_STEP_COUNT)) throw new Error(`step ${step} out of range`);
  const all = lanes();
  return (
    <div className="bfs" data-step={step}>
      <Board width={BF.W} height={BF_H} label={`budget forcing 第 ${step + 1} 步：${BUDGET_STEPS[step].title}`}>
        {all.map((lane, li) => {
          const tokens = [...lane.result.thinking, ...lane.result.tail];
          const boxes = tokenBoxes(tokens);
          const n = visibleTokens(step, li);
          const y = laneY(li);
          const forced = lane.result.tail.length === 2;
          const mark = li === 1 ? CAP : li === 2 ? FLOOR : null;
          const mx = mark === null ? null : boxes[mark - 1].x + boxes[mark - 1].w + BF.GAP / 2;
          return (
            <g key={lane.id} className={n === 0 ? 'bfs__lane bfs__lane--todo' : 'bfs__lane'} data-lane={lane.id}>
              <text className="bfs__name" x={0} y={y + BF.CELL_H / 2} dominantBaseline="central">
                {lane.label}
              </text>
              {tokens.slice(0, n).map((t, i) => {
                const { x, w } = boxes[i];
                const tail = i >= lane.result.thinking.length;
                const hl = t === WAIT ? 'wait' : tail && forced ? 'cap' : undefined;
                const cls = t === WAIT ? 'bfs__tok bfs__tok--wait' : tail ? (forced ? 'bfs__tok bfs__tok--forced' : 'bfs__tok bfs__tok--end') : 'bfs__tok';
                return (
                  <g key={i} className={cls} data-hl={hl}>
                    <rect x={x} y={y} width={w} height={BF.CELL_H} rx={2} />
                    {SHORT[t] && (
                      <text x={x + w / 2} y={y + BF.CELL_H / 2} textAnchor="middle" dominantBaseline="central">
                        {SHORT[t]}
                      </text>
                    )}
                  </g>
                );
              })}
              {mx !== null && n > 0 && (
                <g className="bfs__mark">
                  <line x1={mx} y1={y - 5} x2={mx} y2={y + BF.CELL_H + 3} />
                  <text x={mx} y={y - 8} textAnchor="middle">
                    {li === 1 ? `上限 ${CAP}` : `下限 ${FLOOR}`}
                  </text>
                </g>
              )}
            </g>
          );
        })}
      </Board>
      {showReadout(step) && (
        <div className="bfs__read mono">
          {all.map((lane) => (
            <p key={lane.id} className="bfs__row" data-lane={lane.id} data-hl={lane.id === 'cap' ? 'cap' : lane.id === 'floor' ? 'wait' : undefined}>
              {`${lane.label}：思考 `}
              <b data-v="len">{String(lane.result.thinking.length)}</b>
              {' 个 token，追加 '}
              <b data-v="waits">{String(lane.result.waits)}</b>
              {` 次「${WAIT}」，${lane.result.tail.length === 2 ? '被截断' : '自己结束'}`}
            </p>
          ))}
        </div>
      )}
    </div>
  );
}

/** thinking-budget 页「图示」的分步动画：同一个玩具模型在不加预算、上限、下限三种情况下的解码 */
export default function BudgetStepper() {
  return (
    <Stepper label="budget forcing：到上限就接上思考结束标记和作答前缀，没到下限时屏蔽结束标记、接上 Wait；三种情况的思考长度和追加次数" steps={BUDGET_STEPS}>
      {(step) => <BudgetFigure step={step} />}
    </Stepper>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/budget-forcing.test.tsx`
Expected：`Tests  9 passed (9)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- BudgetStepper（thinking-budget 的「图示」：budget forcing 的上限、下限和「Wait」） ---------- */
.viz-svg .bfs__name { font-size: 9.5px; font-weight: 700; fill: var(--text-2); }
.bfs__tok rect { fill: var(--surface-2); stroke: var(--viz-muted); stroke-width: 1; }
.bfs__tok--end rect { fill: var(--surface); stroke: var(--text-2); }
.bfs__tok--wait rect, .bfs__tok--forced rect { fill: var(--accent); stroke: var(--accent); }
.viz-svg .bfs__tok text { font-size: 8.5px; font-weight: 600; fill: var(--text); }
.viz-svg .bfs__tok--wait text, .viz-svg .bfs__tok--forced text { fill: var(--on-accent); }
.bfs__mark line { stroke: var(--warn-text); stroke-width: 1.2; stroke-dasharray: 3 2; }
.viz-svg .bfs__mark text { font-size: 8.5px; font-weight: 700; fill: var(--warn-text); }
.bfs__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.bfs__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.bfs__read b { color: var(--accent); }
.bfs__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

主色格里的字是 `--on-accent`，普通格子里没有字（只有 `</think>`、「Wait」「Final Answer:」写了字）；警示色只用在竖线和它上面的字上。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/budget-forcing.test.tsx`，看到失败后恢复（先 `cp src/lib/budget-forcing.ts .superpowers/sdd/6c-logs/budget-forcing.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
- 下限用 `<=`（正好写到下限时还要再追加一次）：`if (thinking.length < minThink) {` 改成 `if (thinking.length <= minThink) {`：`1 failed`。
- 到上限时不接作答前缀：`return { thinking, waits, tail: [END, ANSWER_PREFIX] };` 改成 `return { thinking, waits, tail: [END] };`：`5 failed`。
- 上限用 `<=`（多写一个 token 才截断）：`thinking.length < maxThink)` 改成 `thinking.length <= maxThink)`：`4 failed`。
- 不数追加的次数：删掉 `        waits += 1;` 一行：`3 failed`。

这四个错误在 Task 6 的 Python 一侧也各有测试抓住（孪生实现两边一起测）。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `BudgetStepper`（thinking-budget，`client:visible`）：Stepper，s1 的 budget forcing 在一个按脚本出 token 的玩具模型上走 5 步：不加预算（想 8 个 token 自己结束）、上限 5（接上 `</think>` 和「Final Answer:」，主色）、下限 13（想结束时屏蔽 `</think>`、接上主色的「Wait」，追加 2 次、共 15 个 token），最后一步出读数；警示色的竖虚线是上限和下限的位置。画图的是 `BudgetFigure`（`step`）。数据在 `src/lib/budget-forcing.ts`，解码循环和 `thinking_budget.py` 一样。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `bfs__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  73 passed (73)`、`Tests  505 passed (505)`；pytest `294 passed`；`48 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`593 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/budget-forcing.ts src/components/viz/BudgetStepper.tsx tests/unit/budget-forcing.test.tsx src/styles/viz.css README.md
git commit -m "feat: BudgetStepper figure for thinking-budget (cap, floor and Wait on a scripted toy model)"
```

---

### Task 6: thinking-budget 知识点（budget forcing 的纯 Python 解法 + 页面 + E2E），从 test-time-scaling、hybrid-thinking、r1-style-rl、grpo-variants 指过来

**推荐模型：** standard（内容照抄；改四个已有页面，其中 hybrid-thinking 是 Task 4 写的）

**Files:**
- Create: `solutions/reasoning/thinking_budget.py`、`solutions/reasoning/test_thinking_budget.py`、`tests/e2e/thinking-budget.spec.ts`、`src/content/topics/reasoning/thinking-budget.mdx`
- Modify: `src/content/topics/reasoning/test-time-scaling.mdx`（`related`、「直觉」里顺序的一条）、`src/content/topics/reasoning/hybrid-thinking.mdx`（`related`、`hybrid-switch` 加一条）、`src/content/topics/reasoning/r1-style-rl.mdx`（`r1-aha` 的一句）、`src/content/topics/alignment-rl/grpo-variants.mdx`（`grpo-dapo` 的一句）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 5 的 `BudgetStepper`（`client:visible`）。
- Produces：
  - `scripted_thinker(segments)`（在 region 外面，测试和页面的玩具模型）、`budget_forcing(next_token, max_think=None, min_think=0)` → `(thinking, waits, tail)`；`END`、`WAIT`、`ANSWER_PREFIX` 三个常量。
  - 页面 `reasoning/thinking-budget`，题目 id：`budget-forcing`（概念）、`budget-compare`（对比）、`budget-wait`（开放）、`budget-train`（开放）、`budget-impl`（手撕）。Task 8 改它的 `related`。
  - `@hl` 行：`wait`（`thinking.append(WAIT)`）、`cap`（到上限以后的 return）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/reasoning/test_thinking_budget.py`：

```python
import pytest

from thinking_budget import ANSWER_PREFIX, END, WAIT, budget_forcing, scripted_thinker


def toy():
    # 和 src/lib/budget-forcing.ts 的 SEGMENTS 一样：先想 8 个，每次「Wait」之后再想 3 个、2 个
    return scripted_thinker([8, 3, 2])


def test_without_a_budget_the_model_ends_by_itself():
    thinking, waits, tail = budget_forcing(toy())
    assert thinking == ["t"] * 8
    assert waits == 0
    assert tail == [END]


def test_the_cap_cuts_the_thinking_and_forces_the_answer_prefix():
    thinking, waits, tail = budget_forcing(toy(), max_think=5)
    assert len(thinking) == 5
    assert waits == 0
    assert tail == [END, ANSWER_PREFIX]


def test_a_cap_equal_to_the_natural_length_is_still_a_cut_and_one_more_is_not():
    assert budget_forcing(toy(), max_think=8)[2] == [END, ANSWER_PREFIX]
    assert budget_forcing(toy(), max_think=9)[2] == [END]


def test_the_floor_suppresses_the_end_and_appends_wait():
    thinking, waits, tail = budget_forcing(toy(), min_think=13)
    assert len(thinking) == 15
    assert waits == 2
    assert [i for i, t in enumerate(thinking) if t == WAIT] == [8, 12]
    assert tail == [END]


def test_ending_exactly_at_the_floor_needs_no_wait():
    assert budget_forcing(toy(), min_think=8)[1] == 0
    assert budget_forcing(toy(), min_think=9)[1] == 1


def test_the_cap_is_never_exceeded_and_the_end_never_comes_before_the_floor():
    for cap in range(1, 20):
        for floor in range(0, cap + 1):
            thinking, waits, tail = budget_forcing(toy(), max_think=cap, min_think=floor)
            assert len(thinking) <= cap
            assert len(thinking) >= floor
            assert waits == thinking.count(WAIT)
            assert tail in ([END], [END, ANSWER_PREFIX])
            if tail == [END, ANSWER_PREFIX]:
                assert len(thinking) == cap


def test_both_set_the_cap_wins_after_one_wait():
    thinking, waits, tail = budget_forcing(toy(), max_think=10, min_think=10)
    assert len(thinking) == 10
    assert waits == 1
    assert tail == [END, ANSWER_PREFIX]


def test_a_floor_above_the_cap_is_rejected():
    with pytest.raises(ValueError):
        budget_forcing(toy(), max_think=5, min_think=6)
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/reasoning/test_thinking_budget.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'thinking_budget'`。

- [ ] **Step 3: 实现**

新建 `solutions/reasoning/thinking_budget.py`：

```python
"""s1 的 budget forcing（2501.19393）：解码时给思考设上限和下限，纯 Python，模型换成按脚本出 token 的玩具。"""

END = "</think>"
WAIT = "Wait"
ANSWER_PREFIX = "Final Answer:"


def scripted_thinker(segments):
    """玩具模型：第 k 次（从 0 起）开始想时，想 segments[k] 个 token 才写结束标记（之后都用最后一个数）。"""
    def next_token(thinking):
        waits = thinking.count(WAIT)
        want = segments[min(waits, len(segments) - 1)]
        last = max((i for i, t in enumerate(thinking) if t == WAIT), default=-1)
        return END if len(thinking) - (last + 1) >= want else "t"
    return next_token


# @region:main
def budget_forcing(next_token, max_think=None, min_think=0):
    # @step:1 检查预算：下限不能超过上限
    if max_think is not None and min_think > max_think:
        raise ValueError("min_think must not exceed max_think")
    thinking, waits = [], 0
    # @step:2 解码循环：每次让模型出一个 token，思考长度到上限就停
    while max_think is None or len(thinking) < max_think:
        tok = next_token(thinking)
        if tok == END:
            # @step:3 模型想结束：没到下限就屏蔽结束标记，接上「Wait」让它接着想
            if len(thinking) < min_think:
                thinking.append(WAIT)  # @hl:wait
                waits += 1
                # ⚠️ 「Wait」也算进思考的长度；太频繁地屏蔽，模型会陷入重复（s1 的说法）
                continue
            return thinking, waits, [END]
        thinking.append(tok)
    # @step:4 到上限：接上结束标记和作答前缀，让模型给出当前最好的答案
    # 💡 s1 说作答前缀「Final Answer:」是可选的；Qwen3 的思考预算接的是一句提示，大意是时间有限、直接根据已有的思考作答
    return thinking, waits, [END, ANSWER_PREFIX]  # @hl:cap
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/reasoning/test_thinking_budget.py`
Expected：`8 passed`。

Run: `npm run test:py`
Expected：`302 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/reasoning/thinking_budget.py .superpowers/sdd/6c-logs/thinking_budget.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/reasoning/test_thinking_budget.py -o addopts=`，看完 `cp .superpowers/sdd/6c-logs/thinking_budget.py.bak solutions/reasoning/thinking_budget.py` 改回去：

1. 上限用 `<=`：把 `while max_think is None or len(thinking) < max_think:` 改成 `while max_think is None or len(thinking) <= max_think:`。Expected：`4 failed, 4 passed`（`test_the_cap_cuts_the_thinking_and_forces_the_answer_prefix`、`test_a_cap_equal_to_the_natural_length_is_still_a_cut_and_one_more_is_not`、`test_the_cap_is_never_exceeded_and_the_end_never_comes_before_the_floor`、`test_both_set_the_cap_wins_after_one_wait`）。
2. 下限用 `<=`：把 `            if len(thinking) < min_think:` 改成 `            if len(thinking) <= min_think:`。Expected：`1 failed, 7 passed`（`test_ending_exactly_at_the_floor_needs_no_wait`）。
3. 到上限时不接作答前缀：把 `return thinking, waits, [END, ANSWER_PREFIX]  # @hl:cap` 改成 `return thinking, waits, [END]  # @hl:cap`。Expected：`3 failed, 5 passed`（`test_the_cap_cuts_the_thinking_and_forces_the_answer_prefix`、`test_a_cap_equal_to_the_natural_length_is_still_a_cut_and_one_more_is_not`、`test_both_set_the_cap_wins_after_one_wait`）。

4. 不数追加的次数：删掉 `                waits += 1` 一行。Expected：`4 failed, 4 passed`（`test_the_floor_suppresses_the_end_and_appends_wait`、`test_ending_exactly_at_the_floor_needs_no_wait`、`test_the_cap_is_never_exceeded_and_the_end_never_comes_before_the_floor`、`test_both_set_the_cap_wins_after_one_wait`）。

这四个错误和 Task 5 的 TS 一侧一一对应，两边都抓得住。

恢复后 `cmp .superpowers/sdd/6c-logs/thinking_budget.py.bak solutions/reasoning/thinking_budget.py` 没有输出，再跑一次，`8 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/thinking-budget.spec.ts`：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/thinking-budget/';
const CODE = 'figure.ac';

/** 走到最后一步：三条都画出来、读数出现 */
async function lastStep(page: Page) {
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 4; i++) await next.click();
  await expect(fig.locator('.viz-stepper__count')).toHaveText('5 / 5');
  return fig;
}

test('the stepper draws the free lane, then the cap, then the floor with two Waits, and the readout last', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-stepper');
  const next = fig.getByRole('button', { name: '下一步 →' });
  const lane = (id: string) => fig.locator(`.bfs__lane[data-lane="${id}"]`);

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 5');
  await expect(lane('free').locator('.bfs__tok')).toHaveCount(9);
  await expect(lane('free').locator('.bfs__tok--end')).toHaveText('</think>');
  await expect(fig.locator('.bfs__lane--todo')).toHaveCount(2);

  await next.click();
  await expect(lane('cap').locator('.bfs__tok')).toHaveCount(7);
  await expect(lane('cap').locator('.bfs__tok--forced')).toHaveText(['</think>', 'Final Answer:']);
  await expect(lane('cap').locator('.bfs__mark')).toHaveText('上限 5');

  await next.click();
  await expect(lane('floor').locator('.bfs__tok')).toHaveCount(9);
  await expect(lane('floor').locator('.bfs__tok--wait')).toHaveCount(1);

  await next.click();
  await expect(lane('floor').locator('.bfs__tok')).toHaveCount(16);
  await expect(lane('floor').locator('.bfs__tok--wait')).toHaveText(['Wait', 'Wait']);
  await expect(lane('floor').locator('.bfs__mark')).toHaveText('下限 13');
  await expect(fig.locator('.bfs__read')).toHaveCount(0);

  await next.click();
  await expect(fig.locator('[data-v="len"]')).toHaveText(['8', '5', '15']);
  await expect(fig.locator('[data-v="waits"]')).toHaveText(['0', '0', '2']);
  await expect(fig.locator('.bfs__row')).toContainText(['自己结束', '被截断', '自己结束']);
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('pointing at a Wait lights both Waits, the floor readout and the line that appends Wait', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await lastStep(page);
  await point(fig.locator('.bfs__tok--wait').first(), info.project.name === 'mobile');
  await expect(fig.locator('.bfs__tok--wait[data-hl-on]')).toHaveCount(2);
  await expect(fig.locator('.bfs__row[data-lane="floor"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('thinking.append(WAIT)');
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
});

test('pointing at the line after the cap lights the forced end, the answer prefix and the capped readout', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await lastStep(page);
  const line = page.locator(`${CODE} .ac__ln[data-hl="cap"]`);
  await expect(line).toContainText('return thinking, waits, [END, ANSWER_PREFIX]');
  await line.scrollIntoViewIfNeeded();
  await point(line.locator('span').first(), info.project.name === 'mobile');
  await expect(fig.locator('.bfs__tok--forced[data-hl-on]')).toHaveCount(2);
  await expect(fig.locator('.bfs__row[data-lane="cap"][data-hl-on]')).toHaveCount(1);
  await expect(page.locator('[data-hl-on]')).toHaveCount(4);
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/thinking_budget.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def budget_forcing(next_token, max_think=None, min_think=0):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「Test-time compute scaling：顺序、并行与搜索」那一页');
});

test('the Waits and the forced tokens keep the accent fill in dark mode, with the on-accent text and warning-coloured limits', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await lastStep(page);
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.bfs__tok--wait rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.bfs__tok--forced rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await fig.locator('.bfs__tok--wait text').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
  expect(await fig.locator('.bfs__mark line').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--warn-text'));
  expect(await fig.locator('[data-v="len"]').first().evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figures fit, and the test-time scaling, hybrid, R1 and GRPO-variant pages point here', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
  await page.goto('reasoning/test-time-scaling/');
  await expect(page.locator('#related a[href$="reasoning/thinking-budget/"]')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「Thinking budget：预算控制与 budget forcing」那一页');
  await page.goto('reasoning/hybrid-thinking/');
  await expect(page.locator('#related a[href$="reasoning/thinking-budget/"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-qid="hybrid-switch"]')).toContainText('「Thinking budget：预算控制与 budget forcing」那一页');
  await page.goto('reasoning/r1-style-rl/');
  await expect(page.locator('#interview .qi[data-qid="r1-aha"]')).toContainText('「Thinking budget：预算控制与 budget forcing」那一页');
  await page.goto('alignment-rl/grpo-variants/');
  await expect(page.locator('#interview .qi[data-qid="grpo-dapo"]')).toContainText('「Thinking budget：预算控制与 budget forcing」那一页');
});
```

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/thinking-budget.spec.ts`
Expected：`48 page(s) built`；`12 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/reasoning/thinking-budget.mdx`：

````mdx
---
title: Thinking budget：预算控制与 budget forcing
module: reasoning
order: 9
summary: 推理模型自己决定想多久，部署时却常常有延迟和成本的上限。最直接的控制在解码时做：思考写到上限就接上结束标记，强制作答；模型想提前结束时屏蔽结束标记，接上「Wait」让它接着想，这就是 s1 的 budget forcing。也可以训练模型读懂预算：在提示里写目标长度、把预算分给思考和作答，或在中途提醒还剩多少
keyPoints:
  - 两种控制：上限是写到预算就接上思考结束标记（可选再接「Final Answer:」）、让模型给出当前最好的答案；下限是模型想结束时屏蔽结束标记（可选接上「Wait」）、让它接着想。s1（2501.19393）把这套只在解码时做、不改权重的做法叫 budget forcing
  - s1 的设置：从 59,029 道题里按难度、多样性和质量选出 1,000 道，在 `Qwen2.5-32B-Instruct` 上 SFT，16 块 H100 训 26 分钟；论文说 budget forcing 让 AIME 2024 从 50% 到 57%，追加多了会平掉，太频繁地屏蔽结束标记会陷入重复
  - 训练模型遵守预算：`L1`（2503.04697）在提示里写「Think for N tokens.」，用 RL 奖励答对、惩罚和目标长度的偏差；`Elastic Reasoning`（2505.05315）把预算分给思考和作答两段，训练时就截断思考；`BudgetThinker`（2508.17196）在解码中途插入控制 token，告诉模型还剩多少预算
  - 不改权重的引导：budget guidance（2506.13752）用一个轻量的预测器估计剩余思考长度的 Gamma 分布，逐 token 软性地引导生成；Qwen3（2505.09388）的思考预算到阈值就插入一句提示（大意是时间有限，直接根据已有的思考作答）再结束思考，论文说这个能力是思考模式融合以后自然出现的
stats:
  - { value: "50% → 57%", label: "2501.19393：论文报告的 32B 模型用 budget forcing 在 AIME 2024 上的提升" }
  - { value: "1,000 道", label: "2501.19393：SFT 用的精选推理题，从 59,029 道里选出" }
  - { value: "20 个百分点", label: "2503.04697：同样条件下，按目标长度训练的 1.5B 模型比 s1 的做法在数学题上最多高的绝对幅度（相对最多 100%）" }
questions:
  - id: budget-forcing
    type: 概念
    q: 什么是 budget forcing？s1 是怎么做的，上限和下限分别怎么实现？
    a: |
      budget forcing 是 s1（2501.19393）提出的解码时的长度控制，不改模型权重，只在生成时盯着思考的长度：

      - **上限**：思考写到预算的 token 数时，直接接上思考结束标记，可选再接「Final Answer:」，让模型提前结束思考、给出当前最好的答案。
      - **下限**：模型想写思考结束标记、但还没到下限时，不让结束标记出来，可选在推理后面接上「Wait」，鼓励模型回头检查刚才的推理。每屏蔽一次接一个「Wait」。

      s1 的模型本身很简单：从 16 个来源的 59,029 道题里，按难度、多样性和质量选出 1,000 道（s1K），推理过程来自 `Gemini 2.0 Flash Thinking`，在 `Qwen2.5-32B-Instruct` 上 SFT，16 块 H100 训 26 分钟。论文把 budget forcing 和按 token 数、步数或长短类别写进提示的条件控制、拒绝采样放在一起比：论文的结论是 budget forcing 控制得最准（上限是硬截断，遵守预算的比例是 100%）、scaling 也好，AIME 2024 上的分数最高。论文说 s1-32B 在 AIME 2024 上从 50% 到 57%，在竞赛数学上比 `o1-preview` 最多高 27%。

      论文也说了限制：追加多了准确率会平掉；太频繁地屏蔽结束标记，模型会陷入重复的循环，而不是接着推理；而且总长度受上下文窗口限制。
  - id: budget-compare
    type: 对比
    q: 对照本页「图示」一节，上限和下限两条分别在哪里改了模型的输出？三条的思考长度和追加次数各是多少？
    a: |
      - **不加预算**：玩具模型想 8 个 token 以后自己写出 `</think>`，思考 8 个、追加 0 次。
      - **上限 5**：写满 5 个 token 时模型还没想完，解码循环在第 5 个之后（警示色的竖线）接上 `</think>` 和「Final Answer:」（主色的两格）。改的是思考的结尾：模型本来还要再想 3 个，被截掉了。思考 5 个、追加 0 次、被截断。
      - **下限 13**：模型第 8 个 token 之后想结束，被屏蔽，接上第一个「Wait」；又想 3 个以后再想结束，这时思考里有 12 个（含「Wait」），还不够 13，再屏蔽一次、接上第二个「Wait」；之后想 2 个，长度 15 过了下限，`</think>` 放行。改的是模型想结束的两个地方。思考 15 个、追加 2 次、自己结束。

      两者方向相反：上限只会让思考变短、在模型没想完时作答；下限只会让思考变长，变长的部分是模型被「Wait」推着写的。图里的「Wait」也算进思考的长度，所以下限 13 落在第二个「Wait」之后。
  - id: budget-wait
    type: 开放
    q: 追加「Wait」真的让模型想得更好吗？s1 那条随思考长度上升的曲线该怎么读？
    a: |
      **s1 自己的说法。** 论文的 scaling 曲线把预算从小到大排：小预算靠上限截断，大预算靠下限延长。它说 s1-32B 在 AIME 2024 上从 50% 到 57%，追加多了会平掉，太频繁地屏蔽结束标记会陷入重复的循环。

      **读这条曲线要分开两件事。** 曲线左边（预算小于模型自然想的长度）的点是被截断的思考，准确率低是因为没想完；右边（预算大于自然长度）的点才是延长的效果。一条从左到右上升的曲线，可能大部分来自左边：截断越狠越差，不等于延长越多越好。要知道延长有没有用，得比较「同一条思考，追加和不追加」的准确率，并且估计同样的设置跑几遍本身有多少波动。

      **之后的复查。** 2026 年的 2612.02436 的摘要说，大部分 scaling 来自截断这一点此前已有人报告，它测的是延长的效果有多大、单次运行里有多少是噪声，用了 10 个开源模型约 41 万个答案，以及对 s1 作者公开输出的配对重分析：

      - s1-32B、150 道竞赛题、4 次运行：4 次强制「Wait」让准确率变化 +0.67 个百分点（95% 置信区间 [−0.67, +2.00]），思考 token 多 28%；同样的轨迹在 2000 个 token 处截断，损失 10.8 个百分点。作者的结论是「这条 scaling 曲线是一条截断曲线」。
      - 在 s1 作者自己的文件里，那个提升是 30 道题里的 2 道（精确检验 $p = 0.50$），42 组比较没有一组显著。
      - 6 个推理模型、8192 个 token 的预算：效果小而为正（+1.24 个百分点），来自其中 2 个模型，而且随被截断轨迹的计分方式变号。
      - 作者也说，自己的流程没能复现 s1-32B 公开的基线。

      **面试时的回答。** 上限是可靠的控制手段，能保证延迟和成本；「Wait」能让模型多写，但多写的部分不一定带来更高的准确率，比较时要用配对的轨迹、多跑几遍。想让模型在大预算下真的更好，要靠训练（本页「推导」一节的 `L1` 是一例），而不是在解码时硬推。
  - id: budget-train
    type: 开放
    q: 怎么训练模型遵守给定的思考预算？训练时的 rollout 长度上限又会怎样影响测试时的 scaling？
    a: |
      **把预算告诉模型，再用 RL 训。**

      1. `L1`（2503.04697）：在提示里加「Think for N tokens.」，训练时 N 从 100 到 4000 均匀抽，奖励是答对与否减去 $\alpha\,|N - n_y|$（$n_y$ 是实际长度，$\alpha = 0.0003$），这一版叫 `L1-Exact`；另一版 `L1-Max` 只要求不超过 N。底座是 `DeepScaleR-1.5B-Preview`，用 GRPO。论文说同样条件下在数学题上比 s1 的做法最多高 100%（相对）、20 个百分点（绝对），而且 1.5B 的模型在同样长度下超过 `GPT-4o`。
      2. `Elastic Reasoning`（2505.05315）：把预算分成思考和作答两段，思考写满就强制 `</think>`，作答另有预算。训练时在 GRPO 里就用截断的思考做 rollout，让模型学会「思考被打断也能作答」，并能推广到没见过的预算。摘要说训练成本比基线低得多；论文说不设预算时 AIME 2024 上的 token 也少 32.1%。
      3. `BudgetThinker`（2508.17196）：解码时定期插入控制 token，告诉模型还剩多少预算；先 SFT 让模型认识这些 token，再用带长度项的奖励做课程式的 RL。

      **不训练。** budget guidance（2506.13752）训练一个轻量的预测器，在生成时估计剩余思考长度的 Gamma 分布，用它软性地引导每个 token；摘要说在紧预算下 MATH-500 上比基线最多高 26%，用完整思考的 63% 的 token 保持有竞争力的准确率。Qwen3（2505.09388）的思考预算是到阈值就插一句提示（大意是时间有限，直接根据已有的思考作答）再结束思考，论文说这个能力没有专门训练，是思考模式融合以后自然出现的。

      **训练时的长度上限。** RL 的 rollout 总有长度上限，超出的回答被截断。`DAPO`（2503.14476）的做法是屏蔽被截断样本的 loss，或者在接近上限时线性扣分（见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页）。2026 年的 2611.26172 发现这个上限会被模型学成约束：用固定的 rollout 上限做 RLVR 以后，模型几乎不再用超出训练预算的 token，在预算附近好于底座，预算放大后准确率不再上升、并低于底座，作者称为 budget internalization。

      - 在 `Qwen3.5-4B`、`Gemma4-E2B`、`Nemotron-3-Nano-4B` 和两类任务上都观察到，能从数学迁移到科学和代码。
      - 消融（`Qwen3.5-4B`）：更强的 KL、更少的截断能保住更多 scaling，但更强的 KL 会降低预算内的准确率；对被截断的 rollout 强制作答基本消除这一效应，也去掉了大部分预算内的增益。
      - 在人为截断的轨迹上做 SFT 能复现，在天然就短的轨迹上不能，所以作者认为它来自「长度被截断的后训练」，不是 RL 特有的。

      也就是说，训练时的上限不只是省算力的工程参数：它决定了模型学到「想多久」，测试时给再多预算也未必用得上。
  - id: budget-impl
    type: 手撕
    q: 在一个按脚本出 token 的玩具模型上，写 budget forcing 的解码循环：上限、屏蔽结束标记、追加「Wait」、强制作答前缀。
    a: |
      完整代码和测试见本页「手撕」一节。核心是一个循环，两个地方改模型的输出：

      ```python
      while max_think is None or len(thinking) < max_think:
          tok = next_token(thinking)
          if tok == END:
              if len(thinking) < min_think:
                  thinking.append(WAIT); waits += 1; continue
              return thinking, waits, [END]
          thinking.append(tok)
      return thinking, waits, [END, ANSWER_PREFIX]
      ```

      要点：

      - **上限**：循环条件里判断，写满就跳出，接上结束标记和作答前缀。上限正好等于模型想写的长度时也算截断：循环先到上限，轮不到模型自己写结束标记。
      - **下限**：只在模型想结束时检查，不够就换成「Wait」；「Wait」本身也算进思考的长度。
      - **两者都设**：下限不能超过上限，否则抛 `ValueError`；同时设时上限优先。
      - **测试**：不加预算时自己结束；上限 5 截断在 5 个、接上作答前缀；下限 13 追加 2 次、位置在第 8 和第 12 个；正好在下限结束时不追加；任意上限和下限的组合下，长度不超过上限、不低于下限，截断时长度正好等于上限。
related: [test-time-scaling, hybrid-thinking]
papers:
  - { title: "s1: Simple test-time scaling", arxiv: "2501.19393", year: 2025 }
  - { title: "L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning", arxiv: "2503.04697", year: 2025 }
  - { title: "DAPO: An Open-Source LLM Reinforcement Learning System at Scale", arxiv: "2503.14476", year: 2025 }
  - { title: "Scalable Chain of Thoughts via Elastic Reasoning", arxiv: "2505.05315", year: 2025 }
  - { title: "Qwen3 Technical Report", arxiv: "2505.09388", year: 2025 }
  - { title: "Steering LLM Thinking with Budget Guidance", arxiv: "2506.13752", year: 2025 }
  - { title: "BudgetThinker: Empowering Budget-aware LLM Reasoning with Control Tokens", arxiv: "2508.17196", year: 2025 }
  - { title: "Budget Internalization: Fixed-Budget RLVR Trades Test-Time Scaling for In-Budget Accuracy", arxiv: "2611.26172", year: 2026 }
  - { title: "When Budget Forcing Fails: Forced \"Wait\" Extensions Add Little Beyond the Token Cap and Run-to-Run Noise", arxiv: "2612.02436", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import BudgetStepper from '@/components/viz/BudgetStepper';

## 直觉

推理模型想多久是它自己决定的：简单题可能想几千个 token，难题可能想到上下文用完。部署时却常常有硬约束：这个请求最多等几秒、最多花多少钱。「Test-time compute scaling：顺序、并行与搜索」那一页说的顺序扩展，是让一条推理写得更长；本页讲反过来的问题：给定预算，怎么让模型正好想这么多。

最直接的办法在解码时做，不碰权重。思考写满了，就替模型写下结束标记，逼它作答；模型想早早收工，就不让结束标记出来，替它写一个「Wait」。s1 把这两招合起来叫 budget forcing。

<mark>上限是可靠的：截断总能把延迟压住，代价是没想完。下限只保证模型多写，不保证多写的部分有用。</mark>

## 图示

<BudgetStepper client:visible />

点「下一步 →」，三条依次画出来：不加预算、上限 5、下限 13。电脑上把鼠标移到主色的「Wait」上（手机上点一下），它和「手撕」里接上「Wait」的一行一起高亮；移到被强制接上的 `</think>` 或「Final Answer:」上，它们和代码里到上限以后的 return 一起高亮。最后一步的读数也能悬停。

示意：玩具模型按脚本出 token（先想 8 个，每次「Wait」之后再想 3 个、2 个），机制照 s1。

## 推导

**解码规则。** 记 $\ell$ 为当前的思考长度（「Wait」也算），$e$ 为思考结束标记，上限和下限分别是 $L_\text{max}$、$L_\text{min}$。每一步模型给出一个 token $y$，budget forcing 改成：

$$
y' = \begin{cases}
e \text{ 加作答前缀} & \ell = L_\text{max} \\
\text{Wait} & y = e,\ \ell < L_\text{min} \\
y & \text{其他}
\end{cases}
$$

上限不看模型想不想结束，所以思考长度一定不超过 $L_\text{max}$；下限只在 $y = e$ 时起作用，所以思考长度一定不低于 $L_\text{min}$，但模型可以在下限以上的任何地方自己结束。两者都设时要 $L_\text{min} \le L_\text{max}$。

**训练模型读懂预算。** `L1` 把目标长度 $N$ 写进提示，奖励是：

$$
r = \mathbf{1}[\text{答对}] - \alpha \, |N - n_y|
$$

其中 $n_y$ 是回答的实际长度，$\alpha = 0.0003$。差 1000 个 token 扣 0.3 分，比答错（少 1 分）轻，所以模型先保证答对，再往目标长度靠。这和 budget forcing 的区别是：预算进了模型的输入，模型可以提前规划怎么在 $N$ 个 token 里想完，而不是写到一半被截断。

<Callout type="warn">
本页 budget forcing 的效果都是 s1 自己报告的：一个 32B 模型，AIME 2024、MATH-500、GPQA Diamond 三个基准，论文也说追加多了会平掉、太频繁地屏蔽会陷入重复。`L1`、`Elastic Reasoning`、`BudgetThinker` 都在 1.5B 到 14B 的模型和数学、代码题上训练。比较不同的长度控制时，要在同样的预算下比准确率。
</Callout>

## 手撕

下面用纯 Python 写 budget forcing 的解码循环，模型换成一个按脚本出 token 的玩具（`scripted_thinker`）。测试检查：不加预算时自己结束；上限截断以后接上结束标记和作答前缀；下限追加「Wait」的次数和位置；正好在下限结束时不追加；任意上限和下限的组合下，长度都在两者之间；下限超过上限时报错。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="reasoning/thinking_budget.py" region="main" />
````

- [ ] **Step 9: 已有页面的指向和 `related`**

六处修改：两处让 `related` 双向，四处把指向本页的句子加进已有页面（test-time-scaling 是 6a 的待办，r1-style-rl 是 6b 的可选待办，grpo-variants 照前沿文件 D 节，hybrid-thinking 照本页的 `budget-train`）。

`src/content/topics/reasoning/test-time-scaling.mdx`，原文是 Task 2 改出来的那一行：

原文：

```mdx
related: [chain-of-thought, self-consistency, bon-beam-mcts, parallel-thinking]
```

改成：

```mdx
related: [chain-of-thought, self-consistency, bon-beam-mcts, parallel-thinking, thinking-budget]
```

`src/content/topics/reasoning/test-time-scaling.mdx`，「直觉」一节：

原文：

```mdx
- **顺序**：让一条推理写得更长，写完再回头检查、修改。
```

改成：

```mdx
- **顺序**：让一条推理写得更长，写完再回头检查、修改。给定预算时怎么控制这条推理的长度，见「Thinking budget：预算控制与 budget forcing」那一页。
```

`src/content/topics/reasoning/hybrid-thinking.mdx`，Task 4 写的那一行：

原文：

```mdx
related: [r1-style-rl]
```

改成：

```mdx
related: [r1-style-rl, thinking-budget]
```

`src/content/topics/reasoning/hybrid-thinking.mdx`，`hybrid-switch` 的第一组列表，在最后一条后面加一条：

原文：

```mdx
多轮对话里随机插入几个标记，回答按最后一个标记来。
```

改成：

```mdx
多轮对话里随机插入几个标记，回答按最后一个标记来。
      - 学会两种模式以后，模型自然能处理中间情况：根据没想完的思考作答。论文说这个能力不是专门训出来的，Qwen3 的思考预算就建立在它上面，见「Thinking budget：预算控制与 budget forcing」那一页。
```

（新的一条前面是 6 个空格，和上面几条一样，在 `a: |` 的块里。）

`src/content/topics/reasoning/r1-style-rl.mdx`，`r1-aha` 里 2611.26172 那一条的末尾：

原文：

```mdx
所以它不是 RL 特有的。
```

改成：

```mdx
所以它不是 RL 特有的。给定预算时怎么控制思考长度，见「Thinking budget：预算控制与 budget forcing」那一页。
```

`src/content/topics/alignment-rl/grpo-variants.mdx`，`grpo-dapo` 的第 4 条（超长回答）末尾：

原文：

```mdx
论文取 $L_\text{max} = 20480$、$L_\text{cache} = 4096$。
```

改成：

```mdx
论文取 $L_\text{max} = 20480$、$L_\text{cache} = 4096$。训练时固定的长度上限会不会限制测试时想得更久，见「Thinking budget：预算控制与 budget forcing」那一页。
```

（grpo-variants 的 `related` 不改，前沿文件 D 节只要求这一句。）

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/thinking-budget.spec.ts`
Expected：`49 page(s) built`；`12 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
thinking-budget 的 `wait`（下限那一条里的两个「Wait」、读数里下限的一行，以及 `thinking_budget.py` 里接上「Wait」的一行）、`cap`（上限那一条被强制接上的 `</think>` 和「Final Answer:」、读数里上限的一行，以及 `budget_forcing` 到上限以后的 return 一行）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」那一句，在 `coding/mlp_backprop.py` 前面：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`reasoning/thinking_budget.py`（s1 的 budget forcing 的解码循环：上限截断后接上结束标记和作答前缀、没到下限时屏蔽结束标记并接上「Wait」，模型换成按脚本出 token 的玩具，纯 Python）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  505 passed (505)`（本任务不加单元测试）；pytest `302 passed`；`49 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`607 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 63、对比 37、计算 33、开放 41、手撕 31，共 205 题。

Run: `grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立" src/content/topics/reasoning/thinking-budget.mdx solutions/reasoning/thinking_budget.py`
Expected：没有输出。

页面里按 id 引用的论文都在 `papers` 里（「6b 审核后确认的事实」）：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; listed=set(re.findall(r"arxiv: \"([0-9.]+)\"",fm)); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-listed))' src/content/topics/reasoning/thinking-budget.mdx
```

Expected：打印 `[]`。

- [ ] **Step 13: 人工看一遍**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`，打开 `http://127.0.0.1:4399/reasoning/thinking-budget/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停一次；悬停细线时对准透明命中路径上的点，不要对准 `g` 的包围盒中心：
- 1280 宽：Stepper 标题「① 不加预算：模型自己决定想多久」，「← 上一步」不可点。只画了第一条：8 个灰格加一个 `</think>`。点「下一步 →」：第二条 5 个灰格加主色的 `</think>`、「Final Answer:」，第 5 格右边一条警示色竖虚线，上面写「上限 5」。再点两次：第三条在第 8、12 格是主色的「Wait」，「下限 13」的竖线在第 13 格右边，最后是自己写的 `</think>`。最后一步下面出三行读数：思考 8、5、15 个 token，追加 0、0、2 次。
- 在最后一步，鼠标移到「Wait」上：两个「Wait」、下限那一行读数和「手撕」里 `thinking.append(WAIT)` 一行高亮。移到代码里 `return thinking, waits, [END, ANSWER_PREFIX]` 一行：被强制接上的两格和上限那一行读数高亮。
- `budget-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。推导一节的两个公式没有被截断。
- 390 宽：Stepper 缩到屏幕宽度内，最长的第三条（15 个 token 加 `</think>`）没有超出画板；展开所有答案，页面没有横向滚动；公式不在自己的框里滚动；代码块在自己的框里横向滚动。
- 暗色主题：「Wait」和被强制接上的两格是主色，格子里的字看得清；警示色的竖线和字看得清。
- 页面底部「相关知识点」有 test-time-scaling、hybrid-thinking，两页底部也链回本页；test-time-scaling「直觉」里顺序的一条、hybrid-thinking 的 `hybrid-switch`、r1-style-rl 的 `r1-aha`、grpo-variants 的 `grpo-dapo` 都有指向本页的一句。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 14: 提交**

```bash
git add solutions/reasoning/thinking_budget.py solutions/reasoning/test_thinking_budget.py tests/e2e/thinking-budget.spec.ts src/content/topics/reasoning/thinking-budget.mdx src/content/topics/reasoning/test-time-scaling.mdx src/content/topics/reasoning/hybrid-thinking.mdx src/content/topics/reasoning/r1-style-rl.mdx src/content/topics/alignment-rl/grpo-variants.mdx README.md
git commit -m "feat: thinking-budget topic with the budget-forcing decode loop, tests and E2E; link it from test-time-scaling, hybrid-thinking, r1-style-rl and grpo-variants"
```

---

### Task 7: overthinking 的图（`LengthRewardExplorer`）

**推荐模型：** standard（公式和 Task 8 的 Python 一样；折线的拐点要和公式的分段点一致）

**Files:**
- Create: `src/lib/length-rewards.ts`、`src/components/viz/LengthRewardExplorer.tsx`、`tests/unit/length-rewards.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `lrx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`（`params: { key, label, min, max, step?, initial, format? }[]`，子元素是 `(values) => …`）、`Board`。
- Produces：
  - `src/lib/length-rewards.ts`：`LR_UNIT = 512`、`LR_X_MAX = 24576`；三个公式 `kimiReward(len, lo, hi, correct)`、`l1Reward(len, target, alpha, correct)`、`dapoPenalty(len, lmax, lcache)`；折线 `kimiPoints`、`l1Points`、`dapoPoints`（`Pt = [长度, 奖励]`）；`clipBelow(pts, floor = -1)`（剪掉 −1 以下的部分，交点按线性插值算）；几何 `LR`、`lrX(len)`、`lrY(panel, v)`、`lrPath(panel, runs)`；滑块初始值 `LR_INIT`（格数）。
  - `src/components/viz/LengthRewardExplorer.tsx`：命名导出的纯组件 `LengthRewardPlots({ lo, hi, target, alpha, lmax, lcache })`（都以 token 计，`alpha` 是系数本身），默认导出 `LengthRewardExplorer`（页面里用 `client:visible`）。三组线是 `g.lrx__kimi[data-hl="kimi"]`、`g.lrx__l1[data-hl="l1"]`、`g.lrx__dapo[data-hl="dapo"]`，每条线前面有一条透明的 `path.lrx__hit`；组内长度相等时 Kimi 只画一个 `circle.lrx__dot`。读数 `p.lrx__row[data-hl]` 里的 `b[data-v]`：`lo`、`hi`、`mid`（或长度相等时只有 `lo`）、`target`、`per1k`、`zero`、`start`、`end`。
  - 联动 key：`kimi`、`l1`、`dapo`（每种奖励的线和它的读数一行）。Task 8 的代码用同样的 key。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/length-rewards.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { LengthRewardPlots } from '../../src/components/viz/LengthRewardExplorer';
import { clipBelow, dapoPenalty, dapoPoints, kimiPoints, kimiReward, l1Points, l1Reward, LR, LR_X_MAX, lrX, lrY } from '../../src/lib/length-rewards';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const INIT = { lo: 4096, hi: 16384, target: 4096, alpha: 0.0003, lmax: 20480, lcache: 4096 };

describe('length-rewards data', () => {
  it('Kimi: the shortest correct answer of the group gets 0.5, the longest −0.5; a wrong answer never gets a bonus', () => {
    expect([4096, 10240, 16384].map((l) => kimiReward(l, 4096, 16384, true))).toEqual([0.5, 0, -0.5]);
    expect([4096, 10240, 16384].map((l) => kimiReward(l, 4096, 16384, false))).toEqual([0, 0, -0.5]);
    expect(kimiReward(7168, 4096, 16384, true)).toBeCloseTo(0.25, 12);
    expect(kimiReward(7168, 4096, 16384, false)).toBe(0);
    expect(kimiReward(13312, 4096, 16384, false)).toBeCloseTo(-0.25, 12);
    for (let l = 4096; l <= 16384; l += 512) expect(kimiReward(l, 4096, 16384, false)).toBeLessThanOrEqual(0);
    // 一组一样长时全为 0
    expect(kimiReward(12288, 12288, 12288, true)).toBe(0);
    expect(kimiReward(12288, 12288, 12288, false)).toBe(0);
  });
  it('Kimi only sees lengths relative to the group: the same length is rewarded in one group and punished in another', () => {
    expect(kimiReward(8192, 8192, 16384, true)).toBe(0.5);
    expect(kimiReward(8192, 2048, 8192, true)).toBe(-0.5);
    // 整组平移、放大，奖励不变
    expect(kimiReward(3 * 7168 + 100, 3 * 4096 + 100, 3 * 16384 + 100, true)).toBeCloseTo(kimiReward(7168, 4096, 16384, true), 12);
  });
  it('L1: the peak is at the target, every 1000 tokens off costs 0.3 at α = 0.0003, and the two lines are 1 apart', () => {
    expect(l1Reward(4096, 4096, 0.0003, true)).toBe(1);
    expect(l1Reward(4096, 4096, 0.0003, false)).toBe(0);
    expect(l1Reward(5096, 4096, 0.0003, true)).toBeCloseTo(0.7, 12);
    expect(l1Reward(3096, 4096, 0.0003, true)).toBeCloseTo(0.7, 12);
    expect(l1Reward(5096, 4096, 0.0003, false)).toBeCloseTo(-0.3, 12);
    expect(l1Reward(8192, 4096, 0.0003, true)).toBeCloseTo(-0.2288, 12);
  });
  it('DAPO: no penalty up to L_max − L_cache, then a straight line down to −1 at L_max, and −1 beyond', () => {
    expect([0, 16384, 18432, 20480, 24576].map((l) => dapoPenalty(l, 20480, 4096))).toEqual([0, 0, -0.5, -1, -1]);
    expect(dapoPenalty(16896, 20480, 4096)).toBeCloseTo(-0.125, 12);
  });
  it('the polylines break exactly where the formulas do, and L1 is clipped at −1', () => {
    expect(kimiPoints(4096, 16384, true)).toEqual([[4096, 0.5], [16384, -0.5]]);
    expect(kimiPoints(4096, 16384, false)).toEqual([[4096, 0], [10240, 0], [16384, -0.5]]);
    expect(kimiPoints(12288, 12288, true)).toEqual([[12288, 0]]);
    expect(dapoPoints(20480, 4096)).toEqual([[0, 0], [16384, 0], [20480, -1], [24576, -1]]);
    expect(dapoPoints(24576, 4096)).toEqual([[0, 0], [20480, 0], [24576, -1]]);
    const ok = clipBelow(l1Points(4096, 0.0003, true));
    expect(ok).toHaveLength(1);
    expect(ok[0].map(([x]) => x)).toEqual([0, 4096, expect.closeTo(4096 + 2 / 0.0003, 6)]);
    expect(ok[0][2][1]).toBe(-1);
    const bad = clipBelow(l1Points(4096, 0.0003, false));
    expect(bad[0].map(([x]) => x)).toEqual([expect.closeTo(4096 - 1 / 0.0003, 6), 4096, expect.closeTo(4096 + 1 / 0.0003, 6)]);
    expect(bad[0].map(([, v]) => v)).toEqual([-1, 0, -1]);
    // 一条线先在 −1 以下、再上来、又下去时分成两段
    expect(clipBelow([[0, -2], [1, 0], [2, -2], [3, 0], [4, -2]])).toHaveLength(2);
  });
  it('every panel and the axis labels fit in the board', () => {
    expect(lrX(0)).toBe(LR.X0);
    expect(lrX(LR_X_MAX)).toBe(LR.X1);
    for (const p of [0, 1, 2]) {
      expect(lrY(p, 1)).toBeGreaterThan(p * LR.PANEL_H + 10);
      expect(lrY(p, -1)).toBeLessThan((p + 1) * LR.PANEL_H + 4);
    }
    expect(lrY(2, -1)).toBeLessThan(LR.TICK_Y - 8);
    expect(LR.LEGEND_Y + 4).toBeLessThanOrEqual(LR.H);
  });
});

describe('LengthRewardPlots', () => {
  it('draws the three rewards as three highlightable groups, each line with a transparent hit path, and the readouts', () => {
    const out = renderToStaticMarkup(<LengthRewardPlots {...INIT} />);
    expect(out).toContain('<g class="lrx__kimi" data-hl="kimi">');
    expect(out).toContain('<g class="lrx__l1" data-hl="l1">');
    expect(out).toContain('<g class="lrx__dapo" data-hl="dapo">');
    expect(count(out, /class="lrx__curve lrx__curve--ok"/g)).toBe(3);
    expect(count(out, /class="lrx__curve lrx__curve--bad"/g)).toBe(2);
    expect(count(out, /class="lrx__hit"/g)).toBe(5);
    expect(count(out, /class="lrx__mark"/g)).toBe(5);
    expect(out).toContain(`d="M${lrX(4096)} ${lrY(0, 0.5)} L${lrX(16384)} ${lrY(0, -0.5)}"`);
    expect(out).toContain(`d="M${lrX(0)} ${lrY(2, 0)} L${lrX(16384)} ${lrY(2, 0)} L${lrX(20480)} ${lrY(2, -1)} L${lrX(24576)} ${lrY(2, -1)}"`);
    expect(out).toContain('<p class="lrx__row" data-hl="kimi">Kimi：组内 <b data-v="lo">4096</b> 到 <b data-v="hi">16384</b> 个 token，答对从 0.5 降到 −0.5，答错过了 <b data-v="mid">10240</b> 才扣</p>');
    expect(out).toContain('<p class="lrx__row" data-hl="l1">L1：目标 <b data-v="target">4096</b>，每偏 1000 个 token 扣 <b data-v="per1k">0.30</b>，偏 <b data-v="zero">3333</b> 个时答对的也只剩 0</p>');
    expect(out).toContain('<p class="lrx__row" data-hl="dapo">DAPO：<b data-v="start">16384</b> 个 token 开始扣，<b data-v="end">20480</b> 扣到 −1</p>');
    expect(out).toContain('>8k</text>');
    expect(out).not.toContain('<!-- -->');
  });
  it('a group of equal lengths gets a single point and a readout saying every length reward is 0', () => {
    const out = renderToStaticMarkup(<LengthRewardPlots {...INIT} lo={12288} hi={12288} />);
    expect(count(out, /<circle class="lrx__dot"/g)).toBe(1);
    expect(count(out, /class="lrx__curve lrx__curve--ok"/g)).toBe(2);
    expect(out).toContain('<p class="lrx__row" data-hl="kimi">Kimi：组内长度都是 <b data-v="lo">12288</b>，长度奖励全为 0</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('a larger α makes L1 steeper and a later cap moves the DAPO ramp', () => {
    const out = renderToStaticMarkup(<LengthRewardPlots {...INIT} alpha={0.001} lmax={24576} lcache={2048} />);
    expect(out).toContain('<b data-v="per1k">1.00</b>');
    expect(out).toContain('<b data-v="zero">1000</b>');
    expect(out).toContain('<b data-v="start">22528</b> 个 token 开始扣，<b data-v="end">24576</b> 扣到 −1');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/length-rewards.test.tsx`
Expected：FAIL，报 `Failed to resolve import "../../src/components/viz/LengthRewardExplorer"`（文件还不存在）。

- [ ] **Step 3: 实现公式和几何**

新建 `src/lib/length-rewards.ts`：

```ts
/**
 * overthinking「图示」：三种长度奖励随回答长度怎么变，和 solutions/reasoning/overthinking.py 是同样的公式。
 * Kimi k1.5（2501.12599 §2.3.3）：一组回答里按长度排位，λ = 0.5 − (len − min) / (max − min)；答对拿 λ，答错拿 min(0, λ)；一组一样长时都是 0。
 * L1-Exact（2503.04697）：答对得 1，再扣 α |N − n|，N 是提示里写的目标长度。
 * DAPO 的软超长惩罚（2503.14476）：L_max − L_cache 以下不扣，之后线性扣到 L_max 时的 −1，再长也是 −1；只看长度，不看对错。
 * 示意：组内长度、目标长度和系数都是假设的，曲线按公式精确算出（折线的拐点就是公式的分段点）。
 */

/** 滑块的单位和横轴的范围（token） */
export const LR_UNIT = 512;
export const LR_X_MAX = 24576;

export function kimiReward(len: number, lo: number, hi: number, correct: boolean): number {
  if (hi === lo) return 0;
  const lam = 0.5 - (len - lo) / (hi - lo);
  return correct ? lam : Math.min(0, lam);
}

export const l1Reward = (len: number, target: number, alpha: number, correct: boolean): number => (correct ? 1 : 0) - alpha * Math.abs(target - len);

export function dapoPenalty(len: number, lmax: number, lcache: number): number {
  if (len <= lmax - lcache) return 0;
  return -Math.min((len - (lmax - lcache)) / lcache, 1);
}

export type Pt = [number, number];

/** 三种奖励的折线（长度, 奖励）：Kimi 只在组内最短到最长之间有定义；L1 和 DAPO 画满整个横轴 */
export function kimiPoints(lo: number, hi: number, correct: boolean): Pt[] {
  if (hi === lo) return [[lo, 0]];
  const mid = (lo + hi) / 2;
  return correct ? [[lo, 0.5], [hi, -0.5]] : [[lo, 0], [mid, 0], [hi, -0.5]];
}
export function l1Points(target: number, alpha: number, correct: boolean): Pt[] {
  return [0, target, LR_X_MAX].map((x): Pt => [x, l1Reward(x, target, alpha, correct)]);
}
export function dapoPoints(lmax: number, lcache: number): Pt[] {
  const start = lmax - lcache;
  const pts: Pt[] = [[0, 0], [start, 0], [lmax, -1]];
  return lmax < LR_X_MAX ? [...pts, [LR_X_MAX, -1]] : pts;
}

/** 把折线在 floor 以下的部分剪掉（L1 偏得远时远低于 −1），返回留下的几段；交点按线性插值精确算出 */
export function clipBelow(pts: readonly Pt[], floor = -1): Pt[][] {
  const runs: Pt[][] = [];
  let cur: Pt[] = [];
  pts.forEach(([x, v], i) => {
    if (i > 0) {
      const [px, pv] = pts[i - 1];
      if ((pv < floor) !== (v < floor)) {
        const t = (floor - pv) / (v - pv);
        const c: Pt = [px + t * (x - px), floor];
        if (pv < floor) cur = [c];
        else {
          cur.push(c);
          runs.push(cur);
          cur = [];
        }
      }
    }
    if (v >= floor) cur.push([x, v]);
  });
  if (cur.length > 0) runs.push(cur);
  return runs.filter((r) => r.length > 1);
}

/** 几何（SVG 坐标）：三块从上到下，每块的纵轴都是 −1 到 1；横轴 0 到 LR_X_MAX，画在最下面 */
export const LR = {
  W: 360,
  X0: 34,
  X1: 350,
  PANEL_H: 74,
  PLOT_TOP: 16,
  PLOT_H: 50,
  TICK_Y: 226,
  CAPTION_Y: 238,
  LEGEND_Y: 252,
  H: 260,
} as const;
const r2 = (v: number): number => Math.round(v * 100) / 100;
export const lrX = (len: number): number => r2(LR.X0 + (len / LR_X_MAX) * (LR.X1 - LR.X0));
export const lrY = (panel: number, v: number): number => r2(panel * LR.PANEL_H + LR.PLOT_TOP + ((1 - v) / 2) * LR.PLOT_H);

/** 一段或几段折线的 SVG path */
export function lrPath(panel: number, runs: readonly Pt[][]): string {
  return runs.map((run) => run.map(([x, v], i) => `${i === 0 ? 'M' : 'L'}${lrX(x)} ${lrY(panel, v)}`).join(' ')).join(' ');
}

/** 初始值（滑块的格数，一格 LR_UNIT 个 token；α 以 10⁻⁴ 为单位） */
export const LR_INIT = { lo: 8, hi: 32, target: 8, alpha: 3, lmax: 40, lcache: 8 } as const;
```

`dapoPenalty` 在不扣分的一段直接 `return 0`：写成 `-Math.min(Math.max(…, 0), 1)` 时会得到 `-0`，`toEqual(0)` 会失败。

- [ ] **Step 4: 实现组件**

新建 `src/components/viz/LengthRewardExplorer.tsx`：

```tsx
import { clipBelow, dapoPoints, kimiPoints, l1Points, LR, LR_INIT, LR_UNIT, LR_X_MAX, lrPath, lrX, lrY } from '../../lib/length-rewards';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const X_TICKS = [0, 4096, 8192, 12288, 16384, 20480, 24576];
const Y_TICKS = [1, 0, -1];
const TITLES = ['Kimi k1.5：组内长度奖励', 'L1：目标长度惩罚（加上答对的 1 分）', 'DAPO：软超长惩罚（不看对错）'];
const tok = (v: number): string => String(Math.round(v));

interface Props {
  /** 都以 token 计；alpha 是 L1 的系数本身 */
  lo: number;
  hi: number;
  target: number;
  alpha: number;
  lmax: number;
  lcache: number;
}

/**
 * 横轴是回答长度，三块从上到下是 Kimi k1.5、L1、DAPO 的长度奖励，纵轴都是 −1 到 1。实线是答对，虚线是答错；细竖线标出组内最短和最长、目标长度、DAPO 开始扣分和扣满的位置。
 * 联动 key：kimi（Kimi 的两条线、它的读数 ↔ overthinking.py 里按对错选 λ 的一行）；l1（L1 的两条线、读数 ↔ l1_exact_reward 的 return）；
 * dapo（DAPO 的线、读数 ↔ dapo_length_reward 的 return）。每条细线都在同一个 g 里先画一条透明的宽命中线。
 */
export function LengthRewardPlots({ lo, hi, target, alpha, lmax, lcache }: Props) {
  const same = hi === lo;
  const kimiOk = kimiPoints(lo, hi, true);
  const kimiBad = kimiPoints(lo, hi, false);
  const l1Ok = lrPath(1, clipBelow(l1Points(target, alpha, true)));
  const l1Bad = lrPath(1, clipBelow(l1Points(target, alpha, false)));
  const dapo = lrPath(2, [dapoPoints(lmax, lcache)]);
  const marks: [number, number][] = [[0, lo], [0, hi], [1, target], [2, lmax - lcache], [2, lmax]];
  return (
    <div className="lrx">
      <Board
        width={LR.W}
        height={LR.H}
        label={`三种长度奖励：Kimi 组内 ${tok(lo)} 到 ${tok(hi)} 个 token，L1 目标 ${tok(target)}、α = ${alpha.toFixed(4)}，DAPO 从 ${tok(lmax - lcache)} 开始扣、${tok(lmax)} 扣到 −1`}
      >
        {TITLES.map((t, p) => (
          <g key={t}>
            <text className="lrx__title" x={LR.X0} y={p * LR.PANEL_H + 10}>
              {t}
            </text>
            {Y_TICKS.map((v) => (
              <g key={v}>
                <line className={v === 0 ? 'lrx__zero' : 'lrx__grid'} x1={LR.X0} y1={lrY(p, v)} x2={LR.X1} y2={lrY(p, v)} />
                <text className="lrx__tick" x={LR.X0 - 4} y={lrY(p, v) + 3} textAnchor="end">
                  {v === -1 ? '−1' : String(v)}
                </text>
              </g>
            ))}
          </g>
        ))}
        {marks.map(([p, x], i) => (
          <line key={i} className="lrx__mark" x1={lrX(x)} y1={lrY(p, 1)} x2={lrX(x)} y2={lrY(p, -1)} />
        ))}
        {X_TICKS.map((t) => (
          <text key={t} className="lrx__tick" x={lrX(t)} y={LR.TICK_Y} textAnchor="middle">
            {t === 0 ? '0' : `${t / 1024}k`}
          </text>
        ))}
        <text className="lrx__tick" x={LR.X1} y={LR.CAPTION_Y} textAnchor="end">
          回答长度（token）
        </text>
        <g className="lrx__kimi" data-hl="kimi">
          {same ? (
            <circle className="lrx__dot" cx={lrX(lo)} cy={lrY(0, 0)} r={3.5} />
          ) : (
            <>
              <path className="lrx__hit" d={lrPath(0, [kimiOk])} />
              <path className="lrx__hit" d={lrPath(0, [kimiBad])} />
              <path className="lrx__curve lrx__curve--ok" d={lrPath(0, [kimiOk])} />
              <path className="lrx__curve lrx__curve--bad" d={lrPath(0, [kimiBad])} />
            </>
          )}
        </g>
        <g className="lrx__l1" data-hl="l1">
          <path className="lrx__hit" d={l1Ok} />
          <path className="lrx__hit" d={l1Bad} />
          <path className="lrx__curve lrx__curve--ok" d={l1Ok} />
          <path className="lrx__curve lrx__curve--bad" d={l1Bad} />
        </g>
        <g className="lrx__dapo" data-hl="dapo">
          <path className="lrx__hit" d={dapo} />
          <path className="lrx__curve lrx__curve--ok" d={dapo} />
        </g>
        <g className="lrx__legend">
          <line className="lrx__key lrx__key--ok" x1={LR.X0} y1={LR.LEGEND_Y} x2={LR.X0 + 18} y2={LR.LEGEND_Y} />
          <text x={LR.X0 + 22} y={LR.LEGEND_Y + 3}>
            答对
          </text>
          <line className="lrx__key lrx__key--bad" x1={LR.X0 + 70} y1={LR.LEGEND_Y} x2={LR.X0 + 88} y2={LR.LEGEND_Y} />
          <text x={LR.X0 + 92} y={LR.LEGEND_Y + 3}>
            答错
          </text>
        </g>
      </Board>
      <div className="lrx__read mono">
        {same ? (
          <p className="lrx__row" data-hl="kimi">
            {'Kimi：组内长度都是 '}
            <b data-v="lo">{tok(lo)}</b>
            {'，长度奖励全为 0'}
          </p>
        ) : (
          <p className="lrx__row" data-hl="kimi">
            {'Kimi：组内 '}
            <b data-v="lo">{tok(lo)}</b>
            {' 到 '}
            <b data-v="hi">{tok(hi)}</b>
            {' 个 token，答对从 0.5 降到 −0.5，答错过了 '}
            <b data-v="mid">{tok((lo + hi) / 2)}</b>
            {' 才扣'}
          </p>
        )}
        <p className="lrx__row" data-hl="l1">
          {'L1：目标 '}
          <b data-v="target">{tok(target)}</b>
          {'，每偏 1000 个 token 扣 '}
          <b data-v="per1k">{(1000 * alpha).toFixed(2)}</b>
          {'，偏 '}
          <b data-v="zero">{tok(1 / alpha)}</b>
          {' 个时答对的也只剩 0'}
        </p>
        <p className="lrx__row" data-hl="dapo">
          {'DAPO：'}
          <b data-v="start">{tok(lmax - lcache)}</b>
          {' 个 token 开始扣，'}
          <b data-v="end">{tok(lmax)}</b>
          {' 扣到 −1'}
        </p>
      </div>
    </div>
  );
}

const fmtTok = (v: number): string => String(v * LR_UNIT);

/** 拖动组内长度、目标长度、系数和上限，看三种长度奖励的形状（overthinking 页「图示」） */
export default function LengthRewardExplorer() {
  return (
    <Explorable
      label="三种长度奖励：拖动组内最短和最长长度、目标长度、α、长度上限和缓冲区，看 Kimi k1.5、L1、DAPO 的奖励随回答长度怎么变"
      params={[
        { key: 'lo', label: '组内最短', min: 0, max: 24, initial: LR_INIT.lo, format: fmtTok },
        { key: 'hi', label: '组内最长', min: 24, max: 48, initial: LR_INIT.hi, format: fmtTok },
        { key: 'target', label: '目标长度 N', min: 1, max: 47, initial: LR_INIT.target, format: fmtTok },
        { key: 'alpha', label: 'α', min: 1, max: 10, initial: LR_INIT.alpha, format: (v) => (v / 10000).toFixed(4) },
        { key: 'lmax', label: '长度上限', min: 16, max: 48, initial: LR_INIT.lmax, format: fmtTok },
        { key: 'lcache', label: '缓冲区', min: 1, max: 16, initial: LR_INIT.lcache, format: fmtTok },
      ]}
    >
      {({ lo, hi, target, alpha, lmax, lcache }) => (
        <>
          <LengthRewardPlots lo={lo * LR_UNIT} hi={hi * LR_UNIT} target={target * LR_UNIT} alpha={alpha / 10000} lmax={lmax * LR_UNIT} lcache={lcache * LR_UNIT} />
          <p className="lrx__note">
            {`横轴是回答长度，0 到 ${LR_X_MAX} 个 token。Kimi k1.5 的奖励只在一组回答的最短和最长之间有定义，两者相等时全为 0；L1 的曲线加上了答对的 1 分，低于 −1 的部分没有画；DAPO 的惩罚加在对错的奖励上，本身不看对错。三条曲线按论文的公式精确算出。示意：组内长度、目标长度和系数都是假设的，初始值取 L1 的 α = 0.0003 和 DAPO 的 20480、4096。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/length-rewards.test.tsx`
Expected：`Tests  9 passed (9)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- LengthRewardExplorer（overthinking 的「图示」：Kimi k1.5、L1、DAPO 的长度奖励） ---------- */
.viz-svg .lrx__title { font-size: 9.5px; font-weight: 700; fill: var(--text-2); }
.lrx__grid { stroke: var(--border); stroke-width: 1; }
.lrx__zero { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .lrx__tick { font-size: 9px; fill: var(--text-2); }
.lrx__mark { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 1 3; }
.lrx__curve { fill: none; stroke-width: 2; }
.lrx__curve--ok { stroke: var(--accent); }
.lrx__curve--bad { stroke: var(--text-2); stroke-width: 1.5; stroke-dasharray: 5 3; }
.lrx__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1.2; }
.viz-svg .lrx__hit, .viz-svg [data-hl-on] .lrx__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.viz-svg .lrx__legend text { font-size: 9.5px; fill: var(--text-2); }
.lrx__key { stroke-width: 2; }
.lrx__key--ok { stroke: var(--accent); }
.lrx__key--bad { stroke: var(--text-2); stroke-width: 1.5; stroke-dasharray: 5 3; }
.lrx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.lrx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.lrx__read b { color: var(--accent); }
.lrx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.lrx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

`lrx__hit` 的两条选择器要一起写：全站的高亮规则 `.viz-svg [data-hl-on] :is(path)` 会给 `g` 里的每条 `path` 换上 `--link-hl` 的描边，第二条选择器更具体，让命中线在高亮时也保持透明（和 6b 的 `pkx__hit` 一样）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/length-rewards.test.tsx`，看到失败后恢复（先 `cp src/lib/length-rewards.ts .superpowers/sdd/6c-logs/length-rewards.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
- 答错的不截到 0（短的错答也加分）：`return correct ? lam : Math.min(0, lam);` 改成 `return lam;`：`1 failed`。
- 按组内最长归一化（不减最短）：`const lam = 0.5 - (len - lo) / (hi - lo);` 改成 `const lam = 0.5 - (len - lo) / hi;`：`2 failed`。
- 剪到 −1 的交点不按线性插值：`const t = (floor - pv) / (v - pv);` 改成 `const t = 0.5;`：`1 failed`。
- L1 省掉绝对值（写短了反而加分）：`alpha * Math.abs(target - len)` 改成 `alpha * (target - len)`：`2 failed`。
- 一样长时不按论文给 0：`if (hi === lo) return 0;` 改成 `if (hi === lo) return 0.5;`：`1 failed`。

除了剪线的交点（只有图里有），这些错误在 Task 8 的 Python 一侧也各有测试抓住（孪生实现两边一起测）。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `LengthRewardExplorer`（overthinking，`client:visible`）：Explorable，三种长度奖励随回答长度（0 到 24576 个 token）怎么变，三块从上到下是 Kimi k1.5 的组内长度奖励（答对、答错两条，只在组内最短到最长之间有定义，两者相等时只画一个点）、`L1-Exact` 的目标长度惩罚（加上答对的 1 分，低于 −1 的部分剪掉）和 `DAPO` 的软超长惩罚（不看对错）；六个滑块以 512 个 token 为一格（α 以 0.0001 为单位）：组内最短、组内最长、目标长度、α、长度上限、缓冲区。画图的是 `LengthRewardPlots`（`lo`、`hi`、`target`、`alpha`、`lmax`、`lcache`，长度都以 token 计）。示意数据，曲线按论文的公式精确算出，公式和几何在 `src/lib/length-rewards.ts`。细线在同一个 `g` 里先画一条透明的宽命中线 `lrx__hit`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `lrx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  74 passed (74)`、`Tests  514 passed (514)`；pytest `302 passed`；`49 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`607 passed`、`11 skipped`（这个任务只加单元测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/length-rewards.ts src/components/viz/LengthRewardExplorer.tsx tests/unit/length-rewards.test.tsx src/styles/viz.css README.md
git commit -m "feat: LengthRewardExplorer figure for overthinking (Kimi k1.5, L1 and DAPO length rewards)"
```

---

### Task 8: overthinking 知识点（三种长度奖励的 PyTorch 解法 + 页面 + E2E），从 r1-style-rl、cot-faithfulness、hybrid-thinking、thinking-budget、loss-aggregation 指过来

**推荐模型：** standard（内容照抄；改五个已有页面，其中 hybrid-thinking、thinking-budget 是本计划前面的任务写的）

**Files:**
- Create: `solutions/reasoning/overthinking.py`、`solutions/reasoning/test_overthinking.py`、`tests/e2e/overthinking.spec.ts`、`src/content/topics/reasoning/overthinking.mdx`
- Modify: `src/content/topics/reasoning/hybrid-thinking.mdx`（`related`）、`src/content/topics/reasoning/thinking-budget.mdx`（`related`）、`src/content/topics/reasoning/r1-style-rl.mdx`（`related`、`r1-aha` 的占位句）、`src/content/topics/reasoning/cot-faithfulness.mdx`（`faith-monitor` 的占位句）、`src/content/topics/alignment-rl/loss-aggregation.mdx`（`related`）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 7 的 `LengthRewardExplorer`（`client:visible`）；`overlong_penalty(lengths, max_len=20480, cache=4096)`（`solutions/alignment-rl/grpo_variants.py`，5c：长度不超过 `max_len - cache` 时是 0，之后线性扣到 `max_len` 时的 −1，再长也是 −1）。
- Produces：
  - `kimi_length_reward(lengths, correct)`、`l1_exact_reward(lengths, correct, target, alpha=0.0003)`、`dapo_length_reward(lengths, max_len=20480, cache=4096)`，输入都是一维张量（`correct` 是布尔张量）。
  - 页面 `reasoning/overthinking`，题目 id：`overthink-what`（概念）、`overthink-compare`（对比）、`overthink-early-exit`（开放）、`overthink-train`（开放）、`overthink-impl`（手撕）。
  - `@hl` 行：`kimi`（`torch.where(correct, lam, lam.clamp(max=0))`）、`l1`（`l1_exact_reward` 的 return）、`dapo`（`dapo_length_reward` 的 return）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/reasoning/test_overthinking.py`：

```python
import torch

from grpo_variants import overlong_penalty
from overthinking import dapo_length_reward, kimi_length_reward, l1_exact_reward

T, F = True, False


def test_kimi_gives_the_shortest_correct_answer_half_a_point_and_the_longest_minus_half():
    lengths = torch.tensor([4096, 10240, 16384])
    assert kimi_length_reward(lengths, torch.tensor([T, T, T])).tolist() == [0.5, 0.0, -0.5]


def test_kimi_never_gives_a_wrong_answer_a_bonus():
    lengths = torch.tensor([4096, 7168, 10240, 13312, 16384])
    wrong = kimi_length_reward(lengths, torch.tensor([F] * 5))
    assert wrong.tolist() == [0.0, 0.0, 0.0, -0.25, -0.5]
    right = kimi_length_reward(lengths, torch.tensor([T] * 5))
    assert (wrong <= right).all() and (wrong <= 0).all()


def test_kimi_is_zero_when_the_whole_group_has_the_same_length():
    out = kimi_length_reward(torch.tensor([12288, 12288, 12288]), torch.tensor([T, F, T]))
    assert out.dtype == torch.float32
    assert out.tolist() == [0.0, 0.0, 0.0]


def test_kimi_only_sees_lengths_relative_to_the_group():
    correct = torch.tensor([T, T, F, F])
    a = kimi_length_reward(torch.tensor([100, 200, 300, 500]), correct)
    b = kimi_length_reward(torch.tensor([100, 200, 300, 500]) * 3 + 50, correct)
    assert torch.allclose(a, b)
    # 同样 8192 个 token：在一组更长的回答里是最短的，在一组更短的回答里是最长的
    assert kimi_length_reward(torch.tensor([8192, 16384]), torch.tensor([T, T]))[0] == 0.5
    assert kimi_length_reward(torch.tensor([2048, 8192]), torch.tensor([T, T]))[1] == -0.5


def test_l1_peaks_at_the_target_and_falls_by_alpha_per_token_on_both_sides():
    lengths = torch.tensor([3096, 4096, 5096, 8192])
    right = l1_exact_reward(lengths, torch.tensor([T, T, T, T]), target=4096)
    wrong = l1_exact_reward(lengths, torch.tensor([F, F, F, F]), target=4096)
    assert torch.allclose(right, torch.tensor([0.7, 1.0, 0.7, -0.2288]))
    assert torch.allclose(right - wrong, torch.ones(4))


def test_dapo_is_flat_then_a_straight_line_down_to_minus_one():
    lengths = torch.tensor([0, 16384, 16896, 18432, 20480, 24576])
    out = dapo_length_reward(lengths)
    assert torch.allclose(out, torch.tensor([0.0, 0.0, -0.125, -0.5, -1.0, -1.0]))
    assert torch.equal(out, overlong_penalty(lengths))


def test_the_three_rewards_disagree_on_the_same_answer():
    # 一条 8192 个 token 的正确回答，组内 4096 到 16384，L1 的目标 4096
    n = torch.tensor([4096, 8192, 16384])
    ok = torch.tensor([T, T, T])
    assert abs(kimi_length_reward(n, ok)[1].item() - 1 / 6) < 1e-6
    assert abs(l1_exact_reward(n, ok, target=4096)[1].item() - (1 - 0.0003 * 4096)) < 1e-6
    assert dapo_length_reward(n)[1].item() == 0.0
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/reasoning/test_overthinking.py`
Expected：`1 error`，收集时 `ModuleNotFoundError: No module named 'overthinking'`。

- [ ] **Step 3: 实现**

新建 `solutions/reasoning/overthinking.py`：

```python
"""三种长度奖励：Kimi k1.5 的组内长度奖励（2501.12599）、L1 的目标长度惩罚（2503.04697）、DAPO 的软超长惩罚（2503.14476），PyTorch。"""
import torch

from grpo_variants import overlong_penalty


# @region:main
def kimi_length_reward(lengths, correct):
    # @step:1 一组回答按组内最短、最长归一化：λ = 0.5 − (len − min) / (max − min)，最短的 0.5，最长的 −0.5
    lo, hi = lengths.min(), lengths.max()
    if hi == lo:
        # ⚠️ 一组回答一样长时分母是 0，论文规定这时长度奖励全为 0
        return torch.zeros(lengths.shape)
    lam = 0.5 - (lengths - lo) / (hi - lo)
    # @step:2 答对的拿 λ；答错的拿 min(0, λ)：短的错答不加分，长的错答照样扣
    return torch.where(correct, lam, lam.clamp(max=0))  # @hl:kimi


def l1_exact_reward(lengths, correct, target, alpha=0.0003):
    # @step:3 L1-Exact：答对得 1，再按和目标长度 N 的差扣 α |N − n|
    return correct.float() - alpha * (target - lengths).abs()  # @hl:l1


def dapo_length_reward(lengths, max_len=20480, cache=4096):
    # @step:4 DAPO 的软超长惩罚：直接复用 grpo_variants 的 overlong_penalty
    # 💡 它只看长度、不看对错，加在对错的奖励上；长度不超过 L_max − L_cache 时不扣分
    return overlong_penalty(lengths, max_len, cache)  # @hl:dapo
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py -- solutions/reasoning/test_overthinking.py`
Expected：`7 passed`。

Run: `npm run test:py`
Expected：`309 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`。改之前 `cp solutions/reasoning/overthinking.py .superpowers/sdd/6c-logs/overthinking.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/reasoning/test_overthinking.py -o addopts=`，看完 `cp .superpowers/sdd/6c-logs/overthinking.py.bak solutions/reasoning/overthinking.py` 改回去：

1. 答错的不截到 0：把 `torch.where(correct, lam, lam.clamp(max=0))` 改成 `torch.where(correct, lam, lam)`。Expected：`1 failed, 6 passed`（`test_kimi_never_gives_a_wrong_answer_a_bonus`）。
2. 按组内最长归一化（不减最短）：把 `lam = 0.5 - (lengths - lo) / (hi - lo)` 改成 `lam = 0.5 - (lengths - lo) / hi`。Expected：`4 failed, 3 passed`（`test_kimi_gives_the_shortest_correct_answer_half_a_point_and_the_longest_minus_half`、`test_kimi_never_gives_a_wrong_answer_a_bonus`、`test_kimi_only_sees_lengths_relative_to_the_group`、`test_the_three_rewards_disagree_on_the_same_answer`）。
3. L1 省掉绝对值（写短了反而加分）：把 `alpha * (target - lengths).abs()` 改成 `alpha * (target - lengths)`。Expected：`2 failed, 5 passed`（`test_l1_peaks_at_the_target_and_falls_by_alpha_per_token_on_both_sides`、`test_the_three_rewards_disagree_on_the_same_answer`）。
4. 一样长时不按论文给 0：把 `        return torch.zeros(lengths.shape)` 改成 `        return torch.full(lengths.shape, 0.5)`。Expected：`1 failed, 6 passed`（`test_kimi_is_zero_when_the_whole_group_has_the_same_length`）。

这四个错误和 Task 7 的 TS 一侧一一对应（`kimiReward`、`l1Reward`），两边都抓得住；DAPO 的公式由 5c 的 `test_grpo_variants.py` 和 Task 7 的 `dapoPenalty` 测试锁定。

恢复后 `cmp .superpowers/sdd/6c-logs/overthinking.py.bak solutions/reasoning/overthinking.py` 没有输出，再跑一次，`7 passed`。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/overthinking.spec.ts`：

```ts
import { expect, test } from '@playwright/test';
import { topic } from './content';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/overthinking/';
const CODE = 'figure.ac';
const TITLE = '「过度思考、提前退出与长度压缩」那一页';

test('the length-reward explorer: Kimi, L1 and DAPO at the initial setting, a group of equal lengths, a steeper L1 and a shorter DAPO ramp', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  await expect(fig.locator('.lrx__kimi .lrx__curve')).toHaveCount(2);
  await expect(fig.locator('.lrx__l1 .lrx__curve')).toHaveCount(2);
  await expect(fig.locator('.lrx__dapo .lrx__curve')).toHaveCount(1);
  await expect(fig.locator('.lrx__hit')).toHaveCount(5);
  await expect(v('lo')).toHaveText('4096');
  await expect(v('hi')).toHaveText('16384');
  await expect(v('mid')).toHaveText('10240');
  await expect(v('per1k')).toHaveText('0.30');
  await expect(v('zero')).toHaveText('3333');
  await expect(v('start')).toHaveText('16384');
  await expect(v('end')).toHaveText('20480');

  const slider = (name: string) => fig.getByRole('slider', { name, exact: true });
  await slider('组内最短').focus();
  await slider('组内最短').press('End');
  await slider('组内最长').focus();
  await slider('组内最长').press('Home');
  await expect(slider('组内最短')).toHaveAttribute('aria-valuetext', '12288');
  await expect(fig.locator('.lrx__kimi .lrx__curve')).toHaveCount(0);
  await expect(fig.locator('.lrx__dot')).toHaveCount(1);
  await expect(fig.locator('.lrx__row[data-hl="kimi"]')).toHaveText('Kimi：组内长度都是 12288，长度奖励全为 0');

  await slider('α').focus();
  await slider('α').press('End');
  await expect(slider('α')).toHaveAttribute('aria-valuetext', '0.0010');
  await expect(v('per1k')).toHaveText('1.00');
  await expect(v('zero')).toHaveText('1000');

  await slider('缓冲区').focus();
  await slider('缓冲区').press('Home');
  await expect(v('start')).toHaveText('19968');
  await expect(v('end')).toHaveText('20480');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights up its reward and its readout', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const [key, text] of [
    ['kimi', 'return torch.where(correct, lam, lam.clamp(max=0))'],
    ['l1', 'return correct.float() - alpha * (target - lengths).abs()'],
    ['dapo', 'return overlong_penalty(lengths, max_len, cache)'],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`svg [data-hl="${key}"][data-hl-on]`), key).toHaveCount(1);
    await expect(fig.locator(`.lrx__row[data-hl="${key}"][data-hl-on]`), key).toHaveCount(1);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
  }
});

test('pointing at the Kimi curve lights the curve, its readout and the line that picks λ by correctness', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  // 对准答对那条线的透明命中路径：沿线 20% 处往上 3px，在细线外面，也离答错那条线（左半段是 0 那条横线）的命中路径够远
  const hit = fig.locator('.lrx__kimi .lrx__hit').first();
  await hit.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await hit.evaluate((el) => {
    const path = el as SVGPathElement;
    const p = path.getPointAtLength(path.getTotalLength() * 0.2);
    const m = path.getScreenCTM()!;
    return { x: m.a * p.x + m.c * p.y + m.e, y: m.b * p.x + m.d * p.y + m.f - 3 };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.getAttribute('class'), xy)).toBe('lrx__hit');
  if (info.project.name === 'mobile') await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
  await expect(fig.locator('.lrx__kimi[data-hl-on]')).toHaveCount(1);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText('torch.where(correct, lam, lam.clamp(max=0))');
  await expect(page.locator('[data-hl-on]')).toHaveCount(3);
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/overthinking.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def kimi_length_reward(lengths, correct):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「token 级与序列级 loss 聚合」那一页');
});

test('the correct-answer curves keep the accent colour in dark mode and the wrong-answer ones are dashed', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const accent = await tokenColor(page, '--accent');
  expect(await fig.locator('.lrx__kimi .lrx__curve--ok').evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await fig.locator('.lrx__dapo .lrx__curve--ok').evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await fig.locator('.lrx__l1 .lrx__curve--bad').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--text-2'));
  expect(await fig.locator('.lrx__l1 .lrx__curve--bad').evaluate((el) => getComputedStyle(el).strokeDasharray)).not.toBe('none');
  expect(await fig.locator('[data-v="mid"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the figures fit; the R1, faithfulness, budget, hybrid and loss-aggregation pages point here; the module page lists it with code', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
  for (const id of ['reasoning/r1-style-rl/', 'reasoning/thinking-budget/', 'reasoning/hybrid-thinking/', 'alignment-rl/loss-aggregation/']) {
    await page.goto(id);
    await expect(page.locator('#related a[href$="reasoning/overthinking/"]'), id).toHaveCount(1);
  }
  await page.goto('reasoning/r1-style-rl/');
  await expect(page.locator('#interview .qi[data-qid="r1-aha"]')).toContainText(TITLE);
  await page.goto('reasoning/cot-faithfulness/');
  await expect(page.locator('#interview .qi[data-qid="faith-monitor"]')).toContainText(TITLE);
  await page.goto('reasoning/');
  const card = page.locator('article[data-topic="overthinking"]');
  await expect(card).toContainText(`${topic('overthinking').questions.length} 道面试题`);
  await expect(card).toContainText('含手撕');
});
```

悬停 Kimi 那条线的一条不用 `point()`：细线画在透明命中路径的上面，对命中路径 `hover()` 时正中间落在细线上，Playwright 认为被挡住，重试到超时；给 `position` 在 390 上会偏出命中带。所以用 `getPointAtLength` 和 `getScreenCTM` 算出线外 3px 的点，先断言 `elementFromPoint` 是 `lrx__hit`，再 `page.mouse.move`（电脑）或 `page.touchscreen.tap`（手机）。这一条同时确认了透明命中路径接得住线外的悬停。

- [ ] **Step 7: 跑 E2E，确认失败**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/overthinking.spec.ts`
Expected：`49 page(s) built`；`12 failed`（页面还不存在）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

新建 `src/content/topics/reasoning/overthinking.mdx`：

````mdx
---
title: 过度思考、提前退出与长度压缩
module: reasoning
order: 10
summary: 推理模型常常想得太多：简单题也写几千个 token，答对以后还在反复验证；有时又想得太少：频繁换思路，每条都没走到底。缩短推理有两条路：推理时在合适的地方提前退出；训练时在奖励里加长度项，或者在压缩过的推理上 SFT。长度奖励的形状决定了模型学到什么，压得太狠，难题也会被压短
keyPoints:
  - 过度思考：2412.21187 发现，问「2 加 3 等于几」时 `o1` 一类的模型平均比普通模型多用 1,953% 的 token；在三个数学测试集上，两个这类模型答对时超过 92% 的情况第一轮解答就已经给出正确答案。思考不足：2501.18585 在三个难的测试集、两个开源的这类模型上发现，答错时比答对时平均多用 225% 的 token，换思路的频率高 418%，超过 70% 的错误回答里至少有一个正确的思路
  - 提前退出：`DEER`（2504.15895）在「Wait」一类的转折处让模型先写一个试探答案，答案 token 的平均最大概率超过阈值（论文取 0.95）就停止思考；论文的 v3 说在 11 个模型上把 CoT 平均缩短 19.1% 到 80.1%，准确率高 0.3% 到 5.0%
  - 长度奖励：Kimi k1.5（2501.12599）在一组回答里按长度排位，答对的最短 +0.5、最长 −0.5，答错的只罚不奖；`L1`（2503.04697）按和目标长度的差扣分；`DAPO`（2503.14476）只在接近长度上限时线性扣分，不看对错。`ALP`（2506.05256）按组内的解出率调惩罚，容易的题罚得重
  - SFT 压缩：`TokenSkip`（2502.12067）删掉 CoT 里不重要的 token 再微调，在 `Qwen2.5-14B-Instruct` 上 GSM8K 的推理 token 从 313 减到 181，准确率降不到 0.4%；`CoT-Valve`（2502.09601）用 LoRA 的一个方向调推理链的长短。风险是难题也被压短、模型学会过早作答
stats:
  - { value: "1,953%", label: "2412.21187：问「2 加 3 等于几」时，长推理模型平均比普通模型多用的 token" }
  - { value: "92%", label: "2412.21187：两个长推理模型在三个数学测试集上答对时，第一轮解答就已经给出正确答案的情况超过这个比例" }
  - { value: "7747 → 2405", label: "2510.15110：一个 7B 推理模型用截断式长度惩罚做 RL 前后的平均回答长度（token），各基准的准确率没有下降" }
questions:
  - id: overthink-what
    type: 概念
    q: 什么是过度思考和思考不足？各有什么证据？「有害的过度思考」又是什么？
    a: |
      **过度思考**：题目早就解出来了，模型还在写。2412.21187 问「2 加 3 等于几」，`o1` 一类的模型平均比普通模型多用 1,953% 的 token，一个例子里写了 13 个解答。论文把回答切成一轮一轮的解答，在三个数学测试集上统计 `QwQ-32B-Preview` 和 DeepSeek-R1 答对时第一次出现正确答案的位置：超过 92% 的情况下，第一轮解答就已经给出正确答案，后面几轮大多是换个方法再验证一遍，对准确率的贡献很小。

      **思考不足**：方向相反，模型频繁换思路，每条都没走到底。2501.18585 在 MATH-500、GPQA Diamond、AIME 2024 上看 `QwQ-32B-Preview` 和 DeepSeek-R1 两个模型，发现答错时比答对时平均多用 225% 的 token，因为换思路的频率高 418%；超过 70% 的错误回答里至少有一个正确的思路，只是被半路放弃了。论文的解码办法 `TIP` 在一个思路开头的若干个位置上，把「alternatively」一类换思路的词的 logit 减去一个数，让模型在当前思路上多走一会儿。

      **有害的过度思考**：已经答对，接着想反而改错。2604.10739 发现思考 token 的边际收益随预算增加明显递减，更长的推理常伴随着放弃之前正确的答案，而且最合适的思考长度随题目难度变化。2026 年的 2606.02835 把它和「多余但无害」的过度思考分开：摘要说在多模态基准上，停在第一次答对的前缀，准确率比正常推理最多高 21%；常见的提前停止能把多余的推理减少最多 50%，却治不了有害的那种。

      两种现象说明长度本身不是目标：简单题要少想，难题要在一条思路上想透。
  - id: overthink-compare
    type: 对比
    q: 对照本页「图示」一节，在初始设置下，三种长度奖励从哪里开始扣分？答对和答错的两条线是什么关系？哪一种不看对错？
    a: |
      - **Kimi k1.5**：只在组内最短（4096）到最长（16384）之间有定义。答对的一条从 0.5 直线降到 −0.5，过了中点 10240 才变成负的；答错的一条在中点以前是 0（短的错答不加分），中点以后和答对的那条重合（长的错答照样扣）。一条 8192 个 token 的正确回答拿 $0.5 - 4096 / 12288 \approx 0.17$。
      - **L1**：两条线平行，差 1 分（答对的那 1 分）。峰在目标长度 4096，往两边每偏 1000 个 token 扣 0.3，偏 3333 个时答对的也只剩 0。同样 8192 个 token 的正确回答拿 $1 - 0.0003 \times 4096 \approx -0.23$：L1 罚的是没照目标长度写，写短了也扣。
      - **DAPO**：只有一条线，不看对错。16384 以前不扣，之后线性扣到 20480 时的 −1。8192 个 token 的回答不扣分。

      三者的区别：Kimi 看组内的相对长度，整组一起变长时奖励不变；L1 看和目标的绝对距离；DAPO 只防超出长度上限，在上限以下不管长短。
  - id: overthink-early-exit
    type: 开放
    q: 推理时怎么提前退出？用什么信号决定停？这些信号可靠吗？
    a: |
      **`DEER`**（2504.15895）由三部分组成：

      1. 盯着推理的转折处：模型写到「Wait」一类换思路的词（另一种做法按步骤开头 token 的熵判断）时，把这里当作可以退出的位置；
      2. 把这个词换成引导作答的「final answer」，让模型马上写一个试探答案；
      3. 取试探答案每个 token 的最大概率、再求平均作为置信度，超过阈值（论文取 0.95）就停止思考、正式作答；否则撤掉试探答案，沿原来的推理接着写。

      论文的 v3 说在 10 个基准、11 个模型上把 CoT 平均缩短 19.1% 到 80.1%，准确率高 0.3% 到 5.0%；v1 只测了 DeepSeek 系列的模型和 4 个基准，报告的是缩短 31% 到 43%、准确率高 1.7% 到 5.7%。写试探答案要多花一些计算，论文另给了一个并行的版本来压这部分开销。

      **别的信号**：几次试探的答案是否一致、学一个停止规则、固定一个 token 预算。

      - 2026 年的 2609.09989 专门检验「几次试探的答案一致就停」：摘要说，预先登记的 3,520 种一致性规则没有一种通过事先定好的三条标准，`DEER` 式的边界置信度却都通过了；在仍能省 32% token 的规则下，每 9 次停止就有 1 次停在之后会被模型自己放弃的答案上。作者的解释是，答案一致只说明当前答案在固定的探测方式下不变，不说明推理已经结束。
      - 2026 年的 2606.30852 比较学出来的停止规则和一个固定的 token 预算：摘要说在 4 个模型、5 个基准上没有一种总是更好；在 5% 的风险目标下，`Qwen3` 在自由作答的数学题上，学出来的规则比固定预算多省 10.4 到 17.0 个百分点的 token，准确率比完整推理低 2.4 到 2.9 个点；用到没校准过的任务上，44 组里有 18 组超出风险目标。
      - 2026 年的 2606.02835 的摘要说，常见的提前停止能减少多余的推理，却治不了答对以后又改错的那种过度思考。

      **面试时的回答。** 提前退出不用训练，风险是停早了。选信号要看它衡量的是不是「推理已经够了」，而不是「答案暂时没变」；上线前要在自己的数据上校准阈值，按「完整推理答对、提前退出答错」的比例控制风险。
  - id: overthink-train
    type: 开放
    q: 训练时怎么让模型想得更短？几种长度奖励有什么不同？压长度有什么风险？
    a: |
      **为什么 RL 会让回答变长。** 2504.05185 的 v3 认为，变长不全是因为推理更深：用 PPO、GRPO 训练时，答错的回答会在损失上推着策略写得更长，训练集里解不出的题越多，这个倾向越强。它的做法是在一小批解得出的题上再做一小段 RL：`DeepSeek-R1-Distill-Qwen-1.5B` 只在 8 道 MATH 题上用 PPO 再训，四个基准的平均长度从 6848 降到 3119 个 token；MATH-500 的准确率从 84.2 降到 81.0，MMLU 的理工科子集从 40.6 升到 53.1（v3 的表 2；v1 的摘要只说 RL 的优化本身会让回答变长，没有归到答错的回答上）。按回答平均的 loss 也会偏向长的错误回答，见「token 级与序列级 loss 聚合」那一页。

      **在奖励里加长度项。**

      1. Kimi k1.5（2501.12599 §2.3.3）：按组内的相对长度给分，答对的越短越好，答错的只罚不奖（式子见本页「推导」一节）；这一项乘一个权重加到原来的奖励上。论文说一开始就加会拖慢训练，所以先不加，之后再用固定的权重。
      2. `L1`（2503.04697）：按和提示里目标长度的差扣分，见「Thinking budget：预算控制与 budget forcing」那一页。
      3. `DAPO`（2503.14476）：只在接近长度上限时扣分，见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页；它要解决的是被截断的回答带来的奖励噪声，不是压长度。
      4. 按难度区分：`ALP`（2506.05256）对每道题按组内的解出率调惩罚，容易的题多写一个 token 扣得多，难题几乎不罚；摘要说 `DeepScaleR-1.5B` 的平均 token 用量减少 50%，表现没有明显下降。
      5. 截断：`DLER`（2510.15110）只用最简单的截断（超过长度的回答不给分），再配上 batch 级的奖励归一化、更高的 clip 上界和动态采样；一个 7B 推理模型的平均长度从 7747 降到 2405，各基准的准确率没有下降。作者认为以前截断会掉点，是 RL 优化没做好，不是惩罚不够精巧。

      **不改奖励的做法。**

      - SFT：`TokenSkip`（2502.12067）按重要性删掉 CoT 里的 token 再微调，`Qwen2.5-14B-Instruct` 在 GSM8K 上的推理 token 从 313 减到 181，准确率降不到 0.4%；`CoT-Valve`（2502.09601）在参数空间里找一个控制长度的方向（用 LoRA），`QwQ-32B-Preview` 在 GSM8K 上从 741 个 token 降到 225 个，准确率从 95.07% 到 94.92%。
      - 2026 年的 2607.21793（`QLPO`）先多采一些回答，再重采样训练组：保持对错的比例，偏向留下短的正确回答和长的错误回答；摘要说在 1.5B 到 32B 的模型上回答缩短 30% 到 70%，推理表现保持。
      - 2026 年的 2609.31619 只训练模型预测自己推理到一半时的置信度，损失里没有任何长度目标；摘要说在准确率相当时生成的 token 最多少 25%。

      **风险。** 难题也被压短；模型学会过早作答；奖励只看长度时会被钻空子，例如省掉必要的验证。所以要按难度区分（`ALP`，或者 Kimi 的组内归一化），并在难题上单独看准确率。为了省推理成本加的长度惩罚，还可能让模型把推理挪进激活、跳过重要的步骤，见「CoT 忠实性与可监控性」那一页。
  - id: overthink-impl
    type: 手撕
    q: 用 PyTorch 写三种长度奖励：Kimi k1.5 的组内长度奖励、`L1-Exact` 的目标长度惩罚、DAPO 的软超长惩罚。
    a: |
      完整代码和测试见本页「手撕」一节。Kimi 的核心是两行：

      ```python
      lam = 0.5 - (lengths - lo) / (hi - lo)
      reward = torch.where(correct, lam, lam.clamp(max=0))
      ```

      要点：

      - **Kimi**：最短、最长从这一组里取；一组一样长时分母是 0，论文规定全为 0；答错的用 `clamp(max=0)`，短的错答不加分。奖励只看组内的相对长度，整组平移、放大都不变。
      - **`L1-Exact`**：`correct.float() - alpha * (target - lengths).abs()`；绝对值不能省，写短了也要扣。
      - **DAPO**：直接复用「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页的 `overlong_penalty`，不看对错。
      - **测试**：Kimi 在组内最短、中点、最长处是 0.5、0、−0.5；答错的从不为正；一样长时全为 0；同样长度在不同的组里奖励不同；L1 在目标处是 1、偏 1000 个 token 是 0.7，答对和答错差 1；DAPO 在 16384、18432、20480 处是 0、−0.5、−1。
related: [thinking-budget, hybrid-thinking, r1-style-rl, loss-aggregation]
papers:
  - { title: "Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs", arxiv: "2412.21187", year: 2024 }
  - { title: "Kimi k1.5: Scaling Reinforcement Learning with LLMs", arxiv: "2501.12599", year: 2025 }
  - { title: "Thoughts Are All Over the Place: On the Underthinking of o1-Like LLMs", arxiv: "2501.18585", year: 2025 }
  - { title: "CoT-Valve: Length-Compressible Chain-of-Thought Tuning", arxiv: "2502.09601", year: 2025 }
  - { title: "TokenSkip: Controllable Chain-of-Thought Compression in LLMs", arxiv: "2502.12067", year: 2025 }
  - { title: "L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning", arxiv: "2503.04697", year: 2025 }
  - { title: "DAPO: An Open-Source LLM Reinforcement Learning System at Scale", arxiv: "2503.14476", year: 2025 }
  - { title: "Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models", arxiv: "2503.16419", year: 2025 }
  - { title: "Concise Reasoning via Reinforcement Learning", arxiv: "2504.05185", year: 2025 }
  - { title: "Dynamic Early Exit in Reasoning Models", arxiv: "2504.15895", year: 2025 }
  - { title: "Just Enough Thinking: Efficient Reasoning with Adaptive Length Penalties Reinforcement Learning", arxiv: "2506.05256", year: 2025 }
  - { title: "DLER: Doing Length pEnalty Right - Incentivizing More Intelligence per Token via Reinforcement Learning", arxiv: "2510.15110", year: 2025 }
  - { title: "When More Thinking Hurts: Overthinking in LLM Test-Time Compute Scaling", arxiv: "2604.10739", year: 2026 }
  - { title: "Thinking Past the Answer: Evaluating Harmful Overthinking in Large Reasoning Models", arxiv: "2606.02835", year: 2026 }
  - { title: "When Does Learning to Stop Help? Configuring Risk-Controlled Early Exit for Reasoning-Model Services", arxiv: "2606.30852", year: 2026 }
  - { title: "QLPO: Quadrant-weighted Sampling for Length-aware Policy Optimization", arxiv: "2607.21793", year: 2026 }
  - { title: "Stable Answers, Unfinished Reasoning: Why Self-Consensus Is Not a Safe Early-Exit Signal", arxiv: "2609.09989", year: 2026 }
  - { title: "Learning to Stop without Learning to Stop: Self-Supervised Confidence Training Improves Reasoning Efficiency", arxiv: "2609.31619", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import LengthRewardExplorer from '@/components/viz/LengthRewardExplorer';

## 直觉

推理模型的长篇思考是 RL 训出来的（见「R1 式 RL：推理模型是怎么训出来的」那一页），训练时回答越来越长，常被当成模型在学着多想。可是长不等于想得好：简单题上第一轮就答对了，后面的几千个 token 只是在反复验证；难题上又可能频繁换思路，哪条都没走到底。

缩短推理有两条路。推理时在合适的地方停下：每到一个转折处，让模型先试着作答，有把握就停。训练时把长度写进奖励：同一道题的几条回答里，答对而且短的多给分。前者不改权重，后者改的是模型自己「想多久」的习惯。给定预算时怎么控制长度，见「Thinking budget：预算控制与 budget forcing」那一页；想不想由谁决定，见「思考 / 不思考混合模式与推理强度」那一页。

<mark>长度奖励的形状决定模型学到什么：罚组内的相对长度、罚偏离目标，还是只罚超出上限，压出来的长度和丢掉的准确率都不一样。</mark>

## 图示

<LengthRewardExplorer client:visible />

电脑上把鼠标移到某条曲线上（手机上点一下），同一种奖励的线、读数里对应的一行和「手撕」里算这种奖励的一行一起高亮。把「组内最短」和「组内最长」都拖到 12288，Kimi 的奖励只剩一个点、全为 0；把 α 拖大，L1 的两条线变陡；把「缓冲区」拖小，DAPO 的斜坡变短、变陡。

## 推导

**Kimi k1.5 的组内长度奖励。** 一道题采 $k$ 条回答，长度是 $\ell_i$，组内最短、最长是 $\ell_\text{min}$、$\ell_\text{max}$：

$$
\lambda_i = 0.5 - \frac{\ell_i - \ell_\text{min}}{\ell_\text{max} - \ell_\text{min}}
$$

答对的拿 $\lambda_i$，答错的拿 $\min(0, \lambda_i)$；$\ell_\text{max} = \ell_\text{min}$ 时全为 0。最短的回答 $\lambda = 0.5$，最长的 $\lambda = -0.5$，所以一组里长度奖励的范围总是 1，和这组本身多长无关；整组平移或放大，奖励都不变。

**L1 和 DAPO。** `L1-Exact` 是 $r = \mathbf{1}[\text{答对}] - \alpha \, |N - \ell|$，$N$ 是提示里写的目标长度（见「Thinking budget：预算控制与 budget forcing」那一页，那里把实际长度记作 $n_y$）。DAPO 的软超长惩罚记 $L_0 = L_\text{max} - L_\text{cache}$：

$$
r^\text{len} = \begin{cases}
0 & \ell \le L_0 \\[2pt]
-\dfrac{\ell - L_0}{L_\text{cache}} & L_0 < \ell \le L_\text{max} \\[2pt]
-1 & \ell > L_\text{max}
\end{cases}
$$

**三者在罚什么。** Kimi 在一组回答里比长短：答对的越短越好，答错的长了也扣，所以会直接把回答往短里推；它只看组内排位，一组都很长时最短的那条仍然拿 0.5。L1 罚的是和目标长度 $N$ 的偏差，对错都扣，写短了也扣。DAPO 在 $L_0$ 以下对长度没有任何压力，只防回答超出上限。加长度项时还要看它和对错奖励的相对大小：Kimi 的长度奖励乘一个权重再加；L1 在 $\alpha = 0.0003$ 时，偏 3333 个 token 就抵掉了答对的 1 分。

<Callout type="warn">
本页长度压缩的结果大多来自数学题（`DEER` 的 v3 也测了理工类和代码题），模型多在 1.5B 到 32B 之间，每篇只和自己选的基线比；「缩短 X%、准确率不降」依赖各自的预算和基准。比较长度压缩时，要在同样的基准上同时看长度和准确率，并单独看难题。
</Callout>

## 手撕

下面用 PyTorch 写三种长度奖励，DAPO 的那一种直接复用「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页的 `overlong_penalty`。测试检查：Kimi 在组内最短、中点、最长处的取值；答错的从不为正；一组一样长时全为 0；同样长度在不同的组里奖励不同；L1 在目标处最高、两边对称；DAPO 三段的分界。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="reasoning/overthinking.py" region="main" />
````

- [ ] **Step 9: 已有页面的指向和 `related`**

六处修改：四处让 `related` 双向，两处把 6b 留下的占位句换成指向本页的句子（「6b 决定」→「给 6c 的待办」）。

`src/content/topics/reasoning/hybrid-thinking.mdx`，Task 6 改出来的那一行：

原文：

```mdx
related: [r1-style-rl, thinking-budget]
```

改成：

```mdx
related: [r1-style-rl, thinking-budget, overthinking]
```

`src/content/topics/reasoning/thinking-budget.mdx`，Task 6 写的那一行：

原文：

```mdx
related: [test-time-scaling, hybrid-thinking]
```

改成：

```mdx
related: [test-time-scaling, hybrid-thinking, overthinking]
```

`src/content/topics/reasoning/r1-style-rl.mdx`，Task 4 改出来的那一行：

原文：

```mdx
related: [grpo-variants, rl-reasoning-boundary, hybrid-thinking]
```

改成：

```mdx
related: [grpo-variants, rl-reasoning-boundary, hybrid-thinking, overthinking]
```

`src/content/topics/reasoning/r1-style-rl.mdx`，`r1-aha` 的最后一条（「想得太多、答对以后还在想的问题，」后面）：

原文：

```mdx
Reasoning 模块之后讲过度思考时再展开。
```

改成：

```mdx
见「过度思考、提前退出与长度压缩」那一页。
```

`src/content/topics/reasoning/cot-faithfulness.mdx`，`faith-monitor` 里 2503.11926 和 2507.11473 那一句的末尾：

原文：

```mdx
Reasoning 模块之后讲过度思考时再展开。
```

改成：

```mdx
长度惩罚的做法见「过度思考、提前退出与长度压缩」那一页。
```

（cot-faithfulness 的 `related` 不改：本页的 `overthink-train` 已经指向「CoT 忠实性与可监控性」那一页，前沿文件 D 节只要求换掉占位句。）

`src/content/topics/alignment-rl/loss-aggregation.mdx`：

原文：

```mdx
related: [grpo-variants, rl-scaling]
```

改成：

```mdx
related: [grpo-variants, rl-scaling, overthinking]
```

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/overthinking.spec.ts`
Expected：`50 page(s) built`；`12 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
overthinking 的 `kimi`（Kimi k1.5 的两条线或一个点、读数的第一行，以及 `overthinking.py` 里按对错选 λ 的一行）、`l1`（L1 的两条线、读数的第二行和 `l1_exact_reward` 的 return 一行）、`dapo`（DAPO 的线、读数的第三行和 `dapo_length_reward` 的 return 一行）；mlp-backprop 的计算图节点
```

`README.md`，「现有的解法」那一句，在 `coding/mlp_backprop.py` 前面：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`reasoning/overthinking.py`（三种长度奖励：Kimi k1.5 的组内长度奖励、`L1-Exact` 的目标长度惩罚和 DAPO 的软超长惩罚，PyTorch；从 `grpo_variants` 导入 `overlong_penalty`）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  514 passed (514)`（本任务不加单元测试）；pytest `309 passed`；`50 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`621 passed`、`11 skipped`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 64、对比 38、计算 33、开放 43、手撕 32，共 210 题。

Run: `grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立" src/content/topics/reasoning/overthinking.mdx solutions/reasoning/overthinking.py`
Expected：没有输出。

Run: `grep -c "Reasoning 模块之后" src/content/topics/reasoning/r1-style-rl.mdx src/content/topics/reasoning/cot-faithfulness.mdx`
Expected：两个文件都是 `0`（6b 留下的占位句都换掉了）。

页面里按 id 引用的论文都在 `papers` 里（「6b 审核后确认的事实」）：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; listed=set(re.findall(r"arxiv: \"([0-9.]+)\"",fm)); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-listed))' src/content/topics/reasoning/overthinking.mdx
```

Expected：打印 `[]`。

- [ ] **Step 13: 人工看一遍**

`npm run build && npx astro preview --port 4399 --host 127.0.0.1`，打开 `http://127.0.0.1:4399/reasoning/overthinking/`。四种组合都看一遍（1280 亮、1280 暗、390 亮、390 暗），每种都悬停一次；悬停细线时对准透明命中路径上的点，不要对准 `g` 的包围盒中心：
- 1280 宽：可调图有三块，从上到下是「Kimi k1.5：组内长度奖励」「L1：目标长度惩罚（加上答对的 1 分）」「DAPO：软超长惩罚（不看对错）」，纵轴 1、0、−1，横轴 0 到 24k。Kimi 的实线从 4096 处的 0.5 降到 16384 处的 −0.5，虚线到 10240 以前贴着 0；L1 两条平行的折线峰在 4096，答错的那条很快剪到 −1；DAPO 一条线 16384 以前是 0，20480 降到 −1。下面三行读数、一段「示意」说明。
- 拖滑块：「组内最短」拖到最右、「组内最长」拖到最左，Kimi 只剩一个点，读数变成「组内长度都是 12288，长度奖励全为 0」；α 拖大，L1 变陡，读数里「每偏 1000 个 token 扣」变大；「缓冲区」拖小，DAPO 的斜坡变短。
- 鼠标移到 Kimi 的线上：两条线、读数第一行和「手撕」里 `torch.where(correct, lam, lam.clamp(max=0))` 一行一起高亮；移到 L1、DAPO 的代码行上，各自的线和读数一起高亮。
- `overthink-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。推导一节的两个公式没有被截断。
- 390 宽：图缩到屏幕宽度内，滑块能拖；展开所有答案，页面没有横向滚动；公式不在自己的框里滚动；代码块在自己的框里横向滚动。
- 暗色主题：答对的实线是主色，答错的虚线是灰色，读数里的数字是主色。
- 页面底部「相关知识点」有 thinking-budget、hybrid-thinking、r1-style-rl、loss-aggregation，四页底部也链回本页；r1-style-rl 的 `r1-aha`、cot-faithfulness 的 `faith-monitor` 都有指向本页的一句。首页 Reasoning 的卡片写「12 个知识点 · 62 题」；reasoning 模块页（`/reasoning/`）里本页的卡片写「5 道面试题 · 含手撕」。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出（没停掉就按查到的 PID 停）。

- [ ] **Step 14: 提交**

```bash
git add solutions/reasoning/overthinking.py solutions/reasoning/test_overthinking.py tests/e2e/overthinking.spec.ts src/content/topics/reasoning/overthinking.mdx src/content/topics/reasoning/hybrid-thinking.mdx src/content/topics/reasoning/thinking-budget.mdx src/content/topics/reasoning/r1-style-rl.mdx src/content/topics/reasoning/cot-faithfulness.mdx src/content/topics/alignment-rl/loss-aggregation.mdx README.md
git commit -m "feat: overthinking topic with three length rewards, tests and E2E; link it from r1-style-rl, cot-faithfulness, hybrid-thinking, thinking-budget and loss-aggregation"
```

---

## 依赖 6a、6b 的原文

下面 13 条原文在 6c 开始以前就在仓库里（6a、6b、第 2 批写的），一共用了 21 次（页面里 10 次，README 里 11 次）。计划作者在 `plan-6b-trained-reasoning` 的 `b5e9990`、`c2d3057`（cot-faithfulness 的审核修正）和 `cfde06a`（6b 的终审修正，改了 r1-style-rl、rl-reasoning-boundary、rl-scaling、latent-reasoning 的措辞和 cot-faithfulness 的 stats）上逐条确认过，每条都恰好出现一次；演练的基线是 `cfde06a`。页面里的 10 条都锚在 `related:` 一行，或「给 6c 的待办」点名的那一句，每条只有一行或一句。

6b 合并以后还可能有只改措辞的审核修正。开始前在本分支上跑一遍，每行都应该打印 `1`：

```bash
grep -cF 'related: [chain-of-thought, test-time-scaling, bon-beam-mcts]' src/content/topics/reasoning/self-consistency.mdx
grep -cF 'related: [chain-of-thought, self-consistency, bon-beam-mcts]' src/content/topics/reasoning/test-time-scaling.mdx
grep -cF -- '- **并行**：独立采很多条完整的回答，投票，或者用验证器挑一条。' src/content/topics/reasoning/test-time-scaling.mdx
grep -cF -- '- **顺序**：让一条推理写得更长，写完再回头检查、修改。' src/content/topics/reasoning/test-time-scaling.mdx
grep -cF 'related: [grpo-variants, rl-reasoning-boundary]' src/content/topics/reasoning/r1-style-rl.mdx
grep -cF '所以它不是 RL 特有的。' src/content/topics/reasoning/r1-style-rl.mdx
grep -cF 'Reasoning 模块之后讲过度思考时再展开。' src/content/topics/reasoning/r1-style-rl.mdx
grep -cF 'Reasoning 模块之后讲过度思考时再展开。' src/content/topics/reasoning/cot-faithfulness.mdx
grep -cF '论文取 $L_\text{max} = 20480$、$L_\text{cache} = 4096$。' src/content/topics/alignment-rl/grpo-variants.mdx
grep -cF 'related: [grpo-variants, rl-scaling]' src/content/topics/alignment-rl/loss-aggregation.mdx
grep -cF '  - `MlpBackpropStepper`（' README.md
grep -cF 'mlp-backprop 的计算图节点' README.md
grep -cF '、`coding/mlp_backprop.py`（NumPy' README.md
```

有一条打印 `0`（或大于 `1`）时，按下面对应的一条处理：意思不变、位置不变，只把原文换成文件里现在的写法；改了什么记进「6c 决定」。`related` 一行对不上时（审核修正加了别的知识点），在当时的列表末尾加上本计划要加的知识点，并确认不超过 8 个；后面的任务改同一行时，原文也换成这一行实际的样子。

1. **self-consistency 的 `related`**（Task 2，6a）：末尾加 `parallel-thinking`。
2. **test-time-scaling 的 `related`**（Task 2，6a；Task 6 再改一次）：Task 2 末尾加 `parallel-thinking`，Task 6 再加 `thinking-budget`。
3. **test-time-scaling「直觉」里并行的一条**（Task 2；6a 的待办只要求 `related`，这一句是本计划加的，和顺序的一条对称）：找「## 直觉」下面以 `- **并行**` 开头的一条，在这一条末尾加同一句。答案 `tts-what` 里编号的那一条不改。
4. **test-time-scaling「直觉」里顺序的一条**（Task 6，6a 的待办「顺序那一种花法可以加一句指向它」）：找以 `- **顺序**` 开头的一条，在末尾加同一句。
5. **r1-style-rl 的 `related`**（Task 4，6b；Task 8 再改一次）：Task 4 末尾加 `hybrid-thinking`，Task 8 再加 `overthinking`。
6. **r1-style-rl `r1-aha` 里 2611.26172 那一条**（Task 6，6b 的可选待办「训练时的长度上限 → thinking-budget」）：在讲 2611.26172（budget internalization）那一条的末尾加同一句。这一条被删掉了的话，在 `r1-aha` 的列表末尾加一条「- 给定预算时怎么控制思考长度，见「Thinking budget：预算控制与 budget forcing」那一页。」（`thinking-budget.spec.ts` 只查 `r1-aha` 里有这个标题）。
7. **r1-style-rl `r1-aha` 的占位句**（Task 8，6b 的待办「过度思考的占位句换成指向 overthinking」）：找「想得太多」那一条，把它的后半句换成「见「过度思考、提前退出与长度压缩」那一页。」。占位句已经被改写成别的说法时，同样换掉后半句；整条被删掉时，在 `r1-aha` 的列表末尾加一条「- 想得太多、答对以后还在想的问题，见「过度思考、提前退出与长度压缩」那一页。」。
8. **cot-faithfulness `faith-monitor` 的占位句**（Task 8，同上）：找 2503.11926 和 2507.11473 那一句，把句末的「Reasoning 模块之后……」换成「长度惩罚的做法见「过度思考、提前退出与长度压缩」那一页。」。这一句被拆开或改写时，加在提到长度惩罚的那一句后面。
9. **grpo-variants `grpo-dapo` 的第 4 条**（Task 6，第 2 批 5c 写的；前沿文件 D 节）：在讲超长回答（Overlong Filtering、Soft Overlong Punishment）的那一条末尾加同一句。
10. **loss-aggregation 的 `related`**（Task 8，第 2 批）：末尾加 `overthinking`。
11. **README 图组件清单**（Task 1、3、5、7）：四条新的组件说明都加在 `MlpBackpropStepper` 那一条前面（清单里最后一个图组件）。对不上时，加在清单最后一条图组件的前面。
12. **README 联动 key 清单**（Task 2、4、6、8）：都加在「mlp-backprop 的计算图节点」前面（清单里最后一个页面）。对不上时，加在清单最后一个页面的前面，句号不动。
13. **README「现有的解法」**（Task 2、6、8）：都加在 `、`coding/mlp_backprop.py`（NumPy` 前面（`reasoning/latent_reasoning.py` 那一条后面）。对不上时，加在最后一个 `reasoning/` 解法的后面。

另外 6 处原文是本计划前面的任务写的，照抄前面的任务就一定对得上：hybrid-thinking 的 `related`（Task 6、8）和 `hybrid-switch` 的一句（Task 6）、thinking-budget 的 `related`（Task 8）、test-time-scaling 被 Task 2 改过的 `related`（Task 6）、r1-style-rl 被 Task 4 改过的 `related`（Task 8）。

## 已知的取舍

- **对比题（Design decision 3）。** thinking-budget（Stepper）和 overthinking（Explorable）也各写了一道对比题，照 6a、6b 的做法，和前沿文件 D 节「只有 Compare 页写对比题」的说法不同。用户不同意时，把 `budget-compare`、`overthink-compare` 的 `type` 改成「概念」、题干去掉「对照本页「图示」一节，」，两个 spec 里 `.qi__fig` 和 `data-type="对比"` 的计数改成 0；题库变成概念 66、对比 36。
- **D36 和前沿文件 D 表的两处不同（Design decision 2）。** thinking-budget 的 Stepper 只讲 s1 的机制，B1（2612.02436）的复查放进 `budget-wait`；hybrid-thinking 的「外部路由」照 `ThinkSwitcher`（2505.14183），`DART`（2606.23181）只在 `hybrid-learn` 里提一句。`DART` 不进图。
- **2026 年 6 月以后的论文只读了摘要。** 它们的说法都只在答案里，带「摘要说」「作者认为」；不做 6c 以外的增补。
- **`related` 的取舍（Design decision 11）。** grpo-variants（6 个）、cot-faithfulness（3 个）只加句子、不加 `related`；rlvr、ppo-dpo-grpo 已经 8 个，本计划不碰。test-time-scaling 到 5 个，是 reasoning 模块里最多的。
- **hybrid-thinking 没有手撕。** D 表没有安排；联动只连图、读数和维度表。站点的手撕数只多 3 个知识点。
- **图里的数都是示意。** 玩具模型和滑块的初始值是假设的；公式按论文精确算出。BudgetStepper 的下限 13 落在第二个「Wait」之后，是因为「Wait」也算进思考长度，这一点在 `budget-compare` 的答案里说明了。
- **跨模块的 import。** `overthinking.py` 从 `grpo_variants` 导入 `overlong_penalty`（5c 的函数）；改 5c 的函数会让本页的测试一起失败，这是有意的。
- **可解释性与安全、推理部署（inference）等模块还不存在。** 本计划的新页面不指向它们（Design decision 13）。

## Self-review

- **覆盖：** 前沿文件 D 表第 5、8、9、10 行的知识点、order、图、手撕、题数都有对应的任务（Task 1–8）；D 节之后「6c」一条的反向链接和建议的 `related` 都在 Task 2、4、6、8 的「已有页面的指向和 `related`」一步里；6a、6b 的「给 6c 的待办」逐条在「依赖 6a、6b 的原文」里列出（rlvr 的那一条按 Design decision 11 不做）。
- **占位：** 计划里没有「TBD」「待补」；每个新文件都给了完整内容，每处修改都有原文和改成。
- **一致性：** 联动 key 在图（`src/lib/`、组件）、单元测试、解法的 `@hl`、MDX 的维度表和图注、E2E、README 里写法一致（`cut`、`join`、`path`；`who`、`skip`、`cost`；`wait`、`cap`；`kimi`、`l1`、`dapo`）。TS 和 Python 的解码循环、长度奖励是同一组公式，测试锁定的数字相同（8、5、15；0.5、0、−0.5；0.7；0、−0.5、−1）。
- **数字：** 每个任务的 Vitest、pytest、页面、E2E、题库数字和「预期的数字」一节一致，增量逐个任务对过（7 + 5 + 9 + 9 个单元测试，7 + 8 + 7 个 pytest，每页 14 个 E2E，4 + 5 + 5 + 5 道题）。
- **重放：** 计划的文字在 `cfde06a` 的副本上从 Task 1 重放到 Task 8，得到的 8 个提交和演练的提交逐字节相同（见「6c 决定」）。
