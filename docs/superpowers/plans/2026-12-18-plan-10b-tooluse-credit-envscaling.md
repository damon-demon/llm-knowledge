# Plan 10b：工具调用 RL、多轮 credit assignment 与环境规模化 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 6 批（D100：`rl-basics` → `rl-gym` → `pretraining`）的第五份计划，也是 `rl-gym`（「RL Gym / 环境」）三份计划（10a、10b、10c）的第二份。10b 写 order 5–7 的三页：工具调用 RL、多轮 credit assignment、环境规模化，共 16 题（前沿文件 D 节表格的第 5–7 行和表格之后「10b」的说明）。三页沿着同一条线：多轮 agent 怎样调工具、只有结果奖励时每一轮该拿多少功劳、训练用的环境从哪来。另外按前沿文件 D 节的「10b」一条，从 prm-orm、bon-beam-mcts、ppo-clip-gae 各加一句指向 multi-turn-credit 并互为 `related`；10a 的四页里 rl-env-interface、reward-shaping、verifiers 加指向本计划页面的句子，rl-env-interface、reward-shaping、verifiers、code-env-hacking 的 `related` 照前沿文件 D 节末尾的建议补上本计划的页面（被改的页面都是 `reviewed: false`）。

本计划不登记新的缩写。做完以后 rl-gym 模块有 7 个知识点、37 道题，首页「RL Gym / 环境」的卡片是「7 个知识点 · 37 题」，「手撕代码」是「74 个知识点 · 70 题」。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「10b 决定」一节（规划时已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-18-plan-10b-tooluse-credit-envscaling.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `tool-use-rl`（工具调用 RL：Search-R1、ReTool 与检索结果的掩码） | 5 | Compare（`ToolRlPanel` × 3，静态，示意）：Search-R1 和 ZeroSearch 答同一道题（《呐喊》的作者生于哪一年，标准答案 1881），前者的文档来自检索器、后者来自模拟搜索引擎的模型；ReTool 写代码数 1 到 100 里能被 3 或 5 整除的数（47）。每段标出谁写的、token 数、进 loss 还是掩掉（策略写的 21、60、18 个，工具返回的 23、3、29 个）；奖励按各自论文的规则（精确匹配 1；答对 +1；F1 0.667，精确匹配会给 0）。下面是维度表（工具、环境、冷启动、奖励、掩码、代表结果） | 可选，写了（纯 Python + NumPy）：`tool_use_rl.py`（`normalize_answer`、`exact_match`、`f1`、`parse_turn`、`FakeRetriever`、`rollout`、`loss_mask`、`masked_pg_loss`） | 5 |
| `multi-turn-credit`（多轮 credit assignment：轮级优势、锚状态与树形 rollout） | 6 | Explorable（`CreditExplorer`，`client:visible`，示意）：三轮的搜索任务（好查询找到一篇有用的文档，三轮以后有两篇或更多才答对），8 种走法各一条的组，每格是这条轨迹在这一轮拿到的优势；四种做法（轨迹级、GiGPO 的锚状态、轮级 GAE、分叉比较）和 λ、critic 的误差 $w$、兄弟分支数 $m$ 三个滑块；读数是符号对的格子数（20 格里）、真实优势是 0 的 4 格里拿到非 0 的个数、在所有可能的组上精确平均的均方误差（轨迹级 5/32、锚状态 5119/49152、分叉 $5/48 + 3/(16m)$）和代价 | 必做，NumPy：`multi_turn_credit.py`（`trajectory_adv`、`step_returns`、`gigpo_step_adv`、`gigpo_adv`、`turn_gae`、`expand_to_tokens`、`branch_adv`，测试里和 `ppo_clip_gae.gae` 对照） | 6 |
| `env-scaling`（环境规模化：真实仓库、合成环境与自动出题） | 7 | Compare（`EnvScalePanel` × 4，静态，示意）：真实仓库、合成 bug、程序生成、自我出题各一个面板（代码驱动的合成世界只在维度表里）；程序生成的面板是种子 16 在难度 1、4、8 上的三道题，玩具解题者答 10 次对 8、7、2 次，只留下对 3 到 7 次的那道；自我出题的面板是 Absolute Zero 的规则下答对 8、3、0 次时出题者的奖励 0、0.625、0。下面是维度表（来源、verifier、规模、真实度、成本、风险） | 可选，写了（纯 Python）：`env_scaling.py`（`make_task`、`verify`、`keep`、`dedup`、`learnability`；区域外是伪随机数、参考解、玩具解题者和 `build`） | 5 |

**Architecture:**
- **Task 1、3、5 是三张图，各排在用它的知识点之前。**
  - 数据和规则放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `ToolRlPanel({ kind })`、`EnvScalePanel({ kind })` 是纯 HTML 的面板，没有交互，页面里放进 `Compare` 的 `ComparePanel`，不带 `client:` 指令，静态渲染（和 10a 的 `VerifierPanel` 一样）。Compare 页本来不用单独的图任务，但面板要新写组件（token 数、奖励、生成的题和答对次数由 `src/lib/` 算出来，单元测试钉住），所以 tool-use-rl、env-scaling 也各拆成图和页两个任务。
  - `CreditExplorer` 是 Explorable（`client:visible`），画图的是命名导出的 `CreditPlot({ kind, lam, w, m })`，单元测试直接渲染它，不经过滑块。
- **三张图的数都是精确算的。** tool-use-rl 是写死的文本加一条固定的 token 规则（一个标签 1 个，连续的英文字母、数字或下划线 1 个，其余每个非空白字符 1 个）和精确匹配、F1；multi-turn-credit 的均方误差用分数精确枚举：轨迹级和锚状态对自己是 8 种走法里的哪一种、组里另外 7 条在 8 种走法上的所有组成（3,432 种）平均，分叉对 $m$ 条兄弟分支的所有可能平均，分叉比较的兄弟分支来自一条固定种子的伪随机数；env-scaling 的生成器和玩具解题者用同一个线性同余伪随机数（$x \leftarrow (75x + 74) \bmod 65537$，种子先乘 40503 打散），筛题和奖励是闭式。TS 和 Python 两边用同一套数据和规则，测试锁同样的读数。三个解法的测试都不计时；env-scaling 的「随机」全来自固定种子的伪随机数。
- **Task 2、4、6 各写一个知识点：** 解法和 pytest（`solutions/rl-gym/`）、内容（MDX，`src/content/topics/rl-gym/`）、E2E，以及已有页面的指向和 `related`。代码里带 `@hl` 的行和图联动。`test_multi_turn_credit.py` 从 `solutions/alignment-rl/ppo_clip_gae.py` 导入 `gae` 做对照（`pytest.ini` 的 `pythonpath` 里已经有 `solutions/alignment-rl`，不用改 `pytest.ini`；`gae` 用 torch，所以这个测试文件 import torch），README 里讲 `pythonpath` 的那一句跟着补上。
- **页数：** 92 → 93 → 94 → 95（每个知识点 1 页；模块页 `rl-gym/` 在 10a 就有了）。模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算。要跟着改的已有 spec：`code-env-hacking.spec.ts`（Task 2 的模块页那条只看前四个知识点，Task 6 的 `related` 列表）、`reward-shaping.spec.ts`（Task 4 的 `related` 列表）、`verifiers.spec.ts`（Task 6 的 `related` 个数）。
- **已有页面只加指向、改 `related`：** 一共 34 处「原文 / 改成」。
  - 29 处的原文在 10b 开始以前就在仓库里（`a043a05`），锚在 23 个位置上：README 图组件清单的一个固定位置用 3 次（Task 1、3、5），README 的联动 key 和现有的解法各用 3 次（Task 2、4、6，每次都插在同一个位置前面），README 讲 `pythonpath` 的一句 1 次；10a 的四页上的一句或 `related` 11 次、10a 的 spec 3 次；第 2、3 批的 prm-orm、bon-beam-mcts、ppo-clip-gae 上的一句和 `related` 6 次。其中 15 个位置是 10a 写的（10a 以前没有），执行前要复核。
  - 另外 5 处的原文是本计划写的（tool-use-rl 的两句和两次 `related`、rl-env-interface 在 Task 2 改过的 `related`）。
  - 前一类在末尾「依赖已有页面的原文」一节逐条列出，每条都给了检查命令和对不上时怎么办。`src/styles/viz.css` 另有 3 处「末尾追加」（Task 1、3、5），不用原文。
- **`related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改；反向链接排在新页面写好以后。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy、PyTorch CPU（都是已有的依赖）。`tool_use_rl.py` 用标准库（`re`、`string`、`collections`）和 NumPy，`multi_turn_credit.py` 用标准库（`itertools`、`math`、`fractions`）和 NumPy，`env_scaling.py` 只用 `re`；只有 `test_multi_turn_credit.py` 为了和 `ppo_clip_gae.gae` 对照 import torch。规划时本机的 Python 是 3.14.6（numpy 2.4.6、pytest 9.0.3、torch 2.12.0），CI 版本的 venv `/private/tmp/p8d-t215` 是 Python 3.14.6、numpy 2.5.5、pytest 9.2.0、torch 2.15.0（CI 本身是 Python 3.13），两边都跑过，结果一样。测试不依赖哪个版本的库才有的行为：精确的数用 `fractions.Fraction` 比，浮点的比较写 `atol` 时同时写 `rtol=0`。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 rl-gym 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable）、§7.3 对比规则（Compare，最多 4 个面板并排）、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch6-rl-gym-frontier.md`。相关的条目：
  - 文件开头（窗口和方法）；A 节：A5 tool-use-rl、A6 multi-turn-credit、A7 env-scaling，以及它们引用的 B、C 条目（2026 年 6 月以后的只进追问）。
  - D 节：表格的第 5–7 行和表格之后的全部说明（10b 的反向链接和指针句、建议的 `related`、题目 id 前缀、解法文件名、「env-scaling 的规模一栏不用 SETA 的 4,500」）。
  - E 节（控制方按每条「建议」执行）：E4（已有页面只加一句）、E7（缩写）、E10（已审页面）、E11（没解决的事实）、E12（对比题）、E13（示意数据），以及「SWE-Gym 的 19 个点来自微调」那一条。
- 第 1 批约定和 5a–10a 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5c 审核后确认的事实」里的公式宽度规则、「6a」到「9c 审核后确认的事实」、「10a 决定」，以及控制方追加的「10a 审核后确认的事实（10b 起照用）」）。
- 上一份计划：`docs/superpowers/plans/2026-12-18-plan-10a-env-verifier-shaping-hacking.md`，格式、检查顺序和 Compare 页的写法都和本计划一样（Compare 面板见 10a 的 `VerifierPanel`，Explorable 见 10a 的 `ShapingExplorer`）。
- 内容范例：`src/content/topics/rl-gym/rl-env-interface.mdx`（本模块的记号、loss mask）、`src/content/topics/rl-gym/verifiers.mdx`（Compare 页、维度表）、`src/content/topics/rl-gym/reward-shaping.mdx`（Explorable 页）、`src/content/topics/alignment-rl/ppo-clip-gae.mdx`（GAE 和 `solutions/alignment-rl/ppo_clip_gae.py`）、`src/content/topics/rl-basics/baseline-advantage.mdx`、`src/components/compare/Compare.astro`、`ComparePanel.astro`、`src/components/viz/Explorable.tsx`。

**前置条件和分支：** 10a 已经合进 `main`（`a043a05`，含 10a 的终审修改）。控制方从 `main` 建 `plan-10b-tooluse-credit-envscaling` 分支，把本计划作为一个只加这一个文件的文档提交放上去；执行也在这个分支上。规划时在 10a 分支的 `bf5c8ee` 上开始演练，10a 合进 `main` 以后把已经写好的提交搬到 `a043a05` 上（README 的图组件条目按原文重新做了一遍），从 Task 1 到 Task 6 都在 `a043a05` 的一份副本上演练、跑了完整检查和测量；重放用的 base 也是 `a043a05`（重放时同样先放了一个只加计划文件的提交）。`a043a05` 上的 Vitest、pytest、E2E 的个数和题数和 `bf5c8ee` 一样，末尾的 23 条原文在 `a043a05` 上都恰好出现一次。开始前确认：

```bash
git switch plan-10b-tooluse-credit-envscaling
test -f docs/superpowers/plans/2026-12-18-plan-10b-tooluse-credit-envscaling.md && test -f src/content/topics/rl-gym/rl-env-interface.mdx && test -f src/content/topics/rl-gym/verifiers.mdx && test -f src/content/topics/rl-gym/reward-shaping.mdx && test -f src/content/topics/rl-gym/code-env-hacking.mdx && test -f src/content/topics/alignment-rl/ppo-clip-gae.mdx && test ! -e src/content/topics/rl-gym/tool-use-rl.mdx && test ! -e src/content/topics/rl-gym/multi-turn-credit.mdx && test ! -e src/content/topics/rl-gym/env-scaling.mdx && test ! -e src/lib/tool-use-rl.ts && test ! -e src/lib/multi-turn-credit.ts && test ! -e src/lib/env-scaling.ts && test ! -e solutions/rl-gym/tool_use_rl.py && test ! -e solutions/rl-gym/multi_turn_credit.py && test ! -e solutions/rl-gym/env_scaling.py && command grep -q "^def gae(rewards, values, mask, gamma=1.0, lam=0.95):" solutions/alignment-rl/ppo_clip_gae.py && command grep -qxF "pythonpath = solutions/alignment-rl solutions/transformer solutions/rl-basics" pytest.ini && echo "ready for plan 10b"
```

Expected：打印 `ready for plan 10b`。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：三页各一道（E12），题干都以「对照本页「图示」一节，」开头。** `toolrl-compare`、`envscale-compare` 是 Compare 页的，对着三个（四个）面板和维度表问。`turncredit-compare` 是 Explorable 页的，照 10a 的做法写成文字对比题：图里四种做法都能切换，答案对着读数说四种做法各假设什么、代价是什么。**要用户在批次审核时确认这一道**：不同意的话改成「概念」题（id、题数不变），`multi-turn-credit.spec.ts` 里「↑ 回看图示对比」（`.qi__fig`）和 `data-type="对比"` 的计数改成 0，题库变成概念 133、对比 78。
2. **任务顺序、order 和前缀。** `ToolRlPanel`（Task 1）→ tool-use-rl（2）→ `CreditExplorer`（3）→ multi-turn-credit（4）→ `EnvScalePanel`（5）→ env-scaling（6）。tool-use-rl 在 multi-turn-credit 之前（前沿文件 E 节：后者用前者的搜索任务作例子），env-scaling 最后（它的追问和检查用到前两页和 10a 的 verifiers、code-env-hacking）。order 照前沿文件 D 表：5、6、7。题目 id 前缀 `toolrl-`、`turncredit-`、`envscale-`；CSS 前缀 `trp__`、`mtc__`、`esp__`。
3. **三个例子（Task 1、3、5）。**
   - **三条 rollout。** 标签照各自论文的模板（Search-R1、ZeroSearch 是 `<search>`、`<information>`、`<answer>`，ReTool 是 `<code>`、`<interpreter>`，答案写在 `\boxed{}` 里）。ZeroSearch 的回答是「1881 年」，规范化以后和「1881」的 F1 是 0.667、精确匹配是 0（它的论文因为精确匹配让回答变得很长才改用 F1，示意）。token 数按本页的规则数，不是哪个真实分词器的数。
   - **三轮的搜索任务。** 状态 $e_t = (t, h)$，策略每轮各以 $1/2$ 选好、差；$\gamma = 1$。图里的一组是 8 种走法各一条（固定、平衡的组，不抽样）；读数的均方误差不只看这一组，在所有可能的组上精确平均（$G = 8$，另外 7 条独立地各以 1/8 取一种走法）。GiGPO 的锚状态按 $(t, h)$ 精确相同分组（论文的式 4 允许跨轮次，玩具里 $t$ 是状态的一部分）、$\omega = 1$；轮级 GAE 的 critic 是 $\hat V = (1 - w)V^\pi + w \cdot \tfrac12$；分叉比较减去 $m$ 个从同一状态出发的兄弟分支的平均回报，误差是 $5/48 + 3/(16m)$（$m = 1, 2, 3, 4$ 时 7/24、19/96、1/6、29/192）。GAE 的误差在 $(\lambda, w)$ 的几个点上是 $(0, 0)$ 时 0、$(0, 1)$ 时 1/12、$(1, 0)$ 时 5/48、$(1, 1)$ 时 1/6。
   - **生成器和玩具解题者。** 题从 1 到 9 的一个整数开始依次做 $d$ 步运算（加或减 1 到 9，或乘 2、3），难度就是 $d$；解题者每一步有 15% 的概率多算 1，三种运算都是增函数，错误不会抵消，答对的概率 $p_d = 0.85^d$。筛题时答 10 次（伪随机数从 10000 + 种子开始，和生成器的分开），参考解要过 `verify`、答对 3 到 7 次（两端都算）的留下，再按题面和评测集去重。种子 16 在难度 1、4、8 上的三道题对 8、7、2 次；`build(range(1, 201), 4)` 留下 176 道；难度 3 时种子 4 和 657 生成同一道题。自我出题照 Absolute Zero 的式 4：答对 $k$ 次（$n = 8$）时 $k = 0$ 给 0，否则给 $1 - k/n$。
4. **图和测试里的数是规划时按公式和代码算的。** 三张图的全部读数、env-scaling「推导」里的 $p_d$、$P_0$、$P_\text{keep}$（0.85、0.522、0.272；0.272、0.008、0.079；0.18、0.887、0.54）、multi-turn-credit 的精确均方误差和 `turncredit-gae` 的数都是用本计划的代码算的，任务里写明，不当成论文的数。读数只钉不会碰到舍入并列的位数。
5. **示意（E13）。** 三张图的图注都有「示意」二字，写明例子是编的、数是精确算的；env-scaling 的「推导」开头写明「本节的数是按本页的玩具任务推的」。
6. **记号（沿用 rl-env-interface 定下的）。** multi-turn-credit 的「推导」第一段写明沿用「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页的记号：第 $t$ 轮（$t = 0, \dots, T-1$）的回答 $a_t$、reward $r_t$、上下文 $s_t$、环境的真实状态 $e_t$；组里 $G$ 条轨迹，第 $i$ 条的回报 $R_i$、步级回报 $R_{i,t}$；真实的 $V^\pi$、$A^\pi$，critic 的估计 $\hat V$。tool-use-rl 按 token 写（$x_k$、loss mask $m_k$、优势 $\hat A_k$、策略写的 token 数 $M$），都在「推导」第一段定义。env-scaling 用 $d$（难度）、$p$、$p_d$、$G$、$P_0$、$n$、$k$、$P_\text{keep}$，每个都在本页第一次出现时定义。
7. **写作口径（前沿文件 A5–A7、E 节，「10a 审核后确认的事实」）。**
   - 训练方式照论文：`SWE-Gym`、`SWE-smith`、`R2E-Gym` 训的是微调（拒绝采样的微调或 SFT），不是 RL，页面写「训练出的 agent」并点明是微调；Endless Terminals 是 PPO、`SWE-rebench` 说自己适合 RL，AWM 是 GRPO。
   - Search-R1 的「平均高 24%」照 PDF v5 的摘要和 §4.4（arXiv 摘要页是 41%），页面写明两个版本的说法；默认算法是 PPO，动作预算 4（附录 B）。ZeroSearch 的默认算法是 REINFORCE，真实搜索引擎是 SerpAPI 调的 Google。
   - GiGPO：$A = A^E + \omega A^S$，$\omega = 1$（§5.1），状态完全相同才分进一组（任意轮次）；只出现一次的状态的组里只有自己，按式 7 步级优势是 0（GiGPO v3 §6 说，状态不跨轨迹重复时 $A^S = 0$、退化成 GRPO；事实核对 B 的 B11 照这个改页面）。
   - 只来自摘要的说法写「摘要说」；arXiv 摘要页和 PDF 的摘要不一样时写明读的是哪一个、带 vN（Search-R1 v5、R2E-Gym v1 的 8.1K 和摘要页的 8.7K、ArCHer 摘要页和 PDF 第一页）。
   - 结论还是推测照论文自己的说法；up to 写「最多」；数要写明模型、基线、基准（`TerminalBench 2.0` 和 `Terminal-Bench 2.1` 照各自摘要的写法，版本不同）。
8. **论文的数都核对过。** 见「核对过的数字」。前沿文件标 [记忆] 的条目（SWE-Gym 的 19 个点来自微调等）都读了原文。
9. **缩写（E7）。**
   - 不登记新词。`RL`、`SFT`、`LLM`、`PPO`、`GRPO`、`GAE`、`PRM`、`RLVR`、`KL`、`REINFORCE` 等已经登记，不动。
   - 正文里不写：`SWE`、`API`、`MCP`、`PR`、`QA`、`EM`、`BLEU`、`AZR`、`SPIRAL`、`RAE`、`SETA`、`TD`（未登记时），写成「软件工程任务」「接口」「问答」「精确匹配」等，或者放进反引号。每个页面任务的完整检查里有一条命令核对正文的全大写词，图的任务也查代码注释。
   - 只在反引号里写：基准名（`SWE-bench Verified`、`TerminalBench 2.0`、`Terminal-Bench 2.0`、`ALFWorld`、`WebShop`、`MCP-Universe`、`BFCLv3`、`AIME 2024`、`NQ`、`HotpotQA` 等）、带大写缩写的方法名和数据集名（`SWE-Gym`、`SWE-smith`、`R2E-Gym`、`SWE-rebench`、`SWEET-RL`、`SPIRAL`、`RAE`、`SETA`、`HCAPO`、`RAGEN`、`BPO`、`SAO`、`VETTA`、`GCA`、`ToolVerse`、`Skill-SP`、`AutoEnvScaling`、`BLEU`），以及模型名（`Qwen2.5-7B`、`Qwen3-8B`、`SWE-agent-LM-32B`、`GPT-4o` 等）。
   - 方法名直接写：Search-R1、ReTool、ZeroSearch、GiGPO、ArCHer、TreeRL、Tree-GRPO、Reasoning Gym、Endless Terminals、Agent World Model（AWM 只写全称）、Absolute Zero、R-Zero、Kimi K2。
   - 标题、`summary`、`stats` 的 `label` 和 `value` 是纯文字（D49）：没有 `$` 公式和反引号，也不能有没登记的全大写词。
10. **指向和 `related`（10b 做完以后）。** tool-use-rl `[rl-env-interface, multi-turn-credit, env-scaling]`；multi-turn-credit `[rl-env-interface, tool-use-rl, reward-shaping, prm-orm, bon-beam-mcts, ppo-clip-gae]`；env-scaling `[verifiers, code-env-hacking, tool-use-rl]`（前沿文件建议的 difficulty-curriculum 是 10c 的页面，正文只写纯文字）。已有页面：rl-env-interface `[mdp-bellman, code-env-hacking, tool-use-rl, multi-turn-credit]`；verifiers `[reward-shaping, code-env-hacking, env-scaling]`；reward-shaping `[verifiers, prm-orm, overthinking, r1-style-rl, multi-turn-credit]`；code-env-hacking `[rl-env-interface, verifiers, reward-hacking, cot-faithfulness, env-scaling]`；prm-orm `[reward-models, rlvr, bon-beam-mcts, reward-shaping, multi-turn-credit]`；bon-beam-mcts `[test-time-scaling, self-consistency, prm-orm, exploration-bandits, multi-turn-credit]`；ppo-clip-gae `[ppo-dpo-grpo, rlvr, kl-estimators, entropy-collapse, actor-critic, multi-turn-credit]`。都不超过 8 个、都双向。三页正文都引了 rl-basics 的页面（tool-use-rl 引「策略梯度定理与 REINFORCE」，multi-turn-credit 引「baseline、优势与方差缩减」「Actor-critic：critic、TD 误差与 n 步回报」，env-scaling 引「baseline、优势与方差缩减」）和 10a 的页面。multi-turn-credit 的正文引了 actor-critic 一次，`related` 不加（前沿文件 A6 的链接列表里有，D 节末尾建议的 `related` 里没有）。
11. **2026 年 6 月以后的论文（arXiv 编号 2606 起）严格只放进面试追问（D36、E11）。** 它们不出现在 keyPoints、stats、summary、正文的 `Callout`、「直觉」「推导」、图注和图里的文字里（D39）；只在题目答案里以「**追问…**」开头的段落里出现，写成「2026 年的 xxxx（N 位作者，只看了摘要）」，方法写「摘要说，它……」，限定词照搬摘要。本计划用到的：tool-use-rl 的 2610.23148（`GCA`，10 位作者）、2607.15660（`ToolVerse`，8 位作者）；multi-turn-credit 的 2610.08402（`VETTA`，7 位作者）、2607.14171（`BPO`，4 位作者）、2607.07508（`SAO`，4 位作者）；env-scaling 的 2607.10891（`SETA`，22 位作者）、2610.14163（`AutoEnvScaling`，11 位作者）、2607.22529（`Skill-SP`，13 位作者）、2610.23946（7 位作者）。
12. **解法的语言和手撕。** multi-turn-credit 的手撕是必做（NumPy），另外两页前沿文件写的是可选，本计划都写了：图里的数是这两个解法的孪生实现，测试锁同样的读数，手撕题只有 multi-turn-credit 的 `turncredit-code` 一道（tool-use-rl、env-scaling 有解法、没有手撕题，首页「手撕代码」的知识点数加 3、题数加 1）。`multi_turn_credit.py` 的轮级 GAE 在测试里和 `ppo_clip_gae.gae` 逐个对照；`env_scaling.py` 的 `make_task` 在难度不是大于等于 1 的整数时抛错（TS 一边同样），两边都有测试。
13. **已有页面的最小改动（E4、E10）。** 被改的页面都不改 `reviewed`、`updated`；没有 `reviewed: true` 的页面被改。逐条见「10b 决定」和各任务的「原文 / 改成」：
    - Task 2：rl-env-interface（「直觉」一节最后一句拆成两句、`related`）、`code-env-hacking.spec.ts`（模块页那条只看前四个知识点）。
    - Task 4：rl-env-interface（第二句换成标题、`related`）、tool-use-rl（`toolrl-search-r1` 的追问加一句、`related`）、reward-shaping（列本页不展开什么的那一条拆成两句、`related`）、`reward-shaping.spec.ts`、prm-orm（「PRM 在 RL 里还能怎么用」加一条、`related`）、bon-beam-mcts（MCTS 的「估值」一步加一句、`related`）、ppo-clip-gae（`ppo-gae-compare` 的答案加一句、`related`）。
    - Task 6：verifiers（`verifier-sandbox` 的追问加一句、`related`）、`verifiers.spec.ts`、code-env-hacking（`related`）、`code-env-hacking.spec.ts`、tool-use-rl（`toolrl-sim-env` 的追问加一句、`related`）、rl-env-interface（「状态转移靠不靠得住」那一条加一句，不加 `related`）。
    - README（图组件 3 条、联动 key 3 段、现有的解法 3 个文件、`pythonpath` 那一句）。
14. **面板和图里文字的宽度（D43、D48）。** 两种 Compare 面板是 HTML，文字自动换行；`tool-use-rl.spec.ts`、`env-scaling.spec.ts` 的「放得下」那条测试在 1280 和 390 两个项目里查每一行的子元素不伸出这一行的右边（`getBoundingClientRect`，程序生成的题面是等宽字，也在里面），每个面板的说明都是一行（Range 的 `getClientRects()`）。`CreditExplorer` 的 SVG 文字由 `multi-turn-credit.spec.ts` 用 `getBBox` 在四种做法、λ 和 $w$ 的两端、$m$ 的两端查过：不出画板，格子里的状态和优势不出自己的格子，走法和回报不压到格子上。读数里的数 `white-space: nowrap`，不在数中间折行。格子都有填充色（是 0 的格子是表面色，正的主色、负的警示色），接得到指针；格子里的字和列头 `pointer-events: none`。
15. **只读了摘要的论文。** 2026 年 6 月以后的 9 篇都只用了 arXiv 摘要。2026 年 6 月以前的 2504.20073（RAGEN）、2505.24760（Reasoning Gym）、2603.08754（HCAPO）也只用了摘要；其余读了原文的相关小节（见「核对过的数字」）。措辞照摘要，限定词照搬。

### 联动 key

| 页面 | key | 图里 | 代码里（`@hl` 行） |
|---|---|---|---|
| tool-use-rl | `call` | 三个面板里带工具调用的段，维度表「工具」一列 | `parse_turn` 里判断无效动作的一行 |
| | `env` | 工具返回那一行的「谁写的」，「环境」一列 | `rollout` 里调检索器的一行 |
| | `mask` | 工具返回那一行的「掩掉」，「掩码」一列 | `loss_mask` 的 return |
| | `reward` | 每个面板的奖励行，「奖励」一列 | `rollout` 里算精确匹配的一行 |
| multi-turn-credit | `traj` | 做法是轨迹级时的 24 个格子和前三行读数 | `trajectory_adv` 的 return |
| | `gigpo` | 做法是锚状态时的格子和读数 | `gigpo_step_adv` 里减去组内平均的一行 |
| | `gae` | 做法是轮级 GAE 时的格子和读数 | `turn_gae` 里递推的一行 |
| | `branch` | 做法是分叉比较时的格子和读数 | `branch_adv` 的 return |
| env-scaling | `src` | 四个面板的「任务」行，维度表「来源」一列 | `make_task` 里生成每一步运算的一行 |
| | `verify` | 四个面板的「判分」行，「verifier」一列 | `verify` 里比答案的一行 |
| | `keep` | 前三个面板里留下和扔掉的行 | `keep` 的 return |
| | `learn` | 自我出题面板的三行 | `learnability` 的 return |

### 核对过的数字

规划时读了原文（arXiv 的摘要页和 PDF 是 2026-12-18 能取到的版本，版本号写在每条后面）；标「摘要」的只读了 arXiv 摘要页。**事实核对时请重新读一遍这些小节**，尤其是「最需要核对的事实」（「10b 决定」里列出）。

**tool-use-rl**
- 2503.09516（Search-R1，v5，COLM 2025）：§3.1 检索结果的 loss mask（KL 项也掩掉）；§3.2 和表 1 的标签；§3.4 奖励只有结果的精确匹配，没有格式奖励；§4.3 2018 年的维基百科快照、`E5` 检索器、取前 3 段，默认 PPO，`Qwen2.5-3B`、`Qwen2.5-7B` 的 Base 和 Instruct 直接 RL；§4.4「24% and 20% average relative improvement」（PDF v5 的摘要也是 24%，arXiv 摘要页是 41%）；§5.1 GRPO 收敛快、PPO 稳、最终差不多；附录 B 的动作预算 $B = 4$。
- 2504.11536（ReTool，v2）：§2.1 冷启动 SFT 加 RL；§2.3.1 式 2 的奖励（等价 +1，否则 −1，不奖励代码能不能跑）、`<code>` 和 `<interpreter>` 标签；§2.3.2 PPO、解释器输出的掩码、异步的沙箱池；§1 `Qwen2.5-32B-Instruct` 400 步 `AIME 2024` 67.0%（纯文本 RL 1080 步 40.0%）；表 1 `DeepSeek-R1-Distill-Qwen-32B` 72.5%；§3.3 自我纠正代码是涌现的。
- 2505.04588（ZeroSearch，v3）：§3.3 提示里改几个词控制有用或带噪声的文档；§3.4 式 1 的课程；§3.5 精确匹配导致回答过长，改用 F1，没有格式奖励；§3.6 文档 token 的 loss mask；§4.3 默认 REINFORCE，真实搜索引擎是 SerpAPI 调的 Google；摘要：7B 的模拟器和真搜索相当，14B 超过它。
- 2510.24126（v1，NeurIPS 2025 的研讨会）：§3.1 作者自建的新加坡判决书检索基准；表 1 RL 后的 `Qwen3-14B` 85%，Gemini 2.5 Pro 78%、o3 81%（摘要的「78%」不是最好的前沿模型）；§4.3 只许 2 轮训练时几乎学不到东西。
- 2507.20534（Kimi K2，v2）：摘要（真实和合成环境里的联合 RL 阶段）；§1、§3.2 可验证奖励加自我批评的 rubric 奖励（摘要没有写这一条）；§3.1.1 合成工具调用数据的三个阶段。
- 2026 年 6 月以后（摘要）：2610.23148、2607.15660。
- 自己算的：三个面板的 token 数和奖励、手撕测试里检索 token 上的数值梯度是 0。

**multi-turn-credit**
- 2505.10978（GiGPO，v3，NeurIPS 2025）：§4.1 式 3（轨迹级，$F_\text{norm}$ 是标准差或 1）；§4.2 式 4（跨轨迹、跨轮次、状态完全相同才分组，用哈希表）；式 5 步级回报（实验里 $\gamma = 0.95$，附录 E.1）；式 7、§4.3 式 8 的 $A = A^E + \omega A^S$，§5.1 $\omega = 1$；§5.5 只有自己的组不到 35%；摘要的结果（`ALFWorld` > 12%、`WebShop` > 9%，搜索问答 3B 42.1%、7B 47.2%，显存和 rollout 一样）。
- 2402.19446（ArCHer，v1）：摘要页和 PDF 第一页的摘要写法不同（摘要页「existing methods」，PDF「existing on-policy methods」），约 100 倍的样本效率；§1 高层 off-policy TD 训练轮级价值、低层策略梯度。
- 2503.15478（SWEET-RL，v1）：摘要（`ColBench`，critic 看到训练时才有的信息，相对其他多轮 RL 高 6%）；§1、§4.1 训练时的信息是参考答案；§4.2 Bradley-Terry 目标；§4.3 策略一步用 DPO。
- 2506.11902（TreeRL，v1，ACL 2025）：摘要（从不确定性高的中间步分叉）；§3.1 EPTree；§3.2.1 全局和局部优势。
- 2509.21240（Tree-GRPO，v3，ICLR 2026）：摘要（一个节点是一整步交互，共享前缀、树内和树间两级的组优势）；§1 同样预算下样本数约 1.5 倍、`Qwen2.5-3B` 用四分之一的 rollout 预算超过链式。
- 摘要：2504.20073（RAGEN，v2，Echo Trap）、2603.08754（HCAPO，v1：`Qwen2.5-7B-Instruct` 上 `WebShop` 高 7.7%、`ALFWorld` 高 13.8%）。
- 2026 年 6 月以后（摘要）：2610.08402、2607.14171、2607.07508。
- 自己算的：图的全部读数、精确均方误差、分叉的 $5/48 + 3/(16m)$、`turncredit-gae` 的数。

**env-scaling**
- 2412.21139（SWE-Gym，v2，ICML 2025）：arXiv 摘要页和 PDF v2 的摘要措辞略有不同；2,438 个实例、11 个仓库（§1、§3）；拒绝采样的微调，不是 RL；verifier 用来做 best-of-n，`SWE-bench Verified` 32.0%、Lite 26.0%。
- 2504.21798（SWE-smith，v2）：摘要（已有的数据集最多几千个实例、11 个或更少的仓库，环境占几 TB；128 个仓库 5 万个实例；`SWE-agent-LM-32B` 40.2%）；§3 拒绝采样的微调，局限一节说没有试 RL。
- 2504.07164（R2E-Gym，v1）：PDF v1 的摘要是 8.1K 多个任务，arXiv 摘要页是 8.7K（页面两个都写）；SWE-Gen 从 commit 生成测试、反推问题描述；单用执行或不执行的 verifier 在 42% 到 43% 附近，合起来 51%；§3 训练是 SFT。
- 2505.20411（SWE-rebench，v2，NeurIPS 2025）：摘要（自动流水线、21,000 多个任务、适合 RL、去污染的评测）；§2 21,336 个任务、3,468 个仓库。
- 2505.24760（Reasoning Gym，v2，摘要）：100 多个生成器和 verifier，难度可调、几乎无限。
- 2601.16443（Endless Terminals，v3）：摘要（四个阶段、3255 个任务、PPO 加二值的回合奖励，开发集和 `TerminalBench 2.0` 的数）；§2 开发集是同一条流水线生成的；§4 奖励只看最后的测试。
- 2602.10090（AWM，v3，ICML 2026）：摘要（1,000 个代码驱动、数据库支撑的环境，状态转移比 LLM 模拟的可靠、一致）；附录平均约 2,000 行代码、35 个工具；§5 GRPO，三个分布外的基准是 τ²-bench、`BFCLv3`、`MCP-Universe`。
- 2505.03335（Absolute Zero，v3）：§3.1 式 4 的 learnability（全对或全错给 0，否则 $1 - \bar r$），表 3 估正确率用 8 个样本；§3.3.3 三项检查（能跑、安全、确定性，$j = 2$）。
- 2508.05004（R-Zero，v4，ICLR 2026）：§2.2 $1 - 2|\hat p - 1/2|$ 的不确定性奖励和 `BLEU` 聚类的重复惩罚、多数答案当伪标签；§2.3 和 §3 对 10 次里 3 到 7 次的留下（$\delta = 0.25$）。
- 2506.24119（SPIRAL，v3，ICLR 2026）：摘要（零和多轮游戏的自我对弈、`RAE`、最多 10%）；§3 式 2 按游戏和角色各估一个 baseline，不用它时 200 步以后模型不再推理。
- 2026 年 6 月以后（摘要）：2607.10891、2610.14163、2607.22529、2610.23946。
- 自己算的：面板的题和答对次数、`build` 留下的个数、「推导」里的 $p_d$、$P_0$、$P_\text{keep}$。

### 维度表和公式的余量

规划时在演练树（`a043a05` 加 Task 1–6 的提交）上用 `npx astro preview --port 4397 --host 127.0.0.1` 量过（执行时换成 4399）；表格余量是 1280 宽时表格容器宽减去表格按 `max-content` 排开的宽度，公式余量是每个 `.katex-display` 的 `clientWidth` 减去 `.katex-html > .katex-base` 的总宽，答案全部展开；代码块是每个 `pre` 和 AnnotatedCode 的 `.ac__code` 的 `scrollWidth − clientWidth`：

| 页面 | 表格余量（1280） | display 公式 | 最小余量（1280） | 390 页面横向溢出 | 390 会滚动的公式 | 1280 会滚动的代码块 |
|---|---|---|---|---|---|---|
| tool-use-rl | 85px（760 − 675） | 3 | 439px | 0 | 无（最小余量约 29px） | 无 |
| multi-turn-credit | 没有表格 | 6 | 504px | 0 | 无（最小余量约 94px） | 无 |
| env-scaling | 100px（760 − 660） | 3 | 506px | 0 | 无（最小余量约 96px） | 无 |

亮暗两种主题一样。三页都没有 `\qquad`，都没有截断的公式。390 上三页的 AnnotatedCode 在自己的框里横向滚动（265px、176px、236px），页面没有横向溢出。维度表的格子不换行（Compare 的表格是 `white-space: nowrap`），所以格子里的字都写短；env-scaling 的表格第一次量是 −163px，按格子改短以后是 100px。

被改的已有页面（只加了一句、半句或 `related`，量出来和改之前一样）：rl-env-interface 3 个公式最小余量 417px（390 上 loss 公式只剩约 7px，10a 就是这样）；verifiers 表格余量 104px（760 − 656），4 个最小 526px；reward-shaping 4 个最小 442px；code-env-hacking 3 个最小 478px；prm-orm 表格余量 127px，3 个最小 322px；bon-beam-mcts 表格余量 134px，最小 467px；ppo-clip-gae 最小 358px。390 上原来就在自己的框里滚动的公式（prm-orm 2 个、ppo-clip-gae 2 个）、1280 上原来就滚动的 AnnotatedCode（bon-beam-mcts 68px、ppo-clip-gae 136px，D62 / D89 的例外）都没碰。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/tool-use-rl.spec.ts`。4399 是 6a–10a 执行时用的端口；控制方指定别的端口时，全文的 4399 一起换（规划时演练用的是 4397）。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。同一个检查出口只占一个端口；端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。停服务只停自己开的，按自己启动时记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 在有的终端里会自己转到后台，`Ctrl+C` 停不掉时按 PID 停；进程名显示成 `node …/astro.mjs preview`）。别的代理可能同时在 4393–4398 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **shell：** 有的环境里 `grep`、`find` 被包了一层 shell 函数、在代理里会失败，所以本计划的命令都写 `command grep`、`command find`。macOS 的 `sed -i` 要写成 `sed -i ''`。不带引号的 heredoc 里不要写反引号。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `command grep`、`papers` 的核对。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 4 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto`、点击或水合上超时（演练时 Task 6 的全量在负载很高的机器上跑了 34 分钟，六个无关 spec 的 13 个桌面测试超时，单独重跑都过，见「预期的数字」）；单独重跑那个 spec 能过的，不算失败。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/10b-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/10b-logs`），不要只放在 `/tmp`。这个目录里已经有规划时演练的日志和快照（`rec/`、`tmpl/`、`tmpl-src/`、`work/`、`proto/`、`wip/`、`wip3/`、`bak/`、`shots/`、`*.out`、`t*-*.log`、`t3.bundle`、`t6.bundle`、几个脚本和一份核对笔记 `facts.md`），不用管，备份文件的名字（`tool_use_rl.py.bak`、`tool-use-rl.ts.bak`、`ToolRlPanel.tsx.bak` 这样，文件名加 `.bak`）和它们不冲突。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 在仓库根目录直接 `node .superpowers/sdd/tools/…` 运行，不要拷进仓库根目录。`measure.mjs` 加 `SHOTS=0` 不存截图（不加时截图写到 `/private/tmp` 下的默认目录）。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/rl-gym/test_tool_use_rl.py`。`pytest.ini` 的 `addopts` 已经有 `-q`，命令里不要再加 `-q`（两个 `-q` 会把最后的「N passed」那一行也藏掉），变异检查时用 `-q -o addopts=` 换掉它。
  - CI 是 Python 3.13、numpy 2.5.5、pytest 9.2.0、torch 2.15.0。本机有 CI 版本的 venv 时（规划时用的是 `/private/tmp/p8d-t215`），每个任务的完整检查也用它跑一遍 `python -m pytest`；没有就跳过，在报告里说。本计划的测试不依赖哪个版本的库才有的行为（见 Tech Stack）。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。加 `-o addopts=` 能看到失败的测试名。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/10b-logs/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查和完整检查不要同时跑（AnnotatedCode 在构建时读解法文件）。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/multi-turn-credit`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法和测试按模块名 import：`from tool_use_rl import …`、`from multi_turn_credit import …`、`from env_scaling import …`；`test_multi_turn_credit.py` 另外 `from ppo_clip_gae import gae`（`solutions/alignment-rl` 已经在 `pythonpath` 里）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-18`；不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`。
  - YAML 的普通标量（不加引号的字符串）里不能有「空格 + 冒号 + 空格」，也不能以反引号开头（这样的行整行加单引号）。keyPoints 不能以反引号开头，最多 5 条（schema 的上限）；单引号里的 `'` 写成 `''`。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序（`samples.spec.ts` 查）。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`toolrl-`、`turncredit-`、`envscale-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表（tool-use-rl、env-scaling 的维度表在 `Compare` 组件里，不是 Markdown 表格）。
  - 「对比」题只写本页图示里真的画出来的对比，题干以「对照本页「图示」一节，」开头（用「，」不用「：」）：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`2503.11926` 是 2025）（本计划引的论文都有 arXiv 编号）。`papers` 里的 arXiv 条目按 id 排序。页面里按 id 引用的论文都进 `papers`（每个页面任务的完整检查里有一条命令核对），没引用的不进。
  - **2026 年 6 月以后的论文（D36）：** 见 Design decision 11。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。本计划不登记新词，见 Design decision 9。不带别的字母的罗马数字也算全大写词，构建会拒绝。
  - **写作口径：** 见 Design decision 7。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」或「降到原来的 1/x」；完整检查里的 `command grep` 查的那几种说法都不要写（同一行里先有「少」后有「倍」也会命中，「至少」也算）；倍数写「系数是它的 x 倍」，不写「比它大 x 倍」；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，并写清是哪一节、哪一题（「本页「面试追问」一节的对比题」「本页「图示」一节的第 ⑧ 步」），不用相对位置指别的题，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`run_tests`、`value_target`）；
    - 一句话里不出现两个全角冒号（页面标题里的冒号也算：「工具调用 RL：Search-R1、ReTool 与检索结果的掩码」「多轮 credit assignment：轮级优势、锚状态与树形 rollout」「环境规模化：真实仓库、合成环境与自动出题」「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」「Verifier：规则匹配、代码沙箱与模型判定」「Reward shaping：势函数、附加奖励项与部分分」「代码环境里的 reward hacking：改测试、写死输出与防御」「Actor-critic：critic、TD 误差与 n 步回报」「RLVR：可验证奖励的 RL」「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」「PPO 细节：clip、GAE 与 value model」「RL 能否扩展推理能力：pass@k 之争」各带一个冒号，引用它的那一句里不能再有别的全角冒号，一句只引一个带冒号的标题）。每个页面任务的完整检查里有一条命令核对。
  - 「10a 审核后确认的事实（10b 起照用）」里和本计划有关的几条：图的测试钉住哪一行、哪一格、哪个面板是哪个，交换两行的样式或数据、改标签、滑块标签倒过来的变异各挂一条测试，E2E 钉住每个滑块的初值和两端的 `aria-valuetext`；阈值判断钉住两边各一个点（env-scaling 的区间两端 3 和 7、2 和 8），每个守卫分支都要跑到（`make_task` 的难度检查、`parse_turn` 的两种无效动作）；测试注释里说「查了」的后面一定有那条 assert；屏幕上的字说代码做的事；有条件的说法保留条件；数要写明设定，arXiv 摘要页和 PDF 的摘要不一样时写明读的是哪一个、带 vN；指同一页的小节写「本页「手撕」一节」；页面上每个符号都定义并写成 `$…$`，图注也一样；面板的说明在 1280 和 390 下都是一行，行数用 Range 的 `getClientRects()` 量（tool-use-rl、env-scaling 的 spec 查）；README 的图组件条目写成「（<页面>，`client:visible`）」或「（<页面> 的 Compare 面板，静态）」。「9c 审核后确认的事实」里的几条照旧：只读了摘要的论文，方法也写「摘要说，它……」；改正一句话时拿它和它引用的那一页、本页的 keyPoints 对一遍；代码里多一行 ⚠️ 注释，E2E 里 `.ac__mark--warn` 的个数跟着改。
  - 「6a」到「9c 审核后确认的事实」照用：给写作者看的话不要漏进页面（规划用语、「区域外」）；限定词要同步；注释跟着正文改；2026 年 6 月以后的论文 id 也不进图注和图里的字（D39）；多个版本时标版本；公式记号全页一致，常见的符号（$\gamma$、$R$、$t$）也在本页第一次出现时说一句是什么；孪生实现两边都有能区分方案的测试，并列的规则两边都钉住；人工看一遍要做全四种（1280 / 390 × 亮 / 暗）加悬停；事实核查改了一句，全页找同一说法的兄弟句；百分点和百分比分开写；标题、`summary`、`stats`、词条是纯文字（D49）；数值性质写清条件，整数范围一起给；颜色词两个主题都成立（写「颜色淡」、主色、警示色、灰色，不写「越深 / 越浅」「全白」）；比较的对象照论文；每页自己定义符号；结论还是推测看论文自己怎么说；理由归给说这句话的论文；指向别页时目标页要真的讲到，而且用目标页自己的说法；新加的指针会把目标页的记号冲突带出来，加之前读一遍目标页用到的同一批符号；答案里的代码块和 AnnotatedCode 在 1280 不横向滚；测试里每个 `max(...)`、`min(...)`、argmax、并列的分支两边都走到；`np.allclose` 和 `isclose` 写 `atol` 时同时写 `rtol=0`；每个图的单元测试用整段 SVG 片段 `toContain` 钉住「哪一行、哪一列是哪个」，对调两组数据的变异各挂一条测试；组件测试每一步断言没有 `<!-- -->`；版本相关的库行为不进测试和正文，除非写明版本；图的读数和画出来的一致；上界写「不超过」；损失是负的目标，写「loss 的梯度」之前先对一遍正负号；一条测试里有 5 次以上导航、点按和按键时加 `test.slow()`（「9c 审核后确认的事实」）；说明文字里的因果写出来（「所以…」）；测试改了，README 和页面「测试要查的」跟着改。
  - 引用的页面标题要和页面头部的 `title` 完全一致：本计划的三页，以及「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」「Verifier：规则匹配、代码沙箱与模型判定」「Reward shaping：势函数、附加奖励项与部分分」「代码环境里的 reward hacking：改测试、写死输出与防御」「策略梯度定理与 REINFORCE」「baseline、优势与方差缩减」「Actor-critic：critic、TD 误差与 n 步回报」「RLVR：可验证奖励的 RL」「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」「PPO 细节：clip、GAE 与 value model」「RL 能否扩展推理能力：pass@k 之争」「Best-of-N、PRM 引导的 beam search 与 MCTS」。
  - 指向还没有的页面和模块只写纯文字，不加链接（Design decision 10）。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行；答案里的公式要短；公式里的中文 `\text{…}` 也算宽度；量每个 display 的余量是不是负的，不要只看能不能滚动。新页面在 390 上不能有滚动的公式，放不下的用 `aligned` 拆成两行，不要缩字号。
  - 代码块宽度（7c、8a 的教训）：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`scrollWidth − clientWidth ≤ 0`），注释写短、不要对齐注释，长的一行拆成两行；每个页面任务的量宽度一步用 `pre-scroll.mjs` 核对。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里 `$…$` 以外不要写 `{`、`}`：MDX 会把花括号当成 JS 表达式，构建报 `ReferenceError`（verifiers 里单独的花括号写在反引号里）。
  - `Callout` 的 `type` 只有 `warn`、`ask`、`ok` 三种。
- **代码：**
  - 手撕代码用 `# @step:n`、`# @hl:key`、`# @region:main` / `# @endregion` 标记；⚠️ 和 💡 的注释各占一行。
  - 一个页面里的 `data-hl` key 不重复（三页的 key 见「联动 key」）。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`；主色方块上的字用 `--on-accent`。`tests/unit/contrast.test.ts` 不用改：`CreditExplorer` 格子里的字压在半透明的主色、警示色上，Task 3 的单元测试自己用 `src/lib/contrast.ts` 查两种主题下的对比度；两种 Compare 面板只用已有的文字和表面色。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`trp__`（Task 1）、`mtc__`（Task 3）、`esp__`（Task 5）。
  - HTML 元素（读数的行、维度表的格子）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - 要接鼠标的 SVG 方块不要 `fill: none`（接不到指针事件）：用表面色或主色的底填充；细线和小字加透明的命中区；看起来能点、其实没有响应的元素设 `pointer-events: none`（Design decision 14；`CreditExplorer` 的格子都有填充色）。
  - SVG 里的文字宽度要实测（D43）：见 Design decision 14。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点，或者把变量放进自己的元素（组件已经这样写了）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 手机上的点击：E2E 在 390 的项目里用 `tap`，不用 `click`（`viz-helpers.ts` 的 `point()` 已经这样做）。手机上点同一个 key 第二次会取消高亮，所以两个目标之间重新打开页面；点的目标不能被别的字或固定的页头挡住。Explorable 用 `hydrate()` 等水合以后再操作。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试（前沿文件和 brief 点名的几种都在：工具返回的 token 进了 loss、loss 的分母数了所有 token、F1 当成精确匹配或重复的词只算一次、超过轮数上限还接着调；轨迹级优势不减组内平均、锚状态按轮次而不是按状态分组、GAE 的递推漏了 $\gamma$ 或最后一轮之后还自举、分叉不从这一轮的状态出发；区间的端点写成开区间、去重不和评测集比、learnability 在全错时给 1、解题者和生成器共用一条伪随机数流）。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落、答案里的一句）。
  - 代码块末尾的换行只是排版，不算在原文里；原文是一整句时，替换只换这一句。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行（代码块的第一行不是空行）。
  - 原文是 10b 之前就有的那些，对不上时按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`rl-gym/verifiers/`）。
- **分支与提交：** 在 `plan-10b-tooluse-credit-envscaling` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`；`node_modules` 可能是符号链接）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链（「7a 审核后确认的事实」）；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/tool-use-rl.ts`、`src/components/viz/ToolRlPanel.tsx`、`tests/unit/tool-use-rl.test.tsx`（新） | 三条 rollout、token 规则、规范化、精确匹配和 F1，tool-use-rl 的三个 Compare 面板 | 1 |
| `src/styles/viz.css`（末尾追加） | `trp__`、`mtc__`、`esp__` 各一节 | 1、3、5 |
| `solutions/rl-gym/tool_use_rl.py` + `test_tool_use_rl.py`（新） | 同一套规则（纯 Python + NumPy），加上解析每一轮、字典检索器、rollout、loss mask 和掩码后的策略梯度 loss | 2 |
| `src/content/topics/rl-gym/tool-use-rl.mdx`、`tests/e2e/tool-use-rl.spec.ts`（新；Task 4、6 各加一句和 `related`） | 知识点内容（含维度表）和 E2E | 2 |
| `src/content/topics/rl-gym/rl-env-interface.mdx`、`tests/e2e/code-env-hacking.spec.ts`（改） | 指针句和 `related`（Task 2、4、6）；模块页那条只看前四个知识点（Task 2） | 2、4、6 |
| `src/lib/multi-turn-credit.ts`、`src/components/viz/CreditExplorer.tsx`、`tests/unit/multi-turn-credit.test.tsx`（新） | 三轮的搜索任务、四种优势估计、精确均方误差，multi-turn-credit 的 Explorable | 3 |
| `solutions/rl-gym/multi_turn_credit.py` + `test_multi_turn_credit.py`（新） | 四种估计和展开到 token（NumPy；测试和 `ppo_clip_gae.gae` 对照） | 4 |
| `src/content/topics/rl-gym/multi-turn-credit.mdx`、`tests/e2e/multi-turn-credit.spec.ts`（新） | 知识点内容和 E2E | 4 |
| `src/content/topics/rl-gym/reward-shaping.mdx`、`tests/e2e/reward-shaping.spec.ts`、`src/content/topics/alignment-rl/prm-orm.mdx`、`src/content/topics/reasoning/bon-beam-mcts.mdx`、`src/content/topics/alignment-rl/ppo-clip-gae.mdx`（改） | 一句指向、`related` 加 multi-turn-credit | 4 |
| `src/lib/env-scaling.ts`、`src/components/viz/EnvScalePanel.tsx`、`tests/unit/env-scaling.test.tsx`（新） | 生成器、玩具解题者、筛题和奖励，env-scaling 的四个 Compare 面板 | 5 |
| `solutions/rl-gym/env_scaling.py` + `test_env_scaling.py`（新） | 同一个生成器和过滤（纯 Python），加上去重和 `build` | 6 |
| `src/content/topics/rl-gym/env-scaling.mdx`、`tests/e2e/env-scaling.spec.ts`（新） | 知识点内容（含维度表）和 E2E | 6 |
| `src/content/topics/rl-gym/verifiers.mdx`、`code-env-hacking.mdx`、`tests/e2e/verifiers.spec.ts`（改） | 一句指向（verifiers）、`related` 加 env-scaling | 6 |
| `README.md`（改） | 图组件、联动 key、现有的解法、`pythonpath` 那一句 | 1–6 |

## 预期的数字

**基线：** 规划时在 `a043a05` 上跑了一遍完整检查（10a 合并以前在 `bf5c8ee`、`aecfee1` 上也跑过，数一样）：typecheck 退出码 0、Vitest 113 个文件 953 个测试、pytest 747（本机的 Python 和 CI 版本的 venv 一样）、92 页（91 个 `index.html` 加 404）、E2E `1285 passed`、`11 skipped`、题库 411 道（概念 127、对比 76、计算 68、开放 76、手撕 64），首页「RL Gym / 环境」的卡片是「4 个知识点 · 21 题」，「手撕代码」是「71 个知识点 · 69 题」，「RL 基础」是「10 个知识点 · 53 题」。和「10a 决定」里的终态、控制方给的 `a043a05` 的数一样。

> 分支在 10b 开始前如果又有提交改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（`a043a05`） | 113 / 953 | 747 | 92 | 1285 / 11 | 411 | — |
| Task 1 | 114 / 965 | 747 | 92 | 1285 / 11 | 411 | `tool-use-rl.test.tsx` 12 个 |
| Task 2 | 114 / 965 | 753 | 93 | 1301 / 11 | 416 | `test_tool_use_rl.py` 6 个；`tool-use-rl.spec.ts` 7 个 × 2 个项目 + samples 2 个；知识点 1 页 |
| Task 3 | 115 / 982 | 753 | 93 | 1301 / 11 | 416 | `multi-turn-credit.test.tsx` 17 个 |
| Task 4 | 115 / 982 | 764 | 94 | 1319 / 11 | 422 | `test_multi_turn_credit.py` 11 个；`multi-turn-credit.spec.ts` 8 × 2 + 2 |
| Task 5 | 116 / 993 | 764 | 94 | 1319 / 11 | 422 | `env-scaling.test.tsx` 11 个 |
| Task 6 | 116 / 993 | 773 | 95 | 1335 / 11 | 427 | `test_env_scaling.py` 9 个；`env-scaling.spec.ts` 7 × 2 + 2 |

表里的数是在演练树上逐个任务跑完整检查得到的（两种 Python 的 pytest 都跑了）。重放树的六个任务的树和演练树逐字节相同（计划文件除外）；Task 6 后在重放树上跑了完整检查：typecheck 0、Vitest 116 个文件 993 个测试、两种 Python 的 pytest 都是 773、构建 95 页、E2E `1335 passed`、`11 skipped`（4.1 分钟），题库和卡片的数和表一样，没有超时。机器负载很高时（演练时 Task 6 的全量跑了 34 分钟），有 13 个和本计划无关的桌面测试在 `page.goto`、点击或水合上超时（`actor-critic`、`annotated-code`、`baseline-advantage`、`glossary`、`hyper-connections-attnres`、`importance-sampling` 六个 spec），单独重跑这六个 spec 是 `80 passed`、`2 skipped`，和上面说的偶尔超时是同一类。

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。被改的 spec（Task 2、6 改的 `code-env-hacking.spec.ts`，Task 4 改的 `reward-shaping.spec.ts`，Task 6 改的 `verifiers.spec.ts`）只改断言，个数不变。

**站点级的数字：**
- 题库：Task 2 后 416 道（概念 129、对比 77、计算 68、开放 78、手撕 64），Task 4 后 422 道（131、78、69、79、65），Task 6 后 427 道（概念 132、对比 79、计算 69、开放 82、手撕 65）。10b 加了 16 道：tool-use-rl 5（概念 2、对比 1、开放 2）、multi-turn-credit 6（概念 2，对比、计算、开放、手撕各 1）、env-scaling 5（概念 1、对比 1、开放 3）。
- 首页卡片：「RL Gym / 环境」从「4 个知识点 · 21 题」到 Task 2 后「5 个知识点 · 26 题」、Task 4 后「6 个知识点 · 32 题」、Task 6 后「7 个知识点 · 37 题」；「手撕代码」从「71 个知识点 · 69 题」到 Task 2 后「72 个知识点 · 69 题」、Task 4 后「73 个知识点 · 70 题」、Task 6 后「74 个知识点 · 70 题」；「RL 基础」一直是「10 个知识点 · 53 题」，其他模块不变。
- 模块页 `/rl-gym/`：Task 6 后 7 张卡片，按 order 排；本计划的三页都写「含手撕」（tool-use-rl、env-scaling「5 道面试题 · 含手撕」，multi-turn-credit「6 道面试题 · 含手撕」）。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6 的完整检查用 `command grep` 核对一次题数。

---

## Tasks

### Task 1: tool-use-rl 的 Compare 面板（`ToolRlPanel`）

**推荐模型：** standard（三条 rollout 都是写死的文本，token 数和奖励按固定的规则算；和 Task 2 的 Python 是同一套分词、规范化和 F1）

**Files:**
- Create: `src/lib/tool-use-rl.ts`、`src/components/viz/ToolRlPanel.tsx`、`tests/unit/tool-use-rl.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `trp__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：无（纯 HTML 面板，不用 `Board`）。
- Produces：
  - `src/lib/tool-use-rl.ts`：`TR_KINDS`（`search`、`retool`、`zero`）、`TrKind`、`TrWho`（`policy` / `tool`）、`TrSeg`（`who`、`text`）、`TrRollout`（`question`、`gold`、`tool`、`segs`）、`TR_ROLLOUTS`；`trTokens(text)`（一个标签 1 个 token，连续的英文字母、数字或下划线 1 个，其余每个非空白字符 1 个）、`trMask(segs)`、`trCounts(kind)`（`{ policy, tool }`）、`trIsCall(seg)`（策略写的、带 `<search>` 或 `<code>` 的段）、`trNormalize(s)`、`trEm(pred, gold)`、`trF1(pred, gold)`、`trAnswer(kind)`（最后一段里 `<answer>` 或 `\boxed{}` 里的答案，没有就抛错）、`trReward(kind)`（`{ value, text }`）、`trFmt(x)`（最多三位小数）。
  - `src/components/viz/ToolRlPanel.tsx`：默认导出 `ToolRlPanel({ kind })`（静态，页面里不加 `client:` 指令）。`div.trp[data-trp]`：`p.trp__task`；`ul.trp__rows` 里每段一个 `li.trp__row.trp__row--policy|tool[data-seg]`，里面依次是 `span.trp__who`（工具返回的行 `data-hl="env"`）、`span.trp__text`（带工具调用的段 `data-hl="call"`）、`span.trp__mask.trp__mask--on|off`（工具返回的行 `data-hl="mask"`）；`p.trp__reward[data-hl="reward"]`；`p.trp__count` 里的 `b[data-v="policy"]`、`b[data-v="tool"]`。
  - 联动 key：`call`、`env`、`mask`、`reward`。Task 2 的 `tool_use_rl.py` 用同样的四个 key（`parse_turn` 里判断无效动作的一行、`rollout` 里调检索器的一行、`loss_mask` 的 return、`rollout` 里算精确匹配的一行）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/tool-use-rl.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ToolRlPanel from '../../src/components/viz/ToolRlPanel';
import {
  TR_KINDS,
  TR_ROLLOUTS,
  trAnswer,
  trCounts,
  trEm,
  trF1,
  trFmt,
  trIsCall,
  trMask,
  trNormalize,
  trReward,
  trTokens,
  type TrKind,
} from '../../src/lib/tool-use-rl';

const render = (kind: TrKind) => renderToStaticMarkup(<ToolRlPanel kind={kind} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const rows = (html: string) => html.match(/<li class="trp__row[^"]*" data-seg="\d+">.*?<\/li>/g) ?? [];

describe('tokens and the loss mask', () => {
  it('a tag is one token, a run of ASCII letters, digits or underscores is one, every other non-space character is one, spaces are dropped', () => {
    expect(trTokens('<search>呐喊 作者</search>')).toEqual(['<search>', '呐', '喊', '作', '者', '</search>']);
    expect(trTokens('range(1, 101) if n_2')).toEqual(['range', '(', '1', ',', '101', ')', 'if', 'n_2']);
    expect(trTokens('33 + 20 − 6')).toEqual(['33', '+', '20', '−', '6']);
    expect(trTokens('  ')).toEqual([]);
  });

  it('each panel’s rows: who wrote them and how many tokens each has', () => {
    const seen = Object.fromEntries(TR_KINDS.map((k) => [k, TR_ROLLOUTS[k].segs.map((s) => [s.who, trTokens(s.text).length])]));
    expect(seen).toEqual({
      search: [['policy', 12], ['tool', 14], ['policy', 6], ['tool', 9], ['policy', 3]],
      retool: [['policy', 42], ['tool', 3], ['policy', 18]],
      zero: [['policy', 6], ['tool', 13], ['policy', 8], ['tool', 16], ['policy', 4]],
    });
    expect(TR_KINDS.map((k) => TR_ROLLOUTS[k].tool)).toEqual(['检索器', '解释器', '模拟器']);
  });

  it('the mask is 1 on the policy’s tokens and 0 on what the tool returned, in order', () => {
    const mask = trMask(TR_ROLLOUTS.retool.segs);
    expect(mask.length).toBe(63);
    expect(mask.slice(40, 46)).toEqual([1, 1, 0, 0, 0, 1]);
    expect(TR_KINDS.map((k) => trCounts(k))).toEqual([
      { policy: 21, tool: 23 },
      { policy: 60, tool: 3 },
      { policy: 18, tool: 29 },
    ]);
  });

  it('only policy rows with <search> or <code> are tool calls, not the answer rows and not the tool’s own rows', () => {
    expect(TR_KINDS.map((k) => TR_ROLLOUTS[k].segs.map(trIsCall))).toEqual([
      [true, false, true, false, false],
      [true, false, false],
      [true, false, true, false, false],
    ]);
    expect(trIsCall({ who: 'tool', text: '<search>x</search>' })).toBe(false);
  });
});

describe('the rewards', () => {
  it('normalises before matching: lower case, no ASCII punctuation, no a / an / the, one space between words', () => {
    expect(trNormalize('The  Answer, 1881!')).toBe('answer 1881');
    expect(trNormalize('an apple a day')).toBe('apple day');
    expect(trEm('Lu Xun.', 'lu xun')).toBe(1);
    expect(trEm('1881 年', '1881')).toBe(0);
  });

  it('F1 counts shared words with multiplicity and is 0 with no shared word', () => {
    expect(trF1('1881 年', '1881')).toBeCloseTo(2 / 3, 12);
    expect(trF1('1881 1881', '1881')).toBeCloseTo(2 / 3, 12);
    expect(trF1('1881', '1881 1881')).toBeCloseTo(2 / 3, 12);
    expect(trF1('1881 1881', '1881 1881')).toBe(1);
    expect(trF1('1882', '1881')).toBe(0);
    expect(trF1('1881', '1881')).toBe(1);
  });

  it('Search-R1 gets the exact match 1, ReTool +1 for a right answer, ZeroSearch the F1 2/3 where the exact match would be 0', () => {
    expect(TR_KINDS.map(trAnswer)).toEqual(['1881', '47', '1881 年']);
    expect(TR_KINDS.map((k) => trReward(k).value)).toEqual([1, 1, 2 / 3]);
    expect(TR_KINDS.map((k) => trReward(k).text)).toEqual([
      '精确匹配：1881 和 1881，奖励 1',
      '答案 47，答对，奖励 +1（答错是 −1）',
      'F1：「1881 年」对「1881」，奖励 0.667（精确匹配给 0）',
    ]);
    expect(trFmt(2 / 3)).toBe('0.667');
  });

  it('ReTool gives −1 for a wrong answer, and a rollout with no answer in its last segment throws', () => {
    const gold = TR_ROLLOUTS.retool.gold;
    const segs = TR_ROLLOUTS.search.segs;
    try {
      TR_ROLLOUTS.retool.gold = '46';
      expect(trReward('retool')).toEqual({ value: -1, text: '答案 47，答错，奖励 −1（答错是 −1）' });
      TR_ROLLOUTS.search.segs = segs.slice(0, 4);
      expect(() => trAnswer('search')).toThrow(/no answer/);
    } finally {
      TR_ROLLOUTS.retool.gold = gold;
      TR_ROLLOUTS.search.segs = segs;
    }
  });
});

describe('the panel', () => {
  it('every row says who wrote it, its text and its mask, and the keys sit on the right rows', () => {
    for (const k of TR_KINDS) expect(render(k)).not.toContain('<!--');
    const html = render('search');
    const r = rows(html);
    expect(r.length).toBe(5);
    expect(r[0]).toBe(
      '<li class="trp__row trp__row--policy" data-seg="0"><span class="trp__who">策略</span><span class="trp__text" data-hl="call">&lt;think&gt;先查作者&lt;/think&gt;&lt;search&gt;呐喊 作者&lt;/search&gt;</span><span class="trp__mask trp__mask--on">12 个，进 loss</span></li>',
    );
    expect(r[1]).toBe(
      '<li class="trp__row trp__row--tool" data-seg="1"><span class="trp__who" data-hl="env">检索器</span><span class="trp__text">&lt;information&gt;《呐喊》是鲁迅的小说集。&lt;/information&gt;</span><span class="trp__mask trp__mask--off" data-hl="mask">14 个，掩掉</span></li>',
    );
    expect(r[4]).toBe(
      '<li class="trp__row trp__row--policy" data-seg="4"><span class="trp__who">策略</span><span class="trp__text">&lt;answer&gt;1881&lt;/answer&gt;</span><span class="trp__mask trp__mask--on">3 个，进 loss</span></li>',
    );
  });

  it('the who labels, masks and token counts of all three panels, row by row', () => {
    const seen = TR_KINDS.map((k) =>
      rows(render(k)).map((li) => {
        const who = /<span class="trp__who"[^>]*>([^<]*)</.exec(li)?.[1];
        const mask = /<span class="trp__mask[^>]*>([^<]*)</.exec(li)?.[1];
        return `${who}|${mask}`;
      }),
    );
    expect(seen).toEqual([
      ['策略|12 个，进 loss', '检索器|14 个，掩掉', '策略|6 个，进 loss', '检索器|9 个，掩掉', '策略|3 个，进 loss'],
      ['策略|42 个，进 loss', '解释器|3 个，掩掉', '策略|18 个，进 loss'],
      ['策略|6 个，进 loss', '模拟器|13 个，掩掉', '策略|8 个，进 loss', '模拟器|16 个，掩掉', '策略|4 个，进 loss'],
    ]);
  });

  it('counts the keys: one call per tool call, one env and one mask per tool row, one reward', () => {
    const keys = TR_KINDS.map((k) => {
      const html = render(k);
      return ['call', 'env', 'mask', 'reward'].map((key) => count(html, new RegExp(`data-hl="${key}"`, 'g')));
    });
    expect(keys).toEqual([
      [2, 2, 2, 1],
      [1, 1, 1, 1],
      [2, 2, 2, 1],
    ]);
  });

  it('shows the question with its gold answer, the reward line and the two counts', () => {
    const html = render('zero');
    expect(html).toContain('<p class="trp__task">《呐喊》的作者生于哪一年？标准答案 1881</p>');
    expect(html).toContain('<p class="trp__reward" data-hl="reward">F1：「1881 年」对「1881」，奖励 0.667（精确匹配给 0）</p>');
    expect(TR_KINDS.map((k) => [v(render(k), 'policy'), v(render(k), 'tool')])).toEqual([
      ['21', '23'],
      ['60', '3'],
      ['18', '29'],
    ]);
    expect(render('retool')).toContain('<p class="trp__task">1 到 100 里能被 3 或 5 整除的数有几个？标准答案 47</p>');
  });
});
```

数字都能手数：Search-R1 那条 rollout 五段的 token 是 12、14、6、9、3，策略写的 12 + 6 + 3 = 21 个，检索器的 14 + 9 = 23 个；ReTool 三段是 42、3、18，60 对 3；ZeroSearch 五段是 6、13、8、16、4，18 对 29。「1881 年」切成两个词、和「1881」共有一个，$P = 1/2$、$R = 1$，F1 是 $2/3$。Task 2 的 pytest 锁同样的数。每个面板的渲染结果里都没有注释节点（`<!--`，React 在相邻的文字节点之间插的那种），测试逐个面板查。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/tool-use-rl.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/ToolRlPanel'`（或 `../../src/lib/tool-use-rl`）。

- [ ] **Step 3: 数据、分词和奖励**

新建 `src/lib/tool-use-rl.ts`：

```ts
/**
 * tool-use-rl 页 Compare 面板的数据：Search-R1、ReTool、ZeroSearch 各一条示意的 rollout。
 * 每段文本要么是策略写的，要么是工具返回的。分词规则和 solutions/rl-gym/tool_use_rl.py 的 tokenize 一样：
 * 一个尖括号标签算 1 个 token，连续的英文字母、数字或下划线算 1 个，其余每个非空白字符算 1 个。
 * 策略写的 token 进 loss（掩码 1），工具返回的 token 掩掉（掩码 0）。
 * 奖励照各自论文的规则算：Search-R1 是精确匹配，ReTool 答对 +1、答错 −1，ZeroSearch 是 F1。
 */

export const TR_KINDS = ['search', 'retool', 'zero'] as const;
export type TrKind = (typeof TR_KINDS)[number];

export type TrWho = 'policy' | 'tool';

export interface TrSeg {
  who: TrWho;
  text: string;
}

export interface TrRollout {
  question: string;
  gold: string;
  /** 写工具返回那几段的是谁 */
  tool: string;
  segs: TrSeg[];
}

export const TR_ROLLOUTS: Record<TrKind, TrRollout> = {
  search: {
    question: '《呐喊》的作者生于哪一年？',
    gold: '1881',
    tool: '检索器',
    segs: [
      { who: 'policy', text: '<think>先查作者</think><search>呐喊 作者</search>' },
      { who: 'tool', text: '<information>《呐喊》是鲁迅的小说集。</information>' },
      { who: 'policy', text: '<search>鲁迅 出生</search>' },
      { who: 'tool', text: '<information>鲁迅生于 1881 年。</information>' },
      { who: 'policy', text: '<answer>1881</answer>' },
    ],
  },
  retool: {
    question: '1 到 100 里能被 3 或 5 整除的数有几个？',
    gold: '47',
    tool: '解释器',
    segs: [
      { who: 'policy', text: '<think>写代码数一下</think><code>print(len([n for n in range(1, 101) if n % 3 == 0 or n % 5 == 0]))</code>' },
      { who: 'tool', text: '<interpreter>47</interpreter>' },
      { who: 'policy', text: '<think>33 + 20 − 6 = 47，对得上</think>\\boxed{47}' },
    ],
  },
  zero: {
    question: '《呐喊》的作者生于哪一年？',
    gold: '1881',
    tool: '模拟器',
    segs: [
      { who: 'policy', text: '<search>呐喊 作者</search>' },
      { who: 'tool', text: '<information>《呐喊》是一部小说集。</information>' },
      { who: 'policy', text: '<search>呐喊 作者 出生</search>' },
      { who: 'tool', text: '<information>《呐喊》的作者鲁迅生于 1881 年。</information>' },
      { who: 'policy', text: '<answer>1881 年</answer>' },
    ],
  },
};

const TOKEN = /<[^<>]+>|[A-Za-z0-9_]+|\S/gu;

/** 一个标签算 1 个 token，连续的英文字母、数字或下划线算 1 个，其余每个非空白字符算 1 个 */
export function trTokens(text: string): string[] {
  return text.match(TOKEN) ?? [];
}

/** 整条 rollout 的 loss mask：策略写的 token 是 1，工具返回的是 0 */
export function trMask(segs: TrSeg[]): number[] {
  return segs.flatMap((s) => trTokens(s.text).map(() => (s.who === 'policy' ? 1 : 0)));
}

export function trCounts(kind: TrKind): { policy: number; tool: number } {
  const mask = trMask(TR_ROLLOUTS[kind].segs);
  const policy = mask.filter((m) => m === 1).length;
  return { policy, tool: mask.length - policy };
}

/** 段里有没有工具调用（搜索或代码） */
export function trIsCall(seg: TrSeg): boolean {
  return seg.who === 'policy' && /<(search|code)>/.test(seg.text);
}

const PUNCT = /[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]/g;

/** 精确匹配之前的规范化：小写，去掉英文标点和冠词 a、an、the，空白合成一个空格 */
export function trNormalize(s: string): string {
  return s
    .toLowerCase()
    .replace(PUNCT, '')
    .replace(/\b(a|an|the)\b/g, ' ')
    .split(/\s+/)
    .filter((w) => w.length > 0)
    .join(' ');
}

export function trEm(pred: string, gold: string): number {
  return trNormalize(pred) === trNormalize(gold) ? 1 : 0;
}

/** 规范化以后按空格切词的 F1 */
export function trF1(pred: string, gold: string): number {
  const p = trNormalize(pred).split(' ').filter((w) => w.length > 0);
  const g = trNormalize(gold).split(' ').filter((w) => w.length > 0);
  const left = new Map<string, number>();
  for (const w of g) left.set(w, (left.get(w) ?? 0) + 1);
  let common = 0;
  for (const w of p) {
    const c = left.get(w) ?? 0;
    if (c > 0) {
      common += 1;
      left.set(w, c - 1);
    }
  }
  if (common === 0) return 0;
  const precision = common / p.length;
  const recall = common / g.length;
  return (2 * precision * recall) / (precision + recall);
}

/** 最后一段里的答案：<answer> 里的，或者 \boxed{} 里的 */
export function trAnswer(kind: TrKind): string {
  const last = TR_ROLLOUTS[kind].segs.at(-1)?.text ?? '';
  const m = /<answer>([^<>]*)<\/answer>/.exec(last) ?? /\\boxed\{([^{}]*)\}/.exec(last);
  if (!m) throw new Error(`trAnswer: no answer in the last segment of ${kind}`);
  return m[1];
}

export interface TrReward {
  value: number;
  /** 读数里的说明 */
  text: string;
}

export const trFmt = (x: number) => String(Number(x.toFixed(3)));

export function trReward(kind: TrKind): TrReward {
  const { gold } = TR_ROLLOUTS[kind];
  const ans = trAnswer(kind);
  if (kind === 'search') {
    const em = trEm(ans, gold);
    return { value: em, text: `精确匹配：${ans} 和 ${gold}，奖励 ${em}` };
  }
  if (kind === 'retool') {
    const r = trEm(ans, gold) === 1 ? 1 : -1;
    return { value: r, text: `答案 ${ans}，${r === 1 ? '答对' : '答错'}，奖励 ${r === 1 ? '+1' : '−1'}（答错是 −1）` };
  }
  const f1 = trF1(ans, gold);
  return { value: f1, text: `F1：「${ans}」对「${gold}」，奖励 ${trFmt(f1)}（精确匹配给 ${trEm(ans, gold)}）` };
}
```

- [ ] **Step 4: 组件**

新建 `src/components/viz/ToolRlPanel.tsx`：

```tsx
import { TR_ROLLOUTS, trCounts, trIsCall, trReward, trTokens, type TrKind } from '../../lib/tool-use-rl';

interface Props {
  kind: TrKind;
}

/**
 * tool-use-rl 页 Compare 面板（静态，纯 HTML）：Search-R1、ReTool、ZeroSearch 各一条示意的 rollout。
 * 每行是一段文本：左边是谁写的（策略，或检索器、解释器、模拟器），中间是文本，右边是这段的 token 数和掩码。
 * 策略写的行是主色的实线框、「进 loss」；工具返回的行是虚线框、「掩掉」。最下面是奖励和进 loss、掩掉的 token 数。
 * 联动 key：call（带工具调用的那几段 ↔ 维度表「工具」一列 ↔ tool_use_rl.py 里解析工具调用的一行）、
 * env（工具返回那几行的「谁写的」↔「环境」一列 ↔ rollout 里调检索器的一行）、
 * mask（工具返回那几行的「掩掉」↔「掩码」一列 ↔ 构造 loss mask 的一行）、
 * reward（奖励那一行 ↔「奖励」一列 ↔ 算精确匹配的一行）。
 */
export default function ToolRlPanel({ kind }: Props) {
  const r = TR_ROLLOUTS[kind];
  const c = trCounts(kind);
  const reward = trReward(kind);
  return (
    <div className="trp" data-trp={kind}>
      <p className="trp__task">{`${r.question}标准答案 ${r.gold}`}</p>
      <ul className="trp__rows">
        {r.segs.map((s, i) => {
          const n = trTokens(s.text).length;
          const tool = s.who === 'tool';
          return (
            <li key={i} className={`trp__row trp__row--${s.who}`} data-seg={i}>
              <span className="trp__who" data-hl={tool ? 'env' : undefined}>
                {tool ? r.tool : '策略'}
              </span>
              <span className="trp__text" data-hl={trIsCall(s) ? 'call' : undefined}>
                {s.text}
              </span>
              <span className={`trp__mask trp__mask--${tool ? 'off' : 'on'}`} data-hl={tool ? 'mask' : undefined}>
                {tool ? `${n} 个，掩掉` : `${n} 个，进 loss`}
              </span>
            </li>
          );
        })}
      </ul>
      <p className="trp__reward" data-hl="reward">
        {reward.text}
      </p>
      <p className="trp__count">
        {'进 loss '}
        <b data-v="policy">{String(c.policy)}</b>
        {' 个 token，掩掉 '}
        <b data-v="tool">{String(c.tool)}</b>
        {' 个'}
      </p>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/tool-use-rl.test.tsx`
Expected：`Tests  12 passed (12)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- ToolRlPanel（tool-use-rl 的 Compare 面板：三条示意的 rollout，每段是谁写的、几个 token、进不进 loss） ---------- */
.cmp:has(.trp) .cmp__panels { grid-auto-columns: minmax(0, 1fr); gap: 8px; }
.cmp:has(.trp) .cmp__arrow { display: none; }
.trp__task { margin: 6px 0 0; font-size: 0.7rem; line-height: 1.45; color: var(--text-2); }
.trp__rows { list-style: none; margin: 6px 0 0; padding: 0; display: grid; gap: 4px; }
/* 策略写的行是主色的实线框，工具返回的行是虚线框；左边是谁写的，右边是文本，掩码在第二行靠右 */
.trp__row { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 2px 6px; padding: 3px 5px; border-radius: 4px; font-size: 0.7rem; line-height: 1.45; }
.trp__row--policy { border: 1px solid var(--accent); }
.trp__row--tool { border: 1px dashed var(--viz-muted); }
.trp__who { font-weight: 700; color: var(--text-2); white-space: nowrap; border-radius: 3px; }
.trp__row--policy .trp__who { color: var(--accent); }
.trp__text { font-family: var(--font-mono); white-space: pre-wrap; overflow-wrap: anywhere; color: var(--text); border-radius: 3px; }
.trp__mask { grid-column: 2; justify-self: end; padding: 0 4px; border-radius: 3px; color: var(--text-2); white-space: nowrap; }
.trp__mask--on { color: var(--accent); background: var(--accent-soft); }
.trp__reward { margin: 6px 0 0; padding: 2px 4px; border-radius: 4px; font-size: 0.7rem; line-height: 1.45; color: var(--text); }
.trp__who[data-hl-on], .trp__text[data-hl-on], .trp__mask[data-hl-on], .trp__reward[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.trp__count { margin: 4px 0 0; font-size: 0.7rem; text-align: center; color: var(--text-2); }
.trp__count b { color: var(--accent); white-space: nowrap; }
```

策略写的行是主色的实线框、「进 loss」是主色字加主色的浅底，工具返回的行是灰色的虚线框、「掩掉」是灰色字。行是 HTML，高亮的样式写在 `[data-hl-on]` 上。没有新的文字和背景组合，`contrast.test.ts` 不用改。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/tool-use-rl.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/10b-logs/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 9 条改 `src/lib/tool-use-rl.ts`，第 10 到 13 条改 `src/components/viz/ToolRlPanel.tsx`：
1. `(s.who === 'policy' ? 1 : 0)` 改成 `1`（工具返回的 token 也进 loss）：`2 failed`
2. `const TOKEN = /<[^<>]+>|[A-Za-z0-9_]+|\S/gu;` 改成 `const TOKEN = /[A-Za-z0-9_]+|\S/gu;`（标签不再算一个 token）：`6 failed`
3. `/<(search|code)>/.test(seg.text)` 改成 `/<search>/.test(seg.text)`（代码调用不算工具调用）：`2 failed`
4. `.replace(/\b(a|an|the)\b/g, ' ')` 改成 `.replace(/\b(an|the)\b/g, ' ')`（不去掉冠词 a）：`1 failed`
5. `      left.set(w, c - 1);` 改成 `      left.set(w, c);`（重复的词被重复计数）：`1 failed`
6. `const r = trEm(ans, gold) === 1 ? 1 : -1;` 改成 `const r = 1;`（答错也给 +1）：`1 failed`
7. `return trNormalize(pred) === trNormalize(gold) ? 1 : 0;` 改成 `return trNormalize(pred).includes(trNormalize(gold)) ? 1 : 0;`（包含标准答案就算精确匹配）：`3 failed`
8. 删掉 ` ?? /\\boxed\{([^{}]*)\}/.exec(last)`（不认 \boxed{} 里的答案，ReTool 的面板渲染时就抛错）：`5 failed`
9. `tool: '模拟器',` 改成 `tool: '检索器',`（ZeroSearch 的文档写成来自检索器）：`2 failed`
10. `{tool ? r.tool : '策略'}` 改成 `{tool ? '策略' : r.tool}`（两种行的「谁写的」对调）：`2 failed`
11. `data-hl={tool ? 'mask' : undefined}` 改成 `data-hl={tool ? undefined : 'mask'}`（掩码的 key 挂到策略的行上）：`2 failed`
12. `data-hl={trIsCall(s) ? 'call' : undefined}` 改成 `data-hl={s.who === 'policy' ? 'call' : undefined}`（回答那一行也算工具调用）：`2 failed`
13. `tool ? 'off' : 'on'` 改成 `'on'`（工具返回的行也用进 loss 的样式）：`1 failed`

第 1、2、5、7 条在 Task 2 的 Python 一侧有对应的错误（工具返回的 token 进 loss、标签拆开、重复的词重复计数、包含就算匹配），那边的测试也抓得住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `ToolRlPanel`（tool-use-rl 的 Compare 面板，静态）：`<ToolRlPanel kind="search|retool|zero" />`。Search-R1、ReTool、ZeroSearch 各一条示意的 rollout：Search-R1 和 ZeroSearch 答同一道题（《呐喊》的作者生于哪一年，标准答案 1881），前者的文档来自检索器，后者来自模拟搜索引擎的模型；ReTool 写一段代码数 1 到 100 里能被 3 或 5 整除的数（47）。每行是一段文本，左边是谁写的（策略，或检索器、解释器、模拟器），右边是这段的 token 数和「进 loss」或「掩掉」；策略写的行是主色的实线框，工具返回的行是虚线框。最下面是奖励（精确匹配给 1；答对给 +1；F1 给 0.667，精确匹配会给 0）和进 loss、掩掉的 token 数（21 和 23、60 和 3、18 和 29）。分词规则（一个标签 1 个 token，连续的英文字母、数字或下划线 1 个，其余每个非空白字符 1 个）、规范化、精确匹配和 F1 在 `src/lib/tool-use-rl.ts`，和 `solutions/rl-gym/tool_use_rl.py` 一样。联动 key：`call`、`env`、`mask`、`reward`。行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `trp__` 一节；同一节用 `.cmp:has(.trp)` 去掉了面板之间的箭头。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  114 passed (114)`、`Tests  965 passed (965)`；pytest `747 passed`；`92 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`
Expected：`747 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1285 passed`、`11 skipped`（这个任务只加单元测试，面板还没有页面用）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/tool-use-rl.ts src/components/viz/ToolRlPanel.tsx | command grep -wE "POMDP|API|SWE|EM|QA|TIR|OOM|ID|EOS|FN|FP|RAG"`
Expected：没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/tool-use-rl.ts src/components/viz/ToolRlPanel.tsx tests/unit/tool-use-rl.test.tsx src/styles/viz.css README.md
git commit -m "feat: ToolRlPanel for tool-use-rl (three illustrative rollouts: Search-R1 and ZeroSearch answer the year the author of 《呐喊》 was born, the first with documents from a retriever and the second from a model simulating the search engine, and ReTool counts with code the numbers from 1 to 100 divisible by 3 or 5; each row says who wrote the segment, how many tokens it has and whether they enter the loss or are masked; the reward line follows each paper's rule, exact match 1, +1 for a right answer, and F1 0.667 where exact match would give 0; the token rule, the normalisation, exact match and F1 are the twins of tool_use_rl.py)"
```

---

### Task 2: tool-use-rl 知识点（NumPy 解法 + 页面 + E2E），rl-gym 模块的第五页；rl-env-interface 加一句指针，互为 related

**推荐模型：** standard（内容照抄；rl-env-interface 一句、README 两处按原文替换；改一个已有的 E2E 断言）

**Files:**
- Create: `solutions/rl-gym/tool_use_rl.py`、`solutions/rl-gym/test_tool_use_rl.py`、`src/content/topics/rl-gym/tool-use-rl.mdx`、`tests/e2e/tool-use-rl.spec.ts`
- Modify: `src/content/topics/rl-gym/rl-env-interface.mdx`（「直觉」一节最后一句拆成两句、`related`）、`tests/e2e/code-env-hacking.spec.ts`（最后一个测试只看模块页的前四个知识点）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 1 的 `ToolRlPanel`（默认导出，`kind` 是 `search`、`retool`、`zero`）和四个联动 key（`call`、`env`、`mask`、`reward`）；rl-env-interface 的页面标题「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」。
- Produces：
  - 页面 `rl-gym/tool-use-rl`：标题「工具调用 RL：Search-R1、ReTool 与检索结果的掩码」，`order: 5`，5 道题 `toolrl-compare`（对比）、`toolrl-search-r1`（概念）、`toolrl-mask`（概念）、`toolrl-call-reward`（开放）、`toolrl-sim-env`（开放）；`related: [rl-env-interface]`（Task 4 加 multi-turn-credit，Task 6 加 env-scaling）。
  - `toolrl-sim-env` 的追问答案最后一句「摘要没有给数字。」，Task 6 在它后面加一句指向 env-scaling。
  - rl-env-interface 的「多轮的 credit assignment 在本模块后面的页面讲。」，Task 4 换成标题。
  - `tool_use_rl.py`：区域外的 `TOKEN`、`ARTICLES`、`PUNCT`、`INVALID`、`tokenize(text)`；区域里的 `normalize_answer(s)`、`exact_match(pred, gold)`（返回 0 或 1）、`f1(pred, gold)`、`CALL`、`parse_turn(text)`（返回 `(kind, arg)`，`kind` 是 `search`、`answer` 或 `invalid`）、`FakeRetriever(docs)`、`rollout(turns, retriever, gold, max_turns=4)`（返回 `(segs, reward)`，`segs` 是 `(文本, 1 或 0)`）、`loss_mask(segs)`、`masked_pg_loss(logp, adv, mask)`。后面的任务不导入它。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-gym/test_tool_use_rl.py`：

```python
import numpy as np
import pytest

from tool_use_rl import (
    INVALID,
    FakeRetriever,
    exact_match,
    f1,
    loss_mask,
    masked_pg_loss,
    normalize_answer,
    parse_turn,
    rollout,
    tokenize,
)

# 和 src/lib/tool-use-rl.ts 的 TR_ROLLOUTS 一样：图里三个面板的每一段，1 是策略写的，0 是工具返回的
PANELS = {
    "search": [
        ("<think>先查作者</think><search>呐喊 作者</search>", 1),
        ("<information>《呐喊》是鲁迅的小说集。</information>", 0),
        ("<search>鲁迅 出生</search>", 1),
        ("<information>鲁迅生于 1881 年。</information>", 0),
        ("<answer>1881</answer>", 1),
    ],
    "retool": [
        ("<think>写代码数一下</think><code>print(len([n for n in range(1, 101) if n % 3 == 0 or n % 5 == 0]))</code>", 1),
        ("<interpreter>47</interpreter>", 0),
        ("<think>33 + 20 − 6 = 47，对得上</think>\\boxed{47}", 1),
    ],
    "zero": [
        ("<search>呐喊 作者</search>", 1),
        ("<information>《呐喊》是一部小说集。</information>", 0),
        ("<search>呐喊 作者 出生</search>", 1),
        ("<information>《呐喊》的作者鲁迅生于 1881 年。</information>", 0),
        ("<answer>1881 年</answer>", 1),
    ],
}
DOCS = {"呐喊 作者": "《呐喊》是鲁迅的小说集。", "鲁迅 出生": "鲁迅生于 1881 年。"}
SCRIPT = [text for text, who in PANELS["search"] if who == 1]


def test_tokens_follow_the_figure_rule_and_counts():
    assert tokenize("<search>呐喊 作者</search>") == ["<search>", "呐", "喊", "作", "者", "</search>"]
    assert tokenize("range(1, 101) if n_2") == ["range", "(", "1", ",", "101", ")", "if", "n_2"]
    counts = {k: [len(tokenize(t)) for t, _ in segs] for k, segs in PANELS.items()}
    assert counts == {"search": [12, 14, 6, 9, 3], "retool": [42, 3, 18], "zero": [6, 13, 8, 16, 4]}
    sums = {k: (int(loss_mask(s).sum()), int((1 - loss_mask(s)).sum())) for k, s in PANELS.items()}
    assert sums == {"search": (21, 23), "retool": (60, 3), "zero": (18, 29)}


def test_normalisation_exact_match_and_f1():
    assert normalize_answer("The  Answer, 1881!") == "answer 1881"
    assert normalize_answer("an apple a day") == "apple day"
    assert exact_match("Lu Xun.", "lu xun") == 1
    assert exact_match("1881 年", "1881") == 0
    assert f1("1881 年", "1881") == pytest.approx(2 / 3)
    assert f1("1881 1881", "1881") == pytest.approx(2 / 3)  # 重复的词只配上一次
    assert f1("1881", "1881 1881") == pytest.approx(2 / 3)
    assert f1("1881 1881", "1881 1881") == 1.0
    assert f1("1882", "1881") == 0.0
    assert f1("1881", "1881") == 1.0


def test_parse_turn_needs_one_closed_call_at_the_end():
    assert parse_turn("<think>先查作者</think><search>呐喊 作者</search>") == ("search", "呐喊 作者")
    assert parse_turn("<answer> 1881 </answer>\n") == ("answer", "1881")
    assert parse_turn("<search>鲁迅 出生") == ("invalid", "")  # 没闭合
    assert parse_turn("<search>鲁迅 出生</search><search>鲁迅") == ("invalid", "")  # 第二个没闭合
    assert parse_turn("<search>鲁迅<search>鲁迅 出生</search>") == ("invalid", "")  # 第一个没闭合
    assert parse_turn("<search>a</search><answer>b</answer>") == ("invalid", "")  # 两个调用
    assert parse_turn("<search>鲁迅 出生</answer>") == ("invalid", "")  # 标签对不上
    assert parse_turn("<search>鲁迅 出生</search> 然后再说") == ("invalid", "")  # 调用后面还有字
    assert parse_turn("我觉得是 1881") == ("invalid", "")


def test_rollout_rebuilds_the_search_panel_and_gets_the_reward():
    segs, reward = rollout(SCRIPT, FakeRetriever(DOCS), "1881")
    assert segs == PANELS["search"]
    assert reward == 1
    _, wrong = rollout(SCRIPT[:2] + ["<answer>1882</answer>"], FakeRetriever(DOCS), "1881")
    assert wrong == 0


def test_rollout_handles_misses_invalid_turns_and_the_turn_budget():
    segs, reward = rollout(["<search>鲁迅 生日</search>", "<search>鲁迅", "<answer>1881</answer>"], FakeRetriever(DOCS), "1881")
    assert segs[1] == ("<information>没有找到。</information>", 0)
    assert segs[3] == (f"<information>{INVALID}</information>", 0)
    assert reward == 1  # 格式不对的一轮只占预算，不结束 episode
    cut, r = rollout(SCRIPT, FakeRetriever(DOCS), "1881", max_turns=2)
    assert len(cut) == 4 and r == 0  # 第 3 轮的答案超出了预算
    none, r = rollout(SCRIPT[:2], FakeRetriever(DOCS), "1881")
    assert len(none) == 4 and r == 0  # 没给答案就结束


def test_masked_loss_has_no_gradient_on_retrieved_tokens():
    segs, reward = rollout(SCRIPT, FakeRetriever(DOCS), "1881")
    mask = loss_mask(segs)
    assert mask.tolist() == [1.0] * 12 + [0.0] * 14 + [1.0] * 6 + [0.0] * 9 + [1.0] * 3
    rng = np.random.default_rng(0)
    logp = -rng.uniform(0.1, 3.0, size=mask.size)
    adv = 0.75
    assert masked_pg_loss(logp, adv, mask) == pytest.approx(-adv * logp[mask == 1].mean())
    eps = 1e-6
    grad = np.array([(masked_pg_loss(logp + eps * np.eye(mask.size)[i], adv, mask) - masked_pg_loss(logp - eps * np.eye(mask.size)[i], adv, mask)) / (2 * eps) for i in range(mask.size)])
    assert np.allclose(grad[mask == 0], 0.0, atol=1e-9, rtol=0)
    assert np.allclose(grad[mask == 1], -adv / mask.sum(), atol=1e-6, rtol=0)
```

`PANELS` 是 Task 1 三个面板的同一份文本；token 数（21 和 23、60 和 3、18 和 29）和 F1 的 0.667 两边各锁一次。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-gym/test_tool_use_rl.py`
Expected：`ModuleNotFoundError: No module named 'tool_use_rl'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-gym/tool_use_rl.py`：

```python
"""工具调用 RL 的玩具：解析策略每一轮写的工具调用，调一个字典做的假检索器，把检索结果接回上下文，
构造 loss mask，算掩码以后的策略梯度 loss；奖励是规范化以后的精确匹配（另有 F1）。
分词规则和 src/lib/tool-use-rl.ts 一样：一个标签 1 个 token，连续的英文字母、数字或下划线 1 个，
其余每个非空白字符 1 个。"""
import re
import string
from collections import Counter

import numpy as np

TOKEN = re.compile(r"<[^<>]+>|[A-Za-z0-9_]+|\S")
ARTICLES = re.compile(r"\b(a|an|the)\b", re.ASCII)
PUNCT = set(string.punctuation)
INVALID = "格式不对：查询写在 <search> 里，答案写在 <answer> 里。"


def tokenize(text):
    return TOKEN.findall(text)


# @region:main
def normalize_answer(s):
    # @step:1 规范化：小写，去掉英文标点和冠词 a、an、the，空白合成一个空格
    s = "".join(ch for ch in s.lower() if ch not in PUNCT)
    return " ".join(ARTICLES.sub(" ", s).split())


def exact_match(pred, gold):
    return int(normalize_answer(pred) == normalize_answer(gold))


def f1(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    common = sum((Counter(p) & Counter(g)).values())  # 重复的词按次数算
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


CALL = re.compile(r"<(search|answer)>([^<>]*)</\1>")


def parse_turn(text):
    # @step:2 一轮要以一个完整的 <search>…</search> 或 <answer>…</answer> 结尾
    found = CALL.findall(text)
    opened = text.count("<search>") + text.count("<answer>")
    if len(found) != 1 or opened != 1:  # @hl:call
        return "invalid", ""
    kind, arg = found[0]
    if not text.rstrip().endswith(f"</{kind}>"):
        return "invalid", ""
    return kind, arg.strip()


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs

    def __call__(self, query):
        return self.docs.get(query, "没有找到。")


def rollout(turns, retriever, gold, max_turns=4):
    # @step:3 多轮 rollout：策略写一轮，环境执行工具调用，结果包在 <information> 里接回上下文
    segs = []  # (文本, 谁写的)：1 是策略写的，0 是环境写的
    for text in turns[:max_turns]:
        segs.append((text, 1))
        kind, arg = parse_turn(text)
        if kind == "answer":
            return segs, exact_match(arg, gold)  # @hl:reward
        obs = retriever(arg) if kind == "search" else INVALID  # @hl:env
        # 💡 格式不对的一轮也占一轮预算，环境回一句提示
        segs.append((f"<information>{obs}</information>", 0))
    # ⚠️ 轮数用完还没给答案：奖励 0
    return segs, 0


def loss_mask(segs):
    # @step:4 loss mask：策略写的 token 是 1，检索结果的 token 是 0
    return np.array([m for text, m in segs for _ in tokenize(text)], dtype=float)  # @hl:mask


def masked_pg_loss(logp, adv, mask):
    # @step:5 只在 mask 为 1 的 token 上求平均：检索结果的 log π 不进 loss，也就没有梯度
    return -(adv * logp * mask).sum() / mask.sum()
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-gym/test_tool_use_rl.py`
Expected：`6 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-gym/test_tool_use_rl.py`（在仓库根目录跑，CI 版本的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`6 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/rl-gym/test_tool_use_rl.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/rl-gym/tool_use_rl.py .superpowers/sdd/10b-logs/tool_use_rl.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. `        segs.append((text, 1))` 改成 `        segs.append((text, 0))`（策略写的 token 也掩掉）：`2 failed`
2. `            return segs, exact_match(arg, gold)  # @hl:reward` 改成 `            return segs[:-1], exact_match(arg, gold)  # @hl:reward`（最后一轮的答案不在轨迹里，也就不进 loss）：`2 failed`
3. `        segs.append((f"<information>{obs}</information>", 0))` 改成 `        segs.append((f"<information>{obs}</information>", 1))`（检索结果进 loss）：`3 failed`
4. `    if len(found) != 1 or opened != 1:  # @hl:call` 改成 `    if len(found) != 1:  # @hl:call`（第二个没闭合的标签不算错）：`1 failed`
5. 删掉 `    if not text.rstrip().endswith(f"</{kind}>"):` 和下一行 `        return "invalid", ""`（调用后面还有字也接受）：`1 failed`
6. `    for text in turns[:max_turns]:` 改成 `    for text in turns:`（不管轮数上限）：`1 failed`
7. `        obs = retriever(arg) if kind == "search" else INVALID  # @hl:env` 改成 `        obs = retriever(arg)  # @hl:env`（格式不对的一轮也拿去检索）：`1 failed`
8. `    return -(adv * logp * mask).sum() / mask.sum()` 改成 `    return -(adv * logp * mask).sum() / len(mask)`（分母数了所有 token）：`1 failed`
9. `    return -(adv * logp * mask).sum() / mask.sum()` 改成 `    return -(adv * logp).sum() / mask.sum()`（loss 里不乘 mask）：`1 failed`
10. `    return " ".join(ARTICLES.sub(" ", s).split())` 改成 `    return " ".join(s.split())`（不去掉冠词）：`1 failed`
11. `    common = sum((Counter(p) & Counter(g)).values())  # 重复的词按次数算` 改成 `    common = len(set(p) & set(g))`（重复的词只算一次）：`1 failed`
12. `    return int(normalize_answer(pred) == normalize_answer(gold))` 改成 `    return int(normalize_answer(gold) in normalize_answer(pred))`（包含标准答案就算匹配）：`1 failed`
13. `TOKEN = re.compile(r"<[^<>]+>|[A-Za-z0-9_]+|\S")` 改成 `TOKEN = re.compile(r"[A-Za-z0-9_]+|\S")`（标签被拆成几个 token）：`2 failed`

第 1 到 3 条是「掩错了 token」，第 4 到 7 条是「动作解析和轮数预算」，第 8、9 条是「loss 的分母和掩码」，第 10 到 12 条是「答案的规范化和匹配」。第 3、11、12、13 条和 Task 1 的第 1、5、7、2 条是同一类错误，两边的测试都抓得住。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/tool-use-rl.spec.ts`：

```ts
import { expect, test, type Locator } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/tool-use-rl/';
const CODE = 'figure.ac';
const LINES = {
  call: 'if len(found) != 1 or opened != 1:',
  env: 'obs = retriever(arg) if kind == "search" else INVALID',
  mask: 'return np.array([m for text, m in segs for _ in tokenize(text)], dtype=float)',
  reward: 'return segs, exact_match(arg, gold)',
} as const;
const panel = (page: import('@playwright/test').Page, kind: string) => page.locator(`.trp[data-trp="${kind}"]`);

test('three rollouts: who wrote each segment, its tokens and mask, and each paper’s reward', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  await expect(page.locator('.cmp__panel')).toHaveCount(3);
  await expect(page.locator('.cmp__name')).toHaveText(['Search-R1', 'ReTool', 'ZeroSearch']);
  await expect(page.locator('.cmp__arrow:visible')).toHaveCount(0);

  const search = panel(page, 'search');
  await expect(search.locator('.trp__who')).toHaveText(['策略', '检索器', '策略', '检索器', '策略']);
  await expect(search.locator('.trp__mask')).toHaveText(['12 个，进 loss', '14 个，掩掉', '6 个，进 loss', '9 个，掩掉', '3 个，进 loss']);
  await expect(search.locator('.trp__reward')).toHaveText('精确匹配：1881 和 1881，奖励 1');
  await expect(search.locator('[data-v]')).toHaveText(['21', '23']);

  const retool = panel(page, 'retool');
  await expect(retool.locator('.trp__who')).toHaveText(['策略', '解释器', '策略']);
  await expect(retool.locator('.trp__row--tool .trp__text')).toHaveText('<interpreter>47</interpreter>');
  await expect(retool.locator('.trp__reward')).toHaveText('答案 47，答对，奖励 +1（答错是 −1）');
  await expect(retool.locator('[data-v]')).toHaveText(['60', '3']);

  const zero = panel(page, 'zero');
  await expect(zero.locator('.trp__who')).toHaveText(['策略', '模拟器', '策略', '模拟器', '策略']);
  await expect(zero.locator('.trp__reward')).toHaveText('F1：「1881 年」对「1881」，奖励 0.667（精确匹配给 0）');
  await expect(zero.locator('[data-v]')).toHaveText(['18', '29']);
  await expect(page.locator('.cmp__table tbody th')).toHaveText(['Search-R1', 'ReTool', 'ZeroSearch']);
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its parts of the panels and its column of the table', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [key, n] of [
    // 「工具」的表头和 3 格 + 五段带工具调用的文本（2 + 1 + 2）+ 代码一行
    ['call', 10],
    // 「环境」的表头和 3 格 + 五行工具返回的「谁写的」+ 代码一行
    ['env', 10],
    // 「掩码」的表头和 3 格 + 五行工具返回的「掩掉」+ 代码一行
    ['mask', 10],
    // 「奖励」的表头和 3 格 + 三个面板的奖励行 + 代码一行
    ['reward', 8],
  ] as const) {
    await page.goto(URL);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('pointing at a part of a panel or a cell of the table lights the same key and its line of code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key, n] of [
    ['.trp[data-trp="retool"] .trp__text[data-hl="call"]', 'call', 10],
    ['.trp[data-trp="zero"] .trp__who[data-hl="env"]', 'env', 10],
    ['.trp[data-trp="search"] .trp__mask[data-hl="mask"]', 'mask', 10],
    ['.cmp__table td[data-hl="reward"]', 'reward', 8],
  ] as const) {
    await page.goto(URL);
    const t = page.locator(target).first();
    await t.scrollIntoViewIfNeeded();
    await point(t, mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the policy’s rows and the answer rows light nothing, and the code is the parser, the rollout, the mask and the loss', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.trp__row--policy .trp__who[data-hl], .trp__row--policy .trp__mask[data-hl]')).toHaveCount(0);
  await expect(page.locator('.trp__row--tool .trp__text[data-hl]')).toHaveCount(0);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/tool_use_rl.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def normalize_answer(s):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页');
});

test('policy rows keep the accent colour and tool rows the muted dashed frame, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'color' | 'backgroundColor' | 'borderTopColor' | 'borderTopStyle') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const on = page.locator('.trp__mask--on').first();
  expect(await style(on, 'color')).toBe(await tokenColor(page, '--accent'));
  expect(await style(on, 'backgroundColor')).toBe(await tokenColor(page, '--accent-soft'));
  expect(await style(page.locator('.trp__row--policy').first(), 'borderTopColor')).toBe(await tokenColor(page, '--accent'));
  const tool = page.locator('.trp__row--tool').first();
  expect(await style(tool, 'borderTopColor')).toBe(await tokenColor(page, '--viz-muted'));
  expect(await style(tool, 'borderTopStyle')).toBe('dashed');
  expect(await style(page.locator('.trp__mask--off').first(), 'color')).toBe(await tokenColor(page, '--text-2'));
});

test('the panels fit, no text sticks out of its row, and each panel note stays on one line', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
  const over = await page.locator('.trp__row').evaluateAll((rows) =>
    rows.flatMap((r) => [...r.children].filter((c) => c.getBoundingClientRect().right > r.getBoundingClientRect().right + 0.5).map((c) => c.textContent)),
  );
  expect(over).toEqual([]);
  // 说明的行数按 Range 的矩形数不同的 top，不用元素高度（含 padding）
  const lines = await page.locator('.cmp__note').evaluateAll((ns) =>
    ns.map((n) => {
      const r = document.createRange();
      r.selectNodeContents(n);
      return new Set([...r.getClientRects()].map((x) => Math.round(x.top))).size;
    }),
  );
  expect(lines).toEqual([1, 1, 1]);
});

test('rl-env-interface points here and lists it as related, and tool-use-rl is the fifth page of rl-gym', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#related a[href$="rl-gym/rl-env-interface/"]')).toHaveCount(1);
  await page.goto('rl-gym/rl-env-interface/');
  await expect(page.locator('.article')).toContainText('工具调用 RL 的具体做法见「工具调用 RL：Search-R1、ReTool 与检索结果的掩码」那一页。');
  await expect(page.locator('#related a[href$="rl-gym/tool-use-rl/"]')).toHaveCount(1);
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 5)).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping', 'code-env-hacking', 'tool-use-rl']);
  await expect(page.locator('article[data-topic="tool-use-rl"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 1 的结构数：维度表一列是表头和 3 格共 4 个，面板里带这个 key 的段各算一个，代码一行。`call` 是 4 + 带工具调用的段 5 个（Search-R1 两段、ReTool 一段、ZeroSearch 两段）+ 1 = 10；`env` 和 `mask` 都是 4 + 工具返回的行 5 个 + 1 = 10；`reward` 是 4 + 三个面板各一行 + 1 = 8。「放得下」那条测试还查每个面板的说明（`.cmp__note`）在 1280 和 390 下都是一行：行数按 Range 的矩形数不同的 top，不用元素高度。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改 rl-env-interface 之前跑。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/tool-use-rl.spec.ts`
Expected：`92 page(s) built`；`14 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-gym/tool-use-rl.mdx`：

```mdx
---
title: 工具调用 RL：Search-R1、ReTool 与检索结果的掩码
module: rl-gym
order: 5
summary: 工具调用 RL 让模型在推理中间调用搜索或代码解释器，工具的输出接回上下文，奖励一般只看最终答案。Search-R1 不做 SFT，用真实的检索器和精确匹配直接 RL；ReTool 先用代码增强的长推理数据做 SFT，再在真实的代码沙箱里 RL；ZeroSearch 用微调过的 LLM 模拟搜索引擎，奖励改成 F1。三者都把工具返回的 token 掩掉，只在策略写的 token 上算 loss。调用的次数一般不直接进奖励：奖励调用会被多调，惩罚调用会让模型不调
keyPoints:
  - 'Search-R1（2503.09516）让模型在 `<search>` 和 `</search>` 之间写查询，检索器（`E5` 在 2018 年的维基百科上取前 3 段）把结果包在 `<information>` 里接回上下文，`<answer>` 里是答案。奖励只有答案的精确匹配，不加格式奖励，也不做 SFT，在基座或指令模型上直接 RL（默认 PPO，也试了 GRPO）'
  - 'ReTool（2504.11536）先用合成的代码增强的长推理轨迹做冷启动 SFT，再用 PPO 做多轮实时执行代码的 RL：`<code>` 里的代码交给沙箱执行，结果或报错填进 `<interpreter>`，这部分不进 loss。奖励答对 +1、答错 −1，不看代码能不能执行。§1：`Qwen2.5-32B-Instruct` 训练 400 步在 `AIME 2024` 上 67.0%，纯文本 RL 的基线训练 1080 步是 40.0%'
  - 'ZeroSearch（2505.04588）用一个做过轻量 SFT 的 LLM 当检索模块，提示里改几个词就能让它写有用的或带噪声的文档，训练中按课程逐步提高噪声文档的比例；§3.5 说精确匹配当奖励时策略倾向于写很长的答案，所以改用 F1。摘要说 3B 的检索模块就有效，7B 的和真实搜索引擎相当，14B 的超过它'
  - '工具返回的 token 不是策略采样的，要从 loss 里掩掉（一般的机制见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页）。检索结果尤其要掩：它往往比策略自己写的还长（本页图里 Search-R1 那条 rollout 是 23 个对 21 个），又来自外部，策略生成它的概率很低，不掩时梯度的大头落在不是策略写的文字上'
  - '调用的次数一般不直接进奖励：按次数加分会被多调、乱调，按次数扣分会让模型干脆不调。三篇的奖励都只看结果，成本靠轮数上限来管（Search-R1 附录 B 的动作预算是 4）；格式不对、工具报错都要有确定的处理，报错原样返回让模型自己改'
stats:
  - { value: "67.0% / 40.0%", label: "ReTool §1：Qwen2.5-32B-Instruct 在 AIME 2024 上，ReTool 训练 400 步，纯文本 RL 的基线训练 1080 步" }
  - { value: "0.431 / 0.343", label: "Search-R1 v5 表 4：Qwen2.5-7B 的基座模型、PPO，掩掉和不掩检索结果的 token 时，七个问答数据集的平均精确匹配" }
  - { value: "85% / 78%", label: "2510.24126 的摘要：作者用新加坡法院判决自建的法律文档检索基准上，RL 训练的 14B 模型对前沿模型的准确率；表 1 里 78% 是 Gemini 2.5 Pro，o3 是 81%" }
questions:
  - id: toolrl-compare
    type: 对比
    q: 对照本页「图示」一节，Search-R1、ReTool 和 ZeroSearch 在工具、环境、冷启动、奖励、掩码和代表结果上有什么不同？
    a: |
      - **工具和环境。** Search-R1 和 ZeroSearch 都是搜索：查询写在 `<search>` 里，文档包在 `<information>` 里接回来。Search-R1 的文档来自真实的检索器（`E5` 在 2018 年的维基百科快照上取前 3 段，v5 §4.3）。ZeroSearch 的文档由一个模拟搜索引擎的 LLM 写（默认是微调过的 `Qwen-2.5-14B-Instruct`），提示里改几个词就能让它写有用的或带噪声的文档（§3.3）。ReTool 的工具是代码解释器：`<code>` 里的代码交给异步的沙箱池执行，结果或报错填进 `<interpreter>`（§2.3）。
      - **冷启动。** Search-R1 不做 SFT，在基座或指令模型上直接 RL，v5 §4.4 说两种都有效。ZeroSearch 的策略也不做 SFT（§1 说不需要单独的监督热身），但模拟器先做一次轻量的 SFT（摘要）。ReTool 先用合成的代码增强长推理轨迹做冷启动 SFT（§2.1）；表 1 里只做冷启动时 `AIME 2024` 是 40.9%。
      - **奖励。** 三者都只看最终答案。Search-R1 是精确匹配，不加格式奖励（v5 §3.4）。ReTool 答对 +1、答错 −1，不看代码能不能执行（§2.3.1）。ZeroSearch 发现用精确匹配当奖励时策略倾向于写很长的答案，改用 F1（§3.5）；图里「1881 年」对「1881」拿 0.667，精确匹配会给 0。
      - **掩码。** 三者都把工具返回的 token 从 loss 里掩掉：Search-R1 掩检索结果（v5 §3.1，KL 项也掩），ReTool 掩解释器的输出（§2.3.2），ZeroSearch 掩文档（§3.6）。图里 Search-R1 那条 rollout 有 23 个 token 来自检索器，比策略自己写的 21 个还多。
      - **RL 算法。** Search-R1 默认 PPO，§5.1 说 GRPO 收敛更快，但训久了可能 reward 崩掉，PPO 更稳，两者最后的训练 reward 差不多。ReTool 用 PPO。ZeroSearch 默认 REINFORCE，也试了 PPO 和 GRPO（表 5，`Qwen-2.5-3B-Base` 上平均 34.47、32.67、33.17）。
      - **代表结果。** Search-R1 v5 论文第一页的摘要和 §4.4：同样的设定下，相对几种检索增强的基线平均提高 24%（`Qwen2.5-7B`）和 20%（`Qwen2.5-3B`）；arXiv 摘要页写的 41% 是对普通的检索增强算的。ReTool：`Qwen2.5-32B-Instruct` 训练 400 步在 `AIME 2024` 上 67.0%，纯文本 RL 的基线训练 1080 步是 40.0%（§1）；换成 `DeepSeek-R1-Distill-Qwen-32B` 做底座是 72.5%（表 1）。ZeroSearch 的摘要：3B 的检索模块就有效，7B 的和真实搜索引擎相当，14B 的超过它（§4.3 的真实搜索引擎是经 SerpAPI 调的 Google 搜索）。
  - id: toolrl-search-r1
    type: 概念
    q: Search-R1 的 rollout 和训练是怎样的？奖励是什么，为什么不加格式奖励？
    a: |
      - **rollout。** 提示模板要求模型先在 `<think>` 里推理，需要外部知识时在 `<search>` 和 `</search>` 之间写查询。生成停在 `</search>`，环境拿查询去检索，把前 3 段文档包在 `<information>` 和 `</information>` 里接到上下文后面，模型接着写，直到它在 `<answer>` 里给出答案，或者动作用完（v5 附录 B 的动作预算是 4）。
      - **数据。** 训练集是 `NQ` 和 `HotpotQA` 的训练集合在一起；在这两个上测的是同分布，在 `TriviaQA`、`PopQA`、`2WikiMultiHopQA`、`Musique`、`Bamboogle` 上测的是分布外（v5 §4.1）。
      - **奖励。** 只有结果奖励：抽出 `<answer>` 里的答案，和标准答案做精确匹配，对是 1、错是 0（v5 §3.4）。没有格式奖励，§3.4 给的理由是训出来的模型已经很守格式；也没有神经网络的奖励模型。精确匹配之前要规范化（小写，去掉标点和冠词，合并空白，本页「手撕」一节的 `normalize_answer`）。
      - **算法。** 默认 PPO（附录 B：GAE 的 $\gamma = 1$、$\lambda = 1$），也试了 GRPO（每题 5 个回答）。检索结果的 token 不进 loss，KL 项也掩掉（§3.1）。
      - **底座。** 不做 SFT：`Qwen2.5-3B`、`Qwen2.5-7B` 的基座和指令模型都直接 RL，§4.4 说两种都有效，是 `DeepSeek-R1-Zero` 那样只用结果奖励的 RL。

      **追问：准确率提高了，模型就学会用检索了吗？** 2026 年的 2610.23148（10 位作者，只看了摘要）说，Search-R1 在七个问答基准上都提高了准确率，但在 `Bamboogle` 上，答对的回答里有检索到的证据支持的比例从 84.0% 降到 42.9%（摘要没说 84.0% 是在哪个模型上量的）。摘要说，它的 `GCA` 按证据给搜索和回答分开记功：找到证据的搜索从不受罚，答错时回答比找到证据的那次搜索受罚更多，绕开能检索到的证据而答对的回答记功更少；这一项最多占每个 token 优势的 10%，不会盖过结果奖励。不加额外的模型、rollout 或训练阶段，平均精确匹配比 Search-R1 高 5.7（`Qwen2.5-3B`）和 6.3 个点（`Qwen3-30B-A3B`），有证据支持的比例从 76.9% 提到 93.4%（摘要没说是哪个基准和模型）。
  - id: toolrl-mask
    type: 概念
    q: 工具返回的 token 为什么要掩掉？检索结果和代码解释器的输出各有什么特别的地方？
    a: |
      - **一般的道理。** 它们不是策略采样的：对它们算 $\nabla \log \pi$，等于让策略学着自己写出工具的输出，概率比 $\pi_\theta / \pi_\text{old}$ 对它们也没有意义。掩的是 loss，不是 attention，它们照样留在上下文里。细节、容易错的地方和 Search-R1 掩与不掩的对比，见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页。
      - **检索结果长。** 一次检索取前 3 段文档（Search-R1 v5 附录 B 给检索内容留了 500 个 token），往往比策略自己写的还长；本页图里 Search-R1 那条 rollout 有 23 个 token 来自检索器，策略写的是 21 个。按 token 平均 loss 时不掩，一大半权重落在不是策略写的文字上。
      - **不在策略的分布里。** 文档来自外部语料，策略自己写出它的概率很低，$\log \pi$ 很负，对它们求梯度就是在学着模仿语料，和怎样查、怎样用无关。优势为正时还在教模型自己编检索结果：不调检索器也能写出像样的 `<information>`。
      - **解释器的输出。** 输出由代码决定，策略要学的是写对代码、读懂输出，不是预测输出。ReTool §2.3.2 把 `<interpreter>` 里的内容掩掉；不掩就是在教模型不经执行、直接写出一个结果。
      - **模拟的文档也一样。** ZeroSearch 的文档是模拟器写的，对策略来说仍然是环境的观测，§3.6 只在模型自己的输出上算梯度。
  - id: toolrl-call-reward
    type: 开放
    q: 工具调用的次数该不该进奖励？格式错误和工具报错怎样处理？
    a: |
      - **不直接奖励调用。** 按调用次数加分，策略会多调、乱调（换个说法再查一遍也算一次）；按次数扣分，策略会干脆不调，只靠参数里的知识答。Search-R1、ReTool、ZeroSearch 的奖励都只看最终答案，ReTool §2.3.1 明说不看代码能不能执行。
      - **用预算代替惩罚。** 设一个轮数上限（Search-R1 v5 附录 B 的动作预算是 4），用完还没答就截断、奖励 0；调用的成本自然进了结果。上限本身会影响学到什么：2510.24126 §4.3 里只许 2 轮的训练几乎没有进展，停在起始的 10% 到 15% 附近，作者归因于 GRPO 需要答对的样本；它的摘要说训练和测试时允许的轮数多，结果更好。
      - **要的是该调时调。** 简单的题不调更快，难题要多调。调用次数、答对的题里调用的比例可以当监控指标，不进奖励；如果一定要省调用，只在答对的回答上扣一点成本，答错的不扣，「不调」才不会变成最省事的选择。
      - **格式错误。** 标签没闭合、一轮里有两个调用、调用后面还有字，都当无效动作。本页「手撕」一节的环境回一条提示、占用一轮预算；也可以直接结束 episode、给 0。Search-R1 不加格式奖励，靠结果奖励逼出格式（v5 §3.4）。
      - **工具报错。** 代码报错时把错误信息原样放进 `<interpreter>`（ReTool §2.3.1：填进去的是成功的结果或报错信息），让模型自己改；ReTool §3.3 说模型学会了修改跑不通的代码，训练数据里并没有专门的自我纠错。检索没结果时返回一句提示（本页的假检索器返回「没有找到。」）。超时也按报错处理，不能让一条 rollout 卡住一整批。
  - id: toolrl-sim-env
    type: 开放
    q: 真实的搜索引擎太贵或不稳定时，工具调用 RL 怎样训？
    a: |
      - **问题在哪。** 一步 RL 有几百个 prompt，每个几条 rollout，每条几次搜索，商业搜索接口的费用和限流都是问题；网页结果随时间变，同一条轨迹复现不出来，奖励就带上和策略无关的噪声；文档的质量也控制不了。
      - **本地语料。** Search-R1 用 2018 年的维基百科快照加 `E5` 检索器（v5 §4.3），便宜、确定、可复现；代价是知识停在快照那一年，和真实网页的分布也不同。
      - **用模型模拟。** ZeroSearch 让一个做过轻量 SFT 的 LLM 根据查询写文档（摘要），提示里改几个词就能写有用的或带噪声的文档（§3.3），训练中按课程把噪声文档的比例从小调大（§3.4 式 1）。摘要说 3B 的模拟器就有效，7B 的和真实搜索引擎相当，14B 的超过它。代价是模拟器可能写出看似可信但错的文档，策略学到的是模拟器的分布，评测时要换回真实的搜索。
      - **缓存。** 同一个查询的结果缓存下来，重复的查询直接取，结果也就固定了。
      - **合成和真实环境一起用。** Kimi K2（2507.20534）的摘要说，后训练里有一个大规模的 agentic 数据合成流水线和一个联合的 RL 阶段，模型在真实和合成的环境里交互来提升能力；§1 说它的 RL 把可验证奖励和让模型自己按评分清单打分的奖励结合起来。

      **追问：工具环境能不能自动造出来？** 2026 年的 2607.15660（8 位作者，只看了摘要）说，`ToolVerse` 从将近 400 个真实的 `MCP`（Model Context Protocol）服务、约 4500 个工具自动搭出可执行的训练环境，按工具之间的依赖图生成长程任务，还提出了一个按轮算相对优势的算法；摘要没有给数字。
related: [rl-env-interface]
papers:
  - { title: "Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning", arxiv: "2503.09516", year: 2025 }
  - { title: "ReTool: Reinforcement Learning for Strategic Tool Use in LLMs", arxiv: "2504.11536", year: 2025 }
  - { title: "ZeroSearch: Incentivize the Search Capability of LLMs without Searching", arxiv: "2505.04588", year: 2025 }
  - { title: "Kimi K2: Open Agentic Intelligence", arxiv: "2507.20534", year: 2025 }
  - { title: "Reinforcement Learning for Long-Horizon Multi-Turn Search Agents", arxiv: "2510.24126", year: 2025 }
  - { title: "ToolVerse: Unlocking Massive Environments and Long-Horizon Tasks for Agentic Reinforcement Learning", arxiv: "2607.15660", year: 2026 }
  - { title: "Grounded Credit Assignment in Reinforcement Learning for Multi-Turn Search Agents", arxiv: "2610.23148", year: 2026 }
reviewed: false
updated: 2026-12-18
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import ToolRlPanel from '@/components/viz/ToolRlPanel';

## 直觉

单轮的 RL 里，模型只能用参数里的知识答题。工具调用 RL 让它在推理中间停下来调用工具：写一个搜索查询，或者写一段代码，环境执行它，把结果接回上下文，模型读了结果接着写。一个回答于是变成多轮的交互（接口见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页）。奖励一般仍然只看最终答案，模型自己学什么时候调、怎样写查询、怎样用返回的结果。

<mark>工具调用 RL 的 rollout 是策略写的 token 和工具返回的 token 交替拼起来的一串，只有策略写的进 loss。奖励只看最终答案时，什么时候调、调几次全靠模型自己学，调用的成本交给轮数上限。</mark>

三篇代表性的工作各换了一个环节：Search-R1 用真实的检索器、不做 SFT；ReTool 换成代码解释器，并先做冷启动 SFT；ZeroSearch 把检索器换成一个模拟搜索引擎的 LLM，省掉真实搜索的费用。

## 图示

<Compare
  label="三条示意的 rollout：Search-R1 和 ZeroSearch 答同一道题，一个的文档来自检索器、一个来自模拟器；ReTool 写代码数数"
  legend={[{ tone: 'accent', label: '策略写的段，进 loss' }]}
  legendNote="虚线框是工具返回的段，掩掉；每行右边是这段的 token 数"
  corner="方法"
  columns={[
    { label: '工具', hl: 'call' },
    { label: '环境', hl: 'env' },
    { label: '冷启动' },
    { label: '奖励', hl: 'reward' },
    { label: '掩码', hl: 'mask' },
    { label: '代表结果' },
  ]}
  rows={[
    { name: 'Search-R1', cells: ['搜索', '维基百科检索器', '不做 SFT', '精确匹配', '检索结果', '平均高 24%'] },
    { name: 'ReTool', cells: ['代码解释器', '异步的沙箱池', '先做 SFT', '+1 或 −1', '解释器输出', 'AIME 2024 67.0%'] },
    { name: 'ZeroSearch', cells: ['搜索', 'LLM 模拟', '策略不做', 'F1', '模拟的文档', '14B 超过真搜索'] },
  ]}
  mobile="stack"
>
  <ComparePanel name="Search-R1" note="真实的检索器，精确匹配">
    <ToolRlPanel kind="search" />
  </ComparePanel>
  <ComparePanel name="ReTool" note="代码解释器，先做冷启动">
    <ToolRlPanel kind="retool" />
  </ComparePanel>
  <ComparePanel name="ZeroSearch" note="模型模拟搜索，F1 奖励">
    <ToolRlPanel kind="zero" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到一段带工具调用的文本、工具返回那一行的「谁写的」或「掩掉」、或者奖励那一行上（手机上点一下），三个面板里同一类的部分、维度表里对应的一列和「手撕」里对应的一行一起高亮。

示意：三条 rollout 是本页写的，标签照各自论文的模板（ReTool 的答案写在 `\boxed{}` 里）。每行右边的 token 数按本页的规则数：一个标签算 1 个 token，连续的英文字母、数字或下划线算 1 个，其余每个非空白字符算 1 个，和 `tool_use_rl.py` 的 `tokenize` 一样，不是哪个真实分词器的数。奖励按各自论文的规则算：精确匹配和 F1 都先规范化，ReTool 的 +1 和 −1 只看答案。维度表的代表结果是各自摘要或正文里的数，设定见本页「面试追问」一节里对比这三种方法的那道题。

  </Fragment>
</Compare>

## 推导

**掩码以后的策略梯度。** 把一条 rollout 看成一串 token $x_1, \dots, x_K$，$m_k$ 是第 $k$ 个 token 的 loss mask（策略写的是 1，工具返回的是 0），$\hat A_k$ 是它的优势，$M = \sum_k m_k$ 是策略写的 token 数。按 token 平均的策略梯度 loss 是

$$
L(\theta) = -\frac{1}{M} \sum_{k=1}^{K} m_k\, \hat A_k \log \pi_\theta(x_k \mid x_{<k})
$$

$m_k = 0$ 的 token 对 $L$ 的偏导是 0，它们只出现在后面 token 的条件 $x_{<k}$ 里。策略梯度里求和的是策略采样出来的动作的 $\nabla \log \pi_\theta$（见「策略梯度定理与 REINFORCE」那一页）；工具返回的 token 是环境给的观测，不是动作，掩掉它们就是只对动作求和。分母 $M$ 只数 $m_k = 1$ 的 token；把分母换成 $K$，检索结果越长、策略写的 token 的权重越小。

**精确匹配和 F1。** 两者都先把答案和标准答案规范化（小写，去掉标点和冠词，合并空白），再按空格切成词。精确匹配是两串完全相同记 1、否则记 0。F1 数两边共有的词 $c$（重复的词按次数配对），预测有 $n_p$ 个词、标准答案有 $n_g$ 个：

$$
P = \frac{c}{n_p}, \quad R = \frac{c}{n_g}, \quad F_1 = \frac{2PR}{P + R}
$$

图里 ZeroSearch 的答案「1881 年」是两个词、和标准答案共有一个，$P = 1/2$、$R = 1$，$F_1 = 2/3$。和精确匹配比，F1 给部分分：标准答案是一个词时，答案多写一个词，奖励从 1 降到 2/3，而不是直接变成 0；多写的词越多，$P$ 越小。ZeroSearch §3.5 说，用精确匹配当奖励时常常被钻，策略倾向于写很长的答案，所以改用 F1。

**ZeroSearch 的课程。** 第 $i$ 步生成噪声文档的概率 $p_i$ 从起点 $p_s$ 涨到终点 $p_e$，$m$ 是总步数，$b$ 是指数的底（默认 4，§3.4 式 1）：

$$
p_i = p_s + \frac{b^{i/m} - 1}{b - 1}\,(p_e - p_s)
$$

$b > 1$ 时前期涨得慢、后期涨得快：先让策略在干净的文档上学会用检索，再逐渐加难。

<Callout type="warn">
工具返回的 token 留在上下文里，只是不进 loss；最后一轮的答案要进 loss。格式不对的一轮、没结果的检索和工具报错都要返回确定的观测，轮数用完时按截断给奖励，不能让一条 rollout 卡住。
</Callout>

## 手撕

Python 加 NumPy：`parse_turn` 解析一轮回答，要以一个完整的 `<search>…</search>` 或 `<answer>…</answer>` 结尾，否则是无效动作；`rollout` 按脚本化的策略逐轮执行，调一个字典做的假检索器 `FakeRetriever`，把结果包在 `<information>` 里接回上下文，格式不对的一轮回一条提示，轮数用完还没答就给 0；`loss_mask` 给策略写的 token 记 1、检索结果记 0；`masked_pg_loss` 只在 mask 为 1 的 token 上求平均。`normalize_answer`、`exact_match` 和 `f1` 是奖励。分词函数 `tokenize` 也在 `tool_use_rl.py` 里，本页「手撕」一节没有列出，规则和图里一样。测试检查图里三个面板的 token 数和掩码、`rollout` 重建出 Search-R1 那个面板的五段并拿到 1、没闭合或两个调用的一轮是无效动作、轮数上限截断以后奖励 0、规范化和 F1 的几个例子，以及数值梯度在检索结果的 token 上是 0、在策略写的 token 上是 $-\hat A / M$（$M$ 是策略写的 token 数）。

<AnnotatedCode src="rl-gym/tool_use_rl.py" region="main" />
```

数字的出处都写在句子里：Search-R1 用 v5（2503.09516v5）的节号和表号，ReTool、ZeroSearch 用 v1。图里三条 rollout 是示意，图注写了；Search-R1 的「平均高 24%」是论文第一页的摘要和 §4.4 对几种检索增强的基线算的，arXiv 摘要页写的 41% 是对普通的检索增强算的，答案里两个都说了。2026 年 6 月以后的两篇（ToolVerse 2607.15660、GCA 2610.23148）只出现在「追问」的答案里，写作「2026 年的 …（N 位作者，只看了摘要）」。

- [ ] **Step 9: rl-env-interface 的一句、已有的 E2E 和 README**

`src/content/topics/rl-gym/rl-env-interface.mdx`，「直觉」一节末尾、「图示」之前的一句拆成两句，前一句指向新页：

原文：

```markdown
工具调用 RL 的具体做法和多轮的 credit assignment 在本模块后面的页面讲。
```

改成：

```markdown
工具调用 RL 的具体做法见「工具调用 RL：Search-R1、ReTool 与检索结果的掩码」那一页。多轮的 credit assignment 在本模块后面的页面讲。
```

`src/content/topics/rl-gym/rl-env-interface.mdx`，`related` 加上新页：

原文：

```yaml
related: [mdp-bellman, code-env-hacking]
```

改成：

```yaml
related: [mdp-bellman, code-env-hacking, tool-use-rl]
```

`tests/e2e/code-env-hacking.spec.ts`，最后一个测试只看模块页的前四个知识点（后面多了本计划的三页）：

原文：

```ts
  expect(ids).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping', 'code-env-hacking']);
```

改成：

```ts
  expect(ids.slice(0, 4)).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping', 'code-env-hacking']);
```

`README.md`，联动 key 的清单，接在 code-env-hacking 后面：

原文：

```markdown
；mlp-backprop 的计算图节点
```

改成：

```markdown
；tool-use-rl 的 `call`（带工具调用的段、维度表「工具」一列和 `tool_use_rl.py` 的 `parse_turn` 里判断无效动作的一行）、`env`（工具返回的行左边写着是谁返回的一格、「环境」一列和 `rollout` 里调检索器的一行）、`mask`（工具返回的行右边的「掩掉」、「掩码」一列和 `loss_mask` 的 return 一行）、`reward`（面板最下面的奖励、「奖励」一列和 `rollout` 里算精确匹配的一行）；mlp-backprop 的计算图节点
```

`README.md`，现有的解法，接在 `code_env_hacking.py` 后面：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。
```

改成：

```markdown
、`rl-gym/tool_use_rl.py`（NumPy；答案的规范化、精确匹配和 F1（重复的词按次数算），`parse_turn` 只认以一个完整的 `<search>` 或 `<answer>` 结尾的一轮（没闭合、两个调用、标签不配对、标签后面还有文字都是无效动作），`rollout` 用 dict 当检索器（无效动作也占一轮，环境回一句提示；轮数用完记 0），`loss_mask` 和只在策略写的 token 上平均的策略梯度 loss。测试重建本页图里 Search-R1 那一栏的 token 数和奖励，数值梯度在检索结果的 token 上是 0）、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。
```

rl-env-interface 不改 `reviewed`、`updated`。`code-env-hacking.spec.ts` 最后一个测试原来断言模块页正好四个知识点，本计划加到七个，改成只看前四个（`verifiers.spec.ts`、`reward-shaping.spec.ts` 已经是 `slice` 的写法，`rl-env-interface.spec.ts` 不查模块页，都不用改）。

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/tool-use-rl.spec.ts tests/e2e/rl-env-interface.spec.ts tests/e2e/code-env-hacking.spec.ts`
Expected：`93 page(s) built`；`44 passed`。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  114 passed (114)`、`Tests  965 passed (965)`（和 Task 1 一样，本任务没有单元测试）；pytest `753 passed`；`93 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`753 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1301 passed`、`11 skipped`（本页的 spec 7 × 2 个，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 129、对比 77、计算 68、开放 78、手撕 64，共 416 题。首页「RL Gym / 环境」的卡片是「5 个知识点 · 26 题」，「手撕代码」是「72 个知识点 · 69 题」（本页有解法、没有手撕题），「RL 基础」不变（「10 个知识点 · 53 题」）。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/rl-gym solutions/rl-gym`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-gym/tool-use-rl.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`tool-use-rl.mdx [] [] True` 和 `[]`。

每句话最多一个全角冒号（新页面和 rl-env-interface）：

```bash
for f in src/content/topics/rl-gym/tool-use-rl.mdx src/content/topics/rl-gym/rl-env-interface.mdx; do
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(sys.argv[1], t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' "$f"
done
```

Expected：没有输出。

- [ ] **Step 12: 量表格、公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs rl-gym/tool-use-rl/; done`
Expected：两种配色都是 `[1280 …] tables=[{"cw":760,"nat":675,"slack":85}] displays=3 cut=0 minDisplaySlack=439 pageOverflow=0` 和 `[390 …] pageOverflow=0 scrollingDisplays=0`。维度表的余量 85px，不低于 30px。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs rl-gym/tool-use-rl/ rl-gym/rl-env-interface/`
Expected：`[1280] … scrollingPre=[] scrollingAc=[]`（两页都是）；390 下 tool-use-rl `scrollingAc=[{"i":0,"over":265}]`、rl-env-interface `scrollingAc=[{"i":0,"over":258}]`（手撕代码在自己的框里横向滚动，rl-env-interface 改之前也是这样）。

390 下展开全部答案时 3 个公式都放得下，最紧的（loss 的式子）还剩约 29px。

rl-env-interface 只改了一句话：

Run: `ORIGIN=http://127.0.0.1:4399/ SCHEME=light SHOTS=0 node .superpowers/sdd/tools/measure.mjs rl-gym/rl-env-interface/`
Expected：`tables=[] displays=3 cut=0 minDisplaySlack=417 pageOverflow=0`；390 下 `scrollingDisplays=0`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：电脑上三个面板并排、没有箭头，手机上上下排。每个面板上面是题面和标准答案，策略写的行是主色的实线框，工具返回的行（检索器、解释器、模拟器）是灰色的虚线框，右边是「n 个，进 loss」或「n 个，掩掉」；最下面是奖励（精确匹配 1；答对 +1；F1 0.667，精确匹配给 0）和两种 token 的个数。维度表的「工具」「环境」「奖励」「掩码」四列有底色。悬停代码里 `parse_turn` 判断无效动作的一行，三个面板里带调用的段和「工具」一列一起亮；悬停「掩掉」，同一列和 `loss_mask` 的 return 一起亮。手机上维度表在自己的框里横向滚动，页面不横向滚动。首页「RL Gym / 环境」的卡片是「5 个知识点 · 26 题」，模块页按 order 列出五页；rl-env-interface 的「直觉」一节最后指向本页，`related` 里有本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/rl-gym/tool_use_rl.py solutions/rl-gym/test_tool_use_rl.py src/content/topics/rl-gym/tool-use-rl.mdx tests/e2e/tool-use-rl.spec.ts src/content/topics/rl-gym/rl-env-interface.mdx tests/e2e/code-env-hacking.spec.ts README.md
git commit -m "feat: tool-use-rl topic, the fifth page of the rl-gym module and the first of plan 10b, with the setting (the model calls a search engine or a code interpreter in the middle of its reasoning, the tool's output goes back into the context, the reward looks only at the final answer), Search-R1 (search between tags, a retriever over a 2018 Wikipedia dump, exact match without a format reward, no SFT, PPO by default), ReTool (cold-start SFT on code-augmented long reasoning traces, then PPO with real-time code execution, +1 or -1 for the answer without a reward for runnable code) and ZeroSearch (a fine-tuned LLM writing useful or noisy documents with a curriculum, F1 because exact match led to very long answers), why the tool's tokens are masked and why retrieved documents especially, why tool calls are not rewarded or penalised directly and how a turn budget, malformed turns and tool errors are handled, what to do when a real search engine is too expensive (a local corpus, a simulator, caching), and in plain Python with NumPy a turn parser that rejects unclosed or double calls, a rollout with a dict retriever, the loss mask and the masked policy-gradient loss whose numerical gradient is zero on retrieved tokens, tested against every panel of the figure, tests and E2E; the derivation points to policy-gradient for why only the policy's actions enter the sum, and rl-env-interface points here and lists it as related both ways"
```

---

### Task 3: multi-turn-credit 的热力图（`CreditExplorer`）

**推荐模型：** capable（四种估计和精确平均要和 Task 4 的 Python 逐格一致；均方误差在所有可能的组上枚举，测试锁的是分数）

**Files:**
- Create: `src/lib/multi-turn-credit.ts`、`src/components/viz/CreditExplorer.tsx`、`tests/unit/multi-turn-credit.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `mtc__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`（`label`、`params`、`children(values)`）、`Board`；`src/lib/contrast.ts` 的 `contrast`、`parseColor`、`readTokens`（只在测试里用）。
- Produces：
  - `src/lib/multi-turn-credit.ts`：`MT_T`（3）、`MT_GROUP`（`ggg` 到 `bbb` 八种走法）、`MT_KINDS`（`traj`、`gigpo`、`gae`、`branch`）、`MtKind`、`MT_KIND_LABEL`、`MT_LAM`、`MT_W`（0 到 1，每档 0.25，初值 0.5）、`MT_M`（1 到 4，初值 1）、`mtPlay(actions)`（`{ states, rewards }`）、`mtTrueValue(s)`、`mtTrueAdv(s, a)`、`mtTrajAdv(returns)`、`mtStepReturns(rewards, gamma)`、`mtGigpoStep(trajs, gamma = 1)`、`mtTurnGae(rewards, values, gamma, lam)`、`mtBranchAdv(own, siblings)`、`mtCritic(s, w)`、`mtSiblings(mMax, seed)`、`MT_SIBLINGS`、`MtOpts`（`lam`、`w`、`m`）、`mtCells(kind, opts)`（8 × 3 的优势）、`mtExactMse(kind, opts, G = 8)`、`MT_MSE_TRAJ`（5/32）、`MT_MSE_GIGPO`（5119/49152）、`mtMse(kind, opts)`、`mtSigns(cells)`（`{ ok, n, flatNonZero, flat }`）、`mtLam(v)`、`mtW(v)`、`mtFmt(x)`、`mtFmt3(x)`、`mtCost(kind, m)`、`MT_FILL`、`mtFill(v)`、`MTX`、`mtCX(t)`、`mtRY(i)`。
  - `src/components/viz/CreditExplorer.tsx`：默认导出 `CreditExplorer`（页面里用 `client:visible`），四个滑块依次是「做法」「λ（GAE）」「critic 的误差 w（GAE）」「兄弟分支数 m（分叉）」；具名导出 `CreditPlot({ kind, lam, w, m })`。`div.mtc[data-kind][data-lam][data-w][data-m]`（当前的做法和三个参数的值）里：`g.mtc__traj[data-traj]`（8 行，`text.mtc__lab` 是「好好好」这样的走法、`text.mtc__r` 是回报）；每格 `g.mtc__cell.mtc__cell--pos|neg|zero`（真实优势是 0 的再加 `mtc__cell--flat`）带 `data-t`、`data-a`（`mtFmt` 的结果），里面 `rect[data-hl=<当前做法>]`、`text.mtc__st`（「h=1 · 好」）、`text.mtc__v`；读数 `p.mtc__row`，前三行带 `data-hl=<当前做法>`，`b[data-v="sign"|"flat"|"mse"|"cost"]`；图下 `p.mtc__note`。
  - 联动 key：`traj`、`gigpo`、`gae`、`branch`，只挂当前做法的那一个。Task 4 的 `multi_turn_credit.py` 用同样的四个 key（四种估计各自算优势的一行）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/multi-turn-credit.test.tsx`：

```tsx
import { readFileSync } from 'node:fs';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import CreditExplorer, { CreditPlot } from '../../src/components/viz/CreditExplorer';
import { contrast, parseColor, readTokens } from '../../src/lib/contrast';
import {
  MT_FILL,
  MT_GROUP,
  MT_KINDS,
  MT_MSE_GIGPO,
  MT_MSE_TRAJ,
  MT_SIBLINGS,
  MTX,
  mtBranchAdv,
  mtCells,
  mtCost,
  mtCritic,
  mtCX,
  mtExactMse,
  mtFill,
  mtFmt,
  mtFmt3,
  mtGigpoStep,
  mtMse,
  mtPlay,
  mtRY,
  mtSigns,
  mtStepReturns,
  mtTrajAdv,
  mtTrueAdv,
  mtTrueValue,
  mtTurnGae,
  type MtKind,
} from '../../src/lib/multi-turn-credit';

const OPTS = { lam: 0.5, w: 0.5, m: 1 };
const fmtRows = (cells: number[][]) => cells.map((r) => r.map(mtFmt).join(' '));
const render = (kind: MtKind, o = OPTS) => renderToStaticMarkup(<CreditPlot kind={kind} {...o} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];

describe('the toy search task', () => {
  it('eight action sequences, the state is (turn, documents found) and only two or more documents answer right', () => {
    expect(MT_GROUP).toEqual(['ggg', 'ggb', 'gbg', 'gbb', 'bgg', 'bgb', 'bbg', 'bbb']);
    expect(mtPlay('gbg')).toEqual({ states: [[0, 0], [1, 1], [2, 1]], rewards: [0, 0, 1] });
    expect(MT_GROUP.map((a) => mtPlay(a).rewards[2])).toEqual([1, 1, 1, 0, 1, 0, 0, 0]);
  });

  it('true values and advantages under the uniform policy, and the two states where the query does not matter', () => {
    const S: [number, number][] = [[0, 0], [1, 0], [1, 1], [2, 0], [2, 1], [2, 2]];
    expect(S.map((s) => mtTrueValue(s))).toEqual([0.5, 0.25, 0.75, 0, 0.5, 1]);
    expect(S.map((s) => mtTrueAdv(s, 'g'))).toEqual([0.25, 0.25, 0.25, 0, 0.5, 0]);
    expect(S.map((s) => mtTrueAdv(s, 'b'))).toEqual([-0.25, -0.25, -0.25, 0, -0.5, 0]);
  });
});

describe('the four estimators', () => {
  it('trajectory level: the return minus the group mean, the same number on every turn', () => {
    expect(mtTrajAdv([1, 0, 1, 0])).toEqual([0.5, -0.5, 0.5, -0.5]);
    expect(fmtRows(mtCells('traj', OPTS))).toEqual(['+0.50 +0.50 +0.50', '+0.50 +0.50 +0.50', '+0.50 +0.50 +0.50', '−0.50 −0.50 −0.50', '+0.50 +0.50 +0.50', '−0.50 −0.50 −0.50', '−0.50 −0.50 −0.50', '−0.50 −0.50 −0.50']);
  });

  it('anchor states: two trajectories meeting in one state get opposite step advantages, and states are grouped by value, not by turn', () => {
    // 本页「推导」一节的例子：好差好和差好差在 t = 2 时都处在 (2, 1)，一个选好查询拿到 1，一个选差查询拿到 0
    const step = mtGigpoStep([mtPlay('gbg'), mtPlay('bgb')]);
    expect(step.map((r) => r[2])).toEqual([0.5, -0.5]);
    // 好好好和差差差在 t = 1、2 的状态各只出现一次：组里只有自己，步级优势是 0（按轮次分组会给 ±0.5）
    expect(mtGigpoStep([mtPlay('ggg'), mtPlay('bbb')])).toEqual([[0.5, 0, 0], [-0.5, 0, 0]]);
    expect(mtStepReturns([0, 0, 1], 0.5)).toEqual([0.25, 0.5, 1]);
    expect(fmtRows(mtCells('gigpo', OPTS))).toEqual(['+0.50 +0.25 0', '+0.50 +0.25 0', '+0.50 +0.25 +0.50', '−0.50 −0.75 −0.50', '+0.50 +0.75 +0.50', '−0.50 −0.25 −0.50', '−0.50 −0.25 0', '−0.50 −0.25 0']);
  });

  it('turn-level GAE: λ = 1 is the return minus V, λ = 0 is one TD error, discounting is per turn and nothing is bootstrapped after the last turn', () => {
    expect(mtTurnGae([0, 0, 1], [0.5, 0.5, 0.5], 1, 1)).toEqual([0.5, 0.5, 0.5]);
    expect(mtTurnGae([0, 0, 1], [0.5, 0.5, 0.5], 1, 0)).toEqual([0, 0, 0.5]);
    const a = mtTurnGae([0, 0, 1], [0.5, 0.25, 0.5], 0.9, 0.5);
    // δ = (0.9·0.25 − 0.5, 0.9·0.5 − 0.25, 1 − 0.5) = (−0.275, 0.2, 0.5)；A₂ = 0.5，A₁ = 0.2 + 0.45·0.5，A₀ = −0.275 + 0.45·A₁
    expect(a[2]).toBeCloseTo(0.5, 12);
    expect(a[1]).toBeCloseTo(0.425, 12);
    expect(a[0]).toBeCloseTo(-0.08375, 12);
    expect([0, 0.5, 1].map((w) => mtCritic([2, 2], w))).toEqual([1, 0.75, 0.5]);
    expect(fmtRows(mtCells('gae', OPTS))).toEqual(['+0.25 +0.25 +0.25', '+0.25 +0.25 +0.25', '+0.19 +0.13 +0.50', '−0.06 −0.38 −0.50', '+0.06 +0.38 +0.50', '−0.19 −0.13 −0.50', '−0.25 −0.25 −0.25', '−0.25 −0.25 −0.25']);
    expect(fmtRows(mtCells('gae', { lam: 0, w: 0, m: 1 }))).toEqual(['+0.25 +0.25 0', '+0.25 +0.25 0', '+0.25 −0.25 +0.50', '+0.25 −0.25 −0.50', '−0.25 +0.25 +0.50', '−0.25 +0.25 −0.50', '−0.25 −0.25 0', '−0.25 −0.25 0']);
  });

  it('branching: the own return minus the mean of m siblings from the same state, drawn from one fixed pseudo-random stream', () => {
    expect(mtBranchAdv(1, [0, 1])).toBe(0.5);
    expect(MT_SIBLINGS[0].map((r) => r.slice(0, 2))).toEqual([['ggb', 'bbg'], ['gg', 'bg'], ['b', 'g']]);
    expect(MT_SIBLINGS[4].map((r) => r.slice(0, 2))).toEqual([['bgg', 'bgg'], ['bb', 'gb'], ['g', 'b']]);
    expect(MT_SIBLINGS.every((rows) => rows.every((r, t) => r.length === 4 && r.every((c) => c.length === 3 - t)))).toBe(true);
    expect(fmtRows(mtCells('branch', OPTS))).toEqual(['0 0 0', '0 0 0', '+1.00 0 +1.00', '0 −1.00 −1.00', '0 +1.00 0', '−1.00 0 0', '0 0 0', '0 0 0']);
    expect(fmtRows(mtCells('branch', { ...OPTS, m: 4 }))[4]).toBe('+0.50 +0.75 +0.50');
  });
});

describe('the readouts', () => {
  it('counts the cells with the right sign over the 20 whose true advantage is not 0, and the non-zero ones among the other 4', () => {
    const s = (kind: MtKind, o = OPTS) => {
      const r = mtSigns(mtCells(kind, o));
      return [r.ok, r.n, r.flatNonZero, r.flat];
    };
    expect(s('traj')).toEqual([16, 20, 4, 4]);
    expect(s('gigpo')).toEqual([16, 20, 0, 4]);
    expect([1, 2, 3, 4].map((m) => s('branch', { ...OPTS, m })[0])).toEqual([6, 12, 13, 13]);
    expect(s('gae', { lam: 0, w: 0, m: 1 })).toEqual([20, 20, 0, 4]);
    expect(s('gae', { lam: 0, w: 1, m: 1 })).toEqual([4, 20, 4, 4]);
    expect(s('gae', OPTS)).toEqual([16, 20, 4, 4]);
  });

  it('the exact mean squared errors: 5/32 and 5119/49152 for G = 8, 1/8 and 19/192 for G = 2', () => {
    expect(mtExactMse('traj', OPTS)).toBeCloseTo(5 / 32, 12);
    expect(mtExactMse('gigpo', OPTS)).toBeCloseTo(5119 / 49152, 12);
    expect([MT_MSE_TRAJ, MT_MSE_GIGPO]).toEqual([5 / 32, 5119 / 49152]);
    expect(mtExactMse('traj', OPTS, 2)).toBeCloseTo(1 / 8, 12);
    expect(mtExactMse('gigpo', OPTS, 2)).toBeCloseTo(19 / 192, 12);
    expect(mtMse('traj', OPTS)).toBe(MT_MSE_TRAJ);
    expect(mtMse('gigpo', OPTS)).toBe(MT_MSE_GIGPO);
  });

  it('the error of branching falls with m: 7/24, 19/96, 1/6, 29/192', () => {
    const got = [1, 2, 3, 4].map((m) => mtMse('branch', { ...OPTS, m }));
    [7 / 24, 19 / 96, 1 / 6, 29 / 192].forEach((x, i) => expect(got[i]).toBeCloseTo(x, 12));
  });

  it('GAE over the whole grid of λ and w', () => {
    const want = [
      [0, 25 / 6144, 7 / 384, 99 / 2048, 5 / 48],
      [1 / 192, 805 / 98304, 43 / 2048, 4973 / 98304, 83 / 768],
      [1 / 48, 529 / 24576, 49 / 1536, 1481 / 24576, 23 / 192],
      [3 / 64, 4333 / 98304, 313 / 6144, 2535 / 32768, 107 / 768],
      [1 / 12, 233 / 3072, 5 / 64, 313 / 3072, 1 / 6],
    ];
    [0, 0.25, 0.5, 0.75, 1].forEach((w, i) => [0, 0.25, 0.5, 0.75, 1].forEach((lam, j) => expect(mtMse('gae', { lam, w, m: 1 })).toBeCloseTo(want[i][j], 12)));
  });

  it('formats signed values symmetrically with a real minus sign, and names the cost of each estimator', () => {
    expect([0.125, -0.125, 0, -0.001, 1, -0.0625].map(mtFmt)).toEqual(['+0.13', '−0.13', '0', '0', '+1.00', '−0.06']);
    expect(mtFmt3(5 / 32)).toBe('0.156');
    expect(MT_KINDS.map((k) => mtCost(k, 2))).toEqual(['不加 rollout，不要 critic', '不加 rollout，按状态分组', '要训一个 critic', '每条轨迹多跑 12 轮，要能从中间状态分叉']);
  });
});

describe('the heat map', () => {
  it('every cell sits in its row and column, with its state, query, value and sign class', () => {
    for (const k of MT_KINDS) for (const o of [OPTS, { lam: 0, w: 0, m: 1 }, { lam: 1, w: 1, m: 4 }]) expect(render(k, o)).not.toContain('<!--');
    const html = render('gigpo');
    const cells = [...html.matchAll(/<g class="mtc__cell mtc__cell--(\w+)( mtc__cell--flat)?" data-t="(\d)" data-a="([^"]*)"><rect x="([\d.]+)" y="([\d.]+)"[^>]*data-hl="gigpo"><\/rect><text class="mtc__st"[^>]*>([^<]*)<\/text>/g)].map((m) => [m[1], m[2] ? 'flat' : '', m[3], m[4], m[5], m[6], m[7]]);
    expect(cells.length).toBe(24);
    expect(cells.slice(0, 3)).toEqual([
      ['pos', '', '0', '+0.50', String(mtCX(0)), String(mtRY(0)), 'h=0 · 好'],
      ['pos', '', '1', '+0.25', String(mtCX(1)), String(mtRY(0)), 'h=1 · 好'],
      ['zero', 'flat', '2', '0', String(mtCX(2)), String(mtRY(0)), 'h=2 · 好'],
    ]);
    expect(cells[11]).toEqual(['neg', '', '2', '−0.50', String(mtCX(2)), String(mtRY(3)), 'h=1 · 差']);
    expect(cells[23]).toEqual(['zero', 'flat', '2', '0', String(mtCX(2)), String(mtRY(7)), 'h=0 · 差']);
    expect(cells.filter((c) => c[1] === 'flat').map((c) => c[6])).toEqual(['h=2 · 好', 'h=2 · 差', 'h=0 · 好', 'h=0 · 差']);
    // 虚线框标的是真实优势是 0 的格子，和这种估计给了多少无关
    expect(MT_KINDS.map((k) => count(render(k), /mtc__cell--flat/g))).toEqual([4, 4, 4, 4]);
  });

  it('the rows are labelled by their queries with the return on the right, and the opacity grows with the size of the value', () => {
    const html = render('traj');
    expect([...html.matchAll(/<text class="mtc__lab"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['好好好', '好好差', '好差好', '好差差', '差好好', '差好差', '差差好', '差差差']);
    expect([...html.matchAll(/<text class="mtc__r"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['1', '1', '1', '0', '1', '0', '0', '0']);
    expect([...html.matchAll(/<text class="mtc__head"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['走法', 't = 0', 't = 1', 't = 2', 'R']);
    expect([0, 0.25, 0.5, 1, 2].map(mtFill)).toEqual([0.1, 0.175, 0.25, 0.4, 0.4]);
    expect(count(html, /fill-opacity="0.25"/g)).toBe(24);
    expect(count(render('branch'), /fill-opacity="0.4"/g)).toBe(6);
    expect(count(render('branch'), /fill-opacity=/g)).toBe(6);
    expect(count(render('branch'), /<g class="mtc__cell mtc__cell--zero/g)).toBe(18);
  });

  it('the readouts light with the cells under the current key, and the cost row does not', () => {
    for (const kind of MT_KINDS) {
      const html = render(kind);
      expect(count(html, new RegExp(`data-hl="${kind}"`, 'g')), kind).toBe(27);
      expect(count(html, /data-hl="/g), kind).toBe(27);
    }
    const html = render('traj');
    expect([v(html, 'sign'), v(html, 'flat'), v(html, 'mse'), v(html, 'cost')]).toEqual(['16 / 20', '4 / 4', '0.156', '不加 rollout，不要 critic']);
    const b = render('branch', { ...OPTS, m: 3 });
    expect([v(b, 'sign'), v(b, 'mse'), v(b, 'cost')]).toEqual(['13 / 20', '0.167', '每条轨迹多跑 18 轮，要能从中间状态分叉']);
  });

  it('the value stays readable on the most opaque cell, accent or warning, in both themes', () => {
    const css = readFileSync('src/styles/tokens.css', 'utf8');
    for (const sel of [':root', "html[data-theme='dark']"]) {
      const t = readTokens(css, sel);
      for (const c of ['--accent', '--warn']) {
        const [r, g, b] = parseColor(t[c]);
        expect(contrast(t['--text'], `rgba(${r}, ${g}, ${b}, ${MT_FILL.MAX})`, t['--surface']), `${sel} ${c}`).toBeGreaterThanOrEqual(4.5);
      }
    }
  });

  it('the last row and the return column stay inside the board', () => {
    expect(mtRY(7) + MTX.CH).toBeLessThanOrEqual(MTX.H - 4);
    expect(mtCX(2) + MTX.CW).toBeLessThan(MTX.RX - 8);
    expect(MTX.RX + 8).toBeLessThanOrEqual(MTX.W);
  });

  it('the explorable starts at the trajectory level with λ 0.5, w 0.5 and one sibling', () => {
    const html = renderToStaticMarkup(<CreditExplorer />);
    expect(html).not.toContain('<!--');
    expect(html).toContain('data-kind="traj" data-lam="0.5" data-w="0.5" data-m="1"');
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['轨迹级（GRPO）', '0.5', '0.5', '1']);
    expect([...html.matchAll(/<span>([^<]*)<\/span><input type="range" min="(\d)" max="(\d)"/g)].map((m) => m.slice(1).join(' '))).toEqual(['做法 0 3', 'λ（GAE） 0 4', 'critic 的误差 w（GAE） 0 4', '兄弟分支数 m（分叉） 1 4']);
    expect(html).toContain('轨迹级：组里 8 条的回报减去组内平均');
  });
});
```

数字都能手算。均匀策略下 $V(0,0) = 1/2$、$V(1,0) = 1/4$、$V(1,1) = 3/4$、$V(2,0) = 0$、$V(2,1) = 1/2$、$V(2,2) = 1$；好查询的真实优势在第 1、2 轮都是 $+1/4$，在 $(2, 1)$ 是 $+1/2$，在 $(2, 0)$、$(2, 2)$ 是 0（怎么选结果都一样），差查询是相反数。图里的一组正好是 8 种走法各一条，所以锚状态的组内平均就是 $V(s)$，锚状态的格子和 critic 准确、$\lambda = 1$ 的 GAE 一样。均方误差是在「自己是 8 种走法里的任一种，组里另外 $G-1$ 条独立地按策略采」的所有可能上精确平均的；Task 4 的 pytest 用分数算出同样的数，还用 $G = 3$ 的逐个枚举核对按组合加权的写法。四种做法在初值和滑块两端的渲染结果、整个 Explorable 的渲染结果里都没有注释节点（`<!--`），测试都查。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/multi-turn-credit.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/CreditExplorer'`（或 `../../src/lib/multi-turn-credit`）。

- [ ] **Step 3: 任务、四种估计和精确平均**

新建 `src/lib/multi-turn-credit.ts`：

```ts
/**
 * multi-turn-credit 页 Explorable 的数据：三轮的搜索任务，四种优势估计。
 * 每一轮发一个查询：好查询（g）找到一篇有用的文档，差查询（b）什么也找不到；三轮以后找到两篇或更多才答得对，奖励 1，否则 0。
 * 策略每轮各以 1/2 选 g 和 b，状态是（第几轮 t，已经找到几篇 h）。图里的一组是 8 种走法各一条。
 * 和 solutions/rl-gym/multi_turn_credit.py 一一对应：同样的估计、同样的示意 critic、同样的伪随机兄弟分支、同样的精确平均。
 */

export const MT_T = 3;
export type MtAct = 'g' | 'b';
export type MtState = readonly [number, number];

/** 8 种走法：ggg、ggb、gbg、gbb、bgg、bgb、bbg、bbb */
export const MT_GROUP: string[] = Array.from({ length: 1 << MT_T }, (_, i) =>
  Array.from({ length: MT_T }, (_, t) => ((i >> (MT_T - 1 - t)) & 1 ? 'b' : 'g')).join(''),
);

export const MT_KINDS = ['traj', 'gigpo', 'gae', 'branch'] as const;
export type MtKind = (typeof MT_KINDS)[number];
export const MT_KIND_LABEL: Record<MtKind, string> = {
  traj: '轨迹级（GRPO）',
  gigpo: '锚状态（GiGPO）',
  gae: '轮级 GAE',
  branch: '分叉比较',
};

/** λ 和 critic 的误差 w 的滑块：0 到 1，每档 0.25；兄弟分支数 m：1 到 4 */
export const MT_LAM = { MIN: 0, MAX: 1, STEP: 0.25, INIT: 0.5 } as const;
export const MT_W = { MIN: 0, MAX: 1, STEP: 0.25, INIT: 0.5 } as const;
export const MT_M = { MIN: 1, MAX: 4, INIT: 1 } as const;

export interface MtPlay {
  states: MtState[];
  rewards: number[];
}

export function mtPlay(actions: string): MtPlay {
  let h = 0;
  const states: MtState[] = [];
  for (let t = 0; t < actions.length; t++) {
    states.push([t, h]);
    if (actions[t] === 'g') h += 1;
  }
  const rewards = Array.from({ length: actions.length }, (_, t) => (t === actions.length - 1 && h >= 2 ? 1 : 0));
  return { states, rewards };
}

const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);
const mean = (xs: number[]) => sum(xs) / xs.length;

/** 从第 t 轮起所有走法 */
function rests(t: number): string[] {
  const n = MT_T - t;
  return Array.from({ length: 1 << n }, (_, i) => Array.from({ length: n }, (_, k) => ((i >> (n - 1 - k)) & 1 ? 'b' : 'g')).join(''));
}

/** 均匀策略下的 V(s)：从这一轮起所有走法的平均回报 */
export function mtTrueValue([t, h]: MtState): number {
  const r = rests(t);
  return r.filter((x) => h + [...x].filter((c) => c === 'g').length >= 2).length / r.length;
}

export function mtTrueAdv([t, h]: MtState, a: string): number {
  const h2 = h + (a === 'g' ? 1 : 0);
  const q = t === MT_T - 1 ? (h2 >= 2 ? 1 : 0) : mtTrueValue([t + 1, h2]);
  return q - mtTrueValue([t, h]);
}

/** 轨迹级（GRPO 不除 std）：回报减组内平均 */
export function mtTrajAdv(returns: number[]): number[] {
  const m = mean(returns);
  return returns.map((r) => r - m);
}

export function mtStepReturns(rewards: number[], gamma: number): number[] {
  const out = new Array<number>(rewards.length).fill(0);
  let g = 0;
  for (let t = rewards.length - 1; t >= 0; t--) {
    g = rewards[t] + gamma * g;
    out[t] = g;
  }
  return out;
}

/** GiGPO 的锚状态：状态 (t, h) 一样的步是一组（不是同一轮的步是一组） */
const anchor = (s: MtState) => s.join(',');

/** GiGPO 的步级优势：状态相同的步放进一组，步级回报减去组内平均；组里只有自己时是 0 */
export function mtGigpoStep(trajs: MtPlay[], gamma = 1): number[][] {
  const groups = new Map<string, number[]>();
  const rets = trajs.map((p) => mtStepReturns(p.rewards, gamma));
  trajs.forEach((p, i) =>
    p.states.forEach((s, t) => {
      const k = anchor(s);
      groups.set(k, [...(groups.get(k) ?? []), rets[i][t]]);
    }),
  );
  return trajs.map((p, i) => p.states.map((s, t) => rets[i][t] - mean(groups.get(anchor(s))!)));
}

/** 轮级 GAE：一轮是一步，最后一轮之后的 V 取 0 */
export function mtTurnGae(rewards: number[], values: number[], gamma: number, lam: number): number[] {
  const adv = new Array<number>(rewards.length).fill(0);
  let nextV = 0;
  let nextA = 0;
  for (let t = rewards.length - 1; t >= 0; t--) {
    const delta = rewards[t] + gamma * nextV - values[t];
    nextA = delta + gamma * lam * nextA;
    adv[t] = nextA;
    nextV = values[t];
  }
  return adv;
}

export function mtBranchAdv(own: number, siblings: number[]): number {
  return own - mean(siblings);
}

/** 示意的 critic：w = 0 时是真的 V，w = 1 时对每个状态都给起点的价值 1/2 */
export function mtCritic(s: MtState, w: number): number {
  return (1 - w) * mtTrueValue(s) + w * mtTrueValue([0, 0]);
}

/** 兄弟分支用的伪随机数：x ← (75x + 74) mod 65537，x < 32769 时是 g */
export function mtSiblings(mMax = MT_M.MAX, seed = 1): string[][][] {
  let x = seed;
  const act = () => {
    x = (75 * x + 74) % 65537;
    return x < 32769 ? 'g' : 'b';
  };
  return MT_GROUP.map(() =>
    Array.from({ length: MT_T }, (_, t) => Array.from({ length: mMax }, () => Array.from({ length: MT_T - t }, act).join(''))),
  );
}

export const MT_SIBLINGS = mtSiblings();

export interface MtOpts {
  lam: number;
  w: number;
  m: number;
}

const ret = (a: string) => sum(mtPlay(a).rewards);

/** 这一组（8 种走法各一条）每条轨迹每一轮的优势 */
export function mtCells(kind: MtKind, { lam, w, m }: MtOpts, group = MT_GROUP): number[][] {
  const trajs = group.map(mtPlay);
  if (kind === 'traj') return mtTrajAdv(trajs.map((p) => sum(p.rewards))).map((x) => new Array<number>(MT_T).fill(x));
  if (kind === 'gigpo') return mtGigpoStep(trajs);
  if (kind === 'gae') return trajs.map((p) => mtTurnGae(p.rewards, p.states.map((s) => mtCritic(s, w)), 1, lam));
  return group.map((a, i) => Array.from({ length: MT_T }, (_, t) => mtBranchAdv(ret(a), MT_SIBLINGS[i][t].slice(0, m).map((c) => ret(a.slice(0, t) + c)))));
}

function compositions(n: number, k: number): number[][] {
  if (k === 1) return [[n]];
  const out: number[][] = [];
  for (let i = 0; i <= n; i++) for (const r of compositions(n - i, k - 1)) out.push([i, ...r]);
  return out;
}

const fact = (n: number): number => (n <= 1 ? 1 : n * fact(n - 1));
const cache = new Map<string, number>();

/** 所有可能的组（或兄弟分支）上精确平均的 (Â − A^π)²：自己是 8 种走法里的任一种、每一轮权重一样，组里另外 G − 1 条独立地采 */
export function mtExactMse(kind: MtKind, { lam, w, m }: MtOpts, G = 8): number {
  const key = kind === 'gae' ? `gae:${lam}:${w}` : kind === 'branch' ? `branch:${m}` : `${kind}:${G}`;
  const hit = cache.get(key);
  if (hit !== undefined) return hit;
  let total = 0;
  const n = MT_GROUP.length;
  for (const own of MT_GROUP) {
    const p = mtPlay(own);
    const target = p.states.map((s, t) => mtTrueAdv(s, own[t]));
    if (kind === 'traj' || kind === 'gigpo') {
      for (const c of compositions(G - 1, n)) {
        const prob = fact(G - 1) / c.reduce((a, x) => a * fact(x), 1) / n ** (G - 1);
        const grp = [own, ...c.flatMap((x, k) => new Array<string>(x).fill(MT_GROUP[k]))];
        const row = kind === 'traj' ? new Array<number>(MT_T).fill(mtTrajAdv(grp.map(ret))[0]) : mtGigpoStep(grp.map(mtPlay))[0];
        total += prob * sum(row.map((x, t) => (x - target[t]) ** 2));
      }
    } else if (kind === 'gae') {
      const row = mtTurnGae(p.rewards, p.states.map((s) => mtCritic(s, w)), 1, lam);
      total += sum(row.map((x, t) => (x - target[t]) ** 2));
    } else {
      for (let t = 0; t < MT_T; t++) {
        const rs = rests(t);
        let acc = 0;
        const idx = new Array<number>(m).fill(0);
        for (let it = 0; it < rs.length ** m; it++) {
          let v = it;
          for (let j = 0; j < m; j++) {
            idx[j] = v % rs.length;
            v = Math.floor(v / rs.length);
          }
          const x = mtBranchAdv(ret(own), idx.map((j) => ret(own.slice(0, t) + rs[j])));
          acc += (x - target[t]) ** 2;
        }
        total += acc / rs.length ** m;
      }
    }
  }
  const out = total / (n * MT_T);
  cache.set(key, out);
  return out;
}

/** 轨迹级和锚状态在 G = 8 时的精确均方误差（5/32 和 5119/49152，单元测试用 mtExactMse 核对）；图里直接用，不在渲染时枚举 */
export const MT_MSE_TRAJ = 5 / 32;
export const MT_MSE_GIGPO = 5119 / 49152;

/** 读数用的均方误差：轨迹级和锚状态用上面两个常数，GAE 和分叉当场算 */
export function mtMse(kind: MtKind, opts: MtOpts): number {
  if (kind === 'traj') return MT_MSE_TRAJ;
  if (kind === 'gigpo') return MT_MSE_GIGPO;
  return mtExactMse(kind, opts);
}

const EPS = 1e-12;

export interface MtSigns {
  /** 真实优势不是 0 的格子里，符号对的 */
  ok: number;
  n: number;
  /** 真实优势是 0 的格子里，拿到非 0 优势的 */
  flatNonZero: number;
  flat: number;
}

export function mtSigns(cells: number[][], group = MT_GROUP): MtSigns {
  const r: MtSigns = { ok: 0, n: 0, flatNonZero: 0, flat: 0 };
  group.forEach((a, i) =>
    mtPlay(a).states.forEach((s, t) => {
      const A = mtTrueAdv(s, a[t]);
      const x = cells[i][t];
      if (Math.abs(A) < EPS) {
        r.flat += 1;
        if (Math.abs(x) > EPS) r.flatNonZero += 1;
      } else {
        r.n += 1;
        if ((A > 0 && x > EPS) || (A < 0 && x < -EPS)) r.ok += 1;
      }
    }),
  );
  return r;
}

export const mtLam = (v: number) => MT_LAM.MIN + v * MT_LAM.STEP;
export const mtW = (v: number) => MT_W.MIN + v * MT_W.STEP;

/** 带符号、两位小数（绝对值四舍五入，正负对称）、真正的负号；0 写成 0 */
export function mtFmt(x: number): string {
  const r = Math.round(Math.abs(x) * 100) / 100;
  if (r < EPS) return '0';
  return `${x > 0 ? '+' : '−'}${r.toFixed(2)}`;
}

export const mtFmt3 = (x: number) => (Math.round(x * 1000) / 1000).toFixed(3);

/** 读数里的代价 */
export function mtCost(kind: MtKind, m: number): string {
  if (kind === 'traj') return '不加 rollout，不要 critic';
  if (kind === 'gigpo') return '不加 rollout，按状态分组';
  if (kind === 'gae') return '要训一个 critic';
  return `每条轨迹多跑 ${6 * m} 轮，要能从中间状态分叉`;
}

/** 格子填充的不透明度：|Â| = 0 时 0.1，|Â| ≥ 1 时 0.4（最实的格子上 --text 在两套配色下都过 4.5:1，单元测试核对） */
export const MT_FILL = { MIN: 0.1, MAX: 0.4 } as const;
export const mtFill = (v: number) => Number((MT_FILL.MIN + (MT_FILL.MAX - MT_FILL.MIN) * Math.min(1, Math.abs(v))).toFixed(3));

/** 几何：左边是走法，中间三列是三轮，右边是回报 R */
export const MTX = { W: 340, H: 264, X0: 48, CW: 84, GAP: 4, Y0: 26, RH: 28, CH: 25, LX: 40, RX: 327 } as const;
export const mtCX = (t: number) => MTX.X0 + t * (MTX.CW + MTX.GAP);
export const mtRY = (i: number) => MTX.Y0 + i * MTX.RH;
```

`MT_MSE_TRAJ`、`MT_MSE_GIGPO` 是写死的常数，单元测试用 `mtExactMse` 枚举核对（枚举 $8 \times 3432$ 个组，放在渲染时太慢）；GAE 和分叉的均方误差当场算，有缓存。

- [ ] **Step 4: 组件**

新建 `src/components/viz/CreditExplorer.tsx`：

```tsx
import {
  MT_GROUP,
  MT_KINDS,
  MT_KIND_LABEL,
  MT_LAM,
  MT_M,
  MT_T,
  MT_W,
  MTX,
  mtCells,
  mtCost,
  mtCX,
  mtFill,
  mtFmt,
  mtFmt3,
  mtLam,
  mtMse,
  mtPlay,
  mtRY,
  mtSigns,
  mtTrueAdv,
  mtW,
  type MtKind,
} from '../../lib/multi-turn-credit';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  kind: MtKind;
  lam: number;
  w: number;
  m: number;
}

const ACT = (a: string) => (a === 'g' ? '好' : '差');

/**
 * multi-turn-credit 页的热力图：一组 8 条轨迹（8 种走法各一条），每格是这一条在这一轮拿到的优势；列头是轮次 t = 0、1、2（和 rl-env-interface 的记号一样从 0 数）。
 * 格子里上面是这一轮开始时找到的篇数 h 和这一轮的查询，下面是优势；正的填主色、负的填警示色，填充的不透明度跟着绝对值（mtFill）；
 * 真实优势是 0 的格子（这一轮怎么选都不影响结果）是灰色的虚线框。右边一列是回报 R。
 * 联动 key：当前做法的 key（traj、gigpo、gae、branch）挂在 24 个格子和读数上 ↔ multi_turn_credit.py 里那种估计的一行。
 */
export function CreditPlot({ kind, lam, w, m }: Props) {
  const cells = mtCells(kind, { lam, w, m });
  const signs = mtSigns(cells);
  const mse = mtMse(kind, { lam, w, m });
  return (
    <div className="mtc" data-kind={kind} data-lam={lam} data-w={w} data-m={m}>
      <Board width={MTX.W} height={MTX.H} label={`${MT_KIND_LABEL[kind]}：一组 8 条轨迹每一轮的优势，符号对的格子 ${signs.ok} / ${signs.n}，精确平均的均方误差 ${mtFmt3(mse)}`}>
        <text className="mtc__head" x={MTX.LX} y={16} textAnchor="end">
          走法
        </text>
        {Array.from({ length: MT_T }, (_, t) => (
          <text key={t} className="mtc__head" x={mtCX(t) + MTX.CW / 2} y={16} textAnchor="middle">
            {`t = ${t}`}
          </text>
        ))}
        <text className="mtc__head" x={MTX.RX} y={16} textAnchor="middle">
          R
        </text>
        {MT_GROUP.map((a, i) => {
          const p = mtPlay(a);
          const y = mtRY(i);
          return (
            <g key={a} className="mtc__traj" data-traj={a}>
              <text className="mtc__lab" x={MTX.LX} y={y + 16} textAnchor="end">
                {[...a].map(ACT).join('')}
              </text>
              {p.states.map((s, t) => {
                const v = cells[i][t];
                const flat = Math.abs(mtTrueAdv(s, a[t])) < 1e-12;
                const sign = Math.abs(v) < 1e-12 ? 'zero' : v > 0 ? 'pos' : 'neg';
                const x = mtCX(t);
                return (
                  <g key={t} className={`mtc__cell mtc__cell--${sign}${flat ? ' mtc__cell--flat' : ''}`} data-t={t} data-a={mtFmt(v)}>
                    <rect x={x} y={y} width={MTX.CW} height={MTX.CH} rx={3} fillOpacity={sign === 'zero' ? undefined : mtFill(v)} data-hl={kind} />
                    <text className="mtc__st" x={x + MTX.CW / 2} y={y + 10} textAnchor="middle">
                      {`h=${s[1]} · ${ACT(a[t])}`}
                    </text>
                    <text className="mtc__v" x={x + MTX.CW / 2} y={y + 21} textAnchor="middle">
                      {mtFmt(v)}
                    </text>
                  </g>
                );
              })}
              <text className="mtc__r" x={MTX.RX} y={y + 16} textAnchor="middle">
                {String(p.rewards[MT_T - 1])}
              </text>
            </g>
          );
        })}
      </Board>
      <div className="mtc__read">
        <p className="mtc__row" data-hl={kind}>
          {'这一组里符号对的格子：'}
          <b data-v="sign">{`${signs.ok} / ${signs.n}`}</b>
          {`（不算真实优势是 0 的 ${signs.flat} 格）`}
        </p>
        <p className="mtc__row" data-hl={kind}>
          {`真实优势是 0 的 ${signs.flat} 格里，拿到非 0 优势的：`}
          <b data-v="flat">{`${signs.flatNonZero} / ${signs.flat}`}</b>
        </p>
        <p className="mtc__row" data-hl={kind}>
          {'和真实优势的均方误差（精确平均）：'}
          <b data-v="mse">{mtFmt3(mse)}</b>
        </p>
        <p className="mtc__row">
          {'代价：'}
          <b data-v="cost">{mtCost(kind, m)}</b>
        </p>
      </div>
    </div>
  );
}

const NOTE: Record<MtKind, string> = {
  traj: '轨迹级：组里 8 条的回报减去组内平均，每一轮都用这一个数（GRPO 不除标准差的做法）。均方误差在所有可能的组上平均：组里另外 7 条各自独立地按策略采。',
  gigpo: '锚状态：所有轨迹里环境状态 (t, h) 相同的步放进一组，回报减去组内平均（GiGPO 的步级优势，本页 γ = 1）。这一组正好是 8 种走法各一条，组内平均就是真的价值 V，所以这一组的数和 critic 准确、λ = 1 时的轮级 GAE 一样；均方误差在所有可能的组上平均。',
  gae: '轮级 GAE：一轮是一步，γ = 1。critic 给的 V 是真的 V 和起点的价值 1/2 按 w 混合（w = 0 时准确，w = 1 时对每个状态都给 1/2）。环境是确定的，critic 准确时 λ = 0 就得到真实优势；均方误差在 8 种走法上平均。',
  branch: '分叉比较：从这一轮开始时的状态再按策略跑 m 条兄弟分支，自己的回报减去它们的平均回报。图里的兄弟分支用固定的伪随机数采，均方误差在所有可能的兄弟分支上精确平均。',
};

export default function CreditExplorer() {
  return (
    <Explorable
      label="三轮搜索任务的一组 8 条轨迹：切换四种优势估计，拖动 λ、critic 的误差 w 和兄弟分支数 m，看每一轮的优势、符号对的格子和均方误差"
      params={[
        { key: 'kind', label: '做法', min: 0, max: MT_KINDS.length - 1, initial: 0, format: (v) => MT_KIND_LABEL[MT_KINDS[v]] },
        { key: 'lam', label: 'λ（GAE）', min: 0, max: Math.round((MT_LAM.MAX - MT_LAM.MIN) / MT_LAM.STEP), initial: Math.round((MT_LAM.INIT - MT_LAM.MIN) / MT_LAM.STEP), format: (v) => String(mtLam(v)) },
        { key: 'w', label: 'critic 的误差 w（GAE）', min: 0, max: Math.round((MT_W.MAX - MT_W.MIN) / MT_W.STEP), initial: Math.round((MT_W.INIT - MT_W.MIN) / MT_W.STEP), format: (v) => String(mtW(v)) },
        { key: 'm', label: '兄弟分支数 m（分叉）', min: MT_M.MIN, max: MT_M.MAX, initial: MT_M.INIT, format: (v) => String(v) },
      ]}
    >
      {({ kind, lam, w, m }) => (
        <>
          <CreditPlot kind={MT_KINDS[kind]} lam={mtLam(lam)} w={mtW(w)} m={m} />
          <p className="mtc__note">{`${NOTE[MT_KINDS[kind]]}三轮各发一个查询，好查询找到一篇有用的文档、差查询什么也找不到，找到两篇或更多才答得对（R = 1）；策略每轮各以 1/2 选好、差，h 是这一轮开始时已经找到的篇数。示意。`}</p>
        </>
      )}
    </Explorable>
  );
}
```

不用 `primitives/Heatmap`：它只画 $[0, 1]$ 的单色方格、格子里不写字，这里要正负两种颜色、格子里写状态和数。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/multi-turn-credit.test.tsx`
Expected：`Tests  17 passed (17)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- CreditExplorer（multi-turn-credit 的「图示」：一组 8 条轨迹每一轮的优势，四种估计） ---------- */
.mtc .viz-svg { max-width: 440px; margin-inline: auto; }
.viz-svg .mtc__head { font-size: 9px; fill: var(--text-2); font-weight: 700; }
.viz-svg .mtc__lab { font-size: 10px; fill: var(--text); }
.viz-svg .mtc__r { font-size: 10px; font-family: var(--font-mono); fill: var(--text); font-weight: 700; }
/* 是 0 的格子只有边框；正的填主色、负的填警示色，不透明度写在 rect 的 fill-opacity 上（0.1 到 0.4） */
.mtc__cell rect { fill: var(--surface); stroke: var(--border); stroke-width: 1; }
.mtc__cell--pos rect { fill: var(--accent); stroke: var(--accent); }
.mtc__cell--neg rect { fill: var(--warn); stroke: var(--warn); }
/* 真实优势是 0 的格子（这一轮怎么选都一样）：灰色的虚线框 */
.mtc__cell--flat rect { stroke: var(--viz-muted); stroke-dasharray: 3 2; }
.viz-svg .mtc__st { font-size: 8px; fill: var(--text); }
.viz-svg .mtc__v { font-size: 10px; font-family: var(--font-mono); fill: var(--text); font-weight: 700; }
/* 文字不接指针，让下面的格子接 */
.viz-svg .mtc__head, .viz-svg .mtc__lab, .viz-svg .mtc__r, .viz-svg .mtc__st, .viz-svg .mtc__v { pointer-events: none; }
.mtc__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.mtc__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.mtc__read b { color: var(--accent); white-space: nowrap; }
.mtc__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.mtc__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
/* 「做法」滑块的取值（如「锚状态（GiGPO）」）比默认的 4.5em 宽 */
.viz-explorable:has(.mtc) .viz-slider { grid-template-columns: auto minmax(0, 1fr) 8.5em; }
@media (max-width: 600px) {
  .viz-explorable:has(.mtc) .viz-slider { grid-template-columns: minmax(0, 1fr) auto; }
}
```

格子的填充色是主色或警示色，不透明度写在 `rect` 的 `fill-opacity` 上，最大 0.4：单元测试核对了两套配色下 `--text` 在最实的主色、警示色格子上都过 4.5:1（0.5 时暗色的警示色只有 4.35:1）。格子里的两行字都用 `--text`（`--text-2` 在亮色的主色格子上不到 3:1）。读数的行是 HTML，高亮的样式写在 `.mtc__row[data-hl-on]` 上。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/multi-turn-credit.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/10b-logs/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 13 条改 `src/lib/multi-turn-credit.ts`，第 14 到 18 条改 `src/components/viz/CreditExplorer.tsx`：
1. `return returns.map((r) => r - m);` 改成 `return returns.map((r) => r);`（轨迹级不减组内平均）：`5 failed`
2. `const anchor = (s: MtState) => s.join(',');` 改成 `const anchor = (s: MtState) => String(s[0]);`（按轮次分组，不按状态）：`4 failed`
3. `    g = rewards[t] + gamma * g;` 改成 `    g = rewards[t];`（步级回报只看这一步的奖励）：`4 failed`
4. `  let nextV = 0;` 改成 `  let nextV = values[rewards.length - 1];`（最后一轮之后还接着 bootstrap）：`3 failed`
5. `    nextA = delta + gamma * lam * nextA;` 改成 `    nextA = delta + lam * nextA;`（递推里少了 γ）：`1 failed`
6. `  return (1 - w) * mtTrueValue(s) + w * mtTrueValue([0, 0]);` 改成 `  return (1 - w) * mtTrueValue(s);`（critic 的误差朝 0 偏）：`3 failed`
7. `MT_SIBLINGS[i][t].slice(0, m)` 改成 `MT_SIBLINGS[i][t].slice(0, 1)`（兄弟分支数不跟着 m）：`3 failed`
8. `ret(a.slice(0, t) + c)` 改成 `ret(c.padStart(MT_T, 'g'))`（兄弟分支不从这一轮的状态出发）：`3 failed`
9. `const prob = fact(G - 1) / c.reduce((a, x) => a * fact(x), 1) / n ** (G - 1);` 改成 `const prob = 1 / n ** (G - 1);`（每种组合等概率，漏了多项式系数）：`1 failed`
10. `${lam}:${w}` 改成 `${lam}`（GAE 的均方误差按 λ 缓存，不分 w）：`1 failed`
11. `if ((A > 0 && x > EPS) || (A < 0 && x < -EPS)) r.ok += 1;` 改成 `if ((A > 0 && x > -EPS) || (A < 0 && x < EPS)) r.ok += 1;`（优势是 0 也算符号对）：`2 failed`
12. `  const r = Math.round(Math.abs(x) * 100) / 100;` 改成 `  const r = Math.abs(Math.round(x * 100) / 100);`（负数往 0 舍入，正负不对称）：`2 failed`
13. `export const MT_FILL = { MIN: 0.1, MAX: 0.4 } as const;` 改成 `export const MT_FILL = { MIN: 0.1, MAX: 0.5 } as const;`（最实的格子在暗色的警示色上对比度不到 4.5:1）：`2 failed`
14. `const flat = Math.abs(mtTrueAdv(s, a[t])) < 1e-12;` 改成 `const flat = Math.abs(v) < 1e-12;`（虚线框标成估计是 0 的格子）：`1 failed`
15. `const ACT = (a: string) => (a === 'g' ? '好' : '差');` 改成 `const ACT = (a: string) => (a === 'b' ? '好' : '差');`（好、差标反了）：`2 failed`
16. `<b data-v="cost">{mtCost(kind, m)}</b>` 改成 `<b data-v="cost">{mtCost(kind, 1)}</b>`（代价不跟着 m）：`1 failed`
17. `fillOpacity={sign === 'zero' ? undefined : mtFill(v)} data-hl={kind}` 改成 `fillOpacity={sign === 'zero' ? undefined : mtFill(v)}`（格子不挂联动 key）：`2 failed`
18. `<CreditPlot kind={MT_KINDS[kind]} lam={mtLam(lam)} w={mtW(w)} m={m} />` 改成 `<CreditPlot kind={MT_KINDS[kind]} lam={lam} w={mtW(w)} m={m} />`（把 λ 滑块的档位直接当成 λ）：`1 failed`

第 1 到 8 条是四种估计各自的典型错误（不减 baseline、按轮次分组、步级回报只看一步、最后一轮之后还 bootstrap、递推少了 $\gamma$、critic 偏向 0、兄弟分支不跟着 $m$ 或不从这一轮的状态出发），Task 4 的 Python 一侧有对应的测试。第 18 条是滑块的档位没有换算成 $\lambda$：λ 和 $w$ 的初值档位是 2、值是 0.5，静态渲染的 `data-lam`、`data-w` 就分得出来；$m$ 的档位就是值，拖动以后的传值由 Task 4 的 E2E 查。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面插入一条（接在 Task 1 的 `ToolRlPanel` 后面）：

原文：

```yaml
  - `MlpBackpropStepper`（
```

改成：

```yaml
  - `CreditExplorer`（multi-turn-credit，`client:visible`）：Explorable，四个滑块（做法、λ、critic 的误差 w、兄弟分支数 m）。三轮的搜索任务：每轮发一个查询，好查询找到一篇有用的文档，差查询什么也找不到，三轮以后找到两篇或更多才答得对（R = 1）；策略每轮各以 1/2 选好、差，状态是（第几轮，已经找到几篇）。图里一组 8 条轨迹（8 种走法各一条），每格是这一条在这一轮拿到的优势：正的填主色、负的填警示色，不透明度跟着绝对值（0.1 到 0.4），真实优势是 0 的四格是灰色的虚线框，右边一列是回报。四种做法是轨迹级（回报减组内平均）、锚状态（GiGPO 的步级优势，状态相同的步放进一组）、轮级 GAE（γ = 1，critic 是真的 V 和 1/2 按 w 混合）和分叉比较（自己的回报减去从同一状态出发的 m 条兄弟分支的平均，兄弟分支用固定种子的伪随机数采）；λ 和 w 只影响 GAE，m 只影响分叉。读数是符号对的格子数、真实优势是 0 的格子里拿到非 0 优势的个数、和真实优势的均方误差（在所有可能的组或兄弟分支上精确平均）和代价。估计、示意的 critic、兄弟分支和精确平均在 `src/lib/multi-turn-credit.ts`，和 `solutions/rl-gym/multi_turn_credit.py` 同一套；`CreditPlot`（`kind`、`lam`、`w`、`m`）是不带滑块的那一部分（单元测试用）。联动 key：`traj`、`gigpo`、`gae`、`branch`，当前做法的 key 挂在 24 个格子和前三行读数上。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `mtc__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  115 passed (115)`、`Tests  982 passed (982)`；pytest `753 passed`；`93 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`
Expected：`753 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1301 passed`、`11 skipped`（这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/multi-turn-credit.ts src/components/viz/CreditExplorer.tsx tests/unit/multi-turn-credit.test.tsx | command grep -wE "POMDP|API|SWE|EM|QA|TIR|OOM|ID|EOS|FN|FP|RAG|MSE|LCG|TD"`
Expected：没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/multi-turn-credit.ts src/components/viz/CreditExplorer.tsx tests/unit/multi-turn-credit.test.tsx src/styles/viz.css README.md
git commit -m "feat: CreditExplorer for multi-turn-credit (a three-turn search task where a good query finds one useful document and a bad one finds nothing, and the answer is right with two or more; the policy picks each with probability 1/2 and the state is the turn and the number found; a group of the eight action sequences, one each, is drawn as a heat map of the advantage each trajectory gets on each turn, positive cells filled with the accent colour and negative ones with the warning colour at an opacity that follows the size, the four cells whose true advantage is 0 framed with a grey dashed line; four estimators are switched, the trajectory level, GiGPO's anchor states, turn-level GAE with gamma 1 and a critic that mixes the true V with 1/2, and branching that subtracts the mean return of m siblings forked from the same state and drawn from one fixed pseudo-random stream; the readouts count the cells with the right sign, the zero-advantage cells that get a non-zero one, the mean squared error to the true advantage averaged exactly over all possible groups or siblings (5/32 and 5119/49152 for the two group estimators, 7/24 down to 29/192 for branching, 0 to 1/6 for GAE), and the cost; the numbers are the twins of multi_turn_credit.py)"
```

---

### Task 4: multi-turn-credit 知识点（NumPy 解法 + 页面 + E2E），rl-gym 模块的第六页；六个已有页面加指针，互为 related

**推荐模型：** capable（解法的四种估计要和 Task 3 的 TS 逐格一致，精确均方误差用分数枚举；六个已有页面按原文替换，其中三页是 10a 的）

**Files:**
- Create: `solutions/rl-gym/multi_turn_credit.py`、`solutions/rl-gym/test_multi_turn_credit.py`、`src/content/topics/rl-gym/multi-turn-credit.mdx`、`tests/e2e/multi-turn-credit.spec.ts`
- Modify: `src/content/topics/rl-gym/rl-env-interface.mdx`（「直觉」一节最后一句、`related`）、`src/content/topics/rl-gym/tool-use-rl.mdx`（`toolrl-search-r1` 的追问末尾、`related`）、`src/content/topics/rl-gym/reward-shaping.mdx`（「不展开」的一条、`related`）、`src/content/topics/alignment-rl/prm-orm.mdx`（「PRM 在 RL 里还能怎么用」加一条、`related`）、`src/content/topics/reasoning/bon-beam-mcts.mdx`（「推导」里 MCTS 的第 3 步、`related`）、`src/content/topics/alignment-rl/ppo-clip-gae.mdx`（`ppo-gae-compare` 的答案末尾、`related`）、`tests/e2e/reward-shaping.spec.ts`（`related` 的断言）、`README.md`（联动 key、现有的解法、`pythonpath` 那一句）

**Interfaces:**
- Consumes：Task 3 的 `CreditExplorer`（默认导出）和四个联动 key（`traj`、`gigpo`、`gae`、`branch`）；`solutions/alignment-rl/ppo_clip_gae.py` 的 `gae(rewards, values, gamma, lam)`（只在测试里用，`pytest.ini` 的 `pythonpath` 已经有 `solutions/alignment-rl`）；页面标题「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」（rl-env-interface）、「工具调用 RL：Search-R1、ReTool 与检索结果的掩码」（Task 2）。
- Produces：
  - 页面 `rl-gym/multi-turn-credit`：标题「多轮 credit assignment：轮级优势、锚状态与树形 rollout」，`order: 6`，6 道题 `turncredit-why`（概念）、`turncredit-gae`（计算）、`turncredit-gigpo`（概念）、`turncredit-compare`（对比）、`turncredit-long`（开放）、`turncredit-code`（手撕）；`related: [rl-env-interface, tool-use-rl, reward-shaping, prm-orm, bon-beam-mcts, ppo-clip-gae]`。
  - tool-use-rl 的 `related` 变成 `[rl-env-interface, multi-turn-credit]`，Task 6 再加 env-scaling。
  - `multi_turn_credit.py`：区域里的 `trajectory_adv(returns)`、`step_returns(rewards, gamma)`、`gigpo_step_adv(trajs, gamma=1.0)`、`gigpo_adv(trajs, omega=1.0, gamma=1.0)`、`turn_gae(rewards, values, gamma, lam)`、`expand_to_tokens(turn_adv, lengths)`、`branch_adv(own_return, sibling_returns)`；区域外的 `T`、`GROUP`、`play(actions)`、`true_value(state)`、`true_advantage(state, a)`、`critic(state, w)`、`Lcg`、`siblings(m_max=4, seed=1)`、`group_cells(kind, lam=0.5, w=0.5, m=1)`、`signs(cells)`、`exact_mse(kind, lam, w, m, G=8)`。后面的任务不导入它。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-gym/test_multi_turn_credit.py`：

```python
import itertools
from fractions import Fraction as F

import numpy as np
import pytest
import torch

from multi_turn_credit import (
    GROUP,
    T,
    branch_adv,
    critic,
    exact_mse,
    expand_to_tokens,
    gigpo_adv,
    gigpo_step_adv,
    group_cells,
    play,
    ret,
    siblings,
    signs,
    step_returns,
    trajectory_adv,
    true_advantage,
    true_value,
    turn_gae,
)
from ppo_clip_gae import gae


def rows(cells):
    return [[round(x, 4) for x in r] for r in cells]


def test_the_toy_task_and_its_true_advantages():
    assert GROUP == ["ggg", "ggb", "gbg", "gbb", "bgg", "bgb", "bbg", "bbb"]
    assert play("gbg") == ([(0, 0), (1, 1), (2, 1)], [0.0, 0.0, 1.0])
    assert [ret(a) for a in GROUP] == [1, 1, 1, 0, 1, 0, 0, 0]
    S = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
    assert [true_value(s) for s in S] == [F(1, 2), F(1, 4), F(3, 4), 0, F(1, 2), 1]
    assert [true_advantage(s, "g") for s in S] == [F(1, 4), F(1, 4), F(1, 4), 0, F(1, 2), 0]
    assert [true_advantage(s, "b") for s in S] == [-F(1, 4), -F(1, 4), -F(1, 4), 0, -F(1, 2), 0]


def test_identical_trajectories_get_zero_advantage_under_both_group_estimators():
    same = [play("gbg")] * 4
    assert trajectory_adv([ret("gbg")] * 4).tolist() == [0.0] * 4
    assert gigpo_step_adv(same) == [[0.0] * T] * 4
    assert gigpo_adv(same) == [[0.0] * T] * 4


def test_two_trajectories_meeting_in_one_state():
    # 本页「推导」一节的例子：好差好和差好差在 t = 2 时都处在 (2, 1)，一个选好查询拿到 1，一个选差查询拿到 0
    trajs = [play("gbg"), play("bgb")]
    assert trajectory_adv([1, 0]).tolist() == [0.5, -0.5]
    # t = 1 时的 (1, 1) 和 (1, 0) 各只出现一次：步级优势是 0；轨迹级给 t = 1 的差查询 +0.5、好查询 −0.5，符号都反了
    assert gigpo_step_adv(trajs) == [[0.5, 0.0, 0.5], [-0.5, 0.0, -0.5]]
    assert true_advantage((1, 1), "b") < 0 < true_advantage((1, 0), "g")
    # 只按轮次分组（状态里只留 t）时，t = 1 的两步也被放进一组，得到 ±0.5
    by_turn = [([(t,) for t, _ in st], rw) for st, rw in trajs]
    assert gigpo_step_adv(by_turn) == [[0.5, 0.5, 0.5], [-0.5, -0.5, -0.5]]
    # GiGPO 的优势是两者相加，ω = 1
    assert gigpo_adv(trajs) == [[1.0, 0.5, 1.0], [-1.0, -0.5, -1.0]]
    assert gigpo_adv(trajs, omega=0.0) == [[0.5] * 3, [-0.5] * 3]


def test_a_state_seen_twice_in_one_trajectory_is_one_group_and_discounting_is_per_step():
    # 一条轨迹在 t = 0 和 t = 2 回到同一个状态 "A"：γ = 0.5 时这两步的步级回报是 0.25 和 1，和另一条在 "A" 的 0 放进同一组
    trajs = [(["A", "B", "A"], [0.0, 0.0, 1.0]), (["A", "C", "D"], [0.0, 0.0, 0.0])]
    assert step_returns([0.0, 0.0, 1.0], 0.5) == [0.25, 0.5, 1.0]
    a = gigpo_step_adv(trajs, gamma=0.5)
    m = (0.25 + 1.0 + 0.0) / 3
    assert a == [[0.25 - m, 0.0, 1.0 - m], [0.0 - m, 0.0, 0.0]]


def test_the_figure_group_under_each_estimator():
    assert rows(group_cells("traj")) == [[0.5] * 3, [0.5] * 3, [0.5] * 3, [-0.5] * 3, [0.5] * 3, [-0.5] * 3, [-0.5] * 3, [-0.5] * 3]
    gig = [[0.5, 0.25, 0], [0.5, 0.25, 0], [0.5, 0.25, 0.5], [-0.5, -0.75, -0.5], [0.5, 0.75, 0.5], [-0.5, -0.25, -0.5], [-0.5, -0.25, 0], [-0.5, -0.25, 0]]
    assert rows(group_cells("gigpo")) == gig
    # 这一组正好是 8 种走法各一条：组内平均就是 V(s)，和 critic 准确、λ = 1 的轮级 GAE 一样
    assert rows(group_cells("gae", lam=1.0, w=0.0)) == gig
    assert rows(group_cells("gae")) == [[0.25] * 3, [0.25] * 3, [0.1875, 0.125, 0.5], [-0.0625, -0.375, -0.5], [0.0625, 0.375, 0.5], [-0.1875, -0.125, -0.5], [-0.25] * 3, [-0.25] * 3]
    assert rows(group_cells("branch")) == [[0, 0, 0], [0, 0, 0], [1, 0, 1], [0, -1, -1], [0, 1, 0], [-1, 0, 0], [0, 0, 0], [0, 0, 0]]
    assert rows(group_cells("branch", m=4))[4] == [0.5, 0.75, 0.5]


def test_gae_lambda_one_is_return_minus_v_and_lambda_zero_with_exact_critic_is_the_true_advantage():
    for a in GROUP:
        st, rw = play(a)
        v = [critic(s, 0.5) for s in st]
        assert turn_gae(rw, v, 1.0, 1.0) == pytest.approx([sum(rw[t:]) - v[t] for t in range(T)])
        assert turn_gae(rw, [critic(s, 0.0) for s in st], 1.0, 0.0) == pytest.approx([float(true_advantage(s, x)) for s, x in zip(st, a)])
    # 最后一轮之后不 bootstrap；γ 每过一轮乘一次
    assert turn_gae([0.0, 0.0, 1.0], [0.5, 0.25, 0.5], 0.9, 0.5) == pytest.approx([-0.08375, 0.425, 0.5])
    assert [critic((2, 2), w) for w in (0.0, 0.5, 1.0)] == [1.0, 0.75, 0.5]


def test_turn_gae_is_token_gae_with_one_step_per_turn():
    rng = np.random.default_rng(0)
    r, v = rng.normal(size=5), rng.normal(size=5)
    for gamma, lam in [(1.0, 1.0), (0.9, 0.5), (1.0, 0.0)]:
        ref, _ = gae(torch.tensor(r[None]), torch.tensor(v[None]), torch.ones(1, 5, dtype=torch.float64), gamma, lam)
        assert turn_gae(r.tolist(), v.tolist(), gamma, lam) == pytest.approx(ref[0].tolist())
    assert expand_to_tokens([0.5, -0.25], [2, 3]).tolist() == [0.5, 0.5, -0.25, -0.25, -0.25]


def test_siblings_come_from_one_fixed_stream_and_branching_is_unbiased():
    sibs = siblings()
    assert [r[:2] for r in sibs[0]] == [["ggb", "bbg"], ["gg", "bg"], ["b", "g"]]
    assert [r[:2] for r in sibs[4]] == [["bgg", "bgg"], ["bb", "gb"], ["g", "b"]]
    assert all(len(sibs[i][t]) == 4 and all(len(c) == T - t for c in sibs[i][t]) for i in range(8) for t in range(T))
    assert branch_adv(1.0, [0.0, 1.0]) == 0.5
    # 在 t 时的状态选了动作 a 以后：自己的续写和 m 条兄弟分支都按策略采，平均起来正好是 A(s, a)
    for m in (1, 2):
        for t in range(T):
            for prefix in itertools.product("gb", repeat=t + 1):
                p = "".join(prefix)
                ends = ["".join(e) for e in itertools.product("gb", repeat=T - t - 1)]
                rest = ["".join(e) for e in itertools.product("gb", repeat=T - t)]
                vals = [branch_adv(ret(p + e), [ret(p[:t] + c) for c in tup]) for e in ends for tup in itertools.product(rest, repeat=m)]
                st = play(p + "g" * (T - t - 1))[0][t]
                assert np.mean(vals) == pytest.approx(float(true_advantage(st, p[t])))


def test_signs_on_the_figure_group():
    assert signs(group_cells("traj")) == (16, 20, 4, 4)
    assert signs(group_cells("gigpo")) == (16, 20, 0, 4)
    assert [signs(group_cells("branch", m=m))[0] for m in (1, 2, 3, 4)] == [6, 12, 13, 13]
    assert signs(group_cells("gae", lam=0.0, w=0.0)) == (20, 20, 0, 4)
    assert signs(group_cells("gae", lam=0.0, w=1.0)) == (4, 20, 4, 4)
    assert signs(group_cells("gae")) == (16, 20, 4, 4)


def test_exact_mean_squared_errors():
    assert exact_mse("traj") == F(5, 32)
    assert exact_mse("gigpo") == F(5119, 49152)
    assert exact_mse("traj", G=2) == F(1, 8)
    assert exact_mse("gigpo", G=2) == F(19, 192)
    assert [exact_mse("branch", m=m) for m in (1, 2, 3, 4)] == [F(7, 24), F(19, 96), F(1, 6), F(29, 192)]
    # 本页「推导」一节的 5/48 + 3/(16m)：5/48 是自己后面各轮的随机性，3/16 是兄弟分支回报的方差
    assert all(exact_mse("branch", m=m) == F(5, 48) + F(3, 16 * m) for m in (1, 2, 3, 4))
    grid = {(0, 0): 0, (0, 1): F(5, 48), (F(1, 2), F(1, 2)): F(49, 1536), (1, 0): F(1, 12), (1, 1): F(1, 6), (F(1, 2), 0): F(1, 48)}
    for (w, lam), want in grid.items():
        assert exact_mse("gae", lam=F(lam), w=F(w)) == want


def test_exact_mse_matches_brute_force_over_groups_of_three():
    # 组里另外两条：枚举 8 × 8 种有序的可能，用上面的 trajectory_adv 和 gigpo_step_adv 算，和按组合加权的精确值一样
    for kind in ("traj", "gigpo"):
        tot = 0.0
        for own in GROUP:
            st = play(own)[0]
            target = [float(true_advantage(s, a)) for s, a in zip(st, own)]
            for others in itertools.product(GROUP, repeat=2):
                grp = [own, *others]
                row = [float(trajectory_adv([ret(a) for a in grp])[0])] * T if kind == "traj" else gigpo_step_adv([play(a) for a in grp])[0]
                tot += sum((x - y) ** 2 for x, y in zip(row, target))
        assert tot / (8 * 64 * T) == pytest.approx(float(exact_mse(kind, G=3)))
```

`test_the_figure_group_under_each_estimator` 锁的是 Task 3 图里八条走法在四种估计下的格子，和 `tests/unit/multi-turn-credit.test.tsx` 锁的是同一组数；正负号的计数和精确均方误差（$5/32$、$5119/49152$、$5/48 + 3/(16m)$、GAE 的 25 个格点里的 6 个）两边各锁一次。`test_turn_gae_is_token_gae_with_one_step_per_turn` 拿 `ppo_clip_gae.gae` 核对轮级 GAE：一轮当一步，两者在三组 $(\gamma, \lambda)$ 上一样。最后一个测试在 $G = 3$ 上逐个枚举所有的组，核对 `exact_mse` 按组合加权的写法。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-gym/test_multi_turn_credit.py`
Expected：`ModuleNotFoundError: No module named 'multi_turn_credit'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-gym/multi_turn_credit.py`：

```python
"""多轮 credit assignment 的玩具：三轮的搜索任务，四种优势估计。
每一轮发一个查询：好查询（g）找到一篇有用的文档，差查询（b）什么也找不到；三轮以后找到两篇或更多才答得对，奖励 1，否则 0。
策略每轮各以 1/2 选 g 和 b，状态是（第几轮 t，已经找到几篇 h）。图里的一组是 8 种走法各一条，
估计、示意的 critic、兄弟分支用的伪随机数和精确平均都和 src/lib/multi-turn-credit.ts 一样。"""
import itertools
import math
from fractions import Fraction

import numpy as np

T = 3
ACTIONS = ("g", "b")
GROUP = ["".join(p) for p in itertools.product(ACTIONS, repeat=T)]  # ggg、ggb、…、bbb


def play(actions):
    # 每一轮开始时的状态 (t, h) 和每一轮的奖励（只有最后一轮可能是 1）
    h, states = 0, []
    for t, a in enumerate(actions):
        states.append((t, h))
        h += a == "g"
    return states, [0.0] * (len(actions) - 1) + [1.0 if h >= 2 else 0.0]


def true_value(state):
    # 均匀策略下的 V(s)：从这一轮起所有走法的平均回报（分数，精确）
    t, h = state
    rest = ["".join(p) for p in itertools.product(ACTIONS, repeat=T - t)]
    return Fraction(sum(h + r.count("g") >= 2 for r in rest), len(rest))


def true_advantage(state, a):
    # A(s, a) = Q(s, a) − V(s)；环境是确定的，Q 就是下一个状态的 V（最后一轮是奖励）
    t, h = state
    h2 = h + (a == "g")
    q = Fraction(int(h2 >= 2)) if t == T - 1 else true_value((t + 1, h2))
    return q - true_value(state)


# @region:main
def trajectory_adv(returns):
    # @step:1 轨迹级（GRPO，不除标准差）：整条轨迹一个数，每一轮都用它
    r = np.asarray(returns, dtype=float)
    return r - r.mean()  # @hl:traj


def step_returns(rewards, gamma):
    # 从第 t 轮起的折扣回报
    out, g = [0.0] * len(rewards), 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + gamma * g
        out[t] = g
    return out


def gigpo_step_adv(trajs, gamma=1.0):
    # @step:2 锚状态：所有轨迹里状态相同的步放进一组，步级回报减去组内平均
    # trajs 里每条是 (states, rewards)，状态要能当 dict 的 key
    # 不同轮的步，只要状态相同也在一组
    rets = [step_returns(rw, gamma) for _, rw in trajs]
    groups = {}
    for (states, _), ret in zip(trajs, rets):
        for s, g in zip(states, ret):
            groups.setdefault(s, []).append(g)
    mean = {s: float(np.mean(v)) for s, v in groups.items()}
    out = []
    for (states, _), ret in zip(trajs, rets):
        # ⚠️ 只出现一次的状态，组里只有自己，步级优势是 0
        out.append([g - mean[s] for s, g in zip(states, ret)])  # @hl:gigpo
    return out


def gigpo_adv(trajs, omega=1.0, gamma=1.0):
    # GiGPO 用的优势：轨迹级的加上 ω 乘上步级的
    ep = trajectory_adv([sum(rw) for _, rw in trajs])
    st = gigpo_step_adv(trajs, gamma)
    return [[e + omega * a for a in row] for e, row in zip(ep, st)]


def turn_gae(rewards, values, gamma, lam):
    # @step:3 轮级 GAE：一轮是一步，δ_t = r_t + γV(s_{t+1}) − V(s_t)，最后一轮之后的 V 取 0
    adv, next_v, next_a = [0.0] * len(rewards), 0.0, 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_v - values[t]
        next_a = delta + gamma * lam * next_a  # @hl:gae
        adv[t], next_v = next_a, values[t]
    return adv


def expand_to_tokens(turn_adv, lengths):
    # 💡 一轮里的 token 共用这一轮的优势
    return np.repeat(np.asarray(turn_adv, dtype=float), lengths)


def branch_adv(own_return, sibling_returns):
    # @step:4 分叉：从这一轮开始时的状态再跑几条兄弟分支，自己的回报减去它们的平均
    return own_return - float(np.mean(sibling_returns))  # @hl:branch
# @endregion


def critic(state, w):
    # 示意的 critic：w = 0 时是真的 V，w = 1 时对每个状态都给起点的价值 1/2
    return (1 - w) * float(true_value(state)) + w * float(true_value((0, 0)))


class Lcg:
    # 兄弟分支用的伪随机数：x ← (75x + 74) mod 65537，x < 32769 时是 g
    def __init__(self, seed=1):
        self.x = seed

    def action(self):
        self.x = (75 * self.x + 74) % 65537
        return "g" if self.x < 32769 else "b"


def siblings(m_max=4, seed=1):
    # sibs[i][t][j]：第 i 条轨迹在第 t 轮的第 j 条兄弟分支从第 t 轮起的动作（前面照抄自己的）
    rng = Lcg(seed)
    return [[["".join(rng.action() for _ in range(T - t)) for _ in range(m_max)] for t in range(T)] for _ in GROUP]


def ret(actions):
    # 一条走法的回报（整数 0 或 1）
    return int(sum(play(actions)[1]))


def group_cells(kind, lam=0.5, w=0.5, m=1, group=GROUP):
    # 一组轨迹每一轮的优势，kind 是 traj、gigpo、gae、branch（分叉只用于图里那一组）
    trajs = [play(a) for a in group]
    if kind == "traj":
        return [[float(x)] * T for x in trajectory_adv([sum(rw) for _, rw in trajs])]
    if kind == "gigpo":
        return gigpo_step_adv(trajs)
    if kind == "gae":
        return [turn_gae(rw, [critic(s, w) for s in st], 1.0, lam) for st, rw in trajs]
    sibs = siblings()
    return [[branch_adv(ret(a), [ret(a[:t] + c) for c in sibs[i][t][:m]]) for t in range(T)] for i, a in enumerate(group)]


def signs(cells, group=GROUP):
    # (真实优势不是 0 的格子里符号对的, 这样的格子数, 真实优势是 0 的格子里估计不是 0 的, 这样的格子数)
    ok = n = flat_nonzero = flat = 0
    for a, row in zip(group, cells):
        for s, act, x in zip(play(a)[0], a, row):
            A = true_advantage(s, act)
            if A == 0:
                flat += 1
                flat_nonzero += abs(x) > 1e-12
            else:
                n += 1
                ok += (A > 0 and x > 1e-12) or (A < 0 and x < -1e-12)
    return ok, n, flat_nonzero, flat


def _compositions(n, k):
    # 把 n 分成 k 个非负整数的所有方式
    if k == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in _compositions(n - i, k - 1):
            yield (i,) + rest


def exact_mse(kind, lam=Fraction(1, 2), w=Fraction(1, 2), m=1, G=8):
    # (Â − A^π)² 的精确平均（分数）：自己是 8 种走法里的任一种，每一轮权重一样；
    # 轨迹级和锚状态在组里另外 G − 1 条独立采样的所有可能上平均，分叉在 m 条兄弟分支的所有可能上平均
    total = Fraction(0)
    for own in GROUP:
        states, rw = play(own)
        target = [true_advantage(s, a) for s, a in zip(states, own)]
        if kind in ("traj", "gigpo"):
            for c in _compositions(G - 1, len(GROUP)):
                p = Fraction(math.factorial(G - 1), math.prod(math.factorial(x) for x in c)) / len(GROUP) ** (G - 1)
                grp = [own] + [GROUP[k] for k in range(len(GROUP)) for _ in range(c[k])]
                rets = [Fraction(ret(a)) for a in grp]
                if kind == "traj":
                    row = [rets[0] - sum(rets) / G] * T
                else:
                    groups = {}
                    for a, r in zip(grp, rets):
                        for s in play(a)[0]:
                            groups.setdefault(s, []).append(r)
                    row = [rets[0] - sum(groups[s]) / len(groups[s]) for s in states]
                total += p * sum((x - y) ** 2 for x, y in zip(row, target))
        elif kind == "gae":
            vals = [(1 - w) * true_value(s) + w * true_value((0, 0)) for s in states]
            adv, next_v, next_a = [Fraction(0)] * T, Fraction(0), Fraction(0)
            for t in reversed(range(T)):
                next_a = Fraction(int(rw[t])) + next_v - vals[t] + lam * next_a
                adv[t], next_v = next_a, vals[t]
            total += sum((x - y) ** 2 for x, y in zip(adv, target))
        else:
            r = Fraction(ret(own))
            for t in range(T):
                rest = ["".join(p) for p in itertools.product(ACTIONS, repeat=T - t)]
                acc = Fraction(0)
                for tup in itertools.product(rest, repeat=m):
                    acc += (r - Fraction(sum(ret(own[:t] + c) for c in tup), m) - target[t]) ** 2
                total += acc / len(rest) ** m
    return total / (len(GROUP) * T)
```

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-gym/test_multi_turn_credit.py`
Expected：`11 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-gym/test_multi_turn_credit.py`（在仓库根目录跑，CI 版本的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`11 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/rl-gym/test_multi_turn_credit.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/rl-gym/multi_turn_credit.py .superpowers/sdd/10b-logs/multi_turn_credit.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. `    return r - r.mean()  # @hl:traj` 改成 `    return r  # @hl:traj`（轨迹级不减组内平均）：`5 failed`
2. `    rets = [step_returns(rw, gamma) for _, rw in trajs]` 改成 `    rets = [[sum(rw)] * len(rw) for _, rw in trajs]`（步级回报换成整条轨迹的回报，$\gamma < 1$ 时就不对）：`1 failed`
3. `        g = rewards[t] + gamma * g` 改成 `        g = rewards[t]`（步级回报只看这一步的奖励）：`5 failed`
4. `    adv, next_v, next_a = [0.0] * len(rewards), 0.0, 0.0` 改成 `    adv, next_v, next_a = [0.0] * len(rewards), values[-1], 0.0`（最后一轮之后还接着 bootstrap）：`4 failed`
5. `        next_a = delta + gamma * lam * next_a  # @hl:gae` 改成 `        next_a = delta + lam * next_a  # @hl:gae`（递推里少了 $\gamma$）：`2 failed`
6. `        adv[t], next_v = next_a, values[t]` 改成 `        adv[t], next_v = next_a, 0.0`（从不 bootstrap，δ 里的下一个状态的价值总是 0）：`4 failed`
7. `    return own_return - float(np.mean(sibling_returns))  # @hl:branch` 改成 `    return own_return - float(np.mean(sibling_returns + [own_return]))  # @hl:branch`（自己的回报也算进 baseline，估计有偏）：`2 failed`
8. `    return np.repeat(np.asarray(turn_adv, dtype=float), lengths)` 改成 `    return np.repeat(np.asarray(turn_adv, dtype=float) / np.asarray(lengths), lengths)`（一轮的优势按 token 数平分）：`1 failed`
9. `    return [[e + omega * a for a in row] for e, row in zip(ep, st)]` 改成 `    return [[omega * a for a in row] for e, row in zip(ep, st)]`（丢掉轨迹级的一项）：`1 failed`
10. `    return (1 - w) * float(true_value(state)) + w * float(true_value((0, 0)))` 改成 `    return (1 - w) * float(true_value(state))`（critic 的误差朝 0 偏）：`3 failed`
11. `        self.x = (75 * self.x + 74) % 65537` 改成 `        self.x = (75 * self.x + 74) % 65536`（伪随机数和 TS 那边不一样）：`3 failed`
12. `    return [[["".join(rng.action() for _ in range(T - t)) for _ in range(m_max)] for t in range(T)] for _ in GROUP]` 改成 `    return [[["".join(rng.action() for _ in range(T)) for _ in range(m_max)] for t in range(T)] for _ in GROUP]`（兄弟分支总是从头跑满三轮）：`3 failed`
13. `                p = Fraction(math.factorial(G - 1), math.prod(math.factorial(x) for x in c)) / len(GROUP) ** (G - 1)` 改成 `                p = Fraction(1, len(GROUP) ** (G - 1))`（每种组合等概率，漏了多项式系数）：`2 failed`
14. `    q = Fraction(int(h2 >= 2)) if t == T - 1 else true_value((t + 1, h2))` 改成 `    q = Fraction(int(h2 >= 2)) if t == T - 1 else true_value((t + 1, h))`（Q 里用了没走这一步的状态）：`6 failed`
15. `        out.append([g - mean[s] for s, g in zip(states, ret)])  # @hl:gigpo` 改成 `        out.append([g - mean[states[0]] for s, g in zip(states, ret)])  # @hl:gigpo`（每一步都减去起点那一组的平均）：`5 failed`
16. `    mean = {s: float(np.mean(v)) for s, v in groups.items()}` 改成 `    mean = {s: float(np.mean([x for k, v in groups.items() if k[0] == s[0] for x in v])) for s in groups}`（组内平均按轮次算，同一轮的步不管状态都放进一组）：`4 failed`
17. `    return [[e + omega * a for a in row] for e, row in zip(ep, st)]` 改成 `    return [[omega * e + a for a in row] for e, row in zip(ep, st)]`（权重乘到了轨迹级的一项上）：`1 failed`

第 1、7、15 条是减错了 baseline（轨迹级不减组内平均、分叉把自己的回报也算进 baseline、每一步都减起点那一组的平均），第 2、3 条是步级回报算错，第 16、9、17 条是 GiGPO 的分组和两项的权重（按轮次分组而不是按相同的状态、丢掉轨迹级的一项、$\omega$ 乘错了项），第 4 到 6 条是轮级 GAE 的递推和终止（最后一轮之后不能 bootstrap，$\gamma$ 按轮乘），第 8 条是一轮的优势展开到 token，第 10 到 14 条是图里的 critic、兄弟分支和精确平均。第 1、3、4、5、10、13 条和 Task 3 的第 1、3、4、5、6、9 条是同一类错误，第 16 条和 Task 3 的第 2 条都是按轮次分组，两边的测试都抓得住。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/multi-turn-credit.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/multi-turn-credit/';
const TITLE = '「多轮 credit assignment：轮级优势、锚状态与树形 rollout」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  traj: 'return r - r.mean()',
  gigpo: 'out.append([g - mean[s] for s, g in zip(states, ret)])',
  gae: 'next_a = delta + gamma * lam * next_a',
  branch: 'return own_return - float(np.mean(sibling_returns))',
} as const;
const KINDS = ['traj', 'gigpo', 'gae', 'branch'] as const;
const S = { kind: '做法', lam: 'λ（GAE）', w: 'critic 的误差 w（GAE）', m: '兄弟分支数 m（分叉）' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });

/** 把「做法」滑块拨到第 i 种（0 轨迹级、1 锚状态、2 轮级 GAE、3 分叉） */
async function kind(fig: Locator, i: number) {
  const s = slider(fig, 'kind');
  await s.press('Home');
  for (let j = 0; j < i; j++) await s.press('ArrowRight');
}

const cell = (fig: Locator, traj: string, t: number) => fig.locator(`.mtc__traj[data-traj="${traj}"] .mtc__cell[data-t="${t}"]`);

test('the trajectory level starts at 16 of 20 and ±0.5 on the four zero cells, and each estimator changes the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const box = fig.locator('.mtc');
  await expect(box).toHaveAttribute('data-kind', 'traj');
  await expect(box).toHaveAttribute('data-lam', '0.5');
  await expect(box).toHaveAttribute('data-w', '0.5');
  await expect(box).toHaveAttribute('data-m', '1');
  for (const [k, text] of [['kind', '轨迹级（GRPO）'], ['lam', '0.5'], ['w', '0.5'], ['m', '1']] as const) await expect(slider(fig, k), k).toHaveAttribute('aria-valuetext', text);
  await expect(fig.locator('.mtc__cell')).toHaveCount(24);
  await expect(fig.locator('.mtc__cell--flat')).toHaveCount(4);
  await expect(v('sign')).toHaveText('16 / 20');
  await expect(v('flat')).toHaveText('4 / 4');
  await expect(v('mse')).toHaveText('0.156');
  await expect(v('cost')).toHaveText('不加 rollout，不要 critic');
  // 好差好在 t = 1 选了差查询，轨迹级给它 +0.50
  await expect(cell(fig, 'gbg', 1)).toHaveAttribute('data-a', '+0.50');

  await kind(fig, 1);
  await expect(box).toHaveAttribute('data-kind', 'gigpo');
  await expect(slider(fig, 'kind')).toHaveAttribute('aria-valuetext', '锚状态（GiGPO）');
  await expect(v('sign')).toHaveText('16 / 20');
  await expect(v('flat')).toHaveText('0 / 4');
  await expect(v('mse')).toHaveText('0.104');
  // 锚状态比的是回报减去同一状态的平均：好差好在 t = 1 的 (1, 1) 拿到 1 − 3/4，差好好在 t = 2 的 (2, 1) 拿到 1 − 1/2
  await expect(cell(fig, 'gbg', 1)).toHaveAttribute('data-a', '+0.25');
  await expect(cell(fig, 'bgg', 2)).toHaveAttribute('data-a', '+0.50');
  await expect(cell(fig, 'ggg', 2)).toHaveAttribute('data-a', '0');

  await kind(fig, 2);
  await expect(slider(fig, 'kind')).toHaveAttribute('aria-valuetext', '轮级 GAE');
  await expect(v('sign')).toHaveText('16 / 20');
  await expect(v('mse')).toHaveText('0.032');
  await expect(v('cost')).toHaveText('要训一个 critic');
  await expect(cell(fig, 'gbg', 0)).toHaveAttribute('data-a', '+0.19');
  await expect(cell(fig, 'gbg', 1)).toHaveAttribute('data-a', '+0.13');

  await kind(fig, 3);
  await expect(slider(fig, 'kind')).toHaveAttribute('aria-valuetext', '分叉比较');
  await expect(v('sign')).toHaveText('6 / 20');
  await expect(v('mse')).toHaveText('0.292');
  await expect(v('cost')).toHaveText('每条轨迹多跑 6 轮，要能从中间状态分叉');
  await expect(fig.locator('.mtc__cell--zero')).toHaveCount(18);
  expect(errors).toEqual([]);
});

test('λ, w and m at both ends move the cells and the readouts', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  const box = fig.locator('.mtc');
  await kind(fig, 2);
  // critic 准确、λ = 0：每一格都是真实优势
  await slider(fig, 'lam').press('Home');
  await slider(fig, 'w').press('Home');
  await expect(box).toHaveAttribute('data-lam', '0');
  await expect(box).toHaveAttribute('data-w', '0');
  await expect(slider(fig, 'lam')).toHaveAttribute('aria-valuetext', '0');
  await expect(slider(fig, 'w')).toHaveAttribute('aria-valuetext', '0');
  await expect(v('sign')).toHaveText('20 / 20');
  await expect(v('flat')).toHaveText('0 / 4');
  await expect(v('mse')).toHaveText('0.000');
  await expect(cell(fig, 'gbg', 1)).toHaveAttribute('data-a', '−0.25');
  // critic 对每个状态都给 1/2：前两轮全是 0
  await slider(fig, 'w').press('End');
  await expect(box).toHaveAttribute('data-w', '1');
  await expect(slider(fig, 'w')).toHaveAttribute('aria-valuetext', '1');
  await expect(v('sign')).toHaveText('4 / 20');
  await expect(v('mse')).toHaveText('0.083');
  await expect(cell(fig, 'gbg', 1)).toHaveAttribute('data-a', '0');
  // λ = 1：回报减去 1/2
  await slider(fig, 'lam').press('End');
  await expect(box).toHaveAttribute('data-lam', '1');
  await expect(slider(fig, 'lam')).toHaveAttribute('aria-valuetext', '1');
  await expect(v('mse')).toHaveText('0.167');
  await expect(cell(fig, 'gbg', 1)).toHaveAttribute('data-a', '+0.50');
  // 分叉：m 从 1 到 4
  await kind(fig, 3);
  await slider(fig, 'm').press('End');
  await expect(box).toHaveAttribute('data-m', '4');
  await expect(slider(fig, 'm')).toHaveAttribute('aria-valuetext', '4');
  await expect(v('sign')).toHaveText('13 / 20');
  await expect(v('mse')).toHaveText('0.151');
  await expect(v('cost')).toHaveText('每条轨迹多跑 24 轮，要能从中间状态分叉');
  await expect(cell(fig, 'bgg', 1)).toHaveAttribute('data-a', '+0.75');
  await slider(fig, 'm').press('Home');
  await expect(slider(fig, 'm')).toHaveAttribute('aria-valuetext', '1');
  await expect(v('mse')).toHaveText('0.292');
  // λ、w 只影响 GAE，m 只影响分叉
  await kind(fig, 0);
  await expect(v('mse')).toHaveText('0.156');
  await expect(slider(fig, 'kind')).toHaveAttribute('aria-valuetext', '轨迹级（GRPO）');
  await slider(fig, 'kind').press('End');
  await expect(slider(fig, 'kind')).toHaveAttribute('aria-valuetext', '分叉比较');
});

test('each linked line lights the 24 cells and three readouts of its estimator, and only itself under another one', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const [i, key] of KINDS.entries()) {
    const fig = await open(page);
    await kind(fig, i);
    const line = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    // 24 格 + 读数前三行 + 代码一行
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(28);
    await expect(fig.locator('.mtc__row[data-hl-on]'), key).toHaveCount(3);
  }
  const fig = await open(page);
  const line = page.locator(`${CODE} .ac__ln[data-hl="gae"]`);
  await line.scrollIntoViewIfNeeded();
  await point(line.locator('span').first(), mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(1);
  await expect(fig.locator('.mtc__cell rect[data-hl-on]')).toHaveCount(0);
});

test('pointing at a cell lights its estimator’s line of code, and the cost row lights nothing', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const [i, key] of KINDS.entries()) {
    const fig = await open(page);
    await kind(fig, i);
    const target = cell(fig, 'gbg', 2).locator('rect');
    await target.scrollIntoViewIfNeeded();
    await point(target, mobile);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`), key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(28);
  }
  const fig = await open(page);
  const cost = fig.locator('.mtc__row').nth(3);
  await expect(cost).not.toHaveAttribute('data-hl');
  await point(cost, mobile);
  await expect(page.locator('[data-hl-on]')).toHaveCount(0);
});

test('the code is the four estimators, and the page has six questions with one 对比 and one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/multi_turn_credit.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def trajectory_adv(returns):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5); // 4 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页');
  await expect(page.locator('.article')).toContainText('「Actor-critic：critic、TD 误差与 n 步回报」那一页');
});

test('positive cells take the accent colour, negative ones the warning colour and zero-advantage cells a dashed frame, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeDasharray') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const pos = cell(fig, 'ggg', 0).locator('rect');
  const neg = cell(fig, 'bbb', 0).locator('rect');
  await expect(cell(fig, 'ggg', 0)).toHaveClass(/mtc__cell--pos/);
  await expect(cell(fig, 'bbb', 0)).toHaveClass(/mtc__cell--neg/);
  expect(await style(pos, 'fill')).toBe(await tokenColor(page, '--accent'));
  expect(await style(neg, 'fill')).toBe(await tokenColor(page, '--warn'));
  await expect(pos).toHaveAttribute('fill-opacity', '0.25');
  const flat = cell(fig, 'ggg', 2);
  await expect(flat).toHaveClass(/mtc__cell--flat/);
  expect(await style(flat.locator('rect'), 'stroke')).toBe(await tokenColor(page, '--viz-muted'));
  expect(await style(flat.locator('rect'), 'strokeDasharray')).not.toBe('none');
  expect(await style(cell(fig, 'ggg', 1).locator('rect'), 'strokeDasharray')).toBe('none');
});

/** 图里不在自己位置上的字：出了画板，格子里的字出了格子，走法和回报压到格子上 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.mtc svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    const inside = (b: DOMRect, r: { x: number; y: number; width: number; height: number }) =>
      b.x >= r.x - 0.5 && b.y >= r.y - 0.5 && b.x + b.width <= r.x + r.width + 0.5 && b.y + b.height <= r.y + r.height + 0.5;
    for (const t of svg.querySelectorAll<SVGTextElement>('text')) if (!inside(t.getBBox(), vb)) out.push(`画板：${t.textContent}`);
    for (const c of svg.querySelectorAll('.mtc__cell')) {
      const r = c.querySelector('rect')!.getBBox();
      for (const t of c.querySelectorAll<SVGTextElement>('text')) if (!inside(t.getBBox(), r)) out.push(`格子：${t.textContent}`);
    }
    for (const g of svg.querySelectorAll('.mtc__traj')) {
      const rects = [...g.querySelectorAll('rect')].map((r) => r.getBBox());
      const left = Math.min(...rects.map((b) => b.x));
      const right = Math.max(...rects.map((b) => b.x + b.width));
      const lab = g.querySelector<SVGTextElement>('.mtc__lab')!.getBBox();
      const ret = g.querySelector<SVGTextElement>('.mtc__r')!.getBBox();
      if (lab.x + lab.width > left - 1) out.push(`走法：${g.getAttribute('data-traj')}`);
      if (ret.x < right + 1) out.push(`回报：${g.getAttribute('data-traj')}`);
    }
    return out;
  });
}

test('the figure fits, and every label stays in its cell and on the board, for each estimator and at both ends of the sliders', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.mtc');
  for (let i = 0; i < KINDS.length; i++) {
    await kind(fig, i);
    await expect(box).toHaveAttribute('data-kind', KINDS[i]);
    expect(await stray(fig), KINDS[i]).toEqual([]);
  }
  for (const key of ['Home', 'End'] as const) {
    await kind(fig, 2);
    await slider(fig, 'lam').press(key);
    await slider(fig, 'w').press(key);
    await expect(box).toHaveAttribute('data-lam', key === 'Home' ? '0' : '1');
    await expect(box).toHaveAttribute('data-w', key === 'Home' ? '0' : '1');
    expect(await stray(fig), `gae ${key}`).toEqual([]);
    await kind(fig, 3);
    await slider(fig, 'm').press(key);
    await expect(box).toHaveAttribute('data-m', key === 'Home' ? '1' : '4');
    expect(await stray(fig), `branch ${key}`).toEqual([]);
  }
  await expectFiguresFit(page);
});

test('six pages point here and list it as related, and multi-turn-credit is the sixth page of rl-gym', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['bon-beam-mcts', 'ppo-clip-gae', 'prm-orm', 'reward-shaping', 'rl-env-interface', 'tool-use-rl']);
  for (const p of ['rl-gym/rl-env-interface/', 'rl-gym/tool-use-rl/', 'rl-gym/reward-shaping/', 'alignment-rl/prm-orm/', 'reasoning/bon-beam-mcts/', 'alignment-rl/ppo-clip-gae/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
    await expect(page.locator('#related a[href$="rl-gym/multi-turn-credit/"]'), p).toHaveCount(1);
  }
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 6)).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping', 'code-env-hacking', 'tool-use-rl', 'multi-turn-credit']);
  await expect(page.locator('article[data-topic="multi-turn-credit"]')).toContainText('6 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 3 的结构数：当前做法的 key 挂在 24 个格子的 `rect`、三行读数上，代码里一行，共 28 个；换一种做法以后，原来那个 key 只剩代码里的一行。成本那一行不带 key，指上去不亮任何东西。「图放得下」那条测试在四种做法、λ 和 $w$ 的两端、$m$ 的两端下用 `getBBox` 查每个 SVG 文字（D43）：不出画板，格子里的状态和优势不出自己的格子，走法和回报不压到格子上。规划时把格子的高度改成 12、回报一列左移以后，这条测试报出 24 个格子的字和 8 个回报。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改已有页面之前跑。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/multi-turn-credit.spec.ts`
Expected：`93 page(s) built`；`16 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-gym/multi-turn-credit.mdx`：

```mdx
---
title: 多轮 credit assignment：轮级优势、锚状态与树形 rollout
module: rl-gym
order: 6
summary: agent 的一条轨迹有很多轮、只在最后给一个 0 或 1 时，轨迹级的组优势给每一轮同一个数，失败轨迹里有用的动作也被罚。补救有三类：轮级的 critic 加 GAE（如 ArCHer），不用 critic、把环境状态相同的步放进一组（GiGPO 的锚状态），从中间状态分叉、和兄弟分支比较（TreeRL、Tree-GRPO）。它们分别假设有一个按轮训练的 critic、相同的状态会重复出现、环境能保存和恢复状态
keyPoints:
  - 'agent 的一条轨迹有很多轮、只在最后给一个 0 或 1 时，轨迹级的组优势（GRPO 的做法）给每一轮同一个数：失败轨迹里有用的动作也被罚，成功轨迹里没用的动作也被奖。baseline 不依赖动作，期望上方向还是对的，但每一轮都背着后面所有轮的噪声，轮数越多越难学'
  - 'GiGPO（2505.10978）在轨迹级的组优势之外，把不同轨迹里（也包括同一条轨迹的不同时刻）环境状态相同的步放进一组，步级回报减去组内平均，两者相加。它假设相同的状态会重复出现，只出现一次的状态组里只有自己，步级优势是 0。摘要说不要 critic、rollout 和显存都和 GRPO 一样，在 `ALFWorld` 上比 GRPO 高 12% 以上、`WebShop` 上高 9% 以上'
  - '轮级 GAE 把一轮当一步：$\delta_t = r_t + \gamma \hat V(s_{t+1}) - \hat V(s_t)$，按 $(\gamma\lambda)^l$ 加权求和，轮里的 token 共用这一轮的优势。$\lambda = 1$ 时是回报减去 $\hat V$，critic 不准也只影响方差；$\lambda < 1$ 时 critic 的误差变成偏差。ArCHer（2402.19446）用 off-policy 的 TD 训练轮级的价值，再用它训练 token 级的策略；`SWEET-RL`（2503.15478）让 critic 看到只有训练时才有的参考答案'
  - '分叉比较从第 $t$ 轮开始时的状态再按策略跑几条兄弟分支，用自己的回报减去它们的平均：期望正好是这一轮的真实优势，没有偏差，代价是环境要能保存和恢复状态、要多跑 rollout。TreeRL（2506.11902）从不确定性高的 token 分叉，Tree-GRPO（2509.21240）把一整轮交互当成树的节点，共享前缀让同样的预算得到更多 rollout'
  - '本页的玩具（3 轮，组里 8 条）上精确算出和真实优势的均方误差：轨迹级 $5/32 \approx 0.156$，锚状态约 0.104，分叉 $5/48 + 3/(16m)$（$m$ 条兄弟分支），critic 准确、$\lambda = 0$ 的 GAE 是 0。critic 对每个状态都给同一个数时，$\lambda = 0$ 的均方误差只有 $1/12$，前两轮却全是 0，20 格里只有 4 格符号对'
stats:
  - { value: "> 12% / > 9%", label: "GiGPO 的摘要：Qwen2.5-1.5B、3B、7B-Instruct，相对 GRPO 的提升，ALFWorld 和 WebShop" }
  - { value: "约 100 倍", label: "ArCHer 的 arXiv 摘要页：样本效率相对已有方法的倍数（论文第一页的摘要写的是已有的 on-policy 方法），测到 7B 的模型" }
  - { value: "5/32 → 0.104", label: "本页的玩具：组里 8 条时，轨迹级和锚状态的优势与真实优势的均方误差（精确平均，示意）" }
questions:
  - id: turncredit-why
    type: 概念
    q: agent 的一条轨迹有很多轮、只在最后给一个 0 或 1 时，为什么 GRPO 那样的轨迹级优势不够用？
    a: |
      - **每一轮同一个数。** 组里第 $i$ 条轨迹的优势是 $R_i - \bar R$（回报减去组内平均），轨迹里每一轮、每个 token 都用它。失败轨迹里有用的那几步也被罚，成功轨迹里多余的、甚至错的那几步也被奖。本页「图示」一节的轨迹级（初始的那一种）里，「好差好」在 $t = 1$ 选了差查询（真实优势 $-1/4$），拿到 $+0.5$；「差好差」在 $t = 1$ 选了好查询（真实优势 $+1/4$），拿到 $-0.5$。最后一轮怎么选都一样的 4 格也都拿到 $\pm 0.5$。
      - **期望上是对的，方差大。** baseline 不依赖这一轮的动作，减掉它不改变策略梯度的期望（见「baseline、优势与方差缩减」那一页）。问题在方差：第 $t$ 轮的动作只影响回报的一部分，其余是后面各轮的随机性，轮数越多，这一轮分到的信号越被淹没，要更多的样本。图里轨迹级和真实优势的均方误差是 $5/32 \approx 0.156$，锚状态是 0.104。
      - **训练也不稳。** `RAGEN`（2504.20073）的摘要说，多轮 agent 的 RL 里反复出现 Echo Trap：reward 的方差突然掉下去，梯度出现尖峰，它用 StarPO-S 来处理。
      - **补救的三类。** 给每一轮一个估值（轮级的 critic 加 GAE），不用 critic、把环境状态相同的步放进一组比较（GiGPO），从中间状态分叉、和兄弟分支比较（TreeRL、Tree-GRPO）。三类的对比见本页「面试追问」一节里对比三类做法的那道题。
  - id: turncredit-gae
    type: 计算
    q: 本页「图示」一节的玩具里，$\gamma = 1$，critic 的误差 $w = 1/2$，$\lambda = 1/2$。算「好差好」这条轨迹三轮的轮级 GAE 优势，和真实优势比一比。一轮里的 token 怎样分这一轮的优势？
    a: |
      这条轨迹的三个状态是 $e_0 = (0, 0)$、$e_1 = (1, 1)$、$e_2 = (2, 1)$，奖励 $r = (0, 0, 1)$。真的价值是 $1/2$、$3/4$、$1/2$；critic 给 $\hat V = (1 - w)V + w \cdot \tfrac12$，也就是 $1/2$、$5/8$、$1/2$。

      从最后一轮往前算，最后一轮之后的 $\hat V$ 取 0：

      - $\delta_2 = 1 - 1/2 = 1/2$，$\hat A_2 = 1/2$。
      - $\delta_1 = 0 + 1/2 - 5/8 = -1/8$，$\hat A_1 = -1/8 + \tfrac12 \cdot \tfrac12 = 1/8$。
      - $\delta_0 = 0 + 5/8 - 1/2 = 1/8$，$\hat A_0 = 1/8 + \tfrac12 \cdot \tfrac18 = 3/16$。

      图里这一行是 $+0.19$、$+0.13$、$+0.50$。真实优势是 $+1/4$、$-1/4$、$+1/2$：$t = 1$ 选了差查询，符号却是正的。$\delta_1$ 本身是负的，$\lambda = 1/2$ 把最后一轮的 $+1/2$ 打对折传回来，盖过了它。$\lambda = 0$ 时 $\hat A_1 = -1/8$，符号对，大小只有真实优势的一半，差的部分是 critic 低估了 $V(1, 1)$；$\lambda = 1$ 时三轮都是回报减去 $\hat V$，$1/2$、$3/8$、$1/2$，全是正的。

      **token 怎样分。** 最简单的是轮里的每个 token 都用这一轮的 $\hat A_t$，即 $\hat A_{t,j} = \hat A_t$（本页「手撕」一节的 `expand_to_tokens`）。ArCHer 是分层的：上层用 off-policy 的 TD 训练轮级的价值，下层用它代替单轮 RL 里的 reward model，训练轮里 token 级的策略（论文 v1 第一页的摘要）。GAE 的推导和 value model 的训练见「PPO 细节：clip、GAE 与 value model」那一页。

      **追问：轮级和 token 级的 critic 能不能一起用？** 2026 年的 2610.08402（7 位作者，只看了摘要）说，`VETTA` 在一个共享的轻量 critic 上用两个头分别学轮级和 token 级的价值，critic 只保留初始化 actor 的那个预训练模型的前几层 Transformer block；每一轮的优势再加上一个在这一轮回答里去掉均值的 token 级残差，用 PPO 更新。摘要说，用 `Qwen2.5-7B-Instruct` 时在 `ALFWorld`、`WebShop`、`ScienceWorld` 上的成功率是 95.5%、76.0%、52.2%。
  - id: turncredit-gigpo
    type: 概念
    q: GiGPO 的锚状态怎样分组？相同的状态很少重复出现时会怎样？
    a: |
      - **两层优势。** 轨迹级的 $\hat A^E_i = R_i - \bar R$（式 3，归一化的分母取 1；取标准差时就是 GRPO，表 1 两种都报了）。步级的是锚状态分组：所有轨迹的所有步里，环境状态等于 $\tilde e$ 的那些步放进一组（式 4，不同轨迹、同一条轨迹的不同时刻都算），每一步的步级回报 $R_{i,t} = \sum_{t' \ge t} \gamma^{t'-t} r_{i,t'}$ 减去组内平均（式 5、式 7）。两者相加，$\hat A_{i,t} = \hat A^E_i + \omega \hat A^S_{i,t}$，$\omega = 1$（§5.1），实验里 $\gamma = 0.95$（附录 E.1）。
      - **按环境状态，不是按上下文。** 两条轨迹走的路不同、上下文 $s_t$ 不同，只要环境状态一样（`ALFWorld` 里同一个房间、`WebShop` 里同一个页面），就在一组里比较。本页图里「好差好」和「差好差」在 $t = 2$ 都处在 $(2, 1)$，一个选好查询拿到 1、一个选差查询拿到 0，比的正是这一轮的选择。分组用哈希表，不加 rollout，也不训 critic；摘要说显存和 rollout 都和 GRPO 一样。
      - **假设相同的状态会重复。** 只出现一次的状态，组里只有自己，按式 7 分子是 0（论文没有单独说这种情况；分母取标准差时是 0 除以 0，要另外处理），步级优势就退回 0，只剩轨迹级的。§5.5 统计了训练中大小为 1 的步级组，始终少于 35%。图里「好好好」和「差差差」在 $t = 1$、$t = 2$ 的状态都只出现一次，这些格子是 0。
      - **状态精确相等太难时。** 搜索问答的观测是检索结果，几乎不会逐字重复，GiGPO 在那里按相似度分组：最长匹配子序列的相似度超过 0.9 就算同一个状态（§5.1）。这样分组更粗，组内平均也就不是同一个状态的价值。
      - **结果。** 摘要：`Qwen2.5-1.5B`、`3B`、`7B-Instruct` 上，相对 GRPO 在 `ALFWorld` 上高 12% 以上、`WebShop` 上高 9% 以上，搜索问答上 3B 是 42.1%、7B 是 47.2%。
  - id: turncredit-compare
    type: 对比
    q: 对照本页「图示」一节，轮级的 critic（GAE）、按环境状态分组（GiGPO）和分叉比较三类做法，各自假设什么、估计的是什么、偏差和方差怎样、代价在哪？
    a: |
      先看轨迹级当参照：每一轮同一个数，图里 20 格（真实优势不是 0 的格子）里 16 格符号对，真实优势是 0 的 4 格都拿到 $\pm 0.5$，均方误差 $5/32 \approx 0.156$。

      - **轮级的 critic（GAE）。** 假设有一个按轮训练的 critic $\hat V$。$\lambda = 1$ 时 $\hat A_t$ 是回报减去 $\hat V(s_t)$，critic 不准也没有偏差，只是方差大；$\lambda$ 越小越依赖 critic，偏差来自 critic 的误差。图里 critic 准确（$w = 0$）、$\lambda = 0$ 时 20 格全对、均方误差 0（环境是确定的，一步 TD 误差就是真实优势）；critic 对每个状态都给 $1/2$（$w = 1$）时，$\lambda = 0$ 的均方误差是 $1/12$，比轨迹级还小，前两轮却全是 0，只有 4 格符号对。代价是训练和存一个 critic；ArCHer 用 off-policy 的 TD 训练它（arXiv 摘要页说样本效率约是已有方法的 100 倍，论文第一页的摘要写的是已有的 on-policy 方法），`SWEET-RL` 让它看到参考答案。
      - **按环境状态分组（GiGPO）。** 假设相同的环境状态会重复出现。估计的是步级回报减去同一状态的组内平均，相当于用这组样本估出的 $V$ 当 baseline。图里 16 格符号对，真实优势是 0 的 4 格全是 0，均方误差约 0.104。不训 critic、不加 rollout；状态不重复时退回轨迹级。
      - **分叉比较。** 假设环境能保存和恢复状态。从第 $t$ 轮开始时的状态再按策略跑 $m$ 条兄弟分支，自己的回报减去它们的平均，期望正好是这一轮的真实优势，没有偏差。方差随 $m$ 下降，图里的均方误差是 $5/48 + 3/(16m)$：$m = 1$ 时 $7/24 \approx 0.292$，比轨迹级还大，$m = 4$ 时 $29/192 \approx 0.151$；$5/48$ 是自己后面各轮的随机性，加兄弟分支消不掉。$m = 1$ 时图里只有 6 格符号对，很多格是 0：兄弟分支碰巧拿到一样的回报。代价是每条轨迹在这 3 轮上多跑 $6m$ 轮。TreeRL 只从不确定性高的 token 分叉，Tree-GRPO 让兄弟分支共享前缀，§1 说同样的预算下样本数约是链式的 1.5 倍（看树的结构），`Qwen2.5-3B` 用四分之一的 rollout 预算就超过链式的做法。

      图里的一组是 8 种走法各一条，锚状态的组内平均正好是真的 $V$，所以锚状态的 24 格和 critic 准确、$\lambda = 1$ 的 GAE 一样；均方误差是在所有可能的组上平均的，两者不一样。

      **追问：兄弟分支为什么能降方差？** 兄弟分支和自己共享第 $t$ 轮之前的前缀，前缀造成的那部分回报波动在相减时消掉了。2026 年的 2607.14171（4 位作者，只看了摘要）说，`BPO` 在沙箱里熵高的决策点存快照，每个分叉点分出 $K$ 个动作各自跑到结束，用兄弟分支的回报算每一步的优势；摘要说证明了这个估计无偏、方差严格低于轨迹级的 baseline，减少的量等于回报方差里能被前缀解释的那部分。摘要说，在 `WebShop`、`ALFWorld`、`SWE-bench Verified` 上，用 `Qwen2.5-7B` 和 `Llama-3.1-8B`，同样的算力下成功率比 GRPO 和 RLOO 高 3.6 到 6.1 个点。
  - id: turncredit-long
    type: 开放
    q: 一条 episode 几十轮、一组采 $G$ 条很贵时，还要不要用组内的 baseline？
    a: |
      - **贵在哪。** 组内 baseline 要对每个 prompt 跑 $G$ 条完整的多轮 rollout，每条都要和环境交互几十次（沙箱、浏览器、模拟的用户），慢的那条拖住整批。GiGPO 在 `ALFWorld`、`WebShop` 上用 $G = 8$（附录 E.1），搜索问答上 $G = 5$、最多 4 轮。
      - **换成 value model。** 每个 prompt 一条 rollout，轮级的 critic 给每一轮估值，用 GAE。代价是 critic 本身：要训练、要显存，不准时 $\lambda < 1$ 的优势有偏差。ArCHer 用 off-policy 的 TD 训练轮级的价值，旧数据也能用。
      - **让 critic 多知道一点。** `HCAPO`（2603.08754）让 LLM 自己事后当 critic，用 hindsight 推理修正步级的 $Q$ 值；摘要说用 `Qwen2.5-7B-Instruct` 时成功率比 GRPO 在 `WebShop` 上高 7.7%、`ALFWorld` 上高 13.8%。`SWEET-RL` 的 critic 训练时能看到参考答案这类只有训练时才有的信息，按轮给优势：它用每一轮动作的平均 log 概率表示轮级优势，在轨迹级上用 Bradley–Terry 目标训练，策略用 DPO 更新（§4.2、§4.3）。摘要说在 ColBench（和模拟的人类协作者多轮合作，写后端代码和前端设计）上成功率和胜率比其他多轮 RL 方法高 6 个点，`Llama-3.1-8B` 追上或超过 `GPT-4o`；表 2 里两者在后端编程上的成功率都是 40.4%，前端设计的胜率是 48.2% 对 50.0%。
      - **还用组，但少花 rollout。** 组小一点、用留一法的 baseline（见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页）；用锚状态在同一批 rollout 里多比较一层（GiGPO）；从中间状态分叉，兄弟分支共享前缀（Tree-GRPO）。
      - **怎样选。** 状态会重复（网页、房间）时先试锚状态；环境能便宜地存档、恢复时用分叉；两者都不行、轨迹又长时用 critic。轮级的过程奖励怎样当附加项而不改变最优策略，见「Reward shaping：势函数、附加奖励项与部分分」那一页。

      **追问：每个 prompt 只采一条 rollout 能训好吗？** 2026 年的 2607.07508（4 位作者，只看了摘要）说，`SAO` 把按组采样换成每个 prompt 一条 rollout，配上 value model 的训练设计和严格的双侧 token 级 clip，训练一千步都稳定，在 `SWE-Bench Verified`、`BeyondAIME`、`IMOAnswerBench` 上一直比 GRPO 和它的变体好；摘要说它用在了 `GLM-5.2`（`750B-A40B`）的 agentic RL 流水线里。
  - id: turncredit-code
    type: 手撕
    q: 手撕：在三轮的玩具任务上实现四种优势估计（轨迹级、GiGPO 的锚状态、轮级 GAE、分叉比较），验证分叉的估计无偏，$\lambda = 1$ 的 GAE 等于回报减去 $V$。
    a: |
      见本页「手撕」一节。要点：

      - **轨迹级。** `trajectory_adv` 返回回报减去组内平均，不除标准差；每一轮都用这个数。
      - **锚状态。** `gigpo_step_adv` 用 dict 按状态分组，状态要能当 key（元组，或观测的哈希）。同一条轨迹在两个时刻回到同一个状态，两步也在一组；只出现一次的状态步级优势是 0。测试里把状态换成只有轮次 $t$，「好差好」和「差好差」在 $t = 1$ 的两步就被放进一组，各拿到 $\pm 0.5$，而它们处在不同的状态。
      - **轮级 GAE。** `turn_gae` 从后往前递推，最后一轮之后的 $\hat V$ 取 0。测试里和「PPO 细节：clip、GAE 与 value model」那一页的 `gae` 对照，把一轮当一个 token，两者逐项相等。$\lambda = 1$ 时等于回报减去 $\hat V$，critic 准确、$\lambda = 0$ 时等于真实优势。
      - **分叉。** `branch_adv` 是自己的回报减去兄弟分支的平均；兄弟分支从第 $t$ 轮开始时的状态出发，前 $t$ 轮照抄自己的动作。测试对每个状态和动作，把自己的续写和 $m$ 条兄弟分支的所有可能都枚举一遍，平均正好是真实优势。
      - **精确的均方误差。** `exact_mse` 用分数枚举组里另外 $G - 1$ 条的所有组合（按多项式系数加权），测试再用 $G = 3$ 逐个枚举 $8 \times 8$ 种有序的可能核对一遍。
related: [rl-env-interface, tool-use-rl, reward-shaping, prm-orm, bon-beam-mcts, ppo-clip-gae]
papers:
  - { title: "ArCHer: Training Language Model Agents via Hierarchical Multi-Turn RL", arxiv: "2402.19446", year: 2024 }
  - { title: "SWEET-RL: Training Multi-Turn LLM Agents on Collaborative Reasoning Tasks", arxiv: "2503.15478", year: 2025 }
  - { title: "RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning", arxiv: "2504.20073", year: 2025 }
  - { title: "Group-in-Group Policy Optimization for LLM Agent Training", arxiv: "2505.10978", year: 2025 }
  - { title: "TreeRL: LLM Reinforcement Learning with On-Policy Tree Search", arxiv: "2506.11902", year: 2025 }
  - { title: "Tree Search for LLM Agent Reinforcement Learning", arxiv: "2509.21240", year: 2025 }
  - { title: "Hindsight Credit Assignment for Long-Horizon LLM Agents", arxiv: "2603.08754", year: 2026 }
  - { title: "Single-Rollout Asynchronous Optimization for Agentic Reinforcement Learning", arxiv: "2607.07508", year: 2026 }
  - { title: "Branching Policy Optimization: Sandbox-Native Language Agent Reinforcement Learning", arxiv: "2607.14171", year: 2026 }
  - { title: "VETTA: Coordinating Turn- and Token-Level Credit Assignment for Multi-Turn LLM Agents", arxiv: "2610.08402", year: 2026 }
reviewed: false
updated: 2026-12-18
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import CreditExplorer from '@/components/viz/CreditExplorer';

## 直觉

单轮的 RLVR 里，一条回答只拿一个 reward，回答里的 token 共用一个优势。agent 的一条轨迹有很多轮，搜索问答要发几次查询，`ALFWorld` 要在房间之间走几十步，改代码要来回跑测试，reward 却常常只在最后给一个 0 或 1。多轮交互的接口见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页。这时要回答的是：最后的成败该记在哪一轮上。

GRPO 那样的轨迹级优势给每一轮同一个数。成功的轨迹里走错的那一步也被奖，失败的轨迹里走对的那几步也被罚；期望上方向是对的，但每一轮分到的信号被后面各轮的随机性淹没，轮数越多越难学。

<mark>补救有三类：给每一轮一个估值（轮级的 critic 加 GAE），不用 critic、把不同轨迹里环境状态相同的步放进一组比较（GiGPO 的锚状态），从中间状态分叉、和兄弟分支比较（树形 rollout）。它们分别假设有一个按轮训练的 critic、相同的状态会重复出现、环境能保存和恢复状态。</mark>

## 图示

<CreditExplorer client:visible />

一个三轮的搜索任务：每轮发一个查询，好查询找到一篇有用的文档，差查询什么也找不到，三轮以后找到两篇或更多才答得对，回报是 1，否则是 0。策略每轮各以 $1/2$ 选好、差，第 $t$ 轮开始时环境的状态是 $e_t = (t, h)$，$h$ 是已经找到的篇数。图里的一组是 8 种走法各一条，每格是这条轨迹在这一轮拿到的优势，右边一列是回报 $R_i$：正的填主色、负的填警示色，绝对值越大填得越实；虚线框的 4 格真实优势是 0（$t = 2$ 时已经找到 0 篇或 2 篇，怎么选结果都一样）。读数里「符号对」数的是另外 20 格；均方误差是在所有可能的组（或兄弟分支）上精确平均的 $(\hat A_t - A^\pi)^2$，不只看图里这一组。GAE 用的 critic 是 $\hat V = (1 - w)V^\pi + w \cdot \tfrac12$（$w$ 是滑块上 critic 的误差，$w = 1$ 时对每个状态都给起点的价值 $1/2$），示意。电脑上把鼠标移到格子或读数上（手机上点一下），「手撕」里这种做法算优势的一行一起高亮。

## 推导

**记号。** 沿用「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页的记号。第 $t$ 轮（$t = 0, \dots, T-1$）策略写出一整轮回答 $a_t$，reward $r_t$，上下文 $s_t$，环境的真实状态 $e_t$。组里有 $G$ 条轨迹，第 $i$ 条的回报是 $R_i$，从第 $t$ 轮起的步级回报 $R_{i,t} = \sum_{t' \ge t} \gamma^{t'-t} r_{i,t'}$。真实的价值和优势写 $V^\pi$、$A^\pi$，critic 的估计写 $\hat V$。本页的玩具里 $\gamma = 1$，策略不看历史，价值只依赖 $e_t$。

**轨迹级。** 第 $i$ 条轨迹的每一轮都用

$$
\hat A_{i,t} = R_i - \bar R
$$

$\bar R$ 是组内的平均回报（GRPO 还会除以组内的标准差）。

**锚状态（GiGPO）。** 记 $\bar R(e)$ 为所有轨迹里环境状态是 $e$ 的那些步的步级回报的平均，步级优势和 GiGPO 用的优势是

$$
\hat A^S_{i,t} = R_{i,t} - \bar R(e_{i,t})
$$

$$
\hat A_{i,t} = (R_i - \bar R) + \omega\,\hat A^S_{i,t}
$$

例子：只有「好差好」和「差好差」两条轨迹的一组里，两者在 $t = 2$ 都处在 $(2, 1)$，前者选好查询拿到 1，后者选差查询拿到 0，这一组的步级优势是 $\pm 1/2$，符号和真实优势 $\pm 1/2$ 一致。两者在 $t = 1$ 的状态不同（$(1, 1)$ 和 $(1, 0)$），各自一组、只有自己，步级优势是 0；轨迹级却给「好差好」在 $t = 1$ 的差查询 $+1/2$，给「差好差」的好查询 $-1/2$，符号都反了。

**轮级 GAE。** 一轮是一步，最后一轮之后的 $\hat V$ 取 0（$t + l > T - 1$ 的 $\delta$ 也取 0）：

$$
\delta_{i,t} = r_{i,t} + \gamma \hat V(s_{i,t+1}) - \hat V(s_{i,t})
$$

$$
\hat A_{i,t} = \sum_{l \ge 0} (\gamma\lambda)^l \delta_{i,t+l}
$$

$\lambda = 1$ 时中间的 $\hat V$ 全部抵消，$\hat A_{i,t} = R_{i,t} - \hat V(s_{i,t})$，$\hat V$ 只是 baseline；$\lambda = 0$ 时只剩一个 TD 误差，准不准全看 critic（TD 误差和 $n$ 步回报见「Actor-critic：critic、TD 误差与 n 步回报」那一页）。轮里的每个 token（下标 $j$）都用 $\hat A_{i,t}$。

**分叉比较。** 从第 $t$ 轮开始时的状态（上下文 $s_{i,t}$ 和环境状态 $e_{i,t}$ 一起）再按策略跑 $m$ 条兄弟分支，$\tilde R_{i,t}$ 是它们从第 $t$ 轮起的平均回报：

$$
\hat A_{i,t} = R_{i,t} - \tilde R_{i,t}
$$

$\tilde R_{i,t}$ 的期望是 $V^\pi(s_{i,t})$，$R_{i,t}$ 在给定 $s_{i,t}$、$a_{i,t}$ 时的期望是 $Q^\pi(s_{i,t}, a_{i,t})$，所以 $\hat A_{i,t}$ 的期望正好是 $A^\pi(s_{i,t}, a_{i,t})$。兄弟分支越多，$\tilde R_{i,t}$ 的方差越小，自己后面各轮的随机性却不会变小：本页的玩具里均方误差是 $5/48 + 3/(16m)$。

<Callout type="warn">
锚状态比较的是环境状态，不是整段上下文：上下文不同、环境状态相同的两步也在一组。状态的表示决定了分组，表示里漏掉了影响后面结果的东西（例如沙箱里已经改过的文件），组内平均就不再是同一个状态的价值。分叉也要能把这些东西一起存下来、恢复出来。
</Callout>

## 手撕

NumPy：`trajectory_adv` 是回报减去组内平均；`gigpo_step_adv` 按状态分组、步级回报减去组内平均，`gigpo_adv` 再加上轨迹级的那一项；`turn_gae` 把一轮当一步做 GAE，`expand_to_tokens` 把每一轮的优势分给轮里的 token；`branch_adv` 是自己的回报减去兄弟分支的平均回报。玩具任务（`play`）、真实的价值和优势（`true_value`、`true_advantage`，用分数算）、示意的 critic、兄弟分支用的伪随机数、图里那一组的格子（`group_cells`）和精确的均方误差（`exact_mse`）也在 `multi_turn_credit.py` 里，本页「手撕」一节没有列出。测试检查所有轨迹相同时两种组优势都是 0，两条轨迹在一个状态会合时的符号，按轮次分组会把不同的状态混在一起，$\lambda = 1$ 的 GAE 等于回报减去 $\hat V$、和「PPO 细节：clip、GAE 与 value model」那一页的 `gae` 逐项相等，分叉的估计无偏，以及图里的格子、符号对的格数和均方误差。

<AnnotatedCode src="rl-gym/multi_turn_credit.py" region="main" />
```

数字的出处都写在句子里：GiGPO（2505.10978v3）、ArCHer（2402.19446v1）、SWEET-RL（2503.15478v1）、RAGEN（2504.20073v2）、TreeRL（2506.11902v1）、2509.21240v3、HCAPO（2603.08754v1）。图里的数是 `src/lib/multi-turn-credit.ts` 精确算的，图注写了「示意」；页面里的 $5/32 \to 0.104$ 和 $5/48 + 3/(16m)$ 是本页的玩具任务上推出来的，正文说了。2026 年 6 月以后的三篇（VETTA 2610.08402、BPO 2607.14171、SAO 2607.07508）只出现在「追问」的答案里，写作「2026 年的 …（N 位作者，只看了摘要）」。`turncredit-compare` 是 Explorable 页上的文字对比题，开头照样是「对照本页「图示」一节，」，问的是图里的四种做法。

- [ ] **Step 9: 六个已有页面、已有的 E2E 和 README**

`src/content/topics/rl-gym/rl-env-interface.mdx`，「直觉」一节最后一句，指向新页：

原文：

```markdown
多轮的 credit assignment 在本模块后面的页面讲。
```

改成：

```markdown
多轮的 credit assignment 见「多轮 credit assignment：轮级优势、锚状态与树形 rollout」那一页。
```

`src/content/topics/rl-gym/rl-env-interface.mdx`，`related` 加上新页：

原文：

```yaml
related: [mdp-bellman, code-env-hacking, tool-use-rl]
```

改成：

```yaml
related: [mdp-bellman, code-env-hacking, tool-use-rl, multi-turn-credit]
```

`src/content/topics/rl-gym/tool-use-rl.mdx`，`toolrl-search-r1` 的追问答案末尾加一句：

原文：

```markdown
有证据支持的比例从 76.9% 提到 93.4%（摘要没说是哪个基准和模型）。
```

改成：

```markdown
有证据支持的比例从 76.9% 提到 93.4%（摘要没说是哪个基准和模型）。多轮里把结果奖励分到各轮的一般做法，见「多轮 credit assignment：轮级优势、锚状态与树形 rollout」那一页。
```

`src/content/topics/rl-gym/tool-use-rl.mdx`，`related` 加上新页：

原文：

```yaml
related: [rl-env-interface]
```

改成：

```yaml
related: [rl-env-interface, multi-turn-credit]
```

`src/content/topics/rl-gym/reward-shaping.mdx`，列本页不展开什么的那一条，拆成两句，各指一页：

原文：

```markdown
- 工具调用的奖励和每一轮的稠密奖励，在本模块后面讲多轮 credit assignment 的那一页。
```

改成：

```markdown
- 工具调用的奖励见「工具调用 RL：Search-R1、ReTool 与检索结果的掩码」那一页。每一轮的稠密奖励怎样变成每一轮的优势，见「多轮 credit assignment：轮级优势、锚状态与树形 rollout」那一页。
```

`src/content/topics/rl-gym/reward-shaping.mdx`，`related` 加上新页：

原文：

```yaml
  - r1-style-rl
papers:
```

改成：

```yaml
  - r1-style-rl
  - multi-turn-credit
papers:
```

`tests/e2e/reward-shaping.spec.ts`，最后一个测试里 reward-shaping 的 `related` 多了新页：

原文：

```ts
  expect(related.sort()).toEqual(['overthinking', 'prm-orm', 'r1-style-rl', 'verifiers']);
```

改成：

```ts
  expect(related.sort()).toEqual(['multi-turn-credit', 'overthinking', 'prm-orm', 'r1-style-rl', 'verifiers']);
```

`src/content/topics/alignment-rl/prm-orm.mdx`，「PRM 在 RL 里还能怎么用」的列表里加一条：

原文：

```markdown
      - **用在测试时**：Best-of-N 选答案、在推理过程中剪枝，见「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页。
```

改成：

```markdown
      - **用在测试时**：Best-of-N 选答案、在推理过程中剪枝，见「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页。
      - **推广到多轮 agent**：把「一步」换成「一轮」，给每一轮一个过程信号，可以来自轮级的 critic、相同状态之间的比较或者从中间状态分叉。做法见「多轮 credit assignment：轮级优势、锚状态与树形 rollout」那一页。
```

`src/content/topics/alignment-rl/prm-orm.mdx`，`related` 加上新页：

原文：

```yaml
related: [reward-models, rlvr, bon-beam-mcts, reward-shaping]
```

改成：

```yaml
related: [reward-models, rlvr, bon-beam-mcts, reward-shaping, multi-turn-credit]
```

`src/content/topics/reasoning/bon-beam-mcts.mdx`，「推导」里 MCTS 的第 3 步末尾加一句：

原文：

```markdown
3. **估值**：给新节点一个值，可以用 value 模型、PRM 的前缀分，或者从它往下续写到底看答案对不对（rollout）。
```

改成：

```markdown
3. **估值**：给新节点一个值，可以用 value 模型、PRM 的前缀分，或者从它往下续写到底看答案对不对（rollout）。训练时用树搜索生成 rollout、用兄弟分支的回报给中间步打分（TreeRL 一类），见「多轮 credit assignment：轮级优势、锚状态与树形 rollout」那一页。
```

`src/content/topics/reasoning/bon-beam-mcts.mdx`，`related` 加上新页：

原文：

```yaml
related: [test-time-scaling, self-consistency, prm-orm, exploration-bandits]
```

改成：

```yaml
related: [test-time-scaling, self-consistency, prm-orm, exploration-bandits, multi-turn-credit]
```

`src/content/topics/alignment-rl/ppo-clip-gae.mdx`，`ppo-gae-compare` 的答案末尾加一句：

原文：

```markdown
这样权重之和 $1/(1-\lambda) = \alpha l$，和回答长度成正比。
```

改成：

```markdown
这样权重之和 $1/(1-\lambda) = \alpha l$，和回答长度成正比。多轮 agent 里把一轮当一步做 GAE，见「多轮 credit assignment：轮级优势、锚状态与树形 rollout」那一页。
```

`src/content/topics/alignment-rl/ppo-clip-gae.mdx`，`related` 加上新页：

原文：

```yaml
related: [ppo-dpo-grpo, rlvr, kl-estimators, entropy-collapse, actor-critic]
```

改成：

```yaml
related: [ppo-dpo-grpo, rlvr, kl-estimators, entropy-collapse, actor-critic, multi-turn-credit]
```

`README.md`，联动 key 的清单，接在 tool-use-rl 后面：

原文：

```markdown
；mlp-backprop 的计算图节点
```

改成：

```markdown
；multi-turn-credit 的 `traj`、`gigpo`、`gae`、`branch`（当前做法的 24 个格子、前三行读数和 `multi_turn_credit.py` 里那种估计算优势的一行；换了做法，别的三个 key 只剩代码那一行）；mlp-backprop 的计算图节点
```

`README.md`，现有的解法，接在 `tool_use_rl.py` 后面：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。
```

改成：

```markdown
、`rl-gym/multi_turn_credit.py`（NumPy；轨迹级的组优势，GiGPO 按状态分组的步级优势（同一条轨迹的不同时刻也在一组）和两者相加，把一轮当一步的 GAE 和分给轮里的 token，从同一状态分叉的兄弟分支比较；玩具任务是三轮的搜索，真实的价值和优势、所有可能的组和兄弟分支上的精确均方误差用分数算。测试查本页图里的格子、符号对的格数和均方误差，两条轨迹在一个状态会合时的符号，按轮次分组会把不同的状态混在一起，λ = 1 的 GAE 等于回报减去 V、和 `ppo_clip_gae.gae` 逐项相等，分叉的估计无偏）、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。
```

`README.md`，`pythonpath` 那一句：

原文：

```markdown
，rl-gym 的解法从 alignment-rl 导入 `rlvr`、从 rl-basics 导入 `mdp_bellman`，
```

改成：

```markdown
，rl-gym 的解法从 alignment-rl 导入 `rlvr`、从 rl-basics 导入 `mdp_bellman`，rl-gym 的 multi-turn-credit 测试从 alignment-rl 导入 `ppo_clip_gae`，
```

六个页面都不改 `reviewed`、`updated`。rl-env-interface、tool-use-rl 和 reward-shaping 是 10a 和本计划的页面，prm-orm、bon-beam-mcts、ppo-clip-gae 的指针兑现前几批留下的「多轮 agent 里怎么做」。`reward-shaping.spec.ts` 最后一个测试锁了 reward-shaping 的整个 `related`，跟着加上新页；`rl-env-interface.spec.ts`、`tool-use-rl.spec.ts` 不查 `related` 的全部内容，不用改。

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/multi-turn-credit.spec.ts tests/e2e/reward-shaping.spec.ts tests/e2e/rl-env-interface.spec.ts tests/e2e/tool-use-rl.spec.ts tests/e2e/prm-orm.spec.ts tests/e2e/bon-beam-mcts.spec.ts tests/e2e/ppo-clip-gae.spec.ts`
Expected：`94 page(s) built`；`94 passed`。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  115 passed (115)`、`Tests  982 passed (982)`（和 Task 3 一样）；pytest `764 passed`；`94 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`764 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1319 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 131、对比 78、计算 69、开放 79、手撕 65，共 422 题。首页「RL Gym / 环境」的卡片是「6 个知识点 · 32 题」，「手撕代码」是「73 个知识点 · 70 题」，「RL 基础」不变（「10 个知识点 · 53 题」）。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/rl-gym solutions/rl-gym`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-gym/multi-turn-credit.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`multi-turn-credit.mdx [] [] True` 和 `[]`。

每句话最多一个全角冒号（新页面和改过的六页）：

```bash
for f in src/content/topics/rl-gym/multi-turn-credit.mdx src/content/topics/rl-gym/rl-env-interface.mdx src/content/topics/rl-gym/tool-use-rl.mdx src/content/topics/rl-gym/reward-shaping.mdx src/content/topics/alignment-rl/prm-orm.mdx src/content/topics/reasoning/bon-beam-mcts.mdx src/content/topics/alignment-rl/ppo-clip-gae.mdx; do
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(sys.argv[1].split("/")[-1], t.strip()[:60]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' "$f"
done
```

Expected：只有 prm-orm 的 3 行（「PRM 的步级标签有三个来源」「R1-Zero 的奖励只有规则」「评测本身有偏差」）和 bon-beam-mcts 的 4 行（beam search、MCTS 两条列表项，「选择」一步，PUCT 一句），都是改之前就有的；本任务加的句子不在里面。

- [ ] **Step 12: 量公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs rl-gym/multi-turn-credit/ rl-gym/rl-env-interface/ rl-gym/tool-use-rl/ rl-gym/reward-shaping/ alignment-rl/prm-orm/ reasoning/bon-beam-mcts/ alignment-rl/ppo-clip-gae/; done`
Expected：两种配色一样。新页 `tables=[] displays=6 cut=0 minDisplaySlack=504 pageOverflow=0`，390 下 `scrollingDisplays=0`。改过的六页：rl-env-interface `displays=3 minDisplaySlack=417`；tool-use-rl `slack":85`；reward-shaping `displays=4 minDisplaySlack=442`；prm-orm `slack":127`、`minDisplaySlack=322`；bon-beam-mcts `slack":134`、`minDisplaySlack=467`；ppo-clip-gae `minDisplaySlack=358`；都是 `cut=0 pageOverflow=0`。390 下 prm-orm 有 2 个、ppo-clip-gae 有 2 个公式在自己的框里横向滚动（88 和 73px、52 和 19px），改之前就是这样，本任务没有动公式。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs rl-gym/multi-turn-credit/ rl-gym/rl-env-interface/ rl-gym/tool-use-rl/ rl-gym/reward-shaping/ alignment-rl/prm-orm/ reasoning/bon-beam-mcts/ alignment-rl/ppo-clip-gae/`
Expected：1280 下新页和 rl-gym 的三页、prm-orm 都是 `scrollingPre=[] scrollingAc=[]`；bon-beam-mcts `scrollingAc=[{"i":0,"over":68}]`、ppo-clip-gae `scrollingAc=[{"i":0,"over":136}]` 是改之前就有的（这两页的代码没有动，D62/D89 的例外）。390 下新页 `scrollingAc=[{"i":0,"over":176}]`（手撕代码在自己的框里横向滚动）。

390 下展开全部答案时新页 6 个公式都放得下，最紧的还剩约 94px。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再拖滑块、悬停：图在「图示」一节，四个滑块（做法、λ、$w$、$m$）的值都在一行里，切到「锚状态（GiGPO）」「分叉比较」时格子和读数一起变；正的格子是主色、负的是警示色，数越大越实，真实优势是 0 的四格是灰色虚线框；读数的三行跟着当前做法亮。悬停代码里 `turn_gae` 递推的一行，做法是轮级 GAE 时 24 个格子和三行读数一起亮，换成别的做法就只有代码那一行亮。手机上图缩放在自己的框里，页面不横向滚动。首页「RL Gym / 环境」的卡片是「6 个知识点 · 32 题」，模块页按 order 列出六页。六个已有页面各自的那一句指向本页，`related` 里有本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/rl-gym/multi_turn_credit.py solutions/rl-gym/test_multi_turn_credit.py src/content/topics/rl-gym/multi-turn-credit.mdx tests/e2e/multi-turn-credit.spec.ts src/content/topics/rl-gym/rl-env-interface.mdx src/content/topics/rl-gym/tool-use-rl.mdx src/content/topics/rl-gym/reward-shaping.mdx src/content/topics/alignment-rl/prm-orm.mdx src/content/topics/reasoning/bon-beam-mcts.mdx src/content/topics/alignment-rl/ppo-clip-gae.mdx tests/e2e/reward-shaping.spec.ts README.md
git commit -m "feat: multi-turn-credit topic, the sixth page of the rl-gym module, with why the outcome reward of a multi-turn task has to be split over the turns (one bad query and one good one get the same trajectory-level advantage), turn-level GAE with gamma and lambda per turn and a critic per turn, GiGPO's anchor states (steps with an identical environment state are grouped across trajectories and turns, the step-level advantage added to the episode-level one with weight 1, assuming states recur exactly), branching from an intermediate state (sibling returns as the baseline, unbiased for the advantage of the turn when the environment can be forked, with an exact mean squared error of 5/48 + 3/(16m) on the toy), what each of the four assumes and costs, long horizons (ArCHer, SWEET-RL, hindsight credit), and in NumPy the trajectory-level advantage, the per-step returns, GiGPO's step-level and combined advantages, turn-level GAE checked against ppo_clip_gae.gae, the expansion to tokens and the branching advantage, tested against every cell of the figure, the exact errors, tests and E2E; rl-env-interface, tool-use-rl, reward-shaping, prm-orm, bon-beam-mcts and ppo-clip-gae point here and list it as related both ways"
```

---

### Task 5: env-scaling 的 Compare 面板（`EnvScalePanel`）

**推荐模型：** standard（两个面板是写死的文字，另两个面板的题和数由一个小生成器、玩具解题者和奖励公式算出；和 Task 6 的 Python 是同一套伪随机数和规则）

**Files:**
- Create: `src/lib/env-scaling.ts`、`src/components/viz/EnvScalePanel.tsx`、`tests/unit/env-scaling.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `esp__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：无（纯 HTML 面板，不用 `Board`）。
- Produces：
  - `src/lib/env-scaling.ts`：`ES_KINDS`（`repo`、`bug`、`gen`、`self`）、`EsKind`、`ES_SLIP`（15）、`EsLcg`（`new EsLcg(seed)`，`below(n)`）、`EsOp`、`EsTask`（`seed`、`x`、`ops`、`answer`）、`esApply(v, op, a)`、`esMakeTask(seed, difficulty)`（难度不是大于等于 1 的整数时抛错）、`esPrompt(task)`、`esReference(task)`、`esVerify(task, response)`（0 或 1）、`esToySolve(task, rng)`、`esPassCount(task, n = 10)`、`esKeep(task, k, lo = 3, hi = 7)`、`esLearnability(k, n)`、`ES_GEN`（种子 16，难度 1、4、8，$n = 10$，区间 3 到 7）、`ES_SELF`（$n = 8$，答对 8、3、0 次）、`EsItem`、`EsPanel`、`esFmt(x)`、`esGenItems()`、`esSelfItems()`、`esPanel(kind)`。
  - `src/components/viz/EnvScalePanel.tsx`：默认导出 `EnvScalePanel({ kind })`（静态，页面里不加 `client:` 指令）。`div.esp[data-esp]`：两个 `p.esp__line`（`data-hl="src"` 的「任务」行、`data-hl="verify"` 的「判分」行，里面 `span.esp__k` 和 `span.esp__v`）；程序生成和自我出题还有 `p.esp__rule`；`ul.esp__items` 里每项一个 `li.esp__item.esp__item--keep|drop[data-item]`，前三个面板 `data-hl="keep"`、自我出题 `data-hl="learn"`，里面 `span.esp__what`（程序生成的题面加 `mono`）和 `span.esp__tag`。
  - 联动 key：`src`、`verify`、`keep`、`learn`。Task 6 的 `env_scaling.py` 用同样的四个 key（`make_task` 生成每一步运算的一行、`verify` 比答案的一行、`keep` 的 return、`learnability` 的 return），页面的维度表给「来源」「verifier」两列挂 `src`、`verify`。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/env-scaling.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import EnvScalePanel from '../../src/components/viz/EnvScalePanel';
import {
  ES_GEN,
  ES_KINDS,
  ES_SELF,
  ES_SLIP,
  EsLcg,
  esFmt,
  esKeep,
  esLearnability,
  esMakeTask,
  esPanel,
  esPassCount,
  esPrompt,
  esReference,
  esToySolve,
  esVerify,
  type EsKind,
} from '../../src/lib/env-scaling';

const render = (kind: EsKind) => renderToStaticMarkup(<EnvScalePanel kind={kind} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const items = (html: string) =>
  [...html.matchAll(/<li class="esp__item esp__item--(keep|drop)" data-item="(\d+)" data-hl="(\w+)"><span class="esp__what( mono)?">([^<]*)<\/span><span class="esp__tag">([^<]*)<\/span><\/li>/g)].map(
    (m) => [m[1], m[2], m[3], m[4] ? 'mono' : '', m[5], m[6]].join('|'),
  );

describe('the generator, the verifier and the toy solver', () => {
  it('the pseudo-random stream scrambles the seed first, then x ← (75x + 74) mod 65537', () => {
    const r = new EsLcg(16);
    expect(r.x).toBe(58215);
    expect([0, 1, 2, 3, 4].map(() => r.below(100))).toEqual([57, 47, 23, 70, 44]);
  });

  it('a seed and a difficulty give one task, and a harder one adds steps to the same start', () => {
    expect(esMakeTask(16, 4)).toEqual({ seed: 16, x: 6, ops: [['+', 6], ['-', 1], ['*', 2], ['*', 2]], answer: 44 });
    expect(esMakeTask(16, 4)).toEqual(esMakeTask(16, 4));
    expect(esPrompt(esMakeTask(16, 8))).toBe('6 +6 −1 ×2 ×2 ×2 −2 ×2 +4 = ?');
    expect(esMakeTask(16, 8).ops.slice(0, 4)).toEqual(esMakeTask(16, 4).ops);
    expect(esPrompt(esMakeTask(17, 4))).toBe('7 ×2 ×3 −1 ×2 = ?');
    expect(() => esMakeTask(16, 0)).toThrow(/difficulty/);
    expect(() => esMakeTask(16, 1.5)).toThrow(/difficulty/);
  });

  it('the reference solution has one step per difficulty and its last step is the answer', () => {
    expect(esReference(esMakeTask(16, 8))).toEqual([12, 11, 22, 44, 88, 86, 172, 176]);
    for (let d = 1; d <= 10; d++) {
      const t = esMakeTask(5, d);
      const ref = esReference(t);
      expect(ref.length).toBe(d);
      expect(ref[d - 1]).toBe(t.answer);
      expect(esVerify(t, String(ref[d - 1]))).toBe(1);
    }
  });

  it('the verifier takes the last integer in the response, negative ones too', () => {
    const t = esMakeTask(16, 4);
    expect(esVerify(t, '答案是 44')).toBe(1);
    expect(esVerify(t, '先得 12，最后是 44')).toBe(1);
    expect(esVerify(t, '44，不对，是 45')).toBe(0);
    expect(esVerify(t, '不知道')).toBe(0);
    expect(esVerify({ ...t, answer: -22 }, '答案是 -22')).toBe(1);
    expect(esVerify({ ...t, answer: 22 }, '答案是 -22')).toBe(0);
  });

  it('the toy solver slips by +1 with probability 15% per step, so the count falls with difficulty', () => {
    expect(ES_SLIP).toBe(15);
    expect(esToySolve(esMakeTask(16, 4), new EsLcg(10016))).toBe('答案是 44');
    expect([1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((d) => esPassCount(esMakeTask(16, d)))).toEqual([8, 7, 7, 7, 4, 3, 4, 2, 2, 2]);
    expect([3, 5].map((n) => esPassCount(esMakeTask(16, 4), n))).toEqual([2, 3]);
  });
});

describe('the filters and the proposer’s reward', () => {
  it('keeps a task answered right 3 to 7 times out of 10, both ends included, and only if the reference passes', () => {
    const t = esMakeTask(16, 4);
    expect([0, 2, 3, 5, 7, 8, 10].map((k) => esKeep(t, k))).toEqual([false, false, true, true, true, false, false]);
    expect(esKeep({ ...t, answer: t.answer + 1 }, 5)).toBe(false);
    expect([1, 2, 3].map((k) => esKeep(t, k, 2, 2))).toEqual([false, true, false]);
  });

  it('Absolute Zero’s learnability is 0 when the solver never or always succeeds, and 1 − k/n in between', () => {
    expect([0, 1, 3, 7, 8].map((k) => esLearnability(k, 8))).toEqual([0, 0.875, 0.625, 0.125, 0]);
    expect(esFmt(0.625)).toBe('0.625');
    expect(esFmt(2 / 3)).toBe('0.667');
    expect(esFmt(0)).toBe('0');
  });
});

describe('the panels', () => {
  it('each panel has one 任务 line and one 判分 line, in that order, with its own text', () => {
    for (const k of ES_KINDS) expect(render(k)).not.toContain('<!--');
    const lines = ES_KINDS.map((k) => [...render(k).matchAll(/<p class="esp__line" data-hl="(\w+)"><span class="esp__k">([^<]*)<\/span><span class="esp__v">([^<]*)<\/span><\/p>/g)].map((m) => `${m[1]}|${m[2]}|${m[3]}`));
    expect(lines).toEqual([
      ['src|任务|真实的 issue 和修复它的提交，仓库停在修复之前', 'verify|判分|提交里的测试：修复前失败、修复后通过'],
      ['src|任务|测试全过的仓库，改坏一个函数', 'verify|判分|仓库原有的测试'],
      ['src|任务|生成器：种子和难度（步数）', 'verify|判分|取回答里最后一个整数，和答案比'],
      ['src|任务|模型写程序和输入', 'verify|判分|代码执行器算出输出，和解题者的答案比'],
    ]);
  });

  it('the rows below say which tasks stay, in order, kept ones framed solid and dropped ones dashed', () => {
    expect(items(render('repo'))).toEqual([
      'keep|0|keep||有测试修复前失败、修复后通过|留下',
      'drop|1|keep||没有哪条测试由失败变通过|扔掉',
      'drop|2|keep||依赖装不上，测试跑不起来|扔掉',
    ]);
    expect(items(render('bug'))).toEqual(['keep|0|keep||改坏以后有测试失败|留下', 'drop|1|keep||改坏以后测试还是全过|扔掉']);
    expect(items(render('gen'))).toEqual([
      'drop|0|keep|mono|6 +6 = ?|对 8 次，太简单',
      'keep|1|keep|mono|6 +6 −1 ×2 ×2 = ?|对 7 次，留下',
      'drop|2|keep|mono|6 +6 −1 ×2 ×2 ×2 −2 ×2 +4 = ?|对 2 次，太难',
    ]);
    expect(items(render('self'))).toEqual(['drop|0|learn||8 次全对|奖励 0', 'keep|1|learn||对 3 次|奖励 0.625', 'drop|2|learn||全错|奖励 0']);
  });

  it('the generated tasks come from the exported settings and the code, not from literals', () => {
    expect(ES_GEN).toEqual({ seed: 16, difficulties: [1, 4, 8], n: 10, lo: 3, hi: 7 });
    expect(ES_SELF).toEqual({ n: 8, ks: [8, 3, 0] });
    expect(esPanel('gen').items.map((i) => i.what)).toEqual(ES_GEN.difficulties.map((d) => esPrompt(esMakeTask(ES_GEN.seed, d))));
    expect(render('gen')).toContain('<p class="esp__rule">解题者答 10 次，对 3 到 7 次的留下</p>');
    expect(render('self')).toContain('<p class="esp__rule">解题者答 8 次，奖励给出题者</p>');
    expect(render('repo')).not.toContain('esp__rule');
    expect(render('bug')).not.toContain('esp__rule');
  });

  it('counts the keys: one src and one verify per panel, keep on the first three panels’ rows, learn on the last one’s', () => {
    const keys = ES_KINDS.map((k) => ['src', 'verify', 'keep', 'learn'].map((key) => count(render(k), new RegExp(`data-hl="${key}"`, 'g'))));
    expect(keys).toEqual([
      [1, 1, 3, 0],
      [1, 1, 2, 0],
      [1, 1, 3, 0],
      [1, 1, 0, 3],
    ]);
    expect(ES_KINDS.map((k) => new RegExp(`^<div class="esp" data-esp="${k}">`).test(render(k)))).toEqual([true, true, true, true]);
  });
});
```

数字都能手算：种子 16 的起点是 6，前四步是 $+6$、$-1$、$\times 2$、$\times 2$，答案 44；难度 8 再接 $\times 2$、$-2$、$\times 2$、$+4$，答案 176。玩具解题者只会多算 1，三种运算都是增函数，算错一次答案就不对，所以答对的概率是 $0.85^d$；面板里的 8、7、2 次是种子 16 的那一次抽样。Task 6 的 pytest 锁同样的数。每个面板的渲染结果里都没有注释节点（`<!--`，React 在相邻的文字节点之间插的那种），测试逐个面板查。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/env-scaling.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/EnvScalePanel'`（或 `../../src/lib/env-scaling`）。

- [ ] **Step 3: 生成器、verifier、过滤和面板的数据**

新建 `src/lib/env-scaling.ts`：

```ts
/**
 * env-scaling 的图：四类环境来源各一个面板（示意）。每个面板三部分：任务从哪来、怎样判分、哪些题留下。
 * 真实仓库和合成 bug 两个面板是写死的文字；程序生成和自我出题两个面板的题和数按 solutions/rl-gym/env_scaling.py
 * 同一套算法算出：生成器、verifier、玩具解题者、过滤的区间，和 Absolute Zero 给出题者的奖励。
 */

export const ES_KINDS = ['repo', 'bug', 'gen', 'self'] as const;
export type EsKind = (typeof ES_KINDS)[number];

const M = 65537;
/** 玩具解题者每一步算错的概率（百分比） */
export const ES_SLIP = 15;

/** x ← (75x + 74) mod 65537，种子先乘 40503 打散；和 env_scaling.py 的 Lcg 一样 */
export class EsLcg {
  x: number;
  constructor(seed: number) {
    this.x = (seed * 40503) % M;
  }
  below(n: number): number {
    this.x = (75 * this.x + 74) % M;
    return this.x % n;
  }
}

export type EsOp = '+' | '-' | '*';
export interface EsTask {
  seed: number;
  x: number;
  ops: [EsOp, number][];
  answer: number;
}

const SYM: Record<EsOp, string> = { '+': '+', '-': '−', '*': '×' };
const OPS: EsOp[] = ['+', '-', '*'];
export const esApply = (v: number, op: EsOp, a: number) => (op === '+' ? v + a : op === '-' ? v - a : v * a);

/** 生成器：种子决定起点和每一步的运算，难度就是步数；乘法只乘 2 或 3，加减 1 到 9 */
export function esMakeTask(seed: number, difficulty: number): EsTask {
  if (!Number.isInteger(difficulty) || difficulty < 1) throw new Error('difficulty must be an integer >= 1');
  const rng = new EsLcg(seed);
  const x = 1 + rng.below(9);
  const ops: [EsOp, number][] = [];
  for (let i = 0; i < difficulty; i++) {
    const op = OPS[rng.below(3)];
    ops.push([op, op === '*' ? 2 + rng.below(2) : 1 + rng.below(9)]);
  }
  const answer = ops.reduce((v, [op, a]) => esApply(v, op, a), x);
  return { seed, x, ops, answer };
}

/** 题面：「6 +6 −1 ×2 ×2 = ?」 */
export const esPrompt = (t: EsTask) => [String(t.x), ...t.ops.map(([op, a]) => `${SYM[op]}${a}`)].join(' ') + ' = ?';

/** 参考解：每一步的结果 */
export function esReference(t: EsTask): number[] {
  const steps: number[] = [];
  let v = t.x;
  for (const [op, a] of t.ops) {
    v = esApply(v, op, a);
    steps.push(v);
  }
  return steps;
}

/** verifier：取回答里的最后一个整数，和答案比 */
export function esVerify(t: EsTask, response: string): 0 | 1 {
  const nums = response.match(/-?\d+/g);
  return nums !== null && Number(nums[nums.length - 1]) === t.answer ? 1 : 0;
}

/** 玩具解题者：每一步有 ES_SLIP% 的概率多算 1 */
export function esToySolve(t: EsTask, rng: EsLcg): string {
  let v = t.x;
  for (const [op, a] of t.ops) {
    v = esApply(v, op, a);
    if (rng.below(100) < ES_SLIP) v += 1;
  }
  return `答案是 ${v}`;
}

/** 解题者答 n 次，数答对几次；它的伪随机数从 10000 + 种子开始 */
export function esPassCount(t: EsTask, n = 10): number {
  const rng = new EsLcg(10000 + t.seed);
  let k = 0;
  for (let i = 0; i < n; i++) k += esVerify(t, esToySolve(t, rng));
  return k;
}

/** 两道过滤：参考解要能过 verifier，答对的次数在 lo 到 hi 之间（两端都算） */
export function esKeep(t: EsTask, k: number, lo = 3, hi = 7): boolean {
  const ref = esReference(t);
  return esVerify(t, String(ref[ref.length - 1])) === 1 && lo <= k && k <= hi;
}

/** Absolute Zero 给出题者的奖励：n 次全错是 0，否则是 1 减去答对的比例 */
export const esLearnability = (k: number, n: number) => (k === 0 ? 0 : 1 - k / n);

/** 程序生成面板：同一个种子的三个难度，解题者各答 10 次，对 3 到 7 次的留下 */
export const ES_GEN = { seed: 16, difficulties: [1, 4, 8], n: 10, lo: 3, hi: 7 } as const;
/** 自我出题面板：解题者答 8 次（Absolute Zero 估一道题的正确率用 8 个样本），三道题各答对几次 */
export const ES_SELF = { n: 8, ks: [8, 3, 0] } as const;

export interface EsItem {
  what: string;
  tag: string;
  ok: boolean;
  /** 程序生成的题面写成等宽字 */
  mono?: boolean;
}
export interface EsPanel {
  src: string;
  verify: string;
  rule?: string;
  items: EsItem[];
}

export const esFmt = (x: number) => String(Number(x.toFixed(3)));

export function esGenItems(): EsItem[] {
  const { seed, difficulties, n, lo, hi } = ES_GEN;
  return difficulties.map((d) => {
    const t = esMakeTask(seed, d);
    const k = esPassCount(t, n);
    const ok = esKeep(t, k, lo, hi);
    const why = ok ? '留下' : k > hi ? '太简单' : '太难';
    return { what: esPrompt(t), tag: `对 ${k} 次，${why}`, ok, mono: true };
  });
}

export function esSelfItems(): EsItem[] {
  const { n, ks } = ES_SELF;
  return ks.map((k) => {
    const r = esLearnability(k, n);
    return { what: k === n ? `${n} 次全对` : k === 0 ? '全错' : `对 ${k} 次`, tag: `奖励 ${esFmt(r)}`, ok: r > 0 };
  });
}

export function esPanel(kind: EsKind): EsPanel {
  switch (kind) {
    case 'repo':
      return {
        src: '真实的 issue 和修复它的提交，仓库停在修复之前',
        verify: '提交里的测试：修复前失败、修复后通过',
        items: [
          { what: '有测试修复前失败、修复后通过', tag: '留下', ok: true },
          { what: '没有哪条测试由失败变通过', tag: '扔掉', ok: false },
          { what: '依赖装不上，测试跑不起来', tag: '扔掉', ok: false },
        ],
      };
    case 'bug':
      return {
        src: '测试全过的仓库，改坏一个函数',
        verify: '仓库原有的测试',
        items: [
          { what: '改坏以后有测试失败', tag: '留下', ok: true },
          { what: '改坏以后测试还是全过', tag: '扔掉', ok: false },
        ],
      };
    case 'gen':
      return {
        src: '生成器：种子和难度（步数）',
        verify: '取回答里最后一个整数，和答案比',
        rule: `解题者答 ${ES_GEN.n} 次，对 ${ES_GEN.lo} 到 ${ES_GEN.hi} 次的留下`,
        items: esGenItems(),
      };
    case 'self':
      return {
        src: '模型写程序和输入',
        verify: '代码执行器算出输出，和解题者的答案比',
        rule: `解题者答 ${ES_SELF.n} 次，奖励给出题者`,
        items: esSelfItems(),
      };
  }
}
```

伪随机数的递推和 multi-turn-credit 的一样（$x \leftarrow (75x + 74) \bmod 65537$），种子先乘 40503 打散：不打散时相邻种子的第一个数只差 75，起点模 9 只落在 3 个值上。

- [ ] **Step 4: 组件**

新建 `src/components/viz/EnvScalePanel.tsx`：

```tsx
import { esPanel, type EsKind } from '../../lib/env-scaling';

interface Props {
  kind: EsKind;
}

/**
 * env-scaling 页 Compare 面板（静态，纯 HTML）：真实仓库、合成 bug、程序生成、自我出题各一个。
 * 每个面板上面两行是任务从哪来、怎样判分，下面几行是哪些题留下：留下的是主色的实线框，扔掉的是虚线框；
 * 自我出题那个面板下面是出题者拿到的奖励，奖励大于 0 的是实线框。
 * 联动 key：src（「任务」一行 ↔ 维度表「来源」一列 ↔ env_scaling.py 生成每一步运算的一行）、
 * verify（「判分」一行 ↔「verifier」一列 ↔ verify 比答案的一行）、
 * keep（前三个面板留下或扔掉的那几行 ↔ keep 里决定留不留的一行）、
 * learn（自我出题面板的奖励那几行 ↔ learnability 的一行）。
 */
export default function EnvScalePanel({ kind }: Props) {
  const p = esPanel(kind);
  const key = kind === 'self' ? 'learn' : 'keep';
  return (
    <div className="esp" data-esp={kind}>
      <p className="esp__line" data-hl="src">
        <span className="esp__k">任务</span>
        <span className="esp__v">{p.src}</span>
      </p>
      <p className="esp__line" data-hl="verify">
        <span className="esp__k">判分</span>
        <span className="esp__v">{p.verify}</span>
      </p>
      {p.rule && <p className="esp__rule">{p.rule}</p>}
      <ul className="esp__items">
        {p.items.map((it, i) => (
          <li key={i} className={`esp__item esp__item--${it.ok ? 'keep' : 'drop'}`} data-item={i} data-hl={key}>
            <span className={it.mono ? 'esp__what mono' : 'esp__what'}>{it.what}</span>
            <span className="esp__tag">{it.tag}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/env-scaling.test.tsx`
Expected：`Tests  11 passed (11)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- EnvScalePanel（env-scaling 的 Compare 面板：任务从哪来、怎样判分、哪些题留下） ---------- */
.cmp:has(.esp) .cmp__panels { grid-auto-columns: minmax(0, 1fr); gap: 8px; }
.cmp:has(.esp) .cmp__arrow { display: none; }
.esp__line { margin: 6px 0 0; display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 0 6px; padding: 2px 4px; border-radius: 4px; font-size: 0.7rem; line-height: 1.45; }
.esp__k { font-weight: 700; color: var(--text-2); white-space: nowrap; }
.esp__v { color: var(--text); }
.esp__rule { margin: 6px 0 0; font-size: 0.7rem; line-height: 1.45; color: var(--text-2); }
.esp__items { list-style: none; margin: 6px 0 0; padding: 0; display: grid; gap: 4px; }
/* 留下的（自我出题里奖励大于 0 的）是主色的实线框，扔掉的是虚线框；上面是题面或说明，标签在下一行靠右 */
.esp__item { display: grid; gap: 2px; padding: 3px 5px; border-radius: 4px; font-size: 0.7rem; line-height: 1.45; }
.esp__item--keep { border: 1px solid var(--accent); }
.esp__item--drop { border: 1px dashed var(--viz-muted); }
.esp__what { color: var(--text); overflow-wrap: anywhere; }
.esp__tag { justify-self: end; padding: 0 4px; border-radius: 3px; color: var(--text-2); white-space: nowrap; }
.esp__item--keep .esp__tag { color: var(--accent); background: var(--accent-soft); }
.esp__line[data-hl-on], .esp__item[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

留下的项是主色的实线框、标签是主色字加主色的浅底（和 `trp__mask--on` 一样的组合），扔掉的项是灰色的虚线框。行是 HTML，高亮的样式写在 `[data-hl-on]` 上。没有新的文字和背景组合，`contrast.test.ts` 不用改。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/env-scaling.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/10b-logs/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 17 条改 `src/lib/env-scaling.ts`，第 18 到 21 条改 `src/components/viz/EnvScalePanel.tsx`：
1. `this.x = (seed * 40503) % M;` 改成 `this.x = seed % M;`（种子不打散，相邻的种子起点只有 3、6、9 三种）：`6 failed`
2. `this.x = (75 * this.x + 74) % M;` 改成 `this.x = (75 * this.x + 74) % 65536;`（伪随机数和 Python 那边不一样）：`6 failed`
3. `ops.push([op, op === '*' ? 2 + rng.below(2) : 1 + rng.below(9)]);` 改成 `ops.push([op, op === '*' ? 2 : 1 + rng.below(9)]);`（乘法总是乘 2，还少用了一个随机数）：`5 failed`
4. `if (!Number.isInteger(difficulty) || difficulty < 1) throw` 改成 `if (!Number.isInteger(difficulty) || difficulty < 0) throw`（难度 0 也生成一道没有运算的题）：`1 failed`
5. `return nums !== null && Number(nums[nums.length - 1]) === t.answer ? 1 : 0;` 改成 `return nums !== null && Number(nums[0]) === t.answer ? 1 : 0;`（取第一个整数）：`1 failed`
6. `const nums = response.match(/-?\d+/g);` 改成 `const nums = response.match(/\d+/g);`（负号丢了）：`1 failed`
7. `if (rng.below(100) < ES_SLIP) v += 1;` 改成 `if (rng.below(100) <= ES_SLIP) v += 1;`（算错的概率是 16%）：`2 failed`
8. `const rng = new EsLcg(10000 + t.seed);` 改成 `const rng = new EsLcg(t.seed);`（解题者和生成器用同一条伪随机数流）：`2 failed`
9. `return esVerify(t, String(ref[ref.length - 1])) === 1 && lo <= k && k <= hi;` 改成 `return esVerify(t, String(ref[ref.length - 1])) === 1 && lo < k && k <= hi;`（对 3 次的题被扔掉）：`1 failed`
10. `return esVerify(t, String(ref[ref.length - 1])) === 1 && lo <= k && k <= hi;` 改成 `return esVerify(t, String(ref[ref.length - 1])) === 1 && lo <= k && k < hi;`（对 7 次的题被扔掉）：`2 failed`
11. `return esVerify(t, String(ref[ref.length - 1])) === 1 && lo <= k && k <= hi;` 改成 `return lo <= k && k <= hi;`（答案写错的题也留下）：`1 failed`
12. `return esVerify(t, String(ref[ref.length - 1])) === 1 && lo <= k && k <= hi;` 改成 `return esVerify(t, String(ref[ref.length - 1])) === 1 && k <= hi;`（解题者从来答不对的题也留下）：`2 failed`
13. `export const esLearnability = (k: number, n: number) => (k === 0 ? 0 : 1 - k / n);` 改成 `export const esLearnability = (k: number, n: number) => 1 - k / n;`（全错的题拿到奖励 1）：`2 failed`
14. `const why = ok ? '留下' : k > hi ? '太简单' : '太难';` 改成 `const why = ok ? '留下' : k < lo ? '太简单' : '太难';`（太简单和太难标反了）：`1 failed`
15. `export const ES_GEN = { seed: 16, difficulties: [1, 4, 8], n: 10, lo: 3, hi: 7 } as const;` 改成 `export const ES_GEN = { seed: 16, difficulties: [1, 8, 4], n: 10, lo: 3, hi: 7 } as const;`（后两道题对调）：`2 failed`
16. `export const ES_SELF = { n: 8, ks: [8, 3, 0] } as const;` 改成 `export const ES_SELF = { n: 8, ks: [0, 3, 8] } as const;`（全对和全错对调）：`2 failed`
17. `ok: r > 0 };` 改成 `ok: r >= 0 };`（奖励是 0 的行也画成实线框）：`1 failed`
18. `it.ok ? 'keep' : 'drop'` 改成 `it.ok ? 'drop' : 'keep'`（实线框和虚线框对调）：`1 failed`
19. `const key = kind === 'self' ? 'learn' : 'keep';` 改成 `const key = 'keep';`（自我出题的奖励行挂成 keep）：`2 failed`
20. `<span className="esp__k">任务</span>` 改成 `<span className="esp__k">判分</span>`（两行的标签写成一样）：`1 failed`
21. `{p.rule && <p className="esp__rule">{p.rule}</p>}` 改成 `<p className="esp__rule">{p.rule}</p>`（没有规则的面板也画一个空行）：`1 failed`

第 9 到 12 条是过滤的边界：对 3 次、对 7 次的题被扔掉，答案写错的题、从来答不对的题被留下。第 5、6、9、10、11、12、13 条在 Task 6 的 Python 一侧有对应的错误，那边的测试也抓得住。

- [ ] **Step 8: README**

`README.md`，在 `MlpBackpropStepper` 那一条前面插入一条：

原文：

```yaml
  - `MlpBackpropStepper`（
```

改成：

```yaml
  - `EnvScalePanel`（env-scaling 的 Compare 面板，静态）：`<EnvScalePanel kind="repo|bug|gen|self" />`。真实仓库、合成 bug、程序生成、自我出题各一个面板（代码驱动的合成世界只在维度表里）。每个面板上面两行是「任务」（从哪来）和「判分」（怎样判对错），下面几行是哪些题留下：留下的是主色的实线框，扔掉的是虚线框。真实仓库和合成 bug 两个面板是写死的文字；程序生成的面板是种子 16 在难度 1、4、8 上生成的三道题（`6 +6 = ?` 到 `6 +6 −1 ×2 ×2 ×2 −2 ×2 +4 = ?`），玩具解题者（每一步有 15% 的概率多算 1）各答 10 次，对 8、7、2 次，只留下对 3 到 7 次的那道；自我出题的面板是解题者答 8 次时出题者拿到的奖励（Absolute Zero 的规则：全对、全错都是 0，对 3 次是 0.625）。生成器、verifier、玩具解题者、过滤的区间和奖励在 `src/lib/env-scaling.ts`，和 `solutions/rl-gym/env_scaling.py` 一样。联动 key：`src`、`verify`、`keep`、`learn`。行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `esp__` 一节；同一节用 `.cmp:has(.esp)` 去掉了面板之间的箭头。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  116 passed (116)`、`Tests  993 passed (993)`；pytest `764 passed`；`94 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`
Expected：`764 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1319 passed`、`11 skipped`（这个任务只加单元测试，面板还没有页面用）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/env-scaling.ts src/components/viz/EnvScalePanel.tsx tests/unit/env-scaling.test.tsx | command grep -wE "POMDP|API|SWE|EM|QA|TIR|OOM|ID|EOS|FN|FP|RAG|PR|AZR|MCP|LCG"`
Expected：没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/env-scaling.ts src/components/viz/EnvScalePanel.tsx tests/unit/env-scaling.test.tsx src/styles/viz.css README.md
git commit -m "feat: EnvScalePanel for env-scaling (four illustrative panels, real repositories, synthetic bugs, procedural generation and self-play task proposal, each with where the task comes from, how it is judged and which tasks are kept, kept ones framed solid and dropped ones dashed; the real-repository panel keeps an issue only when a test fails before the fix and passes after it, the synthetic-bug panel keeps a broken function only when a test fails; the procedural-generation panel shows the tasks seed 16 gives at difficulty 1, 4 and 8, answered right 8, 7 and 2 times out of 10 by a toy solver that adds 1 at each step with probability 15%, of which only the one with 7 is kept by the band of 3 to 7 inclusive; the self-play panel shows the proposer's reward under Absolute Zero's rule for 8, 3 and 0 right answers out of 8, 0, 0.625 and 0; the generator, the verifier that takes the last integer, the toy solver, the filters and the reward are the twins of env_scaling.py)"
```

---

### Task 6: env-scaling 知识点（纯 Python 解法 + 页面 + E2E），rl-gym 模块的第七页；verifiers、tool-use-rl、rl-env-interface 加指针，三页互为 related

**推荐模型：** standard（解法的生成器和过滤要和 Task 5 的 TS 一致；四个已有页面按原文替换，其中三页是 10a 的；改两个已有的 E2E 断言）

**Files:**
- Create: `solutions/rl-gym/env_scaling.py`、`solutions/rl-gym/test_env_scaling.py`、`src/content/topics/rl-gym/env-scaling.mdx`、`tests/e2e/env-scaling.spec.ts`
- Modify: `src/content/topics/rl-gym/verifiers.mdx`（`verifier-sandbox` 的追问末尾、`related`）、`src/content/topics/rl-gym/code-env-hacking.mdx`（`related`）、`src/content/topics/rl-gym/tool-use-rl.mdx`（`toolrl-sim-env` 的追问末尾、`related`）、`src/content/topics/rl-gym/rl-env-interface.mdx`（「直觉」一节「状态转移靠不靠得住」那一条）、`tests/e2e/verifiers.spec.ts`、`tests/e2e/code-env-hacking.spec.ts`（`related` 的断言）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 5 的 `EnvScalePanel`（默认导出，`kind` 是 `repo`、`bug`、`gen`、`self`）和四个联动 key（`src`、`verify`、`keep`、`learn`）；页面标题「Verifier：规则匹配、代码沙箱与模型判定」「代码环境里的 reward hacking：改测试、写死输出与防御」「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」（10a）、「工具调用 RL：Search-R1、ReTool 与检索结果的掩码」（Task 2）、「baseline、优势与方差缩减」（rl-basics）、「RLVR：可验证奖励的 RL」「RL 能否扩展推理能力：pass@k 之争」。
- Produces：
  - 页面 `rl-gym/env-scaling`：标题「环境规模化：真实仓库、合成环境与自动出题」，`order: 7`，5 道题 `envscale-sources`（概念）、`envscale-compare`（对比）、`envscale-checks`（开放）、`envscale-selfplay`（开放）、`envscale-budget`（开放）；`related: [verifiers, code-env-hacking, tool-use-rl]`（难度筛选与课程的那一页由 10c 建，本页先写纯文字）。
  - `env_scaling.py`：区域里的 `make_task(seed, difficulty)`（返回 `{seed, x, ops, answer}`，难度不是大于等于 1 的整数时抛 `ValueError`）、`verify(task, response)`（0 或 1）、`keep(task, k, lo=3, hi=7)`、`dedup(tasks, held_out=())`、`learnability(k, n)`；区域外的 `M`、`SLIP`、`SYM`、`Lcg`、`apply`、`prompt`、`reference`、`toy_solve`、`pass_count(task, n=10)`、`build(seeds, difficulty, n=10, lo=3, hi=7, held_out=())`。后面的任务不导入它。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-gym/test_env_scaling.py`：

```python
from math import comb

import pytest

from env_scaling import (
    Lcg,
    apply,
    build,
    dedup,
    keep,
    learnability,
    make_task,
    pass_count,
    prompt,
    reference,
    toy_solve,
    verify,
)


def test_a_seed_and_a_difficulty_give_one_task_and_a_harder_one_adds_steps():
    r = Lcg(16)
    assert r.x == 58215
    assert [r.below(100) for _ in range(5)] == [57, 47, 23, 70, 44]
    assert make_task(16, 4) == {"seed": 16, "x": 6, "ops": [("+", 6), ("-", 1), ("*", 2), ("*", 2)], "answer": 44}
    assert make_task(16, 4) == make_task(16, 4)
    assert prompt(make_task(16, 8)) == "6 +6 −1 ×2 ×2 ×2 −2 ×2 +4 = ?"
    assert make_task(16, 8)["ops"][:4] == make_task(16, 4)["ops"]
    assert prompt(make_task(17, 4)) == "7 ×2 ×3 −1 ×2 = ?"
    for bad in (0, 1.5):
        with pytest.raises(ValueError):
            make_task(16, bad)


def test_the_reference_has_one_step_per_difficulty_and_passes_the_verifier():
    assert reference(make_task(16, 8)) == [12, 11, 22, 44, 88, 86, 172, 176]
    for seed in range(1, 51):
        for d in range(1, 11):
            t = make_task(seed, d)
            ref = reference(t)
            assert len(ref) == d and ref[-1] == t["answer"]
            assert verify(t, str(ref[-1])) == 1


def test_the_verifier_takes_the_last_integer_negative_ones_too():
    t = make_task(16, 4)
    assert verify(t, "答案是 44") == 1
    assert verify(t, "先得 12，最后是 44") == 1
    assert verify(t, "44，不对，是 45") == 0
    assert verify(t, "不知道") == 0
    assert verify({**t, "answer": -22}, "答案是 -22") == 1
    assert verify({**t, "answer": 22}, "答案是 -22") == 0


def test_the_toy_solver_is_right_only_without_a_slip_so_the_count_falls_with_difficulty():
    assert toy_solve(make_task(16, 4), Lcg(10016)) == "答案是 44"
    assert [pass_count(make_task(16, d)) for d in range(1, 11)] == [8, 7, 7, 7, 4, 3, 4, 2, 2, 2]
    assert [pass_count(make_task(16, 4), n) for n in (3, 5)] == [2, 3]
    # 三种运算都是增函数：任何一步多算 1，最后的结果都比答案大，所以答对的概率正好是 0.85 的 d 次方
    for seed in range(1, 31):
        t = make_task(seed, 6)
        for i in range(6):
            v = t["x"]
            for j, (op, a) in enumerate(t["ops"]):
                v = apply(v, op, a) + (1 if j == i else 0)
            assert v > t["answer"]
    means = [sum(pass_count(make_task(s, d)) for s in range(1, 201)) / 200 for d in range(1, 11)]
    assert all(abs(m - 10 * 0.85**d) < 0.3 for d, m in zip(range(1, 11), means))
    assert all(a > b for a, b in zip(means, means[1:]))


def test_keep_takes_3_to_7_of_10_both_ends_included_and_only_if_the_reference_passes():
    t = make_task(16, 4)
    assert [keep(t, k) for k in (0, 2, 3, 5, 7, 8, 10)] == [False, False, True, True, True, False, False]
    # 生成器把答案写错了：参考解过不了 verifier，答对几次都扔掉
    assert keep({**t, "answer": t["answer"] + 1}, 5) is False
    assert [keep(t, k, lo=2, hi=2) for k in (1, 2, 3)] == [False, True, False]


def test_dedup_keeps_the_first_of_each_prompt_and_drops_the_held_out_ones():
    a, b, c = make_task(4, 3), make_task(657, 3), make_task(5, 3)
    assert prompt(a) == prompt(b) == "8 ×2 −6 −3 = ?" and a != b
    assert dedup([a, b, c]) == [a, c]
    assert dedup([b, a, c]) == [b, c]
    assert dedup([a, b, c], held_out=[make_task(5, 3)]) == [a]
    assert dedup([]) == []


def test_absolute_zero_learnability():
    assert [learnability(k, 8) for k in (0, 1, 3, 7, 8)] == [0.0, 0.875, 0.625, 0.125, 0.0]
    assert learnability(2, 4) == 0.5


def test_the_pipeline_generates_filters_and_dedups():
    kept, counts = build(range(1, 201), 4)
    assert len(counts) == 200 and len(kept) == 176
    assert all(3 <= counts[t["seed"]] <= 7 for t in kept)
    assert len({prompt(t) for t in kept}) == len(kept)
    # 难度 1 的题只有 9 × 20 种：200 个种子里 29 道过了区间，去重以后剩 27 道
    kept1, counts1 = build(range(1, 201), 1)
    assert sum(3 <= counts1[s] <= 7 for s in range(1, 201)) == 29 and len(kept1) == 27
    # 留下的比例和按 p = 0.85 的 d 次方算的二项分布概率差不多（本页「推导」一节的 0.18、0.887、0.54）
    for d in (1, 4, 8):
        p = 0.85**d
        exact = sum(comb(10, k) * p**k * (1 - p) ** (10 - k) for k in range(3, 8))
        c = build(range(1, 201), d)[1]
        assert abs(sum(3 <= c[s] <= 7 for s in c) / 200 - exact) < 0.06
    kept3, counts3 = build(range(1, 700), 3)
    assert counts3[4] == 7 and counts3[657] == 4
    seeds3 = [t["seed"] for t in kept3]
    assert 4 in seeds3 and 657 not in seeds3
    assert 4 not in [t["seed"] for t in build(range(1, 700), 3, held_out=[make_task(4, 3)])[0]]


def test_the_two_computed_panels_of_the_figure():
    # 和 tests/unit/env-scaling.test.tsx 锁的是同一组数：程序生成的面板是种子 16 的三个难度，自我出题的面板是 8 次里对 8、3、0 次
    rows = []
    for d in (1, 4, 8):
        t = make_task(16, d)
        k = pass_count(t)
        rows.append((prompt(t), k, keep(t, k)))
    assert rows == [("6 +6 = ?", 8, False), ("6 +6 −1 ×2 ×2 = ?", 7, True), ("6 +6 −1 ×2 ×2 ×2 −2 ×2 +4 = ?", 2, False)]
    assert [learnability(k, 8) for k in (8, 3, 0)] == [0.0, 0.625, 0.0]
```

`test_the_two_computed_panels_of_the_figure` 锁的是 Task 5 图里程序生成和自我出题两个面板的题和数，和 `tests/unit/env-scaling.test.tsx` 锁的是同一组；伪随机数的头几个数、种子 16 的题、答对次数 8、7、2 两边各锁一次。玩具解题者答对的比例接近 $0.85^d$、留下的比例接近二项分布的值（本页「推导」一节的 0.18、0.887、0.54），这两条只在 Python 一侧查。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-gym/test_env_scaling.py`
Expected：`ModuleNotFoundError: No module named 'env_scaling'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-gym/env_scaling.py`：

```python
"""env-scaling 的手撕：可调难度的任务生成器、verifier、两道过滤、去重，和自我出题时给出题者的奖励。

纯 Python，不依赖 NumPy。任务是「从 x 开始依次做 d 步整数运算，结果是多少」，难度 d 就是参考解的步数。
生成器只用自己的伪随机数，同一个种子、同一个难度总是同一道题；src/lib/env-scaling.ts 是同一套算法，
本页「图示」一节程序生成和自我出题两个面板里的题和数由它算出。
「解题者」是一个玩具：每一步有 15% 的概率多算 1，只用来演示答对的次数怎样随难度变。
"""

import re

M = 65537
SLIP = 15  # 玩具解题者每一步算错的概率（百分比）
SYM = {"+": "+", "-": "−", "*": "×"}


class Lcg:
    """x ← (75x + 74) mod 65537，递推和 multi_turn_credit.py 的一样；种子先乘 40503 打散，相邻的种子才不会得到相近的题。"""

    def __init__(self, seed):
        self.x = seed * 40503 % M

    def below(self, n):
        self.x = (75 * self.x + 74) % M
        return self.x % n


def apply(v, op, a):
    return v + a if op == "+" else v - a if op == "-" else v * a


def prompt(task):
    # 题面：「6 +6 −1 ×2 ×2 = ?」
    return " ".join([str(task["x"])] + [SYM[op] + str(a) for op, a in task["ops"]]) + " = ?"


def reference(task):
    # 参考解：一步一步算，记下每一步的结果；步数就是难度
    steps, v = [], task["x"]
    for op, a in task["ops"]:
        v = apply(v, op, a)
        steps.append(v)
    return steps


def toy_solve(task, rng):
    # 玩具解题者：每一步有 SLIP% 的概率多算 1；三种运算都是增函数，算错一次答案就不对
    v = task["x"]
    for op, a in task["ops"]:
        v = apply(v, op, a)
        if rng.below(100) < SLIP:
            v += 1
    return f"答案是 {v}"


def pass_count(task, n=10):
    # 解题者答 n 次，数答对几次；它的伪随机数从 10000 + 种子开始，和生成器的分开
    rng = Lcg(10000 + task["seed"])
    return sum(verify(task, toy_solve(task, rng)) for _ in range(n))


# @region:main
def make_task(seed, difficulty):
    # @step:1 生成器：种子决定起点和每一步的运算，难度 d 就是步数
    if not isinstance(difficulty, int) or difficulty < 1:
        raise ValueError("difficulty must be an integer >= 1")
    rng = Lcg(seed)
    x, ops = 1 + rng.below(9), []
    for _ in range(difficulty):
        op = "+-*"[rng.below(3)]
        ops.append((op, 2 + rng.below(2) if op == "*" else 1 + rng.below(9)))  # @hl:src
    v = x
    for op, a in ops:
        v = apply(v, op, a)
    # 答案是生成器自己算的，和参考解分开写：生成器写错了，参考解就过不了 verifier
    return {"seed": seed, "x": x, "ops": ops, "answer": v}


def verify(task, response):
    # @step:2 verifier：取回答里的最后一个整数，和答案比
    nums = re.findall(r"-?\d+", response)
    return int(bool(nums) and int(nums[-1]) == task["answer"])  # @hl:verify


def keep(task, k, lo=3, hi=7):
    # @step:3 两道过滤：参考解要能过 verifier（题是对的），答对的次数在 lo 到 hi 之间（不太简单也不太难）
    # ⚠️ 两端都算在区间里：10 次对 3 次和对 7 次的题都留下
    ok = verify(task, str(reference(task)[-1])) == 1
    return ok and lo <= k <= hi  # @hl:keep


def dedup(tasks, held_out=()):
    # @step:4 去重：题面一样的只留第一道，和评测集里的题一样的也扔掉
    seen, out = {prompt(t) for t in held_out}, []
    for t in tasks:
        if prompt(t) not in seen:
            seen.add(prompt(t))
            out.append(t)
    return out


def learnability(k, n):
    # @step:5 自我出题：Absolute Zero 给出题者的奖励，解题者 n 次全错时是 0，否则是 1 减去答对的比例
    # 💡 全对时 1 − n/n 也是 0：太简单和太难的题都拿不到奖励
    return 0.0 if k == 0 else 1 - k / n  # @hl:learn
# @endregion


def build(seeds, difficulty, n=10, lo=3, hi=7, held_out=()):
    # 一条小流水线：生成、过滤、去重，返回留下的题和每道题答对的次数
    tasks = [make_task(s, difficulty) for s in seeds]
    counts = {t["seed"]: pass_count(t, n) for t in tasks}
    kept = [t for t in tasks if keep(t, counts[t["seed"]], lo, hi)]
    return dedup(kept, held_out), counts
```

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-gym/test_env_scaling.py`
Expected：`9 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-gym/test_env_scaling.py`（在仓库根目录跑，CI 版本的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`9 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/rl-gym/test_env_scaling.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/rl-gym/env_scaling.py .superpowers/sdd/10b-logs/env_scaling.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. `    return ok and lo <= k <= hi  # @hl:keep` 改成 `    return ok and lo < k <= hi  # @hl:keep`（对 3 次的题被扔掉）：`2 failed`
2. `    return ok and lo <= k <= hi  # @hl:keep` 改成 `    return ok and lo <= k < hi  # @hl:keep`（对 7 次的题被扔掉）：`3 failed`
3. `    return ok and lo <= k <= hi  # @hl:keep` 改成 `    return ok and k <= hi  # @hl:keep`（解题者从来答不对的题也留下）：`3 failed`
4. `    ok = verify(task, str(reference(task)[-1])) == 1` 改成 `    ok = True`（答案写错的题也留下）：`1 failed`
5. `    return int(bool(nums) and int(nums[-1]) == task["answer"])  # @hl:verify` 改成 `    return int(bool(nums) and int(nums[0]) == task["answer"])  # @hl:verify`（取第一个整数）：`1 failed`
6. `    nums = re.findall(r"-?\d+", response)` 改成 `    nums = re.findall(r"\d+", response)`（负号丢了）：`4 failed`
7. `            seen.add(prompt(t))` 改成 `            pass`（去重时不记下见过的题面）：`2 failed`
8. `    seen, out = {prompt(t) for t in held_out}, []` 改成 `    seen, out = set(), []`（不和评测集比）：`2 failed`
9. `    return 0.0 if k == 0 else 1 - k / n  # @hl:learn` 改成 `    return 1 - k / n  # @hl:learn`（全错的题拿到奖励 1）：`2 failed`
10. `        self.x = seed * 40503 % M` 改成 `        self.x = seed % M`（种子不打散）：`7 failed`
11. `        if rng.below(100) < SLIP:` 改成 `        if rng.below(100) <= SLIP:`（算错的概率是 16%）：`3 failed`
12. `    rng = Lcg(10000 + task["seed"])` 改成 `    rng = Lcg(task["seed"])`（解题者和生成器用同一条伪随机数流）：`3 failed`
13. `    if not isinstance(difficulty, int) or difficulty < 1:` 改成 `    if not isinstance(difficulty, int) or difficulty < 0:`（难度 0 也生成一道没有运算的题）：`1 failed`
14. `    return {"seed": seed, "x": x, "ops": ops, "answer": v}` 改成 `    return {"seed": seed, "x": x, "ops": ops, "answer": v + 1}`（生成器把答案写错了）：`7 failed`
15. `            v += 1` 改成 `            v += 1 if op == "+" else -1`（错的方向跟着运算变，两次错误可能抵消）：`2 failed`

第 1 到 4 条是过滤的边界和可解性：对 3 次、对 7 次的题被扔掉，从来答不对的、答案写错的题被留下。第 5、6 条是 verifier 取错了数，第 7、8 条是去重，第 9 条是出题者的奖励，第 10 到 15 条是生成器和玩具解题者。第 1 到 6、9 条和 Task 5 的第 9、10、12、11、5、6、13 条是同一类错误，两边的测试都抓得住。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/env-scaling.spec.ts`：

```ts
import { expect, test, type Locator } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/env-scaling/';
const CODE = 'figure.ac';
const LINES = {
  src: 'ops.append((op, 2 + rng.below(2) if op == "*" else 1 + rng.below(9)))',
  verify: 'return int(bool(nums) and int(nums[-1]) == task["answer"])',
  keep: 'return ok and lo <= k <= hi',
  learn: 'return 0.0 if k == 0 else 1 - k / n',
} as const;
const panel = (page: import('@playwright/test').Page, kind: string) => page.locator(`.esp[data-esp="${kind}"]`);

test('four panels: where the task comes from, how it is judged and which tasks stay, and a table of five sources', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  await expect(page.locator('.cmp__panel')).toHaveCount(4);
  await expect(page.locator('.cmp__name')).toHaveText(['真实仓库', '合成 bug', '程序生成', '自我出题']);
  await expect(page.locator('.cmp__arrow:visible')).toHaveCount(0);
  await expect(page.locator('.esp')).toHaveCount(4);
  await expect(page.locator('.esp__line .esp__k')).toHaveText(['任务', '判分', '任务', '判分', '任务', '判分', '任务', '判分']);

  const repo = panel(page, 'repo');
  await expect(repo.locator('.esp__item')).toHaveText([/修复前失败、修复后通过\s*留下/, /由失败变通过\s*扔掉/, /跑不起来\s*扔掉/]);
  await expect(panel(page, 'bug').locator('.esp__tag')).toHaveText(['留下', '扔掉']);

  const gen = panel(page, 'gen');
  await expect(gen.locator('.esp__rule')).toHaveText('解题者答 10 次，对 3 到 7 次的留下');
  await expect(gen.locator('.esp__what')).toHaveText(['6 +6 = ?', '6 +6 −1 ×2 ×2 = ?', '6 +6 −1 ×2 ×2 ×2 −2 ×2 +4 = ?']);
  await expect(gen.locator('.esp__tag')).toHaveText(['对 8 次，太简单', '对 7 次，留下', '对 2 次，太难']);
  await expect(gen.locator('.esp__item--keep .esp__what')).toHaveText(['6 +6 −1 ×2 ×2 = ?']);

  const self = panel(page, 'self');
  await expect(self.locator('.esp__rule')).toHaveText('解题者答 8 次，奖励给出题者');
  await expect(self.locator('.esp__what')).toHaveText(['8 次全对', '对 3 次', '全错']);
  await expect(self.locator('.esp__tag')).toHaveText(['奖励 0', '奖励 0.625', '奖励 0']);
  await expect(self.locator('.esp__item--keep .esp__what')).toHaveText(['对 3 次']);

  await expect(page.locator('.cmp__table thead th')).toHaveText(['类别', '来源', 'verifier', '规模', '真实度', '成本', '风险']);
  await expect(page.locator('.cmp__table tbody th')).toHaveText(['真实仓库', '合成 bug', '程序生成', '合成世界', '自我出题']);
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its rows of the panels and its column of the table', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [key, n] of [
    // 「来源」的表头和 5 格 + 四个面板的「任务」行 + 代码一行
    ['src', 11],
    // 「verifier」的表头和 5 格 + 四个面板的「判分」行 + 代码一行
    ['verify', 11],
    // 前三个面板留下和扔掉的行（3 + 2 + 3）+ 代码一行，维度表里没有这一列
    ['keep', 9],
    // 自我出题面板的三行奖励 + 代码一行
    ['learn', 4],
  ] as const) {
    await page.goto(URL);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('pointing at a row of a panel or a cell of the table lights the same key and its line of code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key, n] of [
    ['.esp[data-esp="bug"] .esp__line[data-hl="src"]', 'src', 11],
    ['.cmp__table td[data-hl="verify"]', 'verify', 11],
    ['.esp[data-esp="gen"] .esp__item--keep', 'keep', 9],
    ['.esp[data-esp="self"] .esp__item--drop', 'learn', 4],
  ] as const) {
    await page.goto(URL);
    const t = page.locator(target).first();
    await t.scrollIntoViewIfNeeded();
    await point(t, mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the rules light nothing, and the code is the generator, the verifier, the filters, dedup and the reward', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.esp__rule[data-hl]')).toHaveCount(0);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/env_scaling.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def make_task(seed, difficulty):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['baseline、优势与方差缩减', 'Verifier：规则匹配、代码沙箱与模型判定', '代码环境里的 reward hacking：改测试、写死输出与防御']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('kept rows take the accent frame and dropped rows the muted dashed one, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'color' | 'backgroundColor' | 'borderTopColor' | 'borderTopStyle') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const kept = page.locator('.esp__item--keep').first();
  expect(await style(kept, 'borderTopColor')).toBe(await tokenColor(page, '--accent'));
  expect(await style(kept, 'borderTopStyle')).toBe('solid');
  expect(await style(kept.locator('.esp__tag'), 'color')).toBe(await tokenColor(page, '--accent'));
  expect(await style(kept.locator('.esp__tag'), 'backgroundColor')).toBe(await tokenColor(page, '--accent-soft'));
  const dropped = page.locator('.esp__item--drop').first();
  expect(await style(dropped, 'borderTopColor')).toBe(await tokenColor(page, '--viz-muted'));
  expect(await style(dropped, 'borderTopStyle')).toBe('dashed');
  expect(await style(dropped.locator('.esp__tag'), 'color')).toBe(await tokenColor(page, '--text-2'));
});

test('the panels fit, no text sticks out of its row, and each panel note stays on one line', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
  const over = await page.locator('.esp__item, .esp__line').evaluateAll((rows) =>
    rows.flatMap((r) => [...r.children].filter((c) => c.getBoundingClientRect().right > r.getBoundingClientRect().right + 0.5).map((c) => c.textContent)),
  );
  expect(over).toEqual([]);
  // 说明的行数按 Range 的矩形数不同的 top，不用元素高度（含 padding）
  const lines = await page.locator('.cmp__note').evaluateAll((ns) =>
    ns.map((n) => {
      const r = document.createRange();
      r.selectNodeContents(n);
      return new Set([...r.getClientRects()].map((x) => Math.round(x.top))).size;
    }),
  );
  expect(lines).toEqual([1, 1, 1, 1]);
});

test('three pages point here, three list it as related, and env-scaling is the seventh page of rl-gym', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['code-env-hacking', 'tool-use-rl', 'verifiers']);
  const title = '「环境规模化：真实仓库、合成环境与自动出题」那一页';
  for (const p of ['rl-gym/verifiers/', 'rl-gym/tool-use-rl/', 'rl-gym/rl-env-interface/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(title);
  }
  for (const p of ['rl-gym/verifiers/', 'rl-gym/code-env-hacking/', 'rl-gym/tool-use-rl/']) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="rl-gym/env-scaling/"]'), p).toHaveCount(1);
  }
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 7)).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping', 'code-env-hacking', 'tool-use-rl', 'multi-turn-credit', 'env-scaling']);
  await expect(page.locator('article[data-topic="env-scaling"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 5 的结构数：维度表一列是表头和 5 格共 6 个，`src`、`verify` 在四个面板里各一行，代码一行，都是 6 + 4 + 1 = 11；`keep` 是前三个面板留下和扔掉的行 3 + 2 + 3 加代码一行，共 9（维度表没有这一列）；`learn` 是自我出题面板的三行奖励加代码一行，共 4。「放得下」那条测试还查四个面板的说明在 1280 和 390 下都是一行：规划时真实仓库的说明第一版是「真实的 issue，修复前后跑测试」，390 下折成两行、这条测试在手机上失败，改成了「真实的 issue 和修复」。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改已有页面之前跑。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/env-scaling.spec.ts`
Expected：`94 page(s) built`；`14 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-gym/env-scaling.mdx`：

```mdx
---
title: 环境规模化：真实仓库、合成环境与自动出题
module: rl-gym
order: 7
summary: agent 的 RL 要大量能执行、能判分的环境，环境本身成了瓶颈。来源大致有五类：真实仓库里的 issue 和修复它的提交，在测试全过的仓库里人为改坏代码，用程序按难度生成任务（Reasoning Gym、Endless Terminals），用代码和数据库搭出的合成世界（Agent World Model），以及让模型自己出题（Absolute Zero、R-Zero）。越真实越贵、规模越小，越合成越便宜、越容易做大，但离真实任务越远。自动造出来的任务要过几道检查：环境跑得起来，参考解能过，测试本身对，钻不了空子，不和评测集重复，难度不太高也不太低
keyPoints:
  - 'Endless Terminals（2601.16443）的摘要开头说，环境是自我提升的 agent 的瓶颈：现有的终端 benchmark 是为评测建的，不是为训练建的，RL 要的是能扩展的流水线，不只是一个数据集。它的流水线分四步：生成任务描述，构建并验证容器环境，生成判断完成的测试，按可解性过滤（图 1 说最后一步用 `o3` 的解来筛），得到 3255 个终端任务'
  - '`SWE-Gym`（2412.21139）有 2,438 个真实的 Python 任务实例，来自 11 个开源仓库，每个带可执行的环境和单元测试；它训模型用的是拒绝采样后的微调，不是 RL。`SWE-rebench`（2505.20411）用自动的流水线持续从 GitHub 挖新任务，摘要说有 21,000 多个适合 RL 的交互式任务，新任务也用来做不受污染的评测'
  - '`SWE-smith`（2504.21798）给任意 Python 仓库搭好执行环境，再自动造出让已有测试失败的任务：128 个仓库、5 万个实例。摘要说以往的数据集最多几千个实例、来自 11 个或更少的仓库，配套的执行环境要占几 TB 存储。它训出的 `SWE-agent-LM-32B`（拒绝采样的微调）在 `SWE-bench Verified` 上 pass@1 是 40.2%'
  - 'Reasoning Gym（2505.24760）有 100 多个数据生成器和 verifier，覆盖代数、算术、计算、认知、几何、图论、逻辑和各种常见的游戏，复杂度可调、数据几乎无限。Agent World Model（2602.10090）搭了 1,000 个日常场景的环境，每个由代码驱动、背后是数据库，摘要说状态转移比 LLM 模拟的环境可靠、一致；只在这些合成环境里训练，在三个 benchmark 上分布外泛化得好'
  - 'Absolute Zero（2505.03335）让同一个模型出题又解题，代码执行器既验证题目也判答案；出题者的奖励在解题者全错时是 0，否则是 1 减去答对的比例，全对时也就是 0。R-Zero（2508.05004）把出题者和解题者分成两个模型，奖励出题者出解题者正好拿不准的题，训练集只留 10 个回答里和多数答案一致的有 3 到 7 个的题'
stats:
  - { value: "50k / 128", label: "2504.21798 的摘要：从 128 个 GitHub 仓库合成的任务实例数和仓库数" }
  - { value: "10.7% → 53.3%", label: "Endless Terminals 的摘要：Qwen2.5-7B 在作者自己的开发集上训练前后的通过率；迁移到 TerminalBench 2.0 上是 2.2% → 3.4%" }
  - { value: "1,000", label: "Agent World Model 的摘要：代码驱动、背后是数据库的合成环境数" }
questions:
  - id: envscale-sources
    type: 概念
    q: agent 的 RL 训练环境从哪里来？每一类举一个例子。
    a: |
      - **真实仓库和 issue。** `SWE-Gym`（2412.21139）有 2,438 个真实的 Python 任务实例，每个包括代码库、可执行的运行环境、单元测试和用自然语言写的任务（摘要）；它们来自 11 个流行的开源仓库，和 `SWE-bench` 用的仓库不重叠（§1）。`SWE-rebench`（2505.20411）用自动的流水线持续从 GitHub 挖新任务，摘要说有 21,000 多个交互式的 Python 软件工程任务，适合大规模地 RL。`R2E-Gym`（2504.07164）直接从 commit 出发，生成测试、再从代码改动反推出问题描述，减少对人写的 issue 和单元测试的依赖；v1 正文说有 8.1K 多个任务（arXiv 摘要页写的是 8.7K）。
      - **在真实仓库里造 bug。** `SWE-smith`（2504.21798）给任意 Python 仓库搭好执行环境，再自动造出几百到几千个让已有测试失败的任务实例，一共 128 个仓库、5 万个实例（摘要）。
      - **程序生成。** Reasoning Gym（2505.24760）有 100 多个生成器和 verifier，难度可调。Endless Terminals（2601.16443）的四步流水线全自动地生成终端任务，得到 3255 个，涉及文件操作、日志、数据处理、脚本和数据库（摘要）。
      - **代码驱动的合成世界。** Agent World Model（2602.10090）有 1,000 个环境，每个是一个后端服务：平均约 2,000 行代码、35 个工具（附录），状态存在数据库里；一共 1 万个任务，每个配一段验证代码（§2）。
      - **自我出题。** Absolute Zero（2505.03335）和 R-Zero（2508.05004）从没有题开始，让模型出题给自己做；`SPIRAL`（2506.24119）让模型在零和的多轮游戏（井字棋、Kuhn 扑克、简单的谈判）里和不断变强的自己对弈，对手越来越强，课程是自动的（摘要）。
      - **LLM 模拟的环境。** ZeroSearch 用一个微调过的 LLM 模拟搜索引擎，见「工具调用 RL：Search-R1、ReTool 与检索结果的掩码」那一页。对话类任务里用户也由 LLM 扮演，见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页。这一类便宜，但状态不一定可靠，策略可能学到的是模拟器的偏差。

      前三类的 verifier 都是跑测试，测试本身的问题见「Verifier：规则匹配、代码沙箱与模型判定」那一页。
  - id: envscale-compare
    type: 对比
    q: 对照本页「图示」一节，真实仓库、合成 bug、程序生成、代码驱动的合成世界和自我出题，在来源、verifier、规模、真实度、成本和风险上有什么不同？
    a: |
      - **来源和 verifier。** 真实仓库用真实的 issue 和修复它的提交，测试一般是提交里带的，要在修复前失败、修复后通过。合成 bug 从测试全过的仓库出发，把代码改坏，仓库原有的测试就是 verifier。程序生成由生成器出题，答案由程序算出（Reasoning Gym），或者流水线自己生成判断完成的测试（Endless Terminals）。Agent World Model 的每个任务配一段验证代码（§2）。自我出题的 verifier 各不相同：Absolute Zero 用代码执行器算出标准答案，R-Zero 用多数投票的答案当伪标签，`SPIRAL` 看游戏的胜负。
      - **规模。** `SWE-Gym` 2,438 个，`SWE-rebench` 21,000 多个，`SWE-smith` 5 万个（128 个仓库），Endless Terminals 3255 个，Agent World Model 1,000 个环境，Reasoning Gym 的生成器能出几乎无限的题，自我出题的题随训练一直在出（数字都来自各自的摘要）。
      - **真实度。** 真实仓库最高。合成 bug 的代码是真的，bug 是造的，造出来的 bug 和真实 issue 的分布不一定一样。程序生成和自我出题离真实任务最远：Endless Terminals 在作者自己生成的开发集上 `Qwen2.5-7B` 从 10.7% 到 53.3%，迁移到人工整理的 `TerminalBench 2.0` 上只从 2.2% 到 3.4%（摘要）。Agent World Model 介于中间：环境是合成的，但状态转移由代码决定，摘要说只在这些环境里训练，在三个分布外的 benchmark 上泛化得好（§5 的三个是 `τ2-bench`、`BFCLv3`、`MCP-Universe`）。
      - **成本。** 真实仓库每个实例要一套装好依赖、停在对应 commit 的环境；`SWE-smith` 的摘要说以往数据集的执行环境要占几 TB 存储，它给每个仓库搭一套环境、在里面造几百到几千个实例，成本摊开了。程序生成最便宜：Reasoning Gym 的题和判分都是几行程序，Endless Terminals 每个任务要一个容器。合成世界运行时只跑代码，不用每一步调一次 LLM。自我出题要给出的每道题采样估难度：Absolute Zero 用 8 个样本估一道题的正确率（表 3）。
      - **风险。** 真实仓库的测试可能拒绝正确的修复，还可能和评测集重叠（`SWE-rebench` 的摘要说，有些模型的成绩可能因为污染而偏高）。合成 bug 可能太容易定位，或者不像真实的问题。程序生成的分布窄，题目和真实任务差得远。合成世界和真实服务有差距。自我出题可能出得太难或太简单，伪标签可能错，出题者可能反复出同一类题。
      - **训练方式。** 环境和训练方法是两回事：`SWE-Gym`、`SWE-smith`、`R2E-Gym` 训模型用的都是拒绝采样或 SFT，不是 RL；Endless Terminals 用 PPO，Agent World Model 用 GRPO，Absolute Zero、R-Zero 和 `SPIRAL` 都是 RL。
  - id: envscale-checks
    type: 开放
    q: 自动生成的环境和任务要过哪几道检查？
    a: |
      - **环境跑得起来。** 依赖装不上、容器起不来的环境一般直接扔掉。Endless Terminals 的第二步构建容器以后反复验证（图 1），第四步才按可解性过滤。
      - **可解，参考解能过。** Endless Terminals 用 `o3` 的解来筛（图 1）；本页「手撕」一节的 `keep` 要求参考解过 verifier，生成器把答案写错时这道题就留不下。
      - **测试本身是对的。** 真实仓库的任务要有测试在修复前失败、修复后通过；合成 bug 要有测试因为改坏而失败，测试全过说明这个 bug 测不出来。测试也可能拒绝正确的修复，见「Verifier：规则匹配、代码沙箱与模型判定」那一页讲沙箱和测试的那道题的追问。
      - **钻不了空子。** 测试文件、测试读的辅助代码不能被策略改，打分要在策略改不到的地方跑，见「代码环境里的 reward hacking：改测试、写死输出与防御」那一页。Absolute Zero 对出的每段程序查三件事：能跑完并返回结果，不用 `os.sys`、`sys`、`shutil` 这类敏感的包，同一个输入跑两次结果一样（§3.3.3）。
      - **去重，不和评测集重叠。** 题面一样的只留一道，和评测集里的题一样的也去掉（本页的 `dedup`）。`SWE-rebench` 用持续挖到的新任务做评测，因为旧任务可能已经在训练数据里。
      - **难度合适。** 一组回答全对或全错时，减去组内平均以后优势全是 0（见「baseline、优势与方差缩减」那一页），这道题没有来自奖励的梯度。R-Zero 只留 10 个回答里和多数答案一致的有 3 到 7 个的题（§3）。难度是相对于当前策略的，策略变强以后原来留下的题会变成全对，按通过率筛题和课程在本模块后面讲难度筛选与课程的那一页。

      **追问：终端环境能不能全自动地大批量造？** 2026 年的 2607.10891（22 位作者，只看了摘要）说，`SETA` 用两条流水线（`SETA-Synth` 和 `SETA-Evol`）造环境，得到 4,500 多个环境的开源可验证终端 RL 数据集；`Qwen3-8B` 用 GRPO 在上面训练，在 `Terminal-Bench 2.0` 上通过率 12%，摘要说这是 8B 规模 RL 训练的模型里报告的最好结果。2026 年的 2610.14163（11 位作者，只看了摘要）说，`AutoEnvScaling` 把设计环境本身当作一个终端任务：出题的 agent 根据被训练的解题者的 rollout 造新环境，解题者新的 rollout 再指导下一轮。摘要说有效环境的比例最多是只靠提示生成的 25 倍，每个有效环境的成本最多低 75%；用 `GPT-5.6-sol` 造的环境训练 `Qwen3.5-35B-A3B`，`Terminal-Bench 2.1` 比匹配的 `Tmax` 基线高 4.3 个点。两篇用的 `Terminal-Bench` 不是一个版本。
  - id: envscale-selfplay
    type: 开放
    q: 让模型自己出题时，怎样避免题太难或太简单？怎样避免出题者和解题者串通？
    a: |
      - **按解题者的成绩给出题者奖励。** Absolute Zero 让解题者对一道题答 $n$ 次（表 3 里 $n = 8$），平均正确率是 $\bar r$；出题者的奖励在 $\bar r = 0$ 时是 0，否则是 $1 - \bar r$（§3.1 式 4）。§3.1 的说法是，太简单（$\bar r = 1$）和解不出（$\bar r = 0$）的题几乎不给学习信号，两种情况奖励都是 0。R-Zero 的奖励是 $1 - 2\,|\hat p - 1/2|$，$\hat p$ 是解题者的 $m$ 个回答里和多数答案一致的比例，$\hat p = 1/2$ 时最大（§2.2）；训练解题者时只留 10 个回答里一致的有 3 到 7 个的题（§3）。
      - **标准答案不靠模型自己说。** Absolute Zero 的题是一段程序和输入，代码执行器跑一次就有答案，出题者写不出错的标准答案；程序还要过完整性、安全和确定性三项检查（§3.3.3）。R-Zero 没有执行器，多数投票的答案当伪标签，解题者多数都错时伪标签就是错的，这是它的风险。`SPIRAL` 的胜负由游戏规则判，没有标签的问题。
      - **防串通。** 出题者的奖励只看解题者的成绩时，它可能反复出同一类、只换了数字的题。R-Zero 把同一批题按 `BLEU` 相似度聚类，重复的扣分，奖励是 $\max(0, r_{\text{unc}} - r_{\text{rep}})$（§2.2，$r_{\text{unc}}$ 是上面的奖励、$r_{\text{rep}}$ 是重复的惩罚）；它的出题者和解题者是两个分开优化的模型（摘要）。零和游戏里一方赢就是另一方输，两边没法一起刷分；`SPIRAL` 按游戏和角色各估一个 baseline（它叫 `RAE`），§3 说不用它时 200 步以后模型不再推理。
      - **看外面的成绩。** 出题者和解题者在自己的题上一起变好，不说明真的变强了。要在没参与训练的评测集上看：R-Zero 的摘要说，`Qwen3-4B-Base` 在数学推理的 benchmark 上高 6.49，在一般领域推理的 benchmark 上高 7.54。

      **追问：怎样让自我出的题不越出越窄？** 2026 年的 2607.22529（13 位作者，只看了摘要）说，`Skill-SP` 由出题者、解题者和一个动态的技能控制器共同进化：出题者按采样到的技能出有挑战的题，解题者探索解法，技能控制器收集执行的反馈来更新和扩充技能库；摘要没有给数字。
  - id: envscale-budget
    type: 开放
    q: 算力有限时，agent 的 RL 应该多加环境、多加任务，还是给每个任务多采轨迹？
    a: |
      - **三个轴。** 环境是不同的世界（不同的仓库、工具、网站、规则），任务是同一个环境里的不同目标，轨迹是同一个任务采的多条 rollout。
      - **多采轨迹最便宜。** 同一道题多采几条，组内的 baseline 更准（见「baseline、优势与方差缩减」那一页），难题也更可能采到一条对的（见「RL 能否扩展推理能力：pass@k 之争」那一页）。但同一道题的轨迹彼此相关，多采的收益会递减。
      - **多加任务。** 同一个环境里换目标，便宜，能覆盖更多情况，但状态的分布和工具都没变。
      - **多加环境最贵，换的是状态的分布。** 每个新环境都要构建、存储、启动，可能还要新的 verifier。Endless Terminals 在同一条流水线生成的开发集上提升很大，迁移到人工整理的 `TerminalBench 2.0` 上提升很小（`Qwen2.5-7B` 训练后在开发集上是 53.3%，在 `TerminalBench 2.0` 上是 3.4%，摘要）：训练环境和评测环境的分布差得远时，同分布上的提升不一定迁移过去。Agent World Model 的摘要说，只在 1,000 个合成环境里训练就有很好的分布外泛化。
      - **怎么定。** 一个思路是先保证每道题都有信号（难度合适、verifier 可靠），再看评测和训练环境的差距：差距大就加环境，差距小就加任务和轨迹。

      **追问：有没有定量的结论？** 2026 年的 2610.23946（7 位作者，只看了摘要）把 agentic RL 的数据拆成任务、环境、轨迹三个数量轴，外加一个奖励稠密度的控制变量，在数学加代码、软件工程、网页、界面与工具四类领域里拟合 scaling 关系。摘要说，在所测的所有模型规模、模型家族、领域和 RL 算法（PPO 和 GRPO）上，scaling 指数的排序都是环境 > 任务 > 轨迹；环境的优势主要来自「世界」的多样性，环境结构的多样性只和任务的多样性相当；按它推出的预算分配，在所测的设置里算力效率最多是主流的「多加轨迹」做法的 1.7 倍。
related: [verifiers, code-env-hacking, tool-use-rl]
papers:
  - { title: "Training Software Engineering Agents and Verifiers with SWE-Gym", arxiv: "2412.21139", year: 2024 }
  - { title: "R2E-Gym: Procedural Environments and Hybrid Verifiers for Scaling Open-Weights SWE Agents", arxiv: "2504.07164", year: 2025 }
  - { title: "SWE-smith: Scaling Data for Software Engineering Agents", arxiv: "2504.21798", year: 2025 }
  - { title: "Absolute Zero: Reinforced Self-play Reasoning with Zero Data", arxiv: "2505.03335", year: 2025 }
  - { title: "SWE-rebench: An Automated Pipeline for Task Collection and Decontaminated Evaluation of Software Engineering Agents", arxiv: "2505.20411", year: 2025 }
  - { title: "Reasoning Gym: Reasoning Environments for Reinforcement Learning with Verifiable Rewards", arxiv: "2505.24760", year: 2025 }
  - { title: "SPIRAL: Self-Play on Zero-Sum Games Incentivizes Reasoning via Multi-Agent Multi-Turn Reinforcement Learning", arxiv: "2506.24119", year: 2025 }
  - { title: "R-Zero: Self-Evolving Reasoning LLM from Zero Data", arxiv: "2508.05004", year: 2025 }
  - { title: "Endless Terminals: Scaling RL Environments for Terminal Agents", arxiv: "2601.16443", year: 2026 }
  - { title: "Agent World Model: Infinity Synthetic Environments for Agentic Reinforcement Learning", arxiv: "2602.10090", year: 2026 }
  - { title: "SETA: Scaling Environments for Terminal Agents", arxiv: "2607.10891", year: 2026 }
  - { title: "Skill Self-Play: Pushing the Frontier of LLM Capability with Co-Evolving Skills", arxiv: "2607.22529", year: 2026 }
  - { title: "AutoEnvScaling: Automating the Data Flywheel with Terminal Agents", arxiv: "2610.14163", year: 2026 }
  - { title: "How Data Scales in Agentic Reinforcement Learning: Laws and Synthesis Strategies", arxiv: "2610.23946", year: 2026 }
reviewed: false
updated: 2026-12-18
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import EnvScalePanel from '@/components/viz/EnvScalePanel';

## 直觉

单轮的 RL 里，一道题是一条 prompt 加一个能自动判对错的答案（见「RLVR：可验证奖励的 RL」那一页）。agent 的 RL 要的是环境，能 `reset`、能执行动作、最后能判分（接口见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页）。环境比题贵得多：一个软件工程任务要一个装好依赖、停在某个 commit 的仓库，一个终端任务要一个容器。Endless Terminals（2601.16443）的摘要开头就说，环境是自我提升的 agent 的瓶颈。

<mark>环境的来源从真实到合成排成一列：真实仓库、在真实仓库里造 bug、程序生成、代码写成的合成世界、模型自己出题。越真实越贵、规模越小，越合成越便宜、越容易做大，但离真实任务越远。不管哪一类，造出来的任务都要过几道检查：环境跑得起来，参考解能过，测试本身对，钻不了空子，不和评测集重复，难度不太高也不太低。</mark>

为什么要卡住难度？GRPO 一类的做法用组内平均当 baseline，一组回答全对或全错时优势全是 0（见「baseline、优势与方差缩减」那一页），这道题没有来自奖励的梯度；太难的题常常一条对的都采不到（见「RL 能否扩展推理能力：pass@k 之争」那一页）。

## 图示

<Compare
  label="四类环境来源各一个面板：任务从哪来、怎样判分、哪些题留下"
  legend={[{ tone: 'accent', label: '留下的题（自我出题里是奖励大于 0 的）' }]}
  legendNote="虚线框是扔掉的题"
  corner="类别"
  columns={[
    { label: '来源', hl: 'src' },
    { label: 'verifier', hl: 'verify' },
    { label: '规模' },
    { label: '真实度' },
    { label: '成本' },
    { label: '风险' },
  ]}
  rows={[
    { name: '真实仓库', cells: ['issue 和修复', '提交带的测试', '2,438 到 2 万多', '高', '每题一套环境', '测试错、污染'] },
    { name: '合成 bug', cells: ['把仓库改坏', '原有的测试', '5 万个', '较高', '每个仓库一套', 'bug 不像真的'] },
    { name: '程序生成', cells: ['生成器', '判分程序', '几乎无限', '低', '很低', '离真实任务远'] },
    { name: '合成世界', cells: ['代码加数据库', '验证代码', '1,000 个环境', '中', '只跑代码', '和真服务不同'] },
    { name: '自我出题', cells: ['模型自己出', '执行器或投票', '随训练增长', '低', '要多采样', '难度、伪标签'] },
  ]}
>
  <ComparePanel name="真实仓库" note="真实的 issue 和修复">
    <EnvScalePanel kind="repo" />
  </ComparePanel>
  <ComparePanel name="合成 bug" note="把能跑的仓库改坏">
    <EnvScalePanel kind="bug" />
  </ComparePanel>
  <ComparePanel name="程序生成" note="生成器按难度出题">
    <EnvScalePanel kind="gen" />
  </ComparePanel>
  <ComparePanel name="自我出题" note="模型出题，执行器判分">
    <EnvScalePanel kind="self" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到一个面板的「任务」或「判分」一行、或者下面留下和扔掉的那几行上（手机上点一下），四个面板里同一类的行、维度表里对应的一列和「手撕」里对应的一行一起高亮；自我出题面板的奖励那几行对应 `learnability` 的一行。

示意：真实仓库和合成 bug 两个面板是本页写的例子。程序生成的面板是 `env_scaling.py` 的 `make_task` 用种子 16 在难度 1、4、8 上生成的题，玩具解题者（每一步有 15% 的概率多算 1）各答 10 次，只留下答对 3 到 7 次的；这个区间借自 R-Zero，它数的是和多数答案一致的回答，本页数的是答对的。自我出题的面板是解题者答 8 次、答对 8、3、0 次时出题者拿到的奖励，按 Absolute Zero 的规则算。维度表多一行代码驱动的合成世界（Agent World Model），没有画面板；规模是各自摘要里的数，真实度和成本是定性的比较，设定见本页「面试追问」一节里对比这几类环境的那道题。

  </Fragment>
</Compare>

## 推导

本节的数是按本页的玩具任务推的。

**玩具任务答对的概率。** 程序生成面板里的题是从一个整数开始依次做 $d$ 步加、减或乘（乘数是 2 或 3），难度就是步数 $d$。玩具解题者每一步有 15% 的概率多算 1。三种运算都是增函数，哪一步多算了 1，最后的结果都比答案大，错误不会抵消，所以只有每一步都没算错才答对：

$$
p_d = 0.85^d
$$

$d = 1, 4, 8$ 时 $p_d$ 是 0.85、0.522、0.272，答 10 次平均对 8.5、5.2、2.7 次；面板里的 8、7、2 次是各自的一次抽样。

**全对或全错的组。** 训练时一道题采一组 $G$ 条回答，每条答对的概率是 $p$、彼此独立，整组全对或全错的概率是

$$
P_0 = p^G + (1 - p)^G
$$

$G = 8$ 时，$d = 1, 4, 8$ 的 $P_0$ 是 0.272、0.008、0.079：难度 1 的题四分之一以上的组没有信号。组内 reward 的样本方差的期望是 $p(1 - p)(G - 1)/G$，$p = 1/2$ 时最大；R-Zero 也奖励解题者最拿不准、正确率接近一半的题（§2.2）。

**区间的两端。** 筛题时解题者答 $n = 10$ 次，答对 $k$ 次，$3 \le k \le 7$ 的留下。一道题留下的概率是

$$
P_{\text{keep}} = \sum_{k=3}^{7} \binom{10}{k} p^k (1 - p)^{10 - k}
$$

$d = 1, 4, 8$ 时是 0.18、0.887、0.54。区间两端都算进去：对 3 次和对 7 次的题都留下，对 2 次和对 8 次的扔掉；只要把一个 $\le$ 写成 $<$，正好落在那个端点上的题就全被扔掉。

<Callout type="warn">
难度是相对于当前策略的：策略变强以后，原来留下的题会变成全对，筛题要跟着训练反复做。去重要和评测集比，不只在训练集内部比；参考解能过只说明题是对的，不说明测试挡得住钻空子的写法。
</Callout>

## 手撕

纯 Python：`make_task` 是生成器，种子决定起点和每一步的运算，难度 $d$ 就是步数，答案由生成器自己算；`verify` 取回答里的最后一个整数和答案比；`keep` 要求参考解能过 `verify`，并且解题者答对的次数 $k$ 在 $[3, 7]$ 里，两端都算；`dedup` 按题面去重，也去掉和评测集一样的题；`learnability` 是 Absolute Zero 给出题者的奖励。伪随机数 `Lcg`、题面 `prompt`、参考解 `reference`、玩具解题者 `toy_solve` 和 `pass_count`、把这几步串起来的 `build` 也在 `env_scaling.py` 里，本页「手撕」一节没有列出。

<AnnotatedCode src="rl-gym/env_scaling.py" region="main" />
```

数字的出处都写在句子里，读的版本：`SWE-Gym` 2412.21139v2，`R2E-Gym` 2504.07164v1（正文和 PDF 的摘要写 8.1K，arXiv 摘要页写 8.7K，答案里两个都说了），`SWE-smith` 2504.21798v2，Absolute Zero 2505.03335v3，`SWE-rebench` 2505.20411v2，Reasoning Gym 2505.24760v2，`SPIRAL` 2506.24119v3，R-Zero 2508.05004v4，Endless Terminals 2601.16443v3，Agent World Model 2602.10090v3。`SWE-Gym`、`SWE-smith`、`R2E-Gym` 训模型用的是拒绝采样的微调或 SFT，页面写的是「训出的」，不写「RL 训出的」。图里的数是 `src/lib/env-scaling.ts` 算的，图注写了「示意」；规模一栏只用 2026 年 6 月以前的摘要里的数（`SETA` 的 4,500 不进表）。2026 年 6 月以后的四篇（`SETA` 2607.10891、`Skill-SP` 2607.22529、`AutoEnvScaling` 2610.14163、2610.23946）只出现在「追问」的答案里，写作「2026 年的 …（N 位作者，只看了摘要）」。「推导」一节的数是按本页的玩具任务推的，正文说了。

- [ ] **Step 9: 四个已有页面、已有的 E2E 和 README**

`src/content/topics/rl-gym/verifiers.mdx`，`verifier-sandbox` 的追问答案末尾加一句（10a 页面，执行前要复核）：

原文：

```markdown
只去掉从来解不出的任务没有这个收益。
```

改成：

```markdown
只去掉从来解不出的任务没有这个收益。训练环境怎样批量造、造出来的任务要过哪几道检查，见「环境规模化：真实仓库、合成环境与自动出题」那一页。
```

`src/content/topics/rl-gym/verifiers.mdx`，`related` 加上新页：

原文：

```yaml
related: [reward-shaping, code-env-hacking]
```

改成：

```yaml
related: [reward-shaping, code-env-hacking, env-scaling]
```

`tests/e2e/verifiers.spec.ts`，最后一个测试里 verifiers 的 `related` 多了新页：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(2);
```

改成：

```ts
  await expect(page.locator('#related a')).toHaveCount(3);
  await expect(page.locator('#related a[href$="rl-gym/env-scaling/"]')).toHaveCount(1);
```

`src/content/topics/rl-gym/code-env-hacking.mdx`，`related` 加上新页（10a 页面，执行前要复核）：

原文：

```yaml
related: [rl-env-interface, verifiers, reward-hacking, cot-faithfulness]
```

改成：

```yaml
related: [rl-env-interface, verifiers, reward-hacking, cot-faithfulness, env-scaling]
```

`tests/e2e/code-env-hacking.spec.ts`，最后一个测试里 code-env-hacking 的 `related` 多了新页：

原文：

```ts
  expect(related.sort()).toEqual(['cot-faithfulness', 'reward-hacking', 'rl-env-interface', 'verifiers']);
```

改成：

```ts
  expect(related.sort()).toEqual(['cot-faithfulness', 'env-scaling', 'reward-hacking', 'rl-env-interface', 'verifiers']);
```

`src/content/topics/rl-gym/tool-use-rl.mdx`，`toolrl-sim-env` 的追问答案末尾加一句：

原文：

```markdown
还提出了一个按轮算相对优势的算法；摘要没有给数字。
```

改成：

```markdown
还提出了一个按轮算相对优势的算法；摘要没有给数字。训练环境从哪来、怎样批量造和筛，见「环境规模化：真实仓库、合成环境与自动出题」那一页。
```

`src/content/topics/rl-gym/tool-use-rl.mdx`，`related` 加上新页：

原文：

```yaml
related: [rl-env-interface, multi-turn-credit]
```

改成：

```yaml
related: [rl-env-interface, multi-turn-credit, env-scaling]
```

`src/content/topics/rl-gym/rl-env-interface.mdx`，「直觉」一节「状态转移靠不靠得住」那一条末尾加一句（10a 页面，执行前要复核）：

原文：

```markdown
状态转移比 LLM 模拟的环境可靠、一致。
```

改成：

```markdown
状态转移比 LLM 模拟的环境可靠、一致。这类环境和其他几类训练环境从哪来、怎样批量造，见「环境规模化：真实仓库、合成环境与自动出题」那一页。
```

`README.md`，联动 key 的清单，接在 multi-turn-credit 后面：

原文：

```markdown
；mlp-backprop 的计算图节点
```

改成：

```markdown
；env-scaling 的 `src`、`verify`、`keep`、`learn`（四个面板的「任务」行和维度表「来源」一列、「判分」行和「verifier」一列、前三个面板留下和扔掉的行、自我出题面板的奖励行，各对 `env_scaling.py` 里的一行）；mlp-backprop 的计算图节点
```

`README.md`，现有的解法，接在 `multi_turn_credit.py` 后面：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。
```

改成：

```markdown
、`rl-gym/env_scaling.py`（纯 Python；可调难度的任务生成器（种子决定起点和每一步的运算，难度是步数）、取回答里最后一个整数的 verifier、参考解能过并且答对的次数在 3 到 7 之间才留下的过滤（两端都算）、按题面去重并去掉评测集里的题、Absolute Zero 给出题者的奖励。测试查同一种子得到同一道题、参考解的步数随难度增加并能过 verifier、过滤的两端和答案写错的题、去重、玩具解题者答对的比例接近 0.85 的 d 次方，以及本页图里两个面板的题和数）、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。
```

四个页面都不改 `reviewed`、`updated`。verifiers、code-env-hacking、rl-env-interface 是 10a 的页面，tool-use-rl 是 Task 2 的。`verifiers.spec.ts` 最后一个测试数了 verifiers 的 `related` 个数，`code-env-hacking.spec.ts` 最后一个测试锁了整个 `related`，跟着加上新页；`tool-use-rl.spec.ts`、`rl-env-interface.spec.ts` 不查 `related` 的全部内容，不用改。rl-env-interface 只加指针、不加 `related`（frontier 建议的 `related` 里没有这一对）。

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/env-scaling.spec.ts tests/e2e/verifiers.spec.ts tests/e2e/code-env-hacking.spec.ts tests/e2e/tool-use-rl.spec.ts tests/e2e/rl-env-interface.spec.ts`
Expected：`95 page(s) built`；`72 passed`。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  116 passed (116)`、`Tests  993 passed (993)`（和 Task 5 一样）；pytest `773 passed`；`95 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`773 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1335 passed`、`11 skipped`（本页的 spec 7 × 2 个，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 132、对比 79、计算 69、开放 82、手撕 65，共 427 题。首页「RL Gym / 环境」的卡片是「7 个知识点 · 37 题」，「手撕代码」是「74 个知识点 · 70 题」（本页有解法、没有手撕题），「RL 基础」不变（「10 个知识点 · 53 题」）。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/rl-gym solutions/rl-gym`
Expected：没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-gym/env-scaling.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`env-scaling.mdx [] [] True` 和 `[]`。

每句话最多一个全角冒号（新页面和改过的四页）：

```bash
for f in src/content/topics/rl-gym/env-scaling.mdx src/content/topics/rl-gym/verifiers.mdx src/content/topics/rl-gym/code-env-hacking.mdx src/content/topics/rl-gym/tool-use-rl.mdx src/content/topics/rl-gym/rl-env-interface.mdx; do
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(sys.argv[1].split("/")[-1], t.strip()[:60]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' "$f"
done
```

Expected：没有输出。

- [ ] **Step 12: 量表格、公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs rl-gym/env-scaling/ rl-gym/verifiers/ rl-gym/code-env-hacking/ rl-gym/tool-use-rl/ rl-gym/rl-env-interface/; done`
Expected：两种配色一样。新页 `tables=[{"cw":760,"nat":660,"slack":100}] displays=3 cut=0 minDisplaySlack=506 pageOverflow=0`，390 下 `scrollingDisplays=0`；维度表的余量 100px，不低于 30px。改过的四页：verifiers `slack":104`、`displays=4 minDisplaySlack=526`；code-env-hacking `displays=3 minDisplaySlack=478`；tool-use-rl `slack":85`、`minDisplaySlack=439`；rl-env-interface `minDisplaySlack=417`；都是 `cut=0 pageOverflow=0`，390 下 `scrollingDisplays=0`。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs rl-gym/env-scaling/ rl-gym/verifiers/ rl-gym/code-env-hacking/ rl-gym/tool-use-rl/ rl-gym/rl-env-interface/`
Expected：1280 下五页都是 `scrollingPre=[] scrollingAc=[]`。390 下新页 `scrollingAc=[{"i":0,"over":236}]`，另外四页的代码没有动（265、345、265、258，改之前就是这样）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：电脑上四个面板并排、没有箭头，手机上两列两行。每个面板上面是「任务」「判分」两行；真实仓库和合成 bug 下面是留下和扔掉的说明；程序生成下面是三道题（`6 +6 = ?` 对 8 次太简单，`6 +6 −1 ×2 ×2 = ?` 对 7 次留下，难度 8 的那道对 2 次太难），只有中间那道是主色的实线框；自我出题下面是「8 次全对 · 奖励 0」「对 3 次 · 奖励 0.625」「全错 · 奖励 0」，只有中间那行是实线框。维度表五行，手机上在自己的框里横向滚动。悬停代码里 `keep` 的 return，前三个面板留下和扔掉的 8 行一起亮；悬停维度表「verifier」一列的一格，四个面板的「判分」行和 `verify` 比答案的一行一起亮。首页「RL Gym / 环境」的卡片是「7 个知识点 · 37 题」，模块页按 order 列出七页；verifiers、tool-use-rl、rl-env-interface 各自的那一句指向本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/rl-gym/env_scaling.py solutions/rl-gym/test_env_scaling.py src/content/topics/rl-gym/env-scaling.mdx tests/e2e/env-scaling.spec.ts src/content/topics/rl-gym/verifiers.mdx src/content/topics/rl-gym/code-env-hacking.mdx src/content/topics/rl-gym/tool-use-rl.mdx src/content/topics/rl-gym/rl-env-interface.mdx tests/e2e/verifiers.spec.ts tests/e2e/code-env-hacking.spec.ts README.md
git commit -m "feat: env-scaling topic, the seventh page of the rl-gym module and the last of plan 10b, with why environments are the bottleneck of agent RL (Endless Terminals), the five sources from real to synthetic, real repositories and issues (SWE-Gym, SWE-rebench, R2E-Gym), bugs synthesised in real repositories (SWE-smith), procedural generation (Reasoning Gym, Endless Terminals), code-driven synthetic worlds (Agent World Model) and self-play task proposal (Absolute Zero, R-Zero, SPIRAL), with their scale, realism, cost and risks and the note that SWE-Gym, SWE-smith and R2E-Gym train by fine-tuning, not RL; the checks a generated task has to pass (the environment builds, the reference passes, the tests are right, they cannot be gamed, no duplicates or overlap with evaluation, a useful difficulty), how self-play keeps tasks neither too easy nor too hard and keeps the proposer from gaming the solver, whether to add environments, tasks or trajectories, the toy derivation of the probability of a right answer, of all-right or all-wrong groups and of being kept by the band, and in plain Python a task generator with tunable difficulty, a verifier, the two filters with both ends of the band included, dedup against an evaluation set and Absolute Zero's learnability reward, tested against both computed panels of the figure, tests and E2E; verifiers, tool-use-rl and rl-env-interface point here, and verifiers, code-env-hacking and tool-use-rl list it as related both ways"
```

---

## 依赖已有页面的原文

下面 23 条原文在 10b 开始以前就在仓库里（`a043a05`），一共用了 29 次：
- 3 条是前几批的计划写的 README 共享位置：图组件清单（`MlpBackpropStepper` 那一条，Task 1、3、5 各用 1 次）、联动 key 清单（「；mlp-backprop 的计算图节点」）和现有的解法（「、`coding/mlp_backprop.py`（NumPy…」，这两条 Task 2、4、6 各用 1 次），共 9 次（10a 改过 README，这三条原文在 `a043a05` 上确认过）。
- 1 条是 README 讲 `pythonpath` 的那一句（Task 4，10a 写的）。
- 13 条在 10a 的四页和三个 spec 上：rl-env-interface 的三句和 `related`（Task 2、4、6），reward-shaping 的一句和 `related`（Task 4），verifiers 的一句和 `related`（Task 6），code-env-hacking 的 `related`（Task 6），`code-env-hacking.spec.ts` 的两个断言（Task 2、6），`reward-shaping.spec.ts`、`verifiers.spec.ts` 的断言各一个（Task 4、6）。其中 rl-env-interface 的第二条（「多轮的 credit assignment 在本模块后面的页面讲。」）在 `a043a05` 上是第一条那一句的后半句，Task 2 把那一句拆开以后它单独成句，还是恰好一次。
- 6 条在第 2、3 批的页面上，各用 1 次：prm-orm、bon-beam-mcts、ppo-clip-gae 各一句和 `related`（Task 4）。第 2、3 批的页面上只锚 `related` 的一行和短句，不锚整段。

**其中 15 条是 10a 写的**（10a 以前没有，`git show 06d3bf2:<文件>` 里找不到或不一样）：rl-env-interface、reward-shaping、verifiers、code-env-hacking 上的 9 条，三个 spec 上的 4 条，prm-orm 的 `related`（10a 加了 reward-shaping），README 的 `pythonpath` 那一句。10a 的页面在批次审核和事实核对里还可能再改，**执行前要复核这 15 条**。

规划时在 `a043a05` 上逐条确认过，每条都恰好出现一次（`git archive a043a05` 解出来的一份干净的树上跑下面的命令，23 行都打印 `1`）。同一条原文用了几次的（README 的三处），每次都插在原文前面，插入以后原文还是恰好一次、位置不变，后面的任务照样对得上。

分支在 10b 开始前还可能有只改措辞的提交。开始前在本分支上跑一遍，每行都应该打印 `1`：

```bash
command grep -cF '  - `MlpBackpropStepper`（' README.md
command grep -cxF '工具调用 RL 的具体做法和多轮的 credit assignment 在本模块后面的页面讲。' src/content/topics/rl-gym/rl-env-interface.mdx
command grep -cxF 'related: [mdp-bellman, code-env-hacking]' src/content/topics/rl-gym/rl-env-interface.mdx
command grep -cxF "  expect(ids).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping', 'code-env-hacking']);" tests/e2e/code-env-hacking.spec.ts
command grep -cF '；mlp-backprop 的计算图节点' README.md
command grep -cF '、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。' README.md
command grep -cF '多轮的 credit assignment 在本模块后面的页面讲。' src/content/topics/rl-gym/rl-env-interface.mdx
command grep -cF -e '- 工具调用的奖励和每一轮的稠密奖励，在本模块后面讲多轮 credit assignment 的那一页。' src/content/topics/rl-gym/reward-shaping.mdx
python3 -c 'print(open("src/content/topics/rl-gym/reward-shaping.mdx", encoding="utf-8").read().count("  - r1-style-rl\npapers:"))'
command grep -cxF "  expect(related.sort()).toEqual(['overthinking', 'prm-orm', 'r1-style-rl', 'verifiers']);" tests/e2e/reward-shaping.spec.ts
python3 -c 'print(open("src/content/topics/alignment-rl/prm-orm.mdx", encoding="utf-8").read().count("      - **用在测试时**：Best-of-N 选答案、在推理过程中剪枝，见「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页。\n"))'
command grep -cxF 'related: [reward-models, rlvr, bon-beam-mcts, reward-shaping]' src/content/topics/alignment-rl/prm-orm.mdx
command grep -cxF '3. **估值**：给新节点一个值，可以用 value 模型、PRM 的前缀分，或者从它往下续写到底看答案对不对（rollout）。' src/content/topics/reasoning/bon-beam-mcts.mdx
command grep -cxF 'related: [test-time-scaling, self-consistency, prm-orm, exploration-bandits]' src/content/topics/reasoning/bon-beam-mcts.mdx
command grep -cF '这样权重之和 $1/(1-\lambda) = \alpha l$，和回答长度成正比。' src/content/topics/alignment-rl/ppo-clip-gae.mdx
command grep -cxF 'related: [ppo-dpo-grpo, rlvr, kl-estimators, entropy-collapse, actor-critic]' src/content/topics/alignment-rl/ppo-clip-gae.mdx
command grep -cF '，rl-gym 的解法从 alignment-rl 导入 `rlvr`、从 rl-basics 导入 `mdp_bellman`，' README.md
command grep -cF '只去掉从来解不出的任务没有这个收益。' src/content/topics/rl-gym/verifiers.mdx
command grep -cxF 'related: [reward-shaping, code-env-hacking]' src/content/topics/rl-gym/verifiers.mdx
python3 -c 'print(open("tests/e2e/verifiers.spec.ts", encoding="utf-8").read().count("  await expect(page.locator(\x27#related a\x27)).toHaveCount(2);\n"))'
command grep -cxF 'related: [rl-env-interface, verifiers, reward-hacking, cot-faithfulness]' src/content/topics/rl-gym/code-env-hacking.mdx
command grep -cxF "  expect(related.sort()).toEqual(['cot-faithfulness', 'reward-hacking', 'rl-env-interface', 'verifiers']);" tests/e2e/code-env-hacking.spec.ts
command grep -cF '状态转移比 LLM 模拟的环境可靠、一致。' src/content/topics/rl-gym/rl-env-interface.mdx
```

有一条打印 `0`（或大于 `1`）时，按下面对应的一条处理：意思不变、位置不变，只把原文换成文件里现在的写法；改了什么记进「10b 决定」。

1. **README 图组件清单的 `  - \`MlpBackpropStepper\`（`**（Task 1、3、5）：三条新的组件说明都加在 `MlpBackpropStepper` 那一条前面（清单里最后一个图组件，10a 加的 `CodeHackStepper` 那一条后面），按 Task 1、3、5 的顺序。对不上时，加在清单最后一条图组件的前面。
2. **rl-env-interface 的「工具调用 RL 的具体做法和多轮的 credit assignment 在本模块后面的页面讲。」**（Task 2，10a 页面）：「直觉」一节的最后一句（「图示」之前），拆成两句，前一句指向 tool-use-rl 的标题，后一句原样留着给 Task 4。这一句被改写时，找「直觉」一节里用纯文字指向本模块后面页面的那一句，做同样的拆分；一句只引一个标题。
3. **rl-env-interface 的 `related: [mdp-bellman, code-env-hacking]`**（Task 2，10a 页面）：在列表最后加 `tool-use-rl`（加完是 3 个；Task 4 再加 `multi-turn-credit`，原文是 Task 2 改过的这一行）。改成了多行写法时，在最后一项后面加。
4. **`code-env-hacking.spec.ts` 的 `expect(ids).toEqual([…四页…]);`**（Task 2，10a 的 spec）：模块页那条测试只比前四个 id（`ids.slice(0, 4)`），因为后面多了本计划的三页。这一行被改写时，把这条测试里比较模块页 id 列表的断言改成只比前四个。
5. **README 联动 key 清单的「；mlp-backprop 的计算图节点」**（Task 2、4、6，10a 改过 README，`a043a05` 上确认过）：三页的段落都加在它前面（清单里最后一个页面，10a 加的 code-env-hacking 一段后面），按 Task 2、4、6 的顺序。对不上时，加在清单最后一个页面的前面，句号不动。
6. **README「现有的解法」的「、`coding/mlp_backprop.py`（NumPy，测试里有中心差分的梯度检查）。」**（Task 2、4、6，`a043a05` 上确认过）：三个 `rl-gym/` 解法都加在它前面（10a 加的 `rl-gym/code_env_hacking.py` 后面），按 Task 2、4、6 的顺序。对不上时，加在最后一个 `rl-gym/` 解法的后面。
7. **rl-env-interface 的「多轮的 credit assignment 在本模块后面的页面讲。」**（Task 4，10a 页面；Task 2 拆出来的后一句）：换成指向 multi-turn-credit 的标题。第 2 条被改写过时，找 Task 2 拆出来的那一句。
8. **reward-shaping 的「- 工具调用的奖励和每一轮的稠密奖励，在本模块后面讲多轮 credit assignment 的那一页。」**（Task 4，10a 页面）：列本页不展开什么的那一条，拆成两句，各指一页（tool-use-rl、multi-turn-credit）。这一条被改写时，找这个列表里用纯文字指向多轮 credit assignment 的那一条；一句只引一个标题。
9. **reward-shaping 的 `  - r1-style-rl` 加下一行 `papers:`**（Task 4，10a 页面）：`related` 是多行写法、紧接着就是 `papers:`，新的一行 `  - multi-turn-credit` 加在 `papers:` 前面（加完是 5 个）。改成了单行写法时，在方括号里的最后加。
10. **`reward-shaping.spec.ts` 的 `expect(related.sort()).toEqual([…四个…]);`**（Task 4，10a 的 spec）：排好序的列表里加 `'multi-turn-credit'`（排在 `'overthinking'` 前面）。这一行被改写时，把这条测试里 reward-shaping 的 `related` 列表加上 `multi-turn-credit`。
11. **prm-orm 的「      - **用在测试时**：Best-of-N 选答案、在推理过程中剪枝，见「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页。」整行**（Task 4，第 2 批）：「PRM 在 RL 里还能怎么用」列表里的这一条，新的一条（推广到多轮 agent）加在它后面、「评测本身有偏差」那一条前面。这一条被改写时，加在这个列表里讲 PRM 怎样用的最后一条后面、讲评测偏差的那一条前面；新的一条引用的标题自带一个冒号，句子里不要再有别的全角冒号。
12. **prm-orm 的 `related`**（Task 4，10a 加过 reward-shaping）：在现有的列表最后加 `multi-turn-credit`（加完是 5 个）。
13. **bon-beam-mcts 的「3. **估值**：…（rollout）。」**（Task 4，第 3 批）：「推导」里 MCTS 的第 3 步，新的一句接在后面。这一步被改写时，加在 MCTS 讲估值的那一步的最后。
14. **bon-beam-mcts 的 `related`**（Task 4）：在现有的列表最后加 `multi-turn-credit`（加完是 5 个）。
15. **ppo-clip-gae 的「这样权重之和 $1/(1-\lambda) = \alpha l$，和回答长度成正比。」**（Task 4，第 2 批）：`ppo-gae-compare` 的答案的最后一句，新的一句接在后面。这一句被改写时，加在这道题的答案的最后。
16. **ppo-clip-gae 的 `related`**（Task 4）：在现有的列表最后加 `multi-turn-credit`（加完是 6 个）。
17. **README 的「，rl-gym 的解法从 alignment-rl 导入 `rlvr`、从 rl-basics 导入 `mdp_bellman`，」**（Task 4，10a 写的）：讲 `pythonpath` 的那一句，在后面补上 multi-turn-credit 的测试从 alignment-rl 导入 `ppo_clip_gae`。对不上时，在这一句列 rl-gym 导入的地方补上同样的半句。
18. **verifiers 的「只去掉从来解不出的任务没有这个收益。」**（Task 6，10a 页面）：`verifier-sandbox` 的追问答案的最后一句，新的一句接在后面。这一段被改写时，加在这道题的答案的最后。
19. **verifiers 的 `related: [reward-shaping, code-env-hacking]`**（Task 6，10a 页面）：在列表最后加 `env-scaling`（加完是 3 个）。
20. **`verifiers.spec.ts` 的 `await expect(page.locator('#related a')).toHaveCount(2);`**（Task 6，10a 的 spec）：个数改成 3，下一行加一条 env-scaling 链接的断言。这一行被改写时，把这条测试里 verifiers 的 `related` 个数加 1，并加同样的一条断言。
21. **code-env-hacking 的 `related`**（Task 6，10a 页面）：在列表最后加 `env-scaling`（加完是 5 个）。
22. **`code-env-hacking.spec.ts` 的 `expect(related.sort()).toEqual([…四个…]);`**（Task 6，10a 的 spec）：排好序的列表里加 `'env-scaling'`（排在 `'cot-faithfulness'` 后面）。
23. **rl-env-interface 的「状态转移比 LLM 模拟的环境可靠、一致。」**（Task 6，10a 页面）：「直觉」一节「状态转移靠不靠得住」那一条（AWM 的一句）的最后一句，新的一句接在后面。这一条被改写时，加在这一条的最后。rl-env-interface 和 env-scaling 不互为 `related`（前沿文件 D 节末尾建议的 `related` 里没有这一对）。

另外 5 处原文是本计划写的，照抄前面的任务就一定对得上：Task 4 改 rl-env-interface 的 `related`（Task 2 改过的一行）、tool-use-rl 的 `toolrl-search-r1` 追问的最后一句和 `related`（Task 2 写的）；Task 6 改 tool-use-rl 的 `toolrl-sim-env` 追问的最后一句（Task 2 写的）和 `related`（Task 4 改过的）。

## 已知的取舍

- **6 个任务。** 两个 Compare 页本来不用单独的图任务，但 `ToolRlPanel`、`EnvScalePanel` 要新写组件（token 数、奖励、生成的题和答对次数都由单元测试钉住），放进页面任务会让一个任务同时有组件、单元测试、解法、页面和已有页面的改动，所以和 10a 的 verifiers 一样拆开。
- **两个可选的手撕都写了。** 面板里的数是解法的孪生实现，测试锁同样的读数；首页「手撕代码」的知识点数因此加 3（题数只加 multi-turn-credit 的 1 道手撕题）。不同意的话删掉 `tool_use_rl.py`、`env_scaling.py` 和它们的测试、两页的「手撕」一节，面板照样由 `src/lib/` 算，单元测试不变。
- **函数名、控件和前沿文件不同：**
  - A5：前沿文件说「复用 A1 的 rollout 循环」；`rl_env_interface.py` 的循环绑着计算器环境和分词器，tool-use-rl 另写了一个 `rollout(turns, retriever, gold, max_turns=4)`（字典检索器，超过轮数上限就停，无效的调用返回一段固定的观测），不从 `rl_env_interface` 导入。
  - A6：`trajectory_group_adv(returns)` 写成 `trajectory_adv(returns)`（回报减组内平均，不除标准差，和 Dr. GRPO 的写法一样；不复用 `grpo_variants.rloo_advantages`，留一法的数和图里的组平均不同）。`turn_gae` 自己写递推，测试里和 `ppo_clip_gae.gae` 逐个对照（`gae` 用 torch，解法只用 NumPy）。`branch_adv(sibling_returns)` 写成 `branch_adv(own_return, sibling_returns)`。GAE 模式下只有 λ 滑块：玩具里 $\gamma = 1$（三轮、只在最后给回报），多出来的滑块换成了 critic 的误差 $w$ 和兄弟分支数 $m$。读数用均方误差而不是方差（四种估计的偏差不同，方差看不出轨迹级给真实优势是 0 的格子打了非 0 的分），「好动作得到正优势的比例」写成「符号对的格子数」。前沿文件的「按固定种子采 $G$ 条轨迹」改成 8 种走法各一条的固定组，读数在所有可能的组上精确平均，不受某一次抽样影响。
  - A7：五个面板改成四个（spec §7.3 最多 4 个面板并排），代码驱动的合成世界（AWM）只在维度表里。`solvable_filter` 写成 `keep(task, k, lo, hi)`：参考解要过 `verify`、答对次数落在 3 到 7 里（R-Zero 的区间），不只是「解得出」；`dedup` 也和评测集比。前沿文件的三条测试（同一种子同一道题、参考解过 verifier、参考解的步数随难度增加）都在。
- **对比题：** `turncredit-compare` 是 Explorable 页的文字对比题（Design decision 1），退路是改成概念题。`envscale-compare` 对着图里的五类（四个面板加维度表）问，前沿文件的「真实、合成、LLM 模拟三类」里的 LLM 模拟环境不在图里，只在「直觉」一节和答案里说一句。
- **`related` 没加的：** multi-turn-credit ↔ actor-critic（正文引一次）、env-scaling ↔ difficulty-curriculum（10c 才有，纯文字）、env-scaling ↔ rl-env-interface（只加指针句）、tool-use-rl ↔ r1-style-rl（前沿文件 A5 的链接列表里有，D 节末尾建议的 `related` 里没有）。
- **前沿文件建议、没有用的追问材料：** CRR（2609.33875）、MPO（2610.35013）、TRACE（2607.13988，10a 的 reward-shaping 已经用了）、2611.06483（10a 的 rl-env-interface 已经用了）没有进本计划的页面；每道题的追问只用一到两篇，限定词照摘要。GCA 的「84.0% 到 42.9%」照前沿文件的建议用了，摘要没有说 84.0% 是在哪个模型上量的，页面写明了这一点。
- **只看了摘要的说法照摘要写：** 2026 年 6 月以后的论文都写了作者数、只读了摘要（Design decision 15）；基准名照各自摘要的写法（`TerminalBench 2.0`、`Terminal-Bench 2.0`、`SWE-Bench Verified` 和 `SWE-bench Verified` 都是原文的拼法）。
- **390 上原来就在自己的框里滚动的公式**（prm-orm 2 个、ppo-clip-gae 2 个）和 1280 上原来就滚动的 AnnotatedCode（bon-beam-mcts、ppo-clip-gae）不在本计划修，本计划只改这几页的文字和 `related`。tool-use-rl 的 loss 公式在 390 上只剩约 29px 的余量，没有拆行。

## Self-review

- **brief 的覆盖：** 三页、16 题、order 5–7、id 前缀和解法文件名照前沿文件；三张图都精确算、标「示意」；multi-turn-credit 的手撕必做，另外两页的可选手撕也写了；E7 的不写清单和反引号清单在 Design decision 9，每个页面任务的完整检查里有核对的命令；前沿文件 D 节列的指向都在（prm-orm、bon-beam-mcts、ppo-clip-gae 各一句和 `related`，10a 四页的 `related` 照建议补齐，rl-env-interface、reward-shaping、verifiers 的纯文字指针换成标题）；三页正文都引了 rl-basics 和 10a 的页面；被改的页面都是 `reviewed: false`，改动列在「10b 决定」。
- **记号和措辞：** multi-turn-credit 沿用 rl-env-interface 的记号（Design decision 6）；训练方式照论文（微调还是 RL）；摘要页和 PDF 不一样的数写明版本（Design decision 7）；2026 年 6 月以后的论文只在追问里（Design decision 11）。
- **变异检查：** Task 1–6 各有一张清单（13、13、18、17、21、15 条），每条写了改哪一行、应该看到几个失败；TS 和 Python 两边都有：工具 token 进 loss、标签拆成几个 token、F1 和精确匹配的规范化；轨迹级不减平均、按轮次分组、GAE 少了 $\gamma$ 或多了自举、critic 的误差、兄弟分支的出发点、精确平均的权重；区间端点、去重、learnability 的全错、伪随机数的打散和分开。每条都在演练树上跑过，失败的个数和清单一致。
- **没有占位：** 每一步的代码、命令和预期输出都写全了；三个页面的 MDX、三个解法和测试、三个组件和单元测试、三个 spec 都是演练树上提交过的文件原样贴进来的。
- **名字一致：** Task 1、3、5 的 Interfaces 里的类名、`data-v`、联动 key 和 Task 2、4、6 的 spec、页面、`@hl` 一致（演练时每个任务的 E2E 都过了）；Task 4 用到的 `ppo_clip_gae.gae` 的签名在开始前的检查里确认。
- **重放：** 计划的文字在 `a043a05` 的一份新副本上（先放计划文件的提交）从 Task 1 重放到 Task 6，和演练树逐个任务比较：六个任务的树只差计划文件，提交信息一样；Task 6 后的完整检查见「预期的数字」表下面的说明。提交的 id 记在「10b 决定」。
