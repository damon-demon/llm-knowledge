# Plan 10c：难度筛选与课程、异步 rollout 与 RL 训练框架 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 6 批（D100：`rl-basics` → `rl-gym` → `pretraining`）的第六份计划，也是 `rl-gym`（「RL Gym / 环境」）三份计划（10a、10b、10c）的最后一份。10c 写 order 8–10 的三页：难度筛选与课程、异步 rollout、RL 训练框架，共 16 题（前沿文件 D 节表格的第 8–10 行和表格之后「10c」的说明）。三页讲的都是 rollout 的算力花在哪：花在哪些题上、怎样不空等、放在哪些卡上。另外按前沿文件 D 节的「10c」一条，从 train-inference-mismatch、rl-scaling、kl-estimators、r1-style-rl、grpo-variants、rl-reasoning-boundary、continuous-batching、zero-fsdp、speculative-decoding、pd-disaggregation 各加一句指向本计划的页面，除 r1-style-rl、grpo-variants 以外互为 `related`；rl-basics 的 on-off-policy 也加一句并互为 `related`；10a、10b 页面上用纯文字提到本计划话题的三处（env-scaling 的难度筛选、tool-use-rl 的异步沙箱池、rl-env-interface 的并发）换成标题，env-scaling 补上 10b 留下的 `related`（被改的页面都是 `reviewed: false`）。

本计划不登记新的缩写。做完以后 rl-gym 模块齐了，有 10 个知识点、53 道题，首页「RL Gym / 环境」的卡片是「10 个知识点 · 53 题」，「手撕代码」是「77 个知识点 · 72 题」。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「10c 决定」一节（规划时已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-18-plan-10c-curriculum-async-frameworks.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `difficulty-curriculum`（难度筛选与课程：通过率、零优势组与 rollout 分配） | 8 | Explorable（`CurriculumExplorer`，`client:visible`，示意）：三个各 110 道题的题库（偏难、均匀、偏易，通过率 $0, 0.1, \dots, 1$ 各档的题数不同）和每题的回答数 $G$（2、4、8、16、32）两个滑块；上图是一组全对或全错的概率 $P_0 = p^G + (1-p)^G$ 和 $p(1-p)$ 两条曲线，下图每档的柱子分成期望里有对有错的题和全对或全错的题；读数是零优势组的比例 $z$、过采样倍数 $1/(1-z)$、凑满 16 个有效组平均要采的组数和一轮发的整组数、组内方差的期望、平衡过滤（$c/G$ 在 $[0.2, 0.8]$ 里，两端都算）留下的比例和它的倍数，都是按题数加权的精确期望 | 必做，NumPy：`difficulty_curriculum.py`（`zero_adv_prob`、`expected_group_var`、`oversample_factor`、`groups_to_send`、`balanced_filter`、`band_keep_prob`、`beta_moment`、`BetaPassRate`） | 5 |
| `async-rollout`（异步 rollout：长尾、过时数据与 decoupled PPO） | 9 | Explorable（`AsyncExplorer`，`client:visible`，示意）：4 个生成槽和一个训练端的离散时间模拟，24 个请求（三种长尾，平均长度都是 4）按顺序进空槽，每 4 条一次更新、一次更新 3 格、共 6 次；长尾（无、中、重）、$\eta$（0 到 3）、partial rollout（关、开）三个滑块；每段按版本差上色、接着写的段虚线框、换权重画成竖虚线；读数是 6 次更新的用时、生成槽和训练端忙着的比例、按回答（取最旧的一段）的平均和最大版本差、按 token 的平均版本差、换过权重的回答数和放行规则 $\lfloor j/B \rfloor \le v + \eta$ | 必做，纯 Python + NumPy：`async_rollout.py`（`simulate`、`decoupled_ppo_loss`） | 6 |
| `rl-frameworks`（RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构） | 10 | Compare（`RlFwPanel` × 4，静态）：verl、OpenRLHF、slime、AReaL 各一个面板，8 张卡的默认摆放（verl 训练和生成分时共用 8 张；另外三个默认分卡，画成 4 张训练、4 张生成，卡数是示意，只有 AReaL 的 GSM8K 例子真是这样）和「摆放」「同步」「过时」「权重」四行，文字照 2026-12-18 读的文档（verl v0.10.0、OpenRLHF v0.12.0、slime v0.4.0、AReaL v2.1.2）。下面是维度表（控制、摆放、训练后端、推理引擎、同步还是异步、权重同步） | 可选，写了（纯 Python，`fractions`）：`rl_frameworks.py`（`colocated_step_time`、`disaggregated_step_time`、`best_split`、`sync_bytes`、`breakeven`、`transfer_seconds`），没有手撕题 | 5 |

**Architecture:**
- **Task 1、3、5 是三张图，各排在用它的知识点之前。**
  - 数据和规则放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `CurriculumExplorer`、`AsyncExplorer` 是 Explorable（`client:visible`），画图的是命名导出的 `CurriculumPlot({ pool, G })`、`AsyncPlot({ tail, eta, partial })`，单元测试直接渲染它们，不经过滑块。
  - `RlFwPanel({ kind })` 是纯 HTML 的面板，没有交互，页面里放进 `Compare` 的 `ComparePanel`，不带 `client:` 指令，静态渲染（和 10b 的 `ToolRlPanel`、`EnvScalePanel` 一样）。Compare 页本来不用单独的图任务，但面板要新写组件（每一行的话照四个框架的文档、配置名连同括号和标点按组排版，单元测试逐句钉住），所以 rl-frameworks 也拆成图和页两个任务。
- **图里的数都是精确算的，没有随机数。** difficulty-curriculum 是 11 档通过率按题数加权的闭式期望（pytest 在 $G \le 6$ 时把 $2^G$ 种对错逐个列出来，用分数核对）；async-rollout 是一个确定性的离散时间模拟，三种长尾、四个 $\eta$、partial rollout 开关共 24 种设置的读数两边各锁一张表；rl-frameworks 的面板是写死的文字，「推导」一节的玩具数由 `rl_frameworks.py` 用 `fractions.Fraction` 算。前两页的 TS 和 Python 用同一套数据和规则，测试锁同样的读数；rl-frameworks 的 TS 只有面板，Python 只有玩具模型，两边共用三个联动 key。测试都不计时；只有两处用固定种子 `default_rng(0)`：difficulty-curriculum 的 Dynamic Sampling 只断言平均采的组数落在一个区间里，async-rollout 用随机的 log 概率核对 $\pi_\text{prox} = \mu$ 时 decoupled PPO 等于 PPO（容差 `abs=1e-12`）。
- **Task 2、4、6 各写一个知识点：** 解法和 pytest（`solutions/rl-gym/`）、内容（MDX，`src/content/topics/rl-gym/`）、E2E，以及已有页面的指向和 `related`。代码里带 `@hl` 的行和图联动。三个解法都不从别的模块导入，`pytest.ini` 不用改。
- **页数：** 95 → 96 → 97 → 98（每个知识点 1 页；模块页 `rl-gym/` 在 10a 就有了）。模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算。要跟着改的已有 spec：`env-scaling.spec.ts`（Task 2 的 `related` 列表，10b 的 spec）、`continuous-batching.spec.ts`、`on-off-policy.spec.ts`（Task 4 的 `related` 个数）、`speculative-decoding.spec.ts`、`pd-disaggregation.spec.ts`（Task 6 的 `related` 个数），以及本计划 Task 4 写的 `async-rollout.spec.ts`（Task 6）。
- **已有页面只加指向、改 `related`：** 一共 44 处「原文 / 改成」。
  - 35 处的原文在 10c 开始以前就在仓库里（`5977577`），锚在 33 个位置上：README 图组件清单的一个固定位置用 3 次（Task 1、3、5），README 的联动 key 和现有的解法各 1 次（Task 2，接在 10b 的 env-scaling 后面）；第 2、3、5 批和 rl-basics 的 11 页上的一句或 `related` 21 次；10a 的 rl-env-interface 1 次；10b 的 env-scaling 2 次、tool-use-rl 1 次；已有的 spec 5 次。其中 6 个位置是 10b 写的（10b 以前的 `a043a05` 上没有）：env-scaling 的一句和 `related`、`env-scaling.spec.ts` 的断言、README 里 10b 加的两条、tool-use-rl 的一句。10b 的页面在批次审核里还可能再改，**执行前要复核这 6 条**。
  - 另外 9 处的原文是本计划写的（Task 2 改过的 rl-scaling 的 `related`，Task 2、4 写的 README 两处各用一次，Task 4 写的 async-rollout 的一句、`related` 和 spec 的两处）。
  - 前一类在末尾「依赖已有页面的原文」一节逐条列出，每条都给了检查命令和对不上时怎么办。`src/styles/viz.css` 另有 3 处「末尾追加」（Task 1、3、5），不用原文。
- **`related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改；反向链接排在新页面写好以后。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy（都是已有的依赖）。`difficulty_curriculum.py` 用 `math` 和 NumPy，`async_rollout.py` 用 NumPy，`rl_frameworks.py` 只用 `fractions`；三个测试都不 import torch。规划时本机的 Python 是 3.14.6（numpy 2.4.6、pytest 9.0.3），CI 版本的 venv `/private/tmp/p8d-t215` 是 Python 3.14.6、numpy 2.5.5、pytest 9.2.0（CI 本身是 Python 3.13），两边都跑过，结果一样。测试不依赖哪个版本的库才有的行为：精确的数用 `fractions.Fraction` 比，浮点的比较只用 `pytest.approx(…, abs=…)`（只给 `abs` 时不看相对误差）或写 `atol` 时同时写 `rtol=0`。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 rl-gym 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable）、§7.3 对比规则（Compare，最多 4 个面板并排）、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch6-rl-gym-frontier.md`。相关的条目：
  - 文件开头（窗口和方法）；A 节：A8 difficulty-curriculum、A9 async-rollout、A10 rl-frameworks，以及它们引用的 B、C 条目（B1、B12、B13、B15、B19、B20、B21、B25、B27、B28 等，2026 年 6 月以后的只进追问）。
  - D 节：表格的第 8–10 行和表格之后的全部说明（10c 的反向链接和指针句、建议的 `related`、题目 id 前缀、解法文件名、「手撕可选的三页…题目里不放手撕题」）。
  - E 节（控制方按每条「建议」执行）：E4（已有页面只加一句）、E7（缩写）、E10（已审页面）、E11（没解决的事实）、E12（对比题）、E13（示意数据）。
- 第 1 批约定和 5a–10b 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5c 审核后确认的事实」里的公式宽度规则、「6a」到「9c 审核后确认的事实」、「10a 决定」「10b 决定」，以及控制方追加的「10a 审核后确认的事实（10b 起照用）」「10b 审核后确认的事实（10c 起照用）」）。
- 上一份计划：`docs/superpowers/plans/2026-12-18-plan-10b-tooluse-credit-envscaling.md`，格式、检查顺序和 Compare 页的写法都和本计划一样（Compare 面板见 10b 的 `ToolRlPanel`、`EnvScalePanel`，Explorable 见 10b 的 `CreditExplorer`）。
- 内容范例：`src/content/topics/rl-gym/env-scaling.mdx`（本模块的 $p$、$G$、$P_0$ 和 Compare 页）、`src/content/topics/rl-gym/rl-env-interface.mdx`（本模块的记号）、`src/content/topics/alignment-rl/grpo-variants.mdx`（DAPO 的 Dynamic Sampling）、`src/content/topics/alignment-rl/train-inference-mismatch.mdx`（行为策略 $\mu$ 和截断的重要性权重）、`src/content/topics/rl-basics/importance-sampling.mdx`、`src/content/topics/rl-basics/trust-region.mdx`、`src/components/compare/Compare.astro`、`ComparePanel.astro`、`src/components/viz/Explorable.tsx`。

**前置条件和分支：** 10b 已经合进 `main`（`5977577`，含 10b 的终审修改）。控制方从 `main` 建 `plan-10c-curriculum-async-frameworks` 分支，把本计划作为一个只加这一个文件的文档提交放上去；执行也在这个分支上。规划时先在 10b 规划者的重放（`1da4465`）上演练，10b 的分支有了全部提交以后搬到 `54b22ee` 上，10b 合进 `main` 以后再搬到 `5977577` 上；Task 1 到 Task 6 最后都在 `5977577` 的一份副本上演练、跑了完整检查和测量；重放用的 base 也是 `5977577`（重放时同样先放了一个只加计划文件的提交）。三个 base 上的 Vitest、pytest、E2E 的个数和题数一样，末尾的 33 条原文在 `5977577` 上都恰好出现一次。开始前确认：

```bash
git switch plan-10c-curriculum-async-frameworks
test -f docs/superpowers/plans/2026-12-18-plan-10c-curriculum-async-frameworks.md && test -f src/content/topics/rl-gym/env-scaling.mdx && test -f src/content/topics/rl-gym/tool-use-rl.mdx && test -f src/content/topics/rl-gym/rl-env-interface.mdx && test -f src/content/topics/alignment-rl/rl-scaling.mdx && test -f src/content/topics/alignment-rl/train-inference-mismatch.mdx && test -f src/content/topics/rl-basics/on-off-policy.mdx && test -f src/content/topics/distributed/zero-fsdp.mdx && test -f src/content/topics/inference/speculative-decoding.mdx && test -f src/content/topics/inference/pd-disaggregation.mdx && test ! -e src/content/topics/rl-gym/difficulty-curriculum.mdx && test ! -e src/content/topics/rl-gym/async-rollout.mdx && test ! -e src/content/topics/rl-gym/rl-frameworks.mdx && test ! -e src/lib/difficulty-curriculum.ts && test ! -e src/lib/async-rollout.ts && test ! -e src/lib/rl-frameworks.ts && test ! -e solutions/rl-gym/difficulty_curriculum.py && test ! -e solutions/rl-gym/async_rollout.py && test ! -e solutions/rl-gym/rl_frameworks.py && command grep -qxF "pythonpath = solutions/alignment-rl solutions/transformer solutions/rl-basics" pytest.ini && echo "ready for plan 10c"
```

Expected：打印 `ready for plan 10c`。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：三页各一道（E12），题干都以「对照本页「图示」一节，」开头。** `rlfw-compare` 是 Compare 页的，对着四个面板里的卡和维度表的「摆放」一列问共置和分离。`curriculum-compare`、`asyncrl-compare` 是 Explorable 页的，照 9a–10b 的做法写成文字对比题：图里的题库、$G$、长尾、$\eta$、partial rollout 都能切换，答案对着读数比较。**要用户在批次审核时确认这两道**：不同意的话改成「概念」题（id、题数不变），`difficulty-curriculum.spec.ts` 里 `data-type="对比"` 的计数改成 0，`async-rollout.spec.ts` 里 `data-type="对比"` 改成 0、`data-type="概念"` 改成 4；每改一道，题库的概念加 1、对比减 1。
2. **任务顺序、order、前缀和标题。** `CurriculumExplorer`（Task 1）→ difficulty-curriculum（2）→ `AsyncExplorer`（3）→ async-rollout（4）→ `RlFwPanel`（5）→ rl-frameworks（6）。async-rollout 在 rl-frameworks 之前（后者的「同步还是异步」「过时」两行和长尾的那道题用前者讲过的放行规则和版本差）。order 照前沿文件 D 表：8、9、10。题目 id 前缀 `curriculum-`、`asyncrl-`、`rlfw-`；CSS 前缀 `dcx__`、`arx__`、`rfp__`。async-rollout 的标题没有照前沿文件写的「异步 rollout：actor / learner 解耦、staleness 与 partial rollout」，改成「异步 rollout：长尾、过时数据与 decoupled PPO」：标题列的是页面推的三件事（为什么等长尾、数据落后几个版本、decoupled PPO 怎样修正），partial rollout 是其中一节；页面上把 staleness 写成「版本差」，标题不夹英文的 actor / learner。
3. **三个例子（Task 1、3、5）。**
   - **三个题库。** 通过率 $p = 0, 0.1, \dots, 1$ 共 11 档，偏难的题库每档 33、17、13、11、9、8、7、5、4、2、1 道，均匀的每档 10 道，偏易的 1、1、2、2、3、5、7、10、15、24、40 道，都是 110 道。同一道题的 $G$ 个回答独立、答对的概率都是 $p$。凑满 $B = 16$ 个有效组；平衡过滤看组里答对的个数 $c$，$c/G$ 在 $[0.2, 0.8]$ 里的留下，两端都算（2504.03380 的算法 1 和附录 B 的式 25 是两端都算，表 1、表 2 写的是严格不等号，页面写明了）。初值是均匀的题库、$G = 8$：零优势的比例 0.305、过采样倍数 1.44、平均要采 23.02 组、一轮发 24 组。
   - **4 个生成槽。** 每格每个槽写 1 个 token；24 个请求按顺序进空槽，每 4 条凑一个 batch，第 $k$ 次更新在训练端空着、第 $k$ 个 batch 写完时开始，用 3 格，用版本 $k - 1$ 的数据得到版本 $k$。第 $j$ 个请求只有在 $\lfloor j/4 \rfloor \le v + \eta$ 时放行（$v$ 是生成端的版本），$\eta = 0$ 就是同步。partial rollout 关时有了新版本就停止放行、等槽空了再换权重；开时马上换，写到一半的回答在新权重下接着写。版本差是用这条数据的那次更新的版本减去写它的版本，按回答取最旧的一段。没有长尾、$\eta = 0$ 时 6 次更新用 42 格；没有长尾、$\eta = 1$ 时 27 格，后 20 个请求都落后一个版本。
   - **四个框架的面板。** 每个面板 8 张卡，主色是训练、灰色是生成、上下各半是分时共用；四行的话照文档，配置名画成代码，参数名不从中间折断。卡数是示意（各框架都能配，本页只画默认的是共用还是分开）。
4. **图和测试里的数是规划时按公式和代码算的。** 三张图的全部读数、difficulty-curriculum「推导」里的 $P_0$（$G = 8$、$p = 0.9$ 时 0.43）、async-rollout 的 0.65（4 个长度在 1 到 10 上均匀的回答，槽忙着的比例）、rl-frameworks「推导」里的玩具数（共置和分离都是 9，不重叠时 5 张卡、$239/15$，训练换成 2 以后 5 张卡、10.6 比共置的 10 慢；70B 的 BF16 是 140 GB，400 Gbps 上 2.8 秒，切成 8 份每份 17.5 GB，$f = 1\%$ 时 4.2 GB，临界比例 1/3）都是用本计划的代码算的，任务里写明，不当成论文的数。读数只钉不会碰到舍入并列的位数。
5. **示意（E13）。** 两张 Explorable 的图注都有「示意」二字，写明例子是编的、数是精确算的；rl-frameworks 的图注写明面板和维度表照哪一天读的哪个版本的文档、「摆放」「同步还是异步」两列是默认值、以后可能会变，「推导」一节开头写明数是按本页的玩具模型算的。没有一个数冒充论文里的曲线或真实系统测出来的吞吐。
6. **写作口径（前沿文件 A8–A10、E 节，「10a」「10b 审核后确认的事实」）。**
   - 零优势概率 $P_0 = p^G + (1-p)^G$ 写明假设 $G$ 个回答独立、通过率都是 $p$；过采样倍数 $1/(1-z)$ 写明是「平均要采几组才得到一个有效组」的期望，一轮发多少组还要向上取整，实际每轮有效的组数上下波动。
   - 版本差写明数的是什么：用这条数据的那次更新的版本减去写它的版本（不是步数，不是时间）。AReaL 的 $\eta$ 照论文是「每个训练 batch 允许的最大 staleness」，放行规则是它的式 3；论文没有给 staleness 的公式。
   - decoupled PPO 写明哪个是行为策略（写这些 token 的 $\mu$）、哪个是近端策略（这次更新前的权重 $\pi_\text{prox}$）、裁剪的是什么（只裁剪 $\pi_\theta/\pi_\text{prox}$，$\pi_\text{prox}/\mu$ 是乘在外面、不裁剪的重要性权重）；$\pi_\text{prox} = \mu$ 时等于 PPO 是本页推的，论文没有写。
   - 框架的每一格写明出自哪个版本、哪篇论文或哪一页文档；加速比写明作者在什么模型、多少张卡上、相对谁（HybridFlow v2 相对 DeepSpeed-Chat v0.14.0、OpenRLHF v0.2.5、NeMo-Aligner v0.2.0，OpenRLHF v5、v6 相对 verl v0.4.0，AReaL 的 2.77 倍相对它自己的同步版本、同一行相对 verl 是 2.27 倍）；系统的结论不推广到测过的设置以外。文档里没找到的写「没找到」，slime 没有论文。
   - 只来自摘要的说法写「摘要说」；arXiv 摘要页和 PDF 的摘要不一样时写明读的是哪一个、带 vN（AReaL v5、HIVE v4、`APRIL` v3、2604.26779 v2）。结论还是推测照论文自己的说法；up to 写「最多」；百分点和百分比分开写。
7. **论文的数都核对过。** 见「核对过的数字」。前沿文件标 [记忆] 的条目（slime 的说法等）都对着原文或文档读过；slime 没有论文，只写 `README` 和文档里写了的。
8. **缩写（E7）。**
   - 不登记新词。`RL`、`SFT`、`LLM`、`PPO`、`GRPO`、`DAPO`、`GSPO`、`KL`、`GPU`、`CPU`、`FSDP`、`ZeRO`、`RDMA`、`PD`、`BF16`、`FP8`、`KV`、`AIME`、`MATH` 等已经登记，不动。
   - 正文里不写：`RPC`（写「远程调用」）、`OOM`（写「显存不够」）、`IS`（写「重要性权重」「重要性采样」）、`DS` / `DPS`（追问里写全称或描述，`DPS` 不展开）。
   - 只在反引号里写：`NCCL`、`IPC`、`CXL`、`SLURM`、`README`、`GSM8K`、`AMC`、`GB300`、`GLM-5.2`、`744B-A40B`、带大写缩写的方法名和系统名（`Skywork-OR1`、`HORA`、`HIVE`、`POLARIS`、`APRIL`、`CoPRIS`、`DORA`、`ROLL`、`PSRL`、`PULSE`、`SAT`、`COPC`、`TAILROLL`、`SARA`、`CARAT`、`TAC`、`VIGOR`、`DUET`、`AReaL-DTE`、`SGLang`），以及模型名（`Qwen2.5-3B`、`Qwen2.5-7B`、`Qwen3-1.7B`、`R1-Distill-Qwen-7B`、`Qwen3-30B-A3B` 等）。
   - 方法名直接写：verl、OpenRLHF、slime、AReaL、HybridFlow、StreamRL、RollPacker、RobustRL、SparseRL-Sync、PipelineRL、Laminar、AsyncFlow、Kimi k1.5、ScaleRL、Prompt Replay、Pilot-Commit、ThinkPrior、BiDiRL、Belayer、Miles、RolloutPipe、AdaFloor、CoRoll、Unison、vLLM、Ray。
   - 标题、`summary`、`stats` 的 `label` 和 `value` 是纯文字（D49）：没有 `$` 公式和反引号，也不能有没登记的全大写词。
9. **指向和 `related`（10c 做完以后）。** difficulty-curriculum `[env-scaling, rl-scaling, rl-reasoning-boundary]`；async-rollout `[train-inference-mismatch, rl-scaling, kl-estimators, continuous-batching, on-off-policy, rl-frameworks]`；rl-frameworks `[async-rollout, zero-fsdp, speculative-decoding, pd-disaggregation]`。已有页面：env-scaling `[verifiers, code-env-hacking, tool-use-rl, difficulty-curriculum]`；rl-scaling `[loss-aggregation, rlvr, rl-reasoning-boundary, on-off-policy, difficulty-curriculum, async-rollout]`；rl-reasoning-boundary `[r1-style-rl, entropy-collapse, rl-scaling, exploration-bandits, difficulty-curriculum]`；train-inference-mismatch `[grpo-variants, kl-estimators, moe-basics, continuous-batching, activation-fp8-fp4, async-rollout]`；kl-estimators `[ppo-dpo-grpo, ppo-clip-gae, train-inference-mismatch, importance-sampling, maxent-rl, async-rollout]`；continuous-batching `[prefill-decode, train-inference-mismatch, pd-disaggregation, async-rollout]`；on-off-policy `[importance-sampling, td-q-learning, rl-scaling, dpo-variants, async-rollout]`；zero-fsdp `[ppo-dpo-grpo, mlp-backprop, rl-frameworks]`；speculative-decoding `[prefill-decode, sampling-strategies, constrained-decoding, medusa-eagle-mtp, rl-frameworks]`；pd-disaggregation `[prefill-decode, continuous-batching, kv-tiered-cache, moe-inference, rl-frameworks]`。只加指针、`related` 不变的：grpo-variants（6 个，前沿文件说不改）、r1-style-rl（5 个，前沿文件说不再加）、tool-use-rl、rl-env-interface（前沿文件建议的 `related` 里没有这两对）。都不超过 8 个、都双向。async-rollout 比前沿文件建议的多了 on-off-policy（rl-basics 讲 off-policy 的页，它本来就用纯文字指向 PipelineRL 的异步设置）。三页正文都引了 rl-basics 的页面（difficulty-curriculum 引「baseline、优势与方差缩减」「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」，async-rollout 引「on-policy、off-policy 与 offline RL」「重要性采样：无偏、方差与截断」「baseline、优势与方差缩减」「TRPO、自然梯度与 PPO 的由来」，rl-frameworks 引「Actor-critic：critic、TD 误差与 n 步回报」「baseline、优势与方差缩减」）和 10a、10b 的页面（difficulty-curriculum 引 env-scaling，另外两页引 rl-env-interface）。
   - **模块收尾。** 做完以后 rl-gym 的十页齐了：模块页按 order 列出十张卡片，首页卡片「10 个知识点 · 53 题」（Task 6 的 E2E 和人工看一遍查）。前沿文件要的跨模块指针都在本计划里：distributed 的 zero-fsdp、inference 的 continuous-batching、speculative-decoding、pd-disaggregation 指向 async-rollout 或 rl-frameworks。指向还没有的模块（`pretraining`、`system-design`、`agent-rag`）的地方仍写纯文字，本计划的三页没有新加这样的指向。
10. **2026 年 6 月以后的论文（arXiv 编号 2606 起）严格只放进面试追问（D36、E11）。** 它们不出现在 keyPoints、stats、summary、正文的 `Callout`、「直觉」「推导」、图注和图里的文字里（D39）；只在题目答案里以「**追问…**」开头的段落里出现，第一次出现写成「2026 年的 xxxx（N 位作者，只看了摘要）」（同一段里接着的写「同年的」），方法写「摘要说，它……」，限定词照搬摘要。本计划用到的：difficulty-curriculum 的 2606.25178（`TAC`，6 位作者）、2607.26253（`SARA`，4 位作者）、2609.09075（ThinkPrior，3 位作者）、2609.40115（4 位作者）、2612.05757（`CARAT`，4 位作者）；async-rollout 的 2607.18722（`SAT`，9 位作者）、2610.09597（`COPC`，10 位作者）、2610.22263（2 位作者）、2611.22206（`TAILROLL`，8 位作者）；rl-frameworks 的 2606.26997（RolloutPipe，4 位作者）、2607.09207（BiDiRL，7 位作者）、2608.00455（`AReaL-DTE`，10 位作者）、2608.14635（Belayer，5 位作者）、2609.08368（Miles v0.1，RadixArk 团队和 12 位作者）、2610.28027（单作者）、2611.06984（AdaFloor，4 位作者）、2611.22206（`TAILROLL`）、2612.16393（CoRoll，4 位作者）、2612.18092（Unison，8 位作者；只写机制，不写数）。
11. **解法的语言和手撕。** difficulty-curriculum（NumPy）和 async-rollout（纯 Python + NumPy）的手撕是必做，各有一道手撕题；rl-frameworks 的手撕前沿文件写的是可选，本计划写了：「推导」一节的玩具数都由 `rl_frameworks.py` 算出、测试用分数逐个核对，读者可以改参数自己算；按前沿文件 D 节「手撕可选的三页按第 5 批的做法，题目里不放手撕题」，没有手撕题。所以首页「手撕代码」的知识点数加 3、题数加 2（74 · 70 → 77 · 72）。不同意的话删掉 `rl_frameworks.py` 和它的测试、本页的「手撕」一节和 `@hl`（三个联动 key 只留面板和维度表），首页「手撕代码」是「76 个知识点 · 72 题」。
12. **已有页面的最小改动（E4、E10）。** 被改的页面都不改 `reviewed`、`updated`；没有 `reviewed: true` 的页面被改（只有 transformer 的 11 页是 `reviewed: true`，本计划一页都没碰）。逐条见「10c 决定」和各任务的「原文 / 改成」：
    - Task 2：env-scaling（`envscale-checks` 答案「难度合适」一条的末句换成标题、`related`；10b 页面）、rl-scaling（「ScaleRL 的 recipe」一段加一句、`related`）、grpo-variants（`grpo-dynamic-sampling` 答案「别的做法」的列表加一条）、rl-reasoning-boundary（「直觉」一段加一句、`related`）、`env-scaling.spec.ts`（`related` 的列表）。
    - Task 4：train-inference-mismatch（`mismatch-interview` 的最后一句后加一句、`related`）、rl-scaling（「异步的设置」一段加一句、`related`）、kl-estimators（「推导」里 off-policy 那一段加一句、`related`）、r1-style-rl（Kimi k1.5 那一条加一句）、continuous-batching（「为什么 RL 要关心」一段加一句、`related`）、on-off-policy（「异步和训推不一致」那一条加一句、`related`）、tool-use-rl（ReTool 沙箱池那一句后加一句；10b 页面）、`continuous-batching.spec.ts`、`on-off-policy.spec.ts`（`related` 的个数）。
    - Task 6：async-rollout（图注一段的末尾加一句、`related`；Task 4 的页面）、zero-fsdp（「推导」里 FSDP 那一段加一句、`related`）、speculative-decoding（`spec-dec-why` 的追问末尾加一句、`related`）、pd-disaggregation（`pd-disagg-compare` 的答案末尾加一句、`related`）、rl-env-interface（「并发」一条的末尾加一句；10a 页面）、`async-rollout.spec.ts`、`speculative-decoding.spec.ts`、`pd-disaggregation.spec.ts`。
    - README（图组件 3 条、联动 key 3 段、现有的解法 3 个文件）。
13. **面板和图里文字的宽度（D43、D48）。** `CurriculumExplorer`、`AsyncExplorer` 的 SVG 文字由各自的 spec 用 `getBBox` 在题库和 $G$ 的两端、三种长尾、$\eta$ 的两端、partial rollout 开关下查过：不出画板（左右留 1.5、上下留 0.5），图例不相互压住。`RlFwPanel` 是 HTML，文字自动换行；`rl-frameworks.spec.ts` 的「放得下」那条在 1280 和 390 两个项目里查每一行的子元素不伸出这一行的右边（`getBoundingClientRect`），每个配置名只占一行（`getClientRects`），面板的说明不超过两行。读数里的数 `white-space: nowrap`，不在数中间折行。维度表的格子不换行（Compare 的表格是 `white-space: nowrap`），所以格子里的字都写短。
14. **只读了摘要的论文。** 2026 年 6 月以后的 19 篇（去重后 18 篇，`TAILROLL` 两页都用）都只用了 arXiv 摘要。2026 年 6 月以前的 2512.22492（RobustRL）、2604.26256（`DORA`）只读了摘要；其余读了原文的相关小节（见「核对过的数字」）。措辞照摘要，限定词照搬。
15. **记号（沿用 rl-env-interface 和 env-scaling 定下的）。** difficulty-curriculum 的 $p$（一道题的通过率）、$G$（每题的回答数）、$c$（组里答对的个数）、$\hat p = c/G$、$P_0$ 和 env-scaling「推导」一节的一样；本页另有 $z$（零优势组的比例）、$B$（要凑满的有效组数）和 Beta 后验的 $a$、$b$。async-rollout 的 $\mu$（行为策略）、$\pi_\text{prox}$、$\pi_\theta$、$\eta$、$B$（每次更新的回答数）、$v$（生成端的版本）、$i$（训练端的版本），按 token 写的比值和优势在「推导」第一段定义。rl-frameworks 用 $T_\text{gen}$、$T_\text{logp}$、$T_\text{train}$、$T_\text{switch}$、$T_\text{sync}$、$\alpha$（分给生成的卡的比例）、$N$（参数量）、$b$（每个参数的字节数）、$f$（变了的参数的比例）、$i$（每个下标的字节数），每个都在本页第一次出现时定义；本页的 $i$ 和 async-rollout 的 $i$（训练端的版本）是两页各自的记号。

### 联动 key

| 页面 | key | 图里 | 代码里（`@hl` 行） |
|---|---|---|---|
| difficulty-curriculum | `zero` | $P_0$ 的曲线和图例、11 段柱子的上段、柱状图的图例、零优势比例的读数 | `zero_adv_prob` 的 return |
| | `signal` | $p(1-p)$ 的曲线和图例、方差的读数 | `expected_group_var` 的 return |
| | `over` | 过采样倍数和要采的组数两行读数 | `oversample_factor`、`groups_to_send` 的 return |
| | `filter` | 平衡过滤那一行读数 | `band_keep_prob` 的 return |
| async-rollout | `util` | 6 个训练块和忙着的比例那一行读数 | `simulate` 返回值里的 `util` 一行 |
| | `stale` | 版本差 1 到 3 的段（接着写的除外）、图例的 1 到 3 和版本差那一行读数 | `simulate` 里算每条回答版本差的一行 |
| | `partial` | 接着写的段、它的图例和 partial rollout 那一行读数 | `simulate` 里 partial rollout 时生成端马上换权重的一行 |
| | `admit` | 放行规则那一行读数 | `simulate` 里放行条件的一行 |
| rl-frameworks | `place` | 四个面板的卡和「摆放」一行，维度表「摆放」一列 | `colocated_step_time` 的 return |
| | `async` | 四个面板的「同步」「过时」两行，「同步还是异步」一列 | `disaggregated_step_time` 里重叠时的 return |
| | `wsync` | 四个面板的「权重」一行，「权重同步」一列 | `sync_bytes` 的 return |

维度表的「控制」「训练后端」「推理引擎」三列不挂 key，也不画底色。

### 核对过的数字

规划时读了原文（arXiv 的摘要页和 PDF 是 2026-12-18 能取到的版本，版本号写在每条后面；框架的文档是同一天读的 `README` 和文档站）；标「摘要」的只读了 arXiv 摘要页。**事实核对时请重新读一遍这些小节**，尤其是「最需要核对的事实」（「10c 决定」里列出）。

**difficulty-curriculum**
- 2504.03380（Online Difficulty Filtering，v2）：命题 3.1（KL 正则的目标、奖励只有 0 和 1，二阶 Taylor 展开、丢掉 $O(1/\beta^3)$ 的项，附录 C）和 Remark 3.2；§1 和算法 1（用来更新的同一批 $G = 16$ 个回答算通过率，不在窗口里的题换掉，异步地补满 16 道）；算法 1 和附录 B 的式 25 两端都算，表 1、表 2 是严格不等号；表 1 `Qwen2.5-3B` 的 AIME 从 3.3 到 13.3（$0.1 < p < 0.9$，相对普通 GRPO）；表 2 7B 相对 SFT 的起点 AMC 高 12.1 个点（47.0 对 34.9），不是相对普通 GRPO；图 3 不到一半的步数（3B、$0.4 < p < 0.6$）；v1 的摘要是别的数。
- 2503.14476（DAPO，v2）：§3.2 式 11 的 Dynamic Sampling（每一步训练前去掉全对、全错的组，继续采样补满）；表 1（`Qwen2.5-32B` 底座，AIME 2024 avg@32，加 Dynamic Sampling 从 42 到 50）；图 3。
- 2505.22312（`Skywork-OR1`，v2）：§3.1 每个阶段开始时去掉上一阶段全对的题、训练中只留优势不是 0 的组；§6.2 全错 21.4%、全对 32.4%、剩 46.2%。
- 2501.12599（Kimi k1.5，v4）：§2.1 用 SFT 模型对每题采 10 次的通过率当难度；§2.3.4 课程采样（用数据自带的难度标签）和按 $1 - s$ 的优先采样；§3.5 的消融。
- 2510.13786（ScaleRL，v1）：§3.2 的 zero-variance filtering 只去掉、不补；No-Positive-Resampling（历史通过率不低于 0.9 的题之后的 epoch 里永久去掉，归给 `POLARIS`）；batch 是 48 道题 × 16。
- 2603.21177（Prompt Replay，v1）：§4.1 窗口 $[0.25, 0.75]$、冷却步数和最多复用次数；摘要没有加速的数，说它最后和基线收敛到一起。
- 2603.25184（`HIVE`，v4）：摘要页和 PDF v4 的摘要不一样（「high uncertainty」和「high response entropy」，2.3 倍只在 PDF 里）；它是训练前选题，不是由易到难的课程。
- 2605.26606（Pilot-Commit，v1）：§3.3 先用少量 rollout 试、再决定；表 1 的 1.9 倍、4.0 倍数的是到达目标的累计 rollout，不是时间；跳过和推迟的阈值不对称。
- 2605.07114（`HORA`，v2）：§3.2 Beta(1, 1) 的先验，按「至少一条答对」的后验概率分 rollout；摘要没有数，Pass@1 相当，涨的是 Pass@K。
- 2026 年 6 月以后（摘要）：2606.25178、2607.26253、2609.09075、2609.40115、2612.05757。
- 自己算的：图的全部读数、「推导」里的 $P_0$ 和过采样倍数、平衡过滤留下的比例、Beta 后验的矩。

**async-rollout**
- 2505.24298（AReaL，v5）：式 3 的放行规则 $\lfloor (N_r - 1)/B \rfloor \le i + \eta$；§4.1 可中断的生成（丢掉旧的 KV cache、用新权重重算）、组 batch 时先用旧的轨迹；§5.1 建议用大一些的 $\eta$ 换吞吐；§5.2 式 4、式 5 的 decoupled PPO（只裁剪 $\pi_\theta/\pi_\text{prox}$）；命题 1；§7.1 数学 $\eta = 8$、代码 4；§7.4；表 1（1.5B 数学、16 个节点 128 张 H800，41.0 小时到 14.8 小时，相对它自己的同步版本 2.77 倍，同一行相对 verl 2.27 倍；v1 的摘要是 2.57 倍，v5 的引言还是 2.57）；表 2（普通 PPO 和 decoupled PPO 在不同 $\eta$ 下的 AIME 2024）；图 5。
- 2509.19128（PipelineRL，v2）：§2.4、§8.1 观察到的最大版本差 4；§4、§5.1 换权重时保留旧的 KV cache；式 8；§5 约 2 倍是相对 $G = 32$ 的常规 RL，基线的吞吐是估出来的（§1 写 4 个节点、§5 写 16 个）。
- 2510.12633（Laminar，v1）：一条轨迹只用一个版本；5.48 倍相对同步的 verl，在 7B 数学、最多 256 张卡的实验上（1024 张是集群的大小）。
- 2501.12599（Kimi k1.5，v4）：§2.6.1 论文管它叫迭代式的同步 RL；§2.6.2 partial rollout（超出长度的部分下一轮接着写，某些段可以不进 loss，没说哪些）。
- 2509.18521（`APRIL`，v3）：§2.2、§3.2.1（`AMD MI300` 上平均吞吐多 22.5%）；摘要页的「最多 44%」「最多 8%」不在 PDF v3 的摘要里；只试了 GRPO 和 DAPO，没有重要性权重的修正。
- 2511.05589（`CoPRIS`，v1）：式 6、式 8（把各阶段存下的 log 概率拼起来算比值）；表 1；1.94 倍只是 Distill-Qwen-7B 相对同步的 veRL（32 张 H800），范围是 1.58 到 1.94 倍。
- 2507.01663（AsyncFlow，v2）：§5.2.2 推迟一步更新参数；1.59 倍是 Ascend NPU 上相对 verl 的平均吞吐。
- 2110.00641（batch size-invariance，decoupled PPO 的出处）。
- 2026 年 6 月以后（摘要）：2607.18722、2610.09597、2610.22263、2611.22206。
- 自己算的：图的 24 种设置的读数、0.65、$\pi_\text{prox} = \mu$ 时 decoupled PPO 等于 PPO。

**rl-frameworks**
- 2409.19256（HybridFlow，v2，EuroSys 2025）：v2 §7 模型之间用单控制器（建在 Ray 上）、模型内部用多控制器；§5.3、§7 的 3D-HybridEngine（共置时在训练和生成的切分之间重新切分 actor）；§8.2 的 1.53 到 20.57 倍（最多 128 张 A100-80GB，基线 DeepSpeed-Chat v0.14.0、OpenRLHF v0.2.5、NeMo-Aligner v0.2.0；1.53 是 ReMax 7B 相对 OpenRLHF，20.57 是 PPO 34B 相对 NeMo-Aligner）；§8.3 16 到 64 张卡时把所有模型共置最快；论文只做同步的 PPO 一类算法。
- 2405.11143（OpenRLHF）：v1 到 v4 的摘要和正文（建在 Ray 上，各模型分到不同的卡，`NCCL` 把权重同步给 vLLM，摘要没有加速的数）；v5、v6 的摘要和 §4.1（OpenRLHF v0.8.5 相对 verl v0.4.0 的 1.22 到 1.68 倍，8 张 H200，1.5B、7B、14B，生成长度 1K 到 8K，几何平均）。
- 2505.24298（AReaL，v5）：§4.1 训练端把参数存进分布式存储；§6 调度用 `SLURM`。
- 2504.15930（StreamRL，v1）：摘要的资源耦合和两类气泡；§7.3 生成在 H20、训练在 H800 上；摘要的「最多 1.33 倍」和 §7.3 的 1.23 到 1.31 倍不一样（页面只用了 §7.3 的设置）。
- 2509.21009（RollPacker，v1）、2512.22492（RobustRL，v1，摘要）、2604.26256（`DORA`，v3，摘要）、2604.26779（v2，NeMo RL 里的投机解码；v2 的 235B 2.2 倍是同步的模拟推算，v1 写的是 2.5 倍）、2605.07330（SparseRL-Sync，v1，图 1）。
- 文档（2026-12-18）：verl v0.10.0（`hybrid_engine: true`、`trainer.v1.trainer_mode` 的 `sync` / `colocate_async` / `separate_async`、`max_off_policy_threshold` 默认 8、超了默认丢掉，checkpoint engine 共置时默认 `naive` 的 all_gather、分卡时 `nccl`；旧的两个异步 recipe 搬到 verl-recipe、固定在 v0.9.1）；OpenRLHF v0.12.0（`--train.colocate_all` 加两个 sleep 选项、文档推荐共置，`--train.async_enable`、`--train.async_queue_size` 默认 1，`--vllm.sync_backend nccl`，同一台机器上用 CUDA IPC）；slime v0.4.0（没有论文；默认分卡、`--colocate`、fully async 的 rollout 函数要分卡、staleness 只记录不限制、共置用 CUDA IPC、分卡用 `NCCL` 或磁盘；`train_async.py` 在 2026-09-18 删掉了）；AReaL v2.1.2（单控制器、`SchedulingStrategy` 默认 `separation`、`max_head_offpolicyness` 默认 0 即同步、权重同步默认 `xccl` 即 `NCCL` 广播，要求训练和生成不共用卡）。
- 2026 年 6 月以后（摘要）：2606.26997、2607.09207、2608.00455、2608.14635、2609.08368、2610.28027、2611.06984、2611.22206、2612.16393、2612.18092。
- 自己算的：玩具模型的一步时间、最好的划分、140 GB、2.8 秒、17.5 GB、4.2 GB、临界比例 1/3。

### 维度表和公式的余量

规划时在演练树（`5977577` 加 Task 1–6 的提交）上用 `npx astro preview --port 4397 --host 127.0.0.1` 量过；表格余量是 1280 宽时表格容器宽减去表格按 `max-content` 排开的宽度，公式余量是每个 `.katex-display` 的 `clientWidth` 减去 `.katex-html > .katex-base` 的总宽，答案全部展开；代码块是每个 `pre` 和 AnnotatedCode 的 `.ac__code` 的 `scrollWidth − clientWidth`：

| 页面 | 表格余量（1280） | display 公式 | 最小余量（1280） | 390 页面横向溢出 | 390 会滚动的公式 | 1280 会滚动的代码块 |
|---|---|---|---|---|---|---|
| difficulty-curriculum | 没有表格 | 7 | 479px | 0 | 无（最小余量约 69px） | 无 |
| async-rollout | 没有表格 | 6 | 448px | 0 | 无（最小余量约 38px） | 无 |
| rl-frameworks | 50px（760 − 710） | 5 | 456px | 0 | 无（最小余量约 46px） | 无 |

亮暗两种主题一样。三页都没有 `\qquad`，都没有截断的公式。390 上三页的 AnnotatedCode 在自己的框里横向滚动（273px、323px、265px），页面没有横向溢出。rl-frameworks 的维度表第一次量是 −92px（`smoke.spec.ts` 的维度表溢出检查在桌面上失败），按格子改短以后是 50px；difficulty-curriculum 和 rl-frameworks 的公式第一版各有一个在 390 上放不下（超出 61px、18px），都改成 `aligned` 两行。

被改的已有页面（只加了一句、半句或 `related`，量出来和改之前一样）：env-scaling 表格余量 100px（760 − 660），3 个公式最小 506px；rl-scaling 2 个最小 432px；grpo-variants 表格余量 94px（760 − 666），6 个最小 125px；rl-reasoning-boundary 7 个最小 449px；train-inference-mismatch 4 个最小 200px；kl-estimators 3 个最小 106px；r1-style-rl 5 个最小 425px；continuous-batching 表格余量 88px（760 − 672），5 个最小 497px；on-off-policy 表格余量 49px（760 − 711），3 个最小 422px；tool-use-rl 表格余量 85px（760 − 675），3 个最小 439px；zero-fsdp 表格余量 117px（760 − 643），1 个 217px；speculative-decoding 4 个最小 477px；pd-disaggregation 表格余量 171px（760 − 589），4 个最小 488px；rl-env-interface 3 个最小 417px。390 上原来就在自己的框里滚动的公式（grpo-variants 5 个、train-inference-mismatch 2 个、kl-estimators 2 个、zero-fsdp 1 个）、1280 上原来就滚动的 AnnotatedCode（train-inference-mismatch 112px、kl-estimators 102px、zero-fsdp 114px，D62 的例外）都没碰；本计划在这些页面上加的句子里没有公式。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/async-rollout.spec.ts`。4397 是规划时演练用的端口，本计划的命令都写 4397（6a–10b 执行时用的是 4399）；控制方指定别的端口时，全文的 4397 一起换。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。同一个检查出口只占一个端口；端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。停服务只停自己开的，按自己启动时记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 在有的终端里会自己转到后台，`Ctrl+C` 停不掉时按 PID 停；进程名显示成 `node …/astro.mjs preview`）。别的代理可能同时在 4393–4396、4398、4399 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4397 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **shell：** 有的环境里 `grep`、`find` 被包了一层 shell 函数、在代理里会失败，所以本计划的命令都写 `command grep`、`command find`。macOS 的 `sed -i` 要写成 `sed -i ''`。不带引号的 heredoc 里不要写反引号。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `command grep`、`papers` 的核对。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 4 分钟（规划时 Task 6 后是 3.7 分钟）。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto`、点击或水合上超时（10b 规划时在负载很高的机器上见过）；单独重跑那个 spec 能过的，不算失败。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/10c-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/10c-logs`），不要只放在 `/tmp`。这个目录里已经有规划时演练的日志和快照（`rec/`、`tmpl/`、`tmpl-src/`、`work/`、`wip/`、`bak/`、`shots/`、`*.out`、`*.log`、几个 `.bundle`、几个脚本和三份核对笔记 `facts-curriculum.md`、`facts-async.md`、`facts-frameworks.md`），不用管，备份文件的名字（`difficulty_curriculum.py.bak`、`async-rollout.ts.bak`、`RlFwPanel.tsx.bak` 这样，文件名加 `.bak`）和它们不冲突。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 在仓库根目录直接 `node .superpowers/sdd/tools/…` 运行，不要拷进仓库根目录。`measure.mjs` 加 `SHOTS=0` 不存截图（不加时截图写到 `/private/tmp` 下的默认目录）。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/rl-gym/test_difficulty_curriculum.py`。`pytest.ini` 的 `addopts` 已经有 `-q`，命令里不要再加 `-q`（两个 `-q` 会把最后的「N passed」那一行也藏掉），变异检查时用 `-q -o addopts=` 换掉它。
  - CI 是 Python 3.13、numpy 2.5.5、pytest 9.2.0、torch 2.15.0。本机有 CI 版本的 venv 时（规划时用的是 `/private/tmp/p8d-t215`），每个任务的完整检查也用它跑一遍 `python -m pytest`；没有就跳过，在报告里说。本计划的测试不依赖哪个版本的库才有的行为（见 Tech Stack）。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。加 `-o addopts=` 能看到失败的测试名。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/10c-logs/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查和完整检查不要同时跑（AnnotatedCode 在构建时读解法文件）。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/async-rollout`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法和测试按模块名 import：`from difficulty_curriculum import …`、`from async_rollout import …`、`from rl_frameworks import …`。三个解法都不从别的模块导入，`pytest.ini` 不用改。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-18`（执行晚于这一天开始时，控制方给出执行的日期，三页一起改）；不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`。
  - YAML 的普通标量（不加引号的字符串）里不能有「空格 + 冒号 + 空格」，也不能以反引号开头（这样的行整行加单引号）。keyPoints 不能以反引号开头，最多 5 条（schema 的上限）；单引号里的 `'` 写成 `''`。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序（`samples.spec.ts` 查）。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`curriculum-`、`asyncrl-`、`rlfw-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表（rl-frameworks 的维度表在 `Compare` 组件里，不是 Markdown 表格）。
  - 「对比」题只写本页图示里真的画出来的对比，题干以「对照本页「图示」一节，」开头（用「，」不用「：」）：每道对比题都会出现「↑ 回看图示对比」。rl-frameworks 的对比题对着面板里的卡和维度表的「摆放」一列问，答案里用到的玩具数字写明出自本页「推导」一节。
  - 论文的 `year` 用 arXiv 编号的年份（`2504.03380` 是 2025）（本计划引的论文都有 arXiv 编号；slime 没有论文，只引它的文档，不进 `papers`）。`papers` 里的 arXiv 条目按 id 排序。页面里按 id 引用的论文都进 `papers`（每个页面任务的完整检查里有一条命令核对），没引用的不进。
  - **2026 年 6 月以后的论文（D36）：** 见 Design decision 10。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。本计划不登记新词，见 Design decision 8。不带别的字母的罗马数字也算全大写词，构建会拒绝。数字和大写字母连在一起的写法（`744B-A40B` 里的 `A40B`）也会被抓到，放进反引号。
  - **写作口径：** 见 Design decision 6。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」或「降到原来的 1/x」；完整检查里的 `command grep` 查的那几种说法都不要写（同一行里先有「少」后有「倍」也会命中，「至少」也算）；倍数写「系数是它的 x 倍」，不写「比它大 x 倍」；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，并写清是哪一节、哪一题（「本页「面试追问」一节里讲 decoupled PPO 的那道题」），不用相对位置指别的题，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`zero_adv_prob`、`max_off_policy_threshold`）；
    - 一句话里不出现两个全角冒号（页面标题里的冒号也算：本计划的三页「难度筛选与课程：通过率、零优势组与 rollout 分配」「异步 rollout：长尾、过时数据与 decoupled PPO」「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」，以及引用到的「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」「环境规模化：真实仓库、合成环境与自动出题」「RLVR：可验证奖励的 RL」「RL 能否扩展推理能力：pass@k 之争」「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」「RL scaling：ProRL 与 ScaleRL」「重要性采样：无偏、方差与截断」「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」「Actor-critic：critic、TD 误差与 n 步回报」「Continuous batching：迭代级调度与 chunked prefill」「投机解码：draft–verify 与无损的拒绝采样」「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」各带一个冒号，引用它的那一句里不能再有别的全角冒号，一句只引一个带冒号的标题）。每个页面任务的完整检查里有一条命令核对新页面整页和已有页面新加的行。
  - 「10b 审核后确认的事实（10c 起照用）」：事实核对改了一句，图注、`summary`、keyPoints、`stats`、维度表的格子里同一个说法一起改，README 也搜一遍；节号、表号、图号在 arXiv 各版本之间不一样时每处都写版本（本计划的 AReaL 是 v5、HybridFlow 是 v2，摘要页和 PDF 的摘要不一样时写明读的是哪一个）；方法只记它真做了的；没有哪篇论文测过的效果不写「会」，写「容易」「可能」，「大头」「过半」这种量词带上条件和数；「无偏」写明对什么无偏；同一个符号一页一个意思，真实价值写 $V^\pi$；E2E 的「放得下」左右留 1.5 个单位、上下留 0.5（`getBBox` 的高度含字体的上下留白），一个测试里 8 次以上导航加 `test.slow()`；只在单元测试里定下的数（固定种子的结果）在页面上第一次出现时写明是固定种子；Python 里加的断言，TS 孪生里也加一条。
  - 「10a 审核后确认的事实（10b 起照用）」里和本计划有关的几条：图的测试钉住哪一行、哪一格、哪个面板是哪个，交换两行的样式或数据、改标签、滑块标签倒过来的变异各挂一条测试，E2E 钉住每个滑块的初值和两端的 `aria-valuetext`；阈值判断钉住两边各一个点（平衡过滤的窗口两端、放行规则 $\lfloor j/B \rfloor \le v + \eta$ 的两边），每个守卫分支都要跑到（$G$ 不是正整数、$z$ 不在 $[0, 1)$ 里、$\eta$ 不是非负整数、$\alpha$ 不在 $(0, 1)$ 里、卡数不够、长度不是 24 个正整数、模拟跑满上限）；测试注释里说「查了」的后面一定有那条 assert；屏幕上的字说代码做的事；有条件的说法保留条件；数要写明设定（模型、基线、基准、卡数、版本）；指同一页的小节写「本页「手撕」一节」；页面上每个符号都定义并写成 `$…$`，图注也一样；面板的说明在 1280 和 390 下的行数用 Range 的 `getClientRects()` 量（rl-frameworks 的 spec 查）；README 的图组件条目写成「（<页面>，`client:visible`）」或「（<页面> 的 Compare 面板，静态）」。「9c 审核后确认的事实」里的几条照旧：只读了摘要的论文，方法也写「摘要说，它……」；改正一句话时拿它和它引用的那一页、本页的 keyPoints 对一遍；代码里多一行 ⚠️ 注释，E2E 里 `.ac__mark--warn` 的个数跟着改。
  - 「6a」到「9c 审核后确认的事实」照用：给写作者看的话不要漏进页面（规划用语、「区域外」）；限定词要同步；注释跟着正文改；2026 年 6 月以后的论文 id 也不进图注和图里的字（D39）；多个版本时标版本；公式记号全页一致，常见的符号（$\gamma$、$G$、$p$）也在本页第一次出现时说一句是什么；孪生实现两边都有能区分方案的测试，并列的规则两边都钉住；人工看一遍要做全四种（1280 / 390 × 亮 / 暗）加悬停；事实核查改了一句，全页找同一说法的兄弟句；百分点和百分比分开写；标题、`summary`、`stats`、词条是纯文字（D49）；数值性质写清条件，整数范围一起给；颜色词两个主题都成立（写「颜色淡」、主色、警示色、灰色，不写「越深 / 越浅」「全白」）；比较的对象照论文；每页自己定义符号；结论还是推测看论文自己怎么说；理由归给说这句话的论文；指向别页时目标页要真的讲到，而且用目标页自己的说法；新加的指针会把目标页的记号冲突带出来，加之前读一遍目标页用到的同一批符号；答案里的代码块和 AnnotatedCode 在 1280 不横向滚；测试里每个 `max(...)`、`min(...)`、argmax、并列的分支两边都走到；`np.allclose` 和 `isclose` 写 `atol` 时同时写 `rtol=0`；每个图的单元测试用整段 SVG 片段 `toContain` 钉住「哪一行、哪一列是哪个」，对调两组数据的变异各挂一条测试；组件测试每一步断言没有 `<!-- -->`；版本相关的库行为不进测试和正文，除非写明版本；图的读数和画出来的一致；上界写「不超过」；损失是负的目标，写「loss 的梯度」之前先对一遍正负号；说明文字里的因果写出来（「所以…」）；测试改了，README 和页面「测试要查的」跟着改。
  - 引用的页面标题要和页面头部的 `title` 完全一致：本计划的三页，上面列的带冒号的标题，以及「baseline、优势与方差缩减」「on-policy、off-policy 与 offline RL」「TRPO、自然梯度与 PPO 的由来」「训推不一致与修正」「KL 估计器（k1/k2/k3）与 KL 放在哪里」「ZeRO-1/2/3 与 FSDP」「token 级与序列级 loss 聚合」（规划时用一条脚本核对过，三页和已有页面新加的句子里的 22 个标题都对得上）。
  - 指向还没有的页面和模块（`pretraining`、`system-design`、`agent-rag`、`evaluation`）只写纯文字，不加链接。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行；答案里的公式要短；公式里的中文 `\text{…}` 也算宽度；量每个 display 的余量是不是负的，不要只看能不能滚动。新页面在 390 上不能有滚动的公式，放不下的用 `aligned` 拆成两行，不要缩字号。
  - 代码块宽度（7c、8a 的教训）：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`scrollWidth − clientWidth ≤ 0`），注释写短、不要对齐注释，长的一行拆成两行；每个页面任务的量宽度一步用 `pre-scroll.mjs` 核对。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里 `$…$` 以外不要写 `{`、`}`：MDX 会把花括号当成 JS 表达式，构建报 `ReferenceError`。
  - `Callout` 的 `type` 只有 `warn`、`ask`、`ok` 三种。
- **代码：**
  - 手撕代码用 `# @step:n`、`# @hl:key`、`# @region:main` / `# @endregion` 标记（`@region` 没有 `@endregion` 时构建报「region "main" is never closed」）；⚠️ 和 💡 的注释各占一行。
  - 一个页面里的 `data-hl` key 不重复（三页的 key 见「联动 key」）。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`。三张图的字都不压在主色、警示色的块上（柱子、时间线的段、卡不写字）；`AsyncExplorer` 训练块里的字是 `--text`，压在半透明的 `--text-2` 上（Task 3 写了两种主题下的对比度）。`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`dcx__`（Task 1）、`arx__`（Task 3）、`rfp__`（Task 5）。
  - HTML 元素（读数的行、面板的行、维度表的格子）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - 要接鼠标的 SVG 元素不要 `fill: none` 又没有描边：细线另画一条透明的粗线接指针（`CurriculumExplorer` 的两条曲线）；看起来能点、其实没有响应的元素设 `pointer-events: none`（文字、柱子的下段、没有版本差的段、图例）。
  - SVG 里的文字宽度要实测（D43）：`CurriculumExplorer`、`AsyncExplorer` 的 spec 用 `getBBox` 查文字不出画板、图例不相互压住；`RlFwPanel` 是 HTML，spec 查每一行的子元素不伸出这一行、每个参数名只占一行。
  - HTML 面板里的长参数名（`max_off_policy_threshold` 这种）不能靠 `overflow-wrap: anywhere` 在任意位置断开：参数名连同紧挨着的括号和标点是一个 `inline-block`，整组换到下一行，标点不落到行首（Task 5）。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点，或者把变量放进自己的元素（组件已经这样写了）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 手机上的点击：E2E 在 390 的项目里用 `tap`，不用 `click`（`viz-helpers.ts` 的 `point()` 已经这样做）。手机上点同一个 key 第二次会取消高亮，所以两个目标之间重新打开页面；点的目标不能被别的字或固定的页头挡住。Explorable 用 `hydrate()` 等水合以后再操作。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试（brief 点名的几种都在：零优势概率只算 $p^G$ 或只算 $(1-p)^G$、过采样除错了概率或不按页面写的方式取整、Beta 后验的更新差一或成功失败对调；模拟器按步数而不是按版本数过时、partial rollout 接着写的部分还用旧版本、decoupled PPO 对着行为策略裁剪或漏了行为策略到近端策略的重要性权重；同步字节数用错 dtype 的字节数或漏除分片数；图里每一行、每个面板、每个时间槽的对调和滑块标签的改动）。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落、答案里的一句）。
  - 代码块末尾的换行只是排版，不算在原文里；原文是一整句时，替换只换这一句。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行（代码块的第一行不是空行）。
  - 原文是 10c 之前就有的那些，对不上时按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`rl-gym/async-rollout/`）。
- **分支与提交：** 在 `plan-10c-curriculum-async-frameworks` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`；`node_modules` 可能是符号链接）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链（「7a 审核后确认的事实」）；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/difficulty-curriculum.ts`、`src/components/viz/CurriculumExplorer.tsx`、`tests/unit/difficulty-curriculum.test.tsx`（新） | 三个题库、零优势概率、过采样、平衡过滤的闭式，difficulty-curriculum 的 Explorable | 1 |
| `src/styles/viz.css`（末尾追加） | `dcx__`、`arx__`、`rfp__` 各一节 | 1、3、5 |
| `solutions/rl-gym/difficulty_curriculum.py` + `test_difficulty_curriculum.py`（新） | 同一套公式（NumPy），加上平衡过滤和按 Beta 后验选题 | 2 |
| `src/content/topics/rl-gym/difficulty-curriculum.mdx`、`tests/e2e/difficulty-curriculum.spec.ts`（新） | 知识点内容和 E2E | 2 |
| `src/content/topics/rl-gym/env-scaling.mdx`、`src/content/topics/alignment-rl/rl-scaling.mdx`、`src/content/topics/alignment-rl/grpo-variants.mdx`、`src/content/topics/reasoning/rl-reasoning-boundary.mdx`、`tests/e2e/env-scaling.spec.ts`（改） | 一句指向、`related` 加 difficulty-curriculum | 2 |
| `src/lib/async-rollout.ts`、`src/components/viz/AsyncExplorer.tsx`、`tests/unit/async-rollout.test.tsx`（新） | 4 个生成槽的离散时间模拟、24 种设置的读数，async-rollout 的 Explorable | 3 |
| `solutions/rl-gym/async_rollout.py` + `test_async_rollout.py`（新） | 同一个模拟（纯 Python + NumPy），加上 decoupled PPO 的 loss | 4 |
| `src/content/topics/rl-gym/async-rollout.mdx`、`tests/e2e/async-rollout.spec.ts`（新；Task 6 加一句、`related` 和断言） | 知识点内容和 E2E | 4 |
| `src/content/topics/alignment-rl/train-inference-mismatch.mdx`、`rl-scaling.mdx`、`kl-estimators.mdx`、`src/content/topics/reasoning/r1-style-rl.mdx`、`src/content/topics/inference/continuous-batching.mdx`、`src/content/topics/rl-basics/on-off-policy.mdx`、`src/content/topics/rl-gym/tool-use-rl.mdx`、`tests/e2e/continuous-batching.spec.ts`、`tests/e2e/on-off-policy.spec.ts`（改） | 一句指向、`related` 加 async-rollout（r1-style-rl、tool-use-rl 只加指向） | 4 |
| `src/lib/rl-frameworks.ts`、`src/components/viz/RlFwPanel.tsx`、`tests/unit/rl-frameworks.test.tsx`（新） | 四个框架的面板文字、默认摆放、配置名的排版分组，rl-frameworks 的四个 Compare 面板 | 5 |
| `solutions/rl-gym/rl_frameworks.py` + `test_rl_frameworks.py`（新） | 一步时间的玩具模型、最好的划分、同步的字节数（纯 Python，分数） | 6 |
| `src/content/topics/rl-gym/rl-frameworks.mdx`、`tests/e2e/rl-frameworks.spec.ts`（新） | 知识点内容（含维度表）和 E2E | 6 |
| `src/content/topics/distributed/zero-fsdp.mdx`、`src/content/topics/inference/speculative-decoding.mdx`、`src/content/topics/inference/pd-disaggregation.mdx`、`src/content/topics/rl-gym/rl-env-interface.mdx`、`tests/e2e/speculative-decoding.spec.ts`、`tests/e2e/pd-disaggregation.spec.ts`（改） | 一句指向、`related` 加 rl-frameworks（rl-env-interface 只加指向） | 6 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–6 |

## 预期的数字

**基线：** 规划时在 10b 规划者的重放 `1da4465` 上跑了一遍完整检查：typecheck 退出码 0、Vitest 116 个文件 993 个测试、pytest 773（本机的 Python 和 CI 版本的 venv 一样）、95 页（94 个 `index.html` 加 404）、E2E `1335 passed`、`11 skipped`、题库 427 道（概念 132、对比 79、计算 69、开放 82、手撕 65），首页「RL Gym / 环境」的卡片是「7 个知识点 · 37 题」，「手撕代码」是「74 个知识点 · 70 题」，「RL 基础」是「10 个知识点 · 53 题」。和「10b 决定」里的终态、控制方给的 `5977577` 的数一样；Task 4 后在 `54b22ee` 上、Task 6 后在 `5977577` 上又跑过，增量没有变。

> 分支在 10c 开始前如果又有提交改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（`5977577`） | 116 / 993 | 773 | 95 | 1335 / 11 | 427 | — |
| Task 1 | 117 / 1007 | 773 | 95 | 1335 / 11 | 427 | `difficulty-curriculum.test.tsx` 14 个 |
| Task 2 | 117 / 1007 | 802 | 96 | 1349 / 11 | 432 | `test_difficulty_curriculum.py` 29 个；`difficulty-curriculum.spec.ts` 6 个 × 2 个项目 + samples 2 个；知识点 1 页 |
| Task 3 | 118 / 1019 | 802 | 96 | 1349 / 11 | 432 | `async-rollout.test.tsx` 12 个 |
| Task 4 | 118 / 1019 | 885 | 97 | 1363 / 11 | 438 | `test_async_rollout.py` 83 个；`async-rollout.spec.ts` 6 × 2 + 2 |
| Task 5 | 119 / 1032 | 885 | 97 | 1363 / 11 | 438 | `rl-frameworks.test.tsx` 13 个 |
| Task 6 | 119 / 1032 | 899 | 98 | 1379 / 11 | 443 | `test_rl_frameworks.py` 14 个；`rl-frameworks.spec.ts` 7 × 2 + 2 |

表里的数是在演练树上逐个任务跑完整检查得到的（两种 Python 的 pytest 都跑了；Task 6 的完整检查是 3.7 分钟）。重放树的六个任务的树和演练树逐字节相同（计划文件除外），Task 6 后在重放树上又跑了一遍完整检查，数和表一样（见「Self-review」）。

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。被改的 spec（Task 2 的 `env-scaling.spec.ts`，Task 4 的 `continuous-batching.spec.ts`、`on-off-policy.spec.ts`，Task 6 的 `speculative-decoding.spec.ts`、`pd-disaggregation.spec.ts`、`async-rollout.spec.ts`）只改断言，个数不变。

**站点级的数字：**
- 题库：Task 2 后 432 道（概念 133、对比 80、计算 71、开放 82、手撕 66），Task 4 后 438 道（136、81、72、82、67），Task 6 后 443 道（概念 137、对比 82、计算 73、开放 84、手撕 67）。10c 加了 16 道：difficulty-curriculum 5（计算 2，概念、对比、手撕各 1）、async-rollout 6（概念 3，对比、计算、手撕各 1）、rl-frameworks 5（开放 2，概念、对比、计算各 1）。
- 首页卡片：「RL Gym / 环境」从「7 个知识点 · 37 题」到 Task 2 后「8 个知识点 · 42 题」、Task 4 后「9 个知识点 · 48 题」、Task 6 后「10 个知识点 · 53 题」；「手撕代码」从「74 个知识点 · 70 题」到 Task 2 后「75 个知识点 · 71 题」、Task 4 后「76 个知识点 · 72 题」、Task 6 后「77 个知识点 · 72 题」；「RL 基础」一直是「10 个知识点 · 53 题」，其他模块不变。
- 模块页 `/rl-gym/`：Task 6 后 10 张卡片，按 order 排；本计划的三页都写「含手撕」（difficulty-curriculum、rl-frameworks「5 道面试题 · 含手撕」，async-rollout「6 道面试题 · 含手撕」）。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6 的完整检查用 `command grep` 核对一次题数。

---

## Tasks

### Task 1: difficulty-curriculum 的 Explorable（`CurriculumExplorer`）

**推荐模型：** standard（公式都是闭式的；测试锁的是按题数加权的精确期望，和 Task 2 的 Python 逐个数一致）

**Files:**
- Create: `src/lib/difficulty-curriculum.ts`、`src/components/viz/CurriculumExplorer.tsx`、`tests/unit/difficulty-curriculum.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `dcx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`（`label`、`params`、`children(values)`）、`Board`。
- Produces：
  - `src/lib/difficulty-curriculum.ts`：`DC_P`（11 档通过率 $k/10$）、`DC_POOLS`（`hard`、`uniform`、`easy`）、`DcPool`、`DC_POOL_LABEL`（偏难、均匀、偏易）、`DC_COUNTS`（每档的题数，各 110 道）、`DC_GS`（2、4、8、16、32）、`DC_G_INIT`（2，即 $G = 8$）、`DC_BATCH`（16）、`DC_BAND`（`LO` 0.2、`HI` 0.8）、`dcZeroAdv(p, G)`、`dcVar(p, G)`、`dcFactor(z)`（$z$ 不在 $[0, 1)$ 里时抛错）、`dcFill(B, z)`（`{ mean, send }`）、`dcBandKeep(p, G, lo, hi)`、`DcStats`、`dcStats(pool, G)`（`zero`、`factor`、`fill`、`variance`、`band`、`bandFactor`）、`dcBars(pool, G)`、`dcFmt(x, digits = 3)`、`DCX`、`dcX(p)`、`dcY(v)`、`dcH(n)`、`dcCurve(f)`。$G$ 不是正整数时 `dcZeroAdv`、`dcVar`、`dcBandKeep` 抛错。
  - `src/components/viz/CurriculumExplorer.tsx`：默认导出 `CurriculumExplorer`（页面里用 `client:visible`），两个滑块依次是「题库」「每题的回答数 G」；具名导出 `CurriculumPlot({ pool, G })`。`div.dcx[data-pool][data-g]` 里：`g.dcx__curve.dcx__curve--zero[data-hl="zero"]` 和 `g.dcx__curve.dcx__curve--signal[data-hl="signal"]`（各有 `path.dcx__line` 和透明的 `path.dcx__hit`）；两行图例 `text.dcx__name`；11 个 `g.dcx__bar[data-k][data-n][data-zero]`，里面 `rect.dcx__mix`（下段）和 `rect.dcx__zero[data-hl="zero"]`（上段）；读数 `p.dcx__row[data-hl]`（`zero`、`over`、`over`、`signal`、`filter`），`b[data-v="zero"|"factor"|"fill"|"send"|"var"|"band"|"band-factor"]`；图下 `p.dcx__note`。
  - 联动 key：`zero`、`signal`、`over`、`filter`。Task 2 的 `difficulty_curriculum.py` 用同样的四个 key（`zero_adv_prob`、`expected_group_var`、`oversample_factor` 和 `groups_to_send`、`band_keep_prob` 各自的 return）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/difficulty-curriculum.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import CurriculumExplorer, { CurriculumPlot } from '../../src/components/viz/CurriculumExplorer';
import {
  DC_BATCH,
  DC_COUNTS,
  DC_GS,
  DC_P,
  DC_BAND,
  DC_POOLS,
  DCX,
  dcBandKeep,
  dcBars,
  dcCurve,
  dcFactor,
  dcFill,
  dcFmt,
  dcH,
  dcStats,
  dcVar,
  dcX,
  dcY,
  dcZeroAdv,
  type DcPool,
} from '../../src/lib/difficulty-curriculum';

const render = (pool: DcPool, G: number) => renderToStaticMarkup(<CurriculumPlot pool={pool} G={G} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['zero', 'factor', 'fill', 'send', 'var', 'band', 'band-factor'].map((k) => v(html, k));
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);

describe('the zero-advantage probability', () => {
  it('is p^G + (1 − p)^G: 1 at p = 0 and p = 1, smallest at p = 1/2, the same for p and 1 − p', () => {
    expect(dcZeroAdv(0, 8)).toBe(1);
    expect(dcZeroAdv(1, 8)).toBe(1);
    expect(dcZeroAdv(0.5, 2)).toBe(0.5);
    expect(dcZeroAdv(0.5, 8)).toBe(2 / 256);
    expect(dcZeroAdv(0.1, 8)).toBeCloseTo(0.9 ** 8 + 0.1 ** 8, 15);
    expect(dcZeroAdv(0.9, 8)).toBeCloseTo(dcZeroAdv(0.1, 8), 15);
    // 只算全错或只算全对都会让 p = 0.2 和 p = 0.8 不一样
    expect(dcZeroAdv(0.2, 4)).toBeCloseTo(0.8 ** 4 + 0.2 ** 4, 15);
    expect(dcZeroAdv(0.8, 4)).toBeCloseTo(0.4112, 15);
    // G 越大越小（0 < p < 1）
    expect(DC_GS.map((G) => dcFmt(dcZeroAdv(0.3, G)))).toEqual(['0.580', '0.248', '0.058', '0.003', '0.000']);
  });

  it('G is a positive integer', () => {
    expect(() => dcZeroAdv(0.5, 0)).toThrow();
    expect(() => dcZeroAdv(0.5, 2.5)).toThrow();
    expect(() => dcVar(0.5, 0)).toThrow();
    expect(dcZeroAdv(0.3, 1)).toBe(1);
  });

  it('the expected within-group variance divides by G: p(1 − p)(G − 1)/G, 0 when G = 1', () => {
    expect(dcVar(0.5, 2)).toBe(0.125);
    expect(dcVar(0.5, 8)).toBe(0.21875);
    expect(dcVar(0.3, 1)).toBe(0);
    expect(dcVar(0, 8)).toBe(0);
  });
});

describe('the pools and the readouts', () => {
  it('three pools of 110 tasks over 11 pass-rate levels 0, 0.1, …, 1, the hard one heavy at 0 and the easy one heavy at 1', () => {
    expect(DC_P.map((p) => dcFmt(p, 1))).toEqual(['0.0', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '1.0']);
    expect(DC_POOLS).toEqual(['hard', 'uniform', 'easy']);
    for (const pool of DC_POOLS) expect(DC_COUNTS[pool].reduce((a, b) => a + b, 0), pool).toBe(110);
    expect([DC_COUNTS.hard[0], DC_COUNTS.hard[10], DC_COUNTS.easy[0], DC_COUNTS.easy[10]]).toEqual([33, 1, 1, 40]);
    expect([DC_BATCH, DC_BAND.LO, DC_BAND.HI]).toEqual([16, 0.2, 0.8]);
  });

  it('the uniform pool with G = 2 by hand: the mean of p(1 − p) is 0.15, so 7/10 of the groups have zero advantage', () => {
    const st = dcStats('uniform', 2);
    expect(st.zero).toBeCloseTo(0.7, 14);
    expect(st.factor).toBeCloseTo(10 / 3, 13);
    expect(st.fill.mean).toBeCloseTo(160 / 3, 12);
    expect(st.fill.send).toBe(54);
    expect(st.variance).toBeCloseTo(0.075, 14);
    expect(dcStats('hard', 2).zero).toBeCloseTo(4137 / 5500, 14);
    expect(dcStats('easy', 2).zero).toBeCloseTo(2193 / 2750, 14);
  });

  it('the oversampling factor is 1/(1 − z), the expected number of groups drawn per group with signal, and every group being flat is refused', () => {
    expect(dcFactor(0)).toBe(1);
    expect(dcFactor(0.5)).toBe(2);
    expect(dcFactor(0.75)).toBe(4);
    expect(() => dcFactor(1)).toThrow();
    expect(() => dcFactor(-0.1)).toThrow();
  });

  it('the groups sent in one round round the mean up to whole groups, and a mean that is a whole number is not pushed up by rounding error', () => {
    expect(dcFill(16, 0.5)).toEqual({ mean: 32, send: 32 });
    expect(dcFill(16, 0.7).send).toBe(54);
    // 1 − 0.9 在浮点数里比 0.1 小一点，16/(1 − 0.9) 算出来比 160 大一点
    expect(dcFill(16, 0.9).mean).toBeGreaterThan(160);
    expect(dcFill(16, 0.9).send).toBe(160);
    expect(dcFill(16, 0.305).send).toBe(24);
  });

  it('balanced filtering keeps a group when c/G is in [0.2, 0.8], both ends included', () => {
    // G = 10：答对 2 个和 8 个正好在两端，留下；0、1、9、10 个扔掉。G = 5：答对 1 到 4 个（0.2 到 0.8）都留下
    expect(dcBandKeep(0.5, 10)).toBeCloseTo(1 - (2 * (1 + 10)) / 1024, 14);
    expect(dcBandKeep(0.5, 5)).toBeCloseTo(1 - 2 / 32, 14);
    // G = 8：c = 2 到 6 留下（0.25 到 0.75），c = 1 和 7（0.125、0.875）扔掉
    expect(dcBandKeep(0.5, 8)).toBeCloseTo(1 - (2 * (1 + 8)) / 256, 14);
    // G = 2、4 时 c/G 只能是 0、0.25 或 0.5 这样的值，窗口留下的正好是有对有错的组
    for (const G of [2, 4]) for (const p of DC_P) expect(dcBandKeep(p, G)).toBeCloseTo(1 - dcZeroAdv(p, G), 14);
    expect(dcBandKeep(0, 8)).toBe(0);
    expect(dcBandKeep(1, 8)).toBe(0);
    expect(DC_POOLS.map((p) => dcFmt(dcStats(p, 8).band))).toEqual(['0.414', '0.505', '0.323']);
    // 窗口留下的比例不随 G 单调变化：c/G 能取的值随 G 变
    expect(DC_GS.map((G) => dcFmt(dcStats('uniform', G).band))).toEqual(['0.300', '0.539', '0.505', '0.481', '0.523']);
    expect(dcStats('uniform', 2).band).toBeCloseTo(0.3, 14);
    expect(dcStats('uniform', 8).bandFactor).toBeCloseTo(1 / dcStats('uniform', 8).band, 12);
  });

  it('the readouts at the start, at both ends of G and for each pool', () => {
    expect(readouts(render('uniform', 8))).toEqual(['0.305', '1.44', '23.02 组', '24 组', '0.131', '0.505', '1.98']);
    expect(readouts(render('hard', 2))).toEqual(['0.752', '4.04', '64.56 组', '65 组', '0.062', '0.248', '4.04']);
    expect(readouts(render('hard', 32))).toEqual(['0.315', '1.46', '23.36 组', '24 组', '0.120', '0.424', '2.36']);
    expect(readouts(render('easy', 8))).toEqual(['0.505', '2.02', '32.31 组', '33 组', '0.089', '0.323', '3.10']);
    expect(readouts(render('easy', 32))).toEqual(['0.381', '1.61', '25.83 组', '26 组', '0.098', '0.312', '3.20']);
    // G 再大，零优势的比例也只降到 p = 0 和 p = 1 两档的题占的比例
    expect(dcStats('hard', 32).zero).toBeGreaterThan(34 / 110);
    expect(dcStats('easy', 32).zero).toBeGreaterThan(41 / 110);
  });
});

describe('the plot', () => {
  it('each bar sits at its pass rate, its height is the task count, the flat part is on top and lights with zero', () => {
    for (const pool of DC_POOLS) for (const G of DC_GS) expect(render(pool, G)).not.toContain('<!--');
    const html = render('hard', 8);
    const bars = [...html.matchAll(/<g class="dcx__bar" data-k="(\d+)" data-n="(\d+)" data-zero="([\d.]+)"><rect class="dcx__mix" x="([\d.]+)" y="([\d.]+)" width="18" height="([\d.]+)"><\/rect><rect class="dcx__zero" x="([\d.]+)" y="([\d.]+)" width="18" height="([\d.]+)" data-hl="zero"><\/rect><\/g>/g)].map((m) => m.slice(1).map(Number));
    expect(bars.length).toBe(11);
    const base = DCX.HT + DCX.HH;
    bars.forEach(([k, n, zero, mx, my, mh, zx, zy, zh], i) => {
      expect(k).toBe(i);
      expect(n).toBe(DC_COUNTS.hard[i]);
      expect(zero).toBeCloseTo(DC_COUNTS.hard[i] * dcZeroAdv(DC_P[i], 8), 2);
      expect(mx).toBe(zx);
      expect(mx).toBeCloseTo(dcX(DC_P[i]) - 9, 2);
      expect(mh + zh).toBeCloseTo(dcH(n), 1);
      expect(my + mh).toBeCloseTo(base, 1);
      expect(zy + zh).toBeCloseTo(my, 1);
    });
    expect(bars.map((b) => b[2].toFixed(2))).toEqual(['33.00', '7.32', '2.18', '0.63', '0.16', '0.06', '0.12', '0.29', '0.67', '0.86', '1.00']);
    // p = 0 的 33 道题整根都是零优势
    expect(bars[0][5]).toBe(0);
    expect(bars[0][8]).toBeCloseTo(dcH(33), 2);
  });

  it('the P₀ curve follows G and the p(1 − p) curve does not; the legend names them', () => {
    const at = (path: string, i: number) => path.split(' ')[i];
    const z8 = /<g class="dcx__curve dcx__curve--zero" data-hl="zero"><path class="dcx__line" d="([^"]+)"/.exec(render('uniform', 8))![1];
    const z2 = /<g class="dcx__curve dcx__curve--zero" data-hl="zero"><path class="dcx__line" d="([^"]+)"/.exec(render('uniform', 2))![1];
    const s8 = /<g class="dcx__curve dcx__curve--signal" data-hl="signal"><path class="dcx__line" d="([^"]+)"/.exec(render('uniform', 8))![1];
    const s2 = /<g class="dcx__curve dcx__curve--signal" data-hl="signal"><path class="dcx__line" d="([^"]+)"/.exec(render('uniform', 2))![1];
    expect(at(z8, 0)).toBe(`M${DCX.X0},${DCX.TOP}`);
    expect(at(z8, 25)).toBe(`L${dcX(0.5)},${dcY(2 / 256)}`);
    expect(at(z2, 25)).toBe(`L${dcX(0.5)},${dcY(0.5)}`);
    expect(at(z8, 50)).toBe(`L${DCX.X1},${DCX.TOP}`);
    expect(at(s8, 25)).toBe(`L${dcX(0.5)},${dcY(0.25)}`);
    expect(s8).toBe(s2);
    expect(z8).toBe(dcCurve((p) => dcZeroAdv(p, 8)));
    const html = render('uniform', 8);
    expect([...html.matchAll(/<text class="dcx__name"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['P₀：一组 8 个全对或全错的概率', 'p(1 − p)', '组里有对有错', '全对或全错（期望的题数）']);
    expect(render('uniform', 32)).toContain('P₀：一组 32 个全对或全错的概率');
  });

  it('the readouts light with their curve or bars: zero, signal, over and filter', () => {
    const html = render('uniform', 8);
    expect(count(html, /data-hl="zero"/g)).toBe(2 + 11 + 1 + 1);
    expect(count(html, /data-hl="signal"/g)).toBe(3);
    expect(count(html, /data-hl="over"/g)).toBe(2);
    expect(count(html, /data-hl="filter"/g)).toBe(1);
    expect(count(html, /data-hl="/g)).toBe(21);
    expect([...html.matchAll(/<p class="dcx__row" data-hl="(\w+)">/g)].map((m) => m[1])).toEqual(['zero', 'over', 'over', 'signal', 'filter']);
    expect(html).toContain('平衡过滤（组内通过率在 [0.2, 0.8] 的组留下）：留下 ');
    expect(html).toContain('凑满 16 个有效组平均要采 ');
  });

  it('every mark stays inside the board, and the legends do not run into each other', () => {
    // 题数的刻度靠右对齐在 X0 − 13，离第一根柱子的左边 4px
    expect(dcX(0) - DCX.BW / 2 - 4).toBeGreaterThanOrEqual(DCX.X0 - 13);
    expect(dcX(1) + DCX.BW / 2).toBeLessThanOrEqual(DCX.W - 4);
    expect(DCX.HT - dcH(0)).toBeGreaterThanOrEqual(138);
    expect(DCX.HT + DCX.HH + 25).toBeLessThanOrEqual(DCX.H - 4);
    expect(DCX.X0 + 18 + textW('P₀：一组 32 个全对或全错的概率')).toBeLessThan(DCX.X0 + 196);
    expect(DCX.X0 + 214 + textW('p(1 − p)')).toBeLessThanOrEqual(DCX.W);
    expect(DCX.X0 + 14 + textW('组里有对有错')).toBeLessThan(DCX.X0 + 94);
    expect(DCX.X0 + 108 + textW('全对或全错（期望的题数）')).toBeLessThanOrEqual(DCX.W);
    // 最高的柱子（偏易的 p = 1，40 道）正好顶到柱状图的上沿
    expect(Math.max(...DC_POOLS.flatMap((p) => DC_COUNTS[p]))).toBe(DCX.NMAX);
    expect(() => dcX(1.1)).toThrow();
    expect(() => dcY(-0.1)).toThrow();
    expect(() => dcH(41)).toThrow();
  });

  it('the explorable starts at the uniform pool with G = 8', () => {
    const html = renderToStaticMarkup(<CurriculumExplorer />);
    expect(html).not.toContain('<!--');
    expect(html).toContain('data-pool="uniform" data-g="8"');
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['均匀', '8']);
    expect([...html.matchAll(/<span>([^<]*)<\/span><input type="range" min="(\d)" max="(\d)"/g)].map((m) => m.slice(1).join(' '))).toEqual(['题库 0 2', '每题的回答数 G 0 4']);
    expect(html).toContain('一组全对或全错的概率是 P₀ = p^G + (1 − p)^G');
    expect(html).toContain('三个题库的通过率分布：切换题库、拖动每题的回答数 G');
    expect(dcBars('uniform', 8).map((b) => b.n)).toEqual(DC_COUNTS.uniform);
  });
});
```

数字都能手算。均匀的题库 $G = 2$ 时 $P_0 = 1 - 2p(1-p)$，11 档的 $p(1-p)$ 平均是 $165/1100 = 0.15$，所以零优势组的比例是 $0.7$，过采样倍数 $10/3$，凑满 16 个有效组平均要采 $160/3 \approx 53.33$ 组，一轮发 54 组；方差的期望 $0.15 \times 1/2 = 0.075$。$G = 2$、$4$ 时 $c/G$ 只能取 $0$、$1/4$、$1/2$ 这样的值，平衡过滤留下的正好是有对有错的组；$G = 8$ 时答对 1 个和 7 个的组（0.125、0.875）落在窗口外。Task 2 的 pytest 用分数算出同样的数。所有题库和 $G$ 的渲染结果、整个 Explorable 的渲染结果里都没有注释节点（`<!--`），测试都查。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/difficulty-curriculum.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/CurriculumExplorer'`（或 `../../src/lib/difficulty-curriculum`）。

- [ ] **Step 3: 题库和公式**

新建 `src/lib/difficulty-curriculum.ts`：

```ts
/**
 * difficulty-curriculum 页 Explorable 的数据：三个题库、每题采 G 个回答时零优势组的比例、过采样倍数、组内 reward 方差的期望、平衡过滤留下的组的比例。
 * 每个题库 110 道题，按当前模型的通过率 p 分成 0、0.1、…、1 共 11 档。同一道题的 G 个回答相互独立、答对的概率都是 p。
 * 和 solutions/rl-gym/difficulty_curriculum.py 一一对应：同样的题库、同样的公式；Python 用分数算，这里用浮点数。
 */

/** 11 档通过率 p = k / 10 */
export const DC_P: number[] = Array.from({ length: 11 }, (_, k) => k / 10);

export const DC_POOLS = ['hard', 'uniform', 'easy'] as const;
export type DcPool = (typeof DC_POOLS)[number];
export const DC_POOL_LABEL: Record<DcPool, string> = { hard: '偏难', uniform: '均匀', easy: '偏易' };

/** 每档的题数（p = 0、0.1、…、1），每个题库合计 110 道 */
export const DC_COUNTS: Record<DcPool, number[]> = {
  hard: [33, 17, 13, 11, 9, 8, 7, 5, 4, 2, 1],
  uniform: [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10],
  easy: [1, 1, 2, 2, 3, 5, 7, 10, 15, 24, 40],
};

/** G 的滑块：2、4、8、16、32，初值 8 */
export const DC_GS = [2, 4, 8, 16, 32] as const;
export const DC_G_INIT = 2;
/** 一个 batch 要凑满的有效组数（2504.03380 每步 16 个 prompt） */
export const DC_BATCH = 16;
/** 平衡过滤的窗口：组内通过率 c/G 在 [0.2, 0.8] 里（两端都算）的组留下（2504.03380 §3.4 的例子） */
export const DC_BAND = { LO: 0.2, HI: 0.8 } as const;

function checkG(G: number): void {
  if (!Number.isInteger(G) || G < 1) throw new Error(`G = ${G} must be an integer ≥ 1`);
}

/** 一组 G 个回答全对或全错的概率：p^G + (1 − p)^G */
export function dcZeroAdv(p: number, G: number): number {
  checkG(G);
  return p ** G + (1 - p) ** G;
}

/** 组内 reward 除以 G 的样本方差的期望：p(1 − p)(G − 1)/G */
export function dcVar(p: number, G: number): number {
  checkG(G);
  return (p * (1 - p) * (G - 1)) / G;
}

/** 按题数加权的平均 */
function poolMean(pool: DcPool, f: (p: number) => number): number {
  const c = DC_COUNTS[pool];
  const n = c.reduce((a, b) => a + b, 0);
  return c.reduce((s, ck, k) => s + ck * f(DC_P[k]), 0) / n;
}

/** 过采样倍数：零优势组的比例是 z 时，平均每得到一个有效组要采 1/(1 − z) 组（几何分布的期望） */
export function dcFactor(z: number): number {
  if (!(z >= 0 && z < 1)) throw new Error(`z = ${z}: every group has zero advantage`);
  return 1 / (1 - z);
}

/** 凑满 B 个有效组：平均要采 B/(1 − z) 组；一轮一次发出去的组数向上取整到整组 */
export function dcFill(B: number, z: number): { mean: number; send: number } {
  const mean = B * dcFactor(z);
  return { mean, send: Math.ceil(mean - 1e-9) };
}

/** 一组 G 个回答里答对 c 个的概率是二项分布；组内通过率 c/G 落在窗口里（两端都算）的概率 */
export function dcBandKeep(p: number, G: number, lo: number = DC_BAND.LO, hi: number = DC_BAND.HI): number {
  checkG(G);
  let s = 0;
  let binom = 1;
  for (let c = 0; c <= G; c++) {
    if (c > 0) binom = (binom * (G - c + 1)) / c;
    const r = c / G;
    if (r >= lo - 1e-12 && r <= hi + 1e-12) s += binom * p ** c * (1 - p) ** (G - c);
  }
  return s;
}

export interface DcStats {
  /** 零优势组的比例（期望） */
  zero: number;
  factor: number;
  fill: { mean: number; send: number };
  /** 组内 reward 方差的期望（除以 G） */
  variance: number;
  /** 平衡过滤留下的组的比例，和它的过采样倍数 */
  band: number;
  bandFactor: number;
}

export function dcStats(pool: DcPool, G: number): DcStats {
  const zero = poolMean(pool, (p) => dcZeroAdv(p, G));
  const band = poolMean(pool, (p) => dcBandKeep(p, G));
  return { zero, factor: dcFactor(zero), fill: dcFill(DC_BATCH, zero), variance: poolMean(pool, (p) => dcVar(p, G)), band, bandFactor: dcFactor(1 - band) };
}

/** 每档的柱子：题数 n，其中期望有 n·P₀ 道题这一组是零优势 */
export function dcBars(pool: DcPool, G: number): { p: number; n: number; zero: number }[] {
  return DC_COUNTS[pool].map((n, k) => ({ p: DC_P[k], n, zero: n * dcZeroAdv(DC_P[k], G) }));
}

export function dcFmt(x: number, digits = 3): string {
  return x.toFixed(digits);
}

/**
 * 几何：上面是 P₀ 和 p(1 − p) 两条曲线（y 从 0 到 1），下面是题库的柱状图（题数从 0 到 40），两者共用横轴 p。
 * 第一行图例在 y = 13，第二行在 y = 137。
 */
export const DCX = { W: 340, X0: 44, X1: 324, TOP: 24, PH: 100, HT: 144, HH: 80, NMAX: 40, BW: 18, H: 256 } as const;

const r2 = (v: number) => Number(v.toFixed(2));

export function dcX(p: number): number {
  if (p < -1e-9 || p > 1 + 1e-9) throw new Error(`p = ${p} is outside the plot`);
  return r2(DCX.X0 + p * (DCX.X1 - DCX.X0));
}

export function dcY(v: number): number {
  if (v < -1e-9 || v > 1 + 1e-9) throw new Error(`y = ${v} is outside the plot`);
  return r2(DCX.TOP + (1 - v) * DCX.PH);
}

/** 柱子的高度：题数 n 对应的像素 */
export function dcH(n: number): number {
  if (n < -1e-9 || n > DCX.NMAX + 1e-9) throw new Error(`n = ${n} is outside the plot`);
  return r2((n / DCX.NMAX) * DCX.HH);
}

/** 曲线：p 每 0.02 取一个点 */
export function dcCurve(f: (p: number) => number): string {
  const pts: string[] = [];
  for (let i = 0; i <= 50; i++) pts.push(`${i === 0 ? 'M' : 'L'}${dcX(i / 50)},${dcY(f(i / 50))}`);
  return pts.join(' ');
}
```

`dcFill` 的向上取整先减 $10^{-9}$：$1 - 0.9$ 在浮点数里比 0.1 小一点，$16/(1 - 0.9)$ 算出来比 160 大一点，直接 `Math.ceil` 会多发一组。`dcBandKeep` 比较 $c/G$ 和窗口时两边各放宽 $10^{-12}$，两端都算在窗口里（2504.03380 的算法 1 和附录 B 式 25 是 $\le$，表 1、表 2 写的是严格不等号）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/CurriculumExplorer.tsx`：

```tsx
import {
  DC_BATCH,
  DC_G_INIT,
  DC_GS,
  DC_BAND,
  DC_POOL_LABEL,
  DC_POOLS,
  DCX,
  dcBars,
  dcCurve,
  dcFmt,
  dcH,
  dcStats,
  dcX,
  dcY,
  dcZeroAdv,
  type DcPool,
} from '../../lib/difficulty-curriculum';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  pool: DcPool;
  G: number;
}

const Y_TICKS = [0, 0.5, 1];
const N_TICKS = [0, 20, 40];
const P_TICKS = [0, 0.2, 0.4, 0.6, 0.8, 1];
const r2 = (v: number) => Number(v.toFixed(2));

/**
 * 上面两条曲线共用纵轴 0 到 1：P₀(p) = p^G + (1 − p)^G（警示色，当前的 G）和 p(1 − p)（主色虚线，和 G 无关）。
 * 下面是题库的柱状图：11 档通过率各一根柱子，高度是题数；柱子下段（主色）是期望里一组有对有错的题数 n(1 − P₀)，上段（警示色）是全对或全错的题数 n·P₀。
 * 联动 key：zero（P₀ 曲线、柱子上段、零优势的读数 ↔ difficulty_curriculum.py 里 zero_adv_prob 的 return）、signal（p(1 − p) 曲线和方差的读数）、
 * over（过采样的读数 ↔ oversample_factor 和 groups_to_send）、filter（平衡过滤的读数 ↔ band_keep_prob）。
 */
export function CurriculumPlot({ pool, G }: Props) {
  const st = dcStats(pool, G);
  const bars = dcBars(pool, G);
  const base = DCX.HT + DCX.HH;
  const zeroPath = dcCurve((p) => dcZeroAdv(p, G));
  const sigPath = dcCurve((p) => p * (1 - p));
  return (
    <div className="dcx" data-pool={pool} data-g={G}>
      <Board width={DCX.W} height={DCX.H} label={`${DC_POOL_LABEL[pool]}的题库、每题 ${G} 个回答：零优势组的比例 ${dcFmt(st.zero)}，过采样倍数 ${dcFmt(st.factor, 2)}`}>
        <line className="dcx__axis" x1={DCX.X0} y1={dcY(0)} x2={DCX.X1} y2={dcY(0)} />
        <line className="dcx__axis" x1={DCX.X0} y1={DCX.TOP} x2={DCX.X0} y2={dcY(0)} />
        {Y_TICKS.map((t) => (
          <text key={t} className="dcx__tick" x={DCX.X0 - 4} y={dcY(t) + 3} textAnchor="end">
            {String(t)}
          </text>
        ))}
        <g className="dcx__curve dcx__curve--zero" data-hl="zero">
          <path className="dcx__line" d={zeroPath} />
          <path className="dcx__hit" d={zeroPath} />
        </g>
        <g className="dcx__curve dcx__curve--signal" data-hl="signal">
          <path className="dcx__line" d={sigPath} />
          <path className="dcx__hit" d={sigPath} />
        </g>
        <g className="dcx__key dcx__key--zero" data-hl="zero">
          <line className="dcx__line" x1={DCX.X0} y1={10} x2={DCX.X0 + 14} y2={10} />
          <text className="dcx__name" x={DCX.X0 + 18} y={13}>
            {`P₀：一组 ${G} 个全对或全错的概率`}
          </text>
        </g>
        <g className="dcx__key dcx__key--signal" data-hl="signal">
          <line className="dcx__line" x1={DCX.X0 + 196} y1={10} x2={DCX.X0 + 210} y2={10} />
          <text className="dcx__name" x={DCX.X0 + 214} y={13}>
            p(1 − p)
          </text>
        </g>
        <line className="dcx__axis" x1={DCX.X0 - 9} y1={base} x2={DCX.X1 + 9} y2={base} />
        {N_TICKS.map((t) => (
          <text key={t} className="dcx__tick" x={DCX.X0 - 13} y={base - dcH(t) + 3} textAnchor="end">
            {String(t)}
          </text>
        ))}
        {bars.map((b, k) => {
          const x = dcX(b.p) - DCX.BW / 2;
          const hz = dcH(b.zero);
          const hm = dcH(b.n - b.zero);
          return (
            <g key={k} className="dcx__bar" data-k={k} data-n={b.n} data-zero={dcFmt(b.zero, 2)}>
              <rect className="dcx__mix" x={x} y={r2(base - hm)} width={DCX.BW} height={hm} />
              <rect className="dcx__zero" x={x} y={r2(base - hm - hz)} width={DCX.BW} height={hz} data-hl="zero" />
            </g>
          );
        })}
        <g className="dcx__key">
          <rect className="dcx__mix" x={DCX.X0} y={130} width={10} height={8} />
          <text className="dcx__name" x={DCX.X0 + 14} y={137}>
            组里有对有错
          </text>
        </g>
        <g className="dcx__key" data-hl="zero">
          <rect className="dcx__zero" x={DCX.X0 + 94} y={130} width={10} height={8} />
          <text className="dcx__name" x={DCX.X0 + 108} y={137}>
            全对或全错（期望的题数）
          </text>
        </g>
        {P_TICKS.map((t) => (
          <text key={t} className="dcx__tick" x={dcX(t)} y={base + 12} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="dcx__tick" x={DCX.X1 + 9} y={base + 25} textAnchor="end">
          通过率 p
        </text>
      </Board>
      <div className="dcx__read">
        <p className="dcx__row" data-hl="zero">
          {'零优势组的比例：'}
          <b data-v="zero">{dcFmt(st.zero)}</b>
        </p>
        <p className="dcx__row" data-hl="over">
          {'过采样倍数（平均每得到一个有效组要采的组数）：'}
          <b data-v="factor">{dcFmt(st.factor, 2)}</b>
        </p>
        <p className="dcx__row" data-hl="over">
          {`凑满 ${DC_BATCH} 个有效组平均要采 `}
          <b data-v="fill">{`${dcFmt(st.fill.mean, 2)} 组`}</b>
          {'，一轮一次发 '}
          <b data-v="send">{`${st.fill.send} 组`}</b>
        </p>
        <p className="dcx__row" data-hl="signal">
          {'组内 reward 方差的期望（除以 G）：'}
          <b data-v="var">{dcFmt(st.variance)}</b>
        </p>
        <p className="dcx__row" data-hl="filter">
          {`平衡过滤（组内通过率在 [${DC_BAND.LO}, ${DC_BAND.HI}] 的组留下）：留下 `}
          <b data-v="band">{dcFmt(st.band)}</b>
          {'，过采样倍数 '}
          <b data-v="band-factor">{dcFmt(st.bandFactor, 2)}</b>
        </p>
      </div>
    </div>
  );
}

export default function CurriculumExplorer() {
  return (
    <Explorable
      label="三个题库的通过率分布：切换题库、拖动每题的回答数 G，看零优势组的比例、过采样倍数、组内 reward 方差的期望和平衡过滤留下的组"
      params={[
        { key: 'pool', label: '题库', min: 0, max: DC_POOLS.length - 1, initial: 1, format: (v) => DC_POOL_LABEL[DC_POOLS[v]] },
        { key: 'g', label: '每题的回答数 G', min: 0, max: DC_GS.length - 1, initial: DC_G_INIT, format: (v) => String(DC_GS[v]) },
      ]}
    >
      {({ pool, g }) => (
        <>
          <CurriculumPlot pool={DC_POOLS[pool]} G={DC_GS[g]} />
          <p className="dcx__note">{`每个题库 110 道题，按当前模型的通过率 p 分成 0、0.1、…、1 共 11 档。同一道题的 G 个回答相互独立、答对的概率都是 p，一组全对或全错的概率是 P₀ = p^G + (1 − p)^G，这时组内的优势全是 0。读数都是按题数加权的精确期望，没有算训练中 p 的变化。示意。`}</p>
        </>
      )}
    </Explorable>
  );
}
```

两条曲线共用 0 到 1 的纵轴，都是没有单位的数（一个概率、一个方差）；柱状图的纵轴是题数，最高到 40（偏易的题库 $p = 1$ 那一档）。曲线是细线，每条另画一条透明的粗线接指针；文字和柱子的下段不接指针。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/difficulty-curriculum.test.tsx`
Expected：`Tests  14 passed (14)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- CurriculumExplorer（difficulty-curriculum：零优势组的概率、题库的通过率分布、过采样和预采样） ---------- */
.dcx .viz-svg { max-width: 480px; margin-inline: auto; }
.dcx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .dcx__tick { font-size: 9px; fill: var(--text-2); }
.viz-svg .dcx__name { font-size: 10px; fill: var(--text); }
.dcx__line { fill: none; stroke-width: 1.8; }
.dcx__curve--zero .dcx__line, .dcx__key--zero .dcx__line { stroke: var(--warn); }
.dcx__curve--signal .dcx__line, .dcx__key--signal .dcx__line { stroke: var(--accent); stroke-dasharray: 4 3; }
/* 曲线细，另画一条透明的粗线接指针 */
.dcx__hit { fill: none; stroke: transparent; stroke-width: 10; }
.dcx__mix { fill: var(--accent); fill-opacity: 0.55; }
.dcx__zero { fill: var(--warn); fill-opacity: 0.75; }
.dcx__curve[data-hl-on] .dcx__line { stroke-width: 3; }
.dcx__zero[data-hl-on] { fill-opacity: 1; stroke: var(--text); stroke-width: 1; }
.viz-svg .dcx__tick, .viz-svg .dcx__name, .dcx__mix { pointer-events: none; }
.dcx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.dcx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.dcx__read b { color: var(--accent); white-space: nowrap; }
.dcx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.dcx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

柱子不写字，主色和警示色只用来分上下两段；读数的行是 HTML，高亮的样式写在 `.dcx__row[data-hl-on]` 上。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/difficulty-curriculum.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/10c-logs/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 11 条改 `src/lib/difficulty-curriculum.ts`，第 12 到 18 条改 `src/components/viz/CurriculumExplorer.tsx`：
1. `  return p ** G + (1 - p) ** G;` 改成 `  return p ** G;`（只算全对）：`7 failed`
2. `  return p ** G + (1 - p) ** G;` 改成 `  return (1 - p) ** G;`（只算全错）：`7 failed`
3. `  return (p * (1 - p) * (G - 1)) / G;` 改成 `  return p * (1 - p);`（方差除以 G − 1，期望里没有 (G − 1)/G）：`3 failed`
4. `  return 1 / (1 - z);` 改成 `  return 1 / z;`（除以零优势的概率）：`5 failed`
5. `  if (!(z >= 0 && z < 1)) throw` 改成 `  if (!(z >= 0 && z <= 1)) throw`（每组都零优势时不报错）：`1 failed`
6. `send: Math.ceil(mean - 1e-9)` 改成 `send: Math.round(mean)`（四舍五入，不向上取整）：`3 failed`
7. `send: Math.ceil(mean - 1e-9)` 改成 `send: Math.ceil(mean)`（浮点误差把整数推上去一组）：`1 failed`
8. `if (r >= lo - 1e-12 && r <= hi + 1e-12)` 改成 `if (r > lo + 1e-12 && r < hi - 1e-12)`（窗口的两端不算在里面）：`1 failed`
9. `    if (c > 0) binom = (binom * (G - c + 1)) / c;` 改成 `    if (c > 0) binom = binom * (G - c + 1);`（二项式系数少除了 c!）：`6 failed`
10. `  hard: [33, 17, 13, 11, 9, 8, 7, 5, 4, 2, 1],` 改成 `  hard: [1, 2, 4, 5, 7, 8, 9, 11, 13, 17, 33],`（偏难的题库左右反了）：`2 failed`
11. `  if (!Number.isInteger(G) || G < 1) throw` 改成 `  if (G < 1) throw`（G 不是整数也放过）：`1 failed`
12. `<rect className="dcx__zero" x={x} y={r2(base - hm - hz)} width={DCX.BW} height={hz} data-hl="zero" />` 改成 `<rect className="dcx__zero" x={x} y={r2(base - hz)} width={DCX.BW} height={hz} data-hl="zero" />`（零优势的一段画在柱子底部，和有信号的一段重叠）：`1 failed`
13. `const hm = dcH(b.n - b.zero);` 改成 `const hm = dcH(b.n);`（有信号的一段画成整根柱子）：`1 failed`
14. `const sigPath = dcCurve((p) => p * (1 - p));` 改成 `const sigPath = dcCurve((p) => (p * (1 - p) * (G - 1)) / G);`（p(1 − p) 曲线跟着 G 变）：`1 failed`
15. `{ key: 'pool', label: '题库', min: 0, max: DC_POOLS.length - 1, initial: 1,` 改成 `{ key: 'pool', label: '题库', min: 0, max: DC_POOLS.length - 1, initial: 0,`（初始的题库是偏难）：`1 failed`
16. `format: (v) => String(DC_GS[v]) }` 改成 `format: (v) => String(v) }`（G 的滑块显示档位，不显示 G）：`1 failed`
17. `<p className="dcx__row" data-hl="filter">` 改成 `<p className="dcx__row" data-hl="over">`（预采样的读数挂错 key）：`1 failed`
18. `            组里有对有错` 改成 `            有信号的组`（图例换了说法）：`1 failed`


第 1、2 条是只算全对或只算全错（偏难和偏易的题库就分不出来），第 4 条是过采样除错了概率，第 6、7 条是取整：四舍五入少发一组，没有容差时浮点误差多发一组。拖动 $G$ 的滑块以后图跟着变，由 Task 2 的 E2E 查。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面插入一条（接在 `EnvScalePanel` 后面）：

原文：

```yaml
  - `MlpBackpropStepper`（
```

改成：

```yaml
  - `CurriculumExplorer`（difficulty-curriculum，`client:visible`）：Explorable，两个滑块（题库：偏难、均匀、偏易；每题的回答数 G：2、4、8、16、32）。每个题库 110 道题，按当前模型的通过率 p 分成 0、0.1、…、1 共 11 档；同一道题的 G 个回答相互独立、答对的概率都是 p。上面两条曲线共用 0 到 1 的纵轴：一组全对或全错的概率 P₀ = p^G + (1 − p)^G（警示色，跟着 G 变）和 p(1 − p)（主色虚线）；下面每档一根柱子，高度是题数，下段（主色）是期望里一组有对有错的题数，上段（警示色）是全对或全错的题数。读数是零优势组的比例、过采样倍数 1/(1 − 零优势的比例)、凑满 16 个有效组平均要采的组数和一轮一次发的组数（向上取整到整组）、组内 reward 方差的期望（除以 G）、平衡过滤（组内通过率 c/G 在 [0.2, 0.8] 里的组留下，两端都算）留下的比例和它的过采样倍数，都是按题数加权的精确期望。题库和公式在 `src/lib/difficulty-curriculum.ts`，和 `solutions/rl-gym/difficulty_curriculum.py` 同一套；`CurriculumPlot`（`pool`、`G`）是不带滑块的那一部分（单元测试用）。联动 key：`zero`（P₀ 曲线、柱子上段、零优势的读数）、`signal`（p(1 − p) 曲线、方差的读数）、`over`（过采样的两行读数）、`filter`（平衡过滤的读数）。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `dcx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  117 passed (117)`、`Tests  1007 passed (1007)`；pytest `773 passed`；`95 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`
Expected：`773 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1335 passed`、`11 skipped`（这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/difficulty-curriculum.ts src/components/viz/CurriculumExplorer.tsx tests/unit/difficulty-curriculum.test.tsx | command grep -wE "DAPO|GRPO|SFT|RL|KL|PPO|AIME"`
Expected：没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/difficulty-curriculum.ts src/components/viz/CurriculumExplorer.tsx tests/unit/difficulty-curriculum.test.tsx src/styles/viz.css README.md
git commit -m "feat: CurriculumExplorer for difficulty-curriculum (three pools of 110 tasks over the pass rates 0, 0.1, …, 1, hard, uniform and easy, and a slider for the G answers sampled per task; the upper plot draws P₀ = p^G + (1 − p)^G, the chance that a group is all right or all wrong, and p(1 − p), and each bar of the lower plot splits its task count into the expected tasks whose group is mixed and those whose group is flat; the readouts give the share of flat groups, the oversampling factor 1/(1 − share) as the expected groups drawn per useful group, the groups drawn on average to fill 16 useful groups and the whole groups sent in one round, the expected within-group variance divided by G, and the share kept by balanced filtering with the window [0.2, 0.8] on c/G, both ends included, with its oversampling factor; all exact weighted means, the twins of difficulty_curriculum.py)"
```

---

### Task 2: difficulty-curriculum 知识点（NumPy 解法 + 页面 + E2E），rl-gym 模块的第八页；env-scaling、rl-scaling、grpo-variants、rl-reasoning-boundary 各加一句指针

**推荐模型：** standard（内容照抄；四页各一句、README 两处按原文替换；改一个已有的 E2E 断言）

**Files:**
- Create: `solutions/rl-gym/difficulty_curriculum.py`、`solutions/rl-gym/test_difficulty_curriculum.py`、`src/content/topics/rl-gym/difficulty-curriculum.mdx`、`tests/e2e/difficulty-curriculum.spec.ts`
- Modify: `src/content/topics/rl-gym/env-scaling.mdx`（「难度合适」一条的末句、`related`，10b 页面）、`src/content/topics/alignment-rl/rl-scaling.mdx`（「ScaleRL 的 recipe」一段、`related`）、`src/content/topics/alignment-rl/grpo-variants.mdx`（`grpo-dynamic-sampling` 的列表加一条）、`src/content/topics/reasoning/rl-reasoning-boundary.mdx`（「直觉」一段、`related`）、`tests/e2e/env-scaling.spec.ts`（`related` 断言，10b 的 spec）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 1 的 `CurriculumExplorer`（默认导出）和四个联动 key（`zero`、`signal`、`over`、`filter`）；baseline-advantage、exploration-bandits、env-scaling、grpo-variants、rlvr、rl-reasoning-boundary 的页面标题。
- Produces：
  - 页面 `rl-gym/difficulty-curriculum`：标题「难度筛选与课程：通过率、零优势组与 rollout 分配」，`order: 8`，5 道题 `curriculum-zero-adv`（计算）、`curriculum-mid`（概念）、`curriculum-compare`（对比）、`curriculum-oversample`（计算）、`curriculum-code`（手撕）；`related: [env-scaling, rl-scaling, rl-reasoning-boundary]`。
  - `difficulty_curriculum.py`：区域外的 `P_LEVELS`、`POOLS`、`BATCH`、`LO`、`HI`、`check_group_size(G)`、`pool_stats(name, G, B=BATCH)`；区域里的 `zero_adv_prob(p, G)`、`expected_group_var(p, G)`、`oversample_factor(z)`、`groups_to_send(B, z)`、`balanced_filter(rewards, lo, hi)`、`band_keep_prob(p, G, lo, hi)`、`beta_moment(a, b, G)`、`BetaPassRate(n_tasks, a0, b0)`（`update`、`mixed_prob`、`select`）。后面的任务不导入它。
  - 本页的 $p$、$G$、$c$、$\hat p = c/G$、$P_0$ 和 env-scaling「推导」一节的一样。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-gym/test_difficulty_curriculum.py`：

```python
from fractions import Fraction
from itertools import product
from math import comb, factorial

import numpy as np
import pytest

from difficulty_curriculum import (
    BATCH,
    HI,
    LO,
    POOLS,
    P_LEVELS,
    BetaPassRate,
    balanced_filter,
    band_keep_prob,
    beta_moment,
    expected_group_var,
    groups_to_send,
    oversample_factor,
    pool_stats,
    zero_adv_prob,
)

PS = [Fraction(k, 10) for k in range(11)]


def enumerate_group(p, G):
    """把一组 G 个回答的 2^G 种结果全部列出来，返回（全对或全错的概率，除以 G 的样本方差的期望），用分数算。"""
    zero, var = Fraction(0), Fraction(0)
    for rs in product((0, 1), repeat=G):
        c = sum(rs)
        prob = p**c * (1 - p) ** (G - c)
        if c in (0, G):
            zero += prob
        m = Fraction(c, G)
        var += prob * sum((r - m) ** 2 for r in rs) / G
    return zero, var


def band_by_enumeration(p, G):
    """把 2^G 种结果逐个过一遍 balanced_filter，留下的概率加起来，用分数算"""
    return sum(p ** sum(rs) * (1 - p) ** (G - sum(rs)) for rs in product((0, 1), repeat=G) if balanced_filter(rs))


def exact_pool(name, G):
    """题库的读数，全部用分数算；平衡过滤按 c/G 和窗口比，两端都算"""
    c = POOLS[name]
    N = sum(c)
    z = sum(ck * (p**G + (1 - p) ** G) for ck, p in zip(c, PS)) / N
    inside = [k for k in range(G + 1) if Fraction(1, 5) <= Fraction(k, G) <= Fraction(4, 5)]
    band = sum(ck * sum(comb(G, k) * p**k * (1 - p) ** (G - k) for k in inside) for ck, p in zip(c, PS)) / N
    var = sum(ck * p * (1 - p) * Fraction(G - 1, G) for ck, p in zip(c, PS)) / N
    return z, band, var


def test_the_zero_advantage_probability_matches_enumerating_every_group():
    for G in range(1, 7):
        for p in (Fraction(0), Fraction(1, 10), Fraction(3, 10), Fraction(1, 2), Fraction(4, 5), Fraction(1)):
            zero, var = enumerate_group(p, G)
            assert zero_adv_prob(float(p), G) == pytest.approx(float(zero), abs=1e-15)
            assert expected_group_var(float(p), G) == pytest.approx(float(var), abs=1e-15)
    # p 和 1 − p 一样；只算全对或只算全错时 0.2 和 0.8 就不一样
    assert zero_adv_prob(0.2, 4) == pytest.approx(0.4112, abs=1e-15)
    assert zero_adv_prob(0.8, 4) == pytest.approx(0.4112, abs=1e-15)
    assert zero_adv_prob(0.5, 8) == pytest.approx(2 / 256, abs=1e-15)
    assert zero_adv_prob(0.3, 1) == 1
    assert expected_group_var(0.5, 2) == 0.125


@pytest.mark.parametrize("G", [0, -1, 2.5, True])
def test_the_group_size_is_a_positive_integer(G):
    with pytest.raises(ValueError):
        zero_adv_prob(0.5, G)
    with pytest.raises(ValueError):
        expected_group_var(0.5, G)


def test_the_oversampling_factor_is_the_mean_of_a_geometric_count_and_all_flat_groups_are_refused():
    assert oversample_factor(0) == 1
    assert oversample_factor(0.5) == 2
    assert oversample_factor(Fraction(3, 4)) == 4
    for z in (1, 1.2, -0.1):
        with pytest.raises(ValueError):
            oversample_factor(z)
    # 几何分布的期望：Σ n·z^(n−1)·(1 − z)，z = 1/2 时前 200 项已经和 2 差不到 1e-12
    z = Fraction(1, 2)
    assert float(sum(n * z ** (n - 1) * (1 - z) for n in range(1, 201))) == pytest.approx(2, abs=1e-12)


def test_sending_rounds_up_to_whole_groups_without_pushing_a_whole_number_up():
    assert groups_to_send(16, 0.5) == 32
    assert groups_to_send(16, Fraction(7, 10)) == 54
    assert groups_to_send(16, 0.7) == 54
    # 16/(1 − 0.9) 在浮点数里比 160 大一点
    assert 16 * oversample_factor(0.9) > 160
    assert groups_to_send(16, 0.9) == 160
    assert groups_to_send(16, 0.305) == 24


def test_a_seeded_dynamic_sampling_run_draws_about_b_over_one_minus_z_groups():
    # 从均匀的题库里随机抽题、每题采 8 个回答，直到凑满 16 个有效组；2000 个 batch 平均采的组数接近 16/(1 − 0.305) ≈ 23.02
    rng = np.random.default_rng(0)
    w = np.asarray(POOLS["uniform"], dtype=float) / 110
    totals = []
    for _ in range(2000):
        kept = drawn = 0
        while kept < 16:
            p = P_LEVELS[rng.choice(11, p=w)]
            c = rng.binomial(8, p)
            drawn += 1
            kept += 0 < c < 8
        totals.append(drawn)
    assert 22.5 < np.mean(totals) < 23.5
    assert pool_stats("uniform", 8)["fill"] == pytest.approx(23.02, abs=0.005)


def test_balanced_filtering_keeps_a_group_whose_pass_rate_is_in_the_window_both_ends_included():
    assert (LO, HI) == (0.2, 0.8)
    # G = 10：答对 2 个和 8 个正好在两端，留下；1 个和 9 个扔掉
    assert [balanced_filter([1] * c + [0] * (10 - c)) for c in range(11)] == [False, False] + [True] * 7 + [False, False]
    # G = 8：0.25 到 0.75 留下，0.125 和 0.875 扔掉
    assert [balanced_filter([1] * c + [0] * (8 - c)) for c in range(9)] == [False, False, True, True, True, True, True, False, False]
    # 窗口取 (0, 1) 就是 DAPO 的 Dynamic Sampling：只扔全对和全错
    assert [balanced_filter([1] * c + [0] * (4 - c), lo=0.01, hi=0.99) for c in range(5)] == [False, True, True, True, False]


def test_the_band_probability_is_the_binomial_mass_inside_the_window():
    for G in (2, 4, 5, 8, 10):
        for p in (Fraction(0), Fraction(1, 10), Fraction(1, 2), Fraction(7, 10), Fraction(1)):
            assert band_keep_prob(float(p), G) == pytest.approx(float(band_by_enumeration(p, G)), abs=1e-14)
    assert band_keep_prob(0.5, 10) == pytest.approx(1 - 2 * (1 + 10) / 1024, abs=1e-15)
    # G = 2、4 时窗口留下的正好是有对有错的组
    for G in (2, 4):
        assert band_keep_prob(P_LEVELS, G) == pytest.approx(1 - zero_adv_prob(P_LEVELS, G), abs=1e-14)
    with pytest.raises(ValueError):
        band_keep_prob(0.5, 0)


@pytest.mark.parametrize("name", ["hard", "uniform", "easy"])
@pytest.mark.parametrize("G", [2, 4, 8, 16, 32])
def test_the_pool_readouts_are_the_exact_weighted_means(name, G):
    z, band, var = exact_pool(name, G)
    st = pool_stats(name, G)
    assert st["zero"] == pytest.approx(float(z), abs=1e-14)
    assert st["factor"] == pytest.approx(float(1 / (1 - z)), abs=1e-12)
    assert st["fill"] == pytest.approx(float(BATCH / (1 - z)), abs=1e-11)
    assert st["send"] == -(-BATCH * z.denominator // (z.denominator - z.numerator))
    assert st["band"] == pytest.approx(float(band), abs=1e-14)
    assert st["band_factor"] == pytest.approx(float(1 / band), abs=1e-11)
    assert st["var"] == pytest.approx(float(var), abs=1e-14)
    # G 再大，零优势的比例也降不到 p = 0 和 p = 1 两档的题占的比例以下
    assert st["zero"] > (POOLS[name][0] + POOLS[name][10]) / 110


def test_the_readouts_match_the_figure():
    def show(name, G):
        st = pool_stats(name, G)
        return [f"{st['zero']:.3f}", f"{st['factor']:.2f}", f"{st['fill']:.2f}", st["send"], f"{st['var']:.3f}", f"{st['band']:.3f}", f"{st['band_factor']:.2f}"]

    assert show("uniform", 8) == ["0.305", "1.44", "23.02", 24, "0.131", "0.505", "1.98"]
    assert show("hard", 2) == ["0.752", "4.04", "64.56", 65, "0.062", "0.248", "4.04"]
    assert show("hard", 32) == ["0.315", "1.46", "23.36", 24, "0.120", "0.424", "2.36"]
    assert show("easy", 8) == ["0.505", "2.02", "32.31", 33, "0.089", "0.323", "3.10"]
    assert show("easy", 32) == ["0.381", "1.61", "25.83", 26, "0.098", "0.312", "3.20"]
    assert [f"{pool_stats('uniform', G)['band']:.3f}" for G in (2, 4, 8, 16, 32)] == ["0.300", "0.539", "0.505", "0.481", "0.523"]
    assert exact_pool("uniform", 2)[0] == Fraction(7, 10)
    assert [sum(c) for c in POOLS.values()] == [110, 110, 110]


def beta_fn(a, b):
    return Fraction(factorial(a - 1) * factorial(b - 1), factorial(a + b - 1))


def test_the_beta_moment_is_a_ratio_of_beta_functions():
    for a, b, G in [(1, 1, 2), (1, 1, 8), (5, 5, 8), (9, 1, 8), (4, 6, 3)]:
        assert beta_moment(a, b, G) == pytest.approx(float(beta_fn(a + G, b) / beta_fn(a, b)), abs=1e-15)
    assert beta_moment(1, 1, 8) == pytest.approx(1 / 9, abs=1e-15)


def test_an_update_adds_the_successes_to_alpha_and_the_failures_to_beta():
    est = BetaPassRate(3)
    est.update(0, 3, 8)
    est.update(0, 0, 8)
    est.update(2, 8, 8)
    assert est.a.tolist() == [4.0, 1.0, 9.0]
    assert est.b.tolist() == [14.0, 1.0, 1.0]
    for bad in (-1, 9):
        with pytest.raises(ValueError):
            est.update(1, bad, 8)
    assert BetaPassRate(2, a0=2, b0=3).a.tolist() == [2.0, 2.0]


def test_the_posterior_mixed_probability_and_the_selection():
    est = BetaPassRate(5)
    est.update(0, 8, 8)
    est.update(1, 4, 8)
    est.update(2, 0, 8)
    mixed = est.mixed_prob(8)
    exact = [1 - beta_fn(a + 8, b) / beta_fn(a, b) - beta_fn(b + 8, a) / beta_fn(a, b) for a, b in [(9, 1), (5, 5), (1, 9), (1, 1), (1, 1)]]
    assert mixed == pytest.approx([float(x) for x in exact], abs=1e-14)
    assert mixed[3] == pytest.approx(7 / 9, abs=1e-15)
    # Beta(1, 1) 和 Beta(5, 5) 的均值都是 1/2，见过一半对一半错的题有对有错的概率更高
    assert mixed[1] > mixed[3]
    assert est.select(2, 8) == [1, 3]
    assert est.select(5, 8) == [1, 3, 4, 0, 2]
    # 一组只有 1 个回答时永远是全对或全错
    assert est.mixed_prob(1) == pytest.approx([0] * 5, abs=1e-15)
    # G = 2 时，没见过的题是 1/3
    assert est.mixed_prob(2)[3] == pytest.approx(1 / 3, abs=1e-15)
    with pytest.raises(ValueError):
        est.mixed_prob(0)
```

$G \le 6$ 时把 $2^G$ 种对错逐个列出来，用分数核对 $P_0$ 和方差的期望；三个题库、五个 $G$ 的读数（零优势的比例、过采样倍数、平均要采的组数和一轮发的组数、方差的期望、平衡过滤留下的比例和它的倍数）都用分数核对，和 Task 1 的单元测试是同一组数。Dynamic Sampling 用固定种子 `default_rng(0)` 跑 2000 个 batch，平均采的组数只断言落在 22.5 到 23.5 之间（期望 23.02）。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-gym/test_difficulty_curriculum.py`
Expected：`ModuleNotFoundError: No module named 'difficulty_curriculum'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-gym/difficulty_curriculum.py`：

```python
"""difficulty-curriculum 的手撕：零优势组的概率、过采样倍数、平衡过滤，和按 Beta 后验选题。

NumPy。一道题的通过率是 p，同一道题的 G 个回答相互独立、答对的概率都是 p。
题库和公式和 src/lib/difficulty-curriculum.ts 一样，本页「图示」一节的读数由它们算出：
三个题库各 110 道题，按通过率 p = 0、0.1、…、1 分 11 档。
"""

import math

import numpy as np

P_LEVELS = np.arange(11) / 10
POOLS = {
    "hard": [33, 17, 13, 11, 9, 8, 7, 5, 4, 2, 1],
    "uniform": [10] * 11,
    "easy": [1, 1, 2, 2, 3, 5, 7, 10, 15, 24, 40],
}
BATCH = 16  # 一个 batch 要凑满的有效组数
LO, HI = 0.2, 0.8  # 平衡过滤的窗口（2504.03380 §3.4 的例子）


def check_group_size(G):
    if not isinstance(G, (int, np.integer)) or isinstance(G, bool) or G < 1:
        raise ValueError("G must be an integer >= 1")


# @region:main
def zero_adv_prob(p, G):
    # @step:1 一组 G 个回答全对或全错的概率：这时组内 reward 都一样，优势全是 0
    check_group_size(G)
    p = np.asarray(p, dtype=float)
    return p**G + (1 - p) ** G  # @hl:zero


def expected_group_var(p, G):
    # 组内 reward 除以 G 的样本方差的期望，p = 1/2 时最大
    check_group_size(G)
    p = np.asarray(p, dtype=float)
    return p * (1 - p) * (G - 1) / G  # @hl:signal


def oversample_factor(z):
    # @step:2 零优势组的比例是 z：一组有效的概率是 1 − z，
    # 平均每得到一个有效组要采 1/(1 − z) 组
    if not 0 <= z < 1:
        raise ValueError("every group has zero advantage")
    return 1 / (1 - z)  # @hl:over


def groups_to_send(B, z):
    # 凑满 B 个有效组平均要采 B/(1 − z) 组；一轮一次发出去的组数向上取整到整组
    # ⚠️ 只是期望够：每轮实际有效的组数上下波动，不够时还要再补
    return math.ceil(B * oversample_factor(z) - 1e-9)  # @hl:over


def balanced_filter(rewards, lo=LO, hi=HI):
    # @step:3 平衡过滤：一组的通过率（组内 reward 的平均）在 [lo, hi] 里才留下
    # ⚠️ 两端都算在窗口里：G = 10 时答对 2 个和 8 个的组都留下
    rate = float(np.mean(rewards))
    return lo - 1e-12 <= rate <= hi + 1e-12


def band_keep_prob(p, G, lo=LO, hi=HI):
    # 通过率是 p 的题，一组 G 个回答答对 c 个的概率是二项分布；把落在窗口里的 c 加起来
    check_group_size(G)
    c = np.arange(G + 1)
    p = np.asarray(p, dtype=float)[..., None]
    pmf = np.array([math.comb(G, k) for k in c]) * p**c * (1 - p) ** (G - c)
    inside = (c / G >= lo - 1e-12) & (c / G <= hi + 1e-12)
    return (pmf * inside).sum(axis=-1)  # @hl:filter


def beta_moment(a, b, G):
    # Beta(a, b) 下 p^G 的期望：∏_{j<G} (a + j)/(a + b + j)
    j = np.arange(G)
    a = np.asarray(a, dtype=float)[..., None]
    b = np.asarray(b, dtype=float)[..., None]
    return np.prod((a + j) / (a + b + j), axis=-1)


class BetaPassRate:
    # @step:4 每道题一个通过率的 Beta 后验，初值 Beta(1, 1) 是 0 到 1 上的均匀分布
    def __init__(self, n_tasks, a0=1.0, b0=1.0):
        self.a = np.full(n_tasks, float(a0))
        self.b = np.full(n_tasks, float(b0))

    def update(self, task, successes, G):
        # 采了 G 个回答、对了 c 个：α 加 c，β 加 G − c
        if not 0 <= successes <= G:
            raise ValueError("successes must be between 0 and G")
        self.a[task] += successes
        self.b[task] += G - successes

    def mixed_prob(self, G):
        # @step:5 后验下，下一组 G 个回答有对有错的概率：1 − E[p^G] − E[(1 − p)^G]
        check_group_size(G)
        return 1 - beta_moment(self.a, self.b, G) - beta_moment(self.b, self.a, G)

    def select(self, k, G):
        # 选这个概率最高的 k 道题，一样高时取编号小的
        # 💡 没见过的题均值也是 1/2，但后验很宽，全对、全错都有可能
        # 所以排在见过一半对一半错的题后面
        score = self.mixed_prob(G)
        return [int(i) for i in np.lexsort((np.arange(len(score)), -score))[:k]]
# @endregion


def pool_stats(name, G, B=BATCH):
    # 一个题库的读数：零优势组的比例、过采样倍数、凑满 B 个有效组平均要采的组数、
    # 一轮发的组数、方差的期望、平衡过滤留下的比例和它的过采样倍数
    w = np.asarray(POOLS[name], dtype=float)
    w = w / w.sum()
    zero = float(w @ zero_adv_prob(P_LEVELS, G))
    band = float(w @ band_keep_prob(P_LEVELS, G))
    return {
        "zero": zero,
        "factor": oversample_factor(zero),
        "fill": B * oversample_factor(zero),
        "send": groups_to_send(B, zero),
        "var": float(w @ expected_group_var(P_LEVELS, G)),
        "band": band,
        "band_factor": oversample_factor(1 - band),
    }
```

区域里每行不超过 91 列（汉字按两列算），1280 下代码框不横向滚动。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-gym/test_difficulty_curriculum.py`
Expected：`29 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-gym/test_difficulty_curriculum.py`（在仓库根目录跑，CI 版本的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`29 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/rl-gym/test_difficulty_curriculum.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/rl-gym/difficulty_curriculum.py .superpowers/sdd/10c-logs/difficulty_curriculum.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. `return p**G + (1 - p) ** G  # @hl:zero` 改成 `return p**G  # @hl:zero`（只算全对）：`19 failed`
2. `return p**G + (1 - p) ** G  # @hl:zero` 改成 `return (1 - p) ** G  # @hl:zero`（只算全错）：`19 failed`
3. `return p * (1 - p) * (G - 1) / G  # @hl:signal` 改成 `return p * (1 - p)  # @hl:signal`（方差的期望里没有 (G − 1)/G）：`17 failed`
4. `return 1 / (1 - z)  # @hl:over` 改成 `return 1 / z  # @hl:over`（除以零优势的概率）：`19 failed`
5. `    if not 0 <= z < 1:` 改成 `    if not 0 <= z <= 1:`（每组都零优势时不报错）：`1 failed`
6. `return math.ceil(B * oversample_factor(z) - 1e-9)  # @hl:over` 改成 `return round(B * oversample_factor(z))  # @hl:over`（四舍五入，不向上取整）：`7 failed`
7. `return math.ceil(B * oversample_factor(z) - 1e-9)  # @hl:over` 改成 `return math.ceil(B * oversample_factor(z))  # @hl:over`（没有容差，浮点误差多发一组）：`1 failed`
8. `    return lo - 1e-12 <= rate <= hi + 1e-12` 改成 `    return lo < rate < hi`（窗口的两端不算）：`2 failed`
9. `    inside = (c / G >= lo - 1e-12) & (c / G <= hi + 1e-12)` 改成 `    inside = (c / G > lo + 1e-12) & (c / G < hi - 1e-12)`（留下的概率不算两端）：`1 failed`
10. 删掉 `np.array([math.comb(G, k) for k in c]) * `（二项分布少了组合数）：`17 failed`
11. `        self.a[task] += successes` 改成 `        self.a[task] += successes + 1`（α 多加 1）：`2 failed`
12. `        self.b[task] += G - successes` 改成 `        self.b[task] += successes`（失败数加成了成功数）：`2 failed`
13. `        return 1 - beta_moment(self.a, self.b, G) - beta_moment(self.b, self.a, G)` 改成 `        return 1 - beta_moment(self.a, self.b, G)`（只减全对的概率）：`1 failed`
14. `    j = np.arange(G)` 改成 `    j = np.arange(1, G + 1)`（乘积从 j = 1 开始）：`2 failed`
15. `np.lexsort((np.arange(len(score)), -score))` 改成 `np.lexsort((-np.arange(len(score)), -score))`（一样高时取编号大的）：`1 failed`
16. `    if not isinstance(G, (int, np.integer)) or isinstance(G, bool) or G < 1:` 改成 `    if G < 1:`（G 是小数或 True 也放过）：`2 failed`
17. `        "band_factor": oversample_factor(1 - band),` 改成 `        "band_factor": oversample_factor(zero),`（平衡过滤的倍数用了零优势的比例）：`10 failed`
18. `        if not 0 <= successes <= G:` 改成 `        if not 0 <= successes:`（对的个数超过 G 也放过）：`1 failed`


第 1、2 条是 $P_0$ 只算一边，第 4 条是过采样除错了概率，第 6、7 条是取整，第 8、9 条是窗口的两端，第 11、12 条是 Beta 后验的更新多加 1 或把失败数记成成功数，第 15 条是选题时一样高的取了编号大的。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/difficulty-curriculum.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/difficulty-curriculum/';
const TITLE = '「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  zero: ['return p**G + (1 - p) ** G'],
  signal: ['return p * (1 - p) * (G - 1) / G'],
  over: ['return 1 / (1 - z)', 'return math.ceil(B * oversample_factor(z) - 1e-9)'],
  filter: ['return (pmf * inside).sum(axis=-1)'],
} as const;
/** 每个 key 在图里挂了几个元素：zero 是曲线、图例两处、11 段柱子和一行读数；over 是两行读数 */
const IN_FIG = { zero: 15, signal: 3, over: 2, filter: 1 } as const;
const S = { pool: '题库', g: '每题的回答数 G' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['zero', 'factor', 'fill', 'send', 'var', 'band', 'band-factor'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

test('the uniform pool with G = 8 starts at 0.305 flat groups, and both sliders move the readouts and the bars', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.dcx');
  await expect(box).toHaveAttribute('data-pool', 'uniform');
  await expect(box).toHaveAttribute('data-g', '8');
  await expect(slider(fig, 'pool')).toHaveAttribute('aria-valuetext', '均匀');
  await expect(slider(fig, 'g')).toHaveAttribute('aria-valuetext', '8');
  await expect(fig.locator('.dcx__bar')).toHaveCount(11);
  await expect(fig.locator('[data-v="zero"]')).toHaveText('0.305');
  expect(await reads(fig)).toEqual(['0.305', '1.44', '23.02 组', '24 组', '0.131', '0.505', '1.98']);
  await expect(fig.locator('.dcx__name').first()).toHaveText('P₀：一组 8 个全对或全错的概率');

  await slider(fig, 'pool').press('Home');
  await expect(box).toHaveAttribute('data-pool', 'hard');
  await expect(slider(fig, 'pool')).toHaveAttribute('aria-valuetext', '偏难');
  expect(await reads(fig)).toEqual(['0.421', '1.73', '27.63 组', '28 组', '0.108', '0.414', '2.42']);
  // p = 0 的 33 道题整根柱子都是全错
  await expect(fig.locator('.dcx__bar[data-k="0"]')).toHaveAttribute('data-n', '33');
  await expect(fig.locator('.dcx__bar[data-k="0"]')).toHaveAttribute('data-zero', '33.00');
  await slider(fig, 'g').press('Home');
  await expect(box).toHaveAttribute('data-g', '2');
  await expect(slider(fig, 'g')).toHaveAttribute('aria-valuetext', '2');
  expect(await reads(fig)).toEqual(['0.752', '4.04', '64.56 组', '65 组', '0.062', '0.248', '4.04']);
  await expect(fig.locator('.dcx__name').first()).toHaveText('P₀：一组 2 个全对或全错的概率');
  await slider(fig, 'g').press('End');
  await expect(box).toHaveAttribute('data-g', '32');
  await expect(slider(fig, 'g')).toHaveAttribute('aria-valuetext', '32');
  expect(await reads(fig)).toEqual(['0.315', '1.46', '23.36 组', '24 组', '0.120', '0.424', '2.36']);
  await expect(fig.locator('.dcx__bar[data-k="5"]')).toHaveAttribute('data-zero', '0.00');

  await slider(fig, 'pool').press('End');
  await expect(box).toHaveAttribute('data-pool', 'easy');
  await expect(slider(fig, 'pool')).toHaveAttribute('aria-valuetext', '偏易');
  expect(await reads(fig)).toEqual(['0.381', '1.61', '25.83 组', '26 组', '0.098', '0.312', '3.20']);
  await expect(fig.locator('.dcx__bar[data-k="10"]')).toHaveAttribute('data-n', '40');
  await slider(fig, 'g').press('ArrowLeft');
  await slider(fig, 'g').press('ArrowLeft');
  await expect(slider(fig, 'g')).toHaveAttribute('aria-valuetext', '8');
  expect(await reads(fig)).toEqual(['0.505', '2.02', '32.31 组', '33 组', '0.089', '0.323', '3.10']);
  expect(errors).toEqual([]);
});

test('each linked line lights its curve, bars and readouts, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['zero', 'signal', 'over', 'filter'] as const) {
    const fig = await open(page);
    const lines = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(lines, key).toHaveCount(LINES[key].length);
    for (const [i, text] of LINES[key].entries()) await expect(lines.nth(i), key).toContainText(text);
    await lines.first().scrollIntoViewIfNeeded();
    await point(lines.first().locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key] + LINES[key].length);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key]);
  }
  const fig = await open(page);
  const bar = fig.locator('.dcx__bar[data-k="1"] .dcx__zero');
  await bar.scrollIntoViewIfNeeded();
  await point(bar, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.zero[0]);
  await expect(page.locator('[data-hl-on]')).toHaveCount(IN_FIG.zero + 1);
  const row = fig.locator('.dcx__row[data-hl="filter"]');
  await point(row, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.filter[0]);
  // 柱子的下段不挂 key
  await expect(fig.locator('.dcx__mix[data-hl]')).toHaveCount(0);
});

test('the code is the formulas, the filter and the Beta posterior, and the page has five questions with one 对比 and one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/difficulty_curriculum.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def zero_adv_prob(p, G):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="计算"]')).toHaveCount(2);
  const article = page.locator('.article');
  await expect(article).toContainText('「baseline、优势与方差缩减」那一页');
  await expect(article).toContainText('「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」那一页');
  await expect(article).toContainText('「环境规模化：真实仓库、合成环境与自动出题」那一页');
  await expect(article).toContainText('「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页');
});

test('flat parts take the warning colour, mixed parts the accent colour, and the p(1 − p) curve is dashed, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeDasharray') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const bar = fig.locator('.dcx__bar[data-k="2"]');
  expect(await style(bar.locator('.dcx__zero'), 'fill')).toBe(await tokenColor(page, '--warn'));
  expect(await style(bar.locator('.dcx__mix'), 'fill')).toBe(await tokenColor(page, '--accent'));
  const zero = fig.locator('.dcx__curve--zero .dcx__line');
  const signal = fig.locator('.dcx__curve--signal .dcx__line');
  expect(await style(zero, 'stroke')).toBe(await tokenColor(page, '--warn'));
  expect(await style(signal, 'stroke')).toBe(await tokenColor(page, '--accent'));
  expect(await style(zero, 'strokeDasharray')).toBe('none');
  expect(await style(signal, 'strokeDasharray')).not.toBe('none');
  // 透明的粗线接指针
  expect(await style(fig.locator('.dcx__curve--zero .dcx__hit'), 'stroke')).toBe('rgba(0, 0, 0, 0)');
});

/** 出了画板的字，和两行图例里相互压住的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.dcx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    for (const t of svg.querySelectorAll<SVGTextElement>('text')) {
      const b = t.getBBox();
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
    }
    const keys = [...svg.querySelectorAll<SVGGElement>('.dcx__key')].map((g) => g.getBBox());
    for (let i = 0; i < keys.length; i++)
      for (let j = i + 1; j < keys.length; j++) {
        const a = keys[i];
        const b = keys[j];
        if (a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height) out.push(`图例 ${i} 和 ${j}`);
      }
    return out;
  });
}

test('the figure fits, and the labels stay on the board for every pool at both ends of G', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.dcx');
  for (const pk of ['Home', 'End'] as const) {
    await slider(fig, 'pool').press(pk);
    for (const gk of ['Home', 'End'] as const) {
      await slider(fig, 'g').press(gk);
      await expect(box).toHaveAttribute('data-g', gk === 'Home' ? '2' : '32');
      expect(await stray(fig), `${pk} ${gk}`).toEqual([]);
    }
  }
  await expectFiguresFit(page);
});

test('four pages point here, three list it as related, and difficulty-curriculum is the eighth page of rl-gym', async ({ page }) => {
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['env-scaling', 'rl-reasoning-boundary', 'rl-scaling']);
  for (const p of ['rl-gym/env-scaling/', 'alignment-rl/rl-scaling/', 'alignment-rl/grpo-variants/', 'reasoning/rl-reasoning-boundary/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
  }
  for (const p of ['rl-gym/env-scaling/', 'alignment-rl/rl-scaling/', 'reasoning/rl-reasoning-boundary/']) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="rl-gym/difficulty-curriculum/"]'), p).toHaveCount(1);
  }
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping', 'code-env-hacking', 'tool-use-rl', 'multi-turn-credit', 'env-scaling', 'difficulty-curriculum']);
  await expect(page.locator('article[data-topic="difficulty-curriculum"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 1 的结构数：`zero` 是两条曲线里的一条、它的图例、11 段柱子的上段、柱状图的图例和一行读数，共 15 个，加上代码一行；`signal` 是曲线、图例和一行读数 3 个；`over` 是两行读数，代码两行；`filter` 是一行读数。两个滑块在初值和两端都断言 `aria-valuetext`。「放得下」那条在题库和 $G$ 的两端用 `getBBox` 查文字不出画板（左右留 1.5、上下留 0.5：字的高度含上下伸部，各平台不同），两行图例不相互压住。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改四页之前跑。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/difficulty-curriculum.spec.ts`
Expected：`95 page(s) built`；`12 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-gym/difficulty-curriculum.mdx`：

```mdx
---
title: 难度筛选与课程：通过率、零优势组与 rollout 分配
module: rl-gym
order: 8
summary: 奖励只有 0 和 1、一组采 G 个回答时，通过率是 p 的题有 p 的 G 次方加 1 − p 的 G 次方的概率全对或全错，这一组的优势全是 0。组内 reward 的方差正比于 p(1 − p)，中等难度的题信号最多。做法有三类：训练前按通过率筛题，训练中按这一组的结果过滤（DAPO 的 Dynamic Sampling、平衡过滤），按难度安排顺序和比例的课程；每题采多少条也可以不一样。过滤要多采：零优势的组占 z 时，平均每得到一个有效组要采 1/(1 − z) 组
keyPoints:
  - '奖励只有 0 和 1，同一道题的 $G$ 个回答独立、答对的概率都是 $p$ 时，一组全对或全错的概率是 $P_0 = p^G + (1-p)^G$。这时组内 reward 都一样，减去组内平均以后优势全是 0，这一组没有来自奖励的梯度。$G = 8$、$p = 0.9$ 时 $P_0 \approx 0.43$；$G$ 越大，$0 < p < 1$ 的题越少出现零优势组，$p = 0$ 和 $p = 1$ 的题永远是 1'
  - '组内 reward 除以 $G$ 的样本方差的期望是 $p(1-p)(G-1)/G$，在 $p = 1/2$ 最大。2504.03380 的命题 3.1：带 KL 正则的目标、奖励只有 0 和 1 时，初始策略和最优策略之间的反向 KL 不小于 $p(1-p)/(2\beta^2)$（$\beta$ 是 KL 系数，二阶近似），摘要把它说成期望策略改进的下界由成功概率的方差决定，所以选中等难度的题'
  - '训练中按这一组的结果过滤：DAPO 的 Dynamic Sampling 去掉全对、全错的组，继续采样补满 batch；ScaleRL 只去掉、不补；2504.03380 的平衡过滤只留组内通过率在窗口里的题，换掉的题异步地补上。代价是多采：零优势的组占 $z$ 时，平均每得到一个有效组要采 $1/(1-z)$ 组，凑满 $B$ 个平均要采 $B/(1-z)$ 组'
  - '训练前筛题：`Skywork-OR1` 对每道数学题采 16 次，去掉全对和全错的；Kimi k1.5 用 SFT 模型采 10 次的通过率当难度。课程：Kimi k1.5 按数据自带的难度标签由易到难，再按 $1 - s$ 的比例多采成功率 $s$ 低的题；ScaleRL 把历史通过率不低于 0.9 的题从之后的 epoch 里去掉。难度是相对于当前策略的，会随训练变'
  - '每题采多少条也可以不一样：Pilot-Commit（2605.26606）先用一部分预算试采，跳过太容易的、推迟太难的，剩下的 rollout 给信息量高的题；`HORA`（2605.07114）给每题一个通过率的 Beta 后验，按「再加的 rollout 里有一条以上答对」的后验概率分配，摘要说 Pass@1 持平、Pass@K 更好'
stats:
  - { value: "0.43", label: "G = 8、p = 0.9 时一组全对或全错的概率：0.9 的 8 次方加 0.1 的 8 次方" }
  - { value: "42 → 50", label: "DAPO 表 1：加上 Dynamic Sampling 以后 AIME 2024 的 avg@32，Qwen2.5-32B 底座" }
  - { value: "3.3 → 13.3", label: "2504.03380 表 1：Qwen2.5-3B 的 AIME，普通 GRPO 对平衡过滤（0.1 < p < 0.9）" }
questions:
  - id: curriculum-zero-adv
    type: 计算
    q: 奖励只有 0 和 1，一道题的通过率是 $p$，一组采 $G$ 个回答。这一组全对或全错的概率是多少？$G = 8$、$p = 0.9$ 时是多少？加大 $G$ 能不能消掉零优势的组？
    a: |
      - **概率。** 同一道题的 $G$ 个回答是独立地从同一个策略采的，每个答对的概率都是这道题的通过率 $p$。全对的概率是 $p^G$，全错是 $(1-p)^G$，两者互斥：

        $$
        P_0 = p^G + (1-p)^G
        $$

        这时组内 reward 都一样，减去组内平均以后优势全是 0（GRPO 再除以标准差时是 0 除以 0，实现里分母加一个小常数，结果还是 0），这一组没有来自奖励的梯度，KL 一类的正则项还在。
      - **数。** $G = 8$、$p = 0.9$：$0.9^8 \approx 0.430$，$0.1^8 = 10^{-8}$，$P_0 \approx 0.43$，将近一半的组白采。$p = 0.5$ 时只有 $2/256 \approx 0.008$。$P_0$ 对 $p = 1/2$ 对称，在那里最小。
      - **加大 $G$。** $0 < p < 1$ 的题，$P_0$ 随 $G$ 指数下降：$p = 0.9$ 时 $G = 16$ 是 0.185，$G = 32$ 是 0.034。$p = 0$ 和 $p = 1$ 的题 $G$ 再大也是 1：采不出一条对的（或错的）。本页「图示」一节偏难的题库有 33 道 $p = 0$、1 道 $p = 1$，$G = 32$ 时零优势组的比例是 0.315，降不到这两档占的 $34/110 \approx 0.309$ 以下；每题的 rollout 却是 $G$ 条。这类题要另想办法，比如给提示、拆成小题，或换成容易一点的版本；RL 能不能让模型学会原来采不到的解法，见「RL 能否扩展推理能力：pass@k 之争」那一页。
      - **假设在哪。** 给定这道题，回答独立、答对的概率相同，这一点是成立的；不知道的是 $p$ 本身，只能用组里对的条数 $c$ 估，$\hat p = c/G$（「RLVR：可验证奖励的 RL」那一页写成 $k/G$）。把整个题库的 $P_0$ 加起来时，还要知道题库里通过率的分布。
  - id: curriculum-mid
    type: 概念
    q: 为什么说中等难度的题对 RL 最有用？2504.03380 的结论在什么条件下成立？
    a: |
      - **组内的信号。** 一组里对 $c$ 个，$\hat p = c/G$。对的回答优势是 $1 - \hat p$，错的是 $-\hat p$，组内优势的平方和是 $G\hat p(1 - \hat p)$；除以 $G$ 的样本方差 $\hat p(1-\hat p)$ 的期望是 $p(1-p)(G-1)/G$（本页「推导」一节），$p = 1/2$ 时最大，$p = 0$ 或 $1$ 时是 0。不除以标准差时（Dr. GRPO 的做法），中等难度的组优势的分量最大；除以标准差时，每组的优势被拉到同一个尺度，难题上少数答对的回答拿到很大的优势（见「RLVR：可验证奖励的 RL」那一页）。
      - **2504.03380 的结论。** 目标是期望奖励减去 $\beta$ 倍的 KL（$\beta$ 是 KL 系数，最优策略有闭式解），奖励只有 0 和 1。命题 3.1 说，初始策略和最优策略之间的反向 KL 不小于 $p(1-p)/(2\beta^2)$，$p = 1/2$ 时最大；$p$ 是 0 或 1 时 KL 是 0，初始策略在这道题上已经是最优的，没有可学的。这是在 $1/\beta \ll 1$ 下做二阶 Taylor 展开、丢掉 $O(1/\beta^3)$ 的项得到的（附录 C），不针对某个算法；GRPO 只在注 3.2 里出现：$p$ 是 0 或 1 时它的优势全是 0。摘要把结论说成「期望策略改进的下界由任务成功概率的方差决定」。
      - **由此怎么做。** 平衡过滤只留组内通过率在中间的题：$\hat p$ 用训练时同一组的 $G = 16$ 个回答算，不在窗口里的题换掉，异步地补满 16 道（§1、算法 1）。窗口扫了 $(0.1, 0.9)$ 到 $(0.4, 0.6)$，`Qwen2.5-3B` 平均分最高的是 $(0.3, 0.7)$，`Qwen2.5-7B` 也用它；窗口太窄（$0.4 < p < 0.6$）时，论文说要多采很多 rollout 才凑得满 batch，总的训练时间更长（§6.2）。
      - **数怎么读。** 摘要的「最多 +12%」是 `Qwen2.5-7B` 在 `AMC` 上相对 SFT 的起点高 12.1 个点（47.0 对 34.9，表 2），相对普通 GRPO 是 4.8 个点。相对普通 GRPO 提升最大的是 3B 的 AIME，3.3 到 13.3（表 1，$0.1 < p < 0.9$）。摘要的「步数不到一半」是 3B、$0.4 < p < 0.6$ 时验证集上的总 reward 超过普通 GRPO 的最高值所用的步数（图 3a），不是 benchmark 的准确率。
      - **中等是相对当前策略的。** 训练中 $p$ 在变，一开始中等的题可能变成全对，所以 $\hat p$ 要在线估；太难的题一直采不到对的，见「RL 能否扩展推理能力：pass@k 之争」那一页。
  - id: curriculum-compare
    type: 对比
    q: 对照本页「图示」一节，训练前按通过率筛题、训练中按这一组的结果过滤、按难度安排的课程，各自怎样估难度、什么时候起作用、代价在哪？
    a: |
      - **训练前筛题。** 用某个模型对每道题采 $n$ 次，去掉全对、全错的题。`Skywork-OR1` 对数学题采 16 次、代码题 8 次，温度 1.0，去掉 0/N 和 N/N 的题；`R1-Distill-Qwen-7B` 的数学题去掉了 21.4%（全错）和 32.4%（全对），剩 46.2%（§6.2）。Kimi k1.5 用 SFT 模型对每题采 10 次的通过率当难度的代理（§2.1）。只做一次、便宜；但 $n$ 小时估得粗：$p = 0.1$ 的题采 16 次全错的概率是 $0.9^{16} \approx 0.185$，近五分之一会被当成做不出的题去掉。难度也会随训练变。
      - **训练中过滤。** 用训练时这一组的 $G$ 个回答判断：DAPO 的 Dynamic Sampling 去掉全对、全错的组，继续采样补满 batch（§3.2 式 11）；ScaleRL 的 zero-variance filtering 只去掉、不补（§3.2）；2504.03380 只留组内通过率在窗口里的题。估的是当前策略，不另外采样；代价是多采，图里均匀的题库、$G = 8$ 时零优势的组占 0.305，过采样倍数 1.44，平衡过滤 $[0.2, 0.8]$ 只留 0.505，倍数 1.98。过滤只能扔掉没信号的组，造不出信号：$p = 0$ 的题一直被扔。Dynamic Sampling 的效果和替代做法见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页。
      - **课程。** 按难度安排顺序或比例。Kimi k1.5 按数据自带的年级和难度标签由易到难（初始模型做很难的题时很少采到对的），再跟踪每题的成功率 $s$，按 $1 - s$ 的比例采样（§2.3.4）。ScaleRL 记下每题的历史通过率，不低于 0.9 的题从之后的 epoch 里永久去掉（No-Positive-Resampling，§3.2，借自 `POLARIS`）。估计跨步累积，不另外花 rollout；但历史通过率会过时，数据的难度标签也不一定是当前模型的难度。
      - **按历史挑题。** Prompt Replay（2603.21177，2 位作者）只复用题目、不复用轨迹，保持 on-policy：每步把通过率在 $[0.25, 0.75]$ 里的题放进缓冲区，越接近 0.5 越优先，和新题混着组成 batch，冷却步数和最多复用次数控制激进的程度（§4.1）。摘要说零方差的题少了、优势的平均绝对值大了、初期准确率涨得快，但之后停住、和基线收敛到一起，作者说用的配置太激进。`HIVE`（2603.25184）在 rollout 之前挑题：先按历史的 reward 粗选，再用 prompt 的熵当实时的代理，去掉已经过时的题（arXiv 摘要页）。
      - **在图上看。** 偏难、偏易的题库 $G = 8$ 时零优势的组占 0.421、0.505，大部分来自 $p = 0$ 和 $p = 1$ 两档：这两档 $G$ 再大也去不掉，要靠训练前筛掉或课程避开；中间几档的零优势组随 $G$ 变大而消失。
      - **一起用。** `Skywork-OR1` 三样都做：训练前去掉全对、全错的题，每个阶段开始时去掉上一阶段全对的题，训练中只留优势不是 0 的组（§3.1）。

      **追问：用几次采样估出来的通过率靠得住吗？** 2026 年的 2609.40115（4 位作者，只看了摘要）说，难度标签是用有限次采样估的，用来研究「学不会的题」的那批题比预想的难复现；把几个种子的估计合起来，会改变选中哪些题，不只是降低噪声。2026 年的 ThinkPrior（2609.09075，3 位作者，只看了摘要）说，均匀采样时一次训练有 39% 的 rollout 花在零优势的组上；它在第一次 rollout 之前用一个外部的锚做一遍离线评测，用 verifier 判出的通过率初始化每题的 Beta 后验，之后用训练中的结果更新。摘要说，用 `Qwen2.5-Math-7B` 跑 16 个种子，早期的零优势组少了一半以上，到第 30 步浪费的 rollout 少了近五分之一，最终准确率看不出差别；在这个 250 题的题库上，固定预算下这是重新分配，不是净节省。

      **追问：多领域 RL 怎样定配比？** 2026 年的 `TAC`（2606.25178，6 位作者，只看了摘要）把课程放在领域一级，在线地决定每个领域采多少，优先那些更新对别的领域也有帮助的领域；摘要说在六个领域的推理题上，`Qwen3-1.7B` 和 `Llama3.2-3B` 的宏平均准确率都最好，比只看可学习性的 bandit 最多高 2.8 个点。
  - id: curriculum-oversample
    type: 计算
    q: 题库里零优势的组占 $z$，Dynamic Sampling 要凑满 $B$ 个有效组，平均要采多少组？本页「图示」一节均匀的题库、$G = 8$、$B = 16$ 时是多少？
    a: |
      - **几何分布。** 从题库里随机抽一道题、采一组，这一组有效（有对有错）的概率是 $1 - z$，$z$ 是 $P_0$ 对题库里各题的平均。得到一个有效组要采的组数服从几何分布，期望是

        $$
        \sum_{m \ge 1} m\, z^{m-1}(1 - z) = \frac{1}{1 - z}
        $$

        这就是本页的过采样倍数。凑满 $B$ 个有效组，平均要采 $B/(1-z)$ 组。
      - **数。** 均匀的题库、$G = 8$：$z = 0.305$，倍数 1.44，平均采 23.02 组。一轮一次发出去时按整组向上取整，发 24 组；这只是期望够：有效的组数上下波动，不够时还要补。偏难的题库、$G = 2$：$z = 0.752$，倍数 4.04，平均采 64.56 组。
      - **算的是组。** 扔掉的组也要完整地生成、判分。DAPO 认为这不一定拖慢训练：同步、不流水化的生成里，时间主要花在长尾的样本上（§3.2），而且达到同样效果所需的训练步数下降（§4.2）。窗口越窄扔得越多：图里平衡过滤 $[0.2, 0.8]$ 在均匀的题库、$G = 8$ 时只留 0.505，倍数 1.98。
      - **会随训练变大。** 训练往后，全对的题越来越多（DAPO 的图 3b），$z$ 变大，倍数跟着变大；所以常和训练前筛题、课程一起用。Dynamic Sampling 的效果和替代做法见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页。

      **追问：过采样太贵时还有什么办法？** 2026 年的 `SARA`（2607.26253，4 位作者，只看了摘要）说，一组有没有效常常在头几条 rollout 就看得出来：它给每题的通过率一个 Beta 后验，用一个闭式的预测量判断一组有没有效，按两个阈值（序贯检验的做法）留下有效的组、试几条以后放弃饱和的组，省下的预算给新题，不另外花预测用的 rollout。摘要说在数学推理和规划任务上，用 1.5B、3B 的模型、单张 GPU，`SARA` 和摘要里叫 `DPS` 的做法准确率持平，都低于 `DS`（按摘要的上下文是 Dynamic Sampling），rollout 比 `DS` 省 22%；两者合用准确率最好，略高于 `DS`，rollout 省 67%。2026 年的 `CARAT`（2612.05757，4 位作者，只看了摘要）说，按条数计价忽略了失败的推理常常比成功的长 2 到 3 倍；它按生成的 token 计价，用组内的对比 $c(G-c)/G$ 衡量一组的信息量（$G$ 条里对 $c$ 条，也就是 $G\hat p(1-\hat p)$），分几波分配 rollout。摘要说在 4 个 1.5B 到 7B 的模型、6 个数学 benchmark 上，比 GRPO 平均高 5.0 到 6.1 个点，同样算力下比 2026 年最强的两个基线（`VIGOR`、`DUET`）高 1.6 到 2.1 个点。
  - id: curriculum-code
    type: 手撕
    q: 手撕：实现零优势组的概率、过采样倍数和平衡过滤；再给每道题维护一个通过率的 Beta 后验，按「下一组有对有错」的后验概率选题。
    a: |
      见本页「手撕」一节。要点：

      - `zero_adv_prob(p, G)` 是 $p^G + (1-p)^G$，$G$ 不是正整数时报错，$G = 1$ 时永远是 1；`expected_group_var` 是 $p(1-p)(G-1)/G$。
      - `oversample_factor(z)` 是 $1/(1-z)$，每组都零优势（$z = 1$）时报错；`groups_to_send` 向上取整到整组，取整前减一个很小的容差：$1 - 0.9$ 在浮点数里比 0.1 小一点，$16/(1 - 0.9)$ 算出来比 160 大一点，直接取整会多发一组。
      - `balanced_filter` 两端都算在窗口里：$G = 10$ 时对 2 个和 8 个的组都留下，窗口取 $(0, 1)$ 就是 Dynamic Sampling。2504.03380 的算法 1 和附录 B 的式 25 是两端都算，表 1、表 2 写成严格不等号。
      - `BetaPassRate.update` 在对了 $c$ 个、错了 $G - c$ 个以后把后验从 $\mathrm{Beta}(a, b)$ 变成 $\mathrm{Beta}(a + c,\, b + G - c)$；`mixed_prob` 用 $\mathbb{E}[p^G] = \prod_{j<G} (a + j)/(a + b + j)$ 算后验下一组有对有错的概率 $1 - \mathbb{E}[p^G] - \mathbb{E}[(1-p)^G]$；`select` 取它最高的几道，一样高时取编号小的。
      - 没见过的题（$\mathrm{Beta}(1, 1)$）$G = 8$ 时是 $7/9 \approx 0.778$，见过 4 对 4 错的题（$\mathrm{Beta}(5, 5)$）是 0.959：两者的均值都是 $1/2$，前者的后验宽，全对、全错的可能都算进去了。只看均值离 $1/2$ 多近的话分不出这两道题。
      - `HORA`（2605.07114）也用 $\mathrm{Beta}(1, 1)$ 的先验：先每题采 $G_0 = 8$ 条，按「再加的 rollout 里有一条以上答对」的后验概率把剩下的 rollout 分给各题（§3.2，$G = 32$）。按后验采样的思路（Thompson sampling）见「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」那一页。
related: [env-scaling, rl-scaling, rl-reasoning-boundary]
papers:
  - { title: "Kimi k1.5: Scaling Reinforcement Learning with LLMs", arxiv: "2501.12599", year: 2025 }
  - { title: "DAPO: An Open-Source LLM Reinforcement Learning System at Scale", arxiv: "2503.14476", year: 2025 }
  - { title: "Online Difficulty Filtering for Reasoning Oriented Reinforcement Learning", arxiv: "2504.03380", year: 2025 }
  - { title: "Skywork Open Reasoner 1 Technical Report", arxiv: "2505.22312", year: 2025 }
  - { title: "The Art of Scaling Reinforcement Learning Compute for LLMs", arxiv: "2510.13786", year: 2025 }
  - { title: "Prompt replay: speeding up grpo with on-policy reuse of high-signal prompts", arxiv: "2603.21177", year: 2026 }
  - { title: "Train at Moving Edge: Online-Verified Prompt Selection for Efficient RL Training of Large Reasoning Model", arxiv: "2603.25184", year: 2026 }
  - { title: "Where to Spend Rollouts: Hit-Utility Optimal Rollout Allocation for Group-Based RLVR", arxiv: "2605.07114", year: 2026 }
  - { title: "Spend Your Rollouts Where It Counts: Rollout Allocation for Group-Based RL Post-Training", arxiv: "2605.26606", year: 2026 }
  - { title: "Transferability for General Reasoning: An Automated Curriculum for Multi-Domain RLVR", arxiv: "2606.25178", year: 2026 }
  - { title: "Early Verdicts, Better Budgets: Sequential Adaptive Rollout Allocation for Compute-Efficient RLVR", arxiv: "2607.26253", year: 2026 }
  - { title: "ThinkPrior: Zero-Rollout Difficulty Priors for Cold-Start Prompt Selection in RLVR", arxiv: "2609.09075", year: 2026 }
  - { title: "Unlearnable, or Unmeasured? On the Reliability of Difficulty Labels in RLVR", arxiv: "2609.40115", year: 2026 }
  - { title: "CARAT: Contrast-Aware Token-Normalized Rollout Allocation for Efficient Group-Relative Policy Optimization", arxiv: "2612.05757", year: 2026 }
reviewed: false
updated: 2026-12-18
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import CurriculumExplorer from '@/components/viz/CurriculumExplorer';

## 直觉

GRPO 一类的做法对一道题采一组 $G$ 个回答，用组内的平均 reward 当 baseline（见「baseline、优势与方差缩减」那一页）。奖励只有 0 和 1 时，一组全对或全错，减去平均以后优势全是 0，这一组的 rollout 白采了。题太容易（通过率 $p$ 接近 1）或太难（接近 0）时这种组最多；训练往后，模型做对的题越来越多，全对的组跟着变多。

反过来，$p$ 在 $1/2$ 附近的题，一组里有对有错，组内 reward 的方差最大，信号最多。所以要知道每道题对当前模型有多难，把 rollout 花在中等难度的题上。

<mark>做法有三类：训练前按通过率筛题，训练中按这一组的结果过滤（DAPO 的 Dynamic Sampling、平衡过滤），按难度安排顺序和比例的课程；每题采多少条也可以不一样。过滤不造信号，只是不让 batch 浪费在零优势的组上，代价是多采：零优势的组占 $z$ 时，平均每得到一个有效组要采 $1/(1-z)$ 组。</mark>

环境那一侧也在卡难度，自动出题时只留解题者答对次数在中间的题，见「环境规模化：真实仓库、合成环境与自动出题」那一页。

## 图示

<CurriculumExplorer client:visible />

三个题库各 110 道题，按当前模型的通过率 $p$ 分成 0、0.1、…、1 共 11 档。上面两条曲线是一组全对或全错的概率 $P_0 = p^G + (1-p)^G$（警示色，跟着 $G$ 变）和 $p(1-p)$（主色虚线）；下面每档一根柱子，高度是这一档的题数，下段是期望里一组有对有错的题数，上段是全对或全错的题数。读数都是按题数加权的精确期望：零优势组的比例 $z$；过采样倍数 $1/(1-z)$，即平均每得到一个有效组要采的组数；凑满 16 个有效组平均要采的组数和一轮一次发的组数（向上取整到整组）；组内 reward 除以 $G$ 的样本方差的期望；平衡过滤（组内通过率 $c/G$ 在 $[0.2, 0.8]$ 里的组留下，两端都算，$c$ 是组里对的条数）留下的比例和它的过采样倍数。电脑上把鼠标移到曲线、柱子上段或某一行读数上（手机上点一下），对应的曲线、柱子、读数和「手撕」里算它的那一行一起高亮。

示意：题库是本页编的，同一档的题通过率都按这一档的 $p$ 算，没有算训练中 $p$ 的变化。

## 推导

**记号。** 一道题的通过率 $p$ 是当前策略答对它的概率；一组 $G$ 个回答里对 $c$ 个，$\hat p = c/G$。$P_0$ 和 $p(1-p)(G-1)/G$ 和「环境规模化：真实仓库、合成环境与自动出题」那一页「推导」一节的一样。

**零优势的组。** 回答相互独立、答对的概率都是 $p$，$c$ 服从二项分布，全对、全错的概率相加：

$$
P_0 = p^G + (1-p)^G
$$

$G = 8$ 时 $p = 0.9$ 是 0.430，$p = 0.5$ 是 0.008。

**组内 reward 的方差。** 奖励只有 0 和 1，组内平均是 $\hat p$，除以 $G$ 的样本方差是 $\hat p(1-\hat p)$。由 $\mathbb{E}[\hat p] = p$、$\mathrm{Var}(\hat p) = p(1-p)/G$：

$$
\begin{aligned}
\mathbb{E}[\hat p(1 - \hat p)] &= p - \mathrm{Var}(\hat p) - p^2 \\
&= \frac{p(1-p)(G-1)}{G}
\end{aligned}
$$

$G$ 固定时它正比于 $p(1-p)$，$p = 1/2$ 时最大。

**题库的平均和过采样。** 题库里第 $i$ 档的题占 $w_i$、通过率 $p_i$，随机抽一道题，这一组零优势的概率是 $z = \sum_i w_i P_0(p_i)$。均匀的题库、$G = 2$ 时 $P_0 = 1 - 2p(1-p)$，11 档的 $p(1-p)$ 平均是 0.15，$z = 0.7$。每采一组有效的概率是 $1 - z$，得到一个有效组平均要采 $1/(1-z)$ 组，凑满 $B$ 个平均要采

$$
\frac{B}{1 - z}
$$

组（负二项分布的期望）。$z = 0.7$、$B = 16$ 时是 $160/3 \approx 53.33$，一轮一次发就发 54 组。

**平衡过滤。** 组内通过率 $c/G$ 在 $[\ell, h]$ 里（两端都算）的组留下，一道题留下的概率是

$$
K(p) = \sum_{\ell \le c/G \le h} \binom{G}{c} p^c (1-p)^{G-c}
$$

$\ell = 0.2$、$h = 0.8$ 时：$G = 2$、$4$ 的 $c/G$ 只能是 0、$1/4$、$1/2$ 这样的值，留下的正好是有对有错的组；$G = 8$ 时对 1 个和 7 个的组（0.125、0.875）也被扔掉。$c/G$ 能取的值随 $G$ 变，留下的比例不随 $G$ 单调变化：图里均匀的题库 $G = 4, 8, 16, 32$ 时是 0.539、0.505、0.481、0.523。

**Beta 后验。** 先验 $\mathrm{Beta}(a, b)$，一组对 $c$ 个、错 $G - c$ 个以后，后验是 $\mathrm{Beta}(a + c,\, b + G - c)$。后验下 $p^G$ 的期望（两个 Beta 函数的比）是

$$
\mathbb{E}[p^G] = \prod_{j=0}^{G-1} \frac{a + j}{a + b + j}
$$

$(1-p)^G$ 把 $a$、$b$ 对调。下一组有对有错的后验概率是 $1 - \mathbb{E}[p^G] - \mathbb{E}[(1-p)^G]$；$\mathrm{Beta}(1, 1)$、$G = 8$ 时 $\mathbb{E}[p^8] = 1/9$，这个概率是 $7/9$。

<Callout type="warn">
$P_0 = p^G + (1-p)^G$ 只在回答独立、答对的概率都是同一个 $p$ 时成立。$p$ 不知道，只能估，$n$ 次采样估出的 $\hat p$ 很粗；$p$ 还随训练变，训练前筛下的题后来可能变成全对。过滤扔掉的组也要生成和判分；一直被扔掉的难题，模型在上面什么也学不到。
</Callout>

## 手撕

NumPy：`zero_adv_prob` 是一组全对或全错的概率，`expected_group_var` 是组内 reward 方差的期望；`oversample_factor` 是 $1/(1-z)$，`groups_to_send` 把凑满 $B$ 个有效组平均要采的组数向上取整；`balanced_filter` 判断一组的通过率在不在窗口里，`band_keep_prob` 是一道题留下的概率；`BetaPassRate` 给每道题一个 Beta 后验，按后验下一组有对有错的概率选题。三个题库和算本页读数的 `pool_stats` 也在 `difficulty_curriculum.py` 里，下面的代码没有列出。测试把 $G \le 6$ 的 $2^G$ 种结果逐个列出来核对 $P_0$ 和方差的期望，用分数核对三个题库的读数，用固定种子跑一遍 Dynamic Sampling、看平均采的组数落在 22.5 到 23.5 之间，用 Beta 函数核对后验的矩。

<AnnotatedCode src="rl-gym/difficulty_curriculum.py" region="main" />
```

数字的出处都写在句子里：DAPO 用 v1 的节号、表 1（AIME 2024 avg@32，`Qwen2.5-32B` 底座，Dynamic Sampling 让 42 到 50），2504.03380 用表 1（`Qwen2.5-3B` 的 AIME 3.3 到 13.3，$0.1 < p < 0.9$）、表 2 和命题 3.1，`Skywork-OR1` 用 §3.1、§6.2，Kimi k1.5 用 §2.1、§2.3.4，ScaleRL 用 §3.2。2026 年 6 月以后的几篇（2609.40115、ThinkPrior 2609.09075、`TAC` 2606.25178、`SARA` 2607.26253、`CARAT` 2612.05757）只出现在「追问」的答案里，写作「2026 年的 …（N 位作者，只看了摘要）」。

- [ ] **Step 9: 四页的一句、已有的 E2E 和 README**

`src/content/topics/rl-gym/env-scaling.mdx`，`envscale-checks` 答案「难度合适」一条的末尾（10b 页面，执行前要复核）：

原文：

```markdown
按通过率筛题和课程在本模块后面讲难度筛选与课程的那一页。
```

改成：

```markdown
按通过率筛题和课程见「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页。
```

`src/content/topics/rl-gym/env-scaling.mdx`，frontmatter（10b 页面，执行前要复核）：

原文：

```yaml
related: [verifiers, code-env-hacking, tool-use-rl]
```

改成：

```yaml
related: [verifiers, code-env-hacking, tool-use-rl, difficulty-curriculum]
```

`src/content/topics/alignment-rl/rl-scaling.mdx`，「ScaleRL 的 recipe」一段：

原文：

```markdown
历史通过率不低于 0.9 的题在之后的 epoch 里不再采样。
```

改成：

```markdown
历史通过率不低于 0.9 的题在之后的 epoch 里不再采样。按通过率筛题和课程见「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页。
```

`src/content/topics/alignment-rl/rl-scaling.mdx`，frontmatter：

原文：

```yaml
related: [loss-aggregation, rlvr, rl-reasoning-boundary, on-off-policy]
```

改成：

```yaml
related: [loss-aggregation, rlvr, rl-reasoning-boundary, on-off-policy, difficulty-curriculum]
```

`src/content/topics/alignment-rl/grpo-variants.mdx`，`grpo-dynamic-sampling` 答案「别的做法」的列表末尾加一条（`related` 已有 6 个，不改）：

原文：

```markdown
再按类别重新缩放、恢复零均值。
```

改成：

```markdown
再按类别重新缩放、恢复零均值。
      - 按通过率筛题、课程和按题分配 rollout 见「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页。
```

`src/content/topics/reasoning/rl-reasoning-boundary.mdx`，「直觉」里讲 pass@1 上涨、大 $k$ 被反超的那一段末尾：

原文：

```markdown
RL 之后的模型反而被反超。
```

改成：

```markdown
RL 之后的模型反而被反超。训练时怎样挑难度合适的题，见「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页。
```

`src/content/topics/reasoning/rl-reasoning-boundary.mdx`，frontmatter：

原文：

```yaml
related: [r1-style-rl, entropy-collapse, rl-scaling, exploration-bandits]
```

改成：

```yaml
related: [r1-style-rl, entropy-collapse, rl-scaling, exploration-bandits, difficulty-curriculum]
```

`tests/e2e/env-scaling.spec.ts`，最后一个测试的 `related` 断言（10b 的 spec，执行前要复核）：

原文：

```ts
  expect(related.sort()).toEqual(['code-env-hacking', 'tool-use-rl', 'verifiers']);
```

改成：

```ts
  expect(related.sort()).toEqual(['code-env-hacking', 'difficulty-curriculum', 'tool-use-rl', 'verifiers']);
```

`README.md`，「联动高亮」一条里各页用到的 key，接在 env-scaling 后面：

原文：

```markdown
各对 `env_scaling.py` 里的一行）；
```

改成：

```markdown
各对 `env_scaling.py` 里的一行）；difficulty-curriculum 的 `zero`、`signal`、`over`、`filter`（P₀ 曲线、图例、柱子上段和零优势的读数，p(1 − p) 曲线、图例和方差的读数，过采样的两行读数，平衡过滤的读数，各对 `difficulty_curriculum.py` 里 `zero_adv_prob`、`expected_group_var`、`oversample_factor` 和 `groups_to_send`、`band_keep_prob` 的 return）；
```

`README.md`，「手撕代码」一节的解法清单，接在 `rl-gym/env_scaling.py` 后面：

原文：

```markdown
以及本页图里两个面板的题和数）、
```

改成：

```markdown
以及本页图里两个面板的题和数）、`rl-gym/difficulty_curriculum.py`（NumPy；一组全对或全错的概率 p^G + (1 − p)^G、组内 reward 方差的期望、过采样倍数 1/(1 − z) 和向上取整到整组的发送组数、两端都算的平衡过滤和它留下的概率、每道题一个 Beta 后验并按下一组有对有错的后验概率选题。测试把 G ≤ 6 的所有结果逐个列出来核对 P₀ 和方差，用分数核对三个题库的读数，用固定种子跑一遍 Dynamic Sampling 看平均采的组数，用 Beta 函数核对后验的矩，以及本页图里的读数）、
```

env-scaling 是 10b 的页面，它的那一句和 spec 的断言执行前要复核（10b 终审把同一条里的「会变成全对」改成了「可能变成全对」，`5977577` 上确认过；这里只锚「按通过率筛题和课程在本模块后面讲难度筛选与课程的那一页。」这一小句，不受那次修改影响）。四页都不改 `reviewed`、`updated`。grpo-variants 的 `related` 已经有 6 个，不加本页。

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/difficulty-curriculum.spec.ts tests/e2e/env-scaling.spec.ts`
Expected：`96 page(s) built`；`26 passed`。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/difficulty-curriculum.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/10c-logs/`，看完 `cp` 回来，再 `cmp`）：

- `G={DC_GS[g]}` 改成 `G={DC_GS[2]}`（`src/components/viz/CurriculumExplorer.tsx`，G 的滑块没接上）：`4 failed`
- `    return (pmf * inside).sum(axis=-1)  # @hl:filter` 改成 `    return (pmf * inside).sum(axis=-1)`（`solutions/rl-gym/difficulty_curriculum.py`，平衡过滤的一行没挂 key）：`4 failed`
- `.dcx__zero { fill: var(--warn);` 改成 `.dcx__zero { fill: var(--accent);`（`src/styles/viz.css`，零优势的柱子用了主色）：`2 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  117 passed (117)`、`Tests  1007 passed (1007)`（和 Task 1 一样，本任务没有单元测试）；pytest `802 passed`；`96 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`802 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1349 passed`、`11 skipped`（本页的 spec 6 × 2 个，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 133、对比 80、计算 71、开放 82、手撕 66，共 432 题。首页「RL Gym / 环境」的卡片是「8 个知识点 · 42 题」，「手撕代码」是「75 个知识点 · 71 题」，「RL 基础」不变（「10 个知识点 · 53 题」）。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/rl-gym solutions/rl-gym`
Expected：没有输出。四页加的句子也查：`git diff -U0 -- src/content | command grep '^+' | command grep -E "缩小|少.*倍|下一题|窗口内|带作者|不独立|浅色|计划作者|计划正文|越深|越浅|最深|黑框|区域|qquad|至少"` 没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-gym/difficulty-curriculum.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`difficulty-curriculum.mdx [] [] True` 和 `[]`。

每句话最多一个全角冒号。新页面查整个文件；改过的已有页面只查这次加的行（rl-scaling、rl-reasoning-boundary、grpo-variants 改之前就有两个冒号的句子，不在这次的范围里）：

```bash
python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' < src/content/topics/rl-gym/difficulty-curriculum.mdx
git diff -U0 -- src/content | command grep '^+[^+]' | python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]'
```

Expected：两条都没有输出。

- [ ] **Step 12: 量表格、公式和代码块**

起预览：`npx astro preview --port 4397 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4397/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs rl-gym/difficulty-curriculum/ rl-gym/env-scaling/ alignment-rl/rl-scaling/ alignment-rl/grpo-variants/ reasoning/rl-reasoning-boundary/; done`
Expected：两种配色一样。新页 `tables=[] displays=7 cut=0 minDisplaySlack=479 pageOverflow=0`，390 下 `scrollingDisplays=0`（本页没有维度表）。改过的四页：env-scaling `tables=[{"cw":760,"nat":660,"slack":100}]`、`displays=3 minDisplaySlack=506`；rl-scaling `displays=2 minDisplaySlack=432`；grpo-variants `tables=[{"cw":760,"nat":666,"slack":94}]`、`displays=6 minDisplaySlack=125`；rl-reasoning-boundary `displays=7 minDisplaySlack=449`；都是 `cut=0 pageOverflow=0`。390 下 grpo-variants `scrollingDisplays=5`（改之前就是这样，本任务只加了一条文字），另外三页 `scrollingDisplays=0`。

Run: `ORIGIN=http://127.0.0.1:4397/ node .superpowers/sdd/tools/pre-scroll.mjs rl-gym/difficulty-curriculum/ rl-gym/env-scaling/ alignment-rl/rl-scaling/ alignment-rl/grpo-variants/ reasoning/rl-reasoning-boundary/`
Expected：1280 下五页都是 `scrollingPre=[] scrollingAc=[]`。390 下新页 `scrollingAc=[{"i":0,"over":273}]`（手撕代码在自己的框里横向滚动），另外四页的代码没有动（env-scaling 236；rl-scaling 238 和 341；grpo-variants 261 和 301；rl-reasoning-boundary 206 和 222，改之前就是这样）。

390 下展开全部答案时新页 7 个公式都放得下，最紧的（$\mathbb{E}[\hat p(1-\hat p)]$ 那一行，规划时第一版超出 61px，改成 `aligned` 两行）还剩约 69px。

量完按 PID 停掉预览，`lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：上面两条曲线，警示色的实线是 $P_0$、主色的虚线是 $p(1-p)$，图例在曲线上方；下面 11 根柱子，下段主色、上段警示色，柱子的高度是题数。拖「每题的回答数 G」，警示色的曲线和柱子的上段跟着变，$p = 0$ 和 $p = 1$ 两档的柱子始终整根是警示色；换「题库」，柱子的高度跟着变。悬停代码里 `zero_adv_prob` 的 return，曲线、图例、11 段柱子的上段和第一行读数一起亮；悬停「平衡过滤」那一行读数，`band_keep_prob` 的 return 一起亮。手机上图按宽度缩小，页面不横向滚动。首页「RL Gym / 环境」的卡片是「8 个知识点 · 42 题」，模块页按 order 列出八页；env-scaling、rl-scaling、rl-reasoning-boundary 的 `related` 里有本页，grpo-variants 的 Dynamic Sampling 一题末尾指向本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/rl-gym/difficulty_curriculum.py solutions/rl-gym/test_difficulty_curriculum.py src/content/topics/rl-gym/difficulty-curriculum.mdx tests/e2e/difficulty-curriculum.spec.ts src/content/topics/rl-gym/env-scaling.mdx src/content/topics/alignment-rl/rl-scaling.mdx src/content/topics/alignment-rl/grpo-variants.mdx src/content/topics/reasoning/rl-reasoning-boundary.mdx tests/e2e/env-scaling.spec.ts README.md
git commit -m "feat: difficulty-curriculum topic, the eighth page of the rl-gym module and the first page of plan 10c, with why a group whose answers are all right or all wrong carries no reward gradient (P0 = p^G + (1 − p)^G when the G answers to one task are independent with one pass rate p, 0.43 at G = 8 and p = 0.9, 1 at p = 0 and p = 1 for any G), why tasks of medium difficulty carry the most signal (the expected within-group variance p(1 − p)(G − 1)/G, and 2504.03380's proposition 3.1 with its conditions), filtering before training (Skywork-OR1, Kimi k1.5), filtering during training (DAPO's Dynamic Sampling, ScaleRL's zero-variance filtering, balanced filtering on a window with both ends included) and curricula (Kimi k1.5, ScaleRL's No-Positive-Resampling, Prompt Replay, HIVE), the oversampling factor 1/(1 − z) as the expected groups drawn per useful group and the whole groups sent in one round, per-task rollout budgets (Pilot-Commit, HORA's Beta posterior), and in NumPy the zero-advantage probability, the expected variance, the oversampling factor and groups to send, balanced filtering and its keep probability, and a Beta posterior per task that picks the tasks most likely to give a mixed group, tested by exact enumeration against every readout of the figure, tests and E2E; env-scaling, rl-scaling, grpo-variants and rl-reasoning-boundary point here, and env-scaling, rl-scaling and rl-reasoning-boundary list it as related both ways"
```

---

### Task 3: async-rollout 的 Explorable（`AsyncExplorer`）

**推荐模型：** capable（离散时间的模拟有几条交织的规则：放行、换权重、partial rollout、训练端的开始条件；测试锁的是全部 24 种设置的精确读数，和 Task 4 的 Python 逐个一致）

**Files:**
- Create: `src/lib/async-rollout.ts`、`src/components/viz/AsyncExplorer.tsx`、`tests/unit/async-rollout.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `arx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`（`label`、`params`、`children(values)`）、`Board`。
- Produces：
  - `src/lib/async-rollout.ts`：`AR`（`S` 4 个生成槽、`B` 每次更新 4 条、`K` 6 次更新、`TT` 一次更新 3 格、`MAXT` 横轴 72 格）、`AR_TAILS`（`none`、`some`、`heavy`）、`ArTail`、`AR_TAIL_LABEL`（无、中、重）、`AR_LENGTHS`（24 个请求的长度，三种长尾的平均都是 4）、`AR_ETA`（`MIN` 0、`MAX` 3、`INIT` 1）、`ArSeg`（`slot`、`req`、`t0`、`t1`、`version`、`stale`、`resumed`）、`ArUpdate`（`k`、`t0`、`t1`）、`ArResult`（`T`、`segs`、`updates`、`staleness`、`switches`、`cross`、`busy`、`util`、`trainUtil`、`staleMean`、`staleMax`、`tokStaleMean`）、`arSimulate(lengths, eta, partial, maxTicks = 10000)`（长度不是 24 个正整数、$\eta$ 不是非负整数、跑满 `maxTicks` 格还没做完时抛错）、`arRun(tail, eta, partial)`（带缓存）、`arPct(x)`、`arFmt(x)`、`ARX`、`arX(t)`、`arY(r)`。
  - `src/components/viz/AsyncExplorer.tsx`：默认导出 `AsyncExplorer`（页面里用 `client:visible`），三个滑块依次是「长尾」「η（最多落后几个版本）」「partial rollout」；具名导出 `AsyncPlot({ tail, eta, partial })`。`div.arx[data-tail][data-eta][data-partial]` 里：图例 `g.arx__key[data-gap]`（版本差 1 到 3 的带 `data-hl="stale"`）和接着写的部分的图例（`data-hl="partial"`）；五行行名 `text.arx__row`（槽 1 到 4、训练端）；每段回答一个 `rect.arx__seg.arx__seg--s{版本差}[data-slot][data-req][data-version]`，接着写的段另有 `arx__seg--resumed` 和 `data-hl="partial"`，其余版本差大于 0 的段 `data-hl="stale"`；六次更新 `g.arx__train[data-k][data-hl="util"]`；换权重的竖线 `line.arx__switch[data-v]`；读数 `p.arx__row-read`（`util`、`stale`、`partial`、`admit` 各一行），`b[data-v="T"|"util"|"train"|"stale-mean"|"stale-max"|"stale-tok"|"cross"|"eta"]`；图下 `p.arx__note`。
  - 联动 key：`util`、`stale`、`partial`、`admit`。Task 4 的 `async_rollout.py` 用同样的四个 key（`simulate` 里算利用率、记版本差、partial rollout 换权重、放行条件的一行）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/async-rollout.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import AsyncExplorer, { AsyncPlot } from '../../src/components/viz/AsyncExplorer';
import { AR, AR_LENGTHS, AR_TAILS, ARX, arFmt, arPct, arRun, arSimulate, arX, arY, type ArTail } from '../../src/lib/async-rollout';

const render = (tail: ArTail, eta: number, partial: boolean) => renderToStaticMarkup(<AsyncPlot tail={tail} eta={eta} partial={partial} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['T', 'util', 'train', 'stale-mean', 'stale-max', 'stale-tok', 'cross', 'eta'].map((k) => v(html, k));
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);

/** 每种设置的 [用时 T, 按回答的版本差之和（÷ 24 是平均）, 最大版本差, 换了权重的回答数, 按 token 的版本差之和（÷ 96 是平均）] */
const TABLE: Record<string, [number, number, number, number, number]> = {
  'none 0 off': [42, 0, 0, 0, 0],
  'none 0 on': [42, 0, 0, 0, 0],
  'none 1 off': [27, 20, 1, 0, 80],
  'none 1 on': [27, 20, 1, 20, 60],
  'none 2 off': [27, 20, 1, 0, 80],
  'none 2 on': [27, 20, 1, 20, 60],
  'none 3 off': [27, 20, 1, 0, 80],
  'none 3 on': [27, 20, 1, 20, 60],
  'some 0 off': [54, 0, 0, 0, 0],
  'some 0 on': [54, 0, 0, 0, 0],
  'some 1 off': [37, 20, 1, 0, 80],
  'some 1 on': [33, 20, 1, 6, 70],
  'some 2 off': [37, 22, 2, 0, 92],
  'some 2 on': [31, 26, 2, 9, 85],
  'some 3 off': [37, 22, 2, 0, 92],
  'some 3 on': [31, 26, 2, 9, 85],
  'heavy 0 off': [72, 0, 0, 0, 0],
  'heavy 0 on': [72, 0, 0, 0, 0],
  'heavy 1 off': [51, 20, 1, 0, 80],
  'heavy 1 on': [41, 20, 1, 3, 66],
  'heavy 2 off': [39, 30, 2, 0, 117],
  'heavy 2 on': [33, 36, 2, 6, 114],
  'heavy 3 off': [41, 26, 3, 0, 114],
  'heavy 3 on': [32, 37, 3, 6, 119],
};
/** 长尾重、η = 2、partial rollout 开：前 4 个用版本 0 写给第 1 次更新，之后的 batch 都尽量早放，落到上限 2 */
const STALE_HEAVY_2_ON = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2];
const all = AR_TAILS.flatMap((tail) => [0, 1, 2, 3].flatMap((eta) => [false, true].map((partial) => ({ tail, eta, partial, key: `${tail} ${eta} ${partial ? 'on' : 'off'}` }))));

describe('the simulator', () => {
  it('gives the time, staleness and crossings of every setting exactly', () => {
    for (const c of all) {
      const r = arRun(c.tail, c.eta, c.partial);
      const [T, staleSum, staleMax, cross, tokSum] = TABLE[c.key];
      expect([r.T, r.staleness.reduce((a, b) => a + b, 0), r.staleMax, r.cross], c.key).toEqual([T, staleSum, staleMax, cross]);
      expect(r.staleMean).toBeCloseTo(staleSum / 24, 12);
      expect(r.tokStaleMean).toBeCloseTo(tokSum / 96, 12);
      // 24 个请求的长度加起来是 96：利用率就是 96 / (4T)，训练端是 6 × 3 / T
      expect(r.busy).toBe(96);
      expect(r.util).toBeCloseTo(24 / T, 12);
      expect(r.trainUtil).toBeCloseTo(18 / T, 12);
      expect(r.updates.map((u) => u.k)).toEqual([1, 2, 3, 4, 5, 6]);
      expect(r.updates.at(-1)!.t1).toBe(T);
    }
    for (const tail of AR_TAILS) expect(AR_LENGTHS[tail].reduce((a, b) => a + b, 0)).toBe(96);
  });

  it('pins the updates and the weight switches of the heavy tail at η = 1, with partial rollout off and on', () => {
    const off = arRun('heavy', 1, false);
    const on = arRun('heavy', 1, true);
    expect(off.updates.map((u) => [u.t0, u.t1])).toEqual([[9, 12], [12, 15], [21, 24], [30, 33], [39, 42], [48, 51]]);
    expect(off.switches).toEqual([{ t: 12, v: 1 }, { t: 21, v: 2 }, { t: 30, v: 3 }, { t: 39, v: 4 }, { t: 48, v: 5 }]);
    expect(on.updates.map((u) => [u.t0, u.t1])).toEqual([[9, 12], [12, 15], [21, 24], [24, 27], [33, 36], [38, 41]]);
    // 开的时候，新版本一到就换：换的时刻就是那次更新结束的时刻
    expect(on.switches).toEqual(on.updates.slice(0, 5).map((u, i) => ({ t: u.t1, v: i + 1 })));
    // 关的时候要等槽空：第 2 版在 15 格就有了，生成端到 21 格才换上
    expect(off.updates[1].t1).toBe(15);
    expect(off.switches[1].t).toBe(21);
    const some = arRun('some', 1, false);
    expect(some.updates.map((u) => [u.t0, u.t1])).toEqual([[6, 9], [10, 13], [16, 19], [22, 25], [28, 31], [34, 37]]);
    expect(some.switches.map((s) => s.t)).toEqual([10, 16, 22, 28, 34]);
  });

  it('η = 0 is synchronous: no stale data, no generation during an update, the switch changes nothing', () => {
    for (const tail of AR_TAILS) {
      const off = arRun(tail, 0, false);
      const on = arRun(tail, 0, true);
      expect(on.segs).toEqual(off.segs);
      expect(off.segs.every((g) => g.stale === 0 && !g.resumed)).toBe(true);
      for (const u of off.updates) expect(off.segs.some((g) => g.t0 < u.t1 && g.t1 > u.t0)).toBe(false);
    }
    expect(arRun('heavy', 0, false).T).toBe(72);
  });

  it('admits request j only when ⌊j/4⌋ ≤ v + η, and the bound is reached', () => {
    for (const c of all) {
      const r = arRun(c.tail, c.eta, c.partial);
      const first = new Map<number, { t0: number; version: number }>();
      for (const g of r.segs) if (!first.has(g.req)) first.set(g.req, g);
      expect(first.size).toBe(24);
      for (const [j, g] of first) expect(Math.floor(j / 4), `${c.key} request ${j}`).toBeLessThanOrEqual(g.version + c.eta);
      // 版本差不超过 η；η 是 1 到 3 时，总有请求的版本差正好是 min(η, 能落后的最多版本)
      expect(r.staleMax).toBeLessThanOrEqual(c.eta);
      expect(r.segs.every((g) => g.stale >= 0 && g.stale <= c.eta)).toBe(true);
    }
    expect(arRun('heavy', 3, false).staleMax).toBe(3);
    expect(arRun('some', 3, true).staleMax).toBe(2);
    // η = 1、长尾中：第 8 个请求（第 3 个 batch 的第一个）要等生成端换上版本 1，换的时刻是 10 格
    const r = arRun('some', 1, false);
    expect(r.segs.find((g) => g.req === 8)!.t0).toBe(10);
    expect(r.segs.filter((g) => g.req === 7).at(-1)!.t1).toBeLessThanOrEqual(10);
  });

  it('counts staleness in versions, from the oldest segment of each answer', () => {
    const r = arRun('heavy', 2, true);
    for (const g of r.segs) expect(g.stale).toBe(Math.floor(g.req / 4) - g.version);
    for (let j = 0; j < 24; j++) {
      const own = r.segs.filter((g) => g.req === j);
      expect(r.staleness[j]).toBe(Math.max(...own.map((g) => g.stale)));
      expect(r.staleness[j]).toBe(Math.floor(j / 4) - own[0].version);
    }
    expect(r.staleness).toEqual(STALE_HEAVY_2_ON);
    // 按 token 平均比按回答小：接着写的部分用的是新版本
    expect(r.tokStaleMean).toBeLessThan(r.staleMean);
  });

  it('partial rollout off never mixes versions in one answer; on resumes answers under the new weights', () => {
    for (const c of all) {
      const r = arRun(c.tail, c.eta, c.partial);
      if (!c.partial) {
        expect(r.cross).toBe(0);
        expect(r.segs.some((g) => g.resumed)).toBe(false);
        // 换权重的那一格，槽里没有写到一半的回答
        for (const s of r.switches) expect(r.segs.some((g) => g.t0 < s.t && g.t1 > s.t)).toBe(false);
        // 新版本到了以后、换上之前，不放新请求
        const starts = [...new Set(r.segs.map((g) => g.req))].map((j) => r.segs.find((g) => g.req === j)!.t0);
        for (const s of r.switches) {
          const ready = r.updates[s.v - 1].t1;
          expect(starts.some((t0) => t0 >= ready && t0 < s.t), `${c.key} version ${s.v}`).toBe(false);
        }
      } else {
        const resumedReqs = new Set(r.segs.filter((g) => g.resumed).map((g) => g.req));
        expect(resumedReqs.size).toBe(r.cross);
        for (const g of r.segs.filter((x) => x.resumed)) {
          const prev = r.segs.filter((x) => x.req === g.req && x.t1 <= g.t0).at(-1)!;
          expect(prev.t1).toBe(g.t0);
          expect(prev.version).toBeLessThan(g.version);
          expect(r.switches.some((s) => s.t === g.t0 && s.v === g.version)).toBe(true);
        }
      }
    }
    // 没有长尾时打开 partial rollout 不省时间，只是让 20 个回答混了两个版本
    expect([arRun('none', 1, true).T, arRun('none', 1, false).T, arRun('none', 1, true).cross]).toEqual([27, 27, 20]);
  });

  it('rejects a bad η or bad lengths', () => {
    expect(() => arSimulate(AR_LENGTHS.some, -1, false)).toThrow();
    expect(() => arSimulate(AR_LENGTHS.some, 1.5, false)).toThrow();
    expect(() => arSimulate(AR_LENGTHS.some.slice(1), 1, false)).toThrow();
    expect(() => arSimulate([0, ...AR_LENGTHS.some.slice(1)], 1, false)).toThrow();
    expect(() => arSimulate(AR_LENGTHS.some, 0, false)).not.toThrow();
    // 最多跑几格：长尾重、η = 0 正好要 72 格
    expect(() => arSimulate(AR_LENGTHS.heavy, 0, false, 71)).toThrow();
    expect(arSimulate(AR_LENGTHS.heavy, 0, false, 72).T).toBe(72);
  });
});

describe('AsyncPlot', () => {
  it('shows the readouts of the setting', () => {
    expect(readouts(render('some', 1, false))).toEqual(['37 格', '64.9%', '48.6%', '0.83', '1', '0.83', '0 / 24', 'η = 1']);
    expect(readouts(render('heavy', 0, false))).toEqual(['72 格', '33.3%', '25.0%', '0.00', '0', '0.00', '0 / 24', 'η = 0']);
    expect(readouts(render('heavy', 3, true))).toEqual(['32 格', '75.0%', '56.3%', '1.54', '3', '1.24', '6 / 24', 'η = 3']);
    expect(readouts(render('heavy', 2, false))).toEqual(['39 格', '61.5%', '46.2%', '1.25', '2', '1.22', '0 / 24', 'η = 2']);
    expect(readouts(render('none', 1, true))).toEqual(['27 格', '88.9%', '66.7%', '0.83', '1', '0.63', '20 / 24', 'η = 1']);
    expect([arPct(1 / 3), arFmt(0.625), arFmt(0)]).toEqual(['33.3%', '0.63', '0.00']);
  });

  it('draws the rows in order, one bar per segment coloured by its version gap, the six updates and the switches', () => {
    const html = render('heavy', 2, true);
    const r = arRun('heavy', 2, true);
    expect([...html.matchAll(/<text class="arx__row"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['槽 1', '槽 2', '槽 3', '槽 4', '训练端']);
    const rects = [...html.matchAll(/<rect class="arx__seg arx__seg--s(\d)( arx__seg--resumed)?" data-slot="(\d)" data-req="(\d+)" data-version="(\d)" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)"/g)];
    expect(rects.length).toBe(r.segs.length);
    rects.forEach((m, i) => {
      const g = r.segs[i];
      expect([Number(m[1]), Boolean(m[2]), Number(m[3]), Number(m[4]), Number(m[5])]).toEqual([g.stale, g.resumed, g.slot, g.req, g.version]);
      expect(Number(m[6])).toBeCloseTo(arX(g.t0) + 0.3, 2);
      expect(Number(m[7])).toBe(arY(g.slot));
      expect(Number(m[8])).toBeCloseTo(arX(g.t1) - arX(g.t0) - 0.6, 2);
    });
    expect([...html.matchAll(/<g class="arx__train" data-k="(\d)" data-hl="util"><rect x="([\d.]+)"[^>]*><\/rect><text x="([\d.]+)"[^>]*>(\d)</g)].map((m) => [m[1], Number(m[2]), Number(m[3]), m[4]])).toEqual(
      r.updates.map((u) => [String(u.k), Number((arX(u.t0) + 0.3).toFixed(2)), Number(((arX(u.t0) + arX(u.t1)) / 2).toFixed(2)), String(u.k)]),
    );
    expect([...html.matchAll(/<line class="arx__switch" data-v="(\d)" x1="([\d.]+)"/g)].map((m) => [Number(m[1]), Number(m[2])])).toEqual(r.switches.map((s) => [s.v, arX(s.t)]));
    // 训练端在第 5 行，槽 1 在最上面
    expect(arY(AR.S)).toBe(ARX.Y0 + 4 * ARX.RH);
    expect(html).toContain(`<rect x="${Number((arX(r.updates[0].t0) + 0.3).toFixed(2))}" y="${arY(4)}"`);
  });

  it('labels the legend and lights stale, partial, util and admit', () => {
    const html = render('heavy', 2, true);
    const r = arRun('heavy', 2, true);
    expect([...html.matchAll(/<text class="arx__name"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['版本差', '0', '1', '2', '3', '换权重以后接着写的部分', '生成端换上新的权重']);
    expect([...html.matchAll(/<g class="arx__key" data-gap="(\d)"( data-hl="stale")?><rect class="arx__seg arx__seg--s(\d)"/g)].map((m) => [m[1], Boolean(m[2]), m[3]])).toEqual([
      ['0', false, '0'],
      ['1', true, '1'],
      ['2', true, '2'],
      ['3', true, '3'],
    ]);
    const resumed = r.segs.filter((g) => g.resumed).length;
    const staleOnly = r.segs.filter((g) => !g.resumed && g.stale > 0).length;
    // 6 个回答换过权重，有的换了两次：接着写的段有 9 段
    expect([resumed, r.cross]).toEqual([9, 6]);
    expect(count(html, /data-hl="partial"/g)).toBe(resumed + 1 + 1);
    expect(count(html, /data-hl="stale"/g)).toBe(staleOnly + 3 + 1);
    expect(count(html, /data-hl="util"/g)).toBe(6 + 1);
    expect(count(html, /data-hl="admit"/g)).toBe(1);
    expect([...html.matchAll(/<p class="arx__row-read" data-hl="(\w+)">/g)].map((m) => m[1])).toEqual(['util', 'stale', 'partial', 'admit']);
    // 版本差是 0、又不是接着写的段不接指针
    expect(count(html, /<rect class="arx__seg arx__seg--s0" data-slot/g)).toBe(r.segs.filter((g) => g.stale === 0 && !g.resumed).length);
    expect(html).toContain('放行：第 j 个请求（j 从 0 数）要 ⌊j/4⌋ ≤ v + η 才开始，v 是生成端的权重版本；现在 ');
    expect(html).toContain('数据过时的程度（版本差）：按回答最旧的一段，平均 ');
  });

  it('keeps every mark inside the board and the legend items apart', () => {
    expect([arX(0), arX(AR.MAXT)]).toEqual([ARX.X0, ARX.X1]);
    expect(() => arX(-1)).toThrow();
    expect(() => arX(AR.MAXT + 1)).toThrow();
    expect(() => arY(5)).toThrow();
    expect(() => arY(0.5)).toThrow();
    // 最长的设置（长尾重、η = 0）正好画满横轴
    expect(Math.max(...all.map((c) => arRun(c.tail, c.eta, c.partial).T))).toBe(AR.MAXT);
    expect(ARX.X0 + textW('版本差')).toBeLessThan(ARX.X0 + 34);
    expect(ARX.X0 + 48 + 3 * 20 + textW('3')).toBeLessThan(ARX.X0 + 124);
    expect(ARX.X0 + 140 + textW('换权重以后接着写的部分')).toBeLessThanOrEqual(ARX.W);
    expect(ARX.LX - textW('训练端')).toBeGreaterThanOrEqual(0);
    expect(ARX.X0 + 5 + textW('生成端换上新的权重')).toBeLessThan(ARX.X1 - textW('时间（格）'));
    expect(arY(AR.S) + ARX.BH + 4 + 10).toBeLessThan(ARX.H - 10);
  });

  it('the explorable starts at the middle tail, η = 1, partial rollout off', () => {
    const html = renderToStaticMarkup(<AsyncExplorer />);
    expect(html).not.toContain('<!--');
    expect(html).toContain('data-tail="some" data-eta="1" data-partial="off"');
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['中', '1', '关']);
    expect([...html.matchAll(/<span>([^<]*)<\/span><input type="range" min="(\d)" max="(\d)"/g)].map((m) => m.slice(1).join(' '))).toEqual([
      '长尾 0 2',
      'η（最多落后几个版本） 0 3',
      'partial rollout 0 1',
    ]);
    expect(html).toContain('权重同步和重算 KV cache 的时间都不算。示意。');
    expect(html).toContain('4 个生成槽和训练端的时间线：切换长尾、拖动 η、打开 partial rollout');
  });
});
```

`TABLE` 是三种长尾、四个 $\eta$、partial rollout 开关两档共 24 种设置的精确读数（用时、按回答的版本差之和、最大版本差、换了权重的回答数、按 token 的版本差之和），Task 4 的 pytest 锁同一张表。能手算的几格：没有长尾、$\eta = 0$ 时每次更新先写 4 格再训练 3 格，$6 \times 7 = 42$ 格；没有长尾、$\eta = 1$ 时生成和训练重叠，每 4 格一次更新，第 6 次在第 27 格结束，后 20 个请求都落后一个版本（版本差之和 20）。图里的文字宽度按「汉字 10px、其他 6px」估，查不出画板、图例之间不重叠。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/async-rollout.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/AsyncExplorer'`（或 `../../src/lib/async-rollout`）。

- [ ] **Step 3: 模拟**

新建 `src/lib/async-rollout.ts`：

```ts
/**
 * async-rollout 页 Explorable 的数据：4 个生成槽、1 个训练端的离散时间模拟。
 * 时间按格算：一个槽每格写一段回答（一个长度单位），一次更新占训练端 3 格，权重同步不占时间。
 * 一共 6 次更新、每次 4 条轨迹，24 个请求按编号 j = 0、1、…、23 依次放进空闲的槽。
 * 第 k 次更新（k 从 1 数）用第 4(k − 1) 到 4k − 1 个请求，等它们都写完才开始，用的是版本 k − 1 的权重，得到版本 k。
 * 放行：第 j 个请求要等到生成端的权重版本 v 满足 ⌊j/4⌋ ≤ v + η 才开始（AReaL 的式 3）；η = 0 就是同步。
 * partial rollout 关：新版本到了以后，生成端不再放新请求，等槽里的回答用旧权重写完，再换权重。
 * partial rollout 开：新版本一到就换权重，写到一半的回答接着用新权重写（重算 KV cache 的时间不算）。
 * 和 solutions/rl-gym/async_rollout.py 的 simulate 一一对应。
 */

export const AR = { S: 4, B: 4, K: 6, TT: 3, MAXT: 72 } as const;

export const AR_TAILS = ['none', 'some', 'heavy'] as const;
export type ArTail = (typeof AR_TAILS)[number];
export const AR_TAIL_LABEL: Record<ArTail, string> = { none: '无', some: '中', heavy: '重' };

/** 24 个请求的长度，每 4 个是一次更新的 batch；三种长尾的平均长度都是 4 */
export const AR_LENGTHS: Record<ArTail, number[]> = {
  none: Array.from({ length: 24 }, () => 4),
  some: [3, 4, 3, 6, 4, 3, 6, 3, 3, 6, 3, 4, 6, 3, 4, 3, 3, 4, 6, 3, 4, 3, 3, 6],
  heavy: [2, 3, 2, 9, 3, 2, 9, 2, 2, 9, 2, 3, 9, 2, 3, 2, 2, 3, 9, 2, 3, 2, 2, 9],
};

/** η 的滑块：0 到 3，初值 1 */
export const AR_ETA = { MIN: 0, MAX: 3, INIT: 1 } as const;

export interface ArSeg {
  slot: number;
  req: number;
  t0: number;
  t1: number;
  /** 这一段用的权重版本 */
  version: number;
  /** 这一段的版本差：消费它的那次更新用的版本 ⌊j/4⌋，减去这一段的版本 */
  stale: number;
  /** 这一段是不是这个请求换了权重以后接着写的部分 */
  resumed: boolean;
}

export interface ArUpdate {
  k: number;
  t0: number;
  t1: number;
}

export interface ArResult {
  /** 第 6 次更新结束的时间（格） */
  T: number;
  segs: ArSeg[];
  updates: ArUpdate[];
  /** 每个请求的版本差：消费它的那次更新用的版本，减去它第一段（最旧的一段）的版本 */
  staleness: number[];
  /** 生成端换上新权重的时刻和换上的版本 */
  switches: { t: number; v: number }[];
  /** 用了不止一个版本的权重的请求数 */
  cross: number;
  /** 槽在写回答的格数之和 */
  busy: number;
  util: number;
  trainUtil: number;
  staleMean: number;
  staleMax: number;
  /** 按 token 平均的版本差：每个长度单位按它自己用的版本算 */
  tokStaleMean: number;
}

/** maxTicks：最多跑几格，防止参数不对时停不下来；长尾重、η = 0 正好要 72 格 */
export function arSimulate(lengths: number[], eta: number, partial: boolean, maxTicks = 10000): ArResult {
  const { S, B, K, TT } = AR;
  const n = K * B;
  if (!Number.isInteger(eta) || eta < 0) throw new Error(`η = ${eta} must be an integer ≥ 0`);
  if (lengths.length !== n || lengths.some((l) => !Number.isInteger(l) || l < 1)) throw new Error('need 24 positive integer lengths');
  const slots: ({ j: number; left: number } | null)[] = Array(S).fill(null);
  const versions: number[][] = Array.from({ length: n }, () => []);
  const done: boolean[] = Array(n).fill(false);
  const segs: ArSeg[] = [];
  const updates: ArUpdate[] = [];
  const switches: { t: number; v: number }[] = [];
  /** 训练端最新的版本、生成端正在用的版本 */
  let v = 0;
  let vEng = 0;
  let pending = false;
  let trainer: { k: number; left: number } | null = null;
  let next = 0;
  let busy = 0;
  let t = 0;
  for (;;) {
    if (t >= maxTicks) throw new Error(`the simulation does not end within ${maxTicks} ticks`);
    // 1. 新版本：partial rollout 开时马上换；关时先停止放行，等槽都空了再换
    if (vEng !== v) {
      if (partial) {
        vEng = v;
        switches.push({ t, v });
      } else pending = true;
    }
    if (pending && slots.every((s) => s === null)) {
      vEng = v;
      pending = false;
      switches.push({ t, v });
    }
    // 2. 训练端空闲、下一次更新的 4 条都写完了，就开始训练
    if (trainer === null && updates.length < K && done.slice(updates.length * B, (updates.length + 1) * B).every(Boolean)) {
      trainer = { k: updates.length + 1, left: TT };
      updates.push({ k: trainer.k, t0: t, t1: t + TT });
    }
    // 3. 放行：空闲的槽从编号小的开始，请求按编号依次放
    for (let s = 0; s < S; s++) {
      if (slots[s] === null && !pending && next < n && Math.floor(next / B) <= vEng + eta) {
        slots[s] = { j: next, left: lengths[next] };
        next++;
      }
    }
    // 4. 这一格：每个槽写一段，记下用的版本
    for (let s = 0; s < S; s++) {
      const cur = slots[s];
      if (cur === null) continue;
      busy++;
      const vs = versions[cur.j];
      const resumed = vs.length > 0 && vs[vs.length - 1] !== vEng;
      vs.push(vEng);
      const last = [...segs].reverse().find((g) => g.slot === s);
      if (last && last.req === cur.j && last.t1 === t && last.version === vEng) last.t1 = t + 1;
      else segs.push({ slot: s, req: cur.j, t0: t, t1: t + 1, version: vEng, stale: Math.floor(cur.j / B) - vEng, resumed });
    }
    if (trainer) trainer.left--;
    t++;
    // 5. 这一格结束：写完的请求离开槽，训练完的更新产生新版本
    for (let s = 0; s < S; s++) {
      const cur = slots[s];
      if (cur && --cur.left === 0) {
        done[cur.j] = true;
        slots[s] = null;
      }
    }
    if (trainer && trainer.left === 0) {
      v++;
      trainer = null;
      if (v === K) break;
    }
  }
  const staleness = versions.map((vs, j) => Math.floor(j / B) - vs[0]);
  const tok = versions.reduce((a, vs, j) => a + vs.reduce((b, x) => b + Math.floor(j / B) - x, 0), 0);
  return {
    T: t,
    segs,
    updates,
    staleness,
    switches,
    cross: versions.filter((vs) => new Set(vs).size > 1).length,
    busy,
    util: busy / (S * t),
    trainUtil: (K * TT) / t,
    staleMean: staleness.reduce((a, b) => a + b, 0) / n,
    staleMax: Math.max(...staleness),
    tokStaleMean: tok / busy,
  };
}

const cache = new Map<string, ArResult>();
export function arRun(tail: ArTail, eta: number, partial: boolean): ArResult {
  const key = `${tail}:${eta}:${partial}`;
  if (!cache.has(key)) cache.set(key, arSimulate(AR_LENGTHS[tail], eta, partial));
  return cache.get(key)!;
}

export function arPct(x: number): string {
  return `${(x * 100).toFixed(1)}%`;
}

export function arFmt(x: number): string {
  return x.toFixed(2);
}

/** 几何：左边一列是行名，4 个槽和训练端各一行；横轴 0 到 72 格 */
export const ARX = { W: 340, LX: 34, X0: 40, X1: 330, Y0: 22, RH: 18, BH: 14, H: 144 } as const;

const r2 = (x: number) => Number(x.toFixed(2));

export function arX(t: number): number {
  if (t < -1e-9 || t > AR.MAXT + 1e-9) throw new Error(`t = ${t} is outside the plot`);
  return r2(ARX.X0 + (t / AR.MAXT) * (ARX.X1 - ARX.X0));
}

/** 第 r 行（0 到 3 是槽，4 是训练端）的上沿 */
export function arY(r: number): number {
  if (!Number.isInteger(r) || r < 0 || r > AR.S) throw new Error(`row ${r} does not exist`);
  return ARX.Y0 + r * ARX.RH;
}
```

每一格依次是：按 partial rollout 的开关换权重（关时先停止放行，等槽都空了再换）；训练端空着、下一个 batch 的 4 条都写完了，就开始下一次更新；从编号小的空槽开始按编号放行新请求；每个槽写一段；格末把写完的回答移出槽，做完的更新产生新版本。放行的条件照 AReaL 的式 3（$\lfloor j/B \rfloor \le v + \eta$），$\eta = 0$ 就是同步。版本差按策略的版本数，一个回答用了几个版本时按最旧的一段算（`staleness`），按 token 平均时每个长度单位按它自己的版本算（`tokStaleMean`）。

- [ ] **Step 4: 组件**

新建 `src/components/viz/AsyncExplorer.tsx`：

```tsx
import { AR, AR_ETA, AR_TAIL_LABEL, AR_TAILS, ARX, arFmt, arPct, arRun, arX, arY, type ArTail } from '../../lib/async-rollout';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  tail: ArTail;
  eta: number;
  partial: boolean;
}

const T_TICKS = [0, 12, 24, 36, 48, 60, 72];
const ROWS = ['槽 1', '槽 2', '槽 3', '槽 4', '训练端'];
const GAPS = [0, 1, 2, 3];

/**
 * 4 个生成槽和训练端的时间线，横轴 0 到 72 格，三种长尾、η 和 partial rollout 的开关都用同一把尺子。
 * 每段是一个请求在一个版本下写的部分，颜色是这一段的版本差（0、1 主色由浅到深，2、3 警示色由浅到深）；
 * 换了权重以后接着写的段加虚线框。训练端的块是第 k 次更新，竖虚线是生成端换上新权重的时刻。
 * 联动 key：util（训练端的块、用时和利用率的读数 ↔ async_rollout.py 里算利用率的一行）、
 * stale（版本差不是 0 的段、图例的 1 到 3、版本差的读数 ↔ 记版本差的一行）、
 * partial（接着写的段、图例的虚线框、换了权重的回答数 ↔ partial rollout 换权重的一行）、admit（放行规则的读数 ↔ 放行的条件）。
 */
export function AsyncPlot({ tail, eta, partial }: Props) {
  const r = arRun(tail, eta, partial);
  const yAxis = arY(AR.S) + ARX.BH + 4;
  return (
    <div className="arx" data-tail={tail} data-eta={eta} data-partial={partial ? 'on' : 'off'}>
      <Board
        width={ARX.W}
        height={ARX.H}
        label={`长尾${AR_TAIL_LABEL[tail]}、η = ${eta}、partial rollout ${partial ? '开' : '关'}：6 次更新用了 ${r.T} 格，生成端的利用率 ${arPct(r.util)}`}
      >
        <text className="arx__name" x={ARX.X0} y={11}>
          版本差
        </text>
        {GAPS.map((g) => (
          <g key={g} className="arx__key" data-gap={g} {...(g > 0 ? { 'data-hl': 'stale' } : {})}>
            <rect className={`arx__seg arx__seg--s${g}`} x={ARX.X0 + 34 + g * 20} y={3} width={12} height={9} />
            <text className="arx__name" x={ARX.X0 + 48 + g * 20} y={11}>
              {String(g)}
            </text>
          </g>
        ))}
        <g className="arx__key" data-hl="partial">
          <rect className="arx__seg arx__seg--s0 arx__seg--resumed" x={ARX.X0 + 124} y={3} width={12} height={9} />
          <text className="arx__name" x={ARX.X0 + 140} y={11}>
            换权重以后接着写的部分
          </text>
        </g>
        {ROWS.map((name, k) => (
          <text key={name} className="arx__row" x={ARX.LX} y={arY(k) + 10} textAnchor="end">
            {name}
          </text>
        ))}
        {r.switches.map((s) => (
          <line key={s.v} className="arx__switch" data-v={s.v} x1={arX(s.t)} y1={ARX.Y0 - 2} x2={arX(s.t)} y2={arY(AR.S - 1) + ARX.BH + 2} />
        ))}
        {r.segs.map((g, i) => (
          <rect
            key={i}
            className={`arx__seg arx__seg--s${g.stale}${g.resumed ? ' arx__seg--resumed' : ''}`}
            data-slot={g.slot}
            data-req={g.req}
            data-version={g.version}
            x={Number((arX(g.t0) + 0.3).toFixed(2))}
            y={arY(g.slot)}
            width={Number((arX(g.t1) - arX(g.t0) - 0.6).toFixed(2))}
            height={ARX.BH}
            {...(g.resumed ? { 'data-hl': 'partial' } : g.stale > 0 ? { 'data-hl': 'stale' } : {})}
          />
        ))}
        {r.updates.map((u) => (
          <g key={u.k} className="arx__train" data-k={u.k} data-hl="util">
            <rect x={Number((arX(u.t0) + 0.3).toFixed(2))} y={arY(AR.S)} width={Number((arX(u.t1) - arX(u.t0) - 0.6).toFixed(2))} height={ARX.BH} />
            <text x={Number(((arX(u.t0) + arX(u.t1)) / 2).toFixed(2))} y={arY(AR.S) + 10} textAnchor="middle">
              {String(u.k)}
            </text>
          </g>
        ))}
        <line className="arx__axis" x1={ARX.X0} y1={yAxis} x2={ARX.X1} y2={yAxis} />
        {T_TICKS.map((t) => (
          <text key={t} className="arx__tick" x={arX(t)} y={yAxis + 10} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <line className="arx__switch" x1={ARX.X0} y1={ARX.H - 11} x2={ARX.X0} y2={ARX.H - 3} />
        <text className="arx__name" x={ARX.X0 + 5} y={ARX.H - 4}>
          生成端换上新的权重
        </text>
        <text className="arx__tick" x={ARX.X1} y={ARX.H - 4} textAnchor="end">
          时间（格）
        </text>
      </Board>
      <div className="arx__read">
        <p className="arx__row-read" data-hl="util">
          {'6 次更新用了 '}
          <b data-v="T">{`${r.T} 格`}</b>
          {'；生成端的利用率（4 个槽在写回答的格数占比） '}
          <b data-v="util">{arPct(r.util)}</b>
          {'，训练端 '}
          <b data-v="train">{arPct(r.trainUtil)}</b>
        </p>
        <p className="arx__row-read" data-hl="stale">
          {'数据过时的程度（版本差）：按回答最旧的一段，平均 '}
          <b data-v="stale-mean">{arFmt(r.staleMean)}</b>
          {'、最大 '}
          <b data-v="stale-max">{String(r.staleMax)}</b>
          {'；按 token 平均 '}
          <b data-v="stale-tok">{arFmt(r.tokStaleMean)}</b>
        </p>
        <p className="arx__row-read" data-hl="partial">
          {'写到一半换了权重的回答：'}
          <b data-v="cross">{`${r.cross} / ${AR.K * AR.B}`}</b>
        </p>
        <p className="arx__row-read" data-hl="admit">
          {'放行：第 j 个请求（j 从 0 数）要 ⌊j/4⌋ ≤ v + η 才开始，v 是生成端的权重版本；现在 '}
          <b data-v="eta">{`η = ${eta}`}</b>
        </p>
      </div>
    </div>
  );
}

export default function AsyncExplorer() {
  return (
    <Explorable
      label="4 个生成槽和训练端的时间线：切换长尾、拖动 η、打开 partial rollout，看用时、利用率、版本差和换了权重的回答数"
      params={[
        { key: 'tail', label: '长尾', min: 0, max: AR_TAILS.length - 1, initial: 1, format: (v) => AR_TAIL_LABEL[AR_TAILS[v]] },
        { key: 'eta', label: 'η（最多落后几个版本）', min: AR_ETA.MIN, max: AR_ETA.MAX, initial: AR_ETA.INIT, format: (v) => String(v) },
        { key: 'partial', label: 'partial rollout', min: 0, max: 1, initial: 0, format: (v) => (v ? '开' : '关') },
      ]}
    >
      {({ tail, eta, partial }) => (
        <>
          <AsyncPlot tail={AR_TAILS[tail]} eta={eta} partial={partial === 1} />
          <p className="arx__note">{`24 个请求按编号依次放进空闲的槽，每 4 个是一次更新的 batch；一个槽每格写一个长度单位，三种长尾的平均长度都是 4。一次更新占训练端 3 格；训练端空着、第 k 个 batch 也写完了，才用版本 k − 1 的权重开始第 k 次更新，得到版本 k。版本差是消费这条数据的那次更新用的版本减去写它时的版本。partial rollout 关：新版本到了先不放新请求，等槽里的回答用旧权重写完再换；开：马上换，写到一半的回答接着用新权重写。权重同步和重算 KV cache 的时间都不算。示意。`}</p>
        </>
      )}
    </Explorable>
  );
}
```

版本差 0、1 用主色的深浅，2、3 用警示色的深浅；接着写的段是虚线框；换权重的时刻画成竖虚线。段之间各留 0.3 的缝，相邻的段分得开。最下面一行（换权重的图例和横轴的名字）的基线在画板下沿以上 4 个单位：`getBBox` 的高度含字的下伸部，Task 4 的 E2E 要求文字上下离画板的边至少 0.5（规划时第一版写在下沿以上 2 个单位，这条测试没过）。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/async-rollout.test.tsx`
Expected：`Tests  12 passed (12)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- AsyncExplorer（async-rollout：4 个生成槽和训练端的时间线、版本差、partial rollout） ---------- */
.arx .viz-svg { max-width: 640px; margin-inline: auto; }
.arx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .arx__tick, .viz-svg .arx__row { font-size: 9px; fill: var(--text-2); }
.viz-svg .arx__name { font-size: 10px; fill: var(--text); }
/* 版本差 0、1 用主色由浅到深，2、3 用警示色由浅到深 */
.arx__seg--s0 { fill: var(--accent); fill-opacity: 0.3; }
.arx__seg--s1 { fill: var(--accent); fill-opacity: 0.8; }
.arx__seg--s2 { fill: var(--warn); fill-opacity: 0.55; }
.arx__seg--s3 { fill: var(--warn); fill-opacity: 1; }
.arx__seg--resumed { stroke: var(--text); stroke-width: 0.8; stroke-dasharray: 2 1.2; }
.arx__seg[data-hl-on], .arx__key[data-hl-on] .arx__seg { stroke: var(--text); stroke-width: 1.4; stroke-dasharray: none; }
.arx__train rect { fill: var(--text-2); fill-opacity: 0.3; }
.viz-svg .arx__train text { font-size: 9px; fill: var(--text); }
.arx__train[data-hl-on] rect { fill-opacity: 0.5; }
.arx__switch { stroke: var(--text-2); stroke-width: 1; stroke-dasharray: 3 2; }
/* 版本差是 0、又不是接着写的段，和刻度、行名、竖虚线都不接指针 */
.arx__seg--s0:not([data-hl]), .arx__key:not([data-hl]), .arx__switch, .viz-svg .arx__tick, .viz-svg .arx__row, .viz-svg .arx__name, .viz-svg .arx__train text { pointer-events: none; }
.arx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.arx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.arx__read b { color: var(--accent); white-space: nowrap; }
.arx__row-read[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.arx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

训练块里的字是 `--text`，压在 `--text-2` 的半透明底上：平时不透明度 0.3，高亮时 0.5，两种主题下对比度都不低于 4.5（按 `tokens.css` 的颜色算，暗色的 `--surface` 上高亮时是 5.26；规划时第一版高亮写的是 0.6，暗色下只有 4.28）。段和柱子上不写字。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/async-rollout.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/10c-logs/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 12 条和第 24 条改 `src/lib/async-rollout.ts`，第 13 到 23 条改 `src/components/viz/AsyncExplorer.tsx`：
1. `Math.floor(next / B) <= vEng + eta` 改成 `Math.floor(next / B) < vEng + eta`（放行的条件少了等号）：`10 failed`
2. `if (slots[s] === null && !pending && next < n` 改成 `if (slots[s] === null && next < n`（partial rollout 关、等槽空的时候还在放新请求）：`2 failed`
3. `const staleness = versions.map((vs, j) => Math.floor(j / B) - vs[0]);` 改成 `const staleness = versions.map((vs, j) => Math.floor(j / B) - vs[vs.length - 1]);`（按回答最新的一段算版本差）：`3 failed`
4. `      vs.push(vEng);` 改成 `      vs.push(vs.length > 0 ? vs[0] : vEng);`（接着写的部分还记成旧版本）：`5 failed`
5. `    if (pending && slots.every((s) => s === null)) {` 改成 `    if (pending) {`（partial rollout 关时不等槽空就换权重）：`5 failed`
6. `.every(Boolean)) {` 改成 `.some(Boolean)) {`（batch 没写完训练端就开始）：`9 failed`
7. `    tokStaleMean: tok / busy,` 改成 `    tokStaleMean: tok / n,`（按 token 的平均除以请求数）：`3 failed`
8. `    util: busy / (S * t),` 改成 `    util: busy / t,`（利用率没有除以槽数）：`2 failed`
9. `    trainUtil: (K * TT) / t,` 改成 `    trainUtil: TT / t,`（训练端只算了一次更新）：`2 failed`
10. `const resumed = vs.length > 0 && vs[vs.length - 1] !== vEng;` 改成 `const resumed = vs[vs.length - 1] !== vEng;`（每个回答的第一段也算成接着写的）：`3 failed`
11. `stale: Math.floor(cur.j / B) - vEng,` 改成 `stale: Math.floor(cur.j / B) - vEng + 1,`（段的版本差多算 1）：`3 failed`
12. `(t / AR.MAXT)` 改成 `(t / (AR.MAXT + 1))`（横轴的比例尺不对）：`1 failed`
13. `className={\`arx__seg arx__seg--s${g.stale}` 改成 `className={\`arx__seg arx__seg--s${g.version}`（段按版本上色，不按版本差）：`2 failed`
14. `const ROWS = ['槽 1', '槽 2', '槽 3', '槽 4', '训练端'];` 改成 `const ROWS = ['训练端', '槽 1', '槽 2', '槽 3', '槽 4'];`（行名的顺序反了）：`1 failed`
15. `y={arY(AR.S)} width=` 改成 `y={arY(0)} width=`（训练端的块画到槽 1 那一行）：`1 failed`
16. `{ 'data-hl': 'partial' } : g.stale > 0 ? { 'data-hl': 'stale' }` 改成 `{ 'data-hl': 'stale' } : g.stale > 0 ? { 'data-hl': 'partial' }`（两种段的联动 key 对调）：`1 failed`
17. `(g > 0 ? { 'data-hl': 'stale' } : {})` 改成 `(g >= 0 ? { 'data-hl': 'stale' } : {})`（图例的 0 也接指针）：`1 failed`
18. `label: 'η（最多落后几个版本）'` 改成 `label: 'η'`（滑块的名字改了）：`1 failed`
19. `max: 1, initial: 0,` 改成 `max: 1, initial: 1,`（partial rollout 一开始就开）：`1 failed`
20. `<p className="arx__row-read" data-hl="stale">` 改成 `<p className="arx__row-read" data-hl="util">`（版本差那一行的联动 key 错了）：`1 failed`
21. `data-v={s.v} x1={arX(s.t)}` 改成 `data-v={s.v} x1={arX(s.t + 1)}`（竖虚线晚画一格）：`1 failed`
22. `要 ⌊j/4⌋ ≤ v + η 才开始` 改成 `要 ⌊j/4⌋ < v + η 才开始`（放行规则的读数写成严格小于）：`1 failed`
23. `<b data-v="stale-max">{String(r.staleMax)}</b>` 改成 `<b data-v="stale-max">{String(r.staleMean)}</b>`（最大版本差显示成平均）：`1 failed`
24. `    if (t >= maxTicks) throw` 改成 `    if (t > maxTicks) throw`（多跑一格才报错）：`1 failed`

第 1、2 条是放行错了（少了等号；partial rollout 关、等槽空的时候还在放新请求），第 3、4、11 条是版本差记错了，第 5、6 条是换权重和训练端开始的条件，第 7 到 9 条是读数的分母，第 24 条是防止停不下来的上限差一格。拖动三个滑块以后图跟着变，由 Task 4 的 E2E 查。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面插入一条（接在 `CurriculumExplorer` 后面）：

原文：

```yaml
  - `MlpBackpropStepper`（
```

改成：

```yaml
  - `AsyncExplorer`（async-rollout，`client:visible`）：Explorable，三个滑块（长尾：无、中、重；η：0 到 3；partial rollout：关、开）。4 个生成槽和 1 个训练端的离散时间模拟，时间按格算：24 个请求按编号依次放进空闲的槽，一个槽每格写一个长度单位，每 4 个请求是一次更新的 batch，三种长尾的平均长度都是 4；一次更新占训练端 3 格，训练端空着、第 k 个 batch 也写完了，才用版本 k − 1 开始第 k 次更新。第 j 个请求要等生成端的权重版本 v 满足 ⌊j/4⌋ ≤ v + η 才开始（η = 0 是同步）；partial rollout 关时，新版本到了先停止放行、等槽空了再换权重，开时马上换，写到一半的回答接着用新权重写；权重同步和重算 KV cache 的时间都不算。横轴固定 0 到 72 格；每段的颜色是版本差（消费它的更新用的版本 ⌊j/4⌋ 减去写它时的版本；0、1 主色由浅到深，2、3 警示色由浅到深），换了权重以后接着写的段加虚线框，训练端的块标着第几次更新，竖虚线是生成端换上新权重的时刻。读数是 6 次更新的用时、生成端和训练端的利用率、按回答最旧一段和按 token 的版本差、写到一半换了权重的回答数和放行规则。模拟在 `src/lib/async-rollout.ts`，和 `solutions/rl-gym/async_rollout.py` 的 `simulate` 同一套；`AsyncPlot`（`tail`、`eta`、`partial`）是不带滑块的那一部分（单元测试用）。联动 key：`util`（训练端的块、用时和利用率的读数）、`stale`（版本差不是 0 的段、图例的 1 到 3、版本差的读数）、`partial`（接着写的段、图例的虚线框、换了权重的回答数）、`admit`（放行规则的读数）。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `arx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  118 passed (118)`、`Tests  1019 passed (1019)`；pytest `802 passed`；`96 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`
Expected：`802 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1349 passed`、`11 skipped`（这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -hE '^\s*(//|/\*|\*)' src/lib/async-rollout.ts src/components/viz/AsyncExplorer.tsx tests/unit/async-rollout.test.tsx | command grep -owE "[A-Z][A-Z0-9]*[A-Z][A-Z0-9]*" | sort | uniq -c`
Expected：只有一行 `1 KV`（已登记的缩写；注释里没有别的全大写词）。

- [ ] **Step 10: 提交**

```bash
git add src/lib/async-rollout.ts src/components/viz/AsyncExplorer.tsx tests/unit/async-rollout.test.tsx src/styles/viz.css README.md
git commit -m "feat: AsyncExplorer for async-rollout (a discrete-time simulation of 4 generation slots and one trainer, with 24 requests of length 4 on average put into free slots in order and 4 of them per update, one length unit per slot per tick and 3 ticks per update, the k-th update starting when the trainer is free and the k-th batch is written, training with version k − 1 and giving version k; sliders for the tail of the lengths, none, some or heavy, for η from 0 to 3 and for partial rollout off or on; request j is admitted only when ⌊j/4⌋ ≤ v + η for the generation side's version v, η = 0 being synchronous; with partial rollout off a new version stops admission until the slots are empty, with it on the weights switch at once and half-written answers go on under the new ones; each segment is coloured by its version gap, the version of the update that uses it minus the version that wrote it, resumed segments framed dashed, the six updates drawn in the trainer row and the switches as dashed lines; the readouts give the ticks for six updates, the busy share of the slots and of the trainer, the mean and largest version gap by the oldest segment of each answer and the mean by token, the answers that switched weights and the admission rule; the twin of simulate in async_rollout.py)"
```

---

### Task 4: async-rollout 知识点（Python + NumPy 解法 + 页面 + E2E），rl-gym 模块的第九页；七页加指针，五页互为 related

**推荐模型：** standard（解法的模拟要和 Task 3 的 TS 一一对应；七个已有页面按原文替换，其中 tool-use-rl 是 10b 的页面；改两个已有的 E2E 断言）

**Files:**
- Create: `solutions/rl-gym/async_rollout.py`、`solutions/rl-gym/test_async_rollout.py`、`src/content/topics/rl-gym/async-rollout.mdx`、`tests/e2e/async-rollout.spec.ts`
- Modify: `src/content/topics/alignment-rl/train-inference-mismatch.mdx`（`mismatch-interview` 一题的最后一句、`related`）、`src/content/topics/alignment-rl/rl-scaling.mdx`（「异步的设置」一段、`related`）、`src/content/topics/alignment-rl/kl-estimators.mdx`（「推导」里 off-policy 那一段、`related`）、`src/content/topics/reasoning/r1-style-rl.mdx`（Kimi k1.5 那一条）、`src/content/topics/inference/continuous-batching.mdx`（「为什么 RL 要关心」一段、`related`）、`src/content/topics/rl-basics/on-off-policy.mdx`（「异步和训推不一致」那一条、`related`）、`src/content/topics/rl-gym/tool-use-rl.mdx`（ReTool 沙箱池那一句，10b 页面）、`tests/e2e/continuous-batching.spec.ts`、`tests/e2e/on-off-policy.spec.ts`（`related` 的断言）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 3 的 `AsyncExplorer`（默认导出）和四个联动 key（`util`、`stale`、`partial`、`admit`）；正文引用的页面标题「on-policy、off-policy 与 offline RL」「重要性采样：无偏、方差与截断」「baseline、优势与方差缩减」「TRPO、自然梯度与 PPO 的由来」（rl-basics）、「训推不一致与修正」「RL scaling：ProRL 与 ScaleRL」「KL 估计器（k1/k2/k3）与 KL 放在哪里」「Continuous batching：迭代级调度与 chunked prefill」「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」（10a），以及 Task 2 的「难度筛选与课程：通过率、零优势组与 rollout 分配」。
- Produces：
  - 页面 `rl-gym/async-rollout`：标题「异步 rollout：长尾、过时数据与 decoupled PPO」，`order: 9`，6 道题 `asyncrl-waste`（计算）、`asyncrl-compare`（对比）、`asyncrl-staleness`（概念）、`asyncrl-decoupled`（概念）、`asyncrl-partial`（概念）、`asyncrl-code`（手撕）；`related: [train-inference-mismatch, rl-scaling, kl-estimators, continuous-batching, on-off-policy]`（Task 6 再加 `rl-frameworks`）。
  - `async_rollout.py`：区域外的 `S`、`B`、`K`、`TT`、`LENGTHS`、`check_inputs(lengths, eta)`；区域里的 `simulate(lengths, eta, partial, max_ticks=10_000)`（返回 `T`、`segs`、`updates`、`staleness`、`switches`、`cross`、`busy`、`util`、`train_util`、`stale_mean`、`stale_max`、`tok_stale_mean`，和 Task 3 的 `ArResult` 一一对应）、`decoupled_ppo_loss(logp, logp_prox, logp_behav, adv, eps=0.2)`。后面的任务不导入它。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-gym/test_async_rollout.py`：

```python
from fractions import Fraction

import numpy as np
import pytest

from async_rollout import B, K, LENGTHS, S, TT, check_inputs, decoupled_ppo_loss, simulate

# 每种设置的 (用时 T, 按回答的版本差之和, 最大版本差, 换了权重的回答数, 按 token 的版本差之和)，
# 和 tests/unit/async-rollout.test.tsx 的 TABLE 一样，本页「图示」一节的读数由它们算出
TABLE = {
    ("none", 0, False): (42, 0, 0, 0, 0),
    ("none", 0, True): (42, 0, 0, 0, 0),
    ("none", 1, False): (27, 20, 1, 0, 80),
    ("none", 1, True): (27, 20, 1, 20, 60),
    ("none", 2, False): (27, 20, 1, 0, 80),
    ("none", 2, True): (27, 20, 1, 20, 60),
    ("none", 3, False): (27, 20, 1, 0, 80),
    ("none", 3, True): (27, 20, 1, 20, 60),
    ("some", 0, False): (54, 0, 0, 0, 0),
    ("some", 0, True): (54, 0, 0, 0, 0),
    ("some", 1, False): (37, 20, 1, 0, 80),
    ("some", 1, True): (33, 20, 1, 6, 70),
    ("some", 2, False): (37, 22, 2, 0, 92),
    ("some", 2, True): (31, 26, 2, 9, 85),
    ("some", 3, False): (37, 22, 2, 0, 92),
    ("some", 3, True): (31, 26, 2, 9, 85),
    ("heavy", 0, False): (72, 0, 0, 0, 0),
    ("heavy", 0, True): (72, 0, 0, 0, 0),
    ("heavy", 1, False): (51, 20, 1, 0, 80),
    ("heavy", 1, True): (41, 20, 1, 3, 66),
    ("heavy", 2, False): (39, 30, 2, 0, 117),
    ("heavy", 2, True): (33, 36, 2, 6, 114),
    ("heavy", 3, False): (41, 26, 3, 0, 114),
    ("heavy", 3, True): (32, 37, 3, 6, 119),
}


@pytest.mark.parametrize("key", list(TABLE))
def test_every_setting_of_the_figure(key):
    tail, eta, partial = key
    r = simulate(LENGTHS[tail], eta, partial)
    T, stale_sum, stale_max, cross, tok_sum = TABLE[key]
    assert (r["T"], sum(r["stale"]), max(r["stale"]), r["cross"]) == (T, stale_sum, stale_max, cross)
    assert Fraction(r["stale_tok"]).limit_denominator(96) == Fraction(tok_sum, 96)
    # 24 个请求的长度加起来是 96：利用率是 96 / (4T)，训练端是 6 × 3 / T
    assert sum(len(vs) for vs in r["versions"]) == 96
    assert r["util"] == pytest.approx(24 / T, abs=1e-12)
    assert r["train_util"] == pytest.approx(18 / T, abs=1e-12)
    assert len(r["updates"]) == K and r["updates"][-1][1] == T
    assert [len(vs) for vs in r["versions"]] == LENGTHS[tail]


def test_the_initial_readouts_of_the_figure():
    r = simulate(LENGTHS["some"], 1, False)
    assert (r["T"], round(100 * r["util"], 1), round(100 * r["train_util"], 1)) == (37, 64.9, 48.6)
    assert (round(sum(r["stale"]) / 24, 2), max(r["stale"]), round(r["stale_tok"], 2), r["cross"]) == (0.83, 1, 0.83, 0)


def test_updates_and_switches_of_the_heavy_tail_at_eta_1():
    off = simulate(LENGTHS["heavy"], 1, False)
    on = simulate(LENGTHS["heavy"], 1, True)
    assert off["updates"] == [(9, 12), (12, 15), (21, 24), (30, 33), (39, 42), (48, 51)]
    assert off["switches"] == [(12, 1), (21, 2), (30, 3), (39, 4), (48, 5)]
    assert on["updates"] == [(9, 12), (12, 15), (21, 24), (24, 27), (33, 36), (38, 41)]
    # 开：新版本一到就换；关：第 2 版在 15 格就有了，等槽空到 21 格才换上
    assert on["switches"] == [(t1, k + 1) for k, (_, t1) in enumerate(on["updates"][:5])]
    assert off["updates"][1][1] == 15 and off["switches"][1][0] == 21


@pytest.mark.parametrize("tail", list(LENGTHS))
def test_eta_0_is_synchronous(tail):
    off = simulate(LENGTHS[tail], 0, False)
    on = simulate(LENGTHS[tail], 0, True)
    assert off["versions"] == on["versions"] and off["T"] == on["T"]
    assert all(s == 0 for s in off["stale"])
    assert all(len(set(vs)) == 1 for vs in off["versions"])


@pytest.mark.parametrize("key", list(TABLE))
def test_admission_and_the_staleness_bound(key):
    tail, eta, partial = key
    r = simulate(LENGTHS[tail], eta, partial)
    for j, vs in enumerate(r["versions"]):
        # 放行时 ⌊j/4⌋ ≤ v + η；版本差数的是版本，不超过 η，也不会是负的
        assert j // B <= vs[0] + eta
        assert all(0 <= j // B - x <= eta for x in vs)
        assert vs == sorted(vs)
    assert max(r["stale"]) <= eta


def test_the_bound_is_reached_and_counts_versions_not_ticks():
    assert max(simulate(LENGTHS["heavy"], 3, False)["stale"]) == 3
    assert max(simulate(LENGTHS["some"], 3, True)["stale"]) == 2
    r = simulate(LENGTHS["heavy"], 2, True)
    assert r["stale"] == [0, 0, 0, 0, 1, 1, 1, 1] + [2] * 16
    # 按回答取最旧的一段；按 token 平均时接着写的部分用的是新版本，所以更小
    assert r["stale"] == [j // B - vs[0] for j, vs in enumerate(r["versions"])]
    assert r["stale_tok"] < sum(r["stale"]) / 24


@pytest.mark.parametrize("key", list(TABLE))
def test_partial_rollout_off_never_mixes_versions(key):
    tail, eta, partial = key
    r = simulate(LENGTHS[tail], eta, partial)
    mixed = sum(len(set(vs)) > 1 for vs in r["versions"])
    assert mixed == r["cross"]
    if not partial:
        assert mixed == 0
    if partial:
        # 开的时候换权重的时刻就是那次更新结束的时刻
        assert [t for t, _ in r["switches"]] == [t1 for _, t1 in r["updates"][:5]]


def test_partial_rollout_without_a_long_tail_saves_nothing():
    on = simulate(LENGTHS["none"], 1, True)
    off = simulate(LENGTHS["none"], 1, False)
    assert (on["T"], off["T"], on["cross"]) == (27, 27, 20)
    assert simulate(LENGTHS["heavy"], 2, True)["T"] < simulate(LENGTHS["heavy"], 2, False)["T"]


def test_rejects_bad_inputs():
    for eta in (-1, 1.5, True):
        with pytest.raises(ValueError):
            check_inputs(LENGTHS["some"], eta)
    with pytest.raises(ValueError):
        simulate(LENGTHS["some"][1:], 1, False)
    with pytest.raises(ValueError):
        simulate([0] + LENGTHS["some"][1:], 1, False)
    simulate(LENGTHS["some"], 0, False)
    with pytest.raises(RuntimeError):
        simulate(LENGTHS["heavy"], 0, False, max_ticks=71)
    assert simulate(LENGTHS["heavy"], 0, False, max_ticks=72)["T"] == 72
    assert (S, B, K, TT) == (4, 4, 6, 3)


def ppo_loss(logp, logp_old, adv, eps=0.2):
    ratio = np.exp(np.asarray(logp) - np.asarray(logp_old))
    return -float(np.mean(np.minimum(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)))


def test_decoupled_ppo_is_ppo_when_prox_is_behaviour():
    rng = np.random.default_rng(0)
    logp, logp_old, adv = rng.normal(-2, 0.3, 50), rng.normal(-2, 0.3, 50), rng.normal(0, 1, 50)
    assert decoupled_ppo_loss(logp, logp_old, logp_old, adv) == pytest.approx(ppo_loss(logp, logp_old, adv), abs=1e-12)


def test_the_weight_is_not_clipped_and_the_clip_is_around_prox():
    # π_prox/μ = 3，π_θ = π_prox：权重 3 原样乘上去，不裁剪
    logp = np.log([0.3, 0.3])
    assert decoupled_ppo_loss(logp, logp, np.log([0.1, 0.1]), np.array([1.0, 1.0])) == pytest.approx(-3.0)
    # π_θ/μ = 2 但 π_θ/π_prox = 1：裁剪只看后者，所以不裁；按 μ 裁剪会得到 −1.2
    logp, prox, behav = np.log([0.4]), np.log([0.4]), np.log([0.2])
    assert decoupled_ppo_loss(logp, prox, behav, np.array([1.0])) == pytest.approx(-2.0)
    assert ppo_loss(logp, behav, np.array([1.0])) == pytest.approx(-1.2)
    # π_θ/π_prox = 2：A > 0 时裁到 1.2，再乘权重 2
    assert decoupled_ppo_loss(np.log([0.8]), prox, behav, np.array([1.0])) == pytest.approx(-2.4)
    # A < 0 时 min 取没裁剪的一边：−2 × 2
    assert decoupled_ppo_loss(np.log([0.8]), prox, behav, np.array([-1.0])) == pytest.approx(4.0)


def grad(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def test_the_gradient_is_zero_outside_the_trust_region_and_scaled_by_the_weight_inside():
    prox = np.log(np.full(4, 0.5))
    behav = np.log(np.array([0.25, 0.25, 0.5, 0.5]))  # 权重 π_prox/μ：2、2、1、1
    adv = np.array([1.0, 1.0, -1.0, -1.0])
    # ρ = π_θ/π_prox：1.25 和 1.15（A > 0，两边各一个），0.75 和 0.85（A < 0，两边各一个）
    rho = np.array([1.25, 1.15, 0.75, 0.85])
    logp = prox + np.log(rho)
    g = grad(lambda x: decoupled_ppo_loss(x, prox, behav, adv), logp)
    w = np.exp(prox - behav)
    # 对 log π_θ 求导：没裁剪时是 −w ρ A / N；越过 1 + ε（A > 0）或 1 − ε（A < 0）以后是 0
    assert g[0] == pytest.approx(0.0, abs=1e-8)
    assert g[1] == pytest.approx(-w[1] * rho[1] * adv[1] / 4, rel=1e-6)
    assert g[2] == pytest.approx(0.0, abs=1e-8)
    assert g[3] == pytest.approx(-w[3] * rho[3] * adv[3] / 4, rel=1e-6)
    # 梯度和 π_prox/μ 成正比：去掉权重，第 2 个分量就小一半
    g1 = grad(lambda x: decoupled_ppo_loss(x, prox, prox, adv), logp)
    assert g[1] == pytest.approx(2 * g1[1], rel=1e-6)
```

`TABLE` 和 Task 3 的单元测试是同一张 24 种设置的表，每种设置各有几条测试（用时和读数、放行规则逐格成立、版本差不超过 $\eta$）。decoupled PPO：$\pi_\text{prox} = \mu$ 时等于普通的 clip 目标；信任域两侧各取一个 token，用中心差分的数值梯度核对，信任域外的 token 梯度是 0；$\pi_\text{prox}/\mu$ 这一项不裁剪。都不计时。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-gym/test_async_rollout.py`
Expected：`ModuleNotFoundError: No module named 'async_rollout'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-gym/async_rollout.py`：

```python
"""async-rollout 的手撕：异步 rollout 的离散时间模拟，和 decoupled PPO 的目标。

纯 Python 和 NumPy。模拟和 src/lib/async-rollout.ts 一一对应，本页「图示」一节的读数由它算出：
4 个生成槽、1 个训练端，时间按格算，一个槽每格写一个长度单位，一次更新占训练端 3 格；
一共 6 次更新，每次用 4 条轨迹。权重同步和重算 KV cache 的时间都不算。
"""

import numpy as np

S, B, K, TT = 4, 4, 6, 3
LENGTHS = {
    "none": [4] * 24,
    "some": [3, 4, 3, 6, 4, 3, 6, 3, 3, 6, 3, 4, 6, 3, 4, 3, 3, 4, 6, 3, 4, 3, 3, 6],
    "heavy": [2, 3, 2, 9, 3, 2, 9, 2, 2, 9, 2, 3, 9, 2, 3, 2, 2, 3, 9, 2, 3, 2, 2, 9],
}


def check_inputs(lengths, eta):
    if not isinstance(eta, int) or isinstance(eta, bool) or eta < 0:
        raise ValueError("eta must be an integer >= 0")
    if len(lengths) != K * B or any(not isinstance(x, int) or x < 1 for x in lengths):
        raise ValueError("need 24 positive integer lengths")


# @region:main
def simulate(lengths, eta, partial, max_ticks=10_000):
    # @step:1 第 k 次更新（k 从 1 数）用第 k 个 batch 的 4 个请求，用版本 k − 1 训练，得到版本 k
    check_inputs(lengths, eta)
    n = K * B
    slots = [None] * S  # 每个槽：[请求编号, 还剩的长度]
    versions = [[] for _ in range(n)]  # 每个请求每个长度单位用的版本
    done = [False] * n
    v = v_eng = 0  # 训练端最新的版本、生成端正在用的版本
    pending = False
    trainer = None  # 这次更新还剩几格
    updates, switches = [], []
    nxt = t = 0
    while True:
        if t >= max_ticks:  # 参数不对时停不下来；长尾重、η = 0 正好要 72 格
            raise RuntimeError("the simulation does not end")
        # @step:2 新版本到了：partial rollout 开时马上换，写到一半的回答接着用新权重写
        # 关时先停止放行，等槽里的回答用旧权重写完再换
        if v_eng != v:
            if partial:
                v_eng = v  # @hl:partial
                switches.append((t, v))
            else:
                pending = True
        if pending and all(s is None for s in slots):
            v_eng, pending = v, False
            switches.append((t, v))
        k = len(updates)
        if trainer is None and k < K and all(done[k * B : (k + 1) * B]):
            trainer = TT  # 训练端空着、第 k + 1 个 batch 也写完了
            updates.append((t, t + TT))
        # @step:3 放行：第 j 个请求要 ⌊j/B⌋ ≤ v_eng + η 才开始（AReaL 的式 3）
        # ⚠️ η = 0 就是同步：下一个 batch 要等新版本到了才开始写
        for s in range(S):
            if slots[s] is None and not pending and nxt < n and nxt // B <= v_eng + eta:  # @hl:admit
                slots[s] = [nxt, lengths[nxt]]
                nxt += 1
        # @step:4 这一格：每个忙的槽写一个长度单位，记下用的版本
        for cur in slots:
            if cur is not None:
                versions[cur[0]].append(v_eng)
        if trainer is not None:
            trainer -= 1
        t += 1
        for s, cur in enumerate(slots):
            if cur is not None:
                cur[1] -= 1
                if cur[1] == 0:
                    done[cur[0]] = True
                    slots[s] = None
        if trainer == 0:
            v, trainer = v + 1, None
            if v == K:
                break
    # @step:5 版本差数的是版本，不是格：消费它的更新用的版本 ⌊j/B⌋ 减去写它时的版本
    # 💡 按回答取最旧的一段；按 token 平均时，接着写的部分用的是新版本
    stale = [j // B - vs[0] for j, vs in enumerate(versions)]  # @hl:stale
    busy = sum(len(vs) for vs in versions)
    return {
        "T": t,
        "util": busy / (S * t),  # @hl:util
        "train_util": K * TT / t,
        "stale": stale,
        "stale_tok": sum(j // B - x for j, vs in enumerate(versions) for x in vs) / busy,
        "cross": sum(len(set(vs)) > 1 for vs in versions),
        "versions": versions,
        "updates": updates,
        "switches": switches,
    }


def decoupled_ppo_loss(logp, logp_prox, logp_behav, adv, eps=0.2):
    # @step:6 decoupled PPO：μ 是写这些 token 的旧权重（behaviour），π_prox 是这次更新开始前的权重
    # ⚠️ 只裁剪 ρ = π_θ/π_prox；π_prox/μ 是乘在外面的重要性权重，不裁剪，也和 θ 无关
    w = np.exp(np.asarray(logp_prox) - np.asarray(logp_behav))
    ratio = np.exp(np.asarray(logp) - np.asarray(logp_prox))
    surr = np.minimum(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)
    return -float(np.mean(w * surr))
# @endregion
```

区域里每行不超过 91 列（汉字按两列算），1280 下代码框不横向滚动。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-gym/test_async_rollout.py`
Expected：`83 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-gym/test_async_rollout.py`（在仓库根目录跑，CI 版本的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`83 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/rl-gym/test_async_rollout.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/rl-gym/async_rollout.py .superpowers/sdd/10c-logs/async_rollout.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. `stale = [j // B - vs[0] for j, vs in enumerate(versions)]  # @hl:stale` 改成 `stale = [len(vs) - 1 for j, vs in enumerate(versions)]  # @hl:stale`（数的是写了几格，不是版本）：`51 failed`
2. `stale = [j // B - vs[0] for j, vs in enumerate(versions)]  # @hl:stale` 改成 `stale = [j // B - vs[-1] for j, vs in enumerate(versions)]  # @hl:stale`（按最新的一段算版本差）：`10 failed`
3. `                versions[cur[0]].append(v_eng)` 改成 `                versions[cur[0]].append(versions[cur[0]][0] if versions[cur[0]] else v_eng)`（partial rollout 接着写的部分还记成旧版本）：`11 failed`
4. `nxt // B <= v_eng + eta:  # @hl:admit` 改成 `nxt // B < v_eng + eta:  # @hl:admit`（放行的条件少了等号）：`38 failed`
5. `if slots[s] is None and not pending and nxt < n` 改成 `if slots[s] is None and nxt < n`（等槽空的时候还在放新请求）：`4 failed`
6. `        if pending and all(s is None for s in slots):` 改成 `        if pending:`（partial rollout 关时不等槽空就换权重）：`21 failed`
7. `"util": busy / (S * t),  # @hl:util` 改成 `"util": busy / t,  # @hl:util`（利用率没有除以槽数）：`25 failed`
8. `for x in vs) / busy,` 改成 `for x in vs) / (K * B),`（按 token 的平均除以请求数）：`20 failed`
9. `    ratio = np.exp(np.asarray(logp) - np.asarray(logp_prox))` 改成 `    ratio = np.exp(np.asarray(logp) - np.asarray(logp_behav))`（按行为策略裁剪）：`2 failed`
10. `    return -float(np.mean(w * surr))` 改成 `    return -float(np.mean(surr))`（丢掉 π_prox/μ 的权重）：`2 failed`
11. `    w = np.exp(np.asarray(logp_prox) - np.asarray(logp_behav))` 改成 `    w = np.clip(np.exp(np.asarray(logp_prox) - np.asarray(logp_behav)), 1 - eps, 1 + eps)`（权重也裁剪）：`2 failed`
12. `np.clip(ratio, 1 - eps, 1 + eps)` 改成 `np.minimum(ratio, 1 + eps)`（只裁上界）：`2 failed`
13. `    surr = np.minimum(` 改成 `    surr = np.maximum(`（min 写成 max）：`3 failed`
14. `    if not isinstance(eta, int) or isinstance(eta, bool) or eta < 0:` 改成 `    if eta < 0:`（η 是小数或 True 也放过）：`1 failed`
15. `any(not isinstance(x, int) or x < 1 for x in lengths)` 改成 `any(x < 0 for x in lengths)`（长度是 0 也放过）：`1 failed`
16. `all(done[k * B : (k + 1) * B])` 改成 `any(done[k * B : (k + 1) * B])`（batch 没写完训练端就开始）：`31 failed`
17. `            trainer = TT  # 训练端空着、第 k + 1 个 batch 也写完了` 改成 `            trainer = TT - 1  # 训练端空着、第 k + 1 个 batch 也写完了`（一次更新少算一格）：`41 failed`
18. `        if t >= max_ticks:` 改成 `        if t > max_ticks:`（多跑一格才报错）：`1 failed`

模拟的几条和 Task 3 的第 1 到 11 条是同一类错误（放行、换权重、版本差、分母），两边的测试都抓得住；后面几条是 decoupled PPO 的裁剪和权重。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/async-rollout.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/async-rollout/';
const TITLE = '「异步 rollout：长尾、过时数据与 decoupled PPO」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  util: ['"util": busy / (S * t),'],
  stale: ['stale = [j // B - vs[0] for j, vs in enumerate(versions)]'],
  partial: ['v_eng = v'],
  admit: ['if slots[s] is None and not pending and nxt < n and nxt // B <= v_eng + eta:'],
} as const;
/** 初始状态（长尾中、η = 1、partial rollout 关）每个 key 在图里挂了几个元素：util 是 6 个训练块和一行读数，stale 是 20 段、图例的 1 到 3 和一行读数 */
const IN_FIG = { util: 7, stale: 24, partial: 2, admit: 1 } as const;
const S = { tail: '长尾', eta: 'η（最多落后几个版本）', partial: 'partial rollout' } as const;

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

const slider = (fig: Locator, k: keyof typeof S) => fig.getByRole('slider', { name: S[k], exact: true });
const reads = (fig: Locator) => Promise.all(['T', 'util', 'train', 'stale-mean', 'stale-max', 'stale-tok', 'cross', 'eta'].map((k) => fig.locator(`[data-v="${k}"]`).textContent()));

test('the middle tail at η = 1 with partial rollout off takes 37 ticks, and all three sliders move the timeline and the readouts', async ({ page }) => {
  test.slow();
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const box = fig.locator('.arx');
  await expect(box).toHaveAttribute('data-tail', 'some');
  await expect(box).toHaveAttribute('data-eta', '1');
  await expect(box).toHaveAttribute('data-partial', 'off');
  await expect(slider(fig, 'tail')).toHaveAttribute('aria-valuetext', '中');
  await expect(slider(fig, 'eta')).toHaveAttribute('aria-valuetext', '1');
  await expect(slider(fig, 'partial')).toHaveAttribute('aria-valuetext', '关');
  expect(await reads(fig)).toEqual(['37 格', '64.9%', '48.6%', '0.83', '1', '0.83', '0 / 24', 'η = 1']);
  await expect(fig.locator('.arx__train')).toHaveCount(6);
  await expect(fig.locator('.arx__seg[data-slot]')).toHaveCount(24);
  await expect(fig.locator('.arx__switch[data-v]')).toHaveCount(5);

  await slider(fig, 'tail').press('Home');
  await expect(box).toHaveAttribute('data-tail', 'none');
  await expect(slider(fig, 'tail')).toHaveAttribute('aria-valuetext', '无');
  expect(await reads(fig)).toEqual(['27 格', '88.9%', '66.7%', '0.83', '1', '0.83', '0 / 24', 'η = 1']);
  await slider(fig, 'tail').press('End');
  await expect(box).toHaveAttribute('data-tail', 'heavy');
  await expect(slider(fig, 'tail')).toHaveAttribute('aria-valuetext', '重');
  expect(await reads(fig)).toEqual(['51 格', '47.1%', '35.3%', '0.83', '1', '0.83', '0 / 24', 'η = 1']);
  await slider(fig, 'eta').press('Home');
  await expect(box).toHaveAttribute('data-eta', '0');
  await expect(slider(fig, 'eta')).toHaveAttribute('aria-valuetext', '0');
  expect(await reads(fig)).toEqual(['72 格', '33.3%', '25.0%', '0.00', '0', '0.00', '0 / 24', 'η = 0']);
  // 同步：每段的版本差都是 0
  await expect(fig.locator('.arx__seg[data-slot]:not(.arx__seg--s0)')).toHaveCount(0);
  await slider(fig, 'eta').press('End');
  await expect(box).toHaveAttribute('data-eta', '3');
  await expect(slider(fig, 'eta')).toHaveAttribute('aria-valuetext', '3');
  expect(await reads(fig)).toEqual(['41 格', '58.5%', '43.9%', '1.08', '3', '1.19', '0 / 24', 'η = 3']);
  await slider(fig, 'partial').press('End');
  await expect(box).toHaveAttribute('data-partial', 'on');
  await expect(slider(fig, 'partial')).toHaveAttribute('aria-valuetext', '开');
  expect(await reads(fig)).toEqual(['32 格', '75.0%', '56.3%', '1.54', '3', '1.24', '6 / 24', 'η = 3']);
  await expect(fig.locator('.arx__seg--resumed[data-slot]')).toHaveCount(9);
  await slider(fig, 'partial').press('Home');
  await expect(slider(fig, 'partial')).toHaveAttribute('aria-valuetext', '关');
  await expect(fig.locator('.arx__seg--resumed[data-slot]')).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('each linked line lights its segments, blocks and readouts, and pointing at the figure lights the line', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  for (const key of ['util', 'stale', 'partial', 'admit'] as const) {
    const fig = await open(page);
    const lines = page.locator(`${CODE} .ac__ln[data-hl="${key}"]`);
    await expect(lines, key).toHaveCount(LINES[key].length);
    for (const [i, text] of LINES[key].entries()) await expect(lines.nth(i), key).toContainText(text);
    await lines.first().scrollIntoViewIfNeeded();
    await point(lines.first().locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key] + LINES[key].length);
    await expect(fig.locator('[data-hl-on]'), key).toHaveCount(IN_FIG[key]);
  }
  let fig = await open(page);
  const block = fig.locator('.arx__train[data-k="2"]');
  await block.scrollIntoViewIfNeeded();
  await point(block.locator('rect'), mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.util[0]);
  const seg = fig.locator('.arx__seg[data-req="9"]');
  await point(seg, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.stale[0]);
  await expect(fig.locator('[data-hl-on]')).toHaveCount(IN_FIG.stale);
  const row = fig.locator('.arx__row-read[data-hl="admit"]');
  await point(row, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.admit[0]);
  // 打开 partial rollout 以后，接着写的段点亮换权重的那一行
  fig = await open(page);
  await slider(fig, 'tail').press('End');
  await slider(fig, 'partial').press('End');
  const resumed = fig.locator('.arx__seg--resumed[data-slot]').first();
  await resumed.scrollIntoViewIfNeeded();
  await point(resumed, mobile);
  await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toContainText(LINES.partial[0]);
  // 版本差是 0、又不是接着写的段不挂 key
  await expect(fig.locator('.arx__seg--s0:not(.arx__seg--resumed)[data-hl]')).toHaveCount(0);
});

test('the code is the simulator and the decoupled objective, and the page has six questions with one 对比 and one 手撕', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/async_rollout.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def simulate(lengths, eta, partial, max_ticks=10_000):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="计算"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="概念"]')).toHaveCount(3);
  const article = page.locator('.article');
  for (const t of [
    '「on-policy、off-policy 与 offline RL」那一页',
    '「重要性采样：无偏、方差与截断」那一页',
    '「TRPO、自然梯度与 PPO 的由来」那一页',
    '「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页',
    '「训推不一致与修正」那一页',
    '「Continuous batching：迭代级调度与 chunked prefill」那一页',
    '「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页',
  ])
    await expect(article).toContainText(t);
});

test('gaps 0 and 1 take the accent colour, 2 and 3 the warning colour, resumed segments and switches are dashed, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  await slider(fig, 'tail').press('End');
  await slider(fig, 'eta').press('End');
  await slider(fig, 'partial').press('End');
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'strokeDasharray') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  for (const [g, token] of [[0, '--accent'], [1, '--accent'], [2, '--warn'], [3, '--warn']] as const) {
    expect(await style(fig.locator(`.arx__key[data-gap="${g}"] rect`), 'fill'), String(g)).toBe(await tokenColor(page, token));
    await expect(fig.locator(`.arx__seg--s${g}[data-slot]`).first(), String(g)).toBeAttached();
  }
  expect(await style(fig.locator('.arx__seg--resumed[data-slot]').first(), 'strokeDasharray')).not.toBe('none');
  expect(await style(fig.locator('.arx__seg[data-slot]:not(.arx__seg--resumed)').first(), 'stroke')).toBe('none');
  expect(await style(fig.locator('.arx__switch[data-v]').first(), 'strokeDasharray')).not.toBe('none');
});

/** 出了画板的字，和相互压住的字 */
async function stray(fig: Locator): Promise<string[]> {
  return fig.locator('.arx svg').evaluate((svg: SVGSVGElement) => {
    const vb = svg.viewBox.baseVal;
    const out: string[] = [];
    const ts = [...svg.querySelectorAll<SVGTextElement>('text')];
    const bs = ts.map((t) => t.getBBox());
    // 左右各留 1.5 个单位；上下留 0.5：getBBox 的高度含字体的上下留白，比字形本身高，各平台的字体也不一样
    ts.forEach((t, i) => {
      const b = bs[i];
      if (b.x < vb.x + 1.5 || b.y < vb.y + 0.5 || b.x + b.width > vb.x + vb.width - 1.5 || b.y + b.height > vb.y + vb.height - 0.5) out.push(`画板：${t.textContent}`);
      for (let j = 0; j < i; j++) {
        const a = bs[j];
        if (a.x < b.x + b.width - 0.5 && b.x < a.x + a.width - 0.5 && a.y < b.y + b.height - 0.5 && b.y < a.y + a.height - 0.5) out.push(`${ts[j].textContent} 和 ${t.textContent}`);
      }
    });
    return out;
  });
}

test('the figure fits, and the labels stay on the board for every tail at both ends of η, with partial rollout off and on', async ({ page }) => {
  test.slow();
  const fig = await open(page);
  await expectFiguresFit(page);
  const box = fig.locator('.arx');
  for (const tk of ['Home', 'End'] as const) {
    await slider(fig, 'tail').press(tk);
    for (const ek of ['Home', 'End'] as const) {
      await slider(fig, 'eta').press(ek);
      for (const pk of ['Home', 'End'] as const) {
        await slider(fig, 'partial').press(pk);
        await expect(box).toHaveAttribute('data-partial', pk === 'Home' ? 'off' : 'on');
        expect(await stray(fig), `${tk} ${ek} ${pk}`).toEqual([]);
      }
    }
  }
  await expectFiguresFit(page);
});

test('seven pages point here, five list it as related, and async-rollout is the ninth page of rl-gym', async ({ page }) => {
  test.slow(); // 14 次跳转
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['continuous-batching', 'kl-estimators', 'on-off-policy', 'rl-scaling', 'train-inference-mismatch']);
  const back = ['alignment-rl/train-inference-mismatch/', 'alignment-rl/rl-scaling/', 'alignment-rl/kl-estimators/', 'inference/continuous-batching/', 'rl-basics/on-off-policy/'];
  for (const p of [...back, 'reasoning/r1-style-rl/', 'rl-gym/tool-use-rl/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
  }
  for (const p of back) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="rl-gym/async-rollout/"]'), p).toHaveCount(1);
  }
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 9)).toEqual(['rl-env-interface', 'verifiers', 'reward-shaping', 'code-env-hacking', 'tool-use-rl', 'multi-turn-credit', 'env-scaling', 'difficulty-curriculum', 'async-rollout']);
  await expect(page.locator('article[data-topic="async-rollout"]')).toContainText('6 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 3 的结构数（初始状态是长尾中、$\eta = 1$、partial rollout 关）：`util` 是 6 个训练块和一行读数共 7 个，`stale` 是 20 段、图例的 1 到 3 和一行读数共 24 个，`partial` 是图例和一行读数 2 个（初始状态没有接着写的段），`admit` 是一行读数；代码各一行。「放得下」那条在三种长尾、$\eta$ 的两端、partial rollout 开关下用 `getBBox` 查文字不出画板（左右留 1.5、上下留 0.5，字的高度含上下伸部，各平台不同）。最后一条测试跳转 14 次，写了 `test.slow()`（Task 6 再加两次）。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改已有页面之前跑。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/async-rollout.spec.ts`
Expected：`96 page(s) built`；`12 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-gym/async-rollout.mdx`：

```mdx
---
title: 异步 rollout：长尾、过时数据与 decoupled PPO
module: rl-gym
order: 9
summary: 同步 RL 里一步的生成时间由最长的回答决定，生成和训练还要轮流等对方。异步的做法让生成端和训练端同时跑，代价是训练用的数据来自落后几个版本的权重。AReaL 用 η 限制最多落后几个版本，η 是 0 时就是同步；decoupled PPO 把写数据的旧策略和信任域的中心分开，裁剪只对当前策略和这次更新前的策略之比。partial rollout 让写到一半的回答换上新权重接着写，一条回答里就混了几个版本。
keyPoints:
  - '同步 RL 一步之内先生成再训练：一个 batch 的生成时间由最长的回答决定，短回答写完的槽空等；训练时生成端也空着。回答长度长尾越重，空等越多；本页「图示」一节长尾重、$\eta = 0$ 时 4 个槽只有三分之一的时间在写'
  - '异步：生成端和训练端同时跑，训练用的数据可能是几个版本以前的权重写的。版本差（数据过时的程度）数的是策略的版本，也就是更新的步数，不是时间。AReaL 只在 $\lfloor (N_r - 1)/B \rfloor \le i + \eta$ 时放行新的生成请求（式 3，$N_r$ 是算上这一条已经生成的轨迹数，$i$ 是当前版本，$B$ 是一次更新的 batch），$\eta = 0$ 就是同步'
  - 'decoupled PPO（AReaL §5.2）：行为策略 $\mu$ 是写这些 token 的旧权重，$\pi_\text{prox}$ 是这次更新开始前的权重；目标是 $\frac{\pi_\text{prox}}{\mu}\min(\rho \hat A, \mathrm{clip}(\rho, 1-\epsilon, 1+\epsilon)\hat A)$，$\rho = \pi_\theta/\pi_\text{prox}$。只裁剪 $\rho$，信任域以 $\pi_\text{prox}$ 为中心；$\pi_\text{prox}/\mu$ 论文里不裁剪，它和 $\theta$ 无关'
  - 'partial rollout：没写完的回答留到下一步接着写。Kimi k1.5 给每步一个 token 预算，超出的部分存进 replay buffer、下一轮接着写（§2.6.2）；AReaL 的生成端收到新权重就打断正在写的回答，丢掉旧权重算的 KV cache、用新权重重算后接着写（§4.1）；PipelineRL 换权重时保留旧的 KV cache（§5.1）。一条回答就混了几个版本，AReaL 的命题 1 说它等价于从某个行为策略整条采样'
  - '数怎么读：AReaL 摘要的「最多 2.77 倍」是 1.5B 数学（从 DeepSeek-R1 蒸馏的 Qwen 底座）、16 个节点（128 张 H800）上相对它自己的同步版本的训练用时，同一行相对 verl 是 2.27 倍；PipelineRL 摘要的约 2 倍是 128 张 H100 上相对每批数据更新 32 步的常规 RL，后者的吞吐是估出来的（§5）。系统的加速比只在作者测的模型、长度和集群上成立'
stats:
  - { value: "41.0 → 14.8", label: "AReaL 表 1：1.5B 数学、16 个节点，它自己的同步版本对异步版本的训练小时数" }
  - { value: "23.3 → 42.2", label: "AReaL 表 2：1.5B 数学、η = 4 时 AIME 2024，普通 PPO 对 decoupled PPO" }
  - { value: "1/3 → 3/4", label: "本页图示，长尾重：η = 0 对 η = 3 加 partial rollout 的生成槽利用率" }
questions:
  - id: asyncrl-waste
    type: 计算
    q: 同步 RL 里一步要等 $B$ 条回答都写完才训练。回答长度独立、在 1 到 10 上均匀分布，$B = 4$ 时生成槽在写的时间占比是多少？$B$ 变大呢？
    a: |
      - **一步的生成时间。** 每条回答占一个槽，同时开始写，一步的生成时间是最长的那条 $\max_i L_i$；槽在写的时间是 $\sum_i L_i$。占比的期望（长期平均）是 $\mathbb{E}[L]/\mathbb{E}[\max_i L_i]$。
      - **最大值的期望。** 非负整数的期望可以写成尾概率之和，$\Pr(\max_i L_i \ge m) = 1 - ((m-1)/10)^B$：

        $$
        \mathbb{E}[\max_i L_i] = \sum_{m=1}^{10} \Big(1 - \big(\tfrac{m-1}{10}\big)^4\Big)
        $$

        也就是 $10 - 15333/10^4 \approx 8.47$。$\mathbb{E}[L] = 5.5$，占比是 $5.5/8.47 \approx 0.65$：三成多的槽时间在空等最长的那条。
      - **$B$ 变大。** $\mathbb{E}[\max_i L_i]$ 往 10 走，占比往 $5.5/10 = 0.55$ 走。长度的分布越偏（多数短、少数很长），差得越多。
      - **还要加上训练。** 同步时训练端在生成期间空着，生成端在训练期间空着。本页「图示」一节长尾重、$\eta = 0$ 时 6 次更新用 72 格，4 个槽写了 96 格，占比 $96/288 = 1/3$；训练端占 $18/72 = 1/4$。
      - **同步时能做的。** 推理引擎里写完一条就能补一条新请求（见「Continuous batching：迭代级调度与 chunked prefill」那一页），但同步时一步只有这个 batch 的请求，没有可补的；截断过长的回答只是让最长的那条短一些。按组过滤要多采（见「难度筛选与课程：通过率、零优势组与 rollout 分配」那一页），多采的组也一样等最长的那条。要不等，就得让生成和训练错开（本页的异步），或者多发请求、够数就停（下面 `APRIL` 的做法）。
  - id: asyncrl-compare
    type: 对比
    q: 对照本页「图示」一节，同步、落后一个版本（$\eta = 1$）、落后更多版本（$\eta$ 更大）和 partial rollout 各省在哪里，代价是什么？
    a: |
      - **同步（$\eta = 0$）。** 生成一个 batch、训练一次、换权重，数据全是当前策略写的，on-policy。代价是两种空等：一步里短回答的槽等最长的那条，生成和训练轮流等对方。图里长尾重时 6 次更新用 72 格。
      - **落后一个版本（$\eta = 1$）。** 训练第 $k$ 次更新的同时，生成端已经在写第 $k + 1$ 个 batch，用的是版本 $k - 1$ 的权重；生成和训练重叠，第二种空等没了。数据落后一个版本，是轻微的 off-policy（见「on-policy、off-policy 与 offline RL」那一页），PPO 的比值要按写数据的权重算。图里长尾重、partial rollout 关时是 51 格，版本差最多 1。AsyncFlow 的「推迟一步更新参数」（§5.2.2）就是这一类，它在华为的 Ascend 芯片上相对 verl 平均吞吐 1.59 倍。
      - **落后更多版本（$\eta$ 更大）。** 允许生成端领先更多，长回答拖住的时候别的槽可以接着写后面的 batch。图里长尾重、关时 $\eta = 2$ 是 39 格；$\eta = 3$ 反而是 41 格：多放进来的长回答也要写完，排在后面的 batch 就晚了。版本差更大，AReaL 的表 2 里普通 PPO 在 $\eta = 4$ 时 AIME 2024 只有 23.3，换成 decoupled PPO 是 42.2。AReaL 建议用大一些的 $\eta$ 换吞吐（§5.1），数学任务默认 $\eta = 8$、代码 4（§7.1）。
      - **partial rollout。** 新版本一到就换，写到一半的回答接着用新权重写，生成端不用等槽空。图里长尾重、$\eta = 1$ 时从 51 格到 41 格；没有长尾时用时不变（都是 27 格），只是 24 个回答里 20 个混了两个版本。代价是一条回答由几个版本写成，比值要逐 token 按写它的版本算；AReaL 换权重时要丢掉旧的 KV cache 重算。
      - **怎么选。** 回答长度差不多时，$\eta = 1$ 已经拿到大部分好处；长尾重时 partial rollout 和较大的 $\eta$ 才有用，同时要 decoupled PPO 一类的修正。版本差按 token 平均比按回答算小：图里长尾重、$\eta = 3$ 加 partial rollout，按回答最旧的一段平均 1.54，按 token 是 1.24。
  - id: asyncrl-staleness
    type: 概念
    q: 异步 RL 里的数据过时（staleness）指什么，怎么数？为什么不能无限放宽？
    a: |
      - **数什么。** 一条数据由版本 $v$ 的权重写成，被第 $k$ 次更新用掉，这次更新开始前的版本是 $k - 1$，版本差是 $\Delta = (k - 1) - v$。数的是策略的版本，也就是更新的步数，不是墙钟时间：写得慢的回答在 partial rollout 关时版本差不变，开时后面的 token 反而更新。AReaL 没有给版本差下公式，只说 $\eta$ 是「每个训练 batch 允许的最大 staleness」，并且「η 限制的是按训练步数算的 staleness」（§7.4）。
      - **怎么限制。** AReaL 在提交新的生成请求时检查 $\lfloor (N_r - 1)/B \rfloor \le i + \eta$（式 3）：$N_r - 1$ 是这条请求的编号（从 0 数），$\lfloor (N_r - 1)/B \rfloor$ 是它要进的 batch，它最多比当前版本 $i$ 领先 $\eta$；组 batch 时先用旧的轨迹，缓冲区里的数据只用一次（§4.1、§5.1）。PipelineRL 没有这样的参数，它每步都在不停生成的同时更新权重，最大的滞后 $g_\text{max} = \lceil t_\text{gen}/t_\text{train}\rceil$ 由生成和训练的时间决定（§4）；「trainer 领先 $k$ 步就等」是 ScaleRL 的写法（见「RL scaling：ProRL 与 ScaleRL」那一页）。Laminar 每条轨迹用一个版本写完，版本差由生成用时自然决定，论文观察到的最大是 4（§2.4、§8.1）。
      - **为什么不能无限放宽。** 版本差越大，比值离 1 越远，重要性权重的方差越大（见「重要性采样：无偏、方差与截断」那一页），PPO 的 clip 也会把越来越多的 token 挡在信任域外。AReaL 的表 2（1.5B、数学、250 步，AIME 2024）：普通 PPO $\eta = 1, 2, 4, 8, 16, \infty$ 时是 41.8、40.0、23.3、35.7、35.8、34.0，不随 $\eta$ 单调；decoupled PPO 是 42.1、41.8、42.2、41.0、38.7、36.9，同步（$\eta = 0$）是 42.0。论文的结论是 $\eta \le 8$ 影响很小，$\eta \to \infty$ 仍然更差。
      - **吞吐的另一面。** AReaL 的图 5c 里，有效训练吞吐从 $\eta = 0$ 的每秒 128.7k token 涨到 $\eta = 1$ 的 269.3k、$\eta = 8$ 的 371.7k，之后涨得很少。

      **追问：版本差之外还有什么让数据过时？** 2026 年的 `SAT`（2607.18722，9 位作者，只看了摘要）说，过时来自策略滞后、推理引擎的延迟和 MoE 的路由，几者叠加；它认为 PPO 的 clip「只管住了采到的、往外走的更新」，只是信任域的一个采样替代；做法是用采到的 log 比值当过时程度的代理，找出每个 batch 里偏离最大的那一截，只收紧 PPO 区间按符号选中的那一端。摘要说在 `Qwen3-30B-A3B-Base`、`SGLang` 加 `Megatron` 的完全异步设置下，它和 `GSPO`、R3（MoE 路由回放，见「训推不一致与修正」那一页）合用时，滞后 1 和 8 的 AIME 2024 avg@8 是 35.83 和 34.79。2026 年的 `COPC`（2610.09597，10 位作者，只看了摘要）指出优势估计也会过时：用行为策略接着写的部分算出的优势本身就带着偏差，它叫 advantage staleness；方法是 actor–critic，对 TD 残差做两侧裁剪的比值加权，摘要说在工具调用的数学推理和搜索上最好，64 步的滞后下仍然有效，每步用时比同步 PPO 快 1.7 倍。
  - id: asyncrl-decoupled
    type: 概念
    q: AReaL 的 decoupled PPO 和普通 PPO 有什么不同？行为策略、proximal policy 各是什么，裁剪的是哪个比值？
    a: |
      - **普通 PPO。** 比值是 $\pi_\theta/\pi_\text{old}$，$\pi_\text{old}$ 既是写数据的策略，也是信任域的中心（见「TRPO、自然梯度与 PPO 的由来」那一页）。异步时写数据的是落后几个版本的权重，用它当中心，会把当前策略往旧的、差的策略拉（AReaL §5.2）。
      - **decoupled PPO。** 借自 Hilton 等（2110.00641），把两者分开：行为策略 $\mu$（论文记作 $\pi_\text{behav}$）是写这些 token 的权重，$\pi_\text{prox}$ 是这次更新开始前的权重，每个 token 的目标是

        $$
        \begin{aligned}
        w_t \min\big(&\rho_t \hat A_t, \\
        &\mathrm{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon)\hat A_t\big)
        \end{aligned}
        $$

        对 $\mu$ 采到的 token 求和、取期望。其中 $w_t = \pi_\text{prox}(a_t)/\mu(a_t)$，$\rho_t = \pi_\theta(a_t)/\pi_\text{prox}(a_t)$。只裁剪 $\rho_t$，信任域以 $\pi_\text{prox}$ 为中心；$w_t$ 乘在整个 $\min$ 外面，论文里不裁剪、不截断。
      - **$\pi_\text{prox}$ 怎么来。** Hilton 等维护参数的指数滑动平均，AReaL 说这对大模型太贵，直接用每次更新前的参数：一个 batch 到了以后，用当前参数重算一遍 token 的概率（§5.2），这要对整个 batch 多做一次前向。
      - **和 PPO 的关系。** $\pi_\text{prox} = \mu$ 时 $w_t = 1$，就是 $\pi_\text{old} = \mu$ 的普通 PPO（这是代入得到的，论文没有这样写）；论文说的是 $\eta = 0$ 时系统退化成同步 RL。$w_t$ 和 $\theta$ 无关，梯度是普通 PPO 的梯度乘上 $w_t$，被裁剪的 token 梯度是 0。
      - **和训推不一致的修正。** 「训推不一致与修正」那一页的 TIS 也是一个乘在 clip 目标外面的权重，那里修的是推理引擎和训练引擎的数值差，并且截断到 $C$；这里的 $w_t$ 修的是版本差。异步训练里两种差异同时存在。KL 项也一样，要乘重要性权重，或者把 KL 锚在采样策略上，见「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页。
      - **数。** 表 2 里 $\eta = 4$ 时普通 PPO 23.3、decoupled PPO 42.2；$\eta = 0$ 的同步是 42.0（1.5B、数学、AIME 2024）。

      **追问：重要性权重加了正则以后，baseline 还能随便减吗？** 2026 年的 2610.22263（2 位作者，只看了摘要）说，异步的版本差和训推不一致都让学习变成 off-policy；重要性权重被正则化（截断、裁剪）以后，加权的策略梯度不再对 reward 的常数平移不变，组内平均当 baseline 在逐 token 的权重下一般会带来偏差。这一篇的要点在「baseline、优势与方差缩减」那一页。
  - id: asyncrl-partial
    type: 概念
    q: partial rollout 是什么？Kimi k1.5、AReaL、PipelineRL 和 `APRIL` 的做法有什么不同？
    a: |
      - **想解决什么。** 长尾：少数很长的回答拖住整步。partial rollout 是没写完的回答留到下一步接着写，不让一条长回答占着资源等它写完。
      - **Kimi k1.5（§2.6.2）。** 每条回答每轮有固定的 token 预算，超出的部分存进 replay buffer，下一轮接着写；一条回答可以跨好几轮，只有当前这一轮的片段要按当前策略算，之前的片段从缓冲区复用。论文说训练时「某些片段」可以不算进 loss，没说是哪些；也没有重要性权重的修正。论文管自己的框架叫迭代式的同步 RL（§2.6.1）。
      - **AReaL（§4.1）。** 训练端发来新权重时，生成端打断所有正在写的回答，丢掉旧权重算的 KV cache，用新权重重算后接着写，直到下一次打断或写完。一条回答就由几个版本写成；命题 1 说存在一个行为策略，让这样打断着写等价于整条从它采样。§7.5 说打断式的生成在 4 个节点上让 1.5B、7B 的吞吐分别多 12%、17%。
      - **PipelineRL（§4、§5.1）。** 每次优化步之后把新权重推给生成端，生成端只短暂停一下，用新权重和旧的 KV cache 接着写（in-flight 更新）。论文说保留旧 KV cache 比重算只多一点点偏离，所以选了更快的做法；§7 也说重算 KV cache 可以消掉这个风险，但吞吐会降。
      - **`APRIL`（§2.2）。** 多发请求（比如要 256 条、发 512 条），够数就停，没写完的留到下一步优先接着写；没有重要性权重，论文说混合策略写成的回答没有让训练变得不稳定。实验只用了 GRPO 和 DAPO、单节点 8 张卡，报告的是 `AMD MI300` 上的结果，平均吞吐多 22.5%（§3.2.1）。
      - **共同的代价。** 一条回答里的 token 来自不同版本，比值要逐 token 按写它的版本算，所以要存下生成时的 log 概率；`CoPRIS`（2511.05589）就是把各阶段存下的 log 概率拼起来算比值（式 6、式 8）。它的表 1 里，同步的 veRL 和它的训练用时之比是 1.58 到 1.94（1.5B 用 16 张 A800，7B、8B 用 32 张 H800）。本页「图示」一节没有长尾时，partial rollout 不省时间，只是多了混版本的回答。

      **追问：长尾的回答还能怎么处理？** 2026 年的 `TAILROLL`（2611.22206，8 位作者，只看了摘要）把浪费分成两种：分配不均（放置不匀、解码互相抢）和等最长的那条，说决定一步用时的常常是尾巴的长度，不是平均负载。它在 chunk 边界把正在解码的请求迁移到别的引擎、重新 prefill 一次接着写；一组 GRPO 的回答写完的够算优势了，就停掉剩下的、它们写出的部分不算进 loss。摘要说端到端的 RL 训练里 rollout 用时少 24% 到 34%，长 CoT 的 RL 每步用时少 21% 到 22%。
  - id: asyncrl-code
    type: 手撕
    q: 手撕：写一个异步 rollout 的离散时间模拟（生成槽、训练端、放行规则 η、partial rollout 的开关），算出用时、利用率和版本差；再写 decoupled PPO 的目标。
    a: |
      见本页「手撕」一节。要点：

      - `simulate` 每一格依次做五件事：新版本到了就换（partial rollout 关时先停止放行、等槽空）；训练端空着且下一个 batch 写完了就开始训练；按 $\lfloor j/B\rfloor \le v + \eta$ 放行新请求；每个忙的槽写一个长度单位并记下用的版本；写完的请求离开、训练完的更新产生新版本。
      - 版本差数的是版本：第 $j$ 个请求被第 $\lfloor j/B\rfloor + 1$ 次更新用掉，用这次更新开始前的版本 $\lfloor j/B\rfloor$ 减去它写时的版本。按回答取最旧的一段，按 token 逐个算；partial rollout 开时后者更小。
      - 放行规则保证每个 token 的版本差在 0 到 $\eta$ 之间；测试把三种长尾、四个 $\eta$、开关两档的 24 种设置的用时、版本差和混版本的回答数逐个核对。
      - `decoupled_ppo_loss` 的 $w = \exp(\log\pi_\text{prox} - \log\mu)$ 不裁剪，$\rho = \exp(\log\pi_\theta - \log\pi_\text{prox})$ 裁剪到 $[1 - \epsilon, 1 + \epsilon]$。$\pi_\text{prox} = \mu$ 时和普通 PPO 一样；$\pi_\theta/\mu = 2$、$\pi_\theta = \pi_\text{prox}$、$\hat A = 1$ 时不裁剪，目标是 2，按 $\mu$ 裁剪就错成 1.2。
      - 数值梯度：$\rho > 1 + \epsilon$ 且 $\hat A > 0$、$\rho < 1 - \epsilon$ 且 $\hat A < 0$ 的 token 梯度是 0，信任域里的 token 是 $-w\rho\hat A/N$，$N$ 是 token 数。
related: [train-inference-mismatch, rl-scaling, kl-estimators, continuous-batching, on-off-policy]
papers:
  - { title: "Batch size-invariance for policy optimization", arxiv: "2110.00641", year: 2021 }
  - { title: "Kimi k1.5: Scaling Reinforcement Learning with LLMs", arxiv: "2501.12599", year: 2025 }
  - { title: "AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning", arxiv: "2505.24298", year: 2025 }
  - { title: "AsyncFlow: An Asynchronous Streaming RL Framework for Efficient LLM Post-Training", arxiv: "2507.01663", year: 2025 }
  - { title: "APRIL: Active Partial Rollouts in Reinforcement Learning to Tame Long-tail Generation", arxiv: "2509.18521", year: 2025 }
  - { title: "PipelineRL: Faster On-policy Reinforcement Learning for Long Sequence Generation", arxiv: "2509.19128", year: 2025 }
  - { title: "Laminar: A Scalable Asynchronous RL Post-Training Framework", arxiv: "2510.12633", year: 2025 }
  - { title: "CoPRIS: Efficient and Stable Reinforcement Learning via Concurrency-Controlled Partial Rollout with Importance Sampling", arxiv: "2511.05589", year: 2025 }
  - { title: "Stale but Stable: Staleness-Adaptive Trust Regions for Stabilizing Asynchronous Reinforcement Learning", arxiv: "2607.18722", year: 2026 }
  - { title: "COPC: Coupled Off-Policy Correction for Asynchronous LLM Reinforcement Learning", arxiv: "2610.09597", year: 2026 }
  - { title: "Baselines and Score Centering in Policy Gradient Estimation", arxiv: "2610.22263", year: 2026 }
  - { title: "TAILROLL: Tail-Aware Rollout Acceleration for RL-Based LLM Post-Training", arxiv: "2611.22206", year: 2026 }
reviewed: false
updated: 2026-12-18
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import AsyncExplorer from '@/components/viz/AsyncExplorer';

## 直觉

RL 的一步是先用当前权重生成一批回答、判分，再用它们更新一次权重。同步地做，两件事轮流来：生成时训练端空着，训练时生成端空着。生成本身也在等：一个 batch 要等最长的那条回答写完，推理模型的回答长短差好几倍，先写完的槽只能空等。

异步的想法是让两边同时跑：训练端更新的同时，生成端已经在写下一批。这样训练用的数据就可能是几个版本以前的权重写的，是 off-policy 的数据（见「on-policy、off-policy 与 offline RL」那一页）。

<mark>异步 RL 用数据过时换吞吐：生成端最多领先训练端几个版本（AReaL 的 $\eta$），PPO 的信任域以这次更新前的权重为中心、再乘上一个修正版本差的重要性权重（decoupled PPO）；partial rollout 让写到一半的回答换上新权重接着写，长尾不再拖住整步，代价是一条回答里混了几个版本。</mark>

多轮的 agent 任务里，等的不只是生成，还有环境（工具调用、执行代码、跑测试，见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页），长尾更重。

## 图示

<AsyncExplorer client:visible />

4 个生成槽和 1 个训练端，时间按格算：24 个请求按编号 $j = 0, 1, \dots, 23$ 依次放进空闲的槽，一个槽每格写一个长度单位，每 4 个请求是一次更新的 batch（$B = 4$），三种长尾的平均长度都是 4；一次更新占训练端 3 格，第 $k$ 次更新用版本 $k - 1$ 的权重训练、得到版本 $k$。第 $j$ 个请求要等生成端的权重版本 $v$ 满足 $\lfloor j/4 \rfloor \le v + \eta$ 才开始，$\eta = 0$ 是同步。partial rollout 关时，新版本到了先停止放行，等槽里的回答用旧权重写完再换；开时马上换，写到一半的回答接着用新权重写。每段的颜色是它的版本差：消费它的那次更新用的版本 $\lfloor j/4 \rfloor$ 减去写它时的版本。读数是 6 次更新的用时、生成端和训练端在忙的时间占比、按回答最旧的一段和按 token 的平均版本差、写到一半换了权重的回答数。电脑上把鼠标移到某一段、训练端的块或某一行读数上（手机上点一下），对应的段、读数和「手撕」里算它的那一行一起高亮。

示意：长度是本页编的，权重同步、重算 KV cache 和判分的时间都不算，batch 按请求的编号组成；真实的系统里先写完的短回答可以先进 batch（AReaL 组 batch 时先用旧的轨迹，§5.1）。

## 推导

**记号。** 一次更新用 $B$ 条轨迹；第 $j$ 个请求（从 0 数）进第 $\lfloor j/B \rfloor + 1$ 次更新，这次更新开始前的版本是 $\lfloor j/B \rfloor$。写它时生成端的版本是 $v_j$，版本差 $\Delta_j = \lfloor j/B \rfloor - v_j$。行为策略 $\mu$ 是写数据的权重，$\pi_\text{prox}$ 是这次更新开始前的权重，$\pi_\theta$ 是正在更新的权重，$\hat A$ 是优势，$\epsilon$ 是 clip 的范围。

**同步的空等。** $B$ 条回答长度独立同分布，一步的生成时间是 $\max_i L_i$，生成槽在写的时间占比的长期平均是

$$
\frac{\mathbb{E}[L]}{\mathbb{E}[\max_i L_i]}
$$

1 到 10 上均匀分布、$B = 4$ 时是 $5.5/8.47 \approx 0.65$。训练时生成端也空着，图里长尾重、$\eta = 0$ 时只剩 $1/3$。

**放行规则限住版本差。** 请求 $j$ 在 $\lfloor j/B \rfloor \le v_j + \eta$ 时才放行，所以

$$
0 \le \Delta_j = \lfloor j/B \rfloor - v_j \le \eta
$$

下界是因为第 $\lfloor j/B \rfloor + 1$ 次更新开始前，生成端不会有比 $\lfloor j/B \rfloor$ 更新的版本。partial rollout 开时，接着写的部分用的是更新的版本，每个 token 的版本差也在 0 到 $\eta$ 之间，按 token 平均比按回答（最旧的一段）小。

**为什么 $\eta$ 大了用时还可能变长。** 放行只看编号，不看长度：$\eta$ 大了，后面 batch 里的长回答更早占住槽，排在它后面的请求反而晚开始。图里长尾重、partial rollout 关时 $\eta = 2, 3$ 分别是 39 格、41 格。

**decoupled PPO。** 每个 token 的目标是

$$
w_t \min\big(\rho_t \hat A_t,\ \mathrm{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon)\hat A_t\big)
$$

$$
w_t = \frac{\pi_\text{prox}(a_t)}{\mu(a_t)}, \quad \rho_t = \frac{\pi_\theta(a_t)}{\pi_\text{prox}(a_t)}
$$

对 $\mu$ 下的期望来说，$w_t \rho_t = \pi_\theta/\mu$ 是完整的重要性权重；clip 只管 $\rho_t$，所以每次更新离 $\pi_\text{prox}$ 不远，不管数据落后几个版本。$w_t$ 不依赖 $\theta$，对 $\log \pi_\theta(a_t)$ 求导，信任域里是 $w_t \rho_t \hat A_t$，被裁剪时是 0。

**混版本的行为策略。** 一条回答前 $t_1$ 个 token 由版本 $v$ 写、之后由 $v + 1$ 写，它的概率是两段的条件概率相乘，行为策略就是这个乘积（PipelineRL 式 8；AReaL 命题 1 说这样的行为策略存在）。所以逐 token 的 $\mu(a_t)$ 要用写这个 token 时的版本算，生成时把 log 概率存下来就够了。PipelineRL 保留旧的 KV cache 时，新版本的 token 是在旧版本算的 KV 上写的，这个行为策略只是近似。

<Callout type="warn">
$w_t$ 不裁剪，版本差大时它的方差会很大；AReaL 的表 2 里 decoupled PPO 在 $\eta \to \infty$ 时也掉到 36.9。加速比只在作者测的模型、回答长度和集群上成立：AReaL 的 2.77 倍相对的是它自己的同步版本，PipelineRL 的基线吞吐是估的，Laminar 的 5.48 倍是 7B 数学、最多 256 张卡上相对 verl。
</Callout>

## 手撕

纯 Python 和 NumPy：`simulate` 是本页图里的模拟，`decoupled_ppo_loss` 是 decoupled PPO 的目标（取负号当 loss）。三种长尾的长度 `LENGTHS` 也在 `async_rollout.py` 里。测试把 24 种设置的用时、版本差和混版本的回答数逐个核对，检查放行规则和版本差的上界，用数值梯度检查信任域两侧的 token。

<AnnotatedCode src="rl-gym/async_rollout.py" region="main" />
```

数字的出处都写在句子里，读的版本：AReaL 2505.24298v5（摘要页和 PDF 的摘要措辞不同；「最多 2.77 倍」是 1.5B 数学、128 张 H800 上相对它自己的同步版本，同一行相对 verl 是 2.27 倍；decoupled PPO 是 §5.2 的式 4、式 5，放行规则是式 3），PipelineRL 2509.19128v2（约 2 倍的基线吞吐是估的，§5），Laminar 2510.12633v1，Kimi k1.5 2501.12599v4（§2.6.1、§2.6.2），APRIL 2509.18521v3，CoPRIS 2511.05589v1，AsyncFlow 2507.01663v2，decoupled PPO 的出处 2110.00641。$\pi_\text{prox} = \mu$ 时 decoupled PPO 等于 PPO 是本页推的，论文没有写，页面说了。图里的数是 `src/lib/async-rollout.ts` 算的，图注写了「示意」。2026 年 6 月以后的四篇（2607.18722、2610.09597、2610.22263、`TAILROLL` 2611.22206）只出现在「追问」的答案里，写作「2026 年的 …（N 位作者，只看了摘要）」。

- [ ] **Step 9: 七页的一句、已有的 E2E 和 README**

`src/content/topics/alignment-rl/train-inference-mismatch.mdx`，interview 一题的最后一句：

原文：

```markdown
异步 RL 的系统设计不在本页展开。
```

改成：

```markdown
异步 RL 的系统设计见「异步 rollout：长尾、过时数据与 decoupled PPO」那一页。
```

`src/content/topics/alignment-rl/train-inference-mismatch.mdx`，related 末尾加 async-rollout：

原文：

```yaml
related: [grpo-variants, kl-estimators, moe-basics, continuous-batching, activation-fp8-fp4]
```

改成：

```yaml
related: [grpo-variants, kl-estimators, moe-basics, continuous-batching, activation-fp8-fp4, async-rollout]
```

`src/content/topics/alignment-rl/rl-scaling.mdx`，「异步的设置」一段的最后一句：

原文：

```markdown
生成端落后几步，训练用的数据就来自旧策略，是轻微的 off-policy，见「on-policy、off-policy 与 offline RL」那一页。
```

改成：

```markdown
生成端落后几步，训练用的数据就来自旧策略，是轻微的 off-policy，见「on-policy、off-policy 与 offline RL」那一页；放行规则、partial rollout 和 decoupled PPO 见「异步 rollout：长尾、过时数据与 decoupled PPO」那一页。
```

`src/content/topics/alignment-rl/rl-scaling.mdx`，related 末尾加 async-rollout（T2 加过 difficulty-curriculum）：

原文：

```yaml
related: [loss-aggregation, rlvr, rl-reasoning-boundary, on-off-policy, difficulty-curriculum]
```

改成：

```yaml
related: [loss-aggregation, rlvr, rl-reasoning-boundary, on-off-policy, difficulty-curriculum, async-rollout]
```

`src/content/topics/alignment-rl/kl-estimators.mdx`，「推导」里 off-policy 那一段的最后一句：

原文：

```markdown
把 KL 锚在采样策略上，这时 KL 限制的是每一步走多远，不再是离 reference 多远（见本页「面试追问」一节）。
```

改成：

```markdown
把 KL 锚在采样策略上，这时 KL 限制的是每一步走多远，不再是离 reference 多远（见本页「面试追问」一节）。异步生成时数据落后几个版本，见「异步 rollout：长尾、过时数据与 decoupled PPO」那一页。
```

`src/content/topics/alignment-rl/kl-estimators.mdx`，related 末尾加 async-rollout：

原文：

```yaml
related: [ppo-dpo-grpo, ppo-clip-gae, train-inference-mismatch, importance-sampling, maxent-rl]
```

改成：

```yaml
related: [ppo-dpo-grpo, ppo-clip-gae, train-inference-mismatch, importance-sampling, maxent-rl, async-rollout]
```

`src/content/topics/reasoning/r1-style-rl.mdx`，Kimi k1.5 那一条的末尾加一句，related 不变：

原文：

```markdown
把长 CoT 的能力转给短 CoT 模型。
```

改成：

```markdown
把长 CoT 的能力转给短 CoT 模型。partial rollouts 的做法见「异步 rollout：长尾、过时数据与 decoupled PPO」那一页。
```

`src/content/topics/inference/continuous-batching.mdx`，「为什么 RL 要关心」一段的最后一句：

原文：

```markdown
同一个输入两边算出的概率不同。这对训练的影响和修正见「训推不一致与修正」那一页。
```

改成：

```markdown
同一个输入两边算出的概率不同。这对训练的影响和修正见「训推不一致与修正」那一页。RL 的 rollout 还有长尾，同步时一步要等最长的那条回答，见「异步 rollout：长尾、过时数据与 decoupled PPO」那一页。
```

`src/content/topics/inference/continuous-batching.mdx`，related（多行写法）末尾加 async-rollout：

原文：

```yaml
  - train-inference-mismatch
  - pd-disaggregation
papers:
```

改成：

```yaml
  - train-inference-mismatch
  - pd-disaggregation
  - async-rollout
papers:
```

`src/content/topics/rl-basics/on-off-policy.mdx`，「异步和训推不一致」那一条的第一句：

原文：

```markdown
见「RL scaling：ProRL 与 ScaleRL」那一页里 PipelineRL 的异步设置。
```

改成：

```markdown
见「RL scaling：ProRL 与 ScaleRL」那一页里 PipelineRL 的异步设置。怎样限制数据落后几个版本、怎样修正，见「异步 rollout：长尾、过时数据与 decoupled PPO」那一页。
```

`src/content/topics/rl-basics/on-off-policy.mdx`，related 末尾加 async-rollout：

原文：

```yaml
related: [importance-sampling, td-q-learning, rl-scaling, dpo-variants]
```

改成：

```yaml
related: [importance-sampling, td-q-learning, rl-scaling, dpo-variants, async-rollout]
```

`src/content/topics/rl-gym/tool-use-rl.mdx`，ReTool 沙箱池那一句的后面，related 不变：

原文：

```markdown
只为解释器的输出补算。
```

改成：

```markdown
只为解释器的输出补算。工具调用让 rollout 更长、长短更不齐，生成和训练怎样错开见「异步 rollout：长尾、过时数据与 decoupled PPO」那一页。
```

`tests/e2e/continuous-batching.spec.ts`，「prefill-decode, train-inference-mismatch and pd-disaggregation point here」那个测试里 `related` 的个数：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(others.length);
```

改成：

```ts
  // 另外还有 rl-gym/async-rollout（它的 spec 查这一条）
  await expect(page.locator('#related a')).toHaveCount(others.length + 1);
```

`tests/e2e/on-off-policy.spec.ts`，「td-q-learning, actor-critic, rl-scaling, dpo-variants and importance-sampling point here」那个测试里 `related` 的个数：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(others.length);
```

改成：

```ts
  // 另外还有 rl-gym/async-rollout（它的 spec 查这一条）
  await expect(page.locator('#related a')).toHaveCount(others.length + 1);
```

`README.md`，「联动高亮」一条里各页用到的 key，接在 difficulty-curriculum 后面：

原文：

```markdown
各对 `difficulty_curriculum.py` 里 `zero_adv_prob`、`expected_group_var`、`oversample_factor` 和 `groups_to_send`、`band_keep_prob` 的 return）；
```

改成：

```markdown
各对 `difficulty_curriculum.py` 里 `zero_adv_prob`、`expected_group_var`、`oversample_factor` 和 `groups_to_send`、`band_keep_prob` 的 return）；async-rollout 的 `util`、`stale`、`partial`、`admit`（训练端的块和用时、利用率的读数，版本差不是 0 的段、图例的 1 到 3 和版本差的读数，接着写的段、图例的虚线框和换了权重的回答数，放行规则的读数，各对 `async_rollout.py` 里 `simulate` 算利用率、记版本差、partial rollout 换权重和放行条件的一行）；
```

`README.md`，「手撕代码」一节的解法清单，接在 `rl-gym/difficulty_curriculum.py` 后面：

原文：

```markdown
用 Beta 函数核对后验的矩，以及本页图里的读数）、
```

改成：

```markdown
用 Beta 函数核对后验的矩，以及本页图里的读数）、`rl-gym/async_rollout.py`（纯 Python 和 NumPy；4 个生成槽、1 个训练端的离散时间模拟，放行规则 ⌊j/B⌋ ≤ v + η，partial rollout 关时等槽空再换权重、开时马上换，算出用时、利用率、按回答和按 token 的版本差；decoupled PPO 的目标，只裁剪 π_θ/π_prox，π_prox/μ 不裁剪。测试逐个核对图里三种长尾、四个 η、开关两档的 24 种设置，检查放行规则和版本差的上界，π_prox = μ 时等于普通 PPO，用数值梯度检查信任域两侧的 token）、
```

七页都不改 `reviewed`、`updated`。r1-style-rl 和 tool-use-rl 只加指针、不加 `related`（r1-style-rl 的 `related` 已经 5 个，前沿文件 D 节说不再加；tool-use-rl 是 10b 的页面，前沿文件建议的 `related` 里没有这一对）。on-off-policy 不在前沿文件建议的列表里，本页的正文引了它两次，又是 rl-basics 的页面，所以互为 `related`（本页 5 个，Task 6 加 rl-frameworks 后 6 个）。`continuous-batching.spec.ts`、`on-off-policy.spec.ts` 锁了各自 `related` 的个数或整张列表，跟着加上本页。

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/async-rollout.spec.ts tests/e2e/continuous-batching.spec.ts tests/e2e/on-off-policy.spec.ts tests/e2e/tool-use-rl.spec.ts`
Expected：`97 page(s) built`；`58 passed`。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/async-rollout.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/10c-logs/`，看完 `cp` 回来，再 `cmp`）：

- `partial={partial === 1}` 改成 `partial={false}`（`src/components/viz/AsyncExplorer.tsx`，partial rollout 的滑块没接上）：`8 failed`
- `                v_eng = v  # @hl:partial` 改成 `                v_eng = v`（`solutions/rl-gym/async_rollout.py`，换权重的一行没挂 key）：`2 failed`
- `.arx__seg--s2 { fill: var(--warn);` 改成 `.arx__seg--s2 { fill: var(--accent);`（`src/styles/viz.css`，版本差 2 用了主色）：`2 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  118 passed (118)`、`Tests  1019 passed (1019)`（和 Task 3 一样）；pytest `885 passed`；`97 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`885 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1363 passed`、`11 skipped`（本页的 spec 6 × 2 个，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 136、对比 81、计算 72、开放 82、手撕 67，共 438 题。首页「RL Gym / 环境」的卡片是「9 个知识点 · 48 题」，「手撕代码」是「76 个知识点 · 72 题」，「RL 基础」不变（「10 个知识点 · 53 题」）。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/rl-gym solutions/rl-gym`
Expected：没有输出。七页加的句子也查：`git diff -U0 -- src/content | command grep '^+' | command grep -E "缩小|少.*倍|下一题|窗口内|带作者|不独立|浅色|计划作者|计划正文|越深|越浅|最深|黑框|区域|qquad|至少"` 没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-gym/async-rollout.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`async-rollout.mdx [] [] True` 和 `[]`。

每句话最多一个全角冒号。新页面查整个文件；改过的已有页面只查这次加的行（rl-scaling、kl-estimators、train-inference-mismatch、r1-style-rl、continuous-batching 改之前就有两个冒号的句子，不在这次的范围里）：

```bash
python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' < src/content/topics/rl-gym/async-rollout.mdx
git diff -U0 -- src/content | command grep '^+[^+]' | python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]'
```

Expected：两条都没有输出。

- [ ] **Step 12: 量表格、公式和代码块**

起预览：`npx astro preview --port 4397 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4397/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs rl-gym/async-rollout/ alignment-rl/train-inference-mismatch/ alignment-rl/rl-scaling/ alignment-rl/kl-estimators/ reasoning/r1-style-rl/ inference/continuous-batching/ rl-basics/on-off-policy/ rl-gym/tool-use-rl/; done`
Expected：两种配色一样。新页 `tables=[] displays=6 cut=0 minDisplaySlack=448 pageOverflow=0`，390 下 `scrollingDisplays=0`。改过的七页：train-inference-mismatch `displays=4 minDisplaySlack=200`；rl-scaling `displays=2 minDisplaySlack=432`；kl-estimators `displays=3 minDisplaySlack=106`；r1-style-rl `displays=5 minDisplaySlack=425`；continuous-batching `tables=[{"cw":760,"nat":672,"slack":88}]`、`displays=5 minDisplaySlack=497`；on-off-policy `tables=[{"cw":760,"nat":711,"slack":49}]`、`displays=3 minDisplaySlack=422`；tool-use-rl `tables=[{"cw":760,"nat":675,"slack":85}]`、`displays=3 minDisplaySlack=439`；都是 `cut=0 pageOverflow=0`。390 下 train-inference-mismatch、kl-estimators 各 `scrollingDisplays=2`（改之前就是这样，七页的改动里没有公式），另外五页 `scrollingDisplays=0`。

Run: `ORIGIN=http://127.0.0.1:4397/ node .superpowers/sdd/tools/pre-scroll.mjs rl-gym/async-rollout/ alignment-rl/train-inference-mismatch/ alignment-rl/rl-scaling/ alignment-rl/kl-estimators/ reasoning/r1-style-rl/ inference/continuous-batching/ rl-basics/on-off-policy/ rl-gym/tool-use-rl/`
Expected：1280 下新页和另外五页都是 `scrollingPre=[] scrollingAc=[]`；train-inference-mismatch `scrollingAc=[{"i":0,"over":112}]`、kl-estimators `scrollingAc=[{"i":0,"over":102}]`（D62 的全站清单，没碰）。390 下新页 `scrollingAc=[{"i":0,"over":323}]`，另外七页的代码没有动。

390 下展开全部答案时新页 6 个公式都放得下，最紧的还剩约 38px。

量完按 PID 停掉预览，`lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：图里 4 行槽、1 行训练端，横轴 0 到 72 格；初始状态（长尾中、$\eta = 1$、partial rollout 关）6 次更新用 37 格，读数写着生成端的利用率；版本差 0、1 是主色的浅和深，2、3 是警示色；拖 $\eta$ 到 0，所有段都是版本差 0 的浅色，用时 54 格；打开 partial rollout，换权重以后接着写的段是虚线框，换权重的时刻是竖虚线。悬停代码里放行条件的一行，「放行」那行读数一起亮；悬停第 2 次更新的训练块，算利用率的一行一起亮。手机上图按宽度缩放，页面不横向滚动。首页「RL Gym / 环境」的卡片是「9 个知识点 · 48 题」，模块页按 order 列出九页；七页各自的那一句指向本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/rl-gym/async_rollout.py solutions/rl-gym/test_async_rollout.py src/content/topics/rl-gym/async-rollout.mdx tests/e2e/async-rollout.spec.ts src/content/topics/alignment-rl/train-inference-mismatch.mdx src/content/topics/alignment-rl/rl-scaling.mdx src/content/topics/alignment-rl/kl-estimators.mdx src/content/topics/reasoning/r1-style-rl.mdx src/content/topics/inference/continuous-batching.mdx src/content/topics/rl-basics/on-off-policy.mdx src/content/topics/rl-gym/tool-use-rl.mdx tests/e2e/continuous-batching.spec.ts tests/e2e/on-off-policy.spec.ts README.md
git commit -m "feat: async-rollout topic, the ninth page of the rl-gym module, with why synchronous RL waits twice (a batch takes as long as its longest answer, 0.65 of the slot time busy for four answers of length uniform on 1 to 10, and generation and training wait for each other), asynchronous generation and its price, data written by weights some versions old, the version gap counted in policy versions, AReaL's admission rule (a request is submitted only when floor((N_r − 1)/B) <= i + eta, eta = 0 being synchronous), PipelineRL's lag that follows from the timings and Laminar's one version per trajectory, decoupled PPO (the behaviour policy mu that wrote the tokens, pi_prox the weights before the update, only pi_theta/pi_prox clipped and pi_prox/mu left unclipped, the same as PPO when pi_prox = mu, which the paper does not state) and its link to truncated importance sampling, partial rollout in Kimi k1.5, AReaL's interruptible generation that recomputes the KV cache, PipelineRL's in-flight updates that keep it, APRIL and CoPRIS, which numbers hold where (AReaL's 2.77 times against its own synchronous variant on 1.5B maths and 128 H800, 2.27 against verl), and in plain Python with NumPy the simulator behind the figure and the decoupled objective, tested on all 24 settings of the figure, on the admission rule and the bound on the version gap, and by numerical gradients on both sides of the trust region, tests and E2E; train-inference-mismatch, rl-scaling, kl-estimators, continuous-batching, on-off-policy, r1-style-rl and tool-use-rl point here, and all but r1-style-rl and tool-use-rl list it as related both ways"
```

---

### Task 5: rl-frameworks 的 Compare 面板（`RlFwPanel`）

**推荐模型：** standard（静态的 HTML 面板；面板里的文字是 2026-12-18 读的四个框架的文档，单元测试逐句钉住）

**Files:**
- Create: `src/lib/rl-frameworks.ts`、`src/components/viz/RlFwPanel.tsx`、`tests/unit/rl-frameworks.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `rfp__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：无（纯 HTML，不用 `Board`、`Explorable`）。
- Produces：
  - `src/lib/rl-frameworks.ts`：`RF_KINDS`（`verl`、`openrlhf`、`slime`、`areal`，和维度表的行同序）、`RfKind`、`RF_NAME`、`RF_VERSION`（`v0.10.0`、`v0.12.0`、`v0.4.0`、`v2.1.2`）、`RF_GPUS`（8）、`RfGpu`（`both`、`train`、`gen`）、`RfKey`（`place`、`async`、`wsync`）、`RfLine`（`k` 是 `摆放`、`同步`、`过时`、`权重`，`hl`，`v` 里反引号括起来的是代码）、`RfPanel`（`train`、`gpuNote`、`lines`）、`rfPanel(kind)`、`rfGpus(train)`（`train` 不是 1 到 8 的整数时抛错；8 表示全部共用）、`RfSeg`、`rfSegs(v)`（按反引号切成文字段和代码段，扔掉空的文字段；反引号不成对时抛错）、`RfRun`（`pre`、`code`、`post`）、`rfRuns(v)`（排版用：代码段连同紧挨在前面的「（」和后面的「，、；：。）」算一组，其余是字符串）。
  - `src/components/viz/RlFwPanel.tsx`：默认导出 `RlFwPanel({ kind })`，页面里放进 `ComparePanel`，不带 `client:` 指令。结构：`div.rfp[data-rfp]` 里先是 `div.rfp__place[data-hl="place"][data-train]`（8 个 `span.rfp__gpu.rfp__gpu--{both|train|gen}[data-gpu]` 放在 `aria-hidden` 的 `div.rfp__gpus` 里，下面一行 `p.rfp__cap`），再是 4 个 `p.rfp__line[data-hl][data-k]`（`span.rfp__k` 是行名；`span.rfp__v` 里，文字是 `<span>`，每个代码段连同它的括号和标点是一个 `span.rfp__c`，里面是 `<code>`）。
  - 联动 key：`place`（卡和「摆放」一行）、`async`（「同步」「过时」两行）、`wsync`（「权重」一行）。Task 6 的维度表给「摆放」「同步还是异步」「权重同步」三列挂同样的 key，`rl_frameworks.py` 的三行 `@hl` 也是。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/rl-frameworks.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RlFwPanel from '../../src/components/viz/RlFwPanel';
import { RF_GPUS, RF_KINDS, RF_NAME, RF_VERSION, rfGpus, rfPanel, rfRuns, rfSegs, type RfKind } from '../../src/lib/rl-frameworks';

const render = (kind: RfKind) => renderToStaticMarkup(<RlFwPanel kind={kind} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const gpus = (html: string) => [...html.matchAll(/<span class="rfp__gpu rfp__gpu--(\w+)" data-gpu="(\d)"><\/span>/g)].map((m) => `${m[2]}${m[1]}`);
const lines = (html: string) =>
  [...html.matchAll(/<p class="rfp__line" data-hl="(\w+)" data-k="([^"]+)"><span class="rfp__k">([^<]+)<\/span><span class="rfp__v">(.*?)<\/span><\/p>/g)].map(
    (m) => [m[1], m[2], m[3], m[4].replace(/<span>([^<]*)<\/span>/g, '$1').replace(/<span class="rfp__c">([^<]*)<code>([^<]*)<\/code>([^<]*)<\/span>/g, '$1`$2`$3')].join('|'),
  );

describe('the panel data', () => {
  it('four frameworks in the order of the table, with the versions read', () => {
    expect([...RF_KINDS]).toEqual(['verl', 'openrlhf', 'slime', 'areal']);
    expect(RF_KINDS.map((k) => RF_NAME[k])).toEqual(['verl', 'OpenRLHF', 'slime', 'AReaL']);
    expect(RF_KINDS.map((k) => RF_VERSION[k])).toEqual(['v0.10.0', 'v0.12.0', 'v0.4.0', 'v2.1.2']);
    expect(RF_GPUS).toBe(8);
  });

  it('verl shares all 8 GPUs by default, the other three split them', () => {
    expect(RF_KINDS.map((k) => rfPanel(k).train)).toEqual([8, 4, 4, 4]);
  });

  it('rfGpus marks the first train GPUs for training and the rest for generation, all shared when train is 8', () => {
    expect(rfGpus(8)).toEqual(Array(8).fill('both'));
    expect(rfGpus(4)).toEqual(['train', 'train', 'train', 'train', 'gen', 'gen', 'gen', 'gen']);
    expect(rfGpus(7)).toEqual([...Array(7).fill('train'), 'gen']);
    expect(rfGpus(1)).toEqual(['train', ...Array(7).fill('gen')]);
    for (const bad of [0, 9, 2.5, -1]) expect(() => rfGpus(bad)).toThrow(/integer in \[1, 8\]/);
  });

  it('rfSegs splits on backticks, drops empty text and rejects an unpaired backtick', () => {
    expect(rfSegs('默认 `sync`；可异步')).toEqual([
      { code: false, text: '默认 ' },
      { code: true, text: 'sync' },
      { code: false, text: '；可异步' },
    ]);
    expect(rfSegs('`xccl`')).toEqual([{ code: true, text: 'xccl' }]);
    expect(rfSegs('没有代码')).toEqual([{ code: false, text: '没有代码' }]);
    expect(() => rfSegs('半个 `反引号')).toThrow(/unpaired/);
  });

  it('rfRuns keeps the bracket before a code and the punctuation after it in its group', () => {
    expect(rfRuns('默认同卡（`a`）；`b` 让生成用单独的卡')).toEqual(['默认同卡', { pre: '（', code: 'a', post: '）；' }, { pre: '', code: 'b', post: '' }, ' 让生成用单独的卡']);
    expect(rfRuns('分卡要 `x`、`y` 或 `z`')).toEqual(['分卡要 ', { pre: '', code: 'x', post: '、' }, { pre: '', code: 'y', post: '' }, ' 或 ', { pre: '', code: 'z', post: '' }]);
    expect(rfRuns('（`a`），超了')).toEqual([{ pre: '（', code: 'a', post: '），' }, '超了']);
    expect(rfRuns('，开头的逗号不属于任何一组')).toEqual(['，开头的逗号不属于任何一组']);
  });

  it('every line keys 摆放 to place, 同步 and 过时 to async and 权重 to wsync', () => {
    for (const k of RF_KINDS) {
      expect(rfPanel(k).lines.map((l) => `${l.k}:${l.hl}`)).toEqual(['摆放:place', '同步:async', '过时:async', '权重:wsync']);
    }
  });
});

describe('RlFwPanel', () => {
  it('draws the default placement as 8 GPUs', () => {
    expect(gpus(render('verl'))).toEqual(['0both', '1both', '2both', '3both', '4both', '5both', '6both', '7both']);
    for (const k of ['openrlhf', 'slime', 'areal'] as const) {
      expect(gpus(render(k))).toEqual(['0train', '1train', '2train', '3train', '4gen', '5gen', '6gen', '7gen']);
    }
  });

  it('each panel carries its kind, its placement and the note under the GPUs', () => {
    expect(render('verl')).toContain('<div class="rfp" data-rfp="verl"><div class="rfp__place" data-hl="place" data-train="8">');
    expect(render('areal')).toContain('<div class="rfp" data-rfp="areal"><div class="rfp__place" data-hl="place" data-train="4">');
    expect(RF_KINDS.map((k) => render(k).match(/<p class="rfp__cap">([^<]*)<\/p>/)?.[1])).toEqual([
      '8 张卡都分时做训练和生成',
      '训练和生成各 4 张是示意，比例自己配',
      '训练和生成各 4 张是示意，比例自己配',
      '训练和生成各 4 张，和 GSM8K 的例子一样',
    ]);
  });

  it('verl: colocated by default, two asynchronous modes, at most 8 versions, naive or a network engine', () => {
    expect(lines(render('verl'))).toEqual([
      'place|摆放|摆放|默认同卡（`hybrid_engine`）；`separate_async` 让生成用单独的卡',
      'async|同步|同步|默认 `sync`；两种异步 `colocate_async`、`separate_async` 都能 partial rollout',
      'async|过时|过时|从发出提示到训练最多差 8 个版本，超了默认丢掉；上限是 `max_off_policy_threshold`',
      'wsync|权重|权重|同卡用 `naive`（all_gather）；分卡要 `nccl`、`nixl` 或 `mooncake`',
    ]);
  });

  it('OpenRLHF: split unless colocate_all, asynchronous with its own vLLM GPUs, a queue of depth 1, NCCL', () => {
    expect(lines(render('openrlhf'))).toEqual([
      'place|摆放|摆放|不加选项时各模型和 vLLM 分卡；`--train.colocate_all` 加两个 sleep 选项改成同卡（文档推荐）',
      'async|同步|同步|默认同步；`--train.async_enable` 异步，这时 vLLM 单独一组卡，也能 partial rollout',
      'async|过时|过时|生成和训练之间的队列默认深度 1，越大越 off-policy；参数是 `--train.async_queue_size`',
      'wsync|权重|权重|NCCL 广播，同一台机器的卡之间用 CUDA IPC；参数是 `--vllm.sync_backend nccl`',
    ]);
  });

  it('slime: split unless --colocate, a fully async rollout function, staleness only recorded, IPC or NCCL or disk', () => {
    expect(lines(render('slime'))).toEqual([
      'place|摆放|摆放|默认分卡，训练和生成各配卡数；`--colocate` 改成同卡',
      'async|同步|同步|默认同步；rollout 函数换成 fully async 的那个就是异步，要分卡才有重叠',
      'async|过时|过时|只记录 `staleness/mean` 和 `staleness/max`，文档里没找到上限',
      'wsync|权重|权重|同卡用 CUDA IPC；分卡用 NCCL 或磁盘',
    ]);
  });

  it('AReaL: separation, eta 0 by default, typical 2 to 8, xccl or disk', () => {
    expect(lines(render('areal'))).toEqual([
      'place|摆放|摆放|默认分卡（`separation`）；NCCL 同步要求训练和生成不共用卡',
      'async|同步|同步|`max_head_offpolicyness` 默认 0，就是同步，大于 0 是异步；也能 partial rollout',
      'async|过时|过时|最多落后的版本数就是这个参数，文档说常用 2 到 8',
      'wsync|权重|权重|默认 `xccl`（NCCL 广播），也可以经磁盘；论文里经分布式存储',
    ]);
  });

  it('per panel the GPU block and the 摆放 line on place, two lines on async, one on wsync, code in <code> and no comment nodes', () => {
    for (const k of RF_KINDS) {
      const html = render(k);
      expect(count(html, /data-hl="place"/g)).toBe(2);
      expect(count(html, /data-hl="async"/g)).toBe(2);
      expect(count(html, /data-hl="wsync"/g)).toBe(1);
      expect(count(html, /<p class="rfp__line"/g)).toBe(4);
      expect(count(html, /<span class="rfp__gpu /g)).toBe(8);
      expect(html).not.toContain('`');
      expect(html).not.toContain('<!--');
    }
    expect(count(render('verl'), /<code>/g)).toBe(10);
    expect(count(render('verl'), /<span class="rfp__c">/g)).toBe(10);
    // 一组之外的文字不以标点开头，也不以「（」结尾
    for (const k of RF_KINDS) for (const t of render(k).matchAll(/<span>([^<]*)<\/span>/g)) expect(t[1], t[1]).not.toMatch(/^[，、；：。）]|（$/);
    expect(count(render('slime'), /<code>/g)).toBe(3);
  });
});
```

面板的每一行都按文档逐句锁住（版本号、默认值、参数名、权重同步的后端），改一个字测试就失败；每个面板 `place` 两个（卡的块和「摆放」一行）、`async` 两个、`wsync` 一个；verl 的面板里有 10 个 `<code>`、10 个 `span.rfp__c`，slime 有 3 个 `<code>`；一组之外的文字不以「，、；：。）」开头、不以「（」结尾；渲染结果里没有反引号，也没有注释节点（`<!--`）。`rfRuns` 单独有一条测试（括号和标点归进组里，开头的逗号不属于任何一组）。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/rl-frameworks.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/RlFwPanel'`（或 `../../src/lib/rl-frameworks`）。

- [ ] **Step 3: 面板的数据**

新建 `src/lib/rl-frameworks.ts`：

```ts
// rl-frameworks 页 Compare 面板的数据：verl、OpenRLHF、slime、AReaL 默认怎样摆放训练和生成，
// 同步还是异步、过时的数据怎样限制、权重怎样同步。全是 2026-12-18 读的文档里的事实，没有算出来的数。

export const RF_KINDS = ['verl', 'openrlhf', 'slime', 'areal'] as const;
export type RfKind = (typeof RF_KINDS)[number];

export const RF_NAME: Record<RfKind, string> = { verl: 'verl', openrlhf: 'OpenRLHF', slime: 'slime', areal: 'AReaL' };

/** 读的版本：发布版本号（文档是同一天的 main） */
export const RF_VERSION: Record<RfKind, string> = { verl: 'v0.10.0', openrlhf: 'v0.12.0', slime: 'v0.4.0', areal: 'v2.1.2' };

/** 面板里画的卡数 */
export const RF_GPUS = 8;

/** 一张卡做什么：both 是训练和生成分时共用，train 只训练，gen 只生成 */
export type RfGpu = 'both' | 'train' | 'gen';

export type RfKey = 'place' | 'async' | 'wsync';
export interface RfLine {
  k: '摆放' | '同步' | '过时' | '权重';
  hl: RfKey;
  /** 反引号里的是代码 */
  v: string;
}
export interface RfPanel {
  /** 默认摆放时分给训练的卡数；等于 RF_GPUS 表示训练和生成共用全部的卡 */
  train: number;
  gpuNote: string;
  lines: RfLine[];
}

const LINE_KEY: Record<RfLine['k'], RfKey> = { 摆放: 'place', 同步: 'async', 过时: 'async', 权重: 'wsync' };
const line = (k: RfLine['k'], v: string): RfLine => ({ k, hl: LINE_KEY[k], v });

const PANELS: Record<RfKind, RfPanel> = {
  verl: {
    train: RF_GPUS,
    gpuNote: '8 张卡都分时做训练和生成',
    lines: [
      line('摆放', '默认同卡（`hybrid_engine`）；`separate_async` 让生成用单独的卡'),
      line('同步', '默认 `sync`；两种异步 `colocate_async`、`separate_async` 都能 partial rollout'),
      line('过时', '从发出提示到训练最多差 8 个版本，超了默认丢掉；上限是 `max_off_policy_threshold`'),
      line('权重', '同卡用 `naive`（all_gather）；分卡要 `nccl`、`nixl` 或 `mooncake`'),
    ],
  },
  openrlhf: {
    train: 4,
    gpuNote: '训练和生成各 4 张是示意，比例自己配',
    lines: [
      line('摆放', '不加选项时各模型和 vLLM 分卡；`--train.colocate_all` 加两个 sleep 选项改成同卡（文档推荐）'),
      line('同步', '默认同步；`--train.async_enable` 异步，这时 vLLM 单独一组卡，也能 partial rollout'),
      line('过时', '生成和训练之间的队列默认深度 1，越大越 off-policy；参数是 `--train.async_queue_size`'),
      line('权重', 'NCCL 广播，同一台机器的卡之间用 CUDA IPC；参数是 `--vllm.sync_backend nccl`'),
    ],
  },
  slime: {
    train: 4,
    gpuNote: '训练和生成各 4 张是示意，比例自己配',
    lines: [
      line('摆放', '默认分卡，训练和生成各配卡数；`--colocate` 改成同卡'),
      line('同步', '默认同步；rollout 函数换成 fully async 的那个就是异步，要分卡才有重叠'),
      line('过时', '只记录 `staleness/mean` 和 `staleness/max`，文档里没找到上限'),
      line('权重', '同卡用 CUDA IPC；分卡用 NCCL 或磁盘'),
    ],
  },
  areal: {
    train: 4,
    gpuNote: '训练和生成各 4 张，和 GSM8K 的例子一样',
    lines: [
      line('摆放', '默认分卡（`separation`）；NCCL 同步要求训练和生成不共用卡'),
      line('同步', '`max_head_offpolicyness` 默认 0，就是同步，大于 0 是异步；也能 partial rollout'),
      line('过时', '最多落后的版本数就是这个参数，文档说常用 2 到 8'),
      line('权重', '默认 `xccl`（NCCL 广播），也可以经磁盘；论文里经分布式存储'),
    ],
  },
};

export function rfPanel(kind: RfKind): RfPanel {
  return PANELS[kind];
}

/** 默认摆放下每张卡做什么：前 train 张训练、其余生成；train 等于 RF_GPUS 时全部分时共用 */
export function rfGpus(train: number): RfGpu[] {
  if (!Number.isInteger(train) || train < 1 || train > RF_GPUS) throw new Error(`train must be an integer in [1, ${RF_GPUS}]`);
  if (train === RF_GPUS) return Array.from({ length: RF_GPUS }, () => 'both');
  return Array.from({ length: RF_GPUS }, (_, i) => (i < train ? 'train' : 'gen'));
}

export interface RfSeg {
  code: boolean;
  text: string;
}

/** 把一行字按反引号拆成文字和代码；反引号不成对时抛错 */
export function rfSegs(v: string): RfSeg[] {
  const parts = v.split('`');
  if (parts.length % 2 === 0) throw new Error(`unpaired backtick: ${v}`);
  return parts.map((text, i) => ({ code: i % 2 === 1, text })).filter((s) => s.text !== '');
}

export interface RfRun {
  pre: string;
  code: string;
  post: string;
}

const CLOSE = /^[，、；：。）]+/;

/** 排版用：代码段连同紧挨着它的「（」和后面的「，、；：。）」算一组，整组一起换行，标点不落到行首 */
export function rfRuns(v: string): (string | RfRun)[] {
  const out: (string | RfRun)[] = [];
  for (const s of rfSegs(v)) {
    const last = out[out.length - 1];
    if (!s.code) {
      let rest = s.text;
      if (last !== undefined && typeof last !== 'string') {
        const m = CLOSE.exec(rest);
        if (m) {
          last.post = m[0];
          rest = rest.slice(m[0].length);
        }
      }
      if (rest !== '') out.push(rest);
    } else if (typeof last === 'string' && last.endsWith('（')) {
      const head = last.slice(0, -1);
      if (head === '') out.pop();
      else out[out.length - 1] = head;
      out.push({ pre: '（', code: s.text, post: '' });
    } else {
      out.push({ pre: '', code: s.text, post: '' });
    }
  }
  return out;
}
```

分卡时训练和生成各 4 张是示意（OpenRLHF、slime 的比例由用户配，AReaL 的 `GSM8K` 例子正好是各 4 张），`gpuNote` 写明了；verl 默认共置，8 张卡都是 `both`。

- [ ] **Step 4: 组件**

新建 `src/components/viz/RlFwPanel.tsx`：

```tsx
import { rfGpus, rfPanel, rfRuns, type RfKind } from '../../lib/rl-frameworks';

interface Props {
  kind: RfKind;
}

/**
 * rl-frameworks 页 Compare 面板（静态，纯 HTML）：verl、OpenRLHF、slime、AReaL 各一个。
 * 上面一排 8 张卡是默认的摆放：两色的卡是训练和生成分时共用，主色的只训练，灰色的只生成；
 * 下面四行是摆放、同步还是异步、过时的数据怎样限制、权重怎样同步，反引号里的是配置项；
 * 配置项连同紧挨着的括号和标点放在一个 span.rfp__c 里，整组换行。
 * 联动 key：place（卡和「摆放」一行 ↔ 维度表「摆放」一列 ↔ rl_frameworks.py 共置一步的时间）、
 * async（「同步」「过时」两行 ↔「同步还是异步」一列 ↔ 分离时生成和训练重叠的一行）、
 * wsync（「权重」一行 ↔「权重同步」一列 ↔ 同步字节数的一行）。
 */
export default function RlFwPanel({ kind }: Props) {
  const p = rfPanel(kind);
  const gpus = rfGpus(p.train);
  return (
    <div className="rfp" data-rfp={kind}>
      <div className="rfp__place" data-hl="place" data-train={p.train}>
        <div className="rfp__gpus" aria-hidden="true">
          {gpus.map((g, i) => (
            <span key={i} className={`rfp__gpu rfp__gpu--${g}`} data-gpu={i} />
          ))}
        </div>
        <p className="rfp__cap">{p.gpuNote}</p>
      </div>
      {p.lines.map((l) => (
        <p key={l.k} className="rfp__line" data-hl={l.hl} data-k={l.k}>
          <span className="rfp__k">{l.k}</span>
          <span className="rfp__v">
            {rfRuns(l.v).map((r, j) =>
              typeof r === 'string' ? (
                <span key={j}>{r}</span>
              ) : (
                <span key={j} className="rfp__c">
                  {r.pre}
                  <code>{r.code}</code>
                  {r.post}
                </span>
              ),
            )}
          </span>
        </p>
      ))}
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/rl-frameworks.test.tsx`
Expected：`Tests  13 passed (13)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- RlFwPanel（rl-frameworks 的 Compare 面板：默认摆放的 8 张卡，摆放、同步、过时、权重四行） ---------- */
.cmp:has(.rfp) .cmp__panels { grid-auto-columns: minmax(0, 1fr); gap: 8px; }
.cmp:has(.rfp) .cmp__arrow { display: none; }
.rfp__place { margin: 6px 0 0; padding: 4px; border-radius: 4px; }
.rfp__gpus { display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); gap: 3px; max-width: 200px; margin-inline: auto; }
/* 主色的卡只训练，灰色的只生成；上半主色、下半灰色的是同一张卡分时做训练和生成 */
.rfp__gpu { display: block; aspect-ratio: 1; border-radius: 3px; border: 1px solid var(--viz-muted); background: var(--viz-muted); }
.rfp__gpu--train { border-color: var(--accent); background: var(--accent); }
.rfp__gpu--both { border-color: var(--accent); background: linear-gradient(to bottom, var(--accent) 50%, var(--viz-muted) 50%); }
.rfp__cap { margin: 4px 0 0; font-size: 0.68rem; line-height: 1.4; color: var(--text-2); text-align: center; }
.rfp__line { margin: 6px 0 0; padding: 2px 4px; border-radius: 4px; font-size: 0.7rem; line-height: 1.45; }
.rfp__k { display: block; font-weight: 700; color: var(--text-2); }
.rfp__v { display: block; color: var(--text); overflow-wrap: anywhere; }
/* 配置名连同紧挨着的括号和标点整组移到下一行，标点不落到行首；只有比一行还长时才在里面断开 */
.rfp__c { display: inline-block; max-width: 100%; }
.rfp__place[data-hl-on], .rfp__line[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

四个面板并排、没有箭头（`.cmp:has(.rfp)`，和 10a 的 `vfp__`、10b 的 `esp__` 一样）。主色的卡只训练，灰色的只生成，上半主色、下半灰色的是同一张卡分时做两件事。`.rfp__v` 的 `overflow-wrap: anywhere` 让面板在 601 到 1024px 宽时（每行只有 102 到 152px）也不被撑宽；`.rfp__c` 是 `inline-block`，参数名连同括号和标点整组移到下一行，只有比一行还长时才在里面断开。规划时走过两步弯路：第一版没有分组，1280 下面板每行只有 152px，`max_off_policy_threshold`、`--train.async_queue_size` 等 5 个参数名被从中间折成两行，Task 6 的「放得下」那条测试在桌面上失败；第二版只把 `code` 设成 `inline-block`，参数名不折了，但「、」「，」「）」落到行首。所以有了 `rfRuns`，四行字也改成让每一组在 152px 里放得下（参数名比较长的放在句末，后面不跟标点）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/rl-frameworks.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/10c-logs/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 14 条改 `src/lib/rl-frameworks.ts`，第 15 到 20 条改 `src/components/viz/RlFwPanel.tsx`：
1. `    train: RF_GPUS,` 改成 `    train: 4,`（verl 画成分卡）：`3 failed`
2. `(i < train ? 'train' : 'gen')` 改成 `(i <= train ? 'train' : 'gen')`（多画一张训练的卡）：`2 failed`
3. `train < 1 ||` 改成 `train < 0 ||`（0 张训练卡也不报错）：`1 failed`
4. 删掉 `!Number.isInteger(train) || `（小数的卡数也不报错）：`1 failed`
5. `if (parts.length % 2 === 0) throw` 改成 `if (parts.length % 2 === 1) throw`（反引号成对时反而报错）：`9 failed`
6. 删掉 `.filter((s) => s.text !== '')`（留下空的文字段）：`1 failed`
7. `code: i % 2 === 1` 改成 `code: i % 2 === 0`（文字和代码对调）：`7 failed`
8. `过时: 'async'` 改成 `过时: 'place'`（「过时」一行接到摆放的 key 上）：`6 failed`
9. `权重: 'wsync'` 改成 `权重: 'async'`（「权重」一行接到同步的 key 上）：`6 failed`
10. `areal: 'v2.1.2'` 改成 `areal: 'v2.1.1'`（版本号写错）：`1 failed`
11. `超了默认丢掉` 改成 `超了默认等着`（verl 超过上限时的默认做法写反）：`1 failed`
12. `默认深度 1，越大越 off-policy` 改成 `默认深度 4，越大越 off-policy`（OpenRLHF 的队列深度写错）：`1 failed`
13. `const CLOSE = /^[，、；：。）]+/;` 改成 `const CLOSE = /^[，、；：。]+/;`（右括号不跟着代码，可能落到行首）：`2 failed`
14. `last.endsWith('（')` 改成 `last.endsWith('(')`（左括号不跟着代码，可能留在行尾）：`2 failed`
15. `const gpus = rfGpus(p.train);` 改成 `const gpus = rfGpus(4);`（每个面板都画成各 4 张）：`1 failed`
16. `data-hl={l.hl} data-k` 改成 `data-hl="async" data-k`（四行都接到 async 上）：`5 failed`
17. 删掉 `        <p className="rfp__cap">{p.gpuNote}</p>` 这一行（卡下面的说明没了）：`1 failed`
18. `<code>{r.code}</code>` 改成 `<span>{r.code}</span>`（配置项不画成代码）：`5 failed`
19. `data-rfp={kind}` 改成 `data-rfp="verl"`（面板的 kind 写死）：`1 failed`
20. 删掉 ` data-train={p.train}`（摆放的块不带训练的卡数）：`1 failed`

第 1、2 条是卡画错了，第 3、4 条是卡数不合法也不报错，第 5 到 7 条是反引号切错了，第 8、9 条是行接错了 key，第 10 到 12 条是文档里的版本和默认值抄错，第 13、14 条是括号没有归进组里。悬停时同一个 key 一起亮、颜色和「放得下」由 Task 6 的 E2E 查。

- [ ] **Step 8: README**

`README.md`，图组件清单：

原文：

```yaml
  - `MlpBackpropStepper`（
```

改成：

```yaml
  - `RlFwPanel`（rl-frameworks 的 Compare 面板，静态）：`<RlFwPanel kind="verl|openrlhf|slime|areal" />`。verl、OpenRLHF、slime、AReaL 各一个面板，内容是 2026-12-18 读的文档（verl v0.10.0、OpenRLHF v0.12.0、slime v0.4.0、AReaL v2.1.2）。上面一排 8 张卡是默认的摆放：verl 默认训练和生成共用全部的卡（上半主色、下半灰色），另外三个默认分开（主色只训练，灰色只生成；各 4 张是示意，AReaL 的 GSM8K 例子就是各 4 张）。下面四行是摆放、同步、过时、权重：怎样改成同卡或分卡、默认同步还是异步、过时的数据怎样限制、权重怎样同步，反引号里的配置项画成代码。数据在 `src/lib/rl-frameworks.ts`。联动 key：`place`（卡和「摆放」一行）、`async`（「同步」「过时」两行）、`wsync`（「权重」一行）；页面的维度表给「摆放」「同步还是异步」「权重同步」三列挂同样的 key。行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `rfp__` 一节；同一节用 `.cmp:has(.rfp)` 去掉了面板之间的箭头。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  119 passed (119)`、`Tests  1032 passed (1032)`；pytest `885 passed`；`97 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`
Expected：`885 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1363 passed`、`11 skipped`（这个任务只加单元测试，面板还没有页面用）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -hE '^\s*(//|/\*|\*)' src/lib/rl-frameworks.ts src/components/viz/RlFwPanel.tsx tests/unit/rl-frameworks.test.tsx | command grep -owE "[A-Z][A-Z0-9]*[A-Z][A-Z0-9]*" | sort | uniq -c`
Expected：只有一行 `1 HTML`（组件说明里的「纯 HTML」）；注释里没有 `NCCL`、`IPC` 这些没登记的词。面板的字（`src/lib/rl-frameworks.ts` 里的字符串）不经过构建的缩写检查，里面的 NCCL、CUDA IPC 是框架文档的原词，页面的 MDX 里一律放进反引号。

- [ ] **Step 10: 提交**

```bash
git add src/lib/rl-frameworks.ts src/components/viz/RlFwPanel.tsx tests/unit/rl-frameworks.test.tsx src/styles/viz.css README.md
git commit -m "feat: RlFwPanel for rl-frameworks (four static Compare panels, verl, OpenRLHF, slime and AReaL, from the documentation read on 2026-12-18 for verl v0.10.0, OpenRLHF v0.12.0, slime v0.4.0 and AReaL v2.1.2; a row of 8 GPUs shows the default placement, all 8 shared in time between training and generation for verl and split 4 and 4 for the other three, which is illustrative except for AReaL's GSM8K example; four lines give how to switch between shared and split GPUs, whether the default is synchronous and how to go asynchronous, how stale data is bounded (verl's max_off_policy_threshold of 8, OpenRLHF's queue of depth 1, slime only recording it, AReaL's max_head_offpolicyness of 0 by default) and how weights are synchronised, with configuration names drawn as code; keys place, async and wsync, which the page's table columns and the 手撕 lines share)"
```

---

### Task 6: rl-frameworks 知识点（纯 Python 解法 + 页面 + E2E），rl-gym 模块的第十页；async-rollout、zero-fsdp、speculative-decoding、pd-disaggregation 加指针并互为 related，rl-env-interface 加指针

**推荐模型：** standard（内容照抄；五个已有页面按原文替换，其中 zero-fsdp、speculative-decoding、pd-disaggregation 是别的模块的；改三个已有的 E2E 断言）

**Files:**
- Create: `solutions/rl-gym/rl_frameworks.py`、`solutions/rl-gym/test_rl_frameworks.py`、`src/content/topics/rl-gym/rl-frameworks.mdx`、`tests/e2e/rl-frameworks.spec.ts`
- Modify: `src/content/topics/rl-gym/async-rollout.mdx`（图注「示意」一段的末尾、`related`，Task 4 的页面）、`src/content/topics/distributed/zero-fsdp.mdx`（「推导」里 FSDP 那一段、`related`）、`src/content/topics/inference/speculative-decoding.mdx`（`spec-dec-why` 的追问末尾、`related`）、`src/content/topics/inference/pd-disaggregation.mdx`（`pd-disagg-compare` 的答案末尾、`related`）、`src/content/topics/rl-gym/rl-env-interface.mdx`（「并发」一条的末尾，10a 页面）、`tests/e2e/async-rollout.spec.ts`、`tests/e2e/speculative-decoding.spec.ts`、`tests/e2e/pd-disaggregation.spec.ts`（`related` 的断言）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 5 的 `RlFwPanel`（默认导出，`kind` 是 `verl`、`openrlhf`、`slime`、`areal`）和三个联动 key（`place`、`async`、`wsync`）；正文引用的页面标题「Actor-critic：critic、TD 误差与 n 步回报」「baseline、优势与方差缩减」（rl-basics）、「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」（10a）、「训推不一致与修正」「ZeRO-1/2/3 与 FSDP」「投机解码：draft–verify 与无损的拒绝采样」「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」，以及 Task 4 的「异步 rollout：长尾、过时数据与 decoupled PPO」。
- Produces：
  - 页面 `rl-gym/rl-frameworks`：标题「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」，`order: 10`，5 道题 `rlfw-roles`（概念）、`rlfw-compare`（对比）、`rlfw-sync`（计算）、`rlfw-longtail`（开放）、`rlfw-tradeoffs`（开放）；`related: [async-rollout, zero-fsdp, speculative-decoding, pd-disaggregation]`。
  - `rl_frameworks.py`：区域外的 `DTYPE_BYTES`（`fp32` 4、`bf16` 2、`fp8` 1）、`check_times(*times)`；区域里的 `colocated_step_time(t_gen, t_logp, t_train, t_switch)`、`disaggregated_step_time(t_gen, t_logp, t_train, alpha, t_sync, overlap=True)`（$\alpha$ 不在 $(0, 1)$ 里时抛 `ValueError`）、`best_split(t_gen, t_logp, t_train, n_gpus, t_sync, overlap=True)`（逐个试分给生成的卡数，返回 `(g, time)`，一样快时取卡少的；`n_gpus` 不是不小于 2 的整数时抛错）、`sync_bytes(n_params, dtype, changed_frac=None, index_bytes=4, shards=1)`（每条链路要搬的字节）、`breakeven(dtype, index_bytes=4)`、`transfer_seconds(nbytes, gbps)`。后面没有任务导入它。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-gym/test_rl_frameworks.py`：

```python
from fractions import Fraction as F

import pytest

from rl_frameworks import (
    DTYPE_BYTES,
    best_split,
    breakeven,
    colocated_step_time,
    disaggregated_step_time,
    sync_bytes,
    transfer_seconds,
)

# 本页「推导」一节的玩具：全部 8 张卡都用上时生成 6、算 log 概率 1、训练 1，切换和同步各 1
TOY = dict(t_gen=F(6), t_logp=F(1), t_train=F(1))


def test_colocated_adds_the_phases_and_the_switch():
    assert colocated_step_time(F(6), F(1), F(1), F(1)) == 9
    assert colocated_step_time(F(6), F(1), F(1), F(0)) == 8
    assert colocated_step_time(0, 0, 0, 0) == 0
    with pytest.raises(ValueError, match=">= 0"):
        colocated_step_time(6, 1, 1, -1)


def test_disaggregated_scales_each_side_by_its_share_of_the_gpus():
    # alpha = 3/4：生成 6/(3/4) = 8，训练一侧 2/(1/4) = 8
    assert disaggregated_step_time(**TOY, alpha=F(3, 4), t_sync=F(1)) == 9
    assert disaggregated_step_time(**TOY, alpha=F(3, 4), t_sync=F(1), overlap=False) == 17
    # alpha = 1/2：生成 12，训练 4；重叠时取慢的一边，不重叠时相加
    assert disaggregated_step_time(**TOY, alpha=F(1, 2), t_sync=F(1)) == 13
    assert disaggregated_step_time(**TOY, alpha=F(1, 2), t_sync=F(1), overlap=False) == 17
    # 训练一侧更慢时也取它：alpha = 7/8 时训练一侧是 16
    assert disaggregated_step_time(**TOY, alpha=F(7, 8), t_sync=F(0)) == 16
    # log 概率算在训练一侧，不在生成一侧
    assert disaggregated_step_time(F(6), F(2), F(0), F(3, 4), F(0)) == 8
    assert disaggregated_step_time(F(6), F(0), F(2), F(3, 4), F(0)) == 8


def test_alpha_must_be_strictly_between_0_and_1():
    for bad in (0, 1, F(-1, 2), F(3, 2)):
        with pytest.raises(ValueError, match=r"\(0, 1\)"):
            disaggregated_step_time(**TOY, alpha=bad, t_sync=0)
    assert disaggregated_step_time(**TOY, alpha=F(1, 1000), t_sync=0) == 6000
    assert disaggregated_step_time(**TOY, alpha=F(999, 1000), t_sync=0) == 2000
    with pytest.raises(ValueError, match=">= 0"):
        disaggregated_step_time(**TOY, alpha=F(1, 2), t_sync=-1)


@pytest.mark.parametrize("t_gen,t_logp,t_train", [(F(6), F(1), F(1)), (F(5), F(1), F(2)), (F(1), F(0), F(3))])
def test_the_best_alpha_makes_both_sides_equal_and_gives_the_colocated_sum(t_gen, t_logp, t_train):
    a = t_gen / (t_gen + t_logp + t_train)
    assert t_gen / a == (t_logp + t_train) / (1 - a) == t_gen + t_logp + t_train
    best = disaggregated_step_time(t_gen, t_logp, t_train, a, F(1))
    assert best == colocated_step_time(t_gen, t_logp, t_train, F(1))
    # 离开最优的 alpha，两边都更慢
    for d in (F(-1, 100), F(1, 100)):
        assert disaggregated_step_time(t_gen, t_logp, t_train, a + d, F(1)) > best
    # 不重叠时在这个 alpha 上是相加的两倍
    worst = disaggregated_step_time(t_gen, t_logp, t_train, a, F(0), overlap=False)
    assert worst == (t_gen + t_logp + t_train) * 2


def test_without_overlap_the_best_alpha_still_loses_to_the_sum():
    # 不重叠时最好的 alpha 是 √a/(√a + √b)，一步是 (√a + √b)²，比 a + b 大：a = 4、b = 1 时 9 比 5
    assert disaggregated_step_time(F(4), F(0), F(1), F(2, 3), F(0), overlap=False) == 9
    for d in (F(-1, 100), F(1, 100)):
        assert disaggregated_step_time(F(4), F(0), F(1), F(2, 3) + d, F(0), overlap=False) > 9


def test_best_split_on_the_toy():
    assert best_split(**TOY, n_gpus=8, t_sync=F(1)) == (6, 9)
    # 不重叠：最好是 5 张卡生成，48/5 + 16/3 + 1 = 239/15
    assert best_split(**TOY, n_gpus=8, t_sync=F(1), overlap=False) == (5, F(239, 15))
    # 训练一侧 3：最优比例 2/3 取不到，5 张卡 9.6，6 张卡 12
    assert best_split(F(6), F(1), F(2), 8, F(1)) == (5, F(53, 5))
    assert colocated_step_time(F(6), F(1), F(2), F(1)) == 10


def test_best_split_breaks_ties_towards_fewer_generation_gpus():
    # 3 张卡、两边一样重：1 张和 2 张生成都是 3
    assert disaggregated_step_time(F(1), F(0), F(1), F(1, 3), F(0)) == 3
    assert disaggregated_step_time(F(1), F(0), F(1), F(2, 3), F(0)) == 3
    assert best_split(F(1), F(0), F(1), 3, F(0)) == (1, 3)
    # 2 张卡只能各 1 张
    assert best_split(F(1), F(0), F(1), 2, F(0)) == (1, 2)


def test_best_split_needs_an_integer_of_at_least_2_gpus_and_passes_overlap_through():
    for bad in (1, 0, 2.0, 8.5):
        with pytest.raises(ValueError, match="n_gpus"):
            best_split(**TOY, n_gpus=bad, t_sync=0)
    g, t = best_split(**TOY, n_gpus=4, t_sync=F(1), overlap=False)
    assert (g, t) == (2, 17) and t == disaggregated_step_time(**TOY, alpha=F(1, 2), t_sync=F(1), overlap=False)


def test_full_sync_bytes_for_70b():
    n = 70 * 10**9
    assert DTYPE_BYTES == {"fp32": 4, "bf16": 2, "fp8": 1}
    assert sync_bytes(n, "bf16") == 140 * 10**9
    assert sync_bytes(n, "fp32") == 280 * 10**9
    assert sync_bytes(n, "fp8") == 70 * 10**9
    # 切成 8 份并行搬，每条链路 17.5 GB
    assert sync_bytes(n, "bf16", shards=8) == F(35, 2) * 10**9
    with pytest.raises(KeyError):
        sync_bytes(n, "int4")


def test_sparse_sync_bytes_carry_an_index_per_changed_element():
    n = 70 * 10**9
    assert sync_bytes(n, "bf16", changed_frac=F(1, 100)) == F(42, 10) * 10**9
    assert sync_bytes(n, "bf16", changed_frac=F(1, 100), index_bytes=8) == F(7) * 10**9
    assert sync_bytes(n, "bf16", changed_frac=F(1, 100), shards=8) == F(42, 80) * 10**9
    assert sync_bytes(n, "bf16", changed_frac=0) == 0
    assert sync_bytes(n, "bf16", changed_frac=1) == 3 * sync_bytes(n, "bf16")
    for bad in (F(-1, 100), F(101, 100)):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            sync_bytes(n, "bf16", changed_frac=bad)
    for bad in (0, 1.5):
        with pytest.raises(ValueError, match="shards"):
            sync_bytes(n, "bf16", shards=bad)


def test_breakeven_of_sparse_against_full_sync():
    assert breakeven("bf16") == F(1, 3)
    assert breakeven("fp32") == F(1, 2)
    assert breakeven("fp8") == F(1, 5)
    assert breakeven("bf16", index_bytes=8) == F(1, 5)
    n = 70 * 10**9
    full = sync_bytes(n, "bf16")
    b = breakeven("bf16")
    assert sync_bytes(n, "bf16", changed_frac=b) == full
    assert sync_bytes(n, "bf16", changed_frac=b - F(1, 1000)) < full
    assert sync_bytes(n, "bf16", changed_frac=b + F(1, 1000)) > full
    b8 = breakeven("bf16", index_bytes=8)
    assert sync_bytes(n, "bf16", changed_frac=b8, index_bytes=8) == full


def test_transfer_seconds_at_line_rate():
    # 140 GB 走一条 400 Gbps（50 GB/s）的链路：2.8 秒
    assert transfer_seconds(F(140 * 10**9), 400) == F(14, 5)
    assert transfer_seconds(F(35, 2) * 10**9, 400) == F(7, 20)
    assert transfer_seconds(F(42, 10) * 10**9, 400) == F(21, 250)
    assert transfer_seconds(F(140 * 10**9), 200) == F(28, 5)
    for bad in (0, -400):
        with pytest.raises(ValueError, match="gbps"):
            transfer_seconds(1, bad)
```

输入都用 `fractions.Fraction`，本页「推导」一节的数逐个精确核对：玩具（6、1、1，切换和同步各 1，8 张卡）共置 9，分离、落后一个版本时 6 张卡生成也是 9，不允许落后时 5 张卡、$239/15$；训练换成 2 以后 5 张卡、10.6，比共置的 10 慢；最好的比例让两边相等，一样快时取卡少的；70B 的 BF16 是 140 GB，400 Gbps 上 $14/5$ 秒，切成 8 份每份 17.5 GB；$f = 1\%$ 时 4.2 GB；临界比例 $1/3$ 两侧稀疏同步和全量谁大。都不计时。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-gym/test_rl_frameworks.py`
Expected：`ModuleNotFoundError: No module named 'rl_frameworks'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-gym/rl_frameworks.py`：

```python
"""rl-frameworks 的手撕：共置和分离时一步 RL 的时间、最好的卡数划分、一次权重同步要搬多少字节。

纯 Python 的玩具模型。t_gen、t_logp、t_train 是全部的卡都用上时生成、算旧策略的 log 概率、
训练各要的时间，卡少了时间按比例变长；不算长尾、显存和通信的细节。
"""

from fractions import Fraction

DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp8": 1}


def check_times(*ts):
    if any(t < 0 for t in ts):
        raise ValueError("times must be >= 0")


# @region:main
def colocated_step_time(t_gen, t_logp, t_train, t_switch):
    # @step:1 共置：几个阶段轮流用全部的卡，一步是几段相加
    # t_switch 是切换的时间：换出显存，在训练和生成的并行方式之间重新切分权重
    check_times(t_gen, t_logp, t_train, t_switch)
    return t_gen + t_logp + t_train + t_switch  # @hl:place


def disaggregated_step_time(t_gen, t_logp, t_train, alpha, t_sync, overlap=True):
    # @step:2 分离：比例 alpha 的卡只生成，其余的卡算 log 概率和训练
    check_times(t_gen, t_logp, t_train, t_sync)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    gen = t_gen / alpha
    train = (t_logp + t_train) / (1 - alpha)
    # @step:3 落后一个版本时，生成下一批和训练这一批同时跑，一步由慢的一边决定
    # ⚠️ 重叠的代价是训练用的数据落后一个版本；不重叠时两边轮流等对方
    if overlap:
        return max(gen, train) + t_sync  # @hl:async
    return gen + train + t_sync


def best_split(t_gen, t_logp, t_train, n_gpus, t_sync, overlap=True):
    # @step:4 卡数是整数，逐个试分给生成的卡数；一样快时取生成的卡少的
    if not isinstance(n_gpus, int) or n_gpus < 2:
        raise ValueError("need an integer n_gpus >= 2")
    best = None
    for g in range(1, n_gpus):
        a = Fraction(g, n_gpus)  # 用分数，几种划分一样快时能精确比较
        t = disaggregated_step_time(t_gen, t_logp, t_train, a, t_sync, overlap)
        if best is None or t < best[1]:
            best = (g, t)
    return best


def sync_bytes(n_params, dtype, changed_frac=None, index_bytes=4, shards=1):
    # @step:5 全量同步：参数个数乘每个元素的字节数；切成 shards 份并行搬，每份是 1/shards
    if not isinstance(shards, int) or shards < 1:
        raise ValueError("shards must be an integer >= 1")
    per = DTYPE_BYTES[dtype]
    if changed_frac is None:
        total = n_params * per
    else:
        # @step:6 稀疏同步：只搬变了的元素，每个多带一个 index_bytes 字节的下标
        if not 0 <= changed_frac <= 1:
            raise ValueError("changed_frac must be in [0, 1]")
        total = n_params * changed_frac * (per + index_bytes)
    return total / shards  # @hl:wsync


def breakeven(dtype, index_bytes=4):
    # 💡 变了的比例超过它时，稀疏同步反而比全量大；BF16 加 4 字节的下标是 1/3
    per = DTYPE_BYTES[dtype]
    return Fraction(per, per + index_bytes)


def transfer_seconds(nbytes, gbps):
    # 按链路的标称带宽算的理想时间，不算协议开销、重新切分和多条链路并行
    if gbps <= 0:
        raise ValueError("gbps must be > 0")
    return nbytes * 8 / (gbps * 10**9)
# @endregion
```

区域里每行不超过 81 列（汉字按两列算），1280 下代码框不横向滚动。区域要以 `# @endregion` 结束：规划时第一版漏了这一行，构建在渲染本页时报「region "main" is never closed」。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-gym/test_rl_frameworks.py`
Expected：`14 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-gym/test_rl_frameworks.py`（在仓库根目录跑，CI 版本的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`14 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/rl-gym/test_rl_frameworks.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/rl-gym/rl_frameworks.py .superpowers/sdd/10c-logs/rl_frameworks.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. `    return t_gen + t_logp + t_train + t_switch  # @hl:place` 改成 `    return t_gen + t_logp + t_train  # @hl:place`（共置不算切换）：`5 failed`
2. `    train = (t_logp + t_train) / (1 - alpha)` 改成 `    train = t_train / (1 - alpha)`（分离时训练一侧漏了算 log 概率）：`6 failed`
3. `    gen = t_gen / alpha` 改成 `    gen = t_gen * alpha`（卡少了生成反而变快）：`9 failed`
4. `        return max(gen, train) + t_sync  # @hl:async` 改成 `        return min(gen, train) + t_sync  # @hl:async`（重叠时取快的一边）：`7 failed`
5. `        return max(gen, train) + t_sync  # @hl:async` 改成 `        return max(gen, train)  # @hl:async`（重叠时不算权重同步）：`5 failed`
6. `        t = disaggregated_step_time(t_gen, t_logp, t_train, a, t_sync, overlap)` 改成 `        t = disaggregated_step_time(t_gen, t_logp, t_train, a, t_sync)`（`best_split` 不把 `overlap` 传下去）：`2 failed`
7. `        if best is None or t < best[1]:` 改成 `        if best is None or t <= best[1]:`（一样快时取生成的卡多的）：`2 failed`
8. `    for g in range(1, n_gpus):` 改成 `    for g in range(1, n_gpus - 1):`（最后一种划分没试）：`1 failed`
9. `    if not 0 < alpha < 1:` 改成 `    if not 0 <= alpha < 1:`（alpha = 0 不报错）：`1 failed`
10. `or n_gpus < 2:` 改成 `or n_gpus < 1:`（1 张卡也去划分）：`1 failed`
11. `"bf16": 2` 改成 `"bf16": 4`（BF16 按 4 字节算）：`3 failed`
12. `    return total / shards  # @hl:wsync` 改成 `    return total  # @hl:wsync`（切成几份并行搬时每份没有变少）：`2 failed`
13. `        total = n_params * changed_frac * (per + index_bytes)` 改成 `        total = n_params * changed_frac * per`（稀疏同步不带下标）：`2 failed`
14. `    return Fraction(per, per + index_bytes)` 改成 `    return Fraction(index_bytes, per + index_bytes)`（临界比例用了下标的字节数）：`1 failed`
15. `    return nbytes * 8 / (gbps * 10**9)` 改成 `    return nbytes / (gbps * 10**9)`（字节当成比特）：`1 failed`
16. `        if not 0 <= changed_frac <= 1:` 改成 `        if not 0 <= changed_frac < 1:`（全部都变的比例 1 也报错）：`1 failed`
17. `    if any(t < 0 for t in ts):` 改成 `    if any(t < -1 for t in ts):`（负的时间不报错）：`2 failed`
18. `    if gbps <= 0:` 改成 `    if gbps < 0:`（带宽 0 不报错）：`1 failed`
19. `or shards < 1:` 改成 `or shards < 0:`（切成 0 份不报错）：`1 failed`

几条典型的错：共置漏了切换，重叠时取了快的一边，同步时间漏加，生成的时间乘了比例而不是除以比例，一样快时取了卡多的，字节数用错了 dtype、漏除分片数，稀疏同步漏了下标的字节，带宽忘了乘 8。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/rl-frameworks.spec.ts`：

```ts
import { expect, test, type Locator } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/rl-frameworks/';
const TITLE = '「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页';
const CODE = 'figure.ac';
const LINES = {
  place: 'return t_gen + t_logp + t_train + t_switch',
  async: 'return max(gen, train) + t_sync',
  wsync: 'return total / shards',
} as const;
const panel = (page: import('@playwright/test').Page, kind: string) => page.locator(`.rfp[data-rfp="${kind}"]`);
const gpus = (loc: Locator) => loc.locator('.rfp__gpu').evaluateAll((gs) => gs.map((g) => g.className.replace('rfp__gpu rfp__gpu--', '')));

test('four panels with the default placement on 8 GPUs and four lines each, and a table of four frameworks', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  await expect(page.locator('.cmp__panel')).toHaveCount(4);
  await expect(page.locator('.cmp__name')).toHaveText(['verl', 'OpenRLHF', 'slime', 'AReaL']);
  await expect(page.locator('.cmp__arrow:visible')).toHaveCount(0);
  await expect(page.locator('.rfp')).toHaveCount(4);
  expect(await gpus(panel(page, 'verl'))).toEqual(Array(8).fill('both'));
  for (const k of ['openrlhf', 'slime', 'areal']) {
    expect(await gpus(panel(page, k)), k).toEqual(['train', 'train', 'train', 'train', 'gen', 'gen', 'gen', 'gen']);
  }
  await expect(page.locator('.rfp__line .rfp__k')).toHaveText(Array(4).fill(['摆放', '同步', '过时', '权重']).flat());
  await expect(panel(page, 'verl').locator('.rfp__cap')).toHaveText('8 张卡都分时做训练和生成');
  await expect(panel(page, 'areal').locator('.rfp__cap')).toHaveText('训练和生成各 4 张，和 GSM8K 的例子一样');
  await expect(panel(page, 'verl').locator('.rfp__line[data-k="过时"]')).toHaveText(/最多差 8 个版本，超了默认丢掉；上限是 max_off_policy_threshold/);
  await expect(panel(page, 'openrlhf').locator('.rfp__line[data-k="过时"] code')).toHaveText('--train.async_queue_size');
  await expect(panel(page, 'slime').locator('.rfp__line[data-k="过时"] code')).toHaveText(['staleness/mean', 'staleness/max']);
  await expect(panel(page, 'areal').locator('.rfp__line[data-k="同步"] code')).toHaveText('max_head_offpolicyness');

  await expect(page.locator('.cmp__table thead th')).toHaveText(['框架', '控制', '摆放', '训练后端', '推理引擎', '同步还是异步', '权重同步']);
  await expect(page.locator('.cmp__table tbody th')).toHaveText(['verl', 'OpenRLHF', 'slime', 'AReaL']);
  await expect(page.locator('.cmp__table td[data-hl="place"]')).toHaveText(['共置', '分卡', '分卡', '分卡']);
  await expect(page.locator('.cmp__table td[data-hl="wsync"]')).toHaveText(['all_gather 或 NCCL', 'NCCL', 'IPC、NCCL、磁盘', 'NCCL 或磁盘']);
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its lines of the panels and its column of the table', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [key, n] of [
    // 「摆放」的表头和 4 格 + 每个面板的卡和「摆放」一行（4 × 2）+ 代码一行
    ['place', 14],
    // 「同步还是异步」的表头和 4 格 + 每个面板的「同步」「过时」两行（4 × 2）+ 代码一行
    ['async', 14],
    // 「权重同步」的表头和 4 格 + 每个面板的「权重」一行 + 代码一行
    ['wsync', 10],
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

test('pointing at a panel line, the GPUs or a cell of the table lights the same key and its line of code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key, n] of [
    ['.rfp[data-rfp="slime"] .rfp__place', 'place', 14],
    ['.cmp__table td[data-hl="async"]', 'async', 14],
    ['.rfp[data-rfp="areal"] .rfp__line[data-k="过时"]', 'async', 14],
    ['.rfp[data-rfp="verl"] .rfp__line[data-k="权重"]', 'wsync', 10],
  ] as const) {
    await page.goto(URL);
    const t = page.locator(target).first();
    await t.scrollIntoViewIfNeeded();
    await point(t, mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the other columns light nothing, and the code is the step-time model, the split and the sync bytes', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.cmp__table thead th[data-hl]')).toHaveCount(3);
  await expect(page.locator('.rfp__cap[data-hl]')).toHaveCount(0);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/rl_frameworks.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def colocated_step_time(t_gen, t_logp, t_train, t_switch):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of [
    'Actor-critic：critic、TD 误差与 n 步回报',
    'baseline、优势与方差缩减',
    '从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码',
    '异步 rollout：长尾、过时数据与 decoupled PPO',
    'ZeRO-1/2/3 与 FSDP',
  ]) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('training GPUs are accent, generation GPUs muted and shared ones half and half, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'backgroundColor' | 'backgroundImage' | 'borderTopColor') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const muted = await tokenColor(page, '--viz-muted');
  const train = page.locator('.rfp__gpu--train').first();
  expect(await style(train, 'backgroundColor')).toBe(accent);
  expect(await style(train, 'borderTopColor')).toBe(accent);
  const gen = page.locator('.rfp__gpu--gen').first();
  expect(await style(gen, 'backgroundColor')).toBe(muted);
  const both = page.locator('.rfp__gpu--both').first();
  expect(await style(both, 'borderTopColor')).toBe(accent);
  expect(await style(both, 'backgroundImage')).toBe(`linear-gradient(${accent} 50%, ${muted} 50%)`);
});

test('the panels fit, no line sticks out, no configuration name breaks across lines, and the notes take two lines at most', async ({ page }) => {
  await page.goto(URL);
  await expectFiguresFit(page);
  const over = await page.locator('.rfp__line, .rfp__place').evaluateAll((rows) =>
    rows.flatMap((r) => [...r.querySelectorAll('*')].filter((c) => c.getBoundingClientRect().right > r.getBoundingClientRect().right + 0.5).map((c) => c.textContent)),
  );
  expect(over).toEqual([]);
  // 行数按 Range 的矩形数不同的 top 算，不用元素高度（含 padding）
  const lineCount = (els: Element[]) =>
    els.map((n) => {
      const r = document.createRange();
      r.selectNodeContents(n);
      return new Set([...r.getClientRects()].map((x) => Math.round(x.top))).size;
    });
  expect(await page.locator('.rfp__v code').evaluateAll(lineCount)).toEqual(Array(await page.locator('.rfp__v code').count()).fill(1));
  const notes = await page.locator('.cmp__note').evaluateAll(lineCount);
  expect(notes.every((n) => n >= 1 && n <= 2), String(notes)).toBe(true);
});

test('five pages point here, four list it as related, and rl-frameworks closes the ten pages of rl-gym', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['async-rollout', 'pd-disaggregation', 'speculative-decoding', 'zero-fsdp']);
  const back = ['rl-gym/async-rollout/', 'distributed/zero-fsdp/', 'inference/speculative-decoding/', 'inference/pd-disaggregation/'];
  for (const p of [...back, 'rl-gym/rl-env-interface/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
  }
  for (const p of back) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="rl-gym/rl-frameworks/"]'), p).toHaveCount(1);
  }
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual([
    'rl-env-interface',
    'verifiers',
    'reward-shaping',
    'code-env-hacking',
    'tool-use-rl',
    'multi-turn-credit',
    'env-scaling',
    'difficulty-curriculum',
    'async-rollout',
    'rl-frameworks',
  ]);
  await expect(page.locator('article[data-topic="rl-frameworks"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 5 的结构数：维度表一列是表头和 4 格共 5 个；`place` 是四个面板的卡和「摆放」一行共 8 个，加 5，共 13，再加代码一行是 14；`async` 是四个面板各两行共 8 个，加 5 和代码一行，也是 14；`wsync` 是四个面板各一行，加 5 和代码一行，共 10。「放得下」那条在 1280 和 390 两个项目里查每一行的子元素不伸出这一行（`getBoundingClientRect`），每个参数名只占一行（`getClientRects`），面板的说明不超过两行。暗色那条比的是计算出来的颜色：只训练的卡是主色，只生成的是灰色，共用的是 `linear-gradient(主色 50%, 灰色 50%)`。最后一条测试跳转 11 次，写了 `test.slow()`。首页卡片的数不在这里查：「RL 基础」和「RL Gym / 环境」做完以后都是「10 个知识点 · 53 题」，按文字找卡片会对不上，由 `samples.spec.ts` 从 `src/content` 算。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改已有页面之前跑。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/rl-frameworks.spec.ts`
Expected：`97 page(s) built`；`14 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-gym/rl-frameworks.mdx`：

```mdx
---
title: RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构
module: rl-gym
order: 10
summary: 一步 RL 里有生成、判分、算 log 概率和训练几类工作，框架要决定谁来调度它们、它们放在哪些卡上、新权重怎样从训练端交给推理引擎。共置让训练和生成分时用同一批卡，每步要换出显存、重新切分权重；分离让两边各用各的卡，可以重叠、可以用不同的卡，代价是每步的权重同步和两边卡数的配比。按 2026 年 12 月的文档，verl 默认共置，OpenRLHF、slime、AReaL 默认分离，四个框架默认都是同步的。
keyPoints:
  - '一步里的角色：推理引擎用 actor 的一份权重生成回答（rollout），verifier 或奖励模型判分，actor 和 reference 对这批回答各算一次 log 概率，PPO 还有 critic 估值（GRPO 一类没有），然后训练 actor，再把新权重交给推理引擎'
  - '控制方式：单控制器是一个驱动进程编排所有角色，好改，但调度的开销大；多控制器是每张卡一个进程，高效，但分布式的计算和通信缠在一起，难改。HybridFlow（2409.19256，verl 的论文）在模型之间用单控制器（建在 Ray 上）、模型内部用多控制器'
  - '共置一步是 $T_\text{gen} + T_\text{logp} + T_\text{train} + T_\text{switch}$；分离、生成落后一个版本时是 $\max(T_\text{gen}/\alpha,\ (T_\text{logp} + T_\text{train})/(1 - \alpha)) + T_\text{sync}$，$\alpha$ 是分给生成的卡的比例。最好的 $\alpha$ 让两边相等，这时两者只差切换和同步那一项；真正的差别来自这个玩具模型没算的长尾、显存和两边对卡的不同需求'
  - '权重同步：训练端按 FSDP 或 Megatron 的方式切权重，推理引擎按自己的张量并行切，每次同步都要重新切分再传。70B 的 BF16 权重是 140 GB，一条 400 Gbps（50 GB/s）的链路理想情况下要 2.8 秒。稀疏同步只传变了的元素和它们的下标，BF16 加 4 字节的下标时，变了的比例低于 1/3 才比全量小'
  - '框架的加速比都是作者自己的设置：HybridFlow 摘要的 1.53 到 20.57 倍是 `Llama` 7B 到 70B、最多 128 张 A100 上相对 DeepSpeed-Chat v0.14.0、OpenRLHF v0.2.5、NeMo-Aligner v0.2.0；OpenRLHF 摘要（v5、v6）的 1.22 到 1.68 倍是 8 张 H200 上相对 verl v0.4.0。现在各家的版本和默认设置都变了'
stats:
  - { value: "1.53–20.57 倍", label: "HybridFlow v2 摘要和 §8：Llama 7B 到 70B、最多 128 张 A100，相对三个当时的框架的吞吐" }
  - { value: "140 GB → 2.8 秒", label: "本页估算：70B 的 BF16 权重走一条 400 Gbps 的链路，不算重新切分和协议开销" }
  - { value: "22.79 → 14.10 小时", label: "verl 异步 trainer 的文档：一个 35B 的 MoE 模型、4 个节点、150 步，同步对分卡异步的小时数" }
questions:
  - id: rlfw-roles
    type: 概念
    q: 一步 RL（PPO 或 GRPO）里有哪些模型和工作？数据怎样在它们之间流动？哪些能同时做，哪些必须等？
    a: |
      - **角色。** actor 是被训练的策略；推理引擎（vLLM、SGLang）拿 actor 的一份权重做 rollout；reward 是 verifier 或奖励模型；reference 是算 KL 用的冻结模型；PPO 还有 critic 估 $\hat V$（见「Actor-critic：critic、TD 误差与 n 步回报」那一页），GRPO 一类用组内的平均代替，没有 critic。
      - **一步的数据流。** 提示交给推理引擎，自回归地写出回答；reward 给每条回答判分；actor 和 reference 对同一批回答各做一次前向，得到逐 token 的 log 概率；算优势（GAE 或组内归一化，见「baseline、优势与方差缩减」那一页）；actor（和 critic）按 mini-batch 更新几次；新权重交给推理引擎，下一步开始。
      - **为什么训练端要重算 log 概率。** 推理引擎和训练端的 kernel、精度、batch 的拼法不同，同一个回答两边算出的概率不完全一样；PPO 的比值要用训练端的数，两边的差和修正见「训推不一致与修正」那一页。
      - **哪些能同时做。** 判分、reference 和 actor 的 log 概率互不依赖，可以一起算；判分也不用等整批写完，一条写完就能判。训练要等这一批的数据；生成下一批要等新权重，除非允许它落后一个版本，那就是异步（见「异步 rollout：长尾、过时数据与 decoupled PPO」那一页）。多轮任务里生成还要等环境（工具调用、执行代码，见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页）。
      - **框架管什么。** 谁来调度这些工作（控制方式），它们放在哪些卡上（共置还是分离），新权重怎样从训练端交给推理引擎（权重同步）。回答长时生成往往是一步里最慢的一段，框架的很多设计都围着它转。
  - id: rlfw-compare
    type: 对比
    q: 对照本页「图示」一节，共置和分离各省在哪、代价是什么？四个框架默认用哪一种，怎样换成另一种？
    a: |
      - **共置。** 训练和生成分时用同一批卡，每一段都能用上全部的卡，权重不用过网络。代价是每步切换：推理引擎的权重和 KV cache 要给训练的参数、梯度和优化器状态让出显存，权重还要在训练和生成的并行方式之间重新切分（HybridFlow 的 3D-HybridEngine 就做这件事）。两段只能用同样的卡和同样的卡数，StreamRL（2504.15930）的摘要把这叫资源耦合；同步时一个 batch 的长尾也拖住全部的卡。
      - **分离。** 训练和生成各用各的卡：允许落后一个版本时两边同时跑，两边也可以配不同的卡数、不同的卡，甚至放在不同的机房（StreamRL §7.3 让生成在 H20 的集群上、训练在 H800 上）。代价是每步把权重从训练端传给推理引擎，卡数配错了一边空等；StreamRL 的摘要说分离还有两类气泡，阶段之间互相等的流水线气泡，和长短不齐造成的长尾气泡。
      - **玩具里的比较。** 本页「推导」一节：生成 6、log 概率 1、训练 1，切换和同步各 1，8 张卡时共置一步 9；分离、落后一个版本，6 张卡生成时两边都是 8，一步也是 9；分离而不允许落后时最好是 5 张卡生成，约 15.93。HybridFlow v2 §8.3 的实验（同步的 PPO 一类算法、A100）里，16 到 64 张卡时把所有模型共置最快。
      - **四个框架的默认。** 维度表的「摆放」一列：verl 默认共置（`hybrid_engine: true`），`separate_async` 让生成用单独的卡；OpenRLHF 不加选项时各模型和 vLLM 分卡，`--train.colocate_all` 加两个 sleep 选项改成共置，它的文档推荐共置；slime 默认分卡，`--colocate` 改成共置；AReaL 默认分卡（`separation`），它用 `NCCL` 同步权重时要求训练和生成不共用卡。
      - **怎么选（本页的读法）。** 卡少、模型能放下、回答长度差不多、同步训练时，共置省事；回答长、长尾重、想异步，或者生成和训练想用不同的卡时，分离更合适，同时要配好两边的卡数。

      **追问：分离以后两边的卡还会空着吗？** 2026 年的 BiDiRL（2607.09207，7 位作者，只看了摘要）的标题说的是给分离、异步的 RL 后训练做双向的资源调度；摘要说，在两个 32 张 GPU 的测试平台上，吞吐最多是 veRL、AReaL、`ROLL` 这些系统的 1.94 倍。
  - id: rlfw-sync
    type: 计算
    q: 训练端把 70B 的 BF16 权重同步给推理引擎，一次要搬多少字节？一条 400 Gbps 的链路要多久？为什么实际更慢？每步都同步全量权重有必要吗？
    a: |
      - **字节数。** $70 \times 10^9$ 个参数，每个 2 字节，140 GB。400 Gbps 是 50 GB/s，一条链路理想情况下 $140/50 = 2.8$ 秒（本页「手撕」一节的 `sync_bytes` 和 `transfer_seconds`）。
      - **为什么实际更慢。** 训练端的权重按 FSDP 或 Megatron 的方式切在很多卡上（见「ZeRO-1/2/3 与 FSDP」那一页），推理引擎按自己的张量并行切；同步前要把切片拼齐、按推理端的切法重新切分，再发出去。verl 文档的 checkpoint engine 基准表里，`nccl` 后端在 4 台 8 卡的 H100、400 Gbps 的 InfiniBand 上同步 `Qwen3-30B-A3B` 约 7 秒，合 8.25 GB/s；表的注释说这只算接收权重，没有用 `CUDA IPC` 交给 vLLM 或 SGLang。它的 sharded_p2p 文档说，`nccl` 和 `nixl` 两个后端在训练端把整个张量拼齐，从 rank 0 发给每个 rollout worker，`Qwen3-235B-A22B` 上训练端 16 张卡和 32 张卡都要约 20 秒。
      - **并行地搬。** 训练端和推理端按同样的方式切成 8 份、各走一条 400 Gbps 的链路时，每条 17.5 GB、0.35 秒。共置时不过网络，在同一批卡上重新切分（verl 共置时的 `naive` 后端用 all_gather）。
      - **有必要每步全量吗。** SparseRL-Sync（2605.07330 v1）的摘要说，主流大模型的 RL 里参数在元素级常常 99% 以上不变；它只传变了的元素的下标和数值，在推理端无损地重建。变了的比例是 $f$、每个下标 4 字节时，BF16 要搬 $N f (2 + 4)$ 字节，$f < 1/3$ 才比全量的 $2N$ 小；$f = 1\%$ 时 70B 是 4.2 GB，是全量的 3%。它的图 1 说，在 8B 到 671B 的几种规模上原始负载小 32 到 54 倍。

      **追问：别的系统也看到相邻版本之间变化不大吗？** 2026 年的两篇（都只看了摘要）在各自的负载里都这样说。CoRoll（2612.16393，4 位作者）说相邻策略的 BF16 权重字节里变了的不到 1%，在 2B 到 8B 的模型、8 到 64 张 GPU 的数学和代码负载上，吞吐最多是 Laminar 的 2.90 倍、`PSRL` 的 2.53 倍。`AReaL-DTE`（2608.00455，10 位作者）说变了的 BF16 元素不到 2%，跨集群时最多比 ByteCheckpoint 快 19.9 倍、比 `PULSE` 快 3.2 倍。同年的 Unison（2612.18092，8 位作者，只看了摘要）换了个思路，在 `CXL` 内存池里放一份权重，同时当训练端的卸载层和共享层。
  - id: rlfw-longtail
    type: 开放
    q: rollout 的长尾（少数回答特别长）拖慢整步，有哪些处理办法？各自的代价是什么？
    a: |
      - **不等它：异步和 partial rollout。** 生成端领先训练端几个版本，写到一半的回答换上新权重接着写，代价是数据过时、要 decoupled PPO 一类的修正，见「异步 rollout：长尾、过时数据与 decoupled PPO」那一页。
      - **把长尾集中起来。** RollPacker（2509.21009）的摘要说，它把会写出长回答的提示集中到个别几步（长轮），多数步只有长度均衡的短回答；它是同步的 RL，`Qwen2.5` 系列、最多 128 张 H800 上，训练时间相对 veRL 缩短到原来的 1/2.03 到 1/2.56，相对 RLHFuse 最多快 2.24 倍。代价是要事先挑出哪些提示会写得长（本页的读法）。
      - **几个版本同时在跑。** `DORA`（2604.26256 v3）的摘要说，它在 rollout 集群里同时维持几个策略版本，解决长短不齐的生成，不改算法；相对同步训练，端到端吞吐最多 2.12 倍、rollout 阶段最多快 8.2 倍。代价是推理端要同时放几份权重（本页的读法）。
      - **让长尾那段写得快。** 2604.26779（v2）在 NeMo RL（vLLM 生成、Megatron 训练）里用投机解码给 rollout 加速，同步和异步的流水线都支持；8B 规模的推理后训练里 rollout 最多快 1.8 倍、整步最多快 1.4 倍，学习的动态不变；独立的草稿模型和 n-gram 草稿接受长度不小，却比自回归还慢；异步时最好的卡数分配往训练一侧偏，固定卡数时最好的投机配置比最好的非投机配置最多快 2.0 倍。和服务时不同的地方有两点（本页的读法）。长尾那段 batch 里只剩几条回答，decode 受显存带宽限制，正是投机解码划算的情形（见「投机解码：draft–verify 与无损的拒绝采样」那一页）；策略每步都在变，草稿要跟着它。
      - **截断。** 给回答设长度上限最简单，代价是被截断的回答拿不到完整的奖励，被截断的样本怎样处理见「从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码」那一页的 `truncated`。

      **追问：同步训练里还能怎样减少空等？** 2026 年的 `TAILROLL`（2611.22206，8 位作者，只看了摘要）把浪费分成分配不均和等最长的那条两种，rollout 的气泡少了 21% 到 74%。同年的 AdaFloor（2611.06984，4 位作者，只看了摘要）说，MoE 的同步 rollout 里做完的卡还要为别的卡服务专家的请求，在它的测量里这段时间约占 rollout 分配的加速器时间的三分之一；相对 verl，rollout 吞吐高 52.74%。同年的 RolloutPipe（2606.26997，4 位作者，只看了摘要）每当一个完整的组写完就送去训练，保持 on-policy；在 `Qwen3-1.7B`、四个推理和科学的基准、十二种 rollout 设置上，相对 slime 把从 rollout 到训练结束的时间缩短 30.7% 到 42.3%。
  - id: rlfw-tradeoffs
    type: 开放
    q: verl、OpenRLHF、slime、AReaL 各自的设计取舍是什么？框架论文里的加速比该怎样读？
    a: |
      - **verl。** 论文是 HybridFlow（2409.19256 v2，EuroSys 2025），用混合的控制方式，加上 3D-HybridEngine，共置时在训练和生成的切分之间重新切分 actor（§5.3、§7：两种切分的权重放在不同的显存缓冲区，训练时把生成用的那份换到 CPU）。论文只做同步的 PPO 一类算法。现在的文档（v0.10.0）默认共置、同步，另有 `colocate_async`、`separate_async` 两种异步；训练后端有 FSDP、FSDP2、Megatron，推理引擎有 vLLM、SGLang 和 Hugging Face Transformers。旧的 one-step-off 和完全异步两个 recipe 搬到了 verl-recipe，固定在 v0.9.1。
      - **OpenRLHF。** 论文（2405.11143）v1 到 v4 的摘要说，它用 Ray、vLLM 和 DeepSpeed 为 70B 以上的模型重新设计调度，不像已有的框架那样把四个模型共置在同一批卡上；正文说四个模型由 Ray 分到不同的卡上，也可以合并或卸载，DeepSpeed ZeRO-3 训练、vLLM 生成，用 `NCCL` 把权重从训练端同步给 vLLM。现在的文档（v0.12.0）推荐共置的 Hybrid Engine，默认同步，`--train.async_enable` 打开异步。
      - **slime。** 没有论文。`README` 和文档（v0.4.0）说：Megatron 训练、SGLang 生成，只有一个 `train.py` 入口；默认分卡，`--colocate` 共置；完全异步是换一个 rollout 函数，要分卡才有重叠；过时的程度只记录，文档里没找到上限。共置时用 `CUDA IPC` 同步权重，分卡时用 `NCCL` 或磁盘。
      - **AReaL。** 论文（2505.24298 v5，NeurIPS 2025）从一开始就是完全异步：生成和训练在不同的卡上，$\eta$ 限制数据最多落后几个版本，decoupled PPO，换权重时打断正在写的回答、重算 KV cache；论文里训练端把参数存进分布式存储（§4.1），调度用 `SLURM`（§6）。现在的文档（v2.1.2）是单控制器，训练脚本通过远程调用编排各个 worker（调度器那一节还标着实验性），`max_head_offpolicyness` 默认 0，也就是同步。
      - **怎么读加速比。** HybridFlow 的 1.53 到 20.57 倍：`Llama` 7B 到 70B、最多 128 张 A100-80GB，基线是 DeepSpeed-Chat v0.14.0、OpenRLHF v0.2.5、NeMo-Aligner v0.2.0；1.53 是 ReMax、7B、128 张卡上相对最好的基线 OpenRLHF，20.57 是 PPO、34B 上相对 NeMo-Aligner（§8.2）。OpenRLHF v5、v6 摘要的 1.22 到 1.68 倍：OpenRLHF v0.8.5 相对 verl v0.4.0，8 张 H200，1.5B、7B、14B 三个模型，生成长度 1K 到 8K，按几何平均（§4.1）；v1 到 v4 的摘要没有加速比。每家都拿别家较早的版本、在自己选的模型和集群上比，换一个设置结论可能就变了。
      - **容错。** 训得久了总会遇到故障。RobustRL（2512.22492）的摘要说，它把训练、rollout 和管理拆成几个角色，只恢复出故障的那个角色、接回还活着的，在 256 张 GPU、`Qwen3-8B-Math`、10% 的故障注入频率下，有效训练时间占比在 80% 以上（ByteRobust 是 60%），端到端训练快 8.4% 到 17.4%。

      **追问：基于 slime 的生产系统？** 2026 年的 Miles v0.1（2609.08368，RadixArk 团队和 12 位作者，只看了摘要）说它「建立在 slime 简洁的设计之上」：SGLang 写的 rollout 引擎，训练端可选 Megatron 或 PyTorch FSDP，三种权重同步的传输方式对应不同的部署拓扑；在 `GLM-5.2`（`744B-A40B`）上做终端编程任务的完全异步 agentic RL，64 张 `GB300`，前 30 步的中位步长 263 秒。

      **追问：论文里的新方法有多少进了框架？** 2026 年的 2610.28027（单作者，只看了摘要）追溯了七个开源 RL 后训练框架的提交历史，对照 2025 年 1 月到 2026 年 6 月筛过的 6,939 篇 arXiv 论文：1,598 篇提出通用 RL 训练方法的论文里，37 篇进了一个或几个框架；被收录的更常训练 30B 以上的策略（41% 对 10%），更常改现有 loss 里的系数、clip、mask 或权重（29% 对 9%）。

      **追问：环境出了故障呢？** 2026 年的 Belayer（2608.14635，5 位作者，只看了摘要）对 rollout worker 的局部故障重用 GPU 上的权重和 KV 的内存分配，从记下的 token 前缀重建 KV，比引擎冷启动最多快 42 倍；对环境故障完整地快照和恢复容器的文件系统和运行状态，恢复快 1.5 到 3.5 倍。
related: [async-rollout, zero-fsdp, speculative-decoding, pd-disaggregation]
papers:
  - { title: "OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework", arxiv: "2405.11143", year: 2024 }
  - { title: "HybridFlow: A Flexible and Efficient RLHF Framework", arxiv: "2409.19256", year: 2024 }
  - { title: "StreamRL: Scalable, Heterogeneous, and Elastic RL for LLMs with Disaggregated Stream Generation", arxiv: "2504.15930", year: 2025 }
  - { title: "AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning", arxiv: "2505.24298", year: 2025 }
  - { title: "RollPacker: Mitigating Long-Tail Rollouts for Fast, Synchronous RL Post-Training", arxiv: "2509.21009", year: 2025 }
  - { title: "Role-Based Fault Tolerance System for LLM RL Post-Training", arxiv: "2512.22492", year: 2025 }
  - { title: "DORA: A Scalable Asynchronous Reinforcement Learning System for Language Model Training", arxiv: "2604.26256", year: 2026 }
  - { title: "Accelerating RL Post-Training Rollouts via System-Integrated Speculative Decoding", arxiv: "2604.26779", year: 2026 }
  - { title: "SparseRL-Sync: Lossless Weight Synchronization with ~100x Less Communication", arxiv: "2605.07330", year: 2026 }
  - { title: "RolloutPipe: Overlapping Pipelined Rollout and Training in Disaggregated On-Policy LLM Reinforcement Learning", arxiv: "2606.26997", year: 2026 }
  - { title: "Bidirectional Resource Scheduling for Disaggregated and Asynchronous RL Post-Training", arxiv: "2607.09207", year: 2026 }
  - { title: "AReaL-DTE: Sparse Policy-Weight Transfer for Online Agentic Reinforcement Learning", arxiv: "2608.00455", year: 2026 }
  - { title: "Belayer: Efficient Fault Tolerance for LLM Agentic RL Training", arxiv: "2608.14635", year: 2026 }
  - { title: "Miles v0.1: Production-Level Post-Training", arxiv: "2609.08368", year: 2026 }
  - { title: "From RL Papers to Framework Code: Inclusion and Review in Seven Open-Source Training Frameworks", arxiv: "2610.28027", year: 2026 }
  - { title: "AdaFloor: Adaptive Floor Planning and Rank-Time Reuse for Long-Tail MoE RL Rollouts", arxiv: "2611.06984", year: 2026 }
  - { title: "TAILROLL: Tail-Aware Rollout Acceleration for RL-Based LLM Post-Training", arxiv: "2611.22206", year: 2026 }
  - { title: "CoRoll: Fast and Memory-Efficient Mixed-Version Rollout for Asynchronous RL Post-Training", arxiv: "2612.16393", year: 2026 }
  - { title: "Unison: Unifying Weight Synchronization and Weight Offloading for LLM RL Post-Training via CXL Memory Pool", arxiv: "2612.18092", year: 2026 }
reviewed: false
updated: 2026-12-18
---

import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import RlFwPanel from '@/components/viz/RlFwPanel';

## 直觉

一步 RL 有几类工作：推理引擎生成回答（rollout），verifier 或奖励模型判分，actor 和 reference 对这批回答各算一次 log 概率，然后训练 actor（PPO 还要训练 critic）。生成是自回归的，交给推理引擎（vLLM、SGLang）；训练交给训练端（FSDP、Megatron、DeepSpeed，见「ZeRO-1/2/3 与 FSDP」那一页）。同一份 actor 的权重在两边切法不同。

RL 框架要回答三个问题：谁来调度这些工作，它们放在哪些卡上，新权重怎样从训练端交给推理引擎。HybridFlow（verl 的论文）的摘要说，单控制器（一个驱动进程编排所有角色）调度的开销大，多控制器（每张卡一个进程）又因为分布式的计算和通信缠在一起而不灵活；它在模型之间用单控制器（建在 Ray 上，v2 §7），模型内部用多控制器。

<mark>共置让训练和生成分时用同一批卡，每步要换出显存、重新切分权重；分离让两边各用各的卡、可以重叠，每步要把权重搬过网络，还要配好两边的卡数。在一个时间和卡数成反比的玩具模型里，两者最好的一步只差切换和同步那一项；真正的差别来自长尾、显存和两边对卡的不同需求。</mark>

异步（生成端领先训练端几个版本，生成端 / 训练端也叫 actor / learner）是另一个维度，它的算法问题见「异步 rollout：长尾、过时数据与 decoupled PPO」那一页；本页讲卡怎样分、权重怎样传。

## 图示

<Compare
  label="verl、OpenRLHF、slime、AReaL 各一个面板：默认怎样把 8 张卡分给训练和生成，同步还是异步，过时的数据怎样限制，权重怎样同步"
  legend={[
    { tone: 'accent', label: '只训练的卡' },
    { tone: 'muted', label: '只生成的卡' },
  ]}
  legendNote="上半主色、下半灰色的卡是训练和生成分时共用"
  corner="框架"
  columns={[
    { label: '控制' },
    { label: '摆放', hl: 'place' },
    { label: '训练后端' },
    { label: '推理引擎' },
    { label: '同步还是异步', hl: 'async' },
    { label: '权重同步', hl: 'wsync' },
  ]}
  rows={[
    { name: 'verl', cells: ['混合控制器', '共置', 'FSDP、Megatron', 'vLLM、SGLang', '同步', 'all_gather 或 `NCCL`'] },
    { name: 'OpenRLHF', cells: ['Ray 调度', '分卡', 'DeepSpeed', 'vLLM', '同步', '`NCCL`'] },
    { name: 'slime', cells: ['Ray 调度', '分卡', 'Megatron', 'SGLang', '同步', '`IPC`、`NCCL`、磁盘'] },
    { name: 'AReaL', cells: ['单控制器', '分卡', 'Megatron、FSDP2', 'SGLang、vLLM', '同步', '`NCCL` 或磁盘'] },
  ]}
  mobile="stack"
>
  <ComparePanel name="verl" note="FSDP 或 Megatron 训练，vLLM 或 SGLang 生成">
    <RlFwPanel kind="verl" />
  </ComparePanel>
  <ComparePanel name="OpenRLHF" note="DeepSpeed 训练，vLLM 生成">
    <RlFwPanel kind="openrlhf" />
  </ComparePanel>
  <ComparePanel name="slime" note="Megatron 训练，SGLang 生成，没有论文">
    <RlFwPanel kind="slime" />
  </ComparePanel>
  <ComparePanel name="AReaL" note="Megatron、FSDP2 或 Archon 训练，SGLang 或 vLLM 生成">
    <RlFwPanel kind="areal" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到一个面板的卡或某一行上（手机上点一下），四个面板里同一类的行、维度表里对应的一列和「手撕」里对应的一行一起高亮。卡和「摆放」一行对应共置一步的时间，「同步」「过时」两行对应分离时生成和训练重叠的那一行，「权重」一行对应同步字节数的那一行；「控制」「训练后端」「推理引擎」三列不接代码，面板里也没有对应的行。

示意：面板和维度表按 2026 年 12 月 18 日读的各家文档写（verl v0.10.0、OpenRLHF v0.12.0、slime v0.4.0、AReaL v2.1.2），维度表的「摆放」「同步还是异步」两列是默认值，以后可能会变。分卡时训练和生成各 4 张是示意，比例由用户配，AReaL 的 `GSM8K` 例子正好是各 4 张；训练那一侧放 actor、reference、critic 和 reward。论文里的设计和现在的文档不完全一样：HybridFlow 只做同步的 PPO 一类算法，AReaL 的论文默认就是异步的，训练端经分布式存储交出权重。slime 没有论文，一栏只按它的 `README` 和文档写，文档里没找到的写「没找到」。

  </Fragment>
</Compare>

## 推导

**记号。** $T_\text{gen}$、$T_\text{logp}$、$T_\text{train}$ 是全部的卡都用上时生成、算 log 概率、训练一个 batch 的时间；$T_\text{switch}$ 是共置时一步里切换的时间，$T_\text{sync}$ 是分离时一步里同步权重的时间；$\alpha$ 是分离时分给生成的卡的比例。这个玩具模型假设时间和卡数成反比，不算长尾。

**共置。** 几段轮流用全部的卡：

$$
T_\text{co} = T_\text{gen} + T_\text{logp} + T_\text{train} + T_\text{switch}
$$

**分离，生成落后一个版本。** 生成下一批和训练这一批同时跑，一步由慢的一边决定：

$$
\begin{aligned}
T_\text{sep}(\alpha) &= \max\Big(\frac{T_\text{gen}}{\alpha},\ \frac{T_\text{logp} + T_\text{train}}{1 - \alpha}\Big) \\
&\quad + T_\text{sync}
\end{aligned}
$$

左边随 $\alpha$ 变小，右边随 $\alpha$ 变大，最小值在两边相等的地方：

$$
\alpha^* = \frac{T_\text{gen}}{T_\text{gen} + T_\text{logp} + T_\text{train}}
$$

这时一步是 $T_\text{gen} + T_\text{logp} + T_\text{train} + T_\text{sync}$，和共置只差 $T_\text{switch}$ 换成了 $T_\text{sync}$。取 $T_\text{gen} = 6$、$T_\text{logp} = T_\text{train} = 1$、$T_\text{switch} = T_\text{sync} = 1$、8 张卡：共置一步 9；$\alpha^* = 3/4$，正好 6 张卡生成，两边都是 8，分离也是 9。$T_\text{train}$ 换成 2 时 $\alpha^* = 2/3$ 取不到整数张卡：5 张卡生成要 9.6，6 张卡时训练一侧要 12，最好是 5 张、一步 10.6，比共置的 10 慢。

**分离而不允许落后。** 两边轮流等：

$$
T = \frac{T_\text{gen}}{\alpha} + \frac{T_\text{logp} + T_\text{train}}{1 - \alpha} + T_\text{sync}
$$

它的最小值是 $(\sqrt{T_\text{gen}} + \sqrt{T_\text{logp} + T_\text{train}})^2 + T_\text{sync}$，比几段相加大。上面的玩具里最好是 5 张卡生成，$239/15 \approx 15.93$。

**玩具没算的。** 同步时一个 batch 的生成要等最长的那条回答；decode 受显存带宽限制、训练受算力限制，同样的卡对两边不一样合适（见「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页）；共置时推理引擎的权重、KV cache 和训练的状态要轮流占显存；时间也不和卡数成正比。哪种更快要在自己的模型、长度和集群上测。

**权重同步要搬多少。** $N$ 个参数、每个 $b$ 字节，全量是 $Nb$；BF16 时 $b = 2$。稀疏同步只搬变了的比例 $f$，每个元素多带 $i$ 字节的下标：

$$
N f (b + i) < N b \iff f < \frac{b}{b + i}
$$

$b = 2$、$i = 4$ 时临界比例是 $1/3$。70B、$f = 1\%$ 时要搬 4.2 GB，是全量 140 GB 的 3%。

<Callout type="warn">
加速比只在作者测的模型、长度、集群和版本上成立：HybridFlow 的 1.53 到 20.57 倍相对的是 DeepSpeed-Chat v0.14.0、OpenRLHF v0.2.5 和 NeMo-Aligner v0.2.0，OpenRLHF 摘要（v5、v6）的 1.22 到 1.68 倍相对的是 verl v0.4.0。现在各家的版本和默认设置都变了，表里的默认值也只是 2026 年 12 月的文档。
</Callout>

## 手撕

纯 Python：`colocated_step_time` 和 `disaggregated_step_time` 是一步时间的玩具模型，`best_split` 逐个试分给生成的卡数，`sync_bytes` 算一次权重同步每条链路要搬的字节，`breakeven` 是稀疏同步划算的临界比例，`transfer_seconds` 按链路的标称带宽算时间。测试用分数精确核对本页「推导」一节的数，检查最好的比例让两边相等、一样快时取生成的卡少的，以及临界比例两侧稀疏同步和全量谁大。

<AnnotatedCode src="rl-gym/rl_frameworks.py" region="main" />
```

数字的出处都写在句子里，读的版本：HybridFlow 2409.19256v2（EuroSys 2025；§5.3、§7 的 3D-HybridEngine，§8.2 的 1.53 到 20.57 倍和三个基线的版本，§8.3 共置在 16 到 64 张卡时最快），OpenRLHF 2405.11143（v1 到 v4 的摘要和正文讲架构，v5、v6 的摘要和 §4.1 是相对 verl v0.4.0 的 1.22 到 1.68 倍），AReaL 2505.24298v5（§4.1 分布式存储、§6 `SLURM`），StreamRL 2504.15930（摘要的资源耦合和两类气泡，§7.3 的 H20 和 H800），RollPacker 2509.21009，RobustRL 2512.22492，`DORA` 2604.26256v3，2604.26779v2（NeMo RL 里的投机解码），SparseRL-Sync 2605.07330v1。四个框架的面板、维度表和答案里的默认值按 2026-12-18 读的文档：verl v0.10.0（异步 trainer 的那一页、checkpoint engine 的基准表、sharded_p2p 的说明），OpenRLHF v0.12.0，slime v0.4.0（没有论文，只有 `README` 和文档），AReaL v2.1.2；文档里没找到的写「没找到」。「推导」一节的数是按本页的玩具模型算的，正文说了。2026 年 6 月以后的十篇（RolloutPipe 2606.26997、BiDiRL 2607.09207、`AReaL-DTE` 2608.00455、Belayer 2608.14635、Miles 2609.08368、2610.28027、AdaFloor 2611.06984、`TAILROLL` 2611.22206、CoRoll 2612.16393、Unison 2612.18092）只出现在「追问」的答案里，写作「2026 年的 …（N 位作者，只看了摘要）」；Unison 只写机制、不写数。加速比都写明相对谁、在什么规模上，up to 写「最多」。

- [ ] **Step 9: 五个已有页面、已有的 E2E 和 README**

`src/content/topics/distributed/zero-fsdp.mdx`，「推导」里 FSDP 那一段的末尾：

原文：

```markdown
`HYBRID_SHARD` 在节点内做 `FULL_SHARD`、节点之间复制。
```

改成：

```markdown
`HYBRID_SHARD` 在节点内做 `FULL_SHARD`、节点之间复制。RL 训练里训练端这样切的权重，每步还要按推理引擎的切法重新切分、交给它，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。
```

`src/content/topics/distributed/zero-fsdp.mdx`，related 末尾加 rl-frameworks：

原文：

```yaml
related: [ppo-dpo-grpo, mlp-backprop]
```

改成：

```yaml
related: [ppo-dpo-grpo, mlp-backprop, rl-frameworks]
```

`src/content/topics/inference/speculative-decoding.mdx`，spec-dec-why 的追问末尾：

原文：

```markdown
TTFT 基本不变：prefill 还是目标模型把提示算一遍，草稿模型也要 prefill 同一个提示，多花一点时间。
```

改成：

```markdown
TTFT 基本不变：prefill 还是目标模型把提示算一遍，草稿模型也要 prefill 同一个提示，多花一点时间。RL 训练的 rollout 写到长尾那段时 batch 里只剩几条回答，也有人用投机解码加速，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。
```

`src/content/topics/inference/speculative-decoding.mdx`，related（多行写法）末尾加 rl-frameworks：

原文：

```yaml
  - medusa-eagle-mtp
papers:
```

改成：

```yaml
  - medusa-eagle-mtp
  - rl-frameworks
papers:
```

`src/content/topics/inference/pd-disaggregation.mdx`，图示一题里「只用来看机制」那句的后面：

原文：

```markdown
分开换来稳定的间隔，代价是传输和两边卡数的配比。
```

改成：

```markdown
分开换来稳定的间隔，代价是传输和两边卡数的配比。RL 训练把生成和训练分到不同的卡上，也是这样的取舍，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。
```

`src/content/topics/inference/pd-disaggregation.mdx`，related（多行写法）末尾加 rl-frameworks：

原文：

```yaml
  - moe-inference
papers:
```

改成：

```yaml
  - moe-inference
  - rl-frameworks
papers:
```

`src/content/topics/rl-gym/async-rollout.mdx`，图注「示意」一段的末尾：

原文：

```markdown
真实的系统里先写完的短回答可以先进 batch（AReaL 组 batch 时先用旧的轨迹，§5.1）。
```

改成：

```markdown
真实的系统里先写完的短回答可以先进 batch（AReaL 组 batch 时先用旧的轨迹，§5.1）。生成和训练放在哪些卡上、权重怎样传，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。
```

`src/content/topics/rl-gym/async-rollout.mdx`，related 末尾加 rl-frameworks（T4 新建的页）：

原文：

```yaml
related: [train-inference-mismatch, rl-scaling, kl-estimators, continuous-batching, on-off-policy]
```

改成：

```yaml
related: [train-inference-mismatch, rl-scaling, kl-estimators, continuous-batching, on-off-policy, rl-frameworks]
```

`src/content/topics/rl-gym/rl-env-interface.mdx`，「并发」一条的末尾，related 不变：

原文：

```markdown
ProRL Agent（2603.18815）的摘要说，它把整个 rollout 做成一个接口服务，沙箱可以在没有 root 权限的集群上跑。
```

改成：

```markdown
ProRL Agent（2603.18815）的摘要说，它把整个 rollout 做成一个接口服务，沙箱可以在没有 root 权限的集群上跑。生成和训练放在哪些卡上、权重怎样同步，见「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页。
```

`tests/e2e/speculative-decoding.spec.ts`，related 多了 rl-frameworks：

原文：

```ts
  const others = ['inference/prefill-decode', 'inference/sampling-strategies', 'inference/constrained-decoding', 'inference/medusa-eagle-mtp'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
```

改成：

```ts
  const others = ['inference/prefill-decode', 'inference/sampling-strategies', 'inference/constrained-decoding', 'inference/medusa-eagle-mtp'];
  await expect(page.locator('#related a')).toHaveCount(others.length + 1); // 另一条是 rl-gym/rl-frameworks（plan 10c），它的 spec 检查双向
```

`tests/e2e/pd-disaggregation.spec.ts`，related 多了 rl-frameworks：

原文：

```ts
  const others = ['inference/prefill-decode', 'inference/continuous-batching', 'inference/kv-tiered-cache', 'inference/moe-inference'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
```

改成：

```ts
  const others = ['inference/prefill-decode', 'inference/continuous-batching', 'inference/kv-tiered-cache', 'inference/moe-inference'];
  await expect(page.locator('#related a')).toHaveCount(others.length + 1); // 另一条是 rl-gym/rl-frameworks（plan 10c），它的 spec 检查双向
```

`tests/e2e/async-rollout.spec.ts`，标题和跳转次数：

原文：

```ts
test('seven pages point here, five list it as related, and async-rollout is the ninth page of rl-gym', async ({ page }) => {
  test.slow(); // 14 次跳转
```

改成：

```ts
test('eight pages point here, six list it as related, and async-rollout is the ninth page of rl-gym', async ({ page }) => {
  test.slow(); // 16 次跳转
```

`tests/e2e/async-rollout.spec.ts`，related 和指回来的页都多了 rl-frameworks：

原文：

```ts
  expect(related.sort()).toEqual(['continuous-batching', 'kl-estimators', 'on-off-policy', 'rl-scaling', 'train-inference-mismatch']);
  const back = ['alignment-rl/train-inference-mismatch/', 'alignment-rl/rl-scaling/', 'alignment-rl/kl-estimators/', 'inference/continuous-batching/', 'rl-basics/on-off-policy/'];
```

改成：

```ts
  expect(related.sort()).toEqual(['continuous-batching', 'kl-estimators', 'on-off-policy', 'rl-frameworks', 'rl-scaling', 'train-inference-mismatch']);
  const back = ['alignment-rl/train-inference-mismatch/', 'alignment-rl/rl-scaling/', 'alignment-rl/kl-estimators/', 'inference/continuous-batching/', 'rl-basics/on-off-policy/', 'rl-gym/rl-frameworks/'];
```

`README.md`，「联动高亮」一条里各页用到的 key，接在 async-rollout 后面：

原文：

```markdown
async-rollout 的 `util`、`stale`、`partial`、`admit`（训练端的块和用时、利用率的读数，版本差不是 0 的段、图例的 1 到 3 和版本差的读数，接着写的段、图例的虚线框和换了权重的回答数，放行规则的读数，各对 `async_rollout.py` 里 `simulate` 算利用率、记版本差、partial rollout 换权重和放行条件的一行）；
```

改成：

```markdown
async-rollout 的 `util`、`stale`、`partial`、`admit`（训练端的块和用时、利用率的读数，版本差不是 0 的段、图例的 1 到 3 和版本差的读数，接着写的段、图例的虚线框和换了权重的回答数，放行规则的读数，各对 `async_rollout.py` 里 `simulate` 算利用率、记版本差、partial rollout 换权重和放行条件的一行）；rl-frameworks 的 `place`、`async`、`wsync`（`RlFwPanel` 的卡和「摆放」一行、「同步」「过时」两行、「权重」一行，维度表的「摆放」「同步还是异步」「权重同步」三列，各对 `rl_frameworks.py` 里共置一步的时间、分离时取两边较慢的一行和同步字节数的 return）；
```

`README.md`，「手撕代码」一节的解法清单，接在 `rl-gym/async_rollout.py` 后面：

原文：

```markdown
用数值梯度检查信任域两侧的 token）、
```

改成：

```markdown
用数值梯度检查信任域两侧的 token）、`rl-gym/rl_frameworks.py`（纯 Python；共置和分离一步时间的玩具模型，逐个试分给生成的卡数，一次权重同步每条链路的字节数，稀疏同步划算的临界比例，按标称带宽算的时间。测试用分数精确核对本页「推导」的数，检查最好的比例让两边相等、一样快时取生成的卡少的，以及临界比例两侧谁大）、
```

五个页面都不改 `reviewed`、`updated`。zero-fsdp、speculative-decoding、pd-disaggregation 是别的模块的页面（第 1 批的样例和第 5 批），按前沿文件 D 节「10c」一条各加一句、互为 `related`；zero-fsdp 是第一阶段的样例，`samples.spec.ts` 只查它原有的两条链接还在，不查个数。rl-env-interface 只加指针、不加 `related`（前沿文件建议的 `related` 里没有这一对）。`speculative-decoding.spec.ts`、`pd-disaggregation.spec.ts` 数了 `related` 的个数，改成「原来的几个加 1」并注明另一条是本页（本页的 spec 查双向）；`async-rollout.spec.ts` 的最后一条锁了整张 `related` 和指向它的页面，加上本页。

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/rl-frameworks.spec.ts tests/e2e/async-rollout.spec.ts tests/e2e/speculative-decoding.spec.ts tests/e2e/pd-disaggregation.spec.ts tests/e2e/zero-fsdp.spec.ts tests/e2e/rl-env-interface.spec.ts`
Expected：`98 page(s) built`；`89 passed`、`1 skipped`（`zero-fsdp.spec.ts` 本来就有一条只在手机上跑）。

E2E 也要抓得住典型的错误。每次只做一处修改，`npm run build` 后跑 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test tests/e2e/rl-frameworks.spec.ts`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/10c-logs/`，看完 `cp` 回来，再 `cmp`）：

- `background: linear-gradient(to bottom, var(--accent) 50%, var(--viz-muted) 50%); }` 改成 `background: var(--accent); }`（`src/styles/viz.css`，共用的卡画成只训练的颜色）：`2 failed`
- `    return total / shards  # @hl:wsync` 改成 `    return total / shards`（`solutions/rl-gym/rl_frameworks.py`，同步字节数的一行没挂 key）：`6 failed`
- `{ label: '摆放', hl: 'place' },` 改成 `{ label: '摆放' },`（`src/content/topics/rl-gym/rl-frameworks.mdx`，维度表的「摆放」一列没接 key）：`8 failed`
- `.rfp__c { display: inline-block; max-width: 100%; }` 改成 `.rfp__c { max-width: 100%; }`（`src/styles/viz.css`，参数名不再整组换行）：`2 failed`

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  119 passed (119)`、`Tests  1032 passed (1032)`（和 Task 5 一样）；pytest `899 passed`；`98 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`899 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4397 npx playwright test`
Expected：0 failed，`1379 passed`、`11 skipped`（本页的 spec 7 × 2 个，`samples.spec.ts` 按知识点数多 2 个）。跑完 `lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 137、对比 82、计算 73、开放 84、手撕 67，共 443 题。首页「RL Gym / 环境」的卡片是「10 个知识点 · 53 题」，「手撕代码」是「77 个知识点 · 72 题」（本页有解法、没有手撕题），「RL 基础」不变（「10 个知识点 · 53 题」）。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文\|越深\|越浅\|最深\|黑框\|区域\|qquad\|至少" src/content/topics/rl-gym solutions/rl-gym`
Expected：没有输出。五页加的句子也查：`git diff -U0 -- src/content | command grep '^+' | command grep -E "缩小|少.*倍|下一题|窗口内|带作者|不独立|浅色|计划作者|计划正文|越深|越浅|最深|黑框|区域|qquad|至少"` 没有输出。规划时第一版有三处：「变得很少吗」和同一行后面的「倍」、「少数几步」和同一行的「倍」（都是 grep 按整行匹配），以及「至少一个框架」，都改了说法。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-gym/rl-frameworks.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`rl-frameworks.mdx [] [] True` 和 `[]`。

每句话最多一个全角冒号。新页面查整个文件；改过的已有页面只查这次加的行（zero-fsdp、pd-disaggregation 改之前就有两个冒号的句子，不在这次的范围里）：

```bash
python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' < src/content/topics/rl-gym/rl-frameworks.mdx
git diff -U0 -- src/content | command grep '^+[^+]' | python3 -c 'import re,sys; s=sys.stdin.read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]'
```

Expected：两条都没有输出。

- [ ] **Step 12: 量表格、公式和代码块**

起预览：`npx astro preview --port 4397 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4397/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs rl-gym/rl-frameworks/ rl-gym/async-rollout/ distributed/zero-fsdp/ inference/speculative-decoding/ inference/pd-disaggregation/ rl-gym/rl-env-interface/; done`
Expected：两种配色一样。新页 `tables=[{"cw":760,"nat":710,"slack":50}] displays=5 cut=0 minDisplaySlack=456 pageOverflow=0`，390 下 `scrollingDisplays=0`；维度表的余量 50px，不低于 30px。改过的五页：async-rollout `displays=6 minDisplaySlack=448`；zero-fsdp `tables=[{"cw":760,"nat":643,"slack":117}]`、`displays=1 minDisplaySlack=217`；speculative-decoding `displays=4 minDisplaySlack=477`；pd-disaggregation `tables=[{"cw":760,"nat":589,"slack":171}]`、`displays=4 minDisplaySlack=488`；rl-env-interface `displays=3 minDisplaySlack=417`；都是 `cut=0 pageOverflow=0`。390 下 zero-fsdp `scrollingDisplays=1`（第 1 批的样例，改之前就是这样），另外四页 `scrollingDisplays=0`。

Run: `ORIGIN=http://127.0.0.1:4397/ node .superpowers/sdd/tools/pre-scroll.mjs rl-gym/rl-frameworks/ rl-gym/async-rollout/ distributed/zero-fsdp/ inference/speculative-decoding/ inference/pd-disaggregation/ rl-gym/rl-env-interface/`
Expected：1280 下新页和另外四页都是 `scrollingPre=[] scrollingAc=[]`；zero-fsdp `scrollingAc=[{"i":0,"over":114}]`（D62 的全站清单，没碰）。390 下新页 `scrollingAc=[{"i":0,"over":265}]`，另外五页的代码没有动（323、452、330、244、258）。

维度表第一版是 −92px（`smoke.spec.ts` 的「维度表横向溢出」在桌面上失败）：「摆放」「同步还是异步」两列去掉了「默认」二字（图注说这两列是默认值），「控制」一列写短，slime 的「`CUDA IPC`」写成「`IPC`」，verl 的 all_gather 不放进反引号（面板和答案里也是纯文字），量出来 50px。「分离、落后一个版本」那个公式第一版在 390 下滚动 18px，改成 `aligned` 两行；390 下展开全部答案时 5 个公式最紧的还剩约 46px。

量完按 PID 停掉预览，`lsof -nP -iTCP:4397 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：电脑上四个面板并排、没有箭头，手机上上下排。verl 的 8 张卡都是上半主色、下半灰色，另外三个是 4 张主色、4 张灰色；每个面板下面是「摆放」「同步」「过时」「权重」四行，参数名画成代码，不从中间折断，「，」「、」「）」不落到行首。维度表的「摆放」「同步还是异步」「权重同步」三列有底色，手机上在自己的框里横向滚动。悬停代码里 `colocated_step_time` 的 return，四个面板的卡、「摆放」一行和「摆放」一列一起亮；悬停「权重同步」一列的一格，四个面板的「权重」一行和 `sync_bytes` 的 return 一起亮；「控制」「训练后端」「推理引擎」三列不亮任何东西。首页「RL Gym / 环境」的卡片是「10 个知识点 · 53 题」，模块页按 order 列出十页；async-rollout、zero-fsdp、speculative-decoding、pd-disaggregation、rl-env-interface 各自的那一句指向本页。

- [ ] **Step 14: 提交**

```bash
git add solutions/rl-gym/rl_frameworks.py solutions/rl-gym/test_rl_frameworks.py src/content/topics/rl-gym/rl-frameworks.mdx tests/e2e/rl-frameworks.spec.ts src/content/topics/rl-gym/async-rollout.mdx src/content/topics/distributed/zero-fsdp.mdx src/content/topics/inference/speculative-decoding.mdx src/content/topics/inference/pd-disaggregation.mdx src/content/topics/rl-gym/rl-env-interface.mdx tests/e2e/async-rollout.spec.ts tests/e2e/speculative-decoding.spec.ts tests/e2e/pd-disaggregation.spec.ts README.md
git commit -m "feat: rl-frameworks topic, the tenth and last page of the rl-gym module, with the work in one RL step (rollout by an inference engine, rewards, log probabilities of actor and reference, a critic for PPO, training, new weights back to the engine), single, multiple and hybrid controllers (HybridFlow), colocated and disaggregated placement, a toy step-time model (colocated T_gen + T_logp + T_train + T_switch, disaggregated and one version behind max(T_gen/alpha, (T_logp + T_train)/(1 - alpha)) + T_sync, best where both sides are equal, 9 for both with times 6, 1, 1 and a switch and a sync of 1 on 8 GPUs, 239/15 without overlap), what a weight sync moves (140 GB for 70B in BF16, 2.8 s on one 400 Gbps link, sparse sync paying only below 1/3 changed with a 4-byte index), the long tail (asynchrony, RollPacker, DORA, speculative rollouts, truncation), how to read the frameworks' speed-ups (HybridFlow against DeepSpeed-Chat v0.14.0, OpenRLHF v0.2.5 and NeMo-Aligner v0.2.0, OpenRLHF against verl v0.4.0), a Compare of verl, OpenRLHF, slime and AReaL from their documentation read on 2026-12-18 with a table of control, placement, training backend, inference engine, synchrony and weight sync, and in plain Python the step-time model, the best split, the sync bytes, the breakeven fraction and the link time, tested exactly with fractions, tests and E2E; async-rollout, zero-fsdp, speculative-decoding and pd-disaggregation point here and list it as related both ways, and rl-env-interface points here"
```

---

## 依赖已有页面的原文

下面 33 条原文在 10c 开始以前就在仓库里（`5977577`），一共用了 35 次：
- 1 条是前几批的计划写的 README 共享位置：图组件清单（`MlpBackpropStepper` 那一条，Task 1、3、5 各用 1 次）。
- 2 条是 10b 写的 README 条目的末尾：联动 key 清单里 env-scaling 那一段的末尾、「现有的解法」里 `rl-gym/env_scaling.py` 那一条的末尾（Task 2 各用 1 次；Task 4、6 接在本计划前一个任务写的条目后面，那是本计划写的原文）。
- 21 条在第 1、2、3、5 批和 rl-basics 的 11 页上：rl-scaling 的两句和 `related`（Task 2、4），grpo-variants 的一条（Task 2），rl-reasoning-boundary 的一句和 `related`（Task 2），train-inference-mismatch、kl-estimators、continuous-batching、on-off-policy 各一句和 `related`、r1-style-rl 的一句（Task 4），zero-fsdp、speculative-decoding、pd-disaggregation 各一句和 `related`（Task 6）。这些页面上只锚 `related` 的一行和短句，不锚整段。
- 1 条在 10a 的 rl-env-interface 上（Task 6），3 条在 10b 的 env-scaling（Task 2 的一句和 `related`）、tool-use-rl（Task 4 的一句）上。
- 5 条在已有的 spec 上：`env-scaling.spec.ts`（Task 2）、`continuous-batching.spec.ts`、`on-off-policy.spec.ts`（Task 4）、`speculative-decoding.spec.ts`、`pd-disaggregation.spec.ts`（Task 6）。

**其中 6 条是 10b 写的**（10b 以前的 `a043a05` 上没有，`git show a043a05:<文件>` 里找不到或文件不存在）：env-scaling 的一句和 `related`、`env-scaling.spec.ts` 的断言、tool-use-rl 的一句、README 的两条。10b 的页面在批次审核和事实核对里还可能再改，**执行前要复核这 6 条**（下面的第 2、3、9、10、11、22 条）。

规划时在 `5977577` 上逐条确认过，每条都恰好出现一次（`git archive 5977577` 解出来的一份干净的树上跑下面的命令，33 行都打印 `1`）。同一条原文用了几次的（README 的图组件清单），每次都插在原文前面，插入以后原文还是恰好一次、位置不变，后面的任务照样对得上。

分支在 10c 开始前还可能有只改措辞的提交。开始前在本分支上跑一遍，每行都应该打印 `1`：

```bash
command grep -cF '  - `MlpBackpropStepper`（' README.md
command grep -cF '按通过率筛题和课程在本模块后面讲难度筛选与课程的那一页。' src/content/topics/rl-gym/env-scaling.mdx
python3 -c 'print(open("src/content/topics/rl-gym/env-scaling.mdx", encoding="utf-8").read().count("related: [verifiers, code-env-hacking, tool-use-rl]\n"))'
command grep -cF '历史通过率不低于 0.9 的题在之后的 epoch 里不再采样。' src/content/topics/alignment-rl/rl-scaling.mdx
python3 -c 'print(open("src/content/topics/alignment-rl/rl-scaling.mdx", encoding="utf-8").read().count("related: [loss-aggregation, rlvr, rl-reasoning-boundary, on-off-policy]\n"))'
python3 -c 'print(open("src/content/topics/alignment-rl/grpo-variants.mdx", encoding="utf-8").read().count("再按类别重新缩放、恢复零均值。\n"))'
command grep -cF 'RL 之后的模型反而被反超。' src/content/topics/reasoning/rl-reasoning-boundary.mdx
python3 -c 'print(open("src/content/topics/reasoning/rl-reasoning-boundary.mdx", encoding="utf-8").read().count("related: [r1-style-rl, entropy-collapse, rl-scaling, exploration-bandits]\n"))'
command grep -cxF "  expect(related.sort()).toEqual(['code-env-hacking', 'tool-use-rl', 'verifiers']);" tests/e2e/env-scaling.spec.ts
command grep -cF '各对 `env_scaling.py` 里的一行）；' README.md
command grep -cF '以及本页图里两个面板的题和数）、' README.md
command grep -cF '异步 RL 的系统设计不在本页展开。' src/content/topics/alignment-rl/train-inference-mismatch.mdx
command grep -cxF 'related: [grpo-variants, kl-estimators, moe-basics, continuous-batching, activation-fp8-fp4]' src/content/topics/alignment-rl/train-inference-mismatch.mdx
command grep -cF '生成端落后几步，训练用的数据就来自旧策略，是轻微的 off-policy，见「on-policy、off-policy 与 offline RL」那一页。' src/content/topics/alignment-rl/rl-scaling.mdx
command grep -cF '把 KL 锚在采样策略上，这时 KL 限制的是每一步走多远，不再是离 reference 多远（见本页「面试追问」一节）。' src/content/topics/alignment-rl/kl-estimators.mdx
command grep -cxF 'related: [ppo-dpo-grpo, ppo-clip-gae, train-inference-mismatch, importance-sampling, maxent-rl]' src/content/topics/alignment-rl/kl-estimators.mdx
command grep -cF '把长 CoT 的能力转给短 CoT 模型。' src/content/topics/reasoning/r1-style-rl.mdx
command grep -cF '同一个输入两边算出的概率不同。这对训练的影响和修正见「训推不一致与修正」那一页。' src/content/topics/inference/continuous-batching.mdx
python3 -c 'print(open("src/content/topics/inference/continuous-batching.mdx", encoding="utf-8").read().count("  - train-inference-mismatch\n  - pd-disaggregation\npapers:"))'
command grep -cF '见「RL scaling：ProRL 与 ScaleRL」那一页里 PipelineRL 的异步设置。' src/content/topics/rl-basics/on-off-policy.mdx
command grep -cxF 'related: [importance-sampling, td-q-learning, rl-scaling, dpo-variants]' src/content/topics/rl-basics/on-off-policy.mdx
command grep -cF '只为解释器的输出补算。' src/content/topics/rl-gym/tool-use-rl.mdx
command grep -cxF "  await expect(page.locator('#related a')).toHaveCount(others.length);" tests/e2e/continuous-batching.spec.ts
command grep -cxF "  await expect(page.locator('#related a')).toHaveCount(others.length);" tests/e2e/on-off-policy.spec.ts
command grep -cF '`HYBRID_SHARD` 在节点内做 `FULL_SHARD`、节点之间复制。' src/content/topics/distributed/zero-fsdp.mdx
command grep -cxF 'related: [ppo-dpo-grpo, mlp-backprop]' src/content/topics/distributed/zero-fsdp.mdx
command grep -cF 'TTFT 基本不变：prefill 还是目标模型把提示算一遍，草稿模型也要 prefill 同一个提示，多花一点时间。' src/content/topics/inference/speculative-decoding.mdx
python3 -c 'print(open("src/content/topics/inference/speculative-decoding.mdx", encoding="utf-8").read().count("  - medusa-eagle-mtp\npapers:"))'
command grep -cF '分开换来稳定的间隔，代价是传输和两边卡数的配比。' src/content/topics/inference/pd-disaggregation.mdx
python3 -c 'print(open("src/content/topics/inference/pd-disaggregation.mdx", encoding="utf-8").read().count("  - moe-inference\npapers:"))'
command grep -cF 'ProRL Agent（2603.18815）的摘要说，它把整个 rollout 做成一个接口服务，沙箱可以在没有 root 权限的集群上跑。' src/content/topics/rl-gym/rl-env-interface.mdx
python3 -c 'print(open("tests/e2e/speculative-decoding.spec.ts", encoding="utf-8").read().count("  const others = [\x27inference/prefill-decode\x27, \x27inference/sampling-strategies\x27, \x27inference/constrained-decoding\x27, \x27inference/medusa-eagle-mtp\x27];\n  await expect(page.locator(\x27#related a\x27)).toHaveCount(others.length);"))'
python3 -c 'print(open("tests/e2e/pd-disaggregation.spec.ts", encoding="utf-8").read().count("  const others = [\x27inference/prefill-decode\x27, \x27inference/continuous-batching\x27, \x27inference/kv-tiered-cache\x27, \x27inference/moe-inference\x27];\n  await expect(page.locator(\x27#related a\x27)).toHaveCount(others.length);"))'
```

有一条打印 `0`（或大于 `1`）时，按下面对应的一条处理：意思不变、位置不变，只把原文换成文件里现在的写法；改了什么记进「10c 决定」。

1. **README 图组件清单的 `  - \`MlpBackpropStepper\`（`**（Task 1、3、5）：三条新的组件说明都加在 `MlpBackpropStepper` 那一条前面（清单里最后一个图组件，10b 加的 `EnvScalePanel` 那一条后面），按 Task 1、3、5 的顺序。对不上时，加在清单最后一条图组件的前面。
2. **env-scaling 的「按通过率筛题和课程在本模块后面讲难度筛选与课程的那一页。」**（Task 2，10b 页面）：`envscale-checks` 答案「难度合适」一条的最后一句，整句换成指向 difficulty-curriculum 的标题。这一句被改写时，找这一条里用纯文字指向难度筛选与课程的那一句，换成同样的指向；一句只引一个带冒号的标题。
3. **env-scaling 的 `related: [verifiers, code-env-hacking, tool-use-rl]`**（Task 2，10b 页面）：在列表最后加 `difficulty-curriculum`（加完是 4 个）。改成了多行写法时，在最后一项后面加。
4. **rl-scaling 的「历史通过率不低于 0.9 的题在之后的 epoch 里不再采样。」**（Task 2，第 2 批）：「ScaleRL 的 recipe」一段里讲 No-Positive-Resampling 的那一句，新的一句接在后面。这一句被改写时，加在这一段讲按通过率去掉题的那一句后面。
5. **rl-scaling 的 `related: [loss-aggregation, rlvr, rl-reasoning-boundary, on-off-policy]`**（Task 2）：在列表最后加 `difficulty-curriculum`（加完是 5 个；Task 4 再加 `async-rollout`，那时的原文是 Task 2 改过的这一行）。
6. **grpo-variants 的「再按类别重新缩放、恢复零均值。」和它后面的换行**（Task 2，第 2 批）：`grpo-dynamic-sampling` 答案「别的做法」列表的最后一条的末尾，新的一条（同样缩进的 `- `）加在下一行。这一条被改写时，加在这个列表的最后一条后面。`related` 不改（已经 6 个）。
7. **rl-reasoning-boundary 的「RL 之后的模型反而被反超。」**（Task 2，第 3 批）：「直觉」里讲 pass@1 上涨、大 $k$ 被反超的那一段的最后一句，新的一句接在后面。这一句被改写时，加在这一段的最后。
8. **rl-reasoning-boundary 的 `related: [r1-style-rl, entropy-collapse, rl-scaling, exploration-bandits]`**（Task 2）：在列表最后加 `difficulty-curriculum`（加完是 5 个）。
9. **`env-scaling.spec.ts` 的 `expect(related.sort()).toEqual(['code-env-hacking', 'tool-use-rl', 'verifiers']);`**（Task 2，10b 的 spec）：排好序的列表里加 `'difficulty-curriculum'`（排在 `'code-env-hacking'` 后面）。这一行被改写时，把这条测试里 env-scaling 的 `related` 列表加上 difficulty-curriculum。
10. **README 联动 key 清单的「各对 `env_scaling.py` 里的一行）；」**（Task 2，10b 写的）：env-scaling 那一段的末尾，difficulty-curriculum 的一段接在后面（Task 4、6 再依次接在前一段后面）。对不上时，加在清单里最后一个 rl-gym 页面的那一段后面、mlp-backprop 那一段前面。
11. **README「现有的解法」的「以及本页图里两个面板的题和数）、」**（Task 2，10b 写的）：`rl-gym/env_scaling.py` 那一条的末尾，`rl-gym/difficulty_curriculum.py` 接在后面（Task 4、6 再依次接）。对不上时，加在最后一个 `rl-gym/` 解法的后面、`coding/mlp_backprop.py` 前面。
12. **train-inference-mismatch 的「异步 RL 的系统设计不在本页展开。」**（Task 4，第 2 批）：`mismatch-interview` 一题答案的最后一句，整句换成指向 async-rollout 的标题。这一句被改写时，找这道题里说异步 RL 不在本页讲的那一句。
13. **train-inference-mismatch 的 `related: [grpo-variants, kl-estimators, moe-basics, continuous-batching, activation-fp8-fp4]`**（Task 4）：在列表最后加 `async-rollout`（加完是 6 个）。
14. **rl-scaling 的「生成端落后几步，训练用的数据就来自旧策略，是轻微的 off-policy，见「on-policy、off-policy 与 offline RL」那一页。」**（Task 4，第 2 批）：「异步的设置」一段（PipelineRL）的最后一句，句号换成分号，接上指向 async-rollout 的半句。这一句被改写时，加在这一段的最后，单独成句；一句只引一个带冒号的标题。
15. **kl-estimators 的「把 KL 锚在采样策略上，这时 KL 限制的是每一步走多远，不再是离 reference 多远（见本页「面试追问」一节）。」**（Task 4，第 2 批）：「推导」里讲 off-policy 那一段的最后一句，新的一句接在后面。这一句被改写时，加在这一段的最后。
16. **kl-estimators 的 `related: [ppo-dpo-grpo, ppo-clip-gae, train-inference-mismatch, importance-sampling, maxent-rl]`**（Task 4）：在列表最后加 `async-rollout`（加完是 6 个）。
17. **r1-style-rl 的「把长 CoT 的能力转给短 CoT 模型。」**（Task 4，第 3 批）：Kimi k1.5 那一条的最后一句，新的一句接在后面。这一条被改写时，加在讲 Kimi k1.5 的那一条的最后。`related` 不变（已经 5 个，前沿文件说不再加）。
18. **continuous-batching 的「同一个输入两边算出的概率不同。这对训练的影响和修正见「训推不一致与修正」那一页。」**（Task 4，第 5 批）：「为什么 RL 要关心」一段的最后两句，新的一句接在后面。这一段被改写时，加在这一段的最后。
19. **continuous-batching 的 `  - train-inference-mismatch`、`  - pd-disaggregation`、`papers:` 三行**（Task 4）：`related` 是多行写法、紧接着就是 `papers:`，新的一行 `  - async-rollout` 加在 `papers:` 前面（加完是 4 个）。改成了单行写法时，在方括号里的最后加。
20. **on-off-policy 的「见「RL scaling：ProRL 与 ScaleRL」那一页里 PipelineRL 的异步设置。」**（Task 4，rl-basics）：「异步和训推不一致」那一条的第二句，新的一句接在后面、「训推不一致更隐蔽」前面。这一条被改写时，加在讲异步训练的那一句后面。
21. **on-off-policy 的 `related: [importance-sampling, td-q-learning, rl-scaling, dpo-variants]`**（Task 4，rl-basics）：在列表最后加 `async-rollout`（加完是 5 个）。
22. **tool-use-rl 的「只为解释器的输出补算。」**（Task 4，10b 页面）：ReTool 用异步沙箱池的那一句的最后，新的一句接在后面。这一句被改写时，加在讲 ReTool 沙箱池的那一句后面。`related` 不变（前沿文件建议的 `related` 里没有这一对）。
23. **`continuous-batching.spec.ts` 的 `  await expect(page.locator('#related a')).toHaveCount(others.length);`**（Task 4）：「prefill-decode, train-inference-mismatch and pd-disaggregation point here」那条测试里，个数改成 `others.length + 1`，上一行注明另一条是 async-rollout（它的 spec 查双向）。这一行被改写时，把这条测试里 continuous-batching 的 `related` 个数加 1。
24. **`on-off-policy.spec.ts` 的同一行**（Task 4，rl-basics 的 spec）：「td-q-learning, actor-critic, rl-scaling, dpo-variants and importance-sampling point here」那条测试里，同样改成 `others.length + 1` 并注明。
25. **zero-fsdp 的「`HYBRID_SHARD` 在节点内做 `FULL_SHARD`、节点之间复制。」**（Task 6，第 1 批的样例）：「推导」里讲 FSDP 的那一段的最后一句，新的一句接在后面。这一段被改写时，加在讲 FSDP 怎样切分的那一段的最后。
26. **zero-fsdp 的 `related: [ppo-dpo-grpo, mlp-backprop]`**（Task 6）：在列表最后加 `rl-frameworks`（加完是 3 个）。`samples.spec.ts` 只查原有的两条链接还在，不查个数。
27. **speculative-decoding 的「TTFT 基本不变：prefill 还是目标模型把提示算一遍，草稿模型也要 prefill 同一个提示，多花一点时间。」**（Task 6，第 5 批）：`spec-dec-why` 答案里追问的最后一句，新的一句接在后面（新的一句引的标题带一个冒号，句子里没有别的冒号）。这一段被改写时，加在这道题的答案的最后。
28. **speculative-decoding 的 `  - medusa-eagle-mtp`、`papers:` 两行**（Task 6）：新的一行 `  - rl-frameworks` 加在 `papers:` 前面（加完是 5 个）。改成了单行写法时，在方括号里的最后加。
29. **pd-disaggregation 的「分开换来稳定的间隔，代价是传输和两边卡数的配比。」**（Task 6，第 5 批）：`pd-disagg-compare` 答案的最后一句里「只用来看机制：」后面的半句，新的一句接在这一句后面。这一句被改写时，加在这道题的答案的最后。
30. **pd-disaggregation 的 `  - moe-inference`、`papers:` 两行**（Task 6）：新的一行 `  - rl-frameworks` 加在 `papers:` 前面（加完是 5 个）。
31. **rl-env-interface 的「ProRL Agent（2603.18815）的摘要说，它把整个 rollout 做成一个接口服务，沙箱可以在没有 root 权限的集群上跑。」**（Task 6，10a 页面）：「直觉」一节「并发」那一条的最后一句，新的一句接在后面。这一条被改写时，加在这一条的最后。rl-env-interface 和 rl-frameworks 不互为 `related`（前沿文件 D 节末尾建议的 `related` 里没有这一对）。
32. **`speculative-decoding.spec.ts` 的 `const others = [ … ];` 和下一行 `toHaveCount(others.length);`**（Task 6）：个数改成 `others.length + 1`，行尾注明另一条是 rl-frameworks（它的 spec 查双向）。这两行被改写时，把这条测试里 speculative-decoding 的 `related` 个数加 1。
33. **`pd-disaggregation.spec.ts` 的同样两行**（Task 6）：同上。

另外 9 处原文是本计划写的，照抄前面的任务就一定对得上：Task 4 改 rl-scaling 的 `related`（Task 2 改过的一行）、README 联动 key 和现有的解法各一处（Task 2 写的 difficulty-curriculum 条目的末尾）；Task 6 改 async-rollout 图注的一句和 `related`、`async-rollout.spec.ts` 最后一条测试的标题和 `related` 断言（都是 Task 4 写的）、README 两处（Task 4 写的 async-rollout 条目的末尾）。

## 已知的取舍

- **6 个任务。** 两张 Explorable 各排一个图任务。rl-frameworks 是 Compare 页，本来不用单独的图任务，但 `RlFwPanel` 要新写组件（面板的话照四个框架的文档逐句由单元测试钉住，配置名连同括号和标点按组排版的 `rfRuns` 也要测），放进页面任务会让一个任务同时有组件、单元测试、解法、页面和五个已有页面的改动，所以和 10b 的两个 Compare 页一样拆开。
- **rl-frameworks 的可选手撕写了，没有手撕题**（Design decision 11）。首页「手撕代码」因此是 77 个知识点、72 题；不同意的话删掉 `rl_frameworks.py` 和它的测试、本页的「手撕」一节和代码一侧的 `@hl`，面板和维度表照样联动。
- **async-rollout 的标题和前沿文件不同**（Design decision 2）。用户不同意的话换回前沿文件的标题：本计划里引用它的有 10 处（Task 4 加的七句指针、rl-frameworks 页面上的三处），一起改，Global Constraints 里带冒号的标题清单也跟着改；两个标题都只带一个冒号，引用它的句子不用再拆。
- **函数名、控件和前沿文件不同：**
  - A8：`oversample_factor(ps, G)` 写成 `oversample_factor(z)`（$z$ 是零优势组的比例，题库的加权平均在 `pool_stats` 里），另加 `groups_to_send(B, z)` 把期望取整到整组、`expected_group_var`、`band_keep_prob`（平衡过滤留下的概率）和 `beta_moment`；「闭式结果与蒙特卡洛一致」改成 $G \le 6$ 时逐个列出全部结果精确核对，蒙特卡洛只留一个固定种子、断言区间的 Dynamic Sampling；没有复用 `grpo_variants.keep_groups`（它按组内方差留组，这里要的是窗口两端都算的 $c/G$）。图里多了一张每档题数的柱状图，`BetaPassRate` 只在解法里，不在图里。
  - A9：`simulate(lengths, slots, train_time, eta, partial)` 写成 `simulate(lengths, eta, partial, max_ticks=10_000)`，槽数、batch、更新次数、一次更新的格数是模块常量（`S`、`B`、`K`、`TT`），和图里的一样；返回每段的版本而不是版本区间。`decoupled_ppo_loss` 没有复用 `train_inference_mismatch` 的权重函数（这里的权重 $\pi_\text{prox}/\mu$ 不截断）。前沿文件的四条测试都在（$\eta = 0$ 是同步、版本差不超过 $\eta$、长尾越重同步越慢由 24 种设置的表钉住、$\pi_\text{prox} = \mu$ 时等于 PPO）。
  - A10：`disaggregated_step_time(alpha)` 写成带全部时间和 `overlap` 的 `disaggregated_step_time(t_gen, t_logp, t_train, alpha, t_sync, overlap=True)`；`sync_bytes(N, dtype_bytes, changed_frac, index_bytes)` 写成 `sync_bytes(n_params, dtype, changed_frac=None, index_bytes=4, shards=1)`（dtype 用名字查字节数，多了分片数）；另加 `breakeven`、`transfer_seconds`。前沿文件 A10 的链接里有 continuous-batching，本页没有引它（async-rollout 引了，长尾在那一页讲）。
- **对比题：** `curriculum-compare`、`asyncrl-compare` 是 Explorable 页的文字对比题（Design decision 1），退路是改成概念题。
- **`related` 没加的：** async-rollout ↔ r1-style-rl、tool-use-rl（只加指针句），difficulty-curriculum ↔ grpo-variants（grpo-variants 已经 6 个，前沿文件说不改），rl-frameworks ↔ rl-env-interface（只加指针句），以及正文只引了一次的 rl-basics 页面（baseline-advantage、exploration-bandits、importance-sampling、trust-region、actor-critic）。
- **前沿文件建议、没有用的追问材料：** B1 的 `PACE`（2609.36830）和 `BRACE`、B12 的 TailSieve、B14 的 RollVerify（2610.09914）、B16 的 EfficientRollout（2606.18967）、B20 的 `PAIR`、`KGPS`、`TRACE`，以及 RollArt（2512.22560）、SkyRL-Agent（2511.16108）、`ROLL`（2506.06122，只在一道追问里作为基线的名字出现）、AReaL 2.0 的报告（2607.01120）没有进本计划的页面；每道题的追问只用一到两篇，限定词照摘要。
- **只看了摘要的说法照摘要写：** 2026 年 6 月以后的论文都写了作者数、只读了摘要（Design decision 14）；Unison 只写机制、不写数；Miles 的作者写「RadixArk 团队和 12 位作者」，照摘要页的作者列表。
- **面板里的卡数是示意。** 四个框架都能配成共置或分卡，面板只画默认是哪一种；分卡的三个画成 4 张训练、4 张生成，只有 AReaL 的 GSM8K 例子真是这样分，图注说了。面板和维度表的「摆放」「同步还是异步」两列是 2026-12-18 的默认值，以后可能会变。
- **390 上原来就在自己的框里滚动的公式**（grpo-variants 5 个、train-inference-mismatch 2 个、kl-estimators 2 个、zero-fsdp 1 个）和 1280 上原来就滚动的 AnnotatedCode（train-inference-mismatch、kl-estimators、zero-fsdp，D62 的例外）不在本计划修，本计划只改这几页的文字和 `related`。

## Self-review

- **brief 的覆盖：** 三页、16 题、order 8–10、id 前缀和解法文件名照前沿文件；两张图都精确算、标「示意」，rl-frameworks 的面板写明文档的版本；两个必做的手撕都写了，rl-frameworks 的可选手撕也写了、没有手撕题；E7 的不写清单和反引号清单在 Design decision 8，每个页面任务的完整检查里有核对的命令；前沿文件 D 节列的指向都在（train-inference-mismatch、rl-scaling、kl-estimators、r1-style-rl、grpo-variants、rl-reasoning-boundary、continuous-batching、zero-fsdp、speculative-decoding、pd-disaggregation 各一句，除 r1-style-rl、grpo-variants 以外都互为 `related`），10a、10b 页面上提到本计划话题的三处纯文字（env-scaling、tool-use-rl、rl-env-interface）换成了标题，env-scaling 补了 10b 留下的 `related`；三页正文都引了 rl-basics 和 10a 或 10b 的页面；被改的页面都是 `reviewed: false`，改动列在「10c 决定」；模块收尾的模块页和首页卡片在 Task 6 查。
- **记号和措辞：** difficulty-curriculum 的 $p$、$G$、$c$、$P_0$ 和 env-scaling 一致（Design decision 15）；零优势概率写明独立和同一个 $p$，过采样倍数写明是什么的期望，版本差写明数的是策略版本，decoupled PPO 写明行为策略、近端策略和裁剪的是什么（Design decision 6）；框架的每一格写明版本和出处；2026 年 6 月以后的论文只在追问里（Design decision 10）。
- **变异检查：** Task 1–6 各有一张清单（单元测试或 pytest 18、18、24、18、20、19 条，Task 2、4、6 另有 E2E 的 3、3、4 条），每条写了改哪一行、应该看到几个失败；brief 点名的都在：只算全对或只算全错、过采样除错了概率或取整不对、Beta 后验差一或成功失败对调；按步数算版本差、接着写的部分还用旧版本、对着行为策略裁剪、漏了 $\pi_\text{prox}/\mu$；同步字节数用错 dtype 或漏除分片数；图里每一行、每个面板、每个槽的对调和滑块标签的改动。每条都在演练树上跑过，失败的个数和清单一致。
- **没有占位：** 每一步的代码、命令和预期输出都写全了；三个页面的 MDX、三个解法和测试、三个组件和单元测试、三个 spec 都是演练树上提交过的文件原样贴进来的。
- **名字一致：** Task 1、3、5 的 Interfaces 里的类名、`data-v`、联动 key 和 Task 2、4、6 的 spec、页面、`@hl` 一致（演练时每个任务的 E2E 都过了）。
- **重放：** 计划的文字在 `5977577` 的一份新副本上（先放计划文件的提交）从 Task 1 重放到 Task 6，和演练树逐个任务比较：六个任务改的文件和演练树一样（Task 1 到 Task 6 依次 5、10、5、14、5、13 个），提交说明逐字相同，除计划文件以外每个任务的树和演练树的对应提交逐字节相同（`git diff` 是 0 个文件；重放树 `/private/tmp/p10c-replay`，计划的提交 `6a0a4c8`，Task 1 到 Task 6 是 `4d6eeb0`、`267278e`、`1cc9374`、`fb17681`、`24173f9`、`1de0f57`）。Task 6 后在重放树上跑了完整检查：typecheck 退出码 0、Vitest 119 个文件 1032 个测试、两种 Python 的 pytest 都是 899、98 页、E2E `1379 passed`、`11 skipped`，题库 443 道（概念 137、对比 82、计算 73、开放 84、手撕 67），首页三张卡片「10 个知识点 · 53 题」「77 个知识点 · 72 题」「10 个知识点 · 53 题」，措辞的 `grep` 没有输出，4397 用完是空的。重放用的计划文字和这一份只差这一句。
