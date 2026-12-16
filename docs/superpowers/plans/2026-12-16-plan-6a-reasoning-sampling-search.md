# Plan 6a：采样、投票与搜索（不改权重的推理算力）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 3 批（reasoning 模块，D24、D25）的第一份计划。6a 写「不改权重、在推理时多花算力」的四个知识点，共 21 题；它们是 reasoning 模块的第一批页面，所以首页的 Reasoning 卡片从这份计划开始可以点开。另外按前沿文件 D 节之后「6a」一条补上 prm-orm 的指向和反向链接。

缩写新登记 `CoT`、`GPQA`、`MCTS`、`UCT`、`PUCT`（`AIME` 已经登记）。做完以后 reasoning 模块有 4 个知识点、21 道题。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「6a 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-16-plan-6a-reasoning-sampling-search.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `chain-of-thought`（Chain-of-Thought：为什么一步一步想有用） | 1 | Compare（`CotPanel`，两个面板）：同一个 4 层的模型回答「23×17=」，直接回答时答案之前的串行路径是 4 层，CoT 先写 230、161 再写答案，串行路径是 12 层；写回输入的箭头和串行路径上色；维度表 2 行 × 3 列 | 无 | 5 |
| `self-consistency`（Self-consistency 与投票聚合） | 2 | Explorable（`VoteExplorer`，示意）：滑块控制正确答案的概率 $p$、最常见错误答案的概率 $q$、采样数 $N$；精确的多数投票准确率随 $N$ 的曲线，叠加 pass@1 和 pass@N | 必做，纯 Python：等价答案归并（复用 `rlvr.is_equiv`）、多数投票、加权投票、`F2R` 的停止规则、按 $(p, q, N)$ 精确算投票准确率 | 5 |
| `test-time-scaling`（Test-time compute scaling：顺序、并行与搜索） | 3 | Compare（`TtsPanel`，三个面板）：同样 12 步的三种花法，顺序一条 12 步、并行 3 条各 4 步、搜索 4 层每层 3 选 1；出答案的时刻和验证器的用量；维度表 3 行 × 5 列 | 可选（做了），纯 Python：有完美验证器时按难度分配采样预算的贪心 | 6 |
| `bon-beam-mcts`（Best-of-N、PRM 引导的 beam search 与 MCTS） | 4 | Compare（`SearchTree`，三个面板）：同一棵三层、每步两个候选的玩具解答树上，Best-of-N 给叶子打分、beam search 宽度 2 逐层剪枝、MCTS 的第 6 次迭代（UCT、展开、估值、回传）；维度表 3 行 × 4 列 | 必做，纯 Python：Best-of-N、PRM 引导的 beam search（复用 `prm_orm.prm_aggregate`）、UCT、MCTS 的选择、估值和回传 | 5 |

**Architecture:**
- **Task 1、3、5、7 是四张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `CotPanel`、`TtsPanel`、`SearchTree` 是 Compare 面板里的静态 React 组件（构建时渲染，不加 `client:` 指令），按 `kind` 画一个面板。`VoteExplorer` 是 Explorable（`client:visible`），画图的是命名导出的纯组件 `VoteCurves({ p, q, n })`，单元测试直接渲染它，不经过滑块。
- **Task 2、4、6、8 各写一个知识点：** 解法和 pytest（`solutions/reasoning/`，Task 2 没有手撕）、内容（MDX）、E2E。代码里带 `@hl` 的行和图联动。
- **新模块不用改代码。** `src/content/modules.yaml` 里已经有 `id: reasoning`（`name: Reasoning`、`order: 13`）；第一个知识点进来以后，首页卡片可以点开、生成 `/reasoning/` 模块页、题库多一个模块筛选。所以 Task 2 的页面数多 2 个（知识点页和模块页）。Task 4 在 `pytest.ini` 里加 `pythonpath`，让 `solutions/reasoning` 的解法能导入 `solutions/alignment-rl` 的 `rlvr`、`prm_orm`。
- **已有页面只改 prm-orm：** Task 8 改一句指向、加 `related`。reward-models 的可选指针不加（Design decision 10）；reward-hacking 只从 bon-beam-mcts 的正文指过去，`related` 不加（前沿文件 E5）。
- **缩写和 `related` 在用到的那个任务里登记、补齐。** 构建检查 `related` 必须双向，所以每个任务把两边一起改。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9。三个解法都是纯 Python（`math`），不用 NumPy、PyTorch。`self_consistency.py` 从 `rlvr` 导入 `is_equiv(pred, gold)`，`bon_beam_mcts.py` 从 `prm_orm` 导入 `prm_aggregate(scores, how="min")`（都是 5a 的函数，见前置条件）。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable）、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch3-frontier.md`。相关的条目：
  - A 节：A1 chain-of-thought、A2 self-consistency、A3 test-time-scaling、A4 bon-beam-mcts，以及它们引用的 B、C 条目（B10、B11、B12、B15、B16 等）。
  - D 节：表格的第 1–4 行和表格之后的说明（plan 切分、6a 的反向链接、建议的 `related`、题目 id 前缀、解法文件名、缩写、可复用的图元、写作口径、核对阶段要确认的条目）。
  - E 节（建议全部采用，D25）：E3（自我修正放进 test-time-scaling）、E5（bon-beam-mcts 和 prm-orm、reward-hacking 的分界）、E10（Explorable 用示意数据）、E11（窗口内的论文只放进面试追问）、E13（id 和日期对不上的条目）。
- 第 1 批约定和 5a–5d 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5b 审核后确认的事实」、「5c 审核后确认的事实」里的公式宽度规则、「5d 决定」）。
- 上一份计划：`docs/superpowers/plans/2026-12-16-plan-5d-mismatch-scaling-hacking.md`，格式和检查顺序与本计划一样。
- 内容范例：`src/content/topics/alignment-rl/prm-orm.mdx`（Compare、维度表、「手撕」一节）、`src/content/topics/alignment-rl/rlvr.mdx`（纯 Python 手撕）、`src/content/topics/alignment-rl/reward-hacking.mdx`（Explorable、Callout、AnnotatedCode）、`src/components/viz/Explorable.tsx`（`params` 和 render 函数）、`src/components/compare/Compare.astro`（`columns`、`rows`、`mobile`、`legend`）。

**前置条件和分支：** 5d（`plan-5d-mismatch-scaling-hacking` 分支上的 6 个任务和事实核对修正）已经合进 `main`；本计划提交在 `plan-6a-reasoning-sampling-search` 分支上（控制方在 5d 合并后从 `main` 建），执行也在这个分支上。开始前确认：

```bash
git switch plan-6a-reasoning-sampling-search
test -f docs/superpowers/plans/2026-12-16-plan-6a-reasoning-sampling-search.md && grep -q "^title: Reward hacking 与 RM 过优化$" src/content/topics/alignment-rl/reward-hacking.mdx && grep -q "^title: PRM vs ORM$" src/content/topics/alignment-rl/prm-orm.mdx && grep -q "^related: \[reward-models, rlvr\]$" src/content/topics/alignment-rl/prm-orm.mdx && grep -q "^def is_equiv(pred, gold):" solutions/alignment-rl/rlvr.py && grep -q '^def prm_aggregate(scores, how="min"):' solutions/alignment-rl/prm_orm.py && grep -q "^- id: reasoning$" src/content/modules.yaml && ! test -e src/content/topics/reasoning && ! test -e solutions/reasoning && echo "ready for plan 6a"
```

Expected：打印 `ready for plan 6a`。没有打印就停下，找控制方确认分支。然后按下面「依赖 5d 的原文」一节逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **任务顺序和 order。** `CotPanel`（Task 1）→ chain-of-thought（2）→ `VoteExplorer`（3）→ self-consistency（4）→ `TtsPanel`（5）→ test-time-scaling（6）→ `SearchTree`（7）→ bon-beam-mcts（8）。order 按前沿文件 D 节：1、2、3、4。后面的页面引用前面的页面，`related` 随页面出现两边一起补。
2. **新模块。**
   - `modules.yaml` 已经有 reasoning 一条（描述「CoT、test-time compute scaling、R1 式 RL、搜索与长度控制。」），不改。首页卡片、模块页、题库的模块筛选和 coding 模块的汇总都由内容自动生成。
   - E2E 里的站点级数字（模块数、题数、卡片上的文字）由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改；chain-of-thought 的 spec 多一个测试，从首页点进 `/reasoning/`，看到标题「Reasoning」和本页的卡片。
   - `pytest.ini` 加 `pythonpath = solutions/alignment-rl`（Task 4）。原因：pytest 只把每个测试文件所在的目录放进 `sys.path`。跑整个 `solutions` 时 alignment-rl 的目录恰好也在里面，单独跑 `solutions/reasoning` 就会 `ModuleNotFoundError: No module named 'rlvr'`（演练时用 `-o pythonpath=` 复现过）。
3. **每个知识点一张图，对比题只比图里画的东西。** 四页各一道对比题：`cot-compare`、`sc-compare`、`tts-compare`、`search-compare`，题干都以「对照本页「图示」一节，…」开头。self-consistency 的图是 Explorable，前沿文件 D 节说「只有 Compare 页写对比题」，但 5d 已经在两张 Explorable（rl-scaling、reward-hacking）上各写了一道对比题，D 表的题数（5 题）也是按有对比题算的；这里照 5d 的做法，`sc-compare` 只比图里的两组参数（$p > q$ 和 $p < q$）和三条曲线。
4. **chain-of-thought 的图（Task 1，`CotPanel`，示意）。**
   - $L = 4$ 层，题目是两个输入 token「23×」「17=」。直接回答两列，最后一列的 4 层是答案之前的串行路径，它的最上一层写出 391。CoT 四列（23×、17=、230、161），后三列的 12 层都在串行路径上，依次写出 230、161、391；两个折线箭头把写出的 token 写回下一列的输入。
   - 读数：「答案之前的串行深度：4 层」和「12 层（4 × 3）」；「生成的 token：1 个（391）」和「3 个（230、161、391）」。
   - 维度表 2 行（直接回答、CoT）× 3 列：串行深度（关键列，`depth`）$L$ 层 / $L\times(T+1)$ 层、生成的 FLOPs（`tokens`）约 $2N$ / 约 $2N\,(T+1)$、适合的题。前沿文件 D 表写的是 $L\times T$；这里把答案也算一个生成的 token，所以是 $T+1$，和读数、计算题一致。
   - 手机上两个面板上下排（`mobile="stack"`）。
5. **self-consistency 的图（Task 3，`VoteExplorer`，示意，E10）。**
   - 模型：每次采样独立地以概率 $p$ 给正确答案、以概率 $q$ 给同一个错误答案，其余 $1-p-q$ 的概率每次给一个只出现一次的答案；平票时随机挑（$k$ 个并列时选中正确答案的概率是 $1/k$）。投票准确率按多项分布精确求和，`src/lib/vote-accuracy.ts` 和 `self_consistency.py` 用同一个公式。
   - 三个滑块：`p（正确）` 5% 到 60%（初始 30%）、`q（错误）` 0 到 40%（初始 20%）、`N` 1 到 40（初始 10）。横轴 $N$ 1 到 40，纵轴准确率 0 到 1。主色实线是多数投票（`vote`），点线是 pass@N（`cover`），虚线是 pass@1。
   - 读数：当前 $N$ 的投票准确率、pass@1、pass@N，以及 $N\to\infty$ 时投票的极限（1、0 或 1/2，加一句为什么）。
   - `F2R` 不进图（E11：窗口内的论文只放进面试追问），只在计算题 `sc-f2r-calc` 里用本页的模型算。
6. **test-time-scaling 的图（Task 5，`TtsPanel`，示意）。**
   - 三个面板都花 12 步（$B = 12$），纵向是时间、一行一步。顺序：一列 12 步，第 7 步起标「回头修改」。并行：3 列各 4 步，最后一个主色的「投票或挑一条」框。搜索：4 层、每层 3 个候选，候选里写验证器的分（`SEARCH_SCORES`），每层只留分最高的一个（主色），其余是虚线框。
   - 最下面的虚线是出答案的时刻（`path`）：第 12、4、4 步。读数：关键路径 12 / 4 / 4 步，验证器打分 0 / 3 / 12 次（并行写「Best-of-N；投票时 0 次」）。
   - 每个面板按自己的行数定高度（`ttH(kind)`），手机上三个面板上下排，最宽 180px，不留大块空白。
   - 维度表 3 行（顺序、并行、搜索）× 5 列：算力花在哪、要不要验证器（`verify`）、关键路径（关键列，`path`）、典型方法、典型失败（前沿文件 D 表的五列）。
7. **bon-beam-mcts 的图（Task 7，`SearchTree`，示意）。**
   - 一棵三层、每步两个候选的树：根 → a、b → a1、a2、b1、b2 → 8 个叶子。步级分 `STEP` 是假设的，前缀分是到这一步为止取 min（和 `prm_aggregate(…, "min")` 一致）。答对的是 b1x、b2x 两条。
   - Best-of-N：采 4 条完整解答（a1x、a2y、b1x、b2y），叶子下面是它们的分 .3、.2、.7、.1，选中 .7 那条，答对。
   - beam search：宽度 2，保留的节点是主色（`keep`），剪掉的是虚线框，被剪掉的节点的子节点不展开（变淡）；最后选中 .7，答对。读数里写宽度 1（贪心）：.9 → .8 → .4，答错。
   - MCTS：用 `mctsAfter(5)` 的状态画第 6 次迭代。节点里是「访问次数 / 平均价值」，边上是 UCT 分（`uct`）：左 1.47、右 1.60，选右；右边的第二步没访问过（∞），展开它，估值 .3，沿路回传（`backup`），右子节点的 N 从 2 变成 3、Q 从 .7 变成 .57。根写「N=5」。
   - 维度表 3 行 × 4 列：打分对象（`score`）、需要的模型、剪枝时机（关键列，`keep`）、被钻空子的位置（前沿文件 D 表的四列）。
8. **解法（`# @step` 分步，⚠️ / 💡 单独一行、说明它下面的那行代码，一行只写一个 `@hl`）。**
   - `self_consistency.py`：`group_answers`（`is_equiv` 归并、`None` 不投票）、`majority_vote`（`max` 遇到并列返回第一个，所以先出现的赢；💡）、`weighted_vote`、`f2r(sample, max_samples=64)`（返回答案和用掉的条数；到上限时退回多数投票，⚠️）、`pass_at_n`（`@hl:cover`）、`vote_accuracy`（`@hl:vote`，💡 讲 $1/k$ 和「先出现的赢」准确率一样）。6 步，1 个 ⚠️、2 个 💡，2 行 `@hl`。测试锁定归并、平票、加权投票能推翻多数、`F2R` 在第一次重复时停和到上限时的退路、`F2R` 和投票的蒙特卡洛模拟与精确公式一致（固定种子，5000 次）、小 $N$ 和极限。
   - `test_time_scaling.py`：`coverage`、`allocate_budget`（贪心，💡 讲凹函数为什么让贪心最优，⚠️ 讲真实场景里 $p$ 要估计）。2 步，没有 `@hl`（本页的联动只在图和表之间）。测试用穷举核对贪心、锁定计算题的 $(2, 8)$ 和 1.5595 对 1.4095、$p = 0$ 的题分不到采样。
   - `bon_beam_mcts.py`：`best_of_n`（`@hl:score`）、`beam_search`（排序一行 `@hl:keep`，💡 讲宽度 1 和穷举）、`uct_score`（`@hl:uct`）、`mcts`（💡 讲估值的三种来源；回传的两行各一个 `@hl:backup`）。4 步，3 个 💡，5 行 `@hl`。`path_scores` 在 region 外面。测试用本页图里的树：Best-of-N 选中 b1x；宽度 1 是贪心、答错，宽度 2 答对，宽度足够时等于穷举；取 min 的 beam search 不会被最后一步的高分骗到；UCT 先选没访问过的、$c$ 越大越偏探索；第 6 次迭代和图一致；迭代很多次以后访问集中到最好的解答。
   - 三个文件只有 `@region:main` 里面的部分显示在页面上；每页的 `@hl` 名字不重复。
9. **联动 key**（见下表）。HTML 元素（读数的行）的 `[data-hl-on]` 样式在各自的 CSS 一节里（`color-mix(in srgb, var(--link-hl) 22%, transparent)` 的底色），SVG 元素用全站的通用规则。不要把带 `data-hl` 的元素套在另一个带 `data-hl` 的元素里。
10. **缩写。**
    - Task 2 登记 `CoT`（topic chain-of-thought；大小写混写，构建不强制，前沿文件建议登记）。Task 4 登记 `GPQA`（没有 topic）。Task 8 登记 `MCTS`、`UCT`、`PUCT`（topic 都是 bon-beam-mcts）。`AIME`、`MATH`、`GSM8K`、`MMLU`、`PRM`、`ORM`、`RM`、`RL`、`KL`、`DPO`、`SFT`、`LLM`、`GPT` 已经登记；`FLOPs` 不是全大写。
    - 正文里不要写的（没登记，前沿文件 D 节）：`TTS`（写 test-time scaling）、`LRM`、`OPD`（写 on-policy 蒸馏）、`SC`（写 self-consistency）、`BoN`（写 Best-of-N）。
    - 要提的方法名、模型名、数据集名放进反引号：`F2R`、`MARS`、`DIA`、`ARR`、`REBASE`、`CF-Beam`、`STRIPS`、`ReST-MCTS*`、`PaLM`、`PaLM 2-S*`、`GPT-4`、`GPT-OSS-120B`、`text-davinci-002`、`Qwen2.5-7B`、`Llama-3-8B`、`Qwen2.5-Math-7B`、`Qwen2.5-Math-7B-Instruct`、`Phi3-mini`、`Mistral-7B`、`Llemma-7B`、`Llemma-34B`、`Qwen3`、`DeepSeek-Coder-V2-Instruct`、`SWE-bench Lite`。论文和系统名（Tree of Thoughts、rStar-Math、DeepConf、Kinetics、Large Language Monkeys、Universal Self-Consistency、DeepSeek-R1）不是全大写，直接写（prm-orm 的先例）。
    - `AIME25`、`MATH500` 这种大写字母后面紧跟数字的会被当成缩写：写「AIME 2025」「MATH 的 500 道题」。
    - stats 的 label 按纯文字显示，不渲染反引号：label 里不放模型名和没登记的缩写，写「540B 参数的模型」。
    - 论文标题（`papers` 的 `title`）不检查。
11. **`related`（每个任务两边一起改，前沿文件 D 节的建议里属于 6a 的部分）。**
    - Task 2：chain-of-thought `[]`（第一页，构建允许空列表）。
    - Task 4：self-consistency `[chain-of-thought]`；chain-of-thought 变成 `[self-consistency]`。
    - Task 6：test-time-scaling `[chain-of-thought, self-consistency]`；chain-of-thought、self-consistency 各加 test-time-scaling。
    - Task 8：bon-beam-mcts `[test-time-scaling, self-consistency, prm-orm]`；test-time-scaling、self-consistency、prm-orm 各加 bon-beam-mcts。
    - 做完以后：chain-of-thought `[self-consistency, test-time-scaling]`、self-consistency `[chain-of-thought, test-time-scaling, bon-beam-mcts]`、test-time-scaling `[chain-of-thought, self-consistency, bon-beam-mcts]`、bon-beam-mcts `[test-time-scaling, self-consistency, prm-orm]`、prm-orm `[reward-models, rlvr, bon-beam-mcts]`。最多的是 3 个，离上限 8 很远。
    - 6b、6c 的页面（cot-faithfulness、latent-reasoning、parallel-thinking、thinking-budget）还不存在，不加；由那两份计划补（「6a 决定」列了清单）。
12. **指向（「见「〈页面标题〉」那一页」）。**
    - chain-of-thought 指向「参数量与 FLOPs（6ND）」（每个 token 约 $2N$ FLOPs）。
    - self-consistency 指向「RLVR：可验证奖励的 RL」（`is_equiv`）。
    - test-time-scaling 指向「Self-consistency 与投票聚合」「Chain-of-Thought：为什么一步一步想有用」「PRM vs ORM」，Task 8 再加「Best-of-N、PRM 引导的 beam search 与 MCTS」。
    - bon-beam-mcts 指向「PRM vs ORM」「Reward hacking 与 RM 过优化」（Best-of-N 的 KL 和过度优化，前沿文件 E5，`related` 不加）「Self-consistency 与投票聚合」「Test-time compute scaling：顺序、并行与搜索」。
    - prm-orm 的 `prm-in-rl` 里「这部分不在本页展开」改成指向 bon-beam-mcts（前沿文件「6a」一条）。
    - reward-models 的可选指针（Generative Verifiers 的 Best-of-N 数字旁加一句）不加：那一页已经指向 prm-orm，prm-orm 现在指向 bon-beam-mcts，再加一句只是重复；不改 `related`。
    - 6b、6c 的内容只写纯文字，不加链接：chain-of-thought 的 `cot-why` 里「写出来的推理是不是模型真正的计算过程，是另一个问题（忠实性），本页不展开。」。
13. **范围。**
    - chain-of-thought 讲 few-shot 和 zero-shot CoT、串行深度的解释（表达能力的理论结论只当解释，不说明训练出的模型真的这样算）、训练数据局部性的解释、什么时候没用。忠实性和 latent CoT 留给 6b（cot-faithfulness、latent-reasoning）。
    - self-consistency 讲多数投票、答案归并、加权投票、什么时候投票有害、`F2R` 和提前停止。原生并行思考留给 6c（parallel-thinking）。
    - test-time-scaling 讲三种花法、compute-optimal、coverage、自我修正的局限（E3）、怎么记账。思考预算和长度控制留给 6c（thinking-budget、overthinking），R1 式 RL 留给 6b。
    - bon-beam-mcts 讲 Best-of-N（含加权）、PRM 引导的 beam search、MCTS（UCT、PUCT、四个阶段）、R1 的「不成功的尝试」、MCTS 造数据、验证器是上限。Best-of-N 的 KL 和过度优化曲线只指向 reward-hacking（E5）；用树搜索做 RL rollout 留给 rl-gym。
14. **数字的来源和口径**（详见下面「核对过的数字」）。
    - 计划作者让一个子代理读了 arXiv 原文：摘要来自 arXiv API（逐字），正文的数字来自 PDF 转出的文本，记下了小节和表号。读了原文相关小节的：2201.11903 §3.1–3.2 和附录 A.1、2205.11916 §3.1 和表 2、2409.12183 §1、§3、§4、2203.11171 §3.2 和表 1–3、2408.03314 §4–6、2407.21787 的贡献列表、2502.06703 §5 和表 3、2502.12118 的主要定理、2310.01798 §1、§3 和表 2–3、2506.05333 §1、2305.10601 表 2、2501.12948 v1 §4.2（v2 是附录 G.2）、2305.20050 图 3 和 §2、2508.15260 §1 和表 2。
    - 只读了摘要的：2402.12875、2310.07923、2304.03843、2311.17311、2408.00724、2402.08115、2501.04519、2405.00451、2406.03816、2510.20272、2401.01879（reward-hacking 页已经用过），以及 2026 年 6 月以后的 2606.12935、2608.04001、2608.11403、2608.18931、2609.32035、2609.38672、2610.23213、2610.28294、2612.08857、2612.23018（措辞以前沿文件和摘要为准）。
    - 只在一篇论文、一个设置里看到的结论，正文写明设置，限定词照搬原文：例如 2408.03314「在 `PaLM 2-S*` 上、MATH」「只在小模型有一定成功率的题上」、2502.06703「$N = 512$、MATH 的 500 道题上；AIME 2024 上不行」、2608.11403「小的指令模型、GPQA Diamond」「作者自己说明新的结论只建立在一个模型上」、2510.20272「23 道数学题、一个模型」、2508.15260「`GPT-OSS-120B`、AIME 2025、512 条」。
    - 窗口内（2026 年 6 月以后）的论文只放进面试追问（E11），正文的主线按窗口前的基线写。
    - keyPoint 写单篇论文的结论时带上 arXiv 号。
    - 所有计算出来的数字都由测试锁定，并用第二种方法（手算、蒙特卡洛、穷举）核对过。
15. **已有页面的 `updated`：** 只有新页面写 `updated: 2026-12-16`。prm-orm 只改一句指向和 `related`，`updated` 不动（5d 的做法：改已有页面的指向不算内容更新）。
16. **E2E 端口：** 一律用 4399（README 和 `playwright.config.ts` 的默认值），绝不碰 4321。新的 spec 不写只在一个项目里跑的 `test.skip`：布局在 desktop 和 mobile 上不同时，在同一个测试里按 `info.project.name` 分支，所以 skipped 一直是 11。

**联动 key（同一页里一个 key 只表示一种东西）：**

| 页面 | key | 图里 | 读数 | 表格 | 代码里 |
|---|---|---|---|---|---|
| chain-of-thought | `depth` | 两个面板串行路径上的方块、CoT 的写回箭头 | 「答案之前的串行深度」一行 | 「串行深度」一列 | —（没有手撕） |
| chain-of-thought | `tokens` | 生成的 token | 「生成的 token」一行 | 「生成的 FLOPs」一列 | — |
| self-consistency | `vote` | 投票曲线和它上面的点 | 「N = … 次采样多数投票」一行 | —（没有表） | `vote_accuracy` 里 `acc += …` 一行 |
| self-consistency | `cover` | pass@N 曲线和它上面的点 | 「… 条里至少一条对」一行 | — | `pass_at_n` 的 return 一行 |
| test-time-scaling | `path` | 三个面板出答案的虚线 | 「关键路径」一行 | 「关键路径」一列 | — |
| test-time-scaling | `verify` | 搜索时候选里的分、并行的「投票或挑一条」 | 「验证器打分」一行 | 「要不要验证器」一列 | — |
| bon-beam-mcts | `score` | Best-of-N 叶子下面的分 | Best-of-N 的读数 | 「打分对象」一列 | `best_of_n` 的 return 一行 |
| bon-beam-mcts | `keep` | beam search 保留的节点 | beam search 的第一行读数 | 「剪枝时机」一列 | `beam_search` 里排序的一行 |
| bon-beam-mcts | `uct` | MCTS 边上的 4 个 UCT 分 | MCTS 的第一行读数 | — | `uct_score` 的 return 一行 |
| bon-beam-mcts | `backup` | 回传的箭头 | MCTS 的第二行读数 | — | `mcts` 里回传的两行 |

**核对过的数字：**

图的读数（单元测试和 E2E 锁定）：
- chain-of-thought（Task 1）：直接回答 4 层、1 个 token（391）；CoT 12 层（4 × 3）、3 个 token（230、161、391）。路径上的方块 4 和 12 个，写回箭头 0 和 2 个。
- self-consistency（Task 3）：$p = 0.3$、$q = 0.2$ 时 $N = 1$ 到 5 的投票准确率是 0.3、0.3、0.351、0.42、0.4863，$N = 10$ 是 0.6576（显示 0.658），$N = 40$ 是 0.8155；pass@10 是 0.972，极限 1。$p = 0.3$、$q = 0.4$ 时 $N = 6$ 最高（0.3716），$N = 10$ 是 0.3525，$N = 40$ 是 0.2242，极限 0。$q = 0$ 时 $N = 40$ 显示 1.000。$p = q$ 时极限 1/2。
- test-time-scaling（Task 5）：关键路径 12 / 4 / 4 步，验证器打分 0 / 3 / 12 次；搜索每层留下的分 .8、.9、.85、.9。
- bon-beam-mcts（Task 7）：Best-of-N 四条的分 .3、.2、.7、.1，选中 .7（b1x，答对）；beam search 宽度 2 保留 6 个节点、剪掉 4 个，选中 .7；宽度 1 是 .9 → .8 → .4（b2y，答错）。5 次迭代后 $N$：根 5、a 3、b 2、a1 1、a2 1、b1 1，价值之和 a 2.2、b 1.4、a1 .8、a2 .5、b1 .7；第 6 次迭代 UCT 左 1.4658、右 1.5971，b1 1.5326、b2 ∞，估值 .3，回传后 b 的 $N = 3$、$Q = 0.5667$。

解法和计算题（pytest 锁定）：
- chain-of-thought（Task 2 的 `cot-depth-calc`，Task 1 的单元测试锁定）：$L = 32$、$T = 200$ 时串行深度 $32 \times 201 = 6432$ 层；8B 模型每个 token $1.6\times10^{10}$ FLOPs，201 个 token 约 $3.2\times10^{12}$（测试里是 $3.216\times10^{12}$）。
- self-consistency（Task 4 的 `sc-f2r-calc`）：$p = 0.3$、$q = 0.2$ 时 `F2R` 答对的概率 0.648、平均采 4.96 条（`test_f2r_matches_the_exact_formula` 用 5000 次模拟核对）；10 条多数投票 0.6576（`test_vote_accuracy_matches_monte_carlo_with_first_seen_ties` 用模拟核对「先出现的赢」和随机挑一样准）。
- test-time-scaling（Task 6 的 `tts-coverage-calc`）：$p = (0.9, 0.1)$、10 次采样，均匀分配 1.4095，最优分法 $(2, 8)$ 是 1.5595（穷举核对）。
- bon-beam-mcts（Task 8 的 `search-uct-calc`）：$\ln 5 \approx 1.609$，左 $0.733 + 0.732 = 1.466$、右 $0.700 + 0.897 = 1.597$；$c = 0$ 时选左；回传后右边 $Q = 1.7/3 \approx 0.567$。

论文里的数字（全文 = 读了原文相关小节；摘要 = 只读了 arXiv 摘要）：
- 2201.11903（全文）：数学题用 8 个示例（AQuA 4 个）；`PaLM` 540B 在 GSM8K 上 standard prompting 17.9%、CoT 56.9%，超过此前最好的微调 `GPT-3` 加验证器（55%）；约 100B 参数才有收益，更小的模型写出流畅但不合逻辑的推理，准确率低于直接回答；正文评测 5 个模型家族（摘要说 3 个）。
- 2205.11916（全文）：两次提示（推理抽取、答案抽取，「Therefore, the answer (arabic numerals) is」），贪心解码；`text-davinci-002` 上 MultiArith 17.7% → 78.7%、GSM8K 10.4% → 40.7%。
- 2402.12875、2310.07923、2304.03843（摘要）：常数深度、常数比特精度不写 CoT 只能表达 $\mathsf{AC}^0$（此前在多项式嵌入维度下的上界是 $\mathsf{TC}^0$），$T$ 步 CoT、嵌入维度 $O(\log n)$ 能解大小为 $T$ 的布尔电路能解的问题；对数步、线性步（projected pre-norm，正则语言）、多项式步（generalized pre-norm，$\mathsf{P}$）；训练数据由相互影响很强、有重叠的局部变量簇组成时一步步推理更准（reasoning gap）。
- 2409.12183（全文）：100 多篇论文（110 篇、1218 组比较），自己在 20 个数据集、14 个模型上评测；收益主要在数学、符号、逻辑推理；MMLU 上除非有等号，直接回答和 CoT 几乎一样，收益最多 95% 来自带等号的题。
- 2203.11171（全文）：`PaLM` 540B 在 GSM8K 上贪心 CoT 56.5%、40 条多数投票 74.4%（10 次运行的平均）；摘要里的 +17.9% 等数字是 `code-davinci-002` 的，本页不用。
- 2311.17311（摘要）：自由格式的输出交给 LLM 挑最一致的回答；数学上和普通投票相当，代码上不运行代码也和按执行结果投票相当。
- 2508.15260（全文 §1、表 2）：`GPT-OSS-120B`、AIME 2025，离线 512 条 99.9%，同样 512 条的普通投票 97.0%，pass@1 91.8%；在线模式生成的 token 最多少 84.7%（另一组设置）。
- 2408.03314（全文 §4–6）：`PaLM 2-S*`、MATH（12k 训练、500 测试）；按难度选花法比 Best-of-N 基线的效率高 4 倍以上（图里的措辞是「接近、最多 4 倍」）；FLOPs 相等时在小模型有一定成功率的题上胜过大 14 倍的模型，难题、推理负载高时预训练更划算；beam search 在小预算、难题上好于 Best-of-N，大预算、简单题上更差，原因可能是利用了 PRM（会出现只有 1–2 步的过短解答）；简单题适合纯顺序修改，难题适合顺序和并行的某个比例；加权 Best-of-N 把同一答案的分加起来，打分取 PRM 在最后一步的预测；lookahead search 往前多看 $k$ 步，beam search 是 $k = 0$ 的特例；难度按 2048 条采样估的 pass@1 分 5 档。
- 2407.21787（全文的贡献列表）：采样数跨 4 个数量级 coverage 一直上升，常常近似对数线性；`DeepSeek-Coder-V2-Instruct` 在 `SWE-bench Lite` 上 1 条 15.9%、250 条 56%（单次采样的最好结果是 43%）；投票和 reward model 在几百条之后饱和（贡献列表写的是「约 100 条」）。
- 2408.00724（摘要和引言）：`Llemma-7B` 加 `REBASE` 在 MATH 上胜过 `Llemma-34B`。
- 2502.06703（全文 §5、表 3）：最优的花法取决于 policy、PRM 和难度；1B 在 MATH 的 500 道题上 $N = 512$ 时 72.2% 对 405B 的 71.4%，AIME 2024 上 10.0% 对 23.3%；3B 也超过 405B。
- 2502.12118（全文的主要定理）：存在性结论，预算固定时用验证信号的方法胜过不用的，前提是基础模型的分布异质（anti-concentration），差距按 $\sqrt H$ 增长。
- 2310.01798（全文）：没有外部反馈时自我修正常常无效甚至变差；`GPT-4` 在 GSM8K 上 95.5% → 91.5% → 89.0%；此前的提升来自用标准答案决定什么时候停。
- 2402.08115（摘要）：`GPT-4` 在 24 点、图着色、`STRIPS` 规划上，自我批评性能大幅下降，可靠的外部验证器明显提升。
- 2506.05333（全文 §1）：只数参数的 FLOPs 高估小模型；attention 和显存访问是主要代价；`Qwen3` 0.6B 到 32B，分界大约 14B。
- 2305.10601（全文表 2）：24 点游戏的 100 道难题，`GPT-4` CoT 4.0%、CoT 加 self-consistency（100 条）9.0%、Tree of Thoughts（宽度 5）74%。
- 2305.20050（全文图 3、§2）：MATH 的 500 道题，每题 1860 条，PRM 78.2%、ORM 72.4%、多数投票 69.6%。
- 2501.04519（摘要）：MCTS 加过程偏好模型、代码增强的 CoT、4 轮自我进化、74.7 万道题；`Qwen2.5-Math-7B` 58.8% → 90.0%，`Phi3-mini` 41.4% → 86.4%，AIME 平均 53.3%（8/15）。
- 2405.00451（摘要）：MCTS 收集步级偏好、迭代 DPO；`Mistral-7B` GSM8K 81.8%（+5.9）、MATH 34.7%（+5.8）。
- 2406.03816（摘要）：已知最终答案时用树搜索推断每一步的过程奖励，自训练 policy 和 PRM。
- 2501.12948（全文 v1 §4.2）：「不成功的尝试」里 MCTS 的两个困难（搜索空间、value model 难训）和结论「推理时配预训练的 value model 能提升，靠自我搜索迭代提升模型仍是很大的挑战」；前言说这不表示这些方法做不出好的推理模型。
- 2510.20272（摘要）：23 道数学题、`Qwen2.5-Math-7B-Instruct` 和配套的 PRM；PRM 引导的树搜索成本更高、没有显著胜过 Best-of-N；MCTS 和 beam search 是树搜索里最好的；PRM 对状态价值的估计随深度变差，分布外泛化差。
- 2026 年 6 月以后（摘要）：2612.08857（15 个 benchmark、8 个模型 4B 到 120B，平均 2.64 条、拿回 79.5%、成本 4%，3 条的投票 48%，$m = 5$ 时和 64 票打平、11% 的采样）、2606.12935（3 个推理模型、3 个竞赛数学 benchmark，少用 25%–47% 的 token）、2608.11403（GPQA Diamond，`Qwen2.5-7B` 56.6%、`Llama-3-8B` 65.7% 的题上投票降低准确率，602 个 token，新结论只建立在一个模型上）、2609.32035（74,944 个样本，10 组比较，$p = 0.00098$，280 种组合里没有一种加权投票胜过多数投票，98.5% 一致）、2610.23213（错误在重复采样、推理深度、自我评估之间相关；`DIA` 14 组里 12 组胜过完整 CoT，MuSiQue +7.00%，约 17% 的样本触发，最多少 47.2% 的 token）、2612.23018（Boltzmann 加权投票族，$\tau$）、2608.04001（三类扩展的形式化、评测协议）、2608.18931（5 个开放式 benchmark，$\rho \approx 0.12$，树搜索的多样性塌缩，Fusion 拿回约 40%）、2610.28294（5 个数学 benchmark 中 3 个和多数投票打平，串行步数最多减到 $1/2.4$）、2609.38672（$\Omega(C^\star(x)^2)$，`CF-Beam` 接近线性，Best-of-N 一类的覆盖系数随长度指数增长）。每条的措辞见页面；只写摘要和前沿文件里有的结论。

**维度表和公式的余量（1280 宽，演练时用 Chromium 量；表格是「放满需要的宽度」和框宽 760px 之差，公式是 KaTeX 的 `.katex-html > .katex-base` 和它所在的框之差）：**

| 页面 | 维度表的余量 | 1280 宽被截断的公式 | 公式的最小余量 | 390 宽、展开全部答案后的横向溢出 | 390 宽在自己框里滚动的公式 |
|---|---|---|---|---|---|
| chain-of-thought | 332px | 0 | 502px | 0 | 0 |
| self-consistency | 没有维度表 | 0 | 439px | 0 | 0 |
| test-time-scaling | 156px | 0 | 452px | 0 | 0 |
| bon-beam-mcts | 140px | 0 | 467px | 0 | 0 |
| prm-orm（只改正文一句和 `related`） | 127px（不变） | 0 | 322px | 0 | 2（5a 就有的两个，不是本计划写的） |
| `/reasoning/` 模块页 | 没有 | 0 | — | 0 | 0 |

- 四个新页面都没有用 `\qquad` 连起来的公式；答案里的公式都很短，约束和定义放在下一句。
- 已有的页面里 glu-ffn 和 hyper-connections-attnres 只有 29px（本计划不改它们）。
- 390 宽下的横向溢出由 smoke 测试逐页检查，四个新 spec 的布局测试调用 `expectFiguresFit`。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/self-consistency.spec.ts`。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。
  - 不加 `--host`，不绑定 `0.0.0.0`：所有本地服务只监听本机。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py` → `npm run build` → E2E 全量。每一步的预期输出写在任务里。每个任务结束时都跑 E2E 全量，只加单元测试的任务也一样：它的数字应该不变。本地 E2E 全量大约 1 分钟，CI 大约慢一倍。
- **依赖：** 不新增任何 npm 或 Python 依赖。万一要改 npm 依赖，用 `npx -y npm@11.21.3 install …`（CI 的 Node 24 自带 npm 11.21.3）。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/reasoning/test_self_consistency.py`（Task 4 加了 `pythonpath` 以后才能单独跑 reasoning 的测试）。
  - 做「确认测试抓得住典型的错误」那几步时，如果结果和预期对不上，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +` 再跑：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 `git checkout` / `git restore`**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> /tmp/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/vote-accuracy`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法按模块名 import：`from rlvr import is_equiv`、`from prm_orm import prm_aggregate`（`pytest.ini` 的 `pythonpath` 保证找得到），测试按文件名 import 同目录的解法（`from self_consistency import …`）。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 头部：`reviewed: false`、`updated: 2026-12-16`；不用 YAML 锚点和 `<<:` 合并键。
  - `related` 只能指向已经存在的知识点，而且必须双向：A 列了 B，B 也要列 A。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序（chain-of-thought 没有 `## 手撕`）。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`cot-`、`sc-`、`tts-`、`search-`（`prm-` 已被 prm-orm 占用）。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 每个知识点至少一张图（spec §1）。「对比」题只写本页图示里真的画出来的对比：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`2612.08857` 是 2026）；没有 arXiv 编号的不进 `papers`。
  - 2026 年 6 月以后的论文，事实只能来自 `.superpowers/sdd/phase2-batch3-frontier.md` 或 arXiv 原文（本计划只用了摘要），而且只放进面试追问（E11）。只在一个设置里测过的结论，写明设置（「在 X 上」），限定词照搬原文。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。
    - 代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 label 和题目都要算。glossary 自己的 `desc` 构建不查，按正文的规则写。
    - 本计划新登记的是 `CoT`、`GPQA`、`MCTS`、`UCT`、`PUCT`。
    - 正文里不要写 Design decision 10 列出的那些词。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」，不写「缩小 x 倍」「少 x 倍」；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`vote_accuracy`、`prm_aggregate`）。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「Chain-of-Thought：为什么一步一步想有用」「Self-consistency 与投票聚合」「Test-time compute scaling：顺序、并行与搜索」「Best-of-N、PRM 引导的 beam search 与 MCTS」「PRM vs ORM」「RLVR：可验证奖励的 RL」「Reward hacking 与 RM 过优化」「参数量与 FLOPs（6ND）」。
  - 指向 6b、6c 才有的页面（忠实性、latent CoT、并行思考、思考预算）只写纯文字，不加链接。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出，在 1280 宽下检查维度表。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行，拆开写，约束和定义放在下一句；答案里的公式要短。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里公式以外不要写 `{`、`}`。
  - 任何题目和答案都不能包含 `repeat_interleave`。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`，主色方块上的字用 `--on-accent`（`Block` 的 label 由通用规则处理；Task 5 的 `.tts__node--kept .tts__score` 是写在主色方块上的分，也用 `--on-accent`，和通用规则同一个组合）。不要把字写在 `--warn` 的填充上。本计划没有新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`cot__`（Task 1）、`vtx__`（Task 3）、`tts__`（Task 5）、`bbm__`（Task 7）。
  - `Block` 的 `tone="accent"` 时，通用规则 `.viz-svg .viz-block.viz-tone-accent .viz-block__label` 会盖过自定义的字色。
  - HTML 元素（读数的行）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点（任务里给出的组件已经这样写了，单元测试的字符串按它写）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6、8 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落）。
  - 代码块末尾的换行只是排版，不算在原文里。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行。
  - 本计划的原文都很短，而且都不是 5c、5d 写的文字（见「依赖 5d 的原文」）；对不上时按那一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`reasoning/self-consistency/`）。
- **分支与提交：** 在 `plan-6a-reasoning-sampling-search` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/cot-depth.ts`、`src/components/viz/CotPanel.tsx`、`tests/unit/cot-depth.test.tsx`（新） | chain-of-thought 的 Compare 面板 | 1 |
| `src/styles/viz.css`（末尾追加） | `cot__`、`vtx__`、`tts__`、`bbm__` 各一节 | 1、3、5、7 |
| `src/content/topics/reasoning/chain-of-thought.mdx`（新；Task 4、6 改 `related`） | 知识点内容，reasoning 模块的第一页 | 2 |
| `src/lib/vote-accuracy.ts`、`src/components/viz/VoteExplorer.tsx`、`tests/unit/vote-accuracy.test.tsx`（新） | self-consistency 的可调图 | 3 |
| `solutions/reasoning/self_consistency.py` + `test_self_consistency.py`（新） | 归并、投票、`F2R`、精确的投票准确率 | 4 |
| `src/content/topics/reasoning/self-consistency.mdx`（新；Task 6、8 改 `related`） | 知识点内容 | 4 |
| `pytest.ini`（改） | `pythonpath = solutions/alignment-rl` | 4 |
| `src/lib/tts-panels.ts`、`src/components/viz/TtsPanel.tsx`、`tests/unit/tts-panels.test.tsx`（新） | test-time-scaling 的 Compare 面板 | 5 |
| `solutions/reasoning/test_time_scaling.py` + `test_test_time_scaling.py`（新） | 按难度分配采样预算 | 6 |
| `src/content/topics/reasoning/test-time-scaling.mdx`（新；Task 8 改 `related` 和一句指向） | 知识点内容 | 6 |
| `src/lib/search-tree.ts`、`src/components/viz/SearchTree.tsx`、`tests/unit/search-tree.test.tsx`（新） | bon-beam-mcts 的 Compare 面板和 MCTS 的模拟 | 7 |
| `solutions/reasoning/bon_beam_mcts.py` + `test_bon_beam_mcts.py`（新） | Best-of-N、beam search、UCT、MCTS | 8 |
| `src/content/topics/reasoning/bon-beam-mcts.mdx`（新） | 知识点内容 | 8 |
| `src/content/topics/alignment-rl/prm-orm.mdx`（改） | 指向和 `related` | 8 |
| `src/data/glossary.ts`（改） | `CoT`（2）、`GPQA`（4）、`MCTS`、`UCT`、`PUCT`（8），都加在 `AIME` 那一条后面 | 2、4、8 |
| `tests/e2e/chain-of-thought.spec.ts`、`self-consistency.spec.ts`、`test-time-scaling.spec.ts`、`bon-beam-mcts.spec.ts`（新；Task 8 改 test-time-scaling 的一行） | 每个新知识点的 E2E | 2、4、6、8 |
| `README.md`（改） | 图组件、联动 key、现有的解法、`pythonpath` | 1–8 |

## 预期的数字

**基线（假设）：** 本计划在 5d 终态的副本上逐个任务演练过（`/private/tmp/p5d-scratch` 是 5d 的计划作者在 5c 的 `10ed7b5` 上演练出的 5d 终态，事实核对的修正之前；在它上面又叠了 `main` 的 `fbcd263` 那一轮修正）。那里的数字是 Vitest 62 个文件 427 个测试、pytest 230、37 页、E2E `459 passed`、`11 skipped`、题库 148 道（概念 51、对比 26、计算 27、开放 22、手撕 22）。5d 的三份事实核对修正（`.superpowers/sdd/p5d-*-amendments.md`）都不改测试的个数。

> 5d 合并时如果测试的个数和上面不同，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时（Task 8 后的全量 E2E 是 `509 passed`、`11 skipped`，约 1 分钟）：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（5d 终态） | 62 / 427 | 230 | 37 | 459 / 11 | 148 | — |
| Task 1 | 63 / 432 | 230 | 37 | 459 / 11 | 148 | `cot-depth.test.tsx` 5 个 |
| Task 2 | 63 / 432 | 230 | 39 | 473 / 11 | 153 | 页面：知识点页 + `/reasoning/` 模块页；`chain-of-thought.spec.ts` 6 个 × 2 个项目 + samples 2 个 |
| Task 3 | 64 / 440 | 230 | 39 | 473 / 11 | 153 | `vote-accuracy.test.tsx` 8 个 |
| Task 4 | 64 / 440 | 238 | 40 | 485 / 11 | 158 | `test_self_consistency.py` 8 个；`self-consistency.spec.ts` 5 个 × 2 + 2 |
| Task 5 | 65 / 447 | 238 | 40 | 485 / 11 | 158 | `tts-panels.test.tsx` 7 个 |
| Task 6 | 65 / 447 | 242 | 41 | 497 / 11 | 164 | `test_test_time_scaling.py` 4 个；`test-time-scaling.spec.ts` 5 个 × 2 + 2 |
| Task 7 | 66 / 455 | 242 | 41 | 497 / 11 | 164 | `search-tree.test.tsx` 8 个 |
| Task 8 | 66 / 455 | 250 | 42 | 509 / 11 | 169 | `test_bon_beam_mcts.py` 8 个；`bon-beam-mcts.spec.ts` 5 个 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`（Design decision 16）。

**站点级的数字：**
- 题库：Task 2 后 153 道（概念 52、对比 27、计算 28、开放 24、手撕 22），Task 4 后 158 道（53、28、29、25、23），Task 6 后 164 道（54、29、30、27、24），Task 8 后 169 道（概念 55、对比 30、计算 31、开放 28、手撕 25）。6a 加了 21 道：chain-of-thought 5（概念 1、开放 2、计算 1、对比 1）、self-consistency 5、test-time-scaling 6（开放 2）、bon-beam-mcts 5，后三页各一道手撕题。
- 首页卡片：Reasoning 从不能点开到 Task 2 后「1 个知识点 · 5 题」、Task 4 后「2 · 10」、Task 6 后「3 · 16」、Task 8 后「4 个知识点 · 21 题」；手撕代码从「24 个知识点 · 27 题」到 Task 4 后「25 · 28」、Task 6 后「26 · 29」、Task 8 后「27 个知识点 · 30 题」（chain-of-thought 没有手撕，不算）；其他模块不变。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6、8 的完整检查用 `grep` 核对一次题数，Task 2 和 Task 8 的「人工看一遍」看一次首页。

---

### Task 1: chain-of-thought 的图（`CotPanel`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/cot-depth.ts`、`src/components/viz/CotPanel.tsx`、`tests/unit/cot-depth.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Board`（`src/components/viz/primitives/Board.tsx`，`width`、`height`、`label`）、`Block`（`primitives/Block.tsx`，`x`、`y`、`w`、`h`、`tone`、`hl`、`label`、`dashed`、`className`）、`arrowHead(x1, y1, x2, y2, size?)`（`src/lib/viz-layout.ts`）。本任务不改它们。
- Produces：
  - `src/lib/cot-depth.ts`：类型 `CotKind = 'direct' | 'cot'`；`LAYERS = 4`、`PROMPT`、`THOUGHTS`、`ANSWER`；`cotColumns(kind)` 返回 `{ input, output, onPath }[]`；`generatedTokens(kind)`（1 或 3）、`serialDepth(layers, generated)`、`decodeFlops(params, tokens)`；几何 `COT`、`COT_W`、`COT_H`、`COT_IN_Y`、`colX(i)`、`cellY(j)`、`writeBackPath(i)`。
  - 组件：默认导出 `CotPanel({ kind })`（外层 `div.cot[data-kind]`；路径上的方块是 `Block`，类 `cot__cell cot__cell--path`、`hl="depth"`；生成的 token 是 `text.cot__out[data-hl="tokens"]`；写回箭头是 `g.cot__back[data-hl="depth"]`；读数 `p.cot__row[data-hl]` 里的 `b[data-v="depth"]`、`b[data-v="tokens"]`）。
  - Task 2 的页面和 E2E 用到这些类名、`data-v` 和 `data-hl`。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/cot-depth.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import CotPanel from '../../src/components/viz/CotPanel';
import { cellY, colX, COT, COT_BOTTOM, COT_H, COT_IN_Y, COT_W, cotColumns, decodeFlops, generatedTokens, LAYERS, serialDepth, writeBackPath } from '../../src/lib/cot-depth';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('cot-depth data', () => {
  it('direct answering reads the prompt and answers at the last position; CoT writes two thoughts back first', () => {
    expect(cotColumns('direct')).toEqual([
      { input: '23×', output: null, onPath: false },
      { input: '17=', output: '391', onPath: true },
    ]);
    expect(cotColumns('cot').map((c) => [c.input, c.output])).toEqual([
      ['23×', null],
      ['17=', '230'],
      ['230', '161'],
      ['161', '391'],
    ]);
    // 写回：每一列生成的 token 就是下一列的输入
    const cols = cotColumns('cot');
    for (let i = 1; i < cols.length - 1; i++) expect(cols[i + 1].input).toBe(cols[i].output);
  });
  it('the serial depth before the answer is L times the number of generated tokens', () => {
    expect(generatedTokens('direct')).toBe(1);
    expect(generatedTokens('cot')).toBe(3);
    expect(serialDepth(LAYERS, generatedTokens('direct'))).toBe(4);
    expect(serialDepth(LAYERS, generatedTokens('cot'))).toBe(12);
    expect(cotColumns('cot').filter((c) => c.onPath).length * LAYERS).toBe(12);
    // cot-depth-calc：32 层的模型，先写 200 个 token 再写 1 个答案 token
    expect(serialDepth(32, 201)).toBe(6432);
    expect(decodeFlops(8e9, 1)).toBe(1.6e10);
    expect(decodeFlops(8e9, 201)).toBeCloseTo(3.216e12, 0);
  });
  it('cells, labels and write-back arrows fit in the board', () => {
    expect(colX(3) + COT.COL_W).toBe(COT_W);
    expect(cellY(LAYERS - 1)).toBe(COT.TOP);
    expect(cellY(0) + COT.CELL_H).toBe(COT_BOTTOM);
    expect(COT_IN_Y).toBeGreaterThan(COT_BOTTOM);
    expect(COT_IN_Y).toBeLessThan(COT_H);
    const p = writeBackPath(1);
    expect(p.from.x).toBeGreaterThan(colX(1) + COT.COL_W);
    expect(p.from.x).toBeLessThan(colX(2));
    expect(p.end.x).toBeGreaterThan(p.from.x);
  });
});

describe('CotPanel', () => {
  it('direct: the last prompt column is the whole serial path and its top layer writes the answer', () => {
    const out = renderToStaticMarkup(<CotPanel kind="direct" />);
    expect(out).toContain('<div class="cot" data-cot="direct">');
    expect(count(out, /class="viz-block viz-tone-muted cot__cell"/g)).toBe(4);
    expect(count(out, /class="viz-block viz-tone-accent cot__cell cot__cell--path" data-hl="depth"/g)).toBe(4);
    expect(count(out, /class="cot__out" data-hl="tokens"/g)).toBe(1);
    expect(out).toContain('>391</text>');
    expect(out).not.toContain('cot__back');
    expect(out).toContain('<p class="cot__row" data-hl="depth">答案之前的串行深度：<b data-v="depth">4</b> 层</p>');
    expect(out).toContain('<p class="cot__row" data-hl="tokens">生成的 token：<b data-v="tokens">1</b> 个（391）</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('CoT: three columns on the path, two write-back arrows and three generated tokens', () => {
    const out = renderToStaticMarkup(<CotPanel kind="cot" />);
    expect(count(out, /class="viz-block viz-tone-muted cot__cell"/g)).toBe(4);
    expect(count(out, /cot__cell--path" data-hl="depth"/g)).toBe(12);
    expect(count(out, /<g class="cot__back" data-hl="depth">/g)).toBe(2);
    expect(count(out, /class="cot__out" data-hl="tokens"/g)).toBe(3);
    expect(count(out, /class="cot__in"/g)).toBe(4);
    expect(out).toContain('<b data-v="depth">12</b> 层（4 × 3）</p>');
    expect(out).toContain('<b data-v="tokens">3</b> 个（230、161、391）</p>');
    expect(out).not.toContain('<!-- -->');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/cot-depth.test.tsx`
Expected：FAIL，`cot-depth.test.tsx` 加载失败，找不到 `../../src/lib/cot-depth`（和 `../../src/components/viz/CotPanel`）。

- [ ] **Step 3: 实现数据和几何**

`src/lib/cot-depth.ts`（新建）：

```ts
/**
 * chain-of-thought「图示」：同一个 L 层的 Transformer 回答「23×17=」。
 * 直接回答：答案 token 只能在最后一个位置的 L 层里算出来，答案之前最长的串行路径是 L 层。
 * CoT：先写出 230、161 两个中间 token，每个写出来的 token 又作为下一个位置的输入，答案之前最长的串行路径是 L×(T+1) 层。
 * 示意：只数前向一层一层的串行步数，不模拟模型真的怎么算；答案按一个 token 算。
 */

export type CotKind = 'direct' | 'cot';

/** 图里的层数 L */
export const LAYERS = 4;
export const PROMPT = ['23×', '17='];
/** CoT 写出的中间 token（T = 2 个） */
export const THOUGHTS = ['230', '161'];
export const ANSWER = '391';

export interface CotColumn {
  /** 这个位置的输入 token */
  input: string;
  /** 这个位置最上面一层生成的 token；null 表示这里不生成（还在读题目） */
  output: string | null;
  /** 这一列的 L 层在不在答案之前最长的串行路径上 */
  onPath: boolean;
}

/** 每个位置一列：直接回答只有题目的两列；CoT 再接上写回来的两个中间 token */
export function cotColumns(kind: CotKind): CotColumn[] {
  const inputs = kind === 'direct' ? PROMPT : [...PROMPT, ...THOUGHTS];
  const outputs = kind === 'direct' ? [ANSWER] : [...THOUGHTS, ANSWER];
  const first = inputs.length - outputs.length;
  return inputs.map((input, i) => ({ input, output: i >= first ? outputs[i - first] : null, onPath: i >= first }));
}

/** 生成的 token 数：中间 token T 个加上答案 1 个 */
export const generatedTokens = (kind: CotKind): number => (kind === 'direct' ? 1 : THOUGHTS.length + 1);

/** 答案之前最长的串行路径经过几层：生成的每个 token 都要等上一个写回、再走完 L 层 */
export const serialDepth = (layers: number, generated: number): number => layers * generated;

/** 生成 tokens 个 token 的前向 FLOPs，每个 token 约 2N（N 是参数量，不算注意力） */
export const decodeFlops = (params: number, tokens: number): number => 2 * params * tokens;

/** 面板的几何（SVG 坐标，y 向下）：每列 L 个方块，上面是这一列生成的 token，下面是输入 token */
export const COT = {
  COL_W: 44,
  GAP: 18,
  CELL_H: 13,
  CELL_GAP: 4,
  OUT_Y: 10,
  TOP: 24,
  /** 写回箭头离 token 文字中心的水平距离 */
  PAD: 13,
} as const;
export const COT_COLS = PROMPT.length + THOUGHTS.length;
export const COT_W = COT_COLS * COT.COL_W + (COT_COLS - 1) * COT.GAP;
export const COT_BOTTOM = COT.TOP + LAYERS * COT.CELL_H + (LAYERS - 1) * COT.CELL_GAP;
export const COT_IN_Y = COT_BOTTOM + 14;
export const COT_H = COT_IN_Y + 10;

/** 第 i 列的左边 x */
export const colX = (i: number): number => i * (COT.COL_W + COT.GAP);
/** 第 j 层（0 是最下面一层）方块的顶边 y */
export const cellY = (j: number): number => COT.TOP + (LAYERS - 1 - j) * (COT.CELL_H + COT.CELL_GAP);

/** 把第 i 列生成的 token 写回第 i+1 列输入的折线：从输出往右、在两列之间的空隙里往下、再往右到输入 */
export function writeBackPath(i: number): { d: string; end: { x: number; y: number }; from: { x: number; y: number } } {
  const x0 = colX(i) + COT.COL_W / 2 + COT.PAD;
  const mid = colX(i) + COT.COL_W + COT.GAP / 2;
  const x1 = colX(i + 1) + COT.COL_W / 2 - COT.PAD;
  return { d: `M ${x0} ${COT.OUT_Y} H ${mid} V ${COT_IN_Y}`, from: { x: mid, y: COT_IN_Y }, end: { x: x1, y: COT_IN_Y } };
}
```

- [ ] **Step 4: 实现组件**

`src/components/viz/CotPanel.tsx`（新建）：

```tsx
import { cellY, colX, COT, COT_H, COT_IN_Y, COT_W, cotColumns, generatedTokens, LAYERS, serialDepth, writeBackPath, type CotKind } from '../../lib/cot-depth';
import { arrowHead } from '../../lib/viz-layout';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: CotKind;
}

/**
 * chain-of-thought 页 Compare 面板（静态）：每一列是一个位置，每列 L 个方块是 L 层，下面是输入 token，上面是这一列生成的 token。
 * 主色方块是答案之前最长的串行路径；CoT 面板里的折线箭头把生成的 token 写回下一列的输入。
 * 联动 key：depth（路径上的方块、写回箭头、读数的第一行和维度表的「串行深度」列）；tokens（生成的 token、读数的第二行和「生成的 FLOPs」列）。
 */
export default function CotPanel({ kind }: Props) {
  const cols = cotColumns(kind);
  const gen = generatedTokens(kind);
  const depth = serialDepth(LAYERS, gen);
  const outs = cols.flatMap((c) => (c.output ? [c.output] : []));
  const layers = Array.from({ length: LAYERS }, (_, j) => j);
  const label =
    kind === 'direct'
      ? `直接回答：读完题目 23×17= 后在最后一个位置的 ${LAYERS} 层里直接给出 391，答案之前的串行深度是 ${depth} 层`
      : `CoT：先写出 230 和 161，每个写出的 token 写回下一个位置的输入，答案之前的串行深度是 ${LAYERS} × ${gen} = ${depth} 层`;
  return (
    <div className="cot" data-cot={kind}>
      <Board width={COT_W} height={COT_H} label={label} framed={false}>
        {cols.map((c, i) => {
          const x = colX(i);
          const cx = x + COT.COL_W / 2;
          return (
            <g key={i} className="cot__col">
              {layers.map((j) => (
                <Block
                  key={j}
                  x={x}
                  y={cellY(j)}
                  w={COT.COL_W}
                  h={COT.CELL_H}
                  tone={c.onPath ? 'accent' : 'muted'}
                  hl={c.onPath ? 'depth' : undefined}
                  className={c.onPath ? 'cot__cell cot__cell--path' : 'cot__cell'}
                />
              ))}
              <text className="cot__in" x={cx} y={COT_IN_Y} textAnchor="middle" dominantBaseline="central">
                {c.input}
              </text>
              {c.output && (
                <text className="cot__out" data-hl="tokens" x={cx} y={COT.OUT_Y} textAnchor="middle" dominantBaseline="central">
                  {c.output}
                </text>
              )}
            </g>
          );
        })}
        {cols.slice(0, -1).map((c, i) => {
          if (!c.output) return null;
          const p = writeBackPath(i);
          const tip = arrowHead(p.from.x, p.from.y, p.end.x, p.end.y, 6);
          return (
            <g key={`b${i}`} className="cot__back" data-hl="depth">
              <path className="cot__line" d={`${p.d} H ${tip.base.x}`} />
              <polygon className="cot__head" points={tip.points} />
            </g>
          );
        })}
      </Board>
      <div className="cot__read mono">
        <p className="cot__row" data-hl="depth">
          {'答案之前的串行深度：'}
          <b data-v="depth">{String(depth)}</b>
          {kind === 'direct' ? ' 层' : ` 层（${LAYERS} × ${gen}）`}
        </p>
        <p className="cot__row" data-hl="tokens">
          {'生成的 token：'}
          <b data-v="tokens">{String(gen)}</b>
          {` 个（${outs.join('、')}）`}
        </p>
      </div>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/cot-depth.test.tsx`
Expected：`Tests  5 passed (5)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- CotPanel（chain-of-thought 的「图示」：直接回答和 CoT 答案之前的串行深度） ---------- */
.cot .viz-svg { max-width: 300px; margin: 6px auto 8px; }
.viz-svg .cot__out { font-weight: 700; fill: var(--accent); }
.viz-svg .cot__in { fill: var(--text-2); }
.cot__line { fill: none; stroke: var(--accent); stroke-width: 1.5; }
.cot__head { fill: var(--accent); }
.cot__read { margin: 0; font-size: 0.8rem; line-height: 1.7; }
.cot__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.cot__read b { color: var(--accent); }
.cot__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

改之前 `cp src/lib/cot-depth.ts /tmp/cot-depth.ts.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/cot-depth.test.tsx`，看完 `cp /tmp/cot-depth.ts.bak src/lib/cot-depth.ts` 改回去（文件还没提交，不能用 `git checkout` 恢复）：

1. 所有列都算在串行路径上：把 `onPath: i >= first` 改成 `onPath: true`。Expected：`Tests  4 failed | 1 passed (5)`（「direct answering reads the prompt and answers at the last position; …」、「the serial depth before the answer is L times the number of generated tokens」、「direct: the last prompt column is …」、「CoT: three columns on the path, …」）。
2. 串行深度用了加法：把 `layers * generated` 改成 `layers + generated`。Expected：`Tests  3 failed | 2 passed (5)`（「the serial depth before the answer is …」和两个组件测试）。

恢复后 `cmp /tmp/cot-depth.ts.bak src/lib/cot-depth.ts` 没有输出，再跑一次，`Tests  5 passed (5)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 `MlpBackpropStepper` 那一条前面加一条（也就是 5d 的 `RewardHackingExplorer` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `CotPanel`（chain-of-thought 的 Compare 面板，静态）：`<CotPanel kind="direct|cot" />`，每一列是一个位置、每列 4 个方块是 4 层，下面是输入 token，上面是这一列生成的 token；主色方块是答案之前最长的串行路径，CoT 面板的折线箭头把生成的 token 写回下一列的输入；下面的读数是串行深度和生成的 token 数。数据和几何在 `src/lib/cot-depth.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `cot__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  63 passed (63)`、`Tests  432 passed (432)`；pytest `230 passed`；`37 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`459 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/cot-depth.ts src/components/viz/CotPanel.tsx tests/unit/cot-depth.test.tsx src/styles/viz.css README.md
git commit -m "feat: CotPanel for how many layers lie on the serial path before the answer with and without CoT"
```


---

### Task 2: chain-of-thought 知识点（页面 + E2E），reasoning 模块从这里打开

**推荐模型：** standard（内容完整，照抄；是新模块的第一页，有一个缩写和模块页的 E2E）

**Files:**
- Create: `tests/e2e/chain-of-thought.spec.ts`、`src/content/topics/reasoning/chain-of-thought.mdx`
- Modify: `src/data/glossary.ts`（`CoT`）、`README.md`

**Interfaces:**
- Consumes：Task 1 的 `CotPanel`（`@/components/viz/CotPanel`，静态，不加 `client:`）；`Compare`、`ComparePanel`（`@/components/compare/`，`columns` 里 `key: true` 是关键列、`hl` 是联动 key，`mobile="stack"`，`ComparePanel` 的 `from` 写在两个面板之间的箭头上）；`Callout`。E2E 的 `topic(id)`（`tests/e2e/content.ts`，读 `src/content` 得到题目）和 `expectFiguresFit`（`tests/e2e/viz-helpers.ts`）。
- Produces：
  - 页面 `/reasoning/chain-of-thought/`，标题「Chain-of-Thought：为什么一步一步想有用」，章节是 直觉 / 图示 / 推导（没有手撕）。模块页 `/reasoning/` 由构建自动生成。
  - 5 道题：`cot-what`（概念）、`cot-why`（开放）、`cot-depth-calc`（计算）、`cot-compare`（对比）、`cot-when-not`（开放）。
  - 论文 6 篇。`related: []`（Task 4、6 补）。
  - glossary：新的 `CoT`，topic chain-of-thought。Task 6 的 test-time-scaling 页指向本页。

- [ ] **Step 1: 写失败的 E2E**

`tests/e2e/chain-of-thought.spec.ts`（新建）：

```ts
import { expect, test, type Page } from '@playwright/test';
import { topic } from './content';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/chain-of-thought/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('direct answering has one column on the serial path; CoT has three, joined by write-back arrows', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['直接回答', 'CoT']);
  const direct = panel(page, '直接回答');
  await expect(direct.locator('.cot__cell--path')).toHaveCount(4);
  await expect(direct.locator('.cot__out')).toHaveText(['391']);
  await expect(direct.locator('.cot__back')).toHaveCount(0);
  await expect(direct.locator('[data-v="depth"]')).toHaveText('4');
  await expect(direct.locator('[data-v="tokens"]')).toHaveText('1');
  const cot = panel(page, 'CoT');
  await expect(cot.locator('.cot__in')).toHaveText(['23×', '17=', '230', '161']);
  await expect(cot.locator('.cot__out')).toHaveText(['230', '161', '391']);
  await expect(cot.locator('.cot__cell--path')).toHaveCount(12);
  await expect(cot.locator('.cot__back')).toHaveCount(2);
  await expect(cot.locator('[data-v="depth"]')).toHaveText('12');
  await expect(cot.locator('.cot__row').first()).toHaveText('答案之前的串行深度：12 层（4 × 3）');
  await expect(cot.locator('[data-v="tokens"]')).toHaveText('3');
});

test('pointing at a cell on the path lights the serial path in both panels and the depth column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'CoT').locator('.cot__cell--path').first(), info.project.name === 'mobile');
  // 直接回答 4 个方块 + 1 行读数，CoT 12 个方块 + 2 个写回箭头 + 1 行读数
  await expect(page.locator('.cmp__panels [data-hl="depth"][data-hl-on]')).toHaveCount(20);
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(20);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('串行深度');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(2);
});

test('pointing at a generated token lights the generated tokens and the FLOPs column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'CoT').locator('.cot__out').last(), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="tokens"][data-hl-on]')).toHaveCount(6);
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(6);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('生成的 FLOPs');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(2);
});

test('the path, the arrows and the generated tokens keep the accent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const cot = panel(page, 'CoT');
  expect(await cot.locator('.cot__line').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await cot.locator('.cot__out').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await cot.locator('.cot__cell--path .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await cot.locator('[data-v="depth"]').evaluate((el) => getComputedStyle(el).color)).toBe(accent);
});

test('the panels sit side by side on desktop and stack on mobile, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const a = (await panel(page, '直接回答').locator('.cmp__panel').boundingBox())!;
  const b = (await panel(page, 'CoT').locator('.cmp__panel').boundingBox())!;
  if (info.project.name === 'mobile') expect(b.y).toBeGreaterThan(a.y + a.height - 1);
  else expect(Math.abs(b.y - a.y)).toBeLessThan(1);
  await expectFiguresFit(page);
});

test('the reasoning module is clickable from the home page and lists this topic', async ({ page }) => {
  await page.goto('./');
  await page.locator('a[data-module="reasoning"]').click();
  await expect(page).toHaveURL(/\/reasoning\/$/);
  await expect(page.getByRole('heading', { level: 1, name: 'Reasoning' })).toBeVisible();
  const card = page.locator('article[data-topic="chain-of-thought"]');
  await expect(card).toContainText(`${topic('chain-of-thought').questions.length} 道面试题`);
  await expect(card).not.toContainText('含手撕');
  await expect(card.getByRole('link', { name: 'Chain-of-Thought：为什么一步一步想有用' })).toHaveAttribute('href', /reasoning\/chain-of-thought\/$/);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/chain-of-thought.spec.ts`
Expected：`37 page(s) built`；`12 failed`（页面和模块页都还不存在，6 个测试在两个项目上都失败；失败的测试要等到超时，要几分钟）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 2: 写页面**

`src/content/topics/reasoning/chain-of-thought.mdx`（新建；`src/content/topics/reasoning/` 目录也是新的）：

```mdx
---
title: Chain-of-Thought：为什么一步一步想有用
module: reasoning
order: 1
summary: 先写出中间步骤再回答：每写一个中间 token，答案之前就多一遍完整的前向，能串行做的计算变多；收益集中在数学和符号推理上，而且要模型足够大
keyPoints:
  - CoT 让模型先写出中间推理步骤再给答案：few-shot CoT（2201.11903）在示例里写出推理过程，zero-shot CoT（2205.11916）在答案前加一句「Let's think step by step」
  - 计算的角度：直接回答时，答案之前最长的串行路径只有 $L$ 层；先写 $T$ 个中间 token，每个都写回输入，串行路径变成 $L\times(T+1)$ 层
  - 理论上（2402.12875），常数深度、常数比特精度的 Transformer 不写 CoT 只能表达 $\mathsf{AC}^0$ 里的问题；允许 $T$ 步 CoT，就能解大小为 $T$ 的布尔电路能解的问题。这是表达能力的结论，不说明训练出的模型真的这样算
  - 收益有条件：2201.11903 里 CoT 要到约 100B 参数才有收益，更小的模型写出流畅但不合逻辑的推理；2409.12183 汇总 100 多篇论文，收益主要在数学和符号推理上
stats:
  - { value: "17.9 → 56.9", label: "2201.11903：540B 参数的模型在 GSM8K 上直接回答和 few-shot CoT 的准确率（%）" }
  - { value: "4 → 12", label: "本页例子里直接回答和 CoT 答案之前的串行深度（层）" }
  - { value: "95%", label: "2409.12183：MMLU 上 CoT 的收益最多有这么多来自带等号的题" }
questions:
  - id: cot-what
    type: 概念
    q: 什么是 chain-of-thought？few-shot CoT 和 zero-shot CoT 分别怎么做？
    a: |
      CoT 让模型在给出答案之前，先把中间的推理步骤写出来。

      - **few-shot CoT**（2201.11903）：提示里放几个示例，每个示例是「问题、推理过程、答案」三段，而不只是「问题、答案」。论文的数学题用 8 个示例（AQuA 用 4 个）。在 GSM8K 上，`PaLM` 540B 直接回答（standard prompting）是 17.9%，加上 CoT 是 56.9%，超过了此前最好的结果（微调过的 `GPT-3` 加一个验证器，55%）。
      - **zero-shot CoT**（2205.11916）：不给示例，分两次提示。第一次在问题后面接「Let's think step by step」，让模型写出推理；第二次把推理接在后面，再加一句抽取答案的话（例如「Therefore, the answer (arabic numerals) is」），读出最终答案。都用贪心解码。`text-davinci-002` 在 MultiArith 上从 17.7% 升到 78.7%，GSM8K 从 10.4% 升到 40.7%。

      两种做法都不改权重，只改提示，让模型在答案之前多生成一些 token。
  - id: cot-why
    type: 开放
    q: 为什么一步一步想能提高准确率？从计算和训练数据两个角度说。
    a: |
      **计算的角度。** 一个 $L$ 层的 Transformer 直接回答时，答案 token 只能在最后一个位置的 $L$ 层里算出来，每一层可以读前面所有位置，但层与层之间是串行的，答案之前最长的串行路径就是 $L$ 层。先写 $T$ 个中间 token 时，每个 token 都要先采样出来、写回输入，下一个位置才能开始算，串行路径变成 $L\times(T+1)$ 层。理论工作把这一点说清楚了：

      - 2402.12875：不写 CoT 时，常数深度、常数比特精度的 Transformer 只能表达 $\mathsf{AC}^0$ 里的问题（此前的工作在多项式嵌入维度下给出的上界是 $\mathsf{TC}^0$）；允许 $T$ 步 CoT（仍是常数深度、常数比特精度，嵌入维度 $O(\log n)$），能解任何大小为 $T$ 的布尔电路能解的问题。
      - 2310.07923 按中间步数分档：对数步只比不写多一点；线性步（配合论文设定的一种 layer norm 变体）能识别所有正则语言，并且不超出上下文相关语言；多项式步（配合另一种 layer norm 变体）正好对应 $\mathsf{P}$。

      这些都是表达能力的结论：存在这样的权重，不说明训练出的模型真的这样用中间 token。

      **训练数据的角度。** 2304.03843 认为，训练数据由一簇簇相互影响很强、彼此有重叠的局部变量组成时，模型很少见到两个相隔很远的变量同时出现，直接估计它们的关系不准；一步步经过中间变量推过去更准。论文在这种设定下证明了一步步推理和直接估计之间存在差距（reasoning gap）。

      写出来的推理是不是模型真正的计算过程，是另一个问题（忠实性），本页不展开。
  - id: cot-depth-calc
    type: 计算
    q: 一个 32 层、8B 参数的模型做一道题，CoT 先写 200 个 token，再写 1 个答案 token。答案之前的串行深度是多少层？生成这些 token 的前向 FLOPs 大约多少？和直接回答（只写 1 个答案 token）比呢？
    a: |
      **串行深度。** 一共生成 $200 + 1 = 201$ 个 token，每个都要等上一个写回输入、再走完 32 层：

      $$
      32 \times 201 = 6432 \text{ 层}
      $$

      直接回答只有 32 层，CoT 的串行深度乘上了 201。

      **前向 FLOPs。** 每个生成的 token 前向约 $2N$ FLOPs（每个权重做一次乘加，见「参数量与 FLOPs（6ND）」那一页），$N = 8\times10^9$ 时是 $1.6\times10^{10}$：

      $$
      1.6\times10^{10} \times 201 \approx 3.2\times10^{12}
      $$

      直接回答是 $1.6\times10^{10}$，CoT 也乘上了 201。两边读题目（prefill）的计算一样，这里没有算；attention 读前面所有位置的那部分随上下文变长而增加，也没有算进 $2N$。

      多出来的不只是算力：201 个 token 必须一个一个生成，延迟也大约乘上 201。
  - id: cot-compare
    type: 对比
    q: 对照本页「图示」一节，直接回答和 CoT 答案之前最长的串行路径各经过几层？CoT 多出来的层是从哪里来的？
    a: |
      - **直接回答**：读完「23×」「17=」两个位置，答案 391 只能在最后一个位置的 4 层里算出来。第一个位置的 4 层可以被 attention 读到，但和第二个位置是同一层一起算的，不在串行路径上。答案之前的串行深度是 4 层，只生成 1 个 token。
      - **CoT**：模型先在「17=」的最上一层写出 230，230 写回成下一个位置的输入，再走 4 层写出 161，161 写回后再走 4 层，才写出 391。三列的 4 层首尾相接，串行深度是 $4 \times 3 = 12$ 层。

      多出来的 8 层来自两个写回的中间 token：每写一个 token，下一个位置就能在它的基础上再做一遍完整的前向。代价是生成的 token 从 1 个变成 3 个，生成的前向 FLOPs 和延迟都乘上了 3。
  - id: cot-when-not
    type: 开放
    q: CoT 什么时候没用，甚至有害？
    a: |
      1. **模型太小**：2201.11903 发现 CoT 是随规模出现的能力，要到约 100B 参数的模型才有收益；更小的模型写出流畅但不合逻辑的推理，准确率反而低于直接回答。
      2. **题目不需要多步计算**：2409.12183 汇总了 100 多篇论文的实验，又在 20 个数据集、14 个模型上自己评测，发现收益主要在数学和符号、逻辑推理上。在 MMLU 上，除非题目或回答里有等号，直接回答和 CoT 的准确率几乎一样；CoT 在 MMLU 上的收益最多 95% 来自这类带等号的题。
      3. **成本**：每个中间 token 都要一次完整的前向，而且只能一个一个生成，输出越长，延迟和推理费用越高。

      回答时可以总结：CoT 买的是答案之前的串行计算，适合要多步计算、能把中间结果写下来的题；查事实、常识题没有多少可算的，写出推理只增加成本。
related: []
papers:
  - { title: "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", arxiv: "2201.11903", year: 2022 }
  - { title: "Large Language Models are Zero-Shot Reasoners", arxiv: "2205.11916", year: 2022 }
  - { title: "Why think step by step? Reasoning emerges from the locality of experience", arxiv: "2304.03843", year: 2023 }
  - { title: "The Expressive Power of Transformers with Chain of Thought", arxiv: "2310.07923", year: 2023 }
  - { title: "Chain of Thought Empowers Transformers to Solve Inherently Serial Problems", arxiv: "2402.12875", year: 2024 }
  - { title: "To CoT or not to CoT? Chain-of-thought helps mainly on math and symbolic reasoning", arxiv: "2409.12183", year: 2024 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import CotPanel from '@/components/viz/CotPanel';

## 直觉

问一个模型「23×17 等于多少」，它有两种答法：

- **直接回答**：读完题目，下一个 token 就是答案。
- **chain-of-thought（CoT）**：先写「23×10 = 230，23×7 = 161」，再写「230 + 161 = 391」。

这两种答法用的是同一组权重。区别在于：模型每生成一个 token 要做一遍完整的前向，写出来的 token 又会作为下一个位置的输入。先写中间步骤，答案就能建立在前面写下的结果上，等于在答案之前多做了几遍前向。

<mark>CoT 不改模型，它改的是答案之前能串行做多少计算：每写一个中间 token，就多一遍完整的前向。</mark>

这些计算有没有用，看题目：要多步计算的数学题、符号题收益大；查事实的题没有多少可算的，写出推理只增加成本。

## 图示

<Compare
  label="直接回答和 CoT 答案之前的串行深度"
  legend={[{ tone: 'accent', label: '答案之前最长的串行路径' }]}
  legendNote="每个方块是一层，每一列是一个位置；下面是输入 token，上面是这一列生成的 token，箭头把它写回下一列的输入"
  corner="回答方式"
  mobile="stack"
  columns={[
    { label: '串行深度', key: true, hl: 'depth' },
    { label: '生成的 FLOPs', hl: 'tokens' },
    { label: '适合的题' },
  ]}
  rows={[
    { name: '直接回答', cells: ['$L$ 层', '约 $2N$', '查事实、常识'] },
    { name: 'CoT', cells: ['$L\\times(T+1)$ 层', '约 $2N\\,(T+1)$', '数学、符号推理'] },
  ]}
>
  <ComparePanel name="直接回答" note="读完题目就要给出答案">
    <CotPanel kind="direct" />
  </ComparePanel>
  <ComparePanel name="CoT" note="先写 230、161，再写答案" from="写出中间结果">
    <CotPanel kind="cot" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到主色的方块或 CoT 的写回箭头上（手机上点一下），两个面板的串行路径、第一行读数和表格的「串行深度」一列一起高亮；移到上面生成的 token 上，生成的 token、第二行读数和「生成的 FLOPs」一列一起高亮。

示意：$L = 4$ 层，$T = 2$ 个中间 token，答案按一个 token 算；只数前向一层一层的串行步数，不表示模型真的按这几步算乘法。表中 $N$ 是参数量，$2N$ 是每个生成的 token 前向的 FLOPs，没有算 attention 读前文的部分。

  </Fragment>
</Compare>

## 推导

**串行深度。** 记一个 $L$ 层模型对一个位置的前向为 $F_\theta$。直接回答时答案是

$$
y = F_\theta(x)
$$

答案之前最长的串行路径是 $L$ 层：同一层里各个位置可以并行算，层与层之间不行。CoT 先依次生成中间 token：

$$
z_t \sim F_\theta(x, z_{<t})
$$

其中 $t = 1, \dots, T$，最后 $y \sim F_\theta(x, z_{\le T})$。$z_t$ 必须先采样出来，写回输入，$z_{t+1}$ 的那一列才能开始算，所以 $T+1$ 遍前向首尾相接：

$$
D_\text{CoT} = L\,(T+1)
$$

生成的计算量也乘上了 $T+1$：每个生成的 token 前向约 $2N$ FLOPs，共约 $2N(T+1)$，再加上 attention 读前文的部分。

**表达能力。** 串行深度多了，能表达的问题也多了。2402.12875 证明：常数深度、常数比特精度的 Transformer 不写 CoT，只能表达 $\mathsf{AC}^0$ 里的问题；允许 $T$ 步 CoT、嵌入维度 $O(\log n)$，就能解任何大小为 $T$ 的布尔电路能解的问题，包括那些被认为本质上要串行计算的问题。2310.07923 给出了按步数分档的结果：对数步只多一点，线性步能识别所有正则语言，多项式步正好对应 $\mathsf{P}$（后两档各要求一种 layer norm 变体）。

**训练数据。** 2304.03843 从另一个方向解释：如果训练数据里经常一起出现的只是局部相关的几个变量，模型对相隔很远的两个变量没有直接的经验，但可以经过中间变量一步步推过去。论文在这种设定下证明，一步步推理比直接估计更准。

<Callout type="warn">
上面的理论都是「存在这样的权重」的表达能力结论。它们说明 CoT 让更难的问题变得可以表达，不说明训练出的模型真的把中间 token 当成计算的草稿来用，也不说明写出来的推理就是模型内部的计算过程。
</Callout>

**什么时候有用。** 2201.11903 在 5 个模型家族上实验，发现 CoT 的收益要到约 100B 参数才出现；2409.12183 汇总 100 多篇论文的实验，收益主要在数学、符号和逻辑推理上：在 MMLU 上，除非题目或回答里有等号，直接回答和 CoT 几乎一样准。这和串行深度的解释一致：题目要的串行计算多，CoT 多出来的前向才派得上用场。
```

- [ ] **Step 3: 登记缩写**

`src/data/glossary.ts`，在 `AIME` 那一条（5a 加的单行条目）后面加一条：

原文：

```ts
    { term: 'AIME', full: 'American Invitational Mathematics Examination', zh: '美国数学邀请赛', desc: '美国的高中数学竞赛，答案都是 0 到 999 的整数；常用某一年的 30 道题（如 AIME 2024）评测数学推理。' },
```

改成：

```ts
    { term: 'AIME', full: 'American Invitational Mathematics Examination', zh: '美国数学邀请赛', desc: '美国的高中数学竞赛，答案都是 0 到 999 的整数；常用某一年的 30 道题（如 AIME 2024）评测数学推理。' },
    {
      term: 'CoT',
      full: 'Chain-of-Thought',
      zh: '思维链',
      desc: '先写出中间推理步骤再给答案。few-shot CoT 在示例里写出推理过程，zero-shot CoT 在答案前加一句 Let\'s think step by step。',
      topic: 'chain-of-thought',
    },
```

- [ ] **Step 4: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/chain-of-thought.spec.ts`
Expected：`39 page(s) built`（知识点页和 `/reasoning/` 模块页）；`12 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 5: README**

`README.md`，联动 key 清单，在 mlp-backprop 那一段前面（也就是 5d 的 reward-hacking 那一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
chain-of-thought 的 `depth`（两个面板串行路径上的方块、CoT 的写回箭头、读数的第一行和表格的「串行深度」一列）、`tokens`（生成的 token、读数的第二行和表格的「生成的 FLOPs」一列）；mlp-backprop 的计算图节点
```

- [ ] **Step 6: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  432 passed (432)`（本任务不加单元测试）；pytest `230 passed`；`39 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`473 passed`、`11 skipped`（本页的 spec 12 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 52、对比 27、计算 28、开放 24、手撕 22，共 153 题。

- [ ] **Step 7: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/reasoning/chain-of-thought/`：
- 首页：Reasoning 卡片可以点开，写「1 个知识点 · 5 题」；点进去是 `/reasoning/` 模块页，标题「Reasoning」，只有本页一张卡片，不写「含手撕」。
- 1280 宽：两个面板左右排，中间的箭头写「写出中间结果」。直接回答面板只有两列，第二列的 4 个方块是主色，最上面写 391；CoT 面板四列，后三列的 12 个方块是主色，最上面依次是 230、161、391，两个折线箭头把它们写回下一列的输入。读数一个写「4 层」「1 个（391）」，一个写「12 层（4 × 3）」「3 个（230、161、391）」。图注是「示意」开头的一段。
- 维度表两行三列，「串行深度」一列是关键列；表格不出现横向滚动条。
- 鼠标移到「串行深度」一列：两个面板路径上的方块、CoT 的写回箭头和读数的第一行一起高亮；移到「生成的 FLOPs」一列：生成的 token 和读数的第二行高亮；没被点中的变淡。
- 推导一节的公式正常渲染，没有被截断的；`Callout` 是警示样式。
- 390 宽：两个面板上下排，方块里的字看得清；展开所有答案，页面没有横向滚动。
- 暗色主题：主色方块上的字、箭头和高亮都看得清。
- `CoT` 第一次出现时有虚下划线，弹框里没有「详解」链接（就是本页）。页面底部没有「相关知识点」（`related` 还是空的）。页面里没有指向 6b、6c 页面的链接（`cot-why` 的最后只写「本页不展开」）。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 提交**

```bash
git add tests/e2e/chain-of-thought.spec.ts src/content/topics/reasoning/chain-of-thought.mdx src/data/glossary.ts README.md
git commit -m "feat: chain-of-thought topic opens the reasoning module, with the serial-depth figure, the CoT glossary entry and E2E"
```


---

### Task 3: self-consistency 的图（`VoteExplorer`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/vote-accuracy.ts`、`src/components/viz/VoteExplorer.tsx`、`tests/unit/vote-accuracy.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Explorable`（`src/components/viz/Explorable.tsx`，`label`、`params: { key, label, min, max, step, initial, format }[]`、children `(values) => …`；每个参数渲染成一个带名字的 `input[type=range]`）、`Board`。本任务不改它们。
- Produces：
  - `src/lib/vote-accuracy.ts`：`choose(n, k)`；`voteAccuracy(p, q, n)`（精确的多数投票准确率，平票随机挑）；`passAtN(p, n)`；`voteLimit(p, q)`（1、0 或 0.5）；`VT_N = 40`、`VT_INIT = { p: 0.3, q: 0.2, n: 10 }`；几何 `VT`、`vtX(n)`、`vtY(acc)`、`nPath(f)`；`vtFmt(v)`（三位小数）。
  - 组件：命名导出 `VoteCurves({ p, q, n })`（`g.vtx__vote[data-hl="vote"]` 和 `g.vtx__cover[data-hl="cover"]` 各是一条曲线加当前 $N$ 的点；`.vtx__pass1` 是 pass@1 的虚线；读数 `b[data-v="vote" | "pass1" | "cover" | "limit"]`，投票和 pass@N 两行是 `p.vtx__row[data-hl]`）、默认导出 `VoteExplorer`（三个滑块 `p（正确）`、`q（错误）`、`N`，下面一段 `p.vtx__note` 写模型和「示意」）。
  - Task 4 的页面和 E2E 用到这些类名、滑块的名字、`data-v` 和 `data-hl`；`self_consistency.py` 的 `vote_accuracy` 用同一个公式。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/vote-accuracy.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import VoteExplorer, { VoteCurves } from '../../src/components/viz/VoteExplorer';
import { choose, nPath, passAtN, voteAccuracy, voteLimit, VT, VT_INIT, vtX, vtY } from '../../src/lib/vote-accuracy';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('voteAccuracy', () => {
  it('one sample, or two with a random tie-break, is right with probability p', () => {
    expect(voteAccuracy(0.3, 0.2, 1)).toBeCloseTo(0.3, 12);
    expect(voteAccuracy(0.3, 0.2, 2)).toBeCloseTo(0.3, 12);
    // N = 3：三票里正确的至少 2 票，或者三个答案各一票时三选一
    const r = 0.5;
    expect(voteAccuracy(0.3, 0.2, 3)).toBeCloseTo(3 * 0.09 * 0.7 + 0.027 + (6 * 0.3 * 0.2 * r + 3 * 0.3 * r * r) / 3, 12);
    expect(voteAccuracy(0.3, 0.2, 3)).toBeCloseTo(0.351, 12);
  });
  it('rises towards 1 when p > q, falls towards 0 when p < q, and sits near 1/2 when p = q', () => {
    expect([5, 10, 20, 40].map((n) => voteAccuracy(0.3, 0.2, n).toFixed(4))).toEqual(['0.4863', '0.6576', '0.7367', '0.8155']);
    expect([5, 10, 20, 40].map((n) => voteAccuracy(0.3, 0.4, n).toFixed(4))).toEqual(['0.3648', '0.3525', '0.2962', '0.2242']);
    expect(voteAccuracy(0.3, 0.3, 40)).toBeCloseTo(0.5, 9);
    expect([voteLimit(0.3, 0.2), voteLimit(0.3, 0.4), voteLimit(0.3, 0.3)]).toEqual([1, 0, 0.5]);
  });
  it('the probabilities of all outcomes add up to one', () => {
    // 所有 (c, w, s) 的多项分布概率加起来是 1
    for (const n of [3, 7, 12]) {
      let total = 0;
      for (let c = 0; c <= n; c++) for (let w = 0; w <= n - c; w++) total += choose(n, c) * choose(n - c, w) * 0.3 ** c * 0.2 ** w * 0.5 ** (n - c - w);
      expect(total).toBeCloseTo(1, 12);
    }
    expect(choose(40, 20)).toBe(137846528820);
  });
});

describe('passAtN', () => {
  it('is 1 − (1 − p)^N and bounds the vote from above', () => {
    expect(passAtN(0.3, 1)).toBeCloseTo(0.3, 12);
    expect(passAtN(0.3, 10)).toBeCloseTo(1 - 0.7 ** 10, 12);
    expect(passAtN(0.3, 10).toFixed(3)).toBe('0.972');
    for (const n of [3, 10, 40]) expect(voteAccuracy(0.3, 0.2, n)).toBeLessThanOrEqual(passAtN(0.3, n));
  });
});

describe('geometry', () => {
  it('maps N = 1–40 and accuracy 0–1 onto the plot, with the legend below the axis labels', () => {
    expect([vtX(1), vtX(40)]).toEqual([VT.X0, VT.X1]);
    expect([vtY(0), vtY(1)]).toEqual([VT.Y0, VT.Y1]);
    expect(nPath((n) => passAtN(0.3, n)).split(' L')).toHaveLength(40);
    expect(VT.LEGEND_Y).toBeGreaterThan(VT.Y0 + 24);
    expect(VT.LEGEND_Y).toBeLessThan(VT.H);
  });
});

describe('VoteCurves', () => {
  it('the initial readouts at p = 0.3, q = 0.2, N = 10', () => {
    const html = renderToStaticMarkup(<VoteCurves {...VT_INIT} />);
    expect([read(html, 'vote'), read(html, 'pass1'), read(html, 'cover'), read(html, 'limit')]).toEqual(['0.658', '0.300', '0.972', '1']);
    expect(html).toContain('<p data-vtx="limit">N → ∞ 时投票：<b data-v="limit">1</b>（p &gt; q，正确答案是众数）</p>');
    for (const k of ['vote', 'cover']) expect(count(html, new RegExp(`data-hl="${k}"`, 'g')), k).toBe(2);
    expect(count(html, /data-hl=/g)).toBe(4);
    expect(html).toContain(`<circle class="vtx__dot" cx="${vtX(10)}" cy="${vtY(voteAccuracy(0.3, 0.2, 10))}" r="3.5"></circle>`);
    expect(html).not.toContain('<!-- -->');
  });
  it('when the wrong answer is more likely, the limit is 0', () => {
    const html = renderToStaticMarkup(<VoteCurves p={0.3} q={0.4} n={40} />);
    expect(read(html, 'vote')).toBe('0.224');
    expect(read(html, 'limit')).toBe('0');
    expect(html).toContain('（p &lt; q，错误答案是众数）');
  });
});

describe('VoteExplorer', () => {
  it('starts at p = 0.30, q = 0.20, N = 10 with three sliders', () => {
    const html = renderToStaticMarkup(<VoteExplorer />);
    expect(html).toContain('data-p="0.30" data-q="0.20"');
    expect(count(html, /type="range"/g)).toBe(3);
    for (const v of ['0.30', '0.20', '10']) expect(html).toContain(`aria-valuetext="${v}"`);
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/vote-accuracy.test.tsx`
Expected：FAIL，`vote-accuracy.test.tsx` 加载失败，找不到 `../../src/lib/vote-accuracy`（和 `../../src/components/viz/VoteExplorer`）。

- [ ] **Step 3: 实现数据和几何**

`src/lib/vote-accuracy.ts`（新建）：

```ts
/**
 * self-consistency「图示」：每次采样独立地以概率 p 得到正确答案、以概率 q 得到同一个错误答案，
 * 其余 1 − p − q 的概率各给一个互不相同的答案（只出现一次，永远凑不成票）。
 * 对 N 次采样的答案做多数投票，平票时随机挑一个（和「先出现的赢」在这里等价）。下面的函数精确计算准确率，不做蒙特卡洛。
 * 示意：真实模型的错误答案不止一个，各次采样也不独立。和 solutions/reasoning/self_consistency.py 一一对应。
 */

/** 组合数 C(n, k) */
export function choose(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return r;
}

/**
 * N 次采样多数投票选中正确答案的概率：对正确票数 c、错误票数 w 求和，其余 s = N − c − w 票各是一个只出现一次的答案。
 * 正确答案是最多票（并列时有 k 个答案并列，随机挑中它的概率是 1/k）才算对。
 */
export function voteAccuracy(p: number, q: number, n: number): number {
  const r = 1 - p - q;
  let acc = 0;
  for (let c = 1; c <= n; c++) {
    for (let w = 0; w <= n - c; w++) {
      const s = n - c - w;
      const top = Math.max(c, w, s > 0 ? 1 : 0);
      if (c < top) continue;
      const k = 1 + (w === top ? 1 : 0) + (top === 1 ? s : 0);
      acc += (choose(n, c) * choose(n - c, w) * p ** c * q ** w * r ** s) / k;
    }
  }
  return acc;
}

/** N 条里至少有一条对的概率（有一个完美验证器时能拿到的上限） */
export const passAtN = (p: number, n: number): number => 1 - (1 - p) ** n;

/** N → ∞ 时投票的准确率：正确答案是众数时趋于 1，错误答案是众数时趋于 0，一样多时趋于 1/2 */
export function voteLimit(p: number, q: number): number {
  if (Math.abs(p - q) < 1e-12) return 0.5;
  return p > q ? 1 : 0;
}

/** 横轴 N 的范围 */
export const VT_N = 40;
export const VT_INIT = { p: 0.3, q: 0.2, n: 10 } as const;

/** 几何：横轴 N ∈ [1, 40]，纵轴准确率 ∈ [0, 1]，最下面一行是图例 */
export const VT = { W: 340, H: 232, X0: 34, X1: 326, Y0: 176, Y1: 12, LEGEND_Y: 222 } as const;
const r2 = (v: number) => Math.round(v * 100) / 100;
export const vtX = (n: number): number => r2(VT.X0 + ((n - 1) / (VT_N - 1)) * (VT.X1 - VT.X0));
export const vtY = (acc: number): number => r2(VT.Y0 - acc * (VT.Y0 - VT.Y1));

/** 一条随 N 变化的曲线（N = 1 到 40 各一个点） */
export function nPath(f: (n: number) => number): string {
  const pts = Array.from({ length: VT_N }, (_, i) => `${vtX(i + 1)},${vtY(f(i + 1))}`);
  return `M${pts.join(' L')}`;
}

/** 准确率的读数：三位小数 */
export const vtFmt = (v: number): string => v.toFixed(3);
```

- [ ] **Step 4: 实现组件**

`src/components/viz/VoteExplorer.tsx`（新建）：

```tsx
import { nPath, passAtN, voteAccuracy, voteLimit, VT, VT_INIT, VT_N, vtFmt, vtX, vtY } from '../../lib/vote-accuracy';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const X_TICKS = [1, 10, 20, 30, 40];
const Y_TICKS = [0, 0.25, 0.5, 0.75, 1];

interface Props {
  p: number;
  q: number;
  n: number;
}

function limitText(p: number, q: number): string {
  const l = voteLimit(p, q);
  if (l === 1) return '（p > q，正确答案是众数）';
  if (l === 0) return '（p < q，错误答案是众数）';
  return '（p = q，两个答案一样多）';
}

/**
 * 横轴是采样数 N，纵轴是准确率。主色实线是 N 次采样多数投票的准确率，虚线是只采 1 条（pass@1 = p），点线是 N 条里至少一条对（pass@N）；
 * 竖线和圆点标出当前的 N。最下面一行是图例。
 * 联动 key：vote（投票曲线、它上面的点、读数的一行 ↔ self_consistency.py 里 vote_accuracy 累加的一行）；
 * cover（pass@N 曲线、它上面的点、读数的一行 ↔ pass_at_n 的 return 一行）。
 */
export function VoteCurves({ p, q, n }: Props) {
  const vote = voteAccuracy(p, q, n);
  const cover = passAtN(p, n);
  const lim = voteLimit(p, q);
  const x = vtX(n);
  return (
    <div className="vtx" data-p={p.toFixed(2)} data-q={q.toFixed(2)}>
      <Board width={VT.W} height={VT.H} label={`p = ${p.toFixed(2)}，q = ${q.toFixed(2)}，N = ${n}：多数投票的准确率 ${vtFmt(vote)}，只采 1 条 ${vtFmt(p)}，N 条里至少一条对 ${vtFmt(cover)}`}>
        {Y_TICKS.map((t) => (
          <g key={`y${t}`}>
            <line className="vtx__grid" x1={VT.X0} y1={vtY(t)} x2={VT.X1} y2={vtY(t)} />
            <text className="vtx__tick" x={VT.X0 - 4} y={vtY(t) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        {X_TICKS.map((t) => (
          <text key={`x${t}`} className="vtx__tick" x={vtX(t)} y={VT.Y0 + 12} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <line className="vtx__axis" x1={VT.X0} y1={VT.Y0} x2={VT.X1} y2={VT.Y0} />
        <line className="vtx__axis" x1={VT.X0} y1={VT.Y0} x2={VT.X0} y2={VT.Y1} />
        <text className="vtx__tick" x={VT.X1} y={VT.Y0 + 24} textAnchor="end">
          采样数 N
        </text>
        <line className="vtx__now" x1={x} y1={VT.Y0} x2={x} y2={VT.Y1} />
        <line className="vtx__pass1" x1={VT.X0} y1={vtY(p)} x2={VT.X1} y2={vtY(p)} />
        <g className="vtx__cover" data-hl="cover">
          <path className="vtx__curve" d={nPath((k) => passAtN(p, k))} />
          <circle className="vtx__dot" cx={x} cy={vtY(cover)} r={3} />
        </g>
        <g className="vtx__vote" data-hl="vote">
          <path className="vtx__curve" d={nPath((k) => voteAccuracy(p, q, k))} />
          <circle className="vtx__dot" cx={x} cy={vtY(vote)} r={3.5} />
        </g>
        <g className="vtx__legend">
          <line className="vtx__key vtx__key--vote" x1={VT.X0} y1={VT.LEGEND_Y} x2={VT.X0 + 18} y2={VT.LEGEND_Y} />
          <text x={VT.X0 + 22} y={VT.LEGEND_Y + 3}>
            多数投票
          </text>
          <line className="vtx__key vtx__key--cover" x1={VT.X0 + 100} y1={VT.LEGEND_Y} x2={VT.X0 + 118} y2={VT.LEGEND_Y} />
          <text x={VT.X0 + 122} y={VT.LEGEND_Y + 3}>
            pass@N
          </text>
          <line className="vtx__key vtx__key--pass1" x1={VT.X0 + 190} y1={VT.LEGEND_Y} x2={VT.X0 + 208} y2={VT.LEGEND_Y} />
          <text x={VT.X0 + 212} y={VT.LEGEND_Y + 3}>
            pass@1
          </text>
        </g>
      </Board>
      <div className="vtx__read mono">
        <p className="vtx__row" data-vtx="vote" data-hl="vote">
          {`N = ${n} 次采样多数投票：`}
          <b data-v="vote">{vtFmt(vote)}</b>
        </p>
        <p data-vtx="pass1">
          {'只采 1 条（pass@1）：'}
          <b data-v="pass1">{vtFmt(p)}</b>
        </p>
        <p className="vtx__row" data-vtx="cover" data-hl="cover">
          {`${n} 条里至少一条对（pass@N）：`}
          <b data-v="cover">{vtFmt(cover)}</b>
        </p>
        <p data-vtx="limit">
          {'N → ∞ 时投票：'}
          <b data-v="limit">{String(lim)}</b>
          {limitText(p, q)}
        </p>
      </div>
    </div>
  );
}

/** 拖动正确答案的概率 p、最常见错误答案的概率 q 和采样数 N，看多数投票的准确率（self-consistency 页「图示」） */
export default function VoteExplorer() {
  const fmt = (v: number) => (v / 100).toFixed(2);
  return (
    <Explorable
      label="多数投票：拖动正确答案的概率 p、最常见错误答案的概率 q 和采样数 N，看投票的准确率随 N 怎么变"
      params={[
        { key: 'p', label: 'p（正确）', min: 5, max: 60, initial: Math.round(VT_INIT.p * 100), format: fmt },
        { key: 'q', label: 'q（错误）', min: 0, max: 40, initial: Math.round(VT_INIT.q * 100), format: fmt },
        { key: 'n', label: 'N', min: 1, max: VT_N, initial: VT_INIT.n },
      ]}
    >
      {({ p, q, n }) => (
        <>
          <VoteCurves p={p / 100} q={q / 100} n={n} />
          <p className="vtx__note">
            每次采样独立地以概率 p 得到正确答案、以概率 q 得到同一个错误答案，其余 1 − p − q 的概率各给一个只出现一次的答案；平票时随机挑一个。曲线和读数都是按这个模型精确算出的，不是模拟。示意：真实模型的错误答案不止一种，各次采样之间也不独立。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/vote-accuracy.test.tsx`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- VoteExplorer（self-consistency 的「图示」：多数投票的准确率随采样数 N 的变化） ---------- */
.vtx .viz-svg { max-width: 460px; margin-inline: auto; }
.vtx__grid { stroke: var(--border); stroke-width: 1; }
.vtx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .vtx__tick { font-size: 9px; fill: var(--text-2); }
.vtx__now { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 1 3; }
.vtx__curve { fill: none; stroke-width: 2; }
.vtx__vote .vtx__curve { stroke: var(--accent); }
.vtx__cover .vtx__curve { stroke: var(--text-2); stroke-width: 1.5; stroke-dasharray: 1 3; stroke-linecap: round; }
.vtx__pass1 { stroke: var(--text-2); stroke-width: 1.2; stroke-dasharray: 5 3; }
.vtx__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1.2; }
.vtx__cover .vtx__dot { fill: var(--text-2); }
.viz-svg .vtx__legend text { font-size: 9.5px; fill: var(--text-2); }
.vtx__key { stroke-width: 2; }
.vtx__key--vote { stroke: var(--accent); }
.vtx__key--cover { stroke: var(--text-2); stroke-width: 1.5; stroke-dasharray: 1 3; stroke-linecap: round; }
.vtx__key--pass1 { stroke: var(--text-2); stroke-width: 1.2; stroke-dasharray: 5 3; }
.vtx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.vtx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.vtx__read b { color: var(--accent); }
.vtx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.vtx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

改之前 `cp src/lib/vote-accuracy.ts /tmp/vote-accuracy.ts.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/vote-accuracy.test.tsx`，看完 `cp /tmp/vote-accuracy.ts.bak src/lib/vote-accuracy.ts` 改回去：

1. 平票时不除以并列的个数：把 `r ** s) / k;` 改成 `r ** s);`。Expected：`Tests  4 failed | 4 passed (8)`（「one sample, or two with a random tie-break, …」、「rises towards 1 when p > q, …」、「the initial readouts at p = 0.3, q = 0.2, N = 10」、「when the wrong answer is more likely, the limit is 0」）。
2. 只出现一次的答案不算进并列：把 `(top === 1 ? s : 0)` 改成 `0`。Expected：`Tests  3 failed | 5 passed (8)`（「one sample, or two with a random tie-break, …」、「rises towards 1 when p > q, …」、「the initial readouts …」）。
3. $p = q$ 时没有单独处理：删掉 `  if (Math.abs(p - q) < 1e-12) return 0.5;` 这一行。Expected：`Tests  1 failed | 7 passed (8)`（「rises towards 1 when p > q, falls towards 0 when p < q, and sits near 1/2 when p = q」）。

恢复后 `cmp /tmp/vote-accuracy.ts.bak src/lib/vote-accuracy.ts` 没有输出，再跑一次，`Tests  8 passed (8)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 `MlpBackpropStepper` 那一条前面（也就是 Task 1 加的 `CotPanel` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `VoteExplorer`（self-consistency）：Explorable，拖动正确答案的概率 p、最常见错误答案的概率 q 和采样数 N；画图的是 `VoteCurves`（`p`、`q`、`n`），横轴 N（1 到 40）、纵轴准确率，主色线是多数投票的准确率（其余 1 − p − q 的概率各给一个只出现一次的答案，平票随机挑），虚线是 pass@1 = p，点线是 pass@N；下面的读数是当前 N 的三个准确率和 N → ∞ 时投票的极限。都是精确计算，数据和几何在 `src/lib/vote-accuracy.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `vtx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  64 passed (64)`、`Tests  440 passed (440)`；pytest `230 passed`；`39 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`473 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/vote-accuracy.ts src/components/viz/VoteExplorer.tsx tests/unit/vote-accuracy.test.tsx src/styles/viz.css README.md
git commit -m "feat: VoteExplorer for the exact majority-vote accuracy as N grows, against pass@1 and pass@N"
```


---

### Task 4: self-consistency 知识点（投票和 `F2R` 的纯 Python 解法 + 页面 + E2E），从 chain-of-thought 指过来

**推荐模型：** standard（内容完整，照抄；有解法、pytest、`pythonpath`、一个缩写和两边的 `related`）

**Files:**
- Create: `solutions/reasoning/self_consistency.py`、`solutions/reasoning/test_self_consistency.py`、`tests/e2e/self-consistency.spec.ts`、`src/content/topics/reasoning/self-consistency.mdx`
- Modify: `pytest.ini`、`src/data/glossary.ts`（`GPQA`）、`src/content/topics/reasoning/chain-of-thought.mdx`（`related`）、`README.md`

**Interfaces:**
- Consumes：Task 3 的 `VoteExplorer`（`@/components/viz/VoteExplorer`，`client:visible`）；`Callout`；`AnnotatedCode`（`src="reasoning/self_consistency.py" region="main"`）；5a 的 `rlvr.is_equiv(pred, gold)`（把 0.5、1/2、`\frac{1}{2}` 判成等价）。
- Produces：
  - `self_consistency.py`：`group_answers(answers)`（返回 `[代表答案, 下标列表]` 的列表，按第一次出现排序，`None` 跳过）；`majority_vote(answers)`；`weighted_vote(answers, weights)`；`f2r(sample, max_samples=64)`（`sample` 是无参函数，返回 `(答案, 用掉的条数)`）；`pass_at_n(p, n)`（`@hl:cover`）；`vote_accuracy(p, q, n)`（`@hl:vote`）。
  - 页面 `/reasoning/self-consistency/`，标题「Self-consistency 与投票聚合」，章节是 直觉 / 图示 / 推导 / 手撕。
  - 5 道题：`sc-what`（概念）、`sc-when`（开放）、`sc-f2r-calc`（计算）、`sc-compare`（对比）、`sc-impl`（手撕）。
  - 论文 9 篇。`related: [chain-of-thought]`；chain-of-thought 变成 `[self-consistency]`。
  - glossary：新的 `GPQA`（没有 topic）。Task 6、8 的页面指向本页。

- [ ] **Step 1: `pytest.ini` 加 `pythonpath`**

`pytest.ini`：

原文：

```ini
addopts = -q
```

改成：

```ini
addopts = -q
# reasoning 的解法从 alignment-rl 导入 rlvr、prm_orm：单独跑 solutions/reasoning 时也找得到
pythonpath = solutions/alignment-rl
```

Run: `npm run test:py`
Expected：`230 passed`（只多了一个搜索路径，个数不变）。

- [ ] **Step 2: 写失败的 pytest**

`solutions/reasoning/test_self_consistency.py`（新建；`solutions/reasoning/` 目录也是新的）：

```python
import itertools
import random

import pytest

from self_consistency import f2r, group_answers, majority_vote, pass_at_n, vote_accuracy, weighted_vote


def sampler(p, q, rng):
    """每次以概率 p 给正确答案 42、以概率 q 给同一个错误答案 41，其余每次给一个没出现过的答案。"""
    fresh = itertools.count(1000)

    def sample():
        u = rng.random()
        if u < p:
            return "42"
        if u < p + q:
            return "41"
        return str(next(fresh))

    return sample


def test_group_answers_merges_equivalent_forms_in_order_of_first_appearance():
    groups = group_answers(["0.5", r"\frac{1}{2}", "2", None, "1/2"])
    assert groups == [["0.5", [0, 1, 4]], ["2", [2]]]
    assert group_answers([None, None]) == []


def test_majority_vote_counts_equivalent_answers_together_and_breaks_ties_by_first_appearance():
    assert majority_vote(["2", "0.5", r"\dfrac{1}{2}", "2", "1/2"]) == "0.5"
    assert majority_vote(["5", "3", "4", "4", "3"]) == "3"  # 3 和 4 都是 2 票，3 先出现
    assert majority_vote(["4", "3", "3", "4"]) == "4"
    assert majority_vote([None, "7"]) == "7"
    assert majority_vote([None]) is None


def test_weighted_vote_adds_weights_per_answer_and_can_overrule_the_majority():
    answers = ["3", "3", "4"]
    assert weighted_vote(answers, [0.1, 0.2, 0.9]) == "4"
    assert weighted_vote(answers, [1.0, 1.0, 1.0]) == majority_vote(answers)
    assert weighted_vote(["0.5", "1/2", "2"], [0.3, 0.3, 0.5]) == "0.5"  # 0.5 那组合计 0.6


def test_f2r_stops_at_the_first_repeat():
    seq = iter(["1", "2", "3", "2", "1"])
    assert f2r(lambda: next(seq)) == ("2", 4)
    seq = iter(["0.5", "7", r"\frac{1}{2}"])
    assert f2r(lambda: next(seq)) == (r"\frac{1}{2}", 3)
    seq = iter([None, None, "8", "8"])
    assert f2r(lambda: next(seq)) == ("8", 4)  # 没取到答案的两条不算重复
    seq = iter(["1", "2", "3"])
    assert f2r(lambda: next(seq), max_samples=3) == ("1", 3)  # 到上限还没重复：退回多数投票


def test_f2r_matches_the_exact_formula():
    p, q, trials = 0.3, 0.2, 5000
    rng = random.Random(0)
    runs = [f2r(sampler(p, q, rng)) for _ in range(trials)]
    a = p / (p + q)
    acc = sum(ans == "42" for ans, _ in runs) / trials
    mean_n = sum(n for _, n in runs) / trials
    assert a * a * (3 - 2 * a) == pytest.approx(0.648)
    assert (2 + 2 * a * (1 - a)) / (p + q) == pytest.approx(4.96)
    assert acc == pytest.approx(0.648, abs=0.02)
    assert mean_n == pytest.approx(4.96, abs=0.15)


def test_vote_accuracy_small_cases_and_where_it_goes():
    assert vote_accuracy(0.3, 0.2, 1) == pytest.approx(0.3)
    assert vote_accuracy(0.3, 0.2, 2) == pytest.approx(0.3)  # 两票不同时随机挑，和只采 1 条一样
    assert vote_accuracy(0.3, 0.2, 3) == pytest.approx(0.351)
    up = [vote_accuracy(0.3, 0.2, n) for n in (5, 10, 20, 40)]
    assert up == sorted(up) and up[-1] == pytest.approx(0.8155, abs=1e-4)
    down = [vote_accuracy(0.3, 0.4, n) for n in (10, 20, 40)]
    assert down == sorted(down, reverse=True) and down[-1] == pytest.approx(0.2242, abs=1e-4)
    assert vote_accuracy(0.3, 0.3, 40) == pytest.approx(0.5)


def test_vote_accuracy_matches_monte_carlo_with_first_seen_ties():
    # 精确公式里平票随机挑，majority_vote 里先出现的赢；各次采样独立同分布时两者的准确率一样
    p, q, n, trials = 0.3, 0.2, 10, 5000
    rng = random.Random(1)
    hits = 0
    for _ in range(trials):
        sample = sampler(p, q, rng)
        hits += majority_vote([sample() for _ in range(n)]) == "42"
    assert vote_accuracy(p, q, n) == pytest.approx(0.6576, abs=1e-4)
    assert hits / trials == pytest.approx(vote_accuracy(p, q, n), abs=0.02)


def test_pass_at_n_is_the_ceiling_with_a_perfect_verifier():
    assert pass_at_n(0.3, 1) == pytest.approx(0.3)
    assert pass_at_n(0.3, 10) == pytest.approx(1 - 0.7**10)
    for n in (3, 10, 40):
        assert vote_accuracy(0.3, 0.2, n) <= pass_at_n(0.3, n)
```

- [ ] **Step 3: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_self_consistency.py` 收集失败，`ModuleNotFoundError: No module named 'self_consistency'`。

- [ ] **Step 4: 实现**

`solutions/reasoning/self_consistency.py`（新建）：

```python
"""self-consistency 的投票：等价答案归并、多数投票、加权投票、F2R 的停止规则，以及按 (p, q, N) 精确计算投票准确率（纯 Python）。"""

from math import comb

from rlvr import is_equiv


# @region:main
def group_answers(answers):
    # @step:1 归并：rlvr 的 is_equiv 判为等价的答案（0.5 和 \frac{1}{2}）算同一组，组按第一次出现的顺序排
    groups = []  # 每组是 [代表答案, 出现的下标]
    for i, a in enumerate(answers):
        if a is None:  # 没取到答案的采样不投票
            continue
        for g in groups:
            if is_equiv(a, g[0]):
                g[1].append(i)
                break
        else:
            groups.append([a, [i]])
    return groups


def majority_vote(answers):
    # @step:2 多数投票：票数最多的组；平票时先出现的赢
    groups = group_answers(answers)
    if not groups:
        return None
    # 💡 max 遇到并列时返回第一个，组又是按第一次出现排的，所以「先出现的赢」不用另写
    return max(groups, key=lambda g: len(g[1]))[0]


def weighted_vote(answers, weights):
    # @step:3 加权投票：每条的权重（RM 分数、置信度）按组加起来，取合计最大的组
    groups = group_answers(answers)
    if not groups:
        return None
    return max(groups, key=lambda g: sum(weights[i] for i in g[1]))[0]


def f2r(sample, max_samples=64):
    # @step:4 F2R：一条一条采，某个答案第二次出现就停，返回它和用掉的条数
    seen = []
    for t in range(1, max_samples + 1):
        a = sample()
        if a is not None and any(b is not None and is_equiv(a, b) for b in seen):
            return a, t
        seen.append(a)
    # ⚠️ 答案很分散时可能一直不重复，要有上限；到上限时退回对已有样本做多数投票
    return majority_vote(seen), max_samples


def pass_at_n(p, n):
    # @step:5 对照：N 条里至少一条对的概率，有完美验证器时能拿到的上限
    return 1 - (1 - p) ** n  # @hl:cover


def vote_accuracy(p, q, n):
    # @step:6 精确的投票准确率：正确答案的概率 p，同一个错误答案的概率 q，其余每次都是只出现一次的答案
    r = 1 - p - q
    acc = 0.0
    for c in range(1, n + 1):
        for w in range(n - c + 1):
            s = n - c - w
            top = max(c, w, 1 if s > 0 else 0)
            if c < top:
                continue
            # 💡 k 个答案并列第一时随机挑，挑中正确答案的概率是 1/k；各次采样独立同分布时，这和「先出现的赢」准确率一样
            k = 1 + (w == top) + (s if top == 1 else 0)
            acc += comb(n, c) * comb(n - c, w) * p**c * q**w * r**s / k  # @hl:vote
    return acc
# @endregion
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`238 passed`（新的 8 个；两个蒙特卡洛测试各 5000 次，合计不到 1 秒）。

Run: `npm run test:py -- solutions/reasoning`
Expected：`8 passed`（单独跑也找得到 `rlvr`，这就是 Step 1 的作用）。

- [ ] **Step 6: 确认测试抓得住典型的错误**

改之前 `cp solutions/reasoning/self_consistency.py /tmp/self_consistency.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `npm run test:py -- solutions/reasoning/test_self_consistency.py`，看完 `cp /tmp/self_consistency.py.bak solutions/reasoning/self_consistency.py` 改回去：

1. 平票时后出现的赢：把 `return max(groups, key=lambda g: len(g[1]))[0]` 改成 `return max(reversed(groups), key=lambda g: len(g[1]))[0]`。Expected：`2 failed, 6 passed`（`test_majority_vote_counts_equivalent_answers_together_and_breaks_ties_by_first_appearance`、`test_f2r_stops_at_the_first_repeat`）。
2. `F2R` 不等重复、第一条就停：把 `if a is not None and any(b is not None and is_equiv(a, b) for b in seen):` 改成 `if a is not None:`。Expected：`2 failed, 6 passed`（`test_f2r_stops_at_the_first_repeat`、`test_f2r_matches_the_exact_formula`）。
3. 平票时不除以并列的个数：把 `* r**s / k  # @hl:vote` 改成 `* r**s  # @hl:vote`。Expected：`2 failed, 6 passed`（`test_vote_accuracy_small_cases_and_where_it_goes`、`test_vote_accuracy_matches_monte_carlo_with_first_seen_ties`）。
4. 不归并等价的写法：把 `if is_equiv(a, g[0]):` 改成 `if a == g[0]:`。Expected：`3 failed, 5 passed`（`test_group_answers_merges_equivalent_forms_in_order_of_first_appearance`、`test_majority_vote_counts_equivalent_answers_together_and_breaks_ties_by_first_appearance`、`test_weighted_vote_adds_weights_per_answer_and_can_overrule_the_majority`）。

恢复后 `cmp /tmp/self_consistency.py.bak solutions/reasoning/self_consistency.py` 没有输出，再跑一次，`8 passed`。结果对不上时先清掉 `__pycache__`（见 Global Constraints 的「Python」一条）。

- [ ] **Step 7: 写失败的 E2E**

`tests/e2e/self-consistency.spec.ts`（新建）：

```ts
import { expect, test } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/self-consistency/';
const CODE = 'figure.ac';

test('the vote explorer: voting climbs when the right answer is the mode and sinks when a wrong one is', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：p = 0.30、q = 0.20、N = 10
  await expect(fig.locator('.vtx')).toHaveAttribute('data-q', '0.20');
  await expect(v('vote')).toHaveText('0.658');
  await expect(v('pass1')).toHaveText('0.300');
  await expect(v('cover')).toHaveText('0.972');
  await expect(v('limit')).toHaveText('1');

  const q = fig.getByRole('slider', { name: 'q（错误）', exact: true });
  await q.focus();
  await q.press('End'); // q = 0.40 > p：错误答案是众数
  await expect(q).toHaveAttribute('aria-valuetext', '0.40');
  await expect(v('vote')).toHaveText('0.353');
  await expect(v('cover')).toHaveText('0.972'); // pass@N 只取决于 p
  await expect(v('limit')).toHaveText('0');
  const n = fig.getByRole('slider', { name: 'N', exact: true });
  await n.focus();
  await n.press('End'); // N = 40
  await expect(v('vote')).toHaveText('0.224');
  await expect(fig.locator('[data-vtx="limit"]')).toContainText('错误答案是众数');

  await q.focus();
  await q.press('Home'); // q = 0：没有集中的错误答案
  await expect(v('limit')).toHaveText('1');
  await expect(v('vote')).toHaveText('1.000');
  expect(errors).toEqual([]);
});

test('the two linked lines of the code light up the vote curve and the pass@N curve with their readouts', async ({ page }, info) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  const code = page.locator(CODE);
  for (const [k, text] of [['vote', 'acc += comb(n, c)'], ['cover', 'return 1 - (1 - p) ** n']] as const) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(1);
    await expect(line, k).toContainText(text);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), info.project.name === 'mobile');
    await expect(fig.locator(`svg [data-hl="${k}"][data-hl-on]`), k).toHaveCount(1);
    await expect(fig.locator(`.vtx__row[data-hl="${k}"][data-hl-on]`), k).toHaveCount(1);
    await expect(page.locator('[data-hl-on]'), k).toHaveCount(3);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/self_consistency.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def group_answers(answers):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 第 1 步之前的 def 一行也是一段
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「RLVR：可验证奖励的 RL」那一页');
});

test('the vote curve keeps the accent colour and the reference lines stay secondary in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  expect(await fig.locator('.vtx__vote .vtx__curve').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--accent'));
  expect(await fig.locator('.vtx__cover .vtx__curve').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--text-2'));
  expect(await fig.locator('.vtx__pass1').evaluate((el) => getComputedStyle(el).stroke)).toBe(await tokenColor(page, '--text-2'));
  expect(await fig.locator('[data-v="vote"]').evaluate((el) => getComputedStyle(el).color)).toBe(await tokenColor(page, '--accent'));
});

test('the explorer and its legend fit on desktop and mobile', async ({ page }) => {
  await page.goto(URL);
  const fig = await hydrate(page, 'figure.viz-explorable');
  await expect(fig.locator('.vtx__legend text')).toHaveText(['多数投票', 'pass@N', 'pass@1']);
  await expect(fig.getByRole('slider')).toHaveCount(3);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/self-consistency.spec.ts`
Expected：`39 page(s) built`；`10 failed`（页面还不存在，5 个测试在两个项目上都失败）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 8: 写页面**

`src/content/topics/reasoning/self-consistency.mdx`（新建）：

````mdx
---
title: Self-consistency 与投票聚合
module: reasoning
order: 2
summary: 采样多条推理、对最终答案投票：不要验证器也不要训练，选中的是答案分布的众数；正确答案比最常见的错误答案更可能出现时越投越准，反过来就越投越错
keyPoints:
  - self-consistency（2203.11171）：温度采样 $N$ 条 CoT，对最终答案多数投票，相当于把推理路径边缘化掉；`PaLM` 540B 在 GSM8K 上从贪心 CoT 的 56.5% 升到 40 条投票的 74.4%
  - 投票选中的是答案分布的众数：正确答案的概率 $p$ 大于最常见错误答案的概率 $q$ 时，$N\to\infty$ 准确率趋于 1；$p<q$ 时趋于 0。pass@N 只取决于 $p$，它和投票的差距是一个好的验证器能补回来的部分
  - 计票前要先把等价的答案归并（0.5 和 $\frac12$ 是同一个答案）；自由格式的输出没法直接比，Universal Self-Consistency（2311.17311）让 LLM 自己挑最一致的回答
  - 加权投票按置信度给每条加权或过滤：DeepConf（2508.15260）在 `GPT-OSS-120B`、AIME 2025 上用 512 条达到 99.9%，同样 512 条的普通投票是 97.0%
stats:
  - { value: "56.5 → 74.4", label: "2203.11171：540B 参数的模型在 GSM8K 上贪心 CoT 和 40 条 self-consistency 的准确率（%）" }
  - { value: "0.658", label: "本页模型 p = 0.3、q = 0.2 时 10 条多数投票的准确率（只采 1 条是 0.3）" }
  - { value: "0.224", label: "本页模型 p = 0.3、q = 0.4 时 40 条多数投票的准确率：错误答案是众数，越投越错" }
questions:
  - id: sc-what
    type: 概念
    q: self-consistency 怎么做？为什么说它在「边缘化推理路径」？
    a: |
      做法（2203.11171）：同一道题用温度采样生成 $N$ 条 CoT，从每条里取出最终答案，票数最多的答案就是输出。不需要验证器，也不需要训练。

      贪心解码只走一条推理路径 $r$，输出这条路径的答案。self-consistency 想要的是对所有推理路径求和以后最可能的答案：

      $$
      \hat a = \arg\max_a \sum_r P(r, a \mid x)
      $$

      $N$ 条采样里答案 $a$ 出现的比例，就是对这个和的蒙特卡洛估计。不同的推理路径常常殊途同归，错误的路径则各错各的，所以正确答案更容易成为最多票。

      原论文里，`PaLM` 540B 在 GSM8K 上贪心 CoT 是 56.5%，40 条采样投票是 74.4%（10 次运行的平均），提高了 17.9 个百分点。

      前提是答案能比较：要先从回答里取出最终答案，再把等价的写法归并。自由格式的输出（摘要、代码）没有可以逐字比较的答案，Universal Self-Consistency（2311.17311）把所有回答交给 LLM，让它挑出和其他回答最一致的一条；论文报告它在数学题上和普通投票相当，在代码上不运行代码也和按执行结果投票相当。
  - id: sc-when
    type: 开放
    q: 投票什么时候有用，什么时候反而有害？在推理模型上，按置信度加权的投票为什么常常不比普通投票好？
    a: |
      **条件。** 投票对，当且仅当正确答案是出现最多的答案。记正确答案的概率为 $p$，最常见的错误答案的概率为 $q$，各次采样独立时：$p>q$ 则 $N\to\infty$ 时准确率趋于 1；$p<q$ 则趋于 0。投票放大的是答案分布的众数，不是正确率。

      **窗口内的实证（都要带上作者的限定）：**

      - **小模型的难题上投票有害**：2608.11403 在 GPQA Diamond 上发现，多数投票降低了小的指令模型在大多数题上的单题准确率（`Qwen2.5-7B` 是 56.6% 的题，`Llama-3-8B` 是 65.7%）。用 token 熵当门控也没用：在平均 602 个 token 的链上取平均，熵主要反映流畅度。作者自己说明，新的结论只基于一个模型，第二个模型的预注册复现没能完成评测；论文是单作者。
      - **推理让错误答案更集中**：2609.32035 固定权重、只切换推理模式，在 5 个 benchmark、74,944 个样本上发现，推理让两个独立的错误答案相同的概率变大，10 组数据集层面的比较全部如此（$p = 0.00098$）。这正是 $q$ 变大。在 8 个模型、280 种方法、数据集和模型的组合上，经作者自己的校正后，没有一种加权投票胜过普通多数投票；加权投票在 98.5% 的题上和多数投票选的一样。这也是单作者的论文。
      - **同一个模型的多次采样不是独立证据**：2610.23213 发现，单个推理模型的错误在重复采样之间、不同推理深度之间、模型的自我评估里都相关。

      所以，加权投票用的置信度信号和投票本身来自同一个模型：模型自信地错时，权重帮不上忙。

      回答时可以总结：先在验证集上看答案分布，正确答案是不是众数；$q$ 大的任务（推理模型、难题、小模型）上投票可能有害，这时需要外部的验证信号，而不是更多票。
  - id: sc-f2r-calc
    type: 计算
    q: 按本页「图示」一节的模型，$p = 0.3$、$q = 0.2$。`F2R`（一条一条采，某个答案第二次出现就停并返回它）答对的概率是多少？平均要采几条？和多数投票比呢？
    a: |
      在这个模型里，只出现一次的答案永远不会重复，所以停下来时重复的要么是正确答案，要么是那个错误答案。只看这两种「有效」样本，正确的比例是

      $$
      a = \frac{p}{p+q} = 0.6
      $$

      谁先出现两次谁赢：顺序是「对对」「对错对」「错对对」时答对，

      $$
      a^2 + 2a^2(1-a) = a^2(3-2a) = 0.648
      $$

      有效样本要 2 条（概率 $a^2+(1-a)^2 = 0.52$）或 3 条（概率 $2a(1-a) = 0.48$），平均 2.48 条；每条有效样本平均要采 $1/(p+q) = 2$ 次，所以平均共采 $2.48 \times 2 = 4.96$ 条。

      对照图里的曲线：5 条多数投票只有 0.486，10 条是 0.658。`F2R` 用 5 条左右，接近 10 条投票的准确率，因为它跳过了那些只出现一次、不可能赢的答案。这个优势依赖「错误答案很分散」：$q$ 大于 $p$ 时 $a<0.5$，`F2R` 同样很快停在错误答案上。

      2612.08857 在 15 个 benchmark、8 个模型（4B 到 120B，4 个模型族）上报告，`F2R` 平均采 2.64 条就停，拿回多数投票相对 pass@1 的增益的 79.5%，成本是多数投票的 4%；同样给 3 条的多数投票只拿回 48%。推广成「某个答案第 $m$ 次出现时停」，$m = 5$ 时和 64 票的多数投票打平，只用 11% 的采样。同样是省采样，`MARS`（2606.12935）在中途查看各条轨迹的当前答案，领先足够安全时就停，在 3 个推理模型、3 个竞赛数学 benchmark 上比 self-consistency 少用 25%–47% 的 token。
  - id: sc-compare
    type: 对比
    q: 对照本页「图示」一节，$p$ 保持 0.30，把 $q$ 从 0.20 调到 0.40，投票的曲线怎么变？pass@N 的曲线变不变？这说明了什么？
    a: |
      - **$q = 0.20$（$p > q$）**：投票曲线从 $N = 1$ 的 0.300 一路上升，$N = 10$ 是 0.658，$N = 40$ 是 0.816，极限是 1。
      - **$q = 0.40$（$p < q$）**：曲线先略升，在 $N = 6$ 达到 0.372，之后一路下降，$N = 40$ 只有 0.224，极限是 0。先升是因为 $N$ 小时错误答案还没有攒够票，正确答案有时能靠平票赢；$N$ 大了以后，出现最多的稳定是那个错误答案。
      - **pass@N 的点线两次一样**：它只取决于 $p$，$N = 10$ 时都是 0.972。

      pass@N 是「$N$ 条里至少一条对」，也就是有一个完美验证器能挑出来时的上限；投票曲线和它之间的距离，是投票没利用上的那部分。$q$ 变大时这段距离越拉越大：同样的采样，靠投票选不出来，要靠验证器。
  - id: sc-impl
    type: 手撕
    q: 实现 self-consistency 的多数投票和加权投票：等价的答案怎么归并？平票怎么处理？再实现 `F2R` 的停止规则。
    a: |
      完整代码和测试见本页「手撕」一节。核心是先归并、再计票：

      ```python
      for g in groups:
          if is_equiv(a, g[0]):   # 0.5 和 \frac{1}{2} 算同一组
              g[1].append(i)
              break
      else:
          groups.append([a, [i]])
      return max(groups, key=lambda g: len(g[1]))[0]
      ```

      要点：

      - **不能直接比字符串**：「0.5」「1/2」「\frac{1}{2}」是同一个答案。这里复用「RLVR：可验证奖励的 RL」那一页的 `is_equiv`，规则漏判的写法（如 $\sqrt{4}$ 和 2）照样会分到两组。
      - **没取到答案的采样不投票**，否则「没有答案」可能成为最多票。
      - **平票**：组按第一次出现的顺序排，`max` 遇到并列返回第一个，所以先出现的赢。各次采样独立同分布时，这和随机挑一个的准确率一样。
      - **加权投票**：每组的权重加起来再取最大，权重全相等时退化成多数投票。2612.23018 把 self-consistency 和 Best-of-N 看成同一个 Boltzmann 加权投票族的特例；直观地看，权重取 $e^{s_i/\tau}$（$s_i$ 是分数）时，$\tau$ 很大则权重都差不多，就是多数投票，$\tau$ 趋于 0 则分数最高的那条说了算，就是 Best-of-N。
      - **`F2R` 要有上限**：答案很分散时可能一直不重复，到上限时退回多数投票。
related: [chain-of-thought]
papers:
  - { title: "Self-Consistency Improves Chain of Thought Reasoning in Language Models", arxiv: "2203.11171", year: 2022 }
  - { title: "Universal Self-Consistency for Large Language Model Generation", arxiv: "2311.17311", year: 2023 }
  - { title: "Deep Think with Confidence", arxiv: "2508.15260", year: 2025 }
  - { title: "MARS: Margin-Adversarial Risk-controlled Stopping for Parallel LLM Test-time Scaling", arxiv: "2606.12935", year: 2026 }
  - { title: "When Self-Consistency Backfires: Majority Vote Hurts the Majority of Hard Science Problems for Small LLMs", arxiv: "2608.11403", year: 2026 }
  - { title: "Reasoning Concentrates Errors, and Self-Consistency Never Notices", arxiv: "2609.32035", year: 2026 }
  - { title: "Not All Test-Time Compute Is Evidence: Model-Specific Bias in LLM Reasoning", arxiv: "2610.23213", year: 2026 }
  - { title: "First-to-Repeat Sampling (F2R): Adaptive Majority Voting at a Fraction of the Cost", arxiv: "2612.08857", year: 2026 }
  - { title: "Pareto Frontier of LLM Test-Time Compute: Adaptive Rollouts and Voting Under Token Budgets", arxiv: "2612.23018", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import VoteExplorer from '@/components/viz/VoteExplorer';

## 直觉

同一道数学题让模型用温度采样做 10 次，每次写一条推理、给一个答案。对的推理路径各不相同，但常常落到同一个答案上；错的推理各错各的，答案也比较分散。于是数一数哪个答案出现得最多，往往比只看一条贪心解码的推理更可靠。这就是 self-consistency：采样多条，对最终答案投票。

它不需要验证器，也不需要训练，代价是 $N$ 倍的采样。但它有一个前提：出现最多的答案得是对的。

<mark>投票放大的是答案分布的众数，不是正确率：正确答案比最常见的错误答案更可能出现时，越投越准；反过来，越投越错。</mark>

## 图示

<VoteExplorer client:visible />

电脑上把鼠标移到投票曲线或它的读数上（手机上点一下），曲线、读数和下面代码里累加准确率的一行一起高亮；pass@N 的点线和代码里 `pass_at_n` 的一行也一样。

示意：模型是假设的。每次采样独立地以概率 $p$ 给正确答案、以概率 $q$ 给同一个错误答案，其余的概率每次给一个只出现一次的答案；平票时随机挑。曲线由本页「推导」一节的公式精确算出，不是论文里的实测曲线。真实模型的错误答案不止一种，各次采样也不独立（见面试追问）。

## 推导

**多数投票。** $N$ 条采样的最终答案是 $a_1, \dots, a_N$，输出票数最多的答案：

$$
\hat a = \arg\max_a \sum_{i=1}^N \mathbb{1}[a_i = a]
$$

**精确的准确率。** 在图里的模型中，$N$ 条里正确答案 $c$ 票、那个错误答案 $w$ 票，其余 $s = N - c - w$ 票各是一个只出现一次的答案，记 $r = 1 - p - q$。这个结果的概率是多项分布：

$$
P(c, w) = \frac{N!}{c!\,w!\,s!}\,p^c q^w r^s
$$

正确答案的票数 $c$ 要不少于 $w$，也不少于 1（只出现一次的答案各有 1 票）。并列第一的答案有 $k$ 个时随机挑，挑中正确答案的概率是 $1/k$。对所有 $(c, w)$ 求和就是投票的准确率。$N = 1$ 和 $N = 2$ 时它都等于 $p$：两票不同时随机挑一个，和只采一条一样。

**$N$ 很大时。** 由大数定律，$c/N \to p$、$w/N \to q$。$p > q$ 时正确答案最终稳定地票数最多，准确率趋于 1；$p < q$ 时趋于 0；$p = q$ 时趋于 1/2。

**对照 pass@N。** $N$ 条里至少一条对的概率是

$$
\text{pass@}N = 1 - (1 - p)^N
$$

它只取决于 $p$，是一个完美验证器能挑出来时的上限。投票不看对错，只看票数，所以总是不超过 pass@N。

**加权投票。** 给每条一个权重 $w_i$（reward model 的分数、模型的置信度），按答案把权重加起来：

$$
\hat a = \arg\max_a \sum_{i=1}^N w_i\,\mathbb{1}[a_i = a]
$$

权重全相等就是多数投票。DeepConf（2508.15260）用模型生成时的 token 置信度给轨迹加权，或者过滤掉低置信度的轨迹：在 `GPT-OSS-120B`、AIME 2025 上，512 条加权投票达到 99.9%，同样 512 条的普通投票是 97.0%，只采 1 条是 91.8%；在线模式下边生成边提前停掉低置信度的轨迹，生成的 token 最多少 84.7%。

<Callout type="warn">
上面的极限都假设各次采样独立。同一个模型的多次采样错误相关，推理模型的错误答案也更集中（$q$ 更大），这时多采样、按模型自己的置信度加权都可能没用，甚至有害，见面试追问。
</Callout>

## 手撕

下面实现等价答案的归并、多数投票（平票时先出现的赢）、加权投票、`F2R` 的停止规则，以及图里用的精确投票准确率，都是纯 Python。归并复用「RLVR：可验证奖励的 RL」那一页的 `is_equiv`。测试检查：0.5、$\frac12$、1/2 归成一组；平票时先出现的赢；`F2R` 在第一次重复时停，到上限时退回多数投票；`F2R` 和多数投票的蒙特卡洛模拟分别和精确公式一致（0.648 和 4.96 条、0.6576）。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="reasoning/self_consistency.py" region="main" />
````

- [ ] **Step 9: 登记缩写**

`src/data/glossary.ts`，在 `AIME` 那一条后面（也就是 Task 2 加的 `CoT` 那一条前面）加一条：

原文：

```ts
    { term: 'AIME', full: 'American Invitational Mathematics Examination', zh: '美国数学邀请赛', desc: '美国的高中数学竞赛，答案都是 0 到 999 的整数；常用某一年的 30 道题（如 AIME 2024）评测数学推理。' },
```

改成：

```ts
    { term: 'AIME', full: 'American Invitational Mathematics Examination', zh: '美国数学邀请赛', desc: '美国的高中数学竞赛，答案都是 0 到 999 的整数；常用某一年的 30 道题（如 AIME 2024）评测数学推理。' },
    { term: 'GPQA', full: 'Graduate-Level Google-Proof Q&A', zh: '研究生水平的防搜索问答', desc: '生物、物理、化学的研究生水平多项选择题，用搜索引擎也很难查到答案；常用其中最难的 198 道（GPQA Diamond）评测推理。' },
```

- [ ] **Step 10: chain-of-thought 的反向链接**

`src/content/topics/reasoning/chain-of-thought.mdx`：

原文：

```mdx
related: []
```

改成：

```mdx
related: [self-consistency]
```

- [ ] **Step 11: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/self-consistency.spec.ts tests/e2e/chain-of-thought.spec.ts`
Expected：`40 page(s) built`；`22 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 12: README**

`README.md`，联动 key 清单（Task 2 加的 chain-of-thought 那一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
self-consistency 的 `vote`、`cover`（可调图里的投票曲线和 pass@N 曲线、曲线上的点、读数的一行，以及 `self_consistency.py` 里 `vote_accuracy` 累加准确率的一行和 `pass_at_n` 的 return 一行）；mlp-backprop 的计算图节点
```

同一个文件，「手撕代码」一节，pytest 那一段的最后加一句：

原文：

```markdown
重名会盖掉真正的模块。
```

改成：

```markdown
重名会盖掉真正的模块。`pytest.ini` 的 `pythonpath` 把 `solutions/alignment-rl` 也放进 `sys.path`：reasoning 的解法从那里导入 `rlvr`、`prm_orm`，单独跑 `npm run test:py -- solutions/reasoning` 也找得到。
```

同一段，现有解法的清单，在 `coding/mlp_backprop.py` 那一条前面（也就是 5d 的 `reward_hacking.py` 那一条后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`reasoning/self_consistency.py`（等价答案的归并、多数投票、加权投票、F2R 的停止规则和精确的投票准确率，纯 Python；从 `rlvr` 导入 `is_equiv`，测试用蒙特卡洛核对精确公式）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 13: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  440 passed (440)`（本任务不加单元测试）；pytest `238 passed`；`40 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`485 passed`、`11 skipped`（本页的 spec 10 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 53、对比 28、计算 29、开放 25、手撕 23，共 158 题。

- [ ] **Step 14: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/reasoning/self-consistency/`：
- 1280 宽：可调图在框里居中（最宽 460px）。初始 $p = 0.30$、$q = 0.20$、$N = 10$：读数是投票 0.658、pass@1 0.300、pass@N 0.972、极限 1。主色实线（投票）在点线（pass@N）下面、虚线（pass@1）上面；图例三项在横轴下面，不和刻度重叠。
- 把 `q（错误）` 拖到 0.40：投票曲线先升后降，$N = 10$ 时 0.353，极限 0，读数写「（p < q，错误答案是众数）」。把 `N` 拖到 1：投票、pass@1、pass@N 三个读数一样。
- 鼠标移到「手撕」里带琥珀色竖线的行：`acc += …` 让投票曲线和它的读数高亮，`pass_at_n` 的 return 一行让 pass@N 曲线和它的读数高亮；没被点中的变淡。
- `sc-compare` 的题干以「对照本页「图示」一节，」开头，下面有「↑ 回看图示对比」。推导一节的公式没有被截断。
- 390 宽：可调图缩到屏幕宽度内，三个滑块都能拖；展开所有答案，页面没有横向滚动；代码块在自己的框里横向滚动。
- 暗色主题：曲线、点和高亮都看得清，参照线比投票曲线淡。
- `GPQA` 第一次出现时有虚下划线（没有「详解」链接）。页面底部「相关知识点」有 chain-of-thought，chain-of-thought 底部也链回本页。coding 模块页（`/coding/`）里列出了本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 15: 提交**

```bash
git add pytest.ini solutions/reasoning/self_consistency.py solutions/reasoning/test_self_consistency.py tests/e2e/self-consistency.spec.ts src/content/topics/reasoning/self-consistency.mdx src/data/glossary.ts src/content/topics/reasoning/chain-of-thought.mdx README.md
git commit -m "feat: self-consistency topic with voting, F2R and exact vote-accuracy solutions, tests and E2E; link it from chain-of-thought"
```


---

### Task 5: test-time-scaling 的图（`TtsPanel`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄）

**Files:**
- Create: `src/lib/tts-panels.ts`、`src/components/viz/TtsPanel.tsx`、`tests/unit/tts-panels.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Board`、`Block`（同 Task 1）。本任务不改它们。
- Produces：
  - `src/lib/tts-panels.ts`：类型 `TtsKind = 'seq' | 'par' | 'search'`；`BUDGET = 12`、`WIDTH = 3`、`DEPTH = 4`、`SEARCH_SCORES`（4 层 × 3 个候选的验证器分）、`REVISE_ROW = 6`；`keptCol(row)`；`ttNodes(kind)` 返回 `{ row, col, pruned, score? }[]`；`criticalPath(kind)`（12 / 4 / 4）、`verifierCalls(kind)`（0 / 3 / 12）；几何 `TT`、`ttX(col)`、`ttY(row)`、`answerRow(kind)`、`finishY(kind)`、`ttH(kind)`（每种面板自己的高度）、`TT_SPAN`。
  - 组件：默认导出 `TtsPanel({ kind })`（外层 `div.tts[data-kind]`；每一步是 `g.tts__node`，留下的加 `tts__node--kept`，里面的 `Block` 类是 `tts__step`、`tts__step--kept`（主色）或 `tts__step--pruned`（虚线）；候选的分是 `text.tts__score[data-hl="verify"]`；顺序面板的 `text.tts__note`「回头修改」；并行面板的 `Block.tts__agg`（主色、`hl="verify"`、「投票或挑一条」）；出答案的虚线 `g.tts__finish[data-hl="path"]`；读数 `p.tts__row[data-hl="path" | "verify"]` 里的 `b[data-v="path"]`、`b[data-v="verify"]`）。
  - Task 6 的页面和 E2E 用到这些类名、`data-v` 和 `data-hl`。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/tts-panels.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import TtsPanel from '../../src/components/viz/TtsPanel';
import { BUDGET, criticalPath, DEPTH, finishY, keptCol, SEARCH_SCORES, TT, TT_SPAN, ttH, ttNodes, ttX, ttY, verifierCalls } from '../../src/lib/tts-panels';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('tts-panels data', () => {
  it('all three spend the same 12 steps', () => {
    for (const k of ['seq', 'par', 'search'] as const) expect(ttNodes(k)).toHaveLength(BUDGET);
    expect(DEPTH).toBe(4);
    expect(new Set(ttNodes('seq').map((n) => n.row)).size).toBe(12);
    expect(new Set(ttNodes('par').map((n) => n.row)).size).toBe(4);
  });
  it('the critical path is 12 steps for one long trajectory and 4 for parallel chains or a 4-level search', () => {
    expect([criticalPath('seq'), criticalPath('par'), criticalPath('search')]).toEqual([12, 4, 4]);
    expect([verifierCalls('seq'), verifierCalls('par'), verifierCalls('search')]).toEqual([0, 3, 12]);
  });
  it('the search keeps the best-scored candidate at every level and prunes the other two', () => {
    expect([0, 1, 2, 3].map(keptCol)).toEqual([1, 2, 1, 0]);
    const nodes = ttNodes('search');
    expect(nodes.filter((n) => !n.pruned).map((n) => n.score)).toEqual([0.8, 0.9, 0.85, 0.9]);
    expect(nodes.filter((n) => n.pruned)).toHaveLength(8);
    for (const row of SEARCH_SCORES) expect(row).toHaveLength(3);
  });
  it('rows, the answer box and the finish line fit in the board', () => {
    expect(ttX(2) + TT.NODE_W).toBe(TT.X0 + TT_SPAN);
    expect(TT.X0 + TT_SPAN).toBeLessThan(TT.W);
    expect(ttY(0)).toBeGreaterThan(TT.Q_H);
    expect(finishY('par')).toBe(finishY('search'));
    expect(finishY('seq')).toBeGreaterThan(ttY(12));
    for (const k of ['seq', 'par', 'search'] as const) expect(finishY(k) + 10).toBeLessThanOrEqual(ttH(k));
    expect(ttH('seq')).toBeGreaterThan(ttH('par'));
  });
});

describe('TtsPanel', () => {
  it('sequential: one column of 12 steps with a revision marker and no verifier', () => {
    const out = renderToStaticMarkup(<TtsPanel kind="seq" />);
    expect(out).toContain('<div class="tts" data-tts="seq">');
    expect(count(out, /class="viz-block viz-tone-muted tts__step"/g)).toBe(12);
    expect(out).toContain('>回头修改</text>');
    expect(out).toContain('<g class="tts__finish" data-hl="path">');
    expect(out).toContain('>第 12 步出答案</text>');
    expect(out.split('</svg>')[0]).not.toContain('data-hl="verify"'); // 图里没有验证器，只有读数的一行
    expect(out).toContain('<p class="tts__row" data-hl="path">关键路径：<b data-v="path">12</b> 步</p>');
    expect(out).toContain('<p class="tts__row" data-hl="verify">验证器打分：<b data-v="verify">0</b> 次</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('parallel: three chains of four steps and one box that votes or picks', () => {
    const out = renderToStaticMarkup(<TtsPanel kind="par" />);
    expect(count(out, /class="viz-block viz-tone-muted tts__step"/g)).toBe(12);
    expect(out).toContain('class="viz-block viz-tone-accent tts__agg" data-hl="verify"');
    expect(out).toContain('>投票或挑一条</text>');
    expect(out).toContain('>第 4 步出答案</text>');
    expect(out).toContain('<b data-v="verify">3</b> 次（Best-of-N；投票时 0 次）</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('search: four levels of three scored candidates, one kept per level', () => {
    const out = renderToStaticMarkup(<TtsPanel kind="search" />);
    expect(count(out, /class="viz-block viz-tone-accent tts__step tts__step--kept"/g)).toBe(4);
    expect(count(out, /class="viz-block viz-tone-muted tts__step tts__step--pruned"/g)).toBe(8);
    expect(count(out, /stroke-dasharray="4 3"/g)).toBe(8);
    expect(count(out, /class="tts__score" data-hl="verify"/g)).toBe(12);
    expect(out).toContain('>.85</text>');
    expect(out).toContain('<b data-v="path">4</b> 步，每层等一次打分</p>');
    expect(out).toContain('<b data-v="verify">12</b> 次</p>');
    expect(out).not.toContain('<!-- -->');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/tts-panels.test.tsx`
Expected：FAIL，`tts-panels.test.tsx` 加载失败，找不到 `../../src/lib/tts-panels`（和 `../../src/components/viz/TtsPanel`）。

- [ ] **Step 3: 实现数据和几何**

`src/lib/tts-panels.ts`（新建）：

```ts
/**
 * test-time-scaling「图示」：同样花 12 步推理，三种花法。纵向是时间，一行是一步。
 * 顺序：一条轨迹走 12 步（中途回头检查、修改）；并行：3 条轨迹各 4 步，最后投票或挑一条；
 * 搜索：每一层生成 3 个候选步骤，验证器打分，只保留最高的一个往下走，共 4 层。
 * 示意：步数、分数都是假设的，只用来比较关键路径的长短和验证器的用量。
 */

export type TtsKind = 'seq' | 'par' | 'search';

/** 三种花法共用的预算：12 步 */
export const BUDGET = 12;
/** 并行的轨迹数，也是搜索每一层的候选数 */
export const WIDTH = 3;
/** 并行和搜索的深度：12 / 3 = 4 */
export const DEPTH = BUDGET / WIDTH;

/** 搜索时验证器给每一层 3 个候选的分（示意），每层保留最高的一个 */
export const SEARCH_SCORES = [
  [0.6, 0.8, 0.3],
  [0.7, 0.4, 0.9],
  [0.5, 0.85, 0.2],
  [0.9, 0.6, 0.4],
];
/** 顺序扩展回头检查、修改的那一步（从 0 起） */
export const REVISE_ROW = 6;

export interface TtsNode {
  row: number;
  col: number;
  /** 搜索时被剪掉的候选 */
  pruned: boolean;
  /** 搜索时验证器的分 */
  score?: number;
}

/** 每一层保留的候选（分最高的） */
export const keptCol = (row: number): number => SEARCH_SCORES[row].indexOf(Math.max(...SEARCH_SCORES[row]));

/** 三种花法各自的 12 个步骤 */
export function ttNodes(kind: TtsKind): TtsNode[] {
  if (kind === 'seq') return Array.from({ length: BUDGET }, (_, row) => ({ row, col: 1, pruned: false }));
  const nodes: TtsNode[] = [];
  for (let row = 0; row < DEPTH; row++)
    for (let col = 0; col < WIDTH; col++)
      nodes.push(kind === 'par' ? { row, col, pruned: false } : { row, col, pruned: col !== keptCol(row), score: SEARCH_SCORES[row][col] });
  return nodes;
}

/** 关键路径：从题目到答案要串行走几步（决定延迟） */
export const criticalPath = (kind: TtsKind): number => (kind === 'seq' ? BUDGET : DEPTH);

/** 验证器打分的次数：顺序不用；并行用 Best-of-N 挑时给每条轨迹打一次分（投票时为 0）；搜索给每个候选打一次分 */
export const verifierCalls = (kind: TtsKind): number => (kind === 'seq' ? 0 : kind === 'par' ? WIDTH : BUDGET);

/** 几何（SVG 坐标，y 向下）：最上面是题目，下面一行一步，再下面是答案（并行是投票框），最后是「出答案」的虚线 */
export const TT = {
  W: 150,
  X0: 16,
  NODE_W: 30,
  NODE_H: 10,
  COL_GAP: 14,
  ROW_GAP: 5,
  Q_H: 14,
  TOP: 22,
} as const;
export const ttX = (col: number): number => TT.X0 + col * (TT.NODE_W + TT.COL_GAP);
export const ttY = (row: number): number => TT.TOP + row * (TT.NODE_H + TT.ROW_GAP);
/** 答案框（并行是投票框）所在的行：所有步骤之后的下一行 */
export const answerRow = (kind: TtsKind): number => criticalPath(kind);
/** 出答案的时刻：答案框下面 6 个单位 */
export const finishY = (kind: TtsKind): number => ttY(answerRow(kind)) + TT.NODE_H + 2 + 6;
/** 每个面板的高：到「出答案」的虚线和它下面的文字为止。宽和比例尺相同，所以三个面板里一行的高度一样 */
export const ttH = (kind: TtsKind): number => finishY(kind) + 16;
/** 三列方块的总宽 */
export const TT_SPAN = WIDTH * TT.NODE_W + (WIDTH - 1) * TT.COL_GAP;
```

- [ ] **Step 4: 实现组件**

`src/components/viz/TtsPanel.tsx`（新建）：

```tsx
import { answerRow, BUDGET, criticalPath, DEPTH, finishY, keptCol, REVISE_ROW, TT, TT_SPAN, ttH, ttNodes, ttX, ttY, verifierCalls, WIDTH, type TtsKind } from '../../lib/tts-panels';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: TtsKind;
}

const LABEL: Record<TtsKind, string> = {
  seq: `顺序：一条轨迹走 ${BUDGET} 步，第 ${REVISE_ROW + 1} 步起回头检查、修改，第 ${BUDGET} 步出答案，不用验证器`,
  par: `并行：${WIDTH} 条轨迹各走 ${DEPTH} 步，最后投票或用验证器挑一条，第 ${DEPTH} 步出答案`,
  search: `搜索：每一层 ${WIDTH} 个候选步骤，验证器打分后只保留最高的一个，共 ${DEPTH} 层，第 ${DEPTH} 步出答案，打分 ${BUDGET} 次`,
};

const fmtScore = (s: number) => s.toFixed(2).replace(/^0/, '').replace(/0$/, '');

/**
 * test-time-scaling 页 Compare 面板（静态）：纵向是时间，一行是一步。最上面是题目，最下面的虚线是出答案的时刻。
 * 联动 key：path（出答案的虚线、读数的第一行和维度表的「关键路径」一列）；verify（搜索时候选里的分、并行的聚合框、读数的第二行和「要不要验证器」一列）。
 */
export default function TtsPanel({ kind }: Props) {
  const nodes = ttNodes(kind);
  const cx = (col: number) => ttX(col) + TT.NODE_W / 2;
  const bottom = (row: number) => ttY(row) + TT.NODE_H;
  const aRow = answerRow(kind);
  const edges: { x1: number; y1: number; x2: number; y2: number }[] = [];
  const cols = kind === 'seq' ? [1] : [0, 1, 2];
  for (const c of cols) edges.push({ x1: TT.X0 + TT_SPAN / 2, y1: TT.Q_H, x2: cx(c), y2: ttY(0) });
  if (kind === 'seq') {
    for (let r = 1; r < BUDGET; r++) edges.push({ x1: cx(1), y1: bottom(r - 1), x2: cx(1), y2: ttY(r) });
  } else if (kind === 'par') {
    for (const c of cols) for (let r = 1; r < DEPTH; r++) edges.push({ x1: cx(c), y1: bottom(r - 1), x2: cx(c), y2: ttY(r) });
  } else {
    for (let r = 1; r < DEPTH; r++) for (const c of cols) edges.push({ x1: cx(keptCol(r - 1)), y1: bottom(r - 1), x2: cx(c), y2: ttY(r) });
  }
  const lastCols = kind === 'seq' ? [1] : kind === 'par' ? cols : [keptCol(DEPTH - 1)];
  for (const c of lastCols) edges.push({ x1: cx(c), y1: bottom(aRow - 1), x2: kind === 'par' ? cx(c) : TT.X0 + TT_SPAN / 2, y2: ttY(aRow) });
  const fy = finishY(kind);
  return (
    <div className="tts" data-tts={kind}>
      <Board width={TT.W} height={ttH(kind)} label={LABEL[kind]} framed={false}>
        <Block x={TT.X0} y={0} w={TT_SPAN} h={TT.Q_H} label="题目" className="tts__q" />
        {edges.map((e, i) => (
          <line key={i} className="tts__edge" x1={e.x1} y1={e.y1} x2={e.x2} y2={e.y2} />
        ))}
        {nodes.map((n) => {
          const kept = kind === 'search' && !n.pruned;
          const cls = kind !== 'search' ? 'tts__step' : kept ? 'tts__step tts__step--kept' : 'tts__step tts__step--pruned';
          return (
            <g key={`${n.row}-${n.col}`} className={kept ? 'tts__node tts__node--kept' : 'tts__node'}>
              <Block x={ttX(n.col)} y={ttY(n.row)} w={TT.NODE_W} h={TT.NODE_H} tone={kept ? 'accent' : 'muted'} dashed={n.pruned} className={cls} />
              {n.score !== undefined && (
                <text className="tts__score" data-hl="verify" x={cx(n.col)} y={ttY(n.row) + TT.NODE_H / 2} textAnchor="middle" dominantBaseline="central">
                  {fmtScore(n.score)}
                </text>
              )}
            </g>
          );
        })}
        {kind === 'seq' && (
          <text className="tts__note" x={ttX(1) + TT.NODE_W + 6} y={ttY(REVISE_ROW) + TT.NODE_H / 2} dominantBaseline="central">
            回头修改
          </text>
        )}
        {kind === 'par' ? (
          <Block x={TT.X0} y={ttY(aRow)} w={TT_SPAN} h={TT.NODE_H + 2} tone="accent" hl="verify" label="投票或挑一条" className="tts__agg" />
        ) : (
          <Block x={TT.X0} y={ttY(aRow)} w={TT_SPAN} h={TT.NODE_H + 2} label="答案" className="tts__ans" />
        )}
        <g className="tts__finish" data-hl="path">
          <line className="tts__finishline" x1={0} y1={fy} x2={TT.W} y2={fy} />
          <text className="tts__finishlabel" x={TT.W / 2} y={fy + 9} textAnchor="middle">
            {`第 ${criticalPath(kind)} 步出答案`}
          </text>
        </g>
      </Board>
      <div className="tts__read mono">
        <p className="tts__row" data-hl="path">
          {'关键路径：'}
          <b data-v="path">{String(criticalPath(kind))}</b>
          {kind === 'seq' ? ' 步' : kind === 'par' ? ' 步，再聚合一次' : ' 步，每层等一次打分'}
        </p>
        <p className="tts__row" data-hl="verify">
          {'验证器打分：'}
          <b data-v="verify">{String(verifierCalls(kind))}</b>
          {kind === 'par' ? ' 次（Best-of-N；投票时 0 次）' : ' 次'}
        </p>
      </div>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/tts-panels.test.tsx`
Expected：`Tests  7 passed (7)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）。`.tts__node--kept .tts__score` 是写在主色方块上的分，所以用 `--on-accent`，和 `Block` 的通用规则是同一个组合：

```css
/* ---------- TtsPanel（test-time-scaling 的「图示」：同样 12 步，顺序、并行、搜索三种花法） ---------- */
.tts .viz-svg { max-width: 200px; margin: 6px auto 8px; }
.tts__edge { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .tts__q .viz-block__label, .viz-svg .tts__ans .viz-block__label, .viz-svg .tts__agg .viz-block__label { font-size: 9.5px; }
.viz-svg .tts__score { font-size: 8.5px; fill: var(--text-2); }
.viz-svg .tts__node--kept .tts__score { fill: var(--on-accent); font-weight: 600; }
.viz-svg .tts__note { font-size: 9px; fill: var(--text-2); }
.tts__finishline { stroke: var(--accent); stroke-width: 1.2; stroke-dasharray: 4 3; }
.viz-svg .tts__finishlabel { font-size: 9.5px; fill: var(--accent); font-weight: 600; }
.tts__read { margin: 0; font-size: 0.78rem; line-height: 1.7; }
.tts__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.tts__read b { color: var(--accent); }
.tts__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
@media (max-width: 600px) {
  .tts .viz-svg { max-width: 180px; }
}
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

改之前 `cp src/lib/tts-panels.ts /tmp/tts-panels.ts.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/tts-panels.test.tsx`，看完 `cp /tmp/tts-panels.ts.bak src/lib/tts-panels.ts` 改回去：

1. 把搜索的关键路径算成整个预算：把 `(kind === 'seq' ? BUDGET : DEPTH)` 改成 `(kind === 'par' ? DEPTH : BUDGET)`。Expected：`Tests  3 failed | 4 passed (7)`（「the critical path is 12 steps for one long trajectory and 4 for …」、「rows, the answer box and the finish line fit in the board」、「search: four levels of three scored candidates, one kept per level」）。
2. 每层留下分最低的候选：把 `indexOf(Math.max(...SEARCH_SCORES[row]))` 改成 `indexOf(Math.min(...SEARCH_SCORES[row]))`。Expected：`Tests  1 failed | 6 passed (7)`（「the search keeps the best-scored candidate at every level and prunes the other two」）。

恢复后 `cmp /tmp/tts-panels.ts.bak src/lib/tts-panels.ts` 没有输出，再跑一次，`Tests  7 passed (7)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 `MlpBackpropStepper` 那一条前面（也就是 Task 3 加的 `VoteExplorer` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `TtsPanel`（test-time-scaling 的 Compare 面板，静态）：`<TtsPanel kind="seq|par|search" />`，同样 12 步推理的三种花法，纵向是时间、一行一步：顺序是一列 12 步（第 7 步起回头修改），并行是 3 列各 4 步、最后一个「投票或挑一条」的框，搜索是 4 层、每层 3 个带验证器分数的候选，只保留最高的一个（其余虚线框）；最下面的虚线是出答案的时刻，读数是关键路径和验证器打分的次数。数据和几何在 `src/lib/tts-panels.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `tts__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  65 passed (65)`、`Tests  447 passed (447)`；pytest `238 passed`；`40 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`485 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/tts-panels.ts src/components/viz/TtsPanel.tsx tests/unit/tts-panels.test.tsx src/styles/viz.css README.md
git commit -m "feat: TtsPanel for spending the same 12 steps sequentially, in parallel or on a verifier-guided search"
```


---

### Task 6: test-time-scaling 知识点（按难度分配预算的纯 Python 解法 + 页面 + E2E），从 chain-of-thought 和 self-consistency 指过来

**推荐模型：** standard（内容完整，照抄；有解法、pytest 和三边的 `related`）

**Files:**
- Create: `solutions/reasoning/test_time_scaling.py`、`solutions/reasoning/test_test_time_scaling.py`、`tests/e2e/test-time-scaling.spec.ts`、`src/content/topics/reasoning/test-time-scaling.mdx`
- Modify: `src/content/topics/reasoning/chain-of-thought.mdx`、`src/content/topics/reasoning/self-consistency.mdx`（`related`）、`README.md`

**Interfaces:**
- Consumes：Task 5 的 `TtsPanel`（`@/components/viz/TtsPanel`，静态）；`Compare`、`ComparePanel`、`Callout`、`AnnotatedCode`（`src="reasoning/test_time_scaling.py" region="main"`）。
- Produces：
  - `test_time_scaling.py`：`coverage(ps, ns)`（期望答对的题数）、`allocate_budget(ps, budget)`（返回每道题的采样数）。没有 `@hl`。
  - 页面 `/reasoning/test-time-scaling/`，标题「Test-time compute scaling：顺序、并行与搜索」，章节是 直觉 / 图示 / 推导 / 手撕。
  - 6 道题：`tts-three-ways`（概念）、`tts-compute-optimal`（开放）、`tts-coverage-calc`（计算）、`tts-compare`（对比）、`tts-limits`（开放）、`tts-impl`（手撕）。
  - 论文 12 篇（2610.28294 只在 `tts-limits` 里提一句，也列进 papers）。`related: [chain-of-thought, self-consistency]`；chain-of-thought 变成 `[self-consistency, test-time-scaling]`，self-consistency 变成 `[chain-of-thought, test-time-scaling]`。
  - `tts-three-ways` 的答案指向「Self-consistency 与投票聚合」；推导一节 compute-optimal 一段的最后指向「PRM vs ORM」「Chain-of-Thought：为什么一步一步想有用」，Task 8 在这句里再加 bon-beam-mcts。

- [ ] **Step 1: 写失败的 pytest**

`solutions/reasoning/test_test_time_scaling.py`（新建）：

```python
import itertools
import random

import pytest

from test_time_scaling import allocate_budget, coverage


def brute_force(ps, budget):
    """枚举所有把 budget 个样本分给各题的方法，返回 coverage 最大的值。"""
    best = 0.0
    for ns in itertools.product(range(budget + 1), repeat=len(ps)):
        if sum(ns) == budget:
            best = max(best, coverage(ps, ns))
    return best


def test_coverage_is_the_expected_number_of_problems_solved():
    assert coverage([0.9, 0.1], [1, 1]) == pytest.approx(1.0)
    assert coverage([0.9, 0.1], [2, 8]) == pytest.approx(0.99 + 1 - 0.9**8)
    assert coverage([0.5], [0]) == 0


def test_greedy_matches_brute_force():
    rng = random.Random(0)
    for _ in range(30):
        ps = [round(rng.random(), 2) for _ in range(3)]
        budget = rng.randint(1, 8)
        ns = allocate_budget(ps, budget)
        assert sum(ns) == budget
        assert coverage(ps, ns) == pytest.approx(brute_force(ps, budget))


def test_uniform_allocation_is_not_optimal():
    ps, budget = [0.9, 0.1], 10
    assert allocate_budget(ps, budget) == [2, 8]
    assert coverage(ps, [2, 8]) == pytest.approx(1.5595, abs=1e-4)
    assert coverage(ps, [5, 5]) == pytest.approx(1.4095, abs=1e-4)
    assert brute_force(ps, budget) == pytest.approx(coverage(ps, [2, 8]))


def test_hopeless_and_certain_problems_get_almost_nothing():
    ns = allocate_budget([0.0, 1.0, 0.3], 6)
    assert ns[0] == 0  # 怎么采都不会对
    assert ns[1] == 1  # 一条就够
    assert ns == [0, 1, 5]
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_test_time_scaling.py` 收集失败，`ModuleNotFoundError: No module named 'test_time_scaling'`。

- [ ] **Step 3: 实现**

`solutions/reasoning/test_time_scaling.py`（新建）：

```python
"""按难度分配采样预算：有一个完美验证器（任一条对就算对）时，把有限的采样分给多道题，让期望答对的题数最多（纯 Python）。"""


# @region:main
def coverage(ps, ns):
    # ps[i]：第 i 道题单次采样答对的概率；ns[i]：给它几次采样
    # @step:1 期望答对的题数：每道题至少一条对的概率加起来（除以题数就是平均 pass@n）
    return sum(1 - (1 - p) ** n for p, n in zip(ps, ns))


def allocate_budget(ps, budget):
    # @step:2 贪心：每次把下一个样本给边际增益最大的题。已经给了 n 次时，再给一次多出来的是 (1 − p)^n · p
    ns = [0] * len(ps)
    for _ in range(budget):
        gains = [(1 - p) ** n * p for p, n in zip(ps, ns)]
        i = max(range(len(ps)), key=lambda j: gains[j])
        ns[i] += 1
    # 💡 为什么贪心是最优的：每道题的增益随 n 单调变小（1 − (1 − p)^n 是 n 的凹函数），各题又互不影响，所以每一步取最大的增益不会错过更好的分法
    # ⚠️ 真实场景里 p 不知道，要先估计（例如用验证器给少量采样打分）；估错了，贪心就把预算给错题
    return ns
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`242 passed`（新的 4 个）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

改之前 `cp solutions/reasoning/test_time_scaling.py /tmp/test_time_scaling.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `npm run test:py -- solutions/reasoning/test_test_time_scaling.py`，看完 `cp /tmp/test_time_scaling.py.bak solutions/reasoning/test_time_scaling.py` 改回去：

1. 边际增益漏了「这一次答对」的概率：把 `gains = [(1 - p) ** n * p for` 改成 `gains = [(1 - p) ** n for`。Expected：`3 failed, 1 passed`（`test_greedy_matches_brute_force`、`test_uniform_allocation_is_not_optimal`、`test_hopeless_and_certain_problems_get_almost_nothing`）。
2. 增益直接用 $p$：把 `gains = [(1 - p) ** n * p for p, n in zip(ps, ns)]` 改成 `gains = [p for p, n in zip(ps, ns)]`。Expected：`3 failed, 1 passed`（同上三个）。

恢复后 `cmp /tmp/test_time_scaling.py.bak solutions/reasoning/test_time_scaling.py` 没有输出，再跑一次，`4 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/test-time-scaling.spec.ts`（新建）：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/test-time-scaling/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('the same 12 steps: one long column, three short chains, or a pruned 4-level search', async ({ page }, info) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['顺序', '并行', '搜索']);
  for (const name of ['顺序', '并行', '搜索']) await expect(panel(page, name).locator('.tts__step')).toHaveCount(12);
  await expect(panel(page, '顺序').locator('.tts__finishlabel')).toHaveText('第 12 步出答案');
  await expect(panel(page, '并行').locator('.tts__finishlabel')).toHaveText('第 4 步出答案');
  await expect(panel(page, '并行').locator('.tts__agg .viz-block__label')).toHaveText('投票或挑一条');
  const search = panel(page, '搜索');
  await expect(search.locator('.tts__step--kept')).toHaveCount(4);
  await expect(search.locator('.tts__step--pruned')).toHaveCount(8);
  await expect(search.locator('.tts__node--kept .tts__score')).toHaveText(['.8', '.9', '.85', '.9']);
  await expect(page.locator('.cmp__panels [data-v="path"]')).toHaveText(['12', '4', '4']);
  await expect(page.locator('.cmp__panels [data-v="verify"]')).toHaveText(['0', '3', '12']);
  // 电脑上三个面板并排，手机上上下堆叠
  const boxes = await Promise.all(['顺序', '并行', '搜索'].map(async (n) => (await panel(page, n).locator('.cmp__panel').boundingBox())!));
  if (info.project.name === 'mobile') {
    expect(boxes[1].y).toBeGreaterThan(boxes[0].y + boxes[0].height - 1);
    expect(boxes[2].y).toBeGreaterThan(boxes[1].y + boxes[1].height - 1);
  } else {
    expect(Math.abs(boxes[1].y - boxes[0].y)).toBeLessThan(1);
    expect(Math.abs(boxes[2].y - boxes[0].y)).toBeLessThan(1);
  }
});

test('pointing at the critical-path readout lights the three finish lines and the critical-path column', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, '顺序').locator('.tts__row[data-hl="path"]'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels [data-hl="path"][data-hl-on]')).toHaveCount(6);
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(6);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('关键路径');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveCount(3);
});

test('pointing at the aggregation box lights every place a verifier is used', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, '并行').locator('.tts__agg'), info.project.name === 'mobile');
  // 搜索的 12 个分 + 并行的聚合框 + 三个面板的第二行读数
  await expect(page.locator('.cmp__panels [data-hl="verify"][data-hl-on]')).toHaveCount(16);
  await expect(page.locator('.cmp__panels [data-hl-on]')).toHaveCount(16);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('要不要验证器');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['不要', '看怎么聚合', '每一层都要']);
});

test('the code is the hand-written allocation solution, and the page points to its neighbours', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/test_time_scaling.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def coverage(ps, ns):');
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const t of ['「Self-consistency 与投票聚合」那一页', '「Chain-of-Thought：为什么一步一步想有用」那一页', '「PRM vs ORM」那一页'])
    await expect(page.locator('.article')).toContainText(t);
});

test('kept candidates and the finish lines keep the accent colour in dark mode, and the figures fit', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const search = panel(page, '搜索');
  expect(await search.locator('.tts__step--kept .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await search.locator('.tts__node--kept .tts__score').first().evaluate((el) => getComputedStyle(el).fill)).toBe(await tokenColor(page, '--on-accent'));
  expect(await search.locator('.tts__finishline').evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/test-time-scaling.spec.ts`
Expected：`40 page(s) built`；`10 failed`（页面还不存在，5 个测试在两个项目上都失败）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 写页面**

`src/content/topics/reasoning/test-time-scaling.mdx`（新建）：

````mdx
---
title: Test-time compute scaling：顺序、并行与搜索
module: reasoning
order: 3
summary: 不改权重、在推理时多花算力有三种花法：一条轨迹想得更长、采很多条再聚合、在部分前缀上用验证器剪枝。同样的算力，延迟和需要的验证器不同；最好的花法取决于题目难度，多花的算力也不是一直有用
keyPoints:
  - 三种花法：顺序（一条轨迹想得更长、回头修改）、并行（采多条完整回答再投票或挑选）、搜索（在部分前缀上用验证器打分、剪枝）；同样的算力，关键路径的长短和要不要验证器都不同
  - compute-optimal（2408.03314）：最好的花法取决于题目难度，按难度选花法比 Best-of-N 基线的效率高 4 倍以上；FLOPs 相等时，在小模型有一定成功率的题上，推理算力能胜过大 14 倍的模型，最难的题上不行
  - coverage（2407.21787）：采样数增加 4 个数量级，「至少一条对」的比例一直上升，常常近似对数线性；有自动验证器的任务能把它直接变成准确率，没有时投票和 reward model 挑选在几百条之后饱和
  - 没有外部反馈时，LLM 的自我修正常常无效甚至变差（2310.01798）；用外部的可靠验证器才有明显提升（2402.08115）
  - 公平比较要说清楚按什么记账：token、FLOPs 还是延迟；长 CoT 下 attention 和显存访问的代价可能超过参数计算（2506.05333）
stats:
  - { value: "4 倍以上", label: "2408.03314：按题目难度选花法，相对 Best-of-N 基线的推理算力效率" }
  - { value: "14 倍", label: "2408.03314：FLOPs 相等时，推理算力能胜过的更大模型（只在小模型有一定成功率的题上）" }
  - { value: "12 / 4 / 4", label: "本页例子里同样花 12 步，顺序、并行、搜索的关键路径（步）" }
questions:
  - id: tts-three-ways
    type: 概念
    q: 推理时多花算力有哪几种花法？各自的延迟和对验证器的需求有什么不同？
    a: |
      1. **顺序**：一条轨迹想得更长，或者写完以后回头检查、修改。不需要验证器，但每一步都要等上一步，关键路径就是全部步数。推理模型的长 CoT 属于这一类。
      2. **并行**：独立采多条完整的回答，再聚合。投票不需要验证器（见「Self-consistency 与投票聚合」那一页），Best-of-N 要用验证器或 reward model 给每条打分。各条可以同时生成，关键路径只是一条的长度。
      3. **搜索**：在部分前缀上展开，每一步（或每几步）用验证器给候选打分，剪掉差的、保留好的往下走，例如 PRM 引导的 beam search 和树搜索。关键路径和并行一样短，但每一层都要等打分，验证器的调用最多。

      2608.04001 把这三类形式化为在自回归模型隐含的前缀树上做有预算的推理：单轨迹的顺序扩展、叶子层面的扩展（采完整候选再归约）、前缀层面的扩展。作者强调三者的统计结构、算力需求和失败方式都不同，不能只用一个「预算」比较；评测时要把整个推理系统当作被测对象，算力怎么记账、不确定性怎么估计都要和协议一致。
  - id: tts-compute-optimal
    type: 开放
    q: 什么是 compute-optimal 的 test-time scaling？小模型加上推理算力，能胜过大模型吗？
    a: |
      **compute-optimal**（2408.03314）：给定推理预算，为每道题选让准确率最高的花法。论文在 `PaLM 2-S*` 上用 MATH 做实验，发现最好的花法取决于题目难度：

      - 难度用 2048 次采样的 pass@1 分成 5 档（也可以用验证器的打分来预测难度，不需要标准答案）。
      - 顺序修改和并行采样：简单题适合纯顺序修改，难题适合顺序和并行的某个比例。
      - beam search 和 Best-of-N：beam search 在难题和小预算上更好，Best-of-N 在简单题和大预算上更好；预算大时 beam search 的优势消失，论文认为原因之一是 PRM 被利用，搜出很短的一两步解答。
      - 按难度选花法，比 Best-of-N 基线的效率高 4 倍以上。

      **能不能胜过大模型**：同一篇在 FLOPs 相等的比较里发现，在小模型有一定成功率的题上，推理算力能胜过大 14 倍的模型；最难的题上，或者推理量很大时，把算力花在预训练更划算。其他工作：

      - 2408.00724：小模型加上先进的推理策略常常更划算；`Llemma-7B` 加上它提出的树搜索（`REBASE`），在 MATH 上胜过 `Llemma-34B`。
      - 2502.06703：最优的花法取决于 policy、PRM 和题目难度。用合适的花法，1B 模型在 MATH-500 上（$N = 512$）能超过 405B 模型（72.2% 对 71.4%），但在 AIME 2024 上不行（10.0% 对 23.3%）；3B 模型也能超过 405B 模型。
      - Kinetics（2506.05333）提醒：只数参数的 FLOPs 会高估小模型，长 CoT 下 attention 和显存访问占了大头；把这些代价算进去后（在 `Qwen3` 0.6B 到 32B 上），把算力先花在模型大小上更划算，分界大约在 14B。

      回答时可以总结：「小模型加推理算力」在中等难度、有好的验证器时成立；题太难、或者按真实的延迟和显存记账时，结论会反过来。
  - id: tts-coverage-calc
    type: 计算
    q: 两道题，模型单次答对的概率分别是 0.9 和 0.1，一共 10 次采样，有一个完美的验证器（任一条对就算对）。均匀分配时期望答对几道？怎样分配最好？
    a: |
      第 $i$ 道题给 $n_i$ 次采样，至少一条对的概率是 $1 - (1-p_i)^{n_i}$，期望答对的题数是两者之和。

      **均匀分配**（各 5 次）：

      $$
      (1 - 0.1^5) + (1 - 0.9^5) \approx 1.4095
      $$

      **按边际增益分配**：已经给了 $n$ 次时，再给一次多出来的是

      $$
      \Delta(n) = (1-p)^n\, p
      $$

      第一次给简单题（0.9 对 0.1），第二次给难题（0.09 对 0.1），之后两边的增益是 0.09 对 0.09，再往后简单题的增益掉到 0.009，剩下的都给难题。结果是 $n = (2, 8)$：

      $$
      (1 - 0.1^2) + (1 - 0.9^8) \approx 1.5595
      $$

      比均匀分配多答对约 0.15 道。简单题两次就够了（0.99），多给只是浪费；难题每多一次都有约 0.04 到 0.1 的增益。每道题的增益随 $n$ 单调变小，各题互不影响，所以这样一步一步贪心就是最优的，枚举所有分法也是 $(2, 8)$ 最好。

      真实场景里 $p_i$ 不知道，要先估计；单次答对概率是 0 的题，给多少次都没用，应该一次也不给。
  - id: tts-compare
    type: 对比
    q: 对照本页「图示」一节，同样花 12 步，三种花法的关键路径和验证器打分各是多少？搜索的关键路径和并行一样短，为什么不一定一样快？
    a: |
      - **顺序**：一列 12 步，第 7 步起回头修改，第 12 步才出答案；验证器打分 0 次。
      - **并行**：3 条轨迹各 4 步，最后投票或挑一条，第 4 步就出答案；投票时验证器打分 0 次，用 Best-of-N 挑时 3 次。
      - **搜索**：4 层、每层 3 个候选，验证器给每个候选打分，只保留分最高的一个往下走，另外 8 个被剪掉；第 4 步出答案，但验证器打分 12 次。

      搜索的关键路径也是 4 步，但每一层都要等 3 个候选打完分、选出最好的一个，下一层才能开始。并行的 3 条轨迹互不等待，可以一口气生成完；搜索每一层都要同步一次，再加上验证器本身的前向。所以关键路径的步数一样，搜索的实际延迟更长，用的算力也多了 12 次打分。
  - id: tts-limits
    type: 开放
    q: 推理算力为什么不能无限加？让模型自己检查、修改答案有用吗？
    a: |
      **没有好的验证器，多采样会饱和。** 2407.21787 发现 coverage 随采样数一直上升，但投票和 reward model 挑选在几百条之后就不再提升：答案在候选里，只是挑不出来。2502.12118 从理论上说明，预算固定时，用验证信号的方法（RL、带验证器的搜索）胜过不用验证信号、只模仿好轨迹的方法（例如在搜索轨迹上做 SFT），前提是基础模型的输出分布足够「异质」；差距随回答长度 $H$ 按 $\sqrt H$ 增长。这是一个存在性的结论。

      **自我修正常常无效。** 2310.01798 发现，没有外部反馈时，LLM 很难修正自己的推理，有时还会变差：`GPT-4` 在 GSM8K 上从 95.5% 修正一轮后降到 91.5%，两轮后 89.0%；此前报告的提升多半用了标准答案来决定什么时候停。2402.08115 在 24 点、图着色和 `STRIPS` 规划上用 `GPT-4` 测试，让模型自己批评时性能大幅下降，换成可靠的外部验证器才有明显提升。

      **同一个模型多花的算力不是独立证据**（窗口内，带作者的限定）：

      - 2610.23213：单个推理模型的错误在重复采样之间、不同推理深度之间、自我评估里都相关。它提出的 `DIA` 只在中间结果和最终答案不一致时，才请一组不同的模型独立作答再聚合：在 7 个 benchmark、2 个底座的 14 组设置里 12 组胜过完整的 CoT（MuSiQue 上 +7.00%），只在约 17% 的样本上触发，token 比多 agent 的基线最多少 47.2%。
      - 2608.18931：在 5 个开放式生成 benchmark（医学、法律、金融、闲聊、创意写作）上，候选池里最好的回答随算力稳定变好，但用最强的生成器时，reward model 的分和真实质量的相关只有 $\rho \approx 0.12$，挑选接近随机；树搜索因为多样性塌缩放大了这个问题，修改只在 5 个 benchmark 中的 1 个上有用。这是开放式任务的结论，数学和代码上不同。
      - 2610.28294（`ARR`）：检测到修改不再改变答案时，就把算力转去重新采样，在 5 个数学 benchmark 中的 3 个上和多数投票打平，关键路径上串行的步数最好时乘上 $1/2.4$。

      **公平比较。** 同样的「预算」按 token、FLOPs 还是延迟记账，结论可能不同：顺序扩展的 token 和并行一样多时延迟长得多；长 CoT 下 attention 和显存访问的代价可能超过参数计算（2506.05333）。
  - id: tts-impl
    type: 手撕
    q: 已知每道题单次答对的概率，有一个完美验证器，怎样把有限的采样分给这些题，让期望答对的题数最多？实现它，并说明为什么贪心是最优的。
    a: |
      完整代码和测试见本页「手撕」一节。核心是每次把下一个样本给边际增益最大的题：

      ```python
      for _ in range(budget):
          gains = [(1 - p) ** n * p for p, n in zip(ps, ns)]
          i = max(range(len(ps)), key=lambda j: gains[j])
          ns[i] += 1
      ```

      为什么贪心是最优的：目标 $\sum_i [1 - (1-p_i)^{n_i}]$ 对各题可分，每道题的增益 $(1-p_i)^{n}p_i$ 随 $n$ 单调变小。任何一种分法，把一次采样从增益小的地方挪到增益大的地方都不会变差，所以每一步取当前最大的增益，最后得到的就是最优分法。测试用穷举核对。

      容易写错的地方：增益是「再多一次」的增益 $(1-p)^n p$，不是 $p$ 本身，否则预算全给最简单的题；单次答对概率是 0 的题增益永远是 0，不会分到采样。真实场景里 $p_i$ 要估计，这就是 2408.03314 按难度分配的思路。
related: [chain-of-thought, self-consistency]
papers:
  - { title: "Large Language Models Cannot Self-Correct Reasoning Yet", arxiv: "2310.01798", year: 2023 }
  - { title: "On the Self-Verification Limitations of Large Language Models on Reasoning and Planning Tasks", arxiv: "2402.08115", year: 2024 }
  - { title: "Large Language Monkeys: Scaling Inference Compute with Repeated Sampling", arxiv: "2407.21787", year: 2024 }
  - { title: "Inference Scaling Laws: An Empirical Analysis of Compute-Optimal Inference for Problem-Solving with Language Models", arxiv: "2408.00724", year: 2024 }
  - { title: "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters", arxiv: "2408.03314", year: 2024 }
  - { title: "Can 1B LLM Surpass 405B LLM? Rethinking Compute-Optimal Test-Time Scaling", arxiv: "2502.06703", year: 2025 }
  - { title: "Scaling Test-Time Compute Without Verification or RL is Suboptimal", arxiv: "2502.12118", year: 2025 }
  - { title: "Kinetics: Rethinking Test-Time Scaling Laws", arxiv: "2506.05333", year: 2025 }
  - { title: "Test-Time Scaling in Reasoning LLMs: Inference Regimes, Evaluation, and Reproducibility", arxiv: "2608.04001", year: 2026 }
  - { title: "Test-Time Scaling in the Wild: Why Exploitation, Not Exploration, Is the Bottleneck", arxiv: "2608.18931", year: 2026 }
  - { title: "Not All Test-Time Compute Is Evidence: Model-Specific Bias in LLM Reasoning", arxiv: "2610.23213", year: 2026 }
  - { title: "Adaptive Replay Refinement: Allocating Test-Time Compute Between Revision and Resampling", arxiv: "2610.28294", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import TtsPanel from '@/components/viz/TtsPanel';

## 直觉

模型的权重训好以后，还可以在推理时多花算力来换准确率。花法有三种：

- **顺序**：让一条推理写得更长，写完再回头检查、修改。
- **并行**：独立采很多条完整的回答，投票，或者用验证器挑一条。
- **搜索**：一步一步往下写，每一步生成几个候选，用验证器打分，只保留好的往下走。

同样多的算力，三种花法的代价不一样：顺序最慢，因为每一步都要等上一步；并行最快，但只能在完整的回答之间挑；搜索能在半路剪掉错的前缀，但离不开一个可靠的验证器，每一层还要等打分。

<mark>推理算力怎么花，比花多少更要紧：最好的花法取决于题目难度和手里有没有好的验证器。</mark>

## 图示

<Compare
  label="同样 12 步推理的三种花法"
  legend={[
    { tone: 'accent', label: '搜索时保留的候选' },
    { tone: 'muted', label: '一步推理' },
  ]}
  legendNote="纵向是时间，一行是一步；虚线框是被剪掉的候选，框里的数是验证器的分；主色虚线是出答案的时刻"
  corner="花法"
  mobile="stack"
  columns={[
    { label: '算力花在哪' },
    { label: '要不要验证器', hl: 'verify' },
    { label: '关键路径', key: true, hl: 'path' },
    { label: '典型方法' },
    { label: '典型失败' },
  ]}
  rows={[
    { name: '顺序', cells: ['一条更长的轨迹', '不要', '$B$ 步', '长 CoT、修改', '越改越偏'] },
    { name: '并行', cells: ['多条完整回答', '看怎么聚合', '$B/N$ 步', '投票、Best-of-N', '挑不出对的'] },
    { name: '搜索', cells: ['部分前缀', '每一层都要', '$B/k$ 步 + 打分', 'beam、树搜索', '验证器被钻空子'] },
  ]}
>
  <ComparePanel name="顺序" note="一条轨迹想 12 步">
    <TtsPanel kind="seq" />
  </ComparePanel>
  <ComparePanel name="并行" note="3 条各 4 步" from="分成多条">
    <TtsPanel kind="par" />
  </ComparePanel>
  <ComparePanel name="搜索" note="每层 3 选 1" from="按步剪枝">
    <TtsPanel kind="search" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到读数的「关键路径」一行或出答案的虚线上（手机上点一下），三个面板的虚线、这一行读数和表格的「关键路径」一列一起高亮；移到搜索的分数或并行的「投票或挑一条」上，验证器用到的地方、第二行读数和「要不要验证器」一列一起高亮。

示意：三种花法都用 12 步（$B = 12$），并行是 $N = 3$ 条，搜索每层 $k = 3$ 个候选；步数和分数都是假设的，只用来比较关键路径和验证器的用量，不代表哪种花法更准。

  </Fragment>
</Compare>

## 推导

**coverage。** 单次采样答对的概率是 $p$ 时，$N$ 次里至少一条对的概率是

$$
\text{pass@}N = 1 - (1-p)^N
$$

这是有一个完美验证器时并行采样能拿到的上限。Large Language Monkeys（2407.21787）在多个任务和模型上发现，采样数增加 4 个数量级，coverage 一直上升，常常近似对数线性；在代码这类能跑测试的任务上，coverage 直接变成准确率：`DeepSeek-Coder-V2-Instruct` 在 `SWE-bench Lite` 上从 1 条的 15.9% 升到 250 条的 56%，超过当时单次采样的最好结果 43%。没有自动验证器时，投票和 reward model 挑选在几百条之后就饱和了。

**按难度分配。** 多道题共享一个预算 $B$ 时，第 $i$ 道题给 $n_i$ 次采样，期望答对的题数是

$$
\sum_i \big[1 - (1-p_i)^{n_i}\big]
$$

其中 $\sum_i n_i = B$。已经给了 $n$ 次时再给一次，多出来的是

$$
\Delta_i(n) = (1-p_i)^n\, p_i
$$

它随 $n$ 单调变小：简单题两三次就几乎稳了，难题每多一次都有增益，必然答错的题（$p_i = 0$）多少次都没用。所以每次把下一个样本给 $\Delta_i$ 最大的题，就是最优的分法（本页「手撕」一节实现并用穷举核对）。均匀分配一般不是最优的。

**compute-optimal。** 2408.03314 把这个思路推广到「选花法」：对每道题，在给定预算下选让准确率最高的策略（顺序修改和并行采样的比例、beam search 还是 Best-of-N 等），记作

$$
\theta^*(N, q) = \arg\max_\theta\, P_\theta(y = y^* \mid q, N)
$$

题目的难度事先不知道，论文用验证器给少量采样的打分来估计。结论是最好的花法随难度变化：简单题适合顺序修改，难题适合顺序和并行的某个比例；按难度选花法，比 Best-of-N 基线的效率高 4 倍以上。搜索怎样用 PRM 剪枝，见「PRM vs ORM」那一页的步级打分；每一步要算多少串行深度，见「Chain-of-Thought：为什么一步一步想有用」那一页。

<Callout type="warn">
「算力相等」要说清楚按什么记账。顺序扩展和并行采样的 token 一样多时，延迟可能差好几倍；只数参数的 FLOPs 又忽略了长上下文里 attention 和显存访问的代价（2506.05333）。比较不同花法时，至少要同时报告 token 数和延迟。
</Callout>

## 手撕

下面实现有一个完美验证器时的按难度分配：`coverage` 算期望答对的题数，`allocate_budget` 每次把下一个样本给边际增益最大的题，都是纯 Python。测试检查：在随机的三道题、预算 1 到 8 上，贪心和穷举的结果一致；单次答对概率 0.9 和 0.1、预算 10 时分成 $(2, 8)$，期望答对 1.5595 道，均匀分配只有 1.4095 道；必然答错的题分不到采样，必然答对的题只分到一次。

<AnnotatedCode src="reasoning/test_time_scaling.py" region="main" />
````

- [ ] **Step 8: chain-of-thought 和 self-consistency 的反向链接**

`src/content/topics/reasoning/chain-of-thought.mdx`：

原文：

```mdx
related: [self-consistency]
```

改成：

```mdx
related: [self-consistency, test-time-scaling]
```

`src/content/topics/reasoning/self-consistency.mdx`：

原文：

```mdx
related: [chain-of-thought]
```

改成：

```mdx
related: [chain-of-thought, test-time-scaling]
```

- [ ] **Step 9: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/test-time-scaling.spec.ts tests/e2e/chain-of-thought.spec.ts tests/e2e/self-consistency.spec.ts`
Expected：`41 page(s) built`；`32 passed`。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: README**

`README.md`，联动 key 清单（Task 4 加的 self-consistency 那一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
test-time-scaling 的 `path`（三个面板出答案的虚线、读数的第一行和表格的「关键路径」一列）、`verify`（搜索时候选里的分、并行的「投票或挑一条」、读数的第二行和表格的「要不要验证器」一列）；mlp-backprop 的计算图节点
```

同一个文件，现有解法的清单，在 `coding/mlp_backprop.py` 那一条前面（也就是 Task 4 加的 `reasoning/self_consistency.py` 那一条后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`reasoning/test_time_scaling.py`（有完美验证器时按难度分配采样预算的贪心，纯 Python；测试用穷举核对）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  447 passed (447)`（本任务不加单元测试）；pytest `242 passed`；`41 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`497 passed`、`11 skipped`（本页的 spec 10 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 54、对比 29、计算 30、开放 27、手撕 24，共 164 题。

- [ ] **Step 12: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/reasoning/test-time-scaling/`：
- 1280 宽：三个面板左右排，箭头写「分成多条」「按步剪枝」。顺序面板一列 12 步，第 7 步旁边写「回头修改」；并行面板 3 列各 4 步，下面一个主色的「投票或挑一条」框；搜索面板 4 层、每层 3 个带分的候选，每层分最高的一个是主色（分 .8、.9、.85、.9 写在主色方块上，看得清），其余是虚线框。三个面板最下面的虚线分别写「第 12 步出答案」「第 4 步出答案」「第 4 步出答案」。读数：关键路径 12 / 4 / 4，验证器打分 0 / 3（「Best-of-N；投票时 0 次」）/ 12。
- 维度表三行五列，「关键路径」一列是关键列；表格不出现横向滚动条。
- 鼠标移到读数的「关键路径」一行：三个面板的出答案虚线和表格的「关键路径」一列高亮；移到「投票或挑一条」：搜索的分、这个框、「验证器打分」一行和「要不要验证器」一列高亮。
- 推导一节的公式没有被截断；`Callout` 是警示样式。「手撕」的代码没有带琥珀色竖线的行（本页不和代码联动）。
- 390 宽：三个面板上下排，每个最宽 180px，面板下面没有大块空白；展开所有答案，页面没有横向滚动。
- 暗色主题：主色方块、虚线框和出答案的虚线都看得清。
- 页面底部「相关知识点」有 chain-of-thought 和 self-consistency，两页底部都链回本页。`tts-three-ways` 的答案指向「Self-consistency 与投票聚合」那一页，推导一节 compute-optimal 一段的最后指向「PRM vs ORM」和「Chain-of-Thought：为什么一步一步想有用」那一页。coding 模块页里列出了本页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 提交**

```bash
git add solutions/reasoning/test_time_scaling.py solutions/reasoning/test_test_time_scaling.py tests/e2e/test-time-scaling.spec.ts src/content/topics/reasoning/test-time-scaling.mdx src/content/topics/reasoning/chain-of-thought.mdx src/content/topics/reasoning/self-consistency.mdx README.md
git commit -m "feat: test-time-scaling topic with the budget-allocation solution, tests and E2E; link it from chain-of-thought and self-consistency"
```


---

### Task 7: bon-beam-mcts 的图（`SearchTree`）

**推荐模型：** cheap（数据、组件、测试都给全了，照抄；MCTS 的模拟在 `src/lib/` 里，和 Task 8 的 Python 解法逐步一致）

**Files:**
- Create: `src/lib/search-tree.ts`、`src/components/viz/SearchTree.tsx`、`tests/unit/search-tree.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加）、`README.md`

**Interfaces:**
- Consumes：`Board`、`Block`、`arrowHead`（同 Task 1）。本任务不改它们。
- Produces：
  - `src/lib/search-tree.ts`：`CHILDREN`（根是 `''`，节点名的每个前缀是一个祖先）、`STEP`（步级分）、`CORRECT`（`b1x`、`b2x`）、`LEAVES`、`BON_SAMPLES`、`BEAM_WIDTH = 2`、`UCT_C = 1`、`MCTS_ITER = 6`；`pathScores(node)`、`prefixScore(node)`（取 min）、`bestOfN(cands)`、`beamSearch(width)` 返回 `{ expanded, kept, best }`、`uctScore(q, n, parentN, c?)`（没访问过是 `Infinity`）、`mctsIterate(state, c?)` 返回 `{ path, uct, value }` 并原地更新 `state`、`mctsAfter(iters, c?)`；`sFmt(v)`（`.7`、`.57` 这样去掉前导 0）；几何 `ST`、`ST_H`、`stX(node)`、`nodeW(node)`、`depthOf(node)`。
  - 组件：类型 `SearchKind = 'bon' | 'beam' | 'mcts'`；默认导出 `SearchTree({ kind })`（外层 `div.bbm[data-kind]`；节点 `g.bbm__node`，状态类 `bbm__node--on`（主色）、`--pruned`（虚线）、`--ghost`（变淡）、`--new`（新展开）；边 `bbm__edge`、`--on`、`--ghost`；Best-of-N 叶子下面的分 `text.bbm__mark--score[data-hl="score"]`；beam 保留的节点是 `hl="keep"` 的 `Block`；MCTS 边上的 `text.bbm__uct[data-hl="uct"]` 4 个、回传箭头 `g.bbm__back[data-hl="backup"]`；读数 `p.bbm__row[data-hl]`）。
  - Task 8 的页面和 E2E 用到这些类名和 `data-hl`；`bon_beam_mcts.py` 的 `beam_search`、`uct_score`、`mcts` 和这里的逻辑一致（同一棵树上第 6 次迭代的结果相同）。

- [ ] **Step 1: 写失败的单元测试**

`tests/unit/search-tree.test.tsx`（新建）：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import SearchTree from '../../src/components/viz/SearchTree';
import { beamSearch, bestOfN, BON_SAMPLES, CORRECT, LEAVES, mctsAfter, mctsIterate, prefixScore, sFmt, ST, ST_H, stX, uctScore } from '../../src/lib/search-tree';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('search-tree data', () => {
  it('prefix scores take the min of the step scores; the best full solution is b1x', () => {
    expect(LEAVES.map(prefixScore)).toEqual([0.3, 0.4, 0.5, 0.2, 0.7, 0.5, 0.3, 0.1]);
    expect(bestOfN(LEAVES)).toBe('b1x');
    expect(bestOfN(BON_SAMPLES)).toBe('b1x');
    expect(CORRECT.has('b1x')).toBe(true);
  });
  it('beam width 1 is greedy and ends wrong; width 2 finds the best; a wide enough beam is exhaustive', () => {
    expect(beamSearch(1).kept).toEqual([['a'], ['a1'], ['a1y']]);
    expect(CORRECT.has(beamSearch(1).best)).toBe(false);
    expect(beamSearch(2).kept).toEqual([['a', 'b'], ['a1', 'b1'], ['b1x', 'b1y']]);
    expect(beamSearch(2).expanded[2]).toEqual(['a1x', 'a1y', 'b1x', 'b1y']);
    expect(beamSearch(8).best).toBe(bestOfN(LEAVES));
  });
  it('UCT picks unvisited children first, and a larger c favours the less visited one', () => {
    expect(uctScore(0.9, 0, 5)).toBe(Infinity);
    const s = mctsAfter(5);
    expect(s.n).toEqual({ '': 5, a: 3, b: 2, a1: 1, a2: 1, b1: 1 });
    const qa = s.w.a / s.n.a;
    const qb = s.w.b / s.n.b;
    expect(qa).toBeGreaterThan(qb);
    // c = 0 只看平均价值，选 a；c = 1 时 b 访问得少，探索项更大，选 b
    expect(uctScore(qa, 3, 5, 0)).toBeGreaterThan(uctScore(qb, 2, 5, 0));
    expect(uctScore(qa, 3, 5, 1)).toBeLessThan(uctScore(qb, 2, 5, 1));
    expect(uctScore(qa, 3, 5, 1)).toBeCloseTo(1.4658, 4);
    expect(uctScore(qb, 2, 5, 1)).toBeCloseTo(1.5971, 4);
  });
  it('the sixth MCTS iteration selects b, expands the unvisited b2, values it at .3 and backs it up', () => {
    const s = mctsAfter(5);
    const step = mctsIterate(s);
    expect(step.path).toEqual(['b', 'b2']);
    expect(step.uct[1].b2).toBe(Infinity);
    expect(step.value).toBe(0.3);
    expect([s.n[''], s.n.b, s.n.b2]).toEqual([6, 3, 1]);
    expect(s.w.b / s.n.b).toBeCloseTo(1.7 / 3, 12);
    expect(sFmt(s.w.b / s.n.b)).toBe('.57');
  });
  it('leaves sit 22 apart and every parent sits between its two children', () => {
    expect([stX('a1x'), stX('b2y')]).toEqual([11, 165]);
    expect([stX(''), stX('a'), stX('b')]).toEqual([88, 44, 132]);
    expect(stX('b2') + ST.NODE_W / 2 + 4).toBeLessThan(ST.W); // 回传箭头在画板里
    expect(ST.MARK_Y + 12).toBeLessThan(ST_H);
  });
});

describe('SearchTree', () => {
  it('Best-of-N: four sampled leaves scored by the min, the .7 one picked', () => {
    const out = renderToStaticMarkup(<SearchTree kind="bon" />);
    expect(out).toContain('<div class="bbm" data-bbm="bon">');
    expect(count(out, /class="bbm__mark bbm__mark--score" data-hl="score"/g)).toBe(4);
    expect(count(out, /bbm__node--ghost/g)).toBe(4);
    expect(count(out, /class="viz-block viz-tone-accent bbm__node bbm__node--on"/g)).toBe(1);
    expect(out).toContain('<p class="bbm__row" data-hl="score">4 条完整解答的分（步级分取 min）：.3、.2、.7、.1</p>');
    expect(out).toContain('<p>选中 .7 那条：答对</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('beam search: six kept nodes, four pruned, the children of the pruned ones never expanded', () => {
    const out = renderToStaticMarkup(<SearchTree kind="beam" />);
    expect(count(out, /class="viz-block viz-tone-accent bbm__node bbm__node--on" data-hl="keep"/g)).toBe(6);
    expect(count(out, /bbm__node--pruned/g)).toBe(4);
    expect(count(out, /bbm__node--ghost/g)).toBe(4);
    expect(out).toContain('<p>宽度 1（贪心）：.9 → .8 → .4，答错</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('MCTS: visit counts and values, four UCT scores, the new node and the backup arrow', () => {
    const out = renderToStaticMarkup(<SearchTree kind="mcts" />);
    expect(out).toContain('>N=5</text>');
    expect(out).toContain('>3/.73</text>');
    expect(out).toContain('>2/.7</text>');
    expect(out).toContain('>估 .3</text>');
    expect(count(out, /class="bbm__uct" data-hl="uct"/g)).toBe(4);
    expect(out).toContain('>∞</text>');
    expect(out).toContain('<g class="bbm__back" data-hl="backup">');
    expect(out).toContain('UCT：左 1.47、右 1.60，选右');
    expect(out).toContain('右边的 N 从 2 变成 3，Q 从 .7 变成 .57');
    expect(out).not.toContain('<!-- -->');
  });
});
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/search-tree.test.tsx`
Expected：FAIL，`search-tree.test.tsx` 加载失败，找不到 `../../src/lib/search-tree`（和 `../../src/components/viz/SearchTree`）。

- [ ] **Step 3: 实现数据、搜索和几何**

`src/lib/search-tree.ts`（新建）：

```ts
/**
 * bon-beam-mcts「图示」：同一棵三层、每步两个候选的玩具解答树，每一步有一个 PRM 分（这一步正确的概率，示意）。
 * 节点名的每个前缀是它的一个祖先：'b1x' 是第一步 b、第二步 b1、第三步 b1x。前缀的分取到这一步为止的步级分的 min。
 * Best-of-N 在 4 条完整解答里挑；beam search 每层只留前缀分最高的 width 个；MCTS 按 UCT 选、展开一个新节点、用前缀分估值、沿路回传。
 * 这些函数和 solutions/reasoning/bon_beam_mcts.py 一一对应。
 */

export const CHILDREN: Record<string, string[]> = {
  '': ['a', 'b'],
  a: ['a1', 'a2'],
  b: ['b1', 'b2'],
  a1: ['a1x', 'a1y'],
  a2: ['a2x', 'a2y'],
  b1: ['b1x', 'b1y'],
  b2: ['b2x', 'b2y'],
};
/** PRM 给每一步的分（示意） */
export const STEP: Record<string, number> = {
  a: 0.9, b: 0.7,
  a1: 0.8, a2: 0.5, b1: 0.85, b2: 0.3,
  a1x: 0.3, a1y: 0.4, a2x: 0.6, a2y: 0.2, b1x: 0.9, b1y: 0.5, b2x: 0.7, b2y: 0.1,
};
/** 最终答案正确的两条解答 */
export const CORRECT = new Set(['b1x', 'b2x']);
export const LEAVES = ['a1x', 'a1y', 'a2x', 'a2y', 'b1x', 'b1y', 'b2x', 'b2y'];
/** Best-of-N 采到的 4 条完整解答 */
export const BON_SAMPLES = ['a1x', 'a2y', 'b1x', 'b2y'];
export const BEAM_WIDTH = 2;
/** UCT 的探索系数 */
export const UCT_C = 1;
/** 图里画的是 MCTS 的第几次迭代（之前已经做了 MCTS_ITER − 1 次） */
export const MCTS_ITER = 6;

/** 从第一步到 node 每一步的分 */
export const pathScores = (node: string): number[] => Array.from({ length: node.length }, (_, i) => STEP[node.slice(0, i + 1)]);
/** 前缀的分：到这一步为止的步级分取 min（prm_orm.py 的 prm_aggregate(…, "min")） */
export const prefixScore = (node: string): number => Math.min(...pathScores(node));

/** Best-of-N：完整解答里前缀分最高的一条（并列时取先出现的） */
export function bestOfN(cands: string[]): string {
  return cands.reduce((best, c) => (prefixScore(c) > prefixScore(best) ? c : best));
}

export interface BeamTrace {
  /** 每一层展开出的候选 */
  expanded: string[][];
  /** 每一层保留下来的前缀 */
  kept: string[][];
  best: string;
}

/** beam search：每一层展开所有保留前缀的子节点，按前缀分从高到低排（稳定排序），只留前 width 个 */
export function beamSearch(width: number): BeamTrace {
  let beam = [''];
  const expanded: string[][] = [];
  const kept: string[][] = [];
  while (CHILDREN[beam[0]]) {
    const cands = beam.flatMap((node) => CHILDREN[node]);
    expanded.push(cands);
    beam = [...cands].sort((x, y) => prefixScore(y) - prefixScore(x)).slice(0, width);
    kept.push(beam);
  }
  return { expanded, kept, best: beam[0] };
}

/** UCT：平均价值加探索项；没访问过的子节点是无穷大 */
export function uctScore(q: number, n: number, parentN: number, c = UCT_C): number {
  if (n === 0) return Infinity;
  return q + c * Math.sqrt(Math.log(parentN) / n);
}

export interface MctsState {
  n: Record<string, number>;
  w: Record<string, number>;
}

export interface MctsStep {
  /** 这次迭代从根往下选到的节点（最后一个是新展开的） */
  path: string[];
  /** 每个被选的节点在它的兄弟里的 UCT 分（选它的那一刻） */
  uct: Record<string, number>[];
  /** 新节点的估值（它的前缀分） */
  value: number;
}

const q = (s: MctsState, node: string) => (s.n[node] ? s.w[node] / s.n[node] : 0);

/** 做一次 MCTS 迭代：选择、扩展、估值、回传；返回这次选了什么，并就地更新 state */
export function mctsIterate(s: MctsState, c = UCT_C): MctsStep {
  let node = '';
  const path: string[] = [];
  const uct: Record<string, number>[] = [];
  while (CHILDREN[node]) {
    const parentN = s.n[node] ?? 0;
    const scores = Object.fromEntries(CHILDREN[node].map((ch) => [ch, uctScore(q(s, ch), s.n[ch] ?? 0, parentN, c)]));
    uct.push(scores);
    node = CHILDREN[node].reduce((best, ch) => (scores[ch] > scores[best] ? ch : best));
    path.push(node);
    if (!s.n[node]) break;
  }
  const value = prefixScore(node);
  s.n[''] = (s.n[''] ?? 0) + 1;
  for (const v of path) {
    s.n[v] = (s.n[v] ?? 0) + 1;
    s.w[v] = (s.w[v] ?? 0) + value;
  }
  return { path, uct, value };
}

/** 从空树开始做 iters 次迭代后的状态 */
export function mctsAfter(iters: number, c = UCT_C): MctsState {
  const s: MctsState = { n: {}, w: {} };
  for (let i = 0; i < iters; i++) mctsIterate(s, c);
  return s;
}

/** 分数的读数：去掉前导 0，最多两位小数（.7、.85） */
export const sFmt = (v: number): string => (Math.round(v * 100) / 100).toFixed(2).replace(/^0/, '').replace(/0$/, '');

/** 几何：根在最上面，往下三层；叶子等距排开，上层节点在它的两个子节点中间 */
export const ST = { W: 176, ROW: [10, 46, 82, 118], NODE_H: 14, LEAF_W: 18, NODE_W: 30, LEAF_GAP: 22, MARK_Y: 142 } as const;
export const ST_H = 162;
export const depthOf = (node: string): number => node.length;
export function stX(node: string): number {
  if (node.length === 3) return ST.LEAF_GAP / 2 + LEAVES.indexOf(node) * ST.LEAF_GAP;
  const kids = CHILDREN[node];
  return (stX(kids[0]) + stX(kids[1])) / 2;
}
export const nodeW = (node: string): number => (node.length === 3 ? ST.LEAF_W : ST.NODE_W);
```

- [ ] **Step 4: 实现组件**

`src/components/viz/SearchTree.tsx`（新建）：

```tsx
import {
  BEAM_WIDTH,
  beamSearch,
  bestOfN,
  BON_SAMPLES,
  CHILDREN,
  CORRECT,
  depthOf,
  MCTS_ITER,
  mctsAfter,
  mctsIterate,
  nodeW,
  prefixScore,
  sFmt,
  ST,
  ST_H,
  stX,
} from '../../lib/search-tree';
import { arrowHead } from '../../lib/viz-layout';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

export type SearchKind = 'bon' | 'beam' | 'mcts';

interface Props {
  kind: SearchKind;
}

const ALL = Object.keys(CHILDREN).flatMap((p) => CHILDREN[p]);
const top = (node: string) => ST.ROW[depthOf(node)];

interface NodeSpec {
  /** ghost：这种方法没碰到的节点；pruned：展开了但被剪掉；on：用到最终答案的节点 */
  state: 'ghost' | 'plain' | 'pruned' | 'on' | 'new';
  label?: string;
  hl?: string;
}

/** 三种方法各自怎么画每个节点、哪些边是主色、叶子下面写什么 */
function spec(kind: SearchKind) {
  const nodes: Record<string, NodeSpec> = {};
  const marks: { node: string; text: string; hl?: string; ok?: boolean }[] = [];
  const onEdges = new Set<string>();
  let mcts: { rootN: number; uct: Record<string, number>[]; value: number; nb: number; qb: number; nb2: number; qb2: number } | null = null;
  if (kind === 'bon') {
    const best = bestOfN(BON_SAMPLES);
    const used = new Set(BON_SAMPLES.flatMap((l) => [l.slice(0, 1), l.slice(0, 2), l]));
    for (const v of ALL) nodes[v] = { state: v === best ? 'on' : used.has(v) ? 'plain' : 'ghost' };
    for (const l of BON_SAMPLES) {
      marks.push({ node: l, text: sFmt(prefixScore(l)), hl: 'score' });
      marks.push({ node: l, text: CORRECT.has(l) ? '✓' : '✗', ok: CORRECT.has(l) });
    }
    for (const v of [best.slice(0, 1), best.slice(0, 2), best]) onEdges.add(v);
  } else if (kind === 'beam') {
    const t = beamSearch(BEAM_WIDTH);
    const expanded = new Set(t.expanded.flat());
    const kept = new Set(t.kept.flat());
    for (const v of ALL) {
      if (!expanded.has(v)) nodes[v] = { state: 'ghost' };
      else nodes[v] = { state: kept.has(v) ? 'on' : 'pruned', label: sFmt(prefixScore(v)), hl: kept.has(v) ? 'keep' : undefined };
    }
    for (const l of t.expanded[t.expanded.length - 1]) marks.push({ node: l, text: CORRECT.has(l) ? '✓' : '✗', ok: CORRECT.has(l) });
    for (const v of [t.best.slice(0, 1), t.best.slice(0, 2), t.best]) onEdges.add(v);
  } else {
    const s = mctsAfter(MCTS_ITER - 1);
    const before = { n: { ...s.n }, w: { ...s.w } };
    const step = mctsIterate(s);
    for (const v of ALL) {
      const n = before.n[v] ?? 0;
      if (v === step.path[step.path.length - 1]) nodes[v] = { state: 'new', label: `估 ${sFmt(step.value)}` };
      else if (n > 0) nodes[v] = { state: step.path.includes(v) ? 'on' : 'plain', label: `${n}/${sFmt(before.w[v] / n)}` };
      else nodes[v] = { state: 'ghost' };
    }
    for (const v of step.path) onEdges.add(v);
    mcts = { rootN: before.n[''], uct: step.uct, value: step.value, nb: before.n.b, qb: before.w.b / before.n.b, nb2: s.n.b, qb2: s.w.b / s.n.b };
  }
  return { nodes, marks, onEdges, mcts };
}

const BLOCK_CLASS: Record<NodeSpec['state'], string> = {
  ghost: 'bbm__node bbm__node--ghost',
  plain: 'bbm__node',
  pruned: 'bbm__node bbm__node--pruned',
  on: 'bbm__node bbm__node--on',
  new: 'bbm__node bbm__node--new',
};

const LABEL: Record<SearchKind, string> = {
  bon: 'Best-of-N：同一棵解答树上采了 4 条完整解答，按步级分的 min 打分，选中最高的 .7 那条，答对',
  beam: `beam search：宽度 ${BEAM_WIDTH}，每一层只保留前缀分最高的 2 个，最后选中 .7 那条，答对；宽度 1 时会走到 .4 那条，答错`,
  mcts: `MCTS 的第 ${MCTS_ITER} 次迭代：按 UCT 从根选到右边，再选到没访问过的子节点，展开并用前缀分估值 .3，沿路回传`,
};

/**
 * bon-beam-mcts 页 Compare 面板（静态）：同一棵三层、每步两个候选的玩具解答树，节点里的数是前缀分（到这一步为止步级分的 min）。
 * 联动 key：score（Best-of-N 叶子下面的分、读数的一行、表格的「打分对象」一列和 best_of_n 的 return 一行）；
 * keep（beam search 保留下来的节点、读数的一行、「剪枝时机」一列和 beam_search 里排序的一行）；
 * uct（MCTS 的 UCT 分、读数的一行和 uct_score 的 return 一行）；backup（回传的箭头、读数的一行和 mcts 里回传的两行）。
 */
export default function SearchTree({ kind }: Props) {
  const { nodes, marks, onEdges, mcts } = spec(kind);
  const edges = ALL.map((v) => {
    const p = v.slice(0, -1);
    const ghost = nodes[v].state === 'ghost';
    return { v, x1: stX(p), y1: top(p) + ST.NODE_H, x2: stX(v), y2: top(v), cls: onEdges.has(v) ? 'bbm__edge bbm__edge--on' : ghost ? 'bbm__edge bbm__edge--ghost' : 'bbm__edge' };
  });
  const uctLabels = mcts ? mcts.uct.flatMap((u) => Object.entries(u).map(([node, v]) => ({ node, text: Number.isFinite(v) ? v.toFixed(2) : '∞' }))) : [];
  const mctsRead = mcts && {
    uct: `UCT：左 ${mcts.uct[0].a.toFixed(2)}、右 ${mcts.uct[0].b.toFixed(2)}，选右；右边的第二步没访问过（∞），先展开它`,
    backup: `估值 ${sFmt(mcts.value)} 沿路回传：右边的 N 从 ${mcts.nb} 变成 ${mcts.nb2}，Q 从 ${sFmt(mcts.qb)} 变成 ${sFmt(mcts.qb2)}`,
  };
  // 回传的箭头：从新节点的右边往上，指回它的父节点
  const back = mcts
    ? (() => {
        const x = stX('b2') + ST.NODE_W / 2 + 4;
        const yB = top('b') + ST.NODE_H / 2;
        const tip = arrowHead(x, yB, stX('b') + ST.NODE_W / 2 + 2, yB, 5);
        return { d: `M ${x} ${top('b2') + ST.NODE_H / 2} V ${yB} H ${tip.base.x}`, tip: tip.points };
      })()
    : null;
  return (
    <div className="bbm" data-bbm={kind}>
      <Board width={ST.W} height={ST_H} label={LABEL[kind]} framed={false}>
        {edges.map((e) => (
          <line key={e.v} className={e.cls} x1={e.x1} y1={e.y1} x2={e.x2} y2={e.y2} />
        ))}
        <Block x={stX('') - 16} y={0} w={32} h={ST.NODE_H} label={mcts ? `N=${mcts.rootN}` : '题目'} className="bbm__root" />
        {ALL.map((v) => {
          const n = nodes[v];
          const w = nodeW(v);
          return (
            <Block
              key={v}
              x={stX(v) - w / 2}
              y={top(v)}
              w={w}
              h={ST.NODE_H}
              tone={n.state === 'on' ? 'accent' : 'muted'}
              hl={n.hl}
              dashed={n.state === 'pruned' || n.state === 'new'}
              label={n.label}
              className={BLOCK_CLASS[n.state]}
            />
          );
        })}
        {marks.map((m, i) => (
          <text
            key={i}
            className={m.hl ? 'bbm__mark bbm__mark--score' : m.ok ? 'bbm__mark bbm__mark--ok' : 'bbm__mark'}
            data-hl={m.hl}
            x={stX(m.node)}
            y={m.hl ? ST.MARK_Y : ST.MARK_Y + 12}
            textAnchor="middle"
          >
            {m.text}
          </text>
        ))}
        {uctLabels.map((u) => (
          <text key={u.node} className="bbm__uct" data-hl="uct" x={stX(u.node)} y={top(u.node) - 4} textAnchor="middle">
            {u.text}
          </text>
        ))}
        {back && (
          <g className="bbm__back" data-hl="backup">
            <path className="bbm__backline" d={back.d} />
            <polygon className="bbm__backhead" points={back.tip} />
          </g>
        )}
      </Board>
      <div className="bbm__read mono">
        {kind === 'bon' && (
          <>
            <p className="bbm__row" data-hl="score">
              {`${BON_SAMPLES.length} 条完整解答的分（步级分取 min）：${BON_SAMPLES.map((l) => sFmt(prefixScore(l))).join('、')}`}
            </p>
            <p>{`选中 ${sFmt(prefixScore(bestOfN(BON_SAMPLES)))} 那条：${CORRECT.has(bestOfN(BON_SAMPLES)) ? '答对' : '答错'}`}</p>
          </>
        )}
        {kind === 'beam' && (
          <>
            <p className="bbm__row" data-hl="keep">
              {`宽度 ${BEAM_WIDTH}：每层留前缀分最高的 ${BEAM_WIDTH} 个，最后选中 ${sFmt(prefixScore(beamSearch(BEAM_WIDTH).best))} 那条，答对`}
            </p>
            <p>{`宽度 1（贪心）：${beamSearch(1).kept.map((k) => sFmt(prefixScore(k[0]))).join(' → ')}，答错`}</p>
          </>
        )}
        {mctsRead && (
          <>
            <p className="bbm__row" data-hl="uct">
              {mctsRead.uct}
            </p>
            <p className="bbm__row" data-hl="backup">
              {mctsRead.backup}
            </p>
          </>
        )}
      </div>
    </div>
  );
}
```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/search-tree.test.tsx`
Expected：`Tests  8 passed (8)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- SearchTree（bon-beam-mcts 的「图示」：同一棵解答树上的 Best-of-N、beam search 和 MCTS） ---------- */
.bbm .viz-svg { max-width: 260px; margin: 6px auto 8px; }
.bbm__edge { stroke: var(--viz-muted); stroke-width: 1; }
.bbm__edge--ghost { stroke-opacity: 0.35; stroke-dasharray: 2 2; }
.bbm__edge--on { stroke: var(--accent); stroke-width: 2; }
.bbm__node--ghost { opacity: 0.35; }
.viz-svg .bbm__node .viz-block__label, .viz-svg .bbm__root .viz-block__label { font-size: 10px; }
.viz-svg .bbm__node--pruned .viz-block__label { fill: var(--text-2); }
.bbm__node--new .viz-block__rect { fill: var(--surface); stroke: var(--accent); stroke-width: 1.5; }
.viz-svg .bbm__node--new .viz-block__label { fill: var(--accent); font-weight: 600; }
.viz-svg .bbm__mark { font-size: 10.5px; fill: var(--warn-text); }
.viz-svg .bbm__mark--ok { fill: var(--accent); font-weight: 700; }
.viz-svg .bbm__mark--score { fill: var(--text); }
.viz-svg .bbm__mark--score[data-hl-on] { fill: var(--accent); font-weight: 700; }
.viz-svg .bbm__uct { font-size: 9.5px; fill: var(--accent); paint-order: stroke; stroke: var(--surface); stroke-width: 3px; stroke-linejoin: round; }
.viz-svg .bbm__uct[data-hl-on] { font-weight: 700; stroke: var(--surface); stroke-width: 3px; }
.bbm__backline { fill: none; stroke: var(--accent); stroke-width: 1.2; stroke-dasharray: 3 2; }
.bbm__backhead { fill: var(--accent); }
.bbm__read { margin: 0; font-size: 0.78rem; line-height: 1.7; }
.bbm__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.bbm__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
```

- [ ] **Step 7: 确认测试抓得住典型的错误**

改之前 `cp src/lib/search-tree.ts /tmp/search-tree.ts.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `npx vitest run tests/unit/search-tree.test.tsx`，看完 `cp /tmp/search-tree.ts.bak src/lib/search-tree.ts` 改回去：

1. beam search 留下分最低的：把 `prefixScore(y) - prefixScore(x)` 改成 `prefixScore(x) - prefixScore(y)`。Expected：`Tests  2 failed | 6 passed (8)`（「beam width 1 is greedy and ends wrong; …」、「beam search: six kept nodes, four pruned, …」）。
2. 没访问过的子节点不优先：把 `if (n === 0) return Infinity;` 改成 `if (n === 0) return 0;`。Expected：`Tests  3 failed | 5 passed (8)`（「UCT picks unvisited children first, …」、「the sixth MCTS iteration selects b, …」、「MCTS: visit counts and values, …」）。
3. 回传时覆盖而不是累加价值：把 `s.w[v] = (s.w[v] ?? 0) + value;` 改成 `s.w[v] = value;`。Expected：`Tests  3 failed | 5 passed (8)`（同上三个）。

恢复后 `cmp /tmp/search-tree.ts.bak src/lib/search-tree.ts` 没有输出，再跑一次，`Tests  8 passed (8)`。

- [ ] **Step 8: README**

`README.md`，「各知识点的图」那一组，在 `MlpBackpropStepper` 那一条前面（也就是 Task 5 加的 `TtsPanel` 那一条后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `SearchTree`（bon-beam-mcts 的 Compare 面板，静态）：`<SearchTree kind="bon|beam|mcts" />`，同一棵三层、每步两个候选的玩具解答树，节点里的数是前缀分（到这一步为止步级分的 min）：Best-of-N 采 4 条完整解答、叶子下面是它们的分；beam search 宽度 2，保留的节点是主色、剪掉的是虚线框、没展开的变淡；MCTS 画第 6 次迭代，节点里是访问次数和平均价值，边上是 UCT 分，新展开的节点是主色虚线框，箭头是回传。数据和 MCTS 的模拟在 `src/lib/search-tree.ts`。读数的行是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `bbm__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  66 passed (66)`、`Tests  455 passed (455)`；pytest `242 passed`；`41 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`497 passed`、`11 skipped`（还没有页面用这张图）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/search-tree.ts src/components/viz/SearchTree.tsx tests/unit/search-tree.test.tsx src/styles/viz.css README.md
git commit -m "feat: SearchTree for Best-of-N, PRM-guided beam search and one MCTS iteration on the same toy solution tree"
```


---

### Task 8: bon-beam-mcts 知识点（Best-of-N、beam search、MCTS 的纯 Python 解法 + 页面 + E2E），从 prm-orm、test-time-scaling 和 self-consistency 指过来

**推荐模型：** standard（内容完整，照抄；有解法、pytest、三个缩写、prm-orm 的指向和四边的 `related`）

**Files:**
- Create: `solutions/reasoning/bon_beam_mcts.py`、`solutions/reasoning/test_bon_beam_mcts.py`、`tests/e2e/bon-beam-mcts.spec.ts`、`src/content/topics/reasoning/bon-beam-mcts.mdx`
- Modify: `src/data/glossary.ts`（`MCTS`、`UCT`、`PUCT`）、`src/content/topics/alignment-rl/prm-orm.mdx`（指向、`related`）、`src/content/topics/reasoning/test-time-scaling.mdx`（指向、`related`）、`src/content/topics/reasoning/self-consistency.mdx`（`related`）、`tests/e2e/test-time-scaling.spec.ts`（指向的清单）、`README.md`

**Interfaces:**
- Consumes：Task 7 的 `SearchTree`（`@/components/viz/SearchTree`，静态）；`Compare`、`ComparePanel`、`Callout`、`AnnotatedCode`（`src="reasoning/bon_beam_mcts.py" region="main"`）；5a 的 `prm_orm.prm_aggregate(scores, how="min")`（`how` 还可以是 `"prod"`、`"last"`）。
- Produces：
  - `bon_beam_mcts.py`：`path_scores(node, scores)`（region 外）；`best_of_n(candidates, scores)`（`@hl:score`）；`beam_search(children, scores, width)`（`@hl:keep`）；`uct_score(q, n, parent_n, c=1.0)`（`@hl:uct`）；`mcts(children, scores, iters, c=1.0)` 返回访问次数和价值之和两个 dict（两行 `@hl:backup`）。
  - 页面 `/reasoning/bon-beam-mcts/`，标题「Best-of-N、PRM 引导的 beam search 与 MCTS」，章节是 直觉 / 图示 / 推导 / 手撕。
  - 5 道题：`search-bon`（概念）、`search-uct-calc`（计算）、`search-compare`（对比）、`search-mcts-open`（开放）、`search-impl`（手撕）。
  - 论文 9 篇。`related: [test-time-scaling, self-consistency, prm-orm]`；test-time-scaling、self-consistency、prm-orm 各加 bon-beam-mcts。
  - glossary：新的 `MCTS`、`UCT`、`PUCT`，topic bon-beam-mcts。

- [ ] **Step 1: 写失败的 pytest**

`solutions/reasoning/test_bon_beam_mcts.py`（新建）：

```python
import math

import pytest

from bon_beam_mcts import beam_search, best_of_n, mcts, path_scores, uct_score
from prm_orm import prm_aggregate

# 和 bon-beam-mcts 页「图示」同一棵树：三层，每步两个候选；最终答案正确的是 b1x 和 b2x
CHILDREN = {
    "": ["a", "b"],
    "a": ["a1", "a2"],
    "b": ["b1", "b2"],
    "a1": ["a1x", "a1y"],
    "a2": ["a2x", "a2y"],
    "b1": ["b1x", "b1y"],
    "b2": ["b2x", "b2y"],
}
SCORES = {
    "a": 0.9, "b": 0.7,
    "a1": 0.8, "a2": 0.5, "b1": 0.85, "b2": 0.3,
    "a1x": 0.3, "a1y": 0.4, "a2x": 0.6, "a2y": 0.2, "b1x": 0.9, "b1y": 0.5, "b2x": 0.7, "b2y": 0.1,
}
LEAVES = ["a1x", "a1y", "a2x", "a2y", "b1x", "b1y", "b2x", "b2y"]


def greedy(children, scores):
    node = ""
    while children.get(node):
        node = max(children[node], key=lambda c: prm_aggregate(path_scores(c, scores), "min"))
    return node


def test_best_of_n_picks_the_highest_min_aggregate():
    samples = ["a1x", "a2y", "b1x", "b2y"]
    assert [prm_aggregate(path_scores(c, SCORES), "min") for c in samples] == [0.3, 0.2, 0.7, 0.1]
    assert best_of_n(samples, SCORES) == "b1x"
    assert best_of_n(["a1y", "b2x"], SCORES) == "a1y"  # 两条都是 0.4 和 0.3：没采到好的，就挑不出好的


def test_beam_of_width_one_is_greedy_and_ends_on_a_wrong_answer():
    assert beam_search(CHILDREN, SCORES, 1) == greedy(CHILDREN, SCORES) == "a1y"


def test_a_wide_enough_beam_is_exhaustive():
    best = best_of_n(LEAVES, SCORES)
    assert best == "b1x"
    assert beam_search(CHILDREN, SCORES, 2) == best
    assert beam_search(CHILDREN, SCORES, 8) == best


def test_uct_prefers_unvisited_children():
    assert uct_score(0.9, 0, 5) == math.inf
    assert uct_score(0.5, 1, 1) == pytest.approx(0.5)  # log 1 = 0：父节点只访问过一次时没有探索项


def test_a_larger_c_explores_the_less_visited_child():
    qa, qb = 2.2 / 3, 1.4 / 2  # 图里第 6 次迭代之前：a 访问 3 次，b 访问 2 次，根 5 次
    assert uct_score(qa, 3, 5, c=0) > uct_score(qb, 2, 5, c=0)
    assert uct_score(qa, 3, 5, c=1) < uct_score(qb, 2, 5, c=1)
    assert uct_score(qa, 3, 5, c=1) == pytest.approx(1.4658, abs=1e-4)
    assert uct_score(qb, 2, 5, c=1) == pytest.approx(1.5971, abs=1e-4)
    visits = [mcts(CHILDREN, SCORES, 200, c=c)[0]["a"] for c in (0.0, 1.0, 3.0)]
    assert visits == sorted(visits)  # c 越大，较差的 a 分到的访问越多


def test_the_sixth_iteration_expands_b2_and_backs_up_its_value():
    n, w = mcts(CHILDREN, SCORES, 5)
    assert n == {"": 5, "a": 3, "b": 2, "a1": 1, "a2": 1, "b1": 1}
    n, w = mcts(CHILDREN, SCORES, 6)
    assert n["b2"] == 1 and w["b2"] == pytest.approx(0.3)
    assert n["b"] == 3 and w["b"] / n["b"] == pytest.approx(1.7 / 3)
    assert n[""] == 6


def test_many_iterations_concentrate_on_the_best_solution():
    n, _ = mcts(CHILDREN, SCORES, 1000)
    assert n["b"] > n["a"]
    assert max(LEAVES, key=lambda leaf: n.get(leaf, 0)) == "b1x"


def test_beam_ranks_prefixes_by_their_weakest_step():
    # 第二步只有 0.3 的 b2 一支，最后一步分再高（0.95），前缀的 min 也只有 0.3，排不上
    scores = {**SCORES, "b2x": 0.95}
    assert beam_search(CHILDREN, scores, 4) == "b1x"
    assert prm_aggregate(path_scores("b2x", scores), "min") == 0.3
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py`
Expected：`test_bon_beam_mcts.py` 收集失败，`ModuleNotFoundError: No module named 'bon_beam_mcts'`。

- [ ] **Step 3: 实现**

`solutions/reasoning/bon_beam_mcts.py`（新建）：

```python
"""推理时的搜索：Best-of-N、PRM 引导的 beam search，以及 MCTS 的 UCT 选择、估值和回传（纯 Python）。"""

import math

from prm_orm import prm_aggregate


def path_scores(node, scores):
    # 节点名的每个前缀是它的一个祖先：'b1x' 依次经过 'b'、'b1'、'b1x'
    return [scores[node[:i]] for i in range(1, len(node) + 1)]


# @region:main
def best_of_n(candidates, scores):
    # @step:1 Best-of-N：N 条完整解答，每条把步级分聚合成一个分（这里取 min），取最高的
    return max(candidates, key=lambda c: prm_aggregate(path_scores(c, scores), "min"))  # @hl:score


def beam_search(children, scores, width):
    # children[node]：node 之后的候选步骤（根是 ""）；scores[node]：PRM 给这一步的分
    # @step:2 beam search：每一层展开所有保留前缀的候选，按前缀的分（到这一步为止取 min）排序，只留前 width 个
    beam = [""]
    while children.get(beam[0]):
        cands = [c for node in beam for c in children[node]]
        cands.sort(key=lambda c: prm_aggregate(path_scores(c, scores), "min"), reverse=True)  # @hl:keep
        beam = cands[:width]
    # 💡 width = 1 就是贪心；width 不小于一层的候选总数时等于穷举。搜得越宽，越容易找到 PRM 打高分的错解
    return beam[0]


def uct_score(q, n, parent_n, c=1.0):
    # @step:3 UCT：平均价值 Q 加上探索项，访问得越少探索项越大；没访问过的子节点是无穷大，先被选
    if n == 0:
        return math.inf
    return q + c * math.sqrt(math.log(parent_n) / n)  # @hl:uct


def mcts(children, scores, iters, c=1.0):
    # @step:4 MCTS：每次从根按 UCT 往下选，到第一个没访问过的节点停下（扩展），给它估值，再沿路回传
    n, w = {"": 0}, {}

    def q(v):
        return w[v] / n[v] if n.get(v) else 0.0

    for _ in range(iters):
        node, path = "", []
        while children.get(node):
            parent = node
            node = max(children[parent], key=lambda ch: uct_score(q(ch), n.get(ch, 0), n[parent], c))
            path.append(node)
            if n.get(node, 0) == 0:
                break
        # 💡 这里用前缀的分当估值；也可以用一个 value 模型，或者往下续写到底再看答案对不对（rollout）
        value = prm_aggregate(path_scores(node, scores), "min")
        n[""] += 1
        for v in path:
            n[v] = n.get(v, 0) + 1  # @hl:backup
            w[v] = w.get(v, 0.0) + value  # @hl:backup
    return n, w
# @endregion
```

- [ ] **Step 4: 跑测试，确认通过**

Run: `npm run test:py`
Expected：`250 passed`（新的 8 个）。

- [ ] **Step 5: 确认测试抓得住典型的错误**

改之前 `cp solutions/reasoning/bon_beam_mcts.py /tmp/bon_beam_mcts.py.bak`。每次只做一处改动（原文在文件里恰好出现一次），跑 `npm run test:py -- solutions/reasoning/test_bon_beam_mcts.py`，看完 `cp /tmp/bon_beam_mcts.py.bak solutions/reasoning/bon_beam_mcts.py` 改回去：

1. beam search 按最后一步排序：把 `cands.sort(key=lambda c: prm_aggregate(path_scores(c, scores), "min")` 改成 `cands.sort(key=lambda c: prm_aggregate(path_scores(c, scores), "last")`。Expected：`1 failed, 7 passed`（`test_beam_ranks_prefixes_by_their_weakest_step`）。
2. 没访问过的子节点不优先：把 `        return math.inf` 改成 `        return 0.0`。Expected：`3 failed, 5 passed`（`test_uct_prefers_unvisited_children`、`test_the_sixth_iteration_expands_b2_and_backs_up_its_value`、`test_many_iterations_concentrate_on_the_best_solution`）。
3. 回传时覆盖而不是累加价值：把 `w[v] = w.get(v, 0.0) + value  # @hl:backup` 改成 `w[v] = value  # @hl:backup`。Expected：`2 failed, 6 passed`（`test_a_larger_c_explores_the_less_visited_child`、`test_the_sixth_iteration_expands_b2_and_backs_up_its_value`）。

恢复后 `cmp /tmp/bon_beam_mcts.py.bak solutions/reasoning/bon_beam_mcts.py` 没有输出，再跑一次，`8 passed`。

- [ ] **Step 6: 写失败的 E2E**

`tests/e2e/bon-beam-mcts.spec.ts`（新建）：

```ts
import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'reasoning/bon-beam-mcts/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('one tree, three ways: Best-of-N picks among four leaves, beam keeps two per level, MCTS runs its sixth iteration', async ({ page }, info) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['Best-of-N', 'beam search', 'MCTS']);
  const bon = panel(page, 'Best-of-N');
  await expect(bon.locator('.bbm__mark--score')).toHaveText(['.3', '.2', '.7', '.1']);
  await expect(bon.locator('.bbm__node--on')).toHaveCount(1);
  const beam = panel(page, 'beam search');
  await expect(beam.locator('.bbm__node--on .viz-block__label')).toHaveText(['.9', '.7', '.8', '.7', '.7', '.5']);
  await expect(beam.locator('.bbm__node--pruned')).toHaveCount(4);
  await expect(beam.locator('.bbm__read p').last()).toHaveText('宽度 1（贪心）：.9 → .8 → .4，答错');
  const mcts = panel(page, 'MCTS');
  await expect(mcts.locator('.bbm__root .viz-block__label')).toHaveText('N=5');
  await expect(mcts.locator('.bbm__uct')).toHaveText(['1.47', '1.60', '1.53', '∞']);
  await expect(mcts.locator('.bbm__node--new .viz-block__label')).toHaveText('估 .3');
  await expect(mcts.locator('.bbm__row[data-hl="backup"]')).toHaveText('估值 .3 沿路回传：右边的 N 从 2 变成 3，Q 从 .7 变成 .57');
  const boxes = await Promise.all(['Best-of-N', 'beam search', 'MCTS'].map(async (n) => (await panel(page, n).locator('.cmp__panel').boundingBox())!));
  if (info.project.name === 'mobile') expect(boxes[2].y).toBeGreaterThan(boxes[1].y + boxes[1].height - 1);
  else expect(Math.abs(boxes[2].y - boxes[0].y)).toBeLessThan(1);
});

test('pointing at a Best-of-N score and at a kept beam node lights their table columns and code lines', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  const code = page.locator('figure.ac');
  await point(panel(page, 'Best-of-N').locator('.bbm__row[data-hl="score"]'), mobile);
  await expect(page.locator('.cmp__panels [data-hl="score"][data-hl-on]')).toHaveCount(5);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('打分对象');
  await expect(code.locator('.ac__ln[data-hl-on]')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl-on]')).toContainText('return max(candidates');
  await point(panel(page, 'beam search').locator('.bbm__row[data-hl="keep"]'), mobile);
  await expect(page.locator('.cmp__panels [data-hl="keep"][data-hl-on]')).toHaveCount(7);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('剪枝时机');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['不剪，最后挑', '每一层', '按 UCT 少访问']);
  await expect(code.locator('.ac__ln[data-hl-on]')).toContainText('cands.sort(');
});

test('the UCT scores and the backup arrow link to their lines of code', async ({ page }, info) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  for (const [k, lines, text] of [['uct', 1, 'math.sqrt(math.log(parent_n) / n)'], ['backup', 2, 'n[v] = n.get(v, 0) + 1']] as const) {
    const line = code.locator(`.ac__ln[data-hl="${k}"]`);
    await expect(line, k).toHaveCount(lines);
    await expect(line.first(), k).toContainText(text);
    await line.first().scrollIntoViewIfNeeded();
    await point(line.first().locator('span').first(), info.project.name === 'mobile');
    await expect(panel(page, 'MCTS').locator(`.bbm__row[data-hl="${k}"][data-hl-on]`), k).toHaveCount(1);
  }
  await expect(panel(page, 'MCTS').locator('svg [data-hl="backup"][data-hl-on]')).toHaveCount(1);
  await expect(code.locator('.ac__file')).toHaveText('solutions/reasoning/bon_beam_mcts.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def best_of_n(candidates, scores):');
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
});

test('the PRM page points here, and this page points to reward hacking and the PRM page', async ({ page }) => {
  await page.goto(URL);
  for (const t of ['「PRM vs ORM」那一页', '「Reward hacking 与 RM 过优化」那一页', '「Self-consistency 与投票聚合」那一页'])
    await expect(page.locator('.article')).toContainText(t);
  await page.goto('alignment-rl/prm-orm/');
  await expect(page.locator('.article')).toContainText('「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页');
  await expect(page.locator('.article')).not.toContainText('这部分不在本页展开');
});

test('the chosen path keeps the accent colour in dark mode, and the figures fit', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const accent = await tokenColor(page, '--accent');
  const beam = panel(page, 'beam search');
  expect(await beam.locator('.bbm__edge--on').first().evaluate((el) => getComputedStyle(el).stroke)).toBe(accent);
  expect(await beam.locator('.bbm__node--on .viz-block__rect').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, 'MCTS').locator('.bbm__uct').first().evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  expect(await panel(page, 'Best-of-N').locator('.bbm__mark--ok').evaluate((el) => getComputedStyle(el).fill)).toBe(accent);
  await expectFiguresFit(page);
});
```

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/bon-beam-mcts.spec.ts`
Expected：`41 page(s) built`；`10 failed`（页面还不存在、prm-orm 还没有指向本页，5 个测试在两个项目上都失败）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 7: 写页面**

`src/content/topics/reasoning/bon-beam-mcts.mdx`（新建）。`search-bon` 的答案引用 5d 的页面标题「Reward hacking 与 RM 过优化」（见「依赖 5d 的原文」）：

````mdx
---
title: Best-of-N、PRM 引导的 beam search 与 MCTS
module: reasoning
order: 4
summary: 用验证器在推理时挑答案的三种做法：Best-of-N 在完整解答里挑，beam search 每一步按 PRM 剪枝，MCTS 按 UCT 把访问分给更有希望的分支。搜得越细，越依赖验证器，也越容易被它的漏洞带偏
keyPoints:
  - Best-of-N：采 $N$ 条完整解答，用 ORM 或 PRM 打分取最高；加权 Best-of-N 把同一答案的分加起来，把投票和验证结合在一起。在 MATH 上每题 1860 条里挑一条，PRM 解出 78.2%，ORM 72.4%，多数投票 69.6%（2305.20050）
  - PRM 引导的 beam search 每一步给前缀打分、只留前 $k$ 个：2408.03314 发现它在难题和小预算上好于 Best-of-N，在简单题和大预算上反而更差，原因之一是 PRM 被利用
  - MCTS 反复做四件事：按 UCT（或带先验的 PUCT）选择、展开一个新节点、估值、沿路回传。rStar-Math（2501.04519）在推理时用它，把 `Qwen2.5-Math-7B` 在 MATH 上从 58.8% 提到 90.0%；它也用来造步级的偏好数据（2405.00451）
  - 搜索的上限是验证器：DeepSeek-R1（2501.12948）没能用 MCTS 迭代地提升模型；2510.20272 在 23 道数学题、一个模型（`Qwen2.5-Math-7B-Instruct`）上发现 PRM 引导的树搜索没有显著胜过 Best-of-N，PRM 对中间状态价值的估计随深度变差
stats:
  - { value: "78.2 / 72.4 / 69.6", label: "2305.20050：MATH 上每题 1860 条里挑一条，PRM、ORM 和多数投票解出的比例（%）" }
  - { value: "4.0% → 74%", label: "2305.10601：24 点游戏上 CoT 和 Tree of Thoughts 的成功率" }
  - { value: ".4 / .7", label: "本页例子里贪心和宽度 2 的 beam search 选中的解答的分：前者答错，后者答对" }
questions:
  - id: search-bon
    type: 概念
    q: Best-of-N 怎么做？加权 Best-of-N 和多数投票是什么关系？$N$ 越大越好吗？
    a: |
      **Best-of-N**：同一道题采 $N$ 条完整解答，用验证器给每条打分，输出分最高的一条。验证器可以是 ORM（整条一个分），也可以是 PRM（每一步一个分，再取 min、乘积或最后一步，见「PRM vs ORM」那一页）。Let's Verify Step by Step（2305.20050）在 MATH 的 500 道题上每题采 1860 条：用 PRM 挑解出 78.2%，用 ORM 挑 72.4%，多数投票 69.6%。

      **加权 Best-of-N**：按最终答案分组，把同一答案的各条解答的分加起来，输出合计最高的答案。权重全相等时它就是多数投票；只看最高的一条时它就是普通的 Best-of-N。2408.03314 用的就是这种加权的做法，打分取 PRM 在最后一步的预测。

      **$N$ 不是越大越好**：

      - 挑的是验证器打分最高的一条，$N$ 越大，越可能挑到验证器的漏洞：分很高、实际是错的解答。Best-of-N 相对原 policy 的 KL 常用的闭式解是 $\log n - (n-1)/n$（2401.01879 证明它只是上界），用金标准分数衡量时，真实质量随 $n$ 先升后降，见「Reward hacking 与 RM 过优化」那一页。
      - 正确答案要先被采到：pass@N 是 Best-of-N 的上限，验证器挑得再准也超不过它。
      - 代价是 $N$ 条完整的生成，加上 $N$ 次打分。
  - id: search-uct-calc
    type: 计算
    q: 按本页「图示」一节的 MCTS 面板：根访问过 5 次，左子节点访问 3 次、平均价值约 0.733，右子节点访问 2 次、平均价值 0.70，$c = 1$。UCT 选哪个？$c = 0$ 呢？右边新展开的节点估值 0.3，回传以后右子节点的平均价值是多少？
    a: |
      UCT 是平均价值加上探索项：

      $$
      \text{UCT}(v) = Q(v) + c\sqrt{\frac{\ln N(u)}{N(v)}}
      $$

      其中 $u$ 是父节点。$\ln 5 \approx 1.609$：

      - 左：$0.733 + \sqrt{1.609/3} \approx 0.733 + 0.732 = 1.466$
      - 右：$0.700 + \sqrt{1.609/2} \approx 0.700 + 0.897 = 1.597$

      右边的平均价值低一点，但访问得少，探索项大，所以 $c = 1$ 时选右。$c = 0$ 时只看平均价值，选左（0.733 大于 0.70），也就是纯利用、不探索。

      选到右子节点以后，它的第二个子节点没访问过，UCT 是无穷大，于是展开它、估值 0.3，再沿路回传：右子节点的访问次数从 2 变成 3，价值之和从 $0.70 \times 2 = 1.4$ 变成 $1.4 + 0.3 = 1.7$，

      $$
      Q = \frac{1.7}{3} \approx 0.567
      $$

      根的访问次数变成 6。右边的平均价值降到了左边以下，下一次迭代探索项也变小了，访问会回到左边，直到两边的 UCT 再次交错。
  - id: search-compare
    type: 对比
    q: 对照本页「图示」一节，Best-of-N、宽度 2 的 beam search 和 MCTS 在同一棵树上各给哪些节点打分、什么时候剪枝？为什么宽度 1（贪心）会答错？
    a: |
      - **Best-of-N**：只给采到的 4 条完整解答打分（取 min 后是 .3、.2、.7、.1），选 .7 那条，答对。中途不剪枝，没被采到的 4 个叶子它根本看不到。
      - **beam search（宽度 2）**：每一层都给所有展开的前缀打分，只留前 2 个：第一层 .9 和 .7 都留下；第二层在 .8、.5、.7、.3 里留 .8 和 .7；第三层在 .3、.4、.7、.5 里选 .7，答对。被剪掉的两个前缀（.5 和 .3）的子节点从未展开。
      - **贪心（宽度 1）**：第一步选 .9 而不是 .7，之后 .8，最后只能在 .3 和 .4 之间挑，答错。好的解答从分较低的第一步开始，贪心一开始就把它剪掉了。
      - **MCTS**：不一次性剪枝，而是按 UCT 分配访问。图里是第 6 次迭代：右边的平均价值（.7）比左边（.73）低，但访问得少，UCT 更高（1.60 对 1.47），被选中；它没访问过的子节点直接展开，估值 .3 回传，右边的平均价值降到 .57。

      三者给验证器的机会不同：Best-of-N 只在最后看一次，beam search 每一层都看并且立刻剪枝，MCTS 每次迭代看一个新节点、用回传的平均价值慢慢修正。剪得越早，越省算力，也越依赖中间步的分准不准。
  - id: search-mcts-open
    type: 开放
    q: MCTS 在 LLM 推理里怎么用？DeepSeek-R1 为什么说它没有成功？现在还值得用吗？
    a: |
      **推理时搜索。** Tree of Thoughts（2305.10601）让模型自己提出候选的中间步骤、自己评估，用广度或深度优先搜索；在 24 点游戏的 100 道难题上，`GPT-4` 用 CoT 只有 4.0%，加 self-consistency 9.0%，Tree of Thoughts（宽度 5）74%。rStar-Math（2501.04519）用 MCTS 加一个过程偏好模型，每一步生成带代码的 CoT、执行代码检查，自我进化 4 轮、用了 74.7 万道题，把 `Qwen2.5-Math-7B` 在 MATH 上从 58.8% 提到 90.0%，`Phi3-mini` 从 41.4% 提到 86.4%，在 AIME 上平均解出 53.3% 的题。

      **造训练数据。** 2405.00451 用 MCTS 收集步级的偏好对，再迭代地做 DPO：`Mistral-7B` 在 GSM8K 上到 81.8%（+5.9），MATH 34.7%（+5.8）。`ReST-MCTS*`（2406.03816）在已知最终答案时，用树搜索推断每一步通向正确答案的概率，作为过程奖励，同时自训练 policy 和 PRM。

      **R1 的「不成功的尝试」**（2501.12948）：

      1. 下棋的搜索空间比较明确，生成 token 的搜索空间大得多（指数级）；给每个节点限定最多扩展多少个，又容易陷入局部最优。
      2. 搜索的质量取决于 value 模型，而细粒度的 value 模型很难训练。
      3. 论文的结论是：MCTS 配上预训练好的 value 模型能提高推理时的表现，但靠自我搜索迭代地提升模型仍是很大的挑战。

      **上限是验证器。** 2510.20272 在 23 道数学题上，用 `Qwen2.5-Math-7B-Instruct` 和配套的 PRM 比较多种树搜索，发现成本更高，却都没有显著胜过 Best-of-N；树搜索里 MCTS 和 beam search 最好；PRM 对中间状态价值的估计不准，越深越差，换到分布外的题上也泛化不好。窗口内的理论工作 2609.38672 分析中间步用模型自己的似然打分、只在完整回答上用外部 RM 的 beam search：要让最优回答存活，至少需要 $\Omega(C^\star(x)^2)$ 个样本（$C^\star(x)$ 是 token 级的覆盖系数）；它提出的 `CF-Beam` 在一定条件下降到接近线性，而 Best-of-N 这类序列级方法的保证通常依赖随长度指数增长的覆盖系数。

      回答时可以说：MCTS 在有可靠的估值（能执行的代码、可验证的答案、好的 value 模型）时有用，更常见的用法是离线造数据，而不是在线推理。有一种解读是：长 CoT 模型把回溯和验证写进了一条轨迹，等于在 token 空间里搜索，所以不太依赖显式的树搜索；这是观点，不是定论。
  - id: search-impl
    type: 手撕
    q: 在一棵给定步级分的解答树上，实现 PRM 引导的 beam search、Best-of-N，以及 MCTS 的 UCT 选择和回传。怎么测试它们对不对？
    a: |
      完整代码和测试见本页「手撕」一节。beam search 的核心是每一层展开、排序、截断：

      ```python
      while children.get(beam[0]):
          cands = [c for node in beam for c in children[node]]
          cands.sort(key=lambda c: prm_aggregate(path_scores(c, scores), "min"), reverse=True)
          beam = cands[:width]
      ```

      前缀的分用「PRM vs ORM」那一页的 `prm_aggregate` 取 min：一步很低的前缀，后面的分再高也救不回来。MCTS 的选择是 `uct_score`，没访问过的子节点返回无穷大；回传时沿路给访问次数加 1、价值之和加上估值。

      测试：

      - 宽度 1 等于逐层取最好的贪心，在图里的树上答错；宽度 2 和宽度 8 都等于穷举所有叶子的最优解。
      - 改大一个被剪掉的分支最后一步的分，取 min 的 beam search 仍然不选它。
      - UCT 先选没访问过的子节点；同样的访问统计，$c = 0$ 选平均价值高的，$c = 1$ 选访问少的；迭代 200 次时，$c$ 越大，较差的分支分到的访问越多。
      - 第 6 次迭代展开新节点、回传后的访问次数和平均价值和图里一致；迭代 1000 次后，访问最多的叶子就是最优解。
related: [test-time-scaling, self-consistency, prm-orm]
papers:
  - { title: "Tree of Thoughts: Deliberate Problem Solving with Large Language Models", arxiv: "2305.10601", year: 2023 }
  - { title: "Let's Verify Step by Step", arxiv: "2305.20050", year: 2023 }
  - { title: "Monte Carlo Tree Search Boosts Reasoning via Iterative Preference Learning", arxiv: "2405.00451", year: 2024 }
  - { title: "ReST-MCTS*: LLM Self-Training via Process Reward Guided Tree Search", arxiv: "2406.03816", year: 2024 }
  - { title: "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters", arxiv: "2408.03314", year: 2024 }
  - { title: "rStar-Math: Small LLMs Can Master Math Reasoning with Self-Evolved Deep Thinking", arxiv: "2501.04519", year: 2025 }
  - { title: "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning", arxiv: "2501.12948", year: 2025 }
  - { title: "Limits of PRM-Guided Tree Search for Mathematical Reasoning with LLMs", arxiv: "2510.20272", year: 2025 }
  - { title: "Provable Test-Time Scaling for Beam Search in LLM Reasoning", arxiv: "2609.38672", year: 2026 }
reviewed: false
updated: 2026-12-16
---
import Callout from '@/components/content/Callout.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import SearchTree from '@/components/viz/SearchTree';

## 直觉

有了一个能给解答打分的验证器（ORM 或 PRM），推理时可以用它挑答案。挑法有三种，区别在验证器什么时候出场：

- **Best-of-N**：先采 $N$ 条完整解答，最后让验证器各打一个分，挑最高的。
- **beam search**：一步一步往下写，每一步都让 PRM 给所有前缀打分，只留分最高的 $k$ 个往下走。
- **MCTS**：在解答树上反复走：从根按 UCT 选到一个还没看过的节点，估一个值，再把这个值沿路回传。访问会慢慢集中到平均价值高、又还没被充分探索的分支上。

验证器出场越早，越能省掉在错误前缀上浪费的生成；代价是越依赖中间步的分数准不准，验证器的漏洞也越早把搜索带偏。

<mark>搜索把推理算力变成了对验证器的提问：问得越多、越早，越省生成，也越依赖验证器本身是对的。</mark>

## 图示

<Compare
  label="同一棵解答树上的 Best-of-N、beam search 和 MCTS"
  legend={[
    { tone: 'accent', label: '选中的路径和保留的节点' },
    { tone: 'muted', label: '看过的节点' },
  ]}
  legendNote="三层、每步两个候选；节点里的数是前缀的分（到这一步为止 PRM 步级分的 min），MCTS 面板里是访问次数 / 平均价值；虚线框是被剪掉或刚展开的节点，变淡的是没看到的；最下面 ✓ 是答对"
  corner="方法"
  mobile="stack"
  columns={[
    { label: '打分对象', hl: 'score' },
    { label: '需要的模型' },
    { label: '剪枝时机', key: true, hl: 'keep' },
    { label: '被钻空子的位置' },
  ]}
  rows={[
    { name: 'Best-of-N', cells: ['完整解答', 'policy + ORM 或 PRM', '不剪，最后挑', '验证器打高分的错解'] },
    { name: 'beam search', cells: ['每一步的前缀', 'policy + PRM', '每一层', 'PRM 偏爱的短前缀'] },
    { name: 'MCTS', cells: ['新展开的节点', 'policy + PRM 或 value', '按 UCT 少访问', 'value 估错的分支'] },
  ]}
>
  <ComparePanel name="Best-of-N" note="4 条完整解答里挑">
    <SearchTree kind="bon" />
  </ComparePanel>
  <ComparePanel name="beam search" note="宽度 2，每层剪枝" from="打分提前到每一步">
    <SearchTree kind="beam" />
  </ComparePanel>
  <ComparePanel name="MCTS" note="第 6 次迭代" from="不剪，按 UCT 分配">
    <SearchTree kind="mcts" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到 Best-of-N 叶子下面的分上（手机上点一下），这些分、读数的一行、表格的「打分对象」一列和下面代码里 `best_of_n` 的一行一起高亮；移到 beam search 保留的节点上，「剪枝时机」一列和代码里排序的一行高亮；MCTS 的 UCT 分和回传箭头也各连着代码里的一行。

示意：树和分数都是假设的，最终答案正确的是右边的两条。MCTS 面板画的是用本页「手撕」一节的 `mcts` 跑到第 6 次迭代时的状态，$c = 1$，新节点的估值取它的前缀分。

  </Fragment>
</Compare>

## 推导

**Best-of-N。** 采 $y_1, \dots, y_N$，验证器的分是 $r(y_i)$：

$$
\hat y = \arg\max_i\, r(y_i)
$$

加权 Best-of-N 按最终答案 $a(y_i)$ 分组，把分加起来：

$$
\hat a = \arg\max_a \sum_i r(y_i)\,\mathbb{1}[a(y_i) = a]
$$

$r \equiv 1$ 时是多数投票（见「Self-consistency 与投票聚合」那一页）。

**beam search。** 前缀 $y_{\le t}$ 的分用 PRM 的步级分聚合，本页取 min：

$$
s(y_{\le t}) = \min_{j \le t}\, p_j
$$

每一层把保留的 $k$ 个前缀各展开若干个候选，按 $s$ 排序，只留前 $k$ 个。$k = 1$ 是贪心，$k$ 不小于一层的候选总数时等于穷举。2408.03314 的做法是每一步采 $N$ 个候选、留前 $N/M$ 个、每个再续写 $M$ 个；往前多看 $k$ 步再打分的 lookahead search 是它的推广，成本约乘上 $k+1$。

**MCTS。** 每个节点 $v$ 记访问次数 $N(v)$ 和价值之和 $W(v)$，平均价值 $Q(v) = W(v)/N(v)$。一次迭代：

1. **选择**：从根开始，每次在子节点里选 UCT 最大的，$u$ 是父节点：

   $$
   \text{UCT}(v) = Q(v) + c\sqrt{\frac{\ln N(u)}{N(v)}}
   $$

   没访问过的子节点 $N(v) = 0$，UCT 记为无穷大，先被选。AlphaGo、AlphaZero 用的 PUCT 把探索项乘上 policy 给这一步的先验概率 $P(v)$：

   $$
   Q(v) + c\,P(v)\,\frac{\sqrt{N(u)}}{1 + N(v)}
   $$

2. **扩展**：选到第一个没访问过的节点，把它加进树。
3. **估值**：给新节点一个值，可以用 value 模型、PRM 的前缀分，或者从它往下续写到底看答案对不对（rollout）。
4. **回传**：沿着选择的路径，每个节点 $N$ 加 1、$W$ 加上这个值。

探索系数 $c$ 越大，访问少的分支越容易被选；$c = 0$ 时只看平均价值，可能一直困在一开始看起来好的分支上。

<Callout type="warn">
三种做法都只能挑出验证器认为好的解答。验证器在中间步上的分不准时，beam search 会过早剪掉对的前缀、MCTS 会把访问集中到估错的分支；在开放式任务上，reward model 和真实质量的相关可能很弱（见「Test-time compute scaling：顺序、并行与搜索」那一页的面试追问）。
</Callout>

## 手撕

下面实现 Best-of-N、PRM 引导的 beam search、UCT 和 MCTS 的一次次迭代，都是纯 Python，前缀的分复用「PRM vs ORM」那一页的 `prm_aggregate`。测试用本页图里的树：宽度 1 等于贪心、答错；宽度足够时等于穷举的最优解；取 min 的 beam search 不会被最后一步的高分骗到；UCT 先选没访问过的子节点，$c$ 越大越偏向探索；第 6 次迭代的结果和图里一致。带琥珀色竖线的行和上面的图联动。

<AnnotatedCode src="reasoning/bon_beam_mcts.py" region="main" />
````

- [ ] **Step 8: 登记缩写**

`src/data/glossary.ts`，在 `AIME` 那一条后面（也就是 Task 4 加的 `GPQA` 那一条前面）加三条：

原文：

```ts
    { term: 'AIME', full: 'American Invitational Mathematics Examination', zh: '美国数学邀请赛', desc: '美国的高中数学竞赛，答案都是 0 到 999 的整数；常用某一年的 30 道题（如 AIME 2024）评测数学推理。' },
```

改成：

```ts
    { term: 'AIME', full: 'American Invitational Mathematics Examination', zh: '美国数学邀请赛', desc: '美国的高中数学竞赛，答案都是 0 到 999 的整数；常用某一年的 30 道题（如 AIME 2024）评测数学推理。' },
    {
      term: 'MCTS',
      full: 'Monte Carlo Tree Search',
      zh: '蒙特卡洛树搜索',
      desc: '在搜索树上反复做四件事：按 UCT 或 PUCT 选择、展开一个新节点、估值（value 模型、PRM 或 rollout）、沿路回传，让访问集中到更有希望的分支上。',
      topic: 'bon-beam-mcts',
    },
    {
      term: 'UCT',
      full: 'Upper Confidence bounds applied to Trees',
      zh: '树上的置信上界',
      desc: 'MCTS 的选择规则：平均价值 Q 加上探索项 c·√(ln N_父 / N)，访问少的子节点探索项大，没访问过的先选。',
      topic: 'bon-beam-mcts',
    },
    {
      term: 'PUCT',
      full: 'Predictor + Upper Confidence bounds applied to Trees',
      zh: '带先验的 UCT',
      desc: 'AlphaGo、AlphaZero 用的选择规则：探索项乘上 policy 给这一步的先验概率 P，Q + c·P·√N_父 / (1 + N)。',
      topic: 'bon-beam-mcts',
    },
```

- [ ] **Step 9: prm-orm、test-time-scaling、self-consistency 的指向和反向链接**

`src/content/topics/alignment-rl/prm-orm.mdx`，`prm-in-rl` 的答案里「用在测试时」那一条（5a 写的文字，之后没有改过）：

原文：

```mdx
在推理过程中剪枝。这部分不在本页展开。
```

改成：

```mdx
在推理过程中剪枝，见「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页。
```

同一个文件的 `related`（`updated` 不改，Design decision 15）：

原文：

```mdx
related: [reward-models, rlvr]
```

改成：

```mdx
related: [reward-models, rlvr, bon-beam-mcts]
```

`src/content/topics/reasoning/test-time-scaling.mdx`，推导一节 compute-optimal 一段的最后（Task 6 写的文字）：

原文：

```mdx
搜索怎样用 PRM 剪枝，见「PRM vs ORM」那一页的步级打分；
```

改成：

```mdx
PRM 怎样给每一步打分见「PRM vs ORM」那一页，搜索怎样用它剪枝、MCTS 怎样分配访问见「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页；
```

同一个文件的 `related`：

原文：

```mdx
related: [chain-of-thought, self-consistency]
```

改成：

```mdx
related: [chain-of-thought, self-consistency, bon-beam-mcts]
```

`src/content/topics/reasoning/self-consistency.mdx`：

原文：

```mdx
related: [chain-of-thought, test-time-scaling]
```

改成：

```mdx
related: [chain-of-thought, test-time-scaling, bon-beam-mcts]
```

`tests/e2e/test-time-scaling.spec.ts`，查指向的那个测试多查一页：

原文：

```ts
'「PRM vs ORM」那一页'])
```

改成：

```ts
'「PRM vs ORM」那一页', '「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页'])
```

- [ ] **Step 10: 跑 E2E**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/bon-beam-mcts.spec.ts tests/e2e/test-time-scaling.spec.ts tests/e2e/self-consistency.spec.ts tests/e2e/prm-orm.spec.ts`
Expected：`42 page(s) built`；`40 passed`（四个 spec 都没有跳过的测试）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 11: README**

`README.md`，联动 key 清单（Task 6 加的 test-time-scaling 那一段后面）：

原文：

```markdown
mlp-backprop 的计算图节点
```

改成：

```markdown
bon-beam-mcts 的 `score`（Best-of-N 叶子下面的分、读数的一行、表格的「打分对象」一列和 `best_of_n` 的 return 一行）、`keep`（beam search 保留下来的节点、读数的一行、「剪枝时机」一列和 `beam_search` 里排序的一行）、`uct`（MCTS 面板的 UCT 分、读数的一行和 `uct_score` 的 return 一行）、`backup`（回传的箭头、读数的一行和 `mcts` 里回传的两行）；mlp-backprop 的计算图节点
```

同一个文件，现有解法的清单，在 `coding/mlp_backprop.py` 那一条前面（也就是 Task 6 加的 `reasoning/test_time_scaling.py` 那一条后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`reasoning/bon_beam_mcts.py`（Best-of-N、PRM 引导的 beam search、UCT 和 MCTS 的选择、估值与回传，纯 Python；从 `prm_orm` 导入 `prm_aggregate`）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Tests  455 passed (455)`（本任务不加单元测试）；pytest `250 passed`；`42 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`509 passed`、`11 skipped`（本页的 spec 10 个，samples 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 55、对比 30、计算 31、开放 28、手撕 25，共 169 题。

- [ ] **Step 13: 人工看一遍**

`npm run preview`，打开 `http://localhost:4399/reasoning/bon-beam-mcts/`：
- 1280 宽：三个面板左右排，箭头写「打分提前到每一步」「不剪，按 UCT 分配」。三个面板是同一棵树：
  - Best-of-N：4 个叶子下面写 .3、.2、.7、.1，.7 那条的路径是主色，下面一行 ✓ / ✗。
  - beam search：每层两个主色节点，剪掉的是虚线框，被剪掉的节点下面的子树变淡；读数第二行写宽度 1（贪心）答错。
  - MCTS：根写「N=5」，节点里是「访问次数/平均价值」，四条边上有 UCT 分（1.47、1.60、1.53、∞），新展开的节点是主色虚线框，旁边的虚线箭头往上回传；读数两行写 UCT 的比较和回传后的 N、Q。
  - 节点里的字、边上的 UCT 分都不和线、框重叠；图注是「示意」开头的一段。
- 维度表三行四列，「剪枝时机」一列是关键列；表格不出现横向滚动条。
- 鼠标移到 Best-of-N 叶子下面的分：这些分、它的读数、表格的「打分对象」一列和 `best_of_n` 的 return 一行高亮；移到 beam search 保留的节点：「剪枝时机」一列和 `beam_search` 排序的一行高亮；`uct_score` 的 return 一行让四个 UCT 分高亮，`mcts` 回传的两行让回传箭头高亮。
- 推导一节的公式没有被截断；`Callout` 是警示样式。
- 390 宽：三个面板上下排，树缩到屏幕宽度内，节点里的数字看得清；展开所有答案，页面没有横向滚动；代码块在自己的框里横向滚动。
- 暗色主题：主色路径、虚线框、变淡的子树和回传箭头都看得清。
- `MCTS`、`UCT`、`PUCT` 第一次出现时有虚下划线，弹框里没有「详解」链接（就是本页）。页面底部「相关知识点」有 test-time-scaling、self-consistency、prm-orm，三页底部都链回本页。prm-orm 的 `prm-in-rl` 里有指向本页的一句；本页 `search-bon` 里有指向「Reward hacking 与 RM 过优化」那一页的一句（reward-hacking 的 `related` 没有本页）。
- 首页：Reasoning 卡片写「4 个知识点 · 21 题」，手撕代码卡片写「27 个知识点 · 30 题」。`/reasoning/` 模块页按 order 列出四页。
- 看完 `Ctrl+C` 停掉，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: 提交**

```bash
git add solutions/reasoning/bon_beam_mcts.py solutions/reasoning/test_bon_beam_mcts.py tests/e2e/bon-beam-mcts.spec.ts src/content/topics/reasoning/bon-beam-mcts.mdx src/data/glossary.ts src/content/topics/alignment-rl/prm-orm.mdx src/content/topics/reasoning/test-time-scaling.mdx src/content/topics/reasoning/self-consistency.mdx tests/e2e/test-time-scaling.spec.ts README.md
git commit -m "feat: bon-beam-mcts topic with Best-of-N, beam search and MCTS solutions, tests and E2E; link it from prm-orm, test-time-scaling and self-consistency"
```


---

## 依赖 5d 的原文

本计划的 25 处「原文 / 改成」里，**没有一处的原文是 5c 或 5d 写的或改过的**：
- README 的三个锚点（`  - \`MlpBackpropStepper\`（`、`mlp-backprop 的计算图节点`、`` 、`coding/mlp_backprop.py`（NumPy ``）和 `重名会盖掉真正的模块。` 是第一阶段写的；
- `pytest.ini` 的 `addopts = -q` 是第一阶段写的；
- glossary 的 `AIME` 一条、prm-orm 的「在推理过程中剪枝。这部分不在本页展开。」和 `related: [reward-models, rlvr]` 是 5a 写的，5b–5d 都没有改过；
- 其余的原文都是本计划前面的任务写的。

计划作者在 5d 终态的副本（叠了 `main` 的 `fbcd263`）和 `main` 的 `fbcd263` 上都确认过前三类原文恰好出现一次。5d 的三份事实核对修正只改 5d 自己的三页、三张图和 README 里 5d 那几条的文字，不碰这些锚点。

和 5d 的状态有关、但不是原文的有 5 处，执行时按「对不上时」一列处理，不要猜着改别处：

| # | 任务 | 文件 | 依赖 5d 的什么 | 对不上时 |
|---|---|---|---|---|
| 1 | Task 8 Step 6、7 | `bon-beam-mcts.mdx`（`search-bon` 的答案）、`tests/e2e/bon-beam-mcts.spec.ts`（第 4 个测试查指向的清单） | 5d 的页面标题「Reward hacking 与 RM 过优化」（前置条件的 `grep` 查了它） | 用 `grep -n "^title:" src/content/topics/alignment-rl/reward-hacking.mdx` 查实际的标题，页面和 spec 两处一起改成「〈实际标题〉」那一页 |
| 2 | Task 8 Step 7 | `bon-beam-mcts.mdx`（`search-bon` 的答案） | 和 reward-hacking 页的说法一致：Best-of-N 的 KL 常用的闭式解是 $\log n - (n-1)/n$，2401.01879 证明它只是上界，真实质量随 $n$ 先升后降 | 5d 的修正（`p5d-reward-hacking-amendments.md` 的 H10）只是补充了闭式解什么时候准，和这句话不矛盾，不用改。reward-hacking 页如果不再说「上界」，就把括号里的话改成和它一致，并告诉控制方 |
| 3 | Task 1、3、5、7 的 Step 8，Task 2、4、6、8 的 README 一步 | `README.md` | 新的条目加在三个第一阶段的锚点前面；5d 的条目（`RewardHackingExplorer`、reward-hacking 的联动 key、`reward_hacking.py`）在 5d 的计划里加在这些锚点前面，所以 6a 的条目排在 5d 的后面 | 锚点不变，替换照做；排序不同只是顺序问题，不用调整。锚点找不到或不止一处时停下，找控制方 |
| 4 | 全部任务 | — | 基线的数字（Vitest 62 / 427、pytest 230、37 页、E2E 459 + 11、题库 148）是在 5d 终态的副本上量的 | 5d 合并后的实际数字不同时，按增量平移（见「预期的数字」）。各任务「跑 E2E」一步的个数包括 chain-of-thought、self-consistency、test-time-scaling、prm-orm 的 spec；有人给 prm-orm 的 spec 加了测试，数字跟着变，0 failed 才是要求 |
| 5 | Task 2、4、8 的「登记缩写」 | `src/data/glossary.ts` | 5d 只登记了 `TIS`、`MIS`，没有登记 `CoT`、`GPQA`、`MCTS`、`UCT`、`PUCT` | 开始前 `grep -n "term: 'CoT'\|term: 'GPQA'\|term: 'MCTS'\|term: 'UCT'\|term: 'PUCT'" src/data/glossary.ts` 应该没有输出；已经有了的那一条不要重复加，找控制方确认 `desc` 和 `topic` 用哪一版 |

## Self-review

**需求覆盖：**

| 需求 | 在哪里 |
|---|---|
| D24、D25：reasoning 模块的第 1 份计划，四个知识点 chain-of-thought（order 1，5 题，Compare）、self-consistency（2，5 题，Explorable，必做手撕）、test-time-scaling（3，6 题，Compare，可选手撕）、bon-beam-mcts（4，5 题，Compare，必做手撕），共 21 题 | Task 2、4、6、8；Design decision 1 |
| 新模块要做的事（首页卡片、模块页、题库和 coding 汇总、E2E 的站点级数字） | Design decision 2；`modules.yaml` 已有 reasoning，不改代码；chain-of-thought 的 spec 从首页点进模块页；`content.ts` 自动算数字；Task 4 的 `pythonpath` |
| D 表的图：CoT 的串行深度、投票准确率的 Explorable、三种花法、同一棵树上的三种搜索，以及各自的维度表 | Task 1、3、5、7；Design decision 4–7 |
| D 表的手撕：答案归并复用 `rlvr.py`、多数投票、加权投票、`F2R`、精确的投票准确率；按难度分配预算（测试：等于穷举、均匀不是最优）；beam search 和 Best-of-N 复用 `prm_aggregate`、UCT（测试：宽度 1 是贪心、宽度足够是穷举、未访问的先选、$c$ 越大越探索） | Task 4、6、8；Design decision 8 |
| 前沿文件「6a」一条的反向链接：prm-orm 的指向和 `related`、reward-models 的可选指针、reward-hacking 的一句链接 | Task 8 Step 9；Design decision 12（reward-models 不加，理由写在那里） |
| 建议的 `related` 里属于 6a 的部分，双向、最多 8 个 | Design decision 11；每个任务两边一起改，构建和 `samples.spec.ts` 都查 |
| 维度表在 1280 宽下至少 30px 余量，390 宽不横向溢出 | 「维度表和公式的余量」：332、156、140px，prm-orm 127px 不变；smoke 测试逐页检查，四个 spec 都调用 `expectFiguresFit` |
| 公式宽度：1280 宽不截断、不用 `\qquad` 连式子、答案里的公式短、390 宽展开全部答案不溢出 | 「维度表和公式的余量」：被截断 0 个，最小余量 439px；390 宽溢出 0 |
| 缩写登记 `MCTS`、`UCT`、`PUCT`、`AIME`、`GPQA`（`AIME` 已有），不写 `TTS`、`LRM`、`OPD`、`SC`、`BoN`，方法名和模型名放进反引号 | Design decision 10；Task 2、4、8 的「登记缩写」；构建检查兜底（演练时用 `grep` 查过这五个词都没有出现在反引号外面） |
| 措辞（乘上、「〈页面标题〉」那一页、本页「…」一节、对比题的开头、不写「下一题」、公式放进 `$…$`） | Global Constraints；页面内容按这些规则写好（演练时用 `grep` 查过「下一题」「缩小」「少 … 倍」，每一处「一节」前面都是「本页」） |
| 文字颜色只用 `--text`、`--text-2`、`--accent`、`--warn-text` | 四节 CSS 里的文字只用这四个，加上主色方块上的 `--on-accent`（见「已知的取舍」第 2 条） |
| 论文年份用 arXiv 年份；2026 年 6 月以后的只用摘要和前沿文件、只放进面试追问；限定词照搬；keyPoint 带 arXiv 号 | Design decision 14；「核对过的数字」 |
| Explorable 的数据在 `src/lib/` 里精确计算，图注写「示意」 | Task 3（`vote-accuracy.ts`，和 Python 用同一个公式，蒙特卡洛核对）；四张图的图注里都有一段以「示意」开头 |
| 指向 6b、6c 的页面只写纯文字，「6a 决定」列出 6b、6c 要补的 | Design decision 12、13；`batch1-conventions.md` 的「6a 决定」 |
| 代码标注（`@step`、`@hl`、`@region`，⚠️ / 💡 单独一行），每页的 `data-hl` key 不重复 | Design decision 8、9；三个解法页的 spec 数段、数 ⚠️ / 💡、数 `@hl` 行 |
| 改文件之前备份到 /tmp，不用 `git checkout` 恢复 | Global Constraints 的「Python」一条；每个「确认测试抓得住典型的错误」一步先 `cp` 再 `cmp` |
| 不新增依赖；每个任务按 typecheck → vitest → test:py → build → E2E 全量检查，给出预期的数字；`reviewed: false`、`updated: 2026-12-16`；每个任务一个提交 | Global Constraints；「预期的数字」；四个新页面的头部；每个任务的最后一步 |
| E2E 端口 4399，不碰 4321 | Global Constraints；每个 E2E 步骤后都有 `lsof` 检查 |

**占位符扫描：** 计划里没有留给执行者补的空（没有「类似 Task N」「自行补充」「之后再定」这类写法）；每个新文件给出完整内容，每处修改给出原文和改成。生成计划时用到的内部标记已经全部展开。

**名字和类型一致性：**
- 组件和属性：`CotPanel({ kind: 'direct' | 'cot' })`、`VoteExplorer` / `VoteCurves({ p, q, n })`、`TtsPanel({ kind: 'seq' | 'par' | 'search' })`、`SearchTree({ kind: 'bon' | 'beam' | 'mcts' })`，在组件、单元测试、MDX、E2E 和 README 里写法一致。
- 滑块的名字（`p（正确）`、`q（错误）`、`N`）在组件和 E2E 的 `getByRole('slider', { name })` 里一致。
- 联动 key 见「联动 key」表；每个 `@hl` 行在 E2E 里都有对应的计数，代码行的原文和解法文件逐字一致（演练时 E2E 通过）。
- 解法之间不互相导入；`self_consistency.py` 只导入 5a 的 `rlvr.is_equiv`，`bon_beam_mcts.py` 只导入 5a 的 `prm_orm.prm_aggregate`。`src/lib/vote-accuracy.ts` 和 `vote_accuracy`、`src/lib/search-tree.ts` 和 `bon_beam_mcts.py` 是同一个算法的两份实现，测试锁定的数字相同（0.6576；第 6 次迭代的 UCT 1.4658 / 1.5971、$Q = 0.5667$）。
- 「确认测试抓得住典型的错误」里的失败个数和测试名是在演练副本上逐条改、逐条跑得到的；Vitest 按单个文件写，pytest 按单个测试文件（`npm run test:py -- <文件>`）写，所以和当时的总数无关。
- 页面标题在别的页面里引用时和头部的 `title` 逐字一致（Global Constraints 列出了八个）。
- 演练方式：在 5d 终态的副本（叠了 `fbcd263`）上逐个任务实现、逐个跑完整检查，每个任务一个提交；计划里的新文件内容直接取自这些提交，25 处「原文 / 改成」都由脚本在上一个提交的文件上逐条替换、和这个提交的文件逐字比对过（0 处不同）。四个「写失败的 E2E」是在各自的前一个提交上加入新的 spec 跑出来的（12、10、10、10 failed）。

**已知的取舍：**
1. **self-consistency 的对比题。** 前沿文件 D 节说只有 Compare 页写对比题，但 D 表给 self-consistency 5 题，5d 也在两张 Explorable 上各写了一道对比题。`sc-compare` 只比图里的两组参数和三条曲线，题干以「对照本页「图示」一节，…」开头。如果审核要求 Explorable 页不写对比题，把它改成一道「概念」题（id 和题数不变），E2E 里「↑ 回看图示对比」的断言要一起删。
2. **`--on-accent`。** Task 5 的 `.tts__node--kept .tts__score` 是写在主色方块上的分，用 `--on-accent`；这是 `Block` 通用规则（`.viz-block.viz-tone-accent .viz-block__label`）用的同一个组合，5d 的 Global Constraints 也列了它，`contrast.test.ts` 不用改。严格按「只用四个文字颜色」的话，只能把分移到方块外面，图会变挤，没有这样做。
3. **`F2R` 的计算题用的是本页的玩具模型。** 0.648 和 4.96 条是在「一个错误答案、其余都只出现一次」的模型下算的，答案里写了这个优势依赖错误答案很分散；论文里的数字（2.64 条、79.5%）是真实模型上的，两者不能直接比。
4. **CoT 的串行深度写 $L\times(T+1)$，前沿文件 D 表写 $L\times T$。** 这里把答案也算一个生成的 token，和图里的 4 → 12 层、计算题的 $32 \times 201$ 一致。
5. **2612.23018 的日期对不上**（前沿文件 E13：arXiv 记的日期是 2026-10-07）。arXiv 上能查到这篇，摘要和页面上的说法一致，所以留在 papers 里，`year` 是 2026；正文只用了它的「Boltzmann 加权投票族」这一个说法。核对时如果认为不可靠，删掉 `sc-impl` 里的那一句和 papers 里的这一条。
6. **2407.21787 的「几百条」**来自摘要；正文的贡献列表写的是「约 100 条」。页面用摘要的说法。
7. **只读了摘要的结论**见 Design decision 14；措辞照摘要和前沿文件，没有增补数字。最需要核对的是 2408.03314 的 beam search 细节（每步采 $N$ 个、留 $N/M$ 个、每个续写 $M$ 个，`search-impl` 前的推导一节，计划作者凭记忆写的，子代理的报告里没有覆盖）、2501.04519 的几个数字、2610.23213 的「14 组里 12 组」「17%」「47.2%」、2608.11403 的两个百分比、glossary 里 GPQA Diamond 的「198 道」（没有核对过原文）。
8. reward-models 的可选指针没有加（Design decision 12）。如果审核要加，在 reward-models 讲 Generative Verifiers 的 Best-of-N 数字的那一句后面加「推理时怎样用验证器挑答案、剪枝，见「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页」，`related` 不改，reward-models 的 spec 不用改。
9. bon-beam-mcts 的 MCTS 面板用前缀分当估值（不是 rollout，也不是 value 模型），图注和 `mcts` 的 💡 写明了。PUCT 只在 keyPoint、推导一节的一句和 glossary 里讲，图里不画先验。
