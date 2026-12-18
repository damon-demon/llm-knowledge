# Plan 9a：MDP 与 Bellman 方程、TD 学习与 Q-learning、探索与多臂老虎机 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 6 批（D100：`rl-basics` → `rl-gym` → `pretraining`）的第一份计划，也是 `rl-basics` 模块三份计划（9a、9b、9c）的第一份。9a 写 order 1–3 的三页：MDP 与 Bellman 方程、TD 学习与 Q-learning、探索与多臂老虎机，共 17 题（价值和动态规划这一段）。另外按前沿文件 D 节之后「9a」一条，从 ppo-clip-gae（第 2 批）、bon-beam-mcts、rl-reasoning-boundary（第 3 批）各加一句指过来，bon-beam-mcts、rl-reasoning-boundary 的 `related` 加上 exploration-bandits（被改的页面都是 `reviewed: false`）。

本计划登记四个缩写：`MDP`（`topic: 'mdp-bellman'`，Task 2）、`DQN`、`SARSA`（`topic: 'td-q-learning'`，Task 4）、`UCB`（`topic: 'exploration-bandits'`，Task 6）；已有的 `RL` 加 `topic: 'mdp-bellman'`（Task 2），`TD` 加 `topic: 'td-q-learning'`（Task 4）。新建 `src/content/topics/rl-basics/` 和 `solutions/rl-basics/` 两个目录。做完以后 rl-basics 模块有 3 个知识点、17 道题，首页「RL 基础」的卡片从灰色的「待补充」变成链接。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「9a 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-17-plan-9a-mdp-td-bandits.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `mdp-bellman`（MDP、回报与 Bellman 方程） | 1 | Stepper（`MdpBellmanStepper`，7 步，示意）：4 × 4 的网格（终点 +1、陷阱 −1、每步 −0.04、走偏 0.1 + 0.1、$\gamma = 0.9$），同步的值迭代 $V_0 = 0$ → $V_1$ → $V_2$ → $V_5$ → $V^*$，读数是 Bellman 残差、到 $V^*$ 的误差和 $\gamma^k$ 的上界，再画贪心策略；然后是词表 {a, b}、长度 3 的确定 token 树，叶子上是结果奖励，从叶子倒推，和均匀策略对比 | 必做，NumPy：`mdp_bellman.py`（`gridworld`、`policy_evaluation`、`value_iteration`、`greedy`、`policy_iteration`、`backward_induction`） | 6 |
| `td-q-learning`（TD 学习、Q-learning 与 DQN） | 2 | Explorable（`RandomWalkExplorer`，示意）：Sutton & Barto 例 6.2 的 5 个状态的随机游走；滑块是做法（蒙特卡洛、TD(0)、TD(λ)）、步长 $\eta$、λ、回合；左边是第 1 次运行的估计和真值，右边是 100 次固定种子的运行平均的 RMS 误差，两条参照 | 必做，NumPy：`td_q_learning.py`（`mc_episode`、`td0_episode`、`td_lambda_episode`、`lambda_returns`、`offline_td_lambda`、`epsilon_greedy`、`td_control`、`max_bias`）和 `mulberry32.py` | 6 |
| `exploration-bandits`（探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling） | 3 | Explorable（`BanditExplorer`，示意）：5 只伯努利手臂（μ = 0.1 到 0.9）；滑块是策略、ε、$c$、步数；左边是 50 次固定种子的运行平均的累计伪 regret 和三条参照，右边是每只手臂被拉的比例，读数加 Auer 等的上界 | 必做，纯 Python + NumPy：`exploration_bandits.py`（`epsilon_greedy`、`ucb1`、`thompson_bernoulli`、`run_bandit`、`regret`、`auer_bound`、`lai_robbins`） | 5 |

**Architecture:**
- **Task 1、3、5 是三张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `MdpBellmanStepper` 是 Stepper（`client:visible`），画图的是命名导出的 `MdpBellmanFigure({ step })`；`RandomWalkExplorer`、`BanditExplorer` 是 Explorable（`client:visible`），画图的是 `RandomWalkPlot({ method, eta, lam, n })`、`BanditPlot({ strategy, eps, c, horizon })`。单元测试直接渲染这三个，不经过按钮和滑块。
- **带种子的随机数（站点上第一次用）。** Task 3 新建 `src/lib/mulberry32.ts`，Task 4 新建 `solutions/rl-basics/mulberry32.py`，两边逐位相同，测试成对地锁种子 1 的前 5 个数和种子 2026 的前 3 个数。随机游走和老虎机都用它：第 r 次运行（r 从 0 数）用种子 r + 1，TS 和 Python 按同样的顺序取数，第 1 次运行的每一步都一致。别的数（值迭代、倒推、上界和下界的常数）都按公式精确算。
- **Task 2、4、6 各写一个知识点：** 解法和 pytest（`solutions/rl-basics/`）、内容（MDX，`src/content/topics/rl-basics/`）、E2E，以及已有页面的指向和 `related`。代码里带 `@hl` 的行和图联动。`td_q_learning.py` 从 `mulberry32.py` 导入，`exploration_bandits.py` 从 `mulberry32.py` 和 `td_q_learning.py`（`normal`）导入：pytest 按测试文件所在的目录找同目录的模块，`pytest.ini` 不用改。
- **模块从 0 页变成 3 页：** Task 2 写完第一页以后，构建多出模块页 `rl-basics/`（76 → 78 页），首页「RL 基础」的卡片从灰色的「待补充」变成链接；模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算，不用改（`tests/e2e/home.spec.ts` 用 `rl-gym` 当空卡片的例子，不受影响）。要跟着改的只有 Task 2 写的 `tests/e2e/mdp-bellman.spec.ts`（Task 4 改 `#related a` 的断言）。
- **已有页面只加指向、改 `related`：** 一共 24 处「原文 / 改成」。
  - 19 处的原文在 9a 开始以前就在 `main` 上，锚在 11 个位置上：README 的三个固定位置（图组件清单、联动 key 清单、现有的解法）各用 3 次，`src/data/glossary.ts` 的词条列表末尾用 3 次、`RL`、`TD` 两条各 1 次，ppo-clip-gae 的一句、bon-beam-mcts 的一句和 `related`、rl-reasoning-boundary 的一句和 `related` 各 1 次。
  - 另外 5 处的原文是本计划写的（mdp-bellman 的两句、`papers:` 前面的位置、Task 4 加的 `related` 和 Task 2 写的 spec 的一行）。
  - 前一类在末尾「依赖已有页面的原文」一节逐条列出，每条都给了对不上时怎么办。`src/styles/viz.css` 另有 3 处「末尾追加」（Task 1、3、5），不用原文。
- **缩写和 `related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改；反向链接排在新页面写好以后。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy（都是已有的依赖）。三个解法不 import `torch`；计划作者本机的 Python 带 torch 2.12，CI 是 Python 3.13、numpy 2.5.5、pytest 9.2.0、torch 2.15.0，两边都跑过，结果一样。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 rl-basics 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Stepper、Explorable）、§7.3 对比规则、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch6-rl-basics-frontier.md`。相关的条目：
  - A 节：A1 mdp-bellman、A2 td-q-learning、A3 exploration-bandits，以及它们引用的 B、C 条目（B6 的 ExpDis、TGRL，B7 的 2606.00151，C 节的 Modularized RL 综述等）。
  - D 节：表格的第 1–3 行和表格之后的说明（9a 的反向链接、建议的 `related`、题目 id 前缀 `mdp-`、`tdq-`、`bandit-`、解法文件名、共用的随机数生成器、写作口径、要核对的 [记忆] 条目）。
  - E 节（D101：全部按建议执行）：E4（已有页面只加一句）、E5（缩写）、E6（记号）、E7（顺序）、E8 和 E16（2026 年 6 月以后的论文只放面试追问，带作者自己的限定）、E11（日期和出处）、E12（两个 ReMax）、E13（对比题）、E14（示意数据和随机数）。
- 第 1 批约定和 5a–8d 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5c 审核后确认的事实」里的公式宽度规则、「6a」到「8c 审核后确认的事实」、「8a 决定」到「8d 决定」，以及「8d 审核后确认的事实（下一批起照用）」）。
- 上一份计划：`docs/superpowers/plans/2026-12-17-plan-8d-quant-moe.md`，格式和检查顺序与本计划一样；新模块的第一份计划可以对照 `docs/superpowers/plans/2026-12-17-plan-8a-prefill-flash-paged.md`（模块页、首页卡片从空到有、新的解法目录）。
- 内容范例：`src/content/topics/alignment-rl/ppo-clip-gae.mdx`（GAE、TD 误差的写法）、`src/content/topics/reasoning/bon-beam-mcts.mdx`（UCT 的写法）、`src/components/viz/Stepper.tsx`、`src/components/viz/Explorable.tsx`、`src/components/viz/KlEstimatorExplorer.tsx`（Explorable 的写法）。

**前置条件和分支：** 8d 已经合进 `main`（`bef3ab0`，CI 修正后部署）；`plan-9a-mdp-td-bandits` 分支在它上面多了一个改总 spec 的文档提交（`2930635`，23 个模块、mid-training 的两页、system-design 一行）。本计划提交在这个分支上，执行也在这个分支上。计划作者演练和重放用的 base 就是 `2930635`。开始前确认：

```bash
git switch plan-9a-mdp-td-bandits
test -f docs/superpowers/plans/2026-12-17-plan-9a-mdp-td-bandits.md && test ! -e src/content/topics/rl-basics && test ! -e solutions/rl-basics && test ! -e src/lib/mulberry32.ts && test ! -e src/lib/mdp-bellman.ts && grep -q "^- id: rl-basics$" src/content/modules.yaml && grep -q "^title: PPO 细节：clip、GAE 与 value model$" src/content/topics/alignment-rl/ppo-clip-gae.mdx && grep -q "^title: Best-of-N、PRM 引导的 beam search 与 MCTS$" src/content/topics/reasoning/bon-beam-mcts.mdx && grep -q "^title: RL 能否扩展推理能力：pass@k 之争$" src/content/topics/reasoning/rl-reasoning-boundary.mdx && [ "$(grep -c '^reviewed: false$' src/content/topics/alignment-rl/ppo-clip-gae.mdx src/content/topics/reasoning/bon-beam-mcts.mdx src/content/topics/reasoning/rl-reasoning-boundary.mdx | grep -c ':1$')" = 3 ] && grep -q "term: 'RL'" src/data/glossary.ts && grep -q "term: 'TD'" src/data/glossary.ts && grep -q "term: 'UCT'" src/data/glossary.ts && ! grep -q "term: 'MDP'\|term: 'DQN'\|term: 'SARSA'\|term: 'UCB'" src/data/glossary.ts && [ "$(grep -c 'mdb__\|rwx__\|bdx__' src/styles/viz.css)" = 0 ] && echo "ready for plan 9a"
```

Expected：打印 `ready for plan 9a`。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：三页各一道（E13）。** `mdp-pi-vi`（策略迭代与值迭代）、`tdq-mc-td`（蒙特卡洛与 TD(0)）、`bandit-ucb-ts`（UCB 与 Thompson sampling）都是 Stepper 或 Explorable 页的，照 6a–8d 的做法。题干都以「对照本页「图示」一节，」开头，只比图里画出来、拖得出来的东西（值迭代的残差和轮数、策略迭代的 3 次求解；两种做法的曲线和步长；两种策略的 regret 和拉最好的手臂的比例）。**要用户在批次审核时确认这三道**：不同意的话改成「概念」题（id、题数不变），对应 spec 里「↑ 回看图示对比」的计数（`.qi__fig`）和 `data-type="对比"` 的计数改成 0。
2. **任务顺序、order 和前缀（E7）。** `MdpBellmanStepper`（Task 1）→ mdp-bellman（2）→ `RandomWalkExplorer` 和 `mulberry32`（3）→ td-q-learning（4）→ `BanditExplorer`（5）→ exploration-bandits（6）。order 按前沿文件 D 表：1、2、3。mdp-bellman 最先（定义 $V$、$Q$、$A$、$\gamma$ 和「LLM 是确定转移的 MDP」）；td-q-learning 在 exploration-bandits 之前（ε-greedy 先出现在 Q 的估计上，`exploration_bandits.py` 用 `td_q_learning.py` 的 `normal`）。题目 id 前缀 `mdp-`、`tdq-`、`bandit-`；CSS 前缀 `mdb__`、`rwx__`、`bdx__`（开始前的检查确认 `viz.css` 里没有这三个前缀）。
3. **网格和 token 树（Task 1、2）。** 网格 4 × 4，终点在第 0 行第 3 列（走进去得 +1）、陷阱在它下面（−1），别的每走一步 −0.04；想走的方向成功 0.8，向两侧走偏各 0.1，撞墙留在原地；$\gamma = 0.9$。值迭代是同步的（每一轮都用上一轮的 $V$，页面和测试都写明；in-place 的版本 $V_1$ 不一样，测试会失败）。$V^*$ 用残差小于 $10^{-13}$ 的结果当真值，读数是残差、到 $V^*$ 的误差和 $\gamma^k \|V_0 - V^*\|_\infty$。token 树的词表是 {a, b}、长度 3，8 个叶子的结果奖励是编的，转移是确定的，倒推和穷举一样。
4. **随机游走和老虎机的设定（Task 3、5）。** 随机游走照 Sutton & Barto 例 6.2：从 C 开始，左右各 0.5，右端 +1，不折扣，真值 1/6 到 5/6，估计从 0.5 开始；蒙特卡洛是常数步长、每次访问、回合结束才更新，TD(0) 和 TD(λ)（累积迹）是在线的；RMS 误差先对 5 个状态平均、再对 100 次运行平均。老虎机的 5 只手臂 μ = 0.1、0.3、0.5、0.7、0.9；ε-greedy 的估计从 0 开始、并列取编号小的；UCB 先把每只手臂拉一次，之后用 $\hat\mu + c\sqrt{2\ln n / N}$，$n$ 是已经拉过的总次数（Auer 等 2002 图 1 的写法，$c = 1$ 是 `UCB1`）；Thompson sampling 从 Beta(1, 1) 起，Beta 用两个 Gamma 的比值抽，Gamma 用 Marsaglia–Tsang，正态用 Box–Muller。regret 是伪 regret（每步加 $\mu^* - \mu_{a_t}$，不是实际拿到的 0 或 1）。
5. **示意数据和孪生实现（E14）。** 三张图的数都在 `src/lib/` 里算出：网格和树按公式精确算，随机游走和老虎机按固定种子算。图注都有「示意」二字，两张随机的图写「固定种子、N 次运行的平均」，不当成期望曲线（exploration-bandits 的 `Callout` 写明平均值只是期望的估计，$c = 0$ 时单次运行可以是 2999）。每一页的解法和图用同一套规则（`mbHistory` 和 `mdp_bellman.value_iteration`，`rwRun` 和 `td_q_learning.walk_run`，`bdRun` 和 `exploration_bandits.run_bandit`），测试锁定同样的读数；每个「确认测试抓得住典型的错误」一步写了另一边对应的那个错误。图里的读数（0.792、0.054、222.7、18.3 等）是计划作者用这些代码算的，任务里写明，不当成论文的数。
6. **记号（E6）。** 回报写 $R_t$（不写 $G_t$，$G$ 在 GRPO 的页面上是组大小）；步长写 $\eta$，td-q-learning 的「推导」说一次 Sutton & Barto 写 α；$\delta_t$ 只表示 TD 误差；手臂数 $K$、次数 $N_t(a)$、探索系数 $c$（和 bon-beam-mcts 的 UCT 一样）、差距 $\Delta_a$；LLM 的动作写 $y_t$（mdp-bellman、exploration-bandits）。td-q-learning 不写 LLM 的 token，$y$ 在那一页只是 Q-learning、DQN 回归的目标（DQN 论文的写法），一页里一个意思。
7. **老虎机的横轴是线性的（9a 决定）。** 前沿文件 A3 的图写的是对数横轴；本计划改成按所选的步数线性缩放（0 到 100、……、0 到 5000）：前 100 步里 UCB 先把每只手臂拉一次、ε-greedy 的乱拉都看得清，5000 步时又能看出固定 ε 是一条斜线、Thompson sampling 几乎是平的。对数轴上 ε-greedy 的线性增长反而不明显。
8. **论文的数都核对过。** 前沿文件标 [记忆] 的条目都读了原文或出版方的页面；书和没有 arXiv 编号的论文按 doi 或出版方的页面引用（E11），见「核对过的数字」。页面里不写核对不了的数。
9. **缩写（E5，D101）。**
   - 登记 `MDP`（Task 2）、`DQN`、`SARSA`（Task 4）、`UCB`（Task 6）；`RL` 的 `topic` 改成 mdp-bellman（Task 2，原来没有），`TD` 的 `topic` 改成 td-q-learning（Task 4，第 1 批约定的「以后改过去」）。`UCT`、`PUCT`、`MCTS` 的 `topic` 保持 bon-beam-mcts，`GAE` 保持 ppo-clip-gae。新登记的缩写第一次出现时写出全称或中文：mdp-bellman「直觉」里写「MDP（Markov Decision Process，马尔可夫决策过程）」；td-q-learning「直觉」里写「SARSA（名字是一次更新用到的五个量……）」「DQN（Deep Q-Network，深度 Q 网络）」；exploration-bandits「直觉」里写「UCB（Upper Confidence Bound）」。
   - 正文里不写：`PG`、`IS`、`MC`、`ESS`、`OOD`、`EOS`、`NPG`、`PMD`、`CPI`、`GPI`、`DP`、`MLE`、`BC`、`POMDP`、`CG`、`MAB`、`PDL`、`DDQN`（蒙特卡洛、动态规划、策略迭代、Double DQN 写中文或全称）。`PI` 在词表里是 Position Interpolation，策略迭代只写中文。罗马数字不写（构建会拒绝）。每个页面任务的完整检查里有一条 `grep -nwE` 核对（论文标题里的不算），图的任务也查代码和 CSS 注释。
   - 只在反引号里写：`UCB1`（正则会把它整个抓出来，登记了 `UCB` 也不覆盖）、`ILQL`、`RTO`、`XPO`、`VPO`、`ExpDis`、`TGRL`、`RePPO`，以及模型名（`Llama-3-8B`、`DeepSeek-R1-Distill-1.5B`）。keyPoints 里的模型名也加反引号；`stats` 的 `label` 是纯文字，不加（D49）。
   - 方法名直接写：Q-learning、Double Q-learning、Double DQN、Thompson sampling、ReMax、ReVal、GRPO-λ、MuZero、Dyna。
   - 标题、`summary`、`stats` 的 `label` 和 `value`、词条的 `full` / `zh` / `desc` 是纯文字（D49）：没有 `$` 公式和反引号，也不能有没登记的全大写词；四条新词条的 `zh`、`desc` 都过了禁用词。
10. **指向和 `related`（9a 做完以后）。** mdp-bellman `[td-q-learning, exploration-bandits]`；td-q-learning `[mdp-bellman]`；exploration-bandits `[mdp-bellman, bon-beam-mcts, rl-reasoning-boundary]`（和前沿文件 D 节末尾建议的一致）。已有页面：bon-beam-mcts 加 exploration-bandits（Task 6），变成 4 个；rl-reasoning-boundary 加 exploration-bandits（Task 6），变成 4 个；ppo-clip-gae 只加一句指向 td-q-learning（Task 4），`related` 不改（最后一个位置留给 9b 的 actor-critic，D101）。指向 9b、9c 的页面（policy-gradient、baseline-advantage、actor-critic、importance-sampling、on-off-policy、trust-region、maxent-rl）和还不存在的模块（`rl-gym`、`pretraining`、`sft-peft` 等）只写纯文字，不加链接；9b、9c 再换成链接。
11. **2026 年 6 月以后的论文（arXiv 编号 2606 起）严格只放进面试追问（D36、E11、E8、E16）。**
    - 它们不出现在 keyPoints、stats、summary、正文的 `Callout`、「直觉」「推导」、图注和图里的文字里（D39）；只在题目答案里以「**追问：…**」开头的段落里出现，写成「2026 年的 2606.21943」，限定词照搬摘要，摘要没写的设置写明，作者数要紧的写明，都只看了摘要。本计划用到的：mdp-bellman 的 2606.21943（综述，21 位作者）、2609.15987（Bellman Policy Optimization，4 位作者）；td-q-learning 的 2606.21943；exploration-bandits 的 2606.00151（实验在 MinAtar 和 Craftax 上，不是 LLM）、2609.33589（`TGRL`）、2610.10536（`ExpDis`）。
    - 2026 年 6 月以前的 2026 年论文可以进正文：2603.23355（ReVal）。
12. **两个 ReMax（E12）。** 正文的 ReMax 只指 2310.10505（RLHF 里用贪心回答当 baseline 的方法，mdp-bellman 引它）；2606.00151 的目标在 exploration-bandits 的追问里写成「多次尝试取最大」，不写它自己起的名字。
13. **解法的语言。** mdp-bellman 用 NumPy（策略评估用 `np.linalg.solve`）；td-q-learning 用 NumPy，随机数是 `mulberry32.py`（纯 Python 的 32 位整数运算）；exploration-bandits 用纯 Python 选手臂、NumPy 算 regret 和常数。三个解法都不 import `torch`，和 torch 的版本无关；随机数只用整数运算和 `math.log`、`math.cos`、`math.sqrt`，测试锁的数取到小数点后一位到三位。
14. **写作口径。** 「无偏」都写对谁无偏（回报是 $V^\pi(s_t)$ 的无偏估计）；书和论文的结论写「说」「证明」，推测写「认为」；只对部分情形成立的话带条件（Double Q-learning 的估值「两组的噪声独立时」无偏；Lai–Robbins 下界只对在每个问题上都不太差的策略成立；pass@$M$ 等于 $M$ 次里最大回报的期望只在 reward 只有 0 和 1 时成立）；论文的 up to 写「最多」；百分数照摘要写，摘要没说是百分点还是相对提升的写明。
15. **已有页面的最小改动（E4、E10）。** 被改的页面都不改 `reviewed`、`updated`；没有 `reviewed: true` 的页面被改（transformer 模块的 11 页一处都不碰）。
    - ppo-clip-gae（第 2 批，等用户审）：「推导」里 GAE 那一段「回答的最后一个 token 之后 $V = 0$。」后面加一句指向 td-q-learning（Task 4）。
    - bon-beam-mcts（第 3 批）：`search-uct-calc` 的答案开头加一句，说 UCT 来自多臂老虎机的 UCB、把子节点当手臂，指向 exploration-bandits；`related` 加 exploration-bandits（Task 6）。这一页的 `UCB` 现在是登记过的缩写，弹出的词条指向 exploration-bandits。
    - rl-reasoning-boundary（第 3 批）：`passk-expand` 的答案里「要么探索真的采到了新的路径。」后面加一句指向 exploration-bandits；`related` 加 exploration-bandits（Task 6）。
    - 改了什么都列进「9a 决定」，让用户在批次审核时一起看。
16. **图里文字的宽度和命中（D43、D48）。** 三张图里每类 SVG 文字都由各自的 spec 用 `getBBox` 量过，不出 viewBox、不相碰（网格的格子、树的节点、图例、标题、刻度、μ 标签和比例的数字）。曲线下面垫一条 10px 宽的透明命中线（`__hit`，`stroke: transparent`）；要接鼠标的格子、节点和横条都有填充色。
17. **只读了摘要的论文。** 2026 年 6 月以后的 6 篇和 2603.23355、2510.00194、2405.21046、2405.19320 只用了 arXiv 摘要，措辞照摘要，限定词照搬。其余读了原文或书的相关小节（见「核对过的数字」）。

### 联动 key

| 页面 | key | 图里 | 代码里（`@hl` 行） |
|---|---|---|---|
| mdp-bellman | `vi` | 第 ② 到 ⑤ 步的 14 个格子 | `value_iteration` 里做一轮最优备份的一行 |
| | `res` | 残差那一行读数 | `value_iteration` 里算残差的一行 |
| | `greedy` | 第 ⑤ 步的箭头、第 ④ 步「和最优策略有几格不同」那一行 | `greedy` 的 return |
| | `leaf` | 树的 8 个叶子 | `backward_induction` 里返回叶子 reward 的一行 |
| | `backup` | 第 ⑦ 步的内部节点 | `backward_induction` 里比较两个子节点的一行 |
| td-q-learning | `mc` | 蒙特卡洛的参照曲线和读数（当前做法是蒙特卡洛时还有估计、当前曲线和第一行读数） | `mc_episode` 里累加更新量的一行 |
| | `td` | TD(0) 的参照曲线和读数（同上） | `td0_episode` 里更新的一行 |
| | `trace` | 当前做法是 TD(λ) 时的估计、当前曲线和第一行读数 | `td_lambda_episode` 里资格迹加 1 的一行 |
| exploration-bandits | `eps` | ε-greedy 的参照曲线和读数（当前策略是 ε-greedy 时还有当前曲线、横条和第一行读数） | `epsilon_greedy` 里随机探索的一行 |
| | `ucb` | UCB 的参照曲线和读数（同上） | `ucb1` 里算置信上界的一行 |
| | `ts` | Thompson sampling 的参照曲线和读数（同上） | `thompson_bernoulli` 里从后验抽样的一行 |

### 核对过的数字

计划作者和核对 agent 读了原文或出版方的页面（arXiv 的摘要页和 HTML 是 2026-12-17 能取到的版本，Sutton & Barto 读的是作者网站上第 2 版的 PDF，2018 年出版、2020 年修订的那一版，书页码等于 PDF 页码减 22）；标「摘要」的只读了 arXiv 摘要页。前沿文件里标 [记忆] 的条目都在下面核对过。**事实核对时请重新读一遍这些小节**，尤其是「最需要核对的事实」（「9a 决定」里列出）。

**书：Sutton & Barto，《Reinforcement Learning: An Introduction》第 2 版**
- §2.5 式 2.7（步长 $\sum \alpha = \infty$、$\sum \alpha^2 < \infty$）；§2.7 式 2.10 的 UCB 是 $c\sqrt{\ln t / N_t(a)}$，$N_t(a) = 0$ 的手臂当作最大；图 2.4 比的是 $c = 2$ 的 UCB 和 ε = 0.1 的 ε-greedy。页面写明式 2.10 的根号里没有 2，那里的 $c$ 是本页的 $\sqrt 2$ 倍。
- §4.1 策略评估、§4.2 策略改进定理（式 4.7–4.8）、§4.3 策略迭代、§4.4 值迭代（式 4.10；正文说「can be shown to converge」，没有在正文里叫它压缩映射，页面的 $\gamma$-压缩是标准的证明，不说成书里的话）、§4.6 广义策略迭代（页面写中文，不写缩写）。
- §6.1 TD(0) 和常数步长的蒙特卡洛（式 6.1，每次访问）；§6.2 例 6.2 的随机游走（第 125 页：从 C 开始，左右等概率，右端 +1，不折扣，真值 1/6 到 5/6；书里那张图没有编号，TD 的步长 0.05、0.1、0.15，蒙特卡洛 0.01 到 0.04，RMS 先对 5 个状态平均、再对 100 次运行平均，估计从 0.5 开始；图 6.2 是批量更新的例 6.3，不是这一张）；§6.3 批量更新时 TD(0) 给出 certainty-equivalence 估计、蒙特卡洛给出均方误差最小的估计。
- §6.4 SARSA；§6.5 Q-learning（收敛要「usual stochastic approximation conditions」的一个变体）；例 6.6 悬崖（第 132 页：每步 −1，掉下去 −100 并回到起点，ε = 0.1，书里没写这一张的步长；Q-learning 学到贴边的路、SARSA 学到绕开的路，Q-learning 在线的表现更差；图 6.3 是对步长的扫描）。
- §6.7 最大化偏差，例 6.7（B 的动作 reward 服从 $\mathcal N(-0.1, 1)$，ε = 0.1、α = 0.1、γ = 1，图 6.5；渐近时 Q-learning 往左的比例比最优多约 5%），Double Q-learning 式 6.10（第 136 页）。
- §11.3 deadly triad（第 264 页：函数逼近、自举、off-policy 训练三样同时出现时可能发散，只有其中两样时没有这个问题）；§12.1 λ-回报（式 12.2，第 289 页；有终止的写法式 12.3，第 290 页；$\lambda = 1$ 是蒙特卡洛、$\lambda = 0$ 是一步 TD）；§12.2 累积迹（式 12.5，第 292 页）；§8.2 Dyna。
- 本计划的图和计算不照搬书里的曲线：随机游走的读数是计划作者按例 6.2 的设定、用本页的种子算的。

**mdp-bellman**
- Dyna（SIGART Bulletin 2(4):160–163，1991，doi 10.1145/122344.122377）。
- 1911.08265（MuZero，Nature 588:604–609，2020）：模型只预测 reward、策略和价值，不重建观测；论文说隐状态不需要包含重建观测所需的信息。
- 2310.10505（ReMax）：摘要列的 RLHF 的三个性质（快速模拟、确定的转移、轨迹级的 reward），PPO 没有利用它们；训练 7B 模型时比 PPO 省约 46% 的 GPU 显存（摘要）。
- 2312.11456：把 RLHF 写成带 reverse KL 正则的上下文 bandit。
- 2404.18922（`RTO`，v4）：用 DPO 给出 token 级的 reward 再做 PPO，`Llama-3-8B` 上比 PPO 高 7.5 个点（AlpacaEval 2，长度控制的胜率）和 4.1 个点（Arena-Hard，风格控制的胜率）。
- 2026 年 6 月以后（摘要）：2606.21943（综述，21 位作者；前沿文件只找到机构仓储的 doi，计划作者在 arXiv 上按标题找到了这个编号，用编号引用）、2609.15987（Bellman Policy Optimization，4 位作者；只有终止奖励的自回归生成、轨迹级的目标、和原目标有同一个唯一最优解；摘要只说在数学推理的 benchmark 上做了实验，没给数字）。

**td-q-learning**
- Sutton 1988（Machine Learning 3(1):9–44，doi 10.1007/BF00115009）；Watkins & Dayan 1992（Machine Learning 8(3–4):279–292，「Technical Note: Q-Learning」，收敛定理在第 282 页；OpenAlex 只有 1993 年的记录，`papers` 写期刊的 1992 年）；van Hasselt 2010（Double Q-learning，NIPS 23）。
- 1312.5602（2013 年的 DQN 只有经验回放）；Nature 518:529–533（2015，目标网络每 C 步从在线网络复制一次）；1509.06461（Double DQN，AAAI 2016：在线网络挑动作、目标网络估值）。
- 2206.11871（`ILQL`）：offline 的 Q-learning，保守的估计和隐式的数据支撑约束，用价值引导生成。
- 2510.00194（GRPO-λ，摘要）：1.5B 到 7B，五个数学 benchmark 的平均比 GRPO 高 3 分以上，7B 上高 4.5 分。
- 2603.23355（ReVal，v1，摘要）：基于 Bellman 更新、支持回放缓冲区；`DeepSeek-R1-Distill-1.5B` 上比 GRPO 收敛快，AIME 2024 高 2.7%、分布外的 GPQA 高 4.5%（摘要只写百分数，没说是百分点还是相对的提升，页面照写并注明）。
- 2026 年 6 月以后（摘要）：2606.21943（同上；没有 critic 的策略梯度和蒙特卡洛式的信用分配很密集，value-based、off-policy 的 actor-critic 和自举式的信用分配大多还没人做）。

**exploration-bandits**
- Thompson 1933（Biometrika 25(3–4):285–294，doi 10.1093/biomet/25.3-4.285）；Lai & Robbins 1985（Advances in Applied Mathematics 6(1):4–22，doi 10.1016/0196-8858(85)90002-8；下界只通过 Auer 等第 236 页的转述读到：次优手臂 $j$ 的 $\mathbb E[T_j(n)] \ge \ln n / D(p_j \| p^*)$，渐近地）。
- Auer、Cesa-Bianchi、Fischer 2002（Machine Learning 47:235–256，doi 10.1023/A:1013689704352）：图 1（第 237 页）的 `UCB1` 先把每只手臂拉一次，之后拉 $\bar x_j + \sqrt{2\ln n / n_j}$ 最大的，$n$ 是到目前为止的总次数；定理 1 的上界 $8\sum \ln n / \Delta_i + (1 + \pi^2/3)\sum \Delta_j$，reward 在 [0, 1] 里。
- 1111.1797（Agrawal & Goyal）：作者说他们第一次证明了 Thompson sampling 的对数 regret；1205.4217（Kaufmann、Korda、Munos）：伯努利手臂上达到 Lai–Robbins 下界的渐近速度。
- Chapelle & Li（NeurIPS 2011，出版方页面）：摘要说 Thompson sampling 很有竞争力，建议当作标准的基线；摘要里没有和 UCB 的直接比较，也没讲延迟反馈，页面不替它说。
- 1707.02038（A Tutorial on Thompson Sampling，Foundations and Trends in Machine Learning 11(1):1–96，2018）。
- 2405.21046（`XPO`，摘要）：在线 DPO 上的「一行改动」，加一项探索奖励，不要求初始模型有好的覆盖；2405.19320（`VPO`，摘要）：用价值函数给 reward 加乐观或悲观的正则（符号决定），在线和离线都能用。
- 2508.10751（Pass@k Training）：把 pass@k 当 reward。
- 2026 年 6 月以后（摘要）：2606.00151（7 位作者，v1 2026 年 5 月 29 日提交、编号在窗口内；实验在 MinAtar 和 Craftax 上；`RePPO`）、2609.33589（`TGRL`，7 位作者：低温和高温两半、Jensen–Shannon 散度、最多快 36%、不增加采样预算）、2610.10536（`ExpDis`，2 位作者：新颖度奖励收效有限、会降低质量，7 个数学 benchmark、两个模型族、同样墙钟预算下比 DAPO 好）。
- **计划作者自己算的（不是论文的数）：** 三张图的全部读数；`bandit-ucb-calc` 的两只手臂的上界（A：$0.60 + \sqrt{2\ln 100 / 80}$，B：$0.50 + \sqrt{2\ln 100 / 20}$）和本页老虎机上的 392.3、718.3；Lai–Robbins 的常数 3.12 和 26.6；`tdq-overest` 的 $\sigma/\sqrt\pi$；mdp-bellman 的 0.792、0.52304、0.43064（Task 1 里手算）。

### 维度表和公式的余量

计划作者在演练树（`2930635` 加 Task 1–6 的提交）上用 `npx astro preview --port 4393 --host 127.0.0.1` 量过（执行时换成 4399）；表格余量是 1280 宽时表格容器宽减去表格按 `max-content` 排开的宽度，公式余量是每个 `.katex-display` 的 `clientWidth` 减去 `.katex-html > .katex-base` 的总宽，答案全部展开；代码块是每个 `pre` 和 AnnotatedCode 的 `.ac__code` 的 `scrollWidth − clientWidth`：

| 页面 | 表格余量（1280） | display 公式 | 最小余量（1280） | 390 页面横向溢出 | 390 会滚动的公式 | 1280 会滚动的代码块 |
|---|---|---|---|---|---|---|
| mdp-bellman | 没有表格 | 7 | 426px | 0 | 无 | 无 |
| td-q-learning | 没有表格 | 6 | 416px | 0 | 无 | 无 |
| exploration-bandits | 没有表格 | 4 | 505px | 0 | 无 | 无 |

亮暗两种主题一样。三页都没有 `\qquad`。演练时 exploration-bandits 的 `bandit-regret` 答案里的公式第一次在 390 上超出 55px（$\mathrm{Regret}_T = T\mu^* - \mathbb E[\dots] = \sum_a \dots$ 写在一个 display 里），把前一半写进正文以后不滚动了。

被改的已有页面：bon-beam-mcts 的表格余量 134px（760 − 626），7 个公式最小余量 467px；rl-reasoning-boundary 7 个公式最小余量 449px；ppo-clip-gae 4 个公式最小余量 358px，390 上原来就有两个横向滚动的公式（52px、19px，不是本计划引入的）。1280 上 rl-reasoning-boundary 的 `pre` 和 AnnotatedCode 都不滚动；bon-beam-mcts（68px）、ppo-clip-gae（136px）的 AnnotatedCode 超出，是改动之前就有的（D62 的全站清单），本计划只改这几页的文字和 `related`，不碰代码。390 上各页的 `pre` 和 AnnotatedCode 在自己的框里滚动，页面没有横向溢出。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/exploration-bandits.spec.ts`。4399 是 6a–8d 执行时用的端口；控制方指定别的端口时，全文的 4399 一起换（计划作者演练时用的是 4393）。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。同一个检查出口只占一个端口；端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。停服务只停自己开的，按自己启动时记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 在有的终端里会自己转到后台，`Ctrl+C` 停不掉时按 PID 停；进程名显示成 `node …/astro.mjs preview`）。别的代理可能同时在 4394–4398 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `grep`、`papers` 的核对。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 2.7 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto` 或点击上超时；单独重跑那个 spec 能过的，不算失败。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/9a-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/9a-logs`），不要只放在 `/tmp`。这个目录里已经有计划作者演练时的日志和快照（`rec/`、`tmpl/`、`work/`、`bak/`、`shots/`、`t*-*.log`、几个脚本），不用管，备份文件的名字和它们不冲突。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 在仓库根目录直接 `node .superpowers/sdd/tools/…` 运行，不要拷进仓库根目录。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/rl-basics/test_exploration_bandits.py`。
  - CI 是 Python 3.13、numpy 2.5.5、pytest 9.2.0、torch 2.15.0。本机有 CI 版本的 venv 时（计划作者用的是 `/private/tmp/p8d-t215`），每个任务的完整检查也用它跑一遍 `python -m pytest`；没有就跳过，在报告里说。本计划的测试不依赖哪个版本的库才有的行为（三个解法都不 import `torch`）。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。加 `-o addopts=` 能看到失败的测试名。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/9a-logs/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查里不要试会让循环走不出去的改动（例如把 Marsaglia–Tsang 的接受条件改成永远不接受、把随机游走的终止条件删掉）：测试会卡住，任务里列出的变异都试过、不会卡住。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/exploration-bandits`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法和测试按模块名 import：`from mdp_bellman import …`、`from mulberry32 import mulberry32`、`from td_q_learning import …`、`from exploration_bandits import …`。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-17`；不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`。
  - YAML 的普通标量（不加引号的字符串）里不能有「空格 + 冒号 + 空格」。keyPoints 不能以反引号开头，最多 5 条（schema 的上限）。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序（`samples.spec.ts` 查）。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`mdp-`、`tdq-`、`bandit-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表。
  - 「对比」题只写本页图示里真的画出来的对比，题干以「对照本页「图示」一节，」开头（用「，」不用「：」）：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`1509.06461` 是 2015，`2603.23355` 是 2026）；没有 arXiv 编号的书、期刊论文和会议论文写 `url`（doi 或出版方的页面）和发表的年份，按年份放在 arXiv 的条目中间。`papers` 按 arXiv id 排序，标题和别的页面已有的写法一致（Sutton & Barto 第 2 版在三页写法相同，2310.10505、2606.21943 在用到的几页写法相同）。页面里按 id 引用的论文都进 `papers`（每个页面任务的完整检查里有一条命令核对），没引用的不进。
  - **2026 年 6 月以后的论文（D36）：** 见 Design decision 11。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。本计划登记的见 Design decision 9。每个新登记的缩写在正文里第一次出现时写出全称或中文（词表的弹出说明不算）。
  - **写作口径：** 见 Design decision 5、12、14。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」或「降到原来的 1/x」，不写「缩小 x 倍」「少 x 倍」；完整检查里的 `grep` 查「缩小」「少…倍」（同一行里先有「少」后有「倍」就会命中，所以同一段里写倍数时不用「少」，「至少」也算）；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`value_iteration`、`run_bandit`）；
    - 一句话里不出现两个全角冒号（页面标题里的冒号也算，所以 keyPoints 里不按标题指别的页面；「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」这个标题本身带一个冒号，引用它的那一句里不能再有别的全角冒号）。
  - 「6a」到「8d 审核后确认的事实」照用：给写作者看的话不要漏进页面（「窗口内」「带作者的限定」「计划作者」「计划正文」）；限定词要同步；注释跟着正文改；2026 年 6 月以后的论文 id 也不进图注和图里的字（D39）；多个版本时标版本；公式记号全页一致；孪生实现两边都有能区分方案的测试；人工看一遍要做全四种（1280 / 390 × 亮 / 暗）加悬停；事实核查改了一句，全页找同一说法的兄弟句；百分点和百分比分开写；标题、`summary`、`stats`、词条是纯文字（D49）；数值性质写清条件；颜色词两个主题都成立（写「颜色淡」、主色、警示色、灰色，不写「越深 / 越浅」「浅色」「全白」）；比较的对象照论文；每页自己定义符号；结论还是推测看论文自己怎么说；理由归给说这句话的论文；指向别页时目标页要真的讲到；答案里的代码块和 AnnotatedCode 在 1280 不横向滚；测试里每个 `max(...)`、argmax 两边都走到，argmax 类的断言让最大值不在第一个位置，并列的规则（取编号小的）有测试；组件测试每一步断言没有 `<!-- -->`；版本相关的库行为不进测试和正文，除非写明版本。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「PPO 细节：clip、GAE 与 value model」「Best-of-N、PRM 引导的 beam search 与 MCTS」「RL 能否扩展推理能力：pass@k 之争」「PRM vs ORM」「token 级与序列级 loss 聚合」，以及本计划的三页「MDP、回报与 Bellman 方程」「TD 学习、Q-learning 与 DQN」「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」。
  - 指向还没有的页面和模块只写纯文字，不加链接（Design decision 10）。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行；答案里的公式要短；公式里的中文 `\text{…}` 也算宽度；量每个 display 的余量是不是负的，不要只看能不能滚动。
  - 代码块宽度（7c、8a 的教训）：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`scrollWidth − clientWidth ≤ 0`），注释写短、不要对齐注释，长的一行拆成两行；每个页面任务的量宽度一步用 `pre-scroll.mjs` 核对。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里公式以外不要写 `{`、`}`。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`；主色方块上的字用 `--on-accent`。本计划没有新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`mdb__`（Task 1）、`rwx__`（Task 3）、`bdx__`（Task 5）。
  - HTML 元素（读数的行）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - 要接鼠标的 SVG 方块不要 `fill: none`（接不到指针事件）：用表面色或主色的底填充；细线加透明的命中线（Design decision 16）。
  - SVG 里的文字宽度要实测（D43）：见 Design decision 16。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点，或者把变量放进自己的元素（组件已经这样写了）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 手机上的点击：E2E 在 390 的项目里用 `tap`，不用 `click`（`viz-helpers.ts` 的 `point()` 已经这样做）。Stepper 和 Explorable 用 `hydrate()` 等水合以后再操作。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落、答案里的一句）。
  - 代码块末尾的换行只是排版，不算在原文里；原文是一整句时，替换只换这一句。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行（代码块的第一行不是空行）。
  - 原文是 9a 之前就有的那些，对不上时按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`rl-basics/exploration-bandits/`）。
- **分支与提交：** 在 `plan-9a-mdp-td-bandits` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`；`node_modules` 可能是符号链接）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链（「7a 审核后确认的事实」）；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/mdp-bellman.ts`、`src/components/viz/MdpBellmanStepper.tsx`、`tests/unit/mdp-bellman.test.tsx`（新） | 网格、同步的值迭代、贪心策略、token 树和倒推，mdp-bellman 的 Stepper | 1 |
| `src/styles/viz.css`（末尾追加） | `mdb__`、`rwx__`、`bdx__` 各一节 | 1、3、5 |
| `solutions/rl-basics/mdp_bellman.py` + `test_mdp_bellman.py`（新） | 策略评估、值迭代、贪心、策略迭代、树上的倒推（NumPy） | 2 |
| `src/content/topics/rl-basics/mdp-bellman.mdx`、`tests/e2e/mdp-bellman.spec.ts`（新；Task 4、6 加 `related` 和一句，Task 4 改 spec 的一行） | 知识点内容和 E2E | 2 |
| `src/data/glossary.ts`（改） | `RL` 的 `topic`、登记 `MDP`（Task 2），`TD` 的 `topic`、`DQN`、`SARSA`（Task 4），`UCB`（Task 6） | 2、4、6 |
| `src/lib/mulberry32.ts`、`tests/unit/mulberry32.test.ts`（新） | 带种子的 32 位伪随机数 | 3 |
| `src/lib/td-q-learning.ts`、`src/components/viz/RandomWalkExplorer.tsx`、`tests/unit/td-q-learning.test.tsx`（新） | 随机游走、蒙特卡洛、TD(0)、TD(λ)，td-q-learning 的 Explorable | 3 |
| `solutions/rl-basics/mulberry32.py` + `test_mulberry32.py`（新） | 和 `src/lib/mulberry32.ts` 逐位相同的生成器 | 4 |
| `solutions/rl-basics/td_q_learning.py` + `test_td_q_learning.py`（新） | 三种价值估计、λ-回报、离线的后向看法、悬崖上的 SARSA 和 Q-learning、最大化偏差（NumPy） | 4 |
| `src/content/topics/rl-basics/td-q-learning.mdx`、`tests/e2e/td-q-learning.spec.ts`（新） | 知识点内容和 E2E | 4 |
| `src/content/topics/alignment-rl/ppo-clip-gae.mdx`（改） | 一句指向 | 4 |
| `src/lib/exploration-bandits.ts`、`src/components/viz/BanditExplorer.tsx`、`tests/unit/exploration-bandits.test.tsx`（新） | 伯努利老虎机、三种策略、Beta 抽样、上界和下界，exploration-bandits 的 Explorable | 5 |
| `solutions/rl-basics/exploration_bandits.py` + `test_exploration_bandits.py`（新） | 同一套规则（纯 Python + NumPy） | 6 |
| `src/content/topics/rl-basics/exploration-bandits.mdx`、`tests/e2e/exploration-bandits.spec.ts`（新） | 知识点内容和 E2E | 6 |
| `src/content/topics/reasoning/bon-beam-mcts.mdx`、`rl-reasoning-boundary.mdx`（改） | 一句指向、`related` | 6 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–6 |

## 预期的数字

**基线：** 计划作者在 `2930635` 的副本上跑了一遍完整检查，又在上面逐个任务演练、再在另一份新副本上从头重放了一遍：typecheck 退出码 0、Vitest 98 个文件 786 个测试、pytest 557（本机的 Python 和 CI 版本的 venv 一样）、76 页（75 个 `index.html` 加 404）、E2E `1037 passed`、`11 skipped`、题库 337 道（概念 102、对比 62、计算 57、开放 65、手撕 51），首页「推理优化」的卡片是「14 个知识点 · 74 题」，「手撕代码」是「57 个知识点 · 56 题」，「RL 基础」是灰色的「待补充」卡片（「0 个知识点 · 0 题」，下面是 policy gradient、actor-critic、重要性采样三个标签），`/rl-basics/` 还不存在。和「8d 决定」里的终态一样（`bef3ab0` 的 CI 修正和 `2930635` 的文档提交都没改测试的个数）。

> 分支在 9a 开始前如果又有提交改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（`2930635`） | 98 / 786 | 557 | 76 | 1037 / 11 | 337 | — |
| Task 1 | 99 / 800 | 557 | 76 | 1037 / 11 | 337 | `mdp-bellman.test.tsx` 14 个 |
| Task 2 | 99 / 800 | 566 | 78 | 1055 / 11 | 343 | `test_mdp_bellman.py` 9 个；本页和模块页 2 页；`mdp-bellman.spec.ts` 8 个 × 2 个项目 + samples 2 个 |
| Task 3 | 101 / 814 | 566 | 78 | 1055 / 11 | 343 | `mulberry32.test.ts` 2 个、`td-q-learning.test.tsx` 12 个 |
| Task 4 | 101 / 814 | 578 | 79 | 1073 / 11 | 349 | `test_mulberry32.py` 2 个、`test_td_q_learning.py` 10 个；`td-q-learning.spec.ts` 8 × 2 + 2 |
| Task 5 | 102 / 825 | 578 | 79 | 1073 / 11 | 349 | `exploration-bandits.test.tsx` 11 个 |
| Task 6 | 102 / 825 | 590 | 80 | 1091 / 11 | 354 | `test_exploration_bandits.py` 12 个；`exploration-bandits.spec.ts` 8 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。CI 版本的 venv 上 pytest 的数和本机一样。

**站点级的数字：**
- 题库：Task 2 后 343 道（概念 104、对比 63、计算 58、开放 66、手撕 52），Task 4 后 349 道（106、64、59、67、53），Task 6 后 354 道（概念 107、对比 65、计算 60、开放 68、手撕 54）。9a 加了 17 道：mdp-bellman 6（概念 2，对比、计算、开放、手撕各 1）、td-q-learning 6（概念 2，对比、计算、开放、手撕各 1）、exploration-bandits 5（概念、对比、计算、开放、手撕各 1）。
- 首页卡片：「RL 基础」从灰色的「待补充」到 Task 2 后「1 个知识点 · 6 题」、Task 4 后「2 个知识点 · 12 题」、Task 6 后「3 个知识点 · 17 题」；「手撕代码」从「57 个知识点 · 56 题」到 Task 2 后「58 个知识点 · 57 题」、Task 4 后「59 个知识点 · 58 题」、Task 6 后「60 个知识点 · 59 题」（三页都有 `## 手撕` 一节和一道手撕题）；其他模块不变。
- 模块页 `/rl-basics/`：Task 2 后出现，Task 6 后 3 张卡片，mdp-bellman、td-q-learning 写「6 道面试题 · 含手撕」，exploration-bandits 写「5 道面试题 · 含手撕」。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6 的完整检查用 `grep` 核对一次题数。

---

## Tasks

### Task 1: mdp-bellman 的分步图（`MdpBellmanStepper`）

**推荐模型：** standard（数都按公式精确算；同步备份和 Task 2 的 NumPy 逐位相同）

**Files:**
- Create: `src/lib/mdp-bellman.ts`、`src/components/viz/MdpBellmanStepper.tsx`、`tests/unit/mdp-bellman.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `mdb__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Stepper`（`label`、`steps: StepDef[]`、`children(step)`）、`Board`。
- Produces：
  - `src/lib/mdp-bellman.ts`：网格 `MB_N`（4）、`MB_CELLS`（16）、`MB_GOAL`（3）、`MB_TRAP`（7）、`MB_STEP`（−0.04）、`MB_GAMMA`（0.9）、`MB_SLIP`（0.1）、`MB_ARROWS`（`['↑', '↓', '←', '→']`）；`mbTerminal(s)`、`mbReward(s)`（走进格子 s 的 reward）、`mbMove(s, a)`、`mbTransitions(s, a)`（`[下一格, 概率][]`）、`mbQ(V, s, a)`、`mbBackup(V)`（一轮同步的最优备份）、`supDist(x, y)`、`mbHistory(k)`（V₀ 到 V_k）、`mbSolve(tol)`（`{ V, iters }`）、`MB_VSTAR`（残差小于 1e−13）、`mbGreedy(V)`（并列取编号小的，终止状态 −1）、`MB_GRID_K`（`[0, 1, 2, 5]`）、`mbReadout(k)`（`{ k, residual, error, bound }`）；树 `MB_VOCAB`（`['a', 'b']`）、`MB_DEPTH`（3）、`MB_LEAF`（`[0.2, 0.6, 0.1, 0.9, 0.5, 0.4, 0.7, 0.3]`）、`mbIndex(prefix)`、`mbStar(prefix)`（倒推的 V*）、`mbUniform(prefix)`（均匀策略的 V^π）、`mbBestPath()`、`mbLevel(d)`；几何 `MB`（`W` 320、`H` 206、网格左上角 `GX` 12、`GY` 14、格子 `CELL` 44、说明 `LEG_X` 218、树的四层 `TREE_Y` 22、70、118、166、叶子间距 `LEAF_DX` 38、`LEAF_X0` 27、节点 30 × 15）、`mbCellX`、`mbCellY`、`mbNodeX`；格式 `mbSub`、`mbSup`（下标、上标的数字）、`mbFmt`（三位小数）、`mbCell`（格子里两位小数、真正的负号，绝对值小于 0.005 写 0）。
  - `src/components/viz/MdpBellmanStepper.tsx`：默认导出 `MdpBellmanStepper()`（页面里 `client:visible`），具名导出 `MdpBellmanFigure({ step })`、`MB_STEP_DEFS`（7 步）、`mbPolicyCounts()`（贪心策略里上、下、左、右各几格）、`mbPolicyDiff(k)`（对 V_k 贪心的策略和最优策略有几格不同，只在 k = 5 时用，V₁、V₂ 的 Q 有并列）。`div.mdb[data-step]`；网格的格子 `g.mdb__cell[data-s]`（终点、陷阱加 `mdb__cell--goal`、`mdb__cell--trap`，写 `text.mdb__tag`），别的格子写 `text.mdb__v` 和横条 `rect.mdb__bar`（负的加 `mdb__bar--neg`），14 个格子装在 `g.mdb__vals` 里（第 ② 到 ⑤ 步带 `data-hl="vi"`）；第 ⑤ 步的箭头 `g.mdb__policy[data-hl="greedy"]` 里的 `text.mdb__arrow[data-a]`；右边的说明 `g.mdb__legend`（`text.mdb__leg`）；树的边 `g.mdb__edge`（最优回答上的加 `mdb__edge--best`，边上的 token 是 `text.mdb__tok`）、节点 `g.mdb__node[data-p]`（叶子加 `mdb__node--leaf`、带 `data-hl="leaf"` 和 `text.mdb__seq`；第 ⑦ 步的内部节点带 `data-hl="backup"`；最优回答上的加 `mdb__node--best`）；读数 `div.mdb__read`：`p.mdb__row`，`b[data-v]` 是 `err0`（第 ①）、`res`、`err`、`bound`（第 ② 到 ④）、`diff`（第 ④ 步，在 `p.mdb__row[data-hl="greedy"]` 里）、`iters`、`up`、`right`、`left`（第 ⑤）、`argmax`、`max`（第 ⑥）、`root`、`path`、`pia`、`pib`（第 ⑦）。
  - 联动 key：`vi`、`res`、`greedy`、`leaf`、`backup`。Task 2 的 `mdp_bellman.py` 用同样的五个 key（`value_iteration` 里备份的一行和算残差的一行、`greedy` 的 return、`backward_induction` 里返回 reward 的一行和比较的一行）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/mdp-bellman.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { MdpBellmanFigure, MB_STEP_DEFS, mbPolicyCounts, mbPolicyDiff } from '../../src/components/viz/MdpBellmanStepper';
import {
  MB,
  MB_CELLS,
  MB_GAMMA,
  MB_GOAL,
  MB_LEAF,
  MB_TRAP,
  MB_VSTAR,
  mbBackup,
  mbBestPath,
  mbCell,
  mbFmt,
  mbGreedy,
  mbHistory,
  mbLevel,
  mbMove,
  mbNodeX,
  mbQ,
  mbReadout,
  mbSolve,
  mbStar,
  mbSub,
  mbSup,
  mbTransitions,
  mbUniform,
  supDist,
} from '../../src/lib/mdp-bellman';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('the grid world', () => {
  it('moves stay inside the grid, the slips add up to one, and the two terminal cells do not move', () => {
    expect(mbMove(0, 0)).toBe(0); // 左上角往上撞墙
    expect(mbMove(0, 3)).toBe(1);
    expect(mbMove(15, 1)).toBe(15);
    for (let s = 0; s < MB_CELLS; s++)
      for (let a = 0; a < 4; a++) expect(mbTransitions(s, a).reduce((t, [, p]) => t + p, 0)).toBeCloseTo(1, 12);
    expect(mbTransitions(MB_GOAL, 2)).toEqual([[MB_GOAL, 1]]);
    expect(mbQ(new Array(MB_CELLS).fill(5), MB_TRAP, 0)).toBe(0);
  });
  it('V1 is the expected one-step reward: 0.792 left of the goal, −0.04 elsewhere (the cell left of the trap steers clear)', () => {
    const V1 = mbHistory(1)[1];
    expect(V1[2]).toBeCloseTo(0.8 - 0.004 - 0.004, 12);
    for (let s = 0; s < MB_CELLS; s++) if (![2, MB_GOAL, MB_TRAP].includes(s)) expect(V1[s], `cell ${s}`).toBeCloseTo(-0.04, 12);
    expect(V1[MB_GOAL]).toBe(0);
  });
  it('V2 uses V1 everywhere (a synchronous sweep): 0.52304 and 0.43064 next to that cell, −0.076 elsewhere', () => {
    const V2 = mbHistory(2)[2];
    expect(V2[1]).toBeCloseTo(0.52304, 12);
    expect(V2[6]).toBeCloseTo(0.43064, 12);
    expect(V2[2]).toBeCloseTo(0.86, 3);
    expect(V2[0]).toBeCloseTo(-0.076, 12);
    expect(V2[15]).toBeCloseTo(-0.076, 12);
  });
  it('the readouts of the figure: residual, error and the γ^k bound at k = 0, 1, 2, 5', () => {
    const r = (k: number) => {
      const x = mbReadout(k);
      return [x.residual === null ? null : mbFmt(x.residual), mbFmt(x.error), mbFmt(x.bound)];
    };
    expect(r(0)).toEqual([null, '0.928', '0.928']);
    expect(r(1)).toEqual(['0.792', '0.789', '0.835']);
    expect(r(2)).toEqual(['0.563', '0.673', '0.752']);
    expect(r(5)).toEqual(['0.283', '0.461', '0.548']);
  });
  it('the error shrinks by at least γ every sweep and stays under γ^k times the first error', () => {
    const h = mbHistory(40);
    const e = h.map((V) => supDist(V, MB_VSTAR));
    for (let k = 1; k <= 40; k++) {
      expect(e[k]).toBeLessThanOrEqual(MB_GAMMA * e[k - 1] + 1e-12);
      expect(e[k]).toBeLessThanOrEqual(MB_GAMMA ** k * e[0] + 1e-12);
    }
  });
  it('V* is a fixed point; the residual first drops below 1e−6 at sweep 24', () => {
    expect(supDist(mbBackup(MB_VSTAR), MB_VSTAR)).toBeLessThan(1e-12);
    expect(mbSolve(1e-6).iters).toBe(24);
    expect([0, 1, 2, 4, 11, 12, 15].map((s) => mbFmt(MB_VSTAR[s]))).toEqual(['0.597', '0.749', '0.928', '0.488', '0.204', '0.297', '0.238']);
  });
  it('the greedy policy: right along the top row, up elsewhere, left in the two cells under the trap', () => {
    expect(mbGreedy(MB_VSTAR)).toEqual([3, 3, 3, -1, 0, 0, 0, -1, 0, 0, 0, 2, 0, 0, 0, 2]);
    expect(mbPolicyCounts()).toEqual([9, 0, 2, 3]);
    expect(mbPolicyDiff(5)).toBe(0); // 对 V₅ 贪心已经是最优策略，误差还有 0.461
  });
  it('the cell labels: two decimals, a real minus sign, and 0 for tiny values', () => {
    expect(mbCell(0.792)).toBe('0.79');
    expect(mbCell(-0.04)).toBe('−0.04');
    expect(mbCell(-0.004)).toBe('0');
    expect(mbSub(5) + mbSup(12)).toBe('₅¹²');
  });
});

describe('the token tree', () => {
  it('backward induction gives the best of the 8 answers; the uniform policy averages instead', () => {
    expect(mbLevel(2)).toEqual(['aa', 'ab', 'ba', 'bb']);
    expect(mbStar('')).toBe(Math.max(...MB_LEAF));
    expect(mbStar('ab')).toBe(0.9);
    expect(mbStar('b')).toBe(0.7);
    expect(mbBestPath()).toBe('abb');
    expect(mbFmt(mbUniform('a'))).toBe('0.450');
    expect(mbFmt(mbUniform('b'))).toBe('0.475');
  });
  it('the tree and the grid fit the board', () => {
    expect(mbNodeX('')).toBe(160);
    expect(mbNodeX('a')).toBe(84);
    expect(mbNodeX('bbb') + MB.NODE_W / 2).toBeLessThanOrEqual(MB.W);
    expect(mbNodeX('aaa') - MB.NODE_W / 2).toBeGreaterThanOrEqual(0);
    expect(MB.GX + 4 * MB.CELL).toBeLessThan(MB.LEG_X);
    expect(MB.TREE_Y[3] + MB.NODE_H + 11).toBeLessThan(MB.H);
  });
});

describe('MdpBellmanFigure', () => {
  const html = (step: number) => renderToStaticMarkup(<MdpBellmanFigure step={step} />);
  it('seven steps; the first has V0 = 0 and no linked values', () => {
    expect(MB_STEP_DEFS).toHaveLength(7);
    const h = html(0);
    expect(h).toContain('<div class="mdb" data-step="0">');
    expect(h).not.toContain('data-hl="vi"');
    expect(h).toContain('<b data-v="err0">0.928</b>');
    expect(count(h, /class="mdb__v"/g)).toBe(14);
    expect(h).not.toContain('<!-- -->');
  });
  it('steps 2–4: the values, the residual row and the bound', () => {
    const h = html(1);
    expect(count(h, /data-hl="vi"/g)).toBe(1);
    expect(h).toContain('>0.79</text>');
    expect(h).toContain('<p class="mdb__row" data-hl="res">Bellman 残差 ‖V₁ − V₀‖∞ = <b data-v="res">0.792</b></p>');
    expect(h).toContain('离 V* 的误差 ‖V₁ − V*‖∞ = <b data-v="err">0.789</b> ≤ γ¹‖V₀ − V*‖∞ = <b data-v="bound">0.835</b>');
    expect(html(3)).toContain('<b data-v="bound">0.548</b>');
    expect(html(3)).toContain('<p class="mdb__row" data-hl="greedy">对 V₅ 贪心：和最优策略有 <b data-v="diff">0</b> 格不同</p>');
    expect(html(2)).not.toContain('data-v="diff"');
    expect(count(html(3), /mdb__bar--neg/g)).toBe(1); // 只剩左下角是负的
    const topLeft = (h: string) => /data-s="0"><rect[^>]*><\/rect><text class="mdb__v"[^>]*>([^<]*)<\/text>/.exec(h)![1];
    expect([1, 2, 3, 4].map((k) => topLeft(html(k)))).toEqual(['−0.04', '−0.08', '0.53', '0.60']);
    expect(html(3)).not.toContain('<!-- -->');
  });
  it('step 5: the greedy arrows and the counts', () => {
    const h = html(4);
    expect(count(h, /class="mdb__arrow"/g)).toBe(14);
    expect(count(h, /data-a="2"/g)).toBe(2);
    expect(h).toContain('<b data-v="iters">24</b>');
    expect(h).toContain('<p class="mdb__row" data-hl="greedy">对 V* 贪心：<b data-v="up">9</b> 格往上，<b data-v="right">3</b> 格往右，<b data-v="left">2</b> 格往左</p>');
    expect(count(h, /data-hl="greedy"/g)).toBe(2);
    expect(h).not.toContain('<!-- -->');
  });
  it('steps 6–7: the leaves, then V* at every node and the best path', () => {
    const six = html(5);
    expect(count(six, /data-hl="leaf"/g)).toBe(9);
    expect(six).toContain('<b data-v="argmax">abb</b>，<b data-v="max">0.900</b>');
    expect(six).not.toContain('data-hl="backup"');
    expect(six).toContain('>题目</text>');
    const seven = html(6);
    expect(count(seven, /data-hl="backup"/g)).toBe(8);
    expect(count(seven, /mdb__node--best/g)).toBe(4);
    expect(count(seven, /mdb__edge--best/g)).toBe(3);
    expect(seven).toContain('<b data-v="root">0.900</b>，最优回答 <b data-v="path">abb</b>');
    expect(seven).toContain('<b data-v="pia">0.450</b>，V^π(b) = <b data-v="pib">0.475</b>');
    expect(seven).not.toContain('<!-- -->');
  });
});
```

读数都是计划作者按公式算的（Design decision 5），Task 2 的 pytest 锁同样的数。V₁、V₂ 的几个格子能手算：终点左边那格选「右」是 $0.8 \times 1 + 0.1 \times (-0.04) \times 2 = 0.792$；V₂ 里它左边那格是 $0.8 \times (-0.04 + 0.9 \times 0.792) + 0.2 \times (-0.076) = 0.52304$，下面那格（陷阱左边）选「上」是 $0.8 \times 0.6728 + 0.1 \times (-0.076) + 0.1 \times (-1) = 0.43064$。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/mdp-bellman.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/MdpBellmanStepper'`（或 `../../src/lib/mdp-bellman`）。

- [ ] **Step 3: 网格、值迭代、树和几何**

新建 `src/lib/mdp-bellman.ts`：

```ts
/**
 * mdp-bellman「图示」：4×4 的网格世界上做值迭代，再在 LLM 的确定树上倒推。
 * 网格：右上角是终点（走进去 +1），它下面是陷阱（走进去 −1），两格都是终止状态、价值为 0；走进别的格子 −0.04（撞墙留在原地也算一步）。
 * 每个动作 0.8 的概率走向想去的方向，0.1、0.1 滑向两侧；γ = 0.9。V₀ = 0，每轮同步地更新所有格子（用上一轮的 V，不是边算边用）。
 * 树：词表只有 a、b 两个 token，回答长 3 个 token，转移确定（把 token 接在后面），reward 只在写完时给，γ = 1。
 * 和 solutions/rl-basics/mdp_bellman.py 一一对应。
 */

export const MB_N = 4;
export const MB_CELLS = MB_N * MB_N;
/** 终点和陷阱的格子编号（行优先，从 0 起） */
export const MB_GOAL = 3;
export const MB_TRAP = 7;
export const MB_STEP = -0.04;
export const MB_GAMMA = 0.9;
export const MB_SLIP = 0.1;
/** 动作：上、下、左、右 */
export const MB_ARROWS = ['↑', '↓', '←', '→'] as const;
const MOVES: [number, number][] = [
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
];
/** 每个动作滑向的两侧 */
const SIDES: [number, number][] = [
  [2, 3],
  [2, 3],
  [0, 1],
  [0, 1],
];

export const mbTerminal = (s: number): boolean => s === MB_GOAL || s === MB_TRAP;

/** 走进格子 s 得到的 reward */
export const mbReward = (s: number): number => (s === MB_GOAL ? 1 : s === MB_TRAP ? -1 : MB_STEP);

/** 从 s 朝方向 a 走一格，出界就留在原地 */
export function mbMove(s: number, a: number): number {
  const r = Math.floor(s / MB_N) + MOVES[a][0];
  const c = (s % MB_N) + MOVES[a][1];
  return r >= 0 && r < MB_N && c >= 0 && c < MB_N ? r * MB_N + c : s;
}

/** 在 s 选动作 a 以后，下一格和它的概率（终止状态不再动） */
export function mbTransitions(s: number, a: number): [number, number][] {
  if (mbTerminal(s)) return [[s, 1]];
  return [
    [mbMove(s, a), 1 - 2 * MB_SLIP],
    [mbMove(s, SIDES[a][0]), MB_SLIP],
    [mbMove(s, SIDES[a][1]), MB_SLIP],
  ];
}

/** Q(s, a) = Σ_s′ P(s′|s, a) (走进 s′ 的 reward + γ V(s′))；终止状态的 Q 是 0 */
export function mbQ(V: number[], s: number, a: number): number {
  if (mbTerminal(s)) return 0;
  return mbTransitions(s, a).reduce((q, [t, p]) => q + p * (mbReward(t) + MB_GAMMA * V[t]), 0);
}

/** 一轮同步的 Bellman 最优备份：V_{k+1}(s) = max_a Q_k(s, a)，右边全用上一轮的 V_k */
export function mbBackup(V: number[]): number[] {
  return V.map((_, s) => Math.max(...MB_ARROWS.map((_, a) => mbQ(V, s, a))));
}

/** 上确界范数 ‖x − y‖∞ */
export const supDist = (x: number[], y: number[]): number => x.reduce((m, v, i) => Math.max(m, Math.abs(v - y[i])), 0);

/** V₀ 到 V_k，V₀ = 0 */
export function mbHistory(k: number): number[][] {
  const out = [new Array<number>(MB_CELLS).fill(0)];
  for (let i = 0; i < k; i++) out.push(mbBackup(out[i]));
  return out;
}

/** 值迭代到残差 ‖V_k − V_{k−1}‖∞ 小于 tol：返回 V 和用了几轮 */
export function mbSolve(tol: number): { V: number[]; iters: number } {
  let V = new Array<number>(MB_CELLS).fill(0);
  for (let k = 1; k <= 10000; k++) {
    const next = mbBackup(V);
    const res = supDist(next, V);
    V = next;
    if (res < tol) return { V, iters: k };
  }
  throw new Error('value iteration did not converge');
}

/** V*：迭代到残差小于 1e-13 */
export const MB_VSTAR: number[] = mbSolve(1e-13).V;

/** 对 V 贪心的策略：每格取 Q 最大的动作，并列取编号小的；终止状态是 −1 */
export function mbGreedy(V: number[]): number[] {
  return V.map((_, s) => {
    if (mbTerminal(s)) return -1;
    let best = 0;
    for (let a = 1; a < MB_ARROWS.length; a++) if (mbQ(V, s, a) > mbQ(V, s, best)) best = a;
    return best;
  });
}

/** 网格的 5 步：V₀、V₁、V₂、V₅、V*（第 5 步加贪心的箭头） */
export const MB_GRID_K = [0, 1, 2, 5] as const;

export interface GridReadout {
  k: number;
  /** Bellman 残差 ‖V_k − V_{k−1}‖∞（k = 0 时没有） */
  residual: number | null;
  /** 离 V* 的误差 ‖V_k − V*‖∞ */
  error: number;
  /** γ^k ‖V₀ − V*‖∞ */
  bound: number;
}

export function mbReadout(k: number): GridReadout {
  const h = mbHistory(k);
  const err0 = supDist(h[0], MB_VSTAR);
  return { k, residual: k === 0 ? null : supDist(h[k], h[k - 1]), error: supDist(h[k], MB_VSTAR), bound: MB_GAMMA ** k * err0 };
}

/* ---------- LLM 的确定树 ---------- */

export const MB_VOCAB = ['a', 'b'] as const;
export const MB_DEPTH = 3;
/** 8 条长度 3 的回答的 reward，按 aaa、aab、…、bbb 的顺序 */
export const MB_LEAF = [0.2, 0.6, 0.1, 0.9, 0.5, 0.4, 0.7, 0.3] as const;

/** 前缀（如 'ab'）在它那一层里的编号：a = 0、b = 1，按二进制读 */
export const mbIndex = (prefix: string): number => [...prefix].reduce((i, t) => 2 * i + (t === 'b' ? 1 : 0), 0);

/** 树上倒推：写完的前缀返回 reward，否则 V*(前缀) = max(V*(前缀 a), V*(前缀 b)) */
export function mbStar(prefix: string): number {
  if (prefix.length === MB_DEPTH) return MB_LEAF[mbIndex(prefix)];
  return Math.max(...MB_VOCAB.map((t) => mbStar(prefix + t)));
}

/** 均匀策略（a、b 各 1/2）下的 V^π：子节点的平均 */
export function mbUniform(prefix: string): number {
  if (prefix.length === MB_DEPTH) return MB_LEAF[mbIndex(prefix)];
  return MB_VOCAB.reduce((s, t) => s + mbUniform(prefix + t), 0) / MB_VOCAB.length;
}

/** 从根起每步取 V* 大的 token（并列取 a）得到的回答 */
export function mbBestPath(): string {
  let p = '';
  while (p.length < MB_DEPTH) p += mbStar(p + 'b') > mbStar(p + 'a') ? 'b' : 'a';
  return p;
}

/** 每一层的前缀，从根（空串）到叶子 */
export const mbLevel = (d: number): string[] =>
  Array.from({ length: 2 ** d }, (_, i) =>
    Array.from({ length: d }, (_, j) => MB_VOCAB[(i >> (d - 1 - j)) & 1]).join(''),
  );

/* ---------- 几何 ---------- */

/** 画板 320 × 206；网格每格 44，左上角在 (12, 14)；右边是转移的示意；树的四层在 y = 22、70、118、166 */
export const MB = { W: 320, H: 206, GX: 12, GY: 14, CELL: 44, LEG_X: 218, TREE_Y: [22, 70, 118, 166], LEAF_DX: 38, LEAF_X0: 27, NODE_W: 30, NODE_H: 15 } as const;

export const mbCellX = (s: number): number => MB.GX + (s % MB_N) * MB.CELL;
export const mbCellY = (s: number): number => MB.GY + Math.floor(s / MB_N) * MB.CELL;

/** 节点的横坐标：叶子等距，往上一层取两个子节点的中点 */
export function mbNodeX(prefix: string): number {
  const span = 2 ** (MB_DEPTH - prefix.length);
  const first = mbIndex(prefix) * span;
  return MB.LEAF_X0 + MB.LEAF_DX * (first + (span - 1) / 2);
}

/** 下标、上标的数字：V₅、γ⁵ */
export const mbSub = (k: number): string => [...String(k)].map((d) => '₀₁₂₃₄₅₆₇₈₉'[Number(d)]).join('');
export const mbSup = (k: number): string => [...String(k)].map((d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)]).join('');

/** 读数：三位小数；格子里两位 */
export const mbFmt = (v: number): string => v.toFixed(3);
export const mbCell = (v: number): string => (Math.abs(v) < 0.005 ? '0' : v.toFixed(2)).replace('-', '−');
```

- [ ] **Step 4: 组件**

新建 `src/components/viz/MdpBellmanStepper.tsx`：

```tsx
import type { ReactNode } from 'react';
import {
  MB,
  MB_ARROWS,
  MB_DEPTH,
  MB_GOAL,
  MB_GRID_K,
  MB_LEAF,
  MB_VSTAR,
  mbBestPath,
  mbCell,
  mbCellX,
  mbCellY,
  mbFmt,
  mbGreedy,
  mbHistory,
  mbIndex,
  mbLevel,
  mbNodeX,
  mbReadout,
  mbSolve,
  mbStar,
  mbSub,
  mbSup,
  mbTerminal,
  mbUniform,
} from '../../lib/mdp-bellman';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 7 步：网格上的 V₀、V₁、V₂、V₅、V* 和贪心策略，再换成 LLM 的确定树、在树上倒推 */
export const MB_STEP_DEFS: StepDef[] = [
  {
    title: '① 网格世界：状态、动作、转移和 reward',
    caption:
      '16 个格子是状态。右上角的终点（走进去 +1）和它下面的陷阱（走进去 −1）是终止状态，价值记成 0；走进别的格子都是 −0.04，撞墙留在原地也算一步。每格有上、下、左、右 4 个动作，右边的小图是转移：0.8 的概率走向想去的方向，0.1、0.1 滑向两侧。γ = 0.9。值迭代从 V₀ = 0 开始，格子里写的是当前的 V，下面横条的长短是 |V|（主色是正，警示色是负）。',
  },
  {
    title: '② V₁：只看一步',
    caption:
      'V₁(s) = max_a [r(s, a) + γ Σ P(s′|s, a) V₀(s′)]，V₀ 全是 0，所以 V₁ 就是走一步的期望 reward r(s, a) 里最大的那个。终点左边那格选「右」：0.8 × 1 + 0.1 × (−0.04) + 0.1 × (−0.04) = 0.792。其余的格子最好也只能拿到 −0.04（陷阱旁边的格子选一个滑不进陷阱的方向）。Bellman 残差 ‖V₁ − V₀‖∞ 就是 0.792。',
  },
  {
    title: '③ V₂：价值往外传一格',
    caption:
      'V₂ 拿 V₁ 再备份一次：终点左边那格的价值传到了它的两个邻居（0.52、0.43），别的格子是两步的 −0.04 − 0.9 × 0.04 = −0.076。每一轮所有格子都用上一轮的 V 同时更新；边算边用新值（in-place）也收敛，但中间的 Vₖ 不是这些数。',
  },
  {
    title: '④ V₅：误差的上界每轮乘上 γ',
    caption:
      '五轮以后，离终点 5 步以内的格子都有了正的价值，左下角离终点 6 步，还是负的。Bellman 最优备份在 ‖·‖∞ 下是 γ-压缩，V* 是它的不动点，所以离 V* 的误差每轮至少乘上 γ：‖Vₖ − V*‖∞ ≤ γᵏ‖V₀ − V*‖∞，读数里两边都写出来了。对 V₅ 贪心得到的策略已经和最优策略一样，误差却还有 0.461：策略比价值先收敛。',
  },
  {
    title: '⑤ V* 和贪心策略',
    caption:
      '一直迭代到残差小于 10⁻⁶（第 24 轮），得到 V*。对 V* 贪心，每格取 r(s, a) + γ Σ P(s′|s, a) V*(s′) 最大的动作（箭头），就是最优策略：最上面一行往右，其余大多往上；陷阱下面的两格往左绕开陷阱，因为往上有 0.8 的概率走进去。',
  },
  {
    title: '⑥ LLM 的 MDP：状态是前缀，转移是确定的',
    caption:
      '换成生成回答：状态是题目加上已经写出的 token，动作是下一个 token，转移是确定的，就是把 token 接在后面，所以状态连成一棵树。这里词表只有 a、b，回答长 3 个 token，8 个叶子是 8 条回答；reward 只在写完时给（结果奖励，数是编的），中间每一步都是 0，γ = 1。',
  },
  {
    title: '⑦ 树上倒推：从叶子往根取最大',
    caption:
      '视野有限、转移确定时，从最后一层往回算一遍就解出 Bellman 最优方程：V*(前缀) = max(V*(前缀 a), V*(前缀 b))。主色的路径是最优回答 abb，V*(根) = 0.9，就是 8 条回答里最大的 reward。均匀乱写的策略，V^π 是子节点的平均：先写 b 的 0.475 比先写 a 的 0.45 高，可最优的第一个 token 是 a，评估一个策略和求最优策略不是一回事。真实的词表有十几万个 token、回答有几千个 token，这棵树没法展开。',
  },
];

/** 网格的第 step 步画哪一轮的 V（第 ⑤ 步是 V*） */
const gridV = (step: number): number[] => (step < MB_GRID_K.length ? mbHistory(MB_GRID_K[step])[MB_GRID_K[step]] : MB_VSTAR);

/** 对 V_k 贪心的策略和最优策略有几格不同（只在 k = 5 时用：V₁、V₂ 的 Q 有并列，并列怎么取会改变答案） */
export function mbPolicyDiff(k: number): number {
  const best = mbGreedy(MB_VSTAR);
  return mbGreedy(mbHistory(k)[k]).filter((a, s) => a !== best[s]).length;
}

/** 贪心策略里每个方向各有几格 */
export function mbPolicyCounts(): number[] {
  const pi = mbGreedy(MB_VSTAR);
  return MB_ARROWS.map((_, a) => pi.filter((x) => x === a).length);
}

function Grid({ step }: { step: number }) {
  const V = gridV(step);
  const pi = step === 4 ? mbGreedy(MB_VSTAR) : null;
  const bar = MB.CELL - 10;
  return (
    <>
      <g className="mdb__vals" data-hl={step === 0 ? undefined : 'vi'}>
        {V.map((v, s) => {
          const x = mbCellX(s);
          const y = mbCellY(s);
          if (mbTerminal(s))
            return (
              <g key={s} className={s === MB_GOAL ? 'mdb__cell mdb__cell--goal' : 'mdb__cell mdb__cell--trap'} data-s={s}>
                <rect x={x + 1} y={y + 1} width={MB.CELL - 2} height={MB.CELL - 2} rx={3} />
                <text className="mdb__tag" x={x + MB.CELL / 2} y={y + 18} textAnchor="middle">
                  {s === MB_GOAL ? '终点' : '陷阱'}
                </text>
                <text className="mdb__tag" x={x + MB.CELL / 2} y={y + 31} textAnchor="middle">
                  {s === MB_GOAL ? '+1' : '−1'}
                </text>
              </g>
            );
          return (
            <g key={s} className="mdb__cell" data-s={s}>
              <rect x={x + 1} y={y + 1} width={MB.CELL - 2} height={MB.CELL - 2} rx={3} />
              <text className="mdb__v" x={x + MB.CELL / 2} y={y + (pi ? 29 : 24)} textAnchor="middle">
                {mbCell(v)}
              </text>
              <rect className={v < 0 ? 'mdb__bar mdb__bar--neg' : 'mdb__bar'} x={x + 5} y={y + MB.CELL - 9} width={Math.round(Math.min(1, Math.abs(v)) * bar * 100) / 100} height={3} />
            </g>
          );
        })}
      </g>
      {pi && (
        <g className="mdb__policy" data-hl="greedy">
          {pi.map((a, s) =>
            a < 0 ? null : (
              <text key={s} className="mdb__arrow" data-a={a} x={mbCellX(s) + MB.CELL / 2} y={mbCellY(s) + 15} textAnchor="middle">
                {MB_ARROWS[a]}
              </text>
            ),
          )}
        </g>
      )}
      <Legend />
    </>
  );
}

/** 右边的小图：选「右」时往哪走，以及 reward 和 γ */
function Legend() {
  const cx = MB.LEG_X + 40;
  const cy = 52;
  return (
    <g className="mdb__legend">
      <text className="mdb__leg" x={MB.LEG_X} y={20}>
        转移（选「右」）：
      </text>
      <rect className="mdb__legcell" x={cx - 10} y={cy - 10} width={20} height={20} rx={2} />
      <line className="mdb__legarrow" x1={cx + 10} y1={cy} x2={cx + 30} y2={cy} />
      <line className="mdb__legarrow mdb__legarrow--slip" x1={cx} y1={cy - 10} x2={cx} y2={cy - 22} />
      <line className="mdb__legarrow mdb__legarrow--slip" x1={cx} y1={cy + 10} x2={cx} y2={cy + 22} />
      <text className="mdb__leg" x={cx + 32} y={cy + 3}>
        0.8
      </text>
      <text className="mdb__leg" x={cx + 4} y={cy - 18}>
        0.1
      </text>
      <text className="mdb__leg" x={cx + 4} y={cy + 25}>
        0.1
      </text>
      <text className="mdb__leg" x={MB.LEG_X} y={104}>
        走进终点 +1
      </text>
      <text className="mdb__leg" x={MB.LEG_X} y={118}>
        走进陷阱 −1
      </text>
      <text className="mdb__leg" x={MB.LEG_X} y={132}>
        其余每步 −0.04
      </text>
      <text className="mdb__leg" x={MB.LEG_X} y={146}>
        γ = 0.9
      </text>
    </g>
  );
}

function Tree({ solved }: { solved: boolean }) {
  const best = mbBestPath();
  const onPath = (p: string) => solved && best.startsWith(p);
  const nodes: ReactNode[] = [];
  const edges: ReactNode[] = [];
  for (let d = 0; d <= MB_DEPTH; d++) {
    for (const p of mbLevel(d)) {
      const x = mbNodeX(p);
      const y = MB.TREE_Y[d];
      if (d > 0) {
        const parent = p.slice(0, -1);
        const px = mbNodeX(parent);
        const py = MB.TREE_Y[d - 1] + MB.NODE_H;
        edges.push(
          <g key={`e${p}`} className={onPath(p) ? 'mdb__edge mdb__edge--best' : 'mdb__edge'}>
            <line x1={px} y1={py} x2={x} y2={y} />
            <text className="mdb__tok" x={(px + x) / 2 + (p.endsWith('a') ? -6 : 6)} y={(py + y) / 2 + 3} textAnchor="middle">
              {p.slice(-1)}
            </text>
          </g>,
        );
      }
      const leaf = d === MB_DEPTH;
      const label = leaf ? String(MB_LEAF[mbIndex(p)]) : solved ? mbStar(p).toFixed(2) : d === 0 ? '题目' : '';
      nodes.push(
        <g key={`n${p}`} className={`mdb__node${leaf ? ' mdb__node--leaf' : ''}${onPath(p) ? ' mdb__node--best' : ''}`} data-p={p} data-hl={leaf ? 'leaf' : solved ? 'backup' : undefined}>
          <rect x={x - MB.NODE_W / 2} y={y} width={MB.NODE_W} height={MB.NODE_H} rx={3} />
          <text x={x} y={y + 10.5} textAnchor="middle">
            {label}
          </text>
          {leaf && (
            <text className="mdb__seq" x={x} y={y + MB.NODE_H + 11} textAnchor="middle">
              {p}
            </text>
          )}
        </g>,
      );
    }
  }
  return (
    <>
      {edges}
      {nodes}
    </>
  );
}

function Readouts({ step }: { step: number }) {
  if (step === 0)
    return (
      <p className="mdb__row">
        {'V₀ = 0，离 V* 的误差 ‖V₀ − V*‖∞ = '}
        <b data-v="err0">{mbFmt(mbReadout(0).error)}</b>
      </p>
    );
  if (step < MB_GRID_K.length) {
    const r = mbReadout(MB_GRID_K[step]);
    const k = mbSub(r.k);
    return (
      <>
        <p className="mdb__row" data-hl="res">
          {`Bellman 残差 ‖V${k} − V${mbSub(r.k - 1)}‖∞ = `}
          <b data-v="res">{mbFmt(r.residual!)}</b>
        </p>
        <p className="mdb__row">
          {`离 V* 的误差 ‖V${k} − V*‖∞ = `}
          <b data-v="err">{mbFmt(r.error)}</b>
          {` ≤ γ${mbSup(r.k)}‖V₀ − V*‖∞ = `}
          <b data-v="bound">{mbFmt(r.bound)}</b>
        </p>
        {r.k === 5 && (
          <p className="mdb__row" data-hl="greedy">
            {'对 V₅ 贪心：和最优策略有 '}
            <b data-v="diff">{String(mbPolicyDiff(5))}</b>
            {' 格不同'}
          </p>
        )}
      </>
    );
  }
  if (step === 4) {
    const [up, , left, right] = mbPolicyCounts();
    return (
      <>
        <p className="mdb__row" data-hl="res">
          {'残差第一次小于 10⁻⁶：第 '}
          <b data-v="iters">{String(mbSolve(1e-6).iters)}</b>
          {' 轮'}
        </p>
        <p className="mdb__row" data-hl="greedy">
          {'对 V* 贪心：'}
          <b data-v="up">{String(up)}</b>
          {' 格往上，'}
          <b data-v="right">{String(right)}</b>
          {' 格往右，'}
          <b data-v="left">{String(left)}</b>
          {' 格往左'}
        </p>
      </>
    );
  }
  if (step === 5) {
    const i = MB_LEAF.reduce((b, v, j) => (v > MB_LEAF[b] ? j : b), 0);
    return (
      <p className="mdb__row" data-hl="leaf">
        {'8 条回答里 reward 最大的：'}
        <b data-v="argmax">{mbLevel(MB_DEPTH)[i]}</b>
        {'，'}
        <b data-v="max">{mbFmt(MB_LEAF[i])}</b>
      </p>
    );
  }
  return (
    <>
      <p className="mdb__row" data-hl="backup">
        {'倒推：V*(根) = '}
        <b data-v="root">{mbFmt(mbStar(''))}</b>
        {'，最优回答 '}
        <b data-v="path">{mbBestPath()}</b>
      </p>
      <p className="mdb__row">
        {'均匀策略：V^π(a) = '}
        <b data-v="pia">{mbFmt(mbUniform('a'))}</b>
        {'，V^π(b) = '}
        <b data-v="pib">{mbFmt(mbUniform('b'))}</b>
      </p>
    </>
  );
}

/**
 * 第 step 步：第 ①–⑤ 步是 4×4 的网格（格子里是 V，下面横条的长短是 |V|，第 ⑤ 步加贪心的箭头，右边是转移和 reward 的说明），
 * 第 ⑥、⑦ 步是词表 {a, b}、长度 3 的树（叶子是 reward，第 ⑦ 步每个节点写 V*，主色的是最优回答）。
 * 联动 key：vi（格子里的 V ↔ value_iteration 里备份的一行）、res（残差那一行读数 ↔ 算残差的一行）、greedy（箭头和策略那一行读数 ↔ 取 argmax 的一行）、
 * leaf（叶子 ↔ backward_induction 里返回 reward 的一行）、backup（第 ⑦ 步的内部节点和根的读数 ↔ 取最大的一行）。
 */
export function MdpBellmanFigure({ step }: { step: number }) {
  const grid = step <= 4;
  return (
    <div className="mdb" data-step={step}>
      <Board width={MB.W} height={MB.H} label={`MDP 和 Bellman 方程第 ${step + 1} 步：${MB_STEP_DEFS[step].title}`}>
        {grid ? <Grid step={step} /> : <Tree solved={step === 6} />}
      </Board>
      <div className="mdb__read mono">
        <Readouts step={step} />
      </div>
    </div>
  );
}

/** mdp-bellman 页「图示」：网格世界上的值迭代，再到 LLM 的确定树上倒推，七步 */
export default function MdpBellmanStepper() {
  return (
    <Stepper label="MDP 和 Bellman 方程：4×4 网格世界上的值迭代 V₁、V₂、V₅ 到 V* 和贪心策略，再在词表 2、长度 3 的 LLM 确定树上倒推" steps={MB_STEP_DEFS}>
      {(step) => <MdpBellmanFigure step={step} />}
    </Stepper>
  );
}

```

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/mdp-bellman.test.tsx`
Expected：`Tests  14 passed (14)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- MdpBellmanStepper（mdp-bellman 的「图示」：4×4 网格世界上的值迭代和贪心策略，LLM 的确定树上倒推） ---------- */
.mdb .viz-svg { max-width: 560px; margin-inline: auto; }
.mdb__cell rect { fill: var(--surface); stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .mdb__v { font-size: 9px; fill: var(--text); }
.viz-svg .mdb__tag { font-size: 8px; fill: var(--text); }
/* 字不接指针，悬停和点按落在格子上（和树的节点一样） */
.viz-svg .mdb__v, .viz-svg .mdb__tag { pointer-events: none; }
/* 终点和陷阱：成功色和警示色的底，字用同一组颜色 */
.mdb__cell--goal rect { fill: var(--ok-bg); stroke: var(--ok); }
.viz-svg .mdb__cell--goal .mdb__tag { fill: var(--ok); }
.mdb__cell--trap rect { fill: var(--warn-bg); stroke: var(--warn-text); }
.viz-svg .mdb__cell--trap .mdb__tag { fill: var(--warn-text); }
/* 格子下面的横条：长短是 |V|，主色是正，警示色是负 */
.mdb__cell .mdb__bar { fill: var(--accent); stroke: none; }
.mdb__cell .mdb__bar--neg { fill: var(--warn); }
.viz-svg .mdb__arrow { font-size: 11px; fill: var(--accent); font-weight: 700; }
.viz-svg .mdb__leg { font-size: 7.5px; fill: var(--text-2); }
.mdb__legcell { fill: var(--surface); stroke: var(--viz-muted); stroke-width: 1; }
.mdb__legarrow { stroke: var(--accent); stroke-width: 1.5; }
.mdb__legarrow--slip { stroke: var(--viz-muted); stroke-dasharray: 2 1.5; }
/* 树：边上写 token，叶子写 reward，第 ⑦ 步内部节点写 V*，最优回答的路径用主色 */
.mdb__edge line { stroke: var(--viz-muted); stroke-width: 1; }
.mdb__edge--best line { stroke: var(--accent); stroke-width: 2; }
.viz-svg .mdb__tok { font-size: 8px; fill: var(--text-2); }
.viz-svg .mdb__edge--best .mdb__tok { fill: var(--accent); font-weight: 700; }
.mdb__node rect { fill: var(--surface); stroke: var(--viz-muted); stroke-width: 1; }
.mdb__node--best rect { stroke: var(--accent); stroke-width: 1.5; }
.viz-svg .mdb__node text { font-size: 8px; fill: var(--text); pointer-events: none; }
.viz-svg .mdb__node .mdb__seq { font-size: 7.5px; fill: var(--text-2); }
.mdb__read { margin: 8px 0 0; font-size: 0.78rem; line-height: 1.7; }
.mdb__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.mdb__read b { color: var(--accent); }
.mdb__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
/* 横条只有 3 高，点亮时描边细一点 */
.viz-svg [data-hl-on] .mdb__bar { stroke-width: 0.5px; }
```

终点和陷阱用 `--ok-bg` / `--ok`、`--warn-bg` / `--warn-text`（`contrast.test.ts` 的 `PAIRS` 里都有）；格子下面的横条主色是正、`--warn` 是负；第 ⑤ 步的箭头和最优回答的路径用主色。格子和树的节点都有表面色的填充，接得到指针（D48）；格子和节点里的字不接指针，悬停、点按落在底下的框上（Task 2 的 E2E 点的是框）。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/mdp-bellman.test.tsx`，看到失败后恢复（先 `cp src/lib/mdp-bellman.ts .superpowers/sdd/9a-logs/mdp-bellman.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样；第 12 到 14 条改的是 `MdpBellmanStepper.tsx`，同样备份）：
1. 边算边用新值（in-place）：`  return V.map((_, s) => Math.max(...MB_ARROWS.map((_, a) => mbQ(V, s, a))));` 改成 `  const W = [...V]; W.forEach((_, s) => (W[s] = Math.max(...MB_ARROWS.map((_, a) => mbQ(W, s, a))))); return W;`：`7 failed`（陷阱左边那格的 V₁ 不再是 −0.04）。
2. reward 记在出发的格子上：`q + p * (mbReward(t) + MB_GAMMA * V[t])` 改成 `q + p * (mbReward(s) + MB_GAMMA * V[t])`：`8 failed`。
3. 滑向两侧的概率只扣一份：`[mbMove(s, a), 1 - 2 * MB_SLIP],` 改成 `[mbMove(s, a), 1 - MB_SLIP],`：`10 failed`。
4. 终止状态不吸收：`  if (mbTerminal(s)) return 0;` 改成 `  void 0;`：`9 failed`。
5. 把 reward 也打了折：`q + p * (mbReward(t) + MB_GAMMA * V[t])` 改成 `q + p * MB_GAMMA * (mbReward(t) + V[t])`：`6 failed`。
6. 滑向反方向而不是两侧：`[mbMove(s, SIDES[a][0]), MB_SLIP],` 改成 `[mbMove(s, a ^ 1), MB_SLIP],`：`8 failed`。
7. 界多乘了一个 γ：`bound: MB_GAMMA ** k * err0` 改成 `bound: MB_GAMMA ** (k + 1) * err0`：`2 failed`。
8. 停止条件放宽：`    if (res < tol) return { V, iters: k };` 改成 `    if (res <= tol * 10) return { V, iters: k };`：`2 failed`（24 轮变成更少）。
9. 树上取平均当成倒推：`  return Math.max(...MB_VOCAB.map((t) => mbStar(prefix + t)));` 改成 `  return MB_VOCAB.reduce((s, t) => s + mbStar(prefix + t), 0) / MB_VOCAB.length;`：`2 failed`。
10. 最优回答按均匀策略的 V^π 选：`p += mbStar(p + 'b') > mbStar(p + 'a') ? 'b' : 'a';` 改成 `p += mbUniform(p + 'b') > mbUniform(p + 'a') ? 'b' : 'a';`：`2 failed`（先写 b）。
11. 节点的横坐标差半格：`first + (span - 1) / 2` 改成 `first + span / 2`：`1 failed`。
12. 第 ⑤ 步画的是 V₅：`[MB_GRID_K[step]] : MB_VSTAR);` 改成 `[MB_GRID_K[step]] : mbHistory(5)[5]);`：`1 failed`。
13. 横条的颜色按 0.1 判断：`className={v < 0 ? 'mdb__bar mdb__bar--neg' : 'mdb__bar'}` 改成 `className={v <= 0.1 ? 'mdb__bar mdb__bar--neg' : 'mdb__bar'}`：`1 failed`。
14. 数成了相同的格子：`.filter((a, s) => a !== best[s]).length;` 改成 `.filter((a, s) => a === best[s]).length;`：`2 failed`（第 ④ 步的读数变成 14）。

第 1、2、3、4、5、9 条在 Task 2 的 Python 一侧有对应的错误，那边的测试也抓得住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `MdpBellmanStepper`（mdp-bellman，`client:visible`）：Stepper，7 步。前 5 步是 4×4 的网格世界：右上角的终点走进去 +1、它下面的陷阱走进去 −1，两格是终止状态（价值 0），走进别的格子 −0.04；每个动作 0.8 走向想去的方向、0.1 和 0.1 滑向两侧，γ = 0.9。从 V₀ = 0 起同步地做值迭代，依次画 V₀、V₁、V₂、V₅ 和 V*（格子里是两位小数的 V，下面横条的长短是 |V|，第 ⑤ 步加贪心的箭头），读数是 Bellman 残差 ‖V_k − V_{k−1}‖∞、离 V* 的误差和 γ^k‖V₀ − V*‖∞（0.792 / 0.789 / 0.835，0.563 / 0.673 / 0.752，0.283 / 0.461 / 0.548），第 ④ 步另给对 V₅ 贪心的策略和最优策略有几格不同（0 格：策略比价值先收敛），残差第一次小于 10⁻⁶ 是第 24 轮，贪心策略 9 格往上、3 格往右、2 格往左。后 2 步是词表 {a, b}、长度 3 的确定树，8 个叶子的 reward 是编的（0.2、0.6、0.1、0.9、0.5、0.4、0.7、0.3），第 ⑦ 步倒推出每个节点的 V*（根 0.9，最优回答 abb），读数另给均匀策略的 V^π(a) = 0.45、V^π(b) = 0.475。联动 key：`vi`（格子里的 V）、`res`（残差那一行读数）、`greedy`（箭头、策略那一行和第 ④ 步对 V₅ 贪心那一行）、`leaf`（叶子和第 ⑥ 步的读数）、`backup`（第 ⑦ 步的内部节点和根那一行）。数据和几何在 `src/lib/mdp-bellman.ts`，和 `solutions/rl-basics/mdp_bellman.py` 是同一个网格、同一棵树；`[data-hl-on]` 的样式在 `viz.css` 的 `mdb__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  99 passed (99)`、`Tests  800 passed (800)`；pytest `557 passed`；`76 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1037 passed`、`11 skipped`（这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/mdp-bellman.ts src/components/viz/MdpBellmanStepper.tsx tests/unit/mdp-bellman.test.tsx src/styles/viz.css README.md
git commit -m "feat: MdpBellmanStepper for mdp-bellman (a 4×4 grid world with a goal, a trap and slippery moves, synchronous value iteration from V0 = 0 through V1, V2 and V5 to V* with the Bellman residual, the error and the γ^k bound, the greedy policy, then a deterministic token tree with vocabulary {a, b} and length 3, outcome rewards at the leaves, backward induction and the uniform policy for contrast)"
```

---

### Task 2: mdp-bellman 知识点（NumPy 解法 + 页面 + E2E），rl-basics 模块的第一页；登记 `MDP`，`RL` 的词条指过来

**推荐模型：** standard（内容照抄；`RL` 的词条加 `topic`，同步备份和 Task 1 的 TS 逐位相同）

**Files:**
- Create: `solutions/rl-basics/mdp_bellman.py`、`solutions/rl-basics/test_mdp_bellman.py`、`src/content/topics/rl-basics/mdp-bellman.mdx`、`tests/e2e/mdp-bellman.spec.ts`
- Modify: `src/data/glossary.ts`（`RL` 加 `topic`，末尾加 `MDP`）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 1 的 `MdpBellmanStepper`（默认导出）、五个联动 key 和 Task 1 Interfaces 里列的类名、`data-v`。
- Produces：
  - 页面 `rl-basics/mdp-bellman`：标题「MDP、回报与 Bellman 方程」，`order: 1`，6 道题 `mdp-bellman-eq`（概念）、`mdp-vi-calc`（计算）、`mdp-pi-vi`（对比）、`mdp-llm`（概念）、`mdp-model-based`（开放）、`mdp-code`（手撕）；这个任务不写 `related`（Task 4 在 `papers:` 前面加 `related:`）。
  - `solutions/rl-basics/` 目录（Task 4、Task 6 的解法也放这里）；`mdp_bellman.py` 的 `gridworld()` 返回 `P[s, a, s′]`、`r[s, a]`，`value_iteration(P, r, gamma, tol)` 返回 `(V, history)`，`policy_iteration` 返回 `(V, policy, iters)`，`backward_induction(node)` 返回 `(value, 最优回答)`。
  - 词表 `MDP`（`topic: 'mdp-bellman'`）；`RL` 的 `topic` 是 `mdp-bellman`。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-basics/test_mdp_bellman.py`：

```python
import itertools

import numpy as np
import pytest

from mdp_bellman import (
    GAMMA,
    GOAL,
    LEAF,
    TRAP,
    backward_induction,
    greedy,
    gridworld,
    move,
    policy_evaluation,
    policy_iteration,
    token_tree,
    uniform_value,
    value_iteration,
)

P, R = gridworld()
INNER = [s for s in range(16) if s not in (GOAL, TRAP)]


def fmt(x):
    return f"{x:.3f}"


def test_the_grid_moves_stay_inside_slip_to_both_sides_and_the_terminal_cells_absorb():
    assert move(0, 0) == 0 and move(0, 3) == 1 and move(15, 1) == 15
    assert np.allclose(P.sum(axis=2), 1.0)
    assert P[2, 3, GOAL] == pytest.approx(0.8) and P[2, 3, 2] == pytest.approx(0.1) and P[2, 3, 6] == pytest.approx(0.1)
    assert R[2, 3] == pytest.approx(0.792)
    assert P[GOAL, 0, GOAL] == 1.0 and R[TRAP].tolist() == [0.0] * 4


def test_v1_and_v2_are_synchronous_sweeps_from_zero():
    _, h = value_iteration(P, R, GAMMA)
    assert h[0].tolist() == [0.0] * 16
    assert h[1][2] == pytest.approx(0.792)
    assert np.allclose(h[1][[s for s in INNER if s != 2]], -0.04)  # 陷阱左边那格也选一个滑不进陷阱的方向
    assert h[2][1] == pytest.approx(0.52304) and h[2][6] == pytest.approx(0.43064)
    assert h[2][0] == pytest.approx(-0.076) and h[2][15] == pytest.approx(-0.076)


def test_the_figure_readouts_residual_error_and_the_gamma_k_bound():
    V, h = value_iteration(P, R, GAMMA, tol=1e-13)
    err0 = np.max(np.abs(h[0] - V))
    got = [(fmt(np.max(np.abs(h[k] - h[k - 1]))), fmt(np.max(np.abs(h[k] - V))), fmt(GAMMA**k * err0)) for k in (1, 2, 5)]
    assert fmt(err0) == "0.928"
    assert got == [("0.792", "0.789", "0.835"), ("0.563", "0.673", "0.752"), ("0.283", "0.461", "0.548")]
    assert [fmt(V[s]) for s in (0, 1, 2, 4, 11, 12, 15)] == ["0.597", "0.749", "0.928", "0.488", "0.204", "0.297", "0.238"]
    _, h6 = value_iteration(P, R, GAMMA, tol=1e-6)
    assert len(h6) - 1 == 24  # 残差第一次小于 1e−6 是第 24 轮


def test_the_error_contracts_by_gamma_every_sweep():
    V, h = value_iteration(P, R, GAMMA, tol=1e-13)
    e = [np.max(np.abs(x - V)) for x in h[:41]]
    for k in range(1, 41):
        assert e[k] <= GAMMA * e[k - 1] + 1e-12
        assert e[k] <= GAMMA**k * e[0] + 1e-12


def test_value_iteration_and_policy_iteration_agree_on_the_figure_policy():
    V_vi, _ = value_iteration(P, R, GAMMA, tol=1e-13)
    V_pi, pol, iters = policy_iteration(P, R, GAMMA)
    assert np.allclose(V_vi, V_pi, atol=1e-10)
    assert greedy(P, R, V_vi, GAMMA)[INNER].tolist() == pol[INNER].tolist() == [3, 3, 3, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2]
    assert iters == 3  # 从「全部往上」出发：改 10 格、改 5 格、不再变
    _, h = value_iteration(P, R, GAMMA)
    assert greedy(P, R, h[5], GAMMA)[INNER].tolist() == pol[INNER].tolist()  # 对 V5 贪心已经是最优策略


def test_policy_evaluation_is_the_fixed_point_of_the_bellman_expectation_equation():
    for pi in (np.full((16, 4), 0.25), np.eye(4)[[3] * 16], np.eye(4)[[1, 2, 0, 0] * 4]):
        V = policy_evaluation(P, R, pi, GAMMA)
        W = np.zeros(16)
        for _ in range(2000):
            W = (pi * (R + GAMMA * P @ W)).sum(axis=1)
        assert np.allclose(V, W, atol=1e-10)


def test_policy_improvement_never_makes_any_state_worse():
    pi = np.full((16, 4), 0.25)
    for _ in range(4):
        V = policy_evaluation(P, R, pi, GAMMA)
        new = np.eye(4)[greedy(P, R, V, GAMMA)]
        V_new = policy_evaluation(P, R, new, GAMMA)
        assert np.all(V_new >= V - 1e-12)
        pi = new
    assert np.allclose(V_new, value_iteration(P, R, GAMMA, tol=1e-13)[0], atol=1e-10)


def test_backward_induction_on_the_figure_tree():
    assert backward_induction(token_tree()) == (0.9, "abb")
    assert backward_induction(token_tree()["b"]) == (0.7, "ba")
    assert fmt(uniform_value(token_tree()["a"])) == "0.450"
    assert fmt(uniform_value(token_tree()["b"])) == "0.475"
    assert token_tree()["a"]["b"]["a"] == LEAF[2]


def _tree(vocab, depth, reward, prefix=""):
    if len(prefix) == depth:
        return reward(prefix)
    return {t: _tree(vocab, depth, reward, prefix + t) for t in vocab}


def test_backward_induction_equals_brute_force_with_gamma_one():
    for vocab, depth, mult in (("ab", 3, 7), ("xyz", 4, 5), ("abcd", 3, 13)):
        def reward(seq, mult=mult, vocab=vocab):
            i = sum(vocab.index(t) * len(vocab) ** j for j, t in enumerate(seq))
            return ((i * mult) % 17) / 16

        best = max(reward("".join(s)) for s in itertools.product(vocab, repeat=depth))
        v, seq = backward_induction(_tree(vocab, depth, reward))
        assert v == best and reward(seq) == best and len(seq) == depth
```

读数和 Task 1 的单元测试是同一组数（0.792 / 0.789 / 0.835 等），第 24 轮、策略迭代 3 轮、对 $V_5$ 贪心已经最优都是计划作者用这份代码算的（Design decision 5）。`test_v1_and_v2_are_synchronous_sweeps_from_zero` 锁同步备份：in-place 的版本里陷阱左边那格的 $V_1$ 会用到同一轮已经更新的邻居。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-basics/test_mdp_bellman.py -q`
Expected：`ModuleNotFoundError: No module named 'mdp_bellman'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-basics/mdp_bellman.py`：

```python
"""MDP 和 Bellman 方程：策略评估（解线性方程）、值迭代、策略迭代，以及 LLM 的确定树上倒推（NumPy）。网格和树都和 mdp-bellman 页的图一样。"""

import numpy as np

N = 4  # 4×4 的网格，格子按行编号 0 到 15
GOAL, TRAP = 3, 7  # 右上角的终点（走进去 +1）和它下面的陷阱（走进去 −1），都是终止状态
STEP, GAMMA, SLIP = -0.04, 0.9, 0.1  # 走进别的格子的 reward、折扣、滑向每一侧的概率
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))  # 上、下、左、右
SIDES = ((2, 3), (2, 3), (0, 1), (0, 1))  # 每个动作会滑向的两侧
VOCAB = ("a", "b")
LEAF = (0.2, 0.6, 0.1, 0.9, 0.5, 0.4, 0.7, 0.3)  # 8 条长度 3 的回答（aaa 到 bbb）的 reward，是编的


def move(s, a):
    """从格子 s 朝方向 a 走一格，出界就留在原地。"""
    row, col = divmod(s, N)
    row, col = row + MOVES[a][0], col + MOVES[a][1]
    return row * N + col if 0 <= row < N and 0 <= col < N else s


def gridworld():
    """图里的网格：P[s, a, s′] 是转移概率，r[s, a] 是这一步的期望 reward；终止状态留在原地、reward 为 0。"""
    S = N * N
    P = np.zeros((S, 4, S))
    enter = np.full(S, STEP)
    enter[GOAL], enter[TRAP] = 1.0, -1.0
    for s in range(S):
        for a in range(4):
            if s in (GOAL, TRAP):
                P[s, a, s] = 1.0
                continue
            for b, p in ((a, 1 - 2 * SLIP), (SIDES[a][0], SLIP), (SIDES[a][1], SLIP)):
                P[s, a, move(s, b)] += p
    r = P @ enter
    r[[GOAL, TRAP]] = 0.0
    return P, r


def token_tree(prefix=""):
    """词表 {a, b}、长度 3 的确定树：内部节点是 {token: 子树}，叶子是那条回答的 reward。"""
    if len(prefix) == 3:
        return LEAF[int(prefix.replace("a", "0").replace("b", "1"), 2)]
    return {t: token_tree(prefix + t) for t in VOCAB}


def uniform_value(node):
    """均匀策略（每个 token 一样可能）下的 V^π：子节点的平均。"""
    if not isinstance(node, dict):
        return node
    return sum(uniform_value(c) for c in node.values()) / len(node)


# @region:main
def policy_evaluation(P, r, pi, gamma):
    # @step:1 策略评估：V^π = r^π + γP^π V^π 是一组线性方程，直接解 (I − γP^π) V = r^π
    P_pi = np.einsum("sa,sat->st", pi, P)  # P^π[s, s′] = Σ_a π(a|s) P(s′|s, a)
    r_pi = (pi * r).sum(axis=1)
    # 💡 γ < 1 时 I − γP^π 一定可逆：P^π 每行加起来是 1，特征值的模都不超过 1
    return np.linalg.solve(np.eye(len(r_pi)) - gamma * P_pi, r_pi)


def q_values(P, r, V, gamma):
    # Q(s, a) = r(s, a) + γ Σ_s′ P(s′|s, a) V(s′)
    return r + gamma * P @ V


def value_iteration(P, r, gamma, tol=1e-10, max_iter=100_000):
    # @step:2 值迭代：从 V₀ = 0 起反复做 Bellman 最优备份 V ← max_a Q，残差小于 tol 就停；返回 V* 和每一轮的 V_k
    V = np.zeros(r.shape[0])
    history = [V]
    for _ in range(max_iter):
        # ⚠️ 右边整个用上一轮的 V（同步）；边算边写回的 in-place 版本也收敛，但中间的 V_k 不是这些数
        V_new = q_values(P, r, V, gamma).max(axis=1)  # @hl:vi
        res = np.max(np.abs(V_new - V))  # @hl:res
        V = V_new
        history.append(V)
        if res < tol:
            return V, history
    raise RuntimeError("value iteration did not converge")


def greedy(P, r, V, gamma):
    # @step:3 对 V 贪心：每个状态取 Q 最大的动作，并列时取编号小的
    return np.argmax(q_values(P, r, V, gamma), axis=1)  # @hl:greedy


def policy_iteration(P, r, gamma):
    # @step:4 策略迭代：解出当前策略的 V^π，再对它贪心；策略不再变就停，返回 V、策略和轮数
    S, A = r.shape
    policy = np.zeros(S, dtype=int)
    for it in range(1, 1000):
        V = policy_evaluation(P, r, np.eye(A)[policy], gamma)
        new = greedy(P, r, V, gamma)
        # 💡 策略改进定理：对 V^π 贪心得到的 π′ 处处 V^π′ ≥ V^π；确定策略只有有限个，所以有限轮内停下
        if np.array_equal(new, policy):
            return V, policy, it
        policy = new
    raise RuntimeError("policy iteration did not converge")


def backward_induction(node):
    # @step:5 LLM 的确定树上倒推：叶子返回 reward，内部节点取子节点里最大的，同时记下最优的回答
    if not isinstance(node, dict):
        return node, ""  # @hl:leaf
    best_v, best_seq = None, None
    for token, child in node.items():
        v, seq = backward_induction(child)
        if best_v is None or v > best_v:  # @hl:backup
            best_v, best_seq = v, token + seq
    return best_v, best_seq
# @endregion
```

`# @region:main` 里是页面上展示的五个函数，网格和树的构造在区域外面。`# @hl:` 的五个 key 和 Task 1 的图一样。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-basics/test_mdp_bellman.py -q`
Expected：`9 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-basics/test_mdp_bellman.py -q`（在仓库根目录跑，torch 2.15 的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`9 passed`。这份解法只用 NumPy，和 torch 的版本无关。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npm run test:py -- solutions/rl-basics/test_mdp_bellman.py -q`，看到失败后恢复（先 `cp solutions/rl-basics/mdp_bellman.py .superpowers/sdd/9a-logs/mdp_bellman.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. 边算边用新值（in-place）：`V_new = q_values(P, r, V, gamma).max(axis=1)  # @hl:vi` 改成 `V_new = V.copy(); [V_new.__setitem__(s, (r[s] + gamma * P[s] @ V_new).max()) for s in range(len(V))]  # @hl:vi`：`4 failed`。
2. `P^π` 的下标写反：`"sa,sat->st"` 改成 `"sa,sat->ts"`：`3 failed`。
3. 贪心取了最小：`return np.argmax(q_values` 改成 `return np.argmin(q_values`：`2 failed`。
4. 策略迭代的轮数从 0 数：`for it in range(1, 1000):` 改成 `for it in range(0, 1000):`：`1 failed`（3 变成 2）。
5. 树上取了最小：`if best_v is None or v > best_v:` 改成 `if best_v is None or v < best_v:`：`2 failed`。
6. 终止状态还在拿 reward：`r[[GOAL, TRAP]] = 0.0` 改成 `pass`：`4 failed`。
7. 残差用了平均：`res = np.max(np.abs(V_new - V))` 改成 `res = np.mean(np.abs(V_new - V))`：`1 failed`（24 轮变成更少）。
8. 解线性方程时 `P^π` 转置了：`np.eye(len(r_pi)) - gamma * P_pi` 改成 `np.eye(len(r_pi)) - gamma * P_pi.T`：`3 failed`。
9. 滑向反方向而不是两侧：`SIDES = ((2, 3), (2, 3), (0, 1), (0, 1))` 改成 `SIDES = ((1, 1), (0, 0), (3, 3), (2, 2))`：`4 failed`。
10. $Q$ 里漏了转移：`return r + gamma * P @ V` 改成 `return r + gamma * V[:, None]`：`4 failed`。
11. 回答拼反了：`best_v, best_seq = v, token + seq` 改成 `best_v, best_seq = v, seq + token`：`2 failed`。
12. 均匀策略取了最大：`return sum(uniform_value(c) for c in node.values()) / len(node)` 改成 `return max(uniform_value(c) for c in node.values())`：`1 failed`。
13. 想去的方向是 0.9：`(a, 1 - 2 * SLIP)` 改成 `(a, 1 - SLIP)`：`5 failed`。
14. reward 也打了折：`r = P @ enter` 改成 `r = P @ enter * GAMMA`：`3 failed`。

第 1、3、5、6、9、13、14 条和 Task 1 的第 1、9、4、6、3、5 条是同一类错误，两边的测试都抓得住。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/mdp-bellman.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/mdp-bellman/';
const FIG = 'figure.viz-stepper';
const CODE = 'figure.ac';
const LINES = {
  vi: 'V_new = q_values(P, r, V, gamma).max(axis=1)',
  res: 'res = np.max(np.abs(V_new - V))',
  greedy: 'return np.argmax(q_values(P, r, V, gamma), axis=1)',
  leaf: 'return node, ""',
  backup: 'if best_v is None or v > best_v:',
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
  await expect(fig.locator('.viz-stepper__count')).toHaveText(`${n + 1} / 7`);
  return fig;
}

const readouts = async (fig: Locator, want: Record<string, string>) => {
  for (const [key, text] of Object.entries(want)) await expect(fig.locator(`[data-v="${key}"]`), key).toHaveText(text);
};

/**
 * D43：按实际渲染的字宽量（viewBox 宽 320）。格子里的数字和终点、陷阱的字在 44 宽的格子里每边留 3；
 * 树的节点框宽 30，字每边留 1.5；叶子下面的回答不超过叶子的间距 38 减 4；右边说明的字不超出 viewBox。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const len = (t: Element) => (t as SVGTextContentElement).getComputedTextLength();
    const all = (sel: string, room: (t: Element) => number) => [...root.querySelectorAll(sel)].map((t) => ({ label: t.textContent, len: len(t), room: room(t) }));
    return [
      ...all('.mdb__v', () => 44 - 2 - 6),
      ...all('.mdb__tag', () => 44 - 2 - 6),
      ...all('.mdb__node text:not(.mdb__seq)', () => 30 - 3),
      ...all('.mdb__seq', () => 38 - 4),
      ...all('.mdb__leg', (t) => 320 - 2 - (t as SVGTextElement).x.baseVal[0].value),
    ];
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) expect(x.len, `"${x.label}" fits`).toBeLessThanOrEqual(x.room);
}

test('the stepper walks value iteration from V0 to V*, the greedy policy, and backward induction on the token tree', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  const corner = fig.locator('.mdb__cell[data-s="0"] .mdb__v');

  await expect(fig.locator('.viz-stepper__count')).toHaveText('1 / 7');
  await expect(fig.locator('.mdb__cell')).toHaveCount(16);
  await expect(fig.locator('.mdb__cell--goal .mdb__tag')).toHaveText(['终点', '+1']);
  await expect(fig.locator('.mdb__cell--trap .mdb__tag')).toHaveText(['陷阱', '−1']);
  await expect(corner).toHaveText('0');
  await readouts(fig, { err0: '0.928' });

  await next.click();
  await expect(corner).toHaveText('−0.04');
  await expect(fig.locator('.mdb__cell[data-s="2"] .mdb__v')).toHaveText('0.79');
  await readouts(fig, { res: '0.792', err: '0.789', bound: '0.835' });

  await next.click();
  await expect(corner).toHaveText('−0.08');
  await readouts(fig, { res: '0.563', err: '0.673', bound: '0.752' });

  await next.click();
  await expect(corner).toHaveText('0.53');
  await readouts(fig, { res: '0.283', err: '0.461', bound: '0.548', diff: '0' });
  await expect(fig.locator('.mdb__row[data-hl="greedy"]')).toHaveText('对 V₅ 贪心：和最优策略有 0 格不同');

  await next.click();
  await expect(corner).toHaveText('0.60');
  // 按格子的编号：最上面一行往右，陷阱下面的两格往左，其余往上
  await expect(fig.locator('.mdb__arrow')).toHaveText(['→', '→', '→', '↑', '↑', '↑', '↑', '↑', '↑', '←', '↑', '↑', '↑', '←']);
  await readouts(fig, { iters: '24', up: '9', right: '3', left: '2' });

  await next.click();
  await expect(fig.locator('.mdb__cell')).toHaveCount(0);
  await expect(fig.locator('.mdb__node')).toHaveCount(15);
  await expect(fig.locator('.mdb__node--leaf text:not(.mdb__seq)')).toHaveText(['0.2', '0.6', '0.1', '0.9', '0.5', '0.4', '0.7', '0.3']);
  await expect(fig.locator('.mdb__node--best')).toHaveCount(0);
  await readouts(fig, { argmax: 'abb', max: '0.900' });

  await next.click();
  await expect(fig.locator('.mdb__node--best text:not(.mdb__seq)')).toHaveText(['0.90', '0.90', '0.90', '0.9']);
  await expect(fig.locator('.mdb__edge--best .mdb__tok')).toHaveText(['a', 'b', 'b']);
  await expect(fig.locator('.mdb__node[data-p="b"] text')).toHaveText('0.70');
  await readouts(fig, { root: '0.900', path: 'abb', pia: '0.450', pib: '0.475' });
  await expect(next).toHaveAttribute('aria-disabled', 'true');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [step, key, n] of [
    // 第 ① 步的 V₀ 不是备份出来的：只有代码一行
    [0, 'vi', 1],
    // 格子那一组 + 代码一行
    [1, 'vi', 2],
    // 残差那一行读数 + 代码一行
    [2, 'res', 2],
    // 对 V₅ 贪心那一行读数 + 代码一行
    [3, 'greedy', 2],
    // 箭头那一组 + 策略那一行读数 + 代码一行
    [4, 'greedy', 3],
    // 8 个叶子 + 读数那一行 + 代码一行
    [5, 'leaf', 10],
    // 第 ⑥ 步还没倒推：只有代码一行
    [5, 'backup', 1],
    // 7 个内部节点 + 根的读数 + 代码一行
    [6, 'backup', 9],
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

test('pointing at a cell, an arrow, a readout, a leaf or an inner node lights the same key and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [step, target, key, n] of [
    [2, '.mdb__cell[data-s="5"] rect', 'vi', 2],
    [2, '.mdb__row[data-hl="res"]', 'res', 2],
    [4, '.mdb__arrow[data-a="3"]', 'greedy', 3],
    [5, '.mdb__node--leaf[data-p="abb"] rect', 'leaf', 10],
    [6, '.mdb__node[data-p="ab"] rect', 'backup', 9],
  ] as const) {
    await page.goto(URL);
    const fig = await stepTo(page, step, mobile);
    await point(fig.locator(target).first(), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the algorithm of the figure, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/mdp_bellman.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def policy_evaluation(P, r, pi, gamma):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「PPO 细节：clip、GAE 与 value model」那一页');
});

test('the goal keeps the success colour, the trap and negative bars the warning colours, and the policy and best path the accent colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  let fig = await stepTo(page, 1);
  expect(await style(fig.locator('.mdb__cell--goal rect'), 'fill')).toBe(await tokenColor(page, '--ok-bg'));
  expect(await style(fig.locator('.mdb__cell--goal .mdb__tag').first(), 'fill')).toBe(await tokenColor(page, '--ok'));
  expect(await style(fig.locator('.mdb__cell--trap rect'), 'fill')).toBe(await tokenColor(page, '--warn-bg'));
  expect(await style(fig.locator('.mdb__cell--trap .mdb__tag').first(), 'fill')).toBe(await tokenColor(page, '--warn-text'));
  expect(await style(fig.locator('.mdb__bar--neg').first(), 'fill')).toBe(await tokenColor(page, '--warn'));
  expect(await style(fig.locator('.mdb__cell[data-s="2"] .mdb__bar'), 'fill')).toBe(accent);
  expect(await style(fig.locator('[data-v="res"]'), 'color')).toBe(accent);
  await page.goto(URL);
  fig = await stepTo(page, 4);
  expect(await style(fig.locator('.mdb__arrow').first(), 'fill')).toBe(accent);
  await page.goto(URL);
  fig = await stepTo(page, 6);
  expect(await style(fig.locator('.mdb__edge--best line').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.mdb__node--best rect').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.mdb__node:not(.mdb__node--best) rect').first(), 'stroke')).toBe(await tokenColor(page, '--viz-muted'));
});

test('the figure fits, and every label fits its cell, its node or the board at every step', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  await expectFiguresFit(page);
  const fig = await hydrate(page, FIG);
  const next = fig.getByRole('button', { name: '下一步 →' });
  for (let i = 0; i < 7; i++) {
    await expect(fig.locator('.viz-stepper__count')).toHaveText(`${i + 1} / 7`);
    await expectLabelsFit(fig);
    if (i < 6) await press(next, mobile);
  }
  await expectFiguresFit(page);
});

test('the glossary sends MDP and RL here, also from the pages that already used RL', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['mdp', 'rl']) {
    await expect(page.locator(`#gl-${id}`), id).toHaveCount(1);
    await expect(page.locator(`#gl-${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  await expect(page.locator('#related a')).toHaveCount(0);
  await page.goto('alignment-rl/rlvr/');
  await expect(page.locator('#gl-rl .gl-pop__link')).toHaveAttribute('href', /\/rl-basics\/mdp-bellman\/$/);
});

test('the rl-basics module lists mdp-bellman first, with code, and the home page links the module', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids[0]).toBe('mdp-bellman');
  await expect(page.locator('article[data-topic="mdp-bellman"]')).toContainText('6 道面试题 · 含手撕');
  await page.goto('./');
  await expect(page.locator('a[data-module="rl-basics"]')).toHaveAttribute('href', /rl-basics\/$/);
});
```

`[data-hl-on]` 的个数按 Task 1 的结构数：格子的 14 个值装在一个 `g.mdb__vals` 里（一个元素），箭头装在一个 `g.mdb__policy` 里；第 ⑥ 步 8 个叶子各带 `leaf`，第 ⑦ 步 7 个内部节点各带 `backup`；读数里带 key 的行各算一个，代码行一个。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改词表之前跑（词表的 `topic: 'mdp-bellman'` 指向还不存在的页面时，构建会报「glossary "MDP": topic "mdp-bellman" does not exist」）。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/mdp-bellman.spec.ts`
Expected：`76 page(s) built`；`16 failed`（页面还不存在，`hydrate` 等不到图）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-basics/mdp-bellman.mdx`：

```mdx
---
title: MDP、回报与 Bellman 方程
module: rl-basics
order: 1
summary: '强化学习的问题先写成 MDP：状态、动作、转移、reward 和折扣。价值函数满足 Bellman 方程，这一步的 reward 加上折扣以后的下一个状态的价值；求最优策略时把对策略的平均换成取最大。模型已知时用动态规划解，策略评估是解一组线性方程，值迭代反复做最优备份、误差每轮至少乘上折扣，策略迭代交替评估和贪心改进。LLM 生成回答也是一个 MDP，状态是前缀，动作是下一个 token，转移是确定的，reward 多在写完时才给'
keyPoints:
  - 'MDP 由状态集合 $\mathcal S$、动作集合 $\mathcal A$、转移 $P(s'' \mid s, a)$、reward $r(s, a)$ 和折扣 $\gamma$ 组成，下一个状态只依赖当前的状态和动作。回报 $R_t = \sum_{k \ge 0} \gamma^k r_{t+k}$；$V^\pi(s)$、$Q^\pi(s, a)$ 是从 $s$ 出发（先做 $a$）、之后按 $\pi$ 走的期望回报，优势 $A^\pi = Q^\pi - V^\pi$'
  - 'Bellman 期望方程 $V^\pi = r^\pi + \gamma P^\pi V^\pi$ 是线性的，$\gamma < 1$ 时 $V^\pi = (I - \gamma P^\pi)^{-1} r^\pi$；最优方程把对 $\pi$ 的平均换成 $\max_a$。最优备份在 $\|\cdot\|_\infty$ 下是 $\gamma$-压缩，所以值迭代收敛到唯一的 $V^*$，$\|V_k - V^*\|_\infty \le \gamma^k \|V_0 - V^*\|_\infty$'
  - '策略迭代交替做完整的策略评估和对 $V^\pi$ 贪心的改进，策略改进定理保证每一步都不变差，有限 MDP 上有限轮就停；值迭代每轮只做一次备份，便宜但要更多轮。本页的网格上，值迭代要 24 轮残差才小于 $10^{-6}$，对 $V_5$ 贪心的策略却已经是最优的；策略迭代解 3 次线性方程就停了'
  - 'LLM 生成回答是一个 MDP，状态是题目 $x$ 加上写出的前缀 $y_{<t}$，动作是下一个 token $y_t$，转移是确定的（接在后面），reward 多在写完时给一次，$\gamma = 1$、长度有上限。ReMax（2310.10505）把快速模拟、确定的转移和轨迹级的 reward 列为 RLHF 的三个性质，并说 PPO 没有利用它们'
  - '把整条回答当成一个动作，就是以题目为上下文的 bandit，2312.11456 把 RLHF 写成带 reverse KL 正则的上下文 bandit。只有结果奖励、不减 baseline、没有概率比时，token 级和序列级的策略梯度一样，因为 $\log \pi(y \mid x) = \sum_t \log \pi(y_t \mid x, y_{<t})$；差别来自每个 token 的 KL 惩罚、依赖前缀的 value、token 级的概率比和 clip，以及 loss 的聚合'
stats:
  - { value: "24 轮 / 3 次", label: "本页的网格上，值迭代要 24 轮残差才小于百万分之一，策略迭代解 3 次线性方程就停（示意）" }
  - { value: "约 46%", label: "ReMax 的摘要：训练 7B 模型时比 PPO 省下的 GPU 显存" }
  - { value: "+7.5 / +4.1", label: "用 DPO 给出 token 级 reward 再做 PPO 的方法，在 Llama-3-8B 上比 PPO 高的点数：AlpacaEval 2（长度控制的胜率）和 Arena-Hard（风格控制的胜率）" }
questions:
  - id: mdp-bellman-eq
    type: 概念
    q: 从回报的定义推出 Bellman 期望方程和最优方程。写成矩阵是什么样？$\gamma < 1$ 时为什么 $V^\pi$ 唯一，$\gamma = 1$ 时要什么条件？
    a: |
      **回报的递推。** 回报 $R_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots$，提出一个 $\gamma$ 就是 $R_t = r_t + \gamma R_{t+1}$。价值是回报的条件期望：$V^\pi(s) = \mathbb E_\pi[R_t \mid s_t = s]$，$Q^\pi(s, a) = \mathbb E_\pi[R_t \mid s_t = s, a_t = a]$。

      **期望方程。** 在 $s_t = s$、$a_t = a$ 下对 $R_t = r_t + \gamma R_{t+1}$ 取期望。马尔可夫性让 $R_{t+1}$ 只通过 $s_{t+1}$ 依赖过去，$s_{t+1} = s'$ 时它的期望就是 $V^\pi(s')$，其中 $s' \sim P(\cdot \mid s, a)$：

      $$
      Q^\pi(s, a) = r(s, a) + \gamma\, \mathbb E_{s'}\big[V^\pi(s')\big]
      $$

      再按 $a \sim \pi(\cdot \mid s)$ 平均，得到 $V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a)$。

      **最优方程。** 最优策略在每个状态选 $Q^*$ 最大的动作，平均换成取最大：$V^*(s) = \max_a Q^*(s, a)$，其中 $Q^*(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^*(s')$。期望方程对 $V^\pi$ 是线性的；最优方程里有 $\max$，不是线性的，要迭代（值迭代）或者交替评估和改进（策略迭代）。

      **矩阵形式。** 记 $r^\pi(s) = \sum_a \pi(a \mid s)\, r(s, a)$、$P^\pi(s, s') = \sum_a \pi(a \mid s)\, P(s' \mid s, a)$，期望方程就是 $V^\pi = r^\pi + \gamma P^\pi V^\pi$，所以 $V^\pi = (I - \gamma P^\pi)^{-1} r^\pi$。$P^\pi$ 每行加起来是 1，特征值 $\lambda$ 的模都不超过 1，$I - \gamma P^\pi$ 的特征值 $1 - \gamma\lambda$ 的模至少是 $1 - \gamma$；$\gamma < 1$ 时它可逆，解唯一。展开 $(I - \gamma P^\pi)^{-1} = \sum_{k \ge 0} \gamma^k (P^\pi)^k$，就是把第 $k$ 步的期望 reward 乘上 $\gamma^k$ 再加起来。

      **$\gamma = 1$ 的时候。** 回报要有定义，就得保证一定会结束：Sutton & Barto 第 2 版 §4.1 给的条件是 $\gamma < 1$ 或者从每个状态出发都一定会终止。LLM 的回答有长度上限，最多 $T$ 步就停，回报是有限项的和，可以取 $\gamma = 1$；这时从最后一步往回算一遍就解出 Bellman 方程（本页「图示」一节的第 ⑦ 步）。
  - id: mdp-vi-calc
    type: 计算
    q: 值迭代每轮的误差至少乘上 $\gamma$。本页「图示」一节的网格上 $\gamma = 0.9$、$\|V_0 - V^*\|_\infty \approx 0.928$，要保证 $\|V_k - V^*\|_\infty \le 10^{-3}$，按这个界最多要几轮？$\gamma = 0.99$ 呢？不知道 $V^*$ 的时候，看残差 $\|V_k - V_{k-1}\|_\infty$ 怎么判断可以停？
    a: |
      **按 $\gamma^k$ 的界。** 要 $0.928\,\gamma^k \le 10^{-3}$。两边取对数，$\ln\gamma < 0$，除过去不等号反向：

      $$
      k \ge \frac{\ln(10^{-3} / 0.928)}{\ln \gamma}
      $$

      - $\gamma = 0.9$：$\ln(10^{-3}/0.928) \approx -6.833$，$\ln 0.9 \approx -0.1054$，$k \ge 64.9$，取 65 轮。
      - $\gamma = 0.99$：$\ln 0.99 \approx -0.01005$，$k \ge 679.9$，取 680 轮。

      $-\ln\gamma \approx 1 - \gamma$，所以轮数大约和 $1/(1 - \gamma)$ 成正比，$\gamma$ 从 0.9 换成 0.99，轮数多了约 10 倍。

      **实际用不了这么多。** 这个界对哪个 MDP 都成立，偏保守。本页的网格上第 15 轮误差就不到 $10^{-3}$（用本页「手撕」一节的解法算的）；图里第 5 轮的误差是 0.461，界是 0.548。

      **看残差。** 不知道 $V^*$ 时只能看相邻两轮差多少。由三角不等式，$\|V_k - V^*\|_\infty \le \|V_k - V_{k+1}\|_\infty + \|V_{k+1} - V^*\|_\infty$；两项各用一次压缩，分别不超过 $\gamma \|V_{k-1} - V_k\|_\infty$ 和 $\gamma \|V_k - V^*\|_\infty$，移项得到：

      $$
      \|V_k - V^*\|_\infty \le \frac{\gamma}{1 - \gamma}\, \|V_k - V_{k-1}\|_\infty
      $$

      要误差不超过 $\varepsilon$，就等残差小于 $\varepsilon(1 - \gamma)/\gamma$ 再停：$\gamma = 0.9$、$\varepsilon = 10^{-3}$ 时是 $1.1 \times 10^{-4}$，网格上第 18 轮满足，那时真正的误差约 $6.9 \times 10^{-5}$。$\gamma$ 接近 1 时 $\gamma/(1 - \gamma)$ 很大，残差小不代表离 $V^*$ 近。
  - id: mdp-pi-vi
    type: 对比
    q: 对照本页「图示」一节，值迭代和策略迭代各怎样走到最优策略？每轮的代价、要几轮、中间得到的是什么？什么时候用哪个？
    a: |
      - **值迭代（图里第 ② 到 ⑤ 步）。** 每轮对所有状态做一次最优备份，$V_{k+1}(s) = \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V_k(s')]$，代价是 $O(|\mathcal S|^2 |\mathcal A|)$（转移稀疏时更少）。从 $V_0 = 0$ 出发，$V_k$ 正好是只走 $k$ 步的最优价值，一般不是哪个策略的价值。网格上要 24 轮残差才小于 $10^{-6}$。
      - **策略迭代。** 每轮先解 $(I - \gamma P^\pi) V = r^\pi$，得到当前策略的精确价值（代价 $O(|\mathcal S|^3)$，也可以迭代到收敛），再对它贪心。中间的每个 $V$ 都是一个真实策略的价值，按策略改进定理一轮比一轮不差。网格上从「全部往上」出发，第 1 次评估以后改了 10 格，第 2 次改了 5 格，第 3 次评估以后策略不再变，一共解 3 次线性方程（本页「手撕」一节的 `policy_iteration`）。
      - **为什么策略迭代轮数少。** 看图里第 ④ 步的读数，对 $V_5$ 贪心已经是最优策略，误差却还有 0.461。最优策略只要求 $Q$ 在每个状态里的大小顺序对，不要求值精确；值迭代花了很多轮把值磨准，策略早就不变了。策略迭代每轮直接跳到当前策略的精确价值，只要很少几次改进。
      - **怎么选。** 状态少、解得动线性方程时，策略迭代轮数少；状态多时一次精确评估太贵，值迭代或者每次只做几轮评估的修正策略迭代（modified policy iteration）更划算。两者都是广义策略迭代（Sutton & Barto 第 2 版 §4.6），评估和改进交替进行，只是每次评估做得多深不同，值迭代相当于每次只做一步评估。
      - **LLM 里。** 状态是所有可能的前缀，哪种都没法精确做。actor-critic 是近似的策略迭代，critic 近似地评估，actor 往优势大的方向改。PPO 的 value model 就是在做近似的评估，见「PPO 细节：clip、GAE 与 value model」那一页。
  - id: mdp-llm
    type: 概念
    q: LLM 生成回答怎样写成 MDP（状态、动作、转移、reward、$\gamma$）？和一般的 RL 环境比有什么特殊？把整条回答当成一个动作的 bandit 写法和 token 级的 MDP 有什么区别，策略梯度什么时候一样？
    a: |
      **五个部分。**

      - 状态 $s_t = (x, y_{<t})$ 是题目加上已经写出的 token。
      - 动作 $y_t$ 是下一个 token，动作空间就是词表，有十几万个。
      - 转移是确定的，把 $y_t$ 接在后面；写出结束符或者到了长度上限就终止。
      - reward 常见的是写完以后给一次，可以是 reward model 的分，也可以是答案对不对。
      - $\gamma = 1$，长度有上限；回报就是那一个 reward，加上每个 token 的 KL 惩罚时是它们的和。

      **特殊之处。** ReMax（2310.10505）列了三条：模拟很快（采样就是生成），转移确定，reward 在轨迹级。确定的转移让状态连成一棵树（本页「图示」一节的第 ⑥ 步），Bellman 方程从叶子往回倒推就解完；可树的规模是词表大小的长度次方，没法展开，只能采样。环境的「模型」完全已知，所以推理时可以直接在树上搜索，见「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页。ReMax 的摘要说 PPO 没有利用这三条性质；它直接按整条回答的 reward 算策略梯度，用贪心解码出的回答的 reward 当 baseline，不用 value model，摘要说训练 7B 模型时比 PPO 省约 46% 的 GPU 显存。

      **token 级和序列级。** 把整条回答 $y$ 当成一个动作，题目 $x$ 是上下文，就是上下文 bandit（contextual bandit）：没有状态转移，一轮就结束。2312.11456 就是这样把 RLHF 写成带 reverse KL 正则的上下文 bandit。两种写法的梯度由下面这个等式连起来：

      $$
      \nabla \log \pi(y \mid x) = \sum_t \nabla \log \pi(y_t \mid x, y_{<t})
      $$

      所以只有结果奖励 $R$、不减 baseline、没有概率比时，序列级的 $R\, \nabla \log \pi(y \mid x)$ 和 token 级每一步都乘同一个 $R$ 再加起来完全一样。差别来自四处：每个 token 的 KL 惩罚让中间也有 reward；依赖前缀的 baseline（value model 的 $V(s_t)$）让每个 token 的优势不同；PPO 的概率比和 clip 按 token 算；loss 怎么在 token 和回答之间平均，见「token 级与序列级 loss 聚合」那一页。GRPO、RLOO、ReMax 的优势按整条回答算，PPO 加 GAE 按 token 算。`RTO`（2404.18922 v4）反过来把 RLHF 写成 token 级 MDP，用 DPO 给出 token 级的 reward 再做 PPO，在 `Llama-3-8B` 上比 PPO 高 7.5 个点（AlpacaEval 2，长度控制的胜率）和 4.1 个点（Arena-Hard，风格控制的胜率）。

      **追问：LLM 的 MDP 还有哪些定义法？** 2026 年的综述 2606.21943（21 位作者，只看了摘要）按「怎么定义 MDP」组织 LLM 的 RL，reward、状态空间、动作空间、终止条件和折扣都有不同的取法。常见的例子有动作取一个 token、一步推理或者一整条回答，reward 只在最后给或者按步给（过程奖励，见「PRM vs ORM」那一页）。摘要还说 PPO 和 GRPO 只覆盖了 RL 能提供的一小部分。

      **追问：只有终止奖励时，Bellman 方程还能帮上什么？** 2026 年的 Bellman Policy Optimization（2609.15987，4 位作者，只看了摘要）从策略镜像下降（一类每步都限制新旧策略差多远的策略更新）出发，在只有终止奖励的自回归生成里用 Bellman 方程把它改写成轨迹级的目标，不用估计中间状态的价值；摘要说这个目标和原来的有同一个唯一最优解。实用的 loss 是近似出来的，摘要只说在数学推理的 benchmark 上做了实验，没给数字。
  - id: mdp-model-based
    type: 开放
    q: model-based 和 model-free 的 RL 区别在哪？Dyna 和 MuZero 各学了什么模型？LLM 里谁扮演「模型」，MCTS 算不算 model-based？
    a: |
      **区别。** model-free 直接从和环境交互的数据里学价值或策略，比如 TD、Q-learning 和策略梯度。model-based 先学到（或者本来就知道）转移和 reward 的模型，再用模型规划：动态规划、树搜索，或者用模型生成模拟的经验。好处是省真实的交互；代价是模型有误差，规划会钻模型的空子，误差在多步里累积。

      **Dyna（Sutton 1991）。** 把学习、规划和行动放进一个结构：每一条真实的转移既直接用来更新价值，也用来学模型；然后从模型里抽若干条模拟的转移，用同样的规则再更新价值（Sutton & Barto 第 2 版 §8.2 的 Dyna-Q）。

      **MuZero（1911.08265）。** 学的是隐空间里的模型，只预测 reward、策略和价值，不重建观测；论文说隐状态不需要包含重建原来观测所需的信息。选动作时在这个学出来的模型上做 MCTS，在 Atari、围棋、国际象棋和将棋上不知道规则也能规划。

      **LLM 里的「模型」。** 拼接 token 的转移是已知的、确定的，不用学；不知道的是 reward（答案对不对、人喜不喜欢），学的是 reward model、PRM 和 value。推理时用它们在 token 的树或者推理步骤的树上搜索，这是在已知的转移上规划，所以 MCTS 是 model-based 的规划，见「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页。训练用的 PPO、GRPO 是 model-free 的，只用采样出的回答和 reward，不在树上规划。

      **还开放的地方。** 多轮的 agent 任务里，工具、网页、用户这些环境不再已知，学一个世界模型来规划才成了真问题；树搜索的代价也要和多采几条回答比，见「Test-time compute scaling：顺序、并行与搜索」那一页。
  - id: mdp-code
    type: 手撕
    q: 用 NumPy 实现策略评估（解线性方程）、值迭代和策略迭代，再写 LLM 确定树上的倒推。怎么测它们写对了？
    a: |
      实现见本页「手撕」一节的 `mdp_bellman.py`，要点：

      - **策略评估**：按 $\pi$ 把转移和 reward 平均成 $P^\pi$、$r^\pi$，用 `np.linalg.solve` 解 $(I - \gamma P^\pi) V = r^\pi$，不求逆。
      - **值迭代**：每轮对 `q_values` 的结果取 `max(axis=1)`，右边整个用上一轮的 `V`（同步）；残差小于 `tol` 就停，同时记下每一轮的 $V_k$。
      - **贪心和策略迭代**：`argmax` 取 $Q$ 最大的动作（并列取编号小的）；评估、贪心，策略不再变就停。
      - **倒推**：叶子返回 reward，内部节点取子节点里最大的，同时把 token 拼成最优的回答。

      **测试要查的。** 值迭代和策略迭代得到同一个 $V^*$ 和同一个策略，策略迭代正好 3 轮；每一轮的误差不超过上一轮的 $\gamma$ 倍，也不超过 $\gamma^k$ 乘第 0 轮的误差；策略评估等于把 Bellman 期望方程迭代到收敛的结果；从均匀策略起每次贪心改进，没有哪个状态变差；树上倒推等于穷举所有回答取最大；图里的读数，以及 $V_1$、$V_2$ 的几个格子（in-place 的写法过不了）。
papers:
  - { title: "Dyna, an Integrated Architecture for Learning, Planning, and Reacting", url: "https://doi.org/10.1145/122344.122377", year: 1991 }
  - { title: "Reinforcement Learning: An Introduction (2nd edition)", url: "http://incompleteideas.net/book/the-book-2nd.html", year: 2018 }
  - { title: "Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model", arxiv: "1911.08265", year: 2019 }
  - { title: "ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models", arxiv: "2310.10505", year: 2023 }
  - { title: "Iterative Preference Learning from Human Feedback: Bridging Theory and Practice for RLHF under KL-Constraint", arxiv: "2312.11456", year: 2023 }
  - { title: "DPO Meets PPO: Reinforced Token Optimization for RLHF", arxiv: "2404.18922", year: 2024 }
  - { title: "Modularized Reinforcement Learning on LLMs: From MDP Creation to Exploration and Learning", arxiv: "2606.21943", year: 2026 }
  - { title: "Bellman Policy Optimization", arxiv: "2609.15987", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import MdpBellmanStepper from '@/components/viz/MdpBellmanStepper';

## 直觉

强化学习（RL）里，智能体每一步看到一个状态、选一个动作、拿到一个 reward，环境转到下一个状态。要最大化的是以后一长串 reward 的和，不是这一步的 reward：现在多走一步可能是为了以后拿到更大的。把问题写成 MDP（Markov Decision Process，马尔可夫决策过程）：状态、动作、转移概率、reward 和折扣 $\gamma$，而且下一个状态只依赖当前的状态和动作。

从一个状态出发能拿到的期望回报叫价值。价值有一个递推：这一步的 reward，加上 $\gamma$ 乘下一个状态的价值，这就是 Bellman 方程。转移和 reward 都已知时可以直接解（动态规划）；都不知道时只能从采样的经验里估计。

<mark>价值满足 Bellman 方程，这一步的 reward 加上折扣以后的下一个状态的价值；最优价值把对策略的平均换成取最大。值迭代反复套这个方程，误差每轮至少乘上 $\gamma$。LLM 写回答也是一个 MDP，转移是确定的，所以状态连成一棵树，reward 多在叶子上。</mark>

## 图示

<MdpBellmanStepper client:visible />

前 5 步是一个 4×4 的网格世界，走路会打滑：第 ① 步说明状态、动作、转移和 reward，第 ② 到 ④ 步是值迭代的 $V_1$、$V_2$、$V_5$，读数是 Bellman 残差、离 $V^*$ 的误差和 $\gamma^k$ 的界，第 ⑤ 步是 $V^*$ 和对它贪心的策略。第 ⑥、⑦ 步换成 LLM：词表只有 a、b，回答长 3 个 token，reward 是编的，从叶子往根倒推。图里的数都按公式精确算出，网格和树都是示意。电脑上把鼠标移到图里的格子、箭头或节点上（手机上点一下），「手撕」里对应的一行一起高亮。

## 推导

**MDP 和回报。** MDP 是 $(\mathcal S, \mathcal A, P, r, \gamma)$：在状态 $s$ 做动作 $a$，拿到期望 reward $r(s, a)$，以概率 $P(s' \mid s, a)$ 转到 $s'$。策略 $\pi(a \mid s)$ 是在每个状态选动作的分布。从第 $t$ 步起的回报和它的递推：

$$
R_t = \sum_{k \ge 0} \gamma^k r_{t+k} = r_t + \gamma R_{t+1}
$$

$V^\pi(s) = \mathbb E_\pi[R_t \mid s_t = s]$，$Q^\pi(s, a) = \mathbb E_\pi[R_t \mid s_t = s, a_t = a]$，优势 $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$ 是先做 $a$ 比按 $\pi$ 平均好多少。

**Bellman 方程。** 对回报的递推取条件期望，马尔可夫性让下一步只通过 $s_{t+1}$ 依赖过去：

$$
Q^\pi(s, a) = r(s, a) + \gamma\, \mathbb E_{s' \sim P(\cdot \mid s, a)}\big[V^\pi(s')\big]
$$

而 $V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a)$。最优价值把对 $\pi$ 的平均换成取最大：$V^*(s) = \max_a Q^*(s, a)$，$Q^*$ 的式子和上面一样，只是右边换成 $V^*$。记 $r^\pi(s) = \sum_a \pi(a \mid s)\, r(s, a)$、$P^\pi(s, s') = \sum_a \pi(a \mid s)\, P(s' \mid s, a)$，期望方程写成矩阵就是 $V^\pi = r^\pi + \gamma P^\pi V^\pi$，$\gamma < 1$ 时解出 $V^\pi = (I - \gamma P^\pi)^{-1} r^\pi$，这就是策略评估。

**值迭代为什么收敛。** 最优备份 $\mathcal T$ 把 $V$ 变成 $(\mathcal T V)(s) = \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V(s')]$。两个函数的最大值之差不超过它们差的最大值，$|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$；同一个 $(s, a)$ 下两边只差 $\gamma \sum_{s'} P(s' \mid s, a)\, (V(s') - U(s'))$，绝对值不超过 $\gamma \|V - U\|_\infty$。于是对任意的 $V$、$U$：

$$
\|\mathcal T V - \mathcal T U\|_\infty \le \gamma\, \|V - U\|_\infty
$$

$\mathcal T$ 是 $\gamma$-压缩，有唯一的不动点 $V^*$。值迭代 $V_{k+1} = \mathcal T V_k$ 每轮把离 $V^*$ 的距离至少乘上 $\gamma$：$\|V_k - V^*\|_\infty \le \gamma^k \|V_0 - V^*\|_\infty$。图里第 ② 到 ④ 步的读数就是这两边（0.789 ≤ 0.835、0.673 ≤ 0.752、0.461 ≤ 0.548）。Sutton & Barto 第 2 版 §4.4 只说值迭代在 $V^*$ 存在的条件下收敛，要无穷多轮才精确收敛，实际按残差停。

**策略迭代。** 对 $V^\pi$ 贪心得到 $\pi'(s) = \arg\max_a Q^\pi(s, a)$，于是每个状态 $Q^\pi(s, \pi'(s)) \ge V^\pi(s)$。策略改进定理（Sutton & Barto 第 2 版 §4.2）说，这时 $V^{\pi'}(s) \ge V^\pi(s)$ 对每个状态都成立，某个状态严格大于时那里也严格大于。确定的策略只有有限个，所以「评估、贪心」交替下去，有限轮内停在一个满足最优方程的策略上。

**LLM 的确定树。** 状态是 $(x, y_{<t})$，动作是 $y_t$，转移把 $y_t$ 接在后面，所以每个状态只有一个来路，状态连成一棵树。$\gamma = 1$、长度上限是 $T$、只有写完时有 reward 时，最优方程从叶子往回算一遍就解完：叶子的价值是它的 reward，内部节点 $V^*(x, y_{<t}) = \max_{y_t} V^*(x, y_{\le t})$。图里第 ⑦ 步就是这样从 8 个叶子倒推到根的。树有 $|\mathcal V|^T$ 个叶子（$\mathcal V$ 是词表），没法展开，所以实际是采样回答、估计梯度或价值，或者只在一小部分树上搜索。

<Callout type="warn">
从 $V_0 = 0$ 起，$V_k$ 是只走 $k$ 步的最优价值，一般不是哪个策略的价值；对 $V_k$ 贪心得到的策略可能早就是最优的了（图里对 $V_5$ 贪心就已经是）。另外，边算边把新值写回去的 in-place 值迭代也收敛，但中间的 $V_k$ 和同步的不一样，和图里的读数对不上。
</Callout>

## 手撕

NumPy：`policy_evaluation` 解 Bellman 期望方程这组线性方程，`value_iteration` 从 $V_0 = 0$ 起同步地做最优备份，`greedy` 对一个 $V$ 取 $Q$ 最大的动作，`policy_iteration` 交替评估和贪心，`backward_induction` 在 LLM 的确定树上倒推。网格（`gridworld`）和树（`token_tree`）都和本页的图一样。测试检查值迭代和策略迭代得到同一个 $V^*$、误差满足 $\gamma^k$ 的界、策略评估等于迭代到收敛、贪心改进不让任何状态变差、倒推等于穷举，以及图里的读数。

<AnnotatedCode src="rl-basics/mdp_bellman.py" region="main" />
```

`summary`、`keyPoints`、`stats` 是纯文本（D49），`stats` 第一条的数是本页的网格算出来的，标「示意」。题目里的图示引用写「本页「图示」一节」，别的页面写「「标题」那一页」；对比题以「对照本页「图示」一节，」开头。2026 年 6 月以后的 2606.21943 和 2609.15987 只出现在 `mdp-llm` 的两个「**追问…」段里（E11），而且都写了「只看了摘要」。`RTO` 只在反引号里。本页不写 `related`。

- [ ] **Step 9: 词表**

`src/data/glossary.ts`：

原文：

```ts
    { term: 'RL', full: 'Reinforcement Learning', zh: '强化学习', desc: '策略和环境交互、根据 reward 更新策略。LLM 里一个回答就是一条轨迹，每个 token 是一步动作。' },
```

改成：

```ts
    { term: 'RL', full: 'Reinforcement Learning', zh: '强化学习', desc: '策略和环境交互、根据 reward 更新策略。LLM 里一个回答就是一条轨迹，每个 token 是一步动作。', topic: 'mdp-bellman' },
```

`src/data/glossary.ts`，列表的最后：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'MDP',
      full: 'Markov Decision Process',
      zh: '马尔可夫决策过程',
      desc: '状态、动作、转移概率、reward 和折扣五部分，下一个状态只依赖当前的状态和动作。LLM 写回答时，状态是题目加上写出的前缀，动作是下一个 token，转移是确定的。',
      topic: 'mdp-bellman',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

- [ ] **Step 10: README**

`README.md`，联动 key 的清单：

原文：

```markdown
；mlp-backprop 的计算图节点
```

改成：

```markdown
；mdp-bellman 的 `vi`（第 ② 到 ⑤ 步格子里的 V 和 `value_iteration` 里备份的一行）、`res`（残差那一行读数和算残差的一行）、`greedy`（第 ⑤ 步的箭头、策略的读数、第 ④ 步对 V₅ 贪心那一行和 `greedy` 的 return）、`leaf`（树的叶子、第 ⑥ 步的读数和 `backward_induction` 里返回 reward 的一行）、`backup`（第 ⑦ 步的内部节点、根那一行读数和比较的一行）；mlp-backprop 的计算图节点
```

`README.md`，现有的解法：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`rl-basics/mdp_bellman.py`（策略评估解线性方程、同步的值迭代、贪心、策略迭代和确定树上的倒推，NumPy；测试检查 V₁、V₂ 是同步备份的结果、mdp-bellman 的图的读数、误差每轮至少乘上 γ、残差第一次小于 10⁻⁶ 是第 24 轮、值迭代和策略迭代给出同一个 V* 和策略、策略迭代解 3 次线性方程、对 V₅ 贪心已经是最优策略、策略评估是 Bellman 期望方程的不动点、策略改进处处不变差，以及倒推等于穷举）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 11: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/mdp-bellman.spec.ts`
Expected：`78 page(s) built`（本页和 `rl-basics/` 模块页）；`16 passed`。

- [ ] **Step 12: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  99 passed (99)`、`Tests  800 passed (800)`；pytest `566 passed`；`78 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`566 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1055 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 104、对比 63、计算 58、开放 66、手撕 52，共 343 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文" src/content/topics/rl-basics solutions/rl-basics`
Expected：没有输出。

Run: `grep -nwE "PG|IS|MC|ESS|OOD|EOS|NPG|PMD|CPI|GPI|DP|MLE|BC|POMDP|CG|MAB|PDL|DDQN|DQN|SARSA|UCB|UCB1|PI|VI|II|III|IV" src/content/topics/rl-basics/mdp-bellman.mdx solutions/rl-basics/mdp_bellman.py | grep -v "{ title:"`
Expected：没有输出（`PI` 在词表里是 Position Interpolation，策略迭代只写中文；`DQN`、`SARSA` Task 4 才登记，`UCB` Task 6 才登记）。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-basics/mdp-bellman.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`mdp-bellman.mdx [] [] True` 和 `[]`。`papers` 里的两条 `url`（Dyna 1991、Sutton & Barto 第 2 版 2018）按年份放在 arXiv 的条目前面，不参与 id 的排序检查。本页答案里 2026 年 6 月以后的 id 只有 `mdp-llm` 的两个追问里的 2606.21943 和 2609.15987（人工看一遍）。

- [ ] **Step 13: 量表格、公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s node .superpowers/sdd/tools/measure.mjs rl-basics/mdp-bellman/; done`
Expected：两种配色都是 `[1280 …] tables=[] displays=7 cut=0 minDisplaySlack=426 pageOverflow=0` 和 `[390 …] pageOverflow=0 scrollingDisplays=0`（本页没有表格）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs rl-basics/mdp-bellman/`
Expected：`[1280] … scrollingPre=[] scrollingAc=[]`；390 下 `scrollingAc=[{"i":0,"over":251}]`（手撕代码在自己的框里横向滚动，和别的页面一样）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 14: 人工看一遍**

1280 和 390、浅色和深色各看一遍：第 ① 步终点是成功色的底、陷阱是警示色的底，右边的转移说明 0.8、0.1、0.1 不压线；第 ② 步终点左边那格是 0.79、横条主色，其余格子 −0.04、横条是很短的警示色；第 ④ 步多一行「对 V₅ 贪心：和最优策略有 0 格不同」；第 ⑤ 步的 14 个箭头在数字上面、不压字；第 ⑥ 步内部节点是空框、根写「题目」；第 ⑦ 步 a、b、b 的路径和四个节点是主色。390 下读数会折行，图里的字最小 7.5px（和别的图一样，按 viewBox 缩放）。正文的 7 个公式在 390 下都不横向滚动。

- [ ] **Step 15: 提交**

```bash
git add solutions/rl-basics/mdp_bellman.py solutions/rl-basics/test_mdp_bellman.py src/content/topics/rl-basics/mdp-bellman.mdx tests/e2e/mdp-bellman.spec.ts src/data/glossary.ts README.md
git commit -m "feat: mdp-bellman topic, the first page of the rl-basics module, with the MDP and the return, the Bellman expectation and optimality equations in matrix form, policy evaluation as a linear solve, value iteration as a γ-contraction (24 sweeps to a residual under 1e−6 on the figure's grid, the greedy policy already optimal from V5), policy iteration (3 solves), generation as an MDP with deterministic transitions and outcome rewards and backward induction on the token tree, and where a model helps, and policy evaluation, value iteration, policy iteration and backward induction in NumPy, tests and E2E; register MDP; the RL glossary entry points here"
```

---

### Task 3: td-q-learning 的可交互图（`RandomWalkExplorer`）和带种子的随机数（`mulberry32`）

**推荐模型：** standard（`mulberry32` 要和 Task 4 的 Python 逐位相同；三种更新取随机数的顺序和种子照抄）

**Files:**
- Create: `src/lib/mulberry32.ts`、`src/lib/td-q-learning.ts`、`src/components/viz/RandomWalkExplorer.tsx`、`tests/unit/mulberry32.test.ts`、`tests/unit/td-q-learning.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `rwx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`（`label`、`params: ParamDef[]`、`children(values)`）、`Board`。
- Produces：
  - `src/lib/mulberry32.ts`：`mulberry32(seed): () => number`，返回 [0, 1) 里的数。Task 4 的 `solutions/rl-basics/mulberry32.py` 逐位相同，两边的测试锁种子 1 的前 5 个数和种子 2026 的前 3 个数；Task 5 的多臂老虎机也用它。
  - `src/lib/td-q-learning.ts`：`RW_STATES`（A 到 E）、`RW_TRUE`（1/6 到 5/6）、`RW_INIT`（0.5）、`RW_RUNS`（100）、`RW_EPISODES`（100）、`RW_ETAS`（`[0.01, 0.02, 0.03, 0.05, 0.1, 0.15]`）、`RW_METHODS`（`['mc', 'td', 'trace']`，类型 `RwMethod`）、`RW_METHOD_LABEL`（蒙特卡洛、TD(0)、TD(λ)）、`RW_REF`（`{ mc: 0.02, td: 0.1 }`）、`RW_INIT_PARAMS`（`{ method: 1, eta: 4, lam: 8, n: 100 }`，滑块的档位）；`rwEpisode(rng)`（状态序列，从 3 开始，最后是 0 或 6）、`rwMc(V, ep, eta)`、`rwTd0(V, ep, eta)`、`rwTdLambda(V, ep, eta, lam)`（V 是长 7 的数组，两头是终止状态的 0）、`rwRms(V)`、`rwRun(method, eta, lam)`（`{ curve, first }`：101 个 RMS 误差、第 1 次运行 101 组 V(A) 到 V(E)，按参数缓存）；几何 `RW`（`W` 320、`H` 196、`Y0` 150、`Y1` 24、左面板 `LX0` 34 到 `LX1` 130、右面板 `RX0` 182 到 `RX1` 310、`RMS_MAX` 0.25、`LEGEND_Y` 184）、`rwStateX`、`rwValueY`、`rwEpisodeX`、`rwRmsY`（截在 0.25）、`rwCurvePath(curve, n)`、`rwValuesPath(vs)`、`rwFmt`（三位小数）、`rwFmt2`（两位）。
  - `src/components/viz/RandomWalkExplorer.tsx`：默认导出 `RandomWalkExplorer()`（页面里 `client:visible`），具名导出 `RandomWalkPlot({ method, eta, lam, n })`、`rwSetting(method, eta, lam)`。`div.rwx[data-method]`；左边 `path.rwx__true`（真值的虚线）、`g.rwx__est[data-hl=做法]`（`path.rwx__line` 和 5 个 `circle.rwx__dot[data-s]`）；右边 `g.rwx__ref.rwx__ref--mc[data-hl="mc"]`、`g.rwx__ref.rwx__ref--td[data-hl="td"]`、`g.rwx__sel[data-hl=做法]`（各有 `path.rwx__hit` 和 `path.rwx__curve`，当前设置另有一个点）、`line.rwx__now`；`g.rwx__legend`；读数 `div.rwx__read`：`p.rwx__row[data-hl=做法]`（`b[data-v="rms"]`）、`p.rwx__row[data-hl="mc"]`（`mc`）、`p.rwx__row[data-hl="td"]`（`td`）、最后一行 `b[data-v="est"]`。四个滑块：`做法`、`步长 η`、`λ（只对 TD(λ)）`、`回合`。
  - 联动 key：`mc`、`td`、`trace`。Task 4 的 `td_q_learning.py` 用同样的三个 key（蒙特卡洛累加更新量的一行、TD(0) 更新的一行、资格迹加 1 的一行）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/mulberry32.test.ts`：

```ts
import { describe, expect, it } from 'vitest';
import { mulberry32 } from '../../src/lib/mulberry32';

const take = (seed: number, n: number) => {
  const rng = mulberry32(seed);
  return Array.from({ length: n }, rng);
};

describe('mulberry32', () => {
  it('gives the same first numbers as solutions/rl-basics/mulberry32.py for seeds 1 and 2026', () => {
    expect(take(1, 5)).toEqual([0.6270739405881613, 0.002735721180215478, 0.5274470399599522, 0.9810509674716741, 0.9683778982143849]);
    expect(take(2026, 3)).toEqual([0.45540769933722913, 0.30849614599719644, 0.6611574492417276]);
  });
  it('the same seed repeats, another seed does not, and every number is in [0, 1)', () => {
    expect(take(7, 20)).toEqual(take(7, 20));
    expect(take(8, 20)).not.toEqual(take(7, 20));
    const xs = take(3, 10000);
    expect(Math.min(...xs)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...xs)).toBeLessThan(1);
    const mean = xs.reduce((s, x) => s + x, 0) / xs.length;
    expect(mean).toBeGreaterThan(0.49);
    expect(mean).toBeLessThan(0.51);
  });
});
```

新建 `tests/unit/td-q-learning.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { RandomWalkPlot, rwSetting } from '../../src/components/viz/RandomWalkExplorer';
import { mulberry32 } from '../../src/lib/mulberry32';
import { RW, RW_ETAS, RW_INIT_PARAMS, RW_TRUE, rwCurvePath, rwEpisode, rwEpisodeX, rwFmt, rwFmt2, rwMc, rwRms, rwRmsY, rwRun, rwTd0, rwTdLambda, rwValueY } from '../../src/lib/td-q-learning';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const V0 = [0, 0.5, 0.5, 0.5, 0.5, 0.5, 0];
/** 种子 1 的第一个回合：0.627 往右、0.003 往左、0.527 往右、0.981、0.968 往右 */
const EP = [3, 4, 3, 4, 5, 6];

describe('the random walk', () => {
  it('an episode starts at C, moves one state at a time and ends at either end', () => {
    expect(rwEpisode(mulberry32(1))).toEqual(EP);
    const rng = mulberry32(2026);
    for (let i = 0; i < 200; i++) {
      const ep = rwEpisode(rng);
      expect(ep[0]).toBe(3);
      expect([0, 6]).toContain(ep[ep.length - 1]);
      for (let j = 1; j < ep.length; j++) expect(Math.abs(ep[j] - ep[j - 1])).toBe(1);
      expect(ep.slice(0, -1).every((s) => s > 0 && s < 6)).toBe(true);
    }
  });

  it('constant-step Monte Carlo moves every visit towards the return, using V from the start of the episode', () => {
    // G = 1：C 和 D 各访问两次、E 一次，每次都按 0.5 的误差挪 η = 0.1
    expect(rwMc(V0, EP, 0.1).map((v) => +v.toFixed(10))).toEqual([0, 0.5, 0.5, 0.6, 0.6, 0.55, 0]);
    expect(rwMc(V0, [3, 2, 1, 0], 0.1).map((v) => +v.toFixed(10))).toEqual([0, 0.45, 0.45, 0.45, 0.5, 0.5, 0]);
  });

  it('TD(0) moves each step towards r + V(next), and the terminal states stay 0', () => {
    // 前四步的 TD 误差都是 0；最后一步 1 + 0 − 0.5
    expect(rwTd0(V0, EP, 0.1).map((v) => +v.toFixed(10))).toEqual([0, 0.5, 0.5, 0.5, 0.5, 0.55, 0]);
    expect(rwTd0(V0, [3, 2, 1, 0], 0.1).map((v) => +v.toFixed(10))).toEqual([0, 0.45, 0.5, 0.5, 0.5, 0.5, 0]);
  });

  it('TD(λ) with accumulating traces: decay by λ, then add 1 for the current state', () => {
    // 最后一步的迹：C 1.0496、D 1.312、E 1，TD 误差 0.5
    const W = rwTdLambda(V0, EP, 0.1, 0.8);
    expect(W[3]).toBeCloseTo(0.55248, 12);
    expect(W[4]).toBeCloseTo(0.5656, 12);
    expect(W[5]).toBeCloseTo(0.55, 12);
    expect(W[0]).toBe(0);
    expect(W[6]).toBe(0);
  });

  it('TD(λ) at λ = 0 is TD(0) exactly, on every run', () => {
    for (const eta of RW_ETAS) expect(rwRun('trace', eta, 0).curve).toEqual(rwRun('td', eta).curve);
  });

  it('the RMS error starts at √(1/18) and the curves of the figure end where the readouts say', () => {
    expect(rwRms(V0)).toBeCloseTo(Math.sqrt(1 / 18), 12);
    expect(rwFmt(rwRun('td', 0.1).curve[0])).toBe('0.236');
    expect(rwFmt(rwRun('td', 0.1).curve[100])).toBe('0.054');
    expect(rwFmt(rwRun('mc', 0.02).curve[100])).toBe('0.081');
    expect(rwFmt(rwRun('trace', 0.1, 0.8).curve[100])).toBe('0.094');
    expect(rwFmt(rwRun('td', 0.1).curve[10])).toBe('0.128');
    expect(rwFmt(rwRun('mc', 0.02).curve[10])).toBe('0.196');
    expect(rwFmt(rwRun('mc', 0.1).curve[100])).toBe('0.197');
    expect(rwFmt(rwRun('trace', 0.1, 1).curve[100])).toBe('0.180');
  });

  it('the first run after 1, 10 and 100 episodes of TD(0) with η = 0.1', () => {
    const first = rwRun('td', 0.1).first;
    expect(first).toHaveLength(101);
    expect(first[0]).toEqual([0.5, 0.5, 0.5, 0.5, 0.5]);
    expect(first[1].map(rwFmt)).toEqual(['0.500', '0.500', '0.500', '0.500', '0.550']);
    expect(first[10].map(rwFmt)).toEqual(['0.315', '0.461', '0.495', '0.547', '0.684']);
    expect(first[100].map(rwFmt2)).toEqual(['0.19', '0.39', '0.54', '0.68', '0.85']);
  });

  it('a smaller step size is slower but less noisy for Monte Carlo; TD(0) beats Monte Carlo at their best step sizes', () => {
    const at = (m: 'mc' | 'td', eta: number, k: number) => rwRun(m, eta).curve[k];
    expect(at('mc', 0.02, 100)).toBeLessThan(at('mc', 0.05, 100));
    expect(at('mc', 0.02, 10)).toBeGreaterThan(at('mc', 0.05, 10));
    const bestMc = Math.min(...RW_ETAS.map((e) => at('mc', e, 100)));
    const bestTd = Math.min(...RW_ETAS.map((e) => at('td', e, 100)));
    expect(bestTd).toBeLessThan(bestMc);
  });
});

describe('RandomWalkPlot', () => {
  const init = { method: 'td' as const, eta: RW_ETAS[RW_INIT_PARAMS.eta], lam: RW_INIT_PARAMS.lam / 10, n: RW_INIT_PARAMS.n };

  it('the initial setting: TD(0) with η = 0.1 after 100 episodes, the two reference curves and the first run', () => {
    const html = renderToStaticMarkup(<RandomWalkPlot {...init} />);
    expect(html).toContain('data-method="td"');
    expect(html).toContain('<b data-v="rms">0.054</b>');
    expect(html).toContain('<b data-v="mc">0.081</b>');
    expect(html).toContain('<b data-v="td">0.054</b>');
    expect(html).toContain('<b data-v="est">0.19 0.39 0.54 0.68 0.85</b>（真值 0.17 0.33 0.50 0.67 0.83）');
    expect(html).toContain('当前（TD(0)，η = 0.1）第 100 回合后的 RMS 误差：');
    expect(count(html, /class="rwx__curve"/g)).toBe(3);
    expect(count(html, /class="rwx__dot"/g)).toBe(6);
    expect(html).toContain(`d="${rwCurvePath(rwRun('mc', 0.02).curve)}"`);
    expect(html).not.toContain('<!-- -->');
  });

  it('the linked keys follow the method: the current curve, the estimates and the first row', () => {
    for (const method of ['mc', 'td', 'trace'] as const) {
      const html = renderToStaticMarkup(<RandomWalkPlot {...init} method={method} />);
      expect(count(html, new RegExp(`data-hl="${method}"`, 'g')), method).toBe(method === 'trace' ? 3 : 5);
      expect(count(html, /data-hl="(mc|td|trace)"/g), method).toBe(7);
    }
  });

  it('TD(λ) shows λ in the setting; the readouts follow n', () => {
    expect(rwSetting('trace', 0.1, 0.8)).toBe('TD(λ)，η = 0.1，λ = 0.8');
    expect(rwSetting('mc', 0.02, 0.8)).toBe('蒙特卡洛，η = 0.02');
    const html = renderToStaticMarkup(<RandomWalkPlot method="trace" eta={0.1} lam={0.8} n={10} />);
    expect(html).toContain('当前（TD(λ)，η = 0.1，λ = 0.8）第 10 回合后的 RMS 误差：');
    expect(html).toContain(`<b data-v="rms">${rwFmt(rwRun('trace', 0.1, 0.8).curve[10])}</b>`);
    expect(html).toContain('<b data-v="mc">0.196</b>');
    expect(html).toContain('<b data-v="td">0.128</b>');
    expect(html).toContain(`x1="${rwEpisodeX(10)}"`);
  });

  it('the axes fit the board, the curves are clamped at 0.25 and the values at 0 and 1', () => {
    expect(rwEpisodeX(0)).toBe(RW.RX0);
    expect(rwEpisodeX(100)).toBe(RW.RX1);
    expect(rwRmsY(0.3)).toBe(RW.Y1);
    expect(rwRmsY(0)).toBe(RW.Y0);
    expect(rwValueY(1.2)).toBe(RW.Y1);
    expect(rwValueY(-0.1)).toBe(RW.Y0);
    expect(RW.RX1).toBeLessThanOrEqual(RW.W - 6);
    expect(RW.LEGEND_Y + 6).toBeLessThanOrEqual(RW.H);
    expect(RW_TRUE.map(rwFmt2)).toEqual(['0.17', '0.33', '0.50', '0.67', '0.83']);
  });
});
```

种子 1 的前 5 个数是计划作者用两份实现分别算的，逐位相同。第一个回合 3、4、3、4、5、6 上的三种更新能手算：蒙特卡洛的回报是 1，C 和 D 各访问两次，每次按 0.5 的误差挪 0.1，所以都到 0.6；TD(0) 只有最后一步的 TD 误差不是 0；TD(λ) 最后一步时 C、D、E 的迹是 1.0496、1.312、1。曲线的读数（0.054、0.081、0.094 等）是计划作者按这套规则算的（Design decision 5），Task 4 的 pytest 锁同样的数。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/mulberry32.test.ts tests/unit/td-q-learning.test.tsx`
Expected：`Test Files  2 failed (2)`，`Error: Cannot find module '../../src/lib/mulberry32'`（或 `../../src/components/viz/RandomWalkExplorer`）。

- [ ] **Step 3: 随机数**

新建 `src/lib/mulberry32.ts`：

```ts
/**
 * 带种子的伪随机数：mulberry32（32 位状态，每次加一个奇数常数再混合）。rl-basics 的图（随机游走、多臂老虎机）用它，
 * 同一个种子给出同一串数，读数才能写死在测试里。solutions/rl-basics/mulberry32.py 是逐位相同的 Python 版本，两边的测试锁同样的前几个数。
 */
export function mulberry32(seed: number): () => number {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
```

- [ ] **Step 4: 随机游走、三种更新和几何**

新建 `src/lib/td-q-learning.ts`：

```ts
/**
 * td-q-learning「图示」：Sutton & Barto 第 2 版例 6.2 的随机游走。状态 1 到 5 是 A 到 E，0 和 6 是两头的终止状态；
 * 从 C（3）出发，每步各以 1/2 的概率往左或往右，从 E 往右出去 reward 1，其余 0，γ = 1，真值是 1/6 到 5/6。估计都从 0.5 开始。
 * 三种做法：常数步长的蒙特卡洛（每次访问都更新，回合结束后用这一回合开始时的 V 一起更新）、TD(0)（每步更新）、
 * TD(λ)（每步更新，累积的资格迹：先乘 λ 再给当前状态加 1）。
 * 第 r 次运行（r 从 0 数）用种子 r + 1，每次运行 100 个回合；曲线是 100 次运行的平均。
 * 和 solutions/rl-basics/td_q_learning.py 里随机游走的部分一一对应。
 */
import { mulberry32 } from './mulberry32';

export const RW_STATES = ['A', 'B', 'C', 'D', 'E'] as const;
/** 真值 V(A) 到 V(E) */
export const RW_TRUE = [1, 2, 3, 4, 5].map((i) => i / 6);
export const RW_INIT = 0.5;
export const RW_RUNS = 100;
export const RW_EPISODES = 100;
/** 滑块上的步长 η */
export const RW_ETAS = [0.01, 0.02, 0.03, 0.05, 0.1, 0.15] as const;
export const RW_METHODS = ['mc', 'td', 'trace'] as const;
export type RwMethod = (typeof RW_METHODS)[number];
export const RW_METHOD_LABEL: Record<RwMethod, string> = { mc: '蒙特卡洛', td: 'TD(0)', trace: 'TD(λ)' };
/** 两条参照曲线：各自在例 6.2 的步长里误差最小的一档附近 */
export const RW_REF = { mc: 0.02, td: 0.1 } as const;
export const RW_INIT_PARAMS = { method: 1, eta: 4, lam: 8, n: 100 } as const;

/** 一个回合经过的状态，从 3 开始，最后一个是终止状态（0 或 6） */
export function rwEpisode(rng: () => number): number[] {
  const states = [3];
  let s = 3;
  while (s > 0 && s < 6) {
    s += rng() < 0.5 ? -1 : 1;
    states.push(s);
  }
  return states;
}

/** 走进 t 的 reward */
const reward = (t: number) => (t === 6 ? 1 : 0);

/** 常数步长的蒙特卡洛：回合的回报 G（γ = 1，就是最后有没有从右边出去），每次访问都朝 G 挪 η；更新量用回合开始时的 V 算 */
export function rwMc(V: number[], ep: number[], eta: number): number[] {
  const G = reward(ep[ep.length - 1]);
  const d = V.map(() => 0);
  for (const s of ep.slice(0, -1)) d[s] += eta * (G - V[s]);
  return V.map((v, i) => v + d[i]);
}

/** TD(0)：每走一步，V(s) 朝 r + V(s′) 挪 η */
export function rwTd0(V: number[], ep: number[], eta: number): number[] {
  const W = [...V];
  for (let i = 0; i + 1 < ep.length; i++) {
    const s = ep[i];
    const t = ep[i + 1];
    W[s] += eta * (reward(t) + W[t] - W[s]);
  }
  return W;
}

/** TD(λ)，累积的资格迹：每步先把迹乘 λ（γ = 1），当前状态加 1，再按 η δ e 更新所有状态 */
export function rwTdLambda(V: number[], ep: number[], eta: number, lam: number): number[] {
  const W = [...V];
  const e = V.map(() => 0);
  for (let i = 0; i + 1 < ep.length; i++) {
    const s = ep[i];
    const t = ep[i + 1];
    const delta = reward(t) + W[t] - W[s];
    for (let j = 0; j < e.length; j++) e[j] *= lam;
    e[s] += 1;
    for (let j = 0; j < W.length; j++) W[j] += eta * delta * e[j];
  }
  return W;
}

/** 5 个状态上的均方根误差 */
export function rwRms(V: number[]): number {
  let sq = 0;
  for (let i = 0; i < 5; i++) sq += (V[i + 1] - RW_TRUE[i]) ** 2;
  return Math.sqrt(sq / 5);
}

export interface RwRun {
  /** 第 0 到 100 回合后的 RMS 误差，100 次运行的平均 */
  curve: number[];
  /** 第 1 次运行（种子 1）第 0 到 100 回合后的 V(A) 到 V(E) */
  first: number[][];
}

const cache = new Map<string, RwRun>();

/** 一种做法、一个步长（TD(λ) 再加 λ）下的 100 次运行 */
export function rwRun(method: RwMethod, eta: number, lam = 0): RwRun {
  const key = `${method} ${eta} ${method === 'trace' ? lam : ''}`;
  const hit = cache.get(key);
  if (hit) return hit;
  const curve = new Array<number>(RW_EPISODES + 1).fill(0);
  const first: number[][] = [];
  for (let r = 0; r < RW_RUNS; r++) {
    const rng = mulberry32(r + 1);
    let V = [0, ...RW_TRUE.map(() => RW_INIT), 0];
    curve[0] += rwRms(V);
    if (r === 0) first.push(V.slice(1, 6));
    for (let k = 1; k <= RW_EPISODES; k++) {
      const ep = rwEpisode(rng);
      V = method === 'mc' ? rwMc(V, ep, eta) : method === 'td' ? rwTd0(V, ep, eta) : rwTdLambda(V, ep, eta, lam);
      curve[k] += rwRms(V);
      if (r === 0) first.push(V.slice(1, 6));
    }
  }
  const out = { curve: curve.map((c) => c / RW_RUNS), first };
  cache.set(key, out);
  return out;
}

/** 几何（viewBox 320 × 196）：左边是第 1 次运行的估计，右边是 RMS 误差的曲线，最下面一行是图例 */
export const RW = {
  W: 320,
  H: 196,
  /** 两个面板共用的纵轴：底 Y0、顶 Y1 */
  Y0: 150,
  Y1: 24,
  /** 左面板：5 个状态的横坐标从 LX0 到 LX1，纵轴 0 到 1 */
  LX0: 34,
  LX1: 130,
  /** 右面板：回合 0 到 100 从 RX0 到 RX1，纵轴 0 到 RMS_MAX */
  RX0: 182,
  RX1: 310,
  RMS_MAX: 0.25,
  LEGEND_Y: 184,
} as const;

export const rwStateX = (i: number): number => RW.LX0 + ((RW.LX1 - RW.LX0) * i) / 4;
export const rwValueY = (v: number): number => RW.Y0 - (RW.Y0 - RW.Y1) * Math.min(1, Math.max(0, v));
export const rwEpisodeX = (k: number): number => RW.RX0 + ((RW.RX1 - RW.RX0) * k) / RW_EPISODES;
export const rwRmsY = (e: number): number => RW.Y0 - ((RW.Y0 - RW.Y1) * Math.min(RW.RMS_MAX, e)) / RW.RMS_MAX;

const r2 = (x: number) => Math.round(x * 100) / 100;

/** 曲线的 path：第 0 到 n 回合（n 默认 100） */
export function rwCurvePath(curve: number[], n = RW_EPISODES): string {
  return curve
    .slice(0, n + 1)
    .map((e, k) => `${k === 0 ? 'M' : 'L'}${r2(rwEpisodeX(k))} ${r2(rwRmsY(e))}`)
    .join(' ');
}

/** 5 个点连起来的 path（左面板） */
export function rwValuesPath(vs: number[]): string {
  return vs.map((v, i) => `${i === 0 ? 'M' : 'L'}${r2(rwStateX(i))} ${r2(rwValueY(v))}`).join(' ');
}

export const rwFmt = (x: number): string => x.toFixed(3);
export const rwFmt2 = (x: number): string => x.toFixed(2);
```

- [ ] **Step 5: 组件**

新建 `src/components/viz/RandomWalkExplorer.tsx`：

```tsx
import {
  RW,
  RW_EPISODES,
  RW_ETAS,
  RW_INIT_PARAMS,
  RW_METHOD_LABEL,
  RW_METHODS,
  RW_REF,
  RW_STATES,
  RW_TRUE,
  rwCurvePath,
  rwEpisodeX,
  rwFmt,
  rwFmt2,
  rwRmsY,
  rwRun,
  rwStateX,
  rwValueY,
  rwValuesPath,
  type RwMethod,
} from '../../lib/td-q-learning';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const V_TICKS = [0, 0.5, 1];
const RMS_TICKS = [0, 0.1, 0.2];
const N_TICKS = [0, 50, 100];

interface Props {
  method: RwMethod;
  eta: number;
  lam: number;
  n: number;
}

/** 当前设置的名字：TD(λ) 带上 λ */
export function rwSetting(method: RwMethod, eta: number, lam: number): string {
  return method === 'trace' ? `${RW_METHOD_LABEL[method]}，η = ${eta}，λ = ${lam}` : `${RW_METHOD_LABEL[method]}，η = ${eta}`;
}

/**
 * 左边是第 1 次运行在第 n 回合后的 V(A) 到 V(E)（主色的点），虚线是真值；右边是 RMS 误差随回合的曲线（100 次运行的平均），
 * 主色是当前设置，灰色的虚线和实线是两条参照：蒙特卡洛（η = 0.02）和 TD(0)（η = 0.1）。竖线标出第 n 回合。
 * 联动 key 按做法：mc（蒙特卡洛的曲线和读数 ↔ td_q_learning.py 里蒙特卡洛更新的一行）、td（TD(0) 的 ↔ TD(0) 更新的一行）、
 * trace（TD(λ) 的 ↔ 资格迹更新的一行）。当前设置的曲线和读数那一行跟着做法换 key。
 */
export function RandomWalkPlot({ method, eta, lam, n }: Props) {
  const run = rwRun(method, eta, lam);
  const mc = rwRun('mc', RW_REF.mc);
  const td = rwRun('td', RW_REF.td);
  const est = run.first[n];
  const x = rwEpisodeX(n);
  return (
    <div className="rwx" data-method={method}>
      <Board width={RW.W} height={RW.H} label={`随机游走，${rwSetting(method, eta, lam)}：第 ${n} 回合后 RMS 误差 ${rwFmt(run.curve[n])}（100 次运行的平均）`}>
        <text className="rwx__title" x={RW.LX0 - 24} y={12}>
          第 1 次运行的估计
        </text>
        <text className="rwx__title" x={RW.RX0 - 22} y={12}>
          RMS 误差（100 次运行的平均）
        </text>
        {V_TICKS.map((t) => (
          <g key={`v${t}`}>
            <line className="rwx__grid" x1={RW.LX0 - 6} y1={rwValueY(t)} x2={RW.LX1 + 6} y2={rwValueY(t)} />
            <text className="rwx__tick" x={RW.LX0 - 9} y={rwValueY(t) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        {RW_STATES.map((s, i) => (
          <text key={s} className="rwx__tick" x={rwStateX(i)} y={RW.Y0 + 12} textAnchor="middle">
            {s}
          </text>
        ))}
        <path className="rwx__true" d={rwValuesPath(RW_TRUE)} />
        <g className="rwx__est" data-hl={method}>
          <path className="rwx__line" d={rwValuesPath(est)} />
          {est.map((v, i) => (
            <circle key={i} className="rwx__dot" data-s={RW_STATES[i]} cx={rwStateX(i)} cy={rwValueY(v)} r={3} />
          ))}
        </g>
        {RMS_TICKS.map((t) => (
          <g key={`e${t}`}>
            <line className="rwx__grid" x1={RW.RX0} y1={rwRmsY(t)} x2={RW.RX1} y2={rwRmsY(t)} />
            <text className="rwx__tick" x={RW.RX0 - 4} y={rwRmsY(t) + 3} textAnchor="end">
              {t.toFixed(1)}
            </text>
          </g>
        ))}
        {N_TICKS.map((t) => (
          <text key={`n${t}`} className="rwx__tick" x={rwEpisodeX(t)} y={RW.Y0 + 12} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="rwx__tick" x={RW.RX1} y={RW.Y0 + 23} textAnchor="end">
          回合
        </text>
        <line className="rwx__axis" x1={RW.RX0} y1={RW.Y0} x2={RW.RX1} y2={RW.Y0} />
        <line className="rwx__now" x1={x} y1={RW.Y0} x2={x} y2={RW.Y1} />
        <g className="rwx__ref rwx__ref--mc" data-hl="mc">
          <path className="rwx__hit" d={rwCurvePath(mc.curve)} />
          <path className="rwx__curve" d={rwCurvePath(mc.curve)} />
        </g>
        <g className="rwx__ref rwx__ref--td" data-hl="td">
          <path className="rwx__hit" d={rwCurvePath(td.curve)} />
          <path className="rwx__curve" d={rwCurvePath(td.curve)} />
        </g>
        <g className="rwx__sel" data-hl={method}>
          <path className="rwx__hit" d={rwCurvePath(run.curve)} />
          <path className="rwx__curve" d={rwCurvePath(run.curve)} />
          <circle className="rwx__dot" cx={x} cy={rwRmsY(run.curve[n])} r={3} />
        </g>
        <g className="rwx__legend">
          <line className="rwx__key rwx__key--sel" x1={RW.LX0 - 24} y1={RW.LEGEND_Y} x2={RW.LX0 - 10} y2={RW.LEGEND_Y} />
          <text x={RW.LX0 - 6} y={RW.LEGEND_Y + 3}>
            当前设置
          </text>
          <line className="rwx__key rwx__key--mc" x1={RW.LX0 + 38} y1={RW.LEGEND_Y} x2={RW.LX0 + 52} y2={RW.LEGEND_Y} />
          <text x={RW.LX0 + 56} y={RW.LEGEND_Y + 3}>
            蒙特卡洛，η = 0.02
          </text>
          <line className="rwx__key rwx__key--td" x1={RW.LX0 + 152} y1={RW.LEGEND_Y} x2={RW.LX0 + 166} y2={RW.LEGEND_Y} />
          <text x={RW.LX0 + 170} y={RW.LEGEND_Y + 3}>
            TD(0)，η = 0.1
          </text>
        </g>
      </Board>
      <div className="rwx__read mono">
        <p className="rwx__row" data-hl={method}>
          {`当前（${rwSetting(method, eta, lam)}）第 ${n} 回合后的 RMS 误差：`}
          <b data-v="rms">{rwFmt(run.curve[n])}</b>
        </p>
        <p className="rwx__row" data-hl="mc">
          {'蒙特卡洛参照（η = 0.02）：'}
          <b data-v="mc">{rwFmt(mc.curve[n])}</b>
        </p>
        <p className="rwx__row" data-hl="td">
          {'TD(0) 参照（η = 0.1）：'}
          <b data-v="td">{rwFmt(td.curve[n])}</b>
        </p>
        <p>
          {'第 1 次运行的 V(A) 到 V(E)：'}
          <b data-v="est">{est.map(rwFmt2).join(' ')}</b>
          {'（真值 '}
          {RW_TRUE.map(rwFmt2).join(' ')}
          {'）'}
        </p>
      </div>
    </div>
  );
}

/** 切换做法、拖动步长 η、λ 和回合数，看随机游走上蒙特卡洛、TD(0)、TD(λ) 的误差曲线（td-q-learning 页「图示」） */
export default function RandomWalkExplorer() {
  return (
    <Explorable
      label="随机游走上的蒙特卡洛和 TD：切换做法，拖动步长 η、λ（只对 TD(λ) 起作用）和回合数，看 100 次运行平均的 RMS 误差和第 1 次运行的估计"
      params={[
        { key: 'method', label: '做法', min: 0, max: RW_METHODS.length - 1, initial: RW_INIT_PARAMS.method, format: (v) => RW_METHOD_LABEL[RW_METHODS[v]] },
        { key: 'eta', label: '步长 η', min: 0, max: RW_ETAS.length - 1, initial: RW_INIT_PARAMS.eta, format: (v) => String(RW_ETAS[v]) },
        { key: 'lam', label: 'λ（只对 TD(λ)）', min: 0, max: 10, initial: RW_INIT_PARAMS.lam, format: (v) => (v / 10).toFixed(1) },
        { key: 'n', label: '回合', min: 0, max: RW_EPISODES, initial: RW_INIT_PARAMS.n },
      ]}
    >
      {({ method, eta, lam, n }) => (
        <>
          <RandomWalkPlot method={RW_METHODS[method]} eta={RW_ETAS[eta]} lam={lam / 10} n={n} />
          <p className="rwx__note">
            5 个状态 A 到 E 排成一行，从 C 出发，每步各以 1/2 的概率往左或往右；从 E 往右出去 reward 1，从 A 往左出去 0，γ = 1，真值是 1/6 到 5/6（Sutton & Barto 第 2 版例 6.2）。估计都从 0.5 开始。蒙特卡洛用常数步长、每次访问都更新，回合结束后一起更新；TD(0) 和 TD(λ)（累积的资格迹）每走一步就更新。右边的曲线是固定种子、100 次运行的平均（第 r 次运行用种子 r），每次运行 100 个回合，超过 0.25 的部分画在顶上；左边是第 1 次运行。读数按这套规则精确算出。示意。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

- [ ] **Step 6: 跑测试，确认通过**

Run: `npx vitest run tests/unit/mulberry32.test.ts tests/unit/td-q-learning.test.tsx`
Expected：`Tests  14 passed (14)`。

- [ ] **Step 7: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- RandomWalkExplorer（td-q-learning 的「图示」：随机游走上的蒙特卡洛、TD(0)、TD(λ)，估计和 RMS 误差的曲线） ---------- */
.rwx .viz-svg { max-width: 560px; margin-inline: auto; }
.rwx__grid { stroke: var(--border); stroke-width: 1; }
.rwx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .rwx__tick { font-size: 8px; fill: var(--text-2); }
.viz-svg .rwx__title { font-size: 8.5px; fill: var(--text); }
.rwx__now { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 1 3; }
/* 左边：真值是虚线，第 1 次运行的估计是主色的点和线 */
.rwx__true { fill: none; stroke: var(--text-2); stroke-width: 1.2; stroke-dasharray: 4 3; }
.rwx__line { fill: none; stroke: var(--accent); stroke-width: 1.2; }
.rwx__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1.2; }
/* 右边：当前设置是主色，两条参照是灰色的虚线（蒙特卡洛）和实线（TD(0)） */
.rwx__curve { fill: none; stroke-width: 2; }
.rwx__sel .rwx__curve { stroke: var(--accent); }
.rwx__ref .rwx__curve { stroke: var(--text-2); stroke-width: 1.2; }
.rwx__ref--mc .rwx__curve { stroke-dasharray: 5 3; }
.viz-svg .rwx__hit, .viz-svg [data-hl-on] .rwx__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.viz-svg .rwx__legend text { font-size: 8.5px; fill: var(--text-2); }
.rwx__key { stroke-width: 2; }
.rwx__key--sel { stroke: var(--accent); }
.rwx__key--mc, .rwx__key--td { stroke: var(--text-2); stroke-width: 1.2; }
.rwx__key--mc { stroke-dasharray: 5 3; }
.rwx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.rwx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.rwx__read b { color: var(--accent); }
.rwx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.rwx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

当前设置的曲线、左边的估计和读数用主色；两条参照和真值的虚线用 `--text-2`，蒙特卡洛的参照是虚线、TD(0) 的是实线。曲线下面垫一条 10px 宽的透明 `rwx__hit`，悬停不用正好落在 2px 的线上（D48）。

- [ ] **Step 8: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/mulberry32.test.ts tests/unit/td-q-learning.test.tsx`，看到失败后恢复（先 `cp src/lib/td-q-learning.ts .superpowers/sdd/9a-logs/td-q-learning.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样；第 10、11 条改的是 `mulberry32.ts`，第 12、13 条改的是 `RandomWalkExplorer.tsx`，同样备份）：
1. 蒙特卡洛边算边用新值：`d[s] += eta * (G - V[s]);` 改成 `d[s] += eta * (G - V[s] - d[s]);`：`3 failed`。
2. 蒙特卡洛只算第一次访问：`for (const s of ep.slice(0, -1)) d[s]` 改成 `for (const s of new Set(ep.slice(0, -1))) d[s]`：`5 failed`。
3. TD 的目标漏了下一个状态：`W[s] += eta * (reward(t) + W[t] - W[s]);` 改成 `W[s] += eta * (reward(t) - W[s]);`：`7 failed`。
4. 终止状态的值不是 0：`let V = [0, ...RW_TRUE.map(() => RW_INIT), 0];` 改成 `let V = [RW_INIT, ...RW_TRUE.map(() => RW_INIT), RW_INIT];`：`5 failed`。
5. 替换的迹：`    e[s] += 1;` 改成 `    e[s] = 1;`：`2 failed`。
6. 先加 1 再衰减：把 `    for (let j = 0; j < e.length; j++) e[j] *= lam;` 和下一行 `    e[s] += 1;` 对调：`3 failed`（λ = 0 时不再等于 TD(0)）。
7. RMS 除以 7：`Math.sqrt(sq / 5)` 改成 `Math.sqrt(sq / 7)`：`3 failed`。
8. 种子从 0 数：`mulberry32(r + 1)` 改成 `mulberry32(r)`：`3 failed`。
9. 左右反了：`rng() < 0.5 ? -1 : 1` 改成 `rng() < 0.5 ? 1 : -1`：`3 failed`。
10. 加的常数错一位：`0x6d2b79f5` 改成 `0x6d2b79f3`：`6 failed`。
11. 最后一次移位错一位：`t ^ (t >>> 14)` 改成 `t ^ (t >>> 15)`：`1 failed`（随机游走只看最高位，测不出来，靠 `mulberry32` 的测试）。
12. 估计差一个回合：`const est = run.first[n];` 改成 `const est = run.first[Math.max(0, n - 1)];`：`1 failed`。
13. 蒙特卡洛参照用错步长：`const mc = rwRun('mc', RW_REF.mc);` 改成 `const mc = rwRun('mc', RW_REF.td);`：`2 failed`。
14. 曲线不截顶：`Math.min(RW.RMS_MAX, e)` 改成 `e`：`1 failed`。

第 1、3、5、6、8、10 条在 Task 4 的 Python 一侧有对应的错误，那边的测试也抓得住。

- [ ] **Step 9: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 1 加的 `MdpBellmanStepper` 后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `RandomWalkExplorer`（td-q-learning，`client:visible`）：Explorable，四个滑块：做法（蒙特卡洛、TD(0)、TD(λ)）、步长 η（0.01、0.02、0.03、0.05、0.1、0.15）、λ（0 到 1，只对 TD(λ) 起作用）、回合（0 到 100）。Sutton & Barto 第 2 版例 6.2 的随机游走：5 个状态 A 到 E，从 C 出发，各以 1/2 往左往右，从 E 往右出去 reward 1，γ = 1，真值 1/6 到 5/6，估计从 0.5 开始。蒙特卡洛是常数步长、每次访问都更新、回合结束后用回合开始时的 V 一起更新；TD(0) 每步更新；TD(λ) 是累积的资格迹（先乘 λ 再给当前状态加 1）。左边是第 1 次运行在第 n 回合后的估计和真值的虚线，右边是 RMS 误差的曲线（固定种子、100 次运行的平均，第 r 次运行用种子 r，超过 0.25 的画在顶上）：主色是当前设置，灰色的虚线和实线是参照蒙特卡洛（η = 0.02）和 TD(0)（η = 0.1）。默认 TD(0)、η = 0.1、第 100 回合：RMS 误差 0.054，蒙特卡洛参照 0.081，第 1 次运行 0.19 0.39 0.54 0.68 0.85。联动 key 按做法：`mc`、`td`、`trace`（当前设置的曲线、左边的估计和第一行读数跟着做法换 key，两条参照和它们的读数固定是 `mc`、`td`）。数据和几何在 `src/lib/td-q-learning.ts`，随机数是 `src/lib/mulberry32.ts`（和 `solutions/rl-basics/mulberry32.py` 逐位相同）；`[data-hl-on]` 的样式在 `viz.css` 的 `rwx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 10: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  101 passed (101)`、`Tests  814 passed (814)`；pytest `566 passed`；`78 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1055 passed`、`11 skipped`（这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

不写的缩写（图里的标签、注释、测试名和 CSS 的注释都写「蒙特卡洛」或 Monte Carlo）：

```bash
P="PG|IS|MC|ESS|OOD|EOS|NPG|PMD|CPI|GPI|DP|MLE|BC|POMDP|CG|MAB|PDL|DDQN|PI|VI|II|III|IV"
grep -nwE "$P" src/lib/mulberry32.ts src/lib/td-q-learning.ts src/components/viz/RandomWalkExplorer.tsx tests/unit/mulberry32.test.ts tests/unit/td-q-learning.test.tsx
git diff -U0 -- src/styles/viz.css README.md | grep "^+" | grep -wE "$P"
```

Expected：两条都没有输出（key 和类名里的小写 `mc` 不算）。

- [ ] **Step 11: 提交**

```bash
git add src/lib/mulberry32.ts src/lib/td-q-learning.ts src/components/viz/RandomWalkExplorer.tsx tests/unit/mulberry32.test.ts tests/unit/td-q-learning.test.tsx src/styles/viz.css README.md
git commit -m "feat: RandomWalkExplorer for td-q-learning (the five-state random walk of Sutton & Barto Example 6.2 with values from 0.5, constant-step every-visit Monte Carlo, online TD(0) and online TD(λ) with accumulating traces, sliders for the method, η, λ and the episode, the first run's estimates against the true values and the RMS error over 100 fixed-seed runs against Monte Carlo at η = 0.02 and TD(0) at η = 0.1), and mulberry32, the seeded generator the rl-basics figures share with their Python twins"
```

---

### Task 4: td-q-learning 知识点（NumPy 解法 + 页面 + E2E），rl-basics 模块的第二页；登记 `DQN`、`SARSA`，`TD` 的词条指过来；ppo-clip-gae 和 mdp-bellman 各加一句指过来，mdp-bellman 和本页互为 related

**推荐模型：** standard（内容照抄；已有的页只加一句，`related` 加一项；随机数的取法和 Task 3 一样）

**Files:**
- Create: `solutions/rl-basics/mulberry32.py`、`solutions/rl-basics/test_mulberry32.py`、`solutions/rl-basics/td_q_learning.py`、`solutions/rl-basics/test_td_q_learning.py`、`src/content/topics/rl-basics/td-q-learning.mdx`、`tests/e2e/td-q-learning.spec.ts`
- Modify: `src/data/glossary.ts`（`TD` 加 `topic`，末尾加 `DQN`、`SARSA`）、`src/content/topics/alignment-rl/ppo-clip-gae.mdx`（GAE 那一段加一句）、`src/content/topics/rl-basics/mdp-bellman.mdx`（「直觉」一节加半句、`related`）、`tests/e2e/mdp-bellman.spec.ts`（related 的断言）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 3 的 `RandomWalkExplorer`（默认导出）、三个联动 key `mc`、`td`、`trace`，Task 3 Interfaces 里列的类名和 `data-v`；`src/lib/mulberry32.ts` 的种子 1 和 2026 的前几个数；Task 2 的页面 `rl-basics/mdp-bellman` 和它的 spec。
- Produces：
  - 页面 `rl-basics/td-q-learning`：标题「TD 学习、Q-learning 与 DQN」，`order: 2`，6 道题 `tdq-mc-td`（对比）、`tdq-lambda`（概念）、`tdq-sarsa-q`（概念）、`tdq-overest`（计算）、`tdq-dqn-llm`（开放）、`tdq-code`（手撕）；`related: [mdp-bellman]`。
  - `solutions/rl-basics/mulberry32.py`：`mulberry32(seed)` 返回一个无参函数，每次调用给 [0, 1) 里的下一个数，和 `src/lib/mulberry32.ts` 逐位相同。Task 6 的 `exploration_bandits.py` 从这里导入。
  - `solutions/rl-basics/td_q_learning.py`：`mc_episode`、`td0_episode`、`td_lambda_episode`、`lambda_returns`、`offline_td_lambda`、`epsilon_greedy`、`td_control(method, episodes, rng, eps=0.1, eta=0.5)`、`max_bias(double, episodes, rng, ...)`，区域外的 `walk_episode`、`rms`、`cliff_step`、`normal`、`walk_run`、`greedy_path`。
  - 词表 `DQN`、`SARSA`（`topic: 'td-q-learning'`）；`TD` 的 `topic` 是 `td-q-learning`。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-basics/test_mulberry32.py`：

```python
from mulberry32 import mulberry32


def take(seed, n):
    rng = mulberry32(seed)
    return [rng() for _ in range(n)]


def test_the_same_first_numbers_as_src_lib_mulberry32_ts_for_seeds_1_and_2026():
    assert take(1, 5) == [0.6270739405881613, 0.002735721180215478, 0.5274470399599522, 0.9810509674716741, 0.9683778982143849]
    assert take(2026, 3) == [0.45540769933722913, 0.30849614599719644, 0.6611574492417276]


def test_the_same_seed_repeats_another_does_not_and_every_number_is_in_0_1():
    assert take(7, 20) == take(7, 20)
    assert take(8, 20) != take(7, 20)
    xs = take(3, 10000)
    assert 0 <= min(xs) and max(xs) < 1
    assert 0.49 < sum(xs) / len(xs) < 0.51
```

新建 `solutions/rl-basics/test_td_q_learning.py`：

```python
from functools import lru_cache

import numpy as np
import pytest

from mulberry32 import mulberry32
from td_q_learning import (
    GOAL,
    START,
    cliff_step,
    greedy_path,
    lambda_returns,
    max_bias,
    mc_episode,
    normal,
    offline_td_lambda,
    td0_episode,
    td_control,
    td_lambda_episode,
    walk_episode,
    walk_run,
)

V0 = np.array([0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0])
EP = [3, 4, 3, 4, 5, 6]  # 种子 1 的第一个回合，和 src/lib/td-q-learning.ts 的单元测试一样
R = [0.0, 0.0, 0.0, 0.0, 1.0]


@lru_cache(maxsize=None)
def curve(method, eta, lam=0.0):
    return walk_run(method, eta, lam)


def f3(x):
    return f"{x:.3f}"


def test_an_episode_starts_at_c_moves_one_state_at_a_time_and_ends_at_either_end():
    assert walk_episode(mulberry32(1)) == (EP, R)
    rng = mulberry32(2026)
    for _ in range(200):
        states, rewards = walk_episode(rng)
        assert states[0] == 3 and states[-1] in (0, 6)
        assert all(abs(b - a) == 1 for a, b in zip(states, states[1:]))
        assert rewards == [1.0 if s == 6 else 0.0 for s in states[1:]]


def test_the_three_updates_on_the_first_episode():
    assert np.allclose(mc_episode(V0, EP, R, 0.1), [0, 0.5, 0.5, 0.6, 0.6, 0.55, 0])
    assert np.allclose(mc_episode(V0, [3, 2, 1, 0], [0.0] * 3, 0.1), [0, 0.45, 0.45, 0.45, 0.5, 0.5, 0])
    assert np.allclose(td0_episode(V0, EP, R, 0.1), [0, 0.5, 0.5, 0.5, 0.5, 0.55, 0])
    assert np.allclose(td0_episode(V0, [3, 2, 1, 0], [0.0] * 3, 0.1), [0, 0.45, 0.5, 0.5, 0.5, 0.5, 0])
    W = td_lambda_episode(V0, EP, R, 0.1, 0.8)  # 最后一步的迹：C 1.0496、D 1.312、E 1
    assert W[3] == pytest.approx(0.55248) and W[4] == pytest.approx(0.5656) and W[5] == pytest.approx(0.55)
    assert W[0] == 0 and W[6] == 0


def test_the_curves_of_the_figure_and_the_first_run():
    c, first = curve("td", 0.1)
    assert [f3(c[k]) for k in (0, 10, 100)] == ["0.236", "0.128", "0.054"]
    assert [f"{v:.2f}" for v in first[100]] == ["0.19", "0.39", "0.54", "0.68", "0.85"]
    assert [f3(v) for v in first[10]] == ["0.315", "0.461", "0.495", "0.547", "0.684"]
    assert [f3(curve("mc", 0.02)[0][k]) for k in (10, 100)] == ["0.196", "0.081"]
    assert f3(curve("trace", 0.1, 0.8)[0][100]) == "0.094"


def test_td_lambda_at_lambda_0_is_td_0_exactly():
    assert np.array_equal(curve("trace", 0.1, 0.0)[0], curve("td", 0.1)[0])
    rng = mulberry32(5)
    V = V0.copy()
    for _ in range(50):
        states, rewards = walk_episode(rng)
        assert np.array_equal(td_lambda_episode(V, states, rewards, 0.1, 0.0), td0_episode(V, states, rewards, 0.1))
        V = td0_episode(V, states, rewards, 0.1)


def test_lambda_returns_are_the_mc_return_at_1_and_the_one_step_target_at_0():
    V = np.array([0.0, 0.1, 0.3, 0.6, 0.2, 0.9, 0.0])
    states, rewards = [3, 2, 3, 4, 5, 6], [0.0, 0.0, 0.0, 0.0, 1.0]
    assert np.allclose(lambda_returns(V, states, rewards, 1.0), [1, 1, 1, 1, 1])
    assert np.allclose(lambda_returns(V, states, rewards, 0.0), [V[2], V[3], V[4], V[5], 1.0])
    # λ = 0.5、最后两步手算：G_4 = 1，G_3 = 0 + 0.5 × V(E) + 0.5 × 1 = 0.95
    G = lambda_returns(V, states, rewards, 0.5)
    assert G[4] == pytest.approx(1.0) and G[3] == pytest.approx(0.95)
    assert G[2] == pytest.approx(0.5 * V[4] + 0.5 * 0.95)


def test_the_forward_and_backward_views_give_the_same_offline_update():
    rng = mulberry32(11)
    V = np.array([0.0, 0.2, 0.7, 0.4, 0.1, 0.8, 0.0])
    for lam in (0.0, 0.3, 0.8, 1.0):
        for _ in range(30):
            states, rewards = walk_episode(rng)
            G = lambda_returns(V, states, rewards, lam)
            forward = V.copy()
            for s, g in zip(states[:-1], G):
                forward[s] += 0.1 * (g - V[s])
            assert np.allclose(offline_td_lambda(V, states, rewards, 0.1, lam), forward, atol=1e-12)
    states, rewards = walk_episode(mulberry32(1))
    assert np.allclose(offline_td_lambda(V, states, rewards, 0.1, 1.0), mc_episode(V, states, rewards, 0.1))


def test_the_cliff_moves_and_falls():
    assert cliff_step(START, 3) == (START, -100.0, False)
    assert cliff_step(START, 0) == ((2, 0), -1.0, False)
    assert cliff_step((2, 11), 1) == (GOAL, -1.0, True)
    assert cliff_step((0, 0), 0) == ((0, 0), -1.0, False)


def test_q_learning_learns_the_path_along_the_cliff_and_sarsa_the_safe_path():
    Q_q, tot_q = td_control("q", 500, mulberry32(1))
    Q_s, tot_s = td_control("sarsa", 500, mulberry32(1))
    g_q, path_q = greedy_path(Q_q)
    g_s, path_s = greedy_path(Q_s)
    assert g_q == -13.0 and {r for r, _ in path_q} == {2, 3}  # 紧贴悬崖的最短路
    assert g_s == -17.0 and 0 in {r for r, _ in path_s}  # 绕到最上面一行
    # 一边探索一边学（ε = 0.1）时，SARSA 每个回合拿到的 reward 反而更多：Q-learning 学的路一失手就掉下去
    assert np.mean(tot_s[100:]) > np.mean(tot_q[100:]) + 10


def test_the_max_of_two_noisy_zeros_is_sigma_over_root_pi_and_the_double_estimate_is_unbiased():
    rng = mulberry32(3)
    sigma, n = 2.0, 20000
    a = np.array([[sigma * normal(rng) for _ in range(2)] for _ in range(n)])
    b = np.array([[sigma * normal(rng) for _ in range(2)] for _ in range(n)])
    assert a.max(axis=1).mean() == pytest.approx(sigma / np.sqrt(np.pi), abs=0.03 * sigma)
    pick = a.argmax(axis=1)
    assert abs(b[np.arange(n), pick].mean()) < 0.03 * sigma  # 用 a 挑、用独立的 b 估：期望是挑出来的那个动作的真值 0


def test_q_learning_overestimates_and_double_q_learning_does_not():
    def left_rate(double):
        acc = np.zeros(100)
        for run in range(100):
            acc += np.array(max_bias(double, 100, mulberry32(run + 1)), dtype=float)
        return acc / 100

    q, dq = left_rate(False), left_rate(True)
    # 最优策略只在 ε 探索时往左，比例是 ε / 2 = 0.05
    assert q[25:].mean() > 0.45
    assert dq[25:].mean() < 0.2
    assert q[25:].mean() > dq[25:].mean() + 0.3
```

随机游走的读数和 Task 3 的单元测试是同一组数（第 100 回合 TD(0) 0.054、蒙特卡洛 0.081 等）。悬崖上的两条贪心路线、在线的平均 reward（SARSA −32.6、Q-learning −53.2）和例 6.7 上往左的比例（0.539 对 0.134）是计划作者用这份代码按固定种子算的（Design decision 5），比例的测试只锁到能区分对错的精度（Q-learning 第 26 到 100 回合大于 0.45，Double Q-learning 小于 0.2）。$\sigma/\sqrt\pi$ 那条测试用种子 3 和 `normal` 抽 20000 对 $\sigma = 2$ 的噪声，容差 $0.03\sigma$，同时检查用一组挑、用独立的另一组估时平均接近 0。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-basics/test_mulberry32.py solutions/rl-basics/test_td_q_learning.py -q`
Expected：`ModuleNotFoundError: No module named 'mulberry32'`，`2 errors during collection`（`test_td_q_learning.py` 也先导入 `mulberry32`）。

- [ ] **Step 3: 解法**

新建 `solutions/rl-basics/mulberry32.py`：

```python
"""带种子的伪随机数 mulberry32，和 src/lib/mulberry32.ts 逐位相同：同一个种子给出同一串数，rl-basics 的解法和图的读数才对得上（纯 Python）。"""

MASK = 0xFFFFFFFF


def mulberry32(seed):
    """返回一个函数，每次调用给出 [0, 1) 里的下一个数。32 位的运算都按 2³² 取模，和 JavaScript 的 Math.imul、>>> 一样。"""
    state = seed & MASK

    def next_float():
        nonlocal state
        state = (state + 0x6D2B79F5) & MASK
        t = ((state ^ (state >> 15)) * (state | 1)) & MASK
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & MASK)) & MASK) ^ t
        return ((t ^ (t >> 14)) & MASK) / 4294967296

    return next_float
```

新建 `solutions/rl-basics/td_q_learning.py`：

```python
"""TD 学习（NumPy）：随机游走上常数步长的蒙特卡洛、TD(0)、TD(λ) 的前向和后向两种看法，悬崖上的 SARSA 和 Q-learning，Q-learning 的高估和 Double Q-learning。随机游走和 td-q-learning 页的图一样，随机数是 mulberry32.py。"""

import math

import numpy as np

from mulberry32 import mulberry32

TRUE = np.arange(1, 6) / 6  # 随机游走 A 到 E 的真值 1/6 到 5/6
ROWS, COLS = 4, 12  # 悬崖：4 × 12 的格子，起点在左下角、终点在右下角，两者之间的 10 格是悬崖
START, GOAL = (3, 0), (3, 11)
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))  # 上、下、左、右


def walk_episode(rng):
    """随机游走的一个回合：状态 1 到 5 是 A 到 E，从 C（3）出发，0 和 6 是终止状态。返回经过的状态和每一步的 reward。"""
    states = [3]
    while 0 < states[-1] < 6:
        states.append(states[-1] + (-1 if rng() < 0.5 else 1))
    return states, [1.0 if s == 6 else 0.0 for s in states[1:]]


def rms(V):
    """A 到 E 上的均方根误差。"""
    return math.sqrt(np.mean((V[1:6] - TRUE) ** 2))


def cliff_step(s, a):
    """悬崖上走一步：撞墙留在原地；掉下悬崖 reward −100、回到起点；其余每步 −1。返回 (下一个状态, reward, 是否到终点)。"""
    r = min(max(s[0] + MOVES[a][0], 0), ROWS - 1)
    c = min(max(s[1] + MOVES[a][1], 0), COLS - 1)
    if r == ROWS - 1 and 0 < c < COLS - 1:
        return START, -100.0, False
    return (r, c), -1.0, (r, c) == GOAL


def normal(rng):
    """标准正态（Box–Muller，用 1 − u 避开 log 0）。"""
    u1, u2 = rng(), rng()
    return math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(2.0 * math.pi * u2)


# @region:main
def mc_episode(V, states, rewards, eta):
    # @step:1 常数步长的蒙特卡洛：等回合结束拿到每一步之后的回报 G_t，每次访问都把 V(s_t) 朝 G_t 挪 η；更新量都用回合开始时的 V 算
    returns = np.cumsum(rewards[::-1])[::-1]  # γ = 1
    delta = np.zeros_like(V)
    for s, G in zip(states[:-1], returns):
        delta[s] += eta * (G - V[s])  # @hl:mc
    return V + delta


def td0_episode(V, states, rewards, eta):
    # @step:2 TD(0)：每走一步就把 V(s) 朝 r + V(s′) 挪 η，V(s′) 用的是当前的估计（自举）；终止状态的 V 一直是 0
    V = V.copy()
    for s, s2, r in zip(states[:-1], states[1:], rewards):
        V[s] += eta * (r + V[s2] - V[s])  # @hl:td
    return V


def td_lambda_episode(V, states, rewards, eta, lam):
    # @step:3 TD(λ) 的后向看法：资格迹 e 记着最近访问过哪些状态，每一步的 TD 误差按 e 分给所有状态（γ = 1，在线更新）
    V = V.copy()
    e = np.zeros_like(V)
    for s, s2, r in zip(states[:-1], states[1:], rewards):
        delta = r + V[s2] - V[s]
        e *= lam
        e[s] += 1  # @hl:trace
        V += eta * delta * e
    return V


def lambda_returns(V, states, rewards, lam):
    # @step:4 前向看法：λ-回报把 n 步回报按 (1 − λ)λⁿ⁻¹ 加权；倒着递推 G_t = r_t + (1 − λ) V(s_{t+1}) + λ G_{t+1}，回合结束以后是 0
    G = np.zeros(len(rewards))
    nxt = 0.0
    for t in reversed(range(len(rewards))):
        nxt = rewards[t] + (1 - lam) * V[states[t + 1]] + lam * nxt
        G[t] = nxt
    return G


def offline_td_lambda(V, states, rewards, eta, lam):
    # 后向看法的离线版：迹照算，TD 误差都用回合开始时的 V，更新量攒到回合结束一起加
    # 💡 这样攒出来的更新量和每次访问都朝 λ-回报挪 η 的前向更新完全相等，测试逐个回合检查
    e = np.zeros_like(V)
    total = np.zeros_like(V)
    for s, s2, r in zip(states[:-1], states[1:], rewards):
        e *= lam
        e[s] += 1
        total += eta * (r + V[s2] - V[s]) * e
    return V + total


def epsilon_greedy(q, eps, rng):
    if rng() < eps:
        return int(rng() * len(q))
    return int(np.argmax(q))  # 并列取编号小的


def td_control(method, episodes, rng, eps=0.1, eta=0.5):
    # @step:5 SARSA 和 Q-learning 只差目标里下一个状态的值：SARSA 用行为策略真正选出的 a′（on-policy），Q-learning 用 max（off-policy）
    Q = np.zeros((ROWS, COLS, 4))
    totals = []
    for _ in range(episodes):
        s, total, done = START, 0.0, False
        a = epsilon_greedy(Q[s], eps, rng)
        while not done:
            s2, r, done = cliff_step(s, a)
            a2 = epsilon_greedy(Q[s2], eps, rng)
            nxt = 0.0 if done else (Q[s2][a2] if method == "sarsa" else Q[s2].max())
            Q[s][a] += eta * (r + nxt - Q[s][a])
            s, a, total = s2, a2, total + r
        totals.append(total)
    return Q, totals


def max_bias(double, episodes, rng, n_b=10, eps=0.1, eta=0.1):
    # @step:6 高估：A 往右直接结束（reward 0），往左到 B；B 的 n_b 个动作都结束，reward ~ N(−0.1, 1)，往左的真值是 −0.1
    # ⚠️ Q-learning 用同一组估计既挑 B 里最大的动作、又给它估值，max 的期望偏高
    # Double Q-learning 每步随机挑一组来更新：用这一组挑动作，用另一组估值
    Q = [[np.zeros(2), np.zeros(n_b)] for _ in range(2)]  # Q-learning 只用第 0 组

    def act(st):  # Double Q-learning 按两组的和选动作
        return epsilon_greedy(Q[0][st] + Q[1][st] if double else Q[0][st], eps, rng)

    left = []
    for _ in range(episodes):
        s, a = 0, act(0)
        left.append(a == 1)
        while True:
            if s == 1:
                r, s2 = -0.1 + normal(rng), None  # B 里的动作都结束
            else:
                r, s2 = 0.0, (1 if a == 1 else None)  # A：往右（0）结束，往左（1）到 B
            i = int(rng() < 0.5) if double else 0
            if s2 is None:
                nxt = 0.0
            elif double:
                nxt = Q[1 - i][s2][int(np.argmax(Q[i][s2]))]
            else:
                nxt = Q[0][s2].max()
            Q[i][s][a] += eta * (r + nxt - Q[i][s][a])
            if s2 is None:
                break
            s, a = s2, act(s2)
    return left
# @endregion


def walk_run(method, eta, lam=0.0, runs=100, episodes=100):
    """图里的一条曲线：第 r 次运行（r 从 0 数）用种子 r + 1，返回第 0 到 episodes 回合后的 RMS 误差（runs 次的平均）和第 1 次运行每个回合后的 V(A) 到 V(E)。"""
    curve = np.zeros(episodes + 1)
    first = []
    for run in range(runs):
        rng = mulberry32(run + 1)
        V = np.array([0.0] + [0.5] * 5 + [0.0])
        curve[0] += rms(V)
        if run == 0:
            first.append(V[1:6].copy())
        for k in range(1, episodes + 1):
            states, rewards = walk_episode(rng)
            if method == "mc":
                V = mc_episode(V, states, rewards, eta)
            elif method == "td":
                V = td0_episode(V, states, rewards, eta)
            else:
                V = td_lambda_episode(V, states, rewards, eta, lam)
            curve[k] += rms(V)
            if run == 0:
                first.append(V[1:6].copy())
    return curve / runs, first


def greedy_path(Q):
    """从起点按 Q 贪心地走（最多 100 步），返回这条路的总 reward 和经过的格子。"""
    s, total, path = START, 0.0, [START]
    while s != GOAL and len(path) <= 100:
        s, r, _ = cliff_step(s, int(np.argmax(Q[s])))
        total += r
        path.append(s)
    return total, path
```

`# @region:main` 里是页面上展示的函数，随机游走、悬崖的环境和跑很多次取平均的函数在区域外面。`# @hl:` 的三个 key 和 Task 3 的图一样：`mc` 是蒙特卡洛累加更新量的一行，`td` 是 TD(0) 更新的一行，`trace` 是资格迹加 1 的一行。随机数的取法和 Task 3 一样（第 r 次运行用种子 r + 1，每一步一个数，小于 0.5 往左），所以 `walk_run` 的读数和图逐位一致。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-basics/test_mulberry32.py solutions/rl-basics/test_td_q_learning.py -q`
Expected：`12 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-basics/test_mulberry32.py solutions/rl-basics/test_td_q_learning.py -q`（在仓库根目录跑，torch 2.15 的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`12 passed`。这份解法只用 NumPy 和纯 Python 的整数运算，和 torch 的版本无关。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npm run test:py -- solutions/rl-basics/test_mulberry32.py solutions/rl-basics/test_td_q_learning.py -q`，看到失败后恢复（先 `cp` 到 `.superpowers/sdd/9a-logs/` 里备份，看完 `cp` 回来，再 `cmp` 确认一样）。第 11 条改 `mulberry32.py`，其余改 `td_q_learning.py`：
1. SARSA 和 Q-learning 的目标对调：`(Q[s2][a2] if method == "sarsa" else Q[s2].max())` 改成 `(Q[s2].max() if method == "sarsa" else Q[s2][a2])`：`1 failed`（两条贪心路线对调）。
2. 先加 1 再衰减：把 `        e *= lam` 和下一行 `        e[s] += 1  # @hl:trace` 对调：`3 failed`。
3. 替换迹（replacing trace）：`e[s] += 1  # @hl:trace` 改成 `e[s] = 1  # @hl:trace`：`2 failed`。
4. λ-回报自举错了一步：`(1 - lam) * V[states[t + 1]]` 改成 `(1 - lam) * V[states[t]]`：`2 failed`。
5. λ-回报的两个权重对调：`nxt = rewards[t] + (1 - lam) * V[states[t + 1]] + lam * nxt` 改成 `nxt = rewards[t] + lam * V[states[t + 1]] + (1 - lam) * nxt`：`2 failed`。
6. 回报从前往后累加：`np.cumsum(rewards[::-1])[::-1]` 改成 `np.cumsum(rewards)`：`3 failed`。
7. 蒙特卡洛在回合内就用了新值：`delta[s] += eta * (G - V[s])  # @hl:mc` 改成 `delta[s] += eta * (G - V[s] - delta[s])  # @hl:mc`：`3 failed`。
8. TD(0) 不自举：`V[s] += eta * (r + V[s2] - V[s])  # @hl:td` 改成 `V[s] += eta * (r - V[s])  # @hl:td`：`3 failed`。
9. Double Q-learning 用同一组估计挑和估：`nxt = Q[1 - i][s2][int(np.argmax(Q[i][s2]))]` 改成 `nxt = Q[i][s2][int(np.argmax(Q[i][s2]))]`：`1 failed`。
10. 离线的后向看法漏了迹：`total += eta * (r + V[s2] - V[s]) * e` 改成 `total += eta * (r + V[s2] - V[s])`：`1 failed`。
11. 随机数的常数写错一位：`mulberry32.py` 里的 `0x6D2B79F5` 改成 `0x6D2B79F3`：`4 failed`。
12. 种子从 0 数：`rng = mulberry32(run + 1)` 改成 `rng = mulberry32(run)`：`1 failed`。
13. 探索的概率成了 1 − ε：`    if rng() < eps:` 改成 `    if rng() >= eps:`：`1 failed`。
14. 掉下悬崖不回起点：`        return START, -100.0, False` 改成 `        return (r, c), -100.0, False`：`2 failed`。

第 7、8、3、2、12、11 条和 Task 3 的第 1、3、5、6、8、10 条是同一类错误（回合内用新值、不自举、替换迹、迹的顺序、种子、随机数的常数），两边的测试都抓得住。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/td-q-learning.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/td-q-learning/';
const TITLE = '「TD 学习、Q-learning 与 DQN」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  mc: 'delta[s] += eta * (G - V[s])',
  td: 'V[s] += eta * (r + V[s2] - V[s])',
  trace: 'e[s] += 1',
} as const;

/** 把滑块挪到第 i 档：先 Home 到最小，再按 i 次右箭头 */
async function setSlider(fig: Locator, name: string, i: number) {
  const s = fig.getByRole('slider', { name, exact: true });
  await s.focus();
  await s.press('Home');
  for (let k = 0; k < i; k++) await s.press('ArrowRight');
  return s;
}

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

/**
 * D43：按实际渲染的字宽量（viewBox 宽 320）。图例和两个标题不超出 viewBox；
 * 左边的纵轴刻度在 x = 25 右对齐，不碰左边缘；右边的纵轴刻度在 x = 178 右对齐，不伸进左面板（A 到 E 最右的 E 在 x = 130）。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    return [...root.querySelectorAll('.rwx__legend text, .rwx__title, .rwx__tick')].map((t) => ({ label: t.textContent, x0: box(t).x, x1: box(t).x + box(t).width }));
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1);
    expect(x.x1, `"${x.label}" ends inside`).toBeLessThanOrEqual(319);
  }
  const titles = m.filter((x) => x.label?.includes('第 1 次运行') || x.label?.includes('RMS'));
  expect(titles[0].x1, 'the two titles do not touch').toBeLessThan(titles[1].x0 - 4);
  // 图例：每段字和下一段的短线之间至少留 4
  const keys = await fig.locator('.rwx__legend line').evaluateAll((ls) => ls.map((l) => Number(l.getAttribute('x1'))));
  const texts = m.filter((x) => ['当前设置', '蒙特卡洛', 'TD(0)，'].some((t) => x.label?.startsWith(t)));
  expect(keys).toHaveLength(3);
  for (let i = 0; i + 1 < keys.length; i++) expect(texts[i].x1 + 4, `legend ${i}`).toBeLessThanOrEqual(keys[i + 1]);
}

test('the explorer: TD(0) beats Monte Carlo at 100 episodes, a large Monte Carlo step stalls, and TD(λ) at λ = 0 is TD(0)', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：TD(0)、η = 0.1、λ = 0.8、第 100 回合
  await expect(fig.locator('.rwx')).toHaveAttribute('data-method', 'td');
  await expect(v('rms')).toHaveText('0.054');
  await expect(v('mc')).toHaveText('0.081');
  await expect(v('td')).toHaveText('0.054');
  await expect(v('est')).toHaveText('0.19 0.39 0.54 0.68 0.85');
  await expect(fig.locator('.rwx__row').first()).toContainText('当前（TD(0)，η = 0.1）第 100 回合后的 RMS 误差');

  const method = await setSlider(fig, '做法', 0);
  await expect(method).toHaveAttribute('aria-valuetext', '蒙特卡洛');
  await expect(fig.locator('.rwx')).toHaveAttribute('data-method', 'mc');
  await expect(v('rms')).toHaveText('0.197');
  await setSlider(fig, '步长 η', 1);
  await expect(v('rms')).toHaveText('0.081');

  await setSlider(fig, '做法', 2);
  await setSlider(fig, '步长 η', 4);
  await expect(v('rms')).toHaveText('0.094');
  await expect(fig.locator('.rwx__row').first()).toContainText('TD(λ)，η = 0.1，λ = 0.8');
  const lam = await setSlider(fig, 'λ（只对 TD(λ)）', 0);
  await expect(lam).toHaveAttribute('aria-valuetext', '0.0');
  await expect(v('rms')).toHaveText('0.054');

  const n = await setSlider(fig, '回合', 0);
  await expect(n).toHaveAttribute('aria-valuetext', '0');
  await expect(v('rms')).toHaveText('0.236');
  await expect(v('est')).toHaveText('0.50 0.50 0.50 0.50 0.50');
  await n.press('ArrowRight');
  await expect(v('est')).toHaveText('0.50 0.50 0.50 0.50 0.55');
  await setSlider(fig, '回合', 10);
  await expect(v('mc')).toHaveText('0.196');
  await expect(v('td')).toHaveText('0.128');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its curves, the estimates and the readouts of that method', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [m, key, n] of [
    // 默认 TD(0)：参照的 TD(0) 曲线、当前的曲线、左边的估计、第一行和 TD(0) 参照那一行，加代码一行
    [1, 'td', 6],
    // 蒙特卡洛的参照曲线和它那一行读数，加代码一行
    [1, 'mc', 3],
    // 当前不是 TD(λ)：只有代码一行
    [1, 'trace', 1],
    // 切到 TD(λ)：当前的曲线、左边的估计和第一行，加代码一行
    [2, 'trace', 4],
    // 切到蒙特卡洛：参照、当前的曲线、估计、第一行和参照那一行，加代码一行
    [0, 'mc', 6],
  ] as const) {
    const fig = await open(page);
    await setSlider(fig, '做法', m);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), `${m} ${key}`).toHaveCount(n);
  }
});

test('pointing at a dot or a readout row lights the same key and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key, n] of [
    ['.rwx__row[data-hl="mc"]', 'mc', 3],
    ['.rwx__est .rwx__dot[data-s="E"]', 'td', 6],
    ['.rwx__row[data-hl="td"]', 'td', 6],
  ] as const) {
    const fig = await open(page);
    await point(fig.locator(target).first(), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/td_q_learning.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def mc_episode(V, states, rewards, eta):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(6);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「PPO 细节：clip、GAE 与 value model」那一页');
});

test('the current curve and the estimates keep the accent colour and the references the secondary text colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const text2 = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.rwx__sel .rwx__curve'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.rwx__est .rwx__dot').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('.rwx__ref--mc .rwx__curve'), 'stroke')).toBe(text2);
  expect(await style(fig.locator('.rwx__ref--td .rwx__curve'), 'stroke')).toBe(text2);
  expect(await style(fig.locator('.rwx__true'), 'stroke')).toBe(text2);
  expect(await style(fig.locator('[data-v="rms"]'), 'color')).toBe(accent);
});

test('the explorer, its legend and its labels fit on desktop and mobile', async ({ page }) => {
  const fig = await open(page);
  await expect(fig.locator('.rwx__legend text')).toHaveText(['当前设置', '蒙特卡洛，η = 0.02', 'TD(0)，η = 0.1']);
  await expect(fig.getByRole('slider')).toHaveCount(4);
  await expectLabelsFit(fig);
  await setSlider(fig, '做法', 2);
  await setSlider(fig, '回合', 37);
  await expectLabelsFit(fig);
  await expectFiguresFit(page);
});

test('the glossary sends TD, DQN and SARSA here; ppo-clip-gae and mdp-bellman point here, and mdp-bellman is related both ways', async ({ page }) => {
  await page.goto(URL);
  for (const id of ['td', 'dqn', 'sarsa']) {
    await expect(page.locator(`#gl-${id}`), id).toHaveCount(1);
    await expect(page.locator(`#gl-${id} .gl-pop__link`), id).toHaveCount(0); // 当前页就是详解
  }
  await expect(page.locator('#related a')).toHaveCount(1);
  await expect(page.locator('#related a[href$="rl-basics/mdp-bellman/"]')).toHaveCount(1);
  await page.goto('alignment-rl/ppo-clip-gae/');
  await expect(page.locator('.article')).toContainText(TITLE);
  await expect(page.locator('#gl-td .gl-pop__link')).toHaveAttribute('href', /\/rl-basics\/td-q-learning\/$/);
  await page.goto('rl-basics/mdp-bellman/');
  await expect(page.locator('.article')).toContainText(TITLE);
  await expect(page.locator('#related a[href$="rl-basics/td-q-learning/"]')).toHaveCount(1);
});

test('the rl-basics module lists td-q-learning second, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 2)).toEqual(['mdp-bellman', 'td-q-learning']);
  await expect(page.locator('article[data-topic="td-q-learning"]')).toContainText('6 道面试题 · 含手撕');
});
```

滑块用 `Home` 再按 `ArrowRight` 走到第 i 档（`setSlider`）。`[data-hl-on]` 的个数按 Task 3 的结构数：当前做法的 key 落在估计的一组（一个 `g`）、当前设置的曲线（一个 `g`）、第一行读数和代码的一行上，参照的 key 落在参照曲线、参照的读数行和代码行上。`expectLabelsFit` 用 `getBBox` 量实际的字宽：图例、两个标题和刻度不出 viewBox，两个标题之间留 4 以上，图例每段字的右端和下一段的短线之间至少留 4（viewBox 单位）。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面、改词表和改 mdp-bellman 的 `related` 之前跑（词表的 `topic: 'td-q-learning'` 和 `related: [td-q-learning]` 指向还不存在的页面时，构建会报错）。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/td-q-learning.spec.ts`
Expected：`78 page(s) built`；`16 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-basics/td-q-learning.mdx`：

```mdx
---
title: TD 学习、Q-learning 与 DQN
module: rl-basics
order: 2
summary: 'TD 学习不等回合结束，用这一步的 reward 加上下一个状态当前的价值估计当目标，方差比蒙特卡洛小，但有偏。TD(λ) 用 λ-回报在两端之间插值，前向看法是 λ-回报，后向看法是资格迹，离线更新时两者给出同一个更新量。SARSA 的目标用真正选出的下一个动作，是 on-policy 的；Q-learning 取 max，学的是贪心策略，是 off-policy 的。对带噪声的估计取 max 会高估，Double Q-learning 和 Double DQN 把挑动作和估值分开。DQN 用经验回放和目标网络让神经网络上的 Q-learning 稳定下来。LLM 的 RL 以策略梯度为主，value-based 的方法还少。'
keyPoints:
  - '蒙特卡洛的目标是回报 $R_t$，是 $V^\pi(s_t)$ 的无偏估计，但方差大，要等回合结束；TD(0) 的目标是 $r_t + \gamma V(s_{t+1})$，用当前的估计自举，有偏、方差小，每走一步就能更新。TD 误差 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$，更新是 $V(s_t) \leftarrow V(s_t) + \eta\, \delta_t$'
  - 'λ-回报 $R^\lambda_t$ 把 n 步回报按 $(1 - \lambda)\lambda^{n-1}$ 加权，$\lambda = 0$ 是 TD(0) 的目标，$\lambda = 1$ 是蒙特卡洛的回报。后向看法用资格迹把每一步的 $\delta_t$ 分给最近访问过的状态；回合内不改 $V$、更新攒到回合结束时，两种看法给出同一个更新量。GAE 的 $\lambda$ 就是这个 λ'
  - 'SARSA 的目标 $r + \gamma Q(s'', a'')$ 用行为策略真正选出的 $a''$，学的是带着探索的那个策略；Q-learning 的目标 $r + \gamma \max_{a''} Q(s'', a'')$ 学的是贪心策略，和数据是谁采的无关，一步的目标不用重要性权重。悬崖上 Q-learning 学到贴着悬崖的最短路，SARSA 学到绕开悬崖的路，ε = 0.1 探索时 SARSA 每回合拿到的 reward 反而更多'
  - '对带噪声的估计取 max 期望偏高，两个真值都是 0、噪声独立 $\mathcal N(0, \sigma^2)$ 时期望的最大值是 $\sigma/\sqrt\pi$。Double Q-learning 用一组估计挑动作、另一组估值，Double DQN 用在线网络挑、目标网络估。DQN 用经验回放打破样本的相关性、复用数据，用隔一段时间才同步的目标网络固定回归的目标'
  - '函数逼近、自举和 off-policy 训练同时出现时可能发散（deadly triad）。LLM 的 RL 以策略梯度为主：动作是十几万个 token，reward 多在回答结束时才给，自举的误差要沿几千个 token 传回去，而预训练模型本身就是一个好的初始策略。`ILQL`、ReVal 是 value-based 的反例'
stats:
  - { value: "0.054 / 0.081", label: "本页的随机游走上第 100 回合的 RMS 误差：TD(0)（步长 0.1）和蒙特卡洛（步长 0.02），固定种子、100 次运行的平均（示意）" }
  - { value: "约 0.564σ", label: "两个真值都是 0、带独立同分布噪声的估计取 max 时期望的最大值，也就是 σ/√π" }
  - { value: "+2.7% / +4.5%", label: "ReVal 的摘要：在 1.5B 的蒸馏模型上比 GRPO 高多少，AIME 2024 和 GPQA（摘要写的是百分数，没说是百分点还是相对的提升）" }
questions:
  - id: tdq-mc-td
    type: 对比
    q: 对照本页「图示」一节，蒙特卡洛和 TD(0) 的更新目标各是什么？偏差、方差、能不能每步更新各有什么不同？图里谁的误差降得快，步长又怎样影响两者？
    a: |
      - **目标。** 蒙特卡洛把 $V(s_t)$ 朝回报 $R_t$ 挪：$V(s_t) \leftarrow V(s_t) + \eta\,(R_t - V(s_t))$。TD(0) 把 $R_t$ 换成 $r_t + \gamma V(s_{t+1})$，括号里就是 TD 误差 $\delta_t$。
      - **偏差和方差。** $R_t$ 是 $V^\pi(s_t)$ 的无偏样本，但累加了后面每一步的随机性，方差大。TD 的目标只含一步的随机性，方差小；可它用的是当前的估计 $V(s_{t+1})$，估计不准时目标有偏，这叫自举（bootstrapping）。
      - **能不能每步更新。** 蒙特卡洛要等回合结束才知道 $R_t$。TD 每走一步就能更新，不会结束的任务也能用。
      - **对马尔可夫性。** TD 的目标假设下一个状态概括了以后的一切。在一批固定的数据上反复更新到收敛时，TD(0) 得到的是按这批数据估出来的马尔可夫模型下的价值（certainty-equivalence 估计），蒙特卡洛得到的是在这批数据上均方误差最小的估计（Sutton & Barto 第 2 版 §6.3）。环境真是马尔可夫的时候，前者对以后的数据通常更准。
      - **图里。** 默认的 TD(0)、$\eta = 0.1$ 第 100 回合的 RMS 误差是 0.054，蒙特卡洛参照（$\eta = 0.02$）是 0.081。把做法切到蒙特卡洛：$\eta = 0.05$ 第 10 回合比 $\eta = 0.02$ 低（0.177 对 0.196），第 100 回合反而高（0.126 对 0.081）；$\eta = 0.1$ 时误差一直停在 0.2 左右。步长大学得快，但常数步长下估计会一直围着真值抖，目标的方差越大抖得越厉害，所以蒙特卡洛只能用小步长。TD(0) 也有同样的取舍，$\eta = 0.15$ 第 10 回合最低（0.094），第 100 回合是 0.069，不如 $\eta = 0.05$ 的 0.035。
      - **LLM 里。** GRPO、RLOO 用整条回答的 reward 减去组里的平均，是蒙特卡洛式的估计；PPO 的 value model 和 GAE 用 TD 误差，见「PPO 细节：clip、GAE 与 value model」那一页。
  - id: tdq-lambda
    type: 概念
    q: n 步回报和 λ-回报是什么？TD(λ) 的前向看法和后向看法（资格迹）各怎么算，什么时候两者相等？$\lambda = 0$ 和 $\lambda = 1$ 各是什么？
    a: |
      **n 步回报。** $R^{(n)}_t = r_t + \gamma r_{t+1} + \cdots + \gamma^{n-1} r_{t+n-1} + \gamma^n V(s_{t+n})$。$n = 1$ 是 TD(0) 的目标，$n$ 一直到回合结束就是 $R_t$。

      **λ-回报（前向看法）。** 把所有 n 步回报按 $(1 - \lambda)\lambda^{n-1}$ 加权，回合结束以后剩下的权重全给 $R_t$（Sutton & Barto 第 2 版 §12.1）。它可以倒着递推：

      $$
      R^\lambda_t = r_t + \gamma\big[(1 - \lambda) V(s_{t+1}) + \lambda R^\lambda_{t+1}\big]
      $$

      $\lambda = 0$ 时是 $r_t + \gamma V(s_{t+1})$，$\lambda = 1$ 时是 $R_t$。前向看法要等后面的 reward 都到了才能算，和蒙特卡洛一样要等回合结束。

      **资格迹（后向看法）。** 每一步先算 $\delta_t$，把迹 $e$ 乘上 $\gamma\lambda$、再给当前状态加 1，然后所有状态都按 $\eta\, \delta_t\, e(s)$ 更新。迹记着最近、最常访问的状态，这一步的 TD 误差按它分回去，每步都能更新。$\lambda = 0$ 时迹只剩当前状态，就是 TD(0)：图里把 λ 拖到 0，TD(λ) 的曲线和 TD(0) 一模一样。

      **什么时候相等。** 一个回合内 $V$ 不变、更新量攒到回合结束一起加（离线）时，后向看法给每个状态攒出的量，正好等于每次访问都朝 $R^\lambda_t$ 挪 $\eta$ 的量：把 $\sum_t \delta_t\, e_t(s)$ 按访问的时刻重排，相邻的 $V$ 逐项抵消，剩下 $R^\lambda_t - V(s_t)$。本页「手撕」一节的测试逐个回合检查了这件事。每步就更新（在线）时两者只是近似，图里的 TD(λ) 是在线的：$\lambda = 1$、$\eta = 0.1$ 第 100 回合是 0.180，同样步长的蒙特卡洛是 0.197，接近但不相等。

      **和 GAE。** GAE 的 $\lambda$ 就是这个 λ，把 $\gamma\lambda$ 加权的 TD 误差加起来当优势，$\lambda = 0$ 是一步的 TD 误差，$\lambda = 1$ 是回报减 $V(s_t)$。推导见「PPO 细节：clip、GAE 与 value model」那一页。

      **追问：没有 critic 的 GRPO 能用上 λ 吗？** GRPO-λ（2510.00194）用 token 的对数概率重写资格迹，在每条回答生成完以后近似 λ-回报的学习，TD 误差也用不要 critic 的近似。摘要说在 1.5B 到 7B 的模型上，AIME 2024 等五个数学 benchmark 的平均分比 GRPO 高 3 分以上，7B 上高 4.5 分。
  - id: tdq-sarsa-q
    type: 概念
    q: SARSA 和 Q-learning 的更新差在哪？为什么一个是 on-policy、一个是 off-policy？悬崖上两者各学到什么，边探索边走时哪个拿到的 reward 多？
    a: |
      **两个目标。** 都在看到 $(s, a, r, s')$ 以后做 $Q(s, a) \leftarrow Q(s, a) + \eta\,(y - Q(s, a))$，差别只在 $y$：

      - SARSA：$y = r + \gamma Q(s', a')$，$a'$ 是行为策略（比如 ε-greedy）在 $s'$ 真正选出、下一步真的要做的动作。名字就来自这五个量 $(s, a, r, s', a')$。
      - Q-learning：$y = r + \gamma \max_{a'} Q(s', a')$，不管下一步实际做什么。

      **on-policy 和 off-policy。** SARSA 的目标是按行为策略往后走的期望，学到的是行为策略本身（带着探索）的 $Q$；要它收敛到最优，探索要慢慢减到 0（Sutton & Barto 第 2 版 §6.4）。Q-learning 的目标是 Bellman 最优方程的一次采样，学的是贪心策略的价值，和数据是哪个策略采的无关，只要每个状态动作对都被无穷次访问，所以是 off-policy 的。一步的目标里不出现行为策略的概率，不需要重要性权重。表格型的 Q-learning 在步长满足 $\sum_t \eta_t = \infty$、$\sum_t \eta_t^2 < \infty$ 时以概率 1 收敛到 $Q^*$（Watkins & Dayan 1992）。

      **悬崖（Sutton & Barto 第 2 版例 6.6）。** 4 × 12 的格子，起点和终点在底边的两头，中间 10 格是悬崖，掉下去 −100 并回到起点，其余每步 −1，用 ε = 0.1 的 ε-greedy。用本页「手撕」一节的解法跑 500 个回合（步长 0.5，种子 1）：

      - Q-learning 的贪心路线贴着悬崖走，13 步到终点，这是最短路。
      - SARSA 的贪心路线绕到最上面一行，走 17 步。
      - 可边探索边走时，Q-learning 的路线偶尔被 ε 推下悬崖：第 101 到 500 回合平均每回合 −53.2，SARSA 是 −32.6。

      SARSA 学的是「我会以 0.1 的概率乱走」时的价值，所以离悬崖远一点；Q-learning 学的是不再乱走时的最优价值，执行时却还在乱走。

      **LLM 里。** PPO、GRPO 用当前策略刚采的回答更新，基本是 on-policy 的，PPO 用概率比修正同一批数据多更新几步带来的偏差。off-policy 的方法能反复用旧数据，ReVal 就是这样做的，见本页的开放题。
  - id: tdq-overest
    type: 计算
    q: Q-learning 为什么会高估？两个动作的真值都是 0、估计各带独立的 $\mathcal N(0, \sigma^2)$ 噪声时，max 的期望是多少？Double Q-learning 和 Double DQN 怎么修？
    a: |
      **为什么高估。** 目标里的 $\max_{a'} \hat Q(s', a')$ 用同一组带噪声的估计既挑动作、又给挑出来的动作估值。max 是凸函数，由 Jensen 不等式 $\mathbb E[\max_a \hat Q(a)] \ge \max_a \mathbb E[\hat Q(a)]$，噪声越大、动作越多，偏得越多；自举又把偏高的值传给前面的状态。

      **两个动作。** 设 $X_1, X_2$ 独立、都是 $\mathcal N(0, \sigma^2)$。$\max(X_1, X_2) = \tfrac{1}{2}(X_1 + X_2) + \tfrac{1}{2}|X_1 - X_2|$，第一项期望是 0。$X_1 - X_2 \sim \mathcal N(0, 2\sigma^2)$，而 $\mathcal N(0, s^2)$ 的绝对值的期望是 $s\sqrt{2/\pi}$，所以：

      $$
      \mathbb E[\max(X_1, X_2)] = \tfrac{1}{2} \sqrt{2}\, \sigma \sqrt{2/\pi} = \sigma / \sqrt{\pi}
      $$

      约 $0.564\sigma$。$\sigma = 0.1$ 时高估约 0.056，真实的差距比这小的两个动作就可能排错。

      **Double Q-learning（van Hasselt 2010）。** 维护两组估计，每步随机挑一组更新，用它挑动作、用另一组估值：$y = r + \gamma \hat Q_2(s', \arg\max_{a'} \hat Q_1(s', a'))$。两组的噪声独立时，挑出来的动作在另一组里的估值是无偏的，期望就是那个动作的真值，最多偏低。

      **例子（Sutton & Barto 第 2 版例 6.7）。** A 往右直接结束，往左到 B，B 的 10 个动作都结束，reward 是 $\mathcal N(-0.1, 1)$，所以往左的真值是 −0.1，最优的做法只在探索时往左（ε = 0.1 时比例是 5%）。用本页「手撕」一节的解法跑 100 次、各 100 个回合（ε 和步长都是 0.1）：第 26 到 100 回合，Q-learning 平均 54% 的回合往左，Double Q-learning 是 13%。

      **Double DQN（1509.06461）。** DQN 的目标 $r + \gamma \max_{a'} Q_{\bar\theta}(s', a')$ 里挑和估都用目标网络 $\bar\theta$。Double DQN 改成在线网络 $\theta$ 挑、目标网络估：$y = r + \gamma Q_{\bar\theta}(s', a^*)$，其中 $a^* = \arg\max_{a'} Q_\theta(s', a')$。只改目标这一行，不多加网络。
  - id: tdq-dqn-llm
    type: 开放
    q: DQN 的经验回放和目标网络各解决什么问题？什么是 deadly triad？LLM 的 RL 为什么以策略梯度为主，value-based 的方法有没有机会？
    a: |
      **DQN。** 用卷积网络 $Q_\theta(s, a)$ 近似 Q，按 Q-learning 的目标做回归。1312.5602 用经验回放：把转移存进缓冲区，随机抽小批量来训练，打破相邻样本之间的相关性，一条经验也能用很多次。Nature 2015 的版本再加目标网络：目标里的 $Q_{\bar\theta}$ 每隔 C 步才从在线网络复制一次，回归的目标在这段时间里不动，不会因为网络刚更新过就跟着变。

      **deadly triad（Sutton & Barto 第 2 版 §11.3）。** 函数逼近、自举和 off-policy 训练三者同时出现时，学习可能不稳定甚至发散；去掉其中任何一个，危险就小得多。DQN 三样都有，回放和目标网络是在缓解它。

      **LLM 里为什么以策略梯度为主。**

      - 动作是十几万个 token，每个状态都要给所有 token 估 Q，max 和它带来的高估都更难处理。
      - reward 多在回答结束时才给一次，自举要把它沿几千个 token 一步步传回去，每一步的估计误差都会累积；整条回答的 reward 是蒙特卡洛式的信号，简单，也没有自举的偏差。
      - 预训练模型本身就是一个好策略，策略梯度直接从它出发，再用 KL 拉着别走太远；value-based 的方法要先学出一个准的 Q，才有好的策略。

      **反例。** `ILQL`（2206.11871）在语言模型上做 offline 的 Q-learning，学价值函数时用保守的估计和隐式的数据支撑约束，再用学到的价值引导生成。ReVal（2603.23355）是基于 Bellman 更新的 value-based 方法，把逐步的信号和结果验证给出的轨迹级信号结合起来，支持用回放缓冲区复用旧的轨迹；摘要说在 `DeepSeek-R1-Distill-1.5B` 上比 GRPO 收敛得快，AIME 2024 高 2.7%，分布外的 GPQA 高 4.5%（摘要没说是百分点还是相对的提升）。

      **追问：现在的研究是不是都挤在策略梯度上？** 2026 年的综述 2606.21943（只看了摘要）把 LLM 的 RL 按经典的几个维度归类，说没有 critic 的策略梯度和蒙特卡洛式的信用分配很密集，value-based 的方法、off-policy 的 actor-critic 和自举式的信用分配大多还没人做，并把这些当成可以从经典 RL 搬过来的方向。
  - id: tdq-code
    type: 手撕
    q: 用 NumPy 实现随机游走上常数步长的蒙特卡洛、TD(0) 和在线的 TD(λ)，λ-回报的前向看法和离线的后向看法，悬崖上的 SARSA 和 Q-learning，以及 Double Q-learning。怎么测它们写对了？
    a: |
      实现见本页「手撕」一节的 `td_q_learning.py`，要点：

      - **蒙特卡洛**：`np.cumsum` 倒着求每一步之后的回报；更新量用回合开始时的 `V` 算，每次访问都加。
      - **TD(0)**：按顺序每步更新，终止状态的 `V` 一直是 0。
      - **TD(λ)**：迹先乘 `lam`、再给当前状态加 1（累积的迹），然后 `V += eta * delta * e`。
      - **λ-回报**：倒着递推，最后一步就是那一步的 reward；离线的后向看法照算迹，TD 误差都用回合开始时的 `V`。
      - **SARSA 和 Q-learning**：同一个循环，`a2` 都先按 ε-greedy 选出来，目标里一个取 `Q[s2][a2]`、一个取 `Q[s2].max()`。
      - **Double Q-learning**：每步随机挑一组更新，用它的 `argmax` 挑动作、用另一组估值。

      **测试要查的。** 种子 1 的第一个回合上三种更新的结果能手算；图里的曲线和第 1 次运行的估计，和 `src/lib/td-q-learning.ts` 的单元测试锁同样的数；λ = 0 的 TD(λ) 和 TD(0) 一模一样；λ-回报在 λ = 1 时是回报、λ = 0 时是一步的目标；离线时前向和后向的更新量相等，λ = 1 时等于蒙特卡洛；悬崖上 Q-learning 的贪心路线 13 步、SARSA 的 17 步，探索时 SARSA 每回合的 reward 更多；两个噪声估计的 max 平均约 $0.564\sigma$，Q-learning 往左的比例远高于 Double Q-learning。目标写反、迹先加 1 再衰减、λ-回报错一步，这些都过不了测试。
related:
  - mdp-bellman
papers:
  - { title: "Learning to Predict by the Methods of Temporal Differences", url: "https://doi.org/10.1007/BF00115009", year: 1988 }
  - { title: "Technical Note: Q-Learning", url: "https://doi.org/10.1007/BF00992698", year: 1992 }
  - { title: "Double Q-learning", url: "https://proceedings.neurips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html", year: 2010 }
  - { title: "Playing Atari with Deep Reinforcement Learning", arxiv: "1312.5602", year: 2013 }
  - { title: "Human-level control through deep reinforcement learning", url: "https://doi.org/10.1038/nature14236", year: 2015 }
  - { title: "Deep Reinforcement Learning with Double Q-learning", arxiv: "1509.06461", year: 2015 }
  - { title: "Reinforcement Learning: An Introduction (2nd edition)", url: "http://incompleteideas.net/book/the-book-2nd.html", year: 2018 }
  - { title: "Offline RL for Natural Language Generation with Implicit Language Q Learning", arxiv: "2206.11871", year: 2022 }
  - { title: "GRPO-λ: Credit Assignment improves LLM Reasoning", arxiv: "2510.00194", year: 2025 }
  - { title: "Off-Policy Value-Based Reinforcement Learning for Large Language Models", arxiv: "2603.23355", year: 2026 }
  - { title: "Modularized Reinforcement Learning on LLMs: From MDP Creation to Exploration and Learning", arxiv: "2606.21943", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import RandomWalkExplorer from '@/components/viz/RandomWalkExplorer';

## 直觉

「MDP、回报与 Bellman 方程」那一页里，转移和 reward 都已知，价值可以直接解出来。真实的问题里两样都不知道，只能一边和环境交互一边估计。最直接的办法是蒙特卡洛：等回合结束，看实际拿到了多少回报，把价值往那个数挪一点。TD（时序差分）不等回合结束：走一步，看这一步的 reward 加上下一个状态当前估计的价值，用它当目标。目标里用了自己的估计，这叫自举。

同样的想法用在动作价值 $Q$ 上就是 SARSA（名字是一次更新用到的五个量：状态、动作、reward、下一个状态、下一个动作）和 Q-learning，两者只差目标里下一个状态的值怎么取。Q 换成神经网络就是 DQN（Deep Q-Network，深度 Q 网络），要靠经验回放和目标网络才稳得住。

<mark>蒙特卡洛等回合结束，用真实的回报，对 $V^\pi$ 无偏但方差大；TD 每步用 reward 加下一个状态的估计，方差小但有偏。λ 在两者之间插值。SARSA 学的是正在执行的策略，Q-learning 学的是贪心策略；对带噪声的估计取 max 会高估。</mark>

## 图示

<RandomWalkExplorer client:visible />

默认是 TD(0)、步长 0.1：右边主色的曲线是 100 次运行平均的 RMS 误差，两条灰线是参照。把做法切到蒙特卡洛，再把步长从 0.02 往上拖，能看到误差前期降得快、后期停在更高的地方；切到 TD(λ) 拖 λ，λ = 0 和 TD(0) 重合。左边是第 1 次运行的估计，回合拖到 1，只有 E 变了（第一个回合从右边出去，TD(0) 只更新了最后一步）。

## 推导

**TD(0)。** 走一步得到 $(s_t, r_t, s_{t+1})$，TD 误差和更新是：

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

$V(s_t) \leftarrow V(s_t) + \eta\, \delta_t$，$\eta$ 是步长（Sutton & Barto 把它写成 $\alpha$）。终止状态的 $V$ 定义成 0。蒙特卡洛的更新把 $\delta_t$ 换成 $R_t - V(s_t)$。回合内 $V$ 不变时，两者由一个恒等式连起来：

$$
R_t - V(s_t) = \sum_{k \ge 0} \gamma^k \delta_{t+k}
$$

右边每一项代入 $\delta$ 的定义，相邻的 $V$ 两两抵消，最后一步的 $V$ 是终止状态的 0。所以蒙特卡洛的误差就是以后所有 TD 误差的折扣和，TD(0) 只取了第一项。

**步长。** 步长随访问次数变小、满足 $\sum_t \eta_t = \infty$ 和 $\sum_t \eta_t^2 < \infty$ 时，表格型的 TD(0) 以概率 1 收敛到 $V^\pi$（Sutton & Barto 第 2 版 §6.2，条件是式 2.7）。图里用的是常数步长，估计最后围着真值抖，不收敛到一个点，抖动的大小随步长变大。

**λ-回报和资格迹。** λ-回报是 n 步回报的加权平均，前向看法朝它更新；后向看法每步维护迹：

$$
e(s) \leftarrow \gamma\lambda\, e(s) + \mathbb 1[s = s_t]
$$

再让所有状态做 $V(s) \leftarrow V(s) + \eta\, \delta_t\, e(s)$。离线时把每个状态攒出的 $\sum_t \delta_t\, e_t(s)$ 按访问的时刻重排，和上面的恒等式一样逐项抵消，剩下的正好是前向看法的 $\sum (R^\lambda_t - V(s_t))$，两种看法给出同一个更新量。

**Q-learning。** 把 Bellman 最优方程 $Q^*(s, a) = r(s, a) + \gamma\, \mathbb E_{s'}[\max_{a'} Q^*(s', a')]$ 里的期望换成一次采样，就得到 Q-learning 的目标：

$$
y = r + \gamma \max_{a'} Q(s', a')
$$

SARSA 把 $\max_{a'}$ 换成下一步真正做的 $a'$，是 Bellman 期望方程的一次采样，学的是行为策略的 $Q^\pi$。

<Callout type="warn">
Q-learning 不需要重要性权重，只对一步的目标成立。n 步回报、λ-回报里有行为策略选出的后续动作，用别的策略采的数据学贪心策略时要乘重要性权重，或者把迹截断。另外，Q-learning 的收敛定理是表格型的；换成神经网络以后没有这个保证，见本页的开放题。
</Callout>

## 手撕

NumPy：`mc_episode`、`td0_episode`、`td_lambda_episode` 是随机游走上的三种更新，和本页的图用同一套规则和种子（随机数是 `mulberry32.py`，和图里的逐位相同）；`lambda_returns` 是前向看法，`offline_td_lambda` 是离线的后向看法；`td_control` 在悬崖上跑 SARSA 或 Q-learning；`max_bias` 是例 6.7 上的 Q-learning 和 Double Q-learning。测试检查图里的读数、两种看法相等、悬崖上的两条路线和高估。

<AnnotatedCode src="rl-basics/td_q_learning.py" region="main" />
```

`summary`、`keyPoints`、`stats` 是纯文本（D49），`stats` 第一条的数是本页的随机游走算出来的，标「固定种子、100 次运行的平均」和「示意」。题目里的图示引用写「本页「图示」一节」，别的页面写「「标题」那一页」；对比题 `tdq-mc-td` 以「对照本页「图示」一节，」开头。记号按 E6：$R_t$ 是回报，$\eta$ 是步长（「推导」一节说一次 Sutton & Barto 写 α），$\delta_t$ 只指 TD 误差。2026 年 6 月以后的 2606.21943 只出现在 `tdq-dqn-llm` 的「**追问…」段里（E11），写了「只看了摘要」。`ILQL` 只在反引号里。新登记的 `DQN`、`SARSA` 在「直觉」里第一次出现时写了全称或名字的来历（SARSA 是一次更新用到的五个量）。「无偏」都写了对谁无偏（回报是 $V^\pi(s_t)$ 的无偏估计）。ReVal 的 2.7%、4.5% 照摘要写成百分数，并写明摘要没说是百分点还是相对的提升。`papers` 里 5 条 `url`（Sutton 1988、Watkins & Dayan 1992、Double Q-learning 2010、DQN 的 Nature 论文 2015、Sutton & Barto 第 2 版 2018）按年份放在 arXiv 的条目之间。

- [ ] **Step 9: 词表**

`src/data/glossary.ts`：

原文：

```ts
    { term: 'TD', full: 'Temporal Difference', zh: '时序差分', desc: '用下一步的估计来更新这一步的估计。TD 误差 δ_t = r_t + γV(s_{t+1}) − V(s_t)，GAE 把它按 (γλ) 的幂次加权求和得到优势。' },
```

改成：

```ts
    { term: 'TD', full: 'Temporal Difference', zh: '时序差分', desc: '用下一步的估计来更新这一步的估计。TD 误差 δ_t = r_t + γV(s_{t+1}) − V(s_t)，GAE 把它按 (γλ) 的幂次加权求和得到优势。', topic: 'td-q-learning' },
```

`src/data/glossary.ts`，列表的最后（Task 2 加的 `MDP` 后面）：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'DQN',
      full: 'Deep Q-Network',
      zh: '深度 Q 网络',
      desc: '用神经网络近似动作价值 Q，按 Q-learning 的目标做回归。经验回放把转移存起来随机抽着训练，目标网络隔一段时间才从在线网络复制一次。',
      topic: 'td-q-learning',
    },
    {
      term: 'SARSA',
      full: 'State–Action–Reward–State–Action',
      zh: 'SARSA（on-policy 的 TD 控制）',
      desc: '按 (s, a, r, s′, a′) 更新动作价值，目标 r + γQ(s′, a′) 里的 a′ 是行为策略真正选出的下一个动作，所以学的是正在执行的策略。Q-learning 把它换成 max。',
      topic: 'td-q-learning',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

- [ ] **Step 10: ppo-clip-gae 指过来**

`src/content/topics/alignment-rl/ppo-clip-gae.mdx`，「推导」一节 GAE 的那一段：

原文：

```mdx
回答的最后一个 token 之后 $V = 0$。优势是 TD 误差的加权和
```

改成：

```mdx
回答的最后一个 token 之后 $V = 0$。TD 误差、λ-回报和资格迹的来历见「TD 学习、Q-learning 与 DQN」那一页。优势是 TD 误差的加权和
```

`reviewed`、`updated` 不改（被改的已有页面都不改这两项），`related` 也不动（本页和 ppo-clip-gae 不互为 related，只在正文里指一次）。

- [ ] **Step 11: mdp-bellman 指过来，互为 related**

`src/content/topics/rl-basics/mdp-bellman.mdx`，「直觉」一节：

原文：

```mdx
都不知道时只能从采样的经验里估计。
```

改成：

```mdx
都不知道时只能从采样的经验里估计，见「TD 学习、Q-learning 与 DQN」那一页。
```

`src/content/topics/rl-basics/mdp-bellman.mdx`：

原文：

```yaml
papers:
  - { title: "Dyna,
```

改成：

```yaml
related:
  - td-q-learning
papers:
  - { title: "Dyna,
```

`tests/e2e/mdp-bellman.spec.ts`，词表那条测试的最后：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(0);
```

改成：

```ts
  await expect(page.locator('#related a[href$="rl-basics/td-q-learning/"]')).toHaveCount(1);
```

- [ ] **Step 12: README**

`README.md`，联动 key 的清单（Task 2 加的 mdp-bellman 那一条后面）：

原文：

```markdown
；mlp-backprop 的计算图节点
```

改成：

```markdown
；td-q-learning 的 `mc`、`td`、`trace`（可调图里那种做法的曲线、左边的估计和读数，对应 `td_q_learning.py` 里蒙特卡洛、TD(0) 的更新和资格迹加 1 的那一行；当前设置的曲线、估计和第一行读数跟着做法换 key）；mlp-backprop 的计算图节点
```

`README.md`，现有的解法（Task 2 加的 `rl-basics/mdp_bellman.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`rl-basics/mulberry32.py`（带种子的伪随机数，和 `src/lib/mulberry32.ts` 逐位相同，纯 Python；测试锁种子 1 和 2026 的前几个数）、`rl-basics/td_q_learning.py`（随机游走上常数步长的蒙特卡洛、TD(0)、在线的 TD(λ)，λ-回报和离线的后向看法，悬崖上的 SARSA 和 Q-learning，例 6.7 上的 Q-learning 和 Double Q-learning，NumPy；测试检查第一个回合上三种更新的手算结果、td-q-learning 的图的读数、λ = 0 的 TD(λ) 等于 TD(0)、λ-回报的两端、离线时前向和后向的更新量相等、悬崖上的两条贪心路线和在线的 reward、两个噪声估计的 max 约 σ/√π，以及 Q-learning 往左的比例远高于 Double Q-learning）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 13: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/td-q-learning.spec.ts tests/e2e/mdp-bellman.spec.ts tests/e2e/ppo-clip-gae.spec.ts`
Expected：`79 page(s) built`（多了本页）；`44 passed`（本页 16、mdp-bellman 16、ppo-clip-gae 12）。

- [ ] **Step 14: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  101 passed (101)`、`Tests  814 passed (814)`；pytest `578 passed`；`79 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`578 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1073 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 106、对比 64、计算 59、开放 67、手撕 53，共 349 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文" src/content/topics/rl-basics solutions/rl-basics`
Expected：没有输出。

不写的缩写（`DQN`、`SARSA` 这个任务登记了，`UCB` 到 Task 6 才登记；Double DQN 写全称，不写 `DDQN`）：

```bash
P="PG|IS|MC|ESS|OOD|EOS|NPG|PMD|CPI|GPI|DP|MLE|BC|POMDP|CG|MAB|PDL|DDQN|UCB|UCB1|PI|VI|II|III|IV"
grep -nwE "$P" src/content/topics/rl-basics/td-q-learning.mdx solutions/rl-basics/td_q_learning.py solutions/rl-basics/test_td_q_learning.py solutions/rl-basics/mulberry32.py solutions/rl-basics/test_mulberry32.py tests/e2e/td-q-learning.spec.ts | grep -v "{ title:"
git diff -U0 -- src/content/topics/alignment-rl/ppo-clip-gae.mdx src/content/topics/rl-basics/mdp-bellman.mdx src/data/glossary.ts README.md tests/e2e/mdp-bellman.spec.ts | grep "^+" | grep -wE "$P"
```

Expected：两条都没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-basics/td-q-learning.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`td-q-learning.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 只有 `tdq-dqn-llm` 的追问里的 2606.21943（人工看一遍）。

- [ ] **Step 15: 量表格、公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s node .superpowers/sdd/tools/measure.mjs rl-basics/td-q-learning/; done`
Expected：两种配色都是 `[1280 …] tables=[] displays=6 cut=0 minDisplaySlack=416 pageOverflow=0` 和 `[390 …] pageOverflow=0 scrollingDisplays=0`（本页没有表格）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs rl-basics/td-q-learning/ rl-basics/mdp-bellman/ alignment-rl/ppo-clip-gae/`
Expected：`[1280]` 行：本页和 mdp-bellman 都是 `scrollingPre=[] scrollingAc=[]`；ppo-clip-gae 是 `scrollingPre=[] scrollingAc=[{"i":0,"over":136}]`，是旧页原来就有的 AnnotatedCode 滚动（D62 的全站清单，本任务只改这一页的一句话）。390 下本页 `scrollingAc=[{"i":0,"over":287}]`（手撕代码在自己的框里横向滚动，和别的页面一样）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s node .superpowers/sdd/tools/measure.mjs rl-basics/mdp-bellman/; done`
Expected：和 Task 2 一样（`minDisplaySlack=426`，390 下 `scrollingDisplays=0`），加的半句不碰公式。ppo-clip-gae 加的一句在公式之间的正文里，那一页的公式和代码块的读数和改之前一样（390 下本来就有两个横向滚动的公式，不是这个任务引入的）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 16: 人工看一遍**

1280 和 390、浅色和深色各看一遍：默认是 TD(0)、$\eta = 0.1$、第 100 回合；左边真值是灰色虚线，第 1 次运行的 5 个估计是主色的点和线；右边当前设置是粗的主色曲线，两条参照是灰色的虚线（蒙特卡洛）和实线（TD(0)），当前设置和 TD(0) 参照重合；图例三项之间留着空，不压字。切到蒙特卡洛、步长拉到 0.1，曲线停在 0.2 附近；回合拉到 0，估计全是 0.50、曲线只剩起点。390 下读数会折行，图里的字按 viewBox 缩放。正文的 6 个公式在 390 下都不横向滚动。

- [ ] **Step 17: 提交**

```bash
git add solutions/rl-basics/mulberry32.py solutions/rl-basics/test_mulberry32.py solutions/rl-basics/td_q_learning.py solutions/rl-basics/test_td_q_learning.py src/content/topics/rl-basics/td-q-learning.mdx tests/e2e/td-q-learning.spec.ts src/data/glossary.ts src/content/topics/alignment-rl/ppo-clip-gae.mdx src/content/topics/rl-basics/mdp-bellman.mdx tests/e2e/mdp-bellman.spec.ts README.md
git commit -m "feat: td-q-learning topic, the second page of the rl-basics module, with Monte Carlo against TD(0) (targets, bias and variance, certainty equivalence, the step size on the figure), n-step and λ-returns, the forward and backward views of TD(λ) and when they agree, SARSA against Q-learning on the cliff walk (−17 against −13 greedy, −32.6 against −53.2 online at ε = 0.1), maximization bias (σ/√π for two zero-valued estimates, 0.539 against 0.134 left with Double Q-learning), DQN's replay and target network, Double DQN and the deadly triad, why LLM RL is mostly policy-gradient and the value-based exceptions, and Monte Carlo, TD(0), TD(λ), SARSA, Q-learning and Double Q-learning in NumPy with the mulberry32 twin, tests and E2E; register DQN and SARSA; the TD glossary entry points here; ppo-clip-gae and mdp-bellman point here; related mdp-bellman both ways"
```

---

### Task 5: exploration-bandits 的可交互图（`BanditExplorer`）

**推荐模型：** standard（随机数的取法要和 Task 6 的 Python 逐步一致：先选手臂、再决定 reward，Thompson sampling 按编号抽）

**Files:**
- Create: `src/lib/exploration-bandits.ts`、`src/components/viz/BanditExplorer.tsx`、`tests/unit/exploration-bandits.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `bdx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：Task 3 的 `mulberry32(seed)`（`src/lib/mulberry32.ts`）；`Explorable`（`label`、`params: ParamDef[]`、`children(values)`）、`Board`。
- Produces：
  - `src/lib/exploration-bandits.ts`：`BD_MEANS`（`[0.1, 0.3, 0.5, 0.7, 0.9]`）、`BD_K`（5）、`BD_BEST`（0.9）、`BD_RUNS`（50）、`BD_T`（5000）、`BD_HORIZONS`（`[100, 200, 500, 1000, 2000, 5000]`）、`BD_STRATEGIES`（`['eps', 'ucb', 'ts']`，类型 `BdStrategy`）、`BD_LABEL`（ε-greedy、UCB、Thompson sampling）、`BD_REF`（`{ eps: 0.1, ucb: 1 }`）、`BD_INIT_PARAMS`（`{ strategy: 1, eps: 2, c: 10, horizon: 5 }`，滑块的档位）；`bdNormal`、`bdGamma(rng, a)`、`bdBeta(rng, a, b)`、`bdArgmax`（并列取编号小的）、`bdChoose(strategy, param, t, N, S, rng)`（t 从 1 数）、`bdRun(strategy, param, seed, T = 5000)`（`{ regret, pulls }`：第 0 到 T 步的累计伪 regret、横轴各档步数时每只手臂拉过的次数）、`bdSim(strategy, param = 0)`（`{ regret, pulls, first }`：种子 1 到 50 的平均和第 1 次运行第 5000 步的 regret，按参数缓存）、`bdAuerBound(T)`、`bdKl`、`bdLaiRobbins()`；几何 `BD`（`W` 320、`H` 206、`Y0` 150、`Y1` 24、左面板 `X0` 40 到 `X1` 186、横条 `BX` 236、`BW` 46、`BAR_H` 14、`BAR_GAP` 10、图例 `LEGEND_Y1` 184、`LEGEND_Y2` 198、`LEGEND_X1` 16、`LEGEND_X2` 112）、`bdNiceMax`、`bdX(t, horizon)`、`bdY(r, yMax)`、`bdBarY(i)`、`bdPath(regret, horizon, yMax)`、`bdFmt`（一位小数）、`bdPct`（百分数，一位小数）。
  - `src/components/viz/BanditExplorer.tsx`：默认导出 `BanditExplorer()`（页面里 `client:visible`），具名导出 `BanditPlot({ strategy, eps, c, horizon })`、`bdSetting(strategy, eps, c)`。`div.bdx[data-strategy]`；左边 `g.bdx__ref.bdx__ref--eps[data-hl="eps"]`、`g.bdx__ref.bdx__ref--ucb[data-hl="ucb"]`、`g.bdx__ref.bdx__ref--ts[data-hl="ts"]`、`g.bdx__sel[data-hl=策略]`（各有 `path.bdx__hit` 和 `path.bdx__curve`，当前设置另有一个 `circle.bdx__dot`）；右边 `g.bdx__bars[data-hl=策略]`，5 个 `g[data-arm]`，各有标签、`rect.bdx__bar`（最好的手臂另加 `bdx__bar--best`）和 `text.bdx__share`；`g.bdx__legend`；读数 `div.bdx__read`：`p.bdx__row[data-hl=策略]`（`b[data-v="regret"]`）、`p.bdx__row[data-hl="eps"]`（`eps`）、`p.bdx__row[data-hl="ucb"]`（`ucb`）、`p.bdx__row[data-hl="ts"]`（`ts`）、`b[data-v="best"]`、`b[data-v="auer"]`。四个滑块：`策略`、`ε（只对 ε-greedy）`、`c（只对 UCB）`、`步数`。
  - 联动 key：`eps`、`ucb`、`ts`。Task 6 的 `exploration_bandits.py` 用同样的三个 key（随机探索的一行、算置信上界的一行、从后验抽样的一行）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/exploration-bandits.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { BanditPlot, bdSetting } from '../../src/components/viz/BanditExplorer';
import { mulberry32 } from '../../src/lib/mulberry32';
import {
  BD,
  BD_HORIZONS,
  BD_INIT_PARAMS,
  BD_MEANS,
  bdArgmax,
  bdAuerBound,
  bdBarY,
  bdBeta,
  bdChoose,
  bdGamma,
  bdLaiRobbins,
  bdNiceMax,
  bdPath,
  bdRun,
  bdSim,
  bdX,
  bdY,
} from '../../src/lib/exploration-bandits';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const at = (s: { regret: number[] }) => BD_HORIZONS.map((h) => s.regret[h].toFixed(1));
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

describe('the bandit', () => {
  it('argmax breaks ties at the lowest index, and UCB pulls each arm once before using the bonus', () => {
    expect(bdArgmax([0, 0, 0, 0, 0])).toBe(0);
    expect(bdArgmax([0.1, 0.3, 0.3, 0.2, 0])).toBe(1);
    const N = [0, 0, 0, 0, 0];
    const S = [0, 0, 0, 0, 0];
    const rng = mulberry32(1);
    for (let t = 1; t <= 5; t++) {
      expect(bdChoose('ucb', 1, t, N, S, rng)).toBe(t - 1);
      N[t - 1] = 1;
    }
    // 第 6 步：每只都拉过一次，S 是 [1, 0, 0, 0, 0] 时拉第 0 只（bonus 都一样）
    S[0] = 1;
    expect(bdChoose('ucb', 1, 6, N, S, rng)).toBe(0);
  });

  it('greedy from estimates of 0 never leaves the first arm, so ε = 0 loses 0.8 every step in every run', () => {
    const s = bdSim('eps', 0);
    expect(s.regret[5000]).toBeCloseTo(4000, 6);
    expect(s.pulls[5000]).toEqual([5000, 0, 0, 0, 0]);
  });

  it('the Gamma and Beta samples have the right mean and variance', () => {
    const rng = mulberry32(2026);
    const g = Array.from({ length: 20000 }, () => bdGamma(rng, 3));
    expect(mean(g)).toBeCloseTo(3, 1);
    const b = Array.from({ length: 20000 }, () => bdBeta(rng, 2, 5));
    const m = mean(b);
    expect(Math.abs(m - 2 / 7)).toBeLessThan(0.005);
    expect(Math.abs(mean(b.map((x) => (x - m) ** 2)) - 10 / (49 * 8))).toBeLessThan(0.0015);
    const u = Array.from({ length: 20000 }, () => bdBeta(rng, 1, 1));
    expect(Math.abs(mean(u) - 0.5)).toBeLessThan(0.01);
  });

  it('the curves of the figure, averaged over 50 fixed-seed runs, and the first run', () => {
    expect(at(bdSim('eps', 0.1))).toEqual(['24.1', '30.3', '43.7', '63.2', '104.1', '222.7']);
    expect(at(bdSim('ucb', 1))).toEqual(['20.5', '32.6', '52.6', '71.5', '92.9', '122.9']);
    expect(at(bdSim('ts'))).toEqual(['9.0', '10.7', '12.9', '14.5', '16.1', '18.3']);
    expect(bdSim('eps', 0.1).first.toFixed(1)).toBe('283.4');
    expect(bdSim('ucb', 1).first.toFixed(1)).toBe('146.6');
    expect(bdSim('ts').first.toFixed(1)).toBe('17.6');
    expect(bdSim('ts').pulls[5000][4] / 5000).toBeCloseTo(0.9889, 4);
    expect(bdSim('ucb', 1).pulls[5000][4] / 5000).toBeCloseTo(0.9229, 4);
    expect(bdSim('eps', 0.1).pulls[5000][4] / 5000).toBeCloseTo(0.9083, 4);
  });

  it('regret only grows, by 0.9 − μ of the arm pulled', () => {
    const run = bdRun('ts', 0, 3, 500);
    const gaps = BD_MEANS.map((m) => +(0.9 - m).toFixed(10));
    expect(run.regret[0]).toBe(0);
    for (let t = 1; t <= 500; t++) expect(gaps).toContain(+(run.regret[t] - run.regret[t - 1]).toFixed(10));
  });

  it('a smaller ε is slower at first and loses less later; c trades the same way, and c = 0 can lock onto a bad arm', () => {
    const e05 = bdSim('eps', 0.05).regret;
    const e10 = bdSim('eps', 0.1).regret;
    expect(e05[100]).toBeGreaterThan(e10[100]);
    expect(e05[5000]).toBeLessThan(e10[5000]);
    expect(e10[5000]).toBeLessThan(bdSim('eps', 0.2).regret[5000]);
    expect(bdSim('eps', 0.2).regret[5000]).toBeLessThan(bdSim('eps', 0.3).regret[5000]);
    expect(bdSim('ucb', 0.5).regret[5000].toFixed(1)).toBe('35.8');
    expect(bdSim('ucb', 2).regret[5000].toFixed(1)).toBe('356.6');
    // c = 0：每只拉一次后只看样本均值。第 1 次运行的第一轮只有 μ = 0.3 那只得了 1，之后一直拉它
    const g = bdRun('ucb', 0, 1);
    expect(g.pulls[5000]).toEqual([1, 4996, 1, 1, 1]);
    expect(g.regret[5000].toFixed(1)).toBe('2999.0');
    expect(bdSim('ucb', 0).regret[5000].toFixed(1)).toBe('123.3');
  });

  it('UCB1 stays far under the bound of Auer et al., and Thompson sampling under the Lai–Robbins rate at this T', () => {
    expect(bdAuerBound(100).toFixed(1)).toBe('392.3');
    expect(bdAuerBound(5000).toFixed(1)).toBe('718.3');
    expect(bdLaiRobbins().toFixed(3)).toBe('3.121');
    expect(bdSim('ucb', 1).regret[5000]).toBeLessThan(bdAuerBound(5000) / 5);
    // 下界是 T → ∞ 时的，有限的 T 上 Thompson sampling 可以低于 3.121 ln T
    expect(bdSim('ts').regret[5000]).toBeLessThan(bdLaiRobbins() * Math.log(5000));
  });
});

describe('BanditPlot', () => {
  const init = { strategy: 'ucb' as const, eps: 0.1, c: 1, horizon: 5000 };

  it('starts at UCB with c = 1 over 5000 steps, with the three references and the bound', () => {
    expect(BD_INIT_PARAMS).toEqual({ strategy: 1, eps: 2, c: 10, horizon: 5 });
    const html = renderToStaticMarkup(<BanditPlot {...init} />);
    expect(html).toContain('当前（UCB，c = 1）前 5000 步的累计 regret：');
    expect(html).toContain('<b data-v="regret">122.9</b>');
    expect(html).toContain('ε-greedy 参照（ε = 0.1）：<b data-v="eps">222.7</b>');
    expect(html).toContain('UCB 参照（c = 1）：<b data-v="ucb">122.9</b>');
    expect(html).toContain('Thompson sampling 参照：<b data-v="ts">18.3</b>');
    expect(html).toContain('<b data-v="best">92.3%</b>');
    expect(html).toContain('<b data-v="auer">718.3</b>');
    expect(count(html, /class="bdx__bar( bdx__bar--best)?"/g)).toBe(5);
    expect(count(html, /bdx__bar--best/g)).toBe(1);
    expect(count(html, /class="bdx__ref bdx__ref--/g)).toBe(3);
    expect(html).toContain('>当前设置</text>');
    expect(html).toContain('>ε-greedy，ε = 0.1</text>');
    expect(html).toContain('>UCB，c = 1</text>');
    expect(html).toContain('>Thompson sampling</text>');
    // 纵轴取到 500：四条曲线里最高的是 ε-greedy 的 222.7
    expect(html).toContain(`d="${bdPath(bdSim('ts').regret, 5000, 500)}"`);
    expect(html).toContain('>250</text>');
    expect(html).not.toContain('<!-- -->');
  });

  it('the linked keys follow the strategy: the current curve, the bars and the first row', () => {
    for (const strategy of ['eps', 'ucb', 'ts'] as const) {
      const html = renderToStaticMarkup(<BanditPlot {...init} strategy={strategy} />);
      expect(count(html, new RegExp(`data-hl="${strategy}"`, 'g')), strategy).toBe(5);
      expect(count(html, /data-hl="(eps|ucb|ts)"/g), strategy).toBe(9);
    }
  });

  it('the setting names its parameter; the readouts and the axis follow the horizon', () => {
    expect(bdSetting('eps', 0.05, 1)).toBe('ε-greedy，ε = 0.05');
    expect(bdSetting('ucb', 0.1, 0.5)).toBe('UCB，c = 0.5');
    expect(bdSetting('ts', 0.1, 1)).toBe('Thompson sampling');
    const html = renderToStaticMarkup(<BanditPlot strategy="ts" eps={0.1} c={1} horizon={100} />);
    expect(html).toContain('当前（Thompson sampling）前 100 步的累计 regret：<b data-v="regret">9.0</b>');
    expect(html).toContain('<b data-v="eps">24.1</b>');
    expect(html).toContain('<b data-v="best">75.4%</b>');
    expect(html).toContain('<b data-v="auer">392.3</b>');
    expect(html).toContain('>50</text>');
    expect(html).toContain('>100</text>');
    const eps = renderToStaticMarkup(<BanditPlot strategy="eps" eps={0.05} c={1} horizon={5000} />);
    expect(eps).toContain('当前（ε-greedy，ε = 0.05）前 5000 步的累计 regret：<b data-v="regret">165.1</b>');
    expect(eps).toContain('<b data-v="best">92.5%</b>');
  });

  it('the axes fit the board: y rounds up to 1, 2 or 5 times a power of ten, the bars and their labels stay inside', () => {
    expect([222.7, 122.9, 18.3, 4000, 1, 0].map(bdNiceMax)).toEqual([500, 200, 20, 5000, 1, 1]);
    expect(bdX(0, 500)).toBe(BD.X0);
    expect(bdX(500, 500)).toBe(BD.X1);
    expect(bdY(0, 200)).toBe(BD.Y0);
    expect(bdY(200, 200)).toBe(BD.Y1);
    const d = bdPath(bdSim('ucb', 1).regret, 500, 100);
    expect(d.startsWith(`M${BD.X0} ${BD.Y0}`)).toBe(true);
    expect(d.split(' L').pop()!.startsWith(`${BD.X1} `)).toBe(true);
    expect(d.split(' L').length).toBeLessThanOrEqual(202);
    expect(bdBarY(4)).toBeGreaterThanOrEqual(BD.Y1);
    expect(bdBarY(0) + BD.BAR_H).toBeLessThanOrEqual(BD.Y0);
    expect(BD.BX + BD.BW + 3 + 32).toBeLessThanOrEqual(BD.W - 1); // 「100.0%」约 32 宽
    expect(BD.LEGEND_Y2 + 6).toBeLessThanOrEqual(BD.H);
  });
});
```

曲线的读数（ε-greedy 第 5000 步 222.7、UCB 122.9、Thompson sampling 18.3，第 1 次运行 283.4、146.6、17.6 等）是计划作者按这套规则算的（Design decision 5），Task 6 的 pytest 锁第 1 次运行和 ε-greedy、UCB 的平均。$\varepsilon = 0$ 的 4000 能手算：估计从 0 开始、并列取编号小的，第一步拉第 0 只（μ = 0.1），得 1 时它的样本均值是 1、比别的都大，得 0 时大家并列、还是它，所以 5000 步都拉它，每步少拿 0.8。$c = 0$ 的第 1 次运行：每只拉一次时只有 μ = 0.3 那只得了 1，之后它的样本均值一直大于 0、别的都是 0，所以剩下的 4995 步都拉它（一共 4996 次，regret 2999）。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/exploration-bandits.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/BanditExplorer'`。

- [ ] **Step 3: 老虎机、三种策略和几何**

新建 `src/lib/exploration-bandits.ts`：

```ts
/**
 * exploration-bandits「图示」：5 只伯努利手臂，拉一次以概率 μ_a 得 1、否则得 0，μ = 0.1、0.3、0.5、0.7、0.9，最好的是最后一只。
 * 三种策略：
 * - ε-greedy：以概率 ε 均匀乱拉一只，否则拉样本均值最大的（没拉过的算 0，并列取编号小的）；
 * - UCB：前 5 步每只拉一次，之后拉 μ̂_a + c √(2 ln n / N_a) 最大的，n 是已经拉过的总次数（c = 1 就是 Auer 等的 UCB1）；
 * - Thompson sampling：每只手臂的成功率先验是 Beta(1, 1)，每步从各自的后验 Beta(1 + 成功, 1 + 失败) 里抽一个数，拉最大的。
 * regret 是伪 regret：每一步加上 0.9 − μ_a。第 r 次运行（r 从 0 数）用种子 r + 1，共 50 次，每次 5000 步。
 * 和 solutions/rl-basics/exploration_bandits.py 一一对应：同样的随机数（mulberry32）按同样的顺序取。
 */
import { mulberry32 } from './mulberry32';

export const BD_MEANS = [0.1, 0.3, 0.5, 0.7, 0.9] as const;
export const BD_K = BD_MEANS.length;
export const BD_BEST = 0.9;
export const BD_RUNS = 50;
export const BD_T = 5000;
/** 横轴能缩放到的步数 */
export const BD_HORIZONS = [100, 200, 500, 1000, 2000, 5000] as const;
export const BD_STRATEGIES = ['eps', 'ucb', 'ts'] as const;
export type BdStrategy = (typeof BD_STRATEGIES)[number];
export const BD_LABEL: Record<BdStrategy, string> = { eps: 'ε-greedy', ucb: 'UCB', ts: 'Thompson sampling' };
/** 三条参照：ε-greedy 的 ε = 0.1、UCB1（c = 1）、Thompson sampling */
export const BD_REF = { eps: 0.1, ucb: 1 } as const;
/** 滑块的初始档位：策略 UCB、ε 第 2 档（0.1）、c 第 10 档（1）、横轴 5000 步 */
export const BD_INIT_PARAMS = { strategy: 1, eps: 2, c: 10, horizon: 5 } as const;

/** 标准正态（Box–Muller，用 1 − u 避开 log 0） */
export function bdNormal(rng: () => number): number {
  const u1 = rng();
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2);
}

/** Gamma(a, 1)，a ≥ 1（Marsaglia–Tsang：正态的立方变换加一次接受–拒绝） */
export function bdGamma(rng: () => number, a: number): number {
  const d = a - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    const x = bdNormal(rng);
    let v = 1 + c * x;
    if (v <= 0) continue;
    v = v * v * v;
    const u = rng();
    if (u < 1 - 0.0331 * x ** 4) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

/** Beta(a, b) = X / (X + Y)，X ~ Gamma(a)、Y ~ Gamma(b) */
export function bdBeta(rng: () => number, a: number, b: number): number {
  const x = bdGamma(rng, a);
  const y = bdGamma(rng, b);
  return x / (x + y);
}

/** 最大的下标，并列取编号小的 */
export function bdArgmax(xs: number[]): number {
  let b = 0;
  for (let i = 1; i < xs.length; i++) if (xs[i] > xs[b]) b = i;
  return b;
}

/** 第 t 步（从 1 数）选哪只手臂；N 是各手臂拉过的次数，S 是得 1 的次数 */
export function bdChoose(strategy: BdStrategy, param: number, t: number, N: number[], S: number[], rng: () => number): number {
  if (strategy === 'eps') {
    if (rng() < param) return Math.floor(rng() * BD_K);
    return bdArgmax(N.map((n, i) => (n > 0 ? S[i] / n : 0)));
  }
  if (strategy === 'ucb') {
    if (t <= BD_K) return t - 1;
    return bdArgmax(N.map((n, i) => S[i] / n + param * Math.sqrt((2 * Math.log(t - 1)) / n)));
  }
  return bdArgmax(N.map((n, i) => bdBeta(rng, 1 + S[i], 1 + n - S[i])));
}

export interface BdRun {
  /** 第 0 到 5000 步的累计伪 regret */
  regret: Float64Array;
  /** 横轴各档步数时每只手臂拉过的次数 */
  pulls: Record<number, number[]>;
}

/** 一次运行：先选手臂，再用下一个随机数决定得 1 还是 0 */
export function bdRun(strategy: BdStrategy, param: number, seed: number, T: number = BD_T): BdRun {
  const rng = mulberry32(seed);
  const N = new Array<number>(BD_K).fill(0);
  const S = new Array<number>(BD_K).fill(0);
  const regret = new Float64Array(T + 1);
  const pulls: Record<number, number[]> = {};
  let total = 0;
  for (let t = 1; t <= T; t++) {
    const a = bdChoose(strategy, param, t, N, S, rng);
    const x = rng() < BD_MEANS[a] ? 1 : 0;
    N[a] += 1;
    S[a] += x;
    total += BD_BEST - BD_MEANS[a];
    regret[t] = total;
    if ((BD_HORIZONS as readonly number[]).includes(t)) pulls[t] = [...N];
  }
  return { regret, pulls };
}

export interface BdSim {
  /** 50 次运行平均的累计 regret，第 0 到 5000 步 */
  regret: number[];
  /** 横轴各档步数时每只手臂平均拉过的次数 */
  pulls: Record<number, number[]>;
  /** 第 1 次运行（种子 1）第 5000 步的累计 regret */
  first: number;
}

const cache = new Map<string, BdSim>();

/** 一种策略、一个参数（ε 或 c；Thompson sampling 没有参数）下的 50 次运行 */
export function bdSim(strategy: BdStrategy, param = 0): BdSim {
  const key = `${strategy} ${strategy === 'ts' ? '' : param}`;
  const hit = cache.get(key);
  if (hit) return hit;
  const regret = new Array<number>(BD_T + 1).fill(0);
  const pulls: Record<number, number[]> = Object.fromEntries(BD_HORIZONS.map((h) => [h, new Array<number>(BD_K).fill(0)]));
  let first = 0;
  for (let r = 0; r < BD_RUNS; r++) {
    const run = bdRun(strategy, param, r + 1);
    for (let t = 0; t <= BD_T; t++) regret[t] += run.regret[t];
    for (const h of BD_HORIZONS) run.pulls[h].forEach((n, i) => (pulls[h][i] += n));
    if (r === 0) first = run.regret[BD_T];
  }
  const out = {
    regret: regret.map((x) => x / BD_RUNS),
    pulls: Object.fromEntries(BD_HORIZONS.map((h) => [h, pulls[h].map((n) => n / BD_RUNS)])),
    first,
  };
  cache.set(key, out);
  return out;
}

/** Auer 等 2002 定理 1 给 UCB1 的上界：8 Σ ln T / Δ_i + (1 + π²/3) Σ Δ_i，求和跑遍不是最好的手臂 */
export function bdAuerBound(T: number): number {
  const gaps = BD_MEANS.filter((m) => m < BD_BEST).map((m) => BD_BEST - m);
  return 8 * gaps.reduce((s, d) => s + Math.log(T) / d, 0) + (1 + Math.PI ** 2 / 3) * gaps.reduce((s, d) => s + d, 0);
}

/** 伯努利分布之间的 KL：KL(p ‖ q) */
export const bdKl = (p: number, q: number): number => p * Math.log(p / q) + (1 - p) * Math.log((1 - p) / (1 - q));

/** Lai–Robbins 下界里 ln T 前面的常数：Σ Δ_i / KL(μ_i ‖ μ*) */
export function bdLaiRobbins(): number {
  return BD_MEANS.filter((m) => m < BD_BEST).reduce((s, m) => s + (BD_BEST - m) / bdKl(m, BD_BEST), 0);
}

/** 几何（viewBox 320 × 206）：左边是累计 regret 的曲线，右边是每只手臂被拉的比例，最下面两行是图例 */
export const BD = {
  W: 320,
  H: 206,
  Y0: 150,
  Y1: 24,
  /** 左面板：横轴从第 0 步到所选的步数 */
  X0: 40,
  X1: 186,
  /** 右面板：5 根横条从 BX 开始，比例 1 对应 BW；最上面是 μ = 0.9 */
  BX: 236,
  BW: 46,
  BAR_H: 14,
  BAR_GAP: 10,
  /** 图例两行，每行两项，第二项从 LEGEND_X2 开始 */
  LEGEND_Y1: 184,
  LEGEND_Y2: 198,
  LEGEND_X1: 16,
  LEGEND_X2: 112,
} as const;

/** 纵轴的上限：向上取到 1、2、5 乘 10 的幂 */
export function bdNiceMax(x: number): number {
  if (x <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(x));
  for (const m of [1, 2, 5, 10]) if (m * p >= x) return m * p;
  return 10 * p;
}

export const bdX = (t: number, horizon: number): number => BD.X0 + ((BD.X1 - BD.X0) * t) / horizon;
export const bdY = (r: number, yMax: number): number => BD.Y0 - ((BD.Y0 - BD.Y1) * Math.min(r, yMax)) / yMax;
export const bdBarY = (i: number): number => BD.Y1 + 8 + (BD_K - 1 - i) * (BD.BAR_H + BD.BAR_GAP);

const r2 = (x: number) => Math.round(x * 100) / 100;

/** 曲线的 path：第 0 到 horizon 步，最多取 200 个点 */
export function bdPath(regret: number[], horizon: number, yMax: number): string {
  const step = Math.max(1, Math.round(horizon / 200));
  const pts: string[] = [];
  for (let t = 0; t <= horizon; t += step) pts.push(`${pts.length === 0 ? 'M' : 'L'}${r2(bdX(t, horizon))} ${r2(bdY(regret[t], yMax))}`);
  if ((horizon / step) % 1 !== 0) pts.push(`L${r2(bdX(horizon, horizon))} ${r2(bdY(regret[horizon], yMax))}`);
  return pts.join(' ');
}

export const bdFmt = (x: number): string => x.toFixed(1);
/** 比例写成百分数，一位小数 */
export const bdPct = (x: number): string => `${(x * 100).toFixed(1)}%`;
```

每一步先选手臂（ε-greedy 用一个数决定探不探索、探索时再用一个数选手臂；Thompson sampling 按编号依次给 5 只手臂抽 Beta），再用下一个数决定得 1 还是 0。Task 6 的 Python 按同样的顺序取数，种子 1 的第一次运行逐步一致。

- [ ] **Step 4: 组件**

新建 `src/components/viz/BanditExplorer.tsx`：

```tsx
import {
  BD,
  BD_BEST,
  BD_HORIZONS,
  BD_INIT_PARAMS,
  BD_K,
  BD_LABEL,
  BD_MEANS,
  BD_REF,
  BD_RUNS,
  BD_STRATEGIES,
  bdAuerBound,
  bdBarY,
  bdFmt,
  bdNiceMax,
  bdPath,
  bdPct,
  bdSim,
  bdX,
  bdY,
  type BdStrategy,
} from '../../lib/exploration-bandits';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  strategy: BdStrategy;
  eps: number;
  c: number;
  horizon: number;
}

/** 当前设置的名字：ε-greedy 带上 ε，UCB 带上 c */
export function bdSetting(strategy: BdStrategy, eps: number, c: number): string {
  if (strategy === 'eps') return `${BD_LABEL.eps}，ε = ${eps}`;
  if (strategy === 'ucb') return `${BD_LABEL.ucb}，c = ${c}`;
  return BD_LABEL.ts;
}

/** 三条参照：图例里的名字、读数那一行的开头 */
const REFS = [
  { key: 'eps', name: `${BD_LABEL.eps}，ε = ${BD_REF.eps}`, row: `${BD_LABEL.eps} 参照（ε = ${BD_REF.eps}）：`, sim: () => bdSim('eps', BD_REF.eps) },
  { key: 'ucb', name: `${BD_LABEL.ucb}，c = ${BD_REF.ucb}`, row: `${BD_LABEL.ucb} 参照（c = ${BD_REF.ucb}）：`, sim: () => bdSim('ucb', BD_REF.ucb) },
  { key: 'ts', name: BD_LABEL.ts, row: `${BD_LABEL.ts} 参照：`, sim: () => bdSim('ts') },
] as const;

/**
 * 左边是前 horizon 步的累计 regret（50 次运行的平均）：主色是当前设置，灰色的虚线、实线和点线是三条参照，
 * ε-greedy（ε = 0.1）、UCB（c = 1）和 Thompson sampling。右边是当前设置到第 horizon 步时平均每只手臂被拉的比例。
 * 联动 key 按策略：eps（ε-greedy 的曲线和读数 ↔ exploration_bandits.py 里随机探索的一行）、ucb（UCB 的 ↔ 算置信上界的一行）、
 * ts（Thompson sampling 的 ↔ 从后验里抽样的一行）。当前设置的曲线、横条和读数那一行跟着策略换 key。
 */
export function BanditPlot({ strategy, eps, c, horizon }: Props) {
  const cur = bdSim(strategy, strategy === 'eps' ? eps : strategy === 'ucb' ? c : 0);
  const refs = REFS.map((r) => ({ ...r, s: r.sim() }));
  const yMax = bdNiceMax(Math.max(cur.regret[horizon], ...refs.map((r) => r.s.regret[horizon])));
  const share = cur.pulls[horizon].map((n) => n / horizon);
  const setting = bdSetting(strategy, eps, c);
  return (
    <div className="bdx" data-strategy={strategy}>
      <Board width={BD.W} height={BD.H} label={`5 只手臂的伯努利老虎机，${setting}：前 ${horizon} 步的累计 regret ${bdFmt(cur.regret[horizon])}（${BD_RUNS} 次运行的平均）`}>
        <text className="bdx__title" x={BD.X0 - 30} y={12}>
          {`累计 regret（${BD_RUNS} 次运行的平均）`}
        </text>
        <text className="bdx__title" x={BD.BX - 22} y={12}>
          拉各只手臂的比例
        </text>
        {[0, yMax / 2, yMax].map((t) => (
          <g key={`y${t}`}>
            <line className="bdx__grid" x1={BD.X0} y1={bdY(t, yMax)} x2={BD.X1} y2={bdY(t, yMax)} />
            <text className="bdx__tick" x={BD.X0 - 4} y={bdY(t, yMax) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        {[0, horizon / 2, horizon].map((t) => (
          <text key={`x${t}`} className="bdx__tick" x={bdX(t, horizon)} y={BD.Y0 + 12} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="bdx__tick" x={BD.X1} y={BD.Y0 + 23} textAnchor="end">
          步
        </text>
        <line className="bdx__axis" x1={BD.X0} y1={BD.Y0} x2={BD.X1} y2={BD.Y0} />
        {refs.map((r) => (
          <g key={r.key} className={`bdx__ref bdx__ref--${r.key}`} data-hl={r.key}>
            <path className="bdx__hit" d={bdPath(r.s.regret, horizon, yMax)} />
            <path className="bdx__curve" d={bdPath(r.s.regret, horizon, yMax)} />
          </g>
        ))}
        <g className="bdx__sel" data-hl={strategy}>
          <path className="bdx__hit" d={bdPath(cur.regret, horizon, yMax)} />
          <path className="bdx__curve" d={bdPath(cur.regret, horizon, yMax)} />
          <circle className="bdx__dot" cx={bdX(horizon, horizon)} cy={bdY(cur.regret[horizon], yMax)} r={3} />
        </g>
        <g className="bdx__bars" data-hl={strategy}>
          {BD_MEANS.map((m, i) => (
            <g key={m} data-arm={i}>
              <text className="bdx__tick" x={BD.BX - 4} y={bdBarY(i) + BD.BAR_H / 2 + 3} textAnchor="end">
                {`μ = ${m}`}
              </text>
              <rect className={m === BD_BEST ? 'bdx__bar bdx__bar--best' : 'bdx__bar'} x={BD.BX} y={bdBarY(i)} width={BD.BW * share[i]} height={BD.BAR_H} />
              <text className="bdx__share" x={BD.BX + BD.BW * share[i] + 3} y={bdBarY(i) + BD.BAR_H / 2 + 3}>
                {bdPct(share[i])}
              </text>
            </g>
          ))}
        </g>
        <g className="bdx__legend">
          <line className="bdx__key bdx__key--sel" x1={BD.LEGEND_X1} y1={BD.LEGEND_Y1} x2={BD.LEGEND_X1 + 14} y2={BD.LEGEND_Y1} />
          <text x={BD.LEGEND_X1 + 18} y={BD.LEGEND_Y1 + 3}>
            当前设置
          </text>
          {refs.map((r, i) => {
            const x = [BD.LEGEND_X2, BD.LEGEND_X1, BD.LEGEND_X2][i];
            const y = [BD.LEGEND_Y1, BD.LEGEND_Y2, BD.LEGEND_Y2][i];
            return (
              <g key={r.key}>
                <line className={`bdx__key bdx__key--${r.key}`} x1={x} y1={y} x2={x + 14} y2={y} />
                <text x={x + 18} y={y + 3}>
                  {r.name}
                </text>
              </g>
            );
          })}
        </g>
      </Board>
      <div className="bdx__read mono">
        <p className="bdx__row" data-hl={strategy}>
          {`当前（${setting}）前 ${horizon} 步的累计 regret：`}
          <b data-v="regret">{bdFmt(cur.regret[horizon])}</b>
        </p>
        {refs.map((r) => (
          <p key={r.key} className="bdx__row" data-hl={r.key}>
            {r.row}
            <b data-v={r.key}>{bdFmt(r.s.regret[horizon])}</b>
          </p>
        ))}
        <p>
          {`当前设置拉最好的手臂（μ = ${BD_BEST}）的比例：`}
          <b data-v="best">{bdPct(share[BD_K - 1])}</b>
        </p>
        <p>
          {`Auer 等给 UCB（c = 1）的上界：`}
          <b data-v="auer">{bdFmt(bdAuerBound(horizon))}</b>
        </p>
      </div>
    </div>
  );
}

/** 切换策略、拖动 ε、c 和步数，看 5 只伯努利手臂上 ε-greedy、UCB 和 Thompson sampling 的累计 regret（exploration-bandits 页「图示」） */
export default function BanditExplorer() {
  return (
    <Explorable
      label="多臂老虎机上的探索：切换策略，拖动 ε（只对 ε-greedy）、c（只对 UCB）和步数，看 50 次运行平均的累计 regret 和每只手臂被拉的比例"
      params={[
        { key: 'strategy', label: '策略', min: 0, max: BD_STRATEGIES.length - 1, initial: BD_INIT_PARAMS.strategy, format: (v) => BD_LABEL[BD_STRATEGIES[v]] },
        { key: 'eps', label: 'ε（只对 ε-greedy）', min: 0, max: 6, initial: BD_INIT_PARAMS.eps, format: (v) => String(v / 20) },
        { key: 'c', label: 'c（只对 UCB）', min: 0, max: 20, initial: BD_INIT_PARAMS.c, format: (v) => String(v / 10) },
        { key: 'horizon', label: '步数', min: 0, max: BD_HORIZONS.length - 1, initial: BD_INIT_PARAMS.horizon, format: (v) => String(BD_HORIZONS[v]) },
      ]}
    >
      {({ strategy, eps, c, horizon }) => (
        <>
          <BanditPlot strategy={BD_STRATEGIES[strategy]} eps={eps / 20} c={c / 10} horizon={BD_HORIZONS[horizon]} />
          <p className="bdx__note">
            5 只手臂，拉一次以概率 μ 得 1、否则得 0，μ 是 0.1、0.3、0.5、0.7、0.9。regret 是每一步比一直拉最好的手臂少拿的期望 reward（0.9 − μ）的累加。ε-greedy 的估计从 0 开始，并列时取编号小的；UCB 先把每只手臂拉一次，之后拉 μ̂ + c√(2 ln n / N) 最大的（n 是已经拉过的总次数），c = 1 就是 Auer 等的 UCB1；Thompson sampling 的先验是 Beta(1, 1)。曲线是固定种子、50 次运行的平均（第 r 次运行用种子 r），每次运行 5000 步，横轴只画到所选的步数；右边是当前设置到那一步时平均每只手臂被拉的比例。读数按这套规则精确算出。示意。
          </p>
        </>
      )}
    </Explorable>
  );
}
```

横轴按所选的步数线性缩放（0 到 100、……、0 到 5000），不用对数轴：前 100 步里 UCB 先把每只手臂拉一次、ε-greedy 的乱拉都看得清，5000 步时又能看出 ε-greedy 是一条斜线、Thompson sampling 几乎是平的（9a 决定）。纵轴取四条曲线在这一步的最大值，向上取到 1、2、5 乘 10 的幂。左面板到 x = 186 为止，横条从 236 开始、比例 1 对应 46：μ 标签右对齐在 232，最长的比例数字「100.0%」（ε = 0 时最下面一根）约 32 宽，也放得进 320 宽的 viewBox（Task 6 的 E2E 量实际字宽；演练时 `X1` 是 196、`BW` 是 54，μ 标签离曲线末端的点太近、「100.0%」出了框，改成了现在的数）。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/exploration-bandits.test.tsx`
Expected：`Tests  11 passed (11)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- BanditExplorer（exploration-bandits 的「图示」：5 只伯努利手臂上 ε-greedy、UCB、Thompson sampling 的累计 regret 和各手臂被拉的比例） ---------- */
.bdx .viz-svg { max-width: 560px; margin-inline: auto; }
.bdx__grid { stroke: var(--border); stroke-width: 1; }
.bdx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .bdx__tick { font-size: 8px; fill: var(--text-2); }
.viz-svg .bdx__title { font-size: 8.5px; fill: var(--text); }
/* 左边：当前设置是主色，三条参照是灰色的虚线（ε-greedy）、实线（UCB）和点线（Thompson sampling） */
.bdx__curve { fill: none; stroke-width: 2; }
.bdx__sel .bdx__curve { stroke: var(--accent); }
.bdx__ref .bdx__curve { stroke: var(--text-2); stroke-width: 1.2; }
.bdx__ref--eps .bdx__curve { stroke-dasharray: 5 3; }
.bdx__ref--ts .bdx__curve { stroke-dasharray: 1.5 2; }
.bdx__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1.2; }
.viz-svg .bdx__hit, .viz-svg [data-hl-on] .bdx__hit { fill: none; stroke: transparent; stroke-width: 10px; }
/* 右边：横条是淡一些的主色，最好的手臂是主色 */
.bdx__bar { fill: color-mix(in srgb, var(--accent) 35%, transparent); }
.bdx__bar--best { fill: var(--accent); }
.viz-svg .bdx__share { font-size: 8px; fill: var(--text); }
.viz-svg .bdx__legend text { font-size: 8.5px; fill: var(--text-2); }
.bdx__key { stroke-width: 2; }
.bdx__key--sel { stroke: var(--accent); }
.bdx__key--eps, .bdx__key--ucb, .bdx__key--ts { stroke: var(--text-2); stroke-width: 1.2; }
.bdx__key--eps { stroke-dasharray: 5 3; }
.bdx__key--ts { stroke-dasharray: 1.5 2; }
.bdx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.bdx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.bdx__read b { color: var(--accent); }
.bdx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.bdx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
/* 策略滑块的取值「ε-greedy」比默认的 4.5em 宽，放不下会在连字符处折行 */
.viz-explorable:has(.bdx) .viz-slider { grid-template-columns: auto minmax(0, 1fr) 6em; }
@media (max-width: 600px) {
  .viz-explorable:has(.bdx) .viz-slider { grid-template-columns: minmax(0, 1fr) auto; }
}
```

当前设置的曲线、横条和读数用主色（不是最好的手臂的横条用 35% 的主色）；三条参照用 `--text-2`，ε-greedy 是虚线、UCB 是实线、Thompson sampling 是点线。曲线下面垫一条 10px 宽的透明 `bdx__hit`（D48）。最后几行把这张图的滑块取值一列从默认的 4.5em 放宽到 6em：「ε-greedy」在 4.5em 里会在连字符处折成「ε-」和「greedy」两行，「Thompson sampling」在 6em 里在空格处折成两行；手机上照 `hyx`、`pfx` 的写法改回 `minmax(0, 1fr) auto`（不然取值落在中间一列、右边空出 6em）。Task 6 的 E2E 量「ε-greedy」只占一行。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/exploration-bandits.test.tsx`，看到失败后恢复（先 `cp src/lib/exploration-bandits.ts .superpowers/sdd/9a-logs/exploration-bandits.ts.bak`，看完 `cp` 回来，再 `cmp` 确认一样；第 14、15 条改的是 `BanditExplorer.tsx`，同样备份）：
1. 对数里用了这一步的编号：`Math.sqrt((2 * Math.log(t - 1)) / n)` 改成 `Math.sqrt((2 * Math.log(t)) / n)`：`3 failed`。
2. 探索项少了 2：`Math.sqrt((2 * Math.log(t - 1)) / n)` 改成 `Math.sqrt(Math.log(t - 1) / n)`：`3 failed`。
3. 并列取编号大的：`if (xs[i] > xs[b]) b = i;` 改成 `if (xs[i] >= xs[b]) b = i;`：`6 failed`。
4. 探索的概率成了 1 − ε：`if (rng() < param) return Math.floor(rng() * BD_K);` 改成 `if (rng() >= param) return Math.floor(rng() * BD_K);`：`5 failed`。
5. 后验的两个参数对调：`bdBeta(rng, 1 + S[i], 1 + n - S[i])` 改成 `bdBeta(rng, 1 + n - S[i], 1 + S[i])`：`4 failed`。
6. Marsaglia–Tsang 的 d 写错：`const d = a - 1 / 3;` 改成 `const d = a - 1 / 2;`：`4 failed`。
7. 没拉过的手臂估计算 1（乐观初值）：`(n > 0 ? S[i] / n : 0)` 改成 `(n > 0 ? S[i] / n : 1)`：`5 failed`。
8. regret 用实际拿到的 reward：`total += BD_BEST - BD_MEANS[a];` 改成 `total += BD_BEST - x;`：`6 failed`。
9. 种子从 0 数：`bdRun(strategy, param, r + 1)` 改成 `bdRun(strategy, param, r)`：`4 failed`。
10. 得 1 的概率成了 1 − μ：`const x = rng() < BD_MEANS[a] ? 1 : 0;` 改成 `const x = rng() > BD_MEANS[a] ? 1 : 0;`：`5 failed`。
11. 上界漏了常数项：删掉 ` + (1 + Math.PI ** 2 / 3) * gaps.reduce((s, d) => s + d, 0)`：`3 failed`。
12. 纵轴的档位漏了 2：`for (const m of [1, 2, 5, 10])` 改成 `for (const m of [1, 5, 10])`：`1 failed`。
13. ε-greedy 的参照用错 ε：`export const BD_REF = { eps: 0.1, ucb: 1 } as const;` 改成 `export const BD_REF = { eps: 0.05, ucb: 1 } as const;`：`2 failed`。
14. 最好的手臂的比例读成第 0 只：`<b data-v="best">{bdPct(share[BD_K - 1])}</b>` 改成 `<b data-v="best">{bdPct(share[0])}</b>`：`2 failed`。
15. ε-greedy 用了 c 的滑块：`const cur = bdSim(strategy, strategy === 'eps' ? eps : strategy === 'ucb' ? c : 0);` 改成 `const cur = bdSim(strategy, strategy === 'eps' ? c : strategy === 'ucb' ? c : 0);`：`1 failed`。
16. UCB 不先把每只手臂拉一次：删掉 `    if (t <= BD_K) return t - 1;` 这一行：`5 failed`。

第 1、2、3、4、5、6、7、9、10、11、16 条在 Task 6 的 Python 一侧有对应的错误，那边的测试也抓得住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面（Task 3 加的 `RandomWalkExplorer` 后面）：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `BanditExplorer`（exploration-bandits，`client:visible`）：Explorable，四个滑块：策略（ε-greedy、UCB、Thompson sampling）、ε（0 到 0.3，每档 0.05，只对 ε-greedy）、c（0 到 2，每档 0.1，只对 UCB）、步数（100、200、500、1000、2000、5000，横轴只画到这一步）。5 只伯努利手臂，μ 是 0.1、0.3、0.5、0.7、0.9；regret 是每一步 0.9 − μ 的累加。ε-greedy 的估计从 0 开始、并列取编号小的；UCB 先每只拉一次，之后拉 μ̂ + c√(2 ln n / N) 最大的（n 是已经拉过的总次数，c = 1 就是 UCB1）；Thompson sampling 的先验是 Beta(1, 1)，Beta 用 Marsaglia–Tsang 的 Gamma 抽样。左边是累计 regret 的曲线（固定种子、50 次运行的平均，第 r 次运行用种子 r，每次 5000 步）：主色是当前设置，灰色的虚线、实线和点线是参照 ε-greedy（ε = 0.1）、UCB（c = 1）和 Thompson sampling；右边是当前设置平均每只手臂被拉的比例。默认 UCB、c = 1、5000 步：累计 regret 122.9，ε-greedy 参照 222.7，Thompson sampling 参照 18.3，拉最好的手臂 92.3%，Auer 等的上界 718.3。联动 key 按策略：`eps`、`ucb`、`ts`（当前设置的曲线、横条和第一行读数跟着策略换 key，三条参照和它们的读数固定）。数据和几何在 `src/lib/exploration-bandits.ts`，随机数是 `src/lib/mulberry32.ts`；`[data-hl-on]` 的样式在 `viz.css` 的 `bdx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  102 passed (102)`、`Tests  825 passed (825)`；pytest `578 passed`；`79 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`578 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1073 passed`、`11 skipped`（这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

不写的缩写和词：

```bash
P="PG|IS|MC|ESS|OOD|EOS|NPG|PMD|CPI|GPI|DP|MLE|BC|POMDP|CG|MAB|PDL|DDQN|PI|VI|II|III|IV"
grep -nwE "$P" src/lib/exploration-bandits.ts src/components/viz/BanditExplorer.tsx tests/unit/exploration-bandits.test.tsx | grep -v "Math.PI"
git diff -U0 -- src/styles/viz.css README.md | grep "^+" | grep -wE "$P"
grep -n "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文" src/lib/exploration-bandits.ts src/components/viz/BanditExplorer.tsx
```

Expected：三条都没有输出（`Math.PI` 是代码；key 和类名里的小写 `eps`、`ucb`、`ts` 不算）。

- [ ] **Step 10: 提交**

```bash
git add src/lib/exploration-bandits.ts src/components/viz/BanditExplorer.tsx tests/unit/exploration-bandits.test.tsx src/styles/viz.css README.md
git commit -m "feat: BanditExplorer for exploration-bandits (five Bernoulli arms with means 0.1 to 0.9, ε-greedy from estimates of 0, UCB with each arm once and then μ̂ + c√(2 ln n / N), and Thompson sampling from Beta(1, 1) with Marsaglia–Tsang draws, sliders for the strategy, ε, c and the number of steps, the cumulative pseudo-regret averaged over 50 fixed-seed runs against ε-greedy at ε = 0.1, UCB at c = 1 and Thompson sampling, the share of pulls per arm and the bound of Auer et al.), on the mulberry32 generator"
```

---

### Task 6: exploration-bandits 知识点（纯 Python + NumPy 解法 + 页面 + E2E），rl-basics 模块的第三页；登记 `UCB`；mdp-bellman、bon-beam-mcts、rl-reasoning-boundary 各加一句指过来，三页都和本页互为 related

**推荐模型：** standard（内容照抄；已有的页各加一句，`related` 各加一项）

**Files:**
- Create: `solutions/rl-basics/exploration_bandits.py`、`solutions/rl-basics/test_exploration_bandits.py`、`src/content/topics/rl-basics/exploration-bandits.mdx`、`tests/e2e/exploration-bandits.spec.ts`
- Modify: `src/data/glossary.ts`（末尾加 `UCB`）、`src/content/topics/reasoning/bon-beam-mcts.mdx`（`search-uct-calc` 的答案加一句、`related`）、`src/content/topics/reasoning/rl-reasoning-boundary.mdx`（`passk-expand` 的答案加一句、`related`）、`src/content/topics/rl-basics/mdp-bellman.mdx`（`mdp-llm` 的答案加一句、`related`）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 5 的 `BanditExplorer`（默认导出）、三个联动 key `eps`、`ucb`、`ts`，Task 5 Interfaces 里列的类名和 `data-v`；Task 4 的 `solutions/rl-basics/mulberry32.py`（`mulberry32(seed)`）和 `td_q_learning.py` 的 `normal(rng)`（Box–Muller，一次取两个数）；Task 2 和 Task 4 的页面 `rl-basics/mdp-bellman`（`related: [td-q-learning]`）。
- Produces：
  - 页面 `rl-basics/exploration-bandits`：标题「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」，`order: 3`，5 道题 `bandit-regret`（概念）、`bandit-ucb-calc`（计算）、`bandit-ucb-ts`（对比）、`bandit-llm`（开放）、`bandit-code`（手撕）；`related: [mdp-bellman, bon-beam-mcts, rl-reasoning-boundary]`。
  - `solutions/rl-basics/exploration_bandits.py`：`MEANS`、`argmax`、`gamma_sample(rng, a)`、`beta_sample(rng, a, b)`，区域里的 `epsilon_greedy(N, S, eps, rng)`、`ucb1(N, S, t, c=1.0)`（`t` 是已经拉过的总次数，从 0 数）、`thompson_bernoulli(N, S, rng)`、`run_bandit(strategy, param, seed, means=MEANS, T=5000)`（返回 `(arms, N)`）、`regret(arms, means=MEANS)`（长 T + 1，第 0 项是 0）、`auer_bound(T, means=MEANS)`、`lai_robbins(means=MEANS)`，区域外的 `average_regret(strategy, param, runs, T=5000)`。
  - 词表 `UCB`（`topic: 'exploration-bandits'`）。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-basics/test_exploration_bandits.py`：

```python
import math
from functools import lru_cache

import numpy as np
import pytest

from exploration_bandits import (
    MEANS,
    argmax,
    auer_bound,
    average_regret,
    beta_sample,
    gamma_sample,
    lai_robbins,
    regret,
    run_bandit,
    thompson_bernoulli,
    ucb1,
)
from mulberry32 import mulberry32


@lru_cache(maxsize=None)
def figure_average(strategy, param):
    """图里的平均：种子 1 到 50 的 50 次运行，每次 5000 步（几条测试共用，只算一次）。"""
    return average_regret(strategy, param, 50)


def test_argmax_breaks_ties_at_the_lowest_index_and_ucb_pulls_each_arm_once_first():
    assert argmax([0, 0, 0, 0, 0]) == 0
    assert argmax([0.1, 0.3, 0.3, 0.2, 0]) == 1
    N, S = [0] * 5, [0] * 5
    for t in range(5):
        assert ucb1(N, S, t) == t
        N[t] = 1
    S[0] = 1
    assert ucb1(N, S, 5) == 0  # 每只都拉过一次，探索项一样，样本均值大的赢
    arms, N = run_bandit("ucb", 1.0, 2, T=5)
    assert arms == [0, 1, 2, 3, 4] and N == [1, 1, 1, 1, 1]


def test_thompson_sampling_reads_successes_and_failures_from_the_counts():
    rng = mulberry32(5)
    N = [100] * 5
    assert {thompson_bernoulli(N, [0, 0, 0, 0, 100], rng) for _ in range(50)} == {4}
    assert {thompson_bernoulli(N, [100, 0, 0, 0, 0], rng) for _ in range(50)} == {0}


def test_greedy_from_estimates_of_0_never_leaves_the_first_arm():
    for seed in (1, 2, 3):
        arms, N = run_bandit("eps", 0.0, seed)
        assert N == [5000, 0, 0, 0, 0]
        assert regret(arms)[-1] == pytest.approx(4000)


def test_with_one_arm_there_is_nothing_to_regret():
    for strategy, param in (("eps", 0.1), ("ucb", 1.0), ("ts", 0.0)):
        arms, N = run_bandit(strategy, param, 1, means=(0.5,), T=200)
        assert N == [200]
        assert np.all(regret(arms, means=(0.5,)) == 0)


def test_the_gamma_and_beta_samples_have_the_right_mean_and_variance():
    rng = mulberry32(2026)
    g = np.array([gamma_sample(rng, 3) for _ in range(20000)])
    assert g.mean() == pytest.approx(3, abs=0.05)
    b = np.array([beta_sample(rng, 2, 5) for _ in range(20000)])
    assert b.mean() == pytest.approx(2 / 7, abs=0.005)
    assert b.var() == pytest.approx(10 / (49 * 8), abs=0.0015)


def test_the_first_runs_are_the_figure_s_first_runs():
    # 和 src/lib/exploration-bandits.ts 同样的随机数、同样的取法，种子 1 的第一次运行逐步一致
    assert regret(run_bandit("eps", 0.1, 1)[0])[-1] == pytest.approx(283.4)
    assert regret(run_bandit("ucb", 1.0, 1)[0])[-1] == pytest.approx(146.6)
    arms, N = run_bandit("ts", 0.0, 1)
    assert regret(arms)[100] == pytest.approx(8.8)
    assert regret(arms)[-1] == pytest.approx(17.6)
    assert N == [6, 12, 12, 4, 4966]
    # c = 0：每只拉一次以后只看样本均值。第一轮只有 μ = 0.3 那只得了 1，之后一直拉它
    arms, N = run_bandit("ucb", 0.0, 1)
    assert N == [1, 4996, 1, 1, 1]
    assert regret(arms)[-1] == pytest.approx(2999)


def test_regret_adds_the_gap_of_the_arm_pulled_from_0():
    r = regret([4, 0, 3, 4])
    assert r == pytest.approx([0, 0, 0.8, 1.0, 1.0])
    arms, N = run_bandit("ts", 0.0, 3, T=500)
    steps = np.round(np.diff(regret(arms)), 10)
    assert set(steps) <= {round(0.9 - m, 10) for m in MEANS}
    assert sum(N) == 500


def test_the_averages_of_the_figure_for_epsilon_greedy_and_ucb1():
    eps = figure_average("eps", 0.1)
    ucb = figure_average("ucb", 1.0)
    assert [round(eps[t], 1) for t in (100, 5000)] == [24.1, 222.7]
    assert [round(ucb[t], 1) for t in (100, 5000)] == [20.5, 122.9]


def test_fixed_epsilon_grows_linearly_and_ucb1_logarithmically():
    eps = figure_average("eps", 0.1)
    ucb = figure_average("ucb", 1.0)
    # ε = 0.1 时每步有 ε 的概率均匀乱拉，期望多付 ε · (Σ Δ_a) / K = 0.1 · 2.0 / 5 = 0.04
    assert (eps[5000] - eps[2000]) / 3000 == pytest.approx(0.04, abs=0.005)
    assert eps[5000] / eps[500] > 4
    assert ucb[5000] / ucb[500] < 2.5


def test_a_smaller_epsilon_is_slower_at_first_and_loses_less_later():
    small, large = figure_average("eps", 0.05), figure_average("eps", 0.1)
    assert small[100] > large[100] + 10
    assert small[5000] < large[5000] - 30


def test_thompson_sampling_beats_ucb1_on_the_first_five_runs():
    # Thompson sampling 在 Python 里慢（每步 10 次 Gamma 抽样），只跑 5 次、1000 步；图里 50 次运行的平均由 Vitest 锁
    ts = average_regret("ts", 0.0, 5, T=1000)
    ucb = average_regret("ucb", 1.0, 5, T=1000)
    assert ts[-1] < ucb[-1] / 3


def test_the_bound_of_auer_et_al_and_the_lai_robbins_constant():
    assert auer_bound(100) == pytest.approx(392.344, abs=1e-3)
    assert auer_bound(5000) == pytest.approx(718.346, abs=1e-3)
    assert lai_robbins() == pytest.approx(3.1208, abs=1e-4)
    gaps = [0.9 - m for m in MEANS[:-1]]
    assert auer_bound(math.e) == pytest.approx(8 * sum(1 / d for d in gaps) + (1 + math.pi**2 / 3) * sum(gaps))
```

第一次运行的读数（ε-greedy 283.4、UCB 146.6、Thompson sampling 第 100 步 8.8、第 5000 步 17.6，各手臂的次数 `[6, 12, 12, 4, 4966]`）和 Task 5 的单元测试是同一组数；ε-greedy、UCB 的平均（第 100 步 24.1、20.5，第 5000 步 222.7、122.9）也和图一样。这些数和 $c = 0$ 时的 `[1, 4996, 1, 1, 1]` 是计划作者用这份代码按固定种子算的（Design decision 5）。Auer 等的上界 392.344、718.346 和 Lai–Robbins 的常数 3.1208 能按公式算：次优手臂的差距是 0.8、0.6、0.4、0.2，$\sum 1/\Delta_a = 10.4167$，$\sum \Delta_a = 2$。固定 ε 的斜率 0.04 是 $\varepsilon \sum_a \Delta_a / K = 0.1 \times 2 / 5$。Thompson sampling 在 Python 里每一步要抽 10 个 Gamma，50 次 × 5000 步在演练机上约 4 秒（整个 pytest 才 8 秒左右），所以 pytest 只比 5 次 × 1000 步，图里的 50 次平均由 Task 5 的 Vitest 锁。整个文件约 1.4 秒（`figure_average` 用 `lru_cache`，几条测试共用一次计算）。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-basics/test_exploration_bandits.py -q`
Expected：`ModuleNotFoundError: No module named 'exploration_bandits'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-basics/exploration_bandits.py`：

```python
"""探索与多臂老虎机（纯 Python + NumPy）：5 只伯努利手臂上的 ε-greedy、UCB 和 Thompson sampling，伪 regret，UCB1 的上界和 Lai–Robbins 下界的常数。手臂、随机数的取法和 exploration-bandits 页的图一样，随机数是 mulberry32.py。"""

import math

import numpy as np

from mulberry32 import mulberry32
from td_q_learning import normal

MEANS = (0.1, 0.3, 0.5, 0.7, 0.9)  # 拉一次以概率 μ 得 1、否则得 0；最好的是最后一只


def argmax(xs):
    """最大的下标，并列取编号小的。"""
    b = 0
    for i in range(1, len(xs)):
        if xs[i] > xs[b]:
            b = i
    return b


def gamma_sample(rng, a):
    """Gamma(a, 1)，a ≥ 1（Marsaglia–Tsang：正态的立方变换加一次接受–拒绝）。"""
    d = a - 1 / 3
    c = 1 / math.sqrt(9 * d)
    while True:
        x = normal(rng)
        v = 1 + c * x
        if v <= 0:
            continue
        v = v * v * v
        u = rng()
        if u < 1 - 0.0331 * x**4:
            return d * v
        if math.log(u) < 0.5 * x * x + d * (1 - v + math.log(v)):
            return d * v


def beta_sample(rng, a, b):
    """Beta(a, b) = X / (X + Y)，X ~ Gamma(a)、Y ~ Gamma(b)。"""
    x = gamma_sample(rng, a)
    y = gamma_sample(rng, b)
    return x / (x + y)


# @region:main
def epsilon_greedy(N, S, eps, rng):
    # @step:1 ε-greedy：以概率 ε 均匀地乱拉一只，否则拉样本均值最大的；没拉过的手臂估计算 0
    if rng() < eps:
        return math.floor(rng() * len(N))  # @hl:eps
    return argmax([s / n if n else 0.0 for n, s in zip(N, S)])


def ucb1(N, S, t, c=1.0):
    # @step:2 UCB：先把每只手臂拉一次；之后拉 μ̂_a + c √(2 ln t / N_a) 最大的，t 是已经拉过的总次数
    # 💡 c = 1 就是 Auer 等的 UCB1；拉得少的手臂探索项大，所以没有哪只会被永远放弃
    if t < len(N):
        return t
    return argmax([s / n + c * math.sqrt(2 * math.log(t) / n) for n, s in zip(N, S)])  # @hl:ucb


def thompson_bernoulli(N, S, rng):
    # @step:3 Thompson sampling：先验 Beta(1, 1)，每只手臂从后验 Beta(1 + 成功, 1 + 失败) 抽一个数，拉最大的
    # 💡 面试里抽样可以直接用 random.betavariate；这里用区域外的 beta_sample，好和图用同一串随机数
    return argmax([beta_sample(rng, 1 + s, 1 + n - s) for n, s in zip(N, S)])  # @hl:ts


def run_bandit(strategy, param, seed, means=MEANS, T=5000):
    # @step:4 一次运行：先选手臂，再用下一个随机数决定得 1 还是 0；返回每一步拉的手臂和各手臂的次数
    rng = mulberry32(seed)
    N, S, arms = [0] * len(means), [0] * len(means), []
    for t in range(T):
        if strategy == "eps":
            a = epsilon_greedy(N, S, param, rng)
        elif strategy == "ucb":
            a = ucb1(N, S, t, param)
        else:
            a = thompson_bernoulli(N, S, rng)
        x = 1 if rng() < means[a] else 0
        N[a] += 1
        S[a] += x
        arms.append(a)
    return arms, N


def regret(arms, means=MEANS):
    # @step:5 伪 regret：每一步加 μ* − μ_a，返回第 0 到 T 步的累计值
    # ⚠️ 用的是手臂的真值 μ_a，不是这一步实际拿到的 0 或 1；多次运行取平均才是期望 regret 的估计
    gaps = max(means) - np.asarray(means)
    return np.concatenate([[0.0], np.cumsum(gaps[arms])])


def auer_bound(T, means=MEANS):
    # @step:6 Auer 等 2002 定理 1：UCB1 前 T 步的期望 regret 不超过 8 Σ ln T / Δ_a + (1 + π²/3) Σ Δ_a
    gaps = max(means) - np.array([m for m in means if m < max(means)])
    return 8 * np.sum(np.log(T) / gaps) + (1 + np.pi**2 / 3) * np.sum(gaps)


def lai_robbins(means=MEANS):
    # @step:7 Lai–Robbins：渐近地，次优手臂 a 至少要拉 ln T / KL(μ_a ‖ μ*) 次；regret 里 ln T 前面的常数至少是 Σ Δ_a / KL
    best = max(means)
    mu = np.array([m for m in means if m < best])
    kl = mu * np.log(mu / best) + (1 - mu) * np.log((1 - mu) / (1 - best))
    return np.sum((best - mu) / kl)
# @endregion


def average_regret(strategy, param, runs, T=5000):
    """第 r 次运行（r 从 0 数）用种子 r + 1，返回 runs 次运行平均的累计 regret（长 T + 1）。"""
    return np.mean([regret(run_bandit(strategy, param, r + 1, T=T)[0]) for r in range(runs)], axis=0)
```

`# @region:main` 里是页面上展示的函数，`argmax`、Gamma 和 Beta 的抽样、跑很多次取平均的函数在区域外面。`# @hl:` 的三个 key 和 Task 5 的图一样：`eps` 是随机探索的一行，`ucb` 是算置信上界的一行，`ts` 是从后验抽样的一行。随机数的取法和 Task 5 一样（每一步先选手臂、再用下一个数决定得 1 还是 0；Thompson sampling 按编号依次抽 5 只手臂的 Beta，每个 Beta 先抽 $X$ 再抽 $Y$；Marsaglia–Tsang 里先抽正态、再抽 $u$），所以种子 1 的第一次运行和图逐步一致。`normal` 从 `td_q_learning.py` 导入，和 Task 4 是同一个 Box–Muller。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-basics/test_exploration_bandits.py -q`
Expected：`12 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-basics/test_exploration_bandits.py -q`（在仓库根目录跑，torch 2.15 的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`12 passed`。这份解法只用 NumPy 和纯 Python，和 torch 的版本无关。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npm run test:py -- solutions/rl-basics/test_exploration_bandits.py -q`，看到失败后恢复（先 `cp solutions/rl-basics/exploration_bandits.py .superpowers/sdd/9a-logs/exploration_bandits.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. 对数里多数了一步：`math.sqrt(2 * math.log(t) / n)` 改成 `math.sqrt(2 * math.log(t + 1) / n)`：`2 failed`。
2. 探索项少了 2：`math.sqrt(2 * math.log(t) / n)` 改成 `math.sqrt(math.log(t) / n)`：`3 failed`。
3. 并列取编号大的：`        if xs[i] > xs[b]:` 改成 `        if xs[i] >= xs[b]:`：`5 failed`。
4. 探索的概率成了 1 − ε：`    if rng() < eps:` 改成 `    if rng() >= eps:`：`5 failed`。
5. 后验的两个参数对调：`beta_sample(rng, 1 + s, 1 + n - s)` 改成 `beta_sample(rng, 1 + n - s, 1 + s)`：`3 failed`。
6. UCB 不先把每只手臂拉一次：删掉 `    if t < len(N):` 和下一行 `        return t`：`6 failed`（$N = 0$ 时除以 0）。
7. 得 1 的概率成了 1 − μ：`        x = 1 if rng() < means[a] else 0` 改成 `        x = 1 if rng() > means[a] else 0`：`5 failed`。
8. regret 加的是 μ 不是差距：`    gaps = max(means) - np.asarray(means)` 改成 `    gaps = np.asarray(means)`：`8 failed`。
9. 累计 regret 前面没补 0：`    return np.concatenate([[0.0], np.cumsum(gaps[arms])])` 改成 `    return np.cumsum(gaps[arms])`：`4 failed`。
10. Marsaglia–Tsang 的 d 写错：`    d = a - 1 / 3` 改成 `    d = a - 1 / 2`：`2 failed`。
11. 没拉过的手臂估计算 1（乐观初值）：`return argmax([s / n if n else 0.0 for n, s in zip(N, S)])` 改成 `return argmax([s / n if n else 1.0 for n, s in zip(N, S)])`：`4 failed`。
12. 种子从 0 数：`regret(run_bandit(strategy, param, r + 1, T=T)[0])` 改成 `regret(run_bandit(strategy, param, r, T=T)[0])`：`1 failed`。
13. 上界漏了常数项：删掉 ` + (1 + np.pi**2 / 3) * np.sum(gaps)`：`1 failed`。
14. KL 的两个参数对调：`    kl = mu * np.log(mu / best) + (1 - mu) * np.log((1 - mu) / (1 - best))` 改成 `    kl = best * np.log(best / mu) + (1 - best) * np.log((1 - best) / (1 - mu))`：`1 failed`。
15. 乱拉时拉不到最后一只：`        return math.floor(rng() * len(N))  # @hl:eps` 改成 `        return math.floor(rng() * (len(N) - 1))  # @hl:eps`：`3 failed`。

第 1、2、3、4、5、6、7、10、11、12、13 条和 Task 5 的第 1、2、3、4、5、16、10、6、7、9、11 条是同一类错误，两边的测试都抓得住。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/exploration-bandits.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/exploration-bandits/';
const TITLE = '「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  eps: 'return math.floor(rng() * len(N))',
  ucb: 'return argmax([s / n + c * math.sqrt(2 * math.log(t) / n)',
  ts: 'return argmax([beta_sample(rng, 1 + s, 1 + n - s)',
} as const;

/** 把滑块挪到第 i 档：先 Home 到最小，再按 i 次右箭头 */
async function setSlider(fig: Locator, name: string, i: number) {
  const s = fig.getByRole('slider', { name, exact: true });
  await s.focus();
  await s.press('Home');
  for (let k = 0; k < i; k++) await s.press('ArrowRight');
  return s;
}

async function open(page: Page) {
  await page.goto(URL);
  return hydrate(page, FIG);
}

/**
 * D43：按实际渲染的字宽量（viewBox 宽 320）。标题、刻度、图例和比例的数字不超出 viewBox；两个标题不相碰；
 * 横条左边的 μ 标签和左面板（到 x = 186，曲线末端的点半径 3）之间至少留 6；图例每行第一项的字和第二项的短线之间至少留 4。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    return [...root.querySelectorAll('.bdx__legend text, .bdx__title, .bdx__tick, .bdx__share')].map((t) => ({ label: t.textContent ?? '', x0: box(t).x, x1: box(t).x + box(t).width }));
  });
  expect(m.length).toBeGreaterThan(0);
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1);
    expect(x.x1, `"${x.label}" ends inside`).toBeLessThanOrEqual(319);
  }
  const titles = m.filter((x) => x.label.startsWith('累计 regret') || x.label.startsWith('拉各只手臂'));
  expect(titles).toHaveLength(2);
  expect(titles[0].x1, 'the two titles do not touch').toBeLessThan(titles[1].x0 - 4);
  for (const x of m.filter((x) => x.label.startsWith('μ = '))) expect(x.x0, x.label).toBeGreaterThanOrEqual(186 + 3 + 6);
  const keys = await fig.locator('.bdx__legend line').evaluateAll((ls) => ls.map((l) => Number(l.getAttribute('x1'))));
  expect(keys).toHaveLength(4);
  const first = m.find((x) => x.label === '当前设置')!;
  const ucb = m.find((x) => x.label === 'UCB，c = 1')!;
  expect(first.x1 + 4, 'legend row 1').toBeLessThanOrEqual(keys[1]);
  expect(ucb.x1 + 4, 'legend row 2').toBeLessThanOrEqual(keys[3]);
}

test('the explorer: Thompson sampling has the least regret, ε = 0 locks onto the first arm, and c trades exploration', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：UCB、ε = 0.1、c = 1、5000 步
  await expect(fig.locator('.bdx')).toHaveAttribute('data-strategy', 'ucb');
  await expect(v('regret')).toHaveText('122.9');
  await expect(v('eps')).toHaveText('222.7');
  await expect(v('ucb')).toHaveText('122.9');
  await expect(v('ts')).toHaveText('18.3');
  await expect(v('best')).toHaveText('92.3%');
  await expect(v('auer')).toHaveText('718.3');
  await expect(fig.locator('.bdx__row').first()).toContainText('当前（UCB，c = 1）前 5000 步的累计 regret');

  const strategy = await setSlider(fig, '策略', 0);
  await expect(strategy).toHaveAttribute('aria-valuetext', 'ε-greedy');
  await expect(fig.locator('.bdx')).toHaveAttribute('data-strategy', 'eps');
  await expect(v('regret')).toHaveText('222.7');
  await expect(v('best')).toHaveText('90.8%');
  const eps = await setSlider(fig, 'ε（只对 ε-greedy）', 0);
  await expect(eps).toHaveAttribute('aria-valuetext', '0');
  await expect(v('regret')).toHaveText('4000.0');
  await expect(v('best')).toHaveText('0.0%');
  await eps.press('ArrowRight');
  await expect(eps).toHaveAttribute('aria-valuetext', '0.05');
  await expect(v('regret')).toHaveText('165.1');

  await setSlider(fig, '策略', 2);
  await expect(v('regret')).toHaveText('18.3');
  await expect(v('best')).toHaveText('98.9%');
  const horizon = await setSlider(fig, '步数', 0);
  await expect(horizon).toHaveAttribute('aria-valuetext', '100');
  await expect(v('regret')).toHaveText('9.0');
  await expect(v('eps')).toHaveText('24.1');
  await expect(v('ucb')).toHaveText('20.5');
  await expect(v('best')).toHaveText('75.4%');
  await expect(v('auer')).toHaveText('392.3');

  await setSlider(fig, '步数', 5);
  await setSlider(fig, '策略', 1);
  const c = await setSlider(fig, 'c（只对 UCB）', 5);
  await expect(c).toHaveAttribute('aria-valuetext', '0.5');
  await expect(v('regret')).toHaveText('35.8');
  await setSlider(fig, 'c（只对 UCB）', 0);
  await expect(v('regret')).toHaveText('123.3');
  await setSlider(fig, 'c（只对 UCB）', 20);
  await expect(v('regret')).toHaveText('356.6');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its curves, the bars and the readouts of that strategy', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [s, key, n] of [
    // 默认 UCB：参照的 UCB 曲线、当前的曲线、横条、第一行和 UCB 参照那一行，加代码一行
    [1, 'ucb', 6],
    // ε-greedy 的参照曲线和它那一行读数，加代码一行
    [1, 'eps', 3],
    [1, 'ts', 3],
    // 切到 Thompson sampling：参照、当前的曲线、横条、第一行和参照那一行，加代码一行
    [2, 'ts', 6],
    [2, 'ucb', 3],
  ] as const) {
    const fig = await open(page);
    await setSlider(fig, '策略', s);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), `${s} ${key}`).toHaveCount(n);
  }
});

test('pointing at a bar or a readout row lights the same key and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key, n] of [
    ['.bdx__row[data-hl="ts"]', 'ts', 3],
    ['.bdx__bars [data-arm="4"] rect', 'ucb', 6],
    ['.bdx__row[data-hl="eps"]', 'eps', 3],
  ] as const) {
    const fig = await open(page);
    await point(fig.locator(target).first(), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/exploration_bandits.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def epsilon_greedy(N, S, eps, rng):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(8); // 7 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页');
  await expect(page.locator('.article')).toContainText('「MDP、回报与 Bellman 方程」那一页');
});

test('the current curve and the best bar keep the accent colour and the references the secondary text colour in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const text2 = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.bdx__sel .bdx__curve'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.bdx__bar--best'), 'fill')).toBe(accent);
  for (const key of ['eps', 'ucb', 'ts']) expect(await style(fig.locator(`.bdx__ref--${key} .bdx__curve`), 'stroke'), key).toBe(text2);
  expect(await style(fig.locator('[data-v="regret"]'), 'color')).toBe(accent);
});

test('the explorer, its legend and its labels fit on desktop and mobile', async ({ page }) => {
  const fig = await open(page);
  await expect(fig.locator('.bdx__legend text')).toHaveText(['当前设置', 'ε-greedy，ε = 0.1', 'UCB，c = 1', 'Thompson sampling']);
  await expect(fig.getByRole('slider')).toHaveCount(4);
  await expectLabelsFit(fig);
  await setSlider(fig, '策略', 2);
  await setSlider(fig, '步数', 0);
  await expectLabelsFit(fig);
  await setSlider(fig, '策略', 0);
  await setSlider(fig, 'ε（只对 ε-greedy）', 0);
  await expectLabelsFit(fig);
  // 策略滑块右边的「ε-greedy」在一行里（不在连字符处折行）
  const value = fig.locator('.viz-slider__value').first();
  await expect(value).toHaveText('ε-greedy');
  const lines = await value.evaluate((e) => e.getBoundingClientRect().height / parseFloat(getComputedStyle(e).fontSize));
  expect(lines, 'one line').toBeLessThan(2);
  await expectFiguresFit(page);
});

test('the glossary sends UCB here; mdp-bellman, bon-beam-mcts and rl-reasoning-boundary point here and are related both ways', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('#gl-ucb')).toHaveCount(1);
  await expect(page.locator('#gl-ucb .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['rl-basics/mdp-bellman', 'reasoning/bon-beam-mcts', 'reasoning/rl-reasoning-boundary'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
  for (const other of others) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
    await expect(page.locator('#related a[href$="rl-basics/exploration-bandits/"]'), other).toHaveCount(1);
  }
  await page.goto('reasoning/bon-beam-mcts/');
  await expect(page.locator('#gl-ucb .gl-pop__link')).toHaveAttribute('href', /\/rl-basics\/exploration-bandits\/$/);
});

test('the rl-basics module lists exploration-bandits third, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 3)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits']);
  await expect(page.locator('article[data-topic="exploration-bandits"]')).toContainText('5 道面试题 · 含手撕');
});
```

滑块用 `Home` 再按 `ArrowRight` 走到第 i 档（`setSlider`）。`[data-hl-on]` 的个数按 Task 5 的结构数：当前策略的 key 落在参照曲线、当前设置的曲线、横条（一个 `g`）、第一行读数、参照的读数行和代码的一行上（6 个），别的 key 落在参照曲线、参照的读数行和代码行上（3 个）。`expectLabelsFit` 用 `getBBox` 量实际的字宽：标题、刻度、图例和比例的数字不出 viewBox（宽 320，「100.0%」约 32 宽，所以 Task 5 的 `BW` 是 46），两个标题之间留 4 以上，μ 标签和左面板之间留 6，图例每段字的右端和下一段的短线之间至少留 4。第三组状态是 ε-greedy、$\varepsilon = 0$：最下面一根横条是 100.0%，最长的比例数字。同一条测试还量策略滑块右边的「ε-greedy」只占一行（高度小于两倍字号；去掉 Task 5 放宽取值一列的那条规则，电脑上这条会失败）。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面、改词表和改三页的 `related` 之前跑（`related: [exploration-bandits]` 和词表的 `topic: 'exploration-bandits'` 指向还不存在的页面时，构建会报错）。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/exploration-bandits.spec.ts`
Expected：`79 page(s) built`；`16 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-basics/exploration-bandits.mdx`：

```mdx
---
title: 探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling
module: rl-basics
order: 3
summary: '多臂老虎机只有一个状态，每一步选一只手臂、拿一个随机的 reward，要在多拉看起来好的手臂（利用）和试试拉得少的手臂（探索）之间取舍。regret 是比一直拉最好的手臂少拿的期望 reward。固定 ε 的 ε-greedy 每一步都有同样的概率乱拉，regret 线性增长；UCB 按置信上界选，Thompson sampling 按后验抽样选，regret 都只按 ln T 增长，Lai–Robbins 下界说在每个问题上都不太差的策略渐近地不能更慢。MCTS 的 UCT 把 UCB 用到搜索树的每个节点上。LLM 的 RL 可以看成以题目为上下文、回答为手臂的 bandit，但回答的空间太大，计数式的探索奖励用不上，探索主要靠采样。'
keyPoints:
  - 'regret 是和一直拉最好的手臂相比少拿的期望 reward：$\mathrm{Regret}_T = T\mu^* - \mathbb E\sum_{t=1}^{T}\mu_{a_t} = \sum_a \Delta_a\, \mathbb E[N_T(a)]$，$\Delta_a = \mu^* - \mu_a$ 是差距，$N_T(a)$ 是前 $T$ 步拉手臂 $a$ 的次数。所以好的算法要让每只次优手臂被拉的次数只按 $\ln T$ 增长'
  - '固定 ε 的 ε-greedy 每一步有 ε 的概率均匀乱拉，每步至少多付 $\varepsilon \sum_a \Delta_a / K$，regret 线性增长；本页的老虎机上 ε = 0.1 时是每步 0.04。ε = 0 的纯贪心也不行，一只好手臂前几次运气不好就可能再也不被拉'
  - 'UCB 拉 $\hat\mu_t(a) + c\sqrt{2\ln t / N_t(a)}$ 最大的手臂，$t$ 是已经拉过的总次数：由 Hoeffding 不等式，真实的均值以高概率不超过这个上界，对拉得少的手臂乐观。$c = 1$ 是 Auer 等 2002 年的 `UCB1`，前 $T$ 步的期望 regret 不超过 $8\sum_a \ln T/\Delta_a + (1 + \pi^2/3)\sum_a \Delta_a$（求和跑遍次优手臂）。MCTS 的 UCT 在每个节点上把子节点当手臂用它'
  - 'Thompson sampling 给每只手臂的成功率一个 Beta 后验，每一步各抽一个数、拉最大的，选到一只手臂的概率等于它是最好的那只的后验概率。1111.1797 的作者说他们第一次证明了它的 regret 是对数的；1205.4217 证明伯努利手臂上它达到 Lai–Robbins 下界的渐近速度。本页的图上前 5000 步它的累计 regret 是 18.3，`UCB1` 是 122.9'
  - 'RLHF、RLVR 可以看成以题目为上下文、整条回答为手臂的上下文 bandit。回答的空间太大，几乎每条回答只出现一次，按次数给的探索奖励区分不了；探索主要靠采样温度、每道题采一组回答和保住熵。`XPO`（2405.21046）给在线 DPO 加一项探索奖励，`VPO`（2405.19320）用价值函数做乐观或悲观的正则'
stats:
  - { value: "222.7 / 122.9 / 18.3", label: "本页的 5 臂老虎机上前 5000 步的累计 regret：ε-greedy（ε = 0.1）、UCB（c = 1）和 Thompson sampling，固定种子、50 次运行的平均（示意）" }
  - { value: "0.04", label: "ε = 0.1 的 ε-greedy 在本页的老虎机上每一步至少多付的 regret，也就是 ε 乘各手臂差距的平均 0.4" }
  - { value: "718.3", label: "Auer 等 2002 年的定理 1 给本页的老虎机前 5000 步的上界，c = 1 的 UCB 在图里实际是 122.9（示意）" }
questions:
  - id: bandit-regret
    type: 概念
    q: 多臂老虎机里 regret 怎么定义？为什么固定 ε 的 ε-greedy 是线性 regret，纯贪心又会出什么问题？regret 最慢能按什么速度增长？
    a: |
      **定义。** $K$ 只手臂，拉手臂 $a$ 得到的 reward 期望是 $\mu_a$，最好的是 $\mu^* = \max_a \mu_a$，差距 $\Delta_a = \mu^* - \mu_a$。前 $T$ 步的 regret 是和一直拉最好的手臂相比少拿的期望 reward：

      $$
      \mathrm{Regret}_T = T\mu^* - \mathbb E\Big[\sum_{t=1}^{T} \mu_{a_t}\Big]
      $$

      按手臂归类，它等于 $\sum_a \Delta_a\, \mathbb E[N_T(a)]$，$N_T(a)$ 是前 $T$ 步拉 $a$ 的次数，所以 regret 由次优手臂被拉了多少次决定。这里用的是手臂的期望 $\mu_{a_t}$，不是实际拿到的 0 或 1，所以也叫伪 regret；本页的图画的是它在 50 次运行上的平均，是期望的一个估计。

      **固定 ε 是线性的。** 每一步以概率 ε 均匀乱拉，乱拉的那一步期望多付 $\sum_a \Delta_a / K$，所以每一步至少多付 $\varepsilon \sum_a \Delta_a / K$，累计起来和 $T$ 成正比。本页的老虎机上 $\sum_a \Delta_a = 0.8 + 0.6 + 0.4 + 0.2 = 2.0$，$K = 5$，ε = 0.1 时每步 0.04；图里 ε-greedy 第 2000 步到第 5000 步的累计 regret 从 104.1 涨到 222.7，斜率约 0.0395。让 ε 随时间变小可以改善，但要调好变小的速度。

      **纯贪心。** 只拉样本均值最大的，一只好手臂前几次碰巧得了 0，就可能再也不被拉。图里把 ε 拖到 0：估计从 0 开始、并列取编号小的，第一只手臂（μ = 0.1）被一直拉下去，每次运行都是 4000。UCB 的 $c$ 拖到 0 也是只看样本均值，50 次运行的平均是 123.3，和 $c = 1$ 的 122.9 差不多，可第 1 次运行的第一轮只有 μ = 0.3 那只得了 1，之后 4995 步都拉它，regret 是 2999。平均值把这种被锁死的运行藏起来了。

      **最慢多快。** Lai 和 Robbins 1985 年证明（这里按 Auer 等 2002 年的转述）：在一类合理的策略里，次优手臂 $a$ 被拉的次数渐近地至少是 $\ln T / \mathrm{KL}(\mu_a \,\|\, \mu^*)$，KL 是两个伯努利分布之间的 KL 散度。所以 regret 至少按 $\ln T$ 增长，前面的常数是 $\sum_a \Delta_a / \mathrm{KL}(\mu_a \,\|\, \mu^*)$，本页的老虎机上约 3.12。离最好的手臂越近越难分辨：μ = 0.7 那只的 $\mathrm{KL}(0.7 \,\|\, 0.9) \approx 0.154$，它一只就占了 1.30。
  - id: bandit-ucb-calc
    type: 计算
    q: UCB 的探索项从哪来？已经拉了 100 次，手臂 A 拉过 80 次、样本均值 0.60，手臂 B 拉过 20 次、样本均值 0.50，$c = 1$ 时选哪只？$c = 0.25$ 呢？本页的老虎机上 Auer 等的上界是多少，和图里的实际值差多少？
    a: |
      **从哪来。** reward 在 $[0, 1]$ 里时，Hoeffding 不等式给出 $P\big(\mu_a \ge \hat\mu_t(a) + u\big) \le e^{-2 N_t(a) u^2}$。取 $u = \sqrt{2\ln t / N_t(a)}$，右边是 $t^{-4}$，所以真实的均值以很高的概率不超过 $\hat\mu_t(a) + u$。拉上界最大的手臂叫「面对不确定性时乐观」：上界大，要么这只手臂真的好（利用），要么拉得少、区间宽（探索）；拉多了区间变窄，探索自己就停了。

      **算一步。** $\ln 100 \approx 4.605$，$2\ln 100 \approx 9.210$。

      - A：$0.60 + \sqrt{9.210/80} \approx 0.60 + 0.339 = 0.939$
      - B：$0.50 + \sqrt{9.210/20} \approx 0.50 + 0.679 = 1.179$

      $c = 1$ 时选 B，均值低一点，但只拉过 20 次，上界更高。$c = 0.25$ 时探索项变成四分之一，A 是 $0.60 + 0.085 = 0.685$，B 是 $0.50 + 0.170 = 0.670$，选 A。

      **上界。** Auer 等 2002 年的定理 1 说，$c = 1$ 时前 $T$ 步的期望 regret 不超过 $8\sum_a \ln T/\Delta_a + (1 + \pi^2/3)\sum_a \Delta_a$，求和跑遍次优手臂。本页的差距是 0.8、0.6、0.4、0.2，$\sum_a 1/\Delta_a \approx 10.417$，$\ln 5000 \approx 8.517$，第一项 $8 \times 8.517 \times 10.417 \approx 709.8$，加上 $(1 + \pi^2/3) \times 2.0 \approx 8.58$，约 718.3。图里 $c = 1$ 的 UCB 前 5000 步实际是 122.9，不到上界的五分之一。上界是对所有伯努利老虎机都成立的保证，常数很松；把 $c$ 拖到 0.5，regret 降到 35.8，可定理 1 是按 $c = 1$ 证的，这时不再适用。

      **别的写法。** Sutton & Barto 第 2 版式 2.10 写成 $c\sqrt{\ln t / N_t(a)}$，根号里没有 2，那里的 $c$ 是这里的 $\sqrt 2$ 倍。「Best-of-N、PRM 引导的 beam search 与 MCTS」那一页的 UCT 也是这种写法，在每个节点上把子节点当手臂。
  - id: bandit-ucb-ts
    type: 对比
    q: 对照本页「图示」一节，UCB 和 Thompson sampling 各怎样决定拉哪只手臂？两者在图里的累计 regret、拉最好的手臂的比例差多少？什么场合选哪个？
    a: |
      - **怎么选。** UCB 对每只手臂算一个置信上界，拉最大的；同样的历史一定选同一只，是确定的。Thompson sampling 给每只手臂的成功率一个后验，先验是 $\mathrm{Beta}(1, 1)$，成功 $S_a$ 次、失败 $F_a$ 次以后是 $\mathrm{Beta}(1 + S_a, 1 + F_a)$；每一步从每个后验各抽一个数，拉最大的。选到一只手臂的概率正好是「它是最好的那只」的后验概率，所以也叫概率匹配（probability matching）。
      - **探索从哪来。** UCB 的探索在探索项里，拉得少的手臂区间宽；Thompson sampling 的探索在抽样的随机性里，后验宽的手臂偶尔会抽出大数。两边都在不确定的时候给手臂机会，拉多了机会就小了。
      - **图里。** 默认 UCB、$c = 1$，前 5000 步的累计 regret 是 122.9，最好的手臂拉了 92.3%。切到 Thompson sampling 是 18.3 和 98.9%。步数拖到 100，UCB 是 20.5，Thompson sampling 是 9.0。UCB 的 $c$ 拖到 0.5 是 35.8，拖到 2 是 356.6，这个常数要调；Thompson sampling 没有探索常数，代价是要选先验、要能从后验里抽样。
      - **理论。** 两者都是对数 regret。1205.4217 证明伯努利手臂上 Thompson sampling 达到 Lai–Robbins 下界的渐近速度。`UCB1` 的上界里每只次优手臂的系数是 $8/\Delta_a$，下界的系数是 $\Delta_a / \mathrm{KL}(\mu_a \,\|\, \mu^*)$；由 Pinsker 不等式 $\mathrm{KL}(\mu_a \,\|\, \mu^*) \ge 2\Delta_a^2$，下界的系数不超过 $1/(2\Delta_a)$，上界比它大 16 倍以上。
      - **什么场合。** 一批请求要同时决定、反馈又有延迟时（比如推荐一次给很多用户出结果），UCB 在同一份历史上给每个请求算出同一只手臂，Thompson sampling 每次抽的不同，自然分散到几只手臂上。要确定、能复现、有显式的置信区间时用 UCB。reward 模型是神经网络时，两边都只能近似，一边近似后验，一边近似置信区间。Chapelle 和 Li（NeurIPS 2011）在模拟和真实数据上的实验说 Thompson sampling 很有竞争力，建议把它当作标准的基线。
  - id: bandit-llm
    type: 开放
    q: 把 RLHF、RLVR 看成 bandit，上下文、手臂和 reward 各是什么？LLM 的 RL 里探索靠什么，为什么按次数给的探索奖励用不上？有没有显式做探索的方法？
    a: |
      **对应。** 题目 $x$ 是上下文，整条回答 $y$ 是手臂，reward 模型或验证器给的分是 reward，没有状态转移，一轮就结束（「MDP、回报与 Bellman 方程」那一页）。和本页的老虎机比有三处不同：手臂是指数大的序列空间；所有题共用一个网络，在一道题上学到的会改变别的题；reward 模型本身有误差。

      **探索靠什么。**

      - 采样本身。温度大于 0 时每次生成都是从策略里抽样，GRPO、RLOO 每道题采一组回答，组里回答的差别就是探索。
      - 保住熵。熵塌缩以后一组回答几乎一样，组内的优势都接近 0，也就学不到东西，见「熵塌缩与 clip-higher」那一页。
      - 能力的边界。「RL 能否扩展推理能力：pass@k 之争」那一页讨论 RL 是在已有的路径上挪概率，还是真的采到了新路径；把 pass@k 当训练目标（2508.10751）是直接奖励一组回答里至少有一个对。

      **按次数给的奖励为什么用不上。** 经典的探索奖励按访问次数给，次数越少奖励越大，UCB 也是按次数。回答的空间大到几乎每条回答只出现一次，次数全是 1，奖励区分不了谁更新；要换成能泛化的「新颖度」，比如在嵌入空间里比距离，可新颖的回答不一定对，奖励它会把模型往奇怪的方向推。

      **显式的探索。** `XPO`（2405.21046）在在线 DPO 上做「一行改动」，加一项探索奖励；作者证明在自然的探索条件下它样本高效，不要求初始模型有好的覆盖，初步实验里比不探索的 DPO 变体更省样本。`VPO`（2405.19320）用价值函数给 reward 的最大似然估计加正则，一个符号决定对不确定性乐观还是悲观，同一个框架覆盖在线和离线的 RLHF，实验是摘要和对话。

      **追问：为什么 2026 年的工作不直接加新颖度奖励？** 2610.10536（只看了摘要）说给 RLVR 加强的新颖度奖励收效有限，还会降低模型的质量，因为可验证的 reward 只监督了模型知识和行为里很窄的一部分，这种退化很难恢复。它把两件事拆开：用新颖度奖励训几个探索策略，挑出正确、质量好的轨迹，蒸馏给一个不带新颖度奖励训练的学生，交替几轮；摘要说在 7 个数学 benchmark、两个模型族上，同样的墙钟预算下比 DAPO 好，pass@k 随 k 涨得更好。`TGRL`（2609.33589，只看了摘要）不加新的奖励，把一组回答分成低温和高温两半，用两半的 reward 之差估计探索的收益，再按两种温度下下一个 token 分布的 Jensen–Shannon 散度分到每个 token；摘要说不增加采样的预算，最多快 36% 达到同样的准确率。

      **追问：为什么优化「几次尝试里最好的那次」会带来探索？** 2606.00151（只看了摘要，实验在 MinAtar 和 Craftax 上，不是 LLM）说探索有用，是因为智能体会反复遇到相似的情形，有「重试」的机会。它按 $M$ 次采样里的最大回报评价策略，说优化这个「多次尝试取最大」的目标时探索自己就出现了，不需要显式的探索奖励，并推出把 $M$ 换成连续参数的 `RePPO`。reward 只有 0 和 1 时，$M$ 次里最大回报的期望就是 $M$ 次里至少对一次的概率，也就是 pass@$M$，和把 pass@k 当训练目标（2508.10751）是同一个目标。
  - id: bandit-code
    type: 手撕
    q: 用纯 Python 和 NumPy 实现 ε-greedy、`UCB1` 和伯努利手臂上的 Thompson sampling，跑一次老虎机并算累计 regret。怎么测它们写对了？
    a: |
      实现见本页「手撕」一节的 `exploration_bandits.py`，要点：

      - **ε-greedy**：先用一个随机数决定探不探索，探索时再用一个数均匀地选手臂；不探索时拉样本均值最大的，没拉过的算 0，并列取编号小的。
      - **`UCB1`**：前 $K$ 步每只拉一次，不然 $N_t(a) = 0$ 时要除以 0；之后的探索项是 $c\sqrt{2\ln t / N_t(a)}$，$t$ 是已经拉过的总次数。
      - **Thompson sampling**：后验是 $\mathrm{Beta}(1 + S_a, 1 + F_a)$，每一步每只手臂抽一个数。Beta 用两个 Gamma 的比值抽，Gamma 用 Marsaglia–Tsang 的方法（在区域外）。
      - **regret**：`np.cumsum` 累加每一步的 $\mu^* - \mu_{a_t}$，前面补一个 0，下标 $t$ 就是前 $t$ 步。

      **测试要查的。** `UCB1` 前 5 步正好把每只拉一次；后验的成功和失败没读反；ε = 0 时第一只手臂被一直拉下去；只有一只手臂时 regret 恒为 0；Gamma 和 Beta 抽样的均值和方差；种子 1 的第一次运行和 `src/lib/exploration-bandits.ts` 一步步一致（三种策略的读数和各手臂的次数）；图里 ε-greedy 和 `UCB1` 的平均；固定 ε 后半段的斜率约 0.04，`UCB1` 涨得慢得多；ε 小的前期慢、后期好；Thompson sampling 比 `UCB1` 低；Auer 等的上界和 Lai–Robbins 的常数。对数里用错次数、探索项少了 2、并列取编号大的、后验读反，这些都过不了测试。
related:
  - mdp-bellman
  - bon-beam-mcts
  - rl-reasoning-boundary
papers:
  - { title: "On the Likelihood that One Unknown Probability Exceeds Another in View of the Evidence of Two Samples", url: "https://doi.org/10.1093/biomet/25.3-4.285", year: 1933 }
  - { title: "Asymptotically efficient adaptive allocation rules", url: "https://doi.org/10.1016/0196-8858(85)90002-8", year: 1985 }
  - { title: "Finite-time Analysis of the Multiarmed Bandit Problem", url: "https://doi.org/10.1023/A:1013689704352", year: 2002 }
  - { title: "Analysis of Thompson Sampling for the multi-armed bandit problem", arxiv: "1111.1797", year: 2011 }
  - { title: "An Empirical Evaluation of Thompson Sampling", url: "https://proceedings.neurips.cc/paper_files/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html", year: 2011 }
  - { title: "Thompson Sampling: An Asymptotically Optimal Finite Time Analysis", arxiv: "1205.4217", year: 2012 }
  - { title: "A Tutorial on Thompson Sampling", arxiv: "1707.02038", year: 2017 }
  - { title: "Reinforcement Learning: An Introduction (2nd edition)", url: "http://incompleteideas.net/book/the-book-2nd.html", year: 2018 }
  - { title: "Value-Incentivized Preference Optimization: A Unified Approach to Online and Offline RLHF", arxiv: "2405.19320", year: 2024 }
  - { title: "Exploratory Preference Optimization: Harnessing Implicit Q*-Approximation for Sample-Efficient RLHF", arxiv: "2405.21046", year: 2024 }
  - { title: "Pass@k Training for Adaptively Balancing Exploration and Exploitation of Large Reasoning Models", arxiv: "2508.10751", year: 2025 }
  - { title: "Emergence of Exploration in Policy Gradient Reinforcement Learning via Retrying", arxiv: "2606.00151", year: 2026 }
  - { title: "TGRL: Temperature-Grouped Reinforcement Learning for Efficient Exploration in LLMs", arxiv: "2609.33589", year: 2026 }
  - { title: "Decoupling Exploration from Optimization in RLVR", arxiv: "2610.10536", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import BanditExplorer from '@/components/viz/BanditExplorer';

## 直觉

多臂老虎机（multi-armed bandit）只有一个状态。每一步从 $K$ 只手臂里选一只拉，拿到一个随机的 reward，各只手臂的期望 $\mu_a$ 事先不知道。一直拉目前看起来最好的手臂（利用），可能错过拉得太少、其实更好的那只；多拉不熟的手臂（探索），又要在较差的手臂上付代价。它是「MDP、回报与 Bellman 方程」那一页的 MDP 去掉了状态转移，只剩下探索和利用的取舍。

三种常见的做法各有思路。ε-greedy 拿出固定比例的步数乱拉；UCB（Upper Confidence Bound）对拉得少的手臂乐观，按置信上界选；Thompson sampling（Thompson 1933 年提出）按「这只手臂是最好的」的后验概率去拉。

<mark>regret 是比一直拉最好的手臂少拿的期望 reward，等于每只次优手臂被拉的次数乘它的差距。固定 ε 的 ε-greedy 是线性 regret；UCB 和 Thompson sampling 让次优手臂的次数只按 ln T 增长，Lai–Robbins 下界说在每个问题上都不太差的策略渐近地不能更慢。</mark>

## 图示

<BanditExplorer client:visible />

默认是 UCB、$c = 1$、5000 步：主色的曲线是 50 次运行平均的累计 regret，三条灰线是参照。切到 ε-greedy，ε = 0.1 的曲线后半段是一条斜线；把 ε 拖到 0，第一只手臂被一直拉下去，regret 是 4000。切到 Thompson sampling，曲线后面几乎是平的，右边最好的手臂占了 98.9%。步数拖到 100，UCB 的曲线一开始最陡，因为前 5 步要先把每只手臂拉一次。

## 推导

**regret 的分解。** 第 $t$ 步拉了 $a_t$，比拉最好的手臂少拿 $\Delta_{a_t}$（期望）。按手臂归类，前 $T$ 步一共少拿：

$$
\mathrm{Regret}_T = \sum_a \Delta_a\, \mathbb E[N_T(a)]
$$

所以只要控制住每只次优手臂被拉的次数。

**UCB 什么时候不再拉一只次优手臂。** 设 $u_t(a) = \sqrt{2\ln t / N_t(a)}$。两只手臂的区间都没出错时（出错的概率按 $t^{-4}$ 衰减），次优手臂的上界不超过 $\mu_a + 2u_t(a)$，最好的手臂的上界不低于 $\mu^*$。前者小于后者、也就是 $2u_t(a) < \Delta_a$ 时它就不会被选，换成次数是：

$$
N_t(a) > \frac{8 \ln t}{\Delta_a^2}
$$

所以 $\mathbb E[N_T(a)]$ 大约是 $8\ln T/\Delta_a^2$ 加一个常数，乘上 $\Delta_a$ 就是 Auer 等的上界里的 $8\ln T/\Delta_a$。

**Thompson sampling 的后验。** 记手臂 $a$ 到目前为止成功 $S_a$ 次、失败 $F_a$ 次。Beta 是伯努利的共轭先验：先验 $\mathrm{Beta}(\alpha, \beta)$，看到一次 1 变成 $\mathrm{Beta}(\alpha + 1, \beta)$，看到一次 0 变成 $\mathrm{Beta}(\alpha, \beta + 1)$。从 $\mathrm{Beta}(1, 1)$ 起，每一步抽：

$$
\theta_a \sim \mathrm{Beta}(1 + S_a,\ 1 + F_a)
$$

再拉 $\theta_a$ 最大的那只。后验的方差大约是 $\mu_a(1 - \mu_a) / N_t(a)$，拉得越多越窄，抽出来的数越接近样本均值。reward 不是伯努利、后验没有闭式的情形，见 Russo 等的教程（1707.02038）。

**下界。** Lai–Robbins 下界里 regret 的常数是 $\sum_a \Delta_a / \mathrm{KL}(\mu_a \,\|\, \mu^*)$，本页的老虎机上约 3.12，乘上 $\ln 5000$ 约 26.6。图里 Thompson sampling 前 5000 步是 18.3，比它还低，这不矛盾：下界说的是 $T \to \infty$ 时 regret 除以 $\ln T$ 的极限，有限的 $T$ 上还有低阶项。下界也只对「在每个问题上 regret 都比 $T$ 的任何正数次幂涨得慢」的策略成立，不然一直拉第一只手臂的策略在第一只恰好最好的问题上 regret 是 0。

<Callout type="warn">
图里的读数是固定种子、50 次运行的平均，是期望 regret 的一个估计，不是精确的期望；换一组种子，数会变。$c = 0$ 时平均是 123.3，单次运行却可以是 2999，平均值下面的方差可以很大。
</Callout>

## 手撕

纯 Python + NumPy：`epsilon_greedy`、`ucb1`、`thompson_bernoulli` 是三种策略，`run_bandit` 按和本页的图一样的顺序取随机数跑一次（随机数是 `mulberry32.py`，Beta 抽样在区域外），`regret` 用 `np.cumsum` 算累计的伪 regret，`auer_bound` 和 `lai_robbins` 是上界和下界的常数。测试检查图里的读数、`UCB1` 先把每只手臂拉一次、只有一只手臂时 regret 为 0，以及线性和对数的增长。

<AnnotatedCode src="rl-basics/exploration_bandits.py" region="main" />
```

`summary`、`keyPoints`、`stats` 是纯文本（D49），`stats` 第一条和第三条的数是本页的图算出来的，标「固定种子、50 次运行的平均」和「示意」。题目里的图示引用写「本页「图示」一节」，别的页面写「「标题」那一页」；对比题 `bandit-ucb-ts` 以「对照本页「图示」一节，」开头。记号按 E6：$K$ 是手臂数，$N_t(a)$ 是到第 $t$ 步为止拉手臂 $a$ 的次数，$c$ 是探索系数，$\Delta_a$ 是差距；LLM 的动作写 $y_t$（`bandit-llm` 里一条回答是 $y = (y_1, \dots, y_T)$）。新登记的 `UCB` 在「直觉」里第一次出现时写了全称；`UCB1` 只在反引号里（词表登记的是 `UCB`，正则会把 `UCB1` 整个抓出来），`XPO`、`VPO`、`ExpDis`、`TGRL`、`RePPO` 也只在反引号里。两个 ReMax 不混（前沿文件 E12）：2606.00151 的目标写「多次尝试取最大」，不写它自己起的名字；reward 只有 0 和 1 时它就是 pass@$M$，这一句是按定义推的，不是摘要的话。2026 年 6 月以后的 2606.00151、2609.33589、2610.10536 只出现在 `bandit-llm` 的两个「**追问…」段里（E11），写了「只看了摘要」。`papers` 里 5 条 `url`（Thompson 1933、Lai & Robbins 1985、Auer 等 2002、Chapelle & Li 2011、Sutton & Barto 第 2 版 2018）按年份放在 arXiv 的条目之间。

- [ ] **Step 9: 词表**

`src/data/glossary.ts`，列表的最后（Task 4 加的 `SARSA` 后面）：

原文：

```ts
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
    {
      term: 'UCB',
      full: 'Upper Confidence Bound',
      zh: '置信上界',
      desc: '多臂老虎机里拉样本均值加探索项最大的手臂，探索项随拉的次数变小，对拉得少的手臂乐观。探索项是 √(2 ln t / N) 时就是 Auer 等的版本；MCTS 里的 UCT 在每个节点上把子节点当手臂用它。',
      topic: 'exploration-bandits',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

- [ ] **Step 10: bon-beam-mcts 指过来，互为 related**

`src/content/topics/reasoning/bon-beam-mcts.mdx`，`search-uct-calc` 的答案的第一句：

原文：

```mdx
      UCT 是平均价值加上探索项：
```

改成：

```mdx
      UCT 来自多臂老虎机的 UCB，把一个节点的子节点当成一组手臂，见「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」那一页。UCT 是平均价值加上探索项：
```

`src/content/topics/reasoning/bon-beam-mcts.mdx`：

原文：

```yaml
related: [test-time-scaling, self-consistency, prm-orm]
```

改成：

```yaml
related: [test-time-scaling, self-consistency, prm-orm, exploration-bandits]
```

`reviewed`、`updated` 不改（被改的已有页面都不改这两项）。这一页的 `UCB` 现在是登记过的缩写，弹出的词条指向本页（E2E 里断言）。

- [ ] **Step 11: rl-reasoning-boundary 指过来，互为 related**

`src/content/topics/reasoning/rl-reasoning-boundary.mdx`，`passk-expand` 的答案里讲玩具模型的限制的那一段：

原文：

```mdx
要么探索真的采到了新的路径。
```

改成：

```mdx
要么探索真的采到了新的路径。探索的经典做法见「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」那一页。
```

`src/content/topics/reasoning/rl-reasoning-boundary.mdx`：

原文：

```yaml
related: [r1-style-rl, entropy-collapse, rl-scaling]
```

改成：

```yaml
related: [r1-style-rl, entropy-collapse, rl-scaling, exploration-bandits]
```

`reviewed`、`updated` 不改。

- [ ] **Step 12: mdp-bellman 指过来，互为 related**

`src/content/topics/rl-basics/mdp-bellman.mdx`，`mdp-llm` 的答案里讲上下文 bandit 的一句：

原文：

```mdx
没有状态转移，一轮就结束。
```

改成：

```mdx
没有状态转移，一轮就结束。这时只剩探索和利用的取舍，见「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」那一页。
```

`src/content/topics/rl-basics/mdp-bellman.mdx`，Task 4 加的 `related` 末尾：

原文：

```yaml
  - td-q-learning
papers:
```

改成：

```yaml
  - td-q-learning
  - exploration-bandits
papers:
```

`tests/e2e/mdp-bellman.spec.ts` 不用改：它只断言指向 td-q-learning 的链接有 1 个，本页的 spec 断言 mdp-bellman 指回本页。

- [ ] **Step 13: README**

`README.md`，联动 key 的清单（Task 4 加的 td-q-learning 那一条后面）：

原文：

```markdown
；mlp-backprop 的计算图节点
```

改成：

```markdown
；exploration-bandits 的 `eps`、`ucb`、`ts`（可调图里那种策略的曲线、横条和读数，对应 `exploration_bandits.py` 里随机探索、算置信上界和从后验抽样的那一行；当前设置的曲线、横条和第一行读数跟着策略换 key）；mlp-backprop 的计算图节点
```

`README.md`，现有的解法（Task 4 加的 `rl-basics/td_q_learning.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`rl-basics/exploration_bandits.py`（5 只伯努利手臂上的 ε-greedy、UCB 和 Thompson sampling，Beta 用 Marsaglia–Tsang 的 Gamma 抽样，伪 regret，Auer 等的上界和 Lai–Robbins 的常数，纯 Python + NumPy；测试检查 UCB 先把每只手臂拉一次、后验的成功和失败没读反、ε = 0 时一直拉第一只手臂、只有一只手臂时 regret 为 0、抽样的均值和方差、和 exploration-bandits 的图逐步一致的第一次运行和平均、固定 ε 的线性增长和 UCB 的慢得多的增长，以及上界和下界的常数）、`coding/mlp_backprop.py`（NumPy
```

- [ ] **Step 14: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/exploration-bandits.spec.ts tests/e2e/mdp-bellman.spec.ts tests/e2e/bon-beam-mcts.spec.ts tests/e2e/rl-reasoning-boundary.spec.ts`
Expected：`80 page(s) built`（多了本页）；`54 passed`（本页 16、mdp-bellman 16、bon-beam-mcts 10、rl-reasoning-boundary 12）。

- [ ] **Step 15: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  102 passed (102)`、`Tests  825 passed (825)`；pytest `590 passed`；`80 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`590 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1091 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 107、对比 65、计算 60、开放 68、手撕 54，共 354 题。

Run: `grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文" src/content/topics/rl-basics solutions/rl-basics`
Expected：没有输出。

不写的缩写（`UCB` 这个任务登记了；`UCB1` 只在反引号里）：

```bash
P="PG|IS|MC|ESS|OOD|EOS|NPG|PMD|CPI|GPI|DP|MLE|BC|POMDP|CG|MAB|PDL|DDQN|PI|VI|II|III|IV"
grep -nwE "$P" src/content/topics/rl-basics/exploration-bandits.mdx solutions/rl-basics/exploration_bandits.py solutions/rl-basics/test_exploration_bandits.py tests/e2e/exploration-bandits.spec.ts | grep -v "{ title:"
grep -n "UCB1" src/content/topics/rl-basics/exploration-bandits.mdx | grep -v '`UCB1`'
git diff -U0 -- src/content/topics/reasoning/bon-beam-mcts.mdx src/content/topics/reasoning/rl-reasoning-boundary.mdx src/content/topics/rl-basics/mdp-bellman.mdx src/data/glossary.ts README.md | grep "^+" | grep -wE "$P"
```

Expected：三条都没有输出。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-basics/exploration-bandits.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`exploration-bandits.mdx [] [] True` 和 `[]`。本页答案里 2026 年 6 月以后的 id 只有 `bandit-llm` 的两个追问里的 2606.00151、2609.33589 和 2610.10536（人工看一遍）。

- [ ] **Step 16: 量表格、公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do for p in rl-basics/exploration-bandits/ reasoning/bon-beam-mcts/ reasoning/rl-reasoning-boundary/ rl-basics/mdp-bellman/; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s node .superpowers/sdd/tools/measure.mjs $p; done; done`
Expected（两种配色一样）：本页 `[1280 …] tables=[] displays=4 cut=0 minDisplaySlack=505 pageOverflow=0`、`[390 …] pageOverflow=0 scrollingDisplays=0`；bon-beam-mcts `tables=[{"cw":760,"nat":626,"slack":134}] displays=7 cut=0 minDisplaySlack=467`、390 下 `scrollingDisplays=0`；rl-reasoning-boundary `tables=[] displays=7 cut=0 minDisplaySlack=449`、390 下 `scrollingDisplays=0`；mdp-bellman 和 Task 2 一样（`minDisplaySlack=426`）。加的几句都在正文里，不碰公式和表格。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs rl-basics/exploration-bandits/ reasoning/bon-beam-mcts/ reasoning/rl-reasoning-boundary/ rl-basics/mdp-bellman/`
Expected：`[1280]` 行：本页、rl-reasoning-boundary、mdp-bellman 都是 `scrollingPre=[] scrollingAc=[]`；bon-beam-mcts 是 `scrollingPre=[] scrollingAc=[{"i":0,"over":68}]`，是旧页原来就有的 AnnotatedCode 滚动（D62 的全站清单，本任务只改这一页的文字）。390 下本页 `scrollingAc=[{"i":0,"over":294}]`，各页的 AnnotatedCode 和答案里的 `pre` 在自己的框里滚动，可以接受。演练时本页的 4 个公式在 390 下的余量都不是负的（「直觉」里没有公式；`bandit-regret` 的答案里那一个只写 $\mathrm{Regret}_T = \sum_a \Delta_a\, \mathbb E[N_T(a)]$，前一半写在正文里，写成一个公式时 390 下超出 55px）。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 17: 人工看一遍**

1280 和 390、浅色和深色各看一遍：默认是 UCB、$c = 1$、5000 步；左边当前设置是粗的主色曲线，和 UCB 的灰色实线参照重合，ε-greedy 是灰色虚线、Thompson sampling 是灰色点线，曲线末端有一个主色的点；右边 5 根横条最上面是 μ = 0.9，它是主色，别的是淡一些的主色，比例数字在横条右边、不出框；图例两行四项之间留着空，不压字。切到 ε-greedy、ε 拖到 0：曲线是一条斜线到 4000，最下面一根横条拉满、写 100.0%。切到 Thompson sampling、步数拖到 100：曲线最低，读数 9.0。390 下读数会折行，图里的字按 viewBox 缩放。正文的公式在 390 下都不横向滚动。bon-beam-mcts 的 `search-uct-calc` 展开以后，第一句的 `UCB` 有词条下划线，点开指向本页。

- [ ] **Step 18: 提交**

```bash
git add solutions/rl-basics/exploration_bandits.py solutions/rl-basics/test_exploration_bandits.py src/content/topics/rl-basics/exploration-bandits.mdx tests/e2e/exploration-bandits.spec.ts src/data/glossary.ts src/content/topics/reasoning/bon-beam-mcts.mdx src/content/topics/reasoning/rl-reasoning-boundary.mdx src/content/topics/rl-basics/mdp-bellman.mdx README.md
git commit -m "feat: exploration-bandits topic, the third page of the rl-basics module, with regret as gaps times pulls, linear regret for fixed-ε ε-greedy (at least 0.04 a step here) and the arm greedy locks onto, UCB and why a suboptimal arm stops being pulled after 8 ln t / Δ² pulls (the bound of Auer et al. is 718.3 at step 5000, the figure 122.9), Thompson sampling from Beta posteriors (18.3), the Lai–Robbins lower bound and why a finite run can sit below it, UCB against Thompson sampling on the figure, RLHF and RLVR as contextual bandits and why count-based bonuses do not carry over to LLM responses, and ε-greedy, UCB1, Thompson sampling, the pseudo-regret and the Lai–Robbins constant in pure Python and NumPy on the mulberry32 twin, tests and E2E; register UCB; mdp-bellman, bon-beam-mcts and rl-reasoning-boundary point here and are related both ways"
```

---

## 依赖已有页面的原文

下面 11 条原文在 9a 开始以前就在仓库里，一共用了 19 次：
- 5 条是前几批的计划写的共享位置，用了 13 次：README 里 9 次（图组件清单、联动 key 清单、现有的解法三条各 3 次），`src/data/glossary.ts` 的词条列表末尾 3 次、`RL` 那一条 1 次（Task 2）。
- 1 条是 `TD` 那一条（第 1 批写的），用 1 次（Task 4）。
- 1 条在第 2 批的页面上，用 1 次：ppo-clip-gae 的「回答的最后一个 token 之后 $V = 0$。优势是 TD 误差的加权和」（Task 4）。
- 4 条在第 3 批的页面上，各用 1 次：bon-beam-mcts 的「UCT 是平均价值加上探索项：」和 `related`，rl-reasoning-boundary 的「要么探索真的采到了新的路径。」和 `related`（Task 6）。
- 8d 改过的 README 清单只当插入的位置用（清单里最后一条的前面），不锚 8d 写的条目。

计划作者在 `2930635` 上逐条确认过，每条都恰好出现一次。同一条原文用了几次的（README 的三条、词条列表末尾），每次插入以后原文还是恰好一次、位置不变，后面的任务照样对得上。

分支在 9a 开始前还可能有只改措辞的提交。开始前在本分支上跑一遍，每行都应该打印 `1`：

```bash
grep -cF '  - `MlpBackpropStepper`（' README.md
grep -cF '；mlp-backprop 的计算图节点' README.md
grep -cF '、`coding/mlp_backprop.py`（NumPy' README.md
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("  ],\n  ignore: [\x27KB\x27, \x27MB\x27, \x27GB\x27, \x27TB\x27],"))'
grep -cxF "    { term: 'RL', full: 'Reinforcement Learning', zh: '强化学习', desc: '策略和环境交互、根据 reward 更新策略。LLM 里一个回答就是一条轨迹，每个 token 是一步动作。' }," src/data/glossary.ts
grep -cxF "    { term: 'TD', full: 'Temporal Difference', zh: '时序差分', desc: '用下一步的估计来更新这一步的估计。TD 误差 δ_t = r_t + γV(s_{t+1}) − V(s_t)，GAE 把它按 (γλ) 的幂次加权求和得到优势。' }," src/data/glossary.ts
grep -cF '回答的最后一个 token 之后 $V = 0$。优势是 TD 误差的加权和' src/content/topics/alignment-rl/ppo-clip-gae.mdx
grep -cxF '      UCT 是平均价值加上探索项：' src/content/topics/reasoning/bon-beam-mcts.mdx
grep -cxF 'related: [test-time-scaling, self-consistency, prm-orm]' src/content/topics/reasoning/bon-beam-mcts.mdx
grep -cF '要么探索真的采到了新的路径。' src/content/topics/reasoning/rl-reasoning-boundary.mdx
grep -cxF 'related: [r1-style-rl, entropy-collapse, rl-scaling]' src/content/topics/reasoning/rl-reasoning-boundary.mdx
```

有一条打印 `0`（或大于 `1`）时，按下面对应的一条处理：意思不变、位置不变，只把原文换成文件里现在的写法；改了什么记进「9a 决定」。

1. **README 图组件清单**（Task 1、3、5）：三条新的组件说明都加在 `MlpBackpropStepper` 那一条前面（清单里最后一个图组件，8d 加的 `MoeInferenceExplorer` 那一条后面），按 Task 1、3、5 的顺序。对不上时，加在清单最后一条图组件的前面。
2. **README 联动 key 清单**（Task 2、4、6）：都加在「；mlp-backprop 的计算图节点」前面（清单里最后一个页面，8d 加的 moe-inference 一段后面），按 Task 2、4、6 的顺序。对不上时，加在清单最后一个页面的前面，句号不动。
3. **README「现有的解法」**（Task 2、4、6）：都加在 `、`coding/mlp_backprop.py`（NumPy` 前面（8d 加的 `inference/moe_inference.py` 后面）。对不上时，加在最后一个 `inference/` 解法的后面。
4. **`src/data/glossary.ts` 词条列表的末尾**（Task 2、4、6）：`MDP`，`DQN`、`SARSA`，`UCB` 依次加在词条数组的最后一条（8d 加的 `EP`）后面、`],` 之前。`ignore` 那一行变了时，同样加在数组的 `],` 前面；某个缩写已经登记时不重复加，只确认它的 `topic` 是本计划写的那一页（开始前的检查已经确认这四个都没登记）。
5. **`RL` 那一条**（Task 2）：在这一条的 `desc` 后面加 `, topic: 'mdp-bellman'`（写在 `}` 前面，和 Task 2 的改成一样）。`desc` 被改写时，照样加在 `RL` 词条的最后一个字段后面；`RL` 已经有 `topic` 时，改成指向 mdp-bellman，并把这件事写进「9a 决定」（原来指向的那一页上 RL 的弹出框会换链接）。
6. **`TD` 那一条**（Task 4）：同样在 `desc` 后面加 `, topic: 'td-q-learning'`。`TD` 已经有别的 `topic` 时，改成 td-q-learning，并写进「9a 决定」（ppo-clip-gae 上 TD 的弹出框会换链接）。
7. **ppo-clip-gae 的「回答的最后一个 token 之后 $V = 0$。优势是 TD 误差的加权和」**（Task 4，第 2 批，等用户审）：「推导」里「**GAE。** 一步的 TD 误差 …」那一段，在「回答的最后一个 token 之后 $V = 0$。」后面插一句指向 td-q-learning（Task 4 里的原文和改成）。这一段被改写时，加在 GAE 那一段讲完 TD 误差的定义之后、递推公式之前。`related`、`reviewed`、`updated` 都不动。
8. **bon-beam-mcts 的「UCT 是平均价值加上探索项：」**（Task 6，第 3 批）：`search-uct-calc` 的答案的第一行，前面加一句「UCT 来自多臂老虎机的 UCB……」。这一行被改写时，加在这道题的答案讲 UCT 公式的那一句前面，新加的一句里不要再有全角冒号。`reviewed`、`updated` 不动。
9. **bon-beam-mcts 的 `related`**（Task 6）：在现有的列表最后加 `exploration-bandits`（加完是 4 个）。
10. **rl-reasoning-boundary 的「要么探索真的采到了新的路径。」**（Task 6，第 3 批）：`passk-expand` 的答案里讲玩具模型的限制的那一句后面加一句指向 exploration-bandits。这一句被改写时，加在讲「只靠挪概率挪不出来、要么探索采到新路径」的那一句后面。`reviewed`、`updated` 不动。
11. **rl-reasoning-boundary 的 `related`**（Task 6）：在现有的列表最后加 `exploration-bandits`（加完是 4 个）。

另外 5 处原文是本计划写的，照抄前面的任务就一定对得上：Task 4 改 Task 2 写的 mdp-bellman 的「都不知道时只能从采样的经验里估计。」一句、`papers:` 前面的位置和 `tests/e2e/mdp-bellman.spec.ts` 的 `#related a` 那一行；Task 6 改 mdp-bellman 的「没有状态转移，一轮就结束。」一句和 Task 4 加的 `related`。

## 已知的取舍

- **对比题（Design decision 1，E13）。** 三页都是 Stepper 或 Explorable 页，也各写了一道对比题（`mdp-pi-vi`、`tdq-mc-td`、`bandit-ucb-ts`），照 6a–8d 的做法。用户不同意时，把它们的 `type` 改成「概念」、题干去掉「对照本页「图示」一节，」，对应 spec 里 `.qi__fig` 和 `data-type="对比"` 的计数改成 0；三道都改时题库变成概念 110、对比 62。
- **随机的两张图是一次固定种子的平均（Design decision 5）。** 随机游走 100 次、老虎机 50 次运行的平均只是期望的估计，换一组种子读数会变；图注、`Callout` 都写了。Thompson sampling 的 50 次平均只由 Vitest 锁，pytest 只比 5 次 × 1000 步（Python 每一步要抽 10 个 Gamma，50 次 × 5000 步在演练机上约 4 秒，整个 pytest 才 8 秒左右）。
- **TS 和 Python 的浮点。** 正态用 Box–Muller（`Math.log`、`Math.cos` 和 Python 的 `math.log`、`math.cos`），两边的实现可能在最后一位上不同；演练时种子 1 的第一次运行在 Node 25 和两种 Python 上逐步一致，测试锁的数只到小数点后一位到三位。要是某个平台上 Thompson sampling 的某一步因为最后一位翻了接受与否，第一次运行的 17.6、`[6, 12, 12, 4, 4966]` 会变，平均的 18.3 几乎不变；这时只把第一次运行的断言改成范围。
- **老虎机的横轴是线性的（Design decision 7）。** 和前沿文件 A3 写的对数轴不同，记进「9a 决定」。
- **td-q-learning 的 $y$（Design decision 6）。** 那一页的 $y$ 是 Q-learning、DQN 回归的目标，不是 LLM 的 token；那一页不写 LLM 的 token，所以不冲突。
- **Lai–Robbins 下界只读了转述。** 页面按 Auer 等第 236 页的转述写，并写明「这里按 Auer 等 2002 年的转述」；1985 年的原文没有读。
- **Sutton & Barto 的页码。** 「核对过的数字」里的书页码按作者网站上 2020 年修订的 PDF 数；页面里只写章节和式子、例子的编号，不写页码。
- **只读了摘要的论文（Design decision 17）。** 2026 年 6 月以后的 6 篇都只在面试追问里，措辞照摘要；2603.23355、2510.00194、2405.21046、2405.19320 也只读了摘要，正文里写的都是摘要的话。
- **旧页的 AnnotatedCode 在 1280 上滚动。** bon-beam-mcts 68px、ppo-clip-gae 136px，都是改动之前就有的（D62 的全站清单），本计划只改这几页的文字和 `related`，不碰代码。ppo-clip-gae 390 上原来就有两个横向滚动的公式。
- **9b、9c 和别的模块还不存在。** 三页里讲策略梯度、actor-critic、重要性采样、on-policy 与 off-policy、信任域、最大熵 RL 的地方只写纯文字，不加链接（Design decision 10）；9b、9c 写好以后再换成链接。ppo-clip-gae 的 `related` 最后一个位置留给 9b 的 actor-critic。
- **演练的日志和本计划的备份在同一个目录。** `.superpowers/sdd/9a-logs/` 里已经有计划作者的日志和快照；执行时的备份文件名（`*.py.bak`、`*.ts.bak`、`*.tsx.bak`）和它们不冲突。

## Self-review

- **覆盖：** 前沿文件 D 表第 1–3 行的知识点、order、图、手撕、题数都有对应的任务（Task 1–6）；D 节之后「9a」一条的反向链接（ppo-clip-gae、bon-beam-mcts、rl-reasoning-boundary）在 Task 4 和 Task 6；建议的 `related`（mdp-bellman 和 td-q-learning、exploration-bandits 互指，exploration-bandits 和 bon-beam-mcts、rl-reasoning-boundary 互指）在 Task 4、6；共用的随机数生成器在 Task 3、4，两边测试成对；缩写（登记四个，`RL`、`TD` 改 `topic`，不写 E5 列的那些）在 Task 2、4、6 和每个任务的缩写检查里；记号（E6）在 Design decision 6 和三页的内容里；[记忆] 的条目都在「核对过的数字」里；E4、E5、E6、E7、E8、E11–E14、E16 都在 Design decisions 里有对应的一条；「8a」到「8d 审核后确认的事实」在 Global Constraints 和各任务里。
- **占位：** 计划里没有「TBD」「待补」；每个新文件都给了完整内容，每处修改都有原文和改成。
- **一致性：** 联动 key 在图（`src/lib/`、组件）、单元测试、解法的 `@hl`、MDX 的图注、E2E、README 里写法一致（`vi`、`res`、`greedy`、`leaf`、`backup`；`mc`、`td`、`trace`；`eps`、`ucb`、`ts`）。TS 和 Python 是同一组规则，测试锁定的数相同：网格的 $V_1$、$V_2$、第 24 轮和树的倒推；随机游走第 100 回合的 RMS 和第一个回合的手算结果；老虎机种子 1 的第一次运行和 ε-greedy、UCB 的平均。
- **数字：** 每个任务的 Vitest、pytest、页面、E2E、题库数字和「预期的数字」一节一致，增量逐个任务对过（14 + 14 + 11 个单元测试，9 + 12 + 12 个 pytest，三页的 spec 各 8 个 × 2 个项目加 samples 2 个，Task 2 多一个模块页，6 + 6 + 5 道题）。
- **重放：** 计划的文字在 `2930635` 的一份新副本上从 Task 1 重放到 Task 6，每个任务的提交信息和演练树一样，最后的 tree 和演练树逐字节相同（见「9a 决定」）。
