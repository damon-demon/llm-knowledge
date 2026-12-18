# Plan 9c：重要性采样、on-policy 与 off-policy、TRPO 与自然梯度、熵正则与 KL 正则 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第二阶段第 6 批（D100：`rl-basics` → `rl-gym` → `pretraining`）的第三份计划，也是 `rl-basics` 模块三份计划（9a、9b、9c）的最后一份。9c 写 order 7–10 的四页：重要性采样、on-policy / off-policy 与 offline RL、TRPO 与自然梯度、熵正则与 KL 正则的最优策略，共 20 题。四页处理同一件事：数据不是当前策略采的，以及策略一步能走多远。顺序是重要性权重 → 三种设置 → 用 KL 限制步长 → KL 正则的目标（前沿文件 D 节之后「9c」一条，E7）。另外按前沿文件 D 节的「9c」一条，从 train-inference-mismatch、kl-estimators、grpo-variants、rl-scaling、dpo-variants、entropy-collapse、ppo-clip-gae、ppo-dpo-grpo 和 9a、9b 的六页各加一句指过来；kl-estimators、entropy-collapse、rl-scaling、dpo-variants、td-q-learning、mdp-bellman、exploration-bandits、policy-gradient 的 `related` 双向加上 9c 的页（被改的页面都是 `reviewed: false`）。

本计划登记两个缩写：`TRPO`（`topic: 'trust-region'`，Task 6）和 `SAC`（`topic: 'maxent-rl'`，Task 8）。做完以后 rl-basics 模块有 10 个知识点、53 道题，首页「RL 基础」的卡片是「10 个知识点 · 53 题」，「手撕代码」是「67 个知识点 · 65 题」。约定见 `.superpowers/sdd/batch1-conventions.md`；本计划的决定追加在那里的「9c 决定」一节（计划作者已经先写好了一版，执行时按实际情况更新）。本计划写成后放在 `docs/superpowers/plans/2026-12-17-plan-9c-offpolicy-trust-maxent.md`。

| 知识点 | order | 图 | 手撕 | 题数 |
|---|---|---|---|---|
| `importance-sampling`（重要性采样：无偏、方差与截断） | 7 | Explorable（`ImportanceExplorer`，示意）：一道题、3 个一步生成完的回答，只有 y₃ 对；目标策略 (0.1, 0.3, 0.6)，行为策略随偏移 $s$ 从它移向 (0.5, 0.3, 0.2)，截断阈值 $C$；上面是 π 和 μ 的柱，左下是 10 个样本平均时截断的均方误差、偏差平方、方差和不截断、加权的均方误差，右下是 $T$ 步连乘的方差 $(1+\chi^2)^T - 1$ 和有效样本量的比例 $(1+\chi^2)^{-T}$ | 必做，NumPy：`importance_sampling.py`（`chi2`、`ordinary_is`、`weighted_is`、`truncate_weights`、`truncated_is`、`ess`、`trajectory_weights`、`full_trajectory_is`、`per_decision_is`） | 5 |
| `on-off-policy`（on-policy、off-policy 与 offline RL） | 8 | Compare（`OnOffPanel` × 4，静态）：on-policy、PPO 多步更新、经验回放、offline 四个面板，每个面板画 8 次更新各用了哪个策略版本采的数据；下面是维度表（数据从哪来、要不要重要性权重、靠什么修正、LLM 里的例子、典型的失败） | 可选，NumPy：`on_off_policy.py`（`q_values`、`bellman_targets`、`offline_q_learning`、`cql_penalty`、`cql_penalty_grad`、`cql_q_learning`、`greedy`） | 5 |
| `trust-region`（TRPO、自然梯度与 PPO 的由来） | 9 | Explorable（`TrustRegionExplorer`，示意）：两步的玩具 MDP，第一步的动作决定进 s₁ 还是 s₂；方向（普通梯度 / 自然梯度）和步长 $\eta$ 两个滑块；上面是三个状态上新旧策略的柱，下面是真实提升、代理目标、TRPO 的下界和 PPO 的 clip 代理随 $\eta$ 的曲线，标出平均 KL 等于 $\delta = 0.01$ 的一步 | 可选，NumPy：`trust_region.py`（`softmax_fisher`、`fisher_vector_product`、`conjugate_gradient`、`mean_kl`、`surrogate`、`natural_gradient_step`、`trpo_step`） | 5 |
| `maxent-rl`（熵正则、soft Bellman 与 KL 正则的最优策略） | 10 | Explorable（`MaxEntExplorer`，示意）：一道题、5 个回答，参考策略很少给 reward 最高的那个；$\beta$ 滑块（0.01 到 100，13 档）；空心柱是 $\pi_\text{ref}$、实心柱是 $\pi^*$，读数是期望 reward、KL、熵、soft 价值和 $\mathbb E[r] - \beta\,\mathrm{KL}$；「两步」开关换成深度 2 的树上的 soft Bellman 回传 | 必做，NumPy：`maxent_rl.py`（`gibbs_policy`、`soft_value`、`soft_value_iteration`、`soft_backup`、`sequence_probs`），测试对照 `mdp_bellman.value_iteration`、`policy_evaluation`、`backward_induction` | 5 |

**Architecture:**
- **Task 1、3、5、7 是四张图，各排在用它的知识点之前。**
  - 数据和几何放在 `src/lib/`，是纯函数，用 Vitest 测；组件用 `renderToStaticMarkup` 测。
  - `ImportanceExplorer`、`TrustRegionExplorer`、`MaxEntExplorer` 是 Explorable（`client:visible`），画图的是命名导出的 `ImportancePlot({ s, C })`、`TrustRegionPlot({ dir, eta })`、`MaxEntPlot({ beta, tree })`。单元测试直接渲染这三个，不经过滑块。
  - `OnOffPanel({ kind })` 没有交互，页面里四个面板放进 `Compare` 的 `ComparePanel`，不带 `client:` 指令，静态渲染。Compare 页本来不用单独的图任务，但四个面板要新写一个组件（每次更新用的是哪个策略版本的数据，四条规则各钉住），所以 on-off-policy 也拆成图（Task 3）和页（Task 4）两个任务，一共 8 个任务。
- **四张图的数都是精确算的，不用随机数。** importance-sampling 的期望、方差和加权的估计按 10 个样本里每个回答被采到的次数枚举（66 种）；$T$ 步连乘直接用 $(1+\chi^2)^T$ 的闭式（$T = 1000$ 时超出双精度，从对数写出读数）。on-off-policy 是整数的规则。trust-region 的两步 MDP 穷举 4 条轨迹，平均 KL 等于 $\delta$ 的步长用 60 次二分。maxent-rl 是闭式解和一棵 4 片叶子的树。TS 和 Python 两边用同一套公式，测试锁同样的读数。只有四个解法的测试里有几条用固定种子（`np.random.default_rng`）的检查，只做区间断言或不等式。
- **Task 2、4、6、8 各写一个知识点：** 解法和 pytest（`solutions/rl-basics/`）、内容（MDX，`src/content/topics/rl-basics/`）、E2E，以及已有页面的指向和 `related`。代码里带 `@hl` 的行和图联动。`maxent_rl.py` 的测试从 9a 的 `mdp_bellman` 导入网格和值迭代，`pytest.ini` 不用改。
- **模块从 6 页变成 10 页：** 每个页面任务多一页（83 → 84 → 85 → 86 → 87 页），模块页、首页、`samples.spec.ts`、`smoke.spec.ts` 都按 `src/content` 自动算，不用改。要跟着改的 spec：本计划写的 `importance-sampling.spec.ts`、`trust-region.spec.ts`，9a 的 `td-q-learning.spec.ts`、`exploration-bandits.spec.ts`，9b 的 `policy-gradient.spec.ts`、`actor-critic.spec.ts`（`#related a` 的断言、指过来的页面、测试名，actor-critic 的模块顺序只查前 6 个）。
- **已有页面只加指向、改 `related`：** 一共 69 处「原文 / 改成」。
  - 41 处的原文在 9c 开始以前就在 `main` 上，锚在 38 个位置上：README 图组件清单的一个固定位置用 4 次（Task 1、3、5、7），README 的另外两个位置（联动 key、现有的解法）各 1 次（Task 2，后面的任务接在 9c 自己写的条目后面），`src/data/glossary.ts` 的词条列表末尾 1 次（Task 6），第 2 批页面上的一句或 `related` 14 次，9a、9b 页面和 spec 上的 20 次。
  - 另外 28 处的原文是本计划写的（9c 页面的一句和 `related`、9c 的 spec，以及 README 和 glossary 里 9c 写的条目）。
  - 前一类在末尾「依赖已有页面的原文」一节逐条列出，每条都给了检查命令和对不上时怎么办。`src/styles/viz.css` 另有 4 处「末尾追加」（Task 1、3、5、7），不用原文。
- **缩写和 `related` 在用到的那个任务里补齐。** 构建检查 `related` 必须双向、指向的知识点必须存在，所以每个任务把两边一起改；反向链接排在新页面写好以后。`SAC` 在 Task 8 登记，Task 4 的 on-off-policy 先写成 `` `SAC` ``，Task 8 去掉反引号。

**Tech Stack:**
- Astro 7.5（static）+ MDX、React 19（`@astrojs/react`）
- Vitest 4（`react-dom/server` 的 `renderToStaticMarkup`）、Playwright
- Python 3.12+ / pytest 9、NumPy（都是已有的依赖）。四个解法和测试只用 NumPy 和 `math`、`itertools`，不 import `torch`。计划作者本机的 Python 带 torch 2.12，CI 是 Python 3.13、numpy 2.5.5、pytest 9.2.0、torch 2.15.0，两边都跑过，结果一样；用到的只有 `np.exp`、`np.log`、`np.cumprod`、`np.linalg.lstsq`（解法）、`np.linalg.pinv`、`np.linalg.eigvalsh`（测试）和 `default_rng` 的 `choice`、`normal`、`dirichlet`，随机的检查只做区间断言，不依赖哪个版本才有的行为。
- 不新增依赖

**相关文档：**
- Spec：`docs/superpowers/specs/2026-12-14-llm-interview-review-site-design.md`。主要看 §3 里 rl-basics 那一行、§5.2 头部字段、§5.3 手撕代码、§7.2 交互组件（Explorable）、§7.3 对比规则（Compare）、§7.4 联动、§9 准确性、§10 质量检查。
- 前沿检索：`.superpowers/sdd/phase2-batch6-rl-basics-frontier.md`。相关的条目：
  - A 节：A7 importance-sampling、A8 on-off-policy、A9 trust-region、A10 maxent-rl，以及它们引用的 B、C 条目；`rl-gym` 前沿文件 `.superpowers/sdd/phase2-batch6-rl-gym-frontier.md` 交给这四页的内容（D102）。
  - D 节：表格的第 7–10 行和表格之后的说明（9c 的反向链接、建议的 `related`、题目 id 前缀 `isamp-`、`onoff-`、`trpo-`、`maxent-`、解法文件名、写作口径、要核对的 [记忆] 条目）。
  - E 节（D101：全部按建议执行）：E4（已有页面只加一句）、E5（缩写）、E6（记号）、E7（顺序）、E8 和 E16（2026 年 6 月以后的论文只放面试追问，带作者自己的限定）、E11（日期和出处）、E13（对比题）、E14（示意数据）。D101、D102 在 `.superpowers/sdd/progress.md`。
- 第 1 批约定和 5a–9b 的决定：`.superpowers/sdd/batch1-conventions.md`（4a 终审的措辞、「5c 审核后确认的事实」里的公式宽度规则、「6a」到「9a 审核后确认的事实」、「9b 决定」，以及「9b 审核后确认的事实（9c 起照用）」）。
- 上一份计划：`docs/superpowers/plans/2026-12-17-plan-9b-policy-gradient.md`，格式、检查顺序和同一个模块的写法都和本计划一样。最近的 Compare 页的写法和表格余量的量法见 `docs/superpowers/plans/2026-12-17-plan-8d-quant-moe.md`。
- 内容范例：9a、9b 的六页（`src/content/topics/rl-basics/`）、`src/content/topics/alignment-rl/ppo-clip-gae.mdx`（clip、比值的写法）、`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（DPO 的闭式解）、`src/content/topics/alignment-rl/kl-estimators.mdx`（KL 放在 reward 里还是 loss 里）、`src/components/compare/Compare.astro`、`ComparePanel.astro`（用法见 `src/content/topics/distributed/zero-fsdp.mdx`）、`src/components/viz/Explorable.tsx`、`src/components/viz/BaselineExplorer.tsx`（Explorable 的写法）。

**前置条件和分支：** 9b 已经合进 `main`（`7b6a4c1`）。控制方从 `main` 建 `plan-9c-offpolicy-trust-maxent` 分支，把本计划作为一个只加这一个文件的文档提交放上去；执行也在这个分支上。计划作者演练和重放用的 base 就是 `7b6a4c1`（重放时同样先放了一个只加计划文件的提交）。开始前确认：

```bash
git switch plan-9c-offpolicy-trust-maxent
test -f docs/superpowers/plans/2026-12-17-plan-9c-offpolicy-trust-maxent.md && test -f src/content/topics/rl-basics/mdp-bellman.mdx && test -f src/content/topics/rl-basics/td-q-learning.mdx && test -f src/content/topics/rl-basics/exploration-bandits.mdx && test -f src/content/topics/rl-basics/policy-gradient.mdx && test -f src/content/topics/rl-basics/baseline-advantage.mdx && test -f src/content/topics/rl-basics/actor-critic.mdx && test ! -e src/content/topics/rl-basics/importance-sampling.mdx && test ! -e src/content/topics/rl-basics/on-off-policy.mdx && test ! -e src/content/topics/rl-basics/trust-region.mdx && test ! -e src/content/topics/rl-basics/maxent-rl.mdx && test ! -e src/lib/importance-sampling.ts && test ! -e src/lib/on-off-policy.ts && test ! -e src/lib/trust-region.ts && test ! -e src/lib/maxent-rl.ts && test ! -e solutions/rl-basics/importance_sampling.py && test ! -e solutions/rl-basics/maxent_rl.py && command grep -q "^def value_iteration(P, r, gamma, tol=1e-10, max_iter=100_000):" solutions/rl-basics/mdp_bellman.py && command grep -q "^def backward_induction(node):" solutions/rl-basics/mdp_bellman.py && command grep -q "^export function clipObjective(rho: number, adv: number, eps: number" src/lib/ppo-clip.ts && command grep -q "^export function entropy(p: number\[\]): number {" src/lib/attention.ts && command grep -qx "title: PPO 细节：clip、GAE 与 value model" src/content/topics/alignment-rl/ppo-clip-gae.mdx && command grep -qx "title: 策略梯度定理与 REINFORCE" src/content/topics/rl-basics/policy-gradient.mdx && command grep -qx "title: MDP、回报与 Bellman 方程" src/content/topics/rl-basics/mdp-bellman.mdx && [ "$(command grep -c '^reviewed: false$' src/content/topics/alignment-rl/train-inference-mismatch.mdx src/content/topics/alignment-rl/kl-estimators.mdx src/content/topics/alignment-rl/grpo-variants.mdx src/content/topics/alignment-rl/rl-scaling.mdx src/content/topics/alignment-rl/dpo-variants.mdx src/content/topics/alignment-rl/entropy-collapse.mdx src/content/topics/alignment-rl/ppo-clip-gae.mdx src/content/topics/alignment-rl/ppo-dpo-grpo.mdx src/content/topics/rl-basics/mdp-bellman.mdx src/content/topics/rl-basics/td-q-learning.mdx src/content/topics/rl-basics/exploration-bandits.mdx src/content/topics/rl-basics/policy-gradient.mdx src/content/topics/rl-basics/baseline-advantage.mdx src/content/topics/rl-basics/actor-critic.mdx | command grep -c ':1$')" = 14 ] && ! command grep -q "term: 'TRPO'" src/data/glossary.ts && ! command grep -q "term: 'SAC'" src/data/glossary.ts && [ "$(command grep -c 'isx__\|oop__\|trx__\|mex__' src/styles/viz.css)" = 0 ] && echo "ready for plan 9c"
```

Expected：打印 `ready for plan 9c`。没有打印就停下，找控制方确认分支。然后按末尾「依赖已有页面的原文」一节的检查命令逐条确认；有对不上的，按那一节的说明处理。

## Design decisions

1. **对比题：四页各一道（E13），题干都以「对照本页「图示」一节，」开头。** `onoff-compare` 是 Compare 页的（四种设置的数据从哪来、要不要重要性权重、靠什么修正、LLM 里的例子和失败，对着维度表）。另外三道是 Explorable 页的，照 9a、9b 的做法：`isamp-compare`（普通、加权、截断三种估计的偏差和方差，图里三条都画了）、`trpo-compare`（自然策略梯度、TRPO 和 PPO 怎样限制一步：图里画了两个方向、PPO 的 clip 代理和平均 KL 等于 $\delta$ 的一步，共轭梯度和线搜索没画）、`maxent-vs`（熵正则和 KL 正则：图里一步是 KL 正则，两步的树上参考策略均匀、就是熵正则，两项一起加的情况没画）。**要用户在批次审核时确认这三道**：不同意的话改成「概念」题（id、题数不变），对应 spec 里「↑ 回看图示对比」的计数（`.qi__fig`）和 `data-type="对比"` 的计数改成 0；三道都改时题库是概念 124、对比 69。
2. **任务顺序、order 和前缀（E7）。** `ImportanceExplorer`（Task 1）→ importance-sampling（2）→ `OnOffPanel`（3）→ on-off-policy（4）→ `TrustRegionExplorer`（5）→ trust-region（6）→ `MaxEntExplorer`（7）→ maxent-rl（8）。importance-sampling 在 on-off-policy 之前（后者用前者的比值），trust-region 在 maxent-rl 之前（KL 正则的一步把两页连起来）。order 按前沿文件 D 表：7、8、9、10。题目 id 前缀 `isamp-`、`onoff-`、`trpo-`、`maxent-`；CSS 前缀 `isx__`、`oop__`、`trx__`、`mex__`（开始前的检查确认 `viz.css` 里没有这四个前缀）。
3. **四个例子（Task 1、3、5、7）。**
   - **重要性采样。** 一道题、3 个一步生成完的回答，reward 是 0、0、1；目标策略 $\pi = (0.1, 0.3, 0.6)$，行为策略 $\mu = (1 - s)\pi + s\,(0.5, 0.3, 0.2)$，偏移 $s$ 有 17 档（0 附近取得密，默认 0.5）。$s = 0.5$ 时 $\mu = (0.3, 0.3, 0.4)$、$\chi^2 = 0.2333$，一个样本的普通估计期望 0.6、方差 0.54；截到 $C = 1.2$ 时期望 0.48；10 个样本平均时截断的均方误差在 $C = 1.3$ 最小（0.0470），不截断 0.0540，加权的 0.0286（期望 0.5832）。$s = 1$ 时 $\chi^2 = 1.12$，1000 步的 $(1 + \chi^2)^T$ 是 $10^{326}$ 量级。页面另外用一个对数正态的例子：每个 token 的 $\log\rho \sim \mathcal N(-\sigma^2/2, \sigma^2)$、$\sigma = 0.05$、1000 个 token，连乘的方差 $e^{2.5} - 1 = 11.18$，有效样本量约为样本数的 $e^{-2.5} = 8.2\%$。
   - **四种设置。** 8 次更新，第 $t$ 次更新之前的策略是 $\theta_{t-1}$；on-policy 每次只用刚采的；PPO 一批数据更新 4 次；回放缓冲区留最近 6 批（33 个点）；offline 全部用行为策略 $\mu$ 的数据。4 和 6 是示意，真实的 epoch 数和缓冲区大得多。手撕的数据集是 2 个状态、3 个动作，数据里从不出现 $a_3$；线性特征里 3 个动作共用一维 $x_a = 0, 1, 2$，不加惩罚时 $Q(s, a_3) = 2w_6$ 被外推到 5/3（$\gamma = 0$ 时 2/3），贪心选了它；加 CQL 的惩罚（$\alpha = 0.1$）以后降到数据里的两个动作以下。
   - **两步的玩具 MDP。** $\gamma = 0.5$；$s_0$ 选「去 s₁」或「去 s₂」，s₁ 的两个动作 reward 是 1、0，s₂ 是 2、0；旧策略 $s_0$ 各一半、s₁ 0.9 选 1、s₂ 只有 0.2 选 2，$J = 0.325$。方向在 $\bar F$ 下归一化（$u^\top\bar Fu = 1$），步长 $\eta$ 从 0 到 2（每档 0.05，默认 0.5）。$\eta = 0.5$、自然梯度时真实提升 0.2901、代理目标 0.3378、平均 KL 0.1563、最大 KL 0.8192，TRPO 下界的系数 $C = 12.8$；平均 KL 等于 0.01 的一步是 $\eta = 0.134$（普通梯度 0.141）。$\eta = 2$ 时代理目标高估 0.224，因为 s₂ 的访问权重从 0.25 掉到 0.10。
   - **熵正则和 KL 正则。** 5 个回答的 reward 1、0.8、0.6、0.3、0，参考策略 (0.02, 0.08, 0.3, 0.4, 0.2)；$\beta = 0.2$ 时期望 reward 0.691、KL 0.725、熵 1.350（参考策略 1.330）、soft 价值 0.546。两步的树上 4 条回答 aa、ab、ba、bb 的 reward 0.8、0.7、1、0，每个节点的参考策略都是 ½、½（所以 KL 正则就是熵正则，$\alpha = \beta$）；$\beta = 0.2$ 时 $V(s_a) = 0.756$、$V(s_b) = 0.863$、第一步选 a 的概率 0.370，$\beta = 1$ 时 0.533。
4. **图和测试里的数是计划作者按公式算的。** 四张图的全部读数、`isamp-horizon`（$\sigma = 0.05$、$T = 1000$ 时的 11.18 和 8.2%）、`trpo-fisher`（$\pi = (0.2, 0.8)$、$A = (1.6, -0.4)$ 时 $F^{+}g = (1, -1)$，走 0.5 以后 $(0.4046, 0.5954)$、KL 0.0954 对二阶近似 0.08）、`maxent-closed`（$r = (2, 1, 0)$、$\pi_\text{ref} = (0.2, 0.3, 0.5)$，$\beta = 1$ 时 $\pi^* = (0.529, 0.292, 0.179)$、最大值 1.0272 等）、逐步和整条权重的方差（2 步 1.65 对 2.4，3 步 3.631 对 6.861）、offline Q-learning 的 5/3 都是计划作者用本计划的代码算的，任务里写明，不当成论文的数。读数只钉不会碰到舍入并列的位数。
5. **示意（E14）。** 四张图的图注都有「示意」二字，写明数是精确算的、例子是编的；不当成论文的曲线。importance-sampling 右下的两条曲线在纵轴的范围外时压在边上，读数写「（超出纵轴，压在顶上）」或「（压在底边）」；trust-region 的下界穿过纵轴下限的部分不画，当前点在下限以下时也不画，读数照写真实的数（−10.148）。
6. **记号（E6，和 9a、9b 的页面一致）。** 行为策略 $\mu$，比值 $\rho = \pi/\mu$（PPO、GRPO 写的 $\pi_\theta/\pi_\text{old}$ 就是行为策略为旧策略时的 $\rho$，importance-sampling 和 kl-estimators 加的那句话写明）；KL 系数 $\beta$；熵系数和 SAC 的温度 $\alpha$（maxent-rl 同时用两个，页面说明均匀参考时 KL 正则就是 $\alpha = \beta$ 的熵正则，两项一起加时温度是 $\alpha + \beta$）；步长 $\eta$；$\delta_t$ 只表示 TD 误差（importance-sampling 引 2512.01374 时写明「那里的 $\delta_t$ 是比值减 1，不是 TD 误差」），trust-region 的 KL 上限是不带下标的 $\delta$；回报 $R_t$、期望回报 $J$；LLM 的动作 $y_t$；截断阈值 $C$（trust-region 的 $C$ 是下界的系数，两页各自定义）。trust-region 照 TRPO 论文以外的写法：论文的 $\epsilon = \max|A|$ 写成 $\max_{s,a}|A^\pi(s,a)|$，最大步长 $\beta$ 写成 $\eta_{\max}$，$\epsilon$ 只给 PPO 的 clip，$\beta$ 只给 KL 惩罚的系数；访问权重 $d^\pi$ 不归一化（和 policy-gradient 一样，TRPO 论文记作 $\rho_\pi$）。on-off-policy 的 $\alpha$ 是 CQL 的惩罚系数（CQL 论文的写法，本页没有熵正则）。maxent-rl 引 Cen 等时把论文的 $\tau$ 写成 $\alpha$、迭代轮数写 $k$。一页里一个符号一个意思。
7. **写作口径（前沿文件 D 节、「9b 审核后确认的事实」）。**
   - 「无偏」都写对什么无偏：普通重要性采样「对目标策略下的期望 $\mathbb E_\pi[f]$ 无偏」，条件是 $\pi f \ne 0$ 的地方 $\mu > 0$（Owen 定理 9.1），对任意样本数成立；逐步的估计「对 $\pi$ 下的期望回报无偏」（Precup 等 2000 定理 1）；加权（自归一化）的估计有偏、一致；`CTPO` 的累积比值「对每个 token 的梯度项是无偏的前缀修正」（照摘要）。截断、归一化和 clip 都写「用偏差换方差」，不写「更稳定」。
   - Precup 等 2000 只说逐步的估计「could potentially be more efficient」，页面不写「逐步的方差更小」这个一般结论，只写本页例子里算出来的数。Sutton & Barto 的偏差和方差的说法是对 first-visit 的方法说的，页面照写条件。
   - TRPO 的下界 $J(\pi') \ge L_\pi(\pi') - C\cdot D_\text{KL}^{\max}$、$C = 4\gamma\max|A|/(1-\gamma)^2$ 对任意两个策略成立；单调改进只对算法 1（最大 KL 的惩罚、精确的优势）成立；实际的 TRPO 约束平均 KL，论文自己叫「heuristic approximation」。PPO 的 clip 不是信任域（和 ppo-clip-gae 的说法一致：clip 只限制被采样到的 token 的概率比）。
   - KL 正则的最优策略 $\pi^* \propto \pi_\text{ref}e^{r/\beta}$ 写明是对整个分布最大化、参考策略为 0 的地方 $\pi^*$ 也为 0；和 ppo-dpo-grpo 的推导一致（那一页的「这个问题有闭式解」）。
   - 结论还是推测照论文自己的说法；论文的 up to 写「最多」；版本不同时标版本（2312.11456 的 v1 标题、MinPRO 的 v1 和 v2、SAC 的双 Q 在 1801.01290 的 v2 里）；只来自摘要的说法写「摘要说」，摘要没写的设置写明。
8. **论文的数都核对过。** 前沿文件标 [记忆] 的条目（Precup 等 2000、Kakade 2001、Kakade & Langford 2002、TRPO 和它下界的常数、PPO、SAC、soft Q-learning、Levine 2018、CQL、offline RL 的综述、重要性采样的方差结果）都读了原文或出版方的页面；书和没有 arXiv 编号的论文按 doi 或出版方的页面引用（E11），见「核对过的数字」。核对不了的写成定性的说法（Owen 没有写 $\chi^2$，页面自己推；Kish 1965 没有直接读到，页面引 Owen 的式 9.13）。
9. **缩写（E5，D101）。**
   - 登记 `TRPO`（Task 6，`topic: 'trust-region'`，`full` 是 Trust Region Policy Optimization）和 `SAC`（Task 8，`topic: 'maxent-rl'`，`full` 是 Soft Actor-Critic）。trust-region、maxent-rl 正文里第一次出现时写出全称或中文。`PPO`、`KL`、`DQN`、`DPO`、`RLHF`、`MDP` 等已经登记，不动。
   - 正文里不写：`ESS`、`IS`、`OOD`、`NPG`、`PMD`、`CPI`、`GPI`、`DP`、`MLE`、`BC`、`POMDP`、`CG`、`MAB`、`PDL`、`DDQN`、`PG`、`MC`、`EOS`、`TV`、`PCL`，写成「有效样本量」「重要性采样」「数据外的动作」「自然策略梯度」「策略镜像下降」「保守策略迭代」「性能差引理」「共轭梯度」「全变差」「每个动作上的一致性」等（公式里的 $D_\text{TV}$、$L^\text{CPI}$ 不算）。每个页面任务的完整检查里有一条命令核对正文的全大写词，图的任务也查代码注释。
   - 只在反引号里写：`A2C`、`A3C`、`DDPG`、`TD3`、`CQL`、`IQL`、`ILQL`、`NLPO`、`IMPALA`、`UCB1`、`CTPO`、`PNPO`、`SIS`、`EPIC`、`CPPO`、`DPPO`、`GVPO`，以及模型名。`CPPO` 带着 id 写（2503.22342 有一个同名的方法，E12）。
   - 方法名直接写：Retrace、V-trace、MinPRO、ReVal、BCQ、soft Q-learning、From r to Q*。
   - 标题、`summary`、`stats` 的 `label` 和 `value`、词条的 `full` / `zh` / `desc` 是纯文字（D49）：没有 `$` 公式和反引号，也不能有没登记的全大写词；新词条的 `zh`、`desc` 过了禁用词。
10. **指向和 `related`（9c 做完以后）。** importance-sampling `[on-off-policy, td-q-learning, trust-region, kl-estimators]`；on-off-policy `[importance-sampling, td-q-learning, rl-scaling, dpo-variants]`；trust-region `[policy-gradient, importance-sampling, entropy-collapse, maxent-rl]`；maxent-rl `[mdp-bellman, exploration-bandits, trust-region, kl-estimators, entropy-collapse]`。已有页面：td-q-learning 加 importance-sampling（Task 2）、on-off-policy（Task 4），4 个；kl-estimators 加 importance-sampling（Task 2）、maxent-rl（Task 8），5 个；rl-scaling、dpo-variants 加 on-off-policy（Task 4），各 4 个；entropy-collapse 加 trust-region（Task 6）、maxent-rl（Task 8），5 个；policy-gradient 加 trust-region（Task 6，9b 留下的位置），5 个；mdp-bellman、exploration-bandits 加 maxent-rl（Task 8），各 4 个。train-inference-mismatch（5 个）、grpo-variants（6 个）、ppo-clip-gae（5 个）、ppo-dpo-grpo（8 个，上限）、actor-critic、baseline-advantage 只加一句、`related` 不改。和前沿文件 D 节末尾建议的一致。指向还不存在的模块（`rl-gym`、`pretraining`、`sft-peft` 等）只写纯文字，不加链接。
11. **2026 年 6 月以后的论文（arXiv 编号 2606 起）严格只放进面试追问（D36、E11、E8、E16）。**
    - 它们不出现在 keyPoints、stats、summary、正文的 `Callout`、「直觉」「推导」、图注和图里的文字里（D39）；只在题目答案里以「**追问…**」开头的段落里出现，限定词照搬摘要，摘要没写的设置写明，作者数写明。本计划用到的：importance-sampling 的 2607.04728（`SIS`，7 位作者）、2608.01418（`PNPO`，12 位作者）；on-off-policy 的 2611.17603（1 位作者）；trust-region 的 2606.10968（`CPPO`，10 位作者）、2607.11626（2 位作者，读了摘要和引言）、2609.15987（Bellman Policy Optimization，4 位作者）、2610.29999（`EPIC`，7 位作者，读了摘要和第 2、3 节）；maxent-rl 的 2609.21432（`GVPO`，7 位作者）、2611.13480（1 位作者）。没有写明读了别的部分的，都只看了摘要。
    - 2026 年 6 月以前的 2026 年论文可以进正文：2601.22718（MinPRO，v2 的说法标 v2）、2602.04879（`DPPO`）、2603.23355（ReVal）、2605.07331（`CTPO`）。
12. **解法的语言。** 四个解法都用 NumPy。`importance_sampling.py` 的测试按次数精确枚举期望和方差，3 步轨迹枚举 27 条序列；`on_off_policy.py` 是确定的线性代数，最小二乘取最小范数解；`trust_region.py` 的测试用有限差分对照精确梯度，用伪逆对照共轭梯度；`maxent_rl.py` 的测试从 `mdp_bellman` 导入 `gridworld`、`value_iteration`、`policy_evaluation`、`greedy`、`backward_induction`，$\beta$ 取 0.1、0.01、0.001 时 soft 值迭代和值迭代的差在 0 和 $\beta\log 4/(1-\gamma)$ 之间，贪心的动作一样，$\beta = 10^4$ 时等于均匀策略的策略评估。
13. **已有页面的最小改动（E4、E10）。** 被改的页面都不改 `reviewed`、`updated`；没有 `reviewed: true` 的页面被改（transformer 模块的 11 页一处都不碰）。逐条见「9c 决定」和各任务的「原文 / 改成」：
    - Task 2：train-inference-mismatch（「从序列级目标到 token 级目标」一段加一句）、kl-estimators（`kl-gradient` 讲 off-policy 的一句后面加一句、`related`）、grpo-variants（CISPO 那一条加一句）、td-q-learning（「推导」最后的 `Callout` 接半句、`related`、spec）、policy-gradient（`pg-log-derivative`「期望要对当前的策略取」一段加一句，9b）、baseline-advantage（`baseline-unbiased` 的追问加一个括号，9b）、`actor-critic.spec.ts`（模块顺序只查前 6 个，9b）。
    - Task 4：td-q-learning（「on-policy 和 off-policy」一段加一句、`related`、spec）、actor-critic（「到 LLM」一段加一个括号，9b）、rl-scaling（「异步的设置」一段加一句、`related`）、dpo-variants（「离线和在线的差距」一段加一句、`related`）、importance-sampling（Task 2 的页，「直觉」加一句、`related`、spec）。
    - Task 6：`glossary.ts`（`TRPO`）、entropy-collapse（自然策略梯度那一句加一个括号、`related`）、ppo-clip-gae（「clip 不是真正的信任域」的 `Callout` 加一句）、policy-gradient（「收敛」一段加一句、`related`、spec，9b）、importance-sampling（PPO 比值那一句后面加一句、`related`、spec）。
    - Task 8：`glossary.ts`（`SAC`）、kl-estimators（「放在哪里」一段 InstructGPT 那一句后面加一句、`related`）、entropy-collapse（「熵奖励」那一条加一句、`related`）、ppo-dpo-grpo（DPO 推导第 1 步的闭式解后面加一句）、mdp-bellman（「token 级和序列级」一段加一句、`related`，9a）、exploration-bandits（「保住熵」那一条加一句、`related`、spec，9a）、trust-region（「镜像下降」一段加一句、`related`、spec）、on-off-policy（对比题里的 `SAC` 去掉反引号，加一句指向）。
    - README（图组件 4 条、联动 key 4 段、现有的解法 4 个文件）。
14. **图里文字的宽度和命中（D43、D48）。** 四张图里每类 SVG 文字都由各自的 spec 用 `getBBox` 量过，不出 viewBox（留 1.5 个单位）、同一行相邻的字不相碰（柱子的标签、刻度、图例、曲线的标签、节点里的数和右边的 max、边上的概率、叶子的说明）。曲线下面垫透明的命中线（`__hit`，`stroke: transparent`）；看起来能点、其实没有响应的点设 `pointer-events: none`；要接鼠标的方块都有填充色。手机上节点里的数字会挡住圆圈，E2E 点的是数字（`.mex__backup .mex__v`）。
15. **只读了摘要的论文。** 2026 年 6 月以后的 9 篇里，2607.11626 另外读了引言、2610.29999 另外读了第 2、3 节，其余只用了 arXiv 摘要；2605.07331、2601.22718（v1 和 v2）、2602.04879 也只用了摘要。措辞照摘要，限定词照搬。其余读了原文或书的相关小节（见「核对过的数字」）。

### 联动 key

| 页面 | key | 图里 | 代码里（`@hl` 行） |
|---|---|---|---|
| importance-sampling | `chi2` | 上面 π 和 μ 的柱、第 1 行读数 | `chi2` 的 return |
| | `ord` | 左图不截断的水平线、第 2 行 | `ordinary_is` 的 return |
| | `wis` | 左图加权的水平线、第 3 行 | `weighted_is` 的 return |
| | `trunc` | 左图截断的三条曲线和当前点、第 4 行 | `truncate_weights` 的 return |
| | `prod` | 右图连乘的方差、第 5 行 | `trajectory_weights` 的 return |
| | `ess` | 右图有效样本量的比例、第 6 行 | `ess` 的 return |
| on-off-policy | `lag` | 四个面板的主色点（旧策略或 μ 的数据）、最后一行读数、维度表「数据从哪来」一列 | 没有 |
| | `target` | 维度表「重要性权重」一列 | `bellman_targets` 里算目标的一行（`y = [...]`） |
| | `penalty` | 维度表「靠什么修正」一列 | `cql_penalty_grad` 里累加梯度的一行 |
| trust-region | `kl` | 第 1 行读数 | `mean_kl` 的 return |
| | `surr` | 代理目标的曲线、第 3 行 | `surrogate` 的 return |
| | `step` | 平均 KL 等于 $\delta$ 的短竖线、第 6 行 | `trpo_step` 里算最大步长的一行 |
| | `gain`、`bound`、`clip` | 真实提升、下界、clip 代理的曲线和读数 | 没有 |
| maxent-rl | `gibbs` | 一步的实心柱（$\pi^*$） | `gibbs_policy` 里加 $\log\pi_\text{ref}$ 的一行 |
| | `soft` | 一步的第 3 行读数 | `soft_value` 的 return |
| | `backup` | 两步的节点和第 1 行读数 | `soft_backup` 的 return |
| | `seq` | 两步的叶子和第 3 行读数 | `sequence_probs` 里一路乘的一行 |
| | `er`、`kl`、`first` | 一步的前两行读数、根节点的两条边和两步的第 2 行 | 没有 |

### 核对过的数字

计划作者和核对 agent 读了原文或出版方的页面（arXiv 的摘要页和 PDF 是 2026-12-17 能取到的版本；Sutton & Barto 读的是作者网站上第 2 版 2020 年修订的 PDF）；标「摘要」的只读了 arXiv 摘要页。前沿文件里标 [记忆] 的条目都在下面核对过。**事实核对时请重新读一遍这些小节**，尤其是「最需要核对的事实」（「9c 决定」里列出）。

**importance-sampling**
- Precup、Sutton、Singh 2000（ICML 2000，第 759–766 页，`https://hdl.handle.net/20.500.14394/10401`，没有 doi）：普通、加权、逐步、加权逐步的定义；普通和逐步的估计无偏且一致（逐步是定理 1），加权的有偏、一致；逐步的估计只说「could potentially be more efficient」，没有一般的方差结论。
- Sutton & Barto 第 2 版 §5.5（第 103–108 页，式 5.3–5.6，例 5.5）、§5.9（第 114–115 页）：行为策略记作 $b$；偏差和方差的说法对 first-visit 的方法；§7.3、第 12 章没有比值的截断。
- Owen《Monte Carlo theory, methods and examples》第 9 章：定理 9.1（$q > 0$ 的条件）、定理 9.2（一致）、式 9.13–9.15（有效样本量 $n_e = (\sum w)^2/\sum w^2$）。Owen 引的是 Kong 1992，没有写 $\chi^2$；$\mathbb E_\mu[\rho^2] = 1 + \chi^2$ 是定义，页面自己推。
- 1606.02647（Retrace，v2，NIPS 2016）：$c_s = \lambda\min(1, \pi/\mu)$，定理 1（任意 $\mu$ 下收敛到 $Q^\pi$）。1802.01561（`IMPALA` 的 V-trace）：式 1 是 $n$ 步的和，$c_i = \min(\bar c, \pi/\mu)$ 不带 $\lambda$，不动点是 $\pi_{\bar\rho} \propto \min(\bar\rho\mu, \pi)$，$\bar c$ 只影响收敛速度。
- 2512.01374（v3）§2.3–§2.4：每个 token 的比值写成 $1 + \delta_t$，只留一阶时序列级的梯度约等于 token 级的；式 5 把比值拆成训推不一致和「policy staleness」两项。
- 摘要：2605.07331（`CTPO`）、2601.22718（MinPRO，v1 和 v2 的标题和说法不同，「biased」只在 v2）；2026 年 6 月以后的 2607.04728、2608.01418。
- 自己算的：对数正态的例子（$\sigma = 0.05$、$T = 1000$ 时 $e^{2.5} - 1 = 11.18$，有效样本量比例 $e^{-2.5} = 0.0821$，$10^6$ 个样本的蒙特卡洛对过）。

**on-off-policy**
- Sutton & Barto 第 2 版 §5.4（on-policy 的方法评估或改进做决策用的那个策略，off-policy 的方法评估或改进的策略和生成数据的不同）、§5.5（off-policy 是更一般的情形）、§11.3（函数逼近、自举和 off-policy 训练同时出现时可能发散）。
- 1312.5602（`DQN`，§4 第 5 页的经验回放那一句）；1801.01290（`SAC`）；1812.02900（BCQ，§1 和 §3 的外推误差，ICML 2019）。
- 2005.01643（offline RL 的综述）：§2.2 的定义（固定数据集、不再交互、行为策略 $\pi_\beta$），§1「one of the central challenges」、§2.4「fundamental challenge」，§4.2 数据外的动作被高估。
- 2006.04779（`CQL`，NeurIPS 2020）：式 4 的 CQL(H)；定理 3.2 是 $V^\pi$ 的下界（$\mu = \pi$、$\alpha$ 超过论文给的阈值），逐点的 $Q$ 的下界是定理 3.1，对应式 1，页面不写成逐点。2110.06169（`IQL`）：expectile 的 loss、式 5–7，摘要「never needs to evaluate actions outside of the dataset」；ICLR 2022 的出处在 arXiv 页面上查不到，页面不写会议。
- 2206.11871（`ILQL`，v2）、2210.01241（`NLPO`，v3 §4：用定期更新的策略做 top-p 的 mask，摘要没说 mask）；2312.11456（v4 的标题，v1 的标题不同）；2603.23355（ReVal，v1 表 1：`DeepSeek-R1-Distill-1.5B` 上 AIME24 +2.7、GPQA +4.5 个百分点，avg@16，相对 GRPO）。
- 2026 年 6 月以后（摘要）：2611.17603（参考策略采的数据对最优策略的覆盖是一个幂律，指数随 $H/\beta$ 增长）。

**trust-region**
- Kakade 2001（NIPS 14，出版方页面）：$F = \mathbb E_{\rho^\pi}[F_s]$，定理 1（$\tilde\omega = F^{-1}\nabla\eta$），定理 3 是一般情况的一阶结论；设置是平均回报。
- Kakade & Langford 2002（ICML 2002，作者主页的 PDF）：引理 6.1（性能差引理，带 $1/(1-\gamma)$ 和 $d_{\pi,\mu}$）、式 4.1 的混合策略、定理 4.1 的下界（$\varepsilon = \max_s|\mathbb E_{a\sim\pi'}A_\pi(s, a)|$）。
- 1502.05477（TRPO，v5）：式 1、3；定理 1（$\epsilon = \max_{s,a}|A_\pi(s, a)|$、$\alpha = D_\text{TV}^{\max}$，TV 是 L1 的一半）；式 9 的 $C = 4\epsilon\gamma/(1-\gamma)^2$；单调改进只对算法 1；平均 KL 是「heuristic approximation」；附录 C 的 10 步共轭梯度、最大步长 $\beta = \sqrt{2\delta/s^\top As}$、指数回退的线搜索同时查代理目标和 KL；§8.1 的 $\delta = 0.01$。
- 1707.06347（PPO，v2）：式 7，MuJoCo 上 $\epsilon = 0.2$（Atari 是 $0.1\times\alpha$），「lower bound (i.e., a pessimistic bound)」，§4 自适应 KL 的 1.5 和 2，「first-order」，表 1（7 个 MuJoCo 任务、各 3 个种子，归一化后 clip 0.82、自适应 KL 最好的 0.74）。
- 1908.00261（v5，JMLR 22(98)）：引理 15（表格型 softmax 的自然策略梯度 $\pi \propto \pi e^{\eta A/(1-\gamma)}$）、引理 2（性能差引理）。2007.06558（Cen 等）：带熵正则的一步和线性收敛（maxent-rl 也用）。Policy Mirror Descent with Lookahead（NeurIPS 2024，doi 10.52202/079017-0833）。
- 摘要：2602.04879（`DPPO`，v3）、2605.07331（`CTPO`）；2026 年 6 月以后的 2606.10968、2607.11626（另读引言）、2609.15987、2610.29999（另读第 2、3 节和附录 B.1）。

**maxent-rl**
- 1702.08165（soft Q-learning）：定理 1（式 5 的 $V_\text{soft} = \alpha\log\int e^{Q/\alpha}$、式 6 的 $\pi^* = e^{(Q - V)/\alpha}$）、定理 2（式 7 的 soft Bellman）、定理 3（soft Q 迭代收敛）。1704.06440 的摘要（soft Q-learning 和一种策略梯度方法精确等价）。
- 1801.01290（`SAC`，v2，ICML 2018）：式 1、引理 1、引理 2、定理 1、式 4 的 KL 投影、单独的 $V$ 网络、重参数化、reward 的尺度是温度的倒数（§5.2）；两个 Q 取较小的在 v2 和 ICML 版里，v1 没有。1812.05905：§5 的约束和对偶变量 $\alpha$、式 18、去掉 $V$ 网络（§4.2 和脚注 1）、目标熵 $-\dim(\mathcal A)$ 只在附录 D 的表 1。
- 1805.00909（Levine 2018）：式 3 的 $p(O_t = 1 \mid s_t, a_t) = e^{r}$、§2.3 的 $V = \log\int e^{Q}$、§2.3–§2.4 的乐观和冒险、§3 式 15–16 固定转移的变分推断。2007.06558（Cen 等）：用 $\tau$ 表示熵系数，$0 < \eta \le (1-\gamma)/\tau$ 时按 $(1 - \eta\tau)^k$ 线性收敛（定理 1），$\eta = (1-\gamma)/\tau$ 时是 soft 策略迭代。
- 2312.11456（v4）摘要的「reverse-KL regularized contextual bandit」；2404.12358（From r to Q*，v2，COLM 2024）§1 和 §4.1（logits 定义最优 Q），摘要写的是「inverse Q-learning」、没有「soft」，§5.1 的信用分配只是定性的例子；2411.04625（v2，NeurIPS 2025）摘要的 $O(1/\epsilon^2) \to O(1/\epsilon)$，以前的分析得到的是 $O(1/\epsilon^2)$；2505.17508（v4）§2.1 把 KL 放进 reward 当背景，摘要讲的是方向、归一化和估计器；2505.22617 的熵奖励实验（系数 0.0001 到 0.01）是「熵塌缩与 clip-higher」那一页已有的说法，本页转述，没有另读。
- 2026 年 6 月以后（摘要）：2609.21432（`GVPO`，梯度对应两组中心化的值的均方误差、唯一最优解、不需要重要性采样）、2611.13480（生成模型下 $\widetilde O(KH^3/(\epsilon\max\{\epsilon, \beta\}) + KH)$，$\epsilon \lesssim \min\{H, H^2/\beta\}$ 时是下界）。
- **计划作者自己算的（不是论文的数）：** 四张图的全部读数；`isamp-horizon`、`trpo-fisher`、`maxent-closed` 的数；逐步和整条权重的方差；offline Q-learning 的 5/3 和 2/3；网格上 $\beta = 0.001$ 时 soft 值迭代和值迭代的差最多 0.0075（界是 0.0139）。

### 维度表和公式的余量

计划作者在演练树（`7b6a4c1` 加 Task 1–8 的提交）上用 `npx astro preview --port 4393 --host 127.0.0.1` 量过（执行时换成 4399）；表格余量是 1280 宽时表格容器宽减去表格按 `max-content` 排开的宽度，公式余量是每个 `.katex-display` 的 `clientWidth` 减去 `.katex-html > .katex-base` 的总宽，答案全部展开；代码块是每个 `pre` 和 AnnotatedCode 的 `.ac__code` 的 `scrollWidth − clientWidth`：

| 页面 | 表格余量（1280） | display 公式 | 最小余量（1280） | 390 页面横向溢出 | 390 会滚动的公式 | 1280 会滚动的代码块 |
|---|---|---|---|---|---|---|
| importance-sampling | 没有表格 | 6 | 421px | 0 | 无（最小余量 11px） | 无 |
| on-off-policy | 46px（760 − 714） | 3 | 422px | 0 | 无（最小余量 12px） | 无 |
| trust-region | 没有表格 | 12 | 428px | 0 | 无（最小余量 18px） | 无 |
| maxent-rl | 没有表格 | 5 | 445px | 0 | 无（最小余量 35px） | 无 |

亮暗两种主题一样。四页都没有 `\qquad`，都没有截断的公式。390 上放不下的公式都用 `aligned` 拆成两行（trust-region 的性能差引理、代理目标、下界和 clip 目标，maxent-rl 的恒等式和两处 soft Bellman）。390 上四页的 AnnotatedCode 在自己的框里横向滚动（220px、273px、301px、323px），页面没有横向溢出。on-off-policy 的 `bellman_targets` 里算目标的一行拆成 `y = [...]` 和 `return np.array(y)`，写成一行时 1280 上超出 21px。

被改的已有页面（只加了一句、半句、一个括号或 `related`，量出来和改之前一样）：train-inference-mismatch 4 个公式最小余量 200px；kl-estimators 3 个最小 106px；grpo-variants 表格余量 94px（760 − 666），6 个公式最小 125px；rl-scaling 2 个最小 432px；dpo-variants 表格余量 272px（760 − 488），2 个最小 139px；entropy-collapse 3 个最小 479px；ppo-clip-gae 4 个最小 358px；ppo-dpo-grpo 表格余量 98px（760 − 662），4 个最小 64px；td-q-learning 6 个最小 416px、mdp-bellman 7 个 426px、exploration-bandits 4 个 505px、policy-gradient 8 个 410px、baseline-advantage 7 个 412px、actor-critic 7 个 475px。390 上原来就在自己的框里滚动的公式（train-inference-mismatch 2 个、kl-estimators 2 个、grpo-variants 5 个、dpo-variants 2 个、ppo-clip-gae 2 个、ppo-dpo-grpo 3 个）都没碰。1280 上原来就超出的代码块都是改动之前就有的（D62 的全站清单，D89）：train-inference-mismatch 的 AnnotatedCode 112px、kl-estimators 102px、dpo-variants 的答案代码块 166px 和 AnnotatedCode 171px、ppo-clip-gae 136px、ppo-dpo-grpo 65px，计划作者在 `7b6a4c1` 上量过一样；本计划只改这几页的文字和 `related`，不碰代码。其余被改的页面 1280 上 `pre` 和 AnnotatedCode 都不滚动。

## Global Constraints

- **端口：** 绝不使用、也不探测 4321 端口（本机另有一个无关的服务）。
  - E2E 只用这一种方式运行：`env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`。只跑某个文件时在后面加路径，例如 `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/maxent-rl.spec.ts`。4399 是 6a–9b 执行时用的端口；控制方指定别的端口时，全文的 4399 一起换（计划作者演练时用的是 4393）。
  - E2E 测的是 `dist/`，改了代码或内容要先 `npm run build`。
  - Playwright 的 `webServer` 会复用已经在这个端口上的服务：跑 E2E 前先停掉自己开的 preview，否则测到的是旧的 `dist`。同一个检查出口只占一个端口；端口上已经有别人的服务时换一个空端口，不要动别人的进程。
  - 跑完用 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 确认没有输出，也就是没有残留进程。停服务只停自己开的，按自己启动时记下的、或 `lsof` 查到的自己那个进程的 PID 停（`astro preview` 在有的终端里会自己转到后台，`Ctrl+C` 停不掉时按 PID 停；进程名显示成 `node …/astro.mjs preview`）。别的代理可能同时在 4393–4398 上跑服务，那些进程一律不碰。跑完也查一下有没有自己留下的无头 Chromium。
  - 只监听本机：预览用 `npx astro preview --port 4399 --host 127.0.0.1`，不绑定 `0.0.0.0`。
- **shell：** 有的环境里 `grep`、`find` 被包了一层 shell 函数、在代理里会失败，所以本计划的命令都写 `command grep`、`command find`。macOS 的 `sed -i` 要写成 `sed -i ''`。不带引号的 heredoc 里不要写反引号。
- **每个任务的检查顺序：** `npm run typecheck` → `npx vitest run` → `npm run test:py`（和 CI 版本的 Python，见下） → `npm run build` → E2E 全量 → 题数和措辞的 `command grep`、`papers` 的核对。每一步的预期输出写在任务里。只加单元测试的任务也跑 E2E 全量：它的数字应该不变。本地 E2E 全量大约 3.5 分钟。机器负载很高时，偶尔有和本计划无关的测试在 `page.goto` 或点击上超时；单独重跑那个 spec 能过的，不算失败。
- **依赖：** 不新增任何 npm 或 Python 依赖。
- **日志和备份：** 写进 `.superpowers/sdd/9c-logs/`（`.superpowers/` 已经 gitignore；开始前 `mkdir -p .superpowers/sdd/9c-logs`），不要只放在 `/tmp`。这个目录里已经有计划作者演练时的日志和快照（`rec/`、`tmpl/`、`work/`、`bak/`、`shots/`、`t*-*.log`、几个脚本和两份核对笔记 `facts-classic.md`、`facts-llm.md`），不用管，备份文件的名字（`*.py.bak`、`*.ts.bak`、`*.tsx.bak`）和它们不冲突。
- **测量工具就地运行：** `.superpowers/sdd/tools/measure.mjs`、`pre-scroll.mjs` 在仓库根目录直接 `node .superpowers/sdd/tools/…` 运行，不要拷进仓库根目录。`measure.mjs` 加 `SHOTS=0` 不存截图（不加时截图写到 `/private/tmp` 下的默认目录）。
- **Python：** 用 `npm run test:py`，有 `.venv/` 就用里面的 Python。不要往全局 Python 里 `pip install`。只跑一个文件时在后面加路径：`npm run test:py -- solutions/rl-basics/test_maxent_rl.py`。`pytest.ini` 的 `addopts` 已经有 `-q`，命令里不要再加 `-q`（两个 `-q` 会把最后的「N passed」那一行也藏掉），变异检查时用 `-q -o addopts=` 换掉它。
  - CI 是 Python 3.13、numpy 2.5.5、pytest 9.2.0、torch 2.15.0。本机有 CI 版本的 venv 时（计划作者用的是 `/private/tmp/p8d-t215`），每个任务的完整检查也用它跑一遍 `python -m pytest`；没有就跳过，在报告里说。本计划的测试不依赖哪个版本的库才有的行为（见 Tech Stack）。
  - 做「确认测试抓得住典型的错误」那几步时，先执行 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，并在命令前加 `PYTHONDONTWRITEBYTECODE=1`：同一秒内改了文件、文件大小又没变时，Python 会用旧的 `.pyc`。加 `-o addopts=` 能看到失败的测试名。
  - 这几步改的文件都还没提交：恢复要靠备份，**不要用 git 的检出或还原命令恢复文件**，那会把同一任务里其他还没提交的修改也一起冲掉。改之前 `cp <文件> .superpowers/sdd/9c-logs/<文件名>.bak`，看完 `cp` 回来，再用 `cmp` 确认和备份一样。
  - 变异检查和完整检查不要同时跑（AnnotatedCode 在构建时读解法文件）。
- **import 路径：**
  - `src/lib/**` 和 `src/components/viz/**` 用相对路径（`../../lib/maxent-rl`），因为 Vitest 没有 `@/` 别名；
  - MDX 和 `.astro` 用 `@/`；
  - 解法和测试按模块名 import：`from importance_sampling import …`、`from on_off_policy import …`、`from trust_region import …`、`from maxent_rl import …`、`from mdp_bellman import …`。
- **内容规则：**
  - 界面和正文用中文，技术术语保留英文。只用公开资料，网站对整个互联网公开。使用包容性用语。
  - 新页面的头部：`reviewed: false`、`updated: 2026-12-17`；不用 YAML 锚点和 `<<:` 合并键。被改的已有页面不改 `updated`，也不改 `reviewed`。
  - YAML 的普通标量（不加引号的字符串）里不能有「空格 + 冒号 + 空格」，也不能以反引号开头（这样的行整行加单引号）。keyPoints 不能以反引号开头，最多 5 条（schema 的上限）；单引号里的 `'` 写成 `''`（`\pi''`、`s''`）。
  - `related` 只能指向已经存在的知识点，而且必须双向，最多 8 个。构建检查，`samples.spec.ts` 也查。每个任务结束时都要双向成立。
  - 正文的二级标题只有 `## 直觉`、`## 图示`、`## 推导`、`## 手撕`，按这个顺序（`samples.spec.ts` 查）。「面试追问」和「论文」由页面自动生成。
  - 题目 `id` 用 kebab-case、全站唯一，前缀：`isamp-`、`onoff-`、`trpo-`、`maxent-`。
  - 题目 `type` ∈ 概念 / 对比 / 计算 / 开放 / 手撕。答案是 Markdown + KaTeX。正文和答案都**不用表格**，用列表（on-off-policy 的维度表在 `Compare` 组件里，不是 Markdown 表格）。
  - 「对比」题只写本页图示里真的画出来的对比，题干以「对照本页「图示」一节，」开头（用「，」不用「：」）：每道对比题都会出现「↑ 回看图示对比」。
  - 论文的 `year` 用 arXiv 编号的年份（`1502.05477` 是 2015，`2605.07331` 是 2026）；没有 arXiv 编号的书、期刊论文、会议论文写 `url`（doi、hdl 或出版方的页面）和发表的年份，和 arXiv 的条目一起按年份排。`papers` 里的 arXiv 条目按 id 排序，标题和别的页面已有的写法一致（Sutton & Barto 第 2 版、1801.01290、2312.11456、2505.22617、2007.06558 在用到的几页写法相同）。页面里按 id 引用的论文都进 `papers`（每个页面任务的完整检查里有一条命令核对），没引用的不进。
  - **2026 年 6 月以后的论文（D36）：** 见 Design decision 11。本计划里的内容已经按这个要求写好，照抄即可，不要自行增补数字。
  - keyPoint 写单篇论文的结论时带上 arXiv 号。
  - 全大写缩写（至少两个大写字母）必须已经登记在 `src/data/glossary.ts`，否则构建失败。代码、公式、反引号、链接地址、MDX 组件的属性、论文标题里的不算；头部的 `title`、`summary`、`keyPoints`、`stats` 的 `label` 和题目都要算。本计划登记的见 Design decision 9。每个新登记的缩写在正文里第一次出现时写出全称或中文（词表的弹出说明不算）。不带别的字母的罗马数字也算全大写词，构建会拒绝。
  - **写作口径：** 见 Design decision 7。
  - 措辞（4a 终审）：
    - 乘一个小于 1 的数写「乘上 x」或「降到原来的 1/x」，不写「缩小 x 倍」「少 x 倍」；完整检查里的 `command grep` 查「缩小」「少…倍」（同一行里先有「少」后有「倍」就会命中，所以同一段里写倍数时不用「少」，「至少」也算）；倍数写「系数是它的 x 倍」，不写「比它大 x 倍」；
    - 引用别的页面写「〈页面标题〉那一页」，引用本页写「本页「〈节名〉」一节」，并写清是哪一节、哪一题（「本页「面试追问」一节的对比题」「本页「图示」一节的「两步」」），不写「下一题」，也不用「一节」指别的页面；
    - 正文里的数学符号放进 `$…$`，代码标识符放进反引号（`soft_value`、`trpo_step`）；
    - 一句话里不出现两个全角冒号（页面标题里的冒号也算：「重要性采样：无偏、方差与截断」「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」「PPO 细节：clip、GAE 与 value model」「RL scaling：ProRL 与 ScaleRL」「DPO 变体：IPO / KTO / SimPO」各带一个冒号，引用它的那一句里不能再有别的全角冒号）。每个页面任务的完整检查里有一条命令核对。
  - 「6a」到「9b 审核后确认的事实」照用：给写作者看的话不要漏进页面（「窗口内」「带作者的限定」「计划作者」「计划正文」「区域外」）；限定词要同步；注释跟着正文改；2026 年 6 月以后的论文 id 也不进图注和图里的字（D39）；多个版本时标版本；公式记号全页一致，常见的符号（$\gamma$、$R_t$、$J$、$t$）也在本页第一次出现时说一句是什么；孪生实现两边都有能区分方案的测试，并列的规则两边都钉住；人工看一遍要做全四种（1280 / 390 × 亮 / 暗）加悬停；事实核查改了一句，全页找同一说法的兄弟句；百分点和百分比分开写；标题、`summary`、`stats`、词条是纯文字（D49）；数值性质写清条件，整数范围一起给；颜色词两个主题都成立（写「颜色淡」、主色、警示色、灰色，不写「越深 / 越浅」「浅色」「全白」）；比较的对象照论文；每页自己定义符号；结论还是推测看论文自己怎么说；理由归给说这句话的论文；指向别页时目标页要真的讲到，而且用目标页自己的说法；新加的指针会把目标页的记号冲突带出来，加之前读一遍目标页用到的同一批符号（kl-estimators、ppo-clip-gae 写 $\pi_\text{old}$，ppo-dpo-grpo 写 $o_t$）；答案里的代码块和 AnnotatedCode 在 1280 不横向滚；测试里每个 `max(...)`、`min(...)`、argmax、clip 的分支两边都走到，并列取小的有测试；`np.allclose` 和 `isclose` 写 `atol` 时同时写 `rtol=0`；每个图的单元测试用整段 SVG 片段 `toContain` 钉住「哪条曲线、哪组柱子是哪个」，参考线也钉住画在哪个值上，对调两组数据的变异各挂一条测试；组件测试每一步断言没有 `<!-- -->`；版本相关的库行为不进测试和正文，除非写明版本；曲线之间的「一直高于」「从第几步起」逐点查过；上界写「不超过」；损失是负的目标，写「loss 的梯度」之前先对一遍正负号；一条测试里有 7 次以上导航和点按时加 `test.slow()`；说明文字里的因果写出来（「所以…」）；测试改了，README 和页面「测试要查的」跟着改。
  - 引用的页面标题要和页面头部的 `title` 完全一致：「PPO 细节：clip、GAE 与 value model」「PPO、DPO 与 GRPO」「KL 估计器（k1/k2/k3）与 KL 放在哪里」「熵塌缩与 clip-higher」「训推不一致与修正」「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」「RL scaling：ProRL 与 ScaleRL」「DPO 变体：IPO / KTO / SimPO」「Reward hacking 与 RM 过优化」，9a、9b 的「MDP、回报与 Bellman 方程」「TD 学习、Q-learning 与 DQN」「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」「策略梯度定理与 REINFORCE」「baseline、优势与方差缩减」「Actor-critic：critic、TD 误差与 n 步回报」，以及本计划的四页「重要性采样：无偏、方差与截断」「on-policy、off-policy 与 offline RL」「TRPO、自然梯度与 PPO 的由来」「熵正则、soft Bellman 与 KL 正则的最优策略」。
  - 指向还没有的页面和模块只写纯文字，不加链接（Design decision 10）。
  - 手机上的行内代码：正文里不要写很长的行内代码。`smoke.spec.ts` 在 390 宽下检查每一页有没有横向溢出。
  - 公式宽度（5c 的教训）：1280 宽下不能有被截断的公式；不要用 `\qquad` 把两个式子连成一行；答案里的公式要短；公式里的中文 `\text{…}` 也算宽度；量每个 display 的余量是不是负的，不要只看能不能滚动。新页面在 390 上不能有滚动的公式，放不下的用 `aligned` 拆成两行，不要缩字号。
  - 代码块宽度（7c、8a 的教训）：答案里的代码块和 AnnotatedCode 在 1280 上不能横向滚动（`scrollWidth − clientWidth ≤ 0`），注释写短、不要对齐注释，长的一行拆成两行；每个页面任务的量宽度一步用 `pre-scroll.mjs` 核对。
  - MDX 里组件属性不能出现 `>`（例如 `=>`、`->`）。正文里 `$…$` 以外不要写 `{`、`}`：MDX 会把花括号当成 JS 表达式，构建报 `ReferenceError`（`<mark>` 里的 $e^{r/\beta}$ 要写成 exp(r/β)）。
  - `Callout` 的 `type` 只有 `warn`、`ask`、`ok` 三种。
- **代码：**
  - 手撕代码用 `# @step:n`、`# @hl:key`、`# @region:main` / `# @endregion` 标记；⚠️ 和 💡 的注释各占一行。
  - 一个页面里的 `data-hl` key 不重复（四页的 key 见「联动 key」）。
- **图：**
  - 颜色只用 `src/styles/tokens.css` 的变量。文字只用 `--text`、`--text-2`、`--accent`、`--warn-text`；主色方块上的字用 `--on-accent`。本计划没有新的文字和背景组合，`tests/unit/contrast.test.ts` 不用改。
  - CSS 只追加到 `src/styles/viz.css` 末尾，不改已有规则。类名前缀：`isx__`（Task 1）、`oop__`（Task 3）、`trx__`（Task 5）、`mex__`（Task 7）。
  - HTML 元素（读数的行、维度表的格子）要能高亮，就在自己那一节里写 `[data-hl-on]` 的规则；SVG 元素用全站的通用规则（`--link-hl` 的描边）。
  - 要接鼠标的 SVG 方块不要 `fill: none`（接不到指针事件）：用表面色或主色的底填充；细线加透明的命中线；看起来能点、其实没有响应的点设 `pointer-events: none`（Design decision 14）。
  - SVG 里的文字宽度要实测（D43）：见 Design decision 14。
  - React 组件里相邻的文字节点之间，`renderToStaticMarkup` 会插入 `<!-- -->`：一段文字里有变量时，用一个模板字符串写成一个文字节点，或者把变量放进自己的元素（组件已经这样写了）。
  - 组件单元测试用 `renderToStaticMarkup`。E2E 只用 `toHaveText` / `toContainText` / 计数 / 属性 / 计算样式断言，不比较 HTML。
  - 手机上的点击：E2E 在 390 的项目里用 `tap`，不用 `click`（`viz-helpers.ts` 的 `point()` 已经这样做）。手机上点同一个 key 第二次会取消高亮，所以两个目标之间重新打开页面；点的目标不能被别的字或固定的页头挡住。Explorable 用 `hydrate()` 等水合以后再操作。
  - 测试要能区分方案：每个任务的「确认测试抓得住典型的错误」一步写了换一种实现时应该失败的测试（加权的估计除以 $n$ 而不是 $\sum\rho$、逐步和整条的权重对调、截断截错了边、Fisher 换成单位阵、线搜索不查 KL 就接受、soft max 写成 max、$\beta$ 写到分子上，都在里面）。
  - 每张图都要在 1280×800 和 390×844 下、亮色和暗色主题下各看一遍（Task 2、4、6、8 的「人工看一遍」）。
- **修改已有文件：** 每处修改都写成「原文 / 改成」两个代码块。
  - 原文在文件里恰好出现一次，可能只是一行里的一段（例如 README 的长段落、答案里的一句）。
  - 代码块末尾的换行只是排版，不算在原文里；原文是一整句时，替换只换这一句。
  - 用编辑工具做精确替换，不要凭印象重写整段。
  - 「末尾追加（前面空一行）」是在文件末尾先加一个空行，再加代码块的内容和一个换行（代码块的第一行不是空行）。
  - 原文是 9c 之前就有的那些，对不上时按「依赖已有页面的原文」一节处理。
- **网址：** 线上地址是 `/llm-knowledge/<module>/<id>/`，本地 preview 的 base 是 `/`。E2E 里写相对路径（`rl-basics/maxent-rl/`）。
- **分支与提交：** 在 `plan-9c-offpolicy-trust-maxent` 分支上工作，每个任务一个提交，提交信息逐字使用任务里给的。`git add` 只加任务里列出的文件（不要 `git add -A`；`node_modules` 可能是符号链接）。git 的用户名和 noreply 邮箱已经配好，不要改 git config。不要 push、不要合并，由控制方合并和部署。
- **评审快照：** 评审要拷一份树时，`node_modules` 用 `cp -cR` 克隆，不要软链（「7a 审核后确认的事实」）；同时跑的两个评审用不同端口。

---

## File Structure

| 文件 | 职责 | 任务 |
|---|---|---|
| `src/lib/importance-sampling.ts`、`src/components/viz/ImportanceExplorer.tsx`、`tests/unit/importance-sampling.test.tsx`（新） | 一步的 $\chi^2$、普通 / 加权 / 截断的估计按次数枚举、$T$ 步连乘的闭式，importance-sampling 的 Explorable | 1 |
| `src/styles/viz.css`（末尾追加） | `isx__`、`oop__`、`trx__`、`mex__` 各一节 | 1、3、5、7 |
| `solutions/rl-basics/importance_sampling.py` + `test_importance_sampling.py`（新） | 同一套估计（NumPy），加上逐步和整条轨迹的权重 | 2 |
| `src/content/topics/rl-basics/importance-sampling.mdx`、`tests/e2e/importance-sampling.spec.ts`（新；Task 4、6 加一句和 `related`，改 spec 的清单和测试名） | 知识点内容和 E2E | 2 |
| `src/content/topics/alignment-rl/train-inference-mismatch.mdx`、`kl-estimators.mdx`、`grpo-variants.mdx`、`src/content/topics/rl-basics/td-q-learning.mdx`、`policy-gradient.mdx`、`baseline-advantage.mdx`、`tests/e2e/td-q-learning.spec.ts`、`actor-critic.spec.ts`（改） | 一句指向；kl-estimators、td-q-learning 加 `related`，spec 跟着改 | 2 |
| `src/lib/on-off-policy.ts`、`src/components/viz/OnOffPanel.tsx`、`tests/unit/on-off-policy.test.tsx`（新） | 四种设置下每次更新用的数据版本，on-off-policy 的 Compare 面板 | 3 |
| `solutions/rl-basics/on_off_policy.py` + `test_on_off_policy.py`（新） | 线性特征的 offline Q-learning 和 CQL 的惩罚（NumPy） | 4 |
| `src/content/topics/rl-basics/on-off-policy.mdx`、`tests/e2e/on-off-policy.spec.ts`（新；Task 8 加一句） | 知识点内容（含维度表）和 E2E | 4 |
| `src/content/topics/rl-basics/td-q-learning.mdx`、`actor-critic.mdx`、`src/content/topics/alignment-rl/rl-scaling.mdx`、`dpo-variants.mdx`、`tests/e2e/td-q-learning.spec.ts`、`importance-sampling.spec.ts`（改） | 一句指向；td-q-learning、rl-scaling、dpo-variants、importance-sampling 加 `related` | 4 |
| `src/lib/trust-region.ts`、`src/components/viz/TrustRegionExplorer.tsx`、`tests/unit/trust-region.test.tsx`（新） | 两步的玩具 MDP、两个方向、真实提升、代理目标、下界、clip 代理和 KL，trust-region 的 Explorable | 5 |
| `solutions/rl-basics/trust_region.py` + `test_trust_region.py`（新） | softmax 的 Fisher、Fisher-向量积、共轭梯度、平均 KL、代理目标、自然梯度的一步和带线搜索的 TRPO 一步（NumPy） | 6 |
| `src/content/topics/rl-basics/trust-region.mdx`、`tests/e2e/trust-region.spec.ts`（新；Task 8 加一句和 `related`，改 spec） | 知识点内容和 E2E | 6 |
| `src/data/glossary.ts`（改） | 登记 `TRPO`（Task 6）、`SAC`（Task 8） | 6、8 |
| `src/content/topics/alignment-rl/entropy-collapse.mdx`、`ppo-clip-gae.mdx`、`src/content/topics/rl-basics/policy-gradient.mdx`、`importance-sampling.mdx`、`tests/e2e/policy-gradient.spec.ts`、`importance-sampling.spec.ts`（改） | 一句指向；entropy-collapse、policy-gradient、importance-sampling 加 `related` | 6 |
| `src/lib/maxent-rl.ts`、`src/components/viz/MaxEntExplorer.tsx`、`tests/unit/maxent-rl.test.tsx`（新） | 一步的 Gibbs 策略和 soft 价值、两步的树上的 soft 回传，maxent-rl 的 Explorable | 7 |
| `solutions/rl-basics/maxent_rl.py` + `test_maxent_rl.py`（新） | Gibbs 策略、soft 价值、soft 值迭代、树上的 soft 回传和每条回答的概率（NumPy；测试对照 `mdp_bellman`） | 8 |
| `src/content/topics/rl-basics/maxent-rl.mdx`、`tests/e2e/maxent-rl.spec.ts`（新） | 知识点内容和 E2E | 8 |
| `src/content/topics/alignment-rl/kl-estimators.mdx`、`entropy-collapse.mdx`、`ppo-dpo-grpo.mdx`、`src/content/topics/rl-basics/mdp-bellman.mdx`、`exploration-bandits.mdx`、`trust-region.mdx`、`on-off-policy.mdx`、`tests/e2e/trust-region.spec.ts`、`exploration-bandits.spec.ts`（改） | 一句指向；kl-estimators、entropy-collapse、mdp-bellman、exploration-bandits、trust-region 加 `related` | 8 |
| `README.md`（改） | 图组件、联动 key、现有的解法 | 1–8 |

## 预期的数字

**基线：** 计划作者在 `7b6a4c1` 的副本上跑了一遍完整检查，又在上面逐个任务演练、再在另一份新副本上从头重放了一遍：typecheck 退出码 0、Vitest 105 个文件 861 个测试、pytest 643（本机的 Python 和 CI 版本的 venv 一样）、83 页（82 个 `index.html` 加 404）、E2E `1145 passed`、`11 skipped`、题库 370 道（概念 113、对比 68、计算 62、开放 70、手撕 57），首页「RL 基础」的卡片是「6 个知识点 · 33 题」，「手撕代码」是「63 个知识点 · 62 题」。和「9b 决定」里的终态一样。

> 分支在 9c 开始前如果又有提交改了测试的个数，下表每一格按同样的差值平移；**增量**（最后一列）不变。开始前先跑一次完整检查，记下实际的基线。

每个任务结束时：

| 任务结束后 | Vitest（文件 / 测试） | pytest | 页面 | E2E passed / skipped | 题库 | 增量从哪来 |
|---|---|---|---|---|---|---|
| 开始前（`7b6a4c1`） | 105 / 861 | 643 | 83 | 1145 / 11 | 370 | — |
| Task 1 | 106 / 872 | 643 | 83 | 1145 / 11 | 370 | `importance-sampling.test.tsx` 11 个 |
| Task 2 | 106 / 872 | 662 | 84 | 1163 / 11 | 375 | `test_importance_sampling.py` 19 个（11 个函数，两个带参数）；`importance-sampling.spec.ts` 8 个 × 2 个项目 + samples 2 个 |
| Task 3 | 107 / 883 | 662 | 84 | 1163 / 11 | 375 | `on-off-policy.test.tsx` 11 个 |
| Task 4 | 107 / 883 | 673 | 85 | 1181 / 11 | 380 | `test_on_off_policy.py` 11 个；`on-off-policy.spec.ts` 8 × 2 + 2 |
| Task 5 | 108 / 897 | 673 | 85 | 1181 / 11 | 380 | `trust-region.test.tsx` 14 个 |
| Task 6 | 108 / 897 | 684 | 86 | 1199 / 11 | 385 | `test_trust_region.py` 11 个；`trust-region.spec.ts` 8 × 2 + 2 |
| Task 7 | 109 / 910 | 684 | 86 | 1199 / 11 | 385 | `maxent-rl.test.tsx` 13 个 |
| Task 8 | 109 / 910 | 695 | 87 | 1217 / 11 | 390 | `test_maxent_rl.py` 11 个；`maxent-rl.spec.ts` 8 × 2 + 2 |

skipped 一直是 11：新的 spec 不写只在一个项目里跑的 `test.skip`。CI 版本的 venv 上 pytest 的数和本机一样。被改的 spec（9a 的 `td-q-learning.spec.ts`、`exploration-bandits.spec.ts`，9b 的 `policy-gradient.spec.ts`、`actor-critic.spec.ts`，Task 4、6 改的 `importance-sampling.spec.ts`，Task 8 改的 `trust-region.spec.ts`）只改断言和测试名，个数不变。

**站点级的数字：**
- 题库：Task 2 后 375 道（概念 115、对比 69、计算 63、开放 70、手撕 58），Task 4 后 380 道（117、70、63、71、59），Task 6 后 385 道（119、71、64、72、59），Task 8 后 390 道（概念 121、对比 72、计算 65、开放 72、手撕 60）。9c 加了 20 道：importance-sampling 5（概念 2，计算、对比、手撕各 1）、on-off-policy 5（概念 2，对比、开放、手撕各 1）、trust-region 5（概念 2，计算、对比、开放各 1）、maxent-rl 5（概念 2，计算、对比、手撕各 1）。
- 首页卡片：「RL 基础」从「6 个知识点 · 33 题」到 Task 2 后「7 个知识点 · 38 题」、Task 4 后「8 个知识点 · 43 题」、Task 6 后「9 个知识点 · 48 题」、Task 8 后「10 个知识点 · 53 题」；「手撕代码」从「63 个知识点 · 62 题」到 Task 2 后「64 个知识点 · 63 题」、Task 4 后「65 个知识点 · 64 题」、Task 6 后「66 个知识点 · 64 题」（trust-region 有 `## 手撕` 一节，但没有手撕题）、Task 8 后「67 个知识点 · 65 题」；其他模块不变。
- 模块页 `/rl-basics/`：Task 8 后 10 张卡片，9c 的四页都写「5 道面试题 · 含手撕」。
- E2E 里的这些数字由 `tests/e2e/content.ts` 在测试时读 `src/content` 算出，不用手改测试；Task 2、4、6、8 的完整检查用 `command grep` 核对一次题数。

---

## Tasks

### Task 1: importance-sampling 的可拖动图（`ImportanceExplorer`）

**推荐模型：** standard（数都按公式精确算；和 Task 2 的 NumPy 是同一个策略、同一套公式）

**Files:**
- Create: `src/lib/importance-sampling.ts`、`src/components/viz/ImportanceExplorer.tsx`、`tests/unit/importance-sampling.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `isx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Explorable`（`label`、`params: ParamDef[]`、`children(values)`）、`Board`。
- Produces：
  - `src/lib/importance-sampling.ts`：`IMP_PI`（`[0.1, 0.3, 0.6]`）、`IMP_Q`（`[0.5, 0.3, 0.2]`，偏移 s = 1 时的行为策略）、`IMP_R`（`[0, 0, 1]`）、`IMP_NAMES`（y₁ 到 y₃）、`IMP_S`（偏移滑块的 17 个取值，0 附近取得密）、`IMP_S_INIT`（11，即 s = 0.5）、`IMP_C`（`MIN` 1、`MAX` 3、`STEP` 0.05、`INIT` 1.2）、`IMP_N`（10，左图取平均的样本数）、`IMP_T_MAX`（1000）；`impMu(s)`（`(1 − s)π + s·q`）、`impChi2(pi, mu)`（`Σ π²/μ − 1`）、`impOrdinary(mu, pi?, R?)`（`{ mean, variance }`，一个样本）、`impTruncated(mu, C, pi?, R?)`（`{ mean, bias, variance }`，一个样本，权重是 `min(ρ, C)`）、`impMse(mu, C, N?)`（`{ bias2, variance, mse }`，N 个样本平均）、`impCounts(N, K)`（N 个样本分给 K 个回答的次数组合）、`impWeighted(mu, N?, pi?, R?)`（`{ mean, bias, mse }`，加权的估计 `Σρ·R / Σρ`，按次数枚举）、`impLog10Second(chi2, T)`（log10 的 `(1 + χ²)^T`）、`impProdLog10(chi2, T)`（log10 的 `(1 + χ²)^T − 1`，χ² = 0 时 `−∞`）、`impTHalf(chi2)`（`ln 2 / ln(1 + χ²)`）；几何 `IMPX`（`W` 320、`H` 278，柱 `BAR_Y0` 66、`BAR_H` 44、`BAR_W` 14、`GROUP_X` `[70, 160, 250]`，下面两张图 `Y0` 196、`Y1` 104，左图 `LX0` 34 到 `LX1` 146、`L_MAX` 0.2，右图 `RX0` 194 到 `RX1` 306、`LOG_MIN` −3、`LOG_MAX` 3，图例 `LEGEND_Y1` 230、`LEGEND_Y2` 246、`LEGEND_Y3` 262、`LEGEND_X1` 34、`LEGEND_X2` 194）、`impCX(C)`、`impLY(v)`、`impTX(T)`、`impRY(log10v)`（超出的压在边上）、`impCurves(s)`（`{ bias2, variance, mse }` 三条路径）、`impHorizonPaths(chi2)`（`{ prod, ess }`）；格式 `impFmt(v, digits?)`（真正的负号）、`impProdText(chi2, T)`（10⁴ 以下 3 位有效数字，以上 `m×10ⁿ`）、`impRatioText(chi2, T)`（不小于 1% 时百分数，以下 `m×10⁻ⁿ`）。
  - `src/components/viz/ImportanceExplorer.tsx`：默认导出 `ImportanceExplorer()`（页面里 `client:visible`），具名导出 `ImportancePlot({ s, C })`。`div.isx[data-s][data-c]`；上面的柱 `g.isx__bars[data-hl="chi2"]`（3 个 `rect.isx__pi`、3 个 `rect.isx__mu`）；左图 `g.isx__ord[data-hl="ord"]` 和 `g.isx__wis[data-hl="wis"]`（各一条 `line.isx__hit`、一条 `line.isx__ref`）、`g.isx__trunc[data-hl="trunc"]`（一条 `path.isx__hit`、三条 `path.isx__curve`、一个 `circle.isx__dot`）、竖线 `line.isx__now`；右图 `g.isx__prod[data-hl="prod"]`、`g.isx__ess[data-hl="ess"]`（各一条 `path.isx__hit`、一条 `path.isx__curve`，T = 1000 处一个点）；图例 `g.isx__legend`；读数 `div.isx__read` 里的 `p.isx__row`，`b[data-v]` 是 `chi2`（第 1 行）、`ordmean`、`ordvar`、`ordn`（第 2 行）、`wmean`、`wmse`（第 3 行）、`tmean`、`bias`、`mse`（第 4 行）、`prod`（第 5 行）、`ess`、`half`（第 6 行）。点压在纵轴的边上时，第 5、6 行写「（超出纵轴，压在顶上）」或「（压在底边）」。
  - 联动 key：`chi2`、`ord`、`wis`、`trunc`、`prod`、`ess`。Task 2 的 `importance_sampling.py` 用同样的六个 key（`chi2` 的 return、`ordinary_is` 的 return、`weighted_is` 的 return、`truncate_weights` 的 return、`trajectory_weights` 的 return、`ess` 的 return）。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/importance-sampling.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { ImportancePlot } from '../../src/components/viz/ImportanceExplorer';
import {
  IMP_C,
  IMP_PI,
  IMP_Q,
  IMP_S,
  IMPX,
  impChi2,
  impCurves,
  impCX,
  impFmt,
  impHorizonPaths,
  impLog10Second,
  impLY,
  impMse,
  impMu,
  impOrdinary,
  impProdLog10,
  impProdText,
  impRatioText,
  impRY,
  impTHalf,
  impTruncated,
  impTX,
  impWeighted,
  impCounts,
} from '../../src/lib/importance-sampling';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const Cs = Array.from({ length: Math.round((IMP_C.MAX - IMP_C.MIN) / IMP_C.STEP) + 1 }, (_, i) => +(IMP_C.MIN + i * IMP_C.STEP).toFixed(2));

describe('one step', () => {
  it('μ moves from π to q, and χ² = Σ π²/μ − 1 = Σ (π − μ)²/μ', () => {
    expect(impMu(0)).toEqual(IMP_PI);
    impMu(1).forEach((m, a) => expect(m).toBeCloseTo(IMP_Q[a], 12));
    expect(impChi2(IMP_PI, impMu(0))).toBe(0);
    expect(impChi2(IMP_PI, impMu(1))).toBeCloseTo(1.12, 12);
    expect(impChi2(IMP_PI, impMu(0.5))).toBeCloseTo(0.7 / 3, 12);
    for (const s of IMP_S) {
      const mu = impMu(s);
      expect(impChi2(IMP_PI, mu)).toBeCloseTo(IMP_PI.reduce((t, p, a) => t + (p - mu[a]) ** 2 / mu[a], 0), 12);
    }
  });

  it('ordinary importance sampling has expectation E_π[R] = 0.6 for every s, and its variance grows with the shift', () => {
    for (const s of IMP_S) expect(impOrdinary(impMu(s)).mean).toBeCloseTo(0.6, 12);
    expect(impOrdinary(impMu(0)).variance).toBeCloseTo(0.24, 12);
    expect(impOrdinary(impMu(0.5)).variance).toBeCloseTo(0.54, 12);
    expect(impOrdinary(impMu(1)).variance).toBeCloseTo(1.44, 12);
    for (let i = 1; i < IMP_S.length; i++) expect(impOrdinary(impMu(IMP_S[i])).variance).toBeGreaterThan(impOrdinary(impMu(IMP_S[i - 1])).variance);
  });

  it('truncation only cuts the weights above C: below the largest ρ it is biased downwards, above it equals the ordinary estimate', () => {
    const mu = impMu(0.5);
    const t1 = impTruncated(mu, 1);
    expect(t1.mean).toBeCloseTo(0.4, 12);
    expect(t1.bias).toBeCloseTo(-0.2, 12);
    expect(t1.variance).toBeCloseTo(0.24, 12);
    const t12 = impTruncated(mu, 1.2);
    expect(t12.mean).toBeCloseTo(0.48, 12);
    expect(t12.variance).toBeCloseTo(0.3456, 12);
    for (const C of [1.5, 3]) {
      expect(impTruncated(mu, C).bias).toBeCloseTo(0, 12);
      expect(impTruncated(mu, C).variance).toBeCloseTo(0.54, 12);
    }
    // y₁ 的 ρ = 1/3 < C，不受影响：把 reward 换成只有 y₁ 对，截到 1 也对 E_π[R] 无偏
    expect(impTruncated(mu, 1, IMP_PI, [1, 0, 0]).bias).toBeCloseTo(0, 12);
    for (const s of IMP_S)
      for (const C of Cs) {
        const t = impTruncated(impMu(s), C);
        expect(t.bias).toBeLessThanOrEqual(1e-12);
        expect(t.variance).toBeLessThanOrEqual(impOrdinary(impMu(s)).variance + 1e-12);
      }
  });

  it('the weighted (self-normalised) estimate is biased but its bias shrinks with N, and with ten samples its mean squared error is below the ordinary one', () => {
    expect(impCounts(10, 3)).toHaveLength(66);
    const mu = impMu(0.5);
    expect(impWeighted(mu, 1).mean).toBeCloseTo(0.4, 12); // 一个样本时就是 R 本身，期望是 E_μ[R]
    expect(impWeighted(mu, 2).mean).toBeCloseTo(0.500364, 6);
    const w = impWeighted(mu);
    expect(w.mean).toBeCloseTo(0.583169, 6);
    expect(w.mse).toBeCloseTo(0.02858, 5);
    const bias = [1, 2, 5, 10, 20].map((N) => Math.abs(impWeighted(mu, N).bias));
    for (let i = 1; i < bias.length; i++) expect(bias[i]).toBeLessThan(bias[i - 1]);
    expect(impWeighted(impMu(0)).bias).toBeCloseTo(0, 12);
    expect(impWeighted(impMu(0)).mse).toBeCloseTo(0.024, 12);
    for (const s of IMP_S.slice(1)) expect(impWeighted(impMu(s)).mse).toBeLessThan(impOrdinary(impMu(s)).variance / 10);
  });

  it('with N = 10 samples the mean squared error has its minimum at an inner C: bias² falls and variance rises with C', () => {
    const best = (s: number) => Cs.reduce((b, C) => (impMse(impMu(s), C).mse < impMse(impMu(s), b).mse ? C : b), Cs[0]);
    expect(best(1)).toBe(2.15);
    expect(impMse(impMu(1), 2.15).mse.toFixed(5)).toBe('0.10286');
    expect(best(0.5)).toBe(1.3);
    expect(impMse(impMu(0.5), 1.3).mse).toBeCloseTo(0.04696, 12);
    for (const s of IMP_S)
      for (let i = 1; i < Cs.length; i++) {
        expect(impMse(impMu(s), Cs[i]).bias2).toBeLessThanOrEqual(impMse(impMu(s), Cs[i - 1]).bias2 + 1e-12);
        expect(impMse(impMu(s), Cs[i]).variance).toBeGreaterThanOrEqual(impMse(impMu(s), Cs[i - 1]).variance - 1e-12);
      }
  });
});

describe('T steps', () => {
  it('the second moment of the product is (1 + χ²)^T, so the variance is (1 + χ²)^T − 1 and the effective-sample ratio its inverse', () => {
    const c = impChi2(IMP_PI, impMu(0.05));
    expect(impLog10Second(c, 1000)).toBeCloseTo(1000 * Math.log10(1 + c), 10);
    expect(impProdLog10(c, 1)).toBeCloseTo(Math.log10(c), 12);
    expect(impProdText(c, 1000)).toBe('54.4');
    expect(impRatioText(c, 1000)).toBe('1.8%');
    expect(impTHalf(c)).toBeCloseTo(Math.log(2) / Math.log(1 + c), 12);
    expect(impFmt(impTHalf(c), 1)).toBe('172.6');
    expect(impProdText(impChi2(IMP_PI, impMu(0.02)), 1000)).toBe('1.01');
    expect(impRatioText(impChi2(IMP_PI, impMu(0.02)), 1000)).toBe('49.6%');
  });

  it('writes huge and tiny values from their logarithms instead of overflowing', () => {
    const c = impChi2(IMP_PI, impMu(1));
    expect((1 + c) ** 1000).toBe(Infinity);
    expect(impProdText(c, 1000)).toBe('2.2×10³²⁶');
    expect(impRatioText(c, 1000)).toBe('4.6×10⁻³²⁷');
    expect(impProdText(impChi2(IMP_PI, impMu(0.1)), 1000)).toBe('1.4×10⁶');
    // 尾数四舍五入到 10.0 时进一位
    expect(impProdText(10 ** (5.99999 / 1000) - 1, 1000)).toBe('1.0×10⁶');
    expect(impRatioText(10 ** (2.99999 / 1000) - 1, 1000)).toBe('1.0×10⁻³');
    expect(impProdText(0, 1000)).toBe('0');
    expect(impRatioText(0, 1000)).toBe('100.0%');
    expect(impTHalf(0)).toBe(Infinity);
    expect(impProdLog10(0, 1000)).toBe(-Infinity);
  });
});

describe('the figure', () => {
  it('keeps every curve of the left panel inside its axis over the whole slider range', () => {
    expect(impCX(IMP_C.MIN)).toBe(IMPX.LX0);
    expect(impCX(IMP_C.MAX)).toBe(IMPX.LX1);
    expect(impTX(1)).toBe(IMPX.RX0);
    expect(impTX(1000)).toBe(IMPX.RX1);
    expect(impLY(0)).toBe(IMPX.Y0);
    expect(impLY(IMPX.L_MAX)).toBe(IMPX.Y1);
    expect(impRY(IMPX.LOG_MIN)).toBe(IMPX.Y0);
    expect(impRY(IMPX.LOG_MAX)).toBe(IMPX.Y1);
    expect(impRY(-Infinity)).toBe(IMPX.Y0);
    expect(impRY(500)).toBe(IMPX.Y1);
    let top = 0;
    for (const s of IMP_S) for (const C of Cs) top = Math.max(top, impMse(impMu(s), C).mse, impMse(impMu(s), C).bias2, impMse(impMu(s), C).variance);
    expect(top).toBeCloseTo(0.176, 12);
    expect(top).toBeLessThan(IMPX.L_MAX);
    for (const s of IMP_S) expect(impOrdinary(impMu(s)).variance / 10).toBeLessThan(IMPX.L_MAX);
    for (const s of IMP_S) expect(impWeighted(impMu(s)).mse).toBeLessThan(IMPX.L_MAX);
    const ys = impHorizonPaths(impChi2(IMP_PI, impMu(1))).prod.match(/ [\d.]+/g)!.map(Number);
    expect(Math.min(...ys)).toBe(IMPX.Y1);
    expect(Math.max(...ys)).toBeLessThanOrEqual(IMPX.Y0);
    expect(IMPX.LX1).toBeLessThan(IMPX.RX0 - 30);
  });

  it('reads out the initial state s = 0.5, C = 1.2', () => {
    const html = renderToStaticMarkup(<ImportancePlot s={0.5} C={1.2} />);
    expect(read(html, 'chi2')).toBe('0.2333');
    expect(read(html, 'ordmean')).toBe('0.600');
    expect(read(html, 'ordvar')).toBe('0.540');
    expect(read(html, 'ordn')).toBe('0.0540');
    expect(read(html, 'wmean')).toBe('0.583');
    expect(read(html, 'wmse')).toBe('0.0286');
    expect(read(html, 'tmean')).toBe('0.480');
    expect(read(html, 'bias')).toBe('−0.120');
    expect(read(html, 'mse')).toBe('0.0490');
    expect(read(html, 'prod')).toBe('1.2×10⁹¹');
    expect(read(html, 'ess')).toBe('8.3×10⁻⁹²');
    expect(read(html, 'half')).toBe('T = 3.3 时降到一半');
    expect(html).toContain('（超出纵轴，压在顶上）');
    expect(html).toContain('（压在底边）');
    expect(html).toContain(`<circle class="isx__dot" cx="${impCX(1.2)}" cy="${impLY(impMse(impMu(0.5), 1.2).mse)}"`);
  });

  it('moves with s and C, and only marks the clamped points', () => {
    const a = renderToStaticMarkup(<ImportancePlot s={0.02} C={1} />);
    expect(read(a, 'chi2')).toBe('0.0007');
    expect(read(a, 'prod')).toBe('1.01');
    expect(read(a, 'ess')).toBe('49.6%');
    expect(read(a, 'half')).toBe('T = 989.6 时降到一半');
    expect(a).not.toContain('压在');
    const b = renderToStaticMarkup(<ImportancePlot s={0} C={3} />);
    expect(read(b, 'chi2')).toBe('0.0000');
    expect(read(b, 'bias')).toBe('0.000');
    expect(read(b, 'prod')).toBe('0');
    expect(read(b, 'ess')).toBe('100.0%');
    expect(read(b, 'half')).toBe('不会下降');
    expect(b).toContain('（压在底边）');
    expect(b).not.toContain('压在顶上');
    expect(read(renderToStaticMarkup(<ImportancePlot s={1} C={2.15} />), 'half')).toBe('第 1 步就不到一半');
    expect(renderToStaticMarkup(<ImportancePlot s={1} C={1} />)).toContain('data-s="1.00" data-c="1.00"');
  });

  it('links the bars, the curves and the readouts by key, with transparent hit paths on the thin lines', () => {
    const html = renderToStaticMarkup(<ImportancePlot s={0.5} C={1.2} />);
    for (const k of ['chi2', 'ord', 'wis', 'trunc', 'prod', 'ess']) expect(count(html, new RegExp(`data-hl="${k}"`, 'g'))).toBe(2);
    expect(count(html, /class="isx__hit"/g)).toBe(5);
    expect(count(html, /class="isx__pi"/g)).toBe(3);
    expect(count(html, /class="isx__mu"/g)).toBe(3);
    expect(html).toContain('y₃（对） ρ = 1.50');
    // 哪组柱、哪条线是哪个：空心柱是 π、实心柱是 μ；两条横线是不截断的方差 / N 和加权的均方误差；三条曲线各画自己的值；右边两条是连乘的方差和有效样本比例
    const mu = impMu(0.5);
    const bh = (p: number) => p * IMPX.BAR_H;
    for (const a of [0, 1, 2]) {
      const x = IMPX.GROUP_X[a];
      expect(html).toContain(`<rect class="isx__pi" x="${x - IMPX.BAR_W - 1}" y="${IMPX.BAR_Y0 - bh(IMP_PI[a])}" width="${IMPX.BAR_W}" height="${bh(IMP_PI[a])}"></rect><rect class="isx__mu" x="${x + 1}" y="${IMPX.BAR_Y0 - bh(mu[a])}" width="${IMPX.BAR_W}" height="${bh(mu[a])}"></rect>`);
    }
    const hline = (cls: string, y: number) => `<line class="isx__hit" x1="${IMPX.LX0}" y1="${y}" x2="${IMPX.LX1}" y2="${y}"></line><line class="${cls}" x1="${IMPX.LX0}" y1="${y}" x2="${IMPX.LX1}" y2="${y}"></line>`;
    expect(html).toContain(`<g class="isx__ord" data-hl="ord">${hline('isx__ref', impLY(impOrdinary(mu).variance / 10))}</g>`);
    expect(html).toContain(`<g class="isx__wis" data-hl="wis">${hline('isx__ref isx__ref--wis', impLY(impWeighted(mu).mse))}</g>`);
    const c = impCurves(0.5);
    expect(html).toContain(`<g class="isx__trunc" data-hl="trunc"><path class="isx__hit" d="${c.mse}"></path><path class="isx__curve isx__curve--bias" d="${c.bias2}"></path><path class="isx__curve isx__curve--var" d="${c.variance}"></path><path class="isx__curve isx__curve--mse" d="${c.mse}"></path>`);
    const hz = impHorizonPaths(impChi2(IMP_PI, mu));
    expect(html).toContain(`<g class="isx__prod" data-hl="prod"><path class="isx__hit" d="${hz.prod}"></path><path class="isx__curve isx__curve--prod" d="${hz.prod}"></path>`);
    expect(html).toContain(`<g class="isx__ess" data-hl="ess"><path class="isx__hit" d="${hz.ess}"></path><path class="isx__curve isx__curve--ess" d="${hz.ess}"></path>`);
    expect(html).toContain(`<line class="isx__now" x1="${impCX(1.2)}" y1="${IMPX.Y1}" x2="${impCX(1.2)}" y2="${IMPX.Y0}"></line>`);
    expect(impFmt(-0.0004)).toBe('0.000');
  });
});
```

读数都是按公式算好的，Task 2 的 pytest 锁同样的数。几个能手算：s = 0.5 时 $\mu = (0.3, 0.3, 0.4)$，$\rho = (1/3, 1, 1.5)$，$\chi^2 = 0.01/0.3 + 0.09/0.3 + 0.36/0.4 - 1 = 0.2333$；普通的估计只在 $y_3$ 上不是 0，期望 $0.4 \times 1.5 = 0.6$，方差 $0.4 \times 1.5^2 - 0.36 = 0.54$；截到 $C = 1.2$ 时期望 $0.4 \times 1.2 = 0.48$，方差 $0.4 \times 1.44 - 0.2304 = 0.3456$，10 个样本平均的均方误差 $0.12^2 + 0.03456 = 0.0490$。加权的估计只和 10 个样本里每个回答被采到的次数有关（66 种），按多项分布枚举：期望 0.5832，均方误差 0.0286；一个样本时它就是 $R$ 本身，期望是 $\mathbb E_\mu[R] = 0.4$。s = 1 时 $\chi^2 = 1.12$，1000 步的 $(1 + \chi^2)^T$ 是 $10^{326}$ 量级，超出双精度，所以读数从对数写出来（测试先确认直接算是 `Infinity`）。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/importance-sampling.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/ImportanceExplorer'`（或 `../../src/lib/importance-sampling`）。

- [ ] **Step 3: 策略、估计的期望和方差、几何**

新建 `src/lib/importance-sampling.ts`：

```ts
/**
 * importance-sampling 页「图示」：目标策略 π 是 3 个回答上的固定分布，行为策略 μ = (1 − s)π + s·q 由「偏移」s 控制。
 * 左图是截到 C 以后 N 个样本平均的偏差平方、方差和均方误差随 C 的变化，和不截断、加权（自归一化）两种估计的均方误差比；右图是 T 步的权重连乘以后的方差
 * (1 + χ²)^T − 1 和有效样本量的比例 (1 + χ²)^−T（每一步都是同样的 π、μ，互相独立）。
 * 3 个回答可以全部枚举，所以期望和方差都按公式精确算出；和 solutions/rl-basics/importance_sampling.py 是同一套算法。
 */

/** 目标策略 π、s = 1 时的行为策略 q、每个回答的 reward（只有 y₃ 对） */
export const IMP_PI = [0.1, 0.3, 0.6];
export const IMP_Q = [0.5, 0.3, 0.2];
export const IMP_R = [0, 0, 1];
export const IMP_NAMES = ['y₁', 'y₂', 'y₃'];
/** 「偏移」滑块的取值：0 附近取得密，好看清每步的 χ² 很小时连乘的效果 */
export const IMP_S = [0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1];
export const IMP_S_INIT = 11;
/** 截断阈值 C 的范围（步长 0.05） */
export const IMP_C = { MIN: 1, MAX: 3, STEP: 0.05, INIT: 1.2 };
/** 左图里取平均的样本数 */
export const IMP_N = 10;
/** 右图的视野 T：1 到 1000，对数轴 */
export const IMP_T_MAX = 1000;

/** μ = (1 − s)π + s·q */
export function impMu(s: number): number[] {
  return IMP_PI.map((p, a) => (1 - s) * p + s * IMP_Q[a]);
}

/** χ²(π‖μ) = Σ π²/μ − 1 = E_μ[ρ²] − 1 */
export function impChi2(pi: number[], mu: number[]): number {
  return pi.reduce((s, p, a) => s + (p * p) / mu[a], 0) - 1;
}

/** 普通重要性采样的一个样本 ρ(y)R(y)，y ~ μ：期望和方差 */
export function impOrdinary(mu: number[], pi: number[] = IMP_PI, R: number[] = IMP_R) {
  const mean = mu.reduce((s, m, a) => s + m * (pi[a] / m) * R[a], 0);
  const second = mu.reduce((s, m, a) => s + m * ((pi[a] / m) * R[a]) ** 2, 0);
  return { mean, variance: second - mean * mean };
}

/** 截到 C 的一个样本 min(ρ, C)·R：期望、偏差（相对 E_π[R]）和方差 */
export function impTruncated(mu: number[], C: number, pi: number[] = IMP_PI, R: number[] = IMP_R) {
  const w = mu.map((m, a) => Math.min(pi[a] / m, C));
  const mean = mu.reduce((s, m, a) => s + m * w[a] * R[a], 0);
  const second = mu.reduce((s, m, a) => s + m * (w[a] * R[a]) ** 2, 0);
  const target = pi.reduce((s, p, a) => s + p * R[a], 0);
  return { mean, bias: mean - target, variance: second - mean * mean };
}

/** N 个样本平均：偏差不变，方差除以 N */
export function impMse(mu: number[], C: number, N: number = IMP_N) {
  const t = impTruncated(mu, C);
  return { bias2: t.bias * t.bias, variance: t.variance / N, mse: t.bias * t.bias + t.variance / N };
}

/** 把 N 个样本分给 K 个回答的所有次数组合，按字典序 */
export function impCounts(N: number, K: number): number[][] {
  if (K === 1) return [[N]];
  const out: number[][] = [];
  for (let c = N; c >= 0; c--) for (const rest of impCounts(N - c, K - 1)) out.push([c, ...rest]);
  return out;
}

const fact = (n: number): number => (n <= 1 ? 1 : n * fact(n - 1));

/** 加权（自归一化）的估计 Σρ·R / Σρ，N 个样本：估计只和每个回答被采到的次数有关，按次数枚举，概率是多项分布 */
export function impWeighted(mu: number[], N: number = IMP_N, pi: number[] = IMP_PI, R: number[] = IMP_R) {
  const rho = mu.map((m, a) => pi[a] / m);
  let mean = 0;
  let second = 0;
  for (const c of impCounts(N, mu.length)) {
    const w = c.reduce((t, n, a) => (t * mu[a] ** n) / fact(n), fact(N));
    const v = c.reduce((t, n, a) => t + n * rho[a] * R[a], 0) / c.reduce((t, n, a) => t + n * rho[a], 0);
    mean += w * v;
    second += w * v * v;
  }
  const target = pi.reduce((t, p, a) => t + p * R[a], 0);
  const variance = second - mean * mean;
  return { mean, bias: mean - target, mse: (mean - target) ** 2 + variance };
}

/** T 步的权重连乘：E_μ[(Πρ)²] = (1 + χ²)^T，返回 log10 的 (1 + χ²)^T（连乘的方差是它减 1，有效样本量的比例是它的倒数） */
export function impLog10Second(chi2: number, T: number): number {
  return T * Math.log10(1 + chi2);
}

/** log10 的 (1 + χ²)^T − 1，也就是 T 步连乘的方差；χ² = 0 时方差是 0，返回 −∞（画图时压在底边） */
export function impProdLog10(chi2: number, T: number): number {
  const L = T * Math.log1p(chi2);
  if (L === 0) return -Infinity;
  return L < 30 ? Math.log10(Math.expm1(L)) : L / Math.LN10;
}

/** 有效样本量的比例降到一半的 T：ln 2 / ln(1 + χ²)；χ² = 0 时是 ln 2 / 0 = ∞，不会下降 */
export function impTHalf(chi2: number): number {
  return Math.log(2) / Math.log1p(chi2);
}

/** 图的几何：上面一条是 3 个回答的 π 和 μ，下面左图横轴是 C，右图横轴是 log T、纵轴是对数轴 */
export const IMPX = {
  W: 320,
  H: 278,
  /** 上面的柱：概率 1 对应 BAR_H，底边在 BAR_Y0 */
  BAR_Y0: 66,
  BAR_H: 44,
  BAR_W: 14,
  GROUP_X: [70, 160, 250],
  /** 下面两张图共用的纵向范围 */
  Y0: 196,
  Y1: 104,
  /** 左图：C 从 IMP_C.MIN 到 IMP_C.MAX，纵轴 0 到 L_MAX */
  LX0: 34,
  LX1: 146,
  L_MAX: 0.2,
  /** 右图：T 从 1 到 1000，纵轴 10^LOG_MIN 到 10^LOG_MAX */
  RX0: 194,
  RX1: 306,
  LOG_MIN: -3,
  LOG_MAX: 3,
  LEGEND_Y1: 230,
  LEGEND_Y2: 246,
  LEGEND_Y3: 262,
  LEGEND_X1: 34,
  LEGEND_X2: 194,
};

export function impCX(C: number): number {
  return IMPX.LX0 + ((C - IMP_C.MIN) / (IMP_C.MAX - IMP_C.MIN)) * (IMPX.LX1 - IMPX.LX0);
}

/** 左图的纵坐标；超出纵轴的部分压在顶上（整个滑块范围内不会超出，测试里检查） */
export function impLY(v: number): number {
  return IMPX.Y0 - (Math.min(Math.max(v, 0), IMPX.L_MAX) / IMPX.L_MAX) * (IMPX.Y0 - IMPX.Y1);
}

export function impTX(T: number): number {
  return IMPX.RX0 + (Math.log10(T) / Math.log10(IMP_T_MAX)) * (IMPX.RX1 - IMPX.RX0);
}

/** 右图的纵坐标（参数是 log10 的值）；超出纵轴的部分压在顶上或底边 */
export function impRY(log10v: number): number {
  const c = Math.min(Math.max(log10v, IMPX.LOG_MIN), IMPX.LOG_MAX);
  return IMPX.Y0 - ((c - IMPX.LOG_MIN) / (IMPX.LOG_MAX - IMPX.LOG_MIN)) * (IMPX.Y0 - IMPX.Y1);
}

/** 左图的三条曲线，C 每 0.05 取一个点 */
export function impCurves(s: number): { bias2: string; variance: string; mse: string } {
  const mu = impMu(s);
  const n = Math.round((IMP_C.MAX - IMP_C.MIN) / IMP_C.STEP);
  const pts = Array.from({ length: n + 1 }, (_, i) => {
    const C = +(IMP_C.MIN + i * IMP_C.STEP).toFixed(2);
    return { x: impCX(C).toFixed(1), ...impMse(mu, C) };
  });
  const path = (k: 'bias2' | 'variance' | 'mse') => pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x} ${impLY(p[k]).toFixed(1)}`).join(' ');
  return { bias2: path('bias2'), variance: path('variance'), mse: path('mse') };
}

/** 右图的两条曲线：T 取 1 到 1000 的 61 个对数等距点 */
export function impHorizonPaths(chi2: number): { prod: string; ess: string } {
  const Ts = Array.from({ length: 61 }, (_, i) => 10 ** ((i / 60) * Math.log10(IMP_T_MAX)));
  const prod = Ts.map((T, i) => `${i === 0 ? 'M' : 'L'}${impTX(T).toFixed(1)} ${impRY(impProdLog10(chi2, T)).toFixed(1)}`).join(' ');
  const ess = Ts.map((T, i) => `${i === 0 ? 'M' : 'L'}${impTX(T).toFixed(1)} ${impRY(-impLog10Second(chi2, T)).toFixed(1)}`).join(' ');
  return { prod, ess };
}

/** 数字的写法：真正的负号；绝对值不到末位的一半时写 0 */
export function impFmt(v: number, digits = 3): string {
  if (Math.abs(v) < 0.5 * 10 ** -digits) return (0).toFixed(digits);
  return v.toFixed(digits).replace('-', '−');
}

const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };

/** 用 log10 的值写成 m×10ⁿ（m 保留 1 位小数） */
function sci(log10v: number): string {
  let e = Math.floor(log10v);
  let m = 10 ** (log10v - e);
  if (+m.toFixed(1) >= 10) {
    m /= 10;
    e += 1;
  }
  return `${m.toFixed(1)}×10${String(e).split('').map((ch) => SUP[ch]).join('')}`;
}

/** 3 位有效数字，1000 以上写整数 */
function sig3(v: number): string {
  if (v === 0) return '0';
  return v >= 1000 ? v.toFixed(0) : v.toPrecision(3);
}

/** T 步连乘的方差 (1 + χ²)^T − 1：10⁴ 以下写 3 位有效数字，以上写成 m×10ⁿ（这时减 1 可以忽略） */
export function impProdText(chi2: number, T: number): string {
  const L = T * Math.log1p(chi2);
  return L < Math.log(1e4) ? sig3(Math.expm1(L)) : sci(L / Math.LN10);
}

/** 有效样本量的比例 (1 + χ²)^−T：不小于 1% 时写百分数（1 位小数），更小时写成 m×10⁻ⁿ */
export function impRatioText(chi2: number, T: number): string {
  const lg = -impLog10Second(chi2, T);
  return lg >= -2 ? `${(100 * 10 ** lg).toFixed(1)}%` : sci(lg);
}
```

- [ ] **Step 4: 组件**

新建 `src/components/viz/ImportanceExplorer.tsx`：

```tsx
import {
  IMP_C,
  IMP_N,
  IMP_NAMES,
  IMP_PI,
  IMP_R,
  IMP_S,
  IMP_S_INIT,
  IMP_T_MAX,
  IMPX,
  impChi2,
  impCurves,
  impCX,
  impFmt,
  impHorizonPaths,
  impLog10Second,
  impLY,
  impMse,
  impMu,
  impOrdinary,
  impProdLog10,
  impProdText,
  impRatioText,
  impRY,
  impTHalf,
  impTruncated,
  impTX,
  impWeighted,
} from '../../lib/importance-sampling';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  s: number;
  C: number;
}

const vec = (v: number[]) => `(${v.map((x) => impFmt(x, 2)).join(', ')})`;

/**
 * 上面一条是 3 个回答的 π（空心的柱）和 μ（实心的柱），柱下写出 ρ = π/μ。
 * 左下是截到 C 以后 N 个样本平均的偏差平方（灰色虚线）、方差（灰色实线）和均方误差（主色），竖线是当前的 C；
 * 两条横线是不截断（灰色点线，对 E_π[R] 无偏，均方误差就是方差）和加权（主色虚线）的估计在 N 个样本时的均方误差。
 * 右下是 T 步连乘以后权重的方差（主色）和有效样本量的比例（灰色），纵轴是对数轴，超出的部分压在边上。
 * 联动 key：chi2（柱和 χ² 那一行读数 ↔ importance_sampling.py 里算 χ² 的一行）、ord（不截断的横线和读数 ↔ ordinary_is 的 return）、wis（加权的横线和读数 ↔ weighted_is 的 return）、
 * trunc（三条曲线和读数 ↔ truncate_weights 里取 min 的一行）、prod（连乘方差的曲线和读数 ↔ trajectory_weights 里连乘的一行）、ess（比例的曲线和读数 ↔ ess 的 return）。
 */
export function ImportancePlot({ s, C }: Props) {
  const mu = impMu(s);
  const chi2 = impChi2(IMP_PI, mu);
  const ord = impOrdinary(mu);
  const tr = impTruncated(mu, C);
  const m = impMse(mu, C);
  const wis = impWeighted(mu);
  const curves = impCurves(s);
  const hz = impHorizonPaths(chi2);
  const lg = impLog10Second(chi2, IMP_T_MAX);
  const prodLog = impProdLog10(chi2, IMP_T_MAX);
  const half = impTHalf(chi2);
  const bh = (p: number) => p * IMPX.BAR_H;
  return (
    <div className="isx" data-s={impFmt(s, 2)} data-c={impFmt(C, 2)}>
      <Board width={IMPX.W} height={IMPX.H} label={`偏移 s = ${impFmt(s, 2)}：χ² = ${impFmt(chi2, 4)}；截到 C = ${impFmt(C, 2)} 时 ${IMP_N} 个样本平均的均方误差 ${impFmt(m.mse, 4)}；${IMP_T_MAX} 步连乘的方差 ${impProdText(chi2, IMP_T_MAX)}`}>
        <text className="isx__title" x={IMPX.LX0 - 26} y={12}>
          π（空心）和 μ（实心）
        </text>
        <g className="isx__bars" data-hl="chi2">
          {IMP_NAMES.map((name, a) => {
            const x = IMPX.GROUP_X[a];
            return (
              <g key={name}>
                <rect className="isx__pi" x={x - IMPX.BAR_W - 1} y={IMPX.BAR_Y0 - bh(IMP_PI[a])} width={IMPX.BAR_W} height={bh(IMP_PI[a])} />
                <rect className="isx__mu" x={x + 1} y={IMPX.BAR_Y0 - bh(mu[a])} width={IMPX.BAR_W} height={bh(mu[a])} />
                <text className="isx__tick" x={x} y={IMPX.BAR_Y0 + 11} textAnchor="middle">
                  {`${name}${IMP_R[a] === 1 ? '（对）' : ''} ρ = ${impFmt(IMP_PI[a] / mu[a], 2)}`}
                </text>
              </g>
            );
          })}
        </g>
        <line className="isx__axis" x1={IMPX.LX0} y1={IMPX.BAR_Y0} x2={IMPX.RX1} y2={IMPX.BAR_Y0} />
        <text className="isx__title" x={IMPX.LX0 - 26} y={IMPX.Y1 - 10}>
          {`截到 C，${IMP_N} 个样本平均`}
        </text>
        <text className="isx__title" x={IMPX.RX0 - 26} y={IMPX.Y1 - 10}>
          T 步连乘
        </text>
        {[0, 0.1, 0.2].map((t) => (
          <g key={`l${t}`}>
            <line className="isx__grid" x1={IMPX.LX0} y1={impLY(t)} x2={IMPX.LX1} y2={impLY(t)} />
            <text className="isx__tick" x={IMPX.LX0 - 4} y={impLY(t) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        {[-3, 0, 3].map((t) => (
          <g key={`r${t}`}>
            <line className="isx__grid" x1={IMPX.RX0} y1={impRY(t)} x2={IMPX.RX1} y2={impRY(t)} />
            <text className="isx__tick" x={IMPX.RX0 - 4} y={impRY(t) + 3} textAnchor="end">
              {t === 0 ? '1' : `10${t < 0 ? '⁻³' : '³'}`}
            </text>
          </g>
        ))}
        <line className="isx__axis" x1={IMPX.LX0} y1={IMPX.Y0} x2={IMPX.LX1} y2={IMPX.Y0} />
        <line className="isx__axis" x1={IMPX.RX0} y1={IMPX.Y0} x2={IMPX.RX1} y2={IMPX.Y0} />
        {[1, 2, 3].map((t) => (
          <text key={`c${t}`} className="isx__tick" x={impCX(t)} y={IMPX.Y0 + 11} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="isx__tick" x={IMPX.LX1} y={IMPX.Y0 + 21} textAnchor="end">
          C
        </text>
        {[1, 10, 100, 1000].map((t) => (
          <text key={`t${t}`} className="isx__tick" x={impTX(t)} y={IMPX.Y0 + 11} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="isx__tick" x={IMPX.RX1} y={IMPX.Y0 + 21} textAnchor="end">
          T
        </text>
        <line className="isx__now" x1={impCX(C)} y1={IMPX.Y1} x2={impCX(C)} y2={IMPX.Y0} />
        <g className="isx__ord" data-hl="ord">
          <line className="isx__hit" x1={IMPX.LX0} y1={impLY(ord.variance / IMP_N)} x2={IMPX.LX1} y2={impLY(ord.variance / IMP_N)} />
          <line className="isx__ref" x1={IMPX.LX0} y1={impLY(ord.variance / IMP_N)} x2={IMPX.LX1} y2={impLY(ord.variance / IMP_N)} />
        </g>
        <g className="isx__wis" data-hl="wis">
          <line className="isx__hit" x1={IMPX.LX0} y1={impLY(wis.mse)} x2={IMPX.LX1} y2={impLY(wis.mse)} />
          <line className="isx__ref isx__ref--wis" x1={IMPX.LX0} y1={impLY(wis.mse)} x2={IMPX.LX1} y2={impLY(wis.mse)} />
        </g>
        <g className="isx__trunc" data-hl="trunc">
          <path className="isx__hit" d={curves.mse} />
          <path className="isx__curve isx__curve--bias" d={curves.bias2} />
          <path className="isx__curve isx__curve--var" d={curves.variance} />
          <path className="isx__curve isx__curve--mse" d={curves.mse} />
          <circle className="isx__dot" cx={impCX(C)} cy={impLY(m.mse)} r={3.5} />
        </g>
        <g className="isx__prod" data-hl="prod">
          <path className="isx__hit" d={hz.prod} />
          <path className="isx__curve isx__curve--prod" d={hz.prod} />
          <circle className="isx__dot" cx={impTX(IMP_T_MAX)} cy={impRY(prodLog)} r={3} />
        </g>
        <g className="isx__ess" data-hl="ess">
          <path className="isx__hit" d={hz.ess} />
          <path className="isx__curve isx__curve--ess" d={hz.ess} />
          <circle className="isx__ring" cx={impTX(IMP_T_MAX)} cy={impRY(-lg)} r={3} />
        </g>
        <g className="isx__legend">
          <line className="isx__key isx__key--mse" x1={IMPX.LEGEND_X1} y1={IMPX.LEGEND_Y1} x2={IMPX.LEGEND_X1 + 14} y2={IMPX.LEGEND_Y1} />
          <text x={IMPX.LEGEND_X1 + 18} y={IMPX.LEGEND_Y1 + 3}>
            均方误差
          </text>
          <line className="isx__key isx__key--var" x1={IMPX.LEGEND_X1 + 66} y1={IMPX.LEGEND_Y1} x2={IMPX.LEGEND_X1 + 80} y2={IMPX.LEGEND_Y1} />
          <text x={IMPX.LEGEND_X1 + 84} y={IMPX.LEGEND_Y1 + 3}>
            方差
          </text>
          <line className="isx__key isx__key--bias" x1={IMPX.LEGEND_X1} y1={IMPX.LEGEND_Y2} x2={IMPX.LEGEND_X1 + 14} y2={IMPX.LEGEND_Y2} />
          <text x={IMPX.LEGEND_X1 + 18} y={IMPX.LEGEND_Y2 + 3}>
            偏差平方
          </text>
          <line className="isx__key isx__key--ref" x1={IMPX.LEGEND_X1 + 66} y1={IMPX.LEGEND_Y2} x2={IMPX.LEGEND_X1 + 80} y2={IMPX.LEGEND_Y2} />
          <text x={IMPX.LEGEND_X1 + 84} y={IMPX.LEGEND_Y2 + 3}>
            不截断
          </text>
          <line className="isx__key isx__key--wis" x1={IMPX.LEGEND_X1} y1={IMPX.LEGEND_Y3} x2={IMPX.LEGEND_X1 + 14} y2={IMPX.LEGEND_Y3} />
          <text x={IMPX.LEGEND_X1 + 18} y={IMPX.LEGEND_Y3 + 3}>
            加权（自归一化）
          </text>
          <line className="isx__key isx__key--prod" x1={IMPX.LEGEND_X2} y1={IMPX.LEGEND_Y1} x2={IMPX.LEGEND_X2 + 14} y2={IMPX.LEGEND_Y1} />
          <text x={IMPX.LEGEND_X2 + 18} y={IMPX.LEGEND_Y1 + 3}>
            连乘的方差
          </text>
          <line className="isx__key isx__key--ess" x1={IMPX.LEGEND_X2} y1={IMPX.LEGEND_Y2} x2={IMPX.LEGEND_X2 + 14} y2={IMPX.LEGEND_Y2} />
          <text x={IMPX.LEGEND_X2 + 18} y={IMPX.LEGEND_Y2 + 3}>
            有效样本量的比例
          </text>
        </g>
      </Board>
      <div className="isx__read mono">
        <p className="isx__row" data-hl="chi2">
          {`偏移 s = ${impFmt(s, 2)}：μ = ${vec(mu)}，χ²(π‖μ) = `}
          <b data-v="chi2">{impFmt(chi2, 4)}</b>
        </p>
        <p className="isx__row" data-hl="ord">
          {'不截断，一个样本：期望 '}
          <b data-v="ordmean">{impFmt(ord.mean, 3)}</b>
          {'，方差 '}
          <b data-v="ordvar">{impFmt(ord.variance, 3)}</b>
          {`；${IMP_N} 个平均以后 `}
          <b data-v="ordn">{impFmt(ord.variance / IMP_N, 4)}</b>
        </p>
        <p className="isx__row" data-hl="wis">
          {`加权（自归一化），${IMP_N} 个样本：期望 `}
          <b data-v="wmean">{impFmt(wis.mean, 3)}</b>
          {'，均方误差 '}
          <b data-v="wmse">{impFmt(wis.mse, 4)}</b>
        </p>
        <p className="isx__row" data-hl="trunc">
          {`截到 C = ${impFmt(C, 2)}：期望 `}
          <b data-v="tmean">{impFmt(tr.mean, 3)}</b>
          {'，偏差 '}
          <b data-v="bias">{impFmt(tr.bias, 3)}</b>
          {`；${IMP_N} 个平均以后均方误差 `}
          <b data-v="mse">{impFmt(m.mse, 4)}</b>
          {` = 偏差平方 ${impFmt(m.bias2, 4)} + 方差 ${impFmt(m.variance, 4)}`}
        </p>
        <p className="isx__row" data-hl="prod">
          {`T = ${IMP_T_MAX} 步连乘：权重的方差 (1 + χ²)^T − 1 = `}
          <b data-v="prod">{impProdText(chi2, IMP_T_MAX)}</b>
          {prodLog > IMPX.LOG_MAX ? '（超出纵轴，压在顶上）' : prodLog < IMPX.LOG_MIN ? '（压在底边）' : ''}
        </p>
        <p className="isx__row" data-hl="ess">
          {'有效样本量的比例 (1 + χ²)^−T = '}
          <b data-v="ess">{impRatioText(chi2, IMP_T_MAX)}</b>
          {-lg < IMPX.LOG_MIN ? '（压在底边）' : ''}
          {'；'}
          <b data-v="half">{half === Infinity ? '不会下降' : half < 1 ? '第 1 步就不到一半' : `T = ${impFmt(half, 1)} 时降到一半`}</b>
        </p>
      </div>
    </div>
  );
}

/** 拖动行为策略的偏移 s 和截断阈值 C，看 χ²、截断的偏差和方差，以及 T 步连乘以后的方差和有效样本量（importance-sampling 页「图示」） */
export default function ImportanceExplorer() {
  const n = Math.round((IMP_C.MAX - IMP_C.MIN) / IMP_C.STEP);
  return (
    <Explorable
      label="重要性权重的方差：拖动行为策略的偏移 s，看 χ² 和 T 步连乘以后的方差、有效样本量；拖动截断阈值 C，看偏差和方差怎样交换"
      params={[
        { key: 's', label: '行为策略的偏移 s', min: 0, max: IMP_S.length - 1, initial: IMP_S_INIT, format: (v) => impFmt(IMP_S[v], 2) },
        { key: 'C', label: '截断阈值 C', min: 0, max: n, initial: Math.round((IMP_C.INIT - IMP_C.MIN) / IMP_C.STEP), format: (v) => impFmt(IMP_C.MIN + v * IMP_C.STEP, 2) },
      ]}
    >
      {({ s, C }) => (
        <>
          <ImportancePlot s={IMP_S[s]} C={+(IMP_C.MIN + C * IMP_C.STEP).toFixed(2)} />
          <p className="isx__note">
            {`一道题、3 个回答 ${IMP_NAMES.join('、')}（一步生成完），只有 y₃ 对（reward 1）。要估计的是目标策略 π = ${vec(IMP_PI)} 下的 E_π[R] = 0.6，样本却来自行为策略 μ = (1 − s)π + s·(0.5, 0.3, 0.2)。一个样本的估计是 ρ(y)R(y)，截断时把 ρ 换成 min(ρ, C)；左下图是 ${IMP_N} 个样本取平均，偏差不变、方差除以 ${IMP_N}；加权的估计是 Σρ·R / Σρ。右下图假设 T 步里每一步都是同样的 π 和 μ、互相独立，权重连乘；有效样本量的比例按样本很多时的极限 1/E_μ[(Πρ)²] 算。读数按 3 个回答枚举，精确算出。示意。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

偏移的滑块取 0 到 16 的整数，是 `IMP_S` 的下标；C 的滑块取 0 到 40 的整数，显示 $1 + 0.05v$（`format`），传给 `ImportancePlot` 前用 `toFixed(2)` 去掉浮点的尾巴。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/importance-sampling.test.tsx`
Expected：`Tests  11 passed (11)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- ImportanceExplorer（importance-sampling 的「图示」：π 和 μ 的柱，截到 C 以后的偏差平方、方差和均方误差，不截断和加权的均方误差，T 步连乘的方差和有效样本量的比例） ---------- */
.isx .viz-svg { max-width: 560px; margin-inline: auto; }
.isx__pi { fill: var(--surface); stroke: var(--text-2); stroke-width: 1.2; }
.isx__mu { fill: var(--accent); }
.isx__grid { stroke: var(--border); stroke-width: 1; }
.isx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .isx__tick { font-size: 8px; fill: var(--text-2); }
.viz-svg .isx__title { font-size: 8.5px; fill: var(--text); }
.isx__curve { fill: none; stroke-width: 1.5; }
.isx__curve--bias, .isx__curve--var { stroke: var(--text-2); }
.isx__curve--bias { stroke-dasharray: 4 3; }
.isx__curve--mse, .isx__curve--prod { stroke: var(--accent); stroke-width: 2.2; }
.isx__curve--ess { stroke: var(--text-2); stroke-width: 2; }
/* 细线外面套一条透明的粗线，接得到指针 */
.viz-svg .isx__hit, .viz-svg [data-hl-on] .isx__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.isx__ref { stroke: var(--text-2); stroke-width: 1.2; stroke-dasharray: 1 2; }
.isx__ref--wis { stroke: var(--accent); stroke-width: 1.5; stroke-dasharray: 5 3; }
.isx__now { stroke: var(--viz-muted); stroke-width: 1; opacity: 0.7; }
.isx__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1.2; }
.isx__ring { fill: var(--surface); stroke: var(--text-2); stroke-width: 1.5; }
.viz-svg .isx__legend text { font-size: 8.5px; fill: var(--text-2); }
.isx__key { stroke-width: 1.5; }
.isx__key--bias, .isx__key--var { stroke: var(--text-2); }
.isx__key--bias { stroke-dasharray: 4 3; }
.isx__key--ref { stroke: var(--text-2); stroke-width: 1.2; stroke-dasharray: 1 2; }
.isx__key--mse, .isx__key--prod { stroke: var(--accent); stroke-width: 2.2; }
.isx__key--wis { stroke: var(--accent); stroke-dasharray: 5 3; }
.isx__key--ess { stroke: var(--text-2); stroke-width: 2; }
.isx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.isx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.isx__read b { color: var(--accent); }
.isx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.isx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

均方误差和连乘的方差用主色的粗线，加权的均方误差是主色的虚线，偏差平方（虚线）、方差和有效样本量的比例用 `--text-2` 的灰色，不截断的方差是灰色的点线。π 的柱是空心的灰框，μ 的柱是主色的实心。细线外面套一条透明的粗线接指针（和 `blx__hit` 一样）。没有新的文字和背景组合，`contrast.test.ts` 不用改；滑块右边的数字（最长 `1.00`）放得进默认的宽度。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/importance-sampling.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/9c-logs/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 11 条改 `src/lib/importance-sampling.ts`，第 12 到 17 条改 `src/components/viz/ImportanceExplorer.tsx`（哪条曲线、哪组柱是哪个，每条刚好挂一条测试）：
1. χ² 少减 1：`pi.reduce((s, p, a) => s + (p * p) / mu[a], 0) - 1` 改成 `pi.reduce((s, p, a) => s + (p * p) / mu[a], 0)`：`5 failed`
2. 截断截错了一边：`Math.min(pi[a] / m, C)` 改成 `Math.max(pi[a] / m, C)`：`5 failed`
3. 平均以后的方差忘了除以 N：`variance: t.variance / N, mse` 改成 `variance: t.variance, mse`：`1 failed`
4. 均方误差里的方差忘了除以 N：`mse: t.bias * t.bias + t.variance / N` 改成 `mse: t.bias * t.bias + t.variance`：`3 failed`
5. 连乘忘了乘 T：`return T * Math.log10(1 + chi2);` 改成 `return Math.log10(1 + chi2);`：`4 failed`
6. 连乘的方差忘了减 1：`L < 30 ? Math.log10(Math.expm1(L)) : L / Math.LN10` 改成 `L / Math.LN10`：`1 failed`
7. 权重写反成 μ/π：`s + m * (pi[a] / m) * R[a]` 改成 `s + m * (m / pi[a]) * R[a]`：`2 failed`
8. 尾数四舍五入到 10.0 时不进位：`if (+m.toFixed(1) >= 10) {` 改成 `if (false) {`：`1 failed`
9. 截断的偏差不减目标值：`bias: mean - target, variance` 改成 `bias: mean, variance`：`5 failed`
10. 行为策略的两端写反：`(1 - s) * p + s * IMP_Q[a]` 改成 `(1 - s) * IMP_Q[a] + s * p`：`8 failed`
11. 加权的估计除以样本数而不是权重之和：`/ c.reduce((t, n, a) => t + n * rho[a], 0);` 改成 `/ N;`：`2 failed`
12. 偏差平方的曲线画成了方差：`d={curves.bias2}` 改成 `d={curves.variance}`：`1 failed`
13. 均方误差的曲线画成了方差：`<path className="isx__curve isx__curve--mse" d={curves.mse} />` 改成 `<path className="isx__curve isx__curve--mse" d={curves.variance} />`：`1 failed`
14. 有效样本比例的曲线画成了连乘的方差：`<path className="isx__curve isx__curve--ess" d={hz.ess} />` 改成 `<path className="isx__curve isx__curve--ess" d={hz.prod} />`：`1 failed`
15. 不截断的横线画在加权的均方误差上：`<line className="isx__ref" x1={IMPX.LX0} y1={impLY(ord.variance / IMP_N)} x2={IMPX.LX1} y2={impLY(ord.variance / IMP_N)} />` 改成 `<line className="isx__ref" x1={IMPX.LX0} y1={impLY(wis.mse)} x2={IMPX.LX1} y2={impLY(wis.mse)} />`：`1 failed`
16. 空心柱画成了 μ：`<rect className="isx__pi" x={x - IMPX.BAR_W - 1} y={IMPX.BAR_Y0 - bh(IMP_PI[a])} width={IMPX.BAR_W} height={bh(IMP_PI[a])} />` 改成 `<rect className="isx__pi" x={x - IMPX.BAR_W - 1} y={IMPX.BAR_Y0 - bh(mu[a])} width={IMPX.BAR_W} height={bh(mu[a])} />`：`1 failed`
17. 竖线不跟着 C 走：`<line className="isx__now" x1={impCX(C)} y1={IMPX.Y1} x2={impCX(C)} y2={IMPX.Y0} />` 改成 `<line className="isx__now" x1={impCX(1)} y1={IMPX.Y1} x2={impCX(1)} y2={IMPX.Y0} />`：`1 failed`

第 1、2、7、9、11 条在 Task 2 的 Python 一侧有对应的错误，那边的测试也抓得住。

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `ImportanceExplorer`（importance-sampling，`client:visible`）：Explorable，两个滑块：行为策略的偏移 s（0、0.01、0.02、0.03、0.05、0.07、0.1、0.15，0.2 到 1 每档 0.1，默认 0.5）、截断阈值 C（1 到 3，每档 0.05，默认 1.2）。一道题、3 个回答 y₁ 到 y₃（一步生成完），只有 y₃ 对（reward 1）；目标策略 π = (0.1, 0.3, 0.6)，E_π[R] = 0.6，行为策略 μ = (1 − s)π + s·(0.5, 0.3, 0.2)。上面一条是 π（空心）和 μ（实心）的柱和每个回答的 ρ = π/μ；左下是截到 C 以后 10 个样本平均的偏差平方、方差和均方误差随 C 的曲线，两条横线是不截断（灰色点线，对 E_π[R] 无偏，均方误差就是方差）和加权（自归一化，主色虚线）的估计在 10 个样本时的均方误差（s = 0.5 时截断的均方误差在 C = 1.3 最小，0.0470，不截断是 0.0540，加权是 0.0286；s = 1 时截断的最小在 C = 2.15）；右下是 T 步（1 到 1000，对数轴）连乘以后权重的方差 (1 + χ²)^T − 1 和有效样本量的比例 (1 + χ²)^−T，假设每步的 π、μ 相同、互相独立，纵轴 10⁻³ 到 10³，超出的部分压在边上、读数里注明；读数是 T = 1000 的值（s = 0.05 时 χ² = 0.0040，方差 54.4、比例 1.8%，T = 172.6 时比例降到一半），很大和很小的数从对数写成 m×10ⁿ，不会溢出。联动 key：`chi2`、`ord`、`wis`、`trunc`、`prod`、`ess`。读数按 3 个回答（加权的估计按 10 个样本里每个回答被采到的次数）枚举，精确算出；数据和几何在 `src/lib/importance-sampling.ts`，和 `solutions/rl-basics/importance_sampling.py` 是同一套算法；`[data-hl-on]` 的样式在 `viz.css` 的 `isx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  106 passed (106)`、`Tests  872 passed (872)`；pytest `643 passed`；`83 page(s) built`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1145 passed`、`11 skipped`（这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/importance-sampling.ts src/components/viz/ImportanceExplorer.tsx | command grep -wE "PG|IS|MC|ESS|NPG|TRPO|PPO|OOD|KL|SAC|CQL|BC|MSE"`
Expected：没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/importance-sampling.ts src/components/viz/ImportanceExplorer.tsx tests/unit/importance-sampling.test.tsx src/styles/viz.css README.md
git commit -m "feat: ImportanceExplorer for importance-sampling (three one-step answers with only y₃ correct, a target policy (0.1, 0.3, 0.6) and a behaviour policy that moves from it towards (0.5, 0.3, 0.2) with a shift slider, χ² = Σ π²/μ − 1, the ordinary estimate unbiased for E_π[R] = 0.6 at every shift with a variance that grows with it, truncation at C trading bias for variance with the mean squared error of ten samples smallest at an inner C (1.3 at shift 0.5, 2.15 at shift 1), the weighted (self-normalised) estimate biased with a bias that shrinks with the number of samples and the lowest mean squared error of the three at ten samples (0.0286 at shift 0.5), and over T independent steps the variance (1 + χ²)^T − 1 of the product weight and the effective-sample ratio (1 + χ²)^−T on log axes, written from logarithms so that 10³²⁶ does not overflow, all computed exactly by enumerating the answers and, for the weighted estimate, the counts of each answer in ten samples)"
```

---

### Task 2: importance-sampling 知识点（NumPy 解法 + 页面 + E2E），rl-basics 模块的第七页；train-inference-mismatch、kl-estimators、grpo-variants、td-q-learning、policy-gradient、baseline-advantage 指过来

**推荐模型：** standard（内容照抄；六处已有页面的指向、两处 `related`、两个已有 spec 和 README 按原文替换）

**Files:**
- Create: `solutions/rl-basics/importance_sampling.py`、`solutions/rl-basics/test_importance_sampling.py`、`src/content/topics/rl-basics/importance-sampling.mdx`、`tests/e2e/importance-sampling.spec.ts`
- Modify: `src/content/topics/alignment-rl/train-inference-mismatch.mdx`（一句）、`src/content/topics/alignment-rl/kl-estimators.mdx`（一句、`related`）、`src/content/topics/alignment-rl/grpo-variants.mdx`（一句）、`src/content/topics/rl-basics/td-q-learning.mdx`（半句、`related`）、`src/content/topics/rl-basics/policy-gradient.mdx`（一句，9b）、`src/content/topics/rl-basics/baseline-advantage.mdx`（一个括号，9b）、`tests/e2e/td-q-learning.spec.ts`（`related` 的个数和测试名）、`tests/e2e/actor-critic.spec.ts`（模块顺序只查前 6 个，9b）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 1 的 `ImportanceExplorer`（默认导出）、六个联动 key 和 Task 1 Interfaces 里列的类名、`data-v`。
- Produces：
  - 页面 `rl-basics/importance-sampling`：标题「重要性采样：无偏、方差与截断」，`order: 7`，5 道题 `isamp-unbiased`（概念）、`isamp-horizon`（计算）、`isamp-compare`（对比）、`isamp-prefix`（概念）、`isamp-code`（手撕）；`related: [td-q-learning, kl-estimators]`（Task 4 加 on-off-policy，Task 6 加 trust-region）。
  - `importance_sampling.py`：`chi2(pi, mu)`、`ordinary_is(rho, f)`、`weighted_is(rho, f)`、`truncate_weights(rho, C)`、`truncated_is(rho, f, C)`、`ess(w)`、`trajectory_weights(rhos)`（形状 `[条数, T]`，按行累乘）、`full_trajectory_is(rhos, rewards)`、`per_decision_is(rhos, rewards)`（后两个返回每条轨迹一个估计）；区域外的常量 `PI`、`Q`、`R` 和 `behaviour(s)`（`(1 − s)π + s·Q`）。
  - `importance-sampling.spec.ts` 里讲 `related` 的测试名「six pages point here, and td-q-learning and kl-estimators are related both ways」和 `others` 清单，Task 4、6 会改。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-basics/test_importance_sampling.py`：

```python
from itertools import product
from math import exp, factorial, log

import numpy as np
import pytest

from importance_sampling import (
    PI,
    R,
    behaviour,
    chi2,
    ess,
    full_trajectory_is,
    ordinary_is,
    per_decision_is,
    trajectory_weights,
    truncate_weights,
    truncated_is,
    weighted_is,
)

# 图里「偏移」滑块的取值，和 src/lib/importance-sampling.ts 的 IMP_S 一样
S_GRID = [0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
C_GRID = [round(1 + 0.05 * i, 2) for i in range(41)]


def counts(N, K):
    """把 N 个样本分给 K 个回答的所有次数组合。"""
    if K == 1:
        return [(N,)]
    return [(c,) + rest for c in range(N, -1, -1) for rest in counts(N - c, K - 1)]


def exact(estimator, mu, N, f=R, **kw):
    """N 个样本独立地从 μ 采：估计只和每个回答被采到的次数有关，按次数枚举，返回精确的期望和方差。"""
    rho = PI / mu
    items = []
    for c in counts(N, len(mu)):
        ys = np.repeat(np.arange(len(mu)), c)
        p = factorial(N) * np.prod([m**n / factorial(n) for m, n in zip(mu, c)])
        items.append((p, estimator(rho[ys], f[ys], **kw)))
    mean = sum(p * v for p, v in items)
    return mean, sum(p * (v - mean) ** 2 for p, v in items)


def test_chi2_of_the_figure():
    assert chi2(PI, behaviour(0)) == pytest.approx(0, abs=1e-15)
    assert chi2(PI, behaviour(1)) == pytest.approx(1.12, abs=1e-12)
    assert chi2(PI, behaviour(0.5)) == pytest.approx(0.7 / 3, abs=1e-12)
    assert chi2(PI, behaviour(0.05)) == pytest.approx(0.004023, abs=1e-6)
    for s in S_GRID:
        mu = behaviour(s)
        rho = PI / mu
        assert chi2(PI, mu) == pytest.approx(mu @ rho**2 - 1, abs=1e-12)
        assert chi2(PI, mu) == pytest.approx(np.sum((PI - mu) ** 2 / mu), abs=1e-12)


@pytest.mark.parametrize("s", [0.05, 0.5, 1])
@pytest.mark.parametrize("N", [1, 2, 5])
def test_ordinary_is_is_unbiased_for_every_shift_and_sample_size(s, N):
    mu = behaviour(s)
    mean, var = exact(ordinary_is, mu, N)
    assert mean == pytest.approx(0.6, abs=1e-12)
    assert var == pytest.approx((PI**2 / mu @ R**2 - 0.36) / N, abs=1e-12)


def test_unbiasedness_needs_mu_positive_wherever_pi_times_f_is_not_zero():
    mu = np.array([0.7, 0.3, 0.0])  # 行为策略从不采 y₃
    seen = mu > 0

    def one_sample_mean(f):
        return sum(mu[a] * ordinary_is(np.array([PI[a] / mu[a]]), np.array([f[a]])) for a in np.flatnonzero(seen))

    assert one_sample_mean(R) == pytest.approx(0.0, abs=1e-12)  # E_π[R] = 0.6，全部漏掉
    f = np.array([1.0, 1.0, 0.0])  # f 在 y₃ 上是 0：支撑条件满足
    assert one_sample_mean(f) == pytest.approx(PI @ f, abs=1e-12)


def test_when_mu_equals_pi_every_estimate_is_the_plain_average():
    f = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    rho = np.ones_like(f)
    for est in (ordinary_is(rho, f), weighted_is(rho, f), truncated_is(rho, f, 1.0)):
        assert est == pytest.approx(f.mean(), abs=1e-15)
    assert ess(rho) == pytest.approx(len(f), abs=1e-12)


def test_weighted_is_is_biased_but_consistent():
    mu = behaviour(0.5)
    means = {N: exact(weighted_is, mu, N)[0] for N in [1, 2, 5, 10, 20, 50]}
    assert means[1] == pytest.approx(mu @ R, abs=1e-12)  # 一个样本时就是 f 本身：E_μ[R] = 0.4
    assert means[2] == pytest.approx(0.500364, abs=1e-6)
    assert means[10] == pytest.approx(0.583169, abs=1e-6)
    bias = [abs(means[N] - 0.6) for N in [1, 2, 5, 10, 20, 50]]
    assert all(b2 < b1 for b1, b2 in zip(bias, bias[1:]))
    assert bias[-1] < 0.004
    # 方差比普通的小：10 个样本时 0.0283，普通的是 0.054
    assert exact(weighted_is, mu, 10)[1] == pytest.approx(0.028297, abs=1e-6)
    assert exact(ordinary_is, mu, 10)[1] == pytest.approx(0.054, abs=1e-12)


def test_truncation_only_cuts_the_weights_above_c():
    np.testing.assert_allclose(truncate_weights(np.array([1 / 3, 1.0, 1.5]), 1.2), [1 / 3, 1.0, 1.2])
    mu = behaviour(0.5)
    rho = PI / mu
    for C, m, v in [(1.0, 0.4, 0.24), (1.2, 0.48, 0.3456), (1.5, 0.6, 0.54), (3.0, 0.6, 0.54)]:
        mean, var = exact(truncated_is, mu, 1, C=C)
        assert mean == pytest.approx(m, abs=1e-12)
        assert var == pytest.approx(v, abs=1e-12)
        # 少掉的正好是 E_μ[(ρ − C)₊ R]
        assert 0.6 - mean == pytest.approx(mu @ (np.maximum(rho - C, 0) * R), abs=1e-12)
    ys = np.array([0, 2, 2, 1, 2, 0])
    assert truncated_is(rho[ys], R[ys], 1e9) == ordinary_is(rho[ys], R[ys])


def test_with_ten_samples_the_best_c_is_inside_the_range():
    def best(s):
        mse = [exact(truncated_is, behaviour(s), 1, C=C) for C in C_GRID]
        mse = [(m - 0.6) ** 2 + v / 10 for m, v in mse]
        return C_GRID[int(np.argmin(mse))], min(mse)

    assert best(0.5) == (1.3, pytest.approx(0.04696, abs=1e-12))
    assert best(1)[0] == 2.15
    assert best(1)[1] == pytest.approx(0.10286, abs=1e-12)


def test_effective_sample_size():
    assert ess(np.ones(8)) == pytest.approx(8, abs=1e-12)
    assert ess(np.array([0.0, 0.0, 5.0, 0.0])) == pytest.approx(1, abs=1e-12)
    assert ess(np.array([1.0, 1.0, 2.0])) == pytest.approx(16 / 6, abs=1e-12)
    w = np.array([0.2, 1.0, 3.0, 0.5])
    assert ess(3 * w) == pytest.approx(ess(w), abs=1e-12)
    # 样本很多时有效样本量的比例趋于 1/E_μ[ρ²] = 1/(1 + χ²)；固定种子，只查范围
    mu = behaviour(0.5)
    ys = np.random.default_rng(0).choice(3, size=200_000, p=mu)
    assert abs(ess((PI / mu)[ys]) / len(ys) - 1 / (1 + chi2(PI, mu))) < 0.005


def test_the_second_moment_of_a_product_of_t_independent_steps_is_1_plus_chi2_to_the_t():
    mu = behaviour(0.5)
    rho = PI / mu
    T = 3
    first = second = 0.0
    for seq in product(range(3), repeat=T):
        p = np.prod(mu[list(seq)])
        w = trajectory_weights(rho[list(seq)][None, :])[0]
        np.testing.assert_allclose(w, np.cumprod(rho[list(seq)]))
        first += p * w[-1]
        second += p * w[-1] ** 2
    assert first == pytest.approx(1, abs=1e-12)
    assert second == pytest.approx((1 + chi2(PI, mu)) ** T, abs=1e-12)
    # 图里 s = 0.05：1000 步的方差 54.4、有效样本量的比例 1.8%，降到一半时 T = 172.6
    c = chi2(PI, behaviour(0.05))
    assert (1 + c) ** 1000 - 1 == pytest.approx(54.42, abs=0.01)
    assert (1 + c) ** -1000 == pytest.approx(0.0180, abs=1e-4)
    assert log(2) / log(1 + c) == pytest.approx(172.64, abs=0.01)


def test_the_lognormal_example_of_the_page():
    # 每个 token 的 log ρ 是均值 −σ²/2、标准差 σ 的正态：E[ρ] = 1，1 + χ² = E[ρ²] = e^{σ²}
    sigma, T = 0.05, 1000
    assert exp(T * sigma**2) - 1 == pytest.approx(11.18, abs=0.01)
    assert exp(-T * sigma**2) == pytest.approx(0.0821, abs=1e-4)
    # 固定种子模拟 100 个 token（1000 个 token 时乘积的尾巴太重，样本方差不稳定），只查范围
    lr = np.random.default_rng(0).normal(-(sigma**2) / 2, sigma, size=(50_000, 100))
    w = trajectory_weights(np.exp(lr))[:, -1]
    assert abs(w.mean() - 1) < 0.02
    assert abs(w.var() - (exp(100 * sigma**2) - 1)) < 0.02


def test_per_decision_and_full_trajectory_weights():
    mu = behaviour(0.5)
    rho = PI / mu
    for T, var_full, var_pd in [(2, 2.4, 1.65), (3, 6.861, 3.631)]:
        stats = {"full": [0.0, 0.0], "pd": [0.0, 0.0]}
        for seq in product(range(3), repeat=T):
            p = np.prod(mu[list(seq)])
            rh, rw = rho[list(seq)][None, :], R[list(seq)][None, :]
            for k, est in (("full", full_trajectory_is), ("pd", per_decision_is)):
                v = est(rh, rw)
                stats[k][0] += p * v
                stats[k][1] += p * v * v
        for k, var in (("full", var_full), ("pd", var_pd)):
            assert stats[k][0] == pytest.approx(0.6 * T, abs=1e-12)  # 都对 E_π[Σ rₜ] 无偏
            assert stats[k][1] - stats[k][0] ** 2 == pytest.approx(var, abs=1e-9)
    # 只有最后一步有奖励（LLM 的结果奖励）时，两种估计在每条轨迹上都一样
    for seq in product(range(3), repeat=3):
        rh = rho[list(seq)][None, :]
        rw = np.array([[0.0, 0.0, R[seq[-1]]]])
        assert per_decision_is(rh, rw) == pytest.approx(full_trajectory_is(rh, rw), abs=1e-12)
```

读数和 Task 1 的单元测试是同一组数（$\chi^2 = 0.2333$、方差 0.540、加权的 0.583 和 0.0283、截断的 C = 1.3 等）。精确的期望和方差都按每个回答被采到的次数枚举（多项分布），不用随机数；3 步轨迹枚举全部 27 条序列。逐步的方差比整条的小（2 步时 1.65 对 2.4，3 步时 3.631 对 6.861）是用这份代码算的，Precup 等 2000 只说逐步的估计「could potentially be more efficient」，页面照这个写。只有两处用随机数（`np.random.default_rng(0)`）：有效样本量的比例趋于 $1/(1 + \chi^2)$，以及对数正态的例子在 100 个 token 上的均值和方差，都只做区间断言，和 NumPy 的版本无关。加权的估计随样本数收敛是按次数精确枚举的。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-basics/test_importance_sampling.py`
Expected：`ModuleNotFoundError: No module named 'importance_sampling'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-basics/importance_sampling.py`：

```python
"""重要性采样（NumPy）：用行为策略 μ 采的样本估计目标策略 π 下的期望。普通、加权（自归一化）和截断的估计，有效样本量，χ² 散度，以及 T 步轨迹上整条权重和逐步（per-decision）的估计。PI、Q、R 和 importance-sampling 页的图一样：3 个一步生成完的回答，只有 y₃ 对。"""

import numpy as np

PI = np.array([0.1, 0.3, 0.6])  # 目标策略 π
Q = np.array([0.5, 0.3, 0.2])  # 图里偏移 s = 1 时的行为策略
R = np.array([0.0, 0.0, 1.0])  # 只有 y₃ 对（reward 1）


def behaviour(s):
    """图里的行为策略 μ = (1 − s)π + s·q。"""
    return (1 - s) * PI + s * Q


# @region:main
def chi2(pi, mu):
    # @step:1 χ²(π‖μ) = Σ π²/μ − 1，也就是 E_μ[ρ²] − 1；要求 π > 0 的地方 μ > 0
    return np.sum(pi**2 / mu) - 1  # @hl:chi2


def ordinary_is(rho, f):
    # @step:2 普通重要性采样：样本来自 μ，乘上 ρ = π/μ 再按样本数平均，对 E_π[f] 无偏
    return np.mean(rho * f)  # @hl:ord


def weighted_is(rho, f):
    # @step:3 加权（自归一化）：除以权重之和，不是样本数
    # 💡 有偏但一致：一个样本时就是 f 本身，偏差随样本数变小
    return np.sum(rho * f) / np.sum(rho)  # @hl:wis


def truncate_weights(rho, C):
    # @step:4 截断：大于 C 的权重换成 C，不超过 C 的不动
    return np.minimum(rho, C)  # @hl:trunc


def truncated_is(rho, f, C):
    # ⚠️ 期望比 E_π[f] 少了 E_μ[(ρ − C)₊ f]，用偏差换方差
    return np.mean(truncate_weights(rho, C) * f)


def ess(w):
    # @step:5 有效样本量 (Σw)²/Σw²：权重全相等时是样本数，只有一个不是 0 时是 1
    return np.sum(w) ** 2 / np.sum(w**2)  # @hl:ess


def trajectory_weights(rhos):
    # @step:6 每条轨迹到第 t 步为止的累积权重 ρ₀ρ₁⋯ρₜ（rhos 的形状是 [条数, T]）
    return np.cumprod(rhos, axis=1)  # @hl:prod


def full_trajectory_is(rhos, rewards):
    # @step:7 整条轨迹的权重乘上整条回报：每一步的奖励都乘上了它后面的比值
    return np.mean(trajectory_weights(rhos)[:, -1] * rewards.sum(axis=1))


def per_decision_is(rhos, rewards):
    # @step:8 逐步：第 t 步的奖励只乘到第 t 步为止的累积权重
    # 💡 后面的比值在 μ 下的条件期望是 1，不乘也还是对 E_π[Σ rₜ] 无偏；只有最后一步有奖励时和整条轨迹的一样
    return np.mean(np.sum(trajectory_weights(rhos) * rewards, axis=1))
# @endregion
```

`# @region:main` 里是页面上展示的九个函数；目标策略、行为策略和 reward 在区域外面。`# @hl:` 的六个 key 和 Task 1 的图一样。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-basics/test_importance_sampling.py`
Expected：`19 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-basics/test_importance_sampling.py`（在仓库根目录跑，CI 版本的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`19 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/rl-basics/test_importance_sampling.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/rl-basics/importance_sampling.py .superpowers/sdd/9c-logs/importance_sampling.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. 加权的估计除以样本数：`return np.sum(rho * f) / np.sum(rho)  # @hl:wis` 改成 `return np.sum(rho * f) / len(rho)  # @hl:wis`：`1 failed`
2. 截断截错了一边：`np.minimum(rho, C)` 改成 `np.maximum(rho, C)`：`2 failed`
3. 逐步的估计用了整条轨迹的权重：`np.sum(trajectory_weights(rhos) * rewards, axis=1)` 改成 `np.sum(trajectory_weights(rhos)[:, -1:] * rewards, axis=1)`：`1 failed`
4. χ² 少减 1：`np.sum(pi**2 / mu) - 1` 改成 `np.sum(pi**2 / mu)`：`3 failed`
5. 有效样本量写倒了：`np.sum(w) ** 2 / np.sum(w**2)` 改成 `np.sum(w**2) / np.sum(w) ** 2`：`2 failed`
6. 权重写反成 μ/π：`np.mean(rho * f)` 改成 `np.mean(f / rho)`：`12 failed`
7. 累积权重写成累加：`np.cumprod(rhos, axis=1)` 改成 `np.cumsum(rhos, axis=1)`：`3 failed`
8. 整条轨迹的估计用了第一步的权重：`trajectory_weights(rhos)[:, -1] * rewards.sum(axis=1)` 改成 `trajectory_weights(rhos)[:, 0] * rewards.sum(axis=1)`：`1 failed`

第 1、2、4、5 条和 Task 1 的同一类错误对应，两边的测试都抓得住；第 6 条把权重写反，几乎所有的读数都会错。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/importance-sampling.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/importance-sampling/';
const TITLE = '「重要性采样：无偏、方差与截断」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  chi2: 'return np.sum(pi**2 / mu) - 1',
  ord: 'return np.mean(rho * f)',
  wis: 'return np.sum(rho * f) / np.sum(rho)',
  trunc: 'return np.minimum(rho, C)',
  prod: 'return np.cumprod(rhos, axis=1)',
  ess: 'return np.sum(w) ** 2 / np.sum(w**2)',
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
 * D43：按实际渲染的字宽量（viewBox 宽 320）。标题、刻度、柱下的字和图例不超出 viewBox；下面两张图的标题不相碰；
 * 柱下的三段字互不相碰；图例同一行两项之间至少留 4。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    return [...root.querySelectorAll('.isx__legend text, .isx__title, .isx__tick')].map((t) => ({ label: t.textContent ?? '', x0: box(t).x, x1: box(t).x + box(t).width, y: box(t).y }));
  });
  expect(m.length).toBeGreaterThan(20);
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1.5);
    expect(x.x1, `"${x.label}" ends inside`).toBeLessThanOrEqual(318.5);
  }
  const titles = m.filter((x) => x.label.startsWith('截到 C') || x.label === 'T 步连乘');
  expect(titles).toHaveLength(2);
  expect(titles[0].x1, 'the two titles do not touch').toBeLessThan(titles[1].x0 - 4);
  const bars = m.filter((x) => x.label.includes('ρ = '));
  expect(bars).toHaveLength(3);
  for (let i = 1; i < 3; i++) expect(bars[i - 1].x1, 'the bar labels do not touch').toBeLessThan(bars[i].x0 - 4);
  const keys = await fig.locator('.isx__legend line').evaluateAll((ls) => ls.map((l) => Number(l.getAttribute('x1'))));
  expect(keys).toHaveLength(7);
  for (const label of ['均方误差', '偏差平方']) {
    const x = m.find((t) => t.label === label)!;
    expect(x.x1 + 4, label).toBeLessThanOrEqual(keys[1]);
  }
  for (const label of ['方差', '不截断', '加权（自归一化）']) {
    const x = m.find((t) => t.label === label)!;
    expect(x.x1 + 4, label).toBeLessThanOrEqual(keys[5]);
  }
}

test('the explorer: ordinary importance sampling stays unbiased, truncation trades bias for variance, and the product of T ratios blows up', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：s = 0.5、C = 1.2
  await expect(fig.locator('.isx')).toHaveAttribute('data-s', '0.50');
  await expect(fig.locator('.isx')).toHaveAttribute('data-c', '1.20');
  await expect(v('chi2')).toHaveText('0.2333');
  await expect(v('ordmean')).toHaveText('0.600');
  await expect(v('ordvar')).toHaveText('0.540');
  await expect(v('wmean')).toHaveText('0.583');
  await expect(v('wmse')).toHaveText('0.0286');
  await expect(v('tmean')).toHaveText('0.480');
  await expect(v('bias')).toHaveText('−0.120');
  await expect(v('mse')).toHaveText('0.0490');
  await expect(v('prod')).toHaveText('1.2×10⁹¹');
  await expect(fig.locator('.isx__row[data-hl="prod"]')).toContainText('（超出纵轴，压在顶上）');
  await expect(v('half')).toHaveText('T = 3.3 时降到一半');

  const C = await setSlider(fig, '截断阈值 C', 6);
  await expect(C).toHaveAttribute('aria-valuetext', '1.30');
  await expect(v('mse')).toHaveText('0.0470');
  await C.press('End');
  await expect(C).toHaveAttribute('aria-valuetext', '3.00');
  await expect(v('tmean')).toHaveText('0.600');
  await expect(v('mse')).toHaveText('0.0540');

  const s = await setSlider(fig, '行为策略的偏移 s', 4);
  await expect(s).toHaveAttribute('aria-valuetext', '0.05');
  await expect(v('chi2')).toHaveText('0.0040');
  await expect(v('prod')).toHaveText('54.4');
  await expect(v('ess')).toHaveText('1.8%');
  await expect(v('half')).toHaveText('T = 172.6 时降到一半');
  await expect(fig.locator('.isx__read')).not.toContainText('压在');
  await s.press('Home');
  await expect(v('chi2')).toHaveText('0.0000');
  await expect(v('ordvar')).toHaveText('0.240');
  await expect(v('ess')).toHaveText('100.0%');
  await expect(v('half')).toHaveText('不会下降');
  await s.press('End');
  await expect(s).toHaveAttribute('aria-valuetext', '1.00');
  await expect(v('chi2')).toHaveText('1.1200');
  await expect(v('ordmean')).toHaveText('0.600');
  await expect(v('ordvar')).toHaveText('1.440');
  await expect(v('prod')).toHaveText('2.2×10³²⁶');
  await expect(v('half')).toHaveText('第 1 步就不到一半');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const key of ['chi2', 'ord', 'wis', 'trunc', 'prod', 'ess'] as const) {
    await open(page);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    // 图里的一组、读数一行、代码一行
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
  }
});

test('pointing at a bar, a point or a readout row lights the same key and its line of code', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key] of [
    ['.isx__mu', 'chi2'],
    ['.isx__trunc .isx__dot', 'trunc'],
    ['.isx__row[data-hl="wis"]', 'wis'],
    ['.isx__row[data-hl="ess"]', 'ess'],
  ] as const) {
    const fig = await open(page);
    await point(fig.locator(target).last(), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(3);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/importance_sampling.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def chi2(pi, mu):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(9); // 8 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(6);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「训推不一致与修正」那一页');
});

test('the accent curves stay accent and the grey ones stay grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const grey = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.isx__curve--mse'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.isx__curve--prod'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.isx__ref--wis'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.isx__mu').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('.isx__curve--ess'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('.isx__curve--var'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('.isx__ord .isx__ref'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('[data-v="mse"]'), 'color')).toBe(accent);
});

test('the figure fits, and every label fits the board, at both ends of both sliders', async ({ page }) => {
  const fig = await open(page);
  await expectFiguresFit(page);
  await expectLabelsFit(fig);
  await setSlider(fig, '行为策略的偏移 s', 0);
  await setSlider(fig, '截断阈值 C', 0);
  await expectLabelsFit(fig);
  await fig.getByRole('slider', { name: '行为策略的偏移 s', exact: true }).press('End');
  await fig.getByRole('slider', { name: '截断阈值 C', exact: true }).press('End');
  await expectLabelsFit(fig);
  await expectFiguresFit(page);
});

test('six pages point here, and td-q-learning and kl-estimators are related both ways', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const others = ['rl-basics/td-q-learning', 'alignment-rl/kl-estimators'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
  for (const other of others) {
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="rl-basics/importance-sampling/"]'), other).toHaveCount(1);
  }
  for (const other of ['alignment-rl/train-inference-mismatch', 'alignment-rl/kl-estimators', 'alignment-rl/grpo-variants', 'rl-basics/td-q-learning', 'rl-basics/policy-gradient', 'rl-basics/baseline-advantage']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
  }
});

test('the rl-basics module lists importance-sampling seventh, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 7)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage', 'actor-critic', 'importance-sampling']);
  await expect(page.locator('article[data-topic="importance-sampling"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 1 的结构数：图里带 key 的一组（柱子的 `g`、横线的 `g`、截断或右图曲线的 `g`）算一个，读数里带 key 的一行、代码一行，一共 3 个。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改别的页面之前跑（`related` 指向还不存在的页面时，构建会失败）。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/importance-sampling.spec.ts`
Expected：`83 page(s) built`；`16 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-basics/importance-sampling.mdx`：

```mdx
---
title: 重要性采样：无偏、方差与截断
module: rl-basics
order: 7
summary: '用行为策略 μ 采的样本估计目标策略 π 下的期望，每个样本乘上 ρ = π/μ：只要 π·f 不为 0 的地方 μ 都大于 0，这个估计对 E_π[f] 无偏。代价是方差：一步的权重的二阶矩是 1 + χ²(π‖μ)，T 步互相独立的比值连乘以后是 (1 + χ²)^T，有效样本量按同样的速度掉下去。加权（自归一化）的估计有偏但一致，截断用偏差换方差，逐步的权重让每一步的奖励只乘到这一步为止的比值。LLM 里 token 级的比值只修正这一个 token，没有修正前缀的分布'
keyPoints:
  - '$\mathbb E_\mu[\rho f] = \sum_a \mu(a)\frac{\pi(a)}{\mu(a)} f(a) = \mathbb E_\pi[f]$，$\rho = \pi/\mu$：普通重要性采样对目标策略下的期望无偏，对任意样本数都成立，条件是 $\pi(a) f(a) \ne 0$ 的地方 $\mu(a) > 0$（Owen 的定理 9.1）；行为策略从不采的动作，估计永远看不到它'
  - '一个样本的方差是 $\mathbb E_\mu[\rho^2 f^2] - (\mathbb E_\pi f)^2$，权重的二阶矩 $\mathbb E_\mu[\rho^2] = 1 + \chi^2(\pi\|\mu)$。$T$ 步互相独立、每步一样的比值连乘以后二阶矩是 $(1+\chi^2)^T$，样本很多时有效样本量占样本数的比例约为 $(1+\chi^2)^{-T}$；每个 token 的 $\log\rho$ 是均值 $-\sigma^2/2$、$\sigma = 0.05$ 的正态时，1000 个 token 只剩约 8%'
  - '加权（自归一化）的估计除以权重之和：有偏、一致（Precup 等 2000），一个样本时就是 $f$ 本身，偏差随样本数变小，单个回报的权重不超过 1。截断到 $C$ 以后期望少了 $\mathbb E_\mu[(\rho - C)_+ f]$，用偏差换方差；Retrace 把迹系数截到 $\lambda\min(1, \rho)$，V-trace 分别截断 TD 误差的权重和迹系数'
  - '逐步（per-decision）重要性采样让第 $t$ 步的奖励只乘到第 $t$ 步为止的累积比值，仍然对 $\pi$ 下的期望回报无偏（Precup 等 2000 的定理 1）。LLM 只有最后的奖励时，每个 token 要乘的就是整条回答的比值'
  - 'PPO、GRPO 的 token 级比值只修正第 $t$ 个 token，没有修正前缀的分布。2605.07331（`CTPO`）证明在 token 级策略梯度的写法下，到第 $t$ 个 token 为止的累积比值对每个 token 的梯度项是无偏的前缀修正，方差严格小于整条回答的比值；2601.22718（MinPRO，v2）改用前缀里最小的 token 级比值，自称有偏、但比累积比值稳定'
stats:
  - { value: "(1 + χ²)^T", label: "T 步互相独立、每步一样的比值连乘以后，权重的二阶矩；连乘的方差是它减 1，样本很多时有效样本量占样本数的比例约为它的倒数" }
  - { value: "约 8%", label: "每个 token 的 log ρ 是均值 −σ²/2、标准差 σ = 0.05 的正态、互相独立时，1000 个 token 的回答：有效样本量约为样本数的 e^−2.5 ≈ 8.2%，整条回答的比值的方差是 e^2.5 − 1 ≈ 11.2（示意）" }
  - { value: "C = 1.3", label: "本页的图里偏移 s = 0.5、10 个样本取平均时，截断的均方误差在这里最小（0.0470），不截断是 0.0540，加权的估计是 0.0286（示意）" }
questions:
  - id: isamp-unbiased
    type: 概念
    q: 用行为策略 $\mu$ 采的样本估计目标策略 $\pi$ 下的期望，重要性采样为什么无偏？这里的「无偏」是对什么无偏，需要什么条件？条件不满足时会怎样？
    a: |
      **为什么无偏。** 记 $\rho(a) = \pi(a)/\mu(a)$，一个样本 $a \sim \mu$ 的估计是 $\rho(a) f(a)$：

      $$
      \mathbb E_\mu[\rho f] = \sum_a \mu(a)\frac{\pi(a)}{\mu(a)}f(a) = \mathbb E_\pi[f]
      $$

      $N$ 个样本的平均期望不变。这叫普通重要性采样。

      **对什么无偏。** 对目标策略下 $f$ 的期望无偏，对任意样本数都成立，不是样本很多时才成立。强化学习里 $f$ 可以是回报，也可以是 $\nabla \log \pi \cdot A$ 这样的梯度项：PPO 的比值 $\pi_\theta/\pi_\text{old}$ 就是这里的 $\rho$，行为策略是采样时的旧策略。

      **条件。** $\pi(a) f(a) \ne 0$ 的地方要有 $\mu(a) > 0$（Owen 的 Monte Carlo 教材第 9 章，定理 9.1）。Sutton & Barto 第 2 版 5.5 节把对所有 $f$ 都适用的版本叫作 coverage：$\pi(a|s) > 0$ 的地方 $b(a|s) > 0$，他们把行为策略记作 $b$。加权的估计（见本页「面试追问」一节的对比题）需要这个更强的条件，Owen 在第 9.2 节指出了这一点。

      **不满足时。** $\mu(a) = 0$ 的动作永远采不到，它在 $\mathbb E_\pi[f]$ 里的那一份 $\pi(a) f(a)$ 整个丢掉，样本再多也补不回来。本页「手撕」一节的测试里，行为策略从不采唯一对的回答 $y_3$，估计的期望是 0，真值是 0.6。采样时用 top-p、top-k 截掉的 token 也是这样：采样分布在那里是 0，训练时的策略在那里不是 0。

      **追问：$\mu$ 很小但不是 0 呢？** 仍然对 $\mathbb E_\pi[f]$ 无偏，但那个动作一旦被采到，权重 $\pi/\mu$ 很大。一个样本的方差是 $\sum_a \pi(a)^2 f(a)^2/\mu(a) - (\mathbb E_\pi f)^2$，$\mu(a) \to 0$ 时发散。所以重要性采样的麻烦通常不在偏差，而在方差，见本页「面试追问」一节的计算题。
  - id: isamp-horizon
    type: 计算
    q: 每个 token 的比值 $\rho_t = \pi_\theta(y_t|\cdot)/\mu(y_t|\cdot)$ 的对数是均值 $-\sigma^2/2$、标准差 $\sigma = 0.05$ 的正态，各个 token 互相独立。一条 1000 个 token 的回答，整条回答的比值的方差是多少？用这样的权重，有效样本量约为样本数的多少？
    a: |
      **一个 token。** 对数正态的矩是 $\mathbb E[e^{kX}] = e^{k m + k^2\sigma^2/2}$（$X$ 的均值是 $m$）。取 $m = -\sigma^2/2$，$\mathbb E[\rho] = 1$，$\mathbb E[\rho^2] = e^{\sigma^2}$，所以每个 token 的 $1 + \chi^2 = e^{\sigma^2} \approx 1.0025$。均值取 $-\sigma^2/2$ 正是为了让权重的期望是 1。

      **1000 个 token。** 整条回答的比值是 $\prod_t \rho_t$。各个 token 独立，所以 $\mathbb E[\prod_t \rho_t] = 1$，二阶矩是每个 token 的乘积 $e^{T\sigma^2} = e^{2.5}$：

      $$
      \mathrm{Var}\Big(\prod_t \rho_t\Big) = e^{2.5} - 1 \approx 11.2
      $$

      一个 token 的方差只有约 0.0025，连乘 1000 次以后是它的四千多倍。

      **有效样本量。** $N$ 个权重 $w_i$ 的有效样本量是 $(\sum_i w_i)^2/\sum_i w_i^2$（Owen 第 9.3 节的式 9.13）。样本很多时它占 $N$ 的比例趋于 $(\mathbb E w)^2/\mathbb E[w^2]$（式 9.14），这里是 $e^{-2.5} \approx 0.082$：1000 条回答大约只顶 82 条。

      **和训推不一致对上。** 这样的噪声下每个 token 的 $\mathrm{KL}(\mu\|\pi) = \mathbb E_\mu[-\log\rho] = \sigma^2/2 = 1.25\times10^{-3}$，「训推不一致与修正」那一页把它和实测的训推 KL 放在一起比。$\chi^2 \approx \sigma^2$ 正好是 KL 的两倍，偏差小的时候一般都是这样。整条回答的 $\log$ 比值的标准差是 $\sigma\sqrt T \approx 1.58$，大多数回答的权重离 1 很远，少数权重大的回答占了大部分的分量。那一页的测试用的是均值为 0 的噪声，算的是落在 $[0.5, 2]$ 之外的比例，结论一样。那一页按 2512.01374 把每个 token 的比值写成 $1 + \delta_t$（那里的 $\delta_t$ 是比值减 1，不是 TD 误差），只留一阶项时 token 级的目标才近似等于序列级的目标，大致要 $\sigma\sqrt T \ll 1$；这里 $\sigma\sqrt T \approx 1.58$，已经不满足。

      **追问：比值之间有依赖、分布也各不相同呢？** $(1+\chi^2)^T$ 只在每步独立、而且一样时精确。一般情况下按前缀逐步取条件期望：只要每一步在任何前缀下的 $1 + \chi^2$ 都不小于 $1 + c$，整条回答的二阶矩就不小于 $(1 + c)^T$。随长度指数增长并不依赖独立性。
  - id: isamp-compare
    type: 对比
    q: 对照本页「图示」一节，普通、加权（自归一化）和截断三种重要性采样，偏差和方差各是什么样？LLM 的 RL 里有哪些对应的做法？
    a: |
      图里一道题、3 个回答，只有 $y_3$ 对，要估计的是 $\mathbb E_\pi[R] = 0.6$。下面的数是偏移 $s = 0.5$、10 个样本取平均时的。

      - **普通。** $\frac1N\sum_i \rho_i f_i$，任意样本数下都对 $\mathbb E_\pi[f]$ 无偏。方差没有上界，行为策略偏得越远越大；图里 10 个样本的均方误差就是方差，0.0540。
      - **加权（自归一化）。** $\sum_i \rho_i f_i / \sum_i \rho_i$。Precup 等 2000 引 Rubinstein 1981，说它有偏、一致，实践中通常比普通的快、稳定；Owen 的定理 9.2 证明一致。一个样本时它就是 $f$ 本身，期望是 $\mathbb E_\mu[f]$（图里是 0.4），偏差随样本数变小，10 个样本时期望 0.583。分母里也有大的权重，单个回报的分量不超过 1，方差通常小得多：图里均方误差 0.0286，三种里最小。
      - **截断。** 权重换成 $\min(\rho, C)$，期望少了 $\mathbb E_\mu[(\rho - C)_+ f]$，$f \ge 0$ 时偏低。$C$ 太小偏差主导，太大方差主导，图里均方误差在 $C = 1.3$ 最小（0.0470）。$C$ 不小于最大的 $\rho$ 时就是普通的估计。

      **LLM 的 RL 里。** 截断最常见。TIS 把 token 级的权重截到 $C$，见「训推不一致与修正」那一页；CISPO 截断权重并 stop-gradient，见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页。PPO 的 clip 不一样，它不改权重的值，比值越界、而且还在朝有利的方向走时让梯度为 0，见「PPO 细节：clip、GAE 与 value model」那一页。

      **追问：除了截断和 mask，还能怎样控制权重的方差？** 2026 年的 `SIS`（2607.04728，7 位作者，只看了摘要）借鉴拒绝采样：把 off-policy 的模型当作提议分布，对每个 token 做一次接受检验，接受的 token 当作 on-policy、权重记为 1，拒绝的保留标准的重要性修正。摘要说理论上让 token 级和序列级 off-policy 梯度估计之间的差距变小了，没说这样得到的梯度估计对目标策略的梯度是否无偏。
  - id: isamp-prefix
    type: 概念
    q: PPO 的 token 级比值修正了什么、漏了什么？前缀的累积比值、逐步重要性采样和 Retrace 各怎样处理多步的权重？
    a: |
      **修正了什么。** 第 $t$ 个 token 的梯度项是 $\nabla \log \pi_\theta(y_t|x, y_{<t}) \cdot A_t$，它的期望要对新策略下的前缀 $y_{<t}$ 和 $y_t$ 取。数据来自 $\pi_\text{old}$，比值 $\rho_t = \pi_\theta(y_t|\cdot)/\pi_\text{old}(y_t|\cdot)$ 只把 $y_t$ 这一步的分布改对了。

      **漏了什么。** 前缀仍然按 $\pi_\text{old}$ 出现，少了 $\pi_\theta(y_{<t})/\pi_\text{old}(y_{<t}) = \prod_{k<t}\rho_k$。`CTPO`（2605.07331）的摘要说，PPO、GRPO 的 token 级比值因此有偏；整条回答的比值是精确的轨迹级修正，但连乘使方差高；GSPO 的长度归一化提高了数值稳定性，代价是偏离了精确的修正。它证明在 token 级策略梯度的写法下，到第 $t$ 个 token 为止的累积比值 $\prod_{k \le t}\rho_k$ 对每个 token 的梯度项是无偏的前缀修正，方差严格小于整条回答的比值。MinPRO（2601.22718，v2）也说精确的修正是前缀的累积比值，改用前缀里最小的 token 级比值，自称有偏、但不像累积比值那样不稳定。

      **逐步重要性采样。** 经典 RL 里的同一个想法：第 $t$ 步的奖励只依赖到第 $t$ 步为止的历史，只乘 $\prod_{k \le t}\rho_k$，后面的比值在 $\mu$ 下的条件期望是 1，不乘也还是对 $\pi$ 下的期望回报无偏（Precup 等 2000 的定理 1）。论文只说它可能更高效，本页「手撕」一节的例子里方差确实更小（2 步时 1.65 对 2.4）。区别在 $A_t$ 是什么：把它当成给定的、对新策略的优势估计时，乘到第 $t$ 个 token 就够了；它就是旧策略续写出来的最终 reward 时，后面的 token 也要修正，只有最后的奖励时逐步权重就是整条回答的比值。

      **Retrace。** 多步的 off-policy 学习里，Retrace（1606.02647）把每一步的迹系数取成 $c_s = \lambda\min(1, \rho_s)$：比值截在 1，连乘不会爆；on-policy 时 $c_s = \lambda$，不截断迹。论文的定理 1 证明，迹系数在 $[0, \rho_s]$ 里的时候，对任何行为策略，期望形式的更新都收敛到 $Q^\pi$。`IMPALA`（1802.01561）的 V-trace 截两处：TD 误差的权重截到 $\bar\rho$，决定收敛到哪个策略的价值（介于 $\mu$ 和 $\pi$ 之间）；迹系数截到 $\bar c$，只影响收敛的快慢。

      **追问：为什么实际不用精确的累积比值？** 2026 年的 `PNPO`（2608.01418，12 位作者，只看了摘要）说累积比值的乘积形式动态范围太大，改用每个前缀上似然比的几何平均，保留对前缀的依赖、压缩对数权重的尺度。摘要说 1 个 epoch 时它并不稳定地好于 GSPO，4 个 epoch 时每个 benchmark 上观察到的最好成绩都是它；作者把这称作「训练越 off-policy 它可能越有利」的初步证据。
  - id: isamp-code
    type: 手撕
    q: 用 NumPy 写普通、加权和截断的重要性采样，有效样本量和 $\chi^2$，以及一条轨迹上整条权重和逐步的估计。怎么测它们写对了？
    a: |
      实现见本页「手撕」一节的 `importance_sampling.py`，要点：

      - **普通和加权**：`np.mean(rho * f)` 和 `np.sum(rho * f) / np.sum(rho)`，区别只在分母。
      - **截断**：`np.minimum(rho, C)`，只动大于 $C$ 的权重。
      - **有效样本量**：$(\sum w)^2/\sum w^2$，对权重整体乘一个常数不变。
      - **逐步**：`np.cumprod` 得到每一步的累积权重，第 $t$ 步的奖励乘第 $t$ 列；整条轨迹的估计只用最后一列。

      **测试要查的。** 估计只和每个回答被采到的次数有关，按次数枚举（多项分布）就能得到精确的期望和方差：普通的估计在每个偏移、每个样本数下都对 $\mathbb E_\pi[R]$ 无偏，方差等于闭式；行为策略不采 $y_3$ 时漏掉它的那一份；$\mu = \pi$ 时几种估计都等于样本平均，有效样本量等于样本数；加权的估计一个样本时期望是 $\mathbb E_\mu[R]$，偏差随样本数单调变小；截断少掉的正好是 $\mathbb E_\mu[(\rho - C)_+ R]$，$C$ 很大时等于普通的估计，10 个样本时最好的 $C$ 和图里一样；3 步轨迹上枚举 27 条序列，连乘的二阶矩是 $(1+\chi^2)^3$；逐步和整条的估计都对 $\pi$ 下的期望回报无偏，逐步的方差更小，只有最后一步有奖励时两者在每条轨迹上相等；固定种子的模拟只查范围。
related: [td-q-learning, kl-estimators]
papers:
  - { title: "Eligibility Traces for Off-Policy Policy Evaluation", url: "https://hdl.handle.net/20.500.14394/10401", year: 2000 }
  - { title: "Monte Carlo theory, methods and examples, Chapter 9: Importance sampling", url: "https://artowen.su.domains/mc/Ch-var-is.pdf", year: 2013 }
  - { title: "Safe and Efficient Off-Policy Reinforcement Learning", arxiv: "1606.02647", year: 2016 }
  - { title: "Reinforcement Learning: An Introduction (2nd edition)", url: "http://incompleteideas.net/book/the-book-2nd.html", year: 2018 }
  - { title: "IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures", arxiv: "1802.01561", year: 2018 }
  - { title: "Stabilizing Reinforcement Learning with LLMs: Formulation and Practices", arxiv: "2512.01374", year: 2025 }
  - { title: "Stabilizing Off-policy LLM Optimization with Prefix Importance Ratio", arxiv: "2601.22718", year: 2026 }
  - { title: "Rethinking Importance Sampling in LLM Policy Optimization: A Cumulative Token Perspective", arxiv: "2605.07331", year: 2026 }
  - { title: "Turning Off-Policy Tokens On-Policy: A Plug-in Approach for Improving LLM Alignment", arxiv: "2607.04728", year: 2026 }
  - { title: "Reusing Rollouts under Policy Lag: Prefix-Normalized Policy Optimization for LLM Reinforcement Learning", arxiv: "2608.01418", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import ImportanceExplorer from '@/components/viz/ImportanceExplorer';

## 直觉

策略梯度、价值的估计，都是对某个策略下的期望。数据却常常来自另一个策略：PPO 在同一批回答上更新第二步时，策略已经不是采样时的那个；推理引擎和训练引擎算出的概率也不完全一样。要估计的策略叫目标策略 $\pi$，实际采样的叫行为策略 $\mu$。

重要性采样的做法是给每个样本乘上 $\rho = \pi/\mu$：$\pi$ 更喜欢、$\mu$ 采得少的样本权重大，反过来权重小，这样加权以后的平均就是 $\pi$ 下的期望。只要 $\mu$ 不漏掉 $\pi$ 会去的地方，它就对 $\pi$ 下的期望无偏。

麻烦在方差。$\mu$ 和 $\pi$ 差得越远，少数样本的权重越大；一条回答有很多 token，比值一连乘，权重的方差随长度指数增长，有效的样本很快只剩几个。所以实际的做法都在偏差和方差之间取舍：归一化、截断、只乘到前缀为止。

<mark>重要性采样对目标策略下的期望无偏，前提是行为策略覆盖目标策略会去的地方。代价是方差：每步的二阶矩是 1 + χ²，T 步连乘以后是 (1 + χ²)^T。加权的估计有偏但一致，截断用偏差换方差。</mark>

## 图示

<ImportanceExplorer client:visible />

一道题、3 个回答，只有 $y_3$ 对，目标策略 $\pi$ 更喜欢它。拖动「偏移」$s$，行为策略 $\mu$ 从 $\pi$ 移向一个少采 $y_3$ 的分布，上面的柱和 $\rho$ 跟着变。左下拖动截断阈值 $C$：截得越狠偏差越大、方差越小，均方误差在中间某个 $C$ 最小；两条横线是不截断和加权（自归一化）的估计。右下假设 $T$ 步里每一步都是同样的 $\pi$ 和 $\mu$、互相独立，看连乘以后权重的方差和有效样本量的比例；把 $s$ 拖到 0.05 附近，$\chi^2$ 只有约 0.004，到 1000 步时有效样本量也只剩约 2%。策略和 reward 是编的，读数按公式精确算出，示意。电脑上把鼠标移到柱、曲线或读数上（手机上点一下），「手撕」里对应的一行一起高亮。

## 推导

**无偏和支撑条件。** 一个样本 $a \sim \mu$ 的估计是 $\rho(a) f(a)$，$\rho = \pi/\mu$：

$$
\mathbb E_\mu[\rho f] = \sum_{a:\, \mu(a) > 0} \pi(a) f(a)
$$

它等于 $\mathbb E_\pi[f]$，当且仅当 $\mu(a) = 0$ 的地方 $\pi(a) f(a) = 0$。这里的 $f$ 可以是任何函数：回报、某个状态的指示、梯度的一个分量。

**方差和 $\chi^2$。** 一个样本的方差是 $\mathbb E_\mu[\rho^2 f^2] - (\mathbb E_\pi f)^2$。权重本身的期望是 1，二阶矩是

$$
\mathbb E_\mu[\rho^2] = \sum_a \frac{\pi(a)^2}{\mu(a)} = 1 + \chi^2(\pi\|\mu)
$$

$\chi^2(\pi\|\mu) = \sum_a (\pi(a) - \mu(a))^2/\mu(a)$，所以权重的方差就是 $\chi^2$。偏差小的时候 $\chi^2$ 约为 $\mathrm{KL}$ 的两倍。Owen 第 9 章说，各维独立时 $d$ 维的乘积权重的二阶矩是每一维的 $1 + \mathrm{Var}(w_j)$ 的乘积，不加控制会随 $d$ 指数增长；这里每一维的 $\mathrm{Var}(w_j)$ 就是那一维的 $\chi^2$。

**随长度指数增长。** $T$ 步的比值连乘 $W = \prod_t \rho_t$。每步独立、而且一样时，$\mathbb E_\mu[W] = 1$，$\mathbb E_\mu[W^2] = (1+\chi^2)^T$，连乘的方差是 $(1+\chi^2)^T - 1$。有效样本量 $(\sum_i w_i)^2/\sum_i w_i^2$ 在样本很多时占样本数的比例趋于 $1/\mathbb E_\mu[W^2] = (1+\chi^2)^{-T}$（Owen 的式 9.14）。图里 $s = 0.05$ 时 $\chi^2 = 0.0040$，1000 步时比例是 1.8%，172.6 步时降到一半。

**加权（自归一化）。** $\hat f_\text{w} = \sum_i \rho_i f_i / \sum_i \rho_i$。分子分母都除以 $N$，各自收敛到 $\mathbb E_\pi[f]$ 和 1，所以它一致；但比值的期望不是期望的比值，有限样本下有偏。一个样本时 $\hat f_\text{w} = f$，期望是 $\mathbb E_\mu[f]$。Sutton & Barto 第 2 版 5.5 节对 first-visit 的方法给出同样的结论，还说回报有界时，即使比值的方差是无穷大，加权估计的方差也会趋于 0；实践中加权的方差通常小得多，所以更常用。

**截断。** 把权重换成 $\min(\rho, C)$：

$$
\mathbb E_\mu[\min(\rho, C) f] = \mathbb E_\pi[f] - \mathbb E_\mu[(\rho - C)_+ f]
$$

$f \ge 0$ 时估计偏低，少掉的是 $\pi$ 在 $C\mu$ 之上的那部分概率质量带来的贡献，「训推不一致与修正」那一页把它叫作漏掉的质量（leak）。权重有上界 $C$，一个样本的方差不超过 $C\,\mathbb E_\pi[f^2]$。用偏差换方差：$N$ 个样本取平均时方差除以 $N$，偏差不变，所以样本越多，最好的 $C$ 越靠近不截断。

**多步：逐步权重和截断的迹。** 一条轨迹的奖励是 $r_0, \dots, r_{T-1}$。第 $t$ 步的奖励只依赖到第 $t$ 步为止的动作，后面的比值在 $\mu$ 下的条件期望都是 1：

$$
\mathbb E_\mu\Big[\textstyle\prod_{k \le T-1}\rho_k \cdot r_t\Big] = \mathbb E_\mu\Big[\textstyle\prod_{k \le t}\rho_k \cdot r_t\Big]
$$

所以每个奖励只乘到它为止的累积比值，仍然对 $\pi$ 下的期望回报无偏，这就是逐步重要性采样（Precup 等 2000）。Retrace 走得更远：多步的 TD 学习里，每一步的迹系数取 $\lambda\min(1, \rho_s)$，牺牲一部分多步信息换来不会爆的方差。LLM 里同样的问题出现在 token 级：PPO 的比值只修正当前 token，前缀的分布没有修正，见本页「面试追问」一节的第二道概念题。

## 手撕

NumPy：`chi2` 是 $\chi^2(\pi\|\mu)$，`ordinary_is`、`weighted_is`、`truncated_is` 是三种估计（截断由 `truncate_weights` 做），`ess` 是有效样本量，`trajectory_weights` 是一条轨迹上每一步的累积权重，`full_trajectory_is` 和 `per_decision_is` 是整条权重和逐步的估计。策略和 reward 都和本页的图一样。测试按每个回答被采到的次数枚举，检查普通的估计对 $\mathbb E_\pi[R]$ 无偏、支撑条件、加权的估计有偏但偏差随样本数变小、截断少掉的那一项、连乘的二阶矩、逐步和整条的估计，以及图里的读数。

<AnnotatedCode src="rl-basics/importance_sampling.py" region="main" />
```

`summary`、`keyPoints`、`stats` 是纯文本或只有公式（D49），`stats` 后两条是本页的例子算出来的，标「示意」。2026 年 6 月以后的 2607.04728（`SIS`）、2608.01418（`PNPO`）只出现在 `isamp-compare`、`isamp-prefix` 的「**追问…**」里，都写了作者数和「只看了摘要」。`CTPO`、`IMPALA`、`SIS`、`PNPO` 只在反引号里；正文不写有效样本量、重要性采样、自然策略梯度的英文缩写（Design decision 9）。

说「无偏」的地方都写了对什么无偏：$\mathbb E_\pi[f]$、$\mathbb E_\pi[R]$、$\pi$ 下的期望回报，或者「对每个 token 的梯度项」（9b 审核后的约定）。页内引用写清哪一节、哪一题，例如「本页「面试追问」一节的第二道概念题」。

- [ ] **Step 9: 已有页面的指向、`related` 和两个已有的 spec**

`src/content/topics/alignment-rl/train-inference-mismatch.mdx`，「推导」一节「**从序列级目标到 token 级目标**」那一段，第二句后面加一句：

原文：

```markdown
要最大化的是序列级的期望奖励。
```

改成：

```markdown
要最大化的是序列级的期望奖励。重要性采样为什么无偏、权重的方差为什么随回答长度指数增长，见「重要性采样：无偏、方差与截断」那一页。
```

`src/content/topics/alignment-rl/kl-estimators.mdx`，`kl-gradient` 的答案里讲 off-policy 的那一段（「再往下一层是 off-policy」），第一句后面加一句：

原文：

```markdown
否则要乘上重要性权重 $\pi_\theta/\pi_\text{old}$。
```

改成：

```markdown
否则要乘上重要性权重 $\pi_\theta/\pi_\text{old}$。乘上它为什么就无偏、代价是什么，见「重要性采样：无偏、方差与截断」那一页（那一页把行为策略记作 $\mu$，这里是 $\pi_\text{old}$）。
```

`src/content/topics/alignment-rl/kl-estimators.mdx`，`related`：

原文：

```yaml
related: [ppo-dpo-grpo, ppo-clip-gae, train-inference-mismatch]
```

改成：

```yaml
related: [ppo-dpo-grpo, ppo-clip-gae, train-inference-mismatch, importance-sampling]
```

`src/content/topics/alignment-rl/grpo-variants.mdx`，CISPO 那一条的「做法」，第一句后面加一句：

原文：

```markdown
所有 token 都有梯度，只是权重被截断。
```

改成：

```markdown
所有 token 都有梯度，只是权重被截断。截断是用偏差换方差，见「重要性采样：无偏、方差与截断」那一页。
```

`src/content/topics/rl-basics/td-q-learning.mdx`，「推导」一节最后的 `Callout`，第二句末尾接上：

原文：

```markdown
用别的策略采的数据学贪心策略时要乘重要性权重，或者把迹截断。
```

改成：

```markdown
用别的策略采的数据学贪心策略时要乘重要性权重，或者把迹截断，两种做法见「重要性采样：无偏、方差与截断」那一页。
```

`src/content/topics/rl-basics/td-q-learning.mdx`，`related`：

原文：

```yaml
related:
  - mdp-bellman
  - actor-critic
```

改成：

```yaml
related:
  - mdp-bellman
  - actor-critic
  - importance-sampling
```

`src/content/topics/rl-basics/policy-gradient.mdx`，`pg-log-derivative` 的答案里「**期望要对当前的策略取。**」那一段的最后加一句（9b 的页面）：

原文：

```markdown
用概率比 $\rho_t$ 修正，见「PPO 细节：clip、GAE 与 value model」那一页。
```

改成：

```markdown
用概率比 $\rho_t$ 修正，见「PPO 细节：clip、GAE 与 value model」那一页。乘上权重为什么无偏、权重的方差为什么随回答长度指数增长，见「重要性采样：无偏、方差与截断」那一页。
```

`src/content/topics/rl-basics/baseline-advantage.mdx`，`baseline-unbiased` 里问「数据不是当前策略采的时候呢？」的那条追问，第一句里加一个括号（9b 的页面）：

原文：

```markdown
回答实际上从采样分布 $\mu$ 来，
```

改成：

```markdown
回答实际上从采样分布 $\mu$ 来（要乘上重要性权重 $\pi/\mu$ 才能改回对 $\pi$ 的期望，见「重要性采样：无偏、方差与截断」那一页），
```

`tests/e2e/td-q-learning.spec.ts`，讲 `related` 的那个测试的名字：

原文：

```ts
mdp-bellman is related both ways, and actor-critic is related', async ({ page }) => {
```

改成：

```ts
mdp-bellman is related both ways, and actor-critic and importance-sampling are related', async ({ page }) => {
```

`tests/e2e/td-q-learning.spec.ts`，同一个测试里 `related` 的个数：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(2);
  await expect(page.locator('#related a[href$="rl-basics/actor-critic/"]')).toHaveCount(1);
```

改成：

```ts
  await expect(page.locator('#related a')).toHaveCount(3);
  await expect(page.locator('#related a[href$="rl-basics/actor-critic/"]')).toHaveCount(1);
  await expect(page.locator('#related a[href$="rl-basics/importance-sampling/"]')).toHaveCount(1);
```

`tests/e2e/actor-critic.spec.ts`，讲模块顺序的那个测试，只查前 6 个（9b 的 spec，执行前要复核）：

原文：

```ts
  expect(ids).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage', 'actor-critic']);
```

改成：

```ts
  expect(ids.slice(0, 6)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage', 'actor-critic']);
```

`README.md`，联动 key 的清单（接在 actor-critic 后面）：

原文：

```markdown
；mlp-backprop 的计算图节点
```

改成：

```markdown
；importance-sampling 的 `chi2`（上面的柱、第 1 行读数和 `importance_sampling.py` 里 `chi2` 的 return）、`ord`（不截断的横线、第 2 行读数和 `ordinary_is` 的 return）、`wis`（加权的横线、第 3 行读数和 `weighted_is` 的 return）、`trunc`（截断的三条曲线、第 4 行读数和 `truncate_weights` 的 return）、`prod`（连乘方差的曲线、第 5 行读数和 `trajectory_weights` 的 return）、`ess`（有效样本量比例的曲线、第 6 行读数和 `ess` 的 return）；mlp-backprop 的计算图节点
```

`README.md`，现有的解法（接在 `actor_critic.py` 后面）：

原文：

```markdown
、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
、`rl-basics/importance_sampling.py`（普通、加权（自归一化）和截断的重要性采样，有效样本量，χ²，一条轨迹上每一步的累积权重、整条权重和逐步的估计，NumPy；测试按每个回答被采到的次数枚举（多项分布）得到精确的期望和方差：普通的估计对每个偏移和样本数都对 E_π[R] 无偏、方差等于闭式，行为策略不采 y₃ 时漏掉它的那一份，μ = π 时几种估计都等于样本平均，加权的估计一个样本时期望是 E_μ[R]、偏差随样本数单调变小、10 个样本时方差 0.0283，截断少掉的正好是 E_μ[(ρ − C)₊R]、10 个样本时最好的 C 和图里一样（s = 0.5 时 1.3，s = 1 时 2.15），3 步轨迹上枚举 27 条序列、连乘的二阶矩是 (1 + χ²)³，逐步和整条的估计都对 π 下的期望回报无偏、逐步的方差更小（2 步时 1.65 对 2.4），只有最后一步有奖励时两者在每条轨迹上相等，页面上对数正态的例子（1000 个 token 时方差 e^2.5 − 1、有效样本量的比例 e^−2.5），固定种子的模拟只查范围）、`coding/mlp_backprop.py`（NumPy
```

六个页面都不改 `reviewed`、`updated`（都是 `reviewed: false`）。grpo-variants（6 个）、train-inference-mismatch（5 个）的 `related` 不加；policy-gradient、baseline-advantage 的 `related` 也不加（policy-gradient 在 Task 6 加 trust-region）。`actor-critic.spec.ts` 那一行是 9b 写的、只在 9b 的页面是最后一页时成立，本页排第七以后要改成只查前 6 个（和 9a、9b 的另外几个 spec 一样）。

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/importance-sampling.spec.ts tests/e2e/td-q-learning.spec.ts tests/e2e/actor-critic.spec.ts`
Expected：`84 page(s) built`（`rl-basics/` 模块页已经有了，只多本页）；`48 passed`。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  106 passed (106)`、`Tests  872 passed (872)`；pytest `662 passed`；`84 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`662 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1163 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 115、对比 69、计算 63、开放 70、手撕 58，共 375 题。首页「RL 基础」的卡片是「7 个知识点 · 38 题」，「手撕代码」是「64 个知识点 · 63 题」。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文" src/content/topics/rl-basics solutions/rl-basics`
Expected：没有输出。

Run: `command grep -nwE "PG|VPG|IS|MC|ESS|NPG|TRPO|OOD|PMD|CPI|SNIS|WIS|PDIS|SAC|LOO|SC|CV|SNR|PI|VI|A2C|A3C" src/content/topics/rl-basics/importance-sampling.mdx | command grep -v "{ title:"`
Expected：没有输出。

Run: `command grep -n "#" solutions/rl-basics/importance_sampling.py | sed 's/^\([0-9]*:\)[^#]*#/\1#/' | command grep -wE "PG|VPG|IS|MC|ESS|NPG|TRPO|OOD|SNIS|WIS|PDIS|LOO|VI"`
Expected：没有输出（只查注释；常量 `PI` 是代码，不算）。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-basics/importance-sampling.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`importance-sampling.mdx [] [] True` 和 `[]`。`papers` 里的三条 `url`（Precup 等 2000 的存档页、Owen 的书第 9 章、Sutton & Barto 第 2 版 2018）和 arXiv 的条目一起按年份排，不参与 id 的排序检查。

每句话最多一个全角冒号（新页面和改过的六个页面；后三个页面各有改动之前就有的几句，和本计划无关）：

```bash
for f in src/content/topics/rl-basics/importance-sampling.mdx src/content/topics/rl-basics/td-q-learning.mdx src/content/topics/rl-basics/policy-gradient.mdx src/content/topics/rl-basics/baseline-advantage.mdx; do python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(sys.argv[1], t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' "$f"; done
```

Expected：没有输出。

- [ ] **Step 12: 量表格、公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs rl-basics/importance-sampling/; done`
Expected：两种配色都是 `[1280 …] tables=[] displays=6 cut=0 minDisplaySlack=421 pageOverflow=0` 和 `[390 …] pageOverflow=0 scrollingDisplays=0`（本页没有表格）。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs rl-basics/importance-sampling/`
Expected：`[1280] … scrollingPre=[] scrollingAc=[]`；390 下 `scrollingAc=[{"i":0,"over":220}]`（手撕代码在自己的框里横向滚动，和别的页面一样）。

改过的六个页面也量一遍（只加了一句话、半句或 `related`，和改之前一样）：

Run: `for p in alignment-rl/train-inference-mismatch/ alignment-rl/kl-estimators/ alignment-rl/grpo-variants/ rl-basics/td-q-learning/ rl-basics/policy-gradient/ rl-basics/baseline-advantage/; do ORIGIN=http://127.0.0.1:4399/ SCHEME=light SHOTS=0 node .superpowers/sdd/tools/measure.mjs $p; ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs $p; done`
Expected：
- train-inference-mismatch `tables=[] displays=4 cut=0 minDisplaySlack=200`，390 下 `scrollingDisplays=2`（两个公式改之前就在自己的框里滚动）；1280 下 `scrollingAc=[{"i":0,"over":112}]`，改之前就有（D62 的全站清单，D89），本计划不碰它的代码。
- kl-estimators `tables=[] displays=3 cut=0 minDisplaySlack=106`，390 下 `scrollingDisplays=2`（同上）；1280 下 `scrollingAc=[{"i":0,"over":102}]`，改之前就有（D62、D89）。
- grpo-variants `tables=[{"cw":760,"nat":666,"slack":94}] displays=6 cut=0 minDisplaySlack=125`，390 下 `scrollingDisplays=5`（同上）；1280 下 `scrollingPre=[] scrollingAc=[]`。
- td-q-learning `tables=[] displays=6 cut=0 minDisplaySlack=416`，policy-gradient `displays=8 … minDisplaySlack=410`，baseline-advantage `displays=7 … minDisplaySlack=412`，三页 390 下 `scrollingDisplays=0`，1280 下 `scrollingPre=[] scrollingAc=[]`。
- 六个页面都是 `pageOverflow=0`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：初始 s = 0.5、C = 1.2，上面三组柱子的 ρ 是 0.33、1.00、1.50；左图的截断曲线（主色实线）在 C = 1.5 以后和不截断的灰色点线重合，主色的点在 C = 1.2，加权的主色虚线在 0.0286；右图连乘方差的主色曲线在 T = 1000 压在顶上（10³，实心点），有效样本量比例的灰色曲线压在底边（空心圈）。读数第 5、6 行写「（超出纵轴，压在顶上）」「（压在底边）」和「T = 3.3 时降到一半」。把 s 拖到 0：三种估计一样，方差 0.240，「不会下降」；拖到 1：$\chi^2 = 1.1200$、方差 1.440、连乘方差 2.2×10³²⁶、「第 1 步就不到一半」。竖线（当前的 C）是细实线，不和灰色点线混；图例 7 条不挤。390 下读数会折行，图里的字最小约 7px（按 viewBox 缩放）。悬停代码的六行，图里对应的一组和读数一行亮起。正文的 6 个公式在 390 下都不横向滚动。六个被改的页面加的那句话读起来通顺、链接能点。

- [ ] **Step 14: 提交**

```bash
git add solutions/rl-basics/importance_sampling.py solutions/rl-basics/test_importance_sampling.py src/content/topics/rl-basics/importance-sampling.mdx tests/e2e/importance-sampling.spec.ts src/content/topics/alignment-rl/train-inference-mismatch.mdx src/content/topics/alignment-rl/kl-estimators.mdx src/content/topics/alignment-rl/grpo-variants.mdx src/content/topics/rl-basics/td-q-learning.mdx src/content/topics/rl-basics/policy-gradient.mdx src/content/topics/rl-basics/baseline-advantage.mdx tests/e2e/td-q-learning.spec.ts tests/e2e/actor-critic.spec.ts README.md
git commit -m "feat: importance-sampling topic, the seventh page of the rl-basics module, with why the ordinary estimate is unbiased for the expectation under the target policy when the behaviour policy covers it and what it misses when it does not, the second moment of the weight as 1 + χ² and the product of T ratios with a variance that grows exponentially with T (e^2.5 − 1 and an effective-sample ratio of 8% for a thousand tokens at a log-ratio standard deviation of 0.05), the weighted (self-normalised) estimate as biased but consistent, truncation as trading bias for variance with the best C at 1.3 on the figure (TIS, CISPO and the two truncations of V-trace), what the token-level ratio of PPO corrects and what it leaves out, the cumulative prefix ratio and per-decision importance sampling (1.65 against 2.4 for two steps), and the ordinary, weighted and truncated estimates, the effective sample size, χ² and the per-step and whole-trajectory weights in NumPy, tests and E2E; train-inference-mismatch, kl-estimators, grpo-variants, td-q-learning, policy-gradient and baseline-advantage point here; related td-q-learning and kl-estimators both ways"
```

---

### Task 3: on-off-policy 的对比图（`OnOffPanel`，Compare 的四个面板）

**推荐模型：** standard（没有浮点；四种设置各是一条简单的规则，测试把每个点都钉住）

**Files:**
- Create: `src/lib/on-off-policy.ts`、`src/components/viz/OnOffPanel.tsx`、`tests/unit/on-off-policy.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `oop__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`Board`（`framed={false}`）。页面里四个 `<OnOffPanel kind="on|ppo|replay|offline" />` 放进 `Compare` 的 `ComparePanel`（Task 4），不带 `client:` 指令，静态渲染。
- Produces：
  - `src/lib/on-off-policy.ts`：`OoKind`、`OO_KINDS`（`on`、`ppo`、`replay`、`offline`）、`OO_T`（8 次更新）、`OO_EPOCHS`（4，PPO 一批数据更新几次）、`OO_BUFFER`（6，回放缓冲区留几批）、`OO_MU`（−1，行为策略 μ 那一行）；`OoUse`（`t`：第几次更新，`v`：采数据的策略版本，`lag`：`(t − 1) − v`，μ 的数据是 `null`）、`ooUses(kind)`、`OoStats`（`sampled`、`maxReuse`、`maxLag`）、`ooStats(kind)`；几何 `OOX`（`W` 300、`H` 150、`LABEL_X` 40、`X0` 62、`DX` 30、`Y_MU` 22、`Y0` 38、`DY` 11、`AXIS_Y` 128、`R` 3.6）、`ooX(t)`、`ooY(v)`、`ooName(v)`（`μ`、`θ₀` 到 `θ₇`）。
  - `src/components/viz/OnOffPanel.tsx`：默认导出 `OnOffPanel({ kind })`。`div.oop[data-oop]`；SVG 里 9 条 `line.oop__grid` 和 9 个 `text.oop__name`（μ、θ₀ 到 θ₇）、当前策略的虚线 `line.oop__now`、灰点 `g.oop__fresh`（当前策略刚采的数据）、主色点 `g.oop__off[data-hl="lag"]`（旧策略或 μ 的数据）、横轴 `line.oop__axis`、8 个 `text.oop__tick` 和两个 `text.oop__title`（「采数据的策略」，和横轴刻度左边的「更新」）；读数 `div.oop__read` 里 3 个 `p.oop__row`，`b[data-v]` 是 `sampled`、`reuse`、`lag`（最后一行带 `data-hl="lag"`）。读屏的说明由读数拼成。
  - 联动 key：`lag`。Task 4 的维度表「数据从哪来」一列也用 `lag`；`target`、`penalty` 是 Task 4 的维度表和 `on_off_policy.py` 之间的 key，图里没有。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/on-off-policy.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import OnOffPanel from '../../src/components/viz/OnOffPanel';
import { OO_MU, OO_BUFFER, OO_EPOCHS, OO_KINDS, OO_T, OOX, ooName, ooStats, ooUses, ooX, ooY } from '../../src/lib/on-off-policy';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
/** 一个 <g class="…"> 里的 circle 个数 */
const dots = (html: string, cls: string) => {
  const m = html.match(new RegExp(`<g class="${cls}"[^>]*>(.*?)</g>`));
  return m ? count(m[1], /<circle /g) : 0;
};
const text = (html: string) => html.replace(/<[^>]+>/g, '');

describe('which policy collected the data of each update', () => {
  it('on-policy uses the batch the current policy just collected, once', () => {
    const u = ooUses('on');
    expect(u.map((x) => [x.t, x.v])).toEqual([1, 2, 3, 4, 5, 6, 7, 8].map((t) => [t, t - 1]));
    expect(u.every((x) => x.lag === 0)).toBe(true);
  });

  it('PPO reuses each batch for four updates, so the data falls up to three updates behind', () => {
    expect(OO_EPOCHS).toBe(4);
    const u = ooUses('ppo');
    expect(u.map((x) => x.v)).toEqual([0, 0, 0, 0, 4, 4, 4, 4]);
    expect(u.map((x) => x.lag)).toEqual([0, 1, 2, 3, 0, 1, 2, 3]);
  });

  it('a replay buffer of the last six batches mixes data from up to six policies', () => {
    expect(OO_BUFFER).toBe(6);
    const u = ooUses('replay');
    expect(u).toHaveLength(1 + 2 + 3 + 4 + 5 + 6 + 6 + 6);
    expect(u.filter((x) => x.t === 1).map((x) => x.v)).toEqual([0]);
    expect(u.filter((x) => x.t === 8).map((x) => x.v)).toEqual([2, 3, 4, 5, 6, 7]);
    expect(u.filter((x) => x.t === 8).map((x) => x.lag)).toEqual([5, 4, 3, 2, 1, 0]);
    // 每次更新都有当前策略刚采的那一批
    for (let t = 1; t <= OO_T; t++) expect(u.some((x) => x.t === t && x.lag === 0)).toBe(true);
  });

  it('offline uses the same dataset of the behaviour policy for every update and never samples', () => {
    const u = ooUses('offline');
    expect(u.map((x) => x.v)).toEqual(Array(OO_T).fill(OO_MU));
    expect(u.every((x) => x.lag === null)).toBe(true);
  });

  it('the stats: batches sampled, the most uses of one batch and the largest lag', () => {
    expect(ooStats('on')).toEqual({ sampled: 8, maxReuse: 1, maxLag: 0 });
    expect(ooStats('ppo')).toEqual({ sampled: 2, maxReuse: 4, maxLag: 3 });
    expect(ooStats('replay')).toEqual({ sampled: 8, maxReuse: 6, maxLag: 5 });
    expect(ooStats('offline')).toEqual({ sampled: 0, maxReuse: 8, maxLag: null });
  });

  it('the rows and columns fit the board', () => {
    expect(ooName(OO_MU)).toBe('μ');
    expect(ooName(0)).toBe('θ₀');
    expect(ooName(7)).toBe('θ₇');
    expect(ooX(1) - OOX.R).toBeGreaterThan(OOX.LABEL_X + 4);
    expect(ooX(OO_T) + OOX.R).toBeLessThanOrEqual(OOX.W - 4);
    expect(ooY(OO_MU)).toBeLessThan(ooY(0));
    expect(ooY(7) + OOX.R).toBeLessThan(OOX.AXIS_Y);
    expect(OOX.AXIS_Y + 12).toBeLessThanOrEqual(OOX.H);
  });
});

describe('OnOffPanel', () => {
  it('draws the same grid in all four panels: 9 rows, 8 updates and the dashed line of the current policy', () => {
    for (const kind of OO_KINDS) {
      const html = renderToStaticMarkup(<OnOffPanel kind={kind} />);
      expect(html, kind).toContain(`data-oop="${kind}"`);
      expect(count(html, /class="oop__name"/g), kind).toBe(9);
      expect(count(html, /class="oop__grid"/g), kind).toBe(9);
      expect(count(html, /class="oop__tick"/g), kind).toBe(8);
      expect(count(html, /class="oop__now"/g), kind).toBe(1);
      expect(html, kind).toContain(`<line class="oop__now" x1="${ooX(1)}" y1="${ooY(0)}" x2="${ooX(OO_T)}" y2="${ooY(OO_T - 1)}"`);
      expect(html, kind).not.toContain('<!-- -->');
    }
  });

  it('grey dots are data the current policy just collected, accent dots are older data or the dataset of μ', () => {
    const want = { on: [8, 0], ppo: [2, 6], replay: [8, 25], offline: [0, 8] } as const;
    for (const kind of OO_KINDS) {
      const html = renderToStaticMarkup(<OnOffPanel kind={kind} />);
      expect([dots(html, 'oop__fresh'), dots(html, 'oop__off')], kind).toEqual(want[kind]);
    }
    const ppo = renderToStaticMarkup(<OnOffPanel kind="ppo" />);
    // 第 4 次更新用的是 θ₀ 采的数据：主色点在第 4 列、θ₀ 那一行
    expect(ppo).toContain(`<circle cx="${ooX(4)}" cy="${ooY(0)}" r="${OOX.R}"`);
    const off = renderToStaticMarkup(<OnOffPanel kind="offline" />);
    expect(off).toContain(`<circle cx="${ooX(8)}" cy="${ooY(OO_MU)}" r="${OOX.R}"`);
    // 哪组点是哪个：灰点（oop__fresh）和主色点（oop__off）各画在自己的列和行上，按 [第几次更新, 哪一版策略采的] 写出来
    const at = (pts: [number, number][]) => pts.map(([t, v]) => `<circle cx="${ooX(t)}" cy="${ooY(v)}" r="${OOX.R}"></circle>`).join('');
    const groups = (fresh: [number, number][], old: [number, number][]) => `<g class="oop__fresh">${at(fresh)}</g><g class="oop__off" data-hl="lag">${at(old)}</g>`;
    const steps = [1, 2, 3, 4, 5, 6, 7, 8];
    expect(renderToStaticMarkup(<OnOffPanel kind="on" />)).toContain(groups(steps.map((t) => [t, t - 1]), []));
    expect(ppo).toContain(groups([[1, 0], [5, 4]], [[2, 0], [3, 0], [4, 0], [6, 4], [7, 4], [8, 4]]));
    expect(off).toContain(groups([], steps.map((t) => [t, OO_MU])));
  });

  it('the older data carries the key lag together with the readout of the largest lag', () => {
    for (const kind of OO_KINDS) {
      const html = renderToStaticMarkup(<OnOffPanel kind={kind} />);
      expect(html, kind).toContain('<g class="oop__off" data-hl="lag"');
      expect(count(html, /<p class="oop__row" data-hl="lag">/g), kind).toBe(1);
      expect(count(html, /data-hl=/g), kind).toBe(2);
    }
  });

  it('the readouts', () => {
    const read = (kind: (typeof OO_KINDS)[number]) => text(renderToStaticMarkup(<OnOffPanel kind={kind} />).split('oop__read')[1]);
    expect(read('on')).toContain('新采 8 批（每次更新前采一批）');
    expect(read('on')).toContain('一批数据最多用 1 次');
    expect(read('on')).toContain('数据最多落后 0 步');
    expect(read('ppo')).toContain('新采 2 批（θ₀、θ₄ 各一批）');
    expect(read('ppo')).toContain('一批数据最多用 4 次');
    expect(read('ppo')).toContain('数据最多落后 3 步');
    expect(read('replay')).toContain('新采 8 批（缓冲区只留最近 6 批）');
    expect(read('replay')).toContain('一批数据最多用 6 次');
    expect(read('replay')).toContain('数据最多落后 5 步');
    expect(read('offline')).toContain('新采 0 批（数据集是事先采好的）');
    expect(read('offline')).toContain('一批数据最多用 8 次');
    expect(read('offline')).toContain('数据来自行为策略 μ，不是哪一版 θ');
    const html = renderToStaticMarkup(<OnOffPanel kind="replay" />);
    expect(html).toContain('<b data-v="sampled">8</b>');
    expect(html).toContain('<b data-v="reuse">6</b>');
    expect(html).toContain('<b data-v="lag">5</b>');
  });

  it('the label for screen readers is built from the same numbers', () => {
    const label = (kind: (typeof OO_KINDS)[number]) => renderToStaticMarkup(<OnOffPanel kind={kind} />).match(/aria-label="([^"]*)"/)![1];
    expect(label('on')).toBe('8 次更新各用当前策略刚采的一批数据：新采 8 批，一批数据最多用 1 次，数据最多落后 0 步');
    expect(label('ppo')).toBe('θ₀ 采的一批数据用于第 1 到 4 次更新，θ₄ 采的用于第 5 到 8 次：新采 2 批，一批数据最多用 4 次，数据最多落后 3 步');
    expect(label('replay')).toBe('每次更新前采一批放进缓冲区，缓冲区只留最近 6 批，每次更新从里面的全部数据抽样：新采 8 批，一批数据最多用 6 次，数据最多落后 5 步');
    expect(label('offline')).toBe('8 次更新都只用行为策略 μ 事先采好的数据集，不再采样：一批数据最多用 8 次');
  });
});
```

四个面板画的是同一张格子：横轴是第 1 到 8 次更新，纵轴是采数据的策略，第 $t$ 次更新之前的策略是 $\theta_{t-1}$，第 $t$ 列、$\theta_v$ 行的点表示这次更新用了 $\theta_v$ 采的数据，滞后 $(t-1) - v$ 步。PPO 一批数据更新 4 次（几个 epoch 加 mini-batch 合起来的次数，示意），回放缓冲区留最近 6 批（真实的缓冲区大得多，示意），所以回放的面板有 $1 + 2 + 3 + 4 + 5 + 6 + 6 + 6 = 33$ 个点。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/on-off-policy.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/OnOffPanel'`（或 `../../src/lib/on-off-policy`）。

- [ ] **Step 3: 四种设置和几何**

新建 `src/lib/on-off-policy.ts`：

```ts
/**
 * on-off-policy 页 Compare 的四个面板：8 次更新里，每次更新用了哪一版策略采的数据。
 * 第 t 次更新（t = 1…8）之前的策略是 θ_{t−1}；θ_v 采的一批数据记作 D_v，行为策略 μ 的数据集记作 v = −1。
 * 滞后 = (t − 1) − v：这批数据采样以后，策略又更新了几次。
 */
export type OoKind = 'on' | 'ppo' | 'replay' | 'offline';
export const OO_KINDS: readonly OoKind[] = ['on', 'ppo', 'replay', 'offline'];
/** 一共画 8 次更新 */
export const OO_T = 8;
/** PPO：一批数据更新 4 次（几个 epoch 加 mini-batch 合起来） */
export const OO_EPOCHS = 4;
/** 回放缓冲区装最近 6 批 */
export const OO_BUFFER = 6;
/** 行为策略 μ 那一行的 v */
export const OO_MU = -1;

export interface OoUse {
  /** 第几次更新，1…8 */
  t: number;
  /** 采这批数据的策略版本，0…7；−1 是行为策略 μ */
  v: number;
  /** 滞后几步；μ 的数据不是哪一版 θ 采的，记 null */
  lag: number | null;
}

/** 每次更新用到的数据批 */
export function ooUses(kind: OoKind): OoUse[] {
  const out: OoUse[] = [];
  for (let t = 1; t <= OO_T; t++) {
    let vs: number[];
    if (kind === 'on') vs = [t - 1];
    else if (kind === 'ppo') vs = [OO_EPOCHS * Math.floor((t - 1) / OO_EPOCHS)];
    else if (kind === 'replay') {
      vs = [];
      for (let v = Math.max(0, t - OO_BUFFER); v <= t - 1; v++) vs.push(v);
    } else vs = [OO_MU];
    for (const v of vs) out.push({ t, v, lag: v === OO_MU ? null : t - 1 - v });
  }
  return out;
}

export interface OoStats {
  /** 训练中新采了几批 */
  sampled: number;
  /** 一批数据最多被几次更新用到 */
  maxReuse: number;
  /** 最大的滞后；offline 是 null */
  maxLag: number | null;
}

export function ooStats(kind: OoKind): OoStats {
  const uses = ooUses(kind);
  const per = new Map<number, number>();
  for (const u of uses) per.set(u.v, (per.get(u.v) ?? 0) + 1);
  const lags = uses.map((u) => u.lag).filter((l): l is number => l !== null);
  return {
    sampled: [...per.keys()].filter((v) => v !== OO_MU).length,
    maxReuse: Math.max(...per.values()),
    maxLag: lags.length ? Math.max(...lags) : null,
  };
}

/** 几何：上面一行是 μ，下面 8 行是 θ₀…θ₇，横轴是第 1…8 次更新 */
export const OOX = {
  W: 300,
  H: 150,
  /** 行名的右边 */
  LABEL_X: 40,
  /** 第 1 次更新那一列 */
  X0: 62,
  DX: 30,
  /** μ 那一行 */
  Y_MU: 22,
  /** θ₀ 那一行 */
  Y0: 38,
  DY: 11,
  AXIS_Y: 128,
  R: 3.6,
} as const;

export const ooX = (t: number) => OOX.X0 + (t - 1) * OOX.DX;
export const ooY = (v: number) => (v === OO_MU ? OOX.Y_MU : OOX.Y0 + v * OOX.DY);

const SUB = '₀₁₂₃₄₅₆₇₈₉';
/** θ₀…θ₇、μ */
export const ooName = (v: number) => (v === OO_MU ? 'μ' : `θ${SUB[v]}`);
```

- [ ] **Step 4: 组件**

新建 `src/components/viz/OnOffPanel.tsx`：

```tsx
import { OO_MU, OO_BUFFER, OO_T, OOX, ooName, ooStats, ooUses, ooX, ooY, type OoKind } from '../../lib/on-off-policy';
import { Board } from './primitives/Board';

interface Props {
  kind: OoKind;
}

const WHAT: Record<OoKind, string> = {
  on: '8 次更新各用当前策略刚采的一批数据',
  ppo: 'θ₀ 采的一批数据用于第 1 到 4 次更新，θ₄ 采的用于第 5 到 8 次',
  replay: `每次更新前采一批放进缓冲区，缓冲区只留最近 ${OO_BUFFER} 批，每次更新从里面的全部数据抽样`,
  offline: '8 次更新都只用行为策略 μ 事先采好的数据集，不再采样',
};

const SAMPLED_NOTE: Record<OoKind, string> = {
  on: '每次更新前采一批',
  ppo: 'θ₀、θ₄ 各一批',
  replay: `缓冲区只留最近 ${OO_BUFFER} 批`,
  offline: '数据集是事先采好的',
};

/**
 * on-off-policy 页 Compare 面板（静态）：横轴是第 1 到 8 次更新，纵轴是采数据的策略（最上面一行是行为策略 μ，下面是 θ₀ 到 θ₇）。
 * 第 t 列、θ_v 行有一个点，表示第 t 次更新用了 θ_v 采的数据；虚线是当前策略 θ_{t−1}，点在虚线上方几行，数据就落后几步。
 * 灰点是当前策略刚采的数据（四个面板里相同的部分），主色点是旧策略或 μ 采的数据；主色点外面一圈透明的描边是命中区。
 * 联动 key：lag（主色点、「数据最多落后」那一行读数 ↔ 维度表「数据从哪来」一列）。
 */
export default function OnOffPanel({ kind }: Props) {
  const uses = ooUses(kind);
  const st = ooStats(kind);
  const rows = [OO_MU, ...Array.from({ length: OO_T }, (_, v) => v)];
  const x1 = ooX(1) - 10;
  const x2 = ooX(OO_T) + 10;
  const sampled = `新采 ${st.sampled} 批（${SAMPLED_NOTE[kind]}）`;
  const reuse = `一批数据最多用 ${st.maxReuse} 次`;
  const lag = st.maxLag === null ? null : `数据最多落后 ${st.maxLag} 步`;
  const label = kind === 'offline' ? `${WHAT[kind]}：${reuse}` : `${WHAT[kind]}：${sampled.replace(/（.*）/, '')}，${reuse}，${lag}`;
  const dot = (t: number, v: number) => <circle key={`${t}-${v}`} cx={ooX(t)} cy={ooY(v)} r={OOX.R} />;
  return (
    <div className="oop" data-oop={kind}>
      <Board width={OOX.W} height={OOX.H} label={label} framed={false}>
        <text className="oop__title" x={4} y={10}>
          采数据的策略
        </text>
        {rows.map((v) => (
          <g key={v}>
            <line className="oop__grid" x1={x1} y1={ooY(v)} x2={x2} y2={ooY(v)} />
            <text className="oop__name" x={OOX.LABEL_X} y={ooY(v) + 3} textAnchor="end">
              {ooName(v)}
            </text>
          </g>
        ))}
        <line className="oop__now" x1={ooX(1)} y1={ooY(0)} x2={ooX(OO_T)} y2={ooY(OO_T - 1)} />
        <g className="oop__fresh">{uses.filter((u) => u.lag === 0).map((u) => dot(u.t, u.v))}</g>
        <g className="oop__off" data-hl="lag">
          {uses.filter((u) => u.lag !== 0).map((u) => dot(u.t, u.v))}
        </g>
        <line className="oop__axis" x1={x1} y1={OOX.AXIS_Y} x2={x2} y2={OOX.AXIS_Y} />
        <text className="oop__title" x={OOX.LABEL_X} y={OOX.AXIS_Y + 10} textAnchor="end">
          更新
        </text>
        {Array.from({ length: OO_T }, (_, i) => (
          <text key={i} className="oop__tick" x={ooX(i + 1)} y={OOX.AXIS_Y + 10} textAnchor="middle">
            {String(i + 1)}
          </text>
        ))}
      </Board>
      <div className="oop__read">
        <p className="oop__row">
          {'新采 '}
          <b data-v="sampled">{String(st.sampled)}</b>
          {` 批（${SAMPLED_NOTE[kind]}）`}
        </p>
        <p className="oop__row">
          {'一批数据最多用 '}
          <b data-v="reuse">{String(st.maxReuse)}</b>
          {' 次'}
        </p>
        <p className="oop__row" data-hl="lag">
          {st.maxLag === null ? '数据来自行为策略 ' : '数据最多落后 '}
          <b data-v="lag">{st.maxLag === null ? 'μ' : String(st.maxLag)}</b>
          {st.maxLag === null ? '，不是哪一版 θ' : ' 步'}
        </p>
      </div>
    </div>
  );
}
```

读数里有变量的那几段都写成一个模板字符串或放进自己的 `b`，`renderToStaticMarkup` 不会插 `<!-- -->`。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/on-off-policy.test.tsx`
Expected：`Tests  11 passed (11)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- OnOffPanel（on-off-policy 的「图示」：8 次更新各用了哪一版策略采的数据） ---------- */
/* 四个面板排成 2 × 2，手机上一个一列；差别看维度表，不画箭头 */
.cmp:has(.oop) .cmp__panels { grid-auto-flow: row; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-auto-columns: auto; gap: 8px; }
.cmp:has(.oop) .cmp__arrow { display: none; }
.oop .viz-svg { max-width: 380px; margin: 4px auto 6px; }
.viz-svg .oop__name, .viz-svg .oop__tick, .viz-svg .oop__title { font-size: 8px; fill: var(--text-2); }
.oop__grid { stroke: var(--border); stroke-width: 0.6; }
.oop__axis { stroke: var(--viz-muted); stroke-width: 0.8; }
/* 虚线是当前策略：点在它上方几行，数据就落后几步 */
.oop__now { stroke: var(--viz-muted); stroke-width: 1; stroke-dasharray: 3 2; }
/* 灰点是当前策略刚采的数据（四个面板一样），主色点是旧策略或 μ 采的 */
.oop__fresh circle { fill: var(--viz-muted); }
.viz-svg .oop__fresh circle { pointer-events: none; }
.oop__off circle { fill: var(--accent); }
/* 主色点外面一圈 3.5 宽的透明描边，是电脑和手机上指得中的命中区（点本身半径只有 3.6） */
.viz-svg .oop__off circle { stroke: transparent; stroke-width: 7; }
.oop__read { margin: 2px 0 0; font-size: 0.75rem; line-height: 1.7; }
.oop__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.oop__read b { color: var(--accent); }
.oop__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
@media (max-width: 600px) {
  .cmp:has(.oop) .cmp__panels { grid-template-columns: minmax(0, 1fr); }
}
```

四个面板排成 2 × 2（和 `lbp__` 一样），手机上一个一列。灰点用 `--viz-muted`（和 Compare 图例的 `muted` 色块一样），主色点用 `--accent`；点是实心的，接得到指针。没有新的文字和背景组合，`contrast.test.ts` 不用改。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/on-off-policy.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/9c-logs/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 5 条改 `src/lib/on-off-policy.ts`，第 6 到 9 条改 `src/components/viz/OnOffPanel.tsx`（第 8、9 条查哪组点是哪个，每条刚好挂一条测试）：
1. on-policy 用了还没采的数据：`if (kind === 'on') vs = [t - 1];` 改成 `if (kind === 'on') vs = [t];`：`5 failed`
2. PPO 换批的时机错了一步：`vs = [OO_EPOCHS * Math.floor((t - 1) / OO_EPOCHS)]` 改成 `vs = [OO_EPOCHS * Math.floor(t / OO_EPOCHS)]`：`5 failed`
3. 缓冲区多留了一批：`v = Math.max(0, t - OO_BUFFER)` 改成 `v = Math.max(0, t - 1 - OO_BUFFER)`：`5 failed`
4. 滞后的符号反了：`lag: v === OO_MU ? null : t - 1 - v` 改成 `lag: v === OO_MU ? null : v - (t - 1)`：`5 failed`
5. 把 μ 的数据集也算成新采的：`[...per.keys()].filter((v) => v !== OO_MU).length` 改成 `[...per.keys()].length`：`2 failed`
6. 当前策略的虚线画到了下一行：`y2={ooY(OO_T - 1)}` 改成 `y2={ooY(OO_T)}`：`1 failed`
7. 灰点和主色点分错了组：`uses.filter((u) => u.lag !== 0)` 改成 `uses.filter((u) => u.lag !== null)`：`1 failed`
8. 灰点画成了旧数据：`<g className="oop__fresh">{uses.filter((u) => u.lag === 0)` 改成 `<g className="oop__fresh">{uses.filter((u) => u.lag !== 0)`：`1 failed`
9. 点画在了当前策略的那一行：`cx={ooX(t)} cy={ooY(v)} r={OOX.R} />` 改成 `cx={ooX(t)} cy={ooY(t - 1)} r={OOX.R} />`：`1 failed`

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `OnOffPanel`（on-off-policy 的 Compare 面板，静态）：`<OnOffPanel kind="on|ppo|replay|offline" />`，横轴是第 1 到 8 次更新，纵轴是采数据的策略（最上面一行是行为策略 μ，下面是 θ₀ 到 θ₇，第 t 次更新之前的策略是 θ_{t−1}）；第 t 列、θ_v 行的点表示第 t 次更新用了 θ_v 采的数据，虚线是当前策略，点在虚线上方几行数据就落后几步。on-policy：每次更新前采一批、只用一次；PPO 多步：一批数据用 4 次（θ₀、θ₄ 各采一批），最多落后 3 步；经验回放：每次采一批放进只留最近 6 批的缓冲区，每次更新从缓冲区的全部数据抽样，一批最多用 6 次、最多落后 5 步；offline：8 次更新都只用 μ 事先采好的数据集。灰点是当前策略刚采的数据，主色点是旧策略或 μ 采的。读数是新采了几批、一批数据最多用几次、数据最多落后几步（offline 写数据来自 μ）。联动 key：`lag`（主色点、最后一行读数和维度表「数据从哪来」一列）。数据和几何在 `src/lib/on-off-policy.ts`；读数是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `oop__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  107 passed (107)`、`Tests  883 passed (883)`；pytest `662 passed`；`84 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`662 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1163 passed`、`11 skipped`（这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/on-off-policy.ts src/components/viz/OnOffPanel.tsx | command grep -wE "PG|IS|MC|ESS|NPG|TRPO|OOD|SAC|CQL|IQL|BC|MSE"`
Expected：没有输出。

- [ ] **Step 10: 提交**

```bash
git add src/lib/on-off-policy.ts src/components/viz/OnOffPanel.tsx tests/unit/on-off-policy.test.tsx src/styles/viz.css README.md
git commit -m "feat: OnOffPanel for on-off-policy (eight updates against the policy that collected the data each one uses, with the behaviour policy μ on top, θ₀ to θ₇ below and the current policy as a dashed diagonal: on-policy samples a batch before every update and uses it once, PPO with several epochs uses each batch for four updates and falls up to three updates behind, a replay buffer of the last six batches uses one batch up to six times and up to five updates old, and offline RL uses one dataset of μ for every update and never samples; grey dots are data the current policy just collected and accent dots older data or the dataset, with readouts of the batches sampled, the most uses of one batch and the largest lag)"
```

---

### Task 4: on-off-policy 知识点（NumPy 解法 + 页面 + E2E），rl-basics 模块的第八页；td-q-learning、actor-critic、rl-scaling、dpo-variants、importance-sampling 指过来

**推荐模型：** standard（内容照抄；五处已有页面的指向、四处 `related`、两个已有 spec 和 README 按原文替换）

**Files:**
- Create: `solutions/rl-basics/on_off_policy.py`、`solutions/rl-basics/test_on_off_policy.py`、`src/content/topics/rl-basics/on-off-policy.mdx`、`tests/e2e/on-off-policy.spec.ts`
- Modify: `src/content/topics/rl-basics/td-q-learning.mdx`（一句、`related`）、`src/content/topics/rl-basics/actor-critic.mdx`（一个括号，9b）、`src/content/topics/alignment-rl/rl-scaling.mdx`（一句、`related`）、`src/content/topics/alignment-rl/dpo-variants.mdx`（一句、`related`）、`src/content/topics/rl-basics/importance-sampling.mdx`（一句、`related`）、`tests/e2e/td-q-learning.spec.ts`（`related` 的个数和测试名）、`tests/e2e/importance-sampling.spec.ts`（`related` 的清单、指过来的页面和测试名）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 3 的 `OnOffPanel`（默认导出，`kind` 是 `on`、`ppo`、`replay`、`offline`）、联动 key `lag` 和 Task 3 Interfaces 里列的类名、`data-v`；Task 2 的页面标题「重要性采样：无偏、方差与截断」和 `importance-sampling.spec.ts` 里讲 `related` 的测试。
- Produces：
  - 页面 `rl-basics/on-off-policy`：标题「on-policy、off-policy 与 offline RL」，`order: 8`，5 道题 `onoff-define`（概念）、`onoff-ppo`（概念）、`onoff-compare`（对比）、`onoff-offline`（开放）、`onoff-code`（手撕）；`related: [importance-sampling, td-q-learning, rl-scaling, dpo-variants]`（Task 8 不改 `related`，只在正文加一句指向 maxent-rl）。
  - 维度表的三个联动 key：`lag`（「数据从哪来」一列，Task 3 的面板）、`target`（「重要性权重」一列）、`penalty`（「靠什么修正」一列）。
  - `on_off_policy.py`：`q_values(w)`（形状 `[2, 3]`）、`bellman_targets(w, data, gamma)`、`offline_q_learning(data, iters, gamma)`、`cql_penalty(w, data)`、`cql_penalty_grad(w, data)`、`cql_q_learning(data, alpha, iters, steps, lr, gamma)`、`greedy(w)`；区域外的 `GAMMA`、`X`、`R_TRUE`、`features(s, a)`、`PHI`（形状 `[2, 3, 7]`）、`dataset(actions)`（每条 `(s, a, r, s', done)`）、`true_return(policy)`。
  - `importance-sampling.spec.ts` 里讲 `related` 的测试名改成「seven pages point here, and td-q-learning, kl-estimators and on-off-policy are related both ways」，Task 6 还会改。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-basics/test_on_off_policy.py`：

```python
import numpy as np
import pytest

from on_off_policy import (
    GAMMA,
    PHI,
    R_TRUE,
    bellman_targets,
    cql_penalty,
    cql_penalty_grad,
    cql_q_learning,
    dataset,
    greedy,
    offline_q_learning,
    q_values,
    true_return,
)

# 真实的最优 Q*：s₁ 是最后一步，Q*(s₁, a) = r；s₀ 的 Q* = r + γ max r(s₁, ·)
Q_STAR = np.array([R_TRUE[0] + GAMMA * R_TRUE[1].max(), R_TRUE[1]])


def test_the_dataset_never_contains_a3():
    d = dataset()
    assert sorted({a for _, a, *_ in d}) == [0, 1]
    assert len(d) == 4
    assert [len(x) for x in d] == [5] * 4
    assert np.allclose(Q_STAR, [[0.45, 0.95, -0.55], [0.0, 0.5, -1.0]])


def test_the_target_is_r_plus_gamma_max_and_stops_at_the_end():
    w = np.zeros(7)
    w[5] = 3.0  # 只让 Q(s₁, a₃) = 3，数据里没有这个动作
    y = bellman_targets(w, dataset())
    # s₀ 的两条走到 s₁，max 挑中了外推的 a₃；s₁ 的两条结束，目标就是 r
    assert np.allclose(y, [0 + GAMMA * 3, 0, 0.5 + GAMMA * 3, 0.5])


def test_without_a_penalty_the_shared_feature_pushes_q_of_a3_up():
    w = offline_q_learning(dataset())
    q = q_values(w)
    # 收敛时共用特征的系数是 5/6：Q(s, a₃) = 2 × 5/6，真实值是 −1
    assert np.isclose(w[6], 5 / 6)
    assert np.allclose(q[:, 2], 5 / 3)
    assert q[1, 2] > q[1, 1]
    assert list(greedy(w)) == [1, 2]
    # 高估沿着 max 传回 s₀：Q(s₀, a₂) = 0.5 + 0.9 × 5/3 = 2，真实是 0.95
    assert np.isclose(q[0, 1], 2.0)
    assert np.isclose(true_return(greedy(w)), 0.5 + GAMMA * -1.0)
    assert true_return(greedy(w)) < true_return([1, 1])


def test_without_bootstrapping_the_extrapolation_alone_already_beats_the_data():
    # γ = 0：没有自举，只剩外推，Q(s, a₃) = 2/3 仍然高于数据里最好的 0.5
    q = q_values(offline_q_learning(dataset(), gamma=0.0))
    assert np.allclose(q[:, :2], R_TRUE[:, :2])
    assert np.allclose(q[:, 2], 2 / 3)


def test_the_penalty_gradient_matches_finite_differences():
    rng = np.random.default_rng(2026)
    for d in (dataset(), dataset((0, 1, 2))):
        w = rng.normal(size=7)
        g = cql_penalty_grad(w, d)
        eps = 1e-6
        num = np.array([(cql_penalty(w + eps * e, d) - cql_penalty(w - eps * e, d)) / (2 * eps) for e in np.eye(7)])
        assert np.allclose(g, num, atol=1e-6, rtol=0)


def test_the_penalty_has_no_gradient_when_the_data_covers_every_action_evenly_and_q_is_flat():
    assert np.allclose(cql_penalty_grad(np.zeros(7), dataset((0, 1, 2))), 0)
    # 只缺 a₃ 时，惩罚把 a₃ 往下压（梯度为正，下降一步就减小）
    g = cql_penalty_grad(np.zeros(7), dataset())
    assert g[2] > 0 and g[5] > 0
    assert g[0] < 0 and g[1] < 0


def test_with_the_penalty_q_of_a3_falls_below_the_actions_in_the_data():
    w = cql_q_learning(dataset())
    q = q_values(w)
    for s in range(2):
        assert q[s, 2] < min(q[s, 0], q[s, 1]) - 1
    assert list(greedy(w)) == [1, 1]
    # 选中的动作的 Q 不高于真实值（保守），也没有低得离谱
    assert np.all(q[:, 1] <= Q_STAR[:, 1])
    assert np.all(q[:, 1] > Q_STAR[:, 1] - 0.1)


def test_alpha_zero_is_the_same_fit_as_least_squares():
    w0 = offline_q_learning(dataset())
    w1 = cql_q_learning(dataset(), alpha=0.0)
    assert np.allclose(q_values(w1), q_values(w0), atol=1e-3, rtol=0)


@pytest.mark.parametrize("alpha", [0.1, 0.5])
def test_when_the_data_covers_every_action_both_pick_the_same_actions(alpha):
    full = dataset((0, 1, 2))
    w = offline_q_learning(full)
    assert np.allclose(q_values(w), Q_STAR)
    wc = cql_q_learning(full, alpha=alpha)
    assert list(greedy(w)) == list(greedy(wc)) == [1, 1]
    # 惩罚以后选中的动作的值不高于不加惩罚的
    assert np.all(q_values(wc).max(axis=1) <= q_values(w).max(axis=1) + 1e-12)


def test_the_features():
    assert PHI.shape == (2, 3, 7)
    assert np.allclose(PHI[:, :, 6], [[0, 1, 2], [0, 1, 2]])
    assert np.allclose(PHI[:, :, :6].sum(axis=(0, 1)), 1)
```

例子：2 个状态、3 个动作，$s_0$ 选一个动作走到 $s_1$，$s_1$ 选一个动作结束；两个状态上 3 个动作的真实 reward 都是 0、0.5、−1，数据里只有前两个动作。特征是每个 $(s, a)$ 一个独热的分量，加上 3 个动作共用的 $x_a = 0, 1, 2$。数据里没有 $a_3$，它独有的那一维没有数据去拟合，最小二乘取最小范数解时是 0，$Q(s, a_3)$ 只剩共用的那一维：$2w_6$。不加惩罚时 fitted Q iteration 收敛到 $w_6 = 5/6$（按这份代码算的，测试里查），$Q(s, a_3) = 5/3$；$\gamma = 0$ 时 $w_6 = 1/3$、$Q(s, a_3) = 2/3$。全是确定的线性代数，没有随机数；有限差分那一条用 `np.random.default_rng(2026)` 取一个点，只查两种梯度一致。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-basics/test_on_off_policy.py`
Expected：`ModuleNotFoundError: No module named 'on_off_policy'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-basics/on_off_policy.py`：

```python
import numpy as np

GAMMA = 0.9
X = np.array([0.0, 1.0, 2.0])  # 3 个动作共用的一个特征 x_a（比如回答的长度）
R_TRUE = np.array([[0.0, 0.5, -1.0], [0.0, 0.5, -1.0]])  # 真实的 reward；a₃ 不在数据里


def features(s, a):
    """φ(s, a)：每个 (s, a) 一个独热的分量（6 维），加上所有动作共用的 x_a（第 7 维）。"""
    phi = np.zeros(7)
    phi[3 * s + a] = 1.0
    phi[6] = X[a]
    return phi


PHI = np.array([[features(s, a) for a in range(3)] for s in range(2)])  # 形状 [2, 3, 7]


def dataset(actions=(0, 1)):
    """s₀ 选一个动作到 s₁，s₁ 选一个动作结束；每个 (s, a) 一条 (s, a, r, s', done)。"""
    data = []
    for a in actions:
        data.append((0, a, R_TRUE[0, a], 1, False))
        data.append((1, a, R_TRUE[1, a], 1, True))
    return data


# @region:main
def q_values(w):
    # 线性的 Q：每个状态 3 个动作，形状 [2, 3]
    return PHI @ w


def bellman_targets(w, data, gamma=GAMMA):
    # @step:1 目标 r + γ max_a' Q(s', a')：一步的目标不需要重要性权重
    # ⚠️ max 也会挑到数据里没有的动作，它的 Q 只是外推出来的
    q = q_values(w)
    y = [r + (0.0 if done else gamma * q[s2].max()) for _, _, r, s2, done in data]  # @hl:target
    return np.array(y)


def offline_q_learning(data, iters=50, gamma=GAMMA):
    # @step:2 只用固定的数据：每轮先算目标，再用最小二乘拟合（最小范数解）
    A = np.array([PHI[s, a] for s, a, *_ in data])
    w = np.zeros(PHI.shape[-1])
    for _ in range(iters):
        y = bellman_targets(w, data, gamma)
        w = np.linalg.lstsq(A, y, rcond=None)[0]
    return w


def cql_penalty(w, data):
    # @step:3 保守惩罚 Σ_i [log Σ_a exp Q(s_i, a) − Q(s_i, a_i)]：压低所有动作，再抬回数据里的
    q = q_values(w)
    return sum(np.log(np.sum(np.exp(q[s]))) - q[s, a] for s, a, *_ in data)


def cql_penalty_grad(w, data):
    g = np.zeros_like(w)
    for s, a, *_ in data:
        q = PHI[s] @ w
        p = np.exp(q - q.max())
        p = p / p.sum()
        g += p @ PHI[s] - PHI[s, a]  # @hl:penalty
    return g


def cql_q_learning(data, alpha=0.1, iters=50, steps=200, lr=0.1, gamma=GAMMA):
    # @step:4 目标照旧，拟合时加上 α 倍的惩罚，用梯度下降解
    # 💡 数据里没有的动作只受惩罚，它的 Q 被一直往下压
    A = np.array([PHI[s, a] for s, a, *_ in data])
    w = np.zeros(PHI.shape[-1])
    for _ in range(iters):
        y = bellman_targets(w, data, gamma)
        for _ in range(steps):
            w = w - lr * (A.T @ (A @ w - y) + alpha * cql_penalty_grad(w, data))
    return w


def greedy(w):
    # @step:5 每个状态 Q 最大的动作
    return q_values(w).argmax(axis=1)
# @endregion


def true_return(policy, gamma=GAMMA):
    """按真实的 reward 算一个确定性策略从 s₀ 出发的回报。"""
    return R_TRUE[0, policy[0]] + gamma * R_TRUE[1, policy[1]]
```

`# @region:main` 里是页面上展示的七个函数；例子的特征、reward、数据集和按真实 reward 算回报的函数在区域外面。`# @hl:target` 在 `bellman_targets` 里算目标的那一行，`# @hl:penalty` 在 `cql_penalty_grad` 里累加梯度的一行，和维度表的两列联动。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-basics/test_on_off_policy.py`
Expected：`11 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-basics/test_on_off_policy.py`（在仓库根目录跑，CI 版本的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`11 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/rl-basics/test_on_off_policy.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/rl-basics/on_off_policy.py .superpowers/sdd/9c-logs/on_off_policy.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. 目标里的 max 换成平均：`gamma * q[s2].max()) for` 改成 `gamma * q[s2].mean()) for`：`5 failed`
2. 最后一步也往后自举：`(0.0 if done else gamma * q[s2].max())` 改成 `gamma * q[s2].max()`：`5 failed`
3. 惩罚的符号反了：`g += p @ PHI[s] - PHI[s, a]` 改成 `g += PHI[s, a] - p @ PHI[s]`：`5 failed`
4. 惩罚只压低、不把数据里的动作抬回来：`g += p @ PHI[s] - PHI[s, a]` 改成 `g += p @ PHI[s]`：`3 failed`
5. softmax 忘了归一化：`p = p / p.sum()` 改成 `p = p * 1.0`：`3 failed`
6. 惩罚没乘 α：`alpha * cql_penalty_grad(w, data)` 改成 `cql_penalty_grad(w, data)`：`2 failed`
7. 去掉动作共用的特征：`phi[6] = X[a]` 改成 `phi[6] = 0.0`：`3 failed`
8. 贪心选了最小的：`return q_values(w).argmax(axis=1)` 改成 `return q_values(w).argmin(axis=1)`：`4 failed`

第 1 条是把 Q-learning 写成了按均匀策略评估（一种 SARSA 式的期望），第 4 条是只有 log-sum-exp、没有数据项的惩罚，第 7 条去掉共用特征以后外推就没有了，正是本页要讲的那个现象不再出现。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/on-off-policy.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/on-off-policy/';
const TITLE = '「on-policy、off-policy 与 offline RL」那一页';
const CODE = 'figure.ac';
const NAMES = ['on-policy', 'PPO 多步', '经验回放', 'offline'];
const LINES = {
  target: 'y = [r + (0.0 if done else gamma * q[s2].max()) for _, _, r, s2, done in data]',
  penalty: 'g += p @ PHI[s] - PHI[s, a]',
} as const;
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

/**
 * D43：按实际渲染的字宽量（viewBox 宽 300）。行名右对齐在 x = 40，左边留 1.5；刻度的数居中在刻度上，相邻刻度隔 30，每个数不超过 26；
 * 两个标题左边不小于 1；横轴左边的「更新」右边不超过第 1 列的点左边（x = 62 − 3.6）。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    return [...root.querySelectorAll('.oop__name, .oop__tick, .oop__title')].map((t) => ({ label: t.textContent ?? '', cls: t.getAttribute('class'), x0: box(t).x, x1: box(t).x + box(t).width }));
  });
  expect(m.length).toBe(4 * (9 + 8 + 2));
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1.5);
    if (x.cls === 'oop__name') expect(x.x1, `"${x.label}"`).toBeLessThanOrEqual(40.5);
    if (x.cls === 'oop__tick') expect(x.x1 - x.x0, `"${x.label}"`).toBeLessThanOrEqual(26);
    if (x.cls === 'oop__title' && x.label === '更新') expect(x.x1, x.label).toBeLessThanOrEqual(62 - 3.6);
    if (x.cls === 'oop__title') expect(x.x1, x.label).toBeLessThanOrEqual(298.5);
  }
}

test('the four panels: which policy collected the data of every update, and how many batches, reuses and steps of lag', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(NAMES);
  for (const [name, fresh, off, sampled, reuse, lag] of [
    ['on-policy', 8, 0, '8', '1', '0'],
    ['PPO 多步', 2, 6, '2', '4', '3'],
    ['经验回放', 8, 25, '8', '6', '5'],
    ['offline', 0, 8, '0', '8', 'μ'],
  ] as const) {
    const p = panel(page, name);
    await expect(p.locator('.oop__fresh circle'), name).toHaveCount(fresh);
    await expect(p.locator('.oop__off circle'), name).toHaveCount(off);
    await expect(p.locator('.oop__name'), name).toHaveText(['μ', 'θ₀', 'θ₁', 'θ₂', 'θ₃', 'θ₄', 'θ₅', 'θ₆', 'θ₇']);
    await expect(p.locator('.oop__tick'), name).toHaveText(['1', '2', '3', '4', '5', '6', '7', '8']);
    await expect(p.locator('[data-v="sampled"]'), name).toHaveText(sampled);
    await expect(p.locator('[data-v="reuse"]'), name).toHaveText(reuse);
    await expect(p.locator('[data-v="lag"]'), name).toHaveText(lag);
  }
  // PPO：θ₀ 的数据用于第 1 到 4 次更新，第 4 次落后 3 步；offline 的点都在 μ 那一行
  await expect(panel(page, 'PPO 多步').locator('svg')).toHaveAttribute('aria-label', /θ₀ 采的一批数据用于第 1 到 4 次更新.*数据最多落后 3 步/);
  await expect(panel(page, 'offline').locator('.oop__row').last()).toHaveText('数据来自行为策略 μ，不是哪一版 θ');
  const ys = await panel(page, 'offline').locator('.oop__off circle').evaluateAll((cs) => [...new Set(cs.map((c) => c.getAttribute('cy')))]);
  expect(ys).toEqual(['22']);
  await expect(page.locator('figure.cmp thead th')).toHaveText(['设置', '数据从哪来', '重要性权重', '靠什么修正', 'LLM 里的例子', '典型的失败']);
  await expect(page.locator('figure.cmp tbody th')).toHaveText(NAMES);
});

/** 对准主色点外面的透明描边：圆心往下 1.5 个半径，在点外面，还在 3.5 宽的命中圈里 */
async function pointAtRing(page: Page, dot: Locator, mobile: boolean) {
  await dot.evaluate((el) => el.scrollIntoView({ block: 'center' }));
  const xy = await dot.evaluate((el) => {
    const c = el as SVGCircleElement;
    const x = c.cx.baseVal.value;
    const y = c.cy.baseVal.value + 1.5 * c.r.baseVal.value;
    const m = c.getScreenCTM()!;
    return { x: m.a * x + m.c * y + m.e, y: m.b * x + m.d * y + m.f };
  });
  expect(await page.evaluate(({ x, y }) => document.elementFromPoint(x, y)?.parentElement?.getAttribute('class'), xy)).toBe('oop__off');
  if (mobile) await page.touchscreen.tap(xy.x, xy.y);
  else await page.mouse.move(xy.x, xy.y);
}

test('pointing at an old batch or the lag readout lights every panel, the lag readouts and the data column', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  for (const go of [
    () => pointAtRing(page, panel(page, 'PPO 多步').locator('.oop__off circle').last(), mobile),
    () => point(panel(page, 'offline').locator('.oop__row[data-hl="lag"]'), mobile),
  ]) {
    await page.goto(URL);
    await go();
    // 四个面板的主色点各一组、四行「数据最多落后」、维度表「数据从哪来」一列（表头和四格）；代码里没有这一行
    await expect(page.locator('.oop__off[data-hl-on]')).toHaveCount(4);
    await expect(page.locator('.oop__row[data-hl-on]')).toHaveCount(4);
    await expect(page.locator('figure.cmp .cmp__table [data-hl-on]')).toHaveCount(5);
    await expect(page.locator(`${CODE} .ac__ln[data-hl-on]`)).toHaveCount(0);
    await expect(page.locator('[data-hl-on]')).toHaveCount(13);
  }
});

test('each linked line of the code lights its column of the table', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  await page.goto(URL);
  const code = page.locator(CODE);
  for (const [key, column] of [
    ['target', '重要性权重'],
    ['penalty', '靠什么修正'],
  ] as const) {
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    // 代码一行、维度表的表头和四格
    await expect(page.locator('figure.cmp thead th[data-hl-on]'), key).toHaveText(column);
    await expect(page.locator('figure.cmp .cmp__table [data-hl-on]'), key).toHaveCount(5);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(6);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/on_off_policy.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def q_values(w):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 q_values
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(2);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of ['重要性采样：无偏、方差与截断', 'PPO 细节：clip、GAE 与 value model', 'RL scaling：ProRL 与 ScaleRL', '训推不一致与修正', 'DPO 变体：IPO / KTO / SimPO']) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('the old batches keep the accent and the fresh ones the muted grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const muted = await tokenColor(page, '--viz-muted');
  for (const name of NAMES.slice(1)) expect(await style(panel(page, name).locator('.oop__off circle').first(), 'fill'), name).toBe(accent);
  for (const name of NAMES.slice(0, 3)) expect(await style(panel(page, name).locator('.oop__fresh circle').first(), 'fill'), name).toBe(muted);
  for (const name of NAMES) {
    expect(await style(panel(page, name).locator('[data-v="lag"]'), 'color'), name).toBe(accent);
    expect(await style(panel(page, name).locator('.oop__now'), 'stroke'), name).toBe(muted);
    expect(await style(panel(page, name).locator('.oop__name').first(), 'fill'), name).toBe(await tokenColor(page, '--text-2'));
  }
});

test('the panels sit two by two on desktop and stack on mobile, with no arrows, and the labels fit', async ({ page }, info) => {
  await page.goto(URL);
  const [a, b, c, d] = await Promise.all(NAMES.map(async (n) => (await panel(page, n).locator('.cmp__panel').boundingBox())!));
  if (info.project.name === 'mobile') {
    expect(b.y).toBeGreaterThan(a.y + a.height - 1);
    expect(c.y).toBeGreaterThan(b.y + b.height - 1);
    expect(d.y).toBeGreaterThan(c.y + c.height - 1);
  } else {
    expect(Math.abs(b.y - a.y)).toBeLessThan(1);
    expect(Math.abs(d.y - c.y)).toBeLessThan(1);
    expect(c.y).toBeGreaterThan(a.y + a.height - 1);
    expect(Math.abs(c.x - a.x)).toBeLessThan(1);
  }
  for (const box of [b, c, d]) expect(Math.abs(box.width - a.width)).toBeLessThan(1);
  for (const arrow of await page.locator('figure.cmp .cmp__arrow').all()) await expect(arrow).toBeHidden();
  for (const [name, box] of NAMES.map((n, i) => [n, [a, b, c, d][i]] as const)) {
    const svg = (await panel(page, name).locator('.viz-svg').boundingBox())!;
    expect(svg.x, name).toBeGreaterThanOrEqual(box.x - 0.5);
    expect(svg.x + svg.width, name).toBeLessThanOrEqual(box.x + box.width + 0.5);
  }
  await expectLabelsFit(page.locator('figure.cmp'));
  await expectFiguresFit(page);
});

test('td-q-learning, actor-critic, rl-scaling, dpo-variants and importance-sampling point here, and four of them are related both ways', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const others = ['rl-basics/importance-sampling', 'rl-basics/td-q-learning', 'alignment-rl/rl-scaling', 'alignment-rl/dpo-variants'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) {
    await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="rl-basics/on-off-policy/"]'), other).toHaveCount(1);
    await expect(page.locator('.article'), other).toContainText(TITLE);
    await page.goto(URL);
  }
  await page.goto('rl-basics/actor-critic/');
  await expect(page.locator('.article')).toContainText(TITLE);
});

test('the rl-basics module lists on-off-policy eighth, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 8)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage', 'actor-critic', 'importance-sampling', 'on-off-policy']);
  await expect(page.locator('article[data-topic="on-off-policy"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 3 的结构数：悬停 `lag` 时，四个面板的 `g.oop__off` 各一个（on-policy 的那一组是空的，也算）、四行读数、维度表的表头和四格，一共 13；悬停代码的一行时，代码一行加上维度表的表头和四格，一共 6。手机上点同一个 key 第二次会取消高亮，所以两个目标之间重新打开页面。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改别的页面之前跑（`related` 指向还不存在的页面时，构建会失败）。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/on-off-policy.spec.ts`
Expected：`84 page(s) built`；`16 failed`（页面还不存在）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-basics/on-off-policy.mdx`：

```mdx
---
title: on-policy、off-policy 与 offline RL
module: rl-basics
order: 8
summary: 'on-policy 的方法评估或改进的就是采样用的那个策略；off-policy 的方法用别的策略采的数据，评估或改进另一个策略；offline RL 只有一份事先采好的数据，不能再和环境交互。判断看两件事，更新用的样本是哪个策略采的，目标函数又是对哪个策略取期望。一步的 Q-learning 目标评估贪心策略，和采样的策略无关，用旧数据也不乘重要性权重；策略梯度的期望对当前策略取，换了数据就要乘比值。PPO 在同一批数据上更新几步是轻微的 off-policy，经验回放混着很多个旧策略的数据；offline 时数据里没有的动作的 Q 只能外推，常常偏高，又没法靠采样纠正'
keyPoints:
  - 'Sutton & Barto 第 2 版 §5.4 的定义：on-policy 的方法评估或改进做决策用的那个策略，off-policy 的方法评估或改进的策略和生成数据的策略不同。SARSA 和策略梯度的期望都对当前策略取；Q-learning 一步的目标 $r + \gamma\max_b Q(s_{t+1}, b)$ 评估贪心策略，和行为策略 $\mu$ 无关，所以 DQN 用回放的旧数据也不乘重要性权重（1312.5602 §4）'
  - 'PPO 采样的那一刻是 on-policy，同一批数据上的第二步更新起就是 off-policy：比值 $\rho_t = \pi_\theta/\pi_{\theta_\text{old}}$ 就是重要性权重，行为策略是 $\pi_{\theta_\text{old}}$，clip 限制它偏离多远。异步训练时采样的策略落后几步，训推不一致让同一份权重在两个引擎上的概率也不一样，都是轻微的 off-policy'
  - '经验回放让一批数据被用很多次，样本效率高，代价是数据来自很多个旧策略。函数逼近、自举和 off-policy 训练同时出现时可能发散（Sutton & Barto 第 2 版 §11.3）'
  - 'offline RL 只有一份固定的数据集，不能再采样（2005.01643 §2.2）。Q-learning 的 max 会挑中数据里没有的动作，它的 Q 只是外推出来的，常常偏高，又没法靠和环境交互纠正，这叫外推误差（1812.02900）。`CQL`（2006.04779）压低所有动作的 Q、再抬回数据里的，学一个保守的 Q；`IQL`（2110.06169）只在数据里的动作上做 expectile 回归，从不查询数据外的动作'
  - 'LLM 里 SFT 是行为克隆，DPO 在固定的偏好数据上训练，都是 offline 的；在线、迭代的 DPO 每一轮用当前策略重新生成、重新标注（2312.11456）。LLM 的 RL 多数接近 on-policy，一批回答只用一两次、异步时只容忍落后几步：旧回答很快过时，复用它们要乘一长串 token 的比值；ReVal（2603.23355）是反方向的尝试，value-based、用回放缓冲区'
stats:
  - { value: "4 次", label: "本页的图里 PPO 一批数据更新的次数（几个 epoch 加 mini-batch，示意），第 4 次更新时数据已经落后 3 步" }
  - { value: "5/3", label: "本页「手撕」一节的例子里，数据里没有 a₃ 时不加惩罚学到的 Q(s₁, a₃)，真实值是 −1；贪心策略选了它，从 s₀ 出发的真实回报从 0.95 降到 −0.4（示意）" }
  - { value: "+2.7 个百分点", label: "ReVal 在 DeepSeek-R1-Distill-1.5B 上 AIME 2024 的 avg@16 比 GRPO 高的点数，GPQA 高 4.5 个百分点（2603.23355，value-based、用回放缓冲区）" }
questions:
  - id: onoff-define
    type: 概念
    q: on-policy 和 off-policy 怎么区分？为什么一步的 Q-learning 用旧数据不需要重要性权重，策略梯度却需要？SARSA 呢？
    a: |
      **定义。** Sutton & Barto 第 2 版 §5.4 的说法：on-policy 的方法评估或改进做决策用的那个策略，off-policy 的方法评估或改进的策略，和生成数据的策略不同。要学的叫目标策略 $\pi$，采样用的叫行为策略 $\mu$（书里写作 $b$）。判断时看两件事：更新用的样本是哪个策略采的，目标函数是对哪个策略取期望。两者一样就是 on-policy。§5.5 还说，off-policy 是更一般的情形，目标策略和行为策略相同时就是 on-policy；代价是方差往往更大、收敛更慢。

      **Q-learning。** 一步的目标 $r_t + \gamma\max_b Q(s_{t+1}, b)$ 是 Bellman 最优方程的一次采样。$(s_t, a_t)$ 是谁选的不要紧，期望只对环境的转移取，和 $\mu$ 无关，所以学到的是贪心策略的 $Q$，样本不用乘比值。DQN 的论文（1312.5602 §4）说，用经验回放就必须 off-policy 地学，因为当前的参数和生成样本的参数不同，这正是选 Q-learning 的原因。

      **SARSA 和策略梯度。** SARSA 的目标 $r_t + \gamma Q(s_{t+1}, a_{t+1})$ 里的 $a_{t+1}$ 是行为策略真正选的，学到的是行为策略自己的 $Q$，是 on-policy 的。策略梯度 $\nabla J = \mathbb E_{\tau\sim\pi_\theta}[\sum_t \nabla\log\pi_\theta(a_t|s_t)\,\hat A_t]$ 的期望对当前策略取，数据换成 $\mu$ 采的，就要乘比值 $\pi_\theta/\mu$ 改回来。

      **只对一步成立。** $n$ 步的 Q-learning 目标里有行为策略选出的后续动作，又要乘比值或者把迹截断，见「重要性采样：无偏、方差与截断」那一页。
  - id: onoff-ppo
    type: 概念
    q: PPO 在同一批数据上更新几个 epoch，算 on-policy 还是 off-policy？比值的行为策略是谁？异步训练和训推不一致又怎样？LLM 的 RL 为什么多是 on-policy 的？
    a: |
      **PPO。** 采样的那一刻 $\pi_\theta = \pi_{\theta_\text{old}}$，第一次更新是 on-policy 的。从同一批数据的第二次更新起，参数已经变了，数据就是旧策略 $\pi_{\theta_\text{old}}$ 采的，是轻微的 off-policy。概率比 $\rho_t = \pi_\theta(a_t|s_t)/\pi_{\theta_\text{old}}(a_t|s_t)$ 就是重要性权重，行为策略是 $\pi_{\theta_\text{old}}$；clip 让比值超出 $[1-\varepsilon, 1+\varepsilon]$ 以后不再往同一个方向推，限制策略离开采样的策略多远（见「PPO 细节：clip、GAE 与 value model」那一页）。本页的图里一批数据用 4 次，第 4 次更新时数据已经落后 3 步。

      **只修正了一部分。** $\rho_t$ 只修正当前这一步的动作，前面的状态分布仍然是旧策略的，所以 PPO 的目标是一个代理目标，策略离采样的策略近时才准。GRPO 每批只更新一次时，比值恒为 1，就是 on-policy 的。

      **异步和训推不一致。** 异步训练时，生成端还在用落后几步的权重采样，数据比 trainer 的策略旧，和 PPO 多步更新是同一类问题，见「RL scaling：ProRL 与 ScaleRL」那一页里 PipelineRL 的异步设置。训推不一致更隐蔽，同一份权重在推理引擎和训练引擎上算出的概率也不一样，真正的行为策略是推理引擎的 $\mu$，名义上 on-policy 的训练也要乘 $\pi/\mu$，见「训推不一致与修正」那一页。

      **为什么 LLM 的 RL 多是 on-policy 的。** 这是一个推断，不是哪篇论文的结论。生成往往是 RL 训练里最花时间的一步，旧回答却很快过时。策略每更新一步，旧回答的比值就离 1 更远，而一条回答的比值是几千个 token 连乘，方差随长度指数增长（见「重要性采样：无偏、方差与截断」那一页）。所以常见的做法是一批回答只用一两次，异步时只容忍落后几步。反方向的尝试有 ReVal（2603.23355），value-based、用回放缓冲区复用过去的轨迹，在 `DeepSeek-R1-Distill-1.5B` 上 AIME 2024 的 avg@16 比 GRPO 高 2.7 个百分点、GPQA 高 4.5 个百分点。
  - id: onoff-compare
    type: 对比
    q: 对照本页「图示」一节，on-policy、PPO 多步更新、经验回放和 offline 四种设置的数据各从哪来？要不要重要性权重，靠什么修正？LLM 里的例子和典型的失败各是什么？
    a: |
      **on-policy。** 每次更新前用当前策略采一批，用一次就丢，数据不落后。不需要重要性权重，也不用修正。LLM 里每批只更新一次的 GRPO 就是这样。代价是每批样本只用一次，样本效率低。

      **PPO 多步更新。** 一批数据用 4 次（图里），数据最多落后 3 步，来自几步以前的策略 $\pi_{\theta_\text{old}}$。比值 $\rho_t$ 就是重要性权重，靠 clip 或 KL 惩罚限制策略走多远；异步训练落后几步也是这一类。更新的次数多了，比值越出 clip 的范围，被 clip 的 token 不再贡献梯度，代理目标也越来越不准。

      **经验回放。** 缓冲区里混着很多个旧策略的数据（图里最多落后 5 步，真实的缓冲区大得多）。一步的 Q 目标用 max，不需要重要性权重；多步的目标要乘比值或截断迹（Retrace、V-trace，见「重要性采样：无偏、方差与截断」那一页）。例子是 DQN、`SAC`（1801.01290）和 LLM 里的 ReVal。函数逼近、自举和 off-policy 三者都占，可能发散。

      **offline。** 只有行为策略 $\mu$ 事先采好的数据集，训练中一批也不采。$\mu$ 常常不知道（例如人写的数据），比值算不出来，即使知道，数据外的动作上它也没有定义。靠悲观（`CQL` 压低数据外动作的 Q）或者只在数据内回归（`IQL`）。LLM 里 SFT（行为克隆）、DPO（固定的偏好对）、`ILQL`（2206.11871）都是 offline 的。典型的失败是外推误差，见本页「面试追问」一节的开放题。

      **一条线。** 按图里四个面板的顺序，数据越用越多、也越来越旧，样本效率变高，修正越来越难：on-policy 不用修正，PPO 靠比值和 clip，回放靠 max 目标或截断的迹，offline 只能靠保守。
  - id: onoff-offline
    type: 开放
    q: offline RL 的外推误差是什么？`CQL` 和 `IQL` 各怎样处理？DPO 为什么算 offline 的，在线、迭代的 DPO 补上了什么？
    a: |
      **外推误差。** Q-learning 的目标 $r + \gamma\max_b Q(s', b)$ 在每个 $s'$ 上对所有动作取 max。数据里没有的动作，$Q$ 只是函数逼近外推出来的，误差没有数据去纠正；max 偏偏会挑中被高估的那个，高估再通过自举传回前面的状态。Fujimoto 等（1812.02900）把这叫作外推误差：数据外的状态动作对被错误地估成不现实的值，原因是数据的分布和当前策略访问的分布不一致。Levine 等的教程（2005.01643）说分布偏移是 offline RL 的核心难题之一：在线时策略去试一下就能纠正，offline 时不能，误差随迭代累积。本页「手撕」一节的例子里，3 个动作共用一个特征，数据里没有 $a_3$，$Q(s_1, a_3)$ 被外推成 5/3（真实是 −1），贪心策略选了它。

      **`CQL`。** 在 Bellman 误差之外加一项 $\alpha\,\mathbb E_{s\sim D}\big[\log\sum_a e^{Q(s, a)} - \mathbb E_{a\sim\hat\mu}Q(s, a)\big]$（2006.04779 的式 4，$\hat\mu$ 是数据里的动作的经验分布）：前一半压低所有动作，尤其是 Q 大的，后一半抬回数据里的动作，结果是数据外的动作被压下去。论文的定理 3.2 说，表格型、$\alpha$ 足够大时，学到的 $Q$ 按策略取平均得到的 $V$ 是策略真实价值的下界，逐点的 $Q$ 不一定是。代价是保守：数据里的动作之间的差距也会被压，$\alpha$ 要调。

      **`IQL`。** 摘要说它从不需要评估数据外的动作：$V(s)$ 用不对称的平方损失对数据里的动作的 $Q$ 取上 expectile，逼近数据里最好的那个动作，$Q$ 的目标用 $r + \gamma V(s')$ 而不是 max，策略用优势加权的行为克隆提取。因为只在数据内做回归，就没有 max 挑中外推值的问题；代价是每个状态上只在数据里出现过的动作中挑，数据里没有的好动作学不到。摘要说靠函数逼近的泛化，学到的策略仍能明显超过数据里最好的行为。

      **DPO。** 只在一份固定的偏好数据上训练，数据往往是别的模型生成的，和当前策略的分布不一致，模型也得不到自己的回答上的反馈，所以是 offline 的。2312.11456 把 RLHF 写成带 reverse KL 正则的上下文赌博机，分析离线、在线和混合三种设置，提出在线的迭代 DPO：每一轮用当前策略生成回答、重新标注偏好、再训练。这补上的就是 on-policy 的数据，见「DPO 变体：IPO / KTO / SimPO」那一页。SFT 是最简单的 offline 方法，就是行为克隆；拒绝采样微调先用 verifier 过滤，再做行为克隆。

      **追问：只有参考策略采的数据，够不够？** 2611.17603（1 位作者，只看了摘要）研究 offline 的 KL 正则 RL：数据就是参考策略采的时候，它对最优策略的覆盖可以用一个幂律来界，指数随视野长度与 KL 系数之比 $H/\beta$ 增长；很多动作很少出现、KL 系数又小时，直接用数据估计再求解的做法会失败，悲观的估计不会。
  - id: onoff-code
    type: 手撕
    q: 用 NumPy 在一个 2 个状态、3 个动作的小数据集上写 offline 的 Q-learning（线性特征、fitted Q iteration），再加上 `CQL` 式的保守惩罚。数据里从不出现第 3 个动作时，两者学到的 $Q$ 和贪心策略各是什么？怎么测？
    a: |
      代码见本页「手撕」一节。要点：

      - **目标** `bellman_targets`：$r + \gamma\max_b Q(s', b)$，最后一步不自举。max 会看所有动作，包括数据里没有的。
      - **offline 的 Q-learning** `offline_q_learning`：每轮先用当前的 $Q$ 算目标，再在数据上做最小二乘（最小范数解）。
      - **保守惩罚** `cql_penalty`：$\sum_i[\log\sum_a e^{Q(s_i, a)} - Q(s_i, a_i)]$。梯度是 softmax 下特征的期望减去数据里那个动作的特征，`cql_q_learning` 在拟合时加上 $\alpha$ 倍的惩罚，用梯度下降解。
      - **特征。** 每个 $(s, a)$ 一个独热的分量，加上 3 个动作共用的 $x_a = 0, 1, 2$（比如回答的长度）。数据里没有 $a_3$，它独有的那一维没人拟合，$Q(s, a_3)$ 只靠共用的那一维外推。

      测试要查的：
      - 不加惩罚时共用特征的系数收敛到 5/6，$Q(s, a_3) = 5/3$，高于数据里的 0.5，$s_1$ 上贪心选了 $a_3$；高估沿 max 传回 $s_0$，$Q(s_0, a_2) = 2$（真实是 0.95），贪心策略的真实回报是 −0.4。
      - $\gamma = 0$ 时没有自举，只剩外推，$Q(s, a_3) = 2/3$ 仍然高于 0.5。
      - 惩罚的梯度和有限差分一致；数据均匀覆盖所有动作、$Q$ 处处相等时梯度为 0。
      - 加惩罚（$\alpha = 0.1$）以后 $Q(s, a_3)$ 降到数据里的两个动作以下，贪心选 $a_2$，选中的动作的 $Q$ 不高于真实值、差得不到 0.1；$\alpha = 0$ 时和最小二乘的结果一样。
      - 数据覆盖全部动作时，不加惩罚的结果就是真实的 $Q^*$，两种方法选的动作一样。
related: [importance-sampling, td-q-learning, rl-scaling, dpo-variants]
papers:
  - { title: "Reinforcement Learning: An Introduction (2nd edition)", url: "http://incompleteideas.net/book/the-book-2nd.html", year: 2018 }
  - { title: "Playing Atari with Deep Reinforcement Learning", arxiv: "1312.5602", year: 2013 }
  - { title: "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor", arxiv: "1801.01290", year: 2018 }
  - { title: "Off-Policy Deep Reinforcement Learning without Exploration", arxiv: "1812.02900", year: 2018 }
  - { title: "Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems", arxiv: "2005.01643", year: 2020 }
  - { title: "Conservative Q-Learning for Offline Reinforcement Learning", arxiv: "2006.04779", year: 2020 }
  - { title: "Offline Reinforcement Learning with Implicit Q-Learning", arxiv: "2110.06169", year: 2021 }
  - { title: "Offline RL for Natural Language Generation with Implicit Language Q Learning", arxiv: "2206.11871", year: 2022 }
  - { title: "Iterative Preference Learning from Human Feedback: Bridging Theory and Practice for RLHF under KL-Constraint", arxiv: "2312.11456", year: 2023 }
  - { title: "Off-Policy Value-Based Reinforcement Learning for Large Language Models", arxiv: "2603.23355", year: 2026 }
  - { title: "Offline KL-Regularized Reinforcement Learning with Stochastic Transitions", arxiv: "2611.17603", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import Compare from '@/components/compare/Compare.astro';
import ComparePanel from '@/components/compare/ComparePanel.astro';
import OnOffPanel from '@/components/viz/OnOffPanel';

## 直觉

强化学习的目标是某个策略下的期望，最直接的估计是用这个策略自己去采样。可是采样贵：一批数据只用一次就丢掉，样本效率很低。想反复用数据，数据就不再是当前策略采的了。

所以要分清两个策略：要学的目标策略 $\pi$，和真正采数据的行为策略 $\mu$。两者一样是 on-policy；不一样是 off-policy，要么像 Q-learning 那样让目标本身和 $\mu$ 无关，要么乘重要性权重改回来。最极端的情形是 offline RL：手里只有一份事先采好的数据，再也不能去试新的动作。

数据越用越多、越来越旧，样本效率越高，修正也越难。PPO 的多步更新、异步训练、经验回放、只用固定数据的 DPO，都落在这条线的不同位置上。

<mark>判断 on 还是 off，看更新用的样本是哪个策略采的、目标函数对哪个策略取期望。Q-learning 一步的目标和行为策略无关，策略梯度不是。offline 时 max 会挑中数据外被高估的动作，要靠保守或只在数据内回归。</mark>

## 图示

<Compare
  label="8 次更新各用了哪一版策略采的数据：on-policy 每次用当前策略刚采的一批，PPO 多步更新一批数据用 4 次，经验回放从最近 6 批里抽，offline 只用行为策略 μ 事先采好的数据集"
  legend={[
    { tone: 'muted', label: '当前策略刚采的数据', round: true },
    { tone: 'accent', label: '旧策略或行为策略 μ 采的数据', round: true },
  ]}
  legendNote="虚线是当前策略，点在虚线上方几行，数据就落后几步"
  corner="设置"
  columns={[
    { label: '数据从哪来', hl: 'lag' },
    { label: '重要性权重', hl: 'target' },
    { label: '靠什么修正', key: true, hl: 'penalty' },
    { label: 'LLM 里的例子' },
    { label: '典型的失败' },
  ]}
  rows={[
    { name: 'on-policy', cells: ['当前策略刚采的', '不要', '不用', '只更新一次的 GRPO', '样本只用一次'] },
    { name: 'PPO 多步', cells: ['几步以前的策略', '比值 $\\rho_t$', '比值加 clip', 'PPO、异步 RL', '比值越界'] },
    { name: '经验回放', cells: ['很多个旧策略', '一步的目标不要', 'max 目标、截断迹', 'ReVal', '可能发散'] },
    { name: 'offline', cells: ['事先采好的数据集', '$\\mu$ 常常未知', '悲观、只在数据内', 'SFT、DPO', '外推误差'] },
  ]}
  mobile="stack"
>
  <ComparePanel name="on-policy" note="每次更新前采一批，用一次就丢">
    <OnOffPanel kind="on" />
  </ComparePanel>
  <ComparePanel name="PPO 多步" note="同一批数据更新 4 次">
    <OnOffPanel kind="ppo" />
  </ComparePanel>
  <ComparePanel name="经验回放" note="缓冲区留最近 6 批，每次从里面抽">
    <OnOffPanel kind="replay" />
  </ComparePanel>
  <ComparePanel name="offline" note="只有事先采好的数据集，不再采样">
    <OnOffPanel kind="offline" />
  </ComparePanel>
  <Fragment slot="caption">

电脑上把鼠标移到主色的点或最后一行读数上（手机上点一下），四个面板里落后的数据、读数和维度表「数据从哪来」一列一起高亮；「手撕」里算目标的一行对应「重要性权重」一列，算惩罚的一行对应「靠什么修正」一列。

示意：横轴是第 1 到 8 次更新，第 $k$ 次更新之前的策略是 $\theta_{k-1}$；纵轴最上面一行是行为策略 $\mu$，下面是 $\theta_0$ 到 $\theta_7$。第 $k$ 列、$\theta_v$ 行的点表示第 $k$ 次更新用了 $\theta_v$ 采的数据。PPO 一批数据用 4 次是几个 epoch 加 mini-batch 合起来的次数，真实的回放缓冲区比 6 批大得多。「重要性权重」一列说的是要不要乘比值；回放的那一格只对一步的目标成立，多步的目标要乘比值或者截断迹。「典型的失败」一列里，经验回放的「可能发散」指函数逼近、自举和 off-policy 三者同时出现时的不稳定，offline 的外推误差见本页「面试追问」一节的开放题。

  </Fragment>
</Compare>

## 推导

**两种期望。** 策略梯度是对当前策略的期望（$J(\theta)$ 是 $\pi_\theta$ 的期望回报，$t$ 是轨迹里的第几步）：

$$
\nabla J(\theta) = \mathbb E_{\tau\sim\pi_\theta}\Big[\textstyle\sum_t \nabla_\theta\log\pi_\theta(a_t|s_t)\,\hat A_t\Big]
$$

样本换成 $\mu$ 采的，每一项要乘 $\pi_\theta/\mu$，一条轨迹要乘到当前这一步为止的累积比值，见「重要性采样：无偏、方差与截断」那一页。Q-learning 的目标是 Bellman 最优方程

$$
Q^*(s, a) = \mathbb E_{s'}\big[r(s, a) + \gamma\max_b Q^*(s', b)\big]
$$

的一次采样，期望只对环境的转移取。给定 $(s, a)$，谁选的这个动作都不影响等式，所以一步的 Q-learning 是 off-policy 的，样本不用乘比值。多走几步就不一样了：$n$ 步回报里 $a_{t+1}, \dots$ 是 $\mu$ 选的，又要乘比值。

**PPO 的比值。** 第 $k$ 次更新用的数据是 $\pi_{\theta_\text{old}}$ 采的，代理目标是 $\mathbb E_{\pi_{\theta_\text{old}}}[\rho_t \hat A_t]$，$\rho_t = \pi_\theta/\pi_{\theta_\text{old}}$。它只修正了第 $t$ 步的动作分布，状态分布还是旧策略的，所以只在新旧策略接近时近似原来的目标；clip 不让比值在有利的方向上越出 $[1-\varepsilon, 1+\varepsilon]$。

**offline 的外推。** 用函数逼近的 $Q_w(s, a) = w^\top\phi(s, a)$ 拟合数据时，数据外的 $(s, a)$ 的值由共用的特征决定，没有数据去约束。目标里的 max 在每个 $s'$ 上挑最大的，被高估的动作正好被挑中，高估又通过 $\gamma$ 传回前一个状态，一轮一轮累积。在线时策略会去试那个动作，拿到真实的 reward 以后纠正；offline 时不能。

**保守惩罚。** `CQL` 的式 4 在 Bellman 误差上加

$$
\alpha\,\mathbb E_{s\sim D}\Big[\log\textstyle\sum_a e^{Q(s, a)} - \mathbb E_{a\sim\hat\mu(\cdot|s)}\,Q(s, a)\Big]
$$

$\hat\mu$ 是数据里的动作的经验分布，论文里记作 $\hat\pi_\beta$。对 $Q(s, a)$ 求导是 $\alpha\,d(s)\,[\mathrm{softmax}_a Q(s, \cdot) - \hat\mu(a|s)]$：softmax 概率大于数据里的频率的动作被往下压，数据里常见的被往上抬。数据里没有的动作只受往下压的一半。$\alpha = 0$ 就回到普通的拟合。

<Callout type="warn">
offline 的数据也是某个行为策略采的，但这和 off-policy 加回放不同：回放的缓冲区一直在更新，策略学偏了还能采到新数据纠正；offline 的数据集固定不变，max 挑中的外推值没有机会被纠正。
</Callout>

## 手撕

NumPy：`bellman_targets` 算 $r + \gamma\max_b Q(s', b)$，`offline_q_learning` 只在固定的数据上做 fitted Q iteration（每轮先算目标、再用最小二乘拟合），`cql_penalty` 和 `cql_penalty_grad` 是保守惩罚和它的梯度，`cql_q_learning` 在拟合时加上 $\alpha$ 倍的惩罚。例子是 2 个状态、3 个动作，$s_0$ 走到 $s_1$，$s_1$ 是最后一步；每个状态上 3 个动作的真实 reward 是 0、0.5、−1，数据只有前两个动作。测试查外推出来的 5/3、高估沿 max 传回去、惩罚的梯度、加惩罚以后的 $Q$ 和贪心策略，以及数据覆盖全部动作时两种方法一致。

<AnnotatedCode src="rl-basics/on_off_policy.py" region="main" />
```

`summary`、`keyPoints`、`stats` 是纯文本或只有公式（D49），`stats` 前两条是本页的图和「手撕」的例子，标「示意」；第三条 ReVal 的数是绝对的百分点（2603.23355 表 1，avg@16，GRPO 29.4 → ReVal 32.1、GPQA 28.8 → 33.3），摘要写的是「%」，页面写「个百分点」。2026 年 6 月以后的只有 2611.17603，只出现在 `onoff-offline` 的「**追问…**」里，写了作者数和「只看了摘要」。`SAC`、`CQL`、`IQL`、`ILQL` 和模型名只在反引号里（`SAC` 在 Task 8 登记，这一页写在反引号里不受影响）；正文不写 TRPO（Task 6 才登记）、BCQ（写成「Fujimoto 等（1812.02900）」）、OOD、BC。行为策略写 $\mu$，`CQL` 论文里数据的动作分布记作 $\hat\pi_\beta$，本页写成 $\hat\mu$ 并说明一次（E6：$\beta$ 只给 KL 系数）。维度表的五列都很短，`white-space: nowrap` 下量出来的余量见 Step 12。

「图示」一节的说明里，第几次更新记作 $k$（第 $k$ 次更新之前的策略是 $\theta_{k-1}$），因为「推导」里的 $t$ 是轨迹里的第几步，和「推导」里「第 $k$ 次更新」一致；$J(\theta)$ 和 $t$ 在「推导」第一个公式前当场说明。页内引用写「本页「面试追问」一节的开放题」。

- [ ] **Step 9: 已有页面的指向、`related` 和两个已有的 spec**

`src/content/topics/rl-basics/td-q-learning.mdx`，讲 SARSA 和 Q-learning 的那道题里「**on-policy 和 off-policy。**」那一段，最后加一句：

原文：

```markdown
第 282 页的定理）。
```

改成：

```markdown
第 282 页的定理）。PPO 的多步更新、经验回放和 offline 各算哪一种、各要什么修正，见「on-policy、off-policy 与 offline RL」那一页。
```

`src/content/topics/rl-basics/td-q-learning.mdx`，`related`：

原文：

```yaml
  - actor-critic
  - importance-sampling
```

改成：

```yaml
  - actor-critic
  - importance-sampling
  - on-off-policy
```

`tests/e2e/td-q-learning.spec.ts`，讲 `related` 的那个测试的名字：

原文：

```ts
and actor-critic and importance-sampling are related', async ({ page }) => {
```

改成：

```ts
and actor-critic, importance-sampling and on-off-policy are related', async ({ page }) => {
```

`tests/e2e/td-q-learning.spec.ts`，同一个测试里 `related` 的个数：

原文：

```ts
  await expect(page.locator('#related a')).toHaveCount(3);
```

改成：

```ts
  await expect(page.locator('#related a')).toHaveCount(4);
  await expect(page.locator('#related a[href$="rl-basics/on-off-policy/"]')).toHaveCount(1);
```

`src/content/topics/rl-basics/actor-critic.mdx`，讲并行的 actor 的那道题里「**到 LLM。**」那一段（9b 的页面）：

原文：

```markdown
又回到了 off-policy 的问题，
```

改成：

```markdown
又回到了 off-policy 的问题（见「on-policy、off-policy 与 offline RL」那一页），
```

`src/content/topics/alignment-rl/rl-scaling.mdx`，「**异步的设置。**」那一段的最后加一句：

原文：

```markdown
这也是输出层用 FP32 的原因（见「训推不一致与修正」那一页）。
```

改成：

```markdown
这也是输出层用 FP32 的原因（见「训推不一致与修正」那一页）。生成端落后几步，训练用的数据就来自旧策略，是轻微的 off-policy，见「on-policy、off-policy 与 offline RL」那一页。
```

`src/content/topics/alignment-rl/rl-scaling.mdx`，`related`：

原文：

```yaml
related: [loss-aggregation, rlvr, rl-reasoning-boundary]
```

改成：

```yaml
related: [loss-aggregation, rlvr, rl-reasoning-boundary, on-off-policy]
```

`src/content/topics/alignment-rl/dpo-variants.mdx`，「**离线和在线的差距。**」那一段的第一句后面：

原文：

```markdown
模型也无法在自己的回答上得到反馈。
```

改成：

```markdown
模型也无法在自己的回答上得到反馈。offline 训练为什么难、和 off-policy 有什么不同，见「on-policy、off-policy 与 offline RL」那一页。
```

`src/content/topics/alignment-rl/dpo-variants.mdx`，`related`：

原文：

```yaml
related: [ppo-dpo-grpo, reward-models, reward-hacking]
```

改成：

```yaml
related: [ppo-dpo-grpo, reward-models, reward-hacking, on-off-policy]
```

`src/content/topics/rl-basics/importance-sampling.mdx`，「直觉」第一段的最后加一句：

原文：

```markdown
实际采样的叫行为策略 $\mu$。
```

改成：

```markdown
实际采样的叫行为策略 $\mu$。哪些设置算 off-policy、哪些不用乘比值，见「on-policy、off-policy 与 offline RL」那一页。
```

`src/content/topics/rl-basics/importance-sampling.mdx`，`related`：

原文：

```yaml
related: [td-q-learning, kl-estimators]
```

改成：

```yaml
related: [on-off-policy, td-q-learning, kl-estimators]
```

`tests/e2e/importance-sampling.spec.ts`，讲 `related` 的那个测试的名字：

原文：

```ts
test('six pages point here, and td-q-learning and kl-estimators are related both ways'
```

改成：

```ts
test('seven pages point here, and td-q-learning, kl-estimators and on-off-policy are related both ways'
```

`tests/e2e/importance-sampling.spec.ts`，同一个测试里 `related` 的清单：

原文：

```ts
  const others = ['rl-basics/td-q-learning', 'alignment-rl/kl-estimators'];
```

改成：

```ts
  const others = ['rl-basics/td-q-learning', 'alignment-rl/kl-estimators', 'rl-basics/on-off-policy'];
```

`tests/e2e/importance-sampling.spec.ts`，同一个测试里指过来的页面：

原文：

```ts
'rl-basics/policy-gradient', 'rl-basics/baseline-advantage']) {
```

改成：

```ts
'rl-basics/policy-gradient', 'rl-basics/baseline-advantage', 'rl-basics/on-off-policy']) {
```

`README.md`，联动 key 的清单（接在 importance-sampling 后面）：

原文：

```markdown
、`ess`（有效样本量比例的曲线、第 6 行读数和 `ess` 的 return）
```

改成：

```markdown
、`ess`（有效样本量比例的曲线、第 6 行读数和 `ess` 的 return）；on-off-policy 的 `lag`（四个面板里旧策略或 μ 采的数据的点、「数据最多落后」那一行读数和维度表的「数据从哪来」一列）、`target`（维度表的「重要性权重」一列和 `on_off_policy.py` 里 `bellman_targets` 里算目标的一行）、`penalty`（维度表的「靠什么修正」一列和 `cql_penalty_grad` 里累加梯度的一行）
```

`README.md`，现有的解法（接在 `importance_sampling.py` 后面）：

原文：

```markdown
固定种子的模拟只查范围）、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
固定种子的模拟只查范围）、`rl-basics/on_off_policy.py`（offline 的 Q-learning（线性特征上的 fitted Q iteration，最小二乘取最小范数解）和 `CQL` 式的保守惩罚 log Σ exp Q − Q(数据里的动作) 及其梯度，NumPy；2 个状态、3 个动作共用一个特征、数据里没有第 3 个动作的例子：不加惩罚时共用特征的系数是 5/6、Q(s, a₃) = 5/3 高于数据里最好的 0.5、贪心选了它、高估沿 max 传回去让 Q(s₀, a₂) = 2、真实回报从 0.95 降到 −0.4，γ = 0 时只剩外推 Q(s, a₃) = 2/3，惩罚的梯度和有限差分一致、数据均匀覆盖且 Q 处处相等时为 0，α = 0.1 时 Q(s, a₃) 降到数据里的动作以下、贪心选 a₂、选中的 Q 不高于真实值且差不到 0.1，α = 0 时和最小二乘一样，数据覆盖全部动作时不加惩罚就是 Q*、两种方法选的动作一样）、`coding/mlp_backprop.py`（NumPy
```

五个页面都不改 `reviewed`、`updated`（都是 `reviewed: false`）。actor-critic 的 `related` 不加（已经 4 个，和本页不是同一个话题）。rl-scaling、dpo-variants 的 spec 不查 `related` 的个数，不用改。actor-critic 那一句是 9b 写的，`7b6a4c1` 上后半句是「常用重要性采样修正。」；本计划只替换前半句「又回到了 off-policy 的问题，」，它在页面里只出现一次。

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/on-off-policy.spec.ts tests/e2e/td-q-learning.spec.ts tests/e2e/importance-sampling.spec.ts tests/e2e/actor-critic.spec.ts tests/e2e/rl-scaling.spec.ts tests/e2e/dpo-variants.spec.ts`
Expected：`85 page(s) built`；`88 passed`。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  107 passed (107)`、`Tests  883 passed (883)`（本任务没有单元测试）；pytest `673 passed`；`85 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`673 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1181 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 117、对比 70、计算 63、开放 71、手撕 59，共 380 题。首页「RL 基础」的卡片是「8 个知识点 · 43 题」，「手撕代码」是「65 个知识点 · 64 题」。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文" src/content/topics/rl-basics solutions/rl-basics`
Expected：没有输出。

去掉反引号里的内容、公式和 `papers` 的标题以后，本页的全大写缩写都已登记：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^  - \{ title:.*$","",s); s=re.sub(r"`[^`\n]*`","C",s); s=re.sub(r"\$[^$\n]*\$","X",s); print(sorted(set(re.findall(r"(?<![A-Za-z0-9])[A-Z][A-Z0-9]+(?![A-Za-z0-9])",s))))' src/content/topics/rl-basics/on-off-policy.mdx
```

Expected：`['AIME', 'DPO', 'DQN', 'GAE', 'GPQA', 'GRPO', 'IPO', 'KL', 'KTO', 'LLM', 'PPO', 'R1', 'RL', 'RLHF', 'SARSA', 'SFT']`（`R1` 只有一个大写字母，不用登记；`GAE`、`IPO`、`KTO` 来自别的页面的标题）。

Run: `command grep -n "#" solutions/rl-basics/on_off_policy.py | sed 's/^\([0-9]*:\)[^#]*#/\1#/' | command grep -wE "PG|IS|MC|OOD|FQI|BC|CQL|IQL|SAC|VI|DP"`
Expected：没有输出（只查注释）。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-basics/on-off-policy.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`on-off-policy.mdx [] [] True` 和 `[]`。`papers` 里 Sutton & Barto 第 2 版那一条是 `url`，按年份排在 2018 的位置，不参与 id 的排序检查。

每句话最多一个全角冒号（新页面和改过的五个页面）：

```bash
for f in src/content/topics/rl-basics/on-off-policy.mdx src/content/topics/rl-basics/importance-sampling.mdx src/content/topics/rl-basics/td-q-learning.mdx src/content/topics/rl-basics/actor-critic.mdx src/content/topics/alignment-rl/rl-scaling.mdx src/content/topics/alignment-rl/dpo-variants.mdx; do python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(sys.argv[1], t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' "$f"; done
```

Expected：只有改动之前就有的四句——rl-scaling 的「**怎么分配采样算力**：2603.12151 研究…」「5. **幂律会高估上限**：…」，dpo-variants 的「圆点是 margin 为 0 的位置：…」「- **SimPO**：…」，和本计划无关；本计划加的句子都不在里面。

- [ ] **Step 12: 量表格、公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs rl-basics/on-off-policy/; done`
Expected：两种配色都是 `[1280 …] tables=[{"cw":760,"nat":714,"slack":46}] displays=3 cut=0 minDisplaySlack=422 pageOverflow=0` 和 `[390 …] pageOverflow=0 scrollingDisplays=0`。维度表的余量 46px（要求至少 30px）；最宽的是「靠什么修正」一列（「max 目标、截断迹」「悲观、只在数据内」）和「LLM 里的例子」一列（「只更新一次的 GRPO」）。如果实现时某一格写长了、余量掉到 30 以下，缩短那一格，不要改字号。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs rl-basics/on-off-policy/`
Expected：`[1280] … scrollingPre=[] scrollingAc=[]`；390 下 `scrollingAc=[{"i":0,"over":273}]`（手撕代码在自己的框里横向滚动，和别的页面一样）。`bellman_targets` 里算目标的一行写成 `y = [...]` 再 `return np.array(y)`，就是为了 1280 上不滚动：写成一行 `return np.array([...])` 时有 95 个字符，1280 上超出 21px。

改过的五个页面也量一遍（只加了一句话、一个括号或 `related`）：

Run: `for p in rl-basics/importance-sampling/ rl-basics/td-q-learning/ rl-basics/actor-critic/ alignment-rl/rl-scaling/ alignment-rl/dpo-variants/; do ORIGIN=http://127.0.0.1:4399/ SCHEME=light SHOTS=0 node .superpowers/sdd/tools/measure.mjs $p; ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs $p; done`
Expected：
- importance-sampling `tables=[] displays=6 cut=0 minDisplaySlack=421`，td-q-learning `displays=6 … minDisplaySlack=416`，actor-critic `displays=7 … minDisplaySlack=475`，rl-scaling `displays=2 … minDisplaySlack=432`，四页 390 下 `scrollingDisplays=0`，1280 下 `scrollingPre=[] scrollingAc=[]`。
- dpo-variants `tables=[{"cw":760,"nat":488,"slack":272}] displays=2 cut=0 minDisplaySlack=139`，390 下 `scrollingDisplays=2`（`KTO`、`SimPO` 的两个公式改之前就在自己的框里滚动）；1280 下 `scrollingPre=[{"i":0,"over":166}] scrollingAc=[{"i":0,"over":171}]`，改之前就有（D62 的全站清单，D89），本计划只在一道题的答案里加一句、在 `related` 里加一项，不碰它的代码块。
- 五个页面都是 `pageOverflow=0`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：四个面板在电脑上排成 2 × 2（on-policy、PPO 多步在上，经验回放、offline 在下），手机上一个一列，没有箭头。on-policy 的 8 个灰点正好落在虚线上；PPO 多步在 θ₀ 一行有 1 个灰点、3 个主色点，在 θ₄ 一行也是；经验回放每一列从虚线往上最多 6 个点，第 7、8 列顶上的点从 θ₁、θ₂ 开始；offline 的 8 个主色点都在最上面 μ 那一行，虚线下面一个点也没有。读数是「新采 8 / 2 / 8 / 0 批」「一批数据最多用 1 / 4 / 6 / 8 次」「数据最多落后 0 / 3 / 5 步」和「数据来自行为策略 μ，不是哪一版 θ」。图例一行，说明（虚线）跟在后面；维度表 4 行 5 列不折行。悬停任一个主色点或最后一行读数：四个面板的主色点、四行读数和「数据从哪来」一列亮起；悬停「手撕」里算目标的一行和累加惩罚梯度的一行，「重要性权重」「靠什么修正」两列分别亮起。390 下面板里的字最小约 7px（按 viewBox 缩放），手机上点主色点外面一圈也能点中。正文的 3 个公式在 390 下都不横向滚动。五个被改的页面加的那句话读起来通顺、链接能点。

- [ ] **Step 14: 提交**

```bash
git add solutions/rl-basics/on_off_policy.py solutions/rl-basics/test_on_off_policy.py src/content/topics/rl-basics/on-off-policy.mdx tests/e2e/on-off-policy.spec.ts src/content/topics/rl-basics/td-q-learning.mdx src/content/topics/rl-basics/actor-critic.mdx src/content/topics/alignment-rl/rl-scaling.mdx src/content/topics/alignment-rl/dpo-variants.mdx src/content/topics/rl-basics/importance-sampling.mdx tests/e2e/td-q-learning.spec.ts tests/e2e/importance-sampling.spec.ts README.md
git commit -m "feat: on-off-policy topic, the eighth page of the rl-basics module, with the definition of Sutton & Barto (on-policy methods evaluate or improve the policy that makes the decisions) and the two questions that decide it (which policy collected the samples, and under which policy the objective is an expectation), why the one-step Q-learning target needs no importance weight while the policy gradient and SARSA are on-policy, the PPO ratio as an importance weight against the policy of the last sampling and what it leaves out, asynchronous training and the train-inference mismatch as mild off-policy, experience replay and the deadly triad, offline RL and the extrapolation error of the max over actions missing from the data, the conservative penalty of CQL and the in-sample regression of IQL, SFT and DPO as offline and iterative online DPO, why LLM RL is mostly on-policy and ReVal on the other side, a comparison of on-policy, PPO with several epochs, a replay buffer and offline RL on the figure and the table, and offline Q-learning by fitted Q iteration with a shared feature and the CQL-style penalty in NumPy (Q(s, a₃) extrapolated to 5/3 against a true −1 and a true return of −0.4 against 0.95, and the penalty pushing it below the actions in the data), tests and E2E; td-q-learning, actor-critic, rl-scaling, dpo-variants and importance-sampling point here; related importance-sampling, td-q-learning, rl-scaling and dpo-variants both ways"
```

---

### Task 5: trust-region 的图（`TrustRegionExplorer`，两步的玩具 MDP）

**推荐模型：** standard（全部是精确的枚举；数字由测试钉住，照抄即可）

**Files:**
- Create: `src/lib/trust-region.ts`、`src/components/viz/TrustRegionExplorer.tsx`、`tests/unit/trust-region.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `trx__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`softmax`（`src/lib/attention.ts`）、`clipObjective(ratio, adv, eps)`（`src/lib/ppo-clip.ts`，PPO 的 clip 目标，ppo-clip-gae 的图在用）、`Explorable`（`params` 的 `format` 给读屏的文字）、`Board`。页面里写 `<TrustRegionExplorer client:visible />`（Task 6）。
- Produces：
  - `src/lib/trust-region.ts`：`TrDir`（`vanilla`、`natural`）、`TR_DIRS`、`TR_DIR_NAMES`（普通梯度、自然梯度）、`TrPolicy`（三个状态 × 两个动作的概率）、`TR_GAMMA`（0.5）、`TR_R`（s₁ 是 1、0，s₂ 是 2、0）、`TR_P0`（旧策略：s₀ 各一半，s₁ 0.9 选奖励 1，s₂ 只有 0.2 选奖励 2）、`TR_CLIP`（0.2）、`TR_DELTA`（0.01）、`TR_ETA`（`MAX` 2、`STEP` 0.05、`INIT` 0.5）；`trReturn(p)`（0.325）、`trAdvantages(p)`、`trVisits(p)`（不归一化的折扣访问权重 1、γπ(去 s₁)、γπ(去 s₂)）、`trC(p)`（12.8）、`trKl(p, q)`、`trFisherNorm(u, p)`、`trDirection(dir, p)`（归一化成 uᵀF̄u = 1）、`TrPoint`（`p`、`gain`、`surr`、`bound`、`clip`、`klMean`、`klMax`）、`trAt(dir, eta)`、`trEtaForKl(dir, delta)`（二分 60 次）、`trFmt(v, digits)`；几何 `TRX`（`W` 320、`H` 282、`GROUP_X` [62, 164, 266]、`BAR_W` 18、`BAR_GAP` 10、`BAR_Y0` 66、`BAR_H` 40、`X0` 42、`X1` 310、`Y_TOP` 112、`Y_BOT` 228、`Y_MIN` −0.2、`Y_MAX` 0.6、`LEGEND_Y1` 258、`LEGEND_Y2` 272、`LEGEND_X` [42, 172]）、`trX(eta)`、`trY(v)`、`TR_SAMPLES`（201）、`trPaths(dir)`（四条曲线的 `d`，下界画到穿过纵轴下限为止）。
  - `src/components/viz/TrustRegionExplorer.tsx`：命名导出 `TrustRegionPlot({ dir, eta })`，默认导出 `TrustRegionExplorer`（两个滑块：`方向` 0 / 1，默认 1 = 自然梯度；`步长 η` 0 到 40 档，每档 0.05，默认 10 档 = 0.5）。`div.trx[data-dir][data-eta]`；SVG 里每个状态两根 `rect.trx__bar`、两道 `line.trx__old`、两个 `text.trx__prob`（新策略的概率）和柱下的 `text.trx__tick`（去 s₁ / 去 s₂、r = 1 / r = 0、r = 2 / r = 0），`text.trx__state`（s₀（第一步）、s₁、s₂）；下面的图有 `text.trx__title` 两个、刻度 `text.trx__tick`、当前步长的竖线 `line.trx__now`，`g.trx__step[data-hl="step"]`（平均 KL 等于 δ 的短竖线和「KL = δ」），四组 `g.trx__clip`、`g.trx__bound`、`g.trx__surr`、`g.trx__gain`（各带 `data-hl`，里面是透明的 `path.trx__hit`、`path.trx__curve`，以及当前点：`circle.trx__dot` 是主色实心点，`circle.trx__ring` 是灰色空心圈，下界在纵轴下限以下时不画），图例 `g.trx__legend`（四条 `line.trx__key`）；读数 `div.trx__read` 里 6 个 `p.trx__row`，`data-hl` 依次是 `kl`、`gain`、`surr`、`bound`、`clip`、`step`，`b[data-v]` 是 `klmean`、`klmax`、`gain`、`surr`、`over`、`bound`、`clip`、`etad`、`gaind`、`boundd`；`p.trx__note` 是图注。
  - 联动 key：`kl`、`surr`、`step` 在 Task 6 的 `trust_region.py` 里各有一行；`gain`、`bound`、`clip` 只在图里。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/trust-region.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { TrustRegionPlot } from '../../src/components/viz/TrustRegionExplorer';
import {
  TR_DIRS,
  TR_ETA,
  TR_P0,
  TR_SAMPLES,
  TRX,
  trAdvantages,
  trAt,
  trC,
  trDirection,
  trEtaForKl,
  trFisherNorm,
  trFmt,
  trKl,
  trPaths,
  trReturn,
  trVisits,
  trX,
  trY,
} from '../../src/lib/trust-region';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const etas = Array.from({ length: Math.round(TR_ETA.MAX / TR_ETA.STEP) + 1 }, (_, i) => +(i * TR_ETA.STEP).toFixed(2));

describe('the two-step MDP', () => {
  it('has J = 0.325, advantages that average to zero under the old policy, and C = 12.8', () => {
    expect(trReturn(TR_P0)).toBeCloseTo(0.325, 12);
    const A = trAdvantages(TR_P0);
    [
      [0.125, -0.125],
      [0.1, -0.9],
      [1.6, -0.4],
    ].forEach((row, k) => row.forEach((x, b) => expect(A[k][b]).toBeCloseTo(x, 12)));
    A.forEach((row, k) => expect(row.reduce((s, x, b) => s + TR_P0[k][b] * x, 0)).toBeCloseTo(0, 12));
    expect(trVisits(TR_P0)).toEqual([1, 0.25, 0.25]);
    expect(trC()).toBeCloseTo(12.8, 12);
  });

  it('gives the performance difference exactly: J(new) − J(old) = Σ_s d_new(s) Σ_a π_new(a|s) A_old(s, a)', () => {
    const A = trAdvantages(TR_P0);
    for (const dir of TR_DIRS)
      for (const eta of [0.3, 1, 2]) {
        const { p, gain } = trAt(dir, eta);
        const d = trVisits(p);
        expect(gain).toBeCloseTo(p.reduce((s, ps, k) => s + d[k] * ps.reduce((a, q, b) => a + q * A[k][b], 0), 0), 12);
      }
  });
});

describe('the two directions', () => {
  it('are normalised to uᵀF̄u = 1, the natural one is the advantage minus its mean in every state, and the vanilla one is dπA', () => {
    for (const dir of TR_DIRS) expect(trFisherNorm(trDirection(dir))).toBeCloseTo(1, 12);
    const A = trAdvantages(TR_P0);
    const nat = trDirection('natural');
    const scale = nat[2][0] / (A[2][0] - (A[2][0] + A[2][1]) / 2);
    nat.forEach((row, k) => row.forEach((x, b) => expect(x).toBeCloseTo(scale * (A[k][b] - (A[k][0] + A[k][1]) / 2), 12)));
    const van = trDirection('vanilla');
    const d = trVisits(TR_P0);
    const s2 = van[0][0] / (d[0] * TR_P0[0][0] * A[0][0]);
    van.forEach((row, k) => row.forEach((x, b) => expect(x).toBeCloseTo(s2 * d[k] * TR_P0[k][b] * A[k][b], 12)));
  });

  it('start with all four curves together, and the mean KL is about η²/2 for a small step', () => {
    for (const dir of TR_DIRS) {
      const z = trAt(dir, 0);
      for (const x of [z.gain, z.surr, z.bound, z.clip, z.klMean, z.klMax]) expect(Math.abs(x)).toBeLessThan(1e-12);
      const s = trAt(dir, 0.01);
      expect(s.klMean / 0.00005).toBeGreaterThan(0.99);
      expect(s.klMean / 0.00005).toBeLessThan(1.01);
      expect(Math.abs(s.surr - s.gain) / s.gain).toBeLessThan(0.02);
      expect(Math.abs(s.clip - s.surr)).toBeLessThan(1e-12);
    }
  });

  it('at η = 0.5: the natural direction gains 0.290 against 0.149 for the same KL scale, and the surrogate overestimates both', () => {
    const n = trAt('natural', 0.5);
    expect(n.gain).toBeCloseTo(0.2901, 4);
    expect(n.surr).toBeCloseTo(0.3378, 4);
    expect(n.bound).toBeCloseTo(-10.1478, 4);
    expect(n.clip).toBeCloseTo(0.0596, 4);
    expect(n.klMean).toBeCloseTo(0.1563, 4);
    expect(n.klMax).toBeCloseTo(0.8192, 4);
    const v = trAt('vanilla', 0.5);
    expect(v.gain).toBeCloseTo(0.149, 4);
    expect(v.surr).toBeCloseTo(0.2197, 4);
    expect(v.bound).toBeCloseTo(-2.2578, 4);
    expect(v.clip).toBeCloseTo(0.0623, 4);
    expect(v.klMean).toBeCloseTo(0.127, 4);
    // 普通梯度把力气花在 s₀，自然梯度花在 s₂
    expect(v.p[0][0]).toBeCloseTo(0.747, 3);
    expect(v.p[2][0]).toBeCloseTo(0.501, 3);
    expect(n.p[0][0]).toBeCloseTo(0.585, 3);
    expect(n.p[2][0]).toBeCloseTo(0.797, 3);
  });

  it('the true gain rises and then falls (peaks at η = 0.86 and 0.98) while the surrogate keeps rising; it never turns negative here', () => {
    for (const [dir, peak, top] of [
      ['natural', 0.86, 0.3377],
      ['vanilla', 0.98, 0.1841],
    ] as const) {
      const fine = Array.from({ length: 201 }, (_, i) => i / 100);
      const g = fine.map((e) => trAt(dir, e).gain);
      const i = g.indexOf(Math.max(...g));
      expect(fine[i], dir).toBeCloseTo(peak, 2);
      expect(g[i], dir).toBeCloseTo(top, 4);
      expect(trAt(dir, 2).gain).toBeLessThan(g[i] - 0.01);
      for (let k = 1; k < fine.length; k++) expect(trAt(dir, fine[k]).surr).toBeGreaterThan(trAt(dir, fine[k - 1]).surr);
      for (const e of fine) expect(trAt(dir, e).gain).toBeGreaterThan(-1e-12);
    }
  });

  it('the TRPO bound stays below the true gain at every step, and goes negative almost at once', () => {
    for (const dir of TR_DIRS) {
      for (let i = 0; i <= 200; i++) {
        const q = trAt(dir, i / 100);
        expect(q.bound).toBeLessThanOrEqual(q.gain + 1e-12);
      }
      expect(trAt(dir, 0.05).bound).toBeLessThan(0);
    }
    expect(trAt('vanilla', 0.04).bound).toBeGreaterThan(0);
    expect(trAt('natural', 0.01).bound).toBeGreaterThan(0);
  });

  it('the clip surrogate flattens once the ratios leave [0.8, 1.2] and stays below 0.065', () => {
    for (const dir of TR_DIRS) {
      expect(trAt(dir, 2).clip).toBeLessThan(0.065);
      expect(trAt(dir, 2).clip - trAt(dir, 1).clip).toBeLessThan(0.001);
    }
  });

  it('the step with mean KL = δ = 0.01 is η ≈ 0.14 for both, where the natural direction gains 1.6 times as much and the bound is already negative', () => {
    const n = trEtaForKl('natural');
    const v = trEtaForKl('vanilla');
    expect(n).toBeCloseTo(0.1344, 4);
    expect(v).toBeCloseTo(0.1405, 4);
    expect(trAt('natural', n).klMean).toBeCloseTo(0.01, 9);
    expect(trAt('natural', n).gain).toBeCloseTo(0.0818, 4);
    expect(trAt('vanilla', v).gain).toBeCloseTo(0.0512, 4);
    expect(trAt('natural', n).bound).toBeCloseTo(-0.557, 3);
    expect(trAt('vanilla', v).bound).toBeCloseTo(-0.1121, 4);
  });

  it('KL is zero only for equal distributions', () => {
    expect(trKl([0.5, 0.5], [0.5, 0.5])).toBe(0);
    expect(trKl([0.9, 0.1], [0.5, 0.5])).toBeCloseTo(0.9 * Math.log(1.8) + 0.1 * Math.log(0.2), 12);
  });
});

describe('the plot', () => {
  it('draws every curve inside the chart, and stops the bound where it crosses the lower edge', () => {
    for (const dir of TR_DIRS) {
      const p = trPaths(dir);
      for (const key of ['gain', 'surr', 'clip'] as const) {
        expect(p[key].split('L')).toHaveLength(TR_SAMPLES);
        const ys = p[key].match(/ -?[\d.]+/g)!.map(Number);
        expect(Math.min(...ys), key).toBeGreaterThanOrEqual(TRX.Y_TOP);
        expect(Math.max(...ys), key).toBeLessThanOrEqual(TRX.Y_BOT);
      }
      const ys = p.bound.match(/ -?[\d.]+/g)!.map(Number);
      expect(ys[ys.length - 1]).toBe(trY(TRX.Y_MIN));
      expect(Math.max(...ys)).toBeLessThanOrEqual(TRX.Y_BOT);
    }
    expect(trPaths('natural').bound.split('L').length).toBeLessThan(trPaths('vanilla').bound.split('L').length);
    expect(trX(0)).toBe(TRX.X0);
    expect(trX(TR_ETA.MAX)).toBe(TRX.X1);
    expect(trY(TRX.Y_MAX)).toBe(TRX.Y_TOP);
  });

  it('reads out the initial state (natural, η = 0.5)', () => {
    const html = renderToStaticMarkup(<TrustRegionPlot dir="natural" eta={0.5} />);
    expect(read(html, 'klmean')).toBe('0.1563');
    expect(read(html, 'klmax')).toBe('0.8192');
    expect(read(html, 'gain')).toBe('0.290');
    expect(read(html, 'surr')).toBe('0.338');
    expect(read(html, 'over')).toBe('0.048');
    expect(read(html, 'bound')).toBe('−10.148');
    expect(read(html, 'clip')).toBe('0.060');
    expect(read(html, 'etad')).toBe('0.134');
    expect(read(html, 'gaind')).toBe('0.082');
    expect(read(html, 'boundd')).toBe('−0.557');
    expect(html).toContain('（C = 12.8，低于纵轴的下限）');
    expect(html).toContain('（η²/2 = 0.1250）');
    expect(html).toContain('data-dir="natural" data-eta="0.50"');
    // 下界在纵轴下限以下时不画当前点
    expect(count(html, /class="trx__ring"/g)).toBe(1);
    expect(count(html, /class="trx__dot"/g)).toBe(2);
    expect(html).toContain(`<circle class="trx__dot" cx="${trX(0.5)}" cy="${trY(trAt('natural', 0.5).gain)}"`);
  });

  it('moves with the direction and the step, and marks the bound only when it is off the chart', () => {
    const z = renderToStaticMarkup(<TrustRegionPlot dir="vanilla" eta={0} />);
    expect(read(z, 'gain')).toBe('0.000');
    expect(read(z, 'bound')).toBe('0.000');
    expect(z).not.toContain('低于纵轴的下限');
    expect(count(z, /class="trx__ring"/g)).toBe(2);
    const v = renderToStaticMarkup(<TrustRegionPlot dir="vanilla" eta={0.5} />);
    expect(read(v, 'gain')).toBe('0.149');
    expect(read(v, 'etad')).toBe('0.141');
    expect(read(v, 'gaind')).toBe('0.051');
    const far = renderToStaticMarkup(<TrustRegionPlot dir="natural" eta={2} />);
    expect(read(far, 'gain')).toBe('0.276');
    expect(read(far, 'surr')).toBe('0.499');
    expect(read(far, 'over')).toBe('0.224');
    for (const e of etas) expect(trFmt(trAt('natural', e).gain)).not.toContain('−');
  });

  it('draws the bars of the new policy with the old one as ticks, and links the curves, the marker and the readouts by key', () => {
    const html = renderToStaticMarkup(<TrustRegionPlot dir="natural" eta={0.5} />);
    expect(count(html, /class="trx__bar"/g)).toBe(6);
    expect(count(html, /class="trx__old"/g)).toBe(6);
    for (const p of ['0.59', '0.41', '0.97', '0.03', '0.80', '0.20']) expect(html).toContain(`>${p}</text>`);
    for (const k of ['gain', 'surr', 'bound', 'clip', 'step']) expect(count(html, new RegExp(`data-hl="${k}"`, 'g')), k).toBe(2);
    expect(count(html, /data-hl="kl"/g)).toBe(1);
    expect(count(html, /class="trx__hit"/g)).toBe(5);
    expect(html).toContain('去 s₂');
    expect(html).toContain('r = 2');
    // 哪组柱、哪条线是哪个：柱是走一步以后的策略、短横线是旧策略；四条曲线各画自己的值；短竖线在平均 KL = δ 的步长上，灰竖线在当前的步长上
    const pt = trAt('natural', 0.5);
    for (const k of [0, 1, 2]) {
      for (const b of [0, 1]) {
        const x = TRX.GROUP_X[k] + (b === 0 ? -TRX.BAR_W - TRX.BAR_GAP / 2 : TRX.BAR_GAP / 2);
        const old = TRX.BAR_Y0 - TR_P0[k][b] * TRX.BAR_H;
        expect(html).toContain(`<rect class="trx__bar" x="${x}" y="${TRX.BAR_Y0 - pt.p[k][b] * TRX.BAR_H}" width="${TRX.BAR_W}" height="${pt.p[k][b] * TRX.BAR_H}"></rect><line class="trx__old" x1="${x - 3}" y1="${old}" x2="${x + TRX.BAR_W + 3}" y2="${old}"></line>`);
      }
    }
    const paths = trPaths('natural');
    for (const k of ['clip', 'bound', 'surr', 'gain'] as const) {
      expect(html, k).toContain(`<g class="trx__${k}" data-hl="${k}"><path class="trx__hit" d="${paths[k]}"></path><path class="trx__curve trx__curve--${k}" d="${paths[k]}"></path>`);
    }
    const xd = trX(trEtaForKl('natural'));
    expect(html).toContain(`<g class="trx__step" data-hl="step"><line class="trx__hit" x1="${xd}" y1="${TRX.Y_BOT - 8}" x2="${xd}" y2="${TRX.Y_BOT}"></line><line class="trx__delta" x1="${xd}"`);
    expect(html).toContain(`<line class="trx__now" x1="${trX(0.5)}" y1="${TRX.Y_TOP}" x2="${trX(0.5)}" y2="${TRX.Y_BOT}"></line>`);
    expect(trFmt(-0.0004)).toBe('0.000');
  });
});
```

例子：$s_0$ 选去 $s_1$ 还是去 $s_2$（奖励 0），第二步在 $s_1$、$s_2$ 各有两个动作，奖励是 1、0 和 2、0，拿到奖励就结束，折扣 $\gamma = 0.5$。只有 4 条轨迹，$J$、优势、访问权重和 KL 都按公式精确算。旧策略的 $J = 0.325$，优势是 $s_0$ 上 $(0.125, -0.125)$、$s_1$ 上 $(0.1, -0.9)$、$s_2$ 上 $(1.6, -0.4)$，$\max|A| = 1.6$，TRPO 的 $C = 4\gamma\max|A|/(1-\gamma)^2 = 12.8$。两个方向都归一化成 $u^\top\bar F u = 1$（$\bar F$ 是按归一化的访问权重平均的 Fisher 矩阵），小步长时平均 KL 约为 $\eta^2/2$。普通梯度的分量是 $d(s)\pi(a \mid s)A(s, a)$，自然梯度是 $(\sum_s d(s))\,(A(s, \cdot) - \text{平均})$。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/trust-region.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/TrustRegionExplorer'`（或 `../../src/lib/trust-region`）。

- [ ] **Step 3: 玩具 MDP、两个方向和四条曲线**

新建 `src/lib/trust-region.ts`：

```ts
/**
 * trust-region 页「图示」：两步的玩具 MDP。第一步在 s₀ 选去 s₁ 还是去 s₂（奖励 0），第二步在 s₁ 或 s₂ 选两个动作之一、拿到奖励后结束，折扣 γ = 0.5。
 * 策略是三组 softmax logits（每个状态 2 个）。沿普通梯度或自然梯度的方向走一步 η，枚举全部 4 条轨迹，精确算出真实的提升 J(θ + ηu) − J(θ)、
 * 代理目标 L（用旧策略的状态分布）、TRPO 的下界 L − C·最大 KL、PPO 的 clip 代理，以及平均 KL 和最大 KL。
 * 方向都归一化成 uᵀF̄u = 1（F̄ 是平均 KL 的 Fisher 矩阵），小步长时两种方向的平均 KL 都约等于 η²/2，可以在同样的 KL 下比较。
 * 和 solutions/rl-basics/trust_region.py 是同一个例子。
 */
import { softmax } from './attention';
import { clipObjective } from './ppo-clip';

export type TrDir = 'vanilla' | 'natural';
export const TR_DIRS: TrDir[] = ['vanilla', 'natural'];
export const TR_DIR_NAMES: Record<TrDir, string> = { vanilla: '普通梯度', natural: '自然梯度' };
/** 三个状态 s₀、s₁、s₂ 上的策略，每个状态两个动作的概率 */
export type TrPolicy = number[][];

export const TR_GAMMA = 0.5;
/** 第二步的奖励：s₁ 的两个动作是 1 和 0，s₂ 的两个动作是 2 和 0 */
export const TR_R = [
  [1, 0],
  [2, 0],
];
/** 旧策略：s₀ 两边各一半；s₁ 已经很好（0.9 选奖励 1 的动作）；s₂ 还很差（只有 0.2 选奖励 2 的动作） */
export const TR_P0: TrPolicy = [
  [0.5, 0.5],
  [0.9, 0.1],
  [0.2, 0.8],
];
/** PPO 的 clip 范围 ε */
export const TR_CLIP = 0.2;
/** TRPO 的 KL 上限 δ（论文所有实验都用 0.01） */
export const TR_DELTA = 0.01;
/** 步长 η 的滑块：0 到 2，每格 0.05 */
export const TR_ETA = { MAX: 2, STEP: 0.05, INIT: 0.5 };

/** 第 i 个第二步状态（1 或 2）的价值 V(sᵢ) = Σ_b π(b|sᵢ)R(sᵢ, b) */
function value2(p: TrPolicy, i: number): number {
  return p[i].reduce((s, q, b) => s + q * TR_R[i - 1][b], 0);
}

/** 期望的折扣回报 J = Σ_a π(a|s₀)·γ·V(s_a) */
export function trReturn(p: TrPolicy): number {
  return p[0].reduce((s, q, a) => s + q * TR_GAMMA * value2(p, a + 1), 0);
}

/** 优势 A_π(s, a)：A(s₀, a) = γV(s_a) − V(s₀)，A(sᵢ, b) = R(sᵢ, b) − V(sᵢ) */
export function trAdvantages(p: TrPolicy): number[][] {
  const v0 = trReturn(p);
  return [[1, 2].map((i) => TR_GAMMA * value2(p, i) - v0), ...[1, 2].map((i) => TR_R[i - 1].map((r) => r - value2(p, i)))];
}

/** 折扣的状态访问频率 d^π(s) = Σ_t γ^t Pr(s_t = s)（不归一化，TRPO 论文记作 ρ）：d(s₀) = 1，d(sᵢ) = γπ(去 sᵢ|s₀) */
export function trVisits(p: TrPolicy): number[] {
  return [1, TR_GAMMA * p[0][0], TR_GAMMA * p[0][1]];
}

/** TRPO 定理 1 的系数 C = 4γ·max_{s,a}|A_π(s, a)| / (1 − γ)² */
export function trC(p: TrPolicy = TR_P0): number {
  const m = Math.max(...trAdvantages(p).flat().map(Math.abs));
  return (4 * TR_GAMMA * m) / (1 - TR_GAMMA) ** 2;
}

/** KL(p‖q) = Σ p ln(p/q) */
export function trKl(p: number[], q: number[]): number {
  return p.reduce((s, x, a) => s + x * Math.log(x / q[a]), 0);
}

/** 平均 KL 用的权重：d 归一化以后的状态分布 */
function weights(p: TrPolicy): number[] {
  const d = trVisits(p);
  const z = d.reduce((a, b) => a + b, 0);
  return d.map((x) => x / z);
}

/** uᵀF̄u = Σ_s w(s)·Var_{π(·|s)}(u_s)：F̄ = Σ_s w(s)(diag π_s − π_s π_sᵀ) 是平均 KL 在 u = 0 处的 Hessian */
export function trFisherNorm(u: number[][], p: TrPolicy = TR_P0): number {
  const w = weights(p);
  return p.reduce((s, ps, k) => {
    const m = ps.reduce((a, q, b) => a + q * u[k][b], 0);
    return s + w[k] * ps.reduce((a, q, b) => a + q * (u[k][b] - m) ** 2, 0);
  }, 0);
}

/**
 * 走一步的方向，归一化成 uᵀF̄u = 1。普通梯度：∂J/∂z(s, a) = d(s)π(a|s)A(s, a)。
 * 自然梯度：F̄ 的伪逆乘梯度，表格型 softmax 时是 (Σd)·(A(s, ·) − A(s, ·) 的平均)，也就是每个状态上的优势减去一个常数。
 */
export function trDirection(dir: TrDir, p: TrPolicy = TR_P0): number[][] {
  const A = trAdvantages(p);
  const d = trVisits(p);
  const total = d.reduce((a, b) => a + b, 0);
  const raw =
    dir === 'vanilla'
      ? p.map((ps, k) => ps.map((q, b) => d[k] * q * A[k][b]))
      : A.map((as) => {
          const m = as.reduce((a, b) => a + b, 0) / as.length;
          return as.map((x) => total * (x - m));
        });
  const n = Math.sqrt(trFisherNorm(raw, p));
  return raw.map((us) => us.map((x) => x / n));
}

export interface TrPoint {
  /** 走一步以后的策略 */
  p: TrPolicy;
  /** 真实的提升 J(θ + ηu) − J(θ) */
  gain: number;
  /** 代理目标 L(θ + ηu) − J(θ) = Σ_s d_old(s) Σ_a π_new(a|s) A_old(s, a) */
  surr: number;
  /** TRPO 的下界 L − C·最大 KL（同样减去 J(θ)） */
  bound: number;
  /** PPO 的 clip 代理 Σ_s d_old(s) Σ_a π_old(a|s) min(ρA, clip(ρ, 1 − ε, 1 + ε)A)，ρ = π_new/π_old */
  clip: number;
  /** 按 d 归一化的状态分布取平均的 KL(π_old‖π_new) */
  klMean: number;
  /** 三个状态里最大的 KL(π_old‖π_new) */
  klMax: number;
}

/** 从旧策略出发，沿 dir 走 η */
export function trAt(dir: TrDir, eta: number): TrPoint {
  const u = trDirection(dir);
  const p = TR_P0.map((ps, k) => softmax(ps.map((q, b) => Math.log(q) + eta * u[k][b])));
  const A = trAdvantages(TR_P0);
  const d = trVisits(TR_P0);
  const w = weights(TR_P0);
  const surr = p.reduce((s, ps, k) => s + d[k] * ps.reduce((a, q, b) => a + q * A[k][b], 0), 0);
  const clip = p.reduce((s, ps, k) => s + d[k] * ps.reduce((a, q, b) => a + TR_P0[k][b] * clipObjective(q / TR_P0[k][b], A[k][b], TR_CLIP), 0), 0);
  const kls = p.map((ps, k) => trKl(TR_P0[k], ps));
  const klMax = Math.max(...kls);
  return {
    p,
    gain: trReturn(p) - trReturn(TR_P0),
    surr,
    bound: surr - trC() * klMax,
    clip,
    klMean: kls.reduce((s, x, k) => s + w[k] * x, 0),
    klMax,
  };
}

/** 平均 KL 正好等于 delta 的步长（平均 KL 随 η 单调增，二分 60 次） */
export function trEtaForKl(dir: TrDir, delta: number = TR_DELTA): number {
  let lo = 0;
  let hi = TR_ETA.MAX;
  for (let i = 0; i < 60; i++) {
    const mid = (lo + hi) / 2;
    if (trAt(dir, mid).klMean < delta) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

/** 数字的写法：负号用 −，太小的写成 0 */
export function trFmt(v: number, digits = 3): string {
  if (Math.abs(v) < 0.5 * 10 ** -digits) return (0).toFixed(digits);
  return v.toFixed(digits).replace('-', '−');
}

/** 图的几何：上面是三个状态的策略柱，下面是四条曲线随 η 的变化 */
export const TRX = {
  W: 320,
  H: 282,
  /** 三组柱的中心、柱宽、柱底和概率 1 的高度 */
  GROUP_X: [62, 164, 266],
  BAR_W: 18,
  BAR_GAP: 10,
  BAR_Y0: 66,
  BAR_H: 40,
  /** 曲线图 */
  X0: 42,
  X1: 310,
  Y_TOP: 112,
  Y_BOT: 228,
  Y_MIN: -0.2,
  Y_MAX: 0.6,
  /** 图例两行 */
  LEGEND_Y1: 258,
  LEGEND_Y2: 272,
  LEGEND_X: [42, 172],
} as const;

export const trX = (eta: number): number => Number((TRX.X0 + (eta / TR_ETA.MAX) * (TRX.X1 - TRX.X0)).toFixed(2));
export const trY = (v: number): number => Number((TRX.Y_BOT - ((v - TRX.Y_MIN) / (TRX.Y_MAX - TRX.Y_MIN)) * (TRX.Y_BOT - TRX.Y_TOP)).toFixed(2));

/** 曲线上取的点数（η 每隔 0.01 一个） */
export const TR_SAMPLES = 201;

/**
 * 四条曲线的 path。下界很快掉到纵轴下限以下：只画到它穿过下限的那一点（线性插值），不压在底边上。
 * 别的三条都在 [−0.2, 0.6] 里。
 */
export function trPaths(dir: TrDir): Record<'gain' | 'surr' | 'bound' | 'clip', string> {
  const pts = Array.from({ length: TR_SAMPLES }, (_, i) => {
    const eta = (i * TR_ETA.MAX) / (TR_SAMPLES - 1);
    return { eta, ...trAt(dir, eta) };
  });
  const path = (key: 'gain' | 'surr' | 'clip') => pts.map((q, i) => `${i ? 'L' : 'M'}${trX(q.eta)} ${trY(q[key])}`).join(' ');
  const bound: string[] = [];
  for (let i = 0; i < pts.length; i++) {
    const q = pts[i];
    if (q.bound >= TRX.Y_MIN) {
      bound.push(`${i ? 'L' : 'M'}${trX(q.eta)} ${trY(q.bound)}`);
      continue;
    }
    const a = pts[i - 1];
    const t = (a.bound - TRX.Y_MIN) / (a.bound - q.bound);
    bound.push(`L${trX(a.eta + t * (q.eta - a.eta))} ${trY(TRX.Y_MIN)}`);
    break;
  }
  return { gain: path('gain'), surr: path('surr'), bound: bound.join(' '), clip: path('clip') };
}
```

代理目标按旧策略的访问权重算（TRPO 的式 3），clip 代理按旧策略的动作概率加权、每个动作用 `clipObjective(π_new/π_old, A, 0.2)`；下界是代理目标减去 $C$ 乘三个状态里最大的 $\mathrm{KL}(\pi_\text{old}\|\pi_\text{new})$（式 9）。`trFmt` 把绝对值小于半个末位的数写成 0，负号用 `−`。

- [ ] **Step 4: 组件**

新建 `src/components/viz/TrustRegionExplorer.tsx`：

```tsx
import { TR_CLIP, TR_DELTA, TR_DIR_NAMES, TR_DIRS, TR_ETA, TR_GAMMA, TR_P0, TRX, trAt, trC, trEtaForKl, trFmt, trPaths, trX, trY, type TrDir } from '../../lib/trust-region';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  dir: TrDir;
  eta: number;
}

const BAR_LABELS = [
  ['去 s₁', '去 s₂'],
  ['r = 1', 'r = 0'],
  ['r = 2', 'r = 0'],
];
const STATE_NAMES = ['s₀（第一步）', 's₁', 's₂'];
const Y_TICKS = [-0.2, 0, 0.2, 0.4, 0.6];
const X_TICKS = [0, 0.5, 1, 1.5, 2];

/**
 * 上面是三个状态的策略：柱是走一步以后的概率，短横线是旧策略。下面是沿这个方向走 η 以后的四条曲线（都减去了 J(θ)）：
 * 真实提升（主色实线）、代理目标 L（主色虚线）、TRPO 的下界 L − C·最大 KL（灰色点线，掉到纵轴下限就不再画）、PPO 的 clip 代理（灰色实线）；竖线是当前的 η。
 * 横轴上的短竖线是平均 KL 正好等于 δ 的步长（TRPO 的一步）。
 * 联动 key：kl（KL 那一行读数 ↔ trust_region.py 里算平均 KL 的一行）、surr（代理目标的曲线和读数 ↔ 算代理目标的一行）、step（δ 的短竖线和最后一行读数 ↔ 算最大步长的一行）、
 * gain、bound、clip（各自的曲线和读数）。
 */
export function TrustRegionPlot({ dir, eta }: Props) {
  const pt = trAt(dir, eta);
  const paths = trPaths(dir);
  const C = trC();
  const etaD = trEtaForKl(dir);
  const atD = trAt(dir, etaD);
  const low = pt.bound < TRX.Y_MIN;
  const bh = (q: number) => q * TRX.BAR_H;
  const barX = (k: number, b: number) => TRX.GROUP_X[k] + (b === 0 ? -TRX.BAR_W - TRX.BAR_GAP / 2 : TRX.BAR_GAP / 2);
  const over = pt.surr - pt.gain;
  return (
    <div className="trx" data-dir={dir} data-eta={trFmt(eta, 2)}>
      <Board
        width={TRX.W}
        height={TRX.H}
        label={`沿${TR_DIR_NAMES[dir]}走 η = ${trFmt(eta, 2)}：真实提升 ${trFmt(pt.gain)}，代理目标 ${trFmt(pt.surr)}，TRPO 的下界 ${trFmt(pt.bound)}，clip 代理 ${trFmt(pt.clip)}；平均 KL ${trFmt(pt.klMean, 4)}，最大 KL ${trFmt(pt.klMax, 4)}`}
      >
        <text className="trx__title" x={4} y={10}>
          旧策略（短横线）和走一步以后的策略（柱）
        </text>
        {pt.p.map((ps, k) => (
          <g key={k}>
            <line className="trx__axis" x1={barX(k, 0) - 4} y1={TRX.BAR_Y0} x2={barX(k, 1) + TRX.BAR_W + 4} y2={TRX.BAR_Y0} />
            {ps.map((q, b) => {
              const x = barX(k, b);
              const old = TRX.BAR_Y0 - bh(TR_P0[k][b]);
              return (
                <g key={b}>
                  <rect className="trx__bar" x={x} y={TRX.BAR_Y0 - bh(q)} width={TRX.BAR_W} height={bh(q)} />
                  <line className="trx__old" x1={x - 3} y1={old} x2={x + TRX.BAR_W + 3} y2={old} />
                  <text className="trx__prob" x={x + TRX.BAR_W / 2} y={TRX.BAR_Y0 - bh(Math.max(q, TR_P0[k][b])) - 3} textAnchor="middle">
                    {trFmt(q, 2)}
                  </text>
                  <text className="trx__tick" x={x + TRX.BAR_W / 2} y={TRX.BAR_Y0 + 10} textAnchor="middle">
                    {BAR_LABELS[k][b]}
                  </text>
                </g>
              );
            })}
            <text className="trx__state" x={TRX.GROUP_X[k]} y={TRX.BAR_Y0 + 22} textAnchor="middle">
              {STATE_NAMES[k]}
            </text>
          </g>
        ))}
        <text className="trx__title" x={4} y={TRX.Y_TOP - 8}>
          {`沿${TR_DIR_NAMES[dir]}走 η 以后，减去 J(θ)`}
        </text>
        {Y_TICKS.map((t) => (
          <g key={`y${t}`}>
            <line className={t === 0 ? 'trx__axis' : 'trx__grid'} x1={TRX.X0} y1={trY(t)} x2={TRX.X1} y2={trY(t)} />
            <text className="trx__tick" x={TRX.X0 - 4} y={trY(t) + 3} textAnchor="end">
              {trFmt(t, 1)}
            </text>
          </g>
        ))}
        {X_TICKS.map((t) => (
          <text key={`x${t}`} className="trx__tick" x={trX(t)} y={TRX.Y_BOT + 11} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="trx__tick" x={TRX.X1} y={TRX.Y_BOT + 21} textAnchor="end">
          步长 η
        </text>
        <line className="trx__now" x1={trX(eta)} y1={TRX.Y_TOP} x2={trX(eta)} y2={TRX.Y_BOT} />
        <g className="trx__step" data-hl="step">
          <line className="trx__hit" x1={trX(etaD)} y1={TRX.Y_BOT - 8} x2={trX(etaD)} y2={TRX.Y_BOT} />
          <line className="trx__delta" x1={trX(etaD)} y1={TRX.Y_BOT - 8} x2={trX(etaD)} y2={TRX.Y_BOT} />
          <text className="trx__tick" x={trX(etaD) + 3} y={TRX.Y_BOT - 3}>
            KL = δ
          </text>
        </g>
        <g className="trx__clip" data-hl="clip">
          <path className="trx__hit" d={paths.clip} />
          <path className="trx__curve trx__curve--clip" d={paths.clip} />
          <circle className="trx__ring" cx={trX(eta)} cy={trY(pt.clip)} r={2.8} />
        </g>
        <g className="trx__bound" data-hl="bound">
          <path className="trx__hit" d={paths.bound} />
          <path className="trx__curve trx__curve--bound" d={paths.bound} />
          {low ? null : <circle className="trx__ring" cx={trX(eta)} cy={trY(pt.bound)} r={2.8} />}
        </g>
        <g className="trx__surr" data-hl="surr">
          <path className="trx__hit" d={paths.surr} />
          <path className="trx__curve trx__curve--surr" d={paths.surr} />
          <circle className="trx__dot" cx={trX(eta)} cy={trY(pt.surr)} r={3} />
        </g>
        <g className="trx__gain" data-hl="gain">
          <path className="trx__hit" d={paths.gain} />
          <path className="trx__curve trx__curve--gain" d={paths.gain} />
          <circle className="trx__dot" cx={trX(eta)} cy={trY(pt.gain)} r={3.5} />
        </g>
        <g className="trx__legend">
          <line className="trx__key trx__key--gain" x1={TRX.LEGEND_X[0]} y1={TRX.LEGEND_Y1} x2={TRX.LEGEND_X[0] + 14} y2={TRX.LEGEND_Y1} />
          <text x={TRX.LEGEND_X[0] + 18} y={TRX.LEGEND_Y1 + 3}>
            真实提升
          </text>
          <line className="trx__key trx__key--surr" x1={TRX.LEGEND_X[1]} y1={TRX.LEGEND_Y1} x2={TRX.LEGEND_X[1] + 14} y2={TRX.LEGEND_Y1} />
          <text x={TRX.LEGEND_X[1] + 18} y={TRX.LEGEND_Y1 + 3}>
            代理目标 L
          </text>
          <line className="trx__key trx__key--bound" x1={TRX.LEGEND_X[0]} y1={TRX.LEGEND_Y2} x2={TRX.LEGEND_X[0] + 14} y2={TRX.LEGEND_Y2} />
          <text x={TRX.LEGEND_X[0] + 18} y={TRX.LEGEND_Y2 + 3}>
            TRPO 的下界
          </text>
          <line className="trx__key trx__key--clip" x1={TRX.LEGEND_X[1]} y1={TRX.LEGEND_Y2} x2={TRX.LEGEND_X[1] + 14} y2={TRX.LEGEND_Y2} />
          <text x={TRX.LEGEND_X[1] + 18} y={TRX.LEGEND_Y2 + 3}>
            PPO 的 clip 代理
          </text>
        </g>
      </Board>
      <div className="trx__read mono">
        <p className="trx__row" data-hl="kl">
          {'平均 KL '}
          <b data-v="klmean">{trFmt(pt.klMean, 4)}</b>
          {'，最大 KL '}
          <b data-v="klmax">{trFmt(pt.klMax, 4)}</b>
          {`（η²/2 = ${trFmt((eta * eta) / 2, 4)}）`}
        </p>
        <p className="trx__row" data-hl="gain">
          {'真实提升 J(θ + ηu) − J(θ) = '}
          <b data-v="gain">{trFmt(pt.gain)}</b>
        </p>
        <p className="trx__row" data-hl="surr">
          {'代理目标 L − J(θ) = '}
          <b data-v="surr">{trFmt(pt.surr)}</b>
          {`，比真实提升${over >= 0 ? '高' : '低'} `}
          <b data-v="over">{trFmt(Math.abs(over))}</b>
        </p>
        <p className="trx__row" data-hl="bound">
          {'TRPO 的下界 L − C·最大 KL − J(θ) = '}
          <b data-v="bound">{trFmt(pt.bound)}</b>
          {`（C = ${trFmt(C, 1)}${low ? '，低于纵轴的下限' : ''}）`}
        </p>
        <p className="trx__row" data-hl="clip">
          {`PPO 的 clip 代理（ε = ${TR_CLIP}）− J(θ) = `}
          <b data-v="clip">{trFmt(pt.clip)}</b>
        </p>
        <p className="trx__row" data-hl="step">
          {`平均 KL 正好是 δ = ${TR_DELTA} 的一步：η = `}
          <b data-v="etad">{trFmt(etaD)}</b>
          {'，真实提升 '}
          <b data-v="gaind">{trFmt(atD.gain)}</b>
          {'，下界 '}
          <b data-v="boundd">{trFmt(atD.bound)}</b>
        </p>
      </div>
    </div>
  );
}

/** 选方向、拖步长，看真实提升、代理目标、TRPO 的下界和 PPO 的 clip 代理怎样分开（trust-region 页「图示」） */
export default function TrustRegionExplorer() {
  const n = Math.round(TR_ETA.MAX / TR_ETA.STEP);
  return (
    <Explorable
      label="信任域：在两步的玩具 MDP 上选普通梯度或自然梯度的方向，拖动步长 η，看真实提升、代理目标、TRPO 的下界和 PPO 的 clip 代理"
      params={[
        { key: 'dir', label: '方向', min: 0, max: 1, initial: 1, format: (v) => TR_DIR_NAMES[TR_DIRS[v]] },
        { key: 'eta', label: '步长 η', min: 0, max: n, initial: Math.round(TR_ETA.INIT / TR_ETA.STEP), format: (v) => trFmt(v * TR_ETA.STEP, 2) },
      ]}
    >
      {({ dir, eta }) => (
        <>
          <TrustRegionPlot dir={TR_DIRS[dir]} eta={+(eta * TR_ETA.STEP).toFixed(2)} />
          <p className="trx__note">
            {`第一步在 s₀ 选去 s₁ 还是去 s₂（奖励 0），第二步各有两个动作，拿到奖励就结束，折扣 γ = ${TR_GAMMA}。旧策略在 s₁ 已经很好，在 s₂ 还很差。方向 u 都归一化成 uᵀF̄u = 1（F̄ 是平均 KL 的 Fisher 矩阵），所以小步长时两种方向的平均 KL 都约等于 η²/2，可以在同样的 KL 下比较。代理目标 L 用旧策略的状态分布，看不到 s₀ 改了以后去 s₂ 的次数变了；C = 4γ·max|A|/(1 − γ)²。4 条轨迹全部枚举，精确算出。示意。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

读数里有变量的那几段都写成一个模板字符串或放进自己的 `b`，`renderToStaticMarkup` 不会插 `<!-- -->`。当前步长的竖线 `trx__now` 画在四组曲线前面，不挡指针；下界的空心圈只在它没掉出纵轴时画。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/trust-region.test.tsx`
Expected：`Tests  14 passed (14)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* ---------- TrustRegionExplorer（trust-region 的「图示」：三个状态的新旧策略，沿普通梯度或自然梯度走 η 以后的真实提升、代理目标、TRPO 的下界和 PPO 的 clip 代理） ---------- */
.trx .viz-svg { max-width: 560px; margin-inline: auto; }
.trx__bar { fill: var(--accent); }
/* 旧策略的概率是柱上的一道短横线 */
.trx__old { stroke: var(--text); stroke-width: 1.5; }
.trx__grid { stroke: var(--border); stroke-width: 1; }
.trx__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .trx__tick, .viz-svg .trx__prob { font-size: 8px; fill: var(--text-2); }
.viz-svg .trx__state, .viz-svg .trx__title { font-size: 8.5px; fill: var(--text); }
.trx__curve { fill: none; stroke-width: 1.5; }
.trx__curve--gain { stroke: var(--accent); stroke-width: 2.2; }
.trx__curve--surr { stroke: var(--accent); stroke-dasharray: 5 3; }
.trx__curve--bound { stroke: var(--text-2); stroke-width: 1.5; stroke-dasharray: 1 2; }
.trx__curve--clip { stroke: var(--text-2); }
/* 细线外面套一条透明的粗线，接得到指针 */
.viz-svg .trx__hit, .viz-svg [data-hl-on] .trx__hit { fill: none; stroke: transparent; stroke-width: 10px; }
.trx__now { stroke: var(--viz-muted); stroke-width: 1; opacity: 0.7; }
.trx__delta { stroke: var(--text); stroke-width: 1.5; }
.trx__dot { fill: var(--accent); stroke: var(--surface); stroke-width: 1.2; }
.trx__ring { fill: var(--surface); stroke: var(--text-2); stroke-width: 1.5; }
.viz-svg .trx__legend text { font-size: 8.5px; fill: var(--text-2); }
.trx__key { stroke-width: 1.5; }
.trx__key--gain { stroke: var(--accent); stroke-width: 2.2; }
.trx__key--surr { stroke: var(--accent); stroke-dasharray: 5 3; }
.trx__key--bound { stroke: var(--text-2); stroke-dasharray: 1 2; }
.trx__key--clip { stroke: var(--text-2); }
.trx__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.trx__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.trx__read b { color: var(--accent); }
.trx__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.trx__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

真实提升和代理目标用 `--accent`（实线、虚线），TRPO 的下界和 clip 代理用 `--text-2`（点线、实线），图例照这个画。曲线外面套一条 10px 的透明粗线接指针，`[data-hl-on]` 时也不变色。没有新的文字和背景组合，`contrast.test.ts` 不用改。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/trust-region.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/9c-logs/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 9 条改 `src/lib/trust-region.ts`，第 10 到 16 条改 `src/components/viz/TrustRegionExplorer.tsx`（第 12 到 16 条查哪组柱、哪条线是哪个，每条刚好挂一条测试）：
1. 第一步的优势忘了折扣：`TR_GAMMA * value2(p, i) - v0` 改成 `value2(p, i) - v0`：`12 failed`
2. 代理目标用了新策略的状态分布（那就是真实提升）：`const d = trVisits(TR_P0);` 改成 `const d = trVisits(p);`：`5 failed`
3. 系数 C 漏了 γ：`(4 * TR_GAMMA * m) / (1 - TR_GAMMA) ** 2` 改成 `(4 * m) / (1 - TR_GAMMA) ** 2`：`5 failed`
4. KL 的方向反了：`trKl(TR_P0[k], ps)` 改成 `trKl(ps, TR_P0[k])`：`5 failed`
5. 自然梯度没减去每个状态上的平均：`return as.map((x) => total * (x - m));` 改成 `return as.map((x) => total * x);`：`1 failed`
6. 普通梯度漏了 π(a|s)：`d[k] * q * A[k][b]` 改成 `d[k] * A[k][b]`：`6 failed`
7. clip 代理按新策略的概率加权：`a + TR_P0[k][b] * clipObjective` 改成 `a + q * clipObjective`：`5 failed`
8. TRPO 的下界用了平均 KL：`bound: surr - trC() * klMax,` 改成 `bound: surr - trC() * kls.reduce((s, x, k) => s + w[k] * x, 0),`：`5 failed`
9. 平均 KL 的权重没有归一化：`return d.map((x) => x / z);` 改成 `return d;`：`7 failed`
10. δ 的那一步按 2δ 找：`const etaD = trEtaForKl(dir);` 改成 `const etaD = trEtaForKl(dir, 2 * TR_DELTA);`：`3 failed`
11. 下界在纵轴下限以下时也说在里面：`const low = pt.bound < TRX.Y_MIN;` 改成 `const low = pt.bound < -1e9;`：`1 failed`
12. 真实提升的曲线画成了代理目标：`<path className="trx__curve trx__curve--gain" d={paths.gain} />` 改成 `<path className="trx__curve trx__curve--gain" d={paths.surr} />`：`1 failed`
13. 下界的曲线画成了 clip 代理：`<path className="trx__curve trx__curve--bound" d={paths.bound} />` 改成 `<path className="trx__curve trx__curve--bound" d={paths.clip} />`：`1 failed`
14. 柱画成了旧策略：`<rect className="trx__bar" x={x} y={TRX.BAR_Y0 - bh(q)} width={TRX.BAR_W} height={bh(q)} />` 改成 `<rect className="trx__bar" x={x} y={TRX.BAR_Y0 - bh(TR_P0[k][b])} width={TRX.BAR_W} height={bh(TR_P0[k][b])} />`：`1 failed`
15. 短竖线画在当前的步长上：`<line className="trx__delta" x1={trX(etaD)} y1={TRX.Y_BOT - 8} x2={trX(etaD)} y2={TRX.Y_BOT} />` 改成 `<line className="trx__delta" x1={trX(eta)} y1={TRX.Y_BOT - 8} x2={trX(eta)} y2={TRX.Y_BOT} />`：`1 failed`
16. 灰竖线不跟着步长走：`<line className="trx__now" x1={trX(eta)} y1={TRX.Y_TOP} x2={trX(eta)} y2={TRX.Y_BOT} />` 改成 `<line className="trx__now" x1={trX(0)} y1={TRX.Y_TOP} x2={trX(0)} y2={TRX.Y_BOT} />`：`1 failed`

- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `TrustRegionExplorer`（trust-region，`client:visible`）：Explorable，两个滑块：方向（普通梯度 / 自然梯度，默认自然梯度）、步长 η（0 到 2，每档 0.05，默认 0.5）。两步的玩具 MDP：第一步在 s₀ 选去 s₁ 还是去 s₂（奖励 0），第二步 s₁ 的两个动作奖励 1、0，s₂ 的两个动作奖励 2、0，折扣 γ = 0.5；旧策略 s₀ 两边各一半，s₁ 0.9 选奖励 1 的动作，s₂ 只有 0.2 选奖励 2 的动作，J = 0.325，C = 4γ·max|A|/(1 − γ)² = 12.8。方向 u 归一化成 uᵀF̄u = 1（F̄ 是平均 KL 的 Fisher 矩阵，平均 KL 按折扣访问频率 d 归一化的状态分布取），小步长时平均 KL ≈ η²/2。上面是三个状态走一步以后的策略（柱）和旧策略（短横线）；下面是四条曲线（都减去 J(θ)）：真实提升、代理目标 L（旧策略的状态分布）、TRPO 的下界 L − C·最大 KL（掉到纵轴下限 −0.2 就不再画）、PPO 的 clip 代理（ε = 0.2），横轴上的短竖线是平均 KL 正好等于 δ = 0.01 的步长。η = 0.5 时自然梯度的真实提升 0.290、代理目标 0.338、下界 −10.148、clip 代理 0.060，普通梯度的真实提升 0.149；真实提升在 η = 0.86（自然）和 0.98（普通）最大，之后下降，代理目标一直上升；平均 KL 等于 0.01 的一步在 η = 0.134 和 0.141，真实提升 0.082 和 0.051，下界已经是负的。读数是平均 KL 和最大 KL、四个值和 δ 的那一步。联动 key：`kl`（KL 那一行读数和 `trust_region.py` 里算平均 KL 的一行）、`surr`（代理目标的曲线、读数和算代理目标的一行）、`step`（δ 的短竖线、最后一行读数和 `trpo_step` 里算最大步长的一行），`gain`、`bound`、`clip`（各自的曲线和读数）。4 条轨迹全部枚举，按公式精确算出；数据和几何在 `src/lib/trust-region.ts`，clip 用 `src/lib/ppo-clip.ts` 的 `clipObjective`，softmax 用 `src/lib/attention.ts` 的；读数是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `trx__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  108 passed (108)`、`Tests  897 passed (897)`；pytest `673 passed`；`85 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`673 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1181 passed`、`11 skipped`（这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/trust-region.ts src/components/viz/TrustRegionExplorer.tsx | command grep -wE "PG|IS|MC|ESS|NPG|OOD|SAC|CQL|IQL|BC|MSE|CG|PDL|PMD|CPI"`
Expected：没有输出（注释里的 `TRPO` 在 Task 6 登记，`PPO`、`KL` 已经登记）。

- [ ] **Step 10: 提交**

```bash
git add src/lib/trust-region.ts src/components/viz/TrustRegionExplorer.tsx tests/unit/trust-region.test.tsx src/styles/viz.css README.md
git commit -m "feat: TrustRegionExplorer for trust-region (a two-step toy MDP whose first step goes to s₁ or s₂ and whose second step pays 1 or 0 in s₁ and 2 or 0 in s₂, with γ = 0.5 and an old policy that is good in s₁ (0.9) and poor in s₂ (0.2); a direction slider for the vanilla or the natural gradient, both normalised to uᵀF̄u = 1 so that the mean KL is about η²/2 for small steps, and a step slider; bars for the new policy over ticks for the old one, and against the step the true improvement, the surrogate with the old state distribution, the TRPO lower bound L − C·max KL with C = 4γ·max|A|/(1 − γ)² = 12.8 and the PPO clip surrogate, with the mean and the max KL and the step where the mean KL is δ = 0.01: the true improvement peaks at η = 0.86 (0.338) along the natural direction and at 0.98 along the vanilla one while the surrogate keeps rising, the bound is negative from the first notch, the clip surrogate flattens at 0.064, and at the δ step the natural direction gains 0.082 against 0.051, all computed exactly by enumerating the four trajectories)"
```

---

### Task 6: trust-region 知识点（NumPy 解法 + 页面 + E2E），rl-basics 模块的第九页；登记 `TRPO`；entropy-collapse、ppo-clip-gae、policy-gradient、importance-sampling 指过来

**推荐模型：** standard（内容照抄；缩写表一条、四处已有页面的指向、三处 `related`、两个已有 spec 和 README 按原文替换）

**Files:**
- Create: `solutions/rl-basics/trust_region.py`、`solutions/rl-basics/test_trust_region.py`、`src/content/topics/rl-basics/trust-region.mdx`、`tests/e2e/trust-region.spec.ts`
- Modify: `src/data/glossary.ts`（登记 `TRPO`）、`src/content/topics/alignment-rl/entropy-collapse.mdx`（一个括号、`related`）、`src/content/topics/alignment-rl/ppo-clip-gae.mdx`（一句）、`src/content/topics/rl-basics/policy-gradient.mdx`（一句、`related`，9b）、`src/content/topics/rl-basics/importance-sampling.mdx`（一句、`related`）、`tests/e2e/importance-sampling.spec.ts`（`related` 的清单、指过来的页面和测试名）、`tests/e2e/policy-gradient.spec.ts`（同上，9b）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 5 的 `TrustRegionExplorer`（默认导出）、联动 key `kl`、`surr`、`step` 和 Task 5 Interfaces 里列的类名、`data-v`；Task 2 的页面标题「重要性采样：无偏、方差与截断」和 `importance-sampling.spec.ts` 里讲 `related` 的测试（Task 4 改过的版本）。
- Produces：
  - 页面 `rl-basics/trust-region`：标题「TRPO、自然梯度与 PPO 的由来」，`order: 9`，5 道题 `trpo-why`（概念）、`trpo-bound`（概念）、`trpo-fisher`（计算）、`trpo-compare`（对比）、`trpo-clip`（开放）；`related: [policy-gradient, importance-sampling, entropy-collapse]`（Task 8 加 maxent-rl）。
  - `trust_region.py`：`softmax_fisher(pi)`、`fisher_vector_product(p, w, v)`、`conjugate_gradient(Fvp, g, iters=10, tol=1e-12)`、`mean_kl(p_old, p_new, w)`、`surrogate(p_new, A, d)`、`natural_gradient_step(z, g, Fvp, eta)`、`trpo_step(z, g, Fvp, kl_fn, surr_fn, max_kl=0.01, backtracks=10)`；区域外的 `GAMMA`、`R`、`P0`、`policy(z)`（三个状态各自的 softmax，`z` 的形状 `[3, 2]`）、`value(p)`、`advantages(p)`、`visits(p)`。
  - 缩写表的 `TRPO`（`topic: 'trust-region'`）。Task 8 的 maxent-rl 可以直接写 TRPO。
  - `importance-sampling.spec.ts` 里讲 `related` 的测试名改成「eight pages point here, and td-q-learning, kl-estimators, on-off-policy and trust-region are related both ways」。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-basics/test_trust_region.py`：

```python
import numpy as np

from trust_region import (
    GAMMA,
    P0,
    advantages,
    conjugate_gradient,
    fisher_vector_product,
    mean_kl,
    natural_gradient_step,
    policy,
    softmax_fisher,
    surrogate,
    trpo_step,
    value,
    visits,
)

Z0 = np.log(P0)
D = visits(P0)
W = D / D.sum()  # 平均 KL 用的状态分布
A = advantages(P0)
G = (D[:, None] * P0 * A).ravel()  # 精确的策略梯度 ∂J/∂z = d(s)π(a|s)A(s, a)


def Fvp(v):
    return fisher_vector_product(P0, W, v)


def kl_of(z):
    return mean_kl(P0, policy(z), W)


def surr_of(z):
    return surrogate(policy(z), A, D)


def gain_of(z):
    return value(policy(z)) - value(P0)


def test_the_toy_mdp():
    assert np.isclose(value(P0), 0.325)
    assert np.allclose(A, [[0.125, -0.125], [0.1, -0.9], [1.6, -0.4]])
    assert np.allclose((P0 * A).sum(axis=1), 0)
    assert np.allclose(D, [1, 0.25, 0.25])
    # TRPO 定理 1 的系数 C = 4γ·max|A|/(1 − γ)²
    assert np.isclose(4 * GAMMA * np.abs(A).max() / (1 - GAMMA) ** 2, 12.8)


def test_the_gradient_matches_finite_differences():
    eps = 1e-6
    num = np.array([(value(policy(Z0 + eps * e.reshape(3, 2))) - value(policy(Z0 - eps * e.reshape(3, 2)))) / (2 * eps) for e in np.eye(6)])
    assert np.allclose(num, G, atol=1e-9, rtol=0)


def test_the_softmax_fisher_is_symmetric_psd_and_blind_to_a_constant_shift():
    for pi in (np.array([0.2, 0.8]), np.array([0.5, 0.3, 0.2])):
        F = softmax_fisher(pi)
        assert np.allclose(F, F.T)
        assert np.all(np.linalg.eigvalsh(F) > -1e-12)
        assert np.allclose(F @ np.ones(len(pi)), 0)
        # 就是 score 的外积按 π 的期望
        S = np.eye(len(pi)) - pi
        assert np.allclose(sum(pi[a] * np.outer(S[a], S[a]) for a in range(len(pi))), F)


def test_the_kl_is_half_delta_f_delta_for_a_small_step():
    rng = np.random.default_rng(2026)
    for _ in range(5):
        u = rng.normal(size=6)
        quad = 0.5 * u @ Fvp(u)
        for h in (1e-2, 1e-3):
            kl = kl_of(Z0 + h * u.reshape(3, 2))
            assert abs(kl / (h * h * quad) - 1) < 0.05


def test_the_one_state_example_of_the_calculation_question():
    pi, adv = np.array([0.2, 0.8]), np.array([1.6, -0.4])
    F = softmax_fisher(pi)
    assert np.allclose(F, [[0.16, -0.16], [-0.16, 0.16]])
    g = F @ adv  # 普通梯度 π ⊙ (A − E_π[A])，这里 E_π[A] = 0
    assert np.allclose(g, pi * adv) and np.allclose(g, [0.32, -0.32])
    x = conjugate_gradient(lambda v: F @ v, g)
    assert np.allclose(x, [1, -1])  # 优势减去平均
    new = policy((np.log(pi) + 0.5 * x)[None])[0]
    assert np.allclose(new, [0.4046, 0.5954], atol=1e-4, rtol=0)
    assert np.isclose(np.sum(pi * np.log(pi / new)), 0.0954, atol=1e-4, rtol=0)
    assert np.isclose(0.5 * (0.5 * x) @ F @ (0.5 * x), 0.08)
    # 两个动作时普通梯度和自然梯度同向，只差一个倍数 2π₁π₂：这里是 0.32，π = (0.9, 0.1) 的状态只有 0.18
    assert np.allclose(g, 0.32 * x)
    pi1, adv1 = np.array([0.9, 0.1]), np.array([0.1, -0.9])
    g1 = softmax_fisher(pi1) @ adv1
    x1 = conjugate_gradient(lambda v: softmax_fisher(pi1) @ v, g1)
    assert np.allclose(x1, [0.5, -0.5]) and np.allclose(g1, 0.18 * x1)


def test_conjugate_gradient_gives_the_minimum_norm_solution():
    F = np.column_stack([Fvp(e) for e in np.eye(6)])
    x = conjugate_gradient(Fvp, G, iters=6)
    assert np.allclose(x, np.linalg.pinv(F) @ G, atol=1e-10, rtol=0)
    assert np.allclose(F @ x, G, atol=1e-10, rtol=0)
    # 每个状态的两个分量加起来是 0：不往 logits 的常数方向走
    assert np.allclose(x.reshape(3, 2).sum(axis=1), 0)


def test_the_natural_gradient_is_the_advantage_up_to_a_constant_in_each_state():
    x = conjugate_gradient(Fvp, G).reshape(3, 2)
    # F⁻¹∇J = (Σd)·(A − 每个状态上 A 的平均)；无限视野时 Σd 是 1/(1 − γ)，这里两步只有 1 + γ
    assert np.allclose(x, D.sum() * (A - A.mean(axis=1, keepdims=True)), atol=1e-10, rtol=0)
    # 新策略 ∝ π·exp(η(Σd)A)，常数被 softmax 消掉
    eta = 0.3
    p = policy(natural_gradient_step(Z0, G, Fvp, eta))
    q = P0 * np.exp(eta * D.sum() * A)
    assert np.allclose(p, q / q.sum(axis=1, keepdims=True))


def test_the_figure_numbers_along_the_normalised_natural_direction():
    # 页面的图把方向归一化成 uᵀF̄u = 1，η = 0.5 时的读数
    x = conjugate_gradient(Fvp, G)
    u = (x / np.sqrt(x @ Fvp(x))).reshape(3, 2)
    z = Z0 + 0.5 * u
    assert np.isclose(gain_of(z), 0.2901, atol=1e-4, rtol=0)
    assert np.isclose(surr_of(z), 0.3378, atol=1e-4, rtol=0)
    assert np.isclose(kl_of(z), 0.1563, atol=1e-4, rtol=0)
    kls = np.sum(P0 * np.log(P0 / policy(z)), axis=1)
    assert np.isclose(kls.max(), 0.8192, atol=1e-4, rtol=0)
    # 普通梯度归一化以后同样的 η：真实提升只有 0.149
    v = (G / np.sqrt(G @ Fvp(G))).reshape(3, 2)
    assert np.isclose(gain_of(Z0 + 0.5 * v), 0.149, atol=1e-4, rtol=0)


def test_the_trpo_bound_holds_and_the_surrogate_overestimates_large_steps():
    C = 4 * GAMMA * np.abs(A).max() / (1 - GAMMA) ** 2
    x = conjugate_gradient(Fvp, G)
    u = (x / np.sqrt(x @ Fvp(x))).reshape(3, 2)
    for eta in np.linspace(0, 2, 41):
        z = Z0 + eta * u
        kl_max = np.sum(P0 * np.log(P0 / policy(z)), axis=1).max()
        assert surr_of(z) - C * kl_max <= gain_of(z) + 1e-12
        # 表格型：每个状态上新策略的期望优势都不小于 0，真实提升不会是负的
        assert gain_of(z) >= -1e-12
    assert surr_of(Z0 + 2 * u) > gain_of(Z0 + 2 * u) + 0.2


def test_one_trpo_step_keeps_the_kl_within_delta_and_improves():
    z = trpo_step(Z0, G, Fvp, kl_of, surr_of, max_kl=0.01)
    assert kl_of(z) <= 0.01
    assert surr_of(z) > 0 and gain_of(z) > 0
    # 第一次试的步长按二次近似正好是 δ，这里真实的 KL 超了一点，退了一半
    x = conjugate_gradient(Fvp, G)
    eta = np.sqrt(2 * 0.01 / (x @ Fvp(x)))
    assert kl_of(Z0 + eta * x.reshape(3, 2)) > 0.01
    assert np.allclose(z, Z0 + 0.5 * eta * x.reshape(3, 2))
    assert 0.002 < kl_of(z) < 0.003


def test_a_trpo_step_that_cannot_improve_returns_the_old_parameters():
    z = trpo_step(Z0, -G, Fvp, kl_of, surr_of, max_kl=0.01)
    assert np.array_equal(z, Z0)
```

例子就是 Task 5 的图：`P0`、`R`、`GAMMA` 一样，访问权重 `visits(P0)` 是 1、0.25、0.25，平均 KL 的权重是它归一化以后的 `W`。测试里的精确梯度 `G` 是 $d(s)\pi(a \mid s)A(s, a)$，先和有限差分对上。图里的读数（$\eta = 0.5$ 时真实提升 0.2901、代理目标 0.3378、平均 KL 0.1563、最大 KL 0.8192，普通梯度 0.149）和 Task 5 的单元测试是同一组数。计算题的数（$\pi = (0.2, 0.8)$、$A = (1.6, -0.4)$ 时 $F^{+}g = (1, -1)$，走 0.5 以后是 $(0.4046, 0.5954)$，KL 0.0954 对二阶近似 0.08）也在这里查。一步 TRPO 的那条测试钉住了线搜索的行为：按二次近似算的最大步长，真实的平均 KL 超过 0.01，退一半以后在 0.002 到 0.003 之间。只有一处用随机数（`np.random.default_rng(2026)` 取 5 个方向查 KL 的二阶近似），只查比值在 5% 以内，和 NumPy 的版本无关。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-basics/test_trust_region.py`
Expected：`ModuleNotFoundError: No module named 'trust_region'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-basics/trust_region.py`：

```python
import numpy as np

GAMMA = 0.5
R = np.array([[1.0, 0.0], [2.0, 0.0]])  # 第二步的奖励：s₁ 的两个动作、s₂ 的两个动作
P0 = np.array([[0.5, 0.5], [0.9, 0.1], [0.2, 0.8]])  # 旧策略：s₀（去 s₁ / 去 s₂）、s₁、s₂


def policy(z):
    """三个状态各自的 softmax，z 的形状是 [3, 2]。"""
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def value(p):
    """J = Σ_a π(a|s₀)·γ·V(s_a)，V(sᵢ) = Σ_b π(b|sᵢ)R(sᵢ, b)。"""
    v = (p[1:] * R).sum(axis=1)
    return float(p[0] @ (GAMMA * v))


def advantages(p):
    """A(s₀, a) = γV(s_a) − J，A(sᵢ, b) = R(sᵢ, b) − V(sᵢ)。"""
    v = (p[1:] * R).sum(axis=1)
    return np.vstack([GAMMA * v - value(p), R - v[:, None]])


def visits(p):
    """折扣的状态访问频率 d(s) = Σ_t γ^t Pr(s_t = s)，不归一化：d(s₀) = 1，d(sᵢ) = γπ(去 sᵢ|s₀)。"""
    return np.array([1.0, GAMMA * p[0, 0], GAMMA * p[0, 1]])


# @region:main
def softmax_fisher(pi):
    # @step:1 一个状态上 softmax 对 logits 的 Fisher 矩阵：E[∇log π ∇log πᵀ] = diag(π) − ππᵀ
    return np.diag(pi) - np.outer(pi, pi)


def fisher_vector_product(p, w, v):
    # 平均 KL 的 Fisher（各状态按 w 加权、分块对角）乘一个向量，不用存下整个矩阵
    v = v.reshape(p.shape)
    return np.concatenate([w[s] * softmax_fisher(p[s]) @ v[s] for s in range(len(p))])


def conjugate_gradient(Fvp, g, iters=10, tol=1e-12):
    # @step:2 共轭梯度：只用 F 乘向量，解 F x = g
    # ⚠️ softmax 的 F 是奇异的（logits 加常数不改变策略），从 0 出发得到的是最小范数的解
    x = np.zeros_like(g)
    r = g.copy()
    d = r.copy()
    rr = r @ r
    for _ in range(iters):
        if rr < tol:
            break
        Fd = Fvp(d)
        a = rr / (d @ Fd)
        x += a * d
        r -= a * Fd
        rr, rr_old = r @ r, rr
        d = r + (rr / rr_old) * d
    return x


def mean_kl(p_old, p_new, w):
    # 按状态的权重 w 平均的 KL(π_old‖π_new)
    return float(w @ np.sum(p_old * np.log(p_old / p_new), axis=1))  # @hl:kl


def surrogate(p_new, A, d):
    # 代理目标 L − J(θ)：旧策略的状态分布 d，新策略的动作
    return float(np.sum(d[:, None] * p_new * A))  # @hl:surr


def natural_gradient_step(z, g, Fvp, eta):
    # @step:3 自然梯度的一步：θ + η F⁻¹g
    return z + eta * conjugate_gradient(Fvp, g).reshape(z.shape)


def trpo_step(z, g, Fvp, kl_fn, surr_fn, max_kl=0.01, backtracks=10):
    # @step:4 方向 x = F⁻¹g；最大步长让二次近似的 KL 正好是 δ：½η²xᵀFx = δ
    x = conjugate_gradient(Fvp, g)
    eta = np.sqrt(2 * max_kl / (x @ Fvp(x)))  # @hl:step
    for _ in range(backtracks):
        # @step:5 回溯线搜索：真实的 KL 超了、或代理目标没变好，就把步长减半
        # 💡 二次近似只在小步长时准，线搜索查的是真实的 KL
        z_new = z + eta * x.reshape(z.shape)
        if kl_fn(z_new) <= max_kl and surr_fn(z_new) > 0:
            return z_new
        eta *= 0.5
    return z
# @endregion
```

`# @region:main` 里是页面上展示的七个函数；玩具 MDP、softmax 策略、回报、优势和访问权重在区域外面。`# @hl:kl` 在 `mean_kl` 的 return，`# @hl:surr` 在 `surrogate` 的 return，`# @hl:step` 在 `trpo_step` 里算最大步长的一行，和 Task 5 的图联动。最大步长在代码里叫 `eta`：TRPO 论文把它记作 $\beta$，本站的 $\beta$ 只给 KL 惩罚的系数（E6）。共轭梯度的解叫 `x`，访问权重叫 `d`，和页面的记号一样。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-basics/test_trust_region.py`
Expected：`11 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-basics/test_trust_region.py`（在仓库根目录跑，CI 版本的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`11 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/rl-basics/test_trust_region.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/rl-basics/trust_region.py .superpowers/sdd/9c-logs/trust_region.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. Fisher 矩阵漏了外积那一项：`return np.diag(pi) - np.outer(pi, pi)` 改成 `return np.diag(pi)`：`6 failed`
2. Fisher 乘向量没乘状态的权重：`w[s] * softmax_fisher(p[s]) @ v[s]` 改成 `softmax_fisher(p[s]) @ v[s]`：`4 failed`
3. 共轭梯度的残差更新反了号：`r -= a * Fd` 改成 `r += a * Fd`：`4 failed`
4. 共轭梯度的系数颠倒：`d = r + (rr / rr_old) * d` 改成 `d = r + (rr_old / rr) * d`：`3 failed`
5. KL 的方向反了：`np.sum(p_old * np.log(p_old / p_new), axis=1)` 改成 `np.sum(p_new * np.log(p_new / p_old), axis=1)`：`1 failed`
6. 代理目标没乘访问权重：`np.sum(d[:, None] * p_new * A)` 改成 `np.sum(p_new * A)`：`1 failed`
7. 最大步长漏了 2：`np.sqrt(2 * max_kl / (x @ Fvp(x)))` 改成 `np.sqrt(max_kl / (x @ Fvp(x)))`：`1 failed`
8. 线搜索只看代理目标、不查真实的 KL：`if kl_fn(z_new) <= max_kl and surr_fn(z_new) > 0:` 改成 `if surr_fn(z_new) > 0:`：`1 failed`
9. 线搜索不减小步长：`eta *= 0.5` 改成 `eta *= 1.0`：`1 failed`
10. 自然梯度的一步直接用了梯度：`return z + eta * conjugate_gradient(Fvp, g).reshape(z.shape)` 改成 `return z + eta * g.reshape(z.shape)`：`1 failed`

第 5、6 条只有图里的读数那一条测试抓得住（KL 的两个方向在小步长时几乎一样，代理目标少乘访问权重时下界仍然在真实提升下面），第 7 到 9 条只有一步 TRPO 的那一条抓得住。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/trust-region.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/trust-region/';
const TITLE = '「TRPO、自然梯度与 PPO 的由来」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  kl: 'return float(w @ np.sum(p_old * np.log(p_old / p_new), axis=1))',
  surr: 'return float(np.sum(d[:, None] * p_new * A))',
  step: 'eta = np.sqrt(2 * max_kl / (x @ Fvp(x)))',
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
 * D43：按实际渲染的字宽量（viewBox 宽 320）。标题、刻度、柱上柱下的字、状态名和图例不超出 viewBox；
 * 同一组里两根柱下面的字互不相碰；图例同一行的第一项和第二项的线之间至少留 4。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) => {
    const box = (t: Element) => (t as SVGGraphicsElement).getBBox();
    return [...root.querySelectorAll('.trx__legend text, .trx__title, .trx__tick, .trx__prob, .trx__state')].map((t) => ({ label: t.textContent ?? '', x0: box(t).x, x1: box(t).x + box(t).width }));
  });
  expect(m.length).toBeGreaterThan(25);
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1.5);
    expect(x.x1, `"${x.label}" ends inside`).toBeLessThanOrEqual(318.5);
  }
  for (const [a, b] of [
    ['去 s₁', '去 s₂'],
    ['r = 2', 'r = 0'],
  ]) {
    const l = m.filter((x) => x.label === a).at(-1)!;
    const r = m.filter((x) => x.label === b).at(-1)!;
    expect(l.x1, `${a} and ${b} do not touch`).toBeLessThan(r.x0 - 2);
  }
  const ones = m.filter((x) => x.label === 'r = 1' || x.label === 'r = 0').slice(0, 2);
  expect(ones[0].x1, 'the two labels under s₁ do not touch').toBeLessThan(ones[1].x0 - 2);
  const keys = await fig.locator('.trx__legend line').evaluateAll((ls) => ls.map((l) => Number(l.getAttribute('x1'))));
  expect(keys).toHaveLength(4);
  for (const label of ['真实提升', 'TRPO 的下界']) {
    const x = m.find((t) => t.label === label)!;
    expect(x.x1 + 4, label).toBeLessThanOrEqual(keys[1]);
  }
}

test('the explorer: the surrogate overestimates large steps, the TRPO bound is far below, and the clip surrogate goes flat', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：自然梯度、η = 0.5
  await expect(fig.locator('.trx')).toHaveAttribute('data-dir', 'natural');
  await expect(fig.locator('.trx')).toHaveAttribute('data-eta', '0.50');
  await expect(v('klmean')).toHaveText('0.1563');
  await expect(v('klmax')).toHaveText('0.8192');
  await expect(v('gain')).toHaveText('0.290');
  await expect(v('surr')).toHaveText('0.338');
  await expect(v('over')).toHaveText('0.048');
  await expect(v('bound')).toHaveText('−10.148');
  await expect(fig.locator('.trx__row[data-hl="bound"]')).toContainText('（C = 12.8，低于纵轴的下限）');
  await expect(v('clip')).toHaveText('0.060');
  await expect(v('etad')).toHaveText('0.134');
  await expect(v('gaind')).toHaveText('0.082');
  await expect(v('boundd')).toHaveText('−0.557');
  await expect(fig.locator('.trx__prob')).toContainText(['0.59', '0.41', '0.97', '0.03', '0.80', '0.20']);

  const eta = await setSlider(fig, '步长 η', 1);
  await expect(eta).toHaveAttribute('aria-valuetext', '0.05');
  await expect(v('gain')).toHaveText('0.029');
  await expect(v('clip')).toHaveText('0.026');
  await expect(v('bound')).toHaveText('−0.053');
  await expect(fig.locator('.trx__row[data-hl="bound"]')).not.toContainText('低于纵轴的下限');
  await expect(v('klmean')).toHaveText('0.0013');
  await eta.press('End');
  await expect(eta).toHaveAttribute('aria-valuetext', '2.00');
  await expect(v('gain')).toHaveText('0.276');
  await expect(v('surr')).toHaveText('0.499');
  await expect(v('over')).toHaveText('0.224');
  await expect(v('clip')).toHaveText('0.064');
  await expect(v('klmax')).toHaveText('7.1956');

  const dir = fig.getByRole('slider', { name: '方向', exact: true });
  await dir.focus();
  await dir.press('Home');
  await expect(dir).toHaveAttribute('aria-valuetext', '普通梯度');
  await expect(fig.locator('.trx')).toHaveAttribute('data-dir', 'vanilla');
  await expect(v('gain')).toHaveText('0.170');
  await expect(v('surr')).toHaveText('0.533');
  await expect(v('etad')).toHaveText('0.141');
  await expect(v('gaind')).toHaveText('0.051');
  await expect(v('boundd')).toHaveText('−0.112');
  await setSlider(fig, '步长 η', 10);
  await expect(v('gain')).toHaveText('0.149');
  await expect(v('surr')).toHaveText('0.220');
  await expect(v('klmean')).toHaveText('0.1270');
  await expect(fig.locator('.trx__prob')).toContainText(['0.75', '0.25', '0.93', '0.07', '0.50', '0.50']);
  await eta.press('Home');
  await expect(v('gain')).toHaveText('0.000');
  await expect(v('bound')).toHaveText('0.000');
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  // kl 只有读数一行；surr 是曲线一组加读数一行；step 是短竖线一组加读数一行；再加代码一行
  for (const [key, n] of [
    ['kl', 2],
    ['surr', 3],
    ['step', 3],
  ] as const) {
    await open(page);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('pointing at a curve, the δ mark or a readout row lights the same key, and its line of code if it has one', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key] of [
    ['.trx__surr .trx__dot', 'surr'],
    ['.trx__step text', 'step'],
    ['.trx__row[data-hl="kl"]', 'kl'],
  ] as const) {
    const fig = await open(page);
    await point(fig.locator(target), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(key === 'kl' ? 2 : 3);
  }
  for (const [target, key] of [
    ['.trx__gain .trx__dot', 'gain'],
    ['.trx__clip .trx__ring', 'clip'],
  ] as const) {
    const fig = await open(page);
    await point(fig.locator(target), mobile);
    await expect(page.locator(`[data-hl="${key}"][data-hl-on]`), key).toHaveCount(2);
    await expect(lit, key).toHaveCount(0);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/trust_region.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def softmax_fisher(pi):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="计算"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「PPO 细节：clip、GAE 与 value model」那一页');
  await expect(page.locator('.article')).toContainText('「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页');
});

test('the accent curves stay accent and the grey ones stay grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const grey = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.trx__curve--gain'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.trx__curve--surr'), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.trx__bar').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('.trx__curve--bound'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('.trx__curve--clip'), 'stroke')).toBe(grey);
  expect(await style(fig.locator('[data-v="gain"]'), 'color')).toBe(accent);
});

test('the figure fits, and every label fits the board, at both ends of the step and in both directions', async ({ page }) => {
  const fig = await open(page);
  await expectFiguresFit(page);
  await expectLabelsFit(fig);
  const eta = await setSlider(fig, '步长 η', 0);
  await expectLabelsFit(fig);
  await eta.press('End');
  await expectLabelsFit(fig);
  const dir = fig.getByRole('slider', { name: '方向', exact: true });
  await dir.focus();
  await dir.press('Home');
  await expectLabelsFit(fig);
  await eta.focus();
  await eta.press('Home');
  await expectLabelsFit(fig);
  await expectFiguresFit(page);
});

test('the glossary sends TRPO here; four pages point here, and policy-gradient, importance-sampling and entropy-collapse are related both ways', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  await expect(page.locator('#gl-trpo')).toHaveCount(1);
  await expect(page.locator('#gl-trpo .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['rl-basics/policy-gradient', 'rl-basics/importance-sampling', 'alignment-rl/entropy-collapse'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
  for (const other of others) {
    await page.goto(`${other}/`);
    await expect(page.locator('#related a[href$="rl-basics/trust-region/"]'), other).toHaveCount(1);
  }
  for (const other of ['alignment-rl/entropy-collapse', 'alignment-rl/ppo-clip-gae', 'rl-basics/policy-gradient', 'rl-basics/importance-sampling']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
  }
  await page.goto('alignment-rl/ppo-clip-gae/');
  await expect(page.locator('#gl-trpo .gl-pop__link')).toHaveAttribute('href', /\/rl-basics\/trust-region\/$/);
});

test('the rl-basics module lists trust-region ninth, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 9)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage', 'actor-critic', 'importance-sampling', 'on-off-policy', 'trust-region']);
  await expect(page.locator('article[data-topic="trust-region"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 5 的结构数：`kl` 是读数一行加代码一行，共 2；`surr` 是曲线一组、读数一行和代码一行，共 3；`step` 是短竖线一组、读数一行和代码一行，共 3；`gain`、`clip` 只有曲线一组和读数一行，代码里没有。手机上点同一个 key 第二次会取消高亮，所以两个目标之间重新打开页面。读数的期望值来自 Task 5 的单元测试，其余的用 Task 5 的代码算过（$\eta = 0.05$ 时自然梯度的真实提升 0.029、clip 代理 0.026、下界 −0.053，$\eta = 2$ 时 0.276、0.499、高估 0.224，普通梯度在 $\eta = 2$ 时 0.170、0.533，$\delta$ 的一步 0.141、0.051、−0.112）。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改别的页面之前跑（`related` 指向还不存在的页面时，构建会失败）。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/trust-region.spec.ts`
Expected：`85 page(s) built`；`16 failed`（页面还不存在，8 个测试在两个项目里都失败）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-basics/trust-region.mdx`：

```mdx
---
title: TRPO、自然梯度与 PPO 的由来
module: rl-basics
order: 9
summary: '策略梯度只给方向，不说能走多远：参数的一小步可能让策略变很多，而代理目标用的是旧策略的状态分布，步子一大就不准。性能差引理把真实提升写成新策略的状态分布下优势的累加，TRPO 据此用最大 KL 的惩罚给出改进的下界，实际改成平均 KL 不超过 δ 的约束，用共轭梯度求 Fisher 矩阵的逆乘梯度，再回溯线搜索。在 KL 的二阶近似下最陡的方向就是自然梯度，表格型 softmax 时每个 logit 按优势本身更新。PPO 用 clip 或自适应的 KL 惩罚代替约束，只用一阶优化；clip 只管被采样的 token 的比值，不是真正的信任域'
keyPoints:
  - '性能差引理：$J(\pi'') - J(\pi) = \sum_s d^{\pi''}(s) \sum_a \pi''(a \mid s) A^\pi(s, a)$，$d^{\pi''}$ 是新策略不归一化的折扣访问权重（TRPO 的式 2）。代理目标 $L_\pi(\pi'')$ 把 $d^{\pi''}$ 换成旧策略的 $d^\pi$，在 $\pi'' = \pi$ 处值和梯度都与 $J$ 相同，这个梯度就是策略梯度；两个策略离得越远，状态分布差得越多'
  - 'TRPO 的定理 1 对任意两个策略成立，换成 KL 是 $J(\pi'') \ge L_\pi(\pi'') - C\,\mathrm{KL}^{\max}(\pi, \pi'')$，$C = 4\gamma\max_{s,a}|A^\pi(s, a)|/(1-\gamma)^2$，$\mathrm{KL}^{\max}$ 是各个状态上 $\mathrm{KL}(\pi\|\pi'')$ 的最大值。优势精确、每步最大化右边时回报单调不降；按理论的 $C$ 步长太小，实际改成平均 KL 不超过 $\delta$（实验都用 0.01），论文自己说这是启发式的近似'
  - '平均 KL 在 $\Delta = 0$ 附近是 $\frac12\Delta^\top F\Delta$，$F = \mathbb E[\nabla\log\pi\,\nabla\log\pi^\top]$ 是 Fisher 矩阵。在这个约束下最大化 $g^\top\Delta$，方向是 $F^{-1}g$，这就是自然梯度（Kakade 2001）。TRPO 用共轭梯度、只靠 Fisher 乘向量求 $F^{-1}g$（论文每步 10 次迭代），最大步长让二次近似的 KL 正好是 $\delta$，再回溯线搜索，检查真实的 KL 和代理目标'
  - '表格型 softmax 时自然梯度的一步是 $\pi''(a \mid s) \propto \pi(a \mid s)\, e^{\eta A^\pi(s, a)}$，更新量里没有 $d^\pi(s)$ 和 $\pi(a \mid s)$ 这两个因子（Agarwal 等的引理 15）；普通梯度是 $d^\pi(s)\,\pi(a \mid s)\,A^\pi(s, a)$。$\pi\, e^{\eta A}$ 归一化也是 $\mathbb E_{\pi''}[A] - \frac1\eta\mathrm{KL}(\pi''\|\pi)$ 的最大值点，即以 KL 为距离的策略镜像下降的一步'
  - 'PPO 用一阶优化模仿 TRPO：clip 目标是未 clip 的代理目标的下界，或者减去 KL 惩罚、按目标 KL 调系数 $\beta$；论文比较的设置里，7 个 MuJoCo 任务上 $\epsilon = 0.2$ 的 clip 平均得分最高。clip 只限制被采样到的 token 的概率比，越过边界以后只是没有梯度，不是真正的信任域；2602.04879 改为直接约束估计出来的全变差或 KL'
stats:
  - { value: "C = 12.8", label: "本页的图里 TRPO 下界的系数 4γ·max|A|/(1 − γ)²（γ = 0.5，max|A| = 1.6）：平均 KL 正好是 0.01 的一步，自然梯度的真实提升是 0.082，下界已经是 −0.557（示意）" }
  - { value: "δ = 0.01", label: "TRPO 论文所有实验用的平均 KL 上限；共轭梯度每步迭代 10 次，Fisher 乘向量只用 10% 的数据算" }
  - { value: "0.82", label: "PPO 论文 7 个 MuJoCo 任务、各 3 个种子的平均归一化得分（随机策略 0，最好的结果 1）里 ε = 0.2 的 clip 最高；自适应 KL（目标 0.01）是 0.74，不 clip 也不加惩罚是 −0.39" }
questions:
  - id: trpo-why
    type: 概念
    q: 策略梯度已经给出了上升的方向，为什么还要限制每一步走多远？限制的应该是参数的变化，还是策略的变化？
    a: |
      **步子大了会怎样。** 策略梯度只是当前参数处的一阶信息。监督学习里一步走过头，下一步还能用同样的数据拉回来；RL 的数据由策略自己采，一次坏的更新让策略变差，下一批数据也跟着变差，可能很久回不来。代理目标还有一个专门的毛病：它用旧策略的状态分布，步子一大就会高估（见本页「面试追问」一节的第二道概念题）。本页的图里沿自然梯度走 $\eta = 2$，代理目标说提升 0.499，真实只有 0.276。

      **为什么不限制参数。** 同样大小的参数变化，对策略的影响可以差很多。softmax 的 logits 同加一个常数，策略完全不变；策略接近确定时，logits 再动很多，概率也几乎不变；概率在一半附近时，一小步就改得很明显。参数的距离还依赖参数化，同一个策略换一种参数化，欧氏距离就变了。所以信任域按策略之间的距离定义，常用 $\mathrm{KL}(\pi_\text{old}\|\pi_\theta)$，在旧策略的状态分布上取平均或取最大。

      **两件事一起做。** KL 的二阶近似是 $\frac12\Delta^\top F\Delta$，在这个度量下最陡的方向是 $F^{-1}g$，就是自然梯度；它对应的策略变化在一阶近似下和参数化无关，Kakade 2001 把普通梯度叫作 non-covariant 的。TRPO 再加上 KL 的约束和线搜索，保证实际走出去的一步不超过信任域。

      **追问：LLM 里策略的变化怎么量？** 和 PPO 的做法一样，在被采样的回答的每个位置上算新旧策略之间的 KL，再在 batch 上平均，和被 clip 的 token 比例一起看，见「PPO 细节：clip、GAE 与 value model」那一页。只有采样到的 token 时要用估计器，几种估计的偏差和方差见「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页。
  - id: trpo-bound
    type: 概念
    q: 写出性能差引理，并说明 TRPO 的代理目标 $L_\pi(\pi')$ 和真实的回报差在哪里。TRPO 的下界是什么形式、要什么条件？实际的算法为什么不直接用它？
    a: |
      **性能差引理。** 对任意两个策略

      $$
      \begin{aligned}
      &J(\pi') - J(\pi) \\
      &\quad = \sum_s d^{\pi'}(s)\sum_a \pi'(a \mid s)\,A^\pi(s, a)
      \end{aligned}
      $$

      $d^{\pi'}(s) = \sum_t \gamma^t \Pr(s_t = s \mid \pi')$，不归一化（TRPO 的式 2）。证明是裂项：$A^\pi(s_t, a_t)$ 是 $r_t + \gamma V^\pi(s_{t+1}) - V^\pi(s_t)$ 的条件期望，沿 $\pi'$ 的轨迹乘上 $\gamma^t$ 加起来，$V^\pi$ 的项两两抵消，剩下 $\pi'$ 的折扣回报减去 $V^\pi(s_0)$。Kakade & Langford 2002 的引理 6.1 和 Agarwal 等（1908.00261）的引理 2 用归一化的分布，前面多一个 $1/(1-\gamma)$。

      **代理目标差在哪里。** $L_\pi(\pi') = J(\pi) + \sum_s d^\pi(s)\sum_a \pi'(a \mid s)A^\pi(s, a)$ 只把 $d^{\pi'}$ 换成了旧策略的 $d^\pi$（式 3）。每个状态上用的是新策略的动作，这部分是对的；错在每个状态的权重，也就是新策略实际去这个状态的次数。$\pi' = \pi$ 时两者的值和梯度都相同（式 4），所以 $L$ 的梯度就是策略梯度。本页的图里，自然梯度走到 $\eta = 2$ 时 $s_2$ 被改好了，可 $s_0$ 同时在往 $s_1$ 移，去 $s_2$ 的折扣访问权重从 0.25 降到 0.10，代理目标还按 0.25 算，所以高估了 0.224。

      **下界。** TRPO 的定理 1 对任意两个策略成立：$J(\pi') \ge L_\pi(\pi') - \frac{4\gamma\max_{s,a}|A^\pi(s,a)|}{(1-\gamma)^2} D_\text{TV}^{\max}(\pi, \pi')^2$，$D_\text{TV}^{\max}$ 是各个状态上全变差的最大值。再用 $D_\text{TV}^2 \le \mathrm{KL}$ 换成 $J(\pi') \ge L_\pi(\pi') - C\,\mathrm{KL}^{\max}(\pi, \pi')$，$C = 4\gamma\max_{s,a}|A^\pi(s,a)|/(1-\gamma)^2$（式 9）。右边在 $\pi' = \pi$ 时等于 $J(\pi)$，所以每步取右边的最大值点，回报不会下降。这就是论文的算法 1，条件是优势精确、惩罚用最大 KL、系数用这个 $C$。

      **为什么不直接用。** 论文第 4 节说，按理论的 $C$ 取惩罚，步长会非常小。$C$ 和 $1/(1-\gamma)^2$ 同阶，$\gamma = 0.99$ 时 $1/(1-\gamma)^2 = 10^4$。本页的图里 $\gamma = 0.5$、$C = 12.8$，下界也只在 $\eta$ 不超过约 0.04（普通梯度）或 0.01（自然梯度）时是正的，滑块的第一格 0.05 上两者都已经是负的。所以实际的 TRPO 改成约束：最大化 $L$，平均 KL 不超过 $\delta$。最大 KL 要每个状态一个约束，难以求解；论文把平均 KL 叫作启发式的近似，单调改进的保证到这里就不严格成立了。

      **追问：保守策略迭代和这个下界什么关系？** Kakade & Langford 2002 的保守策略迭代只考虑把旧策略和一个新策略按比例混合，给出依赖混合比例的改进下界。TRPO 把它推广到任意的随机策略，用两个策略之间的全变差代替混合比例，再换成 KL。PPO 论文里的 $L^\text{CPI}$（未 clip 的代理目标）就是这个名字的来历。
  - id: trpo-fisher
    type: 计算
    q: 一个状态、两个动作，旧策略 $\pi = (0.2, 0.8)$，优势 $A = (1.6, -0.4)$（本页图里的 $s_2$）。logits 是独立参数时，写出 Fisher 矩阵、普通梯度和自然梯度。沿自然梯度走 $\eta = 0.5$ 以后的策略是什么？真实的 KL 和它的二阶近似各是多少？
    a: |
      **Fisher 矩阵。** softmax 对 logits 的 score 是 $\nabla_z\log\pi(a) = e_a - \pi$，所以 $F = \mathrm{diag}(\pi) - \pi\pi^\top$，代入 $\pi = (0.2, 0.8)$ 得到

      $$
      F = \begin{pmatrix}0.16 & -0.16\\ -0.16 & 0.16\end{pmatrix}
      $$

      它是奇异的，$F\mathbf 1 = 0$：两个 logits 同加一个常数，策略不变。

      **普通梯度。** 这个状态的 $\mathbb E_\pi[A] = 0.2 \times 1.6 - 0.8 \times 0.4 = 0$，所以 $g = \mathbb E_{a\sim\pi}[(e_a - \pi)A(a)] = \pi \odot A = (0.32, -0.32)$。

      **自然梯度。** $F$ 不可逆，取最小范数的解，共轭梯度从 0 出发得到的就是它。$F^{+}g = A - \bar A = (1, -1)$，$\bar A = 0.6$ 是两个优势的算术平均。两个动作时 $g = 2\pi_1\pi_2(A - \bar A)$，两个方向相同，只差一个系数 0.32；图里 $s_1$ 的 $\pi = (0.9, 0.1)$，这个系数只有 0.18。

      **走一步。** $z \leftarrow z + 0.5 \times (1, -1)$，新策略正比于 $(0.2e^{0.5},\ 0.8e^{-0.5})$，归一化后是 $(0.405, 0.595)$：

      $$
      \begin{aligned}
      \mathrm{KL}(\pi\|\pi') &= 0.2\ln\tfrac{0.2}{0.405} + 0.8\ln\tfrac{0.8}{0.595} \\
      &\approx 0.095
      \end{aligned}
      $$

      二阶近似是 $\frac12\Delta^\top F\Delta = \frac12 \times 0.16 = 0.08$，$\Delta = (0.5, -0.5)$。这一步不算小，近似已经偏低约 16%。

      **多个状态时。** 普通梯度在状态 $s$ 上还要乘访问权重 $d^\pi(s)$，系数 $2\pi_1\pi_2$ 也随状态变：图里 $s_0$ 的系数是 $1 \times 0.5$，$s_2$ 是 $0.25 \times 0.32 = 0.08$，同样的 KL 大部分花在了 $s_0$ 上。自然梯度对每个状态都乘同一个常数 $\sum_s d^\pi(s) = 1.5$，等于每个状态各自按优势更新，$\pi'(a \mid s) \propto \pi(a \mid s)e^{\eta A^\pi(s, a)}$（Agarwal 等的引理 15，无限视野时这个常数是 $1/(1-\gamma)$）。所以平均 KL 都是 0.01 时，自然梯度的真实提升是 0.082，普通梯度只有 0.051。

      **追问：这一步还能怎样理解？** $\pi e^{\eta A}$ 归一化正好是 $\max_{\pi'}\ \mathbb E_{a\sim\pi'}[A(a)] - \frac1\eta\mathrm{KL}(\pi'\|\pi)$ 的解。对 $\pi'(a)$ 求导并加上归一化的约束，得到 $\log\pi'(a) = \log\pi(a) + \eta A(a) + $ 常数。这是以 KL 为距离的策略镜像下降。它的 KL 是 $\mathrm{KL}(\pi'\|\pi)$，TRPO 约束的是 $\mathrm{KL}(\pi\|\pi')$，两者在 $\pi' = \pi$ 附近的二阶展开相同。
  - id: trpo-compare
    type: 对比
    q: 对照本页「图示」一节，自然策略梯度、TRPO 和 PPO 各怎样限制一步的大小？是约束还是惩罚、二阶还是一阶、怎样求解、代价各是什么？
    a: |
      **自然策略梯度。** 方向是 $F^{-1}g$，步长按学习率走（Kakade 2001）。它只保证方向在 KL 的度量下最陡，不保证一步的 KL 不超；要算 $F$ 或解 $Fx = g$。

      **TRPO。** 约束：最大化代理目标，平均 KL 不超过 $\delta$。方向同样是 $F^{-1}g$，用共轭梯度求，只要 Fisher 乘向量。论文每步做 10 次迭代，Fisher 乘向量只用 10% 的数据，这样自然梯度的一步比算一次梯度贵不了多少。最大步长 $\eta_{\max} = \sqrt{2\delta/(x^\top F x)}$（$x = F^{-1}g$）让二次近似的 KL 正好是 $\delta$，然后回溯线搜索，直到真实的 KL 不超、代理目标确实变好。论文说没有线搜索时，偶尔会走出很大的一步，性能灾难性地下降。代价是二阶的信息、每次更新只走一步。PPO 论文还说 TRPO 比较复杂，不兼容带噪声的结构（如 dropout）和参数共享（策略和价值共用网络，或者有辅助任务）。

      **PPO。** 两种一阶的替代，都可以在同一批数据上做多个 epoch 的小批量 SGD。一种是 clip 的目标，论文说取 min 以后它是未 clip 的代理目标的下界；这是对代理目标的悲观估计，不是对真实回报的界。另一种是 KL 惩罚 $L - \beta\,\overline{\mathrm{KL}}$，每次更新后量一次平均 KL，低于目标的 1/1.5 就把 $\beta$ 减半，高于 1.5 倍就加倍。PPO 论文第 2.2 节解释了 TRPO 为什么用约束：很难选一个在不同问题上、甚至同一个问题的不同阶段都好用的固定系数。论文 7 个 MuJoCo 任务的平均归一化得分里，clip 的 $\epsilon = 0.2$ 是 0.82，自适应 KL（目标 0.01）是 0.74，固定系数最好的是 0.72，不 clip 也不加惩罚是 −0.39。

      **对照本页的图。** 平均 KL 正好是 $\delta = 0.01$ 的一步，自然梯度 $\eta = 0.134$、真实提升 0.082，普通梯度 $\eta = 0.141$、真实提升 0.051，同样的 KL 下自然梯度的提升多六成。clip 代理在 $\eta$ 超过 0.04 以后就和代理目标分开，最后停在 0.064 附近，策略走得再远它也不变小；TRPO 的下界在同样的地方已经是很大的负数。

      **在 LLM 里。** RLHF 的 PPO 里有两个 KL，不要混。限制一步大小的是新旧策略之间的 KL，由 clip 管、训练时监控；reward 里减去的是到参考模型的 KL 惩罚，管的是整个训练离 SFT 模型多远，见「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页。GRPO 把后者直接加进 loss，前者仍然靠 clip。

      **追问：TRPO、自然策略梯度、PPO 和策略镜像下降是什么关系？** 策略镜像下降每步在每个状态上解 $\max_{\pi'}\mathbb E_{\pi'}[A^{\pi_k}] - \frac1\eta\mathrm{KL}(\pi'\|\pi_k)$，解是 $\pi_k e^{\eta A^{\pi_k}}$ 归一化（本页「面试追问」一节的计算题）。表格型 softmax 的自然策略梯度就是这一步，TRPO 是在 KL 球里做它的二阶近似再加线搜索，PPO 再换成一阶的 clip 或惩罚。Policy Mirror Descent with Lookahead（NeurIPS 2024）的摘要说，策略镜像下降包含自然策略梯度等经典算法，并和 TRPO、PPO 有联系。Cen 等（2007.06558）研究带熵正则的自然策略梯度，说表格型的 TRPO 可以看成同一个更新加上线搜索。2607.11626（2 位作者，读了摘要和引言）研究无正则、任意常数步长的策略镜像下降，摘要把负的 Shannon 熵列为 softmax 自然策略梯度对应的镜像映射。2609.15987（Bellman Policy Optimization，4 位作者，只看了摘要）从策略镜像下降推出一个不用 critic 的方法：只有最后奖励的自回归生成里，用 Bellman 方程把它改写成轨迹级的目标，不用估计中间状态的价值；摘要说这个目标和原来的目标有同一个唯一最优解，实际的 loss 是它的近似，数学推理上有效，没给数字。
  - id: trpo-clip
    type: 开放
    q: 为什么说 PPO 的 clip 不是真正的信任域？在自回归生成里，信任域应该按 token 定义，还是按前缀定义？
    a: |
      **clip 管不住什么。** clip 只看被采样到的 token 的概率比 $\rho_t = \pi_\theta(y_t \mid \cdot)/\pi_\text{old}(y_t \mid \cdot)$，越过 $1 \pm \epsilon$ 以后只是梯度为 0，没有力量把它拉回来，更新的步数多、学习率大时照样走得很远（「PPO 细节：clip、GAE 与 value model」那一页）。本页的图里 clip 代理停在 0.064 附近，策略再往前走它也不变，而最大 KL 已经超过 7；TRPO 的约束会把这样的一步挡掉。没被采到的 token 的概率只是跟着变，不在约束里。2602.04879 认为被采样的 token 的比值只是策略差异的单样本、带噪声的估计：低概率的 token 被罚得过重，高概率的 token 可能变化很大却约束不足。它提出 `DPPO`，直接约束估计出来的全变差或 KL，用 Binary 和 Top-K 两种近似省显存。

      **按 token 还是按前缀。** TRPO 的约束是每个状态上的 $\mathrm{KL}(\pi_\text{old}(\cdot \mid s)\|\pi_\theta(\cdot \mid s))$，在旧策略的状态分布上取平均。LLM 里状态就是前缀，按 token 的平均 KL 正是这个形式。可代理目标的误差来自状态分布的变化，而前缀的分布由前面每个 token 的策略一起决定。整条回答的 KL 等于各个位置 token 级 KL 的和（链式法则，前缀按旧策略取期望），每个位置的 KL 都小，长回答上加起来也可以很大。token 级的比值也只修正当前 token，没有修正前缀的分布，见「重要性采样：无偏、方差与截断」那一页。2605.07331（`CTPO`）用到第 $t$ 个 token 为止的累积比值修正前缀，并按累积的对数比值随 $\sqrt t$ 增长的规律放宽 clip 的边界；GSPO 先按长度取几何平均得到序列级的比值再 clip。

      **我的看法。** 按 token 的约束便宜，和现有的 PPO、GRPO 实现兼容；按前缀的约束更接近性能差引理要的东西，代价是方差和实现的复杂度。回答越长、数据越 off-policy，前缀的漂移越重要。

      **追问：最近有人怎样按前缀定义信任域？** 2610.29999（`EPIC`，7 位作者，读了摘要和第 2、3 节）从 TRPO 的单调改进出发，把前缀的累积似然比当作每一步改进项的精确重要性权重，用 $\rho - 1 - \log\rho$（$\rho$ 是前缀的累积比值）构造前缀级的信任域，得到一种序列 clip 式的方法。这个量在行为策略下的期望就是前缀分布的 KL，形式上和「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页的 $k_3$ 一样。摘要说在一个稀疏 MoE 模型的 off-policy RL 上，它好于标准的 clip 和序列级的 clip，和基于路由重放的方法相当，没给数字。2606.10968（`CPPO`，10 位作者，只看了摘要）用按位置加权的阈值（越早的 token 越严）和累积的前缀预算，限制已经偏得很远的前缀上继续偏离；摘要只说多个模型规模上训练更稳、推理准确率显著提高，没给数字。
related: [policy-gradient, importance-sampling, entropy-collapse]
papers:
  - { title: "A Natural Policy Gradient", url: "https://proceedings.neurips.cc/paper_files/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html", year: 2001 }
  - { title: "Approximately Optimal Approximate Reinforcement Learning", url: "https://homes.cs.washington.edu/~sham/papers/rl/aoarl.pdf", year: 2002 }
  - { title: "Trust Region Policy Optimization", arxiv: "1502.05477", year: 2015 }
  - { title: "Proximal Policy Optimization Algorithms", arxiv: "1707.06347", year: 2017 }
  - { title: "On the Theory of Policy Gradient Methods: Optimality, Approximation, and Distribution Shift", arxiv: "1908.00261", year: 2019 }
  - { title: "Fast Global Convergence of Natural Policy Gradient Methods with Entropy Regularization", arxiv: "2007.06558", year: 2020 }
  - { title: "Policy Mirror Descent with Lookahead", url: "https://doi.org/10.52202/079017-0833", year: 2024 }
  - { title: "Rethinking the Trust Region in LLM Reinforcement Learning", arxiv: "2602.04879", year: 2026 }
  - { title: "Rethinking Importance Sampling in LLM Policy Optimization: A Cumulative Token Perspective", arxiv: "2605.07331", year: 2026 }
  - { title: "Beyond Uniform Token-Level Trust Region in LLM Reinforcement Learning", arxiv: "2606.10968", year: 2026 }
  - { title: "On the Policy Convergence of Policy Mirror Descent Methods", arxiv: "2607.11626", year: 2026 }
  - { title: "Bellman Policy Optimization", arxiv: "2609.15987", year: 2026 }
  - { title: "EPIC: Rethinking Trust Regions for Autoregressive LLM Policies via Exact-KL Prefix Importance-Ratio Clipping", arxiv: "2610.29999", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import TrustRegionExplorer from '@/components/viz/TrustRegionExplorer';

## 直觉

策略梯度（见「策略梯度定理与 REINFORCE」那一页）告诉我们在当前参数处往哪边走回报会升高，却没说能走多远。监督学习里一步走过头，下一步还能用同样的数据拉回来；RL 的数据是策略自己采的，一次坏的更新让策略变差，下一批数据也跟着变差。

步子该按什么量？参数的距离不是好的尺子。softmax 的 logits 同加一个常数，策略不变；策略接近确定时 logits 动很多，概率几乎不动；概率在一半附近时，一小步就改得很明显。信任域改用新旧策略之间的 KL 来量，在这个范围里，用旧策略的数据估出来的代理目标还可信。

沿着这条线有几步。性能差引理说清楚代理目标差在哪里，它用的是旧策略的状态分布。TRPO 据此给出改进的下界，实际改成「平均 KL 不超过 $\delta$」的约束。在 KL 的二阶近似下最陡的方向就是自然梯度。PPO 把约束换成 clip 或 KL 惩罚，只用一阶优化，代价是 clip 不再是真正的信任域。

<mark>真实提升是新策略的状态分布下的期望优势，代理目标把状态分布换成旧策略的，步子小时才可信。TRPO 用 KL 限制步子，理论上是最大 KL 的惩罚，实际是平均 KL 的约束加共轭梯度和线搜索；最陡的方向是自然梯度 F⁻¹g。PPO 是一阶近似，clip 不是真正的信任域。</mark>

## 图示

<TrustRegionExplorer client:visible />

两步的玩具 MDP：在 $s_0$ 选去 $s_1$ 还是去 $s_2$，到了以后再选一个动作，拿到奖励就结束，折扣 $\gamma = 0.5$。旧策略在 $s_1$ 已经有 0.9 选对，在 $s_2$ 只有 0.2 选对，而 $s_2$ 选对的奖励是 2。上面的柱是走一步以后的三组策略，短横线是旧策略；下面四条曲线是沿选定的方向走步长 $\eta$ 以后的值，都减去了旧策略的期望折扣回报 $J(\theta) = 0.325$。两种方向都归一化到同样的 KL 尺度，小步长时平均 KL 约为 $\eta^2/2$，所以同一个 $\eta$ 下可以比较。

拖动步长。$\eta = 0.05$ 时四条线几乎重合（自然梯度的真实提升 0.0285、代理目标 0.0289、clip 代理 0.0258），只有 TRPO 的下界已经是负的。步长变大以后，代理目标一直往上，真实提升先升后降：自然梯度在 $\eta = 0.86$ 时最高（0.338），$\eta = 2$ 时代理目标说 0.499，真实只有 0.276。原因在 $s_0$，旧的优势说去 $s_1$ 好，策略就往 $s_1$ 移，可 $s_2$ 同时被改好了，真正去 $s_2$ 的次数却变少了，代理目标按旧策略去 $s_2$ 的次数算，看不到这一点。clip 代理在 0.064 附近变平，不再随步长变化。横轴上的短竖线是平均 KL 正好等于 $\delta = 0.01$ 的一步。切到普通梯度，同样的 KL 下真实提升从 0.082 降到 0.051，因为普通梯度在 $s_0$ 上走得多、在 $s_2$ 上走得少：$\eta = 0.5$ 时 $s_2$ 选对的概率只到 0.50，自然梯度到 0.80。这个例子是表格型的，每个状态上新策略的期望优势都不小于 0，所以真实提升不会是负的；参数共享时没有这个保证。4 条轨迹全部枚举，读数按公式精确算出，示意。电脑上把鼠标移到曲线、短竖线或读数上（手机上点一下），「手撕」里对应的一行一起高亮。

## 推导

**性能差引理。** 对任意两个策略 $\pi$、$\pi'$（TRPO 的式 1、式 2，Kakade & Langford 2002）

$$
\begin{aligned}
&J(\pi') - J(\pi) \\
&\quad = \sum_s d^{\pi'}(s)\sum_a \pi'(a \mid s)\,A^\pi(s, a)
\end{aligned}
$$

$d^{\pi'}(s) = \sum_t \gamma^t \Pr(s_t = s \mid \pi')$ 是新策略不归一化的折扣访问权重，$s_t$ 是第 $t$ 步的状态。证明只用裂项：$A^\pi(s_t, a_t)$ 是 $r_t + \gamma V^\pi(s_{t+1}) - V^\pi(s_t)$ 的条件期望，沿 $\pi'$ 的轨迹乘上 $\gamma^t$ 加起来，$V^\pi$ 的项两两抵消，剩下 $\pi'$ 的折扣回报减去 $V^\pi(s_0)$。TRPO 在式 2 后面指出，每个状态上的期望优势 $\sum_a \pi'(a \mid s)A^\pi(s, a)$ 都不小于 0 的更新，回报一定不降，策略迭代的单调性就是这样来的。

**代理目标。** 新策略的状态分布要用新策略采样才知道，TRPO 把它换成旧策略的（式 3）

$$
\begin{aligned}
&L_\pi(\pi') = J(\pi) \\
&\quad + \sum_s d^\pi(s)\sum_a \pi'(a \mid s)\,A^\pi(s, a)
\end{aligned}
$$

$\pi' = \pi$ 时 $L$ 和 $J$ 的值相同，对参数的梯度也相同（式 4），这个梯度就是策略梯度。$L$ 能用旧策略的样本估计，因为 $\sum_a \pi'(a \mid s)A^\pi(s, a) = \mathbb E_{a\sim\pi}[\rho A^\pi(s, a)]$，$\rho = \pi'(a \mid s)/\pi(a \mid s)$ 就是 PPO 的比值，见「重要性采样：无偏、方差与截断」那一页。两者的差全在状态的权重上，$J - L$ 等于 $\sum_s \big(d^{\pi'}(s) - d^\pi(s)\big)\sum_a \pi'(a \mid s)A^\pi(s, a)$，两个策略越接近，这一项越小。

**TRPO 的下界。** 定理 1 对任意两个策略成立：

$$
\begin{aligned}
J(\pi') &\ge L_\pi(\pi') - C\,D_\text{TV}^{\max}(\pi, \pi')^2 \\
C &= \frac{4\gamma\max_{s,a}|A^\pi(s,a)|}{(1-\gamma)^2}
\end{aligned}
$$

$D_\text{TV}^{\max}$ 是各个状态上全变差 $\frac12\sum_a|\pi(a \mid s) - \pi'(a \mid s)|$ 的最大值。再用 $D_\text{TV}^2 \le \mathrm{KL}$，得到 $J(\pi') \ge L_\pi(\pi') - C\,\mathrm{KL}^{\max}(\pi, \pi')$，$\mathrm{KL}^{\max}$ 是各个状态上 $\mathrm{KL}(\pi\|\pi')$ 的最大值（式 9）。右边在 $\pi' = \pi$ 时等于 $J(\pi)$，所以每步取右边的最大值点，回报不会下降，这是论文的算法 1。本页的图里 $\max|A| = 1.6$，$C = 12.8$。

<Callout type="warn">
单调改进的保证只属于算法 1：优势精确、惩罚用最大 KL、系数用理论的 $C$。实际的 TRPO 用估计的优势、平均 KL 的约束和线搜索，论文的摘要只说它「tends to give」单调改进；PPO 离这个保证更远。
</Callout>

**从惩罚到约束。** 论文第 4 节说，按理论的 $C$ 取惩罚，步长会非常小。实际的 TRPO 改成

$$
\max_\theta\ L_{\theta_\text{old}}(\theta)\quad \text{s.t.}\quad \overline{\mathrm{KL}}(\theta_\text{old}, \theta) \le \delta
$$

$\overline{\mathrm{KL}}$ 是在旧策略的状态分布上平均的 $\mathrm{KL}(\pi_{\theta_\text{old}}\|\pi_\theta)$。最大 KL 要每个状态一个约束，论文说难以求解，改用平均 KL 是启发式的近似，实验上和最大 KL 的约束差不多。所有实验都用 $\delta = 0.01$。

**自然梯度。** 平均 KL 在 $\Delta = \theta - \theta_\text{old} = 0$ 处的值和一阶导都是 0，二阶展开是

$$
\overline{\mathrm{KL}} \approx \tfrac12\Delta^\top F\Delta
$$

$F = \mathbb E\big[\nabla\log\pi\,\nabla\log\pi^\top\big]$ 是 Fisher 矩阵，状态在旧策略的状态分布上取、动作按旧策略取。把 $L$ 线性化成 $g^\top\Delta$，在 $\frac12\Delta^\top F\Delta \le \delta$ 里取最大，用拉格朗日乘子得到

$$
\Delta^* = \sqrt{\frac{2\delta}{g^\top F^{-1}g}}\;F^{-1}g
$$

方向 $F^{-1}g$ 就是自然梯度（Kakade 2001），KL 度量下最陡的方向。换一种参数化，$g$ 和 $F$ 一起变，$F^{-1}g$ 对应的策略变化在一阶近似下不变。Kakade 还证明，对指数族的策略，沿自然梯度走到无穷远，策略只剩兼容的近似价值最大的动作；换成普通梯度，只保证选到更好的动作，不一定是最好的（定理 2）。

**表格型 softmax。** 每个状态一组独立的 logits $z_s$ 时，$\nabla_{z_s}\log\pi(a \mid s) = e_a - \pi_s$，$F$ 是分块对角的，第 $s$ 块是 $w(s)\big(\mathrm{diag}(\pi_s) - \pi_s\pi_s^\top\big)$，$w$ 是归一化的状态分布。普通梯度的第 $s$ 块是 $d^\pi(s)\,\pi_s \odot A^\pi(s, \cdot)$。$F$ 的每一块都把常数方向消掉（logits 同加一个常数不改变策略），伪逆乘梯度是

$$
(F^{+}g)_s = \Big(\sum_{s'} d^\pi(s')\Big)\big(A^\pi(s, \cdot) - \bar A(s)\big)
$$

$\bar A(s)$ 是这个状态上各个动作的优势的算术平均。每个状态都乘同一个常数，所以自然梯度的一步就是 $\pi'(a \mid s) \propto \pi(a \mid s)\,e^{\eta A^\pi(s, a)}$，更新量里没有 $d^\pi(s)$ 和 $\pi(a \mid s)$ 的因子。Agarwal 等（1908.00261）的引理 15 在无限视野下把它写成 $\theta \leftarrow \theta + \frac{\eta}{1-\gamma}A^\pi$。「熵塌缩与 clip-higher」那一页用的 $\Delta z_a = \eta A_a$ 就是它。普通梯度多出来的 $d^\pi(s)\,\pi(a \mid s)$ 让访问得少的状态、概率小的动作走得慢。

**镜像下降。** $\pi e^{\eta A}$ 归一化正好是

$$
\max_{\pi'}\ \mathbb E_{a\sim\pi'}[A(a)] - \tfrac1\eta\,\mathrm{KL}(\pi'\|\pi)
$$

在每个状态上的解，这是以 KL 为距离的策略镜像下降的一步。Policy Mirror Descent with Lookahead 的摘要说，策略镜像下降包含自然策略梯度等经典的策略梯度算法，并和 TRPO、PPO 有联系。这里的 KL 是 $\mathrm{KL}(\pi'\|\pi)$，TRPO 约束的是 $\mathrm{KL}(\pi\|\pi')$，两者的二阶展开相同。

**TRPO 怎样求解。** 先用共轭梯度解 $Fx = g$，只需要 Fisher 乘向量 $v \mapsto Fv$，不用存下 $F$；论文每步迭代 10 次，Fisher 乘向量只用 10% 的数据算。再取最大步长 $\eta_{\max} = \sqrt{2\delta/(x^\top F x)}$，让二次近似的 KL 正好是 $\delta$（论文把这个步长记作 $\beta$，本页的 $\beta$ 只给 KL 惩罚的系数）。最后回溯线搜索，从 $\eta_{\max}$ 开始指数地减小步长，直到真实的平均 KL 不超过 $\delta$、代理目标确实变好。论文说没有这一步，算法偶尔会走出很大的一步，性能灾难性地下降。

**PPO 是一阶近似。** PPO 论文第 2.2 节说，TRPO 的理论其实建议用惩罚，但很难选一个在不同问题上、甚至同一个问题的不同阶段都好用的系数 $\beta$。PPO 给了两种一阶的替代，都可以在同一批数据上做多个 epoch 的小批量 SGD。一种是 clip：

$$
\begin{aligned}
L^\text{CLIP} &= \mathbb E_t\big[\min\big(\rho_t A_t, \\
&\quad \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)A_t\big)\big]
\end{aligned}
$$

$\rho_t = \pi_\theta(a_t \mid s_t)/\pi_{\theta_\text{old}}(a_t \mid s_t)$。论文说取 min 以后，它是未 clip 的代理目标的下界，这是对代理目标的悲观估计，不是对真实回报的界。另一种是 $L - \beta\,\overline{\mathrm{KL}}$，每次更新后量一次平均 KL，低于目标的 1/1.5 就把 $\beta$ 减半，高于 1.5 倍就加倍。clip 为什么不是真正的信任域，见「PPO 细节：clip、GAE 与 value model」那一页和本页「面试追问」一节的开放题。

## 手撕

NumPy：`softmax_fisher` 是一个状态上 softmax 对 logits 的 Fisher 矩阵，`fisher_vector_product` 把各个状态按权重拼成平均 KL 的 Fisher 乘向量，`conjugate_gradient` 只用它解 $Fx = g$，`mean_kl` 和 `surrogate` 是平均 KL 和代理目标，`natural_gradient_step` 是自然梯度的一步，`trpo_step` 是一步 TRPO（共轭梯度、最大步长、回溯线搜索）。例子和本页的图一样。测试检查梯度和有限差分一致，Fisher 矩阵对称半正定、常数方向在零空间里、等于 score 外积的期望，小步长时平均 KL 约等于 $\frac12\Delta^\top F\Delta$，共轭梯度的解是伪逆的最小范数解，表格型 softmax 的自然梯度在每个状态上是优势减去平均，计算题和图里的数，TRPO 的下界不超过真实提升，一步 TRPO 的 KL 不超过 $\delta$ 而且回报变好（第一次试的步长 KL 超了，退一半以后满足），以及不能改进时返回原来的参数。

<AnnotatedCode src="rl-basics/trust_region.py" region="main" />
```

`summary`、`keyPoints`、`stats` 是纯文本或只有公式（D49）；`keyPoints` 用单引号，里面的 $\pi'$ 写成 `\pi''`（YAML 的单引号转义）。`stats` 第一条是本页的图，标「示意」；后两条是论文里的数：TRPO 的 $\delta = 0.01$（第 8.1 节和附录 C 的 10 步共轭梯度、10% 的数据），PPO 的表 1（7 个 MuJoCo 任务、各 3 个种子，归一化后随机策略 0、最好的结果 1）。2026 年 6 月以后的 2606.10968、2607.11626、2609.15987、2610.29999 只出现在「**追问…**」里，写了作者数和读了哪些部分；2602.04879、2605.07331 在 6 月以前，可以进正文。`DPPO`、`CTPO`、`EPIC`、`CPPO` 只在反引号里；`CPPO` 带着 id 写（2503.22342 有一个同名的方法，E12），不单写名字。正文不写 NPG、PDL、CPI、PMD、CG、TV（写成「自然策略梯度」「性能差引理」「保守策略迭代」「策略镜像下降」「共轭梯度」「全变差」，公式里的 $D_\text{TV}$ 和 $L^\text{CPI}$ 不算）。记号（E6）：回报 $J$，步长 $\eta$，KL 上限 $\delta$（本页没有 TD 误差），PPO 的比值 $\rho_t$，不归一化的折扣访问权重 $d^\pi$（和「策略梯度定理与 REINFORCE」那一页一样；TRPO 论文记作 $\rho_\pi$），图里归一化的方向 $u$，共轭梯度的解 $x$；TRPO 论文的 $\epsilon = \max|A|$ 写成 $\max_{s,a}|A^\pi(s,a)|$、$\alpha = D_\text{TV}^{\max}$ 直接写 $D_\text{TV}^{\max}$、步长 $\beta$ 写成 $\eta_{\max}$，$\epsilon$ 只给 clip，$\beta$ 只给 KL 惩罚的系数。说「无偏」的地方都说了对什么无偏（本页只在开放题里引 `CTPO` 时出现，照摘要写成「修正前缀」，不写「无偏」）。

$J$、$\eta$、$t$ 第一次出现在正文时当场说明（「图示」一节写「沿选定的方向走步长 $\eta$」「旧策略的期望折扣回报 $J(\theta)$」，「推导」第一段写「$s_t$ 是第 $t$ 步的状态」）。页内引用写清哪一节、哪一题，例如「本页「面试追问」一节的第二道概念题」。390 宽下放不下的公式拆成两行（`aligned`），见 Step 12。

- [ ] **Step 9: 缩写表、已有页面的指向、`related` 和两个已有的 spec**

`src/data/glossary.ts`，缩写表，在 REINFORCE 后面登记 TRPO（E5）：

原文：

```ts
      topic: 'policy-gradient',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
      topic: 'policy-gradient',
    },
    {
      term: 'TRPO',
      full: 'Trust Region Policy Optimization',
      zh: '信任域策略优化',
      desc: '最大化用旧策略的状态分布算的代理目标，约束新旧策略之间的平均 KL 不超过 δ；用共轭梯度求 Fisher 矩阵的逆乘梯度，再回溯线搜索。理论上的单调改进来自最大 KL 的惩罚，实际用的平均 KL 约束是近似。',
      topic: 'trust-region',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

`src/content/topics/alignment-rl/entropy-collapse.mdx`，「推导」一节里自然策略梯度的那一句，加一个括号：

原文：

```markdown
自然策略梯度给 $\Delta z_a = \eta A_a$，所以
```

改成：

```markdown
自然策略梯度给 $\Delta z_a = \eta A_a$（来历见「TRPO、自然梯度与 PPO 的由来」那一页），所以
```

`src/content/topics/alignment-rl/entropy-collapse.mdx`，`related`：

原文：

```yaml
related: [grpo-variants, ppo-clip-gae, rl-reasoning-boundary]
```

改成：

```yaml
related: [grpo-variants, ppo-clip-gae, rl-reasoning-boundary, trust-region]
```

`src/content/topics/alignment-rl/ppo-clip-gae.mdx`，「clip 不是真正的信任域」那个 `Callout` 的最后加一句（`related` 不改）：

原文：

```markdown
训练时要同时看被 clip 的 token 比例和新旧策略之间的 KL。
```

改成：

```markdown
训练时要同时看被 clip 的 token 比例和新旧策略之间的 KL。信任域本来是怎样定义的、TRPO 怎样用 KL 约束它，见「TRPO、自然梯度与 PPO 的由来」那一页。
```

`src/content/topics/rl-basics/policy-gradient.mdx`，「**收敛。**」那一段的最后加一句（9b 的页面）：

原文：

```markdown
而接近确定的策略梯度接近 0。
```

改成：

```markdown
而接近确定的策略梯度接近 0。自然策略梯度用 Fisher 矩阵重新度量步长，表格型 softmax 下每个 logit 按优势本身更新，见「TRPO、自然梯度与 PPO 的由来」那一页。
```

`src/content/topics/rl-basics/policy-gradient.mdx`，`related`（9b 页面）：

原文：

```yaml
related: [mdp-bellman, baseline-advantage, actor-critic, loss-aggregation]
```

改成：

```yaml
related: [mdp-bellman, baseline-advantage, actor-critic, loss-aggregation, trust-region]
```

`src/content/topics/rl-basics/importance-sampling.mdx`，讲无偏的那道概念题里 PPO 比值的那一句后面加一句：

原文：

```markdown
PPO 的比值 $\pi_\theta/\pi_\text{old}$ 就是这里的 $\rho$，行为策略是采样时的旧策略。
```

改成：

```markdown
PPO 的比值 $\pi_\theta/\pi_\text{old}$ 就是这里的 $\rho$，行为策略是采样时的旧策略。这个比值怎样从 TRPO 的代理目标里来，见「TRPO、自然梯度与 PPO 的由来」那一页。
```

`src/content/topics/rl-basics/importance-sampling.mdx`，`related`：

原文：

```yaml
related: [on-off-policy, td-q-learning, kl-estimators]
```

改成：

```yaml
related: [on-off-policy, td-q-learning, trust-region, kl-estimators]
```

`tests/e2e/importance-sampling.spec.ts`，讲 `related` 的测试名：

原文：

```ts
test('seven pages point here, and td-q-learning, kl-estimators and on-off-policy are related both ways'
```

改成：

```ts
test('eight pages point here, and td-q-learning, kl-estimators, on-off-policy and trust-region are related both ways'
```

`tests/e2e/importance-sampling.spec.ts`，`related` 的清单：

原文：

```ts
  const others = ['rl-basics/td-q-learning', 'alignment-rl/kl-estimators', 'rl-basics/on-off-policy'];
```

改成：

```ts
  const others = ['rl-basics/td-q-learning', 'alignment-rl/kl-estimators', 'rl-basics/on-off-policy', 'rl-basics/trust-region'];
```

`tests/e2e/importance-sampling.spec.ts`，指过来的页面加上 trust-region：

原文：

```ts
'rl-basics/baseline-advantage', 'rl-basics/on-off-policy']) {
```

改成：

```ts
'rl-basics/baseline-advantage', 'rl-basics/on-off-policy', 'rl-basics/trust-region']) {
```

`tests/e2e/policy-gradient.spec.ts`，讲 `related` 的测试名（9b 的 spec）：

原文：

```ts
ppo-dpo-grpo, loss-aggregation and latent-reasoning point here, and mdp-bellman, baseline-advantage, actor-critic and loss-aggregation are related both ways'
```

改成：

```ts
ppo-dpo-grpo, loss-aggregation, latent-reasoning and trust-region point here, and mdp-bellman, baseline-advantage, actor-critic, loss-aggregation and trust-region are related both ways'
```

`tests/e2e/policy-gradient.spec.ts`，`related` 的清单（9b 的 spec）：

原文：

```ts
  const others = ['rl-basics/mdp-bellman', 'rl-basics/baseline-advantage', 'rl-basics/actor-critic', 'alignment-rl/loss-aggregation'];
```

改成：

```ts
  const others = ['rl-basics/mdp-bellman', 'rl-basics/baseline-advantage', 'rl-basics/actor-critic', 'alignment-rl/loss-aggregation', 'rl-basics/trust-region'];
```

`tests/e2e/policy-gradient.spec.ts`，指过来的页面加上 trust-region（9b 的 spec）：

原文：

```ts
  for (const other of ['alignment-rl/ppo-dpo-grpo', 'alignment-rl/loss-aggregation', 'reasoning/latent-reasoning']) {
```

改成：

```ts
  for (const other of ['alignment-rl/ppo-dpo-grpo', 'alignment-rl/loss-aggregation', 'reasoning/latent-reasoning', 'rl-basics/trust-region']) {
```

`README.md`，联动 key 一节，在 on-off-policy 的后面加 trust-region：

原文：

```markdown
、`penalty`（维度表的「靠什么修正」一列和 `cql_penalty_grad` 里累加梯度的一行）；
```

改成：

```markdown
、`penalty`（维度表的「靠什么修正」一列和 `cql_penalty_grad` 里累加梯度的一行）；trust-region 的 `kl`（「平均 KL」那一行读数和 `trust_region.py` 里 `mean_kl` 的 return）、`surr`（代理目标的曲线、第 3 行读数和 `surrogate` 的 return）、`step`（平均 KL 等于 δ 的短竖线、最后一行读数和 `trpo_step` 里算最大步长的一行），`gain`、`bound`、`clip` 只联动图里的曲线和读数；
```

`README.md`，现有的解法，接在 `on_off_policy.py` 后面：

原文：

```markdown
两种方法选的动作一样）、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
两种方法选的动作一样）、`rl-basics/trust_region.py`（softmax 的 Fisher 矩阵、Fisher 乘向量、共轭梯度、平均 KL、代理目标、自然梯度的一步和带回溯线搜索的 TRPO 一步，NumPy；本页图里的两步玩具 MDP：梯度和有限差分一致，Fisher 矩阵对称半正定、常数方向在零空间里、等于 score 外积的期望，小步长时平均 KL 和 ½ΔᵀFΔ 之比在 5% 以内，共轭梯度的解等于伪逆的最小范数解，自然梯度是 (1 + γ)(A − 每个状态上 A 的平均)、新策略 ∝ π·exp(η(1 + γ)A)，计算题的一个状态（π = (0.2, 0.8) 时 F⁺g = (1, −1)，走 0.5 以后是 (0.405, 0.595)，KL 0.0954 对二阶近似 0.08），图里 η = 0.5 的读数，TRPO 的下界在 η 从 0 到 2 上都不超过真实提升、真实提升不为负，一步 TRPO 第一次试的 KL 超过 0.01、退一半以后在 0.002 到 0.003 之间而且回报变好，沿负梯度时返回原来的参数）、`coding/mlp_backprop.py`（NumPy
```

四个页面都不改 `reviewed`、`updated`（都是 `reviewed: false`）。ppo-clip-gae 的 `related` 不加（9b 之后已经 5 个，E4）；entropy-collapse、ppo-clip-gae 的 spec 不查 `related`，不用改。policy-gradient 那一句接在 9b 的复核改过的「**收敛。**」一段后面，9b 合并后的原文里「而接近确定的策略梯度接近 0。」只出现一次。

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/trust-region.spec.ts tests/e2e/importance-sampling.spec.ts tests/e2e/policy-gradient.spec.ts tests/e2e/entropy-collapse.spec.ts tests/e2e/ppo-clip-gae.spec.ts`
Expected：`86 page(s) built`；`70 passed`。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  108 passed (108)`、`Tests  897 passed (897)`（本任务没有单元测试）；pytest `684 passed`；`86 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`684 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1199 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 119、对比 71、计算 64、开放 72、手撕 59，共 385 题。首页「RL 基础」的卡片是「9 个知识点 · 48 题」，「手撕代码」是「66 个知识点 · 64 题」（本页有手撕代码，没有手撕题）。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文" src/content/topics/rl-basics solutions/rl-basics`
Expected：没有输出。

去掉反引号里的内容、公式和 `papers` 的标题以后，本页的全大写缩写都已登记：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^  - \{ title:.*$","",s); s=re.sub(r"`[^`\n]*`","C",s); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); print(sorted(set(re.findall(r"(?<![A-Za-z0-9])[A-Z][A-Z0-9]+(?![A-Za-z0-9])",s))))' src/content/topics/rl-basics/trust-region.mdx
```

Expected：`['GAE', 'GRPO', 'GSPO', 'KL', 'LLM', 'MDP', 'PPO', 'REINFORCE', 'RL', 'RLHF', 'SFT', 'SGD', 'TRPO']`（`GAE` 来自「PPO 细节：clip、GAE 与 value model」这个标题；`TRPO` 是这个任务登记的）。

Run: `command grep -n "#" solutions/rl-basics/trust_region.py | sed 's/^\([0-9]*:\)[^#]*#/\1#/' | command grep -wE "PG|IS|MC|OOD|ESS|NPG|PDL|PMD|CPI|CG|TV|SAC"`
Expected：没有输出（只查注释）。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-basics/trust-region.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`trust-region.mdx [] ['1502.05477', '1707.06347'] True` 和 `[]`。TRPO、PPO 两篇在正文里叫「TRPO 论文」「PPO 论文」，不写 id，所以出现在第二个列表里；Kakade 2001、Kakade & Langford 2002、Policy Mirror Descent with Lookahead 三条是 `url`，按年份排，不参与 id 的排序检查。

每句话最多一个全角冒号（新页面和改过的四个页面）：

```bash
for f in src/content/topics/rl-basics/trust-region.mdx src/content/topics/rl-basics/importance-sampling.mdx src/content/topics/rl-basics/policy-gradient.mdx src/content/topics/alignment-rl/entropy-collapse.mdx src/content/topics/alignment-rl/ppo-clip-gae.mdx; do python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(sys.argv[1], t.strip()[:120]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' "$f"; done
```

Expected：没有输出。

- [ ] **Step 12: 量公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs rl-basics/trust-region/; done`
Expected：两种配色都是 `[1280 …] tables=[] displays=12 cut=0 minDisplaySlack=428 pageOverflow=0` 和 `[390 …] pageOverflow=0 scrollingDisplays=0`（本页没有表格）。第一版有 7 个公式在 390 上滚动（性能差引理两处 33、39px，代理目标 39px，TRPO 的下界 67px，clip 目标 45px，KL 的二阶近似 5px，计算题的 KL 23px）：前五个用 `aligned` 拆成两行（下界把系数单独写成 $C = \dots$ 一行），二阶近似后面的 Fisher 矩阵定义挪进下一句，计算题的 Fisher 矩阵定义挪进前一句。改完以后 390 上每个公式的余量最小 18px。如果实现时改了公式，390 上要重新量，不要缩字号。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs rl-basics/trust-region/`
Expected：`[1280] … scrollingPre=[] scrollingAc=[]`；390 下 `scrollingAc=[{"i":0,"over":301}]`（手撕代码在自己的框里横向滚动，和别的页面一样）。

改过的四个页面也量一遍（只加了一句话或 `related`）：

Run: `for p in rl-basics/importance-sampling/ rl-basics/policy-gradient/ alignment-rl/entropy-collapse/ alignment-rl/ppo-clip-gae/; do ORIGIN=http://127.0.0.1:4399/ SCHEME=light SHOTS=0 node .superpowers/sdd/tools/measure.mjs $p; ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs $p; done`
Expected：
- importance-sampling `tables=[] displays=6 cut=0 minDisplaySlack=421`，policy-gradient `displays=8 … minDisplaySlack=410`，entropy-collapse `displays=3 … minDisplaySlack=479`，三页 390 下 `scrollingDisplays=0`，1280 下 `scrollingPre=[] scrollingAc=[]`。
- ppo-clip-gae `tables=[] displays=4 cut=0 minDisplaySlack=358`，390 下 `scrollingDisplays=2`（`clip` 目标和 clip 区间的两个公式改之前就在自己的框里滚动，52px、19px）；1280 下 `scrollingAc=[{"i":0,"over":136}]`，改之前就有（D62），本任务只在 Callout 里加一句，不碰公式和代码。
- 四个页面都是 `pageOverflow=0`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：初始是自然梯度、$\eta = 0.5$。上面三组柱子：$s_0$ 是 0.59、0.41（「去 s₁」「去 s₂」两个字不相碰），$s_1$ 是 0.97、0.03，$s_2$ 是 0.80、0.20，黑色短横线是旧策略（0.5、0.5，0.9、0.1，0.2、0.8）。下面四条线从原点出发：主色实线（真实提升）在 $\eta = 0.86$ 附近到顶，主色虚线（代理目标）一直往上，灰色点线（下界）几乎一出发就掉出纵轴的下沿，灰色实线（clip 代理）在 0.064 附近变平；横轴上「KL = δ」的短竖线在 $\eta \approx 0.13$，灰色竖线跟着滑块。读数 6 行：平均 KL 0.1563、最大 KL 0.8192，真实提升 0.290，代理目标 0.338（高 0.048），下界 −10.148（C = 12.8，低于纵轴的下限），clip 代理 0.060，δ 的一步 $\eta = 0.134$、真实提升 0.082、下界 −0.557。切到普通梯度，$s_2$ 的柱只到 0.50，δ 的一步变成 0.141、0.051。悬停主色虚线、短竖线和第一行读数，「手撕」里分别亮起 `surrogate` 的 return、`trpo_step` 里算最大步长的一行和 `mean_kl` 的 return；悬停主色实线和 clip 代理的圆圈，只亮曲线和读数。390 下图里的字最小约 7px（按 viewBox 缩放），有几行读数折成两行，折在空格处。四个被改的页面加的那句话读起来通顺、链接能点。

- [ ] **Step 14: 提交**

```bash
git add solutions/rl-basics/trust_region.py solutions/rl-basics/test_trust_region.py src/content/topics/rl-basics/trust-region.mdx tests/e2e/trust-region.spec.ts src/data/glossary.ts src/content/topics/alignment-rl/entropy-collapse.mdx src/content/topics/alignment-rl/ppo-clip-gae.mdx src/content/topics/rl-basics/policy-gradient.mdx src/content/topics/rl-basics/importance-sampling.mdx tests/e2e/importance-sampling.spec.ts tests/e2e/policy-gradient.spec.ts README.md
git commit -m "feat: trust-region topic, the ninth page of the rl-basics module, with why the policy gradient needs a limit on the step and why it is measured by the KL between policies rather than by the parameters, the performance difference lemma and the surrogate that swaps the new state distribution for the old one (on the figure the visits to s₂ fall from 0.25 to 0.10 and the surrogate overestimates by 0.224 at η = 2), the TRPO lower bound J(π′) ≥ L − C·max KL with C = 4γ·max|A|/(1 − γ)² for any two policies and the monotonic improvement of Algorithm 1 with exact advantages, why the practical TRPO constrains the mean KL to δ = 0.01 instead (a heuristic approximation in the paper's words), the natural gradient F⁻¹g as the steepest direction under the KL metric and its tabular softmax form π′ ∝ π·e^{ηA}, policy mirror descent, conjugate gradient with Fisher-vector products, the maximal step and the backtracking line search, PPO's clip and adaptive KL penalty as first-order substitutes (0.82 against 0.74 on MuJoCo) and why the clip is not a trust region, token-level against prefix-level trust regions for LLMs, and the softmax Fisher, the Fisher-vector product, conjugate gradient, the mean KL, the surrogate, a natural-gradient step and a TRPO step with line search in NumPy on the figure's toy MDP, tests and E2E; register TRPO; entropy-collapse, ppo-clip-gae, policy-gradient and importance-sampling point here; related policy-gradient, importance-sampling and entropy-collapse both ways"
```

---

### Task 7: maxent-rl 的图（`MaxEntExplorer`，一步的 5 个回答和两步的树）

**推荐模型：** standard（全部是闭式解和一棵 4 片叶子的树；数字由测试钉住，照抄即可）

**Files:**
- Create: `src/lib/maxent-rl.ts`、`src/components/viz/MaxEntExplorer.tsx`、`tests/unit/maxent-rl.test.tsx`
- Modify: `src/styles/viz.css`（末尾追加 `mex__` 一节）、`README.md`（图组件清单）

**Interfaces:**
- Consumes：`softmax`、`entropy`（`src/lib/attention.ts`，`entropy` 跳过概率为 0 的项）、`Explorable`（`params` 的 `format` 给读屏的文字）、`Board`。页面里写 `<MaxEntExplorer client:visible />`（Task 8）。
- Produces：
  - `src/lib/maxent-rl.ts`：`ME_NAMES`（y₁ 到 y₅）、`ME_R`（1、0.8、0.6、0.3、0）、`ME_REF`（0.02、0.08、0.3、0.4、0.2）、`ME_BETAS`（13 档，0.01 到 100）、`ME_INIT`（4，即 β = 0.2）、`MeSeq`、`ME_SEQS`（`aa`、`ab`、`ba`、`bb`）、`ME_LEAF`（0.8、0.7、1、0）；`meGibbs(r, ref, beta)`（π_ref·e^{r/β} 归一化）、`meSoftValue(r, ref, beta)`（β log Σ π_ref e^{r/β}，先减最大值）、`meKl(p, q)`、`MeOne`（`pi`、`er`、`kl`、`h`、`v`）、`meOne(beta)`、`MeTree`（`v`：`s0`、`a`、`b`；`pi`：每个节点上选 a、b 的概率；`seq`；`er`）、`meTree(beta)`、`meFmt(v, digits)`；几何 `MEX`（`W` 320、`H` 184、`GROUP_X` [52, 108, 164, 220, 276]、`BAR_W` 14、`BAR_Y0` 150、`BAR_H` 110、`ROOT` [160, 34]、`MID` [[84, 100], [236, 100]]、`LEAF_X` [44, 124, 196, 276]、`LEAF_Y` 152、`NODE_R` 16）。
  - `src/components/viz/MaxEntExplorer.tsx`：命名导出 `MaxEntPlot({ beta, tree })`，默认导出 `MaxEntExplorer`（两个滑块：`例子` 0 / 1，默认 0 = 一步；`β` 0 到 12 档，默认 4 档 = 0.2）。`div.mex[data-beta][data-tree]`。一步：`text.mex__title`、`line.mex__axis`，每个回答一根空心的 `rect.mex__ref`（π_ref）和两个 `text.mex__tick`（回答名、r = …），`g.mex__gibbs[data-hl="gibbs"]` 里是 5 根主色的 `rect.mex__pi`（π*）和 5 个 `text.mex__prob`；读数 `div.mex__read` 里 3 个 `p.mex__row`，`data-hl` 依次是 `er`、`kl`、`soft`，`b[data-v]` 是 `er`、`kl`、`h`、`v`、`ident`。两步：6 条 `line.mex__edge`，`g.mex__first[data-hl="first"]` 里是根节点两条边上的 `text.mex__elabel`（另外 4 个 `text.mex__elabel` 不在组里），`g.mex__backup[data-hl="backup"]` 里每个内部节点一个 `circle.mex__node`、`text.mex__v`（soft 价值）和右边的 `text.mex__hard`（不加正则时的 max），`g.mex__seq[data-hl="seq"]` 里每片叶子一个 `text.mex__tick`（aa，R = 0.8 等）和 `text.mex__prob`（p = …）；读数 3 个 `p.mex__row`，`data-hl` 依次是 `backup`、`first`、`seq`，`b[data-v]` 是 `va`、`vb`、`v0`、`pa`、`seq`、`ter`。`p.mex__note` 是图注。
  - 联动 key：`gibbs`、`soft`、`backup`、`seq` 在 Task 8 的 `maxent_rl.py` 里各有一行；`er`、`kl`、`first` 只在图里。

- [ ] **Step 1: 写失败的单元测试**

新建 `tests/unit/maxent-rl.test.tsx`：

```tsx
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { MaxEntPlot } from '../../src/components/viz/MaxEntExplorer';
import { ME_BETAS, ME_INIT, ME_LEAF, ME_R, ME_REF, ME_SEQS, MEX, meFmt, meGibbs, meKl, meOne, meSoftValue, meTree } from '../../src/lib/maxent-rl';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const objective = (p: number[], beta: number) => p.reduce((s, x, a) => s + x * ME_R[a], 0) - beta * meKl(p, ME_REF);

describe('one step: the KL-regularised optimum', () => {
  it('is π_ref·e^{r/β} normalised, and at β = 0.2 it moves mass from y₄ to y₁, y₂ and y₃', () => {
    expect(ME_BETAS[ME_INIT]).toBe(0.2);
    const pi = meGibbs(ME_R, ME_REF, 0.2);
    const w = ME_R.map((r, a) => ME_REF[a] * Math.exp(r / 0.2));
    const z = w.reduce((s, x) => s + x, 0);
    pi.forEach((p, a) => expect(p).toBeCloseTo(w[a] / z, 12));
    expect(pi.reduce((s, p) => s + p, 0)).toBeCloseTo(1, 12);
    expect(pi.map((p) => +p.toFixed(3))).toEqual([0.193, 0.284, 0.392, 0.117, 0.013]);
  });

  it('beats every other distribution on E[r] − β·KL, and its value is the soft value β log Z', () => {
    for (const beta of ME_BETAS) {
      const one = meOne(beta);
      expect(one.v, String(beta)).toBeCloseTo(one.er - beta * one.kl, 10);
      // 往 π* 里掺一点别的分布（每个动作的独热和 π_ref），目标都变小
      for (let a = 0; a < 6; a++) {
        const q = a < 5 ? ME_R.map((_, b) => (b === a ? 1 : 0)) : ME_REF;
        const mix = one.pi.map((p, b) => 0.9 * p + 0.1 * q[b]);
        expect(objective(mix, beta), `${beta} ${a}`).toBeLessThan(objective(one.pi, beta) + 1e-12);
      }
    }
  });

  it('goes to the best answer as β → 0 and back to π_ref as β → ∞; the soft value goes from max r + β log π_ref(y₁) to E_π_ref[r]', () => {
    const small = meOne(0.01);
    expect(small.pi[0]).toBeGreaterThan(0.9999);
    expect(small.v).toBeCloseTo(1 + 0.01 * Math.log(0.02), 6);
    const big = meOne(100);
    big.pi.forEach((p, a) => expect(Math.abs(p - ME_REF[a])).toBeLessThan(0.002));
    expect(big.v).toBeCloseTo(0.384, 3);
    expect(big.kl).toBeLessThan(1e-4);
    // 中间：期望 reward 和 KL 都随 β 变小而单调变大
    for (let i = 1; i < ME_BETAS.length; i++) {
      expect(meOne(ME_BETAS[i]).er).toBeLessThan(meOne(ME_BETAS[i - 1]).er);
      expect(meOne(ME_BETAS[i]).kl).toBeLessThan(meOne(ME_BETAS[i - 1]).kl);
    }
  });

  it('with a uniform reference, KL(π‖U) = log 5 − H(π), so the KL-regularised and the entropy-regularised optima are the same', () => {
    const u = [0.2, 0.2, 0.2, 0.2, 0.2];
    const pi = meGibbs(ME_R, u, 0.5);
    const h = -pi.reduce((s, p) => s + p * Math.log(p), 0);
    expect(meKl(pi, u)).toBeCloseTo(Math.log(5) - h, 12);
    // 熵正则 max E[r] + αH 的最大值是 α log Σ e^{r/α}，比 KL 正则的 soft 价值多 β log 5
    expect(meSoftValue(ME_R, u, 0.5) + 0.5 * Math.log(5)).toBeCloseTo(0.5 * Math.log(ME_R.reduce((s, r) => s + Math.exp(r / 0.5), 0)), 12);
  });

  it('does not overflow for small β', () => {
    expect(meSoftValue([1000, 0], [0.5, 0.5], 0.01)).toBeCloseTo(1000 + 0.01 * Math.log(0.5), 8);
    expect(meGibbs([1000, 0], [0.5, 0.5], 0.01)[0]).toBe(1);
  });
});

describe('two steps: soft Bellman on the tree', () => {
  it('backs up β log(½e^{V/β} + ½e^{V/β}) from the leaves, and tends to the max as β → 0', () => {
    const t = meTree(1);
    expect(t.v.a).toBeCloseTo(Math.log(0.5 * Math.exp(0.8) + 0.5 * Math.exp(0.7)), 12);
    expect(t.v.b).toBeCloseTo(Math.log(0.5 * Math.exp(1) + 0.5), 12);
    expect(t.v.s0).toBeCloseTo(Math.log(0.5 * Math.exp(t.v.a) + 0.5 * Math.exp(t.v.b)), 12);
    const z = meTree(0.01);
    expect(z.v.s0).toBeCloseTo(1 + 0.01 * Math.log(0.25), 6);
    expect(z.seq.ba).toBeGreaterThan(0.9999);
    const far = meTree(100);
    expect(far.v.s0).toBeCloseTo((0.8 + 0.7 + 1 + 0) / 4, 2);
  });

  it('prefers the risky branch b for small β and the safe branch a once β ≥ 0.5', () => {
    expect(meTree(0.2).pi.s0[0]).toBeCloseTo(0.37, 2);
    for (const beta of ME_BETAS) expect(meTree(beta).v.a > meTree(beta).v.b, String(beta)).toBe(beta >= 0.5);
    expect(meTree(1).pi.s0[0]).toBeCloseTo(0.533, 3);
  });

  it('multiplies the token policies into the closed form over whole answers: π_ref(y)·e^{R(y)/β}/Z with π_ref(y) = 1/4', () => {
    for (const beta of ME_BETAS) {
      const t = meTree(beta);
      const direct = meGibbs(
        ME_SEQS.map((y) => ME_LEAF[y]),
        [0.25, 0.25, 0.25, 0.25],
        beta,
      );
      ME_SEQS.forEach((y, i) => expect(t.seq[y], `${beta} ${y}`).toBeCloseTo(direct[i], 12));
      expect(t.v.s0, String(beta)).toBeCloseTo(meSoftValue(ME_SEQS.map((y) => ME_LEAF[y]), [0.25, 0.25, 0.25, 0.25], beta), 12);
    }
  });
});

describe('the plot', () => {
  it('reads out one step at β = 0.2: the identity β log Z = E[r] − β·KL holds', () => {
    const html = renderToStaticMarkup(<MaxEntPlot beta={0.2} tree={false} />);
    expect(read(html, 'er')).toBe('0.691');
    expect(read(html, 'kl')).toBe('0.725');
    expect(read(html, 'h')).toBe('1.350');
    expect(read(html, 'v')).toBe('0.546');
    expect(read(html, 'ident')).toBe('0.546');
    expect(html).toContain('（π_ref 下是 0.384）');
    expect(html).toContain('（π_ref 的熵是 1.330）');
    expect(html).toContain('0.691 − 0.2 × 0.725 = ');
    expect(html).toContain('data-beta="0.2" data-tree="0"');
    expect(read(renderToStaticMarkup(<MaxEntPlot beta={0.01} tree={false} />), 'er')).toBe('1.000');
    expect(read(renderToStaticMarkup(<MaxEntPlot beta={100} tree={false} />), 'kl')).toBe('0.000');
  });

  it('reads out the tree at β = 0.2 and at β = 1', () => {
    const a = renderToStaticMarkup(<MaxEntPlot beta={0.2} tree />);
    expect(read(a, 'va')).toBe('0.756');
    expect(read(a, 'vb')).toBe('0.863');
    expect(read(a, 'v0')).toBe('0.816');
    expect(read(a, 'pa')).toBe('0.370');
    expect(a).toContain('（V(s_b) 更大）');
    expect(read(a, 'seq')).toBe('0.23、0.14、0.63、0.00');
    expect(read(a, 'ter')).toBe('0.908');
    expect(a).toContain('（不加正则时 0.8、1、1）');
    const b = renderToStaticMarkup(<MaxEntPlot beta={1} tree />);
    expect(read(b, 'pa')).toBe('0.533');
    expect(b).toContain('（V(s_a) 更大）');
    expect(b).toContain('data-beta="1" data-tree="1"');
  });

  it('draws π_ref hollow and π* solid in every group, and keeps every bar and label inside the board', () => {
    const html = renderToStaticMarkup(<MaxEntPlot beta={0.2} tree={false} />);
    expect(count(html, /class="mex__ref"/g)).toBe(5);
    expect(count(html, /class="mex__pi"/g)).toBe(5);
    // 哪组柱是哪个：空心柱画 π_ref，主色柱画 π*，柱上的数是 π*
    const pi = meOne(0.2).pi;
    const bh = (p: number) => p * MEX.BAR_H;
    for (let a = 0; a < 5; a++) {
      const x = MEX.GROUP_X[a];
      expect(html).toContain(`<rect class="mex__ref" x="${x - MEX.BAR_W - 1}" y="${MEX.BAR_Y0 - bh(ME_REF[a])}" width="${MEX.BAR_W}" height="${bh(ME_REF[a])}"></rect>`);
      expect(html).toContain(`<rect class="mex__pi" x="${x + 1}" y="${MEX.BAR_Y0 - bh(pi[a])}" width="${MEX.BAR_W}" height="${bh(pi[a])}"></rect>`);
    }
    expect(html).toContain(`<g class="mex__gibbs" data-hl="gibbs"><rect class="mex__pi"`);
    for (const p of ['0.19', '0.28', '0.39', '0.12', '0.01']) expect(html).toContain(`>${p}</text>`);
    expect(MEX.BAR_Y0 - MEX.BAR_H - 12).toBeGreaterThan(12);
    expect(MEX.BAR_Y0 + 24).toBeLessThanOrEqual(MEX.H - 4);
    expect(MEX.GROUP_X[0] - MEX.BAR_W - 1).toBeGreaterThan(20);
    expect(MEX.GROUP_X[4] + 1 + MEX.BAR_W).toBeLessThan(MEX.W - 20);
  });

  it('writes the soft value in every node of the tree, the max next to it, π* on the edges and the probability of every answer at the leaves', () => {
    const html = renderToStaticMarkup(<MaxEntPlot beta={0.2} tree />);
    const t = meTree(0.2);
    expect(count(html, /class="mex__node"/g)).toBe(3);
    expect(count(html, /class="mex__edge"/g)).toBe(6);
    // 哪个节点写哪个值：根、s_a、s_b 各写自己的 soft 价值和不加正则时的 max
    const node = (x: number, y: number, v: number, hard: number) =>
      `<circle class="mex__node" cx="${x}" cy="${y}" r="${MEX.NODE_R}"></circle><text class="mex__v" x="${x}" y="${y + 3}" text-anchor="middle">${meFmt(v)}</text><text class="mex__hard" x="${x + MEX.NODE_R + 3}" y="${y + 3}">max ${hard}</text>`;
    expect(html).toContain(node(MEX.ROOT[0], MEX.ROOT[1], t.v.s0, 1));
    expect(html).toContain(node(MEX.MID[0][0], MEX.MID[0][1], t.v.a, 0.8));
    expect(html).toContain(node(MEX.MID[1][0], MEX.MID[1][1], t.v.b, 1));
    expect(html).toContain('<g class="mex__first" data-hl="first"><text class="mex__elabel"');
    expect(html).toContain('>a 0.37</text>');
    expect(html).toContain('>b 0.63</text>');
    for (const [y, p] of [
      ['aa', '0.23'],
      ['ab', '0.14'],
      ['ba', '0.63'],
      ['bb', '0.00'],
    ]) {
      const i = ME_SEQS.indexOf(y as (typeof ME_SEQS)[number]);
      expect(html).toContain(`<text class="mex__tick" x="${MEX.LEAF_X[i]}" y="${MEX.LEAF_Y}" text-anchor="middle">${y}，R = ${ME_LEAF[y as (typeof ME_SEQS)[number]]}</text><text class="mex__prob" x="${MEX.LEAF_X[i]}" y="${MEX.LEAF_Y + 12}" text-anchor="middle">p = ${p}</text>`);
    }
    expect(MEX.LEAF_Y + 12).toBeLessThanOrEqual(MEX.H - 4);
  });

  it('links the bars, the tree and the readouts by key', () => {
    const one = renderToStaticMarkup(<MaxEntPlot beta={0.2} tree={false} />);
    for (const k of ['gibbs', 'er', 'kl', 'soft']) expect(count(one, new RegExp(`data-hl="${k}"`, 'g')), k).toBe(1);
    const two = renderToStaticMarkup(<MaxEntPlot beta={0.2} tree />);
    for (const k of ['backup', 'first', 'seq']) expect(count(two, new RegExp(`data-hl="${k}"`, 'g')), k).toBe(2);
    expect(two).not.toContain('data-hl="gibbs"');
    expect(meFmt(-0.0004)).toBe('0.000');
    expect(meFmt(1.5, 1)).toBe('1.5');
  });
});
```

一步：对 π 最大化 $\mathbb{E}_\pi[r] - \beta\,\mathrm{KL}(\pi\|\pi_\text{ref})$，闭式解 $\pi^*(y) = \pi_\text{ref}(y)e^{r(y)/\beta}/Z$，最大值是 $\beta\log Z$，并且 $\beta\log Z = \mathbb{E}_{\pi^*}[r] - \beta\,\mathrm{KL}(\pi^*\|\pi_\text{ref})$（把 $\log\pi^*$ 代进 KL 就得到）。$\beta = 0.2$ 时 $\pi^* = (0.193, 0.284, 0.392, 0.117, 0.013)$。$\beta \to 0$ 时 soft 价值趋于 $\max r + \beta\log\pi_\text{ref}(y_1) = 1 + 0.01\log 0.02$，$\beta \to \infty$ 时趋于 $\pi_\text{ref}$ 下的期望 reward 0.384。两步：每个节点的参考策略是均匀的，所以每一步的 KL 正则 $\beta\,\mathrm{KL}(\pi\|U)$ 等于熵正则 $-\beta H(\pi)$ 加常数 $\beta\log 2$；soft 回传 $V(s) = \beta\log\sum_{a}\tfrac12 e^{V(s')/\beta}$，每个节点的策略按子节点的 soft 价值取 Gibbs 策略，一路乘下来就是整条回答上的闭式解（参考概率是 $\tfrac14$）。$\beta = 0.2$ 时 $V(s_a) = 0.756$、$V(s_b) = 0.863$、$V(s_0) = 0.816$；$\beta \ge 0.5$ 时 $V(s_a) > V(s_b)$。测试里「哪组柱是哪个」「哪个节点写哪个值」用整段 SVG 片段 `toContain`，换掉任何一组都只挂一条测试。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npx vitest run tests/unit/maxent-rl.test.tsx`
Expected：`Test Files  1 failed (1)`，`Error: Cannot find module '../../src/components/viz/MaxEntExplorer'`（或 `../../src/lib/maxent-rl`）。

- [ ] **Step 3: 两个例子的数和几何**

新建 `src/lib/maxent-rl.ts`：

```ts
import { entropy, softmax } from './attention';

/**
 * maxent-rl 页的两个例子（都是编的）。
 * 一步：一道题、5 个回答 y₁ 到 y₅，reward r 和参考策略 π_ref 固定；对 π 最大化 E_π[r] − β·KL(π‖π_ref)，
 * 闭式解是 π* ∝ π_ref·e^{r/β}，最大值是 soft 价值 V = β log Σ π_ref e^{r/β} = E_{π*}[r] − β·KL(π*‖π_ref)。
 * 两步：词表 {a, b}、长度 2 的确定树，4 条回答 aa、ab、ba、bb 只在最后拿 reward，每个节点的参考策略是均匀的；
 * 从叶子往上做 soft 回传 V(s) = β log Σ ½ e^{V(子节点)/β}，每个节点的策略是对子节点 soft 价值的 Gibbs 策略。
 */
export const ME_NAMES = ['y₁', 'y₂', 'y₃', 'y₄', 'y₅'] as const;
export const ME_R = [1, 0.8, 0.6, 0.3, 0];
export const ME_REF = [0.02, 0.08, 0.3, 0.4, 0.2];
/** β 滑块的 13 档：0.01 到 100，每个数量级取 1、2、5 */
export const ME_BETAS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100];
/** 初始 β = 0.2 */
export const ME_INIT = 4;
export type MeSeq = 'aa' | 'ab' | 'ba' | 'bb';
export const ME_SEQS: MeSeq[] = ['aa', 'ab', 'ba', 'bb'];
export const ME_LEAF: Record<MeSeq, number> = { aa: 0.8, ab: 0.7, ba: 1, bb: 0 };

/** Gibbs 策略 π ∝ π_ref·e^{r/β}（在 log 空间里加，再 softmax） */
export function meGibbs(r: number[], ref: number[], beta: number): number[] {
  return softmax(r.map((x, a) => Math.log(ref[a]) + x / beta));
}

/** soft 价值 β log Σ π_ref e^{r/β}：先减去最大值，β 小时 e^{r/β} 不会溢出 */
export function meSoftValue(r: number[], ref: number[], beta: number): number {
  const m = Math.max(...r);
  return m + beta * Math.log(r.reduce((s, x, a) => s + ref[a] * Math.exp((x - m) / beta), 0));
}

/** KL(p‖q)，p = 0 的项记为 0 */
export function meKl(p: number[], q: number[]): number {
  return p.reduce((s, x, a) => (x > 0 ? s + x * Math.log(x / q[a]) : s), 0);
}

export interface MeOne {
  pi: number[];
  er: number;
  kl: number;
  h: number;
  v: number;
}

/** 一步的例子在 β 下的最优策略、期望 reward、KL、熵和 soft 价值 */
export function meOne(beta: number): MeOne {
  const pi = meGibbs(ME_R, ME_REF, beta);
  return { pi, er: pi.reduce((s, p, a) => s + p * ME_R[a], 0), kl: meKl(pi, ME_REF), h: entropy(pi), v: meSoftValue(ME_R, ME_REF, beta) };
}

export interface MeTree {
  /** 内部节点的 soft 价值：s₀、s_a、s_b */
  v: { s0: number; a: number; b: number };
  /** 每个节点上选 a、选 b 的概率 */
  pi: { s0: number[]; a: number[]; b: number[] };
  /** 4 条回答的概率（一路乘下来） */
  seq: Record<MeSeq, number>;
  /** 期望 reward */
  er: number;
}

const HALF = [0.5, 0.5];

/** 两步的树在 β 下的 soft 回传 */
export function meTree(beta: number): MeTree {
  const qa = [ME_LEAF.aa, ME_LEAF.ab];
  const qb = [ME_LEAF.ba, ME_LEAF.bb];
  const v = { a: meSoftValue(qa, HALF, beta), b: meSoftValue(qb, HALF, beta), s0: 0 };
  v.s0 = meSoftValue([v.a, v.b], HALF, beta);
  const pi = { s0: meGibbs([v.a, v.b], HALF, beta), a: meGibbs(qa, HALF, beta), b: meGibbs(qb, HALF, beta) };
  const seq = { aa: pi.s0[0] * pi.a[0], ab: pi.s0[0] * pi.a[1], ba: pi.s0[1] * pi.b[0], bb: pi.s0[1] * pi.b[1] };
  return { v, pi, seq, er: ME_SEQS.reduce((s, y) => s + seq[y] * ME_LEAF[y], 0) };
}

/** 读数：最多 digits 位小数，负号用 −；很小的数写成 0.000…，不写 −0.000 */
export function meFmt(v: number, digits = 3): string {
  if (Math.abs(v) < 0.5 * 10 ** -digits) return (0).toFixed(digits);
  return v.toFixed(digits).replace('-', '−');
}

/** 图的几何：一步是 5 组柱，两步是一棵树；两种画法用同一块画板 */
export const MEX = {
  W: 320,
  H: 184,
  GROUP_X: [52, 108, 164, 220, 276],
  BAR_W: 14,
  BAR_Y0: 150,
  BAR_H: 110,
  ROOT: [160, 34] as const,
  MID: [
    [84, 100],
    [236, 100],
  ] as const,
  LEAF_X: [44, 124, 196, 276],
  LEAF_Y: 152,
  NODE_R: 16,
} as const;
```

`meGibbs` 在 log 空间里加 $\log\pi_\text{ref} + r/\beta$ 再 softmax；`meSoftValue` 先减去最大的 $r$，$\beta = 0.01$ 时 $e^{100}$ 也不会溢出。`meFmt` 把绝对值小于半个末位的数写成 0，负号用 `−`。

- [ ] **Step 4: 组件**

新建 `src/components/viz/MaxEntExplorer.tsx`：

```tsx
import { ME_BETAS, ME_INIT, ME_LEAF, ME_NAMES, ME_R, ME_REF, ME_SEQS, MEX, meFmt, meOne, meTree } from '../../lib/maxent-rl';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  beta: number;
  tree: boolean;
}

const REF_ER = ME_R.reduce((s, x, a) => s + x * ME_REF[a], 0);
const REF_H = ME_REF.reduce((s, p) => s - p * Math.log(p), 0);
const HARD = { s0: Math.max(ME_LEAF.aa, ME_LEAF.ab, ME_LEAF.ba, ME_LEAF.bb), a: Math.max(ME_LEAF.aa, ME_LEAF.ab), b: Math.max(ME_LEAF.ba, ME_LEAF.bb) };

/** 一步：5 组柱，空心的是 π_ref，主色实心的是 π*，柱上写 π* 的值，柱下写回答和 reward */
function OneStep({ beta }: { beta: number }) {
  const one = meOne(beta);
  const bh = (p: number) => p * MEX.BAR_H;
  return (
    <>
      <text className="mex__title" x={4} y={10}>
        参考策略 π_ref（空心）和最优策略 π*（实心）
      </text>
      <line className="mex__axis" x1={MEX.GROUP_X[0] - 22} y1={MEX.BAR_Y0} x2={MEX.GROUP_X[4] + 22} y2={MEX.BAR_Y0} />
      {ME_NAMES.map((name, a) => {
        const x = MEX.GROUP_X[a];
        return (
          <g key={name}>
            <rect className="mex__ref" x={x - MEX.BAR_W - 1} y={MEX.BAR_Y0 - bh(ME_REF[a])} width={MEX.BAR_W} height={bh(ME_REF[a])} />
            <text className="mex__tick" x={x} y={MEX.BAR_Y0 + 12} textAnchor="middle">
              {name}
            </text>
            <text className="mex__tick" x={x} y={MEX.BAR_Y0 + 24} textAnchor="middle">
              {`r = ${ME_R[a]}`}
            </text>
          </g>
        );
      })}
      <g className="mex__gibbs" data-hl="gibbs">
        {one.pi.map((p, a) => (
          <rect key={a} className="mex__pi" x={MEX.GROUP_X[a] + 1} y={MEX.BAR_Y0 - bh(p)} width={MEX.BAR_W} height={bh(p)} />
        ))}
        {one.pi.map((p, a) => (
          <text key={`p${a}`} className="mex__prob" x={MEX.GROUP_X[a] + 1 + MEX.BAR_W / 2} y={MEX.BAR_Y0 - bh(Math.max(p, ME_REF[a])) - 3} textAnchor="middle">
            {meFmt(p, 2)}
          </text>
        ))}
      </g>
    </>
  );
}

/** 两步：一棵深度 2 的树，内部节点写 soft 价值（右边灰字是不加正则时的 max），边上写 π*，叶子写回答、reward 和这条回答的概率 */
function TwoStep({ beta }: { beta: number }) {
  const t = meTree(beta);
  const [rx, ry] = MEX.ROOT;
  const nodes = [
    { x: rx, y: ry, v: t.v.s0, hard: HARD.s0 },
    { x: MEX.MID[0][0], y: MEX.MID[0][1], v: t.v.a, hard: HARD.a },
    { x: MEX.MID[1][0], y: MEX.MID[1][1], v: t.v.b, hard: HARD.b },
  ];
  const edges = [
    { x1: rx, y1: ry, x2: MEX.MID[0][0], y2: MEX.MID[0][1], label: `a ${meFmt(t.pi.s0[0], 2)}`, first: true },
    { x1: rx, y1: ry, x2: MEX.MID[1][0], y2: MEX.MID[1][1], label: `b ${meFmt(t.pi.s0[1], 2)}`, first: true },
    ...ME_SEQS.map((y, i) => {
      const mid = MEX.MID[i < 2 ? 0 : 1];
      const p = (i < 2 ? t.pi.a : t.pi.b)[i % 2];
      return { x1: mid[0], y1: mid[1], x2: MEX.LEAF_X[i], y2: MEX.LEAF_Y - 10, label: `${y[1]} ${meFmt(p, 2)}`, first: false };
    }),
  ];
  const edgeLabel = (e: (typeof edges)[number]) => {
    const left = e.x2 < e.x1;
    return (
      <text key={e.label + e.x2} className="mex__elabel" x={(e.x1 + e.x2) / 2 + (left ? -5 : 5)} y={(e.y1 + e.y2) / 2} textAnchor={left ? 'end' : 'start'}>
        {e.label}
      </text>
    );
  };
  return (
    <>
      <text className="mex__title" x={4} y={10}>
        两步的树：节点里是 soft 价值，边上是 π*
      </text>
      {edges.map((e) => (
        <line key={`e${e.x2}${e.y2}`} className="mex__edge" x1={e.x1} y1={e.y1} x2={e.x2} y2={e.y2} />
      ))}
      <g className="mex__first" data-hl="first">
        {edges.filter((e) => e.first).map(edgeLabel)}
      </g>
      {edges.filter((e) => !e.first).map(edgeLabel)}
      <g className="mex__backup" data-hl="backup">
        {nodes.map((n) => (
          <g key={n.x}>
            <circle className="mex__node" cx={n.x} cy={n.y} r={MEX.NODE_R} />
            <text className="mex__v" x={n.x} y={n.y + 3} textAnchor="middle">
              {meFmt(n.v)}
            </text>
            <text className="mex__hard" x={n.x + MEX.NODE_R + 3} y={n.y + 3}>
              {`max ${n.hard}`}
            </text>
          </g>
        ))}
      </g>
      <g className="mex__seq" data-hl="seq">
        {ME_SEQS.map((y, i) => (
          <g key={y}>
            <text className="mex__tick" x={MEX.LEAF_X[i]} y={MEX.LEAF_Y} textAnchor="middle">
              {`${y}，R = ${ME_LEAF[y]}`}
            </text>
            <text className="mex__prob" x={MEX.LEAF_X[i]} y={MEX.LEAF_Y + 12} textAnchor="middle">
              {`p = ${meFmt(t.seq[y], 2)}`}
            </text>
          </g>
        ))}
      </g>
    </>
  );
}

/**
 * 一步（默认）：5 个回答的 π_ref（空心柱）和 π* ∝ π_ref·e^{r/β}（主色实心柱）。两步：词表 {a, b}、长度 2 的确定树，
 * 内部节点的圆里是 soft 价值、右边灰字是不加正则时的 max，边上是按子节点 soft 价值取的 π*，叶子写这条回答的概率。
 * 联动 key：gibbs（π* 的柱 ↔ maxent_rl.py 里 gibbs_policy 的 softmax 一行）、soft（soft 价值那一行读数 ↔ soft_value 的 return）、
 * backup（树的内部节点和读数 ↔ soft_backup 里回传的一行）、seq（叶子和读数 ↔ sequence_probs 里一路乘的一行）、
 * er、kl、first（各自的读数，first 还有根节点两条边上的 π*）。
 */
export function MaxEntPlot({ beta, tree }: Props) {
  const one = meOne(beta);
  const t = meTree(beta);
  return (
    <div className="mex" data-beta={String(beta)} data-tree={tree ? '1' : '0'}>
      <Board
        width={MEX.W}
        height={MEX.H}
        label={
          tree
            ? `两步的树，β = ${beta}：soft 价值 V(s₀) = ${meFmt(t.v.s0)}，V(s_a) = ${meFmt(t.v.a)}，V(s_b) = ${meFmt(t.v.b)}；第一步选 a 的概率 ${meFmt(t.pi.s0[0])}`
            : `一步，β = ${beta}：π* = (${one.pi.map((p) => meFmt(p, 2)).join(', ')})，期望 reward ${meFmt(one.er)}，KL ${meFmt(one.kl)}，soft 价值 ${meFmt(one.v)}`
        }
      >
        {tree ? <TwoStep beta={beta} /> : <OneStep beta={beta} />}
      </Board>
      {tree ? (
        <div className="mex__read mono">
          <p className="mex__row" data-hl="backup">
            {'soft 价值 V(s_a) = '}
            <b data-v="va">{meFmt(t.v.a)}</b>
            {'，V(s_b) = '}
            <b data-v="vb">{meFmt(t.v.b)}</b>
            {'，V(s₀) = '}
            <b data-v="v0">{meFmt(t.v.s0)}</b>
            {`（不加正则时 ${HARD.a}、${HARD.b}、${HARD.s0}）`}
          </p>
          <p className="mex__row" data-hl="first">
            {'第一步选 a 的概率 π*(a | s₀) = '}
            <b data-v="pa">{meFmt(t.pi.s0[0])}</b>
            {t.v.a > t.v.b ? '（V(s_a) 更大）' : '（V(s_b) 更大）'}
          </p>
          <p className="mex__row" data-hl="seq">
            {'aa、ab、ba、bb 的概率 '}
            <b data-v="seq">{ME_SEQS.map((y) => meFmt(t.seq[y], 2)).join('、')}</b>
            {'，期望 reward '}
            <b data-v="ter">{meFmt(t.er)}</b>
          </p>
        </div>
      ) : (
        <div className="mex__read mono">
          <p className="mex__row" data-hl="er">
            {'期望 reward E_π*[r] = '}
            <b data-v="er">{meFmt(one.er)}</b>
            {`（π_ref 下是 ${meFmt(REF_ER)}）`}
          </p>
          <p className="mex__row" data-hl="kl">
            {'KL(π*‖π_ref) = '}
            <b data-v="kl">{meFmt(one.kl)}</b>
            {'，熵 H(π*) = '}
            <b data-v="h">{meFmt(one.h)}</b>
            {`（π_ref 的熵是 ${meFmt(REF_H)}）`}
          </p>
          <p className="mex__row" data-hl="soft">
            {'soft 价值 β log Z = '}
            <b data-v="v">{meFmt(one.v)}</b>
            {`，E[r] − β·KL = ${meFmt(one.er)} − ${beta} × ${meFmt(one.kl)} = `}
            <b data-v="ident">{meFmt(one.er - beta * one.kl)}</b>
          </p>
        </div>
      )}
    </div>
  );
}

/** 拖 β，看 KL 正则的最优策略从 reward 最高的回答移回参考策略；切到两步，看 soft Bellman 怎样一层层往上传（maxent-rl 页「图示」） */
export default function MaxEntExplorer() {
  return (
    <Explorable
      label="KL 正则的最优策略：拖动 β，看一步的 5 个回答上 π* 怎样在 reward 和参考策略之间折中；切到两步，看一棵小树上的 soft Bellman 回传"
      params={[
        { key: 'tree', label: '例子', min: 0, max: 1, initial: 0, format: (v) => (v ? '两步' : '一步') },
        { key: 'beta', label: 'β', min: 0, max: ME_BETAS.length - 1, initial: ME_INIT, format: (v) => String(ME_BETAS[v]) },
      ]}
    >
      {({ tree, beta }) => (
        <>
          <MaxEntPlot beta={ME_BETAS[beta]} tree={tree === 1} />
          <p className="mex__note">
            {`一步：5 个回答的 reward 是 ${ME_R.join('、')}，参考策略 π_ref = (${ME_REF.join(', ')})，reward 最高的回答它很少给。β 小时 π* 集中到 reward 最高的回答，β 大时回到 π_ref。两步：每个节点的 π_ref 都是 ½、½，所以就是熵正则（α = β）；每个节点按子节点的 soft 价值取 Gibbs 策略，一路乘下来的概率和整条回答的闭式解 π_ref(y)e^{R(y)/β}/Z 一样。精确算出。示意。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
```

读数里有变量的那几段都写成一个模板字符串或放进自己的 `b`，`renderToStaticMarkup` 不会插 `<!-- -->`。柱上的数画在 π* 和 π_ref 里较高的那根上面，不压住空心柱。不加正则时的 max 写在节点右边，不压住往下的两条边。

- [ ] **Step 5: 跑测试，确认通过**

Run: `npx vitest run tests/unit/maxent-rl.test.tsx`
Expected：`Tests  13 passed (13)`。

- [ ] **Step 6: 样式**

`src/styles/viz.css` 末尾追加（前面空一行）：

```css
/* maxent-rl：一步的 5 组柱（π_ref 空心、π* 主色）和两步的树（节点是 soft 价值） */
.mex__ref { fill: var(--surface); stroke: var(--text-2); stroke-width: 1.2; }
.mex__pi { fill: var(--accent); }
.mex__axis { stroke: var(--viz-muted); stroke-width: 1; }
.viz-svg .mex__tick, .viz-svg .mex__prob, .viz-svg .mex__elabel, .viz-svg .mex__hard { font-size: 8px; fill: var(--text-2); }
.viz-svg .mex__title { font-size: 8.5px; fill: var(--text); }
.mex__edge { stroke: var(--viz-muted); stroke-width: 1; }
.mex__node { fill: var(--surface); stroke: var(--accent); stroke-width: 1.5; }
.viz-svg .mex__v { font-size: 8px; fill: var(--text); }
.mex__read { margin: 10px 0 0; font-size: 0.8rem; line-height: 1.7; }
.mex__read p { margin: 0; padding: 0 4px; border-radius: 4px; }
.mex__read b { color: var(--accent); }
.mex__row[data-hl-on] { background: color-mix(in srgb, var(--link-hl) 22%, transparent); }
.mex__note { margin: 6px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--text-2); }
```

π* 的柱和节点的圈用 `--accent`，π_ref 的空心柱用 `--text-2` 描边，边和横轴用 `--viz-muted`。`[data-hl-on]` 时其他组按全站的规则淡到 0.25。没有新的文字和背景组合，`contrast.test.ts` 不用改。

- [ ] **Step 7: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `npx vitest run tests/unit/maxent-rl.test.tsx`，看到失败后恢复（先 `cp <文件> .superpowers/sdd/9c-logs/<文件名>.bak`，看完 `cp` 回来，再 `cmp` 确认一样）。第 1 到 9 条改 `src/lib/maxent-rl.ts`，第 10 到 16 条改 `src/components/viz/MaxEntExplorer.tsx`（第 10 到 15 条查哪组柱、哪个节点、哪条边、哪片叶子写的是哪个，每条刚好挂一条测试）：
1. Gibbs 策略忘了乘参考策略：`softmax(r.map((x, a) => Math.log(ref[a]) + x / beta))` 改成 `softmax(r.map((x) => x / beta))`：`5 failed`
2. Gibbs 策略把 r/β 写成了 β·r：`Math.log(ref[a]) + x / beta` 改成 `Math.log(ref[a]) + x * beta`：`11 failed`
3. soft 价值忘了按参考策略加权：`s + ref[a] * Math.exp((x - m) / beta)` 改成 `s + Math.exp((x - m) / beta)`：`7 failed`
4. soft 价值减了最大值没加回来：`return m + beta * Math.log(` 改成 `return beta * Math.log(`：`10 failed`
5. KL 的方向反了：`kl: meKl(pi, ME_REF)` 改成 `kl: meKl(ME_REF, pi)`：`2 failed`
6. 根节点回传 max 而不是 soft 价值：`v.s0 = meSoftValue([v.a, v.b], HALF, beta);` 改成 `v.s0 = Math.max(v.a, v.b);`：`3 failed`
7. 根节点的策略只看每个分支最好的叶子：`s0: meGibbs([v.a, v.b], HALF, beta)` 改成 `s0: meGibbs([Math.max(...qa), Math.max(...qb)], HALF, beta)`：`4 failed`
8. ba 的概率乘错了节点：`ba: pi.s0[1] * pi.b[0]` 改成 `ba: pi.s0[1] * pi.a[0]`：`3 failed`
9. 很小的负数写成 −0.000：`if (Math.abs(v) < 0.5 * 10 ** -digits) return (0).toFixed(digits);` 改成 `if (v === 0) return (0).toFixed(digits);`：`1 failed`
10. 主色柱画成了参考策略：`y={MEX.BAR_Y0 - bh(p)} width={MEX.BAR_W} height={bh(p)}` 改成 `y={MEX.BAR_Y0 - bh(ME_REF[a])} width={MEX.BAR_W} height={bh(ME_REF[a])}`：`1 failed`
11. 空心柱画成了最优策略：`y={MEX.BAR_Y0 - bh(ME_REF[a])} width={MEX.BAR_W} height={bh(ME_REF[a])} />` 改成 `y={MEX.BAR_Y0 - bh(one.pi[a])} width={MEX.BAR_W} height={bh(one.pi[a])} />`：`1 failed`
12. s_a 的节点写了 s_b 的价值：`{ x: MEX.MID[0][0], y: MEX.MID[0][1], v: t.v.a, hard: HARD.a }` 改成 `{ x: MEX.MID[0][0], y: MEX.MID[0][1], v: t.v.b, hard: HARD.a }`：`1 failed`
13. 根节点旁边写了 s_a 的 max：`{ x: rx, y: ry, v: t.v.s0, hard: HARD.s0 }` 改成 `{ x: rx, y: ry, v: t.v.s0, hard: HARD.a }`：`1 failed`
14. 根节点的两条边写反了：`a ${meFmt(t.pi.s0[0], 2)}` 改成 `a ${meFmt(t.pi.s0[1], 2)}`：`1 failed`
15. 叶子的概率倒过来写：`p = ${meFmt(t.seq[y], 2)}` 改成 `p = ${meFmt(t.seq[ME_SEQS[3 - i]], 2)}`：`1 failed`
16. 读数说反了哪个分支更大：`t.v.a > t.v.b ? '（V(s_a) 更大）'` 改成 `t.v.a < t.v.b ? '（V(s_a) 更大）'`：`1 failed`


- [ ] **Step 8: README**

`README.md`，图组件清单，在 `MlpBackpropStepper` 那一条前面：

原文：

```markdown
  - `MlpBackpropStepper`（
```

改成：

```markdown
  - `MaxEntExplorer`（maxent-rl，`client:visible`）：Explorable，两个滑块：例子（一步 / 两步，默认一步）、β（13 档，0.01 到 100，每个数量级取 1、2、5，默认 0.2）。一步：一道题的 5 个回答 y₁ 到 y₅，reward 是 1、0.8、0.6、0.3、0，参考策略 π_ref = (0.02, 0.08, 0.3, 0.4, 0.2)（π_ref 下的期望 reward 0.384，熵 1.330）；对 π 最大化 E_π[r] − β·KL(π‖π_ref)，闭式解是 π* ∝ π_ref·e^{r/β}。空心柱是 π_ref，主色实心柱是 π*，读数是期望 reward、KL、π* 的熵和 soft 价值 β log Z，并验算 β log Z = E_π*[r] − β·KL。β = 0.2 时 π* = (0.19, 0.28, 0.39, 0.12, 0.01)，期望 reward 0.691、KL 0.725、soft 价值 0.546；β = 0.01 时几乎全给 y₁，β = 100 时回到 π_ref。两步：词表 {a, b}、长度 2 的确定树，4 条回答 aa、ab、ba、bb 的 reward 是 0.8、0.7、1、0，每个节点的 π_ref 都是 ½、½（所以每一步的 KL 正则就是熵正则，α = β，只差常数 β log 2）。节点里是 soft Bellman 回传的价值 V(s) = β log Σ ½ e^{V(子节点)/β}，右边灰字是不加正则时的 max，边上是 π*，叶子是这条回答的概率（一路乘下来，等于整条回答上的闭式解 π_ref(y)e^{R(y)/β}/Z）。β = 0.2 时 V(s_a) = 0.756、V(s_b) = 0.863、V(s₀) = 0.816，第一步选 a 的概率 0.370；β 到 0.5 以后 V(s_a) 更大（β = 1 时 0.751 比 0.620，选 a 的概率 0.533），因为后面那一步也带随机性，两条都不错的 a 分支比一好一坏的 b 分支更值。联动 key：`gibbs`（π* 的柱和 `maxent_rl.py` 里 `gibbs_policy` 的一行）、`soft`（soft 价值那一行读数和 `soft_value` 的 return）、`backup`（树的节点、读数和 `soft_backup` 里回传的一行）、`seq`（叶子、读数和 `sequence_probs` 里一路乘的一行），`er`、`kl`、`first`（各自的读数，`first` 还有根节点两条边上的 π*）。全部按公式精确算出；数据和几何在 `src/lib/maxent-rl.ts`，softmax 和熵用 `src/lib/attention.ts` 的；读数是 HTML，`[data-hl-on]` 的样式在 `viz.css` 的 `mex__` 一节。
  - `MlpBackpropStepper`（
```

- [ ] **Step 9: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  109 passed (109)`、`Tests  910 passed (910)`；pytest `684 passed`；`86 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`684 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1199 passed`、`11 skipped`（这个任务只加单元测试，图还没有页面用）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -nE '^\s*(//|/\*|\*)' src/lib/maxent-rl.ts src/components/viz/MaxEntExplorer.tsx | command grep -wE "PG|IS|MC|ESS|NPG|OOD|SAC|CQL|IQL|BC|MSE|CG|PDL|PMD|CPI"`
Expected：没有输出（`KL` 已经登记，`SAC` 在 Task 8 登记）。

- [ ] **Step 10: 提交**

```bash
git add src/lib/maxent-rl.ts src/components/viz/MaxEntExplorer.tsx tests/unit/maxent-rl.test.tsx src/styles/viz.css README.md
git commit -m "feat: MaxEntExplorer for maxent-rl (one prompt with five answers whose rewards are 1, 0.8, 0.6, 0.3 and 0 under a reference policy (0.02, 0.08, 0.3, 0.4, 0.2) that rarely gives the best one, and a β slider from 0.01 to 100: hollow bars for π_ref, solid bars for the KL-regularised optimum π* ∝ π_ref·e^{r/β}, with the expected reward, the KL, the entropy and the soft value β log Z checked against E[r] − β·KL (0.691, 0.725, 1.350 and 0.546 at β = 0.2); and a two-step toggle for a depth-two tree over {a, b} with a uniform reference at every node, so that the KL penalty is an entropy bonus, whose leaves pay 0.8, 0.7, 1 and 0, with the soft Bellman backup β log Σ ½e^{V/β} in every node next to the plain max, π* on the edges and the probability of every answer at the leaves, equal to the closed form over whole answers: the first step prefers the risky branch b below β = 0.5 (0.370 for a at β = 0.2) and the safe branch a from β = 0.5 on (0.533 at β = 1), all computed exactly)"
```

---

### Task 8: maxent-rl 知识点（NumPy 解法 + 页面 + E2E），rl-basics 模块的第十页；登记 `SAC`；kl-estimators、entropy-collapse、ppo-dpo-grpo、mdp-bellman、exploration-bandits、trust-region、on-off-policy 指过来

**推荐模型：** standard（内容照抄；缩写表一条、七处已有页面的指向、五处 `related`、两个已有 spec 和 README 按原文替换）

**Files:**
- Create: `solutions/rl-basics/maxent_rl.py`、`solutions/rl-basics/test_maxent_rl.py`、`src/content/topics/rl-basics/maxent-rl.mdx`、`tests/e2e/maxent-rl.spec.ts`
- Modify: `src/data/glossary.ts`（登记 `SAC`）、`src/content/topics/alignment-rl/kl-estimators.mdx`（一句、`related`）、`src/content/topics/alignment-rl/entropy-collapse.mdx`（一句、`related`）、`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`（一句）、`src/content/topics/rl-basics/mdp-bellman.mdx`（一句、`related`，9a）、`src/content/topics/rl-basics/exploration-bandits.mdx`（一句、`related`，9a）、`src/content/topics/rl-basics/trust-region.mdx`（一句、`related`，Task 6）、`src/content/topics/rl-basics/on-off-policy.mdx`（`SAC` 去掉反引号、一句，Task 4）、`tests/e2e/trust-region.spec.ts`（`related` 的清单、指过来的页面和测试名）、`tests/e2e/exploration-bandits.spec.ts`（`related` 的清单和测试名，9a）、`README.md`（联动 key、现有的解法）

**Interfaces:**
- Consumes：Task 7 的 `MaxEntExplorer`（默认导出）、联动 key `gibbs`、`soft`、`backup`、`seq`（`er`、`kl`、`first` 只在图里）和 Task 7 Interfaces 里列的类名、`data-v`；9a 的 `solutions/rl-basics/mdp_bellman.py`（`GAMMA`、`gridworld()` 返回 `(P, r)`，`P` 的形状 `[S, A, S]`、`r` 的形状 `[S, A]`，`value_iteration(P, r, gamma)` 返回 `(V, iters)`，`policy_evaluation(P, r, pi, gamma)`，`greedy(P, r, V, gamma)`，`backward_induction(node)` 返回 `(value, answer)`）；Task 6 的页面标题「TRPO、自然梯度与 PPO 的由来」、缩写表的 `TRPO` 和 `trust-region.spec.ts` 里讲 `related` 的测试；Task 4 的 on-off-policy 页面（对比题里写的是 `` `SAC` ``）。
- Produces：
  - 页面 `rl-basics/maxent-rl`：标题「熵正则、soft Bellman 与 KL 正则的最优策略」，`order: 10`，5 道题 `maxent-closed`（计算）、`maxent-bellman`（概念）、`maxent-vs`（对比）、`maxent-sac`（概念）、`maxent-code`（手撕）；`related: [mdp-bellman, exploration-bandits, trust-region, kl-estimators, entropy-collapse]`。
  - `maxent_rl.py`：`gibbs_policy(q, pi_ref, beta)`（最后一维是动作）、`soft_value(q, pi_ref, beta)`、`soft_value_iteration(P, r, pi_ref, beta, gamma, tol=1e-10, max_iter=100_000)` 返回 `(V, Q, pi)`、`soft_backup(node, beta)`、`sequence_probs(node, beta, prefix="", p=1.0)` 返回 `{回答: 概率}`；区域外的 `R`、`PI_REF`、`VOCAB`、`LEAF`、`tree(prefix="")`。
  - 缩写表的 `SAC`（`topic: 'maxent-rl'`）。
  - rl-basics 模块到这里是 10 页、53 题，和 9a 的模块计划一致。

- [ ] **Step 1: 写失败的 pytest**

新建 `solutions/rl-basics/test_maxent_rl.py`：

```python
import numpy as np

from maxent_rl import PI_REF, R, gibbs_policy, sequence_probs, soft_backup, soft_value, soft_value_iteration, tree
from mdp_bellman import GAMMA, backward_induction, greedy, gridworld, policy_evaluation, value_iteration

P, r = gridworld()
U4 = np.full(4, 0.25)  # 网格上均匀的参考策略


def objective(pi, q, pi_ref, beta):
    """E_π[q] − β·KL(π‖π_ref)，π = 0 的项记为 0。"""
    nz = pi > 0
    return float(pi @ q - beta * np.sum(pi[nz] * np.log(pi[nz] / pi_ref[nz])))


def test_the_gibbs_policy_is_the_closed_form_of_the_figure():
    pi = gibbs_policy(R, PI_REF, 0.2)
    w = PI_REF * np.exp(R / 0.2)
    assert np.allclose(pi, w / w.sum(), atol=1e-12, rtol=0)
    assert np.isclose(pi.sum(), 1)
    assert np.allclose(pi, [0.193, 0.284, 0.392, 0.117, 0.013], atol=5e-4, rtol=0)
    # 一批 q 一起算：最后一维是动作
    two = gibbs_policy(np.stack([R, R[::-1]]), PI_REF, 0.2)
    assert two.shape == (2, 5) and np.allclose(two[0], pi)


def test_no_other_distribution_does_better_and_the_maximum_is_the_soft_value():
    rng = np.random.default_rng(2026)
    for beta in (0.05, 0.2, 1.0, 5.0):
        pi = gibbs_policy(R, PI_REF, beta)
        best = objective(pi, R, PI_REF, beta)
        # 最大值就是 soft 价值 β log Z
        assert np.isclose(best, soft_value(R, PI_REF, beta), atol=1e-12, rtol=0)
        others = [objective(q, R, PI_REF, beta) for q in rng.dirichlet(np.ones(5), size=200)]
        others += [objective(0.9 * pi + 0.1 * q, R, PI_REF, beta) for q in rng.dirichlet(np.ones(5), size=200)]
        assert max(others) < best
    assert np.isclose(soft_value(R, PI_REF, 0.2), 0.5463, atol=1e-4, rtol=0)


def test_both_ends_of_beta_and_no_overflow():
    # β → 0：几乎全给 reward 最高的回答，soft 价值是 max r + β log π_ref(y₁)
    small = gibbs_policy(R, PI_REF, 0.01)
    assert small[0] > 0.9999
    assert np.isclose(soft_value(R, PI_REF, 0.01), 1 + 0.01 * np.log(0.02), atol=1e-6, rtol=0)
    # e^{1/0.001} 在 float64 里是 inf，减去最大值以后没事
    tiny = soft_value(R, PI_REF, 1e-3)
    assert np.isfinite(tiny) and np.isclose(tiny, 1 + 1e-3 * np.log(0.02), atol=1e-9, rtol=0)
    assert np.all(np.isfinite(gibbs_policy(R, PI_REF, 1e-3)))
    # β → ∞：回到 π_ref，soft 价值是 π_ref 下的期望 reward 0.384
    big = gibbs_policy(R, PI_REF, 100.0)
    assert np.allclose(big, PI_REF, atol=2e-3, rtol=0)
    assert np.isclose(soft_value(R, PI_REF, 100.0), PI_REF @ R, atol=1e-3, rtol=0)
    assert np.isclose(PI_REF @ R, 0.384)


def test_a_uniform_reference_turns_the_kl_penalty_into_an_entropy_bonus():
    u = np.full(5, 0.2)
    for beta in (0.1, 0.5, 2.0):
        pi = gibbs_policy(R, u, beta)
        h = -np.sum(pi * np.log(pi))
        # KL(π‖U) = log 5 − H(π)：E[r] − β·KL = E[r] + β·H − β log 5
        assert np.isclose(objective(pi, R, u, beta), pi @ R + beta * h - beta * np.log(5), atol=1e-12, rtol=0)
        # 熵正则的最大值 α log Σ e^{r/α}（α = β）
        assert np.isclose(pi @ R + beta * h, beta * np.log(np.sum(np.exp(R / beta))), atol=1e-12, rtol=0)


def test_soft_value_iteration_tends_to_value_iteration_as_beta_goes_to_zero():
    V_star, _ = value_iteration(P, r, GAMMA)
    for beta in (0.1, 0.01, 0.001):
        V, Q, pi = soft_value_iteration(P, r, U4, beta, GAMMA)
        gap = V_star - V
        # max_a Q + β log ¼ ≤ soft 价值 ≤ max_a Q，所以 0 ≤ V* − V ≤ β log 4/(1 − γ)
        assert gap.min() > -1e-9
        assert gap.max() < beta * np.log(4) / (1 - GAMMA)
        assert np.allclose(pi.sum(axis=1), 1)
        # 对 soft Q 贪心就是对 V* 贪心
        assert np.array_equal(np.argmax(Q, axis=1), greedy(P, r, V_star, GAMMA))
    assert 0.05 < gap.max() * 1000 < 10  # β = 0.001 时差 0.0075，界是 0.0139


def test_large_beta_is_policy_evaluation_of_the_reference():
    V, _, pi = soft_value_iteration(P, r, U4, 1e4, GAMMA)
    assert np.allclose(pi, U4, atol=1e-3, rtol=0)
    assert np.allclose(V, policy_evaluation(P, r, np.tile(U4, (16, 1)), GAMMA), atol=1e-4, rtol=0)


def test_the_fixed_point_satisfies_the_soft_bellman_equation_and_path_consistency():
    beta = 0.1
    V, Q, pi = soft_value_iteration(P, r, U4, beta, GAMMA)
    assert np.allclose(Q, r + GAMMA * P @ V, atol=1e-9, rtol=0)
    assert np.allclose(V, soft_value(Q, U4, beta), atol=1e-9, rtol=0)
    # 每个动作（不只是平均）都满足 V(s) = Q(s, a) − β log(π*(a|s)/π_ref(a|s))
    assert np.allclose(V[:, None], Q - beta * np.log(pi / U4), atol=1e-8, rtol=0)
    # 同一个 V 也是 E_π*[Q] − β·KL(π*‖π_ref)
    assert np.allclose(V, np.sum(pi * Q, axis=1) - beta * np.sum(pi * np.log(pi / U4), axis=1), atol=1e-8, rtol=0)


def test_the_tree_backs_up_to_the_hard_maximum_as_beta_goes_to_zero():
    assert backward_induction(tree()) == (1.0, "ba")
    # 深度 2、每步参考 ½：soft 价值在 max + β log ¼ 和 max 之间
    for beta in (0.01, 0.001):
        v = soft_backup(tree(), beta)
        assert 1 + beta * np.log(0.25) - 1e-12 <= v <= 1.0
    assert np.isclose(soft_backup(tree(), 0.001), 1 + 0.001 * np.log(0.25), atol=1e-9, rtol=0)
    assert np.isclose(sequence_probs(tree(), 0.001)["ba"], 1, atol=1e-9, rtol=0)


def test_the_tree_of_the_figure_at_beta_one():
    t = tree()
    assert np.isclose(soft_backup(t["a"], 1.0), 0.7512, atol=1e-4, rtol=0)
    assert np.isclose(soft_backup(t["b"], 1.0), 0.6201, atol=1e-4, rtol=0)
    assert np.isclose(soft_backup(t, 1.0), 0.6878, atol=1e-4, rtol=0)
    p = sequence_probs(t, 1.0)
    assert np.isclose(p["aa"] + p["ab"], 0.533, atol=5e-4, rtol=0)
    # β = 0.2 时反过来偏向 b 分支
    q = sequence_probs(t, 0.2)
    assert np.isclose(q["aa"] + q["ab"], 0.370, atol=5e-4, rtol=0)


def test_the_token_by_token_policy_is_the_closed_form_over_whole_answers():
    t = tree()
    leaves = np.array([0.8, 0.7, 1.0, 0.0])
    for beta in (0.05, 0.2, 1.0, 5.0):
        p = sequence_probs(t, beta)
        assert list(p) == ["aa", "ab", "ba", "bb"]
        assert np.allclose(list(p.values()), gibbs_policy(leaves, np.full(4, 0.25), beta), atol=1e-12, rtol=0)
        assert np.isclose(soft_backup(t, beta), soft_value(leaves, np.full(4, 0.25), beta), atol=1e-12, rtol=0)


def test_the_calculation_question():
    q, ref = np.array([2.0, 1.0, 0.0]), np.array([0.2, 0.3, 0.5])
    w = ref * np.exp(q)
    assert np.allclose(w, [1.4778, 0.8155, 0.5], atol=1e-4, rtol=0)
    assert np.isclose(w.sum(), 2.7933, atol=1e-4, rtol=0)
    pi = gibbs_policy(q, ref, 1.0)
    assert np.allclose(pi, [0.529, 0.292, 0.179], atol=5e-4, rtol=0)
    v = soft_value(q, ref, 1.0)
    assert np.isclose(v, np.log(w.sum())) and np.isclose(v, 1.0272, atol=1e-4, rtol=0)
    assert np.isclose(pi @ q, 1.350, atol=5e-4, rtol=0)
    assert np.isclose(objective(pi, q, ref, 1.0), v, atol=1e-12, rtol=0)
    assert np.isclose(pi @ q - v, 0.3228, atol=1e-4, rtol=0)  # KL(π*‖π_ref)
    assert np.isclose(ref @ q, 0.7)
    # β = 0.5 更贪 reward，β = 2 更接近 π_ref
    for beta, want_pi, want_er, want_kl, want_v in ((0.5, [0.801, 0.163, 0.037], 1.764, 0.915, 1.306), (2.0, [0.353, 0.322, 0.325], 1.028, 0.084, 0.861)):
        pi = gibbs_policy(q, ref, beta)
        v = soft_value(q, ref, beta)
        assert np.allclose(pi, want_pi, atol=5e-4, rtol=0)
        assert np.isclose(pi @ q, want_er, atol=5e-4, rtol=0)
        assert np.isclose((pi @ q - v) / beta, want_kl, atol=5e-4, rtol=0)
        assert np.isclose(v, want_v, atol=5e-4, rtol=0)
```

一步的例子就是 Task 7 的图：`R`、`PI_REF` 一样，$\beta = 0.2$ 时 $\pi^* = (0.193, 0.284, 0.392, 0.117, 0.013)$、soft 价值 0.5463。两步的树也一样（`LEAF` 是 0.8、0.7、1、0，每个节点的参考策略均匀）：$\beta = 1$ 时 $V(s_a) = 0.7512$、$V(s_b) = 0.6201$、$V(s_0) = 0.6878$，第一步选 a 的概率 0.533，$\beta = 0.2$ 时 0.370。网格就是「MDP、回报与 Bellman 方程」那一页的 `gridworld()`，参考策略在 4 个动作上均匀：$\beta$ 取 0.1、0.01、0.001 时 $0 \le V^* - V < \beta\log 4/(1-\gamma)$，对 soft Q 贪心的动作和 `greedy` 一样；$\beta = 10^4$ 时 soft 值迭代等于均匀策略的 `policy_evaluation`。计算题的数（$r = (2, 1, 0)$、$\pi_\text{ref} = (0.2, 0.3, 0.5)$；$\beta = 1$ 时 $\pi^* = (0.529, 0.292, 0.179)$、最大值 1.0272、期望 reward 1.350、KL 0.3228，$\beta = 0.5$ 和 2 时的三组数）也在这里查。只有一处用随机数（`np.random.default_rng(2026)` 取 400 个 Dirichlet 分布），只查它们的目标都比 $\pi^*$ 的小，和 NumPy 的版本无关。

- [ ] **Step 2: 跑测试，确认失败**

Run: `npm run test:py -- solutions/rl-basics/test_maxent_rl.py`
Expected：`ModuleNotFoundError: No module named 'maxent_rl'`，`1 error during collection`。

- [ ] **Step 3: 解法**

新建 `solutions/rl-basics/maxent_rl.py`：

```python
"""熵正则和 KL 正则的 RL（NumPy）：一步的 Gibbs 策略和 soft 价值，表格 MDP 上的 soft 值迭代，以及 LLM 的确定树上的 soft Bellman 回传。R、PI_REF 和树上的 reward 和 maxent-rl 页的图一样。"""

import numpy as np

R = np.array([1.0, 0.8, 0.6, 0.3, 0.0])  # 一道题的 5 个回答的 reward，是编的
PI_REF = np.array([0.02, 0.08, 0.3, 0.4, 0.2])  # 参考策略：reward 最高的回答它很少给
VOCAB = ("a", "b")
LEAF = {"aa": 0.8, "ab": 0.7, "ba": 1.0, "bb": 0.0}  # 两步的树：4 条回答的 reward，是编的


def tree(prefix=""):
    """词表 {a, b}、长度 2 的确定树：内部节点是 {token: 子树}，叶子是那条回答的 reward。"""
    if len(prefix) == 2:
        return LEAF[prefix]
    return {t: tree(prefix + t) for t in VOCAB}


# @region:main
def gibbs_policy(q, pi_ref, beta):
    # @step:1 KL 正则的最优策略：max_π E_π[q] − β·KL(π‖π_ref) 的解是 π* ∝ π_ref·e^{q/β}；最后一维是动作
    z = np.log(pi_ref) + q / beta  # @hl:gibbs
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def soft_value(q, pi_ref, beta):
    # @step:2 最大值是 soft 价值 β log Σ π_ref e^{q/β}：β → 0 时趋于 max q，β → ∞ 时趋于 E_π_ref[q]
    # ⚠️ 先减去最大的 q 再取 exp：q/β 超过 709 时 e^{q/β} 在 float64 里溢出（比如 q = 1、β = 0.001）
    m = q.max(axis=-1)
    return m + beta * np.log(np.sum(pi_ref * np.exp((q - m[..., None]) / beta), axis=-1))  # @hl:soft


def soft_value_iteration(P, r, pi_ref, beta, gamma, tol=1e-10, max_iter=100_000):
    # @step:3 表格 MDP 上的 soft 值迭代：Q = r + γPV，V ← β log Σ_a π_ref(a|s) e^{Q(s, a)/β}；返回 V、Q 和 Gibbs 策略
    V = np.zeros(r.shape[0])
    for _ in range(max_iter):
        Q = r + gamma * P @ V
        V_new = soft_value(Q, pi_ref, beta)
        # 💡 soft 价值对 Q 是 1-Lipschitz 的（sup 范数），所以这个备份和普通的一样是 γ-压缩
        if np.max(np.abs(V_new - V)) < tol:
            Q = r + gamma * P @ V_new
            return V_new, Q, gibbs_policy(Q, pi_ref, beta)
        V = V_new
    raise RuntimeError("soft value iteration did not converge")


def soft_backup(node, beta):
    # @step:4 LLM 的确定树上的 soft Bellman：叶子返回 reward，内部节点对子节点的价值取 soft 价值（参考策略均匀）
    if not isinstance(node, dict):
        return node
    v = np.array([soft_backup(c, beta) for c in node.values()])
    return float(soft_value(v, np.full(len(v), 1 / len(v)), beta))  # @hl:backup


def sequence_probs(node, beta, prefix="", p=1.0):
    # @step:5 每个节点按子节点的 soft 价值取 Gibbs 策略，一路乘下来是每条回答的概率
    # 💡 乘出来就是整条回答上的闭式解 π_ref(y)·e^{R(y)/β}/Z：逐 token 的 soft 最优和整条回答的 KL 正则最优是同一个策略
    if not isinstance(node, dict):
        return {prefix: p}
    v = np.array([soft_backup(c, beta) for c in node.values()])
    pi = gibbs_policy(v, np.full(len(v), 1 / len(v)), beta)
    out = {}
    for (t, c), q in zip(node.items(), pi):
        out.update(sequence_probs(c, beta, prefix + t, p * q))  # @hl:seq
    return out
# @endregion
```

`# @region:main` 里是页面上展示的五个函数；一步的 reward、参考策略和两步的树在区域外面。`# @hl:gibbs` 在 `gibbs_policy` 里加 $\log\pi_\text{ref}$ 的一行，`# @hl:soft` 在 `soft_value` 的 return，`# @hl:backup` 在 `soft_backup` 的 return，`# @hl:seq` 在 `sequence_probs` 里一路乘的一行，和 Task 7 的图联动。KL 系数在代码里叫 `beta`，和页面的 $\beta$ 一样（E6）；熵正则的系数 $\alpha$ 只在页面上出现，代码里均匀参考时 `beta` 就是 $\alpha$。

- [ ] **Step 4: 跑测试，确认通过（两种 Python）**

Run: `npm run test:py -- solutions/rl-basics/test_maxent_rl.py`
Expected：`11 passed`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest solutions/rl-basics/test_maxent_rl.py`（在仓库根目录跑，CI 版本的 venv；没有这个 venv 就跳过，在报告里说）
Expected：`11 passed`。

- [ ] **Step 5: 确认测试抓得住典型的错误**

每次只做一处修改，跑 `PYTHONDONTWRITEBYTECODE=1 npm run test:py -- solutions/rl-basics/test_maxent_rl.py -q -o addopts=`，看到失败后恢复（先 `command find solutions -name __pycache__ -prune -exec rm -rf {} +`，再 `cp solutions/rl-basics/maxent_rl.py .superpowers/sdd/9c-logs/maxent_rl.py.bak`，看完 `cp` 回来，再 `cmp` 确认一样）：
1. Gibbs 策略忘了乘参考策略：`z = np.log(pi_ref) + q / beta  # @hl:gibbs` 改成 `z = q / beta  # @hl:gibbs`：`4 failed`
2. 归一化没按最后一维（一批 q 一起算时错）：`return e / e.sum(axis=-1, keepdims=True)` 改成 `return e / e.sum()`：`4 failed`
3. soft 价值忘了按参考策略加权：`np.sum(pi_ref * np.exp((q - m[..., None]) / beta), axis=-1)` 改成 `np.sum(np.exp((q - m[..., None]) / beta), axis=-1)`：`8 failed`
4. 没减最大值（β 小时溢出）：`m = q.max(axis=-1)` 改成 `m = np.zeros(q.shape[:-1])`：`3 failed`
5. soft 值迭代做成了普通的值迭代：`V_new = soft_value(Q, pi_ref, beta)` 改成 `V_new = Q.max(axis=-1)`：`3 failed`
6. 树上回传取平均（均匀策略的价值）：`return float(soft_value(v, np.full(len(v), 1 / len(v)), beta))  # @hl:backup` 改成 `return float(v.mean())  # @hl:backup`：`3 failed`
7. 树上回传取 max：`return float(soft_value(v, np.full(len(v), 1 / len(v)), beta))  # @hl:backup` 改成 `return float(v.max())  # @hl:backup`：`3 failed`
8. 每个节点按均匀策略走，不按子节点的 soft 价值：`pi = gibbs_policy(v, np.full(len(v), 1 / len(v)), beta)` 改成 `pi = np.full(len(v), 1 / len(v))`：`3 failed`
9. 一路乘的时候丢了前缀的概率：`out.update(sequence_probs(c, beta, prefix + t, p * q))  # @hl:seq` 改成 `out.update(sequence_probs(c, beta, prefix + t, q))  # @hl:seq`：`2 failed`

第 4 条只有两端和溢出的那条测试、soft 值迭代 $\beta \to 0$ 的那条和树上 $\beta \to 0$ 的那条抓得住（$\beta$ 不太小时不减最大值也算得对）；第 6 到 9 条只有讲树的三条测试抓得住（第 9 条只挂其中两条，$\beta \to 0$ 时丢了的前缀概率是 1）。

- [ ] **Step 6: 写失败的 E2E**

新建 `tests/e2e/maxent-rl.spec.ts`：

```ts
import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectFiguresFit, hydrate, point, tokenColor } from './viz-helpers';

const URL = 'rl-basics/maxent-rl/';
const TITLE = '「熵正则、soft Bellman 与 KL 正则的最优策略」那一页';
const FIG = 'figure.viz-explorable';
const CODE = 'figure.ac';
const LINES = {
  gibbs: 'z = np.log(pi_ref) + q / beta',
  soft: 'return m + beta * np.log(np.sum(pi_ref * np.exp((q - m[..., None]) / beta), axis=-1))',
  backup: 'return float(soft_value(v, np.full(len(v), 1 / len(v)), beta))',
  seq: 'out.update(sequence_probs(c, beta, prefix + t, p * q))',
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
 * D43：按实际渲染的字宽量（viewBox 是 320 × 184）。每个字都在 viewBox 里，留 1.5；
 * 同一行（基线相同）相邻的两个字之间至少留 2。
 */
async function expectLabelsFit(fig: Locator) {
  const m = await fig.evaluate((root) =>
    [...root.querySelectorAll('svg text')].map((t) => {
      const b = (t as SVGGraphicsElement).getBBox();
      return { label: t.textContent ?? '', x0: b.x, x1: b.x + b.width, y0: b.y, y1: b.y + b.height };
    }),
  );
  expect(m.length).toBeGreaterThan(14);
  for (const x of m) {
    expect(x.x0, `"${x.label}" starts inside`).toBeGreaterThanOrEqual(1.5);
    expect(x.x1, `"${x.label}" ends inside`).toBeLessThanOrEqual(318.5);
    expect(x.y0, `"${x.label}" starts below the top`).toBeGreaterThanOrEqual(1.5);
    expect(x.y1, `"${x.label}" ends above the bottom`).toBeLessThanOrEqual(182.5);
  }
  const rows = new Map<number, typeof m>();
  for (const x of m) rows.set(Math.round(x.y0), [...(rows.get(Math.round(x.y0)) ?? []), x]);
  for (const row of rows.values()) {
    row.sort((a, b) => a.x0 - b.x0);
    for (let i = 1; i < row.length; i++) expect(row[i - 1].x1, `"${row[i - 1].label}" and "${row[i].label}" do not touch`).toBeLessThan(row[i].x0 - 2);
  }
}

test('the explorer: π* moves from the reference to the best answer as β shrinks, and the tree backs up soft values', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const fig = await open(page);
  const v = (key: string) => fig.locator(`[data-v="${key}"]`);
  // 初始：一步、β = 0.2
  await expect(fig.locator('.mex')).toHaveAttribute('data-tree', '0');
  await expect(fig.locator('.mex')).toHaveAttribute('data-beta', '0.2');
  await expect(v('er')).toHaveText('0.691');
  await expect(v('kl')).toHaveText('0.725');
  await expect(v('h')).toHaveText('1.350');
  await expect(v('v')).toHaveText('0.546');
  await expect(v('ident')).toHaveText('0.546');
  await expect(fig.locator('.mex__prob')).toHaveText(['0.19', '0.28', '0.39', '0.12', '0.01']);

  const beta = fig.getByRole('slider', { name: 'β', exact: true });
  await beta.focus();
  await beta.press('Home');
  await expect(beta).toHaveAttribute('aria-valuetext', '0.01');
  await expect(v('er')).toHaveText('1.000');
  await expect(v('kl')).toHaveText('3.912');
  await expect(v('v')).toHaveText('0.961');
  await beta.press('End');
  await expect(beta).toHaveAttribute('aria-valuetext', '100');
  await expect(v('kl')).toHaveText('0.000');
  await expect(v('v')).toHaveText('0.384');
  await expect(fig.locator('.mex__prob')).toHaveText(['0.02', '0.08', '0.30', '0.40', '0.20']);

  // 两步
  const tree = fig.getByRole('slider', { name: '例子', exact: true });
  await tree.focus();
  await tree.press('End');
  await expect(tree).toHaveAttribute('aria-valuetext', '两步');
  await expect(fig.locator('.mex')).toHaveAttribute('data-tree', '1');
  await expect(v('pa')).toHaveText('0.501');
  await setSlider(fig, 'β', 4);
  await expect(v('va')).toHaveText('0.756');
  await expect(v('vb')).toHaveText('0.863');
  await expect(v('v0')).toHaveText('0.816');
  await expect(v('pa')).toHaveText('0.370');
  await expect(v('seq')).toHaveText('0.23、0.14、0.63、0.00');
  await expect(v('ter')).toHaveText('0.908');
  await expect(fig.locator('.mex__row[data-hl="first"]')).toContainText('（V(s_b) 更大）');
  await setSlider(fig, 'β', 5);
  await expect(v('pa')).toHaveText('0.518');
  await expect(fig.locator('.mex__row[data-hl="first"]')).toContainText('（V(s_a) 更大）');
  await setSlider(fig, 'β', 6);
  await expect(v('va')).toHaveText('0.751');
  await expect(v('vb')).toHaveText('0.620');
  await expect(v('v0')).toHaveText('0.688');
  await expect(v('pa')).toHaveText('0.533');
  await expect(fig.locator('.mex__elabel')).toHaveText(['a 0.53', 'b 0.47', 'a 0.52', 'b 0.48', 'a 0.73', 'b 0.27']);
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its part of the figure and its readout', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  // gibbs 是一步的柱一组，soft 是一步的读数一行；backup、seq 在两步里是一组加读数一行；再加代码一行
  for (const [key, n, tree] of [
    ['gibbs', 2, false],
    ['soft', 2, false],
    ['backup', 3, true],
    ['seq', 3, true],
  ] as const) {
    const fig = await open(page);
    if (tree) await setSlider(fig, '例子', 1);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('pointing at a bar, a node, a leaf or a readout row lights the same key, and its line of code if it has one', async ({ page }, info) => {
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key, tree] of [
    ['.mex__gibbs .mex__pi >> nth=2', 'gibbs', false],
    ['.mex__row[data-hl="soft"]', 'soft', false],
    ['.mex__backup .mex__v >> nth=1', 'backup', true],
    ['.mex__seq .mex__tick >> nth=2', 'seq', true],
  ] as const) {
    const fig = await open(page);
    if (tree) await setSlider(fig, '例子', 1);
    await point(fig.locator(target), mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(tree ? 3 : 2);
  }
  for (const [target, key, tree] of [
    ['.mex__row[data-hl="kl"]', 'kl', false],
    ['.mex__first .mex__elabel >> nth=1', 'first', true],
  ] as const) {
    const fig = await open(page);
    if (tree) await setSlider(fig, '例子', 1);
    await point(fig.locator(target), mobile);
    await expect(page.locator(`[data-hl="${key}"][data-hl-on]`), key).toHaveCount(tree ? 2 : 1);
    await expect(lit, key).toHaveCount(0);
  }
});

test('the code is the hand-written solution of the page, and the comparison question links back to the figure', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-basics/maxent_rl.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def gibbs_policy(q, pi_ref, beta):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(6); // 5 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(2);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(4);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="计算"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  await expect(page.locator('.article')).toContainText('「PPO、DPO 与 GRPO」那一页');
  await expect(page.locator('.article')).toContainText('「MDP、回报与 Bellman 方程」那一页');
});

test('π* and the nodes stay accent and π_ref stays grey, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  const fig = await open(page);
  const style = (loc: Locator, prop: 'fill' | 'stroke' | 'color') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const grey = await tokenColor(page, '--text-2');
  expect(await style(fig.locator('.mex__pi').first(), 'fill')).toBe(accent);
  expect(await style(fig.locator('.mex__ref').first(), 'stroke')).toBe(grey);
  expect(await style(fig.locator('[data-v="v"]'), 'color')).toBe(accent);
  await setSlider(fig, '例子', 1);
  expect(await style(fig.locator('.mex__node').first(), 'stroke')).toBe(accent);
  expect(await style(fig.locator('.mex__hard').first(), 'fill')).toBe(grey);
});

test('the figure fits, and every label fits the board, at both ends of β and in both examples', async ({ page }) => {
  const fig = await open(page);
  await expectFiguresFit(page);
  await expectLabelsFit(fig);
  const beta = await setSlider(fig, 'β', 0);
  await expectLabelsFit(fig);
  await beta.press('End');
  await expectLabelsFit(fig);
  await setSlider(fig, '例子', 1);
  await expectLabelsFit(fig);
  await setSlider(fig, 'β', 0);
  await expectLabelsFit(fig);
  await expectFiguresFit(page);
});

test('the glossary sends SAC here; seven pages point here, and mdp-bellman, exploration-bandits, trust-region, kl-estimators and entropy-collapse are related both ways', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  await expect(page.locator('#gl-sac')).toHaveCount(1);
  await expect(page.locator('#gl-sac .gl-pop__link')).toHaveCount(0); // 当前页就是详解
  const others = ['rl-basics/mdp-bellman', 'rl-basics/exploration-bandits', 'rl-basics/trust-region', 'alignment-rl/kl-estimators', 'alignment-rl/entropy-collapse'];
  await expect(page.locator('#related a')).toHaveCount(others.length);
  for (const other of others) await expect(page.locator(`#related a[href$="${other}/"]`), other).toHaveCount(1);
  for (const other of [...others, 'alignment-rl/ppo-dpo-grpo', 'rl-basics/on-off-policy']) {
    await page.goto(`${other}/`);
    await expect(page.locator('.article'), other).toContainText(TITLE);
    if (others.includes(other)) await expect(page.locator('#related a[href$="rl-basics/maxent-rl/"]'), other).toHaveCount(1);
  }
  // 最后一页是 on-off-policy，它的 SAC 指到这里
  await expect(page.locator('#gl-sac .gl-pop__link')).toHaveAttribute('href', /\/rl-basics\/maxent-rl\/$/);
});

test('the rl-basics module lists maxent-rl tenth, with code', async ({ page }) => {
  await page.goto('rl-basics/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids.slice(0, 10)).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage', 'actor-critic', 'importance-sampling', 'on-off-policy', 'trust-region', 'maxent-rl']);
  await expect(page.locator('article[data-topic="maxent-rl"]')).toContainText('5 道面试题 · 含手撕');
});
```

`[data-hl-on]` 的个数按 Task 7 的结构数：`gibbs` 是一步的柱一组加代码一行，共 2；`soft` 是读数一行加代码一行，共 2；`backup`、`seq` 是两步里的一组、读数一行和代码一行，共 3；`er`、`kl`、`first` 代码里没有。手机上点同一个 key 第二次会取消高亮，所以每个目标之前重新打开页面。手机上点节点的圆圈会点到圈里的数字，所以点的是 `.mex__backup .mex__v`；根节点在固定的页头下面，所以 `first` 点的是右边那条边上的字。读数的期望值来自 Task 7 的单元测试。讲 `related` 的测试要打开 8 个页面，用 `test.slow()`。

- [ ] **Step 7: 跑 E2E，确认失败**

这一步在写页面和改别的页面之前跑（`related` 指向还不存在的页面时，构建会失败）。

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/maxent-rl.spec.ts`
Expected：`86 page(s) built`；`16 failed`（页面还不存在，8 个测试在两个项目里都失败）。

- [ ] **Step 8: 页面**

新建 `src/content/topics/rl-basics/maxent-rl.mdx`：

```mdx
---
title: 熵正则、soft Bellman 与 KL 正则的最优策略
module: rl-basics
order: 10
summary: '只最大化回报时，最优策略往往是确定的；在回报上加熵奖励或减去对参考策略的 KL，最优策略就保持随机。一步时 KL 正则的最优策略是 Gibbs 分布 π_ref·e^{r/β}/Z，最大值是 soft 价值 β log Z，等于期望 reward 减去 β 倍的 KL。多步时每个状态上都是这样一个一步问题，下一步的 soft 价值并进 Q，就是 soft Bellman 方程，β 趋于 0 时回到 Bellman 最优方程。参考策略均匀时 KL 正则就是熵正则。LLM 的 RLHF 目标正是 KL 正则：整条回答上的闭式解是 DPO 的出发点，逐 token 看是确定转移上的 soft Bellman，logits 可以看成 soft Q。SAC 把熵正则用在连续控制上，是 off-policy 的 actor-critic'
keyPoints:
  - '一步：对 $\pi$ 最大化 $\mathbb E_\pi[r] - \beta\,\mathrm{KL}(\pi\|\pi_\text{ref})$，解是 $\pi^*(y) = \pi_\text{ref}(y)e^{r(y)/\beta}/Z$，$Z = \sum_y \pi_\text{ref}(y)e^{r(y)/\beta}$。目标恒等于 $\beta\log Z - \beta\,\mathrm{KL}(\pi\|\pi^*)$，所以最大值是 soft 价值 $\beta\log Z = \mathbb E_{\pi^*}[r] - \beta\,\mathrm{KL}(\pi^*\|\pi_\text{ref})$。$\beta \to 0$ 时趋于 $\pi_\text{ref}$ 给得出的最大 reward，$\beta \to \infty$ 时趋于 $\pi_\text{ref}$ 下的期望 reward'
  - '熵正则 $\mathbb E[r] + \alpha H(\pi)$ 是参考策略取均匀分布 $U$ 时的 KL 正则：$\mathrm{KL}(\pi\|U) = \log|\mathcal A| - H(\pi)$，两者只差常数 $\alpha\log|\mathcal A|$，最优策略都是 $\pi^* \propto e^{r/\alpha}$。两项一起加时 $\pi^* \propto \pi_\text{ref}^{\beta/(\alpha+\beta)}e^{r/(\alpha+\beta)}$，熵奖励相当于先把参考策略摊平'
  - 'soft Bellman：$Q(s, a) = r(s, a) + \gamma\,\mathbb E_{s''}[V(s'')]$，$V(s) = \beta\log\sum_a \pi_\text{ref}(a \mid s)e^{Q(s, a)/\beta}$，最优策略是 $\pi_\text{ref}(a \mid s)e^{(Q(s, a) - V(s))/\beta}$。log-sum-exp 对 $Q$ 是 1-Lipschitz 的，soft 值迭代和值迭代一样是 $\gamma$-压缩。$\beta \to 0$ 回到 Bellman 最优方程，均匀参考时两者的价值差在 0 和 $\beta\log|\mathcal A|/(1-\gamma)$ 之间；$\beta \to \infty$ 回到 $\pi_\text{ref}$ 的价值'
  - 'LLM：RLHF 的目标 $\mathbb E[R] - \beta\,\mathrm{KL}(\pi\|\pi_\text{ref})$ 在整条回答上的闭式解是 DPO 的出发点。序列的 KL 是沿着回答逐 token 的 log 比值之和的期望，所以把 $-\beta\log(\pi/\pi_\text{ref})$ 放进每个 token 的 reward，就是确定转移上的 soft Bellman，逐 token 的最优策略一路乘下来正好是整条回答的闭式解。From r to Q*（2404.12358）据此把语言模型的 logits 看成某个 token 级 reward 的最优 soft Q'
  - 'SAC（1801.01290）是 off-policy 的最大熵 actor-critic：soft Q 用回放缓冲区里的转移按 soft Bellman 回归，策略用重参数化的梯度往 $e^{Q/\alpha}$ 归一化的方向做 KL 投影，两个 Q 取较小的那个（v2，即 ICML 2018 版）。第一版靠调 reward 的尺度（温度的倒数）控制随机性；1812.05905 把平均熵写成约束，对偶变量就是 $\alpha$，自动调温度，目标熵在附录里取 $-\dim(\mathcal A)$'
stats:
  - { value: "0.546", label: "本页的图里 β = 0.2 时的 soft 价值 β log Z，等于期望 reward 0.691 减去 0.2 乘 KL 0.725；参考策略下的期望 reward 只有 0.384（示意）" }
  - { value: "0.370 → 0.533", label: "图里两步的树上第一步选 a 分支的概率：β = 0.2 时偏向有一条 1 分回答的 b 分支，β = 1 时偏向两条回答都不错的 a 分支（示意）" }
  - { value: "−dim(A)", label: "1812.05905 自动调温度时的目标熵，只写在附录 D 的超参数表里（HalfCheetah 是 −6）" }
questions:
  - id: maxent-closed
    type: 计算
    q: 一道题有 3 个回答，reward 是 $r = (2, 1, 0)$，参考策略 $\pi_\text{ref} = (0.2, 0.3, 0.5)$。求 $\beta = 1$ 时 $\mathbb E_\pi[r] - \beta\,\mathrm{KL}(\pi\|\pi_\text{ref})$ 的最优策略 $\pi^*$、最大值，以及 $\pi^*$ 下的期望 reward 和 KL。$\beta$ 取 0.5 和 2 时又怎样？
    a: |
      **闭式解。** 加上 $\sum_y \pi(y) = 1$ 的乘子 $\lambda$，对 $\pi(y)$ 求导得 $r(y) - \beta\big(\log\frac{\pi(y)}{\pi_\text{ref}(y)} + 1\big) - \lambda = 0$，所以 $\pi^*(y) \propto \pi_\text{ref}(y)e^{r(y)/\beta}$。$\beta = 1$ 时三个权重是 $0.2e^2 = 1.4778$、$0.3e = 0.8155$ 和 $0.5$，$Z = 2.7933$，

      $$
      \pi^* = (0.529,\ 0.292,\ 0.179)
      $$

      **最大值。** 把 $\log\pi^* = \log\pi_\text{ref} + r/\beta - \log Z$ 代进去，目标可以改写成 $\beta\log Z - \beta\,\mathrm{KL}(\pi\|\pi^*)$，所以最大值是 $\beta\log Z = \ln 2.7933 = 1.0272$，只在 $\pi = \pi^*$ 时取到。期望 reward 是 $2 \times 0.529 + 1 \times 0.292 = 1.350$，KL 是 $1.350 - 1.0272 = 0.3228$，直接按 $\sum_y \pi^*(y)\log\frac{\pi^*(y)}{\pi_\text{ref}(y)}$ 算也是这个数。参考策略下的期望 reward 是 0.7，最优策略多拿了 0.65，代价是 0.32 的 KL。

      **改变 $\beta$。** $\beta = 0.5$ 时权重是 $0.2e^4$、$0.3e^2$ 和 $0.5$，$\pi^* = (0.801, 0.163, 0.037)$，期望 reward 1.764，KL 0.915，最大值 $0.5\ln 13.636 = 1.306$。$\beta = 2$ 时 $\pi^* = (0.353, 0.322, 0.325)$，期望 reward 1.028，KL 0.084，最大值 $2\ln 1.538 = 0.861$。$\beta$ 越小越贪 reward，越大越接近 $\pi_\text{ref}$。参考策略给 0 的回答，$\pi^*$ 也给 0，所以 KL 正则不会让模型生成参考模型从不生成的回答。

      **追问：整条回答的 $Z(x)$ 算不出来，闭式解怎么用来训练？** DPO 把 reward 写成 $\beta\log\frac{\pi^*(y \mid x)}{\pi_\text{ref}(y \mid x)} + \beta\log Z(x)$，同一道题的两条回答相减时 $\log Z(x)$ 抵消，见「PPO、DPO 与 GRPO」那一页。`GVPO`（2609.21432，7 位作者，只看了摘要）把同一组回答的隐式 reward $\beta\log(\pi_\theta/\pi_\text{ref})$ 和真实 reward 都减去组内的平均，$\log Z(x)$ 同样消掉。它的摘要说梯度对应这两组中心化的值之间的均方误差，唯一的最优解正是 KL 约束下 reward 最大化的解，采样分布也可以灵活选，不需要重要性采样。
  - id: maxent-bellman
    type: 概念
    q: 多步时，KL 正则（或熵正则）的最优策略满足什么方程？$\beta \to 0$ 和 $\beta \to \infty$ 两端各是什么？放到 LLM 的 token 级 MDP 上，它说明了什么？
    a: |
      **soft Bellman。** 目标是 $\mathbb E\big[\sum_t \gamma^t\big(r(s_t, a_t) - \beta\log\frac{\pi(a_t \mid s_t)}{\pi_\text{ref}(a_t \mid s_t)}\big)\big]$，$t$ 是第几步。每个状态上都是一个一步问题：这一步的 reward 加上下一步的 soft 价值当作 $Q$，对动作取 Gibbs 分布。

      $$
      \begin{aligned}
      Q(s, a) &= r(s, a) + \gamma\,\mathbb E_{s'}[V(s')] \\
      V(s) &= \beta\log\sum_a \pi_\text{ref}(a \mid s)\,e^{Q(s, a)/\beta}
      \end{aligned}
      $$

      最优策略是 $\pi^*(a \mid s) = \pi_\text{ref}(a \mid s)\,e^{(Q(s, a) - V(s))/\beta}$。soft Q-learning（1702.08165）的定理 1、定理 2 是熵正则的版本，系数写成 $\alpha$，$V = \alpha\log\int e^{Q/\alpha}$。

      **两端。** $\beta \to 0$ 时 log-sum-exp 趋于 $\max_a Q(s, a)$，回到 Bellman 最优方程（「MDP、回报与 Bellman 方程」那一页）。每个状态上 $\max_a Q + \beta\log\pi_\text{ref}(a^* \mid s) \le V(s) \le \max_a Q$，$a^*$ 是 $Q$ 最大的动作，误差按 $\gamma$ 累加，所以均匀参考时 $V^* - V$ 在 0 和 $\beta\log|\mathcal A|/(1-\gamma)$ 之间。$\beta \to \infty$ 时 $V(s) \approx \mathbb E_{\pi_\text{ref}}[Q(s, \cdot)] + \mathrm{Var}_{\pi_\text{ref}}(Q(s, \cdot))/(2\beta)$，回到参考策略的价值，最优策略就是 $\pi_\text{ref}$。

      **LLM。** token 级 MDP 的状态是题目加上已经生成的前缀，动作是下一个 token $y_t$，转移是确定的，reward 只在回答结束时给，记作 $R(y)$。这时 $Q(s_t, y_t) = V(s_{t+1})$，结束时 $V = R(y)$。逐 token 的最优策略一路乘下来，中间的 $V$ 两两抵消，得到 $\pi^*(y) = \pi_\text{ref}(y)e^{R(y)/\beta}/Z$，正好是整条回答上的闭式解（本页「图示」一节的「两步」和「手撕」一节的 `sequence_probs`）。反过来，$\beta\log\frac{\pi^*(y_t \mid s_t)}{\pi_\text{ref}(y_t \mid s_t)} = Q(s_t, y_t) - V(s_t)$，logits 相对参考模型的差就是 soft 优势。From r to Q*（2404.12358）的正文由此说，DPO 训练隐式地学了一个 token 级的 reward，语言模型的 logits 定义了它的最优 Q 函数；摘要的说法是 DPO 可以在 token 级 MDP 里推成一个满足 Bellman 方程的 inverse Q-learning 算法。

      **追问：KL 正则让学习变容易了吗？** 在上下文 bandit（整条回答当一个动作）上，2411.04625 的摘要说，以前对 KL 正则 RLHF 的分析得到的样本复杂度和不加正则时一样是 $O(1/\epsilon^2)$，它证明 $\epsilon$ 足够小时只要 $O(1/\epsilon)$。2611.13480（1 位作者，只看了摘要）推广到折扣 MDP，把 KL 正则的最优策略看成「控制即推断」里轨迹上的后验，一个策略的次优程度是 $\beta$ 乘两个路径测度之间的 KL。摘要给的结论是，有生成模型（可以在任意状态和动作上采样）时，plug-in 估计用 $\widetilde O\big(KH^3/(\epsilon\max\{\epsilon, \beta\}) + KH\big)$ 个样本就从每个初始状态都 $\epsilon$-最优，$K$ 是状态动作对的个数，$H$ 是视野；$\epsilon \lesssim \min\{H, H^2/\beta\}$ 时没有算法能用得更少。$\epsilon < \beta$ 时这是 $1/\epsilon$ 的速率，对视野的依赖和不加正则时相同。
  - id: maxent-vs
    type: 对比
    q: 对照本页「图示」一节，熵正则和对参考策略的 KL 正则各是什么目标，最优策略各长什么样？LLM 的 RL 为什么几乎都用对参考模型的 KL，很少用熵奖励？两项同时加会怎样？
    a: |
      **两个目标。** 熵正则（soft Q-learning、SAC 的写法）是 $\mathbb E\big[\sum_t r_t + \alpha H(\pi(\cdot \mid s_t))\big]$，$r_t$ 是第 $t$ 步的 reward。一步时最优策略是 $\pi^* \propto e^{r/\alpha}$，$\alpha \to \infty$ 时趋于均匀分布。KL 正则（RLHF 的写法）是 $\mathbb E[R] - \beta\,\mathrm{KL}(\pi\|\pi_\text{ref})$，最优策略是 $\pi_\text{ref}e^{r/\beta}/Z$，$\beta \to \infty$ 时趋于 $\pi_\text{ref}$。因为 $\mathrm{KL}(\pi\|U) = \log|\mathcal A| - H(\pi)$，熵正则就是参考策略取均匀分布 $U$ 的 KL 正则，两者只差常数 $\alpha\log|\mathcal A|$。

      **KL 正则不一定让策略更随机。** 本页「图示」一节的例子里，参考策略把 0.4 给了 reward 只有 0.3 的回答，$\beta = 0.2$ 时 $\pi^*$ 的熵是 1.350，反而比 $\pi_\text{ref}$ 的 1.330 大。KL 拉住的是离参考策略的距离，不是熵。reverse KL $\mathrm{KL}(\pi\|\pi_\text{ref})$ 在 $\pi_\text{ref} = 0$ 的地方不许 $\pi$ 有概率，所以 $\pi^*$ 只在 $\pi_\text{ref}$ 的支撑里，参考模型几乎不生成的回答，KL 正则也给不出来。

      **LLM 为什么用 KL。** 参考模型（SFT 之后的模型）本身就是很强的先验，词表上的均匀分布不是，对整个词表加熵奖励，等于把概率往从不该出现的 token 上推。KL 还让策略留在 reward model 见过的分布附近，减轻 reward hacking，见「Reward hacking 与 RM 过优化」那一页。熵奖励的系数也很难调，「熵塌缩与 clip-higher」那一页引的 2505.22617 的实验里，系数 0.0001 和 0.001 对熵影响很小，0.01 让熵爆炸，0.005 稳住了熵，成绩却没有超过基线。反过来，DAPO 认为训练长链推理时模型可能明显偏离初始模型，干脆去掉了 KL 项，见「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」那一页。

      **两项一起加。** 对 $\mathbb E[r] - \beta\,\mathrm{KL}(\pi\|\pi_\text{ref}) + \alpha H(\pi)$ 求导，得到 $(\alpha + \beta)\log\pi = r + \beta\log\pi_\text{ref} + c$，$c$ 和回答无关，所以

      $$
      \pi^* \propto \pi_\text{ref}^{\beta/(\alpha+\beta)}\,e^{r/(\alpha+\beta)}
      $$

      熵奖励相当于先把参考策略摊平（指数小于 1），再用温度 $\alpha + \beta$ 取 Gibbs 分布。

      **追问：KL 放进 reward 和放进 loss 一样吗？** 把 $-\beta\log\frac{\pi_\theta}{\pi_\text{ref}}$ 加进每个 token 的 reward，后面 token 的 KL 也算进前面 token 的回报，优化的正是本页的序列级目标，最优策略满足 soft Bellman。把 KL 当作每个 token 自己的一项加进 loss，梯度只是序列 KL 梯度的一部分，见「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页。2505.17508 的第 2.1 节把这两种放法当作背景介绍，它的摘要讨论的是 KL 的方向、是否归一化和用哪个估计器。
  - id: maxent-sac
    type: 概念
    q: SAC 由哪几部分组成？为什么它能 off-policy 地用回放缓冲区？温度 $\alpha$ 怎样自动调？
    a: |
      **目标和理论。** SAC（1801.01290）最大化 $\sum_t \mathbb E\big[r(s_t, a_t) + \alpha H(\pi(\cdot \mid s_t))\big]$（式 1），$\alpha \to 0$ 时回到普通的目标；论文后面把 $\alpha$ 并进 reward 的尺度，这里写出来。表格情况下交替做两步。soft 策略评估按 $Q(s, a) \leftarrow r(s, a) + \gamma\,\mathbb E_{s'}[V(s')]$、$V(s) = \mathbb E_{a\sim\pi}[Q(s, a) - \alpha\log\pi(a \mid s)]$ 迭代到当前策略的 soft Q（引理 1）。soft 策略改进把新策略取成 $e^{Q(s, \cdot)/\alpha}$ 归一化以后在策略族里的 KL 投影（式 4），引理 2 保证 $Q$ 不降。两步交替，收敛到策略族里 soft Q 最大的策略（定理 1）。

      **实际的算法。** soft Q 网络按 $r + \gamma V(s')$ 回归，目标里用慢更新的目标网络；1801.01290 还单独训了一个 $V$ 网络，1812.05905 发现不需要，去掉了。策略用重参数化 $a = f_\phi(\varepsilon; s)$ 求 $\mathbb E\big[\alpha\log\pi(a \mid s) - Q(s, a)\big]$ 的梯度，论文说方差比似然比的估计小。两个 Q 网络独立训练，目标和策略梯度里都取较小的那个，压住策略改进时的正向偏差，做法来自 Fujimoto 等（2018）。这一条在 1801.01290 的 v2（ICML 2018 版）里，v1 没有。

      **为什么能 off-policy。** soft Bellman 的目标只要一个转移 $(s, a, r, s')$，$V(s')$ 用当前策略在 $s'$ 上重新算，所以数据是哪个策略采的都可以，不需要重要性权重。策略更新只用缓冲区里的状态，动作由当前策略重新采样。这和 DQN 能用回放缓冲区是同一个道理，见「on-policy、off-policy 与 offline RL」那一页。

      **温度。** 第一版的温度固定。论文第 5.2 节说 SAC 对 reward 的尺度特别敏感，因为它就是温度的倒数，这是唯一需要调的超参数，最好的值因任务而异。1812.05905 改成约束优化，最大化回报，同时要求每一步的期望熵不低于 $\bar H$。对偶变量就是 $\alpha$，用 $J(\alpha) = \mathbb E_{a\sim\pi}\big[-\alpha\log\pi(a \mid s) - \alpha\bar H\big]$ 做对偶梯度下降，熵低于 $\bar H$ 时 $\alpha$ 变大，高于时变小。附录 D 的超参数表里目标熵取 $-\dim(\mathcal A)$，HalfCheetah 是 −6。

      **追问：SAC 的熵和 PPO 的熵奖励有什么不同？** PPO 论文把熵奖励和 clip 目标、value 的 loss 加在一起，系数是 $c_2$，只奖励当前访问到的状态上的熵，不进回报。SAC 的熵进了回报，soft Q 里含有以后各步的熵，策略会为了以后还能保持随机而选动作。本页「图示」一节的两步例子就是这样，$\beta$ 大时第一步偏向两条回答都不错的 a 分支。
  - id: maxent-code
    type: 手撕
    q: 用 NumPy 写 KL 正则的 Gibbs 策略、soft 价值和表格 MDP 上的 soft 值迭代，再写 LLM 确定树上的 soft 回传。怎么测它们写对了？
    a: |
      实现见本页「手撕」一节的 `maxent_rl.py`，要点：

      - **Gibbs 策略**：在 log 空间里算 $\log\pi_\text{ref} + q/\beta$，减去最大值再 softmax。最后一维是动作，一批 $q$ 可以一起算。
      - **soft 价值**：$\max q + \beta\log\sum \pi_\text{ref}\,e^{(q - \max q)/\beta}$。不减最大值时，$q/\beta$ 超过 709 就在 float64 里溢出，比如 $q = 1$、$\beta = 0.001$。
      - **soft 值迭代**：$Q = r + \gamma PV$，$V$ 换成 $Q$ 每一行的 soft 价值，残差小于 tol 就停，返回 $V$、$Q$ 和 Gibbs 策略。
      - **树上的回传**：叶子返回 reward，内部节点对子节点的价值取 soft 价值（参考策略均匀）。每个节点按子节点的价值取 Gibbs 策略，一路乘下来就是每条回答的概率。

      **测试要查的。** 闭式解和图里的数。随机抽 400 个分布，目标都比 $\pi^*$ 的小，最大值等于 $\beta\log Z$。$\beta = 0.01$ 和 100 两端的极限，$\beta = 0.001$ 不溢出。均匀参考时 KL 正则和熵正则只差 $\beta\log 5$。在「MDP、回报与 Bellman 方程」那一页的网格上，$\beta$ 取 0.1、0.01、0.001 时 $0 \le V^* - V < \beta\log 4/(1-\gamma)$，对 soft Q 贪心就是对 $V^*$ 贪心；$\beta = 10^4$ 时等于均匀策略的策略评估。不动点满足 soft Bellman 方程，而且每个动作上都有 $V(s) = Q(s, a) - \beta\log\frac{\pi^*(a \mid s)}{\pi_\text{ref}(a \mid s)}$。树上 $\beta \to 0$ 时趋于 `backward_induction` 的 1（回答 ba），逐 token 一路乘的概率等于整条回答的闭式解。最后是计算题的数。
related: [mdp-bellman, exploration-bandits, trust-region, kl-estimators, entropy-collapse]
papers:
  - { title: "Reinforcement Learning with Deep Energy-Based Policies", arxiv: "1702.08165", year: 2017 }
  - { title: "Equivalence Between Policy Gradients and Soft Q-Learning", arxiv: "1704.06440", year: 2017 }
  - { title: "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor", arxiv: "1801.01290", year: 2018 }
  - { title: "Reinforcement Learning and Control as Probabilistic Inference: Tutorial and Review", arxiv: "1805.00909", year: 2018 }
  - { title: "Soft Actor-Critic Algorithms and Applications", arxiv: "1812.05905", year: 2018 }
  - { title: "Fast Global Convergence of Natural Policy Gradient Methods with Entropy Regularization", arxiv: "2007.06558", year: 2020 }
  - { title: "Iterative Preference Learning from Human Feedback: Bridging Theory and Practice for RLHF under KL-Constraint", arxiv: "2312.11456", year: 2023 }
  - { title: "From r to Q*: Your Language Model is Secretly a Q-Function", arxiv: "2404.12358", year: 2024 }
  - { title: "Sharp Analysis for KL-Regularized Contextual Bandits and RLHF", arxiv: "2411.04625", year: 2024 }
  - { title: "On the Design of KL-Regularized Policy Gradient Algorithms for LLM Reasoning", arxiv: "2505.17508", year: 2025 }
  - { title: "The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models", arxiv: "2505.22617", year: 2025 }
  - { title: "GVPO++: Group Variance Policy Optimization for LLM Post-Training and On-Policy Distillation", arxiv: "2609.21432", year: 2026 }
  - { title: "Sharp Sample Complexity of KL-Regularized Reinforcement Learning", arxiv: "2611.13480", year: 2026 }
reviewed: false
updated: 2026-12-17
---
import Callout from '@/components/content/Callout.astro';
import AnnotatedCode from '@/components/code/AnnotatedCode.astro';
import MaxEntExplorer from '@/components/viz/MaxEntExplorer';

## 直觉

只最大化回报时，最优策略往往是确定的，每个状态选 $Q$ 最大的动作（见「MDP、回报与 Bellman 方程」那一页）。很多时候我们想让策略保持随机，为了继续探索（见「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」那一页），或者为了不离开一个已经不错的参考模型太远。办法是在目标里加一项正则。熵正则加上 $\alpha H(\pi)$，奖励随机性；KL 正则减去 $\beta\,\mathrm{KL}(\pi\|\pi_\text{ref})$，拉住和参考策略的距离。参考策略是均匀分布时，两者只差一个常数。

加了正则以后，一步的问题有闭式解。最优策略是 $\pi_\text{ref}$ 乘上 $e^{r/\beta}$ 再归一化（$r$ 是 reward），$\beta$ 像温度：小时集中到 reward 最高的动作上，大时回到参考策略。最大值是 soft 价值 $\beta\log Z$，它是 max 的光滑版本。多步时把下一步的 soft 价值并进这一步的 $Q$，每个状态上又是一个一步问题，这就是 soft Bellman 方程。

LLM 的 RLHF 目标 $\mathbb E[R] - \beta\,\mathrm{KL}(\pi\|\pi_\text{ref})$ 正是 KL 正则的 RL，$R$ 是整条回答的 reward。整条回答当一个动作时，闭式解就是 DPO 的出发点；逐 token 看是一棵确定的树上的 soft Bellman，logits 可以看成 soft Q。连续控制里的 SAC 用的是熵正则，是 off-policy 的 actor-critic。

<mark>KL 正则的最优策略是 π_ref·exp(r/β)/Z，最大值是 soft 价值 β log Z = E[r] − β·KL；多步时每个状态都这样做一次，就是 soft Bellman，β → 0 回到 Bellman 最优方程。熵正则是参考策略均匀时的特例。LLM 的 RLHF 目标就是它，整条回答上的闭式解和逐 token 的 soft 最优是同一个策略。</mark>

## 图示

<MaxEntExplorer client:visible />

一步的例子是一道题的 5 个回答，reward 是 1、0.8、0.6、0.3、0，参考策略把 0.4 给了 reward 0.3 的 $y_4$，reward 最高的 $y_1$ 只有 0.02。空心柱是 $\pi_\text{ref}$，实心柱是 KL 正则的最优策略 $\pi^*$。$\beta = 0.2$ 时概率从 $y_4$ 挪到 $y_1$、$y_2$、$y_3$，期望 reward 从 0.384 升到 0.691，代价是 0.725 的 KL，soft 价值 $0.691 - 0.2 \times 0.725 = 0.546$。这时 $\pi^*$ 的熵 1.350 比 $\pi_\text{ref}$ 的 1.330 还大，因为 KL 拉住的是离参考策略的距离，不是熵。把 $\beta$ 拖到最左边的 0.01，$\pi^*$ 几乎全给 $y_1$，KL 是 $-\log 0.02 = 3.912$，soft 价值 $1 + 0.01\log 0.02 = 0.961$；拖到最右边的 100，$\pi^*$ 回到 $\pi_\text{ref}$，soft 价值回到 0.384。

切到「两步」。词表是 $\{a, b\}$，回答长度 2，4 条回答 aa、ab、ba、bb 的 reward $R$ 是 0.8、0.7、1、0，只在结束时给；每个节点的参考策略都是 ½、½，所以每一步的 KL 正则就是熵正则（$\alpha = \beta$，只差常数 $\beta\log 2$）。节点里是从叶子往上回传的 soft 价值，右边的灰字是不加正则时的 max，边上是 $\pi^*$，叶子下面是这条回答的概率。$\beta = 0.2$ 时 $V(s_a) = 0.756$、$V(s_b) = 0.863$，第一步选 a 的概率是 0.370；$\beta = 1$ 时 $V(s_a) = 0.751$ 比 $V(s_b) = 0.620$ 大，选 a 的概率变成 0.533。b 分支一好一坏，a 分支两条都不错，$\beta$ 小时 soft 价值接近 max，看的是最好的那条回答；$\beta$ 大时接近平均，所以滑块从 0.2 挪到 0.5 时第一步改为偏向 a。叶子的概率是逐 token 的 $\pi^*$ 一路乘下来的，和整条回答上的闭式解 $\frac14 e^{R/\beta}/Z$ 一样。全部按公式精确算出，示意。电脑上把鼠标移到柱、节点、叶子或读数上（手机上点一下），「手撕」里对应的一行一起高亮。

## 推导

**一步的闭式解。** 对一个分布 $\pi$ 最大化 $\mathbb E_\pi[r] - \beta\,\mathrm{KL}(\pi\|\pi_\text{ref})$。令 $\pi^*(y) = \pi_\text{ref}(y)e^{r(y)/\beta}/Z$，$Z = \sum_y \pi_\text{ref}(y)e^{r(y)/\beta}$，则 $r(y) = \beta\log\frac{\pi^*(y)}{\pi_\text{ref}(y)} + \beta\log Z$，代进目标得到

$$
\begin{aligned}
&\mathbb E_\pi[r] - \beta\,\mathrm{KL}(\pi\|\pi_\text{ref}) \\
&\quad = \beta\log Z - \beta\,\mathrm{KL}(\pi\|\pi^*)
\end{aligned}
$$

KL 不小于 0，只在 $\pi = \pi^*$ 时为 0，所以 $\pi^*$ 是唯一的最大值点，最大值是 soft 价值 $V = \beta\log Z$。取 $\pi = \pi^*$ 又得到 $\beta\log Z = \mathbb E_{\pi^*}[r] - \beta\,\mathrm{KL}(\pi^*\|\pi_\text{ref})$，就是图里最后一行读数验算的等式。

<Callout type="warn">
soft 价值 $\beta\log Z$ 不是 $\pi^*$ 下的期望 reward，要再减去 $\beta$ 倍的 KL，图里 $\beta = 0.2$ 时是 0.546 对 0.691。$r/\beta$ 加在 $\log\pi_\text{ref}$ 上再取 softmax，$\beta$ 小时 $e^{r/\beta}$ 会溢出，要先减去最大值。
</Callout>

**两端。** $\beta \to 0$ 时，$\beta\log Z$ 趋于 $\pi_\text{ref}(y) > 0$ 的回答里最大的 $r(y)$，$\pi^*$ 集中到这些回答上；更精确地，$V = \max r + \beta\log\pi_\text{ref}(y^*) + o(\beta)$，$y^*$ 是 reward 最高的回答（只有一个时）。$\beta \to \infty$ 时把 $\log\mathbb E_{\pi_\text{ref}}[e^{r/\beta}]$ 按累积量展开，$V = \mathbb E_{\pi_\text{ref}}[r] + \mathrm{Var}_{\pi_\text{ref}}(r)/(2\beta) + O(1/\beta^2)$，$\pi^*$ 回到 $\pi_\text{ref}$。图里 $\mathrm{Var}_{\pi_\text{ref}}(r) = 0.0677$，$\beta = 100$ 时第二项只有 0.0003。reverse KL 在 $\pi_\text{ref} = 0$ 的地方不许 $\pi$ 有概率，$\pi^*$ 只在 $\pi_\text{ref}$ 的支撑里。

**熵正则和 KL 正则。** 有限的动作集 $\mathcal A$ 上，均匀分布 $U$ 满足 $\mathrm{KL}(\pi\|U) = \log|\mathcal A| - H(\pi)$，所以 $\mathbb E[r] + \alpha H(\pi) = \mathbb E[r] - \alpha\,\mathrm{KL}(\pi\|U) + \alpha\log|\mathcal A|$。熵正则是参考策略取均匀分布的 KL 正则，最优策略是 $e^{r/\alpha}$ 归一化，最大值是 $\alpha\log\sum_y e^{r(y)/\alpha}$。SAC 和 soft Q-learning 的目标都是在第 $t$ 步加 $\alpha H(\pi(\cdot \mid s_t))$（$s_t$ 是第 $t$ 步的状态），RLHF 的目标是对参考模型的 KL。两项同时加时，最优策略是 $\pi_\text{ref}^{\beta/(\alpha+\beta)}e^{r/(\alpha+\beta)}$ 归一化（本页「面试追问」一节的对比题）。

**soft Bellman。** 多步时目标是 $\mathbb E\big[\sum_t \gamma^t\big(r(s_t, a_t) - \beta\log\frac{\pi(a_t \mid s_t)}{\pi_\text{ref}(a_t \mid s_t)}\big)\big]$，$a_t$ 是第 $t$ 步的动作，$\gamma$ 是折扣。固定以后各步的最优策略，状态 $s$ 上的问题就是一步的问题，reward 换成 $Q(s, a)$：

$$
\begin{aligned}
Q(s, a) &= r(s, a) + \gamma\,\mathbb E_{s'}[V(s')] \\
V(s) &= \beta\log\sum_a \pi_\text{ref}(a \mid s)\,e^{Q(s, a)/\beta}
\end{aligned}
$$

最优策略是 $\pi^*(a \mid s) = \pi_\text{ref}(a \mid s)\,e^{(Q(s, a) - V(s))/\beta}$。soft Q-learning（1702.08165）的定理 1、定理 2 给的是熵正则的版本，定理 3 说反复做这两步的不动点迭代收敛。原因和值迭代一样：soft 价值对 $Q$ 在 sup 范数下是 1-Lipschitz 的，所以 soft Bellman 备份是 $\gamma$-压缩。每个状态上 $\max_a Q + \beta\log\pi_\text{ref}(a^* \mid s) \le V(s) \le \max_a Q$，均匀参考时两个不动点的差满足 $0 \le V^* - V \le \beta\log|\mathcal A|/(1-\gamma)$，$\beta \to 0$ 回到 Bellman 最优方程。「手撕」一节在「MDP、回报与 Bellman 方程」那一页的网格上验证：$\beta = 0.001$ 时差最多 0.0075，界是 0.0139。

**每个动作上的一致性。** 对最优策略取 log，$Q(s, a) - \beta\log\frac{\pi^*(a \mid s)}{\pi_\text{ref}(a \mid s)} = V(s)$ 对每个动作都成立，不只是期望。转移确定时 $Q(s, a) = r(s, a) + \gamma V(s')$，于是 reward 可以写成 $\beta\log\frac{\pi^*}{\pi_\text{ref}}$ 加上 $V(s) - \gamma V(s')$，沿着轨迹加起来 $V$ 的项裂项抵消。DPO 的隐式 reward 就是这样来的。

**LLM 的 token 级和序列级。** 2312.11456 的摘要把带 reverse KL 正则的上下文 bandit 称作 RLHF 的标准数学写法，整条回答 $y$ 是一个动作，闭式解是 $\pi^*(y \mid x) = \pi_\text{ref}(y \mid x)e^{R(x, y)/\beta}/Z(x)$，$R(x, y)$ 是整条回答的 reward（见「PPO、DPO 与 GRPO」那一页）。按链式法则，序列的 KL 等于 $\mathbb E_\pi\big[\sum_t \log\frac{\pi(y_t \mid x, y_{<t})}{\pi_\text{ref}(y_t \mid x, y_{<t})}\big]$，所以把 $-\beta\log\frac{\pi}{\pi_\text{ref}}$ 放进每个 token 的 reward（PPO 的做法，见「KL 估计器（k1/k2/k3）与 KL 放在哪里」那一页），得到的是一个确定转移、$\gamma = 1$ 的 token 级 MDP 上的 KL 正则 RL。它的 soft 最优策略逐 token 乘起来，$V$ 两两抵消，正好是序列级的闭式解，本页「图示」一节的「两步」画的就是这件事。反过来读，$\beta\log\frac{\pi^*(y_t \mid s_t)}{\pi_\text{ref}(y_t \mid s_t)} = Q(s_t, y_t) - V(s_t)$。From r to Q*（2404.12358）的正文说，DPO 训练隐式地学了一个 token 级的 reward，语言模型的 logits 定义了它的最优 Q 函数，所以 DPO 也能做一定的信用分配（论文只给了定性的例子）。

**SAC。** 1801.01290 把熵正则的策略迭代做成 off-policy 的 actor-critic：soft Q 网络从回放缓冲区里的转移按 soft Bellman 回归，策略用重参数化的梯度朝 $e^{Q/\alpha}$ 归一化的方向做 KL 投影。表格情况下 soft 策略评估和 soft 策略改进交替，收敛到策略族里最好的策略（定理 1）。两个 Q 取较小的那个、去掉单独的 $V$ 网络、按目标熵自动调 $\alpha$ 这几条的出处见本页「面试追问」一节的 SAC 那道题。

**和策略梯度、自然梯度的关系。** 1704.06440 的摘要说，在熵正则的设定下，soft Q-learning 和一种策略梯度方法精确等价，Q-learning 方法和自然策略梯度也有联系。Cen 等（2007.06558）研究带熵正则的自然策略梯度，论文用 $\tau$ 表示熵系数，这里写成 $\alpha$，$\eta$ 是步长。表格型 softmax 时一步是 $\pi_{k+1} \propto \pi_k^{1-\eta\alpha/(1-\gamma)}\,e^{\eta Q_\alpha^{\pi_k}/(1-\gamma)}$，$k$ 是迭代的轮数，$Q_\alpha^{\pi_k}$ 是 $\pi_k$ 的 soft Q。精确的策略评估下，步长 $0 < \eta \le (1-\gamma)/\alpha$ 时按 $(1-\eta\alpha)^k$ 线性收敛，$\eta = (1-\gamma)/\alpha$ 时一步就是 soft 策略迭代 $\pi_{k+1} \propto e^{Q_\alpha^{\pi_k}/\alpha}$。不加正则的那一步见「TRPO、自然梯度与 PPO 的由来」那一页。

**控制即推断。** Levine 的综述（1805.00909）给每一步加一个二值的「最优」变量，令它为 1 的概率是 $e^{r(s_t, a_t)}$（要求 $r \le 0$），再求轨迹的后验，log 空间里的消息就是 soft 价值 $V = \log\int e^{Q}$。转移随机时精确的后验给出 $Q = r + \log\mathbb E_{s'}[e^{V(s')}]$，对下一个状态也取 soft max，偏乐观、冒险；固定真实的转移做变分推断，才回到上面期望形式的 soft Bellman。LLM 的转移是确定的，两种回传一样。

## 手撕

NumPy：`gibbs_policy` 是 KL 正则的最优策略，`soft_value` 是 soft 价值（先减最大值），`soft_value_iteration` 是表格 MDP 上的 soft 值迭代，`soft_backup` 和 `sequence_probs` 是 LLM 确定树上的 soft 回传和每条回答的概率。一步的例子和本页的图一样，网格用「MDP、回报与 Bellman 方程」那一页的。测试检查闭式解和图里的数，随机分布都不超过 $\pi^*$ 的目标，最大值等于 $\beta\log Z$，两端的极限和不溢出，均匀参考时和熵正则只差常数，网格上 $\beta \to 0$ 趋于 `mdp_bellman.value_iteration`（差在 0 和 $\beta\log 4/(1-\gamma)$ 之间）、$\beta$ 很大时等于均匀策略的 `policy_evaluation`，不动点的 soft Bellman 方程和每个动作上的一致性，树上 $\beta \to 0$ 趋于 `backward_induction`，逐 token 一路乘的概率等于整条回答的闭式解，以及计算题的数。

<AnnotatedCode src="rl-basics/maxent_rl.py" region="main" />
```

`summary`、`keyPoints`、`stats` 是纯文本或只有公式（D49）；`keyPoints` 用单引号，里面的 $s'$ 写成 `s''`（YAML 的单引号转义）。`summary` 里的 π_ref·e^{r/β}/Z 是纯文本，不进 KaTeX。正文里 `$…$` 外面不能写花括号（MDX 会当成 JS 表达式，构建报 `ReferenceError`），所以 `<mark>` 里写成 π_ref·exp(r/β)/Z。`Callout` 的 `type` 只有 `warn`、`ask`、`ok` 三种。`stats` 前两条是本页的图，标「示意」；第三条是 1812.05905 附录 D 的超参数表。2026 年 6 月以后的 2609.21432、2611.13480 只出现在「**追问…**」里，写了作者数（7 位、1 位）和「只看了摘要」，说法照摘要；2411.04625 的「以前的分析是 $O(1/\epsilon^2)$」也写明是摘要说的。`GVPO` 在反引号里。正文不写 PCL、DP、MLE、NPG、PMD（写成「每个动作上的一致性」「自然策略梯度」）。记号（E6）：KL 系数 $\beta$，熵系数和 SAC 的温度 $\alpha$（1702.08165、1801.01290 也写 $\alpha$；Cen 等的论文写 $\tau$，正文说明了改写），自然策略梯度的步长 $\eta$，迭代的轮数 $k$，整条回答的 reward $R$、一步的 reward $r$，LLM 的动作 $y_t$，状态 $s_t$、动作 $a_t$ 第一次出现时当场说明；本页没有 TD 误差，不用 $\delta$。说「无偏」的地方：本页没有。页内引用写清哪一节、哪一题，例如「本页「面试追问」一节的对比题」「本页「图示」一节的「两步」」。

- [ ] **Step 9: 缩写表、已有页面的指向、`related` 和两个已有的 spec**

`src/data/glossary.ts`，缩写表，在 TRPO 后面登记 SAC：

原文：

```ts
      topic: 'trust-region',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

改成：

```ts
      topic: 'trust-region',
    },
    {
      term: 'SAC',
      full: 'Soft Actor-Critic',
      zh: '软演员-评论家',
      desc: '最大熵 RL 的 off-policy actor-critic，目标是回报加上 α 倍的策略熵。soft Q 网络从回放缓冲区按 soft Bellman 回归，两个 Q 取较小的那个；策略用重参数化的梯度朝 exp(Q/α) 归一化的方向做 KL 投影。后来的版本按目标熵自动调温度 α。',
      topic: 'maxent-rl',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
```

`src/content/topics/alignment-rl/kl-estimators.mdx`，「放在哪里」那一段，InstructGPT 那一句后面加一句：

原文：

```markdown
对应的是整条序列的 KL。
```

改成：

```markdown
对应的是整条序列的 KL。这就是 KL 正则的 RL，它的最优策略和 soft Bellman 方程见「熵正则、soft Bellman 与 KL 正则的最优策略」那一页。
```

`src/content/topics/alignment-rl/kl-estimators.mdx`，`related`：

原文：

```yaml
related: [ppo-dpo-grpo, ppo-clip-gae, train-inference-mismatch, importance-sampling]
```

改成：

```yaml
related: [ppo-dpo-grpo, ppo-clip-gae, train-inference-mismatch, importance-sampling, maxent-rl]
```

`src/content/topics/alignment-rl/entropy-collapse.mdx`，「熵奖励」那一条的最后加一句：

原文：

```markdown
0.005 能稳住熵，但成绩没有超过基线。
```

改成：

```markdown
0.005 能稳住熵，但成绩没有超过基线。熵奖励的最优策略长什么样、和对参考模型的 KL 有什么不同，见「熵正则、soft Bellman 与 KL 正则的最优策略」那一页。
```

`src/content/topics/alignment-rl/entropy-collapse.mdx`，`related`：

原文：

```yaml
related: [grpo-variants, ppo-clip-gae, rl-reasoning-boundary, trust-region]
```

改成：

```yaml
related: [grpo-variants, ppo-clip-gae, rl-reasoning-boundary, trust-region, maxent-rl]
```

`src/content/topics/alignment-rl/ppo-dpo-grpo.mdx`，DPO 推导的第 1 步，闭式解那一句后面加一句（`related` 已有 8 个，不改）：

原文：

```markdown
要对所有可能的回答求和，算不出来。
```

改成：

```markdown
要对所有可能的回答求和，算不出来。推导和逐 token 的 soft Bellman 写法见「熵正则、soft Bellman 与 KL 正则的最优策略」那一页。
```

`src/content/topics/rl-basics/mdp-bellman.mdx`，「token 级和序列级」那一段，2312.11456 那一句后面加一句：

原文：

```markdown
并在这个写法下分析离线、在线和混合三种设定。
```

改成：

```markdown
并在这个写法下分析离线、在线和混合三种设定。这个写法的最优策略有闭式解，多步时变成 soft Bellman 方程，见「熵正则、soft Bellman 与 KL 正则的最优策略」那一页。
```

`src/content/topics/rl-basics/mdp-bellman.mdx`，`related`：

原文：

```yaml
  - policy-gradient
papers:
```

改成：

```yaml
  - policy-gradient
  - maxent-rl
papers:
```

`src/content/topics/rl-basics/exploration-bandits.mdx`，「保住熵」那一条的最后加一句：

原文：

```markdown
也就学不到东西，见「熵塌缩与 clip-higher」那一页。
```

改成：

```markdown
也就学不到东西，见「熵塌缩与 clip-higher」那一页。把熵或对参考模型的 KL 直接写进目标，最优策略本身就保持随机，见「熵正则、soft Bellman 与 KL 正则的最优策略」那一页。
```

`src/content/topics/rl-basics/exploration-bandits.mdx`，`related`：

原文：

```yaml
  - rl-reasoning-boundary
papers:
```

改成：

```yaml
  - rl-reasoning-boundary
  - maxent-rl
papers:
```

`src/content/topics/rl-basics/trust-region.mdx`，「镜像下降」那一段，第一句后面加一句：

原文：

```markdown
这是以 KL 为距离的策略镜像下降的一步。
```

改成：

```markdown
这是以 KL 为距离的策略镜像下降的一步。它和 KL 正则的最优策略 $\pi_\text{ref}e^{r/\beta}/Z$ 是同一个形式（$\pi$ 当参考策略，$A$ 当 reward，$\beta = 1/\eta$），见「熵正则、soft Bellman 与 KL 正则的最优策略」那一页。
```

`src/content/topics/rl-basics/trust-region.mdx`，`related`：

原文：

```yaml
related: [policy-gradient, importance-sampling, entropy-collapse]
```

改成：

```yaml
related: [policy-gradient, importance-sampling, entropy-collapse, maxent-rl]
```

`src/content/topics/rl-basics/on-off-policy.mdx`，对比题「经验回放」那一段，SAC 去掉反引号（本任务登记）并加一句指向：

原文：

```markdown
例子是 DQN、`SAC`（1801.01290）和 LLM 里的 ReVal。
```

改成：

```markdown
例子是 DQN、SAC（1801.01290，它的目标见「熵正则、soft Bellman 与 KL 正则的最优策略」那一页）和 LLM 里的 ReVal。
```

`tests/e2e/trust-region.spec.ts`，讲 `related` 的测试名：

原文：

```ts
test('the glossary sends TRPO here; four pages point here, and policy-gradient, importance-sampling and entropy-collapse are related both ways'
```

改成：

```ts
test('the glossary sends TRPO here; five pages point here, and policy-gradient, importance-sampling, entropy-collapse and maxent-rl are related both ways'
```

`tests/e2e/trust-region.spec.ts`，`related` 的清单：

原文：

```ts
  const others = ['rl-basics/policy-gradient', 'rl-basics/importance-sampling', 'alignment-rl/entropy-collapse'];
```

改成：

```ts
  const others = ['rl-basics/policy-gradient', 'rl-basics/importance-sampling', 'alignment-rl/entropy-collapse', 'rl-basics/maxent-rl'];
```

`tests/e2e/trust-region.spec.ts`，指过来的页面加上 maxent-rl：

原文：

```ts
'rl-basics/policy-gradient', 'rl-basics/importance-sampling']) {
```

改成：

```ts
'rl-basics/policy-gradient', 'rl-basics/importance-sampling', 'rl-basics/maxent-rl']) {
```

`tests/e2e/exploration-bandits.spec.ts`，讲 `related` 的测试名（9a 的 spec）：

原文：

```ts
mdp-bellman, bon-beam-mcts and rl-reasoning-boundary point here and are related both ways'
```

改成：

```ts
mdp-bellman, bon-beam-mcts, rl-reasoning-boundary and maxent-rl point here and are related both ways'
```

`tests/e2e/exploration-bandits.spec.ts`，`related` 的清单（9a 的 spec）：

原文：

```ts
  const others = ['rl-basics/mdp-bellman', 'reasoning/bon-beam-mcts', 'reasoning/rl-reasoning-boundary'];
```

改成：

```ts
  const others = ['rl-basics/mdp-bellman', 'reasoning/bon-beam-mcts', 'reasoning/rl-reasoning-boundary', 'rl-basics/maxent-rl'];
```

`README.md`，联动 key 一节，在 trust-region 的后面加 maxent-rl：

原文：

```markdown
`gain`、`bound`、`clip` 只联动图里的曲线和读数；
```

改成：

```markdown
`gain`、`bound`、`clip` 只联动图里的曲线和读数；maxent-rl 的 `gibbs`（π* 的柱和 `maxent_rl.py` 里 `gibbs_policy` 的一行）、`soft`（soft 价值那一行读数和 `soft_value` 的 return）、`backup`（两步的树的节点、第一行读数和 `soft_backup` 里回传的一行）、`seq`（叶子、第三行读数和 `sequence_probs` 里一路乘的一行），`er`、`kl`、`first` 只联动图里的读数（`first` 还有根节点两条边上的 π*）；
```

`README.md`，现有的解法，接在 `trust_region.py` 后面：

原文：

```markdown
沿负梯度时返回原来的参数）、`coding/mlp_backprop.py`（NumPy
```

改成：

```markdown
沿负梯度时返回原来的参数）、`rl-basics/maxent_rl.py`（KL 正则的 Gibbs 策略、soft 价值、表格 MDP 上的 soft 值迭代、LLM 确定树上的 soft 回传和每条回答的概率，NumPy；例子和本页的图一样：闭式解和 β = 0.2 的 π*，随机 400 个分布都不超过 π* 的目标、最大值等于 β log Z，β = 0.01 和 100 两端的极限、β = 0.001 不溢出，均匀参考时和熵正则只差 β log 5，mdp-bellman 的网格上 β 取 0.1、0.01、0.001 时 0 ≤ V* − V < β log 4/(1 − γ) 而且贪心的动作相同、β = 10⁴ 时等于均匀策略的策略评估，不动点满足 soft Bellman 方程和每个动作上的一致性，树上 β → 0 趋于 backward_induction 的 1、β = 1 时 V(s_a) = 0.751、V(s_b) = 0.620、V(s₀) = 0.688，逐 token 一路乘的概率等于整条回答的闭式解，计算题 r = (2, 1, 0)、π_ref = (0.2, 0.3, 0.5) 在 β 取 0.5、1、2 时的数）、`coding/mlp_backprop.py`（NumPy
```

七个页面都不改 `reviewed`、`updated`（都是 `reviewed: false`）。ppo-dpo-grpo 的 `related` 已有 8 个（E4 的上限），不加；kl-estimators、entropy-collapse、mdp-bellman、ppo-dpo-grpo、on-off-policy 的 spec 不查 `related` 的个数或不列清单，不用改。on-off-policy 那一处把 Task 4 写的 `` `SAC` `` 改成 SAC，因为本任务登记了它。

- [ ] **Step 10: 跑 E2E，确认通过**

Run: `npm run build && env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test tests/e2e/maxent-rl.spec.ts tests/e2e/trust-region.spec.ts tests/e2e/exploration-bandits.spec.ts tests/e2e/mdp-bellman.spec.ts tests/e2e/kl-estimators.spec.ts tests/e2e/entropy-collapse.spec.ts tests/e2e/on-off-policy.spec.ts tests/e2e/ppo-dpo-grpo.spec.ts tests/e2e/glossary.spec.ts`
Expected：`87 page(s) built`；`123 passed`、`1 skipped`。

- [ ] **Step 11: 完整检查**

Run: `npm run typecheck && npx vitest run && npm run test:py && npm run build`
Expected：typecheck 退出码 0；Vitest `Test Files  109 passed (109)`、`Tests  910 passed (910)`（本任务没有单元测试）；pytest `695 passed`；`87 page(s) built`。

Run: `/private/tmp/p8d-t215/bin/python -m pytest`（在仓库根目录跑；没有这个 venv 就跳过）
Expected：`695 passed`。

Run: `env -u AI_AGENT -u CLAUDECODE E2E_PORT=4399 npx playwright test`
Expected：0 failed，`1217 passed`、`11 skipped`（本页的 spec 8 × 2 个，`samples.spec.ts` 按页面数多 2 个）。跑完 `lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

Run: `command grep -rh "^    type: " src/content/topics | sort | uniq -c`
Expected：概念 121、对比 72、计算 65、开放 72、手撕 60，共 390 题。首页「RL 基础」的卡片是「10 个知识点 · 53 题」，「手撕代码」是「67 个知识点 · 65 题」。

Run: `command grep -rn "缩小\|少.*倍\|下一题\|窗口内\|带作者\|不独立\|浅色\|计划作者\|计划正文" src/content/topics/rl-basics solutions/rl-basics`
Expected：没有输出。

去掉反引号里的内容、公式和 `papers` 的标题以后，本页的全大写缩写都已登记：

```bash
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^  - \{ title:.*$","",s); s=re.sub(r"`[^`\n]*`","C",s); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); print(sorted(set(re.findall(r"(?<![A-Za-z0-9])[A-Z][A-Z0-9]+(?![A-Za-z0-9])",s))))' src/content/topics/rl-basics/maxent-rl.mdx
```

Expected：`['CISPO', 'DAPO', 'DPO', 'DQN', 'GRPO', 'GSPO', 'ICML', 'KL', 'LLM', 'MDP', 'PPO', 'RL', 'RLHF', 'RLOO', 'RM', 'SAC', 'SFT', 'TRPO', 'UCB']`（`CISPO`、`GSPO`、`RLOO` 来自「GRPO 变体：RLOO / Dr. GRPO / DAPO / GSPO / CISPO」这个标题，`RM` 来自「Reward hacking 与 RM 过优化」，`UCB` 来自「探索与多臂老虎机：ε-greedy、UCB 与 Thompson sampling」，`TRPO` 来自「TRPO、自然梯度与 PPO 的由来」；`SAC` 是这个任务登记的）。

Run: `command grep -n "#" solutions/rl-basics/maxent_rl.py | sed 's/^\([0-9]*:\)[^#]*#/\1#/' | command grep -wE "PG|IS|MC|OOD|ESS|NPG|PDL|PMD|CPI|CG|TV|PCL|DP|SAC"`
Expected：没有输出（只查注释）。

本页按 id 引用的论文都在 `papers` 里、`papers` 按 id 排好序，2026 年 6 月以后的 id 只出现在答案里：

```bash
f=src/content/topics/rl-basics/maxent-rl.mdx
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); fm=s.split("\n---\n",1)[0]; ids=re.findall(r"arxiv: \"([0-9.]+)\"",fm); rest=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sys.argv[1].split("/")[-1], sorted(set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))-set(ids)), sorted(set(ids)-set(re.findall(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?![0-9])",rest))), ids==sorted(ids))' "$f"
python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"(?m)^    a: \|\n(?:(?:      .*)?\n)*","",s); s=re.sub(r"(?m)^  - \{ title:.*$","",s); print(sorted(set(re.findall(r"26(?:0[6-9]|1[0-2])\.[0-9]{5}",s))))' "$f"
```

Expected：`maxent-rl.mdx [] [] True` 和 `[]`（13 篇都按 id 引用；2609.21432、2611.13480 只在答案里）。

每句话最多一个全角冒号（新页面；改过的页面里只有改之前就有的几句）：

```bash
for f in src/content/topics/rl-basics/maxent-rl.mdx src/content/topics/rl-basics/mdp-bellman.mdx src/content/topics/rl-basics/exploration-bandits.mdx src/content/topics/rl-basics/trust-region.mdx src/content/topics/rl-basics/on-off-policy.mdx src/content/topics/alignment-rl/entropy-collapse.mdx src/content/topics/alignment-rl/kl-estimators.mdx src/content/topics/alignment-rl/ppo-dpo-grpo.mdx; do python3 -c 'import re,sys; s=open(sys.argv[1],encoding="utf-8").read(); s=re.sub(r"\$\$[\s\S]*?\$\$"," ",s); s=re.sub(r"\$[^$\n]*\$","X",s); s=re.sub(r"`[^`\n]*`","C",s); [print(sys.argv[1].split("/")[-1], t.strip()[:60]) for l in s.split("\n") for t in re.split(r"(?<=[。！？])",l) if t.count("：")>1]' "$f"; done
```

Expected：只有三行，都是改之前就有的：kl-estimators 的「也不是都去掉：Tülu 3 的 RLVR 保留了 KL 惩罚…」和「测试的做法：在一个 5 个 token 的词表上…」，ppo-dpo-grpo 的「- **Dr. GRPO**：去掉按回答长度…」（本任务加的句子里没有冒号）。

- [ ] **Step 12: 量公式和代码块**

起预览：`npx astro preview --port 4399 --host 127.0.0.1`（后台跑，记下 PID）。

Run: `for s in light dark; do ORIGIN=http://127.0.0.1:4399/ SCHEME=$s SHOTS=0 node .superpowers/sdd/tools/measure.mjs rl-basics/maxent-rl/; done`
Expected：两种配色都是 `[1280 …] tables=[] displays=5 cut=0 minDisplaySlack=445 pageOverflow=0` 和 `[390 …] pageOverflow=0 scrollingDisplays=0`（本页没有表格）。390 上每个公式的余量最小 35px：「推导」一节的恒等式和两处 soft Bellman 都用 `aligned` 写成两行，计算题的 $\pi^*$ 单独一行，对比题的两项一起加的最优策略一行。如果实现时改了公式，390 上要重新量，不要缩字号。

Run: `ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs rl-basics/maxent-rl/`
Expected：`[1280] … scrollingPre=[] scrollingAc=[]`；390 下 `scrollingAc=[{"i":0,"over":323}]`（手撕代码在自己的框里横向滚动，和别的页面一样）。

改过的七个页面也量一遍（只加了一句话或 `related`，on-off-policy 去掉一对反引号）：

Run: `for p in rl-basics/mdp-bellman/ rl-basics/exploration-bandits/ rl-basics/trust-region/ rl-basics/on-off-policy/ alignment-rl/entropy-collapse/ alignment-rl/kl-estimators/ alignment-rl/ppo-dpo-grpo/; do ORIGIN=http://127.0.0.1:4399/ SCHEME=light SHOTS=0 node .superpowers/sdd/tools/measure.mjs $p; ORIGIN=http://127.0.0.1:4399/ node .superpowers/sdd/tools/pre-scroll.mjs $p; done`
Expected：
- mdp-bellman `tables=[] displays=7 cut=0 minDisplaySlack=426`，exploration-bandits `displays=4 … minDisplaySlack=505`，trust-region `displays=12 … minDisplaySlack=428`，on-off-policy `tables=[{"cw":760,"nat":714,"slack":46}] displays=3 … minDisplaySlack=422`，entropy-collapse `displays=3 … minDisplaySlack=479`；五页 390 下 `scrollingDisplays=0`，1280 下 `scrollingPre=[] scrollingAc=[]`。
- kl-estimators `tables=[] displays=3 cut=0 minDisplaySlack=106`，390 下 `scrollingDisplays=2`（$k_1$、$k_3$ 的定义和三个梯度的期望，改之前就在自己的框里滚动，304px、245px）；1280 下 `scrollingAc=[{"i":0,"over":102}]`，改之前就有（D62、D89）。
- ppo-dpo-grpo `tables=[{"cw":760,"nat":662,"slack":98}] displays=4 cut=0 minDisplaySlack=64`，390 下 `scrollingDisplays=3`（PPO、GRPO 的目标和 DPO 的 loss，改之前就在自己的框里滚动）；1280 下 `scrollingPre=[] scrollingAc=[{"i":0,"over":65}]`，改之前就有（D62）。本任务在这两页只加一句话和 `related`，不碰公式和代码。
- 七个页面都是 `pageOverflow=0`。

量完按 PID 停掉预览，`lsof -nP -iTCP:4399 -sTCP:LISTEN` 没有输出。

- [ ] **Step 13: 人工看一遍**

1280 和 390、亮色和暗色各看一遍，再悬停：初始是「一步」、$\beta = 0.2$。5 组柱子，空心的 $\pi_\text{ref}$（0.02、0.08、0.3、0.4、0.2）和实心的 $\pi^*$，柱上的数 0.19、0.28、0.39、0.12、0.01 写在两根里较高的那根上面，不压住空心柱；横轴下面是 y₁ 到 y₅ 和 r = 1 到 r = 0。读数 3 行：期望 reward 0.691（$\pi_\text{ref}$ 下 0.384），KL 0.725、熵 1.350（$\pi_\text{ref}$ 的 1.330），soft 价值 0.546 = 0.691 − 0.2 × 0.725。$\beta$ 拖到最左边的 0.01，实心柱几乎全在 y₁；拖到最右边的 100，实心柱和空心柱重合。切到「两步」：根节点 0.816、左节点 0.756、右节点 0.863，右边的灰字是 max 1、max 0.8、max 1，不压住往下的边；边上是 a 0.37、b 0.63、a 0.62、b 0.38、a 0.99、b 0.01；叶子是「aa，R = 0.8」到「bb，R = 0」和 p = 0.23、0.14、0.63、0.00；读数的期望 reward 0.908。$\beta$ 拖到 0.5 以后第一步改为偏向 a（$\beta = 1$ 时 0.533）。悬停实心柱、soft 价值那一行读数、节点和叶子，「手撕」里分别亮起 `gibbs_policy` 里加 $\log\pi_\text{ref}$ 的一行、`soft_value` 的 return、`soft_backup` 的 return 和 `sequence_probs` 里一路乘的一行；悬停期望 reward、KL 两行读数和根节点的两条边，只亮图和读数。390 下图里的字最小约 7px（按 viewBox 缩放），读数折行折在空格处。七个被改的页面加的那句话读起来通顺、链接能点；on-off-policy 对比题里的 SAC 显示成缩写，悬停有「软演员-评论家」的解释。

- [ ] **Step 14: 提交**

```bash
git add solutions/rl-basics/maxent_rl.py solutions/rl-basics/test_maxent_rl.py src/content/topics/rl-basics/maxent-rl.mdx tests/e2e/maxent-rl.spec.ts src/data/glossary.ts src/content/topics/alignment-rl/kl-estimators.mdx src/content/topics/alignment-rl/entropy-collapse.mdx src/content/topics/alignment-rl/ppo-dpo-grpo.mdx src/content/topics/rl-basics/mdp-bellman.mdx src/content/topics/rl-basics/exploration-bandits.mdx src/content/topics/rl-basics/trust-region.mdx src/content/topics/rl-basics/on-off-policy.mdx tests/e2e/trust-region.spec.ts tests/e2e/exploration-bandits.spec.ts README.md
git commit -m "feat: maxent-rl topic, the tenth and last page of the rl-basics module, with why maximising the return alone gives a deterministic policy and what the entropy bonus and the KL to a reference policy each keep, the one-step closed form π* = π_ref·e^{r/β}/Z with the objective rewritten as β log Z − β·KL(π‖π*) so the maximum is the soft value β log Z = E_π*[r] − β·KL(π*‖π_ref) (0.546 = 0.691 − 0.2 × 0.725 on the figure, where π* has more entropy than π_ref), both ends of β, the entropy bonus as the KL to the uniform policy up to the constant α log|A| and the policy π_ref^{β/(α+β)}·e^{r/(α+β)} when both are added, the soft Bellman equation with log-sum-exp as a 1-Lipschitz γ-contraction and the gap to the Bellman optimality equation between 0 and β log|A|/(1 − γ), the per-action consistency behind the implicit reward of DPO, the token-level MDP of an LLM where the token-by-token soft optimum multiplies out to the closed form over whole answers (the two-step tree on the figure, first-step probability of a 0.370 at β = 0.2 and 0.533 at β = 1) and the logits as a soft Q (From r to Q*), SAC as an off-policy maximum-entropy actor-critic with the twin Q of v2 and the automatic temperature of 1812.05905 (target entropy −dim(A) in its appendix), entropy-regularised natural policy gradient, control as inference, and the Gibbs policy, the soft value, soft value iteration and the soft backup on a token tree in NumPy, tested against mdp_bellman.value_iteration, policy_evaluation and backward_induction, tests and E2E; register SAC; kl-estimators, entropy-collapse, ppo-dpo-grpo, mdp-bellman, exploration-bandits, trust-region and on-off-policy point here; related mdp-bellman, exploration-bandits, trust-region, kl-estimators and entropy-collapse both ways"
```

---

## 依赖已有页面的原文

下面 38 条原文在 9c 开始以前就在仓库里，一共用了 41 次：
- 3 条是前几批的计划写的 README 共享位置：图组件清单（`MlpBackpropStepper` 那一条，Task 1、3、5、7 各用 1 次，共 4 次）、联动 key 清单和现有的解法（各用 1 次，Task 2；Task 4、6、8 接在 9c 自己写的条目后面）。
- 1 条是 `src/data/glossary.ts` 词条列表的末尾（9b 的 `REINFORCE` 那一条的 `topic`、`},`、`],` 和 `ignore` 四行合起来才唯一），用 1 次（Task 6；Task 8 接在 Task 6 的 `TRPO` 后面）。
- 14 条在第 2 批的页面上，各用 1 次：train-inference-mismatch 的一句、kl-estimators 的一句和 `related`、grpo-variants 的一句（Task 2），rl-scaling 的一句和 `related`、dpo-variants 的一句和 `related`（Task 4），entropy-collapse 的一句和 `related`、ppo-clip-gae 的一句（Task 6），kl-estimators、entropy-collapse、ppo-dpo-grpo 各一句（Task 8）。
- 20 条在 9a、9b 的页面和 spec 上，各用 1 次（**9a / 9b 页面，执行前要复核**）：td-q-learning 的一句和 `related`、policy-gradient 的一句、baseline-advantage 的半句、`td-q-learning.spec.ts` 的两处、`actor-critic.spec.ts` 的一行（Task 2），td-q-learning 的一句、actor-critic 的半句（Task 4），policy-gradient 的一句和 `related`、`policy-gradient.spec.ts` 的三行（Task 6），mdp-bellman 的一句和 `related` 最后一项、exploration-bandits 的一句和 `related` 最后一项、`exploration-bandits.spec.ts` 的两行（Task 8）。9a、9b 的页面上只锚 `related` 的一行、spec 的一行和短句，不锚整段。

计划作者在 `7b6a4c1`（9b 合进 `main` 以后）上逐条确认过，每条都恰好出现一次（`git archive 7b6a4c1` 解出来的一份干净的树上跑下面的命令，38 行都打印 `1`）。同一条原文用了几次的（README 的图组件清单），每次插入以后原文还是恰好一次、位置不变，后面的任务照样对得上。

分支在 9c 开始前还可能有只改措辞的提交。开始前在本分支上跑一遍，每行都应该打印 `1`：

```bash
command grep -cF '  - `MlpBackpropStepper`（' README.md
command grep -cF '要最大化的是序列级的期望奖励。' src/content/topics/alignment-rl/train-inference-mismatch.mdx
command grep -cF '否则要乘上重要性权重 $\pi_\theta/\pi_\text{old}$。' src/content/topics/alignment-rl/kl-estimators.mdx
command grep -cxF 'related: [ppo-dpo-grpo, ppo-clip-gae, train-inference-mismatch]' src/content/topics/alignment-rl/kl-estimators.mdx
command grep -cF '所有 token 都有梯度，只是权重被截断。' src/content/topics/alignment-rl/grpo-variants.mdx
command grep -cF '用别的策略采的数据学贪心策略时要乘重要性权重，或者把迹截断。' src/content/topics/rl-basics/td-q-learning.mdx
python3 -c 'print(open("src/content/topics/rl-basics/td-q-learning.mdx", encoding="utf-8").read().count("related:\n  - mdp-bellman\n  - actor-critic\n"))'
command grep -cF '用概率比 $\rho_t$ 修正，见「PPO 细节：clip、GAE 与 value model」那一页。' src/content/topics/rl-basics/policy-gradient.mdx
command grep -cF '回答实际上从采样分布 $\mu$ 来，' src/content/topics/rl-basics/baseline-advantage.mdx
command grep -cF "mdp-bellman is related both ways, and actor-critic is related', async ({ page }) => {" tests/e2e/td-q-learning.spec.ts
python3 -c 'print(open("tests/e2e/td-q-learning.spec.ts", encoding="utf-8").read().count("  await expect(page.locator(\x27#related a\x27)).toHaveCount(2);\n  await expect(page.locator(\x27#related a[href$=\"rl-basics/actor-critic/\"]\x27)).toHaveCount(1);"))'
command grep -cxF "  expect(ids).toEqual(['mdp-bellman', 'td-q-learning', 'exploration-bandits', 'policy-gradient', 'baseline-advantage', 'actor-critic']);" tests/e2e/actor-critic.spec.ts
command grep -cF '；mlp-backprop 的计算图节点' README.md
command grep -cF '、`coding/mlp_backprop.py`（NumPy' README.md
command grep -cF '第 282 页的定理）。' src/content/topics/rl-basics/td-q-learning.mdx
command grep -cF '又回到了 off-policy 的问题，' src/content/topics/rl-basics/actor-critic.mdx
command grep -cF '这也是输出层用 FP32 的原因（见「训推不一致与修正」那一页）。' src/content/topics/alignment-rl/rl-scaling.mdx
command grep -cxF 'related: [loss-aggregation, rlvr, rl-reasoning-boundary]' src/content/topics/alignment-rl/rl-scaling.mdx
command grep -cF '模型也无法在自己的回答上得到反馈。' src/content/topics/alignment-rl/dpo-variants.mdx
command grep -cxF 'related: [ppo-dpo-grpo, reward-models, reward-hacking]' src/content/topics/alignment-rl/dpo-variants.mdx
python3 -c 'print(open("src/data/glossary.ts", encoding="utf-8").read().count("      topic: \x27policy-gradient\x27,\n    },\n  ],\n  ignore: [\x27KB\x27, \x27MB\x27, \x27GB\x27, \x27TB\x27],"))'
command grep -cxF '自然策略梯度给 $\Delta z_a = \eta A_a$，所以' src/content/topics/alignment-rl/entropy-collapse.mdx
command grep -cxF 'related: [grpo-variants, ppo-clip-gae, rl-reasoning-boundary]' src/content/topics/alignment-rl/entropy-collapse.mdx
command grep -cF '训练时要同时看被 clip 的 token 比例和新旧策略之间的 KL。' src/content/topics/alignment-rl/ppo-clip-gae.mdx
command grep -cF '而接近确定的策略梯度接近 0。' src/content/topics/rl-basics/policy-gradient.mdx
command grep -cxF 'related: [mdp-bellman, baseline-advantage, actor-critic, loss-aggregation]' src/content/topics/rl-basics/policy-gradient.mdx
command grep -cF "ppo-dpo-grpo, loss-aggregation and latent-reasoning point here, and mdp-bellman, baseline-advantage, actor-critic and loss-aggregation are related both ways'" tests/e2e/policy-gradient.spec.ts
command grep -cxF "  const others = ['rl-basics/mdp-bellman', 'rl-basics/baseline-advantage', 'rl-basics/actor-critic', 'alignment-rl/loss-aggregation'];" tests/e2e/policy-gradient.spec.ts
command grep -cxF "  for (const other of ['alignment-rl/ppo-dpo-grpo', 'alignment-rl/loss-aggregation', 'reasoning/latent-reasoning']) {" tests/e2e/policy-gradient.spec.ts
command grep -cF '对应的是整条序列的 KL。' src/content/topics/alignment-rl/kl-estimators.mdx
command grep -cF '0.005 能稳住熵，但成绩没有超过基线。' src/content/topics/alignment-rl/entropy-collapse.mdx
command grep -cF '要对所有可能的回答求和，算不出来。' src/content/topics/alignment-rl/ppo-dpo-grpo.mdx
command grep -cF '并在这个写法下分析离线、在线和混合三种设定。' src/content/topics/rl-basics/mdp-bellman.mdx
python3 -c 'print(open("src/content/topics/rl-basics/mdp-bellman.mdx", encoding="utf-8").read().count("  - policy-gradient\npapers:"))'
command grep -cF '也就学不到东西，见「熵塌缩与 clip-higher」那一页。' src/content/topics/rl-basics/exploration-bandits.mdx
python3 -c 'print(open("src/content/topics/rl-basics/exploration-bandits.mdx", encoding="utf-8").read().count("  - rl-reasoning-boundary\npapers:"))'
command grep -cF "mdp-bellman, bon-beam-mcts and rl-reasoning-boundary point here and are related both ways'" tests/e2e/exploration-bandits.spec.ts
command grep -cxF "  const others = ['rl-basics/mdp-bellman', 'reasoning/bon-beam-mcts', 'reasoning/rl-reasoning-boundary'];" tests/e2e/exploration-bandits.spec.ts
```

有一条打印 `0`（或大于 `1`）时，按下面对应的一条处理：意思不变、位置不变，只把原文换成文件里现在的写法；改了什么记进「9c 决定」。

1. **README 图组件清单**（Task 1、3、5、7）：四条新的组件说明都加在 `MlpBackpropStepper` 那一条前面（清单里最后一个图组件，9b 加的 `ActorCriticExplorer` 那一条后面），按 Task 1、3、5、7 的顺序。对不上时，加在清单最后一条图组件的前面。
2. **train-inference-mismatch 的「要最大化的是序列级的期望奖励。」**（Task 2，第 2 批）：「推导」里「**从序列级目标到 token 级目标**」那一段的第二句，新的一句接在后面。这一段被改写时，加在这一段第一次说目标是序列级期望奖励的那一句后面。`related`（5 个）不动。
3. **kl-estimators 的「否则要乘上重要性权重 $\pi_\theta/\pi_\text{old}$。」**（Task 2，第 2 批）：`kl-gradient` 的答案里「再往下一层是 off-policy」那一段的第一句，新的一句接在后面。新的一句写明这里的 $\pi_\text{old}$ 就是 importance-sampling 那一页的行为策略 $\mu$；这一页改用别的符号时跟着改。
4. **kl-estimators 的 `related`**（Task 2）：在现有的列表最后加 `importance-sampling`（加完是 4 个），Task 8 再加 `maxent-rl`（5 个）。
5. **grpo-variants 的「所有 token 都有梯度，只是权重被截断。」**（Task 2，第 2 批）：CISPO 那一条的「做法」的第一句，新的一句接在后面。这一句被改写时，加在说 CISPO 截断重要性权重本身、所有 token 都有梯度的那一句后面。`related`（6 个）不动。
6. **td-q-learning 的「用别的策略采的数据学贪心策略时要乘重要性权重，或者把迹截断。」**（Task 2，9a 页面，执行前要复核）：「推导」最后的 `Callout` 的第二句，句号前接上指向。这一句被改写时，加在 `Callout` 里说 off-policy 的多步方法要乘重要性权重的那一句末尾。
7. **td-q-learning 的 `related` 块（`related:`、`  - mdp-bellman`、`  - actor-critic` 三行）**（Task 2，9a 页面，执行前要复核）：多行写法，后面加一行 `  - importance-sampling`（加完是 3 个），Task 4 再加 `  - on-off-policy`（4 个）。改成了单行写法时，在方括号里的最后加。
8. **policy-gradient 的「用概率比 $\rho_t$ 修正，见「PPO 细节：clip、GAE 与 value model」那一页。」**（Task 2，9b 页面，执行前要复核）：`pg-log-derivative` 的答案里「**期望要对当前的策略取。**」那一段的最后一句，新的一句接在后面。这一段被改写时，加在这一段讲数据不是当前策略采的、要用比值修正的那一句后面；新的一句不要再带全角冒号。
9. **baseline-advantage 的「回答实际上从采样分布 $\mu$ 来，」**（Task 2，9b 页面，执行前要复核）：`baseline-unbiased` 里问「数据不是当前策略采的时候呢？」的那条追问的第一句，括号加在「来」和逗号之间。这一句被改写时，加在这条追问第一次说回答从采样分布 $\mu$ 来的地方。
10. **`td-q-learning.spec.ts` 的测试名**（Task 2，9a 的 spec，9b 改过，执行前要复核）：讲 `related` 的那条测试的名字，在最后加上 importance-sampling（Task 4 再加 on-off-policy）。名字被改写时，保留新名字，只在末尾加。
11. **`td-q-learning.spec.ts` 的 `#related a` 计数和下一行**（Task 2，执行前要复核）：数 td-q-learning 页面 `#related a` 的那一行 2 改成 3，下面加一行查指向 importance-sampling 的链接（Task 4 再改成 4、加 on-off-policy）。这条测试被改写时，找这条测试里数 `#related a` 的断言，个数加 1。
12. **`actor-critic.spec.ts` 的模块顺序**（Task 2，9b 的 spec，执行前要复核）：`expect(ids).toEqual([...6 个...])` 那一行改成只查前 6 个（`ids.slice(0, 6)`），因为 9c 在后面加页。这一行被改写时，同样只比前 6 个。
13. **README 联动 key 清单的「；mlp-backprop 的计算图节点」**（Task 2）：importance-sampling 的一段加在它前面（清单里最后一个页面，9b 加的 actor-critic 一段后面）。对不上时，加在清单最后一个页面的前面，句号不动。Task 4、6、8 的段落接在 9c 前一个任务写的段落后面。
14. **README「现有的解法」的「、`coding/mlp_backprop.py`（NumPy」**（Task 2）：`rl-basics/importance_sampling.py` 加在它前面（9b 加的 `rl-basics/actor_critic.py` 后面）。对不上时，加在最后一个 `rl-basics/` 解法的后面。Task 4、6、8 接在 9c 前一个任务写的条目后面。
15. **td-q-learning 的「第 282 页的定理）。」**（Task 4，9a 页面，执行前要复核）：讲 SARSA 和 Q-learning 的那道题里「**on-policy 和 off-policy。**」那一段的最后一句，新的一句接在后面。这一段被改写时，加在这一段的最后。
16. **actor-critic 的「又回到了 off-policy 的问题，」**（Task 4，9b 页面，执行前要复核）：讲并行的 actor 的那道题里「**到 LLM。**」那一段，括号加在「问题」和逗号之间。这一句被改写时，加在这一段第一次说异步、数据落后又成了 off-policy 的地方。
17. **rl-scaling 的「这也是输出层用 FP32 的原因（见「训推不一致与修正」那一页）。」**（Task 4，第 2 批）：「**异步的设置。**」那一段的最后一句，新的一句接在后面。这一段被改写时，加在这一段的最后；新的一句引用的标题自带一个冒号，句子里不要再有别的全角冒号。
18. **rl-scaling 的 `related`**（Task 4）：在现有的列表最后加 `on-off-policy`（加完是 4 个）。
19. **dpo-variants 的「模型也无法在自己的回答上得到反馈。」**（Task 4，第 2 批）：「**离线和在线的差距。**」那一段的第一句，新的一句接在后面。这一句被改写时，加在这一段第一次说离线数据不是当前模型生成的那一句后面。
20. **dpo-variants 的 `related`**（Task 4）：在现有的列表最后加 `on-off-policy`（加完是 4 个）。
21. **`src/data/glossary.ts` 词条列表的末尾**（Task 6）：`TRPO` 加在词条数组的最后一条（9b 加的 `REINFORCE`）后面、`],` 之前；Task 8 的 `SAC` 加在 `TRPO` 后面。`ignore` 那一行变了时，同样加在数组的 `],` 前面；`TRPO`、`SAC` 已经登记时不重复加，只确认它们的 `topic`（开始前的检查已经确认没登记）。
22. **entropy-collapse 的「自然策略梯度给 $\Delta z_a = \eta A_a$，所以」**（Task 6，第 2 批）：「推导」里的一整行，括号加在「$\eta A_a$」和逗号之间。这一行被改写时，加在「推导」里第一次说自然策略梯度的 logit 更新的地方；新的括号里的 $\eta$ 和这一页的步长同义，不要换符号。
23. **entropy-collapse 的 `related`**（Task 6）：在现有的列表最后加 `trust-region`（加完是 4 个），Task 8 再加 `maxent-rl`（5 个）。
24. **ppo-clip-gae 的「训练时要同时看被 clip 的 token 比例和新旧策略之间的 KL。」**（Task 6，第 2 批，等用户审）：「clip 只限制被采样到的 token 的概率比，不是真正的信任域」那个 `Callout` 的最后一句，新的一句接在后面。这一句被改写时，加在这个 `Callout` 的最后。`related`（5 个）不动。
25. **policy-gradient 的「而接近确定的策略梯度接近 0。」**（Task 6，9b 页面，执行前要复核）：「**收敛。**」那一段的最后一句，新的一句接在后面。这一段被改写时，加在这一段讲 softmax 的策略梯度在接近确定时变小的那一句后面。
26. **policy-gradient 的 `related`**（Task 6，9b 页面）：在现有的列表最后加 `trust-region`（加完是 5 个，9b 留下的位置）。
27. **`policy-gradient.spec.ts` 的测试名**（Task 6，9b 的 spec）：讲 `related` 的那条测试的名字，指过来的页面和 `related` 两处都加上 trust-region。名字被改写时，保留新名字，只加这两处。
28. **`policy-gradient.spec.ts` 的 `others` 清单**（Task 6）：在最后加 `'rl-basics/trust-region'`。
29. **`policy-gradient.spec.ts` 指过来的页面清单**（Task 6）：在最后加 `'rl-basics/trust-region'`（trust-region 那一页引了「策略梯度定理与 REINFORCE」）。
30. **kl-estimators 的「对应的是整条序列的 KL。」**（Task 8，第 2 批）：「放在哪里」那一段 InstructGPT 那一句后面的一句，新的一句接在后面。这一段被改写时，加在说 KL 放进每个 token 的 reward 等于整条序列的 KL 的那一句后面。
31. **entropy-collapse 的「0.005 能稳住熵，但成绩没有超过基线。」**（Task 8，第 2 批）：「**熵奖励**」那一条的最后一句，新的一句接在后面。这一条被改写时，加在这一条的最后。
32. **ppo-dpo-grpo 的「要对所有可能的回答求和，算不出来。」**（Task 8，第 2 批）：DPO 推导的第 1 步，闭式解和 $Z(x)$ 的那一句，新的一句接在后面。这一步被改写时，加在说闭式解里 $Z(x)$ 算不出来的那一句后面。`related` 已有 8 个（上限），不改。
33. **mdp-bellman 的「并在这个写法下分析离线、在线和混合三种设定。」**（Task 8，9a 页面，执行前要复核）：「token 级和序列级」那一段引 2312.11456 的那一句，新的一句接在后面。这一段被改写时，加在这一段讲整条回答当一个动作的 KL 正则 bandit 的那一句后面。
34. **mdp-bellman 的 `related` 最后一项和下一行（`  - policy-gradient`、`papers:`）**（Task 8，9a 页面，9b 加了最后一项）：多行写法，在 `  - policy-gradient` 后面加一行 `  - maxent-rl`（加完是 4 个）。改成了单行写法时，在方括号里的最后加。
35. **exploration-bandits 的「也就学不到东西，见「熵塌缩与 clip-higher」那一页。」**（Task 8，9a 页面，执行前要复核）：「保住熵」那一条的最后一句，新的一句接在后面。这一条被改写时，加在这一条的最后；新的一句引用的标题自带一个冒号，句子里不要再有别的全角冒号。
36. **exploration-bandits 的 `related` 最后一项和下一行（`  - rl-reasoning-boundary`、`papers:`）**（Task 8，9a 页面）：多行写法，后面加一行 `  - maxent-rl`（加完是 4 个）。
37. **`exploration-bandits.spec.ts` 的测试名**（Task 8，9a 的 spec）：讲 `related` 的那条测试的名字，加上 maxent-rl（指过来、`related` 双向）。名字被改写时，保留新名字，只加 maxent-rl。
38. **`exploration-bandits.spec.ts` 的 `others` 清单**（Task 8，9a 的 spec）：在最后加 `'rl-basics/maxent-rl'`。

另外 28 处原文是本计划写的，照抄前面的任务就一定对得上：Task 4 改 td-q-learning 的 `related`（Task 2 加的一项）和 `td-q-learning.spec.ts` 的计数和测试名，importance-sampling 的一句、`related` 和 `importance-sampling.spec.ts` 的三处，README 的两处；Task 6 改 importance-sampling 的一句、`related` 和 spec 的三处，README 的两处；Task 8 改 `glossary.ts` 的 `TRPO` 一条，kl-estimators、entropy-collapse 的 `related`（9c 加过的版本），trust-region 的一句、`related` 和 `trust-region.spec.ts` 的三处，on-off-policy 的一句，README 的两处。

## 已知的取舍

- **8 个任务，不是 7 个。** Compare 页本来不用单独的图任务（brief 和 9b 的做法），但 on-off-policy 的四个面板要新写 `OnOffPanel`（四条规则、33 个点都由单元测试钉住），放进页面任务会让一个任务同时有组件、单元测试、解法、页面和 16 处已有页面的改动，所以拆成 Task 3、4。
- **函数名、控件和前沿文件不同：**
  - A7：`truncated_is(C)` 拆成 `truncate_weights(rho, C)` 和 `truncated_is(rho, f, C)`，另加 `trajectory_weights`、`full_trajectory_is`（逐步和整条轨迹的对照）。A7 的「固定种子的模拟里乘积的方差接近 $(1+\chi^2)^T-1$」换成 3 步 27 条序列的精确枚举，加一条 100 个 token 的对数正态模拟（1000 个 token 时乘积的尾巴太重，样本方差不稳定）。图是一张 SVG 里的三块（柱、左下、右下），左下另加了加权估计的均方误差（一条水平线）。
  - A8：`cql_penalized_q` 换成 `cql_penalty`、`cql_penalty_grad`、`cql_q_learning`（惩罚、它的梯度、带惩罚的拟合分开测），另加 `q_values`、`bellman_targets`、`greedy`。A8 的三条测试都在（不加惩罚时选了 $a_3$、加了以后降到数据内的动作以下、数据覆盖全部动作时两者一致）。
  - A9：另加 `fisher_vector_product`、`mean_kl`、`surrogate`；步长写 $\eta$，不写前沿文件的 $\alpha$（E6）。
  - A10：`gibbs_policy(r, …)` 换成 `gibbs_policy(q, …)`（最后一维是动作，一批 $q$ 一起算，soft 值迭代直接用）；另加树上的 `soft_backup`、`sequence_probs`。$\beta$ 滑块是 0.01 到 100 的 13 档，不是连续的对数轴；「两步」的树每个节点的参考策略均匀，所以那一半其实是熵正则，页面写明 $\alpha = \beta$。
- **前沿文件列的、brief 没要的反向链接没做：** r1-style-rl → on-off-policy、dpo-variants → maxent-rl、ppo-dpo-grpo → trust-region。ppo-dpo-grpo 的 `related` 已经 8 个（上限），只加了指向 maxent-rl 的一句。
- **三道 Explorable 页的对比题**（Design decision 1）：退路是改成概念题。
- **on-off-policy 的 $\alpha$ 是 CQL 的惩罚系数**（论文的记号），和 maxent-rl 的熵系数 $\alpha$ 不是同一个东西；两页各自定义，不互相引用这个符号。
- **只看了摘要的说法照摘要写：** 2026 年 6 月以后的论文都写了作者数，多数只读了摘要（Design decision 15）；限定词照搬，数字不补。
- **1280 上原来就超出的代码块**（train-inference-mismatch、kl-estimators、dpo-variants、ppo-clip-gae、ppo-dpo-grpo，D62）不在本计划修，本计划只改这几页的文字和 `related`。

## Self-review

- **brief 的覆盖：** 四页、20 题、order 7–10、id 前缀和解法文件名照前沿文件；图都精确算、标「示意」；importance-sampling、maxent-rl 的手撕必做，on-off-policy、trust-region 的手撕可选但都写了；`TRPO`、`SAC` 登记；E5 的不写清单和反引号清单在 Design decision 9，每个页面任务的完整检查里有核对的命令；brief 表格里的 10 处指向都在（train-inference-mismatch、kl-estimators 两处、entropy-collapse 两处、ppo-clip-gae、ppo-dpo-grpo、rl-scaling、dpo-variants、grpo-variants），9a、9b 的六页各有指向，`related` 双向照前沿文件 D 节末尾的建议；被改的页面都是 `reviewed: false`，改动列在「9c 决定」。
- **变异检查：** brief 列的七种（加权的除以 $n$、逐步和整条对调、截断截错边、Fisher 换成单位阵、线搜索不查 KL、soft max 写成 max、$\beta$ 写到分子上）都在 Task 1、2、5、6、7、8 的清单里，TS 和 Python 两边都有；每张图的「哪组是哪个」都有对调的变异，各挂一条测试。
- **没有占位：** 每一步的代码、命令和预期输出都写全了；四个页面的 MDX、四个解法和测试、四个组件和单元测试、四个 spec 都是演练树上提交过的文件原样贴进来的。
- **名字一致：** Task 1、3、5、7 的 Interfaces 里的类名、`data-v`、联动 key 和 Task 2、4、6、8 的 spec、页面、`@hl` 一致（演练时每个任务的 E2E 都过了）；Task 8 用到的 `mdp_bellman` 的函数签名在开始前的检查里确认。
- **重放：** 计划的文字在 `7b6a4c1` 的一份新副本上（先放计划文件的提交）从 Task 1 重放到 Task 8，8 个任务的 tree 都和演练树逐字节相同（计划文件除外）、提交信息一样，重放后的完整检查数字和「预期的数字」一致；开始前的检查打印 `ready for plan 9c`，38 条原文的检查都打印 `1`。
